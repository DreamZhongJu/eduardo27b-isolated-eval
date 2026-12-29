"""veRL ``RayPPOTrainer`` subclass and ``TaskRunner`` for the T-074 27B full-parameter DPPO probe.

Runs inside the Ray TaskRunner actor and only probes, gates and reports. It never stops services, never checks
"8 GPUs empty" and never deletes scratch: its own training and rollout workers are still alive here and
``raytmp`` holds their sockets. All of that belongs to ``launch_orchestrator.py``, a process outside Ray.

``fit()`` order in veRL 0.7.1 that the hooks rely on::

    update_weights(0) -> [ generate_sequences -> sleep_replicas -> old_log_prob -> advantages
                           -> _update_actor -> update_weights(step) ] x steps

Rollout weights are readable only between ``update_weights`` and ``sleep_replicas`` (level-2 sleep discards
them), so the pre-sync snapshot is taken right after ``generate_sequences`` returns.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .config_builder import assert_resolved_probe_config, assert_rollout_topology
from .constants import (
    MAX_STEPS,
    PPO_MINI_BATCH_SIZE,
    RELEASE_DEADLINE_S,
    RELEASE_SAFETY_MARGIN_S,
    ROLLOUT_N,
    TIMING_PHASES,
    TRAIN_BATCH_SIZE,
    TUTOR_GPUS,
    TUTOR_TP,
)
from .eduardo_hooks import summarize_inline_grading
from .no_write_guard import CheckpointSaveForbiddenError, install_worker_guards
from .verification_probes import ProbeStopError, WeightSyncVerificationError
from .weight_probe import build_probe_plan, narrow_plan, verify_weight_sync

TRAINER_SUMMARY = "trainer_probe_summary.json"
STEP_MARKER = "step_marker.json"
RELEASE_REQUEST = "release_request.json"
ROLLOUT_RPC_TIMEOUT_S = 600.0
DELEGATED = "delegated_to_launch_orchestrator"


@dataclass
class Step1GateDecision:
    allow_step2: bool
    reason: str
    elapsed_s: float
    step1_duration_s: float
    projected_finish_s: float
    release_deadline_s: float
    evidence_complete: bool


class _T074CleanStep1Stop(BaseException):
    """Leaves ``fit()`` right after step 1 when the gate denies step 2. Raised and caught in the same process."""

    def __init__(self, decision: Step1GateDecision) -> None:
        super().__init__(decision)
        self.decision = decision


def evaluate_step1_gate(
    *,
    step1_evidence_complete: bool,
    elapsed_s: float,
    step1_duration_s: float,
    release_deadline_s: float = RELEASE_DEADLINE_S,
    release_margin_s: float = RELEASE_SAFETY_MARGIN_S,
) -> Step1GateDecision:
    """Enter step 2 only if step 1 evidence is complete AND a second step fits before the release deadline."""
    projected = float(elapsed_s) + float(step1_duration_s) + float(release_margin_s)
    if not step1_evidence_complete:
        reason = "step1_evidence_incomplete"
    elif projected > release_deadline_s:
        reason = "insufficient_time_before_105m_release_deadline"
    else:
        reason = "step1_passed_and_time_sufficient"
    return Step1GateDecision(
        allow_step2=reason == "step1_passed_and_time_sufficient",
        reason=reason,
        elapsed_s=round(float(elapsed_s), 3),
        step1_duration_s=round(float(step1_duration_s), 3),
        projected_finish_s=round(projected, 3),
        release_deadline_s=float(release_deadline_s),
        evidence_complete=bool(step1_evidence_complete),
    )


# --------------------------------------------------------------------------- failure classification

def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    todo: list[Any] = [exc]
    while todo:
        cur = todo.pop(0)
        if not isinstance(cur, BaseException) or any(cur is c for c in chain):
            continue
        chain.append(cur)
        todo += [getattr(cur, "cause", None), cur.__cause__]
    return chain


def classify_exception(exc: BaseException) -> dict[str, Any]:
    """Map any error, including ones wrapped by Ray, to a final status. Never leaves ``initializing``."""
    from .sanitize_guard import PrivateTagLeakError, StudentUnclosedTagStopError

    chain = _exception_chain(exc)
    message = str(exc)[:4000]

    def _result(reason: str, failed: bool = True, status: Optional[str] = None) -> dict[str, Any]:
        return {"status": status or f"stopped_{reason}", "stop_reason": reason,
                "framework_failed": failed, "stop_message": message, "exception_type": type(exc).__name__}

    for cur in chain:
        if isinstance(cur, ProbeStopError):
            reason = str(cur.reason_code)
            if reason == "not_verified_zero_advantage":
                return _result(reason, failed=False, status=reason)
            return _result(reason, failed=bool(cur.framework_failed))
        if isinstance(cur, StudentUnclosedTagStopError):
            return _result("student_unclosed_tag")
        if isinstance(cur, PrivateTagLeakError):
            return _result("private_tag_leak")
        if isinstance(cur, CheckpointSaveForbiddenError):
            return _result("forbidden_checkpoint_save")
    text = " ".join([type(c).__name__ + " " + str(c) for c in chain]).lower()
    if any(isinstance(c, MemoryError) for c in chain) or "outofmemory" in text or "out of memory" in text:
        return _result("oom")
    if isinstance(exc, (SystemExit, KeyboardInterrupt)):
        return _result("terminated_by_signal", failed=False)
    return _result("unexpected_exception")


def write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- minibatch composition

def two_problem_minibatch_order(uids: Sequence[Any], *, dp_size: int) -> list[int]:
    """Batch order under which every global minibatch is exactly 2 problems x 16 lessons.

    veRL hands each rank a contiguous slice and then splits that slice locally. With the native order (all 16
    lessons of problem 0, then problem 1, ...) minibatch 0 would be 8 lessons from each of the 4 problems.
    """
    groups: dict[Any, list[int]] = {}
    for i, uid in enumerate(uids):
        groups.setdefault(uid, []).append(i)
    sizes = sorted(len(v) for v in groups.values())
    if len(groups) != TRAIN_BATCH_SIZE or sizes != [ROLLOUT_N] * TRAIN_BATCH_SIZE:
        raise ProbeStopError("minibatch_geometry_mismatch", f"Expected 4 problems x 16 lessons, got sizes {sizes}")
    if ROLLOUT_N % dp_size:
        raise ProbeStopError("minibatch_geometry_mismatch", f"16 lessons cannot be split over {dp_size} ranks")
    share = ROLLOUT_N // dp_size
    problems = list(groups.values())
    order: list[int] = []
    for rank in range(dp_size):
        for start in range(0, TRAIN_BATCH_SIZE, PPO_MINI_BATCH_SIZE):
            for lessons in problems[start: start + PPO_MINI_BATCH_SIZE]:
                order += lessons[rank * share: (rank + 1) * share]
    return order


def minibatch_composition(uids: Sequence[Any], *, dp_size: int) -> list[dict[str, int]]:
    """Replay veRL's contiguous dispatch plus rank-local split and count lessons per problem."""
    per_rank = len(uids) // dp_size
    n_mb = TRAIN_BATCH_SIZE // PPO_MINI_BATCH_SIZE
    size = per_rank // n_mb
    label = {uid: f"problem_{i}" for i, uid in enumerate(dict.fromkeys(uids))}
    out = []
    for mb in range(n_mb):
        counts: dict[str, int] = {}
        for rank in range(dp_size):
            for uid in uids[rank * per_rank + mb * size: rank * per_rank + (mb + 1) * size]:
                counts[label[uid]] = counts.get(label[uid], 0) + 1
        out.append(counts)
    return out


# --------------------------------------------------------------------------- rollout RPC

def rollout_rpc(async_rollout_manager: Any, method: str, *args: Any) -> list[dict[str, Any]]:
    """Call a weight-probe RPC on the single tutor replica and return one reply per TP rank, ordered by rank."""
    import ray

    replicas = async_rollout_manager.rollout_replicas
    if len(replicas) != 1 or not replicas[0].servers:
        raise WeightSyncVerificationError("no_rollout_replicas", f"Expected one tutor replica, got {len(replicas)}")
    ref = replicas[0].servers[0].collective_rpc.remote(method, args=tuple(args))
    replies = ray.get(ref, timeout=ROLLOUT_RPC_TIMEOUT_S)
    if not isinstance(replies, list) or len(replies) != TUTOR_TP:
        raise WeightSyncVerificationError(
            "missing_tp_rank_reply",
            f"{method} returned {type(replies).__name__} instead of {TUTOR_TP} rank replies "
            "(collective_rpc return patch missing?)",
        )
    return sorted(replies, key=lambda r: int(r["rank"]))


# --------------------------------------------------------------------------- trainer

def build_verl_trainer_wrapper(native_trainer_cls: Any) -> Any:
    """Return ``T074FullParamDPPOTrainer``, a thin subclass of the given veRL ``RayPPOTrainer``."""

    class T074FullParamDPPOTrainer(native_trainer_cls):
        t074_release_hook = None
        t074_verify_post_release_gpu_fn = None

        def _save_checkpoint(self):
            raise CheckpointSaveForbiddenError("Checkpoint saving is forbidden (Inbox #34).")

        def _validate(self, *args, **kwargs):
            raise RuntimeError("Validation is forbidden (test_freq=-1, Inbox #34).")

        # -- setup ---------------------------------------------------------
        def _t074_prepare(self) -> None:
            from omegaconf import OmegaConf

            cfg = OmegaConf.to_container(self.config, resolve=True)
            env = cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
            run_dir = Path(env["T074_PERMITTED_ROOT"])
            self._t074_logs = Path(env["T074_LOGS_DIR"])
            # CLOCK_MONOTONIC is shared by all processes of a host, so the 105-minute budget counts from the
            # orchestrator's start (services included), not from fit().
            self._t074_t0 = float(env.get("T074_RUN_START_MONOTONIC") or time.monotonic())
            self._t074_plan: Optional[dict[str, Any]] = None
            self._t074_selection: Optional[dict[str, Any]] = None
            self._t074_step: dict[str, Any] = {}
            self._t074_step_t0 = time.monotonic()
            self.t074_probe_summary = {
                "status": "initializing",
                "stop_reason": None,
                "framework_failed": False,
                "steps_completed": 0,
                "max_steps": int(cfg["trainer"]["total_training_steps"]),
                "step1_new_weights_loaded_on_rollout": False,
                "step1_new_weights_used_in_next_step": False,
                "step1_gate": None,
                "weight_probe_plan": None,
                "param_accounting_after_bwd": None,
                "first_clip_verification": None,
                "steps": [],
                "phase_timings_total_s": dict.fromkeys(TIMING_PHASES, 0.0),
            }
            s = self.t074_probe_summary
            s["config_assertions"] = assert_resolved_probe_config(
                cfg, permitted_roots=(run_dir, Path(env["T074_RAY_TMP"])))
            s["rollout_topology"] = assert_rollout_topology(
                len(self.async_rollout_manager.rollout_replicas),
                int(cfg["actor_rollout_ref"]["rollout"]["tensor_model_parallel_size"]),
                len(TUTOR_GPUS),
            )

        def _t074_write_summary(self) -> None:
            write_json_atomic(self._t074_logs / TRAINER_SUMMARY, self.t074_probe_summary)

        def _t074_mark_step(self, step: int, state: str) -> None:
            write_json_atomic(self._t074_logs / STEP_MARKER, {
                "step": step, "state": state, "started_monotonic": self._t074_step_t0, "pid": os.getpid()})

        def _t074_phase(self, phase: str, seconds: float) -> None:
            value = round(max(0.0, float(seconds)), 4)
            self._t074_step["timings_s"][phase] = value
            totals = self.t074_probe_summary["phase_timings_total_s"]
            totals[phase] = round(totals[phase] + value, 4)

        def _t074_overhead(self, since: float) -> None:
            self._t074_step["probe_overhead_s"] = round(
                self._t074_step.get("probe_overhead_s", 0.0) + time.monotonic() - since, 4)

        # -- hooks ---------------------------------------------------------
        def _t074_build_plan(self) -> None:
            """Right after the initial sync, so a naming problem stops the run before any lesson is taught."""
            training = self.actor_rollout_wg.t074_training_metadata()[0]
            rollout = rollout_rpc(self.async_rollout_manager, "t074_rollout_metadata")
            self._t074_plan = build_probe_plan(training, [r["shapes"] for r in rollout])
            self.t074_probe_summary["weight_probe_plan"] = {
                "name_coverage": self._t074_plan["name_coverage"],
                "tensors": [{k: e[k] for k in ("hf_name", "rollout_name", "kind", "split")}
                            for e in self._t074_plan["tensors"]],
                "vllm_child_rlimit_core": [r["rlimit_core"] for r in rollout],
            }

        def _t074_after_generation(self, step: int) -> None:
            """Engine still awake here; veRL calls sleep_replicas() immediately afterwards."""
            t0 = time.monotonic()
            if step >= 2 and self._t074_selection is not None:
                # The rollout that just taught step 2 must still hold exactly the values synced after step 1.
                small = narrow_plan(self._t074_plan, self._t074_selection["selected"])
                now = rollout_rpc(self.async_rollout_manager, "t074_read_selected", small)
                from .weight_probe import compare_with_rollout, decode_bf16

                expected = {k: decode_bf16(v["after"]) for k, v in self._t074_selection["values"].items()}
                res = compare_with_rollout(
                    small, expected, [{"rank": r["rank"], "values": r["current"]} for r in now], phase="step2_use")
                bad = sum(v["mismatched"] for v in res.values())
                if bad:
                    raise WeightSyncVerificationError(
                        "step2_rollout_not_on_step1_weights", f"{bad} sampled values differ from the step-1 weights")
                used = bool(self.t074_probe_summary["step1_new_weights_loaded_on_rollout"])
                self._t074_step["rollout_used_step1_updated_weights"] = used
                self.t074_probe_summary["step1_new_weights_used_in_next_step"] = used
            stash = rollout_rpc(self.async_rollout_manager, "t074_stash_window", self._t074_plan)
            self._t074_step["pre_sync_values_stashed_in_vllm_workers"] = sum(int(r["stashed"]) for r in stash)
            self._t074_overhead(t0)

        def _t074_verify_sync(self) -> dict[str, Any]:
            small = narrow_plan(self._t074_plan, self._t074_selection["selected"])
            replies = rollout_rpc(self.async_rollout_manager, "t074_read_selected", small)
            return verify_weight_sync(
                self._t074_plan,
                self._t074_selection,
                [{"rank": r["rank"], "values": r["stashed"]} for r in replies],
                [{"rank": r["rank"], "values": r["current"]} for r in replies],
            )

        def _t074_collect_reports(self) -> None:
            reports = self.actor_rollout_wg.t074_get_probe_report()
            first = reports[0]
            step, summary = self._t074_step, self.t074_probe_summary
            summary["param_accounting_after_bwd"] = first["param_accounting_after_bwd"]
            summary["first_clip_verification"] = first["first_clip_verification"]
            step["minibatches"] = first["last_minibatches"]
            step["grad_norms"] = first["last_grad_norms"]
            step["adamw_check"] = first["last_adamw_check"]
            step["optimizer_updates_per_rank"] = [int(r["optim_step_count"]) for r in reports]
            step["worker_probe_overhead_s"] = round(max(r["last_step_probe_s"] for r in reports), 4)
            self._t074_phase("fwd_bwd", max(r["last_step_fwd_bwd_s"] for r in reports))
            self._t074_phase("cpu_adamw", max(r["last_step_cpu_adamw_s"] for r in reports))

        def _t074_step1_evidence(self) -> dict[str, bool]:
            s, step = self.t074_probe_summary, self._t074_step
            acc = s["param_accounting_after_bwd"] or {}
            adam = step.get("adamw_check") or {}
            n_mb = TRAIN_BATCH_SIZE // PPO_MINI_BATCH_SIZE
            return {
                "old_log_prob_computed": "old_log_prob" in step["timings_s"],
                "all_parameters_trainable": acc.get("trainable_params", 0) == acc.get("total_params", -1),
                "language_gradients_present": acc.get("grad_bearing_lang_params", 0) > 0,
                "first_clip_norm_matches": (s["first_clip_verification"] or {}).get("passed") is True,
                "adamw_moments_on_cpu": adam.get("moments_on_cpu") is True,
                "fp32_weights_changed": adam.get("changed_fp32_elements", 0) > 0,
                "two_updates_on_every_rank": set(step.get("optimizer_updates_per_rank", ())) == {n_mb},
                "weights_loaded_and_changed": step["weight_sync"]["loaded_verified"] is True,
            }

        def _t074_install_instance_hooks(self) -> list[tuple[Any, str, Any]]:
            manager, ckpt = self.async_rollout_manager, self.checkpoint_manager
            native = {
                "gen": manager.generate_sequences,
                "old_lp": self._compute_old_log_prob,
                "update": self._update_actor,
                "sync": ckpt.update_weights,
            }

            def gen(batch, *args, **kwargs):
                step = int(self.global_steps)
                self._t074_step_t0 = time.monotonic()
                self._t074_step = {"step": step, "timings_s": {}}
                self._t074_mark_step(step, "running")
                wall0, t0 = time.time(), time.monotonic()
                out = native["gen"](batch, *args, **kwargs)
                self._t074_phase("gen", time.monotonic() - t0)
                self._t074_step["inline_grading"] = summarize_inline_grading(self._t074_logs, wall0, time.time())
                self._t074_after_generation(step)
                return out

            def old_lp(batch):
                t0 = time.monotonic()
                out = native["old_lp"](batch)  # returns (old_log_prob, mfu); passed through untouched
                self._t074_phase("old_log_prob", time.monotonic() - t0)
                return out

            def update(batch):
                import torch

                t0 = time.monotonic()
                dp = int(self._get_dp_size(self.actor_rollout_wg, "actor"))
                order = two_problem_minibatch_order(list(batch.non_tensor_batch["uid"]), dp_size=dp)
                batch.reorder(torch.tensor(order))
                tokens = batch.meta_info.get("global_token_num")
                if isinstance(tokens, list) and len(tokens) == len(order):
                    batch.meta_info["global_token_num"] = [tokens[i] for i in order]
                composition = minibatch_composition(list(batch.non_tensor_batch["uid"]), dp_size=dp)
                if any(sorted(c.values()) != [ROLLOUT_N] * PPO_MINI_BATCH_SIZE for c in composition):
                    raise ProbeStopError("minibatch_geometry_mismatch", f"Not 2 problems x 16: {composition}")
                self._t074_step["minibatch_composition"] = composition
                self.actor_rollout_wg.t074_stash_training_window(self._t074_plan)
                self._t074_overhead(t0)
                out = native["update"](batch)
                self._t074_collect_reports()
                t0 = time.monotonic()
                self._t074_selection = self.actor_rollout_wg.t074_select_after_update(self._t074_plan)[0]
                self._t074_overhead(t0)
                return out

            def sync(global_steps=None, *args, **kwargs):
                t0 = time.monotonic()
                out = native["sync"](global_steps, *args, **kwargs)
                sync_s = time.monotonic() - t0
                if not global_steps:
                    self.t074_probe_summary["initial_sync_s"] = round(sync_s, 4)
                    self._t074_build_plan()
                    return out
                self._t074_phase("update_weights", sync_s)
                t0 = time.monotonic()
                self._t074_step["weight_sync"] = self._t074_verify_sync()
                self._t074_overhead(t0)
                self._t074_finish_step(int(global_steps))
                return out

            manager.generate_sequences = gen
            self._compute_old_log_prob = old_lp
            self._update_actor = update
            ckpt.update_weights = sync
            return [(manager, "generate_sequences", native["gen"]), (self, "_compute_old_log_prob", native["old_lp"]),
                    (self, "_update_actor", native["update"]), (ckpt, "update_weights", native["sync"])]

        def _t074_finish_step(self, step: int) -> None:
            summary = self.t074_probe_summary
            duration = time.monotonic() - self._t074_step_t0
            self._t074_step["step_duration_s"] = round(duration, 4)
            if step == 1:
                evidence = self._t074_step1_evidence()
                self._t074_step["evidence"] = evidence
                summary["step1_new_weights_loaded_on_rollout"] = evidence["weights_loaded_and_changed"]
            summary["steps"].append(self._t074_step)
            summary["steps_completed"] = step
            self._t074_mark_step(step, "finished")
            self._t074_write_summary()
            if step == 1 and summary["max_steps"] >= 2:
                gate = evaluate_step1_gate(
                    step1_evidence_complete=all(evidence.values()),
                    elapsed_s=time.monotonic() - self._t074_t0,
                    step1_duration_s=duration,
                )
                summary["step1_gate"] = asdict(gate)
                if not gate.allow_step2:
                    raise _T074CleanStep1Stop(gate)

        # -- fit -----------------------------------------------------------
        def fit(self):
            self._t074_prepare()
            summary = self.t074_probe_summary
            self._t074_write_summary()
            restore = self._t074_install_instance_hooks()
            try:
                super().fit()
                done = summary["steps_completed"]
                if done != summary["max_steps"]:
                    raise ProbeStopError("fit_ended_early", f"fit() returned after {done} of {summary['max_steps']} steps")
                last = summary["steps"][-1]["weight_sync"]
                summary["status"] = f"completed_{done}_step{'s' if done > 1 else ''}"
                if not last["loaded_verified"]:
                    summary["stop_reason"] = last["evidence"]
            except _T074CleanStep1Stop as exc:
                summary.update(status="stopped_after_step1", stop_reason=exc.decision.reason)
            except BaseException as exc:
                summary.update(classify_exception(exc))
                if self._t074_step and self._t074_step not in summary["steps"]:
                    summary["unfinished_step"] = self._t074_step
                if summary["framework_failed"] or isinstance(exc, (SystemExit, KeyboardInterrupt)):
                    raise
            finally:
                for owner, name, fn in restore:
                    setattr(owner, name, fn)
                summary["elapsed_since_run_start_s"] = round(time.monotonic() - self._t074_t0, 3)
                summary["release"] = self.t074_release_hook(summary["status"]) if self.t074_release_hook else None
                summary["post_release_gpu_check"] = (
                    self.t074_verify_post_release_gpu_fn() if self.t074_verify_post_release_gpu_fn else None)
                self._t074_write_summary()
            return summary

    return T074FullParamDPPOTrainer


# --------------------------------------------------------------------------- injected by the TaskRunner

def request_external_release(status: str) -> dict[str, Any]:
    """``t074_release_hook``: ask the orchestrator to release. Nothing is closed or deleted from inside Ray."""
    logs = Path(os.environ["T074_LOGS_DIR"])
    write_json_atomic(logs / RELEASE_REQUEST, {"status": status, "pid": os.getpid(), "unix": time.time()})
    return {"requested": True, "performed_by": DELEGATED}


def defer_gpu_check() -> dict[str, Any]:
    """``t074_verify_post_release_gpu_fn``: cannot be true while this actor's own GPU workers are alive."""
    return {"all_empty": None, "performed_by": DELEGATED}


def record_failure_outside_fit(exc: BaseException) -> None:
    """Final status for failures that ``fit()`` cannot record itself: start-up errors, or its Ray actor being killed."""
    path = Path(os.environ["T074_LOGS_DIR"]) / TRAINER_SUMMARY
    summary: dict[str, Any] = {"stage": "before_fit", "steps_completed": 0, "max_steps": MAX_STEPS}
    if path.is_file():
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary["status"] != "initializing":
            return
        summary["stage"] = "trainer_actor_died"
    write_json_atomic(path, {**summary, **classify_exception(exc)})


def run_with_probe_trainer(main_ppo: Any, native_run: Any) -> Any:
    """Swap ``main_ppo.RayPPOTrainer`` for the probe trainer while ``native_run`` executes."""
    install_worker_guards()  # idempotent; the RPC markers must exist before veRL binds worker methods
    native = main_ppo.RayPPOTrainer
    trainer_cls = build_verl_trainer_wrapper(native)
    trainer_cls.t074_release_hook = staticmethod(request_external_release)
    trainer_cls.t074_verify_post_release_gpu_fn = staticmethod(defer_gpu_check)
    main_ppo.RayPPOTrainer = trainer_cls
    try:
        return native_run()
    except BaseException as exc:
        record_failure_outside_fit(exc)
        raise
    finally:
        main_ppo.RayPPOTrainer = native
