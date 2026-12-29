"""Thin trainer adapter for T-074 Inbox #34 27B full-parameter DPPO probe.

Wraps frozen T-017 / EduardoRL / veRL 0.7.1 WITHOUT modifying them:
  - Patches ZMQ sync sockets at BOTH ends (vllm_rollout.py:98 & vllm_rollout/utils.py:236)
  - Installs hard-fail checkpoint-save traps on trainer & checkpoint managers
  - Enforces resolved FSDP2 + CPUOffloadPolicy + TP=4 + replicas*tp==4 + 2-minibatch assertions
  - Hooks student & judge message boundaries with visible-text sanitization & student unclosed-tag STOP
  - Verifies true CPU AdamW update, first-clip independent FP64 grad norm, rollout loaded weights
  - Implements Step 1 -> Step 2 admission gate (proceeds to Step 2 ONLY if all evidence passes AND
    projected completion fits before minute 105 release deadline); when stopping after Step 1,
    reports ``step1_new_weights_loaded`` and ``step1_new_weights_used_in_next_step`` separately
  - Records all 7 timing phases: gen, judge_grade, old_log_prob, fwd_bwd, cpu_adamw, update_weights, release
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from .config_builder import assert_resolved_probe_config, assert_rollout_topology
from .constants import (
    CLIP_NORM_ATOL,
    CLIP_NORM_RTOL,
    MAX_STEPS,
    PPO_MINI_BATCH_SIZE,
    RELEASE_DEADLINE_S,
    RELEASE_SAFETY_MARGIN_S,
    TIMING_PHASES,
    TRAIN_BATCH_SIZE,
    TUTOR_GPUS,
    TUTOR_TP,
)
from .cpu_numa import apply_and_record_cpu_threads
from .no_write_guard import (
    CheckpointSaveForbiddenError,
    IsolatedRunLayout,
    cleanup_ephemeral_dirs,
    disable_core_dumps,
    install_checkpoint_save_traps,
    patch_verl_zmq_both_ends,
)
from .resource_watchdog import (
    OneHzResourceWatchdog,
    ResourceThresholdStopError,
    WatchdogLimits,
    assert_all_8_gpus_empty,
)
from .sanitize_guard import (
    PrivateTagLeakError,
    StudentUnclosedTagStopError,
    prepare_judge_payload,
    prepare_student_payload,
)
from .verification_probes import (
    ProbeStopError,
    ZeroAdvantageStop,
    check_minibatch_advantages,
    independent_grad_l2_norm_fp64,
    inspect_model_parameters,
    select_sync_probe_coordinates,
    snapshot_fp32_param_samples,
    verify_cpu_adamw_update,
    verify_first_clip_grad_norm,
    verify_rollout_loaded_weights,
)


@dataclass
class Step1GateDecision:
    allow_step2: bool
    reason: str
    elapsed_s: float
    step1_duration_s: float
    projected_finish_s: float
    release_deadline_s: float
    evidence_complete: bool


def evaluate_step1_gate(
    *,
    step1_evidence_complete: bool,
    step1_all_passed: bool,
    elapsed_s: float,
    step1_duration_s: float,
    release_deadline_s: float = RELEASE_DEADLINE_S,
    release_margin_s: float = RELEASE_SAFETY_MARGIN_S,
) -> Step1GateDecision:
    """Inbox #34 Step 1 -> Step 2 gate: enter Step 2 ONLY if all evidence is complete/passed AND time suffices."""
    projected = float(elapsed_s) + float(step1_duration_s) + float(release_margin_s)
    if not step1_evidence_complete:
        return Step1GateDecision(
            allow_step2=False,
            reason="step1_evidence_incomplete",
            elapsed_s=elapsed_s,
            step1_duration_s=step1_duration_s,
            projected_finish_s=projected,
            release_deadline_s=release_deadline_s,
            evidence_complete=False,
        )
    if not step1_all_passed:
        return Step1GateDecision(
            allow_step2=False,
            reason="step1_evidence_failed",
            elapsed_s=elapsed_s,
            step1_duration_s=step1_duration_s,
            projected_finish_s=projected,
            release_deadline_s=release_deadline_s,
            evidence_complete=True,
        )
    if projected > release_deadline_s:
        return Step1GateDecision(
            allow_step2=False,
            reason="insufficient_time_before_105m_release_deadline",
            elapsed_s=elapsed_s,
            step1_duration_s=step1_duration_s,
            projected_finish_s=projected,
            release_deadline_s=release_deadline_s,
            evidence_complete=True,
        )
    return Step1GateDecision(
        allow_step2=True,
        reason="step1_passed_and_time_sufficient",
        elapsed_s=elapsed_s,
        step1_duration_s=step1_duration_s,
        projected_finish_s=projected,
        release_deadline_s=release_deadline_s,
        evidence_complete=True,
    )


def install_eduardo_payload_hooks(
    *,
    interaction_cls: Any = None,
    reward_module: Any = None,
    assume_thinking: bool = True,
) -> dict[str, bool]:
    """Install visible-text cleaning & student unclosed-tag STOP hooks onto EduardoInteraction & reward_function."""
    status = {"interaction_hooked": False, "reward_hooked": False}

    if interaction_cls is None:
        try:
            from eduardo.eduardo_interaction import EduardoInteraction as interaction_cls
        except Exception:
            interaction_cls = None
    if interaction_cls is not None:
        @staticmethod
        def _checked_flip_perspective(student_system: str, messages: list[dict]) -> list[dict]:
            return prepare_student_payload(student_system, messages, assume_thinking=assume_thinking)

        interaction_cls._flip_perspective = _checked_flip_perspective
        status["interaction_hooked"] = True

    if reward_module is None:
        try:
            import eduardo.reward_function as reward_module
        except Exception:
            reward_module = None
    if reward_module is not None:
        orig_fn = getattr(reward_module, "eduardo_reward_func", None)
        if orig_fn is not None and not getattr(orig_fn, "_t074_sanitized_hook", False):
            async def _wrapped_reward_func(*args, **kwargs):
                extra_info = kwargs.get("extra_info") or (args[3] if len(args) > 3 else {})
                msgs = None
                if isinstance(extra_info, Mapping):
                    msgs = extra_info.get("messages")
                if msgs is not None:
                    # Strictly validate & sanitize ACTUAL messages before judging/scoring;
                    # student unclosed tags raise StudentUnclosedTagStopError immediately (never scored!).
                    prepare_judge_payload(msgs, assume_thinking=assume_thinking)
                return await orig_fn(*args, **kwargs)

            _wrapped_reward_func._t074_sanitized_hook = True  # type: ignore[attr-defined]
            reward_module.eduardo_reward_func = _wrapped_reward_func
        status["reward_hooked"] = True

    return status


class ProbeExecutionBackend(Protocol):
    """Protocol implemented by both real veRL/FSDP2 runtime adapter and pure-CPU synthetic test backend."""

    tutor_replicas: int
    tutor_tp: int
    optimizer: Any

    def named_parameters(self) -> list[tuple[str, Any]]: ...
    def get_training_weights_view(self) -> dict[str, Any]: ...
    def get_rollout_loaded_weights_view(self) -> dict[str, Any]: ...
    def run_gen(self, step: int) -> dict[str, Any]: ...
    def run_judge_and_grade(self, step: int, gen_out: dict[str, Any]) -> dict[str, Any]: ...
    def run_old_log_prob(self, step: int, graded: dict[str, Any]) -> dict[str, Any]: ...
    def run_fwd_bwd_minibatch(self, step: int, mb_idx: int, old_lp: dict[str, Any]) -> dict[str, Any]: ...
    def clip_grad_norm(self) -> float: ...
    def optimizer_step(self) -> None: ...
    def optimizer_zero_grad(self) -> None: ...
    def sync_weights_to_rollout(self, step: int) -> dict[str, Any]: ...
    def release_services_and_check_gpus(self) -> dict[str, Any]: ...


class ProbeSessionRunner:
    """Formal orchestration engine for the 1–2 step T-074 full-parameter DPPO verification probe."""

    def __init__(
        self,
        *,
        config: Mapping[str, Any],
        layout: IsolatedRunLayout,
        backend: ProbeExecutionBackend,
        watchdog: Optional[OneHzResourceWatchdog] = None,
        clock_fn: Callable[[], float] = time.monotonic,
        release_deadline_s: float = RELEASE_DEADLINE_S,
        release_margin_s: float = RELEASE_SAFETY_MARGIN_S,
        cpu_threads_target: int = 32,
        strict_cpu_threads: bool = False,
        verify_post_release_gpu_fn: Optional[Callable[[], dict[str, Any]]] = None,
    ) -> None:
        self.config = config
        self.layout = layout
        self.backend = backend
        self.watchdog = watchdog
        self.clock_fn = clock_fn
        self.release_deadline_s = float(release_deadline_s)
        self.release_margin_s = float(release_margin_s)
        self.cpu_threads_target = int(cpu_threads_target)
        self.strict_cpu_threads = bool(strict_cpu_threads)
        self.verify_post_release_gpu_fn = verify_post_release_gpu_fn
        self.step_start_monotonic: float = clock_fn()

    def _record_phase(self, step_timings: dict[str, float], phase: str, dt: float) -> None:
        step_timings[phase] = round(step_timings.get(phase, 0.0) + max(0.0, float(dt)), 4)

    def _check_watchdog(self) -> None:
        if self.watchdog is not None:
            self.watchdog.check_or_raise()

    def run(self) -> dict[str, Any]:
        run_t0 = self.clock_fn()
        self.step_start_monotonic = run_t0

        result: dict[str, Any] = {
            "status": "initializing",
            "stop_reason": None,
            "framework_failed": False,
            "steps_completed": 0,
            "max_steps": int(self.config.get("trainer", {}).get("total_training_steps", MAX_STEPS)),
            "minibatches_completed": 0,
            "step1_new_weights_loaded_on_rollout": False,
            "step1_new_weights_used_in_next_step": False,
            "step1_gate": None,
            "param_accounting_init": None,
            "param_accounting_after_bwd": None,
            "first_clip_verification": None,
            "steps": [],
            "phase_timings_total_s": {p: 0.0 for p in TIMING_PHASES},
            "cpu_threads": None,
            "rlimit_core": None,
            "watchdog_summary": None,
            "cleanup_summary": None,
            "post_release_gpu_check": None,
            "unauthorized_checkpoints_found": [],
        }

        try:
            # Startup guards (Requirement 1, 2, 3, 4)
            result["rlimit_core"] = list(disable_core_dumps())
            result["config_assertions"] = assert_resolved_probe_config(
                self.config, permitted_roots=(self.layout.run_dir, self.layout.raytmp)
            )
            result["rollout_topology"] = assert_rollout_topology(
                self.backend.tutor_replicas, self.backend.tutor_tp, len(TUTOR_GPUS)
            )
            result["cpu_threads"] = apply_and_record_cpu_threads(
                target_threads=self.cpu_threads_target,
                strict=self.strict_cpu_threads,
            )
            result["param_accounting_init"] = inspect_model_parameters(self.backend.named_parameters())

            if self.watchdog is not None:
                self.watchdog.start()

            max_steps = int(result["max_steps"])
            num_minibatches = TRAIN_BATCH_SIZE // PPO_MINI_BATCH_SIZE
            total_optim_steps = 0
            first_clip_done = False

            for step in range(1, max_steps + 1):
                self.step_start_monotonic = self.clock_fn()
                step_timings: dict[str, float] = {p: 0.0 for p in TIMING_PHASES}
                step_rec: dict[str, Any] = {
                    "step": step,
                    "minibatches": [],
                    "rollout_used_step1_updated_weights": False,
                    "weight_sync": None,
                    "timings_s": step_timings,
                }

                self._check_watchdog()

                # Phase 1: gen
                t0 = self.clock_fn()
                gen_out = self.backend.run_gen(step)
                self._record_phase(step_timings, "gen", self.clock_fn() - t0)
                if step >= 2 and result["step1_new_weights_loaded_on_rollout"]:
                    used_flag = bool(gen_out.get("used_synced_weights_from_step", 0) >= 1)
                    step_rec["rollout_used_step1_updated_weights"] = used_flag
                    if used_flag:
                        result["step1_new_weights_used_in_next_step"] = True
                if int(gen_out.get("technical_failures", 0)) > 0:
                    raise ProbeStopError(
                        "technical_failure_in_gen",
                        f"Technical failure during gen at step={step}: {gen_out.get('technical_failures')}",
                    )
                self._check_watchdog()

                # Validate actual student & judge payloads from gen_out before scoring
                for idx_l, lesson in enumerate(gen_out.get("lessons", [])):
                    raw_msgs = lesson.get("messages", [])
                    student_sys = lesson.get("student_system", "You are a student.")
                    prepare_student_payload(student_sys, raw_msgs)
                    prepare_judge_payload(raw_msgs)

                # Phase 2: judge_grade
                t0 = self.clock_fn()
                graded = self.backend.run_judge_and_grade(step, gen_out)
                self._record_phase(step_timings, "judge_grade", self.clock_fn() - t0)
                if int(graded.get("technical_failures", 0)) > 0:
                    raise ProbeStopError(
                        "technical_failure_in_judge_grade",
                        f"Technical failure during judge/grade at step={step}: {graded.get('technical_failures')}",
                    )
                self._check_watchdog()

                # Phase 3: old_log_prob (exercised because num_minibatches == 2)
                t0 = self.clock_fn()
                old_lp = self.backend.run_old_log_prob(step, graded)
                self._record_phase(step_timings, "old_log_prob", self.clock_fn() - t0)
                if not old_lp.get("old_log_prob_computed", True):
                    raise ProbeStopError("old_log_prob_not_exercised", "old_log_prob path was not exercised.")
                self._check_watchdog()

                # Capture training weights BEFORE the step's updates for post-sync coordinate selection
                pre_step_train_weights = {
                    k: v.detach().clone() for k, v in self.backend.get_training_weights_view().items()
                }
                pre_sync_rollout_weights = {
                    k: v.detach().clone() for k, v in self.backend.get_rollout_loaded_weights_view().items()
                }

                # Phase 4 & 5: Two 2-problem minibatches (fwd+bwd -> clip verify -> CPU AdamW)
                for mb_idx in range(num_minibatches):
                    self._check_watchdog()
                    t0 = self.clock_fn()
                    mb_out = self.backend.run_fwd_bwd_minibatch(step, mb_idx, old_lp)
                    self._record_phase(step_timings, "fwd_bwd", self.clock_fn() - t0)

                    adv_info = check_minibatch_advantages(
                        mb_out["advantages"], step=step, minibatch_idx=mb_idx
                    )
                    named_params = self.backend.named_parameters()
                    bwd_param_info = inspect_model_parameters(named_params)
                    if result["param_accounting_after_bwd"] is None:
                        result["param_accounting_after_bwd"] = bwd_param_info

                    # Independent FP64 grad-norm BEFORE first clipping
                    ind_norm = None
                    if not first_clip_done:
                        ind_norm = independent_grad_l2_norm_fp64([p for _, p in named_params])

                    pre_snap = snapshot_fp32_param_samples(named_params)
                    t_opt = self.clock_fn()
                    fw_norm = float(self.backend.clip_grad_norm())

                    if not first_clip_done:
                        clip_check = verify_first_clip_grad_norm(
                            framework_norm=fw_norm,
                            independent_norm=float(ind_norm),
                            rtol=CLIP_NORM_RTOL,
                            atol=CLIP_NORM_ATOL,
                        )
                        result["first_clip_verification"] = clip_check
                        first_clip_done = True
                    else:
                        if not (fw_norm > 0.0 and fw_norm == fw_norm and fw_norm != float("inf")):
                            raise ProbeStopError(
                                "invalid_grad_norm",
                                f"Invalid grad norm at step={step} mb={mb_idx}: {fw_norm}",
                            )

                    self.backend.optimizer_step()
                    self._record_phase(step_timings, "cpu_adamw", self.clock_fn() - t_opt)
                    total_optim_steps += 1

                    adam_check = verify_cpu_adamw_update(
                        optimizer=self.backend.optimizer,
                        named_parameters=named_params,
                        pre_snapshot=pre_snap,
                        expected_step_count=total_optim_steps,
                    )
                    self.backend.optimizer_zero_grad()

                    step_rec["minibatches"].append(
                        {
                            "minibatch_idx": mb_idx,
                            "advantages": adv_info,
                            "grad_norm": fw_norm,
                            "adamw_check": adam_check,
                        }
                    )
                    result["minibatches_completed"] += 1
                    self._check_watchdog()

                # Phase 6: update_weights & rollout-side loaded weight verification (counts only!)
                t0 = self.clock_fn()
                sync_meta = self.backend.sync_weights_to_rollout(step)
                post_step_train_weights = self.backend.get_training_weights_view()
                post_sync_rollout_weights = self.backend.get_rollout_loaded_weights_view()
                probe_coords = select_sync_probe_coordinates(pre_step_train_weights, post_step_train_weights)
                sync_check = verify_rollout_loaded_weights(
                    training_weights_post=post_step_train_weights,
                    rollout_loaded_weights_pre=pre_sync_rollout_weights,
                    rollout_loaded_weights_post=post_sync_rollout_weights,
                    probe_coords=probe_coords,
                    rollout_probs_diff=sync_meta.get("rollout_probs_diff"),
                )
                self._record_phase(step_timings, "update_weights", self.clock_fn() - t0)
                step_rec["weight_sync"] = sync_check

                if step == 1 and sync_check.get("loaded_verified"):
                    result["step1_new_weights_loaded_on_rollout"] = True

                result["steps_completed"] = step
                result["steps"].append(step_rec)
                for p in TIMING_PHASES:
                    result["phase_timings_total_s"][p] = round(
                        result["phase_timings_total_s"][p] + step_timings[p], 4
                    )

                self._check_watchdog()

                # Step 1 -> Step 2 admission gate
                if step == 1 and max_steps >= 2:
                    elapsed_now = self.clock_fn() - run_t0
                    step1_dur = self.clock_fn() - self.step_start_monotonic
                    evidence_complete = bool(
                        result["first_clip_verification"] is not None
                        and result["param_accounting_after_bwd"] is not None
                        and len(step_rec["minibatches"]) == num_minibatches
                        and step_rec["weight_sync"] is not None
                        and step_rec["weight_sync"].get("loaded_verified") is True
                    )
                    gate = evaluate_step1_gate(
                        step1_evidence_complete=evidence_complete,
                        step1_all_passed=evidence_complete,
                        elapsed_s=elapsed_now,
                        step1_duration_s=step1_dur,
                        release_deadline_s=self.release_deadline_s,
                        release_margin_s=self.release_margin_s,
                    )
                    result["step1_gate"] = {
                        "allow_step2": gate.allow_step2,
                        "reason": gate.reason,
                        "elapsed_s": round(gate.elapsed_s, 3),
                        "step1_duration_s": round(gate.step1_duration_s, 3),
                        "projected_finish_s": round(gate.projected_finish_s, 3),
                        "release_deadline_s": gate.release_deadline_s,
                        "evidence_complete": gate.evidence_complete,
                    }
                    if not gate.allow_step2:
                        result["status"] = "stopped_after_step1"
                        result["stop_reason"] = gate.reason
                        break

            if result["status"] == "initializing":
                result["status"] = "completed_2_steps" if result["steps_completed"] == 2 else "completed_1_step"

        except ZeroAdvantageStop as exc:
            result["status"] = "not_verified_zero_advantage"
            result["stop_reason"] = exc.reason_code
            result["stop_message"] = str(exc)
            result["framework_failed"] = False
        except StudentUnclosedTagStopError as exc:
            result["status"] = "stopped_student_unclosed_tag"
            result["stop_reason"] = "student_unclosed_tag"
            result["stop_message"] = str(exc)
            result["framework_failed"] = True
        except PrivateTagLeakError as exc:
            result["status"] = "stopped_private_tag_leak"
            result["stop_reason"] = "private_tag_leak"
            result["stop_message"] = str(exc)
            result["framework_failed"] = True
        except CheckpointSaveForbiddenError as exc:
            result["status"] = "stopped_forbidden_checkpoint_save"
            result["stop_reason"] = "forbidden_checkpoint_save"
            result["stop_message"] = str(exc)
            result["framework_failed"] = True
        except ProbeStopError as exc:
            result["status"] = f"stopped_{exc.reason_code}"
            result["stop_reason"] = exc.reason_code
            result["stop_message"] = str(exc)
            result["framework_failed"] = exc.framework_failed
        except MemoryError as exc:
            result["status"] = "stopped_oom"
            result["stop_reason"] = "oom"
            result["stop_message"] = str(exc)
            result["framework_failed"] = True
        except Exception as exc:
            err_low = str(exc).lower()
            if "out of memory" in err_low or "cuda oom" in err_low:
                result["status"] = "stopped_oom"
                result["stop_reason"] = "oom"
            else:
                result["status"] = "stopped_unexpected_exception"
                result["stop_reason"] = type(exc).__name__
            result["stop_message"] = str(exc)
            result["framework_failed"] = True
        finally:
            # Phase 7: Always release services, stop watchdog, clean ephemeral dirs, confirm 0 checkpoints & 8 GPUs empty
            t_rel = self.clock_fn()
            if self.watchdog is not None:
                self.watchdog.stop()
                result["watchdog_summary"] = self.watchdog.summary()
            try:
                result["service_release"] = self.backend.release_services_and_check_gpus()
            except Exception as exc:
                result["service_release"] = {"error": str(exc)}
            result["cleanup_summary"] = cleanup_ephemeral_dirs(self.layout)
            result["unauthorized_checkpoints_found"] = result["cleanup_summary"]["unauthorized_checkpoints"]
            if self.verify_post_release_gpu_fn is not None:
                try:
                    gpu_state = self.verify_post_release_gpu_fn()
                    result["post_release_gpu_check"] = assert_all_8_gpus_empty(gpu_state, context="post_release")
                except Exception as exc:
                    result["post_release_gpu_check"] = {"all_empty": False, "error": str(exc)}
            rel_dt = max(0.0, self.clock_fn() - t_rel)
            result["phase_timings_total_s"]["release"] = round(
                result["phase_timings_total_s"]["release"] + rel_dt, 4
            )
            result["total_elapsed_s"] = round(max(0.0, self.clock_fn() - run_t0), 4)
            # Write machine-readable summary inside run_dir (NEVER checkpoints)
            try:
                (self.layout.run_dir / "probe_summary.json").write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            except OSError:
                pass

        return result


def build_verl_trainer_wrapper(native_trainer_cls: Any) -> Any:
    """Thin subclass of veRL ``RayPPOTrainer`` for Pro 5000 execution (zero edits to T-017/veRL)."""

    class T074FullParamDPPOTrainer(native_trainer_cls):
        def _save_checkpoint(self):
            raise CheckpointSaveForbiddenError(
                "T074FullParamDPPOTrainer strictly forbids _save_checkpoint (Inbox #34)."
            )

        def _validate(self, *args, **kwargs):
            raise RuntimeError("T074FullParamDPPOTrainer strictly forbids _validate (test_freq=-1, Inbox #34).")

        def fit(self):
            disable_core_dumps()
            install_checkpoint_save_traps(trainer_cls=native_trainer_cls)
            install_eduardo_payload_hooks()
            zmq_dir = Path(self.config.ray_kwargs.ray_init.runtime_env.env_vars["T074_ZMQ_DIR"])
            run_dir = Path(self.config.ray_kwargs.ray_init.runtime_env.env_vars["T074_PERMITTED_ROOT"])
            ray_tmp = Path(self.config.ray_kwargs.ray_init.runtime_env.env_vars["T074_RAY_TMP"])
            patch_verl_zmq_both_ends(zmq_dir, permitted_roots=(run_dir, ray_tmp))
            assert_resolved_probe_config(self.config, permitted_roots=(run_dir, ray_tmp))
            replicas = len(self.async_rollout_manager.rollout_replicas)
            tp = int(self.config.actor_rollout_ref.rollout.tensor_model_parallel_size)
            assert_rollout_topology(replicas, tp, len(TUTOR_GPUS))
            return super().fit()

    return T074FullParamDPPOTrainer
