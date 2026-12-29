"""Thin trainer & worker adapter for T-074 Inbox #34 27B full-parameter DPPO probe.

Wraps frozen T-017 / EduardoRL / veRL 0.7.1 WITHOUT modifying them:
  - Patches ZMQ sync sockets at BOTH ends (vllm_rollout.py:98 & vllm_rollout/utils.py:236)
    and replaces vLLM ``mp`` child extension with ``T074vLLMColocateWorkerExtension``
  - Installs hard-fail checkpoint-save traps on trainer & checkpoint managers
  - Enforces resolved FSDP2 + CPUOffloadPolicy + TP=4 + replicas*tp==4 + 2-minibatch assertions
  - Hooks EduardoRL student/judge/reward boundaries in Ray worker processes:
      * ``EduardoInteraction._flip_perspective``
      * ``eduardo.reward_function.eduardo_reward_func`` (student unclosed-tag immediate STOP,
        preserving raw ``msgs`` for ``_analyze_teacher_turn`` thinking-token decay)
      * ``eduardo.metrics.judge_quality.majority_vote`` (sanitizes & asserts judge payload)
      * ``eduardo.metrics.correctness._build_final_attempt_messages`` (sanitizes & asserts student final payload)
  - Hooks ``DataParallelPPOActor`` (``update_policy`` & ``_optimizer_step``) and
    ``ActorRolloutRefWorker`` for real runtime verification:
      * Zero LoRA + trainable & grad-bearing parameter accounting (vision tower separated)
      * Zero-advantage minibatch halts cleanly as ``"没验到"`` (``framework_failed=False``)
      * Independent FP64 global grad norm with ``torch.distributed.all_reduce(..., SUM)`` before first clip
      * Intercepts ``dp_actor.py:410-412`` non-finite silent skipped updates (fail-closed)
      * Verifies CPU AdamW moments (on CPU, finite, non-zero), step count, and FP32 sample delta
      * Sampled-only post-sync rollout loaded-weight readback via ``collective_rpc`` (<=64 indices/layer,
        ZERO full-model ``.clone()``, counts only)
  - Runs 1 Hz resource watchdog, Step 1 -> Step 2 admission gate, 7-phase timing, and
    guaranteed release/cleanup/8-GPU-empty verification on normal, early-stop, and error exits.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from .config_builder import assert_resolved_probe_config, assert_rollout_topology
from .constants import (
    CLIP_NORM_ATOL,
    CLIP_NORM_RTOL,
    MAX_STEPS,
    MAX_SYNC_PROBE_COORDS_PER_TENSOR,
    MAX_SYNC_PROBE_LAYERS,
    PPO_MINI_BATCH_SIZE,
    RELEASE_DEADLINE_S,
    RELEASE_SAFETY_MARGIN_S,
    TIMING_PHASES,
    TRAIN_BATCH_SIZE,
    TUTOR_GPUS,
)
from .cpu_numa import apply_and_record_cpu_threads
from .no_write_guard import (
    CheckpointSaveForbiddenError,
    IsolatedRunLayout,
    cleanup_ephemeral_dirs,
    disable_core_dumps,
    install_checkpoint_save_traps,
    patch_verl_collective_rpc_return,
    patch_verl_zmq_both_ends,
)
from .resource_watchdog import (
    OneHzResourceWatchdog,
    WatchdogLimits,
    assert_all_8_gpus_empty,
    make_live_snapshot_collector,
)
from .sanitize_guard import (
    PrivateTagLeakError,
    StudentUnclosedTagStopError,
    assert_messages_no_private_tags,
    check_student_unclosed_tag,
    prepare_judge_payload,
    prepare_student_payload,
    sanitize_student_visible_text,
    sanitize_teacher_visible_text,
)
from .verification_probes import (
    NonFiniteOrSkippedUpdateError,
    ProbeStopError,
    WeightSyncVerificationError,
    ZeroAdvantageStop,
    build_fixed_probe_coords,
    check_minibatch_advantages,
    check_minibatch_advantages_global,
    decode_rpc_sampled_weights,
    independent_grad_l2_norm_fp64,
    inspect_model_parameters,
    resolve_parameter_name_mapping,
    read_sampled_tensor_slices,
    snapshot_fp32_param_samples,
    verify_cpu_adamw_update,
    verify_first_clip_grad_norm,
    verify_rollout_sampled_slices,
)

# Async-task-scoped holder of pre-sanitized judge messages computed inside _wrapped_reward_func
# so judge_quality.majority_vote receives exact sanitized messages (including 662-truncated think -> "")
# while eduardo_reward_func keeps raw `msgs` intact for `_analyze_teacher_turn` thinking-token decay.
_CURRENT_SANITIZED_JUDGE_MSGS: contextvars.ContextVar[Optional[list[dict[str, Any]]]] = (
    contextvars.ContextVar("t074_current_sanitized_judge_msgs", default=None)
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


class _T074CleanStep1Stop(BaseException):
    """Internal control-flow exception to halt cleanly right after Step 1 when Step 1 gate denies Step 2."""

    def __init__(self, decision: Step1GateDecision) -> None:
        super().__init__(decision.reason)
        self.decision = decision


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


def _extract_reward_messages(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Optional[list[dict[str, Any]]]:
    """Extract conversation messages following ``eduardo/reward_function.py:556-558`` priority."""
    msgs = kwargs.get("messages")
    if msgs:
        return list(msgs)
    extra_info = kwargs.get("extra_info")
    if extra_info is None and len(args) > 3:
        extra_info = args[3]
    if isinstance(extra_info, Mapping):
        em = extra_info.get("messages")
        if em:
            return list(em)
    solution_str = kwargs.get("solution_str")
    if solution_str is None and len(args) > 1:
        solution_str = args[1]
    if isinstance(solution_str, list) and solution_str:
        return list(solution_str)
    return None


def install_eduardo_payload_hooks(
    *,
    interaction_cls: Any = None,
    reward_module: Any = None,
    judge_quality_module: Any = None,
    correctness_module: Any = None,
    assume_thinking: bool = True,
    require_eduardo: bool = False,
) -> dict[str, bool]:
    """Install visible-text cleaning & student unclosed-tag STOP hooks across ALL EduardoRL boundaries:
      1. ``EduardoInteraction._flip_perspective`` (student live-dialogue payload)
      2. ``eduardo.reward_function.eduardo_reward_func`` (entry student unclosed-tag STOP before scoring,
         while preserving raw ``msgs`` for ``_analyze_teacher_turn`` thinking-token decay)
      3. ``eduardo.metrics.judge_quality.majority_vote`` (sanitizes & asserts actual judge payload)
      4. ``eduardo.metrics.correctness._build_final_attempt_messages`` (sanitizes & asserts actual
         post-test student payload)
    """
    status = {
        "interaction_hooked": False,
        "reward_hooked": False,
        "judge_quality_hooked": False,
        "correctness_hooked": False,
    }

    # 1. Student live dialogue: EduardoInteraction._flip_perspective
    if interaction_cls is None:
        try:
            from eduardo.eduardo_interaction import EduardoInteraction as interaction_cls
        except Exception as exc:
            if require_eduardo:
                raise RuntimeError(f"Failed to import EduardoInteraction for payload hook: {exc}") from exc
            interaction_cls = None
    if interaction_cls is not None:
        @staticmethod
        def _checked_flip_perspective(student_system: str, messages: list[dict]) -> list[dict]:
            return prepare_student_payload(student_system, messages, assume_thinking=assume_thinking)

        _checked_flip_perspective._t074_sanitized_hook = True  # type: ignore[attr-defined]
        interaction_cls._flip_perspective = _checked_flip_perspective
        status["interaction_hooked"] = True

    # 2. Reward entry: eduardo_reward_func
    if reward_module is None:
        try:
            import eduardo.reward_function as reward_module
        except Exception as exc:
            if require_eduardo:
                raise RuntimeError(f"Failed to import eduardo.reward_function for payload hook: {exc}") from exc
            reward_module = None
    if reward_module is not None:
        orig_fn = getattr(reward_module, "eduardo_reward_func", None)
        if orig_fn is not None and not getattr(orig_fn, "_t074_sanitized_hook", False):
            async def _wrapped_reward_func(*args, **kwargs):
                msgs = _extract_reward_messages(args, kwargs)
                token = None
                if msgs is not None:
                    # Inbox #34 hard stop: check student unclosed tags FIRST so lesson is NEVER scored
                    for idx, m in enumerate(msgs):
                        if str(m.get("role") or "") == "user":
                            check_student_unclosed_tag(str(m.get("content") or ""), context=f"reward_entry[{idx}]")
                    enable_thinking = bool(kwargs.get("enable_thinking", assume_thinking))
                    sanitized_judge = prepare_judge_payload(msgs, assume_thinking=enable_thinking)
                    token = _CURRENT_SANITIZED_JUDGE_MSGS.set(sanitized_judge)
                try:
                    # Preserve original raw `msgs` so reward_function.py:723 `_analyze_teacher_turn`
                    # still computes exact thinking-token counts and decay.
                    return await orig_fn(*args, **kwargs)
                finally:
                    if token is not None:
                        _CURRENT_SANITIZED_JUDGE_MSGS.reset(token)

            _wrapped_reward_func._t074_sanitized_hook = True  # type: ignore[attr-defined]
            reward_module.eduardo_reward_func = _wrapped_reward_func
        if getattr(reward_module, "eduardo_reward_func", None) is not None:
            status["reward_hooked"] = True

    # 3. Judge boundary: judge_quality.majority_vote
    if judge_quality_module is None:
        try:
            import eduardo.metrics.judge_quality as judge_quality_module
        except Exception as exc:
            if require_eduardo:
                raise RuntimeError(f"Failed to import eduardo.metrics.judge_quality for payload hook: {exc}") from exc
            judge_quality_module = None
    if judge_quality_module is not None:
        orig_mv = getattr(judge_quality_module, "majority_vote", None)
        if orig_mv is not None and not getattr(orig_mv, "_t074_sanitized_hook", False):
            async def _wrapped_majority_vote(*args, **kwargs):
                has_kw_msgs = "messages" in kwargs
                raw_msgs = kwargs["messages"] if has_kw_msgs else (args[0] if args else [])
                # Always enforce student unclosed-tag check immediately
                for idx, m in enumerate(raw_msgs):
                    if str(m.get("role") or "") == "user":
                        check_student_unclosed_tag(str(m.get("content") or ""), context=f"majority_vote[{idx}]")
                ctx_clean = _CURRENT_SANITIZED_JUDGE_MSGS.get()
                if ctx_clean is not None and len(ctx_clean) == len(raw_msgs):
                    clean_msgs = [dict(m) for m in ctx_clean]
                else:
                    # Standalone call (or after strip_teacher_controls): strip <think>, <cs_bsp_memory>,
                    # [Spine]/[State]/[Phase]/[Plan], and <end_of_conversation> without wiping already-stripped text.
                    clean_msgs = prepare_judge_payload(raw_msgs, assume_thinking=False)
                assert_messages_no_private_tags(clean_msgs, perspective="judge", context="judge_quality.majority_vote")
                if has_kw_msgs:
                    new_kwargs = dict(kwargs)
                    new_kwargs["messages"] = clean_msgs
                    return await orig_mv(*args, **new_kwargs)
                new_args = (clean_msgs, *args[1:])
                return await orig_mv(*new_args, **kwargs)

            _wrapped_majority_vote._t074_sanitized_hook = True  # type: ignore[attr-defined]
            judge_quality_module.majority_vote = _wrapped_majority_vote
        if getattr(judge_quality_module, "majority_vote", None) is not None:
            status["judge_quality_hooked"] = True

    # 4. Post-test student boundary: correctness._build_final_attempt_messages
    if correctness_module is None:
        try:
            import eduardo.metrics.correctness as correctness_module
        except Exception as exc:
            if require_eduardo:
                raise RuntimeError(f"Failed to import eduardo.metrics.correctness for payload hook: {exc}") from exc
            correctness_module = None
    if correctness_module is not None:
        orig_build = getattr(correctness_module, "_build_final_attempt_messages", None)
        if orig_build is not None and not getattr(orig_build, "_t074_sanitized_hook", False):
            def _wrapped_build_final_attempt_messages(*args, **kwargs):
                raw_msgs = kwargs.get("messages") if "messages" in kwargs else (args[0] if args else [])
                omit_teacher_turns = bool(
                    kwargs.get("omit_teacher_turns", args[3] if len(args) > 3 else False)
                )
                # Check all student turns first -> unclosed tag raises StudentUnclosedTagStopError immediately
                raw_teacher_turns: list[str] = []
                for idx, m in enumerate(raw_msgs):
                    role = str(m.get("role") or "")
                    content = str(m.get("content") or "")
                    if role == "user":
                        sanitize_student_visible_text(content, context=f"final_attempt.student[{idx}]")
                    elif role == "assistant":
                        raw_teacher_turns.append(content)

                out = orig_build(*args, **kwargs)
                cleaned_out: list[dict[str, Any]] = []
                t_idx = 0
                last_idx = len(out) - 1
                for i, msg in enumerate(out):
                    role = str(msg.get("role") or "")
                    content = str(msg.get("content") or "")
                    if role == "system" or i == last_idx:
                        cleaned_out.append(dict(msg))
                    elif role == "assistant":
                        # Flipped student turn
                        c = sanitize_student_visible_text(content, context=f"final_attempt.out_student[{i}]")
                        cleaned_out.append({**msg, "content": c})
                    elif role == "user":
                        # Flipped teacher turn
                        if omit_teacher_turns and content == "(hidden)":
                            cleaned_out.append(dict(msg))
                        elif t_idx < len(raw_teacher_turns):
                            c = sanitize_teacher_visible_text(
                                raw_teacher_turns[t_idx],
                                assume_thinking=assume_thinking,
                                context=f"final_attempt.teacher[{t_idx}]",
                            )
                            cleaned_out.append({**msg, "content": c})
                        else:
                            c = sanitize_teacher_visible_text(
                                content,
                                assume_thinking=False,
                                context=f"final_attempt.out_teacher[{i}]",
                            )
                            cleaned_out.append({**msg, "content": c})
                        t_idx += 1
                    else:
                        cleaned_out.append(dict(msg))
                assert_messages_no_private_tags(
                    cleaned_out,
                    perspective="student",
                    context="correctness._build_final_attempt_messages",
                )
                return cleaned_out

            _wrapped_build_final_attempt_messages._t074_sanitized_hook = True  # type: ignore[attr-defined]
            correctness_module._build_final_attempt_messages = _wrapped_build_final_attempt_messages
        if getattr(correctness_module, "_build_final_attempt_messages", None) is not None:
            status["correctness_hooked"] = True

    return status


# ---------------------------------------------------------------------------
# B1: Real veRL DataParallelPPOActor & ActorRolloutRefWorker thin probes
# ---------------------------------------------------------------------------

def _get_t074_actor_state(actor_self: Any) -> dict[str, Any]:
    st = getattr(actor_self, "_t074_probe_state", None)
    if st is None:
        st = {
            "optim_step_count": 0,
            "first_clip_done": False,
            "first_clip_verification": None,
            "param_accounting_init": None,
            "param_accounting_after_bwd": None,
            "last_adamw_check": None,
            "last_step_cpu_adamw_s": 0.0,
            "last_step_fwd_bwd_s": 0.0,
            "total_cpu_adamw_s": 0.0,
            "total_fwd_bwd_s": 0.0,
            "minibatches_checked": 0,
        }
        actor_self._t074_probe_state = st
    return st


def _check_dataproto_minibatch_advantages(data: Any, ppo_mini_batch_size: int, step_hint: int) -> None:
    """Validate each minibatch's advantages before backward; all-zero raises ZeroAdvantageStop ('没验到')."""
    batch = getattr(data, "batch", None)
    if batch is None or "advantages" not in batch:
        return
    adv = batch["advantages"]
    n = int(adv.shape[0]) if hasattr(adv, "shape") and len(adv.shape) > 0 else 0
    if n == 0:
        check_minibatch_advantages_global(adv, step=step_hint, minibatch_idx=0)
        return
    # Split into minibatches matching DataParallelPPOActor.update_policy
    mb_sz = max(1, int(ppo_mini_batch_size))
    if n >= mb_sz and n % mb_sz == 0:
        n_mbs = n // mb_sz
        for idx in range(n_mbs):
            sub = adv[idx * mb_sz : (idx + 1) * mb_sz]
            check_minibatch_advantages_global(sub, step=step_hint, minibatch_idx=idx)
    else:
        check_minibatch_advantages_global(adv, step=step_hint, minibatch_idx=0)


def install_dp_actor_probes(
    *,
    dp_actor_cls: Any = None,
    require_verl: bool = False,
) -> dict[str, bool]:
    """Wrap ``DataParallelPPOActor.update_policy`` & ``_optimizer_step`` (``dp_actor.py:391-422,509-665``).

    Genuinely wires Audit Item 5 into real veRL actor workers:
      - Zero LoRA + trainable/grad-bearing param counts (vision tower isolated)
      - Zero-advantage minibatch -> ``ZeroAdvantageStop`` (``"没验到"``)
      - First-clip independent FP64 global norm via ``torch.distributed.all_reduce(..., SUM)``
      - Intercepts ``dp_actor.py:410-412`` non-finite silent skipped optimizer update (raises!)
      - Verifies CPU AdamW moments (CPU, finite, non-zero), step count, and FP32 sample delta
      - Splits ``fwd_bwd`` vs ``cpu_adamw`` timing into returned metrics
    """
    status = {"update_policy_hooked": False, "optimizer_step_hooked": False}
    if dp_actor_cls is None:
        try:
            from verl.workers.actor.dp_actor import DataParallelPPOActor as dp_actor_cls
        except Exception as exc:
            if require_verl:
                raise RuntimeError(f"Failed to import DataParallelPPOActor for runtime probes: {exc}") from exc
            return status

    orig_opt_step = getattr(dp_actor_cls, "_optimizer_step", None)
    if orig_opt_step is not None and not getattr(orig_opt_step, "_t074_probe_hooked", False):
        def _probed_optimizer_step(self):
            st = _get_t074_actor_state(self)
            named_params = list(self.actor_module.named_parameters())
            bwd_info = inspect_model_parameters(named_params)
            if st["param_accounting_after_bwd"] is None:
                st["param_accounting_after_bwd"] = bwd_info

            ind_norm: Optional[float] = None
            if not st["first_clip_done"]:
                ind_norm = independent_grad_l2_norm_fp64(
                    [p for _, p in named_params],
                    all_reduce_sum_fn=getattr(self, "_t074_all_reduce_sum_fn", None),
                    use_dist_all_reduce=True,
                    dist_group=getattr(self, "_t074_dist_group", None),
                )
                if not math.isfinite(ind_norm):
                    raise NonFiniteOrSkippedUpdateError(
                        "nonfinite_grad_before_clip",
                        f"Independent FP64 grad norm before first clip is non-finite: {ind_norm}",
                        details={"independent_norm": ind_norm},
                    )

            pre_snap = snapshot_fp32_param_samples(
                named_params, max_elems_per_tensor=MAX_SYNC_PROBE_COORDS_PER_TENSOR
            )

            # Wrap optimizer.step to catch dp_actor.py:410-412 silent skip on non-finite grad_norm
            opt = self.actor_optimizer
            real_step = opt.step
            step_invocations = {"count": 0}

            def _counted_step(*a, **kw):
                step_invocations["count"] += 1
                return real_step(*a, **kw)

            opt.step = _counted_step
            t0 = time.monotonic()
            try:
                grad_norm = orig_opt_step(self)
            finally:
                opt.step = real_step
            dt = max(0.0, time.monotonic() - t0)
            st["last_step_cpu_adamw_s"] += dt
            st["total_cpu_adamw_s"] += dt

            fw_norm = float(grad_norm.item()) if hasattr(grad_norm, "item") else float(grad_norm)
            if not math.isfinite(fw_norm):
                raise NonFiniteOrSkippedUpdateError(
                    "nonfinite_grad_norm_skipped_update",
                    f"Intercepted dp_actor.py:410-412 non-finite grad_norm ({fw_norm}); halting instead of silent skip.",
                    details={"framework_norm": fw_norm},
                )
            if step_invocations["count"] != 1:
                raise NonFiniteOrSkippedUpdateError(
                    "optimizer_step_silently_skipped",
                    f"optimizer.step() was invoked {step_invocations['count']} times (expected 1); "
                    f"grad_norm={fw_norm}. Halting instead of silent skip.",
                    details={"step_invocations": step_invocations["count"], "framework_norm": fw_norm},
                )

            if not st["first_clip_done"]:
                clip_check = verify_first_clip_grad_norm(
                    framework_norm=fw_norm,
                    independent_norm=float(ind_norm),
                    rtol=CLIP_NORM_RTOL,
                    atol=CLIP_NORM_ATOL,
                )
                st["first_clip_verification"] = clip_check
                st["first_clip_done"] = True
            elif fw_norm <= 0.0:
                raise NonFiniteOrSkippedUpdateError(
                    "nonpositive_grad_norm",
                    f"Non-positive grad_norm after backward: {fw_norm}",
                    details={"framework_norm": fw_norm},
                )

            st["optim_step_count"] += 1
            adam_check = verify_cpu_adamw_update(
                optimizer=opt,
                named_parameters=named_params,
                pre_snapshot=pre_snap,
                expected_step_count=st["optim_step_count"],
                max_elems_per_tensor=MAX_SYNC_PROBE_COORDS_PER_TENSOR,
            )
            st["last_adamw_check"] = adam_check
            st["minibatches_checked"] += 1
            return grad_norm

        _probed_optimizer_step._t074_probe_hooked = True  # type: ignore[attr-defined]
        dp_actor_cls._optimizer_step = _probed_optimizer_step
    if getattr(dp_actor_cls, "_optimizer_step", None) is not None:
        status["optimizer_step_hooked"] = True

    orig_update_policy = getattr(dp_actor_cls, "update_policy", None)
    if orig_update_policy is not None and not getattr(orig_update_policy, "_t074_probe_hooked", False):
        def _probed_update_policy(self, data):
            st = _get_t074_actor_state(self)
            named_params = list(self.actor_module.named_parameters())
            if st["param_accounting_init"] is None:
                st["param_accounting_init"] = inspect_model_parameters(named_params)

            cfg = getattr(self, "config", None)
            ppo_mb = int(getattr(cfg, "ppo_mini_batch_size", PPO_MINI_BATCH_SIZE)) if cfg is not None else PPO_MINI_BATCH_SIZE
            step_hint = (st["optim_step_count"] // max(1, TRAIN_BATCH_SIZE // PPO_MINI_BATCH_SIZE)) + 1
            _check_dataproto_minibatch_advantages(data, ppo_mb, step_hint)

            st["last_step_cpu_adamw_s"] = 0.0
            t0 = time.monotonic()
            metrics = orig_update_policy(self, data)
            total_dt = max(0.0, time.monotonic() - t0)
            cpu_adamw_s = float(st["last_step_cpu_adamw_s"])
            fwd_bwd_s = max(0.0, total_dt - cpu_adamw_s)
            st["last_step_fwd_bwd_s"] = fwd_bwd_s
            st["total_fwd_bwd_s"] += fwd_bwd_s

            if isinstance(metrics, dict):
                metrics["t074/timing_fwd_bwd_s"] = round(fwd_bwd_s, 4)
                metrics["t074/timing_cpu_adamw_s"] = round(cpu_adamw_s, 4)
                metrics["t074/optim_step_count"] = int(st["optim_step_count"])
                metrics["t074/first_clip_passed"] = 1.0 if (st["first_clip_verification"] or {}).get("passed") else 0.0
                if st["param_accounting_after_bwd"] is not None:
                    pa = st["param_accounting_after_bwd"]
                    metrics["t074/trainable_params"] = int(pa["trainable_params"])
                    metrics["t074/trainable_vision_params"] = int(pa["trainable_vision_params"])
                    metrics["t074/grad_bearing_params"] = int(pa["grad_bearing_params"])
                    metrics["t074/grad_bearing_vision_params"] = int(pa["grad_bearing_vision_params"])
                if st["last_adamw_check"] is not None:
                    ac = st["last_adamw_check"]
                    metrics["t074/adamw_moments_on_cpu"] = 1.0 if ac["moments_on_cpu"] else 0.0
                    metrics["t074/changed_fp32_elements"] = int(ac["changed_fp32_elements"])
            return metrics

        _probed_update_policy._t074_probe_hooked = True  # type: ignore[attr-defined]
        dp_actor_cls.update_policy = _probed_update_policy
    if getattr(dp_actor_cls, "update_policy", None) is not None:
        status["update_policy_hooked"] = True

    return status


def install_fsdp_worker_probes(
    *,
    worker_cls: Any = None,
    require_verl: bool = False,
) -> dict[str, bool]:
    """Attach sampled-only training weight readback & probe report RPCs onto ``ActorRolloutRefWorker``."""
    status = {"worker_hooked": False}
    if worker_cls is None:
        try:
            from verl.workers.fsdp_workers import ActorRolloutRefWorker as worker_cls
        except Exception as exc:
            if require_verl:
                raise RuntimeError(f"Failed to import ActorRolloutRefWorker for runtime probes: {exc}") from exc
            return status

    if not getattr(worker_cls, "_t074_worker_hooked", False):
        # Do not wrap ``init_model`` here.  veRL's @register decorator writes
        # dispatch metadata directly on the function object.  Replacing it
        # with a plain closure makes RayWorkerGroup drop ``init_model`` from
        # its bound-method table.  Worker hooks below are installed by the
        # real ``worker_process_setup_hook`` and need no init_model wrapper.

        def t074_list_training_param_metadata(self) -> dict[str, int]:
            module = getattr(self, "actor_module_fsdp", None) or getattr(getattr(self, "actor", None), "actor_module", None)
            if module is None:
                return {}
            return {name: int(p.numel()) for name, p in module.named_parameters()}

        def t074_read_sampled_training_weights(
            self,
            probe_coords: Mapping[str, Sequence[int]],
            target_dtype_str: str = "torch.bfloat16",
        ) -> dict[str, Any]:
            import torch

            dtype_map = {
                "torch.bfloat16": torch.bfloat16,
                "bfloat16": torch.bfloat16,
                "torch.float16": torch.float16,
                "float16": torch.float16,
                "torch.float32": torch.float32,
                "float32": torch.float32,
            }
            dt = dtype_map.get(str(target_dtype_str), torch.bfloat16)
            module = getattr(self, "actor_module_fsdp", None) or getattr(getattr(self, "actor", None), "actor_module", None)
            if module is None:
                return {"tensors": {}}
            training_names = [str(name) for name, _ in module.named_parameters()]
            mapping = resolve_parameter_name_mapping(
                list(probe_coords.keys()), training_names, minimum_hits=1
            )
            weights_subset = {
                requested: p
                for actual, p in module.named_parameters()
                for requested, mapped in mapping.items()
                if mapped == str(actual)
            }
            # read_sampled_tensor_slices expects the coordinate keys to match
            # the returned dictionary.  The explicit mapping above avoids the
            # previous silent 0/8 hit when vLLM/HF prefixes differ.
            slices = read_sampled_tensor_slices(
                weights_subset,
                probe_coords,
                target_dtype=dt,
                max_coords_per_tensor=MAX_SYNC_PROBE_COORDS_PER_TENSOR,
            )
            tensors_out: dict[str, dict[str, Any]] = {}
            for name, sliced in slices.items():
                tensors_out[name] = {
                    "dtype": str(sliced.dtype),
                    "numel": int(sliced.numel()),
                    "indices": [int(i) for i in probe_coords[name]],
                    "raw_bytes_hex": sliced.contiguous().view(torch.uint8).numpy().tobytes().hex(),
                }
            return {"tensors": tensors_out}

        def t074_get_probe_report(self) -> dict[str, Any]:
            actor = getattr(self, "actor", None)
            return dict(_get_t074_actor_state(actor)) if actor is not None else {}

        # Decorate with veRL @register when available so RayWorkerGroup exposes RPCs
        try:
            from verl.single_controller.base.decorator import Dispatch, register
            t074_list_training_param_metadata = register(dispatch_mode=Dispatch.ONE_TO_ALL)(
                t074_list_training_param_metadata
            )
            t074_read_sampled_training_weights = register(dispatch_mode=Dispatch.ONE_TO_ALL)(
                t074_read_sampled_training_weights
            )
            t074_get_probe_report = register(dispatch_mode=Dispatch.ONE_TO_ALL)(t074_get_probe_report)
        except Exception:
            pass

        worker_cls.t074_list_training_param_metadata = t074_list_training_param_metadata
        worker_cls.t074_read_sampled_training_weights = t074_read_sampled_training_weights
        worker_cls.t074_get_probe_report = t074_get_probe_report
        worker_cls._t074_worker_hooked = True

    status["worker_hooked"] = True
    return status


# ---------------------------------------------------------------------------
# Protocol & ProbeSessionRunner (NO full-model .clone(), distributed all_reduce)
# ---------------------------------------------------------------------------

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
    """Formal orchestration engine for the 1–2 step T-074 full-parameter DPPO verification probe.

    Uses O(1)-memory sampled weight readback (<=64 indices/layer, <=8 layers) — NEVER calls
    full-model ``.clone()`` on 27B tensors — and supports distributed ``all_reduce`` for FP64 norm.
    """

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
        max_sync_probe_layers: int = MAX_SYNC_PROBE_LAYERS,
        max_sync_probe_coords: int = MAX_SYNC_PROBE_COORDS_PER_TENSOR,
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
        self.max_sync_probe_layers = max(1, int(max_sync_probe_layers))
        self.max_sync_probe_coords = max(1, min(int(max_sync_probe_coords), MAX_SYNC_PROBE_COORDS_PER_TENSOR))
        self.step_start_monotonic: float = clock_fn()

    def _record_phase(self, step_timings: dict[str, float], phase: str, dt: float) -> None:
        step_timings[phase] = round(step_timings.get(phase, 0.0) + max(0.0, float(dt)), 4)

    def _check_watchdog(self) -> None:
        if self.watchdog is not None:
            self.watchdog.check_or_raise()

    def _read_sampled_rollout(self, probe_coords: Mapping[str, Sequence[int]]) -> dict[str, Any]:
        fn = getattr(self.backend, "read_sampled_rollout_weights", None)
        if callable(fn):
            return fn(probe_coords)
        return read_sampled_tensor_slices(
            self.backend.get_rollout_loaded_weights_view(),
            probe_coords,
            max_coords_per_tensor=self.max_sync_probe_coords,
        )

    def _read_sampled_training(self, probe_coords: Mapping[str, Sequence[int]]) -> dict[str, Any]:
        fn = getattr(self.backend, "read_sampled_training_weights", None)
        if callable(fn):
            return fn(probe_coords)
        return read_sampled_tensor_slices(
            self.backend.get_training_weights_view(),
            probe_coords,
            max_coords_per_tensor=self.max_sync_probe_coords,
        )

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
            init_named = self.backend.named_parameters()
            result["param_accounting_init"] = inspect_model_parameters(init_named)
            # Fixed O(1)-memory probe coordinates selected once (<=64 indices/layer, ZERO full-model clone)
            probe_coords = build_fixed_probe_coords(
                {name: int(p.numel()) for name, p in init_named},
                max_layers=self.max_sync_probe_layers,
                max_coords_per_tensor=self.max_sync_probe_coords,
            )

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
                for lesson in gen_out.get("lessons", []):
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

                # O(1)-memory sampled pre-sync rollout snapshot (<=64 indices/layer, NO full-model clone!)
                pre_sync_rollout_samples = self._read_sampled_rollout(probe_coords)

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

                    # Independent FP64 global grad-norm (with distributed all_reduce SUM) BEFORE first clipping
                    ind_norm = None
                    if not first_clip_done:
                        ind_norm = independent_grad_l2_norm_fp64(
                            [p for _, p in named_params],
                            all_reduce_sum_fn=getattr(self.backend, "all_reduce_sum_fn", None),
                            use_dist_all_reduce=True,
                        )

                    pre_snap = snapshot_fp32_param_samples(
                        named_params, max_elems_per_tensor=self.max_sync_probe_coords
                    )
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
                        if not (fw_norm > 0.0 and math.isfinite(fw_norm)):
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
                        max_elems_per_tensor=self.max_sync_probe_coords,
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

                # Phase 6: update_weights & sampled-only rollout loaded weight verification (counts only!)
                t0 = self.clock_fn()
                sync_meta = self.backend.sync_weights_to_rollout(step)
                post_step_train_samples = self._read_sampled_training(probe_coords)
                post_sync_rollout_samples = self._read_sampled_rollout(probe_coords)
                sync_check = verify_rollout_sampled_slices(
                    training_post_samples=post_step_train_samples,
                    rollout_pre_samples=pre_sync_rollout_samples,
                    rollout_post_samples=post_sync_rollout_samples,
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
            try:
                (self.layout.run_dir / "probe_summary.json").write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            except OSError:
                pass

        return result


# ---------------------------------------------------------------------------
# B1: Real veRL RayPPOTrainer thin subclass with ALL Audit Item 5 hooks wired
# ---------------------------------------------------------------------------

def _unwrap_ray_or_coro(obj: Any) -> Any:
    """Resolve Ray ObjectRef, asyncio coroutine, or plain return value transparently."""
    if asyncio.iscoroutine(obj):
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    return ex.submit(asyncio.run, obj).result()
            return loop.run_until_complete(obj)
        except RuntimeError:
            return asyncio.run(obj)
    try:
        import ray
        if isinstance(obj, ray.ObjectRef):
            return ray.get(obj)
    except Exception:
        pass
    return obj


def _call_rollout_collective_rpc(async_rollout_manager: Any, method: str, kwargs: dict[str, Any]) -> Any:
    """Invoke ``T074vLLMColocateWorkerExtension`` RPC on replica 0's server handle."""
    replicas = getattr(async_rollout_manager, "rollout_replicas", None) or []
    if not replicas:
        raise WeightSyncVerificationError("no_rollout_replicas", "async_rollout_manager has no rollout_replicas")
    rep0 = replicas[0]
    servers = getattr(rep0, "servers", None) or getattr(async_rollout_manager, "server_handles", None) or []
    server0 = servers[0] if servers else rep0
    rpc_attr = getattr(server0, "collective_rpc", None)
    if rpc_attr is None:
        raise WeightSyncVerificationError("missing_collective_rpc", f"Rollout server handle lacks collective_rpc: {server0}")
    if hasattr(rpc_attr, "remote"):
        raw = _unwrap_ray_or_coro(rpc_attr.remote(method, kwargs=kwargs))
    else:
        raw = _unwrap_ray_or_coro(rpc_attr(method, kwargs=kwargs))
    # vLLM collective_rpc returns a list[worker_result] across TP ranks; take TP rank 0 (replicated weights)
    if isinstance(raw, list) and raw:
        return raw[0]
    return raw


def build_verl_trainer_wrapper(native_trainer_cls: Any) -> Any:
    """Thin subclass of veRL ``RayPPOTrainer`` genuinely wiring ALL Audit Item 5 probes,
    1 Hz watchdog, Step 1 -> Step 2 gate, 7-phase timing, and release hooks (zero edits to T-017/veRL).
    """

    class T074FullParamDPPOTrainer(native_trainer_cls):
        def _save_checkpoint(self):
            raise CheckpointSaveForbiddenError(
                "T074FullParamDPPOTrainer strictly forbids _save_checkpoint (Inbox #34)."
            )

        def _validate(self, *args, **kwargs):
            raise RuntimeError("T074FullParamDPPOTrainer strictly forbids _validate (test_freq=-1, Inbox #34).")

        def _t074_get_config_dict(self) -> Any:
            try:
                from omegaconf import OmegaConf
                if OmegaConf.is_config(self.config):
                    return OmegaConf.to_container(self.config, resolve=True)
            except Exception:
                pass
            return self.config

        def _t074_build_layout_from_config(self, cfg_dict: Mapping[str, Any]) -> IsolatedRunLayout:
            env_vars = cfg_dict["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
            run_dir = Path(str(env_vars["T074_PERMITTED_ROOT"]))
            raytmp = Path(str(env_vars["T074_RAY_TMP"]))
            zmq_dir = Path(str(env_vars["T074_ZMQ_DIR"]))
            return IsolatedRunLayout(
                run_dir=run_dir,
                raytmp=raytmp,
                zmq_dir=zmq_dir,
                tmp_dir=Path(str(env_vars.get("TMPDIR", run_dir / "tmp"))),
                cache_dir=run_dir / "cache",
                triton_cache_dir=Path(str(env_vars.get("TRITON_CACHE_DIR", run_dir / "cache" / "triton"))),
                inductor_cache_dir=Path(str(env_vars.get("TORCHINDUCTOR_CACHE_DIR", run_dir / "cache" / "inductor"))),
                hf_home=Path(str(env_vars.get("HF_HOME", run_dir / "cache" / "hf"))),
                vllm_cache_root=Path(str(env_vars.get("VLLM_CACHE_ROOT", run_dir / "cache" / "vllm"))),
                xdg_cache_home=run_dir / "cache" / "xdg",
                hydra_dir=run_dir / "hydra",
                logs_dir=Path(str(env_vars.get("T074_LOGS_DIR", run_dir / "logs"))),
                conversations_dir=Path(str(env_vars.get("EDUARDO_CONV_DIR", run_dir / "conversations"))),
                queue_metrics_dir=Path(str(env_vars.get("EDU_QUEUE_METRICS_DIR", run_dir / "queue-metrics"))),
                spill_forbidden_dir=run_dir / "ray_spill_forbidden",
            )

        def fit(self):
            clock_fn = getattr(self, "t074_clock_fn", time.monotonic)
            run_t0 = clock_fn()
            step_start_holder = [run_t0]
            external_step_start_hook = getattr(self, "t074_step_start_hook", None)
            external_step_start_file = None
            release_deadline_s = float(getattr(self, "t074_release_deadline_s", RELEASE_DEADLINE_S))
            release_margin_s = float(getattr(self, "t074_release_margin_s", RELEASE_SAFETY_MARGIN_S))
            require_verl = bool(getattr(self, "t074_require_verl", True))

            cfg_dict = self._t074_get_config_dict()
            layout = self._t074_build_layout_from_config(cfg_dict)
            permitted_roots = (layout.run_dir, layout.raytmp)
            external_step_start_file = layout.run_dir / "t074_step_start.monotonic"

            def _publish_step_start(value: float) -> None:
                try:
                    external_step_start_file.parent.mkdir(parents=True, exist_ok=True)
                    tmp = external_step_start_file.with_suffix(".tmp")
                    tmp.write_text(f"{float(value):.9f}\n", encoding="ascii")
                    tmp.replace(external_step_start_file)
                except OSError:
                    pass
                if callable(external_step_start_hook):
                    external_step_start_hook(float(value))

            _publish_step_start(run_t0)

            summary: dict[str, Any] = {
                "status": "initializing",
                "stop_reason": None,
                "framework_failed": False,
                "steps_completed": 0,
                "max_steps": int(cfg_dict["trainer"]["total_training_steps"]),
                "step1_new_weights_loaded_on_rollout": False,
                "step1_new_weights_used_in_next_step": False,
                "step1_gate": None,
                "old_log_prob_exercised": False,
                "param_accounting_after_bwd": None,
                "first_clip_verification": None,
                "last_adamw_check": None,
                "steps": [],
                "phase_timings_total_s": {p: 0.0 for p in TIMING_PHASES},
                "cpu_threads": None,
                "rlimit_core": None,
                "watchdog_summary": None,
                "cleanup_summary": None,
                "post_release_gpu_check": None,
                "unauthorized_checkpoints_found": [],
                "real_verl_hooks_wired": True,
            }
            self.t074_probe_summary = summary

            watchdog: Optional[OneHzResourceWatchdog] = getattr(self, "t074_watchdog", None)
            if watchdog is None and getattr(self, "t074_enable_live_watchdog", True):
                wd_log = layout.logs_dir / "watchdog_1hz.jsonl"
                layout.logs_dir.mkdir(parents=True, exist_ok=True)
                collector = make_live_snapshot_collector(
                    run_start_monotonic=run_t0,
                    get_step_start_monotonic=lambda: step_start_holder[0],
                    ephemeral_dirs=(layout.tmp_dir, layout.cache_dir, layout.raytmp, layout.zmq_dir),
                    clock_fn=clock_fn,
                )
                watchdog = OneHzResourceWatchdog(
                    sample_fn=collector,
                    log_path=wd_log,
                    limits=WatchdogLimits(release_deadline_s=release_deadline_s),
                )

            def _check_wd() -> None:
                if watchdog is not None:
                    watchdog.check_or_raise()

            def _add_phase(phase: str, dt: float) -> None:
                summary["phase_timings_total_s"][phase] = round(
                    summary["phase_timings_total_s"][phase] + max(0.0, float(dt)), 4
                )

            # Save originals to restore cleanly
            orig_gen = getattr(self.async_rollout_manager, "generate_sequences", None)
            orig_old_lp = getattr(self, "_compute_old_log_prob", None)
            orig_update_actor = getattr(self, "_update_actor", None)
            orig_update_weights = getattr(self.checkpoint_manager, "update_weights", None)
            orig_compute_reward = getattr(self, "_compute_reward_colocate", None)

            probe_coords_holder: dict[str, Any] = {"coords": None, "pre_rollout": None}
            current_step_rec: dict[str, Any] = {}

            try:
                # Startup guards & real hooks
                summary["rlimit_core"] = list(disable_core_dumps())
                install_checkpoint_save_traps(trainer_cls=native_trainer_cls)
                install_eduardo_payload_hooks(
                    interaction_cls=getattr(self, "t074_interaction_cls", None),
                    reward_module=getattr(self, "t074_reward_module", None),
                    judge_quality_module=getattr(self, "t074_judge_quality_module", None),
                    correctness_module=getattr(self, "t074_correctness_module", None),
                )
                patch_verl_zmq_both_ends(
                    layout.zmq_dir,
                    permitted_roots=permitted_roots,
                    server_adapter_cls=getattr(self, "t074_server_adapter_cls", None),
                    worker_ext_cls=getattr(self, "t074_worker_ext_cls", None),
                    require_verl=require_verl,
                )
                patch_verl_collective_rpc_return(
                    http_server_cls=getattr(self, "t074_http_server_cls", None),
                    require_verl=False,
                )
                install_dp_actor_probes(
                    dp_actor_cls=getattr(self, "t074_dp_actor_cls", None),
                    require_verl=require_verl,
                )
                install_fsdp_worker_probes(
                    worker_cls=getattr(self, "t074_fsdp_worker_cls", None),
                    require_verl=require_verl,
                )
                summary["config_assertions"] = assert_resolved_probe_config(
                    cfg_dict, permitted_roots=permitted_roots
                )
                replicas = len(self.async_rollout_manager.rollout_replicas)
                tp = int(cfg_dict["actor_rollout_ref"]["rollout"]["tensor_model_parallel_size"])
                summary["rollout_topology"] = assert_rollout_topology(replicas, tp, len(TUTOR_GPUS))
                target_threads = int(
                    cfg_dict["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"].get("T074_TARGET_CPU_THREADS", 32)
                )
                summary["cpu_threads"] = apply_and_record_cpu_threads(
                    target_threads=target_threads, strict=False
                )

                if watchdog is not None:
                    watchdog.start()

                def _ensure_probe_coords() -> dict[str, list[int]]:
                    if probe_coords_holder["coords"] is not None:
                        return probe_coords_holder["coords"]
                    meta = _call_rollout_collective_rpc(
                        self.async_rollout_manager, "t074_list_rollout_param_metadata", {}
                    )
                    numel_map = {str(k): int(v["numel"]) for k, v in (meta or {}).items()}
                    coords = build_fixed_probe_coords(
                        numel_map,
                        max_layers=MAX_SYNC_PROBE_LAYERS,
                        max_coords_per_tensor=MAX_SYNC_PROBE_COORDS_PER_TENSOR,
                    )
                    if not coords:
                        raise WeightSyncVerificationError(
                            "empty_rollout_metadata",
                            "Rollout t074_list_rollout_param_metadata returned 0 probeable parameters.",
                        )
                    probe_coords_holder["coords"] = coords
                    return coords

                # Hook 1: generate_sequences -> gen timing + watchdog + Step 2 new-weight usage tracking
                if orig_gen is not None:
                    def _hooked_gen(gen_batch):
                        _check_wd()
                        step_start_holder[0] = clock_fn()
                        _publish_step_start(step_start_holder[0])
                        step_num = int(getattr(self, "global_steps", 0))
                        current_step_rec.clear()
                        current_step_rec.update({"step": step_num, "timings_s": {p: 0.0 for p in TIMING_PHASES}})
                        t0 = clock_fn()
                        out = orig_gen(gen_batch)
                        dt = clock_fn() - t0
                        _add_phase("gen", dt)
                        current_step_rec["timings_s"]["gen"] = round(dt, 4)
                        # ray_trainer.fit() sleeps rollout replicas immediately
                        # after generate_sequences().  Capture the pre-sync
                        # sample before sleep_replicas() releases the mapped
                        # weight memory.  Reading in _compute_old_log_prob is
                        # too late and is rejected by real vLLM workers.
                        if probe_coords_holder["pre_rollout"] is None:
                            coords = _ensure_probe_coords()
                            pre_rpc = _call_rollout_collective_rpc(
                                self.async_rollout_manager,
                                "t074_read_sampled_weights",
                                {"probe_coords": coords, "max_coords_per_tensor": MAX_SYNC_PROBE_COORDS_PER_TENSOR},
                            )
                            probe_coords_holder["pre_rollout"] = decode_rpc_sampled_weights(pre_rpc)
                        # If Step 1 weights were verified loaded and we are now generating Step 2, record usage
                        if step_num >= 2 and summary["step1_new_weights_loaded_on_rollout"]:
                            summary["step1_new_weights_used_in_next_step"] = True
                            current_step_rec["rollout_used_step1_updated_weights"] = True
                        _check_wd()
                        return out
                    self.async_rollout_manager.generate_sequences = _hooked_gen

                # Hook 2: reward/judge_grade timing (if colocate reward hook exists)
                if orig_compute_reward is not None:
                    def _hooked_reward(batch):
                        _check_wd()
                        t0 = clock_fn()
                        out = orig_compute_reward(batch)
                        dt = clock_fn() - t0
                        _add_phase("judge_grade", dt)
                        if "timings_s" in current_step_rec:
                            current_step_rec["timings_s"]["judge_grade"] = round(dt, 4)
                        _check_wd()
                        return out
                    self._compute_reward_colocate = _hooked_reward
                else:
                    # In veRL colocate mode reward/judge executes inline in
                    # generate_sequences.  Do not present a misleading zero
                    # as an unmeasured seventh phase.
                    summary["judge_grade_timing_note"] = "inlined_in_generate_sequences"

                # Hook 3: _compute_old_log_prob -> old_log_prob timing + proof path exercised
                if orig_old_lp is not None:
                    def _hooked_old_lp(batch):
                        _check_wd()
                        t0 = clock_fn()
                        out = orig_old_lp(batch)
                        dt = clock_fn() - t0
                        _add_phase("old_log_prob", dt)
                        summary["old_log_prob_exercised"] = True
                        if "timings_s" in current_step_rec:
                            current_step_rec["timings_s"]["old_log_prob"] = round(dt, 4)
                        _check_wd()
                        return out
                    self._compute_old_log_prob = _hooked_old_lp

                # Hook 4: _update_actor -> fwd_bwd & cpu_adamw timings + worker probe reports
                if orig_update_actor is not None:
                    def _hooked_update_actor(batch):
                        _check_wd()
                        # Driver-side advantage sanity check (also enforced per-minibatch inside DataParallelPPOActor)
                        if hasattr(batch, "batch") and "advantages" in batch.batch:
                            _check_dataproto_minibatch_advantages(
                                batch,
                                int(cfg_dict["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"])
                                * int(cfg_dict["actor_rollout_ref"]["rollout"]["n"]),
                                max(1, int(getattr(self, "global_steps", 1))),
                            )
                        t0 = clock_fn()
                        out = orig_update_actor(batch)
                        total_dt = clock_fn() - t0
                        meta_metrics = getattr(out, "meta_info", {}).get("metrics", {}) if out is not None else {}
                        # Extract split timings reported by DataParallelPPOActor probe
                        def _scalar(val: Any) -> Optional[float]:
                            if isinstance(val, (list, tuple)) and val:
                                return float(val[0])
                            if isinstance(val, (int, float)):
                                return float(val)
                            return None
                        cpu_dt = _scalar(meta_metrics.get("t074/timing_cpu_adamw_s"))
                        fwd_dt = _scalar(meta_metrics.get("t074/timing_fwd_bwd_s"))
                        if cpu_dt is None or fwd_dt is None:
                            fwd_dt = total_dt
                            cpu_dt = 0.0
                        _add_phase("fwd_bwd", fwd_dt)
                        _add_phase("cpu_adamw", cpu_dt)
                        if "timings_s" in current_step_rec:
                            current_step_rec["timings_s"]["fwd_bwd"] = round(fwd_dt, 4)
                            current_step_rec["timings_s"]["cpu_adamw"] = round(cpu_dt, 4)
                        # Pull detailed worker probe report (rank 0) when available
                        wg = getattr(self, "actor_rollout_wg", None)
                        if wg is not None and hasattr(wg, "t074_get_probe_report"):
                            rep = _unwrap_ray_or_coro(wg.t074_get_probe_report())
                            rep0 = rep[0] if isinstance(rep, list) and rep else rep
                            if isinstance(rep0, Mapping):
                                if rep0.get("param_accounting_after_bwd"):
                                    summary["param_accounting_after_bwd"] = rep0["param_accounting_after_bwd"]
                                if rep0.get("first_clip_verification"):
                                    summary["first_clip_verification"] = rep0["first_clip_verification"]
                                if rep0.get("last_adamw_check"):
                                    summary["last_adamw_check"] = rep0["last_adamw_check"]
                        _check_wd()
                        return out
                    self._update_actor = _hooked_update_actor

                # Hook 5: checkpoint_manager.update_weights -> sampled rollout verification + Step 1 gate
                if orig_update_weights is not None:
                    def _hooked_update_weights(global_steps: int, *a, **kw):
                        _check_wd()
                        if int(global_steps) <= 0:
                            return orig_update_weights(global_steps, *a, **kw)
                        coords = _ensure_probe_coords()
                        if probe_coords_holder["pre_rollout"] is None:
                            pre_rpc = _call_rollout_collective_rpc(
                                self.async_rollout_manager,
                                "t074_read_sampled_weights",
                                {"probe_coords": coords, "max_coords_per_tensor": MAX_SYNC_PROBE_COORDS_PER_TENSOR},
                            )
                            probe_coords_holder["pre_rollout"] = decode_rpc_sampled_weights(pre_rpc)
                        t0 = clock_fn()
                        res = orig_update_weights(global_steps, *a, **kw)
                        post_rpc = _call_rollout_collective_rpc(
                            self.async_rollout_manager,
                            "t074_read_sampled_weights",
                            {"probe_coords": coords, "max_coords_per_tensor": MAX_SYNC_PROBE_COORDS_PER_TENSOR},
                        )
                        rollout_post = decode_rpc_sampled_weights(post_rpc)
                        wg = getattr(self, "actor_rollout_wg", None)
                        if wg is None or not hasattr(wg, "t074_read_sampled_training_weights"):
                            raise WeightSyncVerificationError(
                                "missing_training_sampled_readback",
                                "actor_rollout_wg missing t074_read_sampled_training_weights RPC.",
                            )
                        train_rpc = _unwrap_ray_or_coro(
                            wg.t074_read_sampled_training_weights(coords, "torch.bfloat16")
                        )
                        train_rpc0 = train_rpc[0] if isinstance(train_rpc, list) and train_rpc else train_rpc
                        train_post = decode_rpc_sampled_weights(train_rpc0)
                        sync_check = verify_rollout_sampled_slices(
                            training_post_samples=train_post,
                            rollout_pre_samples=probe_coords_holder["pre_rollout"],
                            rollout_post_samples=rollout_post,
                        )
                        dt = clock_fn() - t0
                        _add_phase("update_weights", dt)
                        if "timings_s" in current_step_rec:
                            current_step_rec["timings_s"]["update_weights"] = round(dt, 4)
                        current_step_rec["weight_sync"] = sync_check
                        probe_coords_holder["pre_rollout"] = None

                        step_idx = int(global_steps)
                        summary["steps_completed"] = step_idx
                        summary["steps"].append(dict(current_step_rec))
                        if step_idx == 1 and sync_check.get("loaded_verified"):
                            summary["step1_new_weights_loaded_on_rollout"] = True

                        _check_wd()

                        # Step 1 -> Step 2 admission gate
                        if step_idx == 1 and summary["max_steps"] >= 2:
                            elapsed_now = clock_fn() - run_t0
                            step1_dur = clock_fn() - step_start_holder[0]
                            ev_ok = bool(
                                summary["old_log_prob_exercised"]
                                and (summary["first_clip_verification"] or {}).get("passed") is True
                                and (summary["last_adamw_check"] or {}).get("moments_on_cpu") is True
                                and sync_check.get("loaded_verified") is True
                            )
                            gate = evaluate_step1_gate(
                                step1_evidence_complete=ev_ok,
                                step1_all_passed=ev_ok,
                                elapsed_s=elapsed_now,
                                step1_duration_s=step1_dur,
                                release_deadline_s=release_deadline_s,
                                release_margin_s=release_margin_s,
                            )
                            summary["step1_gate"] = {
                                "allow_step2": gate.allow_step2,
                                "reason": gate.reason,
                                "elapsed_s": round(gate.elapsed_s, 3),
                                "step1_duration_s": round(gate.step1_duration_s, 3),
                                "projected_finish_s": round(gate.projected_finish_s, 3),
                                "release_deadline_s": gate.release_deadline_s,
                                "evidence_complete": gate.evidence_complete,
                            }
                            if not gate.allow_step2:
                                raise _T074CleanStep1Stop(gate)
                        return res
                    self.checkpoint_manager.update_weights = _hooked_update_weights

                ret = super().fit()
                if summary["status"] == "initializing":
                    summary["status"] = (
                        "completed_2_steps" if summary["steps_completed"] >= 2 else "completed_1_step"
                    )
                return ret

            except _T074CleanStep1Stop as exc:
                summary["status"] = "stopped_after_step1"
                summary["stop_reason"] = exc.decision.reason
                summary["framework_failed"] = False
                return summary
            except ZeroAdvantageStop as exc:
                summary["status"] = "not_verified_zero_advantage"
                summary["stop_reason"] = exc.reason_code
                summary["stop_message"] = str(exc)
                summary["framework_failed"] = False
                return summary
            except (StudentUnclosedTagStopError, PrivateTagLeakError, CheckpointSaveForbiddenError, ProbeStopError) as exc:
                summary["status"] = f"stopped_{getattr(exc, 'reason_code', type(exc).__name__)}"
                summary["stop_reason"] = getattr(exc, "reason_code", type(exc).__name__)
                summary["stop_message"] = str(exc)
                summary["framework_failed"] = bool(getattr(exc, "framework_failed", True))
                raise
            except Exception as exc:
                # Never leave the machine-readable summary at
                # ``initializing`` when a Ray/serving failure crosses the
                # trainer boundary.  The external orchestrator still owns
                # process termination and filesystem cleanup.
                summary["status"] = "failed_exception"
                summary["stop_reason"] = type(exc).__name__
                summary["stop_message"] = str(exc)
                summary["framework_failed"] = True
                raise
            finally:
                # Restore patched instance methods
                if orig_gen is not None:
                    self.async_rollout_manager.generate_sequences = orig_gen
                if orig_old_lp is not None:
                    self._compute_old_log_prob = orig_old_lp
                if orig_update_actor is not None:
                    self._update_actor = orig_update_actor
                if orig_update_weights is not None:
                    self.checkpoint_manager.update_weights = orig_update_weights
                if orig_compute_reward is not None:
                    self._compute_reward_colocate = orig_compute_reward

                # Phase 7: stop the in-process watchdog and hand release to the
                # external orchestrator.  A Ray actor must never delete its
                # own raytmp while workers still hold files or CUDA mappings.
                t_rel = clock_fn()
                if watchdog is not None:
                    watchdog.stop()
                    summary["watchdog_summary"] = watchdog.summary()
                release_hook = getattr(self, "t074_release_hook", None)
                if callable(release_hook):
                    try:
                        summary["service_release"] = release_hook()
                    except Exception as exc:
                        summary["service_release"] = {"error": str(exc)}
                summary["release_delegated_to_external_orchestrator"] = True
                _add_phase("release", clock_fn() - t_rel)
                summary["total_elapsed_s"] = round(max(0.0, clock_fn() - run_t0), 4)
                try:
                    layout.run_dir.mkdir(parents=True, exist_ok=True)
                    (layout.run_dir / "probe_summary.json").write_text(
                        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                except OSError:
                    pass

    return T074FullParamDPPOTrainer


def install_real_verl_entrypoint(*, require_verl: bool = True) -> dict[str, Any]:
    """Install the adapter into veRL's real ``main_ppo`` launch chain.

    ``main_ppo.TaskRunner.run`` constructs ``RayPPOTrainer`` from its module
    global, so replacing that global before ``run_ppo(..., task_runner_class)``
    is the only reliable way to ensure the probes run in the real actor path.
    The migration wrapper also checks the post-migration reward block and the
    150+512=662 agent-loop budget.
    """
    try:
        from verl.trainer import main_ppo
    except Exception as exc:
        if require_verl:
            raise RuntimeError(f"Unable to import real verl.trainer.main_ppo: {exc}") from exc
        return {"installed": False, "error": str(exc)}
    native = getattr(main_ppo, "RayPPOTrainer", None)
    if native is None:
        raise RuntimeError("verl.trainer.main_ppo.RayPPOTrainer is missing")
    wrapped = build_verl_trainer_wrapper(native)
    main_ppo.RayPPOTrainer = wrapped
    orig_migrate = getattr(main_ppo, "migrate_legacy_reward_impl", None)
    if callable(orig_migrate) and not getattr(orig_migrate, "_t074_wrapped", False):
        def _migrate_and_assert(config):
            migrated = orig_migrate(config)
            try:
                rw = migrated.reward.custom_reward_function
                visible = int(rw.reward_kwargs.max_tokens_per_turn)
                thinking = int(rw.reward_kwargs.max_thinking_tokens_per_turn)
            except Exception as exc:
                raise RuntimeError("Migrated reward.custom_reward_function is unavailable") from exc
            if (visible, thinking, visible + thinking) != (150, 512, 662):
                raise RuntimeError(f"EduardoAgentLoop budget must be 150+512=662, got {visible}+{thinking}")
            return migrated
        _migrate_and_assert._t074_wrapped = True  # type: ignore[attr-defined]
        main_ppo.migrate_legacy_reward_impl = _migrate_and_assert
    return {"installed": True, "native_trainer": native, "wrapped_trainer": wrapped, "main_ppo": main_ppo}
