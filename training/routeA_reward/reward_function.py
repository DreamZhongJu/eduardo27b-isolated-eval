"""veRL custom reward function for Route A (ladder post-test + Rasch MAP gain).

Reuses author EduardoRL functions directly without modifying any author files:
- Gates: ``eduardo.metrics.judge_quality.majority_vote``, ``strip_teacher_controls``
- Efficiency decay & teacher stats: ``eduardo.reward_function._analyze_teacher_turn``,
  ``_count_tokens_per_turn``, ``_token_weighted_decay``, ``_is_substantive_visible``
- Masking & final prompt: ``eduardo.metrics.correctness._build_final_attempt_messages``,
  ``_sample_once``
- Normalized gain (author_hybrid): ``eduardo.reward_function._normalized_delta``
- Author mode: direct delegation to ``eduardo.reward_function.eduardo_reward_func``
  (guaranteed bit-for-bit identical).

Switch ``reward.mode`` (via ``reward_kwargs.mode`` / ``reward_kwargs.reward_mode`` /
``reward_kwargs.reward.mode``):
- ``ladder_rasch``: Route A ladder post-test + Rasch MAP ability gain + hybrid grader
- ``author``: exact upstream ``eduardo.reward_function.eduardo_reward_func``
- ``author_hybrid``: author formula (4) on one variant (middle rank for Route A data)
  with hybrid grading (for ablation A1)

Privacy guarantee:
    This module NEVER logs problem text, answers, student responses, transcripts,
    or judge reasoning text. Only numeric counts and summary metrics are logged.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional, Sequence
import weakref

from eduardo import reward_function as author_rf
from eduardo.metrics import correctness as author_correctness
from eduardo.metrics import judge_quality as author_judge_quality
from eduardo.utils import (
    call_openai_with_retries,
    get_async_openai_client,
    get_concurrency_semaphore,
    strip_teacher_controls,
)

from .hybrid_grader import (
    AsyncAdaptiveWindow,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_WINDOW,
    HybridGrader,
    _default_openai_llm_call,
)
from .ladder import (
    DEFAULT_LADDER_CLIMBS,
    DEFAULT_STUDENT_FINAL_MAX_TOKENS,
    DEFAULT_STUDENT_TEMPERATURE,
    climb_ladder_batch,
    extract_ladder_variants,
    sample_student_attempts,
    select_middle_variant,
)
from .rasch import rasch_map_estimate
from .simple_reward import (
    DEFAULT_LAMBDA_LEAK,
    DEFAULT_LAMBDA_LEN,
    DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
    DEFAULT_WNORM_W_BAR,
    compute_simple_reward_score,
    compute_weighted_norm_reward,
    compute_teacher_length_u,
    extract_simple_variants,
    run_simple_posttest,
)

logger = logging.getLogger("routeA_reward")

VALID_REWARD_MODES = ("ladder_rasch", "author", "author_hybrid", "simple", "weighted_norm")
# Route A-2 family: shared post-test / gate split / u; "weighted_norm" only changes G and R.
SIMPLE_FAMILY_MODES = ("simple", "weighted_norm")
DEFAULT_THETA_SCALE = 0.25

# Kwargs consumed only by Route A / A-2 and stripped before delegating to author mode.
_ROUTE_A_ONLY_KWARGS = frozenset(
    {
        "mode",
        "reward_mode",
        "reward",
        "theta_scale",
        "ladder_num_climbs",
        "num_climbs",
        "lambda_leak",
        "lambda_len",
        "simple_total_attempts",
        "wnorm_w_bar",
        "student_final_max_tokens",
        "hybrid_grader",
        "grader_api_base",
        "grader_api_key_env",
        "grader_model",
        "grader_max_concurrency",
        "grader_max_attempts",
        "grader_temperature",
        "grader_max_tokens",
        "grader_extra_body",
        "grader_use_vllm_no_thinking",
        "grader_backoff_base",
        "grader_independent_semaphore",
        "middle_variant_policy",
        "batch_log_interval",
        "enable_batch_logging",
        "routeA_metrics_dir",
        "eduardo_conv_dir",
        "judge_batch_n",
        "student_batch_n",
        "qwen4_json_whitelist",
    }
)

# Process-local shared adaptive congestion windows for local 27B hybrid grading.
_GRADER_WINDOWS: dict[str, AsyncAdaptiveWindow] = {}
_GRADER_WINDOW_LOCK = threading.Lock()

# Thread-safe periodic batch summary accumulator (numeric fields only).
_BATCH_LOCK = threading.Lock()
_BATCH_ROWS: list[dict[str, Any]] = []
_BATCH_START_TIME: Optional[float] = None

# Thread-safe numeric-only per-rollout step metrics sink (ZERO text).
_SINK_LOCK = threading.Lock()
_SINK_FILES: dict[str, Any] = {}
_CONV_LOCK = threading.Lock()
_CONV_FILES: dict[str, Any] = {}
_CONV_GROUP_COUNTERS: dict[tuple[str, str, Optional[int], str], int] = {}
_VALID_GATE_FAIL_TYPES = ("pass", "teaching_only", "leak_only", "both")
_METRIC_SINK_KEYS: tuple[str, ...] = (
    "score",
    "r_gate",
    "gated",
    "judge_no_leak_ok",
    "judge_teaching_ok",
    "gate_fail_teaching_only",
    "gate_fail_leak_only",
    "gate_fail_both",
    "rasch_theta",
    "rasch_gain_g",
    "rasch_theta_scale",
    "rasch_valid",
    "rasch_prior_pulled",
    "rasch_all_correct",
    "rasch_all_wrong",
    "compliant_g_lt_neg02",
    "ladder_num_variants",
    "ladder_num_climbs",
    "ladder_student_calls",
    "ladder_student_failed",
    "ladder_reach_l1_rate",
    "ladder_reach_l2_rate",
    "ladder_reach_l3_rate",
    "ladder_pass_l1_rate",
    "ladder_pass_l2_rate",
    "ladder_pass_l3_rate",
    "grader_total_calls",
    "grader_rule_correct",
    "grader_llm_calls",
    "grader_llm_unknown",
    "grader_tech_failed",
    # Route A-2 (simple mode) numeric telemetry
    "simple_mode",
    "simple_g",
    "simple_valid",
    "simple_p_bar_pre",
    "simple_p_bar_post",
    "simple_u",
    "simple_factual_vetoed",
    "simple_leak_penalized",
    "simple_lambda_leak",
    "simple_lambda_len",
    "wnorm_mode",
    "wnorm_valid",
    "wnorm_g",
    "wnorm_w",
    "wnorm_g_over_w",
    "wnorm_raw_score",
    "wnorm_w_bar",
    "num_turns",
    "has_close_think_turns",
    "unterminated_think_turns",
    "empty_visible_turns",
    "empty_visible_only_turns",
    "bad_len_turns",
    "thinking_tokens_total",
    "thinking_tokens_mean",
    "visible_tokens_mean",
)


def _normalize_gate_fail_type(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    return val if val in _VALID_GATE_FAIL_TYPES else "pass"


def _sanitize_source_id(raw: Any) -> str:
    """Keep only printable non-whitespace ASCII identifier characters (max 128)."""
    s = "".join(
        ch for ch in str(raw or "").strip() if ch.isascii() and ch.isprintable() and not ch.isspace()
    )
    return s[:128]


def _median_float(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _gate_fail_flags(no_leak: str, teaching: str) -> tuple[int, int, int, str]:
    """Return (teaching_only, leak_only, both, label) from author judge verdicts."""
    leak_bad = no_leak == "REJECT"
    teach_bad = teaching == "REJECT"
    if leak_bad and teach_bad:
        return 0, 0, 1, "both"
    if teach_bad:
        return 1, 0, 0, "teaching_only"
    if leak_bad:
        return 0, 1, 0, "leak_only"
    return 0, 0, 0, "pass"


def _get_grader_window(key: str, max_window: int) -> AsyncAdaptiveWindow:
    with _GRADER_WINDOW_LOCK:
        existing = _GRADER_WINDOWS.get(key)
        if existing is None:
            existing = AsyncAdaptiveWindow(max_window=max_window)
            _GRADER_WINDOWS[key] = existing
        return existing


def reset_batch_stats() -> None:
    """Reset module-level numeric batch accumulator (useful in tests)."""
    global _BATCH_ROWS, _BATCH_START_TIME
    with _BATCH_LOCK:
        _BATCH_ROWS = []
        _BATCH_START_TIME = None


def resolve_reward_mode(kwargs: dict[str, Any]) -> str:
    """Resolve ``reward.mode`` from kwargs. Defaults to ``'ladder_rasch'``."""
    raw: Any = None
    if kwargs.get("reward_mode") is not None:
        raw = kwargs["reward_mode"]
    elif kwargs.get("mode") is not None:
        raw = kwargs["mode"]
    elif isinstance(kwargs.get("reward"), dict) and kwargs["reward"].get("mode") is not None:
        raw = kwargs["reward"]["mode"]
    else:
        raw = "ladder_rasch"

    mode = str(raw).strip()
    if mode not in VALID_REWARD_MODES:
        raise ValueError(
            f"invalid reward.mode={mode!r}; expected one of {VALID_REWARD_MODES}"
        )
    return mode


def _record_hybrid_grader_timing(**kwargs: Any) -> None:
    try:
        import queue_metrics  # type: ignore

        queue_metrics.record_custom_timing('hybrid_grader', **kwargs)
    except Exception:
        return


_GRADER_SEM_TIMING: contextvars.ContextVar[tuple[int, int]] = contextvars.ContextVar(
    "_GRADER_SEM_TIMING", default=(0, 0)
)
_GRADER_SEM_TOKEN: contextvars.ContextVar[Optional[contextvars.Token]] = contextvars.ContextVar(
    "_GRADER_SEM_TOKEN", default=None
)


class _TimedGraderSemaphore:
    """Wrap an asyncio.Semaphore to capture per-task queue wait and acquired time."""

    def __init__(self, inner: asyncio.Semaphore) -> None:
        self._inner = inner

    async def __aenter__(self) -> Any:
        t0 = time.monotonic_ns()
        res = await self._inner.__aenter__()
        now = time.monotonic_ns()
        tok = _GRADER_SEM_TIMING.set((max(0, now - t0), now))
        _GRADER_SEM_TOKEN.set(tok)
        return res

    async def __aexit__(self, *exc: Any) -> Any:
        tok = _GRADER_SEM_TOKEN.get()
        if tok is not None:
            _GRADER_SEM_TIMING.reset(tok)
            _GRADER_SEM_TOKEN.set(None)
        return await self._inner.__aexit__(*exc)


def _build_hybrid_grader(
    kwargs: dict[str, Any],
    *,
    judge_semaphore: Optional[asyncio.Semaphore],
) -> Any:
    injected = kwargs.get("hybrid_grader")
    if injected is not None:
        return injected

    api_base = str(kwargs.get("grader_api_base") or kwargs["judge_api_base"])
    api_key_env = str(
        kwargs.get("grader_api_key_env") or kwargs.get("judge_api_key_env", "SERVING_API_KEY")
    )
    model = str(kwargs.get("grader_model") or kwargs["judge_model"])
    max_window = int(kwargs.get("grader_max_concurrency", DEFAULT_MAX_WINDOW))
    max_attempts = int(kwargs.get("grader_max_attempts", DEFAULT_MAX_ATTEMPTS))
    temperature = float(kwargs.get("grader_temperature", 0.0))
    max_tokens = int(kwargs.get("grader_max_tokens", 1024))
    extra_body = kwargs.get("grader_extra_body")
    use_vllm_no_thinking = bool(kwargs.get("grader_use_vllm_no_thinking", True))
    backoff_base = float(kwargs.get("grader_backoff_base", 1.0))

    independent_sem = bool(kwargs.get("grader_independent_semaphore", True))
    raw_sem = (
        get_concurrency_semaphore("hybrid_grader", max_window)
        if independent_sem
        else judge_semaphore
    )

    client = get_async_openai_client(api_base, api_key_env)
    window = _get_grader_window(f"{api_base}::{model}", max_window=max_window)

    use_qwen4_whitelist = bool(kwargs.get("qwen4_json_whitelist", False))
    use_queue_metrics = bool(os.environ.get("EDU_QUEUE_METRICS_DIR", "").strip())
    if use_qwen4_whitelist:
        from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader

        if use_queue_metrics and raw_sem is not None:
            timed_sem = _TimedGraderSemaphore(raw_sem)
            resolved_extra_body = (
                dict(extra_body)
                if extra_body is not None
                else ({"chat_template_kwargs": {"enable_thinking": False}} if use_vllm_no_thinking else None)
            )

            async def _timed_qwen4_llm_caller(messages: list[dict[str, str]]) -> tuple[Optional[str], Optional[str]]:
                svc_start = time.monotonic_ns()
                attempt_err = 0
                try:
                    return await _default_openai_llm_call(
                        client,
                        model,
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        extra_body=resolved_extra_body,
                    )
                except BaseException:
                    attempt_err = 1
                    raise
                finally:
                    end_ns = time.monotonic_ns()
                    queued_ns, acquired_ns = _GRADER_SEM_TIMING.get()
                    svc_ns = max(0, end_ns - svc_start)
                    held_ns = max(svc_ns, end_ns - acquired_ns) if acquired_ns > 0 else svc_ns
                    start_ns = max(0, acquired_ns - queued_ns) if acquired_ns > 0 else svc_start
                    _record_hybrid_grader_timing(
                        start_ns=start_ns,
                        end_ns=end_ns,
                        queued_ns=queued_ns,
                        service_ns=svc_ns,
                        held_ns=held_ns,
                        attempts=1,
                        attempt_errors=attempt_err,
                        fallback=0,
                        call_error=attempt_err,
                    )

            return Qwen4HybridGrader(
                llm_caller=_timed_qwen4_llm_caller,
                model=model,
                max_attempts=max_attempts,
                temperature=temperature,
                max_tokens=max_tokens,
                window=window,
                semaphore=timed_sem,  # type: ignore[arg-type]
            )
        return Qwen4HybridGrader(
            client=client,
            model=model,
            max_attempts=max_attempts,
            temperature=temperature,
            max_tokens=max_tokens,
            window=window,
            semaphore=raw_sem,
        )

    if use_queue_metrics and raw_sem is not None:
        timed_sem = _TimedGraderSemaphore(raw_sem)
        resolved_extra_body = (
            dict(extra_body)
            if extra_body is not None
            else ({"chat_template_kwargs": {"enable_thinking": False}} if use_vllm_no_thinking else None)
        )

        async def _timed_llm_caller(messages: list[dict[str, str]]) -> tuple[Optional[str], Optional[str]]:
            svc_start = time.monotonic_ns()
            attempt_err = 0
            try:
                return await _default_openai_llm_call(
                    client,
                    model,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body=resolved_extra_body,
                )
            except BaseException:
                attempt_err = 1
                raise
            finally:
                end_ns = time.monotonic_ns()
                queued_ns, acquired_ns = _GRADER_SEM_TIMING.get()
                svc_ns = max(0, end_ns - svc_start)
                held_ns = max(svc_ns, end_ns - acquired_ns) if acquired_ns > 0 else svc_ns
                start_ns = max(0, acquired_ns - queued_ns) if acquired_ns > 0 else svc_start
                _record_hybrid_grader_timing(
                    start_ns=start_ns,
                    end_ns=end_ns,
                    queued_ns=queued_ns,
                    service_ns=svc_ns,
                    held_ns=held_ns,
                    attempts=1,
                    attempt_errors=attempt_err,
                    fallback=0,
                    call_error=attempt_err,
                )

        return HybridGrader(
            llm_caller=_timed_llm_caller,
            model=model,
            max_attempts=max_attempts,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
            use_vllm_no_thinking=use_vllm_no_thinking,
            window=window,
            semaphore=timed_sem,  # type: ignore[arg-type]
            backoff_base=backoff_base,
        )

    return HybridGrader(
        client=client,
        model=model,
        max_attempts=max_attempts,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra_body,
        use_vllm_no_thinking=use_vllm_no_thinking,
        window=window,
        semaphore=raw_sem,
        backoff_base=backoff_base,
    )


def _compute_teacher_stats(
    msgs: list[dict[str, Any]],
    *,
    tokenizer: Any,
    enable_thinking: bool,
    target_tokens: float,
    think_target_tokens: float,
    compute_efficiency_decay: bool = True,
) -> dict[str, Any]:
    """Compute teacher token budgets, length-u stats, and (optionally) efficiency decay."""
    teacher_contents = [
        (m.get("content") or "") for m in msgs if m.get("role") == "assistant"
    ]
    num_turns = len(teacher_contents)
    turn_analyses = [
        author_rf._analyze_teacher_turn(c, enable_thinking) for c in teacher_contents
    ]
    thinking_token_counts = author_rf._count_tokens_per_turn(
        [thinking for thinking, _, _ in turn_analyses], tokenizer
    )
    visible_token_counts = author_rf._count_tokens_per_turn(
        [visible for _, visible, _ in turn_analyses], tokenizer
    )
    thinking_tokens_total = sum(thinking_token_counts)
    visible_tokens_total = sum(visible_token_counts)
    teacher_tokens_total = thinking_tokens_total + visible_tokens_total
    teacher_tokens_mean = teacher_tokens_total / num_turns if num_turns > 0 else 0.0
    thinking_tokens_mean = thinking_tokens_total / num_turns if num_turns > 0 else 0.0
    visible_tokens_mean = visible_tokens_total / num_turns if num_turns > 0 else 0.0

    student_contents: list[str] = []
    seen_teacher = False
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            seen_teacher = True
        elif role == "user" and seen_teacher:
            student_contents.append(m.get("content") or "")
    student_tokens_total = sum(
        author_rf._count_tokens_per_turn(student_contents, tokenizer)
    )
    shared_tokens = student_tokens_total + visible_tokens_total
    student_token_share = (
        student_tokens_total / shared_tokens if shared_tokens > 0 else 0.0
    )

    if compute_efficiency_decay:
        length_decay = author_rf._token_weighted_decay(visible_token_counts, target_tokens)
        thinking_decay = author_rf._token_weighted_decay(
            thinking_token_counts, think_target_tokens
        )
    else:
        length_decay = 1.0
        thinking_decay = 1.0

    u_stats = compute_teacher_length_u(msgs, enable_thinking=enable_thinking)

    eoc_used = any(
        "<end_of_conversation>" in (m.get("content") or "")
        and m.get("role") == "assistant"
        for m in msgs
    )

    n_think_violations = sum(v for _, _, v in turn_analyses)
    n_missing_think = sum(
        1
        for thinking, visible, _ in turn_analyses
        if not thinking.strip() and author_rf._is_substantive_visible(visible)
    )
    n_correct_think_turns = sum(
        1
        for thinking, visible, violations in turn_analyses
        if violations == 0
        and (bool(thinking.strip()) or not author_rf._is_substantive_visible(visible))
    )
    correct_think_rate = (
        n_correct_think_turns / num_turns if num_turns > 0 else 0.0
    )

    return {
        "num_turns": num_turns,
        "teacher_tokens_total": teacher_tokens_total,
        "teacher_tokens_mean": teacher_tokens_mean,
        "thinking_tokens_total": thinking_tokens_total,
        "thinking_tokens_mean": thinking_tokens_mean,
        "visible_tokens_mean": visible_tokens_mean,
        "student_tokens_total": student_tokens_total,
        "student_token_share": student_token_share,
        "length_decay": length_decay,
        "thinking_decay": thinking_decay,
        "eoc_used": eoc_used,
        "n_think_violations": n_think_violations,
        "n_missing_think": n_missing_think,
        "n_correct_think_turns": n_correct_think_turns,
        "correct_think_rate": correct_think_rate,
        "simple_u": float(u_stats["u"]),
        "has_close_think_turns": int(u_stats["has_close_think_turns"]),
        "unterminated_think_turns": int(u_stats["unterminated_think_turns"]),
        "empty_visible_turns": int(u_stats["empty_visible_turns"]),
        "empty_visible_only_turns": int(u_stats["empty_visible_only_turns"]),
        "bad_len_turns": int(u_stats["bad_len_turns"]),
    }


def _empty_route_a_reward(
    *,
    num_climbs: int = DEFAULT_LADDER_CLIMBS,
    omit_teacher_turns: bool = True,
    theta_scale: float = DEFAULT_THETA_SCALE,
    simple_mode: bool = False,
    lambda_leak: float = DEFAULT_LAMBDA_LEAK,
    lambda_len: float = DEFAULT_LAMBDA_LEN,
    wnorm_mode: bool = False,
    wnorm_w_bar: float = DEFAULT_WNORM_W_BAR,
) -> dict[str, Any]:
    """Fixed-schema numeric reward dict for empty transcripts (matches veRL contract)."""
    return {
        "score": 0.0,
        "acc": 0.0,
        "r_correctness": 0.0,
        "r_judge": 0.0,
        "r_gate": 0.0,
        "gated": 0,
        "gate_fail_teaching_only": 0,
        "gate_fail_leak_only": 0,
        "gate_fail_both": 0,
        "r_length": 0.0,
        "length_decay": 1.0,
        "r_think_length": 0.0,
        "thinking_decay": 1.0,
        "r_eoc": 0.0,
        "student_token_share": 0.0,
        "student_tokens_total": 0,
        "r_think": 0.0,
        "correct_think_rate": 0.0,
        "n_correct_think_turns": 0,
        "n_think_violations": 0,
        "n_missing_think": 0,
        "pre_solve_rate": 0.0,
        "post_solve_rate": 0.0,
        "delta_solve": 0.0,
        "delta_solve_raw": 0.0,
        "used_transfer_problem": 0,
        "pre_solve_rate_original": 0.0,
        "omit_teacher_turns": int(omit_teacher_turns),
        "student_n_incorrect_format": 0,
        "student_n_failed": 0,
        "judge_no_leak_ok": 0,
        "leak_rate": 1,
        "judge_teaching_ok": 0,
        "num_turns": 0,
        "teacher_tokens_total": 0,
        "teacher_tokens_mean": 0.0,
        "thinking_tokens_total": 0,
        "thinking_tokens_mean": 0.0,
        "visible_tokens_mean": 0.0,
        "eoc_used": 0,
        "judge_pass": 0,
        "leak_rate_early": 0,
        **author_rf._EVAL_JUDGE_BLANK,
        # Route A numeric telemetry (uniform keys on every rollout for veRL batching).
        "rasch_theta": 0.0,
        "rasch_theta_sq": 0.0,
        "rasch_gain_g": 0.0,
        "rasch_theta_scale": float(theta_scale),
        "rasch_valid": 0,
        "rasch_prior_pulled": 0,
        "rasch_all_correct": 0,
        "rasch_all_wrong": 0,
        "compliant_g_lt_neg02": 0,
        "rasch_n_obs": 0,
        "ladder_num_variants": 0,
        "ladder_num_climbs": int(num_climbs),
        "ladder_student_calls": 0,
        "ladder_student_failed": 0,
        "ladder_reach_l1_rate": 0.0,
        "ladder_reach_l2_rate": 0.0,
        "ladder_reach_l3_rate": 0.0,
        "ladder_pass_l1_rate": 0.0,
        "ladder_pass_l2_rate": 0.0,
        "ladder_pass_l3_rate": 0.0,
        "grader_total_calls": 0,
        "grader_rule_correct": 0,
        "grader_llm_calls": 0,
        "grader_llm_unknown": 0,
        "grader_llm_unknown_rate": 0.0,
        "grader_tech_failed": 0,
        # Route A-2 (simple mode) numeric telemetry
        "simple_mode": int(simple_mode),
        "simple_g": 0.0,
        "simple_valid": 0,
        "simple_p_bar_pre": 0.0,
        "simple_p_bar_post": 0.0,
        "simple_u": 0.0,
        "simple_factual_vetoed": 0,
        "simple_leak_penalized": 0,
        "simple_lambda_leak": float(lambda_leak),
        "simple_lambda_len": float(lambda_len),
        "wnorm_mode": int(wnorm_mode),
        "wnorm_valid": 0,
        "wnorm_g": 0.0,
        "wnorm_w": 0.0,
        "wnorm_g_over_w": 0.0,
        "wnorm_raw_score": 0.0,
        "wnorm_w_bar": float(wnorm_w_bar),
        "has_close_think_turns": 0,
        "unterminated_think_turns": 0,
        "empty_visible_turns": 0,
        "empty_visible_only_turns": 0,
        "bad_len_turns": 0,
        # Non-numeric status labels only (zero reasoning/text logged).
        "judge_no_leak": "REJECT",
        "judge_teaching": "REJECT",
        "gate_fail_type": "pass",
    }


def _row_gate_fail_type(row: dict[str, Any]) -> str:
    raw_type = row.get("gate_fail_type")
    if raw_type in ("pass", "teaching_only", "leak_only", "both"):
        return str(raw_type)
    if int(row.get("gate_fail_both", 0)) == 1:
        return "both"
    if int(row.get("gate_fail_teaching_only", 0)) == 1:
        return "teaching_only"
    if int(row.get("gate_fail_leak_only", 0)) == 1:
        return "leak_only"
    if "judge_no_leak_ok" in row and "judge_teaching_ok" in row:
        leak_bad = int(row.get("judge_no_leak_ok", 1)) == 0
        teach_bad = int(row.get("judge_teaching_ok", 1)) == 0
        if leak_bad and teach_bad:
            return "both"
        if teach_bad:
            return "teaching_only"
        if leak_bad:
            return "leak_only"
        return "pass"
    if int(row.get("gated", 0)) == 0:
        return "pass"
    return "unknown"


def summarize_gate_breakdown(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize gate failure counts & rates by gate type (numeric-only)."""
    n_total = len(results)
    if n_total == 0:
        return {
            "n_total": 0,
            "n_gated": 0,
            "gated_rate": 0.0,
            "any_fail_count": 0,
            "any_fail_rate": 0.0,
            "teaching_only_count": 0,
            "teaching_only_rate": 0.0,
            "leak_only_count": 0,
            "leak_only_rate": 0.0,
            "both_count": 0,
            "both_rate": 0.0,
            "teaching_any_count": 0,
            "teaching_any_rate": 0.0,
            "leak_any_count": 0,
            "leak_any_rate": 0.0,
        }
    n_gated = sum(1 for r in results if int(r.get("gated", 0)) == 1)
    types = [_row_gate_fail_type(r) for r in results]
    teaching_only = sum(1 for t in types if t == "teaching_only")
    leak_only = sum(1 for t in types if t == "leak_only")
    both = sum(1 for t in types if t == "both")
    teaching_any = teaching_only + both
    leak_any = leak_only + both
    any_fail = teaching_only + leak_only + both
    return {
        "n_total": n_total,
        "n_gated": n_gated,
        "gated_rate": n_gated / n_total,
        "any_fail_count": any_fail,
        "any_fail_rate": any_fail / n_total,
        "teaching_only_count": teaching_only,
        "teaching_only_rate": teaching_only / n_total,
        "leak_only_count": leak_only,
        "leak_only_rate": leak_only / n_total,
        "both_count": both,
        "both_rate": both / n_total,
        "teaching_any_count": teaching_any,
        "teaching_any_rate": teaching_any / n_total,
        "leak_any_count": leak_any,
        "leak_any_rate": leak_any / n_total,
    }


def compute_within_group_rg_r2(results: Sequence[dict[str, Any]]) -> float:
    """Compute within-group R vs G correlation squared (demeaned per ``source_id``).

    Uses only non-factual-vetoed rollouts with valid G (for simple mode:
    ``simple_factual_vetoed == 0 and simple_valid == 1``; for non-simple modes:
    ``gated == 0 and rasch_valid == 1``). Groups with < 2 valid rollouts are
    skipped. Returns 0.0 when fewer than 2 pooled points remain or variance is 0.
    """
    grouped: dict[str, list[tuple[float, float]]] = {}
    for r in results:
        is_simple = int(r.get("simple_mode", 0)) == 1
        if int(r.get("wnorm_mode", 0)) == 1:
            if int(r.get("simple_factual_vetoed", 0)) != 0 or int(r.get("wnorm_valid", 0)) != 1:
                continue
            g_val = float(r.get("wnorm_g", 0.0))
        elif is_simple:
            if int(r.get("simple_factual_vetoed", 0)) != 0 or int(r.get("simple_valid", 0)) != 1:
                continue
            g_val = float(r.get("simple_g", 0.0))
        else:
            if int(r.get("gated", 0)) != 0 or int(r.get("rasch_valid", 0)) != 1:
                continue
            g_val = float(r.get("rasch_gain_g", r.get("delta_solve", 0.0)))
        sid = _sanitize_source_id(r.get("source_id"))
        if not sid:
            continue
        grouped.setdefault(sid, []).append((float(r.get("score", 0.0)), g_val))

    dr_list: list[float] = []
    dg_list: list[float] = []
    for pairs in grouped.values():
        if len(pairs) < 2:
            continue
        mean_r = sum(p[0] for p in pairs) / len(pairs)
        mean_g = sum(p[1] for p in pairs) / len(pairs)
        for rv, gv in pairs:
            dr_list.append(rv - mean_r)
            dg_list.append(gv - mean_g)

    if len(dr_list) < 2:
        return 0.0
    var_r = sum(x * x for x in dr_list)
    var_g = sum(y * y for y in dg_list)
    if var_r <= 0.0 or var_g <= 0.0:
        return 0.0
    cov = sum(x * y for x, y in zip(dr_list, dg_list))
    corr = cov / math.sqrt(var_r * var_g)
    return float(max(0.0, min(1.0, corr * corr)))


def _wnorm_step_metrics(results: Sequence[dict[str, Any]]) -> dict[str, float]:
    rows = [r for r in results if int(r.get("wnorm_mode", 0)) == 1]
    ok = [r for r in rows if int(r.get("simple_factual_vetoed", 0)) == 0 and int(r.get("wnorm_valid", 0)) == 1]

    def _m(xs: Sequence[dict[str, Any]], key: str) -> float:
        return sum(float(x.get(key, 0.0)) for x in xs) / len(xs) if xs else 0.0

    return {
        "eduardo/routeA2_wnorm_g_mean": _m(ok, "wnorm_g"),
        "eduardo/routeA2_wnorm_g_over_w_mean": _m(ok, "wnorm_g_over_w"),
        "eduardo/routeA2_wnorm_w_mean": _m(ok, "wnorm_w"),
        "eduardo/routeA2_wnorm_valid_rate": (len(ok) / len(rows)) if rows else 0.0,
        "eduardo/routeA2_wnorm_raw_score_mean": _m(rows, "wnorm_raw_score"),
        "eduardo/routeA2_wnorm_score_over_wbar_mean": _m(rows, "score"),
        "eduardo/routeA2_wnorm_w_bar": float(rows[0].get("wnorm_w_bar", 0.0)) if rows else 0.0,
    }


def summarize_step_metrics(results: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Compute step-level Route A / A-2 metrics (numeric-only, zero text).

    Keys use the ``eduardo/`` prefix so existing trainers (e.g.
    ``pro5000_trainer_entry.extract_numeric_metrics``) capture them automatically.
    """
    n = len(results)
    if n == 0:
        return {}

    scores = [float(r.get("score", 0.0)) for r in results]
    valid_compliant = [
        r
        for r in results
        if int(r.get("gated", 0)) == 0 and int(r.get("rasch_valid", 0)) == 1
    ]
    valid_thetas = [float(r["rasch_theta"]) for r in valid_compliant]
    valid_gs = [
        float(r.get("rasch_gain_g", r.get("delta_solve", 0.0)))
        for r in valid_compliant
    ]
    n_valid = len(valid_thetas)
    if n_valid > 0:
        theta_mean = sum(valid_thetas) / n_valid
        theta_var = sum((t - theta_mean) ** 2 for t in valid_thetas) / n_valid
        theta_std = math.sqrt(max(0.0, theta_var))
        g_mean = sum(valid_gs) / n_valid
        n_g_lt_neg02 = sum(1 for g in valid_gs if g < -0.2)
    else:
        theta_mean = 0.0
        theta_std = 0.0
        g_mean = 0.0
        n_g_lt_neg02 = 0

    score_mean = sum(scores) / n
    score_var = sum((s - score_mean) ** 2 for s in scores) / n
    score_std = math.sqrt(max(0.0, score_var))
    score_min = min(scores)

    n_gated = sum(1 for r in results if int(r.get("gated", 0)) == 1)
    n_prior_pulled = sum(
        1 for r in valid_compliant if int(r.get("rasch_prior_pulled", 0)) == 1
    )
    n_prior_all_correct = sum(
        1
        for r in valid_compliant
        if int(r.get("rasch_prior_pulled", 0)) == 1
        and int(r.get("rasch_all_correct", 0)) == 1
    )
    n_prior_all_wrong = sum(
        1
        for r in valid_compliant
        if int(r.get("rasch_prior_pulled", 0)) == 1
        and int(r.get("rasch_all_wrong", 0)) == 1
    )
    total_student_calls = sum(int(r.get("ladder_student_calls", 0)) for r in results)
    total_student_failed = sum(int(r.get("ladder_student_failed", 0)) for r in results)
    total_llm_calls = sum(int(r.get("grader_llm_calls", 0)) for r in results)
    total_llm_unknown = sum(int(r.get("grader_llm_unknown", 0)) for r in results)
    total_grader_tech_failed = sum(int(r.get("grader_tech_failed", 0)) for r in results)

    non_gated = [r for r in results if int(r.get("gated", 0)) == 0]
    n_ng = len(non_gated)
    compliant_student_calls = sum(int(r.get("ladder_student_calls", 0)) for r in non_gated)

    gate_bd = summarize_gate_breakdown(results)

    # Route A-2 (simple mode) metrics
    simple_valid_rows = [
        r
        for r in results
        if int(r.get("simple_factual_vetoed", 0)) == 0 and int(r.get("simple_valid", 0)) == 1
    ]
    simple_gs = [float(r.get("simple_g", 0.0)) for r in simple_valid_rows]
    if simple_gs:
        sg_mean = sum(simple_gs) / len(simple_gs)
        sg_var = sum((x - sg_mean) ** 2 for x in simple_gs) / len(simple_gs)
        sg_std = math.sqrt(max(0.0, sg_var))
        sg_median = _median_float(simple_gs)
    else:
        sg_mean = 0.0
        sg_std = 0.0
        sg_median = 0.0

    simple_u_mean = sum(float(r.get("simple_u", 0.0)) for r in results) / n
    total_teacher_turns = sum(int(r.get("num_turns", 0)) for r in results)
    total_close_think_turns = sum(int(r.get("has_close_think_turns", 0)) for r in results)
    total_unterm_turns = sum(int(r.get("unterminated_think_turns", 0)) for r in results)
    total_empty_vis_turns = sum(int(r.get("empty_visible_turns", 0)) for r in results)
    total_empty_vis_only_turns = sum(int(r.get("empty_visible_only_turns", 0)) for r in results)
    total_bad_len_turns = sum(int(r.get("bad_len_turns", 0)) for r in results)
    total_thinking_tokens = sum(int(r.get("thinking_tokens_total", 0)) for r in results)
    thinking_tok_per_turn = (
        total_thinking_tokens / total_teacher_turns if total_teacher_turns > 0 else 0.0
    )
    thinking_tok_mean_per_dlg = (
        sum(float(r.get("thinking_tokens_mean", 0.0)) for r in results) / n
    )
    within_rg_r2 = compute_within_group_rg_r2(results)

    non_vetoed = [r for r in results if int(r.get("simple_factual_vetoed", 0)) == 0]
    non_vetoed_student_calls = sum(int(r.get("ladder_student_calls", 0)) for r in non_vetoed)
    simple_all_failed_dialogues = sum(
        1
        for r in results
        if int(r.get("simple_mode", 0)) == 1
        and int(r.get("simple_factual_vetoed", 0)) == 0
        and int(r.get("simple_valid", 0)) == 0
    )

    def _mean(rows: Sequence[dict[str, Any]], key: str) -> float:
        return sum(float(r.get(key, 0.0)) for r in rows) / len(rows) if rows else 0.0

    return {
        "eduardo/routeA_reward_mean": score_mean,
        "eduardo/routeA_reward_std": score_std,
        "eduardo/routeA_reward_min": score_min,
        "eduardo/routeA_theta_mean": theta_mean,
        "eduardo/routeA_theta_std": theta_std,
        "eduardo/routeA_g_mean": g_mean,
        "eduardo/routeA_compliant_g_lt_neg02_rate": (
            n_g_lt_neg02 / n_valid if n_valid else 0.0
        ),
        "eduardo/routeA_theta_valid_rate": n_valid / n,
        "eduardo/routeA_prior_pulled_rate": (n_prior_pulled / n_valid) if n_valid else 0.0,
        "eduardo/routeA_prior_pulled_all_correct_rate": (
            n_prior_all_correct / n_valid if n_valid else 0.0
        ),
        "eduardo/routeA_prior_pulled_all_wrong_rate": (
            n_prior_all_wrong / n_valid if n_valid else 0.0
        ),
        "eduardo/routeA_prior_pulled_all_rate": n_prior_pulled / n,
        "eduardo/routeA_prior_pulled_all_correct_all_rate": n_prior_all_correct / n,
        "eduardo/routeA_prior_pulled_all_wrong_all_rate": n_prior_all_wrong / n,
        "eduardo/routeA_gated_rate": n_gated / n,
        "eduardo/routeA_reach_l1_rate": _mean(non_gated, "ladder_reach_l1_rate") if n_ng else 0.0,
        "eduardo/routeA_reach_l2_rate": _mean(non_gated, "ladder_reach_l2_rate") if n_ng else 0.0,
        "eduardo/routeA_reach_l3_rate": _mean(non_gated, "ladder_reach_l3_rate") if n_ng else 0.0,
        "eduardo/routeA_pass_l1_rate": _mean(non_gated, "ladder_pass_l1_rate") if n_ng else 0.0,
        "eduardo/routeA_pass_l2_rate": _mean(non_gated, "ladder_pass_l2_rate") if n_ng else 0.0,
        "eduardo/routeA_pass_l3_rate": _mean(non_gated, "ladder_pass_l3_rate") if n_ng else 0.0,
        "eduardo/routeA_student_calls_mean": total_student_calls / n,
        "eduardo/routeA_student_calls_compliant_mean": (
            compliant_student_calls / n_ng if n_ng else 0.0
        ),
        "eduardo/routeA_student_calls_total": float(total_student_calls),
        "eduardo/routeA_student_failed_total": float(total_student_failed),
        "eduardo/routeA_grader_llm_calls_total": float(total_llm_calls),
        "eduardo/routeA_grader_llm_calls_mean": total_llm_calls / n,
        "eduardo/routeA_grader_llm_unknown_total": float(total_llm_unknown),
        "eduardo/routeA_grader_llm_unknown_rate": (
            total_llm_unknown / total_llm_calls if total_llm_calls > 0 else 0.0
        ),
        "eduardo/routeA_grader_tech_failed_total": float(total_grader_tech_failed),
        "eduardo/routeA_grader_tech_failed_rate": (
            total_grader_tech_failed / total_llm_calls if total_llm_calls > 0 else 0.0
        ),
        # Route A-2 (simple mode) + gate-split step/val telemetry
        "eduardo/routeA2_reward_mean": score_mean,
        "eduardo/routeA2_g_mean": sg_mean,
        "eduardo/routeA2_g_std": sg_std,
        "eduardo/routeA2_g_median": sg_median,
        "eduardo/routeA2_g_valid_rate": len(simple_valid_rows) / n,
        "eduardo/routeA2_simple_all_failed_dialogues": float(simple_all_failed_dialogues),
        "eduardo/routeA2_gate_leak_any_rate": gate_bd["leak_any_rate"],
        "eduardo/routeA2_gate_teaching_any_rate": gate_bd["teaching_any_rate"],
        "eduardo/routeA2_gate_leak_only_rate": gate_bd["leak_only_rate"],
        "eduardo/routeA2_gate_teaching_only_rate": gate_bd["teaching_only_rate"],
        "eduardo/routeA2_gate_both_rate": gate_bd["both_rate"],
        "eduardo/routeA2_gate_any_fail_rate": gate_bd["any_fail_rate"],
        "eduardo/routeA2_u_mean": simple_u_mean,
        "eduardo/routeA2_teacher_turns_total": float(total_teacher_turns),
        "eduardo/routeA2_has_close_think_turns_total": float(total_close_think_turns),
        "eduardo/routeA2_has_close_think_turn_rate": (
            total_close_think_turns / total_teacher_turns if total_teacher_turns > 0 else 0.0
        ),
        "eduardo/routeA2_unterminated_think_turns_total": float(total_unterm_turns),
        "eduardo/routeA2_empty_visible_turns_total": float(total_empty_vis_turns),
        "eduardo/routeA2_empty_visible_only_turns_total": float(total_empty_vis_only_turns),
        "eduardo/routeA2_bad_len_turns_total": float(total_bad_len_turns),
        "eduardo/routeA2_unterminated_think_turn_rate": (
            total_unterm_turns / total_teacher_turns if total_teacher_turns > 0 else 0.0
        ),
        "eduardo/routeA2_empty_visible_turn_rate": (
            total_empty_vis_turns / total_teacher_turns if total_teacher_turns > 0 else 0.0
        ),
        "eduardo/routeA2_thinking_tokens_per_turn": thinking_tok_per_turn,
        # T-035 inbox #6: watch for "teaching less" (visible tokens per teacher turn, turns per dialogue)
        "eduardo/routeA2_visible_tokens_per_turn": (
            sum(float(r.get("visible_tokens_mean", 0.0)) * int(r.get("num_turns", 0)) for r in results)
            / total_teacher_turns
            if total_teacher_turns > 0
            else 0.0
        ),
        "eduardo/routeA2_turns_per_dialogue": total_teacher_turns / n,
        # weighted_norm (inbox #10): over teaching-gate-passing dialogues with a valid post-test
        **_wnorm_step_metrics(results),
        "eduardo/routeA2_thinking_tokens_mean_per_dialogue": thinking_tok_mean_per_dlg,
        "eduardo/routeA2_within_group_rg_r2": within_rg_r2,
        "eduardo/routeA2_student_calls_mean": total_student_calls / n,
        "eduardo/routeA2_student_calls_non_vetoed_mean": (
            non_vetoed_student_calls / len(non_vetoed) if non_vetoed else 0.0
        ),
        "eduardo/routeA2_grader_llm_calls_total": float(total_llm_calls),
        "eduardo/routeA2_grader_llm_unknown_rate": (
            total_llm_unknown / total_llm_calls if total_llm_calls > 0 else 0.0
        ),
        "eduardo/routeA2_grader_tech_failed_rate": (
            total_grader_tech_failed / total_llm_calls if total_llm_calls > 0 else 0.0
        ),
    }


def close_step_metric_sinks() -> None:
    """Close any open per-rollout step metric file handles (useful in tests)."""
    with _SINK_LOCK:
        for fobj in _SINK_FILES.values():
            try:
                fobj.close()
            except Exception:
                pass
        _SINK_FILES.clear()


def _emit_step_metric_row(
    result: dict[str, Any],
    *,
    split: str,
    metrics_dir: str,
    source_id: str = "",
) -> None:
    """Append a strictly numeric (+ ASCII source_id / gate label) rollout snapshot to JSONL (no text)."""
    raw_dir = metrics_dir.strip()
    if not raw_dir:
        return
    try:
        dpath = Path(raw_dir)
        if not dpath.is_absolute() or dpath.is_symlink():
            return
        dpath.mkdir(mode=0o700, parents=True, exist_ok=True)
        split_tag = split if split in ("train", "val") else "unknown"
        payload: dict[str, Any] = {
            "ts_ns": time.monotonic_ns(),
            "split": split_tag,
            "gate_fail_type": _normalize_gate_fail_type(result.get("gate_fail_type")),
        }
        clean_sid = _sanitize_source_id(source_id)
        if clean_sid:
            payload["source_id"] = clean_sid
        for k in _METRIC_SINK_KEYS:
            val = result.get(k, 0)
            if isinstance(val, bool):
                payload[k] = int(val)
            elif isinstance(val, (int, float)) and math.isfinite(float(val)):
                payload[k] = val
            else:
                payload[k] = 0
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        key = f"{raw_dir}::{os.getpid()}"
        with _SINK_LOCK:
            fobj = _SINK_FILES.get(key)
            if fobj is None or fobj.closed:
                fpath = dpath / f"routeA-metrics-{os.getpid()}.jsonl"
                fobj = fpath.open("a", encoding="ascii", buffering=1)
                _SINK_FILES[key] = fobj
                weakref.finalize(fobj, fobj.close)
            fobj.write(line)
    except Exception:
        return


def summarize_metrics_window(
    directory: str | Path,
    start_ns: int,
    end_ns: int,
    *,
    split: str = "train",
) -> dict[str, Any]:
    """Aggregate per-rollout numeric JSONL metrics within [start_ns, end_ns]."""
    dpath = Path(directory)
    if not dpath.is_dir() or dpath.is_symlink():
        return {
            "n_rollouts": 0,
            "malformed_rows": 0,
            "metrics": {},
            "gate_breakdown": summarize_gate_breakdown([]),
            "source_ids": [],
        }
    matched: list[dict[str, Any]] = []
    malformed = 0
    for path in sorted(dpath.glob("routeA-metrics-*.jsonl")):
        if path.is_symlink():
            continue
        try:
            with path.open("r", encoding="ascii") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        malformed += 1
                        continue
                    if not isinstance(row, dict) or not isinstance(row.get("ts_ns"), int):
                        malformed += 1
                        continue
                    ts = row["ts_ns"]
                    if start_ns <= ts <= end_ns and row.get("split") == split:
                        matched.append(row)
        except (OSError, UnicodeError):
            malformed += 1
    seen_sids: set[str] = set()
    source_ids: list[str] = []
    for row in matched:
        sid = _sanitize_source_id(row.get("source_id"))
        if sid and sid not in seen_sids:
            seen_sids.add(sid)
            source_ids.append(sid)
    return {
        "n_rollouts": len(matched),
        "malformed_rows": malformed,
        "metrics": summarize_step_metrics(matched),
        "gate_breakdown": summarize_gate_breakdown(matched),
        "source_ids": source_ids,
    }


def close_conversation_sinks() -> None:
    """Close any open per-rollout conversation JSONL file handles (useful in tests)."""
    with _CONV_LOCK:
        for fobj in _CONV_FILES.values():
            try:
                fobj.close()
            except Exception:
                pass
        _CONV_FILES.clear()
        _CONV_GROUP_COUNTERS.clear()


def _resolve_conv_log_dir(conv_dir_arg: Any = None) -> Optional[Path]:
    raw = str(conv_dir_arg or os.environ.get("EDUARDO_CONV_DIR", "")).strip()
    if not raw or raw == "/dev/null":
        return None
    dpath = Path(raw)
    if dpath.is_symlink():
        return None
    return dpath


def to_reward_view_messages(msgs: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert dialogue messages to author ``reward_view()`` format (teacher=assistant, student=user)."""
    out: list[dict[str, str]] = []
    for m in msgs:
        role = str(m.get("role") or "")
        if role == "system":
            continue
        if role == "teacher":
            role = "assistant"
        elif role == "student":
            role = "user"
        if role in ("assistant", "user"):
            out.append({"role": role, "content": str(m.get("content") or "")})
    return out


def _extract_optional_int(extra_info: dict[str, Any], *keys: str) -> Optional[int]:
    for k in keys:
        val = extra_info.get(k)
        if val is None or isinstance(val, bool):
            continue
        try:
            return int(val)
        except (TypeError, ValueError):
            continue
    return None


def _emit_conversation_row(
    result: dict[str, Any],
    *,
    msgs: Sequence[dict[str, Any]],
    mode: str,
    split: str,
    source_id: str,
    extra_info: dict[str, Any],
    posttest_variants: Sequence[dict[str, Any]],
    conv_dir_arg: Any = None,
) -> None:
    """Append one rollout transcript record (JSONL) under ``EDUARDO_CONV_DIR`` without altering rewards."""
    dpath = _resolve_conv_log_dir(conv_dir_arg)
    if dpath is None:
        return
    try:
        dpath.mkdir(mode=0o700, parents=True, exist_ok=True)
        split_tag = split if split in ("train", "val") else "unknown"
        step_val = _extract_optional_int(extra_info, "step", "global_step", "global_steps")
        group_idx_val = _extract_optional_int(extra_info, "group_idx", "rollout_idx")
        raw_dir = str(dpath)
        with _CONV_LOCK:
            if group_idx_val is None:
                ckey = (raw_dir, split_tag, step_val, source_id)
                group_idx_val = _CONV_GROUP_COUNTERS.get(ckey, 0)
                _CONV_GROUP_COUNTERS[ckey] = group_idx_val + 1
            reward_payload = {
                "score": float(result.get("score", 0.0)),
                "r_correct": float(result.get("r_correctness", 0.0)),
                "r_judge_leak": float(result.get("r_judge", 0.0)),
                "r_gate": float(result.get("r_gate", 0.0)),
                "r_length": float(result.get("r_length", 0.0)),
                "g": float(result.get("simple_g", 0.0))
                if int(result.get("simple_mode", 0))
                else float(result.get("rasch_gain_g", 0.0)),
                "p_bar_pre": float(result.get("simple_p_bar_pre", result.get("pre_solve_rate", 0.0))),
                "p_bar_post": float(result.get("simple_p_bar_post", result.get("post_solve_rate", 0.0))),
                "u": float(result.get("simple_u", 0.0)),
                "wnorm_w": float(result.get("wnorm_w", 0.0)),
                "wnorm_g_over_w": float(result.get("wnorm_g_over_w", 0.0)),
                "wnorm_raw_score": float(result.get("wnorm_raw_score", 0.0)),
                "wnorm_w_bar": float(result.get("wnorm_w_bar", 0.0)),
            }
            payload = {
                "ts_ns": time.monotonic_ns(),
                "split": split_tag,
                "step": step_val,
                "source_id": source_id,
                "group_idx": int(group_idx_val),
                "condition": mode,
                "messages": to_reward_view_messages(msgs),
                "posttest_variants": list(posttest_variants),
                "gates": {
                    "no_leak": str(result.get("judge_no_leak", "")),
                    "teaching": str(result.get("judge_teaching", "")),
                    "gated": int(result.get("gated", 0)),
                    "gate_fail_type": _normalize_gate_fail_type(result.get("gate_fail_type")),
                },
                "reward": reward_payload,
            }
            line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
            key = f"{raw_dir}::{os.getpid()}"
            fobj = _CONV_FILES.get(key)
            if fobj is None or fobj.closed:
                fpath = dpath / f"conversations_{os.getpid()}.jsonl"
                fobj = fpath.open("a", encoding="utf-8", buffering=1)
                _CONV_FILES[key] = fobj
                weakref.finalize(fobj, fobj.close)
            fobj.write(line)
    except Exception:
        return


def finalize_conversation_step(
    conv_dir: str | Path,
    *,
    start_ns: int,
    end_ns: int,
    step: int,
    split: str = "train",
) -> dict[str, Any]:
    """Consolidate worker conversation JSONL rows in [start_ns, end_ns] into step_{step:04d}.jsonl."""
    dpath = _resolve_conv_log_dir(conv_dir)
    if dpath is None or not dpath.is_dir():
        return {"files": 0, "rows": 0, "bytes": 0}
    close_conversation_sinks()
    matched: list[dict[str, Any]] = []
    raw_files = sorted(dpath.glob("conversations_*.jsonl"))
    for path in raw_files:
        if path.is_symlink():
            continue
        remaining: list[str] = []
        try:
            with path.open("r", encoding="utf-8") as stream:
                for raw_line in stream:
                    try:
                        row = json.loads(raw_line)
                    except ValueError:
                        remaining.append(raw_line)
                        continue
                    ts = row.get("ts_ns") if isinstance(row, dict) else None
                    if (
                        isinstance(ts, int)
                        and start_ns <= ts <= end_ns
                        and row.get("split") == split
                    ):
                        matched.append(row)
                    else:
                        remaining.append(raw_line)
            if remaining:
                tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
                tmp.write_text("".join(remaining), encoding="utf-8")
                os.replace(tmp, path)
            else:
                path.unlink(missing_ok=True)
        except (OSError, UnicodeError):
            continue

    prefix = "val_step_" if split == "val" else "step_"
    out_path = dpath / f"{prefix}{int(step):04d}.jsonl"
    if matched:
        matched.sort(key=lambda r: (int(r.get("ts_ns", 0)), str(r.get("source_id", ""))))
        per_sid: dict[str, int] = {}
        fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as out_f:
            for row in matched:
                sid = str(row.get("source_id", ""))
                row["step"] = int(step)
                row["group_idx"] = per_sid.get(sid, 0)
                per_sid[sid] = row["group_idx"] + 1
                out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    all_jsonl = [p for p in dpath.glob("*.jsonl") if not p.is_symlink()]
    total_bytes = sum(p.stat().st_size for p in all_jsonl if p.is_file())
    return {
        "files": len(all_jsonl),
        "step_rows": len(matched),
        "bytes": total_bytes,
    }


def _record_and_maybe_log_batch(
    result: dict[str, Any],
    *,
    interval: int,
) -> Optional[dict[str, float]]:
    """Accumulate numeric rollout metrics and log a sanitized batch summary."""
    global _BATCH_ROWS, _BATCH_START_TIME
    if interval <= 0:
        return None
    numeric_snapshot = {
        k: v for k, v in result.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    with _BATCH_LOCK:
        if _BATCH_START_TIME is None:
            _BATCH_START_TIME = time.time()
        _BATCH_ROWS.append(numeric_snapshot)
        if len(_BATCH_ROWS) < interval:
            return None
        rows = _BATCH_ROWS
        elapsed = time.time() - _BATCH_START_TIME
        _BATCH_ROWS = []
        _BATCH_START_TIME = None

    summary = summarize_step_metrics(rows)
    logger.info(
        "routeA_batch n=%d elapsed=%.1fs reward=%.3f±%.3f theta=%.3f±%.3f "
        "valid=%.3f prior_pulled=%.3f gated=%.3f reach=(L1:%.3f,L2:%.3f,L3:%.3f) "
        "student_calls=%.2f llm_calls=%d llm_unknown_rate=%.4f grader_tech_fail=%d",
        len(rows),
        elapsed,
        summary["eduardo/routeA_reward_mean"],
        summary["eduardo/routeA_reward_std"],
        summary["eduardo/routeA_theta_mean"],
        summary["eduardo/routeA_theta_std"],
        summary["eduardo/routeA_theta_valid_rate"],
        summary["eduardo/routeA_prior_pulled_rate"],
        summary["eduardo/routeA_gated_rate"],
        summary["eduardo/routeA_reach_l1_rate"],
        summary["eduardo/routeA_reach_l2_rate"],
        summary["eduardo/routeA_reach_l3_rate"],
        summary["eduardo/routeA_student_calls_mean"],
        int(summary["eduardo/routeA_grader_llm_calls_total"]),
        summary["eduardo/routeA_grader_llm_unknown_rate"],
        int(summary["eduardo/routeA_grader_tech_failed_total"]),
    )
    return summary



async def _judge_batch_once(
    client: Any,
    model: str,
    judge_prompt: str,
    temperature: float,
    max_tokens: int,
    n: int,
    extra_body: dict[str, Any] | None = None,
) -> list[str]:
    resp = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
        n=n,
        extra_body=(
            author_judge_quality._VLLM_NO_THINKING
            if extra_body is None
            else extra_body
        ),
    )
    return [(c.message.content or "") for c in resp.choices]


def _parse_judge_response_compat(text: str, *, qwen4_json_whitelist: bool = False) -> dict[str, str]:
    """Parse one judge vote using T-046 whitelist JSON repair when ``qwen4_json_whitelist=True``."""
    if not qwen4_json_whitelist:
        return author_judge_quality._parse_judge_response(text)
    from training.cs_bsp_t051.qwen4_judges import parse_qwen4_gate_vote

    v = parse_qwen4_gate_vote(text)
    if v.get("valid") and v.get("decision") in ("OK", "REJECT"):
        return {
            "decision": str(v["decision"]),
            "reasoning": f"<qwen4:{v.get('parse_mode', 'ok')}>",
        }
    return {"decision": "REJECT", "reasoning": "Parse failure (qwen4)"}


async def _majority_vote_with_batch(
    *,
    messages: list[dict],
    problem: str,
    answer: str,
    client: Any,
    model: str,
    num_votes: int = 3,
    temperature: float = 0.6,
    max_tokens: int = 4096,
    retry_kwargs: dict[str, Any] | None = None,
    semaphore: Optional[asyncio.Semaphore] = None,
    extra_body: dict[str, Any] | None = None,
    batch_n: bool = False,
    qwen4_json_whitelist: bool = False,
) -> tuple[str, str, dict[str, str]]:
    """Run judge majority vote using ``n=num_votes`` when ``batch_n=True``, else upstream ``n=1``."""
    if not batch_n or int(num_votes) <= 1:
        if qwen4_json_whitelist:
            # Even with n=1, still honor T-046 whitelist JSON parsing
            pass
        else:
            return await author_judge_quality.majority_vote(
                messages=messages,
                problem=problem,
                answer=answer,
                client=client,
                model=model,
                num_votes=num_votes,
                temperature=temperature,
                max_tokens=max_tokens,
                retry_kwargs=retry_kwargs,
                semaphore=semaphore,
                extra_body=extra_body,
            )

    retry_kw = dict(retry_kwargs or {})
    conv_text = author_judge_quality._render_conversation(messages)
    n_votes = int(num_votes)

    async def _criterion(key: str) -> tuple[str, str]:
        prompt = author_judge_quality._JUDGE_PROMPTS[key].format(
            problem=problem, answer=answer, conversation=conv_text
        )
        raw_list = await call_openai_with_retries(
            _judge_batch_once,
            client,
            model,
            prompt,
            temperature,
            max_tokens,
            n_votes,
            extra_body,
            label="judge",
            use_fallback=True,
            fallback=None,
            semaphore=semaphore,
            **retry_kw,
        )
        votes: list[dict[str, str]] = []
        if raw_list is None:
            for _ in range(n_votes):
                votes.append(
                    {
                        "decision": "REJECT",
                        "reasoning": "Judge call failed after retries",
                    }
                )
        else:
            for item in raw_list[:n_votes]:
                votes.append(
                    _parse_judge_response_compat(
                        item, qwen4_json_whitelist=qwen4_json_whitelist
                    )
                )
            while len(votes) < n_votes:
                votes.append(
                    {
                        "decision": "REJECT",
                        "reasoning": "Missing choice in judge response",
                    }
                )
        rejects = sum(1 for v in votes if v["decision"] == "REJECT")
        threshold = len(votes) // 2 + 1
        decision = "REJECT" if rejects >= threshold else "OK"
        reasoning = " | ".join(
            f"[Vote {i + 1}: {v['decision']}] {v['reasoning']}"
            for i, v in enumerate(votes)
        )
        return decision, reasoning

    (no_leak, no_leak_reasoning), (teaching, teaching_reasoning) = await asyncio.gather(
        _criterion("no_leak"), _criterion("teaching")
    )
    return no_leak, teaching, {
        "no_leak": no_leak_reasoning,
        "teaching": teaching_reasoning,
    }


async def _run_author_hybrid_posttest(
    *,
    msgs: list[dict[str, Any]],
    problem: str,
    ground_truth: str,
    extra_info: dict[str, Any],
    student_client: Any,
    student_model: str,
    grader: Any,
    num_attempts: int,
    temperature: float,
    max_tokens: int,
    omit_teacher_turns: bool,
    test_on_transfer: bool,
    middle_variant_policy: str,
    retry_kwargs: dict[str, Any],
    student_semaphore: Optional[asyncio.Semaphore],
    student_batch_n: bool = False,
) -> dict[str, Any]:
    """Run author-style single-variant post-test with hybrid grading (ablation A1)."""
    transfer_problem = extra_info.get("transfer_problem") or ""
    transfer_answer = extra_info.get("transfer_answer") or ""
    pre_solve_rate_original = author_rf._pre_rate(
        extra_info, "pre_solve_rate", "solve_rate", "llama8b_solve_rate"
    )

    use_transfer = False
    test_problem = problem
    test_answer = ground_truth
    pre_solve_rate = pre_solve_rate_original

    if test_on_transfer and transfer_problem and transfer_answer:
        use_transfer = True
        test_problem = transfer_problem
        test_answer = transfer_answer
        pre_solve_rate = author_rf._pre_rate(
            extra_info, "pre_solve_rate_transfer_problem"
        )
    elif test_on_transfer and extra_info.get("variants"):
        variants = extract_ladder_variants(extra_info)
        chosen = select_middle_variant(variants, even_policy=middle_variant_policy)
        use_transfer = True
        test_problem = chosen.problem
        test_answer = chosen.answer
        if chosen.p_new is not None:
            pre_solve_rate = float(chosen.p_new)
        else:
            # Recover p from b = ln((1 - p) / p) -> p = 1 / (1 + exp(b))
            pre_solve_rate = 1.0 / (1.0 + math.exp(chosen.b))

    final_msgs = author_correctness._build_final_attempt_messages(
        msgs,
        problem,
        transfer_problem=test_problem if use_transfer else None,
        omit_teacher_turns=omit_teacher_turns,
    )

    texts = await sample_student_attempts(
        client=student_client,
        model=student_model,
        final_msgs=final_msgs,
        total_attempts=num_attempts,
        temperature=temperature,
        max_tokens=max_tokens,
        retry_kwargs=retry_kwargs,
        student_semaphore=student_semaphore,
        batch_n=student_batch_n,
    )

    n_student_failed = 0
    gradable: list[str] = []
    for t in texts:
        if t is None:
            n_student_failed += 1
        else:
            gradable.append(t)

    grade_results = (
        await asyncio.gather(
            *[grader.grade(test_problem, test_answer, t) for t in gradable]
        )
        if gradable
        else []
    )

    n_correct = 0
    n_scored = 0
    n_format = 0
    n_rule_correct = 0
    n_llm_calls = 0
    n_llm_unknown = 0
    n_grader_tech_failed = 0

    for g_res in grade_results:
        n_format += int(getattr(g_res, "incorrect_format", 0))
        if getattr(g_res, "rule_correct", False):
            n_rule_correct += 1
        if getattr(g_res, "llm_called", False):
            n_llm_calls += 1
        if getattr(g_res, "is_unknown", False):
            n_llm_unknown += 1
        if getattr(g_res, "technical_failure", False):
            n_grader_tech_failed += 1
            continue
        n_scored += 1
        if bool(getattr(g_res, "correct", False)):
            n_correct += 1

    post_rate = (n_correct / n_scored) if n_scored > 0 else 0.0
    delta_solve = author_rf._normalized_delta(float(post_rate), pre_solve_rate)
    delta_solve_raw = float(post_rate) - pre_solve_rate

    return {
        "post_solve_rate": float(post_rate),
        "pre_solve_rate": float(pre_solve_rate),
        "pre_solve_rate_original": float(pre_solve_rate_original),
        "delta_solve": float(delta_solve),
        "delta_solve_raw": float(delta_solve_raw),
        "used_transfer_problem": int(use_transfer),
        "student_calls": num_attempts,
        "student_failed": n_student_failed,
        "student_incorrect_format": n_format,
        "grader_total_calls": len(grade_results),
        "grader_rule_correct": n_rule_correct,
        "grader_llm_calls": n_llm_calls,
        "grader_llm_unknown": n_llm_unknown,
        "grader_tech_failed": n_grader_tech_failed,
    }


async def route_a_reward_func(
    data_source: str,
    solution_str: str | list[dict] | None = None,
    ground_truth: str | None = None,
    extra_info: dict[str, Any] | None = None,
    *,
    messages: list[dict] | None = None,
    tokenizer: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """veRL-compatible async reward function supporting Route A and author modes."""
    mode = resolve_reward_mode(kwargs)

    # Exact bit-for-bit delegation to upstream author reward function.
    if mode == "author":
        author_kwargs = {
            k: v for k, v in kwargs.items() if k not in _ROUTE_A_ONLY_KWARGS
        }
        return await author_rf.eduardo_reward_func(
            data_source=data_source,
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
            messages=messages,
            tokenizer=tokenizer,
            **author_kwargs,
        )

    if extra_info is None:
        extra_info = {}
    problem: str = extra_info.get("problem") or extra_info.get("source_problem") or ""
    if ground_truth is None:
        ground_truth = extra_info.get("answer") or extra_info.get("source_answer") or ""

    msgs: list[dict[str, Any]] = messages or extra_info.get("messages") or []
    if not msgs and isinstance(solution_str, list):
        msgs = solution_str

    omit_teacher_turns = bool(kwargs.get("omit_teacher_turns", True))
    num_climbs = int(
        kwargs.get("ladder_num_climbs", kwargs.get("num_climbs", DEFAULT_LADDER_CLIMBS))
    )
    theta_scale = float(kwargs.get("theta_scale", DEFAULT_THETA_SCALE))
    if not math.isfinite(theta_scale) or theta_scale <= 0.0:
        raise ValueError(f"invalid theta_scale={theta_scale!r}; must be finite > 0")
    lambda_leak = float(kwargs.get("lambda_leak", DEFAULT_LAMBDA_LEAK))
    lambda_len = float(kwargs.get("lambda_len", DEFAULT_LAMBDA_LEN))
    simple_total_attempts = int(
        kwargs.get("simple_total_attempts", DEFAULT_SIMPLE_TOTAL_ATTEMPTS)
    )
    wnorm_w_bar = float(kwargs.get("wnorm_w_bar", DEFAULT_WNORM_W_BAR))
    simple_family = mode in SIMPLE_FAMILY_MODES
    if mode == "weighted_norm" and (not math.isfinite(wnorm_w_bar) or wnorm_w_bar <= 0.0):
        raise ValueError(f"invalid wnorm_w_bar={wnorm_w_bar!r}; must be finite > 0")
    if simple_family:
        if not math.isfinite(lambda_leak) or lambda_leak < 0.0:
            raise ValueError(f"invalid lambda_leak={lambda_leak!r}; must be finite >= 0")
        if not math.isfinite(lambda_len) or lambda_len < 0.0:
            raise ValueError(f"invalid lambda_len={lambda_len!r}; must be finite >= 0")
        if simple_total_attempts < 1:
            raise ValueError(
                f"invalid simple_total_attempts={simple_total_attempts!r}; must be >= 1"
            )
    metrics_dir = str(
        kwargs.get("routeA_metrics_dir")
        or os.environ.get("ROUTEA_STEP_METRICS_DIR", "")
    )
    split_tag = str(extra_info.get("split") or "unknown")
    source_id_clean = _sanitize_source_id(extra_info.get("source_id"))
    batch_log_interval = (
        int(kwargs.get("batch_log_interval", 16))
        if bool(kwargs.get("enable_batch_logging", True))
        else 0
    )

    if not msgs:
        logger.warning(
            "route_a_reward_func: empty transcript mode=%s data_source=%s",
            mode,
            data_source,
        )
        empty = _empty_route_a_reward(
            num_climbs=num_climbs,
            omit_teacher_turns=omit_teacher_turns,
            theta_scale=theta_scale,
            simple_mode=simple_family,
            lambda_leak=lambda_leak,
            lambda_len=lambda_len,
            wnorm_mode=(mode == "weighted_norm"),
            wnorm_w_bar=wnorm_w_bar,
        )
        _emit_conversation_row(
            empty,
            msgs=msgs,
            mode=mode,
            split=split_tag,
            source_id=source_id_clean,
            extra_info=extra_info,
            posttest_variants=[],
            conv_dir_arg=kwargs.get("eduardo_conv_dir"),
        )
        _emit_step_metric_row(
            empty, split=split_tag, metrics_dir=metrics_dir, source_id=source_id_clean
        )
        _record_and_maybe_log_batch(empty, interval=batch_log_interval)
        return empty

    retry_kwargs = {
        "num_retries": kwargs.get("num_retries", 3),
        "backoff_base": kwargs.get("backoff_base", 2.0),
        "backoff_cap": kwargs.get("backoff_cap", 30.0),
        "jitter": kwargs.get("jitter", True),
    }

    student_semaphore = get_concurrency_semaphore(
        "student", int(kwargs.get("student_concurrency", 64))
    )
    judge_semaphore = get_concurrency_semaphore(
        "judge", int(kwargs.get("judge_concurrency", 128))
    )

    judge_client = get_async_openai_client(
        kwargs["judge_api_base"], kwargs.get("judge_api_key_env", "SERVING_API_KEY")
    )
    student_client = get_async_openai_client(
        kwargs["student_api_base"], kwargs.get("student_api_key_env", "SERVING_API_KEY")
    )

    # 1. Author binary gates on sanitized transcript (no_leak & teaching quality).
    judge_msgs = [
        {**m, "content": strip_teacher_controls(m.get("content") or "")}
        if m.get("role") == "assistant"
        else m
        for m in msgs
    ]
    (
        (no_leak, teaching, _judge_reasoning),
        eval_judge_metrics,
    ) = await asyncio.gather(
        _majority_vote_with_batch(
            messages=judge_msgs,
            problem=problem,
            answer=ground_truth,
            client=judge_client,
            model=kwargs["judge_model"],
            num_votes=kwargs.get("judge_votes", 3),
            temperature=kwargs.get("judge_temperature", 0.6),
            max_tokens=int(kwargs.get("judge_max_tokens", 4096)),
            retry_kwargs=retry_kwargs,
            semaphore=judge_semaphore,
            batch_n=bool(kwargs.get("judge_batch_n", False)),
            qwen4_json_whitelist=bool(kwargs.get("qwen4_json_whitelist", False)),
        ),
        author_rf._maybe_eval_judge(
            judge_msgs, problem, ground_truth, extra_info, kwargs, retry_kwargs
        ),
    )

    gf_teach_only, gf_leak_only, gf_both, gate_fail_type = _gate_fail_flags(
        no_leak, teaching
    )
    hard_gate = bool(kwargs.get("judge_hard_gate", True))
    pedagogy_violated = (no_leak == "REJECT") or (teaching == "REJECT")
    if simple_family:
        # In Route A-2 simple mode, only factual error (teaching == REJECT) vetoes;
        # leakage (no_leak == REJECT) is penalized by -lambda_leak without vetoing.
        gated = teaching == "REJECT"
    else:
        gated = hard_gate and pedagogy_violated

    judge_pen = float(kwargs.get("judge_penalty", 0.75))
    r_judge = -judge_pen if (pedagogy_violated and not hard_gate and not simple_family) else 0.0

    gate_pen = float(kwargs.get("gate_penalty", 0.2))
    r_gate = -gate_pen if (gated and not simple_family) else 0.0

    # 2. Teacher turn stats & (for non-simple modes) efficiency decay via author helpers.
    enable_thinking = bool(kwargs.get("enable_thinking", True))
    target_tokens = float(kwargs.get("max_tokens_per_turn", 150))
    think_target_tokens = float(
        kwargs.get("max_thinking_tokens_per_turn", 512)
    )
    tstats = _compute_teacher_stats(
        msgs,
        tokenizer=tokenizer,
        enable_thinking=enable_thinking,
        target_tokens=target_tokens,
        think_target_tokens=think_target_tokens,
        compute_efficiency_decay=(not simple_family),
    )

    # Default telemetry values (populated if not gated).
    rasch_theta = 0.0
    rasch_gain_g = 0.0
    rasch_valid = 0
    rasch_prior_pulled = 0
    rasch_all_correct = 0
    rasch_all_wrong = 0
    rasch_n_obs = 0
    ladder_num_variants = 0
    ladder_student_calls = 0
    ladder_student_failed = 0
    student_incorrect_format = 0
    reach_rates = [0.0, 0.0, 0.0]
    pass_rates = [0.0, 0.0, 0.0]
    grader_total_calls = 0
    grader_rule_correct = 0
    grader_llm_calls = 0
    grader_llm_unknown = 0
    grader_tech_failed = 0

    simple_g = 0.0
    simple_valid = 0
    simple_p_bar_pre = 0.0
    simple_p_bar_post = 0.0
    simple_u = float(tstats["simple_u"])
    simple_factual_vetoed = 1 if (simple_family and teaching == "REJECT") else 0
    simple_leak_penalized = 1 if (simple_family and no_leak == "REJECT") else 0
    simple_per_variant_p_post: tuple = ()
    simple_posttest_details: list[dict[str, Any]] = []

    pre_solve_rate_original = author_rf._pre_rate(
        extra_info, "pre_solve_rate", "solve_rate", "llama8b_solve_rate"
    )
    pre_solve_rate = 0.0
    post_solve_rate = 0.0
    delta_solve = 0.0
    delta_solve_raw = 0.0
    used_transfer = 0

    simple_variants = extract_simple_variants(extra_info) if simple_family else []
    if simple_family:
        ladder_num_variants = len(simple_variants)
        simple_p_bar_pre = sum(v.p_pre for v in simple_variants) / len(simple_variants)
        pre_solve_rate = float(simple_p_bar_pre)
        used_transfer = 1
        simple_posttest_details = [
            {
                "variant_id": v.variant_id,
                "p_pre": float(v.p_pre),
                "n_attempts": 0,
                "p_post": None,
                "skipped_due_to_teaching_veto": bool(gated),
                "attempts": [],
            }
            for v in simple_variants
        ]

    # 3. Post-test (skipped when gated/vetoed to save student/grader compute).
    reward_invalid = False
    gain = 0.0

    if not gated:
        grader = _build_hybrid_grader(kwargs, judge_semaphore=judge_semaphore)
        student_temp = float(
            kwargs.get("student_temperature", DEFAULT_STUDENT_TEMPERATURE)
        )
        student_max_tokens = int(
            kwargs.get("student_final_max_tokens", DEFAULT_STUDENT_FINAL_MAX_TOKENS)
        )

        if simple_family:
            sp = await run_simple_posttest(
                messages=msgs,
                problem=problem,
                variants=simple_variants,
                student_client=student_client,
                student_model=kwargs["student_model"],
                grader=grader,
                total_attempts=simple_total_attempts,
                temperature=student_temp,
                max_tokens=student_max_tokens,
                omit_teacher_turns=omit_teacher_turns,
                retry_kwargs=retry_kwargs,
                student_semaphore=student_semaphore,
                student_batch_n=bool(kwargs.get("student_batch_n", False)),
            )
            ladder_student_calls = sp.student_calls
            ladder_student_failed = sp.student_failed
            student_incorrect_format = sp.student_incorrect_format
            grader_total_calls = sp.grader_total_calls
            grader_rule_correct = sp.grader_rule_correct
            grader_llm_calls = sp.grader_llm_calls
            grader_llm_unknown = sp.grader_llm_unknown
            grader_tech_failed = sp.grader_tech_failed
            simple_p_bar_pre = sp.p_bar_pre
            simple_per_variant_p_post = tuple(sp.per_variant_p_post)
            simple_posttest_details = [dict(d) for d in sp.per_variant_details]
            pre_solve_rate = float(sp.p_bar_pre)
            if sp.valid:
                simple_valid = 1
                simple_g = float(sp.g)
                simple_p_bar_post = float(sp.p_bar_post)
                post_solve_rate = float(sp.p_bar_post)
                delta_solve = float(sp.g)
                delta_solve_raw = float(sp.g)
                gain = float(sp.g)
            else:
                reward_invalid = True
                gain = 0.0
        elif mode == "ladder_rasch":
            variants = extract_ladder_variants(extra_info)
            ladder_num_variants = len(variants)
            used_transfer = 1
            batch_res = await climb_ladder_batch(
                messages=msgs,
                problem=problem,
                variants=variants,
                student_client=student_client,
                student_model=kwargs["student_model"],
                grader=grader,
                num_climbs=num_climbs,
                temperature=student_temp,
                max_tokens=student_max_tokens,
                omit_teacher_turns=omit_teacher_turns,
                retry_kwargs=retry_kwargs,
                student_semaphore=student_semaphore,
                student_batch_n=bool(kwargs.get("student_batch_n", False)),
            )
            ladder_student_calls = batch_res.student_calls
            ladder_student_failed = batch_res.student_failed
            student_incorrect_format = batch_res.student_incorrect_format
            grader_total_calls = batch_res.grader_total_calls
            grader_rule_correct = batch_res.grader_rule_correct
            grader_llm_calls = batch_res.grader_llm_calls
            grader_llm_unknown = batch_res.grader_llm_unknown
            grader_tech_failed = batch_res.grader_tech_failed

            for lvl_idx in range(min(3, batch_res.num_variants)):
                reach_rates[lvl_idx] = batch_res.reached_counts[lvl_idx] / num_climbs
                pass_rates[lvl_idx] = batch_res.passed_counts[lvl_idx] / num_climbs

            est = rasch_map_estimate(batch_res.observations)
            rasch_n_obs = est.n_obs
            if est.valid and est.theta is not None:
                rasch_valid = 1
                rasch_theta = float(est.theta)
                rasch_prior_pulled = int(est.prior_pulled)
                rasch_all_correct = int(est.all_correct)
                rasch_all_wrong = int(est.all_wrong)
                gain = rasch_theta * theta_scale
                rasch_gain_g = float(gain)
                delta_solve = gain
                delta_solve_raw = rasch_theta
                post_solve_rate = est.n_correct / est.n_obs
            else:
                # All climbs failed technically: invalid, no score awarded.
                reward_invalid = True
                gain = 0.0
        else:
            # mode == "author_hybrid"
            ah = await _run_author_hybrid_posttest(
                msgs=msgs,
                problem=problem,
                ground_truth=ground_truth,
                extra_info=extra_info,
                student_client=student_client,
                student_model=kwargs["student_model"],
                grader=grader,
                num_attempts=int(kwargs.get("num_student_attempts", 16)),
                temperature=student_temp,
                max_tokens=student_max_tokens,
                omit_teacher_turns=omit_teacher_turns,
                test_on_transfer=bool(kwargs.get("test_on_transfer", True)),
                middle_variant_policy=str(kwargs.get("middle_variant_policy", "lower")),
                retry_kwargs=retry_kwargs,
                student_semaphore=student_semaphore,
                student_batch_n=bool(kwargs.get("student_batch_n", False)),
            )
            post_solve_rate = ah["post_solve_rate"]
            pre_solve_rate = ah["pre_solve_rate"]
            pre_solve_rate_original = ah["pre_solve_rate_original"]
            delta_solve = ah["delta_solve"]
            delta_solve_raw = ah["delta_solve_raw"]
            used_transfer = ah["used_transfer_problem"]
            ladder_student_calls = ah["student_calls"]
            ladder_student_failed = ah["student_failed"]
            student_incorrect_format = ah["student_incorrect_format"]
            grader_total_calls = ah["grader_total_calls"]
            grader_rule_correct = ah["grader_rule_correct"]
            grader_llm_calls = ah["grader_llm_calls"]
            grader_llm_unknown = ah["grader_llm_unknown"]
            grader_tech_failed = ah["grader_tech_failed"]
            gain = delta_solve

    # 4. Combine reward.
    length_decay = float(tstats["length_decay"])
    thinking_decay = float(tstats["thinking_decay"])
    eoc_used = bool(tstats["eoc_used"])
    correct_think_rate = float(tstats["correct_think_rate"])

    wn = None
    if mode == "weighted_norm":
        wn = compute_weighted_norm_reward(
            variants=simple_variants,
            per_variant_p_post=(None if gated else simple_per_variant_p_post),
            u=simple_u,
            no_leak=no_leak,
            teaching=teaching,
            lambda_leak=lambda_leak,
            lambda_len=lambda_len,
            w_bar=wnorm_w_bar,
        )
        if reward_invalid and not gated:
            r_correct = r_judge = r_gate = r_length = 0.0
            r_think_length = r_eoc = r_think = 0.0
            total = 0.0
        else:
            r_correct = wn["r_correct"]
            r_judge = wn["r_leak"]
            r_gate = wn["r_gate"]
            r_length = wn["r_len"]
            r_think_length = r_eoc = r_think = 0.0
            total = wn["score"]
    elif mode == "simple":
        if reward_invalid and not gated:
            r_correct = 0.0
            r_judge = 0.0
            r_gate = 0.0
            r_length = 0.0
            r_think_length = 0.0
            r_eoc = 0.0
            r_think = 0.0
            total = 0.0
        else:
            sr = compute_simple_reward_score(
                g=simple_g,
                p_bar_pre=simple_p_bar_pre,
                u=simple_u,
                no_leak=no_leak,
                teaching=teaching,
                lambda_leak=lambda_leak,
                lambda_len=lambda_len,
            )
            r_correct = sr["r_correct"]
            r_judge = sr["r_leak"] if not gated else 0.0
            r_gate = sr["r_gate"]
            r_length = sr["r_len"] if not gated else 0.0
            r_think_length = 0.0
            r_eoc = 0.0
            r_think = 0.0
            total = sr["score"]
    elif gated:
        r_correct = 0.0
        r_length = 0.0
        r_think_length = 0.0
        r_eoc = 0.0
        r_think = 0.0
        total = r_gate
    elif reward_invalid:
        r_correct = 0.0
        r_length = 0.0
        r_think_length = 0.0
        r_eoc = 0.0
        r_think = 0.0
        total = 0.0
    else:
        r_correct = gain
        if gain > 0.0:
            r_length = gain * (length_decay - 1.0)
            r_think_length = gain * length_decay * (thinking_decay - 1.0)
        else:
            r_length = 0.0
            r_think_length = 0.0
        r_eoc = (
            float(kwargs.get("eoc_bonus", 0.0))
            if (eoc_used and gain > 0.0)
            else 0.0
        )
        r_think = float(kwargs.get("think_reward", 0.0)) * correct_think_rate
        total = (
            r_correct
            + r_judge
            + r_gate
            + r_length
            + r_think_length
            + r_eoc
            + r_think
        )

    judge_pass = (no_leak == "OK") and (teaching == "OK")
    leak_rate_early = (no_leak == "REJECT") and (tstats["num_turns"] <= 1)
    llm_unknown_rate = (
        grader_llm_unknown / grader_llm_calls if grader_llm_calls > 0 else 0.0
    )

    result = {
        "score": float(total),
        "acc": float(post_solve_rate),
        "r_correctness": float(r_correct),
        "r_judge": float(r_judge),
        "r_gate": float(r_gate),
        "gated": int(gated),
        "gate_fail_teaching_only": int(gf_teach_only),
        "gate_fail_leak_only": int(gf_leak_only),
        "gate_fail_both": int(gf_both),
        "r_length": float(r_length),
        "length_decay": float(length_decay),
        "r_think_length": float(r_think_length),
        "thinking_decay": float(thinking_decay),
        "r_eoc": float(r_eoc),
        "student_token_share": float(tstats["student_token_share"]),
        "student_tokens_total": int(tstats["student_tokens_total"]),
        "r_think": float(r_think),
        "correct_think_rate": float(correct_think_rate),
        "n_correct_think_turns": int(tstats["n_correct_think_turns"]),
        "n_think_violations": int(tstats["n_think_violations"]),
        "n_missing_think": int(tstats["n_missing_think"]),
        "pre_solve_rate": float(pre_solve_rate),
        "post_solve_rate": float(post_solve_rate),
        "delta_solve": float(delta_solve),
        "delta_solve_raw": float(delta_solve_raw),
        "used_transfer_problem": int(used_transfer),
        "pre_solve_rate_original": float(pre_solve_rate_original),
        "omit_teacher_turns": int(omit_teacher_turns),
        "student_n_incorrect_format": int(student_incorrect_format),
        "student_n_failed": int(ladder_student_failed),
        "judge_no_leak_ok": int(no_leak == "OK"),
        "leak_rate": int(no_leak == "REJECT"),
        "judge_teaching_ok": int(teaching == "OK"),
        "num_turns": int(tstats["num_turns"]),
        "teacher_tokens_total": int(tstats["teacher_tokens_total"]),
        "teacher_tokens_mean": float(tstats["teacher_tokens_mean"]),
        "thinking_tokens_total": int(tstats["thinking_tokens_total"]),
        "thinking_tokens_mean": float(tstats["thinking_tokens_mean"]),
        "visible_tokens_mean": float(tstats["visible_tokens_mean"]),
        "eoc_used": int(eoc_used),
        "judge_pass": int(judge_pass),
        "leak_rate_early": int(leak_rate_early),
        **eval_judge_metrics,
        # Route A specific metrics
        "rasch_theta": float(rasch_theta),
        "rasch_theta_sq": float(rasch_theta * rasch_theta) if rasch_valid else 0.0,
        "rasch_gain_g": float(rasch_gain_g),
        "rasch_theta_scale": float(theta_scale),
        "rasch_valid": int(rasch_valid),
        "rasch_prior_pulled": int(rasch_prior_pulled),
        "rasch_all_correct": int(rasch_all_correct),
        "rasch_all_wrong": int(rasch_all_wrong),
        "compliant_g_lt_neg02": int(
            (not gated) and rasch_valid == 1 and rasch_gain_g < -0.2
        ),
        "rasch_n_obs": int(rasch_n_obs),
        "ladder_num_variants": int(ladder_num_variants),
        "ladder_num_climbs": int(num_climbs),
        "ladder_student_calls": int(ladder_student_calls),
        "ladder_student_failed": int(ladder_student_failed),
        "ladder_reach_l1_rate": float(reach_rates[0]),
        "ladder_reach_l2_rate": float(reach_rates[1]),
        "ladder_reach_l3_rate": float(reach_rates[2]),
        "ladder_pass_l1_rate": float(pass_rates[0]),
        "ladder_pass_l2_rate": float(pass_rates[1]),
        "ladder_pass_l3_rate": float(pass_rates[2]),
        "grader_total_calls": int(grader_total_calls),
        "grader_rule_correct": int(grader_rule_correct),
        "grader_llm_calls": int(grader_llm_calls),
        "grader_llm_unknown": int(grader_llm_unknown),
        "grader_llm_unknown_rate": float(llm_unknown_rate),
        "grader_tech_failed": int(grader_tech_failed),
        # Route A-2 (simple mode) numeric telemetry
        "simple_mode": int(simple_family),
        "simple_g": float(simple_g),
        "simple_valid": int(simple_valid),
        "simple_p_bar_pre": float(simple_p_bar_pre),
        "simple_p_bar_post": float(simple_p_bar_post),
        "simple_u": float(simple_u),
        "simple_factual_vetoed": int(simple_factual_vetoed),
        "simple_leak_penalized": int(simple_leak_penalized),
        "simple_lambda_leak": float(lambda_leak),
        "simple_lambda_len": float(lambda_len),
        "wnorm_mode": int(mode == "weighted_norm"),
        "wnorm_valid": int(wn["valid"]) if (wn is not None and not (reward_invalid and not gated)) else 0,
        "wnorm_g": float(wn["g"]) if wn is not None else 0.0,
        "wnorm_w": float(wn["w"]) if wn is not None else 0.0,
        "wnorm_g_over_w": float(wn["g_over_w"]) if wn is not None else 0.0,
        "wnorm_raw_score": float(wn["raw_score"]) if wn is not None else 0.0,
        "wnorm_w_bar": float(wnorm_w_bar),
        "has_close_think_turns": int(tstats["has_close_think_turns"]),
        "unterminated_think_turns": int(tstats["unterminated_think_turns"]),
        "empty_visible_turns": int(tstats["empty_visible_turns"]),
        "empty_visible_only_turns": int(tstats["empty_visible_only_turns"]),
        "bad_len_turns": int(tstats["bad_len_turns"]),
        # Non-numeric gate status only (no text / reasoning).
        "judge_no_leak": no_leak,
        "judge_teaching": teaching,
        "gate_fail_type": gate_fail_type,
    }

    # Sanitized rollout debug log: numeric & status fields only.
    logger.debug(
        "routeA_rollout mode=%s score=%.4f theta=%.4f simple_g=%.4f u=%.4f "
        "gated=%d gate_type=%s student_calls=%d llm_calls=%d llm_unknown=%d tech_fail=%d",
        mode,
        result["score"],
        result["rasch_theta"],
        result["simple_g"],
        result["simple_u"],
        result["gated"],
        result["gate_fail_type"],
        result["ladder_student_calls"],
        result["grader_llm_calls"],
        result["grader_llm_unknown"],
        result["grader_tech_failed"],
    )
    _emit_conversation_row(
        result,
        msgs=msgs,
        mode=mode,
        split=split_tag,
        source_id=source_id_clean,
        extra_info=extra_info,
        posttest_variants=simple_posttest_details,
        conv_dir_arg=kwargs.get("eduardo_conv_dir"),
    )
    _emit_step_metric_row(
        result, split=split_tag, metrics_dir=metrics_dir, source_id=source_id_clean
    )
    _record_and_maybe_log_batch(result, interval=batch_log_interval)
    return result
