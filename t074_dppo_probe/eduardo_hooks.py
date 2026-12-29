"""EduardoRL boundary hooks: visible-text cleaning, student unclosed-tag stop, inline grading time, 662 cap.

Frozen EduardoRL is not edited; these wrappers are installed in every Ray worker by the setup hook.
"""
from __future__ import annotations

import contextvars
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Optional

from .constants import TEACHER_TURN_MAX_TOKENS
from .sanitize_guard import (
    assert_messages_no_private_tags,
    check_student_unclosed_tag,
    prepare_judge_payload,
    prepare_student_payload,
    sanitize_student_visible_text,
    sanitize_teacher_visible_text,
)

INLINE_GRADING_LOG = "inline_grading.jsonl"

# Pre-sanitized judge messages computed inside _wrapped_reward_func, so judge_quality.majority_vote receives the
# exact sanitized messages (662-truncated think -> "") while eduardo_reward_func keeps raw `msgs` for
# `_analyze_teacher_turn` thinking-token decay.
_CURRENT_SANITIZED_JUDGE_MSGS: contextvars.ContextVar[Optional[list[dict[str, Any]]]] = (
    contextvars.ContextVar("t074_current_sanitized_judge_msgs", default=None)
)


def record_inline_grading(start_unix: float, end_unix: float, ok: bool) -> None:
    """Append one lesson's grading interval (times only) for the driver to aggregate."""
    logs_dir = os.environ.get("T074_LOGS_DIR", "").strip()
    if not logs_dir:
        return
    line = json.dumps([round(start_unix, 4), round(end_unix, 4), int(ok)]) + "\n"
    fd = os.open(str(Path(logs_dir) / INLINE_GRADING_LOG), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line.encode("ascii"))
    finally:
        os.close(fd)


def summarize_inline_grading(logs_dir: Path, start_unix: float, end_unix: float) -> dict[str, Any]:
    """Grading runs inside ``gen``. Report lesson count, summed seconds and the wall time with any grading active."""
    path = Path(logs_dir) / INLINE_GRADING_LOG
    spans: list[tuple[float, float]] = []
    if path.is_file():
        for line in path.read_text(encoding="ascii").splitlines():
            t0, t1, _ok = json.loads(line)
            if t0 >= start_unix and t1 <= end_unix:
                spans.append((t0, t1))
    active = 0.0
    cursor = float("-inf")
    for t0, t1 in sorted(spans):
        if t1 > cursor:
            active += t1 - max(t0, cursor)
            cursor = t1
    return {
        "lessons": len(spans),
        "cumulative_s": round(sum(b - a for a, b in spans), 4),
        "active_wall_s": round(active, 4),
        "note": "inside gen; not a separate wall-clock phase",
    }


def resolved_per_turn_cap(agent_loop: Any) -> int:
    return int(agent_loop.max_tokens_per_turn) + int(agent_loop.max_thinking_tokens_per_turn)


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
    agent_loop_cls: Any = None,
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
      5. ``EduardoAgentLoop.__init__`` (refuses any per-turn cap other than 150+512=662)
    """
    status = {
        "interaction_hooked": False,
        "reward_hooked": False,
        "judge_quality_hooked": False,
        "correctness_hooked": False,
        "agent_loop_cap_checked": False,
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
                started = time.time()
                ok = False
                try:
                    # Preserve original raw `msgs` so reward_function.py:723 `_analyze_teacher_turn`
                    # still computes exact thinking-token counts and decay.
                    result = await orig_fn(*args, **kwargs)
                    ok = True
                    return result
                finally:
                    record_inline_grading(started, time.time(), ok)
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

    # 5. Tutor per-turn cap: the frozen loop silently falls back to 400+400 when it finds no budget in the config
    if agent_loop_cls is None:
        try:
            from eduardo.eduardo_agent_loop import EduardoAgentLoop as agent_loop_cls
        except Exception as exc:
            if require_eduardo:
                raise RuntimeError(f"Failed to import EduardoAgentLoop for the 662 cap check: {exc}") from exc
            agent_loop_cls = None
    if agent_loop_cls is not None:
        orig_init = agent_loop_cls.__init__
        if not getattr(orig_init, "_t074_cap_checked", False):
            def _init_with_cap_check(self, *args, **kwargs):
                orig_init(self, *args, **kwargs)
                cap = resolved_per_turn_cap(self)
                if cap != TEACHER_TURN_MAX_TOKENS:
                    raise RuntimeError(f"Tutor per-turn cap resolved to {cap}, expected {TEACHER_TURN_MAX_TOKENS}")

            _init_with_cap_check._t074_cap_checked = True  # type: ignore[attr-defined]
            agent_loop_cls.__init__ = _init_with_cap_check
        status["agent_loop_cap_checked"] = True

    if require_eduardo and not all(status.values()):
        raise RuntimeError(f"Fail-closed: EduardoRL hooks not fully installed: {status}")
    return status
