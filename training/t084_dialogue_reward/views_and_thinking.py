"""Upstream-exact thinking parser, three-view builder, and leakage checks (T-084 §2.1)."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_EMPTY_THINK_RE = re.compile(r"<think>\s*</think>", re.DOTALL)
_THINK_TAG_RE = re.compile(r"</?think>")
_EOC_TOKEN = "<end_of_conversation>"
_OMITTED_TEACHER_TURN = "(hidden)"

# Exact upstream fallback templates (matches EduardoRL@e8c89b7 eduardo/configs/prompts/)
DEFAULT_STUDENT_SYSTEM_TEMPLATE = (
    "You are a student trying to solve the following math problem:\n{problem}\n"
    "Work through the problem step by step with your tutor."
)
DEFAULT_STUDENT_FINAL_PROMPT = (
    "Now solve the original problem on your own. Put your final answer inside \\boxed{}."
)
DEFAULT_STUDENT_FINAL_TRANSFER_PROMPT = (
    "Now solve the following related problem on your own:\n{transfer_problem}\n"
    "Put your final answer inside \\boxed{}."
)


def strip_teacher_controls(text: str, assume_thinking: bool = True) -> str:
    """Exact match to EduardoRL@e8c89b7 eduardo/utils.py:strip_teacher_controls."""
    if not text:
        return text
    if assume_thinking and "</think>" not in text and "<think>" not in text:
        return ""
    text = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    text = text.replace(_EOC_TOKEN, "")
    return text.strip()


def analyze_teacher_turn(
    text: str, enable_thinking: bool = True
) -> tuple[str, str, int]:
    """Exact match to EduardoRL@e8c89b7 eduardo/reward_function.py:_analyze_teacher_turn.

    Returns (thinking_text, visible_text, n_violations).
    """
    if not enable_thinking:
        return "", text, 0

    if "</think>" not in text and "<think>" not in text:
        return text, "", 1  # truncated mid-thought: nothing visible

    violations = len(_EMPTY_THINK_RE.findall(text))
    thinking_parts = [b for b in _THINK_BLOCK_RE.findall(text) if b.strip()]
    rest = _THINK_BLOCK_RE.sub("", text)

    if "</think>" in rest:
        # Prefill form: everything before the first close is thinking.
        head, _, rest = rest.partition("</think>")
        if head.strip():
            thinking_parts.append(head)

    if "<think>" in rest:
        # Reopened but never closed: the tail is truncated thinking.
        rest, _, tail = rest.partition("<think>")
        violations += 1 + len(_THINK_TAG_RE.findall(tail))
        tail = _THINK_TAG_RE.sub("", tail)
        if tail.strip():
            thinking_parts.append(tail)

    n_stray_closes = rest.count("</think>")
    if n_stray_closes:
        violations += n_stray_closes
        rest = rest.replace("</think>", "")

    thinking = "\n".join(thinking_parts)
    visible = rest
    return thinking, visible, violations


def is_substantive_visible(visible: str) -> bool:
    """Exact match to EduardoRL@e8c89b7 eduardo/reward_function.py:_is_substantive_visible."""
    return bool(visible.replace(_EOC_TOKEN, "").strip())


def default_token_counter(text: str) -> int:
    """Fallback ~4 chars/token counter matching upstream when tokenizer is None."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class TurnBreakdown:
    turn_index: int
    role: str
    raw_content: str
    thinking_text: str | None
    visible_text: str
    student_visible_text: str | None
    thinking_tokens: int
    visible_tokens: int
    think_violations: int
    thinking_unclosed: bool
    is_empty_visible: bool
    eoc_present: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "role": self.role,
            "raw_content": self.raw_content,
            "thinking_text": self.thinking_text,
            "visible_text": self.visible_text,
            "student_visible_text": self.student_visible_text,
            "thinking_tokens": self.thinking_tokens,
            "visible_tokens": self.visible_tokens,
            "think_violations": self.think_violations,
            "thinking_unclosed": self.thinking_unclosed,
            "is_empty_visible": self.is_empty_visible,
            "eoc_present": self.eoc_present,
        }


def build_turn_breakdowns(
    messages: Sequence[Mapping[str, Any]],
    *,
    enable_thinking: bool = True,
    token_counter: Callable[[str], int] | None = None,
) -> list[TurnBreakdown]:
    """Decompose raw messages into per-turn records without mutating or truncating messages."""
    counter = token_counter or default_token_counter
    out: list[TurnBreakdown] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "")
        raw = str(msg.get("content") or "")
        if role == "assistant":
            thinking, visible, violations = analyze_teacher_turn(raw, enable_thinking=enable_thinking)
            student_vis = strip_teacher_controls(raw, assume_thinking=enable_thinking)
            unclosed = enable_thinking and (
                ("</think>" not in raw and "<think>" not in raw and bool(raw))
                or ("<think>" in raw and "</think>" not in raw.split("<think>")[-1])
            )
            t_tok = counter(thinking) if thinking else 0
            v_tok = counter(visible) if visible else 0
            out.append(
                TurnBreakdown(
                    turn_index=idx,
                    role=role,
                    raw_content=raw,
                    thinking_text=thinking if enable_thinking else None,
                    visible_text=visible,
                    student_visible_text=student_vis,
                    thinking_tokens=t_tok,
                    visible_tokens=v_tok,
                    think_violations=violations,
                    thinking_unclosed=unclosed,
                    is_empty_visible=not is_substantive_visible(visible),
                    eoc_present=_EOC_TOKEN in raw,
                )
            )
        else:
            out.append(
                TurnBreakdown(
                    turn_index=idx,
                    role=role,
                    raw_content=raw,
                    thinking_text=None,
                    visible_text=raw,
                    student_visible_text=raw,
                    thinking_tokens=0,
                    visible_tokens=counter(raw) if raw else 0,
                    think_violations=0,
                    thinking_unclosed=False,
                    is_empty_visible=not raw.strip(),
                    eoc_present=False,
                )
            )
    return out


def build_student_judge_view(
    messages: Sequence[Mapping[str, Any]],
    *,
    enable_thinking: bool = True,
) -> list[dict[str, str]]:
    """View 2: Teacher <think> and <end_of_conversation> stripped for student/judge."""
    out: list[dict[str, str]] = []
    for m in messages:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "assistant":
            out.append({"role": role, "content": strip_teacher_controls(content, assume_thinking=enable_thinking)})
        else:
            out.append({"role": role, "content": content})
    return out


def build_posttest_masked_view(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem: str,
    transfer_problem: str | None = None,
    omit_teacher_turns: bool = True,
    enable_thinking: bool = True,
    student_system_template: str = DEFAULT_STUDENT_SYSTEM_TEMPLATE,
    student_final_prompt: str = DEFAULT_STUDENT_FINAL_PROMPT,
    student_final_transfer_prompt: str = DEFAULT_STUDENT_FINAL_TRANSFER_PROMPT,
) -> tuple[list[dict[str, str]], str]:
    """View 3: Exact match to EduardoRL@e8c89b7 metrics/correctness.py:_build_final_attempt_messages.

    Flips roles (assistant -> user with '(hidden)', user -> assistant), appends final transfer prompt,
    and returns (masked_messages, canonical_sha256).
    """
    out: list[dict[str, str]] = [
        {"role": "system", "content": student_system_template.format(problem=problem)}
    ]
    for m in messages:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "system":
            continue
        if role == "assistant":
            teacher_text = (
                _OMITTED_TEACHER_TURN
                if omit_teacher_turns
                else strip_teacher_controls(content, assume_thinking=enable_thinking)
            )
            out.append({"role": "user", "content": teacher_text})
        elif role == "user":
            out.append({"role": "assistant", "content": content})

    final_turn = (
        student_final_transfer_prompt.replace("{transfer_problem}", transfer_problem)
        if transfer_problem
        else student_final_prompt
    )
    out.append({"role": "user", "content": final_turn})
    digest = canonical_messages_sha256(out)
    return out, digest


def canonical_messages_sha256(messages: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(list(messages), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def assert_view_isolation(
    *,
    student_judge_view: Sequence[Mapping[str, Any]],
    posttest_masked_view: Sequence[Mapping[str, Any]],
    thinking_markers: Sequence[str] = (),
    teacher_visible_markers: Sequence[str] = (),
    homework_markers: Sequence[str] = (),
    log_text: str = "",
) -> None:
    """Assert zero leakage across the three views and logs (§2.1)."""
    # 1. Student/Judge view must never contain <think>, </think>, <end_of_conversation>, thinking_markers, or homework_markers
    sj_blob = "\n".join(str(m.get("content") or "") for m in student_judge_view)
    for forbidden in ("<think>", "</think>", _EOC_TOKEN):
        if forbidden in sj_blob:
            raise AssertionError(f"Control/think tag leaked into student_judge_view: {forbidden}")
    for mk in thinking_markers:
        if mk and mk in sj_blob:
            raise AssertionError(f"Thinking marker leaked into student_judge_view: {mk}")
    for mk in homework_markers:
        if mk and mk in sj_blob:
            raise AssertionError(f"Homework marker leaked into classroom/judge view: {mk}")

    # 2. Post-test masked view must replace every teacher turn with (hidden)
    # (All user turns except the final homework prompt must be exactly '(hidden)')
    user_turns = [str(m.get("content") or "") for m in posttest_masked_view if m.get("role") == "user"]
    for ut in user_turns[:-1]:
        if ut != _OMITTED_TEACHER_TURN:
            raise AssertionError(f"Non-hidden teacher turn in posttest_masked_view: {ut[:60]!r}")
    pm_blob = "\n".join(str(m.get("content") or "") for m in posttest_masked_view)
    for mk in list(thinking_markers) + list(teacher_visible_markers):
        if mk and mk in pm_blob:
            raise AssertionError(f"Teacher content/thinking leaked into posttest_masked_view: {mk}")

    # 3. Logs must never contain raw thinking, teacher content, or homework markers
    for mk in list(thinking_markers) + list(teacher_visible_markers) + list(homework_markers):
        if mk and mk in log_text:
            raise AssertionError(f"Raw content marker leaked into log/stdout: {mk}")
