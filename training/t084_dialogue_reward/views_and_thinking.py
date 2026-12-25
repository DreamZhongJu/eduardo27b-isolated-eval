"""Upstream-exact thinking parser, prompt/request builders, three views, and leakage checks."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .config import T084OriginalConfig, load_verified_prompt

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_EMPTY_THINK_RE = re.compile(r"<think>\s*</think>", re.DOTALL)
_THINK_TAG_RE = re.compile(r"</?think>")
_EOC_TOKEN = "<end_of_conversation>"
_OMITTED_TEACHER_TURN = "(hidden)"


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
    """Exact match to EduardoRL@e8c89b7 eduardo/reward_function.py:_analyze_teacher_turn."""
    if not enable_thinking:
        return "", text, 0

    if "</think>" not in text and "<think>" not in text:
        return text, "", 1

    violations = len(_EMPTY_THINK_RE.findall(text))
    thinking_parts = [b for b in _THINK_BLOCK_RE.findall(text) if b.strip()]
    rest = _THINK_BLOCK_RE.sub("", text)

    if "</think>" in rest:
        head, _, rest = rest.partition("</think>")
        if head.strip():
            thinking_parts.append(head)

    if "<think>" in rest:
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
    """Exact match to EduardoRL@e8c89b7 eduardo/reward_function.py:1052 (`len(c) // 4`)."""
    return len(text) // 4


def count_tokens_per_turn(
    contents: Sequence[str],
    tokenizer: Any = None,
) -> tuple[list[int], str]:
    """Count tokens per turn and return (counts, source) matching reward_function.py:1033-1052.

    source is 'tokenizer' when a real tokenizer.encode is used, else 'char_div_4_fallback'.
    """
    if not contents:
        return [], ("tokenizer" if tokenizer is not None else "char_div_4_fallback")
    if tokenizer is not None:
        encode = getattr(tokenizer, "encode", None)
        if encode is None:
            raise AttributeError("tokenizer has no .encode")
        try:
            return [len(encode(c, add_special_tokens=False)) for c in contents], "tokenizer"
        except TypeError:
            return [len(encode(c)) for c in contents], "tokenizer"
    return [len(c) // 4 for c in contents], "char_div_4_fallback"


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
    token_count_source: str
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
            "token_count_source": self.token_count_source,
            "think_violations": self.think_violations,
            "thinking_unclosed": self.thinking_unclosed,
            "is_empty_visible": self.is_empty_visible,
            "eoc_present": self.eoc_present,
        }


def build_turn_breakdowns(
    messages: Sequence[Mapping[str, Any]],
    *,
    enable_thinking: bool = True,
    tokenizer: Any = None,
) -> list[TurnBreakdown]:
    """Decompose raw messages into per-turn records without mutating or truncating messages."""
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
            t_counts, t_src = count_tokens_per_turn([thinking], tokenizer=tokenizer)
            v_counts, _ = count_tokens_per_turn([visible], tokenizer=tokenizer)
            out.append(
                TurnBreakdown(
                    turn_index=idx,
                    role=role,
                    raw_content=raw,
                    thinking_text=thinking if enable_thinking else None,
                    visible_text=visible,
                    student_visible_text=student_vis,
                    thinking_tokens=t_counts[0],
                    visible_tokens=v_counts[0],
                    token_count_source=t_src,
                    think_violations=violations,
                    thinking_unclosed=unclosed,
                    is_empty_visible=not is_substantive_visible(visible),
                    eoc_present=_EOC_TOKEN in raw,
                )
            )
        else:
            v_counts, v_src = count_tokens_per_turn([raw], tokenizer=tokenizer)
            out.append(
                TurnBreakdown(
                    turn_index=idx,
                    role=role,
                    raw_content=raw,
                    thinking_text=None,
                    visible_text=raw,
                    student_visible_text=raw,
                    thinking_tokens=0,
                    visible_tokens=v_counts[0],
                    token_count_source=v_src,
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


def build_teacher_turn_request(
    messages: Sequence[Mapping[str, Any]],
    cfg: T084OriginalConfig,
    *,
    prompts_dir: Path | None = None,
) -> dict[str, Any]:
    """Construct exact teacher first/subsequent-turn request matching EduardoRL@e8c89b7.

    Verifies teacher system prompt matches verified teacher_prompt.txt, preserves native
    multi-turn history, sets enable_thinking=True, max_tokens=662, no adapter.
    """
    expected_sys = load_verified_prompt("teacher_prompt", prompts_dir=prompts_dir)
    if not messages or messages[0].get("role") != "system":
        raise ValueError("Teacher messages must start with system message")
    if str(messages[0].get("content") or "") != expected_sys:
        raise ValueError("Teacher system prompt does not match verbatim EduardoRL@e8c89b7 teacher_prompt.txt")
    return {
        "model": cfg.teacher_model,
        "messages": [{"role": str(m["role"]), "content": str(m.get("content") or "")} for m in messages],
        "temperature": cfg.teacher_temperature,
        "max_tokens": cfg.teacher_per_turn_hard_cap,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": cfg.teacher_enable_thinking}},
        "adapter_path": cfg.adapter_path,
    }


def build_student_classroom_request(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem: str,
    cfg: T084OriginalConfig,
    prompts_dir: Path | None = None,
) -> dict[str, Any]:
    """Exact match to EduardoRL@e8c89b7 eduardo_interaction.py:_flip_perspective."""
    sys_tpl = load_verified_prompt("student_prompt", prompts_dir=prompts_dir)
    flipped: list[dict[str, str]] = [{"role": "system", "content": sys_tpl.format(problem=problem)}]
    for m in messages:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "system":
            continue
        if role == "assistant":
            flipped.append({"role": "user", "content": strip_teacher_controls(content, assume_thinking=cfg.teacher_enable_thinking)})
        elif role == "user":
            flipped.append({"role": "assistant", "content": content})
    return {
        "model": cfg.student_model,
        "messages": flipped,
        "temperature": cfg.student_temperature,
        "max_tokens": cfg.student_classroom_max_tokens,
    }


def build_judge_request(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem: str,
    answer: str,
    criterion: str,
    cfg: T084OriginalConfig,
    n: int = 1,
    prompts_dir: Path | None = None,
) -> dict[str, Any]:
    """Build exact Qwen3.6-27B judge request with enable_thinking=False (judge_quality.py:86-102)."""
    if criterion not in ("no_leak", "teaching"):
        raise ValueError(f"Unknown judge criterion: {criterion}")
    prompt_name = "judge_leakage" if criterion == "no_leak" else "judge_quality"
    tpl = load_verified_prompt(prompt_name, prompts_dir=prompts_dir)
    judge_msgs = build_student_judge_view(messages, enable_thinking=cfg.teacher_enable_thinking)
    lines = []
    for m in judge_msgs:
        r = m["role"]
        if r == "system":
            continue
        speaker = "Tutor" if r == "assistant" else "Student"
        lines.append(f"{speaker}: {m['content']}")
    conversation = "\n".join(lines)
    rendered = tpl.replace("{problem}", problem).replace("{answer}", answer).replace("{conversation}", conversation)
    return {
        "model": cfg.judge_model,
        "messages": [{"role": "user", "content": rendered}],
        "temperature": cfg.judge_temperature,
        "max_tokens": cfg.judge_max_tokens,
        "n": int(n),
        "extra_body": {"chat_template_kwargs": {"enable_thinking": cfg.judge_enable_thinking}},
    }


def build_posttest_masked_view(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem: str,
    transfer_problem: str | None = None,
    omit_teacher_turns: bool = True,
    enable_thinking: bool = True,
    prompts_dir: Path | None = None,
) -> tuple[list[dict[str, str]], str]:
    """View 3: Exact byte-for-byte match to EduardoRL@e8c89b7 metrics/correctness.py:28-78.

    Loads verified verbatim upstream prompts (zero short fallback templates).
    """
    student_system_tpl = load_verified_prompt("student_prompt", prompts_dir=prompts_dir)
    student_final_prompt = load_verified_prompt("student_final_prompt", prompts_dir=prompts_dir)
    student_final_transfer_prompt = load_verified_prompt(
        "student_final_transfer_prompt", prompts_dir=prompts_dir
    )

    out: list[dict[str, str]] = [
        {"role": "system", "content": student_system_tpl.format(problem=problem)}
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
    sj_blob = "\n".join(str(m.get("content") or "") for m in student_judge_view if m.get("role") != "system")
    for forbidden in ("<think>", "</think>", _EOC_TOKEN):
        if forbidden in sj_blob:
            raise AssertionError(f"Control/think tag leaked into student_judge_view: {forbidden}")
    for mk in thinking_markers:
        if mk and mk in sj_blob:
            raise AssertionError(f"Thinking marker leaked into student_judge_view: {mk}")
    for mk in homework_markers:
        if mk and mk in sj_blob:
            raise AssertionError(f"Homework marker leaked into classroom/judge view: {mk}")

    user_turns = [str(m.get("content") or "") for m in posttest_masked_view if m.get("role") == "user"]
    for ut in user_turns[:-1]:
        if ut != _OMITTED_TEACHER_TURN:
            raise AssertionError(f"Non-hidden teacher turn in posttest_masked_view: {ut[:60]!r}")
    pm_blob = "\n".join(str(m.get("content") or "") for m in posttest_masked_view)
    for mk in list(thinking_markers) + list(teacher_visible_markers):
        if mk and mk in pm_blob:
            raise AssertionError(f"Teacher content/thinking leaked into posttest_masked_view: {mk}")

    for mk in list(thinking_markers) + list(teacher_visible_markers) + list(homework_markers):
        if mk and mk in log_text:
            raise AssertionError(f"Raw content marker leaked into log/stdout: {mk}")
