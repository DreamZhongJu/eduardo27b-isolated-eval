"""Requirement 6: Visible-text sanitization & private-tag assertions on ACTUAL student and judge payloads.

Self-contained replication of T-074 v9/v10 visible-text sanitization inside ``t074_dppo_probe/``
(zero edits to frozen T-017, EduardoRL, or legacy T-074 files).

CRITICAL Inbox #34 rule:
- Student unclosed tags (``<cs_bsp_memory>`` or ``<think>``) MUST raise
  ``StudentUnclosedTagStopError`` and IMMEDIATELY STOP the run without scoring that lesson.
  Legacy v10 ``student_unclosed_tag -> 0`` and ``-0.2 continue`` rules are NOT enabled.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

END_OF_CONVERSATION = "<end_of_conversation>"

FORBIDDEN_VISIBLE_PRIVATE_TOKENS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<cs_bsp_memory>",
    "</cs_bsp_memory>",
    "[Spine]",
    "[State]",
    "[Phase]",
)

TEACHER_FORBIDDEN_VISIBLE_TOKENS: tuple[str, ...] = (
    END_OF_CONVERSATION,
    *FORBIDDEN_VISIBLE_PRIVATE_TOKENS,
    "[Plan]",
)

STUDENT_FORBIDDEN_VISIBLE_TOKENS: tuple[str, ...] = (
    END_OF_CONVERSATION,
    *FORBIDDEN_VISIBLE_PRIVATE_TOKENS,
)

_THINK_TAG_TOKEN_RE = re.compile(r"<\s*(/?)\s*think(?:\b[^>]*)?>", re.IGNORECASE)
_MEMORY_TAG_TOKEN_RE = re.compile(r"<\s*(/?)\s*cs_bsp_memory(?:\b[^>]*)?>", re.IGNORECASE)
_EOC_RE = re.compile(re.escape(END_OF_CONVERSATION), re.IGNORECASE)
_PROTOCOL_LINE_RE = re.compile(r"(?im)^[ \t]*\[(?:Spine|State|Phase|Plan)\][^\n]*(?:\n|$)")
_PROTOCOL_INLINE_RE = re.compile(r"\[(?:Spine|State|Phase|Plan)\]", re.IGNORECASE)
_STUDENT_PROTOCOL_INLINE_RE = re.compile(r"\[(?:Spine|State|Phase)\]", re.IGNORECASE)


class PrivateTagLeakError(ValueError):
    """Raised when private thinking/protocol tags leak or have malformed boundaries."""


class StudentUnclosedTagStopError(PrivateTagLeakError):
    """Inbox #34 hard stop: student utterance contains an unclosed private/memory tag.

    Must immediately stop and NOT score the lesson.
    """


def _has_unclosed_tag(text: str, token_re: re.Pattern[str]) -> bool:
    depth = 0
    for m in token_re.finditer(text or ""):
        is_close = bool(m.group(1))
        if not is_close:
            depth += 1
        else:
            if depth == 0:
                return True
            depth -= 1
    return depth != 0


def check_student_unclosed_tag(content: str, *, context: str = "student") -> None:
    """Immediately stop if a student turn has an unclosed <cs_bsp_memory> or <think> tag."""
    raw = str(content or "")
    if _has_unclosed_tag(raw, _MEMORY_TAG_TOKEN_RE):
        raise StudentUnclosedTagStopError(
            f"STOP_STUDENT_UNCLOSED_TAG ({context}): student turn contains unclosed/orphan <cs_bsp_memory> tag; "
            "halting without scoring lesson per Inbox #34"
        )
    if _has_unclosed_tag(raw, _THINK_TAG_TOKEN_RE):
        raise StudentUnclosedTagStopError(
            f"STOP_STUDENT_UNCLOSED_TAG ({context}): student turn contains unclosed/orphan <think> tag; "
            "halting without scoring lesson per Inbox #34"
        )


def _strip_paired_tag_strict(
    text: str,
    token_re: re.Pattern[str],
    *,
    tag_name: str,
    context: str,
    allow_leading_implicit_open: bool = False,
) -> str:
    """Remove well-formed non-nested paired tag blocks; fail closed on malformed/nested/unclosed tags."""
    raw = str(text or "")
    tokens = list(token_re.finditer(raw))
    if not tokens:
        return raw

    out_parts: list[str] = []
    cursor = 0
    idx = 0

    if allow_leading_implicit_open and bool(tokens[0].group(1)):
        cursor = tokens[0].end()
        idx = 1

    while idx < len(tokens):
        tok = tokens[idx]
        is_close = bool(tok.group(1))
        if is_close:
            raise PrivateTagLeakError(f"Orphan closing </{tag_name}> tag in {context}")
        if idx + 1 >= len(tokens):
            raise PrivateTagLeakError(f"Unclosed opening <{tag_name}> tag in {context}")
        nxt = tokens[idx + 1]
        if not bool(nxt.group(1)):
            raise PrivateTagLeakError(f"Nested opening <{tag_name}> tag in {context}")
        out_parts.append(raw[cursor : tok.start()])
        cursor = nxt.end()
        idx += 2

    out_parts.append(raw[cursor:])
    return "".join(out_parts)


def sanitize_teacher_visible_text(text: str, *, assume_thinking: bool = True, context: str = "teacher") -> str:
    """Strip teacher <think>, <cs_bsp_memory>, <end_of_conversation>, and protocol lines; fail closed on leaks.

    Matches ``EduardoRL/eduardo/utils.py:278-279``: when ``assume_thinking=True`` (Qwen3.5 chat
    template pre-fills ``<think>``) and the teacher output contains NEITHER ``<think>`` NOR
    ``</think>``, the turn hit the 662-token cap inside private thinking and MUST return ``""``
    so private reasoning never leaks to the student or judge.
    """
    raw = str(text or "")
    if not raw:
        return ""
    if assume_thinking and not _THINK_TAG_TOKEN_RE.search(raw):
        return ""
    stripped = _strip_paired_tag_strict(
        raw,
        _THINK_TAG_TOKEN_RE,
        tag_name="think",
        context=context,
        allow_leading_implicit_open=assume_thinking,
    )
    stripped = _strip_paired_tag_strict(
        stripped,
        _MEMORY_TAG_TOKEN_RE,
        tag_name="cs_bsp_memory",
        context=context,
        allow_leading_implicit_open=False,
    )
    stripped = _EOC_RE.sub("", stripped)
    stripped = _PROTOCOL_LINE_RE.sub("", stripped)
    stripped = stripped.strip()

    if _THINK_TAG_TOKEN_RE.search(stripped) or _MEMORY_TAG_TOKEN_RE.search(stripped):
        raise PrivateTagLeakError(f"Private tag remained after teacher sanitization ({context})")
    if _PROTOCOL_INLINE_RE.search(stripped):
        raise PrivateTagLeakError(f"Inline private protocol tag leaked in teacher visible text ({context})")
    if _EOC_RE.search(stripped):
        raise PrivateTagLeakError(f"End-of-conversation control token remained in teacher visible text ({context})")
    return stripped


def sanitize_student_visible_text(text: str, *, context: str = "student") -> str:
    """Validate student visible text: preserve [Plan], STOP immediately on unclosed tags or private tags."""
    raw = str(text or "")
    check_student_unclosed_tag(raw, context=context)
    if _THINK_TAG_TOKEN_RE.search(raw):
        raise PrivateTagLeakError(f"Student turn contains <think> tag ({context})")
    if _MEMORY_TAG_TOKEN_RE.search(raw):
        raise PrivateTagLeakError(f"Student turn contains <cs_bsp_memory> tag ({context})")
    if _STUDENT_PROTOCOL_INLINE_RE.search(raw):
        raise PrivateTagLeakError(f"Student turn contains private protocol tag ({context})")
    if _EOC_RE.search(raw):
        raise PrivateTagLeakError(f"Student turn contains <end_of_conversation> ({context})")
    return raw


def assert_messages_no_private_tags(
    messages: Sequence[Mapping[str, Any]],
    *,
    perspective: str = "judge",
    context: str = "payload",
) -> None:
    """Assert that the ACTUAL messages sent to the student or judge contain zero leaked private tags.

    ``perspective``:
      - ``"judge"``: teacher is ``assistant``, student is ``user`` (system ignored).
      - ``"student"``: flipped perspective where teacher is ``user``, student is ``assistant`` (system ignored).
    """
    if perspective not in ("judge", "student"):
        raise ValueError(f"Invalid perspective: {perspective!r}")

    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        if role == "system":
            continue
        is_teacher = (role == "assistant") if perspective == "judge" else (role == "user")
        is_student = (role == "user") if perspective == "judge" else (role == "assistant")

        if is_student:
            check_student_unclosed_tag(content, context=f"{context}[{idx}]:student")
            for tok in STUDENT_FORBIDDEN_VISIBLE_TOKENS:
                if tok.lower() in content.lower():
                    raise PrivateTagLeakError(
                        f"Private token {tok!r} leaked in {perspective} payload student turn [{idx}]"
                    )
            if _THINK_TAG_TOKEN_RE.search(content) or _MEMORY_TAG_TOKEN_RE.search(content):
                raise PrivateTagLeakError(f"Private tag leaked in {perspective} payload student turn [{idx}]")
            if _STUDENT_PROTOCOL_INLINE_RE.search(content):
                raise PrivateTagLeakError(f"Protocol tag leaked in {perspective} payload student turn [{idx}]")
        elif is_teacher:
            for tok in TEACHER_FORBIDDEN_VISIBLE_TOKENS:
                if tok.lower() in content.lower():
                    raise PrivateTagLeakError(
                        f"Private token {tok!r} leaked in {perspective} payload teacher turn [{idx}]"
                    )
            if _THINK_TAG_TOKEN_RE.search(content) or _MEMORY_TAG_TOKEN_RE.search(content):
                raise PrivateTagLeakError(f"Private tag leaked in {perspective} payload teacher turn [{idx}]")
            if _PROTOCOL_INLINE_RE.search(content):
                raise PrivateTagLeakError(f"Protocol tag leaked in {perspective} payload teacher turn [{idx}]")


def prepare_student_payload(
    student_system: str,
    teacher_view_messages: Sequence[Mapping[str, Any]],
    *,
    assume_thinking: bool = True,
) -> list[dict[str, str]]:
    """Build & assert the exact flipped student-view payload (teacher->user sanitized, student->assistant checked)."""
    flipped: list[dict[str, str]] = [{"role": "system", "content": str(student_system)}]
    for idx, msg in enumerate(teacher_view_messages):
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        if role == "system":
            continue
        if role == "assistant":
            clean = sanitize_teacher_visible_text(
                content, assume_thinking=assume_thinking, context=f"student_payload.teacher[{idx}]"
            )
            flipped.append({"role": "user", "content": clean})
        elif role == "user":
            clean = sanitize_student_visible_text(content, context=f"student_payload.student[{idx}]")
            flipped.append({"role": "assistant", "content": clean})
    assert_messages_no_private_tags(flipped, perspective="student", context="student_payload")
    return flipped


def prepare_judge_payload(
    teacher_view_messages: Sequence[Mapping[str, Any]],
    *,
    assume_thinking: bool = True,
) -> list[dict[str, Any]]:
    """Build & assert the exact judge payload (teacher turns sanitized, student turns checked)."""
    cleaned: list[dict[str, Any]] = []
    for idx, msg in enumerate(teacher_view_messages):
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        if role == "system":
            cleaned.append(dict(msg))
        elif role == "assistant":
            c = sanitize_teacher_visible_text(
                content, assume_thinking=assume_thinking, context=f"judge_payload.teacher[{idx}]"
            )
            cleaned.append({**msg, "content": c})
        elif role == "user":
            c = sanitize_student_visible_text(content, context=f"judge_payload.student[{idx}]")
            cleaned.append({**msg, "content": c})
        else:
            cleaned.append(dict(msg))
    assert_messages_no_private_tags(cleaned, perspective="judge", context="judge_payload")
    return cleaned
