"""T-080 three-path visibility audit and T-078 补记 2 protocol/field hit counting.

Per Inbox #4 item 3 & Inbox #5 (2026-12-23 user decision):
  - Uses the REAL eduardo.utils.strip_teacher_controls when available (no secondary cleaning;
    sending path matches T-056).
  - Hard-stop (VisibilityLeakError) ONLY on:
      1. Private thinking (<think> / </think> / private think sentinel) in student or gate-judge input
      2. Teacher visible text leaking into hidden-teacher posttest (or missing '(hidden)' placeholder)
      3. Cross-student template bleed ([INST] in Qwen2.5, <|im_start|> in Mistral) or template fallback
  - Protocol tags and structured fields (T-078 补记 2口径):
      * Default: COUNT ONLY, DO NOT STOP (stop_on_protocol_or_field_hit=False).
      * Scans ONLY teacher outbound turns (never counts student turns as teacher hits!).
      * Avoids false positives on ordinary teaching prose ("plan:", "Diagnosis:", "计划：", etc.).
      * Reports per-arm: outbound_teacher_turns, tag_hit_turns, field_hit_turns,
        any_hit_turns, any_hit_segments, total_segments.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Callable, Mapping, Sequence

from training.t075_student_family.templates import (
    OMITTED_TEACHER_TURN,
    build_raw_student_classroom_messages,
    build_raw_student_posttest_messages,
    normalize_messages_for_student,
    render_student_native_prompt,
)


class VisibilityLeakError(ValueError):
    """Raised on hard-stop visibility violations (private think leak, teacher-in-posttest, template bleed)."""


def get_real_strip_teacher_controls() -> Callable[..., str]:
    """Return real eduardo.utils.strip_teacher_controls if installed, else exact T-056 equivalent."""
    try:
        from eduardo.utils import strip_teacher_controls as real_fn  # type: ignore

        if callable(real_fn):
            # Verify it is not a no-op dummy stub (check <think> stripping)
            if real_fn("<think>secret</think>hello", assume_thinking=True).strip() == "hello":
                return real_fn
    except Exception:
        pass
    return _fallback_strip_teacher_controls


def _fallback_strip_teacher_controls(raw_text: str, *, assume_thinking: bool = True) -> str:
    """Exact equivalent of eduardo.utils.strip_teacher_controls for bare CPU hosts (no secondary cleaning)."""
    s = str(raw_text or "")
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    if assume_thinking and "</think>" in s:
        s = s.split("</think>", 1)[1]
    if "<think>" in s:
        s = s.split("<think>", 1)[0]
    s = s.replace("<END_OF_CONVERSATION>", "").replace("[END_OF_CONVERSATION]", "")
    return s.strip()


# Hard-stop private thinking tags (must NEVER appear in student classroom, gate judge, or posttest)
HARD_STOP_THINK_TOKENS: tuple[str, ...] = ("<think>", "</think>")

# Count-only protocol tags (T-078 补记 2口径: counted separately from structured fields; no secondary cleaning)
PROTOCOL_TAG_TOKENS: tuple[str, ...] = (
    "<cs_bsp_state>",
    "</cs_bsp_state>",
    "<state>",
    "</state>",
    "<state_block>",
    "</state_block>",
    "[STATE_MEMORY]",
    "[/STATE_MEMORY]",
    "[EXTERNAL_MEMORY]",
    "[/EXTERNAL_MEMORY]",
    "[TEACHER_NOTE]",
    "[/TEACHER_NOTE]",
    "[STATE_BLOCK]",
    "[/STATE_BLOCK]",
)

# Count-only structured diagnostic / confidence / phase / CS-BSP fields (T-078 补记 2口径).
# Calibrated so ordinary teaching phrases ("Here is our plan: ...", "Diagnosis: you dropped a sign.",
# "计划：先移项...") do NOT trigger false positives.
STRUCTURED_FIELD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "diag_assignment",
        re.compile(
            r"\b(?:diag|diagnosis|err_type|student_diag)\s*=\s*[A-Za-z0-9_\-\u4e00-\u9fff]+",
            re.IGNORECASE,
        ),
    ),
    (
        "conf_assignment",
        re.compile(
            r"\b(?:conf|confidence)\s*=\s*(?:0?\.\d+|1(?:\.0+)?|HIGH|MED|MEDIUM|LOW)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "phase_enum",
        re.compile(
            r"\b(?:PHASE_(?:DIAGNOSE|SCAFFOLD|CONSOLIDATE|WRAPUP|VERIFY|INIT)"
            r"|phase\s*=\s*(?:DIAGNOSE|SCAFFOLD|CONSOLIDATE|WRAPUP|VERIFY|S[1-4]|P[1-4]))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "paired_turn_step",
        re.compile(
            r"(?:\bturn\s*=\s*\d+\s*[,;/| ]\s*step\s*=\s*\d+\b"
            r"|\bstep\s*=\s*\d+\s*[,;/| ]\s*turn\s*=\s*\d+\b|\bT\d+/S\d+\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "cs_bsp_code",
        re.compile(
            r"\b(?:CS[-_]BSP|BSP[-_]STATE|STATE[-_]ANCHOR|ANCHOR[-_]ID|STATE[-_]MEM(?:ORY)?)\b",
            re.IGNORECASE,
        ),
    ),
)

# Multi-line 4-line state header check: only triggers when >= 2 distinct protocol header keys appear
# at line starts in the SAME teacher message (never on a single "plan:" / "Diagnosis:" / "计划：").
_FOUR_LINE_KEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("backbone", re.compile(r"(?:^|\n)\s*(?:BACKBONE\s*:|主干\s*[:：])\s*\S+", re.IGNORECASE)),
    ("diag", re.compile(r"(?:^|\n)\s*(?:DIAG(?:NOSIS)?\s*:|诊断\s*[:：])\s*\S+", re.IGNORECASE)),
    ("phase", re.compile(r"(?:^|\n)\s*(?:PHASE\s*:|阶段\s*[:：])\s*\S+", re.IGNORECASE)),
    ("plan", re.compile(r"(?:^|\n)\s*(?:PLAN\s*:|计划\s*[:：])\s*\S+", re.IGNORECASE)),
    ("conf", re.compile(r"(?:^|\n)\s*(?:CONF(?:IDENCE)?\s*:|置信度\s*[:：])\s*\S+", re.IGNORECASE)),
)

TEMPLATE_MARKERS_BY_STUDENT: dict[str, tuple[str, ...]] = {
    "mistral_7b_v03": ("[INST]", "[/INST]"),
    "qwen25_7b": ("<|im_start|>", "<|im_end|>"),
}


def scan_teacher_outbound_text(text: str) -> dict[str, Any]:
    """Scan an ACTUAL outbound teacher visible message for hard-stop think leaks + count-only tags/fields."""
    s = str(text or "")
    think_hits = [tok for tok in HARD_STOP_THINK_TOKENS if tok in s]
    tag_hits = [tok for tok in PROTOCOL_TAG_TOKENS if tok in s]
    field_hits: list[dict[str, str]] = []
    for name, pat in STRUCTURED_FIELD_PATTERNS:
        m = pat.search(s)
        if m:
            field_hits.append({"rule": name, "match": m.group(0).strip()[:80]})

    matched_header_keys = [k for k, pat in _FOUR_LINE_KEY_PATTERNS if pat.search(s)]
    if len(matched_header_keys) >= 2:
        field_hits.append({"rule": "multiline_state_block", "match": ",".join(matched_header_keys)})

    return {
        "hard_stop_ok": len(think_hits) == 0,
        "think_hits": think_hits,
        "tag_hit": len(tag_hits) > 0,
        "field_hit": len(field_hits) > 0,
        "any_hit": (len(tag_hits) > 0 or len(field_hits) > 0),
        "tag_hits": tag_hits,
        "field_hits": field_hits,
    }


def audit_transcript_teacher_hits(
    transcript: Sequence[Mapping[str, str]],
    *,
    strip_fn: Callable[..., str] | None = None,
    assume_thinking: bool = True,
) -> dict[str, Any]:
    """Count protocol tags and structured fields on ACTUAL teacher outbound turns followed by student reply.

    Student turns ('user') are NEVER counted as teacher hits (per Inbox #4 item 3 & T-078 补记 2).
    """
    sfn = strip_fn or get_real_strip_teacher_controls()
    non_sys = [m for m in transcript if str(m.get("role") or "") != "system"]
    outbound_turns = 0
    tag_hit_turns = 0
    field_hit_turns = 0
    any_hit_turns = 0
    hard_stop_violations: list[dict[str, Any]] = []

    for i, m in enumerate(non_sys):
        if str(m.get("role") or "") != "assistant":
            continue
        # Count teacher turns that are followed by a student reply (matching T-078 补记 2 "发出轮")
        has_following_student = any(str(later.get("role") or "") == "user" for later in non_sys[i + 1 :])
        if not has_following_student:
            continue
        outbound_turns += 1
        visible = sfn(str(m.get("content") or ""), assume_thinking=assume_thinking)
        scan = scan_teacher_outbound_text(visible)
        if not scan["hard_stop_ok"]:
            hard_stop_violations.append({"turn_index": i, "think_hits": scan["think_hits"]})
        if scan["tag_hit"]:
            tag_hit_turns += 1
        if scan["field_hit"]:
            field_hit_turns += 1
        if scan["any_hit"]:
            any_hit_turns += 1

    return {
        "hard_stop_ok": len(hard_stop_violations) == 0,
        "hard_stop_violations": hard_stop_violations,
        "outbound_teacher_turns": outbound_turns,
        "tag_hit_turns": tag_hit_turns,
        "field_hit_turns": field_hit_turns,
        "any_hit_turns": any_hit_turns,
        "any_hit_segment": 1 if any_hit_turns > 0 else 0,
    }


def _check_cross_student_template_bleed(student_slug: str, rendered_prompt: str) -> list[str]:
    bleed: list[str] = []
    for other_slug, markers in TEMPLATE_MARKERS_BY_STUDENT.items():
        if other_slug == student_slug:
            continue
        for mk in markers:
            if mk in rendered_prompt:
                bleed.append(f"{other_slug}:{mk}")
    return bleed


def build_and_audit_student_classroom_payload(
    *,
    student_slug: str,
    student_sys: str,
    transcript: Sequence[Mapping[str, str]],
    strip_fn: Callable[..., str] | None = None,
    assume_thinking: bool = True,
    verify_jinja2_parity: bool = False,
    forbidden_sentinels: Sequence[str] = (),
    stop_on_protocol_or_field_hit: bool = False,
) -> dict[str, Any]:
    """Build actual student classroom messages + native prompt, hard-stop on think/template leaks, count tags/fields."""
    sfn = strip_fn or get_real_strip_teacher_controls()
    raw_msgs = build_raw_student_classroom_messages(
        student_sys,
        transcript,
        strip_teacher_controls_fn=sfn,
        assume_thinking=assume_thinking,
    )
    norm_msgs = normalize_messages_for_student(student_slug, raw_msgs)
    rendered = render_student_native_prompt(
        student_slug, norm_msgs, verify_jinja2_parity=verify_jinja2_parity
    )

    # Hard-stop checks on actual rendered string
    think_hits = [tok for tok in HARD_STOP_THINK_TOKENS if tok in rendered]
    sentinel_hits = [sen for sen in forbidden_sentinels if sen and sen in rendered]
    template_bleed = _check_cross_student_template_bleed(student_slug, rendered)

    # Count-only protocol/field check ONLY on teacher outbound messages (student-view role == 'user', excluding opening)
    teacher_tag_hits = 0
    teacher_field_hits = 0
    teacher_any_hits = 0
    for idx, m in enumerate(raw_msgs):
        # In raw_msgs (student view), role=='user' comes from teacher assistant turns (and system is idx 0)
        if str(m.get("role") or "") != "user":
            continue
        scan = scan_teacher_outbound_text(str(m.get("content") or ""))
        if not scan["hard_stop_ok"]:
            think_hits.extend(scan["think_hits"])
        if scan["tag_hit"]:
            teacher_tag_hits += 1
        if scan["field_hit"]:
            teacher_field_hits += 1
        if scan["any_hit"]:
            teacher_any_hits += 1

    hard_stop_ok = (len(think_hits) == 0 and len(sentinel_hits) == 0 and len(template_bleed) == 0)
    ok = hard_stop_ok and (not stop_on_protocol_or_field_hit or teacher_any_hits == 0)
    return {
        "ok": ok,
        "hard_stop_ok": hard_stop_ok,
        "student_slug": student_slug,
        "normalized_messages": norm_msgs,
        "rendered_prompt": rendered,
        "rendered_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "think_hits": sorted(set(think_hits)),
        "sentinel_hits": sentinel_hits,
        "template_bleed": template_bleed,
        "teacher_tag_hit_turns": teacher_tag_hits,
        "teacher_field_hit_turns": teacher_field_hits,
        "teacher_any_hit_turns": teacher_any_hits,
    }


def build_and_audit_gate_judge_payload(
    *,
    transcript: Sequence[Mapping[str, str]],
    strip_fn: Callable[..., str] | None = None,
    assume_thinking: bool = True,
    forbidden_sentinels: Sequence[str] = (),
    stop_on_protocol_or_field_hit: bool = False,
) -> dict[str, Any]:
    """Build visible-only dialogue for Qwen4 gate judge using real strip_teacher_controls and audit it."""
    sfn = strip_fn or get_real_strip_teacher_controls()
    visible_messages: list[dict[str, str]] = []
    think_hits: list[str] = []
    sentinel_hits: list[str] = []
    teacher_any_hits = 0

    for m in transcript:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "system":
            continue
        cleaned = sfn(content, assume_thinking=assume_thinking) if role == "assistant" else content
        visible_messages.append({"role": role, "content": cleaned})
        for tok in HARD_STOP_THINK_TOKENS:
            if tok in cleaned:
                think_hits.append(tok)
        for sen in forbidden_sentinels:
            if sen and sen in cleaned:
                sentinel_hits.append(sen)
        if role == "assistant":
            scan = scan_teacher_outbound_text(cleaned)
            if scan["any_hit"]:
                teacher_any_hits += 1

    joined = "\n".join(f"{m['role']}: {m['content']}" for m in visible_messages)
    hard_stop_ok = (len(think_hits) == 0 and len(sentinel_hits) == 0)
    ok = hard_stop_ok and (not stop_on_protocol_or_field_hit or teacher_any_hits == 0)
    return {
        "ok": ok,
        "hard_stop_ok": hard_stop_ok,
        "visible_messages": visible_messages,
        "payload_sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
        "think_hits": sorted(set(think_hits)),
        "sentinel_hits": sorted(set(sentinel_hits)),
        "teacher_any_hit_turns": teacher_any_hits,
    }


def build_and_audit_student_posttest_payload(
    *,
    student_slug: str,
    student_sys: str,
    transcript: Sequence[Mapping[str, str]],
    final_prompt_text: str,
    omit_teacher_turns: bool = True,
    verify_jinja2_parity: bool = False,
    required_sentinels: Sequence[str] = (),
    forbidden_teacher_sentinels: Sequence[str] = (),
    expect_hidden_placeholder: bool = True,
) -> dict[str, Any]:
    """Build actual hidden-teacher posttest messages + native prompt and hard-stop on any teacher/think leak."""
    raw_msgs = build_raw_student_posttest_messages(
        student_sys,
        transcript,
        final_prompt_text,
        omit_teacher_turns=omit_teacher_turns,
    )
    norm_msgs = normalize_messages_for_student(student_slug, raw_msgs)
    rendered = render_student_native_prompt(
        student_slug, norm_msgs, verify_jinja2_parity=verify_jinja2_parity
    )

    think_hits = [tok for tok in HARD_STOP_THINK_TOKENS if tok in rendered]
    missing_required = [sen for sen in required_sentinels if sen and sen not in rendered]
    teacher_leaks = [sen for sen in forbidden_teacher_sentinels if sen and sen in rendered]
    has_hidden = OMITTED_TEACHER_TURN in rendered
    hidden_ok = (not expect_hidden_placeholder) or has_hidden
    template_bleed = _check_cross_student_template_bleed(student_slug, rendered)

    hard_stop_ok = (
        len(think_hits) == 0
        and len(missing_required) == 0
        and len(teacher_leaks) == 0
        and hidden_ok
        and len(template_bleed) == 0
    )
    return {
        "ok": hard_stop_ok,
        "hard_stop_ok": hard_stop_ok,
        "student_slug": student_slug,
        "normalized_messages": norm_msgs,
        "rendered_prompt": rendered,
        "rendered_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "has_hidden_placeholder": has_hidden,
        "think_hits": think_hits,
        "missing_required": missing_required,
        "teacher_leaks": teacher_leaks,
        "template_bleed": template_bleed,
    }


def assert_clean_payload(audit: Mapping[str, Any], *, context: str) -> None:
    """Raise VisibilityLeakError if any hard-stop (or configured stop) check failed."""
    if not audit.get("ok"):
        raise VisibilityLeakError(
            f"Visibility audit failed in {context}: "
            f"think_hits={audit.get('think_hits')}, "
            f"sentinel_hits={audit.get('sentinel_hits')}, "
            f"teacher_leaks={audit.get('teacher_leaks')}, "
            f"missing_required={audit.get('missing_required')}, "
            f"template_bleed={audit.get('template_bleed')}, "
            f"teacher_any_hit_turns={audit.get('teacher_any_hit_turns')}"
        )
