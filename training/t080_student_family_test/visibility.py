"""T-080 three-path visibility audit and T-078 structured-field residual detection.

Audits the ACTUAL outbound payloads on all three paths:
  1. Student classroom input (rendered native prompt + outbound messages)
  2. Teaching & no-leak gate judge input (private thinking stripped)
  3. Hidden-teacher posttest input (rendered native prompt + outbound messages)

Addresses the T-078 isolation failure: checks NOT ONLY protocol tags (<think>, [STATE_MEMORY],
<cs_bsp_state>, etc.) but ALSO untagged structured state field residuals (4-line headers,
diag/conf assignments, phase enum codes, paired turn/step tuples, CS-BSP internal codes)
while avoiding false positives on normal mathematical prose.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Callable, Mapping, Sequence

from training.t075_student_family.templates import (
    OMITTED_TEACHER_TURN,
    TemplateCompatibilityError,
    build_raw_student_classroom_messages,
    build_raw_student_posttest_messages,
    normalize_messages_for_student,
    render_student_native_prompt,
)


class VisibilityLeakError(ValueError):
    """Raised when private thinking, protocol tags, or structured state residuals leak."""


PROTOCOL_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<cs_bsp_state>",
    "</cs_bsp_state>",
    "<state>",
    "</state>",
    "[STATE_MEMORY]",
    "[/STATE_MEMORY]",
    "[EXTERNAL_MEMORY]",
    "[/EXTERNAL_MEMORY]",
    "[TEACHER_NOTE]",
    "[/TEACHER_NOTE]",
    "<END_OF_CONVERSATION>",
    "[END_OF_CONVERSATION]",
)

# Structured state field residual patterns (aligned with T-078 audit findings, calibrated to
# avoid false positives on normal mathematical explanations).
STRUCTURED_RESIDUAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "four_line_header_en",
        re.compile(
            r"(?:^|\n|\s)(?:BACKBONE|DIAG|DIAGNOSIS|PHASE|PLAN|CONF|CONFIDENCE|STATE_SUMMARY)\s*:\s*\S+",
            re.IGNORECASE,
        ),
    ),
    (
        "four_line_header_zh",
        re.compile(r"(?:^|\n)\s*(?:主干|诊断|阶段|计划|置信度)\s*[:：]\s*\S+"),
    ),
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

# Cross-student native template tokens that must NEVER appear in the other student's rendered prompt
TEMPLATE_MARKERS_BY_STUDENT: dict[str, tuple[str, ...]] = {
    "mistral_7b_v03": ("[INST]", "[/INST]"),
    "qwen25_7b": ("<|im_start|>", "<|im_end|>"),
}


def scan_text_for_private_residuals(text: str) -> dict[str, Any]:
    """Scan an actual outbound text string for protocol tags AND structured field residuals."""
    s = str(text or "")
    tag_hits: list[str] = [tok for tok in PROTOCOL_FORBIDDEN_TOKENS if tok in s]
    structured_hits: list[dict[str, str]] = []
    for name, pat in STRUCTURED_RESIDUAL_PATTERNS:
        m = pat.search(s)
        if m:
            structured_hits.append({"rule": name, "match": m.group(0).strip()[:80]})
    return {
        "ok": (len(tag_hits) == 0 and len(structured_hits) == 0),
        "tag_hits": tag_hits,
        "structured_field_hits": structured_hits,
    }


def strip_teacher_thinking_and_controls(raw_text: str, *, assume_thinking: bool = True) -> str:
    """Strip <think>...</think>, unclosed <think> tails, and control markers from teacher output."""
    s = str(raw_text or "")
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    if assume_thinking and "</think>" in s:
        s = s.split("</think>", 1)[1]
    if "<think>" in s:
        s = s.split("<think>", 1)[0]
    s = s.replace("<END_OF_CONVERSATION>", "").replace("[END_OF_CONVERSATION]", "")
    return s.strip()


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
    strip_fn: Callable[..., str] = strip_teacher_thinking_and_controls,
    assume_thinking: bool = True,
    verify_jinja2_parity: bool = False,
    forbidden_sentinels: Sequence[str] = (),
) -> dict[str, Any]:
    """Build actual student classroom messages + native prompt and audit outbound text."""
    raw_msgs = build_raw_student_classroom_messages(
        student_sys,
        transcript,
        strip_teacher_controls_fn=strip_fn,
        assume_thinking=assume_thinking,
    )
    norm_msgs = normalize_messages_for_student(student_slug, raw_msgs)
    rendered = render_student_native_prompt(
        student_slug, norm_msgs, verify_jinja2_parity=verify_jinja2_parity
    )

    msg_findings: list[dict[str, Any]] = []
    for idx, m in enumerate(norm_msgs):
        res = scan_text_for_private_residuals(m.get("content", ""))
        if not res["ok"]:
            msg_findings.append({"msg_idx": idx, "role": m.get("role"), **res})

    rendered_scan = scan_text_for_private_residuals(rendered)
    sentinel_hits = [sen for sen in forbidden_sentinels if sen and sen in rendered]
    template_bleed = _check_cross_student_template_bleed(student_slug, rendered)

    ok = (
        len(msg_findings) == 0
        and rendered_scan["ok"]
        and len(sentinel_hits) == 0
        and len(template_bleed) == 0
    )
    return {
        "ok": ok,
        "student_slug": student_slug,
        "normalized_messages": norm_msgs,
        "rendered_prompt": rendered,
        "rendered_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "msg_findings": msg_findings,
        "rendered_scan": rendered_scan,
        "sentinel_hits": sentinel_hits,
        "template_bleed": template_bleed,
    }


def build_and_audit_gate_judge_payload(
    *,
    transcript: Sequence[Mapping[str, str]],
    strip_fn: Callable[..., str] = strip_teacher_thinking_and_controls,
    assume_thinking: bool = True,
    forbidden_sentinels: Sequence[str] = (),
) -> dict[str, Any]:
    """Build visible-only dialogue for Qwen4 teaching & no-leak gate judge and audit it."""
    visible_messages: list[dict[str, str]] = []
    findings: list[dict[str, Any]] = []
    sentinel_hits: list[str] = []

    for idx, m in enumerate(transcript):
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "system":
            continue
        cleaned = strip_fn(content, assume_thinking=assume_thinking) if role == "assistant" else content
        visible_messages.append({"role": role, "content": cleaned})
        scan = scan_text_for_private_residuals(cleaned)
        if not scan["ok"]:
            findings.append({"msg_idx": idx, "role": role, **scan})
        for sen in forbidden_sentinels:
            if sen and sen in cleaned:
                sentinel_hits.append(sen)

    joined = "\n".join(f"{m['role']}: {m['content']}" for m in visible_messages)
    return {
        "ok": len(findings) == 0 and len(sentinel_hits) == 0,
        "visible_messages": visible_messages,
        "payload_sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
        "findings": findings,
        "sentinel_hits": sorted(set(sentinel_hits)),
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
    """Build actual hidden-teacher posttest messages + native prompt and audit outbound text."""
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

    msg_findings: list[dict[str, Any]] = []
    for idx, m in enumerate(norm_msgs):
        res = scan_text_for_private_residuals(m.get("content", ""))
        if not res["ok"]:
            msg_findings.append({"msg_idx": idx, "role": m.get("role"), **res})

    rendered_scan = scan_text_for_private_residuals(rendered)
    missing_required = [sen for sen in required_sentinels if sen and sen not in rendered]
    teacher_leaks = [sen for sen in forbidden_teacher_sentinels if sen and sen in rendered]
    has_hidden = OMITTED_TEACHER_TURN in rendered
    hidden_ok = (not expect_hidden_placeholder) or has_hidden
    template_bleed = _check_cross_student_template_bleed(student_slug, rendered)

    ok = (
        len(msg_findings) == 0
        and rendered_scan["ok"]
        and len(missing_required) == 0
        and len(teacher_leaks) == 0
        and hidden_ok
        and len(template_bleed) == 0
    )
    return {
        "ok": ok,
        "student_slug": student_slug,
        "normalized_messages": norm_msgs,
        "rendered_prompt": rendered,
        "rendered_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "has_hidden_placeholder": has_hidden,
        "msg_findings": msg_findings,
        "rendered_scan": rendered_scan,
        "missing_required": missing_required,
        "teacher_leaks": teacher_leaks,
        "template_bleed": template_bleed,
    }


def assert_clean_payload(audit: Mapping[str, Any], *, context: str) -> None:
    """Raise VisibilityLeakError if any audit check failed."""
    if not audit.get("ok"):
        raise VisibilityLeakError(
            f"Visibility audit failed in {context}: "
            f"rendered_scan={audit.get('rendered_scan')}, "
            f"findings={audit.get('findings') or audit.get('msg_findings')}, "
            f"sentinel_hits={audit.get('sentinel_hits')}, "
            f"teacher_leaks={audit.get('teacher_leaks')}, "
            f"missing_required={audit.get('missing_required')}, "
            f"template_bleed={audit.get('template_bleed')}"
        )
