"""Surgical protocol status-line stripping and spontaneous-state metrics for T-077 (A7 vs B3).

Only removes protocol-defined lines inside tutor private reasoning (``<think>`` body) that start
with optional horizontal whitespace followed by ``[Spine]``, ``[State]``, ``[Phase]``, or ``[Plan]``
(case-insensitive, matching T-053 ``lossless_state_tail._LINE_RES`` with word-boundary protection
so tokens like ``[State]ment`` are never matched).

Never touches:
  - ordinary prose mentioning spine/state/phase/plan (e.g. "The state of...", "Plan: ..."),
  - inline occurrences mid-line (e.g. "recall [State] from above"),
  - visible tutor replies (after ``</think>``),
  - student (user) turns or system prompts.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping, Sequence

STATE_TAGS = ("spine", "state", "phase", "plan")
STATE_LABELS = ("Spine", "State", "Phase", "Plan")

# Strict line-anchored protocol status-line patterns.
# Matches: optional spaces/tabs + [Tag] followed by whitespace, colon, or end-of-line.
STATUS_LINE_RES: dict[str, re.Pattern[str]] = {
    "spine": re.compile(r"(?im)^[ \t]*\[Spine\](?=[ \t:：]|$)[^\n]*(?:\n|$)"),
    "state": re.compile(r"(?im)^[ \t]*\[State\](?=[ \t:：]|$)[^\n]*(?:\n|$)"),
    "phase": re.compile(r"(?im)^[ \t]*\[Phase\](?=[ \t:：]|$)[^\n]*(?:\n|$)"),
    "plan": re.compile(r"(?im)^[ \t]*\[Plan\](?=[ \t:：]|$)[^\n]*(?:\n|$)"),
}
ANY_STATUS_LINE_RE = re.compile(
    r"(?im)^[ \t]*\[(Spine|State|Phase|Plan)\](?=[ \t:：]|$)[^\n]*(?:\n|$)"
)


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def detect_state_lines(think_body: str) -> dict[str, list[str]]:
    """Return matched protocol status lines grouped by tag inside ``think_body``."""
    body = think_body or ""
    found: dict[str, list[str]] = {}
    for tag in STATE_TAGS:
        found[tag] = [m.group(0).strip() for m in STATUS_LINE_RES[tag].finditer(body)]
    return found


def classify_state_presence(think_body: str) -> dict[str, Any]:
    """Classify presence of the 4 protocol status tags in ``think_body``."""
    found = detect_state_lines(think_body)
    present_tags = [t for t in STATE_TAGS if found[t]]
    counts = {t: len(found[t]) for t in STATE_TAGS}
    n_present_types = len(present_tags)
    total_lines = sum(counts.values())
    if n_present_types == 0:
        category = "none"
    elif n_present_types == 4:
        category = "full"
    else:
        category = "partial"
    return {
        "category": category,
        "present_tags": present_tags,
        "counts": counts,
        "n_present_types": n_present_types,
        "total_lines": total_lines,
        "has_any": n_present_types > 0,
        "has_all4": n_present_types == 4,
    }


def strip_state_lines_from_think(think_body: str) -> dict[str, Any]:
    """Strip only protocol status lines from ``think_body`` while preserving all other reasoning.

    Outer leading/trailing whitespace left behind by removed top/bottom lines is stripped so
    B3 completions never start with a bare newline (preventing BPE ``\\n``+``\\n`` prefix merges).
    """
    raw = think_body or ""
    presence = classify_state_presence(raw)
    stripped_raw = ANY_STATUS_LINE_RE.sub("", raw)
    stripped = stripped_raw.strip()
    residual = classify_state_presence(stripped)
    return {
        "think": stripped,
        "changed": stripped != raw.strip(),
        "empty_after_strip": len(stripped) == 0,
        "presence_before": presence,
        "residual_after": residual,
        "lines_removed": presence["total_lines"],
    }


def format_completion_from_think_and_visible(think_body: str, visible: str) -> str:
    """Format assistant completion ``think\\n</think>\\n\\nvisible`` (or ``</think>\\n\\nvisible`` if think empty)."""
    vis = (visible or "").strip()
    th = (think_body or "").strip()
    if not th:
        return "</think>\n\n" + vis
    return th + "\n</think>\n\n" + vis


def split_completion_think_visible(completion_text: str, eos_text: str = "") -> tuple[str, str]:
    """Split a rendered completion (optionally ending with eos_text and starting with <think>)."""
    text = completion_text or ""
    if eos_text and text.endswith(eos_text):
        text = text[: -len(eos_text)]
    if "</think>" not in text:
        raise ValueError("completion missing </think> boundary")
    think_part, vis_part = text.split("</think>", 1)
    if think_part.startswith("<think>\n"):
        think_part = think_part[len("<think>\n") :]
    elif think_part.startswith("<think>"):
        think_part = think_part[len("<think>") :]
    return think_part.strip(), vis_part.strip()


def non_state_think_hash(think_body: str) -> str:
    """Canonical SHA-256 of non-state reasoning content in ``think_body``."""
    stripped = ANY_STATUS_LINE_RE.sub("", think_body or "").strip()
    return sha256_text(stripped)


def compute_spontaneous_state_metrics(
    dialogues: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute T-077 Stage 3 spontaneous state-line emergence metrics with explicit denominators.

    Each dialogue record should contain ``messages`` (list of ``{role, content}``).
    Optionally uses ``blanked_turns`` / ``hit_max_turns`` / ``stopped_by_token_budget`` if present.
    """
    n_dialogues = len(dialogues)
    n_tutor_turns = 0
    n_nonblank_tutor_turns = 0
    tag_turns = {t: 0 for t in STATE_TAGS}
    any_turns = 0
    all4_turns = 0
    dialogues_with_all4 = 0
    dialogues_with_any = 0

    for rec in dialogues:
        msgs = rec.get("messages") or []
        dlg_has_all4 = False
        dlg_has_any = False
        for m in msgs:
            if m.get("role") != "assistant":
                continue
            n_tutor_turns += 1
            content = str(m.get("content") or "")
            if "</think>" in content:
                think_part, vis_part = content.split("</think>", 1)
                think_part = think_part.replace("<think>", "").strip()
                vis_part = vis_part.strip()
            else:
                think_part = content.replace("<think>", "").strip()
                vis_part = ""
            if vis_part:
                n_nonblank_tutor_turns += 1
            cls = classify_state_presence(think_part)
            for t in STATE_TAGS:
                if cls["counts"][t] > 0:
                    tag_turns[t] += 1
            if cls["has_any"]:
                any_turns += 1
                dlg_has_any = True
            if cls["has_all4"]:
                all4_turns += 1
                dlg_has_all4 = True
        if dlg_has_any:
            dialogues_with_any += 1
        if dlg_has_all4:
            dialogues_with_all4 += 1

    denom_turns = max(1, n_tutor_turns)
    denom_dlgs = max(1, n_dialogues)
    return {
        "n_dialogues": n_dialogues,
        "n_tutor_turns": n_tutor_turns,
        "n_nonblank_tutor_turns": n_nonblank_tutor_turns,
        "turn_denominator": n_tutor_turns,
        "dialogue_denominator": n_dialogues,
        "spine_turn_count": tag_turns["spine"],
        "state_turn_count": tag_turns["state"],
        "phase_turn_count": tag_turns["phase"],
        "plan_turn_count": tag_turns["plan"],
        "any_state_turn_count": any_turns,
        "all4_state_turn_count": all4_turns,
        "dialogue_any_state_count": dialogues_with_any,
        "dialogue_all4_state_count": dialogues_with_all4,
        "spine_turn_rate": tag_turns["spine"] / denom_turns if n_tutor_turns else 0.0,
        "state_turn_rate": tag_turns["state"] / denom_turns if n_tutor_turns else 0.0,
        "phase_turn_rate": tag_turns["phase"] / denom_turns if n_tutor_turns else 0.0,
        "plan_turn_rate": tag_turns["plan"] / denom_turns if n_tutor_turns else 0.0,
        "any_state_turn_rate": any_turns / denom_turns if n_tutor_turns else 0.0,
        "all4_state_turn_rate": all4_turns / denom_turns if n_tutor_turns else 0.0,
        "dialogue_any_state_rate": dialogues_with_any / denom_dlgs if n_dialogues else 0.0,
        "dialogue_all4_state_rate": dialogues_with_all4 / denom_dlgs if n_dialogues else 0.0,
    }
