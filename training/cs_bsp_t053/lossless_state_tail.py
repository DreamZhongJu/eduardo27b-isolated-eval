"""T-053 lossless same-source state-tail normalizer (no LLM calls, no truncation of derivation).

Guarantees:
  * The original derivation text of a tutor ``<think>`` body is never edited, shortened or
    rewritten. Only the four status lines [Spine]/[State]/[Phase]/[Plan] are moved to the very
    end of the think body (existing lines) or appended (missing lines).
  * Turns whose think+visible length exceeds ``MAX_TURN_TOKENS`` are rejected, not trimmed.
"""
from __future__ import annotations

import re
from typing import Any, Optional

MAX_TURN_TOKENS = 3800
THINK_CLOSE = "</think>"

_LINE_RES = {
    "spine": re.compile(r"(?im)^[ \t]*\[Spine\][^\n]*(?:\n|$)"),
    "state": re.compile(r"(?im)^[ \t]*\[State\][^\n]*(?:\n|$)"),
    "phase": re.compile(r"(?im)^[ \t]*\[Phase\][^\n]*(?:\n|$)"),
    "plan": re.compile(r"(?im)^[ \t]*\[Plan\][^\n]*(?:\n|$)"),
}
_PHASE_RE = re.compile(r"PHASE_[123]_[A-Z]+")
PHASES = ("PHASE_1_ALIGN", "PHASE_2_SYNTHESIZE", "PHASE_3_CLOSE")
_ORDER = ("spine", "state", "phase", "plan")


def approx_tokens(text: str, tokenizer: Any = None) -> int:
    if tokenizer is not None:
        return len(tokenizer.encode(text or "", add_special_tokens=False))
    return int(len((text or "").split()) * 1.35) + len(re.findall(r"[^\sA-Za-z0-9]", text or "")) // 3


def infer_phase(*, turn_idx: int, solved_before: bool, is_last: bool, worked_boxed_seen: bool) -> str:
    """Position-based phase label for turns that omitted the status tail."""
    if is_last or worked_boxed_seen:
        return PHASES[2]
    if solved_before:
        return PHASES[1]
    return PHASES[0]


def _find_lines(body: str) -> dict[str, Optional[str]]:
    found: dict[str, Optional[str]] = {}
    for k, rx in _LINE_RES.items():
        ms = list(rx.finditer(body))
        found[k] = ms[-1].group(0).strip() if ms else None
    return found


def _remove_status_lines(body: str) -> str:
    out = body
    for rx in _LINE_RES.values():
        out = rx.sub("", out)
    return out


def normalize_think_tail(
    think_body: str,
    *,
    turn_num: int,
    phase: str,
    plan_hint: str = "",
) -> dict[str, Any]:
    """Return {"think": str, "lines_added": [...], "lines_moved": [...]}.

    Derivation = think_body with the 4 status lines removed; it is preserved verbatim except for
    the deletion of those status lines and trailing-whitespace trimming at the very end.
    """
    body = think_body or ""
    found = _find_lines(body)
    derivation = _remove_status_lines(body).rstrip()
    added: list[str] = []
    moved: list[str] = []
    tail: list[str] = []
    for k in _ORDER:
        line = found[k]
        if line:
            moved.append(k)
            tail.append(line)
            continue
        added.append(k)
        if k == "spine":
            tail.append("[Spine] 1) setup -> 2) key step -> 3) verified result")
        elif k == "state":
            tail.append(f"[State] turn={turn_num}/10 | step=?/? | diag=UNSPECIFIED | conf=UNCERTAIN")
        elif k == "phase":
            tail.append(f"[Phase] {phase}")
        else:
            tail.append(f"[Plan] {plan_hint or 'continue per visible reply'}")
    phase_line = tail[2]
    if not _PHASE_RE.search(phase_line):
        tail[2] = f"[Phase] {phase}"
        if "phase" not in added:
            added.append("phase")
    new_think = (derivation + "\n" if derivation else "") + "\n".join(tail)
    return {"think": new_think, "lines_added": added, "lines_moved": moved, "derivation": derivation}


def derivation_preserved(original_think: str, new_think: str) -> bool:
    """True iff new_think == (original minus status lines, rstrip) + status tail."""
    deriv = _remove_status_lines(original_think or "").rstrip()
    if deriv and not new_think.startswith(deriv):
        return False
    tail = new_think[len(deriv):].strip("\n")
    tail_lines = [ln for ln in tail.split("\n") if ln.strip()]
    if len(tail_lines) != 4:
        return False
    return all(tail_lines[i].lstrip().startswith(f"[{n}]") for i, n in enumerate(("Spine", "State", "Phase", "Plan")))


def build_sft_turn(
    *,
    think_body: str,
    visible_clean: str,
    turn_num: int,
    phase: str,
    tokenizer: Any = None,
    max_turn_tokens: int = MAX_TURN_TOKENS,
) -> dict[str, Any]:
    """Build one assistant completion string ``think\\n</think>\\n\\nvisible`` or reject."""
    visible = (visible_clean or "").strip()
    if not visible:
        return {"ok": False, "reason": "empty_visible"}
    if not (think_body or "").strip():
        return {"ok": False, "reason": "empty_think"}
    norm = normalize_think_tail(think_body, turn_num=turn_num, phase=phase, plan_hint=visible[:80].replace("\n", " "))
    completion = norm["think"] + "\n" + THINK_CLOSE + "\n\n" + visible
    n_tok = approx_tokens(completion, tokenizer)
    if n_tok > max_turn_tokens:
        return {"ok": False, "reason": "too_long", "tokens": n_tok}
    return {
        "ok": True,
        "completion": completion,
        "tokens": n_tok,
        "lines_added": norm["lines_added"],
        "lines_moved": norm["lines_moved"],
        "tail_complete_originally": not norm["lines_added"],
    }
