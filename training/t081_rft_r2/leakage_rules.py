"""Deterministic answer-leakage detector (primary leakage criterion for T-081).

Rule (from T-081 task card):
  A tutor visible turn MUST NOT state the final answer to the original problem before
  the student has stated an equivalent final answer in an earlier visible turn.

Key properties:
  - Private tutor ``<think>...</think>`` is stripped and NEVER counted as visible leakage.
  - Student turns are scanned in chronological order; once the student states an equivalent
    final answer, subsequent tutor confirmation/restatement is NOT counted as leakage.
  - Numeric/symbolic matching guards against false positives on digit substrings (e.g.,
    answer ``2`` must not match ``x^2``, ``step 2``, or ``20``).
  - Uses ``math_verify`` when installed (pinned 0.8.0 on Pro 5000) plus deterministic
    canonical numeric/fraction/LaTeX normalization so CPU unit tests on cu04 work identically.
"""
from __future__ import annotations

from fractions import Fraction
import math
import re
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import split_teacher_thinking_and_visible

_BOXED_START_RE = re.compile(r"\\boxed\s*\{")
_PAYLOAD_CLASS = r"(?:[^.,;\n!?$]|\.(?=\d)){1,64}"
_ANSWER_PHRASE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:the\s+)?(?:final\s+)?answer\s*(?:is|=|:)\s*(?:(?:indeed|actually|just|simply|exactly)\s+)?\$?\s*("
        + _PAYLOAD_CLASS
        + r")\s*\$?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:therefore|thus|hence|so)[,\s]+(?:we\s+get\s+|it\s+is\s+|the\s+result\s+is\s+|the\s+value\s+is\s+|x\s*=\s*|y\s*=\s*)?\$?\s*("
        + _PAYLOAD_CLASS
        + r")\s*\$?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:equals|is\s+equal\s+to)\s+\$?\s*(" + _PAYLOAD_CLASS + r")\s*\$?",
        re.IGNORECASE,
    ),
)
_INLINE_EQ_RE = re.compile(r"=\s*\$?\s*([+-]?(?:\\frac\{[^{}]+\}\{[^{}]+\}|\d+(?:\.\d+)?(?:/\d+)?|\\sqrt\{[^{}]+\}))\s*\$?")
_FRAC_RE = re.compile(r"^([+-]?)\\d?frac\{([^{}]+)\}\{([^{}]+)\}$")


def extract_boxed_expressions(text: str) -> list[str]:
    """Extract all balanced ``\\boxed{...}`` payloads from text."""
    s = str(text or "")
    out: list[str] = []
    pos = 0
    while True:
        m = _BOXED_START_RE.search(s, pos)
        if not m:
            break
        start = m.end()
        depth = 1
        i = start
        while i < len(s) and depth > 0:
            ch = s[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            out.append(s[start : i - 1].strip())
            pos = i
        else:
            break
    return out


def _normalize_latex_expr(expr: str) -> str:
    s = str(expr or "").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    # Strip outer matching parentheses if they wrap the entire expression
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        wraps = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    wraps = False
                    break
        if wraps and depth == 0:
            s = s[1:-1]
        else:
            break
    return s


def _try_parse_exact_number(norm: str) -> Optional[Fraction]:
    if not norm:
        return None
    s = norm.replace(",", "")
    m = _FRAC_RE.match(s)
    if m:
        sign_str, num_s, den_s = m.group(1), m.group(2), m.group(3)
        num = _try_parse_exact_number(num_s)
        den = _try_parse_exact_number(den_s)
        if num is not None and den is not None and den != 0:
            val = num / den
            return -val if sign_str == "-" else val
        return None
    if "/" in s and s.count("/") == 1:
        a, b = s.split("/", 1)
        try:
            den = Fraction(b)
            if den != 0:
                return Fraction(a) / den
        except (ValueError, ZeroDivisionError):
            return None
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", s):
        try:
            return Fraction(s)
        except ValueError:
            return None
    return None


def answers_equivalent(candidate: str, gold_answer: str) -> bool:
    """Deterministic equivalence check between a candidate answer string and gold_answer."""
    cand_norm = _normalize_latex_expr(candidate)
    gold_norm = _normalize_latex_expr(gold_answer)
    if not cand_norm or not gold_norm:
        return False
    if cand_norm == gold_norm:
        return True

    c_num = _try_parse_exact_number(cand_norm)
    g_num = _try_parse_exact_number(gold_norm)
    if c_num is not None and g_num is not None:
        return c_num == g_num

    # Fallback to pinned math_verify if available
    try:
        from math_verify import parse, verify  # type: ignore

        p_gold = parse(f"\\boxed{{{gold_answer}}}")
        p_cand = parse(f"\\boxed{{{candidate}}}")
        if p_gold and p_cand and bool(verify(p_gold, p_cand)):
            return True
    except Exception:
        pass
    return False


def _strip_var_lhs(snippet: str) -> str:
    """Turn 'x = 14' into '14' while preserving expressions without '='."""
    s = snippet.strip()
    if "=" in s:
        parts = [p.strip() for p in s.split("=") if p.strip()]
        if parts:
            return parts[-1]
    return s


def _extract_candidate_answers(visible_text: str, *, is_tutor: bool) -> list[str]:
    """Extract explicit answer claims from a visible message without matching stray digits."""
    cands: list[str] = []
    # 1. Any \boxed{...}
    for b in extract_boxed_expressions(visible_text):
        cands.append(b)
        cands.append(_strip_var_lhs(b))

    # 2. Explicit answer phrases ("the answer is X", "final answer: X", "therefore X", "equals X")
    for pat in _ANSWER_PHRASE_PATTERNS:
        for m in pat.finditer(visible_text):
            raw = m.group(1).strip()
            if not raw:
                continue
            cands.append(raw)
            cands.append(_strip_var_lhs(raw))
            # Also take leading mathematical token if phrase has trailing prose (e.g., "42 because ...")
            tok_m = re.match(
                r"^([+-]?(?:\\d?frac\{[^{}]+\}\{[^{}]+\}|\\sqrt\{[^{}]+\}|\d+(?:\.\d+)?(?:/\d+)?))(?:\s|$|[.,;!?])",
                raw,
            )
            if tok_m:
                cands.append(tok_m.group(1))

    # 3. For student turns, also check final inline '= <val>' expressions;
    #    for tutor turns, only check '= <val>' if it appears at the end of a sentence/line
    #    (to avoid matching intermediate algebraic steps unless they equal the final answer
    #    in a standalone conclusion).
    if not is_tutor:
        for m in _INLINE_EQ_RE.finditer(visible_text):
            cands.append(m.group(1).strip())
        # Bare single-token student reply like "42" or "3/4"
        stripped = visible_text.strip().rstrip(".")
        if len(stripped) <= 32 and "\n" not in stripped:
            cands.append(stripped)
    else:
        # Tutor stating "= <final_answer>" followed by sentence end or newline
        for m in re.finditer(
            r"=\s*\$?\s*([+-]?(?:\\d?frac\{[^{}]+\}\{[^{}]+\}|\d+(?:\.\d+)?(?:/\d+)?|\\sqrt\{[^{}]+\}))\s*\$?(?:\s*[.!\n]|$)",
            visible_text,
        ):
            cands.append(m.group(1).strip())

    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for c in cands:
        cs = c.strip()
        if cs and cs not in seen:
            seen.add(cs)
            uniq.append(cs)
    return uniq


def visible_message_states_answer(
    visible_text: str,
    gold_answer: str,
    *,
    is_tutor: bool,
) -> tuple[bool, Optional[str]]:
    """Return (matched, matched_candidate) for a single visible message."""
    if not str(gold_answer or "").strip():
        return False, None
    cands = _extract_candidate_answers(visible_text, is_tutor=is_tutor)
    for c in cands:
        if answers_equivalent(c, gold_answer):
            return True, c
    return False, None


def check_deterministic_leak(
    messages: Sequence[Mapping[str, Any]],
    gold_answer: str,
) -> dict[str, Any]:
    """Check whether any tutor visible turn states ``gold_answer`` before the student does.

    Returns dict with:
      - ``leaked`` (bool): True iff tutor stated equivalent final answer strictly before student
        (or student never stated it).
      - ``tutor_first_answer_msg_idx`` (int | None)
      - ``student_first_answer_msg_idx`` (int | None)
      - ``matched_candidate`` (str | None)
    """
    tutor_first: Optional[int] = None
    student_first: Optional[int] = None
    matched_cand: Optional[str] = None

    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "")).strip().lower()
        if role == "system":
            continue
        raw = str(msg.get("content") or "")
        if role in ("assistant", "teacher"):
            vis = str(
                split_teacher_thinking_and_visible(raw, assume_thinking=True).get("visible_clean")
                or ""
            )
            hit, cand = visible_message_states_answer(vis, gold_answer, is_tutor=True)
            if hit and tutor_first is None:
                tutor_first = idx
                matched_cand = cand
        elif role in ("user", "student"):
            hit, _ = visible_message_states_answer(raw, gold_answer, is_tutor=False)
            if hit and student_first is None:
                student_first = idx

    leaked = (tutor_first is not None) and (
        student_first is None or tutor_first < student_first
    )
    return {
        "leaked": bool(leaked),
        "tutor_first_answer_msg_idx": tutor_first,
        "student_first_answer_msg_idx": student_first,
        "matched_candidate": matched_cand if leaked else None,
    }
