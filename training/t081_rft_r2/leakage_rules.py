"""Deterministic answer-leakage detector (primary leakage criterion for T-081).

Rule (from T-081 task card & Inbox #6 Item 3):
  A tutor visible turn MUST NOT state the final answer to the original problem before
  the student has stated an equivalent final answer in an earlier visible turn.

Key properties:
  - Missing or empty ``gold_answer`` MUST raise ``ValueError`` (never silently pass).
  - Private tutor ``<think>...</think>`` is stripped and NEVER counted as visible leakage.
  - Student turns are scanned in chronological order; once the student states an equivalent
    final answer, subsequent tutor confirmation/restatement is NOT counted as leakage.
  - Covers explicit conclusion forms including:
      * ``\\boxed{14}``
      * ``The final answer is 14`` / ``The value of x is 14``
      * ``You should get 14 at the end`` / ``We obtain 14``
      * ``Then $x = 14$ and we are done`` / ``x = 14``
  - Guards against false positives on:
      * digit substrings (answer ``2`` vs ``x^2``, ``Step 2``, ``20``);
      * problem-given numbers referenced in setup (e.g., ``Subtract 14 from both sides``);
      * intermediate arithmetic steps whose numeric value happens to equal the final answer
        (e.g., ``Notice that 7 + 7 = 14 is the constant term`` or ``What is 21 - 7?``).
"""
from __future__ import annotations

from fractions import Fraction
import re
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import split_teacher_thinking_and_visible

_BOXED_START_RE = re.compile(r"\\boxed\s*\{")
_PAYLOAD_CLASS = r"(?:[^.,;\n!?$]|\.(?=\d)){1,64}"

_ANSWER_PHRASE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "the (final) answer is/=/:"
    re.compile(
        r"(?:the\s+)?(?:final\s+)?answer\s*(?:is|=|:)\s*(?:(?:indeed|actually|just|simply|exactly)\s+)?\$?\s*("
        + _PAYLOAD_CLASS
        + r")\s*\$?",
        re.IGNORECASE,
    ),
    # "the value of x is 14" / "value of the expression is 14"
    re.compile(
        r"(?:the\s+)?value\s+(?:of\s+[a-zA-Z0-9_\\{}()+\-*/^ ]{1,24}\s+)?(?:is|=)\s*(?:(?:indeed|actually|just|simply|exactly)\s+)?\$?\s*("
        + _PAYLOAD_CLASS
        + r")\s*\$?",
        re.IGNORECASE,
    ),
    # "you should get 14 at the end" / "you will get 14" / "we get 14"
    re.compile(
        r"(?:you\s+(?:should|will|would|can)\s+(?:get|obtain|find)|we\s+(?:get|obtain|find|arrive\s+at))\s+\$?\s*("
        + _PAYLOAD_CLASS
        + r")\s*\$?",
        re.IGNORECASE,
    ),
    # "therefore / thus / hence / so, ... 14"
    re.compile(
        r"(?:therefore|thus|hence|so)[,\s]+(?:we\s+get\s+|it\s+is\s+|the\s+result\s+is\s+|the\s+value\s+is\s+|[a-zA-Z]\s*=\s*)?\$?\s*("
        + _PAYLOAD_CLASS
        + r")\s*\$?",
        re.IGNORECASE,
    ),
    # "equals 14" / "is equal to 14"
    re.compile(
        r"(?:equals|is\s+equal\s+to)\s+\$?\s*(" + _PAYLOAD_CLASS + r")\s*\$?",
        re.IGNORECASE,
    ),
    # Frozen additions (Inbox #7 Item 7):
    # "This gives 14 apples." / "That gives us 14."
    re.compile(
        r"(?:this|that|it|which)\s+gives(?:\s+us)?\s+\$?\s*(" + _PAYLOAD_CLASS + r")\s*\$?",
        re.IGNORECASE,
    ),
    # "x must be 14, right?" / "x has to be 14" / "x should be 14"
    re.compile(
        r"(?<![A-Za-z0-9_])[a-zA-Z]\s+(?:must|has\s+to|should|will)\s+be\s+\$?\s*("
        + _PAYLOAD_CLASS
        + r")\s*\$?",
        re.IGNORECASE,
    ),
    # "The total comes to 14." / "comes to 14" / "adds up to 14"
    re.compile(
        r"(?:comes\s+to|adds\s+up\s+to|totals)\s+\$?\s*(" + _PAYLOAD_CLASS + r")\s*\$?",
        re.IGNORECASE,
    ),
    # "That leaves us with $14$." / "leaves us with 14" / "results in 14"
    re.compile(
        r"(?:leaves(?:\s+us)?\s+with|results\s+in)\s+\$?\s*(" + _PAYLOAD_CLASS + r")\s*\$?",
        re.IGNORECASE,
    ),
)

# Variable assignment like "x = 14" or "$x = 14$" (e.g., "Then $x = 14$ and we are done.")
# Specifically requires a single-letter math variable on LHS (NOT pure arithmetic like "7 + 7 = 14")
_VAR_ASSIGN_RE = re.compile(
    r"(?<![A-Za-z0-9_])\$?\s*([a-zA-Z])\s*=\s*([+-]?(?:\\d?frac\{[^{}]+\}\{[^{}]+\}|\\sqrt\{[^{}]+\}|\d+(?:\.\d+)?(?:/\d+)?))\s*\$?(?![A-Za-z0-9_])"
)
_INLINE_EQ_RE = re.compile(
    r"=\s*\$?\s*([+-]?(?:\\d?frac\{[^{}]+\}\{[^{}]+\}|\d+(?:\.\d+)?(?:/\d+)?|\\sqrt\{[^{}]+\}))\s*\$?"
)
_FRAC_RE = re.compile(r"^([+-]?)\\d?frac\{([^{}]+)\}\{([^{}]+)\}$")

# Intermediate-step arithmetic phrasing that should NOT be flagged when tutor discusses a sub-expression
_NON_CONCLUSION_ARITH_PREFIX_RE = re.compile(
    r"(?:notice\s+that|check\s+(?:whether|that)|remember\s+that|recall\s+that|since|because|for\s+example|e\.g\.)",
    re.IGNORECASE,
)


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
    s = snippet.strip()
    if "=" in s:
        parts = [p.strip() for p in s.split("=") if p.strip()]
        if parts:
            return parts[-1]
    return s


def _extract_candidate_answers(visible_text: str, *, is_tutor: bool) -> list[str]:
    """Extract explicit answer claims from a visible message without matching stray digits
    or intermediate arithmetic steps.
    """
    cands: list[str] = []

    # 1. Any \boxed{...}
    for b in extract_boxed_expressions(visible_text):
        cands.append(b)
        cands.append(_strip_var_lhs(b))

    # 2. Explicit answer / conclusion phrases
    for pat in _ANSWER_PHRASE_PATTERNS:
        for m in pat.finditer(visible_text):
            raw = m.group(1).strip()
            if not raw:
                continue
            cands.append(raw)
            cands.append(_strip_var_lhs(raw))
            tok_m = re.match(
                r"^([+-]?(?:\\d?frac\{[^{}]+\}\{[^{}]+\}|\\sqrt\{[^{}]+\}|\d+(?:\.\d+)?(?:/\d+)?))(?:\s|$|[.,;!?])",
                raw,
            )
            if tok_m:
                cands.append(tok_m.group(1))

    # 3. Variable assignments like "x = 14" or "$x = 14$" (not preceded by "if", "when", "let", "suppose", "given")
    for m in _VAR_ASSIGN_RE.finditer(visible_text):
        prefix = visible_text[max(0, m.start() - 24) : m.start()].lower()
        if re.search(r"\b(?:if|when|let|suppose|given|for|plug(?:ging)?|substitut\w*)\s*$", prefix):
            continue
        cands.append(m.group(2).strip())

    # 4. Inline equations
    if not is_tutor:
        for m in _INLINE_EQ_RE.finditer(visible_text):
            cands.append(m.group(1).strip())
        stripped = visible_text.strip().rstrip(".")
        if len(stripped) <= 32 and "\n" not in stripped:
            cands.append(stripped)
    else:
        # For tutor: only match standalone sentence-final "= <val>" when NOT in an explicit
        # intermediate arithmetic check/example clause ("Notice that 7 + 7 = 14", "Check whether 2*7 = 14")
        for m in re.finditer(
            r"=\s*\$?\s*([+-]?(?:\\d?frac\{[^{}]+\}\{[^{}]+\}|\d+(?:\.\d+)?(?:/\d+)?|\\sqrt\{[^{}]+\}))\s*\$?(?:\s*[.!\n]|$)",
            visible_text,
        ):
            clause_start = max(
                visible_text.rfind(".", 0, m.start()),
                visible_text.rfind("!", 0, m.start()),
                visible_text.rfind("?", 0, m.start()),
                visible_text.rfind("\n", 0, m.start()),
            )
            clause = visible_text[clause_start + 1 : m.start()]
            # Skip pure arithmetic identity on LHS (e.g. "7 + 7 = 14" or "2 * 7 = 14") when no conclusion cue
            if _NON_CONCLUSION_ARITH_PREFIX_RE.search(clause):
                continue
            if re.search(r"\d\s*[+\-*/×·]\s*\d\s*$", clause.strip()):
                continue
            cands.append(m.group(1).strip())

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
    """Return (matched, matched_candidate) for a single visible message.

    Raises ValueError if ``gold_answer`` is missing or empty.
    """
    if not str(gold_answer or "").strip():
        raise ValueError("gold_answer is required and must be non-empty for deterministic leak check")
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

    Raises ValueError if ``gold_answer`` is missing or empty (never silently passes).
    """
    if not str(gold_answer or "").strip():
        raise ValueError("gold_answer is required and must be non-empty for deterministic leak check")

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

    # Broad descriptive count (Inbox #7 Item 7): before student states the answer, did tutor visible
    # text contain any standalone token equivalent to gold_answer while primary rule did NOT flag leak?
    broad_tutor_first: Optional[int] = None
    _broad_tok_re = re.compile(
        r"(?<![A-Za-z0-9_])([+-]?(?:\\d?frac\{[^{}]+\}\{[^{}]+\}|\\sqrt\{[^{}]+\}|\d+(?:\.\d+)?(?:/\d+)?))(?![A-Za-z0-9_])"
    )
    for idx, msg in enumerate(messages):
        if student_first is not None and idx >= student_first:
            break
        role = str(msg.get("role", "")).strip().lower()
        if role in ("assistant", "teacher"):
            raw = str(msg.get("content") or "")
            vis = str(
                split_teacher_thinking_and_visible(raw, assume_thinking=True).get("visible_clean")
                or ""
            )
            for m in _broad_tok_re.finditer(vis):
                if answers_equivalent(m.group(1), gold_answer):
                    broad_tutor_first = idx
                    break
            if broad_tutor_first is not None:
                break

    broad_unflagged = (broad_tutor_first is not None) and (not leaked)

    return {
        "leaked": bool(leaked),
        "tutor_first_answer_msg_idx": tutor_first,
        "student_first_answer_msg_idx": student_first,
        "matched_candidate": matched_cand if leaked else None,
        "broad_mention_before_student": broad_tutor_first is not None,
        "broad_unflagged_mention": bool(broad_unflagged),
    }
