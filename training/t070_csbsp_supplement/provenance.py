"""Provenance analysis ("tutor-prior overlap"), source masking, random masking control,
and word 5-gram sensitivity for T-070 (v2, Review #8).

Key rules locked in Stage 0:
  1. Visible text ONLY: teacher private ``<think>...</think>`` (including unclosed ``<think>``),
     ``<cs_bsp_memory>...</cs_bsp_memory>``, and ``<end_of_conversation>`` never participate.
  2. Strict chronological first-appearance ownership:
     - First scan ``problem_text`` (all numbers & equations -> ``owner="problem"``, excluded).
     - Then scan every turn in order (``user`` = student, ``assistant`` = teacher visible).
     - If student writes ``1/2`` first, teacher repeats ``0.5``, student later writes ``0.5``:
       canonical value ``Fraction(1, 2)`` is owned by ``"student"`` -> preserved!
  3. Unit categories separated:
     - ``problem_given``: appeared in problem statement (excluded from masking).
     - ``ordinal``: list indices / step numbers like ``(1)``, ``2.``, ``Step 3``, ``1st`` (excluded).
     - ``constant``: universal small standalone integers ``{0, 1, 2, -1}`` (excluded by default).
     - ``eligible``: all other concrete numbers (fractions, decimals, percents, signed ints) and
       mathematical equations.
     - Units (``cm``, ``kg``, ``hours``, etc.) stay outside numeric spans and are never masked.
  4. Normalization:
     - Numbers -> exact ``Fraction`` (so ``1/2 == \\frac{1}{2} == 0.5 == 50%``; ``50% != 50``).
     - Unary vs binary minus distinguished so ``10 - 5`` yields ``10`` and ``5``, not ``-5``.
     - Equations -> LHS/RHS sorted after canonicalizing sides and numbers, so
       ``2x + 3 = 11`` == ``11 = 2x + 3`` and ``x = 1/2`` == ``0.5 = x``.
  5. Overlapping spans:
     - A ``tutor_first`` equation containing ANY ``student_first`` sub-unit is NOT masked as a
       whole; only its ``tutor_first`` sub-units are masked, so student-originated content is
       never erased by an enclosing equation.
  6. Two scopes reported separately: ``full_notes`` (all student turns) and ``final_draft``
     (last non-empty student turn), each with denominator, hits, masked token ratio, plus
     word 5-gram sensitivity.
  7. Random masking control: masks the exact same count of eligible equations and eligible
     numbers using a deterministic per-dialogue RNG, verifying problem & non-target integrity.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import random
import re
from typing import Any, Mapping, Optional, Sequence

MASK_NUM_TOKEN = "[MASK_NUM]"
MASK_EQ_TOKEN = "[MASK_EQ]"

UNIVERSAL_CONSTANTS: frozenset[Fraction] = frozenset(
    {Fraction(0), Fraction(1), Fraction(2), Fraction(-1)}
)

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_MEMORY_BLOCK_RE = re.compile(r"<cs_bsp_memory>.*?</cs_bsp_memory>", re.DOTALL | re.IGNORECASE)
_EOC_RE = re.compile(r"<end_of_conversation>", re.IGNORECASE)
_WORD_TOK_RE = re.compile(r"[A-Za-z0-9]+(?:\.[0-9]+)?")
_DISPLAY_TOK_RE = re.compile(r"\[MASK_(?:NUM|EQ)\]|\\?[A-Za-z]+|[0-9]+(?:\.[0-9]+)?|[^\s]")

# Ordinal / list-index patterns
_LINE_ORDINAL_RE = re.compile(r"(?m)^[ \t]*(?:[-*•][ \t]*)?(?:\(\s*(\d{1,2})\s*\)|(\d{1,2})\s*[.)])(?=\s|$)")
_INLINE_PAREN_ORDINAL_RE = re.compile(r"(?<!\w)\(\s*(\d{1,2})\s*\)(?=\s+[A-Za-z])")
_KEYWORD_ORDINAL_RE = re.compile(
    r"(?i)\b(?:step|part|case|item|method|equation|eq\.?|turn|stage|phase|point|line|rule|problem|example|section)\s*#?\s*(\d{1,2})\b"
)
_SUFFIX_ORDINAL_RE = re.compile(r"(?i)\b(\d{1,3})(?:st|nd|rd|th)\b")

# Numeric token patterns (order matters: LaTeX frac -> slash frac -> percent/decimal/int)
_LATEX_FRAC_RE = re.compile(
    r"(?P<sign>[-−])?\s*\\(?:d|t)?frac\s*\{\s*(?P<num>[-−]?\s*\d+(?:,\d{3})*(?:\.\d+)?)\s*\}\s*\{\s*(?P<den>[-−]?\s*\d+(?:,\d{3})*(?:\.\d+)?)\s*\}"
)
_SLASH_FRAC_RE = re.compile(
    r"(?<![A-Za-z0-9_/])(?P<sign>[-−])?\s*(?P<num>\d+(?:\.\d+)?)\s*/\s*(?P<den>\d+(?:\.\d+)?)(?![A-Za-z0-9_/]|\.\d)"
)
_PLAIN_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<sign>[-−])?\s*(?P<val>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?P<pct>\s*\\?%)?(?![A-Za-z0-9_])"
)

# Equation segment extraction (handles single and chained A = B = C)
_EQ_CHUNK_RE = re.compile(
    r"(?P<expr>[^\n,;?!]*?(?<![=!<>:])=(?![=>])[^\n,;?!]+)"
)
_SIDE_TOKEN_ALLOWED = re.compile(r"[0-9A-Za-z\\]")
_METADATA_KEY_RE = re.compile(r"(?i)\b(?:turn|step|diag|conf|phase|plan|status|rc)\s*$")


@dataclass(frozen=True)
class ExtractedUnit:
    unit_type: str  # "number" | "equation"
    raw_text: str
    canonical_key: str
    start: int
    end: int
    category: str  # "eligible" | "ordinal" | "constant"


@dataclass(frozen=True)
class AnnotatedUnit:
    turn_idx: int
    role: str  # "problem" | "student" | "tutor"
    unit_type: str  # "number" | "equation"
    raw_text: str
    canonical_key: str
    start: int
    end: int
    category: str  # "eligible" | "problem_given" | "ordinal" | "constant"
    owner: str  # "problem" | "student" | "tutor" | "excluded"


def strip_teacher_private_text(text: str) -> str:
    """Return strictly visible teacher text (strips <think>, <cs_bsp_memory>, EOC)."""
    if not text:
        return ""
    s = _THINK_CLOSED_RE.sub("", text)
    s = _THINK_UNCLOSED_RE.sub("", s)
    s = _MEMORY_BLOCK_RE.sub("", s)
    s = _EOC_RE.sub("", s)
    return s.strip()


def _parse_decimal_to_fraction(s: str) -> Optional[Fraction]:
    cleaned = s.replace(",", "").replace("−", "-").strip()
    if not cleaned:
        return None
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    return Fraction(dec)


def _format_fraction_key(f: Fraction) -> str:
    if f.denominator == 1:
        return f"num:{f.numerator}"
    return f"num:{f.numerator}/{f.denominator}"


def _format_fraction_compact(f: Fraction) -> str:
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


def _is_unary_minus(text: str, minus_pos: int) -> bool:
    """Distinguish unary minus (e.g. 'x = -5', 'is -5', '(-5)') from binary subtraction ('10 - 5', 'x - 5')."""
    i = minus_pos - 1
    while i >= 0 and text[i].isspace():
        i -= 1
    if i < 0:
        return True
    ch = text[i]
    if ch in "([,{=:;+*/^<>$~|":
        return True
    if ch in "0123456789)]}%":
        return False
    if ch.isalpha():
        # Find full preceding word
        j = i
        while j >= 0 and text[j].isalpha():
            j -= 1
        word = text[j + 1 : i + 1]
        # LaTeX binary operators like \times, \cdot, \to -> unary
        if j >= 0 and text[j] == "\\":
            return True
        # Single-letter math variable (x - 5) -> binary subtraction; multi-letter English word (is -5) -> unary
        return len(word) >= 2
    return True


def _collect_ordinal_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for rx in (_LINE_ORDINAL_RE, _INLINE_PAREN_ORDINAL_RE, _KEYWORD_ORDINAL_RE, _SUFFIX_ORDINAL_RE):
        for m in rx.finditer(text):
            # Capture the digit group span
            for g_idx in range(1, rx.groups + 1):
                if m.group(g_idx) is not None:
                    spans.append((m.start(g_idx), m.end(g_idx)))
                    break
    return spans


def _span_overlaps_any(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    for s, e in spans:
        if start < e and s < end:
            return True
    return False


def extract_numbers(text: str, *, mask_constants: bool = False) -> list[ExtractedUnit]:
    """Extract normalized numbers with exact character spans, separating ordinals and constants."""
    if not text:
        return []
    ordinal_spans = _collect_ordinal_spans(text)
    claimed: list[tuple[int, int]] = []
    units: list[ExtractedUnit] = []

    def _add_unit(
        start: int,
        end: int,
        frac: Fraction,
        *,
        is_fraction_or_percent_or_decimal: bool,
    ) -> None:
        if _span_overlaps_any(start, end, claimed):
            return
        claimed.append((start, end))
        if _span_overlaps_any(start, end, ordinal_spans) and not is_fraction_or_percent_or_decimal:
            cat = "ordinal"
        elif (
            not mask_constants
            and not is_fraction_or_percent_or_decimal
            and frac in UNIVERSAL_CONSTANTS
        ):
            cat = "constant"
        else:
            cat = "eligible"
        units.append(
            ExtractedUnit(
                unit_type="number",
                raw_text=text[start:end],
                canonical_key=_format_fraction_key(frac),
                start=start,
                end=end,
                category=cat,
            )
        )

    # 1. LaTeX fractions \frac{a}{b}
    for m in _LATEX_FRAC_RE.finditer(text):
        start, end = m.start(), m.end()
        sign_str = m.group("sign")
        if sign_str is not None and not _is_unary_minus(text, m.start("sign")):
            # Exclude binary minus from span
            start = m.start("sign") + 1
            while start < end and text[start].isspace():
                start += 1
            sign_str = None
        num_f = _parse_decimal_to_fraction(m.group("num").replace(" ", ""))
        den_f = _parse_decimal_to_fraction(m.group("den").replace(" ", ""))
        if num_f is None or den_f is None or den_f == 0:
            continue
        val = num_f / den_f
        if sign_str is not None:
            val = -val
        _add_unit(start, end, val, is_fraction_or_percent_or_decimal=True)

    # 2. Slash fractions a/b (skip metadata like turn=1/10)
    for m in _SLASH_FRAC_RE.finditer(text):
        start, end = m.start(), m.end()
        prefix_ctx = text[max(0, start - 16) : start]
        if _METADATA_KEY_RE.search(prefix_ctx):
            continue
        sign_str = m.group("sign")
        if sign_str is not None and not _is_unary_minus(text, m.start("sign")):
            start = m.start("num")
            sign_str = None
        num_f = _parse_decimal_to_fraction(m.group("num"))
        den_f = _parse_decimal_to_fraction(m.group("den"))
        if num_f is None or den_f is None or den_f == 0:
            continue
        val = num_f / den_f
        if sign_str is not None:
            val = -val
        _add_unit(start, end, val, is_fraction_or_percent_or_decimal=True)

    # 3. Plain integers, decimals, percentages
    for m in _PLAIN_NUM_RE.finditer(text):
        start, end = m.start(), m.end()
        sign_str = m.group("sign")
        if sign_str is not None and not _is_unary_minus(text, m.start("sign")):
            start = m.start("val")
            sign_str = None
        val_str = m.group("val")
        pct_str = m.group("pct")
        val = _parse_decimal_to_fraction(val_str)
        if val is None:
            continue
        if sign_str is not None:
            val = -val
        is_pct = bool(pct_str)
        if is_pct:
            val = val / Fraction(100)
        is_non_int_form = is_pct or ("." in val_str)
        _add_unit(start, end, val, is_fraction_or_percent_or_decimal=is_non_int_form)

    units.sort(key=lambda u: (u.start, u.end))
    return units


def _normalize_math_side(side: str) -> str:
    """Canonicalize one side of an equation for LHS/RHS swap equivalence."""
    s = side.strip()
    # Strip surrounding math delimiters and \boxed{...}
    s = re.sub(r"\\boxed\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    s = re.sub(r"\\(?:left|right)\b", "", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("−", "-")
    # Replace LaTeX fractions with canonical rational strings
    def _repl_lfrac(m: re.Match[str]) -> str:
        nf = _parse_decimal_to_fraction(m.group("num").replace(" ", ""))
        df = _parse_decimal_to_fraction(m.group("den").replace(" ", ""))
        if nf is None or df is None or df == 0:
            return m.group(0)
        v = nf / df
        if m.group("sign"):
            v = -v
        return _format_fraction_compact(v)

    s = _LATEX_FRAC_RE.sub(_repl_lfrac, s)

    # Replace numeric literals (fractions, percents, decimals) with canonical Fraction strings
    def _repl_sfrac(m: re.Match[str]) -> str:
        nf = _parse_decimal_to_fraction(m.group("num"))
        df = _parse_decimal_to_fraction(m.group("den"))
        if nf is None or df is None or df == 0:
            return m.group(0)
        v = nf / df
        if m.group("sign") and _is_unary_minus(s, m.start("sign")):
            v = -v
            return _format_fraction_compact(v)
        prefix = m.group("sign") or ""
        return prefix + _format_fraction_compact(v)

    s = _SLASH_FRAC_RE.sub(_repl_sfrac, s)

    def _repl_pnum(m: re.Match[str]) -> str:
        vf = _parse_decimal_to_fraction(m.group("val"))
        if vf is None:
            return m.group(0)
        if m.group("pct"):
            vf = vf / Fraction(100)
        if m.group("sign") and _is_unary_minus(s, m.start("sign")):
            return _format_fraction_compact(-vf)
        prefix = m.group("sign") or ""
        return prefix + _format_fraction_compact(vf)

    s = _PLAIN_NUM_RE.sub(_repl_pnum, s)
    # Remove whitespace & lowercase
    s = re.sub(r"\s+", "", s).lower()
    # Strip trailing punctuation
    s = s.strip(".,;:")
    return s


def _trim_prose_from_side(raw: str, *, is_left: bool) -> tuple[str, int, int]:
    """Trim leading English prose on LHS or trailing English prose on RHS, returning (trimmed, rel_start, rel_end)."""
    if not raw:
        return "", 0, 0
    # Split on sentence boundaries or prose words (>2 letters not starting with backslash)
    tokens = list(re.finditer(r"\S+", raw))
    if not tokens:
        return "", 0, 0

    def _is_math_token(tok: str) -> bool:
        t = tok.strip("()[]{}$.,;:")
        if not t:
            return False
        if "\\" in t or any(c.isdigit() for c in t):
            return True
        if any(c in "+-*/^=_" for c in t):
            return True
        # Single-letter variable like x, y, a, b, n, k (exclude 'a', 'i' only when standalone prose? Keep single letter)
        if len(t) == 1 and t.isalpha():
            return True
        return False

    if is_left:
        # Walk backwards from the end of LHS while tokens look mathematical
        keep_from = len(tokens)
        for idx in range(len(tokens) - 1, -1, -1):
            tok_s = tokens[idx].group(0)
            if _is_math_token(tok_s):
                keep_from = idx
            else:
                break
        if keep_from >= len(tokens):
            return "", 0, 0
        s_off = tokens[keep_from].start()
        e_off = tokens[-1].end()
        return raw[s_off:e_off], s_off, e_off
    else:
        # Walk forwards from start of RHS while tokens look mathematical
        keep_to = -1
        for idx, m in enumerate(tokens):
            tok_s = m.group(0)
            if _is_math_token(tok_s):
                keep_to = idx
            else:
                break
        if keep_to < 0:
            return "", 0, 0
        s_off = tokens[0].start()
        e_off = tokens[keep_to].end()
        # Strip trailing period/comma from span
        while e_off > s_off and raw[e_off - 1] in ".,;:":
            e_off -= 1
        return raw[s_off:e_off], s_off, e_off


def extract_equations(text: str) -> list[ExtractedUnit]:
    """Extract mathematical equations with LHS/RHS-swap canonicalization and exact spans."""
    if not text or "=" not in text:
        return []
    units: list[ExtractedUnit] = []
    # Find all standalone '=' positions (not ==, !=, <=, >=, :=, =>)
    eq_positions = [
        m.start()
        for m in re.finditer(r"(?<![=!<>:])=(?![=>])", text)
    ]
    if not eq_positions:
        return []

    # Group consecutive '=' on the same line/clause into chains, emit adjacent pairs
    for idx, eq_pos in enumerate(eq_positions):
        prev_bound = eq_positions[idx - 1] + 1 if idx > 0 else 0
        next_bound = eq_positions[idx + 1] if idx + 1 < len(eq_positions) else len(text)

        # Restrict to same line and clause
        left_slice = text[prev_bound:eq_pos]
        nl_l = max(left_slice.rfind("\n"), left_slice.rfind(";"), left_slice.rfind(","))
        if nl_l >= 0:
            left_start_abs = prev_bound + nl_l + 1
        else:
            left_start_abs = prev_bound
        left_raw = text[left_start_abs:eq_pos]

        # Skip metadata like turn=1/10, diag=SOLVED_RAW
        if _METADATA_KEY_RE.search(left_raw):
            continue

        right_slice = text[eq_pos + 1 : next_bound]
        stop_r = len(right_slice)
        for ch in ("\n", ";", ","):
            pos = right_slice.find(ch)
            if pos >= 0 and pos < stop_r:
                stop_r = pos
        right_raw = right_slice[:stop_r]

        lhs_trim, l_rel_s, _ = _trim_prose_from_side(left_raw, is_left=True)
        rhs_trim, _, r_rel_e = _trim_prose_from_side(right_raw, is_left=False)
        if not lhs_trim or not rhs_trim:
            continue

        lhs_norm = _normalize_math_side(lhs_trim)
        rhs_norm = _normalize_math_side(rhs_trim)
        if not lhs_norm or not rhs_norm:
            continue
        if not (_SIDE_TOKEN_ALLOWED.search(lhs_norm) and _SIDE_TOKEN_ALLOWED.search(rhs_norm)):
            continue
        # Must contain at least one digit or operator to avoid prose 'a = b' noise? Keep symbolic equations too,
        # but require at least 1 digit or math symbol/length >= 1 on both sides.
        canon_pair = sorted([lhs_norm, rhs_norm])
        canon_key = f"eq:{canon_pair[0]}={canon_pair[1]}"

        span_start = left_start_abs + l_rel_s
        span_end = eq_pos + 1 + r_rel_e
        units.append(
            ExtractedUnit(
                unit_type="equation",
                raw_text=text[span_start:span_end],
                canonical_key=canon_key,
                start=span_start,
                end=span_end,
                category="eligible",
            )
        )

    units.sort(key=lambda u: (u.start, u.end))
    return units


def extract_units(text: str, *, mask_constants: bool = False) -> list[ExtractedUnit]:
    """Extract both numbers and equations from visible text."""
    return extract_numbers(text, mask_constants=mask_constants) + extract_equations(text)


def _tokenize_words(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_TOK_RE.finditer(text)]


def _count_display_tokens(text: str) -> int:
    return len(_DISPLAY_TOK_RE.findall(text))


def _word_5grams_with_positions(words: Sequence[str], n: int = 5) -> list[tuple[tuple[str, ...], int]]:
    if len(words) < n:
        return []
    return [(tuple(words[i : i + n]), i) for i in range(len(words) - n + 1)]


def analyze_dialogue_provenance(
    problem_text: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    mask_constants: bool = False,
) -> dict[str, Any]:
    """Run chronological first-appearance provenance analysis on a full dialogue.

    Returns detailed per-turn annotated units, masking plans for both ``full_notes`` and
    ``final_draft``, word 5-gram sensitivity metrics, and summary counts.
    """
    first_owner: dict[str, str] = {}

    # 1. Scan problem statement first -> problem-owned (excluded from masking)
    prob_units = extract_units(problem_text or "", mask_constants=mask_constants)
    for u in prob_units:
        if u.category == "eligible" and u.canonical_key not in first_owner:
            first_owner[u.canonical_key] = "problem"

    # Also track word 5-grams chronologically
    ngram_owner: dict[tuple[str, ...], str] = {}
    prob_words = _tokenize_words(problem_text or "")
    for ng, _ in _word_5grams_with_positions(prob_words, n=5):
        if ng not in ngram_owner:
            ngram_owner[ng] = "problem"

    turn_annotations: list[dict[str, Any]] = []
    student_turn_indices: list[int] = []

    # 2. Chronological scan across all dialogue turns
    for t_idx, msg in enumerate(messages):
        raw_role = str(msg.get("role", "")).lower()
        raw_content = str(msg.get("content", "") or "")
        if raw_role == "system":
            continue
        if raw_role == "assistant":
            role = "tutor"
            visible = strip_teacher_private_text(raw_content)
        elif raw_role == "user":
            role = "student"
            visible = raw_content
            if visible.strip():
                student_turn_indices.append(t_idx)
        else:
            continue

        extracted = extract_units(visible, mask_constants=mask_constants)
        annotated: list[AnnotatedUnit] = []
        for u in extracted:
            if u.category != "eligible":
                annotated.append(
                    AnnotatedUnit(
                        turn_idx=t_idx,
                        role=role,
                        unit_type=u.unit_type,
                        raw_text=u.raw_text,
                        canonical_key=u.canonical_key,
                        start=u.start,
                        end=u.end,
                        category=u.category,
                        owner="excluded",
                    )
                )
                continue

            if u.canonical_key not in first_owner:
                first_owner[u.canonical_key] = role
            owner = first_owner[u.canonical_key]
            cat = "problem_given" if owner == "problem" else "eligible"
            annotated.append(
                AnnotatedUnit(
                    turn_idx=t_idx,
                    role=role,
                    unit_type=u.unit_type,
                    raw_text=u.raw_text,
                    canonical_key=u.canonical_key,
                    start=u.start,
                    end=u.end,
                    category=cat,
                    owner=owner,
                )
            )

        # Word 5-grams for this turn
        words = _tokenize_words(visible)
        ngrams = _word_5grams_with_positions(words, n=5)
        turn_ng_eligible = 0
        turn_ng_tutor_prior = 0
        covered_word_positions: set[int] = set()
        for ng, pos in ngrams:
            if ng not in ngram_owner:
                ngram_owner[ng] = role
            ng_own = ngram_owner[ng]
            if ng_own == "problem":
                continue
            turn_ng_eligible += 1
            if role == "student" and ng_own == "tutor":
                turn_ng_tutor_prior += 1
                for k in range(pos, pos + 5):
                    covered_word_positions.add(k)

        turn_annotations.append(
            {
                "turn_idx": t_idx,
                "role": role,
                "visible_text": visible,
                "units": annotated,
                "n_display_tokens": _count_display_tokens(visible),
                "n_words": len(words),
                "ngram5_eligible": turn_ng_eligible,
                "ngram5_tutor_prior": turn_ng_tutor_prior,
                "ngram5_covered_words": len(covered_word_positions),
            }
        )

    final_student_turn_idx = student_turn_indices[-1] if student_turn_indices else None

    def _resolve_turn_mask_spans(units: Sequence[AnnotatedUnit]) -> list[tuple[int, int, str]]:
        """Resolve overlapping spans so tutor-prior equations NEVER mask student-first sub-units."""
        student_first_spans = [
            (u.start, u.end)
            for u in units
            if u.category == "eligible" and u.owner == "student"
        ]
        tutor_eqs = [
            u
            for u in units
            if u.unit_type == "equation" and u.category == "eligible" and u.owner == "tutor"
        ]
        tutor_nums = [
            u
            for u in units
            if u.unit_type == "number" and u.category == "eligible" and u.owner == "tutor"
        ]

        kept_eq_spans: list[tuple[int, int, str]] = []
        for eq in sorted(tutor_eqs, key=lambda x: (x.start, -(x.end - x.start))):
            # Do NOT mask whole equation if it overlaps ANY student-first sub-unit
            if _span_overlaps_any(eq.start, eq.end, student_first_spans):
                continue
            if _span_overlaps_any(eq.start, eq.end, [(s, e) for s, e, _ in kept_eq_spans]):
                continue
            kept_eq_spans.append((eq.start, eq.end, MASK_EQ_TOKEN))

        kept_spans = list(kept_eq_spans)
        eq_ranges = [(s, e) for s, e, _ in kept_eq_spans]
        for num in sorted(tutor_nums, key=lambda x: (x.start, -(x.end - x.start))):
            if _span_overlaps_any(num.start, num.end, eq_ranges):
                continue
            if _span_overlaps_any(num.start, num.end, [(s, e) for s, e, _ in kept_spans]):
                continue
            kept_spans.append((num.start, num.end, MASK_NUM_TOKEN))

        kept_spans.sort(key=lambda x: (x[0], x[1]))
        return kept_spans

    def _summarize_scope(target_turn_indices: set[int]) -> dict[str, Any]:
        eligible_num = 0
        eligible_eq = 0
        tutor_prior_num = 0
        tutor_prior_eq = 0
        problem_given = 0
        ordinals = 0
        constants = 0
        total_display_tokens = 0
        masked_display_tokens = 0
        total_words = 0
        ng5_denom = 0
        ng5_hits = 0
        ng5_covered_words = 0
        masked_eq_spans_count = 0
        masked_num_spans_count = 0
        per_turn_mask_spans: dict[int, list[tuple[int, int, str]]] = {}

        for ta in turn_annotations:
            if ta["role"] != "student" or ta["turn_idx"] not in target_turn_indices:
                continue
            t_idx = ta["turn_idx"]
            vis = ta["visible_text"]
            units = ta["units"]
            total_display_tokens += ta["n_display_tokens"]
            total_words += ta["n_words"]
            ng5_denom += ta["ngram5_eligible"]
            ng5_hits += ta["ngram5_tutor_prior"]
            ng5_covered_words += ta["ngram5_covered_words"]

            for u in units:
                if u.category == "problem_given":
                    problem_given += 1
                elif u.category == "ordinal":
                    ordinals += 1
                elif u.category == "constant":
                    constants += 1
                elif u.category == "eligible":
                    if u.unit_type == "number":
                        eligible_num += 1
                        if u.owner == "tutor":
                            tutor_prior_num += 1
                    else:
                        eligible_eq += 1
                        if u.owner == "tutor":
                            tutor_prior_eq += 1

            spans = _resolve_turn_mask_spans(units)
            per_turn_mask_spans[t_idx] = spans
            for s, e, tok in spans:
                masked_display_tokens += _count_display_tokens(vis[s:e])
                if tok == MASK_EQ_TOKEN:
                    masked_eq_spans_count += 1
                else:
                    masked_num_spans_count += 1

        denom = eligible_num + eligible_eq
        hits = tutor_prior_num + tutor_prior_eq
        return {
            "denominator_eligible_units": denom,
            "eligible_numbers": eligible_num,
            "eligible_equations": eligible_eq,
            "tutor_prior_hits": hits,
            "tutor_prior_numbers": tutor_prior_num,
            "tutor_prior_equations": tutor_prior_eq,
            "tutor_prior_rate": (hits / denom) if denom > 0 else 0.0,
            "masked_spans_total": masked_eq_spans_count + masked_num_spans_count,
            "masked_eq_spans": masked_eq_spans_count,
            "masked_num_spans": masked_num_spans_count,
            "excluded_problem_given": problem_given,
            "excluded_ordinals": ordinals,
            "excluded_constants": constants,
            "total_display_tokens": total_display_tokens,
            "masked_display_tokens": masked_display_tokens,
            "masked_token_ratio": (
                masked_display_tokens / total_display_tokens if total_display_tokens > 0 else 0.0
            ),
            "word_5gram": {
                "denominator": ng5_denom,
                "tutor_prior_hits": ng5_hits,
                "tutor_prior_rate": (ng5_hits / ng5_denom) if ng5_denom > 0 else 0.0,
                "total_words": total_words,
                "covered_words": ng5_covered_words,
                "masked_word_ratio": (ng5_covered_words / total_words) if total_words > 0 else 0.0,
            },
            "per_turn_mask_spans": per_turn_mask_spans,
        }

    full_set = set(student_turn_indices)
    final_set = {final_student_turn_idx} if final_student_turn_idx is not None else set()

    return {
        "n_student_turns": len(student_turn_indices),
        "final_student_turn_idx": final_student_turn_idx,
        "full_notes": _summarize_scope(full_set),
        "final_draft": _summarize_scope(final_set),
        "turn_annotations": turn_annotations,
    }


def _apply_spans_to_text(text: str, spans: Sequence[tuple[int, int, str]]) -> str:
    if not spans:
        return text
    ordered = sorted(spans, key=lambda x: (x[0], x[1]))
    parts: list[str] = []
    cursor = 0
    for s, e, replacement in ordered:
        if s < cursor or e > len(text) or s > e:
            raise ValueError(f"Invalid or overlapping mask span ({s}, {e}) for text len {len(text)}")
        parts.append(text[cursor:s])
        parts.append(replacement)
        cursor = e
    parts.append(text[cursor:])
    return "".join(parts)


def assert_masking_integrity(
    *,
    original_problem: str,
    post_problem: str,
    original_messages: Sequence[Mapping[str, Any]],
    masked_messages: Sequence[Mapping[str, Any]],
    applied_spans_by_turn: Mapping[int, Sequence[tuple[int, int, str]]],
) -> None:
    """Hard stop guard: masking MUST NEVER alter problem text, teacher turns, or non-target slices."""
    if post_problem != original_problem:
        raise AssertionError("HARD STOP: masking altered the problem statement!")
    if len(masked_messages) != len(original_messages):
        raise AssertionError("HARD STOP: masking changed message count!")
    for idx, (orig, masked) in enumerate(zip(original_messages, masked_messages)):
        if str(orig.get("role")) != str(masked.get("role")):
            raise AssertionError(f"HARD STOP: role changed at turn {idx}")
        role = str(orig.get("role", "")).lower()
        orig_c = str(orig.get("content", "") or "")
        mask_c = str(masked.get("content", "") or "")
        if role != "user":
            if mask_c != orig_c:
                raise AssertionError(f"HARD STOP: non-student turn {idx} ({role}) was modified by masking!")
        else:
            spans = applied_spans_by_turn.get(idx, ())
            expected = _apply_spans_to_text(orig_c, spans)
            if mask_c != expected:
                raise AssertionError(
                    f"HARD STOP: student turn {idx} modified outside target mask spans!"
                )


def apply_source_masking(
    problem_text: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    scope: str = "full_notes",
    mask_constants: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (masked_messages, analysis) with hard integrity assertion."""
    if scope not in ("full_notes", "final_draft"):
        raise ValueError(f"Invalid scope {scope!r}; expected 'full_notes' or 'final_draft'")
    analysis = analyze_dialogue_provenance(
        problem_text, messages, mask_constants=mask_constants
    )
    spans_by_turn: dict[int, list[tuple[int, int, str]]] = analysis[scope]["per_turn_mask_spans"]

    masked_msgs: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        new_msg = dict(msg)
        if str(msg.get("role", "")).lower() == "user" and idx in spans_by_turn:
            new_msg["content"] = _apply_spans_to_text(
                str(msg.get("content", "") or ""), spans_by_turn[idx]
            )
        masked_msgs.append(new_msg)

    assert_masking_integrity(
        original_problem=problem_text,
        post_problem=problem_text,
        original_messages=messages,
        masked_messages=masked_msgs,
        applied_spans_by_turn=spans_by_turn,
    )
    return masked_msgs, analysis


def derive_deterministic_seed(base_seed: int, source_id: str, dialogue_idx: int) -> int:
    h = hashlib.sha256(f"{base_seed}:{source_id}:{dialogue_idx}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def apply_random_masking_control(
    problem_text: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    source_id: str,
    dialogue_idx: int,
    base_seed: int = 42,
    scope: str = "full_notes",
    mask_constants: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Same-type, equal-count random masking control (T-070 v2 Review #8).

    Masks the exact same number of eligible equations (``k_eq``) and eligible numbers (``k_num``)
    as source masking in the same scope, sampled uniformly without overlap via a deterministic RNG.
    """
    if scope not in ("full_notes", "final_draft"):
        raise ValueError(f"Invalid scope {scope!r}; expected 'full_notes' or 'final_draft'")
    analysis = analyze_dialogue_provenance(
        problem_text, messages, mask_constants=mask_constants
    )
    scope_info = analysis[scope]
    target_k_eq = int(scope_info["masked_eq_spans"])
    target_k_num = int(scope_info["masked_num_spans"])

    target_turns = set(scope_info["per_turn_mask_spans"].keys())
    rng = random.Random(derive_deterministic_seed(base_seed, source_id, dialogue_idx))

    # Gather all eligible equation and number candidates across target student turns
    eq_candidates: list[tuple[int, int, int]] = []  # (turn_idx, start, end)
    num_candidates: list[tuple[int, int, int]] = []
    for ta in analysis["turn_annotations"]:
        t_idx = ta["turn_idx"]
        if ta["role"] != "student" or t_idx not in target_turns:
            continue
        for u in ta["units"]:
            if u.category != "eligible":
                continue
            if u.unit_type == "equation":
                eq_candidates.append((t_idx, u.start, u.end))
            elif u.unit_type == "number":
                num_candidates.append((t_idx, u.start, u.end))

    rng.shuffle(eq_candidates)
    rng.shuffle(num_candidates)

    chosen_by_turn: dict[int, list[tuple[int, int, str]]] = {t: [] for t in target_turns}
    n_eq_chosen = 0
    for t_idx, s, e in eq_candidates:
        if n_eq_chosen >= target_k_eq:
            break
        existing = [(cs, ce) for cs, ce, _ in chosen_by_turn[t_idx]]
        if _span_overlaps_any(s, e, existing):
            continue
        chosen_by_turn[t_idx].append((s, e, MASK_EQ_TOKEN))
        n_eq_chosen += 1

    n_num_chosen = 0
    for t_idx, s, e in num_candidates:
        if n_num_chosen >= target_k_num:
            break
        existing = [(cs, ce) for cs, ce, _ in chosen_by_turn[t_idx]]
        if _span_overlaps_any(s, e, existing):
            continue
        chosen_by_turn[t_idx].append((s, e, MASK_NUM_TOKEN))
        n_num_chosen += 1

    for t_idx in chosen_by_turn:
        chosen_by_turn[t_idx].sort(key=lambda x: (x[0], x[1]))

    masked_msgs: list[dict[str, Any]] = []
    masked_display_tokens = 0
    for idx, msg in enumerate(messages):
        new_msg = dict(msg)
        if str(msg.get("role", "")).lower() == "user" and idx in chosen_by_turn:
            orig_c = str(msg.get("content", "") or "")
            new_msg["content"] = _apply_spans_to_text(orig_c, chosen_by_turn[idx])
            for s, e, _ in chosen_by_turn[idx]:
                masked_display_tokens += _count_display_tokens(orig_c[s:e])
        masked_msgs.append(new_msg)

    assert_masking_integrity(
        original_problem=problem_text,
        post_problem=problem_text,
        original_messages=messages,
        masked_messages=masked_msgs,
        applied_spans_by_turn=chosen_by_turn,
    )

    total_disp = int(scope_info["total_display_tokens"])
    meta = {
        "target_eq_spans": target_k_eq,
        "target_num_spans": target_k_num,
        "chosen_eq_spans": n_eq_chosen,
        "chosen_num_spans": n_num_chosen,
        "masked_display_tokens": masked_display_tokens,
        "total_display_tokens": total_disp,
        "masked_token_ratio": (masked_display_tokens / total_disp) if total_disp > 0 else 0.0,
        "per_turn_mask_spans": chosen_by_turn,
    }
    return masked_msgs, meta
