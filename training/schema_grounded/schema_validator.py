"""G1-G3 validators and strict anti-leakage input guards for T-042 Knowledge Schemas.

Privacy & Anti-Leakage guarantees:
  1. ``validate_extraction_input_row`` enforces that schema extraction receives
     ONLY ``{"source_problem", "ground_truth_solution"}`` (no variants, no
     transfer answers, no author transfer problems).
  2. Validation helpers never print or log problem text, answers, or schema text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import json
import re
import signal
import threading
from typing import Any, Callable, Mapping, Optional, Sequence

from training.schema_grounded.schema_prompts import (
    SCHEMA_DENUMBER_REWRITE_SYSTEM_PROMPT,
    SCHEMA_DENUMBER_REWRITE_USER_TEMPLATE,
    SCHEMA_EXTRACTION_SYSTEM_PROMPT,
    SCHEMA_EXTRACTION_USER_TEMPLATE,
    SELFSOLVE_SYSTEM_PROMPT,
    SELFSOLVE_USER_TEMPLATE,
)

ALLOWED_SELFSOLVE_INPUT_KEYS: frozenset[str] = frozenset({"source_problem"})
ALLOWED_EXTRACTION_INPUT_KEYS: frozenset[str] = frozenset(
    {"source_problem", "ground_truth_solution"}
)
STRUCTURAL_CONSTANT_VALUES: frozenset[Fraction] = frozenset(
    {Fraction(0), Fraction(1), Fraction(2), Fraction(-1)}
)
STRUCTURAL_EXPONENT_VALUES: frozenset[Fraction] = frozenset(
    {Fraction(0), Fraction(1), Fraction(2), Fraction(3), Fraction(-1), Fraction(-2)}
)

STUDENT_VISIBLE_SCHEMA_FIELDS: tuple[str, ...] = (
    "core_concepts",
    "transferable_steps",
    "common_pitfalls",
)
TUTOR_ONLY_SCHEMA_FIELDS: tuple[str, ...] = (
    "key_milestones",
    "self_check_final_answer",
)

_STEP_PREFIX_RE = re.compile(
    r"(?:^|\n)\s*\(\d+\)|(?:^|\s)(?:Step\s+\d+\s*[:.]?|\d+\.)(?=\s|$)",
    re.IGNORECASE,
)
_SUBSCRIPT_RE = re.compile(r"([A-Za-z])_(?:\{(\d+)\}|(\d+))")
_EXPONENT_RE = re.compile(r"\^(?:\{(-?\d+)\}|(-?\d+))")
_LATEX_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{(-?\d+)\}\s*\{(-?\d+)\}")
_SLASH_FRAC_RE = re.compile(r"(?<![A-Za-z0-9_.])(-?\d+)\s*/\s*(\d+)(?![A-Za-z0-9_.])")
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?)(?!(?:\.\d|\d))")
_BOXED_RE = re.compile(r"\\boxed\s*\{")


@dataclass(frozen=True)
class SchemaValidationResult:
    g1_pass: bool
    g2_pass: bool
    g3_pass: bool
    passed_all: bool
    g1_reasons: tuple[str, ...] = ()
    g2_reasons: tuple[str, ...] = ()
    g3_reasons: tuple[str, ...] = ()
    schema: Optional[dict[str, Any]] = None

    @property
    def all_reasons(self) -> list[str]:
        return [*self.g1_reasons, *self.g2_reasons, *self.g3_reasons]


def validate_selfsolve_input_row(input_row: Mapping[str, Any]) -> str:
    """Assert strictly that self-solve input contains ONLY {'source_problem'}."""
    if not isinstance(input_row, Mapping):
        raise TypeError(f"Expected Mapping for self-solve input, got {type(input_row).__name__}")
    keys = frozenset(input_row.keys())
    extra = sorted(keys - ALLOWED_SELFSOLVE_INPUT_KEYS)
    if extra:
        raise ValueError(
            f"Forbidden input column(s) for self-solve generation (anti-leakage redline): {extra}"
        )
    if "source_problem" not in keys:
        raise ValueError("Missing required self-solve column: 'source_problem'")
    prob = str(input_row["source_problem"] or "").strip()
    if not prob:
        raise ValueError("source_problem must be non-empty")
    return prob


def build_selfsolve_messages(input_row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Build LLM messages for 27B self-solve after strict single-column validation."""
    prob = validate_selfsolve_input_row(input_row)
    return [
        {"role": "system", "content": SELFSOLVE_SYSTEM_PROMPT},
        {"role": "user", "content": SELFSOLVE_USER_TEMPLATE.format(source_problem=prob)},
    ]


def _last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind(r"\boxed")
    if idx < 0:
        idx = string.rfind(r"\fbox")
        if idx < 0:
            return None
    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        elif string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        return None
    return string[idx : right_brace_idx + 1]


def extract_boxed_answer(text: str) -> str:
    """Extract the final \\boxed{...} answer string from visible solution text."""
    if not text:
        return ""
    boxed = _last_boxed_only_string(text[-400:]) or _last_boxed_only_string(text)
    if not boxed:
        return ""
    for prefix in (r"\boxed{", r"\fbox{"):
        if boxed.startswith(prefix) and boxed.endswith("}"):
            return boxed[len(prefix) : -1].strip()
    return ""


def extract_visible_solution(
    raw_content: Optional[str],
    *,
    finish_reason: Optional[str] = None,
    assume_thinking: bool = True,
) -> tuple[str, bool]:
    """Strip <think>...</think> reasoning and detect truncation.

    Returns ``(visible_solution, is_truncated)``. When truncated or when thinking
    tags are unclosed/missing under ``assume_thinking=True``, returns ``("", True)``.
    """
    if finish_reason == "length":
        return "", True
    if not raw_content or not raw_content.strip():
        return "", False

    text = raw_content
    if assume_thinking and "</think>" not in text and "<think>" not in text:
        return "", True

    last_open = text.rfind("<think>")
    last_close = text.rfind("</think>")
    if last_open > last_close:
        return "", True

    if "</think>" in text:
        visible = text.split("</think>")[-1]
    else:
        visible = text
    visible = re.sub(r"<think>.*?</think>", "", visible, flags=re.DOTALL)
    visible = visible.replace("<think>", "").replace("</think>", "").strip()
    if not visible:
        return "", False
    return visible, False


def validate_extraction_input_row(input_row: Mapping[str, Any]) -> tuple[str, str]:
    """Assert strictly that input_row contains ONLY (source_problem, ground_truth_solution)."""
    if not isinstance(input_row, Mapping):
        raise TypeError(f"Expected Mapping for extraction input, got {type(input_row).__name__}")
    keys = frozenset(input_row.keys())
    extra = sorted(keys - ALLOWED_EXTRACTION_INPUT_KEYS)
    if extra:
        raise ValueError(
            f"Forbidden input column(s) for schema generation (anti-leakage redline): {extra}"
        )
    missing = sorted(ALLOWED_EXTRACTION_INPUT_KEYS - keys)
    if missing:
        raise ValueError(f"Missing required extraction column(s): {missing}")
    prob = str(input_row["source_problem"] or "").strip()
    sol = str(input_row["ground_truth_solution"] or "").strip()
    if not prob:
        raise ValueError("source_problem must be non-empty")
    if not sol:
        raise ValueError("ground_truth_solution must be non-empty")
    return prob, sol


def build_extraction_messages(input_row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Build LLM messages for schema extraction after strict input-column validation."""
    prob, sol = validate_extraction_input_row(input_row)
    return [
        {"role": "system", "content": SCHEMA_EXTRACTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": SCHEMA_EXTRACTION_USER_TEMPLATE.format(
                source_problem=prob,
                ground_truth_solution=sol,
            ),
        },
    ]


def build_denumber_rewrite_messages(
    input_row: Mapping[str, Any],
    *,
    draft_json: str,
    failure_reasons: Sequence[str],
) -> list[dict[str, str]]:
    """Build LLM messages for de-numeralization/validation repair after strict column check."""
    prob, sol = validate_extraction_input_row(input_row)
    reasons_text = "\n".join(f"- {r}" for r in failure_reasons) if failure_reasons else "- validation_failed"
    return [
        {"role": "system", "content": SCHEMA_DENUMBER_REWRITE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": SCHEMA_DENUMBER_REWRITE_USER_TEMPLATE.format(
                source_problem=prob,
                ground_truth_solution=sol,
                draft_json=draft_json,
                failure_reasons=reasons_text,
            ),
        },
    ]


_VALID_JSON_1CHAR_ESCAPES = frozenset({'"', "/", "b", "f", "n", "r", "t"})
_HEX4_ESCAPE_RE = re.compile(r"u[0-9a-fA-F]{4}")
_TWO_LETTERS_RE = re.compile(r"[A-Za-z]{2,}")
_FORBIDDEN_CONTROL_CHARS = ("\f", "\b", "\t", "\r")


def repair_latex_json_backslashes(raw: str) -> str:
    """Escape LaTeX single-backslash commands and invalid JSON escapes prior to json.loads.

    Rules:
      - Already-escaped ``\\\\`` pairs are left untouched (e.g. ``\\\\frac`` stays ``\\\\frac``).
      - ``\\uXXXX`` (4 hex digits) is preserved as a valid JSON unicode escape.
      - Any ``\\`` followed by 2+ ASCII letters (``\\frac``, ``\\binom``, ``\\times``,
        ``\\theta``, ``\\tan``, ``\\nabla``, ``\\neq``, ``\\right``, ``\\rho``, etc.)
        is treated as a LaTeX command and escaped to ``\\\\``.
      - Single-char JSON escapes not followed by another letter (e.g. ``\\n ``, ``\\n1``,
        trailing ``\\n``, ``\\"``, ``\\/``) are preserved.
      - All other invalid single-backslash escapes are escaped to ``\\\\``.
    """
    out: list[str] = []
    n = len(raw)
    i = 0
    while i < n:
        ch = raw[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            out.append("\\\\")
            i += 1
            continue
        nxt = raw[i + 1]
        if nxt == "\\":
            out.append("\\\\")
            i += 2
        elif _HEX4_ESCAPE_RE.match(raw, i + 1):
            out.append(raw[i : i + 6])
            i += 6
        elif _TWO_LETTERS_RE.match(raw, i + 1):
            out.append("\\\\")
            i += 1
        elif nxt in _VALID_JSON_1CHAR_ESCAPES:
            out.append(raw[i : i + 2])
            i += 2
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)


def _strict_json_loads(text: str) -> Any:
    def _pairs_to_dict(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate_json_key:{k}")
            out[k] = v
        return out

    return json.loads(text, object_pairs_hook=_pairs_to_dict)


def parse_schema_json(raw_text: Optional[str]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Extract and parse a JSON object from model output, repairing LaTeX backslashes first."""
    if not raw_text or not raw_text.strip():
        return None, "empty_response"
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[0].strip().lower() in ("```", "```json") and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()

    repaired = repair_latex_json_backslashes(text)
    try:
        parsed = _strict_json_loads(repaired)
    except Exception:
        start = repaired.find("{")
        end = repaired.rfind("}")
        if start == -1 or end <= start:
            return None, "no_json_object_found"
        try:
            parsed = _strict_json_loads(repaired[start : end + 1])
        except Exception as exc:
            return None, f"json_parse_error:{type(exc).__name__}"

    if not isinstance(parsed, dict):
        return None, "json_root_not_object"
    return parsed, None


def validate_g1_format(schema: Any) -> tuple[bool, list[str]]:
    """G1: Validate strict JSON fields, cardinalities, types, and reject control chars."""
    if not isinstance(schema, dict):
        return False, ["schema_not_dict"]
    reasons: list[str] = []

    def _check_ctrl(val: str, label: str) -> None:
        if any(c in val for c in _FORBIDDEN_CONTROL_CHARS):
            reasons.append(f"g1_forbidden_control_char:{label}")

    def _check_str_list(key: str, min_len: int, max_len: int) -> None:
        val = schema.get(key)
        if not isinstance(val, list):
            reasons.append(f"{key}_not_list")
            return
        if not (min_len <= len(val) <= max_len):
            reasons.append(f"{key}_len_{len(val)}_not_in_{min_len}_{max_len}")
        for idx, item in enumerate(val):
            if not isinstance(item, str) or not item.strip():
                reasons.append(f"{key}_{idx}_empty_or_not_str")
            else:
                _check_ctrl(item, f"{key}[{idx}]")

    _check_str_list("core_concepts", 1, 3)
    _check_str_list("transferable_steps", 3, 5)
    _check_str_list("common_pitfalls", 1, 2)

    milestones = schema.get("key_milestones")
    if not isinstance(milestones, list):
        reasons.append("key_milestones_not_list")
    else:
        if not (3 <= len(milestones) <= 5):
            reasons.append(f"key_milestones_len_{len(milestones)}_not_in_3_5")
        for idx, m in enumerate(milestones):
            if not isinstance(m, dict):
                reasons.append(f"key_milestones_{idx}_not_dict")
                continue
            s_idx = m.get("step_idx")
            if isinstance(s_idx, bool) or not isinstance(s_idx, int) or s_idx < 1:
                reasons.append(f"key_milestones_{idx}_invalid_step_idx")
            desc = m.get("description")
            if not isinstance(desc, str) or not desc.strip():
                reasons.append(f"key_milestones_{idx}_empty_description")
            else:
                _check_ctrl(desc, f"key_milestones[{idx}].description")
            expr = m.get("canonical_expr")
            if not isinstance(expr, str) or not expr.strip():
                reasons.append(f"key_milestones_{idx}_empty_canonical_expr")
            else:
                _check_ctrl(expr, f"key_milestones[{idx}].canonical_expr")

    final_ans = schema.get("self_check_final_answer")
    if not isinstance(final_ans, str) or not final_ans.strip():
        reasons.append("self_check_final_answer_empty_or_not_str")
    else:
        _check_ctrl(final_ans, "self_check_final_answer")

    return len(reasons) == 0, reasons


def _strip_math_wrappers(expr: str) -> str:
    s = (expr or "").strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    if s.startswith(r"\boxed{") and s.endswith("}"):
        s = s[len(r"\boxed{") : -1].strip()
    return s


def _verify_with_math_verify(pred: str, gold: str) -> bool:
    from math_verify import parse as mv_parse, verify as mv_verify

    def _run() -> bool:
        for p_cand, g_cand in ((pred, gold), (f"\\boxed{{{pred}}}", f"\\boxed{{{gold}}}")):
            g_parsed = mv_parse(g_cand)
            p_parsed = mv_parse(p_cand)
            if g_parsed and p_parsed and bool(mv_verify(g_parsed, p_parsed)):
                return True
        return False

    if threading.current_thread() is threading.main_thread():
        def _alarm_handler(signum: int, frame: Any) -> None:
            raise TimeoutError("math_verify_timeout")

        old_handler = signal.getsignal(signal.SIGALRM)
        try:
            signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(5)
            return _run()
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    return _run()


def validate_g2_math_equivalence(
    self_check_final_answer: str,
    ground_truth_answer: str,
    *,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
) -> tuple[bool, list[str]]:
    """G2: Check mathematical equivalence against dataset answer using math-verify==0.8.0."""
    pred = _strip_math_wrappers(str(self_check_final_answer or ""))
    gold = _strip_math_wrappers(str(ground_truth_answer or ""))
    if not pred:
        return False, ["g2_empty_pred_answer"]
    if not gold:
        return False, ["g2_empty_gold_answer"]
    if pred == gold:
        return True, []

    if verify_fn is not None:
        try:
            ok = bool(verify_fn(pred, gold))
            return (True, []) if ok else (False, ["g2_answer_mismatch"])
        except Exception as exc:
            return False, [f"g2_verify_error:{type(exc).__name__}"]

    try:
        ok = _verify_with_math_verify(pred, gold)
        return (True, []) if ok else (False, ["g2_answer_mismatch"])
    except ImportError as exc:
        raise RuntimeError(
            "math_verify is required for G2 validation in production environments"
        ) from exc
    except Exception as exc:
        return False, [f"g2_math_verify_error:{type(exc).__name__}"]


def _to_fraction(token: str) -> Optional[Fraction]:
    try:
        return Fraction(token.strip())
    except Exception:
        return None


def _extract_numeric_values(text: str, *, exempt_structural: bool) -> list[tuple[str, Fraction]]:
    """Extract numeric tokens (fractions, integers, decimals) with optional structural exemptions."""
    cleaned = text
    if exempt_structural:
        cleaned = _STEP_PREFIX_RE.sub(" ", cleaned)
        cleaned = _SUBSCRIPT_RE.sub(r"\1", cleaned)

        def _exp_repl(m: re.Match[str]) -> str:
            raw_exp = m.group(1) if m.group(1) is not None else m.group(2)
            frac = _to_fraction(raw_exp)
            if frac is not None and frac in STRUCTURAL_EXPONENT_VALUES:
                return ""
            return f" {raw_exp}"

        cleaned = _EXPONENT_RE.sub(_exp_repl, cleaned)

    found: list[tuple[str, Fraction]] = []
    # 1) LaTeX fractions
    def _consume_lfrac(m: re.Match[str]) -> str:
        num, den = m.group(1), m.group(2)
        if den != "0":
            frac = _to_fraction(f"{num}/{den}")
            if frac is not None:
                found.append((m.group(0), frac))
        return " "

    cleaned = _LATEX_FRAC_RE.sub(_consume_lfrac, cleaned)

    # 2) Slash fractions
    def _consume_sfrac(m: re.Match[str]) -> str:
        num, den = m.group(1), m.group(2)
        if den != "0":
            frac = _to_fraction(f"{num}/{den}")
            if frac is not None:
                found.append((m.group(0), frac))
        return " "

    cleaned = _SLASH_FRAC_RE.sub(_consume_sfrac, cleaned)

    # 3) Plain integers / decimals
    for m in _NUMBER_TOKEN_RE.finditer(cleaned):
        tok = m.group(1)
        frac = _to_fraction(tok)
        if frac is not None:
            found.append((tok, frac))
    return found


def _norm_math_literal(s: str) -> str:
    return re.sub(r"\s+", "", _strip_math_wrappers(s))


def validate_g3_denumerized(
    texts: Sequence[str],
    *,
    source_problem: str,
    ground_truth_answer: str,
) -> tuple[bool, list[str]]:
    """G3: Ensure de-numbered texts omit problem-specific numbers and final answer.

    Universal structural constants (0, 1, 2, -1) and small structural exponents
    (^0, ^1, ^2, ^3, ^{-1}, ^{-2}) are exempted so valid algebraic descriptions
    are not falsely penalized.
    """
    src_vals = {
        val
        for _, val in _extract_numeric_values(source_problem or "", exempt_structural=False)
        if val not in STRUCTURAL_CONSTANT_VALUES
    }
    ans_clean = _strip_math_wrappers(ground_truth_answer or "")
    ans_vals = {
        val
        for _, val in _extract_numeric_values(ans_clean, exempt_structural=False)
        if val not in STRUCTURAL_CONSTANT_VALUES
    }
    forbidden_vals = src_vals | ans_vals

    ans_norm = _norm_math_literal(ans_clean)
    ans_is_structural = (
        not ans_norm
        or _to_fraction(ans_norm) in STRUCTURAL_CONSTANT_VALUES
        or len(ans_norm) <= 1 and ans_norm.isalpha()
    )

    reasons: list[str] = []
    combined = "\n".join(str(t or "") for t in texts)
    if _BOXED_RE.search(combined):
        reasons.append("g3_contains_boxed")

    cand_nums = _extract_numeric_values(combined, exempt_structural=True)
    leaked_tokens: list[str] = []
    for raw_tok, val in cand_nums:
        if val in STRUCTURAL_CONSTANT_VALUES:
            continue
        if val in forbidden_vals:
            leaked_tokens.append(raw_tok)
    if leaked_tokens:
        reasons.append(f"g3_forbidden_problem_numbers:{','.join(sorted(set(leaked_tokens)))}")

    if not ans_is_structural:
        comb_norm = _norm_math_literal(combined)
        if re.fullmatch(r"-?\d+(?:\.\d+)?", ans_norm):
            # Numeric answers are already checked with boundary-safe token matching above.
            pass
        elif ans_norm in comb_norm:
            reasons.append("g3_contains_final_answer_literal")

    return len(reasons) == 0, reasons


def validate_schema_g3(
    schema: Mapping[str, Any],
    *,
    source_problem: str,
    ground_truth_answer: str,
) -> tuple[bool, list[str]]:
    """Run G3 across all three student-visible Schema fields."""
    texts: list[str] = []
    for key in STUDENT_VISIBLE_SCHEMA_FIELDS:
        val = schema.get(key)
        if isinstance(val, list):
            texts.extend(str(x) for x in val)
        elif val is not None:
            texts.append(str(val))
    return validate_g3_denumerized(
        texts,
        source_problem=source_problem,
        ground_truth_answer=ground_truth_answer,
    )


def validate_schema_all_gates(
    raw_or_parsed: str | Mapping[str, Any],
    *,
    source_problem: str,
    ground_truth_answer: str,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
) -> SchemaValidationResult:
    """Parse (if str) and validate G1 -> G2 -> G3 for one generated Knowledge Schema."""
    if isinstance(raw_or_parsed, str):
        parsed, parse_err = parse_schema_json(raw_or_parsed)
        if parsed is None:
            return SchemaValidationResult(
                g1_pass=False,
                g2_pass=False,
                g3_pass=False,
                passed_all=False,
                g1_reasons=(parse_err or "json_parse_error",),
                schema=None,
            )
    else:
        parsed = dict(raw_or_parsed)

    g1_ok, g1_reasons = validate_g1_format(parsed)
    if not g1_ok:
        return SchemaValidationResult(
            g1_pass=False,
            g2_pass=False,
            g3_pass=False,
            passed_all=False,
            g1_reasons=tuple(g1_reasons),
            schema=parsed,
        )

    g2_ok, g2_reasons = validate_g2_math_equivalence(
        str(parsed["self_check_final_answer"]),
        ground_truth_answer,
        verify_fn=verify_fn,
    )
    g3_ok, g3_reasons = validate_schema_g3(
        parsed,
        source_problem=source_problem,
        ground_truth_answer=ground_truth_answer,
    )
    return SchemaValidationResult(
        g1_pass=True,
        g2_pass=g2_ok,
        g3_pass=g3_ok,
        passed_all=bool(g1_ok and g2_ok and g3_ok),
        g1_reasons=(),
        g2_reasons=tuple(g2_reasons),
        g3_reasons=tuple(g3_reasons),
        schema=parsed,
    )
