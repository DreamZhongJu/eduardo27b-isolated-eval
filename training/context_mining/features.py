"""Student-only context feature extraction & T-042 SW online answer grading (CPU-only).

Privacy & Anti-Leakage:
  - Processes ONLY ``role == "user"`` student utterances (excluding the fixed
    opening prompt ``user_msgs[0]``). Tutor (``assistant``) and ``system`` turns
    are completely ignored for all feature calculations.
  - NEVER logs, prints, or returns problem statements, reference answers,
    student/tutor utterances, or extracted candidate strings. Only numeric
    metrics, booleans, and source/condition identifiers leave this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import signal
import threading
from typing import Any, Callable, Mapping, Optional, Sequence

from training.schema_grounded.schema_validator import (
    _norm_math_literal,
    _strip_math_wrappers,
    extract_boxed_answer,
    validate_g2_math_equivalence,
)

STUDENT_OPENING_PREFIX = "This is the problem I am trying to understand:"
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
# Matches T-042 SW's probe_runner._FINAL_ANSWER_LINE_RE identically.
_FINAL_ANSWER_LINE_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*([^\n.;]+)",
    re.IGNORECASE,
)


def _extract_student_turns(
    messages: Sequence[Mapping[str, Any]],
    *,
    strip_opening: bool = True,
) -> list[str]:
    """Return generated student utterances only (ignore system/assistant & opening prompt)."""
    user_msgs = [
        str(m.get("content") or "")
        for m in messages
        if m.get("role") == "user"
    ]
    if not user_msgs:
        return []
    if strip_opening:
        # In all T-038 / T-042 / T-044 transcripts, user_msgs[0] is the fixed
        # STUDENT_OPENING_TEMPLATE problem prompt; generated student turns start at index 1.
        return user_msgs[1:]
    return user_msgs


def count_tokens_per_turn(
    turns: Sequence[str],
    tokenizer: Any,
) -> list[int]:
    """Count tokens per student turn using Llama-3.1-8B tokenizer (add_special_tokens=False)."""
    if not turns:
        return []
    if tokenizer is None:
        raise ValueError("tokenizer is required (Llama-3.1-8B)")
    encode = getattr(tokenizer, "encode", None)
    if encode is None:
        raise AttributeError("tokenizer must provide .encode(text, add_special_tokens=False)")
    out: list[int] = []
    for text in turns:
        try:
            ids = encode(text, add_special_tokens=False)
        except TypeError:
            ids = encode(text)
        out.append(int(len(ids)))
    return out


def extract_student_turn_candidate(turn_text: str) -> tuple[str, str, str]:
    """Extract candidate final answer matching T-042 SW's online hierarchy.

    Order:
      1. ``\\boxed{...}`` / ``\\fbox{...}`` -> ``"boxed"``
      2. ``_FINAL_ANSWER_LINE_RE`` (``final answer / answer is|=|: ...``) -> ``"answer_is_line"``
      3. Last non-empty line (RHS of ``=`` if present, else whole line) -> ``"last_line"``

    Returns ``(cand, extraction_source, raw_last_line)``.
    """
    text = str(turn_text or "").strip()
    if not text:
        return "", "unextracted", ""

    non_empty = [ln.strip() for ln in text.splitlines() if ln.strip()]
    raw_last_line = non_empty[-1] if non_empty else ""

    cand = extract_boxed_answer(text)
    if cand:
        return cand, "boxed", raw_last_line

    matches = _FINAL_ANSWER_LINE_RE.findall(text)
    if matches:
        extracted_line = matches[-1].strip().strip("$").rstrip(".,;")
        if extracted_line:
            return extracted_line, "answer_is_line", raw_last_line

    if raw_last_line:
        tail_cand = (
            raw_last_line.split("=")[-1].strip().strip("$").rstrip(".,;")
            if "=" in raw_last_line
            else raw_last_line
        )
        if tail_cand:
            return tail_cand, "last_line", raw_last_line

    return "", "unextracted", raw_last_line


def _is_plausible_math_last_line(cand: str, raw_last_line: str) -> bool:
    """Heuristic filter so conversational last lines (e.g. 'Thank you!') are not counted as wrong final answers."""
    if not cand or "?" in raw_last_line:
        return False
    has_math_marker = any(ch.isdigit() for ch in cand) or ("\\" in cand)
    if not has_math_marker:
        return False
    if "=" in raw_last_line and len(cand) <= 80:
        return len(_ALPHA_WORD_RE.findall(cand)) <= 4
    return len(cand) <= 40 and len(_ALPHA_WORD_RE.findall(cand)) <= 3


class CachedMathGrader:
    """In-memory memoized wrapper around T-042's ``validate_g2_math_equivalence`` (math-verify 0.8.0)."""

    def __init__(
        self,
        verify_fn: Optional[Callable[[str, str], bool]] = None,
        *,
        use_math_verify_parse_filter: Optional[bool] = None,
    ) -> None:
        self._verify_fn = verify_fn
        self._cache: dict[tuple[str, str], tuple[bool, list[str]]] = {}
        self._gold_parsed: dict[str, tuple[Any, Any]] = {}
        if use_math_verify_parse_filter is None:
            self._use_mv_filter = verify_fn is None
        else:
            self._use_mv_filter = bool(use_math_verify_parse_filter)

    def _verify_pair_with_cached_gold(self, pred: str, gold: str) -> tuple[bool, list[str]]:
        if self._verify_fn is not None:
            return validate_g2_math_equivalence(pred, gold, verify_fn=self._verify_fn)

        pred_clean = _strip_math_wrappers(str(pred or ""))
        gold_clean = _strip_math_wrappers(str(gold or ""))
        if not pred_clean:
            return False, ["g2_empty_pred_answer"]
        if not gold_clean:
            return False, ["g2_empty_gold_answer"]
        if pred_clean == gold_clean:
            return True, []

        try:
            from math_verify import parse as mv_parse, verify as mv_verify
        except ImportError as exc:
            raise RuntimeError(
                "math_verify is required for T-047 online grading"
            ) from exc

        def _run() -> bool:
            if gold_clean not in self._gold_parsed:
                self._gold_parsed[gold_clean] = (
                    mv_parse(gold_clean),
                    mv_parse(f"\\boxed{{{gold_clean}}}"),
                )
            g_plain, g_boxed = self._gold_parsed[gold_clean]

            p_plain = mv_parse(pred_clean)
            if g_plain and p_plain and bool(mv_verify(g_plain, p_plain)):
                return True
            p_boxed = mv_parse(f"\\boxed{{{pred_clean}}}")
            if g_boxed and p_boxed and bool(mv_verify(g_boxed, p_boxed)):
                return True
            return False

        try:
            if threading.current_thread() is threading.main_thread():
                def _alarm_handler(signum: int, frame: Any) -> None:
                    raise TimeoutError("math_verify_timeout")

                old_handler = signal.getsignal(signal.SIGALRM)
                try:
                    signal.signal(signal.SIGALRM, _alarm_handler)
                    signal.alarm(5)
                    ok = _run()
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, old_handler)
            else:
                ok = _run()
            return (True, []) if ok else (False, ["g2_answer_mismatch"])
        except Exception as exc:
            return False, [f"g2_math_verify_error:{type(exc).__name__}"]

    def grade(self, pred: str, gold: str) -> tuple[bool, bool]:
        """Return ``(is_correct, is_tech_failure)``."""
        key = (pred, gold)
        if key not in self._cache:
            self._cache[key] = self._verify_pair_with_cached_gold(pred, gold)
        ok, reasons = self._cache[key]
        tech_fail = any(
            str(r).startswith(("g2_math_verify_error:", "g2_verify_error:"))
            for r in reasons
        )
        return bool(ok), tech_fail

    def can_parse_math(self, cand: str) -> bool:
        """Check whether ``cand`` parses as a mathematical expression (for last_line wrong-answer filtering)."""
        if not self._use_mv_filter:
            return True
        clean = _strip_math_wrappers(str(cand or ""))
        if not clean:
            return False
        try:
            from math_verify import parse as mv_parse

            return bool(mv_parse(clean) or mv_parse(f"\\boxed{{{clean}}}"))
        except Exception:
            return False

    def are_equivalent_wrong(self, cand_a: str, cand_b: str) -> bool:
        """Check whether two wrong answers represent the same mathematical value."""
        if _norm_math_literal(cand_a) == _norm_math_literal(cand_b):
            return True
        ok, _ = self.grade(cand_a, cand_b)
        return bool(ok)


@dataclass(frozen=True)
class DialogueFeatures:
    """Numeric-only student context features for one dialogue (zero raw text)."""

    student_turns: int
    student_tokens_total: int
    first_correct_turn: Optional[int]
    ever_solved: bool
    tokens_before_correct: Optional[int]
    tokens_at_correct_turn: Optional[int]
    tokens_after_correct: Optional[int]
    wrong_answers_count: int
    final_turn_correct: bool
    grading_calls: int
    grading_failures: int
    final_turn_extraction_source: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "student_turns": self.student_turns,
            "student_tokens_total": self.student_tokens_total,
            "first_correct_turn": self.first_correct_turn,
            "ever_solved": self.ever_solved,
            "tokens_before_correct": self.tokens_before_correct,
            "tokens_at_correct_turn": self.tokens_at_correct_turn,
            "tokens_after_correct": self.tokens_after_correct,
            "wrong_answers_count": self.wrong_answers_count,
            "final_turn_correct": self.final_turn_correct,
            "grading_calls": self.grading_calls,
            "grading_failures": self.grading_failures,
            "final_turn_extraction_source": self.final_turn_extraction_source,
        }


def compute_dialogue_student_features(
    messages: Sequence[Mapping[str, Any]],
    *,
    source_answer: str,
    tokenizer: Any,
    grader: CachedMathGrader,
    strip_opening: bool = True,
) -> DialogueFeatures:
    """Compute Features 1-6 strictly from generated student turns."""
    gen_turns = _extract_student_turns(messages, strip_opening=strip_opening)
    n_turns = len(gen_turns)
    if n_turns == 0:
        return DialogueFeatures(
            student_turns=0,
            student_tokens_total=0,
            first_correct_turn=None,
            ever_solved=False,
            tokens_before_correct=None,
            tokens_at_correct_turn=None,
            tokens_after_correct=None,
            wrong_answers_count=0,
            final_turn_correct=False,
            grading_calls=0,
            grading_failures=0,
            final_turn_extraction_source=None,
        )

    turn_tokens = count_tokens_per_turn(gen_turns, tokenizer)
    total_tokens = sum(turn_tokens)

    first_correct_turn: Optional[int] = None
    final_turn_correct = False
    final_turn_source: Optional[str] = None
    grading_calls = 0
    grading_failures = 0
    distinct_wrong_cands: list[str] = []

    for idx, txt in enumerate(gen_turns):
        turn_num = idx + 1
        cand, ext_src, raw_last = extract_student_turn_candidate(txt)
        is_correct = False
        tech_fail = False
        if cand:
            grading_calls += 1
            is_correct, tech_fail = grader.grade(cand, source_answer)
            if tech_fail:
                grading_failures += 1

        if is_correct and first_correct_turn is None:
            first_correct_turn = turn_num

        if turn_num == n_turns:
            final_turn_correct = bool(is_correct)
            final_turn_source = ext_src

        if cand and not is_correct and not tech_fail:
            is_wrong_attempt = False
            if ext_src in ("boxed", "answer_is_line"):
                is_wrong_attempt = True
            elif ext_src == "last_line" and _is_plausible_math_last_line(cand, raw_last):
                is_wrong_attempt = grader.can_parse_math(cand)

            if is_wrong_attempt:
                already_seen = any(
                    grader.are_equivalent_wrong(cand, prev)
                    for prev in distinct_wrong_cands
                )
                if not already_seen:
                    distinct_wrong_cands.append(cand)

    if first_correct_turn is not None:
        k_idx = first_correct_turn - 1
        tokens_before = sum(turn_tokens[:k_idx])
        tokens_at = turn_tokens[k_idx]
        tokens_after = sum(turn_tokens[k_idx + 1 :])
        ever_solved = True
    else:
        tokens_before = None
        tokens_at = None
        tokens_after = None
        ever_solved = False

    return DialogueFeatures(
        student_turns=n_turns,
        student_tokens_total=total_tokens,
        first_correct_turn=first_correct_turn,
        ever_solved=ever_solved,
        tokens_before_correct=tokens_before,
        tokens_at_correct_turn=tokens_at,
        tokens_after_correct=tokens_after,
        wrong_answers_count=len(distinct_wrong_cands),
        final_turn_correct=final_turn_correct,
        grading_calls=grading_calls,
        grading_failures=grading_failures,
        final_turn_extraction_source=final_turn_source,
    )
