"""T-054 W1: deterministic student-trace proxy metrics and defect taxonomy.

Reuses T-047's student-answer extraction / grading / tokenisation core
(``training.context_mining.features``) instead of re-implementing it.

Zero raw text leaves this module: only counts, ratios and booleans are returned.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from training.context_mining.features import (
    _extract_student_turns,
    count_tokens_per_turn,
    extract_student_turn_candidate,
)

# ---------------------------------------------------------------------------
# Pre-registered constants (fixed before any run data is read).
# ---------------------------------------------------------------------------
SCHEMA_ITEM_RECALL_THRESHOLD = 0.5
DEFECT_MISSING_STEPS_SCHEMA_COV = 0.5
DEFECT_VERBOSE_TOKENS = 800

STOPWORDS = frozenset(
    """
    the a an and or of to in on for with by is are was were be been being this that these
    those it its as at from into we you they he she i me my our your their then than so if
    when while do does did done not no nor but can could should would may might must will
    shall step steps use used using make makes made get gets got put puts set sets each
    any all one two three first second third next final answer problem solution solve
    """.split()
)

_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_BOXED_TAG_RE = re.compile(r"\\(?:boxed|fbox)\b")
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def content_words(text: Any) -> list[str]:
    """Lower-cased alphanumeric content words (LaTeX commands and stopwords dropped)."""
    lowered = str(text or "").lower()
    lowered = _LATEX_CMD_RE.sub(" ", lowered)
    lowered = _NON_ALNUM_RE.sub(" ", lowered)
    return [w for w in lowered.split() if len(w) >= 3 and w not in STOPWORDS]


def schema_knowledge_items(schema_row: Mapping[str, Any]) -> list[str]:
    """Knowledge-point items: core concepts + transferable steps + milestone descriptions."""
    items: list[str] = []
    for key in ("core_concepts", "transferable_steps"):
        for val in schema_row.get(key) or []:
            s = str(val or "").strip()
            if s:
                items.append(s)
    for ms in schema_row.get("key_milestones") or []:
        if isinstance(ms, Mapping):
            s = str(ms.get("description") or "").strip()
            if s:
                items.append(s)
    return items


def schema_milestone_exprs(schema_row: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    for ms in schema_row.get("key_milestones") or []:
        if isinstance(ms, Mapping):
            s = str(ms.get("canonical_expr") or "").strip()
            if s:
                out.append(s)
    return out


def _norm_expr(text: Any) -> str:
    s = str(text or "").lower()
    for junk in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\ "):
        s = s.replace(junk, "")
    s = re.sub(r"\s+", "", s)
    return s.replace("$", "")


def _expr_matched(expr: str, norm_solution: str, solution_numbers: set[str]) -> Optional[bool]:
    e = _norm_expr(expr)
    if not e:
        return None
    if e in norm_solution:
        return True
    nums = _NUM_RE.findall(e)
    if nums and all(n in solution_numbers for n in nums):
        return True
    return False


def compute_schema_coverage(
    schema_row: Optional[Mapping[str, Any]],
    solution_text: Optional[str],
) -> dict[str, Optional[float]]:
    """Deterministic knowledge-point coverage of a student solution against a T-042 schema."""
    if not schema_row or solution_text is None:
        return {
            "schema_available": False,
            "schema_n_items": 0,
            "schema_cov": None,
            "schema_recall_mean": None,
            "milestone_expr_cov": None,
            "schema_n_milestones": 0,
        }

    sol_words = set(content_words(solution_text))
    items = schema_knowledge_items(schema_row)
    recalls: list[float] = []
    for item in items:
        iw = content_words(item)
        if not iw:
            continue
        recalls.append(sum(1 for w in iw if w in sol_words) / len(iw))

    n_items = len(recalls)
    schema_cov = (
        sum(1 for r in recalls if r >= SCHEMA_ITEM_RECALL_THRESHOLD) / n_items
        if n_items
        else None
    )
    recall_mean = (sum(recalls) / n_items) if n_items else None

    norm_sol = _norm_expr(solution_text)
    sol_nums = set(_NUM_RE.findall(norm_sol))
    expr_hits: list[bool] = []
    for expr in schema_milestone_exprs(schema_row):
        m = _expr_matched(expr, norm_sol, sol_nums)
        if m is not None:
            expr_hits.append(bool(m))
    n_ms = len(expr_hits)
    expr_cov = (sum(1 for h in expr_hits if h) / n_ms) if n_ms else None

    return {
        "schema_available": True,
        "schema_n_items": n_items,
        "schema_cov": schema_cov,
        "schema_recall_mean": recall_mean,
        "milestone_expr_cov": expr_cov,
        "schema_n_milestones": n_ms,
    }


def structure_flags(text: Optional[str]) -> dict[str, Any]:
    """Structural completeness of a student solution (think-block closure + \\boxed)."""
    s = str(text or "")
    n_open = s.count(_THINK_OPEN)
    n_close = s.count(_THINK_CLOSE)
    think_balanced = n_open == n_close
    has_boxed = bool(_BOXED_TAG_RE.search(s))
    return {
        "think_open": n_open,
        "think_close": n_close,
        "think_balanced": think_balanced,
        "has_boxed": has_boxed,
        "struct_ok": bool(think_balanced and has_boxed),
    }


def extract_final_student_solution(
    messages: Sequence[Mapping[str, Any]],
) -> Optional[str]:
    """Last generated student turn (tutor/system turns and the fixed opening prompt excluded)."""
    gen_turns = _extract_student_turns(messages, strip_opening=True)
    if not gen_turns:
        return None
    last = str(gen_turns[-1] or "").strip()
    return last or None


@dataclass(frozen=True)
class ProxyMetrics:
    """Numeric-only proxy metrics for one dialogue segment."""

    has_final_solution: bool
    final_tokens: int
    final_answer_extracted: bool
    final_answer_correct: Optional[bool]
    grading_calls: int
    grading_failures: int
    think_open: int
    think_close: int
    think_balanced: bool
    has_boxed: bool
    struct_ok: bool
    schema_available: bool
    schema_n_items: int
    schema_n_milestones: int
    schema_cov: Optional[float]
    schema_recall_mean: Optional[float]
    milestone_expr_cov: Optional[float]
    proxy_full: Optional[float]
    proxy_schema_only: Optional[float]
    proxy_bc: Optional[float]
    defect_missing_key_steps: Optional[bool]
    defect_wrong_conclusion: Optional[bool]
    defect_unclosed: Optional[bool]
    defect_verbose: Optional[bool]

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_final_solution": self.has_final_solution,
            "final_tokens": self.final_tokens,
            "final_answer_extracted": self.final_answer_extracted,
            "final_answer_correct": self.final_answer_correct,
            "grading_calls": self.grading_calls,
            "grading_failures": self.grading_failures,
            "think_open": self.think_open,
            "think_close": self.think_close,
            "think_balanced": self.think_balanced,
            "has_boxed": self.has_boxed,
            "struct_ok": self.struct_ok,
            "schema_available": self.schema_available,
            "schema_n_items": self.schema_n_items,
            "schema_n_milestones": self.schema_n_milestones,
            "schema_cov": self.schema_cov,
            "schema_recall_mean": self.schema_recall_mean,
            "milestone_expr_cov": self.milestone_expr_cov,
            "proxy_full": self.proxy_full,
            "proxy_schema_only": self.proxy_schema_only,
            "proxy_bc": self.proxy_bc,
            "defect_missing_key_steps": self.defect_missing_key_steps,
            "defect_wrong_conclusion": self.defect_wrong_conclusion,
            "defect_unclosed": self.defect_unclosed,
            "defect_verbose": self.defect_verbose,
        }


def compute_proxy_metrics(
    messages: Sequence[Mapping[str, Any]],
    *,
    source_answer: Optional[str],
    schema_row: Optional[Mapping[str, Any]],
    tokenizer: Any,
    grader: Any,
    verbose_threshold: int = DEFECT_VERBOSE_TOKENS,
) -> ProxyMetrics:
    """Compute the three deterministic proxy metrics plus the pre-registered defect flags."""
    final_text = extract_final_student_solution(messages)
    if final_text is None:
        return ProxyMetrics(
            has_final_solution=False,
            final_tokens=0,
            final_answer_extracted=False,
            final_answer_correct=None,
            grading_calls=0,
            grading_failures=0,
            think_open=0,
            think_close=0,
            think_balanced=True,
            has_boxed=False,
            struct_ok=False,
            schema_available=bool(schema_row),
            schema_n_items=0,
            schema_n_milestones=0,
            schema_cov=None,
            schema_recall_mean=None,
            milestone_expr_cov=None,
            proxy_full=None,
            proxy_schema_only=None,
            proxy_bc=None,
            defect_missing_key_steps=None,
            defect_wrong_conclusion=None,
            defect_unclosed=None,
            defect_verbose=None,
        )

    tokens = count_tokens_per_turn([final_text], tokenizer)
    final_tokens = int(tokens[0]) if tokens else 0

    cand, _ext_src, _raw_last = extract_student_turn_candidate(final_text)
    grading_calls = 0
    grading_failures = 0
    final_correct: Optional[bool] = None
    if source_answer is not None:
        if cand:
            grading_calls = 1
            ok, tech_fail = grader.grade(cand, source_answer)
            final_correct = bool(ok)
            if tech_fail:
                grading_failures = 1
        else:
            final_correct = False

    flags = structure_flags(final_text)
    cov = compute_schema_coverage(schema_row, final_text)

    schema_cov = cov["schema_cov"]
    proxy_bc: Optional[float] = None
    if final_correct is not None:
        proxy_bc = (float(final_correct) + float(flags["struct_ok"])) / 2.0
    proxy_full: Optional[float] = None
    if schema_cov is not None and final_correct is not None:
        proxy_full = (float(schema_cov) + float(final_correct) + float(flags["struct_ok"])) / 3.0

    defect_missing_key_steps = (
        bool(schema_cov < DEFECT_MISSING_STEPS_SCHEMA_COV) if schema_cov is not None else None
    )
    defect_wrong_conclusion = (
        bool(not final_correct) if final_correct is not None else None
    )

    return ProxyMetrics(
        has_final_solution=True,
        final_tokens=final_tokens,
        final_answer_extracted=bool(cand),
        final_answer_correct=final_correct,
        grading_calls=grading_calls,
        grading_failures=grading_failures,
        think_open=int(flags["think_open"]),
        think_close=int(flags["think_close"]),
        think_balanced=bool(flags["think_balanced"]),
        has_boxed=bool(flags["has_boxed"]),
        struct_ok=bool(flags["struct_ok"]),
        schema_available=bool(cov["schema_available"]),
        schema_n_items=int(cov["schema_n_items"] or 0),
        schema_n_milestones=int(cov["schema_n_milestones"] or 0),
        schema_cov=schema_cov,
        schema_recall_mean=cov["schema_recall_mean"],
        milestone_expr_cov=cov["milestone_expr_cov"],
        proxy_full=proxy_full,
        proxy_schema_only=schema_cov,
        proxy_bc=proxy_bc,
        defect_missing_key_steps=defect_missing_key_steps,
        defect_wrong_conclusion=defect_wrong_conclusion,
        defect_unclosed=bool(not flags["think_balanced"]),
        defect_verbose=bool(final_tokens > verbose_threshold),
    )
