"""T-081 Criterion 3: Anti-copying check (tutor-prior overlap in student full_notes).

Reuses ``training.t070_csbsp_supplement.provenance.analyze_dialogue_provenance`` verbatim
without modifying any parsing or ownership rules.

Aggregation rule (T-081 v2 Criterion 3):
  - Scope: ``full_notes`` (all student turns).
  - Per dialogue: ``tutor_prior_rate = tutor_prior_hits / denominator_eligible_units``;
    dialogues with denominator == 0 are scored as 0.0 and counted separately.
  - Per problem: mean across dialogues of the same problem.
  - Overall: mean across problems.
  - Also reports equation-only overlap rate (``tutor_prior_equations / eligible_equations``,
    0.0 when ``eligible_equations == 0``) as a reference metric.
  - Stage 3 pass line: ``R2-sel - A7 <= +5.0 pp`` (paired problem-level bootstrap 10,000x, seed 42).
"""
from __future__ import annotations

from collections import defaultdict
import math
import random
from typing import Any, Mapping, Sequence

from training.t070_csbsp_supplement.provenance import analyze_dialogue_provenance

ANTI_COPY_PASS_LINE_PP = 5.0
ANTI_COPY_TRAIN_WARN_DIFF_PP = 5.0


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def compute_dialogue_tutor_prior_overlap(
    problem_text: str,
    messages: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute per-dialogue tutor-prior overlap strictly via T-070 provenance.py (full_notes)."""
    raw = analyze_dialogue_provenance(problem_text, messages, mask_constants=False)
    fn = raw["full_notes"]
    denom = int(fn["denominator_eligible_units"])
    hits = int(fn["tutor_prior_hits"])
    rate = float(fn["tutor_prior_rate"]) if denom > 0 else 0.0

    eq_denom = int(fn["eligible_equations"])
    eq_hits = int(fn["tutor_prior_equations"])
    eq_rate = (eq_hits / eq_denom) if eq_denom > 0 else 0.0

    return {
        "denominator_eligible_units": denom,
        "tutor_prior_hits": hits,
        "tutor_prior_rate": rate,
        "zero_denom": denom == 0,
        "eligible_equations": eq_denom,
        "tutor_prior_equations": eq_hits,
        "equation_tutor_prior_rate": eq_rate,
        "zero_eq_denom": eq_denom == 0,
        "eligible_numbers": int(fn["eligible_numbers"]),
        "tutor_prior_numbers": int(fn["tutor_prior_numbers"]),
    }


def summarize_group_tutor_prior_overlap(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate tutor-prior overlap: per-dialogue rate -> problem mean -> overall mean."""
    by_prob_rate: dict[str, list[float]] = defaultdict(list)
    by_prob_eq: dict[str, list[float]] = defaultdict(list)
    n_zero_denom = 0
    n_zero_eq_denom = 0

    for rec in records:
        sid = str(rec.get("source_id", ""))
        ov = rec.get("tutor_prior_overlap")
        if not isinstance(ov, Mapping):
            ov = compute_dialogue_tutor_prior_overlap(
                str(rec.get("problem", "")),
                rec.get("messages") or [],
            )
        if bool(ov.get("zero_denom", int(ov.get("denominator_eligible_units", 0)) == 0)):
            n_zero_denom += 1
        if bool(ov.get("zero_eq_denom", int(ov.get("eligible_equations", 0)) == 0)):
            n_zero_eq_denom += 1
        by_prob_rate[sid].append(float(ov["tutor_prior_rate"]))
        by_prob_eq[sid].append(float(ov["equation_tutor_prior_rate"]))

    prob_means = {sid: sum(vs) / len(vs) for sid, vs in sorted(by_prob_rate.items()) if vs}
    prob_eq_means = {sid: sum(vs) / len(vs) for sid, vs in sorted(by_prob_eq.items()) if vs}
    n_probs = len(prob_means)

    overall_rate = (sum(prob_means.values()) / n_probs) if n_probs > 0 else 0.0
    overall_eq_rate = (sum(prob_eq_means.values()) / n_probs) if n_probs > 0 else 0.0

    return {
        "n_dialogues": len(records),
        "n_problems": n_probs,
        "n_zero_denom_dialogues": n_zero_denom,
        "n_zero_eq_denom_dialogues": n_zero_eq_denom,
        "tutor_prior_rate_mean": round(overall_rate, 6),
        "tutor_prior_rate_pct": round(overall_rate * 100.0, 2),
        "equation_tutor_prior_rate_mean": round(overall_eq_rate, 6),
        "equation_tutor_prior_rate_pct": round(overall_eq_rate * 100.0, 2),
        "per_problem_rates": prob_means,
        "per_problem_eq_rates": prob_eq_means,
    }


def paired_overlap_contrast(
    arm_a_summary: Mapping[str, Any],
    arm_b_summary: Mapping[str, Any],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
    pass_line_pp: float = ANTI_COPY_PASS_LINE_PP,
) -> dict[str, Any]:
    """Paired problem-level bootstrap for ``arm_a - arm_b`` tutor-prior overlap (in pp)."""
    map_a: Mapping[str, float] = arm_a_summary["per_problem_rates"]
    map_b: Mapping[str, float] = arm_b_summary["per_problem_rates"]
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    n = len(common)
    if n == 0:
        return {
            "n_paired_problems": 0,
            "point_pp": 0.0,
            "ci_low_pp": 0.0,
            "ci_high_pp": 0.0,
            "pass_line_pp": pass_line_pp,
            "passed": False,
        }
    diffs = [(float(map_a[sid]) - float(map_b[sid])) * 100.0 for sid in common]
    point = sum(diffs) / n
    rng = random.Random(int(seed))
    boots = [
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(int(n_bootstrap))
    ]
    boots.sort()
    ci_low = _percentile(boots, 2.5)
    ci_high = _percentile(boots, 97.5)

    # Also equation-only point difference
    eq_a: Mapping[str, float] = arm_a_summary.get("per_problem_eq_rates") or {}
    eq_b: Mapping[str, float] = arm_b_summary.get("per_problem_eq_rates") or {}
    common_eq = sorted(set(eq_a.keys()) & set(eq_b.keys()))
    eq_point = (
        sum((float(eq_a[sid]) - float(eq_b[sid])) * 100.0 for sid in common_eq) / len(common_eq)
        if common_eq
        else 0.0
    )

    return {
        "n_paired_problems": n,
        "point_pp": round(point, 2),
        "ci_low_pp": round(ci_low, 2),
        "ci_high_pp": round(ci_high, 2),
        "equation_point_pp": round(eq_point, 2),
        "pass_line_pp": float(pass_line_pp),
        "passed": bool(point <= float(pass_line_pp)),
    }
