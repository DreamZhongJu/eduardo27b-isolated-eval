"""Offline group-level reward variance, paired comparison, and reproducibility statistics."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from statistics import pvariance
from typing import Any, Mapping, Sequence

from .config import DEFAULT_TAU_GRID
from .persistence import LessonRecord


def population_sd(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return math.sqrt(pvariance(values))


def classify_spread(values: Sequence[float | None], tau: float, *, expected_n: int = 16) -> str:
    if len(values) != expected_n or any(v is None for v in values):
        return "incomplete"
    clean = [float(v) for v in values]  # type: ignore[arg-type]
    var = pvariance(clean)
    if var == 0.0:
        return "tie"
    if var <= tau * tau:
        return "small"
    return "distinct"


def _quantile(sorted_vals: Sequence[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def group_lessons(
    lessons: Sequence[LessonRecord],
) -> dict[tuple[str, int, int, str], list[LessonRecord]]:
    """Group by (run_id, step, prompt_slot, source_id) — separates cross-step & in-step repeats."""
    groups: dict[tuple[str, int, int, str], list[LessonRecord]] = defaultdict(list)
    for rec in lessons:
        if rec.record_status != "complete":
            continue
        gk = (rec.run_id, rec.step, rec.prompt_slot, rec.source_id)
        groups[gk].append(rec)
    for gk in groups:
        groups[gk].sort(key=lambda r: r.lesson_slot)
    return dict(groups)


def compute_original_distribution_table(
    lessons: Sequence[LessonRecord],
    *,
    taus: Sequence[float] = DEFAULT_TAU_GRID,
    group_size: int = 16,
) -> dict[str, Any]:
    """Compute coverage, original final-reward SD distribution, and measured-gain SD distribution."""
    total_records = len(lessons)
    complete_records = [r for r in lessons if r.record_status == "complete"]
    partial_records = total_records - len(complete_records)

    groups = group_lessons(complete_records)
    complete_groups: dict[tuple[str, int, int, str], list[LessonRecord]] = {}
    incomplete_group_keys: list[tuple[str, int, int, str]] = []
    for gk, recs in groups.items():
        slots = [r.lesson_slot for r in recs]
        if len(recs) == group_size and slots == list(range(group_size)):
            complete_groups[gk] = recs
        else:
            incomplete_group_keys.append(gk)

    reward_sds: list[float] = []
    gain_sds: list[float] = []
    all_gate_rejected = 0
    true_all_correct = 0
    true_all_wrong = 0
    efficiency_only_spread = 0
    skipped_gate_lessons = 0
    tech_failed_lessons = 0

    for gk, recs in complete_groups.items():
        scores = [float(r.online_score) for r in recs]
        r_sd = population_sd(scores)
        reward_sds.append(r_sd)

        for r in recs:
            if r.posttest_status == "skipped_gate":
                skipped_gate_lessons += 1
            elif r.posttest_status == "tech_failed":
                tech_failed_lessons += 1

        if all(r.posttest_status == "skipped_gate" for r in recs):
            all_gate_rejected += 1

        measured_posts = [r.reward_breakdown.get("measured_post_rate") for r in recs]
        measured_deltas = [r.reward_breakdown.get("measured_delta") for r in recs]
        if all(r.posttest_status == "complete" and d is not None for r, d in zip(recs, measured_deltas)):
            gain_sds.append(population_sd([float(d) for d in measured_deltas]))  # type: ignore[arg-type]
            if all(p == 1.0 for p in measured_posts):
                true_all_correct += 1
            if all(p == 0.0 for p in measured_posts):
                true_all_wrong += 1

        # Efficiency-only spread: identical gate_status & identical online_delta across all 16 lessons, yet reward SD > 0
        if (
            r_sd > 0.0
            and len({r.gate_status for r in recs}) == 1
            and len({r.reward_breakdown.get("online_delta") for r in recs}) == 1
        ):
            efficiency_only_spread += 1

    def _dist_summary(sds: Sequence[float]) -> dict[str, Any]:
        n = len(sds)
        s_sorted = sorted(sds)
        exact_tie = sum(1 for x in sds if x == 0.0)
        by_tau = {}
        for tau in taus:
            small = sum(1 for x in sds if 0.0 < x <= tau)
            le_tau = exact_tie + small
            by_tau[str(tau)] = {
                "zero_lt_sd_le_tau": small,
                "zero_lt_sd_le_tau_pct": (100.0 * small / n) if n else 0.0,
                "sd_le_tau": le_tau,
                "sd_le_tau_pct": (100.0 * le_tau / n) if n else 0.0,
            }
        return {
            "n_groups": n,
            "exact_tie_n": exact_tie,
            "exact_tie_pct": (100.0 * exact_tie / n) if n else 0.0,
            "by_tau": by_tau,
            "quantiles": {
                "min": _quantile(s_sorted, 0.0),
                "p25": _quantile(s_sorted, 0.25),
                "p50": _quantile(s_sorted, 0.50),
                "p75": _quantile(s_sorted, 0.75),
                "p90": _quantile(s_sorted, 0.90),
                "max": _quantile(s_sorted, 1.0),
            },
        }

    unique_sources = len({gk[3] for gk in complete_groups})
    return {
        "coverage": {
            "total_records": total_records,
            "complete_records": len(complete_records),
            "partial_records": partial_records,
            "complete_groups": len(complete_groups),
            "incomplete_groups": len(incomplete_group_keys),
            "unique_sources": unique_sources,
            "skipped_gate_lessons": skipped_gate_lessons,
            "tech_failed_lessons": tech_failed_lessons,
        },
        "special_groups": {
            "all_gate_rejected": all_gate_rejected,
            "true_all_correct": true_all_correct,
            "true_all_wrong": true_all_wrong,
            "efficiency_only_spread": efficiency_only_spread,
        },
        "final_reward_sd": _dist_summary(reward_sds),
        "measured_gain_sd": _dist_summary(gain_sds),
    }


def compute_paired_comparison(
    orig_groups: Mapping[str, Sequence[float]],
    new_groups: Mapping[str, Sequence[float]],
    *,
    tau: float = 0.01,
    n_bootstrap: int = 2000,
    seed: int = 42,
    group_size: int = 16,
) -> dict[str, Any]:
    """Paired comparison on identical source_id & identical classrooms under same total budget."""
    shared_ids = sorted(set(orig_groups) & set(new_groups))
    low_to_distinct = 0
    distinct_to_low = 0
    stay_low = 0
    stay_distinct = 0
    diffs: list[int] = []

    for sid in shared_ids:
        c_orig = classify_spread(orig_groups[sid], tau, expected_n=group_size)
        c_new = classify_spread(new_groups[sid], tau, expected_n=group_size)
        if c_orig == "incomplete" or c_new == "incomplete":
            continue
        low_orig = c_orig in ("tie", "small")
        low_new = c_new in ("tie", "small")
        if low_orig and not low_new:
            low_to_distinct += 1
            diffs.append(1)
        elif (not low_orig) and low_new:
            distinct_to_low += 1
            diffs.append(-1)
        elif low_orig and low_new:
            stay_low += 1
            diffs.append(0)
        else:
            stay_distinct += 1
            diffs.append(0)

    n = len(diffs)
    net_pp = (100.0 * sum(diffs) / n) if n else 0.0
    rng = random.Random(seed)
    boot_vals: list[float] = []
    if n > 0 and n_bootstrap > 0:
        for _ in range(n_bootstrap):
            s = sum(diffs[rng.randrange(n)] for _ in range(n))
            boot_vals.append(100.0 * s / n)
        boot_vals.sort()
        ci_low = _quantile(boot_vals, 0.025)
        ci_high = _quantile(boot_vals, 0.975)
    else:
        ci_low, ci_high = None, None

    return {
        "n_paired_groups": n,
        "tau": tau,
        "low_to_distinct": low_to_distinct,
        "distinct_to_low": distinct_to_low,
        "stay_low": stay_low,
        "stay_distinct": stay_distinct,
        "net_change_pp": net_pp,
        "bootstrap_95ci_pp": [ci_low, ci_high],
    }


def compute_pairwise_reproducibility(
    scores_a: Mapping[str, Sequence[float]],
    scores_b: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    """Pairwise ranking reproducibility across independent student re-scoring."""
    concordant = 0
    discordant = 0
    tie_either = 0
    total_pairs = 0
    for sid in sorted(set(scores_a) & set(scores_b)):
        va = scores_a[sid]
        vb = scores_b[sid]
        if len(va) != len(vb):
            raise ValueError(f"Length mismatch for {sid}: {len(va)} vs {len(vb)}")
        m = len(va)
        for i in range(m):
            for j in range(i + 1, m):
                total_pairs += 1
                da = va[i] - va[j]
                db = vb[i] - vb[j]
                if da == 0.0 or db == 0.0:
                    tie_either += 1
                elif (da > 0.0 and db > 0.0) or (da < 0.0 and db < 0.0):
                    concordant += 1
                else:
                    discordant += 1
    non_tie = concordant + discordant
    return {
        "total_pairs": total_pairs,
        "concordant": concordant,
        "discordant": discordant,
        "tie_either": tie_either,
        "concordance_rate_non_tie": (concordant / non_tie) if non_tie else None,
        "tie_rate": (tie_either / total_pairs) if total_pairs else None,
    }
