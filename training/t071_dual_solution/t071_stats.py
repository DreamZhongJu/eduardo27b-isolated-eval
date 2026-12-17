"""T-071 statistics: 6-cell cross-calibration main metric M, G+, G-, bootstrap & sensitivity.

Pure stdlib.  Joins scored draw records with ``private_key`` by ``row_id`` only
during offline analysis.  Computes all metrics within each family first, then
averages equally across families, with family-level paired bootstrap (seed 42,
10,000 draws).
"""
from __future__ import annotations

import math
import random
from typing import Any, Mapping, Optional, Sequence

from training.t071_dual_solution.t071_core import (
    ATTEMPTS_PER_ROW,
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    HOMEWORKS,
    LESSONS,
)

TEMPLATE_GROUPS = {
    "counting_combinatorics": ("P01", "P02", "P03", "P10", "P11", "P23"),
    "number_theory_mod": ("P07", "P12", "P13", "P14", "P21"),
    "algebra_poly_log_rec": ("P04", "P05", "P06", "P16", "P17", "P20", "P22", "P24"),
    "geometry_vectors_rate": ("P08", "P09", "P15", "P18", "P19"),
}

RISK_FLAG_SUBSETS = {
    "blind_unanimous_22": (
        "P01", "P02", "P03", "P04", "P05", "P06", "P07", "P09", "P10", "P11", "P12",
        "P13", "P15", "P16", "P17", "P18", "P19", "P20", "P21", "P22", "P23", "P24",
    ),
    "exclude_weak_separation": ("P14", "P21"),
    "exclude_ceiling_or_cue": ("P05", "P09", "P13", "P17", "P23"),
    "clean_core_only": (
        "P01", "P02", "P03", "P04", "P06", "P07", "P08", "P10", "P11", "P12",
        "P15", "P16", "P18", "P19", "P20", "P22", "P24",
    ),
}

REGISTERED_M_REPLICATION_THRESHOLD = 0.02
CEILING_FLOOR_LO = 0.10
CEILING_FLOOR_HI = 0.90

BLIND_METHOD_LABELS = ("X", "Y", "both", "other", "unclear")
MAPPED_METHOD_LABELS = ("A", "B", "mixed", "other", "unclear")


class StatsValidationError(ValueError):
    """Raised on duplicate, missing, or invalid records."""


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def _mean(vals: Sequence[float]) -> float:
    if not vals:
        raise StatsValidationError("cannot take mean of empty sequence")
    return float(sum(vals) / len(vals))


def bootstrap_mean(
    values: Mapping[str, float],
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Paired family-level bootstrap (matches T-063/T-064 linear-interpolated percentiles)."""
    ids = sorted(values)
    if not ids:
        return {
            "mean": None,
            "ci_lo": None,
            "ci_hi": None,
            "half_width": None,
            "n_families": 0,
            "draws": int(draws),
        }
    k = len(ids)
    rng = random.Random(int(seed))
    boot: list[float] = []
    for _ in range(int(draws)):
        sampled = rng.choices(ids, k=k)
        boot.append(sum(values[i] for i in sampled) / k)
    boot.sort()
    lo = _percentile(boot, 0.025)
    hi = _percentile(boot, 0.975)
    return {
        "mean": float(sum(values[i] for i in ids) / k),
        "ci_lo": lo,
        "ci_hi": hi,
        "half_width": (hi - lo) / 2.0,
        "n_families": k,
        "draws": int(draws),
    }


def compute_family_cells(
    records: Sequence[Mapping[str, Any]],
    private_key: Sequence[Mapping[str, Any]],
    *,
    expected_attempts_per_row: Optional[int] = ATTEMPTS_PER_ROW,
    allow_incomplete: bool = False,
) -> dict[str, dict[str, Any]]:
    """Aggregate raw draw records into per-family 6-cell accuracy & interaction metrics."""
    key_by_id: dict[str, Mapping[str, Any]] = {}
    families_set: set[str] = set()
    for row in private_key:
        rid = str(row["row_id"])
        if rid in key_by_id:
            raise StatsValidationError(f"duplicate row_id in private_key: {rid}")
        key_by_id[rid] = row
        families_set.add(str(row["family"]))

    seen_attempts: set[tuple[str, int]] = set()
    buckets: dict[str, dict[tuple[str, str], list[int]]] = {
        fam: {(les, hw): [] for les in LESSONS for hw in HOMEWORKS}
        for fam in families_set
    }

    for rec in records:
        rid = str(rec.get("row_id") or "")
        if rid not in key_by_id:
            raise StatsValidationError(f"unknown row_id in records: {rid!r}")
        if "attempt_idx" not in rec:
            raise StatsValidationError(f"missing attempt_idx for row_id={rid}")
        att = int(rec["attempt_idx"])
        dup_key = (rid, att)
        if dup_key in seen_attempts:
            raise StatsValidationError(f"duplicate (row_id, attempt_idx): {dup_key}")
        seen_attempts.add(dup_key)

        if bool(rec.get("technical_failure")):
            if not allow_incomplete:
                raise StatsValidationError(f"technical_failure present for {dup_key}")
            continue
        corr = rec.get("correct")
        if corr not in (0, 1) or isinstance(corr, bool):
            raise StatsValidationError(
                f"invalid correct value {corr!r} for {dup_key} (must be int 0 or 1)"
            )
        kinfo = key_by_id[rid]
        buckets[str(kinfo["family"])][(str(kinfo["lesson"]), str(kinfo["homework"]))].append(
            int(corr)
        )

    out: dict[str, dict[str, Any]] = {}
    for fam in sorted(families_set):
        cells: dict[str, float] = {}
        counts: dict[str, int] = {}
        for les in LESSONS:
            for hw in HOMEWORKS:
                vals = buckets[fam][(les, hw)]
                if not vals:
                    raise StatsValidationError(f"missing cell ({fam}, {les}, {hw})")
                if expected_attempts_per_row is not None and not allow_incomplete:
                    if len(vals) != int(expected_attempts_per_row):
                        raise StatsValidationError(
                            f"cell ({fam}, {les}, {hw}) has {len(vals)} attempts, "
                            f"expected {expected_attempts_per_row}"
                        )
                cname = f"p_{les}_{hw}"
                cells[cname] = _mean([float(v) for v in vals])
                counts[cname] = len(vals)

        d_A = cells["p_A_A"] - cells["p_B_A"]
        d_B = cells["p_B_B"] - cells["p_A_B"]
        M = 0.5 * (d_A + d_B)
        G_plus = 0.5 * ((cells["p_A_A"] - cells["p_0_A"]) + (cells["p_B_B"] - cells["p_0_B"]))
        G_minus = 0.5 * ((cells["p_B_A"] - cells["p_0_A"]) + (cells["p_A_B"] - cells["p_0_B"]))
        if abs(M - (G_plus - G_minus)) > 1e-12:
            raise AssertionError(f"identity M == G+ - G- failed for {fam}")

        out[fam] = {
            **cells,
            "counts": counts,
            "d_A": d_A,
            "d_B": d_B,
            "M": M,
            "G_plus": G_plus,
            "G_minus": G_minus,
            "gain_AA": cells["p_A_A"] - cells["p_0_A"],
            "gain_BA": cells["p_B_A"] - cells["p_0_A"],
            "gain_BB": cells["p_B_B"] - cells["p_0_B"],
            "gain_AB": cells["p_A_B"] - cells["p_0_B"],
        }
    return out


def family_direction_counts(family_metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    tol = 1e-12
    counts = {
        "both_positive": 0,
        "only_A_positive": 0,
        "only_B_positive": 0,
        "both_negative": 0,
        "both_zero": 0,
        "other_with_zero": 0,
    }
    for m in family_metrics.values():
        da = float(m["d_A"])
        db = float(m["d_B"])
        pa, na = da > tol, da < -tol
        pb, nb = db > tol, db < -tol
        if pa and pb:
            counts["both_positive"] += 1
        elif pa and not pb and not nb:
            counts["only_A_positive"] += 1
        elif pb and not pa and not na:
            counts["only_B_positive"] += 1
        elif pa and nb:
            counts["only_A_positive"] += 1
        elif pb and na:
            counts["only_B_positive"] += 1
        elif na and nb:
            counts["both_negative"] += 1
        elif not pa and not na and not pb and not nb:
            counts["both_zero"] += 1
        else:
            counts["other_with_zero"] += 1
    return counts


def leave_one_out_sensitivity(
    family_metrics: Mapping[str, Mapping[str, Any]],
    metric_keys: Sequence[str] = ("M", "d_A", "d_B", "G_plus", "G_minus"),
) -> dict[str, Any]:
    fams = sorted(family_metrics)
    if len(fams) < 2:
        return {}
    out: dict[str, Any] = {}
    for key in metric_keys:
        loo = {}
        for dropped in fams:
            vals = [float(family_metrics[f][key]) for f in fams if f != dropped]
            loo[dropped] = _mean(vals)
        min_fam = min(loo, key=lambda k: loo[k])
        max_fam = max(loo, key=lambda k: loo[k])
        out[key] = {
            "min": loo[min_fam],
            "min_dropped": min_fam,
            "max": loo[max_fam],
            "max_dropped": max_fam,
            "span": loo[max_fam] - loo[min_fam],
        }
    return out


def classify_calibration_outcome(
    *,
    M_mean: float,
    d_A_mean: float,
    d_B_mean: float,
    G_plus_mean: float,
    G_minus_mean: float,
    gain_AA_mean: float,
    gain_BB_mean: float,
) -> dict[str, Any]:
    """Explicit guardrail separating positive bidirectional transfer from mismatch harm."""
    tol = 1e-12
    both_dir_pos = (d_A_mean > tol) and (d_B_mean > tol)
    matched_beats_baseline = (G_plus_mean > tol) and (gain_AA_mean > tol) and (gain_BB_mean > tol)
    mismatch_harm = G_minus_mean < -tol

    if (M_mean > tol) and (G_plus_mean <= tol) and mismatch_harm:
        pattern = "mismatch_harm_only"
    elif both_dir_pos and matched_beats_baseline:
        pattern = "bidirectional_positive_transfer"
    elif abs(M_mean) <= tol and (abs(d_A_mean) > tol or abs(d_B_mean) > tol):
        pattern = "same_lesson_dominance"
    elif abs(M_mean) <= tol:
        pattern = "null_or_tied"
    elif (d_A_mean > tol and d_B_mean <= tol) or (d_B_mean > tol and d_A_mean <= tol):
        if matched_beats_baseline or (G_plus_mean > tol):
            pattern = "unilateral_positive_effect"
        elif mismatch_harm:
            pattern = "unilateral_mismatch_harm"
        else:
            pattern = "unilateral_mixed"
    else:
        pattern = "negative_or_reversed"

    return {
        "pattern": pattern,
        "net_positive_transfer": bool(both_dir_pos and matched_beats_baseline),
        "mismatch_harm_only": bool(pattern == "mismatch_harm_only"),
    }


def evaluate_registered_verdict(
    *,
    M_mean: float,
    d_A_mean: float,
    d_B_mean: float,
    threshold: float = REGISTERED_M_REPLICATION_THRESHOLD,
) -> dict[str, Any]:
    """Pre-registered v2 card readout rule (all 24 families, primary verdict).

    - M >= +0.02 (+2 pp) and both d_A > 0 and d_B > 0 -> open_independent_replication
    - M <= 0 -> negative_stop_line (stop static-direction prediction line)
    - otherwise -> descriptive_user_decision
    """
    tol = 1e-12
    both_positive = (float(d_A_mean) > tol) and (float(d_B_mean) > tol)
    if float(M_mean) >= float(threshold) - tol and both_positive:
        verdict = "open_independent_replication"
    elif float(M_mean) <= tol:
        verdict = "negative_stop_line"
    else:
        verdict = "descriptive_user_decision"
    return {
        "verdict": verdict,
        "threshold": float(threshold),
        "both_directions_positive": bool(both_positive),
    }


def ceiling_floor_subset(
    family_metrics: Mapping[str, Mapping[str, Any]],
    *,
    lo: float = CEILING_FLOOR_LO,
    hi: float = CEILING_FLOOR_HI,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Secondary pre-registered subset: families with 0.1 <= (p_0_A + p_0_B)/2 <= 0.9.

    Uses only no-teaching baseline scores, independent of A/B lesson outcomes.
    """
    tol = 1e-12
    kept = [
        f
        for f in sorted(family_metrics)
        if (float(lo) - tol) <= 0.5 * (float(family_metrics[f]["p_0_A"]) + float(family_metrics[f]["p_0_B"])) <= (float(hi) + tol)
    ]
    if not kept:
        return {
            "n_families": 0,
            "families": [],
            "lo": float(lo),
            "hi": float(hi),
            "metrics": {},
            "direction_counts": {},
            "classification": None,
        }
    scalar_names = (
        "M", "d_A", "d_B", "G_plus", "G_minus",
        "p_A_A", "p_B_A", "p_A_B", "p_B_B", "p_0_A", "p_0_B",
        "gain_AA", "gain_BA", "gain_BB", "gain_AB",
    )
    boot = {
        name: bootstrap_mean(
            {f: float(family_metrics[f][name]) for f in kept},
            seed=seed,
            draws=draws,
        )
        for name in scalar_names
    }
    sub_metrics = {f: family_metrics[f] for f in kept}
    cls = classify_calibration_outcome(
        M_mean=float(boot["M"]["mean"]),
        d_A_mean=float(boot["d_A"]["mean"]),
        d_B_mean=float(boot["d_B"]["mean"]),
        G_plus_mean=float(boot["G_plus"]["mean"]),
        G_minus_mean=float(boot["G_minus"]["mean"]),
        gain_AA_mean=float(boot["gain_AA"]["mean"]),
        gain_BB_mean=float(boot["gain_BB"]["mean"]),
    )
    return {
        "n_families": len(kept),
        "families": kept,
        "lo": float(lo),
        "hi": float(hi),
        "metrics": boot,
        "direction_counts": family_direction_counts(sub_metrics),
        "classification": cls,
    }


def summarize_from_family_metrics(
    family_metrics: Mapping[str, Mapping[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Build full statistical summary from per-family 6-cell metrics."""
    fams = sorted(family_metrics)
    scalar_names = (
        "M", "d_A", "d_B", "G_plus", "G_minus",
        "p_A_A", "p_B_A", "p_A_B", "p_B_B", "p_0_A", "p_0_B",
        "gain_AA", "gain_BA", "gain_BB", "gain_AB",
    )
    boot_stats = {
        name: bootstrap_mean(
            {f: float(family_metrics[f][name]) for f in fams},
            seed=seed,
            draws=draws,
        )
        for name in scalar_names
    }

    # Check group-level sensitivity only for families present.
    template_sensitivity: dict[str, Any] = {}
    for gname, members in TEMPLATE_GROUPS.items():
        present = [f for f in members if f in family_metrics]
        if present:
            template_sensitivity[gname] = {
                "n_families": len(present),
                "M_mean": _mean([float(family_metrics[f]["M"]) for f in present]),
                "G_plus_mean": _mean([float(family_metrics[f]["G_plus"]) for f in present]),
                "G_minus_mean": _mean([float(family_metrics[f]["G_minus"]) for f in present]),
            }

    risk_sensitivity: dict[str, Any] = {}
    for sname, subset in RISK_FLAG_SUBSETS.items():
        if sname.startswith("exclude_"):
            kept = [f for f in fams if f not in subset]
        else:
            kept = [f for f in fams if f in subset]
        if kept:
            risk_sensitivity[sname] = {
                "n_families": len(kept),
                "M": bootstrap_mean(
                    {f: float(family_metrics[f]["M"]) for f in kept},
                    seed=seed,
                    draws=draws,
                ),
                "G_plus": bootstrap_mean(
                    {f: float(family_metrics[f]["G_plus"]) for f in kept},
                    seed=seed,
                    draws=draws,
                ),
                "G_minus": bootstrap_mean(
                    {f: float(family_metrics[f]["G_minus"]) for f in kept},
                    seed=seed,
                    draws=draws,
                ),
            }

    cls = classify_calibration_outcome(
        M_mean=float(boot_stats["M"]["mean"]),
        d_A_mean=float(boot_stats["d_A"]["mean"]),
        d_B_mean=float(boot_stats["d_B"]["mean"]),
        G_plus_mean=float(boot_stats["G_plus"]["mean"]),
        G_minus_mean=float(boot_stats["G_minus"]["mean"]),
        gain_AA_mean=float(boot_stats["gain_AA"]["mean"]),
        gain_BB_mean=float(boot_stats["gain_BB"]["mean"]),
    )
    reg = evaluate_registered_verdict(
        M_mean=float(boot_stats["M"]["mean"]),
        d_A_mean=float(boot_stats["d_A"]["mean"]),
        d_B_mean=float(boot_stats["d_B"]["mean"]),
    )
    cf_sub = ceiling_floor_subset(family_metrics, seed=seed, draws=draws)

    return {
        "n_families": len(fams),
        "bootstrap_seed": int(seed),
        "bootstrap_draws": int(draws),
        "metrics": boot_stats,
        "direction_counts": family_direction_counts(family_metrics),
        "leave_one_out": leave_one_out_sensitivity(family_metrics),
        "template_group_means": template_sensitivity,
        "risk_subset_sensitivity": risk_sensitivity,
        "ceiling_floor_subset": cf_sub,
        "classification": cls,
        "registered_verdict": reg,
        "per_family": {
            f: {
                "p_A_A": family_metrics[f]["p_A_A"],
                "p_B_A": family_metrics[f]["p_B_A"],
                "p_A_B": family_metrics[f]["p_A_B"],
                "p_B_B": family_metrics[f]["p_B_B"],
                "p_0_A": family_metrics[f]["p_0_A"],
                "p_0_B": family_metrics[f]["p_0_B"],
                "d_A": family_metrics[f]["d_A"],
                "d_B": family_metrics[f]["d_B"],
                "M": family_metrics[f]["M"],
                "G_plus": family_metrics[f]["G_plus"],
                "G_minus": family_metrics[f]["G_minus"],
            }
            for f in fams
        },
    }


def compute_summary(
    records: Sequence[Mapping[str, Any]],
    private_key: Sequence[Mapping[str, Any]],
    *,
    expected_attempts_per_row: Optional[int] = ATTEMPTS_PER_ROW,
    allow_incomplete: bool = False,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    fam_metrics = compute_family_cells(
        records,
        private_key,
        expected_attempts_per_row=expected_attempts_per_row,
        allow_incomplete=allow_incomplete,
    )
    return summarize_from_family_metrics(fam_metrics, seed=seed, draws=draws)


def summarize_blind_method_usage(
    annotations: Sequence[Mapping[str, Any]],
    private_key: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Unblind X/Y/both/other/unclear method labels to A/B/mixed/other/unclear by cell."""
    key_by_id = {str(r["row_id"]): r for r in private_key}
    cells: dict[str, dict[str, int]] = {
        f"{les}_{hw}": {lbl: 0 for lbl in MAPPED_METHOD_LABELS}
        for les in LESSONS
        for hw in HOMEWORKS
    }
    for ann in annotations:
        rid = str(ann["row_id"])
        if rid not in key_by_id:
            raise StatsValidationError(f"unknown row_id in method annotation: {rid}")
        raw_lbl = str(ann["blind_label"])
        if raw_lbl not in BLIND_METHOD_LABELS:
            raise StatsValidationError(f"invalid blind_label {raw_lbl!r}")
        x_is = str(ann["X_is"])
        if x_is not in ("A", "B"):
            raise StatsValidationError(f"invalid X_is {x_is!r}")
        if raw_lbl == "X":
            mapped = x_is
        elif raw_lbl == "Y":
            mapped = "B" if x_is == "A" else "A"
        elif raw_lbl == "both":
            mapped = "mixed"
        else:
            mapped = raw_lbl
        k = key_by_id[rid]
        cell = f"{k['lesson']}_{k['homework']}"
        cells[cell][mapped] += 1
    return cells
