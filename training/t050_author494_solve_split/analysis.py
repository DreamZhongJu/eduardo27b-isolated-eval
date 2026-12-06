"""Statistical analysis & problem-level bootstrap for T-050 (CPU-only).

All bootstrap CIs use 10,000 problem-level cluster draws with seed=42.
Zero raw text is ever inspected, stored, or emitted.
"""
from __future__ import annotations

import math
import random
import statistics
from typing import Any, Mapping, Optional, Sequence

import numpy as np


MODEL_ORDER: tuple[str, ...] = ("repro_a", "eduardo_27b", "route_a", "route_a2")

MODEL_PAIRS: tuple[tuple[str, str], ...] = (
    ("eduardo_27b", "repro_a"),
    ("route_a", "repro_a"),
    ("route_a2", "repro_a"),
    ("route_a2", "route_a"),
    ("eduardo_27b", "route_a"),
    ("eduardo_27b", "route_a2"),
)

TERTILE_LOW_MAX: float = 0.0625
TERTILE_MID_MAX: float = 0.3125

CONTEXT_FEATURES: tuple[str, ...] = (
    "tokens_before_correct",
    "tokens_after_correct",
    "student_turns",
)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def bootstrap_mean_ci(
    vals: Sequence[float],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Bootstrap mean and 95% percentile CI (resampling items with replacement)."""
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None}
    point = float(sum(vals) / n)
    if n == 1:
        return {"n": 1, "mean": point, "ci_lo": point, "ci_hi": point}
    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(draws):
        sample = rng.choices(vals, k=n)
        boot.append(sum(sample) / n)
    boot.sort()
    return {
        "n": n,
        "mean": point,
        "ci_lo": float(_percentile(boot, 0.025)),
        "ci_hi": float(_percentile(boot, 0.975)),
    }


def bootstrap_paired_diff_ci(
    target_vals: Sequence[float],
    base_vals: Sequence[float],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Paired bootstrap of (target - base) over matched problem units."""
    n = len(target_vals)
    if n != len(base_vals):
        raise ValueError(f"Mismatched paired lengths: {n} vs {len(base_vals)}")
    if n == 0:
        return {
            "n": 0,
            "target_mean": None,
            "base_mean": None,
            "diff": None,
            "ci_lo": None,
            "ci_hi": None,
            "p_gt_0": None,
        }
    diffs = [float(a) - float(b) for a, b in zip(target_vals, base_vals)]
    t_mean = float(sum(target_vals) / n)
    b_mean = float(sum(base_vals) / n)
    d_mean = float(sum(diffs) / n)
    if n == 1:
        return {
            "n": 1,
            "target_mean": t_mean,
            "base_mean": b_mean,
            "diff": d_mean,
            "ci_lo": d_mean,
            "ci_hi": d_mean,
            "p_gt_0": 1.0 if d_mean > 0 else 0.0,
        }
    rng = random.Random(seed)
    boot: list[float] = []
    gt_zero = 0
    for _ in range(draws):
        sample = rng.choices(diffs, k=n)
        m = sum(sample) / n
        boot.append(m)
        if m > 0.0:
            gt_zero += 1
    boot.sort()
    return {
        "n": n,
        "target_mean": t_mean,
        "base_mean": b_mean,
        "diff": d_mean,
        "ci_lo": float(_percentile(boot, 0.025)),
        "ci_hi": float(_percentile(boot, 0.975)),
        "p_gt_0": float(gt_zero / draws),
    }


def bootstrap_two_group_diff_ci(
    vals: Sequence[float],
    flags: Sequence[bool],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Problem-level bootstrap of mean(flag=True) - mean(flag=False) across N problems."""
    n = len(vals)
    if n != len(flags):
        raise ValueError("vals and flags length mismatch")
    true_vals = [float(v) for v, fl in zip(vals, flags) if fl]
    false_vals = [float(v) for v, fl in zip(vals, flags) if not fl]
    if not true_vals or not false_vals:
        return {
            "n_true": len(true_vals),
            "n_false": len(false_vals),
            "diff": None,
            "ci_lo": None,
            "ci_hi": None,
        }
    point = float((sum(true_vals) / len(true_vals)) - (sum(false_vals) / len(false_vals)))
    rng = random.Random(seed)
    boot: list[float] = []
    indices = list(range(n))
    for _ in range(draws):
        chosen = rng.choices(indices, k=n)
        t_sum = 0.0
        t_cnt = 0
        f_sum = 0.0
        f_cnt = 0
        for idx in chosen:
            if flags[idx]:
                t_sum += float(vals[idx])
                t_cnt += 1
            else:
                f_sum += float(vals[idx])
                f_cnt += 1
        if t_cnt > 0 and f_cnt > 0:
            boot.append((t_sum / t_cnt) - (f_sum / f_cnt))
    if not boot:
        return {
            "n_true": len(true_vals),
            "n_false": len(false_vals),
            "diff": point,
            "ci_lo": None,
            "ci_hi": None,
        }
    boot.sort()
    return {
        "n_true": len(true_vals),
        "n_false": len(false_vals),
        "diff": point,
        "ci_lo": float(_percentile(boot, 0.025)),
        "ci_hi": float(_percentile(boot, 0.975)),
    }


def _summarize_group_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    total_n: int,
    seed: int,
    draws: int,
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "share": 0.0,
            "delta_transfer": {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None},
            "delta_same": {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None},
            "raw_transfer": {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None},
            "raw_same": {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None},
            "delta_transfer_gated": {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None},
            "delta_same_gated": {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None},
            "raw_transfer_gated": {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None},
            "pre_transfer_mean": None,
            "post_transfer_mean": None,
            "pre_same_mean": None,
            "post_same_mean": None,
            "hit_cap_rate": None,
            "eoc_rate": None,
            "max_turns_rate": None,
            "leak_rate": None,
            "teaching_reject_rate": None,
        }
    return {
        "n": n,
        "share": float(n / total_n) if total_n > 0 else 0.0,
        "delta_transfer": bootstrap_mean_ci([float(r["delta_transfer"]) for r in rows], seed=seed, draws=draws),
        "delta_same": bootstrap_mean_ci([float(r["delta_same"]) for r in rows], seed=seed, draws=draws),
        "raw_transfer": bootstrap_mean_ci([float(r["raw_transfer"]) for r in rows], seed=seed, draws=draws),
        "raw_same": bootstrap_mean_ci([float(r["raw_same"]) for r in rows], seed=seed, draws=draws),
        "delta_transfer_gated": bootstrap_mean_ci([float(r["delta_transfer_gated"]) for r in rows], seed=seed, draws=draws),
        "delta_same_gated": bootstrap_mean_ci([float(r["delta_same_gated"]) for r in rows], seed=seed, draws=draws),
        "raw_transfer_gated": bootstrap_mean_ci([float(r["raw_transfer_gated"]) for r in rows], seed=seed, draws=draws),
        "pre_transfer_mean": float(statistics.fmean(float(r["pre_transfer"]) for r in rows)),
        "post_transfer_mean": float(statistics.fmean(float(r["post_transfer"]) for r in rows)),
        "pre_same_mean": float(statistics.fmean(float(r["pre_same"]) for r in rows)),
        "post_same_mean": float(statistics.fmean(float(r["post_same"]) for r in rows)),
        "hit_cap_rate": float(statistics.fmean(1.0 if r["hit_cap"] else 0.0 for r in rows)),
        "eoc_rate": float(statistics.fmean(1.0 if r["end_reason"] == "end_of_conversation" else 0.0 for r in rows)),
        "max_turns_rate": float(statistics.fmean(1.0 if r["end_reason"] == "max_teacher_turns" else 0.0 for r in rows)),
        "leak_rate": float(statistics.fmean(float(r["leaked"]) for r in rows)),
        "teaching_reject_rate": float(statistics.fmean(float(r["teaching_rejected"]) for r in rows)),
    }


def compute_table1_single_model_splits(
    rows_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    model_order: Sequence[str] = MODEL_ORDER,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Table 1: each model split by ever_solved and final_turn_correct."""
    out: dict[str, Any] = {}
    for mk in model_order:
        if mk not in rows_by_model:
            continue
        rows = sorted(rows_by_model[mk], key=lambda r: int(r["row_index"]))
        total_n = len(rows)
        model_block: dict[str, Any] = {
            "total_n": total_n,
            "overall": _summarize_group_metrics(rows, total_n=total_n, seed=seed, draws=draws),
        }
        for split_key in ("ever_solved", "final_turn_correct"):
            solved_rows = [r for r in rows if bool(r[split_key])]
            unsolved_rows = [r for r in rows if not bool(r[split_key])]
            flags = [bool(r[split_key]) for r in rows]
            diff_block = {
                "delta_transfer": bootstrap_two_group_diff_ci(
                    [float(r["delta_transfer"]) for r in rows], flags, seed=seed, draws=draws
                ),
                "delta_same": bootstrap_two_group_diff_ci(
                    [float(r["delta_same"]) for r in rows], flags, seed=seed, draws=draws
                ),
                "raw_transfer": bootstrap_two_group_diff_ci(
                    [float(r["raw_transfer"]) for r in rows], flags, seed=seed, draws=draws
                ),
                "raw_same": bootstrap_two_group_diff_ci(
                    [float(r["raw_same"]) for r in rows], flags, seed=seed, draws=draws
                ),
                "delta_transfer_gated": bootstrap_two_group_diff_ci(
                    [float(r["delta_transfer_gated"]) for r in rows], flags, seed=seed, draws=draws
                ),
                "raw_transfer_gated": bootstrap_two_group_diff_ci(
                    [float(r["raw_transfer_gated"]) for r in rows], flags, seed=seed, draws=draws
                ),
                "pre_transfer_diff": bootstrap_two_group_diff_ci(
                    [float(r["pre_transfer"]) for r in rows], flags, seed=seed, draws=draws
                ),
            }
            model_block[split_key] = {
                "solved": _summarize_group_metrics(solved_rows, total_n=total_n, seed=seed, draws=draws),
                "unsolved": _summarize_group_metrics(unsolved_rows, total_n=total_n, seed=seed, draws=draws),
                "diff_solved_minus_unsolved": diff_block,
            }
        out[mk] = model_block
    return out


def _paired_subset_stats(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    total_n: int,
    seed: int,
    draws: int,
) -> dict[str, Any]:
    n = len(rows_a)
    return {
        "n_problems": n,
        "share_of_total": float(n / total_n) if total_n > 0 else 0.0,
        "delta_transfer": bootstrap_paired_diff_ci(
            [float(r["delta_transfer"]) for r in rows_a],
            [float(r["delta_transfer"]) for r in rows_b],
            seed=seed,
            draws=draws,
        ),
        "raw_transfer": bootstrap_paired_diff_ci(
            [float(r["raw_transfer"]) for r in rows_a],
            [float(r["raw_transfer"]) for r in rows_b],
            seed=seed,
            draws=draws,
        ),
        "delta_same": bootstrap_paired_diff_ci(
            [float(r["delta_same"]) for r in rows_a],
            [float(r["delta_same"]) for r in rows_b],
            seed=seed,
            draws=draws,
        ),
        "delta_transfer_gated": bootstrap_paired_diff_ci(
            [float(r["delta_transfer_gated"]) for r in rows_a],
            [float(r["delta_transfer_gated"]) for r in rows_b],
            seed=seed,
            draws=draws,
        ),
        "raw_transfer_gated": bootstrap_paired_diff_ci(
            [float(r["raw_transfer_gated"]) for r in rows_a],
            [float(r["raw_transfer_gated"]) for r in rows_b],
            seed=seed,
            draws=draws,
        ),
    }


def compute_table2_pairwise_comparisons(
    rows_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    pairs: Sequence[tuple[str, str]] = MODEL_PAIRS,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Table 2: pairwise problem-matched comparisons across (a) all, (b) both_solved, (c) both_solved_no_cap, (d) discordant."""
    indexed: dict[str, dict[int, Mapping[str, Any]]] = {
        mk: {int(r["row_index"]): r for r in rows}
        for mk, rows in rows_by_model.items()
    }
    out: dict[str, Any] = {}
    for target, base in pairs:
        if target not in indexed or base not in indexed:
            continue
        map_a = indexed[target]
        map_b = indexed[base]
        common_ids = sorted(set(map_a.keys()) & set(map_b.keys()))
        total_n = len(common_ids)

        subsets: dict[str, list[int]] = {
            "all": common_ids,
            "both_ever_solved": [
                i for i in common_ids if bool(map_a[i]["ever_solved"]) and bool(map_b[i]["ever_solved"])
            ],
            "both_ever_solved_no_cap": [
                i
                for i in common_ids
                if bool(map_a[i]["ever_solved"])
                and bool(map_b[i]["ever_solved"])
                and not bool(map_a[i]["hit_cap"])
                and not bool(map_b[i]["hit_cap"])
            ],
            "only_target_solved": [
                i for i in common_ids if bool(map_a[i]["ever_solved"]) and not bool(map_b[i]["ever_solved"])
            ],
            "only_base_solved": [
                i for i in common_ids if not bool(map_a[i]["ever_solved"]) and bool(map_b[i]["ever_solved"])
            ],
            "discordant_any": [
                i for i in common_ids if bool(map_a[i]["ever_solved"]) != bool(map_b[i]["ever_solved"])
            ],
        }

        pair_key = f"{target}_minus_{base}"
        out[pair_key] = {
            "target": target,
            "base": base,
            "total_n": total_n,
            "subsets": {
                sname: _paired_subset_stats(
                    [map_a[i] for i in idxs],
                    [map_b[i] for i in idxs],
                    total_n=total_n,
                    seed=seed,
                    draws=draws,
                )
                for sname, idxs in subsets.items()
            },
        }
    return out


def assign_pre_transfer_tier(pre_transfer: float) -> str:
    """Assign T-040 pre_transfer tertile ('low' <= 0.0625, 'mid' <= 0.3125, 'high' > 0.3125)."""
    if pre_transfer <= TERTILE_LOW_MAX + 1e-12:
        return "low"
    if pre_transfer <= TERTILE_MID_MAX + 1e-12:
        return "mid"
    return "high"


def compute_table3_pretest_tertiles(
    rows_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    model_order: Sequence[str] = MODEL_ORDER,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Table 3: pre_transfer tertile (low/mid/high) x ever_solved (True/False) across models."""
    active_models = [mk for mk in model_order if mk in rows_by_model]
    if not active_models:
        return {}

    ref_rows = sorted(rows_by_model[active_models[0]], key=lambda r: int(r["row_index"]))
    pre_vals = [float(r["pre_transfer"]) for r in ref_rows]
    emp_q1, emp_q2 = (
        (float(x) for x in np.quantile(np.array(pre_vals, dtype=np.float64), [1.0 / 3.0, 2.0 / 3.0]))
        if pre_vals
        else (TERTILE_LOW_MAX, TERTILE_MID_MAX)
    )

    tier_order = ("low", "mid", "high")
    tiers_out: dict[str, Any] = {}
    for tier in tier_order:
        tier_block: dict[str, Any] = {"models": {}, "cross_model_spread": {}}
        tier_n_ref = sum(1 for r in ref_rows if assign_pre_transfer_tier(float(r["pre_transfer"])) == tier)
        tier_block["n_problems"] = tier_n_ref
        tier_block["pre_transfer_mean"] = (
            float(
                statistics.fmean(
                    float(r["pre_transfer"])
                    for r in ref_rows
                    if assign_pre_transfer_tier(float(r["pre_transfer"])) == tier
                )
            )
            if tier_n_ref > 0
            else None
        )

        for mk in active_models:
            t_rows = [
                r
                for r in rows_by_model[mk]
                if assign_pre_transfer_tier(float(r["pre_transfer"])) == tier
            ]
            solved_rows = [r for r in t_rows if bool(r["ever_solved"])]
            unsolved_rows = [r for r in t_rows if not bool(r["ever_solved"])]
            tier_block["models"][mk] = {
                "all_in_tier": _summarize_group_metrics(t_rows, total_n=len(t_rows), seed=seed, draws=draws),
                "ever_solved_true": _summarize_group_metrics(solved_rows, total_n=len(t_rows), seed=seed, draws=draws),
                "ever_solved_false": _summarize_group_metrics(unsolved_rows, total_n=len(t_rows), seed=seed, draws=draws),
            }

        for status_key in ("all_in_tier", "ever_solved_true", "ever_solved_false"):
            dt_vals = [
                tier_block["models"][mk][status_key]["delta_transfer"]["mean"]
                for mk in active_models
                if tier_block["models"][mk][status_key]["delta_transfer"]["mean"] is not None
            ]
            raw_vals = [
                tier_block["models"][mk][status_key]["raw_transfer"]["mean"]
                for mk in active_models
                if tier_block["models"][mk][status_key]["raw_transfer"]["mean"] is not None
            ]
            tier_block["cross_model_spread"][status_key] = {
                "n_models": len(dt_vals),
                "delta_transfer_min": float(min(dt_vals)) if dt_vals else None,
                "delta_transfer_max": float(max(dt_vals)) if dt_vals else None,
                "delta_transfer_range": float(max(dt_vals) - min(dt_vals)) if len(dt_vals) >= 2 else None,
                "raw_transfer_min": float(min(raw_vals)) if raw_vals else None,
                "raw_transfer_max": float(max(raw_vals)) if raw_vals else None,
                "raw_transfer_range": float(max(raw_vals) - min(raw_vals)) if len(raw_vals) >= 2 else None,
            }
        tiers_out[tier] = tier_block

    return {
        "thresholds": {"low_max": TERTILE_LOW_MAX, "mid_max": TERTILE_MID_MAX},
        "empirical_quantiles": {"q1": emp_q1, "q2": emp_q2},
        "tiers": tiers_out,
    }


def _ols_with_pretest_control(
    rows: Sequence[Mapping[str, Any]],
    *,
    feature_keys: Sequence[str],
    outcome_key: str,
    seed: int,
    draws: int,
) -> dict[str, Any]:
    """Fit y ~ 1 + z(features) + pre_transfer on ever_solved==True rows with bootstrap CI."""
    valid_rows = [
        r
        for r in rows
        if bool(r.get("ever_solved"))
        and r.get(outcome_key) is not None
        and r.get("pre_transfer") is not None
        and all(r.get(fk) is not None for fk in feature_keys)
    ]
    n = len(valid_rows)
    if n < len(feature_keys) + 3:
        return {
            "n_problems": n,
            "outcome_key": outcome_key,
            "r2": None,
            "coefficients": {fk: {"beta_per_1sd": None, "ci_lo": None, "ci_hi": None} for fk in feature_keys},
        }

    x_raw = np.array([[float(r[fk]) for fk in feature_keys] for r in valid_rows], dtype=np.float64)
    means = x_raw.mean(axis=0)
    sds = x_raw.std(axis=0, ddof=0)
    pre_vec = np.array([float(r["pre_transfer"]) for r in valid_rows], dtype=np.float64)
    y_vec = np.array([float(r[outcome_key]) for r in valid_rows], dtype=np.float64)

    active_idx = [i for i, sd in enumerate(sds) if float(sd) > 1e-12]
    if not active_idx:
        return {
            "n_problems": n,
            "outcome_key": outcome_key,
            "r2": 0.0,
            "coefficients": {
                fk: {
                    "beta_per_1sd": None,
                    "ci_lo": None,
                    "ci_hi": None,
                    "mean_raw": float(means[i]),
                    "sd_raw": float(sds[i]),
                }
                for i, fk in enumerate(feature_keys)
            },
        }

    z_mat = (x_raw[:, active_idx] - means[active_idx]) / sds[active_idx]
    design = np.column_stack([np.ones(n, dtype=np.float64), z_mat, pre_vec])
    beta_full, _, _, _ = np.linalg.lstsq(design, y_vec, rcond=None)
    y_hat = design @ beta_full
    ss_res = float(np.sum((y_vec - y_hat) ** 2))
    ss_tot = float(np.sum((y_vec - y_vec.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 0.0

    # Fast exact problem-level bootstrap via sufficient statistics (D_i^T D_i, D_i^T y_i)
    p_dim = design.shape[1]
    outer_list = [np.outer(design[i], design[i]) for i in range(n)]
    xy_list = [design[i] * y_vec[i] for i in range(n)]
    boot_betas: list[list[float]] = [[] for _ in active_idx]
    rng = random.Random(seed)
    indices = list(range(n))
    for _ in range(draws):
        chosen = rng.choices(indices, k=n)
        xtx = np.zeros((p_dim, p_dim), dtype=np.float64)
        xty = np.zeros(p_dim, dtype=np.float64)
        for idx in chosen:
            xtx += outer_list[idx]
            xty += xy_list[idx]
        try:
            b = np.linalg.solve(xtx, xty)
        except np.linalg.LinAlgError:
            b, _, _, _ = np.linalg.lstsq(xtx, xty, rcond=None)
        for pos in range(len(active_idx)):
            boot_betas[pos].append(float(b[1 + pos]))

    coeffs: dict[str, Any] = {}
    active_pos_map = {orig_i: pos for pos, orig_i in enumerate(active_idx)}
    for i, fk in enumerate(feature_keys):
        if i not in active_pos_map:
            coeffs[fk] = {
                "beta_per_1sd": None,
                "ci_lo": None,
                "ci_hi": None,
                "mean_raw": float(means[i]),
                "sd_raw": float(sds[i]),
                "median_raw": float(statistics.median(x_raw[:, i].tolist())),
            }
            continue
        pos = active_pos_map[i]
        draws_sorted = sorted(boot_betas[pos])
        coeffs[fk] = {
            "beta_per_1sd": float(beta_full[1 + pos]),
            "ci_lo": float(_percentile(draws_sorted, 0.025)),
            "ci_hi": float(_percentile(draws_sorted, 0.975)),
            "mean_raw": float(means[i]),
            "sd_raw": float(sds[i]),
            "median_raw": float(statistics.median(x_raw[:, i].tolist())),
        }

    return {
        "n_problems": n,
        "outcome_key": outcome_key,
        "r2": r2,
        "pre_transfer_beta": float(beta_full[-1]),
        "coefficients": coeffs,
    }


def _median_split_within_model(
    rows: Sequence[Mapping[str, Any]],
    *,
    feature_key: str,
    outcome_key: str,
    seed: int,
    draws: int,
) -> dict[str, Any]:
    """Within-model median split (low - high) on ever_solved==True dialogues."""
    valid = [
        (float(r[feature_key]), float(r[outcome_key]))
        for r in rows
        if bool(r.get("ever_solved")) and r.get(feature_key) is not None and r.get(outcome_key) is not None
    ]
    if len(valid) < 2:
        return {
            "n": len(valid),
            "median": None,
            "n_low": 0,
            "n_high": 0,
            "mean_low": None,
            "mean_high": None,
            "diff_low_minus_high": None,
            "ci_lo": None,
            "ci_hi": None,
        }
    xs = [p[0] for p in valid]
    if min(xs) >= max(xs):
        return {
            "n": len(valid),
            "median": float(xs[0]),
            "n_low": len(valid),
            "n_high": 0,
            "mean_low": float(statistics.fmean(p[1] for p in valid)),
            "mean_high": None,
            "diff_low_minus_high": None,
            "ci_lo": None,
            "ci_hi": None,
        }
    med = float(statistics.median(xs))
    low = [p for p in valid if p[0] <= med]
    high = [p for p in valid if p[0] > med]
    is_low_fn = lambda x: x <= med
    if not high:
        low = [p for p in valid if p[0] < med]
        high = [p for p in valid if p[0] >= med]
        is_low_fn = lambda x: x < med
    if not low or not high:
        return {
            "n": len(valid),
            "median": med,
            "n_low": len(low),
            "n_high": len(high),
            "mean_low": None,
            "mean_high": None,
            "diff_low_minus_high": None,
            "ci_lo": None,
            "ci_hi": None,
        }

    flags = [is_low_fn(p[0]) for p in valid]
    ys = [p[1] for p in valid]
    diff_res = bootstrap_two_group_diff_ci(ys, flags, seed=seed, draws=draws)
    return {
        "n": len(valid),
        "median": med,
        "n_low": len(low),
        "n_high": len(high),
        "mean_low": float(statistics.fmean(p[1] for p in low)),
        "mean_high": float(statistics.fmean(p[1] for p in high)),
        "diff_low_minus_high": diff_res["diff"],
        "ci_lo": diff_res["ci_lo"],
        "ci_hi": diff_res["ci_hi"],
    }


def compute_table4_context_checks(
    rows_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    model_order: Sequence[str] = MODEL_ORDER,
    features: Sequence[str] = CONTEXT_FEATURES,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Table 4: within-model T-047 student context checks among ever_solved==True dialogues."""
    out: dict[str, Any] = {}
    for mk in model_order:
        if mk not in rows_by_model:
            continue
        rows = sorted(rows_by_model[mk], key=lambda r: int(r["row_index"]))
        univariate_dt: dict[str, Any] = {}
        univariate_raw: dict[str, Any] = {}
        median_dt: dict[str, Any] = {}
        median_raw: dict[str, Any] = {}
        for fk in features:
            u_dt = _ols_with_pretest_control(
                rows, feature_keys=(fk,), outcome_key="delta_transfer", seed=seed, draws=draws
            )
            u_raw = _ols_with_pretest_control(
                rows, feature_keys=(fk,), outcome_key="raw_transfer", seed=seed, draws=draws
            )
            univariate_dt[fk] = {
                "n_problems": u_dt["n_problems"],
                "r2": u_dt["r2"],
                **u_dt["coefficients"][fk],
            }
            univariate_raw[fk] = {
                "n_problems": u_raw["n_problems"],
                "r2": u_raw["r2"],
                **u_raw["coefficients"][fk],
            }
            median_dt[fk] = _median_split_within_model(
                rows, feature_key=fk, outcome_key="delta_transfer", seed=seed, draws=draws
            )
            median_raw[fk] = _median_split_within_model(
                rows, feature_key=fk, outcome_key="raw_transfer", seed=seed, draws=draws
            )

        joint_dt = _ols_with_pretest_control(
            rows, feature_keys=features, outcome_key="delta_transfer", seed=seed, draws=draws
        )
        joint_raw = _ols_with_pretest_control(
            rows, feature_keys=features, outcome_key="raw_transfer", seed=seed, draws=draws
        )
        out[mk] = {
            "univariate_ols_delta_transfer": univariate_dt,
            "univariate_ols_raw_transfer": univariate_raw,
            "median_split_delta_transfer": median_dt,
            "median_split_raw_transfer": median_raw,
            "joint_ols_delta_transfer": joint_dt,
            "joint_ols_raw_transfer": joint_raw,
        }
    return out


def compute_dedup_492_sensitivity(
    rows_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    dup_row_indices: Sequence[int],
    table1_494: Mapping[str, Any],
    table2_494: Mapping[str, Any],
    model_order: Sequence[str] = MODEL_ORDER,
    pairs: Sequence[tuple[str, str]] = MODEL_PAIRS,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Sensitivity appendix: exclude duplicate problem rows (494 -> 492) and recompute Table 1 & Table 2."""
    dup_set = set(int(x) for x in dup_row_indices)
    filtered: dict[str, list[Mapping[str, Any]]] = {
        mk: [r for r in rows if int(r["row_index"]) not in dup_set]
        for mk, rows in rows_by_model.items()
    }
    t1_492 = compute_table1_single_model_splits(
        filtered, model_order=model_order, seed=seed, draws=draws
    )
    t2_492 = compute_table2_pairwise_comparisons(
        filtered, pairs=pairs, seed=seed, draws=draws
    )

    max_t1_shift = 0.0
    for mk in t1_492:
        for grp in ("solved", "unsolved"):
            v494 = table1_494[mk]["ever_solved"][grp]["delta_transfer"]["mean"]
            v492 = t1_492[mk]["ever_solved"][grp]["delta_transfer"]["mean"]
            if v494 is not None and v492 is not None:
                max_t1_shift = max(max_t1_shift, abs(v494 - v492))

    max_t2_shift = 0.0
    for pk in t2_492:
        for sname in ("all", "both_ever_solved", "both_ever_solved_no_cap"):
            v494 = table2_494[pk]["subsets"][sname]["delta_transfer"]["diff"]
            v492 = t2_492[pk]["subsets"][sname]["delta_transfer"]["diff"]
            if v494 is not None and v492 is not None:
                max_t2_shift = max(max_t2_shift, abs(v494 - v492))

    return {
        "n_excluded_rows": len(dup_set),
        "n_remaining_rows": len(next(iter(filtered.values()))) if filtered else 0,
        "max_abs_shift_table1_ever_solved_delta_transfer": max_t1_shift,
        "max_abs_shift_table2_delta_transfer_diff": max_t2_shift,
        "table1_492": t1_492,
        "table2_492": t2_492,
    }


def run_full_t050_analysis(
    rows_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    dup_row_indices: Sequence[int] = (),
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Run all T-050 Tables 1-4 and the 492-problem deduplication sensitivity note."""
    t1 = compute_table1_single_model_splits(rows_by_model, seed=seed, draws=draws)
    t2 = compute_table2_pairwise_comparisons(rows_by_model, seed=seed, draws=draws)
    t3 = compute_table3_pretest_tertiles(rows_by_model, seed=seed, draws=draws)
    t4 = compute_table4_context_checks(rows_by_model, seed=seed, draws=draws)
    dedup = compute_dedup_492_sensitivity(
        rows_by_model,
        dup_row_indices=dup_row_indices,
        table1_494=t1,
        table2_494=t2,
        seed=seed,
        draws=draws,
    )
    return {
        "seed": seed,
        "bootstrap_draws": draws,
        "table1": t1,
        "table2": t2,
        "table3": t3,
        "table4": t4,
        "dedup_492": dedup,
    }
