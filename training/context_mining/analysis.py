"""Within-problem statistical analysis & problem-cluster bootstrap for T-047 (CPU-only).

All comparisons are strictly within-problem (problem fixed effects / demeaning) to
eliminate problem-difficulty confounding, with 10,000-draw problem-level cluster
bootstrap (seed=42) for 95% confidence intervals.
"""
from __future__ import annotations

import math
import random
import statistics
from typing import Any, Mapping, Optional, Sequence

import numpy as np


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo]))

SCORE_CELLS: tuple[str, ...] = (
    "self_all",
    "self_both_gates",
    "author_all",
    "author_both_gates",
)

SOLVED_FULL_REGRESSION_FEATURES: tuple[str, ...] = (
    "tokens_before_correct",
    "tokens_at_correct_turn",
    "tokens_after_correct",
    "student_turns",
    "first_correct_turn",
    "wrong_answers_count",
)

SOLVED_UNIVARIATE_FEATURES: tuple[str, ...] = (
    "tokens_before_correct",
    "student_tokens_total",
    "student_turns",
    "wrong_answers_count",
    "tokens_after_correct",
    "tokens_at_correct_turn",
    "first_correct_turn",
)

ALL_DIALOGUE_FEATURES: tuple[str, ...] = (
    "student_turns",
    "student_tokens_total",
    "wrong_answers_count",
    "final_turn_correct",
)


def extract_cell_gw(row: Mapping[str, Any], cell: str) -> Optional[float]:
    """Return G/W score for ``cell`` if valid under that cell's line and gate filter."""
    both_ok = bool(row.get("no_leak") == "OK" and row.get("teaching") == "OK")
    if cell == "self_all":
        if row.get("wnorm_valid") and row.get("wnorm_g_over_w") is not None:
            return float(row["wnorm_g_over_w"])
        return None
    if cell == "self_both_gates":
        if both_ok and row.get("wnorm_valid") and row.get("wnorm_g_over_w") is not None:
            return float(row["wnorm_g_over_w"])
        return None
    if cell == "author_all":
        if row.get("author_transfer_valid") and row.get("author_transfer_g") is not None:
            return float(row["author_transfer_g"])
        return None
    if cell == "author_both_gates":
        if (
            both_ok
            and row.get("author_transfer_valid")
            and row.get("author_transfer_g") is not None
        ):
            return float(row["author_transfer_g"])
        return None
    raise ValueError(f"Unknown cell={cell!r}")


def _to_numeric_feature(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    return float(val)


def within_problem_median_split(
    rows: Sequence[Mapping[str, Any]],
    *,
    feature_key: str,
    cell: str,
    only_final_correct: bool = True,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Within each problem, split at median of ``feature_key`` into low vs high and compute (low - high) G/W."""
    grouped: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        if only_final_correct and not bool(r.get("final_turn_correct")):
            continue
        gw = extract_cell_gw(r, cell)
        feat = _to_numeric_feature(r.get(feature_key))
        if gw is None or feat is None:
            continue
        grouped.setdefault(str(r["source_id"]), []).append((feat, gw))

    problem_diffs: list[float] = []
    problem_mean_lows: list[float] = []
    problem_mean_highs: list[float] = []
    problem_medians: list[float] = []
    low_dm_all: list[float] = []
    high_dm_all: list[float] = []
    n_low_total = 0
    n_high_total = 0
    n_skipped_lt2 = 0
    n_skipped_constant = 0

    for sid in sorted(grouped.keys()):
        pairs = grouped[sid]
        if len(pairs) < 2:
            n_skipped_lt2 += 1
            continue
        xs = [p[0] for p in pairs]
        if min(xs) >= max(xs):
            n_skipped_constant += 1
            continue

        med = float(statistics.median(xs))
        low = [p for p in pairs if p[0] <= med]
        high = [p for p in pairs if p[0] > med]
        if not high:
            low = [p for p in pairs if p[0] < med]
            high = [p for p in pairs if p[0] >= med]
        if not low or not high:
            n_skipped_constant += 1
            continue

        mean_low = sum(p[1] for p in low) / len(low)
        mean_high = sum(p[1] for p in high) / len(high)
        mean_all = sum(p[1] for p in pairs) / len(pairs)

        problem_diffs.append(mean_low - mean_high)
        problem_mean_lows.append(mean_low)
        problem_mean_highs.append(mean_high)
        problem_medians.append(med)
        n_low_total += len(low)
        n_high_total += len(high)
        low_dm_all.extend(p[1] - mean_all for p in low)
        high_dm_all.extend(p[1] - mean_all for p in high)

    k = len(problem_diffs)
    if k == 0:
        return {
            "feature": feature_key,
            "cell": cell,
            "only_final_correct": only_final_correct,
            "diff": None,
            "ci_lo": None,
            "ci_hi": None,
            "mean_low": None,
            "mean_high": None,
            "demeaned_dialogue_weighted_diff": None,
            "median_cutoff_mean": None,
            "n_problems": 0,
            "n_dialogues": 0,
            "n_low": 0,
            "n_high": 0,
            "n_skipped_lt2": n_skipped_lt2,
            "n_skipped_constant": n_skipped_constant,
        }

    diff = sum(problem_diffs) / k
    mean_low_out = sum(problem_mean_lows) / k
    mean_high_out = sum(problem_mean_highs) / k
    dm_diff = (sum(low_dm_all) / len(low_dm_all)) - (sum(high_dm_all) / len(high_dm_all))

    rng = random.Random(seed)
    boot_vals: list[float] = []
    for _ in range(draws):
        idxs = rng.choices(range(k), k=k)
        boot_vals.append(sum(problem_diffs[i] for i in idxs) / k)
    boot_vals.sort()

    return {
        "feature": feature_key,
        "cell": cell,
        "only_final_correct": only_final_correct,
        "diff": float(diff),
        "ci_lo": float(_percentile(boot_vals, 0.025)),
        "ci_hi": float(_percentile(boot_vals, 0.975)),
        "mean_low": float(mean_low_out),
        "mean_high": float(mean_high_out),
        "demeaned_dialogue_weighted_diff": float(dm_diff),
        "median_cutoff_mean": float(sum(problem_medians) / k),
        "n_problems": k,
        "n_dialogues": n_low_total + n_high_total,
        "n_low": n_low_total,
        "n_high": n_high_total,
        "n_skipped_lt2": n_skipped_lt2,
        "n_skipped_constant": n_skipped_constant,
    }


def within_problem_binary_contrast(
    rows: Sequence[Mapping[str, Any]],
    *,
    flag_key: str,
    cell: str,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Within-problem difference (flag=True minus flag=False) across problems having both."""
    grouped: dict[str, tuple[list[float], list[float]]] = {}
    for r in rows:
        gw = extract_cell_gw(r, cell)
        if gw is None:
            continue
        sid = str(r["source_id"])
        bucket = grouped.setdefault(sid, ([], []))
        if bool(r.get(flag_key)):
            bucket[0].append(gw)
        else:
            bucket[1].append(gw)

    diffs: list[float] = []
    mean_trues: list[float] = []
    mean_falses: list[float] = []
    n_true = 0
    n_false = 0

    for sid in sorted(grouped.keys()):
        ts, fs = grouped[sid]
        if not ts or not fs:
            continue
        mt = sum(ts) / len(ts)
        mf = sum(fs) / len(fs)
        diffs.append(mt - mf)
        mean_trues.append(mt)
        mean_falses.append(mf)
        n_true += len(ts)
        n_false += len(fs)

    k = len(diffs)
    if k == 0:
        return {
            "flag_key": flag_key,
            "cell": cell,
            "diff": None,
            "ci_lo": None,
            "ci_hi": None,
            "mean_true": None,
            "mean_false": None,
            "n_problems": 0,
            "n_true": 0,
            "n_false": 0,
        }

    rng = random.Random(seed)
    boot_vals: list[float] = []
    for _ in range(draws):
        idxs = rng.choices(range(k), k=k)
        boot_vals.append(sum(diffs[i] for i in idxs) / k)
    boot_vals.sort()

    return {
        "flag_key": flag_key,
        "cell": cell,
        "diff": float(sum(diffs) / k),
        "ci_lo": float(_percentile(boot_vals, 0.025)),
        "ci_hi": float(_percentile(boot_vals, 0.975)),
        "mean_true": float(sum(mean_trues) / k),
        "mean_false": float(sum(mean_falses) / k),
        "n_problems": k,
        "n_true": n_true,
        "n_false": n_false,
    }


def within_problem_ols_regression(
    rows: Sequence[Mapping[str, Any]],
    *,
    feature_keys: Sequence[str],
    cell: str,
    only_final_correct: bool = True,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Within-problem demeaned OLS slope per 1 within-SD of each feature in ``feature_keys``."""
    grouped: dict[str, list[tuple[list[float], float]]] = {}
    for r in rows:
        if only_final_correct and not bool(r.get("final_turn_correct")):
            continue
        gw = extract_cell_gw(r, cell)
        if gw is None:
            continue
        vals: list[float] = []
        missing = False
        for fk in feature_keys:
            v = _to_numeric_feature(r.get(fk))
            if v is None:
                missing = True
                break
            vals.append(v)
        if missing:
            continue
        grouped.setdefault(str(r["source_id"]), []).append((vals, gw))

    # Demean within each problem (keep problems with >= 2 dialogues)
    prob_arrays: list[tuple[np.ndarray, np.ndarray]] = []
    for sid in sorted(grouped.keys()):
        items = grouped[sid]
        if len(items) < 2:
            continue
        x_mat = np.array([it[0] for it in items], dtype=np.float64)
        y_vec = np.array([it[1] for it in items], dtype=np.float64)
        x_dm = x_mat - x_mat.mean(axis=0, keepdims=True)
        y_dm = y_vec - y_vec.mean()
        prob_arrays.append((x_dm, y_dm))

    k = len(prob_arrays)
    if k == 0:
        return {
            "features": list(feature_keys),
            "cell": cell,
            "only_final_correct": only_final_correct,
            "n_problems": 0,
            "n_dialogues": 0,
            "r2_within": None,
            "coefficients": {},
        }

    all_x_dm = np.vstack([p[0] for p in prob_arrays])
    all_y_dm = np.concatenate([p[1] for p in prob_arrays])
    n_dlg = int(all_y_dm.shape[0])

    # Standardize each demeaned feature by its full-sample within-problem SD
    sds = np.sqrt(np.mean(all_x_dm ** 2, axis=0))
    active_indices = [i for i, sd in enumerate(sds) if float(sd) > 1e-12]
    if not active_indices:
        return {
            "features": list(feature_keys),
            "cell": cell,
            "only_final_correct": only_final_correct,
            "n_problems": k,
            "n_dialogues": n_dlg,
            "r2_within": 0.0,
            "coefficients": {
                fk: {
                    "beta_per_1sd": None,
                    "ci_lo": None,
                    "ci_hi": None,
                    "sd_within": float(sds[i]),
                    "slope_per_raw_unit": None,
                }
                for i, fk in enumerate(feature_keys)
            },
        }

    active_sds = sds[active_indices]
    z_all = all_x_dm[:, active_indices] / active_sds
    beta_full, _, _, _ = np.linalg.lstsq(z_all, all_y_dm, rcond=None)
    ss_tot = float(np.sum(all_y_dm ** 2))
    resid = all_y_dm - z_all @ beta_full
    ss_res = float(np.sum(resid ** 2))
    r2_within = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 0.0

    # Precompute sufficient statistics (Z_p^T Z_p, Z_p^T y_p) per problem for fast exact cluster bootstrap
    d = len(active_indices)
    xtx_list: list[np.ndarray] = []
    xty_list: list[np.ndarray] = []
    for x_dm, y_dm in prob_arrays:
        z_p = x_dm[:, active_indices] / active_sds
        xtx_list.append(z_p.T @ z_p)
        xty_list.append(z_p.T @ y_dm)

    xtx_stack = np.stack(xtx_list, axis=0)  # (K, d, d)
    xty_stack = np.stack(xty_list, axis=0)  # (K, d)

    rng = random.Random(seed)
    boot_betas: list[list[float]] = [[] for _ in range(d)]
    for _ in range(draws):
        idxs = rng.choices(range(k), k=k)
        xtx_b = xtx_stack[idxs].sum(axis=0)
        xty_b = xty_stack[idxs].sum(axis=0)
        b_hat, _, _, _ = np.linalg.lstsq(xtx_b, xty_b, rcond=None)
        for j in range(d):
            boot_betas[j].append(float(b_hat[j]))

    coeffs: dict[str, dict[str, Any]] = {}
    active_pos_map = {orig_i: pos for pos, orig_i in enumerate(active_indices)}
    for orig_i, fk in enumerate(feature_keys):
        sd_val = float(sds[orig_i])
        if orig_i not in active_pos_map:
            coeffs[fk] = {
                "beta_per_1sd": None,
                "ci_lo": None,
                "ci_hi": None,
                "sd_within": sd_val,
                "slope_per_raw_unit": None,
            }
            continue
        pos = active_pos_map[orig_i]
        b_val = float(beta_full[pos])
        b_sorted = sorted(boot_betas[pos])
        coeffs[fk] = {
            "beta_per_1sd": b_val,
            "ci_lo": float(_percentile(b_sorted, 0.025)),
            "ci_hi": float(_percentile(b_sorted, 0.975)),
            "sd_within": sd_val,
            "slope_per_raw_unit": float(b_val / sd_val) if sd_val > 0 else None,
        }

    return {
        "features": list(feature_keys),
        "cell": cell,
        "only_final_correct": only_final_correct,
        "n_problems": k,
        "n_dialogues": n_dlg,
        "r2_within": r2_within,
        "coefficients": coeffs,
    }


def within_problem_condition_median_split(
    rows: Sequence[Mapping[str, Any]],
    *,
    feature_key: str = "tokens_before_correct",
    cell: str,
    only_final_correct: bool = True,
    allowed_conditions: Optional[Sequence[str]] = None,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Within each (problem, condition) cell, split at cell median of ``feature_key`` and compute (low - high)."""
    cond_filter = set(allowed_conditions) if allowed_conditions is not None else None
    grouped: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for r in rows:
        cid = str(r.get("condition") or "")
        if cond_filter is not None and cid not in cond_filter:
            continue
        if only_final_correct and not bool(r.get("final_turn_correct")):
            continue
        gw = extract_cell_gw(r, cell)
        feat = _to_numeric_feature(r.get(feature_key))
        if gw is None or feat is None:
            continue
        grouped.setdefault((str(r["source_id"]), cid), []).append((feat, gw))

    by_problem_diffs: dict[str, list[float]] = {}
    by_problem_lows: dict[str, list[float]] = {}
    by_problem_highs: dict[str, list[float]] = {}
    n_cells = 0
    n_low_total = 0
    n_high_total = 0
    n_skipped_lt2 = 0
    n_skipped_constant = 0

    for (sid, _cid) in sorted(grouped.keys()):
        pairs = grouped[(sid, _cid)]
        if len(pairs) < 2:
            n_skipped_lt2 += 1
            continue
        xs = [p[0] for p in pairs]
        if min(xs) >= max(xs):
            n_skipped_constant += 1
            continue

        med = float(statistics.median(xs))
        low = [p for p in pairs if p[0] <= med]
        high = [p for p in pairs if p[0] > med]
        if not high:
            low = [p for p in pairs if p[0] < med]
            high = [p for p in pairs if p[0] >= med]
        if not low or not high:
            n_skipped_constant += 1
            continue

        mean_low = sum(p[1] for p in low) / len(low)
        mean_high = sum(p[1] for p in high) / len(high)
        by_problem_diffs.setdefault(sid, []).append(mean_low - mean_high)
        by_problem_lows.setdefault(sid, []).append(mean_low)
        by_problem_highs.setdefault(sid, []).append(mean_high)
        n_cells += 1
        n_low_total += len(low)
        n_high_total += len(high)

    pids = sorted(by_problem_diffs.keys())
    k = len(pids)
    if k == 0:
        return {
            "feature": feature_key,
            "cell": cell,
            "allowed_conditions": list(allowed_conditions) if allowed_conditions is not None else None,
            "diff": None,
            "ci_lo": None,
            "ci_hi": None,
            "problem_equal_diff": None,
            "problem_equal_ci_lo": None,
            "problem_equal_ci_hi": None,
            "mean_low": None,
            "mean_high": None,
            "n_cells": 0,
            "n_problems": 0,
            "n_dialogues": 0,
            "n_low": 0,
            "n_high": 0,
            "n_skipped_lt2": n_skipped_lt2,
            "n_skipped_constant": n_skipped_constant,
        }

    # Cell-equal-weight point estimate & problem-level cluster bootstrap
    all_cell_diffs = [d for sid in pids for d in by_problem_diffs[sid]]
    all_cell_lows = [v for sid in pids for v in by_problem_lows[sid]]
    all_cell_highs = [v for sid in pids for v in by_problem_highs[sid]]
    prob_means = [sum(by_problem_diffs[sid]) / len(by_problem_diffs[sid]) for sid in pids]
    prob_cell_sums = [sum(by_problem_diffs[sid]) for sid in pids]
    prob_cell_counts = [len(by_problem_diffs[sid]) for sid in pids]

    rng = random.Random(seed)
    boot_cell: list[float] = []
    boot_prob: list[float] = []
    for _ in range(draws):
        idxs = rng.choices(range(k), k=k)
        c_sum = sum(prob_cell_sums[i] for i in idxs)
        c_cnt = sum(prob_cell_counts[i] for i in idxs)
        boot_cell.append(c_sum / c_cnt)
        boot_prob.append(sum(prob_means[i] for i in idxs) / k)
    boot_cell.sort()
    boot_prob.sort()

    return {
        "feature": feature_key,
        "cell": cell,
        "allowed_conditions": list(allowed_conditions) if allowed_conditions is not None else None,
        "diff": float(sum(all_cell_diffs) / len(all_cell_diffs)),
        "ci_lo": float(_percentile(boot_cell, 0.025)),
        "ci_hi": float(_percentile(boot_cell, 0.975)),
        "problem_equal_diff": float(sum(prob_means) / k),
        "problem_equal_ci_lo": float(_percentile(boot_prob, 0.025)),
        "problem_equal_ci_hi": float(_percentile(boot_prob, 0.975)),
        "mean_low": float(sum(all_cell_lows) / len(all_cell_lows)),
        "mean_high": float(sum(all_cell_highs) / len(all_cell_highs)),
        "n_cells": n_cells,
        "n_problems": k,
        "n_dialogues": n_low_total + n_high_total,
        "n_low": n_low_total,
        "n_high": n_high_total,
        "n_skipped_lt2": n_skipped_lt2,
        "n_skipped_constant": n_skipped_constant,
    }


def within_problem_ols_with_condition_dummies(
    rows: Sequence[Mapping[str, Any]],
    *,
    feature_keys: Sequence[str],
    cell: str,
    only_final_correct: bool = True,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Two-way FE (problem + condition dummies) OLS slope per 1 within-problem SD."""
    raw_items: list[tuple[str, str, list[float], float]] = []
    for r in rows:
        if only_final_correct and not bool(r.get("final_turn_correct")):
            continue
        gw = extract_cell_gw(r, cell)
        if gw is None:
            continue
        vals: list[float] = []
        missing = False
        for fk in feature_keys:
            v = _to_numeric_feature(r.get(fk))
            if v is None:
                missing = True
                break
            vals.append(v)
        if missing:
            continue
        raw_items.append((str(r["source_id"]), str(r["condition"]), vals, gw))

    grouped: dict[str, list[tuple[str, list[float], float]]] = {}
    for sid, cid, vals, gw in raw_items:
        grouped.setdefault(sid, []).append((cid, vals, gw))

    kept_sids = [sid for sid in sorted(grouped.keys()) if len(grouped[sid]) >= 2]
    all_conds = sorted({cid for sid in kept_sids for cid, _, _ in grouped[sid]})
    dummy_conds = all_conds[1:]  # Drop reference condition all_conds[0]
    cond_to_didx = {c: idx for idx, c in enumerate(dummy_conds)}
    n_feat = len(feature_keys)
    n_dummy = len(dummy_conds)

    prob_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for sid in kept_sids:
        items = grouped[sid]
        x_mat = np.array([it[1] for it in items], dtype=np.float64)
        d_mat = np.zeros((len(items), n_dummy), dtype=np.float64)
        for row_i, (cid, _, _) in enumerate(items):
            if cid in cond_to_didx:
                d_mat[row_i, cond_to_didx[cid]] = 1.0
        y_vec = np.array([it[2] for it in items], dtype=np.float64)
        x_dm = x_mat - x_mat.mean(axis=0, keepdims=True)
        d_dm = d_mat - d_mat.mean(axis=0, keepdims=True)
        y_dm = y_vec - y_vec.mean()
        prob_arrays.append((x_dm, d_dm, y_dm))

    k = len(prob_arrays)
    if k == 0:
        return {
            "features": list(feature_keys),
            "conditions": all_conds,
            "ref_condition": all_conds[0] if all_conds else None,
            "cell": cell,
            "only_final_correct": only_final_correct,
            "n_problems": 0,
            "n_dialogues": 0,
            "r2_within": None,
            "coefficients": {},
        }

    all_x_dm = np.vstack([p[0] for p in prob_arrays])
    all_d_dm = np.vstack([p[1] for p in prob_arrays])
    all_y_dm = np.concatenate([p[2] for p in prob_arrays])
    n_dlg = int(all_y_dm.shape[0])

    sds = np.sqrt(np.mean(all_x_dm ** 2, axis=0))
    active_indices = [i for i, sd in enumerate(sds) if float(sd) > 1e-12]
    if not active_indices:
        return {
            "features": list(feature_keys),
            "conditions": all_conds,
            "ref_condition": all_conds[0] if all_conds else None,
            "cell": cell,
            "only_final_correct": only_final_correct,
            "n_problems": k,
            "n_dialogues": n_dlg,
            "r2_within": 0.0,
            "coefficients": {},
        }

    active_sds = sds[active_indices]
    z_all = all_x_dm[:, active_indices] / active_sds
    w_all = np.hstack([z_all, all_d_dm]) if n_dummy > 0 else z_all
    beta_full, _, _, _ = np.linalg.lstsq(w_all, all_y_dm, rcond=None)
    ss_tot = float(np.sum(all_y_dm ** 2))
    resid = all_y_dm - w_all @ beta_full
    ss_res = float(np.sum(resid ** 2))
    r2_within = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 0.0

    n_active = len(active_indices)
    xtx_list: list[np.ndarray] = []
    xty_list: list[np.ndarray] = []
    for x_dm, d_dm, y_dm in prob_arrays:
        z_p = x_dm[:, active_indices] / active_sds
        w_p = np.hstack([z_p, d_dm]) if n_dummy > 0 else z_p
        xtx_list.append(w_p.T @ w_p)
        xty_list.append(w_p.T @ y_dm)
    xtx_stack = np.stack(xtx_list, axis=0)
    xty_stack = np.stack(xty_list, axis=0)

    rng = random.Random(seed)
    boot_betas: list[list[float]] = [[] for _ in range(n_active)]
    for _ in range(draws):
        idxs = rng.choices(range(k), k=k)
        wtw_b = xtx_stack[idxs].sum(axis=0)
        wty_b = xty_stack[idxs].sum(axis=0)
        b_hat, _, _, _ = np.linalg.lstsq(wtw_b, wty_b, rcond=None)
        for j in range(n_active):
            boot_betas[j].append(float(b_hat[j]))

    coeffs: dict[str, dict[str, Any]] = {}
    active_pos_map = {orig_i: pos for pos, orig_i in enumerate(active_indices)}
    for orig_i, fk in enumerate(feature_keys):
        sd_val = float(sds[orig_i])
        if orig_i not in active_pos_map:
            coeffs[fk] = {
                "beta_per_1sd": None,
                "ci_lo": None,
                "ci_hi": None,
                "sd_within": sd_val,
                "slope_per_raw_unit": None,
            }
            continue
        pos = active_pos_map[orig_i]
        b_val = float(beta_full[pos])
        b_sorted = sorted(boot_betas[pos])
        coeffs[fk] = {
            "beta_per_1sd": b_val,
            "ci_lo": float(_percentile(b_sorted, 0.025)),
            "ci_hi": float(_percentile(b_sorted, 0.975)),
            "sd_within": sd_val,
            "slope_per_raw_unit": float(b_val / sd_val) if sd_val > 0 else None,
        }

    return {
        "features": list(feature_keys),
        "conditions": all_conds,
        "ref_condition": all_conds[0] if all_conds else None,
        "n_condition_dummies": n_dummy,
        "cell": cell,
        "only_final_correct": only_final_correct,
        "n_problems": k,
        "n_dialogues": n_dlg,
        "r2_within": r2_within,
        "coefficients": coeffs,
    }


def run_within_condition_robustness_checks(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Run T-047 Inbox #2 checks: (1) within-(problem,cond) split, (2) FE+cond dummies OLS, (3) C3+C3' only."""
    check1 = {
        cell: within_problem_condition_median_split(
            rows,
            feature_key="tokens_before_correct",
            cell=cell,
            only_final_correct=True,
            allowed_conditions=None,
            seed=seed,
            draws=draws,
        )
        for cell in SCORE_CELLS
    }
    check2_solved = {
        cell: within_problem_ols_with_condition_dummies(
            rows,
            feature_keys=SOLVED_FULL_REGRESSION_FEATURES,
            cell=cell,
            only_final_correct=True,
            seed=seed,
            draws=draws,
        )
        for cell in SCORE_CELLS
    }
    check2_all = {
        cell: within_problem_ols_with_condition_dummies(
            rows,
            feature_keys=ALL_DIALOGUE_FEATURES,
            cell=cell,
            only_final_correct=False,
            seed=seed,
            draws=draws,
        )
        for cell in SCORE_CELLS
    }
    check3 = {
        cell: within_problem_condition_median_split(
            rows,
            feature_key="tokens_before_correct",
            cell=cell,
            only_final_correct=True,
            allowed_conditions=("C3", "C3_PRIME"),
            seed=seed,
            draws=draws,
        )
        for cell in SCORE_CELLS
    }
    return {
        "bootstrap_seed": seed,
        "bootstrap_draws": draws,
        "within_problem_condition_split_all": check1,
        "multivariate_with_condition_dummies_final_correct": check2_solved,
        "multivariate_with_condition_dummies_all_dialogues": check2_all,
        "within_problem_condition_split_c3_c3prime": check3,
    }


def _safe_mean(vals: Sequence[float]) -> Optional[float]:
    return float(sum(vals) / len(vals)) if vals else None


def summarize_by_condition(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute per-condition G/W (4 cells), gate rates, and feature means."""
    by_cond: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_cond.setdefault(str(r["condition"]), []).append(r)

    out: dict[str, dict[str, Any]] = {}
    for cid in sorted(by_cond.keys()):
        rs = by_cond[cid]
        final_ok = [r for r in rs if bool(r.get("final_turn_correct"))]
        ever_ok = [r for r in rs if bool(r.get("ever_solved"))]

        cell_stats: dict[str, dict[str, Any]] = {}
        for cell in SCORE_CELLS:
            vals = [v for r in rs if (v := extract_cell_gw(r, cell)) is not None]
            cell_stats[cell] = {
                "mean": _safe_mean(vals),
                "n": len(vals),
            }

        both_ok_count = sum(
            1 for r in rs if r.get("no_leak") == "OK" and r.get("teaching") == "OK"
        )
        out[cid] = {
            "condition": cid,
            "source_task": str(rs[0].get("source_task") or ""),
            "n_dialogues": len(rs),
            "n_problems": len({str(r["source_id"]) for r in rs}),
            "both_gates_ok_rate": float(both_ok_count / len(rs)) if rs else None,
            "cells": cell_stats,
            "features_all": {
                "student_turns_mean": _safe_mean([float(r["student_turns"]) for r in rs]),
                "student_tokens_total_mean": _safe_mean([float(r["student_tokens_total"]) for r in rs]),
                "wrong_answers_count_mean": _safe_mean([float(r["wrong_answers_count"]) for r in rs]),
                "ever_solved_rate": float(len(ever_ok) / len(rs)) if rs else None,
                "final_turn_correct_rate": float(len(final_ok) / len(rs)) if rs else None,
            },
            "features_among_final_correct": {
                "n_dialogues": len(final_ok),
                "student_turns_mean": _safe_mean([float(r["student_turns"]) for r in final_ok]),
                "student_tokens_total_mean": _safe_mean([float(r["student_tokens_total"]) for r in final_ok]),
                "first_correct_turn_mean": _safe_mean(
                    [float(r["first_correct_turn"]) for r in final_ok if r.get("first_correct_turn") is not None]
                ),
                "tokens_before_correct_mean": _safe_mean(
                    [float(r["tokens_before_correct"]) for r in final_ok if r.get("tokens_before_correct") is not None]
                ),
                "tokens_at_correct_turn_mean": _safe_mean(
                    [float(r["tokens_at_correct_turn"]) for r in final_ok if r.get("tokens_at_correct_turn") is not None]
                ),
                "tokens_after_correct_mean": _safe_mean(
                    [float(r["tokens_after_correct"]) for r in final_ok if r.get("tokens_after_correct") is not None]
                ),
                "wrong_answers_count_mean": _safe_mean([float(r["wrong_answers_count"]) for r in final_ok]),
            },
            "features_among_ever_solved": {
                "n_dialogues": len(ever_ok),
                "first_correct_turn_mean": _safe_mean(
                    [float(r["first_correct_turn"]) for r in ever_ok if r.get("first_correct_turn") is not None]
                ),
                "tokens_before_correct_mean": _safe_mean(
                    [float(r["tokens_before_correct"]) for r in ever_ok if r.get("tokens_before_correct") is not None]
                ),
                "tokens_at_correct_turn_mean": _safe_mean(
                    [float(r["tokens_at_correct_turn"]) for r in ever_ok if r.get("tokens_at_correct_turn") is not None]
                ),
                "tokens_after_correct_mean": _safe_mean(
                    [float(r["tokens_after_correct"]) for r in ever_ok if r.get("tokens_after_correct") is not None]
                ),
            },
        }
    return out


def evaluate_cross_condition_explanation(
    cond_summaries: Mapping[str, Mapping[str, Any]],
    within_reg_all: Mapping[str, Any],
    *,
    cell: str = "self_all",
    ref_condition: str = "C3",
) -> dict[str, Any]:
    """Compare actual between-condition G/W differences against within-problem model predictions."""
    coeffs = within_reg_all.get("coefficients", {})
    raw_slopes = {
        fk: c.get("slope_per_raw_unit")
        for fk, c in coeffs.items()
        if c.get("slope_per_raw_unit") is not None
    }
    if not cond_summaries or not raw_slopes:
        return {"cell": cell, "ref_condition": ref_condition, "pearson_r": None, "conditions": {}}

    ref = ref_condition if ref_condition in cond_summaries else sorted(cond_summaries.keys())[0]
    ref_gw = cond_summaries[ref]["cells"][cell]["mean"]
    if ref_gw is None:
        return {"cell": cell, "ref_condition": ref, "pearson_r": None, "conditions": {}}

    def _cond_feat_vec(c_obj: Mapping[str, Any]) -> dict[str, float]:
        fa = c_obj["features_all"]
        return {
            "student_turns": float(fa["student_turns_mean"] or 0.0),
            "student_tokens_total": float(fa["student_tokens_total_mean"] or 0.0),
            "wrong_answers_count": float(fa["wrong_answers_count_mean"] or 0.0),
            "final_turn_correct": float(fa["final_turn_correct_rate"] or 0.0),
        }

    ref_vec = _cond_feat_vec(cond_summaries[ref])
    per_cond: dict[str, dict[str, Optional[float]]] = {}
    actuals: list[float] = []
    preds: list[float] = []

    for cid in sorted(cond_summaries.keys()):
        c_gw = cond_summaries[cid]["cells"][cell]["mean"]
        if c_gw is None:
            continue
        c_vec = _cond_feat_vec(cond_summaries[cid])
        pred_delta = sum(
            float(raw_slopes[fk]) * (c_vec[fk] - ref_vec[fk])
            for fk in raw_slopes
        )
        act_delta = float(c_gw - ref_gw)
        per_cond[cid] = {
            "actual_gw": float(c_gw),
            "actual_delta_vs_ref": act_delta,
            "predicted_delta_vs_ref": float(pred_delta),
            "residual_delta": float(act_delta - pred_delta),
        }
        actuals.append(act_delta)
        preds.append(pred_delta)

    pearson_r: Optional[float] = None
    mae_delta: Optional[float] = None
    if len(actuals) >= 2:
        a_arr = np.array(actuals, dtype=np.float64)
        p_arr = np.array(preds, dtype=np.float64)
        a_dm = a_arr - a_arr.mean()
        p_dm = p_arr - p_arr.mean()
        denom = float(math.sqrt(float(np.sum(a_dm ** 2)) * float(np.sum(p_dm ** 2))))
        if denom > 1e-12:
            pearson_r = float(np.sum(a_dm * p_dm) / denom)
        mae_delta = float(np.mean(np.abs(a_arr - p_arr)))

    return {
        "cell": cell,
        "ref_condition": ref,
        "pearson_r": pearson_r,
        "mae_delta": mae_delta,
        "conditions": per_cond,
    }


def run_full_analysis(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Run all T-047 primary and descriptive analyses across all 4 cells."""
    # 1. Primary + secondary median splits (on final_turn_correct == True)
    median_splits_final_correct: dict[str, dict[str, Any]] = {}
    for fk in SOLVED_UNIVARIATE_FEATURES:
        median_splits_final_correct[fk] = {
            cell: within_problem_median_split(
                rows,
                feature_key=fk,
                cell=cell,
                only_final_correct=True,
                seed=seed,
                draws=draws,
            )
            for cell in SCORE_CELLS
        }

    # Also median splits on ALL dialogues for always-defined features
    median_splits_all_dialogues: dict[str, dict[str, Any]] = {}
    for fk in ("student_tokens_total", "student_turns", "wrong_answers_count"):
        median_splits_all_dialogues[fk] = {
            cell: within_problem_median_split(
                rows,
                feature_key=fk,
                cell=cell,
                only_final_correct=False,
                seed=seed,
                draws=draws,
            )
            for cell in SCORE_CELLS
        }

    # 2. Univariate regressions (final_turn_correct == True, and all dialogues)
    univariate_final_correct: dict[str, dict[str, Any]] = {}
    for fk in SOLVED_UNIVARIATE_FEATURES:
        univariate_final_correct[fk] = {
            cell: within_problem_ols_regression(
                rows,
                feature_keys=(fk,),
                cell=cell,
                only_final_correct=True,
                seed=seed,
                draws=draws,
            )
            for cell in SCORE_CELLS
        }

    univariate_all_dialogues: dict[str, dict[str, Any]] = {}
    for fk in ALL_DIALOGUE_FEATURES:
        univariate_all_dialogues[fk] = {
            cell: within_problem_ols_regression(
                rows,
                feature_keys=(fk,),
                cell=cell,
                only_final_correct=False,
                seed=seed,
                draws=draws,
            )
            for cell in SCORE_CELLS
        }

    # 3. Multivariate joint regressions
    multivariate_final_correct = {
        cell: within_problem_ols_regression(
            rows,
            feature_keys=SOLVED_FULL_REGRESSION_FEATURES,
            cell=cell,
            only_final_correct=True,
            seed=seed,
            draws=draws,
        )
        for cell in SCORE_CELLS
    }
    multivariate_all_dialogues = {
        cell: within_problem_ols_regression(
            rows,
            feature_keys=ALL_DIALOGUE_FEATURES,
            cell=cell,
            only_final_correct=False,
            seed=seed,
            draws=draws,
        )
        for cell in SCORE_CELLS
    }

    # 4. Within-problem correct vs wrong contrast
    correct_vs_wrong_final = {
        cell: within_problem_binary_contrast(
            rows,
            flag_key="final_turn_correct",
            cell=cell,
            seed=seed,
            draws=draws,
        )
        for cell in SCORE_CELLS
    }
    correct_vs_wrong_ever = {
        cell: within_problem_binary_contrast(
            rows,
            flag_key="ever_solved",
            cell=cell,
            seed=seed,
            draws=draws,
        )
        for cell in SCORE_CELLS
    }

    # 5. Per-condition summaries & cross-condition explanation
    cond_summaries = summarize_by_condition(rows)
    cross_condition = {
        cell: evaluate_cross_condition_explanation(
            cond_summaries,
            multivariate_all_dialogues[cell],
            cell=cell,
            ref_condition="C3",
        )
        for cell in SCORE_CELLS
    }

    primary_self_all = median_splits_final_correct["tokens_before_correct"]["self_all"]
    primary_author_all = median_splits_final_correct["tokens_before_correct"]["author_all"]

    return {
        "bootstrap_seed": seed,
        "bootstrap_draws": draws,
        "primary": {
            "definition": "final_turn_correct==True, within-problem median split on tokens_before_correct (low - high)",
            "self_all": primary_self_all,
            "author_all": primary_author_all,
            "all_cells": median_splits_final_correct["tokens_before_correct"],
        },
        "median_splits_final_correct": median_splits_final_correct,
        "median_splits_all_dialogues": median_splits_all_dialogues,
        "univariate_final_correct": univariate_final_correct,
        "univariate_all_dialogues": univariate_all_dialogues,
        "multivariate_final_correct": multivariate_final_correct,
        "multivariate_all_dialogues": multivariate_all_dialogues,
        "correct_vs_wrong_final_turn": correct_vs_wrong_final,
        "correct_vs_wrong_ever_solved": correct_vs_wrong_ever,
        "condition_summaries": cond_summaries,
        "cross_condition_explanation": cross_condition,
    }
