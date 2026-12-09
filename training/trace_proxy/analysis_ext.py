"""T-054 W1 analysis helpers on top of T-047's within-problem fixed-effects framework."""
from __future__ import annotations

import random
from typing import Any, Mapping, Optional, Sequence

from training.context_mining.analysis import (
    _percentile,
    extract_cell_gw,
    within_problem_binary_contrast,
)


def _bootstrap_mean(values: Sequence[float], *, seed: int, draws: int) -> tuple[float, float, float]:
    k = len(values)
    mean_val = sum(values) / k
    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(draws):
        idxs = rng.choices(range(k), k=k)
        boot.append(sum(values[i] for i in idxs) / k)
    boot.sort()
    return float(mean_val), float(_percentile(boot, 0.025)), float(_percentile(boot, 0.975))


def _row_value(row: Mapping[str, Any], *, value_key: Optional[str], cell: Optional[str]) -> Optional[float]:
    if cell is not None:
        return extract_cell_gw(row, cell)
    val = row.get(value_key) if value_key else None
    if val is None or isinstance(val, bool):
        return None
    return float(val)


def paired_condition_gap(
    rows: Sequence[Mapping[str, Any]],
    *,
    cond_a: str,
    cond_b: str,
    value_key: Optional[str] = None,
    cell: Optional[str] = None,
    run_dir_a: Optional[str] = None,
    run_dir_b: Optional[str] = None,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Per-problem paired mean difference (cond_a - cond_b) with problem-cluster bootstrap."""
    by_problem: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        cid = str(r.get("condition") or "")
        if cid == cond_a and run_dir_a is not None and str(r.get("run_dir_name")) != run_dir_a:
            continue
        if cid == cond_b and run_dir_b is not None and str(r.get("run_dir_name")) != run_dir_b:
            continue
        if cid not in (cond_a, cond_b):
            continue
        val = _row_value(r, value_key=value_key, cell=cell)
        if val is None:
            continue
        by_problem.setdefault(str(r["source_id"]), {}).setdefault(cid, []).append(float(val))

    diffs: list[float] = []
    for sid in sorted(by_problem.keys()):
        d = by_problem[sid]
        if cond_a in d and cond_b in d:
            diffs.append(sum(d[cond_a]) / len(d[cond_a]) - sum(d[cond_b]) / len(d[cond_b]))

    if not diffs:
        return {
            "cond_a": cond_a,
            "cond_b": cond_b,
            "diff": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_problems": 0,
        }
    mean_val, lo, hi = _bootstrap_mean(diffs, seed=seed, draws=draws)
    return {
        "cond_a": cond_a,
        "cond_b": cond_b,
        "diff": mean_val,
        "ci_lo": lo,
        "ci_hi": hi,
        "n_problems": len(diffs),
    }


def defect_remedy_gain(
    rows: Sequence[Mapping[str, Any]],
    *,
    flag_key: str,
    cell: str,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Within-problem gain of NOT having the defect: mean(G/W | no defect) - mean(G/W | defect)."""
    res = within_problem_binary_contrast(rows, flag_key=flag_key, cell=cell, seed=seed, draws=draws)
    diff = res.get("diff")
    if diff is None:
        return {
            "flag_key": flag_key,
            "cell": cell,
            "gain": None,
            "ci_lo": None,
            "ci_hi": None,
            "mean_no_defect": None,
            "mean_defect": None,
            "n_problems": 0,
            "n_defect": 0,
            "n_no_defect": 0,
        }
    return {
        "flag_key": flag_key,
        "cell": cell,
        "gain": float(-diff),
        "ci_lo": float(-res["ci_hi"]),
        "ci_hi": float(-res["ci_lo"]),
        "mean_no_defect": res["mean_false"],
        "mean_defect": res["mean_true"],
        "n_problems": int(res["n_problems"]),
        "n_defect": int(res["n_true"]),
        "n_no_defect": int(res["n_false"]),
    }


def _per_problem_gain(
    rows: Sequence[Mapping[str, Any]], *, flag_key: str, cell: str
) -> dict[str, float]:
    grouped: dict[str, tuple[list[float], list[float]]] = {}
    for r in rows:
        gw = extract_cell_gw(r, cell)
        flag = r.get(flag_key)
        if gw is None or flag is None:
            continue
        bucket = grouped.setdefault(str(r["source_id"]), ([], []))
        if bool(flag):
            bucket[0].append(gw)
        else:
            bucket[1].append(gw)
    out: dict[str, float] = {}
    for sid, (ts, fs) in grouped.items():
        if ts and fs:
            out[sid] = (sum(fs) / len(fs)) - (sum(ts) / len(ts))
    return out


def paired_gain_difference(
    rows: Sequence[Mapping[str, Any]],
    *,
    flag_a: str,
    flag_b: str,
    cell: str,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Difference between two defect remedy gains (gain_a - gain_b) on their common problems."""
    ga = _per_problem_gain(rows, flag_key=flag_a, cell=cell)
    gb = _per_problem_gain(rows, flag_key=flag_b, cell=cell)
    common = sorted(set(ga.keys()) & set(gb.keys()))
    if not common:
        return {
            "flag_a": flag_a,
            "flag_b": flag_b,
            "cell": cell,
            "diff": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_problems": 0,
            "mean_gain_a": None,
            "mean_gain_b": None,
        }
    diffs = [ga[sid] - gb[sid] for sid in common]
    mean_val, lo, hi = _bootstrap_mean(diffs, seed=seed, draws=draws)
    return {
        "flag_a": flag_a,
        "flag_b": flag_b,
        "cell": cell,
        "diff": mean_val,
        "ci_lo": lo,
        "ci_hi": hi,
        "n_problems": len(common),
        "mean_gain_a": sum(ga[s] for s in common) / len(common),
        "mean_gain_b": sum(gb[s] for s in common) / len(common),
    }
