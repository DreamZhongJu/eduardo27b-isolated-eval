"""T-084 Stage 1 standalone offline statistics & random-fluctuation permutation baseline.

Per Inbox #18 Item 7, 单题实测口径.md, and Codex pre-dispatch review:
- Does NOT modify v4_store_and_stats.py.
- Computes Wilson 95% CIs and exact-tie source decomposition on top of V4DiskStore / compute_v4_group_stats.
- Computes within-group permutation baseline (1,000 continuous shuffles, seed=20261225) on
  post-test correctness rate dispersion across gate-passed measured lessons:
  * Excludes groups with <2 gate-passed measured lessons, all-correct (K == S), or all-wrong (K == 0).
  * Reports comparable_groups, excluded counts, exceed_p95_n, exceed_p95_rate (or "无可比组" when 0).
  * Explicitly distinguishes correctness-rate dispersion (permutation baseline) from final reward (main table).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

from .v4_config import CLASSROOM_TECH_FAILURE_REASONS, PROTOCOL_LABEL
from .v4_store_and_stats import (
    V4DiskStore,
    _group_key_of_lesson_row,
    _population_sd,
    _validate_group_metadata_rows,
    compute_v4_group_stats,
)

DEFAULT_PERMUTATIONS = 1000
DEFAULT_SEED = 20261225
_Z_95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = _Z_95) -> dict[str, float | None]:
    """Wilson score 95% confidence interval for a binomial proportion k / n."""
    if n <= 0:
        return {"rate": None, "ci_low": None, "ci_high": None}
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return {
        "rate": p,
        "ci_low": max(0.0, center - half),
        "ci_high": min(1.0, center + half),
    }


def _collect_valid_groups_from_store(
    run_dir: Path,
    *,
    planned_groups: list[str] | list[tuple[str, int, int, str]] | None = None,
) -> tuple[dict[tuple[str, int, int, str], list[dict[str, Any]]], dict[tuple[str, int, int, str, int], list[dict[str, Any]]]]:
    """Read completed valid 16-lesson groups and their measured post-test trials strictly from disk."""
    store = V4DiskStore(run_dir)
    lessons, _, trials, _ = store.load_all(include_incomplete=False)

    trials_by_lk: dict[tuple[str, int, int, str, int], list[dict[str, Any]]] = {}
    for t in trials:
        trials_by_lk.setdefault(tuple(t["lesson_key"]), []).append(t)

    by_gk: dict[tuple[str, int, int, str], list[dict[str, Any]]] = {}
    for les in lessons:
        by_gk.setdefault(_group_key_of_lesson_row(les), []).append(les)

    # Filter planned groups if specified
    if planned_groups is not None and planned_groups:
        if isinstance(planned_groups[0], tuple):
            allowed_gks = {tuple(g) for g in planned_groups}
            candidate_gks = [gk for gk in sorted(by_gk) if gk in allowed_gks]
        else:
            allowed_sids = {str(s) for s in planned_groups}
            by_sid: dict[str, list[tuple[str, int, int, str]]] = {}
            for gk in sorted(by_gk):
                if gk[3] in allowed_sids:
                    by_sid.setdefault(gk[3], []).append(gk)
            candidate_gks = [gks[0] for sid, gks in sorted(by_sid.items()) if len(gks) == 1]
    else:
        candidate_gks = sorted(by_gk)

    valid: dict[tuple[str, int, int, str], list[dict[str, Any]]] = {}
    for gk in candidate_gks:
        rows = by_gk[gk]
        slots = [int(r["lesson_slot"]) for r in rows]
        if len(slots) != len(set(slots)) or set(slots) != set(range(16)):
            continue
        if _validate_group_metadata_rows(rows):
            continue
        if any(
            bool(r.get("tech_failed"))
            or bool(r.get("classroom_tech_failed"))
            or (str(r.get("finish_reason") or "") in CLASSROOM_TECH_FAILURE_REASONS)
            for r in rows
        ):
            continue
        valid[gk] = sorted(rows, key=lambda r: int(r["lesson_slot"]))

    return valid, trials_by_lk


def compute_main_table_with_ci(
    run_dir: Path,
    *,
    planned_groups: list[str] | list[tuple[str, int, int, str]] | None = None,
    taus: tuple[float, ...] = (0.01, 0.02, 0.05),
) -> dict[str, Any]:
    """Build main report table with Wilson 95% CIs and exact-tie source decomposition (read-only)."""
    base_stats = compute_v4_group_stats(run_dir, planned_groups=planned_groups, taus=taus)
    valid_groups, _ = _collect_valid_groups_from_store(run_dir, planned_groups=planned_groups)
    n_valid = base_stats["N"]

    tie_all_rejected = 0
    tie_all_correct = 0
    tie_all_wrong = 0
    tie_other = 0
    for _, rows in sorted(valid_groups.items()):
        scores = [float(r["online_score"]) for r in rows]
        if _population_sd(scores) != 0.0:
            continue
        n_gated = sum(1 for r in rows if bool(r.get("skipped_gate")))
        if n_gated == 16:
            tie_all_rejected += 1
        elif n_gated == 0 and all(float(r["measured_post_solve_rate"]) == 1.0 for r in rows):
            tie_all_correct += 1
        elif n_gated == 0 and all(float(r["measured_post_solve_rate"]) == 0.0 for r in rows):
            tie_all_wrong += 1
        else:
            tie_other += 1

    return {
        "protocol_label": PROTOCOL_LABEL,
        "base_stats": base_stats,
        "exact_tie_with_ci": {
            "n": base_stats["exact_tie"]["n"],
            "N": n_valid,
            **wilson_ci(base_stats["exact_tie"]["n"], n_valid),
        },
        "small_spread_gt0_le_tau_with_ci": {
            tk: {"n": info["n"], "N": n_valid, **wilson_ci(info["n"], n_valid)}
            for tk, info in base_stats["small_spread_gt0_le_tau"].items()
        },
        "spread_le_tau_with_ci": {
            tk: {"n": info["n"], "N": n_valid, **wilson_ci(info["n"], n_valid)}
            for tk, info in base_stats["spread_le_tau"].items()
        },
        "exact_tie_sources": {
            "all_rejected": tie_all_rejected,
            "all_measured_all_correct": tie_all_correct,
            "all_measured_all_wrong": tie_all_wrong,
            "other_exact_tie": tie_other,
        },
    }


def compute_random_fluctuation_baseline(
    run_dir: Path,
    *,
    planned_groups: list[str] | list[tuple[str, int, int, str]] | None = None,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Within-group permutation baseline for post-test correctness-rate SD (1,000 continuous shuffles)."""
    if n_permutations <= 0:
        raise ValueError("n_permutations must be positive")

    valid_groups, trials_by_lk = _collect_valid_groups_from_store(run_dir, planned_groups=planned_groups)
    rng = random.Random(seed)

    excluded_lt2_passed = 0
    excluded_all_correct = 0
    excluded_all_wrong = 0
    comparable_groups = 0
    exceed_p95_n = 0
    per_group: list[dict[str, Any]] = []

    for gk in sorted(valid_groups.keys()):
        rows = valid_groups[gk]
        passed_counts: list[tuple[int, int]] = []  # (k_correct, n_measured)
        for r in rows:
            if bool(r.get("skipped_gate")) or bool(r.get("tech_failed")):
                continue
            lk = tuple(r["lesson_key"])
            t_list = [t for t in trials_by_lk.get(lk, []) if (not t.get("tech_failed") and t.get("acc") is not None)]
            if not t_list:
                continue
            k_i = sum(int(t["acc"]) for t in t_list)
            passed_counts.append((k_i, len(t_list)))

        m = len(passed_counts)
        if m < 2:
            excluded_lt2_passed += 1
            continue

        total_trials = sum(n_i for _, n_i in passed_counts)
        total_correct = sum(k_i for k_i, _ in passed_counts)
        if total_correct == total_trials:
            excluded_all_correct += 1
            continue
        if total_correct == 0:
            excluded_all_wrong += 1
            continue

        comparable_groups += 1
        obs_rates = [k_i / n_i for k_i, n_i in passed_counts]
        obs_sd = _population_sd(obs_rates)
        sizes = [n_i for _, n_i in passed_counts]

        pool = [1] * total_correct + [0] * (total_trials - total_correct)
        perm_sds: list[float] = []
        ge_count = 0
        for _ in range(n_permutations):
            rng.shuffle(pool)
            pos = 0
            rates: list[float] = []
            for sz in sizes:
                c = sum(pool[pos : pos + sz])
                pos += sz
                rates.append(c / sz)
            psd = _population_sd(rates)
            perm_sds.append(psd)
            if psd >= obs_sd - 1e-15:
                ge_count += 1

        perm_sds.sort()
        # 95th percentile index (for 1,000 permutations -> index 949, i.e. 950th order statistic)
        p95_idx = min(n_permutations - 1, max(0, math.ceil(0.95 * n_permutations) - 1))
        p95_sd = perm_sds[p95_idx]
        exceeds = obs_sd > p95_sd + 1e-15
        if exceeds:
            exceed_p95_n += 1

        per_group.append(
            {
                "group_key": list(gk),
                "passed_measured_lessons": m,
                "total_trials": total_trials,
                "total_correct": total_correct,
                "obs_correctness_sd": obs_sd,
                "perm_p95_sd": p95_sd,
                "exceeds_p95": exceeds,
                "perm_p_value": (ge_count + 1) / (n_permutations + 1),
            }
        )

    ci = wilson_ci(exceed_p95_n, comparable_groups)
    return {
        "protocol_label": PROTOCOL_LABEL,
        "metric_compared": "posttest_correctness_rate_population_sd",
        "main_table_metric_note": "主表使用最终奖励；本参照比较过门禁实测课堂正确率的离散程度。",
        "reference_note": "约 5% 是组内作答可交换时的长期参照，单批可以超过，不能据此判定教学有效。",
        "seed": seed,
        "n_permutations": n_permutations,
        "total_valid_groups": len(valid_groups),
        "comparable_groups": comparable_groups,
        "excluded_lt2_passed_groups": excluded_lt2_passed,
        "excluded_all_correct_groups": excluded_all_correct,
        "excluded_all_wrong_groups": excluded_all_wrong,
        "exceed_p95_n": exceed_p95_n,
        "exceed_p95_rate": ci["rate"],
        "exceed_p95_ci95": [ci["ci_low"], ci["ci_high"]],
        "status_note": "无可比组" if comparable_groups == 0 else "OK",
        "per_group": per_group,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-084 Stage 1 offline main table + random-fluctuation baseline")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--n-permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    main_table = compute_main_table_with_ci(run_dir)
    rand_base = compute_random_fluctuation_baseline(
        run_dir,
        n_permutations=args.n_permutations,
        seed=args.seed,
    )
    out = {"main_table": main_table, "random_fluctuation_baseline": rand_base}
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(text + "\n", encoding="utf-8")
    print(text)
    print("status: RANDOM_BASELINE_OK")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"comparable_groups: {rand_base['comparable_groups']}")
    print(f"exceed_p95_n: {rand_base['exceed_p95_n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
