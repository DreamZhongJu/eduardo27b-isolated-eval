"""T-081 Stage 0 Rework 1 (Inbox #5 Item 1): CPU conservative estimator for Criterion 1.

Strictly read-only CPU script. NEVER prints problem text, answers, or dialogue content.

Formula (locked in Inbox #5 before seeing results):
  - For each dialogue of a problem with V variants from T-052 clean train pool:
      N = 16 * V
      m = mean_post_rate
      v = m * (1 - m) / (N - 1)
  - For each problem with 2 dialogues (seg0, seg1 sorted by dialogue_idx):
      d = m_0 - m_1
      d' = d - mean(d)   (mean recomputed inside every bootstrap resample!)
  - Estimator:
      r = (sum(d'^2) - sum(v_0 + v_1)) / (sum(d'^2) + sum(v_0 + v_1))
  - Consistency checks (failing problems excluded & counted by reason):
      1. m * N must be an integer (within tol 1e-6).
      2. (mean_delta_transfer_0 - mean_delta_transfer_1) must equal d = m_0 - m_1 (within tol 1e-6).
  - Problem-level bootstrap: 10,000 resamples, seed=42, recomputing mean(d) in each resample.
  - Reports both full valid set and V == 1 subset (zero multi-variant approximation),
    plus T-052 recorded posttest failure counts from stage2/stage1 synth summaries.
  - Decision rule (locked in Inbox #5):
      Full-set 95% CI lower bound > 0 -> CRITERION1_PASS;
      else -> CRITERION1_INCONCLUSIVE (not a failure; user decides whether to re-run posttest on GPU).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

INT_CHECK_TOL = 1e-6
DELTA_DIFF_TOL = 1e-6


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _compute_r_from_pairs(d_vals: Sequence[float], v_sums: Sequence[float]) -> Optional[float]:
    """Compute r = (sum(d'^2) - sum(v0+v1)) / (sum(d'^2) + sum(v0+v1)) with d' = d - mean(d)."""
    n = len(d_vals)
    if n < 2 or n != len(v_sums):
        return None
    mean_d = sum(d_vals) / n
    ss_d = sum((d - mean_d) ** 2 for d in d_vals)
    sum_v = sum(v_sums)
    denom = ss_d + sum_v
    if denom <= 0.0:
        return None
    return (ss_d - sum_v) / denom


def _bootstrap_r(
    d_vals: Sequence[float],
    v_sums: Sequence[float],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    n = len(d_vals)
    r_point = _compute_r_from_pairs(d_vals, v_sums)
    if r_point is None or n < 2:
        return {
            "n_problems": n,
            "r": None,
            "ci_low": None,
            "ci_high": None,
            "n_bootstrap": int(n_bootstrap),
            "n_bootstrap_valid": 0,
            "seed": int(seed),
        }

    rng = random.Random(int(seed))
    boot_rs: list[float] = []
    for _ in range(int(n_bootstrap)):
        # Problem-level resample; mean(d) recomputed inside _compute_r_from_pairs
        bd = []
        bv = []
        for _j in range(n):
            idx = rng.randrange(n)
            bd.append(d_vals[idx])
            bv.append(v_sums[idx])
        rb = _compute_r_from_pairs(bd, bv)
        if rb is not None:
            boot_rs.append(rb)
    boot_rs.sort()
    ci_low = _percentile(boot_rs, 2.5) if boot_rs else None
    ci_high = _percentile(boot_rs, 97.5) if boot_rs else None

    mean_d = sum(d_vals) / n
    ss_d = sum((d - mean_d) ** 2 for d in d_vals)
    sum_v = sum(v_sums)

    return {
        "n_problems": n,
        "r": round(r_point, 6),
        "ci_low": round(ci_low, 6) if ci_low is not None else None,
        "ci_high": round(ci_high, 6) if ci_high is not None else None,
        "mean_d": round(mean_d, 6),
        "sum_d_prime_sq": round(ss_d, 6),
        "sum_v0_plus_v1": round(sum_v, 6),
        "n_bootstrap": int(n_bootstrap),
        "n_bootstrap_valid": len(boot_rs),
        "seed": int(seed),
    }


def estimate_split_half_cpu(
    rows: Sequence[Mapping[str, Any]],
    variant_count_by_sid: Mapping[str, int],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
    int_tol: float = INT_CHECK_TOL,
    delta_tol: float = DELTA_DIFF_TOL,
) -> dict[str, Any]:
    """Compute CPU conservative split-half reliability estimate for full set and V == 1 subset."""
    by_prob: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        sid = str(r.get("source_id", "")).strip()
        if sid:
            by_prob[sid].append(r)

    exclusions: Counter[str] = Counter()
    v_hist: Counter[int] = Counter()
    all_d: list[float] = []
    all_vsum: list[float] = []
    v1_d: list[float] = []
    v1_vsum: list[float] = []

    for sid in sorted(by_prob.keys()):
        segs = sorted(by_prob[sid], key=lambda x: int(x.get("dialogue_idx", 0)))
        if len(segs) != 2:
            exclusions["dialogue_count_not_2"] += 1
            continue

        v_cnt = variant_count_by_sid.get(sid)
        if v_cnt is None or int(v_cnt) < 1:
            exclusions["missing_or_zero_variant_count"] += 1
            continue
        v_cnt = int(v_cnt)
        n_attempts = 16 * v_cnt
        if n_attempts <= 1:
            exclusions["invalid_n_attempts"] += 1
            continue

        m0_raw = segs[0].get("mean_post_rate")
        m1_raw = segs[1].get("mean_post_rate")
        dt0_raw = segs[0].get("mean_delta_transfer")
        dt1_raw = segs[1].get("mean_delta_transfer")
        if m0_raw is None or m1_raw is None or dt0_raw is None or dt1_raw is None:
            exclusions["missing_post_or_delta"] += 1
            continue

        m0 = float(m0_raw)
        m1 = float(m1_raw)
        dt0 = float(dt0_raw)
        dt1 = float(dt1_raw)

        # Consistency check 1: m * N must be an integer
        c0 = m0 * n_attempts
        c1 = m1 * n_attempts
        if abs(c0 - round(c0)) > int_tol or abs(c1 - round(c1)) > int_tol:
            exclusions["m_times_N_not_integer"] += 1
            continue

        # Consistency check 2: (dt0 - dt1) must equal d = (m0 - m1)
        d = m0 - m1
        dt_diff = dt0 - dt1
        if abs(dt_diff - d) > delta_tol:
            exclusions["delta_diff_mismatch_post_diff"] += 1
            continue

        v0 = m0 * (1.0 - m0) / (n_attempts - 1)
        v1 = m1 * (1.0 - m1) / (n_attempts - 1)
        v_sum = v0 + v1

        v_hist[v_cnt] += 1
        all_d.append(d)
        all_vsum.append(v_sum)
        if v_cnt == 1:
            v1_d.append(d)
            v1_vsum.append(v_sum)

    full_res = _bootstrap_r(all_d, all_vsum, n_bootstrap=n_bootstrap, seed=seed)
    v1_res = _bootstrap_r(v1_d, v1_vsum, n_bootstrap=n_bootstrap, seed=seed)

    ci_low = full_res.get("ci_low")
    if ci_low is not None and float(ci_low) > 0.0:
        status = "CRITERION1_PASS"
        verdict = "full_ci_low_gt_0_criterion1_passed"
    else:
        status = "CRITERION1_INCONCLUSIVE"
        verdict = "full_ci_low_le_0_inconclusive_user_decides_gpu_rescore"

    return {
        "status": status,
        "verdict": verdict,
        "n_total_rows": len(rows),
        "n_total_problems": len(by_prob),
        "n_valid_problems": len(all_d),
        "n_excluded_problems": len(by_prob) - len(all_d),
        "exclusions": dict(sorted(exclusions.items())),
        "variant_count_distribution": {str(k): int(v) for k, v in sorted(v_hist.items())},
        "full_set": full_res,
        "v_eq_1_subset": v1_res,
    }


def read_t052_recorded_failures(t052_run_dir: Path) -> dict[str, Any]:
    """Read T-052 recorded call/failure counts from stage2/stage1 synth summaries (read-only)."""
    out: dict[str, Any] = {}
    for name in ("stage2_synth_summary.json", "stage1_synth_summary.json"):
        p = t052_run_dir / name
        if p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8"))
            out[name] = {
                "calls": obj.get("calls"),
                "failures": obj.get("failures"),
                "fail_rate": obj.get("fail_rate"),
            }
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="T-081 Stage 0 Rework 1: CPU conservative estimator for Criterion 1"
    )
    ap.add_argument("--synth-jsonl", required=True, help="Path to train_synth_b1.jsonl")
    ap.add_argument("--t052-run-dir", default="", help="T-052 run dir for recorded failure counts")
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args(argv)

    p = Path(args.synth_jsonl)
    if not p.is_file():
        print("status: MISSING_INPUT")
        print("rc: 2")
        print("calls: 0")
        print("failures: 1")
        return 2

    from training.cs_bsp_t052.dataset_train_pool import load_clean_train_pool

    clean_pool, pool_meta = load_clean_train_pool(verify_sha256=True)
    v_map: dict[str, int] = {
        str(prob["source_id"]): len(prob.get("variants") or [])
        for prob in clean_pool
    }

    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    res = estimate_split_half_cpu(
        rows,
        v_map,
        n_bootstrap=int(args.n_bootstrap),
        seed=int(args.seed),
    )
    res["train_pool_n_problems"] = len(clean_pool)
    res["train_pool_meta_keys"] = sorted(pool_meta.keys())
    if args.t052_run_dir:
        res["t052_recorded_failures"] = read_t052_recorded_failures(Path(args.t052_run_dir))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(res, indent=2, sort_keys=True))
    fs = res["full_set"]
    v1 = res["v_eq_1_subset"]
    print(f"status: {res['status']}")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"n_valid_problems: {res['n_valid_problems']}")
    print(f"n_excluded_problems: {res['n_excluded_problems']}")
    print(f"cpu_r_full: {fs['r']}")
    print(f"cpu_ci_low_full: {fs['ci_low']}")
    print(f"cpu_ci_high_full: {fs['ci_high']}")
    print(f"n_valid_problems_v1: {v1['n_problems']}")
    print(f"cpu_r_v1: {v1['r']}")
    print(f"cpu_ci_low_v1: {v1['ci_low']}")
    print(f"cpu_ci_high_v1: {v1['ci_high']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
