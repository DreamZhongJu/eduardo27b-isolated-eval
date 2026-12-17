"""Problem-clustered paired bootstrap evaluation statistics for T-074 Stage 3.

Averages within each example problem first (2 lessons/problem x 100 problems
per arm), then runs 10,000 paired bootstrap resamples (seed=42) for
``GRPO - SFT`` with 95% percentile confidence intervals.

Primary metric: all-dialogue self-built ``G/W``.
Secondary metrics: plain accuracy (``p_bar_post``), author ``G``, original
problem solved rate, leakage rejection rate, teaching rejection rate, blanked
turn rate, hit-10-turns rate, token-budget-exhausted rate.

Includes the T-074 leakage guardrail check:
  if ``leak_diff > +0.03`` AND ``ci_lo > 0`` -> flag ``needs_doing_for_student_audit=True``
  (never auto-terminates route based on weak gate alone).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

DEFAULT_BOOTSTRAP_ITERS = 10000
DEFAULT_BOOTSTRAP_SEED = 42
LEAK_GUARDRAIL_DIFF = 0.03

METRICS: tuple[str, ...] = (
    "self_gw",
    "plain_acc",
    "author_g",
    "orig_solved",
    "leak_reject",
    "teach_reject",
    "blanked_rate",
    "hit_10",
    "budget_exhausted",
)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _percentile(sorted_xs: Sequence[float], q: float) -> float:
    if not sorted_xs:
        return float("nan")
    pos = q * (len(sorted_xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_xs[lo])
    frac = pos - lo
    return float(sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac)


def paired_cluster_bootstrap(
    sft_by_problem: Mapping[str, Sequence[float]],
    grpo_by_problem: Mapping[str, Sequence[float]],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Average within each problem, then paired-bootstrap ``GRPO - SFT``."""
    common_ids = sorted(set(sft_by_problem.keys()) & set(grpo_by_problem.keys()))
    if not common_ids:
        raise ValueError("No overlapping problem IDs between SFT and GRPO")
    if set(sft_by_problem.keys()) != set(grpo_by_problem.keys()):
        raise ValueError(
            f"Unpaired problem sets: SFT={len(sft_by_problem)}, GRPO={len(grpo_by_problem)}, common={len(common_ids)}"
        )

    sft_means = [_mean(sft_by_problem[pid]) for pid in common_ids]
    grpo_means = [_mean(grpo_by_problem[pid]) for pid in common_ids]
    diffs = [g - s for g, s in zip(grpo_means, sft_means)]

    n = len(common_ids)
    rng = random.Random(int(seed))
    boot_diffs: list[float] = []
    for _ in range(int(n_boot)):
        idxs = [rng.randrange(n) for _ in range(n)]
        boot_diffs.append(sum(diffs[i] for i in idxs) / n)
    boot_diffs.sort()

    return {
        "n_problems": n,
        "sft_mean": _mean(sft_means),
        "grpo_mean": _mean(grpo_means),
        "diff": _mean(diffs),
        "ci_lo": _percentile(boot_diffs, 0.025),
        "ci_hi": _percentile(boot_diffs, 0.975),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def summarize_stage3_eval(
    records: Sequence[Mapping[str, Any]],
    *,
    sft_arm: str = "SFT",
    grpo_arm: str = "GRPO",
    n_boot: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute full problem-clustered bootstrap summary across all T-074 metrics."""
    grouped: dict[str, dict[str, dict[str, list[float]]]] = {
        m: {sft_arm: defaultdict(list), grpo_arm: defaultdict(list)} for m in METRICS
    }
    arm_counts: dict[str, int] = {sft_arm: 0, grpo_arm: 0}

    for row in records:
        arm = str(row.get("arm") or row.get("condition") or "")
        if arm not in arm_counts:
            continue
        pid = str(row.get("source_id") or row.get("problem_id") or "")
        if not pid:
            raise ValueError("Eval record missing source_id/problem_id")
        arm_counts[arm] += 1
        for m in METRICS:
            if m in row and row[m] is not None:
                grouped[m][arm][pid].append(float(row[m]))

    metrics_out: dict[str, Any] = {}
    for m in METRICS:
        if grouped[m][sft_arm] and grouped[m][grpo_arm]:
            metrics_out[m] = paired_cluster_bootstrap(
                grouped[m][sft_arm],
                grouped[m][grpo_arm],
                n_boot=n_boot,
                seed=seed,
            )

    leak = metrics_out.get("leak_reject")
    needs_audit = bool(
        leak is not None
        and float(leak["diff"]) > LEAK_GUARDRAIL_DIFF
        and float(leak["ci_lo"]) > 0.0
    )

    primary = metrics_out.get("self_gw")
    if primary is None:
        direction = "missing"
    elif float(primary["ci_lo"]) > 0.0:
        direction = "positive_ci_above_zero"
    elif float(primary["ci_hi"]) < 0.0:
        direction = "negative_ci_below_zero"
    else:
        direction = "undetermined_ci_crosses_zero"

    return {
        "arm_lessons": arm_counts,
        "metrics": metrics_out,
        "primary_direction": direction,
        "leak_guardrail_triggered": needs_audit,
        "leak_guardrail_note": (
            "flag_for_doing_for_student_audit_only_do_not_auto_reject_route"
            if needs_audit
            else "within_guardrail"
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-074 Stage 3 problem-clustered bootstrap stats")
    ap.add_argument("--input-jsonl", type=Path, required=True)
    ap.add_argument("--sft-arm", default="SFT")
    ap.add_argument("--grpo-arm", default="GRPO")
    ap.add_argument("--n-boot", type=int, default=DEFAULT_BOOTSTRAP_ITERS)
    ap.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in args.input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = summarize_stage3_eval(
        rows,
        sft_arm=args.sft_arm,
        grpo_arm=args.grpo_arm,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    prim = summary["metrics"].get("self_gw", {})
    print("status: OK")
    print("rc: 0")
    print(f"calls: {len(rows)}")
    print("failures: 0")
    print(f"primary_self_gw_diff: {prim.get('diff', float('nan')):.6f}")
    print(f"primary_self_gw_ci_lo: {prim.get('ci_lo', float('nan')):.6f}")
    print(f"primary_self_gw_ci_hi: {prim.get('ci_hi', float('nan')):.6f}")
    print(f"primary_direction: {summary['primary_direction']}")
    print(f"leak_guardrail_triggered: {summary['leak_guardrail_triggered']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
