#!/usr/bin/env python3
"""Read-only P1 truncation & token-length diagnostics (Inbox #4 Item 4).

Reads existing `{model}_{benchmark}_scores.json` files produced by `p1_math_checkup.py`
(never re-runs models and never prints problem/answer text) and reports per model x benchmark:
- truncation_rate (gen_tokens >= max_new_tokens, i.e., finish_reason == "length")
- unextractable_rate (incorrect_format == 1) and unclosed_thinking_rate
- gen_tokens median and p90
- accuracy excluding truncated items (with 10,000 bootstrap 95% CI)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common_utils import (
    atomic_write_json,
    bootstrap_mean_ci,
    format_ci,
    paired_bootstrap_diff_ci,
    print_machine_summary,
)


def analyze_p1_scores(
    records: Sequence[dict[str, Any]],
    *,
    max_new_tokens: int = 8192,
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        raise ValueError("Empty P1 score records")
    toks = np.asarray([int(r["gen_tokens"]) for r in records], dtype=np.int64)
    trunc_mask = toks >= max_new_tokens
    n_trunc = int(trunc_mask.sum())
    n_unextract = sum(int(r.get("incorrect_format", 0)) for r in records)
    n_unclosed = sum(int(r.get("unclosed_thinking", 0)) for r in records)

    all_correct = [int(r["correct"]) for r in records]
    non_trunc_correct = [int(r["correct"]) for r in records if int(r["gen_tokens"]) < max_new_tokens]
    ci_all = bootstrap_mean_ci(all_correct, draws=draws, seed=seed)
    ci_non_trunc = bootstrap_mean_ci(non_trunc_correct, draws=draws, seed=seed) if non_trunc_correct else {
        "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0,
    }
    return {
        "n_total": n,
        "n_truncated": n_trunc,
        "truncation_rate": n_trunc / n,
        "n_unextractable": n_unextract,
        "unextractable_rate": n_unextract / n,
        "n_unclosed_thinking": n_unclosed,
        "unclosed_thinking_rate": n_unclosed / n,
        "gen_tokens_median": float(np.percentile(toks, 50)),
        "gen_tokens_p90": float(np.percentile(toks, 90)),
        "acc_all": ci_all["mean"],
        "acc_all_ci": [ci_all["ci_low"], ci_all["ci_high"]],
        "n_non_truncated": len(non_trunc_correct),
        "acc_excluding_truncated": ci_non_trunc["mean"],
        "acc_excluding_truncated_ci": [ci_non_trunc["ci_low"], ci_non_trunc["ci_high"]],
    }


def analyze_common_non_truncated_paired(
    records_by_model: dict[str, Sequence[dict[str, Any]]],
    model_order: Sequence[str],
    *,
    max_new_tokens: int = 8192,
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired accuracy comparison restricted to problems non-truncated across ALL models."""
    by_idx = {
        m: {int(r["problem_idx"]): r for r in records_by_model[m]}
        for m in model_order
    }
    all_idxs = sorted(set.intersection(*(set(d.keys()) for d in by_idx.values())))
    common_idxs = [
        idx
        for idx in all_idxs
        if all(int(by_idx[m][idx]["gen_tokens"]) < max_new_tokens for m in model_order)
    ]
    per_model: dict[str, Any] = {}
    vecs: dict[str, list[int]] = {}
    for m in model_order:
        v = [int(by_idx[m][idx]["correct"]) for idx in common_idxs]
        vecs[m] = v
        ci = bootstrap_mean_ci(v, draws=draws, seed=seed) if v else {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        per_model[m] = {
            "n_common_non_truncated": len(common_idxs),
            "acc": ci["mean"],
            "ci": [ci["ci_low"], ci["ci_high"]],
        }
    paired_diffs: dict[str, Any] = {}
    for i, ref_m in enumerate(model_order):
        for tgt_m in model_order[i + 1 :]:
            p = paired_bootstrap_diff_ci(vecs[ref_m], vecs[tgt_m], draws=draws, seed=seed)
            paired_diffs[f"{tgt_m}_minus_{ref_m}"] = p
    return {
        "n_total": len(all_idxs),
        "n_common_non_truncated": len(common_idxs),
        "common_non_truncated_rate": (len(common_idxs) / len(all_idxs)) if all_idxs else 0.0,
        "models": per_model,
        "paired_diffs": paired_diffs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only P1 truncation diagnostics & common non-truncated paired table")
    ap.add_argument("--p1-dir", required=True)
    ap.add_argument("--models", default="base_4b,a_group_step100,route_a_step100")
    ap.add_argument("--benchmarks", default="math500,gsm8k")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    p1_dir = Path(args.p1_dir)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]

    report: dict[str, Any] = {"per_model": {}, "common_non_truncated_paired": {}}
    summary: dict[str, Any] = {"status": "P1_TRUNC_DIAG_DONE", "rc": 0, "calls": 0, "failures": 0}
    recs_by_bench: dict[str, dict[str, list[dict[str, Any]]]] = {b: {} for b in benchmarks}

    for m in models:
        report["per_model"][m] = {}
        for b in benchmarks:
            score_path = p1_dir / f"{m}_{b}_scores.json"
            recs = json.loads(score_path.read_text(encoding="utf-8"))
            recs_by_bench[b][m] = recs
            st = analyze_p1_scores(recs, max_new_tokens=args.max_new_tokens, draws=args.draws, seed=args.seed)
            report["per_model"][m][b] = st
            summary[f"{b}_{m}_trunc"] = f"{st['truncation_rate']*100:.2f}% ({st['n_truncated']}/{st['n_total']})"
            summary[f"{b}_{m}_unextract"] = f"{st['unextractable_rate']*100:.2f}% ({st['n_unextractable']}/{st['n_total']})"
            summary[f"{b}_{m}_tok_med_p90"] = f"{st['gen_tokens_median']:.0f}/{st['gen_tokens_p90']:.0f}"
            summary[f"{b}_{m}_acc_no_trunc"] = format_ci(
                st["acc_excluding_truncated"], *st["acc_excluding_truncated_ci"], pct=True
            )

    for b in benchmarks:
        cp = analyze_common_non_truncated_paired(
            recs_by_bench[b], models, max_new_tokens=args.max_new_tokens, draws=args.draws, seed=args.seed
        )
        report["common_non_truncated_paired"][b] = cp
        summary[f"{b}_common_n"] = f"{cp['n_common_non_truncated']}/{cp['n_total']}"
        for m in models:
            ms = cp["models"][m]
            summary[f"{b}_common_{m}_acc"] = format_ci(ms["acc"], *ms["ci"], pct=True)
        for pair_key, pstats in cp["paired_diffs"].items():
            summary[f"{b}_common_{pair_key}_diff"] = format_ci(
                pstats["diff_mean"], pstats["diff_ci_low"], pstats["diff_ci_high"], pct=True
            )

    out_path = Path(args.out_json) if args.out_json else (p1_dir / "p1_truncation_diag.json")
    atomic_write_json(out_path, report)
    print_machine_summary(summary)


if __name__ == "__main__":
    main()
