"""Read-only CPU audit script: count true ``paper_transfer`` author coverage on Dev-500 (Inbox #8 Item 6).

STRICTLY READ-ONLY & AGGREGATE-ONLY:
  - Outputs ONLY counts and distributions (problem count, variant count, tier/origin counts).
  - NEVER prints problem statements, answers, or dialogue text.
  - Shipped in kit v5 for review; NOT executed on Pro 5000 until reviewer/user authorizes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t081_rft_r2.dev500_audit import LOCKED_DEV500_IDS_SHA256, sha256_file
from training.t081_rft_r2.prepare_problem_lists import is_paper_transfer_variant


def count_dev500_paper_transfer_coverage(
    *,
    dev500_ids: Sequence[str],
    t023_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Count Dev-500 ``paper_transfer`` coverage & pretest completeness from T-023 rows."""
    d500_set = {str(x).strip() for x in dev500_ids if str(x).strip()}
    t023_by_sid = {str(r["source_id"]): r for r in t023_rows}

    n_found_in_t023 = 0
    n_sb_variants = 0
    n_pt_problems = 0
    n_pt_variants = 0
    n_pt_missing_pretest = 0
    n_sb_missing_pretest = 0
    pt_per_prob_dist: Counter = Counter()
    origin_counts: Counter = Counter()
    gen_tier_counts: Counter = Counter()

    for sid in sorted(d500_set):
        row = t023_by_sid.get(sid)
        if row is None:
            pt_per_prob_dist["missing_from_t023"] += 1
            continue
        n_found_in_t023 += 1
        variants = list(row.get("variants") or [])
        n_sb_variants += len(variants)
        pt_here = 0
        for v in variants:
            origin = str(v.get("origin") or "")
            gtier = str(v.get("generation_tier") or "")
            origin_counts[origin or "<empty>"] += 1
            gen_tier_counts[gtier or "<empty>"] += 1
            has_pre = (v.get("n_correct_hybrid") is not None) and (int(v.get("n_scored", 16)) > 0)
            if not has_pre:
                n_sb_missing_pretest += 1
            if is_paper_transfer_variant(v):
                pt_here += 1
                n_pt_variants += 1
                if not has_pre:
                    n_pt_missing_pretest += 1
        if pt_here > 0:
            n_pt_problems += 1
        pt_per_prob_dist[str(pt_here)] += 1

    return {
        "n_dev500_ids": len(d500_set),
        "n_found_in_t023": n_found_in_t023,
        "n_selfbuilt_variants_total": n_sb_variants,
        "n_selfbuilt_missing_pretest": n_sb_missing_pretest,
        "n_paper_transfer_problems_covered": n_pt_problems,
        "n_paper_transfer_variants_total": n_pt_variants,
        "n_paper_transfer_missing_pretest": n_pt_missing_pretest,
        "paper_transfer_variants_per_problem_dist": dict(sorted(pt_per_prob_dist.items())),
        "origin_counts": dict(sorted(origin_counts.items())),
        "generation_tier_counts": dict(sorted(gen_tier_counts.items())),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Read-only aggregate count of Dev-500 paper_transfer coverage (0 GPU, no plaintext)"
    )
    ap.add_argument("--dev500-jsonl", required=True)
    ap.add_argument("--t023-jsonl", required=True)
    ap.add_argument("--skip-sha-check", action="store_true")
    args = ap.parse_args(argv)

    d500_p = Path(args.dev500_jsonl)
    d500_sha = sha256_file(d500_p)
    if not args.skip_sha_check and d500_sha != LOCKED_DEV500_IDS_SHA256:
        raise ValueError(f"dev500_ids.jsonl SHA-256 mismatch: {d500_sha} != {LOCKED_DEV500_IDS_SHA256}")

    dev500_ids = [
        str(json.loads(ln)["source_id"])
        for ln in d500_p.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    t023_rows = [
        json.loads(ln)
        for ln in Path(args.t023_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    res = count_dev500_paper_transfer_coverage(dev500_ids=dev500_ids, t023_rows=t023_rows)
    res["dev500_ids_sha256"] = d500_sha
    print(json.dumps(res, indent=2, sort_keys=True))
    print("status: DEV500_PAPER_TRANSFER_COUNT_DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"n_dev500_ids: {res['n_dev500_ids']}")
    print(f"n_selfbuilt_variants_total: {res['n_selfbuilt_variants_total']}")
    print(f"n_paper_transfer_problems_covered: {res['n_paper_transfer_problems_covered']}")
    print(f"n_paper_transfer_variants_total: {res['n_paper_transfer_variants_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
