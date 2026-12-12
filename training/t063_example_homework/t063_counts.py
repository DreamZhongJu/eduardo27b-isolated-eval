"""T-063 stage-0 counting: how many dev problems and homework variants each line has.

Runs on Pro 5000 (the dev parquet, the verified reference solutions and the author
transfer lookup live there). Prints counts and distributions only, never problem
text, and refuses test-set paths.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t063_example_homework.t063_core import assert_no_text_leak, assert_paths_safe


def summarize_lines(
    *,
    problems: Sequence[Mapping[str, Any]],
    ref_sids: Sequence[str],
    author_lookup: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Counts for the two homework lines over the problems that have a verified reference solution."""
    ref = {str(s) for s in ref_sids}
    by_sid = {str(p["source_id"]): p for p in problems}
    dev_ids = [sid for sid in by_sid if sid in ref]

    self_counts = {sid: len(by_sid[sid].get("variants") or []) for sid in dev_ids}
    self_ids = sorted(sid for sid, n in self_counts.items() if n > 0)
    author_ids = sorted(sid for sid in dev_ids if sid in author_lookup)
    both = sorted(set(self_ids) & set(author_ids))

    hist = Counter(self_counts[sid] for sid in dev_ids)
    return {
        "val_rows_loaded": len(by_sid),
        "ref_solution_problems": len(ref),
        "dev_problems_with_ref_solution": len(dev_ids),
        "self_built_problems_with_variants": len(self_ids),
        "self_built_variants_total": sum(self_counts[sid] for sid in self_ids),
        "self_built_variants_per_problem_hist": {str(k): int(v) for k, v in sorted(hist.items())},
        "self_built_variants_per_problem_min": (min(self_counts[sid] for sid in self_ids) if self_ids else 0),
        "self_built_variants_per_problem_max": (max(self_counts[sid] for sid in self_ids) if self_ids else 0),
        "author_problems_with_variant": len(author_ids),
        "author_variants_total": len(author_ids),
        "both_lines_problems": len(both),
        "self_built_only_problems": len(set(self_ids) - set(author_ids)),
        "author_only_problems": len(set(author_ids) - set(self_ids)),
        "problems_without_any_variant": len(dev_ids) - len(set(self_ids) | set(author_ids)),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-063 stage-0 line counts (counts only)")
    ap.add_argument("--val-parquet", type=Path, required=True)
    ap.add_argument("--ref-solutions-jsonl", type=Path, required=True)
    ap.add_argument("--author-lookup-json", type=Path, required=True)
    ap.add_argument("--num-problems", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    assert_paths_safe([args.val_parquet, args.ref_solutions_jsonl, args.author_lookup_json])

    from training.headroom_test.headroom_runner import load_val_problems
    from training.schema_grounded.probe_runner import load_reference_solutions

    problems, meta = load_val_problems(
        args.val_parquet, num_problems=args.num_problems, seed=args.seed, verify_sha256=True
    )
    ref_solutions = load_reference_solutions(args.ref_solutions_jsonl)
    author_lookup = json.loads(args.author_lookup_json.read_text(encoding="utf-8"))

    summary = summarize_lines(
        problems=problems, ref_sids=list(ref_solutions), author_lookup=author_lookup
    )
    summary["val_parquet_sha256"] = str(meta.get("val_parquet_sha256") or "")
    assert_no_text_leak(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
