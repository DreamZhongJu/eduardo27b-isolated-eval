"""Stage 0/2: Merge 3-direction stream_train exports, prefix IDs, and deduplicate against test/dev/existing.

Privacy guarantee: NEVER prints or logs problem statements, answers, or rollouts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from tools.qwen4_datagen.dedup import (
    TextOverlapIndex,
    extract_corpus_records,
    load_selfbuilt_bundle_records,
)
from tools.qwen4_datagen.gap_and_inputs import (
    BANDS,
    classify_delta_b,
    compute_smoothed_p_and_b,
)


def prefix_candidate_id(band: str, original_candidate_id: str) -> str:
    prefix = f"{band}-qwen4-"
    if original_candidate_id.startswith(prefix):
        return original_candidate_id
    return prefix + original_candidate_id


def merge_and_dedup_exports(
    *,
    export_paths: Dict[str, Path],
    bundle_dir: Path,
    author494_parquet: Path,
    val_path: Path,
    t031_pretest_path: Path,
    t023_measured_path: Path,
    pool_source_ids: Optional[Set[str]],
    out_jsonl: Path,
    summary_json: Path,
    input_paths: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    os.umask(0o077)

    test_dev_records: List[Tuple[str, str, str]] = []
    test_dev_records.extend(load_selfbuilt_bundle_records(bundle_dir))
    test_dev_records.extend(extract_corpus_records(author494_parquet))
    test_dev_records.extend(extract_corpus_records(val_path))
    test_dev_index = TextOverlapIndex(test_dev_records)

    b_orig_by_sid: Dict[str, float] = {}
    with t031_pretest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                _, b_o = compute_smoothed_p_and_b(int(r["n_correct_hybrid"]), int(r["n_scored"]))
                b_orig_by_sid[str(r["source_id"])] = b_o

    same_source_indices: Dict[str, TextOverlapIndex] = {}
    initial_coverage: Dict[str, Set[str]] = {}
    with t023_measured_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sid = str(r["source_id"])
            if pool_source_ids is not None and sid not in pool_source_ids:
                continue
            recs: List[Tuple[str, str, str]] = []
            cov: Set[str] = set()
            b_o = b_orig_by_sid.get(sid)
            for v in r.get("variants") or []:
                vp = str(v.get("problem") or "")
                if vp:
                    recs.append((sid, "variant", vp))
                if b_o is not None:
                    _, b_v = compute_smoothed_p_and_b(int(v["n_correct_hybrid"]), int(v.get("n_scored", 16)))
                    cov.add(classify_delta_b(b_v - b_o))
            same_source_indices[sid] = TextOverlapIndex(recs)
            initial_coverage[sid] = cov

    post_coverage: Dict[str, Set[str]] = {sid: set(cov) for sid, cov in initial_coverage.items()}

    requested_sources_by_band: Dict[str, Set[str]] = {b: set() for b in BANDS}
    if input_paths:
        for band in BANDS:
            ip = input_paths.get(band)
            if ip is not None and ip.is_file():
                with ip.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            requested_sources_by_band[band].add(str(json.loads(line)["source_id"]))

    exported_total_by_band: Dict[str, int] = {}
    complete_by_band: Dict[str, int] = {}
    accepted_by_band: Dict[str, int] = {}
    excluded_test_dev_by_band: Dict[str, int] = {}
    excluded_same_source_by_band: Dict[str, int] = {}
    excluded_non_pool_by_band: Dict[str, int] = {}
    accepted_sources_by_band: Dict[str, Set[str]] = {b: set() for b in BANDS}

    accepted_rows: List[Dict[str, Any]] = []
    seen_prefixed_ids: Set[str] = set()

    for band in BANDS:
        epath = export_paths.get(band)
        exported_total = 0
        complete_cnt = 0
        accepted_cnt = 0
        excl_td = 0
        excl_ss = 0
        excl_np = 0
        if epath is not None and epath.is_file():
            with epath.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    exported_total += 1
                    src = row["source"]
                    sid = str(src["source_id"])
                    if not input_paths:
                        requested_sources_by_band[band].add(sid)
                    cand = row["candidate"]
                    if cand.get("origin") != "self_generated" or not row.get("complete"):
                        continue
                    complete_cnt += 1
                    if pool_source_ids is not None and sid not in pool_source_ids:
                        excl_np += 1
                        continue
                    q_text = str(cand.get("question") or "")
                    td_hit, _ = test_dev_index.is_overlap(q_text)
                    if td_hit:
                        excl_td += 1
                        continue
                    ss_idx = same_source_indices.setdefault(sid, TextOverlapIndex([]))
                    ss_hit, _ = ss_idx.is_overlap(q_text)
                    if ss_hit:
                        excl_ss += 1
                        continue
                    ss_idx.add_text(q_text)

                    orig_cid = str(cand["candidate_id"])
                    new_cid = prefix_candidate_id(band, orig_cid)
                    if new_cid in seen_prefixed_ids:
                        raise ValueError(f"Duplicate prefixed candidate_id: {new_cid}")
                    seen_prefixed_ids.add(new_cid)

                    new_row = json.loads(json.dumps(row, ensure_ascii=False))
                    new_row["candidate"]["original_candidate_id"] = orig_cid
                    new_row["candidate"]["candidate_id"] = new_cid
                    new_row["direction_band"] = band
                    n_corr = int(new_row["correct"])
                    n_kn = int(new_row["known_n"])
                    p_new, b_new = compute_smoothed_p_and_b(n_corr, n_kn)
                    new_row["p_new"] = p_new
                    new_row["b"] = b_new
                    if sid in b_orig_by_sid:
                        actual_band = classify_delta_b(b_new - b_orig_by_sid[sid])
                        new_row["measured_direction_band"] = actual_band
                        post_coverage.setdefault(sid, set()).add(actual_band)
                    accepted_rows.append(new_row)
                    accepted_cnt += 1
                    accepted_sources_by_band[band].add(sid)

        exported_total_by_band[band] = exported_total
        complete_by_band[band] = complete_cnt
        accepted_by_band[band] = accepted_cnt
        excluded_test_dev_by_band[band] = excl_td
        excluded_same_source_by_band[band] = excl_ss
        excluded_non_pool_by_band[band] = excl_np

    out_jsonl.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp_out = out_jsonl.with_name(f".tmp-{out_jsonl.name}-{os.getpid()}")
    with tmp_out.open("w", encoding="utf-8") as f:
        for r in accepted_rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.chmod(tmp_out, 0o600)
    os.replace(tmp_out, out_jsonl)

    cov_before_hist: Counter = Counter()
    cov_after_hist: Counter = Counter()
    for sid, cov in initial_coverage.items():
        cov_before_hist[len(cov)] += 1
        cov_after_hist[len(post_coverage.get(sid, cov))] += 1

    all_requested = set().union(*requested_sources_by_band.values())
    unfilled_pairs = sum(
        len(requested_sources_by_band[b] - accepted_sources_by_band[b]) for b in BANDS
    )
    sources_with_any_unfilled = len(
        set().union(*(requested_sources_by_band[b] - accepted_sources_by_band[b] for b in BANDS))
    )

    summary = {
        "exported_total_by_band": exported_total_by_band,
        "complete_by_band": complete_by_band,
        "accepted_by_band": accepted_by_band,
        "accepted_total": sum(accepted_by_band.values()),
        "excluded_test_dev_by_band": excluded_test_dev_by_band,
        "excluded_test_dev_total": sum(excluded_test_dev_by_band.values()),
        "excluded_same_source_by_band": excluded_same_source_by_band,
        "excluded_same_source_total": sum(excluded_same_source_by_band.values()),
        "excluded_non_pool_total": sum(excluded_non_pool_by_band.values()),
        "unfilled_direction_gaps": unfilled_pairs,
        "sources_with_any_unfilled_gap": sources_with_any_unfilled,
        "requested_unique_sources": len(all_requested),
        "coverage_before_hist": {str(k): cov_before_hist[k] for k in range(4)},
        "coverage_after_hist": {str(k): cov_after_hist[k] for k in range(4)},
        "out_jsonl": str(out_jsonl),
        "out_jsonl_sha256": hashlib.sha256(out_jsonl.read_bytes()).hexdigest(),
    }
    tmp_sum = summary_json.with_name(f".tmp-{summary_json.name}-{os.getpid()}")
    tmp_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp_sum, 0o600)
    os.replace(tmp_sum, summary_json)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_base = Path(os.environ.get("PRO5000_BASE", str(Path.home() / "bzhang" / "a_group_pro5000")))
    ap = argparse.ArgumentParser(description="Merge and deduplicate T-046 3-direction exports.")
    ap.add_argument("--base", type=Path, default=default_base)
    ap.add_argument("--easier-export", type=Path, required=True)
    ap.add_argument("--mixed-export", type=Path, required=True)
    ap.add_argument("--harder-export", type=Path, required=True)
    ap.add_argument("--easier-input", type=Path, default=None)
    ap.add_argument("--mixed-input", type=Path, default=None)
    ap.add_argument("--harder-input", type=Path, default=None)
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument("--author494-parquet", type=Path, default=None)
    ap.add_argument("--val-path", type=Path, default=None)
    ap.add_argument("--t031-pretest", type=Path, default=None)
    ap.add_argument("--t023-measured", type=Path, default=None)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path, required=True)
    args = ap.parse_args(argv)

    base = args.base
    in_paths = {
        b: p
        for b, p in (
            ("easier", args.easier_input),
            ("mixed", args.mixed_input),
            ("harder", args.harder_input),
        )
        if p is not None
    }
    summary = merge_and_dedup_exports(
        export_paths={
            "easier": args.easier_export,
            "mixed": args.mixed_export,
            "harder": args.harder_export,
        },
        bundle_dir=args.bundle_dir or (base / "t021_bundle"),
        author494_parquet=args.author494_parquet or (base / "data" / "author494_eval" / "test.parquet"),
        val_path=args.val_path or (base / "data" / "routeA2_t035" / "val.parquet"),
        t031_pretest_path=args.t031_pretest or (base / "runs" / "t031_stage2_20261128_095549" / "source_pretest_measured.jsonl"),
        t023_measured_path=args.t023_measured or (base / "runs" / "t023_stage2_20261125_163319" / "routeA_stage2_measured.jsonl"),
        pool_source_ids=None,
        out_jsonl=args.out_jsonl,
        summary_json=args.summary_json,
        input_paths=in_paths or None,
    )
    print(f"accepted_total: {summary['accepted_total']}")
    print(f"excluded_test_dev_total: {summary['excluded_test_dev_total']}")
    print(f"excluded_same_source_total: {summary['excluded_same_source_total']}")
    print(f"unfilled_direction_gaps: {summary['unfilled_direction_gaps']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
