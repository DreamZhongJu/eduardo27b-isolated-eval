"""Stage 0: Compute per-source direction gaps and generate 3-direction stream_train inputs.

Privacy guarantee:
- NEVER prints or logs problem statements, reference answers, or individual source_ids.
- Output source JSONL files are created with 0600 permissions inside run_dir.
- Summary JSON and stdout contain ONLY counts, rates, and SHA-256 digests.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from tools.qwen4_datagen.dedup import (
    _as_nonempty_str,
    _parse_extra_info,
    extract_t041_excluded_train_ids,
    load_parquet_or_jsonl_rows,
    problem_text_hash,
)

BANDS = ("easier", "mixed", "harder")
EXPECTED_T031_SHA256_PREFIX = "a031276f"
EXPECTED_T023_SHA256_PREFIX = "9ff8449b"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_smoothed_p_and_b(n_correct: int, n_scored: int = 16) -> Tuple[float, float]:
    if n_scored <= 0:
        raise ValueError(f"n_scored must be positive, got {n_scored}")
    if n_correct < 0 or n_correct > n_scored:
        raise ValueError(f"n_correct ({n_correct}) out of [0, {n_scored}]")
    p = (n_correct + 0.5) / (n_scored + 1.0)
    b = math.log((1.0 - p) / p)
    return p, b


def classify_delta_b(delta_b: float) -> str:
    if delta_b <= -1.0:
        return "easier"
    if delta_b >= 1.0:
        return "harder"
    return "mixed"


def _write_private_text(path: Path, text: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{path.name}-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _extract_source_ids_and_hashes(rows: Sequence[Dict[str, Any]]) -> Tuple[List[str], Dict[str, Dict[str, Any]], Set[str]]:
    order: List[str] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    orig_hashes: Set[str] = set()
    for row in rows:
        ei = _parse_extra_info(row.get("extra_info"))
        sid = _as_nonempty_str(ei.get("source_id") if ei.get("source_id") is not None else row.get("source_id"))
        prob = _as_nonempty_str(
            ei.get("problem")
            if ei.get("problem") is not None
            else (row.get("source_problem") if row.get("source_problem") is not None else row.get("problem"))
        )
        ans = _as_nonempty_str(
            ei.get("answer")
            if ei.get("answer") is not None
            else (row.get("source_answer") if row.get("source_answer") is not None else row.get("answer"))
        )
        if not sid or not prob or not ans:
            raise ValueError("Missing source_id, problem, or answer in dataset row")
        if sid in by_id:
            raise ValueError(f"Duplicate source_id in dataset: {sid}")
        order.append(sid)
        by_id[sid] = {
            "source_id": sid,
            "problem": prob,
            "answer": ans,
            "source_row_index": row.get("source_row_index") if row.get("source_row_index") is not None else ei.get("source_row_index"),
        }
        orig_hashes.add(problem_text_hash(prob))
    return order, by_id, orig_hashes


def _load_t031_pretest(path: Path, expected_prefix: Optional[str]) -> Tuple[Dict[str, Tuple[float, float]], str]:
    sha = sha256_file(path)
    if expected_prefix and not sha.startswith(expected_prefix.lower()):
        raise ValueError(f"T-031 SHA-256 prefix mismatch: got={sha[:12]} expected={expected_prefix}")
    out: Dict[str, Tuple[float, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sid = str(r["source_id"])
            p, b = compute_smoothed_p_and_b(int(r["n_correct_hybrid"]), int(r["n_scored"]))
            out[sid] = (p, b)
    return out, sha


def _load_t023_measured(path: Path, expected_prefix: Optional[str]) -> Tuple[Dict[str, Dict[str, Any]], str]:
    sha = sha256_file(path)
    if expected_prefix and not sha.startswith(expected_prefix.lower()):
        raise ValueError(f"T-023 SHA-256 prefix mismatch: got={sha[:12]} expected={expected_prefix}")
    out: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out[str(r["source_id"])] = r
    return out, sha


def run_gap_analysis(
    *,
    train_path: Path,
    val_path: Path,
    t041_matched_ids_path: Path,
    t031_pretest_path: Path,
    t023_measured_path: Path,
    out_dir: Path,
    expected_t031_prefix: Optional[str] = EXPECTED_T031_SHA256_PREFIX,
    expected_t023_prefix: Optional[str] = EXPECTED_T023_SHA256_PREFIX,
    trial_per_band: int = 0,
    trial_seed: int = 42,
) -> Dict[str, Any]:
    os.umask(0o077)
    train_rows = load_parquet_or_jsonl_rows(train_path)
    val_rows = load_parquet_or_jsonl_rows(val_path)
    train_order, train_by_id, train_hashes = _extract_source_ids_and_hashes(train_rows)
    _val_order, val_by_id, val_hashes = _extract_source_ids_and_hashes(val_rows)

    # Anti-leakage assertion 1: training pool and dev set must be strictly disjoint.
    id_overlap = set(train_by_id.keys()) & set(val_by_id.keys())
    if id_overlap:
        raise AssertionError(f"Train pool and dev set share {len(id_overlap)} source_ids")
    hash_overlap = train_hashes & val_hashes
    if hash_overlap:
        raise AssertionError(f"Train pool and dev set share {len(hash_overlap)} exact problem texts")

    excluded_ids, t041_meta = extract_t041_excluded_train_ids(t041_matched_ids_path)
    excluded_in_train = [sid for sid in train_order if sid in excluded_ids]
    pool_ids = [sid for sid in train_order if sid not in excluded_ids]

    t031_map, t031_sha = _load_t031_pretest(t031_pretest_path, expected_t031_prefix)
    t023_map, t023_sha = _load_t023_measured(t023_measured_path, expected_t023_prefix)

    missing_count_hist: Counter = Counter()
    band_gap_sids: Dict[str, List[str]] = {b: [] for b in BANDS}
    existing_variant_counts: Counter = Counter()
    existing_band_total = 0

    for sid in pool_ids:
        if sid not in t031_map:
            raise KeyError(f"source_id missing from T-031 source_pretest_measured: {sid}")
        if sid not in t023_map:
            raise KeyError(f"source_id missing from T-023 routeA_stage2_measured: {sid}")
        _p_orig, b_orig = t031_map[sid]
        t023_row = t023_map[sid]
        covered: Set[str] = set()
        for var in t023_row.get("variants") or []:
            n_hyb = int(var["n_correct_hybrid"])
            n_sc = int(var.get("n_scored", 16))
            _p_var, b_var = compute_smoothed_p_and_b(n_hyb, n_sc)
            band = classify_delta_b(b_var - b_orig)
            covered.add(band)
            existing_variant_counts[band] += 1
            existing_band_total += 1
        missing = [b for b in BANDS if b not in covered]
        missing_count_hist[len(missing)] += 1
        for b in missing:
            band_gap_sids[b].append(sid)

    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    input_files: Dict[str, Dict[str, Any]] = {}

    # Deterministic unique integer source_row_index per file (sorted by source_id).
    sorted_pool = sorted(pool_ids)
    pool_row_index = {sid: idx for idx, sid in enumerate(sorted_pool)}

    for band in BANDS:
        lines: List[str] = []
        for sid in sorted(band_gap_sids[band]):
            src = train_by_id[sid]
            t023_row = t023_map[sid]
            raw_ridx = src.get("source_row_index")
            if raw_ridx is None:
                raw_ridx = t023_row.get("source_row_index")
            ridx = int(raw_ridx) if isinstance(raw_ridx, int) and not isinstance(raw_ridx, bool) else pool_row_index[sid]
            rec = {
                "source_id": sid,
                "source_row_index": ridx,
                "source_split": "train",
                "problem": src["problem"],
                "answer": src["answer"],
                "direction_band": band,
                "paper_transfers": [],
            }
            lines.append(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))
        # Ensure source_row_index uniqueness even if upstream had collisions.
        seen_ridx: Set[int] = set()
        dedup_lines: List[str] = []
        for idx, raw_line in enumerate(lines):
            rec = json.loads(raw_line)
            if rec["source_row_index"] in seen_ridx:
                rec["source_row_index"] = pool_row_index[rec["source_id"]]
                if rec["source_row_index"] in seen_ridx:
                    rec["source_row_index"] = idx + 1_000_000
            seen_ridx.add(rec["source_row_index"])
            dedup_lines.append(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))

        band_path = inputs_dir / f"sources_{band}.jsonl"
        payload_text = ("\n".join(dedup_lines) + "\n") if dedup_lines else ""
        _write_private_text(band_path, payload_text)
        input_files[band] = {
            "path": str(band_path),
            "count": len(dedup_lines),
            "sha256": sha256_file(band_path),
        }

    trial_files: Dict[str, Dict[str, Any]] = {}
    if trial_per_band > 0:
        rng = random.Random(trial_seed)
        trial_dir = out_dir / "trial_inputs"
        trial_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        for band in BANDS:
            full_lines = (inputs_dir / f"sources_{band}.jsonl").read_text(encoding="utf-8").splitlines()
            k = min(trial_per_band, len(full_lines))
            sampled = [full_lines[i] for i in sorted(rng.sample(range(len(full_lines)), k))]
            tpath = trial_dir / f"trial_sources_{band}.jsonl"
            _write_private_text(tpath, ("\n".join(sampled) + "\n") if sampled else "")
            trial_files[band] = {
                "path": str(tpath),
                "count": len(sampled),
                "sha256": sha256_file(tpath),
            }

    summary = {
        "train_total_rows": len(train_order),
        "val_total_rows": len(val_by_id),
        "train_val_disjoint_verified": True,
        "t041_excluded_unique_ids": len(excluded_ids),
        "t041_excluded_in_train_pool": len(excluded_in_train),
        "t041_by_left_unique_ids": t041_meta["by_left_unique_ids"],
        "t041_by_left_hit_rows": t041_meta["by_left_hit_rows"],
        "remaining_pool_sources": len(pool_ids),
        "existing_variants_classified": {
            "total": existing_band_total,
            "easier": existing_variant_counts["easier"],
            "mixed": existing_variant_counts["mixed"],
            "harder": existing_variant_counts["harder"],
        },
        "missing_direction_count_hist": {
            "missing_0": missing_count_hist[0],
            "missing_1": missing_count_hist[1],
            "missing_2": missing_count_hist[2],
            "missing_3": missing_count_hist[3],
        },
        "gaps_by_band": {b: len(band_gap_sids[b]) for b in BANDS},
        "total_gaps": sum(len(band_gap_sids[b]) for b in BANDS),
        "t031_pretest_sha256": t031_sha,
        "t023_measured_sha256": t023_sha,
        "input_files": input_files,
        "trial_files": trial_files,
    }
    _write_private_text(
        out_dir / "gaps_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_base = Path(os.environ.get("PRO5000_BASE", str(Path.home() / "bzhang" / "a_group_pro5000")))
    ap = argparse.ArgumentParser(description="T-046 Stage 0 CPU gap analysis and input builder.")
    ap.add_argument("--base", type=Path, default=default_base)
    ap.add_argument("--train-path", type=Path, default=None)
    ap.add_argument("--val-path", type=Path, default=None)
    ap.add_argument("--t041-matched-ids", type=Path, default=None)
    ap.add_argument("--t031-pretest", type=Path, default=None)
    ap.add_argument("--t023-measured", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--trial-per-band", type=int, default=10)
    ap.add_argument("--trial-seed", type=int, default=42)
    ap.add_argument("--skip-sha-prefix-check", action="store_true")
    args = ap.parse_args(argv)

    base = args.base
    summary = run_gap_analysis(
        train_path=args.train_path or (base / "data" / "routeA2_t035" / "train.parquet"),
        val_path=args.val_path or (base / "data" / "routeA2_t035" / "val.parquet"),
        t041_matched_ids_path=args.t041_matched_ids or (base / "runs" / "t041_overlap_20261205_v1" / "matched_ids_private.json"),
        t031_pretest_path=args.t031_pretest or (base / "runs" / "t031_stage2_20261128_095549" / "source_pretest_measured.jsonl"),
        t023_measured_path=args.t023_measured or (base / "runs" / "t023_stage2_20261125_163319" / "routeA_stage2_measured.jsonl"),
        out_dir=args.out_dir,
        expected_t031_prefix=None if args.skip_sha_prefix_check else EXPECTED_T031_SHA256_PREFIX,
        expected_t023_prefix=None if args.skip_sha_prefix_check else EXPECTED_T023_SHA256_PREFIX,
        trial_per_band=args.trial_per_band,
        trial_seed=args.trial_seed,
    )
    h = summary["missing_direction_count_hist"]
    g = summary["gaps_by_band"]
    print(f"train_total_rows: {summary['train_total_rows']}")
    print(f"t041_excluded_in_train_pool: {summary['t041_excluded_in_train_pool']}")
    print(f"remaining_pool_sources: {summary['remaining_pool_sources']}")
    print(f"missing_0_sources: {h['missing_0']}")
    print(f"missing_1_sources: {h['missing_1']}")
    print(f"missing_2_sources: {h['missing_2']}")
    print(f"missing_3_sources: {h['missing_3']}")
    print(f"gap_easier: {g['easier']}")
    print(f"gap_mixed: {g['mixed']}")
    print(f"gap_harder: {g['harder']}")
    print(f"gap_total: {summary['total_gaps']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
