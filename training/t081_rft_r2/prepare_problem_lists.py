"""T-081 problem list generator & strict source_id validator (Inbox #7 Item 2).

Generates and verifies problem lists strictly by ``source_id`` set membership (NEVER by filename):
  1. ``stage1``: T-053 training-split qualified problems (excluding A7 5% validation split,
     Dev-100, and Dev-500 with hard zero-overlap assertions).
  2. ``stage3-dev500``: Dev-500 problems locked to ``2e670a0d...`` SHA-256 (500 unique IDs),
     asserting 903 self-built variants (T-023) and 500 author variants (train parquet
     ``transfer_problem`` / ``pre_solve_rate_transfer_problem``, aligned with T-061 Stage 3).
  3. ``stage3-dev100-smoke``: Dev-100 problems for Stage 3 smoke testing only (zero overlap
     with Dev-500).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t053.sft_data_27b import _eligible_segment, split_train_val
from training.t081_rft_r2.dev500_audit import LOCKED_DEV500_IDS_SHA256, sha256_file


def _write_jsonl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_stage1_problem_ids(
    problem_ids: Sequence[str],
    *,
    a7_val_ids: Sequence[str],
    dev100_ids: Sequence[str],
    dev500_ids: Sequence[str],
    expected_count: Optional[int] = None,
) -> dict[str, Any]:
    """Hard-assert Stage 1 problem IDs have zero overlap with A7 val, Dev-100, and Dev-500."""
    p_set = {str(x).strip() for x in problem_ids if str(x).strip()}
    v_set = {str(x).strip() for x in a7_val_ids if str(x).strip()}
    d100 = {str(x).strip() for x in dev100_ids if str(x).strip()}
    d500 = {str(x).strip() for x in dev500_ids if str(x).strip()}

    errors: list[str] = []
    if len(p_set) != len(problem_ids):
        errors.append(f"duplicate_problem_ids: {len(problem_ids) - len(p_set)}")
    if expected_count is not None and len(p_set) != int(expected_count):
        errors.append(f"problem_count_mismatch: got {len(p_set)}, expected {expected_count}")
    if p_set & v_set:
        errors.append(f"overlap_with_a7_val: {len(p_set & v_set)}")
    if p_set & d100:
        errors.append(f"overlap_with_dev100: {len(p_set & d100)}")
    if p_set & d500:
        errors.append(f"overlap_with_dev500: {len(p_set & d500)}")
    if errors:
        raise ValueError("STAGE1_PROBLEM_LIST_INVALID: " + "; ".join(errors))
    return {
        "ok": True,
        "n_problems": len(p_set),
        "overlap_a7_val": 0,
        "overlap_dev100": 0,
        "overlap_dev500": 0,
    }


def verify_stage3_problem_ids(
    problems: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    dev100_ids: Optional[Sequence[str]] = None,
    dev500_ids: Optional[Sequence[str]] = None,
    expect_dev500_sb_variants: int = 903,
    expect_dev500_author_variants: int = 500,
) -> dict[str, Any]:
    """Verify Stage 3 problem list strictly by ``source_id`` set membership (NEVER by filename)."""
    sids = [str(p.get("source_id", "")).strip() for p in problems]
    sid_set = {x for x in sids if x}
    if len(sid_set) != len(problems):
        raise ValueError("duplicate_or_empty_source_id in Stage 3 problem list")

    d100 = {str(x).strip() for x in (dev100_ids or []) if str(x).strip()}
    d500 = {str(x).strip() for x in (dev500_ids or []) if str(x).strip()}

    if mode == "smoke":
        if not d100:
            raise ValueError("Stage 3 smoke requires allowed Dev-100 source_id set for ID verification")
        not_in_d100 = sid_set - d100
        if not_in_d100:
            raise ValueError(f"STAGE3_SMOKE_FORBIDDEN_IDS: {len(not_in_d100)} problem(s) not in Dev-100")
        if d500 and (sid_set & d500):
            raise ValueError(f"STAGE3_SMOKE_DEV500_COLLISION: {len(sid_set & d500)} problem(s) in Dev-500")
        return {
            "ok": True,
            "mode": "smoke",
            "n_problems": len(sid_set),
            "all_in_dev100": True,
            "overlap_dev500": 0,
        }

    # Formal full mode: strictly Dev-500 (500 IDs, 903 self-built variants, 500 author variants)
    errors: list[str] = []
    if len(sid_set) != 500:
        errors.append(f"dev500_count_mismatch: got {len(sid_set)}, expected 500")
    if d500 and sid_set != d500:
        errors.append(
            f"dev500_id_set_mismatch: missing={len(d500 - sid_set)}, extra={len(sid_set - d500)}"
        )
    if d100 and (sid_set & d100):
        errors.append(f"dev500_dev100_overlap: {len(sid_set & d100)}")

    n_sb = sum(len(p.get("selfbuilt_variants") or []) for p in problems)
    n_au = sum(1 for p in problems if p.get("author_variant") is not None)
    if n_sb != int(expect_dev500_sb_variants):
        errors.append(f"selfbuilt_variant_count_mismatch: got {n_sb}, expected {expect_dev500_sb_variants}")
    if n_au != int(expect_dev500_author_variants):
        errors.append(f"author_variant_count_mismatch: got {n_au}, expected {expect_dev500_author_variants}")

    if errors:
        raise ValueError("STAGE3_DEV500_INVALID: " + "; ".join(errors))
    return {
        "ok": True,
        "mode": "full",
        "n_problems": len(sid_set),
        "n_selfbuilt_variants": n_sb,
        "n_author_variants": n_au,
    }


def build_stage1_problem_list(
    *,
    t052_synth_rows: Sequence[Mapping[str, Any]],
    clean_train_pool: Sequence[Mapping[str, Any]],
    dev100_ids: Sequence[str],
    dev500_ids: Sequence[str],
    val_share: float = 0.05,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Derive Stage 1 problems from T-053 qualified training split (excluding A7 5% val split)."""
    # Reproduce T-053 segment-level qualified problem set & train/val split (seed=42, val_share=0.05)
    qual_rows = [r for r in t052_synth_rows if _eligible_segment(r)]
    train_ex, val_ex = split_train_val(qual_rows, val_share=val_share, seed=seed)
    a7_train_sids = sorted({str(r["source_id"]) for r in train_ex})
    a7_val_sids = sorted({str(r["source_id"]) for r in val_ex})

    pool_by_sid = {str(p["source_id"]): dict(p) for p in clean_train_pool}
    missing = [s for s in a7_train_sids if s not in pool_by_sid]
    if missing:
        raise ValueError(f"Missing {len(missing)} A7 train source_ids in clean_train_pool")

    selected = [pool_by_sid[s] for s in a7_train_sids]
    check = verify_stage1_problem_ids(
        a7_train_sids,
        a7_val_ids=a7_val_sids,
        dev100_ids=dev100_ids,
        dev500_ids=dev500_ids,
    )
    meta = {
        **check,
        "a7_qualified_total_problems": len(a7_train_sids) + len(a7_val_sids),
        "a7_train_problems": len(a7_train_sids),
        "a7_val_problems_excluded": len(a7_val_sids),
    }
    return selected, a7_val_sids, meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-081 problem list generator & ID verifier (CPU only)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1", help="Generate Stage 1 A7-train-split problem list")
    p1.add_argument("--t052-synth-jsonl", required=True)
    p1.add_argument("--dev500-jsonl", required=True)
    p1.add_argument("--out-jsonl", required=True)
    p1.add_argument("--out-ids-json", required=True)

    p3 = sub.add_parser("stage3-dev500", help="Generate Stage 3 Dev-500 problem list (903 SB + 500 Author)")
    p3.add_argument("--dev500-jsonl", required=True)
    p3.add_argument("--out-jsonl", required=True)
    p3.add_argument("--out-ids-json", required=True)

    p3s = sub.add_parser("stage3-dev100-smoke", help="Generate Stage 3 Dev-100 smoke problem list")
    p3s.add_argument("--base", required=True)
    p3s.add_argument("--out-jsonl", required=True)
    p3s.add_argument("--out-ids-json", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "stage1":
        from training.cs_bsp_t052.dataset_train_pool import load_clean_train_pool, load_parquet_problems
        from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET

        synth_rows = [
            json.loads(ln)
            for ln in Path(args.t052_synth_jsonl).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        dev500_rows = [
            json.loads(ln)
            for ln in Path(args.dev500_jsonl).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        dev500_ids = [str(r["source_id"]) for r in dev500_rows]
        clean_pool, _ = load_clean_train_pool(verify_sha256=True)
        val_probs = load_parquet_problems(DEFAULT_T026_VAL_PARQUET, expected_sha256=None)
        dev100_ids = [str(p["source_id"]) for p in val_probs]

        selected, a7_val_ids, meta = build_stage1_problem_list(
            t052_synth_rows=synth_rows,
            clean_train_pool=clean_pool,
            dev100_ids=dev100_ids,
            dev500_ids=dev500_ids,
        )
        sha = _write_jsonl_0600(Path(args.out_jsonl), selected)
        Path(args.out_ids_json).write_text(
            json.dumps(
                {
                    "problem_ids": [str(p["source_id"]) for p in selected],
                    "a7_val_ids": a7_val_ids,
                    "dev100_ids": dev100_ids,
                    "dev500_ids": dev500_ids,
                    "meta": meta,
                    "out_jsonl_sha256": sha,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        print("status: STAGE1_PROBLEMS_READY")
        print("rc: 0")
        print(f"n_problems: {meta['n_problems']}")
        print(f"out_jsonl_sha256: {sha}")
        return 0

    if args.cmd == "stage3-dev500":
        import pandas as pd
        from training.cs_bsp_t052.dataset_train_pool import load_clean_train_pool
        from training.routeA2_train.prepare_parquet import DEFAULT_T026_TRAIN_PARQUET

        d500_p = Path(args.dev500_jsonl)
        d500_sha = sha256_file(d500_p)
        if d500_sha != LOCKED_DEV500_IDS_SHA256:
            raise ValueError(f"dev500_ids.jsonl SHA-256 mismatch: {d500_sha} != {LOCKED_DEV500_IDS_SHA256}")
        d500_ids = [
            str(json.loads(ln)["source_id"])
            for ln in d500_p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        clean_pool, _ = load_clean_train_pool(verify_sha256=True)
        pool_by_sid = {str(p["source_id"]): dict(p) for p in clean_pool}

        # Author track from train parquet (transfer_problem, pre_solve_rate_transfer_problem) per T-061 Stage 3
        df = pd.read_parquet(DEFAULT_T026_TRAIN_PARQUET)
        author_by_sid: dict[str, dict[str, Any]] = {}
        for i in range(len(df)):
            row = df.iloc[i]
            ei = row["extra_info"] if isinstance(row["extra_info"], dict) else json.loads(str(row["extra_info"]))
            sid = str(ei.get("source_id", i))
            tp = ei.get("transfer_problem") or row.get("transfer_problem")
            ta = ei.get("transfer_answer") or row.get("transfer_answer") or ei.get("answer")
            pre = ei.get("pre_solve_rate_transfer_problem")
            if pre is None:
                pre = row.get("pre_solve_rate_transfer_problem", 0.0)
            if tp:
                author_by_sid[sid] = {
                    "variant_id": f"author_{sid}",
                    "problem": str(tp),
                    "answer": str(ta or ""),
                    "p_pre": float(pre) if pre is not None else 0.0,
                    "n_scored": 16,
                    "b": 0.0,
                }

        out_probs: list[dict[str, Any]] = []
        for sid in sorted(d500_ids):
            p = dict(pool_by_sid[sid])
            p["selfbuilt_variants"] = p.get("variants") or []
            p["author_variant"] = author_by_sid.get(sid)
            out_probs.append(p)

        meta = verify_stage3_problem_ids(out_probs, mode="full", dev500_ids=d500_ids)
        sha = _write_jsonl_0600(Path(args.out_jsonl), out_probs)
        Path(args.out_ids_json).write_text(
            json.dumps(
                {
                    "dev500_ids": sorted(d500_ids),
                    "dev500_ids_sha256": d500_sha,
                    "meta": meta,
                    "out_jsonl_sha256": sha,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        print("status: STAGE3_DEV500_PROBLEMS_READY")
        print("rc: 0")
        print(f"n_problems: {meta['n_problems']}")
        print(f"n_selfbuilt_variants: {meta['n_selfbuilt_variants']}")
        print(f"n_author_variants: {meta['n_author_variants']}")
        print(f"out_jsonl_sha256: {sha}")
        return 0

    if args.cmd == "stage3-dev100-smoke":
        from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
        from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET

        ds = load_t051_dev100_dataset(
            base=Path(args.base),
            run_dir=Path(args.out_jsonl).parent,
            val_parquet=DEFAULT_T026_VAL_PARQUET,
            verify_sha256=True,
        )
        probs = ds["problems"]
        d100_ids = sorted(str(p["source_id"]) for p in probs)
        sha = _write_jsonl_0600(Path(args.out_jsonl), probs)
        Path(args.out_ids_json).write_text(
            json.dumps({"dev100_ids": d100_ids, "out_jsonl_sha256": sha}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print("status: STAGE3_DEV100_SMOKE_READY")
        print("rc: 0")
        print(f"n_problems: {len(probs)}")
        print(f"out_jsonl_sha256: {sha}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
