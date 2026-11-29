"""Build and verify T-035 Route A-2 train/val parquet files on Pro 5000.

Reads T-023 retest pack (``9ff8449b...``) and T-026 train/val parquets
(``1e85fd0f...`` / ``9a6808ea...``):
  1. Verifies SHA-256 of all three inputs.
  2. For every row and every variant in both train (1,895 rows) and val (100 rows),
     reads ``n_correct_hybrid`` from T-023 retest pack, checks it matches any
     existing ``n_correct_hybrid`` in the parquet, and verifies row-by-row
     ``b == ln((1 - p) / p)`` with ``p = (n_correct_hybrid + 0.5) / 17``.
     Stops and raises immediately on any mismatch.
  3. Attaches unsmoothed ``p_pre = n_correct_hybrid / 16`` (and ``n_correct_hybrid``)
     to each variant in ``extra_info["variants"]`` and ``p_pre_mean`` /
     ``variants_n_correct_hybrid`` to ``extra_info``, leaving all other columns,
     prompts, row counts, and row order 100% identical to T-026.

Privacy guarantee:
    Never prints or writes problem statements, answers, or student responses
    to stdout, stderr, or summary JSON files. Only numeric counts, IDs, and
    SHA-256 hashes are emitted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from training.routeA_train.prepare_parquet import (
    DEFAULT_T023_JSONL,
    EXPECTED_T023_JSONL_SHA256,
    atomic_write_json,
    sha256_file,
)

EXPECTED_T026_TRAIN_PARQUET_SHA256 = (
    "1e85fd0f2d1282b409e8617b62591fd157b165b397aa3ad514ba3a95d1adee22"
)
EXPECTED_T026_VAL_PARQUET_SHA256 = (
    "9a6808eacdf3facfdeb39566dce26f13f6b46c8b9c332e1fd2853709f398355f"
)

DEFAULT_T026_TRAIN_PARQUET = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/data/routeA_t026/train.parquet"
)
DEFAULT_T026_VAL_PARQUET = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/data/routeA_t026/val.parquet"
)

PRETEST_N_TOTAL = 16
B_TOLERANCE = 1e-7  # T-023 stores b rounded to 8 decimal places (max rounding err 5e-9)


def expected_b_from_n_correct(n_correct_hybrid: int) -> float:
    """Compute smoothed Rasch difficulty b = ln((1 - p) / p), p = (n + 0.5) / 17."""
    p_smooth = (float(n_correct_hybrid) + 0.5) / 17.0
    return math.log((1.0 - p_smooth) / p_smooth)


def load_t023_n_correct_map(t023_jsonl: Path) -> Dict[Tuple[str, str], int]:
    """Load ``(source_id, variant_id) -> n_correct_hybrid`` from T-023 retest pack."""
    mapping: Dict[Tuple[str, str], int] = {}
    with t023_jsonl.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            sid = str(row["source_id"])
            variants = row.get("variants") or []
            for v in variants:
                vid = str(v["variant_id"])
                n_corr = int(v["n_correct_hybrid"])
                if not (0 <= n_corr <= PRETEST_N_TOTAL):
                    raise ValueError(
                        f"T-023 line {line_no} ({sid}, {vid}) invalid n_correct_hybrid={n_corr}"
                    )
                key = (sid, vid)
                if key in mapping and mapping[key] != n_corr:
                    raise ValueError(
                        f"Duplicate conflicting T-023 key {key}: {mapping[key]} vs {n_corr}"
                    )
                mapping[key] = n_corr
    return mapping


def _enrich_and_verify_split(
    *,
    input_parquet: Path,
    output_parquet: Path,
    n_correct_map: Dict[Tuple[str, str], int],
    split_name: str,
) -> Dict[str, Any]:
    import pandas as pd

    df = pd.read_parquet(input_parquet)
    n_rows = len(df)
    n_variants_checked = 0
    max_b_abs_err = 0.0
    variant_count_hist: Dict[int, int] = {}
    p_pre_sum = 0.0

    updated_extra_infos: List[Dict[str, Any]] = []
    for row_idx in range(n_rows):
        ei_raw = df.iloc[row_idx]["extra_info"]
        ei = dict(ei_raw) if isinstance(ei_raw, dict) else json.loads(str(ei_raw))
        sid = str(ei.get("source_id") or "")
        if not sid:
            raise ValueError(f"{split_name} row {row_idx} missing source_id")

        raw_vars = ei.get("variants")
        variants = json.loads(raw_vars) if isinstance(raw_vars, str) else list(raw_vars)
        if not variants:
            raise ValueError(f"{split_name} row {row_idx} ({sid}) has empty variants")

        enriched_vars: List[Dict[str, Any]] = []
        n_corr_list: List[int] = []
        p_pre_list: List[float] = []

        for v_idx, v in enumerate(variants):
            v_copy = dict(v)
            vid = str(v_copy.get("variant_id") or "")
            key = (sid, vid)
            if key not in n_correct_map:
                raise ValueError(
                    f"{split_name} row {row_idx} variant {v_idx} ({sid}, {vid}) "
                    "not found in T-023 retest pack"
                )
            n_t023 = n_correct_map[key]
            if v_copy.get("n_correct_hybrid") is not None:
                n_existing = int(v_copy["n_correct_hybrid"])
                if n_existing != n_t023:
                    raise ValueError(
                        f"{split_name} row {row_idx} ({sid}, {vid}) n_correct_hybrid "
                        f"mismatch: parquet={n_existing} vs t023={n_t023}"
                    )

            if v_copy.get("b") is None:
                raise ValueError(
                    f"{split_name} row {row_idx} ({sid}, {vid}) missing existing 'b'"
                )
            b_existing = float(v_copy["b"])
            b_expected = expected_b_from_n_correct(n_t023)
            b_err = abs(b_existing - b_expected)
            if b_err > B_TOLERANCE:
                raise ValueError(
                    f"{split_name} row {row_idx} ({sid}, {vid}) b mismatch: "
                    f"parquet_b={b_existing:.12f} expected_b={b_expected:.12f} "
                    f"(n={n_t023}, abs_err={b_err:.3e})"
                )
            if b_err > max_b_abs_err:
                max_b_abs_err = b_err

            p_pre = n_t023 / float(PRETEST_N_TOTAL)
            v_copy["n_correct_hybrid"] = int(n_t023)
            v_copy["p_pre"] = float(p_pre)
            enriched_vars.append(v_copy)
            n_corr_list.append(int(n_t023))
            p_pre_list.append(float(p_pre))
            n_variants_checked += 1
            p_pre_sum += p_pre

        v_cnt = len(enriched_vars)
        variant_count_hist[v_cnt] = variant_count_hist.get(v_cnt, 0) + 1

        ei["variants"] = json.dumps(
            enriched_vars, ensure_ascii=False, separators=(",", ":")
        )
        ei["variants_n_correct_hybrid"] = n_corr_list
        ei["p_pre_mean"] = float(sum(p_pre_list) / len(p_pre_list))
        updated_extra_infos.append(ei)

    out_df = df.copy()
    out_df["extra_info"] = updated_extra_infos

    output_parquet.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp_path = output_parquet.with_suffix(".parquet.tmp")
    out_df.to_parquet(tmp_path, index=False)
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, output_parquet)

    return {
        "split": split_name,
        "rows": n_rows,
        "variants_checked": n_variants_checked,
        "b_mismatch_count": 0,
        "max_b_abs_err": float(max_b_abs_err),
        "variant_count_hist": {str(k): v for k, v in sorted(variant_count_hist.items())},
        "mean_variant_p_pre": float(p_pre_sum / n_variants_checked) if n_variants_checked else 0.0,
        "output_parquet": str(output_parquet),
        "output_sha256": sha256_file(output_parquet),
    }


def prepare_routea2_parquets(
    *,
    t023_jsonl: Path,
    t026_train_parquet: Path,
    t026_val_parquet: Path,
    out_dir: Path,
    verify_input_sha256: bool = True,
) -> Dict[str, Any]:
    """Verify SHA-256s, cross-check p_pre vs b row-by-row, and write Route A-2 parquets."""
    t023_sha = sha256_file(t023_jsonl)
    t026_train_sha = sha256_file(t026_train_parquet)
    t026_val_sha = sha256_file(t026_val_parquet)

    if verify_input_sha256:
        if t023_sha != EXPECTED_T023_JSONL_SHA256:
            raise ValueError(
                f"T-023 JSONL SHA-256 mismatch: got {t023_sha}, expected {EXPECTED_T023_JSONL_SHA256}"
            )
        if t026_train_sha != EXPECTED_T026_TRAIN_PARQUET_SHA256:
            raise ValueError(
                f"T-026 train.parquet SHA-256 mismatch: got {t026_train_sha}, expected {EXPECTED_T026_TRAIN_PARQUET_SHA256}"
            )
        if t026_val_sha != EXPECTED_T026_VAL_PARQUET_SHA256:
            raise ValueError(
                f"T-026 val.parquet SHA-256 mismatch: got {t026_val_sha}, expected {EXPECTED_T026_VAL_PARQUET_SHA256}"
            )

    n_correct_map = load_t023_n_correct_map(t023_jsonl)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    train_info = _enrich_and_verify_split(
        input_parquet=t026_train_parquet,
        output_parquet=out_dir / "train.parquet",
        n_correct_map=n_correct_map,
        split_name="train",
    )
    val_info = _enrich_and_verify_split(
        input_parquet=t026_val_parquet,
        output_parquet=out_dir / "val.parquet",
        n_correct_map=n_correct_map,
        split_name="val",
    )

    summary = {
        "t023_jsonl": str(t023_jsonl),
        "t023_sha256": t023_sha,
        "t026_train_sha256": t026_train_sha,
        "t026_val_sha256": t026_val_sha,
        "t023_variant_keys_loaded": len(n_correct_map),
        "train": train_info,
        "val": val_info,
    }
    atomic_write_json(out_dir / "routeA2_prepare_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and verify Route A-2 parquets.")
    parser.add_argument("--t023-jsonl", type=Path, default=DEFAULT_T023_JSONL)
    parser.add_argument("--t026-train-parquet", type=Path, default=DEFAULT_T026_TRAIN_PARQUET)
    parser.add_argument("--t026-val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--skip-input-sha256", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    summary = prepare_routea2_parquets(
        t023_jsonl=args.t023_jsonl,
        t026_train_parquet=args.t026_train_parquet,
        t026_val_parquet=args.t026_val_parquet,
        out_dir=args.out_dir,
        verify_input_sha256=not args.skip_input_sha256,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
