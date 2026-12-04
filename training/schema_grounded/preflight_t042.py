"""Card-free CPU-only Stage 0 preflight for T-042 on Pro 5000 (CUDA_VISIBLE_DEVICES='').

Checks:
  1. Frozen packages: math-verify==0.8.0, latex2sympy2_extended==1.10.2, vllm, torch, openai.
  2. hybrid_grader.py SHA-256 (7d2a5f46...) and T-038 Stage 3 C3/C8 record counts.
  3. /data free space and local weights in /dev/shm/zhujie_a_group/.
  4. Reference-solution coverage across T-023 pool splits:
       - dev (100)
       - train (1,895)
       - excluded_ceiling_105 (105)
     Counts ONLY numeric metadata & schema key names (ZERO problem/answer/solution text).
     Stops with rc=2 (STAGE0_PREFLIGHT_MISSING_REF_SOLUTIONS) if dev full-solution count < 95.
  5. Unit tests (training.schema_grounded.test_schema_grounded) in pro5000-fast.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.routeA2_train.prepare_parquet import (
    DEFAULT_T026_TRAIN_PARQUET,
    DEFAULT_T026_VAL_PARQUET,
)
from training.routeA_reward.hybrid_grader import verify_hybrid_grader_sha256
from training.routeA_reward.stage2_dev_sim import (
    DEFAULT_BASE,
    EXPECTED_HYBRID_GRADER_SHA256,
    resolve_local_model,
    verify_model_dir,
    verify_packages,
)
from training.routeA_train.prepare_parquet import (
    DEFAULT_T023_JSONL,
    EXPECTED_T023_JSONL_SHA256,
    is_ceiling_group,
    sha256_file,
)
from training.schema_grounded.probe_runner import DEFAULT_T038_RECORDS_JSONL
from training.schema_grounded.shard_worker import atomic_write_json

SOLUTION_CANDIDATE_KEYS: tuple[str, ...] = (
    "ground_truth_solution",
    "reference_solution",
    "source_solution",
    "solution",
    "full_solution",
)


def _has_full_solution(row: dict[str, Any]) -> tuple[bool, bool]:
    """Return (has_any_solution_key, has_full_solution_distinct_from_answer)."""
    ans = str(row.get("source_answer") or row.get("answer") or "").strip()
    for key in SOLUTION_CANDIDATE_KEYS:
        val = row.get(key)
        if val is not None and str(val).strip():
            sol_str = str(val).strip()
            is_full = (sol_str != ans) and (len(sol_str) > max(len(ans) + 5, 16))
            return True, is_full
    return False, False


def inspect_t023_reference_solution_coverage(
    t023_jsonl: Path,
    *,
    expected_sha256: str | None = EXPECTED_T023_JSONL_SHA256,
) -> dict[str, Any]:
    """Count reference solution coverage by dev / train / excluded_ceiling_105 (zero text)."""
    if not t023_jsonl.is_file():
        raise FileNotFoundError(f"T-023 measured JSONL not found: {t023_jsonl}")
    actual_sha = sha256_file(t023_jsonl)
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(
            f"T-023 JSONL sha256 mismatch: {actual_sha} != {expected_sha256}"
        )

    counts: dict[str, dict[str, int]] = {
        "dev": {"total": 0, "has_solution_key": 0, "has_full_solution": 0},
        "train": {"total": 0, "has_solution_key": 0, "has_full_solution": 0},
        "excluded_ceiling_105": {"total": 0, "has_solution_key": 0, "has_full_solution": 0},
        "other": {"total": 0, "has_solution_key": 0, "has_full_solution": 0},
    }
    observed_top_keys: set[str] = set()

    with t023_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            observed_top_keys.update(str(k) for k in row.keys())
            raw_split = str(row.get("split") or "")
            if raw_split == "dev":
                bucket = "dev"
            elif raw_split == "train":
                bucket = "excluded_ceiling_105" if is_ceiling_group(row.get("variants", [])) else "train"
            else:
                bucket = "other"

            has_key, is_full = _has_full_solution(row)
            counts[bucket]["total"] += 1
            if has_key:
                counts[bucket]["has_solution_key"] += 1
            if is_full:
                counts[bucket]["has_full_solution"] += 1

    return {
        "t023_jsonl": str(t023_jsonl),
        "t023_jsonl_sha256": actual_sha,
        "observed_top_keys": sorted(observed_top_keys),
        "splits": counts,
    }


def inspect_parquet_columns(path: Path) -> dict[str, Any]:
    """Read only column names, row count, and extra_info keys from a parquet file."""
    if not path.is_file():
        return {"exists": False, "path": str(path)}
    import pandas as pd

    df = pd.read_parquet(path)
    ei_keys: set[str] = set()
    if "extra_info" in df.columns and len(df) > 0:
        ei_raw = df.iloc[0]["extra_info"]
        ei = dict(ei_raw) if isinstance(ei_raw, dict) else json.loads(str(ei_raw))
        ei_keys = {str(k) for k in ei.keys()}
    return {
        "exists": True,
        "path": str(path),
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "extra_info_keys_row0": sorted(ei_keys),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="T-042 Stage 0 CPU-only Pro 5000 preflight.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--t023-jsonl", type=Path, default=DEFAULT_T023_JSONL)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--train-parquet", type=Path, default=DEFAULT_T026_TRAIN_PARQUET)
    ap.add_argument("--t038-records-jsonl", type=Path, default=DEFAULT_T038_RECORDS_JSONL)
    args = ap.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    pkgs = verify_packages()
    hg_sha = verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )
    student_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    grader_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    verify_model_dir("student_8b", student_model)
    verify_model_dir("judge_27b", grader_model)

    du = shutil.disk_usage(base)
    disk_free_gb = du.free / (1000 ** 3)
    disk_free_gib = du.free / (1024 ** 3)

    t023_cov = inspect_t023_reference_solution_coverage(args.t023_jsonl)
    pq_info = {
        "t026_val": inspect_parquet_columns(args.val_parquet),
        "t026_train": inspect_parquet_columns(args.train_parquet),
        "author_val": inspect_parquet_columns(base / "data" / "author_prepared" / "val.parquet"),
        "author_train": inspect_parquet_columns(base / "data" / "author_prepared" / "train.parquet"),
    }

    t038_counts = {"exists": args.t038_records_jsonl.is_file(), "C3": 0, "C8": 0}
    if args.t038_records_jsonl.is_file():
        with args.t038_records_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                raw = ln.strip()
                if not raw:
                    continue
                r = json.loads(raw)
                cid = str(r.get("condition", "")).upper()
                if cid in ("C3", "C8"):
                    t038_counts[cid] += 1

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    summary = {
        "pkgs": pkgs,
        "hybrid_grader_sha256": hg_sha,
        "disk_free_gb": round(disk_free_gb, 2),
        "disk_free_gib": round(disk_free_gib, 2),
        "student_model": str(student_model),
        "grader_model": str(grader_model),
        "t023_coverage": t023_cov,
        "parquets": pq_info,
        "t038_records": t038_counts,
    }
    atomic_write_json(run_dir / "preflight_summary.json", summary)

    ut_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    ut_env["PYTHONPATH"] = f"{CODE_ROOT}:{PRO5000_DIR}:{eduardo_repo}"
    ut_cmd = [
        sys.executable, "-B", "-m", "unittest",
        "training.schema_grounded.test_schema_grounded", "-v",
    ]
    ut = subprocess.run(ut_cmd, cwd=CODE_ROOT, env=ut_env, check=False)
    ut_ok = ut.returncode == 0

    dev_cov = t023_cov["splits"]["dev"]
    tr_cov = t023_cov["splits"]["train"]
    ex_cov = t023_cov["splits"]["excluded_ceiling_105"]
    dev_full = dev_cov["has_full_solution"]

    if not ut_ok:
        rc = 1
        status = "STAGE0_PREFLIGHT_UNITTEST_FAILED"
    elif dev_full < 95:
        rc = 2
        status = "STAGE0_PREFLIGHT_MISSING_REF_SOLUTIONS"
    else:
        rc = 0
        status = "STAGE0_PREFLIGHT_DONE"

    print(f"[t042_preflight] data_free_gb={disk_free_gb:.2f} ({disk_free_gib:.2f} GiB)")
    print(f"[t042_preflight] t023_keys={t023_cov['observed_top_keys']}")
    print(
        f"[t042_preflight] val_cols={pq_info['t026_val'].get('columns')} "
        f"val_ei_keys={pq_info['t026_val'].get('extra_info_keys_row0')}"
    )
    print(f"[t042_preflight] t038_records={t038_counts}")
    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: 1")
    print(f"failures: {0 if rc == 0 else 1}")
    print(f"math_verify_version: {pkgs.get('math-verify')}")
    print(f"latex2sympy2_extended_version: {pkgs.get('latex2sympy2-extended')}")
    print(f"dev_ref_solution_coverage: {dev_cov['has_full_solution']}/{dev_cov['total']}")
    print(f"train_ref_solution_coverage: {tr_cov['has_full_solution']}/{tr_cov['total']}")
    print(f"excluded105_ref_solution_coverage: {ex_cov['has_full_solution']}/{ex_cov['total']}")
    print(f"unittest_passed: {ut_ok}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
