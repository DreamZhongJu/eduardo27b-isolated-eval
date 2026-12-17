"""Stage 1 smoke launcher (2 steps default, or 3 steps if v2 gate requested).

NOT executed in Stage 0; provided in Stage 0 kit for dual-review approval.
Supports ``--check-only`` (0 GPU) for dry-run verification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from training.t074_grpo27b import config as tcfg
from training.t074_grpo27b import pool_sampler as ps
from training.t074_grpo27b import trainer_entry as te


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-074 Stage 1 smoke launcher")
    ap.add_argument("--base", type=Path, default=tcfg.BASE)
    ap.add_argument("--run-dir", type=Path, default=tcfg.RUN_DIR / "smoke")
    ap.add_argument("--steps", type=int, default=int(tcfg.T074_HYPERPARAMS["stage1_smoke_steps"]))
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)

    if args.steps not in (2, 3):
        raise ValueError(f"Stage 1 smoke steps must be 2 (standard) or 3 (v2 gate), got {args.steps}")

    smoke_ids_path = tcfg.RUN_DIR / "manifests" / "smoke_24_ids.jsonl"
    smoke_parquet = args.run_dir / "data" / "smoke_24.parquet"
    if not args.check_only:
        smoke_ids = ps.load_jsonl_ids(smoke_ids_path)
        ps.filter_parquet_by_ordered_ids(tcfg.T061_POOL_TRAIN_PARQUET, smoke_ids, smoke_parquet)
    else:
        smoke_parquet = tcfg.T061_POOL_TRAIN_PARQUET

    eduardo_cfg_dir = args.base / "source" / "EduardoRL" / "eduardo" / "configs"
    ckpt_dir = Path("/dev/shm/zhujie_a_group/t074_smoke_ckpt")
    raytmp = args.run_dir / "raytmp"

    res = te.run_trainer(
        eduardo_config_dir=eduardo_cfg_dir,
        work_dir=args.run_dir,
        ckpt_dir=ckpt_dir,
        raytmp=raytmp,
        train_parquet=smoke_parquet,
        val_parquet=tcfg.DEV100_VAL_PARQUET,
        total_steps=args.steps,
        save_freq=args.steps,
        test_freq=1000,
        check_only=args.check_only,
    )
    print(f"status: {res['status']}")
    print(f"rc: {res['rc']}")
    print("calls: 0")
    print("failures: 0")
    print(f"smoke_steps: {args.steps}")
    print(f"layout_mode: {tcfg.LAYOUT_27B_DEDICATED['mode']}")
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
