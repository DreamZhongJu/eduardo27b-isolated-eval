"""T-081 merged-weight preflight: A7 auto-remerge (via T-077) & real SHA-256 manifest measurement (Inbox #8 Item 5).

Responsibilities:
  1. Verify A7 merged weights on ``/dev/shm`` via T-077 ``verify_or_remerge_arm_weight``;
     if missing from ``/dev/shm`` and ``--allow-remerge`` is set, automatically re-merge on CPU
     from persistent ``/data`` A7 adapter backup + verified Qwen3.6-27B base model and re-verify hashes.
  2. Measure real ``sha256_dir_manifest`` for R2-sel and R2-rand merged directories when requested;
     abort immediately if any required merged directory is missing or has 0 safetensors files.
  3. Write a JSON receipt containing exact manifest SHA-256 digests so launch scripts pass real
     measured hashes to Python runners (never ``unset`` or hardcoded fallbacks for R2 arms).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from training.t077_state_sft.stage3_runner import (
    A7_LOCKED_ADAPTER_SHA256,
    A7_LOCKED_MERGED_SHARDS,
    verify_or_remerge_arm_weight,
)
from training.t077_state_sft.train_b3_27b import sha256_dir_manifest
from training.t081_rft_r2.runtime_guards import assert_merged_weight_not_on_data


def measure_required_merged_dir_sha256(arm_id: str, merged_dir: Path) -> dict[str, Any]:
    """Measure real ``sha256_dir_manifest`` for a merged 27B directory; abort if missing/empty."""
    mdir = Path(merged_dir)
    assert_merged_weight_not_on_data(mdir)
    if not mdir.is_dir():
        raise FileNotFoundError(f"{arm_id}: required merged weight dir not found: {mdir}")
    st_files = list(mdir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"{arm_id}: no .safetensors files in merged dir: {mdir}")
    manifest = sha256_dir_manifest(mdir)
    sha = str(manifest.get("manifest_sha256") or "").strip()
    if len(sha) != 64:
        raise ValueError(f"{arm_id}: invalid manifest_sha256={sha!r} for {mdir}")
    return {
        "arm_id": arm_id,
        "merged_dir": str(mdir),
        "n_safetensors": len(st_files),
        "total_bytes": int(manifest["total_bytes"]),
        "manifest_sha256": sha,
    }


def run_weight_preflight(
    *,
    base_model_dir: Path,
    a7_merged_dir: Path,
    a7_adapter_dir: Path,
    allow_a7_remerge: bool = True,
    r2_sel_merged_dir: Optional[Path] = None,
    r2_rand_merged_dir: Optional[Path] = None,
    remerge_fn: Optional[Callable[[Path, Path, Path], int]] = None,
) -> dict[str, Any]:
    """Verify/auto-remerge A7 and measure real manifest SHA-256 for all required arms."""
    assert_merged_weight_not_on_data(a7_merged_dir)
    a7_res = verify_or_remerge_arm_weight(
        arm_id="A7",
        merged_dir=Path(a7_merged_dir),
        adapter_dir=Path(a7_adapter_dir),
        base_model_dir=Path(base_model_dir),
        expected_adapter_sha256=A7_LOCKED_ADAPTER_SHA256,
        expected_shards=A7_LOCKED_MERGED_SHARDS,
        expected_manifest_sha256=None,
        allow_remerge=bool(allow_a7_remerge),
        remerge_fn=remerge_fn,
    )
    out: dict[str, Any] = {
        "ok": True,
        "a7": a7_res,
        "a7_weight_sha256": str(a7_res["manifest_sha256"]),
    }
    if r2_sel_merged_dir is not None:
        sel_res = measure_required_merged_dir_sha256("R2-sel", Path(r2_sel_merged_dir))
        out["r2_sel"] = sel_res
        out["r2_sel_weight_sha256"] = sel_res["manifest_sha256"]
    if r2_rand_merged_dir is not None:
        rand_res = measure_required_merged_dir_sha256("R2-rand", Path(r2_rand_merged_dir))
        out["r2_rand"] = rand_res
        out["r2_rand_weight_sha256"] = rand_res["manifest_sha256"]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-081 weight preflight (A7 auto-remerge + real SHA-256 manifests)")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--a7-merged-dir", required=True)
    ap.add_argument("--a7-adapter-dir", required=True)
    ap.add_argument("--allow-a7-remerge", action="store_true")
    ap.add_argument("--r2-sel-merged-dir", default="")
    ap.add_argument("--r2-rand-merged-dir", default="")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args(argv)

    res = run_weight_preflight(
        base_model_dir=Path(args.base_model),
        a7_merged_dir=Path(args.a7_merged_dir),
        a7_adapter_dir=Path(args.a7_adapter_dir),
        allow_a7_remerge=bool(args.allow_a7_remerge),
        r2_sel_merged_dir=Path(args.r2_sel_merged_dir) if args.r2_sel_merged_dir else None,
        r2_rand_merged_dir=Path(args.r2_rand_merged_dir) if args.r2_rand_merged_dir else None,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, sort_keys=True)
    print("status: T081_WEIGHT_PREFLIGHT_PASS")
    print("rc: 0")
    print(f"a7_weight_sha256: {res['a7_weight_sha256']}")
    if "r2_sel_weight_sha256" in res:
        print(f"r2_sel_weight_sha256: {res['r2_sel_weight_sha256']}")
    if "r2_rand_weight_sha256" in res:
        print(f"r2_rand_weight_sha256: {res['r2_rand_weight_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
