"""Download Mistral-7B-Instruct-v0.3 & Qwen2.5-7B-Instruct from ModelScope and strictly verify HF SHA-256.

Aborts immediately on any missing file or SHA-256 mismatch (Card v2 / Review item 1).
Mistral explicitly skips `consolidated.safetensors` to save 13.50 GiB.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

from training.t075_student_family.specs import (
    StudentFamilySpec,
    T075_RUN_ROOT,
    build_student_family_specs,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_student_weight_dir(
    spec: StudentFamilySpec,
    weight_dir: Path,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    """Verify every locked safetensors shard, config, and tokenizer file against HF SHA-256."""
    locked: Mapping[str, str] = spec.locked_file_sha256
    if not weight_dir.is_dir():
        raise FileNotFoundError(f"Missing student weight dir for {spec.student_slug}: {weight_dir}")

    # Ensure ignored duplicate consolidated.safetensors is NOT wasting /dev/shm
    for ig in spec.ignore_download_patterns:
        ig_p = weight_dir / ig
        if ig_p.exists():
            raise RuntimeError(
                f"Unexpected ignored file present in {weight_dir}: {ig} "
                f"(should be skipped to save disk/shm)"
            )

    def _check_one(item: tuple[str, str]) -> tuple[str, dict[str, Any]]:
        fn, expected = item
        p = weight_dir / fn
        if not p.is_file():
            return fn, {"exists": False, "expected": expected, "actual": "", "ok": False}
        actual = sha256_file(p)
        return fn, {
            "exists": True,
            "size_bytes": p.stat().st_size,
            "expected": expected,
            "actual": actual,
            "ok": actual == expected,
        }

    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for fn, res in ex.map(_check_one, sorted(locked.items())):
            results[fn] = res

    mismatches = [fn for fn, r in results.items() if not r["ok"]]
    summary = {
        "student_slug": spec.student_slug,
        "hf_repo_id": spec.hf_repo_id,
        "hf_revision": spec.hf_revision,
        "modelscope_repo_id": spec.modelscope_repo_id,
        "weight_dir": str(weight_dir),
        "n_files_checked": len(results),
        "n_files_ok": len(results) - len(mismatches),
        "mismatches": mismatches,
        "all_ok": len(mismatches) == 0,
        "files": results,
    }
    if mismatches:
        raise RuntimeError(
            f"SHA-256 verification FAILED for {spec.student_slug}: mismatched/missing={mismatches}"
        )
    return summary


def download_student_from_modelscope(spec: StudentFamilySpec, weight_dir: Path) -> None:
    """Download student weights from ModelScope into weight_dir, skipping ignore_download_patterns."""
    weight_dir.mkdir(parents=True, exist_ok=True)
    # Fast-path: if all locked files already exist and match SHA-256, skip download!
    try:
        verify_student_weight_dir(spec, weight_dir)
        print(f"[t075_weights] {spec.student_slug}: already verified in {weight_dir}, skipping download", flush=True)
        return
    except Exception:
        pass

    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "modelscope package not installed in current python environment; cannot download from ModelScope"
        ) from exc

    ignore_pats = list(spec.ignore_download_patterns) + ["*.msgpack", "*.h5", "*.ot", "original/*"]
    print(
        f"[t075_weights] downloading {spec.modelscope_repo_id} -> {weight_dir} (ignore={ignore_pats})",
        flush=True,
    )
    snapshot_download(
        model_id=spec.modelscope_repo_id,
        local_dir=str(weight_dir),
        ignore_patterns=ignore_pats,
    )
    # Remove any ignored pattern if ModelScope still fetched a stub
    for ig in spec.ignore_download_patterns:
        ig_p = weight_dir / ig
        if ig_p.exists():
            ig_p.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & SHA-256 verify T-075 student weights")
    parser.add_argument("--students", default="mistral_7b_v03,qwen25_7b")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--out-json", default=f"{T075_RUN_ROOT}/stage1/weights_verification_receipt.json")
    args = parser.parse_args()

    all_specs = build_student_family_specs()
    slugs = [s.strip() for s in args.students.split(",") if s.strip()]
    receipts: dict[str, Any] = {}
    for slug in slugs:
        if slug not in all_specs:
            raise ValueError(f"Unknown student slug: {slug!r}")
        spec = all_specs[slug]
        wdir = Path(spec.local_weight_dir)
        if not args.verify_only:
            download_student_from_modelscope(spec, wdir)
        receipts[slug] = verify_student_weight_dir(spec, wdir)
        print(
            f"weight_verify_{slug}: OK ({receipts[slug]['n_files_ok']}/{receipts[slug]['n_files_checked']} files)",
            flush=True,
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(out_p, 0o600)
    print("status: T075_WEIGHTS_VERIFIED_OK")
    print("rc: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
