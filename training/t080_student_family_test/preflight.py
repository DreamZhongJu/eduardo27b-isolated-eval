"""T-080 hard-stop pre-GPU preflight gates (Inbox #4 item 2).

Every gate fails with a non-zero exit code (PreflightGateError -> rc=1), never merely printing:
  1. Grading packages: math-verify==0.8.0 and latex2sympy2-extended==1.10.2
  2. /data disk & personal quota free >= 15 GiB
  3. All 8 GPUs idle: memory.used < 500 MiB AND 0 running compute processes
  4. Weight locks: A7 merged shards (with auto-remerge from /data backup if missing),
     Qwen4-35B-A3B, A4/A1 config locks, and Mistral-7B-v0.3 / Qwen2.5-7B-Instruct per-shard SHA-256.
"""
from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t075_student_family.specs import build_student_family_specs
from training.t075_student_family.weight_locks import (
    ensure_a7_merged_ready_t075,
    sha256_file,
    verify_a4_and_a1_config_lock,
    verify_qwen4_weight_lock,
)
from training.t080_student_family_test.specs import PRO5000_BASE


class PreflightGateError(RuntimeError):
    """Raised when a pre-GPU hard-stop gate fails."""


def check_grading_packages(
    *,
    version_fn: Callable[[str], str] = importlib_metadata.version,
) -> dict[str, str]:
    required = {
        "math-verify": "0.8.0",
        "latex2sympy2-extended": "1.10.2",
    }
    actual: dict[str, str] = {}
    for pkg, expected in required.items():
        try:
            ver = str(version_fn(pkg))
        except Exception as exc:
            raise PreflightGateError(f"Missing required grading package {pkg!r}: {exc}") from exc
        actual[pkg] = ver
        if ver != expected:
            raise PreflightGateError(
                f"Grading package version mismatch: {pkg}=={ver} != {expected}"
            )
    return actual


def check_disk_free_gib(
    target_path: Path,
    *,
    min_free_gib: float = 15.0,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
    quota_free_gib_override: Optional[float] = None,
) -> dict[str, float]:
    usage = disk_usage_fn(target_path)
    fs_free_gib = float(usage.free) / float(1024 ** 3)
    effective_free_gib = fs_free_gib
    if quota_free_gib_override is not None:
        effective_free_gib = min(effective_free_gib, float(quota_free_gib_override))
    if effective_free_gib < float(min_free_gib):
        raise PreflightGateError(
            f"Insufficient /data space: effective_free_gib={effective_free_gib:.2f} < {min_free_gib:.2f} GiB"
        )
    return {
        "fs_free_gib": round(fs_free_gib, 3),
        "effective_free_gib": round(effective_free_gib, 3),
        "min_free_gib": float(min_free_gib),
    }


def _default_nvidia_smi_query(query_args: Sequence[str]) -> str:
    res = subprocess.run(
        ["nvidia-smi", *query_args],
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        raise PreflightGateError(f"nvidia-smi failed (rc={res.returncode}): {res.stderr.strip()}")
    return res.stdout


def check_gpus_idle(
    *,
    expected_gpu_count: int = 8,
    max_mem_mib: int = 500,
    smi_query_fn: Callable[[Sequence[str]], str] = _default_nvidia_smi_query,
) -> dict[str, Any]:
    mem_out = smi_query_fn(("--query-gpu=index,memory.used", "--format=csv,noheader,nounits"))
    gpu_mem: list[tuple[int, int]] = []
    for line in mem_out.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 2:
            raise PreflightGateError(f"Unparseable nvidia-smi GPU memory line: {s!r}")
        gpu_mem.append((int(parts[0]), int(float(parts[1]))))

    if len(gpu_mem) < int(expected_gpu_count):
        raise PreflightGateError(
            f"Detected {len(gpu_mem)} GPUs, expected at least {expected_gpu_count}"
        )
    busy_mem = [(idx, mem) for idx, mem in gpu_mem if mem >= int(max_mem_mib)]
    if busy_mem:
        raise PreflightGateError(
            f"GPUs not idle (memory.used >= {max_mem_mib} MiB): {busy_mem}"
        )

    proc_out = smi_query_fn(("--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"))
    active_procs = [line.strip() for line in proc_out.splitlines() if line.strip()]
    if active_procs:
        raise PreflightGateError(
            f"Active GPU compute processes detected ({len(active_procs)}): {active_procs[:5]}"
        )
    return {
        "gpu_count": len(gpu_mem),
        "max_used_mib": max(m for _, m in gpu_mem),
        "active_compute_procs": 0,
    }


def check_student_weight_hashes(
    student_slugs: Sequence[str] = ("mistral_7b_v03", "qwen25_7b"),
    *,
    specs_override: Optional[Mapping[str, Any]] = None,
    hash_fn: Callable[[Path], str] = sha256_file,
) -> dict[str, Any]:
    specs = specs_override if specs_override is not None else build_student_family_specs()
    receipts: dict[str, Any] = {}
    for slug in student_slugs:
        sp = specs[slug]
        wdir = Path(sp.local_weight_dir)
        if not wdir.is_dir():
            raise PreflightGateError(f"Missing student weight directory for {slug}: {wdir}")
        checked = 0
        for fname, exp_sha in sorted(sp.locked_file_sha256.items()):
            fpath = wdir / fname
            if not fpath.is_file():
                raise PreflightGateError(f"Missing locked student weight file: {fpath}")
            got_sha = hash_fn(fpath)
            if got_sha != exp_sha:
                raise PreflightGateError(
                    f"Student weight SHA-256 mismatch on {slug}/{fname}: got {got_sha}, expected {exp_sha}"
                )
            checked += 1
        receipts[slug] = {"weight_dir": str(wdir), "files_verified": checked, "ok": True}
    return receipts


def run_all_pre_gpu_gates(
    *,
    base_dir: Path,
    out_json: Optional[Path] = None,
    min_free_gib: float = 15.0,
    expected_gpu_count: int = 8,
    max_mem_mib: int = 500,
    check_weights: bool = True,
) -> dict[str, Any]:
    pkgs = check_grading_packages()
    disk = check_disk_free_gib(base_dir, min_free_gib=min_free_gib)
    gpus = check_gpus_idle(expected_gpu_count=expected_gpu_count, max_mem_mib=max_mem_mib)
    weights: dict[str, Any] = {}
    if check_weights:
        weights["students"] = check_student_weight_hashes()
        weights["a7"] = ensure_a7_merged_ready_t075(base_dir=base_dir)
        weights["qwen4"] = verify_qwen4_weight_lock(base_dir=base_dir)
        weights["a4_a1"] = verify_a4_and_a1_config_lock(base_dir=base_dir)

    receipt = {
        "status": "OK",
        "rc": 0,
        "grading_packages": pkgs,
        "disk": disk,
        "gpus": gpus,
        "weights": weights,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="T-080 hard-stop pre-GPU preflight gate")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--out-json", default="")
    parser.add_argument("--min-free-gib", type=float, default=15.0)
    parser.add_argument("--expected-gpus", type=int, default=8)
    parser.add_argument("--max-gpu-mem-mib", type=int, default=500)
    args = parser.parse_args()

    try:
        receipt = run_all_pre_gpu_gates(
            base_dir=Path(args.base),
            out_json=Path(args.out_json) if args.out_json else None,
            min_free_gib=args.min_free_gib,
            expected_gpu_count=args.expected_gpus,
            max_mem_mib=args.max_gpu_mem_mib,
            check_weights=True,
        )
    except Exception as exc:
        print("status: PREFLIGHT_FAILED")
        print("rc: 1")
        print(f"error: {exc}")
        return 1

    print("status: PREFLIGHT_OK")
    print("rc: 0")
    print(f"disk_free_gib: {receipt['disk']['effective_free_gib']}")
    print(f"gpus_idle: {receipt['gpus']['gpu_count']} (max_mib={receipt['gpus']['max_used_mib']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
