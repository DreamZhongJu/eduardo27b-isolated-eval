"""T-075 Stage 2 pre-GPU core weight lock checks (A7 merged/re-merge, Qwen4 judge, A4 & A1 config).

Runs on CPU BEFORE occupying any GPU (Inbox #7):
  1. `ensure_a7_merged_ready`: delegates to T-070's `ensure_a7_merged_ready` (verifies T-056 locked
     2-shard SHA-256 in /dev/shm and /data backup adapter SHA-256; CPU re-merges from /data adapter
     if /dev/shm lost merged shards after reboot, then re-verifies).
  2. `verify_qwen4_weight_lock`: verbatim T-070 Qwen4-35B-A3B preflight (hardcoded config/index
     SHA-256, 33 shards, exact total byte count 113,646,722,552). Hard-stops on any mismatch.
  3. `verify_a4_and_a1_config_lock`: verifies A4 (Eduardo-27B) and A1 (Qwen3.6-27B) dirs and
     config.json, recording config SHA-256 and locked TeacherArmSpec config hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from training.t075_student_family.specs import (
    PRO5000_BASE,
    T075_RUN_ROOT,
    build_teacher_arm_specs,
)

# Locked Qwen4-35B-A3B preflight constants (verbatim from T-070 live_rollout.py:204-211)
LOCKED_QWEN4_CONFIG_SHA256 = (
    "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
)
LOCKED_QWEN4_INDEX_SHA256 = (
    "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
)
LOCKED_QWEN4_SHARD_COUNT = 33
LOCKED_QWEN4_TOTAL_SHARD_BYTES = 113646722552


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_a7_merged_ready_t075(
    *,
    base_dir: Path = Path(PRO5000_BASE),
    shm_merged_dir: Path = Path("/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged"),
    allow_cpu_remerge: bool = True,
) -> dict[str, Any]:
    """Verify A7 merged 2-shard SHA-256 in /dev/shm; CPU re-merge from /data backup adapter if missing."""
    from training.t070_csbsp_supplement.stage2_runner import ensure_a7_merged_ready

    return ensure_a7_merged_ready(
        base_dir=base_dir,
        shm_merged_dir=shm_merged_dir,
        allow_cpu_remerge=allow_cpu_remerge,
    )


def verify_qwen4_weight_lock(
    *,
    qwen4_dir: Path = Path(f"{PRO5000_BASE}/weights/Qwen4-35B-A3B"),
    expected_config_sha256: Optional[str] = LOCKED_QWEN4_CONFIG_SHA256,
    expected_index_sha256: Optional[str] = LOCKED_QWEN4_INDEX_SHA256,
    expected_shard_count: Optional[int] = LOCKED_QWEN4_SHARD_COUNT,
    expected_total_shard_bytes: Optional[int] = LOCKED_QWEN4_TOTAL_SHARD_BYTES,
    expected_shard_bytes: Optional[Mapping[str, int]] = None,
) -> dict[str, Any]:
    """Verbatim T-070 Qwen4-35B-A3B preflight lock: config/index SHA-256, shard count, and byte size."""
    is_symlink = qwen4_dir.is_symlink()
    if not qwen4_dir.exists():
        raise FileNotFoundError(
            f"HARD STOP: Qwen4 weight dir missing: {qwen4_dir} (symlink={is_symlink}). "
            "Do NOT auto-copy; stop and report to user."
        )
    realpath = str(Path(os.path.realpath(str(qwen4_dir))))
    cfg_path = qwen4_dir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        raise FileNotFoundError(f"HARD STOP: Qwen4 config.json missing/empty under {realpath}")
    config_sha256 = sha256_file(cfg_path)
    if expected_config_sha256 is not None and config_sha256 != expected_config_sha256:
        raise AssertionError(
            f"HARD STOP: Qwen4 config.json SHA-256 mismatch: got {config_sha256}, "
            f"expected {expected_config_sha256}"
        )

    idx_path = qwen4_dir / "model.safetensors.index.json"
    single_path = qwen4_dir / "model.safetensors"
    shard_names: list[str] = []
    index_sha256: Optional[str] = None
    if idx_path.is_file() and idx_path.stat().st_size > 0:
        index_sha256 = sha256_file(idx_path)
        idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = idx_obj.get("weight_map") or {}
        shard_names = sorted(set(str(v) for v in weight_map.values()))
    elif single_path.is_file() and single_path.stat().st_size > 0:
        shard_names = ["model.safetensors"]
    else:
        raise FileNotFoundError(
            f"HARD STOP: Qwen4 missing both model.safetensors.index.json and model.safetensors under {realpath}"
        )

    if expected_index_sha256 is not None and index_sha256 != expected_index_sha256:
        raise AssertionError(
            f"HARD STOP: Qwen4 model.safetensors.index.json SHA-256 mismatch: got {index_sha256}, "
            f"expected {expected_index_sha256}"
        )
    if expected_shard_count is not None and len(shard_names) != int(expected_shard_count):
        raise AssertionError(
            f"HARD STOP: Qwen4 shard count mismatch: got {len(shard_names)}, "
            f"expected {expected_shard_count}"
        )

    per_shard_exp: dict[str, int] = dict(expected_shard_bytes or {})
    missing_shards: list[str] = []
    size_mismatches: list[str] = []
    total_shard_bytes = 0
    for sname in shard_names:
        sp = qwen4_dir / sname
        if not sp.is_file() or sp.stat().st_size == 0:
            missing_shards.append(sname)
        else:
            sz = int(sp.stat().st_size)
            total_shard_bytes += sz
            if sname in per_shard_exp and sz != per_shard_exp[sname]:
                size_mismatches.append(f"{sname}:{sz}!={per_shard_exp[sname]}")

    if missing_shards:
        raise FileNotFoundError(
            f"HARD STOP: Qwen4 missing/empty safetensors shards under {realpath}: {missing_shards[:5]}"
        )
    if size_mismatches:
        raise AssertionError(
            f"HARD STOP: Qwen4 per-shard byte size mismatch under {realpath}: {size_mismatches[:5]}"
        )
    if expected_total_shard_bytes is not None and total_shard_bytes != int(expected_total_shard_bytes):
        raise AssertionError(
            f"HARD STOP: Qwen4 total shard bytes mismatch: got {total_shard_bytes}, "
            f"expected {expected_total_shard_bytes}"
        )

    return {
        "qwen4_ok": True,
        "configured_path": str(qwen4_dir),
        "is_symlink": is_symlink,
        "realpath": realpath,
        "config_sha256": config_sha256,
        "index_sha256": index_sha256,
        "shard_count": len(shard_names),
        "total_shard_bytes": total_shard_bytes,
    }


def verify_a4_and_a1_config_lock(
    *,
    a4_dir: Path = Path(f"{PRO5000_BASE}/weights/Eduardo-27b-3bbf17e"),
    a1_dir: Path = Path(f"{PRO5000_BASE}/weights/Qwen3.6-27B"),
) -> dict[str, Any]:
    """Verify A4 (Eduardo-27B) and A1 (Qwen3.6-27B) config.json & locked TeacherArmSpec hashes."""
    teachers = build_teacher_arm_specs()
    out: dict[str, Any] = {}
    for tid, wdir in (("A4", a4_dir), ("A1", a1_dir)):
        if not wdir.exists():
            raise FileNotFoundError(f"HARD STOP: Teacher {tid} weight dir missing: {wdir}")
        cfg_p = wdir / "config.json"
        if not cfg_p.is_file() or cfg_p.stat().st_size == 0:
            raise FileNotFoundError(f"HARD STOP: Teacher {tid} config.json missing/empty under {wdir}")
        out[tid] = {
            "ok": True,
            "configured_path": str(wdir),
            "realpath": str(Path(os.path.realpath(str(wdir)))),
            "config_json_sha256": sha256_file(cfg_p),
            "teacher_spec_config_hash": teachers[tid].config_hash(),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="T-075 Stage 2 pre-GPU A7/Qwen4/A4/A1 weight lock verification")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--out-json", default=f"{T075_RUN_ROOT}/stage2_dev100/core_weights_lock_receipt.json")
    parser.add_argument("--no-remerge", action="store_true")
    args = parser.parse_args()

    base = Path(args.base)
    a7_res = ensure_a7_merged_ready_t075(base_dir=base, allow_cpu_remerge=not args.no_remerge)
    q4_res = verify_qwen4_weight_lock(qwen4_dir=base / "weights" / "Qwen4-35B-A3B")
    t_res = verify_a4_and_a1_config_lock(
        a4_dir=base / "weights" / "Eduardo-27b-3bbf17e",
        a1_dir=base / "weights" / "Qwen3.6-27B",
    )

    receipt = {
        "status": "T075_CORE_WEIGHTS_LOCK_OK",
        "rc": 0,
        "a7_merged_ready": a7_res,
        "qwen4_weight_lock": q4_res,
        "a4_a1_config_lock": t_res,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(out_p, 0o600)

    print(f"a7_merged_ok: {bool(a7_res.get('ok', True))}", flush=True)
    print(f"qwen4_lock_ok: {q4_res['qwen4_ok']}", flush=True)
    print(f"qwen4_shard_count: {q4_res['shard_count']}", flush=True)
    print(f"qwen4_total_shard_bytes: {q4_res['total_shard_bytes']}", flush=True)
    print(f"a4_config_sha256: {t_res['A4']['config_json_sha256']}", flush=True)
    print(f"a1_config_sha256: {t_res['A1']['config_json_sha256']}", flush=True)
    print("status: T075_CORE_WEIGHTS_LOCK_OK", flush=True)
    print("rc: 0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
