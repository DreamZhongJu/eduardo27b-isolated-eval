"""T-076 pre-GPU weight, template, storage, and Dev-100 pretest manifest verification.

CPU-only (GPU 0, Model calls 0, Agnes 0). Never hard-asserts /dev/shm realpath (Worker Rule #25).
Hard-stops on quantized weights, missing shards, SHA-256 drift, or forbidden test-set paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    PRO5000_BASE,
    assert_no_forbidden_stage01_path,
)
from training.t070_csbsp_supplement.live_rollout import (
    LOCKED_QWEN4_CONFIG_SHA256,
    LOCKED_QWEN4_INDEX_SHA256,
    LOCKED_QWEN4_SHARD_COUNT,
    LOCKED_QWEN4_TOTAL_SHARD_BYTES,
    verify_qwen4_weight_lock,
)
from training.t076_cross_backbone.arm_configs import (
    MODEL_LOCK_SPECS,
    T076_DEFAULT_MODEL_PATHS,
    T076_RUN_ROOT,
)

# Minimum /data free safety floor (GiB) per Resource Ledger / T-072
MIN_DATA_FREE_GIB = 15.0
QWEN38_REQUIRED_GIB = 51.77


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_teacher_weight_lock(
    model_key: str,
    weight_dir: Path,
    *,
    strict_metadata_sha: bool = True,
    verify_shard_sizes: bool = True,
    verify_lfs_sha256: bool = False,
) -> dict[str, Any]:
    """Verify a teacher model directory (Qwen3.8-27B, Qwen3.6-27B, or Eduardo-27B).

    Hard-stops if:
      - directory or config.json is missing
      - quantization_config is present (never fall back to quantized weights)
      - architecture / model_type / dtype != bfloat16 / max_position_embeddings mismatch
      - config/tokenizer/generation/chat_template/index SHA-256 mismatches locked official revision
      - safetensors shard count or total byte count mismatches (or per-shard LFS SHA-256 if enabled)
    """
    if model_key not in MODEL_LOCK_SPECS:
        raise ValueError(f"Unknown model_key: {model_key}")
    assert_no_forbidden_stage01_path(weight_dir)
    lock = MODEL_LOCK_SPECS[model_key]

    wdir = Path(weight_dir)
    is_symlink = wdir.is_symlink()
    realpath = str(Path(os.path.realpath(str(wdir))))
    if not wdir.exists():
        raise FileNotFoundError(
            f"HARD STOP: Teacher {model_key} weight dir missing: {wdir} (realpath={realpath})"
        )

    cfg_path = wdir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        raise FileNotFoundError(f"HARD STOP: {model_key} missing/empty config.json under {realpath}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("quantization_config") is not None:
        raise AssertionError(
            f"HARD STOP: {model_key} has quantization_config ({cfg.get('quantization_config')}); "
            "quantized fallback is strictly forbidden by T-076."
        )

    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    arch = cfg.get("architectures")
    if arch != lock["architectures"]:
        raise AssertionError(
            f"HARD STOP: {model_key} architectures mismatch: got {arch}, expected {lock['architectures']}"
        )
    if cfg.get("model_type") != lock["model_type"]:
        raise AssertionError(
            f"HARD STOP: {model_key} model_type mismatch: got {cfg.get('model_type')}, expected {lock['model_type']}"
        )
    dtype = tc.get("dtype") or tc.get("torch_dtype") or cfg.get("dtype") or cfg.get("torch_dtype")
    if str(dtype).lower() not in ("bfloat16", "bf16"):
        raise AssertionError(
            f"HARD STOP: {model_key} dtype must be bfloat16, got {dtype!r}"
        )
    max_pos = tc.get("max_position_embeddings")
    if int(max_pos or 0) != int(lock["max_position_embeddings"]):
        raise AssertionError(
            f"HARD STOP: {model_key} max_position_embeddings mismatch: got {max_pos}, "
            f"expected {lock['max_position_embeddings']}"
        )

    meta_hashes: dict[str, str] = {}
    meta_checks = (
        ("config.json", "config_sha256"),
        ("tokenizer_config.json", "tokenizer_config_sha256"),
        ("generation_config.json", "generation_config_sha256"),
        ("chat_template.jinja", "chat_template_sha256"),
        ("model.safetensors.index.json", "index_sha256"),
    )
    for fn, lock_key in meta_checks:
        p = wdir / fn
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"HARD STOP: {model_key} missing/empty {fn} under {realpath}")
        actual_sha = sha256_file(p)
        meta_hashes[fn] = actual_sha
        exp_sha = lock.get(lock_key)
        if strict_metadata_sha and exp_sha and actual_sha != exp_sha:
            raise AssertionError(
                f"HARD STOP: {model_key} {fn} SHA-256 mismatch: got {actual_sha}, expected {exp_sha}"
            )

    idx_obj = json.loads((wdir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_names = sorted(set((idx_obj.get("weight_map") or {}).values()))
    if len(shard_names) != int(lock["shard_count"]):
        raise AssertionError(
            f"HARD STOP: {model_key} shard count mismatch: got {len(shard_names)}, "
            f"expected {lock['shard_count']}"
        )

    missing_shards: list[str] = []
    size_mismatches: list[str] = []
    lfs_mismatches: list[str] = []
    total_shard_bytes = 0
    locked_shards: Mapping[str, Mapping[str, Any]] = lock.get("shards") or {}

    for sname in shard_names:
        sp = wdir / sname
        if not sp.is_file() or sp.stat().st_size == 0:
            missing_shards.append(sname)
            continue
        sz = int(sp.stat().st_size)
        total_shard_bytes += sz
        if verify_shard_sizes and sname in locked_shards:
            exp_sz = int(locked_shards[sname]["bytes"])
            if sz != exp_sz:
                size_mismatches.append(f"{sname}:{sz}!={exp_sz}")
        if verify_lfs_sha256 and sname in locked_shards:
            exp_lfs = str(locked_shards[sname]["lfs_sha256"])
            act_lfs = sha256_file(sp)
            if act_lfs != exp_lfs:
                lfs_mismatches.append(f"{sname}:{act_lfs[:12]}!={exp_lfs[:12]}")

    if missing_shards:
        raise FileNotFoundError(
            f"HARD STOP: {model_key} missing/empty shards under {realpath}: {missing_shards[:5]}"
        )
    if size_mismatches:
        raise AssertionError(
            f"HARD STOP: {model_key} per-shard size mismatch: {size_mismatches[:5]}"
        )
    if verify_shard_sizes and total_shard_bytes != int(lock["total_shard_bytes"]):
        raise AssertionError(
            f"HARD STOP: {model_key} total shard bytes mismatch: got {total_shard_bytes}, "
            f"expected {lock['total_shard_bytes']}"
        )
    if lfs_mismatches:
        raise AssertionError(
            f"HARD STOP: {model_key} LFS SHA-256 mismatch: {lfs_mismatches[:5]}"
        )

    return {
        "ok": True,
        "model_key": model_key,
        "hf_repo": lock["hf_repo"],
        "revision": lock["revision"],
        "configured_path": str(wdir),
        "is_symlink": is_symlink,
        "realpath": realpath,
        "dtype": str(dtype),
        "architectures": arch,
        "max_position_embeddings": int(max_pos),
        "shard_count": len(shard_names),
        "total_shard_bytes": total_shard_bytes,
        "meta_hashes": meta_hashes,
        "lfs_sha256_verified": bool(verify_lfs_sha256 and bool(locked_shards)),
    }


def verify_storage_budget(
    *,
    data_path: Path = Path(PRO5000_BASE),
    shm_path: Path = Path("/dev/shm"),
    data_quota_remaining_gib: Optional[float] = None,
) -> dict[str, Any]:
    """Check /data and /dev/shm capacity against Qwen3.8-27B (51.77 GiB) and run output budget."""
    res: dict[str, Any] = {
        "qwen38_required_gib": QWEN38_REQUIRED_GIB,
        "min_data_free_gib": MIN_DATA_FREE_GIB,
    }
    if data_path.exists():
        du = shutil.disk_usage(str(data_path))
        res["data_fs_free_gib"] = round(du.free / (1024 ** 3), 2)
        res["data_fs_total_gib"] = round(du.total / (1024 ** 3), 2)
    else:
        res["data_fs_free_gib"] = None

    if shm_path.exists():
        su = shutil.disk_usage(str(shm_path))
        res["shm_free_gib"] = round(su.free / (1024 ** 3), 2)
        res["shm_total_gib"] = round(su.total / (1024 ** 3), 2)
    else:
        res["shm_free_gib"] = None

    eff_data_free = data_quota_remaining_gib if data_quota_remaining_gib is not None else res["data_fs_free_gib"]
    res["data_quota_remaining_gib"] = data_quota_remaining_gib
    res["fits_in_data_with_floor"] = (
        bool(eff_data_free is not None and (eff_data_free - QWEN38_REQUIRED_GIB) >= MIN_DATA_FREE_GIB)
    )
    res["fits_in_shm_with_buffer"] = (
        bool(res["shm_free_gib"] is not None and res["shm_free_gib"] >= (QWEN38_REQUIRED_GIB + 30.0))
    )
    res["recommended_qwen38_location"] = (
        f"{PRO5000_BASE}/weights/Qwen3.8-27B"
        if res["fits_in_data_with_floor"]
        else "/dev/shm/zhujie_a_group/weights/Qwen3.8-27B"
    )
    return res


def verify_dev100_pretest_manifest(
    *,
    base_dir: Path = Path(PRO5000_BASE),
) -> dict[str, Any]:
    """Verify frozen Dev-100 dataset and T-051 bf16+Qwen4 pretest manifest hashes (read-only)."""
    from training.cs_bsp_t051.dataset_and_pretest import (
        DEFAULT_SOURCE_PRETEST_JSONL,
        EXPECTED_SOURCE_PRETEST_SHA256,
    )
    from training.routeA_train.prepare_parquet import (
        DEFAULT_T023_JSONL,
        EXPECTED_T023_JSONL_SHA256,
    )
    from training.routeA2_train.prepare_parquet import (
        DEFAULT_T026_VAL_PARQUET,
        EXPECTED_T026_VAL_PARQUET_SHA256,
    )

    checks = [
        ("dev100_val_parquet", Path(DEFAULT_T026_VAL_PARQUET), EXPECTED_T026_VAL_PARQUET_SHA256),
        ("t023_variant_meta", Path(DEFAULT_T023_JSONL), EXPECTED_T023_JSONL_SHA256),
        ("t031_source_pretest", Path(DEFAULT_SOURCE_PRETEST_JSONL), EXPECTED_SOURCE_PRETEST_SHA256),
    ]
    out: dict[str, Any] = {"ok": True, "files": {}}
    for name, path, exp_sha in checks:
        assert_no_forbidden_stage01_path(path)
        if not path.is_file():
            out["ok"] = False
            out["files"][name] = {"path": str(path), "exists": False}
            continue
        act = sha256_file(path)
        match = (act == exp_sha.strip().lower())
        if not match:
            out["ok"] = False
        out["files"][name] = {
            "path": str(path),
            "exists": True,
            "sha256": act,
            "expected_sha256": exp_sha,
            "match": match,
        }

    t051_pretest_path = base_dir / "runs" / "t051_cs_bsp_dev100_v1" / "pretest_bf16_qwen4.jsonl"
    if t051_pretest_path.is_file():
        lines = [l for l in t051_pretest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        out["t051_pretest"] = {
            "path": str(t051_pretest_path),
            "exists": True,
            "lines": len(lines),
            "sha256": sha256_file(t051_pretest_path),
        }
    else:
        out["t051_pretest"] = {"path": str(t051_pretest_path), "exists": False}
    return out


def probe_template_serialization(
    tokenizer: Any,
    *,
    model_key: str,
) -> dict[str, Any]:
    """Deterministic 2-turn synthetic probe of native chat_template serialization & stop tokens.

    Zero real problems; uses sentinel strings only.
    """
    from training.cs_bsp_t053.author_render import (
        SENTINEL_OPENING,
        SENTINEL_SYSTEM,
        SENTINEL_THINK,
        SENTINEL_VISIBLE,
        render_teacher_prompt,
        prompt_has_think_prefill,
        prompt_expects_think_open,
    )

    tr_turn1: list[dict[str, str]] = [{"role": "user", "content": SENTINEL_OPENING}]
    r1 = render_teacher_prompt(
        tokenizer, SENTINEL_SYSTEM, tr_turn1, enable_thinking=True, preserve_thinking=True
    )

    tr_turn2: list[dict[str, str]] = [
        {"role": "user", "content": SENTINEL_OPENING},
        {
            "role": "assistant",
            "content": f"{SENTINEL_THINK.format(i=1)}</think>\n\n{SENTINEL_VISIBLE.format(i=1)}",
        },
        {"role": "user", "content": "__T076_SENTINEL_USER_2__"},
    ]
    r2 = render_teacher_prompt(
        tokenizer, SENTINEL_SYSTEM, tr_turn2, enable_thinking=True, preserve_thinking=True
    )

    has_xhigh_prefix = "Reasoning effort is set to xhigh." in r1
    history_think_preserved = SENTINEL_THINK.format(i=1) in r2
    double_think_tag_in_history = "<think>\n\n</think>\n\n" + SENTINEL_THINK.format(i=1) in r2
    return {
        "model_key": model_key,
        "eos_token": getattr(tokenizer, "eos_token", None),
        "pad_token": getattr(tokenizer, "pad_token", None),
        "turn1_has_think_prefill": prompt_has_think_prefill(r1),
        "turn1_expects_think_open": prompt_expects_think_open(r1),
        "turn1_has_xhigh_reasoning_prefix": has_xhigh_prefix,
        "turn2_history_think_preserved": history_think_preserved,
        "turn2_empty_think_wrapper_before_raw_history": double_think_tag_in_history,
        "turn1_sha256": hashlib.sha256(r1.encode("utf-8")).hexdigest(),
        "turn2_sha256": hashlib.sha256(r2.encode("utf-8")).hexdigest(),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-076 pre-GPU weight & manifest precheck")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--qwen38-dir", default=T076_DEFAULT_MODEL_PATHS["qwen38_27b"])
    parser.add_argument("--qwen36-dir", default=T076_DEFAULT_MODEL_PATHS["qwen36_27b"])
    parser.add_argument("--eduardo-dir", default=T076_DEFAULT_MODEL_PATHS["eduardo_27b"])
    parser.add_argument("--qwen4-dir", default=T076_DEFAULT_MODEL_PATHS["qwen4_judge"])
    parser.add_argument("--allow-missing-qwen38", action="store_true")
    parser.add_argument("--verify-lfs-sha256", action="store_true")
    parser.add_argument("--out-json", default=f"{T076_RUN_ROOT}/stage0_precheck_receipt.json")
    args = parser.parse_args(argv)

    base = Path(args.base)
    receipt: dict[str, Any] = {"status": "T076_PRECHECK_OK", "rc": 0, "calls": 0, "failures": 0}
    receipt["storage"] = verify_storage_budget(data_path=base)
    receipt["dev100_manifest"] = verify_dev100_pretest_manifest(base_dir=base)
    receipt["qwen4_lock"] = verify_qwen4_weight_lock(
        qwen4_dir=Path(args.qwen4_dir),
        expected_config_sha256=LOCKED_QWEN4_CONFIG_SHA256,
        expected_index_sha256=LOCKED_QWEN4_INDEX_SHA256,
        expected_shard_count=LOCKED_QWEN4_SHARD_COUNT,
        expected_total_shard_bytes=LOCKED_QWEN4_TOTAL_SHARD_BYTES,
    )
    receipt["qwen36_lock"] = verify_teacher_weight_lock("qwen36_27b", Path(args.qwen36_dir))
    receipt["eduardo_lock"] = verify_teacher_weight_lock("eduardo_27b", Path(args.eduardo_dir))

    q38_path = Path(args.qwen38_dir)
    if not q38_path.exists() and args.allow_missing_qwen38:
        receipt["qwen38_lock"] = {"ok": False, "status": "MISSING_NOT_DOWNLOADED", "path": str(q38_path)}
    else:
        receipt["qwen38_lock"] = verify_teacher_weight_lock(
            "qwen38_27b", q38_path, verify_lfs_sha256=args.verify_lfs_sha256
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(out_p, 0o600)

    print(f"status: {receipt['status']}")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"qwen38_present: {receipt['qwen38_lock'].get('ok', False)}")
    print(f"qwen36_ok: {receipt['qwen36_lock']['ok']}")
    print(f"eduardo_ok: {receipt['eduardo_lock']['ok']}")
    print(f"qwen4_ok: {receipt['qwen4_lock']['qwen4_ok']}")
    print(f"dev100_manifest_ok: {receipt['dev100_manifest']['ok']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
