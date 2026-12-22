"""T-078 pre-GPU weight, template, storage, and Dev-100 frozen pretest verification.

CPU-only (GPU 0, Model calls 0, Agnes 0). Never hard-asserts /dev/shm realpath (Worker Rule #25).
Hard-stops (non-zero exit) on:
  - Quantized weights, missing/corrupt shards, or metadata/chat_template SHA-256 drift.
  - Qwen4-35B-A3B lock mismatch (delegates strictly to T-070 `verify_qwen4_weight_lock`).
  - Frozen pretest (`runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl`) missing, duplicate keys,
    key count != 278 (178 selfbuilt + 100 author), any record failing 16-sample invariants
    (`k_samples==16`, `student_calls==16`, `n_scored==16`, `student_failed==0`, `grader_tech_failed==0`),
    wrong provenance metadata (student/dtype/judge/tokenizer/grading versions), or missing/mismatched
    confirmed SHA-256 (required for Stage 1/2; Stage 0 read-only evidence collection requires explicit
    `--stage0-collect-evidence`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import PRO5000_BASE
from training.t070_csbsp_supplement.live_rollout import verify_qwen4_weight_lock
from training.t078_state_prompt.arm_configs import (
    T078_DEFAULT_MODEL_PATHS,
    T078_QWEN36_LOCK_SPEC,
    T078_RUN_ROOT,
    assert_no_forbidden_t078_path,
)

MIN_DATA_FREE_GIB = 15.0
EXPECTED_DEV100_PRETEST_SB_KEYS = 178
EXPECTED_DEV100_PRETEST_AUTH_KEYS = 100
EXPECTED_DEV100_PRETEST_TOTAL_KEYS = 278
EXPECTED_PRETEST_K_SAMPLES = 16

EXPECTED_PRETEST_PROVENANCE: dict[str, tuple[str, ...]] = {
    "student_model": ("Meta-Llama-3.1-8B-Instruct", "student-8b", "meta-llama/Llama-3.1-8B-Instruct"),
    "dtype": ("bfloat16", "bf16"),
    "judge_model": ("Qwen4-35B-A3B", "qwen4-35b-a3b", "Qwen/Qwen4-35B-A3B"),
    "tokenizer": ("Meta-Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"),
    "math_verify_version": ("0.8.0",),
    "latex2sympy2_extended_version": ("1.10.2",),
}

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def is_valid_sha256_hex(val: Optional[str]) -> bool:
    return bool(isinstance(val, str) and _HEX64_RE.match(val.strip().lower()))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_qwen36_weight_lock(
    weight_dir: Path,
    *,
    strict_metadata_sha: bool = True,
    verify_shard_sizes: bool = True,
) -> dict[str, Any]:
    """Verify Qwen3.6-27B bf16 weights, chat template, config, and shard sizes (no quantization)."""
    assert_no_forbidden_t078_path(weight_dir)
    lock = T078_QWEN36_LOCK_SPEC
    wdir = Path(weight_dir)
    is_symlink = wdir.is_symlink()
    realpath = str(Path(os.path.realpath(str(wdir))))
    if not wdir.exists():
        raise FileNotFoundError(
            f"HARD STOP: Qwen3.6-27B weight dir missing: {wdir} (realpath={realpath})"
        )

    cfg_path = wdir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        raise FileNotFoundError(f"HARD STOP: Qwen3.6-27B missing/empty config.json under {realpath}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("quantization_config") is not None:
        raise AssertionError(
            f"HARD STOP: Qwen3.6-27B has quantization_config ({cfg.get('quantization_config')}); "
            "quantized fallback is strictly forbidden."
        )

    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    if cfg.get("architectures") != lock["architectures"]:
        raise AssertionError(
            f"HARD STOP: Qwen3.6-27B architectures mismatch: {cfg.get('architectures')} != {lock['architectures']}"
        )
    if cfg.get("model_type") != lock["model_type"]:
        raise AssertionError(
            f"HARD STOP: Qwen3.6-27B model_type mismatch: {cfg.get('model_type')} != {lock['model_type']}"
        )
    dtype = tc.get("dtype") or tc.get("torch_dtype") or cfg.get("dtype") or cfg.get("torch_dtype")
    if str(dtype).lower() not in ("bfloat16", "bf16"):
        raise AssertionError(f"HARD STOP: Qwen3.6-27B dtype must be bfloat16, got {dtype!r}")
    if int(tc.get("max_position_embeddings") or 0) != int(lock["max_position_embeddings"]):
        raise AssertionError(
            f"HARD STOP: Qwen3.6-27B max_position_embeddings mismatch: {tc.get('max_position_embeddings')}"
        )

    meta_hashes: dict[str, str] = {}
    meta_files = (
        ("config.json", "config_sha256"),
        ("tokenizer_config.json", "tokenizer_config_sha256"),
        ("generation_config.json", "generation_config_sha256"),
        ("chat_template.jinja", "chat_template_sha256"),
        ("model.safetensors.index.json", "index_sha256"),
    )
    for fname, lock_key in meta_files:
        fpath = wdir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            raise FileNotFoundError(f"HARD STOP: Qwen3.6-27B missing/empty {fname} under {realpath}")
        got_sha = sha256_file(fpath)
        meta_hashes[fname] = got_sha
        if strict_metadata_sha and got_sha != lock[lock_key]:
            raise AssertionError(
                f"HARD STOP: Qwen3.6-27B {fname} SHA-256 mismatch: got {got_sha}, expected {lock[lock_key]}"
            )

    idx_obj = json.loads((wdir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_names = sorted(set((idx_obj.get("weight_map") or {}).values()))
    if len(shard_names) != int(lock["shard_count"]):
        raise AssertionError(
            f"HARD STOP: Qwen3.6-27B shard count mismatch: got {len(shard_names)}, expected {lock['shard_count']}"
        )

    total_bytes = 0
    for sname in shard_names:
        sp = wdir / sname
        if not sp.is_file() or sp.stat().st_size == 0:
            raise FileNotFoundError(f"HARD STOP: Qwen3.6-27B missing/empty shard {sname} under {realpath}")
        total_bytes += sp.stat().st_size
    if verify_shard_sizes and total_bytes != int(lock["total_shard_bytes"]):
        raise AssertionError(
            f"HARD STOP: Qwen3.6-27B total shard bytes mismatch: got {total_bytes}, expected {lock['total_shard_bytes']}"
        )

    return {
        "model_key": "qwen36_27b",
        "ok": True,
        "configured_path": str(wdir),
        "is_symlink": is_symlink,
        "realpath": realpath,
        "dtype": str(dtype),
        "shard_count": len(shard_names),
        "total_shard_bytes": total_bytes,
        "meta_hashes": meta_hashes,
        "weight_lock_sha256": meta_hashes["model.safetensors.index.json"],
        "template_sha256": meta_hashes["chat_template.jinja"],
    }


def verify_student_weight_lock(student_dir: Path) -> dict[str, Any]:
    """Verify Llama-3.1-8B-Instruct directory exists, is bf16, and is unquantized."""
    assert_no_forbidden_t078_path(student_dir)
    sdir = Path(student_dir)
    realpath = str(Path(os.path.realpath(str(sdir))))
    if not sdir.exists():
        raise FileNotFoundError(f"HARD STOP: Student weight dir missing: {sdir}")
    cfg_path = sdir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        raise FileNotFoundError(f"HARD STOP: Student config.json missing/empty under {realpath}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("quantization_config") is not None:
        raise AssertionError("HARD STOP: Student model must not be quantized.")
    dtype = cfg.get("torch_dtype") or cfg.get("dtype")
    if str(dtype).lower() not in ("bfloat16", "bf16"):
        raise AssertionError(f"HARD STOP: Student dtype must be bfloat16, got {dtype!r}")
    return {
        "model_key": "student_8b",
        "ok": True,
        "configured_path": str(sdir),
        "is_symlink": sdir.is_symlink(),
        "realpath": realpath,
        "dtype": str(dtype),
        "config_sha256": sha256_file(cfg_path),
    }


def probe_qwen36_template_serialization(tokenizer: Any) -> dict[str, Any]:
    """Verify native Qwen3.6-27B chat_template serialization (zero fallback, <think> open, history preserved)."""
    msgs_t1 = [
        {"role": "system", "content": "SYS_PROBE"},
        {"role": "user", "content": "USER_T1"},
    ]
    r1 = tokenizer.apply_chat_template(
        msgs_t1, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    if "<|im_start|>assistant\n<think>\n" not in r1:
        raise AssertionError("HARD STOP: Qwen3.6 chat_template did not open <think> generation prompt")

    msgs_t2 = [
        {"role": "system", "content": "SYS_PROBE"},
        {"role": "user", "content": "USER_T1"},
        {"role": "assistant", "content": "<think>\nT1_PRIVATE_THOUGHT\n</think>\nT1_VISIBLE"},
        {"role": "user", "content": "USER_T2"},
    ]
    from training.cs_bsp_t053.author_render import render_teacher_prompt

    r2 = render_teacher_prompt(
        tokenizer,
        "SYS_PROBE",
        msgs_t2[1:],
        enable_thinking=True,
        preserve_thinking=True,
    )
    if "T1_PRIVATE_THOUGHT" not in r2:
        raise AssertionError("HARD STOP: render_teacher_prompt(preserve_thinking=True) dropped prior <think>")

    eos_token = getattr(tokenizer, "eos_token", None)
    if eos_token != "<|im_end|>":
        raise AssertionError(f"HARD STOP: Expected eos_token='<|im_end|>', got {eos_token!r}")

    return {
        "ok": True,
        "eos_token": eos_token,
        "preserve_thinking_verified": True,
        "generation_prompt_opens_think": True,
        "template_sha256": T078_QWEN36_LOCK_SPEC["chat_template_sha256"],
    }


def verify_frozen_dev100_pretest(
    pretest_ckpt_path: Path,
    *,
    expected_sha256: Optional[str] = None,
    stage0_collect_evidence: bool = False,
    provenance_meta: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Verify frozen Dev-100 pretest (278 keys = 178 selfbuilt + 100 author, k=16, 0 failures, SHA-256)."""
    assert_no_forbidden_t078_path(pretest_ckpt_path)
    p = Path(pretest_ckpt_path)
    if not p.is_file() or p.stat().st_size == 0:
        raise FileNotFoundError(f"HARD STOP: Frozen Dev-100 pretest file missing/empty: {p}")

    actual_sha = sha256_file(p)
    if not stage0_collect_evidence:
        if not is_valid_sha256_hex(expected_sha256):
            raise AssertionError(
                "HARD STOP: Stage 1/2 requires an explicit confirmed 64-hex --expected-pretest-sha256."
            )
        if actual_sha != expected_sha256.strip().lower():
            raise AssertionError(
                f"HARD STOP: Frozen pretest SHA-256 mismatch: got {actual_sha}, expected {expected_sha256}"
            )
    elif expected_sha256 is not None and actual_sha != expected_sha256.strip().lower():
        raise AssertionError(
            f"HARD STOP: Frozen pretest SHA-256 mismatch: got {actual_sha}, expected {expected_sha256}"
        )

    seen_keys: set[tuple[str, str]] = set()
    dup_keys: list[list[str]] = []
    sb_count = 0
    auth_count = 0
    other_line_count = 0
    bad_records: list[str] = []

    for line_no, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        rec = json.loads(raw_line)
        sid = str(rec.get("source_id", "")).strip()
        vid = str(rec.get("variant_id", "")).strip()
        if not sid or not vid:
            bad_records.append(f"line_{line_no}:missing_source_or_variant_id")
            continue
        key = (sid, vid)
        if key in seen_keys:
            dup_keys.append([sid, vid])
        seen_keys.add(key)

        line_val = str(rec.get("line", "")).strip().lower()
        if line_val == "selfbuilt":
            sb_count += 1
        elif line_val == "author":
            auth_count += 1
        else:
            other_line_count += 1

        # Verify strict k=16 writer invariants (t049_test_sw/pretest.py)
        k_samples = int(rec.get("k_samples", -1))
        n_scored = int(rec.get("n_scored", -1))
        student_calls = int(rec.get("student_calls", -1))
        student_failed = int(rec.get("student_failed", 0))
        grader_failed = int(rec.get("grader_tech_failed", 0))
        if (
            k_samples != EXPECTED_PRETEST_K_SAMPLES
            or n_scored != EXPECTED_PRETEST_K_SAMPLES
            or student_calls != EXPECTED_PRETEST_K_SAMPLES
            or student_failed != 0
            or grader_failed != 0
        ):
            bad_records.append(
                f"{sid}::{vid}:k={k_samples},scored={n_scored},calls={student_calls},"
                f"sfail={student_failed},gfail={grader_failed}"
            )

    if dup_keys:
        raise AssertionError(f"HARD STOP: Duplicate (source_id, variant_id) keys in frozen pretest: {dup_keys[:5]}")
    if bad_records:
        raise AssertionError(f"HARD STOP: Frozen pretest failed k=16 / zero-fail invariants: {bad_records[:5]}")
    if other_line_count != 0:
        raise AssertionError(f"HARD STOP: Frozen pretest has {other_line_count} records with unknown line label")
    if len(seen_keys) != EXPECTED_DEV100_PRETEST_TOTAL_KEYS:
        raise AssertionError(
            f"HARD STOP: Frozen pretest total keys={len(seen_keys)} != {EXPECTED_DEV100_PRETEST_TOTAL_KEYS}"
        )
    if sb_count != EXPECTED_DEV100_PRETEST_SB_KEYS or auth_count != EXPECTED_DEV100_PRETEST_AUTH_KEYS:
        raise AssertionError(
            f"HARD STOP: Frozen pretest split mismatch: sb={sb_count} (exp {EXPECTED_DEV100_PRETEST_SB_KEYS}), "
            f"auth={auth_count} (exp {EXPECTED_DEV100_PRETEST_AUTH_KEYS})"
        )

    if provenance_meta is not None:
        for field, allowed in EXPECTED_PRETEST_PROVENANCE.items():
            val = str(provenance_meta.get(field) or "")
            if val not in allowed:
                raise AssertionError(
                    f"HARD STOP: Frozen pretest provenance mismatch on {field}: got {val!r}, allowed={allowed}"
                )

    return {
        "ok": True,
        "path": str(p),
        "realpath": str(Path(os.path.realpath(str(p)))),
        "sha256": actual_sha,
        "total_keys": len(seen_keys),
        "selfbuilt_keys": sb_count,
        "author_keys": auth_count,
        "k_samples": EXPECTED_PRETEST_K_SAMPLES,
    }


def check_storage_floor(base: Path) -> dict[str, Any]:
    """Check /data free space (without asserting /dev/shm realpath)."""
    usage = shutil.disk_usage(str(base))
    free_gib = usage.free / (1024.0 ** 3)
    if free_gib < MIN_DATA_FREE_GIB:
        raise RuntimeError(
            f"HARD STOP: Free space on {base} is {free_gib:.2f} GiB < {MIN_DATA_FREE_GIB} GiB floor."
        )
    return {
        "base": str(base),
        "free_gib": round(free_gib, 2),
        "total_gib": round(usage.total / (1024.0 ** 3), 2),
        "ok": True,
    }


def verify_dev100_source_manifests() -> dict[str, Any]:
    """Verify frozen Dev-100 source dataset manifest SHA-256 locks (T-023/T-026/T-031)."""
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

    checks = (
        ("dev100_val_parquet", Path(DEFAULT_T026_VAL_PARQUET), EXPECTED_T026_VAL_PARQUET_SHA256),
        ("t023_variant_meta", Path(DEFAULT_T023_JSONL), EXPECTED_T023_JSONL_SHA256),
        ("t031_source_pretest", Path(DEFAULT_SOURCE_PRETEST_JSONL), EXPECTED_SOURCE_PRETEST_SHA256),
    )
    out: dict[str, Any] = {}
    for name, fpath, exp_sha in checks:
        assert_no_forbidden_t078_path(fpath)
        if not fpath.is_file():
            raise FileNotFoundError(f"HARD STOP: Dev-100 manifest file missing: {name} -> {fpath}")
        act = sha256_file(fpath)
        if act != exp_sha.strip().lower():
            raise AssertionError(
                f"HARD STOP: Dev-100 manifest SHA-256 mismatch on {name}: got {act}, expected {exp_sha}"
            )
        out[name] = {"path": str(fpath), "sha256": act, "ok": True}
    return {"ok": True, "files": out}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-078 CPU-only weight and frozen pretest lock verifier")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--qwen36-dir", default=T078_DEFAULT_MODEL_PATHS["qwen36_27b"])
    parser.add_argument("--qwen4-dir", default=T078_DEFAULT_MODEL_PATHS["qwen4_judge"])
    parser.add_argument("--student-dir", default=T078_DEFAULT_MODEL_PATHS["student_8b"])
    parser.add_argument("--pretest-ckpt", default=None)
    parser.add_argument("--expected-pretest-sha256", default=None)
    parser.add_argument("--stage0-collect-evidence", action="store_true")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    base = Path(args.base)
    pretest_path = (
        Path(args.pretest_ckpt)
        if args.pretest_ckpt
        else base / "runs" / "t051_cs_bsp_dev100_v1" / "pretest" / "pretest_ckpt.jsonl"
    )

    receipt = {
        "task": "T-078",
        "storage": check_storage_floor(base),
        "dev100_manifests": verify_dev100_source_manifests(),
        "qwen36_27b": verify_qwen36_weight_lock(Path(args.qwen36_dir)),
        "qwen4_judge": verify_qwen4_weight_lock(qwen4_dir=Path(args.qwen4_dir)),
        "student_8b": verify_student_weight_lock(Path(args.student_dir)),
        "frozen_pretest": verify_frozen_dev100_pretest(
            pretest_path,
            expected_sha256=args.expected_pretest_sha256,
            stage0_collect_evidence=bool(args.stage0_collect_evidence),
        ),
    }

    payload = json.dumps(receipt, indent=2, ensure_ascii=False)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
