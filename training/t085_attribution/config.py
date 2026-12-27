"""Configuration, redline path guards, no-hash weight verification, and GPU budget for T-085.

Follows:
  - T-085 Card v1, Audit Report (2026-12-27), & Inbox #1/#2
  - Worker Rules #9 (bf16), #10 (math-verify==0.8.0, latex2sympy2-extended==1.10.2),
    #13 (machine-readable summary), #24 (local Qwen4, Agnes=0), #25 (no realpath /dev/shm assert),
    and 12-26 No-Hash Rule (never compute md5/sha256).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from training.t056_test500.fair_config import (
    LOCKED_STUDENT_MAX_MODEL_LEN,
    LOCKED_STUDENT_POSTTEST_CHUNK_N,
    LOCKED_STUDENT_POSTTEST_K,
    LOCKED_VLLM_MAX_MODEL_LEN,
)
from training.t070_csbsp_supplement.arm_configs import (
    DEFAULT_MODEL_PATHS,
    PRO5000_BASE,
    assert_no_forbidden_stage01_path,
)
from training.t070_csbsp_supplement.gpu_budget import MEASURED_BENCHMARKS

# Exact match to training/routeA_reward/stage2_dev_sim.py lines 83-84
LOCKED_STUDENT_FINAL_TEMP: float = 0.6
LOCKED_STUDENT_FINAL_MAX_TOKENS: int = 800

# Canonical arm labels in T-085 -> source arm_id in existing JSONL files
T085_ARMS_ORDER: tuple[str, ...] = ("A7", "Eduardo", "Echo")
T085_SOURCE_ARM_ID: dict[str, str] = {
    "A7": "CS-BSP-27B-SFT",
    "Eduardo": "C7_edu27b",
    "Echo": "ECHO",
}
T085_NEW_MODES_ORDER: tuple[str, ...] = ("T", "B")  # T MUST complete before B
T085_ALL_MODES: tuple[str, ...] = ("N", "T", "B")

# Locked T-085 thresholds (Card Section 4 "现行读法", locked 2026-12-27 per Inbox #4)
ECHO_NET_UPPER_THRESHOLD: float = 0.05  # +5 percentage points (raw score scale [0, 1])
PLACEHOLDER_EMPTY_GATE_THRESHOLD: float = 0.01  # > 1% empty after removing "(hidden)" in any arm's T
BORDERLINE_MARGIN_PP: float = 0.02  # C1/C2 CI bound < 2 percentage points from threshold -> mark "临界"
BORDERLINE_C3_MARGIN_PP: float = 0.0075  # C3 CI bound < 0.75 percentage points from 0 -> mark "临界"
BOOTSTRAP_DRAWS: int = 10_000
BOOTSTRAP_SEED: int = 42
BOOTSTRAP_ALPHA: float = 0.05
TECH_FAIL_ABORT_THRESHOLD: float = 0.01

MAX_FILL_PASSES: int = 2  # extra passes over still-missing slots before stopping ahead of mode B

# Registered teacher turns (补审二). Positions are (arm, bucket, dialogue_idx, teacher_turn_idx).
# Problem ids stay on the server (locked_registry.json), never in this public repo.
EXPECTED_TEACHER_TURNS_TOTAL: int = 8037
EXPECTED_PROTOCOL_BLOCK_TURNS: tuple[tuple[str, str, int, int], ...] = (("A7", "nonfinal_seen", 1, 4),)
EXPECTED_MULTI_CLOSE_TURNS: tuple[tuple[str, str, int, int], ...] = (
    ("Eduardo", "final_unseen", 0, 7),
    ("Eduardo", "final_unseen", 0, 10),
)
EXPECTED_AFFECTED_DIALOGUES: dict[str, int] = {"A7": 8, "Eduardo": 2, "Echo": 0}
# From the same Pro 5000 receipt (subclassify-v1). The two lengths (chars the student saw, chars left by
# v5) tie each registered position to one concrete turn without publishing its problem id.
EXPECTED_TEACHER_TURNS_BY_BUCKET: dict[str, int] = {"final_unseen": 1196, "nonfinal_seen": 6841}
EXPECTED_RULE_TURN_CHARS: tuple[tuple[str, str, int, int, int, int], ...] = (
    ("A7", "nonfinal_seen", 1, 4, 832, 532),
    ("Eduardo", "final_unseen", 0, 7, 101, 92),
    ("Eduardo", "final_unseen", 0, 10, 103, 95),
)

EXPECTED_DEV100_PROBLEMS: int = 100
EXPECTED_DIALOGUES_PER_PROBLEM: int = 4
EXPECTED_DIALOGUES_PER_ARM: int = 400
EXPECTED_SELFBUILT_ITEMS: int = 178
EXPECTED_AUTHOR_ITEMS: int = 100
EXPECTED_TOTAL_ITEMS: int = 278
EXPECTED_POSTTEST_K: int = int(LOCKED_STUDENT_POSTTEST_K)  # 16
EXPECTED_POSTTEST_CHUNK_N: int = int(LOCKED_STUDENT_POSTTEST_CHUNK_N)  # 8
EXPECTED_ATTEMPTS_PER_ARM_MODE: int = (
    EXPECTED_TOTAL_ITEMS * EXPECTED_DIALOGUES_PER_PROBLEM * EXPECTED_POSTTEST_K
)  # 17,792
EXPECTED_FULL_ATTEMPTS_TOTAL: int = (
    EXPECTED_ATTEMPTS_PER_ARM_MODE * len(T085_ARMS_ORDER) * len(T085_NEW_MODES_ORDER)
)  # 106,752

SMOKE_NUM_PROBLEMS: int = 3
SMOKE_DIALOGUES_PER_PROBLEM: int = 1

# Locked runtime / grading protocol
T085_PROTOCOL_CONFIG: dict[str, Any] = {
    "dtype": "bfloat16",
    "student_model": "Meta-Llama-3.1-8B-Instruct",
    "student_max_model_len": int(LOCKED_STUDENT_MAX_MODEL_LEN),
    "student_posttest_k": EXPECTED_POSTTEST_K,
    "student_posttest_chunk_n": EXPECTED_POSTTEST_CHUNK_N,
    "student_temperature": float(LOCKED_STUDENT_FINAL_TEMP),
    "student_max_tokens": int(LOCKED_STUDENT_FINAL_MAX_TOKENS),
    "judge_model": "Qwen4-35B-A3B",
    "judge_max_model_len": int(LOCKED_VLLM_MAX_MODEL_LEN),
    "agnes_concurrency": 0,
    "math_verify_version": "0.8.0",
    "latex2sympy2_extended_version": "1.10.2",
    "omitted_turn_placeholder": "(hidden)",
    "training_enabled": False,
}

# Default Pro 5000 paths (all read-only inputs for Stage 0/1)
DEFAULT_T053_STAGE3_JSONL = (
    f"{PRO5000_BASE}/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl"
)
DEFAULT_T070_STAGE1_DIR = f"{PRO5000_BASE}/runs/t070_csbsp_supplement_v1/stage1/full"
DEFAULT_T070_ECHO_JSONL = f"{DEFAULT_T070_STAGE1_DIR}/transcripts/ECHO.jsonl"
DEFAULT_PRETEST_CKPT = f"{PRO5000_BASE}/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl"
DEFAULT_DEV100_VAL_PARQUET = f"{PRO5000_BASE}/data/routeA_t026/val.parquet"
DEFAULT_AUTHOR_LOOKUP_JSON = f"{PRO5000_BASE}/runs/t051_cs_bsp_dev100_v1/author_transfer_lookup.json"
DEFAULT_T085_RUN_DIR = f"{PRO5000_BASE}/runs/t085_attribution_v1"

# Extra forbidden path tokens for T-085 Stage 0/1 (no test set, train pool, Dev-500, t081_work, t074)
FORBIDDEN_T085_EXTRA_TOKENS: tuple[str, ...] = (
    "dev500",
    "dev_500",
    "dev-500",
    "train.parquet",
    "train_pool",
    "t081_work",
    "t074_grpo",
)

# Recorded Qwen4 & Student-8B expectations (no hash recomputation)
RECORDED_QWEN4_SHARD_COUNT: int = 33
RECORDED_QWEN4_TOTAL_SHARD_BYTES: int = 113_646_722_552
RECORDED_STUDENT_8B_SHARD_COUNT: int = 4


def assert_no_forbidden_t085_path(path: Path | str) -> None:
    """Hard redline guard: T-085 Stage 0/1 must never touch test set, train pool, Dev-500, or t081/t074."""
    assert_no_forbidden_stage01_path(path)
    low = str(path).lower()
    for tok in FORBIDDEN_T085_EXTRA_TOKENS:
        if tok in low:
            raise PermissionError(
                f"REDLINE VIOLATION: T-085 Stage 0/1 path contains forbidden token {tok!r}: {path}"
            )


def verify_weight_dir_no_hash(
    weight_dir: Path,
    *,
    label: str,
    expected_shard_count: Optional[int] = None,
    expected_total_shard_bytes: Optional[int] = None,
    recorded_lock_json: Optional[Path] = None,
    recorded_lock_key: Optional[str] = None,
) -> dict[str, Any]:
    """Check model weight directory WITHOUT computing any hash (12-26 No-Hash Rule)."""
    is_symlink = weight_dir.is_symlink()
    if not weight_dir.exists():
        raise FileNotFoundError(
            f"HARD STOP: {label} weight dir missing: {weight_dir} (symlink={is_symlink})"
        )
    realpath = str(Path(os.path.realpath(str(weight_dir))))
    cfg_path = weight_dir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        raise FileNotFoundError(f"HARD STOP: {label} config.json missing/empty under {realpath}")

    idx_path = weight_dir / "model.safetensors.index.json"
    single_path = weight_dir / "model.safetensors"
    shard_names: list[str] = []
    if idx_path.is_file() and idx_path.stat().st_size > 0:
        idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = idx_obj.get("weight_map") or {}
        shard_names = sorted(set(str(v) for v in weight_map.values()))
    elif single_path.is_file() and single_path.stat().st_size > 0:
        shard_names = ["model.safetensors"]
    else:
        raise FileNotFoundError(
            f"HARD STOP: {label} missing safetensors index and single safetensors under {realpath}"
        )

    recorded_per_shard_bytes: dict[str, int] = {}
    recorded_checksums_present = False
    if (
        recorded_lock_json is not None
        and recorded_lock_json.is_file()
        and recorded_lock_key is not None
    ):
        try:
            lock_doc = json.loads(recorded_lock_json.read_text(encoding="utf-8"))
            files_meta = ((lock_doc.get("models") or {}).get(recorded_lock_key) or {}).get("files") or {}
            if files_meta:
                recorded_checksums_present = True
                for fn, meta in files_meta.items():
                    if fn.endswith(".safetensors") and isinstance(meta, Mapping) and "bytes" in meta:
                        recorded_per_shard_bytes[str(fn)] = int(meta["bytes"])
        except Exception:
            pass

    missing_shards: list[str] = []
    size_mismatches: list[str] = []
    total_shard_bytes = 0
    for sname in shard_names:
        sp = weight_dir / sname
        if not sp.is_file() or sp.stat().st_size == 0:
            missing_shards.append(sname)
        else:
            sz = int(sp.stat().st_size)
            total_shard_bytes += sz
            if sname in recorded_per_shard_bytes and sz != recorded_per_shard_bytes[sname]:
                size_mismatches.append(f"{sname}:{sz}!={recorded_per_shard_bytes[sname]}")

    if missing_shards:
        raise FileNotFoundError(
            f"HARD STOP: {label} missing/empty shards under {realpath}: {missing_shards[:5]}"
        )
    if size_mismatches:
        raise AssertionError(
            f"HARD STOP: {label} per-shard byte size mismatch under {realpath}: {size_mismatches[:5]}"
        )
    if expected_shard_count is not None and len(shard_names) != int(expected_shard_count):
        raise AssertionError(
            f"HARD STOP: {label} shard count mismatch: got {len(shard_names)}, expected {expected_shard_count}"
        )
    if expected_total_shard_bytes is not None and total_shard_bytes != int(expected_total_shard_bytes):
        raise AssertionError(
            f"HARD STOP: {label} total shard bytes mismatch: got {total_shard_bytes}, expected {expected_total_shard_bytes}"
        )

    return {
        "ok": True,
        "label": label,
        "configured_path": str(weight_dir),
        "is_symlink": is_symlink,
        "realpath": realpath,
        "config_bytes": int(cfg_path.stat().st_size),
        "index_bytes": int(idx_path.stat().st_size) if idx_path.is_file() else 0,
        "n_shards": len(shard_names),
        "total_shard_bytes": total_shard_bytes,
        "recorded_lock_used": recorded_checksums_present,
        "recorded_per_shard_bytes_checked": len(recorded_per_shard_bytes),
        "hash_computed": False,
    }


def estimate_t085_stage1_hours(
    *,
    total_attempts: int = EXPECTED_FULL_ATTEMPTS_TOTAL,
    measured_smoke_attempts: Optional[int] = None,
    measured_smoke_seconds: Optional[float] = None,
    student_gpus: int = 6,
) -> dict[str, Any]:
    """Estimate T-085 Stage 1 wall-clock hours on 8 GPUs (1x Qwen4 TP2 + 6x Student 8B)."""
    scale_vs_t070_35k = float(total_attempts) / 35_584.0
    t070_card_low_h = 0.51 * scale_vs_t070_35k
    t070_card_high_h = 1.30 * scale_vs_t070_35k

    s1_bench = MEASURED_BENCHMARKS["t070_stage1_retry_357314calls"]
    sec_per_slot_2gpu = float(s1_bench["wall_seconds"]) / float(s1_bench["retried_posttest_slots"])
    n_slots = float(total_attempts) / (EXPECTED_TOTAL_ITEMS / EXPECTED_DEV100_PROBLEMS * EXPECTED_POSTTEST_K)
    gpu_factor = max(1.0, float(student_gpus) / 2.0)
    scaled_6gpu_low_h = (n_slots * (sec_per_slot_2gpu / (gpu_factor * 0.90))) / 3600.0
    scaled_6gpu_high_h = (n_slots * (sec_per_slot_2gpu / (gpu_factor * 0.70))) / 3600.0

    out: dict[str, Any] = {
        "gpu_layout": f"1x Qwen4-35B-A3B TP2 (GPUs 0-1) + {student_gpus}x Student 8B (GPUs 2-7)",
        "total_student_attempts": int(total_attempts),
        "t_only_student_attempts": int(total_attempts // 2),
        "t070_35k_scaled_pure_hours": [round(t070_card_low_h, 2), round(t070_card_high_h, 2)],
        "t070_6gpu_efficiency_scaled_pure_hours": [round(scaled_6gpu_low_h, 2), round(scaled_6gpu_high_h, 2)],
        "recommended_booking_hours": [
            round(max(1.5, min(t070_card_low_h, scaled_6gpu_low_h) + 0.15), 2),
            round(max(4.0, t070_card_high_h * 1.05), 2),
        ],
        "t_only_hours_estimate": [
            round(t070_card_low_h * 0.5, 2),
            round(t070_card_high_h * 0.5, 2),
        ],
    }
    if (
        measured_smoke_attempts is not None
        and measured_smoke_seconds is not None
        and measured_smoke_attempts > 0
        and measured_smoke_seconds > 0
    ):
        aps = float(measured_smoke_attempts) / float(measured_smoke_seconds)
        est_sec = float(total_attempts) / aps
        out["smoke_measured_attempts_per_sec"] = round(aps, 3)
        out["smoke_scaled_full_hours"] = round(est_sec / 3600.0, 2)
        out["smoke_scaled_full_with_15pct_buffer_hours"] = round((est_sec * 1.15) / 3600.0, 2)
    return out


def resolve_author_lookup_readonly(
    *,
    base_dir: Path,
    preferred_path: Optional[Path] = None,
) -> tuple[Optional[Path], dict[str, Any]]:
    """Find and read Dev-100 author_transfer_lookup.json strictly read-only (no copies, no hashes)."""
    candidates: list[Path] = []
    if preferred_path is not None:
        candidates.append(preferred_path)
    candidates.extend(
        [
            base_dir / "runs" / "t051_cs_bsp_dev100_v1" / "author_transfer_lookup.json",
            base_dir / "runs" / "t045_ladder_dev46" / "author_transfer_lookup.json",
            base_dir / "runs" / "t038_stage3_full_20261203_233618" / "author_transfer_lookup.json",
            base_dir / "runs" / "t042_probe_c_dev100" / "author_transfer_lookup.json",
        ]
    )
    for cand in candidates:
        assert_no_forbidden_t085_path(cand)
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict) and len(data) >= 95:
                return cand, data
    return None, {}


def _map_gen_tier_3band(g_tier: str) -> str:
    low = str(g_tier or "").strip().lower()
    if low in ("easy", "nearby", "near"):
        return "easy"
    if low in ("moderate", "medium", "mid"):
        return "moderate"
    return "hard"


def load_dev100_problems_no_hash(
    *,
    val_parquet: Path,
    base_dir: Path,
    author_lookup_path: Optional[Path] = None,
    num_problems: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Load Dev-100 problems + self-built + author variants with ZERO hash computation."""
    import random
    import pandas as pd

    assert_no_forbidden_t085_path(val_parquet)
    if not val_parquet.is_file():
        raise FileNotFoundError(f"Missing Dev-100 val.parquet: {val_parquet}")

    df = pd.read_parquet(val_parquet)
    rows: list[dict[str, Any]] = []
    for idx in range(len(df)):
        ei_raw = df.iloc[idx]["extra_info"]
        ei = dict(ei_raw) if isinstance(ei_raw, dict) else json.loads(str(ei_raw))
        raw_vars = ei.get("variants")
        variants = json.loads(raw_vars) if isinstance(raw_vars, str) else list(raw_vars or [])
        sb_vars: list[dict[str, Any]] = []
        for v in variants:
            vc = dict(v)
            g_tier = str(vc.get("generation_tier") or vc.get("tier") or "nearby")
            sb_vars.append(
                {
                    "variant_id": str(vc["variant_id"]),
                    "problem": str(vc["problem"]),
                    "answer": str(vc["answer"]),
                    "generation_tier": g_tier,
                    "gen_tier_3band": _map_gen_tier_3band(g_tier),
                    "tier": g_tier,
                }
            )
        rows.append(
            {
                "row_idx": int(idx),
                "source_id": str(ei.get("source_id") or idx),
                "problem": str(ei["problem"]),
                "answer": str(ei["answer"]),
                "selfbuilt_variants": sb_vars,
            }
        )

    if num_problems <= 0 or num_problems >= len(rows):
        selected = rows
    else:
        rng = random.Random(seed)
        selected = rng.sample(rows, num_problems)

    lookup_used, author_lookup = resolve_author_lookup_readonly(
        base_dir=base_dir, preferred_path=author_lookup_path
    )
    problems: list[dict[str, Any]] = []
    for row in selected:
        sid = row["source_id"]
        a_entry = author_lookup.get(sid)
        author_var = None
        if isinstance(a_entry, Mapping) and str(a_entry.get("transfer_problem") or "").strip():
            author_var = {
                "variant_id": "author_transfer",
                "tier": "author",
                "problem": str(a_entry["transfer_problem"]),
                "answer": str(a_entry["transfer_answer"]),
            }
        problems.append({**row, "author_variant": author_var})

    return {
        "problems": problems,
        "val_bytes": int(val_parquet.stat().st_size),
        "total_val_rows": len(rows),
        "author_lookup_path": str(lookup_used) if lookup_used is not None else "",
        "author_lookup_count": len(author_lookup),
        "hash_computed": False,
    }
