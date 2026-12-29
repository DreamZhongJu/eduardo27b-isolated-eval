"""Configuration, redline guards, no-hash weight verification, and budget for Item 131 Step 1.

Follows:
  - Memo: 成绩单的零点在哪_什么都没教也有分_备忘录_20261229.md (Section 3)
  - Worker Rules #9 (bf16), #10 (math-verify==0.8.0, latex2sympy2-extended==1.10.2),
    #13 (machine-readable summary), #23 (n-merged failure accounting),
    #24 (local Qwen4-35B-A3B, Agnes=0), #25 (no realpath /dev/shm assert),
    #26 (试跑档: dev-only, <=8 GPUs, <=3h, not for paper, 1 independent reviewer pre-run).
  - 12-26 No-Hash Rule: never compute md5/sha256; check existence, shard counts, byte sizes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

# Default Pro 5000 base path
PRO5000_BASE: str = "/data/users/zhujie/bzhang/a_group_pro5000"

# Canonical arm names & execution order (no_notes & core pair FIRST so key readings lock early)
ARM_NO_NOTES: str = "no_notes"
ARM_SFT: str = "SFT"
ARM_EDUARDO: str = "Eduardo"
ARM_C3_THINK: str = "C3_think"
ARM_EXAMPLE_ONLY: str = "example_only"

ALL_ARMS_ORDER: tuple[str, ...] = (
    ARM_NO_NOTES,
    ARM_SFT,
    ARM_EDUARDO,
    ARM_C3_THINK,
    ARM_EXAMPLE_ONLY,
)
TRANSCRIPT_ARMS: tuple[str, ...] = (ARM_SFT, ARM_EDUARDO, ARM_C3_THINK)
CORE_ARMS_WITHOUT_EXAMPLE_ONLY: tuple[str, ...] = (
    ARM_NO_NOTES,
    ARM_SFT,
    ARM_EDUARDO,
    ARM_C3_THINK,
)
SAME_BATCH_PAIR: tuple[str, str] = (ARM_SFT, ARM_EDUARDO)
CROSS_BATCH_ARMS: tuple[str, ...] = (ARM_C3_THINK,)

SOURCE_ARM_ID_MAP: dict[str, str] = {
    ARM_SFT: "CS-BSP-27B-SFT",
    ARM_EDUARDO: "C7_edu27b",
    ARM_C3_THINK: "C3_think",
}

# Locked generation & truncation-ruler protocol (memo Section 3)
LOCKED_MAX_TOKENS: int = 2048
LENGTH_RULERS: tuple[int, ...] = (800, 1024, 2048)
LOCKED_STUDENT_TEMP: float = 0.6
LOCKED_STUDENT_MAX_MODEL_LEN: int = 12288
LOCKED_JUDGE_MAX_MODEL_LEN: int = 32768
LOCKED_CHUNK_N: int = 8

# Attempts per homework item
K_NO_NOTES: int = 32  # split into two 16-attempt halves (Half A / Half B)
K_EXAMPLE_ONLY: int = 32  # matches no_notes
K_DIALOGUE_PER_DLG: int = 16  # 4 dialogues x 16 = 64 attempts/item/arm
EXPECTED_DIALOGUES_PER_PROBLEM: int = 4
EXPECTED_DEV100_PROBLEMS: int = 100
EXPECTED_SELFBUILT_ITEMS: int = 178
EXPECTED_AUTHOR_ITEMS: int = 100
EXPECTED_TOTAL_ITEMS: int = 278
EXPECTED_DIALOGUES_PER_ARM: int = 400

EXPECTED_ATTEMPTS_BY_ARM: dict[str, int] = {
    ARM_NO_NOTES: EXPECTED_TOTAL_ITEMS * K_NO_NOTES,  # 8,896
    ARM_EXAMPLE_ONLY: EXPECTED_TOTAL_ITEMS * K_EXAMPLE_ONLY,  # 8,896
    ARM_SFT: EXPECTED_TOTAL_ITEMS * EXPECTED_DIALOGUES_PER_PROBLEM * K_DIALOGUE_PER_DLG,  # 17,792
    ARM_EDUARDO: EXPECTED_TOTAL_ITEMS * EXPECTED_DIALOGUES_PER_PROBLEM * K_DIALOGUE_PER_DLG,  # 17,792
    ARM_C3_THINK: EXPECTED_TOTAL_ITEMS * EXPECTED_DIALOGUES_PER_PROBLEM * K_DIALOGUE_PER_DLG,  # 17,792
}
EXPECTED_TOTAL_ATTEMPTS_ALL: int = sum(EXPECTED_ATTEMPTS_BY_ARM.values())  # 71,168
EXPECTED_TOTAL_ATTEMPTS_NO_EX: int = (
    EXPECTED_TOTAL_ATTEMPTS_ALL - EXPECTED_ATTEMPTS_BY_ARM[ARM_EXAMPLE_ONLY]
)  # 62,272

# Smoke & trial-tier limits
SMOKE_NUM_PROBLEMS: int = 3
SMOKE_DIALOGUES_PER_PROBLEM: int = 1
MAX_TRIAL_HOURS: float = 3.0
TECH_FAIL_ABORT_THRESHOLD: float = 0.01
MAX_FILL_PASSES: int = 2
HIGH_PRETEST_THRESHOLD: float = 0.75

# Statistics constants (same convention as T-085)
BOOTSTRAP_DRAWS: int = 10_000
BOOTSTRAP_SEED: int = 42
BOOTSTRAP_ALPHA: float = 0.05

# T-085 measured end-to-end throughput at max_tokens=800 (6x8B + 1xQwen4 TP2): 106,752 / 5,544.688 s
T085_MEASURED_APS_AT_800: float = 106_752.0 / 5_544.688

PROTOCOL_CONFIG: dict[str, Any] = {
    "dtype": "bfloat16",
    "student_model": "Meta-Llama-3.1-8B-Instruct",
    "student_max_model_len": LOCKED_STUDENT_MAX_MODEL_LEN,
    "student_temperature": LOCKED_STUDENT_TEMP,
    "student_max_tokens": LOCKED_MAX_TOKENS,
    "student_chunk_n": LOCKED_CHUNK_N,
    "length_rulers": list(LENGTH_RULERS),
    "ruler_interpretation": "post_hoc_length_cap_sensitivity",
    "ruler_equivalence_disclaimer": "Post-hoc truncation of 2048-token generations is NOT equivalent to re-generating with max_tokens=800 or 1024.",
    "judge_model": "Qwen4-35B-A3B",
    "judge_max_model_len": LOCKED_JUDGE_MAX_MODEL_LEN,
    "agnes_concurrency": 0,
    "math_verify_version": "0.8.0",
    "latex2sympy2_extended_version": "1.10.2",
    "latex2sympy2_version_note": "1.5.4 (printed if installed; asserted when present)",
    "omitted_turn_placeholder": "(hidden)",
    "training_enabled": False,
    "new_tutoring_enabled": False,
    "paper_eligible": False,
    "tier": "trial",
    "cross_batch_arms": list(CROSS_BATCH_ARMS),
}

# Read-only input paths on Pro 5000
DEFAULT_T053_STAGE3_JSONL = (
    f"{PRO5000_BASE}/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl"
)
DEFAULT_T053_STAGE1_JSONL = (
    f"{PRO5000_BASE}/runs/t053_cs_bsp_27b_v1/stage1_eval/transcripts/dev100_27b_eval.jsonl"
)
DEFAULT_PRETEST_CKPT = f"{PRO5000_BASE}/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl"
DEFAULT_DEV100_VAL_PARQUET = f"{PRO5000_BASE}/data/routeA_t026/val.parquet"
DEFAULT_AUTHOR_LOOKUP_JSON = f"{PRO5000_BASE}/runs/t051_cs_bsp_dev100_v1/author_transfer_lookup.json"
DEFAULT_RUN_DIR = f"{PRO5000_BASE}/runs/item131_scorecard_zero_v1/step1"

# Recorded weight expectations (12-26 No-Hash Rule)
RECORDED_QWEN4_SHARD_COUNT: int = 33
RECORDED_QWEN4_TOTAL_SHARD_BYTES: int = 113_646_722_552
RECORDED_STUDENT_8B_SHARD_COUNT: int = 4

# Hard redline path guard: NEVER touch test sets, train pool, Dev-500, t081, t074, t090
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "test500",
    "test_500",
    "test-500",
    "test_set",
    "testset",
    "author494",
    "author_494",
    "author-494",
    "selfbuilt499",
    "selfbuilt_499",
    "selfbuilt-499",
    "t049_test",
    "t056_test",
    "t020_",
    "t021_",
    "t022_",
    "t033_",
    "t080_",
    "dev500",
    "dev_500",
    "dev-500",
    "train.parquet",
    "train_pool",
    "t081_",
    "t081_work",
    "t074_",
    "t074_grpo",
    "t090_",
    "t090_closed",
)


def assert_no_forbidden_path(path: Path | str) -> None:
    """Hard redline guard blocking test sets, train pool, Dev-500, t081, t074, t090."""
    low = str(path).lower().replace("\\", "/")
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise PermissionError(
                f"REDLINE VIOLATION: Item 131 path contains forbidden token {tok!r}: {path}"
            )


def verify_weight_dir_no_hash(
    weight_dir: Path,
    *,
    label: str,
    expected_shard_count: Optional[int] = None,
    expected_total_shard_bytes: Optional[int] = None,
) -> dict[str, Any]:
    """Verify model weight directory WITHOUT computing any hash or asserting /dev/shm realpath."""
    is_symlink = weight_dir.is_symlink()
    if not weight_dir.exists():
        raise FileNotFoundError(f"HARD STOP: {label} weight dir missing: {weight_dir}")
    cfg_path = weight_dir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        raise FileNotFoundError(f"HARD STOP: {label} config.json missing/empty: {weight_dir}")

    idx_path = weight_dir / "model.safetensors.index.json"
    single_path = weight_dir / "model.safetensors"
    if idx_path.is_file() and idx_path.stat().st_size > 0:
        idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(str(v) for v in (idx_obj.get("weight_map") or {}).values()))
    elif single_path.is_file() and single_path.stat().st_size > 0:
        shard_names = ["model.safetensors"]
    else:
        raise FileNotFoundError(f"HARD STOP: {label} missing safetensors index/file: {weight_dir}")

    missing_shards: list[str] = []
    total_shard_bytes = 0
    for sname in shard_names:
        sp = weight_dir / sname
        if not sp.is_file() or sp.stat().st_size == 0:
            missing_shards.append(sname)
        else:
            total_shard_bytes += int(sp.stat().st_size)

    if missing_shards:
        raise FileNotFoundError(f"HARD STOP: {label} missing shards: {missing_shards[:5]}")
    if expected_shard_count is not None and len(shard_names) != int(expected_shard_count):
        raise AssertionError(
            f"HARD STOP: {label} shard count {len(shard_names)} != expected {expected_shard_count}"
        )
    if expected_total_shard_bytes is not None and total_shard_bytes != int(expected_total_shard_bytes):
        raise AssertionError(
            f"HARD STOP: {label} bytes {total_shard_bytes} != expected {expected_total_shard_bytes}"
        )

    return {
        "ok": True,
        "label": label,
        "configured_path": str(weight_dir),
        "is_symlink": is_symlink,
        "realpath": str(Path(os.path.realpath(str(weight_dir)))),
        "n_shards": len(shard_names),
        "total_shard_bytes": total_shard_bytes,
        "hash_computed": False,
    }


def estimate_wall_hours(
    *,
    smoke_attempts: Optional[int] = None,
    smoke_seconds: Optional[float] = None,
    total_attempts: int = EXPECTED_TOTAL_ATTEMPTS_ALL,
    overhead_seconds: float = 600.0,
) -> dict[str, Any]:
    """Estimate wall-clock hours from T-085 baseline (max 800) or live smoke measurement."""
    base_low_h = (total_attempts / T085_MEASURED_APS_AT_800 + overhead_seconds) / 3600.0
    # At max_tokens=2048 expect 1.2x-1.8x longer average generation than T-085's 800-cap
    out: dict[str, Any] = {
        "total_attempts": int(total_attempts),
        "t085_aps_at_800": round(T085_MEASURED_APS_AT_800, 3),
        "offline_hours_est_low_1x": round(base_low_h, 2),
        "offline_hours_est_high_1p8x": round(base_low_h * 1.8, 2),
    }
    if smoke_attempts and smoke_seconds and smoke_attempts > 0 and smoke_seconds > 0:
        aps = float(smoke_attempts) / float(smoke_seconds)
        est_h = (float(total_attempts) / aps + overhead_seconds) / 3600.0
        est_no_ex_h = (float(EXPECTED_TOTAL_ATTEMPTS_NO_EX) / aps + overhead_seconds) / 3600.0
        out["smoke_aps"] = round(aps, 3)
        out["smoke_projected_hours_all"] = round(est_h, 2)
        out["smoke_projected_hours_no_example_only"] = round(est_no_ex_h, 2)
        out["smoke_projected_hours_all_buffered_1p15"] = round(est_h * 1.15, 2)
        out["smoke_projected_hours_no_ex_buffered_1p15"] = round(est_no_ex_h * 1.15, 2)
    return out


def decide_example_only_budget(
    *,
    smoke_attempts: int,
    smoke_seconds: float,
    max_hours: float = MAX_TRIAL_HOURS,
    buffer_factor: float = 1.15,
) -> dict[str, Any]:
    """Pre-registered memo rule: if projected > 3h, cut example_only; if still > 3h, stop."""
    est = estimate_wall_hours(
        smoke_attempts=smoke_attempts,
        smoke_seconds=smoke_seconds,
        total_attempts=EXPECTED_TOTAL_ATTEMPTS_ALL,
    )
    proj_all = float(est["smoke_projected_hours_all"]) * buffer_factor
    proj_no_ex = float(est["smoke_projected_hours_no_example_only"]) * buffer_factor
    if proj_all <= max_hours:
        return {
            "action": "RUN_ALL_5_ARMS",
            "include_example_only": True,
            "projected_hours_buffered": round(proj_all, 2),
            "max_hours": max_hours,
            "estimate": est,
        }
    if proj_no_ex <= max_hours:
        return {
            "action": "CUT_EXAMPLE_ONLY_OVER_3H",
            "include_example_only": False,
            "projected_hours_buffered": round(proj_no_ex, 2),
            "max_hours": max_hours,
            "estimate": est,
        }
    return {
        "action": "STOP_OVER_3H_EVEN_WITHOUT_EXAMPLE_ONLY",
        "include_example_only": False,
        "projected_hours_buffered": round(proj_no_ex, 2),
        "max_hours": max_hours,
        "estimate": est,
    }


def _map_gen_tier_3band(g_tier: str) -> str:
    low = str(g_tier or "").strip().lower()
    if low in ("easy", "nearby", "near"):
        return "easy"
    if low in ("moderate", "medium", "mid"):
        return "moderate"
    return "hard"


def resolve_author_lookup_readonly(
    *,
    base_dir: Path,
    preferred_path: Optional[Path] = None,
) -> tuple[Optional[Path], dict[str, Any]]:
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
        assert_no_forbidden_path(cand)
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict) and len(data) >= 95:
                return cand, data
    return None, {}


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

    assert_no_forbidden_path(val_parquet)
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


def load_pretest_ckpt_readonly(ckpt_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Read T-051 pretest_ckpt.jsonl strictly read-only (no copies, no hashes)."""
    assert_no_forbidden_path(ckpt_path)
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return out
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            key = (str(rec["source_id"]), str(rec["variant_id"]))
            if key in out:
                raise ValueError(f"Duplicate pretest key: {key}")
            out[key] = rec
    return out


def attach_pretest_reference(
    problems: list[dict[str, Any]],
    pretest_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    """Attach T-051 pretest p_pre / n_correct_hybrid as read-only reference metadata."""
    missing: list[str] = []
    n_sb = 0
    n_auth = 0
    for prob in problems:
        sid = str(prob["source_id"])
        for v in prob["selfbuilt_variants"]:
            vid = str(v["variant_id"])
            rec = pretest_by_key.get((sid, vid))
            if rec is None:
                missing.append(f"{sid}::{vid}")
                continue
            n_scored = int(rec.get("n_scored", 0) or 0)
            n_corr = int(rec.get("n_correct_hybrid", rec.get("n_correct", 0)) or 0)
            if n_scored <= 0:
                missing.append(f"{sid}::{vid}(n_scored=0)")
                continue
            v["ref_pretest_p_pre"] = float(rec.get("p_pre", n_corr / n_scored))
            v["ref_pretest_n_correct"] = n_corr
            v["ref_pretest_n_scored"] = n_scored
            n_sb += 1
        av = prob.get("author_variant")
        if av is not None:
            rec = pretest_by_key.get((sid, "author_transfer"))
            if rec is None:
                missing.append(f"{sid}::author_transfer")
            else:
                n_scored = int(rec.get("n_scored", 0) or 0)
                n_corr = int(rec.get("n_correct_hybrid", rec.get("n_correct", 0)) or 0)
                if n_scored <= 0:
                    missing.append(f"{sid}::author_transfer(n_scored=0)")
                else:
                    av["ref_pretest_p_pre"] = float(rec.get("p_pre", n_corr / n_scored))
                    av["ref_pretest_n_correct"] = n_corr
                    av["ref_pretest_n_scored"] = n_scored
                    n_auth += 1
    return {
        "ok": len(missing) == 0,
        "matched_selfbuilt": n_sb,
        "matched_author": n_auth,
        "missing_count": len(missing),
        "missing_sample": missing[:5],
    }
