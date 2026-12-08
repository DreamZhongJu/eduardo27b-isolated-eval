"""T-052 Stage 4 Online RL Orchestrator (Inbox #6, kit-v12).

Implements all 7 hard constraints from T-052 Inbox #6:
  1. Backs up SFT v2 best export (``checkpoints_v2_optc/epoch_2``) to ``/data`` with
     per-file SHA-256 verification; uses it as both Actor start and KL reference
     (``use_kl_loss=true``, ``kl_loss_type=low_var_kl``, ``kl_loss_coef=0.02``,
     ``ref.fsdp_config.param_offload=true``).
  2. Overrides ``EduardoAgentLoop`` single-turn cap from 150+512=662 to
     ``256 + 1792 = 2048`` tokens; ``max_prompt_length=2048``,
     ``max_response_length=10240``, ``max_model_len=12288``; verbatim 21-line
     ``teacher_prompt.txt`` (``enable_thinking=True``).
  3. Uses T-035 ``weighted_norm`` reward verbatim (``lambda_leak=0.15``,
     ``lambda_len=0.15``, ``norm_adv_by_std_in_grpo=true``, ZERO extra EOC penalty).
  4. Builds clean ``1,889``-row ``train_clean1889.parquet`` (zero T-041 & val overlap),
     disables training-time val eval (``val_before_train=false``, ``test_freq=999999``),
     runs ``T-039 --speedup v2`` (GPU 0-3 Tutor FSDP2 + GPU 0,1 Student sleep mode +
     GPU 4,5 & 6,7 dual local ``Qwen4-35B-A3B`` ``TP=2`` with T-046 JSON whitelist
     repair, ``n=3`` voting, ``Agnes=0``).
  5. Runs Step 0 CPU overlap check (v2 Turn-1 blanked vs FTF) and enforces automated
     Gate 1 (Step 5: tech fail <= 1%, KL finite, Step 4-5 ``[Phase] >= 90%``) and
     Gate 2 (Step 10: Step 8-10 vs Step 1-2 ``teaching_reject`` drop >= 5pp AND
     abs <= 30%, Step 8-10 ``[Phase] >= 90%``).
  6. Exports ONLY fixed final ``global_step_30`` to HF ``bf16`` under ``/data`` and
     cleans ``/dev/shm`` intermediate RL shards before Dev-100 evaluation.

Privacy guarantee:
  Zero problem text, gold answers, dialogue text, or student responses are ever
  printed to stdout/stderr or written to summary JSON files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.cs_bsp_t051.prompts_and_protocol import (  # noqa: E402
    assert_no_forbidden_test_paths,
    parse_cs_bsp_thinking_tags,
    split_teacher_thinking_and_visible,
)
from training.cs_bsp_t052.dataset_train_pool import (  # noqa: E402
    DEFAULT_T041_MATCHED_IDS_JSON,
    assert_zero_overlap_with_val,
    filter_val_overlaps,
    load_t041_excluded_train_ids,
)
from training.routeA_reward.simple_reward import wnorm_weight  # noqa: E402

# Stage 4 frozen hyperparameters (Inbox #6)
STAGE4_TOTAL_STEPS = 30
STAGE4_SAVE_FREQ = 5
STAGE4_TEST_FREQ = 999999
STAGE4_MAX_TOKENS_PER_TURN = 256
STAGE4_MAX_THINKING_TOKENS_PER_TURN = 1792
STAGE4_MAX_PROMPT_LENGTH = 2048
STAGE4_MAX_RESPONSE_LENGTH = 10240
STAGE4_MAX_MODEL_LEN = 12288
STAGE4_KL_LOSS_TYPE = "low_var_kl"
STAGE4_KL_LOSS_COEF = 0.02
STAGE4_LAMBDA_LEAK = 0.15
STAGE4_LAMBDA_LEN = 0.15
STAGE4_SIMPLE_ATTEMPTS = 16
STAGE4_TUTOR_ROLLOUT_UTIL = 0.35
STAGE4_STUDENT_GPU_UTIL = 0.40
STAGE4_JUDGE_GPU_UTIL = 0.90
STAGE4_STUDENT_CONCURRENCY = 16
STAGE4_JUDGE_CONCURRENCY = 24
STAGE4_GRADER_CONCURRENCY = 32
STAGE4_MAX_NUM_SEQS = 256
STAGE4_QWEN4_SERVED_NAME = "qwen4-35b-a3b"
STAGE4_EXPECTED_CLEAN_ROWS = 1889
STAGE4_REF_W_BAR = 4.192
STAGE4_W_BAR_SANITY_TOL = 0.05

# Stop-loss thresholds (Inbox #6 Constraint 5)
GATE1_STEP = 5
GATE1_TECH_FAIL_MAX = 0.01
GATE1_PHASE_PARSE_MIN = 0.90

GATE2_STEP = 10
GATE2_REJECT_DROP_PP_MIN = 5.0
GATE2_REJECT_ABS_MAX = 0.30
GATE2_PHASE_PARSE_MIN = 0.90

_BOXED_RE = re.compile(r"\\boxed\{")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_private_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _dir_sha256_manifest(root: Path) -> dict[str, dict[str, Any]]:
    manifest: dict[str, dict[str, Any]] = {}
    for fp in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = fp.relative_to(root).as_posix()
        manifest[rel] = {
            "bytes": int(fp.stat().st_size),
            "sha256": sha256_file(fp),
        }
    return manifest


def backup_sft_v2_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    manifest_json: Path,
) -> dict[str, Any]:
    """Copy SFT v2 best export to ``/data`` (if not already verified) and verify every file SHA-256."""
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    manifest_json = Path(manifest_json)

    # If backup already exists and matches saved manifest (and src if available), reuse directly.
    if dst_dir.is_dir() and manifest_json.is_file():
        saved = json.loads(manifest_json.read_text(encoding="utf-8"))
        saved_files = saved.get("files") or {}
        if saved_files:
            dst_now = _dir_sha256_manifest(dst_dir)
            if dst_now == saved_files:
                if not src_dir.is_dir() or _dir_sha256_manifest(src_dir) == saved_files:
                    return {
                        "reused_existing_backup": True,
                        "src_dir": str(src_dir),
                        "dst_dir": str(dst_dir),
                        "file_count": len(dst_now),
                        "total_bytes": sum(v["bytes"] for v in dst_now.values()),
                        "manifest_json": str(manifest_json),
                        "verified": True,
                    }

    if not src_dir.is_dir():
        raise FileNotFoundError(f"SFT v2 source checkpoint missing: {src_dir}")
    if not (src_dir / "config.json").is_file():
        raise FileNotFoundError(f"SFT v2 source checkpoint missing config.json: {src_dir}")

    src_manifest = _dir_sha256_manifest(src_dir)
    staging = dst_dir.with_name(f".{dst_dir.name}.staging.{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    dst_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    shutil.copytree(src_dir, staging)
    dst_manifest = _dir_sha256_manifest(staging)
    if dst_manifest != src_manifest:
        shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError("SFT v2 backup SHA-256 mismatch against source directory!")

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    os.replace(staging, dst_dir)

    payload = {
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "file_count": len(dst_manifest),
        "total_bytes": sum(v["bytes"] for v in dst_manifest.values()),
        "files": dst_manifest,
        "verified": True,
    }
    write_private_json(manifest_json, payload)
    return {
        "reused_existing_backup": False,
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "file_count": len(dst_manifest),
        "total_bytes": payload["total_bytes"],
        "manifest_json": str(manifest_json),
        "verified": True,
    }


def run_step0_v2_blanked_ftf_check(
    eval_jsonl: Path,
    out_json: Optional[Path] = None,
    *,
    arm_id: str = "cs_bsp_4b",
) -> dict[str, Any]:
    """Step 0 CPU check (Inbox #6 Constraint 5): count Turn-1 blanked dialogues and overlap with FTF."""
    eval_jsonl = Path(eval_jsonl)
    if not eval_jsonl.is_file():
        raise FileNotFoundError(f"Missing Stage 3 v2 Dev-100 eval JSONL: {eval_jsonl}")

    dedup: dict[str, dict[str, Any]] = {}
    with eval_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            if str(rec.get("arm_id")) != arm_id:
                continue
            key = f"{rec.get('source_id')}::{rec.get('dialogue_idx')}"
            dedup[key] = rec

    recs = list(dedup.values())
    cells = ("TTT", "TTF", "TFT", "TFF", "FTT", "FTF", "FFT", "FFF")
    crosstab_all = {c: 0 for c in cells}
    crosstab_t1_blank = {c: 0 for c in cells}
    crosstab_any_blank = {c: 0 for c in cells}

    t1_blank_cnt = 0
    any_blank_cnt = 0
    ftf_cnt = 0
    t1_blank_and_ftf = 0
    any_blank_and_ftf = 0

    for r in recs:
        k_ct = (
            ("T" if bool(r.get("ever_solved")) else "F")
            + ("T" if bool(r.get("eoc_used")) else "F")
            + ("T" if str(r.get("teaching")) == "OK" else "F")
        )
        crosstab_all[k_ct] = crosstab_all.get(k_ct, 0) + 1
        msgs = r.get("messages") or []
        asst_msgs = [str(m.get("content") or "") for m in msgs if isinstance(m, Mapping) and m.get("role") == "assistant"]
        t1_blank = False
        any_blank = False
        for idx, content in enumerate(asst_msgs):
            sp = split_teacher_thinking_and_visible(content, assume_thinking=True)
            if bool(sp.get("blanked")):
                any_blank = True
                if idx == 0:
                    t1_blank = True
        if t1_blank:
            t1_blank_cnt += 1
            crosstab_t1_blank[k_ct] = crosstab_t1_blank.get(k_ct, 0) + 1
        if any_blank:
            any_blank_cnt += 1
            crosstab_any_blank[k_ct] = crosstab_any_blank.get(k_ct, 0) + 1
        if k_ct == "FTF":
            ftf_cnt += 1
            if t1_blank:
                t1_blank_and_ftf += 1
            if any_blank:
                any_blank_and_ftf += 1

    n_dlgs = len(recs)
    result = {
        "arm_id": arm_id,
        "n_dialogues": n_dlgs,
        "turn1_blanked_dialogues": t1_blank_cnt,
        "turn1_blanked_rate": round(t1_blank_cnt / float(n_dlgs), 6) if n_dlgs else 0.0,
        "any_turn_blanked_dialogues": any_blank_cnt,
        "any_turn_blanked_rate": round(any_blank_cnt / float(n_dlgs), 6) if n_dlgs else 0.0,
        "ftf_dialogues": ftf_cnt,
        "turn1_blanked_and_ftf_overlap": t1_blank_and_ftf,
        "turn1_blanked_share_of_ftf": round(t1_blank_and_ftf / float(ftf_cnt), 6) if ftf_cnt else 0.0,
        "any_turn_blanked_and_ftf_overlap": any_blank_and_ftf,
        "any_turn_blanked_share_of_ftf": round(any_blank_and_ftf / float(ftf_cnt), 6) if ftf_cnt else 0.0,
        "crosstab_all": crosstab_all,
        "crosstab_turn1_blanked": crosstab_t1_blank,
        "crosstab_any_turn_blanked": crosstab_any_blank,
    }
    if out_json is not None:
        write_private_json(Path(out_json), result)
    return result


def _parse_extra_info_cell(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        return json.loads(raw)
    return {}


def build_clean_1889_parquet(
    *,
    src_train_parquet: Path,
    src_val_parquet: Path,
    t041_matched_json: Path = DEFAULT_T041_MATCHED_IDS_JSON,
    out_dir: Path,
    expected_clean_rows: Optional[int] = STAGE4_EXPECTED_CLEAN_ROWS,
    verify_w_bar: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Filter T-035 train.parquet to clean 1,889 rows (zero T-041 & val overlap) preserving schema."""
    import pandas as pd

    src_train_parquet = Path(src_train_parquet)
    src_val_parquet = Path(src_val_parquet)
    t041_matched_json = Path(t041_matched_json)
    out_dir = Path(out_dir)
    assert_no_forbidden_test_paths([src_train_parquet, src_val_parquet, t041_matched_json, out_dir])

    df_train = pd.read_parquet(src_train_parquet)
    df_val = pd.read_parquet(src_val_parquet)
    excluded_t041 = load_t041_excluded_train_ids(t041_matched_json)

    val_probs: list[dict[str, Any]] = []
    for idx in range(len(df_val)):
        row = df_val.iloc[idx]
        ei = _parse_extra_info_cell(row["extra_info"]) if "extra_info" in df_val.columns else {}
        val_probs.append(
            {
                "source_id": str(ei.get("source_id") if ei.get("source_id") is not None else idx),
                "problem": str(ei.get("problem") if ei.get("problem") is not None else row.get("problem", "")),
            }
        )

    candidates: list[dict[str, Any]] = []
    dropped_t041 = 0
    for idx in range(len(df_train)):
        row = df_train.iloc[idx]
        ei = _parse_extra_info_cell(row["extra_info"]) if "extra_info" in df_train.columns else {}
        sid = str(ei.get("source_id") if ei.get("source_id") is not None else idx)
        if sid in excluded_t041:
            dropped_t041 += 1
            continue
        prob = str(ei.get("problem") if ei.get("problem") is not None else row.get("problem", ""))
        candidates.append({"_row_idx": idx, "source_id": sid, "problem": prob})

    kept_candidates, val_drop = filter_val_overlaps(candidates, val_probs, jaccard_threshold=0.8)
    overlap_report = assert_zero_overlap_with_val(kept_candidates, val_probs, jaccard_threshold=0.8)

    keep_indices = [int(x["_row_idx"]) for x in kept_candidates]
    df_clean = df_train.iloc[keep_indices].reset_index(drop=True)

    if expected_clean_rows is not None and len(df_clean) != int(expected_clean_rows):
        raise ValueError(
            f"Expected exact {expected_clean_rows} clean training rows, got {len(df_clean)} "
            f"(raw={len(df_train)}, dropped_t041={dropped_t041}, val_drop={val_drop})"
        )

    # Verify zero T-041 source_id residue and compute exact W_mean on clean rows
    w_vals: list[float] = []
    variant_counts: dict[int, int] = {}
    for i in range(len(df_clean)):
        ei = _parse_extra_info_cell(df_clean.iloc[i]["extra_info"])
        sid = str(ei.get("source_id", ""))
        if sid in excluded_t041:
            raise AssertionError(f"T-041 excluded source_id leaked into clean parquet: {sid}")
        raw_v = ei.get("variants")
        vs = json.loads(raw_v) if isinstance(raw_v, str) else list(raw_v or [])
        if not vs:
            raise ValueError(f"Row {i} (source_id={sid}) missing variants for weighted_norm")
        variant_counts[len(vs)] = variant_counts.get(len(vs), 0) + 1
        w_vals.append(sum(wnorm_weight(int(v["n_correct_hybrid"])) for v in vs))

    w_mean = sum(w_vals) / float(len(w_vals)) if w_vals else 0.0
    if verify_w_bar and abs(w_mean - STAGE4_REF_W_BAR) > STAGE4_W_BAR_SANITY_TOL:
        raise ValueError(
            f"Clean train W_mean={w_mean:.6f} deviates too far from reference {STAGE4_REF_W_BAR}"
        )

    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    clean_train_path = out_dir / "train_clean1889.parquet"
    val_copy_path = out_dir / "val.parquet"
    df_clean.to_parquet(clean_train_path, index=False)
    shutil.copy2(src_val_parquet, val_copy_path)
    os.chmod(clean_train_path, 0o600)
    os.chmod(val_copy_path, 0o600)

    meta = {
        "src_train_parquet": str(src_train_parquet),
        "clean_train_parquet": str(clean_train_path),
        "raw_train_rows": int(len(df_train)),
        "t041_dropped_rows": int(dropped_t041),
        "val_id_dropped_rows": int(val_drop["dropped_val_id"]),
        "val_ngram_dropped_rows": int(val_drop["dropped_val_ngram"]),
        "clean_train_rows": int(len(df_clean)),
        "val_overlap_check": overlap_report,
        "variant_counts": dict(sorted(variant_counts.items())),
        "w_mean": round(w_mean, 6),
        "clean_train_sha256": sha256_file(clean_train_path),
    }
    write_private_json(out_dir / "clean1889_meta.json", meta)
    return clean_train_path, meta


def build_qwen4_judge_cmd(
    qwen4_py: Path,
    *,
    qwen4_model: Path,
    port: int,
    access_cfg: Optional[Path] = None,
    gpu_mem_util: float = STAGE4_JUDGE_GPU_UTIL,
    max_num_seqs: int = STAGE4_MAX_NUM_SEQS,
    language_model_only: bool = True,
    served_model_name: str = STAGE4_QWEN4_SERVED_NAME,
) -> list[str]:
    """Build vLLM launch command for local Qwen4-35B-A3B TP=2 judge replica (bf16, Agnes=0)."""
    cmd = [
        str(qwen4_py), "-B", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(qwen4_model),
        "--served-model-name", str(served_model_name),
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", f"{float(gpu_mem_util):.2f}",
        "--max-model-len", "32768",
        "--max-num-seqs", str(int(max_num_seqs)),
        "--tensor-parallel-size", "2",
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--reasoning-parser", "qwen4",
        "--moe-backend", "triton",
        "--disable-flashinfer-autotune",
    ]
    if language_model_only:
        cmd.append("--language-model-only")
    if access_cfg is not None:
        cmd.extend(["--log-config-file", str(access_cfg)])
    return cmd


def build_student_sleep_cmd(
    py_exe: Path,
    *,
    student_model: Path,
    student_name: str,
    port: int,
    access_cfg: Path,
    gpu_mem_util: float = STAGE4_STUDENT_GPU_UTIL,
    max_num_seqs: int = STAGE4_MAX_NUM_SEQS,
    use_numactl: bool = True,
) -> list[str]:
    """Build vLLM launch command for Student TP=1 sleep-mode replica (T-039 --speedup v2)."""
    cmd: list[str] = []
    if use_numactl:
        cmd.extend(["numactl", "--cpunodebind=0", "--membind=0"])
    cmd.extend([
        str(py_exe), "-B", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(student_model),
        "--served-model-name", str(student_name),
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", f"{float(gpu_mem_util):.2f}",
        "--max-model-len", "32768",
        "--max-num-seqs", str(int(max_num_seqs)),
        "--tensor-parallel-size", "1",
        "--data-parallel-size", "1",
        "--enable-sleep-mode",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--log-config-file", str(access_cfg),
    ])
    return cmd


def build_stage4_rl_launch_config(
    *,
    pcfg_mod: Any,
    build_trainer_env_fn: Any,
    base: Path,
    work: Path,
    ckpt_dir: Path,
    raytmp: Path,
    repo: Path,
    tutor_model: Path,
    student_name: str,
    interaction: Path,
    student_api_base: str,
    judge_api_base: str,
    student_ctrl_urls: Sequence[str],
    data_dir: Path,
    train_parquet_path: Path,
    w_bar: float,
    total_steps: int = STAGE4_TOTAL_STEPS,
    save_freq: int = STAGE4_SAVE_FREQ,
    test_freq: int = STAGE4_TEST_FREQ,
    resume_step: Optional[int] = None,
    code_root: Path = CODE_ROOT,
) -> tuple[list[str], dict[str, str], Path]:
    """Build exact Hydra overrides & trainer env for T-052 Stage 4 (Inbox #6 Constraints 1-4)."""
    tutor_gpus = [0, 1, 2, 3]
    student_gpus = [0, 1]
    all_gpus = [0, 1, 2, 3, 4, 5, 6, 7]
    conv_dir = work / "eduardo_conversations"

    if int(STAGE4_MAX_TOKENS_PER_TURN) + int(STAGE4_MAX_THINKING_TOKENS_PER_TURN) != 2048:
        raise AssertionError("Stage 4 single-turn budget must equal 2048")
    if int(test_freq) <= int(total_steps):
        raise ValueError(f"test_freq ({test_freq}) must exceed total_steps ({total_steps}) to avoid Dev-100 contact")

    overrides = pcfg_mod.build_overrides(
        base=base,
        work=work,
        ckpt_dir=ckpt_dir,
        raytmp=raytmp,
        student_name=student_name,
        interaction=interaction,
        total_steps=int(total_steps),
        save_freq=int(save_freq),
        test_freq=int(test_freq),
        tutor_gpus=len(tutor_gpus),
        optimizer_offload=True,
        student_concurrency=STAGE4_STUDENT_CONCURRENCY,
        judge_concurrency=STAGE4_JUDGE_CONCURRENCY,
        max_actor_ckpt_to_keep=1,
        resume_step=resume_step,
        reward_mode="weighted_norm",
        data_dir=data_dir,
        theta_scale=0.25,
        ladder_num_climbs=8,
        grader_max_concurrency=STAGE4_GRADER_CONCURRENCY,
        lambda_leak=STAGE4_LAMBDA_LEAK,
        lambda_len=STAGE4_LAMBDA_LEN,
        simple_total_attempts=STAGE4_SIMPLE_ATTEMPTS,
        wnorm_w_bar=float(w_bar),
        norm_adv_by_std_in_grpo=True,
        tutor_rollout_gpu_mem_util=STAGE4_TUTOR_ROLLOUT_UTIL,
        num_judge_replicas=2,
        num_student_replicas=2,
        judge_batch_n=True,
        student_batch_n=True,
        eduardo_conv_dir=str(conv_dir),
        code_root=code_root,
        max_tokens_per_turn=STAGE4_MAX_TOKENS_PER_TURN,
        max_thinking_tokens_per_turn=STAGE4_MAX_THINKING_TOKENS_PER_TURN,
        max_response_length=STAGE4_MAX_RESPONSE_LENGTH,
        max_model_len=STAGE4_MAX_MODEL_LEN,
        use_kl_loss=True,
        kl_loss_type=STAGE4_KL_LOSS_TYPE,
        kl_loss_coef=STAGE4_KL_LOSS_COEF,
        ref_param_offload=True,
        train_parquet_path=train_parquet_path,
        judge_model_name=STAGE4_QWEN4_SERVED_NAME,
        qwen4_json_whitelist=True,
    )

    layout = {
        "mode": "8gpu_colocated_dual_qwen4_v2",
        "speedup": "v2",
        "tutor_gpus": tutor_gpus,
        "student_gpus": student_gpus,
        "judge_gpus": [[4, 5], [6, 7]],
        "judge_replicas": 2,
        "judge_model": STAGE4_QWEN4_SERVED_NAME,
        "optimizer_offload": True,
        "student_concurrency": STAGE4_STUDENT_CONCURRENCY,
        "judge_concurrency": STAGE4_JUDGE_CONCURRENCY,
        "grader_max_concurrency": STAGE4_GRADER_CONCURRENCY,
        "reward_mode": "weighted_norm",
        "w_bar": float(w_bar),
        "lambda_leak": STAGE4_LAMBDA_LEAK,
        "lambda_len": STAGE4_LAMBDA_LEN,
        "max_tokens_per_turn": STAGE4_MAX_TOKENS_PER_TURN,
        "max_thinking_tokens_per_turn": STAGE4_MAX_THINKING_TOKENS_PER_TURN,
        "max_response_length": STAGE4_MAX_RESPONSE_LENGTH,
        "max_model_len": STAGE4_MAX_MODEL_LEN,
        "use_kl_loss": True,
        "kl_loss_type": STAGE4_KL_LOSS_TYPE,
        "kl_loss_coef": STAGE4_KL_LOSS_COEF,
        "eoc_extra_penalty": 0.0,
    }

    trainer_env = build_trainer_env_fn(
        base=base,
        work=work,
        ckpt_dir=ckpt_dir,
        raytmp=raytmp,
        tutor_gpus=tutor_gpus,
        all_gpus=all_gpus,
        student_gpus=student_gpus,
        layout=layout,
        repo=repo,
        tutor_model=tutor_model,
        student_api_base=student_api_base,
        judge_api_base=judge_api_base,
        start_step=resume_step or 0,
        total_steps=int(total_steps),
        save_freq=int(save_freq),
        test_freq=int(test_freq),
        max_ckpt_keep=1,
        check_step1_judge=False,
        check_step2_ratio=False,
        experiment="t052-stage4-cs-bsp-rl30",
        ckpt_hint=20_000_000_000,
    )
    trainer_env.update(
        {
            "PYTHONPATH": f"{code_root}:{code_root / 'training' / 'a_group_pro5000'}:{repo}",
            "PRO5000_REWARD_MODE": "weighted_norm",
            "PRO5000_WNORM_W_BAR": str(w_bar),
            "PRO5000_DATA_DIR": str(data_dir),
            "PRO5000_TRAIN_PARQUET_PATH": str(train_parquet_path),
            "PRO5000_THETA_SCALE": "0.25",
            "PRO5000_LADDER_CLIMBS": "8",
            "PRO5000_GRADER_CONC": str(STAGE4_GRADER_CONCURRENCY),
            "PRO5000_LAMBDA_LEAK": str(STAGE4_LAMBDA_LEAK),
            "PRO5000_LAMBDA_LEN": str(STAGE4_LAMBDA_LEN),
            "PRO5000_NORM_ADV_BY_STD": "1",
            "PRO5000_SIMPLE_ATTEMPTS": str(STAGE4_SIMPLE_ATTEMPTS),
            "ROUTEA_STEP_METRICS_DIR": str(work / "routeA-metrics"),
            "EDUARDO_CONV_DIR": str(conv_dir),
            "PRO5000_TUTOR_ROLLOUT_GPU_MEM_UTIL": str(STAGE4_TUTOR_ROLLOUT_UTIL),
            "PRO5000_JUDGE_REPLICAS": "2",
            "PRO5000_STUDENT_REPLICAS": "2",
            "PRO5000_JUDGE_BATCH_N": "1",
            "PRO5000_STUDENT_BATCH_N": "1",
            "PRO5000_STUDENT_CTRL_URLS": ",".join(student_ctrl_urls),
            "PRO5000_STUDENT_GPUS": ",".join(str(g) for g in student_gpus),
            "PRO5000_MAX_TOKENS_PER_TURN": str(STAGE4_MAX_TOKENS_PER_TURN),
            "PRO5000_MAX_THINKING_TOKENS_PER_TURN": str(STAGE4_MAX_THINKING_TOKENS_PER_TURN),
            "PRO5000_MAX_RESPONSE_LENGTH": str(STAGE4_MAX_RESPONSE_LENGTH),
            "PRO5000_MAX_MODEL_LEN": str(STAGE4_MAX_MODEL_LEN),
            "PRO5000_USE_KL_LOSS": "1",
            "PRO5000_KL_LOSS_TYPE": STAGE4_KL_LOSS_TYPE,
            "PRO5000_KL_LOSS_COEF": str(STAGE4_KL_LOSS_COEF),
            "PRO5000_REF_PARAM_OFFLOAD": "1",
            "PRO5000_JUDGE_MODEL_NAME": STAGE4_QWEN4_SERVED_NAME,
            "PRO5000_QWEN4_JSON_WHITELIST": "1",
            # Enforce Inbox #6 Step 5 & Step 10 stop-loss gates in Stage 4 monitor (not legacy T-035 rules)
            "PRO5000_ROUTEA_ENFORCE_GATES": "0",
        }
    )
    return overrides, trainer_env, conv_dir


def compute_step_conv_diagnostics(conv_jsonl: Path) -> dict[str, Any]:
    """Compute numeric-only [Phase] retention, student \\boxed{} rate, and reject counts from one step JSONL."""
    conv_jsonl = Path(conv_jsonl)
    if not conv_jsonl.is_file():
        return {
            "missing": True,
            "n_dialogues": 0,
            "total_teacher_turns": 0,
            "phase_parsed_turns": 0,
            "phase_parse_rate": 0.0,
            "student_boxed_dialogues": 0,
            "student_boxed_rate": 0.0,
            "teaching_reject_dialogues": 0,
            "teaching_reject_rate": 0.0,
            "no_leak_reject_dialogues": 0,
            "blanked_teacher_turns": 0,
        }

    n_dlgs = 0
    tot_t_turns = 0
    phase_turns = 0
    blank_turns = 0
    boxed_dlgs = 0
    teach_rej = 0
    leak_rej = 0

    with conv_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            n_dlgs += 1
            gates = row.get("gates") or {}
            if str(gates.get("teaching", "")).upper() == "REJECT":
                teach_rej += 1
            if str(gates.get("no_leak", "")).upper() == "REJECT":
                leak_rej += 1

            msgs = row.get("messages") or []
            seen_teacher = False
            has_student_boxed = False
            for m in msgs:
                if not isinstance(m, Mapping):
                    continue
                role = m.get("role")
                content = str(m.get("content") or "")
                if role == "assistant":
                    seen_teacher = True
                    tot_t_turns += 1
                    sp = split_teacher_thinking_and_visible(content, assume_thinking=True)
                    if bool(sp.get("blanked")):
                        blank_turns += 1
                    tags = parse_cs_bsp_thinking_tags(str(sp.get("thinking") or ""))
                    if tags.get("phase_parsed"):
                        phase_turns += 1
                elif role == "user" and seen_teacher:
                    if _BOXED_RE.search(content):
                        has_student_boxed = True
            if has_student_boxed:
                boxed_dlgs += 1

    return {
        "missing": False,
        "n_dialogues": n_dlgs,
        "total_teacher_turns": tot_t_turns,
        "phase_parsed_turns": phase_turns,
        "phase_parse_rate": (phase_turns / float(tot_t_turns)) if tot_t_turns > 0 else 0.0,
        "blanked_teacher_turns": blank_turns,
        "blanked_turn_rate": (blank_turns / float(tot_t_turns)) if tot_t_turns > 0 else 0.0,
        "student_boxed_dialogues": boxed_dlgs,
        "student_boxed_rate": (boxed_dlgs / float(n_dlgs)) if n_dlgs > 0 else 0.0,
        "teaching_reject_dialogues": teach_rej,
        "teaching_reject_rate": (teach_rej / float(n_dlgs)) if n_dlgs > 0 else 0.0,
        "no_leak_reject_dialogues": leak_rej,
    }


def _extract_step_metrics_brief(step_row: Mapping[str, Any], conv_diag: Mapping[str, Any]) -> dict[str, Any]:
    metrics = step_row.get("metrics") or {}
    ram = (step_row.get("routeA_metrics") or {}).get("metrics") or {}

    def _f(src: Mapping[str, Any], *keys: str) -> Optional[float]:
        for k in keys:
            v = src.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
        return None

    kl_val = _f(metrics, "actor/kl_loss", "actor/ppo_kl", "critic/kl")
    teach_rej = _f(ram, "eduardo/routeA2_gate_teaching_any_rate")
    if teach_rej is None and not conv_diag.get("missing"):
        teach_rej = float(conv_diag.get("teaching_reject_rate", 0.0))
    leak_rej = _f(ram, "eduardo/routeA2_gate_leak_any_rate") or 0.0
    gw_ok = _f(ram, "eduardo/routeA2_wnorm_g_over_w_mean") or 0.0
    valid_rate = _f(ram, "eduardo/routeA2_wnorm_valid_rate") or 0.0
    gw_all = gw_ok * valid_rate
    u_mean = _f(ram, "eduardo/routeA2_u_mean") or 0.0
    think_turn = _f(ram, "eduardo/routeA2_thinking_tokens_per_turn") or 0.0
    vis_turn = _f(ram, "eduardo/routeA2_visible_tokens_per_turn") or 0.0
    turns_dlg = _f(ram, "eduardo/routeA2_turns_per_dialogue") or 0.0
    step_s = _f(metrics, "timing_s/step")

    llm_calls = int(round(_f(ram, "eduardo/routeA_grader_llm_calls_total") or 0.0))
    llm_fail = int(round(_f(ram, "eduardo/routeA_grader_tech_failed_total") or 0.0))
    stu_calls = int(round(_f(ram, "eduardo/routeA2_posttest_student_calls_total") or 0.0))
    stu_fail = int(round(_f(ram, "eduardo/routeA2_posttest_student_failed_total") or 0.0))
    n_rollouts = int((step_row.get("routeA_metrics") or {}).get("n_rollouts") or conv_diag.get("n_dialogues") or 0)

    return {
        "step": int(step_row.get("step", 0)),
        "n_rollouts": n_rollouts,
        "kl_loss": kl_val,
        "kl_finite": (kl_val is not None) and math.isfinite(kl_val),
        "teaching_reject_rate": float(teach_rej or 0.0),
        "leak_reject_rate": float(leak_rej),
        "wnorm_g_over_w": float(gw_ok),
        "wnorm_g_over_w_all": float(gw_all),
        "u_mean": float(u_mean),
        "thinking_tokens_per_turn": float(think_turn),
        "visible_tokens_per_turn": float(vis_turn),
        "turns_per_dialogue": float(turns_dlg),
        "step_seconds": step_s,
        "grader_llm_calls": llm_calls,
        "grader_tech_failed": llm_fail,
        "posttest_student_calls": stu_calls,
        "posttest_student_failed": stu_fail,
        "total_teacher_turns": int(conv_diag.get("total_teacher_turns", 0)),
        "phase_parsed_turns": int(conv_diag.get("phase_parsed_turns", 0)),
        "phase_parse_rate": float(conv_diag.get("phase_parse_rate", 0.0)),
        "blanked_teacher_turns": int(conv_diag.get("blanked_teacher_turns", 0)),
        "student_boxed_dialogues": int(conv_diag.get("student_boxed_dialogues", 0)),
        "student_boxed_rate": float(conv_diag.get("student_boxed_rate", 0.0)),
    }


def _load_step_briefs(steps_dir: Path, conv_dir: Path, lo: int, hi: int) -> Optional[list[dict[str, Any]]]:
    briefs: list[dict[str, Any]] = []
    for s in range(lo, hi + 1):
        sp = steps_dir / f"{s}.json"
        if not sp.is_file():
            return None
        row = json.loads(sp.read_text(encoding="utf-8"))
        cd = compute_step_conv_diagnostics(conv_dir / f"step_{s:04d}.jsonl")
        briefs.append(_extract_step_metrics_brief(row, cd))
    return briefs


def _agg_window(briefs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tot_t = sum(int(b["total_teacher_turns"]) for b in briefs)
    tot_p = sum(int(b["phase_parsed_turns"]) for b in briefs)
    tot_b = sum(int(b["blanked_teacher_turns"]) for b in briefs)
    tot_r = sum(int(b["n_rollouts"]) for b in briefs)
    tot_box = sum(int(b["student_boxed_dialogues"]) for b in briefs)
    n = max(1, len(briefs))
    return {
        "steps": [int(b["step"]) for b in briefs],
        "n_rollouts": tot_r,
        "total_teacher_turns": tot_t,
        "phase_parsed_turns": tot_p,
        "phase_parse_rate": (tot_p / float(tot_t)) if tot_t > 0 else 0.0,
        "blanked_turn_rate": (tot_b / float(tot_t)) if tot_t > 0 else 0.0,
        "student_boxed_rate": (tot_box / float(tot_r)) if tot_r > 0 else 0.0,
        "teaching_reject_rate": sum(float(b["teaching_reject_rate"]) for b in briefs) / float(n),
        "wnorm_g_over_w": sum(float(b["wnorm_g_over_w"]) for b in briefs) / float(n),
        "wnorm_g_over_w_all": sum(float(b["wnorm_g_over_w_all"]) for b in briefs) / float(n),
    }


def evaluate_stage4_gate1_step5(steps_dir: Path, conv_dir: Path) -> Optional[dict[str, Any]]:
    """Inbox #6 Gate 1 at Step 5: cum tech fail <= 1%, KL finite, Step 4-5 [Phase] >= 90.0%."""
    briefs = _load_step_briefs(steps_dir, conv_dir, 1, GATE1_STEP)
    if briefs is None:
        return None
    tot_calls = sum(int(b["grader_llm_calls"]) + int(b["posttest_student_calls"]) for b in briefs)
    tot_fails = sum(int(b["grader_tech_failed"]) + int(b["posttest_student_failed"]) for b in briefs)
    fail_rate = (tot_fails / float(tot_calls)) if tot_calls > 0 else 0.0
    kl_all_finite = all(bool(b["kl_finite"]) for b in briefs)
    w45 = _agg_window(briefs[3:5])  # steps 4-5

    checks = {
        "cum_tech_fail_le_0p01": bool(fail_rate <= GATE1_TECH_FAIL_MAX + 1e-12),
        "kl_all_finite": bool(kl_all_finite),
        "phase_parse_step4_5_ge_0p90": bool(w45["phase_parse_rate"] >= GATE1_PHASE_PARSE_MIN - 1e-12),
    }
    return {
        "gate": "gate1_step5_smoke",
        "step": GATE1_STEP,
        "passed": all(checks.values()),
        "failed_checks": [k for k, v in checks.items() if not v],
        "checks": checks,
        "values": {
            "cum_calls": tot_calls,
            "cum_failures": tot_fails,
            "cum_tech_fail_rate": round(fail_rate, 6),
            "kl_losses_1_5": [b["kl_loss"] for b in briefs],
            "phase_parse_rate_4_5": round(w45["phase_parse_rate"], 6),
            "student_boxed_rate_4_5": round(w45["student_boxed_rate"], 6),
            "teaching_reject_rate_4_5": round(w45["teaching_reject_rate"], 6),
            "wnorm_g_over_w_all_4_5": round(w45["wnorm_g_over_w_all"], 6),
        },
        "steps_1_5": briefs,
    }


def evaluate_stage4_gate2_step10(steps_dir: Path, conv_dir: Path) -> Optional[dict[str, Any]]:
    """Inbox #6 Gate 2 at Step 10: Step 8-10 vs 1-2 teach_rej drop >= 5pp & abs <= 30%, [Phase] >= 90%."""
    briefs = _load_step_briefs(steps_dir, conv_dir, 1, GATE2_STEP)
    if briefs is None:
        return None
    tot_calls = sum(int(b["grader_llm_calls"]) + int(b["posttest_student_calls"]) for b in briefs)
    tot_fails = sum(int(b["grader_tech_failed"]) + int(b["posttest_student_failed"]) for b in briefs)
    fail_rate = (tot_fails / float(tot_calls)) if tot_calls > 0 else 0.0
    kl_all_finite = all(bool(b["kl_finite"]) for b in briefs)

    w12 = _agg_window(briefs[0:2])   # steps 1-2 (512 rollouts)
    w810 = _agg_window(briefs[7:10])  # steps 8-10 (768 rollouts)
    drop_pp = (w12["teaching_reject_rate"] - w810["teaching_reject_rate"]) * 100.0

    checks = {
        "cum_tech_fail_le_0p01": bool(fail_rate <= GATE1_TECH_FAIL_MAX + 1e-12),
        "kl_all_finite": bool(kl_all_finite),
        "teach_reject_drop_ge_5pp": bool(drop_pp >= GATE2_REJECT_DROP_PP_MIN - 1e-9),
        "teach_reject_8_10_le_0p30": bool(w810["teaching_reject_rate"] <= GATE2_REJECT_ABS_MAX + 1e-12),
        "phase_parse_8_10_ge_0p90": bool(w810["phase_parse_rate"] >= GATE2_PHASE_PARSE_MIN - 1e-12),
    }
    return {
        "gate": "gate2_step10_efficacy",
        "step": GATE2_STEP,
        "passed": all(checks.values()),
        "failed_checks": [k for k, v in checks.items() if not v],
        "checks": checks,
        "values": {
            "cum_calls": tot_calls,
            "cum_failures": tot_fails,
            "cum_tech_fail_rate": round(fail_rate, 6),
            "teach_reject_1_2": round(w12["teaching_reject_rate"], 6),
            "teach_reject_8_10": round(w810["teaching_reject_rate"], 6),
            "teach_reject_drop_pp": round(drop_pp, 4),
            "phase_parse_1_2": round(w12["phase_parse_rate"], 6),
            "phase_parse_8_10": round(w810["phase_parse_rate"], 6),
            "student_boxed_1_2": round(w12["student_boxed_rate"], 6),
            "student_boxed_8_10": round(w810["student_boxed_rate"], 6),
            "wnorm_g_over_w_1_2": round(w12["wnorm_g_over_w"], 6),
            "wnorm_g_over_w_8_10": round(w810["wnorm_g_over_w"], 6),
            "wnorm_g_over_w_all_1_2": round(w12["wnorm_g_over_w_all"], 6),
            "wnorm_g_over_w_all_8_10": round(w810["wnorm_g_over_w_all"], 6),
            "n_rollouts_1_2": w12["n_rollouts"],
            "n_rollouts_8_10": w810["n_rollouts"],
        },
    }


def monitor_stage4_rl_process(
    proc: Any,
    rl_work: Path,
    *,
    stop_fn: Callable[[Any], None],
    poll_s: float = 20.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[int, Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Poll step-statistics & eduardo_conversations, enforce Gate 1 (Step 5) and Gate 2 (Step 10)."""
    steps_dir = rl_work / "step-statistics"
    conv_dir = rl_work / "eduardo_conversations"
    seen_steps: set[int] = set()
    g1_res: Optional[dict[str, Any]] = None
    g2_res: Optional[dict[str, Any]] = None

    while True:
        rc = proc.poll()
        if steps_dir.is_dir():
            for sp in sorted(steps_dir.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0):
                if not sp.stem.isdigit():
                    continue
                s = int(sp.stem)
                if s in seen_steps:
                    continue
                try:
                    row = json.loads(sp.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                seen_steps.add(s)
                cd = compute_step_conv_diagnostics(conv_dir / f"step_{s:04d}.jsonl")
                b = _extract_step_metrics_brief(row, cd)
                print(
                    f"[t052_s4] step={s}/{STAGE4_TOTAL_STEPS} teach_rej={b['teaching_reject_rate']:.4f} "
                    f"phase={b['phase_parse_rate']:.4f} boxed={b['student_boxed_rate']:.4f} "
                    f"gw_ok={b['wnorm_g_over_w']:.4f} gw_all={b['wnorm_g_over_w_all']:.4f} "
                    f"kl={b['kl_loss']} step_s={b['step_seconds']}",
                    flush=True,
                )

        if g1_res is None:
            g1 = evaluate_stage4_gate1_step5(steps_dir, conv_dir)
            if g1 is not None:
                g1_res = g1
                write_private_json(rl_work / "gate1_step5_smoke.json", g1)
                print(
                    f"[t052_s4] GATE1_STEP5 passed={g1['passed']} "
                    f"fail_rate={g1['values']['cum_tech_fail_rate']:.5f} "
                    f"phase_4_5={g1['values']['phase_parse_rate_4_5']:.4f} "
                    f"failed={g1['failed_checks']}",
                    flush=True,
                )
                if not g1["passed"]:
                    stop_fn(proc)
                    return 4, g1_res, g2_res

        if g2_res is None:
            g2 = evaluate_stage4_gate2_step10(steps_dir, conv_dir)
            if g2 is not None:
                g2_res = g2
                write_private_json(rl_work / "gate2_step10_check.json", g2)
                print(
                    f"[t052_s4] GATE2_STEP10 passed={g2['passed']} "
                    f"rej_1_2={g2['values']['teach_reject_1_2']:.4f} "
                    f"rej_8_10={g2['values']['teach_reject_8_10']:.4f} "
                    f"drop_pp={g2['values']['teach_reject_drop_pp']:.2f} "
                    f"phase_8_10={g2['values']['phase_parse_8_10']:.4f} "
                    f"boxed_8_10={g2['values']['student_boxed_8_10']:.4f} "
                    f"failed={g2['failed_checks']}",
                    flush=True,
                )
                if not g2["passed"]:
                    stop_fn(proc)
                    return 5, g1_res, g2_res

        if rc is not None:
            return int(rc), g1_res, g2_res
        sleep_fn(poll_s)


def _vllm_supports_flag(py_exe: Path, flag: str, env: Optional[Mapping[str, str]] = None) -> bool:
    try:
        out = subprocess.run(
            [str(py_exe), "-B", "-m", "vllm.entrypoints.openai.api_server", "--help"],
            capture_output=True,
            text=True,
            timeout=60,
            env=dict(env) if env is not None else None,
        )
        return flag in (out.stdout + "\n" + out.stderr)
    except Exception:
        return False


def write_export_sha256_manifest(export_dir: Path, out_txt: Path) -> dict[str, Any]:
    """Write sorted per-file SHA-256 manifest for an exported HF model directory."""
    export_dir = Path(export_dir)
    out_txt = Path(out_txt)
    lines: list[str] = []
    for fp in sorted(p for p in export_dir.rglob("*") if p.is_file()):
        rel = fp.relative_to(export_dir).as_posix()
        lines.append(f"{sha256_file(fp)}  {rel}")
    out_txt.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(out_txt, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return {"manifest_path": str(out_txt), "file_count": len(lines)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-052 Stage 4 Online RL Orchestrator (Inbox #6, kit-v12)")
    ap.add_argument("--base", type=Path, default=Path("/data/users/zhujie/bzhang/a_group_pro5000"))
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--sft-v2-shm-dir", type=Path, required=True)
    ap.add_argument("--sft-v2-backup-dir", type=Path, required=True)
    ap.add_argument("--rl-ckpt-dir", type=Path, required=True)
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--qwen4-env-dir", type=Path, required=True)
    ap.add_argument("--qwen4-model-dir", type=Path, required=True)
    ap.add_argument("--student8b-model-dir", type=Path, required=True)
    ap.add_argument("--total-steps", type=int, default=STAGE4_TOTAL_STEPS)
    ap.add_argument("--save-freq", type=int, default=STAGE4_SAVE_FREQ)
    ap.add_argument("--resume-step", type=int, default=0)
    args = ap.parse_args(argv)

    import pro5000_config as pcfg
    from pro5000_trainer_entry import sleep_student_endpoints, verify_model_extra_checkpoint
    from stage2_pilot import (
        base_subprocess_env,
        build_trainer_env,
        ensure_eduardo_repo,
        make_ray_tmp,
        pick_free_ports,
        terminate_pg,
        terminate_procs,
        wait_for_http_health,
        write_access_log_config,
        write_interaction_yaml,
    )
    from stage2_precheck import snapshot_gpus
    from stage3_formal import export_hf_step, verify_stage3_gpus_clean
    from telemetry import Sampler

    base = args.base.resolve()
    run_dir = args.run_dir.resolve()
    rl_work = run_dir / "stage4_rl"
    rl_work.mkdir(mode=0o700, parents=True, exist_ok=True)
    for sub in ("queue-metrics", "routeA-metrics", "val-statistics", "eduardo_conversations", "step-statistics", "data"):
        (rl_work / sub).mkdir(mode=0o700, exist_ok=True)

    # 1. Backup SFT v2 epoch_2 to /data with SHA-256 verification
    backup_info = backup_sft_v2_checkpoint(
        args.sft_v2_shm_dir,
        args.sft_v2_backup_dir,
        run_dir / "sft_v2_epoch2_backup_sha256.json",
    )
    print(
        f"[t052_s4] backup_ok reused={backup_info['reused_existing_backup']} "
        f"files={backup_info['file_count']} bytes={backup_info['total_bytes']}",
        flush=True,
    )

    # 2. Step 0 CPU check: Stage 3 v2 Turn-1 blanked vs FTF overlap
    v2_eval_jsonl = run_dir / "stage3_v2_optc" / "transcripts" / "dev100_4b_eval.jsonl"
    step0_info = run_step0_v2_blanked_ftf_check(v2_eval_jsonl, rl_work / "step0_v2_blanked_ftf.json")
    print(
        f"[t052_s4] step0_cpu n={step0_info['n_dialogues']} "
        f"turn1_blanked={step0_info['turn1_blanked_dialogues']} "
        f"any_blanked={step0_info['any_turn_blanked_dialogues']} "
        f"ftf={step0_info['ftf_dialogues']} "
        f"t1_blank_and_ftf={step0_info['turn1_blanked_and_ftf_overlap']} "
        f"any_blank_and_ftf={step0_info['any_turn_blanked_and_ftf_overlap']}",
        flush=True,
    )

    # 3. Build clean 1,889-row training parquet (zero T-041 & val overlap)
    src_data_dir = base / "data" / "routeA2_t035"
    clean_data_dir = rl_work / "data"
    clean_train_parquet, clean_meta = build_clean_1889_parquet(
        src_train_parquet=src_data_dir / "train.parquet",
        src_val_parquet=src_data_dir / "val.parquet",
        t041_matched_json=DEFAULT_T041_MATCHED_IDS_JSON,
        out_dir=clean_data_dir,
        expected_clean_rows=STAGE4_EXPECTED_CLEAN_ROWS,
        verify_w_bar=True,
    )
    w_bar = float(clean_meta["w_mean"])
    print(
        f"[t052_s4] clean_train_ok rows={clean_meta['clean_train_rows']} "
        f"t041_drop={clean_meta['t041_dropped_rows']} val_ngram_drop={clean_meta['val_ngram_dropped_rows']} "
        f"w_bar={w_bar:.6f} sha={clean_meta['clean_train_sha256'][:12]}",
        flush=True,
    )

    py_exe = Path(sys.executable)
    qwen4_py = args.qwen4_env_dir / "bin" / "python"
    repo = ensure_eduardo_repo(base)
    ckpt_dir = args.rl_ckpt_dir.resolve()
    ckpt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    trainer_entry = PRO5000_DIR / "pro5000_trainer_entry.py"

    ports = pick_free_ports([18961, 18962, 18971, 18972, 18973, 18974])
    s_lb_port, j_proxy_port, s0_port, s1_port, j0_port, j1_port = ports
    student_api_base = f"http://127.0.0.1:{s_lb_port}/v1"
    judge_api_base = f"http://127.0.0.1:{j_proxy_port}/v1"
    student_ctrl_urls = [f"http://127.0.0.1:{s0_port}", f"http://127.0.0.1:{s1_port}"]

    token = os.environ.get("SERVING_API_KEY") or secrets.token_urlsafe(32)
    student_name = f"Llama-3.1-8B-Instruct-{os.environ.get('USER') or 'root'}"
    interaction = write_interaction_yaml(repo, rl_work, student_name, student_api_base, STAGE4_STUDENT_CONCURRENCY)
    access_cfg = write_access_log_config(rl_work)
    env_base = base_subprocess_env(base)
    env_base["VLLM_API_KEY"] = token
    env_base["SERVING_API_KEY"] = token

    resume_step = int(args.resume_step) if int(args.resume_step) > 0 else None
    raytmp = make_ray_tmp(base)
    managed_procs: list[tuple[str, subprocess.Popen]] = []
    sampler: Optional[Any] = None

    try:
        overrides, trainer_env, conv_dir = build_stage4_rl_launch_config(
            pcfg_mod=pcfg,
            build_trainer_env_fn=build_trainer_env,
            base=base,
            work=rl_work,
            ckpt_dir=ckpt_dir,
            raytmp=raytmp,
            repo=repo,
            tutor_model=args.sft_v2_backup_dir.resolve(),
            student_name=student_name,
            interaction=interaction,
            student_api_base=student_api_base,
            judge_api_base=judge_api_base,
            student_ctrl_urls=student_ctrl_urls,
            data_dir=clean_data_dir,
            train_parquet_path=clean_train_parquet,
            w_bar=w_bar,
            total_steps=int(args.total_steps),
            save_freq=int(args.save_freq),
            test_freq=STAGE4_TEST_FREQ,
            resume_step=resume_step,
            code_root=CODE_ROOT,
        )
        env_base["EDUARDO_CONV_DIR"] = str(conv_dir)

        # 4. Hydra CPU preflight BEFORE spinning up any GPU server
        pcfg.run_preflight(
            python_exe=py_exe,
            trainer_entry=trainer_entry,
            repo=repo,
            work=rl_work,
            tutor_model=args.sft_v2_backup_dir.resolve(),
            student_api_base=student_api_base,
            judge_api_base=judge_api_base,
            overrides=overrides,
            check_env=trainer_env,
            code_root=CODE_ROOT,
        )
        print("[t052_s4] hydra_preflight_ok (256+1792=2048, kl=0.02, clean1889, test_freq=999999)", flush=True)

        # Verify all 8 GPUs are clean
        snap1 = snapshot_gpus()
        time.sleep(2)
        snap2 = snapshot_gpus()
        verify_stage3_gpus_clean(snap1, snap2)

        def spawn(name: str, cmd: list[str], extra_env: dict[str, str], log_name: str) -> subprocess.Popen:
            log_f = (rl_work / log_name).open("ab")
            try:
                p = subprocess.Popen(
                    cmd,
                    env=dict(env_base, **extra_env),
                    cwd=rl_work,
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                log_f.close()
            managed_procs.append((name, p))
            return p

        # 5. Start dual Qwen4-35B-A3B TP=2 on GPU 4,5 & GPU 6,7 (Agnes=0)
        qwen4_ld = f"{args.qwen4_env_dir / 'lib'}"
        qwen4_path = f"{args.qwen4_env_dir / 'bin'}:{os.environ.get('PATH', '/usr/bin:/bin')}"
        qwen4_probe_env = dict(env_base, LD_LIBRARY_PATH=qwen4_ld, PATH=qwen4_path)
        qwen4_probe_env.pop("PYTHONPATH", None)
        q4_has_lm_only = _vllm_supports_flag(qwen4_py, "--language-model-only", env=qwen4_probe_env)
        q4_has_log_cfg = _vllm_supports_flag(qwen4_py, "--log-config-file", env=qwen4_probe_env)

        judge_backends: list[str] = []
        for j_idx, (j_pair, j_port) in enumerate(zip(([4, 5], [6, 7]), (j0_port, j1_port))):
            j_cmd = build_qwen4_judge_cmd(
                qwen4_py,
                qwen4_model=args.qwen4_model_dir.resolve(),
                port=j_port,
                access_cfg=access_cfg if q4_has_log_cfg else None,
                gpu_mem_util=STAGE4_JUDGE_GPU_UTIL,
                max_num_seqs=STAGE4_MAX_NUM_SEQS,
                language_model_only=q4_has_lm_only,
                served_model_name=STAGE4_QWEN4_SERVED_NAME,
            )
            q4_env = {
                "CUDA_VISIBLE_DEVICES": ",".join(map(str, j_pair)),
                "VLLM_USE_FLASHINFER_SAMPLER": "0",
                "LD_LIBRARY_PATH": qwen4_ld,
                "PATH": qwen4_path,
                "PYTHONPATH": "",
            }
            spawn(f"judge_{j_idx}", j_cmd, q4_env, f"judge_{j_idx}.log")
            judge_backends.append(f"http://127.0.0.1:{j_port}")
            time.sleep(3)

        # 6. Start dual Llama-3.1-8B-Instruct Student sleep-mode on GPU 0 & GPU 1
        has_numactl = shutil.which("numactl") is not None
        student_backends: list[str] = []
        for s_idx, (gpu_id, s_port) in enumerate(zip((0, 1), (s0_port, s1_port))):
            s_cmd = build_student_sleep_cmd(
                py_exe,
                student_model=args.student8b_model_dir.resolve(),
                student_name=student_name,
                port=s_port,
                access_cfg=access_cfg,
                gpu_mem_util=STAGE4_STUDENT_GPU_UTIL,
                max_num_seqs=STAGE4_MAX_NUM_SEQS,
                use_numactl=has_numactl,
            )
            spawn(
                f"student_{s_idx}",
                s_cmd,
                {"CUDA_VISIBLE_DEVICES": str(gpu_id), "VLLM_SERVER_DEV_MODE": "1"},
                f"student_{s_idx}.log",
            )
            student_backends.append(f"http://127.0.0.1:{s_port}")
            time.sleep(2)

        # 7. Start least-inflight loopback serving_proxy.py
        proxy_cmd = [
            str(py_exe), "-B", str(PRO5000_DIR / "serving_proxy.py"),
            "--work", str(rl_work),
            "--student-port", str(s_lb_port), "--student-backends", *student_backends,
            "--judge-port", str(j_proxy_port), "--judge-backends", *judge_backends,
        ]
        spawn("proxy", proxy_cmd, {"CUDA_VISIBLE_DEVICES": ""}, "proxy.log")

        for name, proc in managed_procs:
            if name.startswith("student_"):
                port = s0_port if name == "student_0" else s1_port
                wait_for_http_health(f"http://127.0.0.1:{port}/health", proc, name, timeout_s=420)
            elif name.startswith("judge_"):
                port = j0_port if name == "judge_0" else j1_port
                wait_for_http_health(f"http://127.0.0.1:{port}/health", proc, name, timeout_s=600)
            elif name == "proxy":
                wait_for_http_health(f"http://127.0.0.1:{s_lb_port}/health", proc, "proxy-student", timeout_s=30)
                wait_for_http_health(f"http://127.0.0.1:{j_proxy_port}/health", proc, "proxy-judge", timeout_s=30)

        sleep_dt = sleep_student_endpoints(student_backends, api_key=token)
        print(f"[t052_s4] serving_ready dual_qwen4 + dual_student_slept ({sleep_dt:.2f}s)", flush=True)

        # 8. Launch veRL 30-step RL trainer + Gate 1 (Step 5) & Gate 2 (Step 10) monitor
        sampler = Sampler(rl_work / "tutor-telemetry.jsonl", (0, 1, 2, 3, 4, 5, 6, 7), lambda: (), interval=10)
        sampler.start()
        cmd_train = [
            str(py_exe), "-B", str(trainer_entry),
            "--config-path", str(repo / "eduardo" / "configs"),
            "--config-name", "eduardo_base",
            *overrides,
        ]
        log_t = (rl_work / "trainer.log").open("ab")
        try:
            proc_t = subprocess.Popen(
                cmd_train,
                env=dict(env_base, **trainer_env),
                cwd=rl_work,
                stdin=subprocess.DEVNULL,
                stdout=log_t,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_t.close()

        try:
            rc, g1_res, g2_res = monitor_stage4_rl_process(
                proc_t, rl_work, stop_fn=lambda p: terminate_pg(p.pid), poll_s=20.0
            )
        finally:
            terminate_pg(proc_t.pid)

        if sampler is not None:
            sampler.stop()
            sampler = None
        terminate_procs(managed_procs)
        managed_procs.clear()

        # Collect all completed steps summary
        steps_dir = rl_work / "step-statistics"
        all_steps: list[dict[str, Any]] = []
        if steps_dir.is_dir():
            for sp in sorted(steps_dir.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0):
                if sp.stem.isdigit():
                    s_num = int(sp.stem)
                    row = json.loads(sp.read_text(encoding="utf-8"))
                    cd = compute_step_conv_diagnostics(conv_dir / f"step_{s_num:04d}.jsonl")
                    all_steps.append(_extract_step_metrics_brief(row, cd))

        tot_calls = sum(int(b["grader_llm_calls"]) + int(b["posttest_student_calls"]) for b in all_steps)
        tot_fails = sum(int(b["grader_tech_failed"]) + int(b["posttest_student_failed"]) for b in all_steps)

        summary: dict[str, Any] = {
            "stage": "stage4_rl30",
            "status": "STAGE4_RL_DONE" if rc == 0 else (f"STAGE4_GATE1_STOP" if rc == 4 else (f"STAGE4_GATE2_STOP" if rc == 5 else "STAGE4_RL_FAILED")),
            "rc": int(rc),
            "backup": backup_info,
            "step0_v2_blanked_ftf": step0_info,
            "clean_train_meta": clean_meta,
            "gate1_step5": g1_res,
            "gate2_step10": g2_res,
            "steps_completed": len(all_steps),
            "steps": all_steps,
            "calls": tot_calls,
            "failures": tot_fails,
            "fail_rate": (tot_fails / float(tot_calls)) if tot_calls > 0 else 0.0,
        }

        if rc in (4, 5):
            write_private_json(rl_work / "stage4_rl_summary.json", summary)
            print(f"stage4_rl_status: {summary['status']}", flush=True)
            print(f"stage4_rl_rc: {rc}", flush=True)
            print(f"stage4_rl_calls: {tot_calls}", flush=True)
            print(f"stage4_rl_failures: {tot_fails}", flush=True)
            return rc

        if rc != 0:
            write_private_json(rl_work / "stage4_rl_summary.json", summary)
            raise RuntimeError(f"Stage 4 RL trainer exited with non-zero rc={rc}")

        # 9. Export ONLY fixed final global_step_30 to HF bf16 under /data and clean /dev/shm RL ckpts
        final_ckpt = ckpt_dir / f"global_step_{int(args.total_steps)}"
        final_info = verify_model_extra_checkpoint(final_ckpt, world_size=4)
        export_dir = args.export_dir.resolve()
        if export_dir.exists():
            shutil.rmtree(export_dir)
        export_info = export_hf_step(py_exe, rl_work, final_ckpt, export_dir, env_base)
        manifest = write_export_sha256_manifest(export_dir, rl_work / "stage4_rl30_export_sha256.txt")
        shutil.rmtree(ckpt_dir, ignore_errors=True)

        summary["final_checkpoint"] = final_info
        summary["hf_export"] = export_info
        summary["export_sha256_file"] = manifest.get("manifest_path")
        summary["export_file_count"] = manifest.get("file_count")
        summary["shm_rl_ckpts_cleaned"] = True
        write_private_json(rl_work / "stage4_rl_summary.json", summary)

        print(f"stage4_rl_status: STAGE4_RL_DONE", flush=True)
        print(f"stage4_rl_rc: 0", flush=True)
        print(f"stage4_rl_steps_completed: {len(all_steps)}", flush=True)
        print(f"stage4_rl_calls: {tot_calls}", flush=True)
        print(f"stage4_rl_failures: {tot_fails}", flush=True)
        print(f"stage4_rl_export_dir: {export_dir}", flush=True)
        print(f"stage4_rl_export_files: {manifest.get('file_count')}", flush=True)
        return 0
    finally:
        shutil.rmtree(raytmp, ignore_errors=True)
        if sampler is not None:
            sampler.stop()
        terminate_procs(managed_procs)


if __name__ == "__main__":
    raise SystemExit(main())
