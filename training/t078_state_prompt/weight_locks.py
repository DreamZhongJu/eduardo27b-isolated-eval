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
from concurrent.futures import ThreadPoolExecutor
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


def verify_student_weight_lock(
    student_dir: Path,
    *,
    expected_hashes: Optional[Mapping[str, str]] = None,
    verify_shard_sizes: bool = True,
    verify_shard_sha256: bool = True,
) -> dict[str, Any]:
    """Verify Meta-Llama-3.1-8B-Instruct weights, tokenizer files, and ACTUAL shard content SHA-256 (bf16, unquantized).

    Computes exact SHA-256 of config, tokenizer_config, tokenizer.json, special_tokens_map, generation_config,
    model.safetensors.index.json (or single safetensors), AND every `.safetensors` weight shard (in parallel).
    `student_fingerprint_sha256` binds both metadata/tokenizer hashes AND every shard's actual content SHA-256
    (so flipping even 1 byte at equal file length changes both `shard_sha256` and `student_fingerprint_sha256`).
    """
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

    # Mandatory tokenizer files for same-source provenance (Joint Spec §同一把尺子 #2)
    meta_hashes: dict[str, str] = {"config.json": sha256_file(cfg_path)}
    for req_tok in ("tokenizer_config.json", "tokenizer.json"):
        tp = sdir / req_tok
        if not tp.is_file() or tp.stat().st_size == 0:
            raise FileNotFoundError(
                f"HARD STOP: Student tokenizer file missing/empty: {req_tok} under {realpath}"
            )
        meta_hashes[req_tok] = sha256_file(tp)
    for opt_meta in ("special_tokens_map.json", "generation_config.json"):
        op = sdir / opt_meta
        if op.is_file() and op.stat().st_size > 0:
            meta_hashes[opt_meta] = sha256_file(op)

    # Verify weight shard index and every safetensors shard
    idx_path = sdir / "model.safetensors.index.json"
    single_path = sdir / "model.safetensors"
    shard_names: list[str] = []
    if idx_path.is_file() and idx_path.stat().st_size > 0:
        meta_hashes["model.safetensors.index.json"] = sha256_file(idx_path)
        idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
        shard_names = sorted(set((idx_obj.get("weight_map") or {}).values()))
        if not shard_names:
            raise AssertionError(f"HARD STOP: Student index has empty weight_map under {realpath}")
    elif single_path.is_file() and single_path.stat().st_size > 0:
        shard_names = ["model.safetensors"]
    else:
        raise FileNotFoundError(
            f"HARD STOP: Student safetensors index/weights missing under {realpath}"
        )

    shard_bytes: dict[str, int] = {}
    shard_paths: list[Path] = []
    total_shard_bytes = 0
    for sname in shard_names:
        sp = sdir / sname
        if not sp.is_file() or sp.stat().st_size == 0:
            raise FileNotFoundError(f"HARD STOP: Student shard missing/empty: {sname} under {realpath}")
        sz = int(sp.stat().st_size)
        shard_bytes[sname] = sz
        total_shard_bytes += sz
        shard_paths.append(sp)

    shard_sha256: dict[str, str] = {}
    if verify_shard_sha256:
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(shard_paths)))) as pool:
            digests = list(pool.map(sha256_file, shard_paths))
        shard_sha256 = dict(zip(shard_names, digests))

    if expected_hashes:
        for k, exp_v in expected_hashes.items():
            got_v = meta_hashes.get(k) or shard_sha256.get(k)
            if got_v != str(exp_v).strip().lower():
                raise AssertionError(
                    f"HARD STOP: Student lock hash mismatch on {k}: got {got_v}, expected {exp_v}"
                )

    fp_payload = json.dumps(
        {
            "meta_hashes": meta_hashes,
            "shard_bytes": shard_bytes,
            "shard_sha256": shard_sha256,
            "total_shard_bytes": total_shard_bytes,
            "dtype": str(dtype).lower(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    student_fp = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()

    return {
        "model_key": "student_8b",
        "ok": True,
        "configured_path": str(sdir),
        "is_symlink": sdir.is_symlink(),
        "realpath": realpath,
        "dtype": str(dtype),
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "config_sha256": meta_hashes["config.json"],
        "meta_hashes": meta_hashes,
        "shard_count": len(shard_names),
        "shard_bytes": shard_bytes,
        "total_shard_bytes": total_shard_bytes,
        "shard_sha256": shard_sha256,
        "shard_sha256_verified": bool(verify_shard_sha256),
        "student_fingerprint_sha256": student_fp,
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
    require_verified_same_source: Optional[bool] = None,
    provenance_meta: Optional[Mapping[str, Any]] = None,
    student_lock: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Verify frozen Dev-100 pretest (278 keys = 178 selfbuilt + 100 author, k=16, 0 failures, SHA-256)
    and strictly audit same-source student shard-content & tokenizer provenance.

    - Detects and hard-stops on ANY conflict between sibling provenance files (never first-wins).
    - Requires actual shard-content SHA-256 + tokenizer hashes to declare `verified_exact_hash`.
    - When `require_verified_same_source` is True (default for Stage 1/2 when `stage0_collect_evidence=False`),
      hard-stops BEFORE server startup or `_run_live` if provenance is missing or incomplete.
    - Never back-fills historical provenance from current files and never auto-retests.
    """
    if require_verified_same_source is None:
        require_verified_same_source = not bool(stage0_collect_evidence)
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
        # Verify p_pre == n_correct / n_scored when both present
        if rec.get("p_pre") is not None and rec.get("n_correct") is not None and n_scored > 0:
            exp_p = float(rec["n_correct"]) / float(n_scored)
            if abs(float(rec["p_pre"]) - exp_p) > 1e-9:
                bad_records.append(f"{sid}::{vid}:p_pre_mismatch({rec['p_pre']}!={exp_p})")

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

    # Collect sibling provenance metadata across ALL candidate files and hard-stop on ANY conflict
    tracked_prov_keys: set[str] = set(EXPECTED_PRETEST_PROVENANCE.keys()) | {
        "student_config_sha256",
        "student_tokenizer_config_sha256",
        "student_tokenizer_json_sha256",
        "student_index_sha256",
        "student_shard_sha256",
        "student_fingerprint_sha256",
    }
    raw_occurrences: dict[str, list[tuple[str, Any]]] = {}
    meta_sources: list[str] = []
    for cand in (
        p.parent / "pretest_meta.json",
        p.parent / "pretest_summary.json",
        p.parent.parent / "stage1_summary.json",
        p.parent.parent / "weights_lock.json",
    ):
        if cand.is_file():
            try:
                obj = json.loads(cand.read_text(encoding="utf-8"))
            except Exception as exc:
                raise AssertionError(f"HARD STOP: Malformed sibling provenance JSON {cand}: {exc}") from exc
            if isinstance(obj, Mapping):
                meta_sources.append(str(cand))
                for k, v in obj.items():
                    if k in tracked_prov_keys and v is not None:
                        raw_occurrences.setdefault(k, []).append((str(cand), v))
    if provenance_meta is not None:
        meta_sources.append("explicit_provenance_meta")
        for k, v in provenance_meta.items():
            if k in tracked_prov_keys and v is not None:
                raw_occurrences.setdefault(k, []).append(("explicit_provenance_meta", v))

    def _norm_prov_val(val: Any) -> str:
        if isinstance(val, Mapping):
            return json.dumps(
                {str(kk): str(vv).strip().lower() for kk, vv in val.items()},
                sort_keys=True,
                separators=(",", ":"),
            )
        s = str(val).strip()
        return s.lower() if is_valid_sha256_hex(s) else s

    collected_meta: dict[str, Any] = {}
    conflicts: list[str] = []
    for k, occs in raw_occurrences.items():
        first_src, first_val = occs[0]
        first_norm = _norm_prov_val(first_val)
        for other_src, other_val in occs[1:]:
            if _norm_prov_val(other_val) != first_norm:
                conflicts.append(
                    f"{k}: {first_src}={first_val!r} vs {other_src}={other_val!r}"
                )
        collected_meta[k] = first_val

    if conflicts:
        raise AssertionError(
            f"HARD STOP: Conflicting sibling provenance metadata detected: {conflicts}"
        )

    verified_provenance: dict[str, Any] = {}
    unrecorded_provenance: list[str] = []
    for field, allowed in EXPECTED_PRETEST_PROVENANCE.items():
        if field in collected_meta and collected_meta[field] is not None:
            val = str(collected_meta[field]).strip()
            if val not in allowed:
                raise AssertionError(
                    f"HARD STOP: Frozen pretest provenance mismatch on {field}: got {val!r}, allowed={allowed}"
                )
            verified_provenance[field] = val
        else:
            unrecorded_provenance.append(field)

    # Cross-check student metadata, tokenizer, AND actual shard content hashes against live student_lock
    student_hash_checks: dict[str, str] = {}
    missing_student_proof: list[str] = []
    if student_lock is not None:
        if not bool(student_lock.get("shard_sha256_verified")) or not student_lock.get("shard_sha256"):
            raise AssertionError(
                "HARD STOP: `student_lock` must include actual per-shard content SHA-256 (`verify_shard_sha256=True`)."
            )
        s_meta = student_lock.get("meta_hashes") or {}
        scalar_pairs = (
            ("student_config_sha256", s_meta.get("config.json")),
            ("student_tokenizer_config_sha256", s_meta.get("tokenizer_config.json")),
            ("student_tokenizer_json_sha256", s_meta.get("tokenizer.json")),
            ("student_index_sha256", s_meta.get("model.safetensors.index.json")),
            ("student_fingerprint_sha256", student_lock.get("student_fingerprint_sha256")),
        )
        for p_key, live_sha in scalar_pairs:
            if p_key in collected_meta and collected_meta[p_key] is not None:
                if str(collected_meta[p_key]).strip().lower() != str(live_sha or "").strip().lower():
                    raise AssertionError(
                        f"HARD STOP: Frozen pretest {p_key}={collected_meta[p_key]} != live student {live_sha}"
                    )
                student_hash_checks[p_key] = "matched"
            else:
                student_hash_checks[p_key] = "unrecorded_in_pretest_artifact"
                missing_student_proof.append(p_key)

        # Actual per-shard content SHA-256 comparison
        live_shards = {
            str(k): str(v).strip().lower() for k, v in (student_lock.get("shard_sha256") or {}).items()
        }
        if "student_shard_sha256" in collected_meta and collected_meta["student_shard_sha256"] is not None:
            rec_shards_raw = collected_meta["student_shard_sha256"]
            if not isinstance(rec_shards_raw, Mapping):
                raise AssertionError(
                    "HARD STOP: Frozen pretest `student_shard_sha256` must be a mapping of shard->sha256."
                )
            rec_shards = {str(k): str(v).strip().lower() for k, v in rec_shards_raw.items()}
            if rec_shards != live_shards:
                raise AssertionError(
                    f"HARD STOP: Frozen pretest `student_shard_sha256` differs from live student shards."
                )
            student_hash_checks["student_shard_sha256"] = "matched"
        else:
            student_hash_checks["student_shard_sha256"] = "unrecorded_in_pretest_artifact"
            missing_student_proof.append("student_shard_sha256")
    else:
        missing_student_proof.append("live_student_lock_not_supplied")

    missing_items = list(dict.fromkeys([*unrecorded_provenance, *missing_student_proof]))
    s_meta_live = (student_lock.get("meta_hashes") or {}) if student_lock is not None else {}
    index_check_ok = (
        "model.safetensors.index.json" not in s_meta_live
        or student_hash_checks.get("student_index_sha256") == "matched"
    )
    exact_student_hash_proven = (
        len(unrecorded_provenance) == 0
        and student_lock is not None
        and student_hash_checks.get("student_config_sha256") == "matched"
        and student_hash_checks.get("student_tokenizer_config_sha256") == "matched"
        and student_hash_checks.get("student_tokenizer_json_sha256") == "matched"
        and index_check_ok
        and (
            student_hash_checks.get("student_shard_sha256") == "matched"
            or student_hash_checks.get("student_fingerprint_sha256") == "matched"
        )
    )
    same_source_status = (
        "verified_exact_hash" if exact_student_hash_proven else "unverified_missing_pretest_provenance"
    )

    if require_verified_same_source and not exact_student_hash_proven:
        raise AssertionError(
            "HARD STOP: Cannot reuse frozen Dev-100 pretest without verified same-source student shard-content "
            f"and tokenizer provenance (status={same_source_status}, missing_items={missing_items}). "
            "Do NOT back-fill historical provenance from current files and do NOT auto-retest."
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
        "provenance_audit": {
            "meta_sources": meta_sources,
            "verified_fields": verified_provenance,
            "unrecorded_in_pretest_artifact": unrecorded_provenance,
            "student_hash_checks": student_hash_checks,
            "missing_items": missing_items,
            "same_source_status": same_source_status,
        },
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

    student_lock = verify_student_weight_lock(Path(args.student_dir), verify_shard_sha256=True)
    receipt = {
        "task": "T-078",
        "storage": check_storage_floor(base),
        "dev100_manifests": verify_dev100_source_manifests(),
        "qwen36_27b": verify_qwen36_weight_lock(Path(args.qwen36_dir)),
        "qwen4_judge": verify_qwen4_weight_lock(qwen4_dir=Path(args.qwen4_dir)),
        "student_8b": student_lock,
        "frozen_pretest": verify_frozen_dev100_pretest(
            pretest_path,
            expected_sha256=args.expected_pretest_sha256,
            stage0_collect_evidence=bool(args.stage0_collect_evidence),
            require_verified_same_source=(not bool(args.stage0_collect_evidence)),
            student_lock=student_lock,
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
