"""T-085 Stage 0 Read-Only CPU Data & Config Audit (0 GPU, 0 model calls, 0 hashes, 0 /dev/shm writes).

Strictly read-only:
  - Never modifies any file or writes to /dev/shm or existing run directories.
  - Never computes md5/sha256 (12-26 No-Hash Rule); only checks file existence, byte sizes,
    counts, keys, and reads already-recorded checksums/configs.
  - Never prints problem text, reference answers, or dialogue content (aggregate counts & config ONLY).
  - Never touches test sets, train pool, Dev-500, t081_work, or T-074 processes/dirs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.metadata as md
import json
import math
from pathlib import Path
import shutil
from typing import Any, Mapping, Optional, Sequence

from training.t085_attribution.config import (
    DEFAULT_AUTHOR_LOOKUP_JSON,
    DEFAULT_DEV100_VAL_PARQUET,
    DEFAULT_PRETEST_CKPT,
    DEFAULT_T053_STAGE3_JSONL,
    DEFAULT_T070_ECHO_JSONL,
    DEFAULT_T070_STAGE1_DIR,
    EXPECTED_DIALOGUES_PER_ARM,
    EXPECTED_DIALOGUES_PER_PROBLEM,
    EXPECTED_POSTTEST_K,
    LOCKED_STUDENT_FINAL_MAX_TOKENS,
    LOCKED_STUDENT_FINAL_TEMP,
    PRO5000_BASE,
    RECORDED_QWEN4_SHARD_COUNT,
    RECORDED_QWEN4_TOTAL_SHARD_BYTES,
    RECORDED_STUDENT_8B_SHARD_COUNT,
    T085_PROTOCOL_CONFIG,
    T085_SOURCE_ARM_ID,
    assert_no_forbidden_t085_path,
    estimate_t085_stage1_hours,
    load_dev100_problems_no_hash,
    verify_weight_dir_no_hash,
)
from training.t085_attribution.posttest import (
    build_posttest_messages_B,
    build_posttest_messages_N,
    build_posttest_messages_T,
    count_visible_dialogue_tokens,
    verify_author_correctness_module,
    verify_posttest_messages_integrity,
)


def _read_json_safe(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _load_pretest_ckpt_stdlib(ckpt_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Exact stdlib equivalent of ``training.t049_test_sw.pretest.load_pretest_ckpt``."""
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return done
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            done[(str(rec["source_id"]), str(rec["variant_id"]))] = rec
    return done


def _audit_dev100_and_pretest(
    *,
    base_dir: Path,
    val_parquet: Path,
    pretest_path: Path,
    author_lookup_path: Path,
    synthetic_problems_json: Optional[Path] = None,
) -> dict[str, Any]:
    """Read-only check of Dev-100 problems (100), self-built (178), author (100), and pretest (278)."""
    issues: list[str] = []
    author_lookup_used = ""
    if synthetic_problems_json is not None and synthetic_problems_json.is_file():
        problems = json.loads(synthetic_problems_json.read_text(encoding="utf-8"))
        val_bytes = int(synthetic_problems_json.stat().st_size)
        author_lookup_count = sum(1 for p in problems if p.get("author_variant") is not None)
    else:
        if not val_parquet.is_file():
            return {"ok": False, "issues": [f"missing val_parquet: {val_parquet}"]}
        loaded = load_dev100_problems_no_hash(
            val_parquet=val_parquet,
            base_dir=base_dir,
            author_lookup_path=author_lookup_path,
            num_problems=100,
            seed=42,
        )
        problems = loaded["problems"]
        val_bytes = int(loaded["val_bytes"])
        author_lookup_count = int(loaded["author_lookup_count"])
        author_lookup_used = str(loaded["author_lookup_path"])

    source_ids = [str(p["source_id"]) for p in problems]
    n_probs = len(source_ids)
    n_sb = sum(len(p.get("selfbuilt_variants") or []) for p in problems)
    n_auth = sum(1 for p in problems if p.get("author_variant") is not None)
    n_total = n_sb + n_auth

    if not pretest_path.is_file():
        issues.append(f"missing pretest_ckpt: {pretest_path}")
        pretest_map: dict[tuple[str, str], dict[str, Any]] = {}
        pretest_bytes = 0
    else:
        pretest_bytes = int(pretest_path.stat().st_size)
        pretest_map = _load_pretest_ckpt_stdlib(pretest_path)

    matched_sb = 0
    matched_auth = 0
    n_scored_hist: Counter[int] = Counter()
    pretest_tech_failed = 0
    missing_pretest_items: list[str] = []

    for p in problems:
        sid = str(p["source_id"])
        for v in p.get("selfbuilt_variants") or []:
            vid = str(v["variant_id"])
            entry = pretest_map.get((sid, vid))
            if entry is not None:
                matched_sb += 1
                n_scored_hist[int(entry.get("n_scored", -1))] += 1
                if int(entry.get("n_scored", 0)) < EXPECTED_POSTTEST_K:
                    pretest_tech_failed += 1
            else:
                missing_pretest_items.append(f"sb:{sid}:{vid}")
        av = p.get("author_variant")
        if av is not None:
            entry = pretest_map.get((sid, "author_transfer"))
            if entry is not None:
                matched_auth += 1
                n_scored_hist[int(entry.get("n_scored", -1))] += 1
                if int(entry.get("n_scored", 0)) < EXPECTED_POSTTEST_K:
                    pretest_tech_failed += 1
            else:
                missing_pretest_items.append(f"author:{sid}")

    if missing_pretest_items:
        issues.append(f"missing_pretest_items={len(missing_pretest_items)}")
    if len(pretest_map) != n_total:
        issues.append(f"pretest_key_count={len(pretest_map)}!=expected_{n_total}")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "val_bytes": val_bytes,
        "pretest_bytes": pretest_bytes,
        "author_lookup_count": author_lookup_count,
        "author_lookup_path": author_lookup_used,
        "n_problems": n_probs,
        "n_selfbuilt_items": n_sb,
        "n_author_items": n_auth,
        "n_total_items": n_total,
        "pretest_keys": len(pretest_map),
        "matched_selfbuilt_pretest": matched_sb,
        "matched_author_pretest": matched_auth,
        "pretest_n_scored_hist": dict(sorted(n_scored_hist.items())),
        "pretest_under_k_items": pretest_tech_failed,
        "source_ids": source_ids,
    }


def _audit_arm_records(
    *,
    arm_label: str,
    records: Sequence[Mapping[str, Any]],
    expected_source_ids: Sequence[str],
    expected_dialogues: int,
    is_echo_nested: bool,
) -> dict[str, Any]:
    """Audit one arm's existing dialogue & N posttest records (counts & aggregates only)."""
    exp_sids = set(expected_source_ids)
    seen_keys: set[tuple[str, int]] = set()
    dup_count = 0
    unknown_sids: set[str] = set()
    by_prob_didx: dict[str, set[int]] = defaultdict(set)

    empty_messages = 0
    first_role_hist: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    n_missing_sb = 0
    n_missing_auth = 0
    n_invalid_sb = 0
    n_invalid_auth = 0
    n_tech_failed = 0
    sum_calls = 0
    sum_failures = 0
    has_per_variant_outcomes = 0
    sb_vals: list[float] = []
    auth_vals: list[float] = []
    t_tok_sum = 0
    s_tok_sum = 0
    t_turn_sum = 0
    s_turn_sum = 0
    history_think_hist: Counter[str] = Counter()
    record_keys_union: set[str] = set()
    pt_keys_union: set[str] = set()

    for rec in records:
        record_keys_union.update(str(k) for k in rec.keys())
        sid = str(rec.get("source_id") or "")
        didx = int(rec.get("dialogue_idx", -1))
        key = (sid, didx)
        if key in seen_keys:
            dup_count += 1
        else:
            seen_keys.add(key)
        if exp_sids and sid not in exp_sids:
            unknown_sids.add(sid)
        by_prob_didx[sid].add(didx)
        history_think_hist[str(rec.get("history_think", "<unset>"))] += 1

        msgs = rec.get("messages") or []
        if not msgs:
            empty_messages += 1
        else:
            first_non_sys = next(
                (str(m.get("role", "")) for m in msgs if str(m.get("role", "")) != "system"), "none"
            )
            first_role_hist[first_non_sys] += 1
            for m in msgs:
                role_counts[str(m.get("role", ""))] += 1
            ts = count_visible_dialogue_tokens(msgs)
            t_tok_sum += ts["teacher_visible_tokens"]
            s_tok_sum += ts["student_visible_tokens"]
            t_turn_sum += ts["teacher_turns"]
            s_turn_sum += ts["student_turns"]

        pt: Mapping[str, Any] = rec
        if is_echo_nested:
            pt = (rec.get("posttest_modes") or {}).get("standard") or {}
            pt_keys_union.update(str(k) for k in pt.keys())

        sb_v = pt.get("wnorm_g_over_w")
        auth_v = pt.get("author_transfer_g")
        if sb_v is None or not math.isfinite(float(sb_v)):
            n_missing_sb += 1
        else:
            sb_vals.append(float(sb_v))
        if auth_v is None or not math.isfinite(float(auth_v)):
            n_missing_auth += 1
        else:
            auth_vals.append(float(auth_v))
        if pt.get("wnorm_valid") is False:
            n_invalid_sb += 1
        if pt.get("author_transfer_valid") is False:
            n_invalid_auth += 1

        tfail = bool(rec.get("tech_failed", False) or pt.get("tech_failed", False))
        f_i = int(pt.get("failures", rec.get("failures", 0)) or 0)
        c_i = int(pt.get("calls", rec.get("calls", 0)) or 0)
        if f_i > 0:
            tfail = True
        if tfail:
            n_tech_failed += 1
        sum_calls += c_i
        sum_failures += f_i

        if any(
            k in pt
            for k in ("selfbuilt_variants_results", "variants", "per_variant_outcomes", "tier_gw_groups")
        ):
            has_per_variant_outcomes += 1

    n_probs_seen = len(by_prob_didx)
    probs_not_4 = sum(1 for s in by_prob_didx.values() if len(s) != EXPECTED_DIALOGUES_PER_PROBLEM)
    missing_probs = len(exp_sids - set(by_prob_didx.keys())) if exp_sids else 0

    issues: list[str] = []
    if len(records) != expected_dialogues:
        issues.append(f"count={len(records)}!=expected_{expected_dialogues}")
    if dup_count > 0:
        issues.append(f"duplicates={dup_count}")
    if unknown_sids:
        issues.append(f"unknown_source_ids={len(unknown_sids)}")
    if missing_probs > 0:
        issues.append(f"missing_problems={missing_probs}")
    if probs_not_4 > 0:
        issues.append(f"problems_without_{EXPECTED_DIALOGUES_PER_PROBLEM}_dialogues={probs_not_4}")
    if empty_messages > 0:
        issues.append(f"empty_messages={empty_messages}")
    if n_missing_sb > 0 or n_invalid_sb > 0:
        issues.append(f"sb_missing_or_invalid={n_missing_sb}/{n_invalid_sb}")
    if n_missing_auth > 0 or n_invalid_auth > 0:
        issues.append(f"auth_missing_or_invalid={n_missing_auth}/{n_invalid_auth}")
    if n_tech_failed > 0 or sum_failures > 0:
        issues.append(f"tech_failed_slots={n_tech_failed},failures={sum_failures}")

    n_rec = len(records)
    return {
        "arm": arm_label,
        "ok": len(issues) == 0,
        "issues": issues,
        "n_records": n_rec,
        "n_unique_keys": len(seen_keys),
        "duplicate_keys": dup_count,
        "n_problems": n_probs_seen,
        "missing_problems": missing_probs,
        "problems_not_4_dialogues": probs_not_4,
        "empty_messages": empty_messages,
        "first_non_system_role_hist": dict(first_role_hist),
        "message_role_counts": dict(role_counts),
        "history_think_hist": dict(history_think_hist),
        "n_missing_sb": n_missing_sb,
        "n_missing_auth": n_missing_auth,
        "n_invalid_sb": n_invalid_sb,
        "n_invalid_auth": n_invalid_auth,
        "tech_failed_slots": n_tech_failed,
        "recorded_calls_sum": sum_calls,
        "recorded_failures_sum": sum_failures,
        "has_per_variant_or_tier_field_count": has_per_variant_outcomes,
        "n_mean_selfbuilt_gw": round(sum(sb_vals) / len(sb_vals), 6) if sb_vals else None,
        "n_mean_author_g": round(sum(auth_vals) / len(auth_vals), 6) if auth_vals else None,
        "teacher_visible_words_mean_per_dialogue": round(t_tok_sum / n_rec, 2) if n_rec else 0.0,
        "student_visible_words_mean_per_dialogue": round(s_tok_sum / n_rec, 2) if n_rec else 0.0,
        "teacher_visible_words_per_turn": round(t_tok_sum / t_turn_sum, 2) if t_turn_sum else 0.0,
        "student_visible_words_per_turn": round(s_tok_sum / s_turn_sum, 2) if s_turn_sum else 0.0,
        "record_top_keys_sample": sorted(record_keys_union),
        "nested_standard_keys_sample": sorted(pt_keys_union),
    }


def _check_config_consistency(
    *,
    t053_stage3_dir: Path,
    t070_stage1_dir: Path,
) -> dict[str, Any]:
    """Compare N configs (T-053 stage3, T-070 stage1) vs T-085 new T/B posttest config."""
    from training.cs_bsp_t053.eval_dev100_27b import Fair27BArmSpec

    f_fields = Fair27BArmSpec.__dataclass_fields__
    mismatches: list[str] = []

    runtime_temp = LOCKED_STUDENT_FINAL_TEMP
    runtime_max_tok = LOCKED_STUDENT_FINAL_MAX_TOKENS
    try:
        from training.routeA_reward.stage2_dev_sim import (
            STUDENT_FINAL_MAX_TOKENS as _RT_MAX_TOK,
            STUDENT_FINAL_TEMP as _RT_TEMP,
        )
        runtime_temp = float(_RT_TEMP)
        runtime_max_tok = int(_RT_MAX_TOK)
        if runtime_temp != LOCKED_STUDENT_FINAL_TEMP:
            mismatches.append(f"stage2_dev_sim.STUDENT_FINAL_TEMP={runtime_temp}!={LOCKED_STUDENT_FINAL_TEMP}")
        if runtime_max_tok != LOCKED_STUDENT_FINAL_MAX_TOKENS:
            mismatches.append(
                f"stage2_dev_sim.STUDENT_FINAL_MAX_TOKENS={runtime_max_tok}!={LOCKED_STUDENT_FINAL_MAX_TOKENS}"
            )
    except Exception:
        pass

    t053_code_cfg = {
        "dtype": f_fields["dtype"].default,
        "omit_teacher_turns": f_fields["omit_teacher_turns"].default,
        "student_posttest_k": int(f_fields["student_posttest_k"].default),
        "student_posttest_chunk_n": int(f_fields["student_posttest_chunk_n"].default),
        "student_temperature": runtime_temp,
        "student_max_tokens": runtime_max_tok,
        "student_model": "Meta-Llama-3.1-8B-Instruct",
        "judge_model": "Qwen4-35B-A3B",
    }

    t070_manifest = _read_json_safe(t070_stage1_dir / "locked_manifest.json")
    t070_summary = _read_json_safe(t070_stage1_dir / "stage1_full_summary.json") or _read_json_safe(t070_stage1_dir / "stage1_summary.json")
    t053_summary = None
    if t053_stage3_dir.is_dir():
        for cand in sorted(t053_stage3_dir.glob("*summary*.json")):
            t053_summary = _read_json_safe(cand)
            if t053_summary:
                break

    if t053_code_cfg["dtype"] != T085_PROTOCOL_CONFIG["dtype"]:
        mismatches.append(f"t053_dtype={t053_code_cfg['dtype']}!={T085_PROTOCOL_CONFIG['dtype']}")
    if t053_code_cfg["omit_teacher_turns"] is not True:
        mismatches.append(f"t053_omit_teacher_turns={t053_code_cfg['omit_teacher_turns']}!=True")
    if t053_code_cfg["student_posttest_k"] != T085_PROTOCOL_CONFIG["student_posttest_k"]:
        mismatches.append(
            f"t053_k={t053_code_cfg['student_posttest_k']}!={T085_PROTOCOL_CONFIG['student_posttest_k']}"
        )
    if t053_code_cfg["student_posttest_chunk_n"] != T085_PROTOCOL_CONFIG["student_posttest_chunk_n"]:
        mismatches.append(
            f"t053_chunk_n={t053_code_cfg['student_posttest_chunk_n']}!={T085_PROTOCOL_CONFIG['student_posttest_chunk_n']}"
        )

    t070_recorded: dict[str, Any] = {}
    if t070_summary:
        t070_recorded["status"] = t070_summary.get("status")
        t070_recorded["calls"] = t070_summary.get("calls")
        t070_recorded["failures"] = t070_summary.get("failures")
        t070_recorded["locked_manifest_sha256"] = t070_summary.get("locked_manifest_sha256")
        t070_recorded["t053_stage3_parity_ok"] = t070_summary.get("t053_stage3_parity_ok")
    if t070_manifest:
        t070_recorded["manifest_protocol"] = (
            t070_manifest.get("protocol") or t070_manifest.get("locked_protocol")
        )

    return {
        "consistent": len(mismatches) == 0,
        "mismatches": mismatches,
        "t085_protocol": dict(T085_PROTOCOL_CONFIG),
        "t053_stage3_code_config": t053_code_cfg,
        "t053_summary_found": t053_summary is not None,
        "t070_stage1_recorded": t070_recorded,
    }


def _check_runtime_env_and_weights(
    *,
    base_dir: Path,
    check_weights: bool = True,
) -> dict[str, Any]:
    """Check packages, author correctness parity, weight existence/sizes (NO hash), and disk space."""
    pkgs: dict[str, str] = {}
    for p in ("math-verify", "latex2sympy2-extended", "vllm", "torch", "openai"):
        try:
            pkgs[p] = md.version(p)
        except Exception:
            pkgs[p] = "<not-installed>"

    pkg_issues: list[str] = []
    if pkgs.get("math-verify") not in ("0.8.0", "<not-installed>"):
        pkg_issues.append(f"math-verify={pkgs['math-verify']}!=0.8.0")
    if pkgs.get("latex2sympy2-extended") not in ("1.10.2", "<not-installed>"):
        pkg_issues.append(f"latex2sympy2-extended={pkgs['latex2sympy2-extended']}!=1.10.2")

    author_mod: dict[str, Any] = {"author_module_available": False}
    try:
        author_mod = verify_author_correctness_module()
    except Exception as exc:
        author_mod = {"author_module_available": False, "error": str(exc)}

    syn_dlg = [
        {"role": "system", "content": "SECRET_TEACHER_SYS_PROMPT_DO_NOT_LEAK"},
        {"role": "user", "content": "I tried x = 2."},
        {
            "role": "assistant",
            "content": "<think>private reasoning</think>Good start, check x+1.<end_of_conversation>",
        },
        {"role": "user", "content": "So x = 3, answer is \\boxed{3}."},
    ]
    n_msgs = build_posttest_messages_N(
        syn_dlg, "Transfer Q", original_problem="Orig Q", require_author_module=False
    )
    t_msgs = build_posttest_messages_T(syn_dlg, "Transfer Q", original_problem="Orig Q")
    b_msgs = build_posttest_messages_B(syn_dlg, "Transfer Q", original_problem="Orig Q")
    verify_posttest_messages_integrity(
        n_msgs, mode="N", original_problem="Orig Q", transfer_problem="Transfer Q", raw_dialogue_messages=syn_dlg
    )
    verify_posttest_messages_integrity(
        t_msgs, mode="T", original_problem="Orig Q", transfer_problem="Transfer Q", raw_dialogue_messages=syn_dlg
    )
    verify_posttest_messages_integrity(
        b_msgs, mode="B", original_problem="Orig Q", transfer_problem="Transfer Q", raw_dialogue_messages=syn_dlg
    )

    weights: dict[str, Any] = {}
    weight_issues: list[str] = []
    if check_weights:
        for label, rel, exp_shards, exp_bytes in (
            (
                "student_8b",
                base_dir / "weights" / "Meta-Llama-3.1-8B-Instruct",
                RECORDED_STUDENT_8B_SHARD_COUNT,
                None,
            ),
            (
                "qwen4_judge",
                base_dir / "weights" / "Qwen4-35B-A3B",
                RECORDED_QWEN4_SHARD_COUNT,
                RECORDED_QWEN4_TOTAL_SHARD_BYTES,
            ),
        ):
            try:
                weights[label] = verify_weight_dir_no_hash(
                    rel,
                    label=label,
                    expected_shard_count=exp_shards,
                    expected_total_shard_bytes=exp_bytes,
                )
            except Exception as exc:
                weights[label] = {"ok": False, "error": str(exc), "hash_computed": False}
                weight_issues.append(f"{label}: {exc}")

    disk: dict[str, Any] = {}
    for mount_label, mount_path in (("data", str(base_dir)), ("dev_shm", "/dev/shm")):
        try:
            du = shutil.disk_usage(mount_path)
            disk[mount_label] = {
                "total_gib": round(du.total / (1024 ** 3), 2),
                "used_gib": round(du.used / (1024 ** 3), 2),
                "free_gib": round(du.free / (1024 ** 3), 2),
            }
        except Exception:
            pass
    try:
        import subprocess
        q = subprocess.run(["quota", "-s"], capture_output=True, text=True, timeout=5)
        if q.returncode in (0, 1) and q.stdout.strip():
            disk["quota_s"] = [ln.strip() for ln in q.stdout.strip().splitlines()[:6]]
    except Exception:
        pass

    return {
        "packages": pkgs,
        "package_issues": pkg_issues,
        "author_correctness_module": author_mod,
        "synthetic_ntb_integrity_ok": True,
        "weights": weights,
        "weight_issues": weight_issues,
        "disk": disk,
        "hash_computed": False,
    }


def run_stage0_audit(
    *,
    base_dir: Path,
    t053_stage3_jsonl: Path,
    t070_stage1_dir: Path,
    t070_echo_jsonl: Path,
    pretest_path: Path,
    val_parquet: Path,
    author_lookup_path: Path,
    expected_dialogues_per_arm: int = EXPECTED_DIALOGUES_PER_ARM,
    check_weights: bool = True,
    synthetic_problems_json: Optional[Path] = None,
) -> dict[str, Any]:
    """Run complete read-only Stage 0 audit and return structured receipt dict."""
    for p in (
        base_dir,
        t053_stage3_jsonl,
        t070_stage1_dir,
        t070_echo_jsonl,
        pretest_path,
        val_parquet,
        author_lookup_path,
    ):
        assert_no_forbidden_t085_path(p)

    dev_audit = _audit_dev100_and_pretest(
        base_dir=base_dir,
        val_parquet=val_parquet,
        pretest_path=pretest_path,
        author_lookup_path=author_lookup_path,
        synthetic_problems_json=synthetic_problems_json,
    )
    source_ids = dev_audit.get("source_ids") or []

    t053_exists = t053_stage3_jsonl.is_file()
    t053_bytes = int(t053_stage3_jsonl.stat().st_size) if t053_exists else 0
    t053_total_lines = 0
    t053_arm_counts_all: Counter[str] = Counter()
    t053_by_arm: dict[str, list[dict[str, Any]]] = {"A7": [], "Eduardo": []}
    if t053_exists:
        with t053_stage3_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                t053_total_lines += 1
                rec = json.loads(raw)
                aid = str(rec.get("arm_id") or "")
                t053_arm_counts_all[aid] += 1
                if aid == T085_SOURCE_ARM_ID["A7"]:
                    t053_by_arm["A7"].append(rec)
                elif aid == T085_SOURCE_ARM_ID["Eduardo"]:
                    t053_by_arm["Eduardo"].append(rec)

    echo_exists = t070_echo_jsonl.is_file()
    echo_bytes = int(t070_echo_jsonl.stat().st_size) if echo_exists else 0
    echo_recs: list[dict[str, Any]] = []
    if echo_exists:
        with t070_echo_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                echo_recs.append(json.loads(raw))

    stage1_files = (
        sorted(p.name for p in t070_stage1_dir.iterdir())
        if t070_stage1_dir.is_dir()
        else []
    )
    stage1_transcript_files = (
        sorted(p.name for p in (t070_stage1_dir / "transcripts").iterdir())
        if (t070_stage1_dir / "transcripts").is_dir()
        else []
    )

    arm_audits = {
        "A7": _audit_arm_records(
            arm_label="A7",
            records=t053_by_arm["A7"],
            expected_source_ids=source_ids,
            expected_dialogues=expected_dialogues_per_arm,
            is_echo_nested=False,
        ),
        "Eduardo": _audit_arm_records(
            arm_label="Eduardo",
            records=t053_by_arm["Eduardo"],
            expected_source_ids=source_ids,
            expected_dialogues=expected_dialogues_per_arm,
            is_echo_nested=False,
        ),
        "Echo": _audit_arm_records(
            arm_label="Echo",
            records=echo_recs,
            expected_source_ids=source_ids,
            expected_dialogues=expected_dialogues_per_arm,
            is_echo_nested=True,
        ),
    }

    cfg_check = _check_config_consistency(
        t053_stage3_dir=t053_stage3_jsonl.parent.parent,
        t070_stage1_dir=t070_stage1_dir,
    )
    env_check = _check_runtime_env_and_weights(base_dir=base_dir, check_weights=check_weights)
    eta = estimate_t085_stage1_hours()

    all_issues: list[str] = []
    if not t053_exists:
        all_issues.append(f"missing_t053_jsonl:{t053_stage3_jsonl}")
    if not echo_exists:
        all_issues.append(f"missing_echo_jsonl:{t070_echo_jsonl}")
    if not dev_audit["ok"]:
        all_issues.extend(f"dev100:{x}" for x in dev_audit["issues"])
    for a in ("A7", "Eduardo", "Echo"):
        if not arm_audits[a]["ok"]:
            all_issues.extend(f"{a}:{x}" for x in arm_audits[a]["issues"])
    if not cfg_check["consistent"]:
        all_issues.extend(f"config:{x}" for x in cfg_check["mismatches"])
    all_issues.extend(f"pkg:{x}" for x in env_check["package_issues"])
    all_issues.extend(f"weight:{x}" for x in env_check["weight_issues"])

    dev_audit_clean = {k: v for k, v in dev_audit.items() if k != "source_ids"}

    return {
        "status": "T085_STAGE0_AUDIT_OK" if not all_issues else "T085_STAGE0_AUDIT_ISSUES",
        "audit_all_ok": len(all_issues) == 0,
        "issues": all_issues,
        "files": {
            "t053_stage3_jsonl": {
                "path": str(t053_stage3_jsonl),
                "exists": t053_exists,
                "bytes": t053_bytes,
                "total_lines": t053_total_lines,
                "arm_id_counts": dict(t053_arm_counts_all),
            },
            "t070_echo_jsonl": {
                "path": str(t070_echo_jsonl),
                "exists": echo_exists,
                "bytes": echo_bytes,
                "total_lines": len(echo_recs),
            },
            "t070_stage1_entries": stage1_files,
            "t070_stage1_transcript_files": stage1_transcript_files,
        },
        "dev100_and_pretest": dev_audit_clean,
        "arms": arm_audits,
        "config_consistency": cfg_check,
        "environment_and_weights": env_check,
        "stage1_eta_estimate": eta,
        "hash_computed": False,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-085 Stage 0 Read-Only CPU Data & Config Audit")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--t053-stage3-jsonl", default="")
    parser.add_argument("--t070-stage1-dir", default="")
    parser.add_argument("--t070-echo-jsonl", default="")
    parser.add_argument("--pretest-path", default="")
    parser.add_argument("--val-parquet", default="")
    parser.add_argument("--author-lookup-path", default="")
    parser.add_argument("--expected-dialogues-per-arm", type=int, default=EXPECTED_DIALOGUES_PER_ARM)
    parser.add_argument("--skip-weights", action="store_true")
    parser.add_argument("--synthetic-problems-json", default="")
    args = parser.parse_args(argv)

    base_p = Path(args.base)
    s1_dir = Path(args.t070_stage1_dir) if args.t070_stage1_dir else (base_p / "runs" / "t070_csbsp_supplement_v1" / "stage1" / "full")
    res = run_stage0_audit(
        base_dir=base_p,
        t053_stage3_jsonl=Path(args.t053_stage3_jsonl) if args.t053_stage3_jsonl else (base_p / "runs" / "t053_cs_bsp_27b_v1" / "stage3_eval" / "transcripts" / "dev100_27b_eval.jsonl"),
        t070_stage1_dir=s1_dir,
        t070_echo_jsonl=Path(args.t070_echo_jsonl) if args.t070_echo_jsonl else (s1_dir / "transcripts" / "ECHO.jsonl"),
        pretest_path=Path(args.pretest_path) if args.pretest_path else (base_p / "runs" / "t051_cs_bsp_dev100_v1" / "pretest" / "pretest_ckpt.jsonl"),
        val_parquet=Path(args.val_parquet) if args.val_parquet else (base_p / "data" / "routeA_t026" / "val.parquet"),
        author_lookup_path=Path(args.author_lookup_path) if args.author_lookup_path else (base_p / "runs" / "t051_cs_bsp_dev100_v1" / "author_transfer_lookup.json"),
        expected_dialogues_per_arm=int(args.expected_dialogues_per_arm),
        check_weights=not bool(args.skip_weights),
        synthetic_problems_json=Path(args.synthetic_problems_json) if args.synthetic_problems_json else None,
    )

    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("---")
    print(f"status: {res['status']}")
    print(f"rc: {0 if res['audit_all_ok'] else 2}")
    print("calls: 0")
    print(f"failures: {len(res['issues'])}")
    print(f"audit_all_ok: {res['audit_all_ok']}")
    print(f"hash_computed: {res['hash_computed']}")
    d = res["dev100_and_pretest"]
    print(
        f"dev100_items: problems={d.get('n_problems')} selfbuilt={d.get('n_selfbuilt_items')} "
        f"author={d.get('n_author_items')} total={d.get('n_total_items')} "
        f"pretest_keys={d.get('pretest_keys')} matched_sb={d.get('matched_selfbuilt_pretest')} "
        f"matched_auth={d.get('matched_author_pretest')}"
    )
    for arm in ("A7", "Eduardo", "Echo"):
        a = res["arms"][arm]
        print(
            f"arm_{arm}: ok={a['ok']} n={a['n_records']} unique={a['n_unique_keys']} "
            f"probs={a['n_problems']} tech_failed={a['tech_failed_slots']} "
            f"n_sb={a['n_mean_selfbuilt_gw']} n_auth={a['n_mean_author_g']} "
            f"t_words={a['teacher_visible_words_mean_per_dialogue']} "
            f"s_words={a['student_visible_words_mean_per_dialogue']}"
        )
    print(f"config_consistent: {res['config_consistency']['consistent']}")
    return 0 if res["audit_all_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
