"""J-002 v2 Step 4: gated LoRA SFT dataset builder, SHM-only storage guard,
T-053 LoRA command builder, and unpicked Dev-set evaluation with full expected-ID
reconciliation (items 18 & 19).
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from t093_error_explanation.constants import (
    BASELINE_ARM,
    MIN_EXPLANATION_TOKEN_CAP,
    STUDENT_MAX_TOKENS,
    T065_LORA_HYPERPARAMS,
    TEACHER_SLOTS_DEV,
)
from t093_error_explanation.isolation import (
    IsolationViolationError,
    assert_not_test_set_path,
    assert_student_isolation,
    build_student_homework_messages,
    explanation_token_cap,
    parse_teacher_two_part,
    validate_teacher_candidate,
)

SHM_ROOT_PREFIX = "/dev/shm/zhujie_a_group"
T053_WORK_ROOT = "/dev/shm/zhujie_a_group/t053_work"
MIN_LARGE_FILE_FREE_GIB = 15.0
EST_STEP4_SHM_PEAK_GIB = 65.0  # ~51 GiB merged 27B + fp32 LoRA/optimizer + temp buffer


def assert_step3_passed(
    summary: Mapping[str, Any],
    sft_rows: Sequence[Mapping[str, Any]],
    outcome_check: Optional[Mapping[str, Any]] = None,
) -> None:
    """Hard gate: forbid Step 4 LoRA unless same-run formal Step 3 passed ALL final checks."""
    st = str(summary.get("status") or "")
    mode = str(summary.get("mode") or "").strip().lower()
    if mode == "smoke" or st.upper().startswith("SMOKE"):
        raise RuntimeError(f"STEP4_BLOCKED: smoke run mode={mode!r} status={st!r} cannot enter Step 4 training")
    if summary.get("rc") is not None and summary.get("rc") != 0:
        raise RuntimeError(f"STEP4_BLOCKED: step3 rc={summary.get('rc')!r} != 0")
    if int(summary.get("problems_ref_failed_4x", 0) or 0) > 0:
        raise RuntimeError(f"STEP4_BLOCKED: problems_ref_failed_4x={summary.get('problems_ref_failed_4x')} > 0")
    if summary.get("comparison_complete") is not True:
        raise RuntimeError("STEP4_BLOCKED: step3 comparison_complete is not True")
    if summary.get("proceed_to_step4") is not True:
        raise RuntimeError("STEP4_BLOCKED: step3 proceed_to_step4 is not True")
    delta = summary.get("cross_delta_pp")
    if delta is None or float(delta) <= 0.0:
        raise RuntimeError(f"STEP4_BLOCKED: step3 cross_delta_pp={delta!r} <= 0")
    if summary.get("stop_reason") is not None:
        raise RuntimeError(f"STEP4_BLOCKED: step3 stop_reason={summary.get('stop_reason')!r}")
    if outcome_check is not None:
        if outcome_check.get("rc") != 0:
            raise RuntimeError(f"STEP4_BLOCKED: outcome_check rc={outcome_check.get('rc')!r} != 0")
        if int(outcome_check.get("problems_ref_failed_4x", 0) or 0) > 0:
            raise RuntimeError("STEP4_BLOCKED: outcome_check reports problems_ref_failed_4x > 0")
        if outcome_check.get("effect_valid") is not True or outcome_check.get("formal_admission_ok") is not True:
            raise RuntimeError("STEP4_BLOCKED: outcome_check did not confirm formal admission")
    if not sft_rows:
        raise RuntimeError("STEP4_BLOCKED: sft_selected.jsonl is empty")
    expected_cnt = summary.get("sft_selected_count")
    if not isinstance(expected_cnt, int) or isinstance(expected_cnt, bool):
        raise RuntimeError(f"STEP4_BLOCKED: missing explicit integer sft_selected_count in summary (got {expected_cnt!r})")
    if expected_cnt != len(sft_rows):
        raise RuntimeError(
            f"STEP4_BLOCKED: same-run mismatch summary.sft_selected_count={expected_cnt} != len(sft_selected)={len(sft_rows)}"
        )


def check_step4_storage_guard(
    *,
    shm_work_dir: Path,
    quota_summary_dir: Path,
    shm_free_gib: float,
    quota_free_gib: float,
    required_shm_gib: float = EST_STEP4_SHM_PEAK_GIB,
    min_free_gib: float = MIN_LARGE_FILE_FREE_GIB,
) -> dict[str, Any]:
    """Enforce large files ONLY in /dev/shm/zhujie_a_group; never fall back to /data."""
    shm_str = str(shm_work_dir)
    q_str = str(quota_summary_dir)
    assert_not_test_set_path(shm_str)
    assert_not_test_set_path(q_str)
    if not shm_str.startswith(SHM_ROOT_PREFIX + "/"):
        raise IsolationViolationError(f"STEP4_STORAGE_DENIED: shm_work_dir must be a fresh subdir under {SHM_ROOT_PREFIX}/")
    if shm_work_dir.exists() and any(shm_work_dir.iterdir()):
        raise FileExistsError(f"STEP4_STORAGE_DENIED: shm_work_dir must be empty/fresh: {shm_work_dir}")
    if quota_summary_dir.exists() and any(quota_summary_dir.iterdir()):
        raise FileExistsError(f"STEP4_STORAGE_DENIED: quota_summary_dir must be empty/fresh: {quota_summary_dir}")
    if float(shm_free_gib) < max(float(min_free_gib), float(required_shm_gib)):
        return {
            "ok": False,
            "reason": "INSUFFICIENT_SHM_NO_FALLBACK_TO_DATA",
            "shm_free_gib": float(shm_free_gib),
            "quota_free_gib": float(quota_free_gib),
            "required_shm_gib": float(required_shm_gib),
        }
    return {
        "ok": True,
        "reason": "OK",
        "shm_free_gib": float(shm_free_gib),
        "quota_free_gib": float(quota_free_gib),
        "required_shm_gib": float(required_shm_gib),
    }


def build_step4_sft_datasets(
    *,
    sft_selected_rows: Sequence[Mapping[str, Any]],
    step3_summary: Mapping[str, Any],
    outcome_check: Optional[Mapping[str, Any]] = None,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Convert Step 3 selected winners (max 2/problem) into thinking-off LoRA SFT records."""
    assert_step3_passed(step3_summary, sft_selected_rows, outcome_check=outcome_check)
    per_prob_cnt: dict[str, int] = {}
    clean: list[dict[str, Any]] = []
    for row in sft_selected_rows:
        sid = str(row["source_id"])
        assert_not_test_set_path(sid)
        per_prob_cnt[sid] = per_prob_cnt.get(sid, 0) + 1
        if per_prob_cnt[sid] > 2:
            raise ValueError(f"{sid}: exceeds max 2 SFT examples per problem")
        target = str(row.get("sft_target") or "").strip()
        if "<think>" in target.lower() or "</think>" in target.lower():
            raise IsolationViolationError(f"{sid}: thinking tag leaked into SFT target")
        parsed = parse_teacher_two_part(target)
        if not parsed["ok"]:
            raise ValueError(f"{sid}: invalid SFT target tags {parsed['reasons']}")
        msgs = row.get("teacher_messages") or []
        if not msgs or len(msgs) != 1 or msgs[0].get("role") != "user":
            raise ValueError(f"{sid}: expected single user teacher message")
        clean.append(
            {
                "source_id": sid,
                "slot_idx": int(row["slot_idx"]),
                "messages": [dict(msgs[0])],
                "target": parsed["sft_target"],
                "enable_thinking": False,
                "loss_on": "target_only",
            }
        )

    sids = sorted({r["source_id"] for r in clean})
    rng = random.Random(int(seed))
    rng.shuffle(sids)
    n_val = max(1, int(round(len(sids) * float(val_ratio)))) if len(sids) >= 2 else 0
    val_sids = set(sids[:n_val])
    train_rows = [r for r in clean if r["source_id"] not in val_sids]
    val_rows = [r for r in clean if r["source_id"] in val_sids]
    if not train_rows:
        train_rows, val_rows = clean, []
    return train_rows, val_rows, {
        "total_examples": len(clean),
        "unique_problems": len(sids),
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "val_source_ids_count": len({r["source_id"] for r in val_rows}),
        "hyperparams": dict(T065_LORA_HYPERPARAMS),
    }


def build_t053_lora_cmd(
    *,
    python_exe: str,
    sft_train_script: str,
    base_model: str,
    train_jsonl: str,
    val_jsonl: str,
    shm_best_adapter_dir: str,
    history_json: str,
    nproc_per_node: int = 8,
) -> list[str]:
    """Build exact T-053 sft_train_27b.py command with locked T-065 hyperparams."""
    if not shm_best_adapter_dir.startswith(T053_WORK_ROOT + "/"):
        raise IsolationViolationError(
            f"shm_best_adapter_dir must reside in a fresh subdir under {T053_WORK_ROOT}/"
        )
    hp = T065_LORA_HYPERPARAMS
    return [
        str(python_exe), "-m", "torch.distributed.run",
        f"--nproc_per_node={int(nproc_per_node)}",
        str(sft_train_script),
        "--base-model", str(base_model),
        "--train-jsonl", str(train_jsonl),
        "--val-jsonl", str(val_jsonl),
        "--best-adapter-dir", str(shm_best_adapter_dir),
        "--history-json", str(history_json),
        "--epochs", str(hp["epochs"]),
        "--lr", str(hp["lr"]),
        "--warmup-ratio", str(hp["warmup_ratio"]),
        "--global-batch-size", str(hp["global_batch_size"]),
        "--max-tokens-per-micro", str(hp["max_tokens_per_micro"]),
        "--max-micro-bs", str(hp["max_micro_bs"]),
        "--max-seq-len", str(hp["max_seq_len"]),
        "--lora-r", str(hp["lora_r"]),
        "--lora-alpha", str(hp["lora_alpha"]),
        "--seed", str(hp["seed"]),
    ]


def verify_target_only_loss_mask(prompt_ids: Sequence[int], full_ids: Sequence[int], labels: Sequence[int]) -> None:
    """Assert prompt positions are masked to -100 and target has >= 1 active token."""
    if len(full_ids) != len(labels):
        raise AssertionError("labels length mismatch")
    plen = len(prompt_ids)
    if list(full_ids[:plen]) != list(prompt_ids):
        raise AssertionError("prompt prefix changed after appending completion")
    if any(int(x) != -100 for x in labels[:plen]):
        raise AssertionError("prompt token was NOT masked to -100")
    if not any(int(x) != -100 for x in labels[plen:]):
        raise AssertionError("target produced zero supervised tokens")


def assert_student_frozen_contract(trainable_model_name: str, student_model_name: str, trainable_param_names: Sequence[str]) -> None:
    """Ensure LoRA only updates teacher projections and student is never trainable."""
    if trainable_model_name == student_model_name:
        raise IsolationViolationError("student model must never be trainable")
    if not trainable_param_names:
        raise ValueError("no trainable LoRA parameters")
    for nm in trainable_param_names:
        low = nm.lower()
        if "student" in low or "llama" in low:
            raise IsolationViolationError(f"forbidden student parameter in trainable set: {nm}")
        if "lora_" not in low:
            raise IsolationViolationError(f"non-LoRA parameter in trainable set: {nm}")


def evaluate_dev_unpicked(
    *,
    dev_records: Sequence[Mapping[str, Any]],
    expected_dev_ids: Sequence[str],
    train_source_ids: Sequence[str],
    count_tokens_fn: Callable[[str], int],
    expected_slots: int = TEACHER_SLOTS_DEV,
    expected_attempts: int = 8,
) -> dict[str, Any]:
    """Evaluate trained teacher on Dev (4 unpicked explanations/problem) against an
    EXPLICIT expected dev ID list (item 18):
      - Flags missing problems, duplicate problems, extra problems, and missing slots.
      - Even when a problem has fewer than expected_slots (e.g., 3 slots present with
        1 invalid), STILL counts known invalid fallbacks (1/4) AND records missing=1.
      - NEVER emits overall dev_mean_acc / std_mean_acc / delta_vs_standard_pp unless
        comparison_complete is strictly True.
    """
    train_set = frozenset(str(x) for x in train_source_ids)
    exp_list = [str(x).strip() for x in expected_dev_ids]
    if not exp_list or any(not x for x in exp_list):
        raise ValueError("expected_dev_ids must be a non-empty list of valid source_ids")
    if len(set(exp_list)) != len(exp_list):
        raise ValueError("expected_dev_ids contains duplicates")
    for eid in exp_list:
        assert_not_test_set_path(eid)
        if eid in train_set:
            raise IsolationViolationError(f"DEV_LEAK: expected dev source_id {eid!r} appeared in training")
    exp_set = set(exp_list)

    by_sid: dict[str, list[Mapping[str, Any]]] = {}
    for rec in dev_records:
        sid = str(rec.get("source_id") or "").strip()
        if not sid:
            raise ValueError("dev record missing source_id")
        assert_not_test_set_path(sid)
        if sid in train_set:
            raise IsolationViolationError(f"DEV_LEAK: dev source_id {sid!r} appeared in training")
        by_sid.setdefault(sid, []).append(rec)

    missing_problem_ids = sorted(sid for sid in exp_list if sid not in by_sid)
    duplicate_problem_ids = sorted(sid for sid in exp_list if len(by_sid.get(sid, ())) > 1)
    extra_problem_ids = sorted(sid for sid in by_sid if sid not in exp_set)

    expected_probs = len(exp_list)
    expected_total_slots = expected_probs * int(expected_slots)
    complete_probs = 0
    incomplete_probs = 0
    fallback_all_correct_probs = 0
    fallback_invalid_slots = 0
    missing_slots_total = 0
    extra_slots_total = 0
    incomplete_slots = 0
    accounted_slots = 0
    model_deltas_pp: list[float] = []
    model_accs: list[float] = []
    std_accs: list[float] = []
    valid_expl_tokens: list[int] = []
    per_problem: list[dict[str, Any]] = []

    for sid in exp_list:
        recs = by_sid.get(sid)
        if not recs:
            incomplete_probs += 1
            missing_slots_total += int(expected_slots)
            incomplete_slots += int(expected_slots)
            per_problem.append({
                "source_id": sid, "status": "missing_problem",
                "all_correct_fallback": False,
                "invalid_slot_fallbacks": 0,
                "missing_slots": int(expected_slots),
                "incomplete_slots": int(expected_slots),
            })
            continue
        if len(recs) > 1:
            incomplete_probs += 1
            incomplete_slots += int(expected_slots)
            per_problem.append({
                "source_id": sid, "status": "duplicate_problem",
                "occurrences": len(recs),
                "all_correct_fallback": False,
                "invalid_slot_fallbacks": 0,
                "missing_slots": 0,
                "incomplete_slots": int(expected_slots),
            })
            continue

        rec = recs[0]
        std_ok = int(rec["baseline_graded_ok"])
        std_corr = int(rec["baseline_correct"])
        std_inc = int(rec["baseline_incomplete"])
        baseline_complete = (std_inc == 0 and std_ok == int(expected_attempts))
        std_acc = (std_corr / int(expected_attempts)) if baseline_complete else None

        raw_ac = rec.get("example_all_correct")
        if not isinstance(raw_ac, bool):
            raise ValueError(f"{sid}: example_all_correct must be a strict JSON boolean, got {raw_ac!r}")
        if raw_ac:
            fallback_all_correct_probs += 1
            accounted_slots += int(expected_slots)
            if not baseline_complete:
                incomplete_probs += 1
                incomplete_slots += int(expected_slots)
                per_problem.append({
                    "source_id": sid, "status": "incomplete_eval",
                    "reason": "baseline_incomplete", "all_correct_fallback": True,
                    "invalid_slot_fallbacks": 0, "missing_slots": 0, "incomplete_slots": int(expected_slots),
                })
                continue
            complete_probs += 1
            model_accs.append(float(std_acc))
            std_accs.append(float(std_acc))
            model_deltas_pp.append(0.0)
            per_problem.append({
                "source_id": sid, "status": "ok", "all_correct_fallback": True,
                "invalid_slot_fallbacks": 0, "missing_slots": 0, "incomplete_slots": 0,
                "dev_acc": std_acc, "std_acc": std_acc, "delta_pp": 0.0,
            })
            continue

        slots = list(rec.get("slots") or ())
        # Item 22: verify unique slot_idx in 0..expected_slots-1 when slot_idx is provided
        seen_slot_idxs: set[int] = set()
        dup_slot_cnt = 0
        out_of_range_slot_cnt = 0
        for s_pos, sl in enumerate(slots):
            if "slot_idx" in sl and sl["slot_idx"] is not None:
                sidx = sl["slot_idx"]
                if not isinstance(sidx, int) or isinstance(sidx, bool) or sidx < 0 or sidx >= int(expected_slots):
                    out_of_range_slot_cnt += 1
                elif sidx in seen_slot_idxs:
                    dup_slot_cnt += 1
                else:
                    seen_slot_idxs.add(sidx)
            else:
                # Item 30: NEVER invent positional slot_idx when missing!
                out_of_range_slot_cnt += 1
        valid_unique_cnt = len(seen_slot_idxs) if (len(seen_slot_idxs) <= int(expected_slots)) else int(expected_slots)
        prob_missing = max(0, int(expected_slots) - valid_unique_cnt)
        prob_extra = max(0, len(slots) - int(expected_slots)) + out_of_range_slot_cnt
        missing_slots_total += prob_missing
        extra_slots_total += prob_extra

        # Traverse EVERY present slot even when incomplete so known invalid fallbacks are recorded!
        slot_accs: list[float] = []
        prob_inv = 0
        prob_inc_slots = prob_missing + prob_extra + dup_slot_cnt
        incomplete_slots += prob_missing + prob_extra + dup_slot_cnt
        for sl in slots:
            accounted_slots += 1
            raw_tf = sl.get("technical_failure", False)
            if not isinstance(raw_tf, bool):
                raise ValueError(f"{sid}: slot technical_failure must be a strict JSON boolean, got {raw_tf!r}")
            if raw_tf:
                # Item 26: request failure / missing return MUST count as incomplete, NEVER as invalid explanation fallback!
                prob_inc_slots += 1
                incomplete_slots += 1
                continue
            v = validate_teacher_candidate(
                raw_content=sl.get("raw_content"),
                reasoning_content=sl.get("reasoning_content"),
                ref_visible_tokens=int(rec["ref_visible_tokens"]),
                count_tokens_fn=count_tokens_fn,
                technical_failure=False,
            )
            if not v["valid"]:
                prob_inv += 1
                fallback_invalid_slots += 1
                if baseline_complete:
                    slot_accs.append(float(std_acc))
                continue
            valid_expl_tokens.append(int(v.get("explanation_tokens") or 0))
            s_msgs = build_student_homework_messages(
                example_problem=str(rec["source_problem"]),
                ref_solution_visible=str(rec["ref_solution_visible"]),
                homework_problem=str(rec["homework_problem"]),
                explanation=v["explanation"],
            )
            assert_student_isolation(
                s_msgs,
                arm="dev",
                example_problem=str(rec["source_problem"]),
                ref_solution_visible=str(rec["ref_solution_visible"]),
                homework_problem=str(rec["homework_problem"]),
                explanation=v["explanation"],
                forbidden_diagnosis=v["diagnosis"],
                forbidden_thinking=str(sl.get("reasoning_content") or ""),
            )
            if int(sl.get("incomplete", 0)) != 0 or int(sl.get("graded_ok", 0)) != int(expected_attempts):
                prob_inc_slots += 1
                incomplete_slots += 1
                continue
            slot_accs.append(int(sl["correct"]) / int(expected_attempts))

        if (not baseline_complete) or prob_missing > 0 or prob_extra > 0 or dup_slot_cnt > 0 or prob_inc_slots > 0:
            incomplete_probs += 1
            reason = (
                "duplicate_or_oob_slot" if (dup_slot_cnt > 0 or out_of_range_slot_cnt > 0)
                else ("slot_count_mismatch" if (prob_missing > 0 or prob_extra > 0)
                      else ("baseline_incomplete" if not baseline_complete else "slot_incomplete"))
            )
            per_problem.append({
                "source_id": sid, "status": "incomplete_eval",
                "reason": reason,
                "all_correct_fallback": False,
                "present_slots": len(slots),
                "missing_slots": prob_missing,
                "extra_slots": prob_extra,
                "duplicate_slots": dup_slot_cnt,
                "invalid_slot_fallbacks": prob_inv,
                "invalid_slot_rate_over_expected": prob_inv / int(expected_slots),
                "incomplete_slots": prob_inc_slots,
            })
            continue

        mean_acc = sum(slot_accs) / int(expected_slots)
        d_pp = (mean_acc - float(std_acc)) * 100.0
        complete_probs += 1
        model_accs.append(mean_acc)
        std_accs.append(float(std_acc))
        model_deltas_pp.append(d_pp)
        per_problem.append({
            "source_id": sid, "status": "ok", "all_correct_fallback": False,
            "invalid_slot_fallbacks": prob_inv, "missing_slots": 0, "extra_slots": 0, "incomplete_slots": 0,
            "dev_acc": mean_acc, "std_acc": std_acc, "delta_pp": d_pp,
        })

    comparison_complete = (
        len(missing_problem_ids) == 0
        and len(duplicate_problem_ids) == 0
        and len(extra_problem_ids) == 0
        and incomplete_probs == 0
        and incomplete_slots == 0
        and missing_slots_total == 0
        and extra_slots_total == 0
        and accounted_slots == expected_total_slots
        and complete_probs == expected_probs
    )
    sub_dev = (sum(model_accs) / complete_probs) if complete_probs > 0 else None
    sub_std = (sum(std_accs) / complete_probs) if complete_probs > 0 else None
    sub_delta = (sum(model_deltas_pp) / complete_probs) if complete_probs > 0 else None

    # Record actual calls/failures strictly when EVERY record supplies real integer counts.
    all_have_calls = len(dev_records) > 0 and all(
        isinstance(r.get("actual_calls"), int) and not isinstance(r.get("actual_calls"), bool) for r in dev_records
    )
    all_have_fails = len(dev_records) > 0 and all(
        isinstance(r.get("actual_failures"), int) and not isinstance(r.get("actual_failures"), bool) for r in dev_records
    )
    actual_calls: Optional[int] = sum(int(r["actual_calls"]) for r in dev_records) if all_have_calls else None
    actual_failures: Optional[int] = sum(int(r["actual_failures"]) for r in dev_records) if all_have_fails else None

    return {
        "expected_problems": expected_probs,
        "observed_rows": len(dev_records),
        "total_problems": expected_probs,
        "evaluated_problems": complete_probs,
        "incomplete_problems": incomplete_probs,
        "missing_problems": len(missing_problem_ids),
        "duplicate_problems": len(duplicate_problem_ids),
        "extra_problems": len(extra_problem_ids),
        "missing_problem_ids": missing_problem_ids,
        "duplicate_problem_ids": duplicate_problem_ids,
        "extra_problem_ids": extra_problem_ids,
        "comparison_complete": comparison_complete,
        "fallback_all_correct_problems": fallback_all_correct_probs,
        "fallback_all_correct_rate": (fallback_all_correct_probs / expected_probs) if expected_probs > 0 else 0.0,
        "expected_total_slots": expected_total_slots,
        "accounted_slots": accounted_slots,
        "missing_slots": missing_slots_total,
        "extra_slots": extra_slots_total,
        "incomplete_slots": incomplete_slots,
        "fallback_invalid_slots": fallback_invalid_slots,
        "fallback_invalid_slot_rate": (fallback_invalid_slots / expected_total_slots) if expected_total_slots > 0 else 0.0,
        "actual_calls": actual_calls,
        "actual_failures": actual_failures,
        "dev_mean_acc": sub_dev if comparison_complete else None,
        "std_mean_acc": sub_std if comparison_complete else None,
        "delta_vs_standard_pp": sub_delta if comparison_complete else None,
        "w_t_l": [
            sum(1 for d in model_deltas_pp if d > 1e-12),
            sum(1 for d in model_deltas_pp if abs(d) <= 1e-12),
            sum(1 for d in model_deltas_pp if d < -1e-12),
        ] if comparison_complete else None,
        "mean_explanation_tokens": (sum(valid_expl_tokens) / len(valid_expl_tokens)) if valid_expl_tokens else None,
        "diagnostic_complete_subset_delta_pp": sub_delta,
        "per_problem": per_problem,
    }


def render_t053_sft_record(
    tokenizer: Any,
    row: Mapping[str, Any],
) -> dict[str, Any]:
    """Render exact ``prompt_text`` / ``completion_text`` matching T-053 ``sft_smoke_27b.build_input_and_labels``.

    Strictly uses ``enable_thinking=False`` so LoRA trains ONLY ``<diagnosis>+<explanation>``.
    """
    target = str(row.get("target") or row.get("sft_target") or "").strip()
    if "<think>" in target.lower() or "</think>" in target.lower():
        raise IsolationViolationError("render_t053_sft_record: target contains thinking tag")
    parsed = parse_teacher_two_part(target)
    if not parsed["ok"]:
        raise ValueError(f"invalid two-part target: {parsed['reasons']}")
    prompt_text = tokenizer.apply_chat_template(
        list(row["messages"]),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    completion_text = parsed["sft_target"]
    return {
        "source_id": str(row["source_id"]),
        "slot_idx": int(row["slot_idx"]),
        "prompt_text": prompt_text,
        "completion_text": completion_text,
        "enable_thinking": False,
        "loss_on": "target_only",
    }
