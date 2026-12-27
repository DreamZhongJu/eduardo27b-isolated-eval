"""Resource upper bounds, actual billing formulas, independent pilot plan, replay gaps, and stage receipts.

Strictly separates:
  - Theoretical upper bounds (NOT resource requests).
  - Exact actual billing formulas computed from the Stage 1 locked manifest.
  - Known T-078 replay gaps (because T-078 v6 capture_prompt_trace defaults to False).
  - Required machine-written receipts for Stages 0, 1, 2, 3, and 4.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from .config import (
    T083_BASELINE_T078_COMMIT,
    T083_BASELINE_T078_KIT,
    T083_RUN_ROOT,
    T083_RUN_VERSION,
)

# Frozen Dev-100 homework counts (matching T-053 / T-070 / T-078)
DEV100_PROBLEMS_MAX = 100
DEV100_TIERED_HW_ITEMS = 178
DEV100_EDUARDO_HW_ITEMS = 100
DEV100_TOTAL_HW_ITEMS = DEV100_TIERED_HW_ITEMS + DEV100_EDUARDO_HW_ITEMS  # 278
POSTTEST_SAMPLES_PER_ITEM = 16
LOGICAL_BRANCHES_PER_PREFIX = 5  # O, M, S, C, G


def compute_actual_cost_from_manifest(
    *,
    locked_prefixes: Sequence[Mapping[str, Any]],
    hw_item_count_by_problem: Mapping[str, int],
    avg_remaining_teacher_turns_est: float = 3.0,
    judge_fallback_rate_est: float = 0.05,
    retry_overhead_ratio: float = 0.01,
) -> dict[str, Any]:
    """Compute exact actual call budgets from a Stage 1 locked manifest (Spec Section 5).

    Formulas:
      - Stage 2 distinct next-turn tutor calls = sum_{p in L} d_p
        (where d_p <= 5 is the count of applicable non-alias branches on prefix p).
      - Stage 3 homework student attempts = sum_{p in L} H_p * 16 * d_p
        (where H_p = Tiered-HW items + Eduardo-HW items for problem p).
      - Stage 3 continuation tutor calls (upper bound) = sum_{p in L} (rem_turns_p - 1) * d_p.
      - Stage 3 continuation student calls (upper bound) = sum_{p in L} rem_turns_p * d_p.
      - Grader (Qwen4) fallback calls = ceil(homework_attempts * judge_fallback_rate_est)
        + dialogue student-turn checks.
    """
    n_locked = len(locked_prefixes)
    logical_next_turn_slots = n_locked * LOGICAL_BRANCHES_PER_PREFIX
    distinct_next_turn_calls = 0
    total_hw_attempts_actual = 0
    total_cont_tutor_upper = 0
    total_cont_tutor_est = 0.0
    total_cont_student_upper = 0

    for entry in locked_prefixes:
        pid = str(entry["problem_id"])
        d_p = int(entry["distinct_inference_count"])
        h_p = int(hw_item_count_by_problem.get(pid, 0))
        rem_t = int(entry["remaining_teacher_turns"])

        distinct_next_turn_calls += d_p
        total_hw_attempts_actual += h_p * POSTTEST_SAMPLES_PER_ITEM * d_p
        # After fork_turn (already generated in Stage 2), at most (rem_t - 1) more teacher turns
        total_cont_tutor_upper += max(0, rem_t - 1) * d_p
        total_cont_student_upper += max(0, rem_t) * d_p
        total_cont_tutor_est += min(max(0, rem_t - 1), avg_remaining_teacher_turns_est) * d_p

    est_qwen4_fallback_calls = int(round(total_hw_attempts_actual * judge_fallback_rate_est))
    est_retry_calls = int(
        round((distinct_next_turn_calls + total_cont_tutor_est + total_hw_attempts_actual) * retry_overhead_ratio)
    )

    return {
        "locked_prefixes": n_locked,
        "stage2_logical_next_turn_slots": logical_next_turn_slots,
        "stage2_actual_distinct_tutor_calls": distinct_next_turn_calls,
        "stage2_alias_or_na_saved_calls": logical_next_turn_slots - distinct_next_turn_calls,
        "stage3_actual_posttest_student_attempts": total_hw_attempts_actual,
        "stage3_continuation_tutor_calls_upper": total_cont_tutor_upper,
        "stage3_continuation_tutor_calls_est": int(round(total_cont_tutor_est)),
        "stage3_continuation_student_calls_upper": total_cont_student_upper,
        "stage3_qwen4_fallback_grader_calls_est": est_qwen4_fallback_calls,
        "technical_retry_reserve_calls_est": est_retry_calls,
    }


def build_stage0_budget_and_gaps() -> dict[str, Any]:
    """Build Stage 0 resource upper bounds, billing formulas, pilot plan, replay gaps, and receipt spec."""
    # Theoretical upper bounds (NOT resource requests; Spec Section 5)
    stage2_logical_upper = DEV100_PROBLEMS_MAX * LOGICAL_BRANCHES_PER_PREFIX  # 500
    stage3_posttest_upper = DEV100_TOTAL_HW_ITEMS * POSTTEST_SAMPLES_PER_ITEM * LOGICAL_BRANCHES_PER_PREFIX  # 22,240
    assert stage2_logical_upper == 500
    assert stage3_posttest_upper == 22_240

    return {
        "task_id": "T-083",
        "run_version": T083_RUN_VERSION,
        "run_root": T083_RUN_ROOT,
        "baseline_t078_commit": T083_BASELINE_T078_COMMIT,
        "baseline_t078_kit": T083_BASELINE_T078_KIT,
        "current_stage0_resources": {
            "host": "cu04 CPU only",
            "gpu": 0,
            "model_calls": 0,
            "agnes_concurrency": 0,
            "services_started": 0,
            "downloads": 0,
            "real_data_copied": 0,
        },
        "theoretical_upper_bounds_not_resource_request": {
            "note": "Upper bounds assume 100% prefix coverage, 100% S applicability, and 0 alias merges. NOT a GPU request.",
            "max_locked_prefixes": DEV100_PROBLEMS_MAX,
            "stage2_next_turn_logical_slots_upper": stage2_logical_upper,
            "stage3_posttest_student_attempts_upper": stage3_posttest_upper,
            "stage3_posttest_tiered_hw_upper": DEV100_TIERED_HW_ITEMS * POSTTEST_SAMPLES_PER_ITEM * LOGICAL_BRANCHES_PER_PREFIX,
            "stage3_posttest_eduardo_hw_upper": DEV100_EDUARDO_HW_ITEMS * POSTTEST_SAMPLES_PER_ITEM * LOGICAL_BRANCHES_PER_PREFIX,
            "stage3_continuation_dialogues_upper": stage2_logical_upper,
            "new_weights_gib": 0.0,
            "dtype": "bfloat16",
            "agnes_concurrency": 0,
        },
        "actual_billing_formulas": {
            "stage2_tutor_calls": "sum_{p in L} d_p  (d_p = count of applicable non-alias branches in {O,M,S,C,G} for locked prefix p, d_p <= 5)",
            "stage3_homework_student_attempts": "sum_{p in L} H_p * 16 * d_p  (H_p = Tiered-HW items + Eduardo-HW items for problem p)",
            "stage3_continuation_tutor_calls_upper": "sum_{p in L} (remaining_teacher_turns_p - 1) * d_p",
            "stage3_continuation_student_calls_upper": "sum_{p in L} remaining_teacher_turns_p * d_p",
            "stage3_qwen4_grader_calls": "dialogue_boxed_checks + posttest_math_verify_fallback_calls (recorded natively, never estimated as ground truth)",
            "technical_retries": "counted explicitly per call; >1% failure rate per arm triggers HARD_STOP",
            "disk_estimate": "Stage 1 manifest/inventory < 10 MiB; Stage 2 (<=500 single turns) < 15 MiB; Stage 3 (<=500 continuations + <=22,240 posttest attempts) ~60-100 MiB (<< 3 GiB alert line and /data 15 GiB floor).",
        },
        "independent_pilot_plan": {
            "stage1_format_check": "CPU-only read-only check on T-078 smoke output (3 problems x 1 rollout) solely to verify JSONL schema/version parsing before formal Dev-100 inventory.",
            "stage2_pilot": {
                "data_source": "Independent T-078 pilot/smoke B2M dialogues (NOT mixed into formal Stage 2 locktable; <= 3 problems).",
                "purpose": "Verify vLLM seed support, exact online prompt vs replay byte match, branch alias execution, zero private-tag leakage, and VRAM/latency telemetry.",
                "gpu_layout_when_approved": "Pro 5000, Qwen3.6-27B TP=2 (2 GPUs, bf16) or 2x TP=2 (4 GPUs) only after explicit Gate 2 approval and user GPU handoff.",
                "estimated_wall_minutes": "5-10 min (including vLLM startup)",
            },
            "stage3_pilot": {
                "data_source": "Same independent pilot prefixes (<= 3 problems), verifying post-fork memory update (no external diag persistence), continuation stop rules, and 16-sample posttest isolation.",
                "gpu_layout_when_approved": "Reuse T-078 8-GPU single-group layout (2x 27B TP=2 + Qwen4 TP=2 + 2x Llama-8B TP=1, bf16, Agnes=0) only after Gate 3 approval and user GPU handoff.",
            },
        },
        "t078_existing_output_replay_gaps": [
            {
                "gap_id": "GAP-1",
                "item": "Online raw prompt string & request SHA-256 missing",
                "cause": "T-078 v6 `run_t078_unified_dialogue_loop` defaults `capture_prompt_trace=False` (`memory_and_rollout.py:562,939`).",
                "impact": "Cannot claim byte-level verified identity against the historical online HTTP request; must mark provenance as `reconstructed_by_version_314bdda`.",
                "mitigation": "Cross-check full-dialogue replay counts against T-078 logged `memory_telemetry` + `cache_binding.conversation_digest` + `prompt_sha256` + `template_sha256` + `weight_sha256`; additionally verify online-vs-replay identity on T-083's own Stage 2 pilot with prompt trace enabled.",
                "requires_t078_rerun": False,
            },
            {
                "gap_id": "GAP-2",
                "item": "Per-turn online `injected_extra_tokens_per_turn` requires exact Qwen3.6 tokenizer",
                "cause": "cu04 lacks the 55 GiB Qwen3.6 weights/tokenizer; offline char estimation is approximate.",
                "impact": "Exact token budget (`max_response_length=16384`, `vllm_max_model_len=32768`) and `delta_tokens_vs_O` can only be finalized natively on Pro 5000 using the locked Qwen3.6 tokenizer.",
                "mitigation": "Stage 1 read-only inventory on Pro 5000 loads ONLY the local Qwen3.6 tokenizer (CPU, 0 GPU) and verifies exact native token counts against T-078's logged `conversation_tokens_final` and `injected_extra_tokens_per_turn`.",
                "requires_t078_rerun": False,
            },
            {
                "gap_id": "GAP-3",
                "item": "T-078 final accepted commit/kit version may advance beyond v6 (`314bdda`)",
                "cause": "T-078 has not yet finished formal Dev-100 evaluation and acceptance.",
                "impact": "Schema, prompt hash, or parser behavior could change if T-078 issues v7+.",
                "mitigation": "Stage 1 CLI enforces `--expected-t078-run-version` and `prompt_sha256` / `memory_telemetry` cross-check; any version drift halts and requires diffing & re-verifying before Stage 1.",
                "requires_t078_rerun": False,
            },
            {
                "gap_id": "GAP-4",
                "item": "vLLM per-request `seed` determinism on Pro 5000",
                "cause": "Cannot probe Pro 5000 vLLM server during Stage 0.",
                "impact": "Branch variance reduction depends on whether the serving engine honors `seed` cleanly.",
                "mitigation": "Stage 2 pilot records explicit server seed support check (two identical requests with same seed) and interleaves branch submission order regardless.",
                "requires_t078_rerun": False,
            },
            {
                "gap_id": "GAP-5",
                "item": "Per-turn `raw_text` before `tokenizer.decode(skip_special_tokens=True)` is not stored",
                "cause": "T-078 stores `clean_text` in `transcript` (`memory_and_rollout.py:769-770`), which is also exactly what T-078 passes into `render_teacher_prompt` on Turn 2+.",
                "impact": "Zero impact on Turn 2+ history rendering (which consumes `transcript` directly), but cannot inspect stripped special tokens on historical turns.",
                "mitigation": "Recorded transparently in replay provenance; no T-078 modification needed.",
                "requires_t078_rerun": False,
            },
        ],
        "required_receipts_by_stage": {
            "stage0_cpu_prep": [
                "conversation_id, card_version, inbox_item_no",
                "git branch & commit SHA on cu04 isolated worktree",
                "kit ZIP filename, file count, byte size, SHA-256",
                "locked config summary (models, bf16, Agnes=0, 6 diags, 5 branches, seed/bootstrap)",
                "synthetic acceptance table (all 8 spec fixture groups + replay audit + CLI test, pass/fail + rc)",
                "T-078 existing-output replay verification protocol & gap list",
                "upper bounds, actual billing formulas, pilot plan, and stage receipt matrix",
            ],
            "stage1_real_coverage_cpu_pro5000": [
                "T-078 formal accepted version/commit/digest parity check & native tokenizer check",
                "full denominator funnel (100 problems -> 400 rollouts -> turns -> Turn2+ -> injectable -> eligible -> locked prefixes)",
                "missing/rejection reason breakdown & start-turn {2,4,6} coverage/attrition table",
                "diag label distribution, record age distribution, S applicability, C/G same-as-O alias counts",
                "Blind Evaluator A dual-rater agreement, Cohen's kappa, confusion matrix, relevant error gap distribution",
                "immutable manifest SHA-256 & exact Stage 2/3 actual billing budget (0 GPU, 0 raw text exported)",
            ],
            "stage2_next_turn_intervention": [
                "pilot receipt: vLLM seed support check, online-vs-replay byte parity, 0 private leaks, VRAM/latency/GPU release (0 MiB)",
                "formal run receipt: fixed-format summary (status, rc, calls, failures, retries, per-arm fail rate <= 1%, distinct calls vs aliases)",
                "Blind Evaluator B agreement, kappa, arbitration rate, undetermined count, judge F1 calibration vs human gold",
                "within-problem paired O - M (+ full-locktable bounds), S-subset table, C/G table, distance stratification (far - near), 7x7 action transitions, repeat/mislead/early-close & orig-diag applicability",
                "GPU release receipt (all 8 GPUs 0 MiB), disk usage & artifact SHA-256",
            ],
            "stage3_student_transfer": [
                "continuation receipt: post-fork real-memory update verification (0 external diag persistence), turn/token stop counts, normal blanks retained",
                "pretest provenance parity hash (same T-078 bf16 + Qwen4 pretest, math-verify 0.8.0, latex2sympy2_extended 1.10.2)",
                "homework posttest completeness (16 samples/item, 0 under-filled, calls/failures/retries per arm <= 1%)",
                "paired Tiered-HW G/W & Eduardo-HW G tables (O - M primary, S subset, C/G, distance stratification), process & token/latency cost table",
                "GPU release receipt (0 MiB), disk usage & artifact SHA-256",
            ],
            "stage4_optimization_choice": [
                "joint reading of T-077, T-078, and T-083 mapped to Spec Section 6 decision table",
                "single prioritized modification + matched control + estimated cost, OR explicit 'insufficient evidence'",
            ],
        },
    }


if __name__ == "__main__":
    print(json.dumps(build_stage0_budget_and_gaps(), indent=2, ensure_ascii=False))


# ===========================================================================
# T-083 v2 Resource & Timing Estimate (derived from T-078 Stage 1 & 2 receipts)
# ===========================================================================

# Measured T-078 B2M baselines (from 组织/结果/T-078_阶段1.md & 组织/审核/T-078_阶段2结项汇报.md)
T078_SMOKE_B2M_TEACHER_SEC_PER_EP = 140.24
T078_SMOKE_B2M_TURNS_PER_EP = 25.0 / 3.0       # [7, 11, 7] -> 8.333 turns/ep
T078_SMOKE_B2M_SEC_PER_TURN = T078_SMOKE_B2M_TEACHER_SEC_PER_EP / T078_SMOKE_B2M_TURNS_PER_EP  # 16.83s

T078_FULL_B2M_TEACHER_SEC_PER_EP = 73.40
T078_FULL_B2M_TURNS_PER_EP = 2502.0 / 400.0    # 6.255 turns/ep
T078_FULL_B2M_SEC_PER_TURN = T078_FULL_B2M_TEACHER_SEC_PER_EP / T078_FULL_B2M_TURNS_PER_EP     # 11.73s
T078_FULL_TEACHER_REPLICAS = 2                 # 2x Qwen3.6-27B TP=2
T078_FULL_CONCURRENCY = 12


def compute_v2_budget_and_timing(
    *,
    n_locked_prefixes: int = 100,
    distinct_teacher_calls: int = 2000,
    draws_per_branch: int = 4,
    teacher_replicas: int = 3,
    judge_replicas: int = 1,
    teacher_concurrency: int = 18,
) -> dict[str, Any]:
    """Estimate T-083 v2 Stage 2 wall-clock & GPU-hours directly from T-078 receipts.

    T-083 v2 cancels Stage 3/4 (NO student Llama-8B, NO homework posttest).
    Recommended 8-GPU layout: 3x Qwen3.6-27B (TP=2 = 6 GPUs) + 1x Qwen4-35B-A3B (TP=2 = 2 GPUs).
    Fallback 4-GPU layout:    1x Qwen3.6-27B (TP=2 = 2 GPUs) + 1x Qwen4-35B-A3B (TP=2 = 2 GPUs).
    """
    n_p = int(n_locked_prefixes)
    logical_slots = n_p * 5 * int(draws_per_branch)
    phys_calls = min(int(distinct_teacher_calls), logical_slots)
    gpus_used = 2 * int(teacher_replicas) + 2 * int(judge_replicas)

    # T-078 full B2M rate on 2 replicas @ concurrency=12: ~12 / 11.73 = 1.023 turns/s
    # Scale proportionally by teacher_replicas / 2 (with 0.85 conservative factor for tail/cache miss)
    full_tps_per_replica = (T078_FULL_CONCURRENCY / T078_FULL_B2M_SEC_PER_TURN) / T078_FULL_TEACHER_REPLICAS
    smoke_tps_per_replica = (T078_FULL_CONCURRENCY / T078_SMOKE_B2M_SEC_PER_TURN) / T078_FULL_TEACHER_REPLICAS

    central_tps = full_tps_per_replica * int(teacher_replicas) * 0.85
    conservative_tps = smoke_tps_per_replica * int(teacher_replicas) * 0.85

    teacher_central_min = (phys_calls / central_tps) / 60.0 if phys_calls > 0 else 0.0
    teacher_conservative_min = (phys_calls / conservative_tps) / 60.0 if phys_calls > 0 else 0.0

    # Qwen4 7-class action classification (enable_thinking=False, max_tokens=256): ~4-8 calls/s on 1x TP=2
    judge_central_min = (phys_calls / 6.0) / 60.0 if phys_calls > 0 else 0.0
    judge_conservative_min = (phys_calls / 3.0) / 60.0 if phys_calls > 0 else 0.0

    # Startup + 3-problem pilot + auto-check + teardown
    overhead_min = 7.0
    pilot_only_min = 8.0

    total_central_min = overhead_min + teacher_central_min + judge_central_min
    total_conservative_min = overhead_min + 2.0 + teacher_conservative_min + judge_conservative_min

    return {
        "protocol_version": "v2",
        "n_locked_prefixes": n_p,
        "logical_slots": logical_slots,
        "physical_teacher_calls": phys_calls,
        "merged_calls_saved": logical_slots - phys_calls,
        "gpus_used": gpus_used,
        "layout": f"{teacher_replicas}x Qwen3.6-27B (TP=2) + {judge_replicas}x Qwen4-35B-A3B (TP=2)",
        "student_model_needed": False,
        "agnes_concurrency": 0,
        "dtype": "bfloat16",
        "teacher_concurrency": int(teacher_concurrency),
        "t078_reference": {
            "full_b2m_sec_per_ep": T078_FULL_B2M_TEACHER_SEC_PER_EP,
            "full_b2m_sec_per_turn": round(T078_FULL_B2M_SEC_PER_TURN, 3),
            "smoke_b2m_sec_per_ep": T078_SMOKE_B2M_TEACHER_SEC_PER_EP,
            "smoke_b2m_sec_per_turn": round(T078_SMOKE_B2M_SEC_PER_TURN, 3),
        },
        "stage1_cpu_inventory_est_min": 2.0,
        "stage2_pilot_3prob_est_min": round(pilot_only_min, 1),
        "stage2_full_teacher_central_min": round(teacher_central_min, 1),
        "stage2_full_teacher_conservative_min": round(teacher_conservative_min, 1),
        "stage2_full_judge_central_min": round(judge_central_min, 1),
        "stage2_full_judge_conservative_min": round(judge_conservative_min, 1),
        "stage2_total_central_min": round(total_central_min, 1),
        "stage2_total_conservative_min": round(total_conservative_min, 1),
        "stage2_recommended_window_hours": round(max(1.0, (total_conservative_min * 1.4) / 60.0), 2),
        "stage2_gpu_hours_central": round((total_central_min / 60.0) * gpus_used, 2),
        "stage2_gpu_hours_conservative": round((total_conservative_min / 60.0) * gpus_used, 2),
        "estimated_disk_mib": 30,
    }
