"""GPU-hour estimation for T-070 Stage 1 (Dev-100) and Stage 2 (Test-500)
grounded in measured Pro 5000 throughput (T-051, T-053, T-056 pretest, T-064).

Stage 2 scope (per Inbox #2, user approved same-batch rerun of A1/A4/A7):
  - 7 arms same-batch standard rollout + post-test: A1..A7 (7 x 1,996 = 13,972 dialogues)
  - 2 arms source-masked post-test: A7 and A1 (2 x 1,982 x 4 x 16 = 253,696 student attempts)
"""
from __future__ import annotations

import json
from typing import Any

# Measured Pro 5000 8-GPU benchmarks (from archived T-051 / T-053 / T-056 / T-064 receipts)
MEASURED_BENCHMARKS: dict[str, dict[str, float]] = {
    "t051_dev100_3arms_1200segs": {
        "dialogues": 1200.0,
        "posttest_items_per_problem": 2.78,
        "posttest_k": 16.0,
        "wall_seconds": 6643.59,  # 1.845 h on 8 GPUs (1 tutor TP2 + 1 Qwen4 TP2 + 4 students)
    },
    "t053_dev100_2arms_800segs": {
        "dialogues": 800.0,
        "posttest_items_per_problem": 2.78,
        "posttest_k": 16.0,
        "wall_seconds": 4533.0,  # 1.259 h on 8 GPUs (2 tutor TP2 + 1 Qwen4 TP2 + 2 students)
    },
    "t056_pretest_1982items": {
        "student_attempts": 1982.0 * 16.0,  # 31,712 attempts + Qwen4 hybrid grading
        "wall_seconds": 1652.0,  # 0.459 h (lower bound for masked posttest; shorter context than full dialogue)
    },
    "t064_posttest_39104attempts": {
        "student_attempts": 39104.0,
        "wall_seconds": 86.0 * 60.0,  # 5,160 s (upper bound for masked posttest; full dialogue context)
    },
    "t070_stage1_retry_357314calls": {
        "dialogues": 3200.0,
        "retried_posttest_slots": 2052.0,  # 1,461 6-arm + 591 T-053 srcmask
        "retried_rollout_slots": 49.0,
        "total_calls_final": 357314.0,
        "wall_seconds": 11231.33,  # 3.120 h on 8 GPUs (2 tutor TP2 + 1 Qwen4 TP2 + 2 Student 8B, slot_sem=24, student_posttest_sem=16)
    },
}


def estimate_t070_gpu_hours() -> dict[str, Any]:
    """Compute Stage 1 and Stage 2 8-GPU wall-clock hour estimates from measured rates."""
    # 1. Measured Dev-100 full-arm throughput (T-053 27B thinking layout: 2 tutor TP2 + Qwen4 TP2 + 2 students)
    t053_sec_per_dev_dlg = (
        MEASURED_BENCHMARKS["t053_dev100_2arms_800segs"]["wall_seconds"]
        / MEASURED_BENCHMARKS["t053_dev100_2arms_800segs"]["dialogues"]
    )  # ~5.666 s / dialogue (combined across 2 TP2 slots)

    # 2. Measured post-test-only throughput (student attempts + Qwen4 hybrid grading)
    low_sec_per_attempt = (
        MEASURED_BENCHMARKS["t056_pretest_1982items"]["wall_seconds"]
        / MEASURED_BENCHMARKS["t056_pretest_1982items"]["student_attempts"]
    )  # ~0.0521 s / attempt
    high_sec_per_attempt = (
        MEASURED_BENCHMARKS["t064_posttest_39104attempts"]["wall_seconds"]
        / MEASURED_BENCHMARKS["t064_posttest_39104attempts"]["student_attempts"]
    )  # ~0.1320 s / attempt

    # --- Stage 1: Dev-100 ---
    # 6 arms: T5_NONE, T5_SUMMARY, T5_METHOD_CARD, T5_WORKED, A6, ECHO -> 6 x 400 = 2,400 dialogues
    stage1_dialogues = 6 * 400
    stage1_rollout_std_h = (stage1_dialogues * t053_sec_per_dev_dlg) / 3600.0
    # Masked post-tests in Stage 1:
    #   - Echo + T5_NONE (base) + A6 (or T5_WORKED): 3 arms x (source_mask + random_mask)
    #   - Each Dev-100 arm-mode = 278 items x 4 dialogues x 16 = 17,792 student attempts
    #   - 3 arms x 2 mask modes = 6 arm-modes -> 106,752 student attempts
    #   (Original card noted 3 arms x 1 mode = 53,376 attempts; with random control = 106,752 attempts)
    dev_attempts_per_arm_mode = 278 * 4 * 16  # 17,792
    stage1_mask_attempts = 6 * dev_attempts_per_arm_mode  # 106,752
    stage1_mask_low_h = (stage1_mask_attempts * low_sec_per_attempt) / 3600.0
    stage1_mask_high_h = (stage1_mask_attempts * high_sec_per_attempt) / 3600.0
    stage1_total_low_h = (stage1_rollout_std_h + stage1_mask_low_h) * 1.15
    stage1_total_high_h = (stage1_rollout_std_h + stage1_mask_high_h) * 1.15

    # --- Stage 2: Test-500 (7 arms same-batch + 2 arms source-masked) ---
    # Test-500 has 499 unique problems, 1,982 posttest items (~3.972 items/problem vs 2.78 on Dev = 1.429x)
    test_posttest_scale = (1982.0 / 499.0) / 2.78
    test_sec_per_dlg_est = t053_sec_per_dev_dlg * (0.5 + 0.5 * test_posttest_scale)  # ~6.88 s/dlg -> ~3.81 h/arm
    # Note: T-056 budget was 3.0-3.5 h/arm for Batch A (2 arms in 6-7 h) and 2.5-3.0 h for Batch B (1 arm on 2 slots).
    # For 7 arms (13,972 dialogues):
    stage2_arms = 7
    stage2_dialogues_per_arm = 499 * 4  # 1,996
    stage2_total_dialogues = stage2_arms * stage2_dialogues_per_arm  # 13,972
    stage2_std_low_h = stage2_arms * 3.0  # 21.0 h (T-056 Batch A/B optimistic 3.0 h/arm)
    stage2_std_high_h = (stage2_total_dialogues * test_sec_per_dlg_est) / 3600.0  # ~26.7 h (~3.81 h/arm)

    # 2 arms source-masked (A7, A1): each arm = 1,982 x 4 x 16 = 126,848 attempts
    test_attempts_per_arm = 1982 * 4 * 16  # 126,848
    stage2_mask_arms = 2
    stage2_mask_attempts = stage2_mask_arms * test_attempts_per_arm  # 253,696
    stage2_mask_per_arm_low_h = (test_attempts_per_arm * low_sec_per_attempt) / 3600.0  # ~1.84 h
    stage2_mask_per_arm_high_h = (test_attempts_per_arm * high_sec_per_attempt) / 3600.0  # ~4.65 h
    stage2_mask_low_h = stage2_mask_arms * stage2_mask_per_arm_low_h  # ~3.67 h
    stage2_mask_high_h = stage2_mask_arms * stage2_mask_per_arm_high_h  # ~9.30 h

    # With +20% model-switch / fault margin (per Review #11)
    stage2_total_low_h = (stage2_std_low_h + stage2_mask_low_h) * 1.20
    stage2_total_high_h = (stage2_std_high_h + stage2_mask_high_h) * 1.20
    # Card reference (7 * 3.0 + 2 * 4.65) * 1.20 = 36.36 h -> ~37 h
    stage2_card_ref_h = (7 * 3.0 + 2 * stage2_mask_per_arm_high_h) * 1.20

    # --- Stage 2: Test-500 NO-MASK by Group (Inbox #9 #1 & #4: Echo screen failed -> no source-mask) ---
    # Stage 1 measured posttest-slot rate with student_posttest_sem=16 on 2 x Student 8B + 1 x Qwen4 TP2:
    #   2,052 posttest slots (+49 rollouts) took 11,231.33 s -> ~5.47 s / Dev posttest slot (2.78 items/prob)
    #   Scaling to Test-500 (1,982 / 499 = 3.972 items/prob -> 1.429x): ~7.82 s / Test-500 posttest slot.
    #   Full Test-500 dialogue (rollout + standard posttest overlapped on 8 GPUs):
    #     - Low bound: T-056/T-053 scaled 6.88 s/dlg (~3.81 h/arm) or optimistic 3.0 h/arm
    #     - Stage 1 empirical upper bound (posttest-bottlenecked on 2x8B): ~7.82 s/dlg (~4.34 h/arm)
    stage1_sec_per_dev_pt_slot = (
        MEASURED_BENCHMARKS["t070_stage1_retry_357314calls"]["wall_seconds"]
        / MEASURED_BENCHMARKS["t070_stage1_retry_357314calls"]["retried_posttest_slots"]
    )
    stage1_scaled_test_sec_per_dlg = stage1_sec_per_dev_pt_slot * test_posttest_scale  # ~7.82 s/dlg
    g1_arms = 5  # A1, A2, A3, A6, A7 -> 9,980 segs
    g2_arms = 2  # A4, A5 -> 3,992 segs
    g1_segs = g1_arms * stage2_dialogues_per_arm
    g2_segs = g2_arms * stage2_dialogues_per_arm
    g1_low_h = (g1_segs * test_sec_per_dlg_est) / 3600.0
    g1_high_h = (g1_segs * stage1_scaled_test_sec_per_dlg) / 3600.0
    g2_low_h = (g2_segs * test_sec_per_dlg_est) / 3600.0
    g2_high_h = (g2_segs * stage1_scaled_test_sec_per_dlg) / 3600.0
    no_mask_total_low_h = (g1_low_h + g2_low_h) * 1.15
    no_mask_total_high_h = (g1_high_h + g2_high_h) * 1.15

    return {
        "benchmarks": MEASURED_BENCHMARKS,
        "rates": {
            "t053_sec_per_dev_dlg": round(t053_sec_per_dev_dlg, 3),
            "test_sec_per_dlg_scaled": round(test_sec_per_dlg_est, 3),
            "stage1_sec_per_dev_pt_slot": round(stage1_sec_per_dev_pt_slot, 3),
            "stage1_scaled_test_sec_per_dlg": round(stage1_scaled_test_sec_per_dlg, 3),
            "posttest_low_sec_per_attempt": round(low_sec_per_attempt, 5),
            "posttest_high_sec_per_attempt": round(high_sec_per_attempt, 5),
        },
        "stage1_dev100": {
            "n_arms": 6,
            "dialogues": stage1_dialogues,
            "rollout_plus_std_hours": round(stage1_rollout_std_h, 2),
            "mask_arm_modes": 6,
            "mask_student_attempts": stage1_mask_attempts,
            "mask_hours_range": [round(stage1_mask_low_h, 2), round(stage1_mask_high_h, 2)],
            "total_with_15pct_buffer_hours": [round(stage1_total_low_h, 2), round(stage1_total_high_h, 2)],
        },
        "stage2_test500_7arms_no_mask_by_group": {
            "source_mask_status": "未做（阶段 1 Echo 未过筛）",
            "total_dialogues": stage2_total_dialogues,
            "group1_base_sft": {
                "arms": ["A1", "A2", "A3", "A6", "A7"],
                "dialogues": g1_segs,
                "pure_hours_range": [round(g1_low_h, 2), round(g1_high_h, 2)],
                "with_15pct_buffer_hours": [round(g1_low_h * 1.15, 2), round(g1_high_h * 1.15, 2)],
            },
            "group2_eduardo": {
                "arms": ["A4", "A5"],
                "dialogues": g2_segs,
                "pure_hours_range": [round(g2_low_h, 2), round(g2_high_h, 2)],
                "with_15pct_buffer_hours": [round(g2_low_h * 1.15, 2), round(g2_high_h * 1.15, 2)],
            },
            "total_pure_hours_range": [round(g1_low_h + g2_low_h, 2), round(g1_high_h + g2_high_h, 2)],
            "total_with_15pct_buffer_hours": [round(no_mask_total_low_h, 2), round(no_mask_total_high_h, 2)],
            "stagger_plan": (
                "Run Group 1 (base_sft_group: Qwen3.6-27B TP2 + CS-BSP-27B-SFT TP2 + Qwen4 TP2 + 2xStudent 8B) "
                "first, then swap ONLY the 2 tutor TP2 slots to 2xEduardo-27B TP2 for Group 2 (eduardo_group) "
                "while keeping Qwen4 + 2xStudent 8B resident. Total ~30.7-34.9 h (<= 1.5 days), finishing "
                "comfortably before 2026-12-22 23:59 if started by 2026-12-21 morning."
            ),
        },
        "stage2_test500_7arms_plus_2mask": {
            "n_arms_standard": stage2_arms,
            "dialogues_per_arm": stage2_dialogues_per_arm,
            "total_dialogues": stage2_total_dialogues,
            "standard_hours_range": [round(stage2_std_low_h, 2), round(stage2_std_high_h, 2)],
            "n_arms_source_masked": stage2_mask_arms,
            "mask_attempts_per_arm": test_attempts_per_arm,
            "mask_attempts_total": stage2_mask_attempts,
            "mask_per_arm_hours_range": [round(stage2_mask_per_arm_low_h, 2), round(stage2_mask_per_arm_high_h, 2)],
            "mask_total_hours_range": [round(stage2_mask_low_h, 2), round(stage2_mask_high_h, 2)],
            "card_ref_with_20pct_buffer_hours": round(stage2_card_ref_h, 2),
            "total_with_20pct_buffer_hours": [round(stage2_total_low_h, 2), round(stage2_total_high_h, 2)],
        },
    }


if __name__ == "__main__":
    print(json.dumps(estimate_t070_gpu_hours(), indent=2))
