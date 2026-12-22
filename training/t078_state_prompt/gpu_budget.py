"""Hardware, VRAM, disk, wall-clock, and GPU-hour budget estimator for T-078 (Pro 5000, 8 GPUs)."""
from __future__ import annotations

import json
from typing import Any

# Empirical baselines from prior Pro 5000 runs (T-053/T-070/T-076)
MODEL_VRAM_FOOTPRINT_GIB: dict[str, dict[str, Any]] = {
    "qwen36_27b_tp2": {
        "weights_gib": 51.75,
        "gpus": 2,
        "gpu_util": 0.90,
        "per_gpu_vram_gib": 43.2,
        "note": "Two identical Qwen3.6-27B TP=2 replicas on GPUs 0-1 and 2-3 serve all 6 arms in one batch.",
    },
    "qwen4_35b_a3b_tp2": {
        "weights_gib": 105.84,
        "gpus": 2,
        "gpu_util": 0.90,
        "per_gpu_vram_gib": 43.2,
        "note": "Local Qwen4-35B-A3B TP=2 on GPUs 4-5 (hybrid posttest judge + descriptive leakage gate).",
    },
    "student_llama8b_x2": {
        "weights_gib": 14.96,
        "gpus": 2,
        "gpu_util": 0.90,
        "per_gpu_vram_gib": 43.2,
        "note": "Two Llama-3.1-8B-Instruct TP=1 replicas on GPUs 6 and 7.",
    },
}


def estimate_t078_budget() -> dict[str, Any]:
    """Estimate Pro 5000 resources for Stage 1 (18 dialogues) and Stage 2 (2,400 dialogues).

    Advantage over T-076: ALL 6 arms use the exact same Qwen3.6-27B base weights, so:
      - ZERO new weight downloads needed (0 GiB new weights).
      - Single-group layout with 2x Qwen3.6-27B TP=2 (NO mid-run tutor swap).
      - All 6 arms interleave per problem in one batch (balanced 2xTP2 load, zero cross-batch drift).
    """
    # Empirical full-pipeline throughput on 2x 27B TP2 + Qwen4 TP2 + 2x Student 8B:
    #   Low (T-053 Dev-100 rate): ~6.12 s/dialogue
    #   High (T-070 Dev-100 conservative upper bound w/ longer thinking & 4-line state): ~8.20 s/dialogue
    sec_per_dlg_low = 6.12
    sec_per_dlg_high = 8.20

    # Stage 1 smoke: 3 fixed Dev-100 problems x 6 arms x 1 rollout = 18 dialogues
    stage1_dlgs = 18
    stage1_approx_posttest = round(18 * 2.78 * 16)
    # Startup (4 vLLM instances in parallel: ~3-4 min) + precheck (~1 min) + 18 dlgs (~2-3 min)
    stage1_wall_min_low = 7.0
    stage1_wall_min_high = 12.0

    # Stage 2 full Dev-100: 100 problems x 6 arms x 4 rollouts = 2,400 dialogues
    # Planned posttest attempts: 6 arms x (178 Tiered-HW + 100 Eduardo-HW) x 4 rollouts x 16 samples = 106,752
    stage2_dlgs = 2400
    stage2_planned_posttest = 6 * 278 * 4 * 16
    assert stage2_planned_posttest == 106752

    stage2_pure_h_low = (stage2_dlgs * sec_per_dlg_low) / 3600.0
    stage2_pure_h_high = (stage2_dlgs * sec_per_dlg_high) / 3600.0
    # Add 15% buffer for startup, variance, and final recount
    stage2_wall_h_low = stage2_pure_h_low * 1.15
    stage2_wall_h_high = stage2_pure_h_high * 1.15

    # Disk footprint: ~80-130 KiB/dialogue (including full <think>, 4-line status, posttest JSONL)
    # 2,400 dialogues -> ~187-305 MiB (<< 3 GiB alert line in Worker Rule #20; fits easily in /data)
    disk_mib_low = round(stage2_dlgs * 80 / 1024.0, 1)
    disk_mib_high = round(stage2_dlgs * 130 / 1024.0, 1)

    return {
        "hardware": "Pro 5000 (8 x 48 GiB = 384 GiB VRAM, bf16, Agnes=0)",
        "single_group_layout": (
            "GPUs 0-1 & 2-3: 2x Qwen3.6-27B TP=2 (all 6 arms interleaved) | "
            "GPUs 4-5: Qwen4-35B-A3B TP=2 | GPUs 6-7: 2x Llama-3.1-8B-Instruct TP=1"
        ),
        "new_weights_gib": 0.0,
        "stage1_smoke": {
            "problems": 3,
            "arms": 6,
            "rollouts_per_problem": 1,
            "total_dialogues": stage1_dlgs,
            "approx_posttest_attempts": stage1_approx_posttest,
            "wall_minutes_range": [stage1_wall_min_low, stage1_wall_min_high],
            "gpu_hours_range": [
                round(stage1_wall_min_low * 8.0 / 60.0, 2),
                round(stage1_wall_min_high * 8.0 / 60.0, 2),
            ],
            "disk_mib_range": [2.0, 5.0],
        },
        "stage2_dev100": {
            "problems": 100,
            "arms": 6,
            "rollouts_per_problem": 4,
            "total_dialogues": stage2_dlgs,
            "planned_posttest_attempts": stage2_planned_posttest,
            "tiered_hw_posttest_attempts": 6 * 178 * 4 * 16,
            "eduardo_hw_posttest_attempts": 6 * 100 * 4 * 16,
            "pure_wall_hours_range": [round(stage2_pure_h_low, 2), round(stage2_pure_h_high, 2)],
            "wall_hours_with_15pct_buffer": [round(stage2_wall_h_low, 2), round(stage2_wall_h_high, 2)],
            "gpu_hours_with_15pct_buffer": [
                round(stage2_wall_h_low * 8.0, 1),
                round(stage2_wall_h_high * 8.0, 1),
            ],
            "disk_mib_range": [disk_mib_low, disk_mib_high],
        },
        "data_quota_note": (
            "Zero new weights needed. Stage 1 + Stage 2 total run artifacts estimated <= 0.35 GiB "
            "(well below Worker Rule #20 3 GiB alert line and /data 15 GiB safety floor; live quota "
            "and /dev/shm symlink status to be verified on Pro 5000 before Stage 1)."
        ),
        "vram_footprints": MODEL_VRAM_FOOTPRINT_GIB,
    }


if __name__ == "__main__":
    print(json.dumps(estimate_t078_budget(), indent=2, ensure_ascii=False))
