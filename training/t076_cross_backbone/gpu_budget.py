"""Pro 5000 VRAM, disk, wall-clock, and GPU-hour budget estimator for T-076.

Grounded in measured Pro 5000 8-GPU benchmarks from T-051, T-053, and T-070.
"""
from __future__ import annotations

import json
from typing import Any

from training.t070_csbsp_supplement.gpu_budget import MEASURED_BENCHMARKS

# Per-model bf16 weight footprints (GiB) on Pro 5000 (48 GiB VRAM per GPU, 8 GPUs total)
MODEL_VRAM_FOOTPRINT_GIB: dict[str, dict[str, Any]] = {
    "qwen38_27b": {
        "weights_gib": 51.75,
        "tp": 2,
        "weights_per_gpu_gib": 25.88,
        "gpu_memory_utilization": 0.90,
        "max_model_len": 32768,
        "kv_cache_headroom_per_gpu_gib": 17.3,
    },
    "eduardo_27b": {
        "weights_gib": 50.96,
        "tp": 2,
        "weights_per_gpu_gib": 25.48,
        "gpu_memory_utilization": 0.90,
        "max_model_len": 32768,
        "kv_cache_headroom_per_gpu_gib": 17.7,
    },
    "qwen36_27b": {
        "weights_gib": 51.75,
        "tp": 2,
        "weights_per_gpu_gib": 25.88,
        "gpu_memory_utilization": 0.90,
        "max_model_len": 32768,
        "kv_cache_headroom_per_gpu_gib": 17.3,
    },
    "qwen4_35b_a3b": {
        "weights_gib": 105.84,  # 113,646,722,552 bytes; note MoE FP/bf16 sharded TP=2 verified in T-046..T-070
        "tp": 2,
        "gpu_memory_utilization": 0.90,
        "max_model_len": 32768,
    },
    "student_llama8b": {
        "weights_gib": 14.96,
        "tp": 1,
        "gpu_memory_utilization": 0.90,
        "max_model_len": 12288,
        "kv_cache_headroom_per_gpu_gib": 28.2,
    },
}


def estimate_t076_budget() -> dict[str, Any]:
    """Compute Stage 1 (21 rollouts) and Stage 2 (2,800 rollouts) 8-GPU wall-clock & disk budgets."""
    # Measured Dev-100 full-arm rate on Pro 5000 8 GPUs (T-053: 800 segs in 4,533 s -> 5.666 s/seg)
    t053_sec_per_dlg = (
        MEASURED_BENCHMARKS["t053_dev100_2arms_800segs"]["wall_seconds"]
        / MEASURED_BENCHMARKS["t053_dev100_2arms_800segs"]["dialogues"]
    )
    # Conservative upper bound from T-070 Stage 1 (posttest-heavy rate ~7.5 s/dlg on Dev-100)
    upper_sec_per_dlg = 7.50

    # Stage 1 smoke: 3 Dev problems x 7 arms x 1 rollout = 21 rollouts
    # Group 1 (C1,C2,C3,A4): 12 rollouts; Group 2 (A1,A3,A6): 9 rollouts
    # Plus 2x vLLM startup (~3-4 min each) + weight/pretest lock check (~1 min)
    stage1_rollouts = 21
    stage1_posttest_samples = 21 * 278 * 16 // 100  # avg 2.78 items/prob -> ~934 samples (exact depends on 3 fixed probs)
    stage1_wall_min_low = 10.0
    stage1_wall_min_high = 18.0

    # Stage 2 Dev-100: 100 problems x 7 arms x 4 rollouts = 2,800 rollouts
    # Planned posttest attempts: 7 arms x 278 items x 4 rollouts x 16 samples = 124,544
    g1_rollouts = 4 * 100 * 4  # 1,600 (C1, C2, C3, A4)
    g2_rollouts = 3 * 100 * 4  # 1,200 (A1, A3, A6)
    total_rollouts = g1_rollouts + g2_rollouts  # 2,800
    planned_posttest_attempts = 7 * 278 * 4 * 16  # 124,544

    # Note: In Group 1, C1/C2/C3 (1,200 segs) share 1x Qwen3.8 TP2 while A4 (400 segs) uses 1x Eduardo TP2.
    # Because 3:1 load imbalance means Qwen3.8 TP2 handles 1,200 segs at ~11.3 s/seg (single TP2 slot),
    # Group 1 wall-clock is governed by max(Qwen3.8 1,200 segs on 1 TP2, total 1,600 segs on 2xStudent+Qwen4).
    # Single TP2 slot rate ~= 2 * t053_sec_per_dlg (~11.33 s/seg) -> 1,200 * 11.33 / 3600 = 3.78 h (low) to 4.50 h (high).
    g1_low_h = (1200 * (t053_sec_per_dlg * 1.85)) / 3600.0
    g1_high_h = (1200 * (upper_sec_per_dlg * 1.85)) / 3600.0

    # In Group 2, A1/A3/A6 (1,200 segs) are balanced across 2x Qwen3.6 TP2 slots -> full dual-TP2 throughput!
    g2_low_h = (g2_rollouts * t053_sec_per_dlg) / 3600.0
    g2_high_h = (g2_rollouts * upper_sec_per_dlg) / 3600.0

    # Add 15% buffer for vLLM startup, group swap, and variance
    total_low_h = (g1_low_h + g2_low_h) * 1.15
    total_high_h = (g1_high_h + g2_high_h) * 1.15

    # Transcript disk footprint: ~80-120 KiB/dialogue (including thinking + 4-line state + posttest JSON)
    # 2,800 dialogues -> ~224-336 MiB (well below 3 GiB alert threshold in Worker Rule #20)
    est_transcript_mib = [round(total_rollouts * 80 / 1024, 1), round(total_rollouts * 120 / 1024, 1)]

    return {
        "hardware": "Pro 5000 (8 x 48 GiB = 384 GiB VRAM, bf16, Agnes=0)",
        "why_two_groups": (
            "Three 27B bf16 teacher weights simultaneously require 3 x TP=2 = 6 GPUs, leaving only 2 GPUs "
            "which cannot co-host Qwen4-35B-A3B (TP=2) AND Llama-3.1-8B student. Therefore 2-group layout "
            "keeps Qwen4 TP2 (GPUs 4-5) and 2x Student 8B (GPUs 6-7) resident, swapping only the 2 tutor TP2 "
            "slots (GPUs 0-3) between Group 1 (Qwen3.8 TP2 + Eduardo TP2) and Group 2 (2x Qwen3.6 TP2)."
        ),
        "grouping": {
            "group1_qwen38_eduardo": {
                "arms": ["C1", "C2", "C3", "A4"],
                "gpu_layout": "GPUs 0-1: Qwen3.8-27B TP2 | GPUs 2-3: Eduardo-27B TP2 | GPUs 4-5: Qwen4-35B-A3B TP2 | GPUs 6-7: 2x Llama-3.1-8B",
                "stage1_rollouts": 12,
                "stage2_rollouts": g1_rollouts,
                "stage2_pure_hours_range": [round(g1_low_h, 2), round(g1_high_h, 2)],
            },
            "group2_qwen36": {
                "arms": ["A1", "A3", "A6"],
                "gpu_layout": "GPUs 0-1 & 2-3: 2x Qwen3.6-27B TP2 | GPUs 4-5: Qwen4-35B-A3B TP2 | GPUs 6-7: 2x Llama-3.1-8B",
                "stage1_rollouts": 9,
                "stage2_rollouts": g2_rollouts,
                "stage2_pure_hours_range": [round(g2_low_h, 2), round(g2_high_h, 2)],
            },
        },
        "stage1_smoke": {
            "rollouts": stage1_rollouts,
            "approx_posttest_samples": stage1_posttest_samples,
            "wall_minutes_range": [stage1_wall_min_low, stage1_wall_min_high],
            "gpu_hours_range": [round(stage1_wall_min_low * 8 / 60, 2), round(stage1_wall_min_high * 8 / 60, 2)],
        },
        "stage2_dev100": {
            "rollouts": total_rollouts,
            "planned_posttest_attempts": planned_posttest_attempts,
            "wall_hours_with_15pct_buffer": [round(total_low_h, 2), round(total_high_h, 2)],
            "gpu_hours_with_15pct_buffer": [round(total_low_h * 8, 1), round(total_high_h * 8, 1)],
        },
        "disk_budget": {
            "qwen38_27b_weights_gib": 51.77,
            "transcripts_and_logs_mib_range": est_transcript_mib,
            "data_quota_note": (
                "Per T-072 (12-17), /data personal usage is 268G / 300G soft limit (~32G free), "
                "which CANNOT hold Qwen3.8-27B (51.77 GiB). Place Qwen3.8-27B in "
                "/dev/shm/zhujie_a_group/weights/Qwen3.8-27B (volatile across reboot) unless /data quota is expanded."
            ),
        },
        "vram_footprints": MODEL_VRAM_FOOTPRINT_GIB,
    }


if __name__ == "__main__":
    print(json.dumps(estimate_t076_budget(), indent=2, ensure_ascii=False))
