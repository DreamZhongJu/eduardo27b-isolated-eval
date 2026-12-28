"""Pro 5000 VRAM, disk, wall-clock, and GPU-hour budget estimator for T-076 (4-arm single-group)."""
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
    "qwen4_35b_a3b": {
        "weights_gib": 105.84,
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
    """Compute Stage 1 (4x3=12 rollouts) and Stage 2 (4x400=1,600 rollouts) 8-GPU budgets."""
    # Measured Dev-100 dual-TP2 balanced throughput from T-053 (800 segs in 4,533 s -> 5.666 s/seg)
    t053_sec_per_dlg = (
        MEASURED_BENCHMARKS["t053_dev100_2arms_800segs"]["wall_seconds"]
        / MEASURED_BENCHMARKS["t053_dev100_2arms_800segs"]["dialogues"]
    )
    # T-070 Stage 1 Dev-100 measured rate: 2,400 segs in 11,231.33 s -> 4.680 s/seg
    t070_dev100_sec_per_dlg = 11231.33 / 2400.0
    # Conservative Dev-100 upper bound used in prior budget: 7.50 s/seg (dual-TP2 equivalent)
    upper_sec_per_dlg = 7.50

    # Stage 1 smoke: 3 fixed Dev-100 problems x 4 arms (C1,C2,C3,A4) x 1 rollout = 12 rollouts
    # Single vLLM startup (~3-4 min) + precheck (~1 min) + 12 interleaved dialogues (~2-7 min)
    stage1_rollouts = 12
    stage1_posttest_samples = 12 * 278 * 16 // 100  # avg 2.78 items/prob -> ~534 samples
    stage1_wall_min_low = 7.0
    stage1_wall_min_high = 12.0

    # Stage 2 Dev-100: 100 problems x 4 arms x 4 rollouts = 1,600 rollouts
    # Planned posttest attempts: 4 arms x 278 items x 4 rollouts x 16 samples = 71,168
    g1_rollouts = 4 * 100 * 4  # 1,600 (C1, C2, C3, A4)
    planned_posttest_attempts = 4 * 278 * 4 * 16  # 71,168

    # Single-group 3:1 load imbalance:
    #   GPUs 0-1: Qwen3.8-27B TP2 handles C1/C2/C3 = 1,200 segs (75%)
    #   GPUs 2-3: Eduardo-27B TP2 handles A4       =   400 segs (25%)
    # Wall-clock is governed by Qwen3.8 single TP2 slot serving 1,200 segs (~1.85x dual-TP2 sec/seg).
    g1_t070_ref_h = (1200 * (t070_dev100_sec_per_dlg * 1.85)) / 3600.0
    g1_low_h = (1200 * (t053_sec_per_dlg * 1.85)) / 3600.0
    g1_high_h = (1200 * (upper_sec_per_dlg * 1.85)) / 3600.0

    # Add 15% buffer for vLLM startup, variance, and reconciliation
    total_low_h = g1_low_h * 1.15
    total_high_h = g1_high_h * 1.15

    # Transcript disk footprint: ~80-120 KiB/dialogue -> 1,600 segs ~= 125.0-187.5 MiB
    est_transcript_mib = [round(g1_rollouts * 80 / 1024, 1), round(g1_rollouts * 120 / 1024, 1)]

    return {
        "hardware": "Pro 5000 (8 x 48 GiB = 384 GiB VRAM, bf16, Agnes=0)",
        "layout": (
            "Single-group 4-arm launch (no tutor swap): "
            "GPUs 0-1 Qwen3.8-27B TP2 (C1,C2,C3 = 1,200 segs) | "
            "GPUs 2-3 Eduardo-27B TP2 (A4 = 400 segs) | "
            "GPUs 4-5 Qwen4-35B-A3B TP2 | GPUs 6-7 2x Llama-3.1-8B"
        ),
        "grouping": {
            "qwen38_eduardo_group": {
                "arms": ["C1", "C2", "C3", "A4"],
                "gpu_layout": "GPUs 0-1: Qwen3.8-27B TP2 | GPUs 2-3: Eduardo-27B TP2 | GPUs 4-5: Qwen4-35B-A3B TP2 | GPUs 6-7: 2x Llama-3.1-8B",
                "stage1_rollouts": stage1_rollouts,
                "stage2_rollouts": g1_rollouts,
                "stage2_t070_dev100_ref_hours": round(g1_t070_ref_h, 2),
                "stage2_pure_hours_range": [round(g1_low_h, 2), round(g1_high_h, 2)],
            },
        },
        "stage1_smoke": {
            "rollouts": stage1_rollouts,
            "approx_posttest_samples": stage1_posttest_samples,
            "wall_minutes_range": [stage1_wall_min_low, stage1_wall_min_high],
            "gpu_hours_range": [round(stage1_wall_min_low * 8 / 60, 2), round(stage1_wall_min_high * 8 / 60, 2)],
        },
        "stage2_dev100": {
            "rollouts": g1_rollouts,
            "planned_posttest_attempts": planned_posttest_attempts,
            "pure_wall_hours_range": [round(g1_low_h, 2), round(g1_high_h, 2)],
            "wall_hours_with_15pct_buffer": [round(total_low_h, 2), round(total_high_h, 2)],
            "gpu_hours_pure_range": [round(g1_low_h * 8, 1), round(g1_high_h * 8, 1)],
            "gpu_hours_with_15pct_buffer": [round(total_low_h * 8, 1), round(total_high_h * 8, 1)],
        },
        "disk_budget": {
            "qwen38_27b_weights_gib": 51.75,
            "qwen38_27b_exact_shard_bytes": 55563006776,
            "transcripts_and_logs_mib_range": est_transcript_mib,
            "data_quota_note": (
                "Qwen3.8-27B is planned for /dev/shm/zhujie_a_group/weights/Qwen3.8-27B "
                "(~51.75 GiB, volatile across reboot; does not consume /data quota). "
                "Transcripts (125-188 MiB) fit safely under /data once quota is verified."
            ),
        },
        "vram_footprints": MODEL_VRAM_FOOTPRINT_GIB,
    }


if __name__ == "__main__":
    print(json.dumps(estimate_t076_budget(), indent=2, ensure_ascii=False))
