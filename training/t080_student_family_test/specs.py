"""T-080 frozen specifications, counts, batching plan, disk & wall-clock budgets.

Reuses locked student specs (Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct) and teacher specs
(A7=CS-BSP-27B-SFT, A4=Eduardo-27B, A1=Qwen3.6-27B) from T-075 v11, and Test-500 deduplicated
union counts (499 = 493 intersection + 6 selfbuilt-only; 1,489 selfbuilt + 493 author = 1,982)
from T-056.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping, Sequence

from training.t056_test500.dataset_500 import (
    EXPECTED_AUTHOR_DEDUP_COUNT,
    EXPECTED_AUTHOR_ONLY_COUNT,
    EXPECTED_AUTHOR_ROWS,
    EXPECTED_INTERSECTION_COUNT,
    EXPECTED_POSTTEST_ITEMS,
    EXPECTED_SELFBUILT_COUNT,
    EXPECTED_SELFBUILT_ONLY_COUNT,
    EXPECTED_SELFBUILT_VARIANTS,
    EXPECTED_UNION_COUNT,
)
from training.t070_csbsp_supplement.arm_configs import (
    LOCKED_AUTHOR_STUDENT_PROMPT_SHA256,
    LOCKED_AUTHOR_TEACHER_PROMPT_SHA256,
    load_author_student_prompt_template,
    sha256_canonical_json,
)
from training.t075_student_family.specs import (
    LLAMA_REFERENCE_MAX_MODEL_LEN,
    LOCKED_GRADING_PACKAGES,
    POSTTEST_CHUNK_N,
    POSTTEST_K_SAMPLES,
    PRETEST_K_SAMPLES,
    PRO5000_BASE,
    STAGE1_SMOKE_N_PROBLEMS,
    STAGE1_SMOKE_SLOTS_PER_PROBLEM,
    STUDENT_CONTEXT_DEVIATION_NOTE,
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_MAX_MODEL_LEN,
    STUDENT_POSTTEST_MAX_TOKENS,
    STUDENT_POSTTEST_TEMP,
    STUDENT_PRETEST_MAX_TOKENS,
    STUDENT_PRETEST_TEMP,
    T075_SHM_STUDENT_ROOT,
    StudentFamilySpec,
    TeacherArmSpec,
    build_interleaved_dialogue_schedule,
    build_student_family_specs,
    build_teacher_arm_specs,
    select_deterministic_smoke_problem_ids,
)

T080_TASK_ID = "T-080"
T080_CARD_VERSION = 1
T080_SHM_WORK_ROOT = "/dev/shm/zhujie_a_group/t080_work"
T080_ARCHIVE_ROOT = f"{PRO5000_BASE}/runs/t080_student_family_test_v1"
T080_RUN_ROOT = T080_SHM_WORK_ROOT
T080_SHM_STUDENT_ROOT = T075_SHM_STUDENT_ROOT  # reuse verified T-075 student weights in /dev/shm (read-only)

DATASET_VERSION_DEV100_YELLOW = "dev100_t051_v1"
DATASET_VERSION_TEST500_RED = "test500_t056_union_v1"
SPLIT_ZONE_YELLOW = "dev100_yellow"
SPLIT_ZONE_RED = "test500_red"

TEST_SLOTS_PER_PROBLEM = 4
TEACHER_ORDER: tuple[str, ...] = ("A7", "A4", "A1")
SAME_BATCH_TEACHERS: tuple[str, ...] = ("A7", "A4")
SEPARATE_BATCH_TEACHERS: tuple[str, ...] = ("A1",)
STUDENT_ORDER: tuple[str, ...] = ("mistral_7b_v03", "qwen25_7b")

LOCKED_JUDGE_SPEC: dict[str, Any] = {
    "model_id": "Qwen/Qwen4-35B-A3B",
    "weight_path": f"{PRO5000_BASE}/weights/Qwen4-35B-A3B",
    "dtype": "bfloat16",
    "tp": 2,
    "max_model_len": 32768,
    "gate_votes": 3,
    "gate_batch_n": True,
    "agnes_concurrency": 0,
}

# Frozen exact counts for T-080 full test (Card Section 1)
FULL_TEST_COUNTS: dict[str, int] = {
    "union_problems": EXPECTED_UNION_COUNT,                 # 499
    "intersection_problems": EXPECTED_INTERSECTION_COUNT,   # 493
    "selfbuilt_only_problems": EXPECTED_SELFBUILT_ONLY_COUNT,  # 6
    "author_only_problems": EXPECTED_AUTHOR_ONLY_COUNT,     # 0
    "selfbuilt_variants": EXPECTED_SELFBUILT_VARIANTS,      # 1,489
    "author_dedup_variants": EXPECTED_AUTHOR_DEDUP_COUNT,   # 493
    "author_raw_rows": EXPECTED_AUTHOR_ROWS,                # 494
    "pretest_items_per_student": EXPECTED_POSTTEST_ITEMS,   # 1,982
    "pretest_attempts_per_student": EXPECTED_POSTTEST_ITEMS * PRETEST_K_SAMPLES,        # 31,712
    "pretest_attempts_both_students": 2 * EXPECTED_POSTTEST_ITEMS * PRETEST_K_SAMPLES,  # 63,424
    "classrooms_per_cell": EXPECTED_UNION_COUNT * TEST_SLOTS_PER_PROBLEM,               # 1,996
    "classrooms_per_student": EXPECTED_UNION_COUNT * TEST_SLOTS_PER_PROBLEM * 3,        # 5,988
    "classrooms_both_students": 2 * EXPECTED_UNION_COUNT * TEST_SLOTS_PER_PROBLEM * 3,  # 11,976
    "selfbuilt_posttest_per_cell": EXPECTED_SELFBUILT_VARIANTS * TEST_SLOTS_PER_PROBLEM * POSTTEST_K_SAMPLES,      # 95,296
    "author_posttest_per_cell": EXPECTED_AUTHOR_DEDUP_COUNT * TEST_SLOTS_PER_PROBLEM * POSTTEST_K_SAMPLES,         # 31,552
    "posttest_attempts_per_cell": EXPECTED_POSTTEST_ITEMS * TEST_SLOTS_PER_PROBLEM * POSTTEST_K_SAMPLES,           # 126,848
    "selfbuilt_posttest_per_student": EXPECTED_SELFBUILT_VARIANTS * TEST_SLOTS_PER_PROBLEM * POSTTEST_K_SAMPLES * 3,  # 285,888
    "selfbuilt_posttest_both_students": 2 * EXPECTED_SELFBUILT_VARIANTS * TEST_SLOTS_PER_PROBLEM * POSTTEST_K_SAMPLES * 3,  # 571,776
    "author_posttest_per_student": EXPECTED_AUTHOR_DEDUP_COUNT * TEST_SLOTS_PER_PROBLEM * POSTTEST_K_SAMPLES * 3,  # 94,656
    "author_posttest_both_students": 2 * EXPECTED_AUTHOR_DEDUP_COUNT * TEST_SLOTS_PER_PROBLEM * POSTTEST_K_SAMPLES * 3,  # 189,312
    "posttest_attempts_per_student": EXPECTED_POSTTEST_ITEMS * TEST_SLOTS_PER_PROBLEM * POSTTEST_K_SAMPLES * 3,    # 380,544
    "posttest_attempts_both_students": 2 * EXPECTED_POSTTEST_ITEMS * TEST_SLOTS_PER_PROBLEM * POSTTEST_K_SAMPLES * 3,  # 761,088
}


def grading_version_hash() -> str:
    """Canonical SHA-256 binding grading packages and Qwen4 judge spec."""
    return sha256_canonical_json(
        {
            "grading_packages": dict(LOCKED_GRADING_PACKAGES),
            "judge": {
                "model_id": LOCKED_JUDGE_SPEC["model_id"],
                "dtype": LOCKED_JUDGE_SPEC["dtype"],
                "max_model_len": LOCKED_JUDGE_SPEC["max_model_len"],
            },
        }
    )


def build_t080_students() -> dict[str, StudentFamilySpec]:
    """Return frozen Mistral-7B-v0.3 (1st) and Qwen2.5-7B-Instruct (2nd) specs."""
    specs = build_student_family_specs()
    assert tuple(specs.keys()) == STUDENT_ORDER
    return specs


def build_t080_teachers() -> dict[str, TeacherArmSpec]:
    """Return frozen A7, A4, A1 teacher specs (no GRPO)."""
    teachers = build_teacher_arm_specs(include_optional_grpo=False)
    return {k: teachers[k] for k in TEACHER_ORDER}


def build_t080_batching_plan() -> list[dict[str, Any]]:
    """Return the resumable 6-wave execution plan (per student: Pretest -> Batch A7+A4 -> Batch A1)."""
    waves: list[dict[str, Any]] = []
    for stu in STUDENT_ORDER:
        waves.extend(
            [
                {
                    "wave_id": f"{stu}_wave1_pretest",
                    "student_slug": stu,
                    "phase": "pretest",
                    "teachers": [],
                    "batch_tag": f"t080_{stu}_pretest",
                    "items": FULL_TEST_COUNTS["pretest_items_per_student"],
                    "attempts": FULL_TEST_COUNTS["pretest_attempts_per_student"],
                    "gpu_layout": "4x student (GPU 0-3, TP=1, bf16) + 2x Qwen4 (GPU 4-7, TP=2 each)",
                    "checkpoint_file": f"{T080_RUN_ROOT}/stage2_test/{stu}/pretest/pretest_ckpt.jsonl",
                    "estimated_wall_hours": [0.6, 1.0],
                },
                {
                    "wave_id": f"{stu}_wave2_batch_a7_a4",
                    "student_slug": stu,
                    "phase": "classroom_posttest",
                    "teachers": list(SAME_BATCH_TEACHERS),
                    "interleaved_by_problem": True,
                    "batch_tag": f"t080_{stu}_batch_a7_a4",
                    "classrooms": FULL_TEST_COUNTS["classrooms_per_cell"] * 2,  # 3,992
                    "posttest_attempts": FULL_TEST_COUNTS["posttest_attempts_per_cell"] * 2,  # 253,696
                    "gpu_layout": (
                        "A7 (GPU 0-1, TP=2) + A4 (GPU 2-3, TP=2) "
                        "+ Qwen4 (GPU 4-5, TP=2) + 2x student (GPU 6-7, TP=1 each)"
                    ),
                    "checkpoint_file": f"{T080_RUN_ROOT}/stage2_test/{stu}/batch_a7_a4/dialogues.jsonl",
                    "estimated_wall_hours": [9.5, 13.5],
                },
                {
                    "wave_id": f"{stu}_wave3_batch_a1",
                    "student_slug": stu,
                    "phase": "classroom_posttest",
                    "teachers": list(SEPARATE_BATCH_TEACHERS),
                    "interleaved_by_problem": False,
                    "batch_tag": f"t080_{stu}_batch_a1",
                    "classrooms": FULL_TEST_COUNTS["classrooms_per_cell"],  # 1,996
                    "posttest_attempts": FULL_TEST_COUNTS["posttest_attempts_per_cell"],  # 126,848
                    "gpu_layout": (
                        "2x A1 (GPU 0-1 & GPU 2-3, TP=2 each) "
                        "+ Qwen4 (GPU 4-5, TP=2) + 2x student (GPU 6-7, TP=1 each)"
                    ),
                    "checkpoint_file": f"{T080_RUN_ROOT}/stage2_test/{stu}/batch_a1/dialogues.jsonl",
                    "estimated_wall_hours": [5.0, 7.0],
                },
            ]
        )
    return waves


def estimate_t080_resources() -> dict[str, Any]:
    """Compute Stage 1 & Stage 2 compute, call volume, wall-clock, and disk budgets.

    Grounded in T-056 (Llama-3.1-8B full test: 5,988 classrooms in ~9.5-10h, 762,753 calls)
    and T-075 Dev-100 (Mistral + Qwen2.5: 2,400 classrooms in ~5-7h; 11,976 / 2,400 = 4.99x).
    Conservative full-run wall-clock range: 30.2 - 43.0 hours (8x Pro 5000, bf16, Agnes 0),
    to be calibrated by Stage 1 per-component throughput.
    """
    waves = build_t080_batching_plan()
    wall_low = round(sum(w["estimated_wall_hours"][0] for w in waves), 2)
    wall_high = round(sum(w["estimated_wall_hours"][1] for w in waves), 2)

    # Estimated JSONL transcript + per-variant metadata size:
    # ~35-55 KiB per classroom record (dialogue + 4 variants metadata + gate votes),
    # 11,976 classrooms -> ~420 - 660 MiB; plus pretest JSONLs (~25 MiB) + logs (~40 MiB) -> ~0.75 GiB (< 1.0 GiB).
    # Well under the 3 GiB transcript warning threshold (Workers Guide #20) and well within /data quota.
    return {
        "counts": dict(FULL_TEST_COUNTS),
        "stage1_smoke": {
            "zone": SPLIT_ZONE_YELLOW,
            "dataset_version": DATASET_VERSION_DEV100_YELLOW,
            "problems": STAGE1_SMOKE_N_PROBLEMS,
            "students": len(STUDENT_ORDER),
            "teachers": len(TEACHER_ORDER),
            "slots_per_problem": STAGE1_SMOKE_SLOTS_PER_PROBLEM,
            "total_classrooms": STAGE1_SMOKE_N_PROBLEMS * len(STUDENT_ORDER) * len(TEACHER_ORDER) * STAGE1_SMOKE_SLOTS_PER_PROBLEM,  # 18
            "estimated_wall_minutes_8gpu": [20, 30],
            "estimated_disk_mib": 15.0,
        },
        "stage2_full_test": {
            "zone": SPLIT_ZONE_RED,
            "dataset_version": DATASET_VERSION_TEST500_RED,
            "gpu_count_max": 8,
            "dtype": "bfloat16",
            "agnes_concurrency": 0,
            "estimated_wall_hours_8gpu": [wall_low, wall_high],
            "estimated_gpu_hours": [round(wall_low * 8, 1), round(wall_high * 8, 1)],
            "gate_votes_total": FULL_TEST_COUNTS["classrooms_both_students"] * 2 * 3,  # 71,856
            "waves": waves,
        },
        "disk_budget": {
            "run_root": T080_RUN_ROOT,
            "student_weights_location": T080_SHM_STUDENT_ROOT,
            "student_weights_gib_in_shm": 27.69,  # 13.50 Mistral + 14.19 Qwen2.5 (already in /dev/shm if not rebooted; 0 GiB on /data)
            "student_weights_gib_on_data": 0.0,
            "a7_merged_location": "/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged",
            "a7_merged_gib_in_shm": 51.0,
            "estimated_t080_data_artifacts_mib": {
                "stage1_smoke": 15.0,
                "stage2_pretest_jsonl": 25.0,
                "stage2_transcripts_and_posttest_jsonl": 660.0,
                "stage2_summaries_and_logs": 60.0,
                "total_mib": 760.0,
                "total_gib": 0.74,
            },
            "archive_root": T080_ARCHIVE_ROOT,
            "shm_min_free_gib": 20.0,
            "shm_extra_if_a7_remerge_gib": 51.0,
            "data_fs_floor_gib": 15.0,
            "data_personal_quota_floor_gib": 2.0,
            "workers_guide_transcript_warn_gib": 3.0,
            "exceeds_3gib_warn": False,
            "pro5000_live_quota_verified": False,
            "pro5000_live_quota_note": "未核实（阶段 0 未连接 Pro 5000；参考资源账本 12-17 快照余量约 32G，阶段 1 启动前须实机核验）",
        },
        "context_length_deviation": {
            "student_max_model_len": STUDENT_MAX_MODEL_LEN,
            "llama_reference_max_model_len": LLAMA_REFERENCE_MAX_MODEL_LEN,
            "note": STUDENT_CONTEXT_DEVIATION_NOTE,
        },
    }


def export_t080_locked_manifest(template_hashes: Mapping[str, str]) -> dict[str, Any]:
    """Export the frozen T-080 configuration manifest and its canonical SHA-256."""
    _, stu_sha = load_author_student_prompt_template()
    if stu_sha != LOCKED_AUTHOR_STUDENT_PROMPT_SHA256:
        raise AssertionError(f"Author student prompt SHA mismatch: {stu_sha}")

    students = build_t080_students()
    teachers = build_t080_teachers()
    manifest: dict[str, Any] = {
        "task_id": T080_TASK_ID,
        "card_version": T080_CARD_VERSION,
        "run_root": T080_RUN_ROOT,
        "dataset_versions": {
            "stage1_smoke": DATASET_VERSION_DEV100_YELLOW,
            "stage2_test": DATASET_VERSION_TEST500_RED,
        },
        "student_order": list(STUDENT_ORDER),
        "teacher_order": list(TEACHER_ORDER),
        "same_batch_teachers": list(SAME_BATCH_TEACHERS),
        "separate_batch_teachers": list(SEPARATE_BATCH_TEACHERS),
        "counts": dict(FULL_TEST_COUNTS),
        "author_teacher_prompt_sha256": LOCKED_AUTHOR_TEACHER_PROMPT_SHA256,
        "author_student_prompt_sha256": LOCKED_AUTHOR_STUDENT_PROMPT_SHA256,
        "grading_packages": dict(LOCKED_GRADING_PACKAGES),
        "grading_version_hash": grading_version_hash(),
        "judge": dict(LOCKED_JUDGE_SPEC),
        "students": {
            slug: {
                **asdict(spec),
                "sampling_config_hash": spec.sampling_config_hash(),
                "template_config_hash": str(template_hashes[slug]),
                "weight_manifest_hash": spec.weight_manifest_hash(),
            }
            for slug, spec in students.items()
        },
        "teachers": {
            tid: {
                **asdict(spec),
                "config_hash": spec.config_hash(),
            }
            for tid, spec in teachers.items()
        },
        "eval_rules": {
            "selfbuilt_primary_metric": "g_over_w_via_simple_reward",
            "author_primary_metric": "raw_g",
            "author_supplementary_metric": "norm_g_via_simple_reward",
            "apply_gate_or_length_penalty_at_eval": False,
            "gate_filters_samples": False,
            "omit_teacher_turns_in_posttest": True,
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 42,
            "tech_failure_stop_rate": 0.01,
        },
        "resources": estimate_t080_resources(),
    }
    manifest["config_sha256"] = sha256_canonical_json(manifest)
    return manifest
