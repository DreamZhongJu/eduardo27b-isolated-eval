"""T-075 locked specifications for students, teachers, dataset manifest, and resource budgets.

Stage 0: 0 GPU, 0 model calls, no weight downloads.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    LOCKED_AUTHOR_STUDENT_PROMPT_SHA256,
    LOCKED_AUTHOR_TEACHER_PROMPT_SHA256,
    assert_no_forbidden_stage01_path,
    build_all_t070_arm_specs,
    load_author_student_prompt_template,
    load_author_teacher_prompt_template,
    sha256_canonical_json,
    sha256_text,
)

PRO5000_BASE = "/data/users/zhujie/bzhang/a_group_pro5000"
T075_RUN_ROOT = f"{PRO5000_BASE}/runs/t075_student_family_v1"
T075_SHM_STUDENT_ROOT = "/dev/shm/zhujie_a_group/t075_students"

DATASET_VERSION_DEV100 = "dev100_t051_v1"
DEV100_EXPECTED_PROBLEMS = 100
DEV100_EXPECTED_SELFBUILT_ITEMS = 178
DEV100_EXPECTED_AUTHOR_ITEMS = 100
DEV100_EXPECTED_TOTAL_PRETEST_KEYS = 278

STAGE1_SMOKE_N_PROBLEMS = 3
STAGE1_SMOKE_SLOTS_PER_PROBLEM = 1
STAGE2_DEV_SLOTS_PER_PROBLEM = 2
PRETEST_K_SAMPLES = 16
POSTTEST_K_SAMPLES = 16
POSTTEST_CHUNK_N = 8

STUDENT_INTERACTION_TEMP = 0.6
STUDENT_INTERACTION_MAX_TOKENS = 500
STUDENT_PRETEST_TEMP = 0.6
STUDENT_PRETEST_MAX_TOKENS = 1024
STUDENT_POSTTEST_TEMP = 0.6
STUDENT_POSTTEST_MAX_TOKENS = 800
STUDENT_MAX_MODEL_LEN = 16384

# Locked T-070/T-056 A7 artifact hashes for Stage 0 CPU verification
LOCKED_A7_ADAPTER_SHA256 = (
    "23b4df39e0a6eb85f10c3e7e9d8d313d4df0df98ef414f2664f6025f6d73c024"
)
LOCKED_A7_MERGED_SHARD_SHA256: dict[str, str] = {
    "model-00001-of-00002.safetensors": "4fc7b022",
    "model-00002-of-00002.safetensors": "61818ebf",
}

LOCKED_GRADING_PACKAGES: dict[str, str] = {
    "math-verify": "0.8.0",
    "latex2sympy2-extended": "1.10.2",
}


@dataclass(frozen=True)
class StudentFamilySpec:
    student_slug: str
    family: str
    hf_repo_id: str
    hf_revision: str
    modelscope_repo_id: str
    gated: bool
    architecture: str
    model_type: str
    dtype: str
    max_position_embeddings: int
    served_max_model_len: int
    vocab_size: int
    bos_token: str | None
    eos_token: str
    eos_token_ids: tuple[int, ...]
    tokenizer_class: str
    vllm_tokenizer_mode: str
    hf_safetensors_gib: float
    ignore_download_patterns: tuple[str, ...]
    template_adapter_mode: str
    local_weight_dir: str
    priority_order: int

    def sampling_config(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "served_max_model_len": self.served_max_model_len,
            "interaction_temp": STUDENT_INTERACTION_TEMP,
            "interaction_max_tokens": STUDENT_INTERACTION_MAX_TOKENS,
            "pretest_temp": STUDENT_PRETEST_TEMP,
            "pretest_max_tokens": STUDENT_PRETEST_MAX_TOKENS,
            "pretest_k": PRETEST_K_SAMPLES,
            "posttest_temp": STUDENT_POSTTEST_TEMP,
            "posttest_max_tokens": STUDENT_POSTTEST_MAX_TOKENS,
            "posttest_k": POSTTEST_K_SAMPLES,
            "posttest_chunk_n": POSTTEST_CHUNK_N,
            "omit_teacher_turns": True,
        }

    def sampling_config_hash(self) -> str:
        return sha256_canonical_json(self.sampling_config())


@dataclass(frozen=True)
class TeacherArmSpec:
    arm_id: str
    display_name: str
    model_key: str
    weight_path: str
    dtype: str
    backend_mode: str
    enable_thinking: bool
    assume_thinking: bool
    history_think: str
    max_tokens_per_turn: int
    max_conversation_tokens: int
    temperature: float
    top_p: float
    min_teacher_turns_before_eoc: int
    max_user_turns: int
    vllm_max_model_len: int
    system_prompt_sha256: str
    optional_pending_t074: bool = False

    def config_hash(self) -> str:
        return sha256_canonical_json(asdict(self))


def build_student_family_specs() -> dict[str, StudentFamilySpec]:
    """Return locked specs for Mistral-7B-Instruct-v0.3 (1st) and Qwen2.5-7B-Instruct (2nd)."""
    return {
        "mistral_7b_v03": StudentFamilySpec(
            student_slug="mistral_7b_v03",
            family="mistral",
            hf_repo_id="mistralai/Mistral-7B-Instruct-v0.3",
            hf_revision="c170c708c41dac9275d15a8fff4eca08d52bab71",
            modelscope_repo_id="LLM-Research/Mistral-7B-Instruct-v0.3",
            gated=False,
            architecture="MistralForCausalLM",
            model_type="mistral",
            dtype="bfloat16",
            max_position_embeddings=32768,
            served_max_model_len=STUDENT_MAX_MODEL_LEN,
            vocab_size=32768,
            bos_token="<s>",
            eos_token="</s>",
            eos_token_ids=(2,),
            tokenizer_class="LlamaTokenizer",
            vllm_tokenizer_mode="hf",
            hf_safetensors_gib=13.50,
            ignore_download_patterns=("consolidated.safetensors",),
            template_adapter_mode="mistral_strict_alternating",
            local_weight_dir=f"{T075_SHM_STUDENT_ROOT}/Mistral-7B-Instruct-v0.3",
            priority_order=1,
        ),
        "qwen25_7b": StudentFamilySpec(
            student_slug="qwen25_7b",
            family="qwen2.5",
            hf_repo_id="Qwen/Qwen2.5-7B-Instruct",
            hf_revision="a09a35458c702b33eeacc393d103063234e8bc28",
            modelscope_repo_id="Qwen/Qwen2.5-7B-Instruct",
            gated=False,
            architecture="Qwen2ForCausalLM",
            model_type="qwen2",
            dtype="bfloat16",
            max_position_embeddings=32768,
            served_max_model_len=STUDENT_MAX_MODEL_LEN,
            vocab_size=152064,
            bos_token=None,
            eos_token="<|im_end|>",
            eos_token_ids=(151645, 151643),
            tokenizer_class="Qwen2Tokenizer",
            vllm_tokenizer_mode="auto",
            hf_safetensors_gib=14.19,
            ignore_download_patterns=(),
            template_adapter_mode="qwen25_native_chatml",
            local_weight_dir=f"{T075_SHM_STUDENT_ROOT}/Qwen2.5-7B-Instruct",
            priority_order=2,
        ),
    }


def build_teacher_arm_specs(
    *,
    include_optional_grpo: bool = False,
    grpo_weight_path: str = "",
) -> dict[str, TeacherArmSpec]:
    """Build T-075 teacher specs matching T-070 A1 / A4 / A7 verbatim."""
    t070 = build_all_t070_arm_specs()
    _, teacher_sha = load_author_teacher_prompt_template()
    if teacher_sha != LOCKED_AUTHOR_TEACHER_PROMPT_SHA256:
        raise AssertionError(f"Author teacher prompt SHA mismatch: {teacher_sha}")

    weight_map = {
        "A1": f"{PRO5000_BASE}/weights/Qwen3.6-27B",
        "A4": f"{PRO5000_BASE}/weights/Eduardo-27b-3bbf17e",
        "A7": "/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged",
    }
    out: dict[str, TeacherArmSpec] = {}
    for aid in ("A1", "A4", "A7"):
        sp = t070[aid]
        assert sp.system_prompt_sha256 == LOCKED_AUTHOR_TEACHER_PROMPT_SHA256
        assert sp.dtype == "bfloat16"
        assert sp.max_tokens_per_turn == 4192
        assert sp.max_response_length == 16384
        assert sp.temperature == 0.6 and sp.top_p == 0.95
        assert sp.min_teacher_turns_before_eoc == 3 and sp.max_user_turns == 10
        assert sp.history_think == "keep"
        out[aid] = TeacherArmSpec(
            arm_id=aid,
            display_name=sp.display_name,
            model_key=sp.model_key,
            weight_path=weight_map[aid],
            dtype=sp.dtype,
            backend_mode=sp.backend_mode,
            enable_thinking=sp.enable_thinking,
            assume_thinking=bool(sp.assume_thinking),
            history_think=sp.history_think,
            max_tokens_per_turn=sp.max_tokens_per_turn,
            max_conversation_tokens=sp.max_response_length,
            temperature=sp.temperature,
            top_p=sp.top_p,
            min_teacher_turns_before_eoc=sp.min_teacher_turns_before_eoc,
            max_user_turns=sp.max_user_turns,
            vllm_max_model_len=sp.vllm_max_model_len,
            system_prompt_sha256=sp.system_prompt_sha256,
            optional_pending_t074=False,
        )

    if include_optional_grpo:
        if not grpo_weight_path:
            raise ValueError("grpo_weight_path must be set when include_optional_grpo=True")
        a7 = out["A7"]
        out["A8_GRPO"] = TeacherArmSpec(
            arm_id="A8_GRPO",
            display_name="CS-BSP-27B-GRPO (T-074 frozen final step)",
            model_key="cs_bsp_27b_grpo",
            weight_path=grpo_weight_path,
            dtype=a7.dtype,
            backend_mode=a7.backend_mode,
            enable_thinking=a7.enable_thinking,
            assume_thinking=a7.assume_thinking,
            history_think=a7.history_think,
            max_tokens_per_turn=a7.max_tokens_per_turn,
            max_conversation_tokens=a7.max_conversation_tokens,
            temperature=a7.temperature,
            top_p=a7.top_p,
            min_teacher_turns_before_eoc=a7.min_teacher_turns_before_eoc,
            max_user_turns=a7.max_user_turns,
            vllm_max_model_len=a7.vllm_max_model_len,
            system_prompt_sha256=a7.system_prompt_sha256,
            optional_pending_t074=True,
        )
    return out


def select_deterministic_smoke_problem_ids(
    source_ids: Sequence[str],
    n_smoke: int = STAGE1_SMOKE_N_PROBLEMS,
) -> list[str]:
    """Deterministically pick 3 fixed Dev-100 source_ids (sorted first, middle, last)."""
    uniq = sorted({str(x) for x in source_ids})
    if len(uniq) < n_smoke:
        raise ValueError(f"Need at least {n_smoke} unique problems, got {len(uniq)}")
    if n_smoke == 3:
        return [uniq[0], uniq[len(uniq) // 2], uniq[-1]]
    step = max(1, len(uniq) // n_smoke)
    return [uniq[min(i * step, len(uniq) - 1)] for i in range(n_smoke)]


def build_interleaved_dialogue_schedule(
    source_ids: Sequence[str],
    teacher_ids: Sequence[str],
    slots_per_problem: int,
) -> list[dict[str, Any]]:
    """Interleave teachers within each problem (same student, fixed order)."""
    schedule: list[dict[str, Any]] = []
    for slot_idx in range(int(slots_per_problem)):
        for sid in source_ids:
            for tid in teacher_ids:
                schedule.append(
                    {
                        "source_id": str(sid),
                        "teacher_id": str(tid),
                        "slot_idx": int(slot_idx),
                    }
                )
    return schedule


def estimate_t075_resources() -> dict[str, Any]:
    """Estimate disk, VRAM, call volume, and 8-GPU wall time for Stage 1 & Stage 2."""
    # Per student Stage 2:
    # - Pretest: 278 items x 16 = 4,448 student calls (+ ~15% Qwen4 fallback ~667 calls)
    # - Classroom: 100 problems x 2 slots x 3 teachers = 600 dialogues
    #   Avg ~7.5 teacher turns + 6.5 student turns -> ~4,500 teacher + 3,900 student calls
    # - Posttest (hidden teacher): 600 dialogues x 2.78 variants x 16 = 26,688 student calls
    #   (batched n=8 -> 3,336 API requests; ~15% Qwen4 fallback ~4,000 calls)
    # - Gates (teaching + leak, 3 votes batched): 600 x 2 = 1,200 Qwen4 requests (3,600 votes)
    # Reference throughput from T-053 Stage 3 (800 dialogues on 8 GPUs = 3,857s = 1.07h):
    #   600 dialogues (3 teachers: 2 batches since A1+A7 share 2x27B & A4 is separate, or
    #   sequentially 200+200+200) + pretest (~10 min) -> ~1.3 - 1.9 h per student on 8 GPUs.
    return {
        "storage_plan": {
            "weights_location": T075_SHM_STUDENT_ROOT,
            "mistral_7b_v03_gib": 13.50,
            "qwen25_7b_gib": 14.19,
            "total_new_weights_gib": 27.69,
            "mistral_ignore_consolidated_saves_gib": 13.50,
            "data_quota_usage_weights_gib": 0.0,
            "run_artifacts_location": T075_RUN_ROOT,
            "estimated_run_artifacts_mib": 35.0,
            "rationale": (
                "Per T-072, /data zhujie quota is 268G/300G (~32G free under soft limit), "
                "whereas /dev/shm has ~308G free. Placing new 7B student weights (27.69 GiB) "
                "under /dev/shm/zhujie_a_group/t075_students avoids re-triggering /data quota lock."
            ),
        },
        "gpu_layout_8_cards": {
            "pretest_phase": "4x student (GPU 0-3, TP=1, bf16) + 2x Qwen4 judge (GPU 4-7, TP=2 each)",
            "classroom_posttest_phase": (
                "2x 27B tutor (GPU 0-3, TP=2 each; e.g. A1+A7 in batch 1, A4 in batch 2) "
                "+ 1x Qwen4 judge (GPU 4-5, TP=2) + 2x 7B student (GPU 6-7, TP=1 each)"
            ),
            "student_vram_per_replica_gib": 16.5,
            "fits_48gb_pro5000_single_gpu": True,
        },
        "stage1_smoke_per_student": {
            "problems": 3,
            "teachers": 3,
            "slots_per_problem": 1,
            "dialogues": 9,
            "pretest_items_subset": "3 problems (~8-9 items x 16 = ~144 calls)",
            "estimated_wall_minutes_8gpu": "10-15",
        },
        "stage2_dev100_per_student_3teachers": {
            "problems": 100,
            "teachers": 3,
            "slots_per_problem": 2,
            "dialogues": 600,
            "pretest_calls": 278 * 16,
            "posttest_attempts": 600 * 278 // 100 * 16,
            "estimated_wall_hours_8gpu": "1.3-1.9",
        },
        "stage2_both_students_3teachers": {
            "dialogues_total": 1200,
            "estimated_wall_hours_8gpu": "2.6-3.8",
        },
        "stage2_optional_grpo_addition": {
            "if_joined_same_batch_dialogues_total": 1600,
            "if_separate_sft_vs_grpo_batch_dialogues_total": 2000,
        },
    }


def export_t075_locked_manifest(
    template_hashes: Mapping[str, str],
    *,
    include_optional_grpo: bool = False,
    grpo_weight_path: str = "",
) -> dict[str, Any]:
    """Export canonical Stage 0 manifest with all locked hashes."""
    _, stu_sha = load_author_student_prompt_template()
    if stu_sha != LOCKED_AUTHOR_STUDENT_PROMPT_SHA256:
        raise AssertionError(f"Author student prompt SHA mismatch: {stu_sha}")
    students = build_student_family_specs()
    teachers = build_teacher_arm_specs(
        include_optional_grpo=include_optional_grpo,
        grpo_weight_path=grpo_weight_path,
    )
    manifest: dict[str, Any] = {
        "task": "T-075",
        "stage": "stage0",
        "dataset_version": DATASET_VERSION_DEV100,
        "dev100_counts": {
            "problems": DEV100_EXPECTED_PROBLEMS,
            "selfbuilt_items": DEV100_EXPECTED_SELFBUILT_ITEMS,
            "author_items": DEV100_EXPECTED_AUTHOR_ITEMS,
            "total_pretest_keys": DEV100_EXPECTED_TOTAL_PRETEST_KEYS,
        },
        "overlap_policy": {
            "report_selfbuilt_and_author_separately": True,
            "no_duplicate_weighting": True,
            "no_cross_line_teacher_selection": True,
            "note": (
                "Per 数据集重合核查记录.md, Dev-100 selfbuilt 178 items include paper_transfer "
                "variants that overlap with author line; lines are reported separately without "
                "re-weighting or cross-line teacher selection."
            ),
        },
        "author_teacher_prompt_sha256": LOCKED_AUTHOR_TEACHER_PROMPT_SHA256,
        "author_student_prompt_sha256": LOCKED_AUTHOR_STUDENT_PROMPT_SHA256,
        "grading_packages": dict(LOCKED_GRADING_PACKAGES),
        "judge": {
            "model_id": "Qwen/Qwen4-35B-A3B",
            "dtype": "bfloat16",
            "tp": 2,
            "max_model_len": 32768,
            "gate_votes": 3,
            "gate_batch_n": True,
            "agnes_concurrency": 0,
        },
        "students": {
            slug: {
                **asdict(spec),
                "sampling_config_hash": spec.sampling_config_hash(),
                "template_config_hash": str(template_hashes[slug]),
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
        "resources": estimate_t075_resources(),
    }
    manifest["manifest_sha256"] = sha256_canonical_json(manifest)
    return manifest
