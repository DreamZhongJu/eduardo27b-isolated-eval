"""T-075 locked specifications for students, teachers, dataset manifest, and resource budgets (Card v2).

Includes:
  - Per-shard HF LFS SHA-256 + config/tokenizer SHA-256 locking for Mistral-7B-v0.3 (3 shards)
    and Qwen2.5-7B-Instruct (4 shards).
  - Mistral gated status explicitly recorded as "未核实" (ModelScope download unaffected).
  - Explicit context-length deviation note: 16384 vs Llama locked 12288.
  - Stage 2 updated to 4 segments per problem per teacher (1,200/student, 2,400 total;
    GRPO same batch 1,600/student; separate batch +800/student), aligned with design_check.py.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from training.t056_test500.weights_lock import (
    LOCKED_ADAPTER_SHA256 as LOCKED_A7_ADAPTER_SHA256,
    LOCKED_MERGED_SHARDS as LOCKED_A7_MERGED_SHARD_SHA256,
)
from training.t070_csbsp_supplement.arm_configs import (
    LOCKED_AUTHOR_STUDENT_PROMPT_SHA256,
    LOCKED_AUTHOR_TEACHER_PROMPT_SHA256,
    build_all_t070_arm_specs,
    load_author_student_prompt_template,
    load_author_teacher_prompt_template,
    sha256_canonical_json,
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
STAGE2_DEV_SLOTS_PER_PROBLEM = 4  # Card v2 (12-17 user): 4 segments per problem per teacher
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
LLAMA_REFERENCE_MAX_MODEL_LEN = 12288

STUDENT_CONTEXT_DEVIATION_NOTE = (
    "New students use served max_model_len=16384 vs Llama-3.1-8B locked 12288 "
    "(t056_test500/fair_config.py:49). Rationale: (1) Mistral-7B-Instruct-v0.3 has a 32,768 "
    "vocab (vs Llama 128,256), inflating math/LaTeX token counts by ~20-35%; (2) Mistral "
    "lossless adaptation prepends a ~12-token neutral opener; (3) both Mistral-7B-v0.3 and "
    "Qwen2.5-7B natively support 32,768 context and fit 48 GB Pro 5000 VRAM at 16,384; "
    "(4) per-turn generation limits remain identical to Llama (500/1024/800). Stage 1 reports "
    "max prompt tokens and >12288 / >16384 overflow counts per student with identical overflow "
    "handling across all 3 teachers."
)

LOCKED_GRADING_PACKAGES: dict[str, str] = {
    "math-verify": "0.8.0",
    "latex2sympy2-extended": "1.10.2",
}

# Machine-fetched from HuggingFace API (blobs=true) + raw revision endpoints on 2026-12-17
MISTRAL_V03_LOCKED_FILE_SHA256: dict[str, str] = {
    "model-00001-of-00003.safetensors": "ce6fb6f6f4d0183f4813cbf4ece24109da629a08d4210da46f77e1d8b0bd5c19",
    "model-00002-of-00003.safetensors": "8c0e72f148366b6a3709e002a98706a33d31aec8515090c856c95b2044f92ae0",
    "model-00003-of-00003.safetensors": "905dd405363e43d95779c1c1155a2dbfd36155914ae95dbd934e12e490cfb4ca",
    "model.safetensors.index.json": "e489ba553b87cde188d921b1a8283c2e0b9d33d635b88147d96ff0fcd6250016",
    "config.json": "affafc6478ec0fd07a32f0ca57aa2fc57743f4d17d6730f86a96ac24d1507f99",
    "generation_config.json": "b4669f1b8f4185324bd9b12a69e85a1ad2289bc48111ef739cfaaea3bba6b0a9",
    "tokenizer_config.json": "0533dec9cfe319163801b6618d0f3ec9cfa126b6288e3df5deca6e32acb09cd2",
    "tokenizer.json": "e553af6fff7d7ad76e830608b218c5c0b0822998d5a1a96099a74cd3c1cb1a49",
    "tokenizer.model": "37f00374dea48658ee8f5d0f21895b9bc55cb0103939607c8185bfd1c6ca1f89",
}

QWEN25_7B_LOCKED_FILE_SHA256: dict[str, str] = {
    "model-00001-of-00004.safetensors": "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
    "model-00002-of-00004.safetensors": "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
    "model-00003-of-00004.safetensors": "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
    "model-00004-of-00004.safetensors": "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd",
    "model.safetensors.index.json": "624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028",
    "config.json": "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c",
    "generation_config.json": "3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
}


@dataclass(frozen=True)
class StudentFamilySpec:
    student_slug: str
    family: str
    hf_repo_id: str
    hf_revision: str
    modelscope_repo_id: str
    gated_status: str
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
    locked_file_sha256: Mapping[str, str]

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

    def weight_manifest_hash(self) -> str:
        return sha256_canonical_json(dict(self.locked_file_sha256))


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
            gated_status="未核实",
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
            locked_file_sha256=dict(MISTRAL_V03_LOCKED_FILE_SHA256),
        ),
        "qwen25_7b": StudentFamilySpec(
            student_slug="qwen25_7b",
            family="qwen2.5",
            hf_repo_id="Qwen/Qwen2.5-7B-Instruct",
            hf_revision="a09a35458c702b33eeacc393d103063234e8bc28",
            modelscope_repo_id="Qwen/Qwen2.5-7B-Instruct",
            gated_status="false",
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
            locked_file_sha256=dict(QWEN25_7B_LOCKED_FILE_SHA256),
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
    slots_per_problem: int = STAGE2_DEV_SLOTS_PER_PROBLEM,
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
    """Estimate disk, VRAM, call volume, and 8-GPU wall time for Stage 1 & Stage 2 (Card v2: 4 segs/problem)."""
    return {
        "storage_plan": {
            "weights_location": T075_SHM_STUDENT_ROOT,
            "mistral_7b_v03_gib": 13.50,
            "qwen25_7b_gib": 14.19,
            "total_new_weights_gib": 27.69,
            "mistral_ignore_consolidated_saves_gib": 13.50,
            "data_quota_usage_weights_gib": 0.0,
            "run_artifacts_location": T075_RUN_ROOT,
            "estimated_run_artifacts_mib": 70.0,
        },
        "context_length_deviation": {
            "student_max_model_len": STUDENT_MAX_MODEL_LEN,
            "llama_reference_max_model_len": LLAMA_REFERENCE_MAX_MODEL_LEN,
            "note": STUDENT_CONTEXT_DEVIATION_NOTE,
        },
        "gpu_layout_8_cards": {
            "pretest_phase": "4x student (GPU 0-3, TP=1, bf16) + 2x Qwen4 judge (GPU 4-7, TP=2 each)",
            "classroom_posttest_phase": (
                "2x 27B tutor (GPU 0-3, TP=2 each; Batch 1: A1+A7, Batch 2: A4) "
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
            "slots_per_problem": STAGE2_DEV_SLOTS_PER_PROBLEM,
            "dialogues": 1200,
            "pretest_calls": 278 * 16,
            "posttest_attempts": 1200 * 278 // 100 * 16,
            "estimated_wall_hours_8gpu": "2.5-3.5",
        },
        "stage2_both_students_3teachers": {
            "dialogues_total": 2400,
            "estimated_wall_hours_8gpu": "5.0-7.0",
        },
        "stage2_optional_grpo_addition": {
            "if_joined_same_batch_per_student": 1600,
            "if_joined_same_batch_dialogues_total": 3200,
            "if_separate_sft_vs_grpo_added_per_student": 800,
            "if_separate_sft_vs_grpo_cumulative_total": 4000,
        },
    }


def export_t075_locked_manifest(
    template_hashes: Mapping[str, str],
    *,
    include_optional_grpo: bool = False,
    grpo_weight_path: str = "",
) -> dict[str, Any]:
    """Export canonical Stage 0/1 manifest with all locked hashes (Card v2)."""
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
        "card_version": 2,
        "dataset_version": DATASET_VERSION_DEV100,
        "stage2_segments_per_problem": STAGE2_DEV_SLOTS_PER_PROBLEM,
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
        "resources": estimate_t075_resources(),
    }
    manifest["manifest_sha256"] = sha256_canonical_json(manifest)
    return manifest
