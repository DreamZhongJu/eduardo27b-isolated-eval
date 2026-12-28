"""T-076 locked 4-arm (C1, C2, C3, A4) cross-backbone configuration, model revision locks, and prompt invariants.

Reuses T-070's verified prompt templates, appendices, and decoding/budget constants read-only
without modifying T-070 or any other task's code.

7-arm matrix (T-076 v1):
  - Qwen3.8-27B (Group 1, interleaved with Eduardo-27B):
      C1: Native author 21-line standard prompt (paired with A1)
      C2: Author prompt + Phase II wrap-up instruction (paired with A3)
      C3: Author prompt + full B1 protocol & Turn 2+ 4-line memory (paired with A6)
  - Official Eduardo-27B (Group 1, interleaved with C1-C3):
      A4: Official Eduardo-27B + native author 21-line standard prompt (== C1 prompt)
  - Qwen3.6-27B (Group 2, interleaved):
      A1: Native author 21-line standard prompt
      A3: Author prompt + Phase II wrap-up instruction
      A6: Author prompt + full B1 protocol & Turn 2+ 4-line memory
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Mapping, Optional

from training.t070_csbsp_supplement.arm_configs import (
    LOCKED_AUTHOR_STUDENT_PROMPT_SHA256,
    LOCKED_AUTHOR_TEACHER_PROMPT_SHA256,
    PHASE2_WRAPUP_APPENDIX,
    PRO5000_BASE,
    T070ArmSpec,
    assert_no_forbidden_stage01_path,
    load_author_student_prompt_template,
    load_author_teacher_prompt_template,
    render_system_prompt,
    sha256_canonical_json,
    sha256_text,
    build_all_t070_arm_specs,
)
from training.cs_bsp_t051.prompts_and_protocol import CS_BSP_PROTOCOL_BLOCK

# kit v9 (Inbox #15): fresh run root. The v1 root keeps 14 files from 2026-12-20 that are NOT results;
# only its already-installed isolated grading package is referenced, read-only.
T076_RUN_VERSION = "t076_cross_backbone_v9"
T076_RUN_ROOT = f"{PRO5000_BASE}/runs/{T076_RUN_VERSION}"
T076_LEGACY_RUN_DIRNAME = "t076_cross_backbone_v1"
T076_L2S_SITE_PARTS: tuple[str, ...] = (T076_LEGACY_RUN_DIRNAME, "deps_l2s154", "site")
T076_L2S_SITE = f"{PRO5000_BASE}/runs/" + "/".join(T076_L2S_SITE_PARTS)
T076_BASE_ENV_NAME = "pro5000-fast"

# Canonical 4-arm ordering (Inbox #8, 2026-12-28: single group C1, C2, C3, A4; A1/A3/A6 dropped)
T076_GROUP1_ARMS: tuple[str, ...] = ("C1", "C2", "C3", "A4")
T076_ALL_ARMS: tuple[str, ...] = T076_GROUP1_ARMS
T076_ACTIVE_MODEL_KEYS: tuple[str, ...] = ("qwen38_27b", "eduardo_27b")

# Reference prompt mapping from T-070 (read-only template source; A1/A3/A6 are NOT executed)
T076_REFERENCE_T070_PROMPT_MAP: tuple[tuple[str, str], ...] = (
    ("C1", "A1"),
    ("C2", "A3"),
    ("C3", "A6"),
)

# Only C3 may inject Turn 2+ 4-line <cs_bsp_memory>
T076_MEMORY_ARMS: frozenset[str] = frozenset({"C3"})

# Locked served-model-name per model_key (hard-checked at runtime against /v1/models)
T076_SERVED_MODEL_NAMES: dict[str, str] = {
    "qwen38_27b": "tutor-qwen38-27b",
    "eduardo_27b": "tutor-eduardo-27b",
    "student_llama8b": "student-8b",
    "qwen4_judge": "qwen4-35b-a3b",
}

# Default Pro 5000 paths (Worker Rule #25: /data is formal; Qwen3.8 placement subject to /data quota)
T076_DEFAULT_MODEL_PATHS: dict[str, str] = {
    "qwen36_27b": f"{PRO5000_BASE}/weights/Qwen3.6-27B",
    "eduardo_27b": f"{PRO5000_BASE}/weights/Eduardo-27b-3bbf17e",
    # Qwen3.8-27B requires 51.75 GiB; /data quota remaining is ~32 GiB (T-072), so /dev/shm is default fallback
    "qwen38_27b": "/dev/shm/zhujie_a_group/weights/Qwen3.8-27B",
    "qwen38_27b_data_path": f"{PRO5000_BASE}/weights/Qwen3.8-27B",
    "qwen4_judge": f"{PRO5000_BASE}/weights/Qwen4-35B-A3B",
    "student_llama8b": f"{PRO5000_BASE}/weights/Meta-Llama-3.1-8B-Instruct",
}

# Official HuggingFace revision & metadata locks verified on 2026-12-19 (metadata only, zero weight download)
QWEN38_27B_SHARD_MANIFEST: dict[str, dict[str, Any]] = {
    "model-00001-of-00018.safetensors": {"bytes": 3966730552, "lfs_sha256": "ba0ce20aae489ad196733da5064bcdf159a1fe84f53336648196e1ebb7751b1c"},
    "model-00002-of-00018.safetensors": {"bytes": 3043080328, "lfs_sha256": "06a148c01bfbe3faa14a5f184a7ff29a706f7ae1c8b2705d2058e26d17a001fb"},
    "model-00003-of-00018.safetensors": {"bytes": 2542796952, "lfs_sha256": "2e1bf62cbcd406eaa64b60d10353e1f0ef4039d0976e56f05cabe953454f9968"},
    "model-00004-of-00018.safetensors": {"bytes": 3988973152, "lfs_sha256": "511e34063187882659753c4d93f3859f93c019fd438d8813071921c81d9a3f1a"},
    "model-00005-of-00018.safetensors": {"bytes": 2099339864, "lfs_sha256": "635cb53446dc74f219740fc59e18b774f877b803b9722e289ca62575a6efa701"},
    "model-00006-of-00018.safetensors": {"bytes": 3979553696, "lfs_sha256": "0bc5214fac607f0e6cc92eec3789d4b8559410ef9fce66621ba8158e8410dae0"},
    "model-00007-of-00018.safetensors": {"bytes": 2108759344, "lfs_sha256": "80b0c49033e9a0d5762562aa12f4acdb7f54da586f3d0110f28c48d91cf07892"},
    "model-00008-of-00018.safetensors": {"bytes": 3979553696, "lfs_sha256": "7192c5b66185d3592927daabee1cc19e6f6e0ce75988ee20e824b624765fda79"},
    "model-00009-of-00018.safetensors": {"bytes": 2108759344, "lfs_sha256": "af3c48cc37af44f3db6ae0579baf019180d48d9c527caa0a1f03ff85813a56d8"},
    "model-00010-of-00018.safetensors": {"bytes": 3979553696, "lfs_sha256": "163490a76f3bea3a40855b7efc04ce6d27afaf1a34f0bbde495b9491f76457c9"},
    "model-00011-of-00018.safetensors": {"bytes": 2108759344, "lfs_sha256": "5f3ae1b948aeee39da77aec558e8236cd65fe4d7cb7686a76bb007acc563c6d8"},
    "model-00012-of-00018.safetensors": {"bytes": 3979553696, "lfs_sha256": "a3de1c7114677a8f5ac5c4892c90e8238ea5c1e2038c80e757dfc87c3902ca55"},
    "model-00013-of-00018.safetensors": {"bytes": 2108759344, "lfs_sha256": "06ab79a41f74c9c5cb734816feb0c7fc364104b227165ee7391231e1155aa02a"},
    "model-00014-of-00018.safetensors": {"bytes": 3979553696, "lfs_sha256": "4138ed94603065ba884bbcadedb04d7718bb40117e85e6f5c6fc5b9c05b7a85b"},
    "model-00015-of-00018.safetensors": {"bytes": 2108759344, "lfs_sha256": "69224e27b9de4e7dbf6fc936c6eaae08447bda3b80a6c31a871ab451173afd22"},
    "model-00016-of-00018.safetensors": {"bytes": 3979564040, "lfs_sha256": "73cb9a1089fb6155cb648609478d6633be8a5c7d9ca5a05bc8925ce8a553cefe"},
    "model-00017-of-00018.safetensors": {"bytes": 2108759344, "lfs_sha256": "beb51f01056142ac4984bd800507b0dd0fd18de57f8e9ef6ea41d1a3598983a8"},
    "model-00018-of-00018.safetensors": {"bytes": 3392197344, "lfs_sha256": "1d3479509e21494658f9b64d317f5ea8e55c4025d28c702d6c4d0b356ce8ea06"},
}

EDUARDO_27B_SHARD_MANIFEST: dict[str, dict[str, Any]] = {
    "model-00001-of-00002.safetensors": {"bytes": 49972377736},
    "model-00002-of-00002.safetensors": {"bytes": 4741230952},
}

# Per-shard bytes from the public repo listing; they sum to the 16,060,556,376 B measured on Pro 5000
# (T-076 rework 5, section 7). Shards + metadata sum to T-055's 10-file 16,069,722,669 B receipt.
STUDENT_LLAMA8B_SHARD_MANIFEST: dict[str, dict[str, Any]] = {
    "model-00001-of-00004.safetensors": {"bytes": 4976698672},
    "model-00002-of-00004.safetensors": {"bytes": 4999802720},
    "model-00003-of-00004.safetensors": {"bytes": 4915916176},
    "model-00004-of-00004.safetensors": {"bytes": 1168138808},
}

MODEL_LOCK_SPECS: dict[str, dict[str, Any]] = {
    "qwen38_27b": {
        "hf_repo": "Qwen/Qwen3.8-27B",
        "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "dtype": "bfloat16",
        "max_position_embeddings": 262144,
        "num_hidden_layers": 64,
        "hidden_size": 5120,
        "vocab_size": 248320,
        "eos_token": "<|im_end|>",
        "eos_token_id": [248046, 248044],
        "pad_token": "<|endoftext|>",
        "bos_token": None,
        "shard_count": 18,
        "total_shard_bytes": 55563006776,
        "config_sha256": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
        "tokenizer_config_sha256": "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e",
        "generation_config_sha256": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
        "chat_template_sha256": "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
        "index_sha256": "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df",
        "shards": QWEN38_27B_SHARD_MANIFEST,
        "index_total_size": 55562855904,
        "index_weight_count": 1199,
        "tokenizer_class": "Qwen2Tokenizer",
        "model_max_length": 262144,
        "meta_bytes": {
            "config.json": 4312,
            "generation_config.json": 202,
            "chat_template.jinja": 9004,
            "tokenizer_config.json": 9984,
            "tokenizer.json": 12809320,
            "vocab.json": 6722759,
            "merges.txt": 3353259,
            "model.safetensors.index.json": 112216,
        },
        # Historical owner receipt (2026-12-25); NOT recomputed by this kit.
        "owner_receipt": "2026-12-25 QWEN38_WEIGHTS_OK 18/18",
    },
    "qwen36_27b": {
        "hf_repo": "Qwen/Qwen3.6-27B",
        "revision": "1cda14dd71a3f47115850eb790f416f165da1cb5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "dtype": "bfloat16",
        "max_position_embeddings": 262144,
        "num_hidden_layers": 64,
        "hidden_size": 5120,
        "vocab_size": 248320,
        "eos_token": "<|im_end|>",
        "eos_token_id": [248046, 248044],
        "pad_token": "<|endoftext|>",
        "bos_token": None,
        "shard_count": 15,
        "total_shard_bytes": 55563006400,
        "config_sha256": "69db4eb7196bc8190813231b3018ca05d8c2e3abc7b1af19d55c157af44a9d9c",
        "tokenizer_config_sha256": "a39230de929388c748904265340616449f3bdeeb324d99385c6243d0577f98ed",
        "generation_config_sha256": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
        "chat_template_sha256": "1b8361565cc35d47551d342214cff341c0f1a9685ce529c7ce31de0ed3616248",
        "index_sha256": "a8ad2c26fb707ff8c245806315b03e3b4b74595528492423af5dae0ce39b4d9b",
    },
    "eduardo_27b": {
        "hf_repo": "eth-nlped/Eduardo-27b",
        "revision": "3bbf17e44287eadbfda1fa09bb73a1bade407ff2",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "dtype": "bfloat16",
        "max_position_embeddings": 262144,
        "num_hidden_layers": 64,
        "hidden_size": 5120,
        "vocab_size": 248320,
        "eos_token": "<|im_end|>",
        "eos_token_id": [248046, 248044],
        "pad_token": "<|endoftext|>",
        "bos_token": None,
        "shard_count": 2,
        "total_shard_bytes": 54713608688,
        "config_sha256": "ddeb906bee82e415882d04790e045a961503ac86ec08e107010dffc18cd8c83b",
        "tokenizer_config_sha256": "792fa3f0cb88b111e54ef3134c873531008c4df471d108da17903426e308aa7b",
        "generation_config_sha256": "5264f0a3e636da545410862c0076c51e2efbb3ebe18a1d129d738d7c68f7c6a6",
        "chat_template_sha256": "2fbf099c2eb9284b19cc6188139e6f8aa840a93f4f9fcc937b3b89ae9b4fa837",
        "index_sha256": "0cc3f04468ef7cbee9fae18b0080428b6aa1f5da0d8cf3b104327e6824ca198f",
        "shards": EDUARDO_27B_SHARD_MANIFEST,
        "index_total_size": 54713457120,
        "index_weight_count": 1184,
        "tokenizer_class": "Qwen2Tokenizer",
        "model_max_length": 262144,
        "meta_bytes": {
            "config.json": 3763,
            "generation_config.json": 213,
            "chat_template.jinja": 9460,
            "tokenizer_config.json": 1165,
            "tokenizer.json": 19989325,
            "model.safetensors.index.json": 111110,
        },
    },
    "student_llama8b": {
        "hf_repo": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": None,  # never locked in an earlier task: reported as no-record, never as verified
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "dtype": "bfloat16",
        "max_position_embeddings": 131072,
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "vocab_size": 128256,
        "shard_count": 4,
        "total_shard_bytes": 16060556376,
        "shards": STUDENT_LLAMA8B_SHARD_MANIFEST,
        "meta_bytes": {
            "config.json": 855,
            "generation_config.json": 184,
            "tokenizer_config.json": 55351,
            "tokenizer.json": 9085657,
            "model.safetensors.index.json": 23950,
        },
        "embedded_chat_template": True,
    },
}

# Verified native chat_template & stop-token comparison across Qwen3.6, Qwen3.8, and Eduardo-27b
TEMPLATE_SERIALIZATION_DIFF: dict[str, Any] = {
    "stop_tokens_identical": True,
    "eos_token": "<|im_end|>",
    "eos_token_id": [248046, 248044],
    "pad_token": "<|endoftext|>",
    "generation_prompt_with_thinking": "<|im_start|>assistant\\n<think>\\n",
    "differences": [
        {
            "id": "diff_1_reasoning_effort_prefix",
            "models_affected": ["qwen38_27b", "eduardo_27b"],
            "qwen36_behavior": "No reasoning_effort prefix; <|im_start|>system\\n starts directly with system prompt.",
            "qwen38_eduardo_behavior": (
                "When enable_thinking is true/undefined, reasoning_effort defaults to 'xhigh' and "
                "prepends 'Reasoning effort is set to xhigh. Please think carefully through the task, "
                "validate key assumptions, consider plausible alternatives, and prioritize correctness, "
                "consistency, and clarity in the final answer.\\n\\n' before system prompt content."
            ),
            "t076_handling": "Use each generation's native chat_template unmodified; record exact rendered prefix in Stage 1.",
        },
        {
            "id": "diff_2_history_think_parsing",
            "models_affected": ["qwen38_27b", "eduardo_27b"],
            "qwen36_behavior": (
                "If assistant message has no reasoning_content field but contains '</think>' in content, "
                "template splits '</think>' into reasoning_content and content before emitting "
                "'<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content."
            ),
            "qwen38_eduardo_behavior": (
                "Removed the '</think>'-in-content fallback; only reads message.reasoning_content. "
                "When author_render.teacher_view passes raw content containing '</think>' without "
                "reasoning_content, template emits '<think>\\n\\n</think>\\n\\n' + raw_content. "
                "Both Qwen3.8-27B (C1-C3) and Eduardo-27b (A4) share this exact template logic, "
                "matching T-053/T-056/T-070 A4 evaluation."
            ),
            "t076_handling": (
                "Default: preserve verbatim author_render.py (matches A4 & T-070); flag in Stage 0 "
                "decision section whether to keep verbatim parity with A4 or pass explicit reasoning_content."
            ),
        },
        {
            "id": "diff_3_preserve_thinking_default",
            "models_affected": ["qwen38_27b", "eduardo_27b"],
            "qwen36_behavior": "preserve_thinking defaults to False unless explicitly passed True.",
            "qwen38_eduardo_behavior": "preserve_thinking defaults to True when undefined.",
            "t076_handling": "All 7 arms explicitly pass preserve_thinking=True; no divergence in effect.",
        },
    ],
}


def build_all_t076_arm_specs(
    author_teacher_prompt: Optional[str] = None,
) -> dict[str, T070ArmSpec]:
    """Construct and validate all 7 locked T-076 cross-backbone arm specs.

    Reuses T-070's verified A1, A3, A6, A4 specs verbatim for prompt/decoding/budget parity,
    and clones A1/A3/A6 onto Qwen3.8-27B as C1/C2/C3.
    """
    t070 = build_all_t070_arm_specs(author_teacher_prompt=author_teacher_prompt)

    def _clone_arm(
        src: T070ArmSpec,
        *,
        arm_id: str,
        display_name: str,
        model_key: str,
        tutor_family: str,
        interleave_group: str,
        reference_source: str,
    ) -> T070ArmSpec:
        d = asdict(src)
        d.update(
            {
                "arm_id": arm_id,
                "display_name": display_name,
                "model_key": model_key,
                "tutor_family": tutor_family,
                "interleave_group": interleave_group,
                "reference_source": reference_source,
            }
        )
        return T070ArmSpec(**d)

    specs: dict[str, T070ArmSpec] = {
        # Group 1: Qwen3.8-27B (C1, C2, C3) + Official Eduardo-27B (A4)
        "C1": _clone_arm(
            t070["A1"],
            arm_id="C1",
            display_name="Qwen3.8-27B native standard prompt (paired with A1)",
            model_key="qwen38_27b",
            tutor_family="qwen38_27b",
            interleave_group="qwen38_eduardo_group",
            reference_source="T-076 C1 == T-070 A1 prompt/decoding/budget on Qwen3.8-27B",
        ),
        "C2": _clone_arm(
            t070["A3"],
            arm_id="C2",
            display_name="Qwen3.8-27B + Phase II wrap-up instruction (paired with A3)",
            model_key="qwen38_27b",
            tutor_family="qwen38_27b",
            interleave_group="qwen38_eduardo_group",
            reference_source="T-076 C2 == T-070 A3 prompt/decoding/budget on Qwen3.8-27B",
        ),
        "C3": _clone_arm(
            t070["A6"],
            arm_id="C3",
            display_name="Qwen3.8-27B + full CS-BSP protocol & 4-line memory (paired with A6)",
            model_key="qwen38_27b",
            tutor_family="qwen38_27b",
            interleave_group="qwen38_eduardo_group",
            reference_source="T-076 C3 == T-070 A6 matched prompt/decoding/memory on Qwen3.8-27B",
        ),
        "A4": _clone_arm(
            t070["A4"],
            arm_id="A4",
            display_name="Official Eduardo-27B + native standard prompt (same-backbone RL ref)",
            model_key="eduardo_27b",
            tutor_family="eduardo_27b",
            interleave_group="qwen38_eduardo_group",
            reference_source="T-070 A4 / T-056 C7_edu27b verbatim",
        ),
    }

    assert_t076_arm_invariants(specs, t070_ref=t070)
    return specs


def assert_t076_arm_invariants(
    specs: Mapping[str, T070ArmSpec],
    *,
    t070_ref: Optional[Mapping[str, T070ArmSpec]] = None,
) -> None:
    """Enforce all T-076 4-arm (C1, C2, C3, A4) invariants (Inbox #8)."""
    expected_keys = set(T076_ALL_ARMS)
    if set(specs.keys()) != expected_keys:
        raise AssertionError(f"Expected exact 4 arms {sorted(expected_keys)}, got {sorted(specs.keys())}")

    ref = t070_ref if t070_ref is not None else build_all_t070_arm_specs()
    # 1. Exact prompt/decoding/budget equality BEFORE {problem} substitution against T-070 read-only ref
    for q38_arm, ref_arm in T076_REFERENCE_T070_PROMPT_MAP:
        s38, s36 = specs[q38_arm], ref[ref_arm]
        q36_arm = f"T070.{ref_arm}"
        if s38.system_prompt_template != s36.system_prompt_template:
            raise AssertionError(f"Prompt template mismatch between {q38_arm} and {q36_arm}")
        if s38.system_prompt_sha256 != s36.system_prompt_sha256:
            raise AssertionError(f"Prompt SHA-256 mismatch between {q38_arm} and {q36_arm}")
        if s38.appendix_sha256 != s36.appendix_sha256:
            raise AssertionError(f"Appendix SHA-256 mismatch between {q38_arm} and {q36_arm}")
        if s38.use_cs_bsp_memory != s36.use_cs_bsp_memory:
            raise AssertionError(f"Memory policy mismatch between {q38_arm} and {q36_arm}")
        # Strict decoding & budget equality within every pair
        for field in (
            "backend_mode",
            "enable_thinking",
            "assume_thinking",
            "history_think",
            "max_tokens_per_turn",
            "max_response_length",
            "temperature",
            "top_p",
            "max_user_turns",
            "min_teacher_turns_before_eoc",
            "vllm_max_model_len",
            "dtype",
            "omit_teacher_turns_posttest",
            "student_posttest_k",
            "student_posttest_chunk_n",
            "qwen4_gate_votes",
            "qwen4_gate_batch_n",
        ):
            if getattr(s38, field) != getattr(s36, field):
                raise AssertionError(
                    f"Decoding/budget field {field!r} mismatch between {q38_arm} ({getattr(s38, field)}) "
                    f"and {q36_arm} ({getattr(s36, field)})"
                )

    # 2. A4 and C1 must use the exact same standard author prompt (zero extra protocol)
    if specs["A4"].system_prompt_template != specs["C1"].system_prompt_template:
        raise AssertionError("A4 and C1 must use identical native standard prompt")
    if specs["A4"].system_prompt_sha256 != LOCKED_AUTHOR_TEACHER_PROMPT_SHA256:
        raise AssertionError("A4 prompt SHA-256 must match locked author teacher_prompt.txt")
    if specs["C1"].system_prompt_sha256 != LOCKED_AUTHOR_TEACHER_PROMPT_SHA256:
        raise AssertionError("C1 prompt SHA-256 must match locked author teacher_prompt.txt")

    # 3. Only A6 and C3 may enable Turn 2+ 4-line memory injection
    actual_mem = frozenset(aid for aid, s in specs.items() if s.use_cs_bsp_memory)
    if actual_mem != T076_MEMORY_ARMS:
        raise AssertionError(f"Only {sorted(T076_MEMORY_ARMS)} may enable memory, got {sorted(actual_mem)}")

    # 4. Global common-spec invariants across ALL 7 arms
    for aid, s in specs.items():
        assert s.dtype == "bfloat16", f"{aid} dtype must be bfloat16"
        assert s.backend_mode == "raw_completions", f"{aid} must use raw_completions"
        assert s.enable_thinking is True, f"{aid} must enable thinking"
        assert s.assume_thinking is True, f"{aid} must assume thinking"
        assert s.history_think == "keep", f"{aid} must keep history thinking (not strip)"
        assert s.temperature == 0.6 and s.top_p == 0.95, f"{aid} temperature/top_p drift"
        assert s.max_tokens_per_turn == 4192, f"{aid} max_tokens_per_turn must be 4192"
        assert s.max_response_length == 16384, f"{aid} max_response_length must be 16384"
        assert s.max_user_turns == 10 and s.min_teacher_turns_before_eoc == 3, f"{aid} turn caps drift"
        assert s.omit_teacher_turns_posttest is True, f"{aid} must omit teacher turns in posttest"
        assert s.student_posttest_k == 16, f"{aid} posttest k must be 16"
        assert s.model_key in T076_SERVED_MODEL_NAMES, f"{aid} unknown model_key {s.model_key}"

    # 5. Single-group check: all 4 arms live in qwen38_eduardo_group
    for aid in T076_GROUP1_ARMS:
        assert specs[aid].interleave_group == "qwen38_eduardo_group", f"{aid} wrong group"

    # 6. Ensure C3/A6 appendix matches CS_BSP_PROTOCOL_BLOCK and C2/A3 matches PHASE2_WRAPUP_APPENDIX
    assert specs["C2"].appendix_sha256 == sha256_text(PHASE2_WRAPUP_APPENDIX)
    assert specs["C3"].appendix_sha256 == sha256_text(CS_BSP_PROTOCOL_BLOCK)


def export_t076_locked_manifest(
    specs: Optional[Mapping[str, T070ArmSpec]] = None,
) -> dict[str, Any]:
    """Export canonical JSON manifest (zero problem text, zero secrets) with deterministic SHA-256."""
    if specs is None:
        specs = build_all_t076_arm_specs()
    assert_t076_arm_invariants(specs)
    _, stu_sha = load_author_student_prompt_template()
    assert stu_sha == LOCKED_AUTHOR_STUDENT_PROMPT_SHA256

    arms_out: dict[str, dict[str, Any]] = {}
    for aid in T076_ALL_ARMS:
        s = specs[aid]
        d = asdict(s)
        d.pop("system_prompt_template", None)
        d["served_model_name"] = T076_SERVED_MODEL_NAMES[s.model_key]
        d["config_hash"] = s.config_hash()
        arms_out[aid] = d

    payload: dict[str, Any] = {
        "task": "T-076",
        "run_version": T076_RUN_VERSION,
        "agnes_concurrency": 0,
        "dtype": "bfloat16",
        "student_model": "Meta-Llama-3.1-8B-Instruct",
        "judge_model": "Qwen4-35B-A3B",
        "author_teacher_prompt_sha256": LOCKED_AUTHOR_TEACHER_PROMPT_SHA256,
        "author_student_prompt_sha256": LOCKED_AUTHOR_STUDENT_PROMPT_SHA256,
        "arm_count": len(T076_ALL_ARMS),
        "fail_rate_policy": "t088_hybrid",
        "planned_smoke_rollouts": 12,
        "planned_full_rollouts": 1600,
        "planned_full_posttest_attempts": 71168,
        "groups": {
            "qwen38_eduardo_group": list(T076_GROUP1_ARMS),
        },
        "reference_t070_prompt_map": [[a, b] for a, b in T076_REFERENCE_T070_PROMPT_MAP],
        "memory_arms": sorted(T076_MEMORY_ARMS),
        "model_locks": {
            k: {fk: fv for fk, fv in v.items() if fk != "shards"}
            for k, v in MODEL_LOCK_SPECS.items()
            if k in T076_ACTIVE_MODEL_KEYS
        },
        "template_serialization_diff": TEMPLATE_SERIALIZATION_DIFF,
        "arms": arms_out,
    }
    payload["manifest_sha256"] = sha256_canonical_json(payload)
    return payload


if __name__ == "__main__":
    m = export_t076_locked_manifest()
    print(json.dumps({"manifest_sha256": m["manifest_sha256"], "arms": list(m["arms"].keys())}, indent=2))
