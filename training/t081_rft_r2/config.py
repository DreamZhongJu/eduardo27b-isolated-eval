"""T-081 configuration locks, A7 inference parity with T-077 Stage 3, and T-053 filter audit."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from training.t056_test500.weights_lock import (
    LOCKED_ADAPTER_SHA256 as A7_LOCKED_ADAPTER_SHA256,
    LOCKED_MERGED_SHARDS as A7_LOCKED_MERGED_SHARDS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
AUTHOR_TEACHER_PROMPT_PATH = (
    REPO_ROOT / "evaluation" / "official" / "eduardo" / "configs" / "prompts" / "teacher_prompt.txt"
)
T077_STAGE3_RUNNER_PATH = REPO_ROOT / "training" / "t077_state_sft" / "stage3_runner.py"

LOCKED_LLAMA8B_CONFIG_SHA256 = "29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e"
LOCKED_BASE_MANIFEST_SHA256 = "9f5cbd0bd4c37ccb4766f87430f1ffa733179bab34032bacb7b76c0812f43b1f"


def load_author_teacher_prompt_template_local() -> tuple[str, str]:
    """Load author 21-line teacher_prompt.txt verbatim and return (text, sha256)."""
    raw = AUTHOR_TEACHER_PROMPT_PATH.read_bytes()
    return raw.decode("utf-8"), hashlib.sha256(raw).hexdigest()


def load_t077_stage3_shared_protocol() -> dict[str, Any]:
    """Load STAGE3_SHARED_PROTOCOL from T-077 stage3_runner.py (stdlib-safe AST fallback)."""
    try:
        from training.t077_state_sft.stage3_runner import STAGE3_SHARED_PROTOCOL

        return dict(STAGE3_SHARED_PROTOCOL)
    except Exception:
        tree = ast.parse(T077_STAGE3_RUNNER_PATH.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id == "STAGE3_SHARED_PROTOCOL" and node.value is not None:
                    return dict(ast.literal_eval(node.value))
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "STAGE3_SHARED_PROTOCOL":
                        return dict(ast.literal_eval(node.value))
        raise RuntimeError("Could not locate STAGE3_SHARED_PROTOCOL in T-077 stage3_runner.py")

# Locked SHA-256 of evaluation/official/eduardo/configs/prompts/teacher_prompt.txt
LOCKED_TEACHER_PROMPT_SHA256 = (
    "d1fdc593889ebbe1ff5c2c89201919b4ca0b71f389a50361043f9c7f464ea1c4"
)
# Locked T-077 Stage 3 shared_config_sha256 (verified in T-077_阶段3.md line 92)
LOCKED_T077_STAGE3_SHARED_CONFIG_SHA256 = (
    "c375946ce553abf39ca40cd66642d534636094b82e70ce7a27402bcc087a90c2"
)
# Locked A7 merged manifest SHA-256 (verified in T-077_阶段3.md line 92)
A7_LOCKED_MERGED_MANIFEST_SHA256 = (
    "79cc4dc9579fc971acf7f393f5b129f335ba9ce23110a8faad2a6cc1a7e6fb3c"
)

FORBIDDEN_PROMPT_MARKERS: tuple[str, ...] = (
    "<cs_bsp_protocol>",
    "</cs_bsp_protocol>",
    "<cs_bsp_memory>",
    "</cs_bsp_memory>",
)

# Byte-exact mirror of T-077 Stage 3 A7 arm inference settings
T081_A7_INFERENCE_PROTOCOL: dict[str, Any] = {
    "dtype": "bfloat16",
    "history_think": "keep",
    "enable_thinking": True,
    "temperature": 0.6,
    "top_p": 0.95,
    "min_turns": 3,
    "max_turns": 10,
    "turn_max_tokens": 4192,
    "dialogue_token_budget": 16384,
    "student_model_name": "Meta-Llama-3.1-8B-Instruct",
    "judge_model_name": "Qwen4-35B-A3B",
    "student_posttest_k": 16,
    "student_posttest_chunk_n": 8,
    "omit_teacher_turns": True,
    "gate_num_votes": 3,
    "use_protocol_addon": False,
    "use_external_memory": False,
}

# Verified T-053 A7 Round-1 actual SFT filter conditions
# Source: training/cs_bsp_t053/sft_data_27b.py:71-79 (_eligible_segment)
#         training/cs_bsp_t053/pairs_inventory.py:97-120 (sft_eligibility)
#         组织/结果/T-053_盘点.md (1,800 -> -572 segment_filter -> -2 turn_reject -> 1,226 segs / 722 problems)
T053_A7_ACTUAL_FILTER_AUDIT: dict[str, Any] = {
    "source_code": [
        "training/cs_bsp_t053/sft_data_27b.py:71-79",
        "training/cs_bsp_t053/pairs_inventory.py:97-120",
    ],
    "segment_level_conditions": {
        "no_leak": "OK",
        "teaching": "OK",
        "blanked_turns": "== 0",
        "tutor_turns": ">= 3",
        "ever_solved": True,
        "worked_boxed_correct": True,
    },
    "turn_level_conditions": {
        "has_think_body": True,
        "non_empty_visible": True,
        "turn_tokens_limit": "<= 3800 (lossless_state_tail)",
    },
    "required_pos_delta_transfer_in_sft": False,
    "used_deterministic_leak_rule_in_sft": False,
    "inventory_counts": {
        "total_segments": 1800,
        "total_problems": 900,
        "rejected_segment_filter": 572,
        "rejected_turn_empty_visible": 1,
        "rejected_turn_too_long": 1,
        "qualified_segments": 1226,
        "qualified_problems": 722,
        "qualified_mid_hard_problems": 434,
    },
}

# T-053 LoRA SFT hyperparameters (from training/cs_bsp_t053/sft_train_27b.py:621-634)
T081_LORA_SFT_HYPERPARAMS: dict[str, Any] = {
    "dtype": "bfloat16",
    "epochs": 3,
    "lr": 2e-5,
    "weight_decay": 0.0,
    "warmup_ratio": 0.10,
    "global_batch_size": 32,
    "max_tokens_per_micro": 9216,
    "max_micro_bs": 4,
    "max_seq_len": 14080,
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_dropout": 0.0,
    "failfast_max_loss": 10.0,
    "failfast_max_grad_norm": 100.0,
    "seed": 42,
    "history_think": "keep",
    "val_share": 0.05,
}

# T-081 Stage 3 evaluation arms
ARMS_T081: tuple[str, str, str] = ("A7", "R2-sel", "R2-rand")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_a7_inference_parity() -> dict[str, Any]:
    """Verify byte-exact alignment between T-081 A7 config and T-077 Stage 3 A7 arm."""
    tmpl, tmpl_sha = load_author_teacher_prompt_template_local()
    t077_proto = load_t077_stage3_shared_protocol()
    errors: list[str] = []

    if tmpl_sha != LOCKED_TEACHER_PROMPT_SHA256:
        errors.append(
            f"teacher_prompt_sha256 mismatch: got {tmpl_sha}, expected {LOCKED_TEACHER_PROMPT_SHA256}"
        )
    for marker in FORBIDDEN_PROMPT_MARKERS:
        if marker in tmpl:
            errors.append(f"forbidden marker {marker!r} found in teacher prompt")

    if T081_A7_INFERENCE_PROTOCOL != t077_proto:
        diff_keys = sorted(
            k
            for k in set(T081_A7_INFERENCE_PROTOCOL) | set(t077_proto)
            if T081_A7_INFERENCE_PROTOCOL.get(k) != t077_proto.get(k)
        )
        errors.append(f"protocol mismatch vs T-077 STAGE3_SHARED_PROTOCOL on keys: {diff_keys}")

    shared_cfg = {
        **T081_A7_INFERENCE_PROTOCOL,
        "system_prompt_template": tmpl,
        "system_prompt_sha256": sha256_text(tmpl),
        "history_policy": "keep",
    }
    shared_json = json.dumps(shared_cfg, sort_keys=True, ensure_ascii=False)
    shared_sha = sha256_text(shared_json)
    if shared_sha != LOCKED_T077_STAGE3_SHARED_CONFIG_SHA256:
        errors.append(
            f"shared_config_sha256 mismatch: got {shared_sha}, expected {LOCKED_T077_STAGE3_SHARED_CONFIG_SHA256}"
        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "teacher_prompt_sha256": tmpl_sha,
        "teacher_prompt_lines": len(tmpl.splitlines()),
        "shared_config_sha256": shared_sha,
        "locked_t077_shared_config_sha256": LOCKED_T077_STAGE3_SHARED_CONFIG_SHA256,
        "a7_adapter_sha256": A7_LOCKED_ADAPTER_SHA256,
        "a7_merged_manifest_sha256": A7_LOCKED_MERGED_MANIFEST_SHA256,
        "a7_merged_shards": dict(A7_LOCKED_MERGED_SHARDS),
        "base_manifest_sha256": LOCKED_BASE_MANIFEST_SHA256,
        "llama8b_config_sha256": LOCKED_LLAMA8B_CONFIG_SHA256,
    }


def render_a7_system_prompt(problem: str) -> str:
    """Render the exact author 21-line teacher system prompt (byte-identical to T-077 Stage 3)."""
    tmpl, _ = load_author_teacher_prompt_template_local()
    return tmpl.format(problem=str(problem))


if __name__ == "__main__":
    res = verify_a7_inference_parity()
    print(json.dumps(res, indent=2, sort_keys=True))
    raise SystemExit(0 if res["ok"] else 2)
