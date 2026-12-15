"""T-065 core constants, pinned hashes, hyperparameters, seeds, and guards.

Reuses T-063 / T-064 / T-053 functions directly without reimplementation.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping

from training.t063_example_homework.t063_core import (
    EXPECTED_EXPLAIN_PROMPT_SHA256,
    EXPECTED_GRADER_PACKAGES,
    EXPLAIN_PROMPT_PATH,
    MAX_VISIBLE_TOKENS,
    SEED_MASK,
    assert_grader_packages,
    assert_no_variant_text,
    assert_paths_safe as _t063_assert_paths_safe,
    build_final_messages,
    build_student_context,
    build_teacher_messages,
    check_explanation_validity,
    load_explain_prompt,
    pa3_style_note_content,
    split_explanation,
)
from training.t064_same_batch_sft.t064_core import (
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    PA0_ARM,
    PA3_ARM,
    SFT_ARM,
    T053_BATCH_N_CLIENTS_REL,
    T053_BATCH_N_CLIENTS_SHA256,
    T053_KIT_V5_SHA256,
    assert_no_text_leak,
    file_sha256,
    read_jsonl,
)

SEED_PREFIX = "t065"
STUDENT_K = 8
TEACHER_SAMPLES_RFT = 8
TEACHER_SAMPLES_EVAL = 4
MIN_VALID_SLOTS_RFT = 6

RFT_BEST_ARM = "RFT-best"
RFT_RANDOM_ARM = "RFT-random"
BASE_ARM = "BASE"
EVAL_ARMS = (RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM, SFT_ARM, PA0_ARM, PA3_ARM)

POSITIVE_CONTROL_THRESHOLD = 0.20
GRPO_GATE_MIN_DELTA = 0.02
MIN_VERIFIED_REF_SOLUTIONS = 240
UNDERFIT_DELTA_TOL = 0.02
UNDERFIT_LENGTH_REL_TOL = 0.05

# Pinned from Pro 5000 CPU checks (Stage 0 item 3 + T-064 Stage 0).
POOL_1389_IDS_SHA256 = "48ae479a78f55065638b5f3a2dc96e3a3181849999a55b44fabe4f8198cd3f71"
RFT_300_IDS_SHA256 = "42e7f5a287bc89199b6d61e07eebcd983ece5c10e249115afd6198027c179e81"
GRPO_1089_IDS_SHA256 = "362ed9732d2ec16a46f29078d09f7ed1008e6b58621900f961a4b717fbffe8f0"

EXPECTED_INPUT_SHA256 = {
    "train_parquet": "8d201dbccbb9af356e4a4cd0c5ea220ca4a70051c87eec44288444a112c18ebd",
    "val_parquet": "5be59e11ea3fbf38d09c7e7c62412e0ba09ee8fd2c2e7ff2235adaa76ade7a0f",
    "t041_matched": "d675910e9a3db65d15766e2584bc9ee99e0d937ae70cfb34ace944dcb53b1042",
    "dev500_ids": "2e670a0d43f87f18d79a4e1a0c459c4aee8d1eb17557be0f43cacd2650ed96da",
    "ref_solutions_dev": "2816082b0eb4136b5716c2d217e46e7aeedf84a90900ea25e07636ad08a35279",
    "author_lookup_dev": "4747764f1ed578b712d67093ebbbb6b1a55f8d7497fb05580c334293a95bdbe9",
    "t053_sft": "e0e45baec2fae6c03b9be29286cd560803e4ed44cb2511756e15c3d85170de1e",
}

# LoRA & training hyperparameters copied from T-053 SFT (sft_train_27b.py / run_stage2_3.sh).
T065_HYPERPARAMS: dict[str, Any] = {
    "teacher_model": "Qwen3.6-27B",
    "dtype": "bfloat16",
    "teacher_temperature": 0.7,
    "teacher_top_p": 1.0,
    "teacher_max_tokens": 16384,
    "max_visible_tokens": MAX_VISIBLE_TOKENS,
    "student_model": "Meta-Llama-3.1-8B-Instruct",
    "student_temperature": 0.6,
    "student_max_tokens": 800,
    "student_k": STUDENT_K,
    "judge_model": "Qwen4-35B-A3B",
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_target_modules": (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    "lora_master_dtype": "float32",
    "lr": 2e-5,
    "lr_schedule": "cosine",
    "warmup_ratio": 0.10,
    "epochs": 3,
    "global_batch_size": 16,
    "max_tokens_per_micro": 9216,
    "max_micro_bs": 4,
    "max_seq_len": 17408,
    "seed": DEFAULT_SEED,
}


def assert_paths_safe(paths: Iterable[Any]) -> None:
    _t063_assert_paths_safe(paths)


def format_thinking_assistant_output(thinking: str, visible: str) -> str:
    """Combine thinking and visible parts into Qwen3.6-27B assistant format."""
    thk = str(thinking or "").strip()
    vis = str(visible or "").strip()
    if not thk:
        return vis
    if "<think>" in thk and "</think>" in thk:
        return f"{thk}\n{vis}".strip()
    return f"<think>\n{thk}\n</think>\n{vis}".strip()


def has_closed_thinking_block(text: str) -> bool:
    """Return True iff text contains a non-empty closed <think>...</think> block."""
    s = str(text or "")
    start = s.find("<think>")
    end = s.find("</think>")
    if start < 0 or end < 0 or end <= start + len("<think>"):
        return False
    inner = s[start + len("<think>") : end].strip()
    return bool(inner)


def render_t053_sft_example(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    thinking: str,
    visible: str,
) -> tuple[str, str]:
    """Render (prompt_text, completion_text) matching T-053 sft_data_27b.py."""
    prompt_text = tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    completion_text = format_thinking_assistant_output(thinking, visible)
    if prompt_text.rstrip().endswith("<think>") and completion_text.startswith("<think>"):
        completion_text = completion_text[len("<think>") :].lstrip("\n")
    eos = str(getattr(tokenizer, "eos_token", None) or "")
    return prompt_text, completion_text + eos


class _AttrProxy:
    def __init__(self, inner: Any, **overrides: Any) -> None:
        self._inner = inner
        self._overrides = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._inner, name)


class ThinkingCapturingClient:
    """Thin proxy around AsyncClient to capture thinking without modifying T-063."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.captured: list[tuple[str, str, str]] = []
        self.chat = _CapturingChat(inner.chat, self.captured)

    def pop_thinking_and_visible(self, visible: str) -> tuple[str, str]:
        vis = str(visible or "")
        for i, (raw_v, thk, clean_v) in enumerate(self.captured):
            if raw_v == vis or clean_v == vis:
                self.captured.pop(i)
                return thk, clean_v
        if "</think>" in vis:
            head, tail = vis.split("</think>", 1)
            return head.strip(), tail.strip()
        return "", vis

    def pop_thinking_for_visible(self, visible: str) -> str:
        thk, _ = self.pop_thinking_and_visible(visible)
        return thk


class _CapturingChat:
    def __init__(self, inner_chat: Any, captured: list[tuple[str, str, str]]) -> None:
        self.completions = _CapturingCompletions(inner_chat.completions, captured)


class _CapturingCompletions:
    def __init__(self, inner_comp: Any, captured: list[tuple[str, str, str]]) -> None:
        self._inner = inner_comp
        self._captured = captured

    async def create(self, **kwargs: Any) -> Any:
        resp = await self._inner.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message
        raw_content = getattr(msg, "content", None)
        reasoning_content = getattr(msg, "reasoning_content", None)
        raw_str = str(raw_content or "")
        if reasoning_content is None and "</think>" in raw_str and "<think>" not in raw_str:
            head, tail = raw_str.split("</think>", 1)
            thk = head.strip()
            clean_v = tail.strip()
            self._captured.append((clean_v, thk, clean_v))
            wrapped_msg = _AttrProxy(msg, content=clean_v, reasoning_content=thk)
            wrapped_choice = _AttrProxy(choice, message=wrapped_msg)
            return _AttrProxy(resp, choices=[wrapped_choice] + list(resp.choices[1:]))
        sp = split_explanation(
            raw_content,
            reasoning_content=reasoning_content,
            finish_reason=getattr(choice, "finish_reason", None),
        )
        vis = str(sp["visible"])
        thk = str(sp["thinking"])
        self._captured.append((vis, thk, vis))
        return resp


def posttest_seed(
    *,
    stage: str = "stage2",
    line: str,
    arm: str,
    sid: str,
    context_idx: int,
    variant_id: str,
    attempt_idx: int,
) -> int:
    key = (
        f"{SEED_PREFIX}|{stage}|{line}|{arm}|{sid}|c{int(context_idx)}"
        f"|{variant_id}|{int(attempt_idx)}"
    )
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & SEED_MASK


def verify_input_hashes(
    paths: Mapping[str, Path],
    *,
    expected: Mapping[str, str] = EXPECTED_INPUT_SHA256,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, want in expected.items():
        if key not in paths:
            continue
        p = Path(paths[key])
        assert_paths_safe([p])
        if not p.is_file():
            raise FileNotFoundError(f"missing input {key}: {p}")
        got = file_sha256(p)
        if got != want:
            raise RuntimeError(f"hash mismatch for {key}: {got} != {want}")
        out[key] = got
    return out
