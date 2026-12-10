"""T-056 3-arm and cross-batch fairness configuration directly imported from T-053 kit-v4.

Zero hand-copied hyperparameters (T-056 card v2, Redline):
  * All tutor decoding/budget/prompt constants are imported straight from
    ``training.cs_bsp_t053.fair_specs`` and ``training.cs_bsp_t053.eval_dev100_27b`` (kit-v4 af615728).
  * Asserts identical parameters across all 3 arms (CS-BSP-27B-SFT, C7_edu27b, C3_think),
    only model/tokenizer/endpoint/name may differ.
  * Asserts identical student & Qwen4 service configuration across Batch A arms AND between
    Batch A and Batch B.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from training.cs_bsp_t053.eval_dev100_27b import (
    CARD_BACKEND_MODE,
    CARD_MAX_RESPONSE_LENGTH,
    CARD_MAX_TOKENS_PER_TURN,
    CARD_MAX_USER_TURNS,
    CARD_MIN_TEACHER_TURNS_BEFORE_EOC,
    CARD_TEMPERATURE,
    CARD_TOP_P,
    Fair27BArmSpec,
    assert_fair_27b_specs_parity,
    build_fair_27b_specs,
)
from training.cs_bsp_t053.fair_specs import (
    SYSTEM_PROMPT_LINES,
    assert_author_prompt_verbatim,
)

T056_ARMS = ("CS-BSP-27B-SFT", "C7_edu27b", "C3_think")
LOCKED_VLLM_MAX_MODEL_LEN: int = int(
    Fair27BArmSpec.__dataclass_fields__["vllm_max_model_len"].default
)
LOCKED_STUDENT_POSTTEST_K: int = int(
    Fair27BArmSpec.__dataclass_fields__["student_posttest_k"].default
)
LOCKED_STUDENT_POSTTEST_CHUNK_N: int = int(
    Fair27BArmSpec.__dataclass_fields__["student_posttest_chunk_n"].default
)
LOCKED_QWEN4_GATE_VOTES: int = int(
    Fair27BArmSpec.__dataclass_fields__["gate_num_votes"].default
)
LOCKED_QWEN4_GATE_BATCH_N: bool = bool(
    Fair27BArmSpec.__dataclass_fields__["gate_batch_n"].default
)
LOCKED_STUDENT_MAX_MODEL_LEN: int = 12288

# Compile-time sanity checks against T-053 kit-v4 (af615728)
assert CARD_MAX_TOKENS_PER_TURN == 4192
assert CARD_MAX_RESPONSE_LENGTH == 16384
assert CARD_MIN_TEACHER_TURNS_BEFORE_EOC == 3
assert CARD_MAX_USER_TURNS == 10
assert CARD_TEMPERATURE == 0.6
assert CARD_TOP_P == 0.95
assert CARD_BACKEND_MODE == "raw_completions"
assert LOCKED_VLLM_MAX_MODEL_LEN == 32768
assert LOCKED_STUDENT_POSTTEST_K == 16
assert LOCKED_STUDENT_POSTTEST_CHUNK_N == 8
assert LOCKED_QWEN4_GATE_VOTES == 3
assert LOCKED_QWEN4_GATE_BATCH_N is True
assert SYSTEM_PROMPT_LINES == 21


@dataclass(frozen=True)
class SharedServiceSpec:
    """Identical Student 8B + Qwen4 Judge services shared within Batch A and across Batch A & B."""

    qwen4_api_base: str
    qwen4_model_name: str
    qwen4_weight_manifest_sha256: str
    student_api_bases: tuple[str, ...]
    student_model_name: str
    student_weight_manifest_sha256: str
    qwen4_gate_votes: int = LOCKED_QWEN4_GATE_VOTES
    qwen4_gate_batch_n: bool = LOCKED_QWEN4_GATE_BATCH_N
    qwen4_dtype: str = "bfloat16"
    qwen4_max_model_len: int = LOCKED_VLLM_MAX_MODEL_LEN
    student_posttest_k: int = LOCKED_STUDENT_POSTTEST_K
    student_posttest_chunk_n: int = LOCKED_STUDENT_POSTTEST_CHUNK_N
    student_dtype: str = "bfloat16"
    student_max_model_len: int = LOCKED_STUDENT_MAX_MODEL_LEN
    omit_teacher_turns_posttest: bool = True


def build_t056_fair_specs(
    arm_config: Mapping[str, Mapping[str, Any]],
) -> dict[str, Fair27BArmSpec]:
    """Import and validate T-056 arm specs directly from T-053 kit-v4."""
    unknown = [a for a in arm_config if a not in T056_ARMS]
    if unknown:
        raise ValueError(f"Unknown T-056 arms: {unknown}; allowed {T056_ARMS}")
    specs = build_fair_27b_specs(
        arm_config=arm_config,
        assume_thinking=True,
        history_think="keep",
    )
    assert_fair_27b_specs_parity(specs)

    for arm_id, sp in specs.items():
        assert_author_prompt_verbatim(sp.system_prompt_template)
        if not sp.enable_thinking or sp.assume_thinking is not True:
            raise AssertionError(f"Arm {arm_id} must have enable_thinking=True, assume_thinking=True")
        if sp.history_think != "keep":
            raise AssertionError(f"Arm {arm_id} must use history_think='keep', got {sp.history_think!r}")
        if sp.max_tokens_per_turn != CARD_MAX_TOKENS_PER_TURN:
            raise AssertionError(f"Arm {arm_id} max_tokens_per_turn={sp.max_tokens_per_turn} != 4192")
        if sp.max_response_length != CARD_MAX_RESPONSE_LENGTH:
            raise AssertionError(f"Arm {arm_id} max_response_length={sp.max_response_length} != 16384")
        if sp.min_teacher_turns_before_eoc != CARD_MIN_TEACHER_TURNS_BEFORE_EOC:
            raise AssertionError(
                f"Arm {arm_id} min_teacher_turns_before_eoc={sp.min_teacher_turns_before_eoc} != 3"
            )
        if sp.vllm_max_model_len != LOCKED_VLLM_MAX_MODEL_LEN:
            raise AssertionError(
                f"Arm {arm_id} vllm_max_model_len={sp.vllm_max_model_len} != {LOCKED_VLLM_MAX_MODEL_LEN}"
            )
        if not sp.omit_teacher_turns:
            raise AssertionError(f"Arm {arm_id} must set omit_teacher_turns=True")
        if sp.dtype != "bfloat16":
            raise AssertionError(f"Arm {arm_id} dtype={sp.dtype} != bfloat16")
        if sp.temperature != CARD_TEMPERATURE or sp.top_p != CARD_TOP_P:
            raise AssertionError(
                f"Arm {arm_id} decoding ({sp.temperature}, {sp.top_p}) != (0.6, 0.95)"
            )
    return specs


def assert_t056_cross_batch_service_parity(
    batch_a_service: SharedServiceSpec,
    batch_b_service: SharedServiceSpec,
) -> None:
    """Hard assertion: Batch A (both arms) and Batch B use the exact same Student & Qwen4 services."""
    da = asdict(batch_a_service)
    db = asdict(batch_b_service)
    diffs = sorted(k for k in da if da[k] != db[k])
    if diffs:
        raise AssertionError(
            f"Cross-batch Student/Qwen4 service parity violation on fields: {diffs}"
        )
    if not batch_a_service.qwen4_api_base or not batch_a_service.student_api_bases:
        raise AssertionError("Student and Qwen4 API bases must be non-empty")
    if batch_a_service.student_dtype != "bfloat16" or batch_a_service.qwen4_dtype != "bfloat16":
        raise AssertionError("Student and Qwen4 must both run in bfloat16")
    if batch_a_service.student_posttest_k != 16 or batch_a_service.student_posttest_chunk_n != 8:
        raise AssertionError("Student posttest must use T-039 n=8x2 (k=16, chunk_n=8)")
    if batch_a_service.qwen4_gate_votes != 3 or not batch_a_service.qwen4_gate_batch_n:
        raise AssertionError("Qwen4 gate judge must use T-039 n=3 batching")
    if not batch_a_service.omit_teacher_turns_posttest:
        raise AssertionError("Posttest must enforce omit_teacher_turns_posttest=True")
