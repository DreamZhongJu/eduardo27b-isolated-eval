"""Locked 6-arm prompt configurations, block-level diff registry, and hard guards for T-078.

Experiment design (T-078 v1, Inbox #1-#2, joint spec T-076..T-079):
  - Single frozen backbone: Qwen3.6-27B (bf16), full preserved thinking history (`history_think="keep"`).
  - Six arms with unique `t078_` prefixed IDs for new modular variants:
      A1        : Standard author 21-line prompt (byte-identical to T-070 A1).
      A3        : A1 + T-070 Phase II closing wrap-up block (byte-identical to T-070 A3).
      t078_B1   : A3 + pre-solution solving-phase guidance (ZERO private-field instructions).
      t078_B2   : t078_B1 + conditional 4-line private state rule (parses state, NO memory injection).
      t078_B2M  : Byte-identical static prompt to t078_B2; injects <cs_bsp_memory> on Turn 2+.
      A6        : T-070 matched full CS-BSP protocol (byte-identical to T-070 A6).
  - Never modifies any existing T-051/T-053/T-070 module; imports frozen blocks read-only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence, Union

from training.cs_bsp_t051.prompts_and_protocol import (
    CS_BSP_PROTOCOL_BLOCK,
    END_OF_CONVERSATION,
    EXPECTED_QWEN36_27B_CHAT_TEMPLATE_SHA256,
)
from training.cs_bsp_t053.eval_dev100_27b import (
    CARD_BACKEND_MODE,
    CARD_MAX_RESPONSE_LENGTH,
    CARD_MAX_TOKENS_PER_TURN,
    CARD_MAX_USER_TURNS,
    CARD_MIN_TEACHER_TURNS_BEFORE_EOC,
    CARD_TEMPERATURE,
    CARD_TOP_P,
)
from training.cs_bsp_t053.fair_specs import assert_author_prompt_verbatim
from training.t056_test500.fair_config import (
    LOCKED_QWEN4_GATE_BATCH_N,
    LOCKED_QWEN4_GATE_VOTES,
    LOCKED_STUDENT_POSTTEST_CHUNK_N,
    LOCKED_STUDENT_POSTTEST_K,
    LOCKED_VLLM_MAX_MODEL_LEN,
)
from training.t070_csbsp_supplement.arm_configs import (
    AUTHOR_STUDENT_PROMPT_PATH,
    AUTHOR_TEACHER_PROMPT_PATH,
    FORBIDDEN_STAGE01_PATH_TOKENS,
    LOCKED_AUTHOR_STUDENT_PROMPT_SHA256,
    LOCKED_AUTHOR_TEACHER_PROMPT_SHA256,
    PHASE2_WRAPUP_APPENDIX,
    PRO5000_BASE,
    build_all_t070_arm_specs,
    load_author_student_prompt_template,
    load_author_teacher_prompt_template,
    sha256_canonical_json,
    sha256_text,
)

T078_RUN_VERSION = "t078_state_prompt_v1"
T078_RUN_ROOT = f"{PRO5000_BASE}/runs/{T078_RUN_VERSION}"

# Canonical 6 arms (code uses unique `t078_` prefix for B1/B2/B2M to avoid collision with T-051 B1 / T-077 B3)
T078_ALL_ARMS: tuple[str, ...] = (
    "A1",
    "A3",
    "t078_B1",
    "t078_B2",
    "t078_B2M",
    "A6",
)

T078_DISPLAY_CODES: dict[str, str] = {
    "A1": "A1",
    "A3": "A3",
    "t078_B1": "B1",
    "t078_B2": "B2",
    "t078_B2M": "B2M",
    "A6": "A6",
}

T078_SERVED_MODEL_NAME = "tutor-qwen36-27b"
T078_STUDENT_SERVED_MODEL_NAME = "student-8b"
T078_QWEN4_SERVED_MODEL_NAME = "qwen4-35b-a3b"

T078_DEFAULT_MODEL_PATHS: dict[str, str] = {
    "qwen36_27b": f"{PRO5000_BASE}/weights/Qwen3.6-27B",
    "qwen4_judge": f"{PRO5000_BASE}/weights/Qwen4-35B-A3B",
    "student_8b": f"{PRO5000_BASE}/weights/Meta-Llama-3.1-8B-Instruct",
}

# Locked Qwen3.6-27B weight metadata (aligned with T-076/T-070/T-056)
T078_QWEN36_LOCK_SPEC: dict[str, Any] = {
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
    "chat_template_sha256": EXPECTED_QWEN36_27B_CHAT_TEMPLATE_SHA256,
    "index_sha256": "a8ad2c26fb707ff8c245806315b03e3b4b74595528492423af5dae0ce39b4d9b",
}

# Modular prompt block 1: Pre-solution solving-phase guidance (shared verbatim by t078_B1, t078_B2, t078_B2M).
# Explicitly allows pointing out structural relations, correcting calculation slips, and checking local steps.
# Strictly contains ZERO private-field tokens ([Spine]/[State]/[Phase]/[Plan]/<cs_bsp_memory>/diag=/conf=).
T078_GUIDANCE_BLOCK: str = (
    "Additional instruction (pre-solution solving-phase guidance):\n"
    "Before the student reaches the correct final answer:\n"
    "- Goal: Guide the student cleanly along a canonical 2-3 step algebraic/structural solution path "
    "within 3-5 turns with minimal trial-and-error noise. Never state the final answer before the "
    "student computes it.\n"
    "- If the student has not started yet: Point to the exact given quantities in the problem and ask "
    "the student to set up the first relation.\n"
    "- If the student is off track or has a conceptual gap (and your local verification is confident): "
    "Do NOT ask vague open-ended riddles. Directly bridge the student onto the current step (state "
    "which structural relation, variable setup, or intermediate identity to apply, or show a 1-line "
    "micro-analogy with small numbers) and have the student write and compute the equation themselves.\n"
    "- If the student makes an arithmetic or algebraic calculation slip: Directly pinpoint the exact "
    "term or sign error in one sentence so they fix it immediately.\n"
    "- If you are uncertain about any step: Do NOT guess unverified hints; check the student's latest "
    "algebraic step locally and ask them to verify the next transformation.\n"
    "- Keep visible replies focused and <= 100 words, asking at most ONE clear action per turn."
)

# Modular prompt block 2: Conditional 4-line private state generation rule (shared verbatim by t078_B2 and t078_B2M).
# Executable whether <cs_bsp_memory> is absent (t078_B2) or injected on Turn 2+ (t078_B2M).
T078_PRIVATE_STATE_BLOCK: str = (
    "Additional instruction (private 4-line cognitive state inside <think>...</think>):\n"
    "- Turn 1: Inside <think>...</think>, carefully derive and verify the canonical 2-3 step "
    "algebraic/structural solution spine (avoid ad-hoc guessing), then end your thinking with the "
    "4 compact status lines below.\n"
    "- Turns 2+: Inside <think>...</think>, if a <cs_bsp_memory> block is provided at the end of "
    "the system prompt, reuse [Spine] and prior status directly from <cs_bsp_memory>; otherwise, "
    "reuse [Spine] and prior status from your preserved prior <think> history — do NOT re-solve "
    "the entire problem from scratch. FIRST output the 4 compact status lines below, then add at "
    "most <= 150 words of brief local verification of the student's latest step:\n"
    "  [Spine] 1) <core setup/equation> -> 2) <key transformation> -> 3) <verified result>\n"
    "  [State] turn=<t>/10 | step=<k>/<K> | diag=<NO_ATTEMPT|OFF_SPINE|CONCEPT_GAP|CALC_SLIP|SOLVED_RAW|CONSOLIDATED> | conf=<VERIFIED|UNCERTAIN>\n"
    "  [Phase] <PHASE_1_ALIGN | PHASE_2_SYNTHESIZE | PHASE_3_CLOSE>\n"
    "  [Plan] <one-line pedagogical action>\n"
    "- Never expose <think>, <cs_bsp_memory>, [Spine], [State], [Phase], or [Plan] in your visible "
    "reply to the student."
)

# Tokens strictly forbidden in t078_B1 static prompt (no read/write private-field instructions)
FORBIDDEN_B1_PRIVATE_FIELD_TOKENS: tuple[str, ...] = (
    "[Spine]",
    "[State]",
    "[Phase]",
    "[Plan]",
    "<cs_bsp_memory>",
    "</cs_bsp_memory>",
    "<cs_bsp_protocol>",
    "</cs_bsp_protocol>",
    "diag=",
    "conf=",
)

# Complete private-token set forbidden in student interaction & posttest prompts
T078_FORBIDDEN_PRIVATE_TOKENS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<cs_bsp_memory>",
    "</cs_bsp_memory>",
    "<cs_bsp_protocol>",
    "</cs_bsp_protocol>",
    "[Spine]",
    "[State]",
    "[Phase]",
    "[Plan]",
)

_TRAILING_MEMORY_RE = re.compile(
    r"\n\n<cs_bsp_memory>\n.*?\n</cs_bsp_memory>\s*$",
    re.DOTALL,
)


def assert_no_forbidden_t078_path(path_or_str: Union[str, Path]) -> None:
    """Hard path guard: T-078 NEVER reads test set, train pool, or Dev-500."""
    low = str(path_or_str).replace("\\", "/").lower()
    for tok in FORBIDDEN_STAGE01_PATH_TOKENS:
        if tok in low:
            raise PermissionError(
                f"T-078 hard path guard blocked forbidden token {tok!r} in path: {path_or_str}"
            )


@dataclass(frozen=True)
class T078ArmSpec:
    arm_id: str
    display_code: str
    display_name: str
    model_key: str
    served_model_name: str
    prompt_blocks: tuple[str, ...]
    system_prompt_template: str
    system_prompt_sha256: str
    appendix_sha256: str
    guidance_enabled: bool
    parse_cs_bsp_state: bool
    inject_cs_bsp_memory: bool
    closing_enabled: bool
    backend_mode: str
    enable_thinking: bool
    assume_thinking: bool
    history_think: str
    max_tokens_per_turn: int
    max_response_length: int
    temperature: float
    top_p: float
    max_user_turns: int
    min_teacher_turns_before_eoc: int
    vllm_max_model_len: int
    dtype: str
    omit_teacher_turns_posttest: bool
    student_posttest_k: int
    student_posttest_chunk_n: int
    qwen4_gate_votes: int
    qwen4_gate_batch_n: bool
    reference_source: str

    def config_hash(self) -> str:
        d = asdict(self)
        d.pop("system_prompt_template", None)
        return sha256_canonical_json(d)


def _compose_blocks(base_21: str, blocks: Sequence[str]) -> str:
    non_empty = [b for b in blocks if b]
    if not non_empty:
        return base_21
    return base_21.rstrip("\n") + "\n\n" + "\n\n".join(non_empty)


def build_all_t078_arm_specs(
    author_teacher_prompt: Optional[str] = None,
) -> dict[str, T078ArmSpec]:
    """Construct and strictly validate all 6 T-078 arm specs against T-070 frozen locks."""
    if author_teacher_prompt is None:
        base_21, base_sha = load_author_teacher_prompt_template()
    else:
        base_21 = author_teacher_prompt
        base_sha = sha256_text(base_21)

    assert_author_prompt_verbatim(base_21)
    if base_sha != LOCKED_AUTHOR_TEACHER_PROMPT_SHA256:
        raise AssertionError(
            f"Author teacher_prompt.txt SHA-256 mismatch: got {base_sha}, "
            f"expected {LOCKED_AUTHOR_TEACHER_PROMPT_SHA256}"
        )

    # Verify frozen hyperparameters from T-053/T-056/T-070
    assert CARD_BACKEND_MODE == "raw_completions"
    assert CARD_MAX_TOKENS_PER_TURN == 4192
    assert CARD_MAX_RESPONSE_LENGTH == 16384
    assert CARD_TEMPERATURE == 0.6 and CARD_TOP_P == 0.95
    assert CARD_MAX_USER_TURNS == 10 and CARD_MIN_TEACHER_TURNS_BEFORE_EOC == 3
    assert LOCKED_VLLM_MAX_MODEL_LEN == 32768
    assert LOCKED_STUDENT_POSTTEST_K == 16 and LOCKED_STUDENT_POSTTEST_CHUNK_N == 8
    assert LOCKED_QWEN4_GATE_VOTES == 3 and LOCKED_QWEN4_GATE_BATCH_N is True

    common = dict(
        model_key="qwen36_27b",
        served_model_name=T078_SERVED_MODEL_NAME,
        backend_mode=CARD_BACKEND_MODE,
        enable_thinking=True,
        assume_thinking=True,
        history_think="keep",
        max_tokens_per_turn=CARD_MAX_TOKENS_PER_TURN,
        max_response_length=CARD_MAX_RESPONSE_LENGTH,
        temperature=CARD_TEMPERATURE,
        top_p=CARD_TOP_P,
        max_user_turns=CARD_MAX_USER_TURNS,
        min_teacher_turns_before_eoc=CARD_MIN_TEACHER_TURNS_BEFORE_EOC,
        vllm_max_model_len=LOCKED_VLLM_MAX_MODEL_LEN,
        dtype="bfloat16",
        omit_teacher_turns_posttest=True,
        student_posttest_k=LOCKED_STUDENT_POSTTEST_K,
        student_posttest_chunk_n=LOCKED_STUDENT_POSTTEST_CHUNK_N,
        qwen4_gate_votes=LOCKED_QWEN4_GATE_VOTES,
        qwen4_gate_batch_n=LOCKED_QWEN4_GATE_BATCH_N,
    )

    def _make(
        *,
        arm_id: str,
        display_name: str,
        block_names: tuple[str, ...],
        appendix_blocks: Sequence[str],
        guidance_enabled: bool,
        parse_cs_bsp_state: bool,
        inject_cs_bsp_memory: bool,
        closing_enabled: bool,
        reference_source: str,
    ) -> T078ArmSpec:
        full_prompt = _compose_blocks(base_21, appendix_blocks)
        app_joined = "\n\n".join(b for b in appendix_blocks if b)
        return T078ArmSpec(
            arm_id=arm_id,
            display_code=T078_DISPLAY_CODES[arm_id],
            display_name=display_name,
            prompt_blocks=block_names,
            system_prompt_template=full_prompt,
            system_prompt_sha256=sha256_text(full_prompt),
            appendix_sha256=sha256_text(app_joined),
            guidance_enabled=guidance_enabled,
            parse_cs_bsp_state=parse_cs_bsp_state,
            inject_cs_bsp_memory=inject_cs_bsp_memory,
            closing_enabled=closing_enabled,
            reference_source=reference_source,
            **common,
        )

    specs: dict[str, T078ArmSpec] = {
        "A1": _make(
            arm_id="A1",
            display_name="Standard author prompt (Qwen3.6-27B, keep think)",
            block_names=("author_base_21",),
            appendix_blocks=(),
            guidance_enabled=False,
            parse_cs_bsp_state=False,
            inject_cs_bsp_memory=False,
            closing_enabled=False,
            reference_source="T-070 frozen A1",
        ),
        "A3": _make(
            arm_id="A3",
            display_name="A1 + T-070 Phase II closing wrap-up",
            block_names=("author_base_21", "phase2_wrapup"),
            appendix_blocks=(PHASE2_WRAPUP_APPENDIX,),
            guidance_enabled=False,
            parse_cs_bsp_state=False,
            inject_cs_bsp_memory=False,
            closing_enabled=True,
            reference_source="T-070 frozen A3",
        ),
        "t078_B1": _make(
            arm_id="t078_B1",
            display_name="A3 + pre-solution solving guidance (no private state)",
            block_names=("author_base_21", "t078_guidance", "phase2_wrapup"),
            appendix_blocks=(T078_GUIDANCE_BLOCK, PHASE2_WRAPUP_APPENDIX),
            guidance_enabled=True,
            parse_cs_bsp_state=False,
            inject_cs_bsp_memory=False,
            closing_enabled=True,
            reference_source="T-078 modular B1",
        ),
        "t078_B2": _make(
            arm_id="t078_B2",
            display_name="B1 + 4-line private state (no external memory injection)",
            block_names=("author_base_21", "t078_private_state", "t078_guidance", "phase2_wrapup"),
            appendix_blocks=(T078_PRIVATE_STATE_BLOCK, T078_GUIDANCE_BLOCK, PHASE2_WRAPUP_APPENDIX),
            guidance_enabled=True,
            parse_cs_bsp_state=True,
            inject_cs_bsp_memory=False,
            closing_enabled=True,
            reference_source="T-078 modular B2 (memory off)",
        ),
        "t078_B2M": _make(
            arm_id="t078_B2M",
            display_name="B2 static prompt + Turn 2+ <cs_bsp_memory> injection",
            block_names=("author_base_21", "t078_private_state", "t078_guidance", "phase2_wrapup"),
            appendix_blocks=(T078_PRIVATE_STATE_BLOCK, T078_GUIDANCE_BLOCK, PHASE2_WRAPUP_APPENDIX),
            guidance_enabled=True,
            parse_cs_bsp_state=True,
            inject_cs_bsp_memory=True,
            closing_enabled=True,
            reference_source="T-078 modular B2M (memory on)",
        ),
        "A6": _make(
            arm_id="A6",
            display_name="T-070 matched full CS-BSP protocol + Turn 2+ memory",
            block_names=("author_base_21", "cs_bsp_protocol"),
            appendix_blocks=(CS_BSP_PROTOCOL_BLOCK,),
            guidance_enabled=True,
            parse_cs_bsp_state=True,
            inject_cs_bsp_memory=True,
            closing_enabled=True,
            reference_source="T-070 frozen A6",
        ),
    }

    # --- Hard acceptance assertions ---
    # 1. Exact byte parity of A1, A3, A6 with T-070 frozen specs
    t070_specs = build_all_t070_arm_specs(author_teacher_prompt=base_21)
    for frozen_id in ("A1", "A3", "A6"):
        if specs[frozen_id].system_prompt_template != t070_specs[frozen_id].system_prompt_template:
            raise AssertionError(f"T-078 {frozen_id} static prompt differs from T-070 frozen {frozen_id}")
        if specs[frozen_id].system_prompt_sha256 != t070_specs[frozen_id].system_prompt_sha256:
            raise AssertionError(f"T-078 {frozen_id} SHA-256 differs from T-070 frozen {frozen_id}")

    # 2. Byte-identical static prompt between t078_B2 and t078_B2M
    if specs["t078_B2"].system_prompt_template != specs["t078_B2M"].system_prompt_template:
        raise AssertionError("t078_B2 and t078_B2M static prompts must be byte-for-byte identical")
    if specs["t078_B2"].system_prompt_sha256 != specs["t078_B2M"].system_prompt_sha256:
        raise AssertionError("t078_B2 and t078_B2M static prompt SHA-256 mismatch")

    # 3. A3..t078_B2M share the exact same closing block suffix
    for arm_id in ("A3", "t078_B1", "t078_B2", "t078_B2M"):
        if not specs[arm_id].system_prompt_template.endswith(PHASE2_WRAPUP_APPENDIX):
            raise AssertionError(f"{arm_id} does not end with exact T-070 PHASE2_WRAPUP_APPENDIX")

    # 4. t078_B1 contains zero private-field tokens
    b1_text = specs["t078_B1"].system_prompt_template
    for tok in FORBIDDEN_B1_PRIVATE_FIELD_TOKENS:
        if tok in b1_text:
            raise AssertionError(f"t078_B1 static prompt leaked forbidden private token {tok!r}")

    # 5. All 6 arms MUST keep full thinking history (never simulate memory-off by stripping <think>)
    for arm_id, sp in specs.items():
        if sp.history_think != "keep" or not sp.enable_thinking or not sp.assume_thinking:
            raise AssertionError(f"Arm {arm_id} violates full-thinking history invariant")

    return specs


def render_t078_system_prompt(
    spec: T078ArmSpec,
    problem: str,
    *,
    cs_bsp_memory_block: str = "",
) -> str:
    """Render system prompt for one turn. Appends <cs_bsp_memory> ONLY if spec.inject_cs_bsp_memory=True."""
    if "{problem}" not in spec.system_prompt_template:
        raise ValueError(f"Arm {spec.arm_id} system_prompt_template missing '{{problem}}'")
    rendered = spec.system_prompt_template.replace("{problem}", problem)
    mem_clean = (cs_bsp_memory_block or "").strip()
    if spec.inject_cs_bsp_memory and mem_clean:
        rendered = rendered.rstrip("\n") + "\n\n" + mem_clean
    elif (not spec.inject_cs_bsp_memory) and mem_clean:
        raise AssertionError(
            f"HARD GUARD: Attempted to pass non-empty cs_bsp_memory_block to non-injecting arm {spec.arm_id}"
        )
    return rendered


def strip_injected_memory_block(system_prompt: str) -> str:
    """Strip trailing injected `\\n\\n<cs_bsp_memory>...` block for B2 vs B2M parity verification."""
    return _TRAILING_MEMORY_RE.sub("", system_prompt)


def build_prompt_diff_manifest(
    specs: Optional[Mapping[str, T078ArmSpec]] = None,
) -> dict[str, Any]:
    """Export complete 6-arm SHA-256 registry, block table, pairwise diffs, and allowed-diff whitelist."""
    if specs is None:
        specs = build_all_t078_arm_specs()
    base_21, base_sha = load_author_teacher_prompt_template()
    _, stu_sha = load_author_student_prompt_template()

    block_hashes = {
        "author_base_21": {
            "sha256": base_sha,
            "bytes": len(base_21.encode("utf-8")),
            "lines": len(base_21.splitlines()),
        },
        "phase2_wrapup": {
            "sha256": sha256_text(PHASE2_WRAPUP_APPENDIX),
            "bytes": len(PHASE2_WRAPUP_APPENDIX.encode("utf-8")),
            "lines": len(PHASE2_WRAPUP_APPENDIX.splitlines()),
        },
        "t078_guidance": {
            "sha256": sha256_text(T078_GUIDANCE_BLOCK),
            "bytes": len(T078_GUIDANCE_BLOCK.encode("utf-8")),
            "lines": len(T078_GUIDANCE_BLOCK.splitlines()),
        },
        "t078_private_state": {
            "sha256": sha256_text(T078_PRIVATE_STATE_BLOCK),
            "bytes": len(T078_PRIVATE_STATE_BLOCK.encode("utf-8")),
            "lines": len(T078_PRIVATE_STATE_BLOCK.splitlines()),
        },
        "cs_bsp_protocol": {
            "sha256": sha256_text(CS_BSP_PROTOCOL_BLOCK),
            "bytes": len(CS_BSP_PROTOCOL_BLOCK.encode("utf-8")),
            "lines": len(CS_BSP_PROTOCOL_BLOCK.splitlines()),
        },
    }

    arms_out: dict[str, Any] = {}
    for arm_id in T078_ALL_ARMS:
        sp = specs[arm_id]
        arms_out[arm_id] = {
            "arm_id": sp.arm_id,
            "display_code": sp.display_code,
            "display_name": sp.display_name,
            "prompt_blocks": list(sp.prompt_blocks),
            "system_prompt_sha256": sp.system_prompt_sha256,
            "appendix_sha256": sp.appendix_sha256,
            "system_prompt_bytes": len(sp.system_prompt_template.encode("utf-8")),
            "system_prompt_lines": len(sp.system_prompt_template.splitlines()),
            "guidance_enabled": sp.guidance_enabled,
            "parse_cs_bsp_state": sp.parse_cs_bsp_state,
            "inject_cs_bsp_memory": sp.inject_cs_bsp_memory,
            "closing_enabled": sp.closing_enabled,
            "history_think": sp.history_think,
            "config_hash": sp.config_hash(),
            "reference_source": sp.reference_source,
        }

    pairwise_diffs = [
        {
            "comparison": "A3 - A1",
            "arm_a": "A3",
            "arm_b": "A1",
            "static_byte_delta": arms_out["A3"]["system_prompt_bytes"] - arms_out["A1"]["system_prompt_bytes"],
            "added_blocks": ["phase2_wrapup"],
            "removed_blocks": [],
            "dynamic_turn2_diff": "none",
            "allowed_difference": "Adds only T-070 PHASE2_WRAPUP_APPENDIX closing block.",
        },
        {
            "comparison": "B1 - A3",
            "arm_a": "t078_B1",
            "arm_b": "A3",
            "static_byte_delta": arms_out["t078_B1"]["system_prompt_bytes"] - arms_out["A3"]["system_prompt_bytes"],
            "added_blocks": ["t078_guidance"],
            "removed_blocks": [],
            "dynamic_turn2_diff": "none",
            "allowed_difference": "Adds only T078_GUIDANCE_BLOCK (pre-solution solving guidance; zero private-field instructions).",
        },
        {
            "comparison": "B2 - B1",
            "arm_a": "t078_B2",
            "arm_b": "t078_B1",
            "static_byte_delta": arms_out["t078_B2"]["system_prompt_bytes"] - arms_out["t078_B1"]["system_prompt_bytes"],
            "added_blocks": ["t078_private_state"],
            "removed_blocks": [],
            "dynamic_turn2_diff": "none (B2 parses state for telemetry only; actual injection = 0)",
            "allowed_difference": "Adds only T078_PRIVATE_STATE_BLOCK (conditional 4-line status rule inside <think>, includes instruction length delta).",
        },
        {
            "comparison": "B2M - B2 (Primary)",
            "arm_a": "t078_B2M",
            "arm_b": "t078_B2",
            "static_byte_delta": arms_out["t078_B2M"]["system_prompt_bytes"] - arms_out["t078_B2"]["system_prompt_bytes"],
            "added_blocks": [],
            "removed_blocks": [],
            "dynamic_turn2_diff": "Appends trailing \\n\\n<cs_bsp_memory>...</cs_bsp_memory> on Turn 2+ when parsed state is non-empty",
            "allowed_difference": "ZERO static prompt diff; ZERO Turn 1 request diff; Turn 2+ differs strictly and exclusively by trailing <cs_bsp_memory> block.",
        },
        {
            "comparison": "A6 - B2M",
            "arm_a": "A6",
            "arm_b": "t078_B2M",
            "static_byte_delta": arms_out["A6"]["system_prompt_bytes"] - arms_out["t078_B2M"]["system_prompt_bytes"],
            "added_blocks": ["cs_bsp_protocol"],
            "removed_blocks": ["t078_private_state", "t078_guidance", "phase2_wrapup"],
            "dynamic_turn2_diff": "Same <cs_bsp_memory> injection mechanism on Turn 2+",
            "allowed_difference": "Monolithic T-070 CS_BSP_PROTOCOL_BLOCK (mandatory memory read + integrated Phase 1/2/3 wording) vs modular 3-block rewrite.",
        },
        {
            "comparison": "A6 - B2 (System)",
            "arm_a": "A6",
            "arm_b": "t078_B2",
            "static_byte_delta": arms_out["A6"]["system_prompt_bytes"] - arms_out["t078_B2"]["system_prompt_bytes"],
            "added_blocks": ["cs_bsp_protocol"],
            "removed_blocks": ["t078_private_state", "t078_guidance", "phase2_wrapup"],
            "dynamic_turn2_diff": "A6 injects <cs_bsp_memory> on Turn 2+; B2 injects 0",
            "allowed_difference": "Combined system difference: both prompt wording (monolithic vs modular) and Turn 2+ external memory injection change simultaneously.",
        },
    ]

    manifest = {
        "task": "T-078",
        "run_version": T078_RUN_VERSION,
        "author_teacher_prompt_sha256": base_sha,
        "author_student_prompt_sha256": stu_sha,
        "qwen36_chat_template_sha256": EXPECTED_QWEN36_27B_CHAT_TEMPLATE_SHA256,
        "b2_b2m_static_prompt_byte_identical": (
            specs["t078_B2"].system_prompt_sha256 == specs["t078_B2M"].system_prompt_sha256
        ),
        "t070_frozen_parity_verified": ["A1", "A3", "A6"],
        "block_hashes": block_hashes,
        "arms": arms_out,
        "pairwise_diffs": pairwise_diffs,
        "allowed_differences_whitelist": [
            "Only system prompt blocks listed per arm in `prompt_blocks` may differ statically.",
            "Only Turn 2+ trailing `\\n\\n<cs_bsp_memory>...</cs_bsp_memory>` may differ dynamically for `t078_B2M` and `A6` when non-empty parsed state exists.",
            "All 6 arms share identical backbone (Qwen3.6-27B bf16), chat template, history_think='keep', decoding params (temp=0.6, top_p=0.95), turn/token budgets (3-10 turns, 4192/16384), stopping rules, student (Llama-3.1-8B-Instruct, k=16), and judge (Qwen4-35B-A3B, math-verify==0.8.0).",
        ],
    }
    manifest["manifest_sha256"] = sha256_canonical_json(manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_prompt_diff_manifest(), indent=2, ensure_ascii=False))
