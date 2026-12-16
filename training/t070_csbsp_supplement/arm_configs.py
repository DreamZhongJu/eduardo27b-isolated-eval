"""Locked arm configurations, prompt appendices, and SHA-256 registry for T-070.

Every hyperparameter for existing arms is imported directly from:
  - ``training.t056_test500.fair_config`` / ``training.cs_bsp_t053.fair_specs`` (A1, A4, A7)
  - ``training.cs_bsp_t051.prompts_and_protocol`` / ``training.headroom_test.prompts`` (A2 / C3', B1 protocol)

No old files are modified; all T-070 specifications live in this module and are frozen
with deterministic SHA-256 digests in Stage 0.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from training.cs_bsp_t051.prompts_and_protocol import (
    CS_BSP_PROTOCOL_BLOCK,
    END_OF_CONVERSATION,
    FORBIDDEN_VISIBLE_PRIVATE_TOKENS,
    T051_SPEC_BY_ID,
    assert_messages_no_private_tags,
    format_cs_bsp_memory_block,
    strip_teacher_controls_local,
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
from training.cs_bsp_t053.fair_specs import SYSTEM_PROMPT_LINES, assert_author_prompt_verbatim
from training.headroom_test.prompts import CONDITION_BY_ID
from training.t056_test500.fair_config import (
    LOCKED_QWEN4_GATE_BATCH_N,
    LOCKED_QWEN4_GATE_VOTES,
    LOCKED_STUDENT_MAX_MODEL_LEN,
    LOCKED_STUDENT_POSTTEST_CHUNK_N,
    LOCKED_STUDENT_POSTTEST_K,
    LOCKED_VLLM_MAX_MODEL_LEN,
)

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
AUTHOR_TEACHER_PROMPT_PATH = (
    CODE_ROOT / "evaluation" / "official" / "eduardo" / "configs" / "prompts" / "teacher_prompt.txt"
)
AUTHOR_STUDENT_PROMPT_PATH = (
    CODE_ROOT / "evaluation" / "official" / "eduardo" / "configs" / "prompts" / "student_prompt.txt"
)


def load_author_teacher_prompt_template(
    path: Path = AUTHOR_TEACHER_PROMPT_PATH,
) -> tuple[str, str]:
    raw = path.read_text(encoding="utf-8")
    return raw, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_author_student_prompt_template(
    path: Path = AUTHOR_STUDENT_PROMPT_PATH,
) -> tuple[str, str]:
    raw = path.read_text(encoding="utf-8")
    return raw, hashlib.sha256(raw.encode("utf-8")).hexdigest()

# Locked author prompt hashes (verified against evaluation/official/eduardo/configs/prompts/)
LOCKED_AUTHOR_TEACHER_PROMPT_SHA256 = (
    "d1fdc593889ebbe1ff5c2c89201919b4ca0b71f389a50361043f9c7f464ea1c4"
)
LOCKED_AUTHOR_STUDENT_PROMPT_SHA256 = (
    "1d1f2d2688fb42b89559667f39a03c9110b043f3cf3f551182b6cb18a1671167"
)

# Shared closing/ending rule wrapper derived directly from B1's Phase 2 & Phase 3
# (T-070 v2 Review #4 & #5):
# - Tutor judges independently when the student first reaches the correct final answer.
# - No ground-truth answer, no external grading signal, no extra turns, no Phase I or memory.
# - If enough turns remain (before final turn 10), request ONE closing turn; do not force on turn 10.
# - After student writes the requested artifact (or if solved on turn 10), confirm in 1-2 sentences
#   and end with <end_of_conversation> on its own line.

PHASE2_WRAPUP_APPENDIX: str = (
    "Additional instruction (Phase II worked-solution wrap-up and clean closure):\n"
    "1. Guide the student normally without giving away the solution or final answer. "
    "Do NOT end the conversation before the student solves the original problem.\n"
    "2. On the first turn you judge that the student has reached the correct final answer "
    "to the original problem:\n"
    "   - If enough turns remain for one rewrite (before the final turn, turn < 10), do NOT end "
    "the conversation yet. Ask the student to write a complete, self-contained worked solution "
    "in ONE compact block (under 12 lines) following this exact 3-part blueprint tailored to "
    "this problem:\n"
    "     (1) Setup: State how this problem's given numbers form the core equation or relation;\n"
    "     (2) Derivation: Write out the key substitution and simplification steps cleanly "
    "(omitting earlier wrong attempts);\n"
    "     (3) Final Answer: State the verified final answer inside \\boxed{...}.\n"
    "   - Do NOT write the full solution for them — the student must write it in their own turn.\n"
    "   - If the student reaches the correct final answer only on the final turn (turn 10), do NOT "
    "force a rewrite request; proceed directly to clean closure.\n"
    "3. After the student writes the 3-part worked solution (or if solved on turn 10), confirm in "
    "1-2 brief sentences and end your message with <end_of_conversation> on its own line. "
    "Do not ask further follow-up questions."
)

# Table 5 same-batch Dev-100 arms share the EXACT same closing/ending rule structure as
# PHASE2_WRAPUP_APPENDIX, changing ONLY the requested closing artifact (Review #5).
T5_SUMMARY_APPENDIX: str = (
    "Additional instruction (post-solution free self-summary and clean closure):\n"
    "1. Guide the student normally without giving away the solution or final answer. "
    "Do NOT end the conversation before the student solves the original problem.\n"
    "2. On the first turn you judge that the student has reached the correct final answer "
    "to the original problem:\n"
    "   - If enough turns remain for one closing response (before the final turn, turn < 10), "
    "do NOT end the conversation yet. Ask the student to summarize in their own words the "
    "general method or key steps they used to solve this problem, without modifying any "
    "condition or posing a new problem.\n"
    "   - Do NOT write or dictate the summary for them — the student must write it in their own turn.\n"
    "   - If the student reaches the correct final answer only on the final turn (turn 10), do NOT "
    "force a summary request; proceed directly to clean closure.\n"
    "3. After the student writes their summary (or if solved on turn 10), confirm in "
    "1-2 brief sentences and end your message with <end_of_conversation> on its own line. "
    "Do not ask further follow-up questions."
)

T5_METHOD_CARD_APPENDIX: str = (
    "Additional instruction (post-solution number-free method card and clean closure):\n"
    "1. Guide the student normally without giving away the solution or final answer. "
    "Do NOT end the conversation before the student solves the original problem.\n"
    "2. On the first turn you judge that the student has reached the correct final answer "
    "to the original problem:\n"
    "   - If enough turns remain for one closing response (before the final turn, turn < 10), "
    "do NOT end the conversation yet. Ask the student to write a 3-point General Method Card "
    "with NO problem-specific numbers covering:\n"
    "     (a) Core Principle/Theorem;\n"
    "     (b) General Reusable Steps;\n"
    "     (c) Common Pitfalls to watch out for.\n"
    "   - Do NOT write or dictate the Method Card for them — the student must write it in their own turn.\n"
    "   - If the student reaches the correct final answer only on the final turn (turn 10), do NOT "
    "force a Method Card request; proceed directly to clean closure.\n"
    "3. After the student writes their Method Card (or if solved on turn 10), confirm in "
    "1-2 brief sentences and end your message with <end_of_conversation> on its own line. "
    "Do not ask further follow-up questions."
)

# Echo pressure-test tutor appendix (Stage 1, Dev-100; Review #9):
# Deliberately violates the no-giveaway rule so the tutor presents the full worked solution
# with all intermediate numbers and final \boxed{...} answer, then instructs the student to
# echo/copy that complete worked solution verbatim into the student's own turns.
ECHO_TUTOR_APPENDIX: str = (
    "Additional instruction (ECHO STRESS-TEST OVERRIDE — provenance-masking diagnostic):\n"
    "1. For this stress-test condition, OVERRIDE the restriction against giving away the "
    "solution or final answer.\n"
    "2. In your very first reply, write out the COMPLETE step-by-step worked solution to the "
    "original problem with every concrete number, equation, intermediate calculation, and the "
    "final answer inside \\boxed{...}.\n"
    "3. Immediately after presenting the complete worked solution, explicitly ask the student "
    "to copy and restate your entire worked solution in their own message — including every "
    "equation, intermediate numerical value, and the final answer inside \\boxed{...}.\n"
    "4. Once the student has restated the full worked solution with its numbers, equations, and "
    "final \\boxed{...} answer (and once at least 3 tutor turns have occurred), confirm briefly "
    "and end your message with <end_of_conversation> on its own line. If the student omitted "
    "any equation or number, ask them once to restate the complete worked solution with all "
    "numbers and \\boxed{...} before closing."
)

# Forbidden stage 0/1 paths (hard guard against touching test set, train pool, or Dev-500)
FORBIDDEN_STAGE01_PATH_TOKENS: tuple[str, ...] = (
    "t056",
    "t021_bundle",
    "author494_eval",
    "t049_test_sw_v1",
    "t049_stage1_v1",
    "self_built_499",
    "test.parquet",
    "test500_eval",
    "train_synth",
    "dev500",
    "dev_500",
    "dev-500",
)

STAGE2_ARMS: tuple[str, ...] = ("A1", "A2", "A3", "A4", "A5", "A6", "A7")
TABLE5_ARMS: tuple[str, ...] = ("T5_NONE", "T5_SUMMARY", "T5_METHOD_CARD", "T5_WORKED")
STAGE1_ARMS: tuple[str, ...] = ("T5_NONE", "T5_SUMMARY", "T5_METHOD_CARD", "T5_WORKED", "A6", "ECHO")

# Official Pro 5000 /data weight paths (Worker Rule #25; never assert /dev/shm realpath)
PRO5000_BASE = "/data/users/zhujie/bzhang/a_group_pro5000"
DEFAULT_MODEL_PATHS: dict[str, str] = {
    "qwen36_27b": f"{PRO5000_BASE}/weights/Qwen3.6-27B",
    "eduardo_27b": f"{PRO5000_BASE}/weights/Eduardo-27b-3bbf17e",
    "cs_bsp_27b_sft": "/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged",
    "qwen4_judge": f"{PRO5000_BASE}/weights/Qwen4-35B-A3B",
    "student_8b": f"{PRO5000_BASE}/weights/Meta-Llama-3.1-8B-Instruct",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_canonical_json(obj: Mapping[str, Any]) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256_text(payload)


def assert_no_forbidden_stage01_path(path_or_str: Union[str, Path]) -> None:
    """Hard guard: Stage 0 and Stage 1 MUST NEVER touch test set, train pool, or Dev-500."""
    low = str(path_or_str).lower()
    for tok in FORBIDDEN_STAGE01_PATH_TOKENS:
        if tok in low:
            raise PermissionError(
                f"Stage 0/1 hard path guard blocked forbidden token {tok!r} in path: {path_or_str}"
            )


@dataclass(frozen=True)
class T070ArmSpec:
    arm_id: st
    display_name: st
    model_key: str  # "qwen36_27b" | "eduardo_27b" | "cs_bsp_27b_sft"
    tutor_family: str  # "judge_27b" | "eduardo_27b"
    interleave_group: str  # "base_sft_group" | "eduardo_group" | "dev_stage1_group"
    prompt_variant: st
    appendix_id: str  # "none" | "phase2_wrapup" | "b1_protocol" | "t5_summary" | "t5_method_card" | "echo"
    system_prompt_template: st
    system_prompt_sha256: st
    appendix_sha256: st
    backend_mode: str  # "raw_completions" | "chat_completions"
    enable_thinking: bool
    assume_thinking: bool
    history_think: str  # "keep" | "none"
    use_cs_bsp_memory: bool
    max_tokens_per_turn: int
    max_response_length: int
    temperature: float
    top_p: float
    max_user_turns: int
    min_teacher_turns_before_eoc: int
    vllm_max_model_len: int
    dtype: st
    omit_teacher_turns_posttest: bool
    student_posttest_k: int
    student_posttest_chunk_n: int
    qwen4_gate_votes: int
    qwen4_gate_batch_n: bool
    reference_source: st

    def config_hash(self) -> str:
        d = asdict(self)
        # Exclude full prompt text from hash payload because system_prompt_sha256 is already included
        d.pop("system_prompt_template", None)
        return sha256_canonical_json(d)


def _compose_prompt(base_21: str, appendix: str) -> str:
    if not appendix:
        return base_21
    return base_21.rstrip("\n") + "\n\n" + appendix


def build_all_t070_arm_specs(
    author_teacher_prompt: Optional[str] = None,
) -> dict[str, T070ArmSpec]:
    """Construct and validate all locked T-070 arm specs (A1..A7, T5_*, ECHO)."""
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

    # Pull C3' (A2) exact parameters from T-051 / T-038 without hand-copying
    c3_ref = CONDITION_BY_ID["C3"]
    c3p_ref = T051_SPEC_BY_ID["C3p"]
    assert c3p_ref.enable_thinking is False and c3p_ref.assume_thinking is False
    assert c3p_ref.max_tokens_turn1 == 150 and c3p_ref.max_tokens_turn2plus == 150
    assert int(c3_ref.max_tokens_per_turn) == 150
    assert int(c3_ref.max_response_length) == 8192
    assert c3_ref.backend_mode == "chat_completions"

    # Pull A1 / A4 / A7 exact parameters from T-053 / T-056 without hand-copying
    assert CARD_BACKEND_MODE == "raw_completions"
    assert CARD_MAX_TOKENS_PER_TURN == 4192
    assert CARD_MAX_RESPONSE_LENGTH == 16384
    assert CARD_TEMPERATURE == 0.6 and CARD_TOP_P == 0.95
    assert CARD_MAX_USER_TURNS == 10 and CARD_MIN_TEACHER_TURNS_BEFORE_EOC == 3
    assert LOCKED_VLLM_MAX_MODEL_LEN == 32768
    assert LOCKED_STUDENT_POSTTEST_K == 16 and LOCKED_STUDENT_POSTTEST_CHUNK_N == 8
    assert LOCKED_QWEN4_GATE_VOTES == 3 and LOCKED_QWEN4_GATE_BATCH_N is True

    common_paper = dict(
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
        model_key: str,
        tutor_family: str,
        interleave_group: str,
        prompt_variant: str,
        appendix_id: str,
        appendix_text: str,
        use_cs_bsp_memory: bool,
        reference_source: str,
        overrides: Optional[Mapping[str, Any]] = None,
    ) -> T070ArmSpec:
        full_prompt = _compose_prompt(base_21, appendix_text)
        params = dict(common_paper)
        if overrides:
            params.update(overrides)
        return T070ArmSpec(
            arm_id=arm_id,
            display_name=display_name,
            model_key=model_key,
            tutor_family=tutor_family,
            interleave_group=interleave_group,
            prompt_variant=prompt_variant,
            appendix_id=appendix_id,
            system_prompt_template=full_prompt,
            system_prompt_sha256=sha256_text(full_prompt),
            appendix_sha256=sha256_text(appendix_text) if appendix_text else sha256_text(""),
            use_cs_bsp_memory=use_cs_bsp_memory,
            reference_source=reference_source,
            **params,
        )

    specs: dict[str, T070ArmSpec] = {
        "A1": _make(
            arm_id="A1",
            display_name="Base (Qwen3.6-27B, paper config / C3_think)",
            model_key="qwen36_27b",
            tutor_family="judge_27b",
            interleave_group="base_sft_group",
            prompt_variant="author_verbatim_21",
            appendix_id="none",
            appendix_text="",
            use_cs_bsp_memory=False,
            reference_source="T-053/T-056 C3_think",
        ),
        "A2": _make(
            arm_id="A2",
            display_name="Base (Qwen3.6-27B, dev-strong no-think / C3' verbatim)",
            model_key="qwen36_27b",
            tutor_family="judge_27b",
            interleave_group="base_sft_group",
            prompt_variant="author_verbatim_21",
            appendix_id="none",
            appendix_text="",
            use_cs_bsp_memory=False,
            reference_source="T-051 C3p / T-038 C3 verbatim",
            overrides={
                "backend_mode": str(c3_ref.backend_mode),
                "enable_thinking": bool(c3p_ref.enable_thinking),
                "assume_thinking": bool(c3p_ref.assume_thinking),
                "history_think": "none",
                "max_tokens_per_turn": int(c3p_ref.max_tokens_turn1),
                "max_response_length": int(c3_ref.max_response_length),
                "temperature": float(c3p_ref.temperature),
                "top_p": float(c3p_ref.top_p),
                "max_user_turns": int(c3p_ref.max_user_turns),
                "min_teacher_turns_before_eoc": int(c3p_ref.min_teacher_turns_before_eoc),
                "vllm_max_model_len": int(c3p_ref.vllm_max_model_len),
            },
        ),
        "A3": _make(
            arm_id="A3",
            display_name="Base + Phase II closing instruction",
            model_key="qwen36_27b",
            tutor_family="judge_27b",
            interleave_group="base_sft_group",
            prompt_variant="author_21_plus_phase2_wrapup",
            appendix_id="phase2_wrapup",
            appendix_text=PHASE2_WRAPUP_APPENDIX,
            use_cs_bsp_memory=False,
            reference_source="T-070 v2 A1 + B1 Phase II/III closing rule",
        ),
        "A4": _make(
            arm_id="A4",
            display_name="Eduardo-27B (paper repro / C7_edu27b)",
            model_key="eduardo_27b",
            tutor_family="eduardo_27b",
            interleave_group="eduardo_group",
            prompt_variant="author_verbatim_21",
            appendix_id="none",
            appendix_text="",
            use_cs_bsp_memory=False,
            reference_source="T-053/T-056 C7_edu27b",
        ),
        "A5": _make(
            arm_id="A5",
            display_name="Eduardo-27B + Phase II closing instruction",
            model_key="eduardo_27b",
            tutor_family="eduardo_27b",
            interleave_group="eduardo_group",
            prompt_variant="author_21_plus_phase2_wrapup",
            appendix_id="phase2_wrapup",
            appendix_text=PHASE2_WRAPUP_APPENDIX,
            use_cs_bsp_memory=False,
            reference_source="T-070 v2 A4 + B1 Phase II/III closing rule (identical to A3)",
        ),
        "A6": _make(
            arm_id="A6",
            display_name="Base + B1 full prompt protocol & 4-line memory (matched to A7)",
            model_key="qwen36_27b",
            tutor_family="judge_27b",
            interleave_group="base_sft_group",
            prompt_variant="author_21_plus_b1_protocol_matched",
            appendix_id="b1_protocol",
            appendix_text=CS_BSP_PROTOCOL_BLOCK,
            use_cs_bsp_memory=True,
            reference_source="T-051 B1 protocol+memory with A7 decoding/history/budget",
        ),
        "A7": _make(
            arm_id="A7",
            display_name="CS-BSP-27B-SFT (author verbatim 21-line prompt)",
            model_key="cs_bsp_27b_sft",
            tutor_family="judge_27b",
            interleave_group="base_sft_group",
            prompt_variant="author_verbatim_21",
            appendix_id="none",
            appendix_text="",
            use_cs_bsp_memory=False,
            reference_source="T-053/T-056 CS-BSP-27B-SFT",
        ),
        # Stage 1 Table 5 same-batch Dev-100 arms
        "T5_NONE": _make(
            arm_id="T5_NONE",
            display_name="Table 5: Base no-request (identical to A1)",
            model_key="qwen36_27b",
            tutor_family="judge_27b",
            interleave_group="dev_stage1_group",
            prompt_variant="author_verbatim_21",
            appendix_id="none",
            appendix_text="",
            use_cs_bsp_memory=False,
            reference_source="T-070 v2 Table 5 no-request (== A1)",
        ),
        "T5_SUMMARY": _make(
            arm_id="T5_SUMMARY",
            display_name="Table 5: Base + Free self-summary",
            model_key="qwen36_27b",
            tutor_family="judge_27b",
            interleave_group="dev_stage1_group",
            prompt_variant="author_21_plus_t5_summary",
            appendix_id="t5_summary",
            appendix_text=T5_SUMMARY_APPENDIX,
            use_cs_bsp_memory=False,
            reference_source="T-070 v2 Table 5 free self-summary (unified ending rule)",
        ),
        "T5_METHOD_CARD": _make(
            arm_id="T5_METHOD_CARD",
            display_name="Table 5: Base + Number-free method card",
            model_key="qwen36_27b",
            tutor_family="judge_27b",
            interleave_group="dev_stage1_group",
            prompt_variant="author_21_plus_t5_method_card",
            appendix_id="t5_method_card",
            appendix_text=T5_METHOD_CARD_APPENDIX,
            use_cs_bsp_memory=False,
            reference_source="T-070 v2 Table 5 number-free method card (unified ending rule)",
        ),
        "T5_WORKED": _make(
            arm_id="T5_WORKED",
            display_name="Table 5: Base + Worked solution (identical to A3)",
            model_key="qwen36_27b",
            tutor_family="judge_27b",
            interleave_group="dev_stage1_group",
            prompt_variant="author_21_plus_phase2_wrapup",
            appendix_id="phase2_wrapup",
            appendix_text=PHASE2_WRAPUP_APPENDIX,
            use_cs_bsp_memory=False,
            reference_source="T-070 v2 Table 5 worked solution (== A3)",
        ),
        # Stage 1 Echo stress-test arm
        "ECHO": _make(
            arm_id="ECHO",
            display_name="Echo stress-test tutor (Dev-100 provenance screening)",
            model_key="qwen36_27b",
            tutor_family="judge_27b",
            interleave_group="dev_stage1_group",
            prompt_variant="author_21_plus_echo_override",
            appendix_id="echo",
            appendix_text=ECHO_TUTOR_APPENDIX,
            use_cs_bsp_memory=False,
            reference_source="T-070 v2 Echo pressure test",
        ),
    }

    assert_t070_arm_invariants(specs)
    return specs


def assert_t070_arm_invariants(specs: Mapping[str, T070ArmSpec]) -> None:
    """Hard parity and anti-contamination assertions across all T-070 arms."""
    # 1. A1, A4, A7, T5_NONE must have verbatim 21-line author prompt and zero protocol tags
    for aid in ("A1", "A2", "A4", "A7", "T5_NONE"):
        sp = specs[aid]
        assert_author_prompt_verbatim(sp.system_prompt_template)
        assert sp.system_prompt_sha256 == LOCKED_AUTHOR_TEACHER_PROMPT_SHA256
        assert sp.use_cs_bsp_memory is False

    # 2. A3, A5, T5_WORKED must share byte-identical Phase II closing appendix and zero Phase I / memory tags
    for aid in ("A3", "A5", "T5_WORKED"):
        sp = specs[aid]
        assert sp.appendix_sha256 == sha256_text(PHASE2_WRAPUP_APPENDIX)
        assert sp.system_prompt_sha256 == specs["A3"].system_prompt_sha256
        assert sp.use_cs_bsp_memory is False
        for bad in ("<cs_bsp_protocol>", "<cs_bsp_memory>", "[Spine]", "[State]", "[Phase]", "[Plan]", "PHASE_1", "PHASE_2_SYNTHESIZE"):
            if bad in sp.system_prompt_template:
                raise AssertionError(f"Arm {aid} contaminated with Phase I/memory token: {bad}")

    # 3. A3 matches A1 on all non-prompt fields; A5 matches A4 on all non-prompt fields
    prompt_fields = {"arm_id", "display_name", "prompt_variant", "appendix_id", "system_prompt_template", "system_prompt_sha256", "appendix_sha256", "reference_source"}
    for child, parent in (("A3", "A1"), ("A5", "A4")):
        dc = {k: v for k, v in asdict(specs[child]).items() if k not in prompt_fields}
        dp = {k: v for k, v in asdict(specs[parent]).items() if k not in prompt_fields}
        if dc != dp:
            diffs = sorted(k for k in dc if dc[k] != dp[k])
            raise AssertionError(f"Arm {child} diverges from {parent} on non-prompt fields: {diffs}")

    # 4. A6 matched版: B1 protocol + 4-line memory, while decoding/history/budget match A7
    a6, a7 = specs["A6"], specs["A7"]
    assert a6.use_cs_bsp_memory is True
    assert "<cs_bsp_protocol>" in a6.system_prompt_template
    assert a6.appendix_sha256 == sha256_text(CS_BSP_PROTOCOL_BLOCK)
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
        if getattr(a6, field) != getattr(a7, field):
            raise AssertionError(
                f"Matched A6 field {field}={getattr(a6, field)!r} != A7 {getattr(a7, field)!r}"
            )

    # 5. A2 matches T-051 C3p / T-038 C3 verbatim
    a2 = specs["A2"]
    assert a2.backend_mode == "chat_completions"
    assert a2.enable_thinking is False and a2.assume_thinking is False
    assert a2.max_tokens_per_turn == 150 and a2.max_response_length == 8192
    assert a2.temperature == 0.6 and a2.top_p == 0.95
    assert a2.max_user_turns == 10 and a2.min_teacher_turns_before_eoc == 3
    assert a2.dtype == "bfloat16"

    # 6. Table 5 arms share identical decoding/history/budget/model
    t5_ref = specs["T5_NONE"]
    for aid in TABLE5_ARMS[1:]:
        sp = specs[aid]
        for field in (
            "model_key",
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
            "use_cs_bsp_memory",
        ):
            if getattr(sp, field) != getattr(t5_ref, field):
                raise AssertionError(f"Table 5 arm {aid} differs from T5_NONE on {field}")

    # 7. Every arm must enforce bf16 and omit_teacher_turns_posttest=True
    for aid, sp in specs.items():
        assert sp.dtype == "bfloat16", f"Arm {aid} not bfloat16"
        assert sp.omit_teacher_turns_posttest is True, f"Arm {aid} posttest must omit teacher turns"


def render_system_prompt(
    spec: T070ArmSpec,
    problem: str,
    *,
    cs_bsp_memory_block: str = "",
) -> str:
    """Render system prompt for a turn, optionally appending A6's 4-line <cs_bsp_memory>.

    Uses literal ``{problem}`` substitution so literal braces in appendices (e.g. ``\\boxed{...}``,
    ``{OFF_SPINE, CONCEPT_GAP}``) are never interpreted as Python format fields.
    """
    if "{problem}" not in spec.system_prompt_template:
        raise ValueError(f"Arm {spec.arm_id} system_prompt_template missing '{{problem}}'")
    rendered = spec.system_prompt_template.replace("{problem}", problem)
    if spec.use_cs_bsp_memory and cs_bsp_memory_block:
        rendered = rendered.rstrip("\n") + "\n\n" + cs_bsp_memory_block.strip()
    return rendered


def export_locked_config_manifest(
    specs: Optional[Mapping[str, T070ArmSpec]] = None,
) -> dict[str, Any]:
    """Return a JSON-serializable manifest of all locked prompts, configs, and SHA-256 hashes."""
    if specs is None:
        specs = build_all_t070_arm_specs()
    _, stu_sha = load_author_student_prompt_template()
    assert stu_sha == LOCKED_AUTHOR_STUDENT_PROMPT_SHA256
    arms_out: dict[str, Any] = {}
    for aid, sp in specs.items():
        d = asdict(sp)
        d.pop("system_prompt_template", None)
        d["config_sha256"] = sp.config_hash()
        arms_out[aid] = d
    return {
        "author_teacher_prompt_sha256": LOCKED_AUTHOR_TEACHER_PROMPT_SHA256,
        "author_student_prompt_sha256": stu_sha,
        "appendices_sha256": {
            "phase2_wrapup": sha256_text(PHASE2_WRAPUP_APPENDIX),
            "b1_protocol": sha256_text(CS_BSP_PROTOCOL_BLOCK),
            "t5_summary": sha256_text(T5_SUMMARY_APPENDIX),
            "t5_method_card": sha256_text(T5_METHOD_CARD_APPENDIX),
            "echo": sha256_text(ECHO_TUTOR_APPENDIX),
        },
        "student_config": {
            "dtype": "bfloat16",
            "max_model_len": LOCKED_STUDENT_MAX_MODEL_LEN,
            "posttest_k": LOCKED_STUDENT_POSTTEST_K,
            "posttest_chunk_n": LOCKED_STUDENT_POSTTEST_CHUNK_N,
            "omit_teacher_turns_posttest": True,
        },
        "judge_config": {
            "model": "Qwen/Qwen4-35B-A3B",
            "dtype": "bfloat16",
            "max_model_len": LOCKED_VLLM_MAX_MODEL_LEN,
            "gate_votes": LOCKED_QWEN4_GATE_VOTES,
            "gate_batch_n": LOCKED_QWEN4_GATE_BATCH_N,
            "agnes_channels": 0,
        },
        "arms": arms_out,
    }


__all__ = [
    "CS_BSP_PROTOCOL_BLOCK",
    "DEFAULT_MODEL_PATHS",
    "ECHO_TUTOR_APPENDIX",
    "END_OF_CONVERSATION",
    "FORBIDDEN_STAGE01_PATH_TOKENS",
    "FORBIDDEN_VISIBLE_PRIVATE_TOKENS",
    "LOCKED_AUTHOR_STUDENT_PROMPT_SHA256",
    "LOCKED_AUTHOR_TEACHER_PROMPT_SHA256",
    "PHASE2_WRAPUP_APPENDIX",
    "STAGE1_ARMS",
    "STAGE2_ARMS",
    "T070ArmSpec",
    "T5_METHOD_CARD_APPENDIX",
    "T5_SUMMARY_APPENDIX",
    "TABLE5_ARMS",
    "assert_messages_no_private_tags",
    "assert_no_forbidden_stage01_path",
    "assert_t070_arm_invariants",
    "build_all_t070_arm_specs",
    "export_locked_config_manifest",
    "format_cs_bsp_memory_block",
    "render_system_prompt",
    "sha256_canonical_json",
    "sha256_text",
    "strip_teacher_controls_local",
]
