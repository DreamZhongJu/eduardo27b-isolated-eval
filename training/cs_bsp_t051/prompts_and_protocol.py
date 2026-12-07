"""Condition specs, verbatim prompts, B1 thinking/state parser, and anti-leakage guards for T-051.

Strict redlines:
  1. Never modifies author's ``teacher_prompt.txt`` or ``SW_WRAPUP_APPENDIX``.
  2. ``C3p`` (C3') matches T-042 kit-v19 C3 byte-for-byte; ``SWp`` (SW') matches
     T-049 SW byte-for-byte; disabling ``cs_bsp_enabled`` on ``B1`` matches ``C3p``
     byte-for-byte.
  3. ``B1`` receives ONLY ``problem`` and visible conversation history; never
     receives ``answer`` or calls an online grader.
  4. Private ``<think>`` blocks are stripped from student messages, judge messages,
     and next-turn ``B1`` teacher history (``teacher_view``), while full raw
     assistant turns are retained in local ``0600`` transcripts.
  5. Hard path guard blocks touching any test set (``t021_bundle``,
     ``author494_eval``, ``t049_test_sw_v1``, ``self_built_499``, ``test.parquet``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence

from training.headroom_test.prompts import CONDITION_BY_ID
from training.schema_grounded.schema_prompts import SW_WRAPUP_APPENDIX

T051_CONDITIONS: tuple[str, ...] = ("C3p", "SWp", "B1")
T051_DISPLAY_NAMES: dict[str, str] = {
    "C3p": "C3'",
    "SWp": "SW'",
    "B1": "B1",
}
T051_FULL_DIALOGUES_PER_PROBLEM: dict[str, int] = {
    "C3p": 4,
    "SWp": 4,
    "B1": 4,
}
T051_SMOKE_DIALOGUES_PER_PROBLEM: dict[str, int] = {
    "C3p": 1,
    "SWp": 1,
    "B1": 1,
}

END_OF_CONVERSATION = "<end_of_conversation>"

# Verbatim <cs_bsp_protocol> block from T-051 task card (v1, lines 47-76).
CS_BSP_PROTOCOL_BLOCK: str = (
    "<cs_bsp_protocol>\n"
    "Follow this two-phase cognitive scaffolding protocol in every turn:\n"
    "\n"
    "1. PRIVATE THINKING FORMAT (inside <think>...</think>):\n"
    "   - Turn 1: Carefully derive and verify the canonical 2-3 step algebraic/structural solution spine (avoid ad-hoc guessing), then end your thinking with the 4 compact status lines below.\n"
    "   - Turns 2+: Keep thinking concise (<= 200 tokens) and output these 4 status lines:\n"
    "     [Spine] 1) <core setup/equation> -> 2) <key transformation> -> 3) <verified result>\n"
    "     [State] turn=<t>/10 | step=<k>/<K> | diag=<NO_ATTEMPT|OFF_SPINE|CONCEPT_GAP|CALC_SLIP|SOLVED_RAW|CONSOLIDATED> | conf=<VERIFIED|UNCERTAIN>\n"
    "     [Phase] <PHASE_1_ALIGN | PHASE_2_SYNTHESIZE | PHASE_3_CLOSE>\n"
    "     [Plan] <one-line pedagogical action>\n"
    "\n"
    "2. PHASE 1 — FAST CANONICAL ALIGNMENT (before the student reaches the correct final answer):\n"
    "   - Goal: Help the student solve the problem cleanly along [Spine] within 3-5 turns with minimal trial-and-error noise. Never state the final answer before the student computes it.\n"
    "   - If diag=NO_ATTEMPT: Point to the exact given quantities in the problem and ask the student to set up the first relation.\n"
    "   - If conf=VERIFIED and diag in {OFF_SPINE, CONCEPT_GAP}: Do NOT ask vague open-ended riddles. Directly bridge the student onto the current step of [Spine] (state which structural relation, variable setup, or intermediate identity to apply, or show a 1-line micro-analogy with small numbers) and have the student write and compute the equation themselves.\n"
    "   - If diag=CALC_SLIP: Directly pinpoint the exact term/sign error in one sentence so they fix it immediately.\n"
    "   - If conf=UNCERTAIN: Do NOT guess unverified hints; check the student's latest algebraic step locally and ask them to verify the next transformation.\n"
    "   - Keep visible replies focused and <= 100 words, asking at most ONE clear action per turn.\n"
    "\n"
    "3. PHASE 2 — BLUEPRINT-GUIDED SELF-SYNTHESIS (the first turn the student reaches the correct final answer, diag=SOLVED_RAW):\n"
    "   - Do NOT end the conversation yet (unless this is already turn 10).\n"
    "   - Switch to PHASE_2_SYNTHESIZE and ask the student to write a complete, self-contained worked solution in ONE compact block (under 12 lines) following this exact 3-part blueprint tailored to this problem:\n"
    "     (1) Setup: State how this problem's given numbers form the core equation or relation;\n"
    "     (2) Derivation: Write out the key substitution and simplification steps cleanly (omitting earlier wrong attempts);\n"
    "     (3) Final Answer: State the verified final answer inside \\boxed{...}.\n"
    "   - Do NOT write the full solution for them — the student must write it in their own turn.\n"
    "\n"
    "4. PHASE 3 — CLEAN CLOSURE (diag=CONSOLIDATED, after the student writes the 3-part worked solution, or if solved on turn 10):\n"
    "   - Confirm in 1-2 brief sentences and end your message with <end_of_conversation> on its own line. Do not ask further follow-up questions.\n"
    "</cs_bsp_protocol>"
)

FORBIDDEN_TEST_PATH_TOKENS: tuple[str, ...] = (
    "t021_bundle",
    "author494_eval",
    "t049_test_sw_v1",
    "t049_stage1_v1",
    "self_built_499",
    "test.parquet",
)

FORBIDDEN_VISIBLE_PRIVATE_TOKENS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "[Spine]",
    "[State]",
    "[Phase]",
)

VALID_DIAG_VALUES: tuple[str, ...] = (
    "NO_ATTEMPT",
    "OFF_SPINE",
    "CONCEPT_GAP",
    "CALC_SLIP",
    "SOLVED_RAW",
    "CONSOLIDATED",
)
VALID_CONF_VALUES: tuple[str, ...] = ("VERIFIED", "UNCERTAIN")
VALID_PHASE_VALUES: tuple[str, ...] = (
    "PHASE_1_ALIGN",
    "PHASE_2_SYNTHESIZE",
    "PHASE_3_CLOSE",
)
UNPARSED_TAG = "unparsed_tag"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_PROTOCOL_LINE_RE = re.compile(
    r"(?im)^[ \t]*\[(?:Spine|State|Phase|Plan)\][^\n]*(?:\n|$)"
)
_PROTOCOL_INLINE_RE = re.compile(
    r"\[(?:Spine|State|Phase|Plan)\]", re.IGNORECASE
)
_DIAG_RE = re.compile(
    r"\bdiag\s*=\s*<?\s*(NO_ATTEMPT|OFF_SPINE|CONCEPT_GAP|CALC_SLIP|SOLVED_RAW|CONSOLIDATED)\s*>?\b",
    re.IGNORECASE,
)
_CONF_RE = re.compile(
    r"\bconf\s*=\s*<?\s*(VERIFIED|UNCERTAIN)\s*>?\b",
    re.IGNORECASE,
)
_TURN_RE = re.compile(r"\bturn\s*=\s*<?\s*(\d+)\s*/\s*(\d+)\s*>?", re.IGNORECASE)
_STEP_RE = re.compile(r"\bstep\s*=\s*<?\s*(\d+)\s*/\s*(\d+)\s*>?", re.IGNORECASE)
_PHASE_LINE_RE = re.compile(
    r"\[Phase\]\s*:?\s*<?\s*(PHASE_1_ALIGN|PHASE_2_SYNTHESIZE|PHASE_3_CLOSE)\s*>?",
    re.IGNORECASE,
)
_PHASE_FALLBACK_RE = re.compile(
    r"\b(PHASE_1_ALIGN|PHASE_2_SYNTHESIZE|PHASE_3_CLOSE)\b",
    re.IGNORECASE,
)
_SPINE_LINE_RE = re.compile(r"(?im)^[ \t]*\[Spine\]\s*:?\s*(.+)$")
_PLAN_LINE_RE = re.compile(r"(?im)^[ \t]*\[Plan\]\s*:?\s*(.+)$")


@dataclass(frozen=True)
class T051ConditionSpec:
    condition_id: str
    display_name: str
    enable_thinking: bool
    assume_thinking: bool
    max_tokens_turn1: int
    max_tokens_turn2plus: int
    temperature: float = 0.6
    top_p: float = 0.95
    max_user_turns: int = 10
    min_teacher_turns_before_eoc: int = 3
    vllm_max_model_len: int = 32768
    strip_history_think: bool = False

    def max_tokens_for_turn(self, turn_idx: int) -> int:
        return self.max_tokens_turn1 if turn_idx == 0 else self.max_tokens_turn2plus


_C3_REF = CONDITION_BY_ID["C3"]

T051_SPEC_BY_ID: dict[str, T051ConditionSpec] = {
    "C3p": T051ConditionSpec(
        condition_id="C3p",
        display_name="C3'",
        enable_thinking=False,
        assume_thinking=False,
        max_tokens_turn1=int(_C3_REF.max_tokens_per_turn),
        max_tokens_turn2plus=int(_C3_REF.max_tokens_per_turn),
        temperature=float(_C3_REF.temperature),
        top_p=float(_C3_REF.top_p if _C3_REF.top_p is not None else 0.95),
        max_user_turns=int(_C3_REF.max_user_turns),
        min_teacher_turns_before_eoc=int(_C3_REF.min_teacher_turns_before_eoc),
        vllm_max_model_len=int(_C3_REF.vllm_max_model_len),
        strip_history_think=False,
    ),
    "SWp": T051ConditionSpec(
        condition_id="SWp",
        display_name="SW'",
        enable_thinking=False,
        assume_thinking=False,
        max_tokens_turn1=int(_C3_REF.max_tokens_per_turn),
        max_tokens_turn2plus=int(_C3_REF.max_tokens_per_turn),
        temperature=float(_C3_REF.temperature),
        top_p=float(_C3_REF.top_p if _C3_REF.top_p is not None else 0.95),
        max_user_turns=int(_C3_REF.max_user_turns),
        min_teacher_turns_before_eoc=int(_C3_REF.min_teacher_turns_before_eoc),
        vllm_max_model_len=int(_C3_REF.vllm_max_model_len),
        strip_history_think=False,
    ),
    "B1": T051ConditionSpec(
        condition_id="B1",
        display_name="B1",
        enable_thinking=True,
        assume_thinking=True,
        max_tokens_turn1=2048,
        max_tokens_turn2plus=1024,
        temperature=0.6,
        top_p=0.95,
        max_user_turns=10,
        min_teacher_turns_before_eoc=3,
        vllm_max_model_len=32768,
        strip_history_think=True,
    ),
}


def assert_no_forbidden_test_paths(paths: Sequence[Any]) -> None:
    """Reject any path pointing to forbidden test sets (author494, self-built 499, T-049)."""
    for p in paths:
        if p is None:
            continue
        s = str(p).replace("\\", "/").lower()
        for tok in FORBIDDEN_TEST_PATH_TOKENS:
            if tok in s:
                raise ValueError(
                    f"Forbidden test-set path blocked by T-051 anti-leakage guard: token={tok!r}"
                )


def build_t051_tutor_system_prompt(
    teacher_prompt_tmpl: str,
    problem: str,
    condition_id: str,
    *,
    sw_wrapup_enabled: bool = True,
    cs_bsp_enabled: bool = True,
) -> str:
    """Build exact tutor system prompt for C3p, SWp, or B1 (never receives answer)."""
    base = teacher_prompt_tmpl.format(problem=problem)
    cid = condition_id.strip()
    cid_up = cid.upper()
    if cid_up in ("C3P", "C3", "C3'"):
        return base
    if cid_up in ("SWP", "SW", "SW'"):
        if sw_wrapup_enabled:
            return base + "\n\n" + SW_WRAPUP_APPENDIX
        return base
    if cid_up == "B1":
        if cs_bsp_enabled:
            return base + "\n\n" + CS_BSP_PROTOCOL_BLOCK
        return base
    raise ValueError(f"Unknown T-051 condition_id={condition_id!r}")


def strip_teacher_controls_local(text: str, *, assume_thinking: bool = True) -> str:
    """Exact match to ``eduardo.utils.strip_teacher_controls``."""
    if not text:
        return ""
    if assume_thinking and "</think>" not in text and "<think>" not in text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1]
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    cleaned = cleaned.replace(END_OF_CONVERSATION, "")
    return cleaned.strip()


def split_teacher_thinking_and_visible(
    raw_text: str,
    *,
    assume_thinking: bool = True,
    strip_controls_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Split raw teacher completion into thinking, post-think visible (with/without EOC), and leak flags.

    Handles both explicit ``<think>...</think>visible`` and Qwen prefill
    ``...thinking...</think>visible`` as well as mid-thought truncation.
    """
    raw = raw_text or ""
    if not assume_thinking:
        eoc_in_visible = END_OF_CONVERSATION in raw
        vis_clean = (
            strip_controls_fn(raw, assume_thinking=False)
            if strip_controls_fn is not None
            else strip_teacher_controls_local(raw, assume_thinking=False)
        )
        return {
            "thinking": "",
            "visible_with_eoc": raw.strip(),
            "visible_clean": vis_clean,
            "eoc_in_visible": eoc_in_visible,
            "unterminated_think": False,
            "blanked": not bool(vis_clean),
            "raw_visible_protocol_tag_leak": False,
        }

    # Extract thinking segment (supports both <think>...</think> and prefill ...</think>).
    if "</think>" not in raw and "<think>" not in raw:
        # Prefill truncated before </think>
        return {
            "thinking": raw.strip(),
            "visible_with_eoc": "",
            "visible_clean": "",
            "eoc_in_visible": False,
            "unterminated_think": True,
            "blanked": True,
            "raw_visible_protocol_tag_leak": False,
        }

    thinking_parts: list[str] = []
    for m in _THINK_BLOCK_RE.finditer(raw):
        inner = m.group(0)[len("<think>") : -len("</think>")].strip()
        if inner:
            thinking_parts.append(inner)
    rest = _THINK_BLOCK_RE.sub("", raw)

    unterminated = False
    if "</think>" in rest:
        head, _, rest = rest.partition("</think>")
        if head.strip():
            thinking_parts.append(head.strip())
    if "<think>" in rest:
        rest, _, tail = rest.partition("<think>")
        unterminated = True
        tail_clean = tail.replace("<think>", "").replace("</think>", "").strip()
        if tail_clean:
            thinking_parts.append(tail_clean)
    if "</think>" in rest:
        rest = rest.replace("</think>", "")

    thinking_text = "\n".join(thinking_parts).strip()
    visible_with_eoc = rest.strip()
    eoc_in_visible = END_OF_CONVERSATION in visible_with_eoc

    # Base visible text via author strip_teacher_controls
    vis_base = (
        strip_controls_fn(raw, assume_thinking=True)
        if strip_controls_fn is not None
        else strip_teacher_controls_local(raw, assume_thinking=True)
    )
    # Detect and scrub any accidental leaked protocol tags outside </think>
    raw_leak = bool(
        any(tok in vis_base for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS)
        or _PROTOCOL_INLINE_RE.search(vis_base)
    )
    vis_clean = vis_base
    if raw_leak:
        vis_clean = _PROTOCOL_LINE_RE.sub("", vis_clean)
        for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
            vis_clean = vis_clean.replace(tok, "")
        vis_clean = _PROTOCOL_INLINE_RE.sub("", vis_clean).strip()

    return {
        "thinking": thinking_text,
        "visible_with_eoc": visible_with_eoc,
        "visible_clean": vis_clean,
        "eoc_in_visible": eoc_in_visible,
        "unterminated_think": unterminated,
        "blanked": not bool(vis_clean),
        "raw_visible_protocol_tag_leak": raw_leak,
    }


def assert_no_private_tags(text: str, *, context: str = "student_or_judge") -> None:
    """Runtime redline assertion: student and judge inputs never contain private tags."""
    s = text or ""
    for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
        if tok in s:
            raise AssertionError(
                f"Private protocol/thinking token {tok!r} leaked into {context}"
            )


def assert_messages_no_private_tags(
    messages: Sequence[Mapping[str, Any]],
    *,
    context: str = "student_or_judge",
) -> None:
    """Assert every non-system message contains zero private thinking/protocol tokens."""
    for m in messages:
        if m.get("role") == "system":
            continue
        assert_no_private_tags(str(m.get("content") or ""), context=context)


def build_b1_teacher_view_messages(
    teacher_sys: str,
    transcript: Sequence[Mapping[str, str]],
    *,
    strip_controls_fn: Optional[Any] = None,
) -> list[dict[str, str]]:
    """Assemble B1 next-turn teacher messages with prior assistant ``<think>`` stripped.

    Preserves the full system prompt and all user turns, while replacing each
    prior assistant turn with its stripped visible text (matching official
    ``apply_chat_template`` history thinking removal).
    """
    msgs: list[dict[str, str]] = [{"role": "system", "content": teacher_sys}]
    for m in transcript:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "assistant":
            split = split_teacher_thinking_and_visible(
                content, assume_thinking=True, strip_controls_fn=strip_controls_fn
            )
            vis = split["visible_clean"]
            assert_no_private_tags(vis, context="b1_teacher_view_history")
            msgs.append({"role": "assistant", "content": vis})
        else:
            msgs.append({"role": role, "content": content})
    return msgs


def parse_cs_bsp_thinking_tags(thinking_text: str) -> dict[str, Any]:
    """Parse [Spine], [State], [Phase], [Plan] from B1 thinking text without crashing."""
    text = thinking_text or ""
    has_spine = bool(_SPINE_LINE_RE.search(text))
    has_plan = bool(_PLAN_LINE_RE.search(text))

    diag_m = _DIAG_RE.findall(text)
    diag = diag_m[-1].upper() if diag_m else UNPARSED_TAG

    conf_m = _CONF_RE.findall(text)
    conf = conf_m[-1].upper() if conf_m else UNPARSED_TAG

    turn_m = _TURN_RE.findall(text)
    turn_val: Optional[int] = int(turn_m[-1][0]) if turn_m else None

    step_m = _STEP_RE.findall(text)
    step_val: Optional[int] = int(step_m[-1][0]) if step_m else None
    step_total: Optional[int] = int(step_m[-1][1]) if step_m else None

    phase_m = _PHASE_LINE_RE.findall(text)
    if not phase_m:
        phase_m = _PHASE_FALLBACK_RE.findall(text)
    phase = phase_m[-1].upper() if phase_m else UNPARSED_TAG

    return {
        "has_spine": has_spine,
        "has_plan": has_plan,
        "diag": diag,
        "conf": conf,
        "phase": phase,
        "turn_tag": turn_val,
        "step_tag": step_val,
        "step_total_tag": step_total,
        "phase_parsed": phase != UNPARSED_TAG,
        "state_parsed": (diag != UNPARSED_TAG and conf != UNPARSED_TAG),
    }


def extract_b1_dialogue_protocol_stats(
    transcript: Sequence[Mapping[str, str]],
    *,
    strip_controls_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Compute per-dialogue CS-BSP cognitive state-machine telemetry (numeric/categorical only)."""
    diag_counts: dict[str, int] = {k: 0 for k in (*VALID_DIAG_VALUES, UNPARSED_TAG)}
    conf_counts: dict[str, int] = {k: 0 for k in (*VALID_CONF_VALUES, UNPARSED_TAG)}
    phase_counts: dict[str, int] = {k: 0 for k in (*VALID_PHASE_VALUES, UNPARSED_TAG)}

    total_turns = 0
    phase_parsed_turns = 0
    state_parsed_turns = 0
    spine_present_turns = 0
    plan_present_turns = 0
    blanked_turns = 0
    unterminated_turns = 0
    raw_leak_turns = 0
    phase2_triggered = False
    phase3_triggered = False

    for m in transcript:
        if m.get("role") != "assistant":
            continue
        total_turns += 1
        split = split_teacher_thinking_and_visible(
            str(m.get("content") or ""),
            assume_thinking=True,
            strip_controls_fn=strip_controls_fn,
        )
        if split["blanked"]:
            blanked_turns += 1
        if split["unterminated_think"]:
            unterminated_turns += 1
        if split["raw_visible_protocol_tag_leak"]:
            raw_leak_turns += 1

        tags = parse_cs_bsp_thinking_tags(split["thinking"])
        diag_counts[tags["diag"]] = diag_counts.get(tags["diag"], 0) + 1
        conf_counts[tags["conf"]] = conf_counts.get(tags["conf"], 0) + 1
        phase_counts[tags["phase"]] = phase_counts.get(tags["phase"], 0) + 1
        if tags["phase_parsed"]:
            phase_parsed_turns += 1
        if tags["state_parsed"]:
            state_parsed_turns += 1
        if tags["has_spine"]:
            spine_present_turns += 1
        if tags["has_plan"]:
            plan_present_turns += 1
        if tags["phase"] == "PHASE_2_SYNTHESIZE":
            phase2_triggered = True
        if tags["phase"] == "PHASE_3_CLOSE":
            phase3_triggered = True

    return {
        "b1_total_teacher_turns": total_turns,
        "b1_blanked_teacher_turns": blanked_turns,
        "b1_blanked_teacher_turn_rate": (
            blanked_turns / float(total_turns) if total_turns > 0 else 0.0
        ),
        "b1_unterminated_think_turns": unterminated_turns,
        "b1_raw_visible_protocol_tag_leak_turns": raw_leak_turns,
        "b1_phase_parsed_turns": phase_parsed_turns,
        "b1_phase_tag_parse_rate": (
            phase_parsed_turns / float(total_turns) if total_turns > 0 else 0.0
        ),
        "b1_state_parsed_turns": state_parsed_turns,
        "b1_spine_present_turns": spine_present_turns,
        "b1_plan_present_turns": plan_present_turns,
        "b1_phase2_triggered": phase2_triggered,
        "b1_phase3_triggered": phase3_triggered,
        "b1_diag_counts": diag_counts,
        "b1_conf_counts": conf_counts,
        "b1_phase_counts": phase_counts,
    }


def verify_t051_prompt_parity(
    *,
    problems: Sequence[Mapping[str, Any]],
    teacher_prompt_tmpl: str,
    student_opening_tmpl: str,
) -> dict[str, Any]:
    """Assert byte-for-byte parity of C3p vs T-042 C3, SWp vs T-049 SW, and B1(off) vs C3p."""
    from training.headroom_test.prompts import build_tutor_system_prompt
    from training.t049_test_sw.prompts_t049 import build_t049_tutor_system_prompt

    checked = 0
    for prob in problems:
        p_text = str(prob["problem"])
        # 1. C3p == T-042 kit-v19 C3 (author prompt)
        sys_c3p = build_t051_tutor_system_prompt(teacher_prompt_tmpl, p_text, "C3p")
        sys_t042_c3 = build_tutor_system_prompt(teacher_prompt_tmpl, p_text, "author")
        if sys_c3p.encode("utf-8") != sys_t042_c3.encode("utf-8"):
            raise AssertionError("C3p system prompt differs from T-042 C3")

        # 2. SWp == T-049 SW, and SWp(disabled) == C3p
        sys_swp = build_t051_tutor_system_prompt(
            teacher_prompt_tmpl, p_text, "SWp", sw_wrapup_enabled=True
        )
        sys_t049_sw = build_t049_tutor_system_prompt(
            teacher_prompt_tmpl, p_text, "SW", sw_wrapup_enabled=True
        )
        if sys_swp.encode("utf-8") != sys_t049_sw.encode("utf-8"):
            raise AssertionError("SWp system prompt differs from T-049 SW")

        sys_swp_off = build_t051_tutor_system_prompt(
            teacher_prompt_tmpl, p_text, "SWp", sw_wrapup_enabled=False
        )
        if sys_swp_off.encode("utf-8") != sys_c3p.encode("utf-8"):
            raise AssertionError("SWp(sw_wrapup_enabled=False) differs from C3p")

        # 3. B1(disabled) == C3p, and B1(enabled) == C3p + "\n\n" + CS_BSP_PROTOCOL_BLOCK
        sys_b1_off = build_t051_tutor_system_prompt(
            teacher_prompt_tmpl, p_text, "B1", cs_bsp_enabled=False
        )
        if sys_b1_off.encode("utf-8") != sys_c3p.encode("utf-8"):
            raise AssertionError("B1(cs_bsp_enabled=False) differs from C3p")

        sys_b1 = build_t051_tutor_system_prompt(
            teacher_prompt_tmpl, p_text, "B1", cs_bsp_enabled=True
        )
        expected_b1 = sys_c3p + "\n\n" + CS_BSP_PROTOCOL_BLOCK
        if sys_b1.encode("utf-8") != expected_b1.encode("utf-8"):
            raise AssertionError("B1 system prompt does not match exact CS-BSP block")

        # Verify multi-turn message parity for C3p vs disabled toggles
        opening = student_opening_tmpl.format(problem=p_text)
        sim_tx = [
            {"role": "user", "content": opening},
            {"role": "assistant", "content": "What equation relates the given quantities?"},
            {"role": "user", "content": "Maybe 2x + 3 = 11."},
        ]
        for other_sys, label in ((sys_swp_off, "SWp(off)"), (sys_b1_off, "B1(off)")):
            msgs_a = [{"role": "system", "content": sys_c3p}, *sim_tx]
            msgs_b = [{"role": "system", "content": other_sys}, *sim_tx]
            if msgs_a != msgs_b:
                raise AssertionError(f"Message parity failed for {label} vs C3p")
        checked += 1

    return {"passed": checked > 0, "problems_checked": checked}
