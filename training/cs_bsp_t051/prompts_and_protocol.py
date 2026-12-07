"""Condition specs, v2 verbatim prompts, cross-turn <cs_bsp_memory>, and anti-leakage guards for T-051 (kit-v3).

Strict redlines (T-051 v2 & Inbox #2):
  1. Never modifies author's ``teacher_prompt.txt`` or ``SW_WRAPUP_APPENDIX``.
  2. ``C3p`` (C3') matches T-042 kit-v19 C3 byte-for-byte; ``SWp`` (SW') matches
     T-049 SW byte-for-byte; disabling ``cs_bsp_enabled`` on ``B1`` matches ``C3p``
     byte-for-byte.
  3. ``B1`` receives ONLY ``problem`` and visible conversation history plus
     ``<cs_bsp_memory>`` parsed strictly from ``B1``'s own prior ``<think>`` turns;
     never receives ``answer`` or calls an online grader.
  4. Private ``<think>`` and ``<cs_bsp_memory>`` are stripped from student and
     judge messages; runtime assertions reject ``<think>``, ``</think>``,
     ``<cs_bsp_memory>``, ``[Spine]``, ``[State]``, ``[Phase]`` in student/judge inputs.
  5. B1 budgets: Turn 1 ``max_tokens=4096``, Turns 2..11 ``max_tokens=2048``.
     Truncations are NEVER silently retried or fallen back to no-thinking.
  6. Hard path guard blocks touching any test set (``t021_bundle``,
     ``author494_eval``, ``t049_test_sw_v1``, ``self_built_499``, ``test.parquet``).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence

from training.headroom_test.prompts import CONDITION_BY_ID
from training.schema_grounded.schema_prompts import SW_WRAPUP_APPENDIX

HERE = Path(__file__).resolve().parent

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

EXPECTED_QWEN36_27B_CHAT_TEMPLATE_SHA256 = (
    "1b8361565cc35d47551d342214cff341c0f1a9685ce529c7ce31de0ed3616248"
)
BUNDLED_QWEN36_CHAT_TEMPLATE_PATH = HERE / "qwen36_27b_chat_template.jinja"
LIVE_QWEN36_CHAT_TEMPLATE_PATH = Path("/dev/shm/zhujie_a_group/Qwen3.6-27B/chat_template.jinja")

# Verbatim v2 <cs_bsp_protocol> block from T-051 task card (v2, lines 47-76).
CS_BSP_PROTOCOL_BLOCK: str = (
    "<cs_bsp_protocol>\n"
    "Follow this two-phase cognitive scaffolding protocol in every turn:\n"
    "\n"
    "1. PRIVATE THINKING FORMAT (inside <think>...</think>):\n"
    "   - Turn 1: Carefully derive and verify the canonical 2-3 step algebraic/structural solution spine (avoid ad-hoc guessing), then end your thinking with the 4 compact status lines below.\n"
    "   - Turns 2+: Reuse [Spine] directly from <cs_bsp_memory> in the system prompt — do NOT re-solve the entire problem from scratch. FIRST output the 4 compact status lines below, then add at most <= 150 words of brief local verification of the student's latest step:\n"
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
    "<cs_bsp_memory>",
    "</cs_bsp_memory>",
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
_MEMORY_BLOCK_RE = re.compile(r"<cs_bsp_memory>.*?</cs_bsp_memory>", re.DOTALL | re.IGNORECASE)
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
_STATE_LINE_RE = re.compile(r"(?im)^[ \t]*\[State\]\s*:?\s*(.+)$")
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
    use_cs_bsp_memory: bool = False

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
        use_cs_bsp_memory=False,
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
        use_cs_bsp_memory=False,
    ),
    "B1": T051ConditionSpec(
        condition_id="B1",
        display_name="B1",
        enable_thinking=True,
        assume_thinking=True,
        max_tokens_turn1=4096,
        max_tokens_turn2plus=2048,
        temperature=0.6,
        top_p=0.95,
        max_user_turns=10,
        min_teacher_turns_before_eoc=3,
        vllm_max_model_len=32768,
        strip_history_think=True,
        use_cs_bsp_memory=True,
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
    """Split raw teacher completion into thinking, post-think visible (with/without EOC), and leak flags."""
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

    if "</think>" not in raw and "<think>" not in raw:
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

    vis_base = (
        strip_controls_fn(raw, assume_thinking=True)
        if strip_controls_fn is not None
        else strip_teacher_controls_local(raw, assume_thinking=True)
    )
    raw_leak = bool(
        any(tok in vis_base for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS)
        or _PROTOCOL_INLINE_RE.search(vis_base)
    )
    vis_clean = vis_base
    if raw_leak:
        vis_clean = _MEMORY_BLOCK_RE.sub("", vis_clean)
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


# --- Cross-turn <cs_bsp_memory> extraction, lock-first Spine & fallback update ---

def _sanitize_memory_value(val: str, max_chars: int = 240) -> str:
    s = " ".join((val or "").split())
    for bad in ("<think>", "</think>", "<cs_bsp_memory>", "</cs_bsp_memory>", END_OF_CONVERSATION):
        s = s.replace(bad, "")
    s = s.strip()
    if len(s) > max_chars:
        s = s[:max_chars].rstrip()
    return s


def create_empty_cs_bsp_memory() -> dict[str, Any]:
    """Initialize empty cross-turn CS-BSP compressed memory state."""
    return {
        "spine": None,
        "spine_locked_turn": None,
        "state": None,
        "phase": None,
        "plan": None,
        "last_updated_turn": None,
    }


def extract_cs_bsp_status_lines(thinking_text: str) -> dict[str, Optional[str]]:
    """Extract compact [Spine]/[State]/[Phase]/[Plan] lines from one B1 <think> turn."""
    text = thinking_text or ""

    spine_matches = _SPINE_LINE_RE.findall(text)
    spine_val = _sanitize_memory_value(spine_matches[-1]) if spine_matches else ""
    spine_line = f"[Spine] {spine_val}" if spine_val else None

    state_matches = _STATE_LINE_RE.findall(text)
    state_line: Optional[str] = None
    if state_matches:
        sv = _sanitize_memory_value(state_matches[-1])
        # Require at least diag= or conf= to treat as valid parsed [State]
        if sv and (_DIAG_RE.search(sv) or _CONF_RE.search(sv)):
            state_line = f"[State] {sv}"

    phase_matches = _PHASE_LINE_RE.findall(text)
    if not phase_matches:
        phase_matches = _PHASE_FALLBACK_RE.findall(text)
    phase_line = f"[Phase] {phase_matches[-1].upper()}" if phase_matches else None

    plan_matches = _PLAN_LINE_RE.findall(text)
    plan_val = _sanitize_memory_value(plan_matches[-1]) if plan_matches else ""
    plan_line = f"[Plan] {plan_val}" if plan_val else None

    return {
        "spine": spine_line,
        "state": state_line,
        "phase": phase_line,
        "plan": plan_line,
    }


def update_cs_bsp_memory(
    memory: Mapping[str, Any],
    thinking_text: str,
    *,
    turn_number: int,
) -> dict[str, Any]:
    """Update cross-turn <cs_bsp_memory> following T-051 v2 fallback rules.

    - ``[Spine]`` locks on the FIRST turn where it is successfully parsed (if Turn 1
      truncates, defers automatically to the first subsequent turn that parses [Spine]).
    - ``[State]``, ``[Phase]``, ``[Plan]`` keep the MOST RECENT parsed value; if the
      current turn truncates or fails to parse a field, the previous valid value is
      NEVER cleared.
    """
    updated = dict(memory)
    ext = extract_cs_bsp_status_lines(thinking_text)
    changed = False

    if updated.get("spine") is None and ext["spine"] is not None:
        updated["spine"] = ext["spine"]
        updated["spine_locked_turn"] = int(turn_number)
        changed = True

    for field in ("state", "phase", "plan"):
        if ext[field] is not None:
            updated[field] = ext[field]
            changed = True

    if changed:
        updated["last_updated_turn"] = int(turn_number)
    return updated


def format_cs_bsp_memory_block(memory: Optional[Mapping[str, Any]]) -> str:
    """Format non-empty compressed memory as ``<cs_bsp_memory>...</cs_bsp_memory>``."""
    if not memory:
        return ""
    lines = [
        str(memory[k])
        for k in ("spine", "state", "phase", "plan")
        if memory.get(k) is not None and str(memory.get(k)).strip()
    ]
    if not lines:
        return ""
    return "<cs_bsp_memory>\n" + "\n".join(lines) + "\n</cs_bsp_memory>"


def build_b1_teacher_view_messages(
    teacher_sys: str,
    transcript: Sequence[Mapping[str, str]],
    *,
    memory: Optional[Mapping[str, Any]] = None,
    strip_controls_fn: Optional[Any] = None,
) -> list[dict[str, str]]:
    """Assemble B1 next-turn teacher messages: inject ``<cs_bsp_memory>`` in system tail & strip history ``<think>``."""
    mem_block = format_cs_bsp_memory_block(memory)
    eff_sys = (teacher_sys + "\n\n" + mem_block) if mem_block else teacher_sys

    msgs: list[dict[str, str]] = [{"role": "system", "content": eff_sys}]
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


def resolve_qwen36_chat_template_path(
    preferred_path: Optional[Path] = None,
) -> Path:
    """Resolve real Qwen3.6-27B chat_template.jinja (live /dev/shm first, bundled fallback)."""
    candidates: list[Path] = []
    if preferred_path is not None:
        candidates.append(Path(preferred_path))
    candidates.append(LIVE_QWEN36_CHAT_TEMPLATE_PATH)
    candidates.append(BUNDLED_QWEN36_CHAT_TEMPLATE_PATH)
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Qwen3.6-27B chat_template.jinja not found in {candidates}")


def render_qwen36_chat_template(
    messages: Sequence[Mapping[str, str]],
    *,
    enable_thinking: bool = True,
    add_generation_prompt: bool = True,
    template_path: Optional[Path] = None,
    verify_bundled_parity: bool = True,
) -> str:
    """Render messages with the actual unmodified Qwen3.6-27B chat_template.jinja + chat_template_kwargs."""
    tpath = resolve_qwen36_chat_template_path(template_path)
    tmpl_bytes = tpath.read_bytes()
    actual_sha = hashlib.sha256(tmpl_bytes).hexdigest()
    if verify_bundled_parity and BUNDLED_QWEN36_CHAT_TEMPLATE_PATH.is_file():
        bundled_sha = hashlib.sha256(BUNDLED_QWEN36_CHAT_TEMPLATE_PATH.read_bytes()).hexdigest()
        if actual_sha != bundled_sha:
            raise ValueError(
                f"Live chat_template.jinja SHA-256 ({actual_sha}) != bundled ({bundled_sha})"
            )
    tmpl_str = tmpl_bytes.decode("utf-8")

    # Prefer HuggingFace transformers' native render_jinja_template when available
    try:
        from transformers.utils.chat_template_utils import render_jinja_template

        rendered_list, _ = render_jinja_template(
            conversations=[list(messages)],
            chat_template=tmpl_str,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
        return str(rendered_list[0])
    except ImportError:
        pass

    # Fallback: compile the EXACT unmodified chat_template.jinja with Jinja2 + {% generation %} extension
    import json
    from jinja2 import ext, nodes
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class _GenerationTagExtension(ext.Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.Scope(body, lineno=lineno)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[_GenerationTagExtension, "jinja2.ext.loopcontrols"],
    )

    def _raise_exception(msg: str) -> None:
        raise ValueError(msg)

    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
    tmpl = env.from_string(tmpl_str)
    return str(
        tmpl.render(
            messages=list(messages),
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    )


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
    turn1_unterminated = 0
    turn2plus_turns = 0
    turn2plus_unterminated = 0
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
            if total_turns == 1:
                turn1_unterminated += 1
            else:
                turn2plus_unterminated += 1
        if total_turns >= 2:
            turn2plus_turns += 1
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
        "b1_turn1_unterminated_turns": turn1_unterminated,
        "b1_turn2plus_teacher_turns": turn2plus_turns,
        "b1_turn2plus_unterminated_turns": turn2plus_unterminated,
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
        sys_c3p = build_t051_tutor_system_prompt(teacher_prompt_tmpl, p_text, "C3p")
        sys_t042_c3 = build_tutor_system_prompt(teacher_prompt_tmpl, p_text, "author")
        if sys_c3p.encode("utf-8") != sys_t042_c3.encode("utf-8"):
            raise AssertionError("C3p system prompt differs from T-042 C3")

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
            raise AssertionError("B1 system prompt does not match exact v2 CS-BSP block")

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
