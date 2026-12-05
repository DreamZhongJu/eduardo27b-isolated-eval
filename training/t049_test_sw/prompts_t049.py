"""Condition specs and verbatim prompt builders for T-049 (C3, SW, C7).

Never modifies author's ``teacher_prompt.txt``, ``SW_WRAPUP_APPENDIX``,
student prompts, or judge prompts. Asserts byte-for-byte identity between
``SW(sw_wrapup_enabled=False)`` and ``C3``.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

from training.headroom_test.prompts import CONDITION_BY_ID, ConditionSpec
from training.schema_grounded.schema_prompts import SW_WRAPUP_APPENDIX

T049_CONDITIONS: tuple[str, ...] = ("C3", "SW", "C7")
T049_STAGE2_DIALOGUES_PER_PROBLEM: dict[str, int] = {
    "C3": 4,
    "SW": 4,
    "C7": 2,
}
T049_SMOKE_DIALOGUES_PER_PROBLEM: dict[str, int] = {
    "C3": 1,
    "SW": 1,
    "C7": 1,
}

_C3_SPEC: ConditionSpec = CONDITION_BY_ID["C3"]
_SW_SPEC: ConditionSpec = replace(_C3_SPEC, condition_id="SW", prompt_variant="author_sw")
_C7_SPEC: ConditionSpec = CONDITION_BY_ID["C7"]

T049_SPEC_BY_ID: dict[str, ConditionSpec] = {
    "C3": _C3_SPEC,
    "SW": _SW_SPEC,
    "C7": _C7_SPEC,
}


def build_t049_tutor_system_prompt(
    teacher_prompt_tmpl: str,
    problem: str,
    condition_id: str,
    *,
    sw_wrapup_enabled: bool = True,
) -> str:
    """Render author's teacher prompt verbatim and append SW_WRAPUP_APPENDIX only for SW."""
    base = teacher_prompt_tmpl.format(problem=problem)
    cid = condition_id.strip().upper()
    if cid in ("C3", "C7"):
        return base
    if cid == "SW":
        if sw_wrapup_enabled:
            return base + "\n\n" + SW_WRAPUP_APPENDIX
        return base
    raise ValueError(f"Unknown T-049 condition_id={condition_id!r}")


def verify_sw_disabled_matches_c3_messages(
    *,
    problems: Sequence[Mapping[str, Any]],
    teacher_prompt_tmpl: str,
    student_opening_tmpl: str,
) -> dict[str, Any]:
    """Assert byte-for-byte tutor input identity between C3 and SW(sw_wrapup_enabled=False).

    Verifies both the initial turn-0 messages list and a multi-turn simulated
    dialogue transcript without printing any problem or dialogue text.
    """
    checked = 0
    for prob in problems:
        p_text = str(prob["problem"])
        sys_c3 = build_t049_tutor_system_prompt(teacher_prompt_tmpl, p_text, "C3")
        sys_sw_off = build_t049_tutor_system_prompt(
            teacher_prompt_tmpl, p_text, "SW", sw_wrapup_enabled=False
        )
        if sys_c3.encode("utf-8") != sys_sw_off.encode("utf-8"):
            raise AssertionError("SW(sw_wrapup_enabled=False) system prompt differs from C3")

        opening = student_opening_tmpl.format(problem=p_text)
        sim_transcript = [
            {"role": "user", "content": opening},
            {"role": "assistant", "content": "Try identifying the key equation first."},
            {"role": "user", "content": "Let me set x = 1 and check."},
        ]
        msgs_c3 = [{"role": "system", "content": sys_c3}, *sim_transcript]
        msgs_sw_off = [{"role": "system", "content": sys_sw_off}, *sim_transcript]
        if len(msgs_c3) != len(msgs_sw_off):
            raise AssertionError("Message count mismatch between C3 and SW(off)")
        for mc, ms in zip(msgs_c3, msgs_sw_off):
            if mc["role"] != ms["role"]:
                raise AssertionError("Role mismatch between C3 and SW(off)")
            if mc["content"].encode("utf-8") != ms["content"].encode("utf-8"):
                raise AssertionError("Byte mismatch in tutor messages between C3 and SW(off)")

        # Also check ConditionSpec rollout hyperparameters match C3 identically
        c3_s = T049_SPEC_BY_ID["C3"]
        sw_s = T049_SPEC_BY_ID["SW"]
        for field in (
            "tutor_family",
            "backend_mode",
            "enable_thinking",
            "assume_thinking",
            "max_tokens_per_turn",
            "max_response_length",
            "temperature",
            "top_p",
            "max_user_turns",
            "min_teacher_turns_before_eoc",
            "tensor_parallel_size",
            "vllm_max_model_len",
            "gpu_memory_utilization",
        ):
            if getattr(c3_s, field) != getattr(sw_s, field):
                raise AssertionError(f"ConditionSpec mismatch on {field} between C3 and SW")
        checked += 1

    return {
        "passed": checked > 0,
        "problems_checked": checked,
    }
