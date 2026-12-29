"""Prompt builders for all 5 Item 131 arms (exact parity with T-049 pretest, T-042 PA-0, T-085 N)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from training.cs_bsp_t051.prompts_and_protocol import assert_messages_no_private_tags
from training.t085_attribution.posttest import (
    EXTRA_FORBIDDEN_POSTTEST_TOKENS,
    OMITTED_TURN_PLACEHOLDER,
    build_posttest_messages_N,
    load_student_posttest_prompts,
    render_final_posttest_prompt,
)
from training.item131_scorecard_zero.config import (
    ARM_EXAMPLE_ONLY,
    ARM_NO_NOTES,
    TRANSCRIPT_ARMS,
)

# Verbatim match to training.t049_test_sw.pretest.AUTHOR_SOLVE_PROMPT
AUTHOR_SOLVE_PROMPT: str = (
    "Solve the following math problem step by step. Put your final answer in \\boxed{{}}.\n\n"
    "Problem: {problem}"
)


def _assert_clean_messages(messages: Sequence[Mapping[str, str]], *, context: str) -> None:
    assert_messages_no_private_tags(messages, context=context)
    for m in messages:
        content = str(m.get("content", ""))
        for tok in EXTRA_FORBIDDEN_POSTTEST_TOKENS:
            if tok in content:
                raise AssertionError(f"Forbidden token {tok!r} leaked into {context}")


def build_no_notes_messages(transfer_problem: str) -> list[dict[str, str]]:
    """Pretest-format prompt: homework problem only, zero example problem, zero dialogue."""
    msgs = [{"role": "user", "content": AUTHOR_SOLVE_PROMPT.format(problem=str(transfer_problem))}]
    _assert_clean_messages(msgs, context="item131_no_notes")
    return msgs


def build_example_only_messages(
    original_problem: str,
    transfer_problem: str,
    *,
    prompts: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """PA-0 format prompt: example problem statement + homework problem, zero dialogue turns."""
    p = prompts if prompts is not None else load_student_posttest_prompts()
    msgs = [
        {"role": "system", "content": str(p["student_prompt"]).format(problem=str(original_problem))},
        {"role": "user", "content": render_final_posttest_prompt(str(transfer_problem), prompts=p)},
    ]
    _assert_clean_messages(msgs, context="item131_example_only")
    if len(msgs) != 2 or [m["role"] for m in msgs] != ["system", "user"]:
        raise AssertionError(f"Unexpected example_only message structure: {[m['role'] for m in msgs]}")
    return msgs


def build_arm_messages(
    *,
    arm: str,
    original_problem: str,
    transfer_problem: str,
    dialogue_messages: Sequence[Mapping[str, Any]] | None = None,
    require_author_module: bool = True,
) -> list[dict[str, str]]:
    """Dispatch message construction for any of the 5 Item 131 arms."""
    if arm == ARM_NO_NOTES:
        return build_no_notes_messages(transfer_problem)
    if arm == ARM_EXAMPLE_ONLY:
        return build_example_only_messages(original_problem, transfer_problem)
    if arm in TRANSCRIPT_ARMS:
        if dialogue_messages is None:
            raise ValueError(f"arm={arm!r} requires dialogue_messages")
        msgs = build_posttest_messages_N(
            dialogue_messages,
            str(transfer_problem),
            original_problem=str(original_problem),
            require_author_module=require_author_module,
        )
        _assert_clean_messages(msgs, context=f"item131_{arm}")
        # Verify teacher turns are replaced by "(hidden)" and no raw private tags survive
        if not any(m["role"] == "user" and m["content"] == OMITTED_TURN_PLACEHOLDER for m in msgs):
            has_teacher = any(
                str(m.get("role", "")) in ("assistant", "teacher")
                for m in dialogue_messages
                if str(m.get("role", "")) != "system"
            )
            if has_teacher:
                raise AssertionError(f"arm={arm!r} failed to mask teacher turns with {OMITTED_TURN_PLACEHOLDER!r}")
        return msgs
    raise ValueError(f"Unknown Item 131 arm: {arm!r}")
