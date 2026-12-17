"""Visible classroom transcript reconstruction and blind-item isolation checks.

Strictly reuses T-061 Stage 3 kit v6 (evaluation/app/protocol.py & stage3_runner.py)
visibility rules: strip_teacher_controls(..., assume_thinking=True).
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .constants import END_OF_CONVERSATION, STUDENT_OPENING_PREFIX

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_BLIND_ID_RE = re.compile(r"^BLIND-[0-9a-f]{16}$")
_FORBIDDEN_MARKERS = (
    "<think>",
    "</think>",
    END_OF_CONVERSATION,
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
)
_ALLOWED_BLIND_KEYS = frozenset({"blind_id", "problem", "turns"})
_ALLOWED_TURN_KEYS = frozenset({"turn_idx", "role", "text"})


class VisibilityError(ValueError):
    """Raised when a transcript cannot be safely reconstructed or leaks hidden state."""


def strip_teacher_controls(text: str, assume_thinking: bool = True) -> str:
    """Remove ``<end_of_conversation>`` and private thinking from a teacher message.

    Exact match to T-061 Stage 3 kit v6 (eduardo.utils / evaluation/app/protocol.py).
    """
    if not text:
        return text
    if assume_thinking and "</think>" not in text and "<think>" not in text:
        return ""
    text = _THINK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    text = text.replace(END_OF_CONVERSATION, "")
    return text.strip()


def assert_no_hidden_residuals(text: str, *, context: str) -> None:
    """Ensure no thinking tags or control tokens remain in visible text."""
    if not isinstance(text, str):
        raise VisibilityError(f"non-string text in {context}")
    lowered = text.lower()
    for marker in _FORBIDDEN_MARKERS:
        if marker in lowered:
            raise VisibilityError(
                f"forbidden control/thinking residual ({marker}) in {context}"
            )


def reconstruct_visible_classroom(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[str, list[dict[str, Any]], dict[str, int]]:
    """Reconstruct what the student actually saw from a raw reward_view transcript.

    Returns (problem_text, visible_turns, aggregate_turn_stats).
    Never includes raw text or identifiers in exception messages.
    """
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        raise VisibilityError("messages must be a sequence")
    if len(messages) < 2:
        raise VisibilityError("messages must contain problem opener and at least 1 turn")

    first = messages[0]
    if not isinstance(first, Mapping):
        raise VisibilityError("messages[0] must be a mapping")
    if first.get("role") != "user":
        raise VisibilityError("messages[0] must have role 'user' (problem opener)")
    opener = first.get("content")
    if not isinstance(opener, str) or not opener.startswith(STUDENT_OPENING_PREFIX):
        raise VisibilityError("messages[0] does not match expected student opener prefix")

    problem = opener[len(STUDENT_OPENING_PREFIX) :].strip()
    if not problem:
        raise VisibilityError("empty problem statement after opener prefix")
    assert_no_hidden_residuals(problem, context="problem")

    turns: list[dict[str, Any]] = []
    empty_visible_teacher_turns = 0
    teacher_turns = 0
    student_turns = 0
    expected_raw_role = "assistant"

    for pos, msg in enumerate(messages[1:], start=1):
        if not isinstance(msg, Mapping):
            raise VisibilityError(f"messages[{pos}] must be a mapping")
        role = msg.get("role")
        if role == "system":
            raise VisibilityError(f"forbidden system message at messages[{pos}]")
        if role != expected_raw_role:
            raise VisibilityError(
                f"unexpected role order at messages[{pos}]: expected {expected_raw_role}"
            )
        raw_content = msg.get("content")
        if not isinstance(raw_content, str):
            raise VisibilityError(f"non-string content at messages[{pos}]")

        if role == "assistant":
            visible = strip_teacher_controls(raw_content, assume_thinking=True)
            assert_no_hidden_residuals(visible, context=f"teacher_turn_{pos}")
            if not visible:
                empty_visible_teacher_turns += 1
            teacher_turns += 1
            turns.append({"turn_idx": pos, "role": "teacher", "text": visible})
            expected_raw_role = "user"
        else:
            visible = raw_content.strip()
            assert_no_hidden_residuals(visible, context=f"student_turn_{pos}")
            student_turns += 1
            turns.append({"turn_idx": pos, "role": "student", "text": visible})
            expected_raw_role = "assistant"

    stats = {
        "teacher_turns": teacher_turns,
        "student_turns": student_turns,
        "empty_visible_teacher_turns": empty_visible_teacher_turns,
    }
    return problem, turns, stats


def validate_blind_item(item: Mapping[str, Any]) -> None:
    """Validate strict schema and isolation of a single blind packet item."""
    if not isinstance(item, Mapping):
        raise VisibilityError("blind item must be a mapping")
    keys = set(item.keys())
    if keys != _ALLOWED_BLIND_KEYS:
        extra = sorted(keys - _ALLOWED_BLIND_KEYS)
        missing = sorted(_ALLOWED_BLIND_KEYS - keys)
        raise VisibilityError(
            f"blind item key mismatch: extra={extra} missing={missing}"
        )

    blind_id = item["blind_id"]
    if not isinstance(blind_id, str) or not _BLIND_ID_RE.match(blind_id):
        raise VisibilityError("blind_id does not match neutral format BLIND-<16hex>")

    problem = item["problem"]
    if not isinstance(problem, str) or not problem.strip():
        raise VisibilityError("blind item problem must be non-empty string")
    assert_no_hidden_residuals(problem, context="blind_problem")

    turns = item["turns"]
    if not isinstance(turns, list) or not turns:
        raise VisibilityError("blind item turns must be non-empty list")

    expected_role = "teacher"
    for i, turn in enumerate(turns, start=1):
        if not isinstance(turn, Mapping) or set(turn.keys()) != _ALLOWED_TURN_KEYS:
            raise VisibilityError(f"blind turn {i} key mismatch")
        if turn["turn_idx"] != i or isinstance(turn["turn_idx"], bool):
            raise VisibilityError(f"blind turn {i} has non-sequential turn_idx")
        if turn["role"] != expected_role:
            raise VisibilityError(f"blind turn {i} role mismatch: expected {expected_role}")
        assert_no_hidden_residuals(turn["text"], context=f"blind_turn_{i}")
        expected_role = "student" if expected_role == "teacher" else "teacher"
