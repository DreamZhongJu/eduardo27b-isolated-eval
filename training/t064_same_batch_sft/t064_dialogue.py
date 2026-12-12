"""T-064 dialogue arms: the student post-test context is T-053's own builder.

Nothing in this module rebuilds the visible-turn cleaning or the final-attempt
assembly; it imports ``build_posttest_messages_omit_teacher`` from the T-053
code (kit v5, ``training/cs_bsp_t052/batch_n_clients.py``) and returns that
function's output unchanged.  The T-053 file is sha256-locked.
"""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any, Optional, Sequence

from training.t064_same_batch_sft.t064_core import (
    T053_BATCH_N_CLIENTS_REL,
    T053_BATCH_N_CLIENTS_SHA256,
    file_sha256,
)

T053_MODULE = "training.cs_bsp_t052.batch_n_clients"


def load_t053_module() -> Any:
    try:
        return import_module(T053_MODULE)
    except Exception as exc:  # noqa: BLE001 - missing T-053 code is a hard stop
        raise RuntimeError(
            "T-053 batch_n_clients is not importable; put the T-053 kit v5 root "
            "first on PYTHONPATH (T064_T053_CODE_ROOT)"
        ) from exc


def t053_builder_path(code_root: Any) -> Path:
    return Path(code_root) / T053_BATCH_N_CLIENTS_REL


def assert_t053_builder_locked(code_root: Any) -> str:
    """The file we call must be the audited T-053 delivery, byte for byte."""
    path = t053_builder_path(code_root)
    sha = file_sha256(path)
    if sha != T053_BATCH_N_CLIENTS_SHA256:
        raise RuntimeError(
            f"T-053 batch_n_clients sha256 mismatch: got {sha[:12]}..."
        )
    return sha


def build_dialogue_messages(
    dialogue_messages: Sequence[Any],
    transfer_problem: str,
    *,
    original_problem: str,
) -> list:
    """Final student messages for one T-053 dialogue, built by T-053's function."""
    mod = load_t053_module()
    return mod.build_posttest_messages_omit_teacher(
        dialogue_messages, transfer_problem, original_problem=original_problem
    )


def visible_dialogue_turns(dialogue_messages: Sequence[Any]) -> list:
    """The cleaned visible turns T-053 puts into the student context (for lengths)."""
    mod = load_t053_module()
    return mod.to_visible_judge_messages(dialogue_messages)


def count_dialogue_visible_tokens(
    dialogue_messages: Sequence[Any],
    count_tokens: Any,
) -> int:
    turns = visible_dialogue_turns(dialogue_messages)
    return int(sum(int(count_tokens(str(m.get("content") or ""))) for m in turns))
