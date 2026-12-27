"""T-083: CS-BSP student diagnostic label intervention and cross-turn memory distance analysis.

v2 ("Only check if teacher's next utterance changes") + backward-compatible v1 implementation.
Read-only baseline: T-078 v6 (`314bdda`).
"""
from __future__ import annotations

from .config import (
    ACTION_LABELS,
    ALL_BRANCHES,
    NON_TERMINAL_DIAGS,
    T083_BASELINE_T078_COMMIT,
    T083_RUN_VERSION,
    T083_V2_RUN_VERSION,
    TERMINAL_DIAGS,
    V2_BRANCHES,
    VALID_DIAGS,
)

__all__ = [
    "ACTION_LABELS",
    "ALL_BRANCHES",
    "NON_TERMINAL_DIAGS",
    "T083_BASELINE_T078_COMMIT",
    "T083_RUN_VERSION",
    "T083_V2_RUN_VERSION",
    "TERMINAL_DIAGS",
    "V2_BRANCHES",
    "VALID_DIAGS",
]
