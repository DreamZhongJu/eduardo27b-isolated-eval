"""Step advantage on the pre-defined student progress ladder, and its mapping to tutor-turn tokens.

No state-transition graph and no shortest path are built anywhere here. Node distances are
``t060_student_graph.student_graph.all_distances`` (CONSOLIDATED 0 / SOLVED 1 / P_k 1+(K-k)); the
vendored step-advantage functions are used only for the step-level reward form and the
same-anchor within-group normalisation.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

from training.t060_student_graph import student_graph as sg

LADDER_ENDPOINT = sg.CONSOLIDATED
VETO_MODES = ("exclude", "zero_after")
MAX_STEPS = 32


class TurnAlignmentError(RuntimeError):
    pass


class SegmentTooLong(RuntimeError):
    pass


def ladder_distances() -> dict[str, int]:
    return sg.all_distances(LADDER_ENDPOINT)


# ------------------------------------------------------------------ node encoding (int-safe payloads)

NODES: tuple[str, ...] = tuple(
    [sg.p_node(k, big_k) for big_k in range(sg.K_MIN, sg.K_MAX + 1) for k in range(big_k)]
    + [sg.SOLVED, sg.CONSOLIDATED]
)
NODE_INDEX = {n: i + 1 for i, n in enumerate(NODES)}   # 0 is the pad / not-a-node sentinel
TUTOR_FIELD = 65536
ANCHOR_FIELD = 256


def encode_step(tutor_turn: int, anchor: str, nxt: str) -> int:
    a, b = NODE_INDEX.get(anchor), NODE_INDEX.get(nxt)
    if a is None or b is None:
        raise ValueError(f"unknown ladder node: {anchor!r} -> {nxt!r}")
    return int(tutor_turn) * TUTOR_FIELD + a * ANCHOR_FIELD + b


def decode_step(enc: int) -> tuple[int, str, str]:
    enc = int(enc)
    tutor = enc // TUTOR_FIELD
    a = (enc // ANCHOR_FIELD) % ANCHOR_FIELD
    b = enc % ANCHOR_FIELD
    if a == 0 or b == 0:
        raise ValueError(f"padded step slot decoded as a real step: {enc}")
    return tutor, NODES[a - 1], NODES[b - 1]


def encode_segment(steps: Sequence[tuple[int, str, str]], *, max_steps: int = MAX_STEPS) -> list[int]:
    if len(steps) > max_steps:
        raise SegmentTooLong(f"{len(steps)} steps > max_steps={max_steps}")
    out = [encode_step(t, a, b) for t, a, b in steps]
    return out + [0] * (max_steps - len(out))


# ------------------------------------------------------------------ A^G

def step_advantages_with_veto(
    segs: Sequence[Mapping[str, Any]], *, veto_mode: str = "exclude"
) -> list[list[float]]:
    """A^G per step, teaching-gate-vetoed segments held at 0.

    ``exclude`` drops a vetoed segment's steps before grouping, so it neither earns nor steers
    anyone else's normalisation; ``zero_after`` keeps it in the group and zeroes it afterwards.
    """
    if veto_mode not in VETO_MODES:
        raise ValueError(f"veto_mode must be one of {VETO_MODES}, got {veto_mode!r}")
    if veto_mode == "exclude":
        eff = [dict(s, steps=[]) if s.get("teach_rej") else dict(s) for s in segs]
        adv = sg.gp.step_advantages(eff, ladder_distances())
        return [[0.0] * len(s.get("steps") or []) if s.get("teach_rej") else adv[i]
                for i, s in enumerate(segs)]
    adv = sg.gp.step_advantages([dict(s) for s in segs], ladder_distances())
    return [[0.0] * len(a) if s.get("teach_rej") else [float(v) for v in a]
            for s, a in zip(segs, adv)]


def a_g_rows(rows: Sequence[Mapping[str, Any]], *, veto_mode: str = "exclude") -> list[list[float]]:
    """One A^G list per row. ``rows`` carry ``uid``, ``dialogue_idx``, ``steps``, ``teach_rej``."""
    segs = [
        {
            "source_id": str(r["uid"]),
            "dialogue_idx": int(r["dialogue_idx"]),
            "steps": list(r.get("steps") or []),
            "teach_rej": bool(r.get("teach_rej")),
            "excluded": not r.get("steps"),
        }
        for r in rows
    ]
    return step_advantages_with_veto(segs, veto_mode=veto_mode)


# ------------------------------------------------------------------ tutor-turn token spans

def tutor_spans_from_response_mask(response_mask: Any) -> list[tuple[int, int]]:
    """Contiguous runs of response_mask == 1, one run per tutor turn (half-open [start, end))."""
    mask = np.asarray(response_mask).reshape(-1)
    spans: list[tuple[int, int]] = []
    start: Optional[int] = None
    for i, v in enumerate(mask.tolist()):
        on = float(v) > 0.0
        if on and start is None:
            start = i
        elif not on and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(mask)))
    return spans


def compose_token_advantages(
    advantages: Any,
    spans: Sequence[Sequence[tuple[int, int]]],
    step_tutor_turns: Sequence[Sequence[int]],
    step_values: Sequence[Sequence[float]],
    w_g: float,
) -> Any:
    """``advantages[b, span] += w_g * A^G_t`` for the tutor turn that precedes student turn t.

    ``w_g == 0`` returns the input object untouched, so arm G at ``w_g = 0`` is bit-identical to
    arm B by construction. Steps recorded on tutor turn 0 (no tutor turn before that student
    turn) cannot be attributed to a token span and are skipped.
    """
    if float(w_g) == 0.0:
        return advantages
    arr = np.array(advantages, dtype=np.float64, copy=True)
    if arr.ndim != 2:
        raise ValueError(f"advantages must be 2-D (batch, tokens), got shape {arr.shape}")
    b = arr.shape[0]
    if not (len(spans) == len(step_tutor_turns) == len(step_values) == b):
        raise ValueError("per-sample lists must all have length == batch size")
    for i in range(b):
        row_spans = list(spans[i])
        for turn, val in zip(step_tutor_turns[i], step_values[i]):
            turn = int(turn)
            if turn <= 0:
                continue
            if turn > len(row_spans):
                raise TurnAlignmentError(
                    f"sample {i}: step attributed to tutor turn {turn}, only {len(row_spans)} spans"
                )
            s, e = row_spans[turn - 1]
            arr[i, s:e] += float(w_g) * float(val)
    return arr
