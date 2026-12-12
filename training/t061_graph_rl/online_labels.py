"""Online per-turn labels for one training rollout -> one T-060 segment (no model is started here).

The chat backend and the grade function are injected, so the unit tests run without a server.
Labels use the hash-locked ``label_prompt.txt`` and the T-060 call policy (first call greedy, one
sampled retry, ``LABEL_MAX_ATTEMPTS = 2``). Spines are generated in Stage 1 and looked up here.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from training.t060_student_graph import qwen4_calls as qc
from training.t060_student_graph import student_graph as sg


async def build_rollout_segment(
    *,
    chat: qc.ChatFn,
    grade: qc.GradeFn,
    label_tmpl: str,
    spine_steps: Optional[Sequence[str]],
    problem: str,
    gold: str,
    messages: Sequence[Mapping[str, Any]],
    source_id: str,
    dialogue_idx: int,
    judge_teaching: str,
    judge_no_leak: str,
    label_concurrency: int = 4,
) -> dict[str, Any]:
    """Return ``{"seg": <T-060 segment>, "stats": {...}}``; no problem text leaves this function."""
    turns = sg.student_turns(messages or [])
    texts = [t for _, t in turns]
    outcomes: Counter = Counter()
    n_calls = 0
    labels: Optional[list[Optional[tuple[int, bool]]]] = None
    solved = [bool(grade(t, gold)) for t in texts]

    if spine_steps is not None and texts:
        sem = asyncio.Semaphore(max(1, int(label_concurrency)))

        async def one(t: int):
            async with sem:
                return await qc.label_turn(chat, label_tmpl, problem, list(spine_steps), texts[:t])

        res = await asyncio.gather(*[one(t) for t in range(1, len(texts) + 1)])
        labels = []
        for rec in res:
            outcomes.update(rec.get("outcomes") or [])
            n_calls += len(rec.get("outcomes") or [])
            lab = rec.get("label")
            labels.append(None if lab is None else (int(lab[0]), bool(lab[1])))

    rec = {
        "source_id": str(source_id),
        "dialogue_idx": int(dialogue_idx),
        "no_leak": judge_no_leak,
        "teaching": judge_teaching,
        # Not available for a training rollout (T-060 read them from its post-test file).
        "ever_solved": False,
        "worked_boxed_correct": False,
    }
    seg = sg.build_segment(
        rec,
        spine=(None if spine_steps is None else {"steps": list(spine_steps)}),
        labels=labels,
        solved=solved,
        tutor_before=[n for n, _ in turns],
        delta=None,
        metrics=None,
    )
    reason = seg.get("exclude_reason")
    stats = {
        "n_student_turns": len(turns),
        "n_label_calls": n_calls,
        "label_outcomes": dict(outcomes),
        "label_fail": int(reason == "label_fail"),
        "no_spine": int(reason == "no_spine"),
        "no_student_turn": int(reason == "no_student_turn"),
        "opening_ok": int(sg.opening_matches(messages or [], problem)) if problem else 0,
        "teach_rej": int(seg.get("teach_rej")),
        "reached_consolidated": int(bool(seg.get("reached_consolidated"))),
    }
    # Tutor turn (1-based) that precedes each student turn; step t belongs on tutor_before[t].
    return {"seg": seg, "stats": stats, "tutor_before": [n for n, _ in turns]}
