"""T-064 pre-release CPU checks (run before the GPU wait is armed).

1. ``dialogue_fallback_scan`` -- T-053's builder silently falls back to a
   student-only template when the author template raises.  For every problem,
   both dialogue arms, all four dialogues and every homework variant, build the
   messages with the author template directly and compare with T-053's output.
2. ``recompute_old_batch`` -- rerun the T-063 contrast on the pinned inputs and
   require the two receipt values (self-built cross-pick minus SFT ``+0.1463``,
   SFT self-built mean ``0.2794``) at four decimals.

Everything here is CPU only and prints counts only.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

from training.t064_same_batch_sft import t064_core as core
from training.t064_same_batch_sft import t064_dialogue as dialogue

DIALOGUE_FALLBACK_LIMIT = 0.01
OLD_BATCH_CROSS_MINUS_SFT = 0.1463
OLD_BATCH_SFT_SELF_MEAN = 0.2794
OLD_BATCH_DECIMALS = 4


def author_template_messages(
    dialogue_messages: Sequence[Any],
    source_problem: str,
    transfer_problem: str,
) -> list:
    """The author-template path T-053's builder takes when nothing raises."""
    from eduardo.metrics import correctness as author_correctness

    turns = dialogue.visible_dialogue_turns(dialogue_messages)
    return author_correctness._build_final_attempt_messages(
        turns,
        str(source_problem),
        transfer_problem=str(transfer_problem),
        omit_teacher_turns=True,
    )


def scan_dialogue_fallback(
    *,
    problems: Mapping[str, Any],
    sids: Sequence[str],
    dialogues: Mapping[str, Mapping[str, Sequence[Any]]],
    author_lookup: Mapping[str, Any],
    build_t053: Optional[Callable[..., list]] = None,
    build_author: Optional[Callable[..., list]] = None,
    limit: float = DIALOGUE_FALLBACK_LIMIT,
) -> dict:
    """Count contexts where T-053's output differs from the direct author template."""
    t053_fn = build_t053 or (
        lambda msgs, transfer, source_problem: dialogue.build_dialogue_messages(
            msgs, transfer, original_problem=source_problem
        )
    )
    author_fn = build_author or author_template_messages
    calls = 0
    fallbacks = 0
    for sid in sids:
        prob = problems[sid]
        source_problem = str(prob["problem"])
        transfers = [str(v["problem"]) for v in (prob.get("variants") or [])]
        auth = author_lookup.get(sid) or {}
        transfer = str(auth.get("transfer_problem") or "").strip()
        if transfer:
            transfers.append(transfer)
        for arm in core.DIALOGUE_ARMS:
            per_problem = (dialogues.get(arm) or {}).get(sid) or []
            for entry in per_problem:
                for target in transfers:
                    calls += 1
                    try:
                        got = t053_fn(entry["messages"], target, source_problem)
                        want = author_fn(entry["messages"], source_problem, target)
                        if list(got) != list(want):
                            fallbacks += 1
                    except Exception:  # noqa: BLE001 - any failure is a fallback
                        fallbacks += 1
    rate = (fallbacks / calls) if calls else None
    return {
        "calls": calls,
        "dialogue_fallback_count": fallbacks,
        "dialogue_fallback_rate": rate,
        "limit": float(limit),
        "stop": bool(rate is not None and rate > float(limit)),
    }


def recompute_old_batch(
    t063_scores: Mapping[str, Any],
    t053_scores: Mapping[str, Any],
    *,
    ex_arms: Sequence[str] = core.EX_ARMS,
    seed: int = core.DEFAULT_SEED,
    draws: int = core.DEFAULT_DRAWS,
) -> dict:
    """Rerun the T-063 contrast function on preloaded scores."""
    from training.t063_example_homework.t063_sft_compare import compare

    res = compare(t063_scores, t053_scores, ex_arms=ex_arms, draws=draws, seed=seed)
    cross = ((res.get("lines") or {}).get("self_built") or {}).get("cross_minus_sft") or {}
    cross_mean = cross.get("mean")
    sft_self_mean = res.get("sft_self_mean")
    ok = (
        cross_mean is not None
        and sft_self_mean is not None
        and abs(round(float(cross_mean), OLD_BATCH_DECIMALS) - OLD_BATCH_CROSS_MINUS_SFT) < 1e-9
        and abs(round(float(sft_self_mean), OLD_BATCH_DECIMALS) - OLD_BATCH_SFT_SELF_MEAN) < 1e-9
    )
    return {
        "old_batch_cross_minus_sft": (float(cross_mean) if cross_mean is not None else None),
        "old_batch_sft_self_mean": (float(sft_self_mean) if sft_self_mean is not None else None),
        "old_batch_n": int(res.get("n_intersection") or 0),
        "old_batch_ok": bool(ok),
    }


def recompute_old_batch_from_inputs(
    *,
    t063_records: Sequence[Mapping[str, Any]],
    t053_rows: Sequence[Mapping[str, Any]],
    score_fn: Any = None,
    ex_arms: Sequence[str] = core.EX_ARMS,
    seed: int = core.DEFAULT_SEED,
    draws: int = core.DEFAULT_DRAWS,
) -> dict:
    from training.t063_example_homework.t063_sft_compare import (
        load_t053_scores,
        load_t063_scores,
    )

    t063_scores = load_t063_scores(t063_records, score_fn=score_fn)
    t053_scores = load_t053_scores(t053_rows, arms=core.DIALOGUE_ARMS)
    return recompute_old_batch(
        t063_scores, t053_scores, ex_arms=ex_arms, seed=seed, draws=draws
    )
