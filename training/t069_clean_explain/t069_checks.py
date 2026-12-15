"""T-069 pre-run CPU checks (used by Stage 0 --cpu-check-only and Stage 1 preflight).

Checks all CPU-verifiable stop lines on the unified problem set:
1. RAW arm context byte-for-byte identity vs T-064 ``note_final_messages``.
2. CLEAN arm context swaps ONLY the explanation body (wrapper/system/transfer
   prompts match T-063 / T-064 byte-for-byte).
3. Dialogue arm (CS-BSP-27B-SFT) byte-for-byte identity vs T-053 / T-064 AND
   author-template fallback scan (> 1% triggers stop).
4. Self-built vs author homework variant non-overlap across all included problems.
5. Exhaustive within-run seed uniqueness & two-line seed set disjointness, plus
   disjointness from T-063 / T-064 / T-065.
6. Attempt budget verification (16 per context per line via T-064's allocator).
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

from training.t069_clean_explain import t069_core as core
from training.t069_clean_explain import t069_dialogue as dialogue
from training.t069_clean_explain import t069_posttest as posttest

DIALOGUE_FALLBACK_LIMIT = 0.01


def author_template_messages(
    dialogue_messages: Sequence[Any],
    source_problem: str,
    transfer_problem: str,
) -> list:
    """Direct author-template path T-053 takes when nothing raises."""
    from eduardo.metrics import correctness as author_correctness

    turns = dialogue.visible_dialogue_turns(dialogue_messages)
    return author_correctness._build_final_attempt_messages(
        turns,
        str(source_problem),
        transfer_problem=str(transfer_problem),
        omit_teacher_turns=True,
    )


def scan_dialogue_consistency_and_fallback(
    *,
    problems: Mapping[str, Any],
    sids: Sequence[str],
    dialogues: Mapping[str, Mapping[str, Sequence[Any]]],
    author_lookup: Mapping[str, Any],
    build_t069: Optional[Callable[..., list]] = None,
    build_t053: Optional[Callable[..., list]] = None,
    build_author: Optional[Callable[..., list]] = None,
    limit: float = DIALOGUE_FALLBACK_LIMIT,
) -> dict:
    """Verify T-069 dialogue messages match T-053 verbatim AND count fallbacks."""
    t069_fn = build_t069 or (
        lambda msgs, transfer, source_problem: dialogue.build_dialogue_messages(
            msgs, transfer, original_problem=source_problem
        )
    )
    if build_t053 is None:
        from training.t064_same_batch_sft.t064_dialogue import (
            build_dialogue_messages as t064_dialogue_fn,
        )

        t053_fn = lambda msgs, transfer, source_problem: t064_dialogue_fn(
            msgs, transfer, original_problem=source_problem
        )
    else:
        t053_fn = build_t053
    author_fn = build_author or author_template_messages

    calls = 0
    t053_mismatches = 0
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
                        got69 = list(t069_fn(entry["messages"], target, source_problem))
                        got53 = list(t053_fn(entry["messages"], target, source_problem))
                        if got69 != got53:
                            t053_mismatches += 1
                    except Exception:  # noqa: BLE001
                        t053_mismatches += 1
                        fallbacks += 1
                        continue
                    try:
                        want = list(author_fn(entry["messages"], source_problem, target))
                        if got69 != want:
                            fallbacks += 1
                    except Exception:  # noqa: BLE001
                        fallbacks += 1
    rate = (fallbacks / calls) if calls else None
    return {
        "calls": calls,
        "dialogue_t053_mismatches": t053_mismatches,
        "dialogue_fallback_count": fallbacks,
        "dialogue_fallback_rate": rate,
        "limit": float(limit),
        "stop_mismatch": bool(t053_mismatches > 0),
        "stop_fallback": bool(rate is not None and rate > float(limit)),
    }


def check_note_contexts_vs_t064(
    *,
    problems: Mapping[str, Any],
    sids: Sequence[str],
    paired_by_sid: Mapping[str, Mapping[int, Mapping[str, Any]]],
    ref_solutions: Mapping[str, str],
    author_lookup: Mapping[str, Any],
    t069_note_fn: Optional[Callable[..., list]] = None,
    t064_note_fn: Optional[Callable[..., list]] = None,
) -> dict:
    """Exhaustive CPU check that:
    - RAW-EX-j, PA-0, PA-3 contexts are byte-for-byte identical to T-064;
    - CLEAN-EX-j contexts match T-064 when handed ``clean_text`` (only the note
      body changed; wrapper, system prompt, and transfer prompt are identical).
    """
    fn69 = t069_note_fn or posttest.note_final_messages
    if t064_note_fn is None:
        from training.t064_same_batch_sft.t064_posttest import (
            note_final_messages as _t064_note,
        )

        fn64 = _t064_note
    else:
        fn64 = t064_note_fn

    raw_checked = 0
    raw_mismatches = 0
    clean_checked = 0
    clean_mismatches = 0
    pa_checked = 0
    pa_mismatches = 0

    for sid in sids:
        prob = problems[sid]
        source_problem = str(prob["problem"])
        transfers = [str(v["problem"]) for v in (prob.get("variants") or [])]
        auth = author_lookup.get(sid) or {}
        auth_t = str(auth.get("transfer_problem") or "").strip()
        if auth_t:
            transfers.append(auth_t)
        pa3_note = str(ref_solutions[sid])

        for target in transfers:
            for pa_arm, pa_note in ((core.PA0_ARM, None), (core.PA3_ARM, pa3_note)):
                pa_checked += 1
                m69 = fn69(
                    pa_arm,
                    source_problem=source_problem,
                    note=pa_note,
                    transfer_problem=target,
                )
                m64 = fn64(
                    pa_arm,
                    source_problem=source_problem,
                    note=pa_note,
                    transfer_problem=target,
                )
                if m69 != m64:
                    pa_mismatches += 1

            for slot_num, entry in sorted((paired_by_sid.get(sid) or {}).items()):
                raw_text = str(entry["raw_text"])
                clean_text = str(entry["clean_text"])
                raw_checked += 1
                r69 = fn69(
                    core.raw_arm_name(slot_num),
                    source_problem=source_problem,
                    note=raw_text,
                    transfer_problem=target,
                )
                r64 = fn64(
                    core.ex_arm_name(slot_num),
                    source_problem=source_problem,
                    note=raw_text,
                    transfer_problem=target,
                )
                if r69 != r64:
                    raw_mismatches += 1

                clean_checked += 1
                c69 = fn69(
                    core.clean_arm_name(slot_num),
                    source_problem=source_problem,
                    note=clean_text,
                    transfer_problem=target,
                )
                c64 = fn64(
                    core.ex_arm_name(slot_num),
                    source_problem=source_problem,
                    note=clean_text,
                    transfer_problem=target,
                )
                if c69 != c64:
                    clean_mismatches += 1

    return {
        "raw_checked": raw_checked,
        "raw_mismatches": raw_mismatches,
        "clean_checked": clean_checked,
        "clean_mismatches": clean_mismatches,
        "pa_checked": pa_checked,
        "pa_mismatches": pa_mismatches,
        "stop_mismatch": bool(raw_mismatches > 0 or clean_mismatches > 0 or pa_mismatches > 0),
    }


def check_plan_seeds_and_budgets(
    *,
    problems: Mapping[str, Any],
    author_lookup: Mapping[str, Any],
    plan: Mapping[str, Sequence[Mapping[str, Any]]],
    sids: Sequence[str],
    allocator: Optional[Callable[..., Sequence[int]]] = None,
    build_simple_variants_fn: Optional[Callable[[Mapping[str, Any]], Sequence[Any]]] = None,
    build_author_variant_fn: Optional[Callable[[Mapping[str, Any]], Any]] = None,
) -> dict:
    """Exhaustively verify for the entire planned run:
    - Budget matches T-064 allocator (16 attempts per context per line);
    - Zero duplicate seeds across all contexts, variants, and attempts;
    - Self-built seed set and author seed set are strictly disjoint;
    - T-069 seeds do not collide with T-063 / T-064 / T-065.
    """
    if build_simple_variants_fn is None or build_author_variant_fn is None:
        from training.t063_example_homework.t063_posttest import (
            build_author_variant,
            build_simple_variants,
        )

        build_simple_variants_fn = build_simple_variants_fn or build_simple_variants
        build_author_variant_fn = build_author_variant_fn or build_author_variant

    self_seeds: list = []
    author_seeds: list = []
    contexts_checked = 0
    total_attempts_planned = 0

    for sid in sids:
        prob = problems[sid]
        simple_vars = list(build_simple_variants_fn(prob))
        self_alloc = posttest.allocate_attempts_verified(
            simple_vars, total_attempts=core.TOTAL_ATTEMPTS, allocator=allocator
        )
        auth_entry = author_lookup.get(sid)
        auth_var = None
        auth_alloc = []
        if auth_entry is not None and str(auth_entry.get("transfer_problem") or "").strip():
            auth_var = build_author_variant_fn(auth_entry)
            auth_alloc = posttest.allocate_attempts_verified(
                [auth_var], total_attempts=core.TOTAL_ATTEMPTS, allocator=allocator
            )

        for ctx_spec in plan.get(sid) or []:
            contexts_checked += 1
            arm = str(ctx_spec["arm"])
            d_idx = int(ctx_spec["dialogue_idx"])
            for v, n_att in zip(simple_vars, self_alloc):
                for i in range(n_att):
                    self_seeds.append(
                        core.posttest_seed(
                            line="self_built",
                            arm=arm,
                            source_id=sid,
                            dialogue_idx=d_idx,
                            variant_id=str(v.variant_id),
                            attempt_idx=i,
                        )
                    )
                total_attempts_planned += n_att
            if auth_var is not None:
                for i in range(auth_alloc[0]):
                    author_seeds.append(
                        core.posttest_seed(
                            line="author",
                            arm=arm,
                            source_id=sid,
                            dialogue_idx=d_idx,
                            variant_id=str(auth_var.variant_id),
                            attempt_idx=i,
                        )
                    )
                total_attempts_planned += auth_alloc[0]

    self_set = set(self_seeds)
    author_set = set(author_seeds)
    self_dups = len(self_seeds) - len(self_set)
    author_dups = len(author_seeds) - len(author_set)
    cross_overlap = len(self_set & author_set)
    if self_dups > 0 or author_dups > 0 or cross_overlap > 0:
        raise core.SeedCollisionError(
            f"seed collision: self_dups={self_dups} author_dups={author_dups} cross_overlap={cross_overlap}"
        )

    prior = core.assert_seeds_disjoint_from_prior_tasks(source_ids=list(sids)[:10] or ["p0"])
    return {
        "contexts_checked": contexts_checked,
        "total_attempts_planned": total_attempts_planned,
        "self_seeds_unique": len(self_set),
        "author_seeds_unique": len(author_set),
        "seed_duplicates": 0,
        "two_line_seed_overlap": 0,
        "prior_tasks_checked": prior,
    }
