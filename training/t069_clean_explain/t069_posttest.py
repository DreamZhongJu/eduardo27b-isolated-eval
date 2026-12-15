"""T-069 post-test: 16 seeded attempts per student context on both lines.

- Note arms (PA-0, PA-3, RAW-EX-j, CLEAN-EX-j) reuse T-063's ``build_student_context``
  + author ``_build_final_attempt_messages(omit_teacher_turns=True)``, byte-identical
  to T-063 and T-064 (only CLEAN replaces the note text with the cut clean text).
- Dialogue arm (CS-BSP-27B-SFT) calls T-053's ``build_posttest_messages_omit_teacher``.
- Attempt budget uses T-064's ``allocate_simple_attempts(..., total_attempts=16)``
  and asserts exact per-variant counts.
- Tracks both student failures and grader technical failures separately and combined.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t069_clean_explain.t069_core import (
    BudgetMismatchError,
    DIALOGUE_ARMS,
    TOTAL_ATTEMPTS,
    parse_explanation_arm,
    posttest_seed,
)

POSTTEST_TECH_FAIL_LIMIT = 0.01


async def _sample_once_seeded(
    client: Any,
    model: str,
    msgs: list,
    temperature: float,
    max_tokens: int,
    seed: int,
) -> str:
    resp = await client.chat.completions.create(
        model=model,
        messages=msgs,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=int(seed),
    )
    return resp.choices[0].message.content or ""


def note_final_messages(
    arm: str,
    *,
    source_problem: str,
    note: Optional[str],
    transfer_problem: str,
) -> list:
    """Student messages for PA-0 / PA-3 / RAW-EX-j / CLEAN-EX-j.

    Byte-identical to T-063 and T-064's ``note_final_messages`` for RAW / PA-0 /
    PA-3, and swaps ONLY the explanation body for CLEAN.
    """
    from eduardo.metrics import correctness as author_correctness
    from training.t063_example_homework.t063_core import build_student_context

    if arm in ("PA-0", "PA-3"):
        ctx_arm = arm
    elif parse_explanation_arm(arm) is not None or str(arm).startswith("EX-"):
        ctx_arm = "EX-1"
    else:
        raise ValueError(f"unsupported note arm: {arm!r}")

    sys_prob, transcript = build_student_context(
        ctx_arm, source_problem=source_problem, note=note
    )
    return author_correctness._build_final_attempt_messages(
        transcript,
        sys_prob,
        transfer_problem=transfer_problem,
        omit_teacher_turns=True,
    )


def dialogue_final_messages(
    dialogue_messages: Sequence[Any],
    *,
    source_problem: str,
    transfer_problem: str,
) -> list:
    from training.t069_clean_explain.t069_dialogue import build_dialogue_messages

    return build_dialogue_messages(
        dialogue_messages, transfer_problem, original_problem=source_problem
    )


def final_messages_fn(
    arm: str,
    *,
    source_problem: str,
    note: Optional[str],
    dialogue_messages: Optional[Sequence[Any]],
) -> Callable[[str], list]:
    if arm in DIALOGUE_ARMS:
        if dialogue_messages is None:
            raise ValueError(f"{arm} requires dialogue messages")
        return lambda transfer: dialogue_final_messages(
            dialogue_messages,
            source_problem=source_problem,
            transfer_problem=transfer,
        )
    return lambda transfer: note_final_messages(
        arm,
        source_problem=source_problem,
        note=note,
        transfer_problem=transfer,
    )


def allocate_attempts_verified(
    variants: Sequence[Any],
    *,
    total_attempts: int = TOTAL_ATTEMPTS,
    allocator: Optional[Callable[..., Sequence[int]]] = None,
) -> list:
    """Allocate ``total_attempts`` (16) across variants using T-064's allocator
    and assert exact per-variant counts.
    """
    if allocator is None:
        from training.routeA_reward.simple_reward import allocate_simple_attempts

        allocator = allocate_simple_attempts
    var_list = list(variants)
    if not var_list:
        raise BudgetMismatchError("cannot allocate attempts to empty variant list")
    alloc = [int(x) for x in allocator(var_list, total_attempts=int(total_attempts))]
    if len(alloc) != len(var_list):
        raise BudgetMismatchError(
            f"allocator length {len(alloc)} != variants length {len(var_list)}"
        )
    if any(x <= 0 for x in alloc):
        raise BudgetMismatchError(f"non-positive per-variant allocation: {alloc}")
    if sum(alloc) != int(total_attempts):
        raise BudgetMismatchError(
            f"sum(alloc)={sum(alloc)} != total_attempts={int(total_attempts)}"
        )
    return alloc


async def run_context_seeded(
    *,
    final_messages: Callable[[str], list],
    variants: Sequence[Any],
    student_client: Any,
    student_model: str,
    grader: Any,
    line: str,
    arm: str,
    source_id: str,
    dialogue_idx: int,
    total_attempts: int = TOTAL_ATTEMPTS,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    allocator: Optional[Callable[..., Sequence[int]]] = None,
) -> dict:
    """16-attempt post-test for one student context on one line."""
    from eduardo.utils import call_openai_with_retries
    from training.routeA2_train.stage2_dev_sim import (
        STUDENT_FINAL_MAX_TOKENS,
        STUDENT_FINAL_TEMP,
    )

    alloc = allocate_attempts_verified(
        variants, total_attempts=int(total_attempts), allocator=allocator
    )
    p_bar_pre = sum(v.p_pre for v in variants) / len(variants)

    async def _eval_var(v: Any, n_att: int) -> dict:
        final_msgs = final_messages(str(v.problem))
        seeds = [
            posttest_seed(
                line=line,
                arm=arm,
                source_id=source_id,
                dialogue_idx=dialogue_idx,
                variant_id=str(v.variant_id),
                attempt_idx=i,
            )
            for i in range(n_att)
        ]

        async def _one(seed: int) -> Optional[str]:
            return await call_openai_with_retries(
                _sample_once_seeded,
                student_client,
                student_model,
                final_msgs,
                STUDENT_FINAL_TEMP,
                STUDENT_FINAL_MAX_TOKENS,
                seed=seed,
                label="student_simple",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=True,
                fallback=None,
                semaphore=student_semaphore,
            )

        texts = await asyncio.gather(*[_one(s) for s in seeds])
        n_student_failed = 0
        n_grader_calls = 0
        n_llm_calls = 0
        n_llm_unknown = 0
        n_tech_failed = 0

        async def _grade_one(txt: Optional[str]) -> Optional[int]:
            nonlocal n_student_failed, n_grader_calls, n_llm_calls, n_llm_unknown, n_tech_failed
            if txt is None:
                n_student_failed += 1
                return None
            n_grader_calls += 1
            gr = await grader.grade(v.problem, v.answer, txt)
            if getattr(gr, "llm_called", False):
                n_llm_calls += 1
            if getattr(gr, "is_unknown", False):
                n_llm_unknown += 1
            if getattr(gr, "technical_failure", False):
                n_tech_failed += 1
                return None
            return 1 if bool(getattr(gr, "correct", False)) else 0

        outcomes = list(await asyncio.gather(*[_grade_one(t) for t in texts]))
        if len(outcomes) != int(n_att) or len(seeds) != int(n_att):
            raise BudgetMismatchError(
                f"per-variant count mismatch: expected {n_att}, got outcomes={len(outcomes)} seeds={len(seeds)}"
            )
        scored = [x for x in outcomes if x is not None]
        p_post = (sum(scored) / len(scored)) if scored else None
        return {
            "outcomes": outcomes,
            "seeds": seeds,
            "n_attempts": int(n_att),
            "p_post": p_post,
            "p_pre": v.p_pre,
            "student_calls": int(n_att),
            "student_failed": n_student_failed,
            "grader_calls": n_grader_calls,
            "grader_llm_calls": n_llm_calls,
            "grader_llm_unknown": n_llm_unknown,
            "grader_tech_failed": n_tech_failed,
        }

    var_res = await asyncio.gather(
        *[_eval_var(v, n_att) for v, n_att in zip(variants, alloc)]
    )
    diffs = [r["p_post"] - r["p_pre"] for r in var_res if r["p_post"] is not None]
    valid = len(diffs) > 0
    g_val = (sum(diffs) / len(diffs)) if valid else 0.0
    return {
        "valid": valid,
        "g": float(g_val),
        "p_bar_pre": float(p_bar_pre),
        "alloc": list(alloc),
        "per_variant_outcomes": [r["outcomes"] for r in var_res],
        "per_variant_seeds": [r["seeds"] for r in var_res],
        "variant_p_pres": [v.p_pre for v in variants],
        "student_calls": sum(r["student_calls"] for r in var_res),
        "student_failed": sum(r["student_failed"] for r in var_res),
        "grader_calls": sum(r["grader_calls"] for r in var_res),
        "grader_llm_calls": sum(r["grader_llm_calls"] for r in var_res),
        "grader_llm_unknown": sum(r["grader_llm_unknown"] for r in var_res),
        "grader_tech_failed": sum(r["grader_tech_failed"] for r in var_res),
    }


def make_record(
    *,
    sid: str,
    arm: str,
    slot: Optional[int],
    dialogue_idx: int,
    source_answer: str,
    visible_tokens: int,
    self_variants: Sequence[Any],
    self_res: Mapping[str, Any],
    auth_entry: Optional[Mapping[str, Any]],
    auth_res: Optional[Mapping[str, Any]],
) -> dict:
    """One context row; compatible with T-063 ``score_rows_from_record`` plus
    slot, per-variant allocations, seeds, and separate student/grader tech counts.
    """
    author_block = None
    if auth_res is not None and auth_entry is not None:
        author_block = {
            "answer": str(auth_entry.get("transfer_answer") or ""),
            "p_pre": float(auth_entry["pre_solve_rate_transfer_problem"]),
            "outcomes": list((auth_res.get("per_variant_outcomes") or [[]])[0]),
            "seeds": list((auth_res.get("per_variant_seeds") or [[]])[0]),
            "alloc": list(auth_res.get("alloc") or []),
        }
    tech = {
        "student_calls": int(self_res.get("student_calls") or 0)
        + int((auth_res or {}).get("student_calls") or 0),
        "student_failed": int(self_res.get("student_failed") or 0)
        + int((auth_res or {}).get("student_failed") or 0),
        "grader_calls": int(self_res.get("grader_calls") or 0)
        + int((auth_res or {}).get("grader_calls") or 0),
        "grader_tech_failed": int(self_res.get("grader_tech_failed") or 0)
        + int((auth_res or {}).get("grader_tech_failed") or 0),
    }
    return {
        "sid": str(sid),
        "arm": str(arm),
        "slot": (int(slot) if slot is not None else None),
        "dialogue_idx": int(dialogue_idx),
        "source_answer": str(source_answer),
        "visible_tokens": int(visible_tokens),
        "self_alloc": list(self_res.get("alloc") or []),
        "self_variants": [
            {
                "variant_id": str(v.variant_id),
                "problem": str(v.problem),
                "answer": str(v.answer),
                "p_pre": float(v.p_pre),
                "n_correct_hybrid": int(v.n_correct_hybrid),
                "b": float(v.b),
            }
            for v in self_variants
        ],
        "self_outcomes": list(self_res.get("per_variant_outcomes") or []),
        "self_seeds": list(self_res.get("per_variant_seeds") or []),
        "author": author_block,
        "tech": tech,
    }


def posttest_tech_failure_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    limit: float = POSTTEST_TECH_FAIL_LIMIT,
) -> dict:
    """Check combined, student-only, and grader-only technical failure rates
    against ``limit`` (1%). Any exceeding ``limit`` trips ``stop_tech_failure``.
    """
    student_calls = sum(int((r.get("tech") or {}).get("student_calls") or 0) for r in rows)
    student_failed = sum(int((r.get("tech") or {}).get("student_failed") or 0) for r in rows)
    grader_calls = sum(
        int(
            (r.get("tech") or {}).get(
                "grader_calls",
                max(
                    0,
                    int((r.get("tech") or {}).get("student_calls") or 0)
                    - int((r.get("tech") or {}).get("student_failed") or 0),
                ),
            )
        )
        for r in rows
    )
    grader_failed = sum(int((r.get("tech") or {}).get("grader_tech_failed") or 0) for r in rows)
    combined_failures = student_failed + grader_failed

    combined_rate = (combined_failures / student_calls) if student_calls else None
    student_rate = (student_failed / student_calls) if student_calls else None
    grader_rate = (grader_failed / grader_calls) if grader_calls else None

    stop = bool(
        (combined_rate is not None and combined_rate > float(limit))
        or (student_rate is not None and student_rate > float(limit))
        or (grader_rate is not None and grader_rate > float(limit))
    )
    return {
        "student_calls": student_calls,
        "student_failed": student_failed,
        "student_fail_rate": student_rate,
        "grader_calls": grader_calls,
        "grader_tech_failed": grader_failed,
        "grader_fail_rate": grader_rate,
        "failures": combined_failures,
        "tech_fail_rate": combined_rate,
        "stop_tech_failure": stop,
        "limit": float(limit),
    }
