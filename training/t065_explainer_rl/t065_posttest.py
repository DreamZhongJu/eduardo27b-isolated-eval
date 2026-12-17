"""Shared T-065 post-test adapter (Stage 1 & Stage 2), per-variant k=8 budget.

Adapts T-063's single-line post-test contract and T-064's ``run_context_seeded``
pattern so both Stage 1 and Stage 2 call the real message builders, real
per-variant budget allocation (8*m for m self-built variants, 8 for author),
real student/grader loop, and ``t065|`` seeds.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t063_example_homework.t063_core import (
    build_final_messages,
    pa3_style_note_content,
)
from training.t064_same_batch_sft.t064_core import SFT_ARM
from training.t064_same_batch_sft.t064_dialogue import build_dialogue_messages
from training.t065_explainer_rl.t065_core import STUDENT_K, posttest_seed

STUDENT_FINAL_TEMP = 0.6
STUDENT_FINAL_MAX_TOKENS = 800


def build_t065_final_messages_fn(
    arm: str,
    *,
    source_problem: str,
    note: Optional[str],
    dialogue_messages: Optional[Sequence[Mapping[str, Any]]] = None,
    dialogue_msg_fn: Optional[Callable[..., list]] = None,
) -> Callable[[str], list]:
    """Build student final-attempt messages; student never sees teacher thinking."""
    if arm == SFT_ARM:
        if dialogue_messages is None:
            raise ValueError(f"{arm} requires dialogue_messages")
        if dialogue_msg_fn is not None:
            return lambda transfer: dialogue_msg_fn(dialogue_messages, transfer)
        return lambda transfer: build_dialogue_messages(
            dialogue_messages,
            source_problem=source_problem,
            transfer_problem=transfer,
        )
    if note is None:
        # PA-0: no note section
        return lambda transfer: build_final_messages(
            "PA-0",
            source_problem=source_problem,
            note=None,
            transfer_problem=transfer,
        )
    note_content = pa3_style_note_content(source_problem, note)
    return lambda transfer: build_final_messages(
        "PA-3",
        source_problem=source_problem,
        note=note_content,
        transfer_problem=transfer,
    )


async def _eval_single_line_seeded(
    *,
    final_messages_fn: Callable[[str], list],
    variants: Sequence[Any],
    student_client: Any,
    student_model: str,
    grader: Any,
    stage: str,
    line: str,
    arm: str,
    source_id: str,
    context_idx: int,
    attempts_per_variant: int = STUDENT_K,
    student_semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """Run ``attempts_per_variant`` seeded student attempts per variant on one line."""
    from training.routeA_reward.simple_reward import allocate_simple_attempts

    m = len(variants)
    if m == 0:
        raise ValueError(f"{line} has zero variants for {source_id}")
    total_budget = int(attempts_per_variant) * m
    alloc = allocate_simple_attempts(list(variants), total_attempts=total_budget)
    if list(alloc) != [int(attempts_per_variant)] * m:
        raise RuntimeError(
            f"per-variant budget mismatch for {source_id} {line}: {alloc} != {[attempts_per_variant] * m}"
        )

    async def _eval_var(v: Any, n_att: int) -> dict[str, Any]:
        final_msgs = final_messages_fn(str(v.problem))
        seeds = [
            posttest_seed(
                stage=stage,
                line=line,
                arm=arm,
                sid=source_id,
                context_idx=context_idx,
                variant_id=str(v.variant_id),
                attempt_idx=i,
            )
            for i in range(n_att)
        ]

        async def _one(seed: int) -> Optional[str]:
            async def _call() -> Optional[str]:
                resp = await student_client.chat.completions.create(
                    model=student_model,
                    messages=final_msgs,
                    temperature=STUDENT_FINAL_TEMP,
                    max_tokens=STUDENT_FINAL_MAX_TOKENS,
                    seed=seed,
                )
                return resp.choices[0].message.content

            try:
                if student_semaphore is not None:
                    async with student_semaphore:
                        return await _call()
                return await _call()
            except Exception:
                return None

        texts = await asyncio.gather(*[_one(s) for s in seeds])
        n_student_failed = 0
        n_tech_failed = 0

        async def _grade_one(txt: Optional[str]) -> Optional[int]:
            nonlocal n_student_failed, n_tech_failed
            if txt is None:
                n_student_failed += 1
                return None
            try:
                gr = await grader.grade(v.problem, v.answer, txt)
            except Exception:
                n_tech_failed += 1
                return None
            if getattr(gr, "technical_failure", False):
                n_tech_failed += 1
                return None
            return 1 if bool(getattr(gr, "correct", False)) else 0

        outcomes = list(await asyncio.gather(*[_grade_one(t) for t in texts]))
        valid_vals = [x for x in outcomes if x is not None]
        return {
            "variant_id": str(v.variant_id),
            "outcomes": outcomes,
            "seeds": seeds,
            "valid_count": len(valid_vals),
            "correct_count": sum(valid_vals),
            "student_calls": n_att,
            "student_failed": n_student_failed,
            "grader_tech_failed": n_tech_failed,
        }

    var_res = await asyncio.gather(*[_eval_var(v, n_att) for v, n_att in zip(variants, alloc)])
    return {
        "per_variant_outcomes": [r["outcomes"] for r in var_res],
        "per_variant_seeds": [r["seeds"] for r in var_res],
        "per_variant_valid_counts": [r["valid_count"] for r in var_res],
        "per_variant_correct_counts": [r["correct_count"] for r in var_res],
        "student_calls": sum(r["student_calls"] for r in var_res),
        "student_failed": sum(r["student_failed"] for r in var_res),
        "grader_tech_failed": sum(r["grader_tech_failed"] for r in var_res),
    }


async def run_t065_posttest(
    *,
    stage: str,
    arm: str,
    source_id: str,
    context_idx: int,
    source_problem: str,
    note: Optional[str],
    simple_vars: Sequence[Any],
    auth_var: Optional[Any],
    student_client: Any,
    student_model: str,
    grader: Any,
    dialogue_messages: Optional[Sequence[Mapping[str, Any]]] = None,
    dialogue_msg_fn: Optional[Callable[..., list]] = None,
    attempts_per_variant: int = STUDENT_K,
    student_semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """Run T-065 post-test across self_built and (optional) author lines."""
    msg_fn = build_t065_final_messages_fn(
        arm,
        source_problem=source_problem,
        note=note,
        dialogue_messages=dialogue_messages,
        dialogue_msg_fn=dialogue_msg_fn,
    )
    self_task = _eval_single_line_seeded(
        final_messages_fn=msg_fn,
        variants=simple_vars,
        student_client=student_client,
        student_model=student_model,
        grader=grader,
        stage=stage,
        line="self_built",
        arm=arm,
        source_id=source_id,
        context_idx=context_idx,
        attempts_per_variant=attempts_per_variant,
        student_semaphore=student_semaphore,
    )
    if auth_var is not None:
        auth_task = _eval_single_line_seeded(
            final_messages_fn=msg_fn,
            variants=[auth_var],
            student_client=student_client,
            student_model=student_model,
            grader=grader,
            stage=stage,
            line="author",
            arm=arm,
            source_id=source_id,
            context_idx=context_idx,
            attempts_per_variant=attempts_per_variant,
            student_semaphore=student_semaphore,
        )
        self_res, auth_res = await asyncio.gather(self_task, auth_task)
    else:
        self_res = await self_task
        auth_res = None

    total_calls = int(self_res["student_calls"]) + (int(auth_res["student_calls"]) if auth_res else 0)
    total_s_fail = int(self_res["student_failed"]) + (int(auth_res["student_failed"]) if auth_res else 0)
    total_g_fail = int(self_res["grader_tech_failed"]) + (int(auth_res["grader_tech_failed"]) if auth_res else 0)

    return {
        "self_outcomes": self_res["per_variant_outcomes"],
        "self_seeds": self_res["per_variant_seeds"],
        "self_valid_counts": self_res["per_variant_valid_counts"],
        "self_correct_counts": self_res["per_variant_correct_counts"],
        "author": {
            "answer": str(auth_var.answer),
            "p_pre": float(auth_var.p_pre),
            "outcomes": auth_res["per_variant_outcomes"][0],
            "seeds": auth_res["per_variant_seeds"][0],
            "valid_count": auth_res["per_variant_valid_counts"][0],
            "correct_count": auth_res["per_variant_correct_counts"][0],
        }
        if (auth_var is not None and auth_res is not None)
        else None,
        "student_calls": total_calls,
        "student_failed": total_s_fail,
        "grader_tech_failed": total_g_fail,
    }


def compare_posttest_correct_counts(
    serial_rows: Sequence[Mapping[str, Any]],
    concurrent_rows: Sequence[Mapping[str, Any]],
    *,
    stage: str = "stage1",
) -> dict[str, Any]:
    """Compare per-variant correct_count between serial and concurrent posttest outputs (0 text)."""

    def _key(r: Mapping[str, Any]) -> tuple[Any, ...]:
        if stage == "stage1":
            return (str(r["source_id"]), int(r["slot_idx"]))
        return (str(r["arm"]), str(r["sid"]), int(r.get("dialogue_idx") or 0))

    def _var_counts(r: Mapping[str, Any]) -> dict[str, int]:
        out: dict[str, int] = {}
        if stage == "stage1":
            for i, c in enumerate(r.get("self_correct_counts") or []):
                out[f"self_{i}"] = int(c)
            if r.get("author_correct_count") is not None:
                out["author"] = int(r["author_correct_count"])
        else:
            for sv, outs in zip(r.get("self_variants") or [], r.get("self_outcomes") or []):
                vid = str(sv.get("variant_id") or "")
                out[vid] = sum(1 for x in outs if x == 1)
            auth = r.get("author")
            if isinstance(auth, Mapping):
                out["author_transfer"] = sum(1 for x in (auth.get("outcomes") or []) if x == 1)
        return out

    s_map = {_key(r): r for r in serial_rows}
    c_map = {_key(r): r for r in concurrent_rows}
    all_keys = sorted(set(s_map) | set(c_map))
    missing = [k for k in all_keys if k not in s_map or k not in c_map]
    total_variants = 0
    exact_matches = 0
    mismatches: list[dict[str, Any]] = []
    for k in all_keys:
        if k not in s_map or k not in c_map:
            continue
        vc_s = _var_counts(s_map[k])
        vc_c = _var_counts(c_map[k])
        for vid in sorted(set(vc_s) | set(vc_c)):
            total_variants += 1
            cs = vc_s.get(vid)
            cc = vc_c.get(vid)
            if cs == cc:
                exact_matches += 1
            else:
                mismatches.append({"key": list(k), "variant_id": vid, "serial": cs, "concurrent": cc})
    return {
        "n_keys_serial": len(s_map),
        "n_keys_concurrent": len(c_map),
        "missing_keys_count": len(missing),
        "total_variant_pairs": total_variants,
        "exact_match_count": exact_matches,
        "mismatch_count": len(mismatches),
        "mismatches_ids_only": mismatches,
    }
