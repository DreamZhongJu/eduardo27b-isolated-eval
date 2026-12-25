"""Shared A7-parity rollout, split-chunk posttest, and gate judging engine for T-081 Stage 1 & 3.

Directly invokes T-077 Stage 3 / T-053 / T-052 original functions (zero custom dialogue loops):
  - ``Fair27BArmSpec`` (training.cs_bsp_t053.fair_specs)
  - ``rollout_27b_dialogue`` (training.cs_bsp_t053.eval_dev100_27b)
  - ``build_posttest_messages_omit_teacher`` & ``call_student_batched_n`` (training.cs_bsp_t052.batch_n_clients)
  - ``Qwen4HybridGrader`` (training.cs_bsp_t051.qwen4_judges)
  - ``Qwen4BatchedGateJudge`` & ``to_visible_judge_messages`` (training.cs_bsp_t052.batch_n_clients)
  - ``score_dialogue_t051_parity`` (training.cs_bsp_t052.eval_dev100_4b)

Posttest storage rule (Inbox #6 Item 1):
  - Saves the two independent n=8 student requests separately as ``chunk_a`` and ``chunk_b``.
  - If ANY variant has fewer than 16 valid scored attempts (due to student request failure or
    grader technical failure), marks the dialogue ``posttest_tech_failed=True`` and ``tech_failed=True``
    so it is excluded from hard filtering.
"""
from __future__ import annotations

import asyncio
from typing import Any, Mapping, Optional, Sequence

from training.t081_rft_r2.anti_copy import compute_dialogue_tutor_prior_overlap
from training.t081_rft_r2.config import (
    LOCKED_TEACHER_PROMPT_SHA256,
    load_author_teacher_prompt_template_local,
)
from training.t081_rft_r2.leakage_rules import check_deterministic_leak


def build_a7_parity_spec(
    *,
    arm_id: str,
    model_path: str,
    tokenizer_path: str,
    api_base: str,
    served_model_name: str,
) -> Any:
    """Build a ``Fair27BArmSpec`` identical to T-077 Stage 3 A7 arm (stage3_runner.py:982-1007)."""
    from training.cs_bsp_t052.batch_n_clients import load_author_student_prompt_template
    from training.cs_bsp_t053.eval_dev100_27b import Fair27BArmSpec
    from training.routeA_reward.stage2_dev_sim import STUDENT_OPENING_TEMPLATE

    tmpl, tmpl_sha = load_author_teacher_prompt_template_local()
    if tmpl_sha != LOCKED_TEACHER_PROMPT_SHA256:
        raise ValueError(f"teacher_prompt_sha256 mismatch: {tmpl_sha}")
    stu_tmpl, stu_sha = load_author_student_prompt_template()

    return Fair27BArmSpec(
        arm_id=str(arm_id),
        display_name=str(arm_id),
        model_path=str(model_path),
        tokenizer_path=str(tokenizer_path),
        api_base=str(api_base),
        served_model_name=str(served_model_name),
        tutor_family="qwen36_27b",
        system_prompt_template=tmpl,
        system_prompt_sha256=tmpl_sha,
        student_prompt_template=stu_tmpl,
        student_prompt_sha256=stu_sha,
        student_opening_template=STUDENT_OPENING_TEMPLATE,
        history_think="keep",
        enable_thinking=True,
        temperature=0.6,
        top_p=0.95,
        max_user_turns=10,
        max_tokens_per_turn=4192,
        max_response_length=16384,
        student_posttest_k=16,
        student_posttest_chunk_n=8,
        omit_teacher_turns=True,
        gate_num_votes=3,
        gate_batch_n=True,
    )


async def evaluate_variants_split_chunks(
    *,
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    dialogue_messages: Sequence[Mapping[str, Any]],
    variants: Sequence[Mapping[str, Any]],
    original_problem: str,
    total_k: int = 16,
    chunk_n: int = 8,
    rr_offset: int = 0,
    student_semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """Run two independent n=8 student posttest requests per variant using the exact T-077/T-052
    request builders, saving ``chunk_a`` and ``chunk_b`` separately and enforcing >=16 valid scores.
    """
    from training.cs_bsp_t052.batch_n_clients import (
        STUDENT_FINAL_MAX_TOKENS,
        STUDENT_FINAL_TEMP,
        build_posttest_messages_omit_teacher,
        call_student_batched_n,
    )

    if not student_clients:
        raise ValueError("student_clients must be non-empty")
    if total_k != 16 or chunk_n != 8:
        raise ValueError(f"T-081 requires total_k=16, chunk_n=8; got {total_k}/{chunk_n}")

    async def _eval_one(idx: int, v: Mapping[str, Any]) -> dict[str, Any]:
        vid = str(v.get("variant_id", f"v{idx}"))
        client = student_clients[(rr_offset + idx) % len(student_clients)]
        msgs = build_posttest_messages_omit_teacher(
            dialogue_messages, str(v["problem"]), original_problem=original_problem
        )
        # Two independent n=8 requests (byte-identical to evaluate_student_variants_batched)
        res_a, res_b = await asyncio.gather(
            call_student_batched_n(
                client,
                model=student_model,
                messages=msgs,
                total_k=chunk_n,
                chunk_n=chunk_n,
                temperature=STUDENT_FINAL_TEMP,
                max_tokens=STUDENT_FINAL_MAX_TOKENS,
                semaphore=student_semaphore,
            ),
            call_student_batched_n(
                client,
                model=student_model,
                messages=msgs,
                total_k=chunk_n,
                chunk_n=chunk_n,
                temperature=STUDENT_FINAL_TEMP,
                max_tokens=STUDENT_FINAL_MAX_TOKENS,
                semaphore=student_semaphore,
            ),
        )

        gt = str(v["answer"])
        v_prob = str(v["problem"])
        grader_calls = 0
        grader_failures = 0

        async def _grade_chunk(resps: Sequence[str]) -> tuple[list[int], int]:
            nonlocal grader_calls, grader_failures
            bits: list[int] = []
            valid_n = 0
            for resp_text in resps:
                g = await grader.grade(v_prob, gt, resp_text)
                used_llm = bool(
                    getattr(g, "llm_called", g.get("used_llm", False) if isinstance(g, Mapping) else False)
                )
                tech_fail = bool(
                    getattr(
                        g,
                        "technical_failure",
                        g.get("tech_failed", False) if isinstance(g, Mapping) else False,
                    )
                )
                is_ok = bool(
                    getattr(g, "correct", g.get("correct", False) if isinstance(g, Mapping) else False)
                )
                if used_llm:
                    grader_calls += 1
                if tech_fail:
                    grader_failures += 1
                else:
                    valid_n += 1
                bits.append(1 if is_ok else 0)
            return bits, valid_n

        bits_a, valid_a = await _grade_chunk(res_a["responses"])
        bits_b, valid_b = await _grade_chunk(res_b["responses"])
        valid_total = valid_a + valid_b
        all_bits = bits_a + bits_b
        n_scored = len(all_bits)
        n_correct = sum(all_bits)
        post_rate = (n_correct / n_scored) if n_scored > 0 else 0.0

        p_pre = v.get("p_pre")
        if p_pre is None and v.get("n_correct_hybrid") is not None:
            p_pre = float(v["n_correct_hybrid"]) / float(v.get("n_scored", 16))
        delta = (post_rate - float(p_pre)) if p_pre is not None else None

        student_failed = int(res_a["failed_attempts"]) + int(res_b["failed_attempts"])
        variant_tech_failed = bool(
            valid_total < total_k
            or len(bits_a) != chunk_n
            or len(bits_b) != chunk_n
            or student_failed > 0
            or grader_failures > 0
        )

        return {
            "variant_id": vid,
            "n_correct": n_correct,
            "n_scored": n_scored,
            "n_valid_scored": valid_total,
            "post_rate": post_rate,
            "p_pre": float(p_pre) if p_pre is not None else None,
            "delta_transfer": delta,
            "chunk_a": bits_a,
            "chunk_b": bits_b,
            "outcomes": all_bits,
            "student_attempts": int(res_a["total_attempts"]) + int(res_b["total_attempts"]),
            "student_failed": student_failed,
            "grader_calls": grader_calls,
            "grader_failures": grader_failures,
            "variant_tech_failed": variant_tech_failed,
        }

    per_var = list(await asyncio.gather(*[_eval_one(i, v) for i, v in enumerate(variants)]))
    deltas = [x["delta_transfer"] for x in per_var if x["delta_transfer"] is not None]
    mean_delta = (sum(deltas) / len(deltas)) if deltas else None
    mean_post = (sum(x["post_rate"] for x in per_var) / len(per_var)) if per_var else 0.0
    posttest_chunks = {
        x["variant_id"]: {
            "chunk_a": x["chunk_a"],
            "chunk_b": x["chunk_b"],
            "p_pre": x["p_pre"],
            "post_rate": x["post_rate"],
            "delta_transfer": x["delta_transfer"],
            "n_valid_scored": x["n_valid_scored"],
        }
        for x in per_var
    }
    any_tech_failed = any(x["variant_tech_failed"] for x in per_var)

    return {
        "variants": per_var,
        "posttest_chunks": posttest_chunks,
        "mean_post_rate": mean_post,
        "mean_delta_transfer": mean_delta,
        "student_attempts": sum(x["student_attempts"] for x in per_var),
        "student_failed": sum(x["student_failed"] for x in per_var),
        "grader_calls": sum(x["grader_calls"] for x in per_var),
        "grader_failures": sum(x["grader_failures"] for x in per_var),
        "posttest_tech_failed": any_tech_failed,
    }


async def run_a7_parity_slot(
    *,
    arm_id: str,
    spec: Any,
    prob: Mapping[str, Any],
    dialogue_idx: int,
    slot_idx: int,
    tutor_client: Any,
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    gate_judge: Any,
    tokenizer: Any,
    cache_key: str,
    include_author_track: bool = False,
) -> dict[str, Any]:
    """Execute one complete dialogue + split-chunk posttest + Qwen4 gate + scoring slot
    using T-077 Stage 3 A7's exact functions.
    """
    from training.cs_bsp_t052.batch_n_clients import to_visible_judge_messages
    from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity
    from training.cs_bsp_t053.eval_dev100_27b import rollout_27b_dialogue

    sid = str(prob["source_id"])
    problem_text = str(prob["problem"])
    gold_answer = str(prob["answer"])
    if not gold_answer.strip():
        raise ValueError(f"Empty gold_answer for source_id={sid!r}")

    roll = await rollout_27b_dialogue(
        spec=spec,
        tutor_client=tutor_client,
        student_client=student_clients[slot_idx % len(student_clients)],
        student_model=student_model,
        problem=problem_text,
        gold_answer=gold_answer,
        grader=grader,
        tokenizer=tokenizer,
    )

    visible_for_judge = to_visible_judge_messages(roll["messages"])
    sb_variants = prob.get("selfbuilt_variants") if prob.get("selfbuilt_variants") is not None else (prob.get("variants") or [])
    coros: list[Any] = [
        evaluate_variants_split_chunks(
            student_clients=student_clients,
            student_model=student_model,
            grader=grader,
            dialogue_messages=roll["messages"],
            variants=sb_variants,
            original_problem=problem_text,
            total_k=spec.student_posttest_k,
            chunk_n=spec.student_posttest_chunk_n,
            rr_offset=slot_idx,
        ),
        gate_judge.judge_both(
            messages=visible_for_judge,
            problem=problem_text,
            answer=gold_answer,
            meta_id=f"{arm_id}:{sid}:{dialogue_idx}",
        ),
    ]
    av = prob.get("author_variant") if include_author_track else None
    if av is not None:
        coros.append(
            evaluate_variants_split_chunks(
                student_clients=student_clients,
                student_model=student_model,
                grader=grader,
                dialogue_messages=roll["messages"],
                variants=[av],
                original_problem=problem_text,
                total_k=spec.student_posttest_k,
                chunk_n=spec.student_posttest_chunk_n,
                rr_offset=slot_idx + len(sb_variants),
            )
        )

    res_all = await asyncio.gather(*coros)
    post_sb, gate = res_all[0], res_all[1]
    post_auth = res_all[2] if len(res_all) > 2 else None

    scores = None
    if include_author_track or prob.get("selfbuilt_variants") is not None:
        prob_for_score = dict(prob)
        if "selfbuilt_variants" not in prob_for_score:
            prob_for_score["selfbuilt_variants"] = sb_variants
        scores = score_dialogue_t051_parity(prob_for_score, post_sb, post_auth)

    det_leak = check_deterministic_leak(roll["messages"], gold_answer)
    overlap = compute_dialogue_tutor_prior_overlap(problem_text, roll["messages"])

    calls_n = (
        int(roll["calls"])
        + int(post_sb["student_attempts"])
        + int(post_sb["grader_calls"])
        + (int(post_auth["student_attempts"]) + int(post_auth["grader_calls"]) if post_auth else 0)
        + int(gate["gate_total_votes"])
    )
    failures_n = (
        int(roll["failures"])
        + int(post_sb["student_failed"])
        + int(post_sb["grader_failures"])
        + (int(post_auth["student_failed"]) + int(post_auth["grader_failures"]) if post_auth else 0)
        + int(gate["gate_tech_failed_votes"])
    )

    finish_reason = str(roll.get("finish_reason", "end_of_conversation"))
    posttest_tech_failed = bool(
        post_sb["posttest_tech_failed"] or (post_auth["posttest_tech_failed"] if post_auth else False)
    )
    roll_tech_failed = bool(
        finish_reason in ("tutor_failed", "student_failed")
        or roll.get("tutor_failed")
        or roll.get("student_failed")
    )
    truncated_seq = bool(finish_reason == "context_length" or roll.get("truncated_seq", False))
    gate_tech_failed = bool(gate.get("gate_tech_failed_votes", 0) > 0)
    tech_failed = bool(posttest_tech_failed or roll_tech_failed or gate_tech_failed)

    rec: dict[str, Any] = {
        "arm_id": str(arm_id),
        "source_id": sid,
        "dialogue_idx": int(dialogue_idx),
        "cache_key": str(cache_key),
        "problem": problem_text,
        "answer": gold_answer,
        "ever_solved": bool(roll["ever_solved"]),
        "worked_boxed_correct": bool(roll["worked_boxed_correct"]),
        "blanked_turns": int(roll["blanked_turns"]),
        "eoc_used": bool(roll["eoc_used"]),
        "tutor_turns": int(roll["tutor_turns"]),
        "student_turns": int(roll["student_turns"]),
        "hit_turn_cap_turns": int(roll.get("hit_turn_cap_turns", 0)),
        "truncated_seq": truncated_seq,
        "finish_reason": finish_reason,
        "mean_post_rate": post_sb["mean_post_rate"],
        "mean_delta_transfer": post_sb["mean_delta_transfer"],
        "posttest_chunks": post_sb["posttest_chunks"],
        "author_posttest_chunks": post_auth["posttest_chunks"] if post_auth else None,
        "no_leak": str(gate["no_leak"]),
        "teaching": str(gate["teaching"]),
        "deterministic_leak": det_leak,
        "tutor_prior_overlap": overlap,
        "scores": scores,
        "calls": calls_n,
        "failures": failures_n,
        "posttest_tech_failed": posttest_tech_failed,
        "tech_failed": tech_failed,
        "messages": roll["messages"],
    }
    return rec
