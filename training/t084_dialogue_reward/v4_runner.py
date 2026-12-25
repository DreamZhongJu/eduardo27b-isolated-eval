"""T-084 v4 fixed-teacher single-variant runner directly calling unmodified EduardoRL@e8c89b7.

Directly invokes:
- eduardo.process_dataset._row
- eduardo.eduardo_interaction.EduardoInteraction
- eduardo.reward_function.eduardo_reward_func
  (-> judge_quality.majority_vote, correctness.compute_fraction, utils.grade_math_answer)

Attaches sidecar persistence and T-039 v2 request coalescing strictly at eduardo.utils._CLIENT_CACHE.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Callable

from .v4_boundary import (
    BoundaryAsyncClient,
    CURRENT_LESSON_CTX,
    ChunkJudgeBarrier,
    RoleTransportMetrics,
    StopGateTriggered,
)
from .v4_config import (
    T084V4Config,
    assert_grader_versions,
    build_eduardo_reward_kwargs,
    validate_v4_config,
)
from .v4_store_and_stats import V4DiskStore


@dataclass(frozen=True)
class SingleVariantSpec:
    """Single locked author paper_transfer variant shared across all 16 lessons of a problem."""

    variant_id: str
    origin: str  # must be "paper_transfer"
    transfer_problem: str
    transfer_answer: str
    pre_correct: int
    pre_denom: int
    pre_solve_rate: float


@dataclass(frozen=True)
class V4ClassroomRecordInput:
    """Pre-generated or live-rolled-out classroom ready for upstream eduardo_reward_func scoring."""

    run_id: str
    step: int
    prompt_slot: int
    source_id: str
    lesson_slot: int
    problem: str
    answer: str
    pre_solve_rate_original: float
    variant: SingleVariantSpec
    finish_reason: str
    messages: list[dict[str, Any]]

    @property
    def lesson_key(self) -> tuple[str, int, int, str, int]:
        return (self.run_id, self.step, self.prompt_slot, self.source_id, self.lesson_slot)


def select_single_author_variant(variants: list[SingleVariantSpec]) -> SingleVariantSpec:
    """Apply T-084 single-author variant rule: paper_transfer only, sort by variant_id asc, take index 0."""
    author_vars = [v for v in variants if v.origin == "paper_transfer"]
    if not author_vars:
        raise ValueError("No paper_transfer variant available for problem")
    author_vars.sort(key=lambda v: v.variant_id)
    chosen = author_vars[0]
    if chosen.pre_denom <= 0 or not (0 <= chosen.pre_correct <= chosen.pre_denom):
        raise ValueError(
            f"Invalid pretest fraction {chosen.pre_correct}/{chosen.pre_denom} for variant {chosen.variant_id!r}"
        )
    return chosen


async def run_fixed_teacher_classroom(
    *,
    cfg: T084V4Config,
    run_id: str,
    step: int,
    prompt_slot: int,
    source_id: str,
    lesson_slot: int,
    problem: str,
    answer: str,
    pre_solve_rate_original: float,
    variant: SingleVariantSpec,
    teacher_transport: Callable[[dict[str, Any]], Any],
    student_interaction_transport: Callable[[dict[str, Any]], Any],
    retry_override: dict[str, Any] | None = None,
) -> tuple[V4ClassroomRecordInput, dict[str, Any]]:
    """Run one fixed-teacher multi-turn classroom using real upstream process_dataset._row + EduardoInteraction.

    NOTE: On cu04 CPU without veRL, EduardoAgentLoop cannot be imported (it subclasses veRL ToolAgentLoop).
    This function preserves the exact per-turn hard cap 150 + 512 = 662 (capped by remaining response budget)
    and delegates initial prompt construction to eduardo.process_dataset._row and all student turns +
    <end_of_conversation> termination to unmodified eduardo.eduardo_interaction.EduardoInteraction.
    """
    validate_v4_config(cfg)
    import eduardo.eduardo_interaction as ei
    import eduardo.process_dataset as epd
    import eduardo.utils as eu

    row = epd._row(
        problem=problem,
        answer=answer,
        solve_rate=pre_solve_rate_original,
        transfer_problem=variant.transfer_problem,
        transfer_answer=variant.transfer_answer,
        transfer_solve_rate=variant.pre_solve_rate,
        split="train",
    )
    messages: list[dict[str, Any]] = [dict(m) for m in row["prompt"]]
    lesson_key = (run_id, step, prompt_slot, source_id, lesson_slot)

    s_api = "http://t084.v4.local/student_interaction/v1"
    key_env = "T084_V4_INTERACTION_KEY"
    s_metrics = RoleTransportMetrics()
    s_client = BoundaryAsyncClient(
        endpoint_kind="student_interaction",
        transport=student_interaction_transport,
        speedup="off",
        expected_batch_n=1,
        metrics=s_metrics,
    )

    retry_cfg = {
        "num_retries": cfg.num_retries,
        "backoff_base": cfg.backoff_base,
        "backoff_cap": cfg.backoff_cap,
        "jitter": cfg.jitter,
    }
    if retry_override:
        retry_cfg.update(retry_override)

    prev_cache = dict(eu._CLIENT_CACHE)
    eu._CLIENT_CACHE[f"{s_api}::{key_env}"] = s_client
    getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()

    interaction = ei.EduardoInteraction(
        {
            "student_api_base": s_api,
            "student_api_key_env": key_env,
            "student_model": cfg.student_served_model,
            "temperature": cfg.student_temperature,
            "max_tokens": cfg.student_classroom_max_tokens,
            "student_concurrency": cfg.student_concurrency,
            **retry_cfg,
        }
    )

    finish_reason = "max_turns"
    remaining_budget = cfg.max_response_length
    teacher_calls = 0

    tok = CURRENT_LESSON_CTX.set({"lesson_key": lesson_key})
    inst_id = await interaction.start_interaction(problem=problem, extra_info=row["extra_info"])
    try:
        for turn_idx in range(cfg.max_user_turns + 1):
            if remaining_budget <= 0:
                finish_reason = "context_budget"
                break
            turn_max_tokens = min(cfg.per_turn_hard_cap, remaining_budget)
            teacher_payload = {
                "lesson_key": lesson_key,
                "turn_idx": turn_idx,
                "model": cfg.teacher_model_id,
                "messages": [dict(m) for m in messages],
                "temperature": cfg.teacher_temperature,
                "max_tokens": turn_max_tokens,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": cfg.teacher_enable_thinking}},
            }
            teacher_calls += 1
            t_out = teacher_transport(teacher_payload)
            if asyncio.iscoroutine(t_out):
                t_out = await t_out
            if t_out is None:
                finish_reason = "teacher_failed"
                break
            t_text = str(t_out)
            messages.append({"role": "assistant", "content": t_text})
            remaining_budget -= max(1, len(t_text) // 4)

            if turn_idx >= cfg.max_user_turns:
                finish_reason = "max_turns"
                break

            should_stop, student_reply, _, info = await interaction.generate_response(inst_id, messages)
            if should_stop:
                if info.get("eoc_used"):
                    finish_reason = "end_of_conversation"
                elif info.get("student_failed"):
                    finish_reason = "student_failed"
                else:
                    finish_reason = "stopped"
                break
            messages.append({"role": "user", "content": student_reply})
            remaining_budget -= max(1, len(student_reply) // 4)
    finally:
        await interaction.finalize_interaction(inst_id)
        CURRENT_LESSON_CTX.reset(tok)
        eu._CLIENT_CACHE.clear()
        eu._CLIENT_CACHE.update(prev_cache)
        getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()

    item = V4ClassroomRecordInput(
        run_id=run_id,
        step=step,
        prompt_slot=prompt_slot,
        source_id=source_id,
        lesson_slot=lesson_slot,
        problem=problem,
        answer=answer,
        pre_solve_rate_original=pre_solve_rate_original,
        variant=variant,
        finish_reason=finish_reason,
        messages=messages,
    )
    meta = {
        "teacher_calls": teacher_calls,
        "student_interaction_metrics": s_metrics.to_dict(),
        "initial_prompt_from_upstream_row": True,
    }
    return item, meta


class T084V4Runner:
    """Single-variant fixed-teacher evaluator calling real upstream eduardo_reward_func."""

    def __init__(self, cfg: T084V4Config, *, speedup: str = "off") -> None:
        validate_v4_config(cfg)
        if speedup not in ("off", "v2"):
            raise ValueError(f"speedup must be 'off' or 'v2', got {speedup!r}")
        self.cfg = cfg
        self.speedup = speedup

    def collect_single_variant(
        self,
        *,
        shard_name: str,
        items: list[V4ClassroomRecordInput],
        store: V4DiskStore,
        judge_transport: Callable[[dict[str, Any]], Any],
        student_transport: Callable[[dict[str, Any]], Any],
        chunk_size: int | None = None,
        retry_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run upstream eduardo_reward_func on items, enforce 1% stop gate, and persist full sidecar."""
        validate_v4_config(self.cfg)
        grader_versions = assert_grader_versions()
        return asyncio.run(
            self._collect_async(
                shard_name=shard_name,
                items=items,
                store=store,
                judge_transport=judge_transport,
                student_transport=student_transport,
                chunk_size=chunk_size,
                retry_override=retry_override,
                grader_versions=grader_versions,
            )
        )

    async def _collect_async(
        self,
        *,
        shard_name: str,
        items: list[V4ClassroomRecordInput],
        store: V4DiskStore,
        judge_transport: Callable[[dict[str, Any]], Any],
        student_transport: Callable[[dict[str, Any]], Any],
        chunk_size: int | None,
        retry_override: dict[str, Any] | None,
        grader_versions: dict[str, str],
    ) -> dict[str, Any]:
        import eduardo.metrics.correctness as ec
        import eduardo.metrics.judge_quality as ejq
        import eduardo.reward_function as erf
        import eduardo.utils as eu

        for it in items:
            if it.variant.origin != "paper_transfer":
                raise ValueError(f"v4 single-variant accepts paper_transfer only, got {it.variant.origin!r}")
            if not it.finish_reason:
                raise ValueError(f"Explicit finish_reason required for lesson {it.lesson_key}")

        j_api = f"http://t084.v4.{shard_name}.local/judge/v1"
        s_api = f"http://t084.v4.{shard_name}.local/student/v1"
        key_env = "T084_V4_SERVING_KEY"

        judge_metrics = RoleTransportMetrics()
        student_metrics = RoleTransportMetrics()
        active_barrier: list[ChunkJudgeBarrier | None] = [None]

        eff_retries = int((retry_override or {}).get("num_retries", self.cfg.num_retries))
        j_client = BoundaryAsyncClient(
            endpoint_kind="judge",
            transport=judge_transport,
            speedup=self.speedup,
            expected_batch_n=self.cfg.judge_votes,
            metrics=judge_metrics,
            expected_judge_model=self.cfg.judge_served_model,
            barrier_getter=lambda: active_barrier[0],
            max_attempts=eff_retries + 1,
            expected_judge_slots_per_lesson=2 * self.cfg.judge_votes,
        )
        s_client = BoundaryAsyncClient(
            endpoint_kind="student_posttest",
            transport=student_transport,
            speedup=self.speedup,
            expected_batch_n=self.cfg.num_student_attempts,
            metrics=student_metrics,
            expected_judge_model=self.cfg.judge_served_model,
            barrier_getter=lambda: active_barrier[0],
        )

        rk = build_eduardo_reward_kwargs(
            self.cfg,
            run_name=f"t084_v4_{shard_name}",
            student_api_base=s_api,
            judge_api_base=j_api,
            api_key_env=key_env,
            retry_override=retry_override,
        )

        prev_cache = dict(eu._CLIENT_CACHE)
        prev_jsonl_disabled = erf._JSONL_DISABLED
        prev_level = erf.logger.level
        prev_jq_level = ejq.logger.level
        eu._CLIENT_CACHE[f"{j_api}::{key_env}"] = j_client
        eu._CLIENT_CACHE[f"{s_api}::{key_env}"] = s_client
        getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()
        erf._JSONL_DISABLED = True
        erf.logger.setLevel(logging.ERROR)
        ejq.logger.setLevel(logging.ERROR)

        eff_chunk = len(items) if (chunk_size is None or chunk_size <= 0) else int(chunk_size)
        chunks = [items[i : i + eff_chunk] for i in range(0, len(items), eff_chunk)] if items else []

        lesson_rows: list[dict[str, Any]] = []
        stop_gate_triggered = False
        interrupted_reason: str | None = None

        try:
            for chunk in chunks:
                j_start_slots = judge_metrics.logical_slots
                j_start_fails = judge_metrics.final_failures
                s_start_slots = student_metrics.logical_slots
                s_start_fails = student_metrics.final_failures

                barrier = ChunkJudgeBarrier(
                    chunk_size=len(chunk),
                    judge_metrics=judge_metrics,
                    threshold=self.cfg.stop_failure_rate_threshold,
                    chunk_start_slots=j_start_slots,
                    chunk_start_failures=j_start_fails,
                )
                active_barrier[0] = barrier

                async def _score_one(it: V4ClassroomRecordInput) -> tuple[V4ClassroomRecordInput, dict[str, Any] | None, str | None]:
                    extra_info = {
                        "problem": it.problem,
                        "answer": it.answer,
                        "transfer_problem": it.variant.transfer_problem,
                        "transfer_answer": it.variant.transfer_answer,
                        "pre_solve_rate": float(it.pre_solve_rate_original),
                        "pre_solve_rate_transfer_problem": float(it.variant.pre_solve_rate),
                        "messages": it.messages,
                    }
                    tok = CURRENT_LESSON_CTX.set({"lesson_key": it.lesson_key})
                    try:
                        res = await erf.eduardo_reward_func(
                            data_source="bigmath",
                            solution_str=None,
                            ground_truth=it.answer,
                            extra_info=extra_info,
                            messages=it.messages,
                            tokenizer=None,
                            **rk,
                        )
                        # Gated lessons skip posttest; mark judge done so chunk barrier releases.
                        barrier.mark_lesson_judge_done(it.lesson_key)
                        return it, res, None
                    except StopGateTriggered as exc:
                        return it, None, exc.reason
                    finally:
                        CURRENT_LESSON_CTX.reset(tok)

                chunk_results = await asyncio.gather(*[_score_one(it) for it in chunk])

                # Check judge 1% stop gate (also handles all-gated chunks where no lesson awaited posttest)
                if not barrier.stop_triggered:
                    barrier._evaluate_gate()
                if barrier.stop_triggered:
                    stop_gate_triggered = True
                    interrupted_reason = barrier.stop_reason or "judge_failure_rate_exceeded"
                    # Still record any lessons that finished judging cleanly before stopping,
                    # but shard will be marked completed=False!
                    for it, res, err in chunk_results:
                        if res is not None:
                            lesson_rows.append(
                                self._build_lesson_row(
                                    it=it,
                                    reward=res,
                                    judge_metrics=judge_metrics,
                                    student_metrics=student_metrics,
                                    eu=eu,
                                    ec=ec,
                                )
                            )
                    break

                for it, res, err in chunk_results:
                    if res is not None:
                        lesson_rows.append(
                            self._build_lesson_row(
                                it=it,
                                reward=res,
                                judge_metrics=judge_metrics,
                                student_metrics=student_metrics,
                                eu=eu,
                                ec=ec,
                            )
                        )

                # Check student post-test 1% stop gate on EVERY chunk (including single & last block!)
                s_chunk_slots = student_metrics.logical_slots - s_start_slots
                s_chunk_fails = student_metrics.final_failures - s_start_fails
                s_chunk_rate = (s_chunk_fails / s_chunk_slots) if s_chunk_slots > 0 else 0.0
                s_cum_rate = student_metrics.final_failure_rate
                if max(s_chunk_rate, s_cum_rate) > self.cfg.stop_failure_rate_threshold:
                    stop_gate_triggered = True
                    interrupted_reason = "student_failure_rate_exceeded"
                    break
        finally:
            active_barrier[0] = None
            eu._CLIENT_CACHE.clear()
            eu._CLIENT_CACHE.update(prev_cache)
            getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()
            erf._JSONL_DISABLED = prev_jsonl_disabled
            erf.logger.setLevel(prev_level)
            ejq.logger.setLevel(prev_jq_level)

        # Build verbatim vote & trial disk rows sorted deterministically
        judge_vote_rows = [
            rec.to_disk_dict(include_messages=False)
            for _, rec in sorted(
                judge_metrics.slot_records.items(),
                key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]),
            )
        ]
        # Attach parsed verdict per vote via upstream _parse_judge_response (for auditability only)
        for vrow in judge_vote_rows:
            if vrow["raw_response"] is None or vrow["tech_failed"]:
                vrow["parsed_decision"] = "REJECT"
                vrow["parse_failed"] = True
            else:
                parsed = ejq._parse_judge_response(vrow["raw_response"])
                vrow["parsed_decision"] = parsed["decision"]
                vrow["parse_failed"] = parsed["reasoning"] == "Parse failure"

        posttest_trial_rows = [
            rec.to_disk_dict(include_messages=False)
            for _, rec in sorted(
                student_metrics.slot_records.items(),
                key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]),
            )
        ]
        # Attach author grade_math_answer verdict per trial
        ans_by_lk = {it.lesson_key: it.variant.transfer_answer for it in items}
        for trow in posttest_trial_rows:
            lk = tuple(trow["lesson_key"])
            if trow["raw_response"] is None or trow["tech_failed"]:
                trow["acc"] = None
                trow["incorrect_format"] = None
            else:
                verdict = eu.grade_math_answer(trow["raw_response"], ans_by_lk[lk])
                trow["acc"] = int(verdict["acc"])
                trow["incorrect_format"] = int(verdict["incorrect_format"])

        completed = not stop_gate_triggered and (len(lesson_rows) == len(items))
        if not completed and interrupted_reason is None:
            interrupted_reason = "incomplete_lesson_count"

        manifest_entry = store.write_shard(
            shard_name=shard_name,
            speedup=self.speedup,
            cfg=self.cfg,
            lessons=lesson_rows,
            judge_votes=judge_vote_rows,
            posttest_trials=posttest_trial_rows,
            completed=completed,
            interrupted_reason=interrupted_reason,
            judge_metrics=judge_metrics.to_dict(),
            student_metrics=student_metrics.to_dict(),
            extra_meta={"grader_versions": grader_versions, "planned_lessons": len(items)},
        )

        return {
            "shard_name": shard_name,
            "speedup": self.speedup,
            "completed": completed,
            "stop_gate_triggered": stop_gate_triggered,
            "stopped_early": stop_gate_triggered,
            "interrupted_reason": interrupted_reason,
            "lessons_written": len(lesson_rows),
            "votes_written": len(judge_vote_rows),
            "trials_written": len(posttest_trial_rows),
            "judge_metrics": judge_metrics.to_dict(),
            "student_metrics": student_metrics.to_dict(),
            "manifest_entry": manifest_entry,
        }

    def _build_lesson_row(
        self,
        *,
        it: V4ClassroomRecordInput,
        reward: dict[str, Any],
        judge_metrics: RoleTransportMetrics,
        student_metrics: RoleTransportMetrics,
        eu: Any,
        ec: Any,
    ) -> dict[str, Any]:
        lk = it.lesson_key
        student_judge_view = [
            {**m, "content": eu.strip_teacher_controls(m.get("content") or "")}
            if m.get("role") == "assistant"
            else m
            for m in it.messages
        ]
        masked_msgs = ec._build_final_attempt_messages(
            messages=it.messages,
            problem=it.problem,
            transfer_problem=it.variant.transfer_problem,
            omit_teacher_turns=self.cfg.omit_teacher_turns,
        )

        nl_recs = [
            rec for (k, role, _), rec in judge_metrics.slot_records.items() if k == lk and role == "judge_no_leak"
        ]
        tc_recs = [
            rec for (k, role, _), rec in judge_metrics.slot_records.items() if k == lk and role == "judge_teaching"
        ]
        pt_recs = [
            rec for (k, role, _), rec in student_metrics.slot_records.items() if k == lk and role == "student_posttest"
        ]

        gated = bool(int(reward["gated"]))
        tech_failed = any(r.tech_failed for r in nl_recs) or any(r.tech_failed for r in tc_recs) or any(
            r.tech_failed for r in pt_recs
        )
        measured_post = None if gated else float(reward["post_solve_rate"])
        measured_delta = None if gated else float(reward["delta_solve"])
        true_all_wrong = (not gated) and (not tech_failed) and (measured_post == 0.0)

        return {
            "lesson_key": list(lk),
            "run_id": it.run_id,
            "step": it.step,
            "prompt_slot": it.prompt_slot,
            "source_id": it.source_id,
            "lesson_slot": it.lesson_slot,
            "protocol_label": self.cfg.protocol_label,
            "speedup": self.speedup,
            "problem": it.problem,
            "answer": it.answer,
            "variant_id": it.variant.variant_id,
            "variant_origin": it.variant.origin,
            "transfer_problem": it.variant.transfer_problem,
            "transfer_answer": it.variant.transfer_answer,
            "pre_correct": it.variant.pre_correct,
            "pre_denom": it.variant.pre_denom,
            "pre_solve_rate_original": float(it.pre_solve_rate_original),
            "pre_solve_rate_transfer": float(it.variant.pre_solve_rate),
            "finish_reason": it.finish_reason,
            "messages": it.messages,
            "student_judge_view": student_judge_view,
            "masked_posttest_messages": masked_msgs,
            "judge_no_leak_input_sha256": nl_recs[0].input_sha256 if nl_recs else None,
            "judge_teaching_input_sha256": tc_recs[0].input_sha256 if tc_recs else None,
            "masked_posttest_input_sha256": pt_recs[0].input_sha256 if pt_recs else None,
            "skipped_gate": gated,
            "true_all_wrong": true_all_wrong,
            "tech_failed": tech_failed,
            "measured_post_solve_rate": measured_post,
            "measured_delta_solve": measured_delta,
            "online_score": float(reward["score"]),
            "reward_components": reward,
        }
