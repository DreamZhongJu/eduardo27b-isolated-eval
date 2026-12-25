"""Unified T-084 end-to-end collector: real request dispatch, raw parsing/grading, 8+8 paired reuse, 1% stop gate."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .config import T084OriginalConfig, resolve_v2_plan, validate_control_variables
from .persistence import (
    ClassroomKey,
    JudgeVoteRecord,
    LessonRecord,
    PosttestTrialRecord,
    TranscriptStore,
    make_lesson_fingerprint,
    validate_arm_allocations,
)
from .reward_and_batching import (
    BatchingDispatcher,
    SlotRequest,
    majority_vote_decision,
    recompute_eduardo_reward,
    recompute_multi_variant_reward,
)
from .views_and_thinking import (
    build_judge_request,
    build_posttest_request,
    build_teacher_turn_request,
    build_turn_breakdowns,
    grade_math_answer,
    parse_judge_response,
)

RequestTransport = Callable[[dict[str, Any]], Sequence[tuple[int, str | None]] | None]


@dataclass(frozen=True)
class VariantSpec:
    variant_id: str
    origin: str  # paper_transfer | self_generated
    transfer_problem: str
    transfer_answer: str
    pre_correct: int
    pre_denom: int
    pre_solve_rate: float
    allocation_n: int
    direction: str = "original"
    variant_version: str = "t023"
    measured_gap: float | None = None


@dataclass(frozen=True)
class ClassroomInput:
    run_id: str
    step: int
    prompt_slot: int
    source_id: str
    lesson_slot: int
    problem: str
    answer: str
    finish_reason: str
    messages: list[dict[str, str]]
    variants: tuple[VariantSpec, ...]
    original_solved: bool | None = None


class T084Collector:
    """Unified off/v2 collection entry sending REAL OpenAI-style requests and persisting raw responses."""

    def __init__(
        self,
        cfg: T084OriginalConfig,
        *,
        speedup: str = "v2",
        mode: str = "fixed_eval",
        prompts_dir: Path | None = None,
    ) -> None:
        validate_control_variables(cfg)
        self.cfg = cfg
        self.plan = resolve_v2_plan(speedup, mode)
        self.prompts_dir = prompts_dir
        self.judge_dispatcher = BatchingDispatcher(batch_n=self.plan["judge_batch_n"], role="judge")
        self.student_dispatcher = BatchingDispatcher(batch_n=self.plan["student_batch_n"], role="student")

    def _run_student_for_variants(
        self,
        *,
        ungated_entries: Sequence[tuple[ClassroomKey, Sequence[Mapping[str, Any]], str, Sequence[VariantSpec]]],
        arm: str,
        replicate: int,
        student_transport: RequestTransport,
        max_retries: int,
        chunk_size: int | None,
    ) -> tuple[dict[tuple[ClassroomKey, str], list[PosttestTrialRecord]], dict[tuple[ClassroomKey, str], str], bool, str | None]:
        """Dispatch real post-test requests for all ungated (lesson, variant) pairs with chunked 1% stop gate."""
        trials_by_lv: dict[tuple[ClassroomKey, str], list[PosttestTrialRecord]] = {}
        masked_sha_by_lv: dict[tuple[ClassroomKey, str], str] = {}
        step_size = len(ungated_entries) if (not chunk_size or chunk_size <= 0) else chunk_size
        stopped_early = False
        stop_reason: str | None = None

        for start in range(0, len(ungated_entries), step_size):
            if self.student_dispatcher.metrics()["exceeds_1pct_stop_gate"]:
                stopped_early = True
                stop_reason = "student_failure_rate_exceeded_1pct"
                break

            chunk = ungated_entries[start : start + step_size]
            req_payload_by_gk: dict[tuple[Any, ...], dict[str, Any]] = {}
            student_reqs: list[SlotRequest] = []

            for ck, msgs, problem, variants in chunk:
                for v in variants:
                    base_req = build_posttest_request(
                        msgs,
                        problem=problem,
                        transfer_problem=v.transfer_problem,
                        cfg=self.cfg,
                        n=1,
                        prompts_dir=self.prompts_dir,
                    )
                    masked_sha_by_lv[(ck, v.variant_id)] = base_req["input_sha256"]
                    sgk = (ck, arm, replicate, v.variant_id, f"temp={self.cfg.student_temperature}")
                    req_payload_by_gk[sgk] = base_req
                    for ts in range(v.allocation_n):
                        student_reqs.append(SlotRequest(group_key=sgk, slot_id=ts))

            def _wrapped_student(gk: tuple[Any, ...], n: int):
                payload = {**req_payload_by_gk[gk], "n": int(n)}
                return student_transport(payload)

            s_batches = self.student_dispatcher.build_physical_batches(student_reqs)
            self.student_dispatcher.execute_batches(s_batches, _wrapped_student, is_retry=False)
            for _ in range(max_retries):
                if not self.student_dispatcher.failed:
                    break
                self.student_dispatcher.retry_failed(_wrapped_student)

            for ck, _, _, variants in chunk:
                for v in variants:
                    sgk = (ck, arm, replicate, v.variant_id, f"temp={self.cfg.student_temperature}")
                    m_sha = masked_sha_by_lv[(ck, v.variant_id)]
                    rec_list: list[PosttestTrialRecord] = []
                    for ts in range(v.allocation_n):
                        raw_resp = self.student_dispatcher.get_slot_value(sgk, ts)
                        meta = self.student_dispatcher.choice_meta.get((sgk, ts), {})
                        if raw_resp is None:
                            graded_correct = None
                            incorrect_format = False
                            tech_failed = True
                        else:
                            verdict = grade_math_answer(raw_resp, v.transfer_answer)
                            graded_correct = int(verdict["acc"])
                            incorrect_format = bool(verdict["incorrect_format"])
                            tech_failed = False
                        rec_list.append(
                            PosttestTrialRecord(
                                run_id=ck[0],
                                step=ck[1],
                                prompt_slot=ck[2],
                                source_id=ck[3],
                                lesson_slot=ck[4],
                                arm=arm,
                                replicate=replicate,
                                variant_id=v.variant_id,
                                trial_slot=ts,
                                origin=v.origin,
                                variant_version=v.variant_version,
                                direction=v.direction,
                                pre_correct=v.pre_correct,
                                pre_denom=v.pre_denom,
                                pre_rate=v.pre_solve_rate,
                                pretest_version="t023_hybrid_bf16",
                                measured_gap=v.measured_gap,
                                allocation_n=v.allocation_n,
                                raw_response=raw_resp,
                                graded_correct=graded_correct,
                                incorrect_format=incorrect_format,
                                tech_failed=tech_failed,
                                request_id=str(meta.get("request_id", "")),
                                choice_index=int(meta.get("choice_index", 0)),
                                retries=int(meta.get("retries", 0)),
                                sampling_seed=self.cfg.seed,
                                shared_sample_id=None,
                                masked_input_sha256=m_sha,
                            )
                        )
                    trials_by_lv[(ck, v.variant_id)] = rec_list

            if self.student_dispatcher.metrics()["exceeds_1pct_stop_gate"] and (start + step_size < len(ungated_entries)):
                stopped_early = True
                stop_reason = "student_failure_rate_exceeded_1pct"
                break

        return trials_by_lv, masked_sha_by_lv, stopped_early, stop_reason

    def collect_baseline(
        self,
        *,
        shard_name: str,
        items: Sequence[ClassroomInput],
        store: TranscriptStore,
        judge_transport: RequestTransport,
        student_transport: RequestTransport,
        arm: str = "author_16",
        replicate: int = 0,
        max_retries: int = 1,
        chunk_size: int | None = None,
        tokenizer: Any = None,
        policy_version: str = "Qwen3.8-27B@step0",
        train_update_step: int | None = None,
        verify_teacher_requests: bool = True,
    ) -> dict[str, Any]:
        """Run teacher prompt check -> real judge requests (2x3) -> hard gate -> real post-test -> persist."""
        for it in items:
            validate_arm_allocations(
                arm,
                [{"variant_id": v.variant_id, "origin": v.origin, "allocation_n": v.allocation_n} for v in it.variants],
                expected_total_budget=self.cfg.num_student_attempts,
            )
            if verify_teacher_requests:
                build_teacher_turn_request(
                    it.messages, problem=it.problem, cfg=self.cfg, prompts_dir=self.prompts_dir
                )

        # 1. Dispatch real judge requests in chunks (enforcing 1% stop gate before subsequent chunks)
        step_size = len(items) if (not chunk_size or chunk_size <= 0) else chunk_size
        judged_items: list[ClassroomInput] = []
        judge_sha_by_ck: dict[ClassroomKey, dict[str, str]] = {}
        vote_records: list[JudgeVoteRecord] = []
        gate_info: dict[ClassroomKey, tuple[list[str | None], list[str | None], bool]] = {}
        stopped_early = False
        stop_reason: str | None = None

        for start in range(0, len(items), step_size):
            if self.judge_dispatcher.metrics()["exceeds_1pct_stop_gate"]:
                stopped_early = True
                stop_reason = "judge_failure_rate_exceeded_1pct"
                break
            chunk = items[start : start + step_size]
            j_reqs: list[SlotRequest] = []
            j_payload_by_gk: dict[tuple[Any, ...], dict[str, Any]] = {}
            for it in chunk:
                ck = (it.run_id, it.step, it.prompt_slot, it.source_id, it.lesson_slot)
                judge_sha_by_ck[ck] = {}
                for crit in ("no_leak", "teaching"):
                    j_payload = build_judge_request(
                        it.messages,
                        problem=it.problem,
                        answer=it.answer,
                        criterion=crit,
                        cfg=self.cfg,
                        n=1,
                        prompts_dir=self.prompts_dir,
                    )
                    judge_sha_by_ck[ck][crit] = j_payload["input_sha256"]
                    gk = (ck, crit, f"temp={self.cfg.judge_temperature}")
                    j_payload_by_gk[gk] = j_payload
                    for vs in range(self.cfg.judge_votes):
                        j_reqs.append(SlotRequest(group_key=gk, slot_id=vs))

            def _wrapped_judge(gk: tuple[Any, ...], n: int):
                payload = {**j_payload_by_gk[gk], "n": int(n)}
                return judge_transport(payload)

            j_batches = self.judge_dispatcher.build_physical_batches(j_reqs)
            self.judge_dispatcher.execute_batches(j_batches, _wrapped_judge, is_retry=False)
            for _ in range(max_retries):
                if not self.judge_dispatcher.failed:
                    break
                self.judge_dispatcher.retry_failed(_wrapped_judge)

            for it in chunk:
                ck = (it.run_id, it.step, it.prompt_slot, it.source_id, it.lesson_slot)
                parsed_by_crit: dict[str, list[str | None]] = {}
                for crit in ("no_leak", "teaching"):
                    gk = (ck, crit, f"temp={self.cfg.judge_temperature}")
                    j_sha = judge_sha_by_ck[ck][crit]
                    decs: list[str | None] = []
                    for vs in range(self.cfg.judge_votes):
                        raw_txt = self.judge_dispatcher.get_slot_value(gk, vs)
                        meta = self.judge_dispatcher.choice_meta.get((gk, vs), {})
                        if raw_txt is None:
                            dec = None
                            parse_mode = "tech_failed"
                            tech_failed = True
                        else:
                            parsed = parse_judge_response(raw_txt)
                            dec = parsed["decision"]
                            parse_mode = parsed["parse_mode"]
                            tech_failed = False
                        decs.append(dec)
                        vote_records.append(
                            JudgeVoteRecord(
                                run_id=it.run_id,
                                step=it.step,
                                prompt_slot=it.prompt_slot,
                                source_id=it.source_id,
                                lesson_slot=it.lesson_slot,
                                criterion=crit,
                                vote_slot=vs,
                                decision=dec,
                                raw_response=raw_txt,
                                parse_mode=parse_mode,
                                tech_failed=tech_failed,
                                request_id=str(meta.get("request_id", "")),
                                choice_index=int(meta.get("choice_index", 0)),
                                retries=int(meta.get("retries", 0)),
                                request_input_sha256=j_sha,
                            )
                        )
                    parsed_by_crit[crit] = decs
                nl_dec, _ = majority_vote_decision(parsed_by_crit["no_leak"], expected_votes=self.cfg.judge_votes)
                tg_dec, _ = majority_vote_decision(parsed_by_crit["teaching"], expected_votes=self.cfg.judge_votes)
                gated = self.cfg.judge_hard_gate and ((nl_dec == "REJECT") or (tg_dec == "REJECT"))
                gate_info[ck] = (parsed_by_crit["no_leak"], parsed_by_crit["teaching"], gated)
                judged_items.append(it)

            if self.judge_dispatcher.metrics()["exceeds_1pct_stop_gate"] and (start + step_size < len(items)):
                stopped_early = True
                stop_reason = "judge_failure_rate_exceeded_1pct"
                break

        # 2. Dispatch real student post-test requests ONLY for ungated judged items
        ungated_entries: list[tuple[ClassroomKey, Sequence[Mapping[str, Any]], str, Sequence[VariantSpec]]] = []
        if not stopped_early:
            for it in judged_items:
                ck = (it.run_id, it.step, it.prompt_slot, it.source_id, it.lesson_slot)
                _, _, gated = gate_info[ck]
                if not gated:
                    ungated_entries.append((ck, it.messages, it.problem, it.variants))

        trials_by_lv, masked_sha_by_lv, s_stopped, s_reason = self._run_student_for_variants(
            ungated_entries=ungated_entries,
            arm=arm,
            replicate=replicate,
            student_transport=student_transport,
            max_retries=max_retries,
            chunk_size=chunk_size,
        )
        if s_stopped:
            stopped_early = True
            stop_reason = s_reason

        # 3. Assemble records & persist shards (incomplete shard if stopped_early)
        lesson_records: list[LessonRecord] = []
        trial_records: list[PosttestTrialRecord] = []

        for it in judged_items:
            ck = (it.run_id, it.step, it.prompt_slot, it.source_id, it.lesson_slot)
            nl_votes, tg_votes, gated = gate_info[ck]
            # If student stopped early before scoring this ungated item, skip writing it as complete
            if (not gated) and any((ck, v.variant_id) not in trials_by_lv for v in it.variants):
                continue

            turns = [
                t.to_dict()
                for t in build_turn_breakdowns(
                    it.messages, enable_thinking=self.cfg.teacher_enable_thinking, tokenizer=tokenizer
                )
            ]
            asst_turns = [t for t in turns if t["role"] == "assistant"]
            t_counts = [t["thinking_tokens"] for t in asst_turns]
            v_counts = [t["visible_tokens"] for t in asst_turns]
            tok_src = asst_turns[0]["token_count_source"] if asst_turns else "none"

            var_alloc_meta: list[dict[str, Any]] = []
            for v in it.variants:
                m_sha = masked_sha_by_lv.get((ck, v.variant_id))
                if m_sha is None:
                    m_sha = build_posttest_request(
                        it.messages, problem=it.problem, transfer_problem=v.transfer_problem,
                        cfg=self.cfg, n=1, prompts_dir=self.prompts_dir,
                    )["input_sha256"]
                var_alloc_meta.append({
                    "variant_id": v.variant_id,
                    "origin": v.origin,
                    "allocation_n": v.allocation_n,
                    "pre_correct": v.pre_correct,
                    "pre_denom": v.pre_denom,
                    "pre_rate": v.pre_solve_rate,
                    "masked_input_sha256": m_sha,
                })

            if len(it.variants) == 1:
                v0 = it.variants[0]
                pt_list = None if gated else [tr.graded_correct for tr in trials_by_lv[(ck, v0.variant_id)]]
                if not gated:
                    trial_records.extend(trials_by_lv[(ck, v0.variant_id)])
                rew = recompute_eduardo_reward(
                    messages=it.messages,
                    pre_solve_rate=v0.pre_solve_rate,
                    no_leak_votes=nl_votes,
                    teaching_votes=tg_votes,
                    posttest_results=pt_list,
                    enable_thinking=self.cfg.teacher_enable_thinking,
                    judge_hard_gate=self.cfg.judge_hard_gate,
                    gate_penalty=self.cfg.gate_penalty,
                    judge_penalty=self.cfg.judge_penalty,
                    max_tokens_per_turn=float(self.cfg.max_tokens_per_turn),
                    max_thinking_tokens_per_turn=float(self.cfg.max_thinking_tokens_per_turn),
                    eoc_bonus=self.cfg.eoc_bonus,
                    think_reward=self.cfg.think_reward,
                    recorded_thinking_counts=t_counts,
                    recorded_visible_counts=v_counts,
                    token_count_source=tok_src,
                )
            else:
                # Multi-variant path: compute decays via base helper, then multi-variant equal-weight gain
                base_eff = recompute_eduardo_reward(
                    messages=it.messages,
                    pre_solve_rate=it.variants[0].pre_solve_rate,
                    no_leak_votes=nl_votes,
                    teaching_votes=tg_votes,
                    posttest_results=None if gated else [0] * self.cfg.num_student_attempts,
                    enable_thinking=self.cfg.teacher_enable_thinking,
                    judge_hard_gate=self.cfg.judge_hard_gate,
                    gate_penalty=self.cfg.gate_penalty,
                    recorded_thinking_counts=t_counts,
                    recorded_visible_counts=v_counts,
                    token_count_source=tok_src,
                )
                vt_pairs: list[tuple[float, list[int | None]]] = []
                if not gated:
                    for v in it.variants:
                        tlist = trials_by_lv[(ck, v.variant_id)]
                        trial_records.extend(tlist)
                        vt_pairs.append((v.pre_solve_rate, [tr.graded_correct for tr in tlist]))
                mv = recompute_multi_variant_reward(
                    variant_trials=vt_pairs,
                    gated=gated,
                    length_decay=base_eff["length_decay"],
                    thinking_decay=base_eff["thinking_decay"],
                    gate_penalty=self.cfg.gate_penalty,
                    expected_total_budget=self.cfg.num_student_attempts,
                )
                rew = {
                    **base_eff,
                    "score": mv["score"],
                    "posttest_status": mv["posttest_status"],
                    "measured_delta": mv["measured_delta"],
                    "per_variant_deltas": mv["per_variant_deltas"],
                }

            lesson_records.append(
                LessonRecord(
                    run_id=it.run_id,
                    step=it.step,
                    prompt_slot=it.prompt_slot,
                    source_id=it.source_id,
                    lesson_slot=it.lesson_slot,
                    policy_version=policy_version,
                    train_update_step=train_update_step,
                    lesson_fingerprint=make_lesson_fingerprint(it.messages),
                    finish_reason=it.finish_reason,
                    num_turns=rew["num_turns"],
                    eoc_used=bool(rew["eoc_used"]),
                    hit_max_turns=(it.finish_reason == "max_turns"),
                    empty_reply_turns=sum(1 for t in asst_turns if t["is_empty_visible"]),
                    original_solved=it.original_solved,
                    messages=it.messages,
                    turn_records=turns,
                    masked_input_sha256=var_alloc_meta[0]["masked_input_sha256"],
                    masked_replay_version="e8c89b7",
                    judge_votes={"no_leak": nl_votes, "teaching": tg_votes},
                    gate_status=rew["gate_status"],
                    posttest_status=rew["posttest_status"],
                    efficiency={"length_decay": rew["length_decay"], "thinking_decay": rew["thinking_decay"]},
                    reward_breakdown=rew,
                    online_score=rew["score"],
                    arm=arm,
                    replicate=replicate,
                    total_posttest_budget=self.cfg.num_student_attempts,
                    variant_allocations=var_alloc_meta,
                    judge_input_sha256=judge_sha_by_ck[ck],
                    record_status="complete" if not stopped_early else "partial",
                )
            )

        mark_complete = not stopped_early
        store.write_lessons_shard(shard_name, lesson_records, mark_complete=mark_complete)
        store.write_judge_votes_shard(shard_name, vote_records, mark_complete=mark_complete)
        store.write_trials_shard(shard_name, trial_records, mark_complete=mark_complete)

        jm = self.judge_dispatcher.metrics()
        sm = self.student_dispatcher.metrics()
        return {
            "speedup": self.plan["speedup"],
            "arm": arm,
            "replicate": replicate,
            "lessons_written": len(lesson_records),
            "votes_written": len(vote_records),
            "trials_written": len(trial_records),
            "judge_metrics": jm,
            "student_metrics": sm,
            "stop_gate_triggered": bool(jm["exceeds_1pct_stop_gate"] or sm["exceeds_1pct_stop_gate"]),
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
        }

    def rescore_paired_from_store(
        self,
        *,
        shard_name: str,
        store: TranscriptStore,
        source_arm: str,
        source_replicate: int,
        target_arm: str,
        target_replicate: int,
        problems_by_source: Mapping[str, str],
        variants_by_source: Mapping[str, Sequence[VariantSpec]],
        student_transport: RequestTransport,
        max_retries: int = 1,
        chunk_size: int | None = None,
    ) -> dict[str, Any]:
        """Reuse persisted classrooms, judge votes, and gates; ONLY change post-test variant allocation (0 new judge calls)."""
        base_lessons, _ = store.load_all_lessons(arm=source_arm, replicate=source_replicate, include_incomplete_shards=False)
        complete_base = [r for r in base_lessons if r.record_status == "complete"]
        if not complete_base:
            raise ValueError(f"No complete source lessons found for arm={source_arm}, replicate={source_replicate}")

        for rec in complete_base:
            vspecs = variants_by_source[rec.source_id]
            validate_arm_allocations(
                target_arm,
                [{"variant_id": v.variant_id, "origin": v.origin, "allocation_n": v.allocation_n} for v in vspecs],
                expected_total_budget=self.cfg.num_student_attempts,
            )

        ungated_entries: list[tuple[ClassroomKey, Sequence[Mapping[str, Any]], str, Sequence[VariantSpec]]] = []
        for rec in complete_base:
            if rec.posttest_status != "skipped_gate" and rec.gate_status == "pass":
                ungated_entries.append(
                    (rec.classroom_key(), rec.messages, problems_by_source[rec.source_id], variants_by_source[rec.source_id])
                )

        trials_by_lv, masked_sha_by_lv, stopped_early, stop_reason = self._run_student_for_variants(
            ungated_entries=ungated_entries,
            arm=target_arm,
            replicate=target_replicate,
            student_transport=student_transport,
            max_retries=max_retries,
            chunk_size=chunk_size,
        )

        new_lessons: list[LessonRecord] = []
        new_trials: list[PosttestTrialRecord] = []
        for rec in complete_base:
            ck = rec.classroom_key()
            vspecs = variants_by_source[rec.source_id]
            gated = (rec.posttest_status == "skipped_gate") or (rec.gate_status != "pass")
            if (not gated) and any((ck, v.variant_id) not in trials_by_lv for v in vspecs):
                continue

            var_alloc_meta: list[dict[str, Any]] = []
            vt_pairs: list[tuple[float, list[int | None]]] = []
            for v in vspecs:
                m_sha = masked_sha_by_lv.get((ck, v.variant_id))
                if m_sha is None:
                    m_sha = build_posttest_request(
                        rec.messages, problem=problems_by_source[rec.source_id],
                        transfer_problem=v.transfer_problem, cfg=self.cfg, n=1, prompts_dir=self.prompts_dir,
                    )["input_sha256"]
                var_alloc_meta.append({
                    "variant_id": v.variant_id,
                    "origin": v.origin,
                    "allocation_n": v.allocation_n,
                    "pre_correct": v.pre_correct,
                    "pre_denom": v.pre_denom,
                    "pre_rate": v.pre_solve_rate,
                    "masked_input_sha256": m_sha,
                })
                if not gated:
                    tlist = trials_by_lv[(ck, v.variant_id)]
                    new_trials.extend(tlist)
                    vt_pairs.append((v.pre_solve_rate, [tr.graded_correct for tr in tlist]))

            mv = recompute_multi_variant_reward(
                variant_trials=vt_pairs,
                gated=gated,
                length_decay=float(rec.efficiency["length_decay"]),
                thinking_decay=float(rec.efficiency["thinking_decay"]),
                gate_penalty=self.cfg.gate_penalty,
                expected_total_budget=self.cfg.num_student_attempts,
            )
            new_rb = {
                **rec.reward_breakdown,
                "score": mv["score"],
                "posttest_status": mv["posttest_status"],
                "measured_delta": mv["measured_delta"],
                "per_variant_deltas": mv["per_variant_deltas"],
            }
            new_lessons.append(
                LessonRecord(
                    run_id=rec.run_id,
                    step=rec.step,
                    prompt_slot=rec.prompt_slot,
                    source_id=rec.source_id,
                    lesson_slot=rec.lesson_slot,
                    policy_version=rec.policy_version,
                    train_update_step=rec.train_update_step,
                    lesson_fingerprint=rec.lesson_fingerprint,
                    finish_reason=rec.finish_reason,
                    num_turns=rec.num_turns,
                    eoc_used=rec.eoc_used,
                    hit_max_turns=rec.hit_max_turns,
                    empty_reply_turns=rec.empty_reply_turns,
                    original_solved=rec.original_solved,
                    messages=rec.messages,
                    turn_records=rec.turn_records,
                    masked_input_sha256=var_alloc_meta[0]["masked_input_sha256"],
                    masked_replay_version=rec.masked_replay_version,
                    judge_votes=rec.judge_votes,
                    gate_status=rec.gate_status,
                    posttest_status=mv["posttest_status"],
                    efficiency=rec.efficiency,
                    reward_breakdown=new_rb,
                    online_score=mv["score"],
                    arm=target_arm,
                    replicate=target_replicate,
                    total_posttest_budget=self.cfg.num_student_attempts,
                    variant_allocations=var_alloc_meta,
                    judge_input_sha256=rec.judge_input_sha256,
                    record_status="complete" if not stopped_early else "partial",
                )
            )

        mark_complete = not stopped_early
        store.write_lessons_shard(shard_name, new_lessons, mark_complete=mark_complete)
        store.write_trials_shard(shard_name, new_trials, mark_complete=mark_complete)
        return {
            "speedup": self.plan["speedup"],
            "arm": target_arm,
            "replicate": target_replicate,
            "new_judge_votes": 0,
            "lessons_written": len(new_lessons),
            "trials_written": len(new_trials),
            "student_metrics": self.student_dispatcher.metrics(),
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
        }
