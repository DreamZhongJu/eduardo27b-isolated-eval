"""Unified T-084 collection entry wiring off/v2 switch across judge votes, gate skip, post-test, and persistence."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .config import T084OriginalConfig, resolve_v2_plan, validate_control_variables
from .persistence import (
    JudgeVoteRecord,
    LessonRecord,
    PosttestTrialRecord,
    TranscriptStore,
    make_lesson_fingerprint,
)
from .reward_and_batching import (
    BatchingDispatcher,
    SlotRequest,
    majority_vote_decision,
    recompute_eduardo_reward,
)
from .views_and_thinking import (
    build_posttest_masked_view,
    build_turn_breakdowns,
)


@dataclass(frozen=True)
class ClassroomInput:
    run_id: str
    step: int
    prompt_slot: int
    source_id: str
    lesson_slot: int
    problem: str
    answer: str
    transfer_problem: str
    variant_id: str
    pre_correct: int
    pre_denom: int
    pre_solve_rate: float
    messages: list[dict[str, str]]
    origin: str = "paper_transfer"
    direction: str = "original"


class T084Collector:
    """Single collection entry switching --speedup off|v2 end-to-end."""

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

    def collect_batch(
        self,
        *,
        shard_name: str,
        items: Sequence[ClassroomInput],
        store: TranscriptStore,
        judge_transport: Callable[[tuple[Any, ...], int], Sequence[tuple[int, str | None]] | None],
        student_transport: Callable[[tuple[Any, ...], int], Sequence[tuple[int, int | None]] | None],
        max_retries: int = 1,
        tokenizer: Any = None,
        policy_version: str = "Qwen3.8-27B@step0",
        train_update_step: int | None = None,
        arm: str = "author_16",
        replicate: int = 0,
    ) -> dict[str, Any]:
        """Run judge (2x3 votes) -> hard gate -> post-test (16 trials if ungated) -> persist shards."""
        # 1. Schedule all judge votes (no_leak x3 + teaching x3)
        judge_reqs: list[SlotRequest] = []
        for it in items:
            lk = (it.run_id, it.step, it.prompt_slot, it.source_id, it.lesson_slot)
            for crit in ("no_leak", "teaching"):
                gk = (lk, crit, f"temp={self.cfg.judge_temperature}")
                for vs in range(self.cfg.judge_votes):
                    judge_reqs.append(SlotRequest(group_key=gk, slot_id=vs))

        j_batches = self.judge_dispatcher.build_physical_batches(judge_reqs)
        self.judge_dispatcher.execute_batches(j_batches, judge_transport, is_retry=False)
        for _ in range(max_retries):
            if not self.judge_dispatcher.failed:
                break
            self.judge_dispatcher.retry_failed(judge_transport)

        # 2. Evaluate gates & schedule student post-test ONLY for ungated lessons
        gate_info: dict[tuple[Any, ...], tuple[list[str | None], list[str | None], bool]] = {}
        student_reqs: list[SlotRequest] = []
        vote_records: list[JudgeVoteRecord] = []

        for it in items:
            lk = (it.run_id, it.step, it.prompt_slot, it.source_id, it.lesson_slot)
            nl_gk = (lk, "no_leak", f"temp={self.cfg.judge_temperature}")
            tg_gk = (lk, "teaching", f"temp={self.cfg.judge_temperature}")
            nl_votes = [self.judge_dispatcher.get_slot_value(nl_gk, vs) for vs in range(self.cfg.judge_votes)]
            tg_votes = [self.judge_dispatcher.get_slot_value(tg_gk, vs) for vs in range(self.cfg.judge_votes)]
            for crit, gk, vlist in (("no_leak", nl_gk, nl_votes), ("teaching", tg_gk, tg_votes)):
                for vs, dec in enumerate(vlist):
                    meta = self.judge_dispatcher.choice_meta.get((gk, vs), {})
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
                            raw_response=None if dec is None else f'{{"decision":"{dec}"}}',
                            tech_failed=(dec is None),
                            request_id=str(meta.get("request_id", "")),
                            choice_index=int(meta.get("choice_index", 0)),
                            retries=int(meta.get("retries", 0)),
                        )
                    )
            nl_dec, _ = majority_vote_decision(nl_votes, expected_votes=self.cfg.judge_votes)
            tg_dec, _ = majority_vote_decision(tg_votes, expected_votes=self.cfg.judge_votes)
            gated = self.cfg.judge_hard_gate and ((nl_dec == "REJECT") or (tg_dec == "REJECT"))
            gate_info[lk] = (nl_votes, tg_votes, gated)
            if not gated:
                sgk = (lk, arm, it.variant_id, f"temp={self.cfg.student_temperature}")
                for ts in range(self.cfg.num_student_attempts):
                    student_reqs.append(SlotRequest(group_key=sgk, slot_id=ts))

        if student_reqs:
            s_batches = self.student_dispatcher.build_physical_batches(student_reqs)
            self.student_dispatcher.execute_batches(s_batches, student_transport, is_retry=False)
            for _ in range(max_retries):
                if not self.student_dispatcher.failed:
                    break
                self.student_dispatcher.retry_failed(student_transport)

        # 3. Build LessonRecord & PosttestTrialRecord and persist via TranscriptStore
        lesson_records: list[LessonRecord] = []
        trial_records: list[PosttestTrialRecord] = []

        for it in items:
            lk = (it.run_id, it.step, it.prompt_slot, it.source_id, it.lesson_slot)
            nl_votes, tg_votes, gated = gate_info[lk]
            pt_results: list[int | None] | None = None
            if not gated:
                sgk = (lk, arm, it.variant_id, f"temp={self.cfg.student_temperature}")
                pt_results = [
                    self.student_dispatcher.get_slot_value(sgk, ts)
                    for ts in range(self.cfg.num_student_attempts)
                ]
                for ts, val in enumerate(pt_results):
                    meta = self.student_dispatcher.choice_meta.get((sgk, ts), {})
                    trial_records.append(
                        PosttestTrialRecord(
                            run_id=it.run_id,
                            step=it.step,
                            prompt_slot=it.prompt_slot,
                            source_id=it.source_id,
                            lesson_slot=it.lesson_slot,
                            arm=arm,
                            replicate=replicate,
                            variant_id=it.variant_id,
                            trial_slot=ts,
                            origin=it.origin,
                            variant_version="t023",
                            direction=it.direction,
                            pre_correct=it.pre_correct,
                            pre_denom=it.pre_denom,
                            pre_rate=it.pre_solve_rate,
                            pretest_version="t023_hybrid_bf16",
                            measured_gap=None,
                            allocation_n=self.cfg.num_student_attempts,
                            raw_response=None if val is None else f"\\boxed{{{val}}}",
                            graded_correct=val,
                            incorrect_format=False,
                            tech_failed=(val is None),
                            request_id=str(meta.get("request_id", "")),
                            choice_index=int(meta.get("choice_index", 0)),
                            retries=int(meta.get("retries", 0)),
                            sampling_seed=self.cfg.seed,
                            shared_sample_id=None,
                        )
                    )

            turns = [t.to_dict() for t in build_turn_breakdowns(it.messages, enable_thinking=self.cfg.teacher_enable_thinking, tokenizer=tokenizer)]
            asst_turns = [t for t in turns if t["role"] == "assistant"]
            rew = recompute_eduardo_reward(
                messages=it.messages,
                pre_solve_rate=it.pre_solve_rate,
                no_leak_votes=nl_votes,
                teaching_votes=tg_votes,
                posttest_results=pt_results,
                enable_thinking=self.cfg.teacher_enable_thinking,
                judge_hard_gate=self.cfg.judge_hard_gate,
                gate_penalty=self.cfg.gate_penalty,
                judge_penalty=self.cfg.judge_penalty,
                max_tokens_per_turn=float(self.cfg.max_tokens_per_turn),
                max_thinking_tokens_per_turn=float(self.cfg.max_thinking_tokens_per_turn),
                eoc_bonus=self.cfg.eoc_bonus,
                think_reward=self.cfg.think_reward,
                expected_votes=self.cfg.judge_votes,
                expected_attempts=self.cfg.num_student_attempts,
                recorded_thinking_counts=[t["thinking_tokens"] for t in asst_turns],
                recorded_visible_counts=[t["visible_tokens"] for t in asst_turns],
                token_count_source=asst_turns[0]["token_count_source"] if asst_turns else "none",
            )
            _, masked_sha = build_posttest_masked_view(
                it.messages,
                problem=it.problem,
                transfer_problem=it.transfer_problem,
                omit_teacher_turns=self.cfg.omit_teacher_turns,
                enable_thinking=self.cfg.teacher_enable_thinking,
                prompts_dir=self.prompts_dir,
            )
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
                    finish_reason="end_of_conversation" if rew["eoc_used"] else "max_turns",
                    num_turns=rew["num_turns"],
                    eoc_used=bool(rew["eoc_used"]),
                    hit_max_turns=not bool(rew["eoc_used"]),
                    empty_reply_turns=sum(1 for t in asst_turns if t["is_empty_visible"]),
                    original_solved=None,
                    messages=it.messages,
                    turn_records=turns,
                    masked_input_sha256=masked_sha,
                    masked_replay_version="e8c89b7",
                    judge_votes={"no_leak": nl_votes, "teaching": tg_votes},
                    gate_status=rew["gate_status"],
                    posttest_status=rew["posttest_status"],
                    efficiency={"length_decay": rew["length_decay"], "thinking_decay": rew["thinking_decay"]},
                    reward_breakdown=rew,
                    online_score=rew["score"],
                    arm=arm,
                    total_posttest_budget=self.cfg.num_student_attempts,
                    record_status="complete",
                )
            )

        store.write_lessons_shard(shard_name, lesson_records, mark_complete=True)
        store.write_judge_votes_shard(shard_name, vote_records, mark_complete=True)
        store.write_trials_shard(shard_name, trial_records, mark_complete=True)

        jm = self.judge_dispatcher.metrics()
        sm = self.student_dispatcher.metrics()
        return {
            "speedup": self.plan["speedup"],
            "lessons_written": len(lesson_records),
            "votes_written": len(vote_records),
            "trials_written": len(trial_records),
            "judge_metrics": jm,
            "student_metrics": sm,
            "stop_triggered": bool(jm["exceeds_1pct_stop_gate"] or sm["exceeds_1pct_stop_gate"]),
        }
