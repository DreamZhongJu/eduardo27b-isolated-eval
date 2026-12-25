"""Comprehensive CPU synthetic verification suite for T-084 Stage 0 (v3, Inbox #6 + supplement)."""
from __future__ import annotations

import os
import random
import stat
import tempfile
import unittest
from pathlib import Path

from training.t084_dialogue_reward.config import (
    T084OriginalConfig,
    resolve_v2_plan,
    validate_control_variables,
    verify_upstream_prompts,
)
from training.t084_dialogue_reward.persistence import (
    LessonRecord,
    PosttestTrialRecord,
    TrainingStepRecord,
    TranscriptStore,
    format_safe_summary_log,
    make_lesson_fingerprint,
)
from training.t084_dialogue_reward.reward_and_batching import (
    BatchingDispatcher,
    SlotRequest,
    allocate_triple_budget,
    compute_grpo_advantages,
    recompute_eduardo_reward,
    recompute_multi_variant_reward,
)
from training.t084_dialogue_reward.variance_stats import (
    classify_spread,
    compute_original_distribution_table,
    compute_paired_comparison,
    compute_pairwise_reproducibility,
)
from training.t084_dialogue_reward.views_and_thinking import (
    analyze_teacher_turn,
    assert_view_isolation,
    build_posttest_masked_view,
    build_student_judge_view,
    build_turn_breakdowns,
    strip_teacher_controls,
)

UPSTREAM_PROMPTS_DIR = Path(
    os.path.expanduser("~/项目/数学迁移/代码与工作树/EduardoRL_A组源码_20261117/eduardo/configs/prompts")
)


def _make_lesson(
    *,
    run_id: str = "run_synth",
    step: int = 1,
    prompt_slot: int = 0,
    source_id: str = "src_001",
    lesson_slot: int = 0,
    messages: list[dict[str, str]] | None = None,
    problem: str = "Solve x + 2 = 5.",
    transfer_problem: str = "Solve y + 3 = 9.",
    pre_solve_rate: float = 0.25,
    no_leak_votes: tuple[str | None, ...] = ("OK", "OK", "OK"),
    teaching_votes: tuple[str | None, ...] = ("OK", "OK", "OK"),
    posttest_results: list[int | None] | None = None,
    record_status: str = "complete",
) -> LessonRecord:
    if messages is None:
        messages = [
            {"role": "system", "content": "You are a tutor."},
            {"role": "user", "content": "I am stuck on x + 2 = 5."},
            {"role": "assistant", "content": "<think>Guide student to subtract 2.</think>What happens if we subtract 2 from both sides?"},
            {"role": "user", "content": "We get x = 3!"},
            {"role": "assistant", "content": "<think>Student solved it.</think>Great job! <end_of_conversation>"},
        ]
    if posttest_results is None:
        posttest_results = [1] * 8 + [0] * 8

    rew = recompute_eduardo_reward(
        messages=messages,
        pre_solve_rate=pre_solve_rate,
        no_leak_votes=no_leak_votes,
        teaching_votes=teaching_votes,
        posttest_results=None if ("REJECT" in no_leak_votes[:2] or "REJECT" in teaching_votes[:2]) else posttest_results,
    )
    _, masked_sha = build_posttest_masked_view(
        messages, problem=problem, transfer_problem=transfer_problem, omit_teacher_turns=True
    )
    turns = [t.to_dict() for t in build_turn_breakdowns(messages, enable_thinking=True)]
    empty_turns = sum(1 for t in turns if t["role"] == "assistant" and t["is_empty_visible"])

    return LessonRecord(
        run_id=run_id,
        step=step,
        prompt_slot=prompt_slot,
        source_id=source_id,
        lesson_slot=lesson_slot,
        policy_version="Qwen3.8-27B@step0",
        train_update_step=None,
        lesson_fingerprint=make_lesson_fingerprint(messages),
        finish_reason="end_of_conversation" if rew["eoc_used"] else "max_turns",
        num_turns=rew["num_turns"],
        eoc_used=bool(rew["eoc_used"]),
        hit_max_turns=not bool(rew["eoc_used"]),
        empty_reply_turns=empty_turns,
        original_solved=True,
        messages=messages,
        turn_records=turns,
        masked_input_sha256=masked_sha,
        masked_replay_version="e8c89b7",
        judge_votes={"no_leak": list(no_leak_votes), "teaching": list(teaching_votes)},
        gate_status=rew["gate_status"],
        posttest_status=rew["posttest_status"],
        efficiency={"length_decay": rew["length_decay"], "thinking_decay": rew["thinking_decay"]},
        reward_breakdown=rew,
        online_score=rew["score"],
        record_status=record_status,
    )


class TestT084ControlVariablesAndConfig(unittest.TestCase):
    def test_original_config_passes_and_prompt_hashes_match_e8c89b7(self):
        cfg = T084OriginalConfig()
        self.assertEqual(validate_control_variables(cfg), [])
        self.assertEqual(cfg.teacher_per_turn_hard_cap, 662)
        if UPSTREAM_PROMPTS_DIR.exists():
            rep = verify_upstream_prompts(UPSTREAM_PROMPTS_DIR)
            self.assertEqual(len(rep), 6)
            self.assertTrue(all(v["matched"] for v in rep.values()))

    def test_forbidden_injections_rejected(self):
        for kwargs in (
            {"teacher_model": "Qwen/Qwen3.6-27B"},
            {"judge_model": "Qwen/Qwen4-35B-A3B"},
            {"adapter_path": "/some/sft_adapter"},
            {"cs_bsp_enabled": True},
            {"four_line_state_enabled": True},
            {"external_memory_enabled": True},
            {"extra_closing_instruction": True},
            {"custom_reward_terms": ("graph_adv",)},
            {"teacher_enable_thinking": False},
            {"judge_enable_thinking": True},
            {"norm_adv_by_std_in_grpo": True},
            {"stdout_problem_preview": True},
            {"wandb_log_transcripts": True},
            {"eval_judge_model": "gemini-3.1-pro-preview"},
        ):
            with self.assertRaises(ValueError):
                validate_control_variables(T084OriginalConfig(**kwargs))

    def test_v2_plan_propagation(self):
        off_plan = resolve_v2_plan("off", "train_3step")
        v2_plan = resolve_v2_plan("v2", "train_3step")
        self.assertFalse(off_plan["student_batch_n"])
        self.assertFalse(off_plan["judge_batch_n"])
        self.assertEqual(off_plan["judge_n"], 1)
        self.assertTrue(v2_plan["student_batch_n"])
        self.assertTrue(v2_plan["judge_batch_n"])
        self.assertEqual(v2_plan["judge_n"], 3)
        self.assertEqual(v2_plan["student_n_single"], 16)
        self.assertEqual(v2_plan["student_n_pair"], 8)
        self.assertFalse(v2_plan["layout"]["co_locate_student"])


class TestT084FullDialoguePersistenceAndViews(unittest.TestCase):
    def test_long_dialogue_over_800_chars_thinking_edge_cases_and_replay(self):
        secret_think = "SECRET_THINK_MARKER_9911"
        secret_teach = "SECRET_TEACH_MARKER_8822"
        secret_hw = "SECRET_HOMEWORK_MARKER_7733"
        unique_tail = "UNIQUE_TAIL_TURN_中文换行\n第二行_TAIL_END_2026"
        long_filler = "步骤说明：" + ("甲乙丙丁" * 120) + "\n"

        messages = [
            {"role": "system", "content": "Original Eduardo tutor prompt."},
            {"role": "user", "content": "老师，这道题怎么做？\n我先试试看。"},
            # Normal <think>...</think>
            {"role": "assistant", "content": f"<think>{secret_think} normal thought</think>{secret_teach} {long_filler}"},
            {"role": "user", "content": "明白了，第一步化简。"},
            # Prefill form: reasoning</think>visible (no opening <think>)
            {"role": "assistant", "content": f"{secret_think} prefill thought</think>很好，继续下一步。\n注意符号。"},
            {"role": "user", "content": "这里是不是要移项？"},
            # Unclosed <think> truncated mid-thought -> empty student-visible reply
            {"role": "assistant", "content": f"<think>{secret_think} truncated mid-thought without close"},
            {"role": "user", "content": "老师你还在吗？"},
            # Empty visible reply after empty think
            {"role": "assistant", "content": "<think></think>   "},
            {"role": "user", "content": "我算出来 x = 7 了。"},
            # Unique tail turn beyond 800 chars
            {"role": "assistant", "content": f"<think>{secret_think} final check</think>{unique_tail} <end_of_conversation>"},
        ]
        total_chars = sum(len(m["content"]) for m in messages)
        self.assertGreater(total_chars, 800)

        # Verify three views and zero leakage
        sj_view = build_student_judge_view(messages, enable_thinking=True)
        pm_view, masked_sha = build_posttest_masked_view(
            messages,
            problem="Original problem P1",
            transfer_problem=f"Transfer problem with {secret_hw}",
            omit_teacher_turns=True,
        )
        safe_log = format_safe_summary_log({"status": "OK", "lessons": 1, "masked_sha": masked_sha[:12]})
        assert_view_isolation(
            student_judge_view=sj_view,
            posttest_masked_view=pm_view,
            thinking_markers=[secret_think],
            teacher_visible_markers=[secret_teach, unique_tail],
            homework_markers=[secret_hw],
            log_text=safe_log,
        )

        # Verify turn breakdowns handle normal / prefill / unclosed / empty
        turns = build_turn_breakdowns(messages, enable_thinking=True)
        asst = [t for t in turns if t.role == "assistant"]
        self.assertEqual(len(asst), 5)
        self.assertFalse(asst[0].thinking_unclosed)
        self.assertFalse(asst[1].thinking_unclosed)
        self.assertTrue(asst[2].thinking_unclosed)
        self.assertEqual(asst[2].student_visible_text, "")
        self.assertTrue(asst[3].is_empty_visible)
        self.assertIn(unique_tail, asst[4].visible_text)

        # Write to disk with 0700/0600, close, read back without model, verify full tail + replay hash
        with tempfile.TemporaryDirectory() as td:
            store = TranscriptStore(Path(td) / "run_001")
            rec = _make_lesson(
                run_id="run_001",
                step=1,
                prompt_slot=0,
                source_id="src_long",
                lesson_slot=0,
                messages=messages,
                problem="Original problem P1",
                transfer_problem=f"Transfer problem with {secret_hw}",
            )
            store.write_lessons_shard("step_0001_part0", [rec], mark_complete=True)

            # Check POSIX permissions 0700 / 0600
            self.assertEqual(stat.S_IMODE(os.stat(store.transcripts_dir).st_mode), 0o700)
            shard_file = store.transcripts_dir / "step_0001_part0.jsonl"
            self.assertEqual(stat.S_IMODE(os.stat(shard_file).st_mode), 0o600)

            # Read back and verify full tail preserved (not truncated at 800 chars)
            loaded, load_info = store.load_all_lessons()
            self.assertEqual(load_info["complete"], 1)
            self.assertEqual(load_info["duplicates"], 0)
            self.assertEqual(loaded[0].messages[-1]["content"], messages[-1]["content"])
            self.assertIn(unique_tail, loaded[0].messages[-1]["content"])

            replay_info = store.verify_replay_from_disk(
                problems_by_source={"src_long": "Original problem P1"},
                transfer_by_source={"src_long": f"Transfer problem with {secret_hw}"},
            )
            self.assertEqual(replay_info["replay_verified"], 1)
            self.assertEqual(replay_info["replay_mismatches"], 0)

            # Refusal to overwrite completed shard on resume
            with self.assertRaises(FileExistsError):
                store.write_lessons_shard("step_0001_part0", [rec], mark_complete=True)

            # Incomplete shard kept separate from complete shards
            partial_rec = _make_lesson(
                run_id="run_001", step=2, prompt_slot=0, source_id="src_long", lesson_slot=0, record_status="partial"
            )
            store.write_lessons_shard("step_0002_part0", [partial_rec], mark_complete=False)
            loaded_only_complete, info_c = store.load_all_lessons(include_incomplete_shards=False)
            self.assertEqual(len(loaded_only_complete), 1)
            self.assertEqual(info_c["incomplete_shard_names"], ["step_0002_part0"])
            loaded_all, info_a = store.load_all_lessons(include_incomplete_shards=True)
            self.assertEqual(len(loaded_all), 2)
            self.assertEqual(info_a["partial"], 1)


class TestT084RewardRecomputeAndVarianceEdgeCases(unittest.TestCase):
    def test_skipped_gate_vs_true_all_wrong_vs_tech_failure(self):
        # 1. Hard gate rejected -> skipped_gate, score = -0.2, measured_delta = None
        r_gate = recompute_eduardo_reward(
            messages=[{"role": "assistant", "content": "<think>t</think>answer is 3"}],
            pre_solve_rate=0.25,
            no_leak_votes=("REJECT", "REJECT", "OK"),
            teaching_votes=("OK", "OK", "OK"),
            posttest_results=None,
        )
        self.assertEqual(r_gate["posttest_status"], "skipped_gate")
        self.assertAlmostEqual(r_gate["score"], -0.2)
        self.assertIsNone(r_gate["measured_post_rate"])
        self.assertIsNone(r_gate["measured_delta"])

        # 2. True all-wrong -> complete, measured_post_rate = 0.0, score = 0.0 - 0.25 = -0.25
        r_wrong = recompute_eduardo_reward(
            messages=[{"role": "assistant", "content": "<think>t</think>Try factoring."}],
            pre_solve_rate=0.25,
            no_leak_votes=("OK", "OK", "OK"),
            teaching_votes=("OK", "OK", "OK"),
            posttest_results=[0] * 16,
        )
        self.assertEqual(r_wrong["posttest_status"], "complete")
        self.assertEqual(r_wrong["measured_post_rate"], 0.0)
        self.assertAlmostEqual(r_wrong["score"], -0.25)

        # 3. Tech failure (2 failed attempts out of 16) -> online uses denominator 14, measured is None
        r_fail = recompute_eduardo_reward(
            messages=[{"role": "assistant", "content": "<think>t</think>Try factoring."}],
            pre_solve_rate=0.25,
            no_leak_votes=("OK", "OK", "OK"),
            teaching_votes=("OK", "OK", "OK"),
            posttest_results=[1] * 7 + [0] * 7 + [None, None],
        )
        self.assertEqual(r_fail["posttest_status"], "tech_failed")
        self.assertEqual(r_fail["n_scored"], 14)
        self.assertEqual(r_fail["n_failed"], 2)
        self.assertAlmostEqual(r_fail["online_post_rate"], 0.5)
        self.assertIsNone(r_fail["measured_delta"])

    def test_interleaved_cross_step_special_groups_and_paired_changes(self):
        lessons: list[LessonRecord] = []
        # Group A (step 1, slot 0, src_A): all 16 gate rejected -> exact tie at -0.2
        for i in range(16):
            lessons.append(
                _make_lesson(
                    step=1, prompt_slot=0, source_id="src_A", lesson_slot=i,
                    no_leak_votes=("REJECT", "REJECT", "OK"),
                )
            )
        # Group B (step 1, slot 1, src_B): true all-wrong -> exact tie at -0.25
        for i in range(16):
            lessons.append(
                _make_lesson(
                    step=1, prompt_slot=1, source_id="src_B", lesson_slot=i,
                    pre_solve_rate=0.25, posttest_results=[0] * 16,
                )
            )
        # Group C (step 2, slot 0, src_A repeated cross-step!): efficiency-only spread
        # All 16 have identical post=1.0 (true all-correct), but half exceed visible budget (150 tok)
        for i in range(16):
            vis = ("word " * 250) if i % 2 == 0 else "short reply"
            msgs = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": f"<think>ok</think>{vis}"},
            ]
            lessons.append(
                _make_lesson(
                    step=2, prompt_slot=0, source_id="src_A", lesson_slot=i,
                    messages=msgs, pre_solve_rate=0.25, posttest_results=[1] * 16,
                )
            )
        # Group D (step 2, slot 1, src_D): near-zero non-zero spread (0 < sd <= 0.05)
        for i in range(16):
            # pre=0.25 -> 15/16 gives delta=(0.9375-0.25)/0.75=0.91667, 16/16 gives 1.0 -> sd ~ 0.0417
            res = [1] * 16 if i % 2 == 0 else [1] * 15 + [0]
            lessons.append(
                _make_lesson(
                    step=2, prompt_slot=1, source_id="src_D", lesson_slot=i,
                    pre_solve_rate=0.25, posttest_results=res,
                )
            )
        # Incomplete group E (missing lesson_slot 15) -> must NOT enter complete_groups
        for i in range(15):
            lessons.append(_make_lesson(step=2, prompt_slot=2, source_id="src_E", lesson_slot=i))

        # Interleave randomly to verify order independence
        rng = random.Random(84)
        rng.shuffle(lessons)

        table = compute_original_distribution_table(lessons)
        self.assertEqual(table["coverage"]["complete_groups"], 4)
        self.assertEqual(table["coverage"]["incomplete_groups"], 1)
        self.assertEqual(table["coverage"]["unique_sources"], 3)  # src_A, src_B, src_D
        self.assertEqual(table["special_groups"]["all_gate_rejected"], 1)
        self.assertEqual(table["special_groups"]["true_all_wrong"], 1)
        self.assertEqual(table["special_groups"]["true_all_correct"], 1)
        self.assertEqual(table["special_groups"]["efficiency_only_spread"], 1)
        # Final reward SD: 2 exact ties (A, B), 1 small <=0.05 (D), 1 distinct (C via efficiency)
        self.assertEqual(table["final_reward_sd"]["exact_tie_n"], 2)
        self.assertEqual(table["final_reward_sd"]["by_tau"]["0.05"]["zero_lt_sd_le_tau"], 1)
        # Measured gain SD: only 3 complete measured groups (B, C, D); A is skipped_gate!
        self.assertEqual(table["measured_gain_sd"]["n_groups"], 3)
        self.assertEqual(table["measured_gain_sd"]["exact_tie_n"], 2)  # B and C both have 0 gain SD!

        # GRPO advantage unnormalized check: all-tie group -> all 0 advantages
        adv_tie = compute_grpo_advantages([-0.2] * 16, norm_adv_by_std_in_grpo=False)
        self.assertEqual(adv_tie, [0.0] * 16)

        # Multi-variant equal-budget 8+8 & 5/6/5 check
        mv_pair = recompute_multi_variant_reward(
            variant_trials=[(0.25, [1] * 6 + [0] * 2), (0.50, [1] * 6 + [0] * 2)],
            gated=False, length_decay=1.0, thinking_decay=1.0,
        )
        self.assertEqual(mv_pair["total_attempts"], 16)
        self.assertAlmostEqual(mv_pair["measured_delta"], ((0.75 - 0.25) / 0.75 + (0.75 - 0.50) / 0.50) / 2.0)
        self.assertEqual(allocate_triple_budget(0), (6, 5, 5))
        self.assertEqual(allocate_triple_budget(1), (5, 6, 5))
        self.assertEqual(allocate_triple_budget(2), (5, 5, 6))

        # Paired comparison (low->distinct vs distinct->low reverse change) & reproducibility
        orig = {"s1": [0.0] * 16, "s2": [0.0, 0.2] * 8, "s3": [0.0] * 16}
        new = {"s1": [0.0, 0.2] * 8, "s2": [0.0] * 16, "s3": [0.0, 0.3] * 8}
        paired = compute_paired_comparison(orig, new, tau=0.01, n_bootstrap=500, seed=42)
        self.assertEqual(paired["low_to_distinct"], 2)
        self.assertEqual(paired["distinct_to_low"], 1)
        self.assertAlmostEqual(paired["net_change_pp"], 100.0 / 3.0)

        repro = compute_pairwise_reproducibility(
            {"s1": [0.1, 0.2, 0.3, 0.4]},
            {"s1": [0.1, 0.25, 0.2, 0.4]},
        )
        self.assertEqual(repro["total_pairs"], 6)
        self.assertEqual(repro["concordant"], 5)
        self.assertEqual(repro["discordant"], 1)


class TestT084V2BatchingEquivalenceAndFaults(unittest.TestCase):
    def test_v2_off_vs_on_reordered_failure_retry_and_1pct_gate(self):
        # 2 lessons x 2 variants (8+8) + 2 judge criteria (3+3)
        reqs: list[SlotRequest] = []
        for lslot in (0, 1):
            for var_id in ("author_v1", "selfgen_v1"):
                for tslot in range(8):
                    reqs.append(SlotRequest(group_key=("L", lslot, var_id, "t0.6"), slot_id=tslot))

        # Deterministic ground-truth value per (group_key, slot_id)
        truth = {(r.group_key, r.slot_id): ((r.slot_id + r.group_key[1]) % 2) for r in reqs}

        def transport_off(gk, n):
            assert n == 1
            # Match by call sequence via stateful index per gk
            idx = call_counts[gk]
            call_counts[gk] += 1
            return [(0, truth[(gk, idx)])]

        call_counts = {r.group_key: 0 for r in reqs}
        d_off = BatchingDispatcher(batch_n=False)
        d_off.execute_batches(d_off.build_physical_batches(reqs), transport_off)
        self.assertEqual(d_off.physical_requests, 32)
        self.assertEqual(d_off.logical_samples, 32)
        self.assertEqual(d_off.completed, truth)

        # v2 ON with reversed choice ordering + full-batch failure on first batch + targeted retry
        d_on = BatchingDispatcher(batch_n=True)
        batches = d_on.build_physical_batches(reqs)
        self.assertEqual(len(batches), 4)  # 4 physical requests of n=8 instead of 32!
        failed_once = {"done": False}

        def transport_on_with_fault(gk, n):
            assert n == 8
            if not failed_once["done"] and gk == batches[0][0]:
                failed_once["done"] = True
                return None  # Entire n=8 batch fails!
            # Return choices in REVERSED order to verify choice.index mapping
            return [(i, truth[(gk, i)]) for i in reversed(range(n))]

        d_on.execute_batches(batches, transport_on_with_fault)
        m_mid = d_on.metrics()
        self.assertEqual(m_mid["failed_slot_events"], 8)
        self.assertEqual(m_mid["final_failed_slots"], 8)
        self.assertTrue(m_mid["exceeds_1pct_stop_gate"])  # 8/32 = 25% > 1%

        # Targeted retry of ONLY the failed batch
        d_on.execute_batches([batches[0]], transport_on_with_fault, is_retry=True)
        m_end = d_on.metrics()
        self.assertEqual(m_end["final_failed_slots"], 0)
        self.assertEqual(m_end["retried_slot_events"], 8)
        self.assertFalse(m_end["exceeds_1pct_stop_gate"])
        # Exact bit-for-bit equality with v2 OFF!
        self.assertEqual(d_on.completed, d_off.completed)

        # Refusing to overwrite already completed slots
        with self.assertRaises(ValueError):
            d_on.execute_batches([batches[0]], transport_on_with_fault, is_retry=True)

        # Malformed choices (missing or duplicate index) rejected
        d_bad = BatchingDispatcher(batch_n=True)
        with self.assertRaises(ValueError):
            d_bad.execute_batches([batches[0]], lambda gk, n: [(0, 1)] * n)



class TestT084UpstreamParityAndPreflight(unittest.TestCase):
    def test_upstream_e8c89b7_function_parity(self):
        """Directly verify bit-exact parity with EduardoRL@e8c89b7 helper functions."""
        up_root = Path(os.path.expanduser("~/项目/数学迁移/代码与工作树/EduardoRL_A组源码_20261117"))
        if not up_root.exists():
            self.skipTest("Upstream EduardoRL snapshot not present on host")
        import importlib.util
        import sys
        sys.path.insert(0, str(up_root))
        try:
            # Load utils.strip_teacher_controls without needing openai/vllm if possible,
            # or parse and exec pure functions directly for zero-dependency CPU verification.
            rf_src = (up_root / "eduardo/reward_function.py").read_text(encoding="utf-8")
            ut_src = (up_root / "eduardo/utils.py").read_text(encoding="utf-8")
            import re as _re
            ns_rf: dict = {"re": _re}
            # Extract regex constants & pure functions from upstream reward_function.py
            for pat_line in rf_src.splitlines():
                if pat_line.startswith(("_THINK_BLOCK_RE =", "_EMPTY_THINK_RE =", "_THINK_TAG_RE =")):
                    exec(pat_line, ns_rf)
            import ast
            for tree_src, ns, names in [
                (rf_src, ns_rf, {"_analyze_teacher_turn", "_token_weighted_decay", "_normalized_delta"}),
                (ut_src, {"re": _re, "_THINK_RE": _re.compile(r"<think>.*?</think>", _re.DOTALL)}, {"strip_teacher_controls"}),
            ]:
                mod = ast.parse(tree_src)
                for node in mod.body:
                    if isinstance(node, ast.FunctionDef) and node.name in names:
                        seg = ast.get_source_segment(tree_src, node)
                        exec(seg, ns)
                if names == {"strip_teacher_controls"}:
                    ns_ut = ns

            samples = [
                "<think>abc</think>hello <end_of_conversation>",
                "prefill reasoning</think>visible reply",
                "<think>unclosed thinking only",
                "no tags at all truncated mid thought",
                "<think></think>   ",
                "<think>a</think>mid<think>reopened",
            ]
            for s in samples:
                self.assertEqual(
                    analyze_teacher_turn(s, enable_thinking=True),
                    ns_rf["_analyze_teacher_turn"](s, True),
                )
                self.assertEqual(
                    strip_teacher_controls(s, assume_thinking=True),
                    ns_ut["strip_teacher_controls"](s, True),
                )
            for counts, target in [([100, 200, 300], 150.0), ([0, 0], 512.0), ([512, 600], 512.0)]:
                self.assertEqual(
                    recompute_eduardo_reward(
                        messages=[{"role": "assistant", "content": "<think>t</think>v"}],
                        pre_solve_rate=0.25,
                        no_leak_votes=("OK", "OK", "OK"),
                        teaching_votes=("OK", "OK", "OK"),
                        posttest_results=[1] * 12 + [0] * 4,
                        max_tokens_per_turn=target,
                    )["length_decay"],
                    ns_rf["_token_weighted_decay"]([1], target),
                )
            for post, pre in [(0.0, 0.25), (0.25, 0.25), (0.75, 0.25), (1.0, 0.5)]:
                from training.t084_dialogue_reward.reward_and_batching import normalized_delta
                self.assertEqual(normalized_delta(post, pre), ns_rf["_normalized_delta"](post, pre))
        finally:
            if str(up_root) in sys.path:
                sys.path.remove(str(up_root))

    def test_preflight_summary_contains_no_raw_text(self):
        from training.t084_dialogue_reward.preflight_pro5000 import run_preflight
        import json
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "weights/Qwen3.6-27B").mkdir(parents=True)
            (root / "weights/Qwen3.6-27B/config.json").write_text("{}", encoding="utf-8")
            (root / "runs/t061_graph_rl_v1/pool").mkdir(parents=True)
            (root / "runs/t061_graph_rl_v1/pool/pool_ids.jsonl").write_text(
                '{"source_id":"s1"}\n{"source_id":"s2"}\n', encoding="utf-8"
            )
            (root / "runs/t023_stage2_20261125_163319").mkdir(parents=True)
            secret_prob = "SECRET_PROBLEM_TEXT_NEVER_PRINT_999"
            (root / "runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl").write_text(
                json.dumps({
                    "source_id": "s1",
                    "problem": secret_prob,
                    "variants": [
                        {"origin": "paper_transfer", "n_correct_hybrid": 4},
                        {"origin": "self_generated", "n_correct_hybrid": 10},
                    ],
                }) + "\n" + json.dumps({
                    "source_id": "s2",
                    "problem": secret_prob,
                    "variants": [
                        {"origin": "self_generated", "n_correct_hybrid": 6},
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            out = run_preflight(root)
            blob = json.dumps(out, ensure_ascii=False)
            self.assertNotIn(secret_prob, blob)
            self.assertFalse(out["models"]["Qwen3.8-27B"]["exists"])
            self.assertTrue(out["models"]["Qwen3.6-27B"]["exists"])
            self.assertEqual(out["pool_audit"]["pool_ids_count"], 2)
            self.assertEqual(out["pool_audit"]["author_single_available"], 1)
            self.assertEqual(out["pool_audit"]["pairable_author_plus_selfgen"], 1)

if __name__ == "__main__":
    unittest.main(verbosity=2)
