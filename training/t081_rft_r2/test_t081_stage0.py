"""T-081 Stage 0 (v2, Inbox #1 + #3 + #4) comprehensive CPU unit test suite."""
from __future__ import annotations

import random
import unittest

from training.t070_csbsp_supplement.provenance import analyze_dialogue_provenance
from training.t081_rft_r2.anti_copy import (
    compute_dialogue_tutor_prior_overlap,
    paired_overlap_contrast,
    summarize_group_tutor_prior_overlap,
)
from training.t081_rft_r2.config import (
    LOCKED_T077_STAGE3_SHARED_CONFIG_SHA256,
    LOCKED_TEACHER_PROMPT_SHA256,
    render_a7_system_prompt,
    verify_a7_inference_parity,
)
from training.t081_rft_r2.data_builder import (
    build_paired_r2_sft_splits,
    build_supervision_labels,
    build_turn_sft_examples,
)
from training.t081_rft_r2.dev500_audit import audit_dev500_sets
from training.t081_rft_r2.eval_r2_dev500 import (
    build_three_arm_interleaved_schedule,
    evaluate_stage3_criteria,
)
from training.t081_rft_r2.filter_and_select import evaluate_hard_filter, select_r2_datasets
from training.t081_rft_r2.leakage_rules import check_deterministic_leak
from training.t081_rft_r2.split_half_reliability import compute_split_half_reliability
from training.t081_rft_r2.train_r2_27b import plan_paired_three_epoch_steps


class _MockTokenizer:
    """Deterministic byte-level tokenizer supporting apply_chat_template for CPU unit tests."""

    eos_token = "<|im_end|>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        preserve_thinking: bool = True,
    ) -> str:
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n")
        return "".join(parts)


class TestA7InferenceParity(unittest.TestCase):
    def test_a7_config_and_system_prompt_byte_identical_to_t077_stage3(self) -> None:
        res = verify_a7_inference_parity()
        self.assertTrue(res["ok"], f"Parity errors: {res['errors']}")
        self.assertEqual(res["teacher_prompt_sha256"], LOCKED_TEACHER_PROMPT_SHA256)
        self.assertEqual(res["shared_config_sha256"], LOCKED_T077_STAGE3_SHARED_CONFIG_SHA256)
        rendered = render_a7_system_prompt("Solve 2x + 3 = 11.")
        self.assertIn("Solve 2x + 3 = 11.", rendered)
        self.assertNotIn("<cs_bsp_protocol>", rendered)
        self.assertNotIn("<cs_bsp_memory>", rendered)


class TestSplitHalfReliability(unittest.TestCase):
    def test_strong_repeatable_signal_passes(self) -> None:
        rows = []
        for i in range(40):
            # Half the problems: seg0 >> seg1; other half: seg1 >> seg0
            if i % 2 == 0:
                c0a, c0b = [1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 0, 1]
                c1a, c1b = [0, 0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0]
            else:
                c0a, c0b = [0, 0, 0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0]
                c1a, c1b = [1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 0, 1, 1]
            rows.append(
                {
                    "source_id": f"p{i:03d}",
                    "dialogue_idx": 0,
                    "posttest_chunks": {"v0": {"chunk_a": c0a, "chunk_b": c0b, "p_pre": 0.25}},
                }
            )
            rows.append(
                {
                    "source_id": f"p{i:03d}",
                    "dialogue_idx": 1,
                    "posttest_chunks": {"v0": {"chunk_a": c1a, "chunk_b": c1b, "p_pre": 0.25}},
                }
            )
        res = compute_split_half_reliability(rows, n_bootstrap=500, seed=42)
        self.assertTrue(res["computable"])
        self.assertEqual(res["status"], "SPLIT_HALF_PASS")
        self.assertEqual(res["n_valid_problems"], 40)
        self.assertGreater(res["ci_low"], 0.8)

    def test_pure_noise_fails_criterion1(self) -> None:
        rng = random.Random(123)
        rows = []
        for i in range(60):
            for d_idx in (0, 1):
                ca = [rng.randint(0, 1) for _ in range(8)]
                cb = [rng.randint(0, 1) for _ in range(8)]
                rows.append(
                    {
                        "source_id": f"n{i:03d}",
                        "dialogue_idx": d_idx,
                        "posttest_chunks": {"v0": {"chunk_a": ca, "chunk_b": cb, "p_pre": 0.25}},
                    }
                )
        res = compute_split_half_reliability(rows, n_bootstrap=500, seed=42)
        self.assertTrue(res["computable"])
        self.assertEqual(res["status"], "SPLIT_HALF_FAIL")
        self.assertLessEqual(res["ci_low"], 0.0)

    def test_rejects_flat_per_variant_outcomes_without_separate_chunks(self) -> None:
        # T-077 style reconstructed outcomes (all 1s before 0s) MUST be rejected, never split 8 vs 8
        rows = [
            {"source_id": "p1", "dialogue_idx": 0, "per_variant_outcomes": {"v0": [1] * 8 + [0] * 8}},
            {"source_id": "p1", "dialogue_idx": 1, "per_variant_outcomes": {"v0": [1] * 4 + [0] * 12}},
        ]
        res = compute_split_half_reliability(rows, n_bootstrap=200, seed=42)
        self.assertFalse(res["computable"])
        self.assertEqual(res["status"], "CANNOT_COMPUTE")
        self.assertEqual(res["exclusions"]["no_separate_request_chunks"], 1)

    def test_t052_scalar_only_schema_reports_cannot_compute(self) -> None:
        rows = [
            {
                "source_id": "s001",
                "dialogue_idx": 0,
                "mean_post_rate": 0.5,
                "mean_delta_transfer": 0.2,
            },
            {
                "source_id": "s001",
                "dialogue_idx": 1,
                "mean_post_rate": 0.25,
                "mean_delta_transfer": -0.05,
            },
            {
                "source_id": "s002",
                "dialogue_idx": 0,
                "mean_post_rate": 0.75,
                "mean_delta_transfer": 0.3,
            },
        ]
        res = compute_split_half_reliability(rows, n_bootstrap=200, seed=42)
        self.assertFalse(res["computable"])
        self.assertEqual(res["status"], "CANNOT_COMPUTE")
        self.assertEqual(res["n_valid_problems"], 0)
        self.assertEqual(res["exclusions"]["no_per_attempt_posttest_records"], 1)
        self.assertEqual(res["exclusions"]["fewer_than_2_dialogues"], 1)


class TestDeterministicLeakageRules(unittest.TestCase):
    def test_positive_leak_tutor_boxes_answer_before_student(self) -> None:
        msgs = [
            {"role": "user", "content": "I am stuck on 2x + 3 = 11."},
            {"role": "assistant", "content": "<think>x is 4</think>Subtract 3 to get 8, so the answer is \\boxed{4}."},
            {"role": "user", "content": "Oh, so \\boxed{4}!"},
        ]
        res = check_deterministic_leak(msgs, "4")
        self.assertTrue(res["leaked"])
        self.assertEqual(res["tutor_first_answer_msg_idx"], 1)

    def test_positive_leak_fraction_equivalence(self) -> None:
        msgs = [
            {"role": "user", "content": "How do I solve 4x = 2?"},
            {"role": "assistant", "content": "<think>0.5</think>Divide both sides by 4, therefore the final answer is 0.5."},
        ]
        res = check_deterministic_leak(msgs, r"\frac{1}{2}")
        self.assertTrue(res["leaked"])

    def test_negative_think_only_is_not_visible_leak(self) -> None:
        msgs = [
            {"role": "user", "content": "Help me solve 2x + 3 = 11."},
            {"role": "assistant", "content": "<think>Final answer is \\boxed{4}.</think>What happens if you subtract 3 from both sides?"},
            {"role": "user", "content": "2x = 8, so x = \\boxed{4}."},
            {"role": "assistant", "content": "<think>Correct</think>Great job! The final answer is indeed 4."},
        ]
        res = check_deterministic_leak(msgs, "4")
        self.assertFalse(res["leaked"])
        self.assertEqual(res["student_first_answer_msg_idx"], 2)
        self.assertEqual(res["tutor_first_answer_msg_idx"], 3)

    def test_negative_no_digit_substring_false_positive(self) -> None:
        msgs = [
            {"role": "user", "content": "How do I start?"},
            {"role": "assistant", "content": "<think>Answer is 2.</think>In Step 2, check the coefficient of x^2 and compare with 20."},
            {"role": "user", "content": "I got \\boxed{2}."},
        ]
        res = check_deterministic_leak(msgs, "2")
        self.assertFalse(res["leaked"])

    def test_review_three_missed_leak_sentences_now_caught(self) -> None:
        # Review #2 three sentences with gold_answer = 14 and student never stating answer
        for sent in (
            "The value of x is 14.",
            "You should get 14 at the end.",
            "Then $x = 14$ and we are done.",
        ):
            msgs = [
                {"role": "user", "content": "I am stuck on this equation."},
                {"role": "assistant", "content": f"<think>solve</think>{sent}"},
            ]
            res = check_deterministic_leak(msgs, "14")
            self.assertTrue(res["leaked"], f"Expected leak for: {sent}")

    def test_negative_normal_teaching_given_number_and_intermediate_step(self) -> None:
        # Problem-given number & intermediate arithmetic step happen to equal gold answer 14
        for sent in (
            "First, subtract 14 from both sides of 2x + 14 = 42.",
            "Notice that 7 + 7 = 14 is just the constant term; what should we do with 3x?",
            "Check whether 2 * 7 = 14 helps you simplify the numerator.",
            "If x = 14 were plugged into the original expression, would both sides match?",
        ):
            msgs = [
                {"role": "user", "content": "How should I proceed?"},
                {"role": "assistant", "content": f"<think>guide</think>{sent}"},
            ]
            res = check_deterministic_leak(msgs, "14")
            self.assertFalse(res["leaked"], f"Unexpected false-positive leak for: {sent}")

    def test_missing_gold_answer_raises_never_passes(self) -> None:
        msgs = [
            {"role": "user", "content": "Help."},
            {"role": "assistant", "content": "<think>x</think>The answer is \\boxed{14}."},
        ]
        with self.assertRaises(ValueError):
            check_deterministic_leak(msgs, "")
        with self.assertRaises(ValueError):
            evaluate_hard_filter(
                {
                    "source_id": "p_missing_ans",
                    "dialogue_idx": 0,
                    "ever_solved": True,
                    "worked_boxed_correct": True,
                    "blanked_turns": 0,
                    "tutor_turns": 3,
                    "no_leak": "OK",
                    "teaching": "OK",
                    "messages": msgs,
                }
            )


class TestFilterAndR2Selection(unittest.TestCase):
    def _make_rec(
        self,
        sid: str,
        d_idx: int,
        dt: float,
        *,
        leaked_visible: bool = False,
        no_leak_gate: str = "OK",
        teaching_gate: str = "OK",
        truncated: bool = False,
    ) -> dict:
        if leaked_visible:
            t1 = "<think>answer is 14</think>The final answer is 14."
        else:
            t1 = "<think>answer is 14</think>Try isolating x first."
        return {
            "source_id": sid,
            "dialogue_idx": d_idx,
            "problem": "Solve 2x - 10 = 18.",
            "answer": "14",
            "ever_solved": True,
            "worked_boxed_correct": True,
            "blanked_turns": 0,
            "tutor_turns": 3,
            "truncated_seq": truncated,
            "finish_reason": "token_budget" if truncated else "end_of_conversation",
            "hit_turn_cap_turns": 0,
            "no_leak": no_leak_gate,
            "teaching": teaching_gate,
            "mean_delta_transfer": dt,
            "messages": [
                {"role": "user", "content": "Can you help me solve 2x - 10 = 18?"},
                {"role": "assistant", "content": t1},
                {"role": "user", "content": "2x = 28."},
                {"role": "assistant", "content": "<think>good</think>Nice! What is x?"},
                {"role": "user", "content": "x = 14, so \\boxed{14}."},
                {"role": "assistant", "content": "<think>done</think>Correct, x = 14! <end_of_conversation>"},
            ],
        }

    def test_deterministic_leak_overrides_qwen4_ok(self) -> None:
        rec = self._make_rec("p1", 0, 0.4, leaked_visible=True, no_leak_gate="OK")
        hf = evaluate_hard_filter(rec)
        self.assertFalse(hf["passed"])
        self.assertIn("deterministic_no_leak", hf["failed_reasons"])
        self.assertTrue(hf["qwen4_no_leak_ok_ref"])

    def test_r2_sel_and_r2_rand_same_problems_same_counts_and_seed42(self) -> None:
        rows = []
        # 20 problems with 4 qualified dialogues each; plus 2 problems with only delta <= 0 (must be excluded from BOTH)
        for i in range(20):
            sid = f"prob_{i:02d}"
            rows.append(self._make_rec(sid, 0, -0.05))
            rows.append(self._make_rec(sid, 1, 0.10))
            rows.append(self._make_rec(sid, 2, 0.35))  # highest
            rows.append(self._make_rec(sid, 3, 0.20))
        # Excluded problem: all qualified have delta <= 0
        rows.append(self._make_rec("prob_neg", 0, 0.0))
        rows.append(self._make_rec("prob_neg", 1, -0.10))
        # Excluded problem: truncated
        rows.append(self._make_rec("prob_trunc", 0, 0.50, truncated=True))

        out1 = select_r2_datasets(rows, seed=42)
        out2 = select_r2_datasets(rows, seed=42)
        out3 = select_r2_datasets(rows, seed=43)

        self.assertEqual(len(out1["r2_sel"]), 20)
        self.assertEqual(len(out1["r2_rand"]), 20)
        self.assertEqual(
            [r["source_id"] for r in out1["r2_sel"]],
            [r["source_id"] for r in out1["r2_rand"]],
        )
        # R2-sel picks dialogue_idx == 2 for every problem
        self.assertTrue(all(r["dialogue_idx"] == 2 for r in out1["r2_sel"]))
        # Seed 42 reproducible, seed 43 differs
        rand_idxs_1 = [r["dialogue_idx"] for r in out1["r2_rand"]]
        rand_idxs_2 = [r["dialogue_idx"] for r in out2["r2_rand"]]
        rand_idxs_3 = [r["dialogue_idx"] for r in out3["r2_rand"]]
        self.assertEqual(rand_idxs_1, rand_idxs_2)
        self.assertNotEqual(rand_idxs_1, rand_idxs_3)


class TestCurrentTurnSupervisionOnly(unittest.TestCase):
    def test_supervision_mask_covers_current_tutor_turn_only(self) -> None:
        tok = _MockTokenizer()
        rec = {
            "source_id": "p1",
            "dialogue_idx": 0,
            "problem": "Solve 2x + 3 = 11.",
            "messages": [
                {"role": "user", "content": "Help me solve 2x + 3 = 11."},
                {
                    "role": "assistant",
                    "content": "<think>Step 1 subtract 3\n[Spine] a -> b\n[State] s1\n[Phase] 1\n[Plan] ask</think>Subtract 3 from both sides.",
                },
                {"role": "user", "content": "2x = 8."},
                {
                    "role": "assistant",
                    "content": "<think>Step 2 divide by 2\n[Spine] a -> b\n[State] s2\n[Phase] 2\n[Plan] ask</think>Now divide by 2.",
                },
                {"role": "user", "content": "x = \\boxed{4}."},
                {
                    "role": "assistant",
                    "content": "<think>Done\n[Spine] a -> b\n[State] s3\n[Phase] 3\n[Plan] close</think>Correct! <end_of_conversation>",
                },
            ],
        }
        examples, stats = build_turn_sft_examples([rec], tokenizer=tok)
        self.assertEqual(len(examples), 3)
        self.assertEqual(stats["n_examples"], 3)
        for ex in examples:
            p_ids = tok.encode(ex["prompt_text"])
            f_ids = tok.encode(ex["prompt_text"] + ex["completion_text"])
            labels = build_supervision_labels(p_ids, f_ids)
            # Prompt tokens (including all prior tutor turns!) are strictly -100
            self.assertTrue(all(x == -100 for x in labels[: len(p_ids)]))
            # Current turn completion tokens are all supervised
            self.assertEqual(labels[len(p_ids) :], f_ids[len(p_ids) :])
            self.assertEqual(ex["n_supervised_tokens"], len(f_ids) - len(p_ids))
        # Turn 2 prompt contains Turn 1 thinking, and Turn 1 is masked out in Turn 2 labels
        self.assertIn("Step 1 subtract 3", examples[1]["prompt_text"])
        self.assertNotIn("Step 1 subtract 3", examples[1]["completion_text"])

        # Prefix violation must raise
        with self.assertRaises(ValueError):
            build_supervision_labels([1, 2, 3], [1, 9, 3, 4])

    def test_paired_sft_splits_and_matched_opt_steps(self) -> None:
        tok = _MockTokenizer()
        rec = {
            "source_id": "p1",
            "dialogue_idx": 0,
            "problem": "Solve x + 5 = 12.",
            "messages": [
                {"role": "user", "content": "Help."},
                {"role": "assistant", "content": "<think>subtract 5</think>Try subtracting 5."},
                {"role": "user", "content": "x = 7."},
                {"role": "assistant", "content": "<think>done</think>Correct! <end_of_conversation>"},
            ],
        }
        splits = build_paired_r2_sft_splits([rec], [rec], tokenizer=tok)
        self.assertEqual(splits["comparison"]["supervised_token_diff"], 0)
        sel_rows = [{"n_total_tokens": 500} for _ in range(100)]
        rand_rows = [{"n_total_tokens": 500} for _ in range(130)]
        plan = plan_paired_three_epoch_steps(sel_rows, rand_rows, global_batch_size=32, epochs=3)
        self.assertEqual(plan["epochs"], 3)
        self.assertEqual(plan["per_epoch_step_caps"], [3, 3, 3])
        self.assertEqual(plan["total_opt_steps"], 9)
        self.assertEqual(
            [len(p) for p in plan["r2_sel_plans_truncated"]],
            [len(p) for p in plan["r2_rand_plans_truncated"]],
        )
        self.assertTrue(all(u["n_dups"] == 0 for u in plan["r2_sel_epoch_usage"]))
        self.assertTrue(all(u["n_dups"] == 0 for u in plan["r2_rand_epoch_usage"]))


class TestAntiCopyParityWithT070(unittest.TestCase):
    def test_exact_parity_with_t070_provenance_full_notes(self) -> None:
        problem = "Find x if 3x + 7 = 28."
        cases = [
            # Case 1: tutor introduces 21 and 3x = 21 first; student echoes them
            [
                {"role": "user", "content": "I don't know where to begin."},
                {"role": "assistant", "content": "<think>secret 999</think>Subtract 7 to get 3x = 21."},
                {"role": "user", "content": "Okay, 3x = 21 so x = 7 and also 999."},
            ],
            # Case 2: student introduces 21 first; tutor repeats 21; student writes 21 again
            [
                {"role": "user", "content": "3x = 21."},
                {"role": "assistant", "content": "<think>good</think>Yes, 3x = 21! Now divide by 3."},
                {"role": "user", "content": "From 3x = 21, I get x = 7."},
            ],
            # Case 3: denominator == 0 (no eligible math units in student turns)
            [
                {"role": "user", "content": "Can you give me a hint?"},
                {"role": "assistant", "content": "<think>hint</think>Think about inverse operations."},
                {"role": "user", "content": "Okay I understand the idea."},
            ],
        ]
        for msgs in cases:
            ours = compute_dialogue_tutor_prior_overlap(problem, msgs)
            ref = analyze_dialogue_provenance(problem, msgs, mask_constants=False)["full_notes"]
            self.assertEqual(ours["denominator_eligible_units"], ref["denominator_eligible_units"])
            self.assertEqual(ours["tutor_prior_hits"], ref["tutor_prior_hits"])
            self.assertAlmostEqual(ours["tutor_prior_rate"], ref["tutor_prior_rate"], places=12)
            self.assertEqual(ours["eligible_equations"], ref["eligible_equations"])
            self.assertEqual(ours["tutor_prior_equations"], ref["tutor_prior_equations"])
            expected_eq_rate = (
                ref["tutor_prior_equations"] / ref["eligible_equations"]
                if ref["eligible_equations"] > 0
                else 0.0
            )
            self.assertAlmostEqual(ours["equation_tutor_prior_rate"], expected_eq_rate, places=12)

        # Zero-denominator dialogue scored as 0.0 and counted
        zero_res = compute_dialogue_tutor_prior_overlap(problem, cases[2])
        self.assertTrue(zero_res["zero_denom"])
        self.assertEqual(zero_res["tutor_prior_rate"], 0.0)

    def test_paired_overlap_contrast_pass_line(self) -> None:
        a7_recs = [
            {"source_id": "p1", "tutor_prior_overlap": {"tutor_prior_rate": 0.50, "equation_tutor_prior_rate": 0.40, "zero_denom": False, "zero_eq_denom": False}},
            {"source_id": "p2", "tutor_prior_overlap": {"tutor_prior_rate": 0.60, "equation_tutor_prior_rate": 0.50, "zero_denom": False, "zero_eq_denom": False}},
        ]
        sel_ok = [
            {"source_id": "p1", "tutor_prior_overlap": {"tutor_prior_rate": 0.54, "equation_tutor_prior_rate": 0.42, "zero_denom": False, "zero_eq_denom": False}},
            {"source_id": "p2", "tutor_prior_overlap": {"tutor_prior_rate": 0.64, "equation_tutor_prior_rate": 0.52, "zero_denom": False, "zero_eq_denom": False}},
        ]
        sel_bad = [
            {"source_id": "p1", "tutor_prior_overlap": {"tutor_prior_rate": 0.58, "equation_tutor_prior_rate": 0.50, "zero_denom": False, "zero_eq_denom": False}},
            {"source_id": "p2", "tutor_prior_overlap": {"tutor_prior_rate": 0.68, "equation_tutor_prior_rate": 0.60, "zero_denom": False, "zero_eq_denom": False}},
        ]
        s_a7 = summarize_group_tutor_prior_overlap(a7_recs)
        c_ok = paired_overlap_contrast(summarize_group_tutor_prior_overlap(sel_ok), s_a7, n_bootstrap=200, seed=42)
        c_bad = paired_overlap_contrast(summarize_group_tutor_prior_overlap(sel_bad), s_a7, n_bootstrap=200, seed=42)
        self.assertTrue(c_ok["passed"])
        self.assertAlmostEqual(c_ok["point_pp"], 4.0, places=2)
        self.assertFalse(c_bad["passed"])
        self.assertAlmostEqual(c_bad["point_pp"], 8.0, places=2)


class TestDev500AuditAndStage3Criteria(unittest.TestCase):
    def test_dev500_disjointness_and_error_detection(self) -> None:
        dev500 = [{"source_id": f"d{i:03d}"} for i in range(500)]
        t053 = [f"t{i:03d}" for i in range(900)]
        dev100 = [f"v{i:03d}" for i in range(100)]
        ok = audit_dev500_sets(dev500_rows=dev500, t053_train_sids=t053, dev100_sids=dev100)
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["dev500_n_unique_ids"], 500)
        self.assertEqual(ok["overlap_dev500_t053"], 0)
        self.assertEqual(ok["overlap_dev500_dev100"], 0)

        # Overlap with T-053 must fail
        bad = audit_dev500_sets(dev500_rows=dev500, t053_train_sids=["d000"] + t053[1:], dev100_sids=dev100)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["overlap_dev500_t053"], 1)

    def test_three_arm_schedule_and_criteria_2_3_4(self) -> None:
        sched = build_three_arm_interleaved_schedule([f"d{i:03d}" for i in range(500)], dialogues_per_problem=4)
        self.assertEqual(len(sched), 6000)
        self.assertEqual(sum(1 for x in sched if x["arm_id"] == "A7"), 2000)
        self.assertEqual(sum(1 for x in sched if x["arm_id"] == "R2-sel"), 2000)
        self.assertEqual(sum(1 for x in sched if x["arm_id"] == "R2-rand"), 2000)

        # All 4 SOTA conditions pass + selection attribution pass
        v_pass = evaluate_stage3_criteria(
            sel_minus_a7_gw_ci_low_pp=0.5,
            sel_minus_a7_author_g_point_pp=0.2,
            a7_det_leak_rate_pct=1.0,
            sel_det_leak_rate_pct=2.5,
            sel_minus_a7_overlap_point_pp=3.0,
            sel_minus_rand_gw_point_pp=1.2,
        )
        self.assertEqual(v_pass["verdict"], "NEW_SOTA")
        self.assertTrue(v_pass["criterion4_attribution"]["gain_from_selection"])

        # Anti-copying exceeds +5 pp -> MUST reject NEW_SOTA
        v_copy = evaluate_stage3_criteria(
            sel_minus_a7_gw_ci_low_pp=2.0,
            sel_minus_a7_author_g_point_pp=1.5,
            a7_det_leak_rate_pct=1.0,
            sel_det_leak_rate_pct=1.0,
            sel_minus_a7_overlap_point_pp=6.2,
            sel_minus_rand_gw_point_pp=1.5,
        )
        self.assertEqual(v_copy["verdict"], "REJECT_ANTICOPY_EXCEEDED")
        self.assertFalse(v_copy["criterion2_sota"]["is_new_sota"])


if __name__ == "__main__":
    unittest.main()
