"""Comprehensive Stage 0 unit tests for T-065 (items 4-6)."""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path

from training.t063_example_homework import t063_core
from training.t064_same_batch_sft import t064_core, t064_dialogue, t064_posttest
from training.t065_explainer_rl import (
    t065_core,
    t065_eval,
    t065_grpo_adv,
    t065_reward,
    t065_stage1,
    t065_stage2,
)


class TestReuseAndByteExactness(unittest.TestCase):
    def test_teacher_and_student_messages_byte_exact_with_t063(self):
        prob = "Solve x + 2 = 5."
        ref = "Subtract 2: x = 3. \\boxed{3}"
        t_msgs_65 = t065_core.build_teacher_messages(prob, ref)
        t_msgs_63 = t063_core.build_teacher_messages(prob, ref)
        self.assertEqual(t_msgs_65, t_msgs_63)

        # assert_no_variant_text blocks variant leakage
        with self.assertRaises(AssertionError):
            t065_core.assert_no_variant_text(t_msgs_65, ["Solve x + 2 = 5."])

        # Student context & final messages byte-exact with t063_core / t064_posttest
        note = "Think step by step."
        var_prob = "Solve x + 4 = 9."
        note_content = t065_core.pa3_style_note_content(prob, note)
        ctx_65 = t065_core.build_student_context("PA-3", source_problem=prob, note=note_content)
        ctx_63 = t063_core.build_student_context("PA-3", source_problem=prob, note=t063_core.pa3_style_note_content(prob, note))
        self.assertEqual(ctx_65, ctx_63)

        import sys
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch

        fake_corr = SimpleNamespace(
            _build_final_attempt_messages=lambda ctx, tp, **kw: list(ctx) + [{"role": "user", "content": tp}]
        )
        fake_metrics = SimpleNamespace(correctness=fake_corr)
        fake_edu = ModuleType("eduardo")
        fake_edu.metrics = fake_metrics
        with patch.dict(sys.modules, {"eduardo": fake_edu, "eduardo.metrics": fake_metrics, "eduardo.metrics.correctness": fake_corr}):
            m_65 = t065_core.build_final_messages("PA-3", source_problem=prob, note=note_content, transfer_problem=var_prob)
            m_63 = t063_core.build_final_messages("PA-3", source_problem=prob, note=note_content, transfer_problem=var_prob)
            self.assertEqual(m_65, m_63)

    def test_validity_reuses_t063_rules(self):
        # > 8192 visible tokens -> invalid
        ok_long, _ = t065_core.check_explanation_validity(
            visible="explanation \\boxed{3}",
            source_answer="3",
            visible_tokens=8193,
            boxed_extract=lambda _: "3",
            answer_check=lambda g, a: (g == a, []),
        )
        self.assertFalse(ok_long)
        # wrong boxed -> invalid
        ok_bad, _ = t065_core.check_explanation_validity(
            visible="explanation \\boxed{4}",
            source_answer="3",
            visible_tokens=100,
            boxed_extract=lambda _: "4",
            answer_check=lambda g, a: (g == a, ["mismatch"]),
        )
        self.assertFalse(ok_bad)
        # valid
        ok_good, _ = t065_core.check_explanation_validity(
            visible="explanation \\boxed{3}",
            source_answer="3",
            visible_tokens=100,
            boxed_extract=lambda _: "3",
            answer_check=lambda g, a: (g == a, []),
        )
        self.assertTrue(ok_good)

    def test_dialogue_arm_reuses_t064_and_t053(self):
        self.assertEqual(t064_dialogue.build_dialogue_messages.__module__, "training.t064_same_batch_sft.t064_dialogue")

    def test_seeds_disjoint_from_t063_and_t064(self):
        # Update seed test for stage param
        s65 = t065_core.posttest_seed(stage="stage2", line="self_built", arm="RFT-best", sid="p1", context_idx=0, variant_id="v1", attempt_idx=0)
        s64 = t064_core.posttest_seed(line="self_built", arm="RFT-best", source_id="p1", dialogue_idx=0, variant_id="v1", attempt_idx=0)
        s63 = t063_core.posttest_seed(line="self_built", arm="RFT-best", source_id="p1", variant_id="v1", attempt_idx=0)
        self.assertEqual(len({s65, s64, s63}), 3)

    def test_hyperparams_match_t053_lora(self):
        hp = t065_core.T065_HYPERPARAMS
        self.assertEqual(hp["lora_r"], 64)
        self.assertEqual(hp["lora_alpha"], 128)
        self.assertEqual(hp["lr"], 2e-5)
        self.assertEqual(hp["student_k"], 8)
        self.assertEqual(hp["dtype"], "bfloat16")


class TestRewardAndRftSelection(unittest.TestCase):
    def test_reward_hand_calc_and_invalid_zero(self):
        # 2 self variants: 6/8=0.75, 2/8=0.25; 1 author variant: 4/8=0.50 -> mean=0.50
        r = t065_reward.compute_explanation_reward(
            is_valid=True,
            self_outcomes=[[1] * 6 + [0] * 2, [1] * 2 + [0] * 6],
            author_outcomes=[1] * 4 + [0] * 4,
        )
        self.assertAlmostEqual(r, 0.50, places=9)
        self.assertEqual(
            t065_reward.compute_explanation_reward(
                is_valid=False,
                self_outcomes=[[1] * 8],
                author_outcomes=[1] * 8,
            ),
            0.0,
        )

    def test_rft_selection_filters_and_matches_problem_set(self):
        def _slots(vals):
            return [
                {
                    "slot_idx": i,
                    "is_valid": v is not None,
                    "reward": v,
                    "full_output": f"<think>t{i}</think>e{i}",
                    "visible_tokens": 100 + i,
                    "think_tokens": 50 + i,
                }
                for i, v in enumerate(vals)
            ]

        recs = [
            # Kept: 7 valid, varying rewards; best is slot 2 (0.9, tie with 5 -> lowest idx 2)
            {"source_id": "p_keep", "problem": "P1", "ref_solution": "R1", "slots": _slots([0.2, 0.5, 0.9, 0.1, None, 0.9, 0.3, 0.4])},
            # Dropped: only 5 valid (< 6)
            {"source_id": "p_few", "problem": "P2", "ref_solution": "R2", "slots": _slots([0.1, 0.2, 0.3, 0.4, 0.5, None, None, None])},
            # Dropped: all 8 equal
            {"source_id": "p_eq", "problem": "P3", "ref_solution": "R3", "slots": _slots([0.5] * 8)},
        ]
        res = t065_reward.select_rft_datasets(recs, seed=42)
        self.assertEqual(res["counts"]["kept_problems"], 1)
        self.assertEqual(res["counts"]["dropped_too_few_valid"], 1)
        self.assertEqual(res["counts"]["dropped_all_equal_reward"], 1)
        self.assertEqual(res["best_rows"][0]["slot_idx"], 2)
        self.assertEqual(res["best_rows"][0]["source_id"], res["random_rows"][0]["source_id"])


class TestGrpoAdvantage(unittest.TestCase):
    def test_hand_calc_and_all_equal_zero(self):
        # [1, 3] -> mean=2, std=1 -> [-1.0, +1.0]
        adv = t065_grpo_adv.compute_grpo_group_advantages([1.0, 3.0])
        self.assertAlmostEqual(adv[0], -1.0, places=9)
        self.assertAlmostEqual(adv[1], 1.0, places=9)
        # All equal -> [0.0, 0.0, ...]
        self.assertEqual(t065_grpo_adv.compute_grpo_group_advantages([0.25] * 8), [0.0] * 8)
        with self.assertRaises(ValueError):
            t065_grpo_adv.compute_grpo_group_advantages([0.1, math.nan])


class TestStage2Eval(unittest.TestCase):
    def _make_scores(self, rft_best, rft_rand, base, sft, pa0=0.1, pa3=0.5):
        out = {}
        for i in range(4):
            sid = f"p{i}"
            out[sid] = {
                "RFT-best": {"self_built": rft_best[0], "author": rft_best[1]},
                "RFT-random": {"self_built": rft_rand[0], "author": rft_rand[1]},
                "BASE": {"self_built": base[0], "author": base[1]},
                "CS-BSP-27B-SFT": {"self_built": sft[0], "author": sft[1]},
                "PA-0": {"self_built": pa0, "author": pa0},
                "PA-3": {"self_built": pa3, "author": pa3},
            }
        return out

    def test_go_and_grpo_gate_pass(self):
        scores = self._make_scores((0.55, 0.50), (0.45, 0.42), (0.30, 0.30), (0.32, 0.30))
        res = t065_eval.evaluate_stage2_summary(scores, draws=200, seed=42)
        self.assertTrue(res["positive_control"]["passed"])
        self.assertEqual(res["verdict"], "go")
        self.assertTrue(res["grpo_gate_passed"])
        self.assertAlmostEqual(res["delta_rft"]["combined"]["mean"], 0.215, places=6)
        self.assertAlmostEqual(res["delta_learn"]["combined"]["mean"], 0.09, places=6)

    def test_grpo_gate_fails_on_opposite_sign_lines(self):
        # combined = 0.5*(+0.10 - 0.02) = +0.04 >= 0.02, but author is negative -> gate False
        scores = self._make_scores((0.50, 0.38), (0.40, 0.40), (0.30, 0.30), (0.32, 0.30))
        res = t065_eval.evaluate_stage2_summary(scores, draws=200, seed=42)
        self.assertFalse(res["grpo_gate_passed"])

    def test_positive_control_fail_blocks_verdict_and_gate(self):
        scores = self._make_scores((0.55, 0.50), (0.45, 0.42), (0.30, 0.30), (0.32, 0.30), pa0=0.1, pa3=0.15)
        res = t065_eval.evaluate_stage2_summary(scores, draws=200, seed=42)
        self.assertEqual(res["verdict"], "positive_control_failed")
        self.assertFalse(res["grpo_gate_passed"])
        self.assertEqual(res["grpo_gate_reason"], "positive_control_failed")

    def test_impl_pending_undertrained_vs_not_learned(self):
        # Gate fails (delta_learn = 0.005 < 0.02), both RFT arms within +-0.02 of BASE,
        # and visible/think medians within < 5% of BASE -> impl_pending_undertrained
        scores = self._make_scores((0.31, 0.30), (0.30, 0.30), (0.30, 0.30), (0.32, 0.30))
        lens_close = {
            "BASE": {"visible_median": 1000.0, "think_median": 2000.0},
            "RFT-best": {"visible_median": 1030.0, "think_median": 1950.0},
            "RFT-random": {"visible_median": 980.0, "think_median": 2040.0},
        }
        res_under = t065_eval.evaluate_stage2_summary(scores, length_medians=lens_close, draws=200, seed=42)
        self.assertFalse(res_under["grpo_gate_passed"])
        self.assertEqual(res_under["grpo_gate_reason"], "impl_pending_undertrained")

        # Same scores, but length shifted by > 5% -> not_learned
        lens_far = {
            "BASE": {"visible_median": 1000.0, "think_median": 2000.0},
            "RFT-best": {"visible_median": 1100.0, "think_median": 2000.0},
            "RFT-random": {"visible_median": 980.0, "think_median": 2000.0},
        }
        res_not = t065_eval.evaluate_stage2_summary(scores, length_medians=lens_far, draws=200, seed=42)
        self.assertEqual(res_not["grpo_gate_reason"], "not_learned")

        # Missing length_medians must raise ValueError (never silently return not_learned)
        with self.assertRaises(ValueError):
            t065_eval.classify_grpo_gate_failure(
                rft_best_minus_base=res_under["descriptives"]["rft_best_minus_base"],
                rft_random_minus_base=res_under["descriptives"]["rft_random_minus_base"],
                length_medians=None,
            )


class TestFakeClientPipelines(unittest.TestCase):
    def test_stage1_fake_client_pipeline_and_too_few_stop(self):
        import sys
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch

        class _FakeChoice:
            def __init__(self, text):
                self.message = SimpleNamespace(content=text)

        class _FakeTeacher:
            def __init__(self):
                self.n = 0
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kw):
                self.n += 1
                return SimpleNamespace(choices=[_FakeChoice(f"<think>t{self.n}</think>exp \\boxed{{3}}")])

        class _FakeStudent:
            def __init__(self):
                self.n = 0
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kw):
                self.n += 1
                ans = "3" if self.n % 2 == 0 else "9"
                return SimpleNamespace(choices=[_FakeChoice(f"ans \\boxed{{{ans}}}")])

        class _FakeGrader:
            async def grade_response(self, resp, gold):
                return SimpleNamespace(is_correct=("\\boxed{3}" in resp), technical_failure=False)

        probs = [
            {
                "source_id": "p1",
                "problem": "Solve x=3.",
                "answer": "3",
                "variants": [{"variant_id": "v1", "problem": "Solve y=3.", "answer": "3", "p_pre": 0.0, "n_correct_hybrid": 0, "b": 0.0}],
                "transfer_problem": "Solve z=3.",
                "transfer_answer": "3",
                "pre_solve_rate_transfer_problem": 0.0,
            }
        ]

        fake_corr = SimpleNamespace(
            _build_final_attempt_messages=lambda ctx, tp, **kw: list(ctx) + [{"role": "user", "content": tp}]
        )
        fake_metrics = SimpleNamespace(correctness=fake_corr)
        fake_edu = ModuleType("eduardo")
        fake_edu.metrics = fake_metrics
        fake_sv = SimpleNamespace(
            SimpleVariant=lambda **kw: SimpleNamespace(**kw),
            run_simple_posttest_recorded=None,
        )
        async def _fake_pt1(**kw):
            is_s1 = "slot-1" in kw["arm"]
            return {
                "self_outcomes": [[1, 0] * 4] if is_s1 else [[0] * 8],
                "self_valid_counts": [8],
                "self_correct_counts": [4 if is_s1 else 0],
                "author": {
                    "answer": "3",
                    "p_pre": 0.0,
                    "outcomes": [1, 0] * 4 if is_s1 else [0] * 8,
                    "valid_count": 8,
                    "correct_count": 4 if is_s1 else 0,
                },
                "author_valid_count": 8,
                "author_correct_count": 4 if is_s1 else 0,
                "student_calls": 16,
                "student_failed": 0,
                "grader_tech_failed": 0,
            }

        with tempfile.TemporaryDirectory() as td, patch.dict(
            sys.modules,
            {
                "eduardo": fake_edu,
                "eduardo.metrics": fake_metrics,
                "eduardo.metrics.correctness": fake_corr,
            },
        ), patch(
            "training.t065_explainer_rl.t065_stage1.build_simple_variants",
            side_effect=lambda p: [SimpleNamespace(**v) for v in p["variants"]],
        ), patch(
            "training.t065_explainer_rl.t065_stage1.build_author_variant",
            side_effect=lambda a: SimpleNamespace(variant_id="author_transfer", problem=a["transfer_problem"], answer=a["transfer_answer"], p_pre=a["pre_solve_rate_transfer_problem"], n_correct_hybrid=0, b=0.0),
        ), patch(
            "training.t065_explainer_rl.t065_stage1.run_t065_posttest",
            autospec=True,
            side_effect=_fake_pt1,
        ):
            # 1) < 240 verified stops when smoke_mode=False
            with self.assertRaises(RuntimeError):
                t065_stage1.run_stage1_pipeline(
                    problems=probs,
                    run_dir=Path(td) / "full",
                    selfsolve_fn=lambda ps, path: [{"source_id": "p1", "verified": True, "ref_solution": "x=3"}],
                    teacher_client=_FakeTeacher(),
                    student_client=_FakeStudent(),
                    grader=_FakeGrader(),
                    token_counter=lambda s: len(s.split()),
                    boxed_extract=lambda s: "3" if "\\boxed{3}" in s else "",
                    answer_check=lambda g, a: (g == a, []),
                    train_fn=lambda arm, j, o, hp: {"arm": arm, "loss": 0.1},
                    smoke_mode=False,
                )

            # 2) smoke_mode=True runs end-to-end
            trained = []
            res = t065_stage1.run_stage1_pipeline(
                problems=probs,
                run_dir=Path(td) / "smoke",
                selfsolve_fn=lambda ps, path: [{"source_id": "p1", "verified": True, "ref_solution": "x=3"}],
                teacher_client=_FakeTeacher(),
                student_client=_FakeStudent(),
                grader=_FakeGrader(),
                token_counter=lambda s: len(s.split()),
                boxed_extract=lambda s: "3" if "\\boxed{3}" in s else "",
                answer_check=lambda g, a: (g == a, []),
                train_fn=lambda arm, j, o, hp: trained.append(arm) or {"arm": arm, "loss": 0.1},
                smoke_mode=True,
            )
            self.assertEqual(res["status"], "T065_STAGE1_SMOKE_OK")
            self.assertEqual(trained, ["RFT-best", "RFT-random"])
            self.assertEqual(res["rft_selection"]["kept_problems"], 1)
            # Inbox item 5: verify closed non-empty thinking block in RFT target (no raw_text in T-063 record)
            self.assertEqual(res["closed_think_ratio"], 1.0)
            self.assertGreater(res["think_tokens_median"], 0.0)
            best_row = json.loads((Path(td) / "smoke" / "sft_data" / "rft_best.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertTrue(t065_core.has_closed_thinking_block(best_row["messages"][-1]["content"]))
            self.assertIn("<think>", best_row["messages"][-1]["content"])
            self.assertIn("</think>", best_row["messages"][-1]["content"])

    def test_stage2_fake_client_pipeline(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        class _FakeTeacher:
            def __init__(self):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kw):
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="<think>t</think>exp \\boxed{3}"))])

        async def _fake_posttest(**kw):
            arm = kw["arm"]
            val = 1 if arm in ("RFT-best", "PA-3") else 0
            return {
                "self_outcomes": [[val] * 8],
                "author": {"answer": "3", "p_pre": 0.0, "outcomes": [val] * 8},
                "student_calls": 16,
                "student_failed": 0,
                "grader_tech_failed": 0,
            }

        def _dummy_wnorm(variants, p_posts):
            g = sum(float(p) - float(v.p_pre) for v, p in zip(variants, p_posts)) / len(variants)
            return {"valid": True, "g_over_w": g}

        probs = [
            {
                "source_id": "p1",
                "problem": "Solve x=3.",
                "answer": "3",
                "variants": [{"variant_id": "v1", "problem": "Solve y=3.", "answer": "3", "p_pre": 0.0, "n_correct_hybrid": 0, "b": 0.0}],
            }
        ]
        with tempfile.TemporaryDirectory() as td, patch(
            "training.t065_explainer_rl.t065_stage2.build_simple_variants",
            side_effect=lambda p: [SimpleNamespace(**v) for v in p["variants"]],
        ), patch(
            "training.t065_explainer_rl.t065_stage2.build_author_variant",
            side_effect=lambda a: SimpleNamespace(variant_id="author_transfer", problem=a["transfer_problem"], answer=a["transfer_answer"], p_pre=a["pre_solve_rate_transfer_problem"], n_correct_hybrid=0, b=0.0),
        ), patch(
            "training.t065_explainer_rl.t065_stage2.run_t065_posttest",
            autospec=True,
            side_effect=_fake_posttest,
        ):
            res = t065_stage2.run_stage2_pipeline(
                problems=probs,
                ref_solutions={"p1": "x=3"},
                author_lookup={"p1": {"transfer_problem": "Solve z=3.", "transfer_answer": "3", "pre_solve_rate_transfer_problem": 0.0}},
                sft_dialogues={"p1": [{"dialogue_idx": i, "messages": [{"role": "user", "content": "hi"}]} for i in range(4)]},
                teacher_clients={"RFT-best": _FakeTeacher(), "RFT-random": _FakeTeacher(), "BASE": _FakeTeacher()},
                student_client=None,
                grader=None,
                token_counter=lambda s: len(s.split()),
                boxed_extract=lambda s: "3" if "\\boxed{3}" in s else "",
                answer_check=lambda g, a: (g == a, []),
                run_dir=Path(td),
                dialogue_msg_fn=lambda msgs, tp: list(msgs) + [{"role": "user", "content": tp}],
                wnorm_fn=_dummy_wnorm,
                smoke_mode=True,
                draws=100,
            )
            self.assertEqual(res["status"], "T065_STAGE2_SMOKE_OK")
            # 1 problem x (3*4 + 4 + 2) = 18 posttest records
            self.assertEqual(res["posttest_records"], 18)
            self.assertEqual(res["verdict"], "go")
            self.assertTrue(res["grpo_gate_passed"])


class TestEntryScriptsAndGuards(unittest.TestCase):
    def test_stage1_stage2_preflight_rejects_missing_and_test_paths(self):
        self.assertEqual(
            t065_stage1.main([
                "--train-parquet", "/tmp/test500/a.parquet",
                "--val-parquet", "/tmp/b.parquet",
                "--t041-matched", "/tmp/c.json",
                "--dev500-ids", "/tmp/d.jsonl",
                "--run-dir", "/tmp/r",
                "--preflight-only",
            ]),
            2,
        )
        self.assertEqual(
            t065_stage2.main([
                "--val-parquet", "/tmp/author494/a.parquet",
                "--ref-solutions-dev", "/tmp/b.jsonl",
                "--author-lookup-dev", "/tmp/c.json",
                "--t053-sft", "/tmp/d.jsonl",
                "--run-dir", "/tmp/r",
                "--preflight-only",
            ]),
            2,
        )

    def test_bash_syntax_ok(self):
        root = Path(__file__).resolve().parent
        for name in ("run_t065_stage1.sh", "run_t065_stage2.sh"):
            cp = subprocess.run(["bash", "-n", str(root / name)], capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, msg=cp.stderr)

    def test_dry_run_plans_stage1_and_stage2(self):
        from unittest.mock import patch

        with patch("training.t065_explainer_rl.t065_stage1.run_preflight", return_value={"ok": True}):
            rc1 = t065_stage1.main([
                "--train-parquet", "/tmp/tr.parquet",
                "--val-parquet", "/tmp/va.parquet",
                "--t041-matched", "/tmp/t041.json",
                "--dev500-ids", "/tmp/d500.jsonl",
                "--run-dir", "/tmp/r1",
                "--dry-run",
                "--smoke-problems", "3",
            ])
            self.assertEqual(rc1, 0)

        with patch("training.t065_explainer_rl.t065_stage2.run_preflight", return_value={"ok": True}):
            rc2 = t065_stage2.main([
                "--val-parquet", "/tmp/va.parquet",
                "--ref-solutions-dev", "/tmp/ref.jsonl",
                "--author-lookup-dev", "/tmp/auth.json",
                "--t053-sft", "/tmp/sft.jsonl",
                "--run-dir", "/tmp/r2",
                "--dry-run",
            ])
            self.assertEqual(rc2, 0)

    def test_render_t053_sft_example_preserves_thinking(self):
        class _FakeTok:
            eos_token = "<|im_end|>"

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
                return "<|im_start|>assistant\n<think>\n"

        pt, ct = t065_core.render_t053_sft_example(
            _FakeTok(), [{"role": "user", "content": "hi"}], "my thought", "my answer"
        )
        self.assertTrue(pt.endswith("<think>\n"))
        self.assertEqual(ct, "my thought\n</think>\nmy answer<|im_end|>")

    def test_thinking_capturing_client_strips_close_tag_before_validity(self):
        import asyncio
        from types import SimpleNamespace
        from training.t063_example_homework.t063_explain import generate_explanations_for_problem

        long_thk = " ".join(["step"] * 9000)
        outputs = [
            f"{long_thk}\n</think>\n\nShort \\boxed{{3}}",
            "only thinking\n</think>",
        ]

        class _FakeComp:
            async def create(self, **kw):
                txt = outputs.pop(0) if outputs else f"{long_thk}\n</think>\n\nShort \\boxed{{3}}"
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=txt, reasoning_content=None), finish_reason="stop")],
                    usage=SimpleNamespace(completion_tokens=20),
                )

        fake_cli = SimpleNamespace(chat=SimpleNamespace(completions=_FakeComp()))
        cap = t065_core.ThinkingCapturingClient(fake_cli)
        rec = asyncio.run(
            generate_explanations_for_problem(
                client=cap,
                model="t065-teacher",
                source_id="p1",
                source_problem="1+2=?",
                ref_solution="3",
                source_answer="3",
                count_tokens=lambda s: len(s.split()),
                boxed_extract=lambda s: "3" if "\\boxed{3}" in s else "",
                answer_check=lambda g, a: (g == a, []),
                explanations_per_problem=1,
            )
        )
        sl = rec["slots"][0]
        self.assertTrue(sl["summary"]["valid"])
        self.assertEqual(sl["visible"], "Short \\boxed{3}")
        self.assertEqual(sl["visible_tokens"], 2)
        thk, clean = cap.pop_thinking_and_visible(sl["visible"])
        self.assertEqual(len(thk.split()), 9000)
        self.assertEqual(clean, "Short \\boxed{3}")

    def test_stage1_explain_concurrency_and_12h_time_gate(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        probs = [
            {
                "source_id": f"p{i}",
                "problem": f"prob {i}",
                "answer": "3",
                "variants": [{"variant_id": "v1", "problem": "vp", "answer": "3"}],
                "transfer_problem": "tp",
                "transfer_answer": "3",
            }
            for i in range(25)
        ]

        class _SlowTeacher:
            class chat:
                class completions:
                    @staticmethod
                    async def create(**kw):
                        import asyncio as _aio
                        await _aio.sleep(0.002)
                        return SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content="think\n</think>\n\nvis \\boxed{3}", reasoning_content=None), finish_reason="stop")],
                            usage=SimpleNamespace(completion_tokens=5),
                        )

        with tempfile.TemporaryDirectory() as td, patch(
            "training.t065_explainer_rl.t065_stage1.build_simple_variants",
            side_effect=lambda p: [SimpleNamespace(**v) for v in p["variants"]],
        ), patch(
            "training.t065_explainer_rl.t065_stage1.build_author_variant",
            side_effect=lambda a: SimpleNamespace(variant_id="author_transfer", problem=a["transfer_problem"], answer=a["transfer_answer"], p_pre=0.0, n_correct_hybrid=0, b=0.0),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                t065_stage1.run_stage1_pipeline(
                    problems=probs,
                    run_dir=Path(td),
                    selfsolve_fn=lambda ps, path: [{"source_id": p["source_id"], "verified": True, "ref_solution": "x=3"} for p in ps],
                    teacher_client=_SlowTeacher(),
                    student_client=object(),
                    grader=object(),
                    token_counter=lambda s: len(s.split()),
                    boxed_extract=lambda s: "3" if "\\boxed{3}" in s else "",
                    answer_check=lambda g, a: (g == a, []),
                    train_fn=lambda arm, j, o, hp: {},
                    smoke_mode=False,
                    min_verified=1,
                    explain_concurrency=4,
                    explain_time_gate_hours=1e-7,
                )
            self.assertIn("T065_STAGE1_STOP_EXPLAIN_TIME_GATE", str(ctx.exception))
            self.assertTrue((Path(td) / "explain_time_gate_stop.json").is_file())

    def test_concurrent_posttest_and_round_robin_equiv_stage1_and_stage2(self):
        import asyncio
        import sys
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch
        from training.t065_explainer_rl.t065_posttest import compare_posttest_correct_counts
        from training.t065_explainer_rl.t065_servers import (
            RoundRobinChatClient,
            stage1_gpu_allocation,
            stage2_gpu_allocation,
        )

        # 1) RoundRobinChatClient distributes requests evenly across 6 replicas
        replica_hits = [0] * 6

        class _Replica:
            def __init__(self, idx):
                self.idx = idx
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kw):
                replica_hits[self.idx] += 1
                # Out-of-order async delays + seed-deterministic correctness
                await asyncio.sleep(0.001 * (6 - self.idx))
                ok = (int(kw["seed"]) % 3) != 0
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=("\\boxed{3}" if ok else "\\boxed{9}")))])

        rr = RoundRobinChatClient([_Replica(i) for i in range(6)])
        self.assertEqual(rr.replica_count, 6)

        class _FakeTeacher:
            def __init__(self):
                self.n = 0
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kw):
                await asyncio.sleep(0.001 * ((self.n % 3) + 1))
                self.n += 1
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="<think>t</think>exp \\boxed{3}", reasoning_content=None))])

        class _SeedGrader:
            async def grade(self, prob, ans, resp):
                return SimpleNamespace(correct=("\\boxed{3}" in str(resp)), technical_failure=False)

        probs = [
            {
                "source_id": f"p{i}",
                "problem": f"Solve x={3}.",
                "answer": "3",
                "variants": [{"variant_id": f"p{i}_v{j}", "problem": f"Solve y={j}?", "answer": "3", "p_pre": 0.0, "n_correct_hybrid": 0, "b": 0.0} for j in range(1, i + 2)],
                "transfer_problem": f"Solve z={i}?",
                "transfer_answer": "3",
                "pre_solve_rate_transfer_problem": 0.0,
            }
            for i in range(3)
        ]

        fake_corr = SimpleNamespace(_build_final_attempt_messages=lambda ctx, tp, **kw: list(ctx) + [{"role": "user", "content": tp}])
        fake_metrics = SimpleNamespace(correctness=fake_corr)
        fake_utils = SimpleNamespace(grade_math_answer=lambda g, a: str(g) == str(a), call_openai_with_retries=None, strip_teacher_controls=lambda s: s)
        fake_edu = ModuleType("eduardo")
        fake_edu.metrics = fake_metrics
        fake_edu.utils = fake_utils
        fake_alloc = ModuleType("training.routeA_reward.simple_reward")
        fake_alloc.allocate_simple_attempts = lambda variants, total_attempts: [total_attempts // len(variants)] * len(variants)
        fake_hg = ModuleType("training.routeA_reward.hybrid_grader")
        fake_ra = ModuleType("training.routeA_reward")
        fake_ra.simple_reward = fake_alloc
        fake_ra.hybrid_grader = fake_hg

        with tempfile.TemporaryDirectory() as td, patch.dict(
            sys.modules,
            {
                "eduardo": fake_edu,
                "eduardo.utils": fake_utils,
                "eduardo.metrics": fake_metrics,
                "eduardo.metrics.correctness": fake_corr,
                "training.routeA_reward": fake_ra,
                "training.routeA_reward.simple_reward": fake_alloc,
                "training.routeA_reward.hybrid_grader": fake_hg,
            },
        ), patch(
            "training.t065_explainer_rl.t065_stage1.build_simple_variants",
            side_effect=lambda p: [SimpleNamespace(**v) for v in p["variants"]],
        ), patch(
            "training.t065_explainer_rl.t065_stage1.build_author_variant",
            side_effect=lambda a: SimpleNamespace(variant_id="author_transfer", problem=a["transfer_problem"], answer=a["transfer_answer"], p_pre=a["pre_solve_rate_transfer_problem"], n_correct_hybrid=0, b=0.0),
        ), patch(
            "training.t065_explainer_rl.t065_stage2.build_simple_variants",
            side_effect=lambda p: [SimpleNamespace(**v) for v in p["variants"]],
        ), patch(
            "training.t065_explainer_rl.t065_stage2.build_author_variant",
            side_effect=lambda a: SimpleNamespace(variant_id="author_transfer", problem=a["transfer_problem"], answer=a["transfer_answer"], p_pre=a["pre_solve_rate_transfer_problem"], n_correct_hybrid=0, b=0.0),
        ):
            base = Path(td)
            # Stage 1: serial (concurrency=1, single replica) vs concurrent (concurrency=12, 6 replicas RR)
            for label, conc, cli in (("s1_ser", 1, _Replica(0)), ("s1_conc", 12, rr)):
                def _fake_ss(ps, path):
                    rows = [{"source_id": p["source_id"], "verified": True, "ref_solution": "x=3"} for p in ps]
                    t065_stage1._write_jsonl_0600(path, rows)
                    return rows

                t065_stage1.run_stage1_pipeline(
                    problems=probs,
                    run_dir=base / label,
                    selfsolve_fn=_fake_ss,
                    teacher_client=_FakeTeacher(),
                    student_client=cli,
                    grader=_SeedGrader(),
                    token_counter=lambda s: len(s.split()),
                    boxed_extract=lambda s: "3" if "\\boxed{3}" in s else "",
                    answer_check=lambda g, a: (g == a, []),
                    train_fn=lambda arm, j, o, hp: {"arm": arm, "merged_ready": True},
                    smoke_mode=True,
                    posttest_concurrency=conc,
                    student_concurrency=(1 if conc == 1 else 64),
                )
            s1_ser_rows = t065_core.read_jsonl(base / "s1_ser" / "posttest" / "posttest_300.jsonl")
            s1_conc_rows = t065_core.read_jsonl(base / "s1_conc" / "posttest" / "posttest_300.jsonl")
            cmp1 = compare_posttest_correct_counts(s1_ser_rows, s1_conc_rows, stage="stage1")
            self.assertEqual(cmp1["mismatch_count"], 0)
            self.assertEqual(cmp1["missing_keys_count"], 0)
            self.assertTrue(t065_stage1.stage1_explain_already_complete(base / "s1_conc"))
            # Round-robin exercised all 6 replicas
            self.assertTrue(all(h > 0 for h in replica_hits))

            # Backward-compatible resume when run_meta.json came from kit v18 (without gpu_allocation)
            old_meta = {"schema_version": "t065_v2_per_variant_k8", "stage": "stage1", "budget_k": 8, "mode": "smoke"}
            (base / "s1_conc" / "run_meta.json").write_text(json.dumps(old_meta), encoding="utf-8")
            t065_stage1._assert_or_init_run_meta(base / "s1_conc", stage="stage1", budget_k=8, mode="smoke")
            updated_meta = json.loads((base / "s1_conc" / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(updated_meta["gpu_allocation"], stage1_gpu_allocation(True))

            # Stage 2: serial vs concurrent (parallel arms + parallel posttest + 6 replicas RR)
            ref_sols = {p["source_id"]: "x=3" for p in probs}
            auth_lu = {p["source_id"]: {"transfer_problem": p["transfer_problem"], "transfer_answer": "3", "pre_solve_rate_transfer_problem": 0.0} for p in probs}
            sft_d = {p["source_id"]: [{"dialogue_idx": k, "messages": [{"role": "user", "content": "q"}]} for k in range(4)] for p in probs}

            def _dummy_wnorm(variants, p_posts):
                g = sum(float(p) - float(v.p_pre) for v, p in zip(variants, p_posts)) / len(variants)
                return {"valid": True, "g_over_w": g}

            s2_results = {}
            for label, exp_c, pt_c, cli in (("ser", 1, 1, _Replica(0)), ("conc", 2, 12, rr)):
                s2_results[label] = t065_stage2.run_stage2_pipeline(
                    problems=probs,
                    ref_solutions=ref_sols,
                    author_lookup=auth_lu,
                    sft_dialogues=sft_d,
                    teacher_clients={"RFT-best": _FakeTeacher(), "RFT-random": _FakeTeacher(), "BASE": _FakeTeacher()},
                    student_client=cli,
                    grader=_SeedGrader(),
                    token_counter=lambda s: len(s.split()),
                    boxed_extract=lambda s: "3" if "\\boxed{3}" in s else "",
                    answer_check=lambda g, a: (g == a, []),
                    run_dir=base / f"s2_{label}",
                    dialogue_msg_fn=lambda msgs, tp: list(msgs) + [{"role": "user", "content": tp}],
                    wnorm_fn=_dummy_wnorm,
                    smoke_mode=True,
                    draws=100,
                    explain_concurrency_per_arm=exp_c,
                    posttest_concurrency=pt_c,
                    student_concurrency=(1 if pt_c == 1 else 64),
                )
            cmp2 = compare_posttest_correct_counts(
                t065_core.read_jsonl(base / "s2_ser" / "eval" / "posttest_eval.jsonl"),
                t065_core.read_jsonl(base / "s2_conc" / "eval" / "posttest_eval.jsonl"),
                stage="stage2",
            )
            self.assertEqual(cmp2["mismatch_count"], 0)
            self.assertEqual(cmp2["missing_keys_count"], 0)
            self.assertEqual(s2_results["ser"]["delta_rft"], s2_results["conc"]["delta_rft"])
            self.assertEqual(s2_results["ser"]["delta_learn"], s2_results["conc"]["delta_learn"])
            self.assertEqual(s2_results["ser"]["verdict"], s2_results["conc"]["verdict"])
            self.assertEqual(s2_results["ser"]["grpo_gate_passed"], s2_results["conc"]["grpo_gate_passed"])
            s2_meta = json.loads((base / "s2_conc" / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(s2_meta["gpu_allocation"], stage2_gpu_allocation())

    def test_concurrent_verify_switch_pass_and_stop(self):
        import sys
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch

        class _Student:
            def __init__(self, all_right: bool):
                self.all_right = all_right
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kw):
                ok = True if self.all_right else (int(kw["seed"]) % 2 == 0)
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=("\\boxed{3}" if ok else "\\boxed{9}")))])

        class _Grader:
            async def grade(self, prob, ans, resp):
                return SimpleNamespace(correct=("\\boxed{3}" in str(resp)), technical_failure=False)

        probs = [
            {
                "source_id": f"p{i}",
                "problem": "Solve x=3.",
                "answer": "3",
                "variants": [{"variant_id": f"p{i}_v0", "problem": "y=3?", "answer": "3", "p_pre": 0.0, "n_correct_hybrid": 0, "b": 0.0}],
                "transfer_problem": "z=3?",
                "transfer_answer": "3",
                "pre_solve_rate_transfer_problem": 0.0,
            }
            for i in range(4)
        ]

        fake_corr = SimpleNamespace(_build_final_attempt_messages=lambda ctx, tp, **kw: list(ctx) + [{"role": "user", "content": tp}])
        fake_metrics = SimpleNamespace(correctness=fake_corr)
        fake_utils = SimpleNamespace(grade_math_answer=lambda g, a: str(g) == str(a), call_openai_with_retries=None, strip_teacher_controls=lambda s: s)
        fake_edu = ModuleType("eduardo")
        fake_edu.metrics = fake_metrics
        fake_edu.utils = fake_utils
        fake_alloc = ModuleType("training.routeA_reward.simple_reward")
        fake_alloc.allocate_simple_attempts = lambda variants, total_attempts: [total_attempts // len(variants)] * len(variants)
        fake_hg = ModuleType("training.routeA_reward.hybrid_grader")
        fake_ra = ModuleType("training.routeA_reward")
        fake_ra.simple_reward = fake_alloc
        fake_ra.hybrid_grader = fake_hg

        with tempfile.TemporaryDirectory() as td, patch.dict(
            sys.modules,
            {
                "eduardo": fake_edu,
                "eduardo.utils": fake_utils,
                "eduardo.metrics": fake_metrics,
                "eduardo.metrics.correctness": fake_corr,
                "training.routeA_reward": fake_ra,
                "training.routeA_reward.simple_reward": fake_alloc,
                "training.routeA_reward.hybrid_grader": fake_hg,
            },
        ), patch(
            "training.t065_explainer_rl.t065_stage1.build_simple_variants",
            side_effect=lambda p: [SimpleNamespace(**v) for v in p["variants"]],
        ), patch(
            "training.t065_explainer_rl.t065_stage1.build_author_variant",
            side_effect=lambda a: SimpleNamespace(variant_id="author_transfer", problem=a["transfer_problem"], answer=a["transfer_answer"], p_pre=0.0, n_correct_hybrid=0, b=0.0),
        ):
            rd = Path(td) / "run"
            # Pre-seed complete ref_solutions & explanations + partial v18 posttest (first 2 problems = 16 rows)
            t065_stage1._write_jsonl_0600(
                rd / "selfsolve" / "ref_solutions_300.jsonl",
                [{"source_id": p["source_id"], "verified": True, "ref_solution": "sol"} for p in probs],
            )
            t065_stage1._write_jsonl_0600(
                rd / "explanations" / "explanations_300.jsonl",
                [
                    {
                        "source_id": p["source_id"],
                        "problem": p["problem"],
                        "ref_solution": "sol",
                        "slots": [
                            {"slot_idx": s, "summary": {"valid": True}, "visible": "exp \\boxed{3}", "visible_tokens": 5, "thinking": "t", "think_tokens": 1}
                            for s in range(8)
                        ],
                    }
                    for p in probs
                ],
            )
            v18_rows = [
                {
                    "source_id": f"p{i}",
                    "slot_idx": s,
                    "is_valid": True,
                    "reward": 0.5,
                    "self_valid_counts": [8],
                    "self_correct_counts": [4],
                    "author_valid_count": 8,
                    "author_correct_count": 4,
                    "student_calls": 16,
                    "failures": 0,
                }
                for i in range(2)
                for s in range(8)
            ]
            t065_stage1._write_jsonl_0600(rd / "posttest" / "posttest_300.jsonl", v18_rows)
            v18_snapshot = (rd / "posttest" / "posttest_300.jsonl").read_text(encoding="utf-8").splitlines()

            # Case 1: Shifted concurrent client -> CI excludes 0 -> MUST STOP before completing pending or training
            trained_arms = []
            with self.assertRaises(RuntimeError) as ctx:
                t065_stage1.run_stage1_pipeline(
                    problems=probs,
                    run_dir=rd,
                    selfsolve_fn=lambda ps, path: t065_core.read_jsonl(path),
                    teacher_client=None,
                    student_client=_Student(all_right=True),
                    grader=_Grader(),
                    token_counter=lambda s: len(s.split()),
                    boxed_extract=lambda s: "3",
                    answer_check=lambda g, a: (g == a, []),
                    train_fn=lambda arm, j, o, hp: trained_arms.append(arm) or {"arm": arm},
                    smoke_mode=True,
                    verify_concurrent_sample=4,
                    verify_draws=200,
                )
            self.assertIn("T065_STAGE1_STOP_CONCURRENT_VERIFY_SHIFT", str(ctx.exception))
            self.assertEqual(trained_arms, [])
            # posttest_300.jsonl NOT modified or overwritten when stopped
            self.assertEqual((rd / "posttest" / "posttest_300.jsonl").read_text(encoding="utf-8").splitlines(), v18_snapshot)
            stop_sum = json.loads((rd / "posttest" / "concurrent_verify_4_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(stop_sum["interval_excludes_zero"])

            # Case 2: Clear verify cache and run matching client (seed%2==0 -> ~0.5, wait depends on seeds -> match or CI includes 0)
            for f in (rd / "posttest" / "concurrent_verify_4.jsonl", rd / "posttest" / "concurrent_verify_4_summary.json"):
                if f.exists():
                    f.unlink()
            # Use v18_rows' exact outcome via monkeypatched _eval to have diff==0 on 4 sampled, then resume proceeds!
            class _ExactZeroDiffStudent(_Student):
                async def _create(self, **kw):
                    ok = (int(kw["seed"]) % 2 == 0)
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=("\\boxed{3}" if ok else "\\boxed{9}")))])

            # Run resume with verify_concurrent_sample=4 where seed%2==0 produces exact CI containing 0
            # Re-seed v18_rows using exact seed%2==0 outputs first via verify file reuse test:
            rd2 = Path(td) / "run_ok"
            t065_stage1._write_jsonl_0600(
                rd2 / "selfsolve" / "ref_solutions_300.jsonl",
                [{"source_id": p["source_id"], "verified": True, "ref_solution": "sol"} for p in probs[:2]],
            )
            t065_stage1._write_jsonl_0600(
                rd2 / "explanations" / "explanations_300.jsonl",
                t065_core.read_jsonl(rd / "explanations" / "explanations_300.jsonl")[:2],
            )
            # First run on first 2 probs (v18 baseline), then seed remaining 2 probs and resume with verify=4!
            trained_ok = []
            t065_stage1.run_stage1_pipeline(
                problems=probs[:2],
                run_dir=rd2,
                selfsolve_fn=lambda ps, path: t065_core.read_jsonl(path),
                teacher_client=None,
                student_client=_ExactZeroDiffStudent(all_right=False),
                grader=_Grader(),
                token_counter=lambda s: len(s.split()),
                boxed_extract=lambda s: "3",
                answer_check=lambda g, a: (g == a, []),
                train_fn=lambda arm, j, o, hp: {"arm": arm, "merged_ready": True},
                smoke_mode=True,
            )
            t065_stage1._write_jsonl_0600(
                rd2 / "selfsolve" / "ref_solutions_300.jsonl",
                [{"source_id": p["source_id"], "verified": True, "ref_solution": "sol"} for p in probs],
            )
            t065_stage1._write_jsonl_0600(
                rd2 / "explanations" / "explanations_300.jsonl",
                t065_core.read_jsonl(rd / "explanations" / "explanations_300.jsonl"),
            )
            # Force second-stage pending probs to re-verify on 4 sampled & resume remaining 2 probs
            res_ok = t065_stage1.run_stage1_pipeline(
                problems=probs,
                run_dir=rd2,
                selfsolve_fn=lambda ps, path: t065_core.read_jsonl(path),
                teacher_client=None,
                student_client=_ExactZeroDiffStudent(all_right=False),
                grader=_Grader(),
                token_counter=lambda s: len(s.split()),
                boxed_extract=lambda s: "3",
                answer_check=lambda g, a: (g == a, []),
                train_fn=lambda arm, j, o, hp: trained_ok.append(arm) or {"arm": arm, "merged_ready": True},
                smoke_mode=True,
                verify_concurrent_sample=4,
                verify_draws=200,
            )
            self.assertEqual(res_ok["concurrent_verify"]["exact_match_ratio"], 1.0)
            self.assertFalse(res_ok["concurrent_verify"]["interval_excludes_zero"])
            self.assertEqual(len(t065_core.read_jsonl(rd2 / "posttest" / "posttest_300.jsonl")), 32)
            self.assertEqual(trained_ok, ["RFT-best", "RFT-random"])

    def test_quota_s_parser_and_cli_gate(self):
        from unittest.mock import patch

        one_line = (
            "Disk quotas for user zhujie (uid 1001):\n"
            "     Filesystem   space   quota   limit   grace   files   quota   limit   grace\n"
            "      /dev/sda1    268G*   300G    350G   none    120k       0       0\n"
        )
        p1 = t065_stage1.parse_quota_s_remaining_gb(one_line)
        self.assertAlmostEqual(p1["min_remaining_gb"], 32.0, places=3)

        wrapped = (
            "Disk quotas for user zhujie (uid 1001):\n"
            "     Filesystem   space   quota   limit   grace   files   quota   limit   grace\n"
            "/dev/mapper/long-data-vol\n"
            "                   290G    300G    350G            100k       0       0\n"
        )
        p2 = t065_stage1.parse_quota_s_remaining_gb(wrapped)
        self.assertAlmostEqual(p2["min_remaining_gb"], 10.0, places=3)

        # CLI gate blocks when < 15G and allows when >= 15G
        cp_low = type("_CP", (), {"returncode": 0, "stdout": wrapped, "stderr": ""})()
        cp_ok = type("_CP", (), {"returncode": 0, "stdout": one_line, "stderr": ""})()
        with patch("training.t065_explainer_rl.t065_stage1.subprocess.run", return_value=cp_low):
            self.assertEqual(t065_stage1.main(["--check-quota-min-gb", "15"]), 2)
        with patch("training.t065_explainer_rl.t065_stage1.subprocess.run", return_value=cp_ok):
            self.assertEqual(t065_stage1.main(["--check-quota-min-gb", "15"]), 0)


if __name__ == "__main__":
    unittest.main()
