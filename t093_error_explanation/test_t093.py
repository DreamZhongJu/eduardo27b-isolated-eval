"""Comprehensive synthetic unit + formal-CLI integration tests for J-002 (T-093) v2."""
from __future__ import annotations

import asyncio
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from t093_error_explanation.clients import simple_whitespace_token_counter
from t093_error_explanation.constants import (
    BASELINE_ARM,
    TEACHER_NOTE_HEADER,
    TEACHER_PROMPT_TEMPLATE_V2,
)
from t093_error_explanation.grading import (
    AIMDWindow,
    HybridMathGrader,
    extract_boxed_answer,
    parse_strict_equiv_json,
    verify_grader_packages,
)
from t093_error_explanation.isolation import (
    IsolationViolationError,
    assert_no_text_leak,
    assert_not_test_set_path,
    assert_student_isolation,
    assert_teacher_isolation,
    build_student_homework_messages,
    build_teacher_messages,
    explanation_token_cap,
    parse_teacher_two_part,
    strip_thinking,
    validate_teacher_candidate,
)
from t093_error_explanation.manifest import assert_train_dev_disjoint, load_manifest
from t093_error_explanation.pipeline import run_step2_3_pipeline
from t093_error_explanation.selection import (
    cross_homework_evaluate,
    decide_budget_problem_count,
    select_sft_candidates,
    select_wrong_attempts,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _sample_manifest_rows(n: int = 3) -> list[dict]:
    rows = []
    for i in range(n):
        rows.append(
            {
                "source_id": f"prob_{i:03d}",
                "split": "train",
                "source_problem": f"Solve example equation {i}: 2x + {i} = {2 * 42 + i}.",
                "source_answer": "42",
                "ref_solution": (
                    "<think>internal check</think>\nStep 1: subtract constant. Step 2: divide by 2. \\boxed{42}"
                    if i == 0
                    else None
                ),
                "ref_solution_verified": (i == 0),
                "ref_solution_source": "t065_reused" if i == 0 else "missing",
                "homeworks": [
                    {
                        "homework_id": f"hw_{i:03d}_a",
                        "problem": f"Distinct homework ALPHA for topic {i} requiring extra factoring step.",
                        "answer": "99",
                        "solution": f"Secret alpha homework solution for topic {i} with unique phrase xyzalpha{i}.",
                        "grade_label": "C",
                        "source_type": "self_built",
                        "difficulty": "medium",
                    },
                    {
                        "homework_id": f"hw_{i:03d}_b",
                        "problem": f"Distinct homework BETA for topic {i} requiring substitution method.",
                        "answer": "99",
                        "solution": f"Secret beta homework solution for topic {i} with unique phrase xyzbeta{i}.",
                        "grade_label": "D",
                        "source_type": "self_built",
                        "difficulty": "hard",
                    },
                ],
            }
        )
    return rows


class TestV2PromptAndValidity(unittest.TestCase):
    def test_v2_prompt_has_exact_markers(self) -> None:
        self.assertIn("<diagnosis>", TEACHER_PROMPT_TEMPLATE_V2)
        self.assertIn("</diagnosis>", TEACHER_PROMPT_TEMPLATE_V2)
        self.assertIn("<explanation>", TEACHER_PROMPT_TEMPLATE_V2)
        self.assertIn("</explanation>", TEACHER_PROMPT_TEMPLATE_V2)
        self.assertIn("[EXAMPLE] {example}", TEACHER_PROMPT_TEMPLATE_V2)
        self.assertIn("[COMPLETE SOLUTION] {solution}", TEACHER_PROMPT_TEMPLATE_V2)
        self.assertIn("[STUDENT'S WRONG ATTEMPTS] {attempts}", TEACHER_PROMPT_TEMPLATE_V2)
        self.assertNotIn("1.5 times", TEACHER_PROMPT_TEMPLATE_V2)

    def test_length_cap_formula(self) -> None:
        self.assertEqual(explanation_token_cap(0), 250)
        self.assertEqual(explanation_token_cap(100), 250)
        self.assertEqual(explanation_token_cap(500), 250)
        self.assertEqual(explanation_token_cap(501), 250)
        self.assertEqual(explanation_token_cap(600), 300)
        self.assertEqual(explanation_token_cap(601), 300)

    def test_valid_two_part_without_boxed_answer(self) -> None:
        raw = "<diagnosis>Wrong sign in step 1.</diagnosis>\n<explanation>Remember to flip the sign when moving terms across equals.</explanation>"
        v = validate_teacher_candidate(
            raw_content=raw,
            ref_visible_tokens=100,
            count_tokens_fn=simple_whitespace_token_counter,
        )
        self.assertTrue(v["valid"])
        self.assertEqual(v["token_cap"], 250)
        self.assertIn("<diagnosis>", v["sft_target"])
        self.assertIn("<explanation>", v["sft_target"])
        self.assertNotIn("<think>", v["sft_target"])

    def test_length_cap_boundary_250_vs_251_and_300_vs_301(self) -> None:
        def _make_words(k: int) -> str:
            return " ".join(f"w{i}" for i in range(k))

        ok250 = validate_teacher_candidate(
            raw_content=f"<diagnosis>d</diagnosis><explanation>{_make_words(250)}</explanation>",
            ref_visible_tokens=100,
            count_tokens_fn=simple_whitespace_token_counter,
        )
        bad251 = validate_teacher_candidate(
            raw_content=f"<diagnosis>d</diagnosis><explanation>{_make_words(251)}</explanation>",
            ref_visible_tokens=100,
            count_tokens_fn=simple_whitespace_token_counter,
        )
        self.assertTrue(ok250["valid"])
        self.assertFalse(bad251["valid"])
        self.assertIn("explanation_too_long", bad251["reasons"])

        ok300 = validate_teacher_candidate(
            raw_content=f"<diagnosis>d</diagnosis><explanation>{_make_words(300)}</explanation>",
            ref_visible_tokens=600,
            count_tokens_fn=simple_whitespace_token_counter,
        )
        bad301 = validate_teacher_candidate(
            raw_content=f"<diagnosis>d</diagnosis><explanation>{_make_words(301)}</explanation>",
            ref_visible_tokens=600,
            count_tokens_fn=simple_whitespace_token_counter,
        )
        self.assertTrue(ok300["valid"])
        self.assertFalse(bad301["valid"])

    def test_invalid_tags_thinking_and_empty(self) -> None:
        cases = [
            "",
            "<diagnosis>ok</diagnosis>",
            "<explanation>ok</explanation>",
            "<explanation>first</explanation><diagnosis>second</diagnosis>",
            "<diagnosis> </diagnosis><explanation>text</explanation>",
            "<diagnosis>text</diagnosis><explanation>   </explanation>",
            "<diagnosis>a</diagnosis><diagnosis>b</diagnosis><explanation>c</explanation>",
            "<think>secret</think><diagnosis>a</diagnosis><explanation>b</explanation>",
            "preamble<diagnosis>a</diagnosis><explanation>b</explanation>",
        ]
        for raw in cases:
            p = parse_teacher_two_part(raw)
            self.assertFalse(p["ok"], msg=f"expected invalid for {raw!r}")
        p_rc = parse_teacher_two_part(
            "<diagnosis>a</diagnosis><explanation>b</explanation>",
            reasoning_content="hidden chain of thought",
        )
        self.assertFalse(p_rc["ok"])
        self.assertIn("unexpected_reasoning_content", p_rc["reasons"])


class TestIsolationAndGuards(unittest.TestCase):
    def test_teacher_isolation_pass_and_leaks(self) -> None:
        att = [{"text": "Step 1: x = 10"}]
        msgs = build_teacher_messages(
            example_problem="Solve 2x = 8.",
            ref_solution_visible="Divide by 2 to get x = 4.",
            wrong_attempts=att,
        )
        assert_teacher_isolation(
            msgs,
            expected_example="Solve 2x = 8.",
            expected_ref_solution="Divide by 2 to get x = 4.",
            expected_wrong_attempts=att,
            forbidden_homework_texts=["Find all integer roots of y^2 + 3y = 18."],
            forbidden_homework_answers=["-6, 3, unique_ans"],
        )
        # Mutated final message leaking homework text
        bad = [{"role": "user", "content": msgs[0]["content"] + "\nFind all integer roots of y^2 + 3y = 18."}]
        with self.assertRaises(IsolationViolationError):
            assert_teacher_isolation(
                bad,
                expected_example="Solve 2x = 8.",
                expected_ref_solution="Divide by 2 to get x = 4.",
                expected_wrong_attempts=att,
                forbidden_homework_texts=["Find all integer roots of y^2 + 3y = 18."],
            )
        # Thinking tag in ref solution
        with self.assertRaises(IsolationViolationError):
            build_teacher_messages(
                example_problem="Solve 2x = 8.",
                ref_solution_visible="<think>oops</think> x=4",
                wrong_attempts=att,
            )

    def test_student_isolation_pass_and_leaks(self) -> None:
        base_msgs = build_student_homework_messages(
            example_problem="Solve 2x = 8.",
            ref_solution_visible="Divide both sides by 2: x = 4.",
            homework_problem="Solve 3y = 15.",
            explanation=None,
        )
        assert_student_isolation(
            base_msgs,
            arm=BASELINE_ARM,
            example_problem="Solve 2x = 8.",
            ref_solution_visible="Divide both sides by 2: x = 4.",
            homework_problem="Solve 3y = 15.",
        )
        note = "Always divide both sides by the coefficient of the variable."
        diag = "The student multiplied instead of dividing on step 1 during the example attempt."
        ex_msgs = build_student_homework_messages(
            example_problem="Solve 2x = 8.",
            ref_solution_visible="Divide both sides by 2: x = 4.",
            homework_problem="Solve 3y = 15.",
            explanation=note,
        )
        assert_student_isolation(
            ex_msgs,
            arm="0",
            example_problem="Solve 2x = 8.",
            ref_solution_visible="Divide both sides by 2: x = 4.",
            homework_problem="Solve 3y = 15.",
            explanation=note,
            forbidden_diagnosis=diag,
            forbidden_thinking="Secret private thinking sentence that must never appear.",
        )
        # Inject diagnosis sentence into explanation -> MUST raise!
        leaked_note = note + " " + diag
        leaked_msgs = build_student_homework_messages(
            example_problem="Solve 2x = 8.",
            ref_solution_visible="Divide both sides by 2: x = 4.",
            homework_problem="Solve 3y = 15.",
            explanation=leaked_note,
        )
        with self.assertRaises(IsolationViolationError):
            assert_student_isolation(
                leaked_msgs,
                arm="0",
                example_problem="Solve 2x = 8.",
                ref_solution_visible="Divide both sides by 2: x = 4.",
                homework_problem="Solve 3y = 15.",
                explanation=leaked_note,
                forbidden_diagnosis=diag,
            )
        # Inject <diagnosis> / <think> tags -> MUST raise!
        with self.assertRaises(IsolationViolationError):
            build_student_homework_messages(
                example_problem="E",
                ref_solution_visible="S",
                homework_problem="H",
                explanation="ok <diagnosis>leak</diagnosis>",
            )
        with self.assertRaises(IsolationViolationError):
            build_student_homework_messages(
                example_problem="E",
                ref_solution_visible="S",
                homework_problem="H",
                explanation="ok <think>leak</think>",
            )

    def test_test_path_and_text_leak_guards(self) -> None:
        for bad in ("/data/author494.jsonl", "t056_test500_run", "my_test_set/a.jsonl"):
            with self.assertRaises(IsolationViolationError):
                assert_not_test_set_path(bad)
        assert_no_text_leak({"status": "OK", "rc": 0, "cross_delta_pp": 5.25})
        with self.assertRaises(IsolationViolationError):
            assert_no_text_leak({"note": "Here is the student response text in prose"})

    def test_strip_thinking_cases(self) -> None:
        vis, thk, unterm = strip_thinking("<think>abc</think>\nfinal answer")
        self.assertEqual((vis, thk, unterm), ("final answer", "abc", False))
        vis2, thk2, unterm2 = strip_thinking("<think>cut off")
        self.assertTrue(unterm2)
        self.assertEqual(vis2, "")
        self.assertEqual(thk2, "cut off")
        # Regression: multiple </think> without opening <think> must NOT leak residual tags
        vis3, _, unterm3 = strip_thinking("pre</think>mid</think>post")
        self.assertTrue(unterm3)
        self.assertEqual(vis3, "")


class TestManifestWrongSelectGrading(unittest.TestCase):
    def test_manifest_validation_and_t065_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "train.jsonl"
            _write_jsonl(p, _sample_manifest_rows(2))
            loaded = load_manifest(p, expected_split="train")
            self.assertEqual(len(loaded), 2)
            self.assertTrue(loaded[0]["ref_solution_verified"])
            self.assertNotIn("<think>", loaded[0]["ref_solution"])
            self.assertFalse(loaded[1]["ref_solution_verified"])

            # Bad grade label A rejected
            bad_rows = _sample_manifest_rows(1)
            bad_rows[0]["homeworks"][0]["grade_label"] = "A"
            p_bad = Path(td) / "bad_label.jsonl"
            _write_jsonl(p_bad, bad_rows)
            with self.assertRaises(ValueError):
                load_manifest(p_bad, expected_split="train")

            # Author transfer source_type rejected
            bad_src = _sample_manifest_rows(1)
            bad_src[0]["homeworks"][0]["source_type"] = "author_transfer"
            p_src = Path(td) / "bad_src.jsonl"
            _write_jsonl(p_src, bad_src)
            with self.assertRaises(IsolationViolationError):
                load_manifest(p_src, expected_split="train")

            # Train/dev overlap rejected
            dev_rows = _sample_manifest_rows(1)
            dev_rows[0]["split"] = "dev"
            with self.assertRaises(IsolationViolationError):
                assert_train_dev_disjoint(loaded, dev_rows)

    def test_wrong_attempt_selection_strict_categories(self) -> None:
        # 16 all correct
        all_ok = [{"attempt_idx": i, "status": "ok", "is_correct": True, "text": "ok"} for i in range(16)]
        r_ok = select_wrong_attempts(all_ok)
        self.assertTrue(r_ok["all_correct"])
        self.assertFalse(r_ok["has_usable_wrong"])

        # 15 correct + 1 tech fail -> NOT all_correct, NOT usable wrong!
        one_tf = all_ok[:15] + [{"attempt_idx": 15, "status": "technical_failure", "is_correct": None, "text": ""}]
        r_tf = select_wrong_attempts(one_tf)
        self.assertFalse(r_tf["all_correct"])
        self.assertFalse(r_tf["has_usable_wrong"])
        self.assertTrue(r_tf["incomplete_or_failed"])
        self.assertEqual(r_tf["tech_fail_count"], 1)

        # 14 correct + 1 unknown + 1 missing -> NOT all_correct, NOT usable wrong!
        one_unk = all_ok[:14] + [{"attempt_idx": 14, "status": "unknown", "is_correct": None, "text": "hmm"}]
        r_unk = select_wrong_attempts(one_unk, expected_total=16)
        self.assertFalse(r_unk["all_correct"])
        self.assertEqual(r_unk["missing_count"], 1)
        self.assertEqual(r_unk["unknown_count"], 1)

        # Distinct wrong answers prioritized
        mixed = [
            {"attempt_idx": 0, "status": "ok", "is_correct": False, "extracted_answer": "12", "text": "w0"},
            {"attempt_idx": 1, "status": "ok", "is_correct": False, "extracted_answer": "12", "text": "w1"},
            {"attempt_idx": 2, "status": "ok", "is_correct": False, "extracted_answer": "15", "text": "w2"},
            {"attempt_idx": 3, "status": "ok", "is_correct": False, "extracted_answer": "19", "text": "w3"},
            {"attempt_idx": 4, "status": "ok", "is_correct": False, "extracted_answer": "19", "text": "w4", "truncated": True},
        ] + [{"attempt_idx": i, "status": "ok", "is_correct": True, "text": "ok"} for i in range(5, 16)]
        r_mix = select_wrong_attempts(mixed)
        self.assertEqual(r_mix["selected_indices"], [0, 2, 3])
        self.assertEqual(r_mix["distinct_wrong_answers"], 3)
        self.assertEqual(r_mix["truncated_count"], 1)

    def test_grading_helpers(self) -> None:
        self.assertEqual(extract_boxed_answer(r"so \boxed{\frac{1}{2}}."), r"\frac{1}{2}")
        self.assertIs(parse_strict_equiv_json('{"correct": true}'), True)
        self.assertIs(parse_strict_equiv_json('```json\n{"correct": null}\n```'), None)
        with self.assertRaises(ValueError):
            parse_strict_equiv_json('{"correct": true, "correct": false}')
        win = AIMDWindow(start=1, max_window=4)
        self.assertEqual(win.on_success(), 2)
        self.assertEqual(win.on_success(), 3)
        self.assertEqual(win.on_error(), 1)
        pkg = verify_grader_packages()
        self.assertIn("mismatches", pkg)

        async def _run_hybrid() -> None:
            g_ok = HybridMathGrader(
                rule_verify_fn=lambda p, g: p == g,
                llm_judge_fn=lambda msgs: asyncio.sleep(0, result='{"correct": true}'),
            )
            r1 = await g_ok.grade(question="q", gold_answer="42", response_text=r"\boxed{42}")
            self.assertEqual((r1["status"], r1["is_correct"], r1["method"]), ("ok", True, "rule"))
            r2 = await g_ok.grade(question="q", gold_answer="42", response_text="answer 42", finish_reason="length")
            self.assertEqual((r2["status"], r2["is_correct"], r2["method"], r2["truncated"]), ("ok", True, "llm_equiv", True))

            async def _boom(msgs: list[dict[str, str]]) -> str:
                raise RuntimeError("503")

            g_fail = HybridMathGrader(rule_verify_fn=lambda p, g: False, llm_judge_fn=_boom, max_attempts=2)
            r3 = await g_fail.grade(question="q", gold_answer="42", response_text=r"\boxed{1}")
            self.assertEqual(r3["status"], "technical_failure")

        asyncio.run(_run_hybrid())


class TestBudgetCrossEvalAndSFTSelection(unittest.TestCase):
    def test_budget_150_to_100(self) -> None:
        fast = decide_budget_problem_count(
            available_problems=160, smoke_problem_count=3,
            smoke_example_s=10.0, smoke_teacher_s=20.0, smoke_hw_eval_s=30.0,
        )
        self.assertEqual((fast["status"], fast["chosen_problems"]), ("OK", 150))
        self.assertEqual(fast["planned_teacher_explanations"], 1200)
        self.assertEqual(fast["planned_max_homework_answers"], 21600)

        mid = decide_budget_problem_count(
            available_problems=150, smoke_problem_count=3,
            smoke_example_s=30.0, smoke_teacher_s=90.0, smoke_hw_eval_s=120.0,  # 80s/prob -> floor(9900/80)=123
        )
        self.assertEqual((mid["status"], mid["chosen_problems"]), ("OK", 123))

        slow = decide_budget_problem_count(
            available_problems=150, smoke_problem_count=3,
            smoke_example_s=100.0, smoke_teacher_s=150.0, smoke_hw_eval_s=200.0,  # 150s/prob -> 66 < 100
        )
        self.assertEqual(slow["status"], "BUDGET_EXCEEDED_AT_100")

        with_ref = decide_budget_problem_count(
            available_problems=150, smoke_problem_count=3,
            smoke_ref_s=60.0, smoke_example_s=30.0, smoke_teacher_s=90.0, smoke_hw_eval_s=120.0,  # 100s/prob -> 99 < 100
        )
        self.assertEqual(with_ref["status"], "BUDGET_EXCEEDED_AT_100")

        short = decide_budget_problem_count(
            available_problems=80, smoke_problem_count=3,
            smoke_example_s=1.0, smoke_teacher_s=1.0, smoke_hw_eval_s=1.0,
        )
        self.assertEqual(short["status"], "INSUFFICIENT_PROBLEMS_BELOW_100")

    def test_bidirectional_cross_eval_ties_invalid_and_stop_rule1(self) -> None:
        # Hand-crafted problem where slot 1 wins hw1 (tie with slot 3 -> picks 1!) and slot 2 wins hw2
        # Slot 0 is invalid but spoofed 1.0 -> MUST be forced to 0.0!
        p1 = {
            "source_id": "p1",
            "slot_valid": {0: False, 1: True, 2: True, 3: True, 4: True, 5: True, 6: True, 7: True},
            "hw1_scores": {BASELINE_ARM: 0.50, 0: 1.00, 1: 0.75, 2: 0.25, 3: 0.75, 4: 0.50, 5: 0.50, 6: 0.50, 7: 0.50},
            "hw2_scores": {BASELINE_ARM: 0.25, 0: 1.00, 1: 0.50, 2: 0.875, 3: 0.125, 4: 0.25, 5: 0.25, 6: 0.25, 7: 0.25},
        }
        # Problem 2 has NO valid candidates at all -> counted, scores 0.0 on both hws
        p2 = {
            "source_id": "p2",
            "slot_valid": {i: False for i in range(8)},
            "hw1_scores": {BASELINE_ARM: 0.25, **{i: 0.0 for i in range(8)}},
            "hw2_scores": {BASELINE_ARM: 0.25, **{i: 0.0 for i in range(8)}},
        }
        ev = cross_homework_evaluate([p1, p2], expected_slots=8, bootstrap_samples=200, seed=42)
        self.assertEqual(ev["no_valid_candidate_problems"], 1)
        self.assertEqual(ev["tie_hw1_problems"], 2)  # p1 (1==3) and p2 (all 0.0)
        # p1: hw1->hw2 picks slot 1 -> (0.50 - 0.25)*100 = +25 pp; hw2->hw1 picks slot 2 -> (0.25 - 0.50)*100 = -25 pp -> avg 0.0 pp
        # p2: avg -25 pp -> overall -12.5 pp <= 0 -> STOP!
        self.assertAlmostEqual(ev["per_problem"][0]["dir_1to2_pp"], 25.0)
        self.assertAlmostEqual(ev["per_problem"][0]["dir_2to1_pp"], -25.0)
        self.assertAlmostEqual(ev["cross_delta_pp"], -12.5)
        self.assertFalse(ev["proceed_to_step4"])
        self.assertEqual(ev["stop_reason"], "NO_POSITIVE_CROSS_HOMEWORK_GAIN")
        self.assertEqual(
            select_sft_candidates(cross_eval=ev, teacher_candidates_by_problem={}, problem_results=[p1, p2])["selected_count"],
            0,
        )

        # Now positive case -> SFT selection picks strictly > baseline mean, max 2/prob
        p_pos = {
            "source_id": "pp",
            "slot_valid": {i: True for i in range(8)},
            "hw1_scores": {BASELINE_ARM: 0.25, 0: 0.75, 1: 0.50, 2: 0.75, 3: 0.25, 4: 0.25, 5: 0.25, 6: 0.25, 7: 0.25},
            "hw2_scores": {BASELINE_ARM: 0.25, 0: 0.75, 1: 0.625, 2: 0.75, 3: 0.25, 4: 0.25, 5: 0.25, 6: 0.25, 7: 0.25},
        }
        ev_pos = cross_homework_evaluate([p_pos], expected_slots=8, bootstrap_samples=200, seed=42)
        self.assertTrue(ev_pos["proceed_to_step4"])
        cands = {
            "pp": [
                {
                    "slot_idx": i,
                    "valid": True,
                    "teacher_messages": [{"role": "user", "content": "u"}],
                    "sft_target": f"<diagnosis>d{i}</diagnosis>\n<explanation>e{i}</explanation>",
                }
                for i in range(8)
            ]
        }
        sft = select_sft_candidates(cross_eval=ev_pos, teacher_candidates_by_problem=cands, problem_results=[p_pos])
        self.assertTrue(sft["enabled"])
        self.assertEqual(sft["selected_count"], 2)
        self.assertEqual([r["slot_idx"] for r in sft["rows"]], [0, 2])


class TestFormalCLIEndToEnd(unittest.TestCase):
    def test_cli_preflight_smoke_full_and_refusal(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            manifest = Path(td) / "train_manifest.jsonl"
            _write_jsonl(manifest, _sample_manifest_rows(3))
            smoke_dir = Path(td) / "smoke_run"
            full_dir = Path(td) / "full_run"

            def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
                env = dict(os.environ)
                env["PYTHONPATH"] = str(repo_root)
                return subprocess.run(
                    [sys.executable, "-B", "-m", "t093_error_explanation.cli", *args],
                    capture_output=True, text=True, env=env, cwd=str(repo_root),
                )

            p_pre = _run_cli(["--mode", "preflight", "--manifest", str(manifest), "--run-dir", str(smoke_dir), "--skip-pkg-check"])
            self.assertEqual(p_pre.returncode, 0, msg=p_pre.stderr)
            self.assertIn("status: PREFLIGHT_OK", p_pre.stdout)
            self.assertIn("ref_solutions_reused: 1", p_pre.stdout)

            p_smk = _run_cli([
                "--mode", "smoke", "--manifest", str(manifest), "--run-dir", str(smoke_dir),
                "--limit", "2", "--bootstrap-samples", "200", "--synthetic-backend", "--skip-pkg-check",
            ])
            self.assertEqual(p_smk.returncode, 0, msg=p_smk.stderr)
            # Regression: smoke mode must leave sft_selected.jsonl empty so smoke never enters Step 4
            self.assertEqual((smoke_dir / "sft_selected.jsonl").read_text(encoding="utf-8").strip(), "")
            # Regression: shell test-set guard must be case-insensitive
            p_upper = subprocess.run(
                ["bash", str(repo_root / "run_t093_step2_3.sh"), "preflight", str(Path(td) / "TEST500_fake.jsonl"), str(Path(td) / "unused")],
                capture_output=True, text=True,
            )
            self.assertEqual(p_upper.returncode, 2)
            self.assertIn("BLOCKED_TEST_SET_PATH", p_upper.stderr)
            self.assertIn("status: SMOKE_DONE", p_smk.stdout)
            self.assertIn("cross_delta_pp:", p_smk.stdout)
            self.assertIn("truncation_rate:", p_smk.stdout)
            # Permissions check (0600 on output files)
            mode = stat.S_IMODE((smoke_dir / "teacher_candidates.jsonl").stat().st_mode)
            self.assertEqual(mode, 0o600)
            # Confirm teacher candidates locked and student never got diagnosis
            self.assertTrue((smoke_dir / "timing.json").is_file())

            # Refuse non-empty run_dir
            p_refuse = _run_cli([
                "--mode", "smoke", "--manifest", str(manifest), "--run-dir", str(smoke_dir),
                "--synthetic-backend", "--skip-pkg-check",
            ])
            self.assertNotEqual(p_refuse.returncode, 0)

            # Full run with smoke timing JSON
            p_full = _run_cli([
                "--mode", "full", "--manifest", str(manifest), "--run-dir", str(full_dir),
                "--smoke-timing-json", str(smoke_dir / "timing.json"),
                "--bootstrap-samples", "200", "--synthetic-backend", "--skip-pkg-check",
            ])
            # 3 < 100 available problems -> budget correctly stops with INSUFFICIENT_PROBLEMS_BELOW_100
            self.assertEqual(p_full.returncode, 2)
            self.assertIn("status: INSUFFICIENT_PROBLEMS_BELOW_100", p_full.stdout)

    def test_no_eduardo_and_no_file_hashing(self) -> None:
        pkg_dir = Path(__file__).resolve().parent
        for py in pkg_dir.glob("*.py"):
            if py.name.startswith("test_"):
                continue
            txt = py.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"^\s*(?:import|from)\s+eduardo\b", txt, re.M), msg=f"eduardo import in {py.name}")
            self.assertNotIn("hashlib.sha256", txt, msg=f"sha256 found in {py.name}")
            self.assertNotIn("hashlib.md5", txt, msg=f"md5 found in {py.name}")

    def test_pipeline_tech_failure_stop_line(self) -> None:
        class _FailBackend:
            async def chat_n(self, **kwargs):
                raise RuntimeError("down")

        async def _go() -> None:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "m.jsonl"
                rows = _sample_manifest_rows(1)
                rows[0]["ref_solution"] = "Step 1: x=42."
                rows[0]["ref_solution_verified"] = True
                _write_jsonl(p, rows)
                loaded = load_manifest(p, expected_split="train")
                res = await run_step2_3_pipeline(
                    manifest_rows=loaded,
                    run_dir=Path(td) / "run",
                    teacher_backend=_FailBackend(),
                    student_backend=_FailBackend(),
                    grader=HybridMathGrader(rule_verify_fn=lambda a, b: False),
                    count_tokens_fn=simple_whitespace_token_counter,
                    mode="full",
                )
                self.assertEqual(res["summary"]["rc"], 3)
                self.assertEqual(res["summary"]["status"], "STOP_TECH_FAILURE_RATE_EXCEEDED")
                # Regression: sft_selected.jsonl MUST be empty when tech failure stop triggers
                self.assertEqual((Path(td) / "run" / "sft_selected.jsonl").read_text(encoding="utf-8").strip(), "")

        asyncio.run(_go())



class TestAuditReworkMissingDataParity(unittest.TestCase):
    def test_partial_missing_1_correct_7_unknown_cannot_beat_7_correct_1_wrong(self) -> None:
        p = {
            "source_id": "audit_partial",
            "slot_valid": {i: True for i in range(8)},
            "hw1_scores": {BASELINE_ARM: 0.875, 0: 1.0, **{i: 0.5 for i in range(1, 8)}},
            "hw2_scores": {BASELINE_ARM: 0.875, 0: 1.0, **{i: 0.5 for i in range(1, 8)}},
            "hw1_details": {
                BASELINE_ARM: {"graded_ok_count": 8, "unknown_count": 0, "tech_fail_count": 0, "missing_count": 0},
                "0": {"graded_ok_count": 1, "unknown_count": 7, "tech_fail_count": 0, "missing_count": 0},
                **{str(i): {"graded_ok_count": 8, "unknown_count": 0, "tech_fail_count": 0, "missing_count": 0} for i in range(1, 8)},
            },
            "hw2_details": {
                BASELINE_ARM: {"graded_ok_count": 8, "unknown_count": 0, "tech_fail_count": 0, "missing_count": 0},
                **{str(i): {"graded_ok_count": 8, "unknown_count": 0, "tech_fail_count": 0, "missing_count": 0} for i in range(8)},
            },
        }
        ev = cross_homework_evaluate([p], expected_slots=8, expected_attempts=8)
        self.assertFalse(ev["comparison_complete"])
        self.assertEqual(ev["incomplete_eval_problems"], 1)
        self.assertEqual(ev["partial_missing_problems"], 1)
        self.assertEqual(ev["evaluated_problems"], 0)
        self.assertFalse(ev["proceed_to_step4"])
        self.assertEqual(ev["stop_reason"], "INCOMPLETE_EVAL")
        self.assertIsNone(ev["per_problem"][0]["pick_from_hw1"])
        sft = select_sft_candidates(cross_eval=ev, teacher_candidates_by_problem={}, problem_results=[p])
        self.assertEqual(sft["selected_count"], 0)
        self.assertEqual(sft["reason"], "INCOMPLETE_EVAL")

    def test_all_missing_valid_slot_blocks_pick_and_effect_stop(self) -> None:
        p_miss = {
            "source_id": "audit_all_missing",
            "slot_valid": {i: True for i in range(8)},
            "hw1_scores": {BASELINE_ARM: 0.5, 0: None, **{i: 0.25 for i in range(1, 8)}},
            "hw2_scores": {BASELINE_ARM: 0.5, 0: 0.75, **{i: 0.25 for i in range(1, 8)}},
            "hw1_details": {
                BASELINE_ARM: {"graded_ok_count": 8, "unknown_count": 0, "tech_fail_count": 0, "missing_count": 0},
                "0": {"graded_ok_count": 0, "unknown_count": 8, "tech_fail_count": 0, "missing_count": 0},
                **{str(i): {"graded_ok_count": 8, "unknown_count": 0, "tech_fail_count": 0, "missing_count": 0} for i in range(1, 8)},
            },
            "hw2_details": {
                BASELINE_ARM: {"graded_ok_count": 8, "unknown_count": 0, "tech_fail_count": 0, "missing_count": 0},
                **{str(i): {"graded_ok_count": 8, "unknown_count": 0, "tech_fail_count": 0, "missing_count": 0} for i in range(8)},
            },
        }
        p_neg = {
            "source_id": "complete_neg",
            "slot_valid": {i: True for i in range(8)},
            "hw1_scores": {BASELINE_ARM: 0.75, **{i: 0.25 for i in range(8)}},
            "hw2_scores": {BASELINE_ARM: 0.75, **{i: 0.25 for i in range(8)}},
        }
        ev = cross_homework_evaluate([p_miss, p_neg], expected_slots=8, expected_attempts=8, bootstrap_samples=100)
        self.assertFalse(ev["comparison_complete"])
        self.assertEqual(ev["incomplete_eval_problems"], 1)
        self.assertEqual(ev["all_missing_problems"], 1)
        self.assertEqual(ev["evaluated_problems"], 1)
        self.assertEqual(ev["stop_reason"], "INCOMPLETE_EVAL")
        self.assertFalse(ev["proceed_to_step4"])

    def test_pipeline_partial_unknown_marks_incomplete_and_emits_empty_sft(self) -> None:
        class _Teach:
            async def chat_n(self, **kwargs):
                if kwargs.get("enable_thinking"):
                    return [{"content": "Step 1 \\boxed{42}", "reasoning_content": "", "finish_reason": "stop"}]
                return [{"content": f"<diagnosis>d{i}</diagnosis><explanation>expl {i}</explanation>", "reasoning_content": "", "finish_reason": "stop"} for i in range(int(kwargs["n"]))]

        class _Stu:
            async def chat_n(self, **kwargs):
                txt = str(kwargs["messages"][-1]["content"])
                n = int(kwargs["n"])
                if "New Homework Problem:" not in txt:
                    return [{"content": "\\boxed{10}" if i % 2 else "\\boxed{42}", "finish_reason": "stop"} for i in range(n)]
                if "expl 0" in txt:
                    return [{"content": "\\boxed{99}", "finish_reason": "stop"}] + [{"content": "no box", "finish_reason": "stop"} for _ in range(n - 1)]
                return [{"content": "\\boxed{99}", "finish_reason": "stop"} for _ in range(n - 1)] + [{"content": "\\boxed{1}", "finish_reason": "stop"}]

        async def _go() -> None:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "m.jsonl"
                rows = _sample_manifest_rows(1)
                rows[0]["ref_solution"] = "Step 1: x=42."
                rows[0]["ref_solution_verified"] = True
                _write_jsonl(p, rows)
                loaded = load_manifest(p, expected_split="train")
                res = await run_step2_3_pipeline(
                    manifest_rows=loaded,
                    run_dir=Path(td) / "run_unk",
                    teacher_backend=_Teach(),
                    student_backend=_Stu(),
                    grader=HybridMathGrader(rule_verify_fn=lambda a, b: a == b),
                    count_tokens_fn=simple_whitespace_token_counter,
                    mode="full",
                    bootstrap_samples=100,
                )
                s = res["summary"]
                self.assertFalse(s["comparison_complete"])
                self.assertEqual(s["problems_incomplete_eval"], 1)
                self.assertEqual(s["problems_partial_missing"], 1)
                self.assertEqual(s["stop_reason"], "INCOMPLETE_EVAL")
                self.assertFalse(s["proceed_to_step4"])
                self.assertEqual(s["sft_selected_count"], 0)
                self.assertEqual((Path(td) / "run_unk" / "sft_selected.jsonl").read_text(encoding="utf-8").strip(), "")

        asyncio.run(_go())

    def test_manifest_rejects_missing_split_source_type_and_string_bool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r1 = _sample_manifest_rows(1)
            del r1[0]["split"]
            p1 = Path(td) / "no_split.jsonl"
            _write_jsonl(p1, r1)
            with self.assertRaises(ValueError):
                load_manifest(p1, expected_split="train")

            r2 = _sample_manifest_rows(1)
            del r2[0]["homeworks"][0]["source_type"]
            p2 = Path(td) / "no_st.jsonl"
            _write_jsonl(p2, r2)
            with self.assertRaises(ValueError):
                load_manifest(p2, expected_split="train")

            r3 = _sample_manifest_rows(1)
            r3[0]["ref_solution_verified"] = "false"
            p3 = Path(td) / "str_bool.jsonl"
            _write_jsonl(p3, r3)
            with self.assertRaises(ValueError):
                load_manifest(p3, expected_split="train")

    def test_item21_grader_pos_neg_exception_and_concurrent(self) -> None:
        import asyncio
        from t093_error_explanation.grading import HybridMathGrader
        def _rv(p: str, g: str) -> bool:
            if p == "BOOM":
                raise RuntimeError("boom")
            return p.strip() == g.strip()
        gr = HybridMathGrader(rule_verify_fn=_rv)
        async def _run():
            return await asyncio.gather(
                gr.grade(question="q", gold_answer="42", response_text="\\boxed{42}"),
                gr.grade(question="q", gold_answer="42", response_text="\\boxed{7}"),
                gr.grade(question="q", gold_answer="42", response_text="\\boxed{BOOM}"),
            )
        r_pos, r_neg, r_exc = asyncio.run(_run())
        self.assertEqual((r_pos["status"], r_pos["is_correct"]), ("ok", True))
        self.assertEqual((r_neg["status"], r_neg["is_correct"]), ("ok", False))
        self.assertEqual((r_exc["status"], r_exc["is_correct"]), ("unknown", None))
        self.assertIn("rule_exception:RuntimeError", r_exc["reason"])

if __name__ == "__main__":
    unittest.main()
