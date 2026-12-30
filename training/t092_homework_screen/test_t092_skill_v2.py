"""CPU unit tests for `math-transfer-key-step-v1` (`t092_skill_v2.py`, Inbox #33-#34)."""

from __future__ import annotations

import json
import unittest

from t092_homework_screen.t092_core import SecurityBoundaryError
from t092_homework_screen.t092_skill_v2 import (
    SKILL_NAME,
    bucket_from_8_tries,
    build_blinded_judge_input,
    build_independent_solve_prompt,
    build_skill_v2_prompt,
    parse_skill_v2_output,
    plan_next_missing_tier_jobs,
    summarize_table1_skill_v2_metrics,
    validate_and_verify_skill_v2_draft,
)


class TestT092SkillV2(unittest.TestCase):
    def test_bucket_from_8_tries_and_prompt_blinding(self) -> None:
        self.assertEqual(bucket_from_8_tries(8), "easy")
        self.assertEqual(bucket_from_8_tries(6), "easy")
        self.assertEqual(bucket_from_8_tries(5), "medium")
        self.assertEqual(bucket_from_8_tries(3), "medium")
        self.assertEqual(bucket_from_8_tries(2), "hard")
        self.assertEqual(bucket_from_8_tries(0), "hard")
        with self.assertRaises(ValueError):
            bucket_from_8_tries(9)

        p = build_skill_v2_prompt(
            example="Find x if 2x + 3 = 7.",
            example_solution="Subtract 3 to get 2x = 4, then divide by 2 to get x = 2.",
            target_difficulty="easy",
            previous_items=[{"problem": "Old hw text", "status": "rejected", "reject_reason": "number swap", "n_correct_8": 7}],
        )
        self.assertIn("TARGET DIFFICULTY: easy", p)
        self.assertIn("solved=7/8 (easy)", p)
        self.assertIn("[PREVIOUS PROBLEMS]", p)

        # Independent solve prompt sees ONLY problem text
        sp = build_independent_solve_prompt("A unique problem statement.")
        self.assertIn("A unique problem statement.", sp)
        self.assertNotIn("easy", sp)
        self.assertNotIn("where_copying_fails", sp)

        # Blinded judge input has ONLY the 4 allowed keys
        ji = build_blinded_judge_input(
            example="ex", example_solution="ex_sol", homework="hw", verified_homework_solution="hw_sol"
        )
        self.assertEqual(set(ji.keys()), {"example", "example_solution", "homework", "homework_solution"})

    def test_validate_and_verify_draft_and_table1_metrics(self) -> None:
        raw_ok = "Thinking...\n" + json.dumps({
            "status": "ok",
            "core_concept": "linear equation inverse",
            "example_key_steps": ["step 1", "step 2"],
            "changed_step": "reverse given and unknown",
            "where_copying_fails": "cannot plug in directly without introducing ratio",
            "problem": "A chemist mixes three distinct solutions and reverses the final ratio condition to find the initial volume x.",
            "solution": "Set up ratio and solve.",
            "answer": "12",
            "reason": "clean",
        })
        self.assertIsNotNone(parse_skill_v2_output(raw_ok))
        good_sol = "Step 1: Set up the mass balance equation carefully. Step 2: Solve for x. Final answer: \\boxed{12}."
        res = validate_and_verify_skill_v2_draft(
            source_id="t1",
            target_difficulty="medium",
            round_idx=1,
            raw_draft=raw_ok,
            example_problem="Find x if 2x + 3 = 7.",
            example_solution="Step 1: Subtract 3. Step 2: Divide by 2. Final answer: \\boxed{2}.",
            independent_solver_solution=good_sol,
            exclude_sids={"dev1"},
            forbidden_hw_texts=["Old dev homework problem statement."],
            verify_fn=lambda s, g: f"\\boxed{{{g}}}" in s,
            require_math_verify=False,
        )
        self.assertEqual(res["status"], "verified_ready_for_judge")
        self.assertEqual(res["skill_name"], SKILL_NAME)
        self.assertEqual(res["difficulty"], "unmeasured")
        self.assertEqual(set(res["judge_input_blinded"].keys()), {"example", "example_solution", "homework", "homework_solution"})

        # Excluded dev source_id rejected!
        with self.assertRaises(SecurityBoundaryError):
            validate_and_verify_skill_v2_draft(
                source_id="dev1", target_difficulty="easy", round_idx=1, raw_draft=raw_ok,
                example_problem="ex", example_solution="ex sol", independent_solver_solution=good_sol,
                exclude_sids={"dev1"}, require_math_verify=False,
            )

        # Duplicate of forbidden main-exam/dev homework rejected!
        dup = validate_and_verify_skill_v2_draft(
            source_id="t1", target_difficulty="hard", round_idx=1, raw_draft=raw_ok,
            example_problem="ex", example_solution="ex sol", independent_solver_solution=good_sol,
            exclude_sids=set(),
            forbidden_hw_texts=["A chemist mixes three distinct solutions and reverses the final ratio condition to find the initial volume x."],
            verify_fn=lambda s, g: True,
            require_math_verify=False,
        )
        self.assertEqual(dup["status"], "rejected_duplicate_existing_or_dev_or_main_exam")

        # Planner: 2 candidates per missing tier, prioritized order, max 3 rounds
        jobs = plan_next_missing_tier_jobs(
            problem_tier_counts={"t1": {"easy": 1, "medium": 0, "hard": 0}},
            round_idx=1,
            priority_sids=["t1"],
        )
        self.assertEqual(len(jobs), 4)
        self.assertEqual([j["target_difficulty"] for j in jobs], ["medium", "medium", "hard", "hard"])
        with self.assertRaises(ValueError):
            plan_next_missing_tier_jobs(problem_tier_counts={"t1": {}}, round_idx=4)

        # Table 1 metrics: untargeted items MUST NOT enter target_measured_match_den!
        m = summarize_table1_skill_v2_metrics([
            {"status": "kept", "answer_checked": True, "answer_verified": True, "judge_label": "C", "target_difficulty": "easy", "measured_difficulty": "easy"},
            {"status": "kept", "answer_checked": True, "answer_verified": True, "judge_label": "D", "target_difficulty": "hard", "measured_difficulty": "medium"},
            {"status": "rejected", "answer_checked": True, "answer_verified": True, "judge_label": "A", "target_difficulty": "", "measured_difficulty": "easy"},
            {"status": "unverified", "answer_checked": True, "answer_verified": False},
        ])
        self.assertEqual((m["answer_verified_num"], m["answer_verified_den"]), (3, 4))
        self.assertEqual((m["ab_reject_num"], m["ab_reject_den"]), (1, 3))
        self.assertEqual((m["target_measured_match_num"], m["target_measured_match_den"]), (1, 2))


if __name__ == "__main__":
    unittest.main()
