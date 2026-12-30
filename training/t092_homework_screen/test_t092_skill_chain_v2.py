"""CPU unit tests for `far-transfer-chain-v2` (`t092_skill_chain_v2.py`, Inbox #35-#36)."""

from __future__ import annotations

import unittest

from t092_homework_screen.t092_core import SecurityBoundaryError
from t092_homework_screen.t092_skill_chain_v2 import (
    SKILL_CHAIN_V2_NAME,
    assert_main_exam_distinct_chains,
    build_chain_feedback,
    build_chain_v2_prompt,
    build_pilot_slots_for_30,
    classify_example_16_band,
    sample_pilot_30_sids,
    select_pilot_winner_and_render_table,
    validate_and_verify_chain_v2_item,
)
from t092_homework_screen.t092_skill_v2 import SKILL_NAME as SKILL_V1_NAME


class TestT092SkillChainV2(unittest.TestCase):
    def test_sampling_slots_and_prompt(self) -> None:
        pool = [f"s{i:03d}" for i in range(50)]
        s1 = sample_pilot_30_sids(pool, exclude_sids={"s000", "s001"}, k=30, seed=42)
        s2 = sample_pilot_30_sids(list(reversed(pool)), exclude_sids={"s000", "s001"}, k=30, seed=42)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 30)
        self.assertNotIn("s000", s1)
        self.assertEqual(classify_example_16_band(our_student_n16_values=[0])["lengths"], ("short", "short"))
        self.assertEqual(classify_example_16_band(our_student_n16_values=[4])["band"], "0-4")
        self.assertEqual(classify_example_16_band(our_student_n16_values=[5])["lengths"], ("short", "long"))
        self.assertEqual(classify_example_16_band(our_student_n16_values=[11])["band"], "5-11")
        self.assertEqual(classify_example_16_band(our_student_n16_values=[12])["lengths"], ("long", "long"))
        self.assertEqual(classify_example_16_band(our_student_n16_values=[16])["band"], "12-16")
        # Paper fallback, missing, and conflict -> 5-11 medium!
        self.assertEqual(classify_example_16_band(paper_public_n16_values=[2])["source"], "paper_public_16")
        self.assertEqual(classify_example_16_band()["band"], "5-11")
        self.assertTrue(classify_example_16_band(our_student_n16_values=[2, 10])["conflict"])
        slots = build_pilot_slots_for_30(s1, example_band_by_sid={s1[0]: classify_example_16_band(our_student_n16_values=[14])})
        self.assertEqual(len(slots["v1_slots"]), 180)
        self.assertEqual(len(slots["v2_slots"]), 180)
        self.assertEqual(slots["v2_slots"][0]["length"], "long")
        p = build_chain_v2_prompt(example="ex", example_solution="ex sol", route="new_task", length="long")
        self.assertIn("LENGTH for this chain: long", p)
        self.assertIn("ROUTE for this chain: new_task", p)
        self.assertIn("[FEEDBACK] none", p)

    def test_same_chain_dedup_and_main_exam_constraint(self) -> None:
        ex = "A store sells apples for 2 dollars each and oranges for 3 dollars each."
        same_prob = "A baker packs loaves in small boxes of 4 and large boxes of 6 to reach 30 total."
        # Same chain_id sibling MUST NOT be rejected as duplicate!
        ok_sib = validate_and_verify_chain_v2_item(
            source_id="t1", chain_id="c1", route="new_task", depth=2, round_idx=1,
            problem=same_prob, answer="5", where_copying_fails="step 1 fails",
            example_problem=ex, example_solution="Step 1: Let x be apples. Step 2: Solve.",
            independent_solver_solution="Step 1: Set 4a+6b=30. Step 2: Solve. Final answer: \\boxed{5}.",
            exclude_sids=set(),
            existing_items=[{"chain_id": "c1", "problem": same_prob}],
            verify_fn=lambda s, g: f"\\boxed{{{g}}}" in s,
            require_math_verify=False,
        )
        self.assertEqual(ok_sib["status"], "verified_ready_for_judge")
        self.assertEqual(set(ok_sib["judge_input_blinded"].keys()), {"example", "example_solution", "homework", "homework_solution"})

        # Different chain_id duplicate MUST be rejected!
        dup_cross = validate_and_verify_chain_v2_item(
            source_id="t1", chain_id="c2", route="reverse_or_represent", depth=1, round_idx=1,
            problem=same_prob, answer="5", where_copying_fails="step 1 fails",
            example_problem=ex, example_solution="Step 1: Let x be apples. Step 2: Solve.",
            independent_solver_solution="Step 1: Set 4a+6b=30. Step 2: Solve. Final answer: \\boxed{5}.",
            exclude_sids=set(),
            existing_items=[{"chain_id": "c1", "problem": same_prob}],
            verify_fn=lambda s, g: True,
            require_math_verify=False,
        )
        self.assertEqual(dup_cross["status"], "rejected_duplicate_cross_chain_or_existing")

        # Main-exam 2 cannot share chain_id!
        with self.assertRaises(SecurityBoundaryError):
            assert_main_exam_distinct_chains([{"chain_id": "c1"}, {"chain_id": "c1"}])
        assert_main_exam_distinct_chains([{"chain_id": "c1"}, {"chain_id": "c2"}])

    def test_feedback_and_pilot_comparison_table(self) -> None:
        self.assertIn("CHAIN INVALID", build_chain_feedback([{"depth": 1, "n_correct_8": 3}, {"depth": 2, "n_correct_8": 5}]))
        self.assertIn("SHORTER chain", build_chain_feedback([{"depth": 1, "n_correct_8": 1}, {"depth": 2, "n_correct_8": 0}]))
        self.assertIn("Extend", build_chain_feedback([{"depth": 1, "n_correct_8": 8}, {"depth": 2, "n_correct_8": 7}]))

        sids = [f"t{i:02d}" for i in range(30)]
        # Stop when both < 10/30
        res_stop = select_pilot_winner_and_render_table(pilot_sids=sids, v1_items=[], v2_items=[])
        self.assertEqual(res_stop["summary"]["winner"], "stop_both_below_10")
        self.assertIn("无可比", res_stop["markdown"])

        # v2 wins (12/30 vs 10/30) and computes inversion rate cleanly
        v1_it = []
        for s in sids[:10]:
            for n8 in (7, 4, 1):
                v1_it.append({"source_id": s, "generated": True, "answer_verified": True, "sent_to_judge": True, "judge_label": "C", "n_correct_8": n8})
        v2_it = []
        for s in sids[:12]:
            v2_it.extend([
                {"source_id": s, "chain_id": f"c_{s}", "depth": 1, "generated": True, "answer_verified": True, "sent_to_judge": True, "judge_label": "C", "n_correct_8": 7},
                {"source_id": s, "chain_id": f"c_{s}", "depth": 2, "generated": True, "answer_verified": True, "sent_to_judge": True, "judge_label": "C", "n_correct_8": 1},
                {"source_id": s, "chain_id": f"c_{s}", "depth": 3, "generated": True, "answer_verified": True, "sent_to_judge": True, "judge_label": "D", "n_correct_8": 2},  # inversion 2->3!
                {"source_id": s, "chain_id": f"c2_{s}", "depth": 1, "generated": True, "answer_verified": True, "sent_to_judge": True, "judge_label": "C", "n_correct_8": 4},  # medium tier
            ])
        res_win = select_pilot_winner_and_render_table(pilot_sids=sids, v1_items=v1_it, v2_items=v2_it)
        self.assertEqual(res_win["summary"]["winner"], SKILL_CHAIN_V2_NAME)
        self.assertEqual(res_win["summary"]["v2_inv_total_num"], 12)
        self.assertEqual(res_win["summary"]["v2_inv_total_den"], 24)
        self.assertIn("12/24", res_win["markdown"])
        self.assertNotIn(SKILL_V1_NAME, res_win["summary"]["winner"])


if __name__ == "__main__":
    unittest.main()
