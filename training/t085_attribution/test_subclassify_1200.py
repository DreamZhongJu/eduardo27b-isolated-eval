"""Unit tests for T-085 8,037-turn sub-classification script (补审第二节)."""
from __future__ import annotations

import unittest
from typing import Any

from training.t085_attribution.subclassify_1200_anomalies import run_subclassify_1200


class TestSubclassify1200Anomalies(unittest.TestCase):
    def test_clean_format_only_and_after_close_think_routes_clean(self) -> None:
        # Format-only mismatch (lone [Phase] marker stripped) + <think> AFTER first </think> (no leak)
        dlgs: dict[str, list[dict[str, Any]]] = {
            "A7": [
                {
                    "source_id": "p1",
                    "dialogue_idx": 0,
                    "assume_thinking": True,
                    "messages": [
                        {"role": "user", "content": "student q1"},
                        {
                            "role": "assistant",
                            "content": "private reasoning\n</think>\nGood step! <think>extra</think> Try x=2.",
                        },
                        {"role": "user", "content": "student q2"},
                        {
                            "role": "assistant",
                            "content": "private reasoning 2\n</think>\n[Phase]\nNice work!<end_of_conversation>",
                        },
                    ],
                }
            ],
            "Eduardo": [
                {
                    "source_id": "p1",
                    "dialogue_idx": 0,
                    "assume_thinking": True,
                    "messages": [
                        {"role": "user", "content": "s1"},
                        {"role": "assistant", "content": "t1\n</think>\nTry factoring."},
                    ],
                }
            ],
            "Echo": [
                {
                    "source_id": "p1",
                    "dialogue_idx": 0,
                    "messages": [  # assume_thinking intentionally missing (like real ECHO.jsonl)
                        {"role": "user", "content": "s1"},
                        {"role": "assistant", "content": "t1\n</think>\nAnswer is 4."},
                    ],
                }
            ],
        }
        res = run_subclassify_1200(dialogues_by_arm=dlgs, expected_dialogues_per_arm=1)
        self.assertTrue(res["clean_by_supplemental_rule"], res)
        self.assertEqual(res["routing"], "CLEAN_KEEP_V5_CLEANING_REGISTER_AND_BUILD_V6")
        self.assertEqual(res["item1_open_think_breakdown"]["A7"]["counts"]["nonfinal_seen"]["after_first_close_reclosed"], 1)
        self.assertEqual(res["totals"]["mismatch_format_only"], 1)
        self.assertEqual(res["totals"]["mismatch_substantive_removed"], 0)
        self.assertEqual(res["totals"]["tb_internal_mismatch"], 0)
        self.assertEqual(res["item4_dedup_and_assume_thinking"]["assume_thinking_audit"]["Echo"]["missing"], 1)
        self.assertEqual(res["item4_dedup_and_assume_thinking"]["assume_thinking_audit"]["A7"]["present_true"], 1)

    def test_nested_think_before_outer_close_does_not_false_positive(self) -> None:
        # <think>inner</think> nested inside outer thinking with a second </think> -> outer </think> strips ALL thinking!
        dlgs: dict[str, list[dict[str, Any]]] = {
            "A7": [
                {
                    "source_id": "p1",
                    "dialogue_idx": 0,
                    "assume_thinking": True,
                    "messages": [
                        {"role": "user", "content": "s1"},
                        {
                            "role": "assistant",
                            "content": "outer thought <think>nested</think> more thought </think>\nGood job!",
                        },
                        {"role": "user", "content": "s2"},
                        {
                            "role": "assistant",
                            "content": "thought</think>\nCheck step 2.<think>trailing unclosed",
                        },
                    ],
                }
            ],
            "Eduardo": [],
            "Echo": [],
        }
        res = run_subclassify_1200(dialogues_by_arm=dlgs, expected_dialogues_per_arm=1)
        self.assertTrue(res["clean_by_supplemental_rule"], res)
        self.assertEqual(res["totals"]["final_unseen_structural_think_leaks"], 0)
        self.assertEqual(res["totals"]["nonfinal_seen_structural_think_leaks"], 0)
        self.assertEqual(
            res["item1_open_think_breakdown"]["A7"]["counts"]["nonfinal_seen"]["before_first_close_with_pre_text"], 1
        )
        self.assertEqual(
            res["item1_open_think_breakdown"]["A7"]["counts"]["final_unseen"]["after_first_close_unclosed"], 1
        )
        details = res["item1_open_think_breakdown"]["A7"]["abnormal_details_no_text"]
        self.assertEqual(len(details), 2)
        self.assertTrue(all(not d["structural_think_leak"] for d in details))

    def test_catches_final_turn_think_leak_and_routes_dual_review(self) -> None:
        # <think> BEFORE first </think> with pre-text on FINAL unseen teacher turn -> thinking leaks!
        dlgs: dict[str, list[dict[str, Any]]] = {
            "A7": [
                {
                    "source_id": "p1",
                    "dialogue_idx": 0,
                    "assume_thinking": True,
                    "messages": [
                        {"role": "user", "content": "s1"},
                        {
                            "role": "assistant",
                            "content": "LEAKED_PRIVATE_THOUGHT <think>nested</think> Final reply.",
                        },
                    ],
                }
            ],
            "Eduardo": [],
            "Echo": [],
        }
        res = run_subclassify_1200(dialogues_by_arm=dlgs, expected_dialogues_per_arm=1)
        self.assertFalse(res["clean_by_supplemental_rule"])
        self.assertEqual(res["routing"], "STOP_RETURN_TO_DUAL_REVIEW_FINAL_TURN_THINK_LEAK")
        self.assertEqual(res["totals"]["final_unseen_structural_think_leaks"], 1)
        self.assertEqual(
            res["item1_open_think_breakdown"]["A7"]["counts"]["final_unseen"]["before_first_close_with_pre_text"], 1
        )
        self.assertTrue(res["item1_open_think_breakdown"]["A7"]["abnormal_details_no_text"][0]["structural_think_leak"])

    def test_catches_nonfinal_substantive_removal_and_routes_owner(self) -> None:
        # Closed <cs_bsp_memory>with substantive text</cs_bsp_memory> removed on non-final turn
        dlgs: dict[str, list[dict[str, Any]]] = {
            "A7": [
                {
                    "source_id": "p1",
                    "dialogue_idx": 0,
                    "assume_thinking": True,
                    "messages": [
                        {"role": "user", "content": "s1"},
                        {
                            "role": "assistant",
                            "content": "plan</think>Try factoring. <cs_bsp_memory>Secret step info</cs_bsp_memory>",
                        },
                        {"role": "user", "content": "s2"},
                    ],
                }
            ],
            "Eduardo": [],
            "Echo": [],
        }
        res = run_subclassify_1200(dialogues_by_arm=dlgs, expected_dialogues_per_arm=1)
        self.assertFalse(res["clean_by_supplemental_rule"])
        self.assertEqual(res["routing"], "STOP_ESCALATE_TO_OWNER_NONFINAL_LEAK_OR_SUBSTANTIVE_DIFF")
        self.assertEqual(res["totals"]["mismatch_substantive_removed"], 1)
        self.assertEqual(res["item2_mismatch_breakdown"]["A7"]["counts"]["nonfinal_seen"]["removed_closed_memory_block"], 1)


if __name__ == "__main__":
    unittest.main()
