"""Unit tests for t065_audit_records."""

from __future__ import annotations

import unittest

from training.t065_explainer_rl.t065_audit_records import (
    audit_dialogue_transcripts,
    audit_smoke_posttest,
    audit_t063_explanations,
    audit_t064_posttest,
)


class TestAuditRecords(unittest.TestCase):
    def test_audit_smoke_posttest(self):
        rows = [
            {
                "source_id": "p1",
                "slot_idx": 0,
                "arm": "EX-1",
                "is_valid": True,
                "student_calls": 24,
                "self_outcomes": [[1] * 8, [0] * 8],
                "self_valid_counts": [8, 8],
                "author": {"outcomes": [1] * 8},
                "author_valid_count": 8,
                "reward": 2.0 / 3.0,
            }
        ]
        res = audit_smoke_posttest(rows)
        self.assertEqual(res["by_variant_count"]["3"]["min_calls"], 24)
        self.assertTrue(res["by_variant_count"]["3"]["all_match_expected"])
        self.assertEqual(res["min_valid_per_variant"], 8)
        self.assertEqual(res["duplicate_seed_count"], 0)
        self.assertAlmostEqual(res["reward_hand_calc_max_abs_diff"], 0.0, places=9)

    def test_audit_t063_t064_and_dialogue(self):
        exp = [{"slots": [{"visible": "t1 t2\n</think>\n\nv1 v2 v3"}, {"visible": "clean only"}]}]
        r63 = audit_t063_explanations(exp, count_tokens=lambda s: len(s.split()))
        self.assertEqual(r63["total_slots"], 2)
        self.assertEqual(r63["visible_has_close_think_count"], 1)
        self.assertAlmostEqual(r63["visible_has_close_think_ratio"], 0.5)
        self.assertEqual(r63["split_think_tokens_median"], 2.0)

        pt64 = [
            {"arm": "EX-1", "context_messages": [{"role": "assistant", "content": "a</think>b"}]},
            {"arm": "SFT", "context_messages": [{"role": "assistant", "content": "a</think>b"}]},
        ]
        r64 = audit_t064_posttest(pt64)
        self.assertEqual(r64["total_ex_contexts"], 1)
        self.assertEqual(r64["has_close_think_count"], 1)

        dlg = [{"dialogue": [{"role": "assistant", "content": "hi"}, {"role": "assistant", "content": "x</think>y"}]}]
        rd = audit_dialogue_transcripts(dlg)
        self.assertEqual(rd["raw_teacher_turns"], 2)
        self.assertEqual(rd["raw_has_think_tag_turns"], 1)


if __name__ == "__main__":
    unittest.main()
