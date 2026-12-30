"""Unit tests for item 42 old-homework near/far unpicked evaluation."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from t093_error_explanation.cli import _SyntheticStudentBackend, _SyntheticTeacherBackend, _synthetic_rule_verify
from t093_error_explanation.clients import simple_whitespace_token_counter
from t093_error_explanation.grading import HybridMathGrader
from t093_error_explanation.old_hw_unpicked_eval import (
    LOW_FAR_N_NOTE,
    aggregate_old_hw_cells,
    classify_old_hw_cell,
    run_old_hw_unpicked_eval,
)


class TestOldHwUnpickedItem42(unittest.TestCase):
    def test_classification_and_problem_equal_weight_ci(self) -> None:
        self.assertEqual(classify_old_hw_cell({"grade_label": "A", "source_type": "self_built"}), ("near", "near_self_built"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "B", "source_type": "self_built"}), ("near", "near_self_built"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "C", "source_type": "self_built"}), ("far", "far"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "D", "source_type": "self_built"}), ("far", "far"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "E", "source_type": "self_built"}), ("irrelevant", "irrelevant_E"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "", "source_type": "self_built"}), ("unjudged", "unjudged"))
        # Dev 89 original paper forced directly into near_author_paper
        self.assertEqual(classify_old_hw_cell({"grade_label": "C", "source_type": "author_paper", "force_near_author_paper": True}), ("near", "near_author_paper"))

        # Problem equal weight: p1 has 2 homeworks (+20pp and +0pp -> avg +10pp), p2 has 1 homework (+30pp) => mean +20pp (NOT 50/3!)
        agg = aggregate_old_hw_cells(
            split_name="dev",
            hw_records=[
                {"source_id": "p1", "transfer_group": "far", "cell_key": "far", "complete": True, "base_acc": 0.5, "mean8_acc": 0.7},
                {"source_id": "p1", "transfer_group": "far", "cell_key": "far", "complete": True, "base_acc": 0.5, "mean8_acc": 0.5},
                {"source_id": "p2", "transfer_group": "far", "cell_key": "far", "complete": True, "base_acc": 0.5, "mean8_acc": 0.8},
                {"source_id": "p3", "transfer_group": "irrelevant", "cell_key": "irrelevant_E", "complete": False},
                {"source_id": "p4", "transfer_group": "unjudged", "cell_key": "unjudged", "complete": False},
            ],
            bootstrap_samples=100,
        )
        far_row = next(r for r in agg["rows"] if r["cell"] == "far")
        self.assertEqual(far_row["n_problems"], 2)
        self.assertEqual(far_row["n_homeworks"], 3)
        self.assertAlmostEqual(far_row["delta_pp"], 20.0, places=6)
        self.assertEqual(far_row["note"], LOW_FAR_N_NOTE)
        self.assertEqual(agg["excluded_homeworks"]["irrelevant_E"], 1)
        self.assertEqual(agg["excluded_homeworks"]["unjudged"], 1)
        self.assertFalse(agg["proceed_to_step4"])

    def test_end_to_end_unpicked_eval_all_cells(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp) / "old_hw_run"
            rows = [{
                "source_id": "d1", "split": "dev", "source_problem": "ex", "source_answer": "42",
                "ref_solution": "Step 1: 42. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused",
                "homeworks": [
                    {"homework_id": "h_far", "problem": "pf", "answer": "99", "grade_label": "C", "source_type": "self_built"},
                    {"homework_id": "h_near_sb", "problem": "pns", "answer": "99", "grade_label": "A", "source_type": "self_built"},
                    {"homework_id": "h_near_ap", "problem": "pna", "answer": "99", "grade_label": "A", "source_type": "author_paper", "force_near_author_paper": True},
                    {"homework_id": "h_e", "problem": "pe", "answer": "99", "grade_label": "E", "source_type": "self_built"},
                ],
            }]
            res = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=rows, split_name="dev", run_dir=rd,
                teacher_backend=_SyntheticTeacherBackend(), student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter,
                bootstrap_samples=50,
            ))
            self.assertEqual(res["status"], "OLD_HW_UNPICKED_DONE")
            self.assertFalse(res["proceed_to_step4"])
            self.assertEqual(res["excluded_homeworks"]["irrelevant_E"], 1)
            by_cell = {r["cell"]: r for r in res["rows"]}
            self.assertTrue(by_cell["far"]["complete"])
            self.assertTrue(by_cell["near_self_built"]["complete"])
            self.assertTrue(by_cell["near_author_paper"]["complete"])
            self.assertEqual(by_cell["far"]["note"], LOW_FAR_N_NOTE)


if __name__ == "__main__":
    unittest.main()
