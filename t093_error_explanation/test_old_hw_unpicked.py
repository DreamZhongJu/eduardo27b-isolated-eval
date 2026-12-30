"""Unit & real-CLI tests for items 42 & 51 old-homework near/far unpicked evaluation."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from t093_error_explanation.cli import _SyntheticStudentBackend, _SyntheticTeacherBackend, _synthetic_rule_verify
from t093_error_explanation.clients import simple_whitespace_token_counter
from t093_error_explanation.grading import HybridMathGrader
from t093_error_explanation.old_hw_cli import load_j001_old_hw_rows
from t093_error_explanation.old_hw_unpicked_eval import (
    LOW_FAR_N_NOTE,
    classify_old_hw_cell,
    run_old_hw_unpicked_eval,
)


class _ShortStudent:
    async def chat_n(self, *, n=8, **kwargs):
        return [{"content": "\\boxed{99}", "finish_reason": "stop"}] * max(0, int(n) - 1)


class TestOldHwUnpickedItems42And51(unittest.TestCase):
    def test_classification_prefilter_split_and_strict_loader(self) -> None:
        self.assertEqual(classify_old_hw_cell({"grade_label": "A", "source_type": "self_built"}), ("near", "near_self_built"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "A", "source_type": "self_built", "prefilter_hit": True}), ("near_prefilter", "near_self_prefilter"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "PREFILTER_AB", "source_type": "self_built"}), ("near_prefilter", "near_self_prefilter"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "C", "source_type": "self_built"}), ("far", "far"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "E", "source_type": "self_built"}), ("irrelevant", "irrelevant_E"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "C", "source_type": "author_paper", "force_near_author_paper": True}), ("near", "near_author_paper"))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            bad = td / "bad.jsonl"
            bad.write_text(json.dumps({"source_id": "s1", "example": "e", "example_answer": "1", "homework": "h", "homework_answer": "2"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_j001_old_hw_rows(bad, split_name="dev")

            dup = td / "dup.jsonl"
            row = {"source_id": "s1", "variant_id": "v1", "example": "e", "example_answer": "1", "homework": "h", "homework_answer": "2"}
            dup.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_j001_old_hw_rows(dup, split_name="dev")

    def test_incomplete_returns_rc4_and_never_done(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp) / "inc_run"
            rows = [{
                "source_id": "d1", "split": "dev", "source_problem": "ex", "source_answer": "42",
                "ref_solution": "Step 1: 42. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused",
                "homeworks": [{"homework_id": "h1", "problem": "pf", "answer": "99", "grade_label": "C", "source_type": "self_built"}],
            }]
            res = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=rows, split_name="dev", run_dir=rd,
                teacher_backend=_SyntheticTeacherBackend(), student_backend=_ShortStudent(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter, bootstrap_samples=50,
            ))
            self.assertEqual(res["status"], "OLD_HW_UNPICKED_INCOMPLETE")
            self.assertEqual(res["rc"], 4)
            far_row = next(r for r in res["rows"] if r["cell"] == "far")
            self.assertFalse(far_row["complete"])
            self.assertIsNone(far_row["delta_pp"])

    def test_real_cli_end_to_end_and_cross_file_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            f1, f2 = td / "dev_author.jsonl", td / "dev_self.jsonl"
            f1.write_text(json.dumps({
                "source_id": "d1", "pair_id": "ap1",
                "example": "ex", "example_answer": "42", "example_solution": "Step 1: 42. \\boxed{42}",
                "homework": "hw_ap", "homework_answer": "99", "homework_solution": "sol",
            }) + "\n", encoding="utf-8")
            f2.write_text(json.dumps({
                "source_id": "d1", "variant_id": "sb_far", "grade_label": "C", "origin": "self_generated",
                "example": "ex", "example_answer": "42", "example_solution": "Step 1: 42. \\boxed{42}",
                "homework": "hw_far", "homework_answer": "99", "homework_solution": "sol",
            }) + "\n" + json.dumps({
                "source_id": "d1", "variant_id": "sb_pre", "prefilter_hit": True, "origin": "self_generated",
                "example": "ex", "example_answer": "42", "example_solution": "Step 1: 42. \\boxed{42}",
                "homework": "hw_pre", "homework_answer": "99", "homework_solution": "sol",
            }) + "\n", encoding="utf-8")

            p_bad = subprocess.run(
                [sys.executable, "-B", "-m", "t093_error_explanation.old_hw_cli", "--records", str(f1), "--split", "dev", "--run-dir", str(td / "r_bad"), "--teacher-url", "http://127.0.0.1:1/v1", "--student-url", "http://127.0.0.1:2/v1", "--judge-url", "http://127.0.0.1:3/v1"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_bad.returncode, 0)
            self.assertIn("tokenizer-path", p_bad.stderr)

            r1_dir, r2_dir = td / "r1", td / "r2"
            p1 = subprocess.run(
                [sys.executable, "-B", "-m", "t093_error_explanation.old_hw_cli", "--records", str(f1), "--split", "dev", "--force-near-author-paper", "--run-dir", str(r1_dir), "--synthetic-backend", "--bootstrap-samples", "50"],
                capture_output=True, text=True,
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stderr)
            self.assertIn("status: OLD_HW_UNPICKED_DONE", p1.stdout)
            self.assertIn("row_near_author_paper:", p1.stdout)

            p2 = subprocess.run(
                [sys.executable, "-B", "-m", "t093_error_explanation.old_hw_cli", "--records", str(f2), "--split", "dev", "--reuse-example-teacher-dir", str(r1_dir), "--run-dir", str(r2_dir), "--synthetic-backend", "--bootstrap-samples", "50"],
                capture_output=True, text=True,
            )
            self.assertEqual(p2.returncode, 0, msg=p2.stderr)
            self.assertIn("problems_reused_from_cache: 1", p2.stdout)
            s2 = json.loads((r2_dir / "summary.json").read_text(encoding="utf-8"))
            by_c = {r["cell"]: r for r in s2["rows"]}
            self.assertTrue(by_c["far"]["complete"])
            self.assertEqual(by_c["far"]["note"], LOW_FAR_N_NOTE)
            self.assertTrue(by_c["near_self_prefilter"]["complete"])
            self.assertEqual(by_c["near_self_built"]["n_problems"], 0)


    def test_item51_cached_skip_and_unverified_ref_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # #2: unverified example_solution without key/flag must NOT be marked verified
            f_unv = td / "unv.jsonl"
            f_unv.write_text(json.dumps({"source_id": "u1", "variant_id": "v1", "example": "e", "example_answer": "1", "example_solution": "unverified", "homework": "h", "homework_answer": "2"}) + "\n", encoding="utf-8")
            rows_u = load_j001_old_hw_rows(f_unv, split_name="dev")
            self.assertFalse(rows_u[0]["ref_solution_verified"])
            # With explicit example_solution_key -> verified True
            f_ver = td / "ver.jsonl"
            f_ver.write_text(json.dumps({"source_id": "u1", "variant_id": "v1", "example": "e", "example_answer": "1", "example_solution": "verified", "example_solution_key": "k1", "homework": "h", "homework_answer": "2"}) + "\n", encoding="utf-8")
            rows_v = load_j001_old_hw_rows(f_ver, split_name="dev")
            self.assertTrue(rows_v[0]["ref_solution_verified"])
            # #1: cached all_correct_16 with NO teacher_candidates must still reuse cache (0 student calls!)
            cache_d = td / "cache"
            cache_d.mkdir()
            (cache_d / "summary.json").write_text(json.dumps({"split": "dev"}), encoding="utf-8")
            (cache_d / "ref_solutions.jsonl").write_text(json.dumps({"source_id": "d1", "verified": True, "ref_solution_visible": "Step 1: 42."}) + "\n", encoding="utf-8")
            (cache_d / "example_attempts.jsonl").write_text(json.dumps({"source_id": "d1", "selection": {"all_correct": True, "has_usable_wrong": False, "incomplete_or_failed": False}, "selected_attempts": []}) + "\n", encoding="utf-8")
            (cache_d / "teacher_candidates.jsonl").write_text("", encoding="utf-8")
            res = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=[{"source_id": "d1", "split": "dev", "source_problem": "ex", "source_answer": "42", "homeworks": [{"homework_id": "h1", "problem": "p", "answer": "99", "grade_label": "C", "source_type": "self_built"}]}],
                split_name="dev", run_dir=td / "r_re", reuse_example_teacher_dir=cache_d,
                teacher_backend=_SyntheticTeacherBackend(), student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter, bootstrap_samples=50,
            ))
            self.assertEqual(res["total_calls"], 0)
            self.assertEqual(res["problems_reused_from_cache"], 1)
            self.assertEqual(res["problems_all_correct_16"], 1)

if __name__ == "__main__":
    unittest.main()
