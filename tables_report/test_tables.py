"""Full disk-to-summary synthetic rebuild test for J-002 item 17 (Tables 2-10)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tables_report.build_tables import build_all_tables, build_table10_gate

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestTablesReportItem17(unittest.TestCase):
    def test_disk_to_summary_rebuild_and_privacy(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            manifest = td / "train.jsonl"
            run_dir = td / "s23_out"
            rows = [
                {
                    "source_id": f"SECRET_SID_{i}",
                    "split": "train",
                    "source_problem": f"SECRET_EX_PROBLEM_{i}",
                    "source_answer": "42",
                    "ref_solution": "Step 1: solve. \\boxed{42}" if i == 0 else None,
                    "ref_solution_verified": i == 0,
                    "ref_solution_source": "t065_reused" if i == 0 else "missing",
                    "homeworks": [
                        {"homework_id": f"HW_ID_{i}_A", "problem": f"SECRET_HW_A_{i}", "answer": "99", "grade_label": "C", "source_type": "self_built", "difficulty": "easy"},
                        {"homework_id": f"HW_ID_{i}_B", "problem": f"SECRET_HW_B_{i}", "answer": "99", "grade_label": "D", "source_type": "self_built", "difficulty": "hard"},
                    ],
                }
                for i in range(3)
            ]
            manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
            r = subprocess.run(
                [sys.executable, "-B", "-m", "t093_error_explanation.cli", "--mode", "full", "--manifest", str(manifest), "--run-dir", str(run_dir), "--bootstrap-samples", "200", "--synthetic-backend", "--skip-pkg-check"],
                capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
            )
            self.assertEqual(r.returncode, 0, msg=r.stderr)

            # Verify ALL item-17 per-record fields persisted on disk!
            ex_rows = [json.loads(x) for x in (run_dir / "example_attempts.jsonl").read_text().splitlines() if x.strip()]
            self.assertEqual(len(ex_rows[0]["attempts"]), 16)
            self.assertIn("finish_reason", ex_rows[0]["attempts"][0])
            t_rows = [json.loads(x) for x in (run_dir / "teacher_candidates.jsonl").read_text().splitlines() if x.strip()]
            self.assertIn("raw_content", t_rows[0])
            self.assertIn("explanation_tokens", t_rows[0])
            self.assertIn("reasons", t_rows[0])
            hw_rows = [json.loads(x) for x in (run_dir / "homework_eval.jsonl").read_text().splitlines() if x.strip()]
            self.assertEqual(hw_rows[0]["homework_meta"]["hw1"]["grade_label"], "C")
            self.assertEqual(hw_rows[0]["homework_meta"]["hw1"]["difficulty"], "easy")
            self.assertEqual(len(hw_rows[0]["detail"]["hw1"]["standard_solution"]["attempts"]), 8)
            self.assertEqual(len(hw_rows[0]["detail"]["hw1"]["1"]["attempts"]), 8)

            # Synthetic local Qwen4 Table 7 & Table 8 records
            t7_p = td / "q4_t7.jsonl"
            t8_p = td / "q4_t8.jsonl"
            t7_p.write_text("\n".join(json.dumps({"source_id": f"SECRET_SID_{i}", "error_category": "CALC_ERROR", "addressed_error": i % 2 == 0}) for i in range(3)) + "\n", encoding="utf-8")
            t8_p.write_text(json.dumps({"source_id": "SECRET_SID_0", "reason": "TOO_VERBOSE"}) + "\n", encoding="utf-8")

            bundle, md = build_all_tables(run_dir, qwen4_table7_jsonl=t7_p, qwen4_table8_jsonl=t8_p, bootstrap_samples=200)
            self.assertIn("题少，只看方向", md)
            self.assertEqual(bundle["table2"]["problems_evaluated"], 3)
            self.assertIsNotNone(bundle["table2"]["rows"][2]["ci95_pp"][0])
            self.assertIsNotNone(bundle["table2"]["rows"][2]["ci95_pp"][1])
            s_json = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(bundle["table2"]["rows"][2]["delta_pp"], s_json["cross_delta_pp"], places=6)
            self.assertEqual(bundle["table5"]["n"], 3)
            self.assertIsNotNone(bundle["table5"]["mean_spread_pp"])
            self.assertEqual(sum(r["n"] for r in bundle["table7"]["rows"]), 3)
            self.assertEqual(bundle["table8"]["counts"]["讲太多"], 1)
            self.assertTrue(bundle["table10"]["enabled"])
            # STRICT privacy: NO source_id, homework_id, or raw text anywhere in outputs!
            blob = md + json.dumps(bundle, ensure_ascii=False)
            for forbidden in ("SECRET_SID_", "HW_ID_", "SECRET_EX_PROBLEM_", "SECRET_HW_A_"):
                self.assertNotIn(forbidden, blob)
            # Table 10 gate MUST block when cross_delta_pp <= 0
            t10_off = build_table10_gate({"comparison_complete": True, "cross_delta_pp": 0.0}, bundle["table2"])
            self.assertFalse(t10_off["enabled"])


if __name__ == "__main__":
    unittest.main()
