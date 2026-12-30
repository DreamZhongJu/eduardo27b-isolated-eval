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
            t10_off = build_table10_gate({"mode": "full", "rc": 0, "problems_ref_failed_4x": 0, "proceed_to_step4": False}, bundle["table2"])
            self.assertFalse(t10_off["enabled"])


    def test_live_qwen4_classify_runner_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            manifest = td / "train.jsonl"
            run_dir = td / "s23_out"
            out_dir = td / "live_tables"
            rows = [{
                "source_id": f"LIVE_SID_{i}", "split": "train", "source_problem": f"LIVE_EX_{i}", "source_answer": "42",
                "ref_solution": "Step 1: solve. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused",
                "homeworks": [
                    {"homework_id": f"LH_{i}_A", "problem": f"LHA_{i}", "answer": "99", "grade_label": "C", "source_type": "self_built", "difficulty": "easy"},
                    {"homework_id": f"LH_{i}_B", "problem": f"LHB_{i}", "answer": "99", "grade_label": "D", "source_type": "self_built", "difficulty": "hard"},
                ],
            } for i in range(2)]
            manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
            r1 = subprocess.run([sys.executable, "-B", "-m", "t093_error_explanation.cli", "--mode", "full", "--manifest", str(manifest), "--run-dir", str(run_dir), "--bootstrap-samples", "100", "--synthetic-backend", "--skip-pkg-check"], capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))
            self.assertEqual(r1.returncode, 0, msg=r1.stderr)
            r2 = subprocess.run([sys.executable, "-B", "-m", "tables_report.run_qwen4_classify", "--run-dir", str(run_dir), "--out-dir", str(out_dir), "--synthetic-backend", "--bootstrap-samples", "100"], capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))
            self.assertEqual(r2.returncode, 0, msg=r2.stderr)
            self.assertIn("status: QWEN4_CLASSIFY_AND_TABLES_OK", r2.stdout)
            md = (out_dir / "tables_2_to_10.md").read_text(encoding="utf-8")
            self.assertNotIn("LIVE_SID_", md)
            self.assertNotIn("LIVE_EX_", md)
            self.assertIn("讲太多", md)
            self.assertIn("算错", md)

    def test_items22_23_contradiction_smoke_t10_t7_split_t8_partial_and_blank(self) -> None:
        from t093_error_explanation.isolation import parse_teacher_two_part
        p_blank = parse_teacher_two_part("   \n  ")
        self.assertEqual(p_blank["reasons"], ["empty_output"])
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            manifest = td / "train.jsonl"
            run_dir = td / "s23_out"
            rows = [{
                "source_id": f"C_SID_{i}", "split": "train", "source_problem": f"EX_{i}", "source_answer": "42",
                "ref_solution": "Step 1. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused",
                "homeworks": [
                    {"homework_id": f"CH_{i}_A", "problem": f"HA_{i}", "answer": "99", "grade_label": "C", "source_type": "self_built", "difficulty": "easy"},
                    {"homework_id": f"CH_{i}_B", "problem": f"HB_{i}", "answer": "99", "grade_label": "D", "source_type": "self_built", "difficulty": "hard"},
                ],
            } for i in range(3)]
            manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
            r = subprocess.run([sys.executable, "-B", "-m", "t093_error_explanation.cli", "--mode", "full", "--manifest", str(manifest), "--run-dir", str(run_dir), "--bootstrap-samples", "100", "--synthetic-backend", "--skip-pkg-check"], capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))
            self.assertEqual(r.returncode, 0, msg=r.stderr)
            # Table 7 split & Table 8 partial (only 1 of 3 classified)
            t7_p = td / "t7.jsonl"
            t8_p = td / "t8.jsonl"
            t7_p.write_text("\n".join([
                json.dumps({"source_id": "C_SID_0", "error_category": "CALC_ERROR", "addressed_error": True}),
                json.dumps({"source_id": "C_SID_1", "error_category": "CALC_ERROR", "addressed_error": False}),
            ]) + "\n", encoding="utf-8")
            t8_p.write_text(json.dumps({"source_id": "C_SID_0", "reason": "TOO_VERBOSE"}) + "\n", encoding="utf-8")
            b, md = build_all_tables(run_dir, qwen4_table7_jsonl=t7_p, qwen4_table8_jsonl=t8_p, bootstrap_samples=100)
            calc_row = next(x for x in b["table7"]["rows"] if x["category"] == "算错")
            self.assertEqual(calc_row["addressed_n"], 1)
            self.assertEqual(calc_row["not_addressed_n"], 1)
            self.assertEqual(b["table8"]["status"], "PARTIAL_CLASSIFIED")
            self.assertEqual(b["table8"]["unclassified"], 2)
            self.assertIn("已分类：1 / 3（未分类：2", md)
            # Smoke mode MUST block Table 10 even if positive delta!
            t10_smk = build_table10_gate({"mode": "smoke", "status": "SMOKE_DONE", "rc": 0, "problems_ref_failed_4x": 0, "proceed_to_step4": True}, b["table2"])
            self.assertFalse(t10_smk["enabled"])
            # Tamper cached score in homework_eval.jsonl -> contradiction detected, comparison_complete=False!
            hw_p = run_dir / "homework_eval.jsonl"
            hw_lines = [json.loads(x) for x in hw_p.read_text().splitlines() if x.strip()]
            hw_lines[0]["detail"]["hw1"]["standard_solution"]["score"] = 0.9999
            hw_p.write_text("\n".join(json.dumps(x) for x in hw_lines) + "\n", encoding="utf-8")
            b_bad, _ = build_all_tables(run_dir, bootstrap_samples=100)
            self.assertFalse(b_bad["table2"]["comparison_complete"])
            self.assertIn("baseline_cache_contradiction", b_bad["table2"]["reconciliation_errors"])
            self.assertFalse(b_bad["table10"]["enabled"])

    def test_item25_distinct_hw_idx_set_and_parse_ok_false_not_counted(self) -> None:
        from tables_report.build_tables import build_table7_8
        # 20/20 parse_ok=False MUST show classified=0, unclassified=20 (NOT 20/20!)
        ps = [{"source_id": f"P{i}", "cross_delta_pp": -float(i + 1)} for i in range(20)]
        t7_rows = [{"source_id": f"P{i}", "error_category": None, "addressed_error": None, "parse_ok": False} for i in range(20)]
        t8_rows = [{"source_id": f"P{i}", "reason": None, "parse_ok": False} for i in range(20)]
        t7, t8 = build_table7_8(ps, qwen4_table7_rows=t7_rows, qwen4_table8_rows=t8_rows, comparison_complete=True)
        self.assertEqual(t7["status"], "PARTIAL_CLASSIFIED")
        self.assertEqual(t7["unclassified"], 20)
        self.assertEqual(sum(r["n"] for r in t7["rows"]), 0)
        self.assertEqual(t8["classified"], 0)
        self.assertEqual(t8["unclassified"], 20)
        self.assertEqual(t8["status"], "PARTIAL_CLASSIFIED")

    def test_item31_qwen4_missing_required_fields_and_unmeasured(self) -> None:
        from tables_report.run_qwen4_classify import run_live_classification
        from step5_grpo.grpo_reward import has_all_grpo_tiers
        self.assertFalse(has_all_grpo_tiers([
            {"grade_label": "C", "difficulty": "unmeasured"},
            {"grade_label": "C", "difficulty": "medium"},
            {"grade_label": "D", "difficulty": "medium"},
            {"grade_label": "D", "difficulty": "hard"},
        ]))
        class _BadFieldQwen4:
            async def chat_n(self, *, messages, **kwargs):
                # Returns valid JSON object, but MISSING required keys!
                return [{"content": "{\"foo\": \"bar\"}", "finish_reason": "stop"}]
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            m = td / "tr.jsonl"
            m.write_text(json.dumps({
                "source_id": "U1", "split": "train", "source_problem": "ex", "source_answer": "42",
                "ref_solution": "Step 1. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused",
                "homeworks": [
                    {"homework_id": "uh1", "problem": "h1", "answer": "99", "grade_label": "C", "source_type": "self_built", "origin": "supplement_self_generated", "difficulty": "unmeasured"},
                    {"homework_id": "uh2", "problem": "h2", "answer": "99", "grade_label": "D", "source_type": "self_built", "origin": "self_generated", "difficulty": "unmeasured"},
                ],
            }) + "\n", encoding="utf-8")
            run_dir = td / "s23"
            out_dir = td / "t_out"
            env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
            subprocess.run([sys.executable, "-B", "-m", "t093_error_explanation.cli", "--mode", "full", "--manifest", str(m), "--run-dir", str(run_dir), "--bootstrap-samples", "100", "--synthetic-backend", "--skip-pkg-check"], check=True, capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))
            import asyncio
            asyncio.run(run_live_classification(run_dir=run_dir, out_dir=out_dir, backend=_BadFieldQwen4(), bootstrap_samples=100))
            b = json.loads((out_dir / "tables_2_to_10.json").read_text(encoding="utf-8"))
            self.assertEqual(b["table4"]["rows"][0]["difficulty"], "未标难度")
            self.assertEqual(b["table7"]["status"], "PARTIAL_CLASSIFIED")
            self.assertEqual(b["table7"]["unclassified"], 1)
            self.assertEqual(b["table8"]["classified"], 0)
            self.assertEqual(b["table8"]["unclassified"], 1)

if __name__ == "__main__":
    unittest.main()
