"""Unit tests for Stage 1 posttest repair & completeness verification (Inbox Item 18)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from training.t065_explainer_rl.t065_repair_stage1_posttest import (
    main as repair_main,
    repair_and_verify_stage1_artifacts,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


class TestRepairStage1Posttest(unittest.TestCase):
    def _setup_run_dir(self, td: Path) -> Path:
        ss_rows = [
            {"source_id": "p0", "verified": True, "ref_solution": "sol 0"},
            {"source_id": "p1", "verified": True, "ref_solution": "sol 1"},
            {"source_id": "p2", "verified": False, "ref_solution": ""},
        ]
        exp_rows = [
            {
                "source_id": sid,
                "slots": [{"slot_idx": j, "summary": {"valid": (j % 2 == 0)}} for j in range(8)],
            }
            for sid in ("p0", "p1")
        ]
        _write_jsonl(td / "selfsolve" / "ref_solutions_300.jsonl", ss_rows)
        _write_jsonl(td / "explanations" / "explanations_300.jsonl", exp_rows)
        _write_jsonl(
            td / "run_meta.json",
            [],
        )
        (td / "run_meta.json").write_text(
            json.dumps({"schema_version": "t065_v2_per_variant_k8", "stage": "stage1", "budget_k": 8, "mode": "full"}) + "\n",
            encoding="utf-8",
        )
        return td

    def test_backup_trim_half_line_and_resume_counts(self):
        with tempfile.TemporaryDirectory() as td:
            rd = self._setup_run_dir(Path(td))
            pt = rd / "posttest" / "posttest_300.jsonl"
            pt.parent.mkdir(parents=True, exist_ok=True)
            valid_lines = [
                json.dumps({"source_id": "p0", "slot_idx": 0, "is_valid": True, "reward": 0.5, "student_calls": 24, "failures": 0}),
                json.dumps({"source_id": "p0", "slot_idx": 1, "is_valid": False, "reward": 0.0, "student_calls": 0, "failures": 0}),
                json.dumps({"source_id": "p0", "slot_idx": 2, "is_valid": True, "reward": 1.0, "student_calls": 24, "failures": 0}),
            ]
            # Simulate truncated trailing line on disk quota exceeded
            pt.write_text("\n".join(valid_lines) + '\n{"source_id": "p0", "slo', encoding="utf-8")

            rep = repair_and_verify_stage1_artifacts(rd, apply=True)
            bak = rd / "posttest" / "posttest_300.jsonl.bak"
            self.assertTrue(bak.is_file())
            self.assertIn('{"source_id": "p0", "slo', bak.read_text(encoding="utf-8"))
            self.assertEqual(rep["posttest"]["before_lines"], 4)
            self.assertEqual(rep["posttest"]["after_lines"], 3)
            self.assertTrue(rep["posttest"]["bad_trailing_line_dropped"])
            self.assertEqual(rep["posttest"]["unique_pair_count"], 3)
            self.assertEqual(rep["posttest"]["duplicate_key_count"], 0)
            self.assertEqual(rep["ref_solutions"]["lines"], 3)
            self.assertEqual(rep["ref_solutions"]["verified_count"], 2)
            self.assertEqual(rep["explanations"]["lines"], 2)
            self.assertEqual(rep["explanations"]["missing_verified_ids_count"], 0)
            self.assertEqual(rep["resume_check"]["expected_total_slots"], 16)
            self.assertEqual(rep["resume_check"]["remaining_total_slots"], 13)
            self.assertTrue(rep["resume_check"]["resume_will_skip_selfsolve"])
            self.assertTrue(rep["resume_check"]["resume_will_skip_explain_eval"])
            self.assertTrue(rep["resume_check"]["kit_v20_skips_teacher_server_boot"])

            # Verify CLI exits 0 on already-repaired file without overwriting .bak
            self.assertEqual(repair_main(["--run-dir", str(rd), "--apply"]), 0)

    def test_refuses_corrupt_interior_line(self):
        with tempfile.TemporaryDirectory() as td:
            rd = self._setup_run_dir(Path(td))
            pt = rd / "posttest" / "posttest_300.jsonl"
            pt.parent.mkdir(parents=True, exist_ok=True)
            pt.write_text('{"source_id": "p0", "slot_idx": 0}\nCORRUPT\n{"source_id": "p0", "slot_idx": 2}\n', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                repair_and_verify_stage1_artifacts(rd, apply=True)


if __name__ == "__main__":
    unittest.main()
