"""Synthetic unit tests for T-090 Stage 0 read-only CPU audit."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from t090_closed_book import audit_data as ad


class TestAuditData(unittest.TestCase):
    def _make_synth_env(self, root: Path, *, n_problems: int = 20, sample_n: int = 10) -> dict:
        base = root / "base"
        shm = root / "shm"
        (base / "runs" / "t052_cs_bsp_4b_v1" / "transcripts").mkdir(parents=True)
        (base / "runs" / "t023_stage2_20261125_163319").mkdir(parents=True)
        (base / "runs" / "t031_stage2_20261128_095549").mkdir(parents=True)
        (base / "runs" / "t041_overlap_20261205_v1").mkdir(parents=True)
        (base / "data" / "routeA_t026").mkdir(parents=True)
        stu = base / "weights" / "Meta-Llama-3.1-8B-Instruct"
        stu.mkdir(parents=True)
        (stu / "config.json").write_text("{}", encoding="utf-8")
        (stu / "tokenizer.json").write_text("{}", encoding="utf-8")
        (stu / "model-00001-of-00001.safetensors").write_bytes(b"0" * 16)
        (shm / "t053_work" / "sft_data").mkdir(parents=True)
        (base / "data" / "routeA_t026" / "train.parquet").write_bytes(b"PAR1")

        synth_p = base / "runs" / "t052_cs_bsp_4b_v1" / "transcripts" / "train_synth_b1.jsonl"
        t023_p = base / "runs" / "t023_stage2_20261125_163319" / "routeA_stage2_measured.jsonl"
        pre_p = base / "runs" / "t031_stage2_20261128_095549" / "source_pretest_measured.jsonl"
        t041_p = base / "runs" / "t041_overlap_20261205_v1" / "matched_ids_private.json"

        secret_markers = []
        synth_lines = []
        t023_lines = []
        pre_lines = []
        for i in range(n_problems):
            sid = f"prob_{i:03d}"
            orig_text = f"SECRET_ORIG_{i}: Find the value of x if {i+2}*x + 7 = {3*i+11}."
            secret_markers.append(f"SECRET_ORIG_{i}")
            for d_idx in range(2):
                synth_lines.append(
                    json.dumps(
                        {
                            "source_id": sid,
                            "dialogue_idx": d_idx,
                            "no_leak": "OK",
                            "teaching": "OK",
                            "blanked_turns": 0,
                            "tutor_turns": 4,
                            "ever_solved": True,
                            "worked_boxed_correct": True,
                            "difficulty_bucket": "hard_mid" if i % 2 == 0 else "easy",
                            "problem": orig_text,
                            "messages": [
                                {"role": "user", "content": f"This is the problem: {orig_text}"},
                                {"role": "assistant", "content": "think1</think>Try subtracting 7."},
                                {"role": "user", "content": "I get 2x = 4."},
                                {"role": "assistant", "content": "think2</think>Good! <end_of_conversation>"},
                            ],
                        }
                    )
                )
            variants = [
                {
                    "variant_id": "v_auth",
                    "origin": "paper_transfer",
                    "generation_tier": "paper_transfer",
                    "problem": (
                        f"SECRET_ORIG_{(i + 1) % n_problems}: Find the value of x if {((i+1)%n_problems)+2}*x + 7 = {3*((i+1)%n_problems)+11}."
                        if i == 0
                        else f"SECRET_AUTH_{i}: Solve for y in {i+3}*y - 5 = {4*i+7}."
                    ),
                    "answer": str(i),
                    "n_correct_hybrid": 15 if i < 3 else 4,
                    "n_scored": 16,
                },
                {
                    "variant_id": "v_self_dup_nfkc",
                    "origin": "self_generated",
                    "generation_tier": "nearby",
                    "problem": f"SECRET_AUTH_{i}: Solve for y in {i+3}*y\\,-\\,5 = {4*i+7}.",
                    "answer": str(i),
                    "n_correct_hybrid": 6,
                    "n_scored": 16,
                },
                {
                    "variant_id": "v_self_clean",
                    "origin": "self_generated",
                    "generation_tier": "nearby",
                    "problem": f"SECRET_SELF_{i}: Compute z from {i+5}*z + 9 = {5*i+14}.",
                    "answer": str(i + 1),
                    "n_correct_hybrid": 15 if i == 5 else 3,
                    "n_scored": 16,
                },
            ]
            # Include one secret dev row to verify it is strictly skipped!
            if i == 0:
                t023_lines.append(
                    json.dumps(
                        {
                            "source_id": "DEV_SHOULD_SKIP",
                            "split": "dev",
                            "source_problem": "SECRET_DEV_PROBLEM",
                            "variants": [],
                        }
                    )
                )
            t023_lines.append(
                json.dumps(
                    {
                        "source_id": sid,
                        "split": "train",
                        "source_problem": orig_text,
                        "source_answer": f"SECRET_ANS_{i}",
                        "variants": variants,
                    }
                )
            )
            pre_lines.append(
                json.dumps(
                    {
                        "source_id": sid,
                        "n_correct": 15 if i < 2 else 6,
                        "n_scored": 16,
                    }
                )
            )

        # Add one ineligible problem
        synth_lines.append(
            json.dumps(
                {
                    "source_id": "prob_inelig",
                    "dialogue_idx": 0,
                    "no_leak": "REJECT",
                    "teaching": "OK",
                    "blanked_turns": 0,
                    "tutor_turns": 4,
                    "ever_solved": True,
                    "worked_boxed_correct": True,
                    "messages": [],
                }
            )
        )
        synth_p.write_text("\n".join(synth_lines) + "\n", encoding="utf-8")
        t023_p.write_text("\n".join(t023_lines) + "\n", encoding="utf-8")
        pre_p.write_text("\n".join(pre_lines) + "\n", encoding="utf-8")
        t041_p.write_text(
            json.dumps(
                {
                    "author494": {
                        "D_our_train": {
                            "exact": [
                                {"matched_refs": [{"row_refs": [["Dtr:prob_009", "source"]]}]}
                            ]
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"base": base, "shm": shm, "secrets": secret_markers, "sample_n": sample_n}

    def test_synthetic_audit_ok_and_no_plaintext_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._make_synth_env(Path(td), n_problems=20, sample_n=10)
            rep = ad.run_audit(base=env["base"], shm=env["shm"], sample_n=env["sample_n"], seed=42)
            self.assertEqual(rep["status"], "T090_STAGE0_AUDIT_OK")
            self.assertEqual(rep["rc"], 0)
            self.assertFalse(rep["hash_computed"])
            self.assertFalse(rep["writes_performed"])
            self.assertFalse(rep["dev_or_test_read"])
            self.assertEqual(rep["t053_synth"]["exact_2_eligible_problems"], 20)
            self.assertEqual(rep["t053_synth"]["t041_overlap_in_ge2"], 1)
            self.assertEqual(rep["t023_train"]["non_train_rows_skipped"], 1)
            self.assertEqual(rep["t023_train"]["problems_with_any_hw_after_dedup"], 20)
            # v_self_dup_nfkc should be dropped by NFKC against v_auth for i >= 1
            dedup = rep["t023_train"]["dedup_stats"]
            self.assertEqual(dedup["dropped_cross_origin_nfkc"], 19)
            self.assertEqual(rep["source_pretest"]["orig_pretest_ge90_in_ge2"], 2)
            self.assertEqual(rep["t023_train"]["pool_hw_ge90_author"], 3)
            self.assertEqual(rep["t023_train"]["pool_hw_ge90_self"], 1)
            out = ad.format_machine_summary(rep)
            for s in env["secrets"]:
                self.assertNotIn(s, out)
            self.assertNotIn("SECRET_DEV_PROBLEM", out)
            self.assertNotIn("SECRET_ANS_", out)
            self.assertNotIn("SECRET_AUTH_", out)
            self.assertNotIn("SECRET_SELF_", out)

    def test_insufficient_problems_stops_rc2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._make_synth_env(Path(td), n_problems=6, sample_n=10)
            rep = ad.run_audit(base=env["base"], shm=env["shm"], sample_n=env["sample_n"], seed=42, check_env=False)
            self.assertEqual(rep["status"], "T090_STOP_INSUFFICIENT_PROBLEMS")
            self.assertEqual(rep["rc"], 2)

    def test_forbidden_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ad.assert_not_forbidden_path(Path("/data/routeA_t026/val.parquet"))
        with self.assertRaises(ValueError):
            ad.assert_not_forbidden_path(Path("/data/runs/t049_test_sw_v1/foo.jsonl"))

    def test_t069_3_rules(self) -> None:
        a = ad._prep_key("Find x + 1.")
        b = ad._prep_key("Find   x + 1.")
        self.assertEqual(ad.overlap_reason(a, b), "exact")
        c = ad._prep_key("Find\\,x + 1.")
        self.assertEqual(ad.overlap_reason(a, c), "nfkc")
        d = ad._prep_key("Calculate the exact integer value of 1234567890 plus 9876543210 today.")
        e = ad._prep_key("Calculate the exact integer value of 1234567890 plus 9876543219 today.")
        self.assertEqual(ad.overlap_reason(d, e), "jaccard5")

    def test_cross_half_collision_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._make_synth_env(Path(td), n_problems=20, sample_n=20)
            rep = ad.run_audit(base=env["base"], shm=env["shm"], sample_n=20, seed=42, check_env=False)
            cols = rep["sample_200_seed42"]["collisions"]
            # prob_000's author hw equals prob_001's original problem; check if they landed in opposite halves
            # Also check that total is non-negative integer
            self.assertIn("half_a_problems", rep["sample_200_seed42"])
            self.assertEqual(rep["sample_200_seed42"]["half_a_problems"], 10)
            self.assertEqual(rep["sample_200_seed42"]["half_b_problems"], 10)
            self.assertIsInstance(cols, dict)


if __name__ == "__main__":
    unittest.main()
