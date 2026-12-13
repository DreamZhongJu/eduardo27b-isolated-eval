"""Unit tests for T-065 Stage 0 item 3 (1,389 pool check & 300/1,089 split)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from training.t065_explainer_rl import t065_pool as tp


def _make_train_row(i: int, *, n_vars: int = 4, has_auth: bool = True, prob: str | None = None):
    return {
        "source_id": f"train:{i}",
        "problem": prob or f"unique math problem number {i} with distinct words alpha{i} beta{i}",
        "answer": str(i),
        "variants": [{"variant_id": f"v{j}", "problem": f"vp{j}", "answer": "1", "p_pre": 0.2, "n_correct_hybrid": 3, "b": 0.0} for j in range(n_vars)],
        "transfer_problem": f"tp{i}" if has_auth else "",
        "transfer_answer": "1" if has_auth else "",
        "pre_solve_rate_transfer_problem": 0.25 if has_auth else None,
    }


class TestPoolCheck(unittest.TestCase):
    def test_pool_split_and_disjoint_assertions(self):
        train_rows = [_make_train_row(i) for i in range(tp.RAW_EXPECTED)]
        # Make 1 row match val_rows by 5-gram
        shared_prob = "find the exact integer value of alpha beta gamma delta epsilon zeta"
        train_rows[10]["problem"] = shared_prob
        val_rows = [
            {"source_id": "val:0", "problem": shared_prob},
            {"source_id": "val:1", "problem": "completely unrelated val problem one two three four five"},
        ]
        t041_ids = {f"train:{i}" for i in range(tp.T041_EXPECTED)}
        dev500_ids = {f"train:{100 + i}" for i in range(tp.DEV500_EXPECTED)}
        dev94_ids = {"val:0", "val:1"}

        res1 = tp.build_clean_pool_and_split(
            train_rows=train_rows,
            val_rows=val_rows,
            t041_ids=t041_ids,
            dev500_ids=dev500_ids,
            dev94_ids=dev94_ids,
            seed=42,
        )
        res2 = tp.build_clean_pool_and_split(
            train_rows=train_rows,
            val_rows=val_rows,
            t041_ids=t041_ids,
            dev500_ids=dev500_ids,
            dev94_ids=dev94_ids,
            seed=42,
        )
        self.assertEqual(res1["counts"]["pool_1389"], 1389)
        self.assertEqual(res1["counts"]["rft_300"], 300)
        self.assertEqual(res1["counts"]["grpo_1089"], 1089)
        self.assertEqual(res1["overlaps"], {
            "pool_and_dev500": 0,
            "pool_and_val100": 0,
            "pool_and_dev94": 0,
            "pool_and_t041": 0,
            "rft_and_grpo": 0,
        })
        self.assertEqual(res1["hashes"], res2["hashes"])
        self.assertEqual(res1["variant_counts_1389"]["both_lines_present"], 1389)
        self.assertEqual(res1["variant_counts_1389"]["self_built_min"], 4)
        self.assertEqual(res1["variant_counts_1389"]["self_built_max"], 4)

    def test_json_string_variants_parsed(self):
        train_rows = [_make_train_row(i) for i in range(tp.RAW_EXPECTED)]
        train_rows[20]["variants"] = json.dumps([{"variant_id": "v0", "problem": "p", "answer": "1", "p_pre": 0.0, "n_correct_hybrid": 0, "b": 0.0}] * 6)
        shared_prob = "find the exact integer value of alpha beta gamma delta epsilon zeta"
        train_rows[10]["problem"] = shared_prob
        val_rows = [{"source_id": "val:0", "problem": shared_prob}]
        res = tp.build_clean_pool_and_split(
            train_rows=train_rows,
            val_rows=val_rows,
            t041_ids={f"train:{i}" for i in range(tp.T041_EXPECTED)},
            dev500_ids={f"train:{100 + i}" for i in range(tp.DEV500_EXPECTED)},
            seed=42,
        )
        self.assertEqual(res["variant_counts_1389"]["self_built_max"], 6)

    def test_load_t041_excluded_filters_dtr(self):
        payload = {
            "selfbuilt": {
                "D_our_train": {
                    "orig": [{"matched_refs": [{"row_refs": [["Dtr:train:1", 0], ["train:2", 1]]}]}],
                },
                "D_our_all": {
                    "variant_all": [{"matched_refs": [{"row_refs": [["Dtr:train:3", 0], ["Dva:val:9", 0]]}]}],
                },
            }
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "matched.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(tp.load_t041_excluded(p), {"train:1", "train:2", "train:3"})

    def test_rejects_test_set_path(self):
        with self.assertRaises(RuntimeError):
            tp.main([
                "--train-parquet", "/tmp/test500/train.parquet",
                "--val-parquet", "/tmp/val.parquet",
                "--t041-matched-json", "/tmp/t041.json",
                "--dev500-ids", "/tmp/dev500.jsonl",
                "--t063-posttest", "/tmp/posttest.jsonl",
            ])


if __name__ == "__main__":
    unittest.main()
