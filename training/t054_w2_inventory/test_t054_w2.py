"""T-054 W2 stage-0 unit tests: only card items #4 (zero-text-leak sentinel + 0600)
and #5 (math-verify / latex2sympy2-extended version gate). Synthetic data only.
"""
from __future__ import annotations

import io
import json
import os
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from training.t054_w2_inventory import w2_common, w2_task45, w2_task6
from training.t054_w2_inventory.w2_common import (
    REQUIRED_GRADER_PACKAGES,
    StopLine,
    assert_zero_gpu_env,
    verify_grader_packages,
    write_private_json,
    write_private_text,
)

SENTINEL_PROBLEM = "FAKE_PROBLEM_TEXT_SENTINEL_9f3a"
SENTINEL_ANSWER = "FAKE_ANSWER_TEXT_SENTINEL_4c7b"
SENTINEL_DIALOGUE = "FAKE_DIALOGUE_TEXT_SENTINEL_2e81"
SENTINELS = (SENTINEL_PROBLEM, SENTINEL_ANSWER, SENTINEL_DIALOGUE)


def _assert_no_sentinel(blob: str, where: str) -> None:
    for s in SENTINELS:
        if s in blob:
            raise AssertionError(f"text leak in {where}: {s}")


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


class TestZeroTextLeakSentinel(unittest.TestCase):
    """Card stage-0 item #4."""

    def test_task4a_outputs_carry_no_text_and_files_are_0600(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "t042"
            (run_dir).mkdir(parents=True, exist_ok=True)
            labels = [
                {
                    "source_id": "S1",
                    "track": "self_built",
                    "variant_idx": 0,
                    "final_label": "SAME",
                    "pass1_label": "SAME",
                    "pass2_label": "SAME",
                    "pass3_used": False,
                    "calls": 2,
                    "tech_failed": 0,
                    "tier": "easy",
                    "answer_same_as_source": True,
                },
                {
                    "source_id": "S1",
                    "track": "self_built",
                    "variant_idx": 1,
                    "final_label": "CHANGED",
                    "pass1_label": "CHANGED",
                    "pass2_label": "SAME",
                    "pass3_used": True,
                    "calls": 3,
                    "tech_failed": 0,
                    "tier": "easy",
                    "answer_same_as_source": False,
                },
                {
                    "source_id": "S1",
                    "track": "author",
                    "variant_idx": 0,
                    "final_label": "SAME",
                    "pass1_label": "SAME",
                    "pass2_label": "SAME",
                    "pass3_used": False,
                    "calls": 2,
                    "tech_failed": 0,
                    "tier": "easy",
                    "answer_same_as_source": True,
                },
            ]
            with (run_dir / "method_split_pass_labels.jsonl").open("w", encoding="utf-8") as f:
                for r in labels:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            prob_by_sid = {
                "S1": {
                    "source_id": "S1",
                    "problem": SENTINEL_PROBLEM,
                    "answer": SENTINEL_ANSWER,
                    "variants": [
                        {
                            "variant_id": "v0",
                            "problem": SENTINEL_PROBLEM,
                            "answer": SENTINEL_ANSWER,
                            "n_correct_hybrid": 3,
                            "p_pre": 0.1875,
                            "b": 1.4,
                        },
                        {
                            "variant_id": "v1",
                            "problem": SENTINEL_PROBLEM,
                            "answer": SENTINEL_ANSWER,
                            "n_correct_hybrid": 9,
                            "p_pre": 0.5625,
                            "b": -0.25,
                        },
                    ],
                }
            }
            t023_pool = {
                ("S1", "v0"): {
                    "n_correct_hybrid": 3,
                    "n_scored": 16,
                    "generation_tier": "easier",
                    "origin": "self_generated",
                },
                ("S1", "v1"): {
                    "n_correct_hybrid": 9,
                    "n_scored": 16,
                    "generation_tier": "harder",
                    "origin": "self_generated",
                },
            }

            buf = io.StringIO()
            with mock.patch.object(
                w2_task45, "load_t023_pool_for_sids", return_value=t023_pool
            ), redirect_stdout(buf):
                res = w2_task45.run_task4a(
                    {"t042_run_dir": run_dir, "prob_by_sid": prob_by_sid}
                )

            _assert_no_sentinel(buf.getvalue(), "stdout")
            _assert_no_sentinel(json.dumps(res, ensure_ascii=False), "task4a result")

            out_json = Path(td) / "out" / "summary.json"
            write_private_json(out_json, res)
            self.assertEqual(_mode(out_json), 0o600)
            _assert_no_sentinel(out_json.read_text(encoding="utf-8"), "summary json")

            out_txt = Path(td) / "out" / "ids.txt"
            write_private_text(out_txt, "S1\n")
            self.assertEqual(_mode(out_txt), 0o600)

            self.assertEqual(res["distribution"]["self_built"]["variants"], 2)
            self.assertEqual(res["distribution"]["self_built"]["SAME"], 1)
            self.assertEqual(res["distribution"]["self_built"]["CHANGED"], 1)
            self.assertEqual(res["coverage"]["dev100_self_built_variants"], 2)
            self.assertEqual(res["coverage"]["dev100_labeled"], 2)
            self.assertEqual(res["coverage"]["dev100_unlabeled"], 0)

    def test_task6_thinking_stats_carry_no_dialogue_text(self) -> None:
        class _FakeTokenizer:
            def __call__(self, text, add_special_tokens=False):  # noqa: ANN001
                return {"input_ids": (text or "").split()}

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "t051"
            tx_dir = run_dir / "full" / "transcripts"
            tx_dir.mkdir(parents=True, exist_ok=True)
            rec = {
                "condition": "B1",
                "source_id": "S1",
                "dialogue_idx": 0,
                "messages": [
                    {"role": "user", "content": SENTINEL_DIALOGUE},
                    {
                        "role": "assistant",
                        "content": f"<think>{SENTINEL_DIALOGUE} alpha beta</think>可见回复",
                    },
                    {"role": "user", "content": SENTINEL_DIALOGUE},
                    {
                        "role": "assistant",
                        "content": f"<think>{SENTINEL_DIALOGUE} gamma</think>可见回复",
                    },
                ],
            }
            with (tx_dir / "B1.jsonl").open("w", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            buf = io.StringIO()
            with mock.patch.object(
                w2_task6, "load_llama_tokenizer", return_value=(_FakeTokenizer(), "fake")
            ), mock.patch.object(w2_task6, "_find_stored_count_files", return_value=[]), redirect_stdout(buf):
                res = w2_task6.run_task6(
                    {
                        "t051_run_dir": run_dir,
                        "t052_run_dir": Path(td) / "missing_t052",
                    }
                )

            _assert_no_sentinel(buf.getvalue(), "stdout")
            _assert_no_sentinel(json.dumps(res, ensure_ascii=False), "task6 result")
            self.assertEqual(res["27b"]["n_dialogues"], 1)
            self.assertEqual(res["27b"]["n_turns_with_think_tags"], 2)
            self.assertEqual(res["27b"]["turn1_all"]["n"], 1)
            self.assertEqual(res["27b"]["turn2plus_all"]["n"], 1)
            self.assertIn("readout", res)

    def test_zero_gpu_guard_rejects_visible_devices(self) -> None:
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=False):
            with self.assertRaises(StopLine):
                assert_zero_gpu_env()
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
            assert_zero_gpu_env()


class TestGraderVersionGate(unittest.TestCase):
    """Card stage-0 item #5."""

    def test_required_versions_are_pinned(self) -> None:
        self.assertEqual(REQUIRED_GRADER_PACKAGES["math-verify"], "0.8.0")
        self.assertEqual(REQUIRED_GRADER_PACKAGES["latex2sympy2-extended"], "1.10.2")

    def test_gate_passes_on_exact_versions(self) -> None:
        got = verify_grader_packages(
            {"math-verify": "0.8.0", "latex2sympy2-extended": "1.10.2"}
        )
        self.assertEqual(got["math-verify"], "0.8.0")
        self.assertEqual(got["latex2sympy2-extended"], "1.10.2")

    def test_gate_rejects_wrong_or_missing_versions(self) -> None:
        for bad in (
            {"math-verify": "0.7.0", "latex2sympy2-extended": "1.10.2"},
            {"math-verify": "0.8.0", "latex2sympy2-extended": "1.9.0"},
            {"math-verify": "MISSING", "latex2sympy2-extended": "1.10.2"},
        ):
            with self.assertRaises(StopLine):
                verify_grader_packages(bad)

    def test_installed_versions_match_gate_or_report(self) -> None:
        from importlib import metadata

        got: dict[str, str] = {}
        for pkg in REQUIRED_GRADER_PACKAGES:
            try:
                got[pkg] = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                got[pkg] = "MISSING"
        if all(v != "MISSING" for v in got.values()):
            verify_grader_packages(got)
        else:
            self.skipTest(f"grader packages not installed in this env: {got}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
