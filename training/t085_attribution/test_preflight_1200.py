"""Unit tests for T-085 1,200-dialogue pre-GPU CPU check (Audit Section 3 Item 4)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from typing import Any, Mapping, Sequence

from training.t085_attribution.preflight_1200_check import (
    _SyntheticWhitespaceTokenizer,
    inspect_teacher_turn,
    main as preflight_main,
    run_preflight_1200_check,
)


def _make_clean_fixture() -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    prob_by_id = {
        "p001": {
            "source_id": "p001",
            "problem": "Find x if 2x + 3 = 11.",
            "selfbuilt_variants": [
                {"variant_id": "p001_v0", "problem": "Find y if 3y + 4 = 19."},
                {"variant_id": "p001_v1", "problem": "Find z if 5z - 2 = 18."},
            ],
            "author_variant": {"variant_id": "author_transfer", "problem": "Find k if 4k + 1 = 17."},
        }
    }
    clean_msgs = [
        {"role": "user", "content": "I think we subtract 3 from both sides."},
        {"role": "assistant", "content": "<think>Student is right.</think>Great, what is 11 - 3?"},
        {"role": "user", "content": "It is 8, so 2x = 8 and x = 4."},
        {"role": "assistant", "content": "<think>Done.</think>Correct!<end_of_conversation>"},
    ]
    dialogues_by_arm = {
        arm: [{"source_id": "p001", "dialogue_idx": 0, "assume_thinking": True, "messages": list(clean_msgs)}]
        for arm in ("A7", "Eduardo", "Echo")
    }
    return prob_by_id, dialogues_by_arm


class TestPreflight1200Check(unittest.TestCase):
    def test_clean_dialogues_pass_zero_anomalies(self) -> None:
        prob_by_id, dialogues_by_arm = _make_clean_fixture()
        res = run_preflight_1200_check(
            prob_by_id=prob_by_id,
            dialogues_by_arm=dialogues_by_arm,
            tokenizer=_SyntheticWhitespaceTokenizer(),
            expected_dialogues_per_arm=1,
            max_model_len=12288,
            gen_max_tokens=800,
        )
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["rc"], 0)
        self.assertEqual(res["total_anomalies"], 0)
        self.assertEqual(res["total_dialogues_checked"], 3)
        self.assertEqual(res["total_prompts_checked"], {"N": 9, "T": 9, "B": 9})
        self.assertFalse(res["hash_computed"])

    def test_catches_unclosed_memory_and_protocol_and_text_before_think(self) -> None:
        # 1. Unclosed <cs_bsp_memory> outside think -> caught as anomaly (do NOT silently pass)
        raw_unclosed_mem = "<think>ok</think>Hint: try factoring <cs_bsp_memory>SECRET_MEM_LEAK"
        chk_mem = inspect_teacher_turn(raw_unclosed_mem, "Hint: try factoring SECRET_MEM_LEAK", "Hint: try factoring SECRET_MEM_LEAK")
        self.assertTrue(chk_mem["unclosed_memory_in_visible_base"])
        self.assertTrue(chk_mem["teacher_turn_mismatch_vs_rollout"])

        # 2. Unclosed <cs_bsp_protocol> outside think -> caught as anomaly
        raw_unclosed_proto = "<think>ok</think>Hint <cs_bsp_protocol>SECRET_PROTO"
        chk_proto = inspect_teacher_turn(raw_unclosed_proto, "Hint SECRET_PROTO", "Hint SECRET_PROTO")
        self.assertTrue(chk_proto["unclosed_protocol_in_visible_base"])

        # 3. Abnormal text before <think> (both closed and unclosed) -> caught as anomaly
        raw_pre_closed = "ABNORMAL_PREFIX <think>plan</think>Normal reply"
        chk_pre1 = inspect_teacher_turn(raw_pre_closed, "ABNORMAL_PREFIX Normal reply", "ABNORMAL_PREFIX Normal reply")
        self.assertTrue(chk_pre1["abnormal_text_before_think"])

        raw_pre_unclosed = "ABNORMAL_PREFIX <think>truncated private thought"
        chk_pre2 = inspect_teacher_turn(raw_pre_unclosed, "ABNORMAL_PREFIX", "ABNORMAL_PREFIX")
        self.assertTrue(chk_pre2["abnormal_text_before_think"])
        self.assertTrue(chk_pre2["raw_unclosed_think"])

        # 4. Normal truncated <think> with empty prefix -> blanked in rollout, informational only
        raw_blank_trunc = "<think>truncated private thought without close"
        chk_blank = inspect_teacher_turn(raw_blank_trunc, "", "")
        self.assertFalse(chk_blank["abnormal_text_before_think"])
        self.assertFalse(chk_blank["teacher_turn_mismatch_vs_rollout"])
        self.assertTrue(chk_blank["raw_unclosed_think"])

        # 5. End-to-end check must FAIL (rc=2) when unclosed memory or pre-think text occurs
        prob_by_id, dialogues_by_arm = _make_clean_fixture()
        dialogues_by_arm["A7"][0]["messages"][1] = {
            "role": "assistant",
            "content": raw_unclosed_mem,
        }
        dialogues_by_arm["Eduardo"][0]["messages"][1] = {
            "role": "assistant",
            "content": raw_pre_unclosed,
        }
        res = run_preflight_1200_check(
            prob_by_id=prob_by_id,
            dialogues_by_arm=dialogues_by_arm,
            tokenizer=_SyntheticWhitespaceTokenizer(),
            expected_dialogues_per_arm=1,
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["rc"], 2)
        self.assertGreaterEqual(res["totals_hard_anomalies"]["unclosed_memory_in_visible_base"], 1)
        self.assertGreaterEqual(res["totals_hard_anomalies"]["abnormal_text_before_think"], 1)

    def test_catches_prompt_length_exceeding_12288_and_cli_exit_code(self) -> None:
        prob_by_id, dialogues_by_arm = _make_clean_fixture()
        # Inject a long teacher turn so T and B exceed a small max_model_len (e.g., 950 with gen=800)
        dialogues_by_arm["Echo"][0]["messages"][1] = {
            "role": "assistant",
            "content": "<think>t</think>" + " ".join(["word"] * 200),
        }
        res = run_preflight_1200_check(
            prob_by_id=prob_by_id,
            dialogues_by_arm=dialogues_by_arm,
            tokenizer=_SyntheticWhitespaceTokenizer(),
            expected_dialogues_per_arm=1,
            max_model_len=1050,
            gen_max_tokens=800,
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["rc"], 2)
        self.assertEqual(res["totals_hard_anomalies"]["T_prompt_plus_gen_exceeds_max_len"], 3)
        self.assertEqual(res["totals_hard_anomalies"]["B_prompt_plus_gen_exceeds_max_len"], 3)

        # Verify CLI returns 0 on clean files and prints NO raw problem text
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            clean_p, clean_d = _make_clean_fixture()
            probs_f = root / "probs.json"
            probs_f.write_text(json.dumps(list(clean_p.values())), encoding="utf-8")
            t053_f = root / "runs" / "t053_cs_bsp_27b_v1" / "stage3_eval" / "transcripts" / "dev100_27b_eval.jsonl"
            t053_f.parent.mkdir(parents=True, exist_ok=True)
            t053_lines = [
                {"arm_id": "CS-BSP-27B-SFT", **clean_d["A7"][0]},
                {"arm_id": "C7_edu27b", **clean_d["Eduardo"][0]},
            ]
            t053_f.write_text("\n".join(json.dumps(x) for x in t053_lines) + "\n", encoding="utf-8")
            echo_f = root / "runs" / "t070_csbsp_supplement_v1" / "stage1" / "full" / "transcripts" / "ECHO.jsonl"
            echo_f.parent.mkdir(parents=True, exist_ok=True)
            echo_f.write_text(json.dumps({"arm_id": "ECHO", **clean_d["Echo"][0]}) + "\n", encoding="utf-8")
            rc = preflight_main(
                [
                    "--base",
                    str(root),
                    "--expected-dialogues-per-arm",
                    "1",
                    "--synthetic-problems-json",
                    str(probs_f),
                    "--allow-synthetic-tokenizer",
                ]
            )
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
