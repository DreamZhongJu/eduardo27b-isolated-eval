"""T-081 kit v9 (Inbox #13 Item 3): Unit tests for filter-only tokenizer requirement,
frozen_refilter non-overwrite parity (including oversized-turn rejection), and last-</think> classifier.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from training.t081_rft_r2 import generate_and_score
from training.t081_rft_r2.filter_and_select import count_residual_close_think, select_r2_datasets
from training.t081_rft_r2.test_t081_e2e_parity import _ByteTokenizer


def _make_record(sid: str, d_idx: int, dt: float, turn1: str) -> dict:
    return {
        "source_id": sid,
        "dialogue_idx": d_idx,
        "problem": "Solve 2x + 3 = 11.",
        "answer": "4",
        "ever_solved": True,
        "worked_boxed_correct": True,
        "blanked_turns": 0,
        "tutor_turns": 3,
        "hit_turn_cap_turns": 0,
        "truncated_seq": False,
        "finish_reason": "end_of_conversation",
        "no_leak": "OK",
        "teaching": "OK",
        "tech_failed": False,
        "posttest_tech_failed": False,
        "mean_delta_transfer": dt,
        "messages": [
            {"role": "user", "content": "Help me solve 2x + 3 = 11."},
            {"role": "assistant", "content": turn1},
            {"role": "user", "content": "I got 2x = 8."},
            {"role": "assistant", "content": "<think>divide by 2</think>Now divide both sides by 2."},
            {"role": "user", "content": "Dividing 8 by 2 gives x = \\boxed{4}."},
            {"role": "assistant", "content": "<think>done</think>Correct! <end_of_conversation>"},
        ],
    }


class TestKitV9Inbox13(unittest.TestCase):
    def test_filter_only_requires_tokenizer_writes_frozen_refilter_and_matches_normal_bytes(self) -> None:
        """Inbox #13 Item 3 test 1:
        - filter-only aborts if --tokenizer-dir is missing/empty (or invalid).
        - On synthetic records including 1 turn exceeding 3,800 tokens (rejected by build_sft_turn),
          filter-only produces byte-identical r2_sel & r2_rand JSONLs in frozen_refilter/,
          never overwrites frozen/, and refuses to overwrite an existing frozen_refilter/.
        """
        tok = _ByteTokenizer()
        # p1 d0 has >3800 byte-tokens (rejected by build_sft_turn when tokenizer is used!)
        oversized_turn = "<think>" + ("a" * 4000) + "</think>Subtract 3 from both sides."
        rows = [
            _make_record("p1", 0, 0.90, oversized_turn),
            _make_record("p1", 1, 0.30, "<think>plan</think>Subtract 3 from both sides."),
            _make_record("p2", 0, 0.50, "<think>plan</think>Subtract 3 from both sides."),
            _make_record("p2", 1, 0.20, "<think>plan</think>Try isolating 2x first."),
        ]

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "stage1_run"
            tr_path = run_dir / "transcripts" / "a7_r2_rollouts.jsonl"
            tr_path.parent.mkdir(parents=True)
            tr_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            # 1. Missing --tokenizer-dir MUST raise ValueError
            with self.assertRaisesRegex(ValueError, "FILTER_ONLY_MISSING_TOKENIZER_DIR"):
                generate_and_score.main(
                    [
                        "--mode", "filter-only",
                        "--run-dir", str(run_dir),
                        "--train-problems-jsonl", "/unused",
                    ],
                    tokenizer=None,
                )

            # 2. Simulate normal path output into frozen/
            sel_normal = select_r2_datasets(rows, seed=42, tokenizer=tok)
            self.assertEqual(sel_normal["summary"]["turn_reject_reasons"].get("turn_too_long", 0), 1)
            frozen_sel = run_dir / "frozen" / "r2_sel_dialogues.jsonl"
            frozen_rand = run_dir / "frozen" / "r2_rand_dialogues.jsonl"
            generate_and_score.write_jsonl_0600(frozen_sel, sel_normal["r2_sel"])
            generate_and_score.write_jsonl_0600(frozen_rand, sel_normal["r2_rand"])
            orig_frozen_sel_bytes = frozen_sel.read_bytes()
            orig_frozen_rand_bytes = frozen_rand.read_bytes()

            # 3. Run filter-only with tokenizer -> writes to frozen_refilter/ byte-identical to frozen/
            rc = generate_and_score.main(
                [
                    "--mode", "filter-only",
                    "--run-dir", str(run_dir),
                    "--train-problems-jsonl", "/unused",
                    "--seed", "42",
                ],
                tokenizer=tok,
            )
            self.assertEqual(rc, 0)
            refilter_sel = run_dir / "frozen_refilter" / "r2_sel_dialogues.jsonl"
            refilter_rand = run_dir / "frozen_refilter" / "r2_rand_dialogues.jsonl"
            self.assertEqual(refilter_sel.read_bytes(), orig_frozen_sel_bytes)
            self.assertEqual(refilter_rand.read_bytes(), orig_frozen_rand_bytes)
            # Original frozen/ untouched
            self.assertEqual(frozen_sel.read_bytes(), orig_frozen_sel_bytes)

            # 4. Re-running filter-only when frozen_refilter/ already exists MUST refuse overwrite
            with self.assertRaisesRegex(FileExistsError, "FILTER_ONLY_REFUSED_OVERWRITE"):
                generate_and_score.main(
                    [
                        "--mode", "filter-only",
                        "--run-dir", str(run_dir),
                        "--train-problems-jsonl", "/unused",
                    ],
                    tokenizer=tok,
                )

    def test_residual_tag_text_tag_classified_as_text_before_tag(self) -> None:
        """Inbox #13 Item 3 test 2: 'tag, text, tag' MUST be classified as text_before_tag (category 2),
        while pure repeated tags ('tag, tag') stay tag_only (category 1).
        """
        r_tag_text_tag = _make_record(
            "p1", 0, 0.50, "<think>plan</think></think>hidden reasoning</think>Subtract 3 from both sides."
        )
        r_tag_only_multi = _make_record(
            "p2", 0, 0.40, "<think>plan</think></think>   </think>Subtract 3 from both sides."
        )

        c1 = count_residual_close_think([r_tag_text_tag])
        self.assertEqual(c1["tag_only_turns"], 0)
        self.assertEqual(c1["text_before_tag_turns"], 1)
        self.assertEqual(c1["text_before_tag_dialogues"], 1)

        c2 = count_residual_close_think([r_tag_only_multi])
        self.assertEqual(c2["tag_only_turns"], 1)
        self.assertEqual(c2["tag_only_dialogues"], 1)
        self.assertEqual(c2["text_before_tag_turns"], 0)


if __name__ == "__main__":
    unittest.main()
