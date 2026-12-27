"""Synthetic unit tests for T-074 Inbox #9 & #11 cross-homework validation.

Covers every required scenario:
  1. Ties (并列第一取平均)
  2. All-equal lessons (全同分记 0，留在分母)
  3. Full-score and zero-score block proportions (满分和零分比例)
  4. Duplicate variants: overlap with original problem & between variants (exact_no_ws,
     NFKC, 5-gram Jaccard >= 0.8), prioritizing author (paper_transfer) over self,
     else smallest variant ID, without looking at scores
  5. Single-variant problems excluded after dedup
  6. < 2 hard-qualified lessons excluded from qualified scope while kept in all scope
  7. Chunk bleed guard & chunk aliasing / length validation (两块串用)
  8. Cross-problem mismatch guard (换题错配)
  9. Missing / unloadable tokenizer stops immediately without char fallback (Inbox #11)
  10. Qualified count mismatch (!= 2420 or != 668) stops immediately without outputting
      advantage/drop numbers (Inbox #11)
  11. Real T-081 ``filter_and_select.select_r2_datasets`` end-to-end call with a fake
      tokenizer + subgroup split (self->author, author->self, self->self) + <300 gate
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from training.t074_cross_hw_eval import cross_hw_eval as ch


class _FakeTokenizer:
    """Minimal tokenizer implementing .encode() for T-081 build_sft_turn."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [i + 1 for i, _ in enumerate(str(text).split())]


def _valid_t053_messages() -> list[dict[str, str]]:
    tail = (
        "\n[STATE]\n"
        "goal: solve equation\n"
        "known: linear form\n"
        "gap: isolate x\n"
        "next: ask student to subtract 2"
    )
    return [
        {"role": "user", "content": "Help me solve 2x + 2 = 10."},
        {"role": "assistant", "content": f"<think>Step 1 reasoning.{tail}</think>What should we subtract from both sides?"},
        {"role": "user", "content": "Subtract 2 to get 2x = 8."},
        {"role": "assistant", "content": f"<think>Step 2 reasoning.{tail}</think>Great, now divide both sides by 2."},
        {"role": "user", "content": "x = 4, so \\boxed{4}."},
        {"role": "assistant", "content": f"<think>Step 3 closing.{tail}</think>Well done! You found the answer."},
    ]


def _make_lesson(
    sid: str,
    didx: int,
    chunks_by_vid: dict[str, tuple[list[int], list[int]]],
    *,
    qualified: bool = True,
) -> dict:
    return {
        "source_id": sid,
        "dialogue_idx": didx,
        "problem": f"Original problem {sid}: solve 2x + 2 = 10.",
        "answer": "4",
        "messages": _valid_t053_messages(),
        "finish_reason": "end_of_conversation",
        "tech_failed": False,
        "posttest_tech_failed": False,
        "ever_solved": qualified,
        "worked_boxed_correct": qualified,
        "blanked_turns": 0,
        "tutor_turns": 3,
        "truncated_seq": False,
        "hit_turn_cap_turns": 0,
        "teaching": "OK" if qualified else "REJECT",
        "no_leak": "OK",
        "mean_delta_transfer": 0.25 if qualified else -0.1,
        "posttest_chunks": {
            vid: {"chunk_a": list(ca), "chunk_b": list(cb), "p_pre": 0.25}
            for vid, (ca, cb) in chunks_by_vid.items()
        },
    }


def _bits(k: int, n: int = 8) -> list[int]:
    return [1] * k + [0] * (n - k)


class TestT074CrossHomeworkEval(unittest.TestCase):
    def test_deduplication_rules_and_priority(self) -> None:
        orig = "Find the value of x if 3x + 5 = 20."
        variants = [
            # Exact whitespace-stripped match with original -> drop
            {"variant_id": "v_orig_ws", "origin": "self_generated", "problem": "Find the value of x if 3x+5=20."},
            # NFKC + LaTeX space match with original -> drop
            {"variant_id": "v_orig_nfkc", "origin": "self_generated", "problem": "Find the value of ｘ if 3x\\quad+5=20."},
            # 5-gram Jaccard >= 0.8 with original -> drop
            {"variant_id": "v_orig_jac", "origin": "self_generated", "problem": "Find the value of x if 3x + 5 = 20!"},
            # Self-generated variant v10 (higher id than v2)
            {"variant_id": "v10", "origin": "self_generated", "problem": "Compute the area of a right triangle with legs 6 and 8."},
            # Author variant duplicating v10 via NFKC -> author MUST win even if id is later
            {"variant_id": "v99", "origin": "paper_transfer", "problem": "Compute the area of a right triangle with legs ６ and ８."},
            # Self-generated v2 and v3 identical -> v2 (smaller id) MUST win
            {"variant_id": "v3", "origin": "self_generated", "problem": "What is the sum of the interior angles of a regular hexagon?"},
            {"variant_id": "v2", "origin": "self_generated", "problem": "What is the sum of the interior angles of a regular hexagon?"},
        ]
        kept, st = ch.deduplicate_problem_variants(orig, variants)
        self.assertEqual([v["variant_id"] for v in kept], ["v99", "v2"])
        self.assertEqual(st["dropped_orig_total"], 3)
        self.assertEqual(st["dropped_orig_exact"], 1)
        self.assertEqual(st["dropped_orig_nfkc_only"], 1)
        self.assertEqual(st["dropped_orig_jaccard5_only"], 1)
        self.assertEqual(st["dropped_between_total"], 2)
        self.assertEqual(st["variants_after"], 2)

    def test_ties_all_equal_full_zero_and_exact_advantage_math(self) -> None:
        # 1 problem with 4 lessons and 2 variants (v_self, v_auth)
        # On v_self chunk_a: lessons 0 & 1 tie at 8/8 (1.0), lessons 2 & 3 at 0/8 (0.0)
        # On v_auth chunk_b: lessons [1.0, 0.5, 0.0, 0.0] -> mean = 0.375
        #   cross (select v_self_a -> eval v_auth_b): top={0,1} -> mean(1.0, 0.5)=0.75 -> adv = +0.375
        #   same (select v_auth_a -> eval v_auth_b): v_auth_a=[1.0, 0.0, 0.0, 0.0] -> top={0} -> 1.0 - 0.375 = +0.625
        # On v_self chunk_b: all equal [0.5, 0.5, 0.5, 0.5] -> all-equal => cross (v_self_b->v_auth_a) = 0.0
        # On v_auth chunk_b -> eval v_auth_a: top={0} -> 1.0 - 0.25 = +0.75
        # Wait: let's verify pair (v_self -> v_auth):
        #   cross = 0.5 * (0.375 + 0.0) * 100 = 18.75 pp
        #   same  = 0.5 * (0.625 + 0.75) * 100 = 68.75 pp
        #   drop  = 68.75 - 18.75 = 50.00 pp
        probs = [
            {
                "source_id": "p1",
                "problem": "Original problem p1 unrelated text about polynomials.",
                "answer": "4",
                "variants": [
                    {"variant_id": "v_self", "origin": "self_generated", "problem": "Solve for y in 7y - 3 = 25 completely."},
                    {"variant_id": "v_auth", "origin": "paper_transfer", "problem": "Determine the perimeter of a circle of radius 9."},
                ],
            }
        ]
        lessons = [
            _make_lesson("p1", 0, {"v_self": (_bits(8), _bits(4)), "v_auth": (_bits(8), _bits(8))}),
            _make_lesson("p1", 1, {"v_self": (_bits(8), _bits(4)), "v_auth": (_bits(0), _bits(4))}),
            _make_lesson("p1", 2, {"v_self": (_bits(0), _bits(4)), "v_auth": (_bits(0), _bits(0))}),
            _make_lesson("p1", 3, {"v_self": (_bits(0), _bits(4)), "v_auth": (_bits(0), _bits(0))}),
        ]
        res = ch.run_cross_homework_evaluation(
            problem_rows=probs,
            lesson_rows=lessons,
            tokenizer=_FakeTokenizer(),
            expected_total_problems=1,
            expected_total_lessons=4,
            expected_qualified_lessons=4,
            expected_ge2_qualified_problems=1,
            n_boot=200,
            seed=42,
        )
        q = res["qualified"]
        self.assertEqual(q["n_valid_problems"], 1)
        self.assertFalse(q["sample_size_gate_ge_300"])
        s2a = q["categories"]["self_to_author"]
        self.assertAlmostEqual(s2a["cross_adv_pp"], 18.75, places=4)
        self.assertAlmostEqual(s2a["same_adv_pp"], 68.75, places=4)
        self.assertAlmostEqual(s2a["drop_pp"], 50.0, places=4)
        self.assertGreater(q["diagnostics"]["cross_tie_rate"], 0.0)
        self.assertGreater(q["diagnostics"]["cross_all_equal_rate"], 0.0)
        self.assertGreater(q["diagnostics"]["full_score_block_rate"], 0.0)
        self.assertGreater(q["diagnostics"]["zero_score_block_rate"], 0.0)

    def test_single_variant_and_lt2_qualified_lessons_handling(self) -> None:
        probs = [
            # p_single: 2nd variant duplicates 1st -> only 1 variant after dedup -> excluded from both scopes
            {
                "source_id": "p_single",
                "problem": "Original p_single about prime numbers.",
                "answer": "4",
                "variants": [
                    {"variant_id": "v0", "origin": "self_generated", "problem": "Find the gcd of 84 and 126 step by step."},
                    {"variant_id": "v1", "origin": "self_generated", "problem": "Find the gcd of 84 and 126 step by step."},
                ],
            },
            # p_one_qual: 2 distinct variants, only 1 qualified lesson out of 4 -> excluded from qualified, KEPT in all
            {
                "source_id": "p_one_qual",
                "problem": "Original p_one_qual about quadratic roots.",
                "answer": "4",
                "variants": [
                    {"variant_id": "v0", "origin": "self_generated", "problem": "Compute 15 squared minus 9 squared carefully."},
                    {"variant_id": "v1", "origin": "self_generated", "problem": "How many diagonals does a convex octagon have?"},
                ],
            },
            # p_good: 3 distinct variants (1 author + 2 self), 2 qualified lessons -> KEPT in both scopes
            {
                "source_id": "p_good",
                "problem": "Original p_good about combinatorics.",
                "answer": "4",
                "variants": [
                    {"variant_id": "v0", "origin": "paper_transfer", "problem": "Evaluate the determinant of a 2x2 matrix [[3,1],[2,5]]."},
                    {"variant_id": "v1", "origin": "self_generated", "problem": "Find the slope of the line passing through (1,2) and (5,10)."},
                    {"variant_id": "v2", "origin": "self_generated", "problem": "Convert 3/8 into a terminating decimal number."},
                ],
            },
        ]
        lessons = []
        for d in range(4):
            lessons.append(_make_lesson("p_single", d, {"v0": (_bits(4), _bits(4)), "v1": (_bits(4), _bits(4))}, qualified=True))
            lessons.append(_make_lesson("p_one_qual", d, {"v0": (_bits(8 if d == 0 else 2), _bits(6 if d == 0 else 2)), "v1": (_bits(7 if d == 0 else 1), _bits(7 if d == 0 else 1))}, qualified=(d == 0)))
            lessons.append(_make_lesson("p_good", d, {
                "v0": (_bits(8 if d == 0 else 2), _bits(7 if d == 0 else 1)),
                "v1": (_bits(8 if d == 0 else 2), _bits(6 if d == 0 else 2)),
                "v2": (_bits(7 if d == 0 else 1), _bits(7 if d == 0 else 2)),
            }, qualified=(d < 2)))

        # Qualified lessons: 4 (p_single) + 1 (p_one_qual) + 2 (p_good) = 7; >=2 qualified probs pre-dedup = 2 (p_single, p_good)
        res = ch.run_cross_homework_evaluation(
            problem_rows=probs,
            lesson_rows=lessons,
            tokenizer=_FakeTokenizer(),
            expected_total_problems=3,
            expected_total_lessons=12,
            expected_qualified_lessons=7,
            expected_ge2_qualified_problems=2,
            n_boot=200,
            seed=42,
        )
        self.assertEqual(res["dedup"]["problems_lt2_variants_after_dedup"], 1)
        self.assertEqual(res["qualified"]["n_valid_problems"], 1)
        self.assertEqual(res["qualified"]["excluded_lt2_variants"], 1)
        self.assertEqual(res["qualified"]["excluded_lt2_lessons"], 1)
        self.assertEqual(res["all"]["n_valid_problems"], 2)
        self.assertEqual(res["all"]["excluded_lt2_variants"], 1)
        self.assertEqual(res["all"]["excluded_lt2_lessons"], 0)
        # p_good has 1 author + 2 self -> 6 ordered pairs: 2 self->author, 2 author->self, 2 self->self
        q_cats = res["qualified"]["categories"]
        self.assertEqual(q_cats["all_pairs"]["n_ordered_pairs"], 6)
        self.assertEqual(q_cats["self_to_author"]["n_ordered_pairs"], 2)
        self.assertEqual(q_cats["author_to_self"]["n_ordered_pairs"], 2)
        self.assertEqual(q_cats["self_to_self"]["n_ordered_pairs"], 2)

    def test_chunk_bleed_and_cross_problem_mismatch_raise(self) -> None:
        # 1. Selecting and evaluating on same chunk tag must raise CHUNK_BLEED_ERROR
        with self.assertRaises(ValueError) as ctx1:
            ch._select_and_eval_one_dir([1.0, 0.0], [1.0, 0.0], sel_chunk_tag="a", eval_chunk_tag="a")
        self.assertIn("CHUNK_BLEED_ERROR", str(ctx1.exception))

        # 2. Aliased chunk_a is chunk_b list object must raise CHUNK_ALIAS_ERROR
        shared = _bits(4)
        bad_alias_rec = _make_lesson("p1", 0, {"v0": (_bits(4), _bits(4))})
        bad_alias_rec["posttest_chunks"]["v0"]["chunk_a"] = shared
        bad_alias_rec["posttest_chunks"]["v0"]["chunk_b"] = shared
        with self.assertRaises(ValueError) as ctx2:
            ch.extract_lesson_chunk_rates(bad_alias_rec, expected_source_id="p1", required_vids=["v0"])
        self.assertIn("CHUNK_ALIAS_ERROR", str(ctx2.exception))

        # 3. Cross-problem mismatch in extract_lesson_chunk_rates and pipeline must raise
        wrong_rec = _make_lesson("p_other", 0, {"v0": (_bits(4), _bits(4))})
        with self.assertRaises(ValueError) as ctx3:
            ch.extract_lesson_chunk_rates(wrong_rec, expected_source_id="p1", required_vids=["v0"])
        self.assertIn("CROSS_PROBLEM_MISMATCH", str(ctx3.exception))

        probs = [{"source_id": "p1", "problem": "Orig p1", "answer": "4", "variants": []}]
        with self.assertRaises(ValueError) as ctx4:
            ch.run_cross_homework_evaluation(
                problem_rows=probs,
                lesson_rows=[wrong_rec],
                tokenizer=_FakeTokenizer(),
                expected_total_problems=1,
                expected_total_lessons=1,
                expected_qualified_lessons=None,
                expected_ge2_qualified_problems=None,
            )
        self.assertIn("CROSS_PROBLEM_MISMATCH", str(ctx4.exception))

    def test_missing_tokenizer_aborts_without_char_fallback(self) -> None:
        # 1. Directory missing -> load_original_tokenizer raises TOKENIZER_LOAD_FAILED
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(RuntimeError) as ctx1:
                ch.load_original_tokenizer(Path(td) / "nonexistent_tokenizer")
            self.assertIn("TOKENIZER_LOAD_FAILED", str(ctx1.exception))

        # 2. Passing tokenizer=None to recompute_t081_hard_qualification must raise TOKENIZER_MISSING
        lesson = _make_lesson("p1", 0, {"v0": (_bits(4), _bits(4))})
        with self.assertRaises(RuntimeError) as ctx2:
            ch.recompute_t081_hard_qualification(
                [lesson],
                gold_answers_by_source={"p1": "4"},
                tokenizer=None,
                expected_qualified_lessons=1,
                expected_ge2_qualified_problems=0,
            )
        self.assertIn("TOKENIZER_MISSING", str(ctx2.exception))

    def test_count_mismatch_aborts_before_any_analysis(self) -> None:
        probs = [
            {
                "source_id": "p1",
                "problem": "Orig p1",
                "answer": "4",
                "variants": [
                    {"variant_id": "v0", "origin": "self_generated", "problem": "Variant A distinct problem text."},
                    {"variant_id": "v1", "origin": "self_generated", "problem": "Variant B another distinct text."},
                ],
            }
        ]
        lessons = [
            _make_lesson("p1", d, {"v0": (_bits(4), _bits(4)), "v1": (_bits(4), _bits(4))}, qualified=True)
            for d in range(4)
        ]
        # Mismatched qualified_lessons (4 != 2420)
        with self.assertRaises(RuntimeError) as ctx1:
            ch.run_cross_homework_evaluation(
                problem_rows=probs,
                lesson_rows=lessons,
                tokenizer=_FakeTokenizer(),
                expected_total_problems=1,
                expected_total_lessons=4,
                expected_qualified_lessons=2420,
                expected_ge2_qualified_problems=1,
            )
        self.assertIn("COUNT_MISMATCH_ABORT", str(ctx1.exception))

        # Mismatched ge2_qualified_problems (1 != 668)
        with self.assertRaises(RuntimeError) as ctx2:
            ch.run_cross_homework_evaluation(
                problem_rows=probs,
                lesson_rows=lessons,
                tokenizer=_FakeTokenizer(),
                expected_total_problems=1,
                expected_total_lessons=4,
                expected_qualified_lessons=4,
                expected_ge2_qualified_problems=668,
            )
        self.assertIn("COUNT_MISMATCH_ABORT", str(ctx2.exception))

    def test_forbidden_path_guard(self) -> None:
        for bad in (
            Path("/dev/shm/zhujie_a_group/t081_work/run_v1/stage1_full"),
            Path("/data/runs/dev500_ids.jsonl"),
            Path("/data/runs/t056_test500_cs_bsp_27b_v1"),
        ):
            with self.assertRaises(ValueError):
                ch.assert_safe_input_path(bad)

    def test_cli_aborts_cleanly_on_missing_tokenizer_zero_prose(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "backup_clean"
            (bdir / "transcripts").mkdir(parents=True)
            (bdir / "stage1_train_problems.jsonl").write_text(
                json.dumps({"source_id": "p1", "problem": "SECRET_PROBLEM_TEXT", "answer": "4", "variants": []}) + "\n",
                encoding="utf-8",
            )
            (bdir / "transcripts" / "a7_r2_rollouts.jsonl").write_text("{}\n", encoding="utf-8")
            rc = ch.main(["--backup-dir", str(bdir), "--tokenizer-dir", str(Path(td) / "missing_tok")])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
