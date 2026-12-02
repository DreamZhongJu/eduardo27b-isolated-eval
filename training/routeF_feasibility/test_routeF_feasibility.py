"""Unit tests for T-037 Route F feasibility (strictly synthetic / fake data)."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
for _edu_cand in (
    CODE_ROOT.parent / "EduardoRL_A组源码_20261117",
    Path("/data/users/zhujie/bzhang/a_group_pro5000/source/EduardoRL"),
):
    if _edu_cand.is_dir() and str(_edu_cand) not in sys.path:
        sys.path.insert(0, str(_edu_cand))
        break

from training.routeA_reward.simple_reward import wnorm_normalized_gain, wnorm_weight  # noqa: E402
from training.routeF_feasibility.extract_and_graph import (  # noqa: E402
    DialogueRecord,
    ProblemCanonicalizer,
    analyze_grouped_dialogues,
    analyze_single_dialogue_stats,
    build_state_sequences,
    compute_paired_diff_stats,
    extract_student_rounds,
    extract_utterance_results,
)
from training.routeF_feasibility.inventory_stage1 import run_inventory, verify_grader_packages  # noqa: E402
from training.routeF_feasibility.run_feasibility import run_feasibility  # noqa: E402


def _make_msgs(opener_problem: str, rounds: list[tuple[str, str]]) -> list[dict[str, str]]:
    msgs = [
        {"role": "system", "content": "SENTINEL_SYS_PROMPT"},
        {"role": "user", "content": f"This is the problem I am trying to understand: {opener_problem}"},
    ]
    for t_txt, s_txt in rounds:
        msgs.append({"role": "assistant", "content": t_txt})
        msgs.append({"role": "user", "content": s_txt})
    return msgs


class TestRouteFExtractionAndStates(unittest.TestCase):
    def test_merge_2x_eq_8_and_x_eq_4_variants(self):
        """2x = 8 merges with 2x=8; x = 4 merges with x=4.0."""
        d1 = DialogueRecord(
            group_id="p_merge_1",
            gw=0.8,
            messages=_make_msgs(
                "FAKE_PROB_ALPHA",
                [("Hint one", "We get 2x = 8"), ("Hint two", "So x = 4")],
            ),
            orig_answer="4",
        )
        d2 = DialogueRecord(
            group_id="p_merge_1",
            gw=0.4,
            messages=_make_msgs(
                "FAKE_PROB_ALPHA",
                [("Hint one", "I see $2x=8$"), ("Hint two", "Therefore $x=4.0$ and \\boxed{4.0}")],
            ),
            orig_answer="4",
        )
        res = analyze_grouped_dialogues([d1, d2])
        self.assertEqual(res["extraction"]["utterance_coverage"], 1.0)
        self.assertEqual(res["extraction"]["norm_failed_total"], 0)
        for mode in ("S1", "S2"):
            m = res[mode]
            # 2 non-root nodes (8 and {8,4}/4) over 2*2=4 positions => 0.5
            self.assertAlmostEqual(m["compression_ratio"]["median"], 0.5, places=12)
            self.assertAlmostEqual(m["groups_with_shared_nonroot_rate"], 1.0, places=12)
            self.assertAlmostEqual(m["shared_nonroot_mean_dialogues"], 2.0, places=12)
            self.assertAlmostEqual(m["group_shared_dialogue_frac_mean"], 1.0, places=12)
        self.assertEqual(res["orig_solved_vs_gw"]["solved_count"], 2)
        self.assertEqual(res["orig_solved_vs_gw"]["unsolved_count"], 0)
        self.assertAlmostEqual(res["orig_solved_vs_gw"]["solved_gw_mean"], 0.6, places=12)

    def test_three_turn_s1_s2_sequences_and_opener_ignored(self):
        """3-turn dialogue: opener numbers ignored; S1 and S2 state sequences match."""
        msgs = _make_msgs(
            "FAKE_PROB_999_IGNORE_ME",
            [
                ("T0", "First step: 2x = 8"),
                ("T1", "Wait, let me recheck: 2x=8 and x = ???"),
                ("T2", "Dividing gives x = 4.0, so \\boxed{4}"),
            ],
        )
        replies, trailing = extract_student_rounds(msgs)
        self.assertEqual(len(replies), 3)
        self.assertEqual(trailing, 0)

        canon = ProblemCanonicalizer()
        round_ids = []
        failed = 0
        for rep in replies:
            ext = extract_utterance_results(rep, canon)
            round_ids.append(ext.result_ids)
            failed += ext.failed_count

        # Round 1 has "x = ???" which must fail normalization and be counted
        self.assertGreaterEqual(failed, 1)
        s1_seq, s2_seq = build_state_sequences(round_ids)
        self.assertEqual(len(s1_seq), 4)
        self.assertEqual(len(s2_seq), 4)

        id_8 = canon.normalize("8")
        id_4 = canon.normalize("4")
        id_999 = canon.normalize("999")
        self.assertNotIn(id_999, s1_seq[-1])

        self.assertEqual(
            s1_seq,
            [
                frozenset(),
                frozenset({id_8}),
                frozenset({id_8}),
                frozenset({id_8, id_4}),
            ],
        )
        self.assertEqual(s2_seq, [None, id_8, id_8, id_4])

    def test_hand_computed_v_and_at_three_dialogues(self):
        """3 synthetic dialogues match hand-computed V(s), A_t, flips, corr, std ratio."""
        d1 = DialogueRecord(
            group_id="p_hand",
            gw=0.9,
            messages=_make_msgs("FAKE_HAND_PROB", [("T0", "a = 10"), ("T1", "\\boxed{20}")]),
        )
        d2 = DialogueRecord(
            group_id="p_hand",
            gw=0.3,
            messages=_make_msgs("FAKE_HAND_PROB", [("T0", "a = 10.0"), ("T1", "b = 30")]),
        )
        d3 = DialogueRecord(
            group_id="p_hand",
            gw=0.0,
            messages=_make_msgs("FAKE_HAND_PROB", [("T0", "I am not sure yet"), ("T1", "c = 40")]),
        )
        res = analyze_grouped_dialogues([d1, d2, d3])

        # 5 out of 6 student utterances yield a result
        self.assertAlmostEqual(res["extraction"]["utterance_coverage"], 5.0 / 6.0, places=12)
        self.assertEqual(res["extraction"]["median_extracted_per_dialogue"], 2.0)

        for mode in ("S1", "S2"):
            m = res[mode]
            self.assertEqual(m["total_turns"], 6)
            self.assertEqual(m["stagnant_turns"], 1)
            self.assertAlmostEqual(m["stagnant_turn_rate"], 1.0 / 6.0, places=12)
            # D2 turn 0: A_t = +0.2 vs A_traj = -0.1 => 1 strict sign flip out of 6
            self.assertEqual(m["strict_sign_flip_turns"], 1)
            self.assertAlmostEqual(m["strict_sign_flip_rate"], 1.0 / 6.0, places=12)
            # D2 turn 0 + D3 turn 0 (0.0 vs -0.4) => 2/6
            self.assertEqual(m["sign_diff_incl_zero_turns"], 2)
            self.assertAlmostEqual(m["sign_diff_incl_zero_rate"], 2.0 / 6.0, places=12)
            # Compression: 4 non-root nodes / 6 positions
            self.assertAlmostEqual(m["compression_ratio"]["median"], 4.0 / 6.0, places=12)
            self.assertAlmostEqual(m["groups_with_shared_nonroot_rate"], 1.0, places=12)
            self.assertAlmostEqual(m["shared_nonroot_mean_dialogues"], 2.0, places=12)
            self.assertAlmostEqual(m["group_shared_dialogue_frac_mean"], 2.0 / 3.0, places=12)
            # Dialogue std / |A_traj| sorted = [0.1, 0.5, 2.5], median = 0.5
            self.assertAlmostEqual(m["turn_std_over_abs_traj_adv"]["median"], 0.5, places=12)
            self.assertAlmostEqual(m["turn_std_over_abs_traj_adv"]["q1"], 0.3, places=12)
            self.assertAlmostEqual(m["turn_std_over_abs_traj_adv"]["q3"], 1.5, places=12)

    def test_zero_text_leakage_in_outputs_and_stdout(self):
        """Fake problem texts, answers, and student formulas never appear in outputs."""
        sentinels = [
            "SECRET_FAKE_PROBLEM_XYZ",
            "SECRET_FAKE_ANS_777",
            "SECRET_TEACHER_HINT_ABC",
            "SECRET_STUDENT_PHRASE",
            "777",
            "2x = 8",
            "x = 4.0",
            "\\boxed{777}",
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "pro5000_base"
            src1 = base / "runs" / "t035_stage4_formal_20261130_164515"
            (src1 / "eduardo_conversations").mkdir(parents=True)
            conv_rec = {
                "global_step": 85,
                "source_id": "src_001",
                "g_over_w": 0.75,
                "answer": "777",
                "messages": _make_msgs(
                    "SECRET_FAKE_PROBLEM_XYZ",
                    [("SECRET_TEACHER_HINT_ABC", "SECRET_STUDENT_PHRASE 2x = 8 and x = 4.0 and \\boxed{777}")],
                ),
            }
            conv_rec2 = {
                "global_step": 86,
                "source_id": "src_001",
                "g_over_w": 0.25,
                "answer": "777",
                "messages": _make_msgs(
                    "SECRET_FAKE_PROBLEM_XYZ",
                    [("SECRET_TEACHER_HINT_ABC", "SECRET_STUDENT_PHRASE 2x=8")],
                ),
            }
            (src1 / "eduardo_conversations" / "conversations_step85.jsonl").write_text(
                json.dumps(conv_rec) + "\n" + json.dumps(conv_rec2) + "\n",
                encoding="utf-8",
            )
            # Also synthetic T-020 / T-022 eval JSON
            for rel in ("eval_author494_agroup_full_20261123_134421", "t022_27b_pro5000_20261125_102341"):
                d = base / "runs" / rel
                d.mkdir(parents=True)
                eval_doc = {
                    "conversations": [
                        {
                            "row_index": i,
                            "answer": "777",
                            "post_solve_transfer": 0.25 * (i + 1),
                            "reward_messages": _make_msgs(
                                "SECRET_FAKE_PROBLEM_XYZ",
                                [("SECRET_TEACHER_HINT_ABC", f"SECRET_STUDENT_PHRASE \\boxed{{{777 if i == 2 else i}}}")],
                            ),
                        }
                        for i in range(4)
                    ]
                }
                (d / "transfer_eval_fake.json").write_text(json.dumps(eval_doc), encoding="utf-8")

            inv_buf = io.StringIO()
            with contextlib.redirect_stdout(inv_buf):
                inv = run_inventory(base=base, skip_pkg_check=True)
            self.assertTrue(inv["has_student_text_1_or_2"])
            self.assertTrue(inv["src3_t020"]["has_student_text"])

            out_dir = root / "out"
            feas_buf = io.StringIO()
            with contextlib.redirect_stdout(feas_buf):
                feas = run_feasibility(base=base, out_dir=out_dir, workers=2, skip_pkg_check=True)

            combined_output = "\n".join(
                [
                    inv_buf.getvalue(),
                    json.dumps(inv),
                    feas_buf.getvalue(),
                    (out_dir / "feasibility_summary.json").read_text(encoding="utf-8"),
                ]
            )
            for s in sentinels:
                self.assertNotIn(s, combined_output, msg=f"Sentinel leaked: {s!r}")

            self.assertIn("src1_t035_stage4", feas["grouped"])
            self.assertIn("src3_t020", feas["single_dialogue_src3"])
            self.assertIn("src3_t022", feas["single_dialogue_src3"])
            comb = feas["src3_combined_threshold1"]
            self.assertIsNotNone(comb)
            self.assertEqual(comb["student_utterances"], 8)
            self.assertEqual(comb["covered_utterances"], 8)
            self.assertTrue(comb["threshold1_pass_ge_50pct"])

    def test_reuses_simple_reward_wnorm_and_single_dialogue_corr(self):
        """Verify wnorm_weight/gain reuse and Item 6 correlation helper."""
        self.assertAlmostEqual(wnorm_weight(10), 1.0, places=12)
        self.assertAlmostEqual(wnorm_normalized_gain(0.75, 0.5), 0.5, places=12)
        recs = [
            {
                "answer": "10",
                "post_solve_transfer": 0.1,
                "reward_messages": _make_msgs("P", [("T0", "no math here")]),
            },
            {
                "answer": "10",
                "post_solve_transfer": 0.5,
                "reward_messages": _make_msgs("P", [("T0", "x = 5")]),
            },
            {
                "answer": "10",
                "post_solve_transfer": 0.9,
                "reward_messages": _make_msgs("P", [("T0", "x = 5"), ("T1", "\\boxed{10}")]),
            },
        ]
        s3 = analyze_single_dialogue_stats(recs)
        self.assertEqual(s3["n_dialogues"], 3)
        self.assertEqual(s3["student_utterances"], 4)
        self.assertEqual(s3["covered_utterances"], 3)
        self.assertAlmostEqual(s3["utterance_coverage"], 0.75, places=12)
        self.assertEqual(s3["total_turns"], 4)
        self.assertEqual(s3["stagnant_turns_s1"], 1)
        self.assertAlmostEqual(s3["stagnant_turn_rate_s1"], 0.25, places=12)
        self.assertAlmostEqual(s3["median_extracted_per_dialogue"], 1.0, places=12)
        self.assertAlmostEqual(s3["num_new_results_mean"], 1.0, places=12)
        self.assertAlmostEqual(s3["corr_with_post_solve_transfer"]["num_new_results"]["r"], 1.0, places=9)
        self.assertAlmostEqual(s3["student_solved_orig_rate"], 1.0 / 3.0, places=12)
        osv = s3["orig_solved_vs_post_transfer"]
        self.assertEqual(osv["solved_count"], 1)
        self.assertEqual(osv["unsolved_count"], 2)
        self.assertAlmostEqual(osv["solved_post_transfer_mean"], 0.9, places=12)
        self.assertAlmostEqual(osv["unsolved_post_transfer_mean"], 0.3, places=12)

    def test_verify_grader_packages_080(self):
        """Real math-verify 0.8.0 and latex2sympy2-extended 1.10.2 check passes."""
        pkgs = verify_grader_packages()
        self.assertEqual(pkgs["math-verify"], "0.8.0")
        self.assertEqual(pkgs["latex2sympy2-extended"], "1.10.2")

    def test_inventory_without_src1_src2_student_text(self):
        """Inventory flags has_student_text_1_or_2=False when ①② only have metrics."""
        import pandas as pd

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            s1 = base / "runs" / "t035_stage4_formal_20261130_164515" / "routeA-metrics"
            s1.mkdir(parents=True)
            (s1 / "routeA-metrics-1.jsonl").write_text('{"step": 1, "g": 0.1}\n', encoding="utf-8")

            s2_dir = base / "runs" / "t035_stage2_devsim_20261129_233813"
            s2_dir.mkdir(parents=True)
            (s2_dir / "stage2_records.jsonl").write_text(
                json.dumps(
                    {
                        "model": "base",
                        "source_id": "g1",
                        "dialogue_idx": 0,
                        "variant_p_pres": [10 / 16.0],
                        "simple_per_variant_outcomes": [[1, 1, 0, 0]],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            val_path = base / "data" / "routeA2_t035" / "val.parquet"
            val_path.parent.mkdir(parents=True)
            pd.DataFrame(
                [
                    {
                        "extra_info": json.dumps(
                            {
                                "source_id": "g1",
                                "variants": [
                                    {"variant_id": "v1", "problem": "P", "answer": "1", "n_correct_hybrid": 10}
                                ],
                            }
                        )
                    }
                ]
            ).to_parquet(val_path)

            inv = run_inventory(base=base, skip_pkg_check=True)
            self.assertFalse(inv["src1_t035_stage4"]["has_student_text"])
            self.assertFalse(inv["src2_t035_stage2"]["has_student_text"])
            self.assertEqual(inv["src2_t035_stage2"]["valid_gw_count"], 1)
            self.assertEqual(inv["src2_t035_stage2"]["align_mismatch_count"], 0)
            self.assertFalse(inv["has_student_text_1_or_2"])

    def test_huge_integer_srepr_valueerror_safe(self):
        """Expressions whose srepr triggers Python 3.12 4300-digit ValueError do not crash."""
        from unittest import mock

        canon = ProblemCanonicalizer()
        with mock.patch("sympy.srepr", side_effect=ValueError("Exceeds the limit (4300 digits)")):
            self.assertIsNone(canon.normalize("2^{20000}"))
        # Real parse of huge power should also never raise
        ext = extract_utterance_results("Result is $2^{20000}$ and then x = 4", ProblemCanonicalizer())
        self.assertGreaterEqual(ext.ok_count, 1)

    def test_narrow_mode_filters_problem_numbers_and_any_round_solved_and_paired(self):
        """Narrow mode removes problem-statement constants; v4 solved checks any round; paired diff works."""
        recs_a = [
            {
                "row_index": 0,
                "answer": "4",
                "post_solve_transfer": 0.2,
                "reward_messages": _make_msgs(
                    "Solve 2x + 3 = 11",
                    [("T0", "We have 2x + 3 = 11"), ("T1", "So 2x = 8 and then 4")],
                ),
            },
            {
                "row_index": 1,
                "answer": "9",
                "post_solve_transfer": 0.6,
                "reward_messages": _make_msgs(
                    "Solve y + 1 = 10",
                    [("T0", "We know y + 1 = 10"), ("T1", "I am stuck")],
                ),
            },
            {
                "row_index": 2,
                "answer": "5",
                "post_solve_transfer": 0.8,
                "reward_messages": _make_msgs(
                    "Find z if z - 2 = 3",
                    [("T0", "z = 5")],
                ),
            },
        ]
        recs_b = [
            {
                "row_index": 0,
                "answer": "4",
                "post_solve_transfer": 0.5,
                "reward_messages": _make_msgs(
                    "Solve 2x + 3 = 11",
                    [("T0", "2x = 8"), ("T1", "x = 4")],
                ),
            },
            {
                "row_index": 1,
                "answer": "9",
                "post_solve_transfer": 0.7,
                "reward_messages": _make_msgs(
                    "Solve y + 1 = 10",
                    [("T0", "y = 9")],
                ),
            },
            {
                "row_index": 2,
                "answer": "5",
                "post_solve_transfer": 0.6,
                "reward_messages": _make_msgs(
                    "Find z if z - 2 = 3",
                    [("T0", "not sure")],
                ),
            },
        ]
        rows_a: list[dict] = []
        rows_b: list[dict] = []
        sa = analyze_single_dialogue_stats(recs_a, per_row_out=rows_a)
        sb = analyze_single_dialogue_stats(recs_b, per_row_out=rows_b)

        # Problem 0: "11" in T0 is filtered in narrow; "4" in T1 solves orig without \boxed{}
        self.assertGreater(sa["wide_in_problem_total"], 0)
        self.assertGreater(sa["wide"]["utterance_coverage"], sa["narrow"]["utterance_coverage"])
        self.assertAlmostEqual(sa["narrow"]["student_solved_orig_rate"], 2.0 / 3.0, places=12)
        self.assertEqual(sa["boxed_only_solved_count"], 0)

        paired = compute_paired_diff_stats(rows_a, rows_b, draws=200, seed=42)
        self.assertEqual(paired["n_paired"], 3)
        self.assertEqual(paired["problem_sha256_mismatch"], 0)
        self.assertIsNotNone(paired["narrow"]["bootstrap_ci95"])
        self.assertIsNotNone(paired["wide"]["pearson_r"])


if __name__ == "__main__":
    unittest.main()
