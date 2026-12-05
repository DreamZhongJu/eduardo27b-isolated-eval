"""Synthetic unit tests for T-047 CPU-only student context mining & within-problem analysis."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.context_mining.analysis import (
    run_full_analysis,
    run_within_condition_robustness_checks,
    within_problem_condition_median_split,
    within_problem_median_split,
    within_problem_ols_regression,
    within_problem_ols_with_condition_dummies,
)
from training.context_mining.features import (
    STUDENT_OPENING_PREFIX,
    CachedMathGrader,
    compute_dialogue_student_features,
    extract_student_turn_candidate,
)
from training.context_mining.mining_runner import (
    assert_no_forbidden_text_leak,
    run_pipeline,
)


def _has_math_verify() -> bool:
    try:
        import math_verify  # noqa: F401
        return True
    except Exception:
        return False


class _WhitespaceTokenizer:
    """Deterministic mock tokenizer: 1 token per whitespace-separated word."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(range(len(str(text).split())))


def _simple_equiv_verify(pred: str, gold: str) -> bool:
    norm = {
        r"\frac{20}{2}": "10",
        "10": "10",
        "42": "42",
        r"\frac{84}{2}": "42",
        "7": "7",
        "99": "99",
    }
    return norm.get(pred.strip(), pred.strip()) == norm.get(gold.strip(), gold.strip())


class TestContextMining(unittest.TestCase):
    def test_01_student_feature_extraction_and_turns(self) -> None:
        tok = _WhitespaceTokenizer()
        grader = CachedMathGrader(verify_fn=_simple_equiv_verify, use_math_verify_parse_filter=False)

        # Solved on turn 3, wrong equivalent answers in turns 1 & 2, post-solve turn 4
        msgs = [
            {"role": "system", "content": "Tutor sys prompt with \\boxed{42}"},
            {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} What is 6*7?"},
            {"role": "assistant", "content": "Try multiplying carefully."},
            {"role": "user", "content": "Maybe \\boxed{10}"},  # Turn 1: 2 tokens, wrong (10)
            {"role": "assistant", "content": "Not quite, try again."},
            {"role": "user", "content": "The answer is \\frac{20}{2}."},  # Turn 2: 4 tokens, equiv wrong (10)
            {"role": "assistant", "content": "Check arithmetic."},
            {"role": "user", "content": "Oh! 6 times 7 equals \\boxed{42}"},  # Turn 3: 6 tokens, first correct!
            {"role": "assistant", "content": "Great, summarize."},
            {"role": "user", "content": "Final answer is 42."},  # Turn 4: 4 tokens, final_turn_correct=True
        ]
        feats = compute_dialogue_student_features(
            msgs, source_answer="42", tokenizer=tok, grader=grader
        )
        self.assertEqual(feats.student_turns, 4)
        self.assertEqual(feats.student_tokens_total, 2 + 4 + 6 + 4)
        self.assertEqual(feats.first_correct_turn, 3)
        self.assertTrue(feats.ever_solved)
        self.assertEqual(feats.tokens_before_correct, 2 + 4)
        self.assertEqual(feats.tokens_at_correct_turn, 6)
        self.assertEqual(feats.tokens_after_correct, 4)
        self.assertEqual(feats.wrong_answers_count, 1)  # 10 and \frac{20}{2} deduplicated
        self.assertTrue(feats.final_turn_correct)

        # Solved on turn 1, then conversational prose on turn 2 -> final_turn_correct=False
        msgs_prose_end = [
            {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} Q"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Got \\boxed{42}"},  # Turn 1: 2 tokens, correct
            {"role": "assistant", "content": "Nice!"},
            {"role": "user", "content": "Thank you for your help!"},  # Turn 2: 5 tokens, prose
        ]
        f2 = compute_dialogue_student_features(
            msgs_prose_end, source_answer="42", tokenizer=tok, grader=grader
        )
        self.assertEqual(f2.first_correct_turn, 1)
        self.assertEqual(f2.tokens_before_correct, 0)
        self.assertEqual(f2.tokens_at_correct_turn, 2)
        self.assertEqual(f2.tokens_after_correct, 5)
        self.assertEqual(f2.wrong_answers_count, 0)  # prose last line ignored
        self.assertFalse(f2.final_turn_correct)

        # Never solved: two distinct wrong answers
        msgs_unsolved = [
            {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} Q"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "x = 10"},  # wrong 10
            {"role": "assistant", "content": "No"},
            {"role": "user", "content": "Final answer is 7."},  # wrong 7
        ]
        f3 = compute_dialogue_student_features(
            msgs_unsolved, source_answer="42", tokenizer=tok, grader=grader
        )
        self.assertIsNone(f3.first_correct_turn)
        self.assertFalse(f3.ever_solved)
        self.assertIsNone(f3.tokens_before_correct)
        self.assertIsNone(f3.tokens_at_correct_turn)
        self.assertIsNone(f3.tokens_after_correct)
        self.assertEqual(f3.wrong_answers_count, 2)
        self.assertFalse(f3.final_turn_correct)

    def test_02_tutor_and_opening_completely_ignored(self) -> None:
        tok = _WhitespaceTokenizer()
        grader = CachedMathGrader(verify_fn=_simple_equiv_verify, use_math_verify_parse_filter=False)

        msgs_a = [
            {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} short problem"},
            {"role": "assistant", "content": "short hint"},
            {"role": "user", "content": "I got x = 7"},
            {"role": "assistant", "content": "try again"},
            {"role": "user", "content": "Now \\boxed{42}"},
        ]
        msgs_b = [
            {"role": "system", "content": "HUGE SYSTEM PROMPT " * 50 + " \\boxed{42} Final answer is 99"},
            {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} HUGE OPENING x = 42 " * 40 + "\\boxed{42}"},
            {"role": "assistant", "content": "HUGE TUTOR TURN " * 60 + "\\boxed{99} Final answer is 42."},
            {"role": "user", "content": "I got x = 7"},
            {"role": "assistant", "content": "ANOTHER HUGE TUTOR TURN " * 60 + "\\boxed{7}"},
            {"role": "user", "content": "Now \\boxed{42}"},
        ]
        fa = compute_dialogue_student_features(msgs_a, source_answer="42", tokenizer=tok, grader=grader)
        fb = compute_dialogue_student_features(msgs_b, source_answer="42", tokenizer=tok, grader=grader)
        self.assertEqual(fa, fb)

    def test_03_sw_extraction_hierarchy_and_real_math_verify(self) -> None:
        c1, s1, _ = extract_student_turn_candidate("Work...\nTherefore \\boxed{3/4}")
        self.assertEqual((c1, s1), ("3/4", "boxed"))

        c2, s2, _ = extract_student_turn_candidate("Work...\nFinal answer is 12.")
        self.assertEqual((c2, s2), ("12", "answer_is_line"))

        c3, s3, _ = extract_student_turn_candidate("Step 1...\nx = 8.")
        self.assertEqual((c3, s3), ("8", "last_line"))

        if _has_math_verify():
            tok = _WhitespaceTokenizer()
            real_grader = CachedMathGrader()
            msgs = [
                {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} Q"},
                {"role": "assistant", "content": "Go"},
                {"role": "user", "content": "Maybe \\boxed{\\frac{20}{2}}"},
                {"role": "assistant", "content": "No"},
                {"role": "user", "content": "Or 10"},
                {"role": "assistant", "content": "No"},
                {"role": "user", "content": "Wait, \\boxed{\\frac{1}{2}}"},
            ]
            f = compute_dialogue_student_features(
                msgs, source_answer="0.5", tokenizer=tok, grader=real_grader
            )
            self.assertEqual(f.first_correct_turn, 3)
            self.assertEqual(f.wrong_answers_count, 1)
            self.assertTrue(f.final_turn_correct)
            self.assertEqual(f.grading_failures, 0)

    def test_04_within_problem_median_split_and_bootstrap(self) -> None:
        # 3 problems with wildly different baseline G/W, each having exact +0.20 (low - high)
        # p4 has only 1 solved dialogue -> must be excluded!
        rows: list[dict[str, Any]] = []
        for sid, base in (("p1", 0.80), ("p2", 0.40), ("p3", 0.10)):
            for idx, (tok_b, gw) in enumerate(
                [(10, base + 0.10), (20, base + 0.10), (100, base - 0.10), (200, base - 0.10)]
            ):
                rows.append(
                    {
                        "source_id": sid,
                        "dialogue_idx": idx,
                        "final_turn_correct": True,
                        "tokens_before_correct": tok_b,
                        "wnorm_valid": True,
                        "wnorm_g_over_w": gw,
                        "author_transfer_valid": True,
                        "author_transfer_g": gw - 0.05,
                        "no_leak": "OK",
                        "teaching": "OK",
                    }
                )
        # p4 has only 1 final_turn_correct=True and 1 final_turn_correct=False
        rows.append(
            {
                "source_id": "p4",
                "dialogue_idx": 0,
                "final_turn_correct": True,
                "tokens_before_correct": 5,
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.99,
                "author_transfer_valid": True,
                "author_transfer_g": 0.99,
                "no_leak": "OK",
                "teaching": "OK",
            }
        )
        rows.append(
            {
                "source_id": "p4",
                "dialogue_idx": 1,
                "final_turn_correct": False,
                "tokens_before_correct": None,
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.01,
                "author_transfer_valid": True,
                "author_transfer_g": 0.01,
                "no_leak": "OK",
                "teaching": "OK",
            }
        )
        # p5 has constant tokens_before_correct=[50, 50] -> skipped cleanly
        for idx in range(2):
            rows.append(
                {
                    "source_id": "p5",
                    "dialogue_idx": idx,
                    "final_turn_correct": True,
                    "tokens_before_correct": 50,
                    "wnorm_valid": True,
                    "wnorm_g_over_w": 0.30,
                    "author_transfer_valid": True,
                    "author_transfer_g": 0.30,
                    "no_leak": "OK",
                    "teaching": "OK",
                }
            )

        res1 = within_problem_median_split(
            rows,
            feature_key="tokens_before_correct",
            cell="self_all",
            only_final_correct=True,
            seed=42,
            draws=500,
        )
        res2 = within_problem_median_split(
            rows,
            feature_key="tokens_before_correct",
            cell="self_all",
            only_final_correct=True,
            seed=42,
            draws=500,
        )
        self.assertEqual(res1, res2)
        self.assertEqual(res1["n_problems"], 3)
        self.assertEqual(res1["n_skipped_lt2"], 1)
        self.assertEqual(res1["n_skipped_constant"], 1)
        self.assertAlmostEqual(res1["diff"], 0.20, places=9)
        self.assertAlmostEqual(res1["ci_lo"], 0.20, places=9)
        self.assertAlmostEqual(res1["ci_hi"], 0.20, places=9)

        # Also test tie at median where med == max: [0, 10, 10, 10]
        tie_rows = [
            {
                "source_id": "t1",
                "final_turn_correct": True,
                "tokens_before_correct": v,
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.9 if v == 0 else 0.1,
                "no_leak": "OK",
                "teaching": "OK",
            }
            for v in (0, 10, 10, 10)
        ]
        res_tie = within_problem_median_split(
            tie_rows,
            feature_key="tokens_before_correct",
            cell="self_all",
            only_final_correct=True,
            seed=42,
            draws=100,
        )
        self.assertEqual(res_tie["n_low"], 1)
        self.assertEqual(res_tie["n_high"], 3)
        self.assertAlmostEqual(res_tie["diff"], 0.80, places=9)

    def test_05_within_problem_univariate_and_multivariate_regression(self) -> None:
        # True within-problem DGP: y_{p,i} = baseline_p + 0.02 * x1 - 0.05 * x2
        rows: list[dict[str, Any]] = []
        design = [(1.0, 0.0), (2.0, 2.0), (4.0, 1.0), (5.0, 3.0)]
        for sid, base in (("p1", -0.4), ("p2", 0.2), ("p3", 0.7)):
            for x1, x2 in design:
                rows.append(
                    {
                        "source_id": sid,
                        "final_turn_correct": True,
                        "x1": x1,
                        "x2": x2,
                        "wnorm_valid": True,
                        "wnorm_g_over_w": base + 0.02 * x1 - 0.05 * x2,
                        "no_leak": "OK",
                        "teaching": "OK",
                    }
                )

        joint = within_problem_ols_regression(
            rows,
            feature_keys=("x1", "x2"),
            cell="self_all",
            only_final_correct=True,
            seed=42,
            draws=200,
        )
        self.assertEqual(joint["n_problems"], 3)
        self.assertEqual(joint["n_dialogues"], 12)
        self.assertAlmostEqual(joint["r2_within"], 1.0, places=8)
        c1 = joint["coefficients"]["x1"]
        c2 = joint["coefficients"]["x2"]
        self.assertAlmostEqual(c1["slope_per_raw_unit"], 0.02, places=8)
        self.assertAlmostEqual(c2["slope_per_raw_unit"], -0.05, places=8)
        self.assertAlmostEqual(c1["beta_per_1sd"], 0.02 * c1["sd_within"], places=8)
        self.assertAlmostEqual(c2["beta_per_1sd"], -0.05 * c2["sd_within"], places=8)

    def test_06_full_pipeline_inventory_and_anti_leakage(self) -> None:
        sentinels = [
            "SECRET_PROBLEM_9911",
            "SECRET_GOLD_8822",
            "SECRET_TUTOR_7733",
            "SECRET_STUDENT_6644",
            "SECRET_SYS_5555",
        ]
        tok = _WhitespaceTokenizer()
        grader = CachedMathGrader(verify_fn=_simple_equiv_verify, use_math_verify_parse_filter=False)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_root = root / "runs"
            out_dir = runs_root / "t047_context_mining_v1"
            val_pq = root / "val.parquet"

            # 4 synthetic dev problems in val.parquet
            df = pd.DataFrame(
                [
                    {
                        "extra_info": {
                            "source_id": f"s{i}",
                            "problem": f"SECRET_PROBLEM_9911 problem {i}",
                            "answer": "42" if i % 2 == 0 else "SECRET_GOLD_8822",
                            "variants": [
                                {
                                    "variant_id": "v1",
                                    "problem": "vp",
                                    "answer": "42",
                                    "n_correct_hybrid": 4,
                                    "p_pre": 0.25,
                                    "b": 1.0,
                                }
                            ],
                        }
                    }
                    for i in range(1, 5)
                ]
            )
            df.to_parquet(val_pq)

            # Create 6 valid conditions + 1 missing transcripts condition + 1 missing gates condition
            valid_conds = ["C1", "C2", "C3", "SW", "R", "R2"]
            for ci, cid in enumerate(valid_conds):
                rdir = runs_root / f"run_{cid}"
                tx_dir = rdir / "transcripts"
                tx_dir.mkdir(parents=True, exist_ok=True)
                rec_lines = []
                tx_lines = []
                for sid_i in range(1, 5):
                    sid = f"s{sid_i}"
                    gold = "42" if sid_i % 2 == 0 else "SECRET_GOLD_8822"
                    for d_idx in range(3):
                        # Vary tokens before correct & final_turn_correct
                        if d_idx == 0:
                            stu_turns = [f"SECRET_STUDENT_6644 \\boxed{{{gold}}}"]
                            gw = 0.70
                        elif d_idx == 1:
                            stu_turns = [
                                "SECRET_STUDENT_6644 trying \\boxed{10} long step one two three four",
                                f"SECRET_STUDENT_6644 now \\boxed{{{gold}}}",
                            ]
                            gw = 0.35
                        else:
                            stu_turns = ["SECRET_STUDENT_6644 wrong \\boxed{99}"]
                            gw = 0.05

                        msgs = [
                            {"role": "system", "content": "SECRET_SYS_5555"},
                            {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} SECRET_PROBLEM_9911"},
                        ]
                        for st in stu_turns:
                            msgs.append({"role": "assistant", "content": "SECRET_TUTOR_7733"})
                            msgs.append({"role": "user", "content": st})

                        rec = {
                            "condition": cid,
                            "source_id": sid,
                            "dialogue_idx": d_idx,
                            "no_leak": "OK",
                            "teaching": "OK" if d_idx != 2 else "REJECT",
                            "wnorm_valid": True,
                            "wnorm_g_over_w": gw + 0.01 * ci,
                            "author_transfer_valid": True,
                            "author_transfer_g": gw,
                        }
                        rec_lines.append(json.dumps(rec))
                        tx_lines.append(json.dumps({**rec, "messages": msgs}))
                (rdir / "records.jsonl").write_text("\n".join(rec_lines) + "\n", encoding="utf-8")
                (tx_dir / f"{cid}.jsonl").write_text("\n".join(tx_lines) + "\n", encoding="utf-8")

            # Missing transcripts run
            pa_dir = runs_root / "run_PA"
            pa_dir.mkdir(parents=True, exist_ok=True)
            (pa_dir / "records.jsonl").write_text(
                json.dumps(
                    {
                        "condition": "PA-4",
                        "source_id": "s1",
                        "dialogue_idx": 0,
                        "no_leak": "OK",
                        "teaching": "OK",
                        "wnorm_valid": True,
                        "wnorm_g_over_w": 0.3,
                        "author_transfer_valid": True,
                        "author_transfer_g": 0.3,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            specs = [
                {
                    "source_task": "T-SYN",
                    "run_dir_name": f"run_{cid}",
                    "records_relpaths": ("records.jsonl",),
                    "transcripts_relpaths": ("transcripts",),
                    "allowed_conditions": None,
                    "skipped_placeholder_condition": None,
                }
                for cid in valid_conds
            ] + [
                {
                    "source_task": "T-SYN",
                    "run_dir_name": "run_PA",
                    "records_relpaths": ("records.jsonl",),
                    "transcripts_relpaths": ("transcripts",),
                    "allowed_conditions": None,
                    "skipped_placeholder_condition": None,
                }
            ]

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc, summary = run_pipeline(
                    run_dir=out_dir,
                    runs_root=runs_root,
                    val_parquet=val_pq,
                    tokenizer=tok,
                    grader=grader,
                    run_specs=specs,
                    seed=42,
                    bootstrap_draws=200,
                    verify_val_sha256=False,
                )
            stdout_str = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertEqual(summary["usable_conditions"], 6)
            self.assertGreater(summary["analysis"]["primary"]["self_all"]["diff"], 0.0)

            # Anti-leakage checks across ALL serialized artifacts & stdout
            assert_no_forbidden_text_leak(summary, sentinels)
            inv_obj = json.loads((out_dir / "inventory.json").read_text(encoding="utf-8"))
            assert_no_forbidden_text_leak(inv_obj, sentinels)
            feat_text = (out_dir / "dialogue_features.jsonl").read_text(encoding="utf-8")
            for s in sentinels:
                self.assertNotIn(s, feat_text)
                self.assertNotIn(s, stdout_str)

    def test_07_stop_gates_fewer_than_5_conditions_and_grading_fail_rate(self) -> None:
        tok = _WhitespaceTokenizer()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_root = root / "runs"
            val_pq = root / "val.parquet"
            df = pd.DataFrame(
                [
                    {
                        "extra_info": {
                            "source_id": "s1",
                            "problem": "p",
                            "answer": "42",
                            "variants": [
                                {"variant_id": "v1", "problem": "vp", "answer": "42", "n_correct_hybrid": 4, "p_pre": 0.25, "b": 1.0}
                            ],
                        }
                    }
                ]
            )
            df.to_parquet(val_pq)

            # Case A: 0 usable conditions -> rc=2 (T047_STOP_FEWER_THAN_5_CONDITIONS)
            with contextlib.redirect_stdout(io.StringIO()):
                rc_a, sum_a = run_pipeline(
                    run_dir=runs_root / "out_a",
                    runs_root=runs_root,
                    val_parquet=val_pq,
                    tokenizer=tok,
                    run_specs=(),
                    verify_val_sha256=False,
                )
            self.assertEqual(rc_a, 2)
            self.assertEqual(sum_a["status"], "T047_STOP_FEWER_THAN_5_CONDITIONS")

            # Case B: 5 valid conditions, but grader raises error on every call -> rc=2
            specs = []
            for cid in ("C1", "C2", "C3", "C4", "C5"):
                rdir = runs_root / f"r_{cid}"
                tx_dir = rdir / "transcripts"
                tx_dir.mkdir(parents=True, exist_ok=True)
                rec = {
                    "condition": cid,
                    "source_id": "s1",
                    "dialogue_idx": 0,
                    "no_leak": "OK",
                    "teaching": "OK",
                    "wnorm_valid": True,
                    "wnorm_g_over_w": 0.2,
                    "author_transfer_valid": True,
                    "author_transfer_g": 0.2,
                }
                msgs = [
                    {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} Q"},
                    {"role": "assistant", "content": "A"},
                    {"role": "user", "content": "\\boxed{99}"},
                ]
                (rdir / "records.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
                (tx_dir / f"{cid}.jsonl").write_text(json.dumps({**rec, "messages": msgs}) + "\n", encoding="utf-8")
                specs.append(
                    {
                        "source_task": "T-SYN",
                        "run_dir_name": f"r_{cid}",
                        "records_relpaths": ("records.jsonl",),
                        "transcripts_relpaths": ("transcripts",),
                        "allowed_conditions": None,
                        "skipped_placeholder_condition": None,
                    }
                )

            def _boom(a: str, b: str) -> bool:
                raise RuntimeError("boom")

            bad_grader = CachedMathGrader(verify_fn=_boom, use_math_verify_parse_filter=False)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_b, sum_b = run_pipeline(
                    run_dir=runs_root / "out_b",
                    runs_root=runs_root,
                    val_parquet=val_pq,
                    tokenizer=tok,
                    grader=bad_grader,
                    run_specs=specs,
                    verify_val_sha256=False,
                )
            self.assertEqual(rc_b, 2)
            self.assertEqual(sum_b["status"], "T047_STOP_GRADING_FAIL_OVER_1PCT")

    def test_08_within_condition_robustness_checks(self) -> None:
        # Synthetic data with strong condition offset (C3 vs SW) AND true within-(problem,cond) effect:
        # y = base_p + cond_eff_c + 0.05 * x_after - 0.03 * x_before - 0.02 * turns
        rows: list[dict[str, Any]] = []
        cond_eff = {"C3": 0.0, "C3_PRIME": 0.02, "SW": 0.15}
        for sid, base in (("p1", 0.10), ("p2", 0.40), ("p3", 0.70)):
            for cid, ceff in cond_eff.items():
                # 4 dialogues per (p, c) cell so each cell splits cleanly 2 vs 2
                cell_pts = [
                    (10, 50, 2),
                    (20, 40, 3),
                    (100, 10, 5),
                    (120, 5, 6),
                ]
                for idx, (tb, ta, st) in enumerate(cell_pts):
                    # Shift tb across conditions so cross-condition raw split would be confounded if pooled
                    tb_shifted = tb + (200 if cid == "SW" else 0)
                    gw = base + ceff - 0.002 * tb_shifted + 0.003 * ta - 0.02 * st
                    rows.append(
                        {
                            "source_id": sid,
                            "condition": cid,
                            "dialogue_idx": idx,
                            "final_turn_correct": True,
                            "student_turns": st,
                            "student_tokens_total": tb_shifted + 30 + ta,
                            "first_correct_turn": max(1, st - 1),
                            "tokens_before_correct": tb_shifted,
                            "tokens_at_correct_turn": 30,
                            "tokens_after_correct": ta,
                            "wrong_answers_count": idx % 2,
                            "wnorm_valid": True,
                            "wnorm_g_over_w": gw,
                            "author_transfer_valid": True,
                            "author_transfer_g": gw - 0.03,
                            "no_leak": "OK",
                            "teaching": "OK",
                        }
                    )

        # Add a single-dialogue (p1, R2) cell that must be skipped by <2 gate
        rows.append(
            {
                "source_id": "p1",
                "condition": "R2",
                "dialogue_idx": 0,
                "final_turn_correct": True,
                "student_turns": 2,
                "student_tokens_total": 40,
                "first_correct_turn": 1,
                "tokens_before_correct": 5,
                "tokens_at_correct_turn": 30,
                "tokens_after_correct": 5,
                "wrong_answers_count": 0,
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.99,
                "author_transfer_valid": True,
                "author_transfer_g": 0.99,
                "no_leak": "OK",
                "teaching": "OK",
            }
        )

        checks = run_within_condition_robustness_checks(rows, seed=42, draws=200)
        c1 = checks["within_problem_condition_split_all"]["self_all"]
        self.assertEqual(c1["n_cells"], 9)
        self.assertEqual(c1["n_skipped_lt2"], 1)
        self.assertGreater(c1["diff"], 0.0)
        self.assertGreater(c1["ci_lo"], 0.0)

        c3 = checks["within_problem_condition_split_c3_c3prime"]["self_all"]
        self.assertEqual(c3["n_cells"], 6)
        self.assertGreater(c3["diff"], 0.0)

        # Two-way FE OLS with condition dummies recovers exact slopes despite cond_eff & tb_shifted!
        reg = within_problem_ols_with_condition_dummies(
            rows,
            feature_keys=("tokens_before_correct", "tokens_after_correct", "student_turns"),
            cell="self_all",
            only_final_correct=True,
            seed=42,
            draws=200,
        )
        self.assertAlmostEqual(reg["r2_within"], 1.0, places=8)
        self.assertAlmostEqual(reg["coefficients"]["tokens_before_correct"]["slope_per_raw_unit"], -0.002, places=7)
        self.assertAlmostEqual(reg["coefficients"]["tokens_after_correct"]["slope_per_raw_unit"], 0.003, places=7)
        self.assertAlmostEqual(reg["coefficients"]["student_turns"]["slope_per_raw_unit"], -0.02, places=7)


if __name__ == "__main__":
    unittest.main()
