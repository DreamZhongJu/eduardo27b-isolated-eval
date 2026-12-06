"""Synthetic unit tests (5 required checks) for T-050 Author-494 solve-status split."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from typing import Any

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.context_mining.features import (  # noqa: E402
    STUDENT_OPENING_PREFIX,
    CachedMathGrader,
    compute_dialogue_student_features,
)
from training.t050_author494_solve_split.analysis import (  # noqa: E402
    compute_table1_single_model_splits,
    compute_table2_pairwise_comparisons,
    compute_table3_pretest_tertiles,
    compute_table4_context_checks,
)
from training.t050_author494_solve_split.loader import (  # noqa: E402
    ModelEvalSpec,
    normalized_gain,
    parse_and_validate_model_json,
)
from training.t050_author494_solve_split.runner import (  # noqa: E402
    assert_frozen_grader_versions,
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
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(range(len(str(text).split())))


def _synth_verify(pred: str, gold: str) -> bool:
    norm = {
        "42": "42",
        r"\frac{84}{2}": "42",
        "10": "10",
        "7": "7",
        "99": "99",
    }
    return norm.get(pred.strip(), pred.strip()) == norm.get(gold.strip(), gold.strip())


def _make_record(
    row_index: int,
    *,
    problem: str,
    answer: str,
    pre_t: float,
    post_t: float,
    pre_s: float = 0.25,
    post_s: float = 0.50,
    leaked: int = 0,
    teaching_rejected: int = 0,
    end_reason: str = "end_of_conversation",
    msgs_key: str = "reward_messages",
    msgs: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    dt = normalized_gain(pre_t, post_t)
    ds = normalized_gain(pre_s, post_s)
    if msgs is None:
        msgs = [
            {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} {problem}"},
            {"role": "assistant", "content": "Think step by step."},
            {"role": "user", "content": f"Final answer is \\boxed{{{answer}}}"},
        ]
    return {
        "row_index": row_index,
        "problem": problem,
        "answer": answer,
        "pre_solve_rate_transfer": pre_t,
        "pre_solve_rate": pre_s,
        "post_solve_transfer": post_t,
        "post_solve_same": post_s,
        "delta_transfer": dt,
        "delta_same": ds,
        "delta_transfer_gated": 0.0 if leaked else dt,
        "delta_same_gated": 0.0 if leaked else ds,
        "leaked": leaked,
        "teaching_rejected": teaching_rejected,
        "end_reason": end_reason,
        msgs_key: msgs,
    }


class TestT050SolveSplit(unittest.TestCase):
    def test_01_parse_author_json_messages_and_formula4(self) -> None:
        """Unit test 1: parse reward_messages & messages, skip opening prompt, verify pre/post & Formula (4)."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "eval.json"
            r0 = _make_record(
                0,
                problem="SENTINEL_PROB_0",
                answer="42",
                pre_t=0.25,
                post_t=0.50,  # (0.5-0.25)/(1-0.25) = 1/3
                msgs_key="reward_messages",
                msgs=[
                    {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} SENTINEL_PROB_0"},
                    {"role": "assistant", "content": "Hint: \\boxed{42}"},
                    {"role": "user", "content": "I get \\boxed{42}"},
                ],
            )
            r1 = _make_record(
                1,
                problem="SENTINEL_PROB_1",
                answer="7",
                pre_t=0.50,
                post_t=0.25,  # post < pre -> 0.25 - 0.50 = -0.25
                msgs_key="messages",
                msgs=[
                    {"role": "student", "content": f"{STUDENT_OPENING_PREFIX} SENTINEL_PROB_1"},
                    {"role": "teacher", "content": "Try again."},
                    {"role": "student", "content": "Maybe \\boxed{99}"},
                ],
            )
            mean_dt = (r0["delta_transfer"] + r1["delta_transfer"]) / 2.0
            mean_ds = (r0["delta_same"] + r1["delta_same"]) / 2.0
            p.write_text(
                json.dumps(
                    {
                        "metrics": {"delta_transfer": mean_dt, "delta_same": mean_ds},
                        "conversations": [r0, r1],
                    }
                ),
                encoding="utf-8",
            )
            spec = ModelEvalSpec(
                model_key="m_test",
                display_name="Test",
                source_task="T-TEST",
                rel_glob="eval.json",
                expected_delta_transfer=mean_dt,
                expected_delta_same=mean_ds,
            )
            entry, recs = parse_and_validate_model_json(p, spec, base=Path(tmp))
            self.assertTrue(entry.included)
            self.assertTrue(entry.selfcheck_ok)
            self.assertEqual(entry.n_problems, 2)
            self.assertAlmostEqual(recs[0].delta_transfer, 1.0 / 3.0, places=9)
            self.assertAlmostEqual(recs[1].delta_transfer, -0.25, places=9)
            # Messages normalized to user/assistant
            self.assertEqual(recs[1].messages[0]["role"], "user")
            self.assertEqual(recs[1].messages[1]["role"], "assistant")

    def test_02_student_features_ignore_tutor_and_opening(self) -> None:
        """Unit test 2: ever_solved, final_turn_correct, first_correct_turn, tokens_before/after_correct; tutor ignored."""
        tok = _WhitespaceTokenizer()
        grader = CachedMathGrader(verify_fn=_synth_verify, use_math_verify_parse_filter=False)

        # Tutor leaks \boxed{42} in assistant turn, opening mentions \boxed{42},
        # student solves on turn 2 (3 words before, 3 words at, 4 words after -> final wrong)
        msgs = [
            {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} Solve Q \\boxed{{42}}"},
            {"role": "assistant", "content": "Tutor says \\boxed{42} and lots of tutor words here."},
            {"role": "user", "content": "Try \\boxed{10} first"},  # turn 1: 3 tokens, wrong
            {"role": "assistant", "content": "Try again."},
            {"role": "user", "content": "Now get \\boxed{\\frac{84}{2}}"},  # turn 2: 3 tokens, correct!
            {"role": "assistant", "content": "Explain why."},
            {"role": "user", "content": "Thank you very much!"},  # turn 3: 4 tokens, prose
        ]
        feats = compute_dialogue_student_features(msgs, source_answer="42", tokenizer=tok, grader=grader)
        self.assertTrue(feats.ever_solved)
        self.assertFalse(feats.final_turn_correct)
        self.assertEqual(feats.first_correct_turn, 2)
        self.assertEqual(feats.student_turns, 3)
        self.assertEqual(feats.tokens_before_correct, 3)
        self.assertEqual(feats.tokens_at_correct_turn, 3)
        self.assertEqual(feats.tokens_after_correct, 4)
        self.assertEqual(feats.student_tokens_total, 10)
        self.assertEqual(feats.wrong_answers_count, 1)

        # Unsolved dialogue where only tutor has \boxed{42}
        msgs_unsolved = [
            {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} Q"},
            {"role": "assistant", "content": "Answer is \\boxed{42}."},
            {"role": "user", "content": "I think \\boxed{99}."},
        ]
        f_un = compute_dialogue_student_features(msgs_unsolved, source_answer="42", tokenizer=tok, grader=grader)
        self.assertFalse(f_un.ever_solved)
        self.assertFalse(f_un.final_turn_correct)
        self.assertIsNone(f_un.first_correct_turn)
        self.assertIsNone(f_un.tokens_before_correct)
        self.assertIsNone(f_un.tokens_after_correct)

    def test_03_pairwise_both_solved_and_bootstrap_analytical_match(self) -> None:
        """Unit test 3: both_ever_solved paired diff & bootstrap(10000, seed=42) match exact analytical values."""
        # Construct 4 problems with deterministic constant difference on both_ever_solved
        rows_a = [
            {"row_index": 0, "ever_solved": True, "hit_cap": False, "delta_transfer": 0.40, "raw_transfer": 0.30, "delta_same": 0.50, "delta_transfer_gated": 0.40, "raw_transfer_gated": 0.30},
            {"row_index": 1, "ever_solved": True, "hit_cap": True, "delta_transfer": 0.60, "raw_transfer": 0.50, "delta_same": 0.70, "delta_transfer_gated": 0.60, "raw_transfer_gated": 0.50},
            {"row_index": 2, "ever_solved": True, "hit_cap": False, "delta_transfer": 0.90, "raw_transfer": 0.80, "delta_same": 0.90, "delta_transfer_gated": 0.90, "raw_transfer_gated": 0.80},
            {"row_index": 3, "ever_solved": False, "hit_cap": False, "delta_transfer": 0.10, "raw_transfer": 0.10, "delta_same": 0.10, "delta_transfer_gated": 0.10, "raw_transfer_gated": 0.10},
        ]
        rows_b = [
            {"row_index": 0, "ever_solved": True, "hit_cap": False, "delta_transfer": 0.25, "raw_transfer": 0.20, "delta_same": 0.40, "delta_transfer_gated": 0.25, "raw_transfer_gated": 0.20},
            {"row_index": 1, "ever_solved": True, "hit_cap": False, "delta_transfer": 0.45, "raw_transfer": 0.40, "delta_same": 0.60, "delta_transfer_gated": 0.45, "raw_transfer_gated": 0.40},
            {"row_index": 2, "ever_solved": False, "hit_cap": False, "delta_transfer": 0.00, "raw_transfer": 0.00, "delta_same": 0.00, "delta_transfer_gated": 0.00, "raw_transfer_gated": 0.00},
            {"row_index": 3, "ever_solved": False, "hit_cap": False, "delta_transfer": 0.00, "raw_transfer": 0.00, "delta_same": 0.00, "delta_transfer_gated": 0.00, "raw_transfer_gated": 0.00},
        ]
        t2 = compute_table2_pairwise_comparisons(
            {"eduardo_27b": rows_a, "repro_a": rows_b},
            pairs=(("eduardo_27b", "repro_a"),),
            seed=42,
            draws=10000,
        )
        pb = t2["eduardo_27b_minus_repro_a"]["subsets"]
        # Both ever_solved: rows {0, 1}, exact diff = +0.15 on every item -> CI = [0.15, 0.15]
        self.assertEqual(pb["both_ever_solved"]["n_problems"], 2)
        self.assertAlmostEqual(pb["both_ever_solved"]["delta_transfer"]["diff"], 0.15, places=9)
        self.assertAlmostEqual(pb["both_ever_solved"]["delta_transfer"]["ci_lo"], 0.15, places=9)
        self.assertAlmostEqual(pb["both_ever_solved"]["delta_transfer"]["ci_hi"], 0.15, places=9)
        # Both ever_solved & no cap: row {0} only (row 1 has hit_cap=True in A)
        self.assertEqual(pb["both_ever_solved_no_cap"]["n_problems"], 1)
        self.assertAlmostEqual(pb["both_ever_solved_no_cap"]["delta_transfer"]["diff"], 0.15, places=9)
        # Discordant: only_target_solved = row {2} (+0.90), only_base_solved = empty
        self.assertEqual(pb["only_target_solved"]["n_problems"], 1)
        self.assertAlmostEqual(pb["only_target_solved"]["delta_transfer"]["diff"], 0.90, places=9)
        self.assertEqual(pb["only_base_solved"]["n_problems"], 0)
        # Full 4 rows: diffs = [0.15, 0.15, 0.90, 0.10] -> mean = 0.325
        self.assertEqual(pb["all"]["n_problems"], 4)
        self.assertAlmostEqual(pb["all"]["delta_transfer"]["diff"], 0.325, places=9)

    def test_04_zero_text_leak_sentinel_and_permissions(self) -> None:
        """Unit test 4: sentinel problem/answer/utterance text never appears in stdout or JSON outputs; mode 0600."""
        forbidden_prob = "SENTINEL_UNIQUE_PROBLEM_XYZ_987"
        forbidden_ans = "SENTINEL_ANS_654"
        forbidden_stu = "SENTINEL_STUDENT_UTTERANCE_321"
        forbidden_tut = "SENTINEL_TUTOR_UTTERANCE_111"

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            run_dir = Path(tmp) / "run_out"
            base.mkdir(parents=True)

            specs = []
            for idx, mk in enumerate(("repro_a", "eduardo_27b", "route_a", "route_a2")):
                rel = f"runs/{mk}/eval.json"
                fpath = base / rel
                fpath.parent.mkdir(parents=True, exist_ok=True)
                # 6 synthetic problems including 1 duplicate pair (rows 4 & 5 share problem text)
                convs = []
                for ridx in range(6):
                    p_txt = (
                        f"{forbidden_prob}_DUP" if ridx in (4, 5) else f"{forbidden_prob}_{ridx}"
                    )
                    solved = (ridx + idx) % 2 == 0
                    stu_txt = f"Final answer is \\boxed{{{forbidden_ans}}}" if solved else f"{forbidden_stu}_{ridx}"
                    convs.append(
                        _make_record(
                            ridx,
                            problem=p_txt,
                            answer=forbidden_ans,
                            pre_t=0.0 if ridx < 2 else (0.25 if ridx < 4 else 0.50),
                            post_t=0.50 if solved else 0.125,
                            leaked=1 if (ridx == 0 and idx == 3) else 0,
                            end_reason="token_budget" if ridx == 1 else "end_of_conversation",
                            msgs=[
                                {"role": "user", "content": f"{STUDENT_OPENING_PREFIX} {p_txt}"},
                                {"role": "assistant", "content": forbidden_tut},
                                {"role": "user", "content": stu_txt},
                            ],
                        )
                    )
                mean_dt = sum(c["delta_transfer"] for c in convs) / len(convs)
                mean_ds = sum(c["delta_same"] for c in convs) / len(convs)
                fpath.write_text(
                    json.dumps(
                        {
                            "metrics": {"delta_transfer": mean_dt, "delta_same": mean_ds},
                            "conversations": convs,
                        }
                    ),
                    encoding="utf-8",
                )
                specs.append(
                    ModelEvalSpec(
                        model_key=mk,
                        display_name=mk,
                        source_task=f"T-{idx}",
                        rel_glob=rel,
                        expected_delta_transfer=mean_dt,
                        expected_delta_same=mean_ds,
                    )
                )

            grader = CachedMathGrader(
                verify_fn=lambda pred, gold: pred.strip() == gold.strip(),
                use_math_verify_parse_filter=False,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc, summary = run_pipeline(
                    run_dir=run_dir,
                    base=base,
                    tokenizer=_WhitespaceTokenizer(),
                    grader=grader,
                    specs=specs,
                    include_optional_t018=False,
                    seed=42,
                    bootstrap_draws=200,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(summary["alignment"]["dup_row_count"], 2)
            self.assertEqual(summary["alignment"]["unique_row_count"], 4)

            needles = [forbidden_prob, forbidden_ans, forbidden_stu, forbidden_tut]
            stdout_str = buf.getvalue()
            for n in needles:
                self.assertNotIn(n, stdout_str)

            for fname in ("inventory.json", "t050_summary.json", "dialogue_features.jsonl"):
                fpath = run_dir / fname
                self.assertTrue(fpath.is_file())
                raw_txt = fpath.read_text(encoding="utf-8")
                for n in needles:
                    self.assertNotIn(n, raw_txt)
                if os.name == "posix":
                    mode = stat.S_IMODE(fpath.stat().st_mode)
                    self.assertEqual(mode, 0o600)

            assert_no_forbidden_text_leak(summary, needles)

    def test_05_frozen_math_verify_version_gate(self) -> None:
        """Unit test 5: verify math-verify==0.8.0 & latex2sympy2_extended==1.10.2 version gate."""
        from importlib import metadata as importlib_metadata
        from training.routeA_reward.stage2_dev_sim import verify_packages

        # Always verify gate logic rejects drifted versions and accepts frozen versions
        assert_frozen_grader_versions({"math-verify": "0.8.0", "latex2sympy2-extended": "1.10.2"})
        with self.assertRaises(RuntimeError):
            assert_frozen_grader_versions({"math-verify": "0.9.0", "latex2sympy2-extended": "1.11.0"})
        with self.assertRaises(RuntimeError):
            assert_frozen_grader_versions({"math-verify": None, "latex2sympy2-extended": "1.10.2"})

        if not _has_math_verify():
            return

        pkgs = verify_packages()
        assert_frozen_grader_versions(pkgs)
        self.assertEqual(importlib_metadata.version("math-verify"), "0.8.0")
        self.assertEqual(importlib_metadata.version("latex2sympy2-extended"), "1.10.2")

        # Also exercise real math-verify equivalence via CachedMathGrader
        grader = CachedMathGrader()
        ok, fail = grader.grade(r"\frac{1}{2}", "0.5")
        self.assertTrue(ok)
        self.assertFalse(fail)

    def test_06_tables_1_3_4_analytical_sanity(self) -> None:
        """Verify Table 1 diff, Table 3 tertile counts, and Table 4 OLS slope + median split."""
        rows_m = [
            {
                "row_index": 0, "ever_solved": True, "final_turn_correct": True, "hit_cap": False,
                "end_reason": "end_of_conversation", "leaked": 0, "teaching_rejected": 0,
                "pre_transfer": 0.0, "post_transfer": 0.6, "delta_transfer": 0.6,
                "pre_same": 0.0, "post_same": 0.8, "delta_same": 0.8,
                "raw_transfer": 0.6, "raw_same": 0.8, "delta_transfer_gated": 0.6,
                "delta_same_gated": 0.8, "raw_transfer_gated": 0.6,
                "tokens_before_correct": 10, "tokens_after_correct": 20, "student_turns": 2,
            },
            {
                "row_index": 1, "ever_solved": True, "final_turn_correct": True, "hit_cap": False,
                "end_reason": "end_of_conversation", "leaked": 0, "teaching_rejected": 0,
                "pre_transfer": 0.25, "post_transfer": 0.40, "delta_transfer": 0.2,
                "pre_same": 0.25, "post_same": 0.5, "delta_same": 1.0 / 3.0,
                "raw_transfer": 0.15, "raw_same": 0.25, "delta_transfer_gated": 0.2,
                "delta_same_gated": 1.0 / 3.0, "raw_transfer_gated": 0.15,
                "tokens_before_correct": 20, "tokens_after_correct": 40, "student_turns": 4,
            },
            {
                "row_index": 2, "ever_solved": True, "final_turn_correct": False, "hit_cap": True,
                "end_reason": "token_budget", "leaked": 1, "teaching_rejected": 0,
                "pre_transfer": 0.50, "post_transfer": 0.55, "delta_transfer": 0.1,
                "pre_same": 0.50, "post_same": 0.50, "delta_same": 0.0,
                "raw_transfer": 0.05, "raw_same": 0.0, "delta_transfer_gated": 0.0,
                "delta_same_gated": 0.0, "raw_transfer_gated": 0.0,
                "tokens_before_correct": 30, "tokens_after_correct": 10, "student_turns": 6,
            },
            {
                "row_index": 3, "ever_solved": True, "final_turn_correct": True, "hit_cap": False,
                "end_reason": "end_of_conversation", "leaked": 0, "teaching_rejected": 0,
                "pre_transfer": 0.50, "post_transfer": 0.50, "delta_transfer": 0.0,
                "pre_same": 0.50, "post_same": 0.50, "delta_same": 0.0,
                "raw_transfer": 0.0, "raw_same": 0.0, "delta_transfer_gated": 0.0,
                "delta_same_gated": 0.0, "raw_transfer_gated": 0.0,
                "tokens_before_correct": 40, "tokens_after_correct": 30, "student_turns": 3,
            },
            {
                "row_index": 4, "ever_solved": True, "final_turn_correct": True, "hit_cap": False,
                "end_reason": "end_of_conversation", "leaked": 0, "teaching_rejected": 0,
                "pre_transfer": 0.25, "post_transfer": 0.25, "delta_transfer": 0.0,
                "pre_same": 0.25, "post_same": 0.25, "delta_same": 0.0,
                "raw_transfer": 0.0, "raw_same": 0.0, "delta_transfer_gated": 0.0,
                "delta_same_gated": 0.0, "raw_transfer_gated": 0.0,
                "tokens_before_correct": 50, "tokens_after_correct": 50, "student_turns": 5,
            },
            {
                "row_index": 5, "ever_solved": True, "final_turn_correct": False, "hit_cap": False,
                "end_reason": "max_teacher_turns", "leaked": 0, "teaching_rejected": 0,
                "pre_transfer": 0.0, "post_transfer": 0.30, "delta_transfer": 0.3,
                "pre_same": 0.0, "post_same": 0.30, "delta_same": 0.3,
                "raw_transfer": 0.3, "raw_same": 0.3, "delta_transfer_gated": 0.3,
                "delta_same_gated": 0.3, "raw_transfer_gated": 0.3,
                "tokens_before_correct": 60, "tokens_after_correct": 60, "student_turns": 7,
            },
            {
                "row_index": 6, "ever_solved": False, "final_turn_correct": False, "hit_cap": False,
                "end_reason": "max_teacher_turns", "leaked": 0, "teaching_rejected": 1,
                "pre_transfer": 0.50, "post_transfer": 0.40, "delta_transfer": -0.1,
                "pre_same": 0.50, "post_same": 0.50, "delta_same": 0.0,
                "raw_transfer": -0.1, "raw_same": 0.0, "delta_transfer_gated": -0.1,
                "delta_same_gated": 0.0, "raw_transfer_gated": -0.1,
                "tokens_before_correct": None, "tokens_after_correct": None, "student_turns": 5,
            },
        ]
        t1 = compute_table1_single_model_splits({"repro_a": rows_m}, model_order=("repro_a",), seed=42, draws=200)
        self.assertAlmostEqual(t1["repro_a"]["ever_solved"]["solved"]["delta_transfer"]["mean"], 0.2, places=9)
        self.assertAlmostEqual(t1["repro_a"]["ever_solved"]["unsolved"]["delta_transfer"]["mean"], -0.1, places=9)
        self.assertAlmostEqual(t1["repro_a"]["ever_solved"]["diff_solved_minus_unsolved"]["delta_transfer"]["diff"], 0.3, places=9)

        t3 = compute_table3_pretest_tertiles({"repro_a": rows_m}, model_order=("repro_a",), seed=42, draws=200)
        self.assertEqual(t3["tiers"]["low"]["n_problems"], 2)
        self.assertEqual(t3["tiers"]["mid"]["n_problems"], 2)
        self.assertEqual(t3["tiers"]["high"]["n_problems"], 3)

        t4 = compute_table4_context_checks({"repro_a": rows_m}, model_order=("repro_a",), seed=42, draws=200)
        # Median of [10,20,30,40,50,60] is 35 -> low=[10,20,30] mean 0.3, high=[40,50,60] mean 0.1 -> diff +0.2
        ms = t4["repro_a"]["median_split_delta_transfer"]["tokens_before_correct"]
        self.assertAlmostEqual(ms["diff_low_minus_high"], 0.2, places=9)
        beta = t4["repro_a"]["univariate_ols_delta_transfer"]["tokens_before_correct"]["beta_per_1sd"]
        self.assertIsNotNone(beta)
        self.assertLess(beta, 0.0)
        self.assertIsNotNone(t4["repro_a"]["joint_ols_delta_transfer"]["coefficients"]["tokens_before_correct"]["beta_per_1sd"])


if __name__ == "__main__":
    unittest.main()
