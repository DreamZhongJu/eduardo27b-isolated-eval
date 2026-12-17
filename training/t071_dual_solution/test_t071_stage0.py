"""T-071 Stage 0 unit tests (pure stdlib CPU, zero model calls).

Covers:
  - Prompt isolation with unique sentinel strings (answers, other homework,
    other note, family/lesson/homework labels, expected direction, row_id)
  - Baseline 0 renders ONLY unified solve tail + question (no example, no blank)
  - Condition A/B render example exactly once inside material
  - 144 inputs <-> 144 keys 1-to-1 bijection, 1,152 unique formal seeds,
    smoke seeds disjoint from formal / T-063 / T-064 seeds
  - Hand-computed 6-cell tables:
      1) pure bidirectional positive transfer
      2) unilateral improvement
      3) same-lesson dominance (M == 0)
      4) mismatch-harm-only (M == +0.10, G+ == 0, G- == -0.10; NOT positive transfer)
      5) all-equal null
  - Duplicate, missing cell, invalid score, A<->B relabeling invariance
  - End-to-end synthetic raw responses -> eval resume/grading -> stats recomputation
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.t071_dual_solution import t071_core as core  # noqa: E402
from training.t071_dual_solution import t071_eval as eval_mod  # noqa: E402
from training.t071_dual_solution import t071_stats as stats  # noqa: E402


def _make_synthetic_corpus(n_families: int = 24) -> tuple[list[dict], list[dict]]:
    inputs: list[dict] = []
    keys: list[dict] = []
    for idx in range(1, n_families + 1):
        fam = f"P{idx:02d}"
        ex = f"Example {fam}: compute {idx} + {idx}."
        note_a = f"Derivation A for {fam}: double {idx}."
        note_b = f"Derivation B for {fam}: add {idx} twice."
        for hw in core.HOMEWORKS:
            q = f"Question {fam}-{hw}: compute something for {idx} ({hw})."
            ans = str(idx * 10 + (1 if hw == "A" else 2))
            for les in core.LESSONS:
                rid = f"rid_{fam}_{les}_{hw}"
                if les == "0":
                    mat = ""
                elif les == "A":
                    mat = f"{ex}\n{note_a} $\\boxed{{{idx * 2}}}$."
                else:
                    mat = f"{ex}\n{note_b} $\\boxed{{{idx * 2}}}$."
                inputs.append({"row_id": rid, "material": mat, "question": q})
                keys.append(
                    {
                        "row_id": rid,
                        "family": fam,
                        "lesson": les,
                        "homework": hw,
                        "answer": ans,
                    }
                )
    return inputs, keys


def _records_from_table(
    rows: list[tuple[str, dict[tuple[str, str], float]]],
    *,
    attempts_per_row: int = 10,
) -> tuple[list[dict], list[dict]]:
    """Build deterministic binary draw records matching exact cell accuracies."""
    private_key: list[dict] = []
    records: list[dict] = []
    for fam, probs in rows:
        for les in core.LESSONS:
            for hw in core.HOMEWORKS:
                rid = f"{fam}_{les}_{hw}"
                private_key.append(
                    {
                        "row_id": rid,
                        "family": fam,
                        "lesson": les,
                        "homework": hw,
                        "answer": "42",
                    }
                )
                p = probs[(les, hw)]
                k_ones = round(p * attempts_per_row)
                assert abs(k_ones / attempts_per_row - p) < 1e-12
                for att in range(attempts_per_row):
                    records.append(
                        {
                            "row_id": rid,
                            "attempt_idx": att,
                            "technical_failure": False,
                            "correct": 1 if att < k_ones else 0,
                        }
                    )
    return records, private_key


class TestT071CoreIsolation(unittest.TestCase):
    def test_prompt_rendering_and_sentinel_isolation(self) -> None:
        sentinels = [
            "SENTINEL_ANSWER_999",
            "SENTINEL_OTHER_HW",
            "SENTINEL_OTHER_NOTE",
            "SENTINEL_FAMILY_P07",
            "SENTINEL_EXPECTED_A",
            "SENTINEL_ROW_ID_XYZ",
        ]
        row_a = {
            "row_id": "SENTINEL_ROW_ID_XYZ",
            "material": "Example X.\nNote A body $\\boxed{10}$.",
            "question": "Homework A prompt?",
        }
        msgs_a = core.render_student_messages(row_a)
        self.assertEqual(len(msgs_a), 1)
        self.assertEqual(msgs_a[0]["role"], "user")
        self.assertEqual(msgs_a[0]["content"].count("Example X."), 1)
        core.assert_messages_isolated(msgs_a, forbidden_sentinels=sentinels)

        row_0 = {
            "row_id": "SENTINEL_ROW_ID_XYZ",
            "material": "",
            "question": "Homework A prompt?",
        }
        msgs_0 = core.render_student_messages(row_0)
        self.assertEqual(len(msgs_0), 1)
        self.assertNotIn("Worked Example", msgs_0[0]["content"])
        self.assertNotIn("Example X.", msgs_0[0]["content"])
        self.assertTrue(msgs_0[0]["content"].startswith(core.UNIFIED_SOLVE_TAIL))
        core.assert_messages_isolated(msgs_0, forbidden_sentinels=sentinels)

    def test_144_inputs_1152_draws_and_disjoint_seeds(self) -> None:
        inputs, keys = _make_synthetic_corpus(24)
        info = core.validate_inputs_and_keys(inputs, keys)
        self.assertEqual(info["families"], 24)
        self.assertEqual(info["rows"], 144)
        self.assertEqual(info["unique_questions"], 48)
        self.assertEqual(info["unique_materials"], 49)

        formal_sched = core.build_draw_schedule(
            inputs, attempts_per_row=32, namespace=core.FORMAL_SEED_NAMESPACE
        )
        self.assertEqual(len(formal_sched), 4608)
        formal_seeds = [x["seed"] for x in formal_sched]
        self.assertEqual(len(set(formal_seeds)), 4608)

        smoke_in, smoke_key = core.build_smoke_fixtures()
        smoke_info = core.validate_inputs_and_keys(smoke_in, smoke_key, expected_families=2)
        self.assertEqual(smoke_info["rows"], 12)
        smoke_sched = core.build_draw_schedule(
            smoke_in, attempts_per_row=1, namespace=core.SMOKE_SEED_NAMESPACE
        )
        self.assertEqual(len(smoke_sched), 12)
        core.assert_seed_sets_disjoint(formal_seeds, [x["seed"] for x in smoke_sched])

        # Also disjoint from T-063 / T-064 seed prefixes if same id strings used
        from training.t064_same_batch_sft.t064_core import posttest_seed as t064_seed

        t64_seeds = [
            t064_seed(
                line="self_built",
                arm="PA-3",
                source_id=r["row_id"],
                dialogue_idx=0,
                variant_id="v1",
                attempt_idx=a,
            )
            for r in inputs[:5]
            for a in range(8)
        ]
        core.assert_seed_sets_disjoint(formal_seeds, t64_seeds)

    def test_guards(self) -> None:
        with self.assertRaises(RuntimeError):
            core.assert_not_test_set_path("/data/runs/t056_test500/out.jsonl")
        with self.assertRaises(AssertionError):
            core.assert_no_text_leak({"msg": "Here is the student answer with spaces"})
        core.assert_no_text_leak({"status": "T071_OK", "n": 24, "M": 0.05})


class TestT071StatsSynthetic(unittest.TestCase):
    def test_bidirectional_positive_transfer(self) -> None:
        # Matched = 0.80, Mismatched = 0.50, Baseline = 0.60
        # d_A = 0.30, d_B = 0.30, M = 0.30, G+ = +0.20, G- = -0.10
        probs = {
            ("A", "A"): 0.8, ("B", "A"): 0.5, ("0", "A"): 0.6,
            ("B", "B"): 0.8, ("A", "B"): 0.5, ("0", "B"): 0.6,
        }
        recs, pkey = _records_from_table([(f"P{i:02d}", probs) for i in range(1, 5)])
        s = stats.compute_summary(recs, pkey, expected_attempts_per_row=10, draws=200)
        self.assertAlmostEqual(s["metrics"]["d_A"]["mean"], 0.30)
        self.assertAlmostEqual(s["metrics"]["d_B"]["mean"], 0.30)
        self.assertAlmostEqual(s["metrics"]["M"]["mean"], 0.30)
        self.assertAlmostEqual(s["metrics"]["G_plus"]["mean"], 0.20)
        self.assertAlmostEqual(s["metrics"]["G_minus"]["mean"], -0.10)
        self.assertTrue(s["classification"]["net_positive_transfer"])
        self.assertEqual(s["classification"]["pattern"], "bidirectional_positive_transfer")

    def test_unilateral_improvement(self) -> None:
        # Only A helps HW-A (+0.40); HW-B tied at 0.50
        probs = {
            ("A", "A"): 0.9, ("B", "A"): 0.5, ("0", "A"): 0.5,
            ("B", "B"): 0.5, ("A", "B"): 0.5, ("0", "B"): 0.5,
        }
        recs, pkey = _records_from_table([("P01", probs), ("P02", probs)])
        s = stats.compute_summary(recs, pkey, expected_attempts_per_row=10, draws=100)
        self.assertAlmostEqual(s["metrics"]["d_A"]["mean"], 0.40)
        self.assertAlmostEqual(s["metrics"]["d_B"]["mean"], 0.00)
        self.assertAlmostEqual(s["metrics"]["M"]["mean"], 0.20)
        self.assertAlmostEqual(s["metrics"]["G_plus"]["mean"], 0.20)
        self.assertAlmostEqual(s["metrics"]["G_minus"]["mean"], 0.00)
        self.assertFalse(s["classification"]["net_positive_transfer"])
        self.assertEqual(s["classification"]["pattern"], "unilateral_positive_effect")

    def test_same_lesson_wins_both_yields_M_zero(self) -> None:
        # Lesson A beats B by +0.30 on BOTH HW-A and HW-B -> d_A=+0.30, d_B=-0.30, M=0
        probs = {
            ("A", "A"): 0.8, ("B", "A"): 0.5, ("0", "A"): 0.5,
            ("B", "B"): 0.5, ("A", "B"): 0.8, ("0", "B"): 0.5,
        }
        recs, pkey = _records_from_table([("P01", probs), ("P02", probs)])
        s = stats.compute_summary(recs, pkey, expected_attempts_per_row=10, draws=100)
        self.assertAlmostEqual(s["metrics"]["d_A"]["mean"], 0.30)
        self.assertAlmostEqual(s["metrics"]["d_B"]["mean"], -0.30)
        self.assertAlmostEqual(s["metrics"]["M"]["mean"], 0.00)
        self.assertEqual(s["classification"]["pattern"], "same_lesson_dominance")

    def test_mismatch_harm_only_not_positive_transfer(self) -> None:
        # CRITICAL TEST: Matched == Baseline (0.60), Mismatched == Baseline - 0.10 (0.50)
        # M = +0.10, G+ = 0.0, G- = -0.10 -> MUST flag mismatch_harm_only, NOT positive!
        probs = {
            ("A", "A"): 0.6, ("B", "A"): 0.5, ("0", "A"): 0.6,
            ("B", "B"): 0.6, ("A", "B"): 0.5, ("0", "B"): 0.6,
        }
        recs, pkey = _records_from_table([("P01", probs), ("P02", probs)])
        s = stats.compute_summary(recs, pkey, expected_attempts_per_row=10, draws=100)
        self.assertAlmostEqual(s["metrics"]["M"]["mean"], 0.10)
        self.assertAlmostEqual(s["metrics"]["G_plus"]["mean"], 0.00)
        self.assertAlmostEqual(s["metrics"]["G_minus"]["mean"], -0.10)
        self.assertTrue(s["classification"]["mismatch_harm_only"])
        self.assertFalse(s["classification"]["net_positive_transfer"])
        self.assertEqual(s["classification"]["pattern"], "mismatch_harm_only")

    def test_all_equal_null(self) -> None:
        probs = {(l, h): 0.5 for l in core.LESSONS for h in core.HOMEWORKS}
        recs, pkey = _records_from_table([("P01", probs), ("P02", probs)])
        s = stats.compute_summary(recs, pkey, expected_attempts_per_row=10, draws=100)
        for k in ("M", "d_A", "d_B", "G_plus", "G_minus"):
            self.assertAlmostEqual(s["metrics"][k]["mean"], 0.0)
        self.assertEqual(s["classification"]["pattern"], "null_or_tied")

    def test_error_conditions_and_relabel_symmetry(self) -> None:
        probs = {
            ("A", "A"): 0.8, ("B", "A"): 0.4, ("0", "A"): 0.5,
            ("B", "B"): 0.7, ("A", "B"): 0.6, ("0", "B"): 0.5,
        }
        recs, pkey = _records_from_table([("P01", probs), ("P02", probs)])
        s1 = stats.compute_summary(recs, pkey, expected_attempts_per_row=10, draws=100)

        # Permute A <-> B in private_key: d_A and d_B swap; M, G+, G- invariant
        swapped_key = []
        for k in pkey:
            nk = dict(k)
            if nk["lesson"] in ("A", "B"):
                nk["lesson"] = "B" if nk["lesson"] == "A" else "A"
            nk["homework"] = "B" if nk["homework"] == "A" else "A"
            swapped_key.append(nk)
        s2 = stats.compute_summary(recs, swapped_key, expected_attempts_per_row=10, draws=100)
        self.assertAlmostEqual(s1["metrics"]["M"]["mean"], s2["metrics"]["M"]["mean"])
        self.assertAlmostEqual(s1["metrics"]["G_plus"]["mean"], s2["metrics"]["G_plus"]["mean"])
        self.assertAlmostEqual(s1["metrics"]["d_A"]["mean"], s2["metrics"]["d_B"]["mean"])
        self.assertAlmostEqual(s1["metrics"]["d_B"]["mean"], s2["metrics"]["d_A"]["mean"])

        # Duplicate record
        with self.assertRaises(stats.StatsValidationError):
            stats.compute_summary(recs + [recs[0]], pkey, expected_attempts_per_row=10)
        # Missing attempt
        with self.assertRaises(stats.StatsValidationError):
            stats.compute_summary(recs[:-1], pkey, expected_attempts_per_row=10)
        # Invalid score
        bad = list(recs)
        bad[0] = dict(bad[0], correct=2)
        with self.assertRaises(stats.StatsValidationError):
            stats.compute_summary(bad, pkey, expected_attempts_per_row=10)

    def test_blind_method_usage_mapping(self) -> None:
        _, pkey = _records_from_table([("P01", {(l, h): 0.5 for l in core.LESSONS for h in core.HOMEWORKS})])
        anns = [
            {"row_id": "P01_A_A", "blind_label": "X", "X_is": "A"},
            {"row_id": "P01_B_A", "blind_label": "X", "X_is": "B"},
            {"row_id": "P01_0_A", "blind_label": "both", "X_is": "A"},
        ]
        cells = stats.summarize_blind_method_usage(anns, pkey)
        self.assertEqual(cells["A_A"]["A"], 1)
        self.assertEqual(cells["B_A"]["B"], 1)
        self.assertEqual(cells["0_A"]["mixed"], 1)

    def test_registered_verdict_and_ceiling_floor_subset(self) -> None:
        # 1) M >= +2pp and both d_A, d_B > 0 -> open_independent_replication
        v_go = stats.evaluate_registered_verdict(M_mean=0.02, d_A_mean=0.01, d_B_mean=0.03)
        self.assertEqual(v_go["verdict"], "open_independent_replication")
        # 2) M <= 0 -> negative_stop_line
        v_neg = stats.evaluate_registered_verdict(M_mean=0.0, d_A_mean=0.05, d_B_mean=-0.05)
        self.assertEqual(v_neg["verdict"], "negative_stop_line")
        v_neg2 = stats.evaluate_registered_verdict(M_mean=-0.01, d_A_mean=-0.01, d_B_mean=-0.01)
        self.assertEqual(v_neg2["verdict"], "negative_stop_line")
        # 3) Between 0 and +2pp, or M >= +2pp with one direction <= 0 -> descriptive_user_decision
        v_mid = stats.evaluate_registered_verdict(M_mean=0.015, d_A_mean=0.01, d_B_mean=0.02)
        self.assertEqual(v_mid["verdict"], "descriptive_user_decision")
        v_uni = stats.evaluate_registered_verdict(M_mean=0.05, d_A_mean=0.10, d_B_mean=0.0)
        self.assertEqual(v_uni["verdict"], "descriptive_user_decision")

        # Ceiling/floor subset: only checks (p_0_A + p_0_B)/2 in [0.1, 0.9]
        p_keep_lo = {("A", "A"): 0.2, ("B", "A"): 0.1, ("0", "A"): 0.1, ("B", "B"): 0.2, ("A", "B"): 0.1, ("0", "B"): 0.1}
        p_keep_hi = {("A", "A"): 0.9, ("B", "A"): 0.8, ("0", "A"): 0.9, ("B", "B"): 0.9, ("A", "B"): 0.8, ("0", "B"): 0.9}
        p_floor = {("A", "A"): 0.9, ("B", "A"): 0.0, ("0", "A"): 0.0, ("B", "B"): 0.9, ("A", "B"): 0.0, ("0", "B"): 0.0}
        p_ceil = {("A", "A"): 1.0, ("B", "A"): 1.0, ("0", "A"): 1.0, ("B", "B"): 1.0, ("A", "B"): 1.0, ("0", "B"): 0.9}
        recs, pkey = _records_from_table(
            [("P01", p_keep_lo), ("P02", p_keep_hi), ("P03", p_floor), ("P04", p_ceil)]
        )
        s = stats.compute_summary(recs, pkey, expected_attempts_per_row=10, draws=100)
        cf = s["ceiling_floor_subset"]
        self.assertEqual(cf["n_families"], 2)
        self.assertEqual(cf["families"], ["P01", "P02"])
        self.assertAlmostEqual(cf["metrics"]["M"]["mean"], 0.10)
        self.assertEqual(s["registered_verdict"]["verdict"], "open_independent_replication")
        self.assertIn("blind_unanimous_22", stats.RISK_FLAG_SUBSETS)
        self.assertEqual(len(stats.RISK_FLAG_SUBSETS["blind_unanimous_22"]), 22)


class TestT071EndToEndResume(unittest.TestCase):
    def test_synthetic_eval_resume_and_stats_recompute(self) -> None:
        # Install stub eduardo.utils so run_calibration_draws runs pure stdlib
        edu = types.ModuleType("eduardo")
        utils = types.ModuleType("eduardo.utils")

        async def call_openai_with_retries(fn, *a, **kw):
            last_exc = None
            for _ in range(int(kw.get("num_retries", 1))):
                try:
                    return await fn(*a, seed=kw["seed"])
                except Exception as exc:
                    last_exc = exc
            if kw.get("use_fallback"):
                return kw.get("fallback")
            raise last_exc

        utils.call_openai_with_retries = call_openai_with_retries
        edu.utils = utils
        old_edu = sys.modules.get("eduardo")
        old_utils = sys.modules.get("eduardo.utils")
        sys.modules["eduardo"] = edu
        sys.modules["eduardo.utils"] = utils

        class _FakeCompletions:
            def __init__(self, fail_once_rid: str):
                self.fail_once_rid = fail_once_rid
                self.seen_prompts: list[str] = []
                self.calls = 0

            async def create(self, *, model, messages, temperature, max_tokens, seed):
                self.calls += 1
                txt = messages[0]["content"]
                self.seen_prompts.append(txt)
                if all(k in txt for k in self.fail_once_rid) and not getattr(self, "_did_fail", False):
                    self._did_fail = True
                    raise RuntimeError("transient error")
                # Answer matches smoke S01/S02 right on A, wrong on 0
                ans = "700" if "25 \\times 28" in txt else (
                    "1751" if "17 \\times 103" in txt else (
                    "44" if "area $121$" in txt else "81"))
                if "Worked Example:" not in txt:
                    ans = "0"
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=f"\\boxed{{{ans}}}"), finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=80, completion_tokens=12),
                )

        class _FakeGrader:
            async def grade(self, q, gold, raw):
                ok = f"\\boxed{{{gold}}}" in raw
                return SimpleNamespace(correct=ok, llm_called=False, is_unknown=False, technical_failure=False)

        try:
            smoke_in, smoke_key = core.build_smoke_fixtures()
            # Pre-seed one technical failure for smoke_S01_A_A attempt 0,
            # and one valid completed record for smoke_S01_B_A attempt 0.
            prior = [
                {"row_id": "smoke_S01_A_A", "attempt_idx": 0, "technical_failure": True, "student_failed": True, "grader_tech_failed": False, "correct": None},
                {"row_id": "smoke_S01_B_A", "attempt_idx": 0, "technical_failure": False, "student_failed": False, "grader_tech_failed": False, "correct": 0, "raw_response": "\\boxed{0}"},
            ]
            fake_comp = _FakeCompletions(fail_once_rid=("area $121$", r"\sqrt{49} = 7"))
            fake_client = SimpleNamespace(chat=SimpleNamespace(completions=fake_comp))
            with tempfile.TemporaryDirectory() as td:
                out_p = Path(td) / "responses.jsonl"
                for p in prior:
                    out_p.write_text(
                        (out_p.read_text(encoding="utf-8") if out_p.exists() else "")
                        + json.dumps(p) + "\n",
                        encoding="utf-8",
                    )
                new_recs = asyncio.run(
                    eval_mod.run_calibration_draws(
                        student_inputs=smoke_in,
                        private_key=smoke_key,
                        student_clients=[fake_client],
                        student_model="student-local",
                        grader=_FakeGrader(),
                        namespace=core.SMOKE_SEED_NAMESPACE,
                        attempts_per_row=1,
                        existing_records=prior,
                    )
                )
                # 12 total minus 1 already valid (smoke_S01_B_A) = 11 newly executed
                self.assertEqual(len(new_recs), 11)
                retried = [r for r in new_recs if r["row_id"] == "smoke_S01_A_A"][0]
                self.assertEqual(retried["retry_count"], 1)
                self.assertEqual(retried["internal_retry_count"], 0)
                self.assertEqual(retried["correct"], 1)
                internal_retried = [r for r in new_recs if r["row_id"] == "smoke_S02_A_A"][0]
                self.assertEqual(internal_retried["internal_retry_count"], 1)
                self.assertEqual(internal_retried["correct"], 1)
                all_recs = prior + new_recs
                tech = eval_mod.tech_failure_metrics(all_recs)
                self.assertEqual(tech["draws_total"], 12)
                self.assertEqual(tech["failures"], 0)
                s = stats.compute_summary(
                    [r for r in all_recs if not r.get("technical_failure")],
                    smoke_key,
                    expected_attempts_per_row=1,
                    draws=50,
                )
                self.assertEqual(s["n_families"], 2)
                # Verify zero private_key answers leaked into student prompts
                for prompt in fake_comp.seen_prompts:
                    self.assertNotIn("smoke_S01", prompt)
        finally:
            if old_edu is None:
                sys.modules.pop("eduardo", None)
            else:
                sys.modules["eduardo"] = old_edu
            if old_utils is None:
                sys.modules.pop("eduardo.utils", None)
            else:
                sys.modules["eduardo.utils"] = old_utils

    def test_tech_failure_one_percent_gate(self) -> None:
        # 100 student calls, 1 student failure -> 1.0% (<= 0.01) -> no stop
        recs_ok = [
            {
                "row_id": f"r{i}",
                "attempt_idx": 0,
                "student_failed": (i == 0),
                "grader_tech_failed": False,
                "technical_failure": (i == 0),
                "correct": None if i == 0 else 1,
            }
            for i in range(100)
        ]
        m_ok = eval_mod.tech_failure_metrics(recs_ok)
        self.assertFalse(m_ok["stop_tech_failure"])
        # 99 student calls, 1 student failure -> 1/99 > 0.01 -> stop
        m_stop_s = eval_mod.tech_failure_metrics(recs_ok[:99])
        self.assertTrue(m_stop_s["stop_tech_failure"])
        # 99 grader calls, 1 grader failure -> 1/99 > 0.01 -> stop
        recs_g = [
            {
                "row_id": f"g{i}",
                "attempt_idx": 0,
                "student_failed": False,
                "grader_tech_failed": (i == 0),
                "technical_failure": (i == 0),
                "correct": None if i == 0 else 1,
            }
            for i in range(99)
        ]
        m_stop_g = eval_mod.tech_failure_metrics(recs_g)
        self.assertTrue(m_stop_g["stop_tech_failure"])

    def test_qwen4_blind_method_annotation_isolation(self) -> None:
        seen_user_msgs: list[str] = []

        class _FakeJudgeComp:
            async def create(self, *, model, messages, temperature, max_tokens, extra_body):
                seen_user_msgs.append(messages[1]["content"])
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content='{"method": "X"}'))]
                )

        judge = SimpleNamespace(chat=SimpleNamespace(completions=_FakeJudgeComp()))
        smoke_in, smoke_key = core.build_smoke_fixtures()
        recs = [
            {
                "row_id": r["row_id"],
                "attempt_idx": 0,
                "technical_failure": False,
                "raw_response": "Some derivation \\boxed{42}",
            }
            for r in smoke_in
        ]
        cands = [
            {"id": "S01", "markers": {"A": "Method_A_S01", "B": "Method_B_S01"}},
            {"id": "S02", "markers": {"A": "Method_A_S02", "B": "Method_B_S02"}},
        ]
        packets, unblind = eval_mod.build_blind_method_packets(
            records=recs,
            student_inputs=smoke_in,
            private_key=smoke_key,
            candidates=cands,
            attempt_idx=0,
        )
        anns = asyncio.run(
            eval_mod.annotate_method_usage_qwen4(
                packets=packets, unblind_key=unblind, judge_client=judge
            )
        )
        self.assertEqual(len(anns), 12)
        for msg in seen_user_msgs:
            self.assertNotIn("smoke_S01", msg)
            self.assertNotIn("1751", msg)
        cells = stats.summarize_blind_method_usage(anns, smoke_key)
        self.assertEqual(sum(sum(v.values()) for v in cells.values()), 12)

    def test_smoke_max_new_draws_and_template_verifier(self) -> None:
        from training.t071_dual_solution import t071_stage1_2 as drv

        smoke_in, smoke_key = core.build_smoke_fixtures()
        recs = [
            {
                "row_id": r["row_id"],
                "attempt_idx": 0,
                "technical_failure": False,
                "prompt_tokens": None,
            }
            for r in smoke_in
        ]
        info = drv._verify_smoke_templates(smoke_in, smoke_key, recs, None)
        self.assertTrue(info["baseline_no_material"])
        self.assertTrue(info["example_rendered_once"])
        self.assertEqual(len(drv._smoke_candidates()), 2)

        # Verify BatchEncoding-like Mapping return from apply_chat_template is unwrapped
        tf_mod = types.ModuleType("transformers")

        class _FakeTok:
            @classmethod
            def from_pretrained(cls, *a, **kw):
                return cls()

            def apply_chat_template(self, msgs, **kw):
                return {"input_ids": [1, 2, 3, 4, 5], "attention_mask": [1, 1, 1, 1, 1]}

        tf_mod.AutoTokenizer = _FakeTok
        old_tf = sys.modules.get("transformers")
        sys.modules["transformers"] = tf_mod
        try:
            recs_tok = [dict(r, prompt_tokens=5) for r in recs]
            info_tok = drv._verify_smoke_templates(smoke_in, smoke_key, recs_tok, "/fake/tok")
            self.assertEqual(info_tok["prompt_tok_checked"], 12)
            self.assertEqual(info_tok["prompt_tok_exact_matches"], 12)
            self.assertEqual(info_tok["prompt_tok_max_delta"], 0)
        finally:
            if old_tf is None:
                sys.modules.pop("transformers", None)
            else:
                sys.modules["transformers"] = old_tf

    def test_build_grader_import_target_exists(self) -> None:
        from training.t063_example_homework import t063_posttest

        self.assertTrue(callable(t063_posttest.build_grader))

    def test_phase_smoke_fresh_clients_per_resume_batch_and_closed(self) -> None:
        from training.t071_dual_solution import t071_stage1_2 as drv

        edu = types.ModuleType("eduardo")
        utils = types.ModuleType("eduardo.utils")

        async def call_openai_with_retries(fn, *a, **kw):
            return await fn(*a, seed=kw["seed"])

        utils.call_openai_with_retries = call_openai_with_retries
        edu.utils = utils
        old_edu = sys.modules.get("eduardo")
        old_utils = sys.modules.get("eduardo.utils")
        sys.modules["eduardo"] = edu
        sys.modules["eduardo.utils"] = utils

        created_clients: list[Any] = []
        created_loops: set[int] = set()

        class _FakeClient:
            def __init__(self, url: str):
                self.url = url
                self.loop_id = id(asyncio.get_running_loop())
                created_loops.add(self.loop_id)
                self.closed = False
                self.chat = SimpleNamespace(completions=self)
                created_clients.append(self)

            async def create(self, **kw):
                # Enforce that client is only used on the loop where it was constructed and before close()
                assert not self.closed
                assert id(asyncio.get_running_loop()) == self.loop_id
                msgs = kw["messages"]
                if len(msgs) > 1 and "Method X:" in msgs[1]["content"]:
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content='{"method": "X"}'))]
                    )
                txt = msgs[0]["content"]
                ans = "700" if "25 \\times 28" in txt else (
                    "1751" if "17 \\times 103" in txt else (
                    "44" if "area $121$" in txt else "81"))
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=f"\\boxed{{{ans}}}"), finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=60, completion_tokens=10),
                )

            async def close(self):
                self.closed = True

        class _FakeGrader:
            def __init__(self):
                self._client = _FakeClient("http://judge")

            async def grade(self, q, gold, raw):
                assert not self._client.closed
                return SimpleNamespace(
                    correct=(f"\\boxed{{{gold}}}" in raw),
                    llm_called=False,
                    is_unknown=False,
                    technical_failure=False,
                )

        orig_client = drv._client
        orig_grader = eval_mod.build_grader
        orig_pkg_check = core.assert_grader_packages
        try:
            drv._client = lambda url, key, timeout=600.0: _FakeClient(url)
            eval_mod.build_grader = lambda **kw: _FakeGrader()
            core.assert_grader_packages = lambda: {}
            with tempfile.TemporaryDirectory() as td:
                rc = drv.main(
                    [
                        "--phase",
                        "smoke",
                        "--data-dir",
                        td,
                        "--run-dir",
                        td,
                        "--student-urls",
                        "http://127.0.0.1:9991/v1",
                        "--judge-url",
                        "http://127.0.0.1:9992/v1",
                    ]
                )
                self.assertEqual(rc, 0)
                sum_obj = json.loads(
                    (Path(td) / "smoke" / "smoke_engineering_summary.json").read_text(encoding="utf-8")
                )
                self.assertEqual(sum_obj["resume_first_batch"], 10)
                self.assertEqual(sum_obj["resume_second_batch"], 2)
                self.assertEqual(sum_obj["resume_idempotent_extra"], 0)
                self.assertEqual(sum_obj["qwen4_method_errors"], 0)
                # 3 student + 3 grader + 1 method judge = 7 clients, all closed and created inside one loop
                self.assertEqual(len(created_clients), 7)
                self.assertTrue(all(c.closed for c in created_clients))
                self.assertEqual(len(created_loops), 1)
        finally:
            drv._client = orig_client
            eval_mod.build_grader = orig_grader
            core.assert_grader_packages = orig_pkg_check
            if old_edu is None:
                sys.modules.pop("eduardo", None)
            else:
                sys.modules["eduardo"] = old_edu
            if old_utils is None:
                sys.modules.pop("eduardo.utils", None)
            else:
                sys.modules["eduardo.utils"] = old_utils


if __name__ == "__main__":
    unittest.main()
