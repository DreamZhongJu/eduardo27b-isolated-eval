"""T-063 stage 1 unit tests (cu04: stdlib only, no GPU, no model calls)."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from training.t063_example_homework import t063_core as core
from training.t063_example_homework import t063_explain as explain
from training.t063_example_homework import t063_sft_compare as cmp
from training.t063_example_homework import t063_stage1 as st
from training.t063_example_homework.t063_stats import build_score_table


class _FakeMessage:
    def __init__(self, content: str, reasoning_content=None) -> None:
        self.content = content
        self.reasoning_content = reasoning_content


class _FakeChoice:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.message = _FakeMessage(content)
        self.finish_reason = finish_reason


class _FakeUsage:
    completion_tokens = 12


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage()


class _FakeCompletions:
    def __init__(self, contents) -> None:
        self._contents = list(contents)
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        idx = min(self.calls - 1, len(self._contents) - 1)
        return _FakeResponse(self._contents[idx])


class _FakeClient:
    def __init__(self, contents) -> None:
        self.completions = _FakeCompletions(contents)
        self.chat = self


def _explanation_record(sid: str, valid: int, tokens=None, clamped=None) -> dict:
    slots = []
    for j in range(1, 9):
        att = {
            "valid": j <= valid,
            "reasons": [] if j <= valid else ["answer_mismatch"],
            "technical_failure": False,
            "visible": f"note-{sid}-{j}" if j <= valid else "",
            "visible_tokens": (tokens or {}).get(j, 100),
            "finish_reason": "stop",
            "budget_exhausted": False,
            "max_tokens_clamped": bool(clamped and j in clamped),
            "effective_max_tokens": (clamped or {}).get(j, 16384),
        }
        slots.append({"slot": j, "arm": f"EX-{j}", "attempts": [att], "summary": {}})
    return {
        "source_id": sid,
        "slots": slots,
        "problem_summary": {
            "valid_explanations": valid,
            "invalid_slots": 8 - valid,
            "resamples_used": 0,
            "excluded": valid < 6,
        },
        "attempts_total": 8,
        "technical_failures": 0,
        "explanations": {f"EX-{j}": f"note-{sid}-{j}" for j in range(1, valid + 1)},
        "visible_tokens": {f"EX-{j}": (tokens or {}).get(j, 100) for j in range(1, valid + 1)},
    }


class TestPhasePathsAndResume(unittest.TestCase):
    def test_smoke_and_full_paths_are_disjoint(self) -> None:
        paths = st.phase_paths(Path("/tmp/run"))
        self.assertEqual(len(set(paths.values())), len(paths))
        self.assertNotEqual(paths["smoke_explanations"].parent, paths["explanations"].parent)
        self.assertNotEqual(paths["smoke_posttest"].parent, paths["posttest"].parent)

    def test_append_read_and_done_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "records.jsonl"
            st.append_jsonl(path, {"sid": "s1", "arm": "PA-0"})
            st.append_jsonl(path, {"sid": "s2", "arm": "EX-1"})
            rows = st.read_jsonl(path)
            self.assertEqual([r["sid"] for r in rows], ["s1", "s2"])
            self.assertEqual(st.done_keys(path, ["sid", "arm"]), {("s1", "PA-0"), ("s2", "EX-1")})
            self.assertEqual(st.done_keys(Path(tmp) / "missing.jsonl", ["sid"]), set())
            mode = os.stat(path).st_mode & 0o777
            self.assertEqual(mode, 0o600)

    def test_select_smoke_sids_is_deterministic(self) -> None:
        sids = ["b", "a", "c", "d"]
        self.assertEqual(st.select_smoke_sids(sids), ["a", "b", "c"])
        self.assertEqual(st.select_smoke_sids(sids, n=2), ["a", "b"])

    def test_split_urls(self) -> None:
        self.assertEqual(st._split_urls("http://a/v1, http://b/v1"), ["http://a/v1", "http://b/v1"])
        self.assertEqual(st._split_urls(""), [])

    def test_smoke_tag_gives_each_invocation_its_own_dir(self) -> None:
        base = st.phase_paths(Path("/tmp/run"))
        tagged = st.phase_paths(Path("/tmp/run"), smoke_tag="20261212_160000")
        self.assertNotEqual(base["smoke_explanations"], tagged["smoke_explanations"])
        self.assertEqual(tagged["smoke_explanations"].parent.name, "20261212_160000")
        self.assertEqual(base["explanations"], tagged["explanations"])
        with self.assertRaises(ValueError):
            st.phase_paths(Path("/tmp/run"), smoke_tag="../x")


class TestExplanationAccounting(unittest.TestCase):
    def test_arms_for_explanations_skips_missing_slots(self) -> None:
        arms = st.arms_for_explanations({"EX-1": "x", "EX-2": "", "EX-3": "y"})
        self.assertEqual(arms, ["PA-0", "PA-3", "EX-1", "EX-3"])
        self.assertEqual(st.arms_for_explanations(None), ["PA-0", "PA-3"])

    def test_valid_explanation_histogram(self) -> None:
        records = [
            _explanation_record("s1", 8),
            _explanation_record("s2", 7),
            _explanation_record("s3", 6),
            _explanation_record("s4", 6),
        ]
        self.assertEqual(
            st.valid_explanation_histogram(records), {"6": 2, "7": 1, "8": 1}
        )

    def test_clamp_summary_counts_and_minimum(self) -> None:
        records = [
            _explanation_record("s1", 8, clamped={3: 9000}),
            _explanation_record("s2", 8, clamped={1: 12000, 2: 8000}),
        ]
        res = st.clamp_summary(records)
        self.assertEqual(res["requests_total"], 16)
        self.assertEqual(res["requests_clamped"], 3)
        self.assertEqual(res["min_effective_max_tokens"], 8000)
        self.assertAlmostEqual(res["clamped_share"], 3 / 16)

    def test_clamp_summary_without_clamps(self) -> None:
        res = st.clamp_summary([_explanation_record("s1", 8)])
        self.assertEqual(res["requests_clamped"], 0)
        self.assertIsNone(res["min_effective_max_tokens"])

    def test_length_distribution(self) -> None:
        res = st.length_distribution([10, 20, 30, 40])
        self.assertEqual(res["n"], 4)
        self.assertAlmostEqual(res["mean"], 25.0)
        self.assertAlmostEqual(res["median"], 25.0)
        self.assertAlmostEqual(res["p25"], 17.5)
        self.assertAlmostEqual(res["p75"], 32.5)
        self.assertEqual(st.length_distribution([])["n"], 0)


class TestSmokeAndStopLines(unittest.TestCase):
    def test_smoke_gate_stops_on_any_technical_failure(self) -> None:
        self.assertEqual(
            st.smoke_failures({"technical_failures": 0}, {"failures": 0}), 0
        )
        self.assertEqual(
            st.smoke_failures({"technical_failures": 1}, {"failures": 0}), 1
        )
        self.assertEqual(
            st.smoke_failures({"technical_failures": 0}, {"failures": 2}), 2
        )

    def test_stop_reasons_cover_every_line(self) -> None:
        clean = {"stop_tech_failure": False, "stop_excluded_problems": False}
        self.assertEqual(
            st.stop_reasons(
                explanation_summary=clean,
                posttest_summary={"stop_tech_failure": False},
                control={"passed": True},
            ),
            [],
        )
        self.assertEqual(
            st.stop_reasons(
                explanation_summary={"stop_tech_failure": True, "stop_excluded_problems": False},
                posttest_summary={"stop_tech_failure": True},
                control={"passed": False},
            ),
            ["explanation_tech_failure", "posttest_tech_failure", "positive_control"],
        )
        self.assertEqual(
            st.stop_reasons(
                explanation_summary={"stop_tech_failure": False, "stop_excluded_problems": True},
                posttest_summary={"stop_tech_failure": False},
            ),
            ["excluded_problems"],
        )

    def test_preflight_gate_passes_and_stops(self) -> None:
        good = dict(
            prompt_sha256=core.EXPECTED_EXPLAIN_PROMPT_SHA256,
            ref_solutions_sha256=core.EXPECTED_REF_SOLUTIONS_SHA256,
            packages=dict(core.EXPECTED_GRADER_PACKAGES),
            free_gpus=list(range(8)),
        )
        info = st.preflight_gate(**good)
        self.assertEqual(info["free_gpus"], 8)

        for bad, status in (
            (dict(good, prompt_sha256="deadbeef"), "T063_STAGE1_STOP_PROMPT_HASH"),
            (
                dict(good, ref_solutions_sha256="deadbeef"),
                "T063_STAGE1_STOP_REF_HASH",
            ),
            (
                dict(good, packages={"math-verify": "0.7.0", "latex2sympy2-extended": "1.10.2"}),
                "T063_STAGE1_STOP_GRADER_PACKAGES",
            ),
            (dict(good, free_gpus=[0, 1, 2]), "T063_STAGE1_STOP_GPU_NOT_FREE"),
        ):
            with self.assertRaises(st.StageStop) as ctx:
                st.preflight_gate(**bad)
            self.assertEqual(ctx.exception.status, status)
            self.assertEqual(ctx.exception.rc, 2)

    def test_preflight_gate_without_gpu_requirement(self) -> None:
        st.preflight_gate(
            prompt_sha256=core.EXPECTED_EXPLAIN_PROMPT_SHA256,
            ref_solutions_sha256=core.EXPECTED_REF_SOLUTIONS_SHA256,
            packages=dict(core.EXPECTED_GRADER_PACKAGES),
            free_gpus=[],
            required_gpus=0,
        )


class TestD7AndNotes(unittest.TestCase):
    def test_rlt_reward_is_mean_plus_one_percent_of_min(self) -> None:
        self.assertAlmostEqual(st.rlt_reward([-1.0, -2.0, -3.0]), -2.0 + 0.01 * -3.0)
        self.assertIsNone(st.rlt_reward([None, None]))
        self.assertIsNone(st.rlt_reward([]))

    def test_rlt_messages_are_problem_plus_note(self) -> None:
        msgs = st.rlt_messages("P", "NOTE", "SYS[{problem}]")
        self.assertEqual([m["role"] for m in msgs], ["system", "assistant"])
        self.assertEqual(msgs[0]["content"], "SYS[P]")
        self.assertEqual(msgs[1]["content"], core.pa3_style_note_content("P", "NOTE"))
        self.assertNotIn("transfer", msgs[1]["content"].lower())

    def test_build_notes_uses_reference_solution_and_explanations(self) -> None:
        ctx = {"sids": ["s1"], "ref_solutions": {"s1": "REF"}}
        notes = st.build_notes(ctx, [_explanation_record("s1", 6)])
        self.assertIsNone(notes["s1"]["PA-0"])
        self.assertEqual(notes["s1"]["PA-3"], "REF")
        self.assertEqual(sorted(notes["s1"]), ["EX-1", "EX-2", "EX-3", "EX-4", "EX-5", "EX-6", "PA-0", "PA-3"])


class TestStatsHelpers(unittest.TestCase):
    def _table(self) -> object:
        rows = []
        for line in ("self_built", "author"):
            for sid, pa0, pa3, ex in (
                ("s1", 0.10, 0.30, {"EX-1": 0.40, "EX-2": 0.20}),
                ("s2", 0.20, 0.40, {"EX-1": 0.50, "EX-2": 0.30}),
            ):
                rows.append({"line": line, "arm": "PA-0", "sid": sid, "full": pa0})
                rows.append({"line": line, "arm": "PA-3", "sid": sid, "full": pa3})
                for arm, val in ex.items():
                    rows.append({"line": line, "arm": arm, "sid": sid, "full": val})
        return build_score_table(rows)

    def test_arm_absolute_values(self) -> None:
        res = st.arm_absolute_values(self._table())
        self.assertAlmostEqual(res["self_built"]["pa0"], 0.15)
        self.assertAlmostEqual(res["self_built"]["pa3"], 0.35)
        self.assertAlmostEqual(res["self_built"]["ex_mean"], 0.35)
        self.assertAlmostEqual(res["self_built"]["ex_best_in_sample"], 0.45)
        self.assertEqual(res["author"]["n_problems"], 2)

    def test_method_split_labels(self) -> None:
        labels = st.problem_labels_from_method_split(
            [
                {"source_id": "s1", "track": "self_built", "final_label": "SAME"},
                {"source_id": "s1", "track": "self_built", "final_label": "SAME"},
                {"source_id": "s1", "track": "author", "final_label": "CHANGED"},
                {"source_id": "s2", "track": "self_built", "final_label": "SAME"},
                {"source_id": "s2", "track": "self_built", "final_label": "CHANGED"},
                {"source_id": "s3", "track": "author", "final_label": None},
                {"source_id": "s4", "track": "other", "final_label": "SAME"},
            ]
        )
        self.assertEqual(labels["s1"], {"self_built": "SAME", "author": "CHANGED"})
        self.assertEqual(labels["s2"], {"self_built": "MIXED"})
        self.assertNotIn("s3", labels)
        self.assertNotIn("s4", labels)

    def test_receipt_lines_pass_the_leak_guard(self) -> None:
        summary = {
            "n_problems_in_card": 94,
            "main_judge": {
                "delta_cross": {"mean": 0.02, "ci_lo": -0.01, "ci_hi": 0.05, "half_width": 0.03, "n_problems": 90},
                "direction_author_pick_self_eval": {"mean": 0.01},
                "direction_self_pick_author_eval": {"mean": 0.03},
            },
            "explanations": {
                "attempts_total": 760,
                "technical_failures": 1,
                "technical_failure_rate": 0.0013,
                "resamples_used": 12,
                "excluded_problems": 1,
                "valid_explanations_histogram": {"6": 1, "7": 2, "8": 91},
                "max_tokens": {"requests_total": 760, "requests_clamped": 4, "min_effective_max_tokens": 9000},
                "ex_visible_tokens": {"median": 700},
                "pa3_note_tokens": {"median": 580},
            },
            "posttest": {"student_calls": 15040, "failures": 3, "tech_fail_rate": 0.0002},
            "positive_control": {
                "passed": True,
                "per_line": {"self_built": {"mean": 0.31}, "author": {"mean": 0.28}},
            },
            "calls": 15040,
            "failures": 3,
        }
        lines = st.receipt_lines_from_summary(summary)
        self.assertEqual(lines["delta_cross_mean"], 0.02)
        self.assertEqual(lines["max_tokens_requests_clamped"], 4)
        self.assertEqual(lines["valid_explanations_histogram"], {"6": 1, "7": 2, "8": 91})
        self.assertNotIn("calls", lines)
        self.assertNotIn("failures", lines)

    def test_leak_guard_rejects_prose(self) -> None:
        with self.assertRaises(AssertionError):
            core.assert_no_text_leak({"note": "the student solved it with substitution"})


class TestReceiptAndExplanationPlumbing(unittest.TestCase):
    def test_receipt_prints_the_four_fixed_lines(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            st.receipt("T063_STAGE1_SMOKE_OK", 0, calls=384, failures=0, smoke_problems=3)
        out = buf.getvalue().strip().splitlines()
        self.assertEqual(out[0], "status: T063_STAGE1_SMOKE_OK")
        self.assertEqual(out[1], "rc: 0")
        self.assertEqual(out[2], "calls: 384")
        self.assertEqual(out[3], "failures: 0")
        self.assertEqual(out[4], "smoke_problems: 3")

    def test_smoke_sized_slot_accounting(self) -> None:
        two = [{"valid": True}, {"valid": True}]
        res = core.summarize_problem_explanations(two, expected_slots=2, min_valid=0)
        self.assertEqual(res["valid_explanations"], 2)
        self.assertFalse(res["excluded"])
        strict = core.summarize_problem_explanations(
            [{"valid": True}, {"valid": False}], expected_slots=2, min_valid=2
        )
        self.assertTrue(strict["excluded"])
        with self.assertRaises(ValueError):
            core.summarize_problem_explanations(two)

    def test_full_run_accounting_is_unchanged(self) -> None:
        eight = [{"valid": j <= 6} for j in range(1, 9)]
        res = core.summarize_problem_explanations(eight)
        self.assertEqual(res["valid_explanations"], 6)
        self.assertFalse(res["excluded"])
        seven = [{"valid": j <= 5} for j in range(1, 9)]
        self.assertTrue(core.summarize_problem_explanations(seven)["excluded"])

    def test_generate_explanations_records_effective_max_tokens(self) -> None:
        client = _FakeClient(["step one \\boxed{42}", "step two \\boxed{42}"])
        rec = asyncio.run(
            explain.generate_explanations_for_problem(
                client=client,
                model="t063-teacher",
                source_id="s1",
                source_problem="P",
                ref_solution="R",
                source_answer="42",
                count_tokens=lambda text: 12,
                tokenizer=None,
                max_model_len=None,
                boxed_extract=lambda text: "42",
                answer_check=lambda pred, gold: (pred == gold, []),
                forbidden_texts=["HOMEWORK"],
                explanations_per_problem=2,
                min_valid=0,
            )
        )
        self.assertEqual(rec["problem_summary"]["valid_explanations"], 2)
        self.assertFalse(rec["problem_summary"]["excluded"])
        self.assertEqual(sorted(rec["explanations"]), ["EX-1", "EX-2"])
        for slot in rec["slots"]:
            att = slot["attempts"][0]
            self.assertEqual(att["effective_max_tokens"], core.TEACHER_MAX_OUTPUT_TOKENS)
            self.assertFalse(att["max_tokens_clamped"])
        self.assertEqual(client.completions.calls, 2)

    def test_generate_explanations_counts_resamples(self) -> None:
        client = _FakeClient(["no boxed answer here"])
        rec = asyncio.run(
            explain.generate_explanations_for_problem(
                client=client,
                model="t063-teacher",
                source_id="s1",
                source_problem="P",
                ref_solution="R",
                source_answer="42",
                count_tokens=lambda text: 12,
                tokenizer=None,
                max_model_len=None,
                boxed_extract=lambda text: "",
                answer_check=lambda pred, gold: (False, ["no_boxed_answer"]),
                forbidden_texts=[],
                explanations_per_problem=1,
                min_valid=0,
            )
        )
        self.assertEqual(rec["problem_summary"]["valid_explanations"], 0)
        self.assertEqual(rec["attempts_total"], core.MAX_RESAMPLES_PER_SLOT + 1)
        self.assertEqual(rec["problem_summary"]["resamples_used"], core.MAX_RESAMPLES_PER_SLOT)


def _fake_wnorm(variants, p_posts):
    vals = [p for p in p_posts if p is not None]
    if not vals:
        return {"valid": False, "g_over_w": None}
    return {"valid": True, "g_over_w": sum(vals) / len(vals)}


def _posttest_record(sid: str, arm: str, n_correct: int, tokens: int) -> dict:
    return {
        "sid": sid,
        "arm": arm,
        "source_answer": "0",
        "visible_tokens": tokens,
        "self_variants": [
            {
                "variant_id": "v1",
                "problem": "P",
                "answer": "1",
                "p_pre": 0.1,
                "n_correct_hybrid": 2,
                "b": 0.0,
            }
        ],
        "self_outcomes": [[1 if i < n_correct else 0 for i in range(16)]],
        "author": {
            "answer": "2",
            "p_pre": 0.2,
            "outcomes": [1 if i < n_correct else 0 for i in range(16)],
        },
        "tech": {"student_calls": 32, "student_failed": 0, "grader_tech_failed": 0},
    }


class TestStatsSummaryWithBrokenD7(unittest.TestCase):
    def _records(self):
        expl, post, rlt = [], [], []
        for k, sid in enumerate(("s1", "s2", "s3")):
            expl.append(_explanation_record(sid, 8))
            post.append(_posttest_record(sid, "PA-0", 2 + k, 300 + 10 * k))
            post.append(_posttest_record(sid, "PA-3", 13 + k, 320 + 10 * k))
            for j, arm in enumerate(("EX-1", "EX-2", "EX-3")):
                post.append(_posttest_record(sid, arm, 6 + j + k, 340 + 20 * j + 10 * k))
                rlt.append(
                    {
                        "sid": sid,
                        "arm": arm,
                        "reward": -1.0 - j - 0.5 * k,
                        "n_tokens": 4,
                        "status": "ok",
                    }
                )
        return expl, post, rlt

    def _summary(self, *, d7_status: str = "computed", with_rlt: bool = True) -> dict:
        expl, post, rlt = self._records()
        return st.build_stats_summary(
            n_problems_in_card=3,
            val_parquet_sha256="a" * 64,
            ref_solutions_sha256="b" * 64,
            expl_records=expl,
            post_records=post,
            rlt_records=rlt if with_rlt else [],
            equiv_fn=lambda a, b: False,
            d7_status=d7_status,
            wnorm_fn=_fake_wnorm,
            seed=7,
            draws=40,
        )

    def test_failed_d7_still_writes_the_main_judge(self) -> None:
        summary = self._summary(d7_status="failed", with_rlt=False)
        self.assertEqual(summary["stop_reasons"], [])
        self.assertIsNotNone(summary["main_judge"]["delta_cross"]["mean"])
        self.assertIn(summary["verdict"], ("Go", "有条件", "No-Go"))
        self.assertEqual(summary["d7_status"], "failed")
        self.assertEqual(summary["descriptives"]["D7"]["status"], "not_computed")
        self.assertEqual(st.final_status(summary), ("T063_STAGE1_DONE_D7_MISSING", 0))

    def test_missing_rlt_records_do_not_stop_the_run(self) -> None:
        summary = self._summary(d7_status="computed", with_rlt=False)
        self.assertEqual(summary["d7_status"], "no_records")
        self.assertIn("main_judge", summary)
        self.assertEqual(st.final_status(summary), ("T063_STAGE1_DONE_D7_MISSING", 0))

    def test_computed_d7_keeps_the_plain_done_status(self) -> None:
        summary = self._summary()
        self.assertEqual(summary["d7_status"], "computed")
        self.assertIn("self_built", summary["descriptives"]["D7"])
        self.assertEqual(st.final_status(summary), ("T063_STAGE1_DONE", 0))

    def test_summary_marks_the_visible_cap_and_source(self) -> None:
        summary = self._summary()
        self.assertEqual(summary["explanation_cap_tokens"], 8192)
        self.assertEqual(summary["explanation_source"], "original")


class TestRejudgeAndSmokeGate(unittest.TestCase):
    def test_visible_cap_is_8192(self) -> None:
        self.assertEqual(core.MAX_VISIBLE_TOKENS, 8192)

    def test_rejudged_length_attempt_becomes_valid(self) -> None:
        att = {
            "valid": False,
            "reasons": ["visible_too_long"],
            "technical_failure": False,
            "visible": "x",
            "visible_tokens": 5000,
        }
        out = explain.rejudge_attempt(att)
        self.assertTrue(out["valid"])
        self.assertEqual(out["reasons"], [])
        self.assertEqual(att["reasons"], ["visible_too_long"])

    def test_rejudge_keeps_an_attempt_over_the_new_cap_invalid(self) -> None:
        att = {
            "valid": False,
            "reasons": ["visible_too_long"],
            "technical_failure": False,
            "visible": "x",
            "visible_tokens": 9000,
        }
        out = explain.rejudge_attempt(att)
        self.assertFalse(out["valid"])
        self.assertEqual(out["reasons"], ["visible_too_long"])

    def test_rejudge_keeps_cap_free_reasons(self) -> None:
        att = {
            "valid": False,
            "reasons": ["no_boxed_answer"],
            "technical_failure": False,
            "visible": "x",
            "visible_tokens": 100,
        }
        out = explain.rejudge_attempt(att)
        self.assertFalse(out["valid"])
        self.assertEqual(out["reasons"], ["no_boxed_answer"])

    def test_problem_rejudge_unexcludes_and_takes_the_first_valid(self) -> None:
        rec = _explanation_record("s1", valid=0)
        for slot in rec["slots"]:
            slot["attempts"][0]["reasons"] = ["visible_too_long"]
            slot["attempts"][0]["visible_tokens"] = 5000
        out = explain.rejudge_problem_record(rec)
        self.assertEqual(out["problem_summary"]["valid_explanations"], 8)
        self.assertFalse(out["problem_summary"]["excluded"])
        self.assertEqual(len(out["explanations"]), 8)

        rec2 = _explanation_record("s2", valid=8)
        rec2["slots"][0]["attempts"] = [
            {
                "valid": False,
                "reasons": ["no_boxed_answer"],
                "technical_failure": False,
                "visible": "bad",
                "visible_tokens": 100,
            },
            {
                "valid": True,
                "reasons": [],
                "technical_failure": False,
                "visible": "good",
                "visible_tokens": 200,
            },
        ]
        out2 = explain.rejudge_problem_record(rec2)
        self.assertEqual(out2["slots"][0]["summary"]["chosen_attempt_idx"], 1)
        self.assertEqual(out2["slots"][0]["visible"], "good")
        self.assertEqual(out2["attempts_total"], 9)

    def test_invalid_reason_counts(self) -> None:
        rec = _explanation_record("s1", valid=7)
        rec["slots"][7]["attempts"][0]["reasons"] = ["answer_mismatch", "parse_error"]
        self.assertEqual(
            explain.invalid_reason_counts([rec]),
            {"answer_mismatch": 1, "parse_error": 1},
        )

    def test_smoke_gate_reads_the_tech_block(self) -> None:
        records = [
            {
                "sid": "s1",
                "arm": "PA-0",
                "tech": {"student_calls": 4, "student_failed": 0, "grader_tech_failed": 0},
            },
            {
                "sid": "s1",
                "arm": "EX-1",
                "tech": {"student_calls": 6, "student_failed": 1, "grader_tech_failed": 0},
            },
        ]
        post = st._posttest_summary(records)
        self.assertEqual(post["student_calls"], 10)
        self.assertGreater(post["student_calls"], 0)
        self.assertEqual(post["failures"], 1)
        self.assertEqual(
            st.posttest_tech_failure_summary([{"sid": "s1"}])["student_calls"], 0
        )

    def test_explain_records_prefer_the_rejudged_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = st.phase_paths(Path(tmp))
            self.assertEqual(st._explain_records_path(paths), paths["explanations"])
            paths["rejudge"].parent.mkdir(parents=True, exist_ok=True)
            paths["rejudge"].write_text("{}\n", encoding="utf-8")
            self.assertEqual(st._explain_records_path(paths), paths["rejudge"])

    def test_rlt_status_is_failed_when_every_call_failed(self) -> None:
        self.assertEqual(st.rlt_run_status(0, 0), "failed")
        self.assertEqual(st.rlt_run_status(3, 0), "failed")
        self.assertEqual(st.rlt_run_status(0, 752), "computed")
        self.assertEqual(st.rlt_run_status(0, 700), "computed")


class TestSftCompare(unittest.TestCase):
    def test_pick_arm_ties_go_to_the_lowest_index(self) -> None:
        self.assertEqual(
            cmp.pick_arm({"EX-2": 0.5, "EX-1": 0.5, "EX-3": None}, ["EX-1", "EX-2", "EX-3"]),
            "EX-1",
        )
        self.assertEqual(cmp.pick_arm({"EX-1": None, "EX-2": 0.1}, ["EX-1", "EX-2"]), "EX-2")
        self.assertIsNone(cmp.pick_arm({}, ["EX-1"]))

    def test_cross_pick_scores_the_other_line(self) -> None:
        pick = {"s1": {"EX-1": 0.1, "EX-2": 0.3}, "s2": {"EX-1": 0.4, "EX-2": None}}
        ev = {"s1": {"EX-1": 0.9, "EX-2": 0.2}, "s2": {"EX-1": 0.1, "EX-2": 0.5}}
        out = cmp.cross_pick(pick, ev, ["EX-1", "EX-2"])
        self.assertEqual(out, {"s1": 0.2, "s2": 0.1})

    def test_paired_bootstrap_is_deterministic_and_centred(self) -> None:
        a = cmp.paired_bootstrap([0.1] * 5, draws=200, seed=42)
        b = cmp.paired_bootstrap([0.1] * 5, draws=200, seed=42)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["mean"], 0.1)
        self.assertEqual(cmp.paired_bootstrap([])["n"], 0)

    def test_load_t053_averages_dialogues(self) -> None:
        rows = [
            {
                "arm_id": cmp.SFT_ARM,
                "source_id": "s1",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.2,
                "author_transfer_valid": True,
                "author_transfer_g": 0.1,
                "author_transfer_p_pre": 0.3,
            },
            {
                "arm_id": cmp.SFT_ARM,
                "source_id": "s1",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.4,
                "author_transfer_valid": False,
                "author_transfer_g": None,
                "author_transfer_p_pre": 0.3,
            },
            {
                "arm_id": cmp.C3_ARM,
                "source_id": "s1",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.1,
                "author_transfer_valid": True,
                "author_transfer_g": 0.0,
                "author_transfer_p_pre": 0.3,
            },
        ]
        out = cmp.load_t053_scores(rows, arms=(cmp.SFT_ARM, cmp.C3_ARM))
        self.assertAlmostEqual(out[cmp.SFT_ARM]["s1"]["self"], 0.3)
        self.assertAlmostEqual(out[cmp.SFT_ARM]["s1"]["author"], 0.1)
        self.assertEqual(out[cmp.SFT_ARM]["s1"]["n"], 2)

    def test_compare_marks_p_pre_mismatch(self) -> None:
        t063 = {
            "s1": {
                "EX-1": {"self": 0.5, "author": 0.4, "p_pre": 0.25},
                "EX-2": {"self": 0.3, "author": 0.2, "p_pre": 0.25},
            }
        }
        t053 = {
            cmp.SFT_ARM: {"s1": {"self": 0.3, "author": 0.3, "p_pre": 0.26, "n": 4}},
            cmp.C3_ARM: {"s1": {"self": 0.2, "author": 0.1, "p_pre": 0.26, "n": 4}},
        }
        res = cmp.compare(t063, t053, ex_arms=("EX-1", "EX-2"), draws=100, seed=42)
        self.assertEqual(res["n_intersection"], 1)
        self.assertEqual(res["sft_n_problems"], 1)
        self.assertEqual(res["c3_n_problems"], 1)
        self.assertEqual(res["p_pre_mismatch"], 1)
        self.assertIsNotNone(res["lines"]["self_built"]["cross_minus_sft"]["mean"])

    def test_missing_c3_arm_leaves_no_intersection(self) -> None:
        t063 = {"s1": {"EX-1": {"self": 0.5, "author": 0.4, "p_pre": 0.25}}}
        t053 = {cmp.SFT_ARM: {"s1": {"self": 0.3, "author": 0.3, "p_pre": 0.25, "n": 4}}}
        res = cmp.compare(t063, t053, ex_arms=("EX-1",), draws=50, seed=42)
        self.assertEqual(res["n_intersection"], 0)
        self.assertEqual(res["sft_n_problems"], 1)
        self.assertEqual(res["c3_n_problems"], 0)


if __name__ == "__main__":
    unittest.main()
