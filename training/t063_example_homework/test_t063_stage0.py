"""T-063 stage-0 synthetic unit tests (cu04, stdlib only, no model calls).

Covers the card's stage-0 list: composition byte-identity against kit-v19 PA-3,
no homework text in the teacher request, explanation validity / resampling /
exclusion, disjoint post-test seeds between the two lines, the main judge against
a hand-computed table, the test-set path guard and the no-text-leak sentinel.
"""
from __future__ import annotations

import ast
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.t063_example_homework import t063_core as core  # noqa: E402
from training.t063_example_homework import t063_counts as counts  # noqa: E402
from training.t063_example_homework import t063_explain as explain  # noqa: E402
from training.t063_example_homework import t063_posttest as posttest  # noqa: E402
from training.t063_example_homework import t063_stats as stats  # noqa: E402

KIT_V19_PROBE_RUNNER = CODE_ROOT / "training" / "schema_grounded" / "probe_runner.py"
KIT_V19_PROBE_RUNNER_SHA256 = (
    "d5c637c65edcc9edf47a10d94195359f0bd44f10696ff20a824d3c95f04a3b7c"
)

VARIANT_SENTINEL = "HOMEWORK-VARIANT-SENTINEL-7f3a"


def _load_kit_v19_pa3_builder() -> Any:
    """Exec only kit-v19's PA-3 context builder (cu04 has no eduardo / pandas)."""
    src = KIT_V19_PROBE_RUNNER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns: dict[str, Any] = {
        "Any": Any,
        "Mapping": Mapping,
        "Optional": Optional,
        "Sequence": Sequence,
        "STUDENT_VISIBLE_SCHEMA_FIELDS": (),
        "PA1_OMITTED_PROBLEM_PLACEHOLDER": "<omitted>",
    }
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations", asname=None)], level=0
    )
    wanted = {"build_probe_a_student_context", "format_student_visible_schema_notes"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            mod = ast.Module(body=[future, node], type_ignores=[])
            exec(compile(ast.fix_missing_locations(mod), str(KIT_V19_PROBE_RUNNER), "exec"), ns)
    return ns["build_probe_a_student_context"]


def _resp(
    content: Optional[str],
    *,
    reasoning_content: Optional[str] = None,
    finish_reason: str = "stop",
    completion_tokens: int = 120,
) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, reasoning_content=reasoning_content),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(completion_tokens=completion_tokens),
    )


class _FakeClient:
    def __init__(self, script: Sequence[Any]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _boxed_extract(text: str) -> str:
    if "\\boxed{" not in text:
        return ""
    return text.split("\\boxed{")[-1].rstrip("}")


def _answer_check(pred: str, gold: str) -> tuple[bool, list[str]]:
    if pred.strip() == gold.strip():
        return True, []
    return False, ["g2_answer_mismatch"]


def _token_counter(text: str) -> int:
    return core.MAX_VISIBLE_TOKENS + 1 if "LONG" in text else 100


def _table(full: Mapping[tuple, float], **kwargs: Any) -> stats.ScoreTable:
    return stats.ScoreTable(full=full, **kwargs)


def _varied_table(n_problems: int = 6) -> stats.ScoreTable:
    """Deterministic table with enough problems for the bootstrap CI to move."""
    full: dict[tuple, float] = {}
    for i in range(n_problems):
        sid = f"P{i + 1}"
        for j, arm in enumerate(core.EX_ARMS):
            full[("author", arm, sid)] = 0.05 * ((i + 2 * j) % 9)
            full[("self_built", arm, sid)] = 0.04 * ((3 * i + j) % 11)
        full[("author", "PA-3", sid)] = 0.20 + 0.01 * i
        full[("self_built", "PA-3", sid)] = 0.18 + 0.02 * i
    return _table(full)


class TestExplainPrompt(unittest.TestCase):
    def test_prompt_sha_locked(self) -> None:
        self.assertEqual(
            core.file_sha256(core.EXPLAIN_PROMPT_PATH), core.EXPECTED_EXPLAIN_PROMPT_SHA256
        )
        self.assertEqual(
            core.load_explain_prompt(), core.EXPLAIN_PROMPT_PATH.read_text(encoding="utf-8")
        )

    def test_prompt_keeps_card_text(self) -> None:
        tpl = core.load_explain_prompt()
        self.assertIn("{source_problem}", tpl)
        self.assertIn("{ref_solution}", tpl)
        self.assertIn("\\boxed{}", tpl)
        self.assertIn("worked-example lecture", tpl)
        self.assertIn("Keep every concrete", tpl)
        self.assertNotIn("\r\n", tpl)

    def test_render_fills_both_placeholders(self) -> None:
        out = core.render_explain_prompt("PROBLEM-TEXT", "SOLUTION-TEXT")
        self.assertIn("[Example problem]\nPROBLEM-TEXT", out)
        self.assertIn("[Verified solution]\nSOLUTION-TEXT", out)
        self.assertNotIn("{source_problem}", out)
        self.assertNotIn("{ref_solution}", out)

    def test_render_rejects_placeholder_injection_and_empty(self) -> None:
        with self.assertRaises(ValueError):
            core.render_explain_prompt("x {ref_solution}", "sol")
        with self.assertRaises(ValueError):
            core.render_explain_prompt("prob", "y {source_problem}")
        with self.assertRaises(ValueError):
            core.render_explain_prompt("", "sol")

    def test_locked_prompt_mismatch_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "explain_prompt.txt"
            bad.write_text("tampered\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                core.load_explain_prompt(bad)

    def test_grader_package_pin(self) -> None:
        try:
            got = core.assert_grader_packages()
        except RuntimeError as exc:
            self.assertIn("missing grader package", str(exc))
        else:
            self.assertEqual(got, core.EXPECTED_GRADER_PACKAGES)


class TestComposition(unittest.TestCase):
    def setUp(self) -> None:
        self.problem = "Compute 12 * 13."
        self.note = "Step 1: 12 * 13 = 156.\n\\boxed{156}"
        self.kit = _load_kit_v19_pa3_builder()

    def test_kit_v19_source_locked(self) -> None:
        self.assertEqual(
            core.file_sha256(KIT_V19_PROBE_RUNNER), KIT_V19_PROBE_RUNNER_SHA256
        )

    def test_arms_are_pa0_pa3_and_eight_explanations(self) -> None:
        self.assertEqual(len(core.EX_ARMS), 8)
        self.assertEqual(core.ARMS, ("PA-0", "PA-3") + tuple(f"EX-{j}" for j in range(1, 9)))

    def test_ex_matches_kit_v19_pa3_bytewise(self) -> None:
        kit_prob, kit_tr = self.kit(
            "PA-3", source_problem=self.problem, reference_solution=self.note
        )
        for arm in core.EX_ARMS:
            prob, tr = core.build_student_context(
                arm, source_problem=self.problem, note=self.note
            )
            self.assertEqual(prob, kit_prob)
            self.assertEqual(tr, kit_tr)

    def test_pa0_matches_kit_v19_pa0(self) -> None:
        kit_prob, kit_tr = self.kit("PA-0", source_problem=self.problem)
        prob, tr = core.build_student_context("PA-0", source_problem=self.problem)
        self.assertEqual(prob, kit_prob)
        self.assertEqual(tr, kit_tr)
        self.assertEqual(tr, [])

    def test_only_the_note_body_changes(self) -> None:
        kit_prob, kit_tr = self.kit(
            "PA-3", source_problem=self.problem, reference_solution=self.note
        )
        header = kit_tr[0]["content"].split("Reference Solution:")[0]
        other = "A different explanation body.\n\\boxed{156}"
        _, tr = core.build_student_context("EX-4", source_problem=self.problem, note=other)
        self.assertEqual(tr[0]["role"], "user")
        self.assertTrue(tr[0]["content"].startswith(header))
        self.assertTrue(tr[0]["content"].endswith(f"Reference Solution:\n{other}"))
        self.assertNotEqual(tr[0]["content"], kit_tr[0]["content"])
        self.assertEqual(kit_prob, self.problem)

    def test_empty_note_rejected(self) -> None:
        with self.assertRaises(ValueError):
            core.build_student_context("EX-1", source_problem=self.problem, note="   ")
        with self.assertRaises(ValueError):
            core.build_student_context("PA-9", source_problem=self.problem, note="x")

    def test_final_messages_use_author_template(self) -> None:
        tree = ast.parse((HERE / "t063_core.py").read_text(encoding="utf-8"))
        fn = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "build_final_messages"
        )
        calls = [
            c
            for c in ast.walk(fn)
            if isinstance(c, ast.Call)
            and isinstance(c.func, ast.Attribute)
            and c.func.attr == "_build_final_attempt_messages"
        ]
        self.assertEqual(len(calls), 1)
        kw = {k.arg: k.value for k in calls[0].keywords}
        self.assertIn("transfer_problem", kw)
        self.assertIsInstance(kw["omit_teacher_turns"], ast.Constant)
        self.assertTrue(kw["omit_teacher_turns"].value)


class TestTeacherRequest(unittest.TestCase):
    def test_teacher_request_has_no_variant_text(self) -> None:
        msgs = core.build_teacher_messages("example problem", "verified solution")
        self.assertNotIn(VARIANT_SENTINEL, json.dumps(msgs, ensure_ascii=False))
        core.assert_no_variant_text(msgs, [VARIANT_SENTINEL])

    def test_variant_leak_is_detected(self) -> None:
        msgs = core.build_teacher_messages("example", f"solution {VARIANT_SENTINEL}")
        with self.assertRaises(AssertionError):
            core.assert_no_variant_text(msgs, [VARIANT_SENTINEL])

    def test_generation_request_is_locked_and_clean(self) -> None:
        client = _FakeClient([_resp("body\n\\boxed{156}") for _ in range(8)])
        rec = asyncio.run(
            explain.generate_explanations_for_problem(
                client=client,
                model="teacher-local",
                source_id="train:1",
                source_problem="Compute 12 * 13.",
                ref_solution="12 * 13 = 156.",
                source_answer="156",
                count_tokens=_token_counter,
                boxed_extract=_boxed_extract,
                answer_check=_answer_check,
                forbidden_texts=[VARIANT_SENTINEL],
            )
        )
        self.assertEqual(len(client.calls), 8)
        call = client.calls[0]
        self.assertEqual(call["temperature"], core.TEACHER_TEMPERATURE)
        self.assertEqual(call["top_p"], core.TEACHER_TOP_P)
        self.assertEqual(call["max_tokens"], core.TEACHER_MAX_OUTPUT_TOKENS)
        self.assertEqual(
            call["extra_body"], {"chat_template_kwargs": {"enable_thinking": True}}
        )
        self.assertEqual(len(call["messages"]), 1)
        blob = json.dumps(call["messages"], ensure_ascii=False)
        self.assertNotIn(VARIANT_SENTINEL, blob)
        self.assertIn("Compute 12 * 13.", blob)
        self.assertIn("12 * 13 = 156.", blob)
        self.assertEqual(rec["problem_summary"]["valid_explanations"], 8)
        self.assertFalse(rec["problem_summary"]["excluded"])

    def test_generation_stops_when_variant_text_would_leak(self) -> None:
        client = _FakeClient([_resp("body\n\\boxed{156}")])
        with self.assertRaises(AssertionError):
            asyncio.run(
                explain.generate_explanations_for_problem(
                    client=client,
                    model="teacher-local",
                    source_id="train:1",
                    source_problem="Compute 12 * 13.",
                    ref_solution=f"solution {VARIANT_SENTINEL}",
                    source_answer="156",
                    count_tokens=_token_counter,
                    boxed_extract=_boxed_extract,
                    answer_check=_answer_check,
                    forbidden_texts=[VARIANT_SENTINEL],
                )
            )
        self.assertEqual(client.calls, [])


class TestExplanationValidity(unittest.TestCase):
    def _check(self, **kwargs: Any) -> tuple[bool, list[str]]:
        base = {
            "visible": "Step 1.\n\\boxed{156}",
            "source_answer": "156",
            "visible_tokens": 100,
            "boxed_extract": _boxed_extract,
            "answer_check": _answer_check,
        }
        base.update(kwargs)
        return core.check_explanation_validity(**base)

    def test_valid_explanation(self) -> None:
        ok, reasons = self._check()
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

    def test_answer_mismatch_is_invalid(self) -> None:
        ok, reasons = self._check(visible="Step 1.\n\\boxed{157}")
        self.assertFalse(ok)
        self.assertIn("g2_answer_mismatch", reasons)

    def test_missing_boxed_answer_is_invalid(self) -> None:
        ok, reasons = self._check(visible="Step 1 only.")
        self.assertFalse(ok)
        self.assertIn("no_boxed_answer", reasons)

    def test_visible_too_long_is_invalid(self) -> None:
        ok, reasons = self._check(visible_tokens=core.MAX_VISIBLE_TOKENS + 1)
        self.assertFalse(ok)
        self.assertIn("visible_too_long", reasons)
        ok, reasons = self._check(visible_tokens=core.MAX_VISIBLE_TOKENS)
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

    def test_missing_token_count_is_invalid(self) -> None:
        ok, reasons = self._check(visible_tokens=None)
        self.assertFalse(ok)
        self.assertIn("visible_token_count_unavailable", reasons)

    def test_empty_visible_is_invalid(self) -> None:
        ok, reasons = self._check(visible="   ")
        self.assertFalse(ok)
        self.assertIn("empty_visible", reasons)

    def test_technical_failure_is_invalid(self) -> None:
        ok, reasons = self._check(technical_failure=True)
        self.assertFalse(ok)
        self.assertIn("technical_failure", reasons)

    def test_split_reasoning_content_field(self) -> None:
        out = core.split_explanation("visible body", reasoning_content="hidden")
        self.assertEqual(out["visible"], "visible body")
        self.assertEqual(out["thinking"], "hidden")
        self.assertFalse(out["unterminated_thinking"])
        self.assertFalse(out["budget_exhausted"])

    def test_split_inline_think_tags(self) -> None:
        out = core.split_explanation("<think>hidden</think>visible body")
        self.assertEqual(out["visible"], "visible body")
        self.assertEqual(out["thinking"], "hidden")
        self.assertFalse(out["unterminated_thinking"])

    def test_thinking_ate_the_whole_budget(self) -> None:
        out = core.split_explanation("<think>still thinking", finish_reason="length")
        self.assertEqual(out["visible"], "")
        self.assertTrue(out["unterminated_thinking"])
        self.assertTrue(out["budget_exhausted"])
        ok, reasons = core.check_explanation_validity(
            visible=out["visible"],
            source_answer="156",
            visible_tokens=0,
            unterminated_thinking=out["unterminated_thinking"],
            boxed_extract=_boxed_extract,
            answer_check=_answer_check,
        )
        self.assertFalse(ok)
        self.assertIn("empty_visible", reasons)

    def test_default_validity_path_is_kit_v19(self) -> None:
        src = (HERE / "t063_core.py").read_text(encoding="utf-8")
        self.assertIn("from training.schema_grounded.schema_validator import", src)
        self.assertIn("extract_boxed_answer", src)
        self.assertIn("validate_g2_math_equivalence", src)


class TestSlotAndProblemAccounting(unittest.TestCase):
    def test_first_valid_attempt_wins(self) -> None:
        s = core.summarize_slot_attempts([{"valid": True}, {"valid": True}])
        self.assertEqual(s, {"valid": True, "chosen_attempt_idx": 0, "resamples_used": 0, "attempts": 1})

    def test_resample_counted(self) -> None:
        s = core.summarize_slot_attempts([{"valid": False}, {"valid": True}])
        self.assertTrue(s["valid"])
        self.assertEqual(s["chosen_attempt_idx"], 1)
        self.assertEqual(s["resamples_used"], 1)

    def test_slot_with_no_valid_attempt(self) -> None:
        s = core.summarize_slot_attempts([{"valid": False}] * 3)
        self.assertFalse(s["valid"])
        self.assertIsNone(s["chosen_attempt_idx"])
        self.assertEqual(s["resamples_used"], 2)
        self.assertEqual(s["attempts"], 3)

    def test_attempt_cap_enforced(self) -> None:
        with self.assertRaises(ValueError):
            core.summarize_slot_attempts([{"valid": False}] * 4)
        with self.assertRaises(ValueError):
            core.summarize_slot_attempts([])

    def test_problem_excluded_below_six_valid(self) -> None:
        six = [{"valid": True}] * 6 + [{"valid": False}] * 2
        five = [{"valid": True}] * 5 + [{"valid": False}] * 3
        self.assertFalse(core.summarize_problem_explanations(six)["excluded"])
        self.assertTrue(core.summarize_problem_explanations(five)["excluded"])
        self.assertEqual(core.summarize_problem_explanations(five)["valid_explanations"], 5)
        with self.assertRaises(ValueError):
            core.summarize_problem_explanations([{"valid": True}] * 7)

    def test_generation_resamples_and_counts_failures(self) -> None:
        script = [
            _resp("<think>never closed", finish_reason="length"),
            _resp("ok\n\\boxed{156}"),
            _resp("ok\n\\boxed{156}"),
            _resp("wrong\n\\boxed{157}"),
            _resp("LONG body\n\\boxed{156}"),
            _resp("ok\n\\boxed{156}"),
            RuntimeError("vllm down"),
            _resp("ok\n\\boxed{156}"),
        ] + [_resp("ok\n\\boxed{156}") for _ in range(4)]
        client = _FakeClient(script)
        rec = asyncio.run(
            explain.generate_explanations_for_problem(
                client=client,
                model="teacher-local",
                source_id="train:1",
                source_problem="Compute 12 * 13.",
                ref_solution="12 * 13 = 156.",
                source_answer="156",
                count_tokens=_token_counter,
                boxed_extract=_boxed_extract,
                answer_check=_answer_check,
                forbidden_texts=[VARIANT_SENTINEL],
            )
        )
        self.assertEqual(rec["attempts_total"], 12)
        self.assertEqual(rec["technical_failures"], 1)
        ps = rec["problem_summary"]
        self.assertEqual(ps["valid_explanations"], 8)
        self.assertEqual(ps["resamples_used"], 4)
        self.assertEqual(ps["invalid_slots"], 0)
        self.assertFalse(ps["excluded"])
        self.assertEqual(len(rec["explanations"]), 8)
        self.assertEqual(sorted(rec["explanations"]), sorted(core.EX_ARMS))
        self.assertEqual(rec["slots"][0]["summary"]["resamples_used"], 1)
        self.assertEqual(rec["slots"][2]["summary"]["resamples_used"], 2)
        self.assertIn("technical_failure", rec["slots"][3]["attempts"][0]["reasons"])

    def test_generation_excludes_problem_with_too_few_valid(self) -> None:
        script = [_resp("wrong\n\\boxed{157}")] * 9 + [_resp("ok\n\\boxed{156}")] * 5
        client = _FakeClient(script)
        rec = asyncio.run(
            explain.generate_explanations_for_problem(
                client=client,
                model="teacher-local",
                source_id="train:2",
                source_problem="Compute 12 * 13.",
                ref_solution="12 * 13 = 156.",
                source_answer="156",
                count_tokens=_token_counter,
                boxed_extract=_boxed_extract,
                answer_check=_answer_check,
            )
        )
        ps = rec["problem_summary"]
        self.assertEqual(ps["valid_explanations"], 5)
        self.assertTrue(ps["excluded"])
        self.assertEqual(len(rec["explanations"]), 5)

    def test_run_summary_stop_lines(self) -> None:
        recs = [
            {
                "attempts_total": 100,
                "technical_failures": 3,
                "problem_summary": {"valid_explanations": 8, "resamples_used": 1, "excluded": False},
            }
            for _ in range(10)
        ]
        out = explain.explanation_run_summary(recs)
        self.assertEqual(out["n_problems"], 10)
        self.assertEqual(out["attempts_total"], 1000)
        self.assertEqual(out["technical_failures"], 30)
        self.assertTrue(out["stop_tech_failure"])
        self.assertFalse(out["stop_excluded_problems"])
        excluded_recs = [
            {
                "attempts_total": 10,
                "technical_failures": 0,
                "problem_summary": {"valid_explanations": 5, "resamples_used": 0, "excluded": True},
            }
            for _ in range(10)
        ]
        out = explain.explanation_run_summary(excluded_recs)
        self.assertEqual(out["excluded_problems"], 10)
        self.assertEqual(out["valid_explanations"], 50)
        self.assertFalse(out["stop_tech_failure"])
        self.assertTrue(out["stop_excluded_problems"])


class TestPosttestSeeds(unittest.TestCase):
    @staticmethod
    def _seeds(line: str) -> list[int]:
        out: list[int] = []
        for arm in core.ARMS:
            for sid in ("train:1", "train:2"):
                for vid in ("v1", "v2", "author_transfer"):
                    for i in range(16):
                        out.append(
                            core.posttest_seed(
                                line=line,
                                arm=arm,
                                source_id=sid,
                                variant_id=vid,
                                attempt_idx=i,
                            )
                        )
        return out

    def test_two_lines_share_no_seed(self) -> None:
        a = self._seeds("author")
        b = self._seeds("self_built")
        self.assertEqual(len(set(a) & set(b)), 0)
        core.assert_seed_sets_disjoint(a, b)

    def test_seeds_are_deterministic_and_specific(self) -> None:
        kw = {
            "line": "self_built",
            "arm": "EX-1",
            "source_id": "train:1",
            "variant_id": "v1",
            "attempt_idx": 3,
        }
        self.assertEqual(core.posttest_seed(**kw), core.posttest_seed(**kw))
        self.assertNotEqual(core.posttest_seed(**kw), core.posttest_seed(**{**kw, "arm": "EX-2"}))
        self.assertNotEqual(
            core.posttest_seed(**kw), core.posttest_seed(**{**kw, "attempt_idx": 4})
        )
        self.assertNotEqual(
            core.posttest_seed(**kw), core.posttest_seed(**{**kw, "line": "author"})
        )

    def test_overlap_is_detected(self) -> None:
        with self.assertRaises(AssertionError):
            core.assert_seed_sets_disjoint([1, 2, 3], [3, 4])

    def test_posttest_seeds_carry_the_line(self) -> None:
        tree = ast.parse((HERE / "t063_posttest.py").read_text(encoding="utf-8"))
        fn = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name == "run_posttest_seeded"
        )
        calls = [
            c
            for c in ast.walk(fn)
            if isinstance(c, ast.Call)
            and isinstance(c.func, ast.Name)
            and c.func.id == "posttest_seed"
        ]
        self.assertTrue(calls)
        for c in calls:
            kw = {k.arg: k.value for k in c.keywords}
            self.assertIn("line", kw)
            self.assertIsInstance(kw["line"], ast.Name)
            self.assertEqual(kw["line"].id, "line")


def _hand_table() -> stats.ScoreTable:
    """Two problems, 8 explanations per line, hand-checkable cross-line selection."""
    author = {
        "P1": [0.10, 0.50, 0.20, 0.30, 0.40, 0.05, 0.60, 0.25],
        "P2": [0.50, 0.50, 0.10, 0.20, 0.30, 0.40, 0.05, 0.15],
    }
    self_built = {
        "P1": [0.30, 0.20, 0.70, 0.10, 0.40, 0.50, 0.15, 0.35],
        "P2": [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80],
    }
    pa3 = {"author": {"P1": 0.40, "P2": 0.25}, "self_built": {"P1": 0.45, "P2": 0.20}}
    full: dict[tuple, float] = {}
    for line, table in (("author", author), ("self_built", self_built)):
        for sid, scores in table.items():
            for j, v in enumerate(scores):
                full[(line, core.EX_ARMS[j], sid)] = v
            full[(line, "PA-3", sid)] = pa3[line][sid]
    return _table(full)


class TestMainJudge(unittest.TestCase):
    def test_argmax_takes_lowest_index_on_ties(self) -> None:
        self.assertEqual(stats.argmax_lowest_index([0.5, 0.5, 0.4]), 0)
        self.assertEqual(stats.argmax_lowest_index([0.1, 0.9, 0.9]), 1)

    def test_hand_computed_delta_cross(self) -> None:
        res = stats.delta_cross(_hand_table(), seed=42, draws=10000)
        main = res["delta_cross"]
        self.assertEqual(main["n_problems"], 2)
        self.assertAlmostEqual(main["mean"], -0.175, places=9)
        self.assertAlmostEqual(main["ci_lo"], -0.25, places=6)
        self.assertAlmostEqual(main["ci_hi"], -0.10, places=6)
        self.assertAlmostEqual(
            res["direction_author_pick_self_eval"]["mean"], -0.20, places=9
        )
        self.assertAlmostEqual(
            res["direction_self_pick_author_eval"]["mean"], -0.15, places=9
        )
        self.assertAlmostEqual(res["d1_like_no_transfer"]["mean"], 0.015625, places=9)

    def test_tie_break_drives_the_pick(self) -> None:
        delta, dir_auth, dir_self, _ = stats._cross_line_problem_values(_hand_table())
        self.assertAlmostEqual(delta["P2"], -0.10, places=9)
        self.assertAlmostEqual(dir_auth["P2"], -0.10, places=9)
        self.assertAlmostEqual(dir_self["P2"], -0.10, places=9)
        self.assertAlmostEqual(delta["P1"], -0.25, places=9)

    def test_all_explanations_equal_collapses_to_d1(self) -> None:
        full: dict[tuple, float] = {}
        for line, ex, pa3 in (("author", 0.40, 0.20), ("self_built", 0.50, 0.30)):
            for arm in core.EX_ARMS:
                full[(line, arm, "P1")] = ex
            full[(line, "PA-3", "P1")] = pa3
        table = _table(full)
        res = stats.delta_cross(table, seed=42, draws=1000)
        self.assertAlmostEqual(res["delta_cross"]["mean"], 0.20, places=9)
        self.assertAlmostEqual(res["d1_like_no_transfer"]["mean"], 0.20, places=9)
        d1_self = stats.d1_explanation_mean_minus_pa3(table, "self_built", draws=1000)
        d1_auth = stats.d1_explanation_mean_minus_pa3(table, "author", draws=1000)
        self.assertAlmostEqual(d1_self["mean"], 0.20, places=9)
        self.assertAlmostEqual(d1_auth["mean"], 0.20, places=9)

    def test_bootstrap_is_reproducible(self) -> None:
        table = _varied_table()
        a = stats.delta_cross(table, seed=42, draws=2000)
        b = stats.delta_cross(table, seed=42, draws=2000)
        self.assertEqual(a, b)
        c = stats.delta_cross(table, seed=43, draws=2000)
        self.assertNotEqual(a["delta_cross"]["ci_lo"], c["delta_cross"]["ci_lo"])
        self.assertEqual(a["delta_cross"]["n_problems"], 6)

    def test_problem_with_six_valid_explanations_stays_in(self) -> None:
        author = [0.10, 0.50, 0.20, 0.30, 0.40, 0.05]
        self_built = [0.30, 0.20, 0.70, 0.10, 0.40, 0.50]
        full: dict[tuple, float] = {}
        for j, arm in enumerate(core.EX_ARMS[:6]):
            full[("author", arm, "P1")] = author[j]
            full[("self_built", arm, "P1")] = self_built[j]
        full[("author", "PA-3", "P1")] = 0.40
        full[("self_built", "PA-3", "P1")] = 0.45
        res = stats.delta_cross(_table(full), draws=500)
        self.assertEqual(res["delta_cross"]["n_problems"], 1)
        self.assertAlmostEqual(res["delta_cross"]["mean"], -0.225, places=9)

    def test_read_rule(self) -> None:
        self.assertEqual(
            stats.read_main_judge({"delta_cross": {"mean": 0.05, "ci_lo": 0.01}}), "Go"
        )
        self.assertEqual(
            stats.read_main_judge({"delta_cross": {"mean": 0.05, "ci_lo": -0.01}}), "有条件"
        )
        self.assertEqual(
            stats.read_main_judge({"delta_cross": {"mean": -0.02, "ci_lo": -0.05}}), "No-Go"
        )
        self.assertEqual(
            stats.read_main_judge({"delta_cross": {"mean": 0.0, "ci_lo": -0.01}}), "No-Go"
        )
        self.assertEqual(
            stats.read_main_judge({"delta_cross": {"mean": None, "ci_lo": None}}),
            "无法判读（没有有效题）",
        )

    def test_positive_control_gate(self) -> None:
        full: dict[tuple, float] = {}
        for line in core.LINES:
            for arm in core.EX_ARMS:
                full[(line, arm, "P1")] = 0.4
            full[(line, "PA-3", "P1")] = 0.5
            full[(line, "PA-0", "P1")] = 0.2
        ok = stats.positive_control(_table(full), draws=500)
        self.assertTrue(ok["passed"])
        full[("author", "PA-0", "P1")] = 0.4
        bad = stats.positive_control(_table(full), draws=500)
        self.assertFalse(bad["passed"])
        self.assertAlmostEqual(
            bad["per_line"]["author"]["mean"], 0.10, places=9
        )


class TestDescriptives(unittest.TestCase):
    def test_d2_split_half(self) -> None:
        odd = [0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
        even = [0.2, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4]
        full = {("self_built", a, "P1"): 0.3 for a in core.EX_ARMS}
        halves = {
            ("self_built", a, "P1"): (odd[j], even[j]) for j, a in enumerate(core.EX_ARMS)
        }
        table = _table(full, halves=halves)
        res = stats.d2_split_half(table, "self_built", draws=500)
        self.assertAlmostEqual(res["mean"], -0.175, places=9)

    def test_d2prime_compares_with_same_half_pa3(self) -> None:
        odd = [0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
        even = [0.2, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4]
        full: dict[tuple, float] = {}
        halves: dict[tuple, tuple] = {}
        for line in core.LINES:
            for j, a in enumerate(core.EX_ARMS):
                full[(line, a, "P1")] = 0.3
                halves[(line, a, "P1")] = (odd[j], even[j])
            full[(line, "PA-3", "P1")] = 0.25
            halves[(line, "PA-3", "P1")] = (0.30, 0.25)
        res = stats.d2prime_split_half_vs_pa3(_table(full, halves=halves), draws=500)
        self.assertAlmostEqual(res["two_line_mean"]["mean"], -0.05, places=9)
        self.assertAlmostEqual(res["per_line"]["author"]["mean"], -0.05, places=9)

    def test_d10_cross_line_spearman(self) -> None:
        full: dict[tuple, float] = {}
        for j, a in enumerate(core.EX_ARMS):
            full[("author", a, "P1")] = 0.1 * (j + 1)
            full[("self_built", a, "P1")] = 0.1 * (j + 1)
        for line in core.LINES:
            full[(line, "PA-3", "P1")] = 0.3
        res = stats.d10_cross_line_spearman(_table(full), draws=500)
        self.assertAlmostEqual(res["mean"], 1.0, places=9)
        self.assertEqual(res["n_problems_constant"], 0)

    def test_d10_constant_scores_counted(self) -> None:
        full = {
            (line, a, "P1"): 0.3 for line in core.LINES for a in core.EX_ARMS
        }
        for line in core.LINES:
            full[(line, "PA-3", "P1")] = 0.3
        res = stats.d10_cross_line_spearman(_table(full), draws=500)
        self.assertIsNone(res["mean"])
        self.assertEqual(res["n_problems_constant"], 1)

    def test_d6prime_length_matched(self) -> None:
        author = [0.10, 0.90, 0.50, 0.20, 0.20, 0.20, 0.20, 0.20]
        self_built = [0.20, 0.10, 0.60, 0.30, 0.30, 0.30, 0.30, 0.30]
        full: dict[tuple, float] = {}
        tokens: dict[tuple, int] = {("PA-3", "P1"): 100}
        for j, a in enumerate(core.EX_ARMS):
            full[("author", a, "P1")] = author[j]
            full[("self_built", a, "P1")] = self_built[j]
            tokens[(a, "P1")] = 400 if a == "EX-2" else 100
        full[("author", "PA-3", "P1")] = 0.30
        full[("self_built", "PA-3", "P1")] = 0.25
        table = _table(full, visible_tokens=tokens)
        self.assertAlmostEqual(
            stats.delta_cross(table, draws=500)["delta_cross"]["mean"], 0.025, places=9
        )
        res = stats.d6prime_length_matched(table, draws=500)
        self.assertEqual(res["n_problems"], 1)
        self.assertEqual(res["n_problems_dropped"], 0)
        self.assertAlmostEqual(
            res["delta_cross_length_matched"]["mean"], 0.275, places=9
        )
        self.assertAlmostEqual(res["median_length_ratio_ex_over_pa3"], 1.0, places=9)
        self.assertFalse(res["length_effect_flag"])

    def test_d8_label_split(self) -> None:
        table = _hand_table()
        labels = {
            "P1": {"author": "SAME", "self_built": "SAME"},
            "P2": {"author": "CHANGED", "self_built": "SAME"},
        }
        res = stats.d8_label_split(table, labels, draws=500)
        self.assertEqual(res["n_pure_same"], 1)
        self.assertEqual(res["n_with_changed"], 1)
        self.assertAlmostEqual(res["delta_cross_pure_same"]["mean"], -0.25, places=9)
        self.assertAlmostEqual(res["delta_cross_with_changed"]["mean"], -0.10, places=9)


def _record(
    arm: str,
    *,
    self_outcomes_v2: Sequence[Optional[int]],
    author_outcomes: Sequence[Optional[int]],
) -> dict[str, Any]:
    return {
        "arm": arm,
        "sid": "P1",
        "source_answer": "42",
        "self_variants": [
            {
                "variant_id": "v1",
                "problem": "variant one",
                "answer": "42",
                "p_pre": 0.5,
                "n_correct_hybrid": 8,
                "b": 0.0,
            },
            {
                "variant_id": "v2",
                "problem": "variant two",
                "answer": "7",
                "p_pre": 0.5,
                "n_correct_hybrid": 8,
                "b": 0.0,
            },
        ],
        "self_outcomes": [[1] * 16, list(self_outcomes_v2)],
        "author": {"answer": "7", "p_pre": 0.25, "outcomes": list(author_outcomes)},
    }


def _fake_wnorm(variants: Sequence[Any], p_posts: Sequence[Optional[float]]) -> dict[str, Any]:
    gains = [
        float(pp) - float(v.p_pre) for v, pp in zip(variants, p_posts) if pp is not None
    ]
    return {"valid": 1, "g_over_w": (sum(gains) / len(gains)) if gains else 0.0}


class TestD9AndPosttestScoring(unittest.TestCase):
    def test_score_rows_from_record(self) -> None:
        rec = _record("PA-3", self_outcomes_v2=[1] * 16, author_outcomes=[0] * 16)
        rows = posttest.score_rows_from_record(rec, wnorm_fn=_fake_wnorm)
        by_line = {r["line"]: r for r in rows}
        self.assertAlmostEqual(by_line["self_built"]["full"], 0.5, places=9)
        self.assertAlmostEqual(by_line["author"]["full"], -0.25, places=9)
        self.assertAlmostEqual(by_line["self_built"]["odd"], 0.5, places=9)
        self.assertAlmostEqual(by_line["self_built"]["even"], 0.5, places=9)

    def test_d9_drops_answer_overlap_variants(self) -> None:
        records = [_record("PA-3", self_outcomes_v2=[1] * 16, author_outcomes=[0] * 16)]
        records.append(
            _record("EX-1", self_outcomes_v2=[1] * 16, author_outcomes=[0] * 16)
        )
        records.append(
            _record("EX-2", self_outcomes_v2=[0] * 16, author_outcomes=[1] * 16)
        )
        for arm in core.EX_ARMS[2:]:
            records.append(
                _record(arm, self_outcomes_v2=[0] * 16, author_outcomes=[0] * 16)
            )
        res = posttest.d9_answer_overlap_sensitivity(
            records,
            equiv_fn=lambda a, b: a.strip() == b.strip(),
            wnorm_fn=_fake_wnorm,
            draws=500,
        )
        self.assertEqual(res["self_variants_total"], 18)
        self.assertEqual(res["self_variants_dropped"], 9)
        self.assertEqual(res["author_problems_dropped"], 0)
        self.assertEqual(res["n_problems"], 1)
        self.assertAlmostEqual(res["delta_cross_no_overlap"]["mean"], -0.5, places=9)

    def test_d9_drops_author_overlap_problem(self) -> None:
        records = [_record("PA-3", self_outcomes_v2=[1] * 16, author_outcomes=[0] * 16)]
        for arm in core.EX_ARMS:
            records.append(
                _record(arm, self_outcomes_v2=[0] * 16, author_outcomes=[1] * 16)
            )
        for rec in records:
            rec["author"]["answer"] = "42"
        res = posttest.d9_answer_overlap_sensitivity(
            records,
            equiv_fn=lambda a, b: a.strip() == b.strip(),
            wnorm_fn=_fake_wnorm,
            draws=500,
        )
        self.assertEqual(res["author_problems_dropped"], 9)
        self.assertEqual(res["n_problems"], 0)
        self.assertIsNone(res["delta_cross_no_overlap"]["mean"])

    def test_posttest_tech_failure_summary(self) -> None:
        out = posttest.posttest_tech_failure_summary(
            [
                {"student_calls": 100, "student_failed": 1, "grader_tech_failed": 0},
                {"student_calls": 100, "student_failed": 0, "grader_tech_failed": 1},
            ]
        )
        self.assertEqual(out["student_calls"], 200)
        self.assertEqual(out["failures"], 2)
        self.assertAlmostEqual(out["tech_fail_rate"], 0.01, places=9)
        self.assertFalse(out["stop_tech_failure"])
        out = posttest.posttest_tech_failure_summary(
            [{"student_calls": 100, "student_failed": 2, "grader_tech_failed": 0}]
        )
        self.assertTrue(out["stop_tech_failure"])


class TestGuards(unittest.TestCase):
    def test_test_set_paths_rejected(self) -> None:
        for p in (
            "/data/x/author494/val.parquet",
            "/data/runs/t021_bundle/records.jsonl",
            "/data/runs/t049_test/x.jsonl",
            "/data/runs/t049_sw/x.jsonl",
            "/data/runs/t056_test500/x.jsonl",
            "/data/x/test500/y",
            "/data/x/test_set/y",
            "/data/x/testset/y",
        ):
            with self.assertRaises(RuntimeError):
                core.assert_not_test_set_path(p)

    def test_dev_paths_allowed(self) -> None:
        core.assert_paths_safe(
            [
                "/data/users/x/runs/t042_smoke_run2/selfsolve/ref_solutions.jsonl",
                "/data/users/x/data/t026/val.parquet",
                "/data/users/x/runs/t063_example_homework_v1/explanations.jsonl",
            ]
        )

    def test_summary_payload_is_text_free(self) -> None:
        payload = {
            "n_problems": 89,
            "ids": ["train:1", "train:2"],
            "arms": list(core.ARMS),
            "delta_cross": {"mean": -0.031, "ci_lo": -0.08, "ci_hi": 0.02},
            "stop_lines": {"tech": False},
        }
        core.assert_no_text_leak(payload)
        core.assert_no_text_leak(payload, allow_labels=["Go", "No-Go"])
        with self.assertRaises(AssertionError):
            core.assert_no_text_leak({**payload, "note": "the student answered 42"})

    def test_leak_error_never_echoes_the_text(self) -> None:
        with self.assertRaises(AssertionError) as ctx:
            core.assert_no_text_leak(
                {"field": f"prefix {VARIANT_SENTINEL} suffix"},
                forbidden_texts=[VARIANT_SENTINEL],
            )
        self.assertNotIn(VARIANT_SENTINEL, str(ctx.exception))

    def test_unsupported_type_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            core.assert_no_text_leak({"path": Path("/tmp/x")})


class TestCounts(unittest.TestCase):
    def test_summarize_lines(self) -> None:
        problems = [
            {"source_id": "a", "variants": [1, 2]},
            {"source_id": "b", "variants": [1]},
            {"source_id": "c", "variants": []},
            {"source_id": "d", "variants": [1, 2, 3]},
            {"source_id": "e", "variants": [1]},
        ]
        res = counts.summarize_lines(
            problems=problems,
            ref_sids=["a", "b", "c", "d"],
            author_lookup={"a": {}, "b": {}, "c": {}},
        )
        self.assertEqual(res["val_rows_loaded"], 5)
        self.assertEqual(res["ref_solution_problems"], 4)
        self.assertEqual(res["dev_problems_with_ref_solution"], 4)
        self.assertEqual(res["self_built_problems_with_variants"], 3)
        self.assertEqual(res["self_built_variants_total"], 6)
        self.assertEqual(
            res["self_built_variants_per_problem_hist"], {"0": 1, "1": 1, "2": 1, "3": 1}
        )
        self.assertEqual(res["self_built_variants_per_problem_min"], 1)
        self.assertEqual(res["self_built_variants_per_problem_max"], 3)
        self.assertEqual(res["author_problems_with_variant"], 3)
        self.assertEqual(res["both_lines_problems"], 2)
        self.assertEqual(res["self_built_only_problems"], 1)
        self.assertEqual(res["author_only_problems"], 1)
        self.assertEqual(res["problems_without_any_variant"], 0)
        core.assert_no_text_leak(res)


if __name__ == "__main__":
    unittest.main()
