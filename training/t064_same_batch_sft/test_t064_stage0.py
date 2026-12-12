"""T-064 stage-0 synthetic unit tests (cu04, stdlib only, no model calls).

Covers the card's stage-0 list: EX-pickA / EX-pickS identical to the T-063
compare script's picks, the dialogue arm built by T-053's own function
(byte-checked against the locked T-053 source), the note arms identical to
T-063's construction, ``t064|`` seeds disjoint from T-063, the shared author
``p_pre``, the two-line main judge against a hand-computed table, the smoke
grid and the zero-text-leak sentinel.
"""
from __future__ import annotations

import ast
import asyncio
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
T053_ENV = "T064_T053_CODE_ROOT"
_T053_ROOT = os.environ.get(T053_ENV)
if _T053_ROOT and _T053_ROOT not in sys.path:
    sys.path.insert(0, _T053_ROOT)
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.t064_same_batch_sft import t064_core as core  # noqa: E402
from training.t064_same_batch_sft import t064_dialogue as dialogue  # noqa: E402
from training.t064_same_batch_sft import t064_posttest as posttest  # noqa: E402
from training.t064_same_batch_sft import t064_stats as stats  # noqa: E402

T053_SOURCE_REL = core.T053_BATCH_N_CLIENTS_REL


class _Stub:
    """Swallows any attribute access or call (only reached with a fake eduardo)."""

    def __getattr__(self, name: str) -> "_Stub":
        return _Stub()

    def __call__(self, *a: Any, **k: Any) -> "_Stub":
        return _Stub()


class _StubModule(types.ModuleType):
    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _Stub()


def _fake_eduardo() -> types.ModuleType:
    """Deterministic stand-in for the author package (cu04 has no openai)."""
    edu = _StubModule("eduardo")
    utils = _StubModule("eduardo.utils")
    metrics = _StubModule("eduardo.metrics")
    correctness = _StubModule("eduardo.metrics.correctness")
    judge_quality = _StubModule("eduardo.metrics.judge_quality")
    reward_fn = _StubModule("eduardo.reward_function")

    def _build_final_attempt_messages(
        transcript, system_problem, transfer_problem=None, omit_teacher_turns=True
    ):
        if not omit_teacher_turns:
            raise AssertionError("T-064 must never keep teacher turns")
        out = [{"role": "user", "content": "ORIGINAL::" + str(system_problem)}]
        out.extend(
            {"role": str(m["role"]), "content": str(m["content"])} for m in transcript
        )
        out.append({"role": "user", "content": "SOLVE::" + str(transfer_problem)})
        return out

    async def _sample_once(*a, **k):  # pragma: no cover - never called here
        return ""

    async def call_openai_with_retries(fn, client, model, msgs, temp, max_tokens, **kw):
        return await fn(client, model, msgs, temp, max_tokens, seed=kw.get("seed"))

    correctness._build_final_attempt_messages = _build_final_attempt_messages
    correctness._sample_once = _sample_once
    utils.call_openai_with_retries = call_openai_with_retries
    utils.strip_teacher_controls = lambda text, *a, **k: str(text)
    utils.grade_math_answer = lambda *a, **k: (False, [])
    utils.load_prompt = lambda *a, **k: ""
    metrics.correctness = correctness
    metrics.judge_quality = judge_quality
    edu.utils = utils
    edu.metrics = metrics
    edu.reward_function = reward_fn
    sys.modules["eduardo"] = edu
    sys.modules["eduardo.utils"] = utils
    sys.modules["eduardo.metrics"] = metrics
    sys.modules["eduardo.metrics.correctness"] = correctness
    sys.modules["eduardo.metrics.judge_quality"] = judge_quality
    sys.modules["eduardo.reward_function"] = reward_fn
    return edu


def _t053_root() -> Optional[Path]:
    root = os.environ.get(T053_ENV)
    return Path(root) if root else None


def _install_t053() -> types.ModuleType:
    """Import the real T-053 batch_n_clients with the author package faked."""
    root = _t053_root()
    if root is None:
        raise RuntimeError(
            f"{T053_ENV} is not set; point it at the extracted T-053 kit v5 root"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    _fake_eduardo()
    import importlib

    return importlib.import_module("training.cs_bsp_t052.batch_n_clients")


def _score_recipe(rec: Mapping[str, Any]) -> list:
    """Synthetic T-063 score rows keyed by (sid, arm) into a fixed matrix."""
    table = _T063_MATRIX[(str(rec["sid"]), str(rec["arm"]))]
    return [
        {"line": "self_built", "arm": str(rec["arm"]), "sid": str(rec["sid"]), "full": table["self"]},
        {"line": "author", "arm": str(rec["arm"]), "sid": str(rec["sid"]), "full": table["author"]},
    ]


# sid -> arm -> (self, author); EX-2 wins the author line, EX-3 the self line.
_T063_MATRIX = {
    ("P1", "EX-1"): {"self": 0.20, "author": 0.10},
    ("P1", "EX-2"): {"self": 0.30, "author": 0.50},
    ("P1", "EX-3"): {"self": 0.60, "author": 0.30},
    ("P1", "PA-3"): {"self": 0.90, "author": 0.90},
    ("P2", "EX-1"): {"self": 0.40, "author": 0.40},
    ("P2", "EX-2"): {"self": 0.40, "author": 0.40},
    ("P2", "PA-3"): {"self": 0.50, "author": 0.50},
}


def _t063_records() -> list:
    recs = []
    for (sid, arm) in _T063_MATRIX:
        recs.append(
            {
                "sid": sid,
                "arm": arm,
                "source_answer": "0",
                "self_variants": [],
                "self_outcomes": [],
                "author": {"answer": "0", "p_pre": 0.25, "outcomes": []},
            }
        )
    return recs


def _t053_rows(n_problems: int = 2, dialogues: int = 4) -> list:
    rows = []
    for arm in core.DIALOGUE_ARMS:
        for i in range(n_problems):
            for d in range(dialogues):
                rows.append(
                    {
                        "arm_id": arm,
                        "source_id": f"P{i + 1}",
                        "dialogue_idx": d,
                        "messages": [
                            {"role": "user", "content": f"opening {d}"},
                            {"role": "assistant", "content": "<think>t</think>teach"},
                            {"role": "user", "content": f"work {d}"},
                        ],
                    }
                )
    rows.append(
        {"arm_id": "C7_edu27b", "source_id": "P1", "dialogue_idx": 0,
         "messages": [{"role": "user", "content": "ignored"}]}
    )
    return rows


def _ctx(problems: Sequence[str] = ("P1", "P2")) -> dict:
    exp = {
        "P1": {"EX-1": "exp one P1", "EX-2": "exp two P1", "EX-3": "exp three P1"},
        "P2": {"EX-1": "exp one P2", "EX-2": "exp two P2"},
    }
    dialogues = core.load_t053_dialogues(_t053_rows())
    return {
        "sids": list(problems),
        "problems": {
            sid: {"problem": f"src {sid}", "answer": "0"} for sid in problems
        },
        "ref_solutions": {sid: f"ref {sid}" for sid in problems},
        "rejudge": [{"source_id": sid, "explanations": exp[sid]} for sid in problems],
        "t063_posttest_records": _t063_records(),
        "dialogues": dialogues,
        "author_lookup": {},
    }


# ── seeds ───────────────────────────────────────────────────────────────────


class TestSeeds(unittest.TestCase):
    def test_key_layout(self) -> None:
        import hashlib

        want_key = "t064|self_built|EX-1|P1|d2|v1|3"
        digest = hashlib.sha256(want_key.encode("utf-8")).digest()
        want = int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)
        got = core.posttest_seed(
            line="self_built", arm="EX-1", source_id="P1",
            dialogue_idx=2, variant_id="v1", attempt_idx=3,
        )
        self.assertEqual(got, want)

    def test_dialogue_index_changes_the_seed(self) -> None:
        vals = {
            core.posttest_seed(
                line="author", arm="CS-BSP-27B-SFT", source_id="P1",
                dialogue_idx=d, variant_id="v1", attempt_idx=0,
            )
            for d in range(4)
        }
        self.assertEqual(len(vals), 4)

    def test_line_and_arm_change_the_seed(self) -> None:
        a = core.posttest_seed(line="self_built", arm="PA-3", source_id="P1",
                               dialogue_idx=0, variant_id="v1", attempt_idx=0)
        b = core.posttest_seed(line="author", arm="PA-3", source_id="P1",
                               dialogue_idx=0, variant_id="v1", attempt_idx=0)
        c = core.posttest_seed(line="self_built", arm="PA-0", source_id="P1",
                               dialogue_idx=0, variant_id="v1", attempt_idx=0)
        self.assertEqual(len({a, b, c}), 3)

    def test_deterministic(self) -> None:
        kwargs = dict(line="author", arm="C3_think", source_id="P9",
                      dialogue_idx=1, variant_id="v2", attempt_idx=7)
        self.assertEqual(core.posttest_seed(**kwargs), core.posttest_seed(**kwargs))

    def test_disjoint_from_t063(self) -> None:
        n = core.assert_seeds_disjoint_from_t063(source_ids=["P1", "P2", "P3"])
        self.assertEqual(n, 3 * 2 * len(core.ARMS))

    def test_overlap_detected(self) -> None:
        with self.assertRaises(AssertionError):
            core.assert_seed_sets_disjoint([1, 2, 3], [3, 4])


# ── picks ───────────────────────────────────────────────────────────────────


class TestPicks(unittest.TestCase):
    def setUp(self) -> None:
        self.scores = core.load_t063_line_scores(
            _t063_records(), score_fn=_score_recipe
        )
        self.picks = core.compute_picks(self.scores)

    def test_pick_matches_t063_cross_pick_values(self) -> None:
        from training.t063_example_homework.t063_sft_compare import cross_pick

        ex_arms = ("EX-1", "EX-2", "EX-3")
        other = {
            sid: {a: (per.get(a) or {}).get("author") for a in ex_arms}
            for sid, per in self.scores.items()
        }
        own = {
            sid: {a: (per.get(a) or {}).get("self") for a in ex_arms}
            for sid, per in self.scores.items()
        }
        pick_a_values = cross_pick(other, own, ex_arms)
        pick_s_values = cross_pick(own, other, ex_arms)
        for sid in self.scores:
            arm_a = self.picks[sid]["author_pick"]
            arm_s = self.picks[sid]["self_pick"]
            self.assertAlmostEqual(
                pick_a_values[sid], self.scores[sid][arm_a]["self"]
            )
            self.assertAlmostEqual(
                pick_s_values[sid], self.scores[sid][arm_s]["author"]
            )

    def test_expected_arms(self) -> None:
        self.assertEqual(self.picks["P1"]["author_pick"], "EX-2")
        self.assertEqual(self.picks["P1"]["self_pick"], "EX-3")

    def test_tie_goes_to_lowest_index(self) -> None:
        self.assertEqual(self.picks["P2"]["author_pick"], "EX-1")
        self.assertEqual(self.picks["P2"]["self_pick"], "EX-1")

    def test_pick_ignores_missing_arms(self) -> None:
        scores = {
            "P1": {
                "EX-1": {"author": None, "self": None},
                "EX-2": {"author": None, "self": 0.4},
                "PA-3": {"author": 0.9, "self": 0.9},
            }
        }
        picks = core.compute_picks(scores, ex_arms=("EX-1", "EX-2"))
        self.assertIsNone(picks["P1"]["author_pick"])
        self.assertEqual(picks["P1"]["self_pick"], "EX-2")

    def test_same_pick_count(self) -> None:
        picks = {
            "P1": {"author_pick": "EX-2", "self_pick": "EX-3"},
            "P2": {"author_pick": "EX-1", "self_pick": "EX-1"},
            "P3": {"author_pick": None, "self_pick": "EX-1"},
        }
        self.assertEqual(core.same_pick_problems(picks), 1)


# ── T-053 dialogue transcripts ──────────────────────────────────────────────


class TestDialogueLoader(unittest.TestCase):
    def test_four_dialogues_per_problem(self) -> None:
        got = core.load_t053_dialogues(_t053_rows())
        self.assertEqual(set(got), set(core.DIALOGUE_ARMS))
        for arm in core.DIALOGUE_ARMS:
            self.assertEqual(sorted(got[arm]), ["P1", "P2"])
            for sid in got[arm]:
                self.assertEqual([d["dialogue_idx"] for d in got[arm][sid]], [0, 1, 2, 3])

    def test_messages_preserved(self) -> None:
        got = core.load_t053_dialogues(_t053_rows())
        msgs = got[core.SFT_ARM]["P1"][2]["messages"]
        self.assertEqual(msgs[0]["content"], "opening 2")
        self.assertEqual(msgs[1]["content"], "<think>t</think>teach")

    def test_other_arms_ignored(self) -> None:
        got = core.load_t053_dialogues(_t053_rows())
        self.assertEqual(got[core.SFT_ARM]["P1"][0]["messages"][0]["content"], "opening 0")

    def test_empty_messages_rejected(self) -> None:
        rows = [{"arm_id": core.SFT_ARM, "source_id": "P1", "dialogue_idx": 0, "messages": []}]
        with self.assertRaises(core.DialogueLayoutError):
            core.load_t053_dialogues(rows)

    def test_missing_messages_rejected(self) -> None:
        rows = [{"arm_id": core.SFT_ARM, "source_id": "P1", "dialogue_idx": 0}]
        with self.assertRaises(core.DialogueLayoutError):
            core.load_t053_dialogues(rows)

    def test_duplicate_index_rejected(self) -> None:
        rows = [
            {"arm_id": core.SFT_ARM, "source_id": "P1", "dialogue_idx": 0,
             "messages": [{"role": "user", "content": "x"}]}
        ] * 2
        with self.assertRaises(core.DialogueLayoutError):
            core.load_t053_dialogues(rows)

    def test_three_dialogues_rejected(self) -> None:
        with self.assertRaises(core.DialogueLayoutError):
            core.load_t053_dialogues(_t053_rows(dialogues=3))

    def test_counts(self) -> None:
        got = core.dialogue_counts(core.load_t053_dialogues(_t053_rows()))
        self.assertEqual(got[core.SFT_ARM]["problems"], 2)
        self.assertEqual(got[core.SFT_ARM]["dialogues_total"], 8)
        self.assertEqual(got[core.SFT_ARM]["problems_not_4"], 0)


# ── shared author p_pre ─────────────────────────────────────────────────────


class TestSharedPPRE(unittest.TestCase):
    def _records(self, a: float, b: float) -> list:
        return [
            {"sid": "P1", "arm": "PA-0", "author": {"p_pre": a}},
            {"sid": "P1", "arm": "CS-BSP-27B-SFT", "author": {"p_pre": b}},
        ]

    def test_shared_passes(self) -> None:
        self.assertEqual(core.assert_shared_author_p_pre(self._records(0.25, 0.25)), 1)

    def test_different_p_pre_raises(self) -> None:
        with self.assertRaises(AssertionError):
            core.assert_shared_author_p_pre(self._records(0.25, 0.30))

    def test_records_without_author_skipped(self) -> None:
        recs = self._records(0.25, 0.25) + [{"sid": "P2", "arm": "PA-0", "author": None}]
        self.assertEqual(core.assert_shared_author_p_pre(recs), 1)


# ── input pins ──────────────────────────────────────────────────────────────


class TestInputPins(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.paths = {}
        self.pins = {}
        for i, key in enumerate(core.INPUT_KEYS):
            p = self.dir / f"{key}.bin"
            p.write_bytes(f"data-{key}".encode("utf-8"))
            self.paths[key] = p
            self.pins[key] = core.file_sha256(p)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_matching_pins_pass(self) -> None:
        got = core.verify_input_hashes(self.paths, expected=self.pins)
        self.assertEqual(set(got), set(core.INPUT_KEYS))

    def test_missing_pin_stops(self) -> None:
        self.pins["t053_sft"] = None
        with self.assertRaises(core.InputPinMissing):
            core.verify_input_hashes(self.paths, expected=self.pins)

    def test_mismatch_stops(self) -> None:
        self.pins["t063_posttest"] = "0" * 64
        with self.assertRaises(core.InputHashMismatch):
            core.verify_input_hashes(self.paths, expected=self.pins)

    def test_every_input_pin_is_filled(self) -> None:
        for key in core.INPUT_KEYS:
            pin = core.EXPECTED_INPUT_SHA256.get(key)
            self.assertIsNotNone(pin, key)
            self.assertEqual(len(str(pin)), 64, key)

    def test_known_pins_are_written_down(self) -> None:
        self.assertEqual(
            core.EXPECTED_INPUT_SHA256["val_parquet"],
            "9a6808eacdf3facfdeb39566dce26f13f6b46c8b9c332e1fd2853709f398355f",
        )
        self.assertEqual(
            core.EXPECTED_INPUT_SHA256["ref_solutions"],
            "2816082b0eb4136b5716c2d217e46e7aeedf84a90900ea25e07636ad08a35279",
        )


# ── dialogue arm = T-053 construction ───────────────────────────────────────


class TestDialogueArm(unittest.TestCase):
    def setUp(self) -> None:
        self.t053 = _install_t053()

    def _messages(self) -> list:
        return [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "opening problem"},
            {"role": "assistant", "content": "<think>hidden</think>visible teaching"},
            {"role": "user", "content": "student attempt"},
        ]

    def test_t053_source_locked(self) -> None:
        root = _t053_root()
        sha = dialogue.assert_t053_builder_locked(root)
        self.assertEqual(sha, core.T053_BATCH_N_CLIENTS_SHA256)

    def test_kit_v5_sha_pinned(self) -> None:
        self.assertEqual(
            core.T053_KIT_V5_SHA256,
            "5b30d5c4e59c415f8d130be4277ca616f60c1e22eaf8ae46d7ba4b7624bf5aa9",
        )

    def test_builder_delegates_without_rewriting(self) -> None:
        tree = ast.parse((HERE / "t064_dialogue.py").read_text(encoding="utf-8"))
        calls = [
            c
            for c in ast.walk(tree)
            if isinstance(c, ast.Call)
            and isinstance(c.func, ast.Attribute)
            and c.func.attr == "_build_final_attempt_messages"
        ]
        self.assertEqual(calls, [])
        attrs = {
            c.func.attr
            for c in ast.walk(tree)
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
        }
        self.assertIn("build_posttest_messages_omit_teacher", attrs)

    def test_matches_t053_reference_bytewise(self) -> None:
        reference = self.t053.build_posttest_messages_omit_teacher(
            self._messages(), "TRANSFER", original_problem="ORIGINAL"
        )
        got = dialogue.build_dialogue_messages(
            self._messages(), "TRANSFER", original_problem="ORIGINAL"
        )
        self.assertEqual(got, reference)

    def test_no_thinking_reaches_the_student(self) -> None:
        got = dialogue.build_dialogue_messages(
            self._messages(), "TRANSFER", original_problem="ORIGINAL"
        )
        joined = "\n".join(m["content"] for m in got)
        self.assertNotIn("<think>", joined)
        self.assertIn("visible teaching", joined)

    def test_messages_are_not_mutated(self) -> None:
        msgs = self._messages()
        before = json.dumps(msgs, sort_keys=True)
        dialogue.build_dialogue_messages(msgs, "T", original_problem="O")
        self.assertEqual(json.dumps(msgs, sort_keys=True), before)

    def test_visible_turns_and_lengths(self) -> None:
        turns = dialogue.visible_dialogue_turns(self._messages())
        self.assertTrue(all(m["role"] in ("user", "assistant") for m in turns))
        n = dialogue.count_dialogue_visible_tokens(self._messages(), lambda s: len(s))
        self.assertEqual(n, sum(len(m["content"]) for m in turns))


# ── note arms = T-063 construction ──────────────────────────────────────────


class TestNoteArms(unittest.TestCase):
    def setUp(self) -> None:
        _fake_eduardo()

    def test_ex_note_equals_t063_student_context_path(self) -> None:
        from training.t063_example_homework import t063_core as t063_core

        note = "Step 1 ... \\boxed{42}"
        got = posttest.note_final_messages(
            "EX-pickA", source_problem="src", note=note, transfer_problem="transfer"
        )
        _, transcript = t063_core.build_student_context(
            "EX-1", source_problem="src", note=note
        )
        self.assertIn(transcript[0], got)
        self.assertEqual(got[0]["content"], "ORIGINAL::src")
        self.assertEqual(got[-1]["content"], "SOLVE::transfer")

    def test_pa0_has_no_note_turn(self) -> None:
        got = posttest.note_final_messages(
            "PA-0", source_problem="src", note=None, transfer_problem="transfer"
        )
        self.assertEqual(got[0]["content"], "ORIGINAL::src")
        self.assertEqual(got[-1]["content"], "SOLVE::transfer")
        self.assertFalse(any("Reference Solution:" in m["content"] for m in got))

    def test_pa3_uses_reference_wrapper(self) -> None:
        got = posttest.note_final_messages(
            "PA-3", source_problem="src", note="ref body", transfer_problem="transfer"
        )
        self.assertTrue(
            any(m["content"].endswith("Reference Solution:\nref body") for m in got)
        )

    def test_dialogue_dispatch_requires_messages(self) -> None:
        with self.assertRaises(ValueError):
            posttest.final_messages_fn(
                core.SFT_ARM, source_problem="s", note=None, dialogue_messages=None
            )


class _FakeStudentClient:
    def __init__(self, content: str = "student answer") -> None:
        self.calls: list = []
        self.content = content
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


class _FakeGrader:
    async def grade(self, problem: str, answer: str, text: str) -> Any:
        return SimpleNamespace(
            correct=True, llm_called=False, is_unknown=False, technical_failure=False
        )


class TestPosttestRunner(unittest.TestCase):
    def setUp(self) -> None:
        _install_t053()

    def _variants(self) -> list:
        from training.routeA2_train.stage2_dev_sim import SimpleVariant

        return [
            SimpleVariant(
                variant_id="v1", problem="hw1", answer="1", p_pre=0.25,
                n_correct_hybrid=4, b=0.1,
            )
        ]

    def test_note_runner_matches_t063_messages(self) -> None:
        from training.t063_example_homework import t063_posttest

        note = "explain \\boxed{1}"
        client_a = _FakeStudentClient()
        asyncio.run(
            t063_posttest.run_posttest_seeded(
                transcript=[
                    {"role": "user", "content": "Original Problem:\nsrc\n\nReference Solution:\n" + note}
                ],
                problem="src",
                variants=self._variants(),
                student_client=client_a,
                student_model="student",
                grader=_FakeGrader(),
                line="self_built",
                arm="EX-1",
                source_id="P1",
                total_attempts=2,
            )
        )
        client_b = _FakeStudentClient()
        asyncio.run(
            posttest.run_context_seeded(
                final_messages=posttest.final_messages_fn(
                    "EX-pickS", source_problem="src", note=note, dialogue_messages=None
                ),
                variants=self._variants(),
                student_client=client_b,
                student_model="student",
                grader=_FakeGrader(),
                line="self_built",
                arm="EX-pickS",
                source_id="P1",
                dialogue_idx=0,
                total_attempts=2,
            )
        )
        self.assertEqual(client_a.calls[0]["messages"], client_b.calls[0]["messages"])

    def test_runner_uses_t064_seeds_with_dialogue_index(self) -> None:
        client = _FakeStudentClient()
        asyncio.run(
            posttest.run_context_seeded(
                final_messages=posttest.final_messages_fn(
                    core.SFT_ARM, source_problem="s", note=None,
                    dialogue_messages=[{"role": "user", "content": "x"}],
                ),
                variants=self._variants(),
                student_client=client,
                student_model="student",
                grader=_FakeGrader(),
                line="author",
                arm=core.SFT_ARM,
                source_id="P1",
                dialogue_idx=3,
                total_attempts=2,
            )
        )
        seeds = [c["seed"] for c in client.calls]
        want = [
            core.posttest_seed(
                line="author", arm=core.SFT_ARM, source_id="P1",
                dialogue_idx=3, variant_id="v1", attempt_idx=i,
            )
            for i in range(2)
        ]
        self.assertEqual(seeds, want)


# ── records, aggregation, hand-computed main judge ─────────────────────────


def _context_row(sid: str, arm: str, d_idx: int, self_full: float, author_full: float,
                 tokens: int = 100, picked: Optional[str] = None, p_pre: float = 0.25) -> dict:
    return {
        "sid": sid,
        "arm": arm,
        "dialogue_idx": d_idx,
        "picked_arm": picked,
        "source_answer": "0",
        "visible_tokens": tokens,
        "self_variants": [],
        "self_outcomes": [],
        "author": {"answer": "0", "p_pre": p_pre, "outcomes": []},
        "_self": self_full,
        "_author": author_full,
        "tech": {"student_calls": 16, "student_failed": 0, "grader_tech_failed": 0},
    }


def _fake_context_scores(rec: Mapping[str, Any], **kwargs: Any) -> list:
    return [
        {"line": "self_built", "arm": rec["arm"], "sid": rec["sid"], "full": rec["_self"]},
        {"line": "author", "arm": rec["arm"], "sid": rec["sid"], "full": rec["_author"]},
    ]


_HAND_ROWS = [
    # P1: pickA.self 0.50, pickS.author 0.45, SFT 0.30/0.25 -> d = 0.20
    _context_row("P1", core.PICK_A_ARM, 0, 0.50, 0.10, picked="EX-2"),
    _context_row("P1", core.PICK_S_ARM, 0, 0.10, 0.45, picked="EX-3"),
    _context_row("P1", core.SFT_ARM, 0, 0.30, 0.25),
    _context_row("P1", core.SFT_ARM, 1, 0.30, 0.25),
    _context_row("P1", core.SFT_ARM, 2, 0.30, 0.25),
    _context_row("P1", core.SFT_ARM, 3, 0.30, 0.25),
    _context_row("P1", core.PA3_ARM, 0, 0.55, 0.55),
    _context_row("P1", core.PA0_ARM, 0, 0.10, 0.05),
    _context_row("P1", core.C3_ARM, 0, 0.20, 0.15),
    # P2: pickA.self 0.20, pickS.author 0.10, SFT 0.25/0.25 -> d = -0.10
    _context_row("P2", core.PICK_A_ARM, 0, 0.20, 0.00, picked="EX-1"),
    _context_row("P2", core.PICK_S_ARM, 0, 0.00, 0.10, picked="EX-1"),
    _context_row("P2", core.SFT_ARM, 0, 0.25, 0.25),
    _context_row("P2", core.PA3_ARM, 0, 0.60, 0.60),
    _context_row("P2", core.PA0_ARM, 0, 0.15, 0.10),
    _context_row("P2", core.C3_ARM, 0, 0.10, 0.05),
]


class TestAggregationAndJudge(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = stats.context_scores(_HAND_ROWS, score_fn=_fake_context_scores)
        self.scores = stats.aggregate_arm_scores(self.rows)

    def test_dialogue_arm_averaged_over_four(self) -> None:
        self.assertEqual(self.scores["P1"][core.SFT_ARM]["contexts"], 4)
        self.assertAlmostEqual(self.scores["P1"][core.SFT_ARM]["self_built"], 0.30)
        self.assertEqual(self.scores["P2"][core.SFT_ARM]["contexts"], 1)

    def test_record_counts(self) -> None:
        counts = stats.record_counts_by_arm(_HAND_ROWS)
        self.assertEqual(counts[core.SFT_ARM]["rows"], 5)
        self.assertEqual(counts[core.SFT_ARM]["problems_with_other_row_count"], 1)
        self.assertEqual(counts[core.PA3_ARM]["rows"], 2)

    def test_main_judge_hand_value(self) -> None:
        res = stats.delta_sft(self.scores, draws=2000, seed=42)
        self.assertEqual(res["n_problems"], 2)
        self.assertAlmostEqual(res["mean"], 0.05)
        self.assertLessEqual(res["ci_lo"], res["mean"])
        self.assertGreaterEqual(res["ci_hi"], res["mean"])

    def test_main_judge_matches_formula(self) -> None:
        v = {"P1": 0.5 * ((0.50 - 0.30) + (0.45 - 0.25)),
             "P2": 0.5 * ((0.20 - 0.25) + (0.10 - 0.25))}
        expected = sum(v.values()) / len(v)
        res = stats.delta_sft(self.scores, draws=2000, seed=42)
        self.assertAlmostEqual(res["mean"], expected)

    def test_problem_missing_an_arm_is_dropped(self) -> None:
        scores = dict(self.scores)
        scores["P3"] = {core.PICK_A_ARM: {"self_built": 1.0}, core.SFT_ARM: {"self_built": 0.0}}
        res = stats.delta_sft(scores, draws=50, seed=1)
        self.assertEqual(res["n_problems"], 2)

    def test_positive_control_pass_and_fail(self) -> None:
        passed = stats.positive_control(self.scores, draws=200, seed=1)
        self.assertTrue(passed["passed"])
        low = {sid: dict(per) for sid, per in self.scores.items()}
        low["P1"][core.PA3_ARM] = {"self_built": 0.15, "author": 0.55, "contexts": 1}
        low["P2"][core.PA3_ARM] = {"self_built": 0.25, "author": 0.60, "contexts": 1}
        failed = stats.positive_control(low, draws=200, seed=1)
        self.assertFalse(failed["passed"])

    def test_read_rule(self) -> None:
        go = {"mean": 0.05, "ci_lo": 0.01}
        cond = {"mean": 0.05, "ci_lo": -0.01}
        nogo = {"mean": -0.02, "ci_lo": -0.05}
        empty = {"mean": None, "ci_lo": None}
        self.assertEqual(core.read_delta_sft(go, positive_control_passed=True), "go")
        self.assertEqual(core.read_delta_sft(cond, positive_control_passed=True), "conditional")
        self.assertEqual(core.read_delta_sft(nogo, positive_control_passed=True), "no_go")
        self.assertEqual(core.read_delta_sft(empty, positive_control_passed=True),
                         "not_read_no_valid_problems")
        self.assertEqual(core.read_delta_sft(go, positive_control_passed=False),
                         "not_read_positive_control_failed")

    def test_descriptives_keys(self) -> None:
        desc = stats.descriptives(self.scores, draws=200, seed=1)
        for line in core.LINES:
            for key in ("pick_minus_sft", "ex1_minus_sft", "pick_minus_c3", "sft_minus_c3"):
                self.assertIn(key, desc["per_line"][line])
        self.assertIn("cross_batch_drift_vs_t063", desc)
        self.assertAlmostEqual(
            desc["per_line"]["self_built"]["sft_minus_c3"]["mean"], 0.125
        )

    def test_context_lengths(self) -> None:
        rep = stats.context_length_report(self.rows)
        self.assertGreater(rep["picked_explanations"]["n"], 0)
        self.assertEqual(rep["sft_dialogues"]["n"], 5)

    def test_summary_is_leak_clean(self) -> None:
        summary = stats.build_summary(
            records=_HAND_ROWS,
            n_problems_expected=2,
            input_sha256={"val_parquet": "a" * 64},
            draws=200,
            score_fn=_fake_context_scores,
        )
        core.assert_no_text_leak(summary)
        self.assertEqual(summary["same_pick_problems"], 1)
        self.assertEqual(summary["record_counts"][core.SFT_ARM]["rows"], 5)


# ── records & tech accounting ───────────────────────────────────────────────


class TestRecords(unittest.TestCase):
    def test_record_shape_and_p_pre(self) -> None:
        rec = posttest.make_record(
            sid="P1",
            arm=core.SFT_ARM,
            dialogue_idx=2,
            source_answer="0",
            picked_arm=None,
            visible_tokens=123,
            self_variants=[],
            self_res={"per_variant_outcomes": [[]], "student_calls": 16,
                      "student_failed": 1, "grader_tech_failed": 2},
            auth_entry={"transfer_answer": "1", "pre_solve_rate_transfer_problem": 0.25},
            auth_res={"per_variant_outcomes": [[1, 0]], "student_calls": 16,
                      "student_failed": 0, "grader_tech_failed": 1},
        )
        self.assertEqual(rec["dialogue_idx"], 2)
        self.assertEqual(rec["author"]["p_pre"], 0.25)
        self.assertEqual(rec["tech"]["student_calls"], 32)
        self.assertEqual(rec["tech"]["student_failed"], 1)
        self.assertEqual(rec["tech"]["grader_tech_failed"], 3)
        core.assert_no_text_leak(
            {"sid": rec["sid"], "arm": rec["arm"], "tokens": rec["visible_tokens"]}
        )

    def test_tech_failure_rate(self) -> None:
        res = posttest.posttest_tech_failure_summary(
            [
                {"tech": {"student_calls": 100, "student_failed": 0, "grader_tech_failed": 2}},
            ]
        )
        self.assertAlmostEqual(res["tech_fail_rate"], 0.02)
        self.assertTrue(res["stop_tech_failure"])
        ok = posttest.posttest_tech_failure_summary(
            [{"tech": {"student_calls": 1000, "student_failed": 2, "grader_tech_failed": 1}}]
        )
        self.assertFalse(ok["stop_tech_failure"])


# ── guards ──────────────────────────────────────────────────────────────────


class TestGuards(unittest.TestCase):
    def test_test_set_paths_rejected(self) -> None:
        for bad in ("author494_eval", "t021_bundle", "t049_test_sw_v1", "testset"):
            with self.assertRaises(RuntimeError):
                core.assert_not_test_set_path(f"/x/{bad}/file.jsonl")
        core.assert_not_test_set_path("/x/t064_same_batch_sft_v1/records.jsonl")

    def test_no_text_leak(self) -> None:
        core.assert_no_text_leak({"status": "T064_STAGE1_DONE", "n": 94, "x": 0.25})
        with self.assertRaises(AssertionError):
            core.assert_no_text_leak({"note": "Solve 2+2 and explain why."})


# ── pre-release CPU checks ──────────────────────────────────────────────────


class TestDialogueFallbackScan(unittest.TestCase):
    def _inputs(self) -> dict:
        problems = {
            "P1": {"problem": "src P1", "variants": [{"problem": "hw1"}, {"problem": "hw2"}]}
        }
        return {
            "problems": problems,
            "sids": ["P1"],
            "dialogues": _ctx()["dialogues"],
            "author_lookup": {"P1": {"transfer_problem": "auth P1"}},
        }

    def test_denominator_counts_variants_and_author(self) -> None:
        from training.t064_same_batch_sft import t064_checks as checks

        def same_t053(msgs, transfer, source_problem):
            return ["m", transfer, source_problem]

        def same_author(msgs, source_problem, transfer):
            return ["m", transfer, source_problem]

        res = checks.scan_dialogue_fallback(
            **self._inputs(), build_t053=same_t053, build_author=same_author
        )
        self.assertEqual(res["calls"], 2 * 4 * 3)
        self.assertEqual(res["dialogue_fallback_count"], 0)
        self.assertFalse(res["stop"])

    def test_divergent_builder_counts_every_context(self) -> None:
        from training.t064_same_batch_sft import t064_checks as checks

        def author(msgs, source_problem, transfer):
            return ["A", source_problem, transfer]

        def t053(msgs, transfer, source_problem):
            return ["fallback", transfer]

        res = checks.scan_dialogue_fallback(
            **self._inputs(), build_t053=t053, build_author=author
        )
        self.assertEqual(res["dialogue_fallback_count"], 24)
        self.assertEqual(res["dialogue_fallback_rate"], 1.0)
        self.assertTrue(res["stop"])

    def test_raising_builder_counts_as_fallback(self) -> None:
        from training.t064_same_batch_sft import t064_checks as checks

        def boom(*a, **k):
            raise RuntimeError("author template unavailable")

        res = checks.scan_dialogue_fallback(
            **self._inputs(), build_t053=boom, build_author=boom
        )
        self.assertEqual(res["dialogue_fallback_count"], 24)

    def test_below_limit_does_not_stop(self) -> None:
        from training.t064_same_batch_sft import t064_checks as checks

        problems = {
            f"P{i}": {
                "problem": f"src P{i}",
                "variants": [{"problem": "h1"}, {"problem": "h2"}],
            }
            for i in range(1, 6)
        }
        dialogues = core.load_t053_dialogues(_t053_rows(n_problems=5))
        lookup = {sid: {"transfer_problem": f"a{sid}"} for sid in problems}
        calls = {"n": 0}

        def flaky(msgs, transfer, source_problem):
            calls["n"] += 1
            return ["fallback"] if calls["n"] == 1 else ["m"]

        res = checks.scan_dialogue_fallback(
            problems=problems,
            sids=sorted(problems),
            dialogues=dialogues,
            author_lookup=lookup,
            build_t053=flaky,
            build_author=lambda *a: ["m"],
        )
        self.assertEqual(res["calls"], 120)
        self.assertEqual(res["dialogue_fallback_count"], 1)
        self.assertLess(res["dialogue_fallback_rate"], 0.01)
        self.assertFalse(res["stop"])

    def test_real_builders_agree_when_the_author_template_works(self) -> None:
        from training.t064_same_batch_sft import t064_checks as checks

        _install_t053()
        res = checks.scan_dialogue_fallback(**self._inputs())
        self.assertGreater(res["calls"], 0)
        self.assertEqual(res["dialogue_fallback_count"], 0)
        self.assertFalse(res["stop"])

    def test_no_dialogues_means_no_rate(self) -> None:
        from training.t064_same_batch_sft import t064_checks as checks

        res = checks.scan_dialogue_fallback(
            problems={}, sids=[], dialogues={}, author_lookup={}
        )
        self.assertEqual(res["calls"], 0)
        self.assertIsNone(res["dialogue_fallback_rate"])
        self.assertFalse(res["stop"])


class TestOldBatchRecompute(unittest.TestCase):
    def _scores(self) -> tuple:
        t063 = {"P1": {"EX-1": {"self": 0.4257, "author": 0.9}}}
        t053 = {
            core.SFT_ARM: {"P1": {"self": 0.2794, "author": 0.5, "p_pre": 0.25, "n": 4}},
            core.C3_ARM: {"P1": {"self": 0.1, "author": 0.2, "p_pre": 0.25, "n": 4}},
        }
        return t063, t053

    def test_receipt_values_match(self) -> None:
        from training.t064_same_batch_sft import t064_checks as checks

        t063, t053 = self._scores()
        res = checks.recompute_old_batch(t063, t053, ex_arms=("EX-1",))
        self.assertAlmostEqual(res["old_batch_cross_minus_sft"], 0.1463)
        self.assertAlmostEqual(res["old_batch_sft_self_mean"], 0.2794)
        self.assertTrue(res["old_batch_ok"])

    def test_four_decimal_mismatch_stops(self) -> None:
        from training.t064_same_batch_sft import t064_checks as checks

        t063, t053 = self._scores()
        t063["P1"]["EX-1"]["self"] = 0.4258  # +0.1464
        res = checks.recompute_old_batch(t063, t053, ex_arms=("EX-1",))
        self.assertFalse(res["old_batch_ok"])

    def test_sft_level_mismatch_stops(self) -> None:
        from training.t064_same_batch_sft import t064_checks as checks

        t063, t053 = self._scores()
        t053[core.SFT_ARM]["P1"]["self"] = 0.28
        t063["P1"]["EX-1"]["self"] = 0.4263  # keeps the diff at 0.1463
        res = checks.recompute_old_batch(t063, t053, ex_arms=("EX-1",))
        self.assertFalse(res["old_batch_ok"])

    def test_constants_are_the_t063_receipt(self) -> None:
        from training.t064_same_batch_sft import t064_checks as checks

        self.assertEqual(checks.OLD_BATCH_CROSS_MINUS_SFT, 0.1463)
        self.assertEqual(checks.OLD_BATCH_SFT_SELF_MEAN, 0.2794)


if __name__ == "__main__":
    unittest.main()
