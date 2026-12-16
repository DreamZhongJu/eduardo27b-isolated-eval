"""T-069 Stage 0 unit tests (pure stdlib + mocks, 0 GPU, runnable on cu04).

Covers:
1. Input sha256 pins, test-set path guards, zero-text-leak guard.
2. Clean explanation cutting at FIRST ``</think>``, T-063 validity re-judging,
   strict RAW/CLEAN pairing (no backfill), unified problem set (< 6 excluded,
   > 10 stop), residual/missing think-tag stop lines.
3. Byte-for-byte context identity: RAW/PA vs T-064, CLEAN vs T-064 with clean
   body, SFT dialogue vs T-053 original function (sha256-locked + AST check).
4. Hand-calculated statistics: same-batch cross-line pick (ties -> lowest index),
   EX-mean, EX-1, Delta_clean main judge + reading rule, independent T-065 gate
   (all boundaries + positive control gating), same-slot RAW - CLEAN (equal
   problem weights with unequal slot counts), RAW EX-pick - CLEAN EX-pick,
   RAW EX-pick - SFT-mean, CLEAN EX-pick - SFT-pick, drift vs T-064.
5. Seed disjointness (vs T-063 / T-064 / T-065, within-run uniqueness, two-line
   disjointness), variant non-overlap, and 16-attempt per-variant budget checks.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional

from training.t069_clean_explain import t069_checks as checks
from training.t069_clean_explain import t069_clean as clean_mod
from training.t069_clean_explain import t069_core as core
from training.t069_clean_explain import t069_dialogue as dialogue_mod
from training.t069_clean_explain import t069_posttest as posttest
from training.t069_clean_explain import t069_stats as stats


# ── helpers / stubs ──────────────────────────────────────────────────────────


def _stub_boxed_extract(text: str) -> str:
    matches = re.findall(r"\\boxed\{([^}]*)\}", str(text or ""))
    return matches[-1].strip() if matches else ""


def _stub_answer_check(pred: str, gold: str) -> tuple:
    ok = str(pred).strip() == str(gold).strip()
    return ok, ([] if ok else ["answer_mismatch"])


def _word_tok(text: str) -> int:
    return len(str(text or "").split())


def _stub_allocator(variants, total_attempts=16):
    n = len(variants)
    base, rem = divmod(int(total_attempts), n)
    return [base + (1 if i < rem else 0) for i in range(n)]


class _Stub:
    def __getattr__(self, name):
        return _Stub()

    def __call__(self, *a, **k):
        return _Stub()


class _StubModule(ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Stub()


def _install_fake_eduardo():
    """Install a deterministic stub for ``eduardo`` + ``openai`` (for cu04)."""
    names = (
        "eduardo",
        "eduardo.utils",
        "eduardo.metrics",
        "eduardo.metrics.correctness",
        "eduardo.metrics.judge_quality",
        "eduardo.reward_function",
        "openai",
    )
    saved = {name: sys.modules.get(name) for name in names}

    edu = _StubModule("eduardo")
    utils = _StubModule("eduardo.utils")
    met = _StubModule("eduardo.metrics")
    cor = _StubModule("eduardo.metrics.correctness")
    jq = _StubModule("eduardo.metrics.judge_quality")
    rfn = _StubModule("eduardo.reward_function")
    oai = _StubModule("openai")

    def _build_final_attempt_messages(
        transcript,
        problem,
        transfer_problem=None,
        omit_teacher_turns=False,
    ):
        if not omit_teacher_turns:
            raise AssertionError("T-069 must always set omit_teacher_turns=True")
        msgs = [{"role": "system", "content": f"SYS::{problem}"}]
        for turn in transcript:
            if omit_teacher_turns and turn.get("role") == "assistant":
                continue
            msgs.append({"role": turn["role"], "content": turn["content"]})
        msgs.append({"role": "user", "content": f"SOLVE::{transfer_problem}"})
        return msgs

    async def _sample_once(*a, **k):
        return ""

    async def call_openai_with_retries(fn, client, model, msgs, temp, max_tokens, **kw):
        return await fn(client, model, msgs, temp, max_tokens, seed=kw.get("seed"))

    cor._build_final_attempt_messages = _build_final_attempt_messages
    cor._sample_once = _sample_once
    utils.call_openai_with_retries = call_openai_with_retries
    utils.strip_teacher_controls = lambda text, *a, **k: str(text)
    utils.grade_math_answer = lambda *a, **k: (False, [])
    utils.load_prompt = lambda *a, **k: ""
    met.correctness = cor
    met.judge_quality = jq
    edu.utils = utils
    edu.metrics = met
    edu.reward_function = rfn

    sys.modules["eduardo"] = edu
    sys.modules["eduardo.utils"] = utils
    sys.modules["eduardo.metrics"] = met
    sys.modules["eduardo.metrics.correctness"] = cor
    sys.modules["eduardo.metrics.judge_quality"] = jq
    sys.modules["eduardo.reward_function"] = rfn
    if "openai" not in sys.modules:
        sys.modules["openai"] = oai
    return saved


def _restore_modules(saved):
    for name, mod in saved.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod


def _make_rejudge_record(sid: str, slot_texts: dict, *, valid_slots=None) -> dict:
    """Build a T-063 rejudge.jsonl-shaped problem record with 8 slots."""
    valid_set = set(slot_texts.keys()) if valid_slots is None else set(valid_slots)
    slots = []
    explanations = {}
    for j in range(1, 9):
        arm = f"EX-{j}"
        is_valid = j in valid_set and slot_texts.get(j) is not None
        vis = slot_texts.get(j) if is_valid else None
        slots.append(
            {
                "slot": j,
                "arm": arm,
                "attempts": [{"valid": is_valid, "visible": vis or "", "reasons": [] if is_valid else ["bad"]}],
                "summary": {"valid": is_valid, "chosen_attempt_idx": (0 if is_valid else None)},
                "visible": vis,
                "visible_tokens": (_word_tok(vis) if vis is not None else None),
            }
        )
        if vis is not None:
            explanations[arm] = vis
    return {
        "source_id": sid,
        "slots": slots,
        "explanations": explanations,
    }


def _make_scored_record(
    *,
    sid: str,
    arm: str,
    slot: Optional[int],
    dialogue_idx: int,
    self_score: float,
    author_score: float,
    p_pre: float = 0.25,
    visible_tokens: int = 100,
    seed_base: int = 1,
) -> dict:
    """Build a synthetic posttest record with pre-set scores for a stub scorer."""
    return {
        "sid": sid,
        "arm": arm,
        "slot": slot,
        "dialogue_idx": dialogue_idx,
        "source_answer": "42",
        "visible_tokens": visible_tokens,
        "self_alloc": [8, 8],
        "self_variants": [
            {"variant_id": "v1", "problem": "p1", "answer": "1", "p_pre": 0.2, "n_correct_hybrid": 2, "b": 0.0},
            {"variant_id": "v2", "problem": "p2", "answer": "2", "p_pre": 0.2, "n_correct_hybrid": 2, "b": 0.0},
        ],
        "self_outcomes": [[1] * 8, [1] * 8],
        "self_seeds": [list(range(seed_base, seed_base + 8)), list(range(seed_base + 8, seed_base + 16))],
        "author": {
            "answer": "99",
            "p_pre": p_pre,
            "outcomes": [1] * 16,
            "seeds": list(range(seed_base + 100000, seed_base + 100016)),
            "alloc": [16],
        },
        "tech": {
            "student_calls": 32,
            "student_failed": 0,
            "grader_calls": 32,
            "grader_tech_failed": 0,
        },
        "_stub_self": float(self_score),
        "_stub_author": float(author_score),
    }


def _stub_score_fn(rec, wnorm_fn=None):
    return [
        {"line": "self_built", "arm": rec["arm"], "sid": rec["sid"], "full": rec["_stub_self"]},
        {"line": "author", "arm": rec["arm"], "sid": rec["sid"], "full": rec["_stub_author"]},
    ]


# ── Test Cases ───────────────────────────────────────────────────────────────


class TestCoreAndGuards(unittest.TestCase):
    def test_five_input_hashes_pinned(self):
        self.assertEqual(len(core.INPUT_KEYS), 5)
        for k in core.INPUT_KEYS:
            h = core.EXPECTED_INPUT_SHA256.get(k)
            self.assertIsNotNone(h)
            self.assertEqual(len(h), 64)
            self.assertTrue(all(c in "0123456789abcdef" for c in h))
        self.assertTrue(core.EXPECTED_INPUT_SHA256["t063_rejudge"].startswith("2c1b630e"))
        self.assertTrue(core.EXPECTED_INPUT_SHA256["ref_solutions"].startswith("2816082b"))
        self.assertTrue(core.EXPECTED_INPUT_SHA256["t053_sft"].startswith("e0e45bae"))

    def test_verify_input_hashes_ok_mismatch_and_missing_pin(self):
        with tempfile.TemporaryDirectory() as td:
            paths = {}
            pins = {}
            for k in core.INPUT_KEYS:
                p = Path(td) / f"{k}.bin"
                data = f"payload-{k}".encode("utf-8")
                p.write_bytes(data)
                paths[k] = p
                pins[k] = hashlib.sha256(data).hexdigest()
            got = core.verify_input_hashes(paths, expected=pins)
            self.assertEqual(got, pins)

            bad_pins = dict(pins)
            bad_pins["t063_rejudge"] = "0" * 64
            with self.assertRaises(core.InputHashMismatch):
                core.verify_input_hashes(paths, expected=bad_pins)

            none_pins = dict(pins)
            none_pins["t053_sft"] = None
            with self.assertRaises(core.InputPinMissing):
                core.verify_input_hashes(paths, expected=none_pins)

    def test_forbidden_test_set_paths(self):
        for tok in ("author494", "t056_test500", "test500", "test_set", "t049_test"):
            with self.assertRaises(RuntimeError):
                core.assert_not_test_set_path(f"/data/runs/{tok}/file.jsonl")
        core.assert_paths_safe(["/data/runs/t069_clean_explain_v1", "/data/routeA_t026/val.parquet"])

    def test_zero_text_leak_guard(self):
        core.assert_no_text_leak({"status": "T069_OK", "n": 94, "mean": 0.12, "sid": "train:42"})
        with self.assertRaises(AssertionError):
            core.assert_no_text_leak({"leaked": "Here is the solution to the problem."})

    def test_load_t053_sft_dialogues_validates_layout_and_filters_other_arms(self):
        rows = [
            {"arm_id": core.SFT_ARM, "source_id": "p1", "dialogue_idx": i, "messages": [{"role": "user", "content": f"u{i}"}]}
            for i in range(4)
        ] + [
            {"arm_id": "C7_edu27b", "source_id": "p1", "dialogue_idx": 0, "messages": [{"role": "user", "content": "ignored"}]}
        ]
        loaded = core.load_t053_sft_dialogues(rows)
        self.assertEqual(list(loaded.keys()), [core.SFT_ARM])
        self.assertEqual(len(loaded[core.SFT_ARM]["p1"]), 4)
        counts = core.dialogue_counts(loaded)
        self.assertEqual(counts[core.SFT_ARM]["problems_not_4"], 0)

        with self.assertRaises(core.DialogueLayoutError):
            core.load_t053_sft_dialogues(rows[:3])  # only 3 dialogues

        dup = rows[:4] + [rows[0]]
        with self.assertRaises(core.DialogueLayoutError):
            core.load_t053_sft_dialogues(dup)

    def test_verify_recorded_seeds_and_budgets_reject_bad_records(self):
        rec = _make_scored_record(
            sid="p1", arm="CLEAN-EX-1", slot=1, dialogue_idx=0,
            self_score=0.5, author_score=0.4, seed_base=10,
        )
        stats.verify_recorded_seeds([rec])
        stats.verify_recorded_budgets([rec], allocator=_stub_allocator)

        # Duplicate seed inside self_seeds -> SeedCollisionError
        bad_dup = dict(rec)
        bad_dup["self_seeds"] = [[10, 10, 12, 13, 14, 15, 16, 17], list(range(18, 26))]
        with self.assertRaises(core.SeedCollisionError):
            stats.verify_recorded_seeds([bad_dup])

        # Cross-line overlap between self and author seeds -> SeedCollisionError
        bad_cross = dict(rec)
        bad_cross["author"] = dict(rec["author"], seeds=[10] + list(range(500, 515)))
        with self.assertRaises(core.SeedCollisionError):
            stats.verify_recorded_seeds([bad_cross])

        # Wrong total attempts -> BudgetMismatchError
        bad_bud = dict(rec)
        bad_bud["self_outcomes"] = [[1] * 7, [1] * 8]
        with self.assertRaises(core.BudgetMismatchError):
            stats.verify_recorded_budgets([bad_bud], allocator=_stub_allocator)


class TestCleanCuttingAndPairing(unittest.TestCase):
    def test_strip_first_close_think_preserves_body_verbatim(self):
        raw = "long chain of thought\nstep 1</think>\n\n  Here is the clean explanation. \\boxed{42}  \n"
        out = clean_mod.strip_first_close_think(raw)
        self.assertTrue(out["has_close_think"])
        self.assertFalse(out["residual_think_tag"])
        self.assertEqual(out["clean"], "Here is the clean explanation. \\boxed{42}")
        self.assertEqual(out["thinking"], "long chain of thought\nstep 1")

    def test_strip_first_close_think_detects_missing_and_residual(self):
        no_tag = clean_mod.strip_first_close_think("no closing tag here \\boxed{42}")
        self.assertFalse(no_tag["has_close_think"])

        second_close = clean_mod.strip_first_close_think("t1</think>body</think>more \\boxed{42}")
        self.assertTrue(second_close["has_close_think"])
        self.assertTrue(second_close["residual_think_tag"])

        second_open = clean_mod.strip_first_close_think("t1</think>body <THINK>more \\boxed{42}")
        self.assertTrue(second_open["residual_think_tag"])

    def test_rejudge_and_pair_normal_and_no_backfill(self):
        # 2 problems: p1 has 7 valid paired (slot 2 wrong answer after cut, slot 8 raw invalid)
        # p2 has 6 valid paired (slot 1 empty after cut, slot 3 too long)
        problems = {
            "p1": {"answer": "42"},
            "p2": {"answer": "7"},
        }
        p1_slots = {
            1: "t1</think> good 1 \\boxed{42}",
            2: "t2</think> wrong after cut \\boxed{99}",
            3: "t3</think> good 3 \\boxed{42}",
            4: "t4</think> good 4 \\boxed{42}",
            5: "t5</think> good 5 \\boxed{42}",
            6: "t6</think> good 6 \\boxed{42}",
            7: "t7</think> good 7 \\boxed{42}",
            8: None,  # raw invalid
        }
        p2_slots = {
            1: "t1</think>   ",  # empty after cut -> EX-1 invalid
            2: "t2</think> good 2 \\boxed{7}",
            3: "t3</think> " + ("word " * 20) + "\\boxed{7}",  # too long with cap=15
            4: "t4</think> good 4 \\boxed{7}",
            5: "t5</think> good 5 \\boxed{7}",
            6: "t6</think> good 6 \\boxed{7}",
            7: "t7</think> good 7 \\boxed{7}",
            8: "t8</think> good 8 \\boxed{7}",
        }
        recs = [
            _make_rejudge_record("p1", p1_slots),
            _make_rejudge_record("p2", p2_slots),
        ]
        res = clean_mod.rejudge_and_pair_explanations(
            rejudge_records=recs,
            problems=problems,
            sids=["p1", "p2"],
            count_tokens=_word_tok,
            boxed_extract=_stub_boxed_extract,
            answer_check=_stub_answer_check,
            max_visible_tokens=15,
            min_paired_slots=6,
            max_excluded_problems=10,
        )
        s = res["summary"]
        self.assertTrue(s["slots_complete"])
        self.assertEqual(s["slots_total"], 16)
        self.assertEqual(s["raw_valid_slots"], 15)
        self.assertEqual(s["raw_valid_with_close_think"], 15)
        self.assertAlmostEqual(s["raw_valid_close_think_ratio"], 1.0)
        self.assertEqual(s["clean_valid_slots"], 12)
        self.assertEqual(s["clean_invalid_slots"], 3)
        self.assertEqual(s["included_problems"], 2)
        self.assertEqual(s["excluded_problems"], 0)
        self.assertEqual(s["ex1_valid_included_problems"], 1)  # only p1 has slot 1 paired
        self.assertFalse(s["stops"]["any_stop"])
        self.assertEqual(sorted(res["paired_by_sid"]["p1"].keys()), [1, 3, 4, 5, 6, 7])
        self.assertEqual(sorted(res["paired_by_sid"]["p2"].keys()), [2, 4, 5, 6, 7, 8])

    def test_rejudge_stop_lines_missing_close_residual_and_too_many_excluded(self):
        # Missing </think> on valid slot -> stop
        problems = {"p1": {"answer": "1"}}
        recs = [_make_rejudge_record("p1", {j: (f"no_tag \\boxed{{1}}" if j == 1 else f"t</think> ok \\boxed{{1}}") for j in range(1, 9)})]
        res = clean_mod.rejudge_and_pair_explanations(
            rejudge_records=recs, problems=problems, sids=["p1"],
            count_tokens=_word_tok, boxed_extract=_stub_boxed_extract, answer_check=_stub_answer_check,
        )
        self.assertTrue(res["summary"]["stops"]["missing_close_think"])
        self.assertTrue(res["summary"]["stops"]["any_stop"])

        # Residual </think> -> stop
        recs2 = [_make_rejudge_record("p1", {j: (f"t</think> a </think> \\boxed{{1}}" if j == 2 else f"t</think> ok \\boxed{{1}}") for j in range(1, 9)})]
        res2 = clean_mod.rejudge_and_pair_explanations(
            rejudge_records=recs2, problems=problems, sids=["p1"],
            count_tokens=_word_tok, boxed_extract=_stub_boxed_extract, answer_check=_stub_answer_check,
        )
        self.assertTrue(res2["summary"]["stops"]["residual_think_tag"])
        self.assertTrue(res2["summary"]["stops"]["any_stop"])

        # > 10 excluded problems -> stop; exactly 10 -> OK
        sids = [f"p{i}" for i in range(12)]
        probs12 = {sid: {"answer": "1"} for sid in sids}
        recs12 = []
        for idx, sid in enumerate(sids):
            # First 11 problems have only 5 valid slots -> excluded!
            n_valid = 5 if idx < 11 else 8
            slot_map = {j: (f"t</think> ok \\boxed{{1}}" if j <= n_valid else None) for j in range(1, 9)}
            recs12.append(_make_rejudge_record(sid, slot_map))
        res12 = clean_mod.rejudge_and_pair_explanations(
            rejudge_records=recs12, problems=probs12, sids=sids,
            count_tokens=_word_tok, boxed_extract=_stub_boxed_extract, answer_check=_stub_answer_check,
            max_excluded_problems=10,
        )
        self.assertEqual(res12["summary"]["excluded_problems"], 11)
        self.assertEqual(res12["summary"]["included_problems"], 1)
        self.assertTrue(res12["summary"]["stops"]["too_many_excluded"])
        self.assertTrue(res12["summary"]["stops"]["any_stop"])

        # Exactly 10 excluded -> NOT stopped
        res10 = clean_mod.rejudge_and_pair_explanations(
            rejudge_records=recs12[1:], problems=probs12, sids=sids[1:],
            count_tokens=_word_tok, boxed_extract=_stub_boxed_extract, answer_check=_stub_answer_check,
            max_excluded_problems=10,
        )
        self.assertEqual(res10["summary"]["excluded_problems"], 10)
        self.assertFalse(res10["summary"]["stops"]["too_many_excluded"])


class TestContextAssemblyByteIdentity(unittest.TestCase):
    def test_raw_pa_and_clean_byte_identical_to_t064(self):
        from training.t064_same_batch_sft.t064_posttest import note_final_messages as t064_note

        saved = _install_fake_eduardo()
        try:
            raw_text = "thinking...</think>\nClean body \\boxed{42}"
            clean_text = "Clean body \\boxed{42}"
            for arm69, arm64, note in (
                ("PA-0", "PA-0", None),
                ("PA-3", "PA-3", "Ref solution \\boxed{42}"),
                ("RAW-EX-3", "EX-pickA", raw_text),
                ("CLEAN-EX-3", "EX-pickA", clean_text),
            ):
                m69 = posttest.note_final_messages(
                    arm69, source_problem="Find x.", note=note, transfer_problem="Find y."
                )
                m64 = t064_note(
                    arm64, source_problem="Find x.", note=note, transfer_problem="Find y."
                )
                self.assertEqual(m69, m64)

            # Verify RAW vs CLEAN differ ONLY by the note text
            r69 = posttest.note_final_messages(
                "RAW-EX-3", source_problem="Find x.", note=raw_text, transfer_problem="Find y."
            )
            c69 = posttest.note_final_messages(
                "CLEAN-EX-3", source_problem="Find x.", note=clean_text, transfer_problem="Find y."
            )
            self.assertEqual(len(r69), len(c69))
            self.assertEqual(r69[0], c69[0])
            self.assertEqual(r69[-1], c69[-1])
            self.assertEqual(r69[1]["content"].replace(raw_text, clean_text), c69[1]["content"])
        finally:
            _restore_modules(saved)

    def test_dialogue_module_ast_no_rewrite_and_t053_byte_identity(self):
        src = Path(dialogue_mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        called = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertNotIn("_build_final_attempt_messages", called)
        self.assertIn("build_posttest_messages_omit_teacher", called)

        # Locate T-053 builder on cu04 worktree or via env var T069_T053_CODE_ROOT
        candidates = []
        env_root = os.environ.get("T069_T053_CODE_ROOT")
        if env_root:
            candidates.append(Path(env_root))
        candidates.append(Path.home() / "项目/数学迁移/代码与工作树/t053-cs-bsp-27b-20261208")
        t053_root = next((p for p in candidates if dialogue_mod.t053_builder_path(p).is_file()), None)
        if t053_root is not None:
            sha = dialogue_mod.assert_t053_builder_locked(t053_root)
            self.assertEqual(sha, core.T053_BATCH_N_CLIENTS_SHA256)
            saved = _install_fake_eduardo()
            added_path = str(t053_root)
            sys.path.insert(0, added_path)
            try:
                sys.modules.pop("training.cs_bsp_t052.batch_n_clients", None)
                from training.t064_same_batch_sft import t064_dialogue

                sample_dlg = [
                    {"role": "assistant", "content": "<think>t</think>Try factoring."},
                    {"role": "user", "content": "I got (x-2)(x-3)=0."},
                ]
                snapshot = [dict(m) for m in sample_dlg]
                m69 = dialogue_mod.build_dialogue_messages(
                    sample_dlg, "Solve z^2-5z+6=0.", original_problem="Solve x^2-5x+6=0."
                )
                m64 = t064_dialogue.build_dialogue_messages(
                    sample_dlg, "Solve z^2-5z+6=0.", original_problem="Solve x^2-5x+6=0."
                )
                self.assertEqual(m69, m64)
                self.assertEqual(sample_dlg, snapshot)
            finally:
                if added_path in sys.path:
                    sys.path.remove(added_path)
                sys.modules.pop("training.cs_bsp_t052.batch_n_clients", None)
                _restore_modules(saved)

    def test_checks_note_mismatch_and_dialogue_fallback_stop(self):
        saved = _install_fake_eduardo()
        try:
            problems = {"p1": {"problem": "P1", "variants": [{"problem": "V1"}]}}
            paired = {"p1": {1: {"raw_text": "t</think> C1", "clean_text": "C1"}}}
            refs = {"p1": "REF1"}
            auth = {"p1": {"transfer_problem": "A1"}}
            ok = checks.check_note_contexts_vs_t064(
                problems=problems, sids=["p1"], paired_by_sid=paired,
                ref_solutions=refs, author_lookup=auth,
            )
            self.assertFalse(ok["stop_mismatch"])
            self.assertEqual(ok["raw_mismatches"], 0)
            self.assertEqual(ok["clean_mismatches"], 0)

            bad = checks.check_note_contexts_vs_t064(
                problems=problems, sids=["p1"], paired_by_sid=paired,
                ref_solutions=refs, author_lookup=auth,
                t064_note_fn=lambda *a, **kw: [{"role": "user", "content": "DRIFT"}],
            )
            self.assertTrue(bad["stop_mismatch"])

            dlgs = {core.SFT_ARM: {"p1": [{"dialogue_idx": i, "messages": [{"role": "user", "content": "u"}]} for i in range(4)]}}
            fb_ok = checks.scan_dialogue_consistency_and_fallback(
                problems=problems, sids=["p1"], dialogues=dlgs, author_lookup=auth,
                build_t069=lambda m, t, s: [{"role": "user", "content": f"{s}|{t}"}],
                build_t053=lambda m, t, s: [{"role": "user", "content": f"{s}|{t}"}],
                build_author=lambda m, s, t: [{"role": "user", "content": f"{s}|{t}"}],
            )
            self.assertFalse(fb_ok["stop_fallback"])
            self.assertFalse(fb_ok["stop_mismatch"])

            fb_bad = checks.scan_dialogue_consistency_and_fallback(
                problems=problems, sids=["p1"], dialogues=dlgs, author_lookup=auth,
                build_t069=lambda m, t, s: [{"role": "user", "content": "FALLBACK"}],
                build_t053=lambda m, t, s: [{"role": "user", "content": "FALLBACK"}],
                build_author=lambda m, s, t: [{"role": "user", "content": "AUTHOR"}],
            )
            self.assertTrue(fb_bad["stop_fallback"])
        finally:
            _restore_modules(saved)


class TestSeedsVariantsAndBudgets(unittest.TestCase):
    def test_seeds_disjoint_from_t063_t064_t065(self):
        info = core.assert_seeds_disjoint_from_prior_tasks(source_ids=["p1", "p2", "p3"])
        self.assertGreater(info["t069_checked"], 0)

    def test_two_line_variant_overlap_detected(self):
        problems = {"p1": {"variants": [{"variant_id": "v1", "problem": "Find  x+1."}]}}
        ok_auth = {"p1": {"transfer_problem": "Find y+2."}}
        res = core.assert_two_line_variants_disjoint(problems, ok_auth, ["p1"])
        self.assertEqual(res["overlaps"], 0)

        bad_auth = {"p1": {"transfer_problem": "Find x+1."}}
        with self.assertRaises(core.VariantOverlapError):
            core.assert_two_line_variants_disjoint(problems, bad_auth, ["p1"])

        probs2 = {
            "p1": {
                "variants": [
                    {"variant_id": "self_gen_1", "problem": "Solve y = 3."},
                    {"variant_id": "paper_transfer_1", "problem": r"Find\,x + 1."},
                ]
            }
        }
        info = core.inspect_two_line_variants(probs2, bad_auth, ["p1"])
        self.assertTrue(info["has_overlap"])
        self.assertEqual(info["nfkc_overlap_problems"], 1)
        self.assertEqual(info["overlap_with_paper_transfer_id"], 1)
        self.assertEqual(info["nonoverlap_self_variants_total"], 1)
        self.assertEqual(info["problems_with_nonoverlap_self_variant"], 1)

    def test_plan_seeds_unique_and_two_line_disjoint_and_budget_16(self):
        problems = {
            "p1": {"problem": "P1", "variants": [{"variant_id": "v1", "problem": "S1"}, {"variant_id": "v2", "problem": "S2"}]},
        }
        author_lookup = {"p1": {"transfer_problem": "A1"}}
        plan = {
            "p1": [
                {"arm": "PA-0", "dialogue_idx": 0},
                {"arm": "PA-3", "dialogue_idx": 0},
                {"arm": "CLEAN-EX-1", "dialogue_idx": 0},
                {"arm": "RAW-EX-1", "dialogue_idx": 0},
                {"arm": core.SFT_ARM, "dialogue_idx": 0},
                {"arm": core.SFT_ARM, "dialogue_idx": 1},
            ]
        }
        res = checks.check_plan_seeds_and_budgets(
            problems=problems,
            author_lookup=author_lookup,
            plan=plan,
            sids=["p1"],
            allocator=_stub_allocator,
            build_simple_variants_fn=lambda p: [SimpleNamespace(variant_id=v["variant_id"], problem=v["problem"]) for v in p["variants"]],
            build_author_variant_fn=lambda a: SimpleNamespace(variant_id="author_transfer", problem=a["transfer_problem"]),
        )
        self.assertEqual(res["contexts_checked"], 6)
        self.assertEqual(res["total_attempts_planned"], 6 * 32)
        self.assertEqual(res["self_seeds_unique"], 6 * 16)
        self.assertEqual(res["author_seeds_unique"], 6 * 16)
        self.assertEqual(res["seed_duplicates"], 0)
        self.assertEqual(res["two_line_seed_overlap"], 0)

    def test_allocate_attempts_verified_rejects_bad_sum(self):
        vars2 = [SimpleNamespace(variant_id="v1"), SimpleNamespace(variant_id="v2")]
        self.assertEqual(posttest.allocate_attempts_verified(vars2, allocator=_stub_allocator), [8, 8])
        with self.assertRaises(core.BudgetMismatchError):
            posttest.allocate_attempts_verified(vars2, allocator=lambda v, total_attempts=16: [5, 5])


class TestHandCalculatedStatistics(unittest.TestCase):
    def _build_hand_calc_fixture(self):
        """Two-problem hand-calculated dataset with UNEQUAL paired slots:
        - p1: 6 paired slots {1,2,3,4,5,6} (slot 1 valid -> in EX-1)
        - p2: 8 paired slots {2,3,4,5,6,7,8} wait -> let's use {2,3,4,5,6,7,8} (7 slots, slot 1 MISSING!)
          so p1 has 6 slots (with EX-1) and p2 has 7 slots (without EX-1)!
        Every single number is hand-verified below.
        """
        records = []
        sb = 1

        def add(sid, arm, slot, d_idx, sc, ac, vtok=100, p_pre=0.25):
            nonlocal sb
            records.append(
                _make_scored_record(
                    sid=sid, arm=arm, slot=slot, dialogue_idx=d_idx,
                    self_score=sc, author_score=ac, p_pre=p_pre, visible_tokens=vtok, seed_base=sb,
                )
            )
            sb += 100

        # ── p1 (slots 1..6) ──
        # PA-0: self=0.10, auth=0.05; PA-3: self=0.60, auth=0.45 -> PA3-PA0 = (+0.50, +0.40)
        add("p1", "PA-0", None, 0, 0.10, 0.05)
        add("p1", "PA-3", None, 0, 0.60, 0.45)
        # CLEAN slots 1..6:
        # Tie on author line at slots 2 and 5 (both 0.80) -> pick_arm MUST choose EX-2!
        # Self max at slot 4 (0.90) -> pick_arm chooses EX-4!
        # CLEAN scores (self, auth):
        #   1:(0.20, 0.10), 2:(0.60, 0.80), 3:(0.30, 0.20), 4:(0.90, 0.50), 5:(0.10, 0.80), 6:(0.30, 0.30)
        #   CLEAN EX-pickA (self of EX-2) = 0.60
        #   CLEAN EX-pickS (auth of EX-4) = 0.50
        #   CLEAN EX-mean = (self: 2.40/6 = 0.40, auth: 2.70/6 = 0.45)
        #   CLEAN EX-1 = (0.20, 0.10)
        p1_clean = {1: (0.20, 0.10), 2: (0.60, 0.80), 3: (0.30, 0.20), 4: (0.90, 0.50), 5: (0.10, 0.80), 6: (0.30, 0.30)}
        # RAW slots 1..6: every slot is CLEAN + (+0.10, -0.05) EXCEPT slot 3 which wins author line (0.95)
        # Wait: let's set RAW explicitly so same-slot RAW - CLEAN is easy to check:
        #   1:(0.30, 0.05), 2:(0.70, 0.75), 3:(0.50, 0.95), 4:(0.80, 0.45), 5:(0.20, 0.75), 6:(0.50, 0.25)
        #   diffs RAW-CLEAN:
        #     self: +0.10, +0.10, +0.20, -0.10, +0.10, +0.20 -> sum=+0.60, mean=+0.10
        #     auth: -0.05, -0.05, +0.75, -0.05, -0.05, -0.05 -> sum=+0.50, mean=0.50/6 = 1/12
        #   RAW author pick = EX-3 (0.95) -> RAW EX-pickA (self of EX-3) = 0.50 (different slot from CLEAN EX-2!)
        #   RAW self pick = EX-4 (0.80) -> RAW EX-pickS (auth of EX-4) = 0.45 (same slot as CLEAN EX-4)
        p1_raw = {1: (0.30, 0.05), 2: (0.70, 0.75), 3: (0.50, 0.95), 4: (0.80, 0.45), 5: (0.20, 0.75), 6: (0.50, 0.25)}
        for j in range(1, 7):
            add("p1", f"CLEAN-EX-{j}", j, 0, p1_clean[j][0], p1_clean[j][1], vtok=1000)
            add("p1", f"RAW-EX-{j}", j, 0, p1_raw[j][0], p1_raw[j][1], vtok=3000)
        # SFT 4 dialogues (D-0..D-3):
        #   D-0:(0.20, 0.40), D-1:(0.40, 0.40), D-2:(0.30, 0.10), D-3:(0.30, 0.30)
        #   SFT-mean = (self: 1.20/4 = 0.30, auth: 1.20/4 = 0.30)
        #   SFT-pickA: tie on auth D-0 & D-1 (0.40) -> D-0 -> self=0.20
        #   SFT-pickS: max on self D-1 (0.40) -> auth=0.40
        p1_sft = [(0.20, 0.40), (0.40, 0.40), (0.30, 0.10), (0.30, 0.30)]
        for d, (sc, ac) in enumerate(p1_sft):
            add("p1", core.SFT_ARM, None, d, sc, ac, vtok=1200)

        # ── p2 (slots 2..8, 7 slots; EX-1 MISSING!) ──
        # PA-0: self=0.00, auth=0.00; PA-3: self=0.30, auth=0.20 -> PA3-PA0 = (+0.30, +0.20)
        add("p2", "PA-0", None, 0, 0.00, 0.00, p_pre=0.50)
        add("p2", "PA-3", None, 0, 0.30, 0.20, p_pre=0.50)
        # CLEAN slots 2..8 (7 slots):
        #   2:(0.50, 0.70), 3:(0.20, 0.20), 4:(0.20, 0.20), 5:(0.20, 0.20),
        #   6:(0.20, 0.20), 7:(0.20, 0.20), 8:(0.60, 0.40)
        #   CLEAN author pick = EX-2 (0.70) -> EX-pickA (self) = 0.50
        #   CLEAN self pick = EX-8 (0.60) -> EX-pickS (auth) = 0.40
        #   CLEAN EX-mean = (self: 2.10/7 = 0.30, auth: 2.10/7 = 0.30)
        p2_clean = {2: (0.50, 0.70), 3: (0.20, 0.20), 4: (0.20, 0.20), 5: (0.20, 0.20), 6: (0.20, 0.20), 7: (0.20, 0.20), 8: (0.60, 0.40)}
        # RAW slots 2..8: every slot is CLEAN + (-0.20, +0.10)
        #   same-slot RAW-CLEAN for p2: self=-0.20, auth=+0.10
        #   RAW author pick = EX-2 (0.80) -> EX-pickA (self) = 0.30
        #   RAW self pick = EX-8 (0.40) -> EX-pickS (auth) = 0.50
        p2_raw = {j: (sc - 0.20, ac + 0.10) for j, (sc, ac) in p2_clean.items()}
        for j in range(2, 9):
            add("p2", f"CLEAN-EX-{j}", j, 0, p2_clean[j][0], p2_clean[j][1], vtok=1100, p_pre=0.50)
            add("p2", f"RAW-EX-{j}", j, 0, p2_raw[j][0], p2_raw[j][1], vtok=3200, p_pre=0.50)
        # SFT 4 dialogues: all (0.20, 0.10) -> SFT-mean = (0.20, 0.10), SFT-pick = (0.20, 0.10)
        for d in range(4):
            add("p2", core.SFT_ARM, None, d, 0.20, 0.10, vtok=1400, p_pre=0.50)

        paired = {"p1": [1, 2, 3, 4, 5, 6], "p2": [2, 3, 4, 5, 6, 7, 8]}
        return records, ["p1", "p2"], paired

    def test_all_hand_calculated_metrics(self):
        records, sids, paired = self._build_hand_calc_fixture()
        summary = stats.build_summary(
            records=records,
            included_sids=sids,
            paired_slot_ids_per_problem=paired,
            seed=42,
            draws=500,
            score_fn=_stub_score_fn,
            allocator=_stub_allocator,
        )
        # Positive control: self=(0.50+0.30)/2=0.40, auth=(0.40+0.20)/2=0.30 -> passed
        self.assertTrue(summary["positive_control"]["passed"])
        self.assertAlmostEqual(summary["positive_control"]["per_line"]["self_built"]["mean"], 0.40, places=12)
        self.assertAlmostEqual(summary["positive_control"]["per_line"]["author"]["mean"], 0.30, places=12)

        # Main judge Delta_clean:
        # p1: 0.5 * ((0.60 - 0.30) + (0.50 - 0.30)) = 0.5 * (0.30 + 0.20) = 0.25
        # p2: 0.5 * ((0.50 - 0.20) + (0.40 - 0.10)) = 0.5 * (0.30 + 0.30) = 0.30
        # mean = 0.275, ci_lo >= 0.25 > 0 -> go!
        self.assertAlmostEqual(summary["delta_clean"]["mean"], 0.275, places=12)
        self.assertEqual(summary["verdict"], "go")
        self.assertAlmostEqual(summary["delta_clean_per_line"]["self_built"]["mean"], 0.30, places=12)
        self.assertAlmostEqual(summary["delta_clean_per_line"]["author"]["mean"], 0.25, places=12)

        # T-065 gate: CLEAN (EX-pick - EX-mean)
        # p1: self = 0.60 - 0.40 = 0.20; auth = 0.50 - 0.45 = 0.05; avg = 0.125
        # p2: self = 0.50 - 0.30 = 0.20; auth = 0.40 - 0.30 = 0.10; avg = 0.15
        # means: self = 0.20, auth = 0.075, two_line = 0.1375 -> pass_queue_t065
        sg = summary["t065_selection_gain"]
        self.assertAlmostEqual(sg["per_line"]["self_built"]["mean"], 0.20, places=12)
        self.assertAlmostEqual(sg["per_line"]["author"]["mean"], 0.075, places=12)
        self.assertAlmostEqual(sg["two_line_mean"]["mean"], 0.1375, places=12)
        self.assertEqual(summary["t065_gate"]["verdict"], "pass_queue_t065")
        self.assertTrue(summary["t065_gate"]["passed"])

        # Same-slot RAW - CLEAN (equal weight per problem despite 6 vs 7 slots!):
        # p1: self=+0.10, auth=1/12; p2: self=-0.20, auth=+0.10
        # Equal-weight mean: self = (0.10 - 0.20)/2 = -0.05; auth = (1/12 + 0.10)/2 = 11/120
        te = summary["descriptives"]["thinking_effect_same_slot_raw_minus_clean"]
        self.assertAlmostEqual(te["per_line"]["self_built"]["mean"], -0.05, places=12)
        self.assertAlmostEqual(te["per_line"]["author"]["mean"], 11.0 / 120.0, places=12)

        # RAW EX-pick - CLEAN EX-pick (problem-paired, includes re-picking):
        # p1: self = 0.50 - 0.60 = -0.10; auth = 0.45 - 0.50 = -0.05
        # p2: self = 0.30 - 0.50 = -0.20; auth = 0.50 - 0.40 = +0.10
        # means: self = -0.15, auth = +0.025
        rp = summary["descriptives"]["raw_pick_minus_clean_pick"]
        self.assertAlmostEqual(rp["per_line"]["self_built"]["mean"], -0.15, places=12)
        self.assertAlmostEqual(rp["per_line"]["author"]["mean"], 0.025, places=12)

        # CLEAN EX-pick - SFT-pick:
        # p1: self = 0.60 - 0.20 = 0.40; auth = 0.50 - 0.40 = 0.10
        # p2: self = 0.50 - 0.20 = 0.30; auth = 0.40 - 0.10 = 0.30
        # means: self = 0.35, auth = 0.20
        cs = summary["descriptives"]["clean_pick_minus_sft_pick"]
        self.assertAlmostEqual(cs["per_line"]["self_built"]["mean"], 0.35, places=12)
        self.assertAlmostEqual(cs["per_line"]["author"]["mean"], 0.20, places=12)

        # Old baseline EX-1: ONLY p1 has slot 1 paired! n_ex1_valid == 1
        ex1 = summary["descriptives"]["old_baseline_ex1"]
        self.assertEqual(ex1["n_ex1_valid"], 1)
        self.assertAlmostEqual(ex1["clean_ex1_minus_sft_mean"]["per_line"]["self_built"]["mean"], 0.20 - 0.30, places=12)
        self.assertAlmostEqual(ex1["clean_pick_minus_clean_ex1"]["per_line"]["self_built"]["mean"], 0.60 - 0.20, places=12)

        # Pick diagnostics
        pd = summary["descriptives"]["pick_diagnostics"]
        self.assertEqual(pd["raw_vs_clean_same_pick_author_line"], 1)  # p2 same (EX-2), p1 diff (EX-3 vs EX-2)
        self.assertEqual(pd["raw_vs_clean_same_pick_self_line"], 2)    # both p1 (EX-4) and p2 (EX-8) same

        # Context lengths
        cl = summary["context_lengths"]
        self.assertEqual(cl["clean_explanations"]["n"], 13)
        self.assertEqual(cl["raw_explanations"]["n"], 13)
        self.assertEqual(cl["sft_dialogues"]["n"], 8)

    def test_reading_rules_all_branches_and_t065_gate_independence(self):
        # Main judge reading rules
        self.assertEqual(core.read_delta_clean({"mean": 0.1, "ci_lo": 0.02}, positive_control_passed=True), "go")
        self.assertEqual(core.read_delta_clean({"mean": 0.03, "ci_lo": -0.01}, positive_control_passed=True), "conditional")
        self.assertEqual(core.read_delta_clean({"mean": 0.0, "ci_lo": -0.05}, positive_control_passed=True), "no_go")
        self.assertEqual(core.read_delta_clean({"mean": -0.02, "ci_lo": -0.07}, positive_control_passed=True), "no_go")
        self.assertEqual(core.read_delta_clean({"mean": 0.2, "ci_lo": 0.1}, positive_control_passed=False), "not_read_positive_control_failed")
        self.assertEqual(core.read_delta_clean({"mean": 0.2, "ci_lo": 0.1}, positive_control_passed=True, stop_line_triggered=True), "not_read_stop_line")

        # T-065 gate boundary cases
        sg_pass = {"per_line": {"self_built": {"mean": 0.01}, "author": {"mean": 0.03}}, "two_line_mean": {"mean": 0.02}}
        self.assertEqual(core.read_t065_gate(sg_pass, positive_control_passed=True)["verdict"], "pass_queue_t065")

        # Avg >= 0.02 but one line <= 0 -> FAIL
        sg_one_neg = {"per_line": {"self_built": {"mean": 0.06}, "author": {"mean": -0.01}}, "two_line_mean": {"mean": 0.025}}
        self.assertEqual(core.read_t065_gate(sg_one_neg, positive_control_passed=True)["verdict"], "fail_stop_for_user")

        # Both > 0 but avg < 0.02 -> FAIL
        sg_low = {"per_line": {"self_built": {"mean": 0.015}, "author": {"mean": 0.015}}, "two_line_mean": {"mean": 0.015}}
        self.assertEqual(core.read_t065_gate(sg_low, positive_control_passed=True)["verdict"], "fail_stop_for_user")

        # Positive control failed -> NOT READ
        g_pc = core.read_t065_gate(sg_pass, positive_control_passed=False)
        self.assertEqual(g_pc["verdict"], "not_read_positive_control_failed")
        self.assertFalse(g_pc["readable"])

        # Stop line -> NOT READ
        g_st = core.read_t065_gate(sg_pass, positive_control_passed=True, stop_line_triggered=True)
        self.assertEqual(g_st["verdict"], "not_read_stop_line")
        self.assertFalse(g_st["readable"])

    def test_positive_control_fails_if_either_line_below_0_20(self):
        records, sids, paired = self._build_hand_calc_fixture()
        # Lower PA-3 on author line so PA3 - PA0 < 0.20 on author line (while self is 0.40)
        for rec in records:
            if rec["arm"] == "PA-3":
                rec["_stub_author"] = 0.15  # p1: 0.10, p2: 0.15 -> avg 0.125 < 0.20
        summary = stats.build_summary(
            records=records, included_sids=sids, paired_slot_ids_per_problem=paired,
            seed=42, draws=200, score_fn=_stub_score_fn, allocator=_stub_allocator,
        )
        self.assertFalse(summary["positive_control"]["passed"])
        self.assertEqual(summary["verdict"], "not_read_positive_control_failed")
        self.assertEqual(summary["t065_gate"]["verdict"], "not_read_positive_control_failed")

    def test_shared_author_p_pre_assertion(self):
        records, _, _ = self._build_hand_calc_fixture()
        self.assertEqual(core.assert_shared_author_p_pre(records), 2)
        records[0]["author"]["p_pre"] = 0.99
        with self.assertRaises(AssertionError):
            core.assert_shared_author_p_pre(records)




class TestCardV3VariantFilterAndOldBatchRecompute(unittest.TestCase):
    def test_char_5gram_jaccard_boundary_0_8(self):
        # Identical normalized strings -> Jaccard 1.0 >= 0.8
        a = core._norm_t023("Find the sum of all positive integers n such that n^2 + 3n + 2 is prime.")
        self.assertTrue(core.jaccard_5gram_ge(a, a))
        # Change 1 character in the middle of a long string -> Jaccard > 0.8
        b_close = core._norm_t023("Find the sum of all positive integers m such that n^2 + 3n + 2 is prime.")
        self.assertGreaterEqual(core.jaccard_5gram_score(a, b_close), 0.8)
        self.assertTrue(core.jaccard_5gram_ge(a, b_close))
        # Clearly different problem -> Jaccard < 0.8
        c_diff = core._norm_t023("Compute the area of a triangle with side lengths 3, 4, and 5.")
        self.assertLess(core.jaccard_5gram_score(a, c_diff), 0.8)
        self.assertFalse(core.jaccard_5gram_ge(a, c_diff))

        # Exact rational boundary: 4/5 = 0.8 -> True; 3/4 = 0.75 -> False
        # Strings "abcdefghi" (5-grams: abcde, bcdef, cdefg, defgh, efghi -> 5)
        # Wait: exact 4 shared out of 5 union -> e.g. 4 shared, 1 only in A (none in B):
        # a="abcdefgh" (4 5-grams: abcde,bcdef,cdefg,defgh) vs b="abcdefghi" (5 5-grams) -> inter=4, union=5 -> 4/5 == 0.8!
        self.assertTrue(core.jaccard_5gram_ge("abcdefgh", "abcdefghi"))
        # "abcdefg" (3 5-grams) vs "abcdefgh" (4 5-grams) -> inter=3, union=4 -> 0.75 < 0.8!
        self.assertFalse(core.jaccard_5gram_ge("abcdefg", "abcdefgh"))

    def test_filter_self_built_variants_3way_and_origin_counts(self):
        auth_text = "Find the sum of all positive integers n such that n^2 + 3n + 2 is prime."
        problems = {
            "p1": {
                "problem": "orig1",
                "variants": [
                    {"variant_id": "self_generated_1", "problem": "Solve 2x + 3 = 11 for x."},
                    {"variant_id": "paper_transfer_1", "problem": auth_text},  # exact hit
                ],
            },
            "p2": {
                "problem": "orig2",
                "variants": [
                    {"variant_id": "self_generated_2", "problem": "Evaluate sin(pi/6) + cos(pi/3)."},
                    # Near-duplicate (5-gram Jaccard >= 0.8, NOT exact/NFKC equal!)
                    {"variant_id": "paper_transfer_2", "problem": "Find the sum of all positive integers m such that n^2 + 3n + 2 is prime."},
                ],
            },
            "p3": {
                "problem": "orig3",
                "variants": [
                    # Only variant overlaps -> p3 becomes empty after filter!
                    {"variant_id": "paper_transfer_3", "problem": auth_text},
                ],
            },
        }
        auth = {sid: {"transfer_problem": auth_text} for sid in ("p1", "p2", "p3")}
        res = core.filter_self_built_variants(problems, auth, ["p1", "p2", "p3"])
        s = res["summary"]
        self.assertEqual(s["variants_before"], 5)
        self.assertEqual(s["variants_dropped"], 3)
        self.assertEqual(s["variants_after"], 2)
        self.assertEqual(s["dropped_exact"], 2)
        self.assertEqual(s["dropped_jaccard5_only"], 1)
        self.assertEqual(s["before_by_origin"], {"paper_transfer": 3, "self_generated": 2})
        self.assertEqual(s["dropped_by_origin"], {"paper_transfer": 3})
        self.assertEqual(s["after_by_origin"], {"self_generated": 2})
        self.assertEqual(s["post_filter_total_overlaps"], 0)
        self.assertEqual(res["retained_sids"], ["p1", "p2"])
        self.assertEqual(res["empty_after_filter_sids"], ["p3"])

    def test_old_batch_recompute_hand_calculated_t063_and_t064(self):
        from training.t069_clean_explain import t069_old_batch as ob

        # Synthetic 2-problem records where each record carries 2 self variants:
        # idx 0 = self_gen (KEPT), idx 1 = paper_transfer (DROPPED).
        # Stub scorer averages outcomes of kept self indices (no W-norm needed in pure test).
        def _rec(sid, arm, d_idx, v0_score, v1_score, auth_score, picked_arm=None):
            return {
                "sid": sid,
                "arm": arm,
                "dialogue_idx": d_idx,
                "picked_arm": picked_arm,
                "self_variants": [
                    {"variant_id": f"{sid}_self_gen"},
                    {"variant_id": f"{sid}_paper_transfer"},
                ],
                "self_outcomes": [[1] * 8, [0] * 8],
                "_v_scores": [float(v0_score), float(v1_score)],
                "_auth_score": float(auth_score),
            }

        def _stub_keep_score(rec, keep_self_idx=None, wnorm_fn=None):
            vs = rec["_v_scores"]
            idxs = list(range(len(vs))) if keep_self_idx is None else list(keep_self_idx)
            s_val = sum(vs[i] for i in idxs) / len(idxs) if idxs else None
            return [
                {"line": "self_built", "arm": rec["arm"], "sid": rec["sid"], "full": s_val},
                {"line": "author", "arm": rec["arm"], "sid": rec["sid"], "full": rec["_auth_score"]},
            ]

        kept_vids = {"p1": ["p1_self_gen"], "p2": ["p2_self_gen"]}

        # T-063 records (EX-1, EX-2, EX-3 for p1 and p2):
        # p1:
        #   EX-1: self=(v0=0.20, v1=0.20 -> avg 0.20), auth=0.10
        #   EX-2: self=(v0=0.30, v1=0.90 -> avg 0.60), auth=0.80  <- unfiltered self_pick=EX-2 (0.60), author_pick=EX-2 (0.80)
        #   EX-3: self=(v0=0.50, v1=0.10 -> avg 0.30), auth=0.40  <- FILTERED self_pick CHANGES to EX-3 (v0=0.50)!
        # p2:
        #   EX-1: self=(v0=0.10, v1=0.10 -> avg 0.10), auth=0.20
        #   EX-2: self=(v0=0.70, v1=0.70 -> avg 0.70), auth=0.60  <- BOTH unfiltered & filtered pick EX-2!
        #   EX-3: self=(v0=0.20, v1=0.20 -> avg 0.20), auth=0.30
        t063_recs = [
            _rec("p1", "EX-1", 0, 0.20, 0.20, 0.10),
            _rec("p1", "EX-2", 0, 0.30, 0.90, 0.80),
            _rec("p1", "EX-3", 0, 0.50, 0.10, 0.40),
            _rec("p2", "EX-1", 0, 0.10, 0.10, 0.20),
            _rec("p2", "EX-2", 0, 0.70, 0.70, 0.60),
            _rec("p2", "EX-3", 0, 0.20, 0.20, 0.30),
        ]

        # T-064 records: ran EX-pickA (EX-2), EX-pickS (EX-2), EX-1, SFT (4 dlgs), PA-0, PA-3.
        # Note: for p1, EX-3 was NEVER run in T-064! So repick missing_in_t064 MUST be 1!
        t064_recs = [
            _rec("p1", "EX-pickA", 0, 0.30, 0.90, 0.80, picked_arm="EX-2"),
            _rec("p1", "EX-pickS", 0, 0.30, 0.90, 0.80, picked_arm="EX-2"),
            _rec("p1", "EX-1", 0, 0.20, 0.20, 0.10),
            _rec("p1", "PA-0", 0, 0.00, 0.00, 0.00),
            _rec("p1", "PA-3", 0, 0.50, 0.50, 0.50),
            *[_rec("p1", "CS-BSP-27B-SFT", d, 0.20, 0.20, 0.20) for d in range(4)],
            # Distinct self-built seed draw on EX-pickS (0.95 vs 0.70) to prove EX-pickA draw is preserved!
            _rec("p2", "EX-pickA", 0, 0.70, 0.70, 0.60, picked_arm="EX-2"),
            _rec("p2", "EX-pickS", 0, 0.95, 0.95, 0.60, picked_arm="EX-2"),
            _rec("p2", "EX-1", 0, 0.10, 0.10, 0.20),
            _rec("p2", "PA-0", 0, 0.00, 0.00, 0.00),
            _rec("p2", "PA-3", 0, 0.50, 0.50, 0.50),
            *[_rec("p2", "CS-BSP-27B-SFT", d, 0.30, 0.30, 0.20) for d in range(4)],
        ]

        res = ob.recompute_old_batches(
            t063_records=t063_recs,
            t064_records=t064_recs,
            kept_vids_by_sid=kept_vids,
            sids=["p1", "p2"],
            seed=42,
            draws=200,
            score_fn=_stub_keep_score,
        )
        # T-063 checks:
        # Unfiltered: p1 EX-pickA(EX-2)=0.60 - EX-1(0.20)=+0.40; EX-pickS(EX-2)=0.80 - EX-1(0.10)=+0.70
        #             p2 EX-pickA(EX-2)=0.70 - EX-1(0.10)=+0.60; EX-pickS(EX-2)=0.60 - EX-1(0.20)=+0.40
        #             means: self=+0.50, auth=+0.55, avg=+0.525
        self.assertTrue(res["t063"]["computable"])
        self.assertEqual(res["t063"]["author_pick_changed_problems"], 0)
        self.assertEqual(res["t063"]["self_pick_changed_problems"], 1)  # p1 changed EX-2 -> EX-3!
        self.assertAlmostEqual(res["t063"]["unfiltered_ex_pick_minus_ex1"]["two_line_mean"]["mean"], 0.525, places=12)

        # Filtered + repicked T-063:
        # p1: EX-pickA(EX-2, v0)=0.30 - EX-1(0.20)=+0.10; EX-pickS(NEW EX-3!)=0.40 - EX-1(0.10)=+0.30
        # p2: EX-pickA(EX-2, v0)=0.70 - EX-1(0.10)=+0.60; EX-pickS(EX-2)=0.60 - EX-1(0.20)=+0.40
        # means: self=+0.35, auth=+0.35, avg=+0.35
        fl = res["t063"]["filtered_repicked_ex_pick_minus_ex1"]
        self.assertAlmostEqual(fl["per_line"]["self_built"]["mean"], 0.35, places=12)
        self.assertAlmostEqual(fl["per_line"]["author"]["mean"], 0.35, places=12)
        self.assertAlmostEqual(fl["two_line_mean"]["mean"], 0.35, places=12)

        # T-064 unfiltered:
        # p1: self=0.60-0.20=0.40, auth=0.80-0.20=0.60 -> 0.50
        # p2: self=0.70-0.30=0.40, auth=0.60-0.20=0.40 -> 0.40 -> mean=0.45
        self.assertAlmostEqual(res["t064_unfiltered_check"]["delta_sft"]["mean"], 0.45, places=12)

        # T-064 keep original pick, filter scoring only:
        # p1: self=0.30-0.20=0.10, auth=0.80-0.20=0.60 -> 0.35
        # p2: self=0.70-0.30=0.40, auth=0.60-0.20=0.40 -> 0.40 -> mean=0.375
        kp = res["t064_keep_pick_filter_scoring"]
        self.assertTrue(kp["computable"])
        self.assertAlmostEqual(kp["delta_sft"]["mean"], 0.375, places=12)

        # T-064 repick + filter: p1 new self_pick=EX-3 missing in T-064! p2=EX-2 present!
        rp = res["t064_repick_and_filter_scoring"]
        self.assertFalse(rp["full_same_batch_computable"])
        self.assertEqual(rp["n_self_pick_changed"], 1)
        self.assertEqual(rp["n_new_self_pick_available_in_t064"], 1)
        self.assertEqual(rp["n_new_self_pick_missing_in_t064"], 1)
        # Self-built full 2/2: (0.10 + 0.40)/2 = 0.25
        self.assertAlmostEqual(rp["self_built_full94"]["mean"], 0.25, places=12)
        self.assertAlmostEqual(rp["self_built_full94"]["mean"], kp["per_line"]["self_built"]["mean"], places=12)
        # Hybrid full 2/2 (uses T-063 EX-3 author=0.40 for p1 -> 0.40-0.20=0.20):
        # p1: 0.5*(0.10+0.20)=0.15; p2: 0.5*(0.40+0.40)=0.40 -> mean=0.275
        self.assertAlmostEqual(rp["cross_batch_t063_author_fallback_full94"]["delta_sft"]["mean"], 0.275, places=12)


if __name__ == "__main__":
    unittest.main()
