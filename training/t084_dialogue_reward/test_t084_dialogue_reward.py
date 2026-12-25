"""Comprehensive CPU regression & end-to-end suite for T-084 Stage 0 Rework 3 (v3, Inbox #6-11)."""
from __future__ import annotations

import ast
import contextlib
import importlib.metadata
import io
import json
import os
import re
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Optional
from unittest import mock

from training.t084_dialogue_reward.collector import ClassroomInput, T084Collector, VariantSpec
from training.t084_dialogue_reward.config import (
    T084OriginalConfig,
    validate_control_variables,
    verify_upstream_prompts,
)
from training.t084_dialogue_reward.persistence import (
    JudgeVoteRecord,
    LessonRecord,
    PosttestTrialRecord,
    TranscriptStore,
    format_safe_summary_log,
    make_lesson_fingerprint,
)
from training.t084_dialogue_reward.preflight_pro5000 import main as preflight_main, run_preflight
from training.t084_dialogue_reward.reward_and_batching import (
    allocate_triple_budget,
    compute_grpo_advantages,
    majority_vote_decision,
    token_weighted_decay,
)
from training.t084_dialogue_reward.variance_stats import (
    compute_original_distribution_table,
    compute_paired_comparison_from_records,
    compute_swap_author_control_from_records,
)
from training.t084_dialogue_reward.views_and_thinking import (
    assert_grader_versions,
    assert_view_isolation,
    build_judge_request,
    build_posttest_masked_view,
    build_posttest_request,
    build_student_classroom_request,
    build_student_judge_view,
    build_teacher_initial_messages,
    build_teacher_turn_request,
    canonical_messages_sha256,
    default_token_counter,
    grade_math_answer,
)

UPSTREAM_ROOT = Path(os.path.expanduser("~/项目/数学迁移/代码与工作树/EduardoRL_A组源码_20261117"))


def _load_upstream_e8c89b7() -> dict:
    """Directly parse & exec pure functions from EduardoRL@e8c89b7."""
    rf_src = (UPSTREAM_ROOT / "eduardo/reward_function.py").read_text(encoding="utf-8")
    ut_src = (UPSTREAM_ROOT / "eduardo/utils.py").read_text(encoding="utf-8")
    cor_src = (UPSTREAM_ROOT / "eduardo/metrics/correctness.py").read_text(encoding="utf-8")
    jq_src = (UPSTREAM_ROOT / "eduardo/metrics/judge_quality.py").read_text(encoding="utf-8")
    pd_src = (UPSTREAM_ROOT / "eduardo/process_dataset.py").read_text(encoding="utf-8")
    int_src = (UPSTREAM_ROOT / "eduardo/eduardo_interaction.py").read_text(encoding="utf-8")
    pdir = UPSTREAM_ROOT / "eduardo/configs/prompts"

    def _up_load(name: str) -> str:
        return (pdir / f"{name}.txt").read_text(encoding="utf-8")

    ns: dict = {
        "re": re,
        "json": json,
        "signal": signal,
        "Any": Any,
        "Optional": Optional,
        "logger": type("L", (), {"warning": staticmethod(lambda *a, **k: None), "debug": staticmethod(lambda *a, **k: None)})(),
        "_THINK_RE": re.compile(r"<think>.*?</think>", re.DOTALL),
        "_DECISION_RE": re.compile(r'"decision"\s*:\s*"?\s*(OK|REJECT)\b', re.I),
        "_OMITTED_TEACHER_TURN": "(hidden)",
        "_TEACHER_SYSTEM_PROMPT": _up_load("teacher_prompt"),
        "_STUDENT_OPENING_TEMPLATE": "This is the problem I am trying to understand: {problem}",
        "_STUDENT_SYSTEM_PROMPT": _up_load("student_prompt"),
        "_STUDENT_FINAL_PROMPT": _up_load("student_final_prompt"),
        "_STUDENT_FINAL_TRANSFER_PROMPT": _up_load("student_final_transfer_prompt"),
        "_JUDGE_PROMPTS": {"no_leak": _up_load("judge_leakage"), "teaching": _up_load("judge_quality")},
    }
    for ln in rf_src.splitlines():
        if ln.startswith(("_THINK_BLOCK_RE =", "_EMPTY_THINK_RE =", "_THINK_TAG_RE =")):
            exec(ln, ns)

    for src, names in [
        (ut_src, {"strip_teacher_controls", "last_boxed_only_string", "_remove_boxed", "_timeout", "grade_math_answer", "_grade_failure"}),
        (rf_src, {"_analyze_teacher_turn", "_token_weighted_decay", "_normalized_delta", "_count_tokens_per_turn"}),
        (cor_src, {"_render_final_prompt", "_build_final_attempt_messages"}),
        (jq_src, {"_render_conversation", "_parse_judge_response"}),
        (pd_src, {"_row"}),
    ]:
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                exec(ast.get_source_segment(src, node), ns)

    int_tree = ast.parse(int_src)
    for node in int_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "EduardoInteraction":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_flip_perspective":
                    seg = ast.get_source_segment(int_src, item)
                    seg = "\n".join(ln[4:] if ln.startswith("    ") else ln for ln in seg.splitlines())
                    exec(seg, ns)
    return ns


def _make_16_items(problem: str, answer: str, variants: tuple[VariantSpec, ...], *, run_id: str = "r1") -> list[ClassroomInput]:
    init = build_teacher_initial_messages(problem)
    return [
        ClassroomInput(
            run_id, 1, 0, "src", i, problem, answer, "end_of_conversation",
            init + [
                {"role": "assistant", "content": f"<think>t{i}</think>Guide {i}."},
                {"role": "user", "content": f"Student {i}: x = 3"},
                {"role": "assistant", "content": f"<think>d{i}</think>Good {i}! <end_of_conversation>"},
            ],
            variants,
        )
        for i in range(16)
    ]


class Test1ExactAuthorGraderAndVersionGate(unittest.TestCase):
    def test_grader_version_gate_fails_fast_when_missing_or_mismatched(self):
        # Current test env MUST have math-verify==0.8.0 and latex2sympy2-extended==1.10.2
        vers = assert_grader_versions()
        self.assertEqual(vers["math-verify"], "0.8.0")
        self.assertEqual(vers["latex2sympy2-extended"], "1.10.2")

        # Missing math-verify -> MUST raise RuntimeError in assert_grader_versions & T084Collector
        with mock.patch("importlib.metadata.version", side_effect=importlib.metadata.PackageNotFoundError("math-verify")):
            with self.assertRaises(RuntimeError):
                assert_grader_versions()
            with self.assertRaises(RuntimeError):
                T084Collector(T084OriginalConfig())

        # Wrong version (0.9.0) -> MUST raise RuntimeError
        with mock.patch("importlib.metadata.version", side_effect=lambda name: "0.9.0" if name == "math-verify" else "1.10.2"):
            with self.assertRaises(RuntimeError):
                assert_grader_versions()

        # Real subprocess without math-verify on PYTHONPATH MUST exit non-zero
        wt = str(Path(__file__).resolve().parents[2])
        env_clean = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env_clean["PYTHONPATH"] = wt
        proc = subprocess.run(
            [sys.executable, "-c", "from training.t084_dialogue_reward.collector import T084Collector; from training.t084_dialogue_reward.config import T084OriginalConfig; T084Collector(T084OriginalConfig())"],
            env=env_clean, text=True, capture_output=True,
        )
        # If sys.executable site-packages doesn't have math-verify, must fail with RuntimeError
        if "math-verify" not in {d.metadata["Name"].lower() for d in importlib.metadata.distributions(path=[p for p in sys.path if "eduardo-near50" not in p])}:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Grader environment check failed", proc.stderr)

    def test_exact_e8c89b7_grader_cases_equivalence_timeout_and_two_16_groups(self):
        if not UPSTREAM_ROOT.exists():
            self.skipTest("Upstream EduardoRL@e8c89b7 not present")
        up = _load_upstream_e8c89b7()
        up_grade = up["grade_math_answer"]
        up_nd = up["_normalized_delta"]

        # 1. Function-level exact parity across all Inbox #11 item 1 cases + equivalent forms
        cases = [
            ("boxed right", r"so \boxed{5}", "5", 1.0, 0),
            ("fbox only", r"so \fbox{5}", "5", 0.0, 1),
            ("boxed wrong then fbox right", r"\boxed{4} then \fbox{5}", "5", 0.0, 0),
            ("boxed right then fbox wrong", r"\boxed{5} then \fbox{4}", "5", 1.0, 0),
            ("boxed right then bare \\boxed", r"\boxed{5}. I put it in \boxed as asked.", "5", 1.0, 0),
            ("boxed space 5", r"so \boxed 5", "5", 0.0, 1),
            ("boxed space {5}", r"so \boxed {5}", "5", 0.0, 1),
            ("no box", "so 5", "5", 0.0, 1),
            ("equiv fraction vs decimal", r"answer is \boxed{\frac{1}{2}}", "0.5", 1.0, 0),
            ("equiv decimal vs fraction", r"answer is \boxed{0.25}", "1/4", 1.0, 0),
            ("equiv unsimplified fraction", r"answer is \boxed{\frac{2}{4}}", r"\frac{1}{2}", 1.0, 0),
        ]
        for label, sol, gt, exp_acc, exp_fmt in cases:
            au = up_grade(sol, gt)
            kt = grade_math_answer(sol, gt)
            self.assertEqual((kt["acc"], kt["incorrect_format"]), (au["acc"], au["incorrect_format"]), msg=label)
            self.assertEqual((kt["acc"], kt["incorrect_format"]), (exp_acc, exp_fmt), msg=label)

        # 2. SIGALRM 5s timeout mechanism verified (using 1s timeout with slow mock verify)
        def _slow_parse(x):
            time.sleep(2.5)
            return [x]

        t0 = time.monotonic()
        with mock.patch("math_verify.parse", side_effect=_slow_parse):
            res_to = grade_math_answer(r"\boxed{\frac{1}{2}}", "0.5", timeout_seconds=1)
        dt = time.monotonic() - t0
        self.assertEqual(res_to["acc"], 0.0)
        self.assertEqual(res_to["incorrect_format"], 0)
        self.assertLess(dt, 2.0)

        # 3. Two 16-lesson groups through T084Collector in BOTH off and v2, verified against author up_grade!
        cfg = T084OriginalConfig()
        P, A, TP, TA = "Solve x + 2 = 5.", "3", "Solve y + 3 = 8.", "5"
        va = VariantSpec("v_authA", "paper_transfer", TP, TA, 4, 16, 0.25, 16)
        ok_j = lambda p: [(i, '{"reasoning":"ok","decision":"OK"}') for i in range(p["n"])]

        with tempfile.TemporaryDirectory() as td:
            for sp in ("off", "v2"):
                for name, first_sol, rest_sol, exp_sd in [
                    ("hidden_spread", r"\fbox{5}", r"\boxed{5}", 0.30258),
                    ("fake_spread", r"\boxed{5}. I put it in \boxed as asked.", r"\boxed{5}", 0.0),
                ]:
                    st = TranscriptStore(Path(td) / f"{name}_{sp}")
                    seen = {}
                    def s_tr(p):
                        slot = seen.setdefault(p["input_sha256"], len(seen))
                        return [(i, first_sol if slot == 0 else rest_sol) for i in range(p["n"])]
                    T084Collector(cfg, speedup=sp).collect_baseline(
                        shard_name="s", items=_make_16_items(P, A, (va,)), store=st, judge_transport=ok_j, student_transport=s_tr
                    )
                    lessons, _ = st.load_all_lessons(arm="author_16", replicate=0)
                    trials, _ = st.load_all_trials(arm="author_16", replicate=0)
                    # Independent reference computed strictly from upstream up_grade & up_nd
                    by_slot: dict[int, list[float]] = {}
                    for tr in trials:
                        by_slot.setdefault(tr.lesson_slot, []).append(up_grade(tr.raw_response, TA)["acc"])
                    author_scores = [up_nd(sum(by_slot[i]) / len(by_slot[i]), 0.25) for i in range(16)]
                    kit_scores = [l.online_score for l in sorted(lessons, key=lambda r: r.lesson_slot)]
                    self.assertEqual(kit_scores, author_scores, msg=f"{name}/{sp}")
                    self.assertAlmostEqual(statistics.pstdev(kit_scores), exp_sd, places=5, msg=f"{name}/{sp}")
                    rec = st.reconstruct_and_verify_from_disk(
                        arm="author_16", replicate=0,
                        planned_classroom_keys=[("r1", 1, 0, "src", i) for i in range(16)],
                        problems_by_source={"src": P}, answers_by_source={"src": A},
                        variants_by_key={("src", "v_authA"): {"transfer_problem": TP, "transfer_answer": TA, "pre_rate": 0.25}},
                        cfg=cfg,
                    )
                    self.assertTrue(rec["ok"], msg=f"{name}/{sp}")


class Test2AllRejectedAndLastChunk1PctStopAllPaths(unittest.TestCase):
    def test_all_rejected_group_and_rescore_across_chunk_sizes(self):
        cfg = T084OriginalConfig()
        P, A, TP, TA = "Solve x + 2 = 5.", "3", "Solve y + 3 = 8.", "5"
        TS, TSA = "Solve z + 1 = 4.", "3"
        va16 = VariantSpec("v_authA", "paper_transfer", TP, TA, 4, 16, 0.25, 16)
        pv = (
            VariantSpec("v_authA", "paper_transfer", TP, TA, 4, 16, 0.25, 8),
            VariantSpec("v_self", "self_generated", TS, TSA, 8, 16, 0.50, 8),
        )
        rej_j = lambda p: [(i, '{"reasoning":"leak","decision":"REJECT"}') for i in range(p["n"])]

        with tempfile.TemporaryDirectory() as td:
            for cs in (None, 4, 16):
                st = TranscriptStore(Path(td) / f"rej_{cs}")
                sc = [0]
                def s_tr(p):
                    sc[0] += p["n"]
                    return [(i, r"\boxed{5}") for i in range(p["n"])]
                r = T084Collector(cfg, speedup="v2").collect_baseline(
                    shard_name="s", items=_make_16_items(P, A, (va16,)), store=st,
                    judge_transport=rej_j, student_transport=s_tr, chunk_size=cs,
                )
                self.assertEqual(sc[0], 0)
                self.assertEqual(r["votes_written"], 96)
                self.assertEqual(r["lessons_written"], 16)
                self.assertEqual(r["trials_written"], 0)
                lessons, _ = st.load_all_lessons(arm="author_16", replicate=0)
                self.assertEqual(len(lessons), 16)
                self.assertEqual({l.online_score for l in lessons}, {-0.2})

                # 8+8 rescore on all-rejected group MUST also succeed for chunk_size None/4/16
                rp = T084Collector(cfg, speedup="v2").rescore_paired_from_store(
                    shard_name="p", store=st, source_arm="author_16", source_replicate=0,
                    target_arm="pair_8_8", target_replicate=0, problems_by_source={"src": P},
                    variants_by_source={"src": pv}, student_transport=s_tr, chunk_size=cs,
                )
                self.assertEqual(sc[0], 0)
                self.assertEqual(rp["lessons_written"], 16)
                self.assertEqual(rp["trials_written"], 0)
                self.assertEqual(rp["new_judge_votes"], 0)

    def test_1pct_stop_on_single_and_last_chunk_judge_student_and_rescore(self):
        cfg = T084OriginalConfig()
        P, A, TP, TA = "Solve x + 2 = 5.", "3", "Solve y + 3 = 8.", "5"
        TS, TSA = "Solve z + 1 = 4.", "3"
        va16 = VariantSpec("v_authA", "paper_transfer", TP, TA, 4, 16, 0.25, 16)
        pv = (
            VariantSpec("v_authA", "paper_transfer", TP, TA, 4, 16, 0.25, 8),
            VariantSpec("v_self", "self_generated", TS, TSA, 8, 16, 0.50, 8),
        )
        ok_j = lambda p: [(i, '{"reasoning":"ok","decision":"OK"}') for i in range(p["n"])]
        ok_s = lambda p: [(i, r"\boxed{5}") for i in range(p["n"])]

        with tempfile.TemporaryDirectory() as td:
            # 1. Judge fail > 1% on single block (cs=None) AND multi-block last block (cs=4)
            for cs in (None, 4):
                st = TranscriptStore(Path(td) / f"stopj_{cs}")
                seen, sc = {}, [0]
                bad_at = 0 if cs is None else 31  # 32 physical judge batches (16 lessons * 2 criteria)
                def j_fail(p):
                    k = seen.setdefault(p["input_sha256"], len(seen))
                    return [(i, None if (k == bad_at and (i == 0 or p["n"] == 1)) else '{"reasoning":"ok","decision":"OK"}') for i in range(p["n"])]
                def s_cnt(p):
                    sc[0] += p["n"]
                    return [(i, r"\boxed{5}") for i in range(p["n"])]
                r = T084Collector(cfg, speedup="v2").collect_baseline(
                    shard_name="s", items=_make_16_items(P, A, (va16,)), store=st,
                    judge_transport=j_fail, student_transport=s_cnt, chunk_size=cs,
                )
                self.assertTrue(r["stop_gate_triggered"])
                self.assertTrue(r["stopped_early"])
                self.assertEqual(r["stop_reason"], "judge_failure_rate_exceeded_1pct")
                self.assertEqual(sc[0], 0, msg=f"No posttest allowed after judge stop (cs={cs})")
                # Completed shards MUST have 0 lessons; incomplete shard preserves all 96 votes + interruption reason!
                reopened = TranscriptStore(Path(td) / f"stopj_{cs}")
                self.assertEqual(len(reopened.load_all_lessons(include_incomplete_shards=False)[0]), 0)
                self.assertEqual(len(reopened.load_all_judge_votes(include_incomplete_shards=True)[0]), 96)
                inter = reopened.get_interruptions()
                self.assertEqual(len(inter), 1)
                self.assertEqual(inter[0]["stop_reason"], "judge_failure_rate_exceeded_1pct")

            # 2. Student fail > 1% on single block (cs=None) AND multi-block last block (cs=4)
            for cs in (None, 4):
                st = TranscriptStore(Path(td) / f"stops_{cs}")
                seen = {}
                def s_fail_last(p):
                    k = seen.setdefault(p["input_sha256"], len(seen))
                    return None if k == 15 else [(i, r"\boxed{5}") for i in range(p["n"])]
                r = T084Collector(cfg, speedup="v2").collect_baseline(
                    shard_name="s", items=_make_16_items(P, A, (va16,)), store=st,
                    judge_transport=ok_j, student_transport=s_fail_last, chunk_size=cs,
                )
                self.assertTrue(r["stop_gate_triggered"])
                self.assertTrue(r["stopped_early"])
                self.assertEqual(r["stop_reason"], "student_failure_rate_exceeded_1pct")
                reopened = TranscriptStore(Path(td) / f"stops_{cs}")
                self.assertEqual(len(reopened.load_all_lessons(include_incomplete_shards=False)[0]), 0)
                self.assertEqual(len(reopened.load_all_trials(include_incomplete_shards=True)[0]), 256)
                self.assertEqual(reopened.get_interruptions()[0]["stop_reason"], "student_failure_rate_exceeded_1pct")

            # 3. 8+8 Rescore student fail > 1% on single block (cs=None) AND multi-block last block (cs=4)
            for cs in (None, 4):
                st = TranscriptStore(Path(td) / f"stopr_{cs}")
                T084Collector(cfg, speedup="v2").collect_baseline(
                    shard_name="base", items=_make_16_items(P, A, (va16,)), store=st,
                    judge_transport=ok_j, student_transport=ok_s,
                )
                seen = {}
                def s_rescore_fail_last(p):
                    k = seen.setdefault(p["input_sha256"], len(seen))
                    return None if k == 31 else [(i, r"\boxed{5}") for i in range(p["n"])]
                rp = T084Collector(cfg, speedup="v2").rescore_paired_from_store(
                    shard_name="pair", store=st, source_arm="author_16", source_replicate=0,
                    target_arm="pair_8_8", target_replicate=0, problems_by_source={"src": P},
                    variants_by_source={"src": pv}, student_transport=s_rescore_fail_last, chunk_size=cs,
                )
                self.assertTrue(rp["stop_gate_triggered"])
                self.assertTrue(rp["stopped_early"])
                self.assertEqual(rp["stop_reason"], "student_failure_rate_exceeded_1pct")
                reopened = TranscriptStore(Path(td) / f"stopr_{cs}")
                # Baseline stays complete (16), pair_8_8 completed is 0, interrupted preserved + reason readable!
                self.assertEqual(len(reopened.load_all_lessons(arm="author_16", replicate=0)[0]), 16)
                self.assertEqual(len(reopened.load_all_lessons(arm="pair_8_8", replicate=0, include_incomplete_shards=False)[0]), 0)
                self.assertEqual(len(reopened.load_all_trials(arm="pair_8_8", replicate=0, include_incomplete_shards=True)[0]), 256)
                self.assertEqual(reopened.get_interruptions()[0]["stop_reason"], "student_failure_rate_exceeded_1pct")


class Test3AuthorVariantLockAndSwapControl(unittest.TestCase):
    def test_author_variant_locked_in_rescore_and_stats_with_separate_swap_control(self):
        cfg = T084OriginalConfig()
        P, A, TP, TA = "Solve x + 2 = 5.", "3", "Solve y + 3 = 8.", "5"
        TB, TBA = "Solve w + 1 = 7.", "6"
        TS, TSA = "Solve z + 1 = 4.", "3"
        va16 = VariantSpec("v_authA", "paper_transfer", TP, TA, 4, 16, 0.25, 16, variant_version="t023_v1")
        v_self8 = VariantSpec("v_self", "self_generated", TS, TSA, 8, 16, 0.50, 8, variant_version="t023_v1")
        ok_j = lambda p: [(i, '{"reasoning":"ok","decision":"OK"}') for i in range(p["n"])]
        ok_s = lambda p: [(i, r"\boxed{5}") for i in range(p["n"])]

        with tempfile.TemporaryDirectory() as td:
            st = TranscriptStore(Path(td) / "lock")
            T084Collector(cfg, speedup="v2").collect_baseline(
                shard_name="base", items=_make_16_items(P, A, (va16,)), store=st,
                judge_transport=ok_j, student_transport=ok_s,
            )

            # All 4 mismatch types MUST be rejected by rescore_paired_from_store(target_arm="pair_8_8"):
            bad_authors = [
                ("diff_id", VariantSpec("v_authB", "paper_transfer", TB, TBA, 4, 16, 0.25, 8, variant_version="t023_v1")),
                ("diff_version", VariantSpec("v_authA", "paper_transfer", TP, TA, 4, 16, 0.25, 8, variant_version="t023_v2")),
                ("diff_pre_correct", VariantSpec("v_authA", "paper_transfer", TP, TA, 9, 16, 9 / 16, 8, variant_version="t023_v1")),
                ("diff_pre_denom", VariantSpec("v_authA", "paper_transfer", TP, TA, 4, 8, 0.5, 8, variant_version="t023_v1")),
            ]
            for tag, bad_va in bad_authors:
                with self.assertRaises(ValueError, msg=f"rescore must reject {tag}"):
                    T084Collector(cfg, speedup="v2").rescore_paired_from_store(
                        shard_name=f"bad_{tag}", store=st, source_arm="author_16", source_replicate=0,
                        target_arm="pair_8_8", target_replicate=0, problems_by_source={"src": P},
                        variants_by_source={"src": (bad_va, v_self8)}, student_transport=ok_s,
                    )

            # Matching author variant succeeds in pair_8_8
            good_va8 = VariantSpec("v_authA", "paper_transfer", TP, TA, 4, 16, 0.25, 8, variant_version="t023_v1")
            T084Collector(cfg, speedup="v2").rescore_paired_from_store(
                shard_name="pair_ok", store=st, source_arm="author_16", source_replicate=0,
                target_arm="pair_8_8", target_replicate=0, problems_by_source={"src": P},
                variants_by_source={"src": (good_va8, v_self8)}, student_transport=ok_s,
            )
            l_base, _ = st.load_all_lessons(arm="author_16", replicate=0)
            l_pair, _ = st.load_all_lessons(arm="pair_8_8", replicate=0)
            ok_cmp = compute_paired_comparison_from_records(l_base, l_pair, n_bootstrap=20)
            self.assertEqual(ok_cmp["status"], "OK")
            self.assertEqual(ok_cmp["n_paired_groups"], 1)

            # Tampering any of the 4 fields in l_pair MUST also be rejected by compute_paired_comparison_from_records!
            for field_name, bad_val in [("variant_id", "v_authB"), ("variant_version", "t023_v9"), ("pre_correct", 9), ("pre_denom", 8)]:
                tampered = []
                for r in l_pair:
                    d = r.to_dict()
                    d["variant_allocations"] = [
                        {**a, field_name: bad_val} if a["origin"] == "paper_transfer" else dict(a)
                        for a in d["variant_allocations"]
                    ]
                    tampered.append(LessonRecord.from_dict(d))
                with self.assertRaises(ValueError, msg=f"stats must reject tampered {field_name}"):
                    compute_paired_comparison_from_records(l_base, tampered, n_bootstrap=20)

            # Explicit swap_author_8_8 control arm: allowed separately, rejected in main comparison!
            swap_va8 = VariantSpec("v_authB", "paper_transfer", TB, TBA, 9, 16, 9 / 16, 8, variant_version="t023_v1")
            T084Collector(cfg, speedup="v2").rescore_paired_from_store(
                shard_name="swap_ctrl", store=st, source_arm="author_16", source_replicate=0,
                target_arm="swap_author_8_8", target_replicate=0, problems_by_source={"src": P},
                variants_by_source={"src": (swap_va8, v_self8)}, student_transport=ok_s,
            )
            l_swap, _ = st.load_all_lessons(arm="swap_author_8_8", replicate=0)
            with self.assertRaises(ValueError):
                compute_paired_comparison_from_records(l_base, l_swap, expected_new_arm="pair_8_8")
            swap_tbl = compute_swap_author_control_from_records(l_base, l_swap, n_bootstrap=20)
            self.assertEqual(swap_tbl["status"], "OK")
            self.assertTrue(swap_tbl["excluded_from_main_paired"])


class Test4RetainedUpstreamRequestsPreflightAndEdgeCases(unittest.TestCase):
    def test_upstream_row_judge_prompts_and_preflight_1389_counterexamples(self):
        cfg = T084OriginalConfig()
        self.assertEqual(validate_control_variables(cfg), [])
        self.assertEqual(len(verify_upstream_prompts()), 6)
        self.assertEqual(default_token_counter("x" * 601), 150)
        self.assertEqual(token_weighted_decay([150], 150.0), 1.0)
        self.assertEqual(compute_grpo_advantages([-0.2] * 16, norm_adv_by_std_in_grpo=False), [0.0] * 16)
        with self.assertRaises(ValueError):
            majority_vote_decision(["OK"])
        self.assertEqual(allocate_triple_budget(0), (6, 5, 5))

        if UPSTREAM_ROOT.exists():
            up = _load_upstream_e8c89b7()
            p, a, tp = "Solve 2x + 3 = 11 for x.", "4", "Solve 3y + 5 = 20 for y."
            row = up["_row"](p, a, 0.25, tp, "5", 0.25, "train")
            req_t1 = build_teacher_turn_request(list(row["prompt"]), problem=p, cfg=cfg)
            self.assertEqual(req_t1["max_tokens"], 662)
            full = list(row["prompt"]) + [{"role": "assistant", "content": "<think>t</think>Subtract 3. <end_of_conversation>"}]
            up_j = [{**m, "content": up["strip_teacher_controls"](m["content"])} if m["role"] == "assistant" else m for m in full]
            up_conv = up["_render_conversation"](up_j)
            for crit in ("no_leak", "teaching"):
                self.assertEqual(
                    build_judge_request(full, problem=p, answer=a, criterion=crit, cfg=cfg, n=3)["messages"][0]["content"],
                    up["_JUDGE_PROMPTS"][crit].format(problem=p, answer=a, conversation=up_conv),
                )

        # Quick preflight oob 17/16 + non-zero exit code check
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base, shm_t = root / "b", root / "shm/Qwen3.8-27B"
            for d, n_sh in [(shm_t, 18), (base / "weights/Qwen3.6-27B", 15), (base / "weights/Meta-Llama-3.1-8B-Instruct", 4)]:
                d.mkdir(parents=True, exist_ok=True)
                (d / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
                (d / "tokenizer_config.json").write_text('{"chat_template":"<think> enable_thinking"}', encoding="utf-8")
                for i in range(1, n_sh + 1):
                    (d / f"model-{i:05d}-of-{n_sh:05d}.safetensors").write_bytes(b"x")
            (base / "runs/t061_graph_rl_v1/pool").mkdir(parents=True)
            (base / "runs/t023_stage2_20261125_163319").mkdir(parents=True)
            (base / "runs/t054_w2_inventory_v1").mkdir(parents=True)
            (base / "runs/t054_w2_inventory_v1/dev500_ids.jsonl").write_text('{"source_id":"d0"}\n', encoding="utf-8")
            (base / "runs/t061_graph_rl_v1/pool/pool_ids.jsonl").write_text('{"source_id":"s0"}\n', encoding="utf-8")
            (base / "runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl").write_text(
                json.dumps({"source_id": "s0", "variants": [{"variant_id": "v0", "origin": "paper_transfer", "n_scored": 16, "n_correct_hybrid": 17}]}) + "\n",
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                rc = preflight_main(["--base", str(base), "--teacher-model-dir", str(shm_t), "--judge-model-dir", str(base / "weights/Qwen3.6-27B"), "--student-model-dir", str(base / "weights/Meta-Llama-3.1-8B-Instruct"), "--expected-pool-size", "1"])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
