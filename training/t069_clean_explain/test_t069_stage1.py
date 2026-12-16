"""T-069 Stage 1 unit tests (0 GPU, stdlib + async mocks, runnable on cu04).

Covers:
1. Context plan (unified problem set exclusion across all arms, full vs smoke).
2. Technical failure stop lines (student > 1%, grader > 1%, combined > 1%).
3. Async posttest runner ``run_context_seeded`` + ``make_record`` + seed/budget
   verification.
4. GPU waiter logic (8 cards < 500 MiB, compute apps, consecutive resets,
   timeout rc=4, nvidia-smi errors rc=5, single-line file logger).
5. Entry script ``run_t069_stage1.sh`` syntax, missing-input CPU stop, and live
   waiter lock refusal (rc=3), plus ``build_kit`` manifest verification.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

from training.t069_clean_explain import build_kit
from training.t069_clean_explain import t069_core as core
from training.t069_clean_explain import t069_posttest as posttest
from training.t069_clean_explain import t069_stage1 as stage1
from training.t069_clean_explain import t069_stats as stats
from training.t069_clean_explain import t069_wait as waiter

SCRIPT_PATH = Path(__file__).resolve().parent / "run_t069_stage1.sh"


class TestContextPlanAndTechFailures(unittest.TestCase):
    def test_unified_problem_set_and_smoke_plan(self):
        sids = ["p1", "p2", "p3", "p4"]
        clean_res = {
            "summary": {
                "slots_complete": True,
                "raw_valid_slots": 28,
                "raw_valid_missing_close_think": 0,
                "clean_residual_think_tags": 0,
                "excluded_problems": 1,
                "stops": {
                    "slots_incomplete": False,
                    "missing_close_think": False,
                    "residual_think_tag": False,
                    "too_many_excluded": False,
                    "any_stop": False,
                },
            },
            # p4 is excluded (< 6 paired slots) -> must be absent from ALL arms!
            "included_sids": ["p1", "p2", "p3"],
            "excluded_sids": ["p4"],
            "paired_by_sid": {
                sid: {
                    j: {"raw_text": f"t</think> c{j}", "clean_text": f"c{j}", "raw_tokens": 30, "clean_tokens": 10}
                    for j in range(1, 7)
                }
                for sid in ("p1", "p2", "p3")
            },
        }
        ctx = {
            "ref_solutions": {sid: f"ref-{sid}" for sid in sids},
            "dialogues": {
                core.SFT_ARM: {
                    sid: [{"dialogue_idx": d, "messages": [{"role": "user", "content": "hi"}]} for d in range(4)]
                    for sid in sids
                }
            },
        }

        full_plan = stage1.build_context_plan(ctx, clean_res, smoke=False)
        self.assertEqual(sorted(full_plan.keys()), ["p1", "p2", "p3"])
        self.assertNotIn("p4", full_plan)
        # Each problem: PA-0 (1) + PA-3 (1) + 6 CLEAN + 6 RAW + 4 SFT = 18 contexts
        for sid in ("p1", "p2", "p3"):
            self.assertEqual(len(full_plan[sid]), 18)

        smoke_plan = stage1.build_context_plan(ctx, clean_res, smoke=True)
        # Each smoke problem: PA-0 (1) + PA-3 (1) + 1 CLEAN + 1 RAW + 1 SFT = 5 contexts
        for sid in ("p1", "p2", "p3"):
            self.assertEqual(len(smoke_plan[sid]), 5)

    def test_posttest_tech_failure_catches_student_and_grader_separately(self):
        # 0% failures -> pass
        ok = posttest.posttest_tech_failure_summary(
            [{"tech": {"student_calls": 1000, "student_failed": 0, "grader_calls": 1000, "grader_tech_failed": 10}}]
        )
        self.assertFalse(ok["stop_tech_failure"])  # 10/1000 == 0.01 (not > 0.01)

        # Grader technical failure > 1% even with 0 student failures -> STOP!
        bad_grader = posttest.posttest_tech_failure_summary(
            [{"tech": {"student_calls": 1000, "student_failed": 0, "grader_calls": 1000, "grader_tech_failed": 11}}]
        )
        self.assertTrue(bad_grader["stop_tech_failure"])
        self.assertAlmostEqual(bad_grader["grader_fail_rate"], 0.011, places=6)

        # Student failure > 1% -> STOP!
        bad_student = posttest.posttest_tech_failure_summary(
            [{"tech": {"student_calls": 1000, "student_failed": 11, "grader_calls": 989, "grader_tech_failed": 0}}]
        )
        self.assertTrue(bad_student["stop_tech_failure"])

        # Combined > 1% (6 student + 5 grader = 11 / 1000) -> STOP!
        bad_combined = posttest.posttest_tech_failure_summary(
            [{"tech": {"student_calls": 1000, "student_failed": 6, "grader_calls": 994, "grader_tech_failed": 5}}]
        )
        self.assertTrue(bad_combined["stop_tech_failure"])


class TestAsyncPosttestRunner(unittest.TestCase):
    def test_run_context_seeded_and_make_record(self):
        saved = {}
        for name in (
            "eduardo",
            "eduardo.utils",
            "training.routeA2_train",
            "training.routeA2_train.stage2_dev_sim",
        ):
            saved[name] = sys.modules.get(name)

        edu = ModuleType("eduardo")
        eu = ModuleType("eduardo.utils")

        async def _call_no_retry(fn, *args, seed=None, **kwargs):
            return await fn(*args, seed=seed)

        eu.call_openai_with_retries = _call_no_retry
        edu.utils = eu
        sys.modules["eduardo"] = edu
        sys.modules["eduardo.utils"] = eu

        r2 = ModuleType("training.routeA2_train")
        s2 = ModuleType("training.routeA2_train.stage2_dev_sim")
        s2.STUDENT_FINAL_MAX_TOKENS = 800
        s2.STUDENT_FINAL_TEMP = 0.6
        r2.stage2_dev_sim = s2
        sys.modules["training.routeA2_train"] = r2
        sys.modules["training.routeA2_train.stage2_dev_sim"] = s2

        class _FakeClient:
            def __init__(self):
                self.seen_seeds = []
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs):
                self.seen_seeds.append(kwargs["seed"])
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="\\boxed{42}"))]
                )

        class _FakeGrader:
            async def grade(self, problem, answer, text):
                return SimpleNamespace(correct=True, llm_called=False, is_unknown=False, technical_failure=False)

        try:
            client = _FakeClient()
            grader = _FakeGrader()
            variants = [
                SimpleNamespace(variant_id="v1", problem="V1", answer="42", p_pre=0.25, n_correct_hybrid=4, b=0.0),
                SimpleNamespace(variant_id="v2", problem="V2", answer="42", p_pre=0.50, n_correct_hybrid=8, b=0.0),
            ]
            auth_var = SimpleNamespace(variant_id="author_transfer", problem="A1", answer="42", p_pre=0.30)

            async def _go():
                self_res = await posttest.run_context_seeded(
                    final_messages=lambda t: [{"role": "user", "content": t}],
                    variants=variants,
                    student_client=client,
                    student_model="student-local",
                    grader=grader,
                    line="self_built",
                    arm="CLEAN-EX-1",
                    source_id="p1",
                    dialogue_idx=0,
                    allocator=lambda vs, total_attempts=16: [8, 8],
                )
                auth_res = await posttest.run_context_seeded(
                    final_messages=lambda t: [{"role": "user", "content": t}],
                    variants=[auth_var],
                    student_client=client,
                    student_model="student-local",
                    grader=grader,
                    line="author",
                    arm="CLEAN-EX-1",
                    source_id="p1",
                    dialogue_idx=0,
                    allocator=lambda vs, total_attempts=16: [16],
                )
                return self_res, auth_res

            self_res, auth_res = asyncio.run(_go())
            self.assertEqual(len(client.seen_seeds), 32)
            self.assertEqual(len(set(client.seen_seeds)), 32)
            rec = posttest.make_record(
                sid="p1",
                arm="CLEAN-EX-1",
                slot=1,
                dialogue_idx=0,
                source_answer="42",
                visible_tokens=512,
                self_variants=variants,
                self_res=self_res,
                auth_entry={"transfer_answer": "42", "pre_solve_rate_transfer_problem": 0.30},
                auth_res=auth_res,
            )
            stats.verify_recorded_seeds([rec])
            stats.verify_recorded_budgets([rec], allocator=lambda vs, total_attempts=16: [8, 8] if len(vs) == 2 else [16])
            self.assertEqual(rec["tech"]["student_calls"], 32)
            self.assertEqual(rec["tech"]["grader_calls"], 32)
            self.assertEqual(rec["tech"]["student_failed"], 0)
            self.assertEqual(rec["tech"]["grader_tech_failed"], 0)
        finally:
            for name, mod in saved.items():
                if mod is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = mod


class TestGpuWaiter(unittest.TestCase):
    def test_snapshot_boundary_499_vs_500_and_apps(self):
        idle_text = "\n".join(f"{i}, 499" for i in range(8))
        snap = waiter.snapshot_from_queries(idle_text, "")
        self.assertTrue(snap["idle"])

        busy_mem = "\n".join(f"{i}, {500 if i == 6 else 0}" for i in range(8))
        self.assertFalse(waiter.snapshot_from_queries(busy_mem, "")["idle"])

        zero_mem = "\n".join(f"{i}, 0" for i in range(8))
        self.assertFalse(waiter.snapshot_from_queries(zero_mem, "12345, 100")["idle"])

    def test_waiter_consecutive_reset_timeout_and_smi_failure(self):
        t = [0.0]
        seq = [True, True, False] + [True] * 10
        idx = [0]

        def q(cmd):
            if cmd == waiter.GPU_QUERY:
                ok = seq[min(idx[0], len(seq) - 1)]
                idx[0] += 1
                return "\n".join(f"{i}, {10 if ok else 900}" for i in range(8))
            return ""

        logs = []
        rc = waiter.run(
            interval_seconds=60,
            required_consecutive=10,
            max_hours=48.0,
            now_fn=lambda: t[0],
            sleep_fn=lambda s: t.__setitem__(0, t[0] + s),
            query_fn=q,
            log_fn=logs.append,
        )
        self.assertEqual(rc, waiter.EXIT_READY)
        self.assertIn("status: T069_WAIT_READY", logs)

        # Timeout
        t2 = [0.0]
        rc_to = waiter.run(
            interval_seconds=3600,
            required_consecutive=10,
            max_hours=2.0,
            now_fn=lambda: t2[0],
            sleep_fn=lambda s: t2.__setitem__(0, t2[0] + s),
            query_fn=lambda cmd: ("\n".join(f"{i}, 900" for i in range(8)) if cmd == waiter.GPU_QUERY else ""),
            log_fn=lambda _: None,
        )
        self.assertEqual(rc_to, waiter.EXIT_TIMEOUT)

        # SMI failure
        rc_err = waiter.run(
            interval_seconds=1,
            max_smi_errors=3,
            now_fn=lambda: 0.0,
            sleep_fn=lambda _: None,
            query_fn=lambda cmd: (_ for _ in ()).throw(RuntimeError("smi down")),
            log_fn=lambda _: None,
        )
        self.assertEqual(rc_err, waiter.EXIT_SMI_FAILED)


class TestEntryScriptAndKit(unittest.TestCase):
    def test_bash_syntax_ok(self):
        proc = subprocess.run(["bash", "-n", str(SCRIPT_PATH)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_cpu_check_missing_input_stops_without_gpu(self):
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ)
            env["PRO5000_BASE"] = td
            env["PRO5000_PY"] = sys.executable
            proc = subprocess.run(
                ["bash", str(SCRIPT_PATH), "--cpu-check-only"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("status: T069_STAGE1_STOP_INPUT_MISSING", proc.stdout)

    def test_wait_already_running_returns_rc3(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "runs" / "t069_clean_explain_v1"
            run_dir.mkdir(parents=True)
            (run_dir / "wait.lock").write_text(str(os.getpid()), encoding="utf-8")
            env = dict(os.environ)
            env["PRO5000_BASE"] = td
            env["PRO5000_PY"] = sys.executable
            proc = subprocess.run(
                ["bash", str(SCRIPT_PATH), "--wait-for-gpus"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 3)
            self.assertIn("status: T069_WAIT_ALREADY_RUNNING", proc.stdout)

    def test_build_kit_manifest_contains_required_modules(self):
        root = Path(__file__).resolve().parents[2]
        rels = build_kit._collect(root)
        for must in (
            "training/t069_clean_explain/t069_core.py",
            "training/t069_clean_explain/t069_clean.py",
            "training/t069_clean_explain/t069_dialogue.py",
            "training/t069_clean_explain/t069_posttest.py",
            "training/t069_clean_explain/t069_checks.py",
            "training/t069_clean_explain/t069_stats.py",
            "training/t069_clean_explain/t069_old_batch.py",
            "training/t069_clean_explain/t069_wait.py",
            "training/t069_clean_explain/t069_stage1.py",
            "training/t069_clean_explain/run_t069_stage1.sh",
            "training/t063_example_homework/t063_core.py",
            "training/t063_example_homework/t063_sft_compare.py",
            "training/t063_example_homework/t063_stage1.py",
            "training/t064_same_batch_sft/t064_core.py",
            "training/t064_same_batch_sft/t064_posttest.py",
            "training/t064_same_batch_sft/t064_dialogue.py",
        ):
            self.assertIn(must, rels)
        for rel in rels:
            self.assertFalse(rel.endswith(".zip"))
            self.assertFalse(rel.endswith(".jsonl"))

    def test_check_clean_stops_raises_exact_status(self):
        base = {
            "summary": {
                "slots_complete": True,
                "raw_valid_slots": 10,
                "raw_valid_missing_close_think": 0,
                "clean_residual_think_tags": 0,
                "excluded_problems": 0,
                "stops": {
                    "slots_incomplete": False,
                    "missing_close_think": False,
                    "residual_think_tag": False,
                    "too_many_excluded": False,
                    "any_stop": False,
                },
            }
        }
        stage1._check_clean_stops(base)
        for key, want_status in (
            ("slots_incomplete", "T069_STOP_SLOTS_INCOMPLETE"),
            ("missing_close_think", "T069_STOP_MISSING_CLOSE_THINK"),
            ("residual_think_tag", "T069_STOP_RESIDUAL_THINK_TAG"),
            ("too_many_excluded", "T069_STOP_TOO_MANY_EXCLUDED"),
        ):
            bad = {"summary": dict(base["summary"], stops=dict(base["summary"]["stops"], **{key: True, "any_stop": True}))}
            with self.assertRaises(stage1.StageStop) as cm:
                stage1._check_clean_stops(bad)
            self.assertEqual(cm.exception.status, want_status)



    def test_combine_unified_exclusions_caps_at_10(self):
        sids = [f"p{i}" for i in range(20)]
        # 6 excluded by pairing + 5 excluded by empty variants (1 overlap -> 10 total -> OK)
        r10 = stage1.combine_unified_exclusions(
            all_sids=sids,
            excluded_by_pairing=[f"p{i}" for i in range(6)],
            excluded_by_empty_variants=[f"p{i}" for i in range(5, 10)],
        )
        self.assertEqual(len(r10["excluded_combined"]), 10)
        self.assertFalse(r10["too_many_excluded"])
        self.assertEqual(len(r10["included_sids"]), 10)

        # 6 + 5 disjoint -> 11 total -> STOP!
        r11 = stage1.combine_unified_exclusions(
            all_sids=sids,
            excluded_by_pairing=[f"p{i}" for i in range(6)],
            excluded_by_empty_variants=[f"p{i}" for i in range(6, 11)],
        )
        self.assertEqual(len(r11["excluded_combined"]), 11)
        self.assertTrue(r11["too_many_excluded"])


if __name__ == "__main__":
    unittest.main()
