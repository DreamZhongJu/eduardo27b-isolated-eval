"""T-064 stage-1 unit tests (cu04, stdlib only): driver helpers, smoke grid,
receipts and the GPU wait decision logic on simulated nvidia-smi output.
"""
from __future__ import annotations

import io
import os
import sys
import unittest
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
_T053_ROOT = os.environ.get("T064_T053_CODE_ROOT")
if _T053_ROOT and _T053_ROOT not in sys.path:
    sys.path.insert(0, _T053_ROOT)
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.t064_same_batch_sft import t064_core as core  # noqa: E402
from training.t064_same_batch_sft import t064_stage1 as stage1  # noqa: E402
from training.t064_same_batch_sft import t064_wait as wait  # noqa: E402

from training.t064_same_batch_sft.test_t064_stage0 import (  # noqa: E402
    _ctx,
    _score_recipe,
)


class TestPhasePaths(unittest.TestCase):
    def test_paths(self) -> None:
        p = stage1.phase_paths(Path("/r"), smoke_tag="tag1")
        self.assertEqual(p["posttest"], Path("/r/posttest/records.jsonl"))
        self.assertEqual(p["summary"], Path("/r/summary.json"))
        self.assertEqual(p["smoke_posttest"], Path("/r/smoke/tag1/posttest_records.jsonl"))

    def test_unsafe_smoke_tag(self) -> None:
        for bad in ("../x", "a/b", "a\\b"):
            with self.assertRaises(ValueError):
                stage1.phase_paths(Path("/r"), smoke_tag=bad)

    def test_smoke_sids(self) -> None:
        sids = ["P9", "P1", "P5", "P2", "P3"]
        self.assertEqual(stage1.select_smoke_sids(sids), ["P1", "P2", "P3"])


class TestContextPlan(unittest.TestCase):
    def setUp(self) -> None:
        self.ctx = _ctx()

    def _plan(self, *, smoke: bool = False) -> dict:
        return stage1.build_context_plan(self.ctx, smoke=smoke, score_fn=_score_recipe)

    def test_full_grid(self) -> None:
        plan = self._plan()
        p1 = plan["P1"]
        labels = [(c["arm"], c["dialogue_idx"]) for c in p1]
        self.assertIn((core.PA0_ARM, 0), labels)
        self.assertIn((core.PA3_ARM, 0), labels)
        self.assertIn((core.EX_1_ARM, 0), labels)
        self.assertIn((core.PICK_A_ARM, 0), labels)
        self.assertIn((core.PICK_S_ARM, 0), labels)
        self.assertEqual(sum(1 for c in p1 if c["arm"] == core.SFT_ARM), 4)
        self.assertEqual(sum(1 for c in p1 if c["arm"] == core.C3_ARM), 4)

    def test_picked_text_and_label(self) -> None:
        plan = self._plan()
        pick_a = next(c for c in plan["P1"] if c["arm"] == core.PICK_A_ARM)
        pick_s = next(c for c in plan["P1"] if c["arm"] == core.PICK_S_ARM)
        self.assertEqual(pick_a["picked_arm"], "EX-2")
        self.assertEqual(pick_a["note"], "exp two P1")
        self.assertEqual(pick_s["picked_arm"], "EX-3")
        self.assertEqual(pick_s["note"], "exp three P1")

    def test_smoke_uses_dialogue_zero_only(self) -> None:
        plan = self._plan(smoke=True)
        sft = [c for c in plan["P1"] if c["arm"] == core.SFT_ARM]
        self.assertEqual([c["dialogue_idx"] for c in sft], [0])
        self.assertEqual(len(plan["P1"]), 7)

    def test_missing_picked_explanation_stops(self) -> None:
        self.ctx["rejudge"][0]["explanations"].pop("EX-2")
        with self.assertRaises(stage1.StageStop) as ctx:
            self._plan()
        self.assertEqual(ctx.exception.status, "T064_STOP_PICK_EXPLANATION_MISSING")

    def test_missing_dialogue_stops(self) -> None:
        self.ctx["dialogues"][core.C3_ARM].pop("P1")
        with self.assertRaises(stage1.StageStop) as ctx:
            self._plan()
        self.assertEqual(ctx.exception.status, "T064_STOP_DIALOGUE_MISSING")

    def test_ex1_absent_is_fine(self) -> None:
        self.ctx["rejudge"][0]["explanations"].pop("EX-1")
        plan = self._plan()
        self.assertNotIn(core.EX_1_ARM, {c["arm"] for c in plan["P1"]})


class TestInputReceipt(unittest.TestCase):
    def test_receipt_counts_and_no_leak(self) -> None:
        ctx = _ctx()
        ctx["input_sha256"] = {"val_parquet": "a" * 64}
        lines = stage1._input_receipt(ctx, score_fn=_score_recipe)
        self.assertEqual(lines["problems"], 2)
        self.assertEqual(lines["same_pick_problems"], 1)
        self.assertEqual(lines[f"{core.SFT_ARM}_dialogues_total"], 8)
        self.assertEqual(lines[f"{core.SFT_ARM}_problems_not_4"], 0)
        core.assert_no_text_leak(lines)

    def test_receipt_format(self) -> None:
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            stage1.receipt("T064_INPUTS_OK", 0, calls=0, failures=0, problems=94)
        finally:
            sys.stdout = old
        text = buf.getvalue().splitlines()
        self.assertEqual(text[0], "status: T064_INPUTS_OK")
        self.assertIn("calls: 0", text)
        self.assertIn("failures: 0", text)
        self.assertIn("problems: 94", text)


class TestMainStopStatuses(unittest.TestCase):
    def _args(self, root: Path) -> list:
        return [
            "--phase", "inputs",
            "--run-dir", str(root / "run"),
            "--t063-run-dir", str(root / "t063"),
            "--val-parquet", str(root / "val.parquet"),
            "--ref-solutions-jsonl", str(root / "ref.jsonl"),
            "--author-lookup-json", str(root / "author.json"),
            "--t053-sft-transcript", str(root / "sft.jsonl"),
            "--t053-c3-transcript", str(root / "c3.jsonl"),
        ]

    def test_missing_input_is_a_status_not_a_traceback(self) -> None:
        from unittest import mock

        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            with mock.patch.object(stage1, "load_inputs", side_effect=FileNotFoundError("x")):
                rc = stage1.main(self._args(Path("/nonexistent")))
        finally:
            sys.stdout = old
        self.assertEqual(rc, 2)
        self.assertIn("status: T064_STOP_INPUT_MISSING", buf.getvalue())

    def test_missing_pin_is_a_status(self) -> None:
        from unittest import mock

        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            with mock.patch.object(stage1, "load_inputs", side_effect=core.InputPinMissing("x")):
                rc = stage1.main(self._args(Path("/nonexistent")))
        finally:
            sys.stdout = old
        self.assertEqual(rc, 2)
        self.assertIn("status: T064_STOP_INPUT_PIN_MISSING", buf.getvalue())


class TestWaitLogger(unittest.TestCase):
    def test_file_logger_writes_each_line_once(self) -> None:
        buf = io.StringIO()
        log = wait._file_logger(buf)
        log("a")
        log("b")
        self.assertEqual(buf.getvalue(), "a\nb\n")


class TestWaitParsing(unittest.TestCase):
    def test_parse_gpu_memory(self) -> None:
        got = wait.parse_gpu_memory("0, 12\n1, 300\n\n2, N/A\n")
        self.assertEqual(got, [(0, 12), (1, 300)])

    def test_parse_compute_apps(self) -> None:
        self.assertEqual(wait.parse_compute_apps(""), [])
        self.assertEqual(wait.parse_compute_apps("1234, 9000"), [("1234", "9000")])

    def _gpu_text(self, mem: int) -> str:
        return "\n".join(f"{i}, {mem}" for i in range(8))

    def test_idle_snapshot(self) -> None:
        snap = wait.snapshot_from_queries(self._gpu_text(100), "")
        self.assertTrue(snap["idle"])

    def test_500_is_not_idle(self) -> None:
        snap = wait.snapshot_from_queries(self._gpu_text(500), "")
        self.assertFalse(snap["idle"])
        snap = wait.snapshot_from_queries(self._gpu_text(499), "")
        self.assertTrue(snap["idle"])

    def test_compute_app_blocks(self) -> None:
        snap = wait.snapshot_from_queries(self._gpu_text(10), "1234, 5000")
        self.assertFalse(snap["idle"])

    def test_missing_card_blocks(self) -> None:
        text = "\n".join(f"{i}, 10" for i in range(7))
        snap = wait.snapshot_from_queries(text, "")
        self.assertFalse(snap["idle"])

    def test_wait_line(self) -> None:
        snap = wait.snapshot_from_queries(self._gpu_text(10), "")
        state = {"consecutive": 3, "required": 10}
        line = wait.format_wait_line(0.0, snap, state)
        self.assertIn("consecutive=3/10", line)
        self.assertIn("apps=0", line)


class TestWaitTracker(unittest.TestCase):
    def test_ten_consecutive_release(self) -> None:
        tr = wait.WaitTracker(required_consecutive=10, max_seconds=48 * 3600)
        decisions = [tr.step(True, t * 60)["decision"] for t in range(10)]
        self.assertEqual(decisions, ["waiting"] * 9 + ["ready"])

    def test_busy_resets_counter(self) -> None:
        tr = wait.WaitTracker(required_consecutive=10, max_seconds=48 * 3600)
        for t in range(9):
            tr.step(True, t * 60)
        st = tr.step(False, 9 * 60)
        self.assertEqual(st["consecutive"], 0)
        self.assertEqual(st["decision"], "waiting")
        for t in range(10, 20):
            st = tr.step(True, t * 60)
        self.assertEqual(st["decision"], "ready")

    def test_timeout(self) -> None:
        tr = wait.WaitTracker(required_consecutive=10, max_seconds=120)
        tr.step(True, 0)
        st = tr.step(True, 121)
        self.assertEqual(st["decision"], "timeout")

    def test_ready_wins_at_deadline(self) -> None:
        tr = wait.WaitTracker(required_consecutive=2, max_seconds=60)
        tr.step(True, 0)
        st = tr.step(True, 60)
        self.assertEqual(st["decision"], "ready")


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += float(seconds)


class TestWaitLoop(unittest.TestCase):
    def _gpu_text(self, mem: int) -> str:
        return "\n".join(f"{i}, {mem}" for i in range(8))

    def test_release_after_ten_polls(self) -> None:
        clock = _Clock()
        logs: list = []
        rc = wait.run(
            interval_seconds=60,
            required_consecutive=10,
            max_hours=48,
            heartbeat_seconds=600,
            now_fn=clock.now,
            sleep_fn=clock.sleep,
            query_fn=lambda cmd: (self._gpu_text(100) if cmd is wait.GPU_QUERY else ""),
            log_fn=logs.append,
        )
        self.assertEqual(rc, wait.EXIT_READY)
        self.assertEqual(len([s for s in clock.sleeps if s == 60]), 9)
        self.assertTrue(any("T064_WAIT_READY" in line for line in logs))
        self.assertGreaterEqual(len([l for l in logs if l.startswith("time=")]), 2)

    def test_timeout_exit(self) -> None:
        clock = _Clock()
        logs: list = []
        rc = wait.run(
            interval_seconds=60,
            required_consecutive=10,
            max_hours=0.02,  # 72 s
            heartbeat_seconds=600,
            now_fn=clock.now,
            sleep_fn=clock.sleep,
            query_fn=lambda cmd: (self._gpu_text(500) if cmd is wait.GPU_QUERY else ""),
            log_fn=logs.append,
        )
        self.assertEqual(rc, wait.EXIT_TIMEOUT)
        self.assertTrue(any("T064_WAIT_TIMEOUT" in line for line in logs))

    def test_persistent_smi_errors_exit(self) -> None:
        clock = _Clock()
        logs: list = []

        def broken(cmd: Sequence[str]) -> str:
            raise RuntimeError("nvidia-smi missing")

        rc = wait.run(
            interval_seconds=1,
            required_consecutive=10,
            max_hours=48,
            heartbeat_seconds=600,
            max_smi_errors=3,
            now_fn=clock.now,
            sleep_fn=clock.sleep,
            query_fn=broken,
            log_fn=logs.append,
        )
        self.assertEqual(rc, wait.EXIT_SMI_FAILED)
        self.assertTrue(any("T064_WAIT_SMI_FAILED" in line for line in logs))

    def test_busy_then_release(self) -> None:
        clock = _Clock()
        logs: list = []
        polls = {"n": 0}

        def query(cmd: Sequence[str]) -> str:
            if cmd is wait.GPU_QUERY:
                polls["n"] += 1
                # first 12 polls busy, then free
                return self._gpu_text(9000 if polls["n"] <= 12 else 100)
            return ""

        rc = wait.run(
            interval_seconds=60,
            required_consecutive=3,
            max_hours=48,
            heartbeat_seconds=600,
            now_fn=clock.now,
            sleep_fn=clock.sleep,
            query_fn=query,
            log_fn=logs.append,
        )
        self.assertEqual(rc, wait.EXIT_READY)
        self.assertEqual(polls["n"], 15)


class TestLoadInputsTypes(unittest.TestCase):
    def test_load_inputs_hands_paths_to_the_t063_loader(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        captured = {}

        def fake_loader(ns):
            captured["ns"] = ns
            return {
                "problems": {},
                "sids": [],
                "ref_solutions": {},
                "author_lookup": {},
                "val_parquet_sha256": "",
                "ref_solutions_sha256": "",
            }

        args = SimpleNamespace(
            run_dir="/r", num_problems=100, seed=42, expect_problems=94,
            val_parquet="/vp.parquet", ref_solutions_jsonl="/ref.jsonl",
            author_lookup_json="/auth.json", t063_run_dir="/t063",
            t053_sft_transcript="/sft.jsonl", t053_c3_transcript="/c3.jsonl",
        )
        with mock.patch(
            "training.t063_example_homework.t063_stage1._load_inputs",
            side_effect=fake_loader,
        ), mock.patch.object(stage1.core, "read_jsonl", return_value=[]), \
           mock.patch.object(stage1.core, "load_t053_dialogues", return_value={}), \
           mock.patch.object(stage1.core, "verify_input_hashes", return_value={}):
            stage1.load_inputs(args)
        ns = captured["ns"]
        self.assertIsInstance(ns.val_parquet, Path)
        self.assertIsInstance(ns.ref_solutions_jsonl, Path)
        self.assertIsInstance(ns.author_lookup_json, Path)
        self.assertIsInstance(ns.run_dir, Path)


class TestKitManifest(unittest.TestCase):
    def test_manifest_covers_t063_runtime_imports(self) -> None:
        from training.t064_same_batch_sft import build_kit

        joined = " ".join(build_kit.T063_FILES)
        for mod in (
            "t063_core",
            "t063_posttest",
            "t063_stats",
            "t063_sft_compare",
            "t063_explain",
            "t063_stage1",
        ):
            self.assertIn(f"training/t063_example_homework/{mod}.py", joined)


class TestChecksPhase(unittest.TestCase):
    _SCAN_OK = {
        "calls": 100,
        "dialogue_fallback_count": 0,
        "dialogue_fallback_rate": 0.0,
        "limit": 0.01,
        "stop": False,
    }
    _OLD_OK = {
        "old_batch_cross_minus_sft": 0.1463,
        "old_batch_sft_self_mean": 0.2794,
        "old_batch_n": 94,
        "old_batch_ok": True,
    }

    def _run(self, scan: dict, old: dict) -> tuple:
        from unittest import mock

        ns = stage1.build_arg_parser().parse_args(
            [
                "--phase", "checks",
                "--run-dir", "/nonexistent/run",
                "--t063-run-dir", "/nonexistent/t063",
                "--val-parquet", "/nonexistent/val.parquet",
                "--ref-solutions-jsonl", "/nonexistent/ref.jsonl",
                "--author-lookup-json", "/nonexistent/author.json",
                "--t053-sft-transcript", "/nonexistent/sft.jsonl",
                "--t053-c3-transcript", "/nonexistent/c3.jsonl",
            ]
        )
        ctx = {
            "problems": {},
            "sids": [],
            "dialogues": {},
            "author_lookup": {},
            "t063_posttest_records": [],
            "t053_rows": [],
        }
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            with mock.patch.object(stage1, "load_inputs", return_value=ctx), \
                 mock.patch.object(stage1.checks, "scan_dialogue_fallback", return_value=scan), \
                 mock.patch.object(stage1.checks, "recompute_old_batch_from_inputs", return_value=old):
                rc = stage1._phase_checks(ns)
        finally:
            sys.stdout = old_stdout
        return rc, buf.getvalue()

    def test_pass_prints_both_numbers(self) -> None:
        rc, out = self._run(self._SCAN_OK, self._OLD_OK)
        self.assertEqual(rc, 0)
        self.assertIn("status: T064_CHECKS_OK", out)
        self.assertIn("dialogue_fallback_count: 0", out)
        self.assertIn("old_batch_cross_minus_sft: 0.1463", out)

    def test_fallback_over_limit_stops(self) -> None:
        scan = dict(self._SCAN_OK)
        scan.update({"dialogue_fallback_count": 2, "dialogue_fallback_rate": 0.02, "stop": True})
        rc, out = self._run(scan, self._OLD_OK)
        self.assertEqual(rc, 2)
        self.assertIn("status: T064_STOP_DIALOGUE_FALLBACK", out)

    def test_old_batch_mismatch_stops(self) -> None:
        old = dict(self._OLD_OK)
        old.update({"old_batch_cross_minus_sft": 0.14, "old_batch_ok": False})
        rc, out = self._run(self._SCAN_OK, old)
        self.assertEqual(rc, 2)
        self.assertIn("status: T064_STOP_OLD_BATCH_MISMATCH", out)


if __name__ == "__main__":
    unittest.main()
