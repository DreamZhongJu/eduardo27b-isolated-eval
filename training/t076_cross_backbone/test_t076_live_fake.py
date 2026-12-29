"""End-to-end tests of the formal entry (`runner.main` -> `_run_live`) as a subprocess against loopback fakes.

Synthetic data only; no GPU, no model, no hashing of real files. Needs three read-only local paths:
  T076_EDUARDO_SRC   EduardoRL source root (package `eduardo`)
  T076_VENDOR_MATH   vendored math_verify 0.8.0 / latex2sympy2_extended 1.10.2 / sympy / antlr4
  T076_MPMATH_DIR    an installed `mpmath` package directory
Run each class in its own process to finish sooner; every class builds its own temporary tree.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional
import unittest
from unittest.mock import patch

from training.t076_cross_backbone.synthetic_pro5000 import (
    JUDGE,
    STUDENT,
    TUTORS,
    FakeServices,
    build_tree,
    replaced_file,
)
from training.t076_cross_backbone.weight_locks import dev100_data_paths

REPO = Path(__file__).resolve().parents[2]
NEEDED_ENV = ("T076_EDUARDO_SRC", "T076_VENDOR_MATH", "T076_MPMATH_DIR")
MODE = ["--pretest-evidence-mode", "raw_and_report"]
TAG_RE = re.compile(r"think>|cs_bsp|\[(?:spine|state|phase|plan)\]", re.I)


@unittest.skipUnless(all(os.environ.get(k) for k in NEEDED_ENV), f"set {', '.join(NEEDED_ENV)}")
class _LiveCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="t076live_")
        cls.tree = build_tree(
            Path(cls._td.name) / "base",
            vendor_math=Path(os.environ["T076_VENDOR_MATH"]),
            mpmath_dir=Path(os.environ["T076_MPMATH_DIR"]),
        )
        cls.base = cls.tree["base"]
        cls.legacy_before = cls._legacy_state()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()
        assert not Path(cls._td.name).exists()

    @classmethod
    def _legacy_state(cls) -> list[tuple[str, int, int]]:
        return sorted(
            (str(p.relative_to(cls.base)), p.stat().st_size, p.stat().st_mtime_ns)
            for p in cls.tree["legacy"].rglob("*") if p.is_file()
        )

    def tearDown(self) -> None:
        self.assertEqual(self._legacy_state(), self.legacy_before, "old v1 run directory was touched")

    def run_dir(self, name: str) -> Path:
        return self.base / "runs" / "t076_cross_backbone_v9" / name

    def _cmd(self, svc: FakeServices, run_dir: Path, extra: list[str], concurrency: int) -> list[str]:
        t = self.tree
        return [
            sys.executable, "-B", "-m", "training.t076_cross_backbone.runner", "--mode", "smoke",
            "--base", str(self.base), "--run-dir", str(run_dir),
            "--qwen38-dir", str(t["qwen38"]), "--eduardo-dir", str(t["eduardo"]),
            "--qwen4-dir", str(t["qwen4"]), "--student-dir", str(t["student"]),
            "--base-env-dir", str(t["env"]), "--isolated-site-dir", str(t["iso"]),
            "--qwen38-api-bases", svc.url(TUTORS[0]), "--eduardo-api-bases", svc.url(TUTORS[1]),
            "--student-api-bases", svc.url(STUDENT), "--qwen4-api-base", svc.url(JUDGE),
            "--concurrency", str(concurrency), *extra,
        ]

    def _env(self) -> dict[str, str]:
        site = self.tree["env"] / "lib" / "python3.12" / "site-packages"
        path = [REPO, REPO / "training" / "a_group_pro5000", os.environ["T076_EDUARDO_SRC"], site, self.tree["iso"]]
        keep = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
        return {**keep, "PYTHONPATH": ":".join(map(str, path)), "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1",
                "HF_HUB_OFFLINE": "1", "TMPDIR": self._td.name}

    def start(self, svc: FakeServices, run_dir: Path, extra: Optional[list[str]] = None, concurrency: int = 12) -> subprocess.Popen:
        return subprocess.Popen(
            self._cmd(svc, run_dir, MODE if extra is None else extra, concurrency),
            cwd=REPO, env=self._env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )

    def finish(self, p: subprocess.Popen) -> tuple[int, dict[str, str], str]:
        out, _ = p.communicate(timeout=240)
        fields = dict(ln.split(": ", 1) for ln in out.splitlines() if re.match(r"[a-zA-Z0-9_]+: ", ln))
        return p.returncode, fields, out

    def run_live(self, svc: FakeServices, run_dir: Path, extra: Optional[list[str]] = None, concurrency: int = 12):
        return self.finish(self.start(svc, run_dir, extra, concurrency))

    @staticmethod
    def rows(run_dir: Path) -> list[dict[str, Any]]:
        p = run_dir / "transcripts" / "t076_smoke_qwen38_eduardo_group_slots.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []

    @staticmethod
    def doc(run_dir: Path, what: str) -> dict[str, Any]:
        return json.loads((run_dir / f"t076_smoke_qwen38_eduardo_group_{what}.json").read_text())

    def assert_bad_rescue_stops(self, svc, rd, arm, calls, kind, count):
        path = rd / "t076_smoke_qwen38_eduardo_group_monitor_history.json"
        history = self.doc(rd, "monitor_history")
        h = history["arms"][arm]
        self.assertEqual((h["calls"], h["retries"], h["raw_attempt_failures"]), (calls, 0, 0))
        h["raw_attempt_failures"] = h["rescued_retries"] = h["rescued_by_kind"][kind] = count
        with self.subTest(arm=arm, calls=calls, kind=kind), replaced_file(path, json.dumps(history).encode()):
            before = {p: p.stat().st_ctime_ns for p in [rd, *rd.rglob("*")]}
            # Every restart is a fresh subprocess. Count even the GET /models connections.
            with patch.object(ThreadingHTTPServer, "process_request", autospec=True,
                              side_effect=ThreadingHTTPServer.process_request) as requests:
                rc, f, out = self.run_live(svc, rd, concurrency=1)
            self.assertEqual((rc, f["status"]), (2, "T076_HARD_STOP_MONITOR_HISTORY_CORRUPT"), out[-1000:])
            requests.assert_not_called()
            self.assertEqual({p: p.stat().st_ctime_ns for p in [rd, *rd.rglob("*")]}, before)

    def wait_rows_and_failure(self, p: subprocess.Popen, run_dir: Path, n: int) -> None:
        """Until `n` slots have landed AND one final failure is on disk (the judge needs 3 attempts for that)."""
        path = run_dir / "transcripts" / "t076_smoke_qwen38_eduardo_group_slots.jsonl"
        end = time.monotonic() + 120
        while time.monotonic() < end and p.poll() is None:
            if path.is_file() and path.read_bytes().count(b"\n") >= n:
                if any(h["final_failures"] for h in self.doc(run_dir, "monitor_history")["arms"].values()):
                    return
            time.sleep(0.01)
        self.fail(f"runner did not land {n} slots in time: {p.stdout.read()[-2000:] if p.poll() is not None else ''}")

    def assert_closed(self, run_dir: Path, rc: int, f: dict[str, str], out: str) -> dict[str, Any]:
        self.assertEqual(rc, 0, out[-3000:])
        self.assertEqual(f["status"], "T076_SMOKE_QWEN38_EDUARDO_GROUP_OK")
        s = self.doc(run_dir, "summary")
        rec = s["reconciliation"]
        self.assertTrue(rec["closed_ok"])
        self.assertEqual(rec["observed_unique_slots"], 12)
        self.assertEqual(rec["observed_posttest_attempts"], rec["planned_posttest_attempts"])
        self.assertGreater(rec["planned_posttest_attempts"], 0)
        for k in rec:
            if k.endswith("_count") and k != "raw_records_count":
                self.assertEqual(rec[k], 0, k)
        rows = self.rows(run_dir)
        self.assertEqual(len({(r["problem_id"], r["arm_id"], r["rollout_idx"]) for r in rows}), 12)
        self.assertEqual(Counter(r["arm_id"] for r in rows), {a: 3 for a in ("C1", "C2", "C3", "A4")})
        for r in rows:
            for seg in r["timing_segments"]:
                a, b = (datetime.fromisoformat(seg[k]) for k in ("started_utc", "ended_utc"))
                self.assertEqual(a.utcoffset().total_seconds(), 0)
                self.assertLessEqual(a, b)
                self.assertGreaterEqual(seg["elapsed_s"], 0)
            self.assertIsInstance(r["ever_solved"], bool)
        # Slot rows and arm totals come from the same events
        hist = self.doc(run_dir, "monitor_history")["arms"]
        for arm, h in hist.items():
            self.assertGreaterEqual(h["calls"], sum(r["history_calls"] for r in rows if r["arm_id"] == arm))
        return s


class TestLiveHappyPath(_LiveCase):
    def test_full_12_slots_close_then_restart_costs_nothing(self) -> None:
        rd = self.run_dir("happy")
        with FakeServices() as svc:
            rc, f, out = self.run_live(svc, rd)
            s = self.assert_closed(rd, rc, f, out)
            # Evidence: all three checks, and the stated limit
            self.assertEqual(f["pretest_evidence_mode"], "raw_and_report")
            for g in ("base", "raw_keys", "raw_answers", "report"):
                self.assertEqual(f[f"pretest_evidence_{g}"], "ok")
            self.assertIn("即使全部对上也证明不了当时用的是哪份学生权重和分词器", f["pretest_same_source_gap"])
            self.assertEqual(f["pretest_same_source_proven"], "False")
            # Memory: C3 only, four lines, from turn 2
            for arm, gm in s["grading_and_memory"].items():
                self.assertEqual(gm["memory_turn1_injected"], 0)
                self.assertGreater(gm["memory_turn2plus_turns"], 0)
                want = gm["memory_turn2plus_turns"] if arm == "C3" else 0
                self.assertEqual(gm["memory_turn2plus_injected"], want, arm)
                self.assertEqual(gm["memory_turn2plus_four_lines"], want, arm)
                # Both verdict sources in posttest and classroom
                self.assertTrue({"rule", "llm"} <= set(gm["posttest_grade_sources"]), gm)
                self.assertTrue({"rule", "llm"} <= set(gm["classroom_grade_sources"]), gm)
            self.assertTrue(any(x["correct"] for r in self.rows(rd) for v in r["posttest_samples"].values() for x in v))
            # Timing report
            self.assertEqual(len(s["timing"]["slots"]), 12)
            self.assertEqual(s["timing"]["c3_a4_start_gap_s"]["valid_n"], 3)
            # Nothing failed; every student request was checked and clean
            self.assertEqual((f["failures"], f["raw_attempt_failures"], f["rescued_retries"]), ("0", "0", "0"))
            sent = svc.model_calls["classroom"] + svc.model_calls["posttest"]
            self.assertEqual(int(f["student_requests_checked"]), sent)
            self.assertFalse([p for p in svc.student_payloads if TAG_RE.search(p)])
            self.assertEqual(f["client_max_retries"], "0 timeouts_s: tutor=600 student=300 judge=300")
            # Imports came from the required places
            pk = s["preflight"]["grading_packages"]["packages"]
            self.assertTrue(pk["math-verify"]["import_path"].startswith(str(self.tree["env"])))
            self.assertTrue(pk["latex2sympy2"]["import_path"].startswith(str(self.tree["iso"])))
            print(out[out.index("[t076] mode="):])

            before = Counter(svc.model_calls)
            rc2, f2, out2 = self.run_live(svc, rd)
            self.assert_closed(rd, rc2, f2, out2)
            self.assertEqual(svc.model_calls, before)
            self.assertEqual(f2["calls"], f["calls"])
            self.assert_bad_rescue_stops(svc, rd, "C1", 258, "dialogue_rerun", 1)
            ports = svc.ports()
        for port in ports:
            with socket.socket() as sk:
                self.assertNotEqual(sk.connect_ex(("127.0.0.1", port)), 0, "fake server port still open")


class TestLiveGates(_LiveCase):
    """Every refusal happens before any model call and exits with 2."""

    def refuse(self, svc: FakeServices, status: str, needle: str, extra: Optional[list[str]] = None) -> None:
        rd = self.run_dir(f"gate_{len(list((self.base / 'runs').rglob('*')))}")
        rc, f, out = self.run_live(svc, rd, extra)
        self.assertEqual((rc, f.get("status"), f.get("rc")), (2, status, "2"), out[-2000:])
        self.assertIn(needle, out)
        self.assertEqual(sum(svc.model_calls.values()), 0)
        self.assertEqual(self.rows(rd), [])

    def test_unsafe_outputs_never_reach_services(self) -> None:
        rd = self.run_dir("unsafe")
        rd.mkdir(parents=True)
        old = self.tree["legacy"]
        outside = self.base / "runs" / "other_r1"

        def state():
            return {p: p.lstat().st_ctime_ns for p in [self.base, *self.base.rglob("*")]}

        with FakeServices() as svc:
            def refused(run):
                before = state()
                rc, f, out = self.run_live(svc, run)
                self.assertEqual(rc, 2, out[-1000:])
                self.assertIn(f["status"], ("T076_HARD_STOP_LEGACY_RUN_DIR", "T076_HARD_STOP_INVALID_PATH"))
                self.assertEqual(state(), before)
                self.assertFalse(svc.model_calls)

            refused(outside)
            for suffix in ("summary.json.tmp", "monitor_history.json.tmp"):
                link = rd / f"t076_smoke_qwen38_eduardo_group_{suffix}"
                for target in (old / "stage1_smoke" / "kept_00.txt", old / "absent"):
                    link.symlink_to(target)
                    refused(rd)
                    link.unlink()
            self.assertFalse(outside.exists())
            self.assertFalse((old / "absent").exists())

    def test_bad_pretest_never_echoes_ids_or_values(self) -> None:
        path = dev100_data_paths(self.base)["pretest_ckpt"]
        raw = path.read_bytes().replace(b"syn000", b"SENTINEL_ID", 1)
        with FakeServices() as svc:
            for val in (b"15", b'"SENTINEL_VALUE"'):
                bad = raw.replace(b'"k_samples":16', b'"k_samples":' + val, 1)
                self.assertNotEqual(bad, raw)
                with replaced_file(path, bad):
                    rc, f, out = self.run_live(svc, self.run_dir("bad_pretest"))
                    self.assertEqual((rc, f["status"]), (2, "T076_HARD_STOP_PRETEST_OR_DATA"))
                    self.assertNotRegex(out, "SENTINEL|Traceback")
            self.assertFalse(svc.model_calls)

    def test_refusals(self) -> None:
        paths = dev100_data_paths(self.base)
        author = json.loads(paths["author_lookup"].read_text())
        items = sorted((paths["pretest_ckpt"].parent / "items").iterdir())
        item = json.loads(items[0].read_text())
        item["responses"][0]["correct"] ^= 1
        item["responses"][0]["status"] = "correct" if item["responses"][0]["correct"] else "incorrect"
        ckpt = paths["pretest_ckpt"].read_bytes()
        tmpl = self.tree["qwen38"] / "chat_template.jinja"
        with FakeServices() as svc:
            not_selected = "T076_PRETEST_EVIDENCE_MODE_NOT_SELECTED"
            for extra in ([], ["--pretest-evidence-mode", "legacy_report"], ["--pretest-evidence-mode", "both"]):
                self.refuse(svc, not_selected, "raw_and_report", extra)

            data = "T076_HARD_STOP_PRETEST_OR_DATA"
            with replaced_file(items[0], json.dumps(item).encode()):  # check 2: one flipped original answer
                self.refuse(svc, data, "recount_differences")
            with replaced_file(items[0], None):  # check 1: one original missing
                self.refuse(svc, data, "items_valid")
            with replaced_file(paths["pretest_ckpt"], ckpt.replace(b'"student_failed":0', b'"student_failed":1', 1)):
                self.refuse(svc, data, "t051_failures")  # check 3
            with replaced_file(paths["author_lookup"], json.dumps(dict(list(author.items())[:99])).encode()):
                old = self.base / "runs" / "t045_ladder_dev46" / "author_transfer_lookup.json"
                old.parent.mkdir()
                old.write_text(json.dumps(author))  # the tempting old mapping must not be used
                self.refuse(svc, data, "author mapping must cover exactly 100")

            key = next(iter(author))
            duplicate = "{" + json.dumps(key) + ":" + json.dumps(author[key]) + "," + json.dumps(author)[1:]
            with replaced_file(paths["author_lookup"], duplicate.encode()):
                self.refuse(svc, data, "author mapping invalid")
            null_answer = {**author, key: {**author[key], "transfer_answer": None}}
            with replaced_file(paths["author_lookup"], json.dumps(null_answer).encode()):
                self.refuse(svc, data, "bad_entries=1")

            locks = "T076_HARD_STOP_WEIGHT_OR_TEMPLATE_LOCK"
            raw = tmpl.read_bytes()
            with replaced_file(tmpl, raw.replace(b"<think>\\n\\n</think>", b"<think>\\n \\n</think>")[: len(raw) - 3] + b"x#}"):
                self.refuse(svc, locks, "do not re-download")

            wrong_iso = self.base / "elsewhere" / "deps_l2s154" / "site"
            wrong_iso.mkdir(parents=True)
            self.refuse(svc, "T076_GRADING_PACKAGES_FAILED", "isolated_site_dir must be the designated site",
                        [*MODE, "--isolated-site-dir", str(wrong_iso)])
            self.refuse(svc, "T076_HARD_STOP_LEGACY_RUN_DIR", "refusing to write",
                        [*MODE, "--run-dir", str(self.tree["legacy"] / "stage1_smoke")])
            self.refuse(svc, "T076_HARD_STOP_SERVICE_ROUTING", "routing mismatch",
                        [*MODE, "--qwen4-api-base", svc.url(STUDENT)])


class _LeakCase(_LiveCase):
    arm = ""
    visible = "[Spine] 1) read\nTry step 1."

    def check_leak(self) -> None:
        rd = self.run_dir(f"leak_{self.arm}")

        def fault(role: str, info: dict[str, Any]):
            if role == "tutor" and info["arm"] == self.arm and info["turn"] == 1:
                return "text", f"plan</think>\n\n{self.visible}"
            return None

        with FakeServices(fault) as svc:
            rc, f, out = self.run_live(svc, rd)
            self.assertEqual((rc, f["status"]), (2, "T076_HARD_STOP_PRIVATE_TAG_LEAK"), out[-2000:])
            # The tagged content never reached the student service
            self.assertFalse([p for p in svc.student_payloads if TAG_RE.search(p)])
            # Not a technical failure, not a student failure, no retry
            self.assertEqual((f["failures"], f["raw_attempt_failures"], f["rescued_retries"]), ("0", "0", "0"))
            self.assertNotIn(self.arm, {r["arm_id"] for r in self.rows(rd)})
            self.assertLess(len(self.rows(rd)), 12)
            hist = self.doc(rd, "monitor_history")
            self.assertEqual(hist["abort_kind"], "private_tag_leak")
            inc = hist["incidents"][0]
            self.assertEqual((inc["arm_id"], inc["stage"], inc["role"]), (self.arm, "student_interaction", "user"))
            self.assertNotIn("Try step 1", json.dumps(hist))
            # A restart does not clear it and sends nothing
            before = Counter(svc.model_calls)
            rc2, f2, out2 = self.run_live(svc, rd)
            self.assertEqual((rc2, f2["status"]), (2, "T076_HARD_STOP_PRIVATE_TAG_LEAK"), out2[-2000:])
            self.assertEqual(svc.model_calls, before)


class TestLiveLeakC1(_LeakCase):
    arm = "C1"

    def test_zero_slots_missing_history_or_cleared_incidents_never_retry(self) -> None:
        rd = self.run_dir("zero_slots")
        path = rd / "t076_smoke_qwen38_eduardo_group_monitor_history.json"
        with FakeServices(lambda role, info: ("text", f"plan</think>\n\n{self.visible}") if role == "tutor" else None) as svc:
            rc, f, out = self.run_live(svc, rd, concurrency=1)
            self.assertEqual((rc, f["status"]), (2, "T076_HARD_STOP_PRIVATE_TAG_LEAK"), out[-1000:])
            self.assertEqual(self.rows(rd), [])
            self.assertEqual(svc.model_calls, {"tutor": 1})
            self.assertTrue(self.doc(rd, "summary")["private_tag_incidents"])
            before = {p: p.stat().st_ctime_ns for p in [rd, *rd.rglob("*")]}
            rc, f, out = self.run_live(svc, rd, [*MODE, "--group", "all"], concurrency=1)
            self.assertEqual((rc, f["status"]), (2, "T076_HARD_STOP_PRIVATE_TAG_LEAK"), out[-1000:])
            self.assertEqual({p: p.stat().st_ctime_ns for p in [rd, *rd.rglob("*")]}, before)
            self.assertEqual(svc.model_calls, {"tutor": 1})
            self.assert_bad_rescue_stops(svc, rd, "C2", 0, "dialogue_request", 1)
            self.assert_bad_rescue_stops(svc, rd, "C1", 1, "judge_internal", 3)
            self.assert_bad_rescue_stops(svc, rd, "C1", 1, "dialogue_rerun", 1)
            data = self.doc(rd, "monitor_history")
            for content in (None, json.dumps({**data, "incidents": []}).encode()):
                with replaced_file(path, content):
                    before = {p: p.stat().st_ctime_ns for p in [rd, *rd.rglob("*")]}
                    rc, f, out = self.run_live(svc, rd, concurrency=1)
                    self.assertEqual((rc, f["status"]), (2, "T076_HARD_STOP_MONITOR_HISTORY_CORRUPT"), out[-1000:])
                    self.assertEqual({p: p.stat().st_ctime_ns for p in [rd, *rd.rglob("*")]}, before)
                    self.assertEqual(svc.model_calls, {"tutor": 1})

    def test_leak(self) -> None:
        self.check_leak()


class TestLiveLeakC2(_LeakCase):
    arm = "C2"

    def test_leak(self) -> None:
        self.check_leak()


class TestLiveLeakC3(_LeakCase):
    arm = "C3"
    visible = "[Sp[Sp[Spine]ine]ine] 1) read\nTry step 1."  # survives the frozen cleaning as [Spine]

    def test_leak(self) -> None:
        self.check_leak()


class TestLiveLeakA4(_LeakCase):
    arm = "A4"

    def test_leak(self) -> None:
        self.check_leak()


def _first_classroom_judge_fault(times: Optional[int]):
    """Judge fails for the first classroom answer it sees (`times` attempts, None = always)."""
    state: dict[str, Any] = {"ref": None, "left": times}

    def fault(role: str, info: dict[str, Any]):
        if role != "judge" or not info["problem"].startswith("Original"):
            return None
        ref = info["student_response"][-14:]
        state["ref"] = state["ref"] or ref
        if ref != state["ref"] or state["left"] == 0:
            return None
        if state["left"] is not None:
            state["left"] -= 1
        return "status", 500

    return fault


class TestLiveJudgeFailureResume(_LiveCase):
    def test_final_failure_blocks_then_only_that_turn_is_rejudged(self) -> None:
        rd = self.run_dir("judge")
        with FakeServices(_first_classroom_judge_fault(None)) as svc:
            rc, f, out = self.run_live(svc, rd)
            self.assertEqual((rc, f["status"]), (2, "T076_HARD_STOP_RECONCILE_FAILED"), out[-2000:])
            self.assertEqual((f["dialogue_judge_failed_slots"], f["missing_solve_slots"], f["failures"]), ("1", "1", "1"))
            self.assertEqual(f["comparable_results_valid"], "False")
            bad = [r for r in self.rows(rd) if not r["final_valid"]]
            self.assertEqual(len(bad), 1)
            self.assertIsNone(bad[0]["ever_solved"])
            self.assertIsNone(next(t for t in bad[0]["dialogue_grade_turns"] if t["tech_failed"])["correct"])

            svc.fault = lambda role, info: None
            before = Counter(svc.model_calls)
            rc2, f2, out2 = self.run_live(svc, rd)
            self.assert_closed(rd, rc2, f2, out2)
            self.assertEqual(svc.model_calls - before, Counter({"judge": 1}))
            self.assertEqual(f2["failures"], "1")  # history kept
            done = next(r for r in self.rows(rd) if len(r["timing_segments"]) == 2)
            self.assertEqual(done["messages"], bad[0]["messages"])
            self.assertEqual(done["dialogue_regraded_turns"], bad[0]["dialogue_grader_failed_turns"])
            self.assertEqual(done["history_final_failures"], 1)
            self.assertIs(done["ever_solved"], True)
            self.assertEqual(done["started_utc"], bad[0]["started_utc"])


class TestLiveRescues(_LiveCase):
    def test_batch_judge_and_request_rescues_are_counted_apart(self) -> None:
        rd = self.run_dir("rescues")
        judge_once = _first_classroom_judge_fault(1)
        left = {"tutor": 1, "posttest": 1}

        def fault(role: str, info: dict[str, Any]):
            if left.get(role):
                left[role] -= 1
                return "status", 500
            return judge_once(role, info)

        with FakeServices(fault) as svc:
            rc, f, out = self.run_live(svc, rd)
        self.assert_closed(rd, rc, f, out)
        self.assertEqual(
            {k: f[f"rescued_{k}"] for k in ("dialogue_request", "dialogue_rerun", "posttest_batch", "posttest_sample_retry", "judge_internal")},
            {"dialogue_request": "1", "dialogue_rerun": "0", "posttest_batch": "8", "posttest_sample_retry": "0", "judge_internal": "1"},
        )
        self.assertEqual((f["failures"], f["raw_attempt_failures"], f["rescued_retries"]), ("0", "10", "10"))


class TestLiveCrashResume(_LiveCase):
    def _final_failure_then(self, name: str, stop) -> tuple[Path, FakeServices, int]:
        """Run with one judge final failure, let `stop` break the run after 3 slots; return persisted failures."""
        rd = self.run_dir(name)
        svc = FakeServices(_first_classroom_judge_fault(None), tutor_delay_s=0.3)
        self.addCleanup(svc.__exit__)
        svc.__enter__()
        p = self.start(svc, rd, concurrency=2)
        self.wait_rows_and_failure(p, rd, 3)
        stop(p, rd)
        hist = self.doc(rd, "monitor_history")["arms"]
        failed = sum(h["final_failures"] for h in hist.values())
        self.assertEqual(failed, 1)
        self.assertLess(len(self.rows(rd)), 12)
        svc.fault = lambda role, info: None
        svc.tutor_delay_s = 0.0
        return rd, svc, sum(h["calls"] for h in hist.values())

    def test_unexpected_exception_then_resume_keeps_failures(self) -> None:
        def stop(p: subprocess.Popen, rd: Path) -> None:
            slots = rd / "transcripts" / "t076_smoke_qwen38_eduardo_group_slots.jsonl"
            slots.chmod(0o400)  # the next append raises inside the run
            rc, f, out = self.finish(p)
            slots.chmod(0o600)
            self.assertEqual((rc, f["status"]), (2, "T076_HARD_STOP_UNEXPECTED_ERROR"), out[-2000:])
            self.assertIn("PermissionError", out)

        rd, svc, calls = self._final_failure_then("exception", stop)
        rc, f, out = self.run_live(svc, rd)
        self.assert_closed(rd, rc, f, out)
        self.assertEqual(f["failures"], "1")
        self.assertGreater(int(f["calls"]), calls)

    def test_hard_kill_then_resume_keeps_failures(self) -> None:
        def stop(p: subprocess.Popen, rd: Path) -> None:
            p.send_signal(signal.SIGKILL)
            self.finish(p)

        rd, svc, calls = self._final_failure_then("killed", stop)
        rc, f, out = self.run_live(svc, rd)
        self.assert_closed(rd, rc, f, out)
        self.assertEqual(f["failures"], "1")
        self.assertGreater(int(f["calls"]), calls)


class TestLiveCorruptHistory(_LiveCase):
    def test_corrupt_or_missing_history_stops_without_touching_it(self) -> None:
        rd = self.run_dir("corrupt")
        with FakeServices() as svc:
            rc, f, out = self.run_live(svc, rd)
            self.assert_closed(rd, rc, f, out)
            path = rd / "t076_smoke_qwen38_eduardo_group_monitor_history.json"
            good = path.read_text()
            zeroed = json.loads(good)
            for h in zeroed["arms"].values():
                h["calls"] = 0
            before = Counter(svc.model_calls)
            summary = rd / "t076_smoke_qwen38_eduardo_group_summary.json"
            impossible_stop = {**self.doc(rd, "summary"), "abort_kind": "tech_fail_rate", "abort_reason": "rate"}
            impossible_rescue = json.loads(good)
            arm = impossible_rescue["arms"]["C1"]
            self.assertEqual(arm["raw_attempt_failures"], 0)
            arm["rescued_retries"] = arm["rescued_by_kind"]["dialogue_request"] = 1
            for target, bad in ((summary, impossible_stop), (path, impossible_rescue)):
                with replaced_file(target, json.dumps(bad).encode()):
                    state = {p: p.stat().st_ctime_ns for p in [rd, *rd.rglob("*")]}
                    rc, f, out = self.run_live(svc, rd)
                    self.assertEqual((rc, f["status"]), (2, "T076_HARD_STOP_MONITOR_HISTORY_CORRUPT"), out[-1000:])
                    self.assertEqual(svc.model_calls, before)
                    self.assertEqual({p: p.stat().st_ctime_ns for p in [rd, *rd.rglob("*")]}, state)
            for content in ("", good[: len(good) // 2], "{}", json.dumps(zeroed), None):
                path.unlink() if content is None else path.write_text(content)
                rc, f, out = self.run_live(svc, rd)
                self.assertEqual((rc, f["status"]), (2, "T076_HARD_STOP_MONITOR_HISTORY_CORRUPT"), out[-1500:])
                self.assertEqual(path.read_text() if path.exists() else None, content)
            self.assertEqual(svc.model_calls, before)


if __name__ == "__main__":
    unittest.main()
