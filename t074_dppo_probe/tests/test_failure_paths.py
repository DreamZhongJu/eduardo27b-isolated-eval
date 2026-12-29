"""Errors that cross Ray (R10) and the watchdog + release process outside Ray (R11)."""
from __future__ import annotations

import json
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from t074_dppo_probe.constants import GPU_MEM_STOP_MIB
from t074_dppo_probe.launch_orchestrator import LaunchOrchestrator, LaunchPaths, LaunchTimeouts, find_run_processes
from t074_dppo_probe.no_write_guard import CheckpointSaveForbiddenError, prepare_isolated_layout
from t074_dppo_probe.probe_trainer_entry import classify_exception, record_failure_outside_fit
from t074_dppo_probe.resource_watchdog import (
    ResourceSnapshot, ResourceThresholdStopError, WatchdogLimits, make_live_snapshot_collector, read_step_elapsed)
from t074_dppo_probe.sanitize_guard import PrivateTagLeakError, StudentUnclosedTagStopError
from t074_dppo_probe.verification_probes import (
    GradClipVerificationError, NonFiniteOrSkippedUpdateError, ProbeStopError, WeightSyncVerificationError, ZeroAdvantageStop)

ERRORS = [
    ProbeStopError("clip_norm_mismatch", "m", details={"a": 1}),
    ZeroAdvantageStop(minibatch_idx=1, step=2),
    GradClipVerificationError("clip_norm_mismatch", "m"),
    NonFiniteOrSkippedUpdateError("nonfinite_grad", "m"),
    WeightSyncVerificationError("weight_sync_mismatch", "m", details={"mismatched_elements": 3}),
    ResourceThresholdStopError("gpu_mem_threshold_exceeded", "m"),
    StudentUnclosedTagStopError("m"),
    PrivateTagLeakError("m"),
    CheckpointSaveForbiddenError("m"),
]


# --------------------------------------------------------------------------- R10

@pytest.mark.parametrize("exc", ERRORS, ids=lambda e: type(e).__name__)
def test_r10_pickle_round_trip(exc):
    back = pickle.loads(pickle.dumps(exc))
    assert type(back) is type(exc) and str(back) == str(exc)
    for attr in ("reason_code", "framework_failed", "details"):
        assert getattr(back, attr, None) == getattr(exc, attr, None)


def test_r10_every_error_gets_a_final_status():
    cases = [
        (ZeroAdvantageStop(minibatch_idx=0, step=1), "not_verified_zero_advantage", False),
        (WeightSyncVerificationError("weight_sync_mismatch", "m"), "stopped_weight_sync_mismatch", True),
        (StudentUnclosedTagStopError("m"), "stopped_student_unclosed_tag", True),
        (RuntimeError("CUDA out of memory. Tried to allocate 4.74 GiB"), "stopped_oom", True),
        (MemoryError(), "stopped_oom", True),
        (ValueError("anything"), "stopped_unexpected_exception", True),
        (SystemExit(143), "stopped_terminated_by_signal", False),
    ]
    for exc, status, failed in cases:
        got = classify_exception(exc)
        assert (got["status"], got["framework_failed"]) == (status, failed), exc


def test_r10_failure_outside_fit_still_writes_a_status(short_dir, monkeypatch):
    monkeypatch.setenv("T074_LOGS_DIR", str(short_dir))
    record_failure_outside_fit(RuntimeError("worker start-up failed"))
    got = json.loads((short_dir / "trainer_probe_summary.json").read_text())
    assert got["status"] == "stopped_unexpected_exception" and got["stage"] == "before_fit"
    record_failure_outside_fit(MemoryError())  # must not overwrite a status that fit() already wrote
    assert json.loads((short_dir / "trainer_probe_summary.json").read_text()) == got
    # The actor was killed inside fit(): keep what it had recorded, replace only the open status.
    (short_dir / "trainer_probe_summary.json").write_text(json.dumps({"status": "initializing", "steps_completed": 1}))
    record_failure_outside_fit(RuntimeError("The actor died unexpectedly"))
    got = json.loads((short_dir / "trainer_probe_summary.json").read_text())
    assert (got["status"], got["steps_completed"]) == ("stopped_unexpected_exception", 1)


def _two_ray_hops(tmp):
    """Worker -> TaskRunner -> driver, as in the probe."""
    import ray

    ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False, _temp_dir=tmp,
             object_store_memory=80 * 1024 * 1024, log_to_driver=False)
    try:
        @ray.remote(num_cpus=0)
        class Worker:
            def fail(self, exc):
                raise exc

        @ray.remote(num_cpus=0)
        class Runner:
            def run(self, exc):
                return ray.get(Worker.remote().fail.remote(exc))

        for exc in (ZeroAdvantageStop(minibatch_idx=1, step=2), WeightSyncVerificationError("weight_sync_mismatch", "m"),
                    StudentUnclosedTagStopError("open tag"), ValueError("plain")):
            try:
                ray.get(Runner.remote().run.remote(exc))
            except Exception as caught:
                got, want = classify_exception(caught), classify_exception(exc)
                assert (got["status"], got["framework_failed"]) == (want["status"], want["framework_failed"]), got
            else:
                raise AssertionError("error got lost")
    finally:
        ray.shutdown()


@pytest.mark.real_stack
def test_r10_errors_survive_two_real_ray_hops(short_dir, monkeypatch):
    """In a child process, so that no Ray log stays open in the test directory."""
    import multiprocessing

    from t074_dppo_probe.tests.conftest import PKG_PARENT

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(PKG_PARENT), *[p for p in sys.path if p]]))
    monkeypatch.setenv("RAY_USAGE_STATS_ENABLED", "0")
    proc = multiprocessing.get_context("spawn").Process(target=_two_ray_hops, args=(str(short_dir),))
    proc.start()
    proc.join(timeout=120)
    if proc.is_alive():
        proc.kill()
    assert proc.exitcode == 0


# --------------------------------------------------------------------------- R11

def test_r11_step_clock_starts_with_the_step_not_with_the_launch(short_dir):
    marker = short_dir / "m.json"
    assert read_step_elapsed(marker) == 0.0  # services are still loading
    marker.write_text(json.dumps({"step": 1, "state": "running", "started_monotonic": 1000.0}))
    assert read_step_elapsed(marker, clock_fn=lambda: 1060.0) == 60.0
    marker.write_text(json.dumps({"step": 1, "state": "finished", "started_monotonic": 1000.0}))
    assert read_step_elapsed(marker, clock_fn=lambda: 9999.0) == 0.0


def test_r11_live_collector_reports_every_limited_quantity(short_dir):
    (short_dir / "t").mkdir()
    (short_dir / "t" / "f").write_bytes(b"x" * 5000)
    snap = make_live_snapshot_collector(
        run_start_monotonic=100.0, step_marker_path=short_dir / "none.json", ephemeral_dirs=[short_dir / "t"],
        gpu_query_fn=lambda: {"by_gpu_mib": {0: 7}}, mem_avail_fn=lambda: 200.0,
        quota_fn=lambda: {"quota_used_gib": 1.0, "quota_soft_gib": 300.0, "quota_over_soft": False},
        tmp_root=short_dir, clock_fn=lambda: 160.0)()
    assert isinstance(snap, ResourceSnapshot)
    assert (snap.elapsed_s, snap.gpu_used_mib, snap.mem_available_gib) == (60.0, {0: 7}, 200.0)
    assert snap.tmp_write_bytes >= 5000


SLEEPER = "import signal,sys,time\nsignal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\ntime.sleep(60)"
STUBBORN = "import signal,time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)"


class SmallOrchestrator(LaunchOrchestrator):
    """Real watchdog, signals and release; only the service and trainer commands are small Python processes."""

    trainer_code = SLEEPER

    def _run_body(self):
        env = {**os.environ, "T074_RUN_ID": self.run_id}
        self.services.append(self._spawn("student_0", [sys.executable, "-c", SLEEPER], env))
        self.trainer = self._spawn("trainer", [sys.executable, "-c", self.trainer_code], env)
        while self.trainer.proc.poll() is None:
            self._raise_if_stopped()
            self.stop.event.wait(0.1)
        self._raise_if_stopped()
        return self.trainer.proc.returncode


@pytest.fixture
def orchestrate(short_dir, monkeypatch):
    fake = short_dir / "bin" / "quota"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\necho '  Filesystem blocks quota limit grace files quota limit grace'\n"
                    "echo \"/data ${T074_TEST_BLOCKS:-1024} 314572800 524288000 0 0 0\"\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")

    def run(limits=None, busy_gpu_after=None, code=SLEEPER, grace=1.0, during=None):
        gone = threading.Event()
        t0 = time.monotonic()

        def gpus():
            hot = busy_gpu_after is not None and time.monotonic() - t0 > busy_gpu_after and not gone.is_set()
            return {"by_gpu_mib": {g: (GPU_MEM_STOP_MIB if hot and g == 3 else 0) for g in range(8)}, "apps": [], "app_count": 0}

        orch = SmallOrchestrator(
            LaunchPaths(short_dir, short_dir / "r", short_dir, short_dir, short_dir, short_dir, (short_dir,)),
            limits=limits or WatchdogLimits(), gpu_query_fn=gpus,
            timeouts=LaunchTimeouts(trainer_grace_s=grace, service_grace_s=1.0, gpu_empty_wait_s=1.0))
        orch.trainer_code = code
        real_close = orch._close

        def close(group, grace_s):
            real_close(group, grace_s)
            if group and group[0].name == "student_0":
                gone.set()  # memory is freed only once the processes are gone

        orch._close = close
        if during:
            threading.Thread(target=during, args=(orch,), daemon=True).start()
        rc, summary = orch.run()
        return orch, rc, summary

    return run


ORDER = ["release_begin", "ray_closed", "services_closed", "leftovers_reaped", "gpus_checked", "scratch_cleanup"]


@pytest.mark.parametrize("name,reason", [
    ("gpu", "gpu_mem_threshold_exceeded"),
    ("memory", "host_mem_below_floor"),
    ("temp", "tmp_write_threshold_exceeded"),
    ("quota", "quota_soft_limit_breached"),
    ("step", "step_duration_exceeded"),
    ("release", "release_105m_deadline_reached"),
])
def test_r11_each_breach_signals_the_trainer_and_releases_in_order(orchestrate, monkeypatch, name, reason):
    kw = {}
    if name == "gpu":
        kw["busy_gpu_after"] = 1.0
    elif name == "memory":
        kw["limits"] = WatchdogLimits(mem_available_min_gib=10**6)
    elif name == "temp":
        kw["limits"] = WatchdogLimits(tmp_write_stop_bytes=100_000)

        def write(orch):
            while orch.trainer is None:
                time.sleep(0.05)
            (orch.layout.tmp_dir / "big").write_bytes(b"x" * 200_000)

        kw["during"] = write
    elif name == "quota":
        monkeypatch.setenv("T074_TEST_BLOCKS", str(301 * 1024 * 1024))
    elif name == "step":
        kw["limits"] = WatchdogLimits(step_duration_stop_s=1)

        def mark(orch):
            while orch.trainer is None:
                time.sleep(0.05)
            (orch.layout.logs_dir / "step_marker.json").write_text(json.dumps(
                {"step": 1, "state": "running", "started_monotonic": time.monotonic()}))

        kw["during"] = mark
    else:
        kw["limits"] = WatchdogLimits(release_deadline_s=2)
    orch, rc, s = orchestrate(**kw)
    names = [e["event"] for e in s["events"]]
    assert rc == 1 and s["stop_reason"] == reason and s["watchdog_summary"]["triggered_reason"] == reason
    assert names.index("breach") < names.index("release_begin")
    assert [n for n in names if n in ORDER] == ORDER
    assert s["post_release_gpu_check"]["all_empty"] is True and s["released_cleanly"] is True
    assert find_run_processes(orch.run_id) == []


def test_r11_long_total_time_does_not_count_as_a_long_step(orchestrate):
    """Start-up and earlier steps take longer than the step limit, but no single step does."""
    code = """
import json, os, time
def mark(step, state):
    with open("logs/.m", "w") as fh:
        json.dump({"step": step, "state": state, "started_monotonic": time.monotonic()}, fh)
    os.replace("logs/.m", "logs/step_marker.json")
time.sleep(3)
for step in (1, 2, 3):
    mark(step, "running"); time.sleep(1.2); mark(step, "finished")
json.dump({"status": "completed_2_steps", "stop_reason": None, "framework_failed": False, "steps_completed": 2},
          open("logs/trainer_probe_summary.json", "w"))
"""
    _orch, rc, s = orchestrate(limits=WatchdogLimits(step_duration_stop_s=2.5), code=code)
    assert s["total_elapsed_s"] > 6 and "breach" not in [e["event"] for e in s["events"]]
    assert rc == 0 and s["status"] == "completed_2_steps" and s["released_cleanly"] is True


def test_r11_trainer_that_ignores_sigterm_is_killed_with_its_children(orchestrate):
    code = ("import subprocess,sys\nsubprocess.Popen([sys.executable,'-c',%r], start_new_session=True)\n" % STUBBORN) + STUBBORN
    orch, _rc, s = orchestrate(busy_gpu_after=2.0, code=code)
    trainer = next(e for e in s["events"] if e["event"] == "closed" and e["name"] == "trainer")
    assert trainer["returncode"] == -signal.SIGKILL
    # The child left the process group (as Ray daemons do) and is found by the run id in its environment.
    assert next(e for e in s["events"] if e["event"] == "leftovers_reaped")["found"] >= 1
    assert find_run_processes(orch.run_id) == [] and s["released_cleanly"] is True


@pytest.mark.parametrize("own_session", [False, True])
def test_r11_children_that_outlive_a_crashed_trainer_are_killed(orchestrate, own_session):
    """The trainer exits with rc=1 first; its child ignores SIGTERM and is still running."""
    code = ("import subprocess,sys,time\nsubprocess.Popen([sys.executable,'-c',%r], start_new_session=%r)\n"
            "time.sleep(1)\nsys.exit(1)" % (STUBBORN, own_session))
    t0 = time.monotonic()
    orch, rc, s = orchestrate(code=code)
    assert rc == 1 and s["trainer_returncode"] == 1 and s["framework_failed"] is True
    assert s["status"] == "stopped_trainer_died_without_final_status"
    assert find_run_processes(orch.run_id) == [] and s["remaining_processes"] == []
    assert time.monotonic() - t0 < 40  # killed, not waited for (the child sleeps 60 s)


@pytest.mark.parametrize("stuck", ["trainer_late_exit", "trainer_never_reaped", "service_late_exit"])
def test_m1_wait_timeout_after_sigkill_does_not_abort_the_release(orchestrate, monkeypatch, stuck):
    """``wait(30)`` after SIGKILL times out: services are still closed, GPUs checked and the summary written."""
    target = "student_0" if stuck.startswith("service") else "trainer"
    real_spawn, real_verify = SmallOrchestrator._spawn, SmallOrchestrator._verify_gpus_empty
    real_waits, gpu_checks, timed_out = [], [], []

    def spawn(self, name, cmd, env):
        managed = real_spawn(self, name, cmd, env)
        if name == target:
            proc = managed.proc
            real_wait, real_poll = proc.wait, proc.poll
            real_waits.append(real_wait)

            def wait(timeout=None):
                if timeout == 30:
                    timed_out.append(name)
                    raise subprocess.TimeoutExpired(proc.args, timeout)
                return real_wait(timeout=timeout)

            proc.wait = wait
            if stuck == "trainer_never_reaped":
                proc.poll = lambda: None if timed_out else real_poll()
        return managed

    def verify(self):
        gpu_checks.append([m.proc.poll() is not None for m in self.services])
        return real_verify(self)

    monkeypatch.setattr(SmallOrchestrator, "_spawn", spawn)
    monkeypatch.setattr(SmallOrchestrator, "_verify_gpus_empty", verify)
    orch, rc, s = orchestrate(busy_gpu_after=1.0, code=STUBBORN)
    for real_wait in real_waits:
        real_wait(timeout=10)  # do not leave a zombie behind

    names = [e["event"] for e in s["events"]]
    role = "service" if target == "student_0" else "trainer"
    event = next(e for e in s["events"] if e["event"] == f"{role}_wait_timeout_after_sigkill")
    managed = orch.trainer if role == "trainer" else orch.services[0]
    assert timed_out == [target] and (event["name"], event["pid"]) == (target, managed.proc.pid)
    assert [n for n in names if n in ORDER] == ORDER
    closed = [e["name"] for e in s["events"] if e["event"] == "closed"]
    assert closed == [n for n in ("trainer", "student_0") if n != target]  # never claim the stuck one was closed
    assert gpu_checks == [[True]]  # called once, after the service was gone
    assert s["post_release_gpu_check"]["all_empty"] is True
    assert find_run_processes(orch.run_id) == []

    on_disk = json.loads((orch.layout.run_dir / "probe_summary.json").read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(s))
    assert rc == 1 and on_disk["status"] == "stopped_gpu_mem_threshold_exceeded"
    if stuck == "trainer_never_reaped":
        assert s["remaining_processes"] == [orch.trainer.proc.pid] and s["released_cleanly"] is False
        assert "still alive" in s["cleanup_summary"]["skipped"]
    else:
        assert s["remaining_processes"] == [] and s["released_cleanly"] is True


def test_r11_hard_limit_kills_without_grace(orchestrate):
    t0 = time.monotonic()
    limits = WatchdogLimits(hard_limit_s=3, release_deadline_s=10**6)
    _orch, rc, s = orchestrate(limits=limits, code=STUBBORN, grace=60.0)
    assert rc == 1 and s["stop_reason"] == "hard_120m_limit_exceeded"
    assert time.monotonic() - t0 < 25


def test_r10_trainer_that_dies_silently_is_not_left_initializing(orchestrate):
    _orch, rc, s = orchestrate(code="import os; os._exit(9)")
    assert rc == 1 and s["status"] == "stopped_trainer_died_without_final_status" and s["framework_failed"] is True


# --------------------------------------------------------------------------- command line: approval, minor 5, minor 6

def _cli(*args, cwd):
    from t074_dppo_probe.tests.conftest import PKG_PARENT

    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(PKG_PARENT), os.environ.get("PYTHONPATH", "")])}
    return subprocess.run([sys.executable, "-B", "-m", "t074_dppo_probe.run_probe", *map(str, args)],
                          cwd=cwd, env=env, text=True, capture_output=True, timeout=120)


def test_minor5_missing_interaction_yaml_fails_the_preflight(short_dir):
    (short_dir / "edu").mkdir()
    proc = _cli("--check-only", "--work-root", short_dir, "--eduardorl-dir", short_dir / "edu", cwd=short_dir)
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-2000:]
    report = json.loads(proc.stdout.split("--- MACHINE SUMMARY ---")[0])
    assert report["failures"] == ["resolved_config_and_topology"]


@pytest.mark.parametrize("args", [(), ("--launch-approval", "yes")])
def test_no_flag_launch_is_blocked(short_dir, args):
    proc = _cli(*args, "--run-dir", short_dir / "r", cwd=short_dir)
    assert proc.returncode == 3 and "launch_blocked_awaiting_approval" in proc.stdout
    assert not (short_dir / "r").exists()


def test_minor6_readme_does_not_point_vllm_at_dev_null():
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    assert "VLLM_CACHE_ROOT=/dev/null" not in readme


def test_isolated_layout_refuses_tmp():
    from t074_dppo_probe.no_write_guard import ForbiddenPathError

    with pytest.raises(ForbiddenPathError):
        prepare_isolated_layout(Path("/tmp/t074_never_created"))
    assert not Path("/tmp/t074_never_created").exists()
