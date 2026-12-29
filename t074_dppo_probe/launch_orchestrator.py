"""Launch, watch and release the probe from a plain process OUTSIDE Ray.

Start order : watchdog -> student x2 + judge -> balancer -> trainer (Ray lives below the trainer process).
Release order, identical for success, early stop, breach, crash or signal:

  1. close Ray       SIGTERM the trainer process group (its handler runs ray.shutdown), SIGKILL after a grace period
  2. close services  balancer, judge, students, each its own process group
  3. reap leftovers  any process still carrying this run's unique ``T074_RUN_ID``
  4. verify          all 8 GPUs empty
  5. scratch         measure and delete, only when no process of this run is left

Every managed child gets ``T074_RUN_ID`` in its environment. Ray daemons, Ray workers and vLLM children inherit
it, so leftovers are found by an exact random token and never by name.
"""
from __future__ import annotations

import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .config_builder import (
    EDUARDO_INTERACTION_CONFIG_REL,
    QWEN4_SERVED_MODEL_NAME,
    build_probe_overrides,
    build_serving_specs,
    render_interaction_config,
)
from .constants import (
    DEFAULT_CPU_THREADS_PER_WORKER,
    DEFAULT_POOL_IDS_REL,
    DEFAULT_T023_MEASURED_REL,
    MAX_STEPS,
    TRAIN_BATCH_SIZE,
    TUTOR_GPUS,
)
from .dataset_pool import build_train_and_placeholder_val_rows, select_deterministic_probe_problems
from .no_write_guard import (
    IsolatedRunLayout,
    build_isolated_env,
    cleanup_ephemeral_dirs,
    disable_core_dumps,
    prepare_isolated_layout,
)
from .resource_watchdog import (
    OneHzResourceWatchdog,
    ResourceThresholdStopError,
    WatchdogLimits,
    assert_all_8_gpus_empty,
    make_live_snapshot_collector,
    query_gpu_state,
)

STUDENT_SERVED_MODEL_NAME = "Meta-Llama-3.1-8B-Instruct"
TRAINER_SUMMARY = "trainer_probe_summary.json"
STEP_MARKER = "step_marker.json"
SECRET_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")
RUN_ID_ENV = "T074_RUN_ID"


@dataclass
class LaunchPaths:
    base_dir: Path
    run_dir: Path
    a7_model_dir: Path
    judge_model_dir: Path
    student_model_dir: Path
    eduardorl_dir: Path
    permitted_ray_parents: Sequence[Path] = ()


@dataclass
class LaunchTimeouts:
    service_health_s: float = 1200.0
    trainer_grace_s: float = 60.0
    service_grace_s: float = 30.0
    gpu_empty_wait_s: float = 90.0
    poll_s: float = 0.5


@dataclass
class ManagedProcess:
    name: str
    proc: subprocess.Popen
    log_path: Path


@dataclass
class _StopState:
    event: threading.Event = field(default_factory=threading.Event)
    reason: Optional[tuple[str, str]] = None


# --------------------------------------------------------------------------- process helpers

def pick_free_ports(count: int) -> list[int]:
    socks = [socket.socket() for _ in range(count)]
    try:
        for s in socks:
            s.bind(("127.0.0.1", 0))
        return [int(s.getsockname()[1]) for s in socks]
    finally:
        for s in socks:
            s.close()


def signal_group(proc: subprocess.Popen, sig: int) -> None:
    """Children are session leaders, so their pid is the process-group id."""
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def find_run_processes(run_id: str) -> list[int]:
    """Own processes whose environment carries this run's random id."""
    needle = f"{RUN_ID_ENV}={run_id}".encode()
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid == os.getuid() and needle in (entry / "environ").read_bytes().split(b"\0"):
                found.append(int(entry.name))
        except OSError:
            continue  # exited meanwhile, or not readable
    return sorted(found)


def write_probe_parquets(paths: LaunchPaths, data_dir: Path, *, total_steps: int) -> tuple[Path, Path, dict[str, Any]]:
    """Training pool only: pick the problems and write train + placeholder-val parquet files."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    selected, manifest = select_deterministic_probe_problems(
        paths.base_dir / DEFAULT_POOL_IDS_REL,
        paths.base_dir / DEFAULT_T023_MEASURED_REL,
        num_problems=TRAIN_BATCH_SIZE * total_steps,
    )
    train_rows, val_rows = build_train_and_placeholder_val_rows(selected, eduardorl_dir=paths.eduardorl_dir)
    data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    train_pq, val_pq = data_dir / "train_probe.parquet", data_dir / "val_train_placeholder.parquet"
    pq.write_table(pa.Table.from_pylist(train_rows), train_pq)
    pq.write_table(pa.Table.from_pylist(val_rows), val_pq)
    (data_dir / "selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return train_pq, val_pq, manifest


# --------------------------------------------------------------------------- orchestrator

class LaunchOrchestrator:
    def __init__(
        self,
        paths: LaunchPaths,
        *,
        total_steps: int = MAX_STEPS,
        cpu_threads: int = DEFAULT_CPU_THREADS_PER_WORKER,
        timeouts: Optional[LaunchTimeouts] = None,
        limits: Optional[WatchdogLimits] = None,
        gpu_query_fn: Callable[[], dict[str, Any]] = query_gpu_state,
    ) -> None:
        self.paths = paths
        self.total_steps = int(total_steps)
        self.cpu_threads = int(cpu_threads)
        self.timeouts = timeouts or LaunchTimeouts()
        self.limits = limits or WatchdogLimits()
        self.gpu_query_fn = gpu_query_fn
        self.run_id = secrets.token_hex(16)
        self.t0 = time.monotonic()
        self.services: list[ManagedProcess] = []
        self.trainer: Optional[ManagedProcess] = None
        self.watchdog: Optional[OneHzResourceWatchdog] = None
        self.stop = _StopState()
        self.events: list[dict[str, Any]] = []
        self.layout: Optional[IsolatedRunLayout] = None
        self._hard_timer: Optional[threading.Timer] = None

    # -- bookkeeping -------------------------------------------------------
    def _event(self, event: str, /, **info: Any) -> None:
        self.events.append({"event": event, "elapsed_s": round(time.monotonic() - self.t0, 3), **info})

    def on_stop(self, reason: str, message: str) -> None:
        """Watchdog callback (runs in the watchdog thread): signal the trainer group right away."""
        if self.stop.reason is None:
            self.stop.reason = (reason, message)
            self._event("breach", reason=reason)
        if self.trainer is not None:
            signal_group(self.trainer.proc, signal.SIGTERM)
        self.stop.event.set()

    def _hard_kill(self) -> None:
        """Minute 120: no grace periods any more."""
        if self.stop.reason is None:
            self.stop.reason = ("hard_120m_limit_exceeded", "hard limit timer fired")
        self._event("hard_limit_kill")
        for m in [self.trainer, *self.services]:
            if m is not None:
                signal_group(m.proc, signal.SIGKILL)
        self.stop.event.set()

    def _raise_if_stopped(self) -> None:
        if self.stop.event.is_set():
            reason, message = self.stop.reason or ("stopped", "stopped")
            raise ResourceThresholdStopError(reason, message)

    # -- start-up ----------------------------------------------------------
    def _spawn(self, name: str, cmd: Sequence[str], env: Mapping[str, str]) -> ManagedProcess:
        log_path = self.layout.logs_dir / f"{name}.log"
        with log_path.open("ab") as log:
            proc = subprocess.Popen(
                list(cmd), env=dict(env), cwd=self.layout.run_dir, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self._event("spawn", name=name, pid=proc.pid)
        return ManagedProcess(name, proc, log_path)

    def _wait_http(self, managed: ManagedProcess, url: str) -> None:
        deadline = time.monotonic() + self.timeouts.service_health_s
        while time.monotonic() < deadline:
            self._raise_if_stopped()
            if managed.proc.poll() is not None:
                raise RuntimeError(f"service {managed.name} exited early with rc={managed.proc.returncode}")
            try:
                with urllib.request.urlopen(url, timeout=3) as resp:
                    if resp.status == 200:
                        self._event("healthy", name=managed.name)
                        return
            except OSError:
                pass
            self.stop.event.wait(self.timeouts.poll_s)
        raise RuntimeError(f"service {managed.name} not healthy after {self.timeouts.service_health_s:.0f}s")

    def _base_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items()
               if not k.upper().endswith(SECRET_SUFFIXES) and k.upper() not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")}
        env.update(
            {
                RUN_ID_ENV: self.run_id,
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "PYTHONUNBUFFERED": "1",
                "USER": os.environ.get("USER") or "t074",
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "WANDB_MODE": "disabled",
                "RAY_USAGE_STATS_ENABLED": "0",
                "NO_PROXY": "127.0.0.1,localhost,::1",
                "no_proxy": "127.0.0.1,localhost,::1",
            }
        )
        return env

    def _start_services(self, env: Mapping[str, str], ports: Mapping[str, int]) -> None:
        envs = self.paths.base_dir / "envs"
        specs = build_serving_specs(
            pro5000_fast_py=envs / "pro5000-fast" / "bin" / "python",
            qwen4_py=envs / "vllm-qwen4" / "bin" / "python",
            student_model_dir=self.paths.student_model_dir,
            judge_model_dir=self.paths.judge_model_dir,
            student_ports=(ports["student_0"], ports["student_1"]),
            judge_port=ports["judge"],
        )
        started = []
        for spec in [*specs["students"], specs["judge"]]:
            svc_env = {**env, **spec.get("extra_env", {}), "CUDA_VISIBLE_DEVICES": ",".join(map(str, spec["gpus"]))}
            managed = self._spawn(spec["name"], spec["cmd"], svc_env)
            self.services.append(managed)
            started.append((managed, spec["port"]))
        for managed, port in started:
            self._wait_http(managed, f"http://127.0.0.1:{port}/health")

        proxy = self._spawn(
            "balancer",
            [sys.executable, "-B", "-m", "t074_dppo_probe.serving_proxy", "--work", str(self.layout.logs_dir),
             "--student-port", str(ports["student_lb"]), "--student-backends",
             *(f"http://127.0.0.1:{ports[n]}" for n in ("student_0", "student_1")),
             "--judge-port", str(ports["judge_lb"]), "--judge-backends", f"http://127.0.0.1:{ports['judge']}"],
            {**env, "CUDA_VISIBLE_DEVICES": ""},
        )
        self.services.append(proxy)
        for name in ("student_lb", "judge_lb"):
            self._wait_http(proxy, f"http://127.0.0.1:{ports[name]}/v1/models")

    def _trainer_command(self, env: Mapping[str, str], train_pq: Path, val_pq: Path) -> list[str]:
        interaction = render_interaction_config(
            eduardorl_dir=self.paths.eduardorl_dir,
            output_path=self.layout.run_dir / "configs" / EDUARDO_INTERACTION_CONFIG_REL.name,
            student_model=STUDENT_SERVED_MODEL_NAME,
            student_concurrency=32,
        )
        overrides = build_probe_overrides(
            layout=self.layout,
            a7_model_dir=self.paths.a7_model_dir,
            train_parquet=train_pq,
            val_placeholder_parquet=val_pq,
            interaction_config_path=interaction,
            student_model_name=STUDENT_SERVED_MODEL_NAME,
            judge_model_name=QWEN4_SERVED_MODEL_NAME,
            total_steps=self.total_steps,
            cpu_threads_per_worker=self.cpu_threads,
            eduardorl_dir=self.paths.eduardorl_dir,
            runtime_env_vars=env,
        )
        python = self.paths.base_dir / "envs" / "pro5000-fast" / "bin" / "python"
        return [str(python), "-B", "-m", "t074_dppo_probe.trainer_launch",
                "--config-path", str(self.paths.eduardorl_dir / "eduardo" / "configs"),
                "--config-name", "eduardo_base", *overrides]

    def _start_watchdog(self) -> None:
        collector = make_live_snapshot_collector(
            run_start_monotonic=self.t0,
            step_marker_path=self.layout.logs_dir / STEP_MARKER,
            ephemeral_dirs=self.layout.ephemeral_roots(),
            gpu_query_fn=self.gpu_query_fn,
        )
        self.watchdog = OneHzResourceWatchdog(
            sample_fn=collector, log_path=self.layout.logs_dir / "watchdog_1hz.jsonl",
            limits=self.limits, on_stop=self.on_stop)
        self.watchdog.start()
        self._hard_timer = threading.Timer(max(1.0, self.limits.hard_limit_s), self._hard_kill)
        self._hard_timer.daemon = True
        self._hard_timer.start()

    def _run_body(self) -> int:
        train_pq, val_pq, manifest = write_probe_parquets(
            self.paths, self.layout.run_dir / "data", total_steps=self.total_steps)
        self._event("data_written", train_rows=manifest["selected_count"])
        names = ("student_0", "student_1", "judge", "student_lb", "judge_lb")
        ports = dict(zip(names, pick_free_ports(len(names))))
        env = build_isolated_env(
            self.layout,
            base_env=self._base_env(),
            cpu_threads=self.cpu_threads,
            eduardorl_dir=self.paths.eduardorl_dir,
            serving_api_key="t074-loopback-only",
            student_api_base=f"http://127.0.0.1:{ports['student_lb']}/v1",
            judge_api_base=f"http://127.0.0.1:{ports['judge_lb']}/v1",
            require_runtime_vars=True,
        )
        env["T074_RUN_START_MONOTONIC"] = repr(self.t0)
        self._start_services(env, ports)
        self._raise_if_stopped()

        command = self._trainer_command(env, train_pq, val_pq)
        trainer_env = {**env, "CUDA_VISIBLE_DEVICES": ",".join(map(str, TUTOR_GPUS)),
                       "MODEL_PATH": str(self.paths.a7_model_dir)}
        self.trainer = self._spawn("trainer", command, trainer_env)
        while self.trainer.proc.poll() is None:
            self._raise_if_stopped()
            for svc in self.services:
                if svc.proc.poll() is not None:
                    raise RuntimeError(f"service {svc.name} died during training, rc={svc.proc.returncode}")
            self.stop.event.wait(self.timeouts.poll_s)
        # A breach also ends the trainer; report the breach, not the trainer's exit code.
        self._raise_if_stopped()
        self._event("trainer_exited", returncode=self.trainer.proc.returncode)
        return int(self.trainer.proc.returncode)

    # -- release -----------------------------------------------------------
    def _close(self, group: Sequence[ManagedProcess], grace_s: float) -> None:
        for m in group:
            signal_group(m.proc, signal.SIGTERM)
        deadline = min(time.monotonic() + grace_s, max(time.monotonic(), self.t0 + self.limits.hard_limit_s))
        for m in group:
            try:
                m.proc.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
            signal_group(m.proc, signal.SIGKILL)  # also sweeps group members that outlived the leader
            try:
                m.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # Not reaped (e.g. stuck in a driver call). The rest of the release must still run.
                role = "trainer" if m is self.trainer else "service"
                self._event(f"{role}_wait_timeout_after_sigkill", name=m.name, pid=m.proc.pid)
                continue
            self._event("closed", name=m.name, returncode=m.proc.returncode)

    def _reap_leftovers(self) -> list[int]:
        first = find_run_processes(self.run_id)
        for sig, wait_s in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 10.0)):
            deadline = time.monotonic() + wait_s
            for pid in find_run_processes(self.run_id):
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            while find_run_processes(self.run_id) and time.monotonic() < deadline:
                time.sleep(0.2)
        left = find_run_processes(self.run_id)
        self._event("leftovers_reaped", found=len(first), remaining=len(left))
        return left

    def _verify_gpus_empty(self) -> dict[str, Any]:
        deadline = min(time.monotonic() + self.timeouts.gpu_empty_wait_s,
                       max(time.monotonic(), self.t0 + self.limits.hard_limit_s))
        while True:
            try:
                return assert_all_8_gpus_empty(self.gpu_query_fn(), context="post_release")
            except Exception as exc:
                if time.monotonic() >= deadline:
                    return {"all_empty": False, "error": str(exc)}
            time.sleep(1.0)

    def _release(self) -> dict[str, Any]:
        t_rel = time.monotonic()
        self._event("release_begin")
        if self.trainer is not None:
            self._close([self.trainer], self.timeouts.trainer_grace_s)
        self._event("ray_closed")
        self._close(list(reversed(self.services)), self.timeouts.service_grace_s)
        self._event("services_closed")
        left = self._reap_leftovers()
        # A killed process can lose its environment before it is gone, so the run-id scan alone would miss it.
        managed = [m for m in (self.trainer, *self.services) if m is not None]
        left = sorted({*left, *(m.proc.pid for m in managed if m.proc.poll() is None)})
        if self.watchdog is not None:
            self.watchdog.stop()
        gpu = self._verify_gpus_empty()
        self._event("gpus_checked", all_empty=gpu.get("all_empty") is True)
        if self._hard_timer is not None:
            self._hard_timer.cancel()
        if left:
            cleanup = {"skipped": f"processes of this run still alive: {left}", "unauthorized_checkpoints": None}
        else:
            cleanup = cleanup_ephemeral_dirs(self.layout)
        self._event("scratch_cleanup", skipped=bool(left))
        return {
            "remaining_processes": left,
            "post_release_gpu_check": gpu,
            "cleanup_summary": cleanup,
            "release_s": round(time.monotonic() - t_rel, 3),
            "finished_within_hard_limit": time.monotonic() - self.t0 <= self.limits.hard_limit_s,
        }

    # -- entry -------------------------------------------------------------
    def run(self) -> tuple[int, dict[str, Any]]:
        disable_core_dumps()
        self.layout = prepare_isolated_layout(
            self.paths.run_dir, permitted_ray_parents=tuple(self.paths.permitted_ray_parents))
        outcome: dict[str, Any] = {"status": "failed_to_start", "stop_reason": None, "framework_failed": False}
        trainer_rc: Optional[int] = None

        def _on_signal(signum, _frame):
            raise KeyboardInterrupt(f"signal {signum}")

        handled = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
        in_main = threading.current_thread() is threading.main_thread()
        previous = {s: signal.signal(s, _on_signal) for s in handled} if in_main else {}
        try:
            self._start_watchdog()
            trainer_rc = self._run_body()
            outcome["status"] = "trainer_exited"
        except ResourceThresholdStopError as exc:
            outcome.update(status=f"stopped_{exc.reason_code}", stop_reason=exc.reason_code, stop_message=str(exc))
        except KeyboardInterrupt as exc:
            outcome.update(status="terminated_by_signal", stop_reason="terminated_by_signal", stop_message=str(exc))
        except Exception as exc:
            outcome.update(status="stopped_orchestrator_error", stop_reason=type(exc).__name__,
                           stop_message=str(exc), framework_failed=True)
        finally:
            for s in previous:
                signal.signal(s, signal.SIG_IGN)  # a second Ctrl-C must not interrupt the release
            try:
                release = self._release()
            finally:
                for s, old in previous.items():
                    signal.signal(s, old)
        return self._finish(outcome, trainer_rc, release)

    def _finish(self, outcome: dict[str, Any], trainer_rc: Optional[int],
                release: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        trainer_path = self.layout.logs_dir / TRAINER_SUMMARY
        trainer = json.loads(trainer_path.read_text(encoding="utf-8")) if trainer_path.is_file() else None
        summary = {**outcome, "trainer_returncode": trainer_rc}
        if outcome["status"] == "trainer_exited":
            if trainer is None or trainer["status"] == "initializing":
                summary.update(status="stopped_trainer_died_without_final_status",
                               stop_reason="trainer_died", framework_failed=True)
            else:
                summary.update({k: trainer.get(k) for k in ("status", "stop_reason", "framework_failed", "stop_message")})
        timings = dict((trainer or {}).get("phase_timings_total_s") or {})
        timings["release"] = release["release_s"]
        summary.update(
            phase_timings_total_s=timings,
            steps_completed=(trainer or {}).get("steps_completed", 0),
            total_elapsed_s=round(time.monotonic() - self.t0, 3),
            watchdog_summary=self.watchdog.summary() if self.watchdog else None,
            **release,
            events=self.events,
            trainer=trainer,
        )
        checkpoints = release["cleanup_summary"]["unauthorized_checkpoints"]
        clean = (release["post_release_gpu_check"].get("all_empty") is True
                 and not release["remaining_processes"] and checkpoints == []
                 and release["finished_within_hard_limit"])
        summary["released_cleanly"] = clean
        (self.layout.run_dir / "probe_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        finished = str(summary["status"]).startswith(("completed_", "stopped_after_step1", "not_verified_"))
        return (0 if finished and clean and trainer_rc == 0 else 1), summary


__all__ = ["LaunchOrchestrator", "LaunchPaths", "LaunchTimeouts", "find_run_processes", "write_probe_parquets"]
