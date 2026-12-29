"""Requirements 5 & 7: Pre-run live resource/GPU/quota checks, 1 Hz watchdog with all locked stop lines,
8-GPU empty release confirmation, and read-only EduardoRL version checker (NEVER auto-switches).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .constants import (
    ALL_GPUS,
    EDUARDORL_FROZEN_COMMIT,
    GIB,
    GPU_IDLE_MAX_USED_MIB,
    GPU_MEM_STOP_MIB,
    HARD_LIMIT_S,
    MEM_AVAILABLE_MIN_GIB,
    QUOTA_SOFT_LIMIT_GIB,
    RELEASE_DEADLINE_S,
    STEP_DURATION_STOP_S,
    TMP_WRITE_STOP_BYTES,
    WATCHDOG_INTERVAL_S,
)
from .no_write_guard import detect_tmp_colocate_sockets, measure_dir_bytes
from .verification_probes import ProbeStopError


class ResourceThresholdStopError(ProbeStopError):
    """Raised whenever any locked hardware, memory, temp-write, quota, or time threshold is breached."""


def parse_nvidia_smi_mem(output: str) -> dict[int, int]:
    """Parse ``nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits``."""
    by_gpu: dict[int, int] = {}
    for raw in (output or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            raise RuntimeError(f"nvidia-smi memory output parse failure: {line!r}")
        idx = int(parts[0])
        used_mib = int(float(parts[1]))
        by_gpu[idx] = used_mib
    if not by_gpu:
        raise RuntimeError("nvidia-smi memory output is empty")
    return by_gpu


def parse_nvidia_smi_apps(output: str) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits``."""
    apps: list[dict[str, Any]] = []
    for raw in (output or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            raise RuntimeError(f"nvidia-smi compute-apps parse failure: {line!r}")
        apps.append({"gpu_uuid": parts[0], "pid": int(parts[1]), "used_mib": int(float(parts[2]))})
    return apps


def query_gpu_state(
    *,
    run_cmd: Optional[Callable[[Sequence[str]], tuple[int, str]]] = None,
) -> dict[str, Any]:
    """Query live per-GPU memory used (MiB) and compute apps."""
    def _default_run(cmd: Sequence[str]) -> tuple[int, str]:
        p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10, check=False)
        return int(p.returncode), p.stdout or ""

    runner = run_cmd or _default_run
    rc1, out1 = runner(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"])
    if rc1 != 0:
        raise RuntimeError(f"nvidia-smi memory query failed (rc={rc1}): {out1[:200]!r}")
    rc2, out2 = runner(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"])
    if rc2 != 0:
        raise RuntimeError(f"nvidia-smi compute-apps query failed (rc={rc2}): {out2[:200]!r}")
    by_gpu = parse_nvidia_smi_mem(out1)
    apps = parse_nvidia_smi_apps(out2)
    return {"by_gpu_mib": by_gpu, "apps": apps, "app_count": len(apps)}


def assert_all_8_gpus_empty(
    gpu_state: Mapping[str, Any],
    *,
    expected_gpus: Sequence[int] = ALL_GPUS,
    max_idle_mib: int = GPU_IDLE_MAX_USED_MIB,
    context: str = "preflight",
) -> dict[str, Any]:
    """Assert all 8 GPUs are present, below idle MiB threshold, and have 0 compute apps."""
    by_gpu = gpu_state["by_gpu_mib"]
    apps = gpu_state["apps"]
    missing = [g for g in expected_gpus if g not in by_gpu]
    if missing:
        raise ResourceThresholdStopError(
            "gpus_missing",
            f"[{context}] Missing expected GPUs: {missing} (observed={sorted(by_gpu.keys())})",
            details={"missing_gpus": missing},
        )
    busy = {g: by_gpu[g] for g in expected_gpus if by_gpu[g] >= max_idle_mib}
    if busy or len(apps) > 0:
        raise ResourceThresholdStopError(
            "gpus_not_empty",
            f"[{context}] 8 GPUs not empty: busy_gpus={busy}, compute_apps={len(apps)}",
            details={"busy_gpus": busy, "compute_apps": len(apps)},
        )
    return {"all_empty": True, "gpu_count": len(expected_gpus), "max_used_mib": max(by_gpu[g] for g in expected_gpus), "app_count": 0}


def read_mem_available_gib(meminfo_path: Path = Path("/proc/meminfo")) -> float:
    """Read host MemAvailable in GiB from /proc/meminfo."""
    text = meminfo_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            kb = int(parts[1])
            return kb / (1024.0 ** 2)
    raise RuntimeError(f"MemAvailable not found in {meminfo_path}")


def parse_personal_quota_gib(quota_output: str) -> dict[str, Any]:
    """Column-based parser for ``quota -u -w`` (skips column 0 device name, handles `*` and wrapped lines)."""
    num_used_re = re.compile(r"^(\d+)(\*?)$")
    num_int_re = re.compile(r"^\d+$")
    parsed_rows: list[tuple[str, int, int, int, bool]] = []
    pending_fs: Optional[str] = None

    for raw in (quota_output or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        tokens = line.split()
        low = line.lower()
        if low.startswith("disk quotas for") or tokens[0].lower() == "filesystem":
            pending_fs = None
            continue
        if len(tokens) >= 4 and not num_used_re.match(tokens[0]):
            m_used = num_used_re.match(tokens[1])
            if m_used and num_int_re.match(tokens[2]) and num_int_re.match(tokens[3]):
                parsed_rows.append(
                    (tokens[0], int(m_used.group(1)), int(tokens[2]), int(tokens[3]), bool(m_used.group(2)))
                )
                pending_fs = None
                continue
        if len(tokens) == 1 and (tokens[0].startswith("/") or ":" in tokens[0]) and not num_used_re.match(tokens[0]):
            pending_fs = tokens[0]
            continue
        if pending_fs is not None and len(tokens) >= 3:
            m_used = num_used_re.match(tokens[0])
            if m_used and num_int_re.match(tokens[1]) and num_int_re.match(tokens[2]):
                parsed_rows.append(
                    (pending_fs, int(m_used.group(1)), int(tokens[1]), int(tokens[2]), bool(m_used.group(2)))
                )
                pending_fs = None
                continue
        pending_fs = None

    valid_rows = [r for r in parsed_rows if r[2] > 0]
    chosen = next((r for r in valid_rows if "/data" in r[0]), valid_rows[0] if valid_rows else None)
    if chosen is None:
        raise RuntimeError("quota 解析失败: 未找到有效配额行")

    fs_name, used_kb, soft_kb, hard_kb, over_soft = chosen
    used_gib = used_kb / (1024.0 ** 2)
    soft_gib = soft_kb / (1024.0 ** 2)
    hard_gib = hard_kb / (1024.0 ** 2)
    return {
        "quota_fs": fs_name,
        "quota_used_gib": round(used_gib, 3),
        "quota_soft_gib": round(soft_gib, 3),
        "quota_hard_gib": round(hard_gib, 3),
        "quota_free_soft_gib": round(soft_gib - used_gib, 3),
        "quota_over_soft": bool(over_soft or used_gib >= soft_gib),
    }


def query_personal_quota(
    *,
    quota_output: Optional[str] = None,
) -> dict[str, Any]:
    if quota_output is None:
        try:
            proc = subprocess.run(["quota", "-u", "-w"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10, check=False)
            if proc.returncode not in (0, 1):
                raise RuntimeError(f"quota 解析失败 (rc={proc.returncode})")
            quota_output = proc.stdout or ""
        except FileNotFoundError as exc:
            raise RuntimeError("quota 解析失败: quota 命令不存在") from exc
    return parse_personal_quota_gib(quota_output)


def check_eduardorl_version_readonly(
    repo_dir: Path,
    *,
    expected_commit: str = EDUARDORL_FROZEN_COMMIT,
    git_bin: Optional[str] = None,
) -> dict[str, Any]:
    """Requirement 7: Read-only EduardoRL version check — NEVER runs git checkout/reset/pull."""
    rdir = Path(repo_dir)
    if not rdir.is_dir():
        return {
            "status": "missing_dir",
            "repo_dir": str(rdir),
            "expected_commit": expected_commit,
            "observed_commit": None,
            "auto_switched": False,
            "ok": False,
        }

    required_rel_files = (
        "eduardo/reward_function.py",
        "eduardo/eduardo_interaction.py",
        "eduardo/eduardo_agent_loop.py",
        "eduardo/metrics/correctness.py",
        "eduardo/configs/eduardo_base.yaml",
        "eduardo/configs/user.yaml",
    )
    missing_files = [rel for rel in required_rel_files if not (rdir / rel).is_file()]

    observed_head: Optional[str] = None
    head_error = "git not found"
    method = "none"
    git_exe = git_bin if git_bin is not None else shutil.which("git")
    if git_exe:
        try:
            proc = subprocess.run(
                [git_exe, "-C", str(rdir), "rev-parse", "HEAD"],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            head_error = f"git could not run: {type(exc).__name__}"
        else:
            head_error = f"git rev-parse HEAD rc={proc.returncode}"
            if proc.returncode == 0 and proc.stdout.strip():
                observed_head = proc.stdout.strip()
                method = "git_rev_parse"

    # Read-only fallback directly reading .git/HEAD if git binary is absent
    if observed_head is None:
        dot_git = rdir / ".git"
        try:
            head_file = dot_git / "HEAD" if dot_git.is_dir() else None
            if head_file is not None and head_file.is_file():
                raw = head_file.read_text(encoding="utf-8").strip()
                if raw.startswith("ref: "):
                    ref_path = dot_git / raw[5:].strip()
                    if ref_path.is_file():
                        observed_head = ref_path.read_text(encoding="utf-8").strip() or None
                        method = "dot_git_ref_file"
                elif re.fullmatch(r"[0-9a-fA-F]{40}", raw):
                    observed_head = raw
                    method = "dot_git_head_file"
            head_error += "; no usable HEAD in .git"
        except (OSError, UnicodeDecodeError) as exc:
            head_error += f"; .git unreadable: {type(exc).__name__}"

    reason: Optional[str] = None
    if missing_files:
        status = "missing_core_files"
        ok = False
    elif observed_head is None:
        status = "head_unavailable_core_files_present"
        ok = False  # fail closed: core files alone do not prove the frozen version
        reason = f"EduardoRL HEAD could not be read, version not verified ({head_error})"
    elif observed_head == expected_commit:
        status = "matched"
        ok = True
    else:
        status = "commit_mismatch"
        ok = False
        reason = "EduardoRL HEAD differs from the frozen commit"

    return {
        "status": status,
        "reason": reason,
        "repo_dir": str(rdir),
        "expected_commit": expected_commit,
        "observed_commit": observed_head,
        "method": method,
        "missing_core_files": missing_files,
        "auto_switched": False,
        "ok": ok,
    }


@dataclass
class WatchdogLimits:
    gpu_mem_stop_mib: int = GPU_MEM_STOP_MIB
    mem_available_min_gib: float = MEM_AVAILABLE_MIN_GIB
    tmp_write_stop_bytes: int = TMP_WRITE_STOP_BYTES
    step_duration_stop_s: float = STEP_DURATION_STOP_S
    quota_soft_limit_gib: float = QUOTA_SOFT_LIMIT_GIB
    release_deadline_s: float = RELEASE_DEADLINE_S
    hard_limit_s: float = HARD_LIMIT_S


@dataclass
class ResourceSnapshot:
    elapsed_s: float
    step_elapsed_s: float
    gpu_used_mib: dict[int, int]
    mem_available_gib: float
    tmp_write_bytes: int
    quota_used_gib: float
    quota_soft_gib: float
    quota_over_soft: bool
    unauthorized_tmp_sockets: list[str] = field(default_factory=list)


def evaluate_snapshot_thresholds(
    snap: ResourceSnapshot,
    limits: WatchdogLimits = WatchdogLimits(),
) -> Optional[tuple[str, str]]:
    """Evaluate all locked Inbox #34 resource and time stop thresholds on a single snapshot.

    Returns ``(reason_code, message)`` on breach, or ``None`` if within all limits.
    """
    for gpu_id, used in sorted(snap.gpu_used_mib.items()):
        if used >= limits.gpu_mem_stop_mib:
            return (
                "gpu_mem_threshold_exceeded",
                f"GPU {gpu_id} used {used} MiB >= stop threshold {limits.gpu_mem_stop_mib} MiB (90%)",
            )
    if snap.mem_available_gib < limits.mem_available_min_gib:
        return (
            "host_mem_below_floor",
            f"Host MemAvailable {snap.mem_available_gib:.2f} GiB < stop floor {limits.mem_available_min_gib:.2f} GiB",
        )
    if snap.tmp_write_bytes >= limits.tmp_write_stop_bytes:
        return (
            "tmp_write_threshold_exceeded",
            f"Temporary writes {snap.tmp_write_bytes / GIB:.3f} GiB >= stop limit {limits.tmp_write_stop_bytes / GIB:.2f} GiB",
        )
    if snap.unauthorized_tmp_sockets:
        return (
            "unauthorized_tmp_socket_write",
            f"Unauthorized /tmp colocate socket detected: {snap.unauthorized_tmp_sockets}",
        )
    if snap.quota_over_soft or snap.quota_used_gib >= min(snap.quota_soft_gib, limits.quota_soft_limit_gib):
        return (
            "quota_soft_limit_breached",
            f"Personal /data quota breached soft limit: used={snap.quota_used_gib:.2f} GiB, "
            f"soft={snap.quota_soft_gib:.2f} GiB (limit={limits.quota_soft_limit_gib:.2f} GiB)",
        )
    if snap.step_elapsed_s >= limits.step_duration_stop_s:
        return (
            "step_duration_exceeded",
            f"Single step elapsed {snap.step_elapsed_s / 60.0:.2f} min >= {limits.step_duration_stop_s / 60.0:.1f} min limit",
        )
    if snap.elapsed_s >= limits.hard_limit_s:
        return (
            "hard_120m_limit_exceeded",
            f"Total elapsed {snap.elapsed_s / 60.0:.2f} min >= {limits.hard_limit_s / 60.0:.1f} min hard limit",
        )
    if snap.elapsed_s >= limits.release_deadline_s:
        return (
            "release_105m_deadline_reached",
            f"Total elapsed {snap.elapsed_s / 60.0:.2f} min >= {limits.release_deadline_s / 60.0:.1f} min release deadline",
        )
    return None


class OneHzResourceWatchdog:
    """1 Hz background sampler tracking per-GPU MiB, MemAvailable, temp writes, quota, and elapsed time."""

    def __init__(
        self,
        *,
        sample_fn: Callable[[], ResourceSnapshot],
        log_path: Optional[Path] = None,
        limits: WatchdogLimits = WatchdogLimits(),
        interval_s: float = WATCHDOG_INTERVAL_S,
        on_stop: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self._sample_fn = sample_fn
        self._log_path = log_path
        self._limits = limits
        self._interval_s = float(interval_s)
        self._on_stop = on_stop
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.samples_collected = 0
        self.peak_gpu_mib: dict[int, int] = {}
        self.min_mem_available_gib: Optional[float] = None
        self.peak_tmp_write_bytes: int = 0
        self.peak_quota_used_gib: float = 0.0
        self.triggered_reason: Optional[tuple[str, str]] = None

    def sample_once(self) -> Optional[tuple[str, str]]:
        snap = self._sample_fn()
        breach = evaluate_snapshot_thresholds(snap, self._limits)
        with self._lock:
            self.samples_collected += 1
            for g, mib in snap.gpu_used_mib.items():
                self.peak_gpu_mib[g] = max(self.peak_gpu_mib.get(g, 0), int(mib))
            if self.min_mem_available_gib is None or snap.mem_available_gib < self.min_mem_available_gib:
                self.min_mem_available_gib = snap.mem_available_gib
            if snap.tmp_write_bytes > self.peak_tmp_write_bytes:
                self.peak_tmp_write_bytes = snap.tmp_write_bytes
            if snap.quota_used_gib > self.peak_quota_used_gib:
                self.peak_quota_used_gib = snap.quota_used_gib
            if breach is not None and self.triggered_reason is None:
                self.triggered_reason = breach
        if self._log_path is not None:
            record = {
                "elapsed_s": round(snap.elapsed_s, 3),
                "step_elapsed_s": round(snap.step_elapsed_s, 3),
                "gpu_used_mib": snap.gpu_used_mib,
                "mem_available_gib": round(snap.mem_available_gib, 3),
                "tmp_write_bytes": snap.tmp_write_bytes,
                "quota_used_gib": snap.quota_used_gib,
                "breach": breach[0] if breach else None,
            }
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if breach is not None and self._on_stop is not None:
            self._on_stop(breach[0], breach[1])
        return breach

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                breach = self.sample_once()
                if breach is not None:
                    self._stop_event.set()
                    break
            except Exception as exc:
                with self._lock:
                    if self.triggered_reason is None:
                        self.triggered_reason = ("watchdog_sample_error", str(exc))
                if self._on_stop is not None:
                    self._on_stop("watchdog_sample_error", str(exc))
                self._stop_event.set()
                break
            self._stop_event.wait(self._interval_s)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="t074-1hz-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self._interval_s * 3.0))
            self._thread = None

    def check_or_raise(self) -> None:
        with self._lock:
            tr = self.triggered_reason
        if tr is not None:
            raise ResourceThresholdStopError(tr[0], tr[1])

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "samples_collected": self.samples_collected,
                "interval_s": self._interval_s,
                "peak_gpu_mib": dict(self.peak_gpu_mib),
                "min_mem_available_gib": None if self.min_mem_available_gib is None else round(self.min_mem_available_gib, 3),
                "peak_tmp_write_bytes": self.peak_tmp_write_bytes,
                "peak_tmp_write_gib": round(self.peak_tmp_write_bytes / GIB, 4),
                "peak_quota_used_gib": round(self.peak_quota_used_gib, 3),
                "triggered_reason": None if self.triggered_reason is None else self.triggered_reason[0],
            }


def read_step_elapsed(marker_path: Path, *, clock_fn: Callable[[], float] = time.monotonic) -> float:
    """Seconds since the running training step began, 0.0 between steps.

    The trainer (inside Ray) writes the marker with CLOCK_MONOTONIC, which all processes of a host share.
    """
    try:
        marker = json.loads(Path(marker_path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return 0.0
    if marker.get("state") != "running":
        return 0.0
    return max(0.0, clock_fn() - float(marker["started_monotonic"]))


def make_live_snapshot_collector(
    *,
    run_start_monotonic: float,
    step_marker_path: Path,
    ephemeral_dirs: Sequence[Path],
    gpu_query_fn: Callable[[], dict[str, Any]] = query_gpu_state,
    mem_avail_fn: Callable[[], float] = read_mem_available_gib,
    quota_fn: Callable[[], dict[str, Any]] = query_personal_quota,
    quota_interval_s: float = 10.0,
    tmp_root: Path = Path("/tmp"),
    clock_fn: Callable[[], float] = time.monotonic,
) -> Callable[[], ResourceSnapshot]:
    """Build the 1 Hz collector. Only the quota query is refreshed less often (every ``quota_interval_s``)."""
    quota_cache: dict[str, Any] = {}
    # Sockets left in /tmp by somebody else's earlier run are not ours to stop on.
    preexisting_sockets = set(detect_tmp_colocate_sockets(tmp_root))

    def _collect() -> ResourceSnapshot:
        now = clock_fn()
        if not quota_cache or now - quota_cache["at"] >= quota_interval_s:
            quota_cache.update(at=now, value=quota_fn())
        quota = quota_cache["value"]
        return ResourceSnapshot(
            elapsed_s=max(0.0, now - run_start_monotonic),
            step_elapsed_s=read_step_elapsed(step_marker_path, clock_fn=clock_fn),
            gpu_used_mib=dict(gpu_query_fn()["by_gpu_mib"]),
            mem_available_gib=float(mem_avail_fn()),
            tmp_write_bytes=int(sum(measure_dir_bytes(d) for d in ephemeral_dirs)),
            quota_used_gib=float(quota["quota_used_gib"]),
            quota_soft_gib=float(quota["quota_soft_gib"]),
            quota_over_soft=bool(quota["quota_over_soft"]),
            unauthorized_tmp_sockets=[p for p in detect_tmp_colocate_sockets(tmp_root) if p not in preexisting_sockets],
        )

    return _collect
