"""T-064 GPU wait: start stage 1 only after the 8 cards have been free for
10 consecutive minutes (inbox #3).

The decision logic is pure so the cu04 unit tests can feed simulated
``nvidia-smi`` output; the poll loop only adds subprocess calls, the clock and
the 10-minute heartbeat.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from typing import Any, Callable, Optional, Sequence

REQUIRED_GPUS = 8
MEM_LIMIT_MIB = 500
REQUIRED_CONSECUTIVE = 10
INTERVAL_SECONDS = 60
MAX_HOURS = 48.0
HEARTBEAT_SECONDS = 600
MAX_SMI_ERRORS = 10

EXIT_READY = 0
EXIT_TIMEOUT = 4
EXIT_SMI_FAILED = 5

GPU_QUERY = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
APPS_QUERY = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]


def parse_gpu_memory(text: str) -> list:
    """``"0, 12"`` lines -> [(index, used_mib)]; unparsable numbers -> -1."""
    out: list = []
    for line in str(text or "").splitlines():
        raw = line.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0])
            mem = int(parts[1])
        except ValueError:
            continue
        out.append((idx, mem))
    return out


def parse_compute_apps(text: str) -> list:
    out: list = []
    for line in str(text or "").splitlines():
        raw = line.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.split(",")]
        out.append((parts[0], parts[1] if len(parts) > 1 else ""))
    return out


def snapshot_from_queries(
    gpu_text: str,
    apps_text: str,
    *,
    mem_limit: int = MEM_LIMIT_MIB,
    required_gpus: int = REQUIRED_GPUS,
) -> dict:
    """One observation: every required card under the cap and no compute apps."""
    gpus = parse_gpu_memory(gpu_text)
    apps = parse_compute_apps(apps_text)
    by_idx = {}
    for idx, mem in gpus:
        by_idx.setdefault(idx, mem)
    full_set = all(i in by_idx for i in range(int(required_gpus)))
    under_cap = full_set and all(by_idx[i] < int(mem_limit) for i in range(int(required_gpus)))
    idle = bool(under_cap and not apps)
    return {
        "idle": idle,
        "gpus": [[i, by_idx.get(i)] for i in range(int(required_gpus))],
        "n_apps": len(apps),
        "under_cap": bool(under_cap),
    }


class WaitTracker:
    """Consecutive-idle counter; one busy observation resets it to zero."""

    def __init__(
        self,
        *,
        required_consecutive: int = REQUIRED_CONSECUTIVE,
        max_seconds: float = MAX_HOURS * 3600.0,
    ) -> None:
        self.required_consecutive = int(required_consecutive)
        self.max_seconds = float(max_seconds)
        self.consecutive = 0
        self.started_at: Optional[float] = None

    def step(self, idle: bool, now: float) -> dict:
        if self.started_at is None:
            self.started_at = float(now)
        if idle:
            self.consecutive += 1
        else:
            self.consecutive = 0
        elapsed = float(now) - self.started_at
        if self.consecutive >= self.required_consecutive:
            decision = "ready"
        elif elapsed >= self.max_seconds:
            decision = "timeout"
        else:
            decision = "waiting"
        return {
            "idle": bool(idle),
            "consecutive": self.consecutive,
            "required": self.required_consecutive,
            "elapsed_seconds": elapsed,
            "decision": decision,
        }


def format_wait_line(now: float, snap: dict, state: dict) -> str:
    gpus = " ".join(f"{i}:{m}" for i, m in snap.get("gpus") or [])
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(float(now)))
    return (
        f"time={stamp} gpus_mib=[{gpus}] apps={snap.get('n_apps')} "
        f"idle={int(bool(snap.get('idle')))} consecutive={state.get('consecutive')}"
        f"/{state.get('required')}"
    )


def _run_query(cmd: Sequence[str]) -> str:
    return subprocess.check_output(list(cmd), text=True, timeout=30)


def run(
    *,
    interval_seconds: int = INTERVAL_SECONDS,
    required_consecutive: int = REQUIRED_CONSECUTIVE,
    mem_limit: int = MEM_LIMIT_MIB,
    max_hours: float = MAX_HOURS,
    required_gpus: int = REQUIRED_GPUS,
    heartbeat_seconds: int = HEARTBEAT_SECONDS,
    max_smi_errors: int = MAX_SMI_ERRORS,
    now_fn: Callable[[], float] = time.time,
    sleep_fn: Callable[[float], None] = time.sleep,
    query_fn: Callable[[Sequence[str]], str] = _run_query,
    log_fn: Optional[Callable[[str], None]] = None,
) -> int:
    """Poll until ready (0), deadline (4) or persistent nvidia-smi errors (5)."""
    tracker = WaitTracker(
        required_consecutive=required_consecutive, max_seconds=float(max_hours) * 3600.0
    )
    smi_errors = 0
    last_heartbeat: Optional[float] = None

    def _log(line: str) -> None:
        if log_fn is not None:
            log_fn(line)
        else:
            print(line, flush=True)

    while True:
        now = float(now_fn())
        try:
            gpu_text = query_fn(GPU_QUERY)
            apps_text = query_fn(APPS_QUERY)
            smi_errors = 0
            snap = snapshot_from_queries(
                gpu_text, apps_text, mem_limit=mem_limit, required_gpus=required_gpus
            )
            state = tracker.step(snap["idle"], now)
        except Exception as exc:  # noqa: BLE001 - a broken nvidia-smi is not a free GPU
            smi_errors += 1
            _log(f"time={time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(now))} "
                 f"nvidia_smi_error={smi_errors} ({type(exc).__name__})")
            if smi_errors >= int(max_smi_errors):
                _log("status: T064_WAIT_SMI_FAILED")
                return EXIT_SMI_FAILED
            sleep_fn(float(interval_seconds))
            continue
        if last_heartbeat is None or (now - last_heartbeat) >= float(heartbeat_seconds):
            _log(format_wait_line(now, snap, state))
            last_heartbeat = now
        if state["decision"] == "ready":
            _log(format_wait_line(now, snap, state))
            _log("status: T064_WAIT_READY")
            return EXIT_READY
        if state["decision"] == "timeout":
            _log(format_wait_line(now, snap, state))
            _log("status: T064_WAIT_TIMEOUT")
            return EXIT_TIMEOUT
        sleep_fn(float(interval_seconds))


def _file_logger(handle: Any) -> Callable[[str], None]:
    """Write each line once; the launcher already sends stdout to wait.log."""

    def _log(line: str) -> None:
        handle.write(line + "\n")
        handle.flush()

    return _log


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-064 GPU-idle waiter")
    ap.add_argument("--wait-log", default=None, help="append the heartbeat lines here")
    ap.add_argument("--interval", type=int, default=INTERVAL_SECONDS)
    ap.add_argument("--consecutive", type=int, default=REQUIRED_CONSECUTIVE)
    ap.add_argument("--mem-limit-mib", type=int, default=MEM_LIMIT_MIB)
    ap.add_argument("--max-hours", type=float, default=MAX_HOURS)
    args = ap.parse_args(argv)

    log_handle = None
    log_fn: Optional[Callable[[str], None]] = None
    if args.wait_log:
        log_handle = open(args.wait_log, "a", encoding="utf-8")

        log_fn = _file_logger(log_handle)

    try:
        return run(
            interval_seconds=int(args.interval),
            required_consecutive=int(args.consecutive),
            mem_limit=int(args.mem_limit_mib),
            max_hours=float(args.max_hours),
            log_fn=log_fn,
        )
    finally:
        if log_handle is not None:
            log_handle.close()


if __name__ == "__main__":
    sys.exit(main())
