"""T-081 runtime protection guards (Inbox #6 Item 5).

Enforces pre-launch and runtime safety invariants:
  1. Idle GPU check: memory.used < 500 MiB and zero active compute processes
     (ignores GPU 6 sensor utilization bug per 资源账本.md).
  2. ``/dev/shm`` free space check.
  3. ``/data`` filesystem free space check (>= 120 GiB) AND personal quota check
     (``soft_limit - used >= 15 GiB``; aborts if quota cannot be read or parsed).
  4. Merged weights MUST NOT be written under ``/data`` (must go to ``/dev/shm``).
  5. Cumulative technical failure rate > 1% aborts execution immediately.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Callable, Optional, Sequence

DEFAULT_MAX_IDLE_GPU_MIB = 500
DEFAULT_MIN_DATA_DISK_FREE_GIB = 120.0
DEFAULT_MIN_DATA_QUOTA_FREE_GIB = 15.0
DEFAULT_MIN_SHM_FREE_GIB = 60.0
DEFAULT_MAX_TECH_FAILURE_RATE = 0.01


def _run_cmd(cmd: Sequence[str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    return int(proc.returncode), proc.stdout or "", proc.stderr or ""


def parse_quota_free_gib(quota_output: str, target_fs_hint: str = "nvme") -> Optional[float]:
    """Parse ``quota -w`` (KiB blocks) or ``quota -s`` output and return (soft_limit - used) in GiB.

    Returns None if quota cannot be parsed.
    """
    if not quota_output or not quota_output.strip():
        return None
    lines = [ln.strip() for ln in quota_output.splitlines() if ln.strip()]
    # Prefer numeric KiB output from `quota -w` (e.g. "/dev/nvme1n1  303038464  314572800  524288000 ...")
    for ln in lines:
        if ln.startswith("/") or (target_fs_hint and target_fs_hint in ln):
            parts = ln.split()
            if len(parts) >= 4:
                used_s = parts[1].rstrip("*")
                soft_s = parts[2]
                # Plain integer KiB
                if used_s.isdigit() and soft_s.isdigit():
                    used_kib = int(used_s)
                    soft_kib = int(soft_s)
                    if soft_kib <= 0:
                        return None
                    return (soft_kib - used_kib) / (1024.0 * 1024.0)
                # Human-readable units from `quota -s` (e.g. 289G, 300G, 15000M)
                def _to_gib(tok: str) -> Optional[float]:
                    m = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)", tok.upper())
                    if not m:
                        return None
                    val = float(m.group(1))
                    unit = m.group(2)
                    if unit == "T":
                        return val * 1024.0
                    if unit == "G":
                        return val
                    if unit == "M":
                        return val / 1024.0
                    if unit == "K" or unit == "":
                        return val / (1024.0 * 1024.0)
                    return None

                u_g = _to_gib(used_s)
                s_g = _to_gib(soft_s)
                if u_g is not None and s_g is not None and s_g > 0:
                    return s_g - u_g
    return None


def check_idle_gpus(
    *,
    required_gpus: int = 8,
    max_used_mib: int = DEFAULT_MAX_IDLE_GPU_MIB,
    runner: Callable[[Sequence[str]], tuple[int, str, str]] = _run_cmd,
) -> dict[str, Any]:
    rc_mem, out_mem, err_mem = runner(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
    )
    if rc_mem != 0:
        return {"ok": False, "error": f"nvidia-smi failed (rc={rc_mem}): {err_mem.strip()}"}

    rc_proc, out_proc, _ = runner(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]
    )
    active_procs = [ln.strip() for ln in out_proc.splitlines() if ln.strip()] if rc_proc == 0 else []

    gpu_mem: dict[int, int] = {}
    busy: list[int] = []
    for ln in out_mem.splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 2:
            continue
        idx = int(parts[0])
        mib = int(float(parts[1]))
        gpu_mem[idx] = mib
        if mib >= int(max_used_mib):
            busy.append(idx)

    idle = sorted(i for i in gpu_mem if i not in busy)
    ok = (len(idle) >= int(required_gpus)) and (len(active_procs) == 0)
    return {
        "ok": ok,
        "required_gpus": int(required_gpus),
        "idle_gpus": idle,
        "busy_gpus": sorted(busy),
        "active_compute_procs": len(active_procs),
        "gpu_mem_mib": gpu_mem,
    }


def check_storage_and_quota(
    *,
    data_path: str = "/data",
    shm_path: str = "/dev/shm",
    min_data_disk_free_gib: float = DEFAULT_MIN_DATA_DISK_FREE_GIB,
    min_quota_free_gib: float = DEFAULT_MIN_DATA_QUOTA_FREE_GIB,
    min_shm_free_gib: float = DEFAULT_MIN_SHM_FREE_GIB,
    disk_usage_fn: Callable[[str], Any] = shutil.disk_usage,
    runner: Callable[[Sequence[str]], tuple[int, str, str]] = _run_cmd,
) -> dict[str, Any]:
    errors: list[str] = []

    du_data = disk_usage_fn(data_path)
    data_free_gib = float(du_data.free) / (1024.0 ** 3)
    if data_free_gib < float(min_data_disk_free_gib):
        errors.append(
            f"data_disk_free_below_min: {data_free_gib:.2f} GiB < {min_data_disk_free_gib:.2f} GiB"
        )

    du_shm = disk_usage_fn(shm_path)
    shm_free_gib = float(du_shm.free) / (1024.0 ** 3)
    if shm_free_gib < float(min_shm_free_gib):
        errors.append(
            f"shm_free_below_min: {shm_free_gib:.2f} GiB < {min_shm_free_gib:.2f} GiB"
        )

    rc_q, out_q, err_q = runner(["quota", "-w"])
    quota_free_gib = parse_quota_free_gib(out_q) if rc_q == 0 else None
    if quota_free_gib is None:
        rc_qs, out_qs, _ = runner(["quota", "-s"])
        quota_free_gib = parse_quota_free_gib(out_qs) if rc_qs == 0 else None

    if quota_free_gib is None:
        errors.append(f"quota_unreadable: rc={rc_q} err={err_q.strip()}")
    elif quota_free_gib < float(min_quota_free_gib):
        errors.append(
            f"quota_free_below_min: {quota_free_gib:.2f} GiB < {min_quota_free_gib:.2f} GiB"
        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "data_free_gib": round(data_free_gib, 2),
        "shm_free_gib": round(shm_free_gib, 2),
        "quota_free_gib": round(quota_free_gib, 2) if quota_free_gib is not None else None,
        "min_data_disk_free_gib": float(min_data_disk_free_gib),
        "min_quota_free_gib": float(min_quota_free_gib),
        "min_shm_free_gib": float(min_shm_free_gib),
    }


def assert_merged_weight_not_on_data(
    merged_dir: str | Path,
    *,
    data_root: str | Path = "/data",
) -> None:
    """Refuse writing merged 27B weights (~51 GiB) anywhere under /data."""
    m_str = str(Path(merged_dir)).replace("\\", "/")
    d_str = str(Path(data_root)).replace("\\", "/").rstrip("/")
    if m_str == d_str or m_str.startswith(d_str + "/"):
        raise ValueError(
            f"FORBIDDEN: merged weights must NEVER be written under {d_str} (got {m_str}); use /dev/shm"
        )
    try:
        m_res = str(Path(merged_dir).resolve()).replace("\\", "/")
        d_res = str(Path(data_root).resolve()).replace("\\", "/").rstrip("/")
        if m_res == d_res or m_res.startswith(d_res + "/"):
            raise ValueError(
                f"FORBIDDEN: resolved merged weight path {m_res} lies under {d_res}; use /dev/shm"
            )
    except OSError:
        pass


class TechFailureGuard:
    """Cumulative technical failure monitor: aborts as soon as failures / calls > 1%."""

    def __init__(self, max_rate: float = DEFAULT_MAX_TECH_FAILURE_RATE) -> None:
        self.max_rate = float(max_rate)
        self.total_calls = 0
        self.total_failures = 0

    def record(self, calls: int, failures: int) -> None:
        self.total_calls += int(calls)
        self.total_failures += int(failures)

    @property
    def rate(self) -> float:
        return (self.total_failures / self.total_calls) if self.total_calls > 0 else 0.0

    def is_breached(self) -> bool:
        return self.total_calls > 0 and self.rate > self.max_rate

    def assert_ok(self) -> None:
        if self.is_breached():
            raise RuntimeError(
                f"TECH_FAILURE_ABORT: {self.total_failures}/{self.total_calls} "
                f"({self.rate:.4%}) > {self.max_rate:.2%} stop threshold"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.total_calls,
            "failures": self.total_failures,
            "fail_rate": round(self.rate, 6),
            "max_rate": self.max_rate,
            "breached": self.is_breached(),
        }


def run_preflight_guards(
    *,
    required_gpus: int = 8,
    min_shm_free_gib: float = DEFAULT_MIN_SHM_FREE_GIB,
    min_data_disk_free_gib: float = DEFAULT_MIN_DATA_DISK_FREE_GIB,
    min_quota_free_gib: float = DEFAULT_MIN_DATA_QUOTA_FREE_GIB,
    merged_dirs: Sequence[str | Path] = (),
    runner: Callable[[Sequence[str]], tuple[int, str, str]] = _run_cmd,
    disk_usage_fn: Callable[[str], Any] = shutil.disk_usage,
) -> dict[str, Any]:
    """Run all Stage 1/2/3 pre-launch hardware & storage guards."""
    for md in merged_dirs:
        assert_merged_weight_not_on_data(md)
    gpu_res = check_idle_gpus(required_gpus=required_gpus, runner=runner)
    st_res = check_storage_and_quota(
        min_data_disk_free_gib=min_data_disk_free_gib,
        min_quota_free_gib=min_quota_free_gib,
        min_shm_free_gib=min_shm_free_gib,
        disk_usage_fn=disk_usage_fn,
        runner=runner,
    )
    ok = bool(gpu_res.get("ok") and st_res.get("ok"))
    return {
        "ok": ok,
        "gpu": gpu_res,
        "storage": st_res,
    }
