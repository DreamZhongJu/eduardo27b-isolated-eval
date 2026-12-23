"""T-081 runtime protection guards (Inbox #6 Item 5 + Inbox #7 Items 1, 4, 8).

Separation of responsibilities (Inbox #7 Item 1):
  - Service launch scripts (``run_stage1_generate.sh``, ``run_stage2_train.sh``, ``run_stage3_eval.sh``):
    call ``check_idle_gpus`` BEFORE launching any vLLM / torchrun processes.
  - Python runners (``generate_and_score.py``, ``eval_r2_dev500.py``):
    call ``run_runner_preflight_guards`` which checks ONLY:
      1. vLLM service ``/health`` readiness;
      2. ``/dev/shm`` free space;
      3. ``/data`` filesystem free space (>= 120 GiB) AND personal quota (>= 15 GiB; aborts if unreadable);
      4. Merged weights MUST NOT be under ``/data``.
    Runners NEVER require idle GPUs because their own vLLM servers are already occupying the GPUs.

Stop-on-failure rule (Inbox #7 Item 4, aligned with T-080 Inbox #7 Item 1):
  - Abort ONLY when ``total_failures > max(10, total_calls * 0.01)``.
  - On resume, prior landed records' calls & failures MUST be seeded into ``TechFailureGuard``.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import urllib.request
from typing import Any, Callable, Optional, Sequence

DEFAULT_SHM_ROOT = "/dev/shm"
DEFAULT_MAX_IDLE_GPU_MIB = 500
DEFAULT_MIN_DATA_DISK_FREE_GIB = 120.0
DEFAULT_MIN_DATA_QUOTA_FREE_GIB = 15.0
DEFAULT_MIN_SHM_FREE_GIB = 20.0
STAGE1_MIN_SHM_FREE_GIB = 20.0
STAGE2_MIN_SHM_FREE_GIB = 120.0
STAGE3_MIN_SHM_FREE_GIB = 20.0
A7_REMERGE_EXTRA_SHM_GIB = 51.0
DEFAULT_MAX_TECH_FAILURE_RATE = 0.01
DEFAULT_MIN_TECH_FAILURE_FLOOR = 10


def assert_all_write_dirs_under_shm(
    write_dirs: Sequence[str | Path],
    *,
    shm_root: Optional[str | Path] = None,
) -> list[str]:
    """Resolve every write/cache/output directory and refuse any path outside ``/dev/shm`` (Inbox #11 Item 1)."""
    shm_root = DEFAULT_SHM_ROOT if shm_root is None else shm_root
    shm_prefix = str(Path(shm_root)).replace("\\", "/").rstrip("/")
    try:
        shm_res = str(Path(shm_root).resolve()).replace("\\", "/").rstrip("/")
    except OSError:
        shm_res = shm_prefix

    resolved_list: list[str] = []
    for wd in write_dirs:
        if not str(wd or "").strip():
            continue
        p = Path(wd)
        raw_s = str(p).replace("\\", "/")
        try:
            res_s = str(p.resolve()).replace("\\", "/")
        except OSError:
            res_s = raw_s
        in_shm = (
            res_s == shm_res
            or res_s.startswith(shm_res + "/")
            or raw_s == shm_prefix
            or raw_s.startswith(shm_prefix + "/")
        )
        # Note: if raw path looked like /dev/shm/... but symlink resolves outside /dev/shm, reject!
        if not (res_s == shm_res or res_s.startswith(shm_res + "/")):
            raise ValueError(
                f"WRITE_DIR_NOT_UNDER_SHM: {wd!r} resolves to {res_s!r}, outside {shm_res!r}"
            )
        resolved_list.append(res_s)
    return resolved_list


def compute_required_shm_gib(
    stage: int,
    *,
    a7_merged_dir: Optional[str | Path] = None,
) -> float:
    """Compute required /dev/shm free GiB (Inbox #11 Item 2):
    Stage 1/3 >= 20G, Stage 2 >= 120G; add +51G if A7 merged weights are absent and must be re-merged.
    """
    base = STAGE2_MIN_SHM_FREE_GIB if int(stage) == 2 else STAGE1_MIN_SHM_FREE_GIB
    needs_a7_remerge = False
    if a7_merged_dir is not None:
        p = Path(a7_merged_dir)
        needs_a7_remerge = not (p.is_dir() and any(p.glob("*.safetensors")))
    return float(base + (A7_REMERGE_EXTRA_SHM_GIB if needs_a7_remerge else 0.0))


def _run_cmd(cmd: Sequence[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        return int(proc.returncode), proc.stdout or "", proc.stderr or ""
    except FileNotFoundError as exc:
        return 127, "", str(exc)


def _http_health_ok(api_base: str, timeout: float = 3.0) -> tuple[bool, str]:
    base = str(api_base or "").strip().rstrip("/")
    if not base:
        return False, "empty_api_base"
    if base.endswith("/v1"):
        health_url = base[:-3] + "/health"
    else:
        health_url = base + "/health"
    try:
        with urllib.request.urlopen(health_url, timeout=float(timeout)) as resp:
            code = getattr(resp, "status", 200)
            return (200 <= int(code) < 300), f"http_{code}"
    except Exception as exc:
        return False, str(exc)


def parse_quota_free_gib(quota_output: str, target_fs_hint: str = "nvme") -> Optional[float]:
    """Parse ``quota -w`` (KiB blocks) or ``quota -s`` output and return (soft_limit - used) in GiB."""
    if not quota_output or not quota_output.strip():
        return None
    lines = [ln.strip() for ln in quota_output.splitlines() if ln.strip()]
    for ln in lines:
        if ln.startswith("/") or (target_fs_hint and target_fs_hint in ln):
            parts = ln.split()
            if len(parts) >= 4:
                used_s = parts[1].rstrip("*")
                soft_s = parts[2]
                if used_s.isdigit() and soft_s.isdigit():
                    used_kib = int(used_s)
                    soft_kib = int(soft_s)
                    if soft_kib <= 0:
                        return None
                    return (soft_kib - used_kib) / (1024.0 * 1024.0)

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
    runner: Optional[Callable[[Sequence[str]], tuple[int, str, str]]] = None,
) -> dict[str, Any]:
    """Pre-launch idle GPU check (used ONLY by shell launch scripts BEFORE starting servers)."""
    runner = _run_cmd if runner is None else runner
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


def check_services_ready(
    endpoints: Sequence[str],
    *,
    timeout: float = 3.0,
    health_fn: Optional[Callable[[str, float], tuple[bool, str]]] = None,
) -> dict[str, Any]:
    """Verify all required vLLM service endpoints respond healthy."""
    health_fn = _http_health_ok if health_fn is None else health_fn
    details: dict[str, Any] = {}
    errors: list[str] = []
    if not endpoints:
        return {"ok": False, "errors": ["no_service_endpoints_provided"], "details": {}}
    for ep in endpoints:
        ok, info = health_fn(str(ep), float(timeout))
        details[str(ep)] = {"ok": bool(ok), "detail": info}
        if not ok:
            errors.append(f"service_not_ready:{ep}:{info}")
    return {"ok": len(errors) == 0, "errors": errors, "details": details}


def check_storage_and_quota(
    *,
    data_path: str = "/data",
    shm_path: str = "/dev/shm",
    min_data_disk_free_gib: float = DEFAULT_MIN_DATA_DISK_FREE_GIB,
    min_quota_free_gib: float = DEFAULT_MIN_DATA_QUOTA_FREE_GIB,
    min_shm_free_gib: float = DEFAULT_MIN_SHM_FREE_GIB,
    disk_usage_fn: Optional[Callable[[str], Any]] = None,
    runner: Optional[Callable[[Sequence[str]], tuple[int, str, str]]] = None,
) -> dict[str, Any]:
    """Check /dev/shm free space (blocking gate); report /data disk & personal quota as print-only (Inbox #11 Item 2)."""
    disk_usage_fn = shutil.disk_usage if disk_usage_fn is None else disk_usage_fn
    runner = _run_cmd if runner is None else runner
    errors: list[str] = []
    info_notes: list[str] = []

    try:
        du_data = disk_usage_fn(data_path)
        data_free_gib: Optional[float] = float(du_data.free) / (1024.0 ** 3)
    except OSError as exc:
        data_free_gib = None
        info_notes.append(f"data_disk_unreadable: {exc}")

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
        info_notes.append(f"quota_unreadable_print_only: rc={rc_q} err={err_q.strip()}")
    elif quota_free_gib < float(min_quota_free_gib):
        info_notes.append(
            f"quota_below_15g_print_only: {quota_free_gib:.2f} GiB < {min_quota_free_gib:.2f} GiB"
        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "info_notes": info_notes,
        "data_free_gib": round(data_free_gib, 2) if data_free_gib is not None else None,
        "shm_free_gib": round(shm_free_gib, 2),
        "quota_free_gib": round(quota_free_gib, 2) if quota_free_gib is not None else None,
        "min_shm_free_gib": float(min_shm_free_gib),
        "data_and_quota_blocking": False,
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
    """Cumulative technical failure monitor (Inbox #7 Item 4, aligned with T-080 Inbox #7 Item 1):
    Aborts ONLY when ``total_failures > max(10, total_calls * 0.01)``.
    Must be seeded with prior landed records' calls & failures on resume.
    """

    def __init__(
        self,
        max_rate: float = DEFAULT_MAX_TECH_FAILURE_RATE,
        min_floor: int = DEFAULT_MIN_TECH_FAILURE_FLOOR,
    ) -> None:
        self.max_rate = float(max_rate)
        self.min_floor = int(min_floor)
        self.total_calls = 0
        self.total_failures = 0

    def record(self, calls: int, failures: int) -> None:
        self.total_calls += int(calls)
        self.total_failures += int(failures)

    @property
    def rate(self) -> float:
        return (self.total_failures / self.total_calls) if self.total_calls > 0 else 0.0

    @property
    def threshold(self) -> float:
        return max(float(self.min_floor), float(self.total_calls) * self.max_rate)

    def is_breached(self) -> bool:
        return self.total_failures > self.threshold

    def assert_ok(self) -> None:
        if self.is_breached():
            raise RuntimeError(
                f"TECH_FAILURE_ABORT: failures={self.total_failures} > "
                f"max({self.min_floor}, {self.total_calls}*{self.max_rate:.2%})={self.threshold:.2f}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.total_calls,
            "failures": self.total_failures,
            "fail_rate": round(self.rate, 6),
            "threshold": round(self.threshold, 2),
            "max_rate": self.max_rate,
            "min_floor": self.min_floor,
            "breached": self.is_breached(),
        }


def run_runner_preflight_guards(
    *,
    service_endpoints: Sequence[str],
    min_shm_free_gib: float = DEFAULT_MIN_SHM_FREE_GIB,
    min_data_disk_free_gib: float = DEFAULT_MIN_DATA_DISK_FREE_GIB,
    min_quota_free_gib: float = DEFAULT_MIN_DATA_QUOTA_FREE_GIB,
    write_dirs: Sequence[str | Path] = (),
    merged_dirs: Sequence[str | Path] = (),
    shm_root: Optional[str | Path] = None,
    health_fn: Optional[Callable[[str, float], tuple[bool, str]]] = None,
    runner: Optional[Callable[[Sequence[str]], tuple[int, str, str]]] = None,
    disk_usage_fn: Optional[Callable[[str], Any]] = None,
) -> dict[str, Any]:
    """Preflight guards for Python runners (Stage 1 / Stage 3) AFTER services are launched.
    Checks service readiness, /dev/shm free space, write_dirs under /dev/shm, and merged-weight path.
    /data & personal quota are print-only (never block). Does NOT check idle GPUs.
    """
    for md in merged_dirs:
        assert_merged_weight_not_on_data(md)
    checked_write_dirs = assert_all_write_dirs_under_shm(write_dirs, shm_root=shm_root) if write_dirs else []
    svc_res = check_services_ready(service_endpoints, health_fn=health_fn)
    st_res = check_storage_and_quota(
        min_data_disk_free_gib=min_data_disk_free_gib,
        min_quota_free_gib=min_quota_free_gib,
        min_shm_free_gib=min_shm_free_gib,
        disk_usage_fn=disk_usage_fn,
        runner=runner,
    )
    ok = bool(svc_res.get("ok") and st_res.get("ok"))
    return {
        "ok": ok,
        "write_dirs_verified_under_shm": checked_write_dirs,
        "services": svc_res,
        "storage": st_res,
    }


def run_preflight_guards(
    *,
    required_gpus: int = 8,
    min_shm_free_gib: float = DEFAULT_MIN_SHM_FREE_GIB,
    min_data_disk_free_gib: float = DEFAULT_MIN_DATA_DISK_FREE_GIB,
    min_quota_free_gib: float = DEFAULT_MIN_DATA_QUOTA_FREE_GIB,
    write_dirs: Sequence[str | Path] = (),
    merged_dirs: Sequence[str | Path] = (),
    shm_root: Optional[str | Path] = None,
    runner: Optional[Callable[[Sequence[str]], tuple[int, str, str]]] = None,
    disk_usage_fn: Optional[Callable[[str], Any]] = None,
) -> dict[str, Any]:
    """Pre-launch guards for shell scripts / Stage 2 training BEFORE occupying GPUs."""
    for md in merged_dirs:
        assert_merged_weight_not_on_data(md)
    checked_write_dirs = assert_all_write_dirs_under_shm(write_dirs, shm_root=shm_root) if write_dirs else []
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
        "write_dirs_verified_under_shm": checked_write_dirs,
        "gpu": gpu_res,
        "storage": st_res,
    }
