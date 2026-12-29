"""Requirement 4: Explicit CPU thread configuration, Ray single-thread override, and NUMA reporting."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Optional

from .constants import DEFAULT_CPU_THREADS_PER_WORKER, MIN_EFFECTIVE_CPU_THREADS


def _parse_meminfo_kb(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-1].lower() == "kb":
            key = parts[-3].rstrip(":")
            try:
                out[key] = int(parts[-2])
            except ValueError:
                pass
    return out


def collect_numa_topology(sys_node_root: Path = Path("/sys/devices/system/node")) -> dict[str, Any]:
    """Read-only NUMA node CPU list & MemTotal/MemFree snapshot."""
    nodes: dict[str, Any] = {}
    if sys_node_root.is_dir():
        for entry in sorted(sys_node_root.iterdir()):
            if not (entry.is_dir() and entry.name.startswith("node") and entry.name[4:].isdigit()):
                continue
            cpulist_file = entry / "cpulist"
            meminfo_file = entry / "meminfo"
            cpulist = cpulist_file.read_text(encoding="utf-8").strip() if cpulist_file.is_file() else ""
            mem = _parse_meminfo_kb(meminfo_file.read_text(encoding="utf-8")) if meminfo_file.is_file() else {}
            nodes[entry.name] = {
                "cpulist": cpulist,
                "mem_total_gib": round(mem.get("MemTotal", 0) / (1024 ** 2), 2),
                "mem_free_gib": round(mem.get("MemFree", 0) / (1024 ** 2), 2),
                "mem_used_gib": round(mem.get("MemUsed", 0) / (1024 ** 2), 2),
            }
    try:
        affinity = sorted(os.sched_getaffinity(0))
        affinity_count = len(affinity)
        affinity_range = f"{affinity[0]}-{affinity[-1]}" if affinity else ""
    except (AttributeError, OSError):
        affinity_count = os.cpu_count() or 1
        affinity_range = "unavailable"
    return {
        "logical_cpu_count": os.cpu_count() or 1,
        "process_affinity_count": affinity_count,
        "process_affinity_range": affinity_range,
        "numa_nodes": nodes,
        "numa_node_count": len(nodes),
    }


def apply_and_record_cpu_threads(
    *,
    target_threads: int = DEFAULT_CPU_THREADS_PER_WORKER,
    min_threads: int = MIN_EFFECTIVE_CPU_THREADS,
    environ: Optional[dict[str, str]] = None,
    torch_mod: Any = None,
    cpu_count_fn: Callable[[], Optional[int]] = os.cpu_count,
    strict: bool = False,
) -> dict[str, Any]:
    """Explicitly configure CPU threads for training worker, overriding Ray's default=1 throttle.

    Detects whether Ray had previously forced ``OMP_NUM_THREADS=1`` (or ``torch.get_num_threads()==1``),
    overrides env vars and ``torch.set_num_threads(effective_target)``, and records effective values.
    """
    env = environ if environ is not None else os.environ
    prior_omp = env.get("OMP_NUM_THREADS")
    prior_mkl = env.get("MKL_NUM_THREADS")
    prior_openblas = env.get("OPENBLAS_NUM_THREADS")

    if torch_mod is None:
        try:
            import torch as torch_mod  # type: ignore
        except Exception:
            torch_mod = None

    prior_torch_threads = int(torch_mod.get_num_threads()) if torch_mod is not None else None
    ray_forced_single_thread = (prior_omp == "1") or (prior_torch_threads == 1)

    avail_cpus = int(cpu_count_fn() or 1)
    effective_target = max(1, min(int(target_threads), avail_cpus))

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS"):
        env[var] = str(effective_target)

    if torch_mod is not None:
        torch_mod.set_num_threads(effective_target)
        effective_torch_threads = int(torch_mod.get_num_threads())
        effective_interop = int(torch_mod.get_num_interop_threads())
    else:
        effective_torch_threads = effective_target
        effective_interop = None

    effective_min = min(int(min_threads), avail_cpus)
    if strict and effective_torch_threads < effective_min:
        raise RuntimeError(
            f"Effective CPU threads ({effective_torch_threads}) < required minimum ({effective_min}); "
            f"prior_omp={prior_omp!r}, target={target_threads}, avail_cpus={avail_cpus}"
        )

    return {
        "requested_target_threads": int(target_threads),
        "available_logical_cpus": avail_cpus,
        "effective_target_threads": effective_target,
        "prior_omp_num_threads": prior_omp,
        "prior_mkl_num_threads": prior_mkl,
        "prior_openblas_num_threads": prior_openblas,
        "prior_torch_num_threads": prior_torch_threads,
        "ray_forced_single_thread_detected": ray_forced_single_thread,
        "effective_omp_num_threads": int(env["OMP_NUM_THREADS"]),
        "effective_mkl_num_threads": int(env["MKL_NUM_THREADS"]),
        "effective_openblas_num_threads": int(env["OPENBLAS_NUM_THREADS"]),
        "effective_torch_num_threads": effective_torch_threads,
        "effective_torch_interop_threads": effective_interop,
        "numa": collect_numa_topology(),
    }
