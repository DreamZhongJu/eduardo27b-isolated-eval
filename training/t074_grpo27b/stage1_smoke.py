"""Stage 1 smoke self-contained 8-GPU launcher for T-074 (3 steps default, kit v4).

Orchestrates the entire 8-GPU layout in a single command:
1. Enforces strict idle-GPU precheck across all 8 GPUs (0..7): query failure,
   incomplete GPU set, any GPU >= 500 MiB, or any compute process aborts
   immediately (never waits for GPUs, never kills other processes).
2. Verifies 24-problem smoke manifest & sha256, read-only weights, disk/quota,
   and refuses to reuse a non-empty smoke directory (never mixes old records).
3. Allocates 5 distinct localhost ports (``s_lb, j_lb, s0, s1, j0``):
   - Launches 2 dedicated Llama-3.1-8B-Instruct Student vLLM servers on GPU 6 & 7
   - Launches 1 Qwen4-35B-A3B Judge vLLM server (TP=2, ``vllm-qwen4`` env) on GPU 4,5
   - Launches ``serving_proxy.py`` with ``--work``, ``--student-port``,
     ``--student-backends <s0_root> <s1_root>``, ``--judge-port``,
     ``--judge-backends <j0_root>``.
4. Waits for HTTP 200 ``/health`` on all backends and both proxy frontends, then
   exports ``STUDENT_API_BASE=http://127.0.0.1:<s_lb>/v1`` and
   ``JUDGE_API_BASE=http://127.0.0.1:<j_lb>/v1``.
5. Launches ``trainer_entry`` with ``CUDA_VISIBLE_DEVICES=0,1,2,3`` explicitly pinned.
6. On exit or signal, terminates trainer and all service process groups,
   verifies GPU release, and writes empirical Stage 1 summary via ``smoke_report.py``.

Supports ``--check-only`` (0 GPU) for dry-run verification.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Optional, Sequence
import urllib.request

from training.t074_grpo27b import config as tcfg
from training.t074_grpo27b import pool_sampler as ps
from training.t074_grpo27b import smoke_report as sr
from training.t074_grpo27b import smoke_output as public
from training.t074_grpo27b.smoke_output import (
    _render_log_line, extract_earliest_error_snippet, format_failure_summary,
)
from training.t074_grpo27b import trainer_entry as te

PRO5000_DIR = Path(__file__).resolve().parents[1] / "a_group_pro5000"
EXPECTED_GPU_INDICES = tuple(range(8))
GPU_IDLE_MEM_LIMIT_MIB = 500
EXPECTED_SMOKE_ORDER_SHA256 = "fd7e416a28c1f2c8b2dd7fced07205a18d6b7eb81ccca8c27038b3a57f2f2bd0"
ESTIMATED_SHM_PEAK_GIB = float(tcfg.T074_HYPERPARAMS["estimated_shm_peak_gib"])
SHM_SAFETY_MARGIN_GIB = float(tcfg.T074_HYPERPARAMS["shm_safety_margin_gib"])
MIN_SHM_FREE_GIB = float(tcfg.T074_HYPERPARAMS["min_shm_free_gib"])
MIN_DATA_FREE_GIB = float(tcfg.T074_HYPERPARAMS["min_data_free_gib"])
SMOKE_CKPT_ROOT = Path("/dev/shm/zhujie_a_group/t074_smoke_ckpt")
QWEN4_REQUIRED_HELP_FLAG = "--language-model-only"
_RAY_SOCK_SUFFIX = "/session_2099-12-31_23-59-59_999999_4194304/sockets/plasma_store"


def make_ray_tmp(base: Path, max_socket_bytes: int = 107) -> Path:
    """Create a short Ray temp dir (ported from ``a_group_pro5000/stage2_pilot.py``).

    Ray puts AF_UNIX sockets under ``_temp_dir``; Linux rejects socket paths over
    107 bytes, so ``<run_dir>/raytmp`` (164 bytes on Pro 5000) can never start Ray.
    """
    tag = "r" + secrets.token_hex(2)
    seen: set[Path] = set()
    candidates = [
        p
        for p in [base, *base.parents, Path("/tmp"), Path(tempfile.gettempdir())]
        if str(p) != "/" and not (p in seen or seen.add(p))
    ]
    for parent in candidates:
        if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
            continue
        raytmp = parent / tag
        if len((str(raytmp) + _RAY_SOCK_SUFFIX).encode("utf-8")) <= max_socket_bytes:
            raytmp.mkdir(mode=0o700, exist_ok=False)
            return raytmp
    raise RuntimeError(f"No usable Ray temp dir within {max_socket_bytes}-byte UNIX socket limit: base={base}")


def build_precedent_base_env(environ: Mapping[str, str], py_exe: Path) -> dict[str, str]:
    """Offline/no-proxy/PATH settings from ``stage2_pilot.base_subprocess_env`` (T-061 live runs)."""
    env = {
        k: v for k, v in environ.items()
        if k.upper() not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
    }
    env.update(
        {
            "USER": environ.get("USER") or "root",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_LOGGING_LEVEL": "INFO",
            "WANDB_MODE": "disabled",
            "RAY_USAGE_STATS_ENABLED": "0",
            "RAY_DEDUP_LOGS": "0",
            "NO_PROXY": "127.0.0.1,localhost,::1",
            "no_proxy": "127.0.0.1,localhost,::1",
            "PATH": f"{py_exe.parent}{os.pathsep}{environ.get('PATH', '/usr/bin:/bin')}",
        }
    )
    return env


def pick_free_ports(preferred: Sequence[int]) -> list[int]:
    """Allocate distinct free localhost TCP ports (1 per preferred slot)."""
    ports: list[int] = []
    used: set[int] = set()
    for p in preferred:
        chosen: Optional[int] = None
        if int(p) > 0 and int(p) not in used:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.bind(("127.0.0.1", int(p)))
                chosen = int(sock.getsockname()[1])
            except OSError:
                chosen = None
            finally:
                sock.close()
        while chosen is None or chosen <= 0 or chosen in used:
            s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s2.bind(("127.0.0.1", 0))
                chosen = int(s2.getsockname()[1])
            finally:
                s2.close()
        used.add(chosen)
        ports.append(chosen)
    if len(set(ports)) != len(preferred) or any(p <= 0 for p in ports):
        raise RuntimeError(f"Failed to allocate {len(preferred)} distinct positive ports: {ports}")
    return ports


def build_student_vllm_cmd(
    py_exe: Path,
    *,
    port: int,
    model_dir: Path = tcfg.STUDENT_MODEL_DIR,
    served_name: str = tcfg.STUDENT_SERVED_NAME,
    gpu_mem_util: float = 0.80,
) -> list[str]:
    return [
        str(py_exe), "-B", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model_dir),
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--max-model-len", "32768",
        "--max-num-seqs", "256",
        "--tensor-parallel-size", "1",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
    ]


def build_qwen4_vllm_env(
    base_env: Mapping[str, str],
    qwen4_py: Path,
    *,
    cuda_visible_devices: str = "4,5",
) -> dict[str, str]:
    """Build isolated environment for ``vllm-qwen4`` matching T-081/T-061 Pro 5000 precedents.

    Sets ``VLLM_USE_FLASHINFER_SAMPLER=0``, prepends ``vllm-qwen4/lib`` to ``LD_LIBRARY_PATH``,
    prepends ``vllm-qwen4/bin`` to ``PATH``, and clears ``PYTHONPATH`` so ``pro5000-fast``
    or kit packages never leak into the ``vllm-qwen4`` venv.
    """
    env = dict(base_env)
    qwen4_bin = qwen4_py.parent
    qwen4_lib = qwen4_bin.parent / "lib"
    old_ld = env.get("LD_LIBRARY_PATH", "")
    old_path = env.get("PATH", "/usr/bin:/bin")
    env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    env["PYTHONPATH"] = ""
    env["LD_LIBRARY_PATH"] = f"{qwen4_lib}:{old_ld}" if old_ld else str(qwen4_lib)
    env["PATH"] = f"{qwen4_bin}:{old_path}" if old_path else str(qwen4_bin)
    return env


def build_qwen4_vllm_cmd(
    qwen4_py: Path,
    *,
    port: int,
    model_dir: Path = tcfg.QWEN4_JUDGE_DIR,
    served_name: str = tcfg.QWEN4_SERVED_NAME,
    gpu_mem_util: float = 0.90,
    help_text: str = "",
) -> list[str]:
    """Build Qwen4-35B-A3B vLLM CLI matching T-081's working Pro 5000 launch."""
    cmd = [
        str(qwen4_py), "-B", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model_dir),
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", f"{float(gpu_mem_util):.2f}",
        "--max-model-len", "32768",
        "--max-num-seqs", "256",
        "--tensor-parallel-size", "2",
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--reasoning-parser", "qwen4",
        "--moe-backend", "triton",
        "--disable-flashinfer-autotune",
    ]
    if "--language-model-only" in help_text:
        cmd.append("--language-model-only")
    return cmd


def probe_qwen4_help(qwen4_py: Path, *, timeout_s: float = 300.0) -> str:
    """Return ``vllm-qwen4`` API-server help; raise if ``--language-model-only`` is absent.

    Same invocation as T-061/T-081 (judge GPUs stay visible; ``--help`` allocates nothing).
    Launching without the flag is exactly the v7 failure, so it must never be skipped silently.
    """
    proc = subprocess.run(
        [str(qwen4_py), "-B", "-m", "vllm.entrypoints.openai.api_server", "--help"],
        env=build_qwen4_vllm_env(os.environ, qwen4_py),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout_s,
        check=False,
    )
    out = proc.stdout or ""
    if QWEN4_REQUIRED_HELP_FLAG not in out:
        hints = [public.diagnostic(line) for line in out.splitlines()[-12:]]
        raise RuntimeError(f"{QWEN4_REQUIRED_HELP_FLAG} not found in vllm-qwen4 --help: "
                           + " | ".join(dict.fromkeys(h for h in hints if h)))
    return out


def verify_fsdp_wrap_classes(model_dir: Path = tcfg.SFT_MERGED_DIR) -> str:
    """Check on the live machine that the explicit FSDP2 wrap classes exist for this model."""
    import importlib

    mcfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    if tcfg.TUTOR_ARCHITECTURE not in (mcfg.get("architectures") or []):
        raise RuntimeError(f"Tutor architectures={mcfg.get('architectures')} != {tcfg.TUTOR_ARCHITECTURE}")
    mt = str(mcfg.get("model_type"))
    mod = importlib.import_module(f"transformers.models.{mt}.modeling_{mt}")
    missing = [c for c in tcfg.FSDP_WRAP_CLASSES if not hasattr(mod, c)]
    if missing:
        raise RuntimeError(f"FSDP2 wrap classes missing from {mod.__name__}: {missing}")
    return "ok"


def build_proxy_cmd(
    py_exe: Path,
    *,
    work_dir: Path,
    student_port: int,
    student_backends: Sequence[str],
    judge_port: int,
    judge_backends: Sequence[str],
    proxy_script: Path = PRO5000_DIR / "serving_proxy.py",
) -> list[str]:
    """Build CLI args matching ``training/a_group_pro5000/serving_proxy.py``."""
    if len(student_backends) != 2:
        raise ValueError(f"Expected 2 student backends, got {len(student_backends)}")
    if len(judge_backends) != 1:
        raise ValueError(f"Expected 1 judge backend, got {len(judge_backends)}")
    return [
        str(py_exe), "-B", str(proxy_script),
        "--work", str(work_dir),
        "--student-port", str(int(student_port)),
        "--student-backends", str(student_backends[0]), str(student_backends[1]),
        "--judge-port", str(int(judge_port)),
        "--judge-backends", str(judge_backends[0]),
    ]


def build_service_plan(
    *,
    py_exe: Path,
    qwen4_py: Path,
    work_dir: Path,
    ports: Sequence[int],
    help_text: str = "",
    proxy_script: Path = PRO5000_DIR / "serving_proxy.py",
) -> dict[str, Any]:
    """Build exact per-GPU service commands and explicit ``CUDA_VISIBLE_DEVICES`` bindings.

    Requires 5 distinct ports: ``(s_lb, j_lb, s0, s1, j0)``.
    """
    if len(ports) != 5:
        raise ValueError(f"Expected 5 ports (s_lb, j_lb, s0, s1, j0), got {len(ports)}")
    if len(set(int(p) for p in ports)) != 5:
        raise ValueError(f"Ports must all be distinct, got {list(ports)}")
    s_lb, j_lb, s0, s1, j0 = [int(p) for p in ports]
    s0_root = f"http://127.0.0.1:{s0}"
    s1_root = f"http://127.0.0.1:{s1}"
    j0_root = f"http://127.0.0.1:{j0}"

    return {
        "ports": {"s_lb": s_lb, "j_lb": j_lb, "s0": s0, "s1": s1, "j0": j0},
        "student_api_base": f"http://127.0.0.1:{s_lb}/v1",
        "judge_api_base": f"http://127.0.0.1:{j_lb}/v1",
        "trainer_cuda_visible_devices": "0,1,2,3",
        "services": [
            {
                "name": "student_0",
                "cuda_visible_devices": "6",
                "health_urls": [f"{s0_root}/health"],
                "cmd": build_student_vllm_cmd(py_exe, port=s0),
                "log": "student_0.log",
            },
            {
                "name": "student_1",
                "cuda_visible_devices": "7",
                "health_urls": [f"{s1_root}/health"],
                "cmd": build_student_vllm_cmd(py_exe, port=s1),
                "log": "student_1.log",
            },
            {
                "name": "qwen4_judge",
                "cuda_visible_devices": "4,5",
                "env_mode": "qwen4_isolated",
                "health_urls": [f"{j0_root}/health"],
                "cmd": build_qwen4_vllm_cmd(qwen4_py, port=j0, help_text=help_text),
                "log": "qwen4_judge.log",
            },
            {
                "name": "serving_proxy",
                "cuda_visible_devices": "",
                "health_urls": [
                    f"http://127.0.0.1:{s_lb}/health",
                    f"http://127.0.0.1:{j_lb}/health",
                ],
                "cmd": build_proxy_cmd(
                    py_exe,
                    work_dir=work_dir,
                    student_port=s_lb,
                    student_backends=[s0_root, s1_root],
                    judge_port=j_lb,
                    judge_backends=[j0_root],
                    proxy_script=proxy_script,
                ),
                "log": "serving_proxy.log",
            },
        ],
    }


def _default_nvidia_smi_query(cmd: Sequence[str]) -> str:
    return subprocess.check_output(list(cmd), text=True, stderr=subprocess.STDOUT, timeout=15)


def check_gpus_idle(
    *,
    expected_indices: Sequence[int] = EXPECTED_GPU_INDICES,
    mem_limit_mib: int = GPU_IDLE_MEM_LIMIT_MIB,
    query_fn: Callable[[Sequence[str]], str] = _default_nvidia_smi_query,
) -> tuple[bool, str, dict[str, Any]]:
    """Strictly verify all 8 GPUs are idle (<500 MiB and 0 compute processes).

    Aborts on:
    - nvidia-smi query error or unparseable output
    - missing or duplicate GPU indices (must match exact 0..7)
    - any GPU memory.used >= mem_limit_mib (500 MiB)
    - any active compute process on any GPU
    """
    mem_cmd = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
    proc_cmd = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]

    try:
        mem_out = query_fn(mem_cmd)
    except Exception as exc:
        return False, f"gpu_mem_query_failed: {exc}", {"mem_by_gpu": {}, "compute_apps": []}

    mem_by_gpu: dict[int, int] = {}
    for raw in mem_out.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            return False, f"gpu_mem_parse_error: {line!r}", {"mem_by_gpu": mem_by_gpu, "compute_apps": []}
        try:
            idx = int(parts[0])
            used = int(float(parts[1]))
        except ValueError:
            return False, f"gpu_mem_parse_error: {line!r}", {"mem_by_gpu": mem_by_gpu, "compute_apps": []}
        if idx in mem_by_gpu:
            return False, f"duplicate_gpu_index: {idx}", {"mem_by_gpu": mem_by_gpu, "compute_apps": []}
        mem_by_gpu[idx] = used

    exp_set = set(int(i) for i in expected_indices)
    if set(mem_by_gpu.keys()) != exp_set:
        return (
            False,
            f"incomplete_gpu_set: got={sorted(mem_by_gpu.keys())} expected={sorted(exp_set)}",
            {"mem_by_gpu": mem_by_gpu, "compute_apps": []},
        )

    busy = {idx: used for idx, used in sorted(mem_by_gpu.items()) if used >= int(mem_limit_mib)}
    if busy:
        return (
            False,
            f"gpu_memory_busy: {busy} (limit < {mem_limit_mib} MiB)",
            {"mem_by_gpu": mem_by_gpu, "compute_apps": []},
        )

    try:
        proc_out = query_fn(proc_cmd)
    except Exception as exc:
        return False, f"gpu_proc_query_failed: {exc}", {"mem_by_gpu": mem_by_gpu, "compute_apps": []}

    compute_apps = [line.strip() for line in proc_out.splitlines() if line.strip()]
    if compute_apps:
        return (
            False,
            f"gpu_compute_process_present: count={len(compute_apps)}",
            {"mem_by_gpu": mem_by_gpu, "compute_apps": compute_apps},
        )

    return True, "ALL_8_GPUS_IDLE", {"mem_by_gpu": mem_by_gpu, "compute_apps": []}


def check_data_quota_gib(
    *,
    quota_output: Optional[str] = None,
    disk_usage_fn: Callable[[str], Any] = shutil.disk_usage,
) -> dict[str, Any]:
    """Check /data and /dev/shm free space plus column-parsed personal /data quota.

    Parses ``quota -u -w`` by whitespace columns (skipping column 0 filesystem/device
    name such as ``/dev/nvme1n1``), handling over-soft ``*`` markers and wrapped
    two-line device names. Raises ``RuntimeError`` containing ``解析失败`` when
    ``quota`` fails or no valid quota row is found (never treats parse failure as 0).
    """
    info: dict[str, Any] = {
        "df_data_free_gib": round(disk_usage_fn("/data").free / (1024.0 ** 3), 2),
        "df_shm_free_gib": round(disk_usage_fn("/dev/shm").free / (1024.0 ** 3), 2),
    }

    if quota_output is None:
        try:
            proc = subprocess.run(
                ["quota", "-u", "-w"],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=10,
                check=False,
            )
            out = proc.stdout or ""
            rc = int(proc.returncode)
        except Exception as exc:
            raise RuntimeError(f"quota 解析失败: 命令执行异常 ({exc})") from exc
    else:
        out = str(quota_output)
        rc = 0

    num_used_re = re.compile(r"^(\d+)(\*?)$")
    num_int_re = re.compile(r"^\d+$")
    parsed_rows: list[tuple[str, int, int, int, bool]] = []
    pending_fs: Optional[str] = None

    for raw in out.splitlines():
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
        snippet = " | ".join(l.strip() for l in out.splitlines() if l.strip())[:240]
        raise RuntimeError(f"quota 解析失败 (rc={rc}): 未找到有效配额行 (stdout={snippet!r})")

    fs_name, used_kb, soft_kb, hard_kb, over_soft = chosen
    info["quota_fs"] = fs_name
    info["quota_over_soft"] = over_soft
    info["quota_used_gib"] = round(used_kb / (1024.0 ** 2), 2)
    info["quota_soft_gib"] = round(soft_kb / (1024.0 ** 2), 2)
    info["quota_hard_gib"] = round(hard_kb / (1024.0 ** 2), 2)
    info["quota_rem_gib"] = round((soft_kb - used_kb) / (1024.0 ** 2), 2)
    return info


def preflight_smoke_inputs(
    *,
    run_dir: Path,
    manifest_dir: Path = tcfg.RUN_DIR / "manifests",
    expected_smoke_sha256: Optional[str] = EXPECTED_SMOKE_ORDER_SHA256,
    sft_dir: Path = tcfg.SFT_MERGED_DIR,
    student_dir: Path = tcfg.STUDENT_MODEL_DIR,
    qwen4_dir: Path = tcfg.QWEN4_JUDGE_DIR,
    check_disk: bool = True,
    disk_info_fn: Callable[[], dict[str, Any]] = check_data_quota_gib,
) -> dict[str, Any]:
    """Verify clean run_dir, 24-problem manifest hash, read-only weights, and disk/quota."""
    stale_markers = (
        run_dir / "t074_step_audit.jsonl",
        run_dir / "t074_smoke_summary.json",
        run_dir / "transcripts" / "t074_lessons.jsonl",
        run_dir / "proxy-student.jsonl",
        run_dir / "proxy-judge.jsonl",
    )
    existing_stale = [str(p) for p in stale_markers if p.exists()]
    if existing_stale:
        raise RuntimeError(
            f"Refusing to reuse non-empty smoke directory {run_dir}; found existing files: {existing_stale}"
        )

    smoke_ids_path = manifest_dir / "smoke_24_ids.jsonl"
    summary_path = manifest_dir / "manifest_summary.json"
    if not smoke_ids_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"Missing smoke_24 manifest files under {manifest_dir}")

    smoke_ids = ps.load_jsonl_ids(smoke_ids_path)
    if len(smoke_ids) != 24 or len(set(smoke_ids)) != 24:
        raise ValueError(f"smoke_24_ids.jsonl must contain 24 unique IDs, got {len(smoke_ids)}")
    actual_sha = ps.sha256_id_list(smoke_ids)
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_sha = str(summary_data.get("smoke_order_sha256") or "")
    if actual_sha != summary_sha:
        raise ValueError(f"smoke_24_ids sha256 mismatch vs manifest_summary.json: {actual_sha} != {summary_sha}")
    if expected_smoke_sha256 is not None and actual_sha != expected_smoke_sha256:
        raise ValueError(f"smoke_24_ids sha256 mismatch vs locked hash: {actual_sha} != {expected_smoke_sha256}")

    for label, d in (("SFT_MERGED", sft_dir), ("STUDENT", student_dir), ("QWEN4", qwen4_dir)):
        if not d.is_dir():
            raise FileNotFoundError(f"Missing {label} weight dir: {d}")
    for shard_name in tcfg.EXPECTED_SFT_SHARD_SHA256:
        if not (sft_dir / shard_name).is_file():
            raise FileNotFoundError(f"Missing SFT shard {shard_name} under {sft_dir}")

    disk_info: dict[str, Any] = {}
    if check_disk:
        disk_info = dict(disk_info_fn())
        disk_info["estimated_shm_peak_gib"] = ESTIMATED_SHM_PEAK_GIB
        disk_info["shm_safety_margin_gib"] = SHM_SAFETY_MARGIN_GIB
        disk_info["min_shm_free_gib"] = MIN_SHM_FREE_GIB
        disk_info["min_data_free_gib"] = MIN_DATA_FREE_GIB
        disk_info["ray_object_store_memory_bytes"] = int(tcfg.T074_HYPERPARAMS["ray_object_store_memory_bytes"])
        if float(disk_info["df_shm_free_gib"]) < MIN_SHM_FREE_GIB:
            raise RuntimeError(
                f"/dev/shm free {disk_info['df_shm_free_gib']} GiB < {MIN_SHM_FREE_GIB} GiB "
                f"(estimated_peak={ESTIMATED_SHM_PEAK_GIB} + margin={SHM_SAFETY_MARGIN_GIB})"
            )
        rem_data = float(disk_info.get("quota_rem_gib", disk_info["df_data_free_gib"]))
        if rem_data < MIN_DATA_FREE_GIB:
            raise RuntimeError(f"/data remaining {rem_data} GiB < {MIN_DATA_FREE_GIB} GiB")

    return {
        "smoke_ids_count": len(smoke_ids),
        "smoke_order_sha256": actual_sha,
        "weights_ok": True,
        "disk": disk_info,
    }


def _wait_health(
    url: str,
    *,
    timeout_s: float = 600.0,
    procs: Sequence[tuple[str, subprocess.Popen]] = (),
) -> None:
    deadline = time.monotonic() + timeout_s
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        for name, p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"Service {name} exited early with rc={p.returncode}")
        try:
            req = urllib.request.Request(url, method="GET")
            with opener.open(req, timeout=5.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Service health check timed out after {timeout_s}s: {url}")


def _terminate_pg(pid: int, grace_s: float = 15.0, *, proc: Optional[subprocess.Popen] = None) -> None:
    # Services and trainer start with start_new_session=True, so pgid == pid. Using it directly
    # also reaches children that outlive an already-exited leader (vLLM workers, Ray daemons).
    pgid = pid
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 3.0)):
        try:
            os.killpg(pgid, sig)
        except OSError:
            return
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            if proc is not None:
                proc.poll()  # reap: an unreaped zombie leader keeps killpg(pgid, 0) succeeding
            try:
                os.killpg(pgid, 0)
            except OSError:
                return
            time.sleep(0.25)


def count_completed_steps(run_dir: Path) -> int:
    """Number of ``step_update_audit`` rows, i.e. optimizer steps that really finished."""
    p = run_dir / "t074_step_audit.jsonl"
    if not p.is_file():
        return 0
    rows = (json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip())
    return sum(1 for r in rows if r.get("event") == "step_update_audit")


class _State:
    stage = "arguments"
    result_dir: Optional[Path] = None


def main(argv: Optional[Sequence[str]] = None, *, output=None) -> int:
    """Separate the public receipt from argparse, libraries and smoke_report output."""
    state = _State()
    stream = sys.stdout if output is None else output

    record = []

    def emit(value: str) -> None:
        record.append(value)
        print(value, file=stream, flush=True)

    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
        try:
            rc = _launch(argv, emit, state)
        except BaseException as exc:
            rc = 130 if isinstance(exc, KeyboardInterrupt) else 1
            if isinstance(exc, SystemExit) and type(exc.code) is int and 0 <= exc.code <= 255:
                rc = exc.code
            if rc == 0:
                emit("usage: T074 smoke [--check-only | --progress] [--run-dir DIR] [--steps 2|3]")
                return 0
            status = "PROGRESS_UNAVAILABLE" if state.stage == "progress" else "T074_SMOKE_FAILED"
            public.receipt(emit, status, rc)
            emit(format_failure_summary(run_dir=Path("."), stage=state.stage,
                                        error_message=public.exception_reason(exc), failed_logs=[]))
        if state.result_dir is not None:
            try:
                public.publish_result(state.result_dir, rc, record)
            except OSError:
                emit("result_receipt: unavailable")
        return rc


def _launch(argv, emit, state) -> int:
    ap = argparse.ArgumentParser(description="T-074 Stage 1 smoke 8-GPU launcher (kit v8)", allow_abbrev=False)
    ap.add_argument("--base", type=Path, default=tcfg.BASE)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=int(tcfg.T074_HYPERPARAMS["stage1_v2_gate_steps"]))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--progress", action="store_true")
    args = ap.parse_args(argv)

    if args.progress:
        state.stage = "progress"
        return public.progress(args.base, args.run_dir, emit)
    if args.steps not in (2, 3):
        raise ValueError(f"Stage 1 smoke steps must be 2 or 3, got {args.steps}")

    state.stage = "plan"
    base = Path(args.base).resolve()
    py_exe = Path(sys.executable)
    qwen4_py = base / "envs" / "vllm-qwen4" / "bin" / "python"
    if not qwen4_py.is_file():
        qwen4_py = py_exe

    run_dir = (
        Path(args.run_dir)
        if args.run_dir is not None
        else (tcfg.RUN_DIR / "smoke" / f"smoke_v8_{time.strftime('%Y%m%d_%H%M%S')}")
    )
    ports = pick_free_ports([18961, 18962, 18971, 18972, 18981])
    help_text = ""
    plan = build_service_plan(
        py_exe=py_exe,
        qwen4_py=qwen4_py,
        work_dir=run_dir,
        ports=ports,
        help_text=help_text,
    )
    eduardo_cfg_dir = base / "source" / "EduardoRL" / "eduardo" / "configs"
    ckpt_dir = SMOKE_CKPT_ROOT / run_dir.name

    if args.check_only:
        run_dir.mkdir(parents=True, exist_ok=True)
        qwen4_flag_probe = "skipped_no_vllm_qwen4_env"
        state.stage = "judge_probe"
        if qwen4_py != py_exe:
            probe_qwen4_help(qwen4_py)
            qwen4_flag_probe = "ok"
        state.stage = "fsdp_wrap"
        verify_fsdp_wrap_classes()
        state.stage = "ray_tmp"
        raytmp = make_ray_tmp(base)
        ray_socket_bytes = len((str(raytmp) + _RAY_SOCK_SUFFIX).encode("utf-8"))
        for k, v in (
            ("USER", os.environ.get("USER", "preflight")),
            ("SERVING_API_KEY", "EMPTY"),
            ("WORK_DIR", str(run_dir)),
            ("EDUARDO_RECIPE_DIR", str(eduardo_cfg_dir.parent)),
            ("EXPERIMENT", "t074_smoke_check"),
            ("STUDENT_API_BASE", plan["student_api_base"]),
            ("JUDGE_API_BASE", plan["judge_api_base"]),
        ):
            os.environ.setdefault(k, v)
        try:
            state.stage = "configuration"
            res = te.run_trainer(
                eduardo_config_dir=eduardo_cfg_dir,
                work_dir=run_dir,
                ckpt_dir=ckpt_dir,
                raytmp=raytmp,
                train_parquet=tcfg.T061_POOL_TRAIN_PARQUET,
                val_parquet=tcfg.DEV100_VAL_PARQUET,
                total_steps=args.steps,
                save_freq=args.steps,
                test_freq=-1,
                check_only=True,
            )
        finally:
            shutil.rmtree(raytmp, ignore_errors=True)
        rc = int(res["rc"])
        if rc:
            rc = rc if 0 < rc <= 255 else 1
            public.receipt(emit, "T074_SMOKE_FAILED", rc)
            emit(format_failure_summary(run_dir=run_dir, stage=state.stage,
                                        error_message="configuration", failed_logs=[]))
            return rc
        public.receipt(emit, "CHECK_ONLY_OK", 0)
        emit(f"smoke_steps: {args.steps}")
        emit(f"lora_hooks_wired: {res['lora_hooks_wired'] is True}")
        emit(f"qwen4_flag_probe: {qwen4_flag_probe}")
        emit("fsdp_wrap_classes: ok")
        emit(f"ray_socket_path_bytes: {ray_socket_bytes} (limit 107)")
        return 0

    # 1. Strict 8-GPU idle guard (never waits, never kills other processes)
    state.stage = "gpu_guard"
    idle_ok, idle_reason, gpu_details = check_gpus_idle()
    if not idle_ok:
        reason = idle_reason.partition(":")[0]
        if reason not in public.GPU_REASONS:
            reason = "message withheld"
        public.receipt(emit, "GPU_BUSY_ABORT", 3)
        emit(f"gpu_guard_reason: {reason}")
        emit(format_failure_summary(run_dir=run_dir, stage=state.stage, error_message=reason, failed_logs=[]))
        return 3

    # 2. Verify clean run_dir, 24-problem manifest, weights, and disk/quota
    state.stage = "inputs"
    pre = preflight_smoke_inputs(run_dir=run_dir)
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    state.result_dir = run_dir
    if qwen4_py.is_file():
        state.stage = "judge_probe"
        help_text = probe_qwen4_help(qwen4_py)
        plan = build_service_plan(
            py_exe=py_exe,
            qwen4_py=qwen4_py,
            work_dir=run_dir,
            ports=ports,
            help_text=help_text,
        )
    state.stage = "manifest"
    ckpt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (run_dir / "smoke_preflight_receipt.json").write_text(
        json.dumps({"gpu_before": gpu_details, "preflight": pre, "ports": plan["ports"]}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    smoke_ids_path = tcfg.RUN_DIR / "manifests" / "smoke_24_ids.jsonl"
    smoke_parquet = run_dir / "data" / "smoke_24.parquet"
    smoke_ids = ps.load_jsonl_ids(smoke_ids_path)
    ps.filter_parquet_by_ordered_ids(tcfg.T061_POOL_TRAIN_PARQUET, smoke_ids, smoke_parquet)

    token = os.environ.get("SERVING_API_KEY") or secrets.token_urlsafe(32)
    base_env = build_precedent_base_env(os.environ, py_exe)
    base_env.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "VLLM_API_KEY": token,
            "SERVING_API_KEY": token,
            "STUDENT_API_BASE": plan["student_api_base"],
            "JUDGE_API_BASE": plan["judge_api_base"],
            "WORK_DIR": str(run_dir),
            "EDUARDO_RECIPE_DIR": str(eduardo_cfg_dir.parent),
            "EXPERIMENT": "t074_stage1_smoke",
        }
    )

    procs: list[tuple[str, subprocess.Popen]] = []
    trainer_proc: Optional[subprocess.Popen] = None

    def _cleanup() -> None:
        nonlocal trainer_proc
        if trainer_proc is not None:
            _terminate_pg(trainer_proc.pid, proc=trainer_proc)
            trainer_proc = None
        for _, p in reversed(procs):
            _terminate_pg(p.pid, proc=p)
        procs.clear()

    def _on_signal(_sig: int, _frame: Any) -> None:
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    rc = 1
    raytmp: Optional[Path] = None
    failure_msg = ""
    failed_logs: list[tuple[str, str]] = []
    service_rc = {}
    timed_out_service = None
    current = None
    state.stage = "service_start"
    try:
        # 3. Launch backends (student_0, student_1, qwen4_judge) + serving_proxy
        for svc in plan["services"]:
            current = svc["name"]
            if svc.get("env_mode") == "qwen4_isolated":
                svc_env = build_qwen4_vllm_env(
                    base_env,
                    qwen4_py,
                    cuda_visible_devices=svc["cuda_visible_devices"],
                )
            else:
                svc_env = dict(base_env)
                svc_env["CUDA_VISIBLE_DEVICES"] = svc["cuda_visible_devices"]
            fh = (run_dir / svc["log"]).open("ab")
            try:
                p = subprocess.Popen(
                    svc["cmd"],
                    env=svc_env,
                    cwd=run_dir,
                    stdin=subprocess.DEVNULL,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                fh.close()
            procs.append((svc["name"], p))

        state.stage = "health"
        # 4. Wait for health checks (backends first, then both proxy frontends)
        for svc in plan["services"]:
            current = svc["name"]
            for url in svc["health_urls"]:
                _wait_health(url, timeout_s=600.0, procs=procs)

        # 5. Launch trainer explicitly pinned to CUDA_VISIBLE_DEVICES=0,1,2,3
        trainer_env = dict(base_env)
        trainer_env["CUDA_VISIBLE_DEVICES"] = plan["trainer_cuda_visible_devices"]
        current = None
        state.stage = "ray_tmp"
        raytmp = make_ray_tmp(base)
        current = state.stage = "trainer"
        trainer_cmd = [
            str(py_exe), "-B", "-m", "training.t074_grpo27b.trainer_entry",
            "--eduardo-config-dir", str(eduardo_cfg_dir),
            "--work-dir", str(run_dir),
            "--ckpt-dir", str(ckpt_dir),
            "--raytmp", str(raytmp),
            "--train-parquet", str(smoke_parquet),
            "--val-parquet", str(tcfg.DEV100_VAL_PARQUET),
            "--total-steps", str(args.steps),
            "--save-freq", str(args.steps),
            "--test-freq", "-1",
        ]
        with (run_dir / "trainer.log").open("ab") as tfh:
            trainer_proc = subprocess.Popen(
                trainer_cmd,
                env=trainer_env,
                cwd=run_dir,
                stdin=subprocess.DEVNULL,
                stdout=tfh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            rc = trainer_proc.wait()
            _terminate_pg(trainer_proc.pid, proc=trainer_proc)
            trainer_proc = None
        if rc != 0:
            failure_msg = "trainer exited"
            service_rc["trainer"] = rc
        else:
            state.stage = "step_audit"
            steps_done = count_completed_steps(run_dir)
            if steps_done != args.steps:
                rc = 6
                emit(f"incomplete_steps: {steps_done}/{args.steps}")
                failure_msg = "incomplete steps"
                service_rc["trainer"] = 0
    except BaseException as exc:
        rc = 143 if isinstance(exc, SystemExit) and exc.code == 143 else 1
        failure_msg = public.exception_reason(exc)
        if state.stage == "health" and isinstance(exc, TimeoutError):
            timed_out_service = current
    finally:
        try:
            if rc != 0:
                for name, proc in procs:
                    # _wait_health checks every backend, including zero exits. The
                    # current URL can belong to a different, perfectly healthy service.
                    code = proc.poll()
                    if code is not None and (code != 0 or state.stage == "health"):
                        service_rc[name] = code
                if timed_out_service and not service_rc:
                    service_rc[timed_out_service] = None
                if current and (current == "trainer" or state.stage == "service_start"):
                    service_rc.setdefault(current, None)
                failed_logs = [(name, public.SERVICES[name]) for name in service_rc if name in public.SERVICES]
        finally:
            previous_stage, state.stage = state.stage, "cleanup"
            _cleanup()
            state.stage = previous_stage

    if raytmp is not None:
        if rc == 0:
            shutil.rmtree(raytmp, ignore_errors=True)
        else:
            emit("ray_tmp_kept: True")
    try:
        after_ok, after_reason, _ = check_gpus_idle()
        release_deadline = time.monotonic() + 60.0
        while not after_ok and time.monotonic() < release_deadline:
            time.sleep(3.0)
            after_ok, after_reason, _ = check_gpus_idle()
        reason = after_reason.partition(":")[0]
        emit(f"gpus_after_ok: {after_ok is True}")
        emit("gpus_after_reason: " + (reason if reason in public.GPU_REASONS else "message withheld"))
    except Exception:
        emit("gpus_after_ok: False")
    try:
        sr.main(["--work-dir", str(run_dir), "--steps", str(args.steps)])
        public.checkpoint_flags(run_dir, emit)
    except (Exception, SystemExit) as exc:
        emit("smoke_report_error: " + public.exception_reason(exc))
    public.receipt(emit, "T074_SMOKE_DONE" if rc == 0 else "T074_SMOKE_FAILED", rc)
    if rc != 0:
        emit(format_failure_summary(run_dir=run_dir, error_message=failure_msg,
                                    stage=state.stage, failed_logs=failed_logs, service_rc=service_rc))
    return int(rc)


if __name__ == "__main__":
    with os.fdopen(os.dup(1), "w") as output, open(os.devnull, "w") as quiet:
        os.dup2(quiet.fileno(), 1)
        os.dup2(quiet.fileno(), 2)
        raise SystemExit(main(output=output))
