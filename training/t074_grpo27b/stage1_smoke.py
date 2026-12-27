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
        tail = " | ".join(_sanitize_error_line(x) for x in out.splitlines()[-6:] if x.strip())
        raise RuntimeError(f"{QWEN4_REQUIRED_HELP_FLAG} not found in vllm-qwen4 --help (rc={proc.returncode}): {tail}")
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


_TRACE_STRUCT_RE = re.compile(r'(File "[^"]+", line \d+|^={3}|^-{3}|During handling of|direct cause of)')
_ERROR_START_RE = re.compile(
    r"(Traceback \(most recent call last\):|\bERROR\b|RuntimeError:|CUDA error|ValueError:|"
    r"TypeError:|AssertionError:|OutOfMemoryError|FileNotFoundError:|ModuleNotFoundError:|"
    r"ImportError:|GateTimeoutError:|Exception:|\bOOM\b)"
)
_ROOT_CAUSE_RE = re.compile(
    r"(RuntimeError:|CUDA error|cudaError\w+|ValueError:|TypeError:|AssertionError:|"
    r"OutOfMemoryError|FileNotFoundError:|ModuleNotFoundError:|ImportError:|"
    r"GateTimeoutError:|KeyError:|AttributeError:|EngineDeadError|Worker failed with error|"
    r"Failed to start|Address already in use)"
)
_TECH_ERROR_RE = re.compile(
    r"(CUDA|cudaError|out of memory|OutOfMemory|Address already in use|EngineDeadError|NCCL|No space left|quota)",
    re.IGNORECASE,
)
# Libraries and modules that parse problem/dialogue text and may quote it in exception messages.
_PROSE_FRAME_RE = re.compile(r"(/eduardo/|/json/|math_verify|latex2sympy|/openai/|/httpx/|/pydantic|/ast\.py|/re/|sympy)")
_EXC_TYPE_RE = re.compile(r"^(.*?\b\w*(?:Error|Exception|Interrupt)\b(?:\(\w+\))?):\s*\S")
_FRAME_RE = re.compile(r'File "([^"]+)", line \d+')


def _withhold_exception_message(raw_lines: Sequence[str], i: int) -> Optional[str]:
    """Keep only the exception type when its origin is unknown or handles problem/dialogue text."""
    m = _EXC_TYPE_RE.search(raw_lines[i])
    if m is None or _TECH_ERROR_RE.search(raw_lines[i]) or _FRAME_RE.search(raw_lines[i]):
        return None
    if i and _FRAME_RE.search(raw_lines[i - 1]):
        return None  # source line inside a traceback
    frame = next((f.group(1) for j in range(i - 1, max(-1, i - 60), -1) if (f := _FRAME_RE.search(raw_lines[j]))), None)
    if frame is not None and not _PROSE_FRAME_RE.search(frame):
        return None
    return f"{_sanitize_error_line(m.group(1), own=True)}: [message withheld; see server log]"


def _render_log_line(raw_lines: Sequence[str], i: int) -> str:
    body = _withhold_exception_message(raw_lines, i)
    if body is None:
        body = _sanitize_error_line(raw_lines[i], prev=raw_lines[i - 1] if i else None)
    return f"L{i + 1}: {body}"


_SENSITIVE_PROSE_RE = re.compile(
    r'([\'"]messages[\'"]\s*:|[\'"]raw_prompt[\'"]\s*:|[\'"]problem[\'"]\s*:|'
    r'[\'"]ground_truth[\'"]\s*:|[\'"]transfer_problem[\'"]\s*:|'
    r'[\'"]student_response[\'"]\s*:|[\'"]teacher_turn[\'"]\s*:|'
    r'<think>|\\boxed\{|[\'"](role|content|prompt|answer|solution|question|text)[\'"]\s*:|'
    r'\b(problem|question|solution|answer|student|teacher)\s*:)',
    re.IGNORECASE,
)


def _sanitize_error_line(line: str, *, max_chars: int = 240, prev: Optional[str] = None, own: bool = False) -> str:
    """Redact a log line. ``prev`` marks source lines after ``File "..."``; ``own`` is launcher-made text."""
    clean = line.rstrip("\r\n")
    is_source_line = prev is not None and re.search(r'File "[^"]+", line \d+', prev) is not None
    if clean.strip() and not own and not is_source_line and not (
        _TRACE_STRUCT_RE.search(clean) or _ERROR_START_RE.search(clean) or _ROOT_CAUSE_RE.search(clean)
    ):
        return "[non-error line omitted]"  # allow-list: free text may hold problem or dialogue content
    if _SENSITIVE_PROSE_RE.search(clean):
        return "[REDACTED_DIALOGUE_OR_PROBLEM_LINE]"
    if len(clean) > max_chars:
        return clean[: max_chars - 14] + "...[truncated]"
    return clean


def extract_earliest_error_snippet(
    log_path: Path,
    *,
    max_head_lines: int = 15,
    max_root_lines: int = 10,
) -> list[str]:
    """Extract earliest failure block + root-cause error lines without problem/dialogue text."""
    p = Path(log_path)
    if not p.is_file():
        return [f"(log missing: {p.name})"]
    raw_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    if not raw_lines:
        return [f"(log empty: {p.name})"]

    first_idx: Optional[int] = None
    for idx, line in enumerate(raw_lines):
        if _ERROR_START_RE.search(line):
            first_idx = idx
            break

    out: list[str] = []
    seen_idx: set[int] = set()
    if first_idx is None:
        start = max(0, len(raw_lines) - max_head_lines)
        for i in range(start, len(raw_lines)):
            out.append(_render_log_line(raw_lines, i))
        return out

    end_head = min(len(raw_lines), first_idx + max_head_lines)
    for i in range(first_idx, end_head):
        out.append(_render_log_line(raw_lines, i))
        seen_idx.add(i)

    root_hits: list[int] = []
    for i in range(first_idx, len(raw_lines)):
        if i not in seen_idx and _ROOT_CAUSE_RE.search(raw_lines[i]):
            root_hits.append(i)
            if len(root_hits) >= max_root_lines:
                break
    if root_hits:
        out.append("--- earliest_root_cause_lines ---")
        for i in root_hits:
            out.append(_render_log_line(raw_lines, i))
    return out


def format_failure_summary(
    *,
    run_dir: Path,
    error_message: str,
    failed_logs: Sequence[tuple[str, str]],
) -> str:
    """Format sanitized failure summary block for launcher stdout & progress checker."""
    lines = [
        "===FAILURE_SUMMARY_BEGIN===",
        f"failure_reason: {_sanitize_error_line(error_message, own=True)}",
    ]
    for label, log_name in failed_logs:
        lines.append(f"--- failed_service: {label} ({log_name}) ---")
        for snippet_line in extract_earliest_error_snippet(run_dir / log_name):
            lines.append(snippet_line)
    lines.append("===FAILURE_SUMMARY_END===")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-074 Stage 1 smoke 8-GPU launcher (kit v8)")
    ap.add_argument("--base", type=Path, default=tcfg.BASE)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=int(tcfg.T074_HYPERPARAMS["stage1_v2_gate_steps"]))
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)

    if args.steps not in (2, 3):
        raise ValueError(f"Stage 1 smoke steps must be 2 or 3, got {args.steps}")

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
        if qwen4_py != py_exe:
            probe_qwen4_help(qwen4_py)
            qwen4_flag_probe = "ok"
        fsdp_wrap_classes = verify_fsdp_wrap_classes()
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
        print(f"status: {res['status']}")
        print(f"rc: {res['rc']}")
        print("calls: 0")
        print("failures: 0")
        print(f"smoke_steps: {args.steps}")
        print(f"ports: {plan['ports']}")
        print(f"trainer_cuda_visible_devices: {plan['trainer_cuda_visible_devices']}")
        print(f"service_gpus: {','.join(s['name'] + '=' + s['cuda_visible_devices'] for s in plan['services'])}")
        print(f"lora_hooks_wired: {res['lora_hooks_wired']}")
        print(f"qwen4_flag_probe: {qwen4_flag_probe}")
        print(f"fsdp_wrap_classes: {fsdp_wrap_classes}")
        print(f"ray_socket_path_bytes: {ray_socket_bytes} (limit 107)")
        return int(res["rc"])

    # 1. Strict 8-GPU idle guard (never waits, never kills other processes)
    idle_ok, idle_reason, gpu_details = check_gpus_idle()
    if not idle_ok:
        print("status: GPU_BUSY_ABORT")
        print("rc: 3")
        print("calls: 0")
        print("failures: 0")
        print(f"gpu_guard_reason: {idle_reason}")
        print(f"gpus_before: {gpu_details['mem_by_gpu']}")
        return 3

    # 2. Verify clean run_dir, 24-problem manifest, weights, and disk/quota
    pre = preflight_smoke_inputs(run_dir=run_dir)
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if qwen4_py.is_file():
        try:
            help_text = probe_qwen4_help(qwen4_py)
        except Exception as exc:
            print(
                format_failure_summary(
                    run_dir=run_dir,
                    error_message=f"qwen4_py --help probe failed: {type(exc).__name__}: {exc}",
                    failed_logs=[],
                ),
                flush=True,
            )
            return 1
        plan = build_service_plan(
            py_exe=py_exe,
            qwen4_py=qwen4_py,
            work_dir=run_dir,
            ports=ports,
            help_text=help_text,
        )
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
    svc_log_map = {svc["name"]: svc["log"] for svc in plan["services"]}
    try:
        # 3. Launch backends (student_0, student_1, qwen4_judge) + serving_proxy
        for svc in plan["services"]:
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

        # 4. Wait for health checks (backends first, then both proxy frontends)
        for svc in plan["services"]:
            for url in svc["health_urls"]:
                _wait_health(url, timeout_s=600.0, procs=procs)

        # 5. Launch trainer explicitly pinned to CUDA_VISIBLE_DEVICES=0,1,2,3
        trainer_env = dict(base_env)
        trainer_env["CUDA_VISIBLE_DEVICES"] = plan["trainer_cuda_visible_devices"]
        raytmp = make_ray_tmp(base)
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
        steps_done = count_completed_steps(run_dir)
        if rc == 0 and steps_done != args.steps:
            rc = 6
            print(f"incomplete_steps: {steps_done}/{args.steps}")
        if rc != 0:
            failure_msg = (
                f"trainer exited 0 but only {steps_done}/{args.steps} steps completed"
                if rc == 6 and steps_done != args.steps
                else f"trainer_entry exited with rc={rc}"
            )
            failed_logs.append(("trainer", "trainer.log"))
            for name, p in procs:
                if p.poll() is not None and p.returncode != 0:
                    failed_logs.append((name, svc_log_map[name]))
    except Exception as exc:
        rc = 1
        failure_msg = f"{type(exc).__name__}: {exc}"
        for name, p in procs:
            if p.poll() is not None and p.returncode != 0:
                failed_logs.append((name, svc_log_map[name]))
        if not failed_logs:
            for svc in plan["services"]:
                if (run_dir / svc["log"]).is_file():
                    failed_logs.append((svc["name"], svc["log"]))
    finally:
        _cleanup()

    if raytmp is not None:
        if rc == 0:
            shutil.rmtree(raytmp, ignore_errors=True)
        else:
            print(f"ray_tmp_kept: {raytmp}")  # Ray worker logs, needed to diagnose a failed run
    after_ok, after_reason, after_details = check_gpus_idle()
    release_deadline = time.monotonic() + 60.0  # driver memory release lags process exit
    while not after_ok and time.monotonic() < release_deadline:
        time.sleep(3.0)
        after_ok, after_reason, after_details = check_gpus_idle()
    try:
        sr.main(["--work-dir", str(run_dir), "--steps", str(args.steps)])
    except Exception as exc:
        print(f"smoke_report_error: {type(exc).__name__}: {exc}")
    print(f"run_dir: {run_dir}")
    print(f"status: {'T074_SMOKE_DONE' if rc == 0 else 'T074_SMOKE_FAILED'}")
    print(f"rc: {rc}")
    print("calls: 0")
    print(f"failures: {0 if rc == 0 else 1}")
    print(f"gpus_after_ok: {after_ok}")
    print(f"gpus_after_reason: {after_reason}")
    print(f"gpus_after: {after_details['mem_by_gpu']}")
    if rc != 0:
        print(
            format_failure_summary(
                run_dir=run_dir,
                error_message=failure_msg or f"non-zero rc={rc}",
                failed_logs=failed_logs,
            ),
            flush=True,
        )
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
