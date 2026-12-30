"""vLLM GPU layout & lifecycle helpers for T-093 (adapted from T-065, bf16 only)."""
from __future__ import annotations

import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence


def phase_gpu_layout(*, num_gpus: int = 8) -> dict[str, Any]:
    """Return non-overlapping 8-GPU (or fewer) phase plans for T-093 Step 2-3."""
    if num_gpus >= 8:
        return {
            "ref_and_teacher_phase": {
                "teachers": [
                    {"gpus": "0,1", "port": 19101, "tp": 2},
                    {"gpus": "2,3", "port": 19102, "tp": 2},
                    {"gpus": "4,5", "port": 19103, "tp": 2},
                    {"gpus": "6,7", "port": 19104, "tp": 2},
                ]
            },
            "student_and_judge_phase": {
                "judge": {"gpus": "0,1", "port": 19110, "tp": 2, "gpu_mem_util": 0.90},
                "students": [
                    {"gpus": str(g), "port": 19120 + g, "tp": 1, "gpu_mem_util": 0.85}
                    for g in range(2, 8)
                ],
            },
        }
    return {
        "ref_and_teacher_phase": {
            "teachers": [{"gpus": "0,1", "port": 19101, "tp": 2}]
        },
        "student_and_judge_phase": {
            "judge": {"gpus": "0,1", "port": 19110, "tp": 2, "gpu_mem_util": 0.90},
            "students": [{"gpus": "2", "port": 19122, "tp": 1, "gpu_mem_util": 0.85}],
        },
    }


def wait_for_health(port: int, *, timeout_s: float = 300.0) -> None:
    url = f"http://127.0.0.1:{int(port)}/health"
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(2.0)
    raise RuntimeError(f"vllm_server_health_timeout:port={port}")


def build_vllm_cmd(
    *,
    python_exe: str,
    model_path: str,
    served_name: str,
    port: int,
    tp: int,
    max_model_len: int = 32768,
    gpu_mem_util: float = 0.90,
    max_num_seqs: int = 256,
) -> list[str]:
    return [
        str(python_exe),
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model_path),
        "--served-model-name",
        str(served_name),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
        "--tensor-parallel-size",
        str(int(tp)),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(int(max_model_len)),
        "--gpu-memory-utilization",
        str(float(gpu_mem_util)),
        "--max-num-seqs",
        str(int(max_num_seqs)),
    ]


def stop_processes(procs: Sequence[subprocess.Popen[Any]], *, grace_s: float = 15.0) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    deadline = time.monotonic() + float(grace_s)
    while time.monotonic() < deadline and any(p.poll() is None for p in procs):
        time.sleep(0.5)
    for p in procs:
        if p.poll() is None:
            p.kill()


def query_gpu_compute_apps(gpu_ids: Sequence[int]) -> list[str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={','.join(str(g) for g in gpu_ids)}",
                "--query-compute-apps=pid,gpu_uuid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15.0,
        )
    except Exception as exc:
        raise RuntimeError(f"nvidia_smi_query_failed:{type(exc).__name__}") from exc
    return [line.strip() for line in out.splitlines() if line.strip()]
