"""Shared vLLM server lifecycle & GPU-release helpers for T-065 Stage 1 & Stage 2."""
from __future__ import annotations

import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


def build_vllm_server_cmd(
    *,
    py_exe: Path,
    model_dir: Path,
    served_name: str,
    port: int,
    tp: int = 2,
    gpu_mem: float = 0.90,
    max_model_len: int = 32768,
    max_num_seqs: int = 128,
    reasoning_parser: Optional[str] = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    cmd = [
        str(py_exe),
        "-B",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model_dir),
        "--served-model-name",
        str(served_name),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        str(float(gpu_mem)),
        "--max-model-len",
        str(int(max_model_len)),
        "--max-num-seqs",
        str(int(max_num_seqs)),
        "--tensor-parallel-size",
        str(int(tp)),
        "--enable-prefix-caching",
    ]
    if reasoning_parser:
        cmd.extend(["--reasoning-parser", str(reasoning_parser)])
    cmd.extend(str(a) for a in extra_args)
    return cmd


def start_vllm_server(
    cmd: Sequence[str],
    *,
    gpus: str,
    log_path: Path,
    env_overrides: Optional[Mapping[str, str]] = None,
) -> subprocess.Popen[bytes]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpus)
    env_lib = Path(cmd[0]).resolve().parent.parent / "lib"
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{env_lib}:{prev_ld}" if prev_ld else str(env_lib)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("HF_DATASETS_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env["no_proxy"] = "127.0.0.1,localhost,::1"
    if env_overrides:
        env.update({str(k): str(v) for k, v in env_overrides.items()})
    fh = open(log_path, "ab")
    return subprocess.Popen(
        list(cmd),
        stdout=fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=env,
        start_new_session=True,
    )


def wait_for_health(
    ports: Sequence[int],
    *,
    procs: Sequence[subprocess.Popen[bytes]] = (),
    timeout_s: int = 600,
) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + float(timeout_s)
    pending = list(ports)
    while pending and time.time() < deadline:
        for p in procs:
            rc = p.poll()
            if rc is not None:
                raise RuntimeError(f"vLLM server pid={p.pid} exited early with rc={rc}")
        still = []
        for port in pending:
            url = f"http://127.0.0.1:{int(port)}/v1/models"
            try:
                with opener.open(url, timeout=3.0) as resp:
                    if resp.status == 200:
                        continue
            except Exception:
                pass
            still.append(port)
        pending = still
        if pending:
            time.sleep(3.0)
    if pending:
        raise RuntimeError(f"vLLM servers did not become healthy on ports {pending}")


def stop_servers_and_wait_gpus(
    procs: Sequence[subprocess.Popen[bytes]],
    *,
    timeout_s: int = 120,
    max_mib: int = 500,
) -> list[int]:
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, 15)
            except Exception:
                p.terminate()
    deadline = time.time() + float(timeout_s)
    killed = False
    while time.time() < deadline:
        if not killed and (deadline - time.time()) < (float(timeout_s) - 15.0):
            killed = True
            for p in procs:
                if p.poll() is None:
                    try:
                        os.killpg(p.pid, 9)
                    except Exception:
                        p.kill()
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        if cp.returncode == 0:
            mems = [int(x.strip()) for x in cp.stdout.splitlines() if x.strip()]
            if mems and all(m < max_mib for m in mems):
                return mems
        time.sleep(2.0)
    raise RuntimeError("GPUs were not released below threshold before training/exit")
