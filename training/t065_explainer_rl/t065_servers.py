"""Shared vLLM server lifecycle & GPU-release helpers for T-065 Stage 1 & Stage 2."""
from __future__ import annotations

import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


STAGE1_JUDGE_MAX_NUM_SEQS = 512
STUDENT_MAX_NUM_SEQS = 256

STAGE1_FULL_TEACHER_SPECS: tuple[tuple[str, int, str], ...] = (
    ("0,1", 8001, "teacher_0.log"),
    ("2,3", 8002, "teacher_1.log"),
    ("4,5", 8003, "teacher_2.log"),
    ("6,7", 8004, "teacher_3.log"),
)
STAGE1_SMOKE_TEACHER_SPECS: tuple[tuple[str, int, str], ...] = (
    ("0,1", 8001, "teacher_0.log"),
)
STAGE1_SMOKE_JUDGE_SPEC: tuple[str, int, str] = ("2,3", 8002, "judge.log")
STAGE1_SMOKE_STUDENT_SPECS: tuple[tuple[str, int, str], ...] = (
    ("4", 8003, "student_0.log"),
    ("5", 8004, "student_1.log"),
)
STAGE1_POSTTEST_JUDGE_SPEC: tuple[str, int, str] = ("4,5", 8012, "judge.log")
STAGE1_POSTTEST_STUDENT_SPECS: tuple[tuple[str, int, str], ...] = (
    ("0", 8013, "student_0.log"),
    ("1", 8014, "student_1.log"),
    ("2", 8015, "student_2.log"),
    ("3", 8016, "student_3.log"),
    ("6", 8017, "student_4.log"),
    ("7", 8018, "student_5.log"),
)

STAGE2_TEACHER_SPECS: tuple[tuple[str, int, str], ...] = (
    ("0,1", 8021, "rft_best.log"),
    ("2,3", 8022, "rft_random.log"),
    ("4,5", 8023, "base.log"),
)
STAGE2_JUDGE_SPEC: tuple[str, int, str] = ("6,7", 8024, "judge.log")
STAGE2_POSTTEST_STUDENT_SPECS: tuple[tuple[str, int, str], ...] = (
    ("0", 8025, "student_0.log"),
    ("1", 8026, "student_1.log"),
    ("2", 8027, "student_2.log"),
    ("3", 8028, "student_3.log"),
    ("4", 8029, "student_4.log"),
    ("5", 8030, "student_5.log"),
)


def stage1_gpu_allocation(smoke_mode: bool) -> dict[str, Any]:
    if smoke_mode:
        return {
            "sampling_phase": {
                "teacher_0": "0,1 (TP=2, Qwen3.6-27B, port 8001)",
                "judge": "2,3 (TP=2, Qwen4-35B-A3B, port 8002, max_num_seqs=512)",
                "student_0": "4 (TP=1, Llama-3.1-8B-Instruct, port 8003, max_num_seqs=256)",
                "student_1": "5 (TP=1, Llama-3.1-8B-Instruct, port 8004, max_num_seqs=256)",
            },
            "training_phase": "0,1,2,3,4,5,6,7 (8-GPU FSDP after stopping all vLLM servers)",
        }
    return {
        "explain_phase": {
            f"teacher_{i}": f"{gpus} (TP=2, Qwen3.6-27B, port {port})"
            for i, (gpus, port, _) in enumerate(STAGE1_FULL_TEACHER_SPECS)
        },
        "posttest_phase": {
            "judge": f"{STAGE1_POSTTEST_JUDGE_SPEC[0]} (TP=2, Qwen4-35B-A3B, port {STAGE1_POSTTEST_JUDGE_SPEC[1]}, max_num_seqs={STAGE1_JUDGE_MAX_NUM_SEQS})",
            **{
                f"student_{i}": f"{gpus} (TP=1, Llama-3.1-8B-Instruct, port {port}, max_num_seqs={STUDENT_MAX_NUM_SEQS})"
                for i, (gpus, port, _) in enumerate(STAGE1_POSTTEST_STUDENT_SPECS)
            },
        },
        "training_phase": "0,1,2,3,4,5,6,7 (8-GPU FSDP after stopping all vLLM servers)",
    }


def stage2_gpu_allocation() -> dict[str, Any]:
    return {
        "explain_phase": {
            "rft_best": "0,1 (TP=2, port 8021)",
            "rft_random": "2,3 (TP=2, port 8022)",
            "base": "4,5 (TP=2, Qwen3.6-27B, port 8023)",
            "judge": f"6,7 (TP=2, Qwen4-35B-A3B, port 8024, max_num_seqs={STAGE1_JUDGE_MAX_NUM_SEQS})",
        },
        "posttest_phase": {
            "judge": f"6,7 (TP=2, Qwen4-35B-A3B, port 8024, resident, max_num_seqs={STAGE1_JUDGE_MAX_NUM_SEQS})",
            **{
                f"student_{i}": f"{gpus} (TP=1, Llama-3.1-8B-Instruct, port {port}, max_num_seqs={STUDENT_MAX_NUM_SEQS})"
                for i, (gpus, port, _) in enumerate(STAGE2_POSTTEST_STUDENT_SPECS)
            },
        },
    }


def make_async_openai_client(
    base_url: str,
    *,
    timeout: float = 600.0,
    max_connections: int = 256,
) -> Any:
    """Create openai.AsyncClient with sized httpx connection pool for concurrent posttest."""
    import httpx
    import openai

    http_cli = httpx.AsyncClient(
        limits=httpx.Limits(
            max_connections=int(max_connections),
            max_keepalive_connections=min(128, int(max_connections)),
        ),
        timeout=float(timeout),
    )
    return openai.AsyncClient(
        api_key="EMPTY",
        base_url=str(base_url),
        timeout=float(timeout),
        max_retries=0,
        http_client=http_cli,
    )


class _RoundRobinCompletions:
    def __init__(self, clients: Sequence[Any]) -> None:
        self._clients = list(clients)
        self._idx = 0

    async def create(self, **kwargs: Any) -> Any:
        i = self._idx
        self._idx = (i + 1) % len(self._clients)
        return await self._clients[i].chat.completions.create(**kwargs)


class _RoundRobinChat:
    def __init__(self, clients: Sequence[Any]) -> None:
        self.completions = _RoundRobinCompletions(clients)


class RoundRobinChatClient:
    """Round-robin AsyncClient pool across identical vLLM student replicas."""

    def __init__(self, clients: Sequence[Any]) -> None:
        if not clients:
            raise ValueError("RoundRobinChatClient requires at least one client")
        self._clients = list(clients)
        self.chat = _RoundRobinChat(self._clients)

    @property
    def replica_count(self) -> int:
        return len(self._clients)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._clients[0], name)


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
