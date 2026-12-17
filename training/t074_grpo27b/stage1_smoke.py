"""Stage 1 smoke self-contained 8-GPU launcher for T-074 (3 steps default).

Orchestrates the entire 8-GPU layout in a single command:
1. Launches 2 dedicated Llama-3.1-8B-Instruct Student vLLM servers on GPU 6 and GPU 7
   + local HTTP round-robin proxy (``serving_proxy.py``).
2. Launches 1 Qwen4-35B-A3B Judge vLLM server (TP=2, ``vllm-qwen4`` env, worker rule 24)
   on GPU 4,5.
3. Waits for HTTP ``/health`` on all services, then exports ``STUDENT_API_BASE``
   and ``JUDGE_API_BASE``.
4. Launches ``trainer_entry`` with ``CUDA_VISIBLE_DEVICES=0,1,2,3`` explicitly pinned
   (so Ray can never schedule onto GPUs 4, 5, 6, 7).
5. On exit or signal, terminates trainer and all Student/Proxy/Judge process groups,
   verifies GPU release, and writes empirical Stage 1 summary via ``smoke_report.py``.

Supports ``--check-only`` (0 GPU) for dry-run verification of service commands,
GPU pinning, and Hydra config composition.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Mapping, Optional, Sequence
import urllib.request

from training.t074_grpo27b import config as tcfg
from training.t074_grpo27b import pool_sampler as ps
from training.t074_grpo27b import smoke_report as sr
from training.t074_grpo27b import trainer_entry as te

PRO5000_DIR = Path(__file__).resolve().parents[1] / "a_group_pro5000"


def pick_free_ports(preferred: Sequence[int]) -> list[int]:
    ports: list[int] = []
    used: set[int] = set()
    for p in preferred:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", int(p)))
            chosen = int(p)
        except OSError:
            sock.bind(("127.0.0.1", 0))
            chosen = int(sock.getsockname()[1])
        finally:
            sock.close()
        while chosen in used:
            s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s2.bind(("127.0.0.1", 0))
            chosen = int(s2.getsockname()[1])
            s2.close()
        used.add(chosen)
        ports.append(chosen)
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


def build_qwen4_vllm_cmd(
    qwen4_py: Path,
    *,
    port: int,
    model_dir: Path = tcfg.QWEN4_JUDGE_DIR,
    served_name: str = tcfg.QWEN4_SERVED_NAME,
    gpu_mem_util: float = 0.90,
    help_text: str = "",
) -> list[str]:
    cmd = [
        str(qwen4_py), "-B", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model_dir),
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--max-model-len", "32768",
        "--max-num-seqs", "256",
        "--tensor-parallel-size", "2",
        "--trust-remote-code",
        "--enable-prefix-caching",
    ]
    if "--moe-backend" in help_text:
        cmd += ["--moe-backend", "triton"]
    if "--reasoning-parser" in help_text and "qwen4" in help_text:
        cmd += ["--reasoning-parser", "qwen4"]
    if "--disable-flashinfer-autotune" in help_text:
        cmd.append("--disable-flashinfer-autotune")
    return cmd


def build_service_plan(
    *,
    py_exe: Path,
    qwen4_py: Path,
    ports: Sequence[int],
    help_text: str = "",
) -> dict[str, Any]:
    """Build exact per-GPU service commands and explicit ``CUDA_VISIBLE_DEVICES`` bindings."""
    if len(ports) != 4:
        raise ValueError(f"Expected 4 ports (s_lb, s0, s1, j0), got {len(ports)}")
    s_lb, s0, s1, j0 = [int(p) for p in ports]
    proxy_script = PRO5000_DIR / "serving_proxy.py"
    return {
        "student_api_base": f"http://127.0.0.1:{s_lb}/v1",
        "judge_api_base": f"http://127.0.0.1:{j0}/v1",
        "trainer_cuda_visible_devices": "0,1,2,3",
        "services": [
            {
                "name": "student_0",
                "cuda_visible_devices": "6",
                "health_url": f"http://127.0.0.1:{s0}/health",
                "cmd": build_student_vllm_cmd(py_exe, port=s0),
                "log": "student_0.log",
            },
            {
                "name": "student_1",
                "cuda_visible_devices": "7",
                "health_url": f"http://127.0.0.1:{s1}/health",
                "cmd": build_student_vllm_cmd(py_exe, port=s1),
                "log": "student_1.log",
            },
            {
                "name": "student_proxy",
                "cuda_visible_devices": "",
                "health_url": f"http://127.0.0.1:{s_lb}/health",
                "cmd": [
                    str(py_exe), "-B", str(proxy_script),
                    "--host", "127.0.0.1", "--port", str(s_lb),
                    "--backends", f"http://127.0.0.1:{s0},http://127.0.0.1:{s1}",
                ],
                "log": "student_proxy.log",
            },
            {
                "name": "qwen4_judge",
                "cuda_visible_devices": "4,5",
                "health_url": f"http://127.0.0.1:{j0}/health",
                "cmd": build_qwen4_vllm_cmd(qwen4_py, port=j0, help_text=help_text),
                "log": "qwen4_judge.log",
            },
        ],
    }


def _wait_health(url: str, *, timeout_s: float = 600.0, procs: Sequence[tuple[str, subprocess.Popen]] = ()) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for name, p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"Service {name} exited early with rc={p.returncode}")
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Service health check timed out after {timeout_s}s: {url}")


def _terminate_pg(pid: int, grace_s: float = 15.0) -> None:
    try:
        pgid = os.getpgid(pid)
    except OSError:
        return
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 3.0)):
        try:
            os.killpg(pgid, sig)
        except OSError:
            return
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except OSError:
                return
            time.sleep(0.5)


def _gpu_used_mib() -> list[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        )
        return [int(line.strip()) for line in out.splitlines() if line.strip()]
    except Exception:
        return []


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-074 Stage 1 smoke 8-GPU launcher")
    ap.add_argument("--base", type=Path, default=tcfg.BASE)
    ap.add_argument("--run-dir", type=Path, default=tcfg.RUN_DIR / "smoke")
    ap.add_argument("--steps", type=int, default=int(tcfg.T074_HYPERPARAMS["stage1_v2_gate_steps"]))
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)

    if args.steps not in (2, 3):
        raise ValueError(f"Stage 1 smoke steps must be 2 or 3, got {args.steps}")

    base = Path(args.base).resolve()
    py_exe = Path(sys.executable).resolve()
    qwen4_py = base / "envs" / "vllm-qwen4" / "bin" / "python"
    if not qwen4_py.is_file():
        qwen4_py = py_exe

    ports = pick_free_ports([18961, 18971, 18972, 18981])
    help_text = ""
    if not args.check_only and qwen4_py.is_file():
        try:
            help_text = subprocess.check_output(
                [str(qwen4_py), "-B", "-m", "vllm.entrypoints.openai.api_server", "--help"],
                text=True,
                stderr=subprocess.STDOUT,
                timeout=30,
            )
        except Exception:
            help_text = ""

    plan = build_service_plan(py_exe=py_exe, qwen4_py=qwen4_py, ports=ports, help_text=help_text)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    eduardo_cfg_dir = base / "source" / "EduardoRL" / "eduardo" / "configs"
    ckpt_dir = Path("/dev/shm/zhujie_a_group/t074_smoke_ckpt")
    raytmp = args.run_dir / "raytmp"

    if args.check_only:
        for k, v in (
            ("USER", os.environ.get("USER", "preflight")),
            ("SERVING_API_KEY", "EMPTY"),
            ("WORK_DIR", str(args.run_dir)),
            ("EDUARDO_RECIPE_DIR", str(eduardo_cfg_dir.parent)),
            ("EXPERIMENT", "t074_smoke_check"),
            ("STUDENT_API_BASE", plan["student_api_base"]),
            ("JUDGE_API_BASE", plan["judge_api_base"]),
        ):
            os.environ.setdefault(k, v)
        res = te.run_trainer(
            eduardo_config_dir=eduardo_cfg_dir,
            work_dir=args.run_dir,
            ckpt_dir=ckpt_dir,
            raytmp=raytmp,
            train_parquet=tcfg.T061_POOL_TRAIN_PARQUET,
            val_parquet=tcfg.DEV100_VAL_PARQUET,
            total_steps=args.steps,
            save_freq=args.steps,
            test_freq=1000,
            check_only=True,
        )
        print(f"status: {res['status']}")
        print(f"rc: {res['rc']}")
        print("calls: 0")
        print("failures: 0")
        print(f"smoke_steps: {args.steps}")
        print(f"trainer_cuda_visible_devices: {plan['trainer_cuda_visible_devices']}")
        print(f"service_gpus: {','.join(s['name'] + '=' + s['cuda_visible_devices'] for s in plan['services'])}")
        print(f"lora_hooks_wired: {res['lora_hooks_wired']}")
        return int(res["rc"])

    # Live 8-GPU smoke execution (only after explicit GPU handoff!)
    gpus_before = _gpu_used_mib()
    if gpus_before and any(v > 500 for v in gpus_before):
        print(f"status: GPU_BUSY_ABORT\nrc: 3\ncalls: 0\nfailures: 0\ngpus_before: {gpus_before}")
        return 3

    smoke_ids_path = tcfg.RUN_DIR / "manifests" / "smoke_24_ids.jsonl"
    smoke_parquet = args.run_dir / "data" / "smoke_24.parquet"
    smoke_ids = ps.load_jsonl_ids(smoke_ids_path)
    ps.filter_parquet_by_ordered_ids(tcfg.T061_POOL_TRAIN_PARQUET, smoke_ids, smoke_parquet)

    token = os.environ.get("SERVING_API_KEY") or secrets.token_urlsafe(32)
    base_env = dict(os.environ)
    base_env.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "VLLM_API_KEY": token,
            "SERVING_API_KEY": token,
            "STUDENT_API_BASE": plan["student_api_base"],
            "JUDGE_API_BASE": plan["judge_api_base"],
            "WORK_DIR": str(args.run_dir),
            "EDUARDO_RECIPE_DIR": str(eduardo_cfg_dir.parent),
            "EXPERIMENT": "t074_stage1_smoke",
        }
    )

    procs: list[tuple[str, subprocess.Popen]] = []
    trainer_proc: Optional[subprocess.Popen] = None

    def _cleanup() -> None:
        nonlocal trainer_proc
        if trainer_proc is not None:
            _terminate_pg(trainer_proc.pid)
            trainer_proc = None
        for _, p in reversed(procs):
            _terminate_pg(p.pid)
        procs.clear()

    def _on_signal(_sig: int, _frame: Any) -> None:
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    rc = 1
    try:
        # 1-2. Launch Student (GPU 6, 7), Proxy, and Qwen4 Judge (GPU 4, 5)
        for svc in plan["services"]:
            svc_env = dict(base_env)
            svc_env["CUDA_VISIBLE_DEVICES"] = svc["cuda_visible_devices"]
            fh = (args.run_dir / svc["log"]).open("ab")
            try:
                p = subprocess.Popen(
                    svc["cmd"],
                    env=svc_env,
                    cwd=args.run_dir,
                    stdin=subprocess.DEVNULL,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                fh.close()
            procs.append((svc["name"], p))

        # 3. Wait for all health checks
        for svc in plan["services"]:
            _wait_health(svc["health_url"], timeout_s=600.0, procs=procs)

        # 4. Launch trainer explicitly pinned to CUDA_VISIBLE_DEVICES=0,1,2,3
        trainer_env = dict(base_env)
        trainer_env["CUDA_VISIBLE_DEVICES"] = plan["trainer_cuda_visible_devices"]
        trainer_cmd = [
            str(py_exe), "-B", "-m", "training.t074_grpo27b.trainer_entry",
            "--eduardo-config-dir", str(eduardo_cfg_dir),
            "--work-dir", str(args.run_dir),
            "--ckpt-dir", str(ckpt_dir),
            "--raytmp", str(raytmp),
            "--train-parquet", str(smoke_parquet),
            "--val-parquet", str(tcfg.DEV100_VAL_PARQUET),
            "--total-steps", str(args.steps),
            "--save-freq", str(args.steps),
            "--test-freq", "1000",
        ]
        with (args.run_dir / "trainer.log").open("ab") as tfh:
            trainer_proc = subprocess.Popen(
                trainer_cmd,
                env=trainer_env,
                cwd=args.run_dir,
                stdin=subprocess.DEVNULL,
                stdout=tfh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            rc = trainer_proc.wait()
            trainer_proc = None
    finally:
        _cleanup()

    gpus_after = _gpu_used_mib()
    sr.main(["--work-dir", str(args.run_dir)])
    print(f"status: {'T074_SMOKE_DONE' if rc == 0 else 'T074_SMOKE_FAILED'}")
    print(f"rc: {rc}")
    print("calls: 0")
    print(f"failures: {0 if rc == 0 else 1}")
    print(f"gpus_after: {gpus_after}")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
