"""Stage 0 isolated single-GPU vLLM sleep/wake verification (v2 Section 7.1)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

CODE_ROOT = Path(__file__).resolve().parents[2]
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def pick_single_free_gpu(
    first: dict[int, dict],
    second: dict[int, dict],
    *,
    preferred_gpu: int | None = None,
    max_used_mib: int = 500,
) -> int:
    """Pick a GPU with apps==0 and used_mib < max_used_mib across two snapshots (never uses util%)."""
    candidates = [preferred_gpu] if preferred_gpu is not None else sorted(first)
    for idx in candidates:
        s1 = first.get(idx)
        s2 = second.get(idx)
        if not s1 or not s2:
            continue
        if (
            not s1.get("apps")
            and not s2.get("apps")
            and int(s1["used_mib"]) < max_used_mib
            and int(s2["used_mib"]) < max_used_mib
        ):
            return int(idx)
    raise RuntimeError(
        f"未找到满足 apps=0 且 used_mib<{max_used_mib} 的空闲卡 (preferred={preferred_gpu})"
    )


def _read_mem_available_mib() -> float:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            return int(parts[1]) / 1024.0
    return 0.0


def _chat_completion(
    base_url: str,
    model_name: str,
    api_key: str,
    *,
    n: int,
    prompt: str,
    timeout_s: float = 60.0,
) -> list[str]:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6,
        "max_tokens": 128,
        "n": int(n),
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        if int(resp.status) != 200:
            raise RuntimeError(f"chat completion returned HTTP {resp.status}")
        body = json.loads(resp.read().decode("utf-8"))
    choices = body.get("choices") or []
    if len(choices) != n:
        raise RuntimeError(f"expected n={n} choices, got {len(choices)}")
    out = [(c.get("message") or {}).get("content") or "" for c in choices]
    if any(not txt.strip() for txt in out):
        raise RuntimeError(f"empty completion content in n={n} response")
    return out


def run_sleep_wake_rounds(
    *,
    base_url: str,
    model_name: str,
    api_key: str,
    gpu_id: int,
    rounds: int = 5,
    max_sleep_vram_mib: int = 2048,
    max_sleep_wake_s: float = 15.0,
    chat_fn=_chat_completion,
    sleep_fn=None,
    wake_fn=None,
    gpu_mem_fn=None,
    mem_avail_fn=_read_mem_available_mib,
) -> dict:
    """Execute ``rounds`` cycles of n=8/n=1 -> sleep(level=1) -> VRAM check -> wake_up -> n=8/n=1."""
    from pro5000_trainer_entry import query_gpu_free_mib  # noqa: F401
    from pro5000_trainer_entry import sleep_student_endpoints, wake_student_endpoints

    if sleep_fn is None:
        sleep_fn = lambda u, key: sleep_student_endpoints([u], api_key=key)
    if wake_fn is None:
        wake_fn = lambda u, key: wake_student_endpoints([u], api_key=key)
    if gpu_mem_fn is None:
        def gpu_mem_fn(gid: int) -> int:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
            )
            for ln in out.splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == gid:
                    return int(float(parts[1]))
            raise RuntimeError(f"GPU {gid} missing in nvidia-smi")

    calls = 0
    mem0 = mem_avail_fn()
    round_stats: list[dict] = []
    prompt = "Compute 17 + 25. Put the final integer in \\boxed{}."

    for r in range(1, rounds + 1):
        chat_fn(base_url, model_name, api_key, n=8, prompt=prompt)
        chat_fn(base_url, model_name, api_key, n=1, prompt=prompt)
        calls += 2

        sleep_s = float(sleep_fn(base_url, api_key))
        sleep_vram = int(gpu_mem_fn(gpu_id))
        if sleep_vram >= max_sleep_vram_mib:
            raise RuntimeError(
                f"Round {r}: sleep VRAM {sleep_vram} MiB >= {max_sleep_vram_mib} MiB"
            )

        wake_s = float(wake_fn(base_url, api_key))
        sw_s = sleep_s + wake_s
        if sw_s >= max_sleep_wake_s:
            raise RuntimeError(
                f"Round {r}: sleep+wake_up {sw_s:.2f}s >= {max_sleep_wake_s:.2f}s"
            )

        chat_fn(base_url, model_name, api_key, n=8, prompt=prompt)
        chat_fn(base_url, model_name, api_key, n=1, prompt=prompt)
        calls += 2

        mem_now = mem_avail_fn()
        stat = {
            "round": r,
            "sleep_s": round(sleep_s, 3),
            "wake_s": round(wake_s, 3),
            "sleep_wake_s": round(sw_s, 3),
            "sleep_vram_mib": sleep_vram,
            "mem_avail_delta_mib": round(mem_now - mem0, 1),
        }
        round_stats.append(stat)
        print(f"[stage0] round={r}/{rounds} {json.dumps(stat)}", flush=True)

    return {
        "status": "STAGE0_SLEEP_VERIFY_OK",
        "rc": 0,
        "calls": calls,
        "failures": 0,
        "gpu": gpu_id,
        "rounds": rounds,
        "max_sleep_vram_mib": max(s["sleep_vram_mib"] for s in round_stats),
        "max_sleep_wake_s": max(s["sleep_wake_s"] for s in round_stats),
        "mem_avail_delta_gib": round((mem_avail_fn() - mem0) / 1024.0, 3),
        "round_stats": round_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--gpu-mem-util", type=float, default=0.40)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    args = parser.parse_args()

    from stage1_collect import find_local_model
    from stage2_pilot import (
        base_subprocess_env,
        default_base,
        pick_free_ports,
        terminate_procs,
        verify_model_dir,
        wait_for_http_health,
    )
    from stage2_precheck import snapshot_gpus

    base = (args.base or default_base()).resolve()
    py_exe = Path(sys.executable).resolve()
    models_root = base / "models"
    student_model = verify_model_dir(
        "Student",
        find_local_model(models_root, models_root / "Meta-Llama-3.1-8B-Instruct", ("llama-3.1-8b", "8b-instruct")),
    )

    first = snapshot_gpus()
    time.sleep(2)
    second = snapshot_gpus()
    gpu_id = pick_single_free_gpu(first, second, preferred_gpu=args.gpu)
    port = pick_free_ports([18981])[0]
    token = os.environ.get("SERVING_API_KEY") or secrets.token_urlsafe(24)
    model_name = f"Llama-3.1-8B-Instruct-{os.environ.get('USER') or 'root'}"
    env = base_subprocess_env(base)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["VLLM_SERVER_DEV_MODE"] = "1"
    env["VLLM_API_KEY"] = token

    cmd = [
        str(py_exe), "-B", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(student_model), "--served-model-name", model_name,
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--gpu-memory-utilization", f"{float(args.gpu_mem_util):.2f}",
        "--max-model-len", "32768", "--max-num-seqs", str(int(args.max_num_seqs)),
        "--tensor-parallel-size", "1", "--data-parallel-size", "1",
        "--enable-sleep-mode", "--enable-chunked-prefill", "--enable-prefix-caching",
    ]
    work = Path(tempfile.mkdtemp(dir=base / "tmp", prefix="stage0_sleep_"))
    log_p = work / "student_stage0.log"
    proc = None
    try:
        with log_p.open("ab") as log_f:
            proc = subprocess.Popen(
                cmd, env=env, cwd=work, stdin=subprocess.DEVNULL,
                stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True,
            )
        base_url = f"http://127.0.0.1:{port}"
        wait_for_http_health(f"{base_url}/health", proc, f"student_gpu{gpu_id}", timeout_s=420)
        summary = run_sleep_wake_rounds(
            base_url=base_url,
            model_name=model_name,
            api_key=token,
            gpu_id=gpu_id,
            rounds=args.rounds,
        )
        for k in ("status", "rc", "calls", "failures", "gpu", "max_sleep_vram_mib", "max_sleep_wake_s", "mem_avail_delta_gib"):
            print(f"{k}: {summary[k]}", flush=True)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", flush=True)
        print("status: STAGE0_SLEEP_VERIFY_FAILED", flush=True)
        print("rc: 1", flush=True)
        print("calls: 0", flush=True)
        print("failures: 1", flush=True)
        return 1
    finally:
        if proc is not None:
            terminate_procs([("student_stage0", proc)])
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
