"""Stage 2 entry for T-061: 8-GPU v2 run, Qwen4 judges, T-061 reward, one arm per launch.

Topology (v2, worker rule 23): tutor policy FSDP2 on GPU 0-3 (TP=1), two Llama-3.1-8B
students in sleep mode on GPU 0/1, two Qwen4-35B-A3B judge replicas on [4,5]/[6,7] (TP=2) —
the judges are shared with the gate and with the per-turn labels (worker rule 24). The two arms
differ only by ``--mode`` (``arm_b`` / ``arm_g``), i.e. by the ``t061_mode`` reward kwarg.

Nothing here touches T-035 files: overrides come from ``launch_config.t061_overrides``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t061_graph_rl import hyperparams as hp
from training.t061_graph_rl import launch_config as lc

PRO5000_DIR = Path(__file__).resolve().parents[1] / "a_group_pro5000"
V2 = {
    "tutor_gpus": [0, 1, 2, 3],
    "student_gpus": [0, 1],
    "judge_gpus": [[4, 5], [6, 7]],
    "judge_replicas": 2,
    "student_replicas": 2,
    "tutor_rollout_gpu_mem_util": 0.35,
    "student_gpu_mem_util": 0.40,
    "student_concurrency": 32,
    "judge_concurrency": 16,
    "grader_max_concurrency": 32,
    "judge_batch_n": True,
    "student_batch_n": True,
    "sleep_mode": True,
}
ALL_GPUS = list(range(8))
QWEN4_SERVED = "judge-local"
QWEN4_DIR = hp.BASE / "weights" / "Qwen4-35B-A3B"
STUDENT_MODEL = hp.BASE / "weights" / "Meta-Llama-3.1-8B-Instruct"
STEPS_EXPECTED_ROWS = 1298


class Stage2Stop(RuntimeError):
    pass


def full_layout() -> dict[str, Any]:
    return {
        "mode": "8gpu_colocated_dual_judge_v2",
        "speedup": "v2",
        "is_v2": True,
        "tutor_gpus": V2["tutor_gpus"],
        "student_gpus": V2["student_gpus"],
        "judge_gpus": V2["judge_gpus"],
        "judge_replicas": V2["judge_replicas"],
        "student_replicas": V2["student_replicas"],
        "student_concurrency": V2["student_concurrency"],
        "judge_concurrency": V2["judge_concurrency"],
        "grader_max_concurrency": V2["grader_max_concurrency"],
        "tutor_rollout_gpu_mem_util": V2["tutor_rollout_gpu_mem_util"],
        "student_gpu_mem_util": V2["student_gpu_mem_util"],
        "student_sleep_mode": V2["sleep_mode"],
        "judge_batch_n": V2["judge_batch_n"],
        "student_batch_n": V2["student_batch_n"],
    }


def layout_report() -> dict[str, Any]:
    return {
        "mode": "8gpu_colocated_dual_qwen4_v2",
        "speedup": "v2",
        "tutor_gpus": V2["tutor_gpus"],
        "student_gpus": V2["student_gpus"],
        "judge_gpus": V2["judge_gpus"],
        "judge_model": QWEN4_SERVED,
        "judge_tp": 2,
        "student_tp": 1,
        "tutor_tp": 1,
    }


def env_extras(*, work: Path, plan: Mapping[str, Any], ctrl_urls: Sequence[str]) -> dict[str, str]:
    return {
        "PRO5000_REWARD_MODE": "weighted_norm",
        "PRO5000_WNORM_W_BAR": str(hp.T035_STAGE4["wnorm_w_bar"]),
        "PRO5000_DATA_DIR": str(work.parent / "arm_data"),
        "PRO5000_THETA_SCALE": str(hp.T035_STAGE4["theta_scale"]),
        "PRO5000_LADDER_CLIMBS": str(hp.T035_STAGE4["ladder_num_climbs"]),
        "PRO5000_GRADER_CONC": str(plan["grader_max_concurrency"]),
        "PRO5000_LAMBDA_LEAK": str(hp.T035_STAGE4["lambda_leak"]),
        "PRO5000_LAMBDA_LEN": str(hp.T035_STAGE4["lambda_len"]),
        "PRO5000_NORM_ADV_BY_STD": "1" if hp.T035_STAGE4["norm_adv_by_std_in_grpo"] else "0",
        "PRO5000_SIMPLE_ATTEMPTS": str(hp.T035_STAGE4["simple_total_attempts"]),
        "ROUTEA_STEP_METRICS_DIR": str(work / "routeA-metrics"),
        "PRO5000_ROUTEA_ENFORCE_GATES": "1",
        "PRO5000_GATED_REBOUND_MAX": str(hp.T035_STAGE4["gated_rebound_max"]),
        "PRO5000_STUDENT_CTRL_URLS": ",".join(ctrl_urls),
        "PRO5000_STUDENT_REPLICAS": str(plan["student_replicas"]),
        "PRO5000_STUDENT_GPUS": ",".join(str(g) for g in plan["student_gpus"]),
        "T061_MODE": "on",
        "T061_DUMP_JSONL": str(work / "t061-segments.jsonl"),
    }


def qwen4_judge_cmd(qwen4_py: Path, port: int, *, served: str = QWEN4_SERVED,
                    access_cfg: Optional[Path] = None, lm_only: bool = False,
                    help_text: str = "") -> list[str]:
    cmd = [
        str(qwen4_py), "-B", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(QWEN4_DIR), "--served-model-name", served,
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--gpu-memory-utilization", "0.90",
        "--max-model-len", "32768", "--max-num-seqs", "256",
        "--tensor-parallel-size", "2", "--trust-remote-code",
        "--enable-prefix-caching",
    ]
    if "--moe-backend" in help_text:
        cmd += ["--moe-backend", "triton"]
    if "--reasoning-parser" in help_text and "qwen4" in help_text:
        cmd += ["--reasoning-parser", "qwen4"]
    if "--disable-flashinfer-autotune" in help_text:
        cmd.append("--disable-flashinfer-autotune")
    if access_cfg is not None and "--log-config-file" in help_text:
        cmd += ["--log-config-file", str(access_cfg)]
    if lm_only:
        cmd.append("--language-model-only")
    return cmd


def student_cmd(py_exe: Path, port: int, *, served: str, access_cfg: Path,
                numactl: bool = False) -> list[str]:
    head = ["numactl", "--interleave=all"] if numactl else []
    return head + [
        str(py_exe), "-B", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(STUDENT_MODEL), "--served-model-name", served,
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--gpu-memory-utilization", str(V2["student_gpu_mem_util"]),
        "--max-model-len", "32768", "--max-num-seqs", "256",
        "--tensor-parallel-size", "1", "--data-parallel-size", "1",
        "--enable-chunked-prefill", "--enable-prefix-caching", "--enable-sleep-mode",
        "--log-config-file", str(access_cfg),
    ]


def parse_step_seconds(log_text: str) -> list[float]:
    return [float(m) for m in re.findall(r"timing_s/step['\"]?[:=]\s*([0-9.]+)", log_text)]


def advantage_report(path: Path) -> dict[str, Any]:
    if not Path(path).is_file():
        return {"lines": 0}
    lines = 0
    agg = {"a_g_steps": 0, "a_g_nonzero": 0, "span_mismatch": 0, "teach_rej": 0,
           "applied": 0, "samples": 0, "label_fail": 0, "stop": 0}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        lines += 1
        for src, dst in (("a_g_steps", "a_g_steps"), ("a_g_nonzero", "a_g_nonzero"),
                         ("span_mismatch", "span_mismatch"), ("teach_rej", "teach_rej"),
                         ("applied", "applied"), ("samples", "samples")):
            agg[dst] += int((rec.get("advantage") or {}).get(src, 0) or 0)
        agg["label_fail"] += int((rec.get("health") or {}).get("label_fail", 0) or 0)
        agg["stop"] += int((rec.get("health") or {}).get("stop", 0) or 0)
    agg["lines"] = lines
    return agg


def label_sidecar(path: Path) -> dict[str, Any]:
    if not Path(path).is_file():
        return {"lines": 0}
    rows = 0
    calls = 0
    fail = 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rows += 1
        calls += int(rec.get("t061_n_label_calls", 0) or 0)
        fail += int(rec.get("t061_label_fail", 0) or 0)
    return {"lines": rows, "label_calls": calls, "label_fail": fail,
            "label_fail_share": (fail / rows) if rows else 0.0}


def _free_gib(path: str) -> float:
    return shutil.disk_usage(path).free / (1 << 30)


def export_final_hf(
    py_exe: Path,
    work: Path,
    ckpt_step_dir: Path,
    target_dir: Path,
    env_base: Mapping[str, str],
    *,
    data_floor_gb: float = 120.0,
) -> dict[str, Any]:
    """Export final FSDP actor checkpoint to HF bf16 under /data on CPU."""
    actor_dir = ckpt_step_dir / "actor"
    if not actor_dir.is_dir():
        raise RuntimeError(f"missing actor ckpt dir: {actor_dir}")
    free_before = _free_gib("/data")
    if free_before < data_floor_gb + 8.0:
        raise RuntimeError(f"/data free {free_before:.2f} GiB < {data_floor_gb + 8.0:.1f} GiB before export")
    target_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging = work / f".export-staging-{ckpt_step_dir.name}"
    if staging.exists():
        shutil.rmtree(staging)
    t0 = time.monotonic()
    cmd = [
        str(py_exe), "-B", "-m", "verl.model_merger", "merge",
        "--backend", "fsdp",
        "--local_dir", str(actor_dir),
        "--target_dir", str(staging),
    ]
    merge_env = dict(env_base, CUDA_VISIBLE_DEVICES="")
    log_path = work / f"export_{ckpt_step_dir.name}.log"
    with log_path.open("ab") as log:
        proc = subprocess.run(cmd, env=merge_env, cwd=work, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"HF export failed rc={proc.returncode} (see {log_path})")
    shards = sorted(p for p in staging.glob("*.safetensors") if p.is_file() and p.stat().st_size > 0)
    if not (staging / "config.json").is_file() or not shards:
        raise RuntimeError("HF export missing config.json or *.safetensors")
    if target_dir.exists():
        shutil.rmtree(target_dir)
    os.replace(staging, target_dir)
    manifest: dict[str, str] = {}
    total_bytes = 0
    for f in sorted(p for p in target_dir.rglob("*") if p.is_file()):
        rel = str(f.relative_to(target_dir)).replace("\\", "/")
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        manifest[rel] = h.hexdigest()
        total_bytes += f.stat().st_size
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    (target_dir / "sha256_manifest.json").write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    free_after = _free_gib("/data")
    return {
        "target_dir": str(target_dir),
        "shards": len(shards),
        "size_gib": round(total_bytes / (1 << 30), 3),
        "merge_seconds": round(time.monotonic() - t0, 1),
        "manifest_sha256": manifest_sha,
        "data_free_after_gib": round(free_after, 2),
    }


def _gpu_used_mib() -> list[int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return [int(x.strip()) for x in out.splitlines() if x.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-061 Stage 2 entry (8 GPU, v2, Qwen4 judges)")
    ap.add_argument("--base", type=Path, default=hp.BASE)
    ap.add_argument("--mode", choices=("arm_b", "arm_g"), required=True)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--total-steps", type=int, default=hp.T061["total_steps"])
    ap.add_argument("--save-freq", type=int, default=hp.T061["save_freq"])
    ap.add_argument("--test-freq", type=int, default=hp.T061["test_freq"])
    ap.add_argument("--keep-ckpts", type=int, default=hp.T061["keep_ckpts"])
    ap.add_argument("--val-before-train", action="store_true", default=hp.T061["val_before_train"])
    ap.add_argument("--no-val-before-train", dest="val_before_train", action="store_false")
    ap.add_argument("--ckpt-root", type=Path, default=Path("/dev/shm/zhujie_a_group/t061_ckpt"))
    ap.add_argument("--data-floor-gb", type=float, default=hp.T061["data_floor_gb"])
    ap.add_argument("--shm-floor-gb", type=float, default=100.0)
    ap.add_argument("--export-final", action="store_true", default=True)
    ap.add_argument("--no-export-final", dest="export_final", action="store_false")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    os.umask(0o077)

    sys.path.insert(0, str(PRO5000_DIR))
    import pro5000_config as pcfg
    from pro5000_trainer_entry import sleep_student_endpoints
    from stage2_pilot import (base_subprocess_env, build_trainer_env, ensure_eduardo_repo,
                              make_ray_tmp, pick_free_ports, terminate_pg, terminate_procs,
                              verify_model_dir, wait_for_http_health, write_access_log_config,
                              write_interaction_yaml)

    base = Path(a.base).resolve()
    py_exe = Path(sys.executable).resolve()
    work = Path(a.run_dir) if a.run_dir else base / "runs" / "t061_graph_rl_v1" / a.mode
    data_dir = work.parent / "arm_data"
    train_parquet = data_dir / "train.parquet"
    if not train_parquet.is_file():
        print("status: FAIL", flush=True)
        print("stop: train.parquet missing (run stage2_prepare first)", flush=True)
        return 2

    import pyarrow.parquet as pq

    rows = pq.ParquetFile(str(train_parquet)).metadata.num_rows
    gpu = _gpu_used_mib()
    data_free = _free_gib("/data")
    shm_free = _free_gib("/dev/shm")
    print(f"[preflight] train_rows={rows} gpus_used={gpu} /data={data_free:.2f}GiB "
          f"/dev/shm={shm_free:.2f}GiB", flush=True)
    if int(rows) != STEPS_EXPECTED_ROWS:
        print(f"status: FAIL{chr(10)}stop: rows {rows} != {STEPS_EXPECTED_ROWS}", flush=True)
        return 3
    if not a.check_only and any(v > 50 for v in gpu):
        print(f"status: FAIL{chr(10)}stop: GPU busy {gpu}", flush=True)
        return 3
    if data_free < a.data_floor_gb + 8.0:
        print(f"status: FAIL{chr(10)}stop: /data {data_free:.2f} < {a.data_floor_gb}+8", flush=True)
        return 3
    if shm_free < a.shm_floor_gb:
        print(f"status: FAIL{chr(10)}stop: /dev/shm {shm_free:.2f} < {a.shm_floor_gb}", flush=True)
        return 3

    tutor_model = verify_model_dir("Tutor", hp.TUTOR_MODEL)
    student_model = verify_model_dir("Student", STUDENT_MODEL)
    verify_model_dir("Qwen4", QWEN4_DIR)
    repo = ensure_eduardo_repo(base)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    ckpt_dir = Path(a.ckpt_root) / work.name
    ckpt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    for sub in ("queue-metrics", "routeA-metrics", "val-statistics", "labels"):
        (work / sub).mkdir(mode=0o700, exist_ok=True)

    ports = pick_free_ports([18961, 18962, 18971, 18972, 18981, 18982])
    s_lb_port, j_proxy_port, s0_port, s1_port, j0_port, j1_port = ports
    student_api_base = f"http://127.0.0.1:{s_lb_port}/v1"
    judge_api_base = f"http://127.0.0.1:{j_proxy_port}/v1"
    ctrl_urls = [f"http://127.0.0.1:{s0_port}", f"http://127.0.0.1:{s1_port}"]
    token = os.environ.get("SERVING_API_KEY") or secrets.token_urlsafe(32)
    student_name = f"Llama-3.1-8B-Instruct-{os.environ.get('USER') or 'root'}"
    interaction = write_interaction_yaml(repo, work, student_name, student_api_base,
                                         V2["student_concurrency"])
    access_cfg = write_access_log_config(work)
    conv_dir = work / "eduardo_conversations"
    raytmp = make_ray_tmp(base)
    env_base = base_subprocess_env(base)
    env_base.update({"VLLM_API_KEY": token, "SERVING_API_KEY": token,
                     "EDUARDO_CONV_DIR": str(conv_dir)})
    trainer_entry = PRO5000_DIR / "pro5000_trainer_entry.py"

    plan = full_layout()
    overrides = lc.t061_overrides(
        mode=a.mode, base=base, work=work, ckpt_dir=ckpt_dir, raytmp=raytmp,
        student_name=student_name, interaction=interaction, conv_dir=conv_dir, plan=plan,
        total_steps=a.total_steps, save_freq=a.save_freq, test_freq=a.test_freq,
        keep_ckpts=a.keep_ckpts, val_before_train=a.val_before_train,
        data_dir=data_dir, spine_jsonl=hp.SPINE_JSONL,
        label_jsonl=work / "labels" / "labels.jsonl",
        judge_served_name=QWEN4_SERVED,
        code_root=Path(__file__).resolve().parents[2],
    )
    student_gpus = [int(g) for g in V2["student_gpus"]]
    trainer_env = build_trainer_env(
        base=base, work=work, ckpt_dir=ckpt_dir, raytmp=raytmp,
        tutor_gpus=V2["tutor_gpus"], all_gpus=ALL_GPUS, student_gpus=student_gpus,
        layout=full_layout(), repo=repo, tutor_model=tutor_model,
        student_api_base=student_api_base, judge_api_base=judge_api_base,
        start_step=0, total_steps=a.total_steps, save_freq=a.save_freq, test_freq=a.test_freq,
        max_ckpt_keep=a.keep_ckpts, check_step1_judge=False, check_step2_ratio=False,
        experiment="t061-stage2", ckpt_hint=20_000_000_000,
    )
    trainer_env.update(env_extras(work=work, plan=plan, ctrl_urls=ctrl_urls))
    trainer_env.update({
        "PYTHONPATH": f"{Path(__file__).resolve().parents[2]}:{PRO5000_DIR}:{repo}",
        "PRO5000_STUDENT_MIN_FREE_MIB": "40000",
        "PRO5000_STUDENT_WAKE_TIMEOUT_S": "300",
        "PRO5000_STUDENT_SLEEP_TIMEOUT_S": "300",
        "PRO5000_JUDGE_REPLICAS": "2",
        "PRO5000_JUDGE_BATCH_N": "1",
        "PRO5000_STUDENT_BATCH_N": "1",
        "PRO5000_REWARD_PATH": "pkg://training.t061_graph_rl.reward_t061",
        "PRO5000_REWARD_NAME": "t061_reward_func",
        "PRO5000_TUTOR_ROLLOUT_GPU_MEM_UTIL": str(V2["tutor_rollout_gpu_mem_util"]),
        "PRO5000_JUDGE_CONC": str(V2["judge_concurrency"]),
        "PRO5000_TUTOR_GPUS": "4",
        "PRO5000_ALL_GPUS": "0,1,2,3,4,5,6,7",
        "PRO5000_STUDENT_REPLICAS": "2",
        "PRO5000_STUDENT_GPUS": "0,1",
        "PRO5000_VAL_BEFORE_TRAIN": "1" if a.val_before_train else "0",
    })

    pcfg.run_preflight(
        python_exe=py_exe, trainer_entry=trainer_entry, repo=repo, work=work,
        tutor_model=tutor_model, student_api_base=student_api_base,
        judge_api_base=judge_api_base, overrides=overrides,
        check_env=dict(env_base, **trainer_env),
        code_root=Path(__file__).resolve().parents[2],
    )
    print("[preflight] Hydra check passed", flush=True)
    if a.check_only:
        print("status: STAGE2_CHECK_OK", flush=True)
        print("rc: 0", flush=True)
        print("calls: 0", flush=True)
        print("failures: 0", flush=True)
        return 0

    labels_jsonl = work / "labels" / "labels.jsonl"
    adv_jsonl = work / "t061-advantage-report.jsonl"
    procs: list[tuple[str, subprocess.Popen]] = []
    trainer_proc: Optional[subprocess.Popen] = None
    status = "T061_STAGE2_ABORTED"
    rc = 1
    started = time.time()

    def spawn(name: str, cmd: list[str], extra_env: Mapping[str, str], log_name: str) -> subprocess.Popen:
        fh = (work / log_name).open("ab")
        try:
            p = subprocess.Popen(cmd, env=dict(env_base, **extra_env), cwd=work,
                                 stdin=subprocess.DEVNULL, stdout=fh,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            fh.close()
        procs.append((name, p))
        return p

    def shutdown() -> None:
        nonlocal trainer_proc
        if trainer_proc is not None:
            terminate_pg(trainer_proc.pid)
            trainer_proc = None
        terminate_procs(procs)
        procs.clear()

    def on_signal(_s, _f):
        raise SystemExit("signal")

    signal.signal(signal.SIGTERM, on_signal)
    try:
        qwen4_py = base / "envs" / "vllm-qwen4" / "bin" / "python"  # keep the symlink: .resolve() would leave the venv
        print(f"[spawn] qwen4_py={qwen4_py} real={Path(qwen4_py).resolve()} "
              f"exists={Path(qwen4_py).is_file()} sys_executable={sys.executable}", flush=True)
        q4_help = subprocess.run(
            [str(qwen4_py), "-B", "-m", "vllm.entrypoints.openai.api_server", "--help"],
            capture_output=True, text=True).stdout
        lm_only = "--language-model-only" in q4_help
        judge_backends = []
        for idx, (pair, port) in enumerate(zip(V2["judge_gpus"], (j0_port, j1_port))):
            spawn(f"judge_{idx}", qwen4_judge_cmd(qwen4_py, port, access_cfg=access_cfg,
                                                  lm_only=lm_only, help_text=q4_help),
                  {"CUDA_VISIBLE_DEVICES": ",".join(map(str, pair)),
                   "VLLM_USE_FLASHINFER_SAMPLER": "0", "PYTHONPATH": "",
                   "LD_LIBRARY_PATH": str(qwen4_py.parent.parent / "lib"),
                   "PATH": f"{qwen4_py.parent}:{os.environ.get('PATH', '/usr/bin:/bin')}"},
                  f"judge_{idx}.log")
            judge_backends.append(f"http://127.0.0.1:{port}")
            time.sleep(2)
        student_backends = []
        for idx, (g, port) in enumerate(zip(student_gpus, (s0_port, s1_port))):
            spawn(f"student_{idx}", student_cmd(py_exe, port, served=student_name,
                                                access_cfg=access_cfg),
                  {"CUDA_VISIBLE_DEVICES": str(g), "VLLM_SERVER_DEV_MODE": "1"},
                  f"student_{idx}.log")
            student_backends.append(f"http://127.0.0.1:{port}")
        spawn("proxy", [str(py_exe), "-B", str(PRO5000_DIR / "serving_proxy.py"),
                        "--work", str(work),
                        "--student-port", str(s_lb_port), "--student-backends", *student_backends,
                        "--judge-port", str(j_proxy_port), "--judge-backends", *judge_backends],
              {"CUDA_VISIBLE_DEVICES": ""}, "proxy.log")
        for name, p in list(procs):
            if name.startswith("judge_"):
                wait_for_http_health(f"http://127.0.0.1:{j0_port if name == 'judge_0' else j1_port}/health",
                                     p, name, timeout_s=900)
            elif name.startswith("student_"):
                wait_for_http_health(f"http://127.0.0.1:{s0_port if name == 'student_0' else s1_port}/health",
                                     p, name, timeout_s=420)
            else:
                wait_for_http_health(f"http://127.0.0.1:{s_lb_port}/health", p, "proxy-s", timeout_s=60)
                wait_for_http_health(f"http://127.0.0.1:{j_proxy_port}/health", p, "proxy-j", timeout_s=60)
        print(f"[serving] dual_qwen4 + dual_student up ({time.time() - started:.0f}s)", flush=True)
        sleep_student_endpoints(student_backends, api_key=token)

        cmd_train = [str(py_exe), "-B", str(trainer_entry),
                     "--config-path", str(repo / "eduardo" / "configs"),
                     "--config-name", "eduardo_base", *overrides]
        fh = (work / "trainer.log").open("ab")
        try:
            trainer_proc = subprocess.Popen(
                cmd_train, env=dict(env_base, **trainer_env), cwd=work,
                stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                start_new_session=True)
        finally:
            fh.close()
        deadline = time.time() + max(3600.0, 2400.0 * int(a.total_steps))
        while trainer_proc.poll() is None:
            if time.time() > deadline:
                status = "T061_STAGE2_TIMEOUT"
                rc = 4
                break
            time.sleep(20)
        if trainer_proc.poll() is not None and rc == 1:
            rc = int(trainer_proc.returncode or 0)
            status = "T061_STAGE2_DONE" if rc == 0 else f"T061_STAGE2_STOPPED_rc{rc}"
        shutdown()
    except BaseException as exc:  # noqa: BLE001
        status = f"T061_STAGE2_EXC_{type(exc).__name__}"
        rc = 1
        try:
            shutdown()
        finally:
            print(f"stop: {type(exc).__name__}: {exc}", flush=True)

    log_text = (work / "trainer.log").read_text(encoding="utf-8", errors="ignore") \
        if (work / "trainer.log").is_file() else ""
    steps = parse_step_seconds(log_text)
    adv = advantage_report(adv_jsonl)
    lab = label_sidecar(labels_jsonl)
    released = "timeout"
    for _ in range(90):
        if all(v <= 50 for v in _gpu_used_mib()):
            released = "ok"
            break
        time.sleep(2)
    hf_export: dict[str, Any] = {"skipped": True}
    final_ckpt = ckpt_dir / f"global_step_{a.total_steps}"
    if rc == 0 and a.export_final and (final_ckpt / "actor").is_dir():
        try:
            export_dir = base / "runs" / "t061_graph_rl_v1" / "exports" / f"{a.mode}_step{a.total_steps}"
            hf_export = export_final_hf(
                py_exe, work, final_ckpt, export_dir, env_base,
                data_floor_gb=float(a.data_floor_gb),
            )
        except BaseException as exc:
            hf_export = {"error": f"{type(exc).__name__}: {exc}"}
            status = "T061_STAGE2_EXPORT_FAIL"
            rc = 5
    print(f"hf_export: {json.dumps(hf_export, sort_keys=True)}", flush=True)
    print(f"data_free_after_gib: {_free_gib('/data'):.2f}", flush=True)
    print(f"shm_free_after_gib: {_free_gib('/dev/shm'):.2f}", flush=True)
    print(f"step_seconds: {json.dumps([round(x, 1) for x in steps])}", flush=True)
    print(f"advantage_report: {json.dumps(adv, sort_keys=True)}", flush=True)
    print(f"label_sidecar: {json.dumps(lab, sort_keys=True)}", flush=True)
    print(f"layout: {json.dumps(layout_report(), sort_keys=True)}", flush=True)
    print(f"run_dir: {work}", flush=True)
    print(f"gpu_release: {released} / gpus_after: {_gpu_used_mib()}", flush=True)
    print(f"elapsed_s: {time.time() - started:.1f}", flush=True)
    print(f"status: {status}", flush=True)
    print(f"rc: {rc}", flush=True)
    print(f"calls: {len(steps)}", flush=True)
    print(f"failures: {adv.get('label_fail', 0)}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
