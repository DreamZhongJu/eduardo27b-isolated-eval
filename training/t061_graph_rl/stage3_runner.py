"""T-061 Stage 3 Dev-500 3-Checkpoint Simultaneous Evaluator (8 GPU, bf16, Qwen4 judge).

Evaluates S0 (/data/models/Qwen3.5-4B), B40 (arm_b_step40), and G40 (arm_g_step40) on Dev-500
with k segments per problem (default k=4), identical student pool (4x Llama-3.1-8B-Instruct bf16),
identical Qwen4 judge pool (2x Qwen4-35B-A3B TP=2 bf16), verbatim author prompts & rollout loop,
math-verify==0.8.0 + Qwen4 hybrid grader, and atomic crash-safe full conversation JSONL saving.

8-GPU layout (all bf16, zero Agnes):
  GPU 0: S0 (4B, 0.40) + Student-0 (8B, 0.45)
  GPU 1: B40 (4B, 0.40) + Student-1 (8B, 0.45)
  GPU 2: G40 (4B, 0.40) + Student-2 (8B, 0.45)
  GPU 3: Student-3 (8B, 0.85)
  GPU 4,5: Qwen4-35B-A3B Judge-0 (TP=2, 0.90, max_model_len=32768)
  GPU 6,7: Qwen4-35B-A3B Judge-1 (TP=2, 0.90, max_model_len=32768)
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import random
import secrets
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t061_graph_rl import hyperparams as hp
from training.t061_graph_rl import pool_guard as pg
from training.t061_graph_rl import stage2_t061 as s2
from training.t061_graph_rl import stage3_eval as s3e

ARMS = ("S0", "B40", "G40")
QWEN4_DIR = hp.BASE / "weights" / "Qwen4-35B-A3B"
STUDENT_MODEL = hp.BASE / "weights" / "Meta-Llama-3.1-8B-Instruct"
QWEN4_SERVED = "judge-local"
STUDENT_SERVED = "student-8b"
EXPECTED_MATH_VERIFY = "0.8.0"
EXPECTED_LATEX2SYMPY2_EXT = "1.10.2"
STUDENT_FINAL_TEMP = 0.6
STUDENT_FINAL_MAX_TOKENS = 2048
POSTTEST_ATTEMPTS = 16
POSTTEST_BATCH_N = 8


def _free_gib(path: str) -> float:
    return shutil.disk_usage(path).free / (1 << 30)


def _gpu_used_mib() -> list[int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    return [int(x.strip()) for x in out.splitlines() if x.strip()]


def verify_grading_packages() -> dict[str, str]:
    mv = importlib.metadata.version("math-verify")
    l2s = importlib.metadata.version("latex2sympy2-extended")
    if mv != EXPECTED_MATH_VERIFY or l2s != EXPECTED_LATEX2SYMPY2_EXT:
        raise RuntimeError(
            f"grading package mismatch: math-verify={mv} (want {EXPECTED_MATH_VERIFY}), "
            f"latex2sympy2-extended={l2s} (want {EXPECTED_LATEX2SYMPY2_EXT})"
        )
    return {"math-verify": mv, "latex2sympy2-extended": l2s}


def load_dev500_problems(
    dev500_ids_path: Path,
    train_parquet_path: Path,
    *,
    limit_problems: int = 0,
) -> list[dict[str, Any]]:
    pg.guard_paths([dev500_ids_path, train_parquet_path])
    import pyarrow.parquet as pq

    wanted_ids: list[str] = []
    with Path(dev500_ids_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sid = str(obj["source_id"] if isinstance(obj, dict) else obj)
            wanted_ids.append(sid)
    if len(wanted_ids) != 500 or len(set(wanted_ids)) != 500:
        raise RuntimeError(f"expected 500 unique dev500 ids, got {len(wanted_ids)} ({len(set(wanted_ids))} unique)")
    wanted_set = set(wanted_ids)

    tbl = pq.read_table(str(train_parquet_path), columns=["extra_info"])
    by_sid: dict[str, dict[str, Any]] = {}
    for cell in tbl.column("extra_info"):
        ei = cell.as_py()
        if not isinstance(ei, dict):
            continue
        sid = str(ei.get("source_id", ""))
        if sid in wanted_set:
            by_sid[sid] = ei
    if len(by_sid) != 500:
        raise RuntimeError(f"matched {len(by_sid)}/500 dev500 problems in {train_parquet_path}")
    ordered = [by_sid[sid] for sid in wanted_ids]
    if limit_problems > 0:
        ordered = ordered[: int(limit_problems)]
    return ordered


def _load_existing_keys(conv_path: Path) -> set[tuple[str, str, int]]:
    done: set[tuple[str, str, int]] = set()
    if not conv_path.is_file():
        return done
    with conv_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                done.add((str(r["arm"]), str(r["source_id"]), int(r["dialogue_idx"])))
            except Exception:
                continue
    return done


def append_conversation_record(conv_path: Path, record: Mapping[str, Any]) -> None:
    """Atomic-append one conversation record with 0600 permissions; never holds a stale fd."""
    conv_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    fd = os.open(conv_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
    os.chmod(conv_path, 0o600)


def verify_conversation_completeness(
    conv_path: Path,
    *,
    expected_problems: int,
    k: int,
    arms: Sequence[str] = ARMS,
) -> dict[str, Any]:
    """Hard-assert exact total lines == expected_problems * k * len(arms) and per-arm counts."""
    expected_total = int(expected_problems) * int(k) * len(arms)
    expected_per_arm = int(expected_problems) * int(k)
    if not conv_path.is_file():
        raise RuntimeError(f"conversation file missing: {conv_path}")
    by_arm: Counter[str] = Counter()
    seen: set[tuple[str, str, int]] = set()
    total = 0
    with conv_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (str(r["arm"]), str(r["source_id"]), int(r["dialogue_idx"]))
            if key in seen:
                raise RuntimeError(f"duplicate conversation key: {key}")
            seen.add(key)
            by_arm[str(r["arm"])] += 1
            total += 1
    if total != expected_total:
        raise RuntimeError(f"conversation lines {total} != expected {expected_total} (by_arm={dict(by_arm)})")
    for a in arms:
        if by_arm[a] != expected_per_arm:
            raise RuntimeError(f"arm {a} lines {by_arm[a]} != expected {expected_per_arm}")
    return {"total_lines": total, "expected_lines": expected_total, "by_arm": dict(by_arm)}


async def run_all_dialogues(
    *,
    problems: Sequence[Mapping[str, Any]],
    k: int,
    arms: Sequence[str],
    conv_path: Path,
    eval_one_fn: Callable[[str, Mapping[str, Any], int], Any],
    max_concurrency: int = 24,
) -> dict[str, Any]:
    """Run all (problem, dialogue_idx, arm) tasks with bounded concurrency and atomic persistence."""
    existing = _load_existing_keys(conv_path)
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, int(max_concurrency)))
    tasks_spec = [
        (arm, prob, didx)
        for prob in problems
        for didx in range(int(k))
        for arm in arms
        if (str(arm), str(prob["source_id"]), int(didx)) not in existing
    ]
    total_calls = 0
    total_failures = 0
    done_count = len(existing)
    total_target = len(problems) * int(k) * len(arms)
    t0 = time.monotonic()

    async def _worker(arm: str, prob: Mapping[str, Any], didx: int) -> None:
        nonlocal total_calls, total_failures, done_count
        async with sem:
            rec, calls, fails = await eval_one_fn(arm, prob, didx)
            async with lock:
                append_conversation_record(conv_path, rec)
                total_calls += int(calls)
                total_failures += int(fails)
                done_count += 1
                if done_count == total_target or done_count % 60 == 0:
                    el = time.monotonic() - t0
                    rate = max(1e-6, (done_count - len(existing)) / max(1e-6, el))
                    rem_h = (total_target - done_count) / rate / 3600.0
                    print(
                        f"[progress] {done_count}/{total_target} ({100.0*done_count/total_target:.1f}%) "
                        f"elapsed={el:.1f}s ({el/max(1, done_count - len(existing)):.2f}s/seg) "
                        f"eta={rem_h:.2f}h calls={total_calls} fails={total_failures}",
                        flush=True,
                    )

    await asyncio.gather(*[_worker(a, p, d) for a, p, d in tasks_spec])
    comp = verify_conversation_completeness(conv_path, expected_problems=len(problems), k=k, arms=arms)
    elapsed = time.monotonic() - t0
    new_segs = max(1, len(tasks_spec))
    return {
        **comp,
        "calls": total_calls,
        "failures": total_failures,
        "elapsed_s": round(elapsed, 2),
        "sec_per_dialogue": round(elapsed / new_segs, 3),
        "est_full_6000_hours": round((elapsed / new_segs) * 6000.0 / 3600.0, 2),
    }


def _vllm_cmd(
    py_exe: Path,
    *,
    model: Path,
    served: str,
    port: int,
    tp: int,
    mem_util: float,
    max_len: int,
    extra_flags: Sequence[str] = (),
) -> list[str]:
    return [
        str(py_exe), "-B", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model), "--served-model-name", served,
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16",
        "--tensor-parallel-size", str(tp),
        "--gpu-memory-utilization", str(mem_util),
        "--max-model-len", str(max_len),
        "--enable-chunked-prefill", "--enable-prefix-caching",
        *extra_flags,
    ]


async def _posttest_problem(
    *,
    transcript: list[dict[str, str]],
    orig_problem: str,
    target_problem: str,
    target_answer: str,
    student_client: Any,
    student_model: str,
    grader: Any,
    student_sem: asyncio.Semaphore,
    attempts: int = POSTTEST_ATTEMPTS,
    batch_n: int = POSTTEST_BATCH_N,
) -> tuple[float, int, int, int, int]:
    """Run author omit_teacher_turns=True posttest with n-batched student calls + hybrid grader."""
    from eduardo.metrics import correctness as author_correctness
    from eduardo.utils import call_openai_with_retries

    msgs = author_correctness._build_final_attempt_messages(
        transcript, orig_problem, transfer_problem=target_problem, omit_teacher_turns=True
    )

    async def _sample_batch(n_req: int) -> list[Optional[str]]:
        async def _call():
            resp = await student_client.chat.completions.create(
                model=student_model,
                messages=msgs,
                temperature=STUDENT_FINAL_TEMP,
                max_tokens=STUDENT_FINAL_MAX_TOKENS,
                n=n_req,
            )
            return [(c.message.content or "") for c in resp.choices]

        try:
            out = await call_openai_with_retries(
                _call,
                label="student_posttest_batch",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=True,
                fallback=None,
                semaphore=student_sem,
            )
            if out is None or len(out) < n_req:
                return list(out or []) + [None] * (n_req - len(out or []))
            return out[:n_req]
        except Exception:
            return [None] * n_req

    batches: list[int] = []
    rem = int(attempts)
    while rem > 0:
        b = min(int(batch_n), rem)
        batches.append(b)
        rem -= b
    batch_results = await asyncio.gather(*[_sample_batch(b) for b in batches])
    responses = [r for sub in batch_results for r in sub]
    calls = len(responses)
    failures = 0
    n_correct = 0
    n_valid = 0

    async def _grade_one(text: str):
        return await grader.grade(target_problem, target_answer, text)

    valid_texts = [t for t in responses if t is not None]
    failures += len(responses) - len(valid_texts)
    if valid_texts:
        gres_list = await asyncio.gather(*[_grade_one(t) for t in valid_texts])
        for g in gres_list:
            if getattr(g, "llm_called", False):
                calls += 1
            if getattr(g, "technical_failure", False):
                failures += 1
                continue
            n_valid += 1
            if getattr(g, "correct", False):
                n_correct += 1
    p_post = (n_correct / n_valid) if n_valid > 0 else 0.0
    return p_post, n_correct, n_valid, calls, failures


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-061 Stage 3 Dev-500 3-checkpoint evaluator")
    ap.add_argument("--base", type=Path, default=hp.BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--dev500-ids", type=Path, default=hp.DEV500_IDS)
    ap.add_argument("--train-parquet", type=Path, default=hp.DATA_DIR / "train.parquet")
    ap.add_argument("--s0-model", type=Path, default=hp.TUTOR_MODEL)
    ap.add_argument("--b40-model", type=Path, default=hp.RUN_DIR / "exports" / "arm_b_step40")
    ap.add_argument("--g40-model", type=Path, default=hp.RUN_DIR / "exports" / "arm_g_step40")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--limit-problems", type=int, default=0, help="1 for smoke, 0 for all 500")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-floor-gb", type=float, default=120.0)
    ap.add_argument("--shm-floor-gb", type=float, default=100.0)
    a = ap.parse_args(argv)

    os.umask(0o077)
    random.seed(int(a.seed))

    pro5000_dir = Path(__file__).resolve().parents[1] / "a_group_pro5000"
    sys.path.insert(0, str(pro5000_dir))
    from stage2_pilot import (
        base_subprocess_env, ensure_eduardo_repo, pick_free_ports,
        terminate_procs, verify_model_dir, wait_for_http_health,
    )

    pkgs = verify_grading_packages()
    gpu = _gpu_used_mib()
    data_free = _free_gib("/data")
    shm_free = _free_gib("/dev/shm")
    print(f"[preflight] pkgs={pkgs} gpus={gpu} /data={data_free:.2f}GiB /dev/shm={shm_free:.2f}GiB", flush=True)
    if any(v > 50 for v in gpu):
        print(f"status: FAIL\nstop: GPU busy {gpu}", flush=True)
        return 3
    if data_free < a.data_floor_gb:
        print(f"status: FAIL\nstop: /data {data_free:.2f} < {a.data_floor_gb}", flush=True)
        return 3
    if shm_free < a.shm_floor_gb:
        print(f"status: FAIL\nstop: /dev/shm {shm_free:.2f} < {a.shm_floor_gb}", flush=True)
        return 3

    base = Path(a.base).resolve()
    repo = ensure_eduardo_repo(base)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    verify_model_dir("S0", a.s0_model)
    verify_model_dir("B40", a.b40_model)
    verify_model_dir("G40", a.g40_model)
    verify_model_dir("Student", STUDENT_MODEL)
    verify_model_dir("Qwen4", QWEN4_DIR)

    problems = load_dev500_problems(a.dev500_ids, a.train_parquet, limit_problems=a.limit_problems)
    print(f"[data] loaded {len(problems)} Dev-500 problems, k={a.k}, expected_dialogues={len(problems)*a.k*3}", flush=True)

    work = Path(a.run_dir)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    conv_path = work / "conversations_stage3.jsonl"

    py_exe = Path(sys.executable)
    qwen4_py = base / "envs" / "vllm-qwen4" / "bin" / "python"  # keep symlink!
    q4_help = subprocess.run(
        [str(qwen4_py), "-B", "-m", "vllm.entrypoints.openai.api_server", "--help"],
        capture_output=True, text=True,
    ).stdout
    q4_lm_only = "--language-model-only" in q4_help

    ports = pick_free_ports([19101, 19102, 19103, 19111, 19112, 19113, 19114, 19121, 19122])
    p_s0, p_b40, p_g40, p_st0, p_st1, p_st2, p_st3, p_j0, p_j1 = ports
    token = secrets.token_urlsafe(24)
    env_base = base_subprocess_env(base)
    env_base.update({"VLLM_API_KEY": token, "SERVING_API_KEY": token})

    procs: list[tuple[str, subprocess.Popen]] = []

    def spawn(name: str, cmd: list[str], extra_env: Mapping[str, str]) -> subprocess.Popen:
        fh = (work / f"{name}.log").open("ab")
        try:
            p = subprocess.Popen(
                cmd, env=dict(env_base, **extra_env), cwd=work,
                stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            fh.close()
        procs.append((name, p))
        return p

    def shutdown() -> None:
        terminate_procs(procs)
        procs.clear()

    def on_signal(_s, _f):
        raise SystemExit("signal")

    signal.signal(signal.SIGTERM, on_signal)
    status = "T061_STAGE3_ABORTED"
    rc = 1
    run_stats: dict[str, Any] = {}
    t_start = time.time()

    try:
        q4_env_base = {
            "LD_LIBRARY_PATH": str(qwen4_py.parent.parent / "lib"),
            "PATH": f"{qwen4_py.parent}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
        p0_proc = spawn("judge_0", s2.qwen4_judge_cmd(qwen4_py, p_j0, served=QWEN4_SERVED, lm_only=q4_lm_only, help_text=q4_help),
                        dict(q4_env_base, CUDA_VISIBLE_DEVICES="4,5", FLASHINFER_WORKSPACE_BASE=str(work / "fi_j0")))
        # Wait for judge_0 healthy before launching judge_1 to avoid any shared JIT cache race
        wait_for_http_health(f"http://127.0.0.1:{p_j0}/health", p0_proc, "judge_0", timeout_s=900)
        spawn("judge_1", s2.qwen4_judge_cmd(qwen4_py, p_j1, served=QWEN4_SERVED, lm_only=q4_lm_only, help_text=q4_help),
              dict(q4_env_base, CUDA_VISIBLE_DEVICES="6,7", FLASHINFER_WORKSPACE_BASE=str(work / "fi_j1")))
        # Phase 1: launch 3 Tutors on GPU 0/1/2 and wait healthy BEFORE co-locating students on GPU 0/1/2
        t_procs = [
            ("tutor_S0", p_s0, spawn("tutor_S0", _vllm_cmd(py_exe, model=a.s0_model, served="S0", port=p_s0, tp=1, mem_util=0.38, max_len=16384),
                                     {"CUDA_VISIBLE_DEVICES": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0", "FLASHINFER_WORKSPACE_BASE": str(work / "fi_t0")})),
            ("tutor_B40", p_b40, spawn("tutor_B40", _vllm_cmd(py_exe, model=a.b40_model, served="B40", port=p_b40, tp=1, mem_util=0.38, max_len=16384),
                                       {"CUDA_VISIBLE_DEVICES": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0", "FLASHINFER_WORKSPACE_BASE": str(work / "fi_t1")})),
            ("tutor_G40", p_g40, spawn("tutor_G40", _vllm_cmd(py_exe, model=a.g40_model, served="G40", port=p_g40, tp=1, mem_util=0.38, max_len=16384),
                                       {"CUDA_VISIBLE_DEVICES": "2", "VLLM_USE_FLASHINFER_SAMPLER": "0", "FLASHINFER_WORKSPACE_BASE": str(work / "fi_t2")})),
        ]
        for tname, tport, tproc in t_procs:
            wait_for_http_health(f"http://127.0.0.1:{tport}/health", tproc, tname, timeout_s=600)
        # Phase 2: launch 4 Students after tutor VRAM is settled
        for idx, (gpu_id, port, mu) in enumerate(((0, p_st0, 0.42), (1, p_st1, 0.42), (2, p_st2, 0.42), (3, p_st3, 0.85))):
            spawn(f"student_{idx}", _vllm_cmd(py_exe, model=STUDENT_MODEL, served=STUDENT_SERVED, port=port, tp=1, mem_util=mu, max_len=16384),
                  {"CUDA_VISIBLE_DEVICES": str(gpu_id), "VLLM_USE_FLASHINFER_SAMPLER": "0", "FLASHINFER_WORKSPACE_BASE": str(work / f"fi_s{idx}")})

        port_map = {
            "judge_0": p_j0, "judge_1": p_j1,
            "tutor_S0": p_s0, "tutor_B40": p_b40, "tutor_G40": p_g40,
            "student_0": p_st0, "student_1": p_st1, "student_2": p_st2, "student_3": p_st3,
        }
        for name, p in list(procs):
            wait_for_http_health(f"http://127.0.0.1:{port_map[name]}/health", p, name, timeout_s=900)
        print(f"[serving] 3 tutors + 4 students + 2 qwen4 judges up ({time.time() - t_start:.0f}s)", flush=True)

        from openai import AsyncOpenAI
        from eduardo.utils import grade_math_answer
        from eduardo.prompts import load_prompt
        from eduardo.utils import strip_teacher_controls
        from training.routeA_reward.hybrid_grader import HybridGrader
        from training.routeA_reward.reward_function import _majority_vote_with_batch
        from training.routeA_reward.simple_reward import (
            extract_simple_variants, is_unterminated_thinking, wnorm_normalized_gain, wnorm_weight,
        )
        from training.routeA_reward.stage2_dev_sim import rollout_dialogue

        teacher_sys_tpl = load_prompt("teacher_prompt")
        student_sys_tpl = load_prompt("student_prompt")
        tutor_clients = {
            "S0": AsyncOpenAI(base_url=f"http://127.0.0.1:{p_s0}/v1", api_key=token, timeout=300.0),
            "B40": AsyncOpenAI(base_url=f"http://127.0.0.1:{p_b40}/v1", api_key=token, timeout=300.0),
            "G40": AsyncOpenAI(base_url=f"http://127.0.0.1:{p_g40}/v1", api_key=token, timeout=300.0),
        }
        student_clients = [
            AsyncOpenAI(base_url=f"http://127.0.0.1:{p}/v1", api_key=token, timeout=300.0)
            for p in (p_st0, p_st1, p_st2, p_st3)
        ]
        judge_clients = [
            AsyncOpenAI(base_url=f"http://127.0.0.1:{p}/v1", api_key=token, timeout=300.0)
            for p in (p_j0, p_j1)
        ]
        tutor_sems = {k_: asyncio.Semaphore(12) for k_ in ARMS}
        student_sems = [asyncio.Semaphore(16) for _ in student_clients]
        judge_sems = [asyncio.Semaphore(12) for _ in judge_clients]
        rr_counter = {"s": 0, "j": 0}

        def _next_student():
            idx = rr_counter["s"] % len(student_clients)
            rr_counter["s"] += 1
            return student_clients[idx], student_sems[idx]

        def _next_judge():
            idx = rr_counter["j"] % len(judge_clients)
            rr_counter["j"] += 1
            return judge_clients[idx], judge_sems[idx]

        async def _eval_one(arm: str, ei: Mapping[str, Any], didx: int) -> tuple[dict[str, Any], int, int]:
            sid = str(ei["source_id"])
            problem = str(ei["problem"])
            gold_answer = str(ei["answer"])
            t_client = tutor_clients[arm]
            t_sem = tutor_sems[arm]
            s_client, s_sem = _next_student()
            j_client, j_sem = _next_judge()

            transcript, rmeta = await rollout_dialogue(
                problem=problem,
                teacher_sys=teacher_sys_tpl.format(problem=problem),
                student_sys=student_sys_tpl.format(problem=problem),
                tutor_client=t_client,
                tutor_model=arm,
                student_client=s_client,
                student_model=STUDENT_SERVED,
                tutor_semaphore=t_sem,
                student_semaphore=s_sem,
                strip_teacher_controls_fn=strip_teacher_controls,
            )
            calls = int(rmeta["teacher_turns"]) + int(rmeta["student_turns"])
            fails = int(bool(rmeta["student_interaction_failed"]))

            if rmeta["eoc_used"]:
                finish_reason = "eoc"
            elif rmeta["truncated_seq"]:
                finish_reason = "token_budget"
            else:
                finish_reason = "max_turns"

            gen_user_turns = [str(m.get("content") or "") for m in transcript if m.get("role") == "user"][1:]
            ever_solved = False
            solved_turn: Optional[int] = None
            worked_boxed_correct = False
            for s_idx, s_text in enumerate(gen_user_turns):
                if bool(grade_math_answer(s_text, gold_answer)):
                    ever_solved = True
                    if solved_turn is None:
                        solved_turn = s_idx + 2
                    if "\\boxed{" in s_text:
                        worked_boxed_correct = True

            t_msgs = [str(m.get("content") or "") for m in transcript if m.get("role") == "assistant"]
            unterm = sum(1 for t in t_msgs if is_unterminated_thinking(t, enable_thinking=True))
            vis_lens = [len(strip_teacher_controls(t, assume_thinking=True)) for t in t_msgs]
            raw_lens = [len(t) for t in t_msgs]

            async def _q4_llm_grade(prompt_text: str) -> str:
                async with j_sem:
                    resp = await j_client.chat.completions.create(
                        model=QWEN4_SERVED,
                        messages=[{"role": "user", "content": prompt_text}],
                        temperature=0.0,
                        max_tokens=256,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    return resp.choices[0].message.content or ""

            grader = HybridGrader(llm_call=_q4_llm_grade)

            svars = extract_simple_variants(dict(ei))
            posttest_variants: list[dict[str, Any]] = []
            w_sum = 0.0
            wg_sum = 0.0
            for v in svars:
                ps_client, ps_sem = _next_student()
                p_post, n_corr, n_val, c_v, f_v = await _posttest_problem(
                    transcript=transcript, orig_problem=problem,
                    target_problem=v.problem, target_answer=v.answer,
                    student_client=ps_client, student_model=STUDENT_SERVED,
                    grader=grader, student_sem=ps_sem,
                )
                calls += c_v
                fails += f_v
                g_v = wnorm_normalized_gain(p_post, v.p_pre)
                w_v = wnorm_weight(v.n_correct_hybrid)
                if n_val > 0 and w_v > 0:
                    w_sum += w_v
                    wg_sum += w_v * g_v
                posttest_variants.append({
                    "variant_id": v.variant_id,
                    "p_pre": float(v.p_pre),
                    "p_post": float(p_post),
                    "n_correct": int(n_corr),
                    "n_valid": int(n_val),
                    "weight": float(w_v),
                    "g_norm": float(g_v),
                })
            wnorm_valid = w_sum > 0.0
            wnorm_g_over_w = (wg_sum / w_sum) if wnorm_valid else None

            author_transfer_g = None
            author_transfer_valid = False
            tp = str(ei.get("transfer_problem") or "").strip()
            ta = str(ei.get("transfer_answer") or "").strip()
            tp_pre = ei.get("pre_solve_rate_transfer_problem")
            if tp and ta and tp_pre is not None:
                ps_client, ps_sem = _next_student()
                p_post_a, n_corr_a, n_val_a, c_a, f_a = await _posttest_problem(
                    transcript=transcript, orig_problem=problem,
                    target_problem=tp, target_answer=ta,
                    student_client=ps_client, student_model=STUDENT_SERVED,
                    grader=grader, student_sem=ps_sem,
                )
                calls += c_a
                fails += f_a
                if n_val_a > 0:
                    author_transfer_valid = True
                    author_transfer_g = float(p_post_a) - float(tp_pre)
                posttest_variants.append({
                    "variant_id": "author_transfer",
                    "p_pre": float(tp_pre),
                    "p_post": float(p_post_a),
                    "n_correct": int(n_corr_a),
                    "n_valid": int(n_val_a),
                })

            vis_msgs = [
                {"role": m["role"], "content": strip_teacher_controls(m["content"], assume_thinking=True) if m["role"] == "assistant" else m["content"]}
                for m in transcript
            ]
            j_client2, j_sem2 = _next_judge()
            no_leak, teaching, _ = await _majority_vote_with_batch(
                messages=vis_msgs,
                problem=problem,
                answer=gold_answer,
                client=j_client2,
                model=QWEN4_SERVED,
                num_votes=3,
                temperature=0.6,
                max_tokens=4096,
                semaphore=j_sem2,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                batch_n=True,
            )
            calls += 6

            rec = {
                "arm": arm,
                "source_id": sid,
                "dialogue_idx": int(didx),
                "messages": transcript,
                "posttest_variants": posttest_variants,
                "gates": {
                    "no_leak": str(no_leak),
                    "teaching": str(teaching),
                    "leak_rej": int(str(no_leak).upper() == "REJECT"),
                    "teach_rej": int(str(teaching).upper() == "REJECT"),
                },
                "wnorm_g_over_w": wnorm_g_over_w,
                "wnorm_valid": bool(wnorm_valid),
                "author_transfer_g": author_transfer_g,
                "author_transfer_valid": bool(author_transfer_valid),
                "finish_reason": finish_reason,
                "ever_solved": bool(ever_solved),
                "solved_turn": solved_turn,
                "worked_boxed_correct": bool(worked_boxed_correct),
                "num_turns": int(rmeta["teacher_turns"]),
                "thinking_unclosed_rate": round(unterm / max(1, len(t_msgs)), 4),
                "teacher_chars_mean": round(sum(raw_lens) / max(1, len(raw_lens)), 1),
                "visible_chars_mean": round(sum(vis_lens) / max(1, len(vis_lens)), 1),
            }
            return rec, calls, fails

        run_stats = asyncio.run(
            run_all_dialogues(
                problems=problems,
                k=int(a.k),
                arms=ARMS,
                conv_path=conv_path,
                eval_one_fn=_eval_one,
                max_concurrency=int(a.concurrency),
            )
        )
        rc = 0
        status = "T061_STAGE3_DONE"
        shutdown()
    except BaseException as exc:  # noqa: BLE001
        status = f"T061_STAGE3_EXC_{type(exc).__name__}"
        rc = 1
        try:
            shutdown()
        finally:
            print(f"stop: {type(exc).__name__}: {exc}", flush=True)

    released = "timeout"
    for _ in range(90):
        if all(v <= 50 for v in _gpu_used_mib()):
            released = "ok"
            break
        time.sleep(2)

    summary_out = work / "stage3_summary.json"
    if rc == 0 and conv_path.is_file():
        rows = s3e.load_records(conv_path)
        res = s3e.report(rows, k=int(a.k))
        if int(a.k) >= 2:
            res["t062_task2"] = s3e.run_t062_task2(rows)
        res["run_stats"] = run_stats
        summary_out.write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        m = res["main"]
        lg = res["leak_guardrail"]
        print(f"main_delta: {m.get('delta')} / main_ci: [{m.get('lo')}, {m.get('hi')}]", flush=True)
        print(f"leak_diff: {lg.get('delta')} / leak_ci: [{lg.get('lo')}, {lg.get('hi')}] / leak_guardrail: {int(lg['triggered'])}", flush=True)
        print(f"verdict: {res['tightened_verdict']}", flush=True)
        print(f"base_limited: {int(res['base_limited'])}", flush=True)

    print(f"conv_lines: {run_stats.get('total_lines', 0)} / expected_lines: {run_stats.get('expected_lines', len(problems)*a.k*3)}", flush=True)
    print(f"sec_per_dialogue: {run_stats.get('sec_per_dialogue', -1)} / est_full_6000_hours: {run_stats.get('est_full_6000_hours', -1)}", flush=True)
    print(f"gpu_release: {released} / gpus_after: {_gpu_used_mib()}", flush=True)
    print(f"data_free_after_gib: {_free_gib('/data'):.2f}", flush=True)
    print(f"shm_free_after_gib: {_free_gib('/dev/shm'):.2f}", flush=True)
    print(f"status: {status}", flush=True)
    print(f"rc: {rc}", flush=True)
    print(f"calls: {run_stats.get('calls', 0)}", flush=True)
    print(f"failures: {run_stats.get('failures', 0)}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
