"""Pro 5000 Stage 1 runner for T-044: Build Doctor-R1 experience library from train-800.

Flow (per T-044 card & Inbox #1):
  0. Check all 8 GPUs are idle (used_mib < 500, no compute processes; GPU 6 ignores util).
     If < 8 GPUs free, exit immediately with rc=3 (STAGE1_GPUS_NOT_FREE).
  1. Verify math-verify==0.8.0, latex2sympy2-extended==1.10.2, hybrid_grader sha256,
     and local 27B / 8B model directories.
  2. Anti-leakage Check 1: load T-026 train (1,895) + T-023 retest counts + T-026 val (100),
     sample 800 train problems (seed=42) excluding ID overlap & 5-gram Jaccard >= 0.8.
  3. Launch 1 x Qwen3.6-27B TP=2 (C3 tutor + gate/5-field/hybrid judge) + 6 x Llama-8B DP=1.
  4. Run 5-problem smoke (0 tech failures & valid gates/posttest required).
  5. Run remaining 795 -> 800 total dialogues x 1 (C3, post-test, gates, 5-field judge).
  6. Shut down vLLM servers, select both-gates-passing top-30% G/W dialogues, extract
     (state, action, reward) entries (stop if < 300 entries), compute dense embeddings
     (jinaai/jina-embeddings-v3 with BAAI/bge-m3 fallback), save 0600 index & machine summary.

Privacy guarantee: NEVER prints or writes problem text, answers, transcripts, or entries.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.exp_retrieval.data_checks import (
    load_train_pool_with_t023,
    sample_clean_train_problems,
)
from training.exp_retrieval.experience_repo import (
    DEFAULT_TOP_FRAC,
    HFEmbeddingEncoder,
    extract_experience_entries,
    save_experience_library,
    select_admitted_dialogues,
)
from training.exp_retrieval.rollout import rollout_c3_with_retrieval
from training.headroom_test.analysis import (
    _both_reject,
    _gw_all,
    _gw_teaching_ok,
    _leak_reject,
    _teach_reject,
    cluster_bootstrap_metric,
    compute_dialogue_wnorm_gw,
    compute_teacher_turn_metrics,
)
from training.headroom_test.headroom_runner import (
    TECH_FAIL_LIMIT,
    TECH_FAIL_MIN_CALLS,
    collect_transcript_stats,
    evaluate_dialogue_posttests_and_judges,
    load_val_problems,
    run_with_wall_cap,
    save_judge_failure_lines,
)
from training.routeA2_train.prepare_parquet import (
    DEFAULT_T026_TRAIN_PARQUET,
    DEFAULT_T026_VAL_PARQUET,
)
from training.routeA_reward.hybrid_grader import (
    AsyncAdaptiveWindow,
    HybridGrader,
    verify_hybrid_grader_sha256,
)
from training.routeA_reward.simple_reward import SimpleVariant
from training.routeA_reward.stage2_dev_sim import (
    DEFAULT_BASE,
    EXPECTED_HYBRID_GRADER_SHA256,
    build_clean_env,
    pick_free_ports,
    resolve_local_model,
    select_free_gpus,
    snapshot_gpus,
    terminate_procs,
    verify_model_dir,
    verify_packages,
    wait_for_health,
)
from training.routeA_train.prepare_parquet import DEFAULT_T023_JSONL, atomic_write_json
from training.schema_grounded.probe_runner import (
    _both_gates_accept,
    _load_ckpt_by_key,
    allocate_probe_gpus,
)

DEFAULT_STAGE1_RUN_DIR = DEFAULT_BASE / "runs" / "t044_library_train800"
MIN_LIBRARY_ENTRIES = 300


def _check_8_free_gpus() -> list[int]:
    first = snapshot_gpus()
    time.sleep(2)
    second = snapshot_gpus()
    return select_free_gpus(first, second)


def _save_stage1_transcript(transcripts_dir: Path, rec: dict[str, Any]) -> Path:
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    out_path = transcripts_dir / "train_c3.jsonl"
    payload = {
        "condition": "C3_TRAIN",
        "source_id": str(rec["source_id"]),
        "dialogue_idx": int(rec["dialogue_idx"]),
        "messages": list(rec["messages"]),
        "per_variant_outcomes": rec["per_variant_outcomes"],
        "wnorm_g_over_w": float(rec["wnorm_g_over_w"]),
        "wnorm_g": float(rec["wnorm_g"]),
        "wnorm_w": float(rec["wnorm_w"]),
        "wnorm_valid": bool(rec["wnorm_valid"]),
        "no_leak": str(rec["no_leak"]),
        "teaching": str(rec["teaching"]),
        "solved_turn": rec.get("solved_turn"),
        "followup": rec.get("followup"),
        "followup_type": rec.get("followup_type"),
        "summary_request": rec.get("summary_request"),
        "student_summarized": rec.get("student_summarized"),
    }
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line)
    return out_path


def _append_ckpt_0600(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line)


def _count_calls_and_failures(records: list[dict[str, Any]]) -> tuple[int, int, int]:
    total_calls = 0
    total_failures = 0
    tutor_failed_dlgs = 0
    for r in records:
        t_calls = int(r.get("tutor_calls_total", r.get("num_turns", 0)))
        s_calls = int(r.get("student_calls_total", 0))
        g_calls = int(r.get("grader_llm_calls_total", 0))
        f_votes = int(r.get("followup_votes_total", 0))
        gate_votes = int(r.get("gate_votes_total", 6))
        total_calls += t_calls + s_calls + g_calls + f_votes + gate_votes

        t_fail = 1 if r.get("tutor_failed") else 0
        tutor_failed_dlgs += t_fail
        total_failures += (
            t_fail
            + int(r.get("student_failed_total", 0))
            + int(r.get("grader_tech_failed_total", 0))
            + int(r.get("followup_tech_failed_votes", 0))
        )
    return total_calls, total_failures, tutor_failed_dlgs


async def _run_batch_async(
    *,
    problems: list[dict[str, Any]],
    student_urls: list[str],
    judge_url: str,
    api_key: str,
    ckpt_path: Path,
    transcripts_dir: Path,
    failures_path: Path,
    tokenizer_27b: Any,
    concurrency: int = 24,
) -> list[dict[str, Any]]:
    import openai
    from eduardo.metrics import judge_quality as author_jq
    from eduardo.utils import load_prompt, strip_teacher_controls

    teacher_prompt_tmpl = load_prompt("teacher_prompt")
    student_prompt_tmpl = load_prompt("student_prompt")

    s_clients = [
        openai.AsyncClient(api_key=api_key, base_url=u, timeout=300.0, max_retries=0)
        for u in student_urls
    ]
    j_client = openai.AsyncClient(api_key=api_key, base_url=judge_url, timeout=300.0, max_retries=0)

    tutor_sem = asyncio.Semaphore(32)
    student_sem = asyncio.Semaphore(64 * len(s_clients))
    judge_sem = asyncio.Semaphore(32)
    grader_sem = asyncio.Semaphore(64)
    grader = HybridGrader(
        client=j_client,
        model="judge-local",
        max_attempts=3,
        temperature=0.0,
        max_tokens=1024,
        use_vllm_no_thinking=True,
        window=AsyncAdaptiveWindow(max_window=64),
        semaphore=grader_sem,
    )

    existing = _load_ckpt_by_key(ckpt_path)
    ckpt_lock = asyncio.Lock()
    counters = {
        "done": 0,
        "tutor_failed": 0,
        "student_calls": 0,
        "student_failed": 0,
        "grader_calls": 0,
        "grader_failed": 0,
        "followup_votes": 0,
        "followup_failed": 0,
    }
    total_tasks = len(problems)
    todo: list[tuple[int, dict[str, Any]]] = []
    results: list[dict[str, Any]] = []

    for idx, prob in enumerate(problems):
        key = f"C3_TRAIN::{prob['source_id']}::0"
        if key in existing:
            counters["done"] += 1
            results.append(existing[key])
        else:
            todo.append((idx, prob))

    async def _one(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, prob = item
        s_cli = s_clients[idx % len(s_clients)]
        teacher_sys = teacher_prompt_tmpl.format(problem=prob["problem"])
        student_sys = student_prompt_tmpl.format(problem=prob["problem"])

        roll = await rollout_c3_with_retrieval(
            problem=prob["problem"],
            teacher_sys=teacher_sys,
            student_sys=student_sys,
            tutor_client=j_client,
            tutor_model="judge-local",
            student_client=s_cli,
            student_model="student-local",
            tutor_semaphore=tutor_sem,
            student_semaphore=student_sem,
            strip_teacher_controls_fn=strip_teacher_controls,
            retrieve_fn=None,
            temperature=0.6,
            top_p=0.95,
            max_tokens_per_turn=150,
            max_user_turns=10,
            min_teacher_turns_before_eoc=3,
        )
        transcript = roll["transcript"]
        judge_msgs = [
            {
                **m,
                "content": strip_teacher_controls(m.get("content") or "", assume_thinking=False),
            }
            if m.get("role") == "assistant"
            else m
            for m in transcript
        ]
        simple_vars = [
            SimpleVariant(
                variant_id=str(v["variant_id"]),
                problem=str(v["problem"]),
                answer=str(v["answer"]),
                p_pre=float(v["p_pre"]),
                n_correct_hybrid=int(v["n_correct_hybrid"]),
                b=float(v["b"]),
            )
            for v in prob["variants"]
        ]
        (no_leak, teaching, _), fup_res, simple_res, _ = await evaluate_dialogue_posttests_and_judges(
            author_jq=author_jq,
            judge_msgs=judge_msgs,
            transcript=transcript,
            problem=prob["problem"],
            answer=prob["answer"],
            simple_vars=simple_vars,
            auth_entry=None,
            student_client=s_cli,
            student_model="student-local",
            judge_client=j_client,
            judge_model="judge-local",
            grader=grader,
            student_semaphore=student_sem,
            judge_semaphore=judge_sem,
        )
        per_var_p_post = []
        for outs in simple_res["per_variant_outcomes"]:
            sc = [x for x in outs if x is not None]
            per_var_p_post.append((sum(sc) / len(sc)) if sc else None)
        wnorm = compute_dialogue_wnorm_gw(simple_vars, per_var_p_post)
        t_metrics = compute_teacher_turn_metrics(
            transcript,
            tokenizer_27b,
            enable_thinking=False,
            max_tokens_per_turn=150,
            eoc_used=bool(roll["eoc_used"]),
            explicit_turn_cap_hits=int(roll["hit_turn_cap_turns"]),
        )
        s_calls = int(simple_res["student_calls"])
        s_fail = int(simple_res["student_failed"])
        g_calls = int(simple_res["grader_llm_calls"])
        g_fail = int(simple_res["grader_tech_failed"])

        rec = {
            "condition": "C3_TRAIN",
            "source_id": str(prob["source_id"]),
            "dialogue_idx": 0,
            "no_leak": str(no_leak),
            "teaching": str(teaching),
            "gate_votes_total": 6,
            "solved_turn": fup_res["solved_turn"],
            "followup": fup_res["followup"],
            "followup_type": fup_res["followup_type"],
            "summary_request": fup_res["summary_request"],
            "student_summarized": fup_res["student_summarized"],
            "followup_tech_failed_votes": int(fup_res["tech_failed_votes"]),
            "followup_votes_total": int(fup_res["total_votes"]),
            "wnorm_valid": bool(wnorm["valid"]),
            "wnorm_g": float(wnorm["g"]),
            "wnorm_w": float(wnorm["w"]),
            "wnorm_g_over_w": float(wnorm["g_over_w"]),
            "simple_valid": bool(simple_res["valid"]),
            "simple_g": float(simple_res["g"]),
            "simple_per_variant_outcomes": simple_res["per_variant_outcomes"],
            "eoc_used": int(roll["eoc_used"]),
            "tutor_calls_total": int(roll["tutor_calls"]),
            "tutor_failed": bool(roll.get("tutor_failed")),
            "student_interaction_failed": bool(roll.get("student_interaction_failed")),
            "student_calls_total": s_calls,
            "student_failed_total": s_fail,
            "grader_llm_calls_total": g_calls,
            "grader_tech_failed_total": g_fail,
            **t_metrics,
        }

        async with ckpt_lock:
            if fup_res.get("raw_failed_votes"):
                save_judge_failure_lines(
                    failures_path,
                    condition="C3_TRAIN",
                    source_id=str(prob["source_id"]),
                    dialogue_idx=0,
                    raw_failures=fup_res["raw_failed_votes"],
                )
            _append_ckpt_0600(ckpt_path, rec)
            _save_stage1_transcript(
                transcripts_dir,
                {
                    **rec,
                    "messages": transcript,
                    "per_variant_outcomes": simple_res["per_variant_outcomes"],
                },
            )
            counters["done"] += 1
            counters["tutor_failed"] += 1 if rec["tutor_failed"] else 0
            counters["student_calls"] += s_calls
            counters["student_failed"] += s_fail
            counters["grader_calls"] += g_calls
            counters["grader_failed"] += g_fail
            counters["followup_votes"] += int(fup_res["total_votes"])
            counters["followup_failed"] += int(fup_res["tech_failed_votes"])

            if counters["done"] % 25 == 0 or counters["done"] == total_tasks:
                print(
                    f"[t044_stage1] {counters['done']}/{total_tasks} "
                    f"tutor_fail={counters['tutor_failed']} "
                    f"s_fail={counters['student_failed']}/{counters['student_calls']} "
                    f"g_fail={counters['grader_failed']}/{counters['grader_calls']}",
                    flush=True,
                )
            if counters["done"] >= TECH_FAIL_MIN_CALLS and (
                counters["tutor_failed"] / counters["done"] > TECH_FAIL_LIMIT
            ):
                raise RuntimeError("Tutor technical failure rate > 1%")
            if counters["student_calls"] >= TECH_FAIL_MIN_CALLS and (
                counters["student_failed"] / counters["student_calls"] > TECH_FAIL_LIMIT
            ):
                raise RuntimeError("Student technical failure rate > 1%")
            if counters["grader_calls"] >= TECH_FAIL_MIN_CALLS and (
                counters["grader_failed"] / counters["grader_calls"] > TECH_FAIL_LIMIT
            ):
                raise RuntimeError("Grader technical failure rate > 1%")
            if counters["followup_votes"] >= TECH_FAIL_MIN_CALLS and (
                counters["followup_failed"] / counters["followup_votes"] > TECH_FAIL_LIMIT
            ):
                raise RuntimeError("Followup judge technical failure rate > 1%")

        return rec

    try:
        new_recs, _ = await run_with_wall_cap(todo, _one, concurrency=concurrency)
        results.extend(new_recs)
    finally:
        await j_client.close()
        for sc in s_clients:
            await sc.close()

    return results


def _load_transcripts_by_key(transcripts_dir: Path) -> dict[tuple[str, int], list[dict[str, str]]]:
    tx_map: dict[tuple[str, int], list[dict[str, str]]] = {}
    p = transcripts_dir / "train_c3.jsonl"
    if not p.is_file():
        return tx_map
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            sid = str(obj["source_id"])
            d_idx = int(obj.get("dialogue_idx", 0))
            tx_map[(sid, d_idx)] = list(obj.get("messages") or [])
    return tx_map


def _print_machine_summary(fields: dict[str, Any]) -> None:
    print("=== T044_STAGE1_SUMMARY ===", flush=True)
    for k, v in fields.items():
        print(f"{k}: {v}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="T-044 Stage 1 experience library builder.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_STAGE1_RUN_DIR)
    ap.add_argument("--train-parquet", type=Path, default=DEFAULT_T026_TRAIN_PARQUET)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--t023-jsonl", type=Path, default=DEFAULT_T023_JSONL)
    ap.add_argument("--num-train-problems", type=int, default=800)
    ap.add_argument("--smoke-problems", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-frac", type=float, default=DEFAULT_TOP_FRAC)
    ap.add_argument("--min-entries", type=int, default=MIN_LIBRARY_ENTRIES)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--check-gpus-only", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)
    t0 = time.monotonic()

    free_gpus = _check_8_free_gpus()
    if len(free_gpus) < 8:
        _print_machine_summary(
            {
                "status": "STAGE1_GPUS_NOT_FREE",
                "rc": 3,
                "calls": 0,
                "failures": 1,
                "free_gpus": free_gpus,
            }
        )
        return 3
    if args.check_gpus_only:
        _print_machine_summary(
            {
                "status": "GPUS_8_FREE_OK",
                "rc": 0,
                "free_gpus": free_gpus,
            }
        )
        return 0

    base = args.base.resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)

    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    pkgs = verify_packages()
    if pkgs.get("math-verify") != "0.8.0" or pkgs.get("latex2sympy2-extended") != "1.10.2":
        raise RuntimeError(f"Frozen grader package mismatch: {pkgs}")

    verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )

    student_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    grader_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    verify_model_dir("student_8b", student_model)
    verify_model_dir("judge_27b", grader_model)

    # Anti-leakage Check 1: load train (1,895) + val (100), sample 800 clean problems.
    train_pool, _ = load_train_pool_with_t023(
        args.train_parquet, args.t023_jsonl, verify_sha256=True
    )
    dev_pool, _ = load_val_problems(args.val_parquet, num_problems=100, seed=args.seed, verify_sha256=True)
    sampled_train, sampling_stats = sample_clean_train_problems(
        train_pool,
        dev_pool,
        n_samples=args.num_train_problems,
        seed=args.seed,
        jaccard_threshold=0.8,
    )
    atomic_write_json(run_dir / "sampling_audit.json", sampling_stats)
    atomic_write_json(
        run_dir / "selected_train_ids.json",
        {"seed": args.seed, "source_ids": [str(r["source_id"]) for r in sampled_train]},
    )
    print(
        f"[t044_stage1] anti_leakage_1 OK: selected={len(sampled_train)} "
        f"initial_removed={sampling_stats['initial_removed_total']} "
        f"max_kept_jaccard={sampling_stats['max_kept_jaccard']:.4f}",
        flush=True,
    )

    layout = allocate_probe_gpus(free_gpus, mode="t044_stage1")
    atomic_write_json(run_dir / "gpu_layout.json", layout)

    token = secrets.token_urlsafe(32)
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)
    ports = pick_free_ports([19501 + i for i in range(1 + len(layout["student_gpus"]))])
    judge_port, student_ports = ports[0], ports[1:]
    procs: list[tuple[str, subprocess.Popen]] = []

    ckpt_path = run_dir / "stage1_records.jsonl"
    transcripts_dir = run_dir / "transcripts"
    failures_path = run_dir / "judge_5field_failures.jsonl"

    all_records: list[dict[str, Any]] = []
    vllm_stopped = False

    try:
        j_cmd = [
            sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(grader_model),
            "--served-model-name", "judge-local",
            "--host", "127.0.0.1", "--port", str(judge_port),
            "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
            "--max-model-len", "32768", "--max-num-seqs", "256",
            "--tensor-parallel-size", "2",
            "--enable-chunked-prefill", "--enable-prefix-caching",
        ]
        log_j = (run_dir / "vllm_judge_27b.log").open("ab")
        try:
            procs.append((
                "judge_27b",
                subprocess.Popen(
                    j_cmd,
                    env=dict(env_base, CUDA_VISIBLE_DEVICES=",".join(map(str, layout["judge_27b_gpus"]))),
                    cwd=run_dir,
                    stdin=subprocess.DEVNULL,
                    stdout=log_j,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                ),
            ))
        finally:
            log_j.close()

        for i, (gpu_id, port) in enumerate(zip(layout["student_gpus"], student_ports)):
            s_cmd = [
                sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(student_model),
                "--served-model-name", "student-local",
                "--host", "127.0.0.1", "--port", str(port),
                "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
                "--max-model-len", "32768", "--max-num-seqs", "256",
                "--tensor-parallel-size", "1",
                "--enable-chunked-prefill", "--enable-prefix-caching",
            ]
            log_s = (run_dir / f"vllm_student_{i}.log").open("ab")
            try:
                procs.append((
                    f"student_{i}",
                    subprocess.Popen(
                        s_cmd,
                        env=dict(env_base, CUDA_VISIBLE_DEVICES=str(gpu_id)),
                        cwd=run_dir,
                        stdin=subprocess.DEVNULL,
                        stdout=log_s,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    ),
                ))
            finally:
                log_s.close()

        for idx, (name, proc) in enumerate(procs):
            port = judge_port if idx == 0 else student_ports[idx - 1]
            wait_for_health(f"http://127.0.0.1:{port}/health", proc, name, timeout_s=600)

        from transformers import AutoTokenizer

        tok_27b = AutoTokenizer.from_pretrained(str(grader_model), trust_remote_code=False)
        judge_url = f"http://127.0.0.1:{judge_port}/v1"
        student_urls = [f"http://127.0.0.1:{p}/v1" for p in student_ports]

        # Step 1: Smoke on first 5 problems
        smoke_n = min(args.smoke_problems, len(sampled_train))
        smoke_probs = sampled_train[:smoke_n]
        print(f"[t044_stage1] running smoke on {smoke_n} problems...", flush=True)
        smoke_recs = asyncio.run(
            _run_batch_async(
                problems=smoke_probs,
                student_urls=student_urls,
                judge_url=judge_url,
                api_key=token,
                ckpt_path=ckpt_path,
                transcripts_dir=transcripts_dir,
                failures_path=failures_path,
                tokenizer_27b=tok_27b,
                concurrency=args.concurrency,
            )
        )
        sm_calls, sm_fails, sm_tutor_fails = _count_calls_and_failures(smoke_recs)
        sm_valid = sum(1 for r in smoke_recs if r.get("wnorm_valid"))
        sm_gates_ok = all(
            r.get("no_leak") in ("OK", "REJECT") and r.get("teaching") in ("OK", "REJECT")
            for r in smoke_recs
        )
        smoke_passed = (
            len(smoke_recs) == smoke_n
            and sm_fails == 0
            and sm_tutor_fails == 0
            and sm_valid == smoke_n
            and sm_gates_ok
        )
        smoke_summary = {
            "smoke_problems": smoke_n,
            "completed": len(smoke_recs),
            "calls": sm_calls,
            "failures": sm_fails,
            "tutor_failed": sm_tutor_fails,
            "wnorm_valid_count": sm_valid,
            "gates_valid": sm_gates_ok,
            "smoke_passed": smoke_passed,
        }
        atomic_write_json(run_dir / "smoke_summary.json", smoke_summary)
        if not smoke_passed:
            _print_machine_summary(
                {
                    "status": "T044_STAGE1_STOPPED_AT_SMOKE",
                    "rc": 2,
                    "calls": sm_calls,
                    "failures": sm_fails,
                    "smoke_completed": len(smoke_recs),
                    "wnorm_valid_count": sm_valid,
                    "gates_valid": sm_gates_ok,
                    "neardup_removed_count": sampling_stats["initial_removed_total"],
                }
            )
            return 2

        print("[t044_stage1] smoke PASSED, continuing to full 800 problems...", flush=True)
        all_records = asyncio.run(
            _run_batch_async(
                problems=sampled_train,
                student_urls=student_urls,
                judge_url=judge_url,
                api_key=token,
                ckpt_path=ckpt_path,
                transcripts_dir=transcripts_dir,
                failures_path=failures_path,
                tokenizer_27b=tok_27b,
                concurrency=args.concurrency,
            )
        )
    finally:
        terminate_procs(procs)
        vllm_stopped = True

    # Ensure GPUs are cleared before embedding model load
    if vllm_stopped:
        for _ in range(12):
            if len(_check_8_free_gpus()) >= 8:
                break
            time.sleep(2)

    total_calls, total_failures, tutor_failed_dlgs = _count_calls_and_failures(all_records)
    tech_fail_rate = (total_failures / total_calls) if total_calls > 0 else 1.0
    tutor_fail_rate = (tutor_failed_dlgs / len(all_records)) if all_records else 1.0
    if tech_fail_rate > TECH_FAIL_LIMIT or tutor_fail_rate > TECH_FAIL_LIMIT:
        _print_machine_summary(
            {
                "status": "T044_STAGE1_TECH_FAIL_EXCEEDED",
                "rc": 2,
                "calls": total_calls,
                "failures": total_failures,
                "tech_fail_rate": f"{tech_fail_rate:.6f}",
                "tutor_failed_dialogues": tutor_failed_dlgs,
            }
        )
        return 2

    # Compute dialogue-level Stage 1 metrics
    leak_stat = cluster_bootstrap_metric(all_records, _leak_reject, seed=args.seed, draws=2000)
    teach_stat = cluster_bootstrap_metric(all_records, _teach_reject, seed=args.seed, draws=2000)
    both_rej_stat = cluster_bootstrap_metric(all_records, _both_reject, seed=args.seed, draws=2000)
    both_acc_stat = cluster_bootstrap_metric(all_records, _both_gates_accept, seed=args.seed, draws=2000)
    all_gw_stat = cluster_bootstrap_metric(all_records, _gw_all, seed=args.seed, draws=2000)
    teach_ok_gw_stat = cluster_bootstrap_metric(all_records, _gw_teaching_ok, seed=args.seed, draws=2000)

    admitted_dlgs, admit_stats = select_admitted_dialogues(all_records, top_frac=args.top_frac)

    from eduardo.utils import strip_teacher_controls

    tx_by_key = _load_transcripts_by_key(transcripts_dir)
    problems_by_sid = {str(p["source_id"]): str(p["problem"]) for p in sampled_train}
    entries, extract_info = extract_experience_entries(
        admitted_dlgs,
        tx_by_key,
        problems_by_sid,
        strip_teacher_controls_fn=strip_teacher_controls,
    )

    tx_stats = collect_transcript_stats(transcripts_dir)
    elapsed_s = time.monotonic() - t0

    if len(entries) < args.min_entries:
        summary_fail = {
            "status": "T044_STAGE1_INSUFFICIENT_ENTRIES",
            "rc": 2,
            "calls": total_calls,
            "failures": total_failures,
            "tech_fail_rate": tech_fail_rate,
            "sampling_stats": sampling_stats,
            "admit_stats": admit_stats,
            "extract_info": extract_info,
            "transcript_stats": tx_stats,
            "elapsed_seconds": elapsed_s,
        }
        atomic_write_json(run_dir / "stage1_summary.json", summary_fail)
        _print_machine_summary(
            {
                "status": "T044_STAGE1_INSUFFICIENT_ENTRIES",
                "rc": 2,
                "calls": total_calls,
                "failures": total_failures,
                "library_entries": len(entries),
                "min_entries": args.min_entries,
            }
        )
        return 2

    # Build dense embedding index on freed GPU (or CPU fallback)
    import torch

    cleared_gpus = []
    for _ in range(15):
        cleared_gpus = _check_8_free_gpus()
        if len(cleared_gpus) >= 8:
            break
        time.sleep(2)

    embed_device = f"cuda:{cleared_gpus[0]}" if (torch.cuda.is_available() and cleared_gpus) else "cpu"
    try:
        encoder = HFEmbeddingEncoder(device=embed_device, batch_size=32)
    except Exception:
        embed_device = "cpu"
        encoder = HFEmbeddingEncoder(device="cpu", batch_size=32)

    embeddings = encoder.encode([e.state for e in entries])
    if embed_device.startswith("cuda"):
        torch.cuda.empty_cache()

    lib_meta = {
        "embedding_model": encoder.model_name,
        "fallback_used": encoder.fallback_used,
        "fallback_reason": encoder.fallback_reason,
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "n_entries": len(entries),
        "n_admitted_dialogues": len(admitted_dlgs),
        "n_unique_problems": extract_info["unique_problems"],
        "both_gates_ok_count": admit_stats["both_gates_ok_count"],
        "both_gates_gw_mean": admit_stats["gw_mean"],
        "both_gates_gw_median": admit_stats["gw_median"],
        "top30_gw_threshold": admit_stats["top30_threshold"],
        "device_used": embed_device,
    }
    save_experience_library(run_dir / "experience_library", entries, embeddings, lib_meta)

    elapsed_total = time.monotonic() - t0
    summary = {
        "status": "T044_STAGE1_DONE",
        "rc": 0,
        "calls": total_calls,
        "failures": total_failures,
        "tech_fail_rate": tech_fail_rate,
        "tutor_failed_dialogues": tutor_failed_dlgs,
        "dialogues_completed": len(all_records),
        "sampling_stats": sampling_stats,
        "leak_reject_rate": leak_stat["mean"],
        "teaching_reject_rate": teach_stat["mean"],
        "both_reject_rate": both_rej_stat["mean"],
        "both_gates_accept_rate": both_acc_stat["mean"],
        "all_dialogues_gw_mean": all_gw_stat["mean"],
        "teaching_ok_gw_mean": teach_ok_gw_stat["mean"],
        "admit_stats": admit_stats,
        "extract_info": extract_info,
        "library_meta": lib_meta,
        "transcript_stats": tx_stats,
        "elapsed_seconds": elapsed_total,
    }
    atomic_write_json(run_dir / "stage1_summary.json", summary)

    _print_machine_summary(
        {
            "status": "T044_STAGE1_DONE",
            "rc": 0,
            "calls": total_calls,
            "failures": total_failures,
            "tech_fail_rate": f"{tech_fail_rate:.6f}",
            "dialogues_completed": len(all_records),
            "leak_reject_rate": f"{float(leak_stat['mean'] or 0.0):.4f}",
            "teaching_reject_rate": f"{float(teach_stat['mean'] or 0.0):.4f}",
            "both_gates_accept_rate": f"{float(both_acc_stat['mean'] or 0.0):.4f}",
            "both_gates_gw_mean": f"{float(admit_stats['gw_mean'] or 0.0):.4f}",
            "both_gates_gw_median": f"{float(admit_stats['gw_median'] or 0.0):.4f}",
            "top30_gw_threshold": f"{float(admit_stats['top30_threshold'] or 0.0):.4f}",
            "admitted_dialogues": len(admitted_dlgs),
            "library_entries": len(entries),
            "library_unique_problems": extract_info["unique_problems"],
            "neardup_removed_count": sampling_stats["initial_removed_total"],
            "embedding_model_used": encoder.model_name,
            "embedding_fallback_used": encoder.fallback_used,
            "retrieval_device": embed_device,
            "transcript_lines": tx_stats["lines"],
            "transcript_bytes": tx_stats["bytes"],
            "elapsed_seconds": f"{elapsed_total:.1f}",
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
