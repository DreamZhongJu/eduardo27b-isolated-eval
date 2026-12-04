"""T-042 Stage 1-0 Smoke runner (Pro 5000, 8 free GPUs required).

Flow (per T-042 Overview & Inbox #1):
  0. Check all 8 GPUs are idle (used_mib < 500, no compute processes; GPU 6 ignores util).
     If < 8 GPUs free, exit immediately with rc=3 (SMOKE_GPUS_NOT_FREE).
  1. Start 4 x TP=2 Qwen3.6-27B bf16 servers.
  2. Self-solve all 100 dev problems (enable_thinking=True, temp=0.6, top_p=0.95, <=4 tries,
     math-verify==0.8.0 vs source_answer). If verified < 95, stop with rc=2.
  3. On the same 4 x TP=2 servers, run 1A Schema extraction on 5 smoke problems.
  4. Restart into 1 x 27B TP=2 + 6 x Llama-3.1-8B DP=1, run 1B (PA-1/2/3) & 1C (S0/S1, 1 dlg/prob).
  5. Verify tech failure rate <= 1%, report wrap-up turn histogram & late_wrapup_after_turn8,
     and clean up all vLLM processes on exit.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.headroom_test.analysis import (
    _author_gw_all,
    _author_gw_teaching_ok,
    _gw_all,
    _gw_teaching_ok,
    cluster_bootstrap_metric,
)
from training.headroom_test.author_overlap import check_author_overlap
from training.headroom_test.headroom_runner import collect_transcript_stats, load_val_problems
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.routeA_reward.hybrid_grader import verify_hybrid_grader_sha256
from training.routeA_reward.stage2_dev_sim import (
    DEFAULT_BASE,
    EXPECTED_HYBRID_GRADER_SHA256,
    build_clean_env,
    pick_free_ports,
    resolve_local_model,
    select_free_gpus,
    snapshot_gpus,
    verify_model_dir,
    verify_packages,
    wait_for_health,
)
from training.schema_grounded.probe_runner import (
    DEFAULT_T038_RECORDS_JSONL,
    _run_probe_a_async,
    _run_probe_b_async,
    allocate_probe_gpus,
    evaluate_probe_a_decision,
    load_qualified_schemas,
    load_reference_solutions,
    load_t038_condition_records,
    summarize_probe_b_results,
)
from training.schema_grounded.self_solve_worker import (
    DEFAULT_SELFSOLVE_MAX_MODEL_LEN,
    DEFAULT_SELFSOLVE_MAX_TOKENS,
    load_dev_problems_for_selfsolve,
    load_preserved_selfsolve_seed,
    merge_self_solve_shards,
    run_4x_selfsolve_async,
)
from training.schema_grounded.shard_worker import (
    DEFAULT_REPLICA_PORTS,
    _cleanup_processes,
    _run_4x_async,
    atomic_write_json,
    merge_shard_outputs,
    select_4x_tp2_gpu_pairs,
    shard_items_deterministic,
)


def compute_c3_94_vs_100_comparison(
    t038_c3_records: list[dict[str, Any]],
    *,
    verified_source_ids: set[str],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Compare T-038 C3 G/W on verified subset (94) vs full dev (100) and excluded (6)."""
    recs_100 = list(t038_c3_records)
    recs_94 = [r for r in recs_100 if str(r.get("source_id")) in verified_source_ids]
    recs_6 = [r for r in recs_100 if str(r.get("source_id")) not in verified_source_ids]

    def _stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_records": len(rs),
            "n_problems": len({str(r.get("source_id")) for r in rs}),
            "self_all_gw": cluster_bootstrap_metric(rs, _gw_all, seed=seed, draws=draws),
            "self_teaching_ok_gw": cluster_bootstrap_metric(rs, _gw_teaching_ok, seed=seed, draws=draws),
            "author_all_g": cluster_bootstrap_metric(rs, _author_gw_all, seed=seed, draws=draws),
            "author_teaching_ok_g": cluster_bootstrap_metric(rs, _author_gw_teaching_ok, seed=seed, draws=draws),
        }

    s100 = _stats(recs_100)
    s94 = _stats(recs_94)
    s6 = _stats(recs_6)
    m100_self = s100["self_all_gw"]["mean"]
    m94_self = s94["self_all_gw"]["mean"]
    m100_auth = s100["author_all_g"]["mean"]
    m94_auth = s94["author_all_g"]["mean"]
    return {
        "all_100": s100,
        "verified_subset": s94,
        "excluded_subset": s6,
        "delta_verified_minus_100_self_all_gw": (
            (m94_self - m100_self) if (m94_self is not None and m100_self is not None) else None
        ),
        "delta_verified_minus_100_author_all_g": (
            (m94_auth - m100_auth) if (m94_auth is not None and m100_auth is not None) else None
        ),
    }


def _check_8_free_gpus() -> list[int]:
    first = snapshot_gpus()
    time.sleep(2)
    second = snapshot_gpus()
    return select_free_gpus(first, second)


def main() -> int:
    ap = argparse.ArgumentParser(description="T-042 Stage 1-0 Smoke runner.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--t038-records-jsonl", type=Path, default=DEFAULT_T038_RECORDS_JSONL)
    ap.add_argument("--seed-selfsolve-dir", type=Path, default=None)
    ap.add_argument("--skip-selfsolve-rerun", action="store_true")
    ap.add_argument("--selfsolve-max-tokens", type=int, default=DEFAULT_SELFSOLVE_MAX_TOKENS)
    ap.add_argument("--min-dev-verified", type=int, default=95)
    ap.add_argument("--smoke-problems", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check-gpus-only", action="store_true")
    ap.add_argument("--c3-compare-only", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)

    if args.c3_compare_only:
        if args.seed_selfsolve_dir is None:
            raise ValueError("--c3-compare-only requires --seed-selfsolve-dir")
        ref_sids = set(load_reference_solutions(args.seed_selfsolve_dir / "ref_solutions.jsonl").keys())
        c3_all = load_t038_condition_records(args.t038_records_jsonl, condition_id="C3")
        cmp_res = compute_c3_94_vs_100_comparison(c3_all, verified_source_ids=ref_sids, seed=args.seed, draws=10000)
        run_dir = args.run_dir.resolve()
        run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_write_json(run_dir / "c3_94_vs_100.json", cmp_res)
        print(f"c3_100_self_all_gw: {cmp_res['all_100']['self_all_gw']['mean']:.4f}")
        print(f"c3_94_self_all_gw: {cmp_res['verified_subset']['self_all_gw']['mean']:.4f}")
        print(f"c3_6_self_all_gw: {cmp_res['excluded_subset']['self_all_gw']['mean']:.4f}")
        print(f"c3_100_author_all_g: {cmp_res['all_100']['author_all_g']['mean']:.4f}")
        print(f"c3_94_author_all_g: {cmp_res['verified_subset']['author_all_g']['mean']:.4f}")
        print(f"c3_6_author_all_g: {cmp_res['excluded_subset']['author_all_g']['mean']:.4f}")
        return 0

    free_gpus = _check_8_free_gpus()
    if len(free_gpus) < 8:
        print("status: SMOKE_GPUS_NOT_FREE")
        print("rc: 3")
        print("calls: 0")
        print("failures: 1")
        print(f"free_gpus: {free_gpus}")
        return 3
    if args.check_gpus_only:
        print("status: GPUS_8_FREE_OK")
        print("rc: 0")
        print(f"free_gpus: {free_gpus}")
        return 0

    base = args.base.resolve()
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

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)

    from transformers import AutoTokenizer

    tok_27b = AutoTokenizer.from_pretrained(str(grader_model), trust_remote_code=False)

    procs: list[tuple[str, subprocess.Popen]] = []

    def _sig_handler(signum: int, frame: Any) -> None:
        _cleanup_processes(procs)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    t0 = time.monotonic()
    total_calls = 0
    total_failures = 0

    # ── Phase 1: 4 x TP=2 Qwen3.6-27B (Dev-100 Self-Solve + 5-problem 1A) ──
    gpu_pairs = select_4x_tp2_gpu_pairs(free_gpus)
    ports_4x = pick_free_ports(list(DEFAULT_REPLICA_PORTS))
    selfsolve_dir = run_dir / "selfsolve"
    selfsolve_shards = selfsolve_dir / "shards"
    selfsolve_shards.mkdir(mode=0o700, parents=True, exist_ok=True)
    extract_dir = run_dir / "smoke_1a"
    extract_shards = extract_dir / "shards"
    extract_shards.mkdir(mode=0o700, parents=True, exist_ok=True)

    dev_items = load_dev_problems_for_selfsolve(args.val_parquet, num_problems=100)
    preserved_raw: dict[str, str] = {}
    prior_records: dict[str, dict[str, Any]] = {}
    preserved_sha_before: str | None = None
    if args.seed_selfsolve_dir is not None:
        preserved_raw, prior_records, preserved_sha_before = load_preserved_selfsolve_seed(
            args.seed_selfsolve_dir
        )
    if args.skip_selfsolve_rerun:
        if len(preserved_raw) < args.min_dev_verified:
            raise RuntimeError(
                f"--skip-selfsolve-rerun: preserved={len(preserved_raw)} < min_dev_verified={args.min_dev_verified}"
            )
        pending_dev_items = []
    else:
        pending_dev_items = [it for it in dev_items if str(it["problem_id"]) not in preserved_raw]
    dev_buckets = shard_items_deterministic(pending_dev_items, num_shards=4)

    try:
        for idx, ((g0, g1), port) in enumerate(zip(gpu_pairs, ports_4x)):
            cmd = [
                sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(grader_model),
                "--served-model-name", "schema-27b",
                "--host", "127.0.0.1", "--port", str(port),
                "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
                "--max-model-len", str(DEFAULT_SELFSOLVE_MAX_MODEL_LEN), "--max-num-seqs", "128",
                "--tensor-parallel-size", "2",
                "--enable-chunked-prefill", "--enable-prefix-caching",
            ]
            log_f = (run_dir / f"vllm_4x_{idx}.log").open("ab")
            try:
                proc = subprocess.Popen(
                    cmd,
                    env=dict(env_base, CUDA_VISIBLE_DEVICES=f"{g0},{g1}"),
                    cwd=run_dir,
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                log_f.close()
            procs.append((f"4x_27b_{idx}", proc))
            if idx < len(gpu_pairs) - 1:
                time.sleep(5.0)

        for idx, (name, proc) in enumerate(procs):
            wait_for_health(f"http://127.0.0.1:{ports_4x[idx]}/health", proc, name, timeout_s=600)

        t_ss0 = time.monotonic()
        if pending_dev_items:
            asyncio.run(
                run_4x_selfsolve_async(
                    buckets=dev_buckets,
                    shard_dir=selfsolve_shards,
                    ports=ports_4x,
                    api_key=token,
                    model_name="schema-27b",
                    tokenizer=tok_27b,
                    prior_records=prior_records,
                    concurrency=16,
                    max_tokens=args.selfsolve_max_tokens,
                    max_model_len=DEFAULT_SELFSOLVE_MAX_MODEL_LEN,
                    max_wrong_attempts=4,
                    parallel_wave=True,
                )
            )
        ss_manifest = merge_self_solve_shards(
            [selfsolve_shards / f"selfsolve_shard_{i}.jsonl" for i in range(4)],
            ref_solutions_out=selfsolve_dir / "ref_solutions.jsonl",
            meta_records_out=selfsolve_dir / "self_solve_records.jsonl",
            manifest_out=selfsolve_dir / "self_solve_manifest.json",
            preserved_raw_by_id=preserved_raw,
            preserved_prior_records=prior_records,
            preserved_sha_before=preserved_sha_before,
            elapsed_s=time.monotonic() - t_ss0,
            num_replicas=4,
        )
        ss_ov = ss_manifest["overall"]
        ss_rerun = ss_manifest["rerun_summary"]
        ss_tp = ss_manifest["throughput"]
        total_calls += int(ss_rerun["total_calls"])
        total_failures += int(ss_rerun["tech_failed_calls"])

        if ss_ov["verified_count"] < args.min_dev_verified or ss_rerun["tech_fail_rate"] > 0.01:
            rc = 2
            status = (
                "SMOKE_TECH_FAIL_OVER_1PCT"
                if ss_rerun["tech_fail_rate"] > 0.01
                else "SMOKE_STOPPED_SELFSOLVE_LT_95"
            )
            print(f"status: {status}")
            print(f"rc: {rc}")
            print(f"calls: {total_calls}")
            print(f"failures: {total_failures}")
            print(f"dev_selfsolve_verified: {ss_ov['verified_count']}/{ss_ov['total']}")
            print(f"dev_selfsolve_pass1: {ss_ov['pass_at_1']:.4f}")
            print(f"dev_selfsolve_pass4: {ss_ov['pass_at_4']:.4f}")
            print(f"preserved_81_sha256_before: {ss_manifest['preserved_sha256_before']}")
            print(f"preserved_81_sha256_after: {ss_manifest['preserved_sha256_after']}")
            print(f"preserved_byte_exact: {ss_manifest['preserved_byte_exact']}")
            print(f"rerun_verified: {ss_rerun['verified_count']}/{ss_rerun['total']}")
            print(f"rerun_still_truncated: {ss_rerun['still_truncated_count']}")
            print(f"rerun_exhausted_4_wrong: {ss_rerun['exhausted_4_wrong_count']}")
            print(f"gen_tok_per_s_total: {ss_tp['gen_tok_per_s_total']:.2f}")
            print(f"gen_tok_per_s_per_replica: {ss_tp['gen_tok_per_s_per_replica']:.2f}")
            print(f"ref_solutions_sha256: {ss_manifest['ref_solutions_jsonl_sha256']}")
            return rc

        # Pick 5 deterministic smoke problems (intersected with verified ref_solutions)
        ref_solutions = load_reference_solutions(selfsolve_dir / "ref_solutions.jsonl")
        val_100, _ = load_val_problems(args.val_parquet, num_problems=100, seed=args.seed, verify_sha256=True)
        val_5_seed, _ = load_val_problems(args.val_parquet, num_problems=args.smoke_problems, seed=args.seed, verify_sha256=True)
        picked_smoke: list[dict[str, Any]] = [
            p for p in val_5_seed if str(p["source_id"]) in ref_solutions
        ]
        if len(picked_smoke) < args.smoke_problems:
            seen_ids = {str(p["source_id"]) for p in picked_smoke}
            for p in val_100:
                sid = str(p["source_id"])
                if sid not in seen_ids and sid in ref_solutions:
                    picked_smoke.append(p)
                    seen_ids.add(sid)
                    if len(picked_smoke) >= args.smoke_problems:
                        break
        smoke_ids = {str(p["source_id"]) for p in picked_smoke}

        extract_items = [
            {
                "problem_id": str(p["source_id"]),
                "split": "dev",
                "source_problem": str(p["problem"]),
                "ground_truth_solution": ref_solutions[str(p["source_id"])],
                "ground_truth_answer": str(p["answer"]),
            }
            for p in picked_smoke
        ]
        extract_buckets = shard_items_deterministic(extract_items, num_shards=4)
        t_1a0 = time.monotonic()
        asyncio.run(
            _run_4x_async(
                buckets=extract_buckets,
                shard_dir=extract_shards,
                ports=ports_4x,
                api_key=token,
                model_name="schema-27b",
                concurrency=8,
                max_tokens=2048,
                enable_thinking=False,
            )
        )
        m_1a = merge_shard_outputs(
            [extract_shards / f"shard_{i}.jsonl" for i in range(4)],
            qualified_jsonl_out=extract_dir / "qualified_schemas.jsonl",
            all_records_jsonl_out=extract_dir / "all_schema_records.jsonl",
            manifest_out=extract_dir / "schema_manifest.json",
            elapsed_s=time.monotonic() - t_1a0,
        )
        ov_1a = m_1a["overall"]
        total_calls += int(ov_1a["total_calls"])
        total_failures += int(ov_1a["tech_failed"])
    finally:
        _cleanup_processes(procs)
        procs.clear()

    if m_1a["qualified_records"] == 0 or (total_calls > 0 and total_failures / total_calls > 0.01):
        rc = 2
        status = "SMOKE_1A_FAILED"
        print(f"status: {status}")
        print(f"rc: {rc}")
        print(f"calls: {total_calls}")
        print(f"failures: {total_failures}")
        print(f"smoke_1a_qualified: {m_1a['qualified_records']}/{m_1a['total_records']}")
        return rc

    # ── Phase 2: 1 x 27B TP=2 + 6 x Llama-8B DP=1 (1B + 1C on 5 smoke problems) ──
    time.sleep(3)
    free_2 = _check_8_free_gpus()
    if len(free_2) < 8:
        raise RuntimeError(f"Expected 8 free GPUs after Phase 1 cleanup, got {free_2}")
    layout = allocate_probe_gpus(free_2, mode="smoke_pipeline")
    atomic_write_json(run_dir / "probe_gpu_layout.json", layout)
    ports_p = pick_free_ports([19401 + i for i in range(1 + len(layout["student_gpus"]))])
    judge_port, student_ports = ports_p[0], ports_p[1:]

    overlap_res = check_author_overlap(
        dev_val_parquet=args.val_parquet,
        author_val_parquet=base / "data" / "author_prepared" / "val.parquet",
        author_train_parquet=base / "data" / "author_prepared" / "train.parquet",
        load_hf_train=True,
        lookup_out=run_dir / "author_transfer_lookup.json",
    )
    author_lookup = json.loads((run_dir / "author_transfer_lookup.json").read_text(encoding="utf-8"))

    schemas = load_qualified_schemas(extract_dir / "qualified_schemas.jsonl")
    qualified_probs = [p for p in picked_smoke if str(p["source_id"]) in schemas]
    qualified_ids = {str(p["source_id"]) for p in qualified_probs}
    t038_c3 = load_t038_condition_records(
        args.t038_records_jsonl, condition_id="C3", allowed_source_ids=qualified_ids
    )
    t038_c8 = load_t038_condition_records(
        args.t038_records_jsonl, condition_id="C8", allowed_source_ids=qualified_ids
    )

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
        log_j = (run_dir / "vllm_probe_judge_27b.log").open("ab")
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
            log_s = (run_dir / f"vllm_probe_student_{i}.log").open("ab")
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

        judge_url = f"http://127.0.0.1:{judge_port}/v1"
        student_urls = [f"http://127.0.0.1:{p}/v1" for p in student_ports]

        pa_by_cond = asyncio.run(
            _run_probe_a_async(
                problems=qualified_probs,
                schemas=schemas,
                ref_solutions=ref_solutions,
                author_lookup=author_lookup,
                student_urls=student_urls,
                judge_url=judge_url,
                api_key=token,
                ckpt_path=run_dir / "smoke_1b_records.jsonl",
            )
        )
        pa_calls = 0
        for rs in pa_by_cond.values():
            for r in rs:
                c = int(r.get("student_calls", 0))
                pa_calls += c
                total_calls += c
                total_failures += int(r.get("student_failed", 0)) + int(r.get("grader_tech_failed", 0))

        pa_summary = evaluate_probe_a_decision(
            pa_by_cond,
            t038_c3_records=t038_c3,
            qualified_source_ids=qualified_ids,
            total_dev_problems=len(picked_smoke),
            seed=args.seed,
            draws=10000,
        )
        atomic_write_json(run_dir / "smoke_1b_summary.json", pa_summary)

        pb_by_cond = asyncio.run(
            _run_probe_b_async(
                problems=qualified_probs,
                schemas=schemas,
                author_lookup=author_lookup,
                student_urls=student_urls,
                judge_url=judge_url,
                api_key=token,
                ckpt_path=run_dir / "smoke_1c_records.jsonl",
                transcripts_dir=run_dir / "transcripts",
                tokenizer=tok_27b,
                dialogues_per_problem=1,
            )
        )
        pb_dlgs = 0
        for rs in pb_by_cond.values():
            for r in rs:
                pb_dlgs += 1
                total_calls += (
                    int(r.get("teacher_turns", 0))
                    + int(r.get("student_turns", 0))
                    + 3
                    + int(r.get("followup_total_votes", 0))
                    + 32
                )
                if r.get("tutor_failed"):
                    total_failures += 1
                if r.get("student_interaction_failed"):
                    total_failures += 1
                total_failures += int(r.get("posttest_student_failed", 0))
                total_failures += int(r.get("grader_tech_failed", 0))
                total_failures += int(r.get("followup_vote_failures", 0))

        pb_summary = summarize_probe_b_results(
            pb_by_cond,
            t038_c3_records=t038_c3,
            t038_c8_records=t038_c8,
            seed=args.seed,
            draws=10000,
        )
        tx_stats = collect_transcript_stats(run_dir / "transcripts")
        pb_summary["transcript_stats"] = tx_stats
        atomic_write_json(run_dir / "smoke_1c_summary.json", pb_summary)
    finally:
        _cleanup_processes(procs)
        procs.clear()

    c3_all_100 = load_t038_condition_records(args.t038_records_jsonl, condition_id="C3")
    c3_cmp = compute_c3_94_vs_100_comparison(
        c3_all_100, verified_source_ids=set(ref_solutions.keys()), seed=args.seed, draws=10000
    )
    atomic_write_json(run_dir / "c3_94_vs_100.json", c3_cmp)

    elapsed_s = time.monotonic() - t0
    fail_rate = (total_failures / total_calls) if total_calls > 0 else 0.0
    rc = 2 if fail_rate > 0.01 else 0
    status = "T042_SMOKE_DONE" if rc == 0 else "SMOKE_TECH_FAIL_OVER_1PCT"

    s0_sum = pb_summary["conditions"]["S0"]
    s1_sum = pb_summary["conditions"]["S1"]
    ov_1a = m_1a["overall"]
    smoke_summary = {
        "status": status,
        "rc": rc,
        "elapsed_s": elapsed_s,
        "total_calls": total_calls,
        "total_failures": total_failures,
        "tech_fail_rate": fail_rate,
        "smoke_source_ids": sorted(smoke_ids),
        "selfsolve_manifest": ss_manifest,
        "c3_94_vs_100": c3_cmp,
        "smoke_1a_manifest": m_1a,
        "smoke_1b_summary": pa_summary,
        "smoke_1c_summary": pb_summary,
    }
    atomic_write_json(run_dir / "smoke_summary.json", smoke_summary)

    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"dev_selfsolve_verified: {ss_ov['verified_count']}/{ss_ov['total']}")
    print(f"dev_selfsolve_pass1: {ss_ov['pass_at_1']:.4f}")
    print(f"dev_selfsolve_pass4: {ss_ov['pass_at_4']:.4f}")
    print(f"preserved_sha256_before: {ss_manifest['preserved_sha256_before']}")
    print(f"preserved_sha256_after: {ss_manifest['preserved_sha256_after']}")
    print(f"preserved_byte_exact: {ss_manifest['preserved_byte_exact']}")
    print(f"ref_solutions_sha256: {ss_manifest['ref_solutions_jsonl_sha256']}")
    print(f"c3_100_self_all_gw: {c3_cmp['all_100']['self_all_gw']['mean']:.4f}")
    print(f"c3_94_self_all_gw: {c3_cmp['verified_subset']['self_all_gw']['mean']:.4f}")
    print(f"c3_6_self_all_gw: {c3_cmp['excluded_subset']['self_all_gw']['mean']:.4f}")
    print(f"c3_100_author_all_g: {c3_cmp['all_100']['author_all_g']['mean']:.4f}")
    print(f"c3_94_author_all_g: {c3_cmp['verified_subset']['author_all_g']['mean']:.4f}")
    print(f"c3_6_author_all_g: {c3_cmp['excluded_subset']['author_all_g']['mean']:.4f}")
    print(f"smoke_1a_qualified: {m_1a['qualified_records']}/{m_1a['total_records']}")
    print(f"smoke_1a_g1_final: {ov_1a['g1_final_rate']:.4f}")
    print(f"smoke_1a_g2_final: {ov_1a['g2_final_rate']:.4f}")
    print(f"smoke_1a_g3_final: {ov_1a['g3_final_rate']:.4f}")
    print(f"smoke_1b_calls: {pa_calls}")
    print(f"smoke_1c_dialogues: {pb_dlgs}")
    print(f"s0_hit10_rate: {s0_sum['hit_10_turns_rate']['mean']}")
    print(f"s1_hit10_rate: {s1_sum['hit_10_turns_rate']['mean']}")
    print(f"s0_wrapup_rate: {s0_sum['wrapup_triggered_rate']['mean']}")
    print(f"s1_wrapup_rate: {s1_sum['wrapup_triggered_rate']['mean']}")
    print(f"s0_wrapup_turn_hist: {json.dumps(s0_sum['wrapup_turn_hist'])}")
    print(f"s1_wrapup_turn_hist: {json.dumps(s1_sum['wrapup_turn_hist'])}")
    print(f"s0_late_wrapup_gt8: {s0_sum['late_wrapup_after_turn8_count']}")
    print(f"s1_late_wrapup_gt8: {s1_sum['late_wrapup_after_turn8_count']}")
    print(f"transcript_files: {tx_stats['files']}")
    print(f"transcript_lines: {tx_stats['lines']}")
    print(f"transcript_bytes: {tx_stats['bytes']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
