"""4 x TP=2 Qwen3.6-27B bf16 self-solve reference solution generator for T-042.

Specs (per T-042 Overview & Inbox #1):
  - Input to LLM is strictly {'source_problem'} ONLY (no answer, no variants).
  - Model: Qwen3.6-27B bf16, enable_thinking=True, temperature=0.6, top_p=0.95.
  - Up to 4 attempts per problem in sampling order; take the FIRST attempt whose
    visible \\boxed{} final answer verifies against source_answer via math-verify==0.8.0.
  - Truncated replies or visible replies missing \\boxed{} count as unverified.
  - Store ONLY stripped visible solution (no <think> block) on Pro 5000.
  - Manifest & logs contain ONLY IDs, numeric counts, pass@1/pass@4, token stats,
    and SHA-256 (ZERO problem/solution/answer text).
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.routeA_reward.stage2_dev_sim import (
    DEFAULT_BASE,
    build_clean_env,
    pick_free_ports,
    resolve_local_model,
    select_free_gpus,
    snapshot_gpus,
    verify_model_dir,
    verify_packages,
    wait_for_health,
)
from training.routeA_train.prepare_parquet import (
    DEFAULT_T023_JSONL,
    EXPECTED_T023_JSONL_SHA256,
    is_ceiling_group,
    sha256_file as _sha256,
)
from training.schema_grounded.schema_validator import (
    build_selfsolve_messages,
    extract_boxed_answer,
    extract_visible_solution,
    validate_g2_math_equivalence,
    validate_selfsolve_input_row,
)
from training.schema_grounded.shard_worker import (
    DEFAULT_REPLICA_PORTS,
    _cleanup_processes,
    append_jsonl_line,
    atomic_write_json,
    atomic_write_jsonl,
    load_shard_checkpoint,
    select_4x_tp2_gpu_pairs,
    sha256_file,
    shard_items_deterministic,
)

SELFSOLVE_SOURCE_TAG = "qwen27b_selfsolve"


def _percentile(sorted_vals: Sequence[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def load_dev_problems_for_selfsolve(
    val_parquet: Path,
    *,
    num_problems: int = 100,
) -> list[dict[str, Any]]:
    """Load T-038/T-026 dev source problems (problem_id, split='dev', source_problem, source_answer)."""
    from training.headroom_test.headroom_runner import load_val_problems

    rows, _ = load_val_problems(val_parquet, num_problems=num_problems, seed=42, verify_sha256=True)
    out: list[dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "problem_id": str(r["source_id"]),
                "split": "dev",
                "source_problem": str(r["problem"]),
                "source_answer": str(r["answer"]),
            }
        )
    out.sort(key=lambda x: x["problem_id"])
    return out


def load_t023_pool_for_selfsolve(
    t023_jsonl: Path,
    *,
    splits: Sequence[str] = ("train", "excluded_ceiling_105"),
    expected_sha256: Optional[str] = EXPECTED_T023_JSONL_SHA256,
    max_problems: int = 0,
) -> list[dict[str, Any]]:
    """Load T-023 source problems for requested splits (dev / train / excluded_ceiling_105)."""
    if expected_sha256 and _sha256(t023_jsonl) != expected_sha256:
        raise ValueError(f"T-023 JSONL sha256 mismatch: {t023_jsonl}")
    wanted = {s.strip() for s in splits if s.strip()}
    out: list[dict[str, Any]] = []
    with t023_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            raw_split = str(row.get("split") or "")
            if raw_split == "dev":
                sp = "dev"
            elif raw_split == "train":
                sp = "excluded_ceiling_105" if is_ceiling_group(row.get("variants", [])) else "train"
            else:
                sp = raw_split
            if wanted and sp not in wanted:
                continue
            out.append(
                {
                    "problem_id": str(row["source_id"]),
                    "split": sp,
                    "source_problem": str(row["source_problem"]),
                    "source_answer": str(row["source_answer"]),
                }
            )
    out.sort(key=lambda x: x["problem_id"])
    if max_problems > 0:
        out = out[:max_problems]
    return out


def make_selfsolve_openai_call_fn(
    client: Any,
    model: str,
    *,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_tokens: int = 8192,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Callable[[list[dict[str, str]]], Awaitable[tuple[Optional[str], Optional[str], int, int]]]:
    """Build async Qwen3.6-27B bf16 thinking call returning (content, finish_reason, p_tok, c_tok)."""
    from eduardo.utils import call_openai_with_retries

    async def _call(msgs: list[dict[str, str]]) -> tuple[Optional[str], Optional[str], int, int]:
        async def _once() -> tuple[Optional[str], Optional[str], int, int]:
            resp = await client.chat.completions.create(
                model=model,
                messages=msgs,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            )
            ch = resp.choices[0]
            txt = ch.message.content or ""
            fin = getattr(ch, "finish_reason", None)
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            return txt, fin, p_tok, c_tok

        return await call_openai_with_retries(
            _once,
            label="selfsolve_27b",
            num_retries=3,
            backoff_base=2.0,
            backoff_cap=30.0,
            jitter=True,
            use_fallback=False,
            semaphore=semaphore,
        )

    return _call


async def self_solve_one_problem(
    item: Mapping[str, Any],
    *,
    call_llm_fn: Callable[[list[dict[str, str]]], Awaitable[tuple[Optional[str], Optional[str], int, int]]],
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    count_tokens_fn: Optional[Callable[[str], int]] = None,
    max_attempts: int = 4,
) -> dict[str, Any]:
    """Sample up to 4 solutions in order; take the FIRST verified against source_answer.

    Strictly passes ONLY {'source_problem'} to build_selfsolve_messages.
    """
    problem_id = str(item["problem_id"])
    split = str(item.get("split") or "unknown")
    source_answer = str(item["source_answer"])
    selfsolve_input = {"source_problem": item["source_problem"]}
    source_problem = validate_selfsolve_input_row(selfsolve_input)
    msgs = build_selfsolve_messages(selfsolve_input)

    verified = False
    verified_attempt: Optional[int] = None
    visible_solution: Optional[str] = None
    visible_tokens = 0
    total_prompt_tok = 0
    total_completion_tok = 0
    calls_used = 0
    truncated_calls = 0
    no_boxed_calls = 0
    mismatch_calls = 0
    tech_failed_calls = 0

    for attempt in range(1, max_attempts + 1):
        try:
            raw_content, finish_reason, p_tok, c_tok = await call_llm_fn(msgs)
            calls_used += 1
            total_prompt_tok += int(p_tok)
            total_completion_tok += int(c_tok)
        except Exception:
            calls_used += 1
            tech_failed_calls += 1
            continue

        vis, is_trunc = extract_visible_solution(
            raw_content, finish_reason=finish_reason, assume_thinking=True
        )
        if is_trunc or not vis:
            truncated_calls += 1
            continue

        pred_boxed = extract_boxed_answer(vis)
        if not pred_boxed:
            no_boxed_calls += 1
            continue

        g2_ok, _ = validate_g2_math_equivalence(
            pred_boxed, source_answer, verify_fn=verify_fn
        )
        if not g2_ok:
            mismatch_calls += 1
            continue

        verified = True
        verified_attempt = attempt
        visible_solution = vis
        if count_tokens_fn is not None:
            visible_tokens = int(count_tokens_fn(vis))
        else:
            visible_tokens = max(1, len(vis.split()))
        break

    record: dict[str, Any] = {
        "problem_id": problem_id,
        "split": split,
        "source": SELFSOLVE_SOURCE_TAG,
        "verified": verified,
        "verified_attempt": verified_attempt,
        "pass_at_1": bool(verified and verified_attempt == 1),
        "pass_at_4": bool(verified),
        "attempts_used": calls_used,
        "truncated_calls": truncated_calls,
        "no_boxed_calls": no_boxed_calls,
        "mismatch_calls": mismatch_calls,
        "tech_failed_calls": tech_failed_calls,
        "tech_failed": bool(not verified and tech_failed_calls == calls_used and calls_used > 0),
        "visible_tokens": visible_tokens,
        "visible_chars": len(visible_solution) if visible_solution else 0,
        "prompt_tokens": total_prompt_tok,
        "completion_tokens": total_completion_tok,
    }
    if verified and visible_solution is not None:
        record["_solution_payload"] = {
            "problem_id": problem_id,
            "split": split,
            "source": SELFSOLVE_SOURCE_TAG,
            "verified_attempt": verified_attempt,
            "visible_tokens": visible_tokens,
            "source_problem": source_problem,
            "ground_truth_solution": visible_solution,
            "ground_truth_answer": source_answer,
        }
    return record


async def process_selfsolve_shard_items(
    items: Sequence[Mapping[str, Any]],
    *,
    shard_path: Path,
    call_llm_fn: Callable[[list[dict[str, str]]], Awaitable[tuple[Optional[str], Optional[str], int, int]]],
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    count_tokens_fn: Optional[Callable[[str], int]] = None,
    concurrency: int = 16,
    max_attempts: int = 4,
) -> list[dict[str, Any]]:
    """Run one self-solve shard with atomic JSONL checkpointing and resume."""
    existing = load_shard_checkpoint(shard_path)
    pending: list[Mapping[str, Any]] = []
    for it in items:
        pid = str(it["problem_id"])
        prev = existing.get(pid)
        if prev is not None and (prev.get("verified") or not prev.get("tech_failed")):
            if prev.get("verified") or int(prev.get("attempts_used", 0)) >= max_attempts:
                continue
        pending.append(it)

    sem = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()

    async def _run_one(it: Mapping[str, Any]) -> None:
        async with sem:
            rec = await self_solve_one_problem(
                it,
                call_llm_fn=call_llm_fn,
                verify_fn=verify_fn,
                count_tokens_fn=count_tokens_fn,
                max_attempts=max_attempts,
            )
        async with lock:
            append_jsonl_line(shard_path, rec)
            existing[str(rec["problem_id"])] = rec

    if pending:
        await asyncio.gather(*[_run_one(it) for it in pending])

    ordered_ids = [str(it["problem_id"]) for it in items]
    return [existing[pid] for pid in ordered_ids if pid in existing]


def _summarize_selfsolve_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "total": 0,
            "verified_count": 0,
            "failed_count": 0,
            "pass_at_1": 0.0,
            "pass_at_4": 0.0,
            "attempt_hist": {},
            "total_calls": 0,
            "truncated_calls": 0,
            "no_boxed_calls": 0,
            "mismatch_calls": 0,
            "tech_failed_calls": 0,
            "tech_fail_rate": 0.0,
            "visible_tokens_stats": {"count": 0, "mean": 0.0, "min": 0, "p50": 0.0, "p90": 0.0, "max": 0},
            "failed_ids": [],
        }

    verified_recs = [r for r in records if r.get("verified")]
    pass1 = sum(1 for r in records if r.get("pass_at_1"))
    attempt_hist = Counter(str(int(r["verified_attempt"])) for r in verified_recs if r.get("verified_attempt") is not None)
    total_calls = sum(int(r.get("attempts_used", 0)) for r in records)
    trunc = sum(int(r.get("truncated_calls", 0)) for r in records)
    no_box = sum(int(r.get("no_boxed_calls", 0)) for r in records)
    mismatch = sum(int(r.get("mismatch_calls", 0)) for r in records)
    tech_fail = sum(int(r.get("tech_failed_calls", 0)) for r in records)
    vis_toks = sorted(int(r.get("visible_tokens", 0)) for r in verified_recs)
    failed_ids = [str(r["problem_id"]) for r in records if not r.get("verified")]
    return {
        "total": n,
        "verified_count": len(verified_recs),
        "failed_count": len(failed_ids),
        "pass_at_1": pass1 / n,
        "pass_at_4": len(verified_recs) / n,
        "attempt_hist": dict(sorted(attempt_hist.items())),
        "total_calls": total_calls,
        "truncated_calls": trunc,
        "no_boxed_calls": no_box,
        "mismatch_calls": mismatch,
        "tech_failed_calls": tech_fail,
        "tech_fail_rate": (tech_fail / total_calls) if total_calls > 0 else 0.0,
        "visible_tokens_stats": {
            "count": len(vis_toks),
            "mean": (sum(vis_toks) / len(vis_toks)) if vis_toks else 0.0,
            "min": vis_toks[0] if vis_toks else 0,
            "p50": _percentile(vis_toks, 0.50),
            "p90": _percentile(vis_toks, 0.90),
            "max": vis_toks[-1] if vis_toks else 0,
        },
        "failed_ids": failed_ids,
    }


def merge_self_solve_shards(
    shard_paths: Sequence[Path],
    *,
    ref_solutions_out: Path,
    meta_records_out: Path,
    manifest_out: Path,
    elapsed_s: Optional[float] = None,
) -> dict[str, Any]:
    """Deterministically merge self-solve shards into ref_solutions.jsonl + privacy-safe manifest."""
    merged: dict[str, dict[str, Any]] = {}
    for sp in shard_paths:
        if not sp.is_file():
            continue
        with sp.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                merged[str(rec["problem_id"])] = rec

    ordered_ids = sorted(merged.keys())
    ref_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    by_split: dict[str, list[dict[str, Any]]] = {}

    for pid in ordered_ids:
        rec = dict(merged[pid])
        payload = rec.pop("_solution_payload", None)
        if rec.get("verified") and isinstance(payload, dict):
            ref_rows.append(payload)
        meta_rows.append(rec)
        by_split.setdefault(str(rec.get("split") or "unknown"), []).append(rec)

    atomic_write_jsonl(ref_solutions_out, ref_rows)
    atomic_write_jsonl(meta_records_out, meta_rows)

    overall = _summarize_selfsolve_records(meta_rows)
    manifest = {
        "source": SELFSOLVE_SOURCE_TAG,
        "total_problems": len(meta_rows),
        "verified_problems": len(ref_rows),
        "ref_solutions_jsonl": str(ref_solutions_out),
        "ref_solutions_jsonl_sha256": sha256_file(ref_solutions_out),
        "meta_records_jsonl": str(meta_records_out),
        "meta_records_jsonl_sha256": sha256_file(meta_records_out),
        "overall": overall,
        "by_split": {sp: _summarize_selfsolve_records(rs) for sp, rs in sorted(by_split.items())},
        "elapsed_s": elapsed_s,
    }
    atomic_write_json(manifest_out, manifest)
    return manifest


async def run_4x_selfsolve_async(
    *,
    buckets: list[list[dict[str, Any]]],
    shard_dir: Path,
    ports: Sequence[int],
    api_key: str,
    model_name: str,
    tokenizer: Any = None,
    concurrency: int = 16,
    max_tokens: int = 8192,
    max_attempts: int = 4,
) -> None:
    import openai

    clients = [
        openai.AsyncClient(
            api_key=api_key,
            base_url=f"http://127.0.0.1:{port}/v1",
            timeout=300.0,
            max_retries=0,
        )
        for port in ports
    ]
    count_fn = (lambda txt: len(tokenizer.encode(txt, add_special_tokens=False))) if tokenizer is not None else None
    try:
        tasks = []
        for idx, (bucket, client) in enumerate(zip(buckets, clients)):
            call_fn = make_selfsolve_openai_call_fn(
                client,
                model_name,
                temperature=0.6,
                top_p=0.95,
                max_tokens=max_tokens,
            )
            tasks.append(
                process_selfsolve_shard_items(
                    bucket,
                    shard_path=shard_dir / f"selfsolve_shard_{idx}.jsonl",
                    call_llm_fn=call_fn,
                    count_tokens_fn=count_fn,
                    concurrency=concurrency,
                    max_attempts=max_attempts,
                )
            )
        await asyncio.gather(*tasks)
    finally:
        await asyncio.gather(*[c.close() for c in clients], return_exceptions=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="T-042 4x TP=2 Qwen3.6-27B bf16 self-solve generator.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--source-mode", choices=("dev_parquet", "t023_jsonl"), default="dev_parquet")
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--t023-jsonl", type=Path, default=DEFAULT_T023_JSONL)
    ap.add_argument("--splits", type=str, default="train,excluded_ceiling_105")
    ap.add_argument("--num-problems", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--stagger-seconds", type=float, default=5.0)
    ap.add_argument("--min-dev-verified", type=int, default=95)
    ap.add_argument("--require-8-free", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    pkgs = verify_packages()
    if pkgs.get("math-verify") != "0.8.0" or pkgs.get("latex2sympy2-extended") != "1.10.2":
        raise RuntimeError(f"Frozen grader package mismatch: {pkgs}")

    grader_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    verify_model_dir("judge_27b", grader_model)

    first = snapshot_gpus()
    time.sleep(2)
    second = snapshot_gpus()
    free_gpus = select_free_gpus(first, second)
    if args.require_8_free and len(free_gpus) < 8:
        print(f"status: SELFSOLVE_GPUS_NOT_FREE")
        print(f"rc: 3")
        print(f"calls: 0")
        print(f"failures: 1")
        print(f"free_gpus: {free_gpus}")
        return 3
    gpu_pairs = select_4x_tp2_gpu_pairs(free_gpus)

    if args.source_mode == "dev_parquet":
        items = load_dev_problems_for_selfsolve(args.val_parquet, num_problems=args.num_problems)
    else:
        items = load_t023_pool_for_selfsolve(
            args.t023_jsonl,
            splits=[s.strip() for s in args.splits.split(",") if s.strip()],
            max_problems=args.num_problems if args.num_problems > 0 else 0,
        )

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(grader_model), trust_remote_code=False)
    buckets = shard_items_deterministic(items, num_shards=4)

    run_dir = args.run_dir.resolve()
    shard_dir = run_dir / "selfsolve_shards"
    shard_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    ports = pick_free_ports(list(DEFAULT_REPLICA_PORTS))
    token = secrets.token_urlsafe(32)
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)

    procs: list[tuple[str, subprocess.Popen]] = []

    def _sig_handler(signum: int, frame: Any) -> None:
        _cleanup_processes(procs)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    t0 = time.monotonic()
    try:
        for idx, ((g0, g1), port) in enumerate(zip(gpu_pairs, ports)):
            cmd = [
                sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(grader_model),
                "--served-model-name", "schema-27b",
                "--host", "127.0.0.1",
                "--port", str(port),
                "--dtype", "bfloat16",
                "--gpu-memory-utilization", "0.9",
                "--max-model-len", "32768",
                "--max-num-seqs", "128",
                "--tensor-parallel-size", "2",
                "--enable-chunked-prefill",
                "--enable-prefix-caching",
            ]
            log_f = (run_dir / f"vllm_selfsolve_{idx}.log").open("ab")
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
            procs.append((f"selfsolve_{idx}", proc))
            if idx < len(gpu_pairs) - 1 and args.stagger_seconds > 0:
                time.sleep(args.stagger_seconds)

        for idx, (name, proc) in enumerate(procs):
            wait_for_health(f"http://127.0.0.1:{ports[idx]}/health", proc, name, timeout_s=600)

        asyncio.run(
            run_4x_selfsolve_async(
                buckets=buckets,
                shard_dir=shard_dir,
                ports=ports,
                api_key=token,
                model_name="schema-27b",
                tokenizer=tok,
                concurrency=args.concurrency,
                max_tokens=args.max_tokens,
                max_attempts=args.max_attempts,
            )
        )
    finally:
        _cleanup_processes(procs)

    elapsed_s = time.monotonic() - t0
    shard_paths = [shard_dir / f"selfsolve_shard_{i}.jsonl" for i in range(4)]
    manifest = merge_self_solve_shards(
        shard_paths,
        ref_solutions_out=run_dir / "ref_solutions.jsonl",
        meta_records_out=run_dir / "self_solve_records.jsonl",
        manifest_out=run_dir / "self_solve_manifest.json",
        elapsed_s=elapsed_s,
    )
    ov = manifest["overall"]
    dev_ok = True
    if "dev" in manifest["by_split"] and manifest["by_split"]["dev"]["verified_count"] < args.min_dev_verified:
        dev_ok = False
    rc = 2 if (not dev_ok or ov["tech_fail_rate"] > 0.01) else 0
    status = "SELFSOLVE_DONE" if rc == 0 else (
        "SELFSOLVE_TECH_FAIL_OVER_1PCT" if ov["tech_fail_rate"] > 0.01 else "SELFSOLVE_DEV_LT_THRESHOLD"
    )
    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {ov['total_calls']}")
    print(f"failures: {ov['tech_failed_calls']}")
    print(f"verified: {ov['verified_count']}/{ov['total']}")
    print(f"pass_at_1: {ov['pass_at_1']:.4f}")
    print(f"pass_at_4: {ov['pass_at_4']:.4f}")
    print(f"ref_solutions_sha256: {manifest['ref_solutions_jsonl_sha256']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
