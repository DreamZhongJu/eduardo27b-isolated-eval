"""4 x TP=2 Qwen3.6-27B bf16 self-solve reference solution generator for T-042.

Specs (per T-042 Overview & Inbox #1/#2):
  - Input to LLM is strictly {'source_problem'} ONLY (no answer, no variants).
  - Model: Qwen3.6-27B bf16, enable_thinking=True, temperature=0.6, top_p=0.95,
    output cap up to 30,000 (clamped so prompt + max_tokens <= max_model_len=32,768).
  - Up to 4 answered attempts per problem: truncated outputs do NOT consume an
    attempt; complete non-truncated wrong outputs DO consume an attempt.
  - In parallel-wave rerun mode, fires (4 - prior_wrong_attempts) concurrent samples
    per problem in one wave (0 calls if prior_wrong_attempts >= 4), selects the FIRST
    verified sample in sampling order, and does not resample 30k truncations.
  - Preserves any previously verified ref_solutions.jsonl lines byte-for-byte.
  - Manifest & logs contain ONLY IDs, numeric counts, pass@1/pass@4, token/throughput
    stats, per-problem {verified_max_tokens, wrong_attempts, truncated_calls}, and
    SHA-256 (ZERO problem/solution/answer text).
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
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
    load_shard_checkpoint,
    select_4x_tp2_gpu_pairs,
    sha256_file,
    shard_items_deterministic,
)

SELFSOLVE_SOURCE_TAG = "qwen27b_selfsolve"
DEFAULT_SELFSOLVE_MAX_TOKENS = 30000
DEFAULT_SELFSOLVE_MAX_MODEL_LEN = 32768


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


def compute_safe_max_tokens(
    msgs: Sequence[Mapping[str, str]],
    *,
    tokenizer: Any = None,
    requested_max_tokens: int = DEFAULT_SELFSOLVE_MAX_TOKENS,
    max_model_len: int = DEFAULT_SELFSOLVE_MAX_MODEL_LEN,
    reserve_tokens: int = 64,
) -> int:
    """Clamp requested max_tokens so prompt + output fits within max_model_len."""
    prompt_len = 0
    if tokenizer is not None:
        try:
            ids = tokenizer.apply_chat_template(
                list(msgs), tokenize=True, add_generation_prompt=True
            )
            prompt_len = len(ids)
        except Exception:
            prompt_len = sum(
                len(tokenizer.encode(str(m.get("content") or ""), add_special_tokens=False)) + 16
                for m in msgs
            )
    else:
        prompt_len = sum(max(1, len(str(m.get("content") or "")) // 2) + 32 for m in msgs)
    avail = max(256, int(max_model_len) - int(prompt_len) - int(reserve_tokens))
    return min(int(requested_max_tokens), avail)


def sha256_raw_lines(lines: Sequence[str]) -> str:
    h = hashlib.sha256()
    for ln in lines:
        h.update(ln.rstrip("\r\n").encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_preserved_selfsolve_seed(
    seed_dir: Path,
) -> tuple[dict[str, str], dict[str, dict[str, Any]], str]:
    """Load prior verified raw ref_solutions lines & meta records from a prior selfsolve dir."""
    ref_path = seed_dir / "ref_solutions.jsonl"
    rec_path = seed_dir / "self_solve_records.jsonl"
    if not ref_path.is_file():
        raise FileNotFoundError(f"Seed ref_solutions.jsonl not found: {ref_path}")

    preserved_raw_by_id: dict[str, str] = {}
    with ref_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.rstrip("\r\n")
            if not stripped.strip():
                continue
            obj = json.loads(stripped)
            pid = str(obj["problem_id"])
            preserved_raw_by_id[pid] = stripped

    ordered_raw = [preserved_raw_by_id[pid] for pid in sorted(preserved_raw_by_id.keys())]
    preserved_sha_before = sha256_raw_lines(ordered_raw)

    prior_records: dict[str, dict[str, Any]] = {}
    if rec_path.is_file():
        with rec_path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                prior_records[str(rec["problem_id"])] = rec

    return preserved_raw_by_id, prior_records, preserved_sha_before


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
    tokenizer: Any = None,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_tokens: int = DEFAULT_SELFSOLVE_MAX_TOKENS,
    max_model_len: int = DEFAULT_SELFSOLVE_MAX_MODEL_LEN,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Callable[[list[dict[str, str]]], Awaitable[tuple[Optional[str], Optional[str], int, int]]]:
    """Build async Qwen3.6-27B bf16 thinking call returning (content, finish_reason, p_tok, c_tok)."""
    from eduardo.utils import call_openai_with_retries

    async def _call(msgs: list[dict[str, str]]) -> tuple[Optional[str], Optional[str], int, int]:
        safe_max = compute_safe_max_tokens(
            msgs,
            tokenizer=tokenizer,
            requested_max_tokens=max_tokens,
            max_model_len=max_model_len,
        )

        async def _once() -> tuple[Optional[str], Optional[str], int, int]:
            resp = await client.chat.completions.create(
                model=model,
                messages=msgs,
                temperature=temperature,
                top_p=top_p,
                max_tokens=safe_max,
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
    max_wrong_attempts: int = 4,
    prior_wrong_attempts: int = 0,
    prior_truncated_calls: int = 0,
    max_tokens_cap: int = DEFAULT_SELFSOLVE_MAX_TOKENS,
    parallel_wave: bool = False,
    max_truncations_seq: int = 4,
) -> dict[str, Any]:
    """Solve one problem (sequentially or in one concurrent wave of 4 - prior_wrong_attempts).

    Truncation does NOT consume an attempt in ``wrong_attempts``; complete non-truncated
    wrong answers DO consume an attempt. If ``prior_wrong_attempts >= max_wrong_attempts``,
    makes ZERO LLM calls. Strictly passes ONLY {'source_problem'} to build_selfsolve_messages.
    """
    problem_id = str(item["problem_id"])
    split = str(item.get("split") or "unknown")
    source_answer = str(item["source_answer"])
    selfsolve_input = {"source_problem": item["source_problem"]}
    source_problem = validate_selfsolve_input_row(selfsolve_input)
    msgs = build_selfsolve_messages(selfsolve_input)

    remaining_budget = max(0, int(max_wrong_attempts) - int(prior_wrong_attempts))
    verified = False
    verified_attempt: Optional[int] = None
    verified_max_tokens: Optional[int] = None
    visible_solution: Optional[str] = None
    visible_tokens = 0
    total_prompt_tok = 0
    total_completion_tok = 0
    calls_used = 0
    new_truncated = 0
    new_no_boxed = 0
    new_mismatch = 0
    tech_failed_calls = 0
    wrong_answer_sha256s: list[str] = []

    def _hash_ans(ans_str: str) -> str:
        norm = "".join(ans_str.split())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]

    def _eval_sample(raw_content: Optional[str], finish_reason: Optional[str]) -> tuple[str, Optional[str], Optional[str]]:
        vis, is_trunc = extract_visible_solution(
            raw_content, finish_reason=finish_reason, assume_thinking=True
        )
        if is_trunc or not vis:
            return "truncated", None, None
        pred_boxed = extract_boxed_answer(vis)
        if not pred_boxed:
            return "no_boxed", None, None
        g2_ok, _ = validate_g2_math_equivalence(
            pred_boxed, source_answer, verify_fn=verify_fn
        )
        if not g2_ok:
            return "mismatch", None, _hash_ans(pred_boxed)
        return "verified", vis, None

    if remaining_budget > 0:
        if parallel_wave:
            async def _safe_call() -> tuple[Optional[str], Optional[str], int, int, bool]:
                try:
                    raw_c, fin, p_t, c_t = await call_llm_fn(msgs)
                    return raw_c, fin, int(p_t), int(c_t), False
                except Exception:
                    return None, None, 0, 0, True

            responses = await asyncio.gather(*[_safe_call() for _ in range(remaining_budget)])
            wrong_so_far = int(prior_wrong_attempts)
            for raw_c, fin, p_t, c_t, is_tech in responses:
                calls_used += 1
                total_prompt_tok += p_t
                total_completion_tok += c_t
                if is_tech:
                    tech_failed_calls += 1
                    continue
                status, vis, wrong_h = _eval_sample(raw_c, fin)
                if status == "truncated":
                    new_truncated += 1
                    continue
                if status == "no_boxed":
                    new_no_boxed += 1
                    wrong_so_far += 1
                    continue
                if status == "mismatch":
                    new_mismatch += 1
                    wrong_so_far += 1
                    if wrong_h:
                        wrong_answer_sha256s.append(wrong_h)
                    continue
                if not verified and vis is not None:
                    verified = True
                    verified_attempt = wrong_so_far + 1
                    verified_max_tokens = int(max_tokens_cap)
                    visible_solution = vis
                    visible_tokens = (
                        int(count_tokens_fn(vis)) if count_tokens_fn is not None else max(1, len(vis.split()))
                    )
        else:
            wrong_so_far = int(prior_wrong_attempts)
            while wrong_so_far < int(max_wrong_attempts):
                try:
                    raw_c, fin, p_t, c_t = await call_llm_fn(msgs)
                    calls_used += 1
                    total_prompt_tok += int(p_t)
                    total_completion_tok += int(c_t)
                except Exception:
                    calls_used += 1
                    tech_failed_calls += 1
                    if tech_failed_calls >= int(max_wrong_attempts):
                        break
                    continue

                status, vis, wrong_h = _eval_sample(raw_c, fin)
                if status == "truncated":
                    new_truncated += 1
                    if new_truncated >= int(max_truncations_seq):
                        break
                    continue
                if status == "no_boxed":
                    new_no_boxed += 1
                    wrong_so_far += 1
                    continue
                if status == "mismatch":
                    new_mismatch += 1
                    wrong_so_far += 1
                    if wrong_h:
                        wrong_answer_sha256s.append(wrong_h)
                    continue
                if vis is not None:
                    verified = True
                    verified_attempt = wrong_so_far + 1
                    verified_max_tokens = int(max_tokens_cap)
                    visible_solution = vis
                    visible_tokens = (
                        int(count_tokens_fn(vis)) if count_tokens_fn is not None else max(1, len(vis.split()))
                    )
                    break

    total_wrong = int(prior_wrong_attempts) + new_no_boxed + new_mismatch
    total_trunc = int(prior_truncated_calls) + new_truncated
    all_4_wrong_same = (
        not verified
        and total_wrong >= int(max_wrong_attempts)
        and len(wrong_answer_sha256s) == int(max_wrong_attempts)
        and len(set(wrong_answer_sha256s)) == 1
    )
    record: dict[str, Any] = {
        "problem_id": problem_id,
        "split": split,
        "source": SELFSOLVE_SOURCE_TAG,
        "verified": verified,
        "verified_attempt": verified_attempt,
        "verified_max_tokens": verified_max_tokens,
        "pass_at_1": bool(verified and verified_attempt == 1),
        "pass_at_4": bool(verified),
        "attempts_used": calls_used,
        "wrong_attempts": total_wrong,
        "new_wrong_attempts": new_no_boxed + new_mismatch,
        "truncated_calls": total_trunc,
        "new_truncated_calls": new_truncated,
        "no_boxed_calls": new_no_boxed,
        "mismatch_calls": new_mismatch,
        "wrong_answer_sha256s": wrong_answer_sha256s,
        "all_4_wrong_same_answer": all_4_wrong_same,
        "tech_failed_calls": tech_failed_calls,
        "tech_failed": bool(not verified and calls_used > 0 and tech_failed_calls == calls_used),
        "exhausted_4_wrong": bool(not verified and total_wrong >= int(max_wrong_attempts)),
        "still_truncated": bool(not verified and new_truncated > 0),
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
            "verified_max_tokens": verified_max_tokens,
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
    prior_records: Optional[Mapping[str, Mapping[str, Any]]] = None,
    concurrency: int = 16,
    max_wrong_attempts: int = 4,
    max_tokens_cap: int = DEFAULT_SELFSOLVE_MAX_TOKENS,
    parallel_wave: bool = False,
) -> list[dict[str, Any]]:
    """Run one self-solve shard with atomic JSONL checkpointing and resume."""
    existing = load_shard_checkpoint(shard_path)
    pending: list[Mapping[str, Any]] = []
    for it in items:
        pid = str(it["problem_id"])
        prev = existing.get(pid)
        if prev is not None and not prev.get("tech_failed"):
            continue
        pending.append(it)

    sem = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()

    async def _run_one(it: Mapping[str, Any]) -> None:
        pid = str(it["problem_id"])
        prior = (prior_records or {}).get(pid, {})
        prior_wrong = int(
            prior.get("wrong_attempts")
            if prior.get("wrong_attempts") is not None
            else (int(prior.get("no_boxed_calls", 0)) + int(prior.get("mismatch_calls", 0)))
        )
        prior_trunc = int(prior.get("truncated_calls", 0))
        async with sem:
            rec = await self_solve_one_problem(
                it,
                call_llm_fn=call_llm_fn,
                verify_fn=verify_fn,
                count_tokens_fn=count_tokens_fn,
                max_wrong_attempts=max_wrong_attempts,
                prior_wrong_attempts=prior_wrong,
                prior_truncated_calls=prior_trunc,
                max_tokens_cap=max_tokens_cap,
                parallel_wave=parallel_wave,
            )
        async with lock:
            append_jsonl_line(shard_path, rec)
            existing[pid] = rec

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
            "verified_by_cap": {},
            "total_calls": 0,
            "truncated_calls": 0,
            "new_truncated_calls": 0,
            "no_boxed_calls": 0,
            "mismatch_calls": 0,
            "tech_failed_calls": 0,
            "tech_fail_rate": 0.0,
            "exhausted_4_wrong_count": 0,
            "still_truncated_count": 0,
            "total_completion_tokens": 0,
            "visible_tokens_stats": {"count": 0, "mean": 0.0, "min": 0, "p50": 0.0, "p90": 0.0, "max": 0},
            "failed_ids": [],
        }

    verified_recs = [r for r in records if r.get("verified")]
    pass1 = sum(1 for r in records if r.get("pass_at_1"))
    attempt_hist = Counter(
        str(int(r["verified_attempt"])) for r in verified_recs if r.get("verified_attempt") is not None
    )
    cap_hist = Counter(
        str(r.get("verified_max_tokens") or "8192") for r in verified_recs
    )
    total_calls = sum(int(r.get("attempts_used", 0)) for r in records)
    trunc = sum(int(r.get("truncated_calls", 0)) for r in records)
    new_trunc = sum(int(r.get("new_truncated_calls", 0)) for r in records)
    no_box = sum(int(r.get("no_boxed_calls", 0)) for r in records)
    mismatch = sum(int(r.get("mismatch_calls", 0)) for r in records)
    tech_fail = sum(int(r.get("tech_failed_calls", 0)) for r in records)
    comp_toks = sum(int(r.get("completion_tokens", 0)) for r in records)
    exhausted_4 = sum(1 for r in records if not r.get("verified") and r.get("exhausted_4_wrong"))
    exhausted_4_same = sum(1 for r in records if not r.get("verified") and r.get("all_4_wrong_same_answer"))
    still_trunc = sum(1 for r in records if not r.get("verified") and r.get("still_truncated"))
    vis_toks = sorted(int(r.get("visible_tokens", 0)) for r in verified_recs)
    failed_ids = [str(r["problem_id"]) for r in records if not r.get("verified")]
    return {
        "total": n,
        "verified_count": len(verified_recs),
        "failed_count": len(failed_ids),
        "pass_at_1": pass1 / n,
        "pass_at_4": len(verified_recs) / n,
        "attempt_hist": dict(sorted(attempt_hist.items())),
        "verified_by_cap": dict(sorted(cap_hist.items())),
        "total_calls": total_calls,
        "truncated_calls": trunc,
        "new_truncated_calls": new_trunc,
        "no_boxed_calls": no_box,
        "mismatch_calls": mismatch,
        "tech_failed_calls": tech_fail,
        "tech_fail_rate": (tech_fail / total_calls) if total_calls > 0 else 0.0,
        "exhausted_4_wrong_count": exhausted_4,
        "exhausted_4_wrong_same_answer_count": exhausted_4_same,
        "still_truncated_count": still_trunc,
        "total_completion_tokens": comp_toks,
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


def _atomic_write_raw_lines(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for ln in lines:
                f.write(ln.rstrip("\r\n") + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def merge_self_solve_shards(
    shard_paths: Sequence[Path],
    *,
    ref_solutions_out: Path,
    meta_records_out: Path,
    manifest_out: Path,
    preserved_raw_by_id: Optional[Mapping[str, str]] = None,
    preserved_prior_records: Optional[Mapping[str, Mapping[str, Any]]] = None,
    preserved_sha_before: Optional[str] = None,
    elapsed_s: Optional[float] = None,
    num_replicas: int = 4,
) -> dict[str, Any]:
    """Merge preserved lines (byte-exact) + newly solved shard outputs + privacy-safe manifest."""
    preserved_raw = dict(preserved_raw_by_id or {})
    merged: dict[str, dict[str, Any]] = {}
    for pid, prior_rec in (preserved_prior_records or {}).items():
        if pid in preserved_raw:
            r = dict(prior_rec)
            r.setdefault("verified_max_tokens", 8192)
            r.setdefault(
                "wrong_attempts",
                int(r.get("no_boxed_calls", 0)) + int(r.get("mismatch_calls", 0)),
            )
            merged[pid] = r

    for sp in shard_paths:
        if not sp.is_file():
            continue
        with sp.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                pid = str(rec["problem_id"])
                if pid in preserved_raw:
                    continue  # Never overwrite preserved verified rows
                merged[pid] = rec

    ordered_ids = sorted(merged.keys())
    ref_raw_lines: list[str] = []
    preserved_after_lines: list[str] = []
    meta_rows: list[dict[str, Any]] = []
    by_split: dict[str, list[dict[str, Any]]] = {}
    per_problem_summary: dict[str, dict[str, Any]] = {}

    for pid in ordered_ids:
        rec = dict(merged[pid])
        payload = rec.pop("_solution_payload", None)
        if pid in preserved_raw:
            raw_ln = preserved_raw[pid]
            ref_raw_lines.append(raw_ln)
            preserved_after_lines.append(raw_ln)
        elif rec.get("verified") and isinstance(payload, dict):
            raw_ln = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            ref_raw_lines.append(raw_ln)
        meta_rows.append(rec)
        by_split.setdefault(str(rec.get("split") or "unknown"), []).append(rec)
        per_problem_summary[pid] = {
            "split": str(rec.get("split") or "unknown"),
            "verified": bool(rec.get("verified")),
            "verified_max_tokens": rec.get("verified_max_tokens"),
            "verified_attempt": rec.get("verified_attempt"),
            "wrong_attempts": int(rec.get("wrong_attempts", 0)),
            "truncated_calls": int(rec.get("truncated_calls", 0)),
        }

    _atomic_write_raw_lines(ref_solutions_out, ref_raw_lines)
    atomic_write_jsonl_list = [
        json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for r in meta_rows
    ]
    _atomic_write_raw_lines(meta_records_out, atomic_write_jsonl_list)

    # Re-read ref_solutions_out to verify preserved lines remained byte-identical
    rechecked_preserved: list[str] = []
    if preserved_raw:
        with ref_solutions_out.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.rstrip("\r\n")
                if not s.strip():
                    continue
                obj = json.loads(s)
                if str(obj["problem_id"]) in preserved_raw:
                    rechecked_preserved.append(s)
    preserved_sha_after = sha256_raw_lines(rechecked_preserved) if preserved_raw else None
    preserved_byte_exact = (
        preserved_sha_before == preserved_sha_after
        if (preserved_raw and preserved_sha_before is not None)
        else True
    )
    if not preserved_byte_exact:
        raise AssertionError(
            f"Preserved ref_solutions byte mismatch: before={preserved_sha_before} after={preserved_sha_after}"
        )

    overall = _summarize_selfsolve_records(meta_rows)
    rerun_recs = [r for r in meta_rows if str(r["problem_id"]) not in preserved_raw]
    rerun_summary = _summarize_selfsolve_records(rerun_recs)
    gen_tokens_new = sum(int(r.get("completion_tokens", 0)) for r in rerun_recs)
    tok_per_s_total = (gen_tokens_new / elapsed_s) if (elapsed_s and elapsed_s > 0) else 0.0
    tok_per_s_replica = (tok_per_s_total / max(1, num_replicas))

    manifest = {
        "source": SELFSOLVE_SOURCE_TAG,
        "total_problems": len(meta_rows),
        "verified_problems": len(ref_raw_lines),
        "ref_solutions_jsonl": str(ref_solutions_out),
        "ref_solutions_jsonl_sha256": sha256_file(ref_solutions_out),
        "meta_records_jsonl": str(meta_records_out),
        "meta_records_jsonl_sha256": sha256_file(meta_records_out),
        "preserved_count": len(preserved_raw),
        "preserved_sha256_before": preserved_sha_before,
        "preserved_sha256_after": preserved_sha_after,
        "preserved_byte_exact": preserved_byte_exact,
        "rerun_summary": rerun_summary,
        "overall": overall,
        "by_split": {sp: _summarize_selfsolve_records(rs) for sp, rs in sorted(by_split.items())},
        "per_problem_summary": per_problem_summary,
        "throughput": {
            "elapsed_s": elapsed_s,
            "new_completion_tokens": gen_tokens_new,
            "gen_tok_per_s_total": tok_per_s_total,
            "gen_tok_per_s_per_replica": tok_per_s_replica,
        },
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
    prior_records: Optional[Mapping[str, Mapping[str, Any]]] = None,
    concurrency: int = 16,
    max_tokens: int = DEFAULT_SELFSOLVE_MAX_TOKENS,
    max_model_len: int = DEFAULT_SELFSOLVE_MAX_MODEL_LEN,
    max_wrong_attempts: int = 4,
    parallel_wave: bool = True,
) -> None:
    import openai

    clients = [
        openai.AsyncClient(
            api_key=api_key,
            base_url=f"http://127.0.0.1:{port}/v1",
            timeout=1800.0,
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
                tokenizer=tokenizer,
                temperature=0.6,
                top_p=0.95,
                max_tokens=max_tokens,
                max_model_len=max_model_len,
            )
            tasks.append(
                process_selfsolve_shard_items(
                    bucket,
                    shard_path=shard_dir / f"selfsolve_shard_{idx}.jsonl",
                    call_llm_fn=call_fn,
                    count_tokens_fn=count_fn,
                    prior_records=prior_records,
                    concurrency=concurrency,
                    max_wrong_attempts=max_wrong_attempts,
                    max_tokens_cap=max_tokens,
                    parallel_wave=parallel_wave,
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
    ap.add_argument("--seed-selfsolve-dir", type=Path, default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_SELFSOLVE_MAX_TOKENS)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--sequential", action="store_true")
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
        print("status: SELFSOLVE_GPUS_NOT_FREE")
        print("rc: 3")
        print("calls: 0")
        print("failures: 1")
        print(f"free_gpus: {free_gpus}")
        return 3
    gpu_pairs = select_4x_tp2_gpu_pairs(free_gpus)

    if args.source_mode == "dev_parquet":
        all_items = load_dev_problems_for_selfsolve(args.val_parquet, num_problems=args.num_problems)
    else:
        all_items = load_t023_pool_for_selfsolve(
            args.t023_jsonl,
            splits=[s.strip() for s in args.splits.split(",") if s.strip()],
            max_problems=args.num_problems if args.num_problems > 0 else 0,
        )

    preserved_raw: dict[str, str] = {}
    prior_records: dict[str, dict[str, Any]] = {}
    preserved_sha_before: Optional[str] = None
    if args.seed_selfsolve_dir is not None:
        preserved_raw, prior_records, preserved_sha_before = load_preserved_selfsolve_seed(
            args.seed_selfsolve_dir
        )

    items_to_run = [it for it in all_items if str(it["problem_id"]) not in preserved_raw]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(grader_model), trust_remote_code=False)
    buckets = shard_items_deterministic(items_to_run, num_shards=4)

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
        if items_to_run:
            for idx, ((g0, g1), port) in enumerate(zip(gpu_pairs, ports)):
                cmd = [
                    sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                    "--model", str(grader_model),
                    "--served-model-name", "schema-27b",
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "--dtype", "bfloat16",
                    "--gpu-memory-utilization", "0.9",
                    "--max-model-len", str(DEFAULT_SELFSOLVE_MAX_MODEL_LEN),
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
                    prior_records=prior_records,
                    concurrency=args.concurrency,
                    max_tokens=args.max_tokens,
                    max_model_len=DEFAULT_SELFSOLVE_MAX_MODEL_LEN,
                    max_wrong_attempts=args.max_attempts,
                    parallel_wave=(not args.sequential),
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
        preserved_raw_by_id=preserved_raw,
        preserved_prior_records=prior_records,
        preserved_sha_before=preserved_sha_before,
        elapsed_s=elapsed_s,
        num_replicas=4,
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
    print(f"preserved_byte_exact: {manifest['preserved_byte_exact']}")
    print(f"ref_solutions_sha256: {manifest['ref_solutions_jsonl_sha256']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
