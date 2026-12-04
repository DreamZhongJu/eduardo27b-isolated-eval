"""4 x TP=2 Qwen3.6-27B bf16 parallel Schema extraction, retry, resume, and deterministic merge.

Privacy & Anti-Leakage guarantees:
  - Extraction receives ONLY ``{"source_problem", "ground_truth_solution"}`` via
    ``validate_extraction_input_row``.
  - Logs, stdout, and ``schema_manifest_*.json`` contain ONLY IDs, numeric counts,
    pass rates, token counts, latencies, and SHA-256 hashes — NEVER problem text,
    solutions, answers, or schema text.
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
from training.schema_grounded.schema_validator import (
    SchemaValidationResult,
    build_denumber_rewrite_messages,
    build_extraction_messages,
    validate_extraction_input_row,
    validate_schema_all_gates,
)

RETRY_TEMPERATURES: tuple[float, ...] = (0.0, 0.2, 0.4)
REPLICA_GPU_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (2, 3), (4, 5), (6, 7))
DEFAULT_REPLICA_PORTS: tuple[int, ...] = (18001, 18002, 18003, 18004)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def append_jsonl_line(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def shard_items_deterministic(
    items: Sequence[Mapping[str, Any]],
    *,
    num_shards: int,
) -> list[list[dict[str, Any]]]:
    """Sort items deterministically by problem_id and assign idx % num_shards."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    ordered = sorted((dict(it) for it in items), key=lambda r: str(r["problem_id"]))
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_shards)]
    for idx, item in enumerate(ordered):
        buckets[idx % num_shards].append(item)
    return buckets


def load_shard_checkpoint(shard_path: Path) -> dict[str, dict[str, Any]]:
    """Load existing checkpoint records keyed by problem_id (latest record wins)."""
    done: dict[str, dict[str, Any]] = {}
    if not shard_path.is_file():
        return done
    with shard_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            pid = str(rec["problem_id"])
            done[pid] = rec
    return done


async def extract_schema_for_problem(
    item: Mapping[str, Any],
    *,
    call_llm_fn: Callable[[list[dict[str, str]], float], Awaitable[tuple[Optional[str], int, int]]],
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Extract and G1-G3 validate one problem's Schema with up to 2 retries.

    ``item`` is split into:
      - ``extraction_input``: strictly ``{"source_problem", "ground_truth_solution"}``
      - verification metadata (``problem_id``, ``split``, ``ground_truth_answer``)
        used ONLY for G2/G3 verification and never passed into LLM generation prompts.
    ``call_llm_fn(messages, temperature)`` returns ``(raw_text, prompt_tokens, completion_tokens)``
    or raises on exhausted technical failure.
    """
    problem_id = str(item["problem_id"])
    split = str(item.get("split") or "unknown")
    ground_truth_answer = str(item["ground_truth_answer"])
    extraction_input = {
        "source_problem": item["source_problem"],
        "ground_truth_solution": item["ground_truth_solution"],
    }
    source_problem, _ = validate_extraction_input_row(extraction_input)

    temps = RETRY_TEMPERATURES[: 1 + max_retries]
    last_raw = ""
    last_res: Optional[SchemaValidationResult] = None
    first_res: Optional[SchemaValidationResult] = None
    total_prompt_tok = 0
    total_completion_tok = 0
    calls_used = 0
    tech_failed = False

    for attempt_idx, temp in enumerate(temps):
        if attempt_idx == 0:
            msgs = build_extraction_messages(extraction_input)
        elif (
            last_res is not None
            and last_res.g1_pass
            and last_res.g2_pass
            and not last_res.g3_pass
        ):
            msgs = build_denumber_rewrite_messages(
                extraction_input,
                draft_json=json.dumps(last_res.schema, ensure_ascii=False, indent=2),
                failure_reasons=last_res.all_reasons,
            )
        else:
            msgs = build_denumber_rewrite_messages(
                extraction_input,
                draft_json=last_raw,
                failure_reasons=(last_res.all_reasons if last_res else ["empty_or_parse_error"]),
            )

        try:
            raw_text, p_tok, c_tok = await call_llm_fn(msgs, float(temp))
            calls_used += 1
            total_prompt_tok += int(p_tok)
            total_completion_tok += int(c_tok)
        except Exception:
            calls_used += 1
            tech_failed = True
            break

        last_raw = str(raw_text or "")
        res = validate_schema_all_gates(
            last_raw,
            source_problem=source_problem,
            ground_truth_answer=ground_truth_answer,
            verify_fn=verify_fn,
        )
        if first_res is None:
            first_res = res
        last_res = res
        if res.passed_all:
            break

    schema_out: Optional[dict[str, Any]] = None
    if last_res is not None and last_res.g1_pass and last_res.schema is not None:
        schema_out = {"problem_id": problem_id, **last_res.schema}

    return {
        "problem_id": problem_id,
        "split": split,
        "passed_all": bool(last_res is not None and last_res.passed_all and not tech_failed),
        "tech_failed": tech_failed,
        "g1_first_pass": bool(first_res.g1_pass) if first_res else False,
        "g2_first_pass": bool(first_res.g2_pass) if first_res else False,
        "g3_first_pass": bool(first_res.g3_pass) if first_res else False,
        "g1_pass": bool(last_res.g1_pass) if last_res else False,
        "g2_pass": bool(last_res.g2_pass) if last_res else False,
        "g3_pass": bool(last_res.g3_pass) if last_res else False,
        "attempts_used": len(temps) if (last_res is None or not last_res.passed_all) and not tech_failed else (
            1 if first_res and first_res.passed_all else calls_used
        ),
        "calls_used": calls_used,
        "prompt_tokens": total_prompt_tok,
        "completion_tokens": total_completion_tok,
        "failure_reasons": list(last_res.all_reasons) if last_res else (["tech_failed"] if tech_failed else ["empty"]),
        "schema": schema_out,
    }


def make_openai_call_fn(
    client: Any,
    model: str,
    *,
    max_tokens: int = 2048,
    enable_thinking: bool = False,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Callable[[list[dict[str, str]], float], Awaitable[tuple[Optional[str], int, int]]]:
    """Build an async LLM call function with retries for vLLM OpenAI-compatible servers."""
    from eduardo.utils import call_openai_with_retries

    async def _call(msgs: list[dict[str, str]], temp: float) -> tuple[Optional[str], int, int]:
        async def _once() -> tuple[Optional[str], int, int]:
            resp = await client.chat.completions.create(
                model=model,
                messages=msgs,
                temperature=temp,
                max_tokens=max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
            )
            txt = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            return txt, p_tok, c_tok

        return await call_openai_with_retries(
            _once,
            label="schema_27b",
            num_retries=3,
            backoff_base=2.0,
            backoff_cap=30.0,
            jitter=True,
            use_fallback=False,
            semaphore=semaphore,
        )

    return _call


async def process_shard_items(
    items: Sequence[Mapping[str, Any]],
    *,
    shard_path: Path,
    call_llm_fn: Callable[[list[dict[str, str]], float], Awaitable[tuple[Optional[str], int, int]]],
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    concurrency: int = 16,
    max_retries: int = 2,
) -> list[dict[str, Any]]:
    """Run shard items with resume support and atomic per-item JSONL checkpointing."""
    existing = load_shard_checkpoint(shard_path)
    pending: list[Mapping[str, Any]] = []
    for it in items:
        pid = str(it["problem_id"])
        prev = existing.get(pid)
        if prev is not None and (prev.get("passed_all") or not prev.get("tech_failed")):
            # Resume skips completed non-tech-failed records; passed records always stay.
            if prev.get("passed_all") or int(prev.get("attempts_used", 0)) >= 1 + max_retries:
                continue
        pending.append(it)

    sem = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()

    async def _run_one(it: Mapping[str, Any]) -> None:
        async with sem:
            rec = await extract_schema_for_problem(
                it,
                call_llm_fn=call_llm_fn,
                verify_fn=verify_fn,
                max_retries=max_retries,
            )
        async with lock:
            append_jsonl_line(shard_path, rec)
            existing[str(rec["problem_id"])] = rec

    if pending:
        await asyncio.gather(*[_run_one(it) for it in pending])

    ordered_ids = [str(it["problem_id"]) for it in items]
    return [existing[pid] for pid in ordered_ids if pid in existing]


def _summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "total": 0,
            "passed_all": 0,
            "tech_failed": 0,
            "g1_first_rate": 0.0,
            "g2_first_rate": 0.0,
            "g3_first_rate": 0.0,
            "g1_final_rate": 0.0,
            "g2_final_rate": 0.0,
            "g3_final_rate": 0.0,
            "passed_all_rate": 0.0,
            "tech_fail_rate": 0.0,
            "retry_dist": {},
            "failed_ids": [],
            "total_calls": 0,
            "avg_prompt_tokens": 0.0,
            "avg_completion_tokens": 0.0,
        }
    g1_1 = sum(1 for r in records if r.get("g1_first_pass"))
    g2_1 = sum(1 for r in records if r.get("g2_first_pass"))
    g3_1 = sum(1 for r in records if r.get("g3_first_pass"))
    g1_f = sum(1 for r in records if r.get("g1_pass"))
    g2_f = sum(1 for r in records if r.get("g2_pass"))
    g3_f = sum(1 for r in records if r.get("g3_pass"))
    passed = sum(1 for r in records if r.get("passed_all"))
    tech_fail = sum(1 for r in records if r.get("tech_failed"))
    retry_dist = Counter(str(int(r.get("attempts_used", 0))) for r in records)
    failed_ids = [str(r["problem_id"]) for r in records if not r.get("passed_all")]
    total_calls = sum(int(r.get("calls_used", 0)) for r in records)
    p_tok = sum(int(r.get("prompt_tokens", 0)) for r in records)
    c_tok = sum(int(r.get("completion_tokens", 0)) for r in records)
    return {
        "total": n,
        "passed_all": passed,
        "tech_failed": tech_fail,
        "g1_first_rate": g1_1 / n,
        "g2_first_rate": g2_1 / n,
        "g3_first_rate": g3_1 / n,
        "g1_final_rate": g1_f / n,
        "g2_final_rate": g2_f / n,
        "g3_final_rate": g3_f / n,
        "passed_all_rate": passed / n,
        "tech_fail_rate": (tech_fail / total_calls) if total_calls > 0 else 0.0,
        "retry_dist": dict(sorted(retry_dist.items())),
        "failed_ids": failed_ids,
        "total_calls": total_calls,
        "avg_prompt_tokens": p_tok / n,
        "avg_completion_tokens": c_tok / n,
    }


def merge_shard_outputs(
    shard_paths: Sequence[Path],
    *,
    qualified_jsonl_out: Path,
    all_records_jsonl_out: Path,
    manifest_out: Path,
    elapsed_s: Optional[float] = None,
    min_qualified_records: Optional[int] = None,
) -> dict[str, Any]:
    """Deterministically merge shard JSONLs sorted by problem_id and write manifest."""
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

    ordered_records = [merged[pid] for pid in sorted(merged.keys())]
    qualified_schemas: list[dict[str, Any]] = []
    for rec in ordered_records:
        if rec.get("passed_all") and rec.get("schema") is not None:
            qualified_schemas.append(
                {
                    "problem_id": str(rec["problem_id"]),
                    "split": str(rec.get("split") or "unknown"),
                    **dict(rec["schema"]),
                }
            )

    atomic_write_jsonl(all_records_jsonl_out, ordered_records)
    atomic_write_jsonl(qualified_jsonl_out, qualified_schemas)

    by_split: dict[str, list[dict[str, Any]]] = {}
    for rec in ordered_records:
        by_split.setdefault(str(rec.get("split") or "unknown"), []).append(rec)

    overall = _summarize_records(ordered_records)
    text_leak_count = sum(
        1 for rec in ordered_records if rec.get("passed_all") and not rec.get("g3_pass")
    )
    rate_thresholds = {
        "g1_min": 0.99,
        "g2_min": 0.95,
        "g3_min": 0.95,
        "tech_fail_max": 0.01,
    }
    rate_gates_passed = (
        overall["total"] > 0
        and overall["g1_final_rate"] >= rate_thresholds["g1_min"]
        and overall["g2_final_rate"] >= rate_thresholds["g2_min"]
        and overall["g3_final_rate"] >= rate_thresholds["g3_min"]
        and overall["tech_fail_rate"] <= rate_thresholds["tech_fail_max"]
        and text_leak_count == 0
    )
    if min_qualified_records is not None:
        thresholds: dict[str, Any] = {
            "min_qualified_records": int(min_qualified_records),
            "text_leak_max": 0,
            "tech_fail_max": 0.01,
            "rate_thresholds_info": rate_thresholds,
        }
        gates_passed = (
            overall["total"] > 0
            and len(qualified_schemas) >= int(min_qualified_records)
            and text_leak_count == 0
            and overall["tech_fail_rate"] <= 0.01
        )
    else:
        thresholds = rate_thresholds
        gates_passed = rate_gates_passed

    manifest = {
        "total_records": len(ordered_records),
        "qualified_records": len(qualified_schemas),
        "text_leak_count": text_leak_count,
        "qualified_jsonl": str(qualified_jsonl_out),
        "qualified_jsonl_sha256": sha256_file(qualified_jsonl_out),
        "all_records_jsonl": str(all_records_jsonl_out),
        "all_records_jsonl_sha256": sha256_file(all_records_jsonl_out),
        "overall": overall,
        "by_split": {sp: _summarize_records(rs) for sp, rs in sorted(by_split.items())},
        "thresholds": thresholds,
        "rate_gates_passed": rate_gates_passed,
        "gates_passed": gates_passed,
        "elapsed_s": elapsed_s,
    }
    atomic_write_json(manifest_out, manifest)
    return manifest


def load_source_pool_for_extraction(
    input_jsonl: Path,
    *,
    splits: Sequence[str] = ("dev",),
    max_problems: int = 0,
) -> list[dict[str, Any]]:
    """Load source problems + ground truth solutions from an input JSONL restricted to requested splits."""
    wanted = {s.strip() for s in splits if s.strip()}
    items: list[dict[str, Any]] = []
    with input_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            sp = str(row.get("split") or "")
            if wanted and sp not in wanted:
                continue
            sol = str(row.get("ground_truth_solution") or row.get("solution") or "").strip()
            prob = str(row.get("source_problem") or row.get("problem") or "").strip()
            ans = str(row.get("ground_truth_answer") or row.get("source_answer") or row.get("answer") or "").strip()
            pid = str(row.get("problem_id") or row.get("source_id") or "")
            if not pid or not prob or not sol or not ans:
                raise ValueError(
                    f"Missing required field for problem_id={pid or '<unknown>'}: "
                    "need problem_id, source_problem, ground_truth_solution, ground_truth_answer"
                )
            items.append(
                {
                    "problem_id": pid,
                    "split": sp,
                    "source_problem": prob,
                    "ground_truth_solution": sol,
                    "ground_truth_answer": ans,
                }
            )
    items.sort(key=lambda r: r["problem_id"])
    if max_problems > 0:
        items = items[:max_problems]
    return items


def build_extraction_items_from_val_and_ref_solutions(
    val_parquet: Path,
    ref_solutions_jsonl: Path,
    *,
    num_problems: int = 100,
    seed: int = 42,
    min_verified: int = 94,
) -> list[dict[str, Any]]:
    """Join T-038 val_parquet problems with verified self-solve reference solutions."""
    from training.headroom_test.headroom_runner import load_val_problems

    ref_solutions: dict[str, str] = {}
    with ref_solutions_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            pid = str(row.get("problem_id") or row.get("source_id") or "")
            sol = str(row.get("ground_truth_solution") or row.get("solution") or "").strip()
            if pid and sol:
                ref_solutions[pid] = sol

    val_probs, _ = load_val_problems(
        val_parquet, num_problems=num_problems, seed=seed, verify_sha256=True
    )
    items = [
        {
            "problem_id": str(p["source_id"]),
            "split": "dev",
            "source_problem": str(p["problem"]),
            "ground_truth_solution": ref_solutions[str(p["source_id"])],
            "ground_truth_answer": str(p["answer"]),
        }
        for p in val_probs
        if str(p["source_id"]) in ref_solutions
    ]
    if len(items) < min_verified:
        raise RuntimeError(
            f"Verified dev intersection {len(items)} < min_verified {min_verified}"
        )
    items.sort(key=lambda r: r["problem_id"])
    return items


def select_4x_tp2_gpu_pairs(free_gpus: Sequence[int]) -> list[tuple[int, int]]:
    """Verify 8 free GPUs and return 4 TP=2 GPU pairs."""
    free_set = set(free_gpus)
    if all(a in free_set and b in free_set for a, b in REPLICA_GPU_PAIRS):
        return list(REPLICA_GPU_PAIRS)
    ordered = sorted(free_set)
    if len(ordered) < 8:
        raise RuntimeError(f"Need 8 free GPUs for 4 x TP=2 extraction, got free={ordered}")
    return [(ordered[0], ordered[1]), (ordered[2], ordered[3]), (ordered[4], ordered[5]), (ordered[6], ordered[7])]


def _cleanup_processes(procs: list[tuple[str, subprocess.Popen]]) -> None:
    for _, proc in procs:
        if proc.poll() is not None:
            continue
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
    deadline = time.monotonic() + 15.0
    for _, proc in procs:
        rem = max(0.2, deadline - time.monotonic())
        if proc.poll() is None:
            try:
                proc.wait(timeout=rem)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass


async def _run_4x_async(
    *,
    buckets: list[list[dict[str, Any]]],
    shard_dir: Path,
    ports: Sequence[int],
    api_key: str,
    model_name: str,
    concurrency: int,
    max_tokens: int,
    enable_thinking: bool,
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
    try:
        tasks = []
        for idx, (bucket, client) in enumerate(zip(buckets, clients)):
            call_fn = make_openai_call_fn(
                client,
                model_name,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
            )
            tasks.append(
                process_shard_items(
                    bucket,
                    shard_path=shard_dir / f"shard_{idx}.jsonl",
                    call_llm_fn=call_fn,
                    concurrency=concurrency,
                )
            )
        await asyncio.gather(*tasks)
    finally:
        await asyncio.gather(*[c.close() for c in clients], return_exceptions=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="T-042 4x TP=2 Qwen3.6-27B Schema extractor.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--input-jsonl", type=Path, default=None)
    ap.add_argument("--val-parquet", type=Path, default=None)
    ap.add_argument("--ref-solutions-jsonl", type=Path, default=None)
    ap.add_argument("--num-problems", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-verified", type=int, default=94)
    ap.add_argument("--min-qualified-records", type=int, default=None)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, default=None)
    ap.add_argument("--manifest-out", type=Path, default=None)
    ap.add_argument("--splits", type=str, default="dev")
    ap.add_argument("--max-problems", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--stagger-seconds", type=float, default=5.0)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)

    run_dir = args.run_dir.resolve()
    shard_dir = run_dir / "shards"
    shard_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    out_jsonl = args.out_jsonl or (run_dir / "qualified_schemas.jsonl")
    all_jsonl = run_dir / "all_schema_records.jsonl"
    manifest_out = args.manifest_out or (run_dir / "schema_manifest.json")

    if args.merge_only:
        shard_paths = [shard_dir / f"shard_{i}.jsonl" for i in range(4)]
        manifest = merge_shard_outputs(
            shard_paths,
            qualified_jsonl_out=out_jsonl,
            all_records_jsonl_out=all_jsonl,
            manifest_out=manifest_out,
            min_qualified_records=args.min_qualified_records,
        )
        print(f"status: {'SCHEMA_EXTRACT_DONE' if manifest['gates_passed'] else 'SCHEMA_EXTRACT_GATE_FAILED'}")
        print(f"rc: {0 if manifest['gates_passed'] else 2}")
        print(f"calls: {manifest['overall']['total_calls']}")
        print(f"failures: {manifest['overall']['tech_failed']}")
        print(f"qualified_sha256: {manifest['qualified_jsonl_sha256']}")
        return 0 if manifest["gates_passed"] else 2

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

    if args.input_jsonl is not None:
        items = load_source_pool_for_extraction(
            args.input_jsonl,
            splits=[s.strip() for s in args.splits.split(",") if s.strip()],
            max_problems=args.max_problems,
        )
    elif args.ref_solutions_jsonl is not None:
        from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET

        vp = args.val_parquet if args.val_parquet is not None else DEFAULT_T026_VAL_PARQUET
        items = build_extraction_items_from_val_and_ref_solutions(
            vp,
            args.ref_solutions_jsonl,
            num_problems=args.num_problems,
            seed=args.seed,
            min_verified=args.min_verified,
        )
    else:
        raise ValueError("Provide either --input-jsonl or --ref-solutions-jsonl")
    buckets = shard_items_deterministic(items, num_shards=4)

    first = snapshot_gpus()
    time.sleep(2)
    second = snapshot_gpus()
    free_gpus = select_free_gpus(first, second)
    gpu_pairs = select_4x_tp2_gpu_pairs(free_gpus)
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
            log_f = (run_dir / f"vllm_replica_{idx}.log").open("ab")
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
            procs.append((f"replica_{idx}", proc))
            if idx < len(gpu_pairs) - 1 and args.stagger_seconds > 0:
                time.sleep(args.stagger_seconds)

        for idx, (name, proc) in enumerate(procs):
            wait_for_health(f"http://127.0.0.1:{ports[idx]}/health", proc, name, timeout_s=600)

        asyncio.run(
            _run_4x_async(
                buckets=buckets,
                shard_dir=shard_dir,
                ports=ports,
                api_key=token,
                model_name="schema-27b",
                concurrency=args.concurrency,
                max_tokens=args.max_tokens,
                enable_thinking=args.enable_thinking,
            )
        )
    finally:
        _cleanup_processes(procs)

    elapsed_s = time.monotonic() - t0
    shard_paths = [shard_dir / f"shard_{i}.jsonl" for i in range(4)]
    manifest = merge_shard_outputs(
        shard_paths,
        qualified_jsonl_out=out_jsonl,
        all_records_jsonl_out=all_jsonl,
        manifest_out=manifest_out,
        elapsed_s=elapsed_s,
        min_qualified_records=args.min_qualified_records,
    )
    ov = manifest["overall"]
    rc = 0 if manifest["gates_passed"] else 2
    status = "SCHEMA_EXTRACT_DONE" if rc == 0 else "SCHEMA_EXTRACT_GATE_FAILED"
    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {ov['total_calls']}")
    print(f"failures: {ov['tech_failed']}")
    print(f"g1_first_rate: {ov['g1_first_rate']:.4f}")
    print(f"g1_final_rate: {ov['g1_final_rate']:.4f}")
    print(f"g2_first_rate: {ov['g2_first_rate']:.4f}")
    print(f"g2_final_rate: {ov['g2_final_rate']:.4f}")
    print(f"g3_first_rate: {ov['g3_first_rate']:.4f}")
    print(f"g3_final_rate: {ov['g3_final_rate']:.4f}")
    print(f"qualified_records: {manifest['qualified_records']}/{manifest['total_records']}")
    print(f"qualified_sha256: {manifest['qualified_jsonl_sha256']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
