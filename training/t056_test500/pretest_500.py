"""T-056 Stage 1 unified bf16 + Qwen4 pretest (1,982 items x 16 samples, T-039 n=8x2 batching).

Reuses:
  * ``AUTHOR_SOLVE_PROMPT``, ``PRETEST_K_SAMPLES=16``, ``PRETEST_TEMPERATURE=0.6``,
    ``PRETEST_MAX_TOKENS=1024`` from ``training.t049_test_sw.pretest``.
  * ``call_student_batched_n`` (T-039 n=8x2 batching + per-sample failure accounting) from
    ``training.cs_bsp_t052.batch_n_clients``.
  * ``Qwen4HybridGrader`` from ``training.cs_bsp_t051.qwen4_judges``.

Also reports purely descriptive comparison (mean diff, Pearson r, Spearman rho) against
T-049's 27B-judged bf16 pretest on the 492-problem intersection (no gate threshold).
"""
from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t052.batch_n_clients import call_student_batched_n
from training.routeA_reward.rasch import difficulty_from_solve_count
from training.routeA_reward.simple_reward import wnorm_weight
from training.t049_test_sw.pretest import (
    AUTHOR_SOLVE_PROMPT,
    PRETEST_K_SAMPLES,
    PRETEST_MAX_TOKENS,
    PRETEST_TEMPERATURE,
    _append_jsonl_0600,
    _item_key_hash,
    _write_json_0600,
    load_pretest_ckpt,
)


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def _ranks(vals: Sequence[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg_r
        i = j + 1
    return out


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    return _pearson(_ranks(xs), _ranks(ys))


async def run_batched_pretest_500_async(
    *,
    items: Sequence[Mapping[str, Any]],
    pretest_dir: Path,
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    k_samples: int = PRETEST_K_SAMPLES,
    chunk_n: int = 8,
    temperature: float = PRETEST_TEMPERATURE,
    max_tokens: int = PRETEST_MAX_TOKENS,
    concurrency: int = 48,
    student_sem: Optional[asyncio.Semaphore] = None,
    student_sampler_fn: Optional[Callable[[list[dict[str, str]], int, int], Any]] = None,
) -> dict[str, Any]:
    """Run resumable bf16 + Qwen4 pretest over all 1,982 items using T-039 n=8x2 batching."""
    pretest_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    ckpt_path = pretest_dir / "pretest_ckpt.jsonl"
    done_map = load_pretest_ckpt(ckpt_path)

    todo = [
        it for it in items
        if (str(it["source_id"]), str(it["variant_id"])) not in done_map
    ]
    print(
        f"[t056_pretest] total_items={len(items)} resumed={len(done_map)} todo={len(todo)} "
        f"k={k_samples} chunk_n={chunk_n}",
        flush=True,
    )

    sem = asyncio.Semaphore(max(1, int(concurrency)))
    write_lock = asyncio.Lock()
    if student_sem is None:
        student_sem = asyncio.Semaphore(max(8, int(concurrency) * 2))

    records_by_key: dict[tuple[str, str], dict[str, Any]] = dict(done_map)
    new_done = 0

    async def _run_item(idx: int, item: Mapping[str, Any]) -> None:
        nonlocal new_done
        sid = str(item["source_id"])
        vid = str(item["variant_id"])
        msgs = [{"role": "user", "content": AUTHOR_SOLVE_PROMPT.format(problem=str(item["problem"]))}]
        async with sem:
            if student_sampler_fn is not None:
                batch_res = await student_sampler_fn(msgs, int(k_samples), int(chunk_n))
            else:
                client = student_clients[idx % len(student_clients)]
                batch_res = await call_student_batched_n(
                    client,
                    model=student_model,
                    messages=msgs,
                    total_k=int(k_samples),
                    chunk_n=int(chunk_n),
                    temperature=float(temperature),
                    max_tokens=int(max_tokens),
                    semaphore=student_sem,
                )

            responses = list(batch_res["responses"])
            n_student_attempts = int(batch_res["total_attempts"])
            n_student_failed = int(batch_res["failed_attempts"])

            n_llm_calls = 0
            n_llm_unknown = 0
            n_grader_failed = 0
            n_correct = 0
            n_scored = 0

            async def _grade_one(txt: str) -> dict[str, Any]:
                nonlocal n_llm_calls, n_llm_unknown, n_grader_failed, n_correct, n_scored
                gr = await grader.grade(str(item["problem"]), str(item["answer"]), txt)
                if getattr(gr, "llm_called", False):
                    n_llm_calls += 1
                if getattr(gr, "is_unknown", False):
                    n_llm_unknown += 1
                if getattr(gr, "technical_failure", False):
                    n_grader_failed += 1
                    return {"status": "grader_failed", "correct": None}
                n_scored += 1
                ok = bool(getattr(gr, "correct", False))
                if ok:
                    n_correct += 1
                return {"status": "correct" if ok else "incorrect", "correct": 1 if ok else 0}

            outcomes = list(await asyncio.gather(*[_grade_one(t) for t in responses]))
            for _ in range(n_student_failed):
                outcomes.append({"status": "student_failed", "correct": None})

            p_pre = (n_correct / float(n_scored)) if n_scored > 0 else 0.0
            n_corr_16 = (
                n_correct
                if n_scored == 16
                else max(0, min(16, int(round(p_pre * 16.0))))
            )
            _, b_val = difficulty_from_solve_count(n_corr_16, 16)
            w_val = wnorm_weight(n_corr_16)

            item_doc = {
                "source_id": sid,
                "variant_id": vid,
                "key_hash": _item_key_hash(sid, vid),
                "line": str(item["line"]),
                "tier": str(item["tier"]),
                "k_samples": int(k_samples),
                "chunk_n": int(chunk_n),
                "n_student_attempts": n_student_attempts,
                "n_student_failed": n_student_failed,
                "n_llm_calls": n_llm_calls,
                "n_llm_unknown": n_llm_unknown,
                "n_grader_failed": n_grader_failed,
                "n_scored": n_scored,
                "n_correct": n_correct,
                "n_correct_hybrid": n_corr_16,
                "p_pre": float(p_pre),
                "old_p_pre": float(item["old_p_pre"]),
                "b": float(b_val),
                "w": float(w_val),
                "outcomes": outcomes,
            }

            async with write_lock:
                _append_jsonl_0600(ckpt_path, item_doc)
                records_by_key[(sid, vid)] = item_doc
                new_done += 1
                total_now = len(records_by_key)
                if total_now % 100 == 0 or total_now == len(items):
                    print(
                        f"[t056_pretest] done={total_now}/{len(items)}",
                        flush=True,
                    )

    await asyncio.gather(*[_run_item(i, it) for i, it in enumerate(todo)])

    ordered_records: list[dict[str, Any]] = []
    total_calls = 0
    total_failures = 0
    for it in items:
        key = (str(it["source_id"]), str(it["variant_id"]))
        rec = records_by_key[key]
        ordered_records.append(rec)
        # T-039 per-sample / per-call accounting: student attempts + Qwen4 LLM calls
        total_calls += int(rec.get("n_student_attempts", rec.get("k_samples", k_samples))) + int(
            rec.get("n_llm_calls", 0)
        )
        total_failures += int(rec.get("n_student_failed", 0)) + int(
            rec.get("n_grader_failed", 0)
        )

    fail_rate = (total_failures / float(total_calls)) if total_calls > 0 else 0.0
    summary = {
        "n_items": len(ordered_records),
        "calls": total_calls,
        "failures": total_failures,
        "fail_rate": fail_rate,
        "ckpt_path": str(ckpt_path),
    }
    _write_json_0600(pretest_dir / "pretest_run_meta.json", summary)
    return {
        "records": ordered_records,
        "records_by_key": records_by_key,
        **summary,
    }


def compare_pretest_vs_t049(
    *,
    new_records_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    t049_ckpt_candidates: Sequence[Path],
    intersection_492_ids: Sequence[str],
) -> dict[str, Any]:
    """Descriptive comparison vs T-049 (27B-judged bf16 pretest) on the 492-problem intersection."""
    t049_path: Optional[Path] = None
    for cand in t049_ckpt_candidates:
        if Path(cand).is_file():
            t049_path = Path(cand)
            break
    if t049_path is None:
        return {
            "t049_found": False,
            "note": "T-049 pretest checkpoint not found; descriptive comparison skipped (no gate).",
        }

    t049_map = load_pretest_ckpt(t049_path)
    inter_set = set(str(s) for s in intersection_492_ids)

    def _stats_for_line(line_name: str) -> dict[str, Any]:
        xs: list[float] = []
        ys: list[float] = []
        exact_eq = 0
        for (sid, vid), nrec in sorted(new_records_by_key.items()):
            if sid not in inter_set:
                continue
            if str(nrec.get("line")) != line_name:
                continue
            orec = t049_map.get((sid, vid))
            if orec is None:
                continue
            nv = float(nrec["p_pre"])
            ov = float(orec["p_pre"])
            xs.append(ov)
            ys.append(nv)
            if abs(nv - ov) < 1e-12:
                exact_eq += 1
        n = len(xs)
        if n == 0:
            return {"n_paired": 0}
        mean_t049 = sum(xs) / n
        mean_t056 = sum(ys) / n
        return {
            "n_paired": n,
            "mean_t049_27b": round(mean_t049, 6),
            "mean_t056_qwen4": round(mean_t056, 6),
            "mean_diff_t056_minus_t049": round(mean_t056 - mean_t049, 6),
            "pearson_r": round(_pearson(xs, ys), 6) if _pearson(xs, ys) is not None else None,
            "spearman_rho": round(_spearman(xs, ys), 6) if _spearman(xs, ys) is not None else None,
            "exact_equal_count": exact_eq,
        }

    return {
        "t049_found": True,
        "t049_ckpt_path": str(t049_path),
        "note": "Descriptive only (T-049 used 27B judge, T-056 uses Qwen4 judge; no gate threshold).",
        "selfbuilt_492": _stats_for_line("selfbuilt"),
        "author_492": _stats_for_line("author"),
    }
