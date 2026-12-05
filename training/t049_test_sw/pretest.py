"""bf16 pretest runner & old-vs-new calibration summary for T-049.

Reuses author's ``_SOLVE_PROMPT`` (temperature=0.6, max_tokens=1024, k=16)
and T-035/kit-v19's ``HybridGrader`` (math-verify 0.8.0 + Qwen3.6-27B bf16).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.routeA_reward.rasch import difficulty_from_solve_count
from training.routeA_reward.simple_reward import wnorm_weight

AUTHOR_SOLVE_PROMPT = (
    "Solve the following math problem step by step. Put your final answer in \\boxed{{}}.\n\n"
    "Problem: {problem}"
)
PRETEST_K_SAMPLES: int = 16
PRETEST_TEMPERATURE: float = 0.6
PRETEST_MAX_TOKENS: int = 1024


def _item_key_hash(source_id: str, variant_id: str) -> str:
    return hashlib.sha256(f"{source_id}::{variant_id}".encode("utf-8")).hexdigest()[:24]


def _write_json_0600(path: Path, obj: Any) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _append_jsonl_0600(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=True, separators=(",", ":")) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line)


def build_pretest_items(matched_problems: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build flat pretest item list for all matched selfbuilt variants + author transfer."""
    items: list[dict[str, Any]] = []
    for prob in matched_problems:
        sid = str(prob["source_id"])
        for v in prob["selfbuilt_variants"]:
            items.append(
                {
                    "source_id": sid,
                    "variant_id": str(v["variant_id"]),
                    "line": "selfbuilt",
                    "tier": str(v["tier"]),
                    "problem": str(v["problem"]),
                    "answer": str(v["answer"]),
                    "old_p_pre": float(v["old_p_pre"]),
                    "old_n_correct": int(v["old_n_correct"]),
                }
            )
        au = prob["author_variant"]
        items.append(
            {
                "source_id": sid,
                "variant_id": "author_transfer",
                "line": "author",
                "tier": "author",
                "problem": str(au["problem"]),
                "answer": str(au["answer"]),
                "old_p_pre": float(au["old_p_pre"]),
                "old_n_correct": None,
            }
        )
    return items


def load_pretest_ckpt(ckpt_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return done
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            done[(str(rec["source_id"]), str(rec["variant_id"]))] = rec
    return done


async def _sample_student_pretest_once(
    client: Any,
    model: str,
    msgs: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    sem: Optional[asyncio.Semaphore],
) -> Optional[str]:
    for attempt in range(1, 5):
        try:
            kwargs = {
                "model": model,
                "messages": msgs,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            }
            if sem is not None:
                async with sem:
                    resp = await client.chat.completions.create(**kwargs)
            else:
                resp = await client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""
        except Exception:
            if attempt < 4:
                await asyncio.sleep(min(16.0, float(2 ** (attempt - 1))))
    return None


async def run_bf16_pretest_async(
    *,
    items: Sequence[Mapping[str, Any]],
    pretest_dir: Path,
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    k_samples: int = PRETEST_K_SAMPLES,
    temperature: float = PRETEST_TEMPERATURE,
    max_tokens: int = PRETEST_MAX_TOKENS,
    item_concurrency: int = 32,
    student_concurrency: int = 256,
    student_sampler: Optional[Callable[[list[dict[str, str]]], Any]] = None,
) -> dict[str, Any]:
    """Run resumable bf16 pretest on all items and grade with HybridGrader."""
    items_dir = pretest_dir / "items"
    ckpt_path = pretest_dir / "pretest_ckpt.jsonl"
    items_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    existing = load_pretest_ckpt(ckpt_path)
    ckpt_lock = asyncio.Lock()
    item_sem = asyncio.Semaphore(max(1, item_concurrency))
    student_sem = asyncio.Semaphore(max(1, student_concurrency))

    async def _run_one(idx: int, item: Mapping[str, Any]) -> dict[str, Any]:
        sid = str(item["source_id"])
        vid = str(item["variant_id"])
        key = (sid, vid)
        if key in existing:
            return existing[key]

        async with item_sem:
            s_client = student_clients[idx % len(student_clients)]
            msgs = [
                {
                    "role": "user",
                    "content": AUTHOR_SOLVE_PROMPT.format(problem=item["problem"]),
                }
            ]

            async def _sample_one() -> Optional[str]:
                if student_sampler is not None:
                    return await student_sampler(msgs)
                return await _sample_student_pretest_once(
                    s_client,
                    student_model,
                    msgs,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    sem=student_sem,
                )

            texts = await asyncio.gather(*[_sample_one() for _ in range(k_samples)])
            n_student_failed = 0
            n_llm_calls = 0
            n_llm_unknown = 0
            n_grader_failed = 0
            n_correct = 0
            n_scored = 0

            async def _grade_one(txt: Optional[str]) -> dict[str, Any]:
                nonlocal n_student_failed, n_llm_calls, n_llm_unknown, n_grader_failed, n_correct, n_scored
                if txt is None:
                    n_student_failed += 1
                    return {"status": "student_failed", "correct": None}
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

            outcomes = list(await asyncio.gather(*[_grade_one(t) for t in texts]))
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
                "line": str(item["line"]),
                "tier": str(item["tier"]),
                "k_samples": k_samples,
                "n_scored": n_scored,
                "n_correct": n_correct,
                "n_correct_hybrid": n_corr_16,
                "p_pre": p_pre,
                "old_p_pre": float(item["old_p_pre"]),
                "b": float(b_val),
                "w": float(w_val),
                "responses": [
                    {"idx": i, "text": t, **out}
                    for i, (t, out) in enumerate(zip(texts, outcomes))
                ],
            }
            item_file = items_dir / f"{_item_key_hash(sid, vid)}.json"
            _write_json_0600(item_file, item_doc)

            summary_rec = {
                "source_id": sid,
                "variant_id": vid,
                "line": str(item["line"]),
                "tier": str(item["tier"]),
                "k_samples": k_samples,
                "n_scored": n_scored,
                "n_correct": n_correct,
                "n_correct_hybrid": n_corr_16,
                "p_pre": float(p_pre),
                "old_p_pre": float(item["old_p_pre"]),
                "old_n_correct": item.get("old_n_correct"),
                "b": float(b_val),
                "w": float(w_val),
                "student_calls": k_samples,
                "student_failed": n_student_failed,
                "grader_llm_calls": n_llm_calls,
                "grader_llm_unknown": n_llm_unknown,
                "grader_tech_failed": n_grader_failed,
            }
            async with ckpt_lock:
                if key not in existing:
                    _append_jsonl_0600(ckpt_path, summary_rec)
                    existing[key] = summary_rec
            return summary_rec

    results = await asyncio.gather(*[_run_one(i, it) for i, it in enumerate(items)])
    total_student_calls = sum(int(r["student_calls"]) for r in results)
    total_student_failed = sum(int(r["student_failed"]) for r in results)
    total_grader_calls = sum(int(r["grader_llm_calls"]) for r in results)
    total_grader_failed = sum(int(r["grader_tech_failed"]) for r in results)
    total_calls = total_student_calls + total_grader_calls
    total_failures = total_student_failed + total_grader_failed

    return {
        "records": results,
        "calls": total_calls,
        "failures": total_failures,
        "student_calls": total_student_calls,
        "student_failed": total_student_failed,
        "grader_llm_calls": total_grader_calls,
        "grader_tech_failed": total_grader_failed,
        "tech_fail_rate": (total_failures / float(total_calls)) if total_calls > 0 else 0.0,
        "comparison": summarize_pretest_vs_old(results),
    }


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    if dx <= 0.0 or dy <= 0.0:
        return None
    return num / math.sqrt(dx * dy)


def _ranks(vals: Sequence[float]) -> list[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    return _pearson(_ranks(xs), _ranks(ys))


def _compare_group(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not recs:
        return {
            "n_items": 0,
            "old_mean": None,
            "new_mean": None,
            "mean_diff": None,
            "pearson_r": None,
            "spearman_rho": None,
            "max_abs_diff": None,
            "exact_match_count": 0,
        }
    olds = [float(r["old_p_pre"]) for r in recs]
    news = [float(r["p_pre"]) for r in recs]
    diffs = [n - o for n, o in zip(news, olds)]
    exact = sum(1 for n, o in zip(news, olds) if abs(n - o) < 1e-9)
    return {
        "n_items": len(recs),
        "old_mean": sum(olds) / len(olds),
        "new_mean": sum(news) / len(news),
        "mean_diff": sum(diffs) / len(diffs),
        "pearson_r": _pearson(olds, news),
        "spearman_rho": _spearman(olds, news),
        "max_abs_diff": max(abs(d) for d in diffs),
        "exact_match_count": exact,
    }


def summarize_pretest_vs_old(pretest_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize bf16 pretest vs historical fp16/author pretest across lines and tiers."""
    sb_all = [r for r in pretest_records if r.get("line") == "selfbuilt"]
    au_all = [r for r in pretest_records if r.get("line") == "author"]
    out: dict[str, Any] = {
        "selfbuilt_all": _compare_group(sb_all),
        "author_transfer": _compare_group(au_all),
    }
    for tier in ("easy", "medium", "hard"):
        out[f"selfbuilt_{tier}"] = _compare_group(
            [r for r in sb_all if r.get("tier") == tier]
        )
    return out
