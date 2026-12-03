"""Stage 3 Step 0: 600-vote 5-field judge replay on Stage 2 smoke transcripts.

Runs 5 repeats x 3 votes (= 15 votes) per smoke dialogue (40 * 15 = 600 votes)
on the live Qwen3.6-27B judge server, evaluates every raw output through BOTH
legacy_parse_5field_judge_response and parse_5field_judge_detailed, and enforces:
  1. new parser per-vote failure rate <= 1% (max 6 / 600 votes);
  2. 100% parity with legacy parser on every field the legacy parser accepted.
Raw failed votes are stored strictly locally in run_dir (never printed).
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Optional

from training.headroom_test.followup_judge import (
    FAILURE_CATEGORIES,
    FIVE_FIELDS,
    _SENTINEL_FAIL,
    judge_dialogue_5fields,
    legacy_parse_5field_judge_response,
    parse_5field_judge_detailed,
)


def load_smoke_transcripts_for_replay(
    smoke_run_dir: Path,
    problem_lookup: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Load smoke transcripts from ``smoke_run_dir/transcripts/*.jsonl`` with ground-truth problem/answer."""
    tdir = smoke_run_dir / "transcripts"
    if not tdir.is_dir():
        raise FileNotFoundError(f"Missing smoke transcripts dir: {tdir}")
    rows: list[dict[str, Any]] = []
    for p in sorted(tdir.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                raw = ln.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                sid = str(obj["source_id"])
                if sid not in problem_lookup:
                    raise KeyError(f"source_id {sid!r} not found in val.parquet lookup")
                meta = problem_lookup[sid]
                rows.append(
                    {
                        "condition": str(obj["condition"]),
                        "source_id": sid,
                        "dialogue_idx": int(obj["dialogue_idx"]),
                        "messages": list(obj["messages"]),
                        "problem": str(meta["problem"]),
                        "answer": str(meta["answer"]),
                    }
                )
    return rows


def evaluate_replay_raw_votes(
    raw_votes: list[dict[str, Any]],
    *,
    max_fail_rate: float = 0.01,
) -> dict[str, Any]:
    """Compare legacy vs new parser across raw replay votes and enforce Step-0 gates."""
    total_votes = len(raw_votes)
    new_failed_votes = 0
    legacy_failed_votes = 0
    legacy_field_comparisons = 0
    parity_mismatches = 0
    fail_categories = {c: 0 for c in FAILURE_CATEGORIES}
    field_failed_votes = {f: 0 for f in FIVE_FIELDS}
    raw_failures: list[dict[str, Any]] = []

    for idx, rv in enumerate(raw_votes):
        raw_txt = rv.get("raw_response")
        fin = rv.get("finish_reason")
        old_res = legacy_parse_5field_judge_response(raw_txt)
        new_det = parse_5field_judge_detailed(raw_txt, finish_reason=fin)
        new_res = new_det["fields"]

        if any(old_res[f] == _SENTINEL_FAIL for f in FIVE_FIELDS):
            legacy_failed_votes += 1
        if not new_det["ok"]:
            new_failed_votes += 1
            cat = new_det["fail_category"] or "json_error"
            fail_categories[cat] = fail_categories.get(cat, 0) + 1
            raw_failures.append(
                {
                    "vote_global_idx": idx,
                    "condition": rv.get("condition"),
                    "source_id": rv.get("source_id"),
                    "dialogue_idx": rv.get("dialogue_idx"),
                    "repeat_idx": rv.get("repeat_idx"),
                    "vote_idx": rv.get("vote_idx"),
                    "finish_reason": fin,
                    "fail_category": cat,
                    "missing_fields": new_det["missing_fields"],
                    "invalid_fields": new_det["invalid_fields"],
                    "raw_response": raw_txt,
                }
            )
        for f in FIVE_FIELDS:
            if new_res[f] == _SENTINEL_FAIL:
                field_failed_votes[f] += 1
            if old_res[f] != _SENTINEL_FAIL:
                legacy_field_comparisons += 1
                if new_res[f] != old_res[f]:
                    parity_mismatches += 1

    fail_rate = (new_failed_votes / total_votes) if total_votes else 1.0
    parity_ok = parity_mismatches == 0
    passed = bool(total_votes > 0 and fail_rate <= max_fail_rate and parity_ok)
    return {
        "passed": passed,
        "total_votes": total_votes,
        "new_failed_votes": new_failed_votes,
        "new_fail_rate": fail_rate,
        "legacy_failed_votes": legacy_failed_votes,
        "legacy_fail_rate": (legacy_failed_votes / total_votes) if total_votes else 0.0,
        "legacy_field_comparisons": legacy_field_comparisons,
        "parity_mismatches": parity_mismatches,
        "parity_ok": parity_ok,
        "failure_categories": fail_categories,
        "field_failed_votes": field_failed_votes,
        "raw_failures": raw_failures,
    }


async def run_600_vote_replay(
    *,
    smoke_items: list[dict[str, Any]],
    judge_client: Any,
    judge_model: str,
    strip_teacher_controls_fn: Any,
    condition_assume_thinking: dict[str, bool],
    repeats: int = 5,
    votes_per_repeat: int = 3,
    semaphore: Optional[asyncio.Semaphore] = None,
    max_fail_rate: float = 0.01,
    failures_out_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Execute 600-vote replay against live 27B server and evaluate new vs old parsers."""
    sem = semaphore or asyncio.Semaphore(32)

    async def _one(item: dict[str, Any], rep: int) -> list[dict[str, Any]]:
        assume_th = bool(condition_assume_thinking.get(item["condition"], True))
        judge_msgs = [
            {
                **m,
                "content": strip_teacher_controls_fn(
                    m.get("content") or "", assume_thinking=assume_th
                ),
            }
            if m.get("role") == "assistant"
            else m
            for m in item["messages"]
        ]
        res = await judge_dialogue_5fields(
            messages=judge_msgs,
            problem=item["problem"],
            answer=item["answer"],
            client=judge_client,
            model=judge_model,
            num_votes=votes_per_repeat,
            temperature=0.6,
            max_tokens=2048,
            semaphore=sem,
            return_raw_votes=True,
        )
        out: list[dict[str, Any]] = []
        for rv in res.get("raw_votes", []):
            out.append(
                {
                    "condition": item["condition"],
                    "source_id": item["source_id"],
                    "dialogue_idx": item["dialogue_idx"],
                    "repeat_idx": rep,
                    **rv,
                }
            )
        return out

    nested = await asyncio.gather(
        *[_one(item, rep) for item in smoke_items for rep in range(repeats)]
    )
    all_raw = [rv for sub in nested for rv in sub]
    summary = evaluate_replay_raw_votes(all_raw, max_fail_rate=max_fail_rate)
    raw_failures = summary.pop("raw_failures", [])
    if failures_out_path is not None and raw_failures:
        failures_out_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(failures_out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for rf in raw_failures:
                f.write(json.dumps(rf, ensure_ascii=False, separators=(",", ":")) + "\n")
    return summary
