"""Stage 1 item 1: spines for the 1,389-problem pool with Qwen4 (GPU 0-1), then stop.

Spines use the T-060 locked prompt and call policy unchanged (``qwen4_calls.run_spines``):
Qwen4 with thinking on, at most 4 tries, final answer checked by the author grade function.
Only counts and ids are printed; spines stay on Pro 5000 in ``0600`` files.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.metadata as im
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t059_graph_probe.vendor_loader import VENDOR_SHA256, vendor_sha256
from training.t060_student_graph import qwen4_calls as qc
from training.t060_student_graph import student_graph as sg
from training.t061_graph_rl import hyperparams as hp
from training.t061_graph_rl import pool_guard as pg

POOL_EXPECTED = 1389
SPINE_DROP_STOP = 0.20
GRADER_PINS = {"math-verify": "0.8.0", "latex2sympy2-extended": "1.10.2"}


class Stage1Stop(RuntimeError):
    pass


def check_prompts_and_vendor() -> dict[str, str]:
    texts = sg.assert_prompts_intact()
    got = vendor_sha256()
    if got != VENDOR_SHA256:
        raise Stage1Stop(f"vendored GraphGPO sha256 mismatch: {got}")
    return {name: sg.sha256_bytes(text.encode()) for name, text in texts.items()}


def check_grader_versions() -> dict[str, str]:
    out = {}
    for pkg, want in GRADER_PINS.items():
        got = im.version(pkg)
        if got != want:
            raise Stage1Stop(f"{pkg} {got} != {want}")
        out[pkg] = got
    return out


def load_pool(ids_path: Path, parquet_path: Path) -> tuple[list[str], list[tuple[str, str, str]]]:
    ids = []
    for rec in pg_pool_ids(ids_path):
        ids.append(str(rec["source_id"]))
    if len(ids) != POOL_EXPECTED or len(set(ids)) != POOL_EXPECTED:
        raise Stage1Stop(f"pool ids {len(ids)} (unique {len(set(ids))}) != {POOL_EXPECTED}")
    import pyarrow.parquet as pq

    pg.guard_paths([parquet_path])
    col = pq.ParquetFile(str(parquet_path)).read(columns=["extra_info"]).column(0).to_pylist()
    rows = []
    for e in col:
        sid = str((e or {}).get("source_id") or "")
        prob = str((e or {}).get("problem") or "")
        ans = str((e or {}).get("answer") or "")
        if not sid or not prob or not ans:
            raise Stage1Stop(f"empty id/problem/answer for a pool row: {sid or '<no id>'}")
        rows.append((sid, prob, ans))
    if {r[0] for r in rows} != set(ids):
        raise Stage1Stop("pool_ids.jsonl and the filtered train.parquet disagree")
    if len(rows) != POOL_EXPECTED:
        raise Stage1Stop(f"parquet rows {len(rows)} != {POOL_EXPECTED}")
    return ids, rows


def pg_pool_ids(path: Path) -> list[dict[str, Any]]:
    pg.guard_paths([path])
    out = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def spine_stats(records: Mapping[str, Mapping[str, Any]],
                wanted: Sequence[str]) -> dict[str, Any]:
    subset = {sid: records[sid] for sid in wanted if sid in records}
    outcomes: Counter = Counter()
    calls = 0
    for rec in subset.values():
        outs = list(rec.get("outcomes") or [])
        outcomes.update(outs)
        calls += len(outs)
    dropped = sum(1 for r in subset.values() if r.get("spine") is None)
    n = len(subset)
    return {
        "problems": n,
        "calls": calls,
        "outcomes": dict(outcomes),
        "dropped": dropped,
        "drop_rate": (dropped / n) if n else 1.0,
        "missing": len(set(wanted) - set(subset)),
    }


def precheck(pool_ids_path: Path, parquet: Path, *, versions: bool) -> dict[str, Any]:
    info = {"prompts": check_prompts_and_vendor()}
    if versions:
        info["graders"] = check_grader_versions()
    ids, rows = load_pool(pool_ids_path, parquet)
    info["problems"] = len(rows)
    return info


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-061 Stage 1 item 1 spine generation (GPU 0-1)")
    ap.add_argument("--base", type=Path, default=hp.BASE)
    ap.add_argument("--run-dir", type=Path, default=hp.RUN_DIR)
    ap.add_argument("--pool-ids", type=Path, default=None)
    ap.add_argument("--train-parquet", type=Path, default=None)
    ap.add_argument("--spine-jsonl", type=Path, default=None)
    ap.add_argument("--qwen4-base-url", default=None)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--precheck-only", action="store_true")
    a = ap.parse_args(argv)

    run_dir = Path(a.run_dir)
    pool_ids = Path(a.pool_ids) if a.pool_ids else run_dir / "pool" / "pool_ids.jsonl"
    parquet = Path(a.train_parquet) if a.train_parquet else run_dir / "data" / "train.parquet"
    spine_jsonl = Path(a.spine_jsonl) if a.spine_jsonl else run_dir / "spines" / "spines.jsonl"
    try:
        info = precheck(pool_ids, parquet, versions=not a.precheck_only)
    except (Stage1Stop, OSError, ValueError) as exc:
        print("status: FAIL", flush=True)
        print("rc: 2", flush=True)
        print("failures: 1", flush=True)
        print(f"stop: {type(exc).__name__}: {exc}", flush=True)
        return 2
    print(f"precheck: {json.dumps(info, sort_keys=True)}", flush=True)
    if a.precheck_only:
        print("status: OK", flush=True)
        print("rc: 0", flush=True)
        print(f"calls: {info['problems']}", flush=True)
        print("failures: 0", flush=True)
        return 0
    if not a.qwen4_base_url:
        print("status: FAIL", flush=True)
        print("rc: 2", flush=True)
        print("failures: 1", flush=True)
        print("stop: --qwen4-base-url is required unless --precheck-only", flush=True)
        return 2

    ids, rows = load_pool(pool_ids, parquet)
    problems = [{"source_id": sid, "problem": prob, "answer": ans} for sid, prob, ans in rows]
    tmpl = sg.prompt_text("spine_prompt.txt")
    chat = qc.make_openai_chat(a.qwen4_base_url)
    grade = qc.author_grade_fn()
    spine_jsonl.parent.mkdir(parents=True, exist_ok=True)
    recs = asyncio.run(qc.run_spines(
        chat, tmpl, problems, grade, spine_jsonl,
        prompt_sha=sg.PROMPT_SHA256["spine_prompt.txt"], concurrency=a.concurrency,
    ))
    st = spine_stats(recs, ids)
    print(f"spine_stats: {json.dumps(st, sort_keys=True)}", flush=True)
    print(f"spine_jsonl: {spine_jsonl}", flush=True)
    rc = 0
    if st["missing"] or st["drop_rate"] > SPINE_DROP_STOP:
        print(f"stop: spine drop_rate {st['drop_rate']:.4f} > {SPINE_DROP_STOP}"
              f" or missing {st['missing']}", flush=True)
        rc = 3
    print(f"status: {'OK' if rc == 0 else 'FAIL'}", flush=True)
    print(f"rc: {rc}", flush=True)
    print(f"calls: {st['calls']}", flush=True)
    print(f"failures: {st['dropped']}", flush=True)
    print(f"spine_problems: {st['problems']}", flush=True)
    print(f"spine_drop_rate: {st['drop_rate']:.4f}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
