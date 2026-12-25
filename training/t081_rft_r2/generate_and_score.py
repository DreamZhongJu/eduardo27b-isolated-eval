"""T-081 Stage 1: Complete runnable CLI for A7 on-policy generation, split-chunk posttest,
Qwen4 gate judging, hard filtering (with T-053 turn-level checks), descriptive split-half
on hard-qualified segments ONLY, and R2-sel / R2-rand freezing.

Fixes (Inbox #7 Items 1, 2, 4, 5, 6, 8, 10):
  - Runner preflight checks ONLY service readiness, /dev/shm, and /data storage/quota (NEVER idle GPUs).
  - Problem list verified by ``source_id`` set membership (zero overlap with A7 val / Dev-100 / Dev-500).
  - Cache key uses T-077 ``build_cache_key`` (binds weight, template, and prompt SHA-256).
  - Stop-on-failure rule: ``total_failures > max(10, total_calls * 0.01)``; resume seeds prior records.
  - Descriptive split-half uses ONLY segments that passed the full hard filter.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t077_state_sft.eval_a7_b3_dev100 import build_cache_key
from training.t081_rft_r2.a7_parity_slot import build_a7_parity_spec, run_a7_parity_slot
from training.t081_rft_r2.config import (
    A7_LOCKED_MERGED_MANIFEST_SHA256,
    LOCKED_TEACHER_PROMPT_SHA256,
    sha256_text,
    verify_a7_inference_parity,
)
from training.t081_rft_r2.filter_and_select import select_r2_datasets
from training.t081_rft_r2.prepare_problem_lists import verify_stage1_problem_ids
from training.t081_rft_r2.runtime_guards import TechFailureGuard, run_runner_preflight_guards
from training.t081_rft_r2.split_half_reliability import compute_split_half_reliability


def write_jsonl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def append_jsonl_0600(path: Path, rec: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_problems_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


async def run_stage1_async(
    args: argparse.Namespace,
    *,
    tutor_client: Optional[Any] = None,
    student_clients: Optional[Sequence[Any]] = None,
    qwen4_client: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    grader: Optional[Any] = None,
    gate_judge: Optional[Any] = None,
    preflight_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Run Stage 1 smoke or full generation + scoring + filtering + descriptive split-half."""
    parity = verify_a7_inference_parity()
    if not parity["ok"]:
        raise ValueError(f"A7 inference parity failed: {parity['errors']}")

    # Collect all service endpoints for runner preflight (checks readiness + storage + quota, NOT idle GPUs)
    sbases = [x.strip() for x in str(args.student_api_bases).split(",") if x.strip()]
    endpoints = [x for x in [str(args.tutor_api_base).strip(), str(args.qwen4_api_base).strip(), *sbases] if x]

    if preflight_fn is not None:
        pf = preflight_fn()
    else:
        pf = run_runner_preflight_guards(
            service_endpoints=endpoints,
            min_shm_free_gib=20.0,
            write_dirs=[args.run_dir],
        )
    if not pf.get("ok"):
        raise RuntimeError(f"STAGE1_PREFLIGHT_BLOCKED: {json.dumps(pf, sort_keys=True)}")

    run_dir = Path(args.run_dir)
    transcripts_path = run_dir / "transcripts" / "a7_r2_rollouts.jsonl"
    problems = _load_problems_jsonl(Path(args.train_problems_jsonl))

    # Strict source_id verification if problem-ids-json is provided
    if getattr(args, "problem_ids_json", ""):
        ids_meta = json.loads(Path(args.problem_ids_json).read_text(encoding="utf-8"))
        verify_stage1_problem_ids(
            [str(p["source_id"]) for p in problems],
            a7_val_ids=ids_meta.get("a7_val_ids") or [],
            dev100_ids=ids_meta.get("dev100_ids") or [],
            dev500_ids=ids_meta.get("dev500_ids") or [],
            expected_count=len(ids_meta["problem_ids"]) if ids_meta.get("problem_ids") else None,
        )

    if args.mode == "smoke":
        k = int(args.k_per_problem)
        n_probs_needed = max(1, (int(args.smoke_dialogues) + k - 1) // k)
        problems = sorted(problems, key=lambda p: str(p["source_id"]))[:n_probs_needed]
        slots: list[tuple[dict[str, Any], int]] = []
        for p in problems:
            for d_idx in range(k):
                if len(slots) < int(args.smoke_dialogues):
                    slots.append((p, d_idx))
    else:
        k = int(args.k_per_problem)
        slots = [
            (p, d_idx)
            for p in sorted(problems, key=lambda x: str(x["source_id"]))
            for d_idx in range(k)
        ]

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_dir, local_files_only=True, trust_remote_code=False
        )

    weight_sha = str(getattr(args, "a7_weight_sha256", "") or "").strip().lower()
    if len(weight_sha) != 64 or any(c not in "0123456789abcdef" for c in weight_sha):
        raise ValueError(
            f"MISSING_OR_INVALID_A7_WEIGHT_SHA256: got {weight_sha!r} (must be real measured 64-hex SHA-256)"
        )
    tmpl_sha = sha256_text(str(getattr(tokenizer, "chat_template", "") or "custom_tok"))
    prm_sha = LOCKED_TEACHER_PROMPT_SHA256

    expected_ck = {
        (str(p["source_id"]), int(d_idx)): build_cache_key(
            run_version=str(args.run_version),
            arm_id="A7",
            weight_sha256=weight_sha,
            template_sha256=tmpl_sha,
            prompt_sha256=prm_sha,
            history_policy="keep",
            source_id=str(p["source_id"]),
            dialogue_idx=int(d_idx),
        )
        for p, d_idx in slots
    }

    # Resume existing valid records bound to exact T-077 cache_key & seed TechFailureGuard
    existing: dict[tuple[str, int], dict[str, Any]] = {}
    if transcripts_path.is_file():
        for ln in transcripts_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            key = (str(r.get("source_id")), int(r.get("dialogue_idx", -1)))
            if key in expected_ck and str(r.get("cache_key") or "") == expected_ck[key]:
                existing[key] = r

    fail_guard = TechFailureGuard(max_rate=0.01, min_floor=10)
    for r in existing.values():
        fail_guard.record(int(r.get("calls", 0)), int(r.get("failures", 0)))
    fail_guard.assert_ok()

    todo = [
        (i, p, d_idx)
        for i, (p, d_idx) in enumerate(slots)
        if (str(p["source_id"]), int(d_idx)) not in existing
    ]

    if todo:
        from openai import AsyncOpenAI
        from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader, load_verified_author_gate_prompts
        from training.cs_bsp_t052.batch_n_clients import Qwen4BatchedGateJudge

        if tutor_client is None:
            tutor_client = AsyncOpenAI(base_url=args.tutor_api_base, api_key="EMPTY", timeout=600.0, max_retries=0)
        if student_clients is None:
            student_clients = [AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=300.0, max_retries=0) for u in sbases]
        if qwen4_client is None:
            qwen4_client = AsyncOpenAI(base_url=args.qwen4_api_base, api_key="EMPTY", timeout=300.0, max_retries=0)
        if grader is None:
            grader = Qwen4HybridGrader(
                client=qwen4_client, model=args.qwen4_model_name, semaphore=asyncio.Semaphore(24)
            )
        if gate_judge is None:
            gate_judge = Qwen4BatchedGateJudge(
                prompts=load_verified_author_gate_prompts(),
                client=qwen4_client,
                model=args.qwen4_model_name,
                num_votes=3,
                batch_n=True,
                semaphore=asyncio.Semaphore(24),
            )

        spec = build_a7_parity_spec(
            arm_id="A7",
            model_path=str(args.model_path or args.tokenizer_dir),
            tokenizer_path=str(args.tokenizer_dir),
            api_base=str(args.tutor_api_base),
            served_model_name=str(args.tutor_model_name),
        )

        sem = asyncio.Semaphore(int(args.concurrency))
        write_lock = asyncio.Lock()

        async def _worker(slot_i: int, prob: Mapping[str, Any], d_idx: int) -> None:
            async with sem:
                fail_guard.assert_ok()
                ck = expected_ck[(str(prob["source_id"]), int(d_idx))]
                rec = await run_a7_parity_slot(
                    arm_id="A7",
                    spec=spec,
                    prob=prob,
                    dialogue_idx=d_idx,
                    slot_idx=slot_i,
                    tutor_client=tutor_client,
                    student_clients=student_clients,
                    student_model=str(args.student_model_name),
                    grader=grader,
                    gate_judge=gate_judge,
                    tokenizer=tokenizer,
                    cache_key=ck,
                    include_author_track=False,
                )
                async with write_lock:
                    fail_guard.record(rec["calls"], rec["failures"])
                    append_jsonl_0600(transcripts_path, rec)
                    existing[(str(prob["source_id"]), int(d_idx))] = rec
                    fail_guard.assert_ok()

        await asyncio.gather(*[_worker(i, p, d) for i, p, d in todo])

    ordered_rows = [existing[(str(p["source_id"]), int(d))] for p, d in slots]
    total_calls = sum(int(r.get("calls", 0)) for r in ordered_rows)
    total_failures = sum(int(r.get("failures", 0)) for r in ordered_rows)
    n_tech_failed_dlgs = sum(1 for r in ordered_rows if r.get("tech_failed"))

    sel = select_r2_datasets(ordered_rows, seed=int(args.seed), tokenizer=tokenizer)
    sel_sha = write_jsonl_0600(run_dir / "frozen" / "r2_sel_dialogues.jsonl", sel["r2_sel"])
    rand_sha = write_jsonl_0600(run_dir / "frozen" / "r2_rand_dialogues.jsonl", sel["r2_rand"])

    # Descriptive split-half reliability ONLY on segments that passed the FULL hard filter (Inbox #7 Item 6)
    by_p: dict[str, list[dict[str, Any]]] = {}
    for r in sel["hard_qualified_rows"]:
        by_p.setdefault(str(r["source_id"]), []).append(r)
    pair_rows: list[dict[str, Any]] = []
    for sid in sorted(by_p.keys()):
        segs = sorted(by_p[sid], key=lambda x: int(x.get("dialogue_idx", 0)))
        if len(segs) >= 2:
            pair_rows.extend(segs[:2])
    desc_split_half = compute_split_half_reliability(pair_rows, n_bootstrap=1000, seed=int(args.seed))
    desc_split_half["descriptive_only"] = True
    desc_split_half["source_pool"] = "hard_qualified_only"

    summary = {
        "mode": str(args.mode),
        "run_version": str(args.run_version),
        "k_per_problem": int(args.k_per_problem),
        "n_slots_planned": len(slots),
        "n_slots_completed": len(ordered_rows),
        "n_resumed_slots": len(slots) - len(todo),
        "n_tech_failed_dialogues": n_tech_failed_dlgs,
        "calls": total_calls,
        "failures": total_failures,
        "fail_rate": round(total_failures / total_calls, 6) if total_calls else 0.0,
        "failure_guard": fail_guard.to_dict(),
        "r2_sel_dialogues_sha256": sel_sha,
        "r2_rand_dialogues_sha256": rand_sha,
        "selection_summary": sel["summary"],
        "a7_qualified_split_half_descriptive": desc_split_half,
    }
    sum_path = run_dir / "frozen" / f"stage1_{args.mode}_summary.json"
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def build_stage1_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="T-081 Stage 1: A7 on-policy rollout + split-chunk posttest + gate + R2 freeze"
    )
    ap.add_argument("--mode", choices=("smoke", "full", "filter-only"), required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--train-problems-jsonl", required=True)
    ap.add_argument("--problem-ids-json", default="")
    ap.add_argument("--run-version", default="t081_stage1_v1")
    ap.add_argument("--a7-weight-sha256", default="")
    ap.add_argument("--k-per-problem", type=int, default=4, choices=(2, 4))
    ap.add_argument("--smoke-dialogues", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--tutor-api-base", default="")
    ap.add_argument("--tutor-model-name", default="tutor-a7-cs-bsp-27b-sft")
    ap.add_argument("--qwen4-api-base", default="")
    ap.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    ap.add_argument("--student-api-bases", default="")
    ap.add_argument("--student-model-name", default="student-8b")
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--concurrency", type=int, default=32)
    return ap


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    tutor_client: Optional[Any] = None,
    student_clients: Optional[Sequence[Any]] = None,
    qwen4_client: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    grader: Optional[Any] = None,
    gate_judge: Optional[Any] = None,
    preflight_fn: Optional[Any] = None,
) -> int:
    ap = build_stage1_parser()
    args = ap.parse_args(argv)

    parity = verify_a7_inference_parity()
    if not parity["ok"]:
        print("ERROR: A7 inference parity check failed:", parity["errors"])
        return 2

    run_dir = Path(args.run_dir)
    if args.mode == "filter-only":
        if tokenizer is None:
            tok_dir = str(getattr(args, "tokenizer_dir", "") or "").strip()
            if not tok_dir:
                raise ValueError("FILTER_ONLY_MISSING_TOKENIZER_DIR: --tokenizer-dir is required in filter-only mode")
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                tok_dir, local_files_only=True, trust_remote_code=False
            )
        refilter_dir = run_dir / "frozen_refilter"
        if refilter_dir.exists():
            raise FileExistsError(
                f"FILTER_ONLY_REFUSED_OVERWRITE: {refilter_dir} already exists (never overwrites frozen/)"
            )
        src = run_dir / "transcripts" / "a7_r2_rollouts.jsonl"
        rows = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
        sel = select_r2_datasets(rows, seed=int(args.seed), tokenizer=tokenizer)
        sel_sha = write_jsonl_0600(refilter_dir / "r2_sel_dialogues.jsonl", sel["r2_sel"])
        rand_sha = write_jsonl_0600(refilter_dir / "r2_rand_dialogues.jsonl", sel["r2_rand"])
        summary = {
            **sel["summary"],
            "r2_sel_dialogues_sha256": sel_sha,
            "r2_rand_dialogues_sha256": rand_sha,
            "output_dir": str(refilter_dir),
        }
        (refilter_dir / "stage1_filter_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        print("status: STAGE1_FILTER_DONE")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"n_selected_problems: {summary['n_selected_problems']}")
        print(f"r2_sel_dialogues_sha256: {sel_sha}")
        print(f"r2_rand_dialogues_sha256: {rand_sha}")
        return 0

    summary = asyncio.run(
        run_stage1_async(
            args,
            tutor_client=tutor_client,
            student_clients=student_clients,
            qwen4_client=qwen4_client,
            tokenizer=tokenizer,
            grader=grader,
            gate_judge=gate_judge,
            preflight_fn=preflight_fn,
        )
    )
    print(f"status: STAGE1_{str(args.mode).upper()}_DONE")
    print("rc: 0")
    print(f"calls: {summary['calls']}")
    print(f"failures: {summary['failures']}")
    print(f"n_slots_completed: {summary['n_slots_completed']}")
    print(f"n_selected_problems: {summary['selection_summary']['n_selected_problems']}")
    print(f"r2_sel_dialogues_sha256: {summary['r2_sel_dialogues_sha256']}")
    print(f"r2_rand_dialogues_sha256: {summary['r2_rand_dialogues_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
