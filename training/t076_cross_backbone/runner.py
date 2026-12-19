"""T-076 interleaved Dev-100 runner for Stage 1 smoke (7 x 3 = 21) and Stage 2 full (7 x 100 x 4 = 2,800).

Design guarantees:
  - Matches T-070 `stage1_runner.py:234-245` exact dataset + frozen pretest loading & `Qwen4HybridGrader(client=..., model=...)`.
  - Interleaves arms per problem with deterministic rotation (`qwen38_eduardo_group` then `qwen36_group`).
  - Uses real non-empty `messages` for isolation check, cache digest, telemetry, and omit-teacher posttest.
  - Preserves per-(hw_key, sample_idx) posttest outcomes for both Tiered-HW and Eduardo-HW lines.
  - Reconciles RAW records BEFORE dedup/overwrite; stops dispatching immediately if any arm exceeds 1% tech failure rate.
  - Resumable slot-level JSONL (`0600` perms); rejects tampered/mismatched cache entries and only fills missing keys.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    PRO5000_BASE,
    assert_no_forbidden_stage01_path,
)
from training.t070_csbsp_supplement.stage1_runner import (
    _append_jsonl_0600,
    _write_jsonl_0600_atomic,
)
from training.t070_csbsp_supplement.stats import MAX_TECH_FAIL_RATE
from training.t076_cross_backbone.arm_configs import (
    T076_ALL_ARMS,
    T076_DEFAULT_MODEL_PATHS,
    T076_GROUP1_ARMS,
    T076_GROUP2_ARMS,
    T076_RUN_ROOT,
    T076_RUN_VERSION,
    T076_SERVED_MODEL_NAMES,
    build_all_t076_arm_specs,
    export_t076_locked_manifest,
)
from training.t076_cross_backbone.gpu_budget import estimate_t076_budget
from training.t076_cross_backbone.rollout_and_cache import (
    TelemetryClientProxy,
    build_cache_binding,
    build_expected_hw_keys_for_problem,
    run_t076_dialogue_with_telemetry,
    run_t076_posttest_standard_with_samples,
    summarize_classroom_telemetry,
    validate_cached_slot,
    verify_served_model_identity,
)
from training.t076_cross_backbone.stats import compute_t076_full_report
from training.t076_cross_backbone.weight_locks import (
    probe_template_serialization,
    verify_frozen_pretest_ckpt,
    verify_teacher_weight_lock,
)

STAGE1_SMOKE_PROBLEM_COUNT = 3
STAGE1_SMOKE_ROLLOUTS_PER_PROBLEM = 1
STAGE2_FULL_ROLLOUTS_PER_PROBLEM = 4


def build_interleaved_schedule(
    problem_ids: Sequence[str],
    arms: Sequence[str],
    rollouts_per_problem: int,
) -> list[dict[str, Any]]:
    """Pre-schedule (problem_id, arm_id, rollout_idx) interleaved by problem with rotated arm order."""
    n_arms = len(arms)
    if n_arms == 0:
        return []
    schedule: list[dict[str, Any]] = []
    for p_idx, pid in enumerate(problem_ids):
        for r_idx in range(int(rollouts_per_problem)):
            rot = (p_idx + r_idx) % n_arms
            rotated_arms = list(arms[rot:]) + list(arms[:rot])
            for arm_id in rotated_arms:
                schedule.append(
                    {
                        "problem_id": str(pid),
                        "arm_id": str(arm_id),
                        "rollout_idx": int(r_idx),
                        "problem_order_idx": p_idx,
                    }
                )
    return schedule


def load_valid_cached_slots(
    path: Path,
    *,
    expected_bindings: Mapping[tuple[str, str, int], Mapping[str, Any]],
    expected_hw_keys_by_problem: Optional[Mapping[str, Sequence[str]]] = None,
    k_samples: int = 16,
) -> tuple[dict[tuple[str, str, int], dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load existing JSONL slots, returning (valid_by_slot, rejected_list, raw_valid_records)."""
    valid: dict[tuple[str, str, int], dict[str, Any]] = {}
    rejected: list[dict[str, Any]] = []
    raw_valid: list[dict[str, Any]] = []
    if not path.is_file():
        return valid, rejected, raw_valid

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except Exception as exc:
                rejected.append({"line": line_no, "slot": None, "reason": f"invalid_json:{exc}"})
                continue
            pid = str(rec.get("problem_id", ""))
            aid = str(rec.get("arm_id", ""))
            ridx = int(rec.get("rollout_idx", -1))
            slot = (pid, aid, ridx)
            exp = expected_bindings.get(slot)
            if exp is None:
                rejected.append({"line": line_no, "slot": list(slot), "reason": "unexpected_slot"})
                continue
            exp_hws = expected_hw_keys_by_problem.get(pid) if expected_hw_keys_by_problem is not None else None
            ok, reason = validate_cached_slot(
                rec, exp, expected_hw_keys=exp_hws, k_samples=k_samples, check_conversation_digest=True
            )
            if not ok:
                rejected.append({"line": line_no, "slot": list(slot), "reason": reason})
                continue
            if int(rec.get("failures", 0)) > 0:
                rejected.append({"line": line_no, "slot": list(slot), "reason": "prior_tech_failure"})
                continue
            raw_valid.append(rec)
            if slot not in valid:
                valid[slot] = rec
    return valid, rejected, raw_valid


def select_group_arms(group: str) -> tuple[str, ...]:
    if group == "qwen38_eduardo_group":
        return T076_GROUP1_ARMS
    if group == "qwen36_group":
        return T076_GROUP2_ARMS
    if group == "all":
        return T076_ALL_ARMS
    raise ValueError(f"Unknown group: {group!r}")


async def execute_group_run(
    *,
    mode: str,
    group: str,
    run_dir: Path,
    problems: Sequence[Mapping[str, Any]],
    rollouts_per_prob: int,
    tokenizers: Mapping[str, Any],
    weight_locks: Mapping[str, Mapping[str, Any]],
    template_probes: Mapping[str, Mapping[str, Any]],
    tutor_clients_by_model: Mapping[str, Sequence[Any]],
    student_clients: Sequence[Any],
    student_model_name: str,
    grader: Any,
    concurrency: int = 16,
    student_concurrency: int = 16,
    max_retries_per_slot: int = 2,
    k_samples: int = 16,
    bootstrap_draws: int = 10_000,
) -> dict[str, Any]:
    """Core executable entry for Stage 1 smoke & Stage 2 full (shared by live Pro 5000 & synthetic E2E)."""
    specs = build_all_t076_arm_specs()
    target_arms = select_group_arms(group)
    assert_no_forbidden_stage01_path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)
    transcript_dir = run_dir / "transcripts"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(transcript_dir, 0o700)

    prob_by_id = {str(p["source_id"]): p for p in problems}
    problem_ids = [str(p["source_id"]) for p in problems]
    expected_hw_keys_by_problem = {
        pid: build_expected_hw_keys_for_problem(prob_by_id[pid]) for pid in problem_ids
    }

    schedule = build_interleaved_schedule(problem_ids, target_arms, rollouts_per_prob)
    expected_bindings: dict[tuple[str, str, int], dict[str, Any]] = {}
    for item in schedule:
        aid = item["arm_id"]
        spec = specs[aid]
        mk = spec.model_key
        slot = (item["problem_id"], aid, item["rollout_idx"])
        expected_bindings[slot] = build_cache_binding(
            spec=spec,
            problem_id=item["problem_id"],
            rollout_idx=item["rollout_idx"],
            weight_sha256=weight_locks[mk]["meta_hashes"]["model.safetensors.index.json"],
            template_sha256=weight_locks[mk]["meta_hashes"]["chat_template.jinja"],
            run_version=T076_RUN_VERSION,
        )

    slots_jsonl = transcript_dir / f"t076_{mode}_{group}_slots.jsonl"
    cached_valid, rejected, raw_valid_from_disk = load_valid_cached_slots(
        slots_jsonl,
        expected_bindings=expected_bindings,
        expected_hw_keys_by_problem=expected_hw_keys_by_problem,
        k_samples=k_samples,
    )
    pending = [
        item
        for item in schedule
        if (item["problem_id"], item["arm_id"], item["rollout_idx"]) not in cached_valid
    ]
    print(
        f"[t076] mode={mode} group={group} total_slots={len(schedule)} "
        f"cached_valid={len(cached_valid)} rejected_cache={len(rejected)} pending={len(pending)}",
        flush=True,
    )

    active_model_keys = sorted({specs[a].model_key for a in target_arms})
    slot_sem = asyncio.Semaphore(int(concurrency))
    tutor_sems = {mk: asyncio.Semaphore(int(concurrency)) for mk in active_model_keys}
    student_sem = asyncio.Semaphore(int(student_concurrency))
    write_lock = asyncio.Lock()
    rr_counter = {mk: 0 for mk in active_model_keys}
    stu_rr = 0

    # Real-time per-arm failure rate monitor: immediately halt dispatching if any arm > 1%
    arm_live_calls: dict[str, int] = {a: 0 for a in target_arms}
    arm_live_failures: dict[str, int] = {a: 0 for a in target_arms}
    arm_live_retries: dict[str, int] = {a: 0 for a in target_arms}
    for rec in cached_valid.values():
        a = str(rec["arm_id"])
        if a in arm_live_calls:
            arm_live_calls[a] += int(rec.get("calls", 0))
            arm_live_failures[a] += int(rec.get("failures", 0))
            arm_live_retries[a] += int(rec.get("retries", 0))

    abort_event = asyncio.Event()
    abort_reason: Optional[str] = None
    newly_computed_records: list[dict[str, Any]] = []
    skipped_due_to_abort = 0

    async def _run_one(slot_idx: int, item: Mapping[str, Any]) -> None:
        nonlocal stu_rr, abort_reason, skipped_due_to_abort
        if abort_event.is_set():
            skipped_due_to_abort += 1
            return

        pid = str(item["problem_id"])
        aid = str(item["arm_id"])
        ridx = int(item["rollout_idx"])
        spec = specs[aid]
        mk = spec.model_key
        prob = prob_by_id[pid]

        async with slot_sem:
            if abort_event.is_set():
                skipped_due_to_abort += 1
                return

            tc_list = tutor_clients_by_model[mk]
            t_client = tc_list[rr_counter[mk] % len(tc_list)]
            rr_counter[mk] += 1
            s_client = student_clients[stu_rr % len(student_clients)]
            stu_rr += 1

            rec: Optional[dict[str, Any]] = None
            slot_retries = 0
            slot_calls_cum = 0
            slot_failures_cum = 0

            for attempt in range(int(max_retries_per_slot) + 1):
                if attempt > 0:
                    slot_retries += 1
                judge_slot_recs: list[dict[str, Any]] = []

                roll = await run_t076_dialogue_with_telemetry(
                    spec=spec,
                    problem_id=pid,
                    rollout_idx=ridx,
                    problem=str(prob["problem"]),
                    gold_answer=str(prob["answer"]),
                    tutor_client=t_client,
                    tutor_model=T076_SERVED_MODEL_NAMES[mk],
                    student_client=s_client,
                    student_model=student_model_name,
                    grader=grader,
                    tokenizer=tokenizers[mk],
                    weight_sha256=weight_locks[mk]["meta_hashes"]["model.safetensors.index.json"],
                    template_sha256=weight_locks[mk]["meta_hashes"]["chat_template.jinja"],
                    tutor_semaphore=tutor_sems[mk],
                    student_semaphore=student_sem,
                    run_version=T076_RUN_VERSION,
                )

                pt_res = await run_t076_posttest_standard_with_samples(
                    prob=prob,
                    dialogue_messages=roll["messages"],
                    student_clients=student_clients,
                    student_model=student_model_name,
                    grader=grader,
                    student_posttest_k=int(k_samples),
                    student_posttest_chunk_n=int(spec.student_posttest_chunk_n),
                    student_semaphore=student_sem,
                    rr_offset=slot_idx,
                    judge_telemetry_sink=judge_slot_recs,
                )

                telemetry = summarize_classroom_telemetry(
                    teacher_records=roll.pop("_teacher_telemetry_records"),
                    student_interaction_records=roll.pop("_student_interaction_telemetry_records"),
                    student_posttest_records=pt_res.pop("_student_posttest_telemetry_records"),
                    judge_records=judge_slot_recs,
                    messages=roll["messages"],
                    tokenizer=tokenizers[mk],
                    assume_thinking=bool(roll.get("assume_thinking", True)),
                )

                att_calls = int(roll.get("calls", 0)) + int(pt_res.get("calls", 0))
                att_failures = int(roll.get("failures", 0)) + int(pt_res.get("failures", 0))
                slot_calls_cum += att_calls
                slot_failures_cum += att_failures

                rec = {
                    **roll,
                    "posttest_samples": pt_res["posttest_samples"],
                    "scores_t051_parity": pt_res["scores_t051_parity"],
                    "tiered_gw": pt_res["tiered_gw"],
                    "tiered_pre_acc": pt_res["tiered_pre_acc"],
                    "tiered_post_acc": pt_res["tiered_post_acc"],
                    "eduardo_g": pt_res["eduardo_g"],
                    "eduardo_pre_acc": pt_res["eduardo_pre_acc"],
                    "eduardo_post_acc": pt_res["eduardo_post_acc"],
                    "telemetry": telemetry,
                    "calls": slot_calls_cum,
                    "failures": slot_failures_cum,
                    "retries": slot_retries,
                    "tech_failed": bool(roll.get("tech_failed") or pt_res.get("tech_failed")),
                }
                if not rec["tech_failed"]:
                    break

            assert rec is not None
            async with write_lock:
                _append_jsonl_0600(slots_jsonl, rec)
                newly_computed_records.append(rec)
                arm_live_calls[aid] += slot_calls_cum
                arm_live_failures[aid] += slot_failures_cum
                arm_live_retries[aid] += slot_retries
                rate = (arm_live_failures[aid] / arm_live_calls[aid]) if arm_live_calls[aid] > 0 else 0.0
                if rate > MAX_TECH_FAIL_RATE:
                    abort_reason = (
                        f"HARD STOP: Arm {aid} exceeded 1% tech failure rate "
                        f"({arm_live_failures[aid]}/{arm_live_calls[aid]} = {rate:.4%})"
                    )
                    abort_event.set()

    await asyncio.gather(*(_run_one(idx, it) for idx, it in enumerate(pending)))

    # Reconcile on RAW records BEFORE any dedup/overwrite
    raw_all_records = list(raw_valid_from_disk) + list(newly_computed_records)
    report = compute_t076_full_report(
        raw_all_records,
        expected_problem_ids=problem_ids,
        expected_arms=target_arms,
        rollouts_per_problem=rollouts_per_prob,
        expected_hw_keys_by_problem=expected_hw_keys_by_problem,
        k_samples=k_samples,
        bootstrap_draws=bootstrap_draws,
    )

    # Only rewrite canonical ordered JSONL when raw reconciliation is clean & not aborted
    closed_ok = bool(report["reconciliation"]["closed_ok"]) and abort_reason is None
    if closed_ok:
        by_slot = {(r["problem_id"], r["arm_id"], int(r["rollout_idx"])): r for r in raw_all_records}
        ordered_recs = [by_slot[(it["problem_id"], it["arm_id"], it["rollout_idx"])] for it in schedule]
        _write_jsonl_0600_atomic(slots_jsonl, ordered_recs)

    report["mode"] = mode
    report["group"] = group
    report["newly_computed_slots"] = len(newly_computed_records)
    report["reused_cached_slots"] = len(cached_valid)
    report["rejected_cached_lines"] = len(rejected)
    report["skipped_due_to_abort"] = skipped_due_to_abort
    report["abort_reason"] = abort_reason
    report["template_probes"] = dict(template_probes)
    report["weight_locks"] = {k: {fk: fv for fk, fv in v.items() if fk != "shards"} for k, v in weight_locks.items()}
    report["manifest_sha256"] = export_t076_locked_manifest(specs)["manifest_sha256"]

    summary_path = run_dir / f"t076_{mode}_{group}_summary.json"
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    total_calls = sum(int(r.get("calls", 0)) for r in raw_all_records)
    total_failures = sum(int(r.get("failures", 0)) for r in raw_all_records)
    if abort_reason is not None:
        status = "T076_HARD_STOP_TECH_FAIL_RATE_EXCEEDED"
        rc = 2
    elif not closed_ok:
        status = "T076_HARD_STOP_RECONCILE_FAILED"
        rc = 2
    else:
        status = f"T076_{mode.upper()}_{group.upper()}_OK"
        rc = 0

    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"closed_ok: {closed_ok}")
    print(f"newly_computed_slots: {len(newly_computed_records)}")
    print(f"reused_cached_slots: {len(cached_valid)}")
    print(f"manifest_sha256: {report['manifest_sha256']}")
    return {"status": status, "rc": rc, "report": report, "summary_path": str(summary_path)}


async def _run_live(args: argparse.Namespace) -> int:
    """Pro 5000 live entry: loads Dev-100 + frozen 278-key pretest strictly matching T-070."""
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer
    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
    from training.cs_bsp_t052.eval_dev100_4b import (
        _seed_t051_author_lookup_cache,
        attach_t051_pretest_strict,
    )
    from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
    from training.t049_test_sw.pretest import load_pretest_ckpt

    specs = build_all_t076_arm_specs()
    target_arms = select_group_arms(args.group)
    run_dir = Path(args.run_dir)
    base = Path(args.base)
    assert_no_forbidden_stage01_path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)

    # 1. Strictly verify & load frozen T-051 278-key pretest + Dev-100 dataset (exact T-070 stage1_runner.py:234-245)
    pretest_path = Path(
        args.pretest_ckpt
        or (base / "runs" / "t051_cs_bsp_dev100_v1" / "pretest" / "pretest_ckpt.jsonl")
    )
    pt_check = verify_frozen_pretest_ckpt(
        pretest_path, expected_sha256=args.expected_pretest_sha256
    )
    if not pt_check["ok"]:
        raise RuntimeError(f"HARD STOP: Frozen pretest check failed: {pt_check['errors']}")
    pretest_map = load_pretest_ckpt(pretest_path)
    if len(pretest_map) != 278:
        raise AssertionError(f"HARD STOP: Expected 278 pretest keys, got {len(pretest_map)}")

    _seed_t051_author_lookup_cache(base, run_dir)
    ds = load_t051_dev100_dataset(
        base=base,
        run_dir=run_dir,
        val_parquet=DEFAULT_T026_VAL_PARQUET,
        verify_sha256=True,
    )
    all_problems, _ = attach_t051_pretest_strict(ds["problems"], pretest_map)
    all_problems = sorted(all_problems, key=lambda p: str(p["source_id"]))

    if args.mode == "smoke":
        selected_problems = all_problems[:STAGE1_SMOKE_PROBLEM_COUNT]
        rollouts_per_prob = STAGE1_SMOKE_ROLLOUTS_PER_PROBLEM
    else:
        if not args.confirm_stage1_passed:
            raise RuntimeError("HARD STOP: Stage 2 full run requires explicit --confirm-stage1-passed")
        selected_problems = all_problems
        rollouts_per_prob = STAGE2_FULL_ROLLOUTS_PER_PROBLEM

    # 2. Verify teacher weight locks (including 18-shard LFS SHA-256 for Qwen3.8) & service identities
    model_dirs = {
        "qwen38_27b": Path(args.qwen38_dir),
        "eduardo_27b": Path(args.eduardo_dir),
        "qwen36_27b": Path(args.qwen36_dir),
    }
    api_bases_by_model: dict[str, list[str]] = {
        "qwen38_27b": [u.strip() for u in (args.qwen38_api_bases or "").split(",") if u.strip()],
        "eduardo_27b": [u.strip() for u in (args.eduardo_api_bases or "").split(",") if u.strip()],
        "qwen36_27b": [u.strip() for u in (args.qwen36_api_bases or "").split(",") if u.strip()],
    }
    active_model_keys = sorted({specs[a].model_key for a in target_arms})

    tokenizers: dict[str, Any] = {}
    weight_locks: dict[str, dict[str, Any]] = {}
    template_probes: dict[str, dict[str, Any]] = {}
    tutor_clients_by_model: dict[str, list[AsyncOpenAI]] = {}

    for mk in active_model_keys:
        wlock = verify_teacher_weight_lock(
            mk, model_dirs[mk], verify_lfs_sha256=(mk == "qwen38_27b")
        )
        weight_locks[mk] = wlock
        tok = AutoTokenizer.from_pretrained(str(model_dirs[mk]), trust_remote_code=True)
        tokenizers[mk] = tok
        template_probes[mk] = probe_template_serialization(tok, model_key=mk)
        bases = api_bases_by_model[mk]
        if not bases:
            raise RuntimeError(f"HARD STOP: Missing API base(s) for active model_key {mk}")
        expected_served = T076_SERVED_MODEL_NAMES[mk]
        for b_url in bases:
            verify_served_model_identity(b_url, expected_served)
        tutor_clients_by_model[mk] = [AsyncOpenAI(base_url=b_url, api_key="EMPTY") for b_url in bases]

    student_bases = [u.strip() for u in args.student_api_bases.split(",") if u.strip()]
    for sb in student_bases:
        verify_served_model_identity(sb, args.student_model_name)
    student_clients = [AsyncOpenAI(base_url=sb, api_key="EMPTY") for sb in student_bases]

    verify_served_model_identity(args.qwen4_api_base, args.qwen4_model_name)
    qwen4_client = AsyncOpenAI(base_url=args.qwen4_api_base, api_key="EMPTY")
    grader = Qwen4HybridGrader(client=qwen4_client, model=args.qwen4_model_name)

    res = await execute_group_run(
        mode=args.mode,
        group=args.group,
        run_dir=run_dir,
        problems=selected_problems,
        rollouts_per_prob=rollouts_per_prob,
        tokenizers=tokenizers,
        weight_locks=weight_locks,
        template_probes=template_probes,
        tutor_clients_by_model=tutor_clients_by_model,
        student_clients=student_clients,
        student_model_name=args.student_model_name,
        grader=grader,
        concurrency=int(args.concurrency),
        student_concurrency=int(args.student_concurrency),
    )
    return int(res["rc"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-076 cross-backbone Dev-100 runner")
    parser.add_argument("--mode", choices=("dry-run", "smoke", "full"), default="dry-run")
    parser.add_argument(
        "--group",
        choices=("qwen38_eduardo_group", "qwen36_group", "all"),
        default="all",
    )
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--run-dir", default=f"{T076_RUN_ROOT}/stage1_smoke")
    parser.add_argument("--pretest-ckpt", default=None)
    parser.add_argument("--expected-pretest-sha256", default=None)
    parser.add_argument("--qwen38-dir", default=T076_DEFAULT_MODEL_PATHS["qwen38_27b"])
    parser.add_argument("--eduardo-dir", default=T076_DEFAULT_MODEL_PATHS["eduardo_27b"])
    parser.add_argument("--qwen36-dir", default=T076_DEFAULT_MODEL_PATHS["qwen36_27b"])
    parser.add_argument("--qwen38-api-bases", default="")
    parser.add_argument("--eduardo-api-bases", default="")
    parser.add_argument("--qwen36-api-bases", default="")
    parser.add_argument("--student-api-bases", default="")
    parser.add_argument("--student-model-name", default="student-8b")
    parser.add_argument("--qwen4-api-base", default="")
    parser.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--student-concurrency", type=int, default=16)
    parser.add_argument("--confirm-stage1-passed", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "dry-run":
        manifest = export_t076_locked_manifest()
        budget = estimate_t076_budget()
        g1_sched = build_interleaved_schedule([f"dev_{i:03d}" for i in range(100)], T076_GROUP1_ARMS, 4)
        g2_sched = build_interleaved_schedule([f"dev_{i:03d}" for i in range(100)], T076_GROUP2_ARMS, 4)
        print("status: T076_STAGE0_DRYRUN_OK")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"locked_manifest_sha256: {manifest['manifest_sha256']}")
        print(f"planned_stage1_smoke_rollouts: {budget['stage1_smoke']['rollouts']}")
        print(f"planned_stage2_dev100_rollouts: {len(g1_sched) + len(g2_sched)}")
        print(f"planned_stage2_posttest_attempts: {budget['stage2_dev100']['planned_posttest_attempts']}")
        return 0

    return asyncio.run(_run_live(args))


if __name__ == "__main__":
    raise SystemExit(main())
