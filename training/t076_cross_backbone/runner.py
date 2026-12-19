"""T-076 interleaved Dev-100 runner for Stage 1 smoke (7 x 3 = 21) and Stage 2 full (7 x 100 x 4 = 2,800).

Design guarantees:
  - Interleaves arms per problem with deterministic rotation so no single arm always runs first.
  - Group 1 (`qwen38_eduardo_group`): interleaves C1, C2, C3 (Qwen3.8-27B) and A4 (Eduardo-27B).
  - Group 2 (`qwen36_group`): interleaves A1, A3, A6 (Qwen3.6-27B).
  - Resumable slot-level JSONL (`0600` perms) bound to run_version, weight_sha, template_sha,
    prompt_sha, history_policy, and conversation_digest; only fills missing keys.
  - Hard-stops on wrong served model, template fallback, private-state leak, or >1% per-arm tech failure.
  - Dry-run mode (`--mode dry-run`) runs purely on CPU (GPU 0, Model calls 0, Agnes 0) to verify
    locked manifest, schedule, and budget.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    PRO5000_BASE,
    assert_no_forbidden_stage01_path,
)
from training.t070_csbsp_supplement.live_rollout import (
    evaluate_dialogue_posttest_mode,
)
from training.t070_csbsp_supplement.stage1_runner import (
    _append_jsonl_0600,
    _write_jsonl_0600_atomic,
)
from training.t076_cross_backbone.arm_configs import (
    MODEL_LOCK_SPECS,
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
    run_t076_dialogue_with_telemetry,
    validate_cached_slot,
    verify_served_model_identity,
)
from training.t076_cross_backbone.stats import compute_t076_full_report
from training.t076_cross_backbone.weight_locks import (
    probe_template_serialization,
    verify_teacher_weight_lock,
)

# Fixed 3 Dev-100 indices (0, 1, 2 after canonical problem_id sort) for Stage 1 smoke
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
) -> tuple[dict[tuple[str, str, int], dict[str, Any]], list[dict[str, Any]]]:
    """Load existing JSONL slots, keeping ONLY slots that pass strict cache-binding validation."""
    valid: dict[tuple[str, str, int], dict[str, Any]] = {}
    rejected: list[dict[str, Any]] = []
    if not path.is_file():
        return valid, rejected

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            slot = (str(rec.get("problem_id", "")), str(rec.get("arm_id", "")), int(rec.get("rollout_idx", -1)))
            exp = expected_bindings.get(slot)
            if exp is None:
                rejected.append({"line": line_no, "slot": list(slot), "reason": "unexpected_slot"})
                continue
            ok, reason = validate_cached_slot(rec, exp, check_conversation_digest=True)
            if not ok:
                rejected.append({"line": line_no, "slot": list(slot), "reason": reason})
                continue
            if int(rec.get("failures", 0)) > 0:
                rejected.append({"line": line_no, "slot": list(slot), "reason": "prior_tech_failure"})
                continue
            valid[slot] = rec
    return valid, rejected


def select_group_arms(group: str) -> tuple[str, ...]:
    if group == "qwen38_eduardo_group":
        return T076_GROUP1_ARMS
    if group == "qwen36_group":
        return T076_GROUP2_ARMS
    if group == "all":
        return T076_ALL_ARMS
    raise ValueError(f"Unknown group: {group!r}")


async def _run_live(args: argparse.Namespace) -> int:
    """Execute live Stage 1 smoke or Stage 2 Dev-100 rollout + posttest on Pro 5000."""
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer
    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
    from training.cs_bsp_t052.eval_dev100_4b import (
        _seed_t051_author_lookup_cache,
        attach_t051_pretest_strict,
        score_dialogue_t051_parity,
    )

    specs = build_all_t076_arm_specs()
    target_arms = select_group_arms(args.group)
    run_dir = Path(args.run_dir)
    assert_no_forbidden_stage01_path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)
    transcript_dir = run_dir / "transcripts"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(transcript_dir, 0o700)

    # 1. Load Dev-100 dataset + frozen T-051 bf16+Qwen4 pretest (strict anti-leakage)
    base = Path(args.base)
    problems = load_t051_dev100_dataset(base_dir=base)
    _seed_t051_author_lookup_cache(base_dir=base)
    attach_t051_pretest_strict(problems, base_dir=base)
    problems = sorted(problems, key=lambda p: str(p["source_id"]))

    if args.mode == "smoke":
        problems = problems[:STAGE1_SMOKE_PROBLEM_COUNT]
        rollouts_per_prob = STAGE1_SMOKE_ROLLOUTS_PER_PROBLEM
    else:
        if not args.confirm_stage1_passed:
            raise RuntimeError("HARD STOP: Stage 2 full run requires explicit --confirm-stage1-passed")
        rollouts_per_prob = STAGE2_FULL_ROLLOUTS_PER_PROBLEM

    prob_by_id = {str(p["source_id"]): p for p in problems}
    problem_ids = [str(p["source_id"]) for p in problems]

    # 2. Verify teacher weight locks & load native tokenizers per active model_key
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
        wlock = verify_teacher_weight_lock(mk, model_dirs[mk])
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
    grader = Qwen4HybridGrader(client=qwen4_client, model_name=args.qwen4_model_name)

    # 3. Build interleaved schedule & strict cache bindings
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

    slots_jsonl = transcript_dir / f"t076_{args.mode}_{args.group}_slots.jsonl"
    cached_valid, rejected = load_valid_cached_slots(slots_jsonl, expected_bindings=expected_bindings)
    if rejected:
        print(f"[t076] ignored {len(rejected)} invalid/stale cached records", flush=True)

    pending = [
        item
        for item in schedule
        if (item["problem_id"], item["arm_id"], item["rollout_idx"]) not in cached_valid
    ]
    print(
        f"[t076] mode={args.mode} group={args.group} total_slots={len(schedule)} "
        f"cached_valid={len(cached_valid)} pending={len(pending)}",
        flush=True,
    )

    slot_sem = asyncio.Semaphore(int(args.concurrency))
    tutor_sems = {mk: asyncio.Semaphore(int(args.concurrency)) for mk in active_model_keys}
    student_sem = asyncio.Semaphore(int(args.student_concurrency))
    write_lock = asyncio.Lock()
    rr_counter = {mk: 0 for mk in active_model_keys}
    stu_rr = 0
    all_records: dict[tuple[str, str, int], dict[str, Any]] = dict(cached_valid)

    async def _run_one(item: Mapping[str, Any]) -> None:
        nonlocal stu_rr
        pid = str(item["problem_id"])
        aid = str(item["arm_id"])
        ridx = int(item["rollout_idx"])
        spec = specs[aid]
        mk = spec.model_key
        prob = prob_by_id[pid]

        async with slot_sem:
            tc_list = tutor_clients_by_model[mk]
            t_client = tc_list[rr_counter[mk] % len(tc_list)]
            rr_counter[mk] += 1
            s_client = student_clients[stu_rr % len(student_clients)]
            stu_rr += 1

            roll = await run_t076_dialogue_with_telemetry(
                spec=spec,
                problem_id=pid,
                rollout_idx=ridx,
                problem=str(prob["problem"]),
                gold_answer=str(prob["answer"]),
                tutor_client=t_client,
                tutor_model=T076_SERVED_MODEL_NAMES[mk],
                student_client=s_client,
                student_model=args.student_model_name,
                grader=grader,
                tokenizer=tokenizers[mk],
                weight_sha256=weight_locks[mk]["meta_hashes"]["model.safetensors.index.json"],
                template_sha256=weight_locks[mk]["meta_hashes"]["chat_template.jinja"],
                tutor_semaphore=tutor_sems[mk],
                student_semaphore=student_sem,
                run_version=T076_RUN_VERSION,
            )

            pt_res = await evaluate_dialogue_posttest_mode(
                spec=spec,
                problem_record=prob,
                transcript=roll["transcript"],
                student_client=s_client,
                student_model=args.student_model_name,
                grader=grader,
                mask_mode="standard",
                student_semaphore=student_sem,
            )
            scored = score_dialogue_t051_parity(prob, pt_res)
            rec = {
                **roll,
                "posttest_summary": pt_res,
                "tiered_gw": scored.get("tiered_gw"),
                "tiered_pre_acc": scored.get("tiered_pre_acc"),
                "tiered_post_acc": scored.get("tiered_post_acc"),
                "eduardo_g": scored.get("eduardo_g"),
                "eduardo_pre_acc": scored.get("eduardo_pre_acc"),
                "eduardo_post_acc": scored.get("eduardo_post_acc"),
                "calls": int(roll.get("calls", 0)) + int(pt_res.get("calls", 0)),
                "failures": int(roll.get("failures", 0)) + int(pt_res.get("failures", 0)),
            }
            async with write_lock:
                _append_jsonl_0600(slots_jsonl, rec)
                all_records[(pid, aid, ridx)] = rec

    await asyncio.gather(*(_run_one(it) for it in pending))

    # 4. Write canonical deduplicated JSONL & summary report (aggregates only, zero problem text)
    ordered_recs = [
        all_records[(it["problem_id"], it["arm_id"], it["rollout_idx"])]
        for it in schedule
        if (it["problem_id"], it["arm_id"], it["rollout_idx"]) in all_records
    ]
    _write_jsonl_0600_atomic(slots_jsonl, ordered_recs)

    report = compute_t076_full_report(
        ordered_recs,
        expected_problem_ids=problem_ids,
        expected_arms=target_arms,
        rollouts_per_problem=rollouts_per_prob,
    )
    report["template_probes"] = template_probes
    report["weight_locks"] = {k: {fk: fv for fk, fv in v.items() if fk != "shards"} for k, v in weight_locks.items()}
    report["manifest_sha256"] = export_t076_locked_manifest(specs)["manifest_sha256"]

    summary_path = run_dir / f"t076_{args.mode}_{args.group}_summary.json"
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    total_calls = sum(int(r.get("calls", 0)) for r in ordered_recs)
    total_failures = sum(int(r.get("failures", 0)) for r in ordered_recs)
    closed_ok = bool(report["reconciliation"]["closed_ok"])
    status = f"T076_{args.mode.upper()}_{args.group.upper()}_OK" if closed_ok else "T076_HARD_STOP_RECONCILE_FAILED"
    rc = 0 if closed_ok else 2

    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"closed_ok: {closed_ok}")
    print(f"manifest_sha256: {report['manifest_sha256']}")
    return rc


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
