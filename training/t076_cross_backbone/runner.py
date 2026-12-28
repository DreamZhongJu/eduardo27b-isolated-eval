"""T-076 4-arm (C1,C2,C3,A4) interleaved Dev-100 runner: Stage 1 smoke (4x3=12), Stage 2 full (4x400=1,600, 71,168 posttest).

Inbox #8/#9 guarantees:
  - Matches T-070 `stage1_runner.py:234-245` exact dataset + frozen pretest loading & `Qwen4HybridGrader(client=..., model=...)`.
  - Zero real file hashing (owner 2026-12-26 decision); optional `--recorded-pretest-sha256` compares against already-recorded sidecar only.
  - Default T-088 stop-report rule: runtime abort when `final_failures > max(1, calls*1%)`, strict 1% end-of-stage check, rescued retries excluded from final failures.
  - Live per-request `LiveArmMonitor`: tracks cumulative calls/failures/retries per arm on EVERY
    request; halts dispatching immediately when any arm exceeds 1% (never finishes full-slot retries first).
  - Fine-grained resume: retains valid dialogue `messages` and valid posttest samples on partial/failed
    slots, retrying ONLY missing/failed `(hw_key, sample_idx)` entries while preserving failure history.
  - Full cache integrity check: rejects tampered `messages`, flipped `correct` flags, or altered scores
    (e.g. modified `tiered_gw`), while reusing successfully retried slots (`final_valid=True`) with 0 recompute.
  - Blocks `closed_ok` and publishable comparisons whenever ANY terminal grading failure remains, even < 1%.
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
from training.t070_csbsp_supplement.stage1_runner import (
    _append_jsonl_0600,
    _write_jsonl_0600_atomic,
)
from training.t076_cross_backbone.arm_configs import (
    T076_ALL_ARMS,
    T076_DEFAULT_MODEL_PATHS,
    T076_GROUP1_ARMS,
    T076_RUN_ROOT,
    T076_RUN_VERSION,
    T076_SERVED_MODEL_NAMES,
    build_all_t076_arm_specs,
    export_t076_locked_manifest,
)
from training.t076_cross_backbone.gpu_budget import estimate_t076_budget
from training.t076_cross_backbone.rollout_and_cache import (
    AbortDueToFailRateError,
    LiveArmMonitor,
    build_cache_binding,
    build_expected_hw_keys_for_problem,
    compute_conversation_digest,
    run_t076_dialogue_with_telemetry,
    run_t076_posttest_standard_with_samples,
    summarize_classroom_telemetry,
    validate_cached_slot,
    verify_served_model_identity,
)
from training.t076_cross_backbone.stats import compute_t076_full_report
from training.t076_cross_backbone.weight_locks import (
    check_grading_packages,
    probe_template_serialization,
    verify_frozen_pretest_ckpt,
    verify_teacher_weight_lock,
)

STAGE1_SMOKE_PROBLEM_COUNT = 3
STAGE1_SMOKE_ROLLOUTS_PER_PROBLEM = 1
STAGE2_FULL_ROLLOUTS_PER_PROBLEM = 4

_PARTIAL_REUSABLE_REASONS = (
    "not_final_valid",
    "missing_posttest_samples",
)


def build_interleaved_schedule(
    problem_ids: Sequence[str],
    arms: Sequence[str],
    rollouts_per_problem: int,
) -> list[dict[str, Any]]:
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


def load_cached_slots_state(
    path: Path,
    *,
    expected_bindings: Mapping[tuple[str, str, int], Mapping[str, Any]],
    prob_by_id: Mapping[str, Mapping[str, Any]],
    expected_hw_keys_by_problem: Mapping[str, Sequence[str]],
    k_samples: int = 16,
) -> dict[str, Any]:
    """Load existing JSONL slots, separating fully valid, partial-resumable, and tampered/rejected rows.

    Keeps the latest state per slot when appending resume entries, while flagging duplicate
    fully-valid rows and NEVER reusing tampered scores or tampered posttest outcomes.
    """
    latest_by_slot: dict[tuple[str, str, int], dict[str, Any]] = {}
    fully_valid: dict[tuple[str, str, int], dict[str, Any]] = {}
    raw_valid_records: list[dict[str, Any]] = []
    duplicate_valid_slots: list[list[Any]] = []
    partial_resumable: dict[tuple[str, str, int], dict[str, Any]] = {}
    rejected: list[dict[str, Any]] = []

    if not path.is_file():
        return {
            "fully_valid": fully_valid,
            "raw_valid_records": raw_valid_records,
            "duplicate_valid_slots": duplicate_valid_slots,
            "partial_resumable": partial_resumable,
            "rejected": rejected,
            "duplicate_valid_count": 0,
        }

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

            prob = prob_by_id.get(pid)
            exp_hws = expected_hw_keys_by_problem.get(pid)
            ok, reason, has_dialogue = validate_cached_slot(
                rec,
                exp,
                prob=prob,
                expected_hw_keys=exp_hws,
                k_samples=k_samples,
                check_conversation_digest=True,
            )
            if ok:
                raw_valid_records.append(rec)
                if slot in fully_valid:
                    duplicate_valid_slots.append(list(slot))
                else:
                    fully_valid[slot] = rec
                partial_resumable.pop(slot, None)
                latest_by_slot[slot] = rec
            elif has_dialogue and (
                reason in _PARTIAL_REUSABLE_REASONS
                or reason.startswith("incomplete_posttest_key:")
                or reason.startswith("tech_failed_sample:")
            ):
                # Legitimate incomplete/failed posttest: keep dialogue + valid samples + failure history
                if slot not in fully_valid:
                    partial_resumable[slot] = rec
                    latest_by_slot[slot] = rec
            else:
                # Tampered message/posttest/score or wrong binding -> reject completely (no partial reuse!)
                rejected.append({"line": line_no, "slot": list(slot), "reason": reason})
                fully_valid.pop(slot, None)
                partial_resumable.pop(slot, None)

    return {
        "fully_valid": fully_valid,
        "raw_valid_records": raw_valid_records,
        "duplicate_valid_slots": duplicate_valid_slots,
        "partial_resumable": partial_resumable,
        "rejected": rejected,
        "duplicate_valid_count": len(duplicate_valid_slots),
    }


def select_group_arms(group: str) -> tuple[str, ...]:
    if group in ("qwen38_eduardo_group", "all"):
        return T076_GROUP1_ARMS
    raise ValueError(
        f"Unsupported group {group!r}; T-076 4-arm mode only runs qwen38_eduardo_group (C1,C2,C3,A4)."
    )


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
            weight_sha256=(weight_locks[mk].get("lock_ids", {}).get("weight_lock_id") or weight_locks[mk]["meta_hashes"]["model.safetensors.index.json"]),
            template_sha256=(weight_locks[mk].get("lock_ids", {}).get("template_lock_id") or weight_locks[mk]["meta_hashes"]["chat_template.jinja"]),
            run_version=T076_RUN_VERSION,
        )

    slots_jsonl = transcript_dir / f"t076_{mode}_{group}_slots.jsonl"
    cache_state = load_cached_slots_state(
        slots_jsonl,
        expected_bindings=expected_bindings,
        prob_by_id=prob_by_id,
        expected_hw_keys_by_problem=expected_hw_keys_by_problem,
        k_samples=k_samples,
    )
    fully_valid: dict[tuple[str, str, int], dict[str, Any]] = cache_state["fully_valid"]
    raw_valid_records: list[dict[str, Any]] = cache_state["raw_valid_records"]
    duplicate_valid_count: int = int(cache_state["duplicate_valid_count"])
    partial_resumable: dict[tuple[str, str, int], dict[str, Any]] = cache_state["partial_resumable"]
    rejected = cache_state["rejected"]

    pending = [
        item
        for item in schedule
        if (item["problem_id"], item["arm_id"], item["rollout_idx"]) not in fully_valid
    ]
    print(
        f"[t076] mode={mode} group={group} total_slots={len(schedule)} "
        f"reused_valid={len(fully_valid)} partial_resumable={len(partial_resumable)} "
        f"rejected_cache={len(rejected)} pending={len(pending)}",
        flush=True,
    )

    # Seed live per-request arm monitor with ALL historical calls/failures/retries (never reset!)
    # Combines JSONL slot history and persisted monitor_history.json via per-arm max so an exact
    # restart after a mid-flight >1% abort reproduces identical calls, failures, and exit code.
    monitor_hist_path = run_dir / f"t076_{mode}_{group}_monitor_history.json"
    saved_mon: dict[str, dict[str, int]] = {}
    if monitor_hist_path.is_file():
        try:
            loaded_m = json.loads(monitor_hist_path.read_text(encoding="utf-8"))
            if isinstance(loaded_m, Mapping):
                saved_mon = {str(k): dict(v) for k, v in loaded_m.items() if isinstance(v, Mapping)}
        except Exception:
            saved_mon = {}

    jsonl_arm_totals: dict[str, dict[str, int]] = {
        a: {"calls": 0, "final_failures": 0, "raw_attempt_failures": 0, "rescued_retries": 0, "retries": 0}
        for a in target_arms
    }
    for rec in list(fully_valid.values()) + list(partial_resumable.values()):
        a = str(rec["arm_id"])
        if a in jsonl_arm_totals:
            ff = int(rec.get("history_final_failures", rec.get("history_failures", rec.get("final_failures", rec.get("failures", 0)))))
            rf = max(int(rec.get("history_raw_attempt_failures", rec.get("raw_attempt_failures", ff))), ff)
            rs = int(rec.get("history_rescued_retries", rec.get("rescued_retries", 0)))
            jsonl_arm_totals[a]["calls"] += int(rec.get("history_calls", rec.get("calls", 0)))
            jsonl_arm_totals[a]["final_failures"] += ff
            jsonl_arm_totals[a]["raw_attempt_failures"] += rf
            jsonl_arm_totals[a]["rescued_retries"] += rs
            jsonl_arm_totals[a]["retries"] += int(rec.get("history_retries", rec.get("retries", 0)))

    monitor = LiveArmMonitor(target_arms)
    for a in target_arms:
        sm = saved_mon.get(a, {})
        jm = jsonl_arm_totals[a]
        sm_ff = int(sm.get("final_failures", sm.get("failures", 0)))
        sm_rf = max(int(sm.get("raw_attempt_failures", sm_ff)), sm_ff)
        monitor.seed_history(
            a,
            calls=max(int(sm.get("calls", 0)), jm["calls"]),
            final_failures=max(sm_ff, jm["final_failures"]),
            raw_attempt_failures=max(sm_rf, jm["raw_attempt_failures"]),
            rescued_retries=max(int(sm.get("rescued_retries", 0)), jm["rescued_retries"]),
            retries=max(int(sm.get("retries", 0)), jm["retries"]),
        )

    active_model_keys = sorted({specs[a].model_key for a in target_arms})
    slot_sem = asyncio.Semaphore(int(concurrency))
    tutor_sems = {mk: asyncio.Semaphore(int(concurrency)) for mk in active_model_keys}
    student_sem = asyncio.Semaphore(int(student_concurrency))
    write_lock = asyncio.Lock()
    rr_counter = {mk: 0 for mk in active_model_keys}
    stu_rr = 0

    newly_computed_records: list[dict[str, Any]] = []
    partial_resumed_slots = 0
    skipped_due_to_abort = 0

    async def _run_one(slot_idx: int, item: Mapping[str, Any]) -> None:
        nonlocal stu_rr, partial_resumed_slots, skipped_due_to_abort
        if monitor.abort_event.is_set():
            skipped_due_to_abort += 1
            return

        pid = str(item["problem_id"])
        aid = str(item["arm_id"])
        ridx = int(item["rollout_idx"])
        slot = (pid, aid, ridx)
        spec = specs[aid]
        mk = spec.model_key
        prob = prob_by_id[pid]

        async with slot_sem:
            if monitor.abort_event.is_set():
                skipped_due_to_abort += 1
                return

            tc_list = tutor_clients_by_model[mk]
            t_client = tc_list[rr_counter[mk] % len(tc_list)]
            rr_counter[mk] += 1
            s_client = student_clients[stu_rr % len(student_clients)]
            stu_rr += 1

            prior = partial_resumable.get(slot)
            hist_calls = int(prior.get("history_calls", prior.get("calls", 0))) if prior else 0
            hist_failures = int(prior.get("history_final_failures", prior.get("history_failures", prior.get("failures", 0)))) if prior else 0
            hist_raw_failures = max(int(prior.get("history_raw_attempt_failures", hist_failures)), hist_failures) if prior else 0
            hist_rescued = int(prior.get("history_rescued_retries", 0)) if prior else 0
            hist_retries = int(prior.get("history_retries", prior.get("retries", 0))) if prior else 0

            roll: Optional[dict[str, Any]] = None
            teacher_tel_recs: list[dict[str, Any]] = []
            stu_int_tel_recs: list[dict[str, Any]] = []

            try:
                if prior is not None and not bool(prior.get("dialogue_tech_failed", False)):
                    # Keep original valid dialogue + valid posttest samples; only fill missing/failed keys!
                    partial_resumed_slots += 1
                    roll = dict(prior)
                    existing_pt = prior.get("posttest_samples")
                else:
                    existing_pt = None
                    for dlg_att in range(int(max_retries_per_slot) + 1):
                        monitor.check_not_aborted()
                        if dlg_att > 0:
                            hist_retries += 1
                            monitor.record(aid, retries=1)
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
                            weight_sha256=(weight_locks[mk].get("lock_ids", {}).get("weight_lock_id") or weight_locks[mk]["meta_hashes"]["model.safetensors.index.json"]),
                            template_sha256=(weight_locks[mk].get("lock_ids", {}).get("template_lock_id") or weight_locks[mk]["meta_hashes"]["chat_template.jinja"]),
                            tutor_semaphore=tutor_sems[mk],
                            student_semaphore=student_sem,
                            monitor=monitor,
                            run_version=T076_RUN_VERSION,
                            is_final_attempt=(dlg_att == int(max_retries_per_slot)),
                        )
                        teacher_tel_recs = roll.pop("_teacher_telemetry_records")
                        stu_int_tel_recs = roll.pop("_student_interaction_telemetry_records")
                        hist_calls += int(roll.get("calls", 0))
                        hist_raw_failures += int(roll.get("raw_attempt_failures", roll.get("failures", 0)))
                        hist_rescued += int(roll.get("rescued_retries", 0))
                        if not bool(roll.get("dialogue_tech_failed", False)):
                            if dlg_att > 0:
                                hist_rescued += 1
                                monitor.record(aid, calls=0, rescued_retries=1)
                            break
                        if dlg_att == int(max_retries_per_slot):
                            hist_failures += int(roll.get("failures", 1))
                        else:
                            hist_failures += int(roll.get("dialogue_grader_tech_failed", False))

                assert roll is not None
                judge_slot_recs: list[dict[str, Any]] = []
                if bool(roll.get("dialogue_tech_failed", False)):
                    # Dialogue itself failed after retries -> do not fabricate posttest scores
                    final_valid = False
                    rec = {
                        **roll,
                        "final_valid": False,
                        "tech_failed": True,
                        "tiered_gw": None,
                        "tiered_pre_acc": None,
                        "tiered_post_acc": None,
                        "eduardo_g": None,
                        "eduardo_pre_acc": None,
                        "eduardo_post_acc": None,
                        "history_calls": hist_calls,
                        "history_failures": hist_failures,
                        "history_final_failures": hist_failures,
                        "history_raw_attempt_failures": max(hist_raw_failures, hist_failures),
                        "history_rescued_retries": hist_rescued,
                        "history_retries": hist_retries,
                        "calls": hist_calls,
                        "failures": hist_failures,
                        "final_failures": hist_failures,
                        "raw_attempt_failures": max(hist_raw_failures, hist_failures),
                        "rescued_retries": hist_rescued,
                        "retries": hist_retries,
                    }
                else:
                    pt_res = await run_t076_posttest_standard_with_samples(
                        prob=prob,
                        dialogue_messages=roll["messages"],
                        student_clients=student_clients,
                        student_model=student_model_name,
                        grader=grader,
                        arm_id=aid,
                        student_posttest_k=int(k_samples),
                        student_posttest_chunk_n=int(spec.student_posttest_chunk_n),
                        student_semaphore=student_sem,
                        rr_offset=slot_idx,
                        existing_posttest_samples=existing_pt,
                        max_sample_retries=int(max_retries_per_slot),
                        monitor=monitor,
                        judge_telemetry_sink=judge_slot_recs,
                    )
                    pt_stu_recs = pt_res.pop("_student_posttest_telemetry_records")
                    hist_calls += int(pt_res.get("calls", 0))
                    hist_failures += int(pt_res.get("final_failures", pt_res.get("failures", 0)))
                    hist_raw_failures += int(pt_res.get("raw_attempt_failures", pt_res.get("failures", 0)))
                    hist_rescued += int(pt_res.get("rescued_retries", 0))
                    hist_retries += int(pt_res.get("retries", 0))

                    if prior is not None and not teacher_tel_recs:
                        telemetry = dict(prior.get("telemetry") or {})
                        if judge_slot_recs:
                            telemetry["judge"] = summarize_classroom_telemetry(
                                teacher_records=[],
                                student_interaction_records=[],
                                student_posttest_records=pt_stu_recs,
                                judge_records=judge_slot_recs,
                                messages=roll["messages"],
                                tokenizer=tokenizers[mk],
                                assume_thinking=bool(roll.get("assume_thinking", True)),
                            )["judge"]
                    else:
                        telemetry = summarize_classroom_telemetry(
                            teacher_records=teacher_tel_recs,
                            student_interaction_records=stu_int_tel_recs,
                            student_posttest_records=pt_stu_recs,
                            judge_records=judge_slot_recs,
                            messages=roll["messages"],
                            tokenizer=tokenizers[mk],
                            assume_thinking=bool(roll.get("assume_thinking", True)),
                        )

                    final_valid = bool(pt_res["all_posttest_complete"]) and (not bool(roll.get("dialogue_tech_failed", False)))
                    binding = build_cache_binding(
                        spec=spec,
                        problem_id=pid,
                        rollout_idx=ridx,
                        weight_sha256=(weight_locks[mk].get("lock_ids", {}).get("weight_lock_id") or weight_locks[mk]["meta_hashes"]["model.safetensors.index.json"]),
                        template_sha256=(weight_locks[mk].get("lock_ids", {}).get("template_lock_id") or weight_locks[mk]["meta_hashes"]["chat_template.jinja"]),
                        run_version=T076_RUN_VERSION,
                        conversation_digest=compute_conversation_digest(roll["messages"]),
                        posttest_digest=pt_res["posttest_digest"],
                    )
                    rec = {
                        **roll,
                        "cache_binding": binding,
                        "posttest_samples": pt_res["posttest_samples"],
                        "scores_t051_parity": pt_res["scores_t051_parity"],
                        "tiered_gw": pt_res["tiered_gw"],
                        "tiered_pre_acc": pt_res["tiered_pre_acc"],
                        "tiered_post_acc": pt_res["tiered_post_acc"],
                        "eduardo_g": pt_res["eduardo_g"],
                        "eduardo_pre_acc": pt_res["eduardo_pre_acc"],
                        "eduardo_post_acc": pt_res["eduardo_post_acc"],
                        "terminal_missing_samples": pt_res["terminal_missing_samples"],
                        "telemetry": telemetry,
                        "final_valid": final_valid,
                        "tech_failed": (not final_valid),
                        "history_calls": hist_calls,
                        "history_failures": hist_failures,
                        "history_final_failures": hist_failures,
                        "history_raw_attempt_failures": max(hist_raw_failures, hist_failures),
                        "history_rescued_retries": hist_rescued,
                        "history_retries": hist_retries,
                        "calls": hist_calls,
                        "failures": hist_failures,
                        "final_failures": hist_failures,
                        "raw_attempt_failures": max(hist_raw_failures, hist_failures),
                        "rescued_retries": hist_rescued,
                        "retries": hist_retries,
                    }

                async with write_lock:
                    _append_jsonl_0600(slots_jsonl, rec)
                    newly_computed_records.append(rec)
            except AbortDueToFailRateError:
                skipped_due_to_abort += 1
                return

    if duplicate_valid_count == 0 and not monitor.abort_event.is_set():
        await asyncio.gather(*(_run_one(idx, it) for idx, it in enumerate(pending)))
    elif monitor.abort_event.is_set():
        skipped_due_to_abort = len(pending)

    # Reconcile on RAW valid rows (BEFORE dedup/overwrite) + newly computed records
    raw_all_records = list(raw_valid_records) + list(newly_computed_records)
    report = compute_t076_full_report(
        raw_all_records,
        expected_problem_ids=problem_ids,
        expected_arms=target_arms,
        rollouts_per_problem=rollouts_per_prob,
        expected_hw_keys_by_problem=expected_hw_keys_by_problem,
        k_samples=k_samples,
        bootstrap_draws=bootstrap_draws,
        arm_history_override=monitor.snapshot(),
    )

    closed_ok = (
        bool(report["reconciliation"]["closed_ok"])
        and (monitor.abort_reason is None)
        and (duplicate_valid_count == 0)
    )
    # NEVER overwrite cache file when duplicate valid rows exist or reconciliation failed (preserve raw evidence!)
    if closed_ok:
        by_slot = {(r["problem_id"], r["arm_id"], int(r["rollout_idx"])): r for r in raw_all_records}
        ordered_recs = [by_slot[(it["problem_id"], it["arm_id"], it["rollout_idx"])] for it in schedule]
        _write_jsonl_0600_atomic(slots_jsonl, ordered_recs)

    report["mode"] = mode
    report["group"] = group
    report["newly_computed_slots"] = len(newly_computed_records)
    report["reused_cached_slots"] = len(fully_valid)
    report["partial_resumed_slots"] = partial_resumed_slots
    report["rejected_cached_lines"] = len(rejected)
    report["skipped_due_to_abort"] = skipped_due_to_abort
    report["abort_reason"] = monitor.abort_reason
    report["live_arm_monitor"] = monitor.snapshot()
    report["template_probes"] = dict(template_probes)
    report["weight_locks"] = {k: {fk: fv for fk, fv in v.items() if fk != "shards"} for k, v in weight_locks.items()}
    report["manifest_sha256"] = export_t076_locked_manifest(specs)["manifest_sha256"]

    if duplicate_valid_count == 0:
        monitor_hist_path.write_text(
            json.dumps(monitor.snapshot(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.chmod(monitor_hist_path, 0o600)

    summary_path = run_dir / f"t076_{mode}_{group}_summary.json"
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    snap = monitor.snapshot()
    total_calls = sum(v["calls"] for v in snap.values())
    total_failures = sum(v["failures"] for v in snap.values())
    if duplicate_valid_count > 0:
        status = "T076_HARD_STOP_DUPLICATE_CACHE_SLOTS"
        rc = 2
    elif monitor.abort_reason is not None or bool(report["reconciliation"]["exceeded_fail_rate_arms"]):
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
    total_raw_f = sum(v.get("raw_attempt_failures", 0) for v in snap.values())
    total_rescued = sum(v.get("rescued_retries", 0) for v in snap.values())
    print(f"fail_rate_policy: {monitor.fail_rate_policy}")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"raw_attempt_failures: {total_raw_f}")
    print(f"rescued_retries: {total_rescued}")
    print(f"closed_ok: {closed_ok}")
    print(f"comparable_results_valid: {report['comparable_results_valid']}")
    print(f"newly_computed_slots: {len(newly_computed_records)}")
    print(f"reused_cached_slots: {len(fully_valid)}")
    print(f"partial_resumed_slots: {partial_resumed_slots}")
    print(f"manifest_sha256: {report['manifest_sha256']}")
    return {"status": status, "rc": rc, "report": report, "summary_path": str(summary_path)}


async def _run_live(args: argparse.Namespace) -> int:
    """Pro 5000 live entry: loads Dev-100 + frozen 278-key pretest with mandatory confirmed SHA-256."""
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

    pkg_check = check_grading_packages(
        base_env_dir=args.base_env_dir,
        isolated_site_dir=args.isolated_site_dir,
    )
    if not pkg_check["ok"]:
        raise RuntimeError(f"HARD STOP: Grading package check failed: {pkg_check['errors']}")

    pretest_path = Path(
        args.pretest_ckpt
        or (base / "runs" / "t051_cs_bsp_dev100_v1" / "pretest" / "pretest_ckpt.jsonl")
    )
    pt_check = verify_frozen_pretest_ckpt(
        pretest_path,
        recorded_expected_sha256=args.recorded_pretest_sha256,
    )
    if not pt_check["ok"]:
        raise RuntimeError(f"HARD STOP: Frozen pretest check failed: {pt_check['errors']}")
    pretest_map = load_pretest_ckpt(pretest_path)
    if len(pretest_map) != 278:
        raise AssertionError(f"HARD STOP: Expected 278 pretest keys, got {len(pretest_map)}")

    from unittest.mock import patch as _mock_patch
    _seed_t051_author_lookup_cache(base, run_dir)
    # Bypass legacy read-only headroom_runner.file_sha256(val_parquet) to strictly honor owner 12-26 no-file-hash rule
    with _mock_patch(
        "training.headroom_test.headroom_runner.file_sha256",
        return_value="SKIPPED_NO_FILE_HASH_POLICY_20261226",
    ):
        ds = load_t051_dev100_dataset(
            base=base,
            run_dir=run_dir,
            val_parquet=DEFAULT_T026_VAL_PARQUET,
            verify_sha256=False,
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

    model_dirs = {
        "qwen38_27b": Path(args.qwen38_dir),
        "eduardo_27b": Path(args.eduardo_dir),
    }
    api_bases_by_model: dict[str, list[str]] = {
        "qwen38_27b": [u.strip() for u in (args.qwen38_api_bases or "").split(",") if u.strip()],
        "eduardo_27b": [u.strip() for u in (args.eduardo_api_bases or "").split(",") if u.strip()],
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
        choices=("qwen38_eduardo_group", "all"),
        default="qwen38_eduardo_group",
    )
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--run-dir", default=f"{T076_RUN_ROOT}/stage1_smoke")
    parser.add_argument("--pretest-ckpt", default=None)
    parser.add_argument("--recorded-pretest-sha256", default=None)
    parser.add_argument("--base-env-dir", default=None)
    parser.add_argument("--isolated-site-dir", default=None)
    parser.add_argument("--qwen38-dir", default=T076_DEFAULT_MODEL_PATHS["qwen38_27b"])
    parser.add_argument("--eduardo-dir", default=T076_DEFAULT_MODEL_PATHS["eduardo_27b"])
    parser.add_argument("--qwen38-api-bases", default="")
    parser.add_argument("--eduardo-api-bases", default="")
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
        print("status: T076_STAGE0_DRYRUN_OK")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print("fail_rate_policy: t088_hybrid")
        print(f"arms: {','.join(T076_GROUP1_ARMS)}")
        print(f"locked_manifest_sha256: {manifest['manifest_sha256']}")
        print(f"planned_stage1_smoke_rollouts: {budget['stage1_smoke']['rollouts']}")
        print(f"planned_stage2_dev100_rollouts: {len(g1_sched)}")
        print(f"planned_stage2_posttest_attempts: {budget['stage2_dev100']['planned_posttest_attempts']}")
        return 0

    return asyncio.run(_run_live(args))


if __name__ == "__main__":
    raise SystemExit(main())
