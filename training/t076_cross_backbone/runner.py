"""T-076 4-arm (C1,C2,C3,A4) interleaved Dev-100 runner: Stage 1 smoke (4x3=12), Stage 2 full (4x400=1,600, 71,168 posttest).

Guarantees (kit v9):
  - Pre-run gates in order, each refusing with rc=2 and 0 model calls: run dir, pretest evidence mode,
    grading-package origins, pretest evidence + 178/100 keys + 100-problem author mapping, weights and
    templates, service identity. Zero real file hashing (owner 2026-12-26 decision).
  - HTTP clients never retry silently (`max_retries=0`); all retries happen in counted code.
  - T-088 stop rule: runtime abort when `final_failures > max(1, calls*1%)`, strict 1% at the end;
    rescues are reported by kind and never counted as final failures.
  - A private tag in student-bound content stops the whole batch with its own status, also after restart.
  - Failure history is written atomically at start, around every landed slot, at every final failure and
    in an outer `finally`. A corrupt or missing history file stops the run; it is never read as zero.
  - Resume keeps valid dialogues, judgments and posttest samples and re-runs only failed ones.
  - Any failed or missing item blocks `closed_ok` and publishable comparisons, even below 1%.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    PRO5000_BASE,
    assert_no_forbidden_stage01_path,
)
from training.t076_cross_backbone.path_guards import atomic_text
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
    ABORT_FAIL_RATE,
    ABORT_INTERNAL_ERROR,
    ABORT_PRIVATE_TAG,
    LiveArmMonitor,
    RESCUE_KINDS,
    SlotLedger,
    T076BatchAbort,
    build_cache_binding,
    build_expected_hw_keys_for_problem,
    compute_conversation_digest,
    compute_dialogue_grade_digest,
    regrade_failed_dialogue_turns,
    run_t076_dialogue_with_telemetry,
    run_t076_posttest_standard_with_samples,
    summarize_classroom_telemetry,
    validate_cached_slot,
    verify_served_model_identity,
)
from training.t076_cross_backbone.stats import compute_t076_full_report
from training.t076_cross_backbone.pretest_evidence import is_valid_evidence_mode
from training.t076_cross_backbone.weight_locks import (
    T076HardStop,
    assert_output_tree,
    check_grading_packages,
    dev100_data_paths,
    print_dev100_manifest,
    print_grading_packages,
    print_weight_lock,
    unique_object,
    verify_all_model_locks,
    verify_dev100_pretest_manifest,
)

STAGE1_SMOKE_PROBLEM_COUNT = 3
STAGE1_SMOKE_ROLLOUTS_PER_PROBLEM = 1
STAGE2_FULL_ROLLOUTS_PER_PROBLEM = 4

_PARTIAL_REUSABLE_REASONS = (
    "not_final_valid",
    "missing_posttest_samples",
    "dialogue_judge_failed",
)

# Per-request timeouts in seconds. SDK retries are off: a silent SDK retry would hide a failure.
TUTOR_TIMEOUT_S = 600.0
STUDENT_TIMEOUT_S = 300.0
JUDGE_TIMEOUT_S = 300.0
# Match the T-051 Qwen4HybridGrader default without importing grading dependencies in history-only mode.
JUDGE_MAX_ATTEMPTS = 3

MONITOR_HISTORY_SCHEMA = "t076_monitor_history_v1"
STATUS_HISTORY_CORRUPT = "T076_HARD_STOP_MONITOR_HISTORY_CORRUPT"
_HISTORY_COUNTERS = (
    "calls", "final_failures", "raw_attempt_failures", "rescued_retries", "retries", "student_requests_checked",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    with atomic_text(path) as f:
        f.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _append_jsonl_0600(path: Path, payload: Mapping[str, Any]) -> None:
    # The empty marker must already exist. Never recreate or follow a replaced slot file.
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def _write_jsonl_0600_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    with atomic_text(path) as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _valid_monitor_snapshot(arms, hist, incidents, kind, reason) -> bool:
    """Apply identical invariants to history and the last completed summary."""
    if not (
        kind in (None, ABORT_PRIVATE_TAG, ABORT_FAIL_RATE, ABORT_INTERNAL_ERROR)
        and (reason is None if kind is None else isinstance(reason, str) and bool(reason.strip()))
        and isinstance(incidents, list) and bool(incidents) == (kind == ABORT_PRIVATE_TAG)
        and set(hist) == set(arms)
        and all(i["kind"] == ABORT_PRIVATE_TAG and i["arm_id"] in hist
                and i["stage"] in ("student_interaction", "student_posttest", "post_dialogue_view", "student_posttest_build")
                and isinstance(i["tags"], list) and type(i["message_index"]) is int for i in incidents)
    ):
        return False
    check = LiveArmMonitor(arms)
    for arm, h in hist.items():
        rescued = h["rescued_by_kind"]
        values = [h[k] for k in (*_HISTORY_COUNTERS, "failures")] + [rescued[k] for k in RESCUE_KINDS]
        if not all(type(v) is int and v >= 0 for v in values):
            return False
        if (h["final_failures"] > h["calls"]
                or h["rescued_retries"] != sum(rescued.values())
                or (h["calls"] == 0 and h["rescued_retries"] != 0)
                or rescued["dialogue_request"] + rescued["posttest_batch"] > h["calls"]
                or rescued["judge_internal"] > (JUDGE_MAX_ATTEMPTS - 1) * h["calls"]
                or rescued["dialogue_rerun"] + rescued["posttest_sample_retry"] > h["retries"]
                or h["rescued_retries"] + h["final_failures"] > h["raw_attempt_failures"]):
            return False
        check.seed_history(arm, rescued_by_kind=rescued, **{k: h[k] for k in _HISTORY_COUNTERS})
    if hist != check.snapshot() or (kind is None and check.abort_kind is not None):
        return False
    # In-flight calls may have increased the denominator, but a rate trip always took >1 failure.
    return kind != ABORT_FAIL_RATE or any(h["final_failures"] > 1 for h in hist.values())


def load_monitor_history(
    path: Path,
    *,
    mode: str,
    group: str,
    arms: Sequence[str],
    slots_exist: bool,
) -> dict[str, Any]:
    """Failure history of earlier runs. Anything unreadable or missing stops; it is never treated as zero."""

    def corrupt(why: str) -> T076HardStop:
        return T076HardStop(
            STATUS_HISTORY_CORRUPT, f"failure history {path.name} is not usable ({why}); file left untouched"
        )

    summary = path.with_name(f"t076_{mode}_{group}_summary.json")
    if path.is_symlink() or summary.is_symlink():
        raise corrupt("symlink")
    if not path.exists():
        if slots_exist or summary.exists() or path.with_name(path.name + ".tmp").exists():
            raise corrupt("missing despite prior run evidence")
        return {"arms": {}, "incidents": []}

    def read(p: Path) -> dict[str, Any]:
        return json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=unique_object)

    try:
        doc = read(path)
        head = {k: doc[k] for k in ("schema", "run_version", "mode", "group")}
        hist, incidents = doc["arms"], doc["incidents"]
        kind, reason = doc["abort_kind"], doc["abort_reason"]
        ok = (
            head == {"schema": MONITOR_HISTORY_SCHEMA, "run_version": T076_RUN_VERSION, "mode": mode, "group": group}
            and _valid_monitor_snapshot(arms, hist, incidents, kind, reason)
        )
        if summary.exists():
            # A previous summary can predate a crash on resume. Its counters are lower bounds.
            prior = read(summary)
            old = prior["live_arm_monitor"]
            leaks = prior["private_tag_incidents"]
            ok = ok and prior["mode"] == mode and prior["group"] == group and set(old) == set(arms)
            ok = ok and _valid_monitor_snapshot(arms, old, leaks, prior["abort_kind"], prior["abort_reason"])
            ok = ok and incidents[:len(leaks)] == leaks
            ok = ok and all(old[a][k] <= hist[a][k] for a in arms for k in _HISTORY_COUNTERS)
            ok = ok and all(old[a]["rescued_by_kind"][k] <= hist[a]["rescued_by_kind"][k]
                            for a in arms for k in RESCUE_KINDS)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, ArithmeticError) as exc:
        raise corrupt(type(exc).__name__) from None
    if not ok:
        raise corrupt("inconsistent header, abort, incidents or counters")
    if incidents:
        raise T076HardStop("T076_HARD_STOP_PRIVATE_TAG_LEAK", f"private_tag_incidents: {len(incidents)}")
    return doc


def _repair_unterminated_last_line(path: Path) -> None:
    """After a hard kill the last JSONL line may lack its newline; end it so that the next append stays separate."""
    if path.is_file() and path.stat().st_size > 0:
        with os.fdopen(os.open(path, os.O_RDWR | os.O_NOFOLLOW), "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")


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
            elif reason == "dialogue_tech_failed":
                # Untampered row of a classroom that failed technically: re-run it, keep its history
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


def _run_history(base: Path, run_dir: Path, mode: str, group: str) -> tuple[Path, Path, dict[str, Any]]:
    """Shared with the launchers so a bad restart cannot overwrite logs or receipts."""
    assert_output_tree(base, run_dir)
    transcript_dir = run_dir / "transcripts"
    # Never split a run across two sets of evidence for the same four arms.
    if any(run_dir.glob(f"t076_{mode}_all_*")) or any(transcript_dir.glob(f"t076_{mode}_all_*")):
        raise T076HardStop(STATUS_HISTORY_CORRUPT, "ambiguous legacy group alias records")
    slots_jsonl = transcript_dir / f"t076_{mode}_{group}_slots.jsonl"
    monitor_hist_path = run_dir / f"t076_{mode}_{group}_monitor_history.json"
    history = load_monitor_history(
        monitor_hist_path, mode=mode, group=group, arms=select_group_arms(group), slots_exist=os.path.lexists(slots_jsonl),
    )
    return slots_jsonl, monitor_hist_path, history


async def execute_group_run(
    *,
    mode: str,
    group: str,
    run_dir: Path,
    base: Path,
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
    preflight: Optional[Mapping[str, Any]] = None,
    verify_routes: Optional[Callable[[], None]] = None,
) -> dict[str, Any]:
    """Core executable entry for Stage 1 smoke & Stage 2 full (shared by live Pro 5000 & synthetic E2E)."""
    specs = build_all_t076_arm_specs()
    target_arms = select_group_arms(group)
    group = "qwen38_eduardo_group"
    assert_no_forbidden_stage01_path(run_dir)
    slots_jsonl, monitor_hist_path, history = _run_history(base, run_dir, mode, group)
    transcript_dir = slots_jsonl.parent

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
            weight_sha256=weight_locks[mk]["lock_ids"]["weight_lock_id"],
            template_sha256=weight_locks[mk]["lock_ids"]["template_lock_id"],
            run_version=T076_RUN_VERSION,
        )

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

    # Seed the live monitor with ALL historical calls/failures/retries (never reset). The history file is
    # written before each slot row, so it can never hold less than the rows do.
    monitor = LiveArmMonitor(target_arms)
    for a, h in history["arms"].items():
        landed = [r for r in [*fully_valid.values(), *partial_resumable.values()] if r["arm_id"] == a]
        for key in _HISTORY_COUNTERS:
            if h[key] < sum(int(r[f"history_{key}"]) for r in landed):
                raise T076HardStop(
                    STATUS_HISTORY_CORRUPT, f"failure history of arm {a} holds fewer {key} than its slot records"
                )
        monitor.seed_history(a, rescued_by_kind=h["rescued_by_kind"], **{k: h[k] for k in _HISTORY_COUNTERS})
    if verify_routes is not None:
        verify_routes()
    assert_output_tree(base, run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)
    transcript_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(transcript_dir, 0o700)
    if not slots_jsonl.exists():
        # A zero-byte file is durable evidence of a start even if no slot ever lands.
        slots_jsonl.touch(mode=0o600, exist_ok=False)
        fd = os.open(transcript_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def persist_history() -> None:
        write_json_atomic(
            monitor_hist_path,
            {
                "schema": MONITOR_HISTORY_SCHEMA,
                "run_version": T076_RUN_VERSION,
                "mode": mode,
                "group": group,
                "updated_utc": _utc_now(),
                "abort_kind": monitor.abort_kind,
                "abort_reason": monitor.abort_reason,
                "incidents": monitor.incidents,
                "arms": monitor.snapshot(),
            },
        )

    if duplicate_valid_count == 0:
        _repair_unterminated_last_line(slots_jsonl)
        monitor.persist = persist_history
        persist_history()

    active_model_keys = sorted({specs[a].model_key for a in target_arms})
    slot_sem = asyncio.Semaphore(int(concurrency))
    tutor_sems = {mk: asyncio.Semaphore(int(concurrency)) for mk in active_model_keys}
    student_sem = asyncio.Semaphore(int(student_concurrency))
    rr_counter = {mk: 0 for mk in active_model_keys}
    stu_rr = 0

    newly_computed_records: list[dict[str, Any]] = []
    partial_resumed_slots = 0
    skipped_due_to_abort = 0

    async def _compute_slot(slot_idx: int, item: Mapping[str, Any]) -> dict[str, Any]:
        nonlocal stu_rr, partial_resumed_slots
        pid = str(item["problem_id"])
        aid = str(item["arm_id"])
        ridx = int(item["rollout_idx"])
        spec = specs[aid]
        mk = spec.model_key
        prob = prob_by_id[pid]
        started_utc, t0 = _utc_now(), time.monotonic()

        tc_list = tutor_clients_by_model[mk]
        t_client = tc_list[rr_counter[mk] % len(tc_list)]
        rr_counter[mk] += 1
        s_client = student_clients[stu_rr % len(student_clients)]
        stu_rr += 1

        prior = partial_resumable.get((pid, aid, ridx))
        ledger = SlotLedger(monitor, aid)
        teacher_tel_recs: list[dict[str, Any]] = []
        stu_int_tel_recs: list[dict[str, Any]] = []
        resumed = prior is not None and not bool(prior.get("dialogue_tech_failed", False))
        existing_pt = None
        if resumed:
            # Keep the original dialogue, valid judgments and valid samples; redo only what failed
            partial_resumed_slots += 1
            roll = dict(prior)
            existing_pt = prior.get("posttest_samples")
            if roll["dialogue_grader_tech_failed"]:
                roll.update(
                    await regrade_failed_dialogue_turns(
                        record=roll, spec=spec, problem=str(prob["problem"]), gold_answer=str(prob["answer"]),
                        grader=grader, tokenizer=tokenizers[mk], monitor=ledger,
                    )
                )
        else:
            for dlg_att in range(int(max_retries_per_slot) + 1):
                ledger.check_not_aborted()
                if dlg_att > 0:
                    ledger.record(aid, retries=1)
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
                    weight_sha256=weight_locks[mk]["lock_ids"]["weight_lock_id"],
                    template_sha256=weight_locks[mk]["lock_ids"]["template_lock_id"],
                    tutor_semaphore=tutor_sems[mk],
                    student_semaphore=student_sem,
                    monitor=ledger,
                    run_version=T076_RUN_VERSION,
                    is_final_attempt=(dlg_att == int(max_retries_per_slot)),
                )
                teacher_tel_recs = roll.pop("_teacher_telemetry_records")
                stu_int_tel_recs = roll.pop("_student_interaction_telemetry_records")
                if not roll["dialogue_tech_failed"]:
                    if dlg_att > 0:
                        ledger.record(aid, rescued_retries=1, rescued_kind="dialogue_rerun")
                    break
        dialogue_s = time.monotonic() - t0

        t1 = time.monotonic()
        if roll["dialogue_tech_failed"]:
            # Dialogue itself failed after retries -> do not fabricate posttest scores
            final_valid = False
            rec: dict[str, Any] = {
                **roll,
                **{k: None for k in ("tiered_gw", "tiered_pre_acc", "tiered_post_acc", "eduardo_g", "eduardo_pre_acc", "eduardo_post_acc")},
            }
        else:
            judge_slot_recs: list[dict[str, Any]] = []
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
                monitor=ledger,
                problem_id=pid,
                rollout_idx=ridx,
                judge_telemetry_sink=judge_slot_recs,
            )
            pt_stu_recs = pt_res.pop("_student_posttest_telemetry_records")
            telemetry = summarize_classroom_telemetry(
                teacher_records=teacher_tel_recs,
                student_interaction_records=stu_int_tel_recs,
                student_posttest_records=pt_stu_recs,
                judge_records=judge_slot_recs,
                messages=roll["messages"],
                tokenizer=tokenizers[mk],
                assume_thinking=bool(roll.get("assume_thinking", True)),
            )
            if resumed:
                telemetry = {
                    **dict(prior.get("telemetry") or {}),
                    **({"judge": telemetry["judge"]} if judge_slot_recs else {}),
                }
            # A classroom whose solve judgment is missing is incomplete, even with a complete posttest
            final_valid = (
                bool(pt_res["all_posttest_complete"])
                and not roll["dialogue_grader_tech_failed"]
                and isinstance(roll["ever_solved"], bool)
            )
            rec = {
                **roll,
                "cache_binding": build_cache_binding(
                    spec=spec,
                    problem_id=pid,
                    rollout_idx=ridx,
                    weight_sha256=weight_locks[mk]["lock_ids"]["weight_lock_id"],
                    template_sha256=weight_locks[mk]["lock_ids"]["template_lock_id"],
                    run_version=T076_RUN_VERSION,
                    conversation_digest=compute_conversation_digest(roll["messages"]),
                    posttest_digest=pt_res["posttest_digest"],
                    dialogue_grade_digest=compute_dialogue_grade_digest(roll["dialogue_grade_turns"]),
                ),
                **{
                    k: pt_res[k]
                    for k in (
                        "posttest_samples", "scores_t051_parity", "tiered_gw", "tiered_pre_acc", "tiered_post_acc",
                        "eduardo_g", "eduardo_pre_acc", "eduardo_post_acc", "terminal_missing_samples",
                    )
                },
                "telemetry": telemetry,
            }

        # Slot totals = earlier runs of this slot + this run
        tot = ledger.totals()
        hist = {
            k: int((prior or {}).get(f"history_{k}", 0)) + tot[k] for k in _HISTORY_COUNTERS
        }
        prior_kinds = (prior or {}).get("rescued_by_kind") or {}
        segment = {
            "kind": "resume" if resumed else "full",
            "started_utc": started_utc,
            "ended_utc": _utc_now(),
            "elapsed_s": round(time.monotonic() - t0, 3),
            "dialogue_s": round(dialogue_s, 3),
            "posttest_s": round(time.monotonic() - t1, 3),
        }
        segments = list((prior or {}).get("timing_segments") or []) + [segment]
        rec.update(
            {
                "final_valid": final_valid,
                "tech_failed": not final_valid,
                **{f"history_{k}": v for k, v in hist.items()},
                "history_failures": hist["final_failures"],
                **hist,
                "failures": hist["final_failures"],
                "rescued_by_kind": {k: int(prior_kinds.get(k, 0)) + tot["rescued_by_kind"][k] for k in RESCUE_KINDS},
                "started_utc": segments[0]["started_utc"],
                "ended_utc": segment["ended_utc"],
                "elapsed_s": round(sum(x["elapsed_s"] for x in segments), 3),
                "timing_segments": segments,
            }
        )
        return rec

    async def _run_one(slot_idx: int, item: Mapping[str, Any]) -> None:
        nonlocal skipped_due_to_abort
        async with slot_sem:
            if monitor.abort_event.is_set():
                skipped_due_to_abort += 1
                return
            try:
                rec = await _compute_slot(slot_idx, item)
                persist_history()
                _append_jsonl_0600(slots_jsonl, rec)
                newly_computed_records.append(rec)
                persist_history()
            except T076BatchAbort:
                skipped_due_to_abort += 1
            except Exception as exc:
                # Unexpected error: stop dispatching everywhere, keep the history, report the first one
                internal_errors.append(exc)
                monitor.trip(ABORT_INTERNAL_ERROR, f"HARD STOP: unexpected {type(exc).__name__} in slot")

    internal_errors: list[Exception] = []
    if duplicate_valid_count == 0 and not monitor.abort_event.is_set():
        outer_tasks = asyncio.all_tasks()
        try:
            await asyncio.gather(*(_run_one(idx, it) for idx, it in enumerate(pending)))
            # Requests already in flight when the batch stopped: let them end, they send nothing new
            while leftovers := asyncio.all_tasks() - outer_tasks:
                await asyncio.gather(*leftovers, return_exceptions=True)
        finally:
            persist_history()
        if internal_errors:
            raise internal_errors[0]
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

    report["abort_kind"] = monitor.abort_kind
    report["private_tag_incidents"] = list(monitor.incidents)
    report["preflight"] = dict(preflight or {})

    summary_path = run_dir / f"t076_{mode}_{group}_summary.json"
    write_json_atomic(summary_path, report)

    snap = monitor.snapshot()
    total_calls = sum(v["calls"] for v in snap.values())
    total_failures = sum(v["failures"] for v in snap.values())
    if duplicate_valid_count > 0:
        status = "T076_HARD_STOP_DUPLICATE_CACHE_SLOTS"
        rc = 2
    elif monitor.abort_kind == ABORT_PRIVATE_TAG:
        status = "T076_HARD_STOP_PRIVATE_TAG_LEAK"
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
    for kind in RESCUE_KINDS:
        print(f"rescued_{kind}: {sum(v['rescued_by_kind'][kind] for v in snap.values())}")
    print(f"student_requests_checked: {sum(v['student_requests_checked'] for v in snap.values())}")
    print(f"private_tag_incidents: {len(monitor.incidents)}")
    recon = report["reconciliation"]
    print(f"planned_posttest_attempts: {recon['planned_posttest_attempts']}")
    print(f"observed_posttest_attempts: {recon['observed_posttest_attempts']}")
    print(f"dialogue_judge_failed_slots: {recon['dialogue_judge_failed_slots_count']}")
    print(f"missing_solve_slots: {recon['missing_solve_slots_count']}")
    print(f"missing_timing_slots: {recon['missing_timing_slots_count']}")
    for arm in target_arms:
        gm = report["grading_and_memory"][arm]
        el = report["timing"]["per_arm_elapsed_s"][arm]
        print(
            f"arm_{arm}: calls={snap[arm]['calls']} final_failures={snap[arm]['final_failures']} "
            f"rescued={snap[arm]['rescued_retries']} posttest_sources={gm['posttest_grade_sources']} "
            f"memory_turn1={gm['memory_turn1_injected']} "
            f"memory_turn2plus={gm['memory_turn2plus_injected']}/{gm['memory_turn2plus_turns']} "
            f"four_lines={gm['memory_turn2plus_four_lines']} elapsed_mean_s={el['mean']} elapsed_p95_s={el['p95']}"
        )
    print(f"first_started_utc: {report['timing']['first_started_utc']}")
    print(f"last_ended_utc: {report['timing']['last_ended_utc']}")
    print(f"closed_ok: {closed_ok}")
    print(f"comparable_results_valid: {report['comparable_results_valid']}")
    print(f"newly_computed_slots: {len(newly_computed_records)}")
    print(f"reused_cached_slots: {len(fully_valid)}")
    print(f"partial_resumed_slots: {partial_resumed_slots}")
    print(f"manifest_sha256: {report['manifest_sha256']}")
    return {"status": status, "rc": rc, "report": report, "summary_path": str(summary_path)}


async def _run_live(args: argparse.Namespace) -> int:
    """Pro 5000 live entry. Every gate below raises T076HardStop before any model call."""
    from unittest.mock import patch as _mock_patch

    specs = build_all_t076_arm_specs()
    target_arms = select_group_arms(args.group)
    run_dir = Path(args.run_dir)
    base = Path(args.base)

    # 1. Run directory and explicit pretest evidence mode
    assert_no_forbidden_stage01_path(run_dir)
    assert_output_tree(base, run_dir)
    if not is_valid_evidence_mode(args.pretest_evidence_mode):
        raise T076HardStop(
            "T076_PRETEST_EVIDENCE_MODE_NOT_SELECTED",
            "--pretest-evidence-mode is required and must be raw_and_report (all three checks; Inbox #16)",
        )
    if args.mode == "full" and not args.confirm_stage1_passed:
        raise T076HardStop("T076_HARD_STOP_STAGE1_NOT_CONFIRMED", "full run requires --confirm-stage1-passed")

    # 2. Grading packages: versions and where they are really imported from
    pkg_check = check_grading_packages(base=base, base_env_dir=args.base_env_dir, isolated_site_dir=args.isolated_site_dir)
    print_grading_packages(pkg_check)
    if not pkg_check["ok"]:
        raise T076HardStop("T076_GRADING_PACKAGES_FAILED", f"grading packages: {pkg_check['errors']}")

    from openai import AsyncOpenAI
    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
    from training.cs_bsp_t052.eval_dev100_4b import attach_t051_pretest_strict
    from training.t049_test_sw.pretest import load_pretest_ckpt

    # 3. Frozen data, pretest evidence, 178+100 keys, 100-problem author mapping
    pretest_path = Path(args.pretest_ckpt) if args.pretest_ckpt else dev100_data_paths(base)["pretest_ckpt"]
    author_lookup: dict[str, dict[str, Any]] = {}
    manifest = verify_dev100_pretest_manifest(
        author_lookup_out=author_lookup,
        base_dir=base,
        evidence_mode=args.pretest_evidence_mode,
        pretest_ckpt_path=pretest_path,
        recorded_pretest_sha256=args.recorded_pretest_sha256,
    )
    print_dev100_manifest(manifest)
    if not manifest["ok"]:
        raise T076HardStop("T076_HARD_STOP_PRETEST_OR_DATA", f"pretest/data checks: {manifest['errors'][:8]}")
    all_problems = _load_locked_dev100_problems(
        base, run_dir, author_lookup, load_pretest_ckpt(pretest_path), load_t051_dev100_dataset, attach_t051_pretest_strict, _mock_patch
    )
    if args.mode == "smoke":
        selected_problems = all_problems[:STAGE1_SMOKE_PROBLEM_COUNT]
        rollouts_per_prob = STAGE1_SMOKE_ROLLOUTS_PER_PROBLEM
    else:
        selected_problems = all_problems
        rollouts_per_prob = STAGE2_FULL_ROLLOUTS_PER_PROBLEM

    # 4. Weights, tokenizers, templates (teachers, student, judge)
    locks, tokenizers, lock_errors = verify_all_model_locks(
        qwen38_dir=Path(args.qwen38_dir),
        eduardo_dir=Path(args.eduardo_dir),
        qwen4_dir=Path(args.qwen4_dir),
        student_dir=Path(args.student_dir),
    )
    for lock in locks.values():
        if "shard_count" in lock and "model_key" in lock:
            print_weight_lock(lock)
    if lock_errors:
        raise T076HardStop("T076_HARD_STOP_WEIGHT_OR_TEMPLATE_LOCK", f"weights/templates: {lock_errors}")

    # 5. Services answer under the expected model names
    api_bases_by_model = {
        "qwen38_27b": _split_urls(args.qwen38_api_bases),
        "eduardo_27b": _split_urls(args.eduardo_api_bases),
    }
    active_model_keys = sorted({specs[a].model_key for a in target_arms})
    student_bases = _split_urls(args.student_api_bases)
    judge_bases = _split_urls(args.qwen4_api_base)
    routes = [(api_bases_by_model[mk], T076_SERVED_MODEL_NAMES[mk], mk) for mk in active_model_keys]
    routes += [(student_bases, args.student_model_name, "student"), (judge_bases, args.qwen4_model_name, "judge")]
    for urls, served, what in routes:
        if not urls:
            raise T076HardStop("T076_HARD_STOP_SERVICE_ROUTING", f"missing API base for {what}")

    def verify_routes() -> None:
        # Defer even GET /models until history and landed slot counters agree.
        for urls, served, what in routes:
            for url in urls:
                try:
                    verify_served_model_identity(url, served)
                except Exception as exc:
                    raise T076HardStop(
                        "T076_HARD_STOP_SERVICE_ROUTING", f"{what} routing mismatch: {type(exc).__name__}"
                    ) from None

    def client(url: str, timeout_s: float) -> AsyncOpenAI:
        return AsyncOpenAI(base_url=url, api_key="EMPTY", max_retries=0, timeout=timeout_s)

    tutor_clients = {mk: [client(u, TUTOR_TIMEOUT_S) for u in api_bases_by_model[mk]] for mk in active_model_keys}
    student_clients = [client(u, STUDENT_TIMEOUT_S) for u in student_bases]
    judge_client = client(judge_bases[0], JUDGE_TIMEOUT_S)
    print(
        f"client_max_retries: 0 timeouts_s: tutor={TUTOR_TIMEOUT_S:.0f} "
        f"student={STUDENT_TIMEOUT_S:.0f} judge={JUDGE_TIMEOUT_S:.0f}"
    )
    try:
        res = await execute_group_run(
            mode=args.mode,
            group=args.group,
            run_dir=run_dir,
            base=base,
            problems=selected_problems,
            rollouts_per_prob=rollouts_per_prob,
            tokenizers=tokenizers,
            weight_locks=locks,
            template_probes={mk: locks[mk]["template_probe"] for mk in active_model_keys},
            tutor_clients_by_model=tutor_clients,
            student_clients=student_clients,
            student_model_name=args.student_model_name,
            grader=Qwen4HybridGrader(client=judge_client, model=args.qwen4_model_name, max_attempts=JUDGE_MAX_ATTEMPTS),
            concurrency=int(args.concurrency),
            student_concurrency=int(args.student_concurrency),
            verify_routes=verify_routes,
            preflight={"grading_packages": pkg_check, "dev100_manifest": manifest},
        )
    finally:
        for c in [*(c for cs in tutor_clients.values() for c in cs), *student_clients, judge_client]:
            await c.close()
    return int(res["rc"])


def _split_urls(raw: Optional[str]) -> list[str]:
    return [u.strip() for u in (raw or "").split(",") if u.strip()]


def _load_locked_dev100_problems(
    base: Path, run_dir: Path, author_lookup: Mapping[str, Any], pretest_map: Mapping[Any, Any],
    load_dataset: Any, attach_pretest: Any, patch: Any,
) -> list[dict[str, Any]]:
    """Dev-100 problems from the locked inputs only.

    The frozen loader would fall back to older author mappings or rebuild one from training data, and would
    hash the parquet; both are replaced here (locked mapping in, no file hashing per the 2026-12-26 rule).
    """
    paths = dev100_data_paths(base)

    def no_rebuild(*_a: Any, **_k: Any) -> Any:
        raise T076HardStop("T076_HARD_STOP_AUTHOR_LOOKUP", "rebuilding the author mapping is not allowed")

    mod = "training.cs_bsp_t051.dataset_and_pretest"
    with patch(f"{mod}.resolve_author_transfer_lookup", return_value=author_lookup), patch(
        f"{mod}.check_author_overlap", side_effect=no_rebuild
    ), patch("training.headroom_test.headroom_runner.file_sha256", return_value="SKIPPED_NO_FILE_HASH_POLICY_20261226"):
        ds = load_dataset(
            base=base, run_dir=run_dir, val_parquet=paths["val_parquet"], t023_jsonl=paths["t023_jsonl"],
            source_pretest_jsonl=paths["source_pretest_jsonl"], verify_sha256=False,
        )
    if set(author_lookup) != {str(p["source_id"]) for p in ds["problems"]}:
        raise T076HardStop("T076_HARD_STOP_AUTHOR_LOOKUP", "author mapping source set mismatch")
    problems, _ = attach_pretest(ds["problems"], pretest_map)
    want = {(str(p["source_id"]), str(v["variant_id"])) for p in problems for v in p["selfbuilt_variants"]}
    want |= {(str(p["source_id"]), "author_transfer") for p in problems if p.get("author_variant")}
    if len(problems) != 100 or len(want) != 278 or set(pretest_map) != want:
        raise T076HardStop(
            "T076_HARD_STOP_PRETEST_OR_DATA",
            f"expected 100 problems and exactly 178+100 pretest keys: problems={len(problems)}, keys={len(want)}, "
            f"missing={len(want - set(pretest_map))}, extra={len(set(pretest_map) - want)}",
        )
    return sorted(problems, key=lambda p: str(p["source_id"]))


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
    parser.add_argument(
        "--pretest-evidence-mode",
        default=None,
        help="REQUIRED for smoke/full, no default; only raw_and_report (all three checks) is accepted",
    )
    parser.add_argument("--recorded-pretest-sha256", default=None)
    parser.add_argument("--base-env-dir", default=None)
    parser.add_argument("--isolated-site-dir", default=None)
    parser.add_argument("--qwen38-dir", default=T076_DEFAULT_MODEL_PATHS["qwen38_27b"])
    parser.add_argument("--eduardo-dir", default=T076_DEFAULT_MODEL_PATHS["eduardo_27b"])
    parser.add_argument("--qwen4-dir", default=T076_DEFAULT_MODEL_PATHS["qwen4_judge"])
    parser.add_argument("--student-dir", default=T076_DEFAULT_MODEL_PATHS["student_llama8b"])
    parser.add_argument("--qwen38-api-bases", default="")
    parser.add_argument("--eduardo-api-bases", default="")
    parser.add_argument("--student-api-bases", default="")
    parser.add_argument("--student-model-name", default="student-8b")
    parser.add_argument("--qwen4-api-base", default="")
    parser.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--student-concurrency", type=int, default=16)
    parser.add_argument("--confirm-stage1-passed", action="store_true")
    parser.add_argument("--check-history-only", action="store_true")
    args = parser.parse_args(argv)
    if args.group == "all":
        args.group = "qwen38_eduardo_group"

    if args.check_history_only and args.mode == "dry-run":
        parser.error("--check-history-only requires a run mode")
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

    try:
        if args.check_history_only:
            _run_history(Path(args.base), Path(args.run_dir), args.mode, args.group)
            return 0
        return asyncio.run(_run_live(args))
    except T076HardStop as exc:
        status, detail = exc.status, str(exc)
    except Exception as exc:
        status, detail = "T076_HARD_STOP_UNEXPECTED_ERROR", type(exc).__name__
    print(f"status: {status}")
    print("rc: 2")
    print(f"ERROR: {detail}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
