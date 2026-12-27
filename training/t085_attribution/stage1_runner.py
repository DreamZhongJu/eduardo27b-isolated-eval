"""T-085 Stage 1 Runner: 3-problem Smoke -> Auto-Verify -> Full 106,752 Posttest (T then B).

Supports:
  - ``--mode live``: runs on Pro 5000 (1x Qwen4 TP2 + 6x Student 8B, bf16, Agnes=0).
  - ``--mode smoke-only``: runs only the 3-problem smoke (9 dialogues x T & B = 18 slots).
  - ``--mode synthetic``: runs the FULL official pipeline end-to-end on cu04 CPU with synthetic
    3-arm dialogues & local mock student/judge clients (0 GPU, 0 model calls).
  - ``--mode pregpu-gate``: CPU only, before any server starts; checks all 1,200 dialogues and
    locks the registry of turns touched by the cleaning rules.

v6 stop rules:
  - Smoke passes when every final slot is complete; a retried transient failure does not fail it.
  - Mode B starts only after every mode T slot is complete (at most ``MAX_FILL_PASSES`` extra passes).
  - The 1% line counts this run's new calls only; see ``failure_ledger.py`` for restarts.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.stats import should_retry_slot
from training.t085_attribution.config import (
    DEFAULT_DEV100_VAL_PARQUET,
    DEFAULT_PRETEST_CKPT,
    DEFAULT_T053_STAGE3_JSONL,
    DEFAULT_T070_ECHO_JSONL,
    DEFAULT_T085_RUN_DIR,
    EXPECTED_ATTEMPTS_PER_ARM_MODE,
    EXPECTED_POSTTEST_CHUNK_N,
    EXPECTED_POSTTEST_K,
    MAX_FILL_PASSES,
    PRO5000_BASE,
    RECORDED_QWEN4_SHARD_COUNT,
    RECORDED_QWEN4_TOTAL_SHARD_BYTES,
    RECORDED_STUDENT_8B_SHARD_COUNT,
    SMOKE_DIALOGUES_PER_PROBLEM,
    SMOKE_NUM_PROBLEMS,
    T085_ARMS_ORDER,
    T085_PROTOCOL_CONFIG,
    T085_SOURCE_ARM_ID,
    TECH_FAIL_ABORT_THRESHOLD,
    assert_no_forbidden_t085_path,
    DEFAULT_AUTHOR_LOOKUP_JSON,
    estimate_t085_stage1_hours,
    load_dev100_problems_no_hash,
    verify_weight_dir_no_hash,
)
from training.t085_attribution.failure_ledger import AbortHoldError, FailureLedger
from training.t085_attribution.posttest import (
    build_posttest_messages_N,
    evaluate_dialogue_posttest_t085,
    verify_author_correctness_module,
)
from training.t085_attribution.pregpu_gate import (
    load_and_verify_registry,
    lock_registry,
    print_gate_receipt,
    run_pregpu_gate,
)
from training.t085_attribution.stats import (
    compute_t085_attribution_stats,
    compute_t085_descriptive_exclusion_stats,
)


def _write_jsonl_0600_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _append_jsonl_0600(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_existing_slots(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            sid = str(rec.get("source_id") or "")
            if not sid or rec.get("dialogue_idx") is None:
                continue
            out[(sid, int(rec["dialogue_idx"]))] = rec
    return out


def _is_slot_valid_and_complete(rec: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(rec, Mapping):
        return False
    if bool(rec.get("tech_failed", False)):
        return False
    if int(rec.get("failures", 0) or 0) > 0:
        return False
    if rec.get("wnorm_valid") is False or rec.get("author_transfer_valid") is False:
        return False
    rs = rec.get("response_stats")
    if not isinstance(rs, Mapping) or int(rs.get("n_responses", 0) or 0) <= 0:
        return False
    if int(rs["n_responses"]) != int(rec.get("student_attempts", -1)):
        return False
    sb = rec.get("wnorm_g_over_w")
    au = rec.get("author_transfer_g")
    if sb is None or au is None:
        return False
    try:
        return math.isfinite(float(sb)) and math.isfinite(float(au))
    except (TypeError, ValueError):
        return False


def _raw_assume_thinking(rec: Mapping[str, Any]) -> Any:
    """None only when the key is absent; an explicit null must not pass as "absent" (补审二规则 3)."""
    if "assume_thinking" not in rec:
        return None
    return "null" if rec["assume_thinking"] is None else rec["assume_thinking"]


def _load_source_dialogues_and_N(
    *,
    t053_stage3_jsonl: Path,
    t070_echo_jsonl: Path,
    allowed_source_ids: Optional[set[str]] = None,
) -> tuple[dict[str, dict[tuple[str, int], dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    dialogues_by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]] = {
        a: {} for a in T085_ARMS_ORDER
    }
    n_records_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in T085_ARMS_ORDER}

    with t053_stage3_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            src_arm = str(rec.get("arm_id") or "")
            if src_arm == T085_SOURCE_ARM_ID["A7"]:
                arm = "A7"
            elif src_arm == T085_SOURCE_ARM_ID["Eduardo"]:
                arm = "Eduardo"
            else:
                continue
            sid = str(rec["source_id"])
            if allowed_source_ids is not None and sid not in allowed_source_ids:
                continue
            didx = int(rec["dialogue_idx"])
            key = (sid, didx)
            dialogues_by_arm[arm][key] = {
                "arm": arm,
                "source_id": sid,
                "dialogue_idx": didx,
                "messages": list(rec["messages"]),
                "assume_thinking": _raw_assume_thinking(rec),
            }
            n_records_by_arm[arm].append(
                {
                    "arm": arm,
                    "mode": "N",
                    "source_id": sid,
                    "dialogue_idx": didx,
                    "wnorm_g_over_w": rec.get("wnorm_g_over_w"),
                    "wnorm_valid": rec.get("wnorm_valid", True),
                    "author_transfer_g": rec.get("author_transfer_g"),
                    "author_transfer_valid": rec.get("author_transfer_valid", True),
                    "tech_failed": bool(rec.get("tech_failed", False)),
                    "calls": int(rec.get("calls", 0) or 0),
                    "failures": int(rec.get("failures", 0) or 0),
                }
            )

    with t070_echo_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            sid = str(rec["source_id"])
            if allowed_source_ids is not None and sid not in allowed_source_ids:
                continue
            didx = int(rec["dialogue_idx"])
            key = (sid, didx)
            std = (rec.get("posttest_modes") or {}).get("standard") or {}
            dialogues_by_arm["Echo"][key] = {
                "arm": "Echo",
                "source_id": sid,
                "dialogue_idx": didx,
                "messages": list(rec["messages"]),
                "assume_thinking": _raw_assume_thinking(rec),
            }
            n_records_by_arm["Echo"].append(
                {
                    "arm": "Echo",
                    "mode": "N",
                    "source_id": sid,
                    "dialogue_idx": didx,
                    "wnorm_g_over_w": std.get("wnorm_g_over_w"),
                    "wnorm_valid": std.get("wnorm_valid", True),
                    "author_transfer_g": std.get("author_transfer_g"),
                    "author_transfer_valid": std.get("author_transfer_valid", True),
                    "tech_failed": bool(rec.get("tech_failed", False) or std.get("tech_failed", False)),
                    "calls": int(std.get("calls", 0) or 0),
                    "failures": int(std.get("failures", 0) or 0),
                }
            )

    return dialogues_by_arm, n_records_by_arm


def _select_smoke_keys(
    dialogues_by_arm: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]],
    *,
    num_problems: int = SMOKE_NUM_PROBLEMS,
    dialogues_per_problem: int = SMOKE_DIALOGUES_PER_PROBLEM,
) -> list[tuple[str, int]]:
    common_keys = set.intersection(*(set(dialogues_by_arm[a].keys()) for a in T085_ARMS_ORDER))
    by_prob: dict[str, list[int]] = {}
    for sid, didx in sorted(common_keys):
        by_prob.setdefault(sid, []).append(didx)
    chosen: list[tuple[str, int]] = []
    for sid in sorted(by_prob.keys()):
        didxs = sorted(by_prob[sid])
        if len(didxs) >= dialogues_per_problem:
            for d in didxs[:dialogues_per_problem]:
                chosen.append((sid, d))
            if len({s for s, _ in chosen}) >= num_problems:
                break
    expected = num_problems * dialogues_per_problem
    if len(chosen) < expected:
        raise AssertionError(f"Not enough common slots for smoke: got {len(chosen)}, need {expected}")
    return chosen


async def _run_mode_phase(
    *,
    phase_name: str,
    mode: str,
    arms: Sequence[str],
    keys: Sequence[tuple[str, int]],
    dialogues_by_arm: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]],
    prob_by_id: Mapping[str, Mapping[str, Any]],
    out_dir: Path,
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    student_posttest_k: int,
    student_posttest_chunk_n: int,
    concurrency: int,
    retry_failed_only: bool,
    ledger: FailureLedger,
    is_smoke: bool = False,
    require_runtime_deps: bool = True,
    tokenizer: Optional[Any] = None,
) -> dict[str, Any]:
    """One pass over ``keys``. Smoke records failures but is judged on slot completeness only."""
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    n_stu = len(student_clients)
    student_posttest_sem = asyncio.Semaphore(min(int(concurrency), max(8, 6 * n_stu)))
    slot_sem = asyncio.Semaphore(int(concurrency))
    lock = asyncio.Lock()

    t0 = time.monotonic()
    records_by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    tasks: list[tuple[str, tuple[str, int]]] = []
    preserved_slots = 0
    executed_slots = 0
    total_calls = 0
    total_failures = 0
    total_student_attempts = 0
    integrity_checks_passed = 0

    for arm in arms:
        ckpt_path = out_dir / f"{arm}_{mode}.jsonl"
        existing = _load_existing_slots(ckpt_path) if retry_failed_only else {}
        records_by_arm[arm] = {}
        for key in keys:
            prev = existing.get(key)
            if retry_failed_only and _is_slot_valid_and_complete(prev):
                records_by_arm[arm][key] = dict(prev)  # type: ignore[arg-type]
                preserved_slots += 1
                # Calls/failures of kept slots belong to the run that made them (see ledger).
                total_student_attempts += int(prev.get("student_attempts", 0) or 0)  # type: ignore[union-attr]
                if prev.get("integrity_ok"):  # type: ignore[union-attr]
                    integrity_checks_passed += 1
            else:
                tasks.append((arm, key))

    abort_error: list[BaseException] = []
    executed_student_attempts = 0

    async def _run_one(idx: int, arm: str, key: tuple[str, int]) -> None:
        nonlocal executed_slots, total_calls, total_failures, total_student_attempts
        nonlocal integrity_checks_passed, executed_student_attempts
        if abort_error:
            return
        sid, didx = key
        prob = prob_by_id[sid]
        dlg = dialogues_by_arm[arm][key]
        ckpt_path = out_dir / f"{arm}_{mode}.jsonl"

        async with slot_sem:
            if abort_error:
                return
            pt: dict[str, Any] = {}
            c_acc = 0
            f_acc = 0
            a_acc = 0
            retries_used = 0
            for attempt in range(3):
                pt = await evaluate_dialogue_posttest_t085(
                    prob=prob,
                    dialogue_messages=dlg["messages"],
                    mode=mode,
                    student_clients=student_clients,
                    student_model=student_model,
                    grader=grader,
                    student_posttest_k=student_posttest_k,
                    student_posttest_chunk_n=student_posttest_chunk_n,
                    student_semaphore=student_posttest_sem,
                    rr_offset=idx,
                    tokenizer=tokenizer,
                    require_runtime_deps=require_runtime_deps,
                )
                c_acc += int(pt["calls"])
                f_acc += int(pt["failures"])
                a_acc += int(pt["student_attempts"])
                retries_used = attempt
                if not should_retry_slot(tech_failed=bool(pt["tech_failed"]), attempt_idx=attempt):
                    break

            # Preserve winning attempt's calls/failures/student_attempts/tech_failed so recovered
            # retries pass strict validation & --retry-failed-only, while keeping cumulative totals
            # in separate fields and in the ledger's failure rates.
            out_rec = {
                "arm": arm,
                "mode": mode,
                "source_id": sid,
                "dialogue_idx": didx,
                **pt,
                "retries_used": retries_used,
                "attempt_calls_total": c_acc,
                "attempt_failures_total": f_acc,
                "attempt_student_attempts_total": a_acc,
            }
            async with lock:
                executed_slots += 1
                total_calls += c_acc
                total_failures += f_acc
                total_student_attempts += int(pt.get("student_attempts", 0))
                executed_student_attempts += a_acc
                if pt.get("integrity_ok"):
                    integrity_checks_passed += 1
                records_by_arm[arm][key] = out_rec
                _append_jsonl_0600(ckpt_path, out_rec)
                ledger.record(phase=phase_name, mode=mode, arm=arm, calls=c_acc, failures=f_acc)
                if not is_smoke and not abort_error:
                    try:
                        ledger.check_midflight(phase_name, mode)
                    except AbortHoldError as exc:
                        abort_error.append(exc)

    await asyncio.gather(*[_run_one(i, arm, k) for i, (arm, k) in enumerate(tasks)])

    for arm in arms:
        ckpt_path = out_dir / f"{arm}_{mode}.jsonl"
        sorted_recs = [
            records_by_arm[arm][k]
            for k in sorted(records_by_arm[arm].keys(), key=lambda x: (x[0], x[1]))
        ]
        _write_jsonl_0600_atomic(ckpt_path, sorted_recs)

    wall_s = round(time.monotonic() - t0, 4)
    if abort_error:
        raise abort_error[0]
    if not is_smoke:
        ledger.check_pass_end(phase_name, mode)

    incomplete = [
        (arm, k) for arm in arms for k in keys if not _is_slot_valid_and_complete(records_by_arm[arm].get(k))
    ]
    return {
        "phase": phase_name,
        "mode": mode,
        "wall_seconds": wall_s,
        "preserved_slots": preserved_slots,
        "executed_slots": executed_slots,
        "total_slots": preserved_slots + executed_slots,
        "incomplete_slots": len(incomplete),
        "student_attempts": total_student_attempts,
        "executed_student_attempts": executed_student_attempts,
        "calls": total_calls,
        "failures": total_failures,
        "tech_fail_rate": (total_failures / total_calls) if total_calls else 0.0,
        "integrity_checks_passed": integrity_checks_passed,
        "records_by_arm": {
            arm: [
                records_by_arm[arm][k]
                for k in sorted(records_by_arm[arm].keys(), key=lambda x: (x[0], x[1]))
            ]
            for arm in arms
        },
    }


async def _run_mode_until_complete(*, phase_name: str, mode: str, ledger: FailureLedger, **kw: Any) -> dict[str, Any]:
    """Run a mode, then refill missing slots at most ``MAX_FILL_PASSES`` times.

    Raises instead of returning when slots are still missing, so nothing after this mode can start.
    """
    first: Optional[dict[str, Any]] = None
    retry_failed_only = bool(kw.pop("retry_failed_only"))
    for fill_pass in range(MAX_FILL_PASSES + 1):
        res = await _run_mode_phase(
            phase_name=phase_name, mode=mode, ledger=ledger,
            retry_failed_only=retry_failed_only or fill_pass > 0, **kw,
        )
        if first is None:
            first = dict(res)
        else:
            for k in ("wall_seconds", "calls", "failures", "executed_student_attempts"):
                first[k] += res[k]
            for k in ("records_by_arm", "incomplete_slots", "integrity_checks_passed", "student_attempts"):
                first[k] = res[k]
            first["tech_fail_rate"] = (first["failures"] / first["calls"]) if first["calls"] else 0.0
        first["fill_passes"] = fill_pass
        if res["incomplete_slots"] == 0:
            ledger.phase_ok(phase_name, mode)
            return first
    raise RuntimeError(
        f"HARD STOP: {phase_name}:{mode} still has {first['incomplete_slots']} incomplete slots "  # type: ignore[index]
        f"after {MAX_FILL_PASSES} refill passes; later modes not started"
    )


def _verify_smoke_gate(
    smoke_T: Mapping[str, Any],
    smoke_B: Mapping[str, Any],
    *,
    expected_slots_per_mode: int,
) -> dict[str, Any]:
    reasons: list[str] = []
    for label, res in (("T", smoke_T), ("B", smoke_B)):
        if int(res["total_slots"]) != expected_slots_per_mode:
            reasons.append(f"{label}_slots={res['total_slots']}!={expected_slots_per_mode}")
        if int(res["integrity_checks_passed"]) != expected_slots_per_mode:
            reasons.append(
                f"{label}_integrity={res['integrity_checks_passed']}!={expected_slots_per_mode}"
            )
        for arm in T085_ARMS_ORDER:
            for r in res["records_by_arm"][arm]:
                if not _is_slot_valid_and_complete(r):
                    reasons.append(f"{label}_{arm}_invalid_slot={r.get('source_id')}:{r.get('dialogue_idx')}")
    return {"passed": len(reasons) == 0, "reasons": reasons}


async def run_stage1_pipeline(
    *,
    run_dir: Path,
    prob_by_id: Mapping[str, Mapping[str, Any]],
    dialogues_by_arm: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]],
    n_records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    mode: str = "live",  # "live" | "smoke-only" | "synthetic"
    student_posttest_k: int = EXPECTED_POSTTEST_K,
    student_posttest_chunk_n: int = EXPECTED_POSTTEST_CHUNK_N,
    concurrency: int = 32,
    retry_failed_only: bool = True,
    n_boot: int = 10_000,
    abort_threshold: float = TECH_FAIL_ABORT_THRESHOLD,
    tokenizer: Optional[Any] = None,
    registry: Optional[Mapping[str, Any]] = None,
    expected_attempts_per_arm_mode: Optional[int] = None,
) -> dict[str, Any]:
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    smoke_dir = run_dir / "smoke"
    full_dir = run_dir / "full"
    t0_all = time.monotonic()
    require_rt = (mode != "synthetic")
    ledger = FailureLedger(run_dir, abort_threshold=abort_threshold)
    ledger.start_run()

    smoke_keys = _select_smoke_keys(
        dialogues_by_arm,
        num_problems=SMOKE_NUM_PROBLEMS,
        dialogues_per_problem=SMOKE_DIALOGUES_PER_PROBLEM,
    )
    sample_sid, sample_didx = smoke_keys[0]
    sample_prob = prob_by_id[sample_sid]
    sample_dlg = dialogues_by_arm["A7"][(sample_sid, sample_didx)]
    build_posttest_messages_N(
        sample_dlg["messages"],
        str(sample_prob["selfbuilt_variants"][0]["problem"]),
        original_problem=str(sample_prob["problem"]),
        require_author_module=require_rt,
    )

    smoke_T = await _run_mode_phase(
        phase_name="smoke",
        mode="T",
        arms=T085_ARMS_ORDER,
        keys=smoke_keys,
        dialogues_by_arm=dialogues_by_arm,
        prob_by_id=prob_by_id,
        out_dir=smoke_dir / "transcripts",
        student_clients=student_clients,
        student_model=student_model,
        grader=grader,
        student_posttest_k=student_posttest_k,
        student_posttest_chunk_n=student_posttest_chunk_n,
        concurrency=concurrency,
        retry_failed_only=retry_failed_only,
        ledger=ledger,
        is_smoke=True,
        require_runtime_deps=require_rt,
        tokenizer=tokenizer,
    )
    smoke_B = await _run_mode_phase(
        phase_name="smoke",
        mode="B",
        arms=T085_ARMS_ORDER,
        keys=smoke_keys,
        dialogues_by_arm=dialogues_by_arm,
        prob_by_id=prob_by_id,
        out_dir=smoke_dir / "transcripts",
        student_clients=student_clients,
        student_model=student_model,
        grader=grader,
        student_posttest_k=student_posttest_k,
        student_posttest_chunk_n=student_posttest_chunk_n,
        concurrency=concurrency,
        retry_failed_only=retry_failed_only,
        ledger=ledger,
        is_smoke=True,
        require_runtime_deps=require_rt,
        tokenizer=tokenizer,
    )

    expected_smoke_slots = len(smoke_keys) * len(T085_ARMS_ORDER)
    smoke_gate = _verify_smoke_gate(smoke_T, smoke_B, expected_slots_per_mode=expected_smoke_slots)
    # Only attempts made now can be timed; a resumed smoke with nothing to do gives no measurement.
    smoke_attempts = int(smoke_T["executed_student_attempts"]) + int(smoke_B["executed_student_attempts"])
    smoke_wall = float(smoke_T["wall_seconds"]) + float(smoke_B["wall_seconds"])
    eta_after_smoke = estimate_t085_stage1_hours(
        measured_smoke_attempts=smoke_attempts,
        measured_smoke_seconds=max(smoke_wall, 1e-6),
    )

    smoke_summary = {
        "status": "T085_SMOKE_PASSED" if smoke_gate["passed"] else "T085_SMOKE_FAILED",
        "gate": smoke_gate,
        "smoke_keys": [[s, d] for s, d in smoke_keys],
        "mode_order": ["T", "B"],
        "T": {k: v for k, v in smoke_T.items() if k != "records_by_arm"},
        "B": {k: v for k, v in smoke_B.items() if k != "records_by_arm"},
        "eta_after_smoke": eta_after_smoke,
    }
    (smoke_dir / "smoke_summary.json").write_text(
        json.dumps(smoke_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not smoke_gate["passed"]:
        raise RuntimeError(f"HARD STOP: Smoke verification FAILED: {smoke_gate['reasons']}")

    if mode == "smoke-only":
        return {
            "status": "T085_STAGE1_SMOKE_ONLY_DONE",
            "rc": 0,
            "calls": int(smoke_T["calls"]) + int(smoke_B["calls"]),
            "failures": int(smoke_T["failures"]) + int(smoke_B["failures"]),
            "wall_seconds": round(time.monotonic() - t0_all, 3),
            "smoke": smoke_summary,
            "failure_accounting": ledger.summary(),
        }

    all_common_keys = sorted(
        set.intersection(*(set(dialogues_by_arm[a].keys()) for a in T085_ARMS_ORDER)),
        key=lambda x: (x[0], x[1]),
    )
    phase_order_log: list[str] = []

    full_T = await _run_mode_until_complete(
        phase_name="full",
        mode="T",
        arms=T085_ARMS_ORDER,
        keys=all_common_keys,
        dialogues_by_arm=dialogues_by_arm,
        prob_by_id=prob_by_id,
        out_dir=full_dir / "transcripts",
        student_clients=student_clients,
        student_model=student_model,
        grader=grader,
        student_posttest_k=student_posttest_k,
        student_posttest_chunk_n=student_posttest_chunk_n,
        concurrency=concurrency,
        retry_failed_only=retry_failed_only,
        ledger=ledger,
        require_runtime_deps=require_rt,
        tokenizer=tokenizer,
    )
    phase_order_log.append("T_DONE")

    full_B = await _run_mode_until_complete(
        phase_name="full",
        mode="B",
        arms=T085_ARMS_ORDER,
        keys=all_common_keys,
        dialogues_by_arm=dialogues_by_arm,
        prob_by_id=prob_by_id,
        out_dir=full_dir / "transcripts",
        student_clients=student_clients,
        student_model=student_model,
        grader=grader,
        student_posttest_k=student_posttest_k,
        student_posttest_chunk_n=student_posttest_chunk_n,
        concurrency=concurrency,
        retry_failed_only=retry_failed_only,
        ledger=ledger,
        require_runtime_deps=require_rt,
        tokenizer=tokenizer,
    )
    phase_order_log.append("B_DONE")

    if expected_attempts_per_arm_mode is not None:
        for label, res in (("T", full_T), ("B", full_B)):
            for arm in T085_ARMS_ORDER:
                got = sum(int(r["response_stats"]["n_responses"]) for r in res["records_by_arm"][arm])
                if got != int(expected_attempts_per_arm_mode):
                    raise RuntimeError(
                        f"HARD STOP: {arm}:{label} has {got} responses, expected {expected_attempts_per_arm_mode}"
                    )

    records_by_arm_mode: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for arm in T085_ARMS_ORDER:
        records_by_arm_mode[(arm, "N")] = list(n_records_by_arm[arm])
        records_by_arm_mode[(arm, "T")] = list(full_T["records_by_arm"][arm])
        records_by_arm_mode[(arm, "B")] = list(full_B["records_by_arm"][arm])

    all_sids = sorted({s for s, _ in all_common_keys})
    d_per_p = len({d for _, d in all_common_keys})
    stats_out = compute_t085_attribution_stats(
        records_by_arm_mode,
        n_boot=n_boot,
        expected_source_ids=all_sids,
        expected_dialogues_per_problem=d_per_p,
        strict=True,
    )
    exclusion_out: Optional[dict[str, Any]] = None
    if registry is not None:
        try:
            exclusion_out = compute_t085_descriptive_exclusion_stats(
                records_by_arm_mode,
                exclude_keys_by_arm={
                    a: [(str(k[0]), int(k[1])) for k in registry["descriptive_exclusion_keys"][a]]
                    for a in T085_ARMS_ORDER
                },
                n_boot=n_boot,
                expected_source_ids=all_sids,
            )
        except ValueError as exc:  # descriptive only: must never hold back the main result
            exclusion_out = {"error": str(exc)[:300]}

    total_calls = (
        int(smoke_T["calls"]) + int(smoke_B["calls"]) + int(full_T["calls"]) + int(full_B["calls"])
    )
    total_failures = (
        int(smoke_T["failures"])
        + int(smoke_B["failures"])
        + int(full_T["failures"])
        + int(full_B["failures"])
    )
    total_student_attempts_full = int(full_T["student_attempts"]) + int(full_B["student_attempts"])
    wall_s = round(time.monotonic() - t0_all, 3)

    summary = {
        "status": "T085_STAGE1_SYNTHETIC_DONE" if mode == "synthetic" else "T085_STAGE1_FULL_DONE",
        "rc": 0,
        "mode": mode,
        "protocol": dict(T085_PROTOCOL_CONFIG),
        "phase_order": phase_order_log,
        "calls": total_calls,
        "failures": total_failures,
        "tech_fail_rate": (total_failures / total_calls) if total_calls else 0.0,
        "full_student_attempts": total_student_attempts_full,
        "wall_seconds": wall_s,
        "smoke": smoke_summary,
        "full_T": {k: v for k, v in full_T.items() if k != "records_by_arm"},
        "full_B": {k: v for k, v in full_B.items() if k != "records_by_arm"},
        "attribution_stats": stats_out,
        "descriptive_exclusion_stats": exclusion_out,
        "failure_accounting": ledger.summary(),
        "hash_computed": False,
    }
    (run_dir / "t085_stage1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


class _SyntheticChoiceMsg:
    def __init__(self, content: str) -> None:
        self.content = content


class _SyntheticChoice:
    def __init__(self, content: str) -> None:
        self.message = _SyntheticChoiceMsg(content)


class _SyntheticResp:
    def __init__(self, texts: Sequence[str]) -> None:
        self.choices = [_SyntheticChoice(t) for t in texts]


class _SyntheticCompletions:
    async def create(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        n: int = 1,
        **kwargs: Any,
    ) -> _SyntheticResp:
        joined = "\n".join(str(m.get("content", "")) for m in messages[1:-1])
        has_a7_hint = "A7_TEACHER_GUIDE" in joined
        has_edu_hint = "EDU_TEACHER_GUIDE" in joined
        has_echo_ans = "ECHO_DIRECT_SOL" in joined
        has_student_work = "STUDENT_OWN_STEP" in joined

        if has_echo_ans and not has_student_work:
            p = 0.75
        elif has_echo_ans and has_student_work:
            p = 0.78
        elif has_a7_hint and has_student_work:
            p = 0.75
        elif has_a7_hint:
            p = 0.45
        elif has_edu_hint and has_student_work:
            p = 0.65
        elif has_edu_hint:
            p = 0.42
        else:
            p = 0.50

        k_ok = int(round(p * n))
        texts = [
            "Step by step... \\boxed{42}" if i < k_ok else "Step by step... \\boxed{0}"
            for i in range(n)
        ]
        return _SyntheticResp(texts)


class _SyntheticChat:
    def __init__(self) -> None:
        self.completions = _SyntheticCompletions()


class _SyntheticOpenAIClient:
    def __init__(self) -> None:
        self.chat = _SyntheticChat()

    async def close(self) -> None:
        return None


class _SyntheticGrader:
    async def grade(self, problem: str, ground_truth: str, response: str) -> dict[str, Any]:
        ok = f"\\boxed{{{ground_truth}}}" in response
        return {"correct": ok, "used_llm": False, "tech_failed": False}


def _build_synthetic_dataset(
    *,
    num_problems: int = 8,
    dialogues_per_problem: int = 2,
    with_rule_turns: bool = False,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[tuple[str, int], dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    prob_by_id: dict[str, dict[str, Any]] = {}
    dialogues_by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]] = {
        a: {} for a in T085_ARMS_ORDER
    }
    n_records_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in T085_ARMS_ORDER}

    for i in range(num_problems):
        sid = f"syn_p{i:03d}"
        prob_by_id[sid] = {
            "source_id": sid,
            "problem": f"Original math problem {i}: find x.",
            "answer": "42",
            "selfbuilt_variants": [
                {
                    "variant_id": f"{sid}_v0",
                    "problem": f"Selfbuilt variant 0 of {i}",
                    "answer": "42",
                    "p_pre": 0.25,
                    "n_correct_hybrid": 4,
                    "b": 0.75,
                    "tier": "easy",
                    "gen_tier": "easy",
                },
                {
                    "variant_id": f"{sid}_v1",
                    "problem": f"Selfbuilt variant 1 of {i}",
                    "answer": "42",
                    "p_pre": 0.25,
                    "n_correct_hybrid": 4,
                    "b": 0.75,
                    "tier": "hard",
                    "gen_tier": "hard",
                },
            ],
            "author_variant": {
                "variant_id": f"author_{sid}",
                "problem": f"Author variant of {i}",
                "answer": "42",
                "p_pre": 0.25,
            },
        }
        for d in range(dialogues_per_problem):
            key = (sid, d)
            arm_defs = [
                ("A7", "<think>A7 private plan</think>A7_TEACHER_GUIDE: try factoring.<end_of_conversation>", 0.55, 0.50),
                ("Eduardo", "<think>Edu private</think>EDU_TEACHER_GUIDE: what is next?<end_of_conversation>", 0.42, 0.38),
                ("Echo", "<think>Echo private</think>ECHO_DIRECT_SOL: the answer is 42.<end_of_conversation>", 0.50, 0.48),
            ]
            for arm, t_msg, n_sb, n_auth in arm_defs:
                dialogues_by_arm[arm][key] = {
                    "arm": arm,
                    "source_id": sid,
                    "dialogue_idx": d,
                    "messages": [
                        {"role": "system", "content": f"SECRET_SYS_{arm}_NEVER_LEAK"},
                        {"role": "user", "content": f"Initial attempt on problem {i}."},
                        {"role": "assistant", "content": t_msg},
                        {"role": "user", "content": "STUDENT_OWN_STEP: I derive x = 42."},
                    ],
                }
                n_records_by_arm[arm].append(
                    {
                        "arm": arm,
                        "mode": "N",
                        "source_id": sid,
                        "dialogue_idx": d,
                        "wnorm_g_over_w": n_sb + 0.005 * ((i % 3) - 1),
                        "wnorm_valid": True,
                        "author_transfer_g": n_auth + 0.005 * ((i % 3) - 1),
                        "author_transfer_valid": True,
                        "tech_failed": False,
                        "calls": 48,
                        "failures": 0,
                    }
                )
    if with_rule_turns:
        # Same three cases as the real data: one A7 protocol block with ordinary lines inside, two
        # Eduardo final turns with a second </think> (one with text after it, one without).
        a7 = dialogues_by_arm["A7"][("syn_p000", 1)]["messages"]
        a7[2] = {
            "role": "assistant",
            "content": "plan</think>A7_TEACHER_GUIDE: look again.\n<cs_bsp_protocol>\n[Phase] x\nordinary private "
            "line\n</cs_bsp_protocol>\nKeep going.",
        }
        for sid, tail in (("syn_p001", "\nWell done."), ("syn_p002", "")):
            dialogues_by_arm["Eduardo"][(sid, 0)]["messages"].append(
                {"role": "assistant", "content": f"first plan</think>second private plan</think>{tail}"}
            )
    return prob_by_id, dialogues_by_arm, n_records_by_arm


SYNTHETIC_RULE_TURN_CHARS: tuple[tuple[str, str, int, int, int, int], ...] = (
    ("A7", "nonfinal_seen", 1, 0, 110, 65),
    ("Eduardo", "final_unseen", 0, 1, 27, 19),
    ("Eduardo", "final_unseen", 0, 1, 38, 30),
)


def synthetic_gate_expected(num_problems: int, dialogues_per_problem: int) -> dict[str, Any]:
    n = num_problems * dialogues_per_problem
    return {
        "dialogues_per_arm": n,
        "teacher_turns_total": 3 * n + 2,
        "attempts_per_arm_mode": n * 3 * EXPECTED_POSTTEST_K,
        "protocol_block_turns": (("A7", "nonfinal_seen", 1, 0),),
        "multi_close_turns": (("Eduardo", "final_unseen", 0, 1), ("Eduardo", "final_unseen", 0, 1)),
        "teacher_turns_by_bucket": {"final_unseen": 2, "nonfinal_seen": 3 * n},
        "rule_turn_chars": SYNTHETIC_RULE_TURN_CHARS,
        "affected_dialogues": {"A7": 1, "Eduardo": 2, "Echo": 0},
    }


class _SyntheticTokenizer:
    def count_messages(self, msgs: Sequence[Mapping[str, str]]) -> int:
        return sum(6 + len(str(m.get("content") or "").split()) for m in msgs)


def _print_machine_receipt(summary: Mapping[str, Any]) -> None:
    print(f"status: {summary['status']}")
    print(f"rc: {summary['rc']}")
    print(f"calls: {summary['calls']}")
    print(f"failures: {summary['failures']}")
    print(f"tech_fail_rate: {summary.get('tech_fail_rate', 0.0):.6f}")
    print(f"wall_seconds: {summary['wall_seconds']}")
    print(f"smoke_passed: {summary['smoke']['gate']['passed']}")
    if "full_T" in summary and "full_B" in summary:
        print(f"phase_order: {','.join(summary.get('phase_order', []))}")
        print(f"full_T_slots: {summary['full_T']['total_slots']}")
        print(f"full_B_slots: {summary['full_B']['total_slots']}")
        print(f"full_student_attempts: {summary.get('full_student_attempts', 0)}")
    if "attribution_stats" in summary:
        cr = summary["attribution_stats"]["criteria"]
        print(f"overall_verdict: {cr['overall_verdict']}")
        for n in ("1", "2", "3"):
            c = cr[f"criterion_{n}"]
            print(f"criterion_{n}: status={c['status']} raw={c['raw_status']} wording={c['wording']}")
        bf = cr["descriptive_extras"]["borderline_flags"]
        print(
            f"borderline: c1={bf['criterion_1_borderline_within_2pp']} c2={bf['criterion_2_borderline_within_2pp']} "
            f"c3={bf['criterion_3_borderline_within_0_75pp']}"
        )
        pg = cr["placeholder_gate"]
        print(
            f"placeholder_gate: passed={pg['passed']} "
            + " ".join(f"{a}={v['numerator']}/{v['denominator']}" for a, v in pg["by_arm"].items())
        )
        for tag, v in summary["attribution_stats"]["response_stats_by_arm_mode"].items():
            print(
                f"responses_{tag.replace(':', '_')}: n={v['n_responses']} hidden={v['contains_hidden_count']} "
                f"empty={v['empty_after_strip_placeholder_count']} no_boxed={v['no_boxed_count']} "
                f"mean_chars={v['mean_response_chars']:.1f}"
            )
        sb = summary["attribution_stats"]["tracks"]["selfbuilt_gw"]
        au = summary["attribution_stats"]["tracks"]["author_g"]
        for arm in T085_ARMS_ORDER:
            nt_sb = sb["net_truncated"][arm]
            nt_au = au["net_truncated"][arm]
            print(
                f"net_truncated_{arm}: sb={nt_sb['mean']:+.4f}[{nt_sb['ci_low']:+.4f},{nt_sb['ci_high']:+.4f}] "
                f"auth={nt_au['mean']:+.4f}[{nt_au['ci_low']:+.4f},{nt_au['ci_high']:+.4f}] "
                f"T_clamped_frac_sb={sb['truncation_info'][arm]['boot_T_clamped_frac']:.4f} "
                f"untruncated_sb={sb['net_untruncated'][arm]['mean']:+.4f} "
                f"B_minus_T_sb={sb['aux_b_minus_t'][arm]['mean']:+.4f}"
            )
        flags = cr["descriptive_extras"]["b_minus_t_direction_vs_net"]
        opposite = [
            f"{t}/{k}"
            for t, g in flags.items()
            for grp in ("arms", "contrasts")
            for k, v in g[grp].items()
            if v["opposite_direction"]
        ]
        print(f"b_minus_t_opposite_direction: {','.join(opposite) or 'none'}")
    ex = summary.get("descriptive_exclusion_stats")
    if ex and "error" in ex:
        print(f"descriptive_exclusion: not_computed {ex['error']}")
    elif ex:
        esb = ex["tracks"]["selfbuilt_gw"]["net_truncated"]
        print(
            f"descriptive_exclusion: removed={json.dumps(ex['excluded_keys_spec_counts'])} "
            f"verdict={ex['criteria']['overall_verdict']} "
            + " ".join(f"{a}_sb={esb[a]['mean']:+.4f}" for a in T085_ARMS_ORDER)
        )
    fa = summary.get("failure_accounting")
    if fa:
        print(
            f"failures_this_run: {fa['new_failures']}/{fa['new_calls']} "
            f"failures_all_runs: {fa['cumulative_failures']}/{fa['cumulative_calls']} runs={fa['runs_total']}"
        )


def _print_stop_receipt(run_dir: Path, exc: BaseException) -> None:
    text = str(exc)
    print("status: T085_STAGE1_STOPPED")
    print("rc: 4")
    ledger = run_dir / "failure_ledger.jsonl"
    calls = failures = 0
    if ledger.is_file():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("event") == "slot":
                calls += int(ev["calls"])
                failures += int(ev["failures"])
    print(f"calls: {calls}")
    print(f"failures: {failures}")
    print(f"stop_reason: {type(exc).__name__}: {text[:400]}")


async def _run_async(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    assert_no_forbidden_t085_path(run_dir)

    if args.mode == "synthetic":
        prob_by_id, dialogues_by_arm, n_records_by_arm = _build_synthetic_dataset(
            num_problems=int(args.synthetic_problems),
            dialogues_per_problem=int(args.synthetic_dialogues_per_problem),
            with_rule_turns=True,
        )
        gate = await run_pregpu_gate(
            prob_by_id=prob_by_id,
            dialogues_by_arm=dialogues_by_arm,
            assume_thinking_by_arm={
                a: [None if a == "Echo" else True] * len(dialogues_by_arm[a]) for a in T085_ARMS_ORDER
            },
            n_records_by_arm=n_records_by_arm,
            tokenizer=_SyntheticTokenizer(),
            expected=synthetic_gate_expected(int(args.synthetic_problems), int(args.synthetic_dialogues_per_problem)),
            require_runtime_deps=False,
        )
        print_gate_receipt(gate)
        lock_registry(run_dir, gate)
        registry = load_and_verify_registry(run_dir, dialogues_by_arm)
        student_clients = [_SyntheticOpenAIClient(), _SyntheticOpenAIClient()]
        grader = _SyntheticGrader()
        summary = await run_stage1_pipeline(
            run_dir=run_dir,
            prob_by_id=prob_by_id,
            dialogues_by_arm=dialogues_by_arm,
            n_records_by_arm=n_records_by_arm,
            student_clients=student_clients,
            student_model="synthetic-student-8b",
            grader=grader,
            mode="synthetic",
            student_posttest_k=int(args.student_posttest_k),
            student_posttest_chunk_n=int(args.student_posttest_chunk_n),
            concurrency=int(args.concurrency),
            retry_failed_only=bool(args.retry_failed_only),
            n_boot=int(args.n_boot),
            registry=registry,
        )
        _print_machine_receipt(summary)
        return 0

    from openai import AsyncOpenAI
    from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
    from training.cs_bsp_t052.eval_dev100_4b import attach_t051_pretest_strict
    from training.t049_test_sw.pretest import load_pretest_ckpt

    base_path = Path(args.base)
    t053_path = (
        Path(args.t053_stage3_jsonl)
        if args.t053_stage3_jsonl
        else base_path / "runs" / "t053_cs_bsp_27b_v1" / "stage3_eval" / "transcripts" / "dev100_27b_eval.jsonl"
    )
    echo_path = (
        Path(args.t070_echo_jsonl)
        if args.t070_echo_jsonl
        else base_path / "runs" / "t070_csbsp_supplement_v1" / "stage1" / "full" / "transcripts" / "ECHO.jsonl"
    )
    pretest_path = (
        Path(args.pretest_path)
        if args.pretest_path
        else base_path / "runs" / "t051_cs_bsp_dev100_v1" / "pretest" / "pretest_ckpt.jsonl"
    )
    val_parquet = (
        Path(args.val_parquet)
        if args.val_parquet
        else base_path / "data" / "routeA_t026" / "val.parquet"
    )
    author_lookup_path = (
        Path(args.author_lookup_path)
        if args.author_lookup_path
        else base_path / "runs" / "t051_cs_bsp_dev100_v1" / "author_transfer_lookup.json"
    )
    for p in (base_path, run_dir, t053_path, echo_path, pretest_path, val_parquet):
        assert_no_forbidden_t085_path(p)

    for src_dir in (t053_path.parent, echo_path.parent):
        if run_dir.resolve() == src_dir.resolve():
            raise ValueError(f"HARD STOP: run_dir must not equal source dir {src_dir}")

    if args.mode == "pregpu-gate":
        # An unexplained earlier stop must be refused here, not after 7 servers hold all 8 GPUs.
        FailureLedger(run_dir, abort_threshold=TECH_FAIL_ABORT_THRESHOLD).precheck()
    verify_author_correctness_module()
    verify_weight_dir_no_hash(
        base_path / "weights" / "Meta-Llama-3.1-8B-Instruct",
        label="student_8b",
        expected_shard_count=RECORDED_STUDENT_8B_SHARD_COUNT,
    )
    verify_weight_dir_no_hash(
        base_path / "weights" / "Qwen4-35B-A3B",
        label="qwen4_judge",
        expected_shard_count=RECORDED_QWEN4_SHARD_COUNT,
        expected_total_shard_bytes=RECORDED_QWEN4_TOTAL_SHARD_BYTES,
    )

    pretest_map = load_pretest_ckpt(pretest_path)
    if len(pretest_map) != 278:
        raise AssertionError(f"Expected 278 pretest keys, got {len(pretest_map)}")

    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    ds = load_dev100_problems_no_hash(
        val_parquet=val_parquet,
        base_dir=base_path,
        author_lookup_path=author_lookup_path,
        num_problems=100,
        seed=42,
    )
    all_problems, _ = attach_t051_pretest_strict(ds["problems"], pretest_map)
    prob_by_id = {str(p["source_id"]): p for p in all_problems}

    dialogues_by_arm, n_records_by_arm = _load_source_dialogues_and_N(
        t053_stage3_jsonl=t053_path,
        t070_echo_jsonl=echo_path,
        allowed_source_ids=set(prob_by_id.keys()),
    )

    if args.mode == "pregpu-gate":
        from transformers import AutoTokenizer

        gate = await run_pregpu_gate(
            prob_by_id=prob_by_id,
            dialogues_by_arm=dialogues_by_arm,
            assume_thinking_by_arm={
                a: [d["assume_thinking"] for d in dialogues_by_arm[a].values()] for a in T085_ARMS_ORDER
            },
            n_records_by_arm=n_records_by_arm,
            tokenizer=AutoTokenizer.from_pretrained(
                str(base_path / "weights" / "Meta-Llama-3.1-8B-Instruct"),
                local_files_only=True,
                trust_remote_code=False,
            ),
        )
        print_gate_receipt(gate)
        if gate["rc"] == 0:
            print(f"registry_locked: {lock_registry(run_dir, gate).name}")
        return int(gate["rc"])

    registry = load_and_verify_registry(run_dir, dialogues_by_arm)
    student_bases = [x.strip() for x in str(args.student_api_bases).split(",") if x.strip()]
    if not student_bases:
        raise ValueError("--student-api-bases is required for live/smoke-only mode")
    student_clients = [
        AsyncOpenAI(base_url=b, api_key=args.api_key, timeout=300.0, max_retries=0)
        for b in student_bases
    ]
    qwen4_client = AsyncOpenAI(
        base_url=args.qwen4_api_base, api_key=args.api_key, timeout=300.0, max_retries=0
    )
    grader = Qwen4HybridGrader(
        client=qwen4_client, model=args.qwen4_model_name, semaphore=asyncio.Semaphore(24)
    )
    student_tokenizer = None
    try:
        from transformers import AutoTokenizer

        student_tokenizer = AutoTokenizer.from_pretrained(
            str(base_path / "weights" / "Meta-Llama-3.1-8B-Instruct"),
            local_files_only=True,
            trust_remote_code=False,
        )
    except Exception:
        student_tokenizer = None

    try:
        summary = await run_stage1_pipeline(
            run_dir=run_dir,
            prob_by_id=prob_by_id,
            dialogues_by_arm=dialogues_by_arm,
            n_records_by_arm=n_records_by_arm,
            student_clients=student_clients,
            student_model=args.student_model_name,
            grader=grader,
            mode=args.mode,
            student_posttest_k=int(args.student_posttest_k),
            student_posttest_chunk_n=int(args.student_posttest_chunk_n),
            concurrency=int(args.concurrency),
            retry_failed_only=bool(args.retry_failed_only),
            n_boot=int(args.n_boot),
            tokenizer=student_tokenizer,
            registry=registry,
            expected_attempts_per_arm_mode=int(args.expected_attempts_per_arm_mode),
        )
        _print_machine_receipt(summary)
        return 0
    finally:
        for c in student_clients + [qwen4_client]:
            await c.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-085 Stage 1 Posttest Runner (Smoke -> T -> B)")
    parser.add_argument("--mode", choices=("live", "smoke-only", "synthetic", "pregpu-gate"), default="live")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--run-dir", default=DEFAULT_T085_RUN_DIR)
    parser.add_argument("--t053-stage3-jsonl", default="")
    parser.add_argument("--t070-echo-jsonl", default="")
    parser.add_argument("--pretest-path", default="")
    parser.add_argument("--val-parquet", default="")
    parser.add_argument("--author-lookup-path", default="")
    parser.add_argument("--student-api-bases", default="")
    parser.add_argument("--student-model-name", default="student-8b")
    parser.add_argument("--qwen4-api-base", default="")
    parser.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--student-posttest-k", type=int, default=EXPECTED_POSTTEST_K)
    parser.add_argument("--student-posttest-chunk-n", type=int, default=EXPECTED_POSTTEST_CHUNK_N)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--retry-failed-only", action="store_true", default=True)
    parser.add_argument("--no-retry-failed-only", dest="retry_failed_only", action="store_false")
    parser.add_argument("--synthetic-problems", type=int, default=8)
    parser.add_argument("--synthetic-dialogues-per-problem", type=int, default=2)
    parser.add_argument("--expected-attempts-per-arm-mode", type=int, default=EXPECTED_ATTEMPTS_PER_ARM_MODE)
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run_async(args))
    except (RuntimeError, AssertionError, ValueError) as exc:
        _print_stop_receipt(Path(args.run_dir), exc)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
