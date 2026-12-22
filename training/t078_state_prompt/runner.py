"""T-078 single-batch 6-arm interleaved Dev-100 runner with strict cache binding, resume, and reporting.

All 6 arms (A1, A3, t078_B1, t078_B2, t078_B2M, A6) share the single frozen Qwen3.6-27B backbone
(bf16, history_think='keep', Agnes=0, local Qwen4 judge) and interleave per problem in ONE batch.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import PRO5000_BASE, sha256_canonical_json
from training.t078_state_prompt.arm_configs import (
    T078_ALL_ARMS,
    T078_DEFAULT_MODEL_PATHS,
    T078_QWEN4_SERVED_MODEL_NAME,
    T078_RUN_ROOT,
    T078_RUN_VERSION,
    T078_SERVED_MODEL_NAME,
    T078_STUDENT_SERVED_MODEL_NAME,
    T078ArmSpec,
    assert_no_forbidden_t078_path,
    build_all_t078_arm_specs,
    build_prompt_diff_manifest,
)
from training.t078_state_prompt.memory_and_rollout import (
    AbortDueToFailRateError,
    LiveArmMonitor,
    build_expected_hw_keys_for_problem,
    build_t078_cache_binding,
    compute_scores_from_posttest_samples,
    get_problem_key,
    run_t078_dialogue_with_telemetry,
    run_t078_posttest_standard_with_samples,
    validate_t078_cached_slot,
    verify_served_model_identity,
)
from training.t078_state_prompt.stats import compute_t078_full_report
from training.t078_state_prompt.weight_locks import (
    probe_qwen36_template_serialization,
    verify_frozen_dev100_pretest,
    verify_qwen36_weight_lock,
    verify_student_weight_lock,
)
from training.t070_csbsp_supplement.live_rollout import verify_qwen4_weight_lock

FIXED_SMOKE_N_PROBLEMS = 3


def select_fixed_smoke_problems(
    problems: Sequence[Mapping[str, Any]],
    *,
    n_smoke: int = FIXED_SMOKE_N_PROBLEMS,
) -> list[Mapping[str, Any]]:
    """Deterministically select the first `n_smoke` Dev-100 problems sorted by canonical `source_id`."""
    ordered = sorted(problems, key=get_problem_key)
    if len(ordered) < int(n_smoke):
        raise ValueError(f"Expected >= {n_smoke} problems for smoke, got {len(ordered)}")
    return list(ordered[: int(n_smoke)])


def build_t078_interleaved_schedule(
    problems: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = T078_ALL_ARMS,
    rollouts_per_problem: int = 4,
) -> list[dict[str, Any]]:
    """Pre-plan per-problem interleaved execution schedule with deterministic arm rotation."""
    arm_list = list(arms)
    n_arms = len(arm_list)
    schedule: list[dict[str, Any]] = []
    for p_idx, prob in enumerate(problems):
        pid = get_problem_key(prob)
        for r_idx in range(int(rollouts_per_problem)):
            rot = (p_idx + r_idx) % n_arms
            rotated_arms = arm_list[rot:] + arm_list[:rot]
            for arm_id in rotated_arms:
                schedule.append(
                    {
                        "problem_idx": p_idx,
                        "source_id": pid,
                        "problem_id": pid,
                        "rollout_idx": r_idx,
                        "arm_id": arm_id,
                    }
                )
    return schedule


def load_t078_cached_slots_state(
    cache_jsonl: Path,
    *,
    specs: Mapping[str, T078ArmSpec],
    problems_by_id: Mapping[str, Mapping[str, Any]],
    weight_sha256: str,
    template_sha256: str,
    run_version: str = T078_RUN_VERSION,
    k_samples: int = 16,
) -> dict[str, Any]:
    """Load existing JSONL records for resume; strictly validate bindings, digests, 16-sample closure & scores."""
    valid_slots: dict[tuple[str, str, int], dict[str, Any]] = {}
    partial_resumable: dict[tuple[str, str, int], dict[str, Any]] = {}
    rejected_slots: list[dict[str, Any]] = []
    arm_history: dict[str, dict[str, int]] = {
        a: {"calls": 0, "failures": 0, "retries": 0} for a in specs
    }

    if not cache_jsonl.is_file():
        return {
            "valid_slots": valid_slots,
            "partial_resumable": partial_resumable,
            "rejected_slots": rejected_slots,
            "arm_history": arm_history,
        }

    # Latest record per slot wins for state inspection, while cumulative history tracks max/sum safely
    latest_by_slot: dict[tuple[str, str, int], dict[str, Any]] = {}
    for line in cache_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        pid = str(rec.get("source_id") or rec.get("problem_id") or "")
        arm = str(rec.get("arm_id", ""))
        ridx = int(rec.get("rollout_idx", -1))
        slot = (pid, arm, ridx)
        latest_by_slot[slot] = rec

    for slot, rec in latest_by_slot.items():
        pid, arm, ridx = slot
        if arm in arm_history:
            arm_history[arm]["calls"] += int(rec.get("history_calls", rec.get("calls", 0)))
            arm_history[arm]["failures"] += int(rec.get("history_failures", rec.get("failures", 0)))
            arm_history[arm]["retries"] += int(rec.get("history_retries", rec.get("posttest_retries", 0)))

        if arm not in specs or pid not in problems_by_id:
            rejected_slots.append({"slot": slot, "reason": "unknown_arm_or_problem"})
            continue

        prob = problems_by_id[pid]
        exp_hks = build_expected_hw_keys_for_problem(prob)
        exp_binding = build_t078_cache_binding(
            spec=specs[arm],
            problem_id=pid,
            rollout_idx=ridx,
            weight_sha256=weight_sha256,
            template_sha256=template_sha256,
            run_version=run_version,
        )
        ok, reason, has_dlg = validate_t078_cached_slot(
            rec,
            exp_binding,
            prob=prob,
            expected_hw_keys=exp_hks,
            k_samples=k_samples,
            check_conversation_digest=True,
        )
        if ok:
            valid_slots[slot] = rec
        elif has_dlg:
            partial_resumable[slot] = rec
            rejected_slots.append({"slot": slot, "reason": f"partial_resumable:{reason}"})
        else:
            rejected_slots.append({"slot": slot, "reason": reason})

    return {
        "valid_slots": valid_slots,
        "partial_resumable": partial_resumable,
        "rejected_slots": rejected_slots,
        "arm_history": arm_history,
    }


def _strip_problem_text_for_manifest(problems: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Save numeric/key metadata ONLY (no raw problem/answer text) for read-only recount verification."""
    out: list[dict[str, Any]] = []
    for p in problems:
        sb = []
        for idx, v in enumerate(p.get("selfbuilt_variants") or []):
            sb.append(
                {
                    "variant_id": str(v.get("variant_id", f"sb_{idx}")),
                    "problem": "",
                    "answer": "",
                    "p_pre": float(v["p_pre"]),
                    "n_correct_hybrid": v.get("n_correct_hybrid"),
                    "n_scored": v.get("n_scored", 16),
                    "b": v.get("b"),
                    "generation_tier": v.get("generation_tier"),
                }
            )
        auth = p.get("author_variant")
        auth_clean = None
        if isinstance(auth, Mapping):
            auth_clean = {
                "variant_id": str(auth.get("variant_id", "author_transfer")),
                "problem": "",
                "answer": "",
                "p_pre": float(auth["p_pre"]),
                "n_correct_hybrid": auth.get("n_correct_hybrid"),
                "n_scored": auth.get("n_scored", 16),
            }
        sid = get_problem_key(p)
        out.append(
            {
                "source_id": sid,
                "problem_id": sid,
                "selfbuilt_variants": sb,
                "author_variant": auth_clean,
            }
        )
    return out


async def execute_t078_run(
    *,
    mode: str,
    run_dir: Path,
    problems: Sequence[Mapping[str, Any]],
    rollouts_per_prob: int,
    tokenizer: Any,
    weight_sha256: str,
    template_sha256: str,
    tutor_clients: Sequence[Any],
    student_clients: Sequence[Any],
    student_model_name: str,
    grader: Any,
    arms: Sequence[str] = T078_ALL_ARMS,
    concurrency: int = 12,
    student_concurrency: int = 24,
    k_samples: int = 16,
    student_posttest_chunk_n: int = 8,
    n_bootstrap_draws: int = 10000,
    bootstrap_seed: int = 42,
    run_version: str = T078_RUN_VERSION,
    max_fail_rate: float = 0.01,
    initial_monitor_history: Optional[Mapping[str, Mapping[str, Any]]] = None,
    sleep_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Execute one T-078 run (smoke or full, or synthetic CPU test) with full isolation & resume."""
    assert_no_forbidden_t078_path(run_dir)
    specs = build_all_t078_arm_specs()
    manifest = build_prompt_diff_manifest(specs)

    run_dir.mkdir(parents=True, exist_ok=True)
    tx_dir = run_dir / "transcripts"
    tx_dir.mkdir(parents=True, exist_ok=True)
    cache_jsonl = tx_dir / "t078_dialogues_raw.jsonl"
    final_jsonl = tx_dir / "t078_dialogues.jsonl"
    monitor_hist_path = run_dir / "monitor_history.json"

    problems_by_id = {get_problem_key(p): p for p in problems}
    expected_hw_by_pid = {
        pid: build_expected_hw_keys_for_problem(p) for pid, p in problems_by_id.items()
    }
    selected_hw_items_count = sum(len(v) for v in expected_hw_by_pid.values())
    schedule = build_t078_interleaved_schedule(
        problems, arms=arms, rollouts_per_problem=rollouts_per_prob
    )

    loaded = load_t078_cached_slots_state(
        cache_jsonl,
        specs=specs,
        problems_by_id=problems_by_id,
        weight_sha256=weight_sha256,
        template_sha256=template_sha256,
        run_version=run_version,
        k_samples=k_samples,
    )
    valid_slots: dict[tuple[str, str, int], dict[str, Any]] = dict(loaded["valid_slots"])
    partial_resumable: dict[tuple[str, str, int], dict[str, Any]] = dict(loaded["partial_resumable"])

    # Merge persisted monitor history (captures pre-seed / aborted-before-write history cleanly across restarts)
    merged_hist: dict[str, dict[str, Any]] = {
        a: dict(loaded["arm_history"].get(a, {"calls": 0, "failures": 0, "retries": 0}))
        for a in arms
    }
    if monitor_hist_path.is_file():
        try:
            saved_mh = json.loads(monitor_hist_path.read_text(encoding="utf-8"))
            if isinstance(saved_mh, Mapping):
                for a in arms:
                    st = saved_mh.get(a)
                    if isinstance(st, Mapping):
                        merged_hist[a]["calls"] = max(merged_hist[a]["calls"], int(st.get("calls", 0)))
                        merged_hist[a]["failures"] = max(merged_hist[a]["failures"], int(st.get("failures", 0)))
                        merged_hist[a]["retries"] = max(merged_hist[a]["retries"], int(st.get("retries", 0)))
                        if st.get("aborted"):
                            merged_hist[a]["aborted"] = True
                            if st.get("abort_reason"):
                                merged_hist[a]["abort_reason"] = st.get("abort_reason")
        except Exception:
            pass
    if initial_monitor_history:
        for a, st in initial_monitor_history.items():
            if a in merged_hist and isinstance(st, Mapping):
                merged_hist[a]["calls"] = max(merged_hist[a]["calls"], int(st.get("calls", 0)))
                merged_hist[a]["failures"] = max(merged_hist[a]["failures"], int(st.get("failures", 0)))
                merged_hist[a]["retries"] = max(merged_hist[a]["retries"], int(st.get("retries", 0)))
                if st.get("aborted"):
                    merged_hist[a]["aborted"] = True
                    if st.get("abort_reason"):
                        merged_hist[a]["abort_reason"] = st.get("abort_reason")

    monitor = LiveArmMonitor(arms, max_fail_rate=max_fail_rate, initial_history=merged_hist)

    tutor_sem = asyncio.Semaphore(max(1, int(concurrency)))
    student_sem = asyncio.Semaphore(max(1, int(student_concurrency)))
    write_lock = asyncio.Lock()
    results_by_slot: dict[tuple[str, str, int], dict[str, Any]] = dict(valid_slots)
    aborted_error: Optional[str] = (
        next(iter(monitor.aborted_arms.values())) if monitor.aborted_arms else None
    )
    t_start = time.perf_counter()

    async def _run_slot(idx: int, item: Mapping[str, Any]) -> None:
        nonlocal aborted_error
        if aborted_error is not None:
            return
        pid = str(item["problem_id"])
        arm_id = str(item["arm_id"])
        ridx = int(item["rollout_idx"])
        slot = (pid, arm_id, ridx)
        if slot in valid_slots:
            return

        prob = problems_by_id[pid]
        spec = specs[arm_id]
        prior = partial_resumable.get(slot)
        prior_hist_calls = int(prior.get("history_calls", prior.get("calls", 0))) if prior else 0
        prior_hist_fails = int(prior.get("history_failures", prior.get("failures", 0))) if prior else 0
        prior_hist_retries = int(prior.get("history_retries", prior.get("posttest_retries", 0))) if prior else 0

        try:
            if prior is not None and not bool(prior.get("dialogue_tech_failed", False)):
                dlg = dict(prior)
                dlg_calls = 0
                dlg_fails = 0
                dlg_retries = 0
            else:
                t_client = tutor_clients[idx % len(tutor_clients)]
                s_client = student_clients[idx % len(student_clients)]
                dlg = await run_t078_dialogue_with_telemetry(
                    spec=spec,
                    problem_id=pid,
                    rollout_idx=ridx,
                    problem=str(prob["problem"]),
                    gold_answer=str(prob.get("answer", "")),
                    tutor_client=t_client,
                    student_client=s_client,
                    student_model=student_model_name,
                    grader=grader,
                    tokenizer=tokenizer,
                    weight_sha256=weight_sha256,
                    template_sha256=template_sha256,
                    tutor_semaphore=tutor_sem,
                    student_semaphore=student_sem,
                    monitor=monitor,
                    run_version=run_version,
                )
                dlg_calls = int(dlg.get("calls", 0))
                dlg_fails = int(dlg.get("failures", 0))
                dlg_retries = int(dlg.get("dialogue_retries", 0))

            if bool(dlg.get("dialogue_tech_failed", False)):
                final_rec = {
                    **{k: v for k, v in dlg.items() if not k.startswith("_")},
                    "posttest_samples": {},
                    "posttest_calls": 0,
                    "posttest_failures": 0,
                    "posttest_retries": 0,
                    "tiered_gw": None,
                    "tiered_pre_acc": None,
                    "tiered_post_acc": None,
                    "eduardo_g": None,
                    "eduardo_pre_acc": None,
                    "eduardo_post_acc": None,
                    "final_valid": False,
                    "calls": dlg_calls,
                    "failures": dlg_fails,
                    "history_calls": prior_hist_calls + dlg_calls,
                    "history_failures": prior_hist_fails + dlg_fails,
                    "history_retries": prior_hist_retries + dlg_retries,
                }
            else:
                existing_pts = prior.get("posttest_samples") if prior else None
                pt = await run_t078_posttest_standard_with_samples(
                    prob=prob,
                    dialogue_messages=dlg["messages"],
                    student_clients=student_clients,
                    student_model=student_model_name,
                    grader=grader,
                    arm_id=arm_id,
                    student_posttest_k=k_samples,
                    student_posttest_chunk_n=student_posttest_chunk_n,
                    student_semaphore=student_sem,
                    rr_offset=idx,
                    existing_posttest_samples=existing_pts,
                    monitor=monitor,
                    sleep_fn=sleep_fn,
                )
                cb = dict(dlg["cache_binding"])
                cb["posttest_digest"] = pt["posttest_digest"]
                slot_calls = dlg_calls + int(pt["posttest_calls"])
                slot_fails = dlg_fails + int(pt["posttest_failures"])
                slot_retries = dlg_retries + int(pt["posttest_retries"])
                final_rec = {
                    **{k: v for k, v in dlg.items() if not k.startswith("_")},
                    "cache_binding": cb,
                    "posttest_samples": pt["posttest_samples"],
                    "posttest_calls": int(pt["posttest_calls"]),
                    "posttest_failures": int(pt["posttest_failures"]),
                    "posttest_retries": int(pt["posttest_retries"]),
                    "student_posttest_telemetry": pt["student_posttest_telemetry"],
                    "judge_telemetry": pt["judge_telemetry"],
                    "tiered_gw": pt["tiered_gw"],
                    "tiered_pre_acc": pt["tiered_pre_acc"],
                    "tiered_post_acc": pt["tiered_post_acc"],
                    "eduardo_g": pt["eduardo_g"],
                    "eduardo_pre_acc": pt["eduardo_pre_acc"],
                    "eduardo_post_acc": pt["eduardo_post_acc"],
                    "scores_t051_parity": pt["scores_t051_parity"],
                    "final_valid": bool(pt["all_posttest_complete"]),
                    "calls": slot_calls,
                    "failures": slot_fails,
                    "history_calls": prior_hist_calls + slot_calls,
                    "history_failures": prior_hist_fails + slot_fails,
                    "history_retries": prior_hist_retries + slot_retries,
                }
        except AbortDueToFailRateError as exc:
            aborted_error = str(exc)
            return

        async with write_lock:
            results_by_slot[slot] = final_rec
            with cache_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(final_rec, ensure_ascii=False) + "\n")

    # Run tasks with bounded concurrency
    sem_outer = asyncio.Semaphore(max(1, int(concurrency)))

    async def _guarded(idx: int, item: Mapping[str, Any]) -> None:
        async with sem_outer:
            await _run_slot(idx, item)

    await asyncio.gather(*[_guarded(i, it) for i, it in enumerate(schedule)])

    wall_s = round(time.perf_counter() - t_start, 3)

    # Write deduplicated canonical transcripts in schedule order (0600 permissions)
    ordered_records = [
        results_by_slot[(it["problem_id"], it["arm_id"], it["rollout_idx"])]
        for it in schedule
        if (it["problem_id"], it["arm_id"], it["rollout_idx"]) in results_by_slot
    ]
    with final_jsonl.open("w", encoding="utf-8") as fh:
        for r in ordered_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    try:
        os.chmod(str(final_jsonl), 0o600)
        if cache_jsonl.exists():
            os.chmod(str(cache_jsonl), 0o600)
    except OSError:
        pass

    # Save numeric/key-only problems manifest snapshot for independent recount
    manifest_snap = {
        "task": "T-078",
        "mode": mode,
        "problems": _strip_problem_text_for_manifest(problems),
    }
    (run_dir / "problems_manifest_snapshot.json").write_text(
        json.dumps(manifest_snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    mon_snap = monitor.snapshot()
    monitor_hist_path.write_text(
        json.dumps(mon_snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report = compute_t078_full_report(
        ordered_records,
        expected_problem_ids=[get_problem_key(p) for p in problems],
        expected_arms=arms,
        rollouts_per_problem=rollouts_per_prob,
        expected_hw_keys_by_problem=expected_hw_by_pid,
        problems_by_id=problems_by_id,
        k_samples=k_samples,
        n_draws=n_bootstrap_draws,
        seed=bootstrap_seed,
        arm_history_override=mon_snap,
        concurrency=concurrency,
    )

    total_calls = sum(v["calls"] for v in mon_snap.values())
    total_failures = sum(v["failures"] for v in mon_snap.values())
    ok_all = bool(report["reconciliation"]["closed_ok"]) and (aborted_error is None)
    status = "OK" if ok_all else ("ABORTED_FAIL_RATE" if aborted_error else "INCOMPLETE_OR_FAILED")
    rc = 0 if ok_all else 2

    summary = {
        "task": "T-078",
        "mode": mode,
        "run_version": run_version,
        "status": status,
        "rc": rc,
        "aborted_error": aborted_error,
        "wall_seconds": wall_s,
        "selected_problems_count": len(problems),
        "selected_hw_items_count": selected_hw_items_count,
        "planned_posttest_attempts": selected_hw_items_count * len(arms) * int(rollouts_per_prob) * int(k_samples),
        "calls": total_calls,
        "failures": total_failures,
        "manifest_sha256": manifest["manifest_sha256"],
        "monitor_snapshot": mon_snap,
        **report,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Machine-readable summary block per Worker Rule #13
    b2_inj = report["per_arm"].get("t078_B2", {}).get("state_and_memory", {}).get("turn2plus_actual_injected_turns", 0)
    b2m_inj = report["per_arm"].get("t078_B2M", {}).get("state_and_memory", {}).get("turn2plus_actual_injected_turns", 0)
    b2m_b2_pp = "NA"
    if report["comparable_results_valid"]:
        for c in (report["paired_bootstrap"].get("tiered_gw", {}).get("comparisons") or []):
            if c["label"] == "B2M - B2":
                b2m_b2_pp = f"{c['point_pp']:+.4f}"

    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"tiered_gw_b2m_minus_b2_pp: {b2m_b2_pp}")
    print(f"b2_actual_injected_turns: {b2_inj}")
    print(f"b2m_actual_injected_turns: {b2m_inj}")
    print(f"b2m_injection_guard: {report['b2m_injection_guard']}")
    print(f"manifest_sha256: {manifest['manifest_sha256']}")

    return {"status": status, "rc": rc, "summary": summary, "summary_path": str(summary_path)}


async def _run_live(args: argparse.Namespace) -> int:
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

    if args.mode == "full" and not args.confirm_stage1_passed:
        raise RuntimeError(
            "HARD STOP: Stage 2 (--mode full) requires explicit --confirm-stage1-passed after Stage 1 review."
        )

    run_dir = Path(args.run_dir)
    base = Path(args.base)
    assert_no_forbidden_t078_path(run_dir)
    assert_no_forbidden_t078_path(base)

    pretest_path = (
        Path(args.pretest_ckpt)
        if args.pretest_ckpt
        else base / "runs" / "t051_cs_bsp_dev100_v1" / "pretest" / "pretest_ckpt.jsonl"
    )
    student_lock = verify_student_weight_lock(Path(args.student_dir), verify_shard_sha256=True)
    pretest_lock = verify_frozen_dev100_pretest(
        pretest_path,
        expected_sha256=args.expected_pretest_sha256,
        stage0_collect_evidence=False,
        require_verified_same_source=True,
        student_lock=student_lock,
    )
    if (pretest_lock.get("provenance_audit") or {}).get("same_source_status") != "verified_exact_hash":
        raise AssertionError(
            "HARD STOP: Frozen Dev-100 pretest same-source provenance is not verified: "
            f"{pretest_lock.get('provenance_audit')}"
        )
    q36_lock = verify_qwen36_weight_lock(Path(args.qwen36_dir))
    verify_qwen4_weight_lock(qwen4_dir=Path(args.qwen4_dir))

    # Align strictly with T-070 stage1_runner.py:234-246 & T-051 dataset_and_pretest.py
    pretest_map = load_pretest_ckpt(pretest_path)
    if len(pretest_map) != 278:
        raise AssertionError(f"HARD STOP: Expected 278 pretest keys, got {len(pretest_map)}")
    run_dir.mkdir(parents=True, exist_ok=True)
    _seed_t051_author_lookup_cache(base, run_dir)
    ds = load_t051_dev100_dataset(
        base=base,
        run_dir=run_dir,
        val_parquet=DEFAULT_T026_VAL_PARQUET,
        verify_sha256=True,
    )
    problems_all, _pretest_attach_stats = attach_t051_pretest_strict(ds["problems"], pretest_map)

    if args.mode == "smoke":
        selected = select_fixed_smoke_problems(problems_all, n_smoke=FIXED_SMOKE_N_PROBLEMS)
        rollouts_per_prob = 1
    else:
        selected = sorted(problems_all, key=get_problem_key)
        rollouts_per_prob = 4

    tokenizer = AutoTokenizer.from_pretrained(str(args.qwen36_dir), trust_remote_code=True)
    probe_qwen36_template_serialization(tokenizer)

    tutor_bases = [u.strip() for u in args.qwen36_api_bases.split(",") if u.strip()]
    if not tutor_bases:
        raise RuntimeError("HARD STOP: --qwen36-api-bases is required.")
    for u in tutor_bases:
        verify_served_model_identity(u, T078_SERVED_MODEL_NAME)
    tutor_clients = [AsyncOpenAI(base_url=u, api_key="EMPTY") for u in tutor_bases]

    student_bases = [u.strip() for u in args.student_api_bases.split(",") if u.strip()]
    if not student_bases:
        raise RuntimeError("HARD STOP: --student-api-bases is required.")
    for u in student_bases:
        verify_served_model_identity(u, args.student_model_name)
    student_clients = [AsyncOpenAI(base_url=u, api_key="EMPTY") for u in student_bases]

    verify_served_model_identity(args.qwen4_api_base, args.qwen4_model_name)
    qwen4_client = AsyncOpenAI(base_url=args.qwen4_api_base, api_key="EMPTY")
    grader = Qwen4HybridGrader(client=qwen4_client, model=args.qwen4_model_name)

    res = await execute_t078_run(
        mode=args.mode,
        run_dir=run_dir,
        problems=selected,
        rollouts_per_prob=rollouts_per_prob,
        tokenizer=tokenizer,
        weight_sha256=q36_lock["weight_lock_sha256"],
        template_sha256=q36_lock["template_sha256"],
        tutor_clients=tutor_clients,
        student_clients=student_clients,
        student_model_name=args.student_model_name,
        grader=grader,
        concurrency=int(args.concurrency),
        student_concurrency=int(args.student_concurrency),
    )
    return int(res["rc"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-078 6-arm CS-BSP prompt ablation Dev-100 runner")
    parser.add_argument("--mode", choices=("dry-run", "smoke", "full"), default="dry-run")
    parser.add_argument("--confirm-stage1-passed", action="store_true")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--run-dir", default=f"{T078_RUN_ROOT}/stage1_smoke")
    parser.add_argument("--pretest-ckpt", default=None)
    parser.add_argument("--expected-pretest-sha256", default=None)
    parser.add_argument("--qwen36-dir", default=T078_DEFAULT_MODEL_PATHS["qwen36_27b"])
    parser.add_argument("--qwen4-dir", default=T078_DEFAULT_MODEL_PATHS["qwen4_judge"])
    parser.add_argument("--student-dir", default=T078_DEFAULT_MODEL_PATHS["student_8b"])
    parser.add_argument("--qwen36-api-bases", default="")
    parser.add_argument("--student-api-bases", default="")
    parser.add_argument("--qwen4-api-base", default="")
    parser.add_argument("--student-model-name", default=T078_STUDENT_SERVED_MODEL_NAME)
    parser.add_argument("--qwen4-model-name", default=T078_QWEN4_SERVED_MODEL_NAME)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--student-concurrency", type=int, default=24)
    args = parser.parse_args(argv)

    if args.mode == "dry-run":
        manifest = build_prompt_diff_manifest()
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        print("status: DRY_RUN_OK")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"manifest_sha256: {manifest['manifest_sha256']}")
        return 0

    if args.mode == "full" and not args.confirm_stage1_passed:
        raise RuntimeError(
            "HARD STOP: Stage 2 (--mode full) requires explicit --confirm-stage1-passed after Stage 1 review."
        )

    return asyncio.run(_run_live(args))


if __name__ == "__main__":
    raise SystemExit(main())
