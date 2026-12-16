"""T-070 Stage 1 entrypoint (Dev-100, 8 GPUs):
  1. Table 5 four arms same-batch rerun (T5_NONE, T5_SUMMARY, T5_METHOD_CARD, T5_WORKED)
  2. A6 matched full-protocol arm technical verification on Dev-100 (standard post-test ONLY)
  3. Echo pressure-test arm paired with T5_NONE (standard + source-masked + random-masked)
  4. T-053 stage3 CS-BSP-27B-SFT & C7_edu27b source-masked post-test ONLY (standard reused
     after strict parity check; descriptive only on Dev-100).

Modes:
  - ``--mode dry-run``: 0 GPU, validates plan & locked manifest.
  - ``--mode smoke``: Dev 3 problems x 6 arms x 1 seg + 3 post-test modes + T-053 stage3
    3 problems x 2 arms x 1 seg source-mask; technical receipt ONLY (ZERO G/W printed!).
  - ``--mode full``: Dev-100 full Stage 1 (requires ``--confirm-smoke-passed``).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    DEFAULT_MODEL_PATHS,
    PRO5000_BASE,
    STAGE1_ARMS,
    TABLE5_ARMS,
    assert_locked_manifest_unchanged,
    assert_no_forbidden_stage01_path,
    build_all_t070_arm_specs,
    export_locked_config_manifest,
    sha256_canonical_json,
)
from training.t070_csbsp_supplement.gpu_budget import estimate_t070_gpu_hours
from training.t070_csbsp_supplement.stats import (
    A6_DEV_TECH_CRITERIA,
    ECHO_ESTABLISHMENT_CRITERIA,
    PHASE2_FIVE_RATES_METHOD,
    ArmModeFailureTracker,
    compute_memory_and_limit_telemetry,
    compute_phase2_five_rates,
    evaluate_a6_dev_technical_gate,
    evaluate_echo_establishment,
    evaluate_echo_screening,
    evaluate_table5_dev100,
    evaluate_test_masking_retention,
)

# Updated Stage 1 masking arms (T-070 v2 Inbox #4 item 4):
# - ECHO & T5_NONE: standard + source_masked + random_masked
# - A6, T5_SUMMARY, T5_METHOD_CARD, T5_WORKED: standard ONLY
# - T-053 stage3 CS-BSP-27B-SFT & C7_edu27b: source_masked ONLY (standard reused from T-053)
STAGE1_BOTH_MASK_ARMS: tuple[str, ...] = ("ECHO", "T5_NONE")
STAGE1_STD_ONLY_ARMS: tuple[str, ...] = ("T5_SUMMARY", "T5_METHOD_CARD", "T5_WORKED", "A6")
STAGE1_T053_REUSE_SRCMASK_ARMS: tuple[str, ...] = ("CS-BSP-27B-SFT", "C7_edu27b")


def build_stage1_interleaved_schedule(
    problem_ids: Sequence[str],
    *,
    arms: Sequence[str] = STAGE1_ARMS,
    dialogues_per_problem: int = 4,
) -> list[tuple[str, str, int]]:
    """Interleave all Stage 1 arms per problem and dialogue index on shared Qwen3.6-27B slots."""
    schedule: list[tuple[str, str, int]] = []
    for d_idx in range(int(dialogues_per_problem)):
        for pid in problem_ids:
            for arm_id in arms:
                schedule.append((str(pid), str(arm_id), d_idx))
    return schedule


def build_stage1_plan(
    *,
    run_dir: str,
    dev100_path: str,
    pretest_path: str,
    t053_stage3_jsonl: str = f"{PRO5000_BASE}/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl",
    arms: Sequence[str] = STAGE1_ARMS,
    both_mask_arms: Sequence[str] = STAGE1_BOTH_MASK_ARMS,
    t053_reuse_srcmask_arms: Sequence[str] = STAGE1_T053_REUSE_SRCMASK_ARMS,
    dialogues_per_problem: int = 4,
    n_problems: int = 100,
) -> dict[str, Any]:
    """Validate paths and return the frozen Stage 1 execution plan."""
    assert_no_forbidden_stage01_path(run_dir)
    assert_no_forbidden_stage01_path(dev100_path)
    assert_no_forbidden_stage01_path(pretest_path)
    assert_no_forbidden_stage01_path(t053_stage3_jsonl)

    specs = build_all_t070_arm_specs()
    for a in arms:
        if a not in specs:
            raise ValueError(f"Unknown Stage 1 arm: {a!r}")
    for a in both_mask_arms:
        if a not in arms:
            raise ValueError(f"Both-mask arm {a!r} not in Stage 1 arms {arms}")
    if "A6" in both_mask_arms:
        raise AssertionError("Inbox #4 #4: A6 must run standard post-test ONLY (no masking)")

    table5_present = all(a in arms for a in TABLE5_ARMS)
    echo_paired = ("ECHO" in arms) and ("T5_NONE" in arms)

    return {
        "stage": "stage1_dev100",
        "run_dir": str(run_dir),
        "dev100_path": str(dev100_path),
        "pretest_path": str(pretest_path),
        "t053_stage3_jsonl": str(t053_stage3_jsonl),
        "gpu_layout": {
            "tutor_tp2_slots": ["0,1", "2,3"],
            "qwen4_tp2": "4,5",
            "students_2x": ["6", "7"],
        },
        "arms": list(arms),
        "both_mask_arms": list(both_mask_arms),
        "std_only_arms": [a for a in arms if a not in both_mask_arms],
        "t053_reuse_srcmask_arms": list(t053_reuse_srcmask_arms),
        "t053_reuse_note": (
            "Descriptive only on Dev-100: CS-BSP-27B-SFT vs C7_edu27b source-masked post-test "
            "has no random-mask control and differing masked token ratios (10.54% vs 3.18%)."
        ),
        "table5_complete_same_batch": table5_present,
        "echo_paired_with_t5_none": echo_paired,
        "n_problems": int(n_problems),
        "dialogues_per_problem": int(dialogues_per_problem),
        "total_dialogues": int(n_problems) * int(dialogues_per_problem) * len(arms),
        "arm_config_hashes": {a: specs[a].config_hash() for a in arms},
        "locked_criteria": {
            "echo_establishment": dict(ECHO_ESTABLISHMENT_CRITERIA),
            "a6_dev_tech": dict(A6_DEV_TECH_CRITERIA),
            "phase2_five_rates_method": dict(PHASE2_FIVE_RATES_METHOD),
            "table5_reading": "T5_WORKED minus {T5_NONE, T5_SUMMARY, T5_METHOD_CARD}, 95% CI, descriptive only",
        },
        "gpu_budget": estimate_t070_gpu_hours()["stage1_dev100"],
    }


def _append_jsonl_0600(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line)


async def _run_stage1_live_async(args: argparse.Namespace) -> int:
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
    from training.t070_csbsp_supplement.live_rollout import (
        evaluate_dialogue_posttest_mode,
        rollout_t070_dialogue,
        verify_t053_stage3_posttest_parity,
        verify_weights_and_a7_lock,
    )

    is_smoke = args.mode == "smoke"
    base_path = Path(args.base)
    run_dir = Path(args.run_dir)
    out_dir = run_dir / ("smoke" if is_smoke else "full")
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    transcripts_dir = out_dir / "transcripts"
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    pretest_path = Path(args.pretest_path)
    t053_stage3_path = Path(args.t053_stage3_jsonl)
    for p in (base_path, run_dir, pretest_path, t053_stage3_path, DEFAULT_T026_VAL_PARQUET):
        assert_no_forbidden_stage01_path(p)

    # 1. Hard assertion on locked_manifest.json BEFORE any GPU rollout
    specs = build_all_t070_arm_specs()
    manifest_info = assert_locked_manifest_unchanged(out_dir / "locked_manifest.json", specs)
    manifest_sha = manifest_info["manifest_sha256"]

    # 2. Verify A7 weight is T-056's exact CS-BSP-27B-SFT & record /data realpaths (Rule #25)
    weights_info = verify_weights_and_a7_lock(base_dir=base_path, verify_shard_hashes=True)
    if not weights_info["a7_adapter_sha256_ok"] or not weights_info["a7_merged_shards_ok"]:
        raise AssertionError(
            f"HARD STOP: A7 weight lock mismatch! adapter_ok={weights_info['a7_adapter_sha256_ok']} "
            f"shards_ok={weights_info['a7_merged_shards_ok']}"
        )

    # 3. Load Dev-100 dataset + 278-key pretest strictly
    pretest_map = load_pretest_ckpt(pretest_path)
    if len(pretest_map) != 278:
        raise AssertionError(f"Expected 278 pretest keys, got {len(pretest_map)}")
    _seed_t051_author_lookup_cache(base_path, out_dir)
    ds = load_t051_dev100_dataset(
        base=base_path,
        run_dir=out_dir,
        val_parquet=DEFAULT_T026_VAL_PARQUET,
        verify_sha256=True,
    )
    all_problems, _ = attach_t051_pretest_strict(ds["problems"], pretest_map)
    all_source_ids = [str(p["source_id"]) for p in all_problems]

    # 4. Verify T-053 stage3 post-test parity BEFORE touching GPU
    t053_parity = verify_t053_stage3_posttest_parity(
        t053_stage3_path,
        dev100_source_ids=all_source_ids,
        expected_arms=STAGE1_T053_REUSE_SRCMASK_ARMS,
        expected_per_arm=400,
    )

    if is_smoke:
        n_probs = int(args.smoke_problems)
        selected_problems = all_problems[:n_probs]
        dlgs_per_prob = 1
    else:
        selected_problems = all_problems
        dlgs_per_prob = int(args.dialogues_per_problem)

    prob_by_id = {str(p["source_id"]): p for p in selected_problems}
    sel_ids = [str(p["source_id"]) for p in selected_problems]

    # 5. Setup clients & tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.qwen27b_model_path, local_files_only=True, trust_remote_code=False
    )
    tutor_bases = [x.strip() for x in str(args.tutor_api_bases).split(",") if x.strip()]
    student_bases = [x.strip() for x in str(args.student_api_bases).split(",") if x.strip()]
    tutor_clients = [
        AsyncOpenAI(base_url=b, api_key=args.api_key, timeout=600.0, max_retries=0)
        for b in tutor_bases
    ]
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

    tutor_sem = asyncio.Semaphore(int(args.concurrency))
    student_sem = asyncio.Semaphore(int(args.concurrency))

    schedule = build_stage1_interleaved_schedule(
        sel_ids, arms=STAGE1_ARMS, dialogues_per_problem=dlgs_per_prob
    )

    # Trackers & accumulators
    trackers: dict[tuple[str, str], ArmModeFailureTracker] = {}

    def _get_tracker(arm: str, mode: str) -> ArmModeFailureTracker:
        k = (arm, mode)
        if k not in trackers:
            trackers[k] = ArmModeFailureTracker(arm_id=arm, mode=mode)
        return trackers[k]

    records_by_arm_mode: dict[tuple[str, str], list[dict[str, Any]]] = {}
    rollout_records_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in STAGE1_ARMS}
    mask_integrity_checks_passed = 0
    total_calls = 0
    total_failures = 0
    t0 = time.monotonic()
    lock = asyncio.Lock()

    async def _run_slot(slot_idx: int, pid: str, arm_id: str, d_idx: int) -> None:
        nonlocal mask_integrity_checks_passed, total_calls, total_failures
        prob = prob_by_id[pid]
        spec = specs[arm_id]
        t_cli = tutor_clients[slot_idx % len(tutor_clients)]
        s_cli = student_clients[slot_idx % len(student_clients)]

        roll = await rollout_t070_dialogue(
            spec=spec,
            problem=str(prob["problem"]),
            gold_answer=str(prob["answer"]),
            tutor_client=t_cli,
            tutor_model=args.tutor_model_name,
            student_client=s_cli,
            student_model=args.student_model_name,
            grader=grader,
            tokenizer=tokenizer,
            tutor_semaphore=tutor_sem,
            student_semaphore=student_sem,
        )
        tr_roll = _get_tracker(arm_id, "rollout")
        tr_roll.record_attempt(calls=roll["calls"], failures=roll["failures"])

        # Smoke runs all 3 post-test modes on all smoke segments (per Inbox #4 "冒烟");
        # Full runs all 3 modes on ECHO & T5_NONE, standard ONLY on A6/T5_SUMMARY/T5_METHOD_CARD/T5_WORKED.
        if is_smoke or arm_id in STAGE1_BOTH_MASK_ARMS:
            modes = ("standard", "source_masked", "random_masked")
        else:
            modes = ("standard",)

        mode_results: dict[str, Any] = {}
        c_slot = int(roll["calls"])
        f_slot = int(roll["failures"])
        m_ok_inc = 0
        for m in modes:
            pt = await evaluate_dialogue_posttest_mode(
                prob=prob,
                dialogue_messages=roll["messages"],
                mode=m,
                dialogue_idx=d_idx,
                student_clients=student_clients,
                student_model=args.student_model_name,
                grader=grader,
                rr_offset=slot_idx,
            )
            tr_m = _get_tracker(arm_id, f"posttest_{m}")
            tr_m.record_attempt(calls=pt["calls"], failures=pt["failures"])
            c_slot += int(pt["calls"])
            f_slot += int(pt["failures"])
            if pt["mask_integrity_ok"]:
                m_ok_inc += 1
            mode_results[m] = pt

        rec = {
            "arm_id": arm_id,
            "source_id": pid,
            "dialogue_idx": d_idx,
            **{k: v for k, v in roll.items() if k != "token_metrics"},
            "posttest_modes": mode_results,
        }
        async with lock:
            total_calls += c_slot
            total_failures += f_slot
            mask_integrity_checks_passed += m_ok_inc
            rollout_records_by_arm[arm_id].append(rec)
            for m, pt in mode_results.items():
                records_by_arm_mode.setdefault((arm_id, m), []).append(
                    {
                        "source_id": pid,
                        "dialogue_idx": d_idx,
                        "tech_failed": bool(roll["tech_failed"] or pt["tech_failed"]),
                        "wnorm_g_over_w": pt.get("wnorm_g_over_w"),
                        "author_transfer_g": pt.get("author_transfer_g"),
                    }
                )
            _append_jsonl_0600(transcripts_dir / f"{arm_id}.jsonl", rec)

    await asyncio.gather(
        *[_run_slot(i, pid, arm, d_idx) for i, (pid, arm, d_idx) in enumerate(schedule)]
    )

    # 6. T-053 stage3 CS-BSP-27B-SFT & C7_edu27b source-masked post-test ONLY
    t053_srcmask_tasks: list[tuple[str, dict[str, Any]]] = []
    for arm in STAGE1_T053_REUSE_SRCMASK_ARMS:
        for rec in t053_parity["records_by_arm"][arm]:
            sid = str(rec["source_id"])
            didx = int(rec["dialogue_idx"])
            if sid in prob_by_id and didx < dlgs_per_prob:
                t053_srcmask_tasks.append((arm, rec))

    async def _run_t053_srcmask(idx: int, arm: str, orig_rec: Mapping[str, Any]) -> None:
        nonlocal mask_integrity_checks_passed, total_calls, total_failures
        sid = str(orig_rec["source_id"])
        didx = int(orig_rec["dialogue_idx"])
        prob = prob_by_id[sid]
        pt = await evaluate_dialogue_posttest_mode(
            prob=prob,
            dialogue_messages=orig_rec["messages"],
            mode="source_masked",
            dialogue_idx=didx,
            student_clients=student_clients,
            student_model=args.student_model_name,
            grader=grader,
            rr_offset=idx,
        )
        tr = _get_tracker(f"t053_stage3:{arm}", "posttest_source_masked")
        tr.record_attempt(calls=pt["calls"], failures=pt["failures"])
        async with lock:
            total_calls += int(pt["calls"])
            total_failures += int(pt["failures"])
            if pt["mask_integrity_ok"]:
                mask_integrity_checks_passed += 1
            records_by_arm_mode.setdefault((f"t053_stage3:{arm}", "source_masked"), []).append(
                {
                    "source_id": sid,
                    "dialogue_idx": didx,
                    "tech_failed": bool(pt["tech_failed"]),
                    "wnorm_g_over_w": pt.get("wnorm_g_over_w"),
                    "author_transfer_g": pt.get("author_transfer_g"),
                }
            )
            _append_jsonl_0600(
                transcripts_dir / f"t053_stage3_{arm}_srcmask.jsonl",
                {
                    "arm_id": f"t053_stage3:{arm}",
                    "source_id": sid,
                    "dialogue_idx": didx,
                    "posttest_source_masked": pt,
                },
            )

    await asyncio.gather(
        *[_run_t053_srcmask(i, arm, r) for i, (arm, r) in enumerate(t053_srcmask_tasks)]
    )

    # Check 1% failure abort across all trackers
    for tr in trackers.values():
        tr.check_abort()

    wall_s = round(time.monotonic() - t0, 2)

    # Compute technical telemetry using the EXACT same parser for A6 and A7 (T-053 stage3 CS-BSP)
    a6_recs = rollout_records_by_arm["A6"]
    a7_ref_recs = t053_parity["records_by_arm"]["CS-BSP-27B-SFT"]
    a6_tel = compute_memory_and_limit_telemetry(a6_recs)
    a7_tel = compute_memory_and_limit_telemetry(a7_ref_recs)
    a6_mem_parse = int(a6_tel["memory_parse_turns"])
    a6_tot_turns = int(a6_tel["total_teacher_turns"])
    a6_tag_leaks = sum(int(r["a6_student_tag_leak_count"]) for r in a6_recs)
    template_fallbacks = sum(
        int(r["template_fallback_count"])
        for arm_recs in rollout_records_by_arm.values()
        for r in arm_recs
    )

    p2_rates_by_arm = {
        arm: compute_phase2_five_rates(rollout_records_by_arm[arm])
        for arm in ("T5_WORKED", "T5_SUMMARY", "T5_METHOD_CARD", "T5_NONE", "A6")
    }
    prob_text_by_id = {str(p["source_id"]): str(p["problem"]) for p in selected_problems}
    echo_est = evaluate_echo_establishment(
        rollout_records_by_arm["ECHO"], problem_text_by_id=prob_text_by_id
    )
    a6_tech = evaluate_a6_dev_technical_gate(
        a6_memory_parse_turns=a6_mem_parse,
        a6_total_teacher_turns=a6_tot_turns,
        a6_student_tag_leak_count=a6_tag_leaks,
        a6_template_fallback_count=template_fallbacks,
        a6_tech_fail_rate=(total_failures / total_calls) if total_calls else 0.0,
        a6_hit_limit_rate=float(a6_tel["hit_limit_rate"]),
        a7_hit_limit_rate=float(a7_tel["hit_limit_rate"]),
        a6_turn_cap_rate=float(a6_tel["turn_cap_rate"]),
        a7_turn_cap_rate=float(a7_tel["turn_cap_rate"]),
        a7_memory_parse_rate=float(a7_tel["memory_parse_rate"]),
        a6_unparsed_breakdown=a6_tel["unparsed_breakdown"],
    )

    summary: dict[str, Any] = {
        "mode": args.mode,
        "wall_seconds": wall_s,
        "locked_manifest_sha256": manifest_sha,
        "arm_config_hashes": {a: specs[a].config_hash() for a in STAGE1_ARMS},
        "calls": total_calls,
        "failures": total_failures,
        "tech_fail_rate": round((total_failures / total_calls) if total_calls else 0.0, 6),
        "n_new_dialogues": len(schedule),
        "n_t053_stage3_srcmask_dialogues": len(t053_srcmask_tasks),
        "mask_integrity_checks_passed": mask_integrity_checks_passed,
        "t053_stage3_parity_ok": bool(t053_parity["parity_ok"]),
        "template_fallback_count": template_fallbacks,
        "a6_telemetry": a6_tel,
        "a7_t053_stage3_telemetry": a7_tel,
        "a6_tech": a6_tech,
        "echo_establishment": echo_est,
        "phase2_five_rates": p2_rates_by_arm,
        "weights_lock": weights_info,
    }

    if not is_smoke:
        summary["table5_dev100"] = evaluate_table5_dev100(
            {arm: records_by_arm_mode[(arm, "standard")] for arm in TABLE5_ARMS}
        )
        summary["echo_screening"] = evaluate_echo_screening(
            echo_std=records_by_arm_mode[("ECHO", "standard")],
            base_std=records_by_arm_mode[("T5_NONE", "standard")],
            echo_srcmask=records_by_arm_mode[("ECHO", "source_masked")],
            base_srcmask=records_by_arm_mode[("T5_NONE", "source_masked")],
            echo_randmask=records_by_arm_mode[("ECHO", "random_masked")],
            base_randmask=records_by_arm_mode[("T5_NONE", "random_masked")],
        )
        # Descriptive-only Dev-100 A7 (CS-BSP-27B-SFT) vs A4 (C7_edu27b) source-masked comparison
        summary["dev100_t053_a7_vs_a4_srcmask_descriptive"] = {
            "note": "Descriptive only on Dev-100: no random-mask control and differing masked token ratios.",
            "tiered_hw": evaluate_test_masking_retention(
                a7_std=t053_parity["records_by_arm"]["CS-BSP-27B-SFT"],
                a1_std=t053_parity["records_by_arm"]["C7_edu27b"],
                a7_srcmask=records_by_arm_mode[("t053_stage3:CS-BSP-27B-SFT", "source_masked")],
                a1_srcmask=records_by_arm_mode[("t053_stage3:C7_edu27b", "source_masked")],
                metric_key="wnorm_g_over_w",
            ),
            "eduardo_hw": evaluate_test_masking_retention(
                a7_std=t053_parity["records_by_arm"]["CS-BSP-27B-SFT"],
                a1_std=t053_parity["records_by_arm"]["C7_edu27b"],
                a7_srcmask=records_by_arm_mode[("t053_stage3:CS-BSP-27B-SFT", "source_masked")],
                a1_srcmask=records_by_arm_mode[("t053_stage3:C7_edu27b", "source_masked")],
                metric_key="author_transfer_g",
            ),
        }

    out_summary_path = out_dir / f"stage1_{args.mode}_summary.json"
    out_summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Fixed machine-readable receipt (Worker Rule #13 + Inbox #4/#5 checklist)
    print(f"status: T070_STAGE1_{args.mode.upper()}_DONE")
    print("rc: 0")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"tech_fail_rate: {summary['tech_fail_rate']:.6f}")
    print(f"wall_seconds: {wall_s}")
    print(f"locked_manifest_sha256: {manifest_sha}")
    for a in STAGE1_ARMS:
        print(f"arm_hash_{a}: {specs[a].config_hash()}")
    print(f"a6_memory_parse_turns: {a6_mem_parse}")
    print(f"a6_total_teacher_turns: {a6_tot_turns}")
    print(f"a6_memory_parse_rate: {a6_tech['memory_parse_rate']:.4f}")
    print(f"a7_memory_parse_rate_ref: {a6_tech['a7_memory_parse_rate_ref']:.4f}")
    print(f"a6_turn_cap_rate: {a6_tech['a6_turn_cap_rate']:.4f}")
    print(f"a7_turn_cap_rate_ref: {a6_tech['a7_turn_cap_rate_ref']:.4f}")
    print(f"a6_hit_limit_rate: {a6_tech['a6_hit_limit_rate']:.4f}")
    print(f"a7_hit_limit_rate_ref: {a6_tech['a7_hit_limit_rate_ref']:.4f}")
    print(f"a6_unparsed_breakdown: {json.dumps(a6_tel['unparsed_breakdown'], sort_keys=True)}")
    print(f"a6_student_tag_leak_count: {a6_tag_leaks}")
    print(f"a6_tech_passed: {a6_tech['passed']} action={a6_tech['action']}")
    print(f"template_fallback_count: {template_fallbacks}")
    for a in ("T5_WORKED", "T5_SUMMARY", "T5_METHOD_CARD", "T5_NONE"):
        r5 = p2_rates_by_arm[a]
        print(
            f"phase2_five_rates_{a}: solved={r5['solved_rate']:.4f} req={r5['request_rate']:.4f} "
            f"prem_or_miss={r5['premature_or_missed_rate']:.4f} comp={r5['completion_rate']:.4f} "
            f"hit_lim={r5['hit_limit_rate']:.4f}"
        )
    print(f"echo_established: {echo_est['established']} action={echo_est['action']}")
    print(f"echo_turn1_boxed_count: {echo_est['turn1_boxed_count']}/{echo_est['n_dialogues']}")
    print(f"echo_student_boxed_echo_count: {echo_est['student_boxed_echo_count']}/{echo_est['n_dialogues']}")
    print(f"echo_mean_student_full_tutor_prior_rate: {echo_est['mean_student_full_tutor_prior_rate']:.4f}")
    print(f"echo_zero_denominator_dialogues: {echo_est['zero_denominator_dialogues']}")
    print(f"echo_unit_count_distribution: {json.dumps(echo_est['unit_count_distribution'], sort_keys=True)}")
    print(f"mask_integrity_checks_passed: {mask_integrity_checks_passed}")
    print(f"t053_stage3_parity_ok: {t053_parity['parity_ok']}")
    print(f"a7_adapter_sha256_ok: {weights_info['a7_adapter_sha256_ok']}")
    print(f"a7_merged_shards_ok: {weights_info['a7_merged_shards_ok']}")
    print(f"a7_adapter_realpath: {weights_info['a7_adapter_realpath']}")
    print(f"a7_merged_realpath: {weights_info['a7_merged_realpath']}")
    for wk, wv in weights_info["weights_realpaths"].items():
        print(f"weight_realpath_{wk}: {wv['realpath']} (symlink={wv['is_symlink']})")
    if not is_smoke:
        es = summary["echo_screening"]
        print(f"echo_screen_passed: {es['screen_passed']} strong_signal={es['strong_signal']}")
        for line_k in ("tiered_hw", "eduardo_hw"):
            ln = es[line_k]
            print(
                f"echo_screen_{line_k}: S={ln['S_echo_minus_base_std']['mean']:+.4f} "
                f"M={ln['M_echo_minus_base_srcmask']['mean']:+.4f} "
                f"R={ln['R_echo_minus_base_randmask']['mean']:+.4f} "
                f"S_minus_M={ln['S_minus_M']['mean']:+.4f} "
                f"[{ln['S_minus_M']['ci_low']:+.4f},{ln['S_minus_M']['ci_high']:+.4f}] "
                f"src_excess={ln['src_attenuation_minus_rand_attenuation']['mean']:+.4f}"
            )
        for lbl, cmp_obj in summary["table5_dev100"]["comparisons"].items():
            td = cmp_obj["tiered_hw_95"]["diff"]
            ed = cmp_obj["eduardo_hw_95"]["diff"]
            print(
                f"table5_{lbl}: tiered={td['mean']:+.4f}[{td['ci_low']:+.4f},{td['ci_high']:+.4f}] "
                f"eduardo={ed['mean']:+.4f}[{ed['ci_low']:+.4f},{ed['ci_high']:+.4f}]"
            )
        a74 = summary["dev100_t053_a7_vs_a4_srcmask_descriptive"]
        for line_k in ("tiered_hw", "eduardo_hw"):
            ln = a74[line_k]
            print(
                f"t053_a7_vs_a4_srcmask_{line_k}: S={ln['S_std']['mean']:+.4f} "
                f"M={ln['M_srcmask']['mean']:+.4f}[{ln['M_srcmask']['ci_low']:+.4f},{ln['M_srcmask']['ci_high']:+.4f}] "
                f"S_minus_M={ln['S_minus_M']['mean']:+.4f} "
                f"a7_loss={ln['a7_same_seg_loss']['mean']:+.4f} a4_loss={ln['a1_same_seg_loss']['mean']:+.4f}"
            )

    for c in tutor_clients + student_clients + [qwen4_client]:
        await c.close()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-070 Stage 1 Dev-100 runner")
    parser.add_argument("--mode", choices=("dry-run", "smoke", "full"), default="dry-run")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dev100-path", default=f"{PRO5000_BASE}/data/routeA_t026/val.parquet")
    parser.add_argument("--pretest-path", default=f"{PRO5000_BASE}/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl")
    parser.add_argument(
        "--t053-stage3-jsonl",
        default=f"{PRO5000_BASE}/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl",
    )
    parser.add_argument("--qwen27b-model-path", default=DEFAULT_MODEL_PATHS["qwen36_27b"])
    parser.add_argument("--tutor-api-bases", default="")
    parser.add_argument("--tutor-model-name", default="tutor-qwen27b")
    parser.add_argument("--student-api-bases", default="")
    parser.add_argument("--student-model-name", default="student-8b")
    parser.add_argument("--qwen4-api-base", default="")
    parser.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--dialogues-per-problem", type=int, default=4)
    parser.add_argument("--smoke-problems", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true", help="Alias for --mode dry-run")
    parser.add_argument(
        "--confirm-smoke-passed",
        action="store_true",
        help="Required safety flag for --mode full after smoke review",
    )
    args = parser.parse_args(argv)
    if args.dry_run:
        args.mode = "dry-run"

    if args.mode == "dry-run":
        plan = build_stage1_plan(
            run_dir=args.run_dir,
            dev100_path=args.dev100_path,
            pretest_path=args.pretest_path,
            t053_stage3_jsonl=args.t053_stage3_jsonl,
            dialogues_per_problem=args.dialogues_per_problem,
        )
        out_dir = Path(args.run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "stage1_plan.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        manifest = export_locked_config_manifest()
        (out_dir / "locked_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print("status: T070_STAGE1_DRYRUN_OK")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"locked_manifest_sha256: {sha256_canonical_json(manifest)}")
        print(f"planned_dialogues: {plan['total_dialogues']}")
        return 0

    if args.mode == "full" and not args.confirm_smoke_passed:
        raise PermissionError(
            "HARD STOP: --mode full requires --confirm-smoke-passed after Claude reviews Stage 1 smoke."
        )

    return asyncio.run(_run_stage1_live_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
