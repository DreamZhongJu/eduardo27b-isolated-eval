"""Standalone Dev-100 A7 vs A4 random-masking control runner (T-070 Inbox #8 / Card line 107).

Reuses the exact T-053 stage3 CS-BSP-27B-SFT & C7_edu27b dialogues (400 each = 800 total,
ZERO dialogue regeneration), pairs 1-to-1 with Stage 1's existing source-masked post-test
records (never modifies or overwrites v7/v9 outputs), runs frozen ``apply_random_masking_control``
(same type & count as source-masking, base_seed=42), and reports descriptive-only stats:
  - Per-arm ``random_masked - source_masked`` (Tiered HW & Eduardo HW, 95% paired bootstrap CI)
  - ``(A7 - A4)`` problem-paired difference of ``(random_masked - source_masked)`` + 95% CI
  - Actual masked token ratios (source vs random) for both arms
  - Span-count matching failure counts (``target_eq != chosen_eq`` or ``target_num != chosen_num``)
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
    PRO5000_BASE,
    assert_locked_manifest_unchanged,
    assert_no_forbidden_stage01_path,
    build_all_t070_arm_specs,
)
from training.t070_csbsp_supplement.stats import (
    ArmModeFailureTracker,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    STANDARD_ALPHA,
    compute_problem_means_paired,
    paired_problem_bootstrap,
    should_retry_slot,
)

ARMS_A7_A4: tuple[str, str] = ("CS-BSP-27B-SFT", "C7_edu27b")


def _write_jsonl_0600_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def _load_srcmask_records(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing Stage 1 source-masked file: {path}")
    out: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = (str(obj["source_id"]), int(obj["dialogue_idx"]))
            out[key] = obj
    return out


def compute_a7_a4_rand_minus_src_summary(
    *,
    src_by_arm: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]],
    rnd_by_arm: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]],
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute descriptive-only random-minus-source stats and A7 vs A4 paired diff (95% CI)."""
    a7_arm, a4_arm = ARMS_A7_A4
    mask_stats: dict[str, dict[str, Any]] = {}

    for arm in ARMS_A7_A4:
        src_map = src_by_arm[arm]
        rnd_map = rnd_by_arm[arm]
        common_keys = sorted(set(src_map.keys()) & set(rnd_map.keys()))
        src_ratios: list[float] = []
        rnd_ratios: list[float] = []
        match_fail_eq = 0
        match_fail_num = 0
        match_fail_any = 0
        for k in common_keys:
            s_pt = src_map[k].get("posttest_source_masked") or src_map[k]
            r_pt = rnd_map[k].get("posttest_random_masked") or rnd_map[k]
            s_meta = s_pt.get("mask_meta") or {}
            r_meta = r_pt.get("mask_meta") or {}
            src_ratios.append(float(s_meta.get("masked_token_ratio", 0.0)))
            rnd_ratios.append(float(r_meta.get("masked_token_ratio", 0.0)))
            teq = int(r_meta.get("target_eq_spans", 0))
            ceq = int(r_meta.get("chosen_eq_spans", 0))
            tnum = int(r_meta.get("target_num_spans", 0))
            cnum = int(r_meta.get("chosen_num_spans", 0))
            if teq != ceq:
                match_fail_eq += 1
            if tnum != cnum:
                match_fail_num += 1
            if teq != ceq or tnum != cnum:
                match_fail_any += 1
        n = len(common_keys)
        mask_stats[arm] = {
            "n_paired_slots": n,
            "mean_src_masked_token_ratio": round(sum(src_ratios) / n, 6) if n else 0.0,
            "mean_rnd_masked_token_ratio": round(sum(rnd_ratios) / n, 6) if n else 0.0,
            "match_fail_eq_slots": match_fail_eq,
            "match_fail_num_slots": match_fail_num,
            "match_fail_any_slots": match_fail_any,
        }

    lines_out: dict[str, Any] = {}
    for line_name, metric_key in (("tiered_hw", "wnorm_g_over_w"), ("eduardo_hw", "author_transfer_g")):
        arm_prob_diffs: dict[str, dict[str, float]] = {}
        arm_boots: dict[str, dict[str, Any]] = {}
        for arm in ARMS_A7_A4:
            src_map = src_by_arm[arm]
            rnd_map = rnd_by_arm[arm]
            common_keys = sorted(set(src_map.keys()) & set(rnd_map.keys()))
            src_recs: list[dict[str, Any]] = []
            rnd_recs: list[dict[str, Any]] = []
            for k in common_keys:
                s_pt = src_map[k].get("posttest_source_masked") or src_map[k]
                r_pt = rnd_map[k].get("posttest_random_masked") or rnd_map[k]
                if bool(s_pt.get("tech_failed")) or bool(r_pt.get("tech_failed")):
                    continue
                if s_pt.get(metric_key) is None or r_pt.get(metric_key) is None:
                    continue
                src_recs.append({"source_id": k[0], "dialogue_idx": k[1], metric_key: float(s_pt[metric_key])})
                rnd_recs.append({"source_id": k[0], "dialogue_idx": k[1], metric_key: float(r_pt[metric_key])})
            _, _, diffs, _ = compute_problem_means_paired(
                rnd_recs, src_recs, metric_key=metric_key
            )
            arm_prob_diffs[arm] = diffs
            arm_boots[arm] = paired_problem_bootstrap(
                diffs, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed
            )

        common_p_both = sorted(set(arm_prob_diffs[a7_arm].keys()) & set(arm_prob_diffs[a4_arm].keys()))
        a7_minus_a4_map = {p: arm_prob_diffs[a7_arm][p] - arm_prob_diffs[a4_arm][p] for p in common_p_both}
        lines_out[line_name] = {
            "n_problems": len(common_p_both),
            "a7_rnd_minus_src": arm_boots[a7_arm],
            "a4_rnd_minus_src": arm_boots[a4_arm],
            "a7_minus_a4_of_rnd_minus_src": paired_problem_bootstrap(
                a7_minus_a4_map, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed
            ),
        }

    return {
        "note": "Descriptive only on Dev-100 (T-053 stage3 dialogues reused verbatim, base_seed=42).",
        "mask_stats": mask_stats,
        "lines": lines_out,
    }


async def _run_async(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI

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
        verify_qwen4_weight_lock,
        verify_t053_stage3_posttest_parity,
    )

    base_path = Path(args.base)
    run_dir = Path(args.run_dir)
    stage1_transcripts_dir = Path(args.stage1_transcripts_dir)
    pretest_path = Path(args.pretest_path)
    t053_stage3_path = Path(args.t053_stage3_jsonl)
    for p in (base_path, run_dir, stage1_transcripts_dir, pretest_path, t053_stage3_path, DEFAULT_T026_VAL_PARQUET):
        assert_no_forbidden_stage01_path(p)

    # Never overwrite stage1 transcripts dir!
    if run_dir.resolve() == stage1_transcripts_dir.resolve() or (run_dir / "transcripts").resolve() == stage1_transcripts_dir.resolve():
        raise ValueError("HARD STOP: run_dir must be separate from stage1 transcripts dir!")

    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    out_tdir = run_dir / "transcripts"
    out_tdir.mkdir(mode=0o700, parents=True, exist_ok=True)

    specs = build_all_t070_arm_specs()
    manifest_info = assert_locked_manifest_unchanged(run_dir / "locked_manifest.json", specs)
    manifest_sha = manifest_info["manifest_sha256"]
    qwen4_info = verify_qwen4_weight_lock(qwen4_dir=base_path / "weights" / "Qwen4-35B-A3B")

    pretest_map = load_pretest_ckpt(pretest_path)
    if len(pretest_map) != 278:
        raise AssertionError(f"Expected 278 pretest keys, got {len(pretest_map)}")
    _seed_t051_author_lookup_cache(base_path, run_dir)
    ds = load_t051_dev100_dataset(
        base=base_path, run_dir=run_dir, val_parquet=DEFAULT_T026_VAL_PARQUET, verify_sha256=True
    )
    all_problems, _ = attach_t051_pretest_strict(ds["problems"], pretest_map)
    prob_by_id = {str(p["source_id"]): p for p in all_problems}
    all_source_ids = list(prob_by_id.keys())

    t053_parity = verify_t053_stage3_posttest_parity(
        t053_stage3_path, dev100_source_ids=all_source_ids, expected_arms=ARMS_A7_A4, expected_per_arm=400
    )

    src_by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for arm in ARMS_A7_A4:
        m = _load_srcmask_records(stage1_transcripts_dir / f"t053_stage3_{arm}_srcmask.jsonl")
        if len(m) != 400:
            raise AssertionError(f"Expected 400 Stage 1 srcmask records for {arm}, got {len(m)}")
        src_by_arm[arm] = m

    student_bases = [x.strip() for x in str(args.student_api_bases).split(",") if x.strip()]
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

    # Scale student posttest semaphore with number of Student 8B GPUs (e.g. 6 GPUs -> 36 concurrent n=8 calls)
    n_stu = len(student_clients)
    student_posttest_sem = asyncio.Semaphore(min(int(args.concurrency), max(8, 6 * n_stu)))
    slot_sem = asyncio.Semaphore(int(args.concurrency))

    tasks: list[tuple[str, dict[str, Any]]] = []
    for arm in ARMS_A7_A4:
        for rec in t053_parity["records_by_arm"][arm]:
            tasks.append((arm, rec))

    trackers = {arm: ArmModeFailureTracker(arm_id=f"t053_stage3:{arm}", mode="posttest_random_masked") for arm in ARMS_A7_A4}
    rnd_by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]] = {a: {} for a in ARMS_A7_A4}
    lock = asyncio.Lock()
    total_calls = 0
    total_failures = 0
    mask_checks = 0
    t0 = time.monotonic()

    async def _run_one(idx: int, arm: str, orig_rec: Mapping[str, Any]) -> None:
        nonlocal total_calls, total_failures, mask_checks
        sid = str(orig_rec["source_id"])
        didx = int(orig_rec["dialogue_idx"])
        prob = prob_by_id[sid]
        async with slot_sem:
            pt: dict[str, Any] = {}
            c_acc = 0
            f_acc = 0
            for attempt in range(3):
                pt = await evaluate_dialogue_posttest_mode(
                    prob=prob,
                    dialogue_messages=orig_rec["messages"],
                    mode="random_masked",
                    dialogue_idx=didx,
                    student_clients=student_clients,
                    student_model=args.student_model_name,
                    grader=grader,
                    student_semaphore=student_posttest_sem,
                    rr_offset=idx,
                    base_seed=42,
                )
                trackers[arm].record_attempt(
                    calls=pt["calls"], failures=pt["failures"], is_retry=(attempt > 0)
                )
                c_acc += int(pt["calls"])
                f_acc += int(pt["failures"])
                if not should_retry_slot(tech_failed=bool(pt["tech_failed"]), attempt_idx=attempt):
                    break
            if bool(pt.get("tech_failed")):
                trackers[arm].record_permanent_slot_failure()
            out_item = {
                "arm_id": f"t053_stage3:{arm}",
                "source_id": sid,
                "dialogue_idx": didx,
                "posttest_random_masked": pt,
            }
            async with lock:
                total_calls += c_acc
                total_failures += f_acc
                if pt.get("mask_integrity_ok"):
                    mask_checks += 1
                rnd_by_arm[arm][(sid, didx)] = out_item

    await asyncio.gather(*[_run_one(i, arm, r) for i, (arm, r) in enumerate(tasks)])
    for tr in trackers.values():
        tr.check_abort()

    for arm in ARMS_A7_A4:
        sorted_recs = [
            rnd_by_arm[arm][k] for k in sorted(rnd_by_arm[arm].keys(), key=lambda x: (x[1], x[0]))
        ]
        _write_jsonl_0600_atomic(out_tdir / f"t053_stage3_{arm}_randmask.jsonl", sorted_recs)

    wall_s = round(time.monotonic() - t0, 2)
    stats_out = compute_a7_a4_rand_minus_src_summary(src_by_arm=src_by_arm, rnd_by_arm=rnd_by_arm)
    summary = {
        "status": "T070_DEV100_A7_A4_RANDMASK_DONE",
        "locked_manifest_sha256": manifest_sha,
        "qwen4_weight_check": qwen4_info,
        "calls": total_calls,
        "failures": total_failures,
        "tech_fail_rate": round((total_failures / total_calls) if total_calls else 0.0, 6),
        "wall_seconds": wall_s,
        "mask_integrity_checks_passed": mask_checks,
        **stats_out,
    }
    (run_dir / "dev100_a7_a4_randmask_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("status: T070_DEV100_A7_A4_RANDMASK_DONE")
    print("rc: 0")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"tech_fail_rate: {summary['tech_fail_rate']:.6f}")
    print(f"wall_seconds: {wall_s}")
    print(f"locked_manifest_sha256: {manifest_sha}")
    print(f"mask_integrity_checks_passed: {mask_checks}")
    for arm in ARMS_A7_A4:
        ms = stats_out["mask_stats"][arm]
        print(
            f"randmask_ratio_{arm}: n={ms['n_paired_slots']} "
            f"src_ratio={ms['mean_src_masked_token_ratio']:.4f} "
            f"rnd_ratio={ms['mean_rnd_masked_token_ratio']:.4f} "
            f"match_fail_any={ms['match_fail_any_slots']} "
            f"(eq={ms['match_fail_eq_slots']},num={ms['match_fail_num_slots']})"
        )
    for ln_k in ("tiered_hw", "eduardo_hw"):
        ln = stats_out["lines"][ln_k]
        a7b = ln["a7_rnd_minus_src"]
        a4b = ln["a4_rnd_minus_src"]
        dd = ln["a7_minus_a4_of_rnd_minus_src"]
        print(
            f"randmask_{ln_k}: n_prob={ln['n_problems']} "
            f"a7_rnd_minus_src={a7b['mean']:+.4f}[{a7b['ci_low']:+.4f},{a7b['ci_high']:+.4f}] "
            f"a4_rnd_minus_src={a4b['mean']:+.4f}[{a4b['ci_low']:+.4f},{a4b['ci_high']:+.4f}] "
            f"a7_minus_a4={dd['mean']:+.4f}[{dd['ci_low']:+.4f},{dd['ci_high']:+.4f}]"
        )

    for c in student_clients + [qwen4_client]:
        await c.close()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-070 Dev-100 A7/A4 random-masking control (Inbox #8)")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--run-dir", default=f"{PRO5000_BASE}/runs/t070_csbsp_supplement_v1/dev100_a7_a4_randmask")
    parser.add_argument(
        "--stage1-transcripts-dir",
        default=f"{PRO5000_BASE}/runs/t070_csbsp_supplement_v1/stage1/full/transcripts",
    )
    parser.add_argument("--pretest-path", default=f"{PRO5000_BASE}/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl")
    parser.add_argument(
        "--t053-stage3-jsonl",
        default=f"{PRO5000_BASE}/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl",
    )
    parser.add_argument("--student-api-bases", required=True)
    parser.add_argument("--student-model-name", default="student-8b")
    parser.add_argument("--qwen4-api-base", required=True)
    parser.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--concurrency", type=int, default=36)
    args = parser.parse_args(argv)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
