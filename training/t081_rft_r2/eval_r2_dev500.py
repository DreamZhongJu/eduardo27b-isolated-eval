"""T-081 Stage 3: Complete runnable CLI for same-batch 3-arm interleaved evaluation (A7, R2-sel, R2-rand).

Design & Criteria (T-081 v2, Inbox #6):
  - ``--mode smoke``: strictly uses Dev-100 problems ONLY (6 dialogues/arm); refuses Dev-500.
  - ``--mode full``: Dev-500 (500 problems x 3 arms x 4 dialogues = 6,000 dialogues), run ONCE.
  - Directly reuses T-077 Stage 3 A7 functions via ``a7_parity_slot.run_a7_parity_slot``.
  - Cache-key bound JSONL resume, full transcript storage (mode 0600), preflight + 1% failure guard.
  - Primary metric: Self-built Tiered-HW G/W; co-reported: Author Eduardo-HW G.
  - Paired problem-level bootstrap: 10,000 resamples, seed=42.
  - Evaluates Criterion 2 (SOTA 4 conditions), Criterion 3 (Anti-copying <= +5.0 pp), Criterion 4 (Attribution).
"""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

from training.t081_rft_r2.a7_parity_slot import build_a7_parity_spec, run_a7_parity_slot
from training.t081_rft_r2.anti_copy import (
    ANTI_COPY_PASS_LINE_PP,
    paired_overlap_contrast,
    summarize_group_tutor_prior_overlap,
)
from training.t081_rft_r2.config import ARMS_T081, verify_a7_inference_parity
from training.t081_rft_r2.runtime_guards import TechFailureGuard, run_preflight_guards

LEAK_RATE_TOLERANCE_PP = 2.0


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def paired_metric_bootstrap_pp(
    arm_a_by_prob: Mapping[str, float],
    arm_b_by_prob: Mapping[str, float],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    common = sorted(set(arm_a_by_prob.keys()) & set(arm_b_by_prob.keys()))
    n = len(common)
    if n == 0:
        return {"n_paired": 0, "point_pp": 0.0, "ci_low_pp": 0.0, "ci_high_pp": 0.0}
    diffs = [(float(arm_a_by_prob[sid]) - float(arm_b_by_prob[sid])) * 100.0 for sid in common]
    point = sum(diffs) / n
    rng = random.Random(int(seed))
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(int(n_bootstrap))]
    boots.sort()
    return {
        "n_paired": n,
        "point_pp": round(point, 2),
        "ci_low_pp": round(_percentile(boots, 2.5), 2),
        "ci_high_pp": round(_percentile(boots, 97.5), 2),
    }


def build_three_arm_interleaved_schedule(
    problem_ids: Sequence[str],
    *,
    dialogues_per_problem: int = 4,
    arms: Sequence[str] = ARMS_T081,
) -> list[dict[str, Any]]:
    """Build balanced cyclic-rotated 3-arm interleaved schedule."""
    arm_list = list(arms)
    if len(arm_list) != 3:
        raise ValueError(f"expected 3 arms, got {arm_list}")
    schedule: list[dict[str, Any]] = []
    for p_idx, sid in enumerate(problem_ids):
        rot = p_idx % 3
        order = arm_list[rot:] + arm_list[:rot]
        for d_idx in range(int(dialogues_per_problem)):
            for arm_id in order:
                schedule.append(
                    {
                        "source_id": str(sid),
                        "problem_idx": p_idx,
                        "dialogue_idx": d_idx,
                        "arm_id": arm_id,
                    }
                )
    return schedule


def evaluate_stage3_criteria(
    *,
    sel_minus_a7_gw_ci_low_pp: float,
    sel_minus_a7_author_g_point_pp: float,
    a7_det_leak_rate_pct: float,
    sel_det_leak_rate_pct: float,
    sel_minus_a7_overlap_point_pp: float,
    sel_minus_rand_gw_point_pp: float,
    leak_tolerance_pp: float = LEAK_RATE_TOLERANCE_PP,
    overlap_pass_line_pp: float = ANTI_COPY_PASS_LINE_PP,
) -> dict[str, Any]:
    """Evaluate T-081 v2 Criterion 2 (SOTA), Criterion 3 (Anti-copying), Criterion 4 (Attribution)."""
    c_gw = float(sel_minus_a7_gw_ci_low_pp) > 0.0
    c_author = float(sel_minus_a7_author_g_point_pp) >= 0.0
    leak_diff_pp = float(sel_det_leak_rate_pct) - float(a7_det_leak_rate_pct)
    c_leak = leak_diff_pp <= float(leak_tolerance_pp)
    c_anticopy = float(sel_minus_a7_overlap_point_pp) <= float(overlap_pass_line_pp)

    is_new_sota = bool(c_gw and c_author and c_leak and c_anticopy)
    gain_from_selection = bool(float(sel_minus_rand_gw_point_pp) >= 0.0)

    verdict = "NEW_SOTA" if is_new_sota else (
        "REJECT_ANTICOPY_EXCEEDED" if (c_gw and c_author and c_leak and not c_anticopy) else "KEEP_A7"
    )
    attribution = (
        "selection_driven_gain"
        if gain_from_selection
        else "extra_round_self_sft_gain_only"
    )
    return {
        "criterion2_sota": {
            "selfbuilt_gw_ci_low_gt_0": c_gw,
            "author_g_point_ge_0": c_author,
            "det_leak_within_plus_2pp": c_leak,
            "det_leak_diff_pp": round(leak_diff_pp, 2),
            "anticopy_passed": c_anticopy,
            "overlap_diff_pp": round(float(sel_minus_a7_overlap_point_pp), 2),
            "is_new_sota": is_new_sota,
        },
        "criterion4_attribution": {
            "sel_minus_rand_gw_point_pp": round(float(sel_minus_rand_gw_point_pp), 2),
            "gain_from_selection": gain_from_selection,
            "attribution": attribution,
        },
        "verdict": verdict,
    }


def _stage3_cache_key(run_version: str, arm_id: str, source_id: str, dialogue_idx: int) -> str:
    return hashlib.sha256(
        f"{run_version}|{arm_id}|{source_id}|{int(dialogue_idx)}".encode("utf-8")
    ).hexdigest()


def _append_jsonl_0600(path: Path, rec: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _summarize_stage3_records(
    records: Sequence[Mapping[str, Any]],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    by_arm: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        by_arm[str(r["arm_id"])].append(r)

    arm_stats: dict[str, dict[str, Any]] = {}
    gw_by_arm_prob: dict[str, dict[str, float]] = {}
    au_by_arm_prob: dict[str, dict[str, float]] = {}
    ov_by_arm: dict[str, dict[str, Any]] = {}

    for arm in ARMS_T081:
        recs = by_arm.get(arm, [])
        n_d = len(recs)
        gw_p: dict[str, list[float]] = defaultdict(list)
        au_p: dict[str, list[float]] = defaultdict(list)
        det_leaks = 0
        qwen4_leaks = 0
        blanked_dlgs = 0
        hit_limit_dlgs = 0
        for r in recs:
            sid = str(r["source_id"])
            sc = r.get("scores") or {}
            if sc.get("wnorm_g_over_w") is not None:
                gw_p[sid].append(float(sc["wnorm_g_over_w"]))
            if sc.get("author_transfer_g") is not None:
                au_p[sid].append(float(sc["author_transfer_g"]))
            if (r.get("deterministic_leak") or {}).get("leaked"):
                det_leaks += 1
            if str(r.get("no_leak")) != "OK":
                qwen4_leaks += 1
            if int(r.get("blanked_turns", 0)) > 0:
                blanked_dlgs += 1
            if str(r.get("finish_reason", "")) in ("token_budget", "max_teacher_turns"):
                hit_limit_dlgs += 1

        gw_means = {s: sum(v) / len(v) for s, v in gw_p.items() if v}
        au_means = {s: sum(v) / len(v) for s, v in au_p.items() if v}
        gw_by_arm_prob[arm] = gw_means
        au_by_arm_prob[arm] = au_means
        ov_sum = summarize_group_tutor_prior_overlap(recs)
        ov_by_arm[arm] = ov_sum
        arm_stats[arm] = {
            "n_dialogues": n_d,
            "n_problems": len(gw_means),
            "tiered_gw_mean_pct": round((sum(gw_means.values()) / len(gw_means)) * 100.0, 2) if gw_means else 0.0,
            "author_g_mean_pct": round((sum(au_means.values()) / len(au_means)) * 100.0, 2) if au_means else 0.0,
            "det_leak_rate_pct": round((det_leaks / n_d) * 100.0, 2) if n_d else 0.0,
            "qwen4_leak_reject_rate_pct": round((qwen4_leaks / n_d) * 100.0, 2) if n_d else 0.0,
            "blanked_dialogue_rate_pct": round((blanked_dlgs / n_d) * 100.0, 2) if n_d else 0.0,
            "hit_limit_rate_pct": round((hit_limit_dlgs / n_d) * 100.0, 2) if n_d else 0.0,
            "tutor_prior_overlap": {k: v for k, v in ov_sum.items() if not k.startswith("per_problem_")},
        }

    sel_vs_a7_gw = paired_metric_bootstrap_pp(
        gw_by_arm_prob["R2-sel"], gw_by_arm_prob["A7"], n_bootstrap=n_bootstrap, seed=seed
    )
    sel_vs_a7_au = paired_metric_bootstrap_pp(
        au_by_arm_prob["R2-sel"], au_by_arm_prob["A7"], n_bootstrap=n_bootstrap, seed=seed
    )
    sel_vs_rand_gw = paired_metric_bootstrap_pp(
        gw_by_arm_prob["R2-sel"], gw_by_arm_prob["R2-rand"], n_bootstrap=n_bootstrap, seed=seed
    )
    sel_vs_a7_ov = paired_overlap_contrast(
        ov_by_arm["R2-sel"], ov_by_arm["A7"], n_bootstrap=n_bootstrap, seed=seed
    )

    criteria = evaluate_stage3_criteria(
        sel_minus_a7_gw_ci_low_pp=sel_vs_a7_gw["ci_low_pp"],
        sel_minus_a7_author_g_point_pp=sel_vs_a7_au["point_pp"],
        a7_det_leak_rate_pct=arm_stats["A7"]["det_leak_rate_pct"],
        sel_det_leak_rate_pct=arm_stats["R2-sel"]["det_leak_rate_pct"],
        sel_minus_a7_overlap_point_pp=sel_vs_a7_ov["point_pp"],
        sel_minus_rand_gw_point_pp=sel_vs_rand_gw["point_pp"],
    )
    return {
        "arms": arm_stats,
        "contrasts": {
            "R2-sel_minus_A7_tiered_gw": sel_vs_a7_gw,
            "R2-sel_minus_A7_author_g": sel_vs_a7_au,
            "R2-sel_minus_R2-rand_tiered_gw": sel_vs_rand_gw,
            "R2-sel_minus_A7_overlap": sel_vs_a7_ov,
        },
        "criteria": criteria,
    }


async def run_stage3_eval_async(
    args: argparse.Namespace,
    *,
    tutor_clients: Optional[Mapping[str, Any]] = None,
    student_clients: Optional[Sequence[Any]] = None,
    qwen4_client: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    grader: Optional[Any] = None,
    gate_judge: Optional[Any] = None,
    preflight_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Run Stage 3 smoke (Dev-100) or formal full (Dev-500) 3-arm interleaved evaluation."""
    parity = verify_a7_inference_parity()
    if not parity["ok"]:
        raise ValueError(f"A7 inference parity failed: {parity['errors']}")

    # Guard: smoke MUST NOT touch Dev-500
    probs_path = Path(args.eval_problems_jsonl)
    if args.mode == "smoke" and "dev500" in probs_path.name.lower():
        raise ValueError(f"FORBIDDEN: Stage 3 smoke must use Dev-100 only, got {probs_path.name}")

    merged_dirs = [d for d in (args.a7_model_path, args.r2_sel_model_path, args.r2_rand_model_path) if d]
    if preflight_fn is not None:
        pf = preflight_fn()
    else:
        pf = run_preflight_guards(required_gpus=8, merged_dirs=merged_dirs)
    if not pf.get("ok"):
        raise RuntimeError(f"STAGE3_PREFLIGHT_BLOCKED: {json.dumps(pf, sort_keys=True)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    transcripts_path = out_dir / "transcripts" / f"stage3_{args.mode}_3arm.jsonl"

    problems = [
        json.loads(ln)
        for ln in probs_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if args.mode == "smoke":
        d_per_p = int(args.smoke_dialogues_per_problem)
        n_p = max(1, (int(args.smoke_dialogues_per_arm) + d_per_p - 1) // d_per_p)
        problems = sorted(problems, key=lambda p: str(p["source_id"]))[:n_p]
        schedule = build_three_arm_interleaved_schedule(
            [str(p["source_id"]) for p in problems], dialogues_per_problem=d_per_p
        )[: int(args.smoke_dialogues_per_arm) * 3]
    else:
        problems = sorted(problems, key=lambda p: str(p["source_id"]))
        schedule = build_three_arm_interleaved_schedule(
            [str(p["source_id"]) for p in problems],
            dialogues_per_problem=int(args.dialogues_per_problem),
        )

    prob_by_id = {str(p["source_id"]): p for p in problems}
    expected_ck = {
        (s["arm_id"], s["source_id"], int(s["dialogue_idx"])): _stage3_cache_key(
            str(args.run_version), s["arm_id"], s["source_id"], int(s["dialogue_idx"])
        )
        for s in schedule
    }

    existing: dict[tuple[str, str, int], dict[str, Any]] = {}
    if transcripts_path.is_file():
        for ln in transcripts_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            key = (str(r["arm_id"]), str(r["source_id"]), int(r["dialogue_idx"]))
            if key in expected_ck and str(r.get("cache_key") or "") == expected_ck[key]:
                existing[key] = r

    todo = [
        (i, s)
        for i, s in enumerate(schedule)
        if (s["arm_id"], s["source_id"], int(s["dialogue_idx"])) not in existing
    ]

    if todo:
        from openai import AsyncOpenAI
        from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader, load_verified_author_gate_prompts
        from training.cs_bsp_t052.batch_n_clients import Qwen4BatchedGateJudge

        if tutor_clients is None:
            tutor_clients = {
                "A7": AsyncOpenAI(base_url=args.a7_api_base, api_key="EMPTY", timeout=600.0, max_retries=0),
                "R2-sel": AsyncOpenAI(base_url=args.r2_sel_api_base, api_key="EMPTY", timeout=600.0, max_retries=0),
                "R2-rand": AsyncOpenAI(base_url=args.r2_rand_api_base, api_key="EMPTY", timeout=600.0, max_retries=0),
            }
        if student_clients is None:
            sbases = [x.strip() for x in str(args.student_api_bases).split(",") if x.strip()]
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
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                args.tokenizer_dir, local_files_only=True, trust_remote_code=False
            )

        arm_meta = {
            "A7": (args.a7_model_path, args.a7_api_base, "tutor-a7-cs-bsp-27b-sft"),
            "R2-sel": (args.r2_sel_model_path, args.r2_sel_api_base, "tutor-r2-sel-27b-sft"),
            "R2-rand": (args.r2_rand_model_path, args.r2_rand_api_base, "tutor-r2-rand-27b-sft"),
        }
        specs = {
            arm_id: build_a7_parity_spec(
                arm_id=arm_id,
                model_path=str(mp or args.tokenizer_dir),
                tokenizer_path=str(args.tokenizer_dir),
                api_base=str(ep),
                served_model_name=srv,
            )
            for arm_id, (mp, ep, srv) in arm_meta.items()
        }

        sem = asyncio.Semaphore(int(args.concurrency))
        write_lock = asyncio.Lock()
        fail_guard = TechFailureGuard(max_rate=0.01)

        async def _worker(slot_i: int, slot: Mapping[str, Any]) -> None:
            async with sem:
                fail_guard.assert_ok()
                arm_id = str(slot["arm_id"])
                sid = str(slot["source_id"])
                d_idx = int(slot["dialogue_idx"])
                ck = expected_ck[(arm_id, sid, d_idx)]
                rec = await run_a7_parity_slot(
                    arm_id=arm_id,
                    spec=specs[arm_id],
                    prob=prob_by_id[sid],
                    dialogue_idx=d_idx,
                    slot_idx=slot_i,
                    tutor_client=tutor_clients[arm_id],
                    student_clients=student_clients,
                    student_model=str(args.student_model_name),
                    grader=grader,
                    gate_judge=gate_judge,
                    tokenizer=tokenizer,
                    cache_key=ck,
                    include_author_track=True,
                )
                async with write_lock:
                    fail_guard.record(rec["calls"], rec["failures"])
                    _append_jsonl_0600(transcripts_path, rec)
                    existing[(arm_id, sid, d_idx)] = rec
                    fail_guard.assert_ok()

        await asyncio.gather(*[_worker(i, s) for i, s in todo])

    ordered = [existing[(s["arm_id"], s["source_id"], int(s["dialogue_idx"]))] for s in schedule]
    total_calls = sum(int(r.get("calls", 0)) for r in ordered)
    total_failures = sum(int(r.get("failures", 0)) for r in ordered)

    eval_summary = _summarize_stage3_records(
        ordered,
        n_bootstrap=int(args.n_bootstrap),
        seed=int(args.seed),
    )
    summary = {
        "mode": str(args.mode),
        "run_version": str(args.run_version),
        "n_slots_planned": len(schedule),
        "n_slots_completed": len(ordered),
        "n_resumed_slots": len(schedule) - len(todo),
        "calls": total_calls,
        "failures": total_failures,
        "fail_rate": round(total_failures / total_calls, 6) if total_calls else 0.0,
        **eval_summary,
    }
    (out_dir / f"stage3_{args.mode}_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def build_stage3_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-081 Stage 3: 3-arm interleaved Dev-500 evaluation CLI")
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-problems-jsonl", required=True)
    ap.add_argument("--run-version", default="t081_stage3_v1")
    ap.add_argument("--dialogues-per-problem", type=int, default=4)
    ap.add_argument("--smoke-dialogues-per-arm", type=int, default=6)
    ap.add_argument("--smoke-dialogues-per-problem", type=int, default=2)
    ap.add_argument("--a7-model-path", default="")
    ap.add_argument("--r2-sel-model-path", default="")
    ap.add_argument("--r2-rand-model-path", default="")
    ap.add_argument("--a7-api-base", default="")
    ap.add_argument("--r2-sel-api-base", default="")
    ap.add_argument("--r2-rand-api-base", default="")
    ap.add_argument("--student-api-bases", default="")
    ap.add_argument("--student-model-name", default="student-8b")
    ap.add_argument("--qwen4-api-base", default="")
    ap.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_stage3_parser()
    args = ap.parse_args(argv)
    summary = asyncio.run(run_stage3_eval_async(args))
    print(f"status: STAGE3_{str(args.mode).upper()}_DONE")
    print("rc: 0")
    print(f"calls: {summary['calls']}")
    print(f"failures: {summary['failures']}")
    print(f"n_slots_completed: {summary['n_slots_completed']}")
    print(f"verdict: {summary['criteria']['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
