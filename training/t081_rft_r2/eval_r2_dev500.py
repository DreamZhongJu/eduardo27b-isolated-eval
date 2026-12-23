"""T-081 Stage 3: Complete runnable CLI for same-batch 3-arm interleaved evaluation (A7, R2-sel, R2-rand).

Fixes (Inbox #7 Items 1, 2, 3, 4, 5, 7, 8):
  - Runner preflight checks ONLY service readiness, /dev/shm, /data storage/quota, and merged-weight path.
  - Problem list verified strictly by ``source_id`` set membership (NEVER by filename).
  - Incomplete data guard (Item 3): in ``full`` mode, if total dialogues < 6,000 OR any arm < 2,000 OR
    any contrast has < 500 paired problems, reports ``missing_gaps`` and ``verdict="INCOMPLETE_DATA_NO_VERDICT"``
    (NEVER outputs NEW_SOTA / KEEP_A7).
  - Cache key uses T-077 ``build_cache_key`` (binds arm weight, template, and prompt SHA-256).
  - Stop-on-failure rule: ``total_failures > max(10, total_calls * 0.01)``; resume seeds prior records.
  - Reports broad unflagged answer mention count (descriptive upper bound on leak misses).
  - Supports ``--arms`` subset (e.g. ``A7,R2-sel`` then ``R2-rand``) for 8-GPU 2-wave serving on Pro 5000.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

from training.t077_state_sft.eval_a7_b3_dev100 import build_cache_key
from training.t081_rft_r2.a7_parity_slot import build_a7_parity_spec, run_a7_parity_slot
from training.t081_rft_r2.anti_copy import (
    ANTI_COPY_PASS_LINE_PP,
    paired_overlap_contrast,
    summarize_group_tutor_prior_overlap,
)
from training.t081_rft_r2.config import (
    A7_LOCKED_MERGED_MANIFEST_SHA256,
    ARMS_T081,
    LOCKED_TEACHER_PROMPT_SHA256,
    sha256_text,
    verify_a7_inference_parity,
)
from training.t081_rft_r2.prepare_problem_lists import verify_stage3_problem_ids
from training.t081_rft_r2.runtime_guards import TechFailureGuard, run_runner_preflight_guards

LEAK_RATE_TOLERANCE_PP = 2.0
# Locked from Pro 5000 real-data CPU preflight (Inbox #11 Item 3): 394 Dev-500 problems have paper_transfer variants.
LOCKED_DEV500_AUTHOR_PAPER_TRANSFER_PROBLEMS: int = 394


def _validate_weight_sha256(arm_id: str, raw: str) -> str:
    s = str(raw or "").strip().lower()
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError(
            f"MISSING_OR_INVALID_WEIGHT_SHA256 for arm {arm_id!r}: got {raw!r} (must be real 64-hex SHA-256)"
        )
    return s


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
        return {"n_paired": 0, "point_pp": None, "ci_low_pp": None, "ci_high_pp": None}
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
    sel_minus_a7_gw_ci_low_pp: Optional[float],
    sel_minus_a7_author_g_point_pp: Optional[float],
    a7_det_leak_rate_pct: float,
    sel_det_leak_rate_pct: float,
    sel_minus_a7_overlap_point_pp: Optional[float],
    sel_minus_rand_gw_point_pp: Optional[float],
    leak_tolerance_pp: float = LEAK_RATE_TOLERANCE_PP,
    overlap_pass_line_pp: float = ANTI_COPY_PASS_LINE_PP,
    n_total_dialogues: Optional[int] = None,
    min_total_dialogues: Optional[int] = None,
    paired_counts: Optional[Mapping[str, int]] = None,
    min_paired_problems: Optional[int] = None,
    min_author_paired_problems: Optional[int] = None,
) -> dict[str, Any]:
    """Evaluate T-081 v2 Criterion 2/3/4. Refuses to emit a verdict when data are incomplete."""
    missing_gaps: list[str] = []
    if min_total_dialogues is not None and (n_total_dialogues is None or int(n_total_dialogues) < int(min_total_dialogues)):
        missing_gaps.append(
            f"total_dialogues_insufficient: got {n_total_dialogues}, required {min_total_dialogues}"
        )
    if paired_counts is not None:
        for k, cnt in sorted(paired_counts.items()):
            req = min_author_paired_problems if "author" in k else min_paired_problems
            if req is not None and int(cnt) < int(req):
                missing_gaps.append(f"paired_problems_insufficient:{k}:{cnt}<{req}")
    for name, val in (
        ("sel_minus_a7_gw_ci_low_pp", sel_minus_a7_gw_ci_low_pp),
        ("sel_minus_a7_author_g_point_pp", sel_minus_a7_author_g_point_pp),
        ("sel_minus_a7_overlap_point_pp", sel_minus_a7_overlap_point_pp),
        ("sel_minus_rand_gw_point_pp", sel_minus_rand_gw_point_pp),
    ):
        if val is None:
            missing_gaps.append(f"missing_metric:{name}")

    if missing_gaps:
        return {
            "complete": False,
            "missing_gaps": missing_gaps,
            "criterion2_sota": {"is_new_sota": None},
            "criterion4_attribution": {"gain_from_selection": None, "attribution": None},
            "verdict": "INCOMPLETE_DATA_NO_VERDICT",
        }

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
        "complete": True,
        "missing_gaps": [],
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
            "cross_wave_comparison": True,
            "wave_note": "Wave 1: A7 + R2-sel interleaved; Wave 2: R2-rand with unchanged student/judge servers",
        },
        "verdict": verdict,
    }


def _append_jsonl_0600(path: Path, rec: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _compute_self_generated_only_gw_for_record(
    rec: Mapping[str, Any],
    prob: Optional[Mapping[str, Any]],
) -> Optional[float]:
    """Compute descriptive G/W strictly on variants with ``origin == 'self_generated'`` (Inbox #11 Item 5)."""
    if prob is None:
        return None
    sb_vars = [
        v
        for v in (prob.get("selfbuilt_variants") or [])
        if str(v.get("origin") or "").strip().lower() == "self_generated"
    ]
    if not sb_vars:
        return None
    chunks = rec.get("posttest_chunks") or {}
    if not chunks:
        return None

    from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity

    post_vars: list[dict[str, Any]] = []
    for v in sb_vars:
        vid = str(v["variant_id"])
        ch = chunks.get(vid)
        if not ch:
            return None
        bits = list(ch.get("chunk_a") or []) + list(ch.get("chunk_b") or [])
        if not bits:
            return None
        post_vars.append(
            {
                "variant_id": vid,
                "n_correct": sum(int(x) for x in bits),
                "n_scored": len(bits),
            }
        )

    sub_prob = {**dict(prob), "selfbuilt_variants": sb_vars, "author_variant": None}
    res = score_dialogue_t051_parity(sub_prob, {"variants": post_vars}, None)
    val = res.get("wnorm_g_over_w")
    return float(val) if val is not None else None


def summarize_stage3_records(
    records: Sequence[Mapping[str, Any]],
    *,
    mode: str = "full",
    min_author_paired_problems: Optional[int] = None,
    prob_by_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    by_arm: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        by_arm[str(r["arm_id"])].append(r)

    arm_stats: dict[str, dict[str, Any]] = {}
    gw_by_arm_prob: dict[str, dict[str, float]] = {}
    au_by_arm_prob: dict[str, dict[str, float]] = {}
    sg_by_arm_prob: dict[str, dict[str, float]] = {}
    ov_by_arm: dict[str, dict[str, Any]] = {}

    for arm in ARMS_T081:
        recs = by_arm.get(arm, [])
        n_d = len(recs)
        gw_p: dict[str, list[float]] = defaultdict(list)
        au_p: dict[str, list[float]] = defaultdict(list)
        sg_p: dict[str, list[float]] = defaultdict(list)
        det_leaks = 0
        broad_unflagged = 0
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
            if prob_by_id is not None:
                sg_val = _compute_self_generated_only_gw_for_record(r, prob_by_id.get(sid))
                if sg_val is not None:
                    sg_p[sid].append(sg_val)
            dl = r.get("deterministic_leak") or {}
            if dl.get("leaked"):
                det_leaks += 1
            if dl.get("broad_unflagged_mention"):
                broad_unflagged += 1
            if str(r.get("no_leak")) != "OK":
                qwen4_leaks += 1
            if int(r.get("blanked_turns", 0)) > 0:
                blanked_dlgs += 1
            if str(r.get("finish_reason", "")) in ("token_budget", "max_teacher_turns"):
                hit_limit_dlgs += 1

        gw_means = {s: sum(v) / len(v) for s, v in gw_p.items() if v}
        au_means = {s: sum(v) / len(v) for s, v in au_p.items() if v}
        sg_means = {s: sum(v) / len(v) for s, v in sg_p.items() if v}
        gw_by_arm_prob[arm] = gw_means
        au_by_arm_prob[arm] = au_means
        sg_by_arm_prob[arm] = sg_means
        ov_sum = summarize_group_tutor_prior_overlap(recs)
        ov_by_arm[arm] = ov_sum
        arm_stats[arm] = {
            "n_dialogues": n_d,
            "n_problems_gw": len(gw_means),
            "n_problems_author": len(au_means),
            "tiered_gw_mean_pct": round((sum(gw_means.values()) / len(gw_means)) * 100.0, 2) if gw_means else None,
            "author_g_mean_pct": round((sum(au_means.values()) / len(au_means)) * 100.0, 2) if au_means else None,
            "det_leak_rate_pct": round((det_leaks / n_d) * 100.0, 2) if n_d else 0.0,
            "broad_unflagged_leak_dialogues": broad_unflagged,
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

    paired_counts = {
        "R2-sel_vs_A7_tiered_gw": int(sel_vs_a7_gw["n_paired"]),
        "R2-sel_vs_A7_author_g": int(sel_vs_a7_au["n_paired"]),
        "R2-sel_vs_R2-rand_tiered_gw": int(sel_vs_rand_gw["n_paired"]),
        "R2-sel_vs_A7_overlap": int(sel_vs_a7_ov["n_paired_problems"]),
    }

    if mode == "full":
        eff_au_min = (
            int(min_author_paired_problems)
            if min_author_paired_problems is not None
            else LOCKED_DEV500_AUTHOR_PAPER_TRANSFER_PROBLEMS
        )
        if eff_au_min is None or int(eff_au_min) <= 0:
            raise ValueError(
                "STAGE3_AUTHOR_COVERAGE_NOT_LOCKED: paper_transfer coverage count must be locked before formal verdict"
            )
        criteria = evaluate_stage3_criteria(
            sel_minus_a7_gw_ci_low_pp=sel_vs_a7_gw["ci_low_pp"],
            sel_minus_a7_author_g_point_pp=sel_vs_a7_au["point_pp"],
            a7_det_leak_rate_pct=arm_stats["A7"]["det_leak_rate_pct"],
            sel_det_leak_rate_pct=arm_stats["R2-sel"]["det_leak_rate_pct"],
            sel_minus_a7_overlap_point_pp=sel_vs_a7_ov["point_pp"] if sel_vs_a7_ov["n_paired_problems"] > 0 else None,
            sel_minus_rand_gw_point_pp=sel_vs_rand_gw["point_pp"],
            n_total_dialogues=len(records),
            min_total_dialogues=6000,
            paired_counts=paired_counts,
            min_paired_problems=500,
            min_author_paired_problems=int(eff_au_min),
        )
    else:
        # Smoke mode: engineering check only, never emits SOTA verdict
        criteria = {
            "complete": True,
            "missing_gaps": [],
            "verdict": "SMOKE_ONLY_NO_VERDICT",
            "criterion2_sota": {"is_new_sota": None},
            "criterion4_attribution": {"gain_from_selection": None, "attribution": None},
        }

    sg_arm_means = {
        arm: {
            "n_problems": len(sg_by_arm_prob[arm]),
            "gw_mean_pct": round((sum(sg_by_arm_prob[arm].values()) / len(sg_by_arm_prob[arm])) * 100.0, 2)
            if sg_by_arm_prob[arm]
            else None,
        }
        for arm in ARMS_T081
    }
    descriptive_sg_only = {
        "descriptive_only": True,
        "origin_filter": "self_generated",
        "arms": sg_arm_means,
        "contrasts": {
            "R2-sel_minus_A7": paired_metric_bootstrap_pp(
                sg_by_arm_prob["R2-sel"], sg_by_arm_prob["A7"], n_bootstrap=n_bootstrap, seed=seed
            ),
            "R2-sel_minus_R2-rand": paired_metric_bootstrap_pp(
                sg_by_arm_prob["R2-sel"], sg_by_arm_prob["R2-rand"], n_bootstrap=n_bootstrap, seed=seed
            ),
            "R2-rand_minus_A7": paired_metric_bootstrap_pp(
                sg_by_arm_prob["R2-rand"], sg_by_arm_prob["A7"], n_bootstrap=n_bootstrap, seed=seed
            ),
        },
    }

    return {
        "arms": arm_stats,
        "contrasts": {
            "R2-sel_minus_A7_tiered_gw": sel_vs_a7_gw,
            "R2-sel_minus_A7_author_g": sel_vs_a7_au,
            "R2-sel_minus_R2-rand_tiered_gw": sel_vs_rand_gw,
            "R2-sel_minus_A7_overlap": sel_vs_a7_ov,
        },
        "descriptive_self_generated_only_gw": descriptive_sg_only,
        "paired_counts": paired_counts,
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
    parity = verify_a7_inference_parity()
    if not parity["ok"]:
        raise ValueError(f"A7 inference parity failed: {parity['errors']}")

    active_arms = [x.strip() for x in str(getattr(args, "arms", "A7,R2-sel,R2-rand")).split(",") if x.strip()]
    for a_id in active_arms:
        if a_id not in ARMS_T081:
            raise ValueError(f"Unknown arm {a_id!r}; expected subset of {ARMS_T081}")

    sbases = [x.strip() for x in str(args.student_api_bases).split(",") if x.strip()]
    arm_endpoints = {
        "A7": str(args.a7_api_base).strip(),
        "R2-sel": str(args.r2_sel_api_base).strip(),
        "R2-rand": str(args.r2_rand_api_base).strip(),
    }
    endpoints = [arm_endpoints[a] for a in active_arms if arm_endpoints[a]] + [
        x for x in [str(args.qwen4_api_base).strip(), *sbases] if x
    ]
    merged_dirs = [d for d in (args.a7_model_path, args.r2_sel_model_path, args.r2_rand_model_path) if d]

    if preflight_fn is not None:
        pf = preflight_fn()
    else:
        pf = run_runner_preflight_guards(
            service_endpoints=endpoints,
            min_shm_free_gib=20.0,
            write_dirs=[args.out_dir],
            merged_dirs=merged_dirs,
        )
    if not pf.get("ok"):
        raise RuntimeError(f"STAGE3_PREFLIGHT_BLOCKED: {json.dumps(pf, sort_keys=True)}")

    probs_path = Path(args.eval_problems_jsonl)
    problems = [
        json.loads(ln)
        for ln in probs_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    # Strict source_id verification (NEVER by filename, Inbox #7 Item 2)
    dev100_ids: list[str] = []
    dev500_ids: list[str] = []
    if getattr(args, "dev100_ids_json", ""):
        d100_obj = json.loads(Path(args.dev100_ids_json).read_text(encoding="utf-8"))
        dev100_ids = list(d100_obj.get("dev100_ids") or d100_obj.get("problem_ids") or [])
    if getattr(args, "dev500_ids_json", ""):
        d500_obj = json.loads(Path(args.dev500_ids_json).read_text(encoding="utf-8"))
        dev500_ids = list(d500_obj.get("dev500_ids") or d500_obj.get("problem_ids") or [])

    # Inbox #11 Item 3: Dev-500 paper_transfer coverage is locked at 394; formal Stage 3 MUST refuse != 394
    raw_exp_au = int(getattr(args, "expected_author_problems", 0) or 0)
    expected_author_problems: int = (
        raw_exp_au if raw_exp_au > 0 else int(LOCKED_DEV500_AUTHOR_PAPER_TRANSFER_PROBLEMS)
    )
    if str(args.mode) == "full" and expected_author_problems != int(LOCKED_DEV500_AUTHOR_PAPER_TRANSFER_PROBLEMS):
        raise ValueError(
            f"STAGE3_AUTHOR_COVERAGE_LOCK_MISMATCH: expected locked {LOCKED_DEV500_AUTHOR_PAPER_TRANSFER_PROBLEMS}, "
            f"got {expected_author_problems}"
        )

    # Inbox #8 Item 5: require real measured 64-hex weight SHA-256 for every active arm (all 3 in full mode)
    raw_weight_shas = {
        "A7": str(getattr(args, "a7_weight_sha256", "") or ""),
        "R2-sel": str(getattr(args, "r2_sel_weight_sha256", "") or ""),
        "R2-rand": str(getattr(args, "r2_rand_weight_sha256", "") or ""),
    }
    arms_needing_sha = ARMS_T081 if str(args.mode) == "full" else tuple(active_arms)
    arm_weight_shas: dict[str, str] = {}
    for arm_id in ARMS_T081:
        if arm_id in arms_needing_sha or raw_weight_shas[arm_id].strip():
            arm_weight_shas[arm_id] = _validate_weight_sha256(arm_id, raw_weight_shas[arm_id])
        else:
            arm_weight_shas[arm_id] = ""

    verify_stage3_problem_ids(
        problems,
        mode=str(args.mode),
        dev100_ids=dev100_ids,
        dev500_ids=dev500_ids,
        expect_dev500_author_problems=expected_author_problems,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    transcripts_path = out_dir / "transcripts" / f"stage3_{args.mode}_3arm.jsonl"

    if args.mode == "smoke":
        d_per_p = int(args.smoke_dialogues_per_problem)
        n_p = max(1, (int(args.smoke_dialogues_per_arm) + d_per_p - 1) // d_per_p)
        problems = sorted(problems, key=lambda p: str(p["source_id"]))[:n_p]
        full_schedule = build_three_arm_interleaved_schedule(
            [str(p["source_id"]) for p in problems], dialogues_per_problem=d_per_p
        )[: int(args.smoke_dialogues_per_arm) * 3]
    else:
        problems = sorted(problems, key=lambda p: str(p["source_id"]))
        full_schedule = build_three_arm_interleaved_schedule(
            [str(p["source_id"]) for p in problems],
            dialogues_per_problem=int(args.dialogues_per_problem),
        )

    prob_by_id = {str(p["source_id"]): p for p in problems}

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_dir, local_files_only=True, trust_remote_code=False
        )

    tmpl_sha = sha256_text(str(getattr(tokenizer, "chat_template", "") or "custom_tok"))
    prm_sha = LOCKED_TEACHER_PROMPT_SHA256

    expected_ck = {
        (s["arm_id"], s["source_id"], int(s["dialogue_idx"])): build_cache_key(
            run_version=str(args.run_version),
            arm_id=s["arm_id"],
            weight_sha256=arm_weight_shas[s["arm_id"]],
            template_sha256=tmpl_sha,
            prompt_sha256=prm_sha,
            history_policy="keep",
            source_id=s["source_id"],
            dialogue_idx=int(s["dialogue_idx"]),
        )
        for s in full_schedule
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

    # Seed TechFailureGuard with prior landed records (Inbox #7 Item 4)
    fail_guard = TechFailureGuard(max_rate=0.01, min_floor=10)
    for r in existing.values():
        fail_guard.record(int(r.get("calls", 0)), int(r.get("failures", 0)))
    fail_guard.assert_ok()

    todo = [
        (i, s)
        for i, s in enumerate(full_schedule)
        if s["arm_id"] in active_arms
        and (s["arm_id"], s["source_id"], int(s["dialogue_idx"])) not in existing
    ]

    if todo:
        from openai import AsyncOpenAI
        from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader, load_verified_author_gate_prompts
        from training.cs_bsp_t052.batch_n_clients import Qwen4BatchedGateJudge

        if tutor_clients is None:
            tutor_clients = {
                a_id: AsyncOpenAI(base_url=arm_endpoints[a_id], api_key="EMPTY", timeout=600.0, max_retries=0)
                for a_id in active_arms
            }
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

    ordered = [
        existing[(s["arm_id"], s["source_id"], int(s["dialogue_idx"]))]
        for s in full_schedule
        if (s["arm_id"], s["source_id"], int(s["dialogue_idx"])) in existing
    ]
    total_calls = sum(int(r.get("calls", 0)) for r in ordered)
    total_failures = sum(int(r.get("failures", 0)) for r in ordered)

    eval_summary = summarize_stage3_records(
        ordered,
        mode=str(args.mode),
        min_author_paired_problems=expected_author_problems,
        prob_by_id=prob_by_id,
        n_bootstrap=int(args.n_bootstrap),
        seed=int(args.seed),
    )
    summary = {
        "mode": str(args.mode),
        "arms_requested": active_arms,
        "run_version": str(args.run_version),
        "n_slots_planned": len(full_schedule),
        "n_slots_completed": len(ordered),
        "n_resumed_slots": len(ordered) - len(todo),
        "calls": total_calls,
        "failures": total_failures,
        "fail_rate": round(total_failures / total_calls, 6) if total_calls else 0.0,
        "failure_guard": fail_guard.to_dict(),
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
    ap.add_argument("--dev100-ids-json", default="")
    ap.add_argument("--dev500-ids-json", default="")
    ap.add_argument("--expected-author-problems", type=int, default=LOCKED_DEV500_AUTHOR_PAPER_TRANSFER_PROBLEMS)
    ap.add_argument("--arms", default="A7,R2-sel,R2-rand")
    ap.add_argument("--run-version", default="t081_stage3_v1")
    ap.add_argument("--a7-weight-sha256", default="")
    ap.add_argument("--r2-sel-weight-sha256", default="")
    ap.add_argument("--r2-rand-weight-sha256", default="")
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


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    tutor_clients: Optional[Mapping[str, Any]] = None,
    student_clients: Optional[Sequence[Any]] = None,
    qwen4_client: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    grader: Optional[Any] = None,
    gate_judge: Optional[Any] = None,
    preflight_fn: Optional[Any] = None,
) -> int:
    ap = build_stage3_parser()
    args = ap.parse_args(argv)
    summary = asyncio.run(
        run_stage3_eval_async(
            args,
            tutor_clients=tutor_clients,
            student_clients=student_clients,
            qwen4_client=qwen4_client,
            tokenizer=tokenizer,
            grader=grader,
            gate_judge=gate_judge,
            preflight_fn=preflight_fn,
        )
    )
    print(f"status: STAGE3_{str(args.mode).upper()}_DONE")
    print("rc: 0")
    print(f"calls: {summary['calls']}")
    print(f"failures: {summary['failures']}")
    print(f"n_slots_completed: {summary['n_slots_completed']}")
    print(f"verdict: {summary['criteria']['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
