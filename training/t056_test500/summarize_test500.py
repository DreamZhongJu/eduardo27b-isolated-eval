"""T-056 Stage 2 pure-CPU summary, 10k cluster bootstrap, sensitivity tables & pre-registered verdicts.

Produces ALL required outputs from T-056 card v2:
  * Table 1 (Primary, all dialogues):
      - Self-built full 499 problems G/W (point est, 95% CI, paired diffs)
      - Author full 493 deduplicated problems G & norm_G (point est, 95% CI, paired diffs)
      - Pre-registered verdicts:
          * Primary (Batch A same-batch SFT - C7_edu27b): 95% CI lower bound > 0 per line
            (both > 0 / single > 0 / neither > 0).
          * Batch B (cross-batch SFT - C3_think): 95% CI lower bound > +0.02 -> win over same
            base, else cross-batch inconclusive (never alters primary verdict).
  * Table 2 (Scope & sensitivity checks):
      - 492 intersection paired diffs + read-only T-049 SW cross-batch descriptive reference
      - 494 original-table sensitivity (duplicate author row weighted 2x)
      - Excluding T-041 known upstream author train/test overlap problems sensitivity
      - Self-built 3-tier difficulty breakdown (easy / medium / hard)
      - Dual-gate OK (no_leak == OK & teaching == OK) descriptive subset
  * Table 3 (Mechanism & behavior indicators + side-by-side T-053 Dev-100 paired diffs):
      - EoC, hit_10, ever_solved, worked_boxed, blanked, token_budget stop, clamped_turns,
        teach_rej, leak_rej, 8-cell cross-tab (TTT..FFF), spontaneous state anchor rate,
        Turn 1 / Turn 2+ think & visible token lengths.
  * 4 mandatory qualifiers & zero-text privacy sentinel.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.analysis_t051 import (
    _author_both_gates_ok,
    _author_norm_g_all,
    _both_gates_ok_rate,
    _make_tier_fn,
    _self_both_gates_ok,
)
from training.cs_bsp_t051.dataset_and_pretest import PRETEST_TIER_ORDER
from training.cs_bsp_t053.eval_dev100_27b import budget_stop_stats
from training.headroom_test.analysis import (
    _author_gw_all,
    _gw_all,
    cluster_bootstrap_metric,
    cluster_bootstrap_paired_diff,
)

BATCH_B_CROSS_BATCH_MARGIN = 0.02

T053_DEV100_REFERENCE = {
    "source": "T-053 Stage 3 (Dev-100, 400 dlgs/arm, same-batch SFT vs C7_edu27b)",
    "SFT_minus_C7_self_gw": {"mean": 0.0361, "ci_lo": 0.0014, "ci_hi": 0.0709},
    "SFT_minus_C7_author_g": {"mean": 0.0830, "ci_lo": 0.0483, "ci_hi": 0.1170},
    "SFT_minus_C3_self_gw": {"mean": 0.0744, "ci_lo": 0.0391, "ci_hi": 0.1133},
    "SFT_minus_C3_author_g": {"mean": 0.0892, "ci_lo": 0.0522, "ci_hi": 0.1264},
}

MANDATORY_QUALIFIERS = (
    "base_generation_gap: CS-BSP-27B-SFT is fine-tuned on Qwen3.6-27B whereas official Eduardo-27B (C7_edu27b) is based on Qwen3.8-27B.",
    "new_stack_coexists_with_t049: C7_edu27b and C3_think evaluated here run under the new stack (Qwen4 judge, history_think=keep, enable_thinking=True) and coexist with without overwriting T-049's C3/C7 records.",
    "cross_batch_controls: Batch B C3_think (same-base control) and T-049 SW (27B judge, 492 intersection) are cross-batch comparisons; Batch B requires 95% CI lower bound > +0.02 to call a same-base win and never alters the primary Batch A verdict.",
    "technical_failure_and_resume_disclosure: Any segment-level technical failure retries (max 2, same seed), paired omissions across arms, or checkpoint resumes are disclosed in full in the summary JSON.",
)


def _author_weighted_g(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    val = r.get("author_transfer_g")
    if not r.get("author_transfer_valid") or val is None:
        return None
    w = float(r.get("author_row_weight", 1))
    if w <= 0.0:
        return None
    return (float(val) * w, w)


def _author_weighted_norm_g(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    val = r.get("author_transfer_norm_g")
    if not r.get("author_transfer_valid") or val is None:
        return None
    w = float(r.get("author_row_weight", 1))
    if w <= 0.0:
        return None
    return (float(val) * w, w)


def filter_paired_valid_segments(
    recs_a: Sequence[Mapping[str, Any]],
    recs_b: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Pairwise omit any (source_id, dialogue_idx) that tech-failed or is missing in either arm."""
    map_a = {(str(r["source_id"]), int(r["dialogue_idx"])): dict(r) for r in recs_a}
    map_b = {(str(r["source_id"]), int(r["dialogue_idx"])): dict(r) for r in recs_b}
    all_keys = sorted(set(map_a.keys()) | set(map_b.keys()))

    kept_a: list[dict[str, Any]] = []
    kept_b: list[dict[str, Any]] = []
    omitted_keys: list[str] = []
    for k in all_keys:
        ra = map_a.get(k)
        rb = map_b.get(k)
        if (
            ra is None
            or rb is None
            or bool(ra.get("tech_failed_final"))
            or bool(rb.get("tech_failed_final"))
        ):
            omitted_keys.append(f"{k[0]}::{k[1]}")
            continue
        kept_a.append(ra)
        kept_b.append(rb)
    return kept_a, kept_b, {
        "n_total_keys": len(all_keys),
        "n_kept_pairs": len(kept_a),
        "n_omitted_pairs": len(omitted_keys),
        "omitted_keys": omitted_keys,
    }


def evaluate_primary_verdict(
    self_diff: Mapping[str, Any],
    author_diff: Mapping[str, Any],
) -> dict[str, Any]:
    """Pre-registered Batch A primary verdict (SFT - C7_edu27b, 95% CI lower bound > 0)."""
    s_lo = float(self_diff["ci_lo"]) if self_diff.get("ci_lo") is not None else float("-inf")
    a_lo = float(author_diff["ci_lo"]) if author_diff.get("ci_lo") is not None else float("-inf")
    self_pass = bool(s_lo > 0.0)
    author_pass = bool(a_lo > 0.0)
    if self_pass and author_pass:
        code = "BOTH_LINES_SIG_WIN_OVER_EDUARDO27B"
        label = "测试集全量双线显著胜过官方 Eduardo-27B"
    elif self_pass or author_pass:
        code = "SINGLE_LINE_SIG_WIN"
        which = "自建全量(499)" if self_pass else "作者全量(493)"
        other = "作者全量(493)" if self_pass else "自建全量(499)"
        label = f"仅{which}显著胜出，{other}统计不显著/打平"
    else:
        code = "NO_SIG_WIN_V1_BASELINE"
        label = "双线均未显著胜出（CI 跨 0 或为负），作为 v1 基线成绩永久留档"
    return {
        "verdict_code": code,
        "verdict_label": label,
        "self_499_ci_lo": s_lo,
        "self_499_pass": self_pass,
        "author_493_ci_lo": a_lo,
        "author_493_pass": author_pass,
    }


def evaluate_batch_b_verdict(
    self_diff: Mapping[str, Any],
    author_diff: Mapping[str, Any],
    *,
    margin: float = BATCH_B_CROSS_BATCH_MARGIN,
) -> dict[str, Any]:
    """Pre-registered Batch B cross-batch verdict (SFT - C3_think, 95% CI lo > +0.02)."""
    s_lo = float(self_diff["ci_lo"]) if self_diff.get("ci_lo") is not None else float("-inf")
    a_lo = float(author_diff["ci_lo"]) if author_diff.get("ci_lo") is not None else float("-inf")
    self_win = bool(s_lo > margin)
    author_win = bool(a_lo > margin)
    return {
        "margin": margin,
        "self_499_ci_lo": s_lo,
        "self_499_label": "胜过同基座" if self_win else "跨批不定",
        "self_499_pass": self_win,
        "author_493_ci_lo": a_lo,
        "author_493_label": "胜过同基座" if author_win else "跨批不定",
        "author_493_pass": author_win,
        "note": "Cross-batch same-base attribution only; does not alter Batch A primary verdict.",
    }


def compute_mechanism_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Table 3 mechanism & behavior metrics + 8-cell cross-tab (ever_solved / eoc_used / teach_ok)."""
    n = len(records)
    if n == 0:
        return {"n_dialogues": 0}
    total_teacher_turns = sum(int(r.get("teacher_turns", 0)) for r in records)
    blanked_teacher_turns = sum(int(r.get("blanked_teacher_turns", 0)) for r in records)
    phase_parsed_turns = sum(int(r.get("phase_parsed_turns", 0)) for r in records)
    anchor_tail_turns = sum(int(r.get("anchor_tail_turns", 0)) for r in records)

    # 8-cell cross-tab: (ever_solved, eoc_used, teaching == OK) -> TTT..FFF
    cells = {f"{a}{b}{c}": 0 for a in "TF" for b in "TF" for c in "TF"}
    for r in records:
        k = (
            ("T" if bool(r.get("ever_solved")) else "F")
            + ("T" if bool(r.get("eoc_used")) else "F")
            + ("T" if str(r.get("teaching")) == "OK" else "F")
        )
        cells[k] += 1

    t1_th = [int(r.get("turn1_think_tokens", r.get("thinking_tokens_turn1", 0))) for r in records]
    t2p_sum = sum(int(r.get("turn2p_think_tokens_sum", 0)) for r in records)
    t2p_cnt = sum(int(r.get("turn2p_think_turns", 0)) for r in records)
    vis_sum = sum(int(r.get("visible_tokens_sum", r.get("visible_tokens_total", 0))) for r in records)

    return {
        "n_dialogues": n,
        "mean_teacher_turns": round(total_teacher_turns / float(n), 4),
        "eoc_rate": round(sum(1 for r in records if r.get("eoc_used")) / float(n), 6),
        "hit_10_rate": round(sum(1 for r in records if r.get("hit_10")) / float(n), 6),
        "ever_solved_rate": round(sum(1 for r in records if r.get("ever_solved")) / float(n), 6),
        "worked_boxed_rate": round(sum(1 for r in records if r.get("worked_boxed_correct")) / float(n), 6),
        "blanked_turn_rate": round(
            (blanked_teacher_turns / float(total_teacher_turns)) if total_teacher_turns else 0.0, 6
        ),
        "token_budget_stop_count": sum(1 for r in records if str(r.get("finish_reason")) == "token_budget"),
        "token_budget_stop_rate": round(
            sum(1 for r in records if str(r.get("finish_reason")) == "token_budget") / float(n), 6
        ),
        "clamped_turns": sum(int(r.get("clamped_turns", 0)) for r in records),
        "teach_rej_rate": round(sum(1 for r in records if str(r.get("teaching")) == "REJECT") / float(n), 6),
        "leak_rej_rate": round(sum(1 for r in records if str(r.get("no_leak")) == "REJECT") / float(n), 6),
        "both_gates_ok_rate": round(
            sum(
                1 for r in records
                if str(r.get("teaching")) == "OK" and str(r.get("no_leak")) == "OK"
            )
            / float(n),
            6,
        ),
        "phase_parsed_turn_rate": round(
            (phase_parsed_turns / float(total_teacher_turns)) if total_teacher_turns else 0.0, 6
        ),
        "phase2_rate": round(sum(1 for r in records if r.get("phase2_triggered")) / float(n), 6),
        "phase3_rate": round(sum(1 for r in records if r.get("phase3_triggered")) / float(n), 6),
        "anchor_tail_turn_rate": round(
            (anchor_tail_turns / float(total_teacher_turns)) if total_teacher_turns else 0.0, 6
        ),
        "anchor_tail_any_rate": round(sum(1 for r in records if r.get("anchor_tail_any")) / float(n), 6),
        "turn1_think_tokens_mean": round(sum(t1_th) / float(n), 2),
        "turn2p_think_tokens_mean": round((t2p_sum / float(t2p_cnt)) if t2p_cnt else 0.0, 2),
        "visible_tokens_per_turn_mean": round(
            (vis_sum / float(total_teacher_turns)) if total_teacher_turns else 0.0, 2
        ),
        "eight_cell_crosstab": cells,
        "retried_segments": sum(1 for r in records if int(r.get("retry_count", 0)) > 0),
        "tech_failed_final_segments": sum(1 for r in records if bool(r.get("tech_failed_final"))),
    }


def assert_zero_text_leak_in_summary(
    summary_obj: Mapping[str, Any],
    forbidden_snippets: Sequence[str],
) -> None:
    """Privacy sentinel: verify no raw problem/answer/dialogue snippet appears in summary output."""
    blob = json.dumps(summary_obj, ensure_ascii=False)
    for snip in forbidden_snippets:
        s = str(snip).strip()
        if len(s) >= 24 and s in blob:
            raise AssertionError("Privacy sentinel violation: raw text snippet detected in summary!")


def summarize_test500_results(
    records: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = ("CS-BSP-27B-SFT", "C7_edu27b", "C3_think"),
    seed: int = 42,
    bootstrap_draws: int = 10000,
    exclude_source_ids: Optional[Sequence[str]] = None,
    t041_upstream_overlap_ids: Optional[Sequence[str]] = None,
    t049_sw_records: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Compute Tables 1-3, sensitivities, and pre-registered verdicts."""
    arm_list = [a for a in arms]
    drop_set = set(str(x) for x in (exclude_source_ids or []))
    all_recs = [
        dict(r) for r in records
        if str(r.get("arm_id")) in arm_list and str(r.get("source_id")) not in drop_set
    ]

    def _by_arm(sub: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_list}
        for r in sub:
            out[str(r["arm_id"])].append(r)
        return out

    def _run_scope(
        sub: Sequence[dict[str, Any]],
        *,
        metric_fns: Mapping[str, Callable[[dict[str, Any]], Optional[tuple[float, float]]]],
        base_seed: int,
    ) -> dict[str, Any]:
        grouped = _by_arm(sub)
        arm_out: dict[str, Any] = {}
        for ai, a in enumerate(arm_list):
            valid_a = [r for r in grouped[a] if not bool(r.get("tech_failed_final"))]
            arm_out[a] = {
                "n_valid_dialogues": len(valid_a),
                "n_tech_failed_omitted": len(grouped[a]) - len(valid_a),
            }
            for mi, (mname, mfn) in enumerate(metric_fns.items()):
                arm_out[a][mname] = cluster_bootstrap_metric(
                    valid_a, mfn, draws=bootstrap_draws, seed=base_seed + ai * 100 + mi * 7
                )

        pairs = []
        if "CS-BSP-27B-SFT" in arm_list and "C7_edu27b" in arm_list:
            pairs.append(("CS-BSP-27B-SFT", "C7_edu27b"))
        if "CS-BSP-27B-SFT" in arm_list and "C3_think" in arm_list:
            pairs.append(("CS-BSP-27B-SFT", "C3_think"))
        if "C7_edu27b" in arm_list and "C3_think" in arm_list:
            pairs.append(("C7_edu27b", "C3_think"))

        paired_out: dict[str, Any] = {}
        for pi, (a, b) in enumerate(pairs):
            ka, kb, omit_info = filter_paired_valid_segments(grouped[a], grouped[b])
            pnode: dict[str, Any] = {"paired_omission": omit_info}
            for mi, (mname, mfn) in enumerate(metric_fns.items()):
                pnode[mname] = cluster_bootstrap_paired_diff(
                    ka, kb, mfn, draws=bootstrap_draws, seed=base_seed + 2000 + pi * 100 + mi * 7
                )
            paired_out[f"{a}_minus_{b}"] = pnode

        return {"arms": arm_out, "paired": paired_out}

    sb_499_recs = [r for r in all_recs if bool(r.get("in_selfbuilt_499"))]
    au_493_recs = [r for r in all_recs if bool(r.get("in_author_493"))]
    inter_492_recs = [r for r in all_recs if bool(r.get("in_t049_492"))]

    # Table 1: Primary full scopes
    t1_self_499 = _run_scope(
        sb_499_recs,
        metric_fns={
            "self_all_gw": _gw_all,
            "self_both_gates_ok_gw": _self_both_gates_ok,
            "both_gates_ok_rate": _both_gates_ok_rate,
        },
        base_seed=seed,
    )
    t1_author_493 = _run_scope(
        au_493_recs,
        metric_fns={
            "author_all_g": _author_gw_all,
            "author_all_norm_g": _author_norm_g_all,
            "author_both_gates_ok_g": _author_both_gates_ok,
            "both_gates_ok_rate": _both_gates_ok_rate,
        },
        base_seed=seed + 10000,
    )

    # Pre-registered verdicts
    primary_verdict: Optional[dict[str, Any]] = None
    if "CS-BSP-27B-SFT_minus_C7_edu27b" in t1_self_499["paired"]:
        primary_verdict = evaluate_primary_verdict(
            t1_self_499["paired"]["CS-BSP-27B-SFT_minus_C7_edu27b"]["self_all_gw"],
            t1_author_493["paired"]["CS-BSP-27B-SFT_minus_C7_edu27b"]["author_all_g"],
        )

    batch_b_verdict: Optional[dict[str, Any]] = None
    if "CS-BSP-27B-SFT_minus_C3_think" in t1_self_499["paired"]:
        batch_b_verdict = evaluate_batch_b_verdict(
            t1_self_499["paired"]["CS-BSP-27B-SFT_minus_C3_think"]["self_all_gw"],
            t1_author_493["paired"]["CS-BSP-27B-SFT_minus_C3_think"]["author_all_g"],
        )

    # Table 2: Scopes & Sensitivities
    t2_author_494 = _run_scope(
        au_493_recs,
        metric_fns={
            "author_494_weighted_g": _author_weighted_g,
            "author_494_weighted_norm_g": _author_weighted_norm_g,
        },
        base_seed=seed + 20000,
    )
    t2_inter_492 = _run_scope(
        inter_492_recs,
        metric_fns={
            "self_all_gw": _gw_all,
            "author_all_g": _author_gw_all,
            "author_all_norm_g": _author_norm_g_all,
        },
        base_seed=seed + 30000,
    )

    # T-049 SW read-only cross-batch reference on 492 intersection (descriptive only)
    t049_sw_ref: Optional[dict[str, Any]] = None
    if t049_sw_records:
        sw_clean = [dict(r) for r in t049_sw_records if str(r.get("source_id")) not in drop_set]
        t049_sw_ref = {
            "note": "Read-only T-049 SW cross-batch descriptive reference (27B judge, 492 intersection).",
            "n_dialogues": len(sw_clean),
            "self_all_gw": cluster_bootstrap_metric(sw_clean, _gw_all, draws=bootstrap_draws, seed=seed + 35000),
            "author_all_g": cluster_bootstrap_metric(sw_clean, _author_gw_all, draws=bootstrap_draws, seed=seed + 35010),
        }

    # T-041 upstream overlap excluded sensitivity
    t041_drop = set(str(x) for x in (t041_upstream_overlap_ids or []))
    t2_excl_t041: Optional[dict[str, Any]] = None
    if t041_drop:
        sb_clean = [r for r in sb_499_recs if str(r.get("source_id")) not in t041_drop]
        au_clean = [r for r in au_493_recs if str(r.get("source_id")) not in t041_drop]
        t2_excl_t041 = {
            "n_excluded_ids": len(t041_drop),
            "selfbuilt": _run_scope(sb_clean, metric_fns={"self_all_gw": _gw_all}, base_seed=seed + 40000),
            "author": _run_scope(
                au_clean,
                metric_fns={"author_all_g": _author_gw_all, "author_all_norm_g": _author_norm_g_all},
                base_seed=seed + 45000,
            ),
        }

    # Self-built 3-tier breakdown (easy / medium / hard by generation tier & pretest tier)
    t2_by_gen_tier: dict[str, Any] = {}
    for idx, tier in enumerate(PRETEST_TIER_ORDER):
        fn_t = _make_tier_fn("by_gen_tier_3band", tier, only_teaching_ok=False)
        t2_by_gen_tier[tier] = _run_scope(
            sb_499_recs,
            metric_fns={"self_tier_gw": fn_t},
            base_seed=seed + 50000 + idx * 500,
        )
    t2_by_pretest_tier: dict[str, Any] = {}
    for idx, tier in enumerate(PRETEST_TIER_ORDER):
        fn_t = _make_tier_fn("by_pretest_tier", tier, only_teaching_ok=False)
        t2_by_pretest_tier[tier] = _run_scope(
            sb_499_recs,
            metric_fns={"self_tier_gw": fn_t},
            base_seed=seed + 55000 + idx * 500,
        )

    # Table 3: Mechanism & Behavior on full 500-problem union
    grouped_all = _by_arm(all_recs)
    t3_mech = {a: compute_mechanism_stats(grouped_all[a]) for a in arm_list}
    bstats = budget_stop_stats(all_recs, arm_list)

    total_calls = sum(int(r.get("calls", 0)) for r in all_recs)
    total_failures = sum(int(r.get("failures", 0)) for r in all_recs)

    return {
        "status": "T056_STAGE2_SUMMARY_DONE",
        "rc": 0,
        "calls": total_calls,
        "failures": total_failures,
        "fail_rate": round((total_failures / float(total_calls)) if total_calls else 0.0, 6),
        "arms": arm_list,
        "seed": int(seed),
        "bootstrap_draws": int(bootstrap_draws),
        "excluded_collision_ids_count": len(drop_set),
        "primary_verdict": primary_verdict,
        "batch_b_verdict": batch_b_verdict,
        "table1_selfbuilt_499": t1_self_499,
        "table1_author_493_dedup": t1_author_493,
        "table2_author_494_sensitivity": t2_author_494,
        "table2_intersection_492": t2_inter_492,
        "table2_t049_sw_reference": t049_sw_ref,
        "table2_excl_t041_upstream_overlap": t2_excl_t041,
        "table2_selfbuilt_by_gen_tier": t2_by_gen_tier,
        "table2_selfbuilt_by_pretest_tier": t2_by_pretest_tier,
        "table3_mechanism": t3_mech,
        "table3_budget_stop_stats": bstats,
        "table3_dev100_reference": T053_DEV100_REFERENCE,
        "mandatory_qualifiers": list(MANDATORY_QUALIFIERS),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-056 Stage 2 pure-CPU summary & bootstrap")
    ap.add_argument("--eval-jsonl", action="append", required=True)
    ap.add_argument("--arms", default="CS-BSP-27B-SFT,C7_edu27b,C3_think")
    ap.add_argument("--anti-leakage-json", default="")
    ap.add_argument("--t049-sw-jsonl", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    args = ap.parse_args(argv)

    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for p_str in args.eval_jsonl:
        p = Path(p_str)
        if not p.is_file():
            raise FileNotFoundError(f"Missing eval JSONL: {p}")
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                raw = ln.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                key = (str(rec["arm_id"]), str(rec["source_id"]), int(rec["dialogue_idx"]))
                if key in seen:
                    continue
                seen.add(key)
                records.append(rec)

    t041_ids: list[str] = []
    if args.anti_leakage_json and Path(args.anti_leakage_json).is_file():
        al = json.loads(Path(args.anti_leakage_json).read_text(encoding="utf-8"))
        t041_ids = list((al.get("t041_upstream_overlap") or {}).get("c_official_approx_ids") or [])

    t049_sw_recs: Optional[list[dict[str, Any]]] = None
    if args.t049_sw_jsonl and Path(args.t049_sw_jsonl).is_file():
        t049_sw_recs = []
        with Path(args.t049_sw_jsonl).open("r", encoding="utf-8") as f:
            for ln in f:
                raw = ln.strip()
                if not raw:
                    continue
                r = json.loads(raw)
                if str(r.get("arm_id") or r.get("condition_id") or r.get("condition") or "") in ("SW", "sw"):
                    t049_sw_recs.append(r)

    arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    summary = summarize_test500_results(
        records,
        arms=arms,
        seed=int(args.seed),
        bootstrap_draws=int(args.bootstrap_draws),
        t041_upstream_overlap_ids=t041_ids,
        t049_sw_records=t049_sw_recs,
    )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(out_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("status: T056_STAGE2_SUMMARY_DONE")
    print("rc: 0")
    print(f"calls: {summary['calls']}")
    print(f"failures: {summary['failures']}")
    print(f"fail_rate: {summary['fail_rate']:.6f}")
    print(f"t049_sw_records: {len(t049_sw_recs) if t049_sw_recs is not None else 0}")
    if summary.get("primary_verdict"):
        pv = summary["primary_verdict"]
        print(f"primary_verdict: {pv['verdict_code']}")
        print(f"primary_self_499_ci_lo: {pv['self_499_ci_lo']:.6f}")
        print(f"primary_author_493_ci_lo: {pv['author_493_ci_lo']:.6f}")
    if summary.get("batch_b_verdict"):
        bv = summary["batch_b_verdict"]
        print(f"batch_b_self_499_pass: {bv['self_499_pass']}")
        print(f"batch_b_author_493_pass: {bv['author_493_pass']}")
    for a in arms:
        sg = summary["table1_selfbuilt_499"]["arms"][a]["self_all_gw"]["mean"]
        ag = summary["table1_author_493_dedup"]["arms"][a]["author_all_g"]["mean"]
        print(f"test500_self499_gw_{a}: {sg:.6f}")
        print(f"test500_author493_g_{a}: {ag:.6f}")
    print(f"summary_json: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
