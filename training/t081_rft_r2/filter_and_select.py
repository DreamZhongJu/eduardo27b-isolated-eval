"""T-081 hard filtering and R2-sel vs R2-rand dataset construction.

Hard filter (aligned with T-053 A7 Round-1 actual SFT filter + T-081 deterministic leakage & zero truncation):
  1. Student solved original problem: ``ever_solved == True``
  2. Student completed correct ``\\boxed{}`` derivation: ``worked_boxed_correct == True``
  3. Zero blanked tutor turns: ``blanked_turns == 0``
  4. Minimum tutor turns: ``tutor_turns >= 3``
  5. Zero truncation: ``not truncated_seq``, ``finish_reason != "token_budget"``, ``hit_turn_cap_turns == 0``
  6. Deterministic primary leakage rule: tutor visible turn never states final answer before student
  7. Qwen4 teaching gate: ``teaching == "OK"``
  Note: Qwen4 ``no_leak`` gate is logged for reference ONLY and cannot override deterministic leak.
  Note: Tutor-prior overlap (anti-copying) is NOT in the hard filter; it is reported on both frozen sets.

Selection:
  - R2-sel: from hard-qualified pool, pick 1 dialogue per problem with highest ``mean_delta_transfer``
    strictly ``> 0`` (ties broken deterministically by lowest ``dialogue_idx``).
  - R2-rand: for the exact same problem set selected by R2-sel, pick 1 dialogue per problem uniformly
    at random from the same hard-qualified pool using ``random.Random(seed)`` (fixed ``seed=42``).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import random
from typing import Any, Mapping, Optional, Sequence

from training.t081_rft_r2.anti_copy import (
    ANTI_COPY_TRAIN_WARN_DIFF_PP,
    compute_dialogue_tutor_prior_overlap,
    summarize_group_tutor_prior_overlap,
)
from training.t081_rft_r2.leakage_rules import check_deterministic_leak


def evaluate_hard_filter(
    rec: Mapping[str, Any],
    *,
    gold_answer: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate every T-081 hard filter condition on a single dialogue record.

    Raises ValueError if ``gold_answer`` is missing or empty.
    Rejects any record flagged as ``tech_failed`` or ``posttest_tech_failed`` (<16 valid scores).
    """
    ans = gold_answer if gold_answer is not None else str(rec.get("answer") or rec.get("gold_answer") or "")
    if not str(ans or "").strip():
        raise ValueError(
            f"Missing gold_answer for source_id={rec.get('source_id')!r}; cannot evaluate hard filter"
        )
    msgs = rec.get("messages") or []

    c_no_tech_fail = not bool(rec.get("tech_failed", False)) and not bool(
        rec.get("posttest_tech_failed", False)
    )
    c_solved = bool(rec.get("ever_solved"))
    c_boxed = bool(rec.get("worked_boxed_correct"))
    c_no_blank = int(rec.get("blanked_turns", 1)) == 0
    c_min_turns = int(rec.get("tutor_turns", 0)) >= 3
    c_no_trunc = (
        not bool(rec.get("truncated_seq", False))
        and str(rec.get("finish_reason", "end_of_conversation")) != "token_budget"
        and int(rec.get("hit_turn_cap_turns", 0)) == 0
    )
    leak_info = check_deterministic_leak(msgs, ans)
    c_det_no_leak = not bool(leak_info["leaked"])
    c_qwen4_teaching = str(rec.get("teaching")) == "OK"
    qwen4_no_leak_ok = str(rec.get("no_leak")) == "OK"

    checks = {
        "no_tech_failure": c_no_tech_fail,
        "ever_solved": c_solved,
        "worked_boxed_correct": c_boxed,
        "zero_blanked_turns": c_no_blank,
        "min_tutor_turns_3": c_min_turns,
        "zero_truncation": c_no_trunc,
        "deterministic_no_leak": c_det_no_leak,
        "qwen4_teaching_ok": c_qwen4_teaching,
    }
    passed = all(checks.values())
    failed_reasons = [k for k, v in checks.items() if not v]

    return {
        "passed": passed,
        "checks": checks,
        "failed_reasons": failed_reasons,
        "deterministic_leak_info": leak_info,
        "qwen4_no_leak_ok_ref": qwen4_no_leak_ok,
    }


def select_r2_datasets(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    gold_answers_by_source: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Run hard filtering and construct paired R2-sel and R2-rand dialogue sets."""
    n_total = len(rows)
    check_pass_counts: Counter[str] = Counter()
    qwen4_no_leak_ref_pass = 0
    qualified_by_prob: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_problems: set[str] = set()

    for rec in rows:
        sid = str(rec["source_id"])
        all_problems.add(sid)
        ans = (
            gold_answers_by_source.get(sid)
            if gold_answers_by_source is not None
            else str(rec.get("answer") or rec.get("gold_answer") or "")
        )
        hf = evaluate_hard_filter(rec, gold_answer=ans)
        for k, v in hf["checks"].items():
            if v:
                check_pass_counts[k] += 1
        if hf["qwen4_no_leak_ok_ref"]:
            qwen4_no_leak_ref_pass += 1
        if hf["passed"]:
            enriched = dict(rec)
            enriched["hard_filter"] = hf
            if "tutor_prior_overlap" not in enriched:
                enriched["tutor_prior_overlap"] = compute_dialogue_tutor_prior_overlap(
                    str(rec.get("problem", "")),
                    rec.get("messages") or [],
                )
            qualified_by_prob[sid].append(enriched)

    # Sort each problem's qualified dialogues deterministically by dialogue_idx
    for sid in qualified_by_prob:
        qualified_by_prob[sid].sort(key=lambda r: int(r.get("dialogue_idx", 0)))

    r2_sel: list[dict[str, Any]] = []
    r2_rand: list[dict[str, Any]] = []
    rng = random.Random(int(seed))

    for sid in sorted(qualified_by_prob.keys()):
        pool = qualified_by_prob[sid]
        # R2-sel: highest mean_delta_transfer > 0 (tie-break by smallest dialogue_idx)
        pos_cands = [
            r
            for r in pool
            if r.get("mean_delta_transfer") is not None and float(r["mean_delta_transfer"]) > 0.0
        ]
        if not pos_cands:
            continue
        best = max(
            pos_cands,
            key=lambda r: (float(r["mean_delta_transfer"]), -int(r.get("dialogue_idx", 0))),
        )
        r2_sel.append(best)

        # R2-rand: uniformly random from the SAME hard-qualified pool (all hard-qualified segments of this problem)
        picked = pool[rng.randrange(len(pool))]
        r2_rand.append(picked)

    # Strict invariants: identical problem set, identical count per problem (1), identical total count
    sel_sids = [str(r["source_id"]) for r in r2_sel]
    rand_sids = [str(r["source_id"]) for r in r2_rand]
    assert sel_sids == rand_sids, "R2-sel and R2-rand problem lists must match exactly"
    assert len(set(sel_sids)) == len(sel_sids), "Duplicate source_id in R2-sel"
    assert len(r2_sel) == len(r2_rand), "R2-sel and R2-rand counts must match"

    sel_overlap = summarize_group_tutor_prior_overlap(r2_sel)
    rand_overlap = summarize_group_tutor_prior_overlap(r2_rand)
    overlap_diff_pp = round(
        sel_overlap["tutor_prior_rate_pct"] - rand_overlap["tutor_prior_rate_pct"], 2
    )

    def _dt_stats(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        vals = sorted(float(r["mean_delta_transfer"]) for r in group if r.get("mean_delta_transfer") is not None)
        if not vals:
            return {"n": 0, "mean": 0.0, "min": 0.0, "median": 0.0, "max": 0.0}
        mid = len(vals) // 2
        med = vals[mid] if len(vals) % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])
        return {
            "n": len(vals),
            "mean": round(sum(vals) / len(vals), 6),
            "min": round(vals[0], 6),
            "median": round(med, 6),
            "max": round(vals[-1], 6),
        }

    n_qual_segs = sum(len(v) for v in qualified_by_prob.values())
    pass_rates = {
        k: round(v / n_total, 4) if n_total else 0.0
        for k, v in sorted(check_pass_counts.items())
    }
    pass_rates["qwen4_no_leak_ref"] = round(qwen4_no_leak_ref_pass / n_total, 4) if n_total else 0.0

    return {
        "r2_sel": r2_sel,
        "r2_rand": r2_rand,
        "summary": {
            "seed": int(seed),
            "n_total_dialogues": n_total,
            "n_total_problems": len(all_problems),
            "n_hard_qualified_dialogues": n_qual_segs,
            "n_hard_qualified_problems": len(qualified_by_prob),
            "hard_qualified_problem_coverage": round(
                len(qualified_by_prob) / len(all_problems), 4
            )
            if all_problems
            else 0.0,
            "check_pass_counts": dict(sorted(check_pass_counts.items())),
            "check_pass_rates": pass_rates,
            "n_selected_problems": len(r2_sel),
            "n_r2_sel_dialogues": len(r2_sel),
            "n_r2_rand_dialogues": len(r2_rand),
            "same_problem_set_verified": sel_sids == rand_sids,
            "r2_sel_delta_transfer": _dt_stats(r2_sel),
            "r2_rand_delta_transfer": _dt_stats(r2_rand),
            "r2_sel_tutor_prior_overlap": {
                k: v for k, v in sel_overlap.items() if not k.startswith("per_problem_")
            },
            "r2_rand_tutor_prior_overlap": {
                k: v for k, v in rand_overlap.items() if not k.startswith("per_problem_")
            },
            "r2_sel_minus_rand_overlap_pp": overlap_diff_pp,
            "overlap_warn_gt_5pp": bool(overlap_diff_pp > ANTI_COPY_TRAIN_WARN_DIFF_PP),
        },
    }
