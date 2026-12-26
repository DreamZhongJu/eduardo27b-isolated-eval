"""T-081 Stage 3 read-only recomputation & integrity audit (Inbox #19 B.1, #20 v2).

Does NOT modify any evaluation code or kit v10 artifacts, and is strictly read-only
on all persisted rollout files. Reads JSONL strictly split by ``\\n`` (never
``str.splitlines()``, so U+2028/U+2029/U+0085 inside JSON strings never split a row).

Verifies completeness (18 for smoke, 6,000 for full), zero duplicates, 8+8=16 valid
scores per posttest variant, and cache-key provenance rebuilt from preflight 3-arm
manifest hashes (matching ``eval_r2_dev500.py:547-569``).

When any integrity gap exists, reports ONLY the gaps and emits NO verdict
(``INCOMPLETE_DATA_NO_VERDICT``). When complete in ``full`` mode, evaluates Criteria 2,
3, and 4 without rounding and with exact rational arithmetic on boundary thresholds:
  - Deterministic leak (+2 pp): exact ``Fraction(sel_leaks, sel_n) - Fraction(a7_leaks, a7_n) <= Fraction(2, 100)``
    (for 2,000 dialogues/arm, exact integer ``sel_leaks - a7_leaks <= 40``).
  - Tutor-prior overlap (+5 pp): exact ``Fraction`` from persisted
    ``tutor_prior_hits / denominator_eligible_units`` (denominator 0 -> 0), averaged
    within problem then across paired problems, compared directly against ``Fraction(5, 1)``;
    ``passed`` and Criterion 3 ``anticopy_passed`` share the exact same result.
  - Keeps identical thresholds, ``n_bootstrap=10000``, and ``seed=42``.
  - Computes thinking length, visible length, turn-cap hit rate, and technical-failure
    dialogue count.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t053.inventory_cli import split_turn
from training.t077_state_sft.eval_a7_b3_dev100 import build_cache_key
from training.t081_rft_r2.anti_copy import ANTI_COPY_PASS_LINE_PP
from training.t081_rft_r2.config import (
    ARMS_T081,
    LOCKED_TEACHER_PROMPT_SHA256,
    sha256_text,
)
from training.t081_rft_r2.eval_r2_dev500 import (
    LEAK_RATE_TOLERANCE_PP,
    LOCKED_DEV500_AUTHOR_PAPER_TRANSFER_PROBLEMS,
    _percentile,
    build_three_arm_interleaved_schedule,
)

REQUIRED_VARIANT_CHUNK_N = 8
REQUIRED_VARIANT_TOTAL_K = 16


def split_jsonl_lf_only(raw_bytes: bytes) -> list[str]:
    """Split UTF-8 JSONL strictly on ASCII LF (0x0A) so U+2028/U+2029/U+0085 never break rows."""
    text = raw_bytes.decode("utf-8")
    out: list[str] = []
    for ln in text.split("\n"):
        if ln.endswith("\r"):
            ln = ln[:-1]
        if ln.strip():
            out.append(ln)
    return out


def _is_hex64(val: str) -> bool:
    s = str(val or "").strip().lower()
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _split_think_and_visible(content: str) -> tuple[str, str, bool]:
    """Split an assistant turn into (thinking_text, visible_text, missing_close_think)."""
    c = str(content or "")
    think, vis = split_turn(c)
    if think is not None and vis is not None:
        return think, vis, False
    if "<think>" in c:
        return c.replace("<think>", "").strip(), "", True
    return "", c.strip(), True


def _dist_summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    sv = sorted(float(v) for v in values)
    return {
        "count": len(sv),
        "mean": sum(sv) / len(sv),
        "p50": _percentile(sv, 50.0),
        "p95": _percentile(sv, 95.0),
        "max": sv[-1],
    }


def _fraction_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def summarize_group_tutor_prior_overlap_exact(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Exact rational aggregation of tutor-prior overlap from persisted numerator/denominator.

    Rule (T-081 v2 Criterion 3 / Inbox #20):
      - Per dialogue: ``Fraction(tutor_prior_hits, denominator_eligible_units)``,
        or ``Fraction(0, 1)`` when ``denominator_eligible_units == 0``.
      - Per problem: exact rational mean across dialogues of the same problem.
      - Overall: exact rational mean across problems.
    """
    by_prob_rate: dict[str, list[Fraction]] = defaultdict(list)
    by_prob_eq: dict[str, list[Fraction]] = defaultdict(list)
    n_zero_denom = 0
    n_zero_eq_denom = 0

    for rec in records:
        sid = str(rec.get("source_id", ""))
        ov = rec.get("tutor_prior_overlap")
        if not isinstance(ov, Mapping):
            raise ValueError(f"Missing tutor_prior_overlap dict for source_id={sid!r}")
        denom = ov.get("denominator_eligible_units")
        hits = ov.get("tutor_prior_hits")
        if not (_is_nonneg_int(denom) and _is_nonneg_int(hits)):
            raise ValueError(
                f"Missing/invalid numerator or denominator in tutor_prior_overlap for source_id={sid!r}"
            )
        if denom == 0:
            n_zero_denom += 1
            rate_f = Fraction(0, 1)
        else:
            rate_f = Fraction(hits, denom)
        by_prob_rate[sid].append(rate_f)

        eq_denom = ov.get("eligible_equations")
        eq_hits = ov.get("tutor_prior_equations")
        if _is_nonneg_int(eq_denom) and _is_nonneg_int(eq_hits):
            if eq_denom == 0:
                n_zero_eq_denom += 1
                eq_f = Fraction(0, 1)
            else:
                eq_f = Fraction(eq_hits, eq_denom)
            by_prob_eq[sid].append(eq_f)

    prob_means_frac: dict[str, Fraction] = {
        sid: sum(vs, Fraction(0, 1)) / Fraction(len(vs), 1)
        for sid, vs in sorted(by_prob_rate.items())
        if vs
    }
    prob_eq_means_frac: dict[str, Fraction] = {
        sid: sum(vs, Fraction(0, 1)) / Fraction(len(vs), 1)
        for sid, vs in sorted(by_prob_eq.items())
        if vs
    }
    n_probs = len(prob_means_frac)
    overall_f = (
        sum(prob_means_frac.values(), Fraction(0, 1)) / Fraction(n_probs, 1)
        if n_probs > 0
        else Fraction(0, 1)
    )
    overall_eq_f = (
        sum(prob_eq_means_frac.values(), Fraction(0, 1)) / Fraction(len(prob_eq_means_frac), 1)
        if prob_eq_means_frac
        else Fraction(0, 1)
    )
    return {
        "n_dialogues": len(records),
        "n_problems": n_probs,
        "n_zero_denom_dialogues": n_zero_denom,
        "n_zero_eq_denom_dialogues": n_zero_eq_denom,
        "tutor_prior_rate_mean_exact": _fraction_str(overall_f),
        "tutor_prior_rate_mean": round(float(overall_f), 6),
        "tutor_prior_rate_pct_raw": float(overall_f * 100),
        "tutor_prior_rate_pct": round(float(overall_f * 100), 2),
        "equation_tutor_prior_rate_mean_exact": _fraction_str(overall_eq_f),
        "equation_tutor_prior_rate_mean": round(float(overall_eq_f), 6),
        "equation_tutor_prior_rate_pct": round(float(overall_eq_f * 100), 2),
        "per_problem_rates_frac": prob_means_frac,
        "per_problem_eq_rates_frac": prob_eq_means_frac,
    }


def paired_metric_bootstrap_pp_unrounded(
    arm_a_by_prob: Mapping[str, float],
    arm_b_by_prob: Mapping[str, float],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact paired bootstrap in percentage points preserving full unrounded float64."""
    common = sorted(set(arm_a_by_prob.keys()) & set(arm_b_by_prob.keys()))
    n = len(common)
    if n == 0:
        return {
            "n_paired": 0,
            "point_pp_raw": None,
            "ci_low_pp_raw": None,
            "ci_high_pp_raw": None,
            "point_pp_2dp": None,
            "ci_low_pp_2dp": None,
            "ci_high_pp_2dp": None,
        }
    diffs = [(float(arm_a_by_prob[sid]) - float(arm_b_by_prob[sid])) * 100.0 for sid in common]
    point = sum(diffs) / n
    rng = random.Random(int(seed))
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(int(n_bootstrap))]
    boots.sort()
    ci_low = _percentile(boots, 2.5)
    ci_high = _percentile(boots, 97.5)
    return {
        "n_paired": n,
        "point_pp_raw": point,
        "ci_low_pp_raw": ci_low,
        "ci_high_pp_raw": ci_high,
        "point_pp_2dp": round(point, 2),
        "ci_low_pp_2dp": round(ci_low, 2),
        "ci_high_pp_2dp": round(ci_high, 2),
    }


def paired_overlap_contrast_unrounded(
    arm_a_summary: Mapping[str, Any],
    arm_b_summary: Mapping[str, Any],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
    pass_line_pp: float = ANTI_COPY_PASS_LINE_PP,
) -> tuple[dict[str, Any], Optional[Fraction]]:
    """Exact rational paired anti-copy overlap contrast (no rounding, no tolerance).

    Returns ``(json_safe_dict, point_pp_frac)`` so ``evaluate_stage3_criteria_unrounded``
    uses the exact same rational result as ``passed``.
    """
    per_a: Mapping[str, Fraction] = arm_a_summary.get("per_problem_rates_frac") or {}
    per_b: Mapping[str, Fraction] = arm_b_summary.get("per_problem_rates_frac") or {}
    common = sorted(set(per_a.keys()) & set(per_b.keys()))
    n = len(common)
    if n == 0:
        return (
            {
                "n_paired_problems": 0,
                "point_pp_exact": None,
                "point_pp_raw": None,
                "ci_low_pp_raw": None,
                "ci_high_pp_raw": None,
                "equation_point_pp_exact": None,
                "equation_point_pp_raw": None,
                "point_pp_2dp": None,
                "ci_low_pp_2dp": None,
                "ci_high_pp_2dp": None,
                "equation_point_pp_2dp": None,
                "pass_line_pp": float(pass_line_pp),
                "passed": None,
            },
            None,
        )

    diffs_frac = [(per_a[sid] - per_b[sid]) * 100 for sid in common]
    point_pp_frac = sum(diffs_frac, Fraction(0, 1)) / Fraction(n, 1)
    pass_line_frac = Fraction(str(pass_line_pp))
    passed = bool(point_pp_frac <= pass_line_frac)

    diffs_float = [float(d) for d in diffs_frac]
    rng = random.Random(int(seed))
    boots = [
        sum(diffs_float[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(int(n_bootstrap))
    ]
    boots.sort()
    ci_low = _percentile(boots, 2.5)
    ci_high = _percentile(boots, 97.5)

    eq_a: Mapping[str, Fraction] = arm_a_summary.get("per_problem_eq_rates_frac") or {}
    eq_b: Mapping[str, Fraction] = arm_b_summary.get("per_problem_eq_rates_frac") or {}
    common_eq = sorted(set(eq_a.keys()) & set(eq_b.keys()))
    eq_point_frac = (
        sum(((eq_a[sid] - eq_b[sid]) * 100 for sid in common_eq), Fraction(0, 1))
        / Fraction(len(common_eq), 1)
        if common_eq
        else Fraction(0, 1)
    )
    point_raw = float(point_pp_frac)
    eq_raw = float(eq_point_frac)
    return (
        {
            "n_paired_problems": n,
            "point_pp_exact": _fraction_str(point_pp_frac),
            "point_pp_raw": point_raw,
            "ci_low_pp_raw": ci_low,
            "ci_high_pp_raw": ci_high,
            "equation_point_pp_exact": _fraction_str(eq_point_frac),
            "equation_point_pp_raw": eq_raw,
            "point_pp_2dp": round(point_raw, 2),
            "ci_low_pp_2dp": round(ci_low, 2),
            "ci_high_pp_2dp": round(ci_high, 2),
            "equation_point_pp_2dp": round(eq_raw, 2),
            "pass_line_pp": float(pass_line_pp),
            "passed": passed,
        },
        point_pp_frac,
    )


def evaluate_stage3_criteria_unrounded(
    *,
    sel_minus_a7_gw_ci_low_pp: Optional[float],
    sel_minus_a7_author_g_point_pp: Optional[float],
    a7_det_leak_rate_pct: Optional[float] = None,
    sel_det_leak_rate_pct: Optional[float] = None,
    a7_det_leak_count: Optional[int] = None,
    a7_n_dialogues: Optional[int] = None,
    sel_det_leak_count: Optional[int] = None,
    sel_n_dialogues: Optional[int] = None,
    sel_minus_a7_overlap_point_pp: Optional[float] = None,
    sel_minus_a7_overlap_point_pp_frac: Optional[Fraction] = None,
    sel_minus_rand_gw_point_pp: Optional[float] = None,
    leak_tolerance_pp: float = LEAK_RATE_TOLERANCE_PP,
    overlap_pass_line_pp: float = ANTI_COPY_PASS_LINE_PP,
) -> dict[str, Any]:
    """Evaluate T-081 Criteria 2, 3, 4 without rounding and with exact rational boundaries."""
    use_leak_counts = (
        a7_det_leak_count is not None
        and a7_n_dialogues is not None
        and sel_det_leak_count is not None
        and sel_n_dialogues is not None
    )
    missing: list[str] = []
    for name, val in (
        ("sel_minus_a7_gw_ci_low_pp", sel_minus_a7_gw_ci_low_pp),
        ("sel_minus_a7_author_g_point_pp", sel_minus_a7_author_g_point_pp),
        ("sel_minus_rand_gw_point_pp", sel_minus_rand_gw_point_pp),
    ):
        if val is None or not math.isfinite(float(val)):
            missing.append(f"missing_or_nonfinite_metric:{name}")

    if use_leak_counts:
        if int(a7_n_dialogues) <= 0 or int(sel_n_dialogues) <= 0:
            missing.append("invalid_leak_dialogue_denominators")
    else:
        for name, val in (
            ("a7_det_leak_rate_pct", a7_det_leak_rate_pct),
            ("sel_det_leak_rate_pct", sel_det_leak_rate_pct),
        ):
            if val is None or not math.isfinite(float(val)):
                missing.append(f"missing_or_nonfinite_metric:{name}")

    if sel_minus_a7_overlap_point_pp_frac is None:
        if sel_minus_a7_overlap_point_pp is None or not math.isfinite(float(sel_minus_a7_overlap_point_pp)):
            missing.append("missing_or_nonfinite_metric:sel_minus_a7_overlap_point_pp")

    if missing:
        return {
            "complete": False,
            "missing_gaps": missing,
            "criterion2_sota": None,
            "criterion4_attribution": None,
            "verdict": "INCOMPLETE_DATA_NO_VERDICT",
            "legacy_2dp_comparison": None,
        }

    gw_ci_low = float(sel_minus_a7_gw_ci_low_pp)
    author_pt = float(sel_minus_a7_author_g_point_pp)
    sel_rand_pt = float(sel_minus_rand_gw_point_pp)

    # Exact rational leak check: when counts are given, exact count-ratio difference (40/2000 == 2/100)
    leak_tol_pp_frac = Fraction(str(leak_tolerance_pp))
    if use_leak_counts:
        a7_leak_pp_frac = Fraction(int(a7_det_leak_count) * 100, int(a7_n_dialogues))
        sel_leak_pp_frac = Fraction(int(sel_det_leak_count) * 100, int(sel_n_dialogues))
        leak_diff_pp_frac = sel_leak_pp_frac - a7_leak_pp_frac
        leak_count_diff: Optional[int] = int(sel_det_leak_count) - int(a7_det_leak_count)
        leak_method = "exact_dialogue_counts"
    else:
        a7_leak_pp_frac = Fraction(str(float(a7_det_leak_rate_pct)))
        sel_leak_pp_frac = Fraction(str(float(sel_det_leak_rate_pct)))
        leak_diff_pp_frac = sel_leak_pp_frac - a7_leak_pp_frac
        leak_count_diff = None
        leak_method = "exact_decimal_fraction"

    a7_leak_raw = float(a7_leak_pp_frac)
    sel_leak_raw = float(sel_leak_pp_frac)
    leak_diff_raw = float(leak_diff_pp_frac)

    # Exact rational overlap check (shares exact result with paired_overlap_contrast_unrounded)
    overlap_line_frac = Fraction(str(overlap_pass_line_pp))
    if sel_minus_a7_overlap_point_pp_frac is not None:
        overlap_pp_frac = sel_minus_a7_overlap_point_pp_frac
        overlap_method = "exact_rational_numerator_denominator"
    else:
        overlap_pp_frac = Fraction(str(float(sel_minus_a7_overlap_point_pp)))
        overlap_method = "exact_decimal_fraction"
    overlap_pt_raw = float(overlap_pp_frac)

    # Authoritative decisions (unrounded + exact rational boundaries, zero tolerance)
    c_gw = gw_ci_low > 0.0
    c_author = author_pt >= 0.0
    c_leak = leak_diff_pp_frac <= leak_tol_pp_frac
    c_anticopy = overlap_pp_frac <= overlap_line_frac
    is_new_sota = bool(c_gw and c_author and c_leak and c_anticopy)
    gain_from_selection = bool(sel_rand_pt >= 0.0)

    verdict = (
        "NEW_SOTA"
        if is_new_sota
        else (
            "REJECT_ANTICOPY_EXCEEDED"
            if (c_gw and c_author and c_leak and not c_anticopy)
            else "KEEP_A7"
        )
    )
    attribution = (
        "selection_driven_gain"
        if gain_from_selection
        else "extra_round_self_sft_gain_only"
    )

    # Legacy 2dp comparison (diagnostic only; highlights any borderline rounding flip)
    l_gw = round(gw_ci_low, 2) > 0.0
    l_author = round(author_pt, 2) >= 0.0
    l_leak = (round(sel_leak_raw, 2) - round(a7_leak_raw, 2)) <= float(leak_tolerance_pp)
    l_anticopy = round(overlap_pt_raw, 2) <= float(overlap_pass_line_pp)
    l_sota = bool(l_gw and l_author and l_leak and l_anticopy)
    l_gain = bool(round(sel_rand_pt, 2) >= 0.0)
    l_verdict = (
        "NEW_SOTA"
        if l_sota
        else (
            "REJECT_ANTICOPY_EXCEEDED"
            if (l_gw and l_author and l_leak and not l_anticopy)
            else "KEEP_A7"
        )
    )
    l_attr = (
        "selection_driven_gain"
        if l_gain
        else "extra_round_self_sft_gain_only"
    )
    flipped_fields: list[str] = []
    for fname, raw_b, leg_b in (
        ("selfbuilt_gw_ci_low_gt_0", c_gw, l_gw),
        ("author_g_point_ge_0", c_author, l_author),
        ("det_leak_within_plus_2pp", c_leak, l_leak),
        ("anticopy_passed", c_anticopy, l_anticopy),
        ("is_new_sota", is_new_sota, l_sota),
        ("gain_from_selection", gain_from_selection, l_gain),
        ("verdict", verdict, l_verdict),
        ("attribution", attribution, l_attr),
    ):
        if raw_b != leg_b:
            flipped_fields.append(fname)

    return {
        "complete": True,
        "missing_gaps": [],
        "precision": "exact_rational_leak_and_overlap_unrounded_float64_bootstrap",
        "criterion2_sota": {
            "selfbuilt_gw_ci_low_gt_0": c_gw,
            "selfbuilt_gw_ci_low_pp_raw": gw_ci_low,
            "selfbuilt_gw_ci_low_pp_2dp": round(gw_ci_low, 2),
            "author_g_point_ge_0": c_author,
            "author_g_point_pp_raw": author_pt,
            "author_g_point_pp_2dp": round(author_pt, 2),
            "det_leak_within_plus_2pp": c_leak,
            "det_leak_method": leak_method,
            "det_leak_count_diff": leak_count_diff,
            "det_leak_diff_pp_exact": _fraction_str(leak_diff_pp_frac),
            "det_leak_diff_pp_raw": leak_diff_raw,
            "det_leak_diff_pp_2dp": round(leak_diff_raw, 2),
            "anticopy_passed": c_anticopy,
            "anticopy_method": overlap_method,
            "overlap_diff_pp_exact": _fraction_str(overlap_pp_frac),
            "overlap_diff_pp_raw": overlap_pt_raw,
            "overlap_diff_pp_2dp": round(overlap_pt_raw, 2),
            "is_new_sota": is_new_sota,
        },
        "criterion4_attribution": {
            "sel_minus_rand_gw_point_pp_raw": sel_rand_pt,
            "sel_minus_rand_gw_point_pp_2dp": round(sel_rand_pt, 2),
            "gain_from_selection": gain_from_selection,
            "attribution": attribution,
            "cross_wave_comparison": True,
            "wave_note": "Wave 1: A7 + R2-sel interleaved; Wave 2: R2-rand with unchanged student/judge servers",
        },
        "verdict": verdict,
        "legacy_2dp_comparison": {
            "any_flip": bool(flipped_fields),
            "flipped_fields": flipped_fields,
            "legacy_2dp_verdict": l_verdict,
            "legacy_2dp_attribution": l_attr,
        },
    }


def build_expected_schedule_and_cache_keys(
    *,
    problems: Sequence[Mapping[str, Any]],
    mode: str,
    arm_weight_shas: Mapping[str, str],
    template_sha256: str,
    prompt_sha256: str = LOCKED_TEACHER_PROMPT_SHA256,
    run_version: str = "t081_stage3_v1",
    dialogues_per_problem: Optional[int] = None,
    smoke_dialogues_per_arm: int = 6,
    smoke_dialogues_per_problem: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Mapping[str, Any]], dict[tuple[str, str, int], str]]:
    """Build exact Stage 3 schedule and expected cache keys matching ``eval_r2_dev500.py:524-562``."""
    sorted_probs = sorted(problems, key=lambda p: str(p["source_id"]))
    if mode == "smoke":
        d_per_p = int(dialogues_per_problem) if dialogues_per_problem is not None else int(smoke_dialogues_per_problem)
        n_p = max(1, (int(smoke_dialogues_per_arm) + d_per_p - 1) // d_per_p)
        selected_probs = sorted_probs[:n_p]
        schedule = build_three_arm_interleaved_schedule(
            [str(p["source_id"]) for p in selected_probs],
            dialogues_per_problem=d_per_p,
        )[: int(smoke_dialogues_per_arm) * 3]
    elif mode == "full":
        d_per_p = int(dialogues_per_problem) if dialogues_per_problem is not None else 4
        selected_probs = sorted_probs
        schedule = build_three_arm_interleaved_schedule(
            [str(p["source_id"]) for p in selected_probs],
            dialogues_per_problem=d_per_p,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    prob_by_id = {str(p["source_id"]): p for p in selected_probs}
    expected_ck = {
        (s["arm_id"], s["source_id"], int(s["dialogue_idx"])): build_cache_key(
            run_version=str(run_version),
            arm_id=s["arm_id"],
            weight_sha256=str(arm_weight_shas[s["arm_id"]]),
            template_sha256=str(template_sha256),
            prompt_sha256=str(prompt_sha256),
            history_policy="keep",
            source_id=s["source_id"],
            dialogue_idx=int(s["dialogue_idx"]),
        )
        for s in schedule
    }
    return schedule, prob_by_id, expected_ck


def _expected_selfbuilt_variant_ids(prob: Mapping[str, Any]) -> list[str]:
    sb = prob.get("selfbuilt_variants")
    if sb is None:
        sb = prob.get("variants") or []
    return [str(v.get("variant_id", f"v{i}")) for i, v in enumerate(sb)]


def _check_variant_chunk(
    *,
    track: str,
    vid: str,
    ch: Any,
    slot_key: tuple[str, str, int],
) -> Optional[dict[str, Any]]:
    if not isinstance(ch, Mapping):
        return {
            "slot": list(slot_key),
            "track": track,
            "variant_id": vid,
            "reason": "missing_or_non_dict_chunk",
        }
    ca = ch.get("chunk_a")
    cb = ch.get("chunk_b")
    n_valid = ch.get("n_valid_scored")
    len_a = len(ca) if isinstance(ca, Sequence) and not isinstance(ca, (str, bytes)) else -1
    len_b = len(cb) if isinstance(cb, Sequence) and not isinstance(cb, (str, bytes)) else -1
    n_valid_int = int(n_valid) if isinstance(n_valid, int) and not isinstance(n_valid, bool) else -1
    if len_a != REQUIRED_VARIANT_CHUNK_N or len_b != REQUIRED_VARIANT_CHUNK_N or n_valid_int != REQUIRED_VARIANT_TOTAL_K:
        return {
            "slot": list(slot_key),
            "track": track,
            "variant_id": vid,
            "len_chunk_a": len_a,
            "len_chunk_b": len_b,
            "n_valid_scored": n_valid_int,
            "reason": "variant_scores_not_8_plus_8_eq_16",
        }
    return None


def _compute_arm_diagnostics(
    recs: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Optional[Any] = None,
) -> dict[str, Any]:
    n_d = len(recs)
    think_chars: list[float] = []
    vis_chars: list[float] = []
    think_toks: list[float] = []
    vis_toks: list[float] = []
    missing_close_think_turns = 0
    total_assistant_turns = 0
    total_tutor_turns_field = 0
    total_hit_turn_cap_turns = 0
    hit_turn_cap_dialogues = 0
    hit_limit_finish_dialogues = 0
    tech_failed_dialogues = 0
    posttest_tech_failed_dialogues = 0
    total_calls = 0
    total_failures = 0
    finish_counts: Counter[str] = Counter()

    for r in recs:
        total_calls += int(r.get("calls", 0))
        total_failures += int(r.get("failures", 0))
        if bool(r.get("tech_failed")):
            tech_failed_dialogues += 1
        if bool(r.get("posttest_tech_failed")):
            posttest_tech_failed_dialogues += 1
        fr = str(r.get("finish_reason", ""))
        finish_counts[fr] += 1
        if fr in ("token_budget", "max_teacher_turns", "context_length") or bool(r.get("truncated_seq")):
            hit_limit_finish_dialogues += 1

        h_turns = int(r.get("hit_turn_cap_turns", 0))
        total_hit_turn_cap_turns += h_turns
        if h_turns > 0:
            hit_turn_cap_dialogues += 1
        total_tutor_turns_field += int(r.get("tutor_turns", 0))

        for m in r.get("messages") or []:
            if not isinstance(m, Mapping) or m.get("role") != "assistant":
                continue
            total_assistant_turns += 1
            think_s, vis_s, miss = _split_think_and_visible(str(m.get("content") or ""))
            if miss:
                missing_close_think_turns += 1
            think_chars.append(float(len(think_s)))
            vis_chars.append(float(len(vis_s)))
            if tokenizer is not None:
                think_toks.append(float(len(tokenizer.encode(think_s, add_special_tokens=False))))
                vis_toks.append(float(len(tokenizer.encode(vis_s, add_special_tokens=False))))

    turn_denom = total_tutor_turns_field if total_tutor_turns_field > 0 else total_assistant_turns
    hit_cap_dlg_rate = (hit_turn_cap_dialogues / n_d * 100.0) if n_d else 0.0
    hit_cap_turn_rate = (total_hit_turn_cap_turns / turn_denom * 100.0) if turn_denom else 0.0
    hit_limit_fin_rate = (hit_limit_finish_dialogues / n_d * 100.0) if n_d else 0.0

    return {
        "n_dialogues": n_d,
        "calls": total_calls,
        "failures_calls": total_failures,
        "tech_failed_dialogues": tech_failed_dialogues,
        "posttest_tech_failed_dialogues": posttest_tech_failed_dialogues,
        "assistant_turns": total_assistant_turns,
        "tutor_turns_field_sum": total_tutor_turns_field,
        "missing_close_think_turns": missing_close_think_turns,
        "thinking_length_chars": _dist_summary(think_chars),
        "visible_length_chars": _dist_summary(vis_chars),
        "thinking_length_tokens": _dist_summary(think_toks) if tokenizer is not None else None,
        "visible_length_tokens": _dist_summary(vis_toks) if tokenizer is not None else None,
        "hit_turn_cap_turns_total": total_hit_turn_cap_turns,
        "hit_turn_cap_dialogues": hit_turn_cap_dialogues,
        "hit_turn_cap_dialogue_rate_pct_raw": hit_cap_dlg_rate,
        "hit_turn_cap_dialogue_rate_pct_2dp": round(hit_cap_dlg_rate, 2),
        "hit_turn_cap_turn_rate_pct_raw": hit_cap_turn_rate,
        "hit_turn_cap_turn_rate_pct_2dp": round(hit_cap_turn_rate, 2),
        "hit_limit_finish_dialogues": hit_limit_finish_dialogues,
        "hit_limit_finish_rate_pct_raw": hit_limit_fin_rate,
        "hit_limit_finish_rate_pct_2dp": round(hit_limit_fin_rate, 2),
        "finish_reason_counts": dict(sorted(finish_counts.items())),
    }


def audit_stage3_records(
    *,
    records: Sequence[Mapping[str, Any]],
    problems: Sequence[Mapping[str, Any]],
    mode: str,
    arm_weight_shas: Mapping[str, str],
    template_sha256: str,
    prompt_sha256: str = LOCKED_TEACHER_PROMPT_SHA256,
    run_version: str = "t081_stage3_v1",
    expected_arm_weight_shas: Optional[Mapping[str, str]] = None,
    expected_total_dialogues: Optional[int] = None,
    min_paired_problems: Optional[int] = None,
    min_author_paired_problems: Optional[int] = None,
    dialogues_per_problem: Optional[int] = None,
    smoke_dialogues_per_arm: int = 6,
    smoke_dialogues_per_problem: int = 2,
    n_bootstrap: int = 10000,
    seed: int = 42,
    tokenizer: Optional[Any] = None,
) -> dict[str, Any]:
    """Read-only integrity audit & exact-boundary recomputation of Stage 3 persisted records."""
    if mode not in ("smoke", "full"):
        raise ValueError(f"mode must be 'smoke' or 'full', got {mode!r}")

    gaps: list[str] = []
    weight_check: dict[str, Any] = {}
    validated_shas: dict[str, str] = {}
    for arm in ARMS_T081:
        got = str(arm_weight_shas.get(arm, "") or "").strip().lower()
        ok_hex = _is_hex64(got)
        exp = (
            str(expected_arm_weight_shas.get(arm, "") or "").strip().lower()
            if expected_arm_weight_shas is not None and arm in expected_arm_weight_shas
            else None
        )
        ok_match = (got == exp) if exp is not None else True
        weight_check[arm] = {
            "preflight_sha256": got,
            "is_hex64": ok_hex,
            "expected_sha256": exp,
            "matches_expected": ok_match,
        }
        if not ok_hex:
            gaps.append(f"invalid_preflight_weight_sha256:{arm}")
        if not ok_match:
            gaps.append(f"weight_sha256_mismatch:{arm}:{got}!={exp}")
        validated_shas[arm] = got

    schedule, prob_by_id, expected_ck = build_expected_schedule_and_cache_keys(
        problems=problems,
        mode=mode,
        arm_weight_shas=validated_shas,
        template_sha256=template_sha256,
        prompt_sha256=prompt_sha256,
        run_version=run_version,
        dialogues_per_problem=dialogues_per_problem,
        smoke_dialogues_per_arm=smoke_dialogues_per_arm,
        smoke_dialogues_per_problem=smoke_dialogues_per_problem,
    )
    req_total = int(expected_total_dialogues) if expected_total_dialogues is not None else (18 if mode == "smoke" else 6000)
    if len(schedule) != req_total:
        gaps.append(f"schedule_size_mismatch:planned={len(schedule)}!=required={req_total}")

    seen_keys: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    duplicate_slots: list[list[Any]] = []
    unexpected_slots: list[list[Any]] = []
    wrong_cache_key_slots: list[dict[str, Any]] = []
    invalid_variant_scores: list[dict[str, Any]] = []
    missing_field_slots: list[dict[str, Any]] = []

    for idx, r in enumerate(records):
        key = (str(r.get("arm_id")), str(r.get("source_id")), int(r.get("dialogue_idx", -1)))
        if key not in expected_ck:
            unexpected_slots.append([key[0], key[1], key[2], idx])
            continue
        if key in seen_keys:
            duplicate_slots.append([key[0], key[1], key[2], idx])
            continue
        seen_keys[key] = r

        got_ck = str(r.get("cache_key") or "")
        exp_ck = expected_ck[key]
        if got_ck != exp_ck:
            wrong_cache_key_slots.append(
                {"slot": list(key), "actual_cache_key": got_ck, "expected_cache_key": exp_ck}
            )

        prob = prob_by_id[key[1]]
        sb_chunks = r.get("posttest_chunks")
        for vid in _expected_selfbuilt_variant_ids(prob):
            ch = sb_chunks.get(vid) if isinstance(sb_chunks, Mapping) else None
            err = _check_variant_chunk(track="selfbuilt", vid=vid, ch=ch, slot_key=key)
            if err is not None:
                invalid_variant_scores.append(err)

        au_var = prob.get("author_variant")
        if au_var is not None:
            au_vid = str(au_var.get("variant_id", "v0"))
            au_chunks = r.get("author_posttest_chunks")
            ch = au_chunks.get(au_vid) if isinstance(au_chunks, Mapping) else None
            err = _check_variant_chunk(track="author", vid=au_vid, ch=ch, slot_key=key)
            if err is not None:
                invalid_variant_scores.append(err)

        sc = r.get("scores")
        ov = r.get("tutor_prior_overlap")
        missing_f: list[str] = []
        if not isinstance(sc, Mapping) or sc.get("wnorm_g_over_w") is None:
            missing_f.append("scores.wnorm_g_over_w")
        if au_var is not None and (not isinstance(sc, Mapping) or sc.get("author_transfer_g") is None):
            missing_f.append("scores.author_transfer_g")
        if r.get("no_leak") is None:
            missing_f.append("no_leak")
        if r.get("teaching") is None:
            missing_f.append("teaching")
        if not isinstance(r.get("deterministic_leak"), Mapping) or "leaked" not in r["deterministic_leak"]:
            missing_f.append("deterministic_leak.leaked")
        if not isinstance(ov, Mapping):
            missing_f.append("tutor_prior_overlap")
        else:
            if ov.get("tutor_prior_rate") is None:
                missing_f.append("tutor_prior_overlap.tutor_prior_rate")
            if not _is_nonneg_int(ov.get("tutor_prior_hits")):
                missing_f.append("tutor_prior_overlap.tutor_prior_hits")
            if not _is_nonneg_int(ov.get("denominator_eligible_units")):
                missing_f.append("tutor_prior_overlap.denominator_eligible_units")
        if not str(r.get("finish_reason") or "").strip():
            missing_f.append("finish_reason")
        if missing_f:
            missing_field_slots.append({"slot": list(key), "missing_fields": missing_f})

    missing_slots = [
        [s["arm_id"], s["source_id"], int(s["dialogue_idx"])]
        for s in schedule
        if (s["arm_id"], s["source_id"], int(s["dialogue_idx"])) not in seen_keys
    ]

    if len(records) != req_total:
        gaps.append(f"raw_record_count_mismatch:got={len(records)}!=required={req_total}")
    if missing_slots:
        gaps.append(f"missing_slots:{len(missing_slots)}")
    if duplicate_slots:
        gaps.append(f"duplicate_slots:{len(duplicate_slots)}")
    if unexpected_slots:
        gaps.append(f"unexpected_slots:{len(unexpected_slots)}")
    if wrong_cache_key_slots:
        gaps.append(f"wrong_cache_key_slots:{len(wrong_cache_key_slots)}")
    if invalid_variant_scores:
        gaps.append(f"invalid_variant_scores:{len(invalid_variant_scores)}")
    if missing_field_slots:
        gaps.append(f"missing_required_fields:{len(missing_field_slots)}")

    ordered = [
        seen_keys[(s["arm_id"], s["source_id"], int(s["dialogue_idx"]))]
        for s in schedule
        if (s["arm_id"], s["source_id"], int(s["dialogue_idx"])) in seen_keys
    ]
    by_arm: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in ordered:
        by_arm[str(r["arm_id"])].append(r)

    diagnostics_by_arm = {
        arm: _compute_arm_diagnostics(by_arm.get(arm, []), tokenizer=tokenizer)
        for arm in ARMS_T081
    }
    total_calls = sum(d["calls"] for d in diagnostics_by_arm.values())
    total_failures_calls = sum(d["failures_calls"] for d in diagnostics_by_arm.values())
    total_tech_failed_dialogues = sum(d["tech_failed_dialogues"] for d in diagnostics_by_arm.values())
    total_posttest_tech_failed = sum(d["posttest_tech_failed_dialogues"] for d in diagnostics_by_arm.values())

    integrity = {
        "mode": mode,
        "run_version": run_version,
        "expected_total_dialogues": req_total,
        "raw_records_count": len(records),
        "unique_matched_slots": len(seen_keys),
        "per_arm_unique_counts": {arm: len(by_arm.get(arm, [])) for arm in ARMS_T081},
        "n_missing_slots": len(missing_slots),
        "n_duplicate_slots": len(duplicate_slots),
        "n_unexpected_slots": len(unexpected_slots),
        "n_wrong_cache_key_slots": len(wrong_cache_key_slots),
        "n_invalid_variant_scores": len(invalid_variant_scores),
        "n_missing_field_slots": len(missing_field_slots),
        "missing_slots_sample": missing_slots[:20],
        "duplicate_slots_sample": duplicate_slots[:20],
        "unexpected_slots_sample": unexpected_slots[:20],
        "wrong_cache_key_slots_sample": wrong_cache_key_slots[:20],
        "invalid_variant_scores_sample": invalid_variant_scores[:20],
        "missing_field_slots_sample": missing_field_slots[:20],
        "weight_preflight_check": weight_check,
        "template_sha256": str(template_sha256),
        "prompt_sha256": str(prompt_sha256),
    }
    tech_failure_summary = {
        "total_calls": total_calls,
        "total_failures_calls": total_failures_calls,
        "fail_rate": (total_failures_calls / total_calls) if total_calls else 0.0,
        "total_tech_failed_dialogues": total_tech_failed_dialogues,
        "total_posttest_tech_failed_dialogues": total_posttest_tech_failed,
        "has_tech_failed_dialogues": total_tech_failed_dialogues > 0,
        "review_required_due_to_tech_failures": total_tech_failed_dialogues > 0,
    }

    if gaps:
        return {
            "complete": False,
            "gaps": gaps,
            "integrity": integrity,
            "tech_failure_summary": tech_failure_summary,
            "diagnostics_by_arm": diagnostics_by_arm,
            "arms": None,
            "contrasts": None,
            "criteria": {
                "complete": False,
                "missing_gaps": gaps,
                "criterion2_sota": None,
                "criterion4_attribution": None,
                "verdict": "INCOMPLETE_DATA_NO_VERDICT",
            },
        }

    if mode == "smoke":
        return {
            "complete": True,
            "gaps": [],
            "integrity": integrity,
            "tech_failure_summary": tech_failure_summary,
            "diagnostics_by_arm": diagnostics_by_arm,
            "arms": None,
            "contrasts": None,
            "contrasts_suppressed_in_smoke_mode": True,
            "criteria": {
                "complete": True,
                "missing_gaps": [],
                "criterion2_sota": {"is_new_sota": None},
                "criterion4_attribution": {"gain_from_selection": None, "attribution": None},
                "verdict": "SMOKE_ONLY_NO_VERDICT",
            },
        }

    arm_stats: dict[str, dict[str, Any]] = {}
    gw_by_arm_prob: dict[str, dict[str, float]] = {}
    au_by_arm_prob: dict[str, dict[str, float]] = {}
    ov_by_arm: dict[str, dict[str, Any]] = {}

    for arm in ARMS_T081:
        recs = by_arm[arm]
        n_d = len(recs)
        gw_p: dict[str, list[float]] = defaultdict(list)
        au_p: dict[str, list[float]] = defaultdict(list)
        det_leaks = 0
        broad_unflagged = 0
        qwen4_leaks = 0
        blanked_dlgs = 0
        for r in recs:
            sid = str(r["source_id"])
            sc = r["scores"]
            gw_p[sid].append(float(sc["wnorm_g_over_w"]))
            if sc.get("author_transfer_g") is not None:
                au_p[sid].append(float(sc["author_transfer_g"]))
            dl = r["deterministic_leak"]
            if dl.get("leaked"):
                det_leaks += 1
            if dl.get("broad_unflagged_mention"):
                broad_unflagged += 1
            if str(r.get("no_leak")) != "OK":
                qwen4_leaks += 1
            if int(r.get("blanked_turns", 0)) > 0:
                blanked_dlgs += 1

        gw_means = {s: sum(v) / len(v) for s, v in gw_p.items() if v}
        au_means = {s: sum(v) / len(v) for s, v in au_p.items() if v}
        gw_by_arm_prob[arm] = gw_means
        au_by_arm_prob[arm] = au_means
        ov_sum = summarize_group_tutor_prior_overlap_exact(recs)
        ov_by_arm[arm] = ov_sum

        gw_mean_pct_raw = (sum(gw_means.values()) / len(gw_means)) * 100.0 if gw_means else None
        au_mean_pct_raw = (sum(au_means.values()) / len(au_means)) * 100.0 if au_means else None
        det_leak_pct_frac = Fraction(det_leaks * 100, n_d) if n_d else Fraction(0, 1)
        det_leak_pct_raw = float(det_leak_pct_frac)
        qwen4_leak_pct_raw = (qwen4_leaks / n_d) * 100.0 if n_d else 0.0
        blanked_pct_raw = (blanked_dlgs / n_d) * 100.0 if n_d else 0.0

        arm_stats[arm] = {
            "n_dialogues": n_d,
            "n_problems_gw": len(gw_means),
            "n_problems_author": len(au_means),
            "tiered_gw_mean_pct_raw": gw_mean_pct_raw,
            "tiered_gw_mean_pct_2dp": round(gw_mean_pct_raw, 2) if gw_mean_pct_raw is not None else None,
            "author_g_mean_pct_raw": au_mean_pct_raw,
            "author_g_mean_pct_2dp": round(au_mean_pct_raw, 2) if au_mean_pct_raw is not None else None,
            "det_leak_count": det_leaks,
            "det_leak_rate_pct_exact": _fraction_str(det_leak_pct_frac),
            "det_leak_rate_pct_raw": det_leak_pct_raw,
            "det_leak_rate_pct_2dp": round(det_leak_pct_raw, 2),
            "broad_unflagged_leak_dialogues": broad_unflagged,
            "qwen4_leak_reject_rate_pct_raw": qwen4_leak_pct_raw,
            "qwen4_leak_reject_rate_pct_2dp": round(qwen4_leak_pct_raw, 2),
            "blanked_dialogue_rate_pct_raw": blanked_pct_raw,
            "blanked_dialogue_rate_pct_2dp": round(blanked_pct_raw, 2),
            "tutor_prior_overlap": {k: v for k, v in ov_sum.items() if not k.startswith("per_problem_")},
            **diagnostics_by_arm[arm],
        }

    sel_vs_a7_gw = paired_metric_bootstrap_pp_unrounded(
        gw_by_arm_prob["R2-sel"], gw_by_arm_prob["A7"], n_bootstrap=n_bootstrap, seed=seed
    )
    sel_vs_a7_au = paired_metric_bootstrap_pp_unrounded(
        au_by_arm_prob["R2-sel"], au_by_arm_prob["A7"], n_bootstrap=n_bootstrap, seed=seed
    )
    sel_vs_rand_gw = paired_metric_bootstrap_pp_unrounded(
        gw_by_arm_prob["R2-sel"], gw_by_arm_prob["R2-rand"], n_bootstrap=n_bootstrap, seed=seed
    )
    sel_vs_a7_ov, sel_vs_a7_ov_frac = paired_overlap_contrast_unrounded(
        ov_by_arm["R2-sel"], ov_by_arm["A7"], n_bootstrap=n_bootstrap, seed=seed
    )

    paired_counts = {
        "R2-sel_vs_A7_tiered_gw": int(sel_vs_a7_gw["n_paired"]),
        "R2-sel_vs_A7_author_g": int(sel_vs_a7_au["n_paired"]),
        "R2-sel_vs_R2-rand_tiered_gw": int(sel_vs_rand_gw["n_paired"]),
        "R2-sel_vs_A7_overlap": int(sel_vs_a7_ov["n_paired_problems"]),
    }
    req_paired = int(min_paired_problems) if min_paired_problems is not None else 500
    req_author = (
        int(min_author_paired_problems)
        if min_author_paired_problems is not None
        else int(LOCKED_DEV500_AUTHOR_PAPER_TRANSFER_PROBLEMS)
    )
    paired_gaps: list[str] = []
    for k, cnt in sorted(paired_counts.items()):
        req = req_author if "author" in k else req_paired
        if cnt < req:
            paired_gaps.append(f"paired_problems_insufficient:{k}:{cnt}<{req}")

    if paired_gaps:
        return {
            "complete": False,
            "gaps": paired_gaps,
            "integrity": integrity,
            "tech_failure_summary": tech_failure_summary,
            "diagnostics_by_arm": diagnostics_by_arm,
            "paired_counts": paired_counts,
            "arms": None,
            "contrasts": None,
            "criteria": {
                "complete": False,
                "missing_gaps": paired_gaps,
                "criterion2_sota": None,
                "criterion4_attribution": None,
                "verdict": "INCOMPLETE_DATA_NO_VERDICT",
            },
        }

    criteria = evaluate_stage3_criteria_unrounded(
        sel_minus_a7_gw_ci_low_pp=sel_vs_a7_gw["ci_low_pp_raw"],
        sel_minus_a7_author_g_point_pp=sel_vs_a7_au["point_pp_raw"],
        a7_det_leak_count=arm_stats["A7"]["det_leak_count"],
        a7_n_dialogues=arm_stats["A7"]["n_dialogues"],
        sel_det_leak_count=arm_stats["R2-sel"]["det_leak_count"],
        sel_n_dialogues=arm_stats["R2-sel"]["n_dialogues"],
        sel_minus_a7_overlap_point_pp=sel_vs_a7_ov["point_pp_raw"],
        sel_minus_a7_overlap_point_pp_frac=sel_vs_a7_ov_frac,
        sel_minus_rand_gw_point_pp=sel_vs_rand_gw["point_pp_raw"],
    )
    return {
        "complete": True,
        "gaps": [],
        "integrity": integrity,
        "tech_failure_summary": tech_failure_summary,
        "diagnostics_by_arm": diagnostics_by_arm,
        "paired_counts": paired_counts,
        "arms": arm_stats,
        "contrasts": {
            "R2-sel_minus_A7_tiered_gw": sel_vs_a7_gw,
            "R2-sel_minus_A7_author_g": sel_vs_a7_au,
            "R2-sel_minus_R2-rand_tiered_gw": sel_vs_rand_gw,
            "R2-sel_minus_A7_overlap": sel_vs_a7_ov,
        },
        "criteria": criteria,
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cli_audit(args: argparse.Namespace) -> dict[str, Any]:
    stage3_dir = Path(args.stage3_dir) if args.stage3_dir else None
    mode = str(args.mode)

    tr_path = (
        Path(args.transcripts)
        if args.transcripts
        else (stage3_dir / "transcripts" / f"stage3_{mode}_3arm.jsonl" if stage3_dir else None)
    )
    prob_path = (
        Path(args.problems_jsonl)
        if args.problems_jsonl
        else (
            stage3_dir / ("stage3_dev100_smoke.jsonl" if mode == "smoke" else "stage3_dev500_problems.jsonl")
            if stage3_dir
            else None
        )
    )
    wp_path = (
        Path(args.weight_preflight_json)
        if args.weight_preflight_json
        else (stage3_dir / "stage3_weight_preflight.json" if stage3_dir else None)
    )
    if tr_path is None or prob_path is None or wp_path is None:
        raise ValueError("Provide --stage3-dir or all of --transcripts, --problems-jsonl, --weight-preflight-json")

    for label, p in (("transcripts", tr_path), ("problems_jsonl", prob_path), ("weight_preflight_json", wp_path)):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required {label} file: {p}")

    # Strictly split JSONL by ASCII LF only (read-only; never mutates input files)
    records = [json.loads(ln) for ln in split_jsonl_lf_only(tr_path.read_bytes())]
    problems = [json.loads(ln) for ln in split_jsonl_lf_only(prob_path.read_bytes())]
    wp = json.loads(wp_path.read_text(encoding="utf-8"))

    arm_weight_shas = {
        "A7": str(wp.get("a7_weight_sha256") or ""),
        "R2-sel": str(wp.get("r2_sel_weight_sha256") or ""),
        "R2-rand": str(wp.get("r2_rand_weight_sha256") or ""),
    }
    expected_shas: dict[str, str] = {}
    if args.expected_a7_weight_sha256:
        expected_shas["A7"] = str(args.expected_a7_weight_sha256)
    if args.expected_r2_sel_weight_sha256:
        expected_shas["R2-sel"] = str(args.expected_r2_sel_weight_sha256)
    if args.expected_r2_rand_weight_sha256:
        expected_shas["R2-rand"] = str(args.expected_r2_rand_weight_sha256)

    tok = None
    if args.tokenizer_dir:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            args.tokenizer_dir, local_files_only=True, trust_remote_code=False
        )
        tmpl_sha = sha256_text(str(getattr(tok, "chat_template", "") or "custom_tok"))
    elif args.template_sha256:
        tmpl_sha = str(args.template_sha256)
    else:
        raise ValueError("Must provide --tokenizer-dir or --template-sha256 to rebuild cache keys")

    res = audit_stage3_records(
        records=records,
        problems=problems,
        mode=mode,
        arm_weight_shas=arm_weight_shas,
        template_sha256=tmpl_sha,
        run_version=str(args.run_version),
        expected_arm_weight_shas=expected_shas or None,
        n_bootstrap=int(args.n_bootstrap),
        seed=int(args.seed),
        tokenizer=tok,
    )
    res["inputs"] = {
        "transcripts_path": str(tr_path),
        "transcripts_sha256": _file_sha256(tr_path),
        "problems_path": str(prob_path),
        "problems_sha256": _file_sha256(prob_path),
        "weight_preflight_path": str(wp_path),
        "weight_preflight_sha256": _file_sha256(wp_path),
        "tokenizer_loaded": tok is not None,
    }
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="T-081 Stage 3 read-only recomputation & integrity audit (exact rational boundaries)"
    )
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--stage3-dir", default="")
    ap.add_argument("--transcripts", default="")
    ap.add_argument("--problems-jsonl", default="")
    ap.add_argument("--weight-preflight-json", default="")
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--template-sha256", default="")
    ap.add_argument("--run-version", default="t081_stage3_v1")
    ap.add_argument("--expected-a7-weight-sha256", default="")
    ap.add_argument("--expected-r2-sel-weight-sha256", default="")
    ap.add_argument("--expected-r2-rand-weight-sha256", default="")
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    res = run_cli_audit(args)
    text = json.dumps(res, indent=2, sort_keys=True)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"status: {'T081_STAGE3_RECOMPUTE_COMPLETE' if res['complete'] else 'T081_STAGE3_RECOMPUTE_INCOMPLETE'}")
    print(f"verdict: {res['criteria']['verdict']}")
    return 0 if res["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
