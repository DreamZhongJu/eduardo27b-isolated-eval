"""Unit tests for T-081 Inbox #19 Track B & #20 v2:
read-only exact-boundary recomputation & Dev-500 single-launch guard.

Covers all mandatory Inbox #19 B.3 + Inbox #20 Item 2 scenarios:
  1. Borderline rounding flip cases (Criteria 2a, 2b, 2c, 3, 4 — direct & end-to-end).
  2. Exact deterministic leak boundary (39 / 40 / 41 out of 2,000 + full 1,961-pair sweep).
  3. Exact tutor-prior overlap rational boundary (below / exact +5 pp with float-sensitive
     fractions & denom=0 / above +5 pp), verifying ``passed == anticopy_passed``.
  4. Missing dialogue slot -> reports gaps ONLY, no verdict.
  5. Duplicate dialogue slot -> reports gaps ONLY, no verdict.
  6. Variant with < 16 valid scores (or non-8+8 chunks) -> reports gaps ONLY, no verdict.
  7. Wrong cache key -> caught by both read-only recomputation and Wave 1->Wave 2 guard.
  8. Existing launch marker (including broken symlink & second acquire) -> blocks with rc=2.
  9. Existing formal artifact (dir or file) -> blocks with rc=2 without deleting/overwriting.
 10. Special line separators U+2028, U+2029, U+0085: LF-only read, backup + equivalent JSON
     escape + v10 splitlines verification + atomic replace + marker hashes; and mismatch abort.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile

import pytest

from training.t077_state_sft.eval_a7_b3_dev100 import build_cache_key
from training.t081_rft_r2.build_t081_stage3_prep_addon import ADDON_FILES, build_addon_zip
from training.t081_rft_r2.config import ARMS_T081, LOCKED_TEACHER_PROMPT_SHA256
from training.t081_rft_r2.eval_r2_dev500 import (
    build_three_arm_interleaved_schedule,
    summarize_stage3_records,
)
from training.t081_rft_r2.stage3_launch_guard import (
    acquire_full_launch_guard,
    bind_batch_spec,
    finalize_batch_after_wave2,
    main as guard_main,
    resolve_fixed_full_paths,
    verify_wave1_before_wave2,
)
from training.t081_rft_r2.stage3_recompute_audit import (
    audit_stage3_records,
    evaluate_stage3_criteria_unrounded,
    main as recompute_main,
    split_jsonl_lf_only,
)

SHA_A7 = "a" * 64
SHA_SEL = "b" * 64
SHA_RAND = "c" * 64
TMPL_SHA = "d" * 64
WEIGHT_SHAS = {"A7": SHA_A7, "R2-sel": SHA_SEL, "R2-rand": SHA_RAND}


def _make_problems(n_problems: int, n_author: int) -> list[dict]:
    probs = []
    for i in range(n_problems):
        sid = f"p_{i:04d}"
        p = {
            "source_id": sid,
            "problem": f"Solve {i} + 1.",
            "answer": str(i + 1),
            "selfbuilt_variants": [
                {"variant_id": f"{sid}_sb0", "p_pre": 0.25},
                {"variant_id": f"{sid}_sb1", "p_pre": 0.50},
            ],
            "author_variant": (
                {"variant_id": f"{sid}_au0", "p_pre": 0.25} if i < n_author else None
            ),
        }
        probs.append(p)
    return probs


def _make_valid_chunk(n_valid: int = 16, chunk_a_len: int = 8, chunk_b_len: int = 8) -> dict:
    return {
        "chunk_a": [1] * chunk_a_len,
        "chunk_b": [0] * chunk_b_len,
        "p_pre": 0.25,
        "post_rate": 0.5,
        "delta_transfer": 0.25,
        "n_valid_scored": n_valid,
    }


def _make_records(
    problems: list[dict],
    *,
    dialogues_per_problem: int,
    gw_by_arm: dict[str, float] | None = None,
    au_by_arm: dict[str, float] | None = None,
    ov_frac_by_arm: dict[str, tuple[int, int]] | None = None,
    ov_by_slot_fn=None,
    leak_counts_by_arm: dict[str, int] | None = None,
    run_version: str = "t081_stage3_v1",
    weight_shas: dict[str, str] = WEIGHT_SHAS,
    template_sha: str = TMPL_SHA,
    arms_subset: tuple[str, ...] = ARMS_T081,
    hit_cap_arms: set[str] | None = None,
    tech_fail_first_of_arm: set[str] | None = None,
) -> list[dict]:
    gw_map = gw_by_arm or {"A7": 0.20, "R2-sel": 0.25, "R2-rand": 0.22}
    au_map = au_by_arm or {"A7": 0.15, "R2-sel": 0.18, "R2-rand": 0.16}
    ov_frac_map = ov_frac_by_arm or {"A7": (10, 100), "R2-sel": (11, 100), "R2-rand": (10, 100)}
    leak_map = leak_counts_by_arm or {"A7": 0, "R2-sel": 0, "R2-rand": 0}
    hit_cap_arms = hit_cap_arms or set()
    tech_fail_first_of_arm = tech_fail_first_of_arm or set()

    prob_by_id = {p["source_id"]: p for p in problems}
    sched = build_three_arm_interleaved_schedule(
        [p["source_id"] for p in sorted(problems, key=lambda x: x["source_id"])],
        dialogues_per_problem=dialogues_per_problem,
    )
    arm_seen_idx: dict[str, int] = {a: 0 for a in ARMS_T081}
    records: list[dict] = []
    for s in sched:
        arm = s["arm_id"]
        if arm not in arms_subset:
            continue
        idx_in_arm = arm_seen_idx[arm]
        arm_seen_idx[arm] += 1
        sid = s["source_id"]
        d_idx = int(s["dialogue_idx"])
        prob = prob_by_id[sid]
        ck = build_cache_key(
            run_version=run_version,
            arm_id=arm,
            weight_sha256=weight_shas[arm],
            template_sha256=template_sha,
            prompt_sha256=LOCKED_TEACHER_PROMPT_SHA256,
            history_policy="keep",
            source_id=sid,
            dialogue_idx=d_idx,
        )
        sb_chunks = {v["variant_id"]: _make_valid_chunk() for v in prob["selfbuilt_variants"]}
        au_var = prob.get("author_variant")
        au_chunks = {au_var["variant_id"]: _make_valid_chunk()} if au_var is not None else None
        is_leaked = idx_in_arm < int(leak_map.get(arm, 0))
        is_tech_fail = (arm in tech_fail_first_of_arm) and (idx_in_arm == 0)
        hit_turns = 1 if (arm in hit_cap_arms and idx_in_arm == 0) else 0
        if ov_by_slot_fn is not None:
            ov_hits, ov_denom = ov_by_slot_fn(arm, sid, d_idx)
        else:
            ov_hits, ov_denom = ov_frac_map[arm]
        ov_rate = (ov_hits / ov_denom) if ov_denom > 0 else 0.0
        records.append(
            {
                "arm_id": arm,
                "source_id": sid,
                "dialogue_idx": d_idx,
                "cache_key": ck,
                "problem": prob["problem"],
                "answer": prob["answer"],
                "ever_solved": True,
                "worked_boxed_correct": True,
                "blanked_turns": 0,
                "eoc_used": True,
                "tutor_turns": 2,
                "student_turns": 2,
                "hit_turn_cap_turns": hit_turns,
                "truncated_seq": False,
                "finish_reason": "end_of_conversation",
                "mean_post_rate": 0.5,
                "mean_delta_transfer": 0.25,
                "posttest_chunks": sb_chunks,
                "author_posttest_chunks": au_chunks,
                "no_leak": "OK",
                "teaching": "OK",
                "deterministic_leak": {"leaked": is_leaked, "broad_unflagged_mention": False},
                "tutor_prior_overlap": {
                    "tutor_prior_hits": int(ov_hits),
                    "denominator_eligible_units": int(ov_denom),
                    "tutor_prior_rate": float(ov_rate),
                    "zero_denom": int(ov_denom) == 0,
                    "tutor_prior_equations": int(ov_hits),
                    "eligible_equations": int(ov_denom),
                    "equation_tutor_prior_rate": float(ov_rate),
                    "zero_eq_denom": int(ov_denom) == 0,
                },
                "scores": {
                    "wnorm_g_over_w": float(gw_map[arm]),
                    "author_transfer_g": float(au_map[arm]) if au_var is not None else None,
                },
                "calls": 40,
                "failures": 1 if is_tech_fail else 0,
                "posttest_tech_failed": False,
                "tech_failed": is_tech_fail,
                "messages": [
                    {"role": "user", "content": "Help me."},
                    {"role": "assistant", "content": "<think>Step one reasoning.</think>Try adding 1."},
                    {"role": "user", "content": "Got it."},
                    {"role": "assistant", "content": "<think>Verify result.</think>Good job!"},
                ],
            }
        )
    return records


# ---------------------------------------------------------------------------
# 1. Borderline rounding flip cases (Criteria 2, 3, 4)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "case_name,kwargs,expected_raw_verdict,expected_raw_attr,expected_leg_verdict,expected_leg_attr,expected_flipped",
    [
        (
            "criterion2a_gw_ci_low_positive_0p004_rounds_to_0p00",
            dict(
                sel_minus_a7_gw_ci_low_pp=0.004,
                sel_minus_a7_author_g_point_pp=0.5,
                a7_det_leak_rate_pct=1.0,
                sel_det_leak_rate_pct=1.0,
                sel_minus_a7_overlap_point_pp=1.0,
                sel_minus_rand_gw_point_pp=0.5,
            ),
            "NEW_SOTA",
            "selection_driven_gain",
            "KEEP_A7",
            "selection_driven_gain",
            "selfbuilt_gw_ci_low_gt_0",
        ),
        (
            "criterion2b_author_g_neg_0p004_rounds_to_0p00",
            dict(
                sel_minus_a7_gw_ci_low_pp=1.5,
                sel_minus_a7_author_g_point_pp=-0.004,
                a7_det_leak_rate_pct=1.0,
                sel_det_leak_rate_pct=1.0,
                sel_minus_a7_overlap_point_pp=1.0,
                sel_minus_rand_gw_point_pp=0.5,
            ),
            "KEEP_A7",
            "selection_driven_gain",
            "NEW_SOTA",
            "selection_driven_gain",
            "author_g_point_ge_0",
        ),
        (
            "criterion2c_det_leak_diff_2p004_rounds_to_2p00",
            dict(
                sel_minus_a7_gw_ci_low_pp=1.5,
                sel_minus_a7_author_g_point_pp=0.5,
                a7_det_leak_rate_pct=0.0,
                sel_det_leak_rate_pct=2.004,
                sel_minus_a7_overlap_point_pp=1.0,
                sel_minus_rand_gw_point_pp=0.5,
            ),
            "KEEP_A7",
            "selection_driven_gain",
            "NEW_SOTA",
            "selection_driven_gain",
            "det_leak_within_plus_2pp",
        ),
        (
            "criterion3_overlap_5p004_rounds_to_5p00",
            dict(
                sel_minus_a7_gw_ci_low_pp=1.5,
                sel_minus_a7_author_g_point_pp=0.5,
                a7_det_leak_rate_pct=1.0,
                sel_det_leak_rate_pct=1.0,
                sel_minus_a7_overlap_point_pp=5.004,
                sel_minus_rand_gw_point_pp=0.5,
            ),
            "REJECT_ANTICOPY_EXCEEDED",
            "selection_driven_gain",
            "NEW_SOTA",
            "selection_driven_gain",
            "anticopy_passed",
        ),
        (
            "criterion4_sel_minus_rand_neg_0p004_rounds_to_0p00",
            dict(
                sel_minus_a7_gw_ci_low_pp=1.5,
                sel_minus_a7_author_g_point_pp=0.5,
                a7_det_leak_rate_pct=1.0,
                sel_det_leak_rate_pct=1.0,
                sel_minus_a7_overlap_point_pp=1.0,
                sel_minus_rand_gw_point_pp=-0.004,
            ),
            "NEW_SOTA",
            "extra_round_self_sft_gain_only",
            "NEW_SOTA",
            "selection_driven_gain",
            "gain_from_selection",
        ),
    ],
)
def test_borderline_rounding_flip_direct(
    case_name,
    kwargs,
    expected_raw_verdict,
    expected_raw_attr,
    expected_leg_verdict,
    expected_leg_attr,
    expected_flipped,
):
    res = evaluate_stage3_criteria_unrounded(**kwargs)
    assert res["complete"] is True
    assert res["verdict"] == expected_raw_verdict, case_name
    assert res["criterion4_attribution"]["attribution"] == expected_raw_attr, case_name
    cmp = res["legacy_2dp_comparison"]
    assert cmp["any_flip"] is True
    assert expected_flipped in cmp["flipped_fields"]
    assert cmp["legacy_2dp_verdict"] == expected_leg_verdict
    assert cmp["legacy_2dp_attribution"] == expected_leg_attr


def test_borderline_rounding_flip_end_to_end_from_records():
    """Verify full pipeline from raw records flips between unrounded recompute and legacy eval_r2_dev500."""
    probs = _make_problems(10, n_author=8)
    recs = _make_records(
        probs,
        dialogues_per_problem=4,
        gw_by_arm={"A7": 0.20, "R2-sel": 0.25, "R2-rand": 0.25004},
        au_by_arm={"A7": 0.15, "R2-sel": 0.18, "R2-rand": 0.16},
        ov_frac_by_arm={"A7": (10000, 100000), "R2-sel": (15004, 100000), "R2-rand": (10000, 100000)},
        hit_cap_arms={"R2-sel"},
        tech_fail_first_of_arm={"R2-rand"},
    )
    res = audit_stage3_records(
        records=recs,
        problems=probs,
        mode="full",
        arm_weight_shas=WEIGHT_SHAS,
        template_sha256=TMPL_SHA,
        expected_arm_weight_shas=WEIGHT_SHAS,
        expected_total_dialogues=120,
        min_paired_problems=10,
        min_author_paired_problems=8,
        dialogues_per_problem=4,
        n_bootstrap=200,
        seed=42,
    )
    assert res["complete"] is True
    assert res["criteria"]["verdict"] == "REJECT_ANTICOPY_EXCEEDED"
    assert res["criteria"]["criterion2_sota"]["anticopy_passed"] is False
    assert res["contrasts"]["R2-sel_minus_A7_overlap"]["passed"] is False
    assert res["criteria"]["criterion4_attribution"]["gain_from_selection"] is False
    assert res["criteria"]["criterion4_attribution"]["attribution"] == "extra_round_self_sft_gain_only"
    assert res["criteria"]["legacy_2dp_comparison"]["any_flip"] is True
    assert res["criteria"]["legacy_2dp_comparison"]["legacy_2dp_verdict"] == "NEW_SOTA"
    assert res["criteria"]["legacy_2dp_comparison"]["legacy_2dp_attribution"] == "selection_driven_gain"

    legacy = summarize_stage3_records(recs, mode="full", min_author_paired_problems=8, n_bootstrap=200, seed=42)
    assert legacy["contrasts"]["R2-sel_minus_A7_overlap"]["point_pp"] == 5.0
    assert legacy["contrasts"]["R2-sel_minus_R2-rand_tiered_gw"]["point_pp"] == -0.0

    assert res["diagnostics_by_arm"]["R2-sel"]["thinking_length_chars"]["count"] == 80
    assert res["diagnostics_by_arm"]["R2-sel"]["visible_length_chars"]["count"] == 80
    assert res["diagnostics_by_arm"]["R2-sel"]["hit_turn_cap_dialogues"] == 1
    assert res["diagnostics_by_arm"]["R2-sel"]["hit_turn_cap_dialogue_rate_pct_raw"] == pytest.approx(2.5)
    assert res["diagnostics_by_arm"]["R2-rand"]["tech_failed_dialogues"] == 1
    assert res["tech_failure_summary"]["total_tech_failed_dialogues"] == 1
    assert res["tech_failure_summary"]["review_required_due_to_tech_failures"] is True


# ---------------------------------------------------------------------------
# 2. Exact deterministic leak boundary (Inbox #20: below, exact +2pp/40, above)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "a7_leaks,sel_leaks,expected_pass,expected_verdict",
    [
        (1, 40, True, "NEW_SOTA"),    # diff = 39 / 2000 = 1.95 pp < 2.0 pp
        (1, 41, True, "NEW_SOTA"),    # diff = 40 / 2000 = 2.00 pp exact (float (41/2000*100 - 1/2000*100) > 2.0!)
        (1, 42, False, "KEEP_A7"),    # diff = 41 / 2000 = 2.05 pp > 2.0 pp
    ],
)
def test_exact_leak_boundary_below_exact_above(a7_leaks, sel_leaks, expected_pass, expected_verdict):
    # Confirm IEEE-754 float subtraction actually fails on (1, 41) out of 2,000!
    if sel_leaks - a7_leaks == 40:
        assert (sel_leaks / 2000.0) * 100.0 - (a7_leaks / 2000.0) * 100.0 > 2.0
    res = evaluate_stage3_criteria_unrounded(
        sel_minus_a7_gw_ci_low_pp=1.5,
        sel_minus_a7_author_g_point_pp=0.5,
        a7_det_leak_count=a7_leaks,
        a7_n_dialogues=2000,
        sel_det_leak_count=sel_leaks,
        sel_n_dialogues=2000,
        sel_minus_a7_overlap_point_pp_frac=Fraction(1, 1),
        sel_minus_rand_gw_point_pp=0.5,
    )
    assert res["criterion2_sota"]["det_leak_within_plus_2pp"] is expected_pass
    assert res["criterion2_sota"]["det_leak_count_diff"] == sel_leaks - a7_leaks
    assert res["criterion2_sota"]["det_leak_method"] == "exact_dialogue_counts"
    assert res["verdict"] == expected_verdict


def test_exact_leak_all_1961_exact_40_pairs_pass_zero_false_rejects():
    """All 1,961 pairs (a7 in 0..1960, sel = a7 + 40) out of 2,000 must pass exact +2pp line."""
    for a7 in range(0, 1961):
        res = evaluate_stage3_criteria_unrounded(
            sel_minus_a7_gw_ci_low_pp=1.0,
            sel_minus_a7_author_g_point_pp=0.1,
            a7_det_leak_count=a7,
            a7_n_dialogues=2000,
            sel_det_leak_count=a7 + 40,
            sel_n_dialogues=2000,
            sel_minus_a7_overlap_point_pp_frac=Fraction(0, 1),
            sel_minus_rand_gw_point_pp=0.1,
        )
        assert res["criterion2_sota"]["det_leak_within_plus_2pp"] is True, f"failed at a7={a7}"
        assert res["criterion2_sota"]["det_leak_diff_pp_exact"] == "2/1"


# ---------------------------------------------------------------------------
# 3. Exact tutor-prior overlap rational boundary (Inbox #20: below, exact +5pp, above)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "case_name,sel_pair,a7_pair,expected_pass,expected_verdict",
    [
        # With 2 dialogues/problem where d_idx=0 has denom=0 (rate=0) and d_idx=1 has (hits, denom):
        # Problem mean is 0.5 * (hits/denom).
        # To get exact +5 pp = 1/20 difference between problem means, we need (sel - a7) on d_idx=1 = 1/10.
        # Test IEEE-754 tricky denominators (7, 70):
        #   a7 d1 = 2/7 (20/70), sel d1 = 27/70 -> diff = 7/70 = 1/10 -> problem mean diff = 1/20 = EXACT +5 pp!
        #   float check: ((27/70)/2 - (2/7)/2)*100 > 5.0 in IEEE-754!
        ("below_5pp", (26, 70), (2, 7), True, "NEW_SOTA"),
        ("exact_5pp_ieee754_trap_with_zero_denom", (27, 70), (2, 7), True, "NEW_SOTA"),
        ("above_5pp", (28, 70), (2, 7), False, "REJECT_ANTICOPY_EXCEEDED"),
    ],
)
def test_exact_overlap_boundary_below_exact_above_with_zero_denom(
    case_name, sel_pair, a7_pair, expected_pass, expected_verdict
):
    if case_name == "exact_5pp_ieee754_trap_with_zero_denom":
        # Verify raw float math actually exceeds 5.0 here!
        assert ((27 / 70.0) / 2.0 - (2 / 7.0) / 2.0) * 100.0 > 5.0

    probs = _make_problems(4, n_author=4)

    def _ov_fn(arm: str, sid: str, d_idx: int) -> tuple[int, int]:
        if d_idx == 0:
            return (0, 0)  # zero denominator dialogue MUST score as 0
        if arm == "R2-sel":
            return sel_pair
        if arm == "A7":
            return a7_pair
        return (1, 7)

    recs = _make_records(
        probs,
        dialogues_per_problem=2,
        gw_by_arm={"A7": 0.20, "R2-sel": 0.30, "R2-rand": 0.25},
        au_by_arm={"A7": 0.15, "R2-sel": 0.20, "R2-rand": 0.16},
        ov_by_slot_fn=_ov_fn,
    )
    res = audit_stage3_records(
        records=recs,
        problems=probs,
        mode="full",
        arm_weight_shas=WEIGHT_SHAS,
        template_sha256=TMPL_SHA,
        expected_arm_weight_shas=WEIGHT_SHAS,
        expected_total_dialogues=24,
        min_paired_problems=4,
        min_author_paired_problems=4,
        dialogues_per_problem=2,
        n_bootstrap=200,
        seed=42,
    )
    assert res["complete"] is True
    ov_contrast = res["contrasts"]["R2-sel_minus_A7_overlap"]
    c3_pass = res["criteria"]["criterion2_sota"]["anticopy_passed"]
    assert ov_contrast["passed"] is expected_pass, case_name
    assert c3_pass is expected_pass, case_name
    assert ov_contrast["passed"] is c3_pass  # exact same result
    assert res["criteria"]["verdict"] == expected_verdict
    assert res["arms"]["R2-sel"]["tutor_prior_overlap"]["n_zero_denom_dialogues"] == 4
    if case_name == "exact_5pp_ieee754_trap_with_zero_denom":
        assert ov_contrast["point_pp_exact"] == "5/1"


# ---------------------------------------------------------------------------
# 4, 5, 6, 7. Missing slot, duplicate slot, <16 variant scores, wrong cache key
# ---------------------------------------------------------------------------
def test_missing_dialogue_reports_gap_only_no_verdict():
    probs = _make_problems(3, n_author=2)
    recs = _make_records(probs, dialogues_per_problem=2)
    assert len(recs) == 18
    res = audit_stage3_records(
        records=recs[:-1],
        problems=probs,
        mode="smoke",
        arm_weight_shas=WEIGHT_SHAS,
        template_sha256=TMPL_SHA,
    )
    assert res["complete"] is False
    assert res["integrity"]["n_missing_slots"] == 1
    assert res["criteria"]["verdict"] == "INCOMPLETE_DATA_NO_VERDICT"
    assert res["criteria"]["criterion2_sota"] is None
    assert res["criteria"]["criterion4_attribution"] is None
    assert res["contrasts"] is None


def test_duplicate_dialogue_reports_gap_only_no_verdict():
    probs = _make_problems(3, n_author=2)
    recs = _make_records(probs, dialogues_per_problem=2)
    recs_dup = recs + [dict(recs[0])]
    res = audit_stage3_records(
        records=recs_dup,
        problems=probs,
        mode="smoke",
        arm_weight_shas=WEIGHT_SHAS,
        template_sha256=TMPL_SHA,
    )
    assert res["complete"] is False
    assert res["integrity"]["n_duplicate_slots"] == 1
    assert res["criteria"]["verdict"] == "INCOMPLETE_DATA_NO_VERDICT"
    assert res["contrasts"] is None


def test_variant_under_16_valid_scores_reports_gap_only_no_verdict():
    probs = _make_problems(3, n_author=2)
    recs = _make_records(probs, dialogues_per_problem=2)
    first_vid = next(iter(recs[0]["posttest_chunks"].keys()))
    recs[0]["posttest_chunks"][first_vid]["n_valid_scored"] = 15
    recs[1]["author_posttest_chunks"][next(iter(recs[1]["author_posttest_chunks"].keys()))]["chunk_b"] = [0] * 7
    res = audit_stage3_records(
        records=recs,
        problems=probs,
        mode="smoke",
        arm_weight_shas=WEIGHT_SHAS,
        template_sha256=TMPL_SHA,
    )
    assert res["complete"] is False
    assert res["integrity"]["n_invalid_variant_scores"] == 2
    assert res["criteria"]["verdict"] == "INCOMPLETE_DATA_NO_VERDICT"
    assert res["contrasts"] is None


def test_wrong_cache_key_reports_gap_only_no_verdict():
    probs = _make_problems(3, n_author=2)
    recs = _make_records(probs, dialogues_per_problem=2)
    recs[4]["cache_key"] = "0" * 64
    res = audit_stage3_records(
        records=recs,
        problems=probs,
        mode="smoke",
        arm_weight_shas=WEIGHT_SHAS,
        template_sha256=TMPL_SHA,
    )
    assert res["complete"] is False
    assert res["integrity"]["n_wrong_cache_key_slots"] == 1
    assert res["criteria"]["verdict"] == "INCOMPLETE_DATA_NO_VERDICT"
    assert res["contrasts"] is None


def test_smoke_18_happy_path_cli(tmp_path: Path):
    probs = _make_problems(5, n_author=3)
    recs = _make_records(probs[:3], dialogues_per_problem=2)
    s3 = tmp_path / "stage3_smoke"
    (s3 / "transcripts").mkdir(parents=True)
    (s3 / "stage3_dev100_smoke.jsonl").write_text(
        "\n".join(json.dumps(p) for p in probs) + "\n", encoding="utf-8"
    )
    (s3 / "transcripts" / "stage3_smoke_3arm.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8"
    )
    (s3 / "stage3_weight_preflight.json").write_text(
        json.dumps(
            {
                "a7_weight_sha256": SHA_A7,
                "r2_sel_weight_sha256": SHA_SEL,
                "r2_rand_weight_sha256": SHA_RAND,
            }
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "audit_out.json"
    rc = recompute_main(
        [
            "--mode",
            "smoke",
            "--stage3-dir",
            str(s3),
            "--template-sha256",
            TMPL_SHA,
            "--expected-a7-weight-sha256",
            SHA_A7,
            "--expected-r2-sel-weight-sha256",
            SHA_SEL,
            "--expected-r2-rand-weight-sha256",
            SHA_RAND,
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["complete"] is True
    assert data["criteria"]["verdict"] == "SMOKE_ONLY_NO_VERDICT"
    assert data["contrasts"] is None
    assert data["contrasts_suppressed_in_smoke_mode"] is True
    assert data["integrity"]["unique_matched_slots"] == 18


# ---------------------------------------------------------------------------
# 8 & 9. Single-launch guard: existing marker, existing formal artifact, Wave 1->2 gate
# ---------------------------------------------------------------------------
def test_launch_guard_blocks_existing_marker_and_broken_symlink(tmp_path: Path):
    work = tmp_path / "t081_work"
    r1 = acquire_full_launch_guard(work_root=work)
    assert r1["ok"] is True
    assert Path(r1["marker_path"]).is_file()

    r2 = acquire_full_launch_guard(work_root=work)
    assert r2["ok"] is False
    assert r2["reason"] == "EXISTING_LAUNCH_MARKER"

    work2 = tmp_path / "t081_work2"
    paths2 = resolve_fixed_full_paths(work2)
    paths2["run_dir"].mkdir(parents=True)
    os.symlink(str(tmp_path / "nonexistent_target"), paths2["marker"])
    r3 = acquire_full_launch_guard(work_root=work2)
    assert r3["ok"] is False
    assert r3["reason"] == "EXISTING_LAUNCH_MARKER"


def test_launch_guard_blocks_existing_formal_artifact(tmp_path: Path):
    work = tmp_path / "t081_work"
    paths = resolve_fixed_full_paths(work)
    paths["transcripts"].parent.mkdir(parents=True)
    sentinel = '{"sentinel": true}\n'
    paths["transcripts"].write_text(sentinel, encoding="utf-8")

    res = acquire_full_launch_guard(work_root=work)
    assert res["ok"] is False
    assert res["reason"] == "EXISTING_FORMAL_ARTIFACT"
    assert not paths["marker"].exists()
    assert paths["transcripts"].read_text(encoding="utf-8") == sentinel

    rc = guard_main(["--work-root", str(work), "acquire"])
    assert rc == 2


def test_launch_guard_same_batch_wave1_to_wave2_and_fault_rejection(tmp_path: Path):
    work = tmp_path / "t081_work"
    paths = resolve_fixed_full_paths(work)
    probs = _make_problems(4, n_author=3)

    acq = acquire_full_launch_guard(work_root=work)
    assert acq["ok"] is True
    bid = acq["batch_id"]
    paths["out_dir"].mkdir(parents=True)
    paths["problems"].write_text("\n".join(json.dumps(p) for p in probs) + "\n", encoding="utf-8")

    b = bind_batch_spec(
        work_root=work,
        batch_id=bid,
        arm_weight_shas=WEIGHT_SHAS,
        problems_jsonl=paths["problems"],
        template_sha256=TMPL_SHA,
        dialogues_per_problem=2,
        expected_arm_weight_shas=WEIGHT_SHAS,
    )
    assert b["ok"] is True

    w1_recs = _make_records(probs, dialogues_per_problem=2, arms_subset=("A7", "R2-sel"))
    paths["transcripts"].parent.mkdir(parents=True, exist_ok=True)

    # Fault A: wrong cache_key -> Wave 2 blocked
    bad_ck_recs = [dict(r) for r in w1_recs]
    bad_ck_recs[0]["cache_key"] = "f" * 64
    paths["transcripts"].write_text("\n".join(json.dumps(r) for r in bad_ck_recs) + "\n", encoding="utf-8")
    chk_ck = verify_wave1_before_wave2(work_root=work, batch_id=bid)
    assert chk_ck["ok"] is False
    assert chk_ck["reason"] == "WRONG_CACHE_KEY"

    # Fault B: duplicate key -> Wave 2 blocked
    dup_recs = list(w1_recs) + [dict(w1_recs[0])]
    paths["transcripts"].write_text("\n".join(json.dumps(r) for r in dup_recs) + "\n", encoding="utf-8")
    chk_dup = verify_wave1_before_wave2(work_root=work, batch_id=bid)
    assert chk_dup["ok"] is False
    assert chk_dup["reason"] == "DUPLICATE_KEY"

    # Fault C: wrong batch_id -> Wave 2 blocked
    paths["transcripts"].write_text("\n".join(json.dumps(r) for r in w1_recs) + "\n", encoding="utf-8")
    chk_bid = verify_wave1_before_wave2(work_root=work, batch_id="other_batch")
    assert chk_bid["ok"] is False
    assert chk_bid["reason"] == "BATCH_ID_MISMATCH"

    # Fault D: pre-existing R2-rand key before Wave 2 -> blocked
    w2_recs = _make_records(probs, dialogues_per_problem=2, arms_subset=("R2-rand",))
    paths["transcripts"].write_text(
        "\n".join(json.dumps(r) for r in (w1_recs + [w2_recs[0]])) + "\n", encoding="utf-8"
    )
    chk_cross = verify_wave1_before_wave2(work_root=work, batch_id=bid)
    assert chk_cross["ok"] is False
    assert chk_cross["reason"] == "UNEXPECTED_OR_CROSS_WAVE_KEY"

    # Happy path: exact Wave 1 -> Wave 2 authorized -> Wave 2 appended -> finalized
    paths["transcripts"].write_text("\n".join(json.dumps(r) for r in w1_recs) + "\n", encoding="utf-8")
    chk_ok = verify_wave1_before_wave2(work_root=work, batch_id=bid)
    assert chk_ok["ok"] is True
    assert chk_ok["reason"] == "WAVE2_AUTHORIZED"
    assert chk_ok["wave1_sanitized"] is False

    paths["transcripts"].write_text(
        "\n".join(json.dumps(r) for r in (w1_recs + w2_recs)) + "\n", encoding="utf-8"
    )
    fin = finalize_batch_after_wave2(work_root=work, batch_id=bid)
    assert fin["ok"] is True
    assert fin["reason"] == "COMPLETED_VERIFIED"
    assert fin["total_records_count"] == 24


# ---------------------------------------------------------------------------
# 10. Special line separators U+2028, U+2029, U+0085 (Inbox #20 Item 2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sep_char,sep_label",
    [
        ("\u2028", "U+2028"),
        ("\u2029", "U+2029"),
        ("\u0085", "U+0085"),
    ],
)
def test_special_line_separator_wave1_sanitize_and_readonly_recompute(
    tmp_path: Path, sep_char: str, sep_label: str
):
    work = tmp_path / "t081_work"
    paths = resolve_fixed_full_paths(work)
    probs = _make_problems(3, n_author=2)

    acq = acquire_full_launch_guard(work_root=work)
    assert acq["ok"] is True
    bid = acq["batch_id"]
    paths["out_dir"].mkdir(parents=True)
    paths["problems"].write_text("\n".join(json.dumps(p) for p in probs) + "\n", encoding="utf-8")

    b = bind_batch_spec(
        work_root=work,
        batch_id=bid,
        arm_weight_shas=WEIGHT_SHAS,
        problems_jsonl=paths["problems"],
        template_sha256=TMPL_SHA,
        dialogues_per_problem=2,
        expected_arm_weight_shas=WEIGHT_SHAS,
    )
    assert b["ok"] is True

    w1_recs = _make_records(probs, dialogues_per_problem=2, arms_subset=("A7", "R2-sel"))
    w2_recs = _make_records(probs, dialogues_per_problem=2, arms_subset=("R2-rand",))
    # Inject literal special line separator via ensure_ascii=False (exact kit v10 write format)
    w1_recs[0]["messages"][1]["content"] = f"<think>Part A{sep_char}Part B</think>Hint{sep_char}Next."
    raw_w1_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in w1_recs) + "\n"
    paths["transcripts"].parent.mkdir(parents=True, exist_ok=True)
    paths["transcripts"].write_text(raw_w1_text, encoding="utf-8")
    orig_bytes = paths["transcripts"].read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    # Confirm kit v10's splitlines() WOULD fail on raw_w1_text before sanitization!
    with pytest.raises(json.JSONDecodeError):
        [json.loads(ln) for ln in paths["transcripts"].read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Confirm recompute script's LF-only reader parses raw file cleanly and read-only!
    raw_parsed = [json.loads(ln) for ln in split_jsonl_lf_only(orig_bytes)]
    assert len(raw_parsed) == len(w1_recs)
    assert raw_parsed == w1_recs

    # Guard verifies Wave 1, backs up original, rewrites via temp + v10 splitlines check, updates marker
    chk = verify_wave1_before_wave2(work_root=work, batch_id=bid)
    assert chk["ok"] is True
    assert chk["reason"] == "WAVE2_AUTHORIZED"
    assert chk["wave1_sanitized"] is True
    assert chk["wave1_special_line_sep_counts"][sep_label] == 2
    assert chk["wave1_original_transcripts_sha256"] == orig_sha
    assert chk["wave1_sanitized_transcripts_sha256"] != orig_sha

    backup_p = Path(chk["wave1_original_backup_path"])
    assert backup_p.is_file()
    assert backup_p.read_bytes() == orig_bytes

    marker_data = json.loads(paths["marker"].read_text(encoding="utf-8"))
    assert marker_data["wave1_sanitized"] is True
    assert marker_data["wave1_original_transcripts_sha256"] == orig_sha
    assert marker_data["wave1_sanitized_transcripts_sha256"] == chk["wave1_sanitized_transcripts_sha256"]

    # Now kit v10's exact splitlines() reads Wave 1 records with 100% parsed equality!
    v10_read_back = [
        json.loads(ln)
        for ln in paths["transcripts"].read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert v10_read_back == w1_recs

    # Even if Wave 2 also writes a literal special separator, finalize + read-only recompute both succeed!
    w2_recs[0]["messages"][1]["content"] = f"<think>W2{sep_char}end</think>Done."
    with paths["transcripts"].open("a", encoding="utf-8") as f:
        for r in w2_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    final_bytes_before_recompute = paths["transcripts"].read_bytes()

    fin = finalize_batch_after_wave2(work_root=work, batch_id=bid)
    assert fin["ok"] is True
    assert fin["total_records_count"] == 18

    # Run read-only recompute CLI on the file containing Wave 2 special separator; must NOT modify file!
    wp_path = paths["out_dir"] / "stage3_weight_preflight.json"
    wp_path.write_text(
        json.dumps(
            {
                "a7_weight_sha256": SHA_A7,
                "r2_sel_weight_sha256": SHA_SEL,
                "r2_rand_weight_sha256": SHA_RAND,
            }
        ),
        encoding="utf-8",
    )
    rc = recompute_main(
        [
            "--mode",
            "smoke",
            "--transcripts",
            str(paths["transcripts"]),
            "--problems-jsonl",
            str(paths["problems"]),
            "--weight-preflight-json",
            str(wp_path),
            "--template-sha256",
            TMPL_SHA,
        ]
    )
    assert rc == 0
    assert paths["transcripts"].read_bytes() == final_bytes_before_recompute


def test_special_line_separator_rewrite_mismatch_aborts_wave2(tmp_path: Path):
    """If post-rewrite v10 verification does not match original parsed records, stop & refuse Wave 2."""
    work = tmp_path / "t081_work"
    paths = resolve_fixed_full_paths(work)
    probs = _make_problems(3, n_author=2)

    acq = acquire_full_launch_guard(work_root=work)
    bid = acq["batch_id"]
    paths["out_dir"].mkdir(parents=True)
    paths["problems"].write_text("\n".join(json.dumps(p) for p in probs) + "\n", encoding="utf-8")
    bind_batch_spec(
        work_root=work,
        batch_id=bid,
        arm_weight_shas=WEIGHT_SHAS,
        problems_jsonl=paths["problems"],
        template_sha256=TMPL_SHA,
        dialogues_per_problem=2,
        expected_arm_weight_shas=WEIGHT_SHAS,
    )

    w1_recs = _make_records(probs, dialogues_per_problem=2, arms_subset=("A7", "R2-sel"))
    w1_recs[0]["messages"][1]["content"] = "<think>A\u2028B</think>Hint."
    paths["transcripts"].parent.mkdir(parents=True, exist_ok=True)
    paths["transcripts"].write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in w1_recs) + "\n", encoding="utf-8"
    )
    orig_bytes = paths["transcripts"].read_bytes()

    # Corrupt transform: replaces \u2028 with space instead of JSON escape -> parsed content differs!
    chk = verify_wave1_before_wave2(
        work_root=work,
        batch_id=bid,
        sanitize_transform_fn=lambda s: s.replace("\u2028", " "),
    )
    assert chk["ok"] is False
    assert chk["reason"] == "SANITIZE_VERIFICATION_FAILED"
    # Original transcripts file MUST remain untouched byte-for-byte
    assert paths["transcripts"].read_bytes() == orig_bytes
    # Marker MUST NOT authorize Wave 2
    marker_data = json.loads(paths["marker"].read_text(encoding="utf-8"))
    assert marker_data["status"] == "WAVE1_STARTING"
    assert marker_data["wave1_verified"] is False


def test_guarded_full_shell_rejects_run_dir_override_and_syntax_ok():
    sh_path = Path(__file__).resolve().parent / "run_stage3_guarded_full.sh"
    assert sh_path.is_file()
    r_syn = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
    assert r_syn.returncode == 0, r_syn.stderr

    r_ovr = subprocess.run(["bash", str(sh_path), "--run-dir", "/tmp/other"], capture_output=True, text=True)
    assert r_ovr.returncode == 2
    assert "override is forbidden" in r_ovr.stderr


def test_addon_zip_disjoint_from_kit_v10(tmp_path: Path):
    here = Path(__file__).resolve().parent
    repo_root = here.parents[1]
    v10 = here / "t081-rft-r2-kit-v10.zip"
    info = build_addon_zip(repo_root=repo_root, out_dir=tmp_path, version="test", v10_zip_path=v10)
    assert info["addon_files"] == len(ADDON_FILES)
    if v10.is_file():
        with zipfile.ZipFile(v10, "r") as z10, zipfile.ZipFile(tmp_path / info["addon_zip"], "r") as za:
            assert set(z10.namelist()).isdisjoint(set(za.namelist()))
