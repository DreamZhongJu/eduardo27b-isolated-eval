"""Unit tests for T-081 Inbox #19 Track B: read-only unrounded recomputation & Dev-500 single-launch guard.

Covers all 7 mandatory Inbox #19 B.3 scenarios plus wave coupling and packaging invariants:
  1. Borderline rounding flip cases (Criteria 2a, 2b, 2c, 3, 4 — both direct & end-to-end from records).
  2. Missing dialogue slot -> reports gaps ONLY, no verdict.
  3. Duplicate dialogue slot -> reports gaps ONLY, no verdict.
  4. Variant with < 16 valid scores (or non-8+8 chunks) -> reports gaps ONLY, no verdict.
  5. Wrong cache key -> caught by both read-only recomputation and Wave 1->Wave 2 guard.
  6. Existing launch marker (including broken symlink & second acquire) -> blocks with rc=2.
  7. Existing formal artifact (dir or file) -> blocks with rc=2 without deleting/overwriting.
"""
from __future__ import annotations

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
    ov_by_arm: dict[str, float] | None = None,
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
    ov_map = ov_by_arm or {"A7": 0.10, "R2-sel": 0.11, "R2-rand": 0.10}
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
                    "tutor_prior_rate": float(ov_map[arm]),
                    "equation_tutor_prior_rate": float(ov_map[arm]),
                    "zero_denom": False,
                    "zero_eq_denom": False,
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
    # Construct 10 problems x 4 dialogues x 3 arms = 120 dialogues:
    # R2-sel overlap - A7 overlap = +0.05004 (i.e. +5.004 pp) -> unrounded FAIL (>5.0), legacy 2dp PASS (5.00<=5.0).
    # R2-sel G/W - R2-rand G/W = -0.00004 (i.e. -0.004 pp) -> unrounded FAIL (<0.0), legacy 2dp PASS (0.00>=0.0).
    probs = _make_problems(10, n_author=8)
    recs = _make_records(
        probs,
        dialogues_per_problem=4,
        gw_by_arm={"A7": 0.20, "R2-sel": 0.25, "R2-rand": 0.25004},
        au_by_arm={"A7": 0.15, "R2-sel": 0.18, "R2-rand": 0.16},
        ov_by_arm={"A7": 0.10, "R2-sel": 0.15004, "R2-rand": 0.10},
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
    assert res["criteria"]["criterion4_attribution"]["gain_from_selection"] is False
    assert res["criteria"]["criterion4_attribution"]["attribution"] == "extra_round_self_sft_gain_only"
    assert res["criteria"]["legacy_2dp_comparison"]["any_flip"] is True
    assert res["criteria"]["legacy_2dp_comparison"]["legacy_2dp_verdict"] == "NEW_SOTA"
    assert res["criteria"]["legacy_2dp_comparison"]["legacy_2dp_attribution"] == "selection_driven_gain"

    # Cross-check against legacy summarize_stage3_records on the same records (using rounded numbers)
    legacy = summarize_stage3_records(recs, mode="full", min_author_paired_problems=8, n_bootstrap=200, seed=42)
    assert legacy["contrasts"]["R2-sel_minus_A7_overlap"]["point_pp"] == 5.0
    assert legacy["contrasts"]["R2-sel_minus_R2-rand_tiered_gw"]["point_pp"] == -0.0

    # Verify newly added diagnostics
    assert res["diagnostics_by_arm"]["R2-sel"]["thinking_length_chars"]["count"] == 80
    assert res["diagnostics_by_arm"]["R2-sel"]["visible_length_chars"]["count"] == 80
    assert res["diagnostics_by_arm"]["R2-sel"]["hit_turn_cap_dialogues"] == 1
    assert res["diagnostics_by_arm"]["R2-sel"]["hit_turn_cap_dialogue_rate_pct_raw"] == pytest.approx(2.5)
    assert res["diagnostics_by_arm"]["R2-rand"]["tech_failed_dialogues"] == 1
    assert res["tech_failure_summary"]["total_tech_failed_dialogues"] == 1
    assert res["tech_failure_summary"]["review_required_due_to_tech_failures"] is True


# ---------------------------------------------------------------------------
# 2, 3, 4, 5. Missing slot, duplicate slot, <16 variant scores, wrong cache key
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
    # Tamper 1 self-built variant to have only 15 valid scores
    first_vid = next(iter(recs[0]["posttest_chunks"].keys()))
    recs[0]["posttest_chunks"][first_vid]["n_valid_scored"] = 15
    # Also tamper 1 author variant to have chunk_b length 7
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
    recs[4]["cache_key"] = "0" * 64  # wrong provenance key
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
    probs = _make_problems(5, n_author=3)  # smoke selects first 3 sorted source_ids -> 18 slots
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
# 6 & 7. Single-launch guard: existing marker, existing formal artifact, Wave 1->2 gate
# ---------------------------------------------------------------------------
def test_launch_guard_blocks_existing_marker_and_broken_symlink(tmp_path: Path):
    work = tmp_path / "t081_work"
    # First acquire succeeds and atomically creates marker
    r1 = acquire_full_launch_guard(work_root=work)
    assert r1["ok"] is True
    assert Path(r1["marker_path"]).is_file()

    # Second acquire (re-paste!) MUST fail with EXISTING_LAUNCH_MARKER
    r2 = acquire_full_launch_guard(work_root=work)
    assert r2["ok"] is False
    assert r2["reason"] == "EXISTING_LAUNCH_MARKER"

    # Also test broken symlink at marker path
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
    # Must NOT delete or overwrite existing formal artifact
    assert paths["transcripts"].read_text(encoding="utf-8") == sentinel

    # CLI exit code must be 2
    rc = guard_main(["--work-root", str(work), "acquire"])
    assert rc == 2


def test_launch_guard_same_batch_wave1_to_wave2_and_fault_rejection(tmp_path: Path):
    work = tmp_path / "t081_work"
    paths = resolve_fixed_full_paths(work)
    probs = _make_problems(4, n_author=3)

    # Acquire & bind batch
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

    # Write Wave 1 (A7, R2-sel)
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

    paths["transcripts"].write_text(
        "\n".join(json.dumps(r) for r in (w1_recs + w2_recs)) + "\n", encoding="utf-8"
    )
    fin = finalize_batch_after_wave2(work_root=work, batch_id=bid)
    assert fin["ok"] is True
    assert fin["reason"] == "COMPLETED_VERIFIED"
    assert fin["total_records_count"] == 24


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
