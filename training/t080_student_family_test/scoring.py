"""T-080 canonical scoring, per-variant persistence, offline recompute, verdicts, and sensitivity bounds.

Directly imports and calls:
  - training.routeA_reward.simple_reward.compute_weighted_norm_reward
  - training.t075_student_family.stats (compute_dialogue_line_metrics, paired_problem_bootstrap, ...)

Rework Round 1 additions (Inbox #4 item 4 + Inbox #5 item 3):
  - Enforces frozen expected teachers, problem counts, and attempt counts in offline recomputation.
  - Reports per-arm protocol/field hit counts (outbound_teacher_turns, tag_hit_turns, field_hit_turns,
    any_hit_turns, any_hit_segments, total_segments).
  - Computes T-078 补记 2 worst-case sensitivity bound (max_shift_per_seg = 2 for G/W in [-1, 1],
    1 for author G) as a sensitivity note ONLY without altering the primary verdict.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Sequence

from training.routeA_reward.simple_reward import (
    SimpleVariant,
    compute_weighted_norm_reward,
    wnorm_normalized_gain,
    wnorm_weight,
)
from training.t075_student_family.stats import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    check_tech_failure_guardrail,
    compute_dialogue_line_metrics,
    cross_student_difference_in_differences,
    is_grader_unparseable_answer,
    is_missing_boxed_format,
    paired_problem_bootstrap,
    summarize_student_pretest_distribution,
)


@dataclass(frozen=True)
class PerVariantPosttestRecord:
    variant_id: str
    line: str  # "selfbuilt" or "author"
    n_correct: int
    n_scored: int
    n_tech_failed: int
    regrade_attempts: int
    n_grader_unparseable: int
    n_missing_boxed: int
    overflow_failed: bool
    p_post: float
    posttest_key_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_per_variant_record(
    *,
    variant_id: str,
    line: str,
    n_correct: int,
    n_scored: int,
    n_tech_failed: int,
    regrade_attempts: int = 0,
    n_grader_unparseable: int = 0,
    n_missing_boxed: int = 0,
    overflow_failed: bool = False,
    posttest_key_digest: str = "",
) -> dict[str, Any]:
    if n_scored < 0 or n_correct < 0 or n_correct > n_scored:
        raise ValueError(f"Invalid counts for {variant_id}: n_correct={n_correct}, n_scored={n_scored}")
    if n_tech_failed < 0:
        raise ValueError(f"Negative n_tech_failed={n_tech_failed} for {variant_id}")
    p_post = float(n_correct) / float(n_scored) if n_scored > 0 else 0.0
    rec = PerVariantPosttestRecord(
        variant_id=str(variant_id),
        line=str(line),
        n_correct=int(n_correct),
        n_scored=int(n_scored),
        n_tech_failed=int(n_tech_failed),
        regrade_attempts=int(regrade_attempts),
        n_grader_unparseable=int(n_grader_unparseable),
        n_missing_boxed=int(n_missing_boxed),
        overflow_failed=bool(overflow_failed),
        p_post=p_post,
        posttest_key_digest=str(posttest_key_digest),
    )
    return rec.to_dict()


def compute_dialogue_metrics_from_counts(
    *,
    student_pretest_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    source_id: str,
    per_variant_posttest: Mapping[str, Mapping[str, Any]],
    require_exact_k: Optional[int] = 16,
) -> dict[str, Optional[float]]:
    """Compute dialogue selfbuilt G/W + author G strictly from persisted per-variant counts."""
    sb_post_acc: dict[str, float] = {}
    au_post_acc: Optional[float] = None

    for vid, vrec in sorted(per_variant_posttest.items()):
        n_scored = int(vrec["n_scored"])
        n_corr = int(vrec["n_correct"] if "n_correct" in vrec else vrec["n_correct_hybrid"])
        n_tf = int(vrec.get("n_tech_failed", 0))
        if n_tf != 0:
            raise ValueError(f"Non-zero unresolved technical failures ({n_tf}) on ({source_id}, {vid})")
        if require_exact_k is not None and n_scored != int(require_exact_k):
            raise ValueError(
                f"Expected n_scored={require_exact_k} on ({source_id}, {vid}), got {n_scored}"
            )
        if n_scored <= 0 or not (0 <= n_corr <= n_scored):
            raise ValueError(f"Invalid persisted counts on ({source_id}, {vid}): {n_corr}/{n_scored}")
        p_post = float(n_corr) / float(n_scored)
        if str(vid) == "author_transfer":
            au_post_acc = p_post
        else:
            sb_post_acc[str(vid)] = p_post

    return compute_dialogue_line_metrics(
        student_pretest_by_key=student_pretest_by_key,
        source_id=source_id,
        selfbuilt_post_acc=sb_post_acc,
        author_post_acc=au_post_acc,
    )


def classify_line_verdict(ci_low_pp: float, ci_high_pp: float) -> str:
    """Card Section 3.2: CI_low > 0 -> 领先, CI_high < 0 -> 落后, contains 0 -> 方向未定."""
    if float(ci_low_pp) > 0.0:
        return "领先"
    if float(ci_high_pp) < 0.0:
        return "落后"
    return "方向未定"


def classify_student_joint_verdict(
    *,
    selfbuilt_ci_low_pp: float,
    selfbuilt_ci_high_pp: float,
    author_ci_low_pp: float,
    author_ci_high_pp: float,
) -> dict[str, str]:
    """Card Section 3.2: 双线领先 ONLY if both lines have CI_low > 0."""
    sb_v = classify_line_verdict(selfbuilt_ci_low_pp, selfbuilt_ci_high_pp)
    au_v = classify_line_verdict(author_ci_low_pp, author_ci_high_pp)
    joint = "双线领先" if (sb_v == "领先" and au_v == "领先") else f"自建{sb_v}/作者{au_v}"
    return {
        "selfbuilt_verdict": sb_v,
        "author_verdict": au_v,
        "joint_verdict": joint,
    }


def compute_worst_case_sensitivity_bound(
    *,
    ci_low_pp: float,
    hit_segments: int,
    total_segments: int,
    max_shift_per_segment: float,
) -> dict[str, Any]:
    """T-078 补记 2 conservative worst-case bound (sensitivity note only, never alters primary verdict).

    For selfbuilt G/W in [-1, 1], max_shift_per_segment = 2.0.
    For author G (change <= 1), max_shift_per_segment = 1.0.
    """
    if total_segments <= 0:
        raise ValueError(f"total_segments must be > 0, got {total_segments}")
    shift_pp = 100.0 * (float(max_shift_per_segment) * float(hit_segments) / float(total_segments))
    return {
        "hit_segments": int(hit_segments),
        "total_segments": int(total_segments),
        "max_shift_per_segment": float(max_shift_per_segment),
        "worst_case_shift_pp": round(shift_pp, 6),
        "adjusted_ci_low_pp": round(float(ci_low_pp) - shift_pp, 6),
    }


def _to_pp_summary(boot: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n_problems": int(boot["n_problems"]),
        "mean_a_pp": round(float(boot["mean_a"]) * 100.0, 6),
        "mean_b_pp": round(float(boot["mean_b"]) * 100.0, 6),
        "diff_pp": round(float(boot["diff"]) * 100.0, 6),
        "ci_low_pp": round(float(boot["ci_low"]) * 100.0, 6),
        "ci_high_pp": round(float(boot["ci_high"]) * 100.0, 6),
        "n_resamples": int(boot["n_resamples"]),
        "seed": int(boot["seed"]),
    }


def recompute_student_summary_offline(
    *,
    student_pretest_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    dialogue_records: Sequence[Mapping[str, Any]],
    expected_teachers: Sequence[str] = ("A7", "A4", "A1"),
    expected_selfbuilt_problems: Optional[int] = None,
    expected_author_problems: Optional[int] = None,
    expected_slots_per_problem: int = 4,
    expected_posttest_attempts_per_teacher: Optional[int] = None,
    require_exact_k: int = 16,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    assert_online_parity: bool = True,
    parity_tol: float = 1e-12,
) -> dict[str, Any]:
    """Independently recompute all per-arm and paired-diff metrics strictly from persisted counts.

    Enforces frozen completeness (expected teachers, problem counts, slots, and posttest attempts),
    completely ignores cached selfbuilt_gw/author_g when recomputing, and attaches T-078 补记 2
    protocol/field hit counts and worst-case sensitivity bounds.
    """
    by_teacher: dict[str, list[dict[str, Any]]] = {}
    max_online_abs_err = 0.0
    total_posttest_attempts = 0
    total_posttest_tech_failed = 0
    total_selfbuilt_attempts = 0
    total_author_attempts = 0
    attempts_by_teacher: dict[str, int] = {}

    for rec in dialogue_records:
        tid = str(rec["teacher_id"])
        sid = str(rec["source_id"])
        pv = rec.get("per_variant_posttest")
        if not isinstance(pv, Mapping) or not pv:
            raise ValueError(
                f"Missing per_variant_posttest in dialogue ({tid}, {sid}, slot={rec.get('slot_idx')})"
            )

        recomputed = compute_dialogue_metrics_from_counts(
            student_pretest_by_key=student_pretest_by_key,
            source_id=sid,
            per_variant_posttest=pv,
            require_exact_k=require_exact_k,
        )

        if assert_online_parity:
            for k in ("selfbuilt_gw", "selfbuilt_raw_gain", "author_g", "author_norm_g"):
                if k in rec and rec[k] is not None and recomputed[k] is not None:
                    err = abs(float(rec[k]) - float(recomputed[k]))
                    if err > max_online_abs_err:
                        max_online_abs_err = err
                    if err > parity_tol:
                        raise AssertionError(
                            f"Online vs offline recompute mismatch on ({tid}, {sid}, {k}): "
                            f"online={rec[k]}, offline={recomputed[k]}, err={err}"
                        )

        rec_att = 0
        for vid, vrec in pv.items():
            ns = int(vrec["n_scored"])
            ntf = int(vrec.get("n_tech_failed", 0))
            rec_att += ns
            total_posttest_attempts += ns
            total_posttest_tech_failed += ntf
            if str(vid) == "author_transfer":
                total_author_attempts += ns
            else:
                total_selfbuilt_attempts += ns
        attempts_by_teacher[tid] = attempts_by_teacher.get(tid, 0) + rec_att

        by_teacher.setdefault(tid, []).append(
            {
                "source_id": sid,
                "slot_idx": int(rec["slot_idx"]),
                "classroom_batch_tag": str(rec.get("classroom_batch_tag") or rec.get("batch_tag") or ""),
                "outbound_teacher_turns": int(rec.get("outbound_teacher_turns", 0)),
                "tag_hit_turns": int(rec.get("tag_hit_turns", 0)),
                "field_hit_turns": int(rec.get("field_hit_turns", 0)),
                "any_hit_turns": int(rec.get("any_hit_turns", 0)),
                "any_hit_segment": int(rec.get("any_hit_segment", 1 if int(rec.get("any_hit_turns", 0)) > 0 else 0)),
                **recomputed,
            }
        )

    # Strict teacher completeness check
    missing_teachers = [t for t in expected_teachers if t not in by_teacher]
    if missing_teachers:
        raise ValueError(f"Missing expected teachers in dialogue records: {missing_teachers}")

    arm_stats: dict[str, dict[str, Any]] = {}
    sb_gw_by_arm: dict[str, dict[str, list[float]]] = {}
    au_g_by_arm: dict[str, dict[str, list[float]]] = {}

    for tid in expected_teachers:
        rows = by_teacher[tid]
        sb_gw_map: dict[str, list[float]] = {}
        au_g_map: dict[str, list[float]] = {}

        for r in rows:
            sid = r["source_id"]
            sb_gw_map.setdefault(sid, []).append(float(r["selfbuilt_gw"]))
            if r["author_g"] is not None:
                au_g_map.setdefault(sid, []).append(float(r["author_g"]))

        if expected_selfbuilt_problems is not None and len(sb_gw_map) != int(expected_selfbuilt_problems):
            raise ValueError(
                f"Teacher {tid} has {len(sb_gw_map)} selfbuilt problems, expected {expected_selfbuilt_problems}"
            )
        if expected_author_problems is not None and len(au_g_map) != int(expected_author_problems):
            raise ValueError(
                f"Teacher {tid} has {len(au_g_map)} author problems, expected {expected_author_problems}"
            )
        exp_dlgs = len(sb_gw_map) * int(expected_slots_per_problem)
        if len(rows) != exp_dlgs:
            raise ValueError(f"Teacher {tid} has {len(rows)} dialogues, expected {exp_dlgs}")
        if (
            expected_posttest_attempts_per_teacher is not None
            and attempts_by_teacher.get(tid, 0) != int(expected_posttest_attempts_per_teacher)
        ):
            raise ValueError(
                f"Teacher {tid} has {attempts_by_teacher.get(tid, 0)} posttest attempts, "
                f"expected {expected_posttest_attempts_per_teacher}"
            )

        sb_gw_by_arm[tid] = sb_gw_map
        au_g_by_arm[tid] = au_g_map

        sb_prob_means = [sum(v) / len(v) for v in sb_gw_map.values()]
        au_prob_means = [sum(v) / len(v) for v in au_g_map.values()]
        arm_stats[tid] = {
            "n_dialogues": len(rows),
            "n_selfbuilt_problems": len(sb_gw_map),
            "n_author_problems": len(au_g_map),
            "posttest_attempts": attempts_by_teacher.get(tid, 0),
            "classroom_batch_tag": rows[0]["classroom_batch_tag"],
            "selfbuilt_gw_pp": round((sum(sb_prob_means) / len(sb_prob_means)) * 100.0, 6),
            "author_g_pp": round((sum(au_prob_means) / len(au_prob_means)) * 100.0, 6)
            if au_prob_means
            else None,
            "protocol_field_audit": {
                "outbound_teacher_turns": sum(r["outbound_teacher_turns"] for r in rows),
                "tag_hit_turns": sum(r["tag_hit_turns"] for r in rows),
                "field_hit_turns": sum(r["field_hit_turns"] for r in rows),
                "any_hit_turns": sum(r["any_hit_turns"] for r in rows),
                "any_hit_segments": sum(r["any_hit_segment"] for r in rows),
                "total_segments": len(rows),
            },
        }

    comparisons: dict[str, Any] = {}
    for pair_name, a_id, b_id in (("A7_minus_A4", "A7", "A4"), ("A7_minus_A1", "A7", "A1")):
        if a_id not in arm_stats or b_id not in arm_stats:
            continue
        sb_boot = paired_problem_bootstrap(
            sb_gw_by_arm[a_id],
            sb_gw_by_arm[b_id],
            expected_slots_per_problem=expected_slots_per_problem,
            n_resamples=n_resamples,
            seed=seed,
        )
        sb_pp = _to_pp_summary(sb_boot)
        # Conservative hit segments across both arms in comparison (T-078 补记 2)
        combined_hit_segs = (
            arm_stats[a_id]["protocol_field_audit"]["any_hit_segments"]
            + arm_stats[b_id]["protocol_field_audit"]["any_hit_segments"]
        )
        total_sb_segs = arm_stats[a_id]["n_dialogues"]

        entry: dict[str, Any] = {
            "arm_a": a_id,
            "arm_b": b_id,
            "same_classroom_batch": (
                arm_stats[a_id]["classroom_batch_tag"] == arm_stats[b_id]["classroom_batch_tag"]
            ),
            "selfbuilt_gw": sb_pp,
            "worst_case_sensitivity_selfbuilt_gw": compute_worst_case_sensitivity_bound(
                ci_low_pp=sb_pp["ci_low_pp"],
                hit_segments=combined_hit_segs,
                total_segments=total_sb_segs,
                max_shift_per_segment=2.0,
            ),
        }
        if au_g_by_arm[a_id] and au_g_by_arm[b_id]:
            au_boot = paired_problem_bootstrap(
                au_g_by_arm[a_id],
                au_g_by_arm[b_id],
                expected_slots_per_problem=expected_slots_per_problem,
                n_resamples=n_resamples,
                seed=seed,
            )
            au_pp = _to_pp_summary(au_boot)
            total_au_segs = len(au_g_by_arm[a_id]) * int(expected_slots_per_problem)
            entry["author_g"] = au_pp
            entry["worst_case_sensitivity_author_g"] = compute_worst_case_sensitivity_bound(
                ci_low_pp=au_pp["ci_low_pp"],
                hit_segments=min(combined_hit_segs, total_au_segs),
                total_segments=total_au_segs,
                max_shift_per_segment=1.0,
            )
            entry["verdict"] = classify_student_joint_verdict(
                selfbuilt_ci_low_pp=sb_pp["ci_low_pp"],
                selfbuilt_ci_high_pp=sb_pp["ci_high_pp"],
                author_ci_low_pp=au_pp["ci_low_pp"],
                author_ci_high_pp=au_pp["ci_high_pp"],
            )
        comparisons[pair_name] = entry

    return {
        "offline_recompute_ok": True,
        "max_online_abs_err": max_online_abs_err,
        "total_posttest_attempts": total_posttest_attempts,
        "total_selfbuilt_attempts": total_selfbuilt_attempts,
        "total_author_attempts": total_author_attempts,
        "total_posttest_tech_failed": total_posttest_tech_failed,
        "arm_stats": arm_stats,
        "comparisons": comparisons,
    }
