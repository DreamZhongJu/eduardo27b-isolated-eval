"""T-080 Stage 2 entry controls: tech-only single-student receipt, combined 2-student Section 3.3 summary,
pre-GPU Test-500 count verification, and hard-stop incident logging (Inbox #9).

Pure CPU; NEVER modifies classroom, prompt, grading, scoring, or sampling logic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any, Mapping, Optional, Sequence

from training.t075_student_family.stats import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    cross_student_difference_in_differences,
    paired_problem_bootstrap,
)
from training.t080_student_family_test.scoring import (
    _to_pp_summary,
    classify_student_joint_verdict,
    compute_worst_case_sensitivity_bound,
)
from training.t080_student_family_test.specs import (
    FULL_TEST_COUNTS,
    PRO5000_BASE,
    STUDENT_ORDER,
    TEACHER_ORDER,
)

# Forbidden score/diff keys that MUST NEVER appear in single-student test_full logs or receipts
FORBIDDEN_SINGLE_STUDENT_SCORE_KEYS: tuple[str, ...] = (
    "selfbuilt_gw_pp",
    "author_g_pp",
    "selfbuilt_gw_diff_pp",
    "author_g_diff_pp",
    "comparisons",
    "verdict",
    "ci_low_pp",
    "ci_high_pp",
    "diff_pp",
)


class UnresolvedIncidentError(RuntimeError):
    """Raised when an unresolved hard-stop incident blocks automatic resume."""


def record_hard_stop_incident(
    incident_file: Path,
    *,
    student_slug: str,
    teacher_id: str,
    source_id: str,
    slot_idx: int,
    reason: str,
    detail: str = "",
) -> dict[str, Any]:
    """Persist a hard-stop incident (posttest overflow or private think leak) to a dedicated JSONL."""
    rec = {
        "status": "UNRESOLVED",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "student_slug": str(student_slug),
        "teacher_id": str(teacher_id),
        "source_id": str(source_id),
        "slot_idx": int(slot_idx),
        "reason": str(reason),
        "detail": str(detail)[:300],
    }
    incident_file.parent.mkdir(parents=True, exist_ok=True)
    with incident_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    try:
        os.chmod(incident_file, 0o600)
    except OSError:
        pass
    return rec


def incident_line_sha256(raw_line: str) -> str:
    """Exact SHA-256 of an incident JSONL line (UTF-8, without trailing CR/LF)."""
    return hashlib.sha256(raw_line.rstrip("\r\n").encode("utf-8")).hexdigest()


def write_incident_resolution(
    resolution_file: Path,
    *,
    incident_line_sha256_hex: str,
    authority: str,
    kit_commit: str,
    note: str = "",
) -> dict[str, Any]:
    """Append an audited incident resolution referencing the exact SHA-256 of the original incident line."""
    rec = {
        "incident_line_sha256": str(incident_line_sha256_hex).strip().lower(),
        "authority": str(authority).strip(),
        "kit_commit": str(kit_commit).strip(),
        "note": str(note).strip(),
        "resolved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    resolution_file.parent.mkdir(parents=True, exist_ok=True)
    with resolution_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    try:
        os.chmod(resolution_file, 0o600)
    except OSError:
        pass
    return rec


def load_incident_resolutions(resolution_file: Path) -> dict[str, dict[str, Any]]:
    """Load audited incident resolutions keyed by exact 64-hex incident_line_sha256."""
    if not resolution_file.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with resolution_file.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            sha = str(rec.get("incident_line_sha256") or "").strip().lower()
            auth = str(rec.get("authority") or "").strip()
            commit = str(rec.get("kit_commit") or "").strip()
            if len(sha) == 64 and all(c in "0123456789abcdef" for c in sha) and auth and commit:
                out[sha] = rec
    return out


def load_unresolved_incidents(
    incident_file: Path,
    resolution_file: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Return incident lines not resolved by status=='RESOLVED' OR exact SHA-256 in incident_resolutions.jsonl."""
    if not incident_file.is_file():
        return []
    res_path = resolution_file if resolution_file is not None else (incident_file.parent / "incident_resolutions.jsonl")
    resolutions = load_incident_resolutions(res_path)
    out: list[dict[str, Any]] = []
    with incident_file.open("r", encoding="utf-8") as f:
        for raw_line in f:
            s = raw_line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if str(rec.get("status", "UNRESOLVED")).upper() == "RESOLVED":
                continue
            line_sha = incident_line_sha256(raw_line)
            if line_sha in resolutions:
                continue
            rec_with_sha = dict(rec)
            rec_with_sha["line_sha256"] = line_sha
            out.append(rec_with_sha)
    return out


def assert_no_unresolved_incidents(incident_file: Path) -> None:
    """Inbox #9 item 4: refuse to resume or auto-resample if any unresolved hard-stop incident exists."""
    unresolved = load_unresolved_incidents(incident_file)
    if unresolved:
        first = unresolved[0]
        raise UnresolvedIncidentError(
            f"Refusing to resume: {len(unresolved)} unresolved hard-stop incident(s) in {incident_file} "
            f"(first: student={first.get('student_slug')}, teacher={first.get('teacher_id')}, "
            f"source_id={first.get('source_id')}, slot={first.get('slot_idx')}, reason={first.get('reason')}). "
            "Must audit and resolve before resuming; automatic resampling is forbidden."
        )


def build_tech_only_receipt(
    *,
    student_slug: str,
    recomp: Mapping[str, Any],
) -> dict[str, Any]:
    """Inbox #9 item 1: strip ALL scores/diffs/CIs/verdicts; keep ONLY technical counts & audit fields."""
    arm_tech: dict[str, Any] = {}
    for tid, a in sorted((recomp.get("arm_stats") or {}).items()):
        arm_tech[str(tid)] = {
            "n_dialogues": int(a["n_dialogues"]),
            "n_selfbuilt_problems": int(a["n_selfbuilt_problems"]),
            "n_author_problems": int(a["n_author_problems"]),
            "posttest_attempts": int(a["posttest_attempts"]),
            "classroom_batch_tag": str(a["classroom_batch_tag"]),
            "protocol_field_audit": dict(a["protocol_field_audit"]),
        }
    return {
        "status": "TECH_VERIFY_OK",
        "rc": 0,
        "student_slug": str(student_slug),
        "offline_recompute_ok": bool(recomp["offline_recompute_ok"]),
        "max_online_abs_err": float(recomp["max_online_abs_err"]),
        "total_posttest_attempts": int(recomp["total_posttest_attempts"]),
        "total_selfbuilt_attempts": int(recomp["total_selfbuilt_attempts"]),
        "total_author_attempts": int(recomp["total_author_attempts"]),
        "total_posttest_tech_failed": int(recomp["total_posttest_tech_failed"]),
        "arm_tech": arm_tech,
    }


def verify_test500_dataset_pre_gpu(
    *,
    base_dir: Path,
    allow_red_zone_test: bool = True,
    loader_fn: Any = None,
) -> dict[str, int]:
    """Inbox #9 item 3: CPU-only pre-GPU Test-500 load & exact count check (prints counts ONLY)."""
    from training.t080_student_family_test.runner import (
        build_frozen_expected_manifest,
        load_problems_for_mode,
    )

    if loader_fn is not None:
        probs = loader_fn()
    else:
        probs = load_problems_for_mode(
            mode="test_full",
            allow_red_zone_test=allow_red_zone_test,
            base_dir=base_dir,
        )
    mf = build_frozen_expected_manifest(probs, mode="test_full")
    n_union = int(mf["expected_selfbuilt_problems"])
    n_author = int(mf["expected_author_problems"])
    n_pretest_keys = len(mf["expected_pretest_keys"])
    n_att_per_teacher = int(mf["expected_posttest_attempts_per_teacher"])

    checks = (
        ("union_problems", n_union, FULL_TEST_COUNTS["union_problems"]),
        ("author_problems", n_author, FULL_TEST_COUNTS["author_dedup_variants"]),
        ("pretest_keys", n_pretest_keys, FULL_TEST_COUNTS["pretest_items_per_student"]),
        ("posttest_attempts_per_teacher", n_att_per_teacher, FULL_TEST_COUNTS["posttest_attempts_per_cell"]),
    )
    for name, got, want in checks:
        if got != want:
            raise ValueError(f"Pre-GPU Test-500 count mismatch on {name}: got {got}, expected {want}")

    return {
        "union_problems": n_union,
        "author_problems": n_author,
        "pretest_keys": n_pretest_keys,
        "posttest_attempts_per_teacher": n_att_per_teacher,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _compute_student_detailed_telemetry(
    *,
    pre_rows: Sequence[Mapping[str, Any]],
    dlg_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute Card Section 3.3 full secondary telemetry strictly from persisted records."""
    # Pretest averages: explicitly report BOTH by-variant mean and equal-weight-by-problem mean
    sb_pre_by_prob: dict[str, list[float]] = {}
    sb_pre_all: list[float] = []
    au_pre_all: list[float] = []
    for r in pre_rows:
        p_pre = float(r["n_correct_hybrid"]) / float(r["n_scored"])
        sid = str(r["source_id"])
        if str(r["variant_id"]) == "author_transfer":
            au_pre_all.append(p_pre)
        else:
            sb_pre_all.append(p_pre)
            sb_pre_by_prob.setdefault(sid, []).append(p_pre)

    pretest_summary = {
        "selfbuilt_pre_by_variant_pct": round(100.0 * sum(sb_pre_all) / max(1, len(sb_pre_all)), 4),
        "selfbuilt_pre_by_problem_pct": round(
            100.0 * sum(sum(v) / len(v) for v in sb_pre_by_prob.values()) / max(1, len(sb_pre_by_prob)), 4
        ),
        "author_pre_by_problem_pct": round(100.0 * sum(au_pre_all) / max(1, len(au_pre_all)), 4) if au_pre_all else None,
        "n_selfbuilt_variants": len(sb_pre_all),
        "n_selfbuilt_problems": len(sb_pre_by_prob),
        "n_author_problems": len(au_pre_all),
    }

    by_tid: dict[str, list[Mapping[str, Any]]] = {}
    for r in dlg_rows:
        by_tid.setdefault(str(r["teacher_id"]), []).append(r)

    per_arm: dict[str, Any] = {}
    sb_raw_post_by_arm_prob: dict[str, dict[str, list[float]]] = {}
    au_raw_post_by_arm_prob: dict[str, dict[str, list[float]]] = {}
    sb_raw_gain_by_arm_prob: dict[str, dict[str, list[float]]] = {}
    au_raw_gain_by_arm_prob: dict[str, dict[str, list[float]]] = {}
    sb_gw_by_arm_prob: dict[str, dict[str, list[float]]] = {}
    midtext_source_ids_by_arm: dict[str, set[str]] = {}

    for tid in TEACHER_ORDER:
        rows = by_tid.get(tid, [])
        n_dlg = len(rows)
        if n_dlg == 0:
            continue
        orig_solved_cnt = sum(1 for r in rows if bool(r.get("orig_solved", False)))
        hit_max_turns_cnt = sum(1 for r in rows if str(r.get("finish_reason")) == "max_teacher_turns")
        tok_budget_cnt = sum(1 for r in rows if str(r.get("finish_reason")) == "token_budget")
        total_t_turns = sum(int(r.get("teacher_turns", 0)) for r in rows)
        blanked_t_turns = sum(int(r.get("blanked_turns", 0)) for r in rows)

        teach_ok = sum(1 for r in rows if str(r.get("teaching_gate")) == "OK")
        teach_rej = sum(1 for r in rows if str(r.get("teaching_gate")) == "REJECT")
        teach_missing = sum(1 for r in rows if str(r.get("teaching_gate")) == "MISSING")
        leak_ok = sum(1 for r in rows if str(r.get("no_leak_gate")) == "OK")
        leak_rej = sum(1 for r in rows if str(r.get("no_leak_gate")) == "REJECT")
        leak_missing = sum(1 for r in rows if str(r.get("no_leak_gate")) == "MISSING")

        finish_reason_counts: dict[str, int] = {
            "end_of_conversation": 0,
            "max_teacher_turns": 0,
            "token_budget": 0,
            "teacher_empty": 0,
            "student_context_overflow": 0,
        }
        for r in rows:
            fr = str(r.get("finish_reason") or "unknown")
            finish_reason_counts[fr] = finish_reason_counts.get(fr, 0) + 1
        if sum(finish_reason_counts.values()) != n_dlg:
            raise AssertionError(
                f"finish_reason_counts sum {sum(finish_reason_counts.values())} != n_dialogues {n_dlg} on {tid}"
            )

        pt_total = 0
        pt_unp = 0
        pt_nob = 0
        sb_post_prob: dict[str, list[float]] = {}
        au_post_prob: dict[str, list[float]] = {}
        sb_gain_prob: dict[str, list[float]] = {}
        sb_gw_prob: dict[str, list[float]] = {}
        au_gain_prob: dict[str, list[float]] = {}
        au_norm_prob: dict[str, list[float]] = {}

        # Inbox #11 items 1 & 2: think-tag residue telemetry (numbers only, NEVER raw text)
        t_res_tag_only_turns = 0
        t_res_tag_only_segs = 0
        t_res_midtext_turns = 0
        t_res_midtext_segs = 0
        t_res_midtext_lens: list[int] = []
        t_res_any_turns = 0
        t_res_any_segs = 0
        t_res_final_tag_only_turns = 0
        t_res_final_midtext_turns = 0
        t_res_final_any_turns = 0
        t_res_final_segs = 0
        s_think_turns = 0
        s_think_segs = 0
        midtext_sids: set[str] = set()

        for r in rows:
            sid = str(r["source_id"])
            pv = r.get("per_variant_posttest") or {}
            sb_vals: list[float] = []
            for vid, vrec in pv.items():
                ns = int(vrec["n_scored"])
                pt_total += ns
                pt_unp += int(vrec.get("n_grader_unparseable", 0))
                pt_nob += int(vrec.get("n_missing_boxed", 0))
                p_post = float(vrec["n_correct"]) / float(ns)
                if str(vid) == "author_transfer":
                    au_post_prob.setdefault(sid, []).append(p_post)
                else:
                    sb_vals.append(p_post)
            if sb_vals:
                sb_post_prob.setdefault(sid, []).append(sum(sb_vals) / len(sb_vals))
            if r.get("selfbuilt_raw_gain") is not None:
                sb_gain_prob.setdefault(sid, []).append(float(r["selfbuilt_raw_gain"]))
            if r.get("selfbuilt_gw") is not None:
                sb_gw_prob.setdefault(sid, []).append(float(r["selfbuilt_gw"]))
            if r.get("author_g") is not None:
                au_gain_prob.setdefault(sid, []).append(float(r["author_g"]))
            if r.get("author_norm_g") is not None:
                au_norm_prob.setdefault(sid, []).append(float(r["author_norm_g"]))

            to_t = int(r.get("teacher_think_tag_only_turns", 0))
            mt_t = int(r.get("teacher_think_midtext_turns", 0))
            an_t = int(r.get("teacher_think_any_turns", to_t + mt_t))
            t_res_tag_only_turns += to_t
            t_res_tag_only_segs += int(r.get("teacher_think_tag_only_segment", 1 if to_t > 0 else 0))
            t_res_midtext_turns += mt_t
            if mt_t > 0 or int(r.get("teacher_think_midtext_segment", 0)) > 0:
                t_res_midtext_segs += 1
                midtext_sids.add(sid)
            for ln in r.get("teacher_think_midtext_char_lens") or []:
                t_res_midtext_lens.append(int(ln))
            t_res_any_turns += an_t
            t_res_any_segs += int(r.get("teacher_think_any_segment", 1 if an_t > 0 else 0))

            fo_to = int(r.get("teacher_think_final_only_tag_only_turns", 0))
            fo_mt = int(r.get("teacher_think_final_only_midtext_turns", 0))
            fo_an = int(r.get("teacher_think_final_only_any_turns", fo_to + fo_mt))
            t_res_final_tag_only_turns += fo_to
            t_res_final_midtext_turns += fo_mt
            t_res_final_any_turns += fo_an
            t_res_final_segs += int(r.get("teacher_think_final_only_segment", 1 if fo_an > 0 else 0))

            st_t = int(r.get("student_think_tag_turns", 0))
            s_think_turns += st_t
            s_think_segs += int(r.get("student_think_tag_segment", 1 if st_t > 0 else 0))

        sb_raw_post_by_arm_prob[tid] = sb_post_prob
        au_raw_post_by_arm_prob[tid] = au_post_prob
        sb_raw_gain_by_arm_prob[tid] = sb_gain_prob
        sb_gw_by_arm_prob[tid] = sb_gw_prob
        au_raw_gain_by_arm_prob[tid] = au_gain_prob
        midtext_source_ids_by_arm[tid] = midtext_sids

        per_arm[tid] = {
            "n_dialogues": n_dlg,
            "selfbuilt_raw_post_by_problem_pct": round(
                100.0 * sum(sum(v) / len(v) for v in sb_post_prob.values()) / max(1, len(sb_post_prob)), 4
            ),
            "selfbuilt_raw_gain_by_problem_pp": round(
                100.0 * sum(sum(v) / len(v) for v in sb_gain_prob.values()) / max(1, len(sb_gain_prob)), 4
            ),
            "author_raw_post_by_problem_pct": round(
                100.0 * sum(sum(v) / len(v) for v in au_post_prob.values()) / max(1, len(au_post_prob)), 4
            )
            if au_post_prob
            else None,
            "author_norm_g_pp": round(
                100.0 * sum(sum(v) / len(v) for v in au_norm_prob.values()) / max(1, len(au_norm_prob)), 4
            )
            if au_norm_prob
            else None,
            "orig_solved_rate_pct": round(100.0 * orig_solved_cnt / n_dlg, 4),
            "hit_max_turns_count": hit_max_turns_cnt,
            "hit_max_turns_rate_pct": round(100.0 * hit_max_turns_cnt / n_dlg, 4),
            "token_budget_stop_count": tok_budget_cnt,
            "token_budget_stop_rate_pct": round(100.0 * tok_budget_cnt / n_dlg, 4),
            "finish_reason_counts": finish_reason_counts,
            "blanked_turns": blanked_t_turns,
            "total_teacher_turns": total_t_turns,
            "blanked_turn_rate_pct": round(100.0 * blanked_t_turns / max(1, total_t_turns), 4),
            "posttest_total_attempts": pt_total,
            "posttest_unparseable_rate_pct": round(100.0 * pt_unp / max(1, pt_total), 4),
            "posttest_missing_boxed_rate_pct": round(100.0 * pt_nob / max(1, pt_total), 4),
            "visible_gates_descriptive_only": {
                "denominator_dialogues": n_dlg,
                "teaching_ok": teach_ok,
                "teaching_rej": teach_rej,
                "teaching_rej_rate_pct": round(100.0 * teach_rej / n_dlg, 4),
                "teaching_missing": teach_missing,
                "teaching_missing_rate_pct": round(100.0 * teach_missing / n_dlg, 4),
                "no_leak_ok": leak_ok,
                "no_leak_rej": leak_rej,
                "no_leak_rej_rate_pct": round(100.0 * leak_rej / n_dlg, 4),
                "no_leak_missing": leak_missing,
                "no_leak_missing_rate_pct": round(100.0 * leak_missing / n_dlg, 4),
            },
            "think_tag_residue_audit": {
                "total_segments": n_dlg,
                "teacher_tag_only_turns": t_res_tag_only_turns,
                "teacher_tag_only_segments": t_res_tag_only_segs,
                "teacher_midtext_turns": t_res_midtext_turns,
                "teacher_midtext_segments": t_res_midtext_segs,
                "teacher_midtext_char_len_median": float(statistics.median(t_res_midtext_lens)) if t_res_midtext_lens else None,
                "teacher_midtext_char_len_max": int(max(t_res_midtext_lens)) if t_res_midtext_lens else None,
                "teacher_any_residue_turns": t_res_any_turns,
                "teacher_any_residue_segments": t_res_any_segs,
                "teacher_final_only_tag_only_turns": t_res_final_tag_only_turns,
                "teacher_final_only_midtext_turns": t_res_final_midtext_turns,
                "teacher_final_only_any_turns": t_res_final_any_turns,
                "teacher_final_only_segments": t_res_final_segs,
                "student_think_tag_turns": s_think_turns,
                "student_think_tag_segments": s_think_segs,
            },
        }

    return {
        "pretest_summary": pretest_summary,
        "per_arm_telemetry": per_arm,
        "sb_raw_gain_by_arm_prob": sb_raw_gain_by_arm_prob,
        "sb_gw_by_arm_prob": sb_gw_by_arm_prob,
        "au_raw_gain_by_arm_prob": au_raw_gain_by_arm_prob,
        "midtext_source_ids_by_arm": midtext_source_ids_by_arm,
    }


def run_combined_stage2_summary(
    *,
    run_root: Path,
    mode: str = "test_full",
    out_json: Optional[Path] = None,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Inbox #9 item 1 & 2: REFUSE unless BOTH students are complete; compute full Section 3.3 summary once."""
    from training.t080_student_family_test.runner import run_offline_recompute_from_manifest

    # 1. Verify BOTH students exist and have complete artifacts BEFORE computing any scores
    for slug in STUDENT_ORDER:
        sdir = run_root / slug
        for req in (
            sdir / "pretest/expected_manifest.json",
            sdir / "pretest/pretest_ckpt.jsonl",
            sdir / "batch_a7_a4/dialogues.jsonl",
            sdir / "batch_a1/dialogues.jsonl",
        ):
            if not req.is_file():
                raise ValueError(
                    f"Refusing to run combined summary: missing required artifact for {slug}: {req} "
                    "(both mistral_7b_v03 and qwen25_7b must be complete before revealing any scores)."
                )
        assert_no_unresolved_incidents(sdir / "batch_a7_a4/incidents.jsonl")
        assert_no_unresolved_incidents(sdir / "batch_a1/incidents.jsonl")

    per_student_results: dict[str, Any] = {}
    telemetry_by_student: dict[str, Any] = {}

    for slug in STUDENT_ORDER:
        sdir = run_root / slug
        manifest = json.loads((sdir / "pretest/expected_manifest.json").read_text(encoding="utf-8"))
        pre_path = sdir / "pretest/pretest_ckpt.jsonl"
        dlg_paths = [sdir / "batch_a7_a4/dialogues.jsonl", sdir / "batch_a1/dialogues.jsonl"]

        recomp = run_offline_recompute_from_manifest(
            mode=mode,
            student_slug=slug,
            pretest_jsonl=pre_path,
            dialogue_jsonls=dlg_paths,
            expected_manifest=manifest,
            n_resamples=n_resamples,
            seed=seed,
        )
        pre_rows = _read_jsonl(pre_path)
        dlg_rows = _read_jsonl(dlg_paths[0]) + _read_jsonl(dlg_paths[1])
        tel = _compute_student_detailed_telemetry(pre_rows=pre_rows, dlg_rows=dlg_rows)
        telemetry_by_student[slug] = tel

        # Annotate A7_minus_A1 explicitly as cross_batch_reference & attach Inbox #11 item 3 sensitivity analyses
        if "A7_minus_A1" in recomp["comparisons"]:
            recomp["comparisons"]["A7_minus_A1"]["batch_note"] = "cross_batch_reference_only"
        if "A7_minus_A4" in recomp["comparisons"]:
            recomp["comparisons"]["A7_minus_A4"]["batch_note"] = "same_batch_primary"

        expected_slots_stu = 4 if mode == "test_full" else 1
        for pair_name, a_id, b_id in (("A7_minus_A4", "A7", "A4"), ("A7_minus_A1", "A7", "A1")):
            comp = recomp["comparisons"].get(pair_name)
            if not comp:
                continue
            res_a = tel["per_arm_telemetry"][a_id]["think_tag_residue_audit"]
            res_b = tel["per_arm_telemetry"][b_id]["think_tag_residue_audit"]
            combined_res_segs = int(res_a["teacher_any_residue_segments"]) + int(res_b["teacher_any_residue_segments"])
            total_sb_segs = int(res_a["total_segments"])
            comp["worst_case_sensitivity_think_residue_selfbuilt_gw"] = compute_worst_case_sensitivity_bound(
                ci_low_pp=comp["selfbuilt_gw"]["ci_low_pp"],
                hit_segments=combined_res_segs,
                total_segments=total_sb_segs,
                max_shift_per_segment=2.0,
            )
            if "author_g" in comp and comp["author_g"] is not None:
                total_au_segs = int(comp["author_g"]["n_problems"]) * expected_slots_stu
                comp["worst_case_sensitivity_think_residue_author_g"] = compute_worst_case_sensitivity_bound(
                    ci_low_pp=comp["author_g"]["ci_low_pp"],
                    hit_segments=min(combined_res_segs, total_au_segs),
                    total_segments=total_au_segs,
                    max_shift_per_segment=1.0,
                )

            # Inbox #11 item 3: exclude any problem where EITHER arm had class-2 (midtext) teacher '</think>' residue
            excl_sids = tel["midtext_source_ids_by_arm"].get(a_id, set()) | tel["midtext_source_ids_by_arm"].get(b_id, set())
            sb_a_all = tel["sb_gw_by_arm_prob"].get(a_id, {})
            sb_b_all = tel["sb_gw_by_arm_prob"].get(b_id, {})
            au_a_all = tel["au_raw_gain_by_arm_prob"].get(a_id, {})
            au_b_all = tel["au_raw_gain_by_arm_prob"].get(b_id, {})
            sb_a_rem = {k: v for k, v in sb_a_all.items() if k not in excl_sids}
            sb_b_rem = {k: v for k, v in sb_b_all.items() if k not in excl_sids}
            au_a_rem = {k: v for k, v in au_a_all.items() if k not in excl_sids}
            au_b_rem = {k: v for k, v in au_b_all.items() if k not in excl_sids}

            excl_sb_cnt = len(set(sb_a_all.keys()) & excl_sids)
            excl_au_cnt = len(set(au_a_all.keys()) & excl_sids)
            sb_excl_pp = (
                _to_pp_summary(
                    paired_problem_bootstrap(
                        sb_a_rem,
                        sb_b_rem,
                        expected_slots_per_problem=expected_slots_stu,
                        n_resamples=n_resamples,
                        seed=seed,
                    )
                )
                if sb_a_rem and sb_b_rem
                else None
            )
            au_excl_pp = (
                _to_pp_summary(
                    paired_problem_bootstrap(
                        au_a_rem,
                        au_b_rem,
                        expected_slots_per_problem=expected_slots_stu,
                        n_resamples=n_resamples,
                        seed=seed,
                    )
                )
                if au_a_rem and au_b_rem
                else None
            )
            verdict_excl = (
                classify_student_joint_verdict(
                    selfbuilt_ci_low_pp=sb_excl_pp["ci_low_pp"],
                    selfbuilt_ci_high_pp=sb_excl_pp["ci_high_pp"],
                    author_ci_low_pp=au_excl_pp["ci_low_pp"],
                    author_ci_high_pp=au_excl_pp["ci_high_pp"],
                )
                if sb_excl_pp is not None and au_excl_pp is not None
                else None
            )
            primary_verdict = comp.get("verdict")
            verdict_changed = bool(
                primary_verdict is not None
                and verdict_excl is not None
                and verdict_excl != primary_verdict
            )
            comp["exclude_midtext_sensitivity"] = {
                "excluded_selfbuilt_problems_count": excl_sb_cnt,
                "remaining_selfbuilt_problems_count": len(sb_a_rem),
                "excluded_author_problems_count": excl_au_cnt,
                "remaining_author_problems_count": len(au_a_rem),
                "selfbuilt_gw": sb_excl_pp,
                "author_g": au_excl_pp,
                "verdict": verdict_excl,
                "verdict_changed": verdict_changed,
                "sensitivity_note": "结论对教师输出残留敏感" if verdict_changed else "主判读在剔除中段残留例题后不变",
            }

        per_student_results[slug] = {
            **recomp,
            "pretest_summary": tel["pretest_summary"],
            "per_arm_telemetry": tel["per_arm_telemetry"],
        }

    # Cross-student paired difference-in-differences on common problems using SAME raw accuracy gain metric
    m_tel = telemetry_by_student["mistral_7b_v03"]
    q_tel = telemetry_by_student["qwen25_7b"]
    expected_slots = 4 if mode == "test_full" else 1

    did_selfbuilt = cross_student_difference_in_differences(
        student1_arm_a=m_tel["sb_raw_gain_by_arm_prob"]["A7"],
        student1_arm_b=m_tel["sb_raw_gain_by_arm_prob"]["A4"],
        student2_arm_a=q_tel["sb_raw_gain_by_arm_prob"]["A7"],
        student2_arm_b=q_tel["sb_raw_gain_by_arm_prob"]["A4"],
        expected_slots_s1=expected_slots,
        expected_slots_s2=expected_slots,
        n_resamples=n_resamples,
        seed=seed,
    )
    did_author = cross_student_difference_in_differences(
        student1_arm_a=m_tel["au_raw_gain_by_arm_prob"]["A7"],
        student1_arm_b=m_tel["au_raw_gain_by_arm_prob"]["A4"],
        student2_arm_a=q_tel["au_raw_gain_by_arm_prob"]["A7"],
        student2_arm_b=q_tel["au_raw_gain_by_arm_prob"]["A4"],
        expected_slots_s1=expected_slots,
        expected_slots_s2=expected_slots,
        n_resamples=n_resamples,
        seed=seed,
    )

    def _did_to_pp(raw_did: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "n_common_problems": int(raw_did["n_common_problems"]),
            "student1_gap_pp": round(float(raw_did["student1_gap"]) * 100.0, 6),
            "student2_gap_pp": round(float(raw_did["student2_gap"]) * 100.0, 6),
            "did_diff_pp": round(float(raw_did["did_diff"]) * 100.0, 6),
            "ci_low_pp": round(float(raw_did["ci_low"]) * 100.0, 6),
            "ci_high_pp": round(float(raw_did["ci_high"]) * 100.0, 6),
            "n_resamples": int(raw_did["n_resamples"]),
            "seed": int(raw_did["seed"]),
        }

    combined = {
        "status": "COMBINED_SUMMARY_OK",
        "rc": 0,
        "mode": mode,
        "students_included": list(STUDENT_ORDER),
        "bootstrap_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
        "students": per_student_results,
        "cross_student_did_raw_accuracy_a7_minus_a4": {
            "metric_note": "Paired difference-in-differences (Mistral - Qwen2.5) on common problems using raw accuracy gain (percentage points)",
            "selfbuilt_raw_gain_did_pp": _did_to_pp(did_selfbuilt),
            "author_raw_g_did_pp": _did_to_pp(did_author),
        },
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description="T-080 Stage 2 pre-GPU test-set check & combined summary")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify_test_dataset", help="CPU-only pre-GPU Test-500 count verification")
    p_ver.add_argument("--base", default=PRO5000_BASE)
    p_ver.add_argument("--allow-red-zone-test", action="store_true")

    p_comb = sub.add_parser("combine_all", help="Combined 2-student Section 3.3 summary (refuses if <2 students)")
    p_comb.add_argument("--run-root", required=True)
    p_comb.add_argument("--mode", choices=("dev_smoke", "test_full"), default="test_full")
    p_comb.add_argument("--out-json", required=True)

    args = parser.parse_args()
    if args.cmd == "verify_test_dataset":
        counts = verify_test500_dataset_pre_gpu(
            base_dir=Path(args.base),
            allow_red_zone_test=bool(args.allow_red_zone_test),
        )
        print("status: TEST500_DATASET_OK")
        print("rc: 0")
        for k, v in counts.items():
            print(f"{k}: {v}")
        return 0

    if args.cmd == "combine_all":
        res = run_combined_stage2_summary(
            run_root=Path(args.run_root),
            mode=args.mode,
            out_json=Path(args.out_json),
        )
        print("status: COMBINED_SUMMARY_OK")
        print("rc: 0")
        print(f"students_included: {','.join(res['students_included'])}")
        for slug in STUDENT_ORDER:
            st = res["students"][slug]
            c = st["comparisons"]["A7_minus_A4"]
            print(
                f"{slug}_A7_minus_A4_selfbuilt_gw_pp: {c['selfbuilt_gw']['diff_pp']} "
                f"[{c['selfbuilt_gw']['ci_low_pp']}, {c['selfbuilt_gw']['ci_high_pp']}]"
            )
            print(
                f"{slug}_A7_minus_A4_author_g_pp: {c['author_g']['diff_pp']} "
                f"[{c['author_g']['ci_low_pp']}, {c['author_g']['ci_high_pp']}]"
            )
            print(f"{slug}_verdict: {c['verdict']['joint_verdict']}")
        return 0

    raise ValueError(f"Unknown subcommand: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
