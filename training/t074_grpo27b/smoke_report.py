"""Empirical Stage 1/2 summary: timing, long-tail lesson duration, gate rejection
breakdown, pre-zero raw score distribution, LoRA/vLLM sync check, pre-registered
Stage 2 LR rule, empirical Stage 2 + Stage 3 GPU-hour estimate, and the 3 offline
reward diagnostics from ``reward_audit.py`` (per-trial coverage/failures, split-half
ranking lift with 95% CI in percentage points, and gate advantage shift).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence

from training.t074_grpo27b import reward_audit as ra

REJECT_RATE_STOP_THRESHOLD = 0.30
TECH_FAIL_STOP_THRESHOLD = 0.01
KL_LR_BUMP_THRESHOLD = 1e-4
CLIPFRAC_LR_BUMP_THRESHOLD = 1e-4
STAGE2_STEPS = 16
STAGE3_LESSONS = 400
LESSONS_PER_STEP = 32


def _quantile(sorted_xs: Sequence[float], q: float) -> Optional[float]:
    if not sorted_xs:
        return None
    pos = q * (len(sorted_xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_xs[lo])
    frac = pos - lo
    return float(sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac)


def _dist_summary(values: Sequence[float]) -> dict[str, Optional[float]]:
    xs = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not xs:
        return {"count": 0, "min": None, "p25": None, "median": None, "mean": None, "p75": None, "p90": None, "max": None}
    return {
        "count": len(xs),
        "min": round(xs[0], 6),
        "p25": round(_quantile(xs, 0.25) or 0.0, 6),
        "median": round(_quantile(xs, 0.50) or 0.0, 6),
        "mean": round(sum(xs) / len(xs), 6),
        "p75": round(_quantile(xs, 0.75) or 0.0, 6),
        "p90": round(_quantile(xs, 0.90) or 0.0, 6),
        "max": round(xs[-1], 6),
    }


def parse_trainer_log_timings(log_text: str) -> dict[str, list[float]]:
    """Parse veRL console timing lines as fallback when not present in step_audit."""
    keys = ("timing_s/step", "timing_s/gen", "timing_s/update_actor", "timing_s/old_log_prob", "timing_s/reward")
    out: dict[str, list[float]] = {k: [] for k in keys}
    for k in keys:
        pat = re.compile(re.escape(k) + r"['\"]?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)")
        out[k] = [float(m) for m in pat.findall(log_text)]
    return out


def compute_reward_diagnostics(
    lesson_rows: Sequence[Mapping[str, Any]],
    *,
    expected_steps: Optional[int] = None,
) -> dict[str, Any]:
    """Run ``reward_audit.summarize`` when per-trial details exist; report gap otherwise."""
    if not lesson_rows:
        return {"available": False, "reason": "no_lesson_rows"}

    has_trials = all("posttest_trials" in r and "variant_ids" in r for r in lesson_rows)
    if not has_trials:
        return {"available": False, "reason": "missing_posttest_trials_legacy_format"}

    steps = expected_steps
    if steps is None:
        inferred = {int(r["step"]) for r in lesson_rows if type(r.get("step")) is int}
        steps = max(inferred) if inferred else 3
    if steps not in (3, 16):
        return {"available": False, "reason": f"unsupported_steps_{steps}"}

    raw = ra.summarize(list(lesson_rows), steps=steps)
    total_trials = int(raw["trials"])
    total_failed = int(raw["failures"]["student_failed"]) + int(raw["failures"]["grader_failed"])
    tech_fail_rate = (total_failed / total_trials) if total_trials > 0 else 0.0

    def _pp(val: Optional[float]) -> Optional[float]:
        return round(float(val) * 100.0, 4) if val is not None else None

    ci = raw["lift_ci95"]
    return {
        "available": True,
        "steps": steps,
        **raw,
        "lift_ab_pp": _pp(raw["lift_ab"]),
        "lift_ba_pp": _pp(raw["lift_ba"]),
        "lift_pp": _pp(raw["lift"]),
        "lift_ci95_pp": [_pp(ci[0]), _pp(ci[1])] if ci is not None else None,
        "tech_failure_rate": round(tech_fail_rate, 6),
        "tech_failure_stop_triggered": tech_fail_rate > TECH_FAIL_STOP_THRESHOLD,
    }


def summarize_smoke_run(
    *,
    step_audit_rows: Sequence[Mapping[str, Any]],
    lesson_rows: Sequence[Mapping[str, Any]],
    trainer_log_text: str = "",
    expected_steps: Optional[int] = None,
) -> dict[str, Any]:
    """Compute all Stage 1 empirical metrics + 3 offline reward diagnostics."""
    step0_rows = [r for r in step_audit_rows if r.get("event") == "step0_lora_init"]
    ckpt_rows = [r for r in step_audit_rows if r.get("event") == "lora_ckpt_save_load_verify"]
    update_rows = [r for r in step_audit_rows if r.get("event") == "step_update_audit"]
    update_rows.sort(key=lambda r: int(r.get("step", 0)))

    log_timings = parse_trainer_log_timings(trainer_log_text) if trainer_log_text else {}

    step_s_list = [float(r["timing_step_s"]) for r in update_rows if r.get("timing_step_s") is not None]
    if not step_s_list and log_timings.get("timing_s/step"):
        step_s_list = list(log_timings["timing_s/step"])

    gen_s_list = [float(r["timing_gen_s"]) for r in update_rows if r.get("timing_gen_s") is not None]
    if not gen_s_list and log_timings.get("timing_s/gen"):
        gen_s_list = list(log_timings["timing_s/gen"])

    upd_s_list = [float(r["timing_update_actor_s"]) for r in update_rows if r.get("timing_update_actor_s") is not None]
    if not upd_s_list and log_timings.get("timing_s/update_actor"):
        upd_s_list = list(log_timings["timing_s/update_actor"])

    rew_s_list = [float(r["timing_reward_s"]) for r in update_rows if r.get("timing_reward_s") is not None]
    if not rew_s_list and log_timings.get("timing_s/reward"):
        rew_s_list = list(log_timings["timing_s/reward"])

    mean_step_s = (sum(step_s_list) / len(step_s_list)) if step_s_list else None
    max_step_s = max(step_s_list) if step_s_list else None
    mean_gen_s = (sum(gen_s_list) / len(gen_s_list)) if gen_s_list else None
    mean_upd_s = (sum(upd_s_list) / len(upd_s_list)) if upd_s_list else None
    mean_rew_s = (sum(rew_s_list) / len(rew_s_list)) if rew_s_list else None

    train_to_gen_ratio = (
        round(mean_upd_s / mean_gen_s, 4)
        if (mean_upd_s is not None and mean_gen_s is not None and mean_gen_s > 0.0)
        else None
    )

    lesson_walls = [float(r["lesson_wall_s"]) for r in lesson_rows if r.get("lesson_wall_s") is not None]
    lesson_wall_dist = _dist_summary(lesson_walls)

    est_stage2_h = round((STAGE2_STEPS * mean_step_s) / 3600.0, 3) if mean_step_s is not None else None
    est_stage2_max_h = round((STAGE2_STEPS * max_step_s) / 3600.0, 3) if max_step_s is not None else None
    gen_plus_rew_s = (
        (mean_gen_s + (mean_rew_s or 0.0))
        if mean_gen_s is not None
        else (mean_step_s * 0.8 if mean_step_s is not None else None)
    )
    est_stage3_h = (
        round(((STAGE3_LESSONS / LESSONS_PER_STEP) * gen_plus_rew_s) / 3600.0, 3)
        if gen_plus_rew_s is not None
        else None
    )
    est_total_h = (
        round(est_stage2_h + est_stage3_h, 3)
        if (est_stage2_h is not None and est_stage3_h is not None)
        else None
    )

    n_lessons = len(lesson_rows)
    cat_counts = {
        "ok": 0,
        "teaching_only": 0,
        "leak_only": 0,
        "both": 0,
        "student_unclosed_tag": 0,
    }
    raw_all: list[float] = []
    raw_ok: list[float] = []
    raw_rej: list[float] = []
    judge_calls_total = 0
    judge_failed_total = 0
    judge_parse_failed_total = 0
    judge_tech_failed_total = 0
    for r in lesson_rows:
        cat = str(r.get("reject_category") or "ok")
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        judge_calls_total += int(r.get("judge_calls") or 0)
        judge_failed_total += int(r.get("judge_failed") or 0)
        judge_parse_failed_total += int(r.get("judge_parse_failed") or 0)
        judge_tech_failed_total += int(r.get("judge_tech_failed") or 0)
        rs = r.get("raw_score")
        if rs is not None:
            f = float(rs)
            raw_all.append(f)
            if cat == "ok":
                raw_ok.append(f)
            else:
                raw_rej.append(f)

    judge_rejected_count = cat_counts["teaching_only"] + cat_counts["leak_only"] + cat_counts["both"]
    student_unclosed_tag_count = cat_counts["student_unclosed_tag"]
    n_rejected = n_lessons - cat_counts["ok"]
    judge_rejected_rate = (judge_rejected_count / n_lessons) if n_lessons > 0 else 0.0
    student_unclosed_tag_rate = (student_unclosed_tag_count / n_lessons) if n_lessons > 0 else 0.0
    overall_reject_rate = (n_rejected / n_lessons) if n_lessons > 0 else 0.0
    reject_rate_stop = overall_reject_rate > REJECT_RATE_STOP_THRESHOLD

    last_step = update_rows[-1] if update_rows else {}
    last_kl = last_step.get("actor_kl_loss")
    last_clip = last_step.get("actor_pg_clipfrac")
    if last_kl is not None and last_clip is not None:
        if float(last_kl) < KL_LR_BUMP_THRESHOLD and float(last_clip) < CLIPFRAC_LR_BUMP_THRESHOLD:
            stage2_lr_rec = "2e-5"
        else:
            stage2_lr_rec = "5e-6"
    else:
        stage2_lr_rec = "pending_metrics"

    diag = compute_reward_diagnostics(lesson_rows, expected_steps=expected_steps)

    return {
        "steps_completed": len(update_rows),
        "step0_lora_identity_ok": bool(step0_rows and step0_rows[0].get("sft_identity_ok")),
        "per_step_sync": [
            {
                "step": int(r.get("step", 0)),
                "lora_tensors_changed": r.get("lora_tensors_changed"),
                "max_l2_delta": r.get("max_l2_delta"),
                "rollout_probs_diff_mean": r.get("rollout_probs_diff_mean"),
                "rollout_probs_diff_max": r.get("rollout_probs_diff_max"),
                "actor_kl_loss": r.get("actor_kl_loss"),
                "actor_pg_clipfrac": r.get("actor_pg_clipfrac"),
            }
            for r in update_rows
        ],
        "timing": {
            "step_seconds": [round(x, 2) for x in step_s_list],
            "mean_step_s": round(mean_step_s, 2) if mean_step_s is not None else None,
            "max_step_s": round(max_step_s, 2) if max_step_s is not None else None,
            "mean_gen_s": round(mean_gen_s, 2) if mean_gen_s is not None else None,
            "mean_update_actor_s": round(mean_upd_s, 2) if mean_upd_s is not None else None,
            "train_to_gen_ratio": train_to_gen_ratio,
            "lesson_wall_s": lesson_wall_dist,
            "est_stage2_hours": est_stage2_h,
            "est_stage2_conservative_hours": est_stage2_max_h,
            "est_stage3_hours": est_stage3_h,
            "est_total_hours": est_total_h,
        },
        "gating": {
            "n_lessons": n_lessons,
            "counts": cat_counts,
            "judge_rejected_count": judge_rejected_count,
            "judge_rejected_rate": round(judge_rejected_rate, 6),
            "student_unclosed_tag_count": student_unclosed_tag_count,
            "student_unclosed_tag_rate": round(student_unclosed_tag_rate, 6),
            "total_rejected_count": n_rejected,
            "overall_reject_rate": round(overall_reject_rate, 6),
            "teaching_only_rate": round(cat_counts["teaching_only"] / n_lessons, 6) if n_lessons else 0.0,
            "leak_only_rate": round(cat_counts["leak_only"] / n_lessons, 6) if n_lessons else 0.0,
            "both_reject_rate": round(cat_counts["both"] / n_lessons, 6) if n_lessons else 0.0,
            "reject_rate_stop_triggered": reject_rate_stop,
            "judge_calls_total": judge_calls_total,
            "judge_failed_total": judge_failed_total,
            "judge_parse_failed_total": judge_parse_failed_total,
            "judge_tech_failed_total": judge_tech_failed_total,
            "judge_skipped_lessons": student_unclosed_tag_count,
            "raw_score_all": _dist_summary(raw_all),
            "raw_score_ok": _dist_summary(raw_ok),
            "raw_score_rejected": _dist_summary(raw_rej),
        },
        "reward_diagnostics": diag,
        "stage2_lr_recommendation": stage2_lr_rec,
        "ray_object_store": ({"configured_object_store_memory_bytes": step0_rows[0].get("configured_object_store_memory_bytes"), "actual_cluster_object_store_memory_bytes": step0_rows[0].get("actual_cluster_object_store_memory_bytes")} if step0_rows and step0_rows[0].get("configured_object_store_memory_bytes") is not None else None),
        "lora_ckpt_verify": ckpt_rows[-1] if ckpt_rows else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize T-074 Stage 1/2 run + 3 reward diagnostics")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=None, help="Expected steps (3 for smoke, 16 for short train)")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    audit_path = args.work_dir / "t074_step_audit.jsonl"
    lessons_path = args.work_dir / "transcripts" / "t074_lessons.jsonl"
    log_path = args.work_dir / "trainer.log"

    audit_rows = [
        json.loads(line)
        for line in (audit_path.read_text(encoding="utf-8").splitlines() if audit_path.is_file() else [])
        if line.strip()
    ]
    lesson_rows = [
        json.loads(line)
        for line in (lessons_path.read_text(encoding="utf-8").splitlines() if lessons_path.is_file() else [])
        if line.strip()
    ]
    log_text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.is_file() else ""

    summary = summarize_smoke_run(
        step_audit_rows=audit_rows,
        lesson_rows=lesson_rows,
        trainer_log_text=log_text,
        expected_steps=args.steps,
    )
    out_path = args.out_json or (args.work_dir / "t074_smoke_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    t = summary["timing"]
    g = summary["gating"]
    d = summary["reward_diagnostics"]
    print(f"summary_json: {out_path}")
    print(f"steps_completed: {summary['steps_completed']}")
    print(f"step0_lora_identity_ok: {summary['step0_lora_identity_ok']}")
    print(f"mean_step_s: {t['mean_step_s']}")
    print(f"max_lesson_s: {t['lesson_wall_s']['max']}")
    print(f"train_to_gen_ratio: {t['train_to_gen_ratio']}")
    print(f"est_stage2_hours: {t['est_stage2_hours']}")
    print(f"est_stage3_hours: {t['est_stage3_hours']}")
    print(f"est_total_hours: {t['est_total_hours']}")
    print(f"judge_rejected_count: {g['judge_rejected_count']}")
    print(f"judge_rejected_rate: {g['judge_rejected_rate']}")
    print(f"student_unclosed_tag_count: {g['student_unclosed_tag_count']}")
    print(f"student_unclosed_tag_rate: {g['student_unclosed_tag_rate']}")
    print(f"total_rejected_count: {g['total_rejected_count']}")
    print(f"overall_reject_rate: {g['overall_reject_rate']}")
    print(f"reject_rate_stop_triggered: {g['reject_rate_stop_triggered']}")
    print(f"stage2_lr_recommendation: {summary['stage2_lr_recommendation']}")
    rc_obj = summary.get("ray_object_store") or {}
    if rc_obj:
        print(f"ray_object_store_configured_bytes: {rc_obj.get('configured_object_store_memory_bytes')}")
        print(f"ray_object_store_actual_bytes: {rc_obj.get('actual_cluster_object_store_memory_bytes')}")
    lv = summary.get("lora_ckpt_verify") or {}
    if lv:
        print(f"lora_ckpt_save_method: {lv.get('save_method')}")
        print(f"lora_ckpt_reload_exact_match: {lv.get('reload_exact_match')}")
        print(f"lora_ckpt_max_abs_diff: {lv.get('max_abs_diff')}")
        print(f"lora_ckpt_adapter_bytes: {lv.get('adapter_bytes')}")
        print(f"lora_ckpt_total_bytes: {lv.get('total_ckpt_bytes')}")
        print(f"lora_ckpt_full_model_shards: {lv.get('full_model_shards_found')}")
    print(f"diag_available: {d.get('available')}")
    if d.get("available"):
        print(f"diag_usable_groups: {d['usable_groups']}/{d['groups']}")
        print(f"diag_failures: {json.dumps(d['failures'], sort_keys=True)}")
        print(f"diag_tech_failure_rate: {d['tech_failure_rate']}")
        print(f"diag_tech_failure_stop: {d['tech_failure_stop_triggered']}")
        print(f"diag_lift_ab_pp: {d['lift_ab_pp']}")
        print(f"diag_lift_ba_pp: {d['lift_ba_pp']}")
        print(f"diag_lift_pp: {d['lift_pp']}")
        print(f"diag_lift_ci95_pp: {d['lift_ci95_pp']}")
        print(f"diag_lift_signs: {d['lift_signs']}")
        print(f"diag_kinds: {json.dumps(d['kinds'], sort_keys=True)}")
        print(f"diag_rank_changed_groups: {d['rank_changed_groups']}")
        print(f"diag_pos_new_lost: {d['positive']}/{d['new_positive']}/{d['lost_positive']}")
        print(f"diag_mean_abs_gate_delta: {d['mean_abs_gate_delta']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
