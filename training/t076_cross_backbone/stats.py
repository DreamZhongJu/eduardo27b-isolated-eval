"""T-076 statistical analysis, strict raw-record reconciliation, process metrics, and cost/latency tables.

Rework 2 guarantees:
  - Technical failures (any slot with `final_valid=False` / `tech_failed=True`, or any sample with
    `tech_failed=True` or `correct is None`) MUST fail closure (`closed_ok=False`) even when
    cumulative failure rate is below 1%.
  - When `closed_ok=False`, paired comparisons are blocked (`comparable_results_valid=False`) so
    incomplete/failed grading NEVER produces publishable comparisons.
  - A failed or missing classroom judgment, or missing start/end times, also fails closure.
  - Cumulative failure history (`history_calls`, `history_failures`, `history_retries`) is
    preserved across retries and resumes (never reset to zero after a successful retry).
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from decimal import Decimal
import math
import random
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.stats import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    MAX_TECH_FAIL_RATE,
    _percentile,
    classify_ci,
    compute_phase2_five_rates,
)
from training.t076_cross_backbone.arm_configs import T076_ALL_ARMS

# 4-arm only scheduled comparisons (Inbox #8, 2026-12-28: no cross-gen, no DiD)
T076_SCHEDULED_COMPARISONS: tuple[tuple[str, str, str, str], ...] = (
    ("C3 - A4", "主对照(同基座系统)", "C3", "A4"),
    ("C3 - C1", "主对照(完整提示增益)", "C3", "C1"),
    ("C2 - C1", "收尾贡献", "C2", "C1"),
    ("C3 - C2", "其余策略增量", "C3", "C2"),
    ("A4 - C1", "官方相对基座", "A4", "C1"),
)

T076_EXPLORATORY_DID = None


def _summary_stats(vals: Sequence[float], total_n: int = 0) -> dict[str, Any]:
    clean = sorted(float(v) for v in vals if v is not None and not math.isnan(float(v)))
    missing_n = max(0, int(total_n) - len(clean)) if total_n > 0 else 0
    if not clean:
        return {"valid_n": 0, "missing_n": missing_n, "mean": None, "median": None, "p95": None}
    return {
        "valid_n": len(clean),
        "missing_n": missing_n,
        "mean": round(sum(clean) / len(clean), 4),
        "median": round(_percentile(clean, 0.50), 4),
        "p95": round(_percentile(clean, 0.95), 4),
    }


def reconcile_slots_and_posttest(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_problem_ids: Sequence[str],
    expected_arms: Sequence[str] = T076_ALL_ARMS,
    rollouts_per_problem: int = 4,
    expected_hw_keys_by_problem: Optional[Mapping[str, Sequence[str]]] = None,
    k_samples: int = 16,
    arm_history_override: Optional[Mapping[str, Mapping[str, Any]]] = None,
    strict_record_fields: bool = True,
) -> dict[str, Any]:
    """Reconcile RAW records BEFORE dedup/overwrite; reject any terminal failure or missing valid grading."""
    expected_slots: set[tuple[str, str, int]] = set()
    for pid in expected_problem_ids:
        for arm in expected_arms:
            for ridx in range(int(rollouts_per_problem)):
                expected_slots.add((str(pid), str(arm), int(ridx)))

    seen_slots: dict[tuple[str, str, int], int] = {}
    duplicate_slots: list[tuple[str, str, int]] = []
    unexpected_slots: list[tuple[str, str, int]] = []
    out_of_order_count = 0
    prev_sort_key: Optional[tuple[str, str, int]] = None

    missing_posttest_blocks: list[str] = []
    missing_hw_samples: list[str] = []
    duplicate_hw_samples: list[str] = []
    unexpected_hw_keys: list[str] = []
    terminal_tech_failed_samples: list[str] = []
    terminal_failed_slots: list[str] = []
    dialogue_judge_failed_slots: list[str] = []
    missing_solve_slots: list[str] = []
    missing_timing_slots: list[str] = []
    observed_valid_posttest_attempts = 0
    planned_posttest_attempts = 0
    if expected_hw_keys_by_problem is not None:
        for pid in expected_problem_ids:
            n_hw = len(expected_hw_keys_by_problem.get(str(pid), ()))
            planned_posttest_attempts += n_hw * len(expected_arms) * int(rollouts_per_problem) * int(k_samples)

    arm_calls: dict[str, int] = {a: 0 for a in expected_arms}
    arm_failures: dict[str, int] = {a: 0 for a in expected_arms}
    arm_raw_failures: dict[str, int] = {a: 0 for a in expected_arms}
    arm_rescued: dict[str, int] = {a: 0 for a in expected_arms}
    arm_retries: dict[str, int] = {a: 0 for a in expected_arms}
    arm_rescued_by_kind: dict[str, Counter[str]] = {a: Counter() for a in expected_arms}

    for rec in records:
        pid = str(rec.get("problem_id", ""))
        arm = str(rec.get("arm_id", ""))
        ridx = int(rec.get("rollout_idx", -1))
        slot = (pid, arm, ridx)

        if prev_sort_key is not None and slot < prev_sort_key:
            out_of_order_count += 1
        prev_sort_key = slot

        seen_slots[slot] = seen_slots.get(slot, 0) + 1
        if seen_slots[slot] > 1:
            duplicate_slots.append(slot)
        if slot not in expected_slots:
            unexpected_slots.append(slot)

        # Track terminal slot failure even if fail_rate < 1%
        is_slot_term_fail = (
            bool(rec.get("tech_failed", False))
            or bool(rec.get("dialogue_tech_failed", False))
            or (rec.get("final_valid") is False)
        )
        if is_slot_term_fail:
            terminal_failed_slots.append(f"{pid}|{arm}|{ridx}")

        # A failed or missing classroom judgment is a missing item, never "not solved"
        if bool(rec.get("dialogue_grader_tech_failed", False)):
            dialogue_judge_failed_slots.append(f"{pid}|{arm}|{ridx}")
        if strict_record_fields:
            if not isinstance(rec.get("ever_solved"), bool):
                missing_solve_slots.append(f"{pid}|{arm}|{ridx}")
            if not (rec.get("started_utc") and rec.get("ended_utc") and isinstance(rec.get("elapsed_s"), (int, float))):
                missing_timing_slots.append(f"{pid}|{arm}|{ridx}")

        if arm in arm_calls:
            arm_calls[arm] += int(rec.get("history_calls", rec.get("calls", 0)))
            ff = int(rec.get("history_final_failures", rec.get("history_failures", rec.get("final_failures", rec.get("failures", 0)))))
            rf = int(rec.get("history_raw_attempt_failures", rec.get("raw_attempt_failures", ff)))
            rs = int(rec.get("history_rescued_retries", rec.get("rescued_retries", 0)))
            arm_failures[arm] += ff
            arm_raw_failures[arm] += max(rf, ff)
            arm_rescued[arm] += rs
            arm_retries[arm] += int(rec.get("history_retries", rec.get("retries", 0)))
            arm_rescued_by_kind[arm].update(rec.get("rescued_by_kind") or {})

        if expected_hw_keys_by_problem is not None and pid in expected_hw_keys_by_problem:
            exp_hws = list(expected_hw_keys_by_problem[pid])
            exp_hw_set = set(exp_hws)
            pt_samples = rec.get("posttest_samples")
            if not isinstance(pt_samples, Mapping):
                missing_posttest_blocks.append(f"{pid}|{arm}|{ridx}")
                for hw_key in exp_hws:
                    for req_sidx in range(int(k_samples)):
                        missing_hw_samples.append(f"{pid}|{arm}|{ridx}|{hw_key}|{req_sidx}")
            else:
                for actual_hw in pt_samples.keys():
                    if str(actual_hw) not in exp_hw_set:
                        unexpected_hw_keys.append(f"{pid}|{arm}|{ridx}|{actual_hw}")
                for hw_key in exp_hws:
                    s_list = pt_samples.get(hw_key)
                    if not isinstance(s_list, Sequence) or isinstance(s_list, (str, bytes)):
                        for req_sidx in range(int(k_samples)):
                            missing_hw_samples.append(f"{pid}|{arm}|{ridx}|{hw_key}|{req_sidx}")
                        continue
                    seen_sidx: set[int] = set()
                    for item in s_list:
                        if not isinstance(item, Mapping):
                            unexpected_hw_keys.append(f"{pid}|{arm}|{ridx}|{hw_key}|bad_item")
                            continue
                        sidx = int(item.get("sample_idx", -1))
                        if sidx in seen_sidx:
                            duplicate_hw_samples.append(f"{pid}|{arm}|{ridx}|{hw_key}|{sidx}")
                        elif 0 <= sidx < int(k_samples):
                            seen_sidx.add(sidx)
                            if bool(item.get("tech_failed", False)) or (
                                "correct" in item and not isinstance(item.get("correct"), bool)
                            ):
                                terminal_tech_failed_samples.append(f"{pid}|{arm}|{ridx}|{hw_key}|{sidx}")
                            else:
                                observed_valid_posttest_attempts += 1
                        else:
                            unexpected_hw_keys.append(f"{pid}|{arm}|{ridx}|{hw_key}|bad_sidx:{sidx}")
                    for req_sidx in range(int(k_samples)):
                        if req_sidx not in seen_sidx:
                            missing_hw_samples.append(f"{pid}|{arm}|{ridx}|{hw_key}|{req_sidx}")

    missing_slots = sorted(expected_slots - set(seen_slots.keys()))
    if expected_hw_keys_by_problem is not None:
        for pid, arm, ridx in missing_slots:
            for hw_key in expected_hw_keys_by_problem.get(pid, ()):
                for req_sidx in range(int(k_samples)):
                    missing_hw_samples.append(f"{pid}|{arm}|{ridx}|{hw_key}|{req_sidx}")

    arm_fail_rates: dict[str, dict[str, Any]] = {}
    exceeded_fail_rate_arms: list[str] = []
    rate_dec = Decimal(str(MAX_TECH_FAIL_RATE))
    for arm in expected_arms:
        if arm_history_override and arm in arm_history_override:
            c = int(arm_history_override[arm].get("calls", 0))
            f = int(arm_history_override[arm].get("final_failures", arm_history_override[arm].get("failures", 0)))
            rf = max(int(arm_history_override[arm].get("raw_attempt_failures", f)), f)
            rs = int(arm_history_override[arm].get("rescued_retries", 0))
            rt = int(arm_history_override[arm].get("retries", 0))
            by_kind = dict(arm_history_override[arm].get("rescued_by_kind") or {})
        else:
            c = arm_calls[arm]
            f = arm_failures[arm]
            rf = arm_raw_failures[arm]
            rs = arm_rescued[arm]
            rt = arm_retries[arm]
            by_kind = dict(arm_rescued_by_kind[arm])
        rate = (f / c) if c > 0 else 0.0
        # T-088 end-of-stage strict 1% check on final_failures (Decimal exactness)
        exceeded = (Decimal(f) > Decimal(c) * rate_dec) if c > 0 else (f > 0)
        if exceeded:
            exceeded_fail_rate_arms.append(arm)
        arm_fail_rates[arm] = {
            "fail_rate_policy": "t088_hybrid",
            "calls": c,
            "failures": f,
            "final_failures": f,
            "raw_attempt_failures": rf,
            "rescued_retries": rs,
            "retries": rt,
            "rescued_by_kind": by_kind,
            "fail_rate": round(rate, 6),
            "exceeds_1pct_limit": exceeded,
        }

    closed_ok = (
        len(missing_slots) == 0
        and len(duplicate_slots) == 0
        and len(unexpected_slots) == 0
        and len(missing_posttest_blocks) == 0
        and len(missing_hw_samples) == 0
        and len(duplicate_hw_samples) == 0
        and len(unexpected_hw_keys) == 0
        and len(terminal_tech_failed_samples) == 0
        and len(terminal_failed_slots) == 0
        and len(dialogue_judge_failed_slots) == 0
        and len(missing_solve_slots) == 0
        and len(missing_timing_slots) == 0
        and len(exceeded_fail_rate_arms) == 0
        and (
            expected_hw_keys_by_problem is None
            or observed_valid_posttest_attempts == planned_posttest_attempts
        )
    )
    return {
        "closed_ok": closed_ok,
        "raw_records_count": len(records),
        "expected_slots": len(expected_slots),
        "observed_unique_slots": len(seen_slots),
        "missing_slots_count": len(missing_slots),
        "missing_slots_sample": [list(x) for x in missing_slots[:10]],
        "duplicate_slots_count": len(duplicate_slots),
        "duplicate_slots_sample": [list(x) for x in duplicate_slots[:10]],
        "unexpected_slots_count": len(unexpected_slots),
        "out_of_order_transitions": out_of_order_count,
        "missing_posttest_blocks_count": len(missing_posttest_blocks),
        "missing_hw_samples_count": len(missing_hw_samples),
        "duplicate_hw_samples_count": len(duplicate_hw_samples),
        "unexpected_hw_keys_count": len(unexpected_hw_keys),
        "terminal_tech_failed_samples_count": len(terminal_tech_failed_samples),
        "terminal_failed_slots_count": len(terminal_failed_slots),
        "dialogue_judge_failed_slots_count": len(dialogue_judge_failed_slots),
        "missing_solve_slots_count": len(missing_solve_slots),
        "missing_timing_slots_count": len(missing_timing_slots),
        "planned_posttest_attempts": planned_posttest_attempts,
        "observed_posttest_attempts": observed_valid_posttest_attempts,
        "arm_tech_failure_summary": arm_fail_rates,
        "exceeded_fail_rate_arms": exceeded_fail_rate_arms,
    }


def _compute_problem_arm_means(
    records: Sequence[Mapping[str, Any]],
    metric_key: str,
) -> dict[str, dict[str, float]]:
    buckets: dict[str, dict[str, list[float]]] = {}
    for rec in records:
        if rec.get("final_valid") is False or bool(rec.get("tech_failed", False)):
            continue
        val = rec.get(metric_key)
        if val is None:
            continue
        arm = str(rec["arm_id"])
        pid = str(rec["problem_id"])
        buckets.setdefault(arm, {}).setdefault(pid, []).append(float(val))
    return {
        arm: {pid: sum(vs) / len(vs) for pid, vs in pmap.items()}
        for arm, pmap in buckets.items()
    }


def compute_shared_paired_bootstrap(
    records: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "tiered_gw",
    arms: Sequence[str] = T076_ALL_ARMS,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    pmap_by_arm = _compute_problem_arm_means(records, metric_key)
    present_arms = [a for a in arms if a in pmap_by_arm and pmap_by_arm[a]]
    if not present_arms:
        return {"metric": metric_key, "common_problems": 0, "comparisons": [], "did": None}

    common_pids = sorted(set.intersection(*(set(pmap_by_arm[a].keys()) for a in present_arms)))
    n = len(common_pids)
    if n == 0:
        return {"metric": metric_key, "common_problems": 0, "comparisons": [], "did": None}

    rng = random.Random(int(seed))
    draws_idx: list[list[int]] = [[rng.randrange(n) for _ in range(n)] for _ in range(int(n_draws))]
    arm_vecs: dict[str, list[float]] = {
        a: [pmap_by_arm[a][pid] for pid in common_pids] for a in present_arms
    }

    def _boot_diff_pp(vec_diff: Sequence[float]) -> dict[str, Any]:
        pt = (sum(vec_diff) / n) * 100.0
        boot_vals = sorted((sum(vec_diff[idx] for idx in idxs) / n) * 100.0 for idxs in draws_idx)
        lo = _percentile(boot_vals, 0.025)
        hi = _percentile(boot_vals, 0.975)
        return {
            "point_pp": round(pt, 4),
            "ci95_low_pp": round(lo, 4),
            "ci95_high_pp": round(hi, 4),
            "direction": classify_ci(lo, hi),
            "n_problems": n,
        }

    comparisons: list[dict[str, Any]] = []
    for label, tier, a, b in T076_SCHEDULED_COMPARISONS:
        if a in arm_vecs and b in arm_vecs:
            diff_vec = [arm_vecs[a][i] - arm_vecs[b][i] for i in range(n)]
            comparisons.append(
                {
                    "label": label,
                    "tier": tier,
                    "arm_a": a,
                    "arm_b": b,
                    **_boot_diff_pp(diff_vec),
                }
            )

    did_out: Optional[dict[str, Any]] = None  # Disabled in 4-arm mode (Inbox #8)

    return {
        "metric": metric_key,
        "common_problems": n,
        "bootstrap_draws": int(n_draws),
        "bootstrap_seed": int(seed),
        "comparisons": comparisons,
        "did": did_out,
    }


def compute_per_arm_process_and_cost(
    records: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = T076_ALL_ARMS,
) -> dict[str, dict[str, Any]]:
    by_arm: dict[str, list[Mapping[str, Any]]] = {a: [] for a in arms}
    for rec in records:
        a = str(rec.get("arm_id", ""))
        if a in by_arm:
            by_arm[a].append(rec)

    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        recs = by_arm[arm]
        n_cls = len(recs)
        outcomes: dict[str, Any] = {}
        for mk in (
            "tiered_gw",
            "tiered_pre_acc",
            "tiered_post_acc",
            "eduardo_g",
            "eduardo_pre_acc",
            "eduardo_post_acc",
        ):
            pm = _compute_problem_arm_means(recs, mk).get(arm, {})
            outcomes[mk] = round(sum(pm.values()) / len(pm), 6) if pm else None
            outcomes[f"{mk}_n_problems"] = len(pm)

        p2 = compute_phase2_five_rates(recs) if recs else {}
        valid_solve_recs = [r for r in recs if isinstance(r.get("ever_solved"), bool)]
        missing_solve_cnt = len(recs) - len(valid_solve_recs)
        solved_cls = sum(1 for r in valid_solve_recs if r["ever_solved"] is True)
        hit_10 = sum(1 for r in recs if bool(r.get("hit_10") or r.get("hit_10_turns") or r.get("finish_reason") == "max_teacher_turns"))
        budget_exh = sum(1 for r in recs if bool(r.get("truncated_seq") or r.get("finish_reason") == "context_length"))
        limit_union = sum(
            1
            for r in recs
            if bool(r.get("hit_10") or r.get("hit_10_turns") or r.get("finish_reason") == "max_teacher_turns")
            or bool(r.get("truncated_seq") or r.get("finish_reason") == "context_length")
        )
        total_t_turns = sum(int(r.get("tutor_turns", r.get("teacher_turns", 0))) for r in recs)
        total_blank_turns = sum(int(r.get("blanked_turns", 0)) for r in recs)
        cls_with_blank = sum(1 for r in recs if int(r.get("blanked_turns", 0)) > 0)
        leak_cls = sum(1 for r in recs if bool(r.get("leak_gate_flagged")))
        student_view_leak_turns = sum(int((r.get("student_view_isolation") or {}).get("leak_count", 0)) for r in recs)
        raw_vis_tag_turns = sum(int((r.get("student_view_isolation") or {}).get("raw_visible_leak_count", 0)) for r in recs)
        raw_vis_tag_cls = sum(1 for r in recs if int((r.get("student_view_isolation") or {}).get("raw_visible_leak_count", 0)) > 0)
        mem_parse_turns = sum(int(r.get("a6_memory_parse_turns", 0)) for r in recs)

        t_prompt, t_comp, t_vis, t_think, t_cached = [], [], [], [], []
        t_lat, s_lat, s_int_lat, s_pt_lat, j_lat = [], [], [], [], []
        t_sources = {"native": 0, "offline_estimate": 0, "missing": 0}
        j_sources = {"native": 0, "offline_estimate": 0, "missing": 0}
        for r in recs:
            tel = r.get("telemetry") or {}
            tt = tel.get("teacher") or {}
            st = tel.get("student") or {}
            si = tel.get("student_interaction") or {}
            sp = tel.get("student_posttest") or {}
            jt = tel.get("judge") or {}
            if isinstance(tt.get("prompt_tokens_sum"), (int, float)):
                t_prompt.append(float(tt["prompt_tokens_sum"]))
            if isinstance(tt.get("completion_tokens_sum"), (int, float)):
                t_comp.append(float(tt["completion_tokens_sum"]))
            if isinstance(tt.get("cached_tokens_sum"), (int, float)):
                t_cached.append(float(tt["cached_tokens_sum"]))
            if isinstance(tel.get("teacher_visible_tokens"), (int, float)):
                t_vis.append(float(tel["teacher_visible_tokens"]))
            if isinstance(tel.get("teacher_thinking_tokens"), (int, float)):
                t_think.append(float(tel["teacher_thinking_tokens"]))
            if isinstance(tt.get("latency_s_sum"), (int, float)):
                t_lat.append(float(tt["latency_s_sum"]))
            if isinstance(st.get("latency_s_sum"), (int, float)):
                s_lat.append(float(st["latency_s_sum"]))
            if isinstance(si.get("latency_s_sum"), (int, float)):
                s_int_lat.append(float(si["latency_s_sum"]))
            if isinstance(sp.get("latency_s_sum"), (int, float)):
                s_pt_lat.append(float(sp["latency_s_sum"]))
            if isinstance(jt.get("latency_s_sum"), (int, float)):
                j_lat.append(float(jt["latency_s_sum"]))
            for sk, sv in (tt.get("count_sources") or {}).items():
                t_sources[sk] = t_sources.get(sk, 0) + int(sv)
            for sk, sv in (jt.get("count_sources") or {}).items():
                j_sources[sk] = j_sources.get(sk, 0) + int(sv)

        out[arm] = {
            "n_classrooms": n_cls,
            "outcomes": outcomes,
            "process": {
                "example_solve_rate": round(solved_cls / len(valid_solve_recs), 6) if valid_solve_recs else None,
                "example_solve_den": len(valid_solve_recs),
                "example_solve_missing_count": missing_solve_cnt,
                "phase2_rates": p2,
                "hit_10_turns_count": hit_10,
                "budget_exhausted_count": budget_exh,
                "limit_union_count": limit_union,
                "empty_reply_teacher_turn_rate": round(total_blank_turns / total_t_turns, 6) if total_t_turns else None,
                "empty_reply_teacher_turn_den": total_t_turns,
                "empty_reply_classroom_rate": round(cls_with_blank / n_cls, 6) if n_cls else None,
                "empty_reply_classroom_den": n_cls,
                "leak_gate_descriptive_rate": round(leak_cls / n_cls, 6) if n_cls else None,
                "leak_gate_descriptive_den": n_cls,
                "student_view_leak_turns": student_view_leak_turns,
                "raw_visible_private_tag_turns": raw_vis_tag_turns,
                "raw_visible_private_tag_turn_rate": round(raw_vis_tag_turns / total_t_turns, 6) if total_t_turns else None,
                "raw_visible_private_tag_classroom_count": raw_vis_tag_cls,
                "a6_memory_parse_turns": mem_parse_turns,
                "a6_memory_parse_turn_rate": round(mem_parse_turns / total_t_turns, 6) if total_t_turns else None,
            },
            "cost_and_latency": {
                "teacher_prompt_tokens": _summary_stats(t_prompt, n_cls),
                "teacher_completion_tokens": _summary_stats(t_comp, n_cls),
                "teacher_visible_tokens": _summary_stats(t_vis, n_cls),
                "teacher_thinking_tokens": _summary_stats(t_think, n_cls),
                "teacher_cached_tokens": _summary_stats(t_cached, n_cls),
                "teacher_token_count_sources": t_sources,
                "judge_token_count_sources": j_sources,
                "teacher_latency_s": _summary_stats(t_lat, n_cls),
                "student_latency_s": _summary_stats(s_lat, n_cls),
                "student_interaction_latency_s": _summary_stats(s_int_lat, n_cls),
                "student_posttest_latency_s": _summary_stats(s_pt_lat, n_cls),
                "judge_latency_s": _summary_stats(j_lat, n_cls),
            },
        }
    return out


def compute_timing_report(
    records: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = T076_ALL_ARMS,
) -> dict[str, Any]:
    """Start/end times per slot, per-arm elapsed summary, and C3 vs A4 start gaps on the same (problem, rollout)."""
    slots = [
        {k: r.get(k) for k in ("problem_id", "arm_id", "rollout_idx", "started_utc", "ended_utc", "elapsed_s")}
        | {"segments": len(r.get("timing_segments") or [])}
        for r in records
        if r.get("started_utc") and r.get("ended_utc")
    ]
    starts = {
        (x["problem_id"], x["rollout_idx"], x["arm_id"]): datetime.fromisoformat(x["started_utc"]) for x in slots
    }
    gaps = [
        abs((t - starts[(pid, ridx, "A4")]).total_seconds())
        for (pid, ridx, arm), t in starts.items()
        if arm == "C3" and (pid, ridx, "A4") in starts
    ]
    return {
        "first_started_utc": min((x["started_utc"] for x in slots), default=None),
        "last_ended_utc": max((x["ended_utc"] for x in slots), default=None),
        "per_arm_elapsed_s": {
            a: _summary_stats([x["elapsed_s"] for x in slots if x["arm_id"] == a], sum(r.get("arm_id") == a for r in records))
            for a in arms
        },
        "c3_a4_start_gap_s": _summary_stats(gaps),
        "slots": slots,
    }


def compute_grading_and_memory_report(
    records: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = T076_ALL_ARMS,
) -> dict[str, dict[str, Any]]:
    """Where verdicts came from (rule / llm), and in which teacher turns the C3 memory block was injected."""
    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        recs = [r for r in records if r.get("arm_id") == arm]
        posttest = Counter(
            str(x.get("grade_source"))
            for r in recs for items in (r.get("posttest_samples") or {}).values() for x in items
        )
        classroom = Counter(str(t.get("source")) for r in recs for t in (r.get("dialogue_grade_turns") or []))
        lines = [list(r.get("injected_memory_lines_by_turn") or []) for r in recs]
        later = [n for x in lines for n in x[1:]]
        out[arm] = {
            "posttest_grade_sources": dict(sorted(posttest.items())),
            "classroom_grade_sources": dict(sorted(classroom.items())),
            "memory_turn1_injected": sum(1 for x in lines if x and x[0] > 0),
            "memory_turn2plus_turns": len(later),
            "memory_turn2plus_injected": sum(1 for n in later if n > 0),
            "memory_turn2plus_four_lines": sum(1 for n in later if n == 4),
        }
    return out


def compute_t076_full_report(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_problem_ids: Sequence[str],
    expected_arms: Sequence[str] = T076_ALL_ARMS,
    rollouts_per_problem: int = 4,
    expected_hw_keys_by_problem: Optional[Mapping[str, Sequence[str]]] = None,
    k_samples: int = 16,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    arm_history_override: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Build complete T-076 statistical & raw-record reconciliation summary."""
    recon = reconcile_slots_and_posttest(
        records,
        expected_problem_ids=expected_problem_ids,
        expected_arms=expected_arms,
        rollouts_per_problem=rollouts_per_problem,
        expected_hw_keys_by_problem=expected_hw_keys_by_problem,
        k_samples=k_samples,
        arm_history_override=arm_history_override,
    )
    per_arm = compute_per_arm_process_and_cost(records, arms=expected_arms)
    if recon["closed_ok"]:
        comparable_valid = True
        boot_tiered = compute_shared_paired_bootstrap(
            records, metric_key="tiered_gw", arms=expected_arms, n_draws=bootstrap_draws, seed=seed
        )
        boot_eduardo = compute_shared_paired_bootstrap(
            records, metric_key="eduardo_g", arms=expected_arms, n_draws=bootstrap_draws, seed=seed
        )
    else:
        comparable_valid = False
        blocked_obj = {
            "blocked": True,
            "reason": "reconciliation_not_closed",
            "comparisons": [],
            "did": None,
        }
        boot_tiered = {**blocked_obj, "metric": "tiered_gw"}
        boot_eduardo = {**blocked_obj, "metric": "eduardo_g"}

    return {
        "comparable_results_valid": comparable_valid,
        "reconciliation": recon,
        "per_arm": per_arm,
        "timing": compute_timing_report(records, arms=expected_arms),
        "grading_and_memory": compute_grading_and_memory_report(records, arms=expected_arms),
        "paired_bootstrap_tiered_gw": boot_tiered,
        "paired_bootstrap_eduardo_g": boot_eduardo,
    }
