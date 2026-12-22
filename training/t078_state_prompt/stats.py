"""T-078 statistical analysis, strict raw-record reconciliation, memory telemetry, and cost tables.

Pre-registered comparisons (T-078 v1, Inbox #2, joint spec T-076..T-079):
  - Primary   : B2M - B2  (`t078_B2M - t078_B2`)
  - Secondary : B2 - B1   (`t078_B2  - t078_B1`)
                B1 - A3   (`t078_B1  - A3`)
                A3 - A1   (`A3       - A1`)
                A6 - B2M  (`A6       - t078_B2M`)
  - System    : A6 - B2   (`A6       - t078_B2`)

Shared paired bootstrap by problem: 10,000 draws, seed=42, preserving all 6 arms in every draw.
Strict closure: any missing/duplicate slot, missing/incomplete 16-sample homework item,
missing author line, tampered score, terminal tech failure, >1% fail rate, or B2 injection > 0
forces `closed_ok=False` and `comparable_results_valid=False`.
"""
from __future__ import annotations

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
from training.t078_state_prompt.arm_configs import T078_ALL_ARMS, T078_DISPLAY_CODES
from training.t078_state_prompt.memory_and_rollout import compute_scores_from_posttest_samples

T078_PREREGISTERED_COMPARISONS: tuple[tuple[str, str, str, str], ...] = (
    ("B2M - B2", "主比较", "t078_B2M", "t078_B2"),
    ("B2 - B1", "次比较", "t078_B2", "t078_B1"),
    ("B1 - A3", "次比较", "t078_B1", "A3"),
    ("A3 - A1", "次比较", "A3", "A1"),
    ("A6 - B2M", "次比较", "A6", "t078_B2M"),
    ("A6 - B2", "系统差另列", "A6", "t078_B2"),
)

T078_METRIC_KEYS: tuple[str, ...] = (
    "tiered_gw",
    "eduardo_g",
    "tiered_pre_acc",
    "tiered_post_acc",
    "eduardo_pre_acc",
    "eduardo_post_acc",
)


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


def reconcile_t078_records(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_problem_ids: Sequence[str],
    expected_arms: Sequence[str] = T078_ALL_ARMS,
    rollouts_per_problem: int = 4,
    expected_hw_keys_by_problem: Optional[Mapping[str, Sequence[str]]] = None,
    problems_by_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
    k_samples: int = 16,
    arm_history_override: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Reconcile RAW records BEFORE dedup/overwrite; verify 16 attempts, author line, exact G/W, and B2=0 injection."""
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
    missing_author_line_slots: list[str] = []
    score_mismatch_slots: list[str] = []
    terminal_tech_failed_samples: list[str] = []
    terminal_failed_slots: list[str] = []
    b2_injection_violations: list[str] = []

    observed_valid_sb_attempts = 0
    observed_valid_auth_attempts = 0
    planned_sb_attempts = 0
    planned_auth_attempts = 0
    if expected_hw_keys_by_problem is not None:
        for pid in expected_problem_ids:
            hks = list(expected_hw_keys_by_problem.get(str(pid), ()))
            n_sb = sum(1 for k in hks if k.startswith("sb::"))
            n_au = sum(1 for k in hks if k.startswith("auth::"))
            planned_sb_attempts += n_sb * len(expected_arms) * int(rollouts_per_problem) * int(k_samples)
            planned_auth_attempts += n_au * len(expected_arms) * int(rollouts_per_problem) * int(k_samples)

    arm_calls: dict[str, int] = {a: 0 for a in expected_arms}
    arm_failures: dict[str, int] = {a: 0 for a in expected_arms}
    arm_retries: dict[str, int] = {a: 0 for a in expected_arms}

    for rec in records:
        pid = str(rec.get("source_id") or rec.get("problem_id") or "")
        arm = str(rec.get("arm_id", ""))
        ridx = int(rec.get("rollout_idx", -1))
        slot = (pid, arm, ridx)
        slot_tag = f"{pid}|{arm}|r{ridx}"

        if prev_sort_key is not None and slot < prev_sort_key:
            out_of_order_count += 1
        prev_sort_key = slot

        seen_slots[slot] = seen_slots.get(slot, 0) + 1
        if seen_slots[slot] > 1:
            duplicate_slots.append(slot)
        if slot not in expected_slots:
            unexpected_slots.append(slot)

        if arm in arm_calls:
            arm_calls[arm] += int(rec.get("history_calls", rec.get("calls", 0)))
            arm_failures[arm] += int(rec.get("history_failures", rec.get("failures", 0)))
            arm_retries[arm] += int(rec.get("history_retries", rec.get("posttest_retries", 0)))

        # B2 zero-injection hard invariant
        mem_tel = rec.get("memory_telemetry")
        if arm == "t078_B2" and isinstance(mem_tel, Mapping):
            if int(mem_tel.get("turn2plus_actual_injected_turns", 0)) != 0:
                b2_injection_violations.append(slot_tag)

        if not bool(rec.get("final_valid", True)) or bool(rec.get("tech_failed", False)) or bool(rec.get("dialogue_tech_failed", False)):
            terminal_failed_slots.append(slot_tag)

        pt = rec.get("posttest_samples")
        if expected_hw_keys_by_problem is not None and pid in expected_hw_keys_by_problem:
            exp_hks = list(expected_hw_keys_by_problem[pid])
            if not isinstance(pt, Mapping):
                missing_posttest_blocks.append(slot_tag)
            else:
                has_auth_key = any(k.startswith("auth::") for k in pt.keys())
                if any(k.startswith("auth::") for k in exp_hks) and not has_auth_key:
                    missing_author_line_slots.append(slot_tag)

                for hk in pt.keys():
                    if hk not in exp_hks:
                        unexpected_hw_keys.append(f"{slot_tag}|{hk}")

                for hk in exp_hks:
                    items = pt.get(hk)
                    if not isinstance(items, Sequence):
                        missing_hw_samples.append(f"{slot_tag}|{hk}:missing_key")
                        if hk.startswith("auth::"):
                            missing_author_line_slots.append(f"{slot_tag}|{hk}")
                        continue
                    seen_sidx: set[int] = set()
                    for item in items:
                        if not isinstance(item, Mapping):
                            terminal_tech_failed_samples.append(f"{slot_tag}|{hk}:malformed")
                            continue
                        si = int(item.get("sample_idx", -1))
                        if si in seen_sidx:
                            duplicate_hw_samples.append(f"{slot_tag}|{hk}:s{si}")
                        seen_sidx.add(si)
                        if bool(item.get("tech_failed", False)) or not isinstance(item.get("correct"), bool):
                            terminal_tech_failed_samples.append(f"{slot_tag}|{hk}:s{si}")
                        elif 0 <= si < int(k_samples):
                            if hk.startswith("sb::"):
                                observed_valid_sb_attempts += 1
                            elif hk.startswith("auth::"):
                                observed_valid_auth_attempts += 1
                    missing_set = set(range(int(k_samples))) - seen_sidx
                    if missing_set:
                        missing_hw_samples.append(f"{slot_tag}|{hk}:missing_{sorted(missing_set)}")
                    if len(items) != int(k_samples):
                        missing_hw_samples.append(f"{slot_tag}|{hk}:len_{len(items)}_ne_{k_samples}")

                # Independent G/W & Eduardo-G score parity check when prob metadata is provided
                if problems_by_id is not None and pid in problems_by_id:
                    recomp = compute_scores_from_posttest_samples(
                        problems_by_id[pid], pt, k_samples=k_samples
                    )
                    if recomp["all_posttest_complete"]:
                        for mk in ("tiered_gw", "eduardo_g"):
                            exp_v = recomp.get(mk)
                            got_v = rec.get(mk)
                            if exp_v is None and got_v is None:
                                continue
                            if exp_v is None or got_v is None or abs(float(got_v) - float(exp_v)) > 1e-9:
                                score_mismatch_slots.append(f"{slot_tag}|{mk}")

    if arm_history_override:
        for a, st in arm_history_override.items():
            if a in arm_calls and isinstance(st, Mapping):
                arm_calls[a] = max(arm_calls[a], int(st.get("calls", 0)))
                arm_failures[a] = max(arm_failures[a], int(st.get("failures", 0)))
                arm_retries[a] = max(arm_retries[a], int(st.get("retries", 0)))

    missing_slots = sorted(expected_slots - set(seen_slots.keys()))
    per_arm_fail_rate: dict[str, dict[str, Any]] = {}
    any_arm_over_1pct = False
    for a in expected_arms:
        c = arm_calls[a]
        f = arm_failures[a]
        rate = (f / float(c)) if c > 0 else 0.0
        over = rate > MAX_TECH_FAIL_RATE
        if over:
            any_arm_over_1pct = True
        per_arm_fail_rate[a] = {
            "calls": c,
            "failures": f,
            "retries": arm_retries[a],
            "fail_rate": round(rate, 6),
            "exceeds_1pct": over,
        }

    closed_ok = (
        len(missing_slots) == 0
        and len(duplicate_slots) == 0
        and len(unexpected_slots) == 0
        and len(missing_posttest_blocks) == 0
        and len(missing_hw_samples) == 0
        and len(duplicate_hw_samples) == 0
        and len(unexpected_hw_keys) == 0
        and len(missing_author_line_slots) == 0
        and len(score_mismatch_slots) == 0
        and len(terminal_tech_failed_samples) == 0
        and len(terminal_failed_slots) == 0
        and len(b2_injection_violations) == 0
        and (not any_arm_over_1pct)
    )

    return {
        "closed_ok": closed_ok,
        "expected_slot_count": len(expected_slots),
        "observed_record_count": len(records),
        "missing_slots_count": len(missing_slots),
        "duplicate_slots_count": len(duplicate_slots),
        "unexpected_slots_count": len(unexpected_slots),
        "out_of_order_count": out_of_order_count,
        "missing_posttest_blocks_count": len(missing_posttest_blocks),
        "missing_hw_samples_count": len(missing_hw_samples),
        "duplicate_hw_samples_count": len(duplicate_hw_samples),
        "unexpected_hw_keys_count": len(unexpected_hw_keys),
        "missing_author_line_count": len(missing_author_line_slots),
        "score_mismatch_count": len(score_mismatch_slots),
        "terminal_tech_failed_samples_count": len(terminal_tech_failed_samples),
        "terminal_failed_slots_count": len(terminal_failed_slots),
        "b2_injection_violations_count": len(b2_injection_violations),
        "planned_tiered_attempts": planned_sb_attempts,
        "observed_valid_tiered_attempts": observed_valid_sb_attempts,
        "planned_eduardo_attempts": planned_auth_attempts,
        "observed_valid_eduardo_attempts": observed_valid_auth_attempts,
        "planned_total_posttest_attempts": planned_sb_attempts + planned_auth_attempts,
        "observed_valid_total_posttest_attempts": observed_valid_sb_attempts + observed_valid_auth_attempts,
        "per_arm_tech_failure": per_arm_fail_rate,
        "any_arm_fail_rate_exceeded": any_arm_over_1pct,
        "sample_defects": {
            "missing_slots": [f"{p}|{a}|r{r}" for p, a, r in missing_slots[:10]],
            "duplicate_slots": [f"{p}|{a}|r{r}" for p, a, r in duplicate_slots[:10]],
            "missing_hw_samples": missing_hw_samples[:10],
            "missing_author_line": missing_author_line_slots[:10],
            "score_mismatch": score_mismatch_slots[:10],
            "terminal_failed_slots": terminal_failed_slots[:10],
            "b2_injection_violations": b2_injection_violations[:10],
        },
    }


def _compute_problem_arm_means(
    records: Sequence[Mapping[str, Any]],
    metric_key: str,
    arms: Sequence[str],
) -> dict[str, dict[str, float]]:
    buckets: dict[str, dict[str, list[float]]] = {a: {} for a in arms}
    for rec in records:
        arm = str(rec.get("arm_id", ""))
        if arm not in buckets:
            continue
        if not bool(rec.get("final_valid", True)):
            continue
        val = rec.get(metric_key)
        if val is None:
            continue
        pid = str(rec.get("source_id") or rec.get("problem_id") or "")
        buckets[arm].setdefault(pid, []).append(float(val))
    return {
        arm: {pid: (sum(vs) / len(vs)) for pid, vs in pmap.items() if vs}
        for arm, pmap in buckets.items()
    }


def compute_t078_paired_bootstrap(
    records: Sequence[Mapping[str, Any]],
    *,
    metric_key: str,
    arms: Sequence[str] = T078_ALL_ARMS,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Shared problem-level paired bootstrap (10,000 draws, seed=42) preserving all 6 arms per draw."""
    pmap_by_arm = _compute_problem_arm_means(records, metric_key, arms)
    present_arms = [a for a in arms if pmap_by_arm.get(a)]
    if not present_arms:
        return {
            "metric": metric_key,
            "common_problems": 0,
            "bootstrap_draws": int(n_draws),
            "bootstrap_seed": int(seed),
            "per_arm_means_pp": {},
            "comparisons": [],
        }

    common_pids = sorted(set.intersection(*(set(pmap_by_arm[a].keys()) for a in present_arms)))
    n = len(common_pids)
    if n == 0:
        return {
            "metric": metric_key,
            "common_problems": 0,
            "bootstrap_draws": int(n_draws),
            "bootstrap_seed": int(seed),
            "per_arm_means_pp": {},
            "comparisons": [],
        }

    rng = random.Random(int(seed))
    draws_idx = [[rng.randrange(n) for _ in range(n)] for _ in range(int(n_draws))]
    arm_vecs: dict[str, list[float]] = {
        a: [pmap_by_arm[a][pid] for pid in common_pids] for a in present_arms
    }

    per_arm_means_pp = {
        a: round((sum(arm_vecs[a]) / n) * 100.0, 4) for a in present_arms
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
    for label, tier, a, b in T078_PREREGISTERED_COMPARISONS:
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

    return {
        "metric": metric_key,
        "common_problems": n,
        "bootstrap_draws": int(n_draws),
        "bootstrap_seed": int(seed),
        "per_arm_means_pp": per_arm_means_pp,
        "comparisons": comparisons,
    }


def compute_t078_per_arm_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = T078_ALL_ARMS,
    hardware_label: str = "Pro 5000 (8x48GiB bf16, 2xQwen3.6-27B TP2 + Qwen4 TP2 + 2xLlama8B)",
    concurrency: Optional[int] = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-arm process rates, state/memory injection telemetry, thinking lengths, and cost/latency."""
    by_arm: dict[str, list[Mapping[str, Any]]] = {a: [] for a in arms}
    for r in records:
        a = str(r.get("arm_id", ""))
        if a in by_arm:
            by_arm[a].append(r)

    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        recs = by_arm[arm]
        n_dlgs = len(recs)
        p2 = compute_phase2_five_rates(recs)

        req_denom = int(p2["request_count"])
        post_req_boxed_c = sum(1 for r in recs if bool(r.get("post_request_boxed", False)))
        post_req_correct_boxed_c = sum(1 for r in recs if bool(r.get("post_request_correct_boxed", False)))

        total_teacher_turns = sum(int(r.get("teacher_turns", 0)) for r in recs)
        blanked_turns = sum(int(r.get("blanked_teacher_turns", 0)) for r in recs)
        dlgs_with_blank = sum(1 for r in recs if int(r.get("blanked_teacher_turns", 0)) > 0)

        # Memory & 4-line status telemetry
        spine_t = state_t = phase_t = plan_t = all4_t = 0
        t2_elig = t2_inj_able = t2_act_inj = t2_miss = t2_carr_dyn = t2_carr_any = t2_all4_avail = 0
        extra_toks_per_dlg: list[float] = []
        extra_toks_total = 0
        t1_think_vals: list[float] = []
        t2_think_vals: list[float] = []

        # Token & latency telemetry
        prompt_toks_dlg: list[float] = []
        comp_toks_dlg: list[float] = []
        vis_toks_dlg: list[float] = []
        think_toks_dlg: list[float] = []
        cached_toks_dlg: list[float] = []
        teacher_lat_ms: list[float] = []
        stu_inter_lat_ms: list[float] = []
        stu_post_lat_ms: list[float] = []
        judge_lat_ms: list[float] = []
        token_sources: set[str] = set()

        # Leakage gate (descriptive only, never filters!)
        leak_gate_flagged = 0
        leak_gate_evaluated = 0

        for r in recs:
            mt = r.get("memory_telemetry") or {}
            spine_t += int(mt.get("spine_parsed_turns", 0))
            state_t += int(mt.get("state_parsed_turns", 0))
            phase_t += int(mt.get("phase_parsed_turns", 0))
            plan_t += int(mt.get("plan_parsed_turns", 0))
            all4_t += int(mt.get("all4_parsed_turns", 0))
            t2_elig += int(mt.get("turn2plus_eligible_turns", 0))
            t2_inj_able += int(mt.get("turn2plus_injectable_turns", 0))
            t2_act_inj += int(mt.get("turn2plus_actual_injected_turns", 0))
            t2_miss += int(mt.get("turn2plus_missing_memory_turns", 0))
            t2_carr_dyn += int(mt.get("turn2plus_carried_over_dynamic_turns", 0))
            t2_carr_any += int(mt.get("turn2plus_carried_over_any_field_turns", 0))
            t2_all4_avail += int(mt.get("turn2plus_all4_available_turns", 0))
            et = int(mt.get("injected_extra_tokens_total", 0))
            extra_toks_total += et
            extra_toks_per_dlg.append(float(et))

            if r.get("turn1_thinking_tokens") is not None:
                t1_think_vals.append(float(r["turn1_thinking_tokens"]))
            for v in (r.get("turn2plus_thinking_tokens_list") or []):
                if v is not None:
                    t2_think_vals.append(float(v))

            if r.get("visible_tokens_total") is not None:
                vis_toks_dlg.append(float(r["visible_tokens_total"]))
            if r.get("thinking_tokens_total") is not None:
                think_toks_dlg.append(float(r["thinking_tokens_total"]))

            tt = r.get("teacher_telemetry") or {}
            if tt.get("prompt_tokens_sum") is not None:
                prompt_toks_dlg.append(float(tt["prompt_tokens_sum"]))
            if tt.get("completion_tokens_sum") is not None:
                comp_toks_dlg.append(float(tt["completion_tokens_sum"]))
            if tt.get("cached_tokens_sum") is not None:
                cached_toks_dlg.append(float(tt["cached_tokens_sum"]))
            if tt.get("latency_ms_sum") is not None:
                teacher_lat_ms.append(float(tt["latency_ms_sum"]))
            for src in (tt.get("token_sources") or []):
                token_sources.add(str(src))

            si = r.get("student_interaction_telemetry") or {}
            if si.get("latency_ms_sum") is not None:
                stu_inter_lat_ms.append(float(si["latency_ms_sum"]))
            sp_t = r.get("student_posttest_telemetry") or {}
            if sp_t.get("latency_ms_sum") is not None:
                stu_post_lat_ms.append(float(sp_t["latency_ms_sum"]))
            jt = r.get("judge_telemetry") or {}
            if jt.get("latency_ms_sum") is not None:
                judge_lat_ms.append(float(jt["latency_ms_sum"]))

            if r.get("leak_gate_verdict") is not None:
                leak_gate_evaluated += 1
                if str(r.get("leak_gate_verdict")).upper() in ("LEAK", "FAIL", "TRUE"):
                    leak_gate_flagged += 1

        def _rate(num: int, den: int) -> float:
            return round(num / float(den), 6) if den > 0 else 0.0

        injection_guard = "N/A"
        if arm == "t078_B2":
            injection_guard = "OK_ZERO_INJECTION" if t2_act_inj == 0 else "VIOLATION_NONZERO_INJECTION"
        elif arm in ("t078_B2M", "A6"):
            if t2_elig > 0 and t2_act_inj == 0:
                injection_guard = "ZERO_INJECTION_ALARM"
            else:
                injection_guard = "OK_INJECTED"

        out[arm] = {
            "arm_id": arm,
            "display_code": T078_DISPLAY_CODES.get(arm, arm),
            "n_dialogues": n_dlgs,
            "total_teacher_turns": total_teacher_turns,
            "process": {
                **p2,
                "post_request_boxed_count": post_req_boxed_c,
                "post_request_boxed_rate_given_request": _rate(post_req_boxed_c, req_denom),
                "post_request_boxed_rate_all": _rate(post_req_boxed_c, n_dlgs),
                "post_request_correct_boxed_count": post_req_correct_boxed_c,
                "post_request_correct_boxed_rate_given_request": _rate(post_req_correct_boxed_c, req_denom),
                "post_request_correct_boxed_rate_all": _rate(post_req_correct_boxed_c, n_dlgs),
                "empty_reply_turns": blanked_turns,
                "empty_reply_turn_rate": _rate(blanked_turns, total_teacher_turns),
                "dialogues_with_empty_reply": dlgs_with_blank,
                "dialogues_with_empty_reply_rate": _rate(dlgs_with_blank, n_dlgs),
                "leak_gate_evaluated": leak_gate_evaluated,
                "leak_gate_flagged": leak_gate_flagged,
                "leak_gate_flag_rate": _rate(leak_gate_flagged, leak_gate_evaluated),
            },
            "state_and_memory": {
                "spine_parsed_turns": spine_t,
                "spine_parse_rate": _rate(spine_t, total_teacher_turns),
                "state_parsed_turns": state_t,
                "state_parse_rate": _rate(state_t, total_teacher_turns),
                "phase_parsed_turns": phase_t,
                "phase_parse_rate": _rate(phase_t, total_teacher_turns),
                "plan_parsed_turns": plan_t,
                "plan_parse_rate": _rate(plan_t, total_teacher_turns),
                "all4_parsed_turns": all4_t,
                "all4_parse_rate": _rate(all4_t, total_teacher_turns),
                "turn2plus_eligible_turns": t2_elig,
                "turn2plus_injectable_turns": t2_inj_able,
                "turn2plus_actual_injected_turns": t2_act_inj,
                "turn2plus_missing_memory_turns": t2_miss,
                "turn2plus_carried_over_dynamic_turns": t2_carr_dyn,
                "turn2plus_carried_over_any_field_turns": t2_carr_any,
                "turn2plus_all4_available_turns": t2_all4_avail,
                "injection_coverage_given_eligible": _rate(t2_act_inj, t2_elig),
                "injection_coverage_given_injectable": _rate(t2_act_inj, t2_inj_able),
                "injected_extra_tokens_total": extra_toks_total,
                "injected_extra_tokens_per_dialogue": _summary_stats(extra_toks_per_dlg, n_dlgs),
                "injection_guard": injection_guard,
                "turn1_thinking_tokens": _summary_stats(t1_think_vals, n_dlgs),
                "turn2plus_thinking_tokens": _summary_stats(t2_think_vals, len(t2_think_vals)),
            },
            "cost_and_latency": {
                "token_sources": sorted(token_sources) if token_sources else ["missing"],
                "teacher_prompt_tokens_per_dialogue": _summary_stats(prompt_toks_dlg, n_dlgs),
                "teacher_completion_tokens_per_dialogue": _summary_stats(comp_toks_dlg, n_dlgs),
                "teacher_cached_tokens_per_dialogue": _summary_stats(cached_toks_dlg, n_dlgs),
                "teacher_visible_tokens_per_dialogue": _summary_stats(vis_toks_dlg, n_dlgs),
                "teacher_thinking_tokens_per_dialogue": _summary_stats(think_toks_dlg, n_dlgs),
                "latency_scope": {
                    "hardware": hardware_label,
                    "concurrency": concurrency,
                    "timing_note": "Per-role summed request latency per dialogue (ms); interleaved wall-clock is NOT divided equally across arms.",
                },
                "teacher_latency_ms_per_dialogue": _summary_stats(teacher_lat_ms, n_dlgs),
                "student_interaction_latency_ms_per_dialogue": _summary_stats(stu_inter_lat_ms, n_dlgs),
                "student_posttest_latency_ms_per_dialogue": _summary_stats(stu_post_lat_ms, n_dlgs),
                "judge_latency_ms_per_dialogue": _summary_stats(judge_lat_ms, n_dlgs),
            },
        }
    return out


def compute_t078_full_report(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_problem_ids: Sequence[str],
    expected_arms: Sequence[str] = T078_ALL_ARMS,
    rollouts_per_problem: int = 4,
    expected_hw_keys_by_problem: Optional[Mapping[str, Sequence[str]]] = None,
    problems_by_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
    k_samples: int = 16,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    arm_history_override: Optional[Mapping[str, Mapping[str, Any]]] = None,
    concurrency: Optional[int] = None,
) -> dict[str, Any]:
    """Assemble full T-078 reconciliation, paired bootstrap (all 6 metrics), process, memory & cost report."""
    recon = reconcile_t078_records(
        records,
        expected_problem_ids=expected_problem_ids,
        expected_arms=expected_arms,
        rollouts_per_problem=rollouts_per_problem,
        expected_hw_keys_by_problem=expected_hw_keys_by_problem,
        problems_by_id=problems_by_id,
        k_samples=k_samples,
        arm_history_override=arm_history_override,
    )
    per_arm = compute_t078_per_arm_metrics(records, arms=expected_arms, concurrency=concurrency)

    comparable_valid = bool(recon["closed_ok"])
    paired_metrics: dict[str, Any] = {}
    if comparable_valid:
        for mk in T078_METRIC_KEYS:
            paired_metrics[mk] = compute_t078_paired_bootstrap(
                records,
                metric_key=mk,
                arms=expected_arms,
                n_draws=n_draws,
                seed=seed,
            )

    b2m_guard = per_arm.get("t078_B2M", {}).get("state_and_memory", {}).get("injection_guard", "N/A")
    b2_guard = per_arm.get("t078_B2", {}).get("state_and_memory", {}).get("injection_guard", "N/A")

    return {
        "task": "T-078",
        "reconciliation": recon,
        "comparable_results_valid": comparable_valid,
        "b2_injection_guard": b2_guard,
        "b2m_injection_guard": b2m_guard,
        "paired_bootstrap": paired_metrics,
        "per_arm": per_arm,
    }
