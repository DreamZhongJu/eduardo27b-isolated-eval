"""T-077 Stage 3 same-batch Dev-100 evaluation & statistical analyzer (A7 vs B3).

Reuses T-053 / T-070 scoring, prompt rendering, and Phase-II rate helpers read-only while adding:
  - Interleaved A7/B3 scheduling with alternating per-problem arm order.
  - Strict cache-key binding (run_version, arm, weight_sha256, template_sha256, prompt_sha256,
    history_policy, source_id, dialogue_idx) and wrong-route / prompt-leak / duplicate / missing
    key guards.
  - Paired problem-level bootstrap for ``A7 - B3`` (10,000 resamples, seed 42, 95% CI in pp).
  - Spontaneous 4-line state emergence metrics (per-tag, any, all-4 turn rates & per-dialogue
    at-least-once all-4 rate, all with explicit denominators).
  - Per-dialogue thinking/visible/prompt/completion token telemetry (mean/median/P95, native vs
    estimated) and limit-trigger co-occurrence check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.stats import (
    ArmModeFailureTracker,
    classify_ci,
    compute_phase2_five_rates,
    paired_problem_bootstrap,
)
from training.t077_state_sft.state_strip import (
    compute_spontaneous_state_metrics,
    sha256_text,
)

ARMS_T077 = ("A7", "B3")
FORBIDDEN_PROMPT_MARKERS = ("<cs_bsp_protocol>", "</cs_bsp_protocol>", "<cs_bsp_memory>", "</cs_bsp_memory>")
DEFAULT_TECH_FAILURE_ABORT_RATE = 0.01


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _dist_summary(vals: Sequence[float]) -> dict[str, Any]:
    srt = sorted(float(v) for v in vals)
    n = len(srt)
    return {
        "n_valid": n,
        "mean": round(sum(srt) / n, 2) if n else 0.0,
        "median": round(_percentile(srt, 50.0), 2) if n else 0.0,
        "p95": round(_percentile(srt, 95.0), 2) if n else 0.0,
        "max": round(srt[-1], 2) if n else 0.0,
    }


def build_interleaved_schedule(
    problem_ids: Sequence[str],
    *,
    dialogues_per_problem: int = 4,
    arms: Sequence[str] = ARMS_T077,
) -> list[dict[str, Any]]:
    """Interleave A7 and B3 by problem with alternating arm order across problems."""
    arm_list = list(arms)
    if len(arm_list) != 2:
        raise ValueError(f"expected 2 arms, got {arm_list}")
    schedule: list[dict[str, Any]] = []
    for p_idx, sid in enumerate(problem_ids):
        order = arm_list if (p_idx % 2 == 0) else list(reversed(arm_list))
        for d_idx in range(int(dialogues_per_problem)):
            for arm_id in order:
                schedule.append(
                    {
                        "source_id": str(sid),
                        "problem_idx": p_idx,
                        "dialogue_idx": d_idx,
                        "arm_id": arm_id,
                    }
                )
    return schedule


def build_cache_key(
    *,
    run_version: str,
    arm_id: str,
    weight_sha256: str,
    template_sha256: str,
    prompt_sha256: str,
    history_policy: str,
    source_id: str,
    dialogue_idx: int,
) -> str:
    payload = "|".join(
        [
            str(run_version),
            str(arm_id),
            str(weight_sha256),
            str(template_sha256),
            str(prompt_sha256),
            str(history_policy),
            str(source_id),
            str(int(dialogue_idx)),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_arm_routing_and_prompts(
    arm_specs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Guard against wrong service routing, weight collision, or protocol prompt contamination."""
    errors: list[str] = []
    if set(arm_specs.keys()) != set(ARMS_T077):
        errors.append(f"arm_set_mismatch: got {sorted(arm_specs.keys())}, expected {list(ARMS_T077)}")
    seen_endpoints: dict[str, str] = {}
    seen_weights: dict[str, str] = {}
    for arm_id, spec in arm_specs.items():
        ep = str(spec.get("endpoint") or "").strip()
        wt = str(spec.get("weight_sha256") or "").strip()
        pr = str(spec.get("system_prompt_template") or "")
        hp = str(spec.get("history_policy") or "")
        if not ep:
            errors.append(f"{arm_id}: missing endpoint")
        elif ep in seen_endpoints:
            errors.append(f"endpoint_collision: {arm_id} and {seen_endpoints[ep]} share {ep}")
        else:
            seen_endpoints[ep] = arm_id
        if not wt:
            errors.append(f"{arm_id}: missing weight_sha256")
        elif wt in seen_weights:
            errors.append(f"weight_collision: {arm_id} and {seen_weights[wt]} share weight_sha256")
        else:
            seen_weights[wt] = arm_id
        if hp != "keep":
            errors.append(f"{arm_id}: history_policy must be 'keep', got {hp!r}")
        for marker in FORBIDDEN_PROMPT_MARKERS:
            if marker in pr:
                errors.append(f"{arm_id}: forbidden protocol marker {marker!r} found in system prompt")
        if spec.get("template_fallback"):
            errors.append(f"{arm_id}: template_fallback detected")
    return {"ok": len(errors) == 0, "errors": errors}


def reconcile_dialogue_records(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_schedule: Sequence[Mapping[str, Any]],
    expected_cache_keys: Optional[Mapping[tuple[str, str, int], str]] = None,
) -> dict[str, Any]:
    """Check key closure: missing keys, duplicate keys, unexpected keys, and cache-key binding."""
    expected_set = {(str(s["arm_id"]), str(s["source_id"]), int(s["dialogue_idx"])) for s in expected_schedule}
    seen: dict[tuple[str, str, int], int] = {}
    duplicates: list[tuple[str, str, int]] = []
    unexpected: list[tuple[str, str, int]] = []
    cache_mismatches: list[tuple[str, str, int]] = []
    order_keys: list[tuple[str, str, int]] = []

    for r in records:
        k = (str(r["arm_id"]), str(r["source_id"]), int(r["dialogue_idx"]))
        order_keys.append(k)
        seen[k] = seen.get(k, 0) + 1
        if seen[k] > 1:
            duplicates.append(k)
        if k not in expected_set:
            unexpected.append(k)
        if expected_cache_keys is not None and k in expected_cache_keys:
            if str(r.get("cache_key") or "") != expected_cache_keys[k]:
                cache_mismatches.append(k)

    missing = sorted(expected_set - set(seen.keys()))
    ok = (
        len(missing) == 0
        and len(duplicates) == 0
        and len(unexpected) == 0
        and len(cache_mismatches) == 0
    )
    return {
        "ok": ok,
        "expected_count": len(expected_set),
        "observed_count": len(records),
        "missing_count": len(missing),
        "duplicate_count": len(duplicates),
        "unexpected_count": len(unexpected),
        "cache_mismatch_count": len(cache_mismatches),
        "missing_sample": missing[:5],
        "duplicate_sample": duplicates[:5],
    }


def _arm_summary_metrics(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute per-arm outcome, process, spontaneous-state, and token telemetry."""
    n_dlgs = len(records)
    by_problem: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        by_problem.setdefault(str(r["source_id"]), []).append(r)

    # Problem-level means (average 4 dialogues per problem, then equal weight over problems)
    p_tiered_gw: dict[str, float] = {}
    p_edu_g: dict[str, float] = {}
    p_tiered_pre: dict[str, float] = {}
    p_tiered_post: dict[str, float] = {}
    p_edu_pre: dict[str, float] = {}
    p_edu_post: dict[str, float] = {}

    for sid, recs in by_problem.items():
        p_tiered_gw[sid] = sum(float(r["tiered_gw"]) for r in recs) / len(recs)
        p_edu_g[sid] = sum(float(r["eduardo_g"]) for r in recs) / len(recs)
        if all(r.get("tiered_pre") is not None for r in recs):
            p_tiered_pre[sid] = sum(float(r["tiered_pre"]) for r in recs) / len(recs)
        if all(r.get("tiered_post") is not None for r in recs):
            p_tiered_post[sid] = sum(float(r["tiered_post"]) for r in recs) / len(recs)
        if all(r.get("eduardo_pre") is not None for r in recs):
            p_edu_pre[sid] = sum(float(r["eduardo_pre"]) for r in recs) / len(recs)
        if all(r.get("eduardo_post") is not None for r in recs):
            p_edu_post[sid] = sum(float(r["eduardo_post"]) for r in recs) / len(recs)

    def _is_hit10(r: Mapping[str, Any]) -> bool:
        return bool(r.get("hit_10", r.get("hit_max_turns", False)))

    def _is_budget_stop(r: Mapping[str, Any]) -> bool:
        return (
            bool(r.get("stopped_by_token_budget", False))
            or bool(r.get("truncated_seq", False))
            or str(r.get("finish_reason") or "") in ("token_budget", "context_length")
        )

    n_prob = max(1, len(by_problem))
    n_solved = sum(1 for r in records if bool(r.get("ever_solved")))
    n_hit10 = sum(1 for r in records if _is_hit10(r))
    n_budget = sum(1 for r in records if _is_budget_stop(r))
    n_limit_union = sum(1 for r in records if _is_hit10(r) or _is_budget_stop(r))
    n_no_leak_ok = sum(1 for r in records if str(r.get("no_leak")) == "OK")
    n_teach_ok = sum(1 for r in records if str(r.get("teaching")) == "OK")
    n_both_ok = sum(1 for r in records if str(r.get("no_leak")) == "OK" and str(r.get("teaching")) == "OK")

    total_tutor_turns = 0
    total_blanked_turns = 0
    dlgs_with_blanked = 0
    think_toks_per_dlg: list[float] = []
    vis_toks_per_dlg: list[float] = []
    prompt_toks_per_dlg: list[float] = []
    comp_toks_per_dlg: list[float] = []
    native_count_dlgs = 0
    estimated_count_dlgs = 0

    for r in records:
        tt = int(r.get("tutor_turns", 0))
        bt = int(r.get("blanked_turns", 0))
        total_tutor_turns += tt
        total_blanked_turns += bt
        if bt > 0:
            dlgs_with_blanked += 1
        if "thinking_tokens" in r and r["thinking_tokens"] is not None:
            think_toks_per_dlg.append(float(r["thinking_tokens"]))
        if "visible_tokens" in r and r["visible_tokens"] is not None:
            vis_toks_per_dlg.append(float(r["visible_tokens"]))
        if "prompt_tokens" in r and r["prompt_tokens"] is not None:
            prompt_toks_per_dlg.append(float(r["prompt_tokens"]))
        if "completion_tokens" in r and r["completion_tokens"] is not None:
            comp_toks_per_dlg.append(float(r["completion_tokens"]))
        src = str(r.get("token_count_source") or "missing")
        if src == "native":
            native_count_dlgs += 1
        elif src == "estimated":
            estimated_count_dlgs += 1

    phase2 = compute_phase2_five_rates(records)
    spontaneous = compute_spontaneous_state_metrics(records)
    denom_d = max(1, n_dlgs)
    denom_t = max(1, total_tutor_turns)

    return {
        "n_problems": len(by_problem),
        "n_dialogues": n_dlgs,
        "problem_means": {
            "tiered_gw": p_tiered_gw,
            "eduardo_g": p_edu_g,
        },
        "outcomes": {
            "tiered_gw_mean": round(sum(p_tiered_gw.values()) / n_prob, 6) if by_problem else 0.0,
            "eduardo_g_mean": round(sum(p_edu_g.values()) / n_prob, 6) if by_problem else 0.0,
            "tiered_pre_mean": round(sum(p_tiered_pre.values()) / len(p_tiered_pre), 6) if p_tiered_pre else None,
            "tiered_post_mean": round(sum(p_tiered_post.values()) / len(p_tiered_post), 6) if p_tiered_post else None,
            "eduardo_pre_mean": round(sum(p_edu_pre.values()) / len(p_edu_pre), 6) if p_edu_pre else None,
            "eduardo_post_mean": round(sum(p_edu_post.values()) / len(p_edu_post), 6) if p_edu_post else None,
        },
        "process": {
            "dialogue_denominator": n_dlgs,
            "tutor_turn_denominator": total_tutor_turns,
            "worked_solved_count": n_solved,
            "worked_solved_rate": round(n_solved / denom_d, 6) if n_dlgs else 0.0,
            "hit_10_count": n_hit10,
            "hit_10_rate": round(n_hit10 / denom_d, 6) if n_dlgs else 0.0,
            "token_budget_stop_count": n_budget,
            "token_budget_stop_rate": round(n_budget / denom_d, 6) if n_dlgs else 0.0,
            "limit_union_count": n_limit_union,
            "limit_union_rate": round(n_limit_union / denom_d, 6) if n_dlgs else 0.0,
            "blanked_turn_count": total_blanked_turns,
            "blanked_turn_rate": round(total_blanked_turns / denom_t, 6) if total_tutor_turns else 0.0,
            "dialogues_with_blanked_count": dlgs_with_blanked,
            "dialogues_with_blanked_rate": round(dlgs_with_blanked / denom_d, 6) if n_dlgs else 0.0,
            "no_leak_ok_rate": round(n_no_leak_ok / denom_d, 6) if n_dlgs else 0.0,
            "teaching_ok_rate": round(n_teach_ok / denom_d, 6) if n_dlgs else 0.0,
            "both_gates_ok_rate": round(n_both_ok / denom_d, 6) if n_dlgs else 0.0,
            "phase2": phase2,
        },
        "spontaneous_state": spontaneous,
        "tokens": {
            "thinking_tokens_per_dialogue": _dist_summary(think_toks_per_dlg),
            "visible_tokens_per_dialogue": _dist_summary(vis_toks_per_dlg),
            "prompt_tokens_per_dialogue": _dist_summary(prompt_toks_per_dlg),
            "completion_tokens_per_dialogue": _dist_summary(comp_toks_per_dlg),
            "native_count_dialogues": native_count_dlgs,
            "estimated_count_dialogues": estimated_count_dlgs,
        },
    }


def summarize_a7_vs_b3(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_schedule: Sequence[Mapping[str, Any]],
    expected_cache_keys: Optional[Mapping[tuple[str, str, int], str]] = None,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute complete T-077 Stage 3 summary with paired ``A7 - B3`` bootstrap CI."""
    recon = reconcile_dialogue_records(
        records,
        expected_schedule=expected_schedule,
        expected_cache_keys=expected_cache_keys,
    )
    a7_recs = [r for r in records if str(r["arm_id"]) == "A7"]
    b3_recs = [r for r in records if str(r["arm_id"]) == "B3"]
    a7_sum = _arm_summary_metrics(a7_recs)
    b3_sum = _arm_summary_metrics(b3_recs)

    common_sids = sorted(
        set(a7_sum["problem_means"]["tiered_gw"].keys())
        & set(b3_sum["problem_means"]["tiered_gw"].keys())
    )
    paired_contrasts: dict[str, Any] = {}
    for metric_name in ("tiered_gw", "eduardo_g"):
        diffs_by_prob = {
            sid: a7_sum["problem_means"][metric_name][sid] - b3_sum["problem_means"][metric_name][sid]
            for sid in common_sids
        }
        if diffs_by_prob:
            boot = paired_problem_bootstrap(diffs_by_prob, n_boot=int(n_bootstrap), seed=int(seed))
            paired_contrasts[f"A7_minus_B3_{metric_name}"] = {
                "direction": "A7 - B3",
                "n_paired_problems": len(common_sids),
                "point": round(float(boot["mean"]), 6),
                "ci_low": round(float(boot["ci_low"]), 6),
                "ci_high": round(float(boot["ci_high"]), 6),
                "point_pp": round(float(boot["mean"]) * 100.0, 2),
                "ci_low_pp": round(float(boot["ci_low"]) * 100.0, 2),
                "ci_high_pp": round(float(boot["ci_high"]) * 100.0, 2),
                "classification": classify_ci(float(boot["ci_low"]), float(boot["ci_high"])),
            }
        else:
            paired_contrasts[f"A7_minus_B3_{metric_name}"] = {
                "direction": "A7 - B3",
                "n_paired_problems": 0,
                "classification": "inconclusive",
            }

    # Check whether thinking-length difference accompanies limit triggers
    a7_th_mean = a7_sum["tokens"]["thinking_tokens_per_dialogue"]["mean"]
    b3_th_mean = b3_sum["tokens"]["thinking_tokens_per_dialogue"]["mean"]
    a7_lim = a7_sum["process"]["limit_union_rate"]
    b3_lim = b3_sum["process"]["limit_union_rate"]

    return {
        "reconciliation": recon,
        "arms": {
            "A7": {k: v for k, v in a7_sum.items() if k != "problem_means"},
            "B3": {k: v for k, v in b3_sum.items() if k != "problem_means"},
        },
        "paired_contrasts": paired_contrasts,
        "length_vs_limit_diagnostic": {
            "a7_thinking_mean": a7_th_mean,
            "b3_thinking_mean": b3_th_mean,
            "thinking_diff_a7_minus_b3": round(a7_th_mean - b3_th_mean, 2),
            "a7_limit_union_rate": a7_lim,
            "b3_limit_union_rate": b3_lim,
            "limit_union_diff_pp": round((a7_lim - b3_lim) * 100.0, 2),
        },
    }


def check_tech_failure_gate(
    trackers: Sequence[ArmModeFailureTracker],
    *,
    max_rate: float = DEFAULT_TECH_FAILURE_ABORT_RATE,
) -> dict[str, Any]:
    """Abort if any (arm, mode) tracker exceeds ``max_rate`` (1%) technical failure rate by calls."""
    by_arm: dict[str, dict[str, Any]] = {}
    breached: list[str] = []
    for tr in trackers:
        key = f"{tr.arm_id}:{tr.mode}"
        rate = float(tr.tech_fail_rate)
        by_arm[key] = {
            "calls": int(tr.total_calls),
            "failures": int(tr.tech_failures),
            "retries": int(tr.retries_used),
            "permanently_failed_slots": int(tr.permanently_failed_slots),
            "failure_rate": round(rate, 6),
        }
        if rate > float(max_rate):
            breached.append(f"{key} ({tr.tech_failures}/{tr.total_calls}={rate:.4f})")
    return {"ok": len(breached) == 0, "max_rate": max_rate, "breached": breached, "by_arm": by_arm}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-077 Stage 3 A7 vs B3 Dev-100 offline analyzer")
    ap.add_argument("--records-jsonl", required=True)
    ap.add_argument("--schedule-json", required=True)
    ap.add_argument("--out-summary-json", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    records = [json.loads(line) for line in Path(a.records_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    sched = json.loads(Path(a.schedule_json).read_text(encoding="utf-8"))
    res = summarize_a7_vs_b3(records, expected_schedule=sched, n_bootstrap=int(a.n_bootstrap), seed=int(a.seed))

    out = Path(a.out_summary_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    ok = bool(res["reconciliation"]["ok"])
    rc = 0 if ok else 2
    gw = res["paired_contrasts"].get("A7_minus_B3_tiered_gw", {})
    print(f"status: {'T077_EVAL_SUMMARY_DONE' if ok else 'T077_EVAL_RECON_FAIL'}")
    print(f"rc: {rc}")
    print("calls: 0")
    print(f"failures: {0 if ok else 1}")
    print(f"A7_minus_B3_tiered_gw_pp: {gw.get('point_pp')} [{gw.get('ci_low_pp')}, {gw.get('ci_high_pp')}]")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
