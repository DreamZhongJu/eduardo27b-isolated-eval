"""T-090 split-half gain statistics, equal-weight raw scores, 95% & 98.33% CIs, telemetry, and MDE.

Round 1 rework (Audit T-090_阶段0.md Items 7, 8 & Section 2 lock):
  - Item 8: ALL three raw scores (``untrained_mean``, ``untaught_mean``, ``taught_mean``) are computed
    as ``0.5 * (mean_A + mean_B)`` (equal weight across halves, matching the primary ``gain`` metric!),
    and hard-assert ``abs((taught_mean - untaught_mean) - gain) < 1e-12``.
  - Section 2 lock: Primary verdict uses 95% CI (``alpha=0.05``); ALSO report side-by-side 98.33% CI
    (``alpha=0.05/3``) purely as a strength note (does NOT replace 95% CI or alter verdict!).
  - Item 7: Aggregate & report per-model response telemetry for ALL 7 models:
    ``empty_rate``, ``missing_boxed_rate``, ``truncated_rate`` (counts + ratios, zero plaintext!).
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import (
    BASE_MODEL_NAME,
    BONFERRONI_ALPHA_3TIERS,
    DEFAULT_BOOTSTRAP_ALPHA,
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    TECH_FAIL_ABORT_RATE,
    VerdictConfig,
    adapter_name,
)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def validate_exam_records(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_items: Sequence[Mapping[str, Any]],
    expected_models: Sequence[str],
    expected_k: int = 16,
    max_failure_rate: float = TECH_FAIL_ABORT_RATE,
) -> Dict[str, Any]:
    exp_keys = {
        (m, str(it["item_type"]), str(it["source_id"]), str(it["variant_id"]))
        for m in expected_models
        for it in expected_items
    }
    seen: Dict[Tuple[str, str, str, str], Mapping[str, Any]] = {}
    duplicates: List[Tuple[str, str, str, str]] = []
    bad_k: List[Tuple[str, str, str, str]] = []
    total_calls = 0
    total_failures = 0

    for rec in records:
        key = (
            str(rec.get("model_name", "")),
            str(rec.get("item_type", "")),
            str(rec.get("source_id", "")),
            str(rec.get("variant_id", "")),
        )
        if key in seen:
            duplicates.append(key)
            continue
        seen[key] = rec
        n_scored = int(rec.get("n_scored", 0) or 0)
        n_failed = int(rec.get("n_failed", 0) or 0)
        total_calls += int(rec.get("n_attempts", n_scored + n_failed) or 0)
        total_failures += n_failed
        if n_scored != expected_k or n_failed != 0:
            bad_k.append(key)

    missing = sorted(exp_keys - set(seen.keys()))
    extra = sorted(set(seen.keys()) - exp_keys)
    fail_rate = (total_failures / total_calls) if total_calls > 0 else 0.0

    errors: List[str] = []
    if duplicates:
        errors.append(f"duplicate_keys={len(duplicates)}")
    if missing:
        errors.append(f"missing_keys={len(missing)}")
    if extra:
        errors.append(f"extra_keys={len(extra)}")
    if bad_k:
        errors.append(f"bad_k_or_failed_slots={len(bad_k)}")
    if fail_rate > max_failure_rate:
        errors.append(f"failure_rate={fail_rate:.6f}>{max_failure_rate}")

    if errors:
        raise ValueError("Exam records validation failed: " + ", ".join(errors))

    return {
        "ok": True,
        "records": len(seen),
        "expected_records": len(exp_keys),
        "total_calls": total_calls,
        "total_failures": total_failures,
        "failure_rate": fail_rate,
    }


def _problem_scores_for_line(
    score_map: Mapping[Tuple[str, str, str, str], float],
    items: Sequence[Mapping[str, Any]],
    model: str,
    line: str,
    *,
    exclude_ge90: bool = False,
) -> Dict[str, float]:
    buckets: Dict[str, List[float]] = defaultdict(list)
    for it in items:
        if exclude_ge90 and bool(it.get("pre_ge90")):
            continue
        it_type = str(it["item_type"])
        it_line = str(it["line"])
        if line == "all_hw":
            if it_type != "homework":
                continue
        elif line == "original":
            if it_type != "original":
                continue
        else:
            if it_type != "homework" or it_line != line:
                continue
        sid = str(it["source_id"])
        vid = str(it["variant_id"])
        buckets[sid].append(float(score_map[(model, it_type, sid, vid)]))
    return {sid: sum(vs) / len(vs) for sid, vs in buckets.items() if vs}


def stratified_split_half_gain(
    *,
    gains_a: Sequence[float],
    gains_b: Sequence[float],
    n_boot: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = DEFAULT_BOOTSTRAP_ALPHA,
    note_alpha: float = BONFERRONI_ALPHA_3TIERS,
) -> Dict[str, Any]:
    """Compute equal-weight split-half gain ``0.5*(mean_A + mean_B)`` with 95% and 98.33% CIs."""
    na, nb = len(gains_a), len(gains_b)
    if na == 0 or nb == 0:
        return {
            "n_a": na,
            "n_b": nb,
            "n_total": na + nb,
            "mean_a": None,
            "mean_b": None,
            "gain": None,
            "ci_low": None,
            "ci_high": None,
            "ci_width": None,
            "ci_9833_low": None,
            "ci_9833_high": None,
            "se_boot": None,
            "alpha": alpha,
            "note_alpha": note_alpha,
            "available": False,
        }
    mean_a = sum(gains_a) / na
    mean_b = sum(gains_b) / nb
    point = 0.5 * (mean_a + mean_b)

    rng = random.Random(seed)
    ga = list(gains_a)
    gb = list(gains_b)
    draws: List[float] = []
    for _ in range(int(n_boot)):
        sa = sum(ga[rng.randrange(na)] for _ in range(na)) / na
        sb = sum(gb[rng.randrange(nb)] for _ in range(nb)) / nb
        draws.append(0.5 * (sa + sb))
    draws.sort()
    ci_lo = _percentile(draws, alpha / 2.0)
    ci_hi = _percentile(draws, 1.0 - alpha / 2.0)
    ci_9833_lo = _percentile(draws, note_alpha / 2.0)
    ci_9833_hi = _percentile(draws, 1.0 - note_alpha / 2.0)
    ci_width = ci_hi - ci_lo
    m_draws = sum(draws) / len(draws)
    se_boot = math.sqrt(sum((x - m_draws) ** 2 for x in draws) / max(1, len(draws) - 1))

    return {
        "n_a": na,
        "n_b": nb,
        "n_total": na + nb,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "gain": point,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "ci_width": ci_width,
        "ci_9833_low": ci_9833_lo,
        "ci_9833_high": ci_9833_hi,
        "se_boot": se_boot,
        "alpha": alpha,
        "note_alpha": note_alpha,
        "available": True,
    }


def estimate_method_comparison_mde(
    *,
    ci_width: float,
    se_boot: float,
    n_total: int,
    alpha: float = 0.05,
    n_per_method: int = 100,
) -> Dict[str, Any]:
    if n_total <= 0 or n_per_method <= 0:
        return {"available": False}
    z_crit = 1.959963984540054
    z_power80 = 0.8416212335729143
    if abs(float(alpha) - 0.05) < 1e-9:
        z_ci = z_crit
    elif abs(float(alpha) - (0.05 / 3.0)) < 1e-5:
        z_ci = 2.393980005167247
    else:
        z_ci = z_crit
    scale_indep = math.sqrt(2.0 * float(n_total) / float(n_per_method))
    se_from_ci = float(ci_width) / (2.0 * z_ci)
    se_used = float(se_boot) if se_boot > 0 else se_from_ci
    se_diff_indep = se_used * scale_indep
    min_sig_indep = z_crit * se_diff_indep
    mde80_indep = (z_crit + z_power80) * se_diff_indep
    mde80_from_ci_width = (z_crit + z_power80) * se_from_ci * scale_indep
    scale_paired_r05 = math.sqrt(float(n_total) / float(n_per_method))
    mde80_paired_r05 = (z_crit + z_power80) * se_used * scale_paired_r05

    return {
        "available": True,
        "n_t090_total": n_total,
        "n_per_method": n_per_method,
        "t090_ci_width": ci_width,
        "t090_se_boot": se_boot,
        "scale_factor_indep_100v100": round(scale_indep, 6),
        "se_diff_indep": se_diff_indep,
        "min_sig_diff_alpha05_indep": min_sig_indep,
        "mde_80pct_alpha05_indep": mde80_indep,
        "mde_80pct_from_ci_width_indep": mde80_from_ci_width,
        "mde_80pct_alpha05_paired_rho05": mde80_paired_r05,
        "formula_note": (
            f"SE_diff_indep = SE_boot * sqrt(2*{n_total}/{n_per_method}); "
            "MDE_80 = (1.96+0.8416)*SE_diff_indep (approx 1.4294 * CI_width for 200->100v100)."
        ),
    }


def evaluate_verdict(
    tier_results: Mapping[int, Mapping[str, Any]],
    verdict_cfg: VerdictConfig,
) -> Dict[str, Any]:
    primary = verdict_cfg.primary_line
    thresh = float(verdict_cfg.min_gain_threshold)
    passing_tiers: List[int] = []
    orig_passing_tiers: List[int] = []

    for ep in verdict_cfg.tiers:
        tr = tier_results[ep]
        p_res = tr["lines"][primary]
        o_res = tr["lines"]["original"]
        if p_res["available"] and p_res["ci_low"] is not None and float(p_res["ci_low"]) > thresh:
            passing_tiers.append(ep)
        if o_res["available"] and o_res["ci_low"] is not None and float(o_res["ci_low"]) > thresh:
            orig_passing_tiers.append(ep)

    if verdict_cfg.mode in ("any_tier_ci_low_gt_0", "bonferroni_alpha"):
        passed = len(passing_tiers) >= 1
    elif verdict_cfg.mode == "min_passing_tiers":
        passed = len(passing_tiers) >= int(verdict_cfg.min_passing_tiers)
    elif verdict_cfg.mode == "specific_tier_only":
        passed = int(verdict_cfg.specific_tier) in passing_tiers
    else:
        raise ValueError(f"Unknown VerdictConfig.mode={verdict_cfg.mode!r}")

    if passed:
        best_tier = max(
            passing_tiers if verdict_cfg.mode != "specific_tier_only" else [int(verdict_cfg.specific_tier)],
            key=lambda ep: float(tier_results[ep]["lines"][primary]["gain"]),
        )
        best_res = tier_results[best_tier]["lines"][primary]
        taught_lt_base = (
            best_res["taught_mean"] is not None
            and best_res["untrained_mean"] is not None
            and float(best_res["taught_mean"]) < float(best_res["untrained_mean"])
        )
        verdict_code = "LEARNED_DETECTED_TAUGHT_WORSE_THAN_BASE" if taught_lt_base else "LEARNED_DETECTED"
        note = (
            "留下了例题专属的东西，但整体变差"
            if taught_lt_base
            else "至少一档满足判据，可交负责人定是否做比教法"
        )
    elif orig_passing_tiers:
        best_tier = None
        taught_lt_base = False
        verdict_code = "MEMORIZED_ORIGINALS_ONLY"
        note = "记住了例题，没检出能用到新题；停，报收获的区间上界"
    else:
        best_tier = None
        taught_lt_base = False
        verdict_code = "NO_LEARNING_DETECTED"
        note = "这 3 档训练量下没检出学进去；停，报收获的区间上界"

    return {
        "verdict": verdict_code,
        "passed": passed,
        "passing_tiers": passing_tiers,
        "orig_passing_tiers": orig_passing_tiers,
        "best_tier": best_tier,
        "taught_worse_than_base": taught_lt_base,
        "note": note,
        "verdict_config": verdict_cfg.to_dict(),
        "ci_9833_note": "98.33% CI (alpha=0.05/3) is reported alongside 95% CI strictly as a strength note and does not alter verdict.",
    }


def compute_response_telemetry_by_model(
    records: Sequence[Mapping[str, Any]],
    expected_models: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Item 7: report empty, missing-\\boxed, and truncated rates for ALL 7 models."""
    out: Dict[str, Dict[str, Any]] = {}
    for m in expected_models:
        n_scored = 0
        n_empty = 0
        n_missing_boxed = 0
        n_truncated = 0
        n_correct = 0
        for r in records:
            if str(r.get("model_name", "")) != str(m):
                continue
            n_scored += int(r.get("n_scored", 0) or 0)
            n_empty += int(r.get("n_empty", 0) or 0)
            n_missing_boxed += int(r.get("n_missing_boxed", r.get("n_incorrect_format", 0)) or 0)
            n_truncated += int(r.get("n_truncated", 0) or 0)
            n_correct += int(r.get("n_correct", 0) or 0)
        denom = max(1, n_scored)
        out[str(m)] = {
            "n_scored": n_scored,
            "n_empty": n_empty,
            "empty_rate": round(n_empty / denom, 6),
            "n_missing_boxed": n_missing_boxed,
            "missing_boxed_rate": round(n_missing_boxed / denom, 6),
            "n_truncated": n_truncated,
            "truncated_rate": round(n_truncated / denom, 6),
            "n_correct": n_correct,
            "overall_raw_acc": round(n_correct / denom, 6),
        }
    return out


def compute_full_stats(
    *,
    records: Sequence[Mapping[str, Any]],
    expected_items: Sequence[Mapping[str, Any]],
    train_metrics: Optional[Mapping[str, Mapping[str, Any]]] = None,
    verdict_cfg: Optional[VerdictConfig] = None,
    n_boot: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    expected_k: int = 16,
    validate: bool = True,
) -> Dict[str, Any]:
    cfg = verdict_cfg or VerdictConfig()
    eff_alpha = cfg.effective_alpha()
    expected_models = [BASE_MODEL_NAME]
    for ep in cfg.tiers:
        expected_models.append(adapter_name(ep, "A"))
        expected_models.append(adapter_name(ep, "B"))

    val_info = None
    if validate:
        val_info = validate_exam_records(
            records,
            expected_items=expected_items,
            expected_models=expected_models,
            expected_k=expected_k,
        )

    score_map: Dict[Tuple[str, str, str, str], float] = {
        (str(rec["model_name"]), str(rec["item_type"]), str(rec["source_id"]), str(rec["variant_id"])): float(rec["accuracy"])
        for rec in records
    }
    half_of: Dict[str, str] = {str(it["source_id"]): str(it["half"]) for it in expected_items}

    lines = ("self_built", "author", "all_hw", "original")
    tier_results: Dict[int, Dict[str, Any]] = {}

    for ep in cfg.tiers:
        m_a = adapter_name(ep, "A")
        m_b = adapter_name(ep, "B")
        line_out: Dict[str, Any] = {}
        line_no_ge90: Dict[str, Any] = {}

        for line in lines:
            base_s = _problem_scores_for_line(score_map, expected_items, BASE_MODEL_NAME, line)
            a_s = _problem_scores_for_line(score_map, expected_items, m_a, line)
            b_s = _problem_scores_for_line(score_map, expected_items, m_b, line)
            sids_a = sorted(s for s in a_s if half_of[s] == "A")
            sids_b = sorted(s for s in b_s if half_of[s] == "B")
            gains_a = [a_s[s] - b_s[s] for s in sids_a]
            gains_b = [b_s[s] - a_s[s] for s in sids_b]

            boot = stratified_split_half_gain(
                gains_a=gains_a,
                gains_b=gains_b,
                n_boot=n_boot,
                seed=seed,
                alpha=eff_alpha,
                note_alpha=BONFERRONI_ALPHA_3TIERS,
            )

            # Item 8: equal-weight 0.5*(mean_A + mean_B) for ALL three raw scores!
            if sids_a and sids_b:
                taught_a = sum(a_s[s] for s in sids_a) / len(sids_a)
                taught_b = sum(b_s[s] for s in sids_b) / len(sids_b)
                untaught_a = sum(b_s[s] for s in sids_a) / len(sids_a)
                untaught_b = sum(a_s[s] for s in sids_b) / len(sids_b)
                base_a = sum(base_s[s] for s in sids_a) / len(sids_a)
                base_b = sum(base_s[s] for s in sids_b) / len(sids_b)
                taught_mean = 0.5 * (taught_a + taught_b)
                untaught_mean = 0.5 * (untaught_a + untaught_b)
                untrained_mean = 0.5 * (base_a + base_b)
                if abs((taught_mean - untaught_mean) - float(boot["gain"])) >= 1e-12:
                    raise AssertionError(
                        f"Equal-weight identity failed for ep={ep} line={line}: "
                        f"taught-untaught={taught_mean - untaught_mean} != gain={boot['gain']}"
                    )
            else:
                taught_a = taught_b = untaught_a = untaught_b = base_a = base_b = None
                taught_mean = untaught_mean = untrained_mean = None

            boot.update(
                {
                    "untrained_mean": untrained_mean,
                    "untaught_mean": untaught_mean,
                    "taught_mean": taught_mean,
                    "untrained_mean_a": base_a,
                    "untrained_mean_b": base_b,
                    "untaught_mean_a": untaught_a,
                    "untaught_mean_b": untaught_b,
                    "taught_mean_a": taught_a,
                    "taught_mean_b": taught_b,
                    "taught_minus_untaught_eq_gain": True if boot["available"] else None,
                }
            )
            if boot["available"]:
                boot["mde_100v100"] = estimate_method_comparison_mde(
                    ci_width=boot["ci_width"],
                    se_boot=boot["se_boot"],
                    n_total=boot["n_total"],
                    alpha=eff_alpha,
                    n_per_method=100,
                )
            line_out[line] = boot

            a_ng = _problem_scores_for_line(score_map, expected_items, m_a, line, exclude_ge90=True)
            b_ng = _problem_scores_for_line(score_map, expected_items, m_b, line, exclude_ge90=True)
            ga_ng = [a_ng[s] - b_ng[s] for s in sorted(a_ng) if half_of[s] == "A"]
            gb_ng = [b_ng[s] - a_ng[s] for s in sorted(b_ng) if half_of[s] == "B"]
            ng_boot = stratified_split_half_gain(
                gains_a=ga_ng,
                gains_b=gb_ng,
                n_boot=n_boot,
                seed=seed,
                alpha=eff_alpha,
                note_alpha=BONFERRONI_ALPHA_3TIERS,
            )
            ng_boot["descriptive_only"] = True
            line_no_ge90[line] = ng_boot

        tm_entry = {m: train_metrics[m] for m in (m_a, m_b) if train_metrics and m in train_metrics}
        tier_results[ep] = {
            "epochs": ep,
            "model_A": m_a,
            "model_B": m_b,
            "lines": line_out,
            "lines_excl_ge90_descriptive": line_no_ge90,
            "train_metrics": tm_entry,
        }

    verdict = evaluate_verdict(tier_results, cfg)
    ref_tier = verdict["best_tier"] if verdict["best_tier"] is not None else max(cfg.tiers)
    ref_mde = tier_results[ref_tier]["lines"][cfg.primary_line].get("mde_100v100")
    telemetry_by_model = compute_response_telemetry_by_model(records, expected_models)

    ge90_counts = {
        "orig_ge90": sum(1 for it in expected_items if it["item_type"] == "original" and it.get("pre_ge90")),
        "self_hw_ge90": sum(1 for it in expected_items if it["item_type"] == "homework" and it["line"] == "self_built" and it.get("pre_ge90")),
        "author_hw_ge90": sum(1 for it in expected_items if it["item_type"] == "homework" and it["line"] == "author" and it.get("pre_ge90")),
    }

    return {
        "validation": val_info,
        "verdict": verdict,
        "tiers": {str(k): v for k, v in tier_results.items()},
        "reference_mde_tier": ref_tier,
        "reference_mde_100v100": ref_mde,
        "response_telemetry_by_model": telemetry_by_model,
        "ge90_counts_descriptive": ge90_counts,
        "caveats": [
            "Single training seed (42) per tier.",
            "Training loss uses per-dialogue equal weight; pre/post eval loss uses token-weighted mean.",
            "Picking best of 3 tiers is optimistic; do not report selected gain as final unbiased effect size.",
            "98.33% CI (alpha=0.05/3) is reported alongside 95% CI strictly as a strength note, not changing verdict.",
            "Only measures near-transfer of one 8B model; does not generalize to human learners.",
        ],
        "n_boot": n_boot,
        "seed": seed,
    }
