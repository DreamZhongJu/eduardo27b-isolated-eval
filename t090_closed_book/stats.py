"""T-090 split-half gain statistics, bootstrap CI, MDE for '比教法', and configurable verdict."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import (
    BASE_MODEL_NAME,
    DEFAULT_BOOTSTRAP_ALPHA,
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_EPOCHS_TIERS,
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
    """Strictly validate completeness, unique keys, exact k attempts, and <= 1% failure rate."""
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
    """Return {source_id: mean_score_across_items_in_line} for one model."""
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
        val = score_map[(model, it_type, sid, vid)]
        buckets[sid].append(float(val))
    return {sid: sum(vs) / len(vs) for sid, vs in buckets.items() if vs}


def stratified_split_half_gain(
    *,
    gains_a: Sequence[float],
    gains_b: Sequence[float],
    n_boot: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = DEFAULT_BOOTSTRAP_ALPHA,
) -> Dict[str, Any]:
    """Compute equal-weight split-half gain ``0.5*(mean_A + mean_B)`` with stratified bootstrap CI.

    Resamples Half A and Half B independently with replacement ``n_boot`` times.
    """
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
            "se_boot": None,
            "alpha": alpha,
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
        "se_boot": se_boot,
        "alpha": alpha,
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
    """Convert T-090 CI width / SE into detectable difference for '比教法' (100 probs/arm).

    Derivation (documented clearly per Inbox #2 item 1):
      - T-090 estimates ``gain = 0.5 * (mean_A + mean_B)`` over ``n_total`` problems
        (``n_A = n_B = 100`` -> ``n_total = 200``), with standard error ``SE_200 = sigma_g / sqrt(n_total)``.
      - For comparing TWO independent teaching methods with ``n_per_method = 100`` problems each:
        ``SE_diff_indep = sqrt(2 * sigma_g^2 / n_per_method) = SE_200 * sqrt(2 * n_total / n_per_method)``
        When ``n_total=200, n_per_method=100``, ``sqrt(2 * 200 / 100) = 2.0`` -> ``SE_diff_indep = 2 * SE_200``.
      - From CI width (two-sided 95%, z=1.95996):
        * Barely-significant threshold (50% power, alpha=0.05): ``1.96 * SE_diff_indep = ci_width * sqrt(2*n_total/n_per_method)/2 = ci_width`` (at 200 vs 100+100).
        * Standard 80% power MDE (alpha=0.05, power=0.80, factor z_a/2 + z_b = 1.96 + 0.8416 = 2.8016):
          ``MDE_80 = (2.8016 / 1.9600) * ci_width ≈ 1.4294 * ci_width``.
      - Paired-problem sensitivity (if both methods share the same 100 problems with correlation ``rho=0.5``):
        ``SE_diff_paired_rho05 = SE_200 * sqrt(2 * (1 - 0.5) * n_total / n_per_method) = sqrt(2) * SE_200``.
    """
    if n_total <= 0 or n_per_method <= 0:
        return {"available": False}
    z_crit = 1.959963984540054  # two-sided 95% normal quantile (alpha=0.05)
    z_power80 = 0.8416212335729143
    # If ci_width came from a different alpha (e.g., bonferroni alpha=0.05/3), invert with matching z
    if abs(float(alpha) - 0.05) < 1e-9:
        z_ci = z_crit
    elif abs(float(alpha) - (0.05 / 3.0)) < 1e-5:
        z_ci = 2.393980005167247  # two-sided 98.333% normal quantile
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
    """Apply configurable verdict rule (default = exact Card v1 rule)."""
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

    if verdict_cfg.mode == "any_tier_ci_low_gt_0":
        passed = len(passing_tiers) >= 1
    elif verdict_cfg.mode == "bonferroni_alpha":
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
    }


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
    """Compute complete T-090 Stage 1 statistical summary."""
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

    score_map: Dict[Tuple[str, str, str, str], float] = {}
    for rec in records:
        key = (
            str(rec["model_name"]),
            str(rec["item_type"]),
            str(rec["source_id"]),
            str(rec["variant_id"]),
        )
        score_map[key] = float(rec["accuracy"])

    half_of: Dict[str, str] = {}
    for it in expected_items:
        half_of[str(it["source_id"])] = str(it["half"])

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
            all_sids = sids_a + sids_b

            boot = stratified_split_half_gain(
                gains_a=gains_a,
                gains_b=gains_b,
                n_boot=n_boot,
                seed=seed,
                alpha=eff_alpha,
            )
            taught_vals = [a_s[s] for s in sids_a] + [b_s[s] for s in sids_b]
            untaught_vals = [b_s[s] for s in sids_a] + [a_s[s] for s in sids_b]
            base_vals = [base_s[s] for s in all_sids]
            boot.update(
                {
                    "untrained_mean": (sum(base_vals) / len(base_vals)) if base_vals else None,
                    "untaught_mean": (sum(untaught_vals) / len(untaught_vals)) if untaught_vals else None,
                    "taught_mean": (sum(taught_vals) / len(taught_vals)) if taught_vals else None,
                    "m_a_mean_on_all": (sum(a_s[s] for s in all_sids) / len(all_sids)) if all_sids else None,
                    "m_b_mean_on_all": (sum(b_s[s] for s in all_sids) / len(all_sids)) if all_sids else None,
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

            # Descriptive-only: drop items with pretest >= 90%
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
            )
            ng_boot["descriptive_only"] = True
            line_no_ge90[line] = ng_boot

        tm_entry = {}
        if train_metrics:
            for m in (m_a, m_b):
                if m in train_metrics:
                    tm_entry[m] = train_metrics[m]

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
        "ge90_counts_descriptive": ge90_counts,
        "caveats": [
            "Single training seed (42) per tier.",
            "Picking best of 3 tiers is optimistic; do not report selected gain as final unbiased effect size.",
            "Only measures near-transfer of one 8B model; does not generalize to human learners.",
        ],
        "n_boot": n_boot,
        "seed": seed,
    }
