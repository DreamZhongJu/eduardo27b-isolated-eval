"""Item 131 Step 1 statistics: zero-point G_hat, multi-ruler paired bootstrap, truncation & >=75% split.

Exact formula parity with ``training.routeA_reward.simple_reward``:
  - ``wnorm_weight(n_correct) = 1 + max(0, ln((1 - p~)/p~))`` where ``p~ = (n_correct + 0.5) / 17``
  - ``wnorm_normalized_gain(p_post, p_pre) = (p_post - p_pre)/(1 - p_pre)`` if ``p_post > p_pre`` else ``p_post - p_pre``
  - Self-built weighted G_hat (G/W) per problem: ``sum_v w_v * g_hat_v / sum_v w_v``
  - Author near-transfer unweighted G_hat per problem: ``g_hat(p_post, p_pre)``
  - Primary unit of inference: the 100 example problems (``source_id``), paired across arms and rulers,
    10,000 bootstrap draws, seed=42, 95% percentile CI.
"""
from __future__ import annotations

import math
import random
from typing import Any, Mapping, Optional, Sequence

from training.item131_scorecard_zero.config import (
    ARM_C3_THINK,
    ARM_EDUARDO,
    ARM_EXAMPLE_ONLY,
    ARM_NO_NOTES,
    ARM_SFT,
    BOOTSTRAP_ALPHA,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CROSS_BATCH_ARMS,
    HIGH_PRETEST_THRESHOLD,
    LENGTH_RULERS,
)


def wnorm_weight(n_correct_16: int) -> float:
    """Exact match to ``training.routeA_reward.simple_reward.wnorm_weight``."""
    p_tilde = (float(n_correct_16) + 0.5) / 17.0
    return 1.0 + max(0.0, math.log((1.0 - p_tilde) / p_tilde))


def wnorm_normalized_gain(p_post: float, p_pre: float) -> float:
    """Exact match to ``training.routeA_reward.simple_reward.wnorm_normalized_gain``."""
    if p_post > p_pre:
        return (p_post - p_pre) / (1.0 - p_pre)
    return p_post - p_pre


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    pos = max(0.0, min(1.0, float(q))) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = BOOTSTRAP_ALPHA,
) -> dict[str, Any]:
    """Nonparametric bootstrap over problem-level values."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None}
    obs = sum(vals) / n
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(int(n_boot)):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        draws.append(s / n)
    draws.sort()
    return {
        "n": n,
        "mean": obs,
        "ci_lo": _percentile(draws, alpha / 2.0),
        "ci_hi": _percentile(draws, 1.0 - alpha / 2.0),
    }


def _bootstrap_paired_diff(
    a_by_pid: Mapping[str, float],
    b_by_pid: Mapping[str, float],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = BOOTSTRAP_ALPHA,
) -> dict[str, Any]:
    common = sorted(set(a_by_pid) & set(b_by_pid))
    if not common:
        return {"n": 0, "mean_a": None, "mean_b": None, "diff": None, "ci_lo": None, "ci_hi": None}
    diffs = [float(a_by_pid[p]) - float(b_by_pid[p]) for p in common]
    ci = bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed, alpha=alpha)
    return {
        "n": len(common),
        "mean_a": sum(float(a_by_pid[p]) for p in common) / len(common),
        "mean_b": sum(float(b_by_pid[p]) for p in common) / len(common),
        "diff": ci["mean"],
        "ci_lo": ci["ci_lo"],
        "ci_hi": ci["ci_hi"],
    }


def _mean_if_any(xs: Sequence[float]) -> Optional[float]:
    return (sum(xs) / len(xs)) if xs else None


def _item_rates_from_outcomes(outcomes: Sequence[int]) -> float:
    return (sum(outcomes) / len(outcomes)) if outcomes else 0.0


def _index_records(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, list[Mapping[str, Any]]]]:
    """Group records as arm -> source_id -> list[slot_record]."""
    out: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for rec in records:
        if rec.get("tech_failed", False) or int(rec.get("failures", 0) or 0) > 0:
            raise ValueError(
                f"Cannot run strict statistics with failed record: arm={rec.get('arm')} "
                f"source_id={rec.get('source_id')} slot={rec.get('slot_id')}"
            )
        arm = str(rec["arm"])
        sid = str(rec["source_id"])
        out.setdefault(arm, {}).setdefault(sid, []).append(rec)
    return out


def _per_item_outcomes_for_arm_problem(
    slots: Sequence[Mapping[str, Any]],
    *,
    line: str,
    ruler: str,
) -> dict[str, list[int]]:
    """Collect concatenated binary outcomes (by ruler) per variant_id across slots of one problem."""
    out: dict[str, list[int]] = {}
    field = "selfbuilt_variants_results" if line == "selfbuilt" else "author_variant_result"
    for sl in slots:
        if line == "selfbuilt":
            for vr in sl.get(field) or []:
                vid = str(vr["variant_id"])
                out.setdefault(vid, []).extend(int(x) for x in vr["correct_by_ruler"][ruler])
        else:
            ar = sl.get(field)
            if ar is not None:
                vid = str(ar.get("variant_id", "author_transfer"))
                out.setdefault(vid, []).extend(int(x) for x in ar["correct_by_ruler"][ruler])
    return out


def _zero_point_for_direction(
    no_notes_by_pid: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    line: str,
    ruler: str,
    pre_slice: slice,
    post_slice: slice,
    n_boot: int,
    seed: int,
    alpha: float,
) -> dict[str, Any]:
    """Compute zero-point raw delta and G_hat using one 16-attempt half as pre and the other as post."""
    raw_by_pid: dict[str, float] = {}
    ghat_by_pid: dict[str, float] = {}
    p_pre_by_pid: dict[str, float] = {}
    p_post_by_pid: dict[str, float] = {}

    for sid, slots in sorted(no_notes_by_pid.items()):
        per_var = _per_item_outcomes_for_arm_problem(slots, line=line, ruler=ruler)
        if not per_var:
            continue
        p_pres: list[float] = []
        p_posts: list[float] = []
        raw_ds: list[float] = []
        if line == "selfbuilt":
            g_sum = 0.0
            w_sum = 0.0
            for vid, seq in sorted(per_var.items()):
                h_pre = seq[pre_slice]
                h_post = seq[post_slice]
                if len(h_pre) != 16 or len(h_post) != 16:
                    raise ValueError(
                        f"no_notes expected 16+16 attempts for {sid}/{vid}, got {len(h_pre)}+{len(h_post)}"
                    )
                n_pre = sum(h_pre)
                p_pre = n_pre / 16.0
                p_post = sum(h_post) / 16.0
                w = wnorm_weight(n_pre)
                g_sum += w * wnorm_normalized_gain(p_post, p_pre)
                w_sum += w
                p_pres.append(p_pre)
                p_posts.append(p_post)
                raw_ds.append(p_post - p_pre)
            ghat_by_pid[sid] = (g_sum / w_sum) if w_sum > 0 else 0.0
        else:
            vals: list[float] = []
            for vid, seq in sorted(per_var.items()):
                h_pre = seq[pre_slice]
                h_post = seq[post_slice]
                if len(h_pre) != 16 or len(h_post) != 16:
                    raise ValueError(
                        f"no_notes expected 16+16 attempts for {sid}/{vid}, got {len(h_pre)}+{len(h_post)}"
                    )
                p_pre = sum(h_pre) / 16.0
                p_post = sum(h_post) / 16.0
                vals.append(wnorm_normalized_gain(p_post, p_pre))
                p_pres.append(p_pre)
                p_posts.append(p_post)
                raw_ds.append(p_post - p_pre)
            ghat_by_pid[sid] = sum(vals) / len(vals)
        p_pre_by_pid[sid] = sum(p_pres) / len(p_pres)
        p_post_by_pid[sid] = sum(p_posts) / len(p_posts)
        raw_by_pid[sid] = sum(raw_ds) / len(raw_ds)

    return {
        "p_pre": bootstrap_mean_ci(list(p_pre_by_pid.values()), n_boot=n_boot, seed=seed, alpha=alpha),
        "p_post": bootstrap_mean_ci(list(p_post_by_pid.values()), n_boot=n_boot, seed=seed, alpha=alpha),
        "raw_delta": bootstrap_mean_ci(list(raw_by_pid.values()), n_boot=n_boot, seed=seed, alpha=alpha),
        "g_hat": bootstrap_mean_ci(list(ghat_by_pid.values()), n_boot=n_boot, seed=seed, alpha=alpha),
        "_raw_by_pid": raw_by_pid,
        "_ghat_by_pid": ghat_by_pid,
    }


def _arm_metrics_at_ruler(
    *,
    arm_by_pid: Mapping[str, Sequence[Mapping[str, Any]]],
    no_notes_by_pid: Mapping[str, Sequence[Mapping[str, Any]]],
    problems_by_pid: Mapping[str, Mapping[str, Any]],
    line: str,
    ruler: str,
    n_boot: int,
    seed: int,
    alpha: float,
) -> dict[str, Any]:
    """Per-problem ordinary accuracy, raw gain, and G_hat (both vs matched no_notes Half A and ref pretest)."""
    acc_by_pid: dict[str, float] = {}
    delta_vs_nnA: dict[str, float] = {}
    ghat_vs_nnA: dict[str, float] = {}
    delta_vs_ref: dict[str, float] = {}
    ghat_vs_ref: dict[str, float] = {}
    item_acc_vals: list[float] = []

    for sid, slots in sorted(arm_by_pid.items()):
        prob = problems_by_pid.get(sid, {})
        ref_map: dict[str, tuple[float, int]] = {}
        if line == "selfbuilt":
            for v in prob.get("selfbuilt_variants") or []:
                if "ref_pretest_p_pre" in v:
                    ref_map[str(v["variant_id"])] = (
                        float(v["ref_pretest_p_pre"]),
                        int(v["ref_pretest_n_correct"]),
                    )
        else:
            av = prob.get("author_variant")
            if isinstance(av, Mapping) and "ref_pretest_p_pre" in av:
                ref_map["author_transfer"] = (
                    float(av["ref_pretest_p_pre"]),
                    int(av["ref_pretest_n_correct"]),
                )

        nn_per_var = (
            _per_item_outcomes_for_arm_problem(no_notes_by_pid[sid], line=line, ruler=ruler)
            if sid in no_notes_by_pid
            else {}
        )
        per_var_by_slot: dict[str, list[float]] = {}
        for sl in slots:
            if line == "selfbuilt":
                for vr in sl.get("selfbuilt_variants_results") or []:
                    vid = str(vr["variant_id"])
                    r_val = _item_rates_from_outcomes(vr["correct_by_ruler"][ruler])
                    per_var_by_slot.setdefault(vid, []).append(r_val)
            else:
                ar = sl.get("author_variant_result")
                if ar is not None:
                    vid = str(ar.get("variant_id", "author_transfer"))
                    r_val = _item_rates_from_outcomes(ar["correct_by_ruler"][ruler])
                    per_var_by_slot.setdefault(vid, []).append(r_val)

        if not per_var_by_slot:
            continue

        var_means: dict[str, float] = {vid: sum(vs) / len(vs) for vid, vs in per_var_by_slot.items()}
        acc_by_pid[sid] = sum(var_means.values()) / len(var_means)
        item_acc_vals.extend(var_means.values())

        # Matched-length vs no_notes Half A (0:16)
        if nn_per_var:
            d_list: list[float] = []
            if line == "selfbuilt":
                g_sum = 0.0
                w_sum = 0.0
                for vid, p_post_mean in sorted(var_means.items()):
                    if vid not in nn_per_var or len(nn_per_var[vid]) < 16:
                        continue
                    h_pre = nn_per_var[vid][:16]
                    n_pre = sum(h_pre)
                    p_pre = n_pre / 16.0
                    w = wnorm_weight(n_pre)
                    # Compute G_hat per slot (matches standard evaluation!) then average across slots
                    slot_g = sum(wnorm_normalized_gain(pp, p_pre) for pp in per_var_by_slot[vid]) / len(per_var_by_slot[vid])
                    g_sum += w * slot_g
                    w_sum += w
                    d_list.append(p_post_mean - p_pre)
                if w_sum > 0:
                    ghat_vs_nnA[sid] = g_sum / w_sum
            else:
                g_list: list[float] = []
                for vid, p_post_mean in sorted(var_means.items()):
                    if vid not in nn_per_var or len(nn_per_var[vid]) < 16:
                        continue
                    p_pre = sum(nn_per_var[vid][:16]) / 16.0
                    slot_g = sum(wnorm_normalized_gain(pp, p_pre) for pp in per_var_by_slot[vid]) / len(per_var_by_slot[vid])
                    g_list.append(slot_g)
                    d_list.append(p_post_mean - p_pre)
                if g_list:
                    ghat_vs_nnA[sid] = sum(g_list) / len(g_list)
            if d_list:
                delta_vs_nnA[sid] = sum(d_list) / len(d_list)

        # Reference vs T-051 pretest_ckpt.jsonl
        if ref_map:
            dr_list: list[float] = []
            if line == "selfbuilt":
                gr_sum = 0.0
                wr_sum = 0.0
                for vid, p_post_mean in sorted(var_means.items()):
                    if vid not in ref_map:
                        continue
                    p_pre, n_pre = ref_map[vid]
                    w = wnorm_weight(n_pre)
                    slot_g = sum(wnorm_normalized_gain(pp, p_pre) for pp in per_var_by_slot[vid]) / len(per_var_by_slot[vid])
                    gr_sum += w * slot_g
                    wr_sum += w
                    dr_list.append(p_post_mean - p_pre)
                if wr_sum > 0:
                    ghat_vs_ref[sid] = gr_sum / wr_sum
            else:
                gr_list: list[float] = []
                for vid, p_post_mean in sorted(var_means.items()):
                    if vid not in ref_map:
                        continue
                    p_pre, _ = ref_map[vid]
                    slot_g = sum(wnorm_normalized_gain(pp, p_pre) for pp in per_var_by_slot[vid]) / len(per_var_by_slot[vid])
                    gr_list.append(slot_g)
                    dr_list.append(p_post_mean - p_pre)
                if gr_list:
                    ghat_vs_ref[sid] = sum(gr_list) / len(gr_list)
            if dr_list:
                delta_vs_ref[sid] = sum(dr_list) / len(dr_list)

    return {
        "ordinary_acc": bootstrap_mean_ci(list(acc_by_pid.values()), n_boot=n_boot, seed=seed, alpha=alpha),
        "item_weighted_ordinary_acc": _mean_if_any(item_acc_vals),
        "raw_delta_vs_no_notes_halfA": bootstrap_mean_ci(list(delta_vs_nnA.values()), n_boot=n_boot, seed=seed, alpha=alpha),
        "g_hat_vs_no_notes_halfA": bootstrap_mean_ci(list(ghat_vs_nnA.values()), n_boot=n_boot, seed=seed, alpha=alpha),
        "raw_delta_vs_ref_pretest": bootstrap_mean_ci(list(delta_vs_ref.values()), n_boot=n_boot, seed=seed, alpha=alpha),
        "g_hat_vs_ref_pretest": bootstrap_mean_ci(list(ghat_vs_ref.values()), n_boot=n_boot, seed=seed, alpha=alpha),
        "_acc_by_pid": acc_by_pid,
    }


def _length_stats_for_arm(slots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tok_lens: list[int] = []
    n_gt_800 = 0
    n_gt_1024 = 0
    n_hit_2048 = 0
    finish_reason_counts: dict[str, int] = {}
    no_boxed: dict[str, int] = {str(r): 0 for r in LENGTH_RULERS}
    corr_sum: dict[str, int] = {str(r): 0 for r in LENGTH_RULERS}

    def _visit(vr: Mapping[str, Any]) -> None:
        nonlocal n_gt_800, n_gt_1024, n_hit_2048
        for tl in vr.get("tok_lens") or []:
            tok_lens.append(int(tl))
        n_gt_800 += int(vr.get("n_gt_800", 0) or 0)
        n_gt_1024 += int(vr.get("n_gt_1024", 0) or 0)
        n_hit_2048 += int(vr.get("n_hit_2048", 0) or 0)
        for fk, fv in (vr.get("finish_reason_counts") or {}).items():
            ks = str(fk)
            finish_reason_counts[ks] = finish_reason_counts.get(ks, 0) + int(fv or 0)
        nb_map = vr.get("no_boxed_by_ruler") or {}
        cb_map = vr.get("correct_by_ruler") or {}
        for r in LENGTH_RULERS:
            rk = str(r)
            no_boxed[rk] += int(nb_map.get(rk, 0) or 0)
            corr_sum[rk] += sum(int(x) for x in cb_map.get(rk) or [])

    for sl in slots:
        for vr in sl.get("selfbuilt_variants_results") or []:
            _visit(vr)
        ar = sl.get("author_variant_result")
        if ar is not None:
            _visit(ar)

    n = len(tok_lens)
    tok_lens.sort()
    return {
        "n_responses": n,
        "frac_gt_800": (n_gt_800 / n) if n else None,
        "frac_gt_1024": (n_gt_1024 / n) if n else None,
        "frac_hit_2048": (n_hit_2048 / n) if n else None,
        "n_gt_800": n_gt_800,
        "n_gt_1024": n_gt_1024,
        "n_hit_2048": n_hit_2048,
        "finish_reason_counts": dict(sorted(finish_reason_counts.items())),
        "mean_tok_len": (sum(tok_lens) / n) if n else None,
        "p50_tok_len": _percentile(tok_lens, 0.50) if n else None,
        "p90_tok_len": _percentile(tok_lens, 0.90) if n else None,
        "p95_tok_len": _percentile(tok_lens, 0.95) if n else None,
        "no_boxed_frac_by_ruler": {rk: (v / n) if n else None for rk, v in no_boxed.items()},
        "attempt_acc_by_ruler": {rk: (v / n) if n else None for rk, v in corr_sum.items()},
        "attempt_acc_gain_800_to_1024": ((corr_sum["1024"] - corr_sum["800"]) / n) if n else None,
        "attempt_acc_gain_1024_to_2048": ((corr_sum["2048"] - corr_sum["1024"]) / n) if n else None,
        "attempt_acc_gain_800_to_2048": ((corr_sum["2048"] - corr_sum["800"]) / n) if n else None,
    }


def _high_pretest_cross_half_split(
    *,
    by_arm_pid: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    ruler: str,
    threshold: float = HIGH_PRETEST_THRESHOLD,
) -> dict[str, Any]:
    """Descriptive only: group items by no_notes Half A (>=75%), compare vs no_notes Half B (no RTM!)."""
    nn_map = by_arm_pid.get(ARM_NO_NOTES) or {}
    high_keys: set[tuple[str, str, str]] = set()  # (line, sid, vid)
    low_keys: set[tuple[str, str, str]] = set()
    baseline_B: dict[tuple[str, str, str], float] = {}
    baseline_A: dict[tuple[str, str, str], float] = {}

    for line in ("selfbuilt", "author"):
        for sid, slots in sorted(nn_map.items()):
            per_var = _per_item_outcomes_for_arm_problem(slots, line=line, ruler=ruler)
            for vid, seq in per_var.items():
                if len(seq) < 32:
                    continue
                p_a = sum(seq[:16]) / 16.0
                p_b = sum(seq[16:32]) / 16.0
                k = (line, sid, vid)
                baseline_A[k] = p_a
                baseline_B[k] = p_b
                if p_a >= threshold:
                    high_keys.add(k)
                else:
                    low_keys.add(k)

    def _summarize_group(keys: set[tuple[str, str, str]]) -> dict[str, Any]:
        if not keys:
            return {"n_items": 0, "no_notes_halfA_mean": None, "no_notes_halfB_mean": None, "arms": {}}
        base_a = sum(baseline_A[k] for k in keys) / len(keys)
        base_b = sum(baseline_B[k] for k in keys) / len(keys)
        arm_out: dict[str, Any] = {}
        for arm in (ARM_SFT, ARM_EDUARDO, ARM_C3_THINK, ARM_EXAMPLE_ONLY):
            if arm not in by_arm_pid:
                continue
            vals: list[float] = []
            deltas_vs_b: list[float] = []
            for line, sid, vid in sorted(keys):
                slots = by_arm_pid[arm].get(sid)
                if not slots:
                    continue
                per_var = _per_item_outcomes_for_arm_problem(slots, line=line, ruler=ruler)
                if vid not in per_var or not per_var[vid]:
                    continue
                p_arm = sum(per_var[vid]) / len(per_var[vid])
                vals.append(p_arm)
                deltas_vs_b.append(p_arm - baseline_B[(line, sid, vid)])
            arm_out[arm] = {
                "n_items": len(vals),
                "mean_acc": _mean_if_any(vals),
                "mean_delta_vs_no_notes_halfB": _mean_if_any(deltas_vs_b),
            }
        return {
            "n_items": len(keys),
            "no_notes_halfA_mean": base_a,
            "no_notes_halfB_mean": base_b,
            "arms": arm_out,
        }

    return {
        "descriptive_only": True,
        "grouping_half": "no_notes_halfA_0_16",
        "baseline_half": "no_notes_halfB_16_32",
        "threshold": threshold,
        "high_pretest_ge_75": _summarize_group(high_keys),
        "other_lt_75": _summarize_group(low_keys),
    }


def _strip_private_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private_keys(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private_keys(x) for x in obj]
    return obj


def compute_item131_summary(
    *,
    records: Sequence[Mapping[str, Any]],
    problems: Sequence[Mapping[str, Any]],
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = BOOTSTRAP_ALPHA,
) -> dict[str, Any]:
    """Compute complete Item 131 Step 1 calibration summary across all rulers & arms."""
    by_arm_pid = _index_records(records)
    problems_by_pid = {str(p["source_id"]): p for p in problems}
    arms_present = sorted(by_arm_pid.keys())
    nn_map = by_arm_pid.get(ARM_NO_NOTES) or {}

    zero_point: dict[str, Any] = {}
    arms_metrics: dict[str, Any] = {}
    contrasts: dict[str, Any] = {}
    high_pretest: dict[str, Any] = {}

    for r in LENGTH_RULERS:
        rk = str(r)
        zero_point[rk] = {}
        arms_metrics[rk] = {}
        contrasts[rk] = {}
        high_pretest[rk] = _high_pretest_cross_half_split(by_arm_pid=by_arm_pid, ruler=rk)
        for line in ("selfbuilt", "author"):
            ab = _zero_point_for_direction(
                nn_map, line=line, ruler=rk, pre_slice=slice(0, 16), post_slice=slice(16, 32),
                n_boot=n_boot, seed=seed, alpha=alpha,
            )
            ba = _zero_point_for_direction(
                nn_map, line=line, ruler=rk, pre_slice=slice(16, 32), post_slice=slice(0, 16),
                n_boot=n_boot, seed=seed + 1, alpha=alpha,
            )
            sym_g = {
                p: 0.5 * (ab["_ghat_by_pid"][p] + ba["_ghat_by_pid"][p])
                for p in sorted(set(ab["_ghat_by_pid"]) & set(ba["_ghat_by_pid"]))
            }
            sym_raw = {
                p: 0.5 * (ab["_raw_by_pid"][p] + ba["_raw_by_pid"][p])
                for p in sorted(set(ab["_raw_by_pid"]) & set(ba["_raw_by_pid"]))
            }
            zero_point[rk][line] = {
                "halfA_to_halfB": _strip_private_keys(ab),
                "halfB_to_halfA": _strip_private_keys(ba),
                "symmetric_g_hat": bootstrap_mean_ci(list(sym_g.values()), n_boot=n_boot, seed=seed, alpha=alpha),
                "symmetric_raw_delta": bootstrap_mean_ci(list(sym_raw.values()), n_boot=n_boot, seed=seed, alpha=alpha),
            }

            acc_maps: dict[str, dict[str, float]] = {}
            arms_metrics[rk][line] = {}
            for arm in (ARM_SFT, ARM_EDUARDO, ARM_C3_THINK, ARM_EXAMPLE_ONLY):
                if arm not in by_arm_pid:
                    continue
                m = _arm_metrics_at_ruler(
                    arm_by_pid=by_arm_pid[arm],
                    no_notes_by_pid=nn_map,
                    problems_by_pid=problems_by_pid,
                    line=line,
                    ruler=rk,
                    n_boot=n_boot,
                    seed=seed,
                    alpha=alpha,
                )
                acc_maps[arm] = m["_acc_by_pid"]
                arms_metrics[rk][line][arm] = {
                    **_strip_private_keys(m),
                    "cross_batch": (arm in CROSS_BATCH_ARMS),
                }

            contrasts[rk][line] = {}
            for a, b, is_cb in (
                (ARM_SFT, ARM_EDUARDO, False),
                (ARM_SFT, ARM_C3_THINK, True),
                (ARM_EDUARDO, ARM_C3_THINK, True),
            ):
                if a in acc_maps and b in acc_maps:
                    res = _bootstrap_paired_diff(acc_maps[a], acc_maps[b], n_boot=n_boot, seed=seed, alpha=alpha)
                    contrasts[rk][line][f"{a}_minus_{b}"] = {**res, "cross_batch": is_cb}

    length_stats: dict[str, Any] = {}
    for arm in arms_present:
        flat_slots = [sl for sl_list in by_arm_pid[arm].values() for sl in sl_list]
        length_stats[arm] = _length_stats_for_arm(flat_slots)

    # Pre-registered gate (memo Section 3):
    # At max_tokens=2048, check "SFT - Eduardo" ordinary accuracy diff CI lower bound > 0.
    sb_2048 = (contrasts.get("2048", {}).get("selfbuilt", {}) or {}).get("SFT_minus_Eduardo") or {}
    auth_2048 = (contrasts.get("2048", {}).get("author", {}) or {}).get("SFT_minus_Eduardo") or {}
    sb_lo = sb_2048.get("ci_lo")
    auth_lo = auth_2048.get("ci_lo")
    sb_ok = (sb_lo is not None) and (float(sb_lo) > 0.0)
    auth_ok = (auth_lo is not None) and (float(auth_lo) > 0.0)

    if sb_lo is None or auth_lo is None:
        gate_verdict = "INCOMPLETE_MISSING_MAIN_PAIR"
    elif sb_ok and auth_ok:
        gate_verdict = "LEAD_NOT_FROM_TRUNCATION_BOTH_LINES"
    elif sb_ok or auth_ok:
        gate_verdict = "MAIN_CLAIM_NEEDS_RECHECK_ONE_LINE_CROSSES_ZERO"
    else:
        gate_verdict = "MAIN_CLAIM_NEEDS_RECHECK_BOTH_LINES_CROSS_ZERO"

    return {
        "arms_present": arms_present,
        "cross_batch_arms": list(CROSS_BATCH_ARMS),
        "ruler_interpretation": "post_hoc_length_cap_sensitivity",
        "ruler_equivalence_disclaimer": (
            "All 800/1024 metrics are post-hoc truncations of single 2048-token generations; "
            "they are NOT equivalent to re-generating with max_tokens=800 or max_tokens=1024."
        ),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "gate_verdict": gate_verdict,
        "gate_2048_selfbuilt_ci_lo_gt_0": bool(sb_ok),
        "gate_2048_author_ci_lo_gt_0": bool(auth_ok),
        "zero_point": zero_point,
        "arms_metrics": arms_metrics,
        "contrasts_ordinary_acc": contrasts,
        "length_stats": length_stats,
        "high_pretest_cross_half": high_pretest,
    }
