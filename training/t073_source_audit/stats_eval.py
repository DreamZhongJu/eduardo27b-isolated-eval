"""Frozen T-073 unblinding, stratified estimation, cluster bootstrap, and G/W decomposition."""
from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence

from .constants import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    DECOMP_GROUPS,
    DIALOGUE_INDICES,
    EVAL_ARMS,
    PICK_PER_STRATUM,
    STATS_VERSION,
    STRATUM_WEIGHTS,
    VALID_LABELS,
)


class StatsError(ValueError):
    """Raised when unblinding mapping, labels, or denominators are invalid."""


def label_to_decomp_group(label: str) -> str:
    if label == "A":
        return "A"
    if label == "B":
        return "B"
    if label in ("C", "D"):
        return "C+D"
    if label == "N":
        return "N"
    if label == "X":
        return "X"
    raise StatsError("invalid label for decomposition")


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise StatsError("cannot compute quantile of empty sequence")
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def stratified_cluster_bootstrap_ci(
    u_topic_diffs: Sequence[float],
    f_topic_diffs: Sequence[float],
    *,
    w_u: float = float(STRATUM_WEIGHTS["U"]),
    w_f: float = float(STRATUM_WEIGHTS["F"]),
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Resample topics with replacement within U and F independently."""
    nu = len(u_topic_diffs)
    nf = len(f_topic_diffs)
    if nu == 0 or nf == 0:
        raise StatsError("empty stratum in bootstrap")
    rng = random.Random(seed)
    samples: list[float] = []
    inv_nu = 1.0 / nu
    inv_nf = 1.0 / nf
    for _ in range(replicates):
        mean_u = sum(u_topic_diffs[rng.randrange(nu)] for _ in range(nu)) * inv_nu
        mean_f = sum(f_topic_diffs[rng.randrange(nf)] for _ in range(nf)) * inv_nf
        samples.append(w_u * mean_u + w_f * mean_f)
    samples.sort()
    return _quantile(samples, 0.025), _quantile(samples, 0.975)


def evaluate_unblinded(
    *,
    labels_by_blind_id: Mapping[str, Mapping[str, Any]],
    mapping_rows: Sequence[Mapping[str, Any]],
    source_records_by_key: Mapping[tuple[str, str, int], Mapping[str, Any]],
    expected_per_stratum: int = PICK_PER_STRATUM,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Join frozen blind labels with mapping and source outcomes, then compute all metrics.

    Keeps full denominators everywhere; never silently drops or zeroes missing/failed items.
    """
    expected_total = expected_per_stratum * 2 * len(EVAL_ARMS) * len(DIALOGUE_INDICES)
    if len(mapping_rows) != expected_total:
        raise StatsError(
            f"mapping row count mismatch: expected {expected_total}, got {len(mapping_rows)}"
        )

    seen_blind_ids: set[str] = set()
    seen_source_keys: set[tuple[str, str, int]] = set()
    topic_buckets: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        "U": {},
        "F": {},
    }

    for mrow in mapping_rows:
        bid = mrow.get("blind_id")
        stratum = mrow.get("stratum")
        arm = mrow.get("arm")
        sid = str(mrow.get("source_id", ""))
        didx = mrow.get("dialogue_idx")

        if not isinstance(bid, str) or bid in seen_blind_ids:
            raise StatsError("missing or duplicate blind_id in mapping")
        seen_blind_ids.add(bid)

        if stratum not in ("U", "F") or arm not in EVAL_ARMS:
            raise StatsError("invalid stratum or arm in mapping")
        if isinstance(didx, bool) or didx not in DIALOGUE_INDICES or not sid:
            raise StatsError("invalid source_id or dialogue_idx in mapping")

        skey = (arm, sid, didx)
        if skey in seen_source_keys:
            raise StatsError("duplicate (arm, source_id, dialogue_idx) in mapping")
        seen_source_keys.add(skey)

        if bid not in labels_by_blind_id:
            raise StatsError("missing label record for a mapped blind_id")
        if skey not in source_records_by_key:
            raise StatsError("missing source record for a mapped segment")

        lrec = labels_by_blind_id[bid]
        srec = source_records_by_key[skey]

        label = lrec.get("label")
        if label not in VALID_LABELS:
            raise StatsError("invalid label value in labels_by_blind_id")

        gw = srec.get("wnorm_g_over_w")
        if gw is None or not isinstance(gw, (int, float)) or isinstance(gw, bool):
            raise StatsError("missing or invalid wnorm_g_over_w in source record")

        gates = srec.get("gates") or {}
        leak_rej = gates.get("leak_rej")
        teach_rej = gates.get("teach_rej")
        if leak_rej not in (0, 1) or teach_rej not in (0, 1):
            raise StatsError("invalid gate flags in source record")

        finish_reason = srec.get("finish_reason")
        if finish_reason not in ("eoc", "token_budget", "max_turns"):
            raise StatsError("invalid finish_reason in source record")

        at_g = srec.get("author_transfer_g")
        at_valid = bool(srec.get("author_transfer_valid", False))
        if at_valid and (at_g is None or isinstance(at_g, bool)):
            raise StatsError("author_transfer_valid=True but author_transfer_g missing")

        joined = {
            "label": label,
            "decomp_group": label_to_decomp_group(label),
            "teacher_takeover": 1 if bool(lrec["teacher_takeover"]) else 0,
            "student_parroting": 1 if bool(lrec["student_parroting"]) else 0,
            "tech_failure": 1 if bool(lrec["tech_failure"]) else 0,
            "effective_student_turns": int(lrec["effective_student_turns"]),
            "token_budget": 1 if finish_reason == "token_budget" else 0,
            "leak_rej": int(leak_rej),
            "teach_rej": int(teach_rej),
            "wnorm_g_over_w": float(gw),
            "author_transfer_g": float(at_g) if at_valid else None,
            "author_transfer_valid": at_valid,
        }
        topic_buckets[stratum].setdefault(sid, {"B40": [], "G40": []})[arm].append(joined)

    if set(labels_by_blind_id.keys()) != seen_blind_ids:
        raise StatsError("extra unmapped blind_id present in labels_by_blind_id")

    for st in ("U", "F"):
        if len(topic_buckets[st]) != expected_per_stratum:
            raise StatsError(
                f"stratum {st} topic count mismatch: expected {expected_per_stratum}, "
                f"got {len(topic_buckets[st])}"
            )
        for sid, arms_map in topic_buckets[st].items():
            for arm in EVAL_ARMS:
                if len(arms_map[arm]) != len(DIALOGUE_INDICES):
                    raise StatsError("topic-arm does not have exactly 4 segments")

    metric_specs: list[tuple[str, Any]] = [
        ("A", lambda r: 1.0 if r["label"] == "A" else 0.0),
        ("B", lambda r: 1.0 if r["label"] == "B" else 0.0),
        ("A_plus_B", lambda r: 1.0 if r["label"] in ("A", "B") else 0.0),
        ("C", lambda r: 1.0 if r["label"] == "C" else 0.0),
        ("D", lambda r: 1.0 if r["label"] == "D" else 0.0),
        ("N", lambda r: 1.0 if r["label"] == "N" else 0.0),
        ("X", lambda r: 1.0 if r["label"] == "X" else 0.0),
        ("tech_failure", lambda r: float(r["tech_failure"])),
        ("teacher_takeover", lambda r: float(r["teacher_takeover"])),
        ("student_parroting", lambda r: float(r["student_parroting"])),
        ("token_budget", lambda r: float(r["token_budget"])),
        ("effective_student_turns", lambda r: float(r["effective_student_turns"])),
        ("leak_rej", lambda r: float(r["leak_rej"])),
        ("teach_rej", lambda r: float(r["teach_rej"])),
        ("wnorm_g_over_w", lambda r: float(r["wnorm_g_over_w"])),
    ]
    for grp in DECOMP_GROUPS:
        metric_specs.append(
            (
                f"gw_contrib_{grp}",
                lambda r, g=grp: float(r["wnorm_g_over_w"]) if r["decomp_group"] == g else 0.0,
            )
        )

    w_u_q = STRATUM_WEIGHTS["U"]
    w_f_q = STRATUM_WEIGHTS["F"]
    w_u = float(w_u_q)
    w_f = float(w_f_q)

    metrics_out: dict[str, Any] = {}
    for mname, fn in metric_specs:
        stratum_res: dict[str, Any] = {}
        topic_diffs_by_stratum: dict[str, list[float]] = {"U": [], "F": []}
        for st in ("U", "F"):
            g_means: list[float] = []
            b_means: list[float] = []
            diffs: list[float] = []
            for sid in sorted(topic_buckets[st].keys()):
                g_m = sum(fn(r) for r in topic_buckets[st][sid]["G40"]) / 4.0
                b_m = sum(fn(r) for r in topic_buckets[st][sid]["B40"]) / 4.0
                g_means.append(g_m)
                b_means.append(b_m)
                diffs.append(g_m - b_m)
            topic_diffs_by_stratum[st] = diffs
            stratum_res[st] = {
                "G40": sum(g_means) / len(g_means),
                "B40": sum(b_means) / len(b_means),
                "diff": sum(diffs) / len(diffs),
            }

        weighted_g = w_u * stratum_res["U"]["G40"] + w_f * stratum_res["F"]["G40"]
        weighted_b = w_u * stratum_res["U"]["B40"] + w_f * stratum_res["F"]["B40"]
        weighted_diff = w_u * stratum_res["U"]["diff"] + w_f * stratum_res["F"]["diff"]
        naive_diff = 0.5 * (stratum_res["U"]["diff"] + stratum_res["F"]["diff"])

        ci_lo, ci_hi = stratified_cluster_bootstrap_ci(
            topic_diffs_by_stratum["U"],
            topic_diffs_by_stratum["F"],
            w_u=w_u,
            w_f=w_f,
            replicates=bootstrap_replicates,
            seed=bootstrap_seed,
        )
        metrics_out[mname] = {
            "U": stratum_res["U"],
            "F": stratum_res["F"],
            "weighted_G40": weighted_g,
            "weighted_B40": weighted_b,
            "weighted_diff": weighted_diff,
            "naive_unweighted_diff": naive_diff,
            "bootstrap_ci95": [ci_lo, ci_hi],
        }

    # Author transfer accuracy gain (handle optional validity explicitly without silent zeroing)
    at_missing_segments = 0
    at_stratum_res: dict[str, Any] = {}
    at_topic_diffs: dict[str, list[float]] = {"U": [], "F": []}
    for st in ("U", "F"):
        g_means_at: list[float] = []
        b_means_at: list[float] = []
        diffs_at: list[float] = []
        for sid in sorted(topic_buckets[st].keys()):
            g_vals = [
                r["author_transfer_g"]
                for r in topic_buckets[st][sid]["G40"]
                if r["author_transfer_valid"]
            ]
            b_vals = [
                r["author_transfer_g"]
                for r in topic_buckets[st][sid]["B40"]
                if r["author_transfer_valid"]
            ]
            at_missing_segments += (4 - len(g_vals)) + (4 - len(b_vals))
            if len(g_vals) == 4 and len(b_vals) == 4:
                gm = sum(g_vals) / 4.0
                bm = sum(b_vals) / 4.0
                g_means_at.append(gm)
                b_means_at.append(bm)
                diffs_at.append(gm - bm)
        at_topic_diffs[st] = diffs_at
        if diffs_at:
            at_stratum_res[st] = {
                "valid_topics": len(diffs_at),
                "G40": sum(g_means_at) / len(g_means_at),
                "B40": sum(b_means_at) / len(b_means_at),
                "diff": sum(diffs_at) / len(diffs_at),
            }
        else:
            at_stratum_res[st] = {
                "valid_topics": 0,
                "G40": None,
                "B40": None,
                "diff": None,
            }

    if at_topic_diffs["U"] and at_topic_diffs["F"]:
        at_w_diff = w_u * at_stratum_res["U"]["diff"] + w_f * at_stratum_res["F"]["diff"]
        at_ci = list(
            stratified_cluster_bootstrap_ci(
                at_topic_diffs["U"],
                at_topic_diffs["F"],
                w_u=w_u,
                w_f=w_f,
                replicates=bootstrap_replicates,
                seed=bootstrap_seed,
            )
        )
    else:
        at_w_diff = None
        at_ci = None

    metrics_out["author_transfer_g"] = {
        "U": at_stratum_res["U"],
        "F": at_stratum_res["F"],
        "weighted_diff": at_w_diff,
        "bootstrap_ci95": at_ci,
        "missing_segments": at_missing_segments,
    }

    # Attribution sensitivity bounds for primary metric A: [d - U_B, d + U_G]
    d_primary = metrics_out["A"]["weighted_diff"]
    u_g = metrics_out["X"]["weighted_G40"]
    u_b = metrics_out["X"]["weighted_B40"]
    sensitivity_bounds = [d_primary - u_b, d_primary + u_g]

    # Exact additivity verification for 5-group G/W decomposition
    gw_decomp_sum = sum(
        metrics_out[f"gw_contrib_{g}"]["weighted_diff"] for g in DECOMP_GROUPS
    )
    gw_total_diff = metrics_out["wnorm_g_over_w"]["weighted_diff"]
    gw_decomp_residual = abs(gw_decomp_sum - gw_total_diff)
    if gw_decomp_residual > 1e-12:
        raise StatsError(
            f"G/W decomposition additivity violated: residual={gw_decomp_residual}"
        )

    return {
        "stats_version": STATS_VERSION,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": bootstrap_seed,
        "stratum_weights": {"U": str(w_u_q), "F": str(w_f_q)},
        "primary_A_diff": d_primary,
        "primary_A_bootstrap_ci95": metrics_out["A"]["bootstrap_ci95"],
        "primary_A_unknown_sensitivity_bounds": sensitivity_bounds,
        "unknown_rate_G40": u_g,
        "unknown_rate_B40": u_b,
        "gw_decomp_additivity_residual": gw_decomp_residual,
        "metrics": metrics_out,
    }
