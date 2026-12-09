"""T-054 W2 task 7: Dev-500 stratified draw from the clean pool minus T-053's 900, plus
T-023 / T-031 pretest coverage audit. 0 GPU, read-only over landed artifacts.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.dataset_and_pretest import (
    DEFAULT_SOURCE_PRETEST_JSONL,
    EXPECTED_SOURCE_PRETEST_SHA256,
    PRETEST_TIER_ORDER,
    classify_pretest_tier,
    load_source_pretest_map,
    load_t023_variant_meta_map,
)
from training.cs_bsp_t052.dataset_train_pool import load_clean_train_pool

from training.t054_w2_inventory.w2_common import (
    StopLine,
    file_inventory,
    ratio,
    read_jsonl,
    write_private_json,
    write_private_text,
)

DEFAULT_T053_TRAIN_JSONL = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/"
    "t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl"
)
N_TARGET = 500
SEED = 42
EXPECTED_T053_PROBLEMS = 900
COVERAGE_REPORT_THRESHOLD = 0.80

# Measured unit prices (already-landed stage-2 runs, 4 GPUs, student DP=2 + 27B judge TP=2).
T031_MEASURED = {
    "run": "t031_stage2_20261128_095549",
    "items": 2100,
    "item_unit": "source_problem",
    "samples": 33600,
    "llm_calls": 24516,
    "wall_seconds": 6437.12,
    "gpus": 4,
}
T023_MEASURED = {
    "run": "t023_stage2_20261125_163319",
    "items": 3736,
    "item_unit": "variant",
    "samples": 59776,
    "llm_calls": 38607,
    "wall_seconds": 10950.86,
    "gpus": 4,
}


def _unit_price(measured: Mapping[str, Any]) -> dict[str, Any]:
    items = int(measured["items"])
    wall = float(measured["wall_seconds"])
    gpus = int(measured["gpus"])
    return {
        "run": measured["run"],
        "item_unit": measured["item_unit"],
        "items": items,
        "wall_seconds_per_item": round(wall / items, 6),
        "gpu_hours_per_item": round(wall / items * gpus / 3600.0, 8),
        "samples_per_item": round(float(measured["samples"]) / items, 4),
        "llm_calls_per_item": round(float(measured["llm_calls"]) / items, 4),
    }


def load_t053_problem_ids(path: Path = DEFAULT_T053_TRAIN_JSONL) -> dict[str, Any]:
    if not path.is_file():
        raise StopLine(f"missing_t053_train_jsonl: {path}")
    rows = read_jsonl(path)
    ids = {str(r["source_id"]) for r in rows if r.get("source_id") is not None}
    if not ids:
        raise StopLine("empty_t053_train_jsonl")
    return {
        "path": path,
        "inventory": file_inventory(path),
        "n_segments": len(rows),
        "n_problems": len(ids),
        "ids": ids,
    }


def _largest_remainder(weights: Mapping[str, int], total: int) -> dict[str, int]:
    """Allocate ``total`` across keys proportionally to weights (largest-remainder)."""
    sum_w = sum(weights.values())
    if sum_w <= 0:
        return {k: 0 for k in weights}
    raw = {k: total * w / sum_w for k, w in weights.items()}
    base = {k: int(math.floor(v)) for k, v in raw.items()}
    rem = total - sum(base.values())
    order = sorted(weights.keys(), key=lambda k: (-(raw[k] - base[k]), k))
    for k in order[:rem]:
        base[k] += 1
    return base


def run_task7(ctx: Mapping[str, Any]) -> dict[str, Any]:
    out_dir: Path = ctx["out_dir"]
    t053_path: Path = ctx.get("t053_train_jsonl", DEFAULT_T053_TRAIN_JSONL)

    clean_pool, pool_meta = load_clean_train_pool()
    clean_ids = {str(p["source_id"]) for p in clean_pool}

    t053 = load_t053_problem_ids(t053_path)
    t053_ids: set[str] = t053["ids"]

    id_check = {
        "clean_pool_problems": len(clean_ids),
        "t053_problems": t053["n_problems"],
        "t053_segments": t053["n_segments"],
        "t053_in_clean_pool": len(t053_ids & clean_ids),
        "t053_not_in_clean_pool": len(t053_ids - clean_ids),
        "expected_t053_problems": EXPECTED_T053_PROBLEMS,
    }
    mismatch = (
        id_check["t053_not_in_clean_pool"] > 0
        or id_check["t053_in_clean_pool"] != id_check["t053_problems"]
        or id_check["t053_problems"] != EXPECTED_T053_PROBLEMS
    )
    if mismatch:
        raise StopLine(
            "t053_900_id_system_mismatch",
            detail={"id_check": id_check, "t053_file": t053["inventory"]},
        )

    remaining = [p for p in clean_pool if str(p["source_id"]) not in t053_ids]
    remaining.sort(key=lambda p: str(p["source_id"]))

    by_tier: dict[str, list[dict[str, Any]]] = {t: [] for t in PRETEST_TIER_ORDER}
    for p in remaining:
        by_tier[classify_pretest_tier(float(p["pre_same"]))].append(p)
    pool_tier_counts = {t: len(v) for t, v in by_tier.items()}

    quota = _largest_remainder(pool_tier_counts, N_TARGET)
    capped: dict[str, int] = {}
    for t in PRETEST_TIER_ORDER:
        if quota[t] > pool_tier_counts[t]:
            capped[t] = pool_tier_counts[t]
        else:
            capped[t] = quota[t]
    shortfall = N_TARGET - sum(capped.values())
    if shortfall > 0:
        for t in sorted(PRETEST_TIER_ORDER, key=lambda k: -(pool_tier_counts[k] - capped[k])):
            room = pool_tier_counts[t] - capped[t]
            if room <= 0:
                continue
            take = min(room, shortfall)
            capped[t] += take
            shortfall -= take
            if shortfall == 0:
                break

    rng = random.Random(SEED)
    selected: list[dict[str, Any]] = []
    for t in PRETEST_TIER_ORDER:
        pool_t = sorted(by_tier[t], key=lambda p: str(p["source_id"]))
        k = capped[t]
        if k <= 0:
            continue
        picked = rng.sample(pool_t, k) if k < len(pool_t) else list(pool_t)
        selected.extend(picked)
    selected.sort(key=lambda p: str(p["source_id"]))
    if len(selected) != N_TARGET:
        raise StopLine(
            "dev500_draw_shortfall",
            detail={"selected": len(selected), "target": N_TARGET, "pool_tier_counts": pool_tier_counts},
        )

    sel_ids = [str(p["source_id"]) for p in selected]
    sel_tier = {str(p["source_id"]): classify_pretest_tier(float(p["pre_same"])) for p in selected}

    source_pretest = load_source_pretest_map(
        DEFAULT_SOURCE_PRETEST_JSONL, expected_sha256=EXPECTED_SOURCE_PRETEST_SHA256
    )
    t023_meta = load_t023_variant_meta_map()

    n_t031_covered = 0
    n_t023_source_covered = 0
    n_t023_full = 0
    n_t023_partial = 0
    n_t023_none = 0
    n_variant_total = 0
    n_variant_covered = 0
    n_scored_ne_16 = 0
    abs_diff_p: list[float] = []
    per_problem: list[dict[str, Any]] = []

    for p in selected:
        sid = str(p["source_id"])
        vids = [str(v["variant_id"]) for v in p["variants"]]
        n_variant_total += len(vids)
        cov = [vid for vid in vids if (sid, vid) in t023_meta]
        n_variant_covered += len(cov)
        if cov:
            n_t023_source_covered += 1
        if not vids or not cov:
            n_t023_none += 1
            cov_state = "none"
        elif len(cov) == len(vids):
            n_t023_full += 1
            cov_state = "full"
        else:
            n_t023_partial += 1
            cov_state = "partial"
        for vid in cov:
            meta = t023_meta[(sid, vid)]
            if int(meta["n_scored"]) != 16:
                n_scored_ne_16 += 1
        sp = source_pretest.get(sid)
        if sp is not None:
            n_t031_covered += 1
            if cov:
                mean_var_p = sum(
                    float(t023_meta[(sid, vid)]["n_correct_hybrid"]) / float(t023_meta[(sid, vid)]["n_scored"])
                    for vid in cov
                ) / len(cov)
                abs_diff_p.append(abs(float(sp["n_correct"]) / float(sp["n_scored"]) - mean_var_p))
        per_problem.append(
            {
                "source_id": sid,
                "tier": sel_tier[sid],
                "pre_same": round(float(p["pre_same"]), 6),
                "n_variants": len(vids),
                "n_variants_t023_covered": len(cov),
                "t023_coverage": cov_state,
                "t031_covered": sp is not None,
                "t031_n_scored": int(sp["n_scored"]) if sp is not None else None,
                "t031_n_correct": int(sp["n_correct"]) if sp is not None else None,
            }
        )

    coverage = {
        "n_selected": len(selected),
        "t031_source_covered": n_t031_covered,
        "t031_source_coverage_ratio": ratio(n_t031_covered, len(selected)),
        "t023_source_any_covered": n_t023_source_covered,
        "t023_source_any_coverage_ratio": ratio(n_t023_source_covered, len(selected)),
        "t023_full": n_t023_full,
        "t023_partial": n_t023_partial,
        "t023_none": n_t023_none,
        "variants_total": n_variant_total,
        "variants_t023_covered": n_variant_covered,
        "variant_coverage_ratio": ratio(n_variant_covered, n_variant_total),
        "t023_n_scored_ne_16": n_scored_ne_16,
        "t031_vs_t023_mean_abs_p_diff": (
            round(sum(abs_diff_p) / len(abs_diff_p), 6) if abs_diff_p else None
        ),
        "t031_vs_t023_max_abs_p_diff": round(max(abs_diff_p), 6) if abs_diff_p else None,
    }

    caliber = {
        "t031": "source-level pretest: 16 samples on the source problem (n_correct_hybrid / n_scored)",
        "t023": "variant-level pretest: 16 samples per variant (n_correct_hybrid / n_scored)",
        "interchangeable": False,
        "note": "source-level p and variant-level p measure different items; Dev-500 tiering uses T-031 source p",
        "mismatch_flags": {
            "t031_missing_for_selected": len(selected) - n_t031_covered,
            "t023_missing_variants": n_variant_total - n_variant_covered,
            "t023_n_scored_ne_16": n_scored_ne_16,
        },
    }

    price_source = _unit_price(T031_MEASURED)
    price_variant = _unit_price(T023_MEASURED)
    n_missing_source = len(selected) - n_t031_covered
    n_missing_variants = n_variant_total - n_variant_covered
    segment_size = 500
    backfill = {
        "unit_prices": {"t031_source_level": price_source, "t023_variant_level": price_variant},
        "source_level_backfill": {
            "missing_items": n_missing_source,
            "gpu_hours": round(n_missing_source * price_source["gpu_hours_per_item"], 4),
            "wall_hours_4gpu": round(
                n_missing_source * price_source["wall_seconds_per_item"] / 3600.0, 4
            ),
            "student_samples": int(round(n_missing_source * price_source["samples_per_item"])),
            "judge_calls_est": int(round(n_missing_source * price_source["llm_calls_per_item"])),
            "segments_at_500": int(math.ceil(n_missing_source / segment_size)) if n_missing_source else 0,
        },
        "variant_level_backfill": {
            "missing_items": n_missing_variants,
            "gpu_hours": round(n_missing_variants * price_variant["gpu_hours_per_item"], 4),
            "wall_hours_4gpu": round(
                n_missing_variants * price_variant["wall_seconds_per_item"] / 3600.0, 4
            ),
            "student_samples": int(round(n_missing_variants * price_variant["samples_per_item"])),
            "judge_calls_est": int(round(n_missing_variants * price_variant["llm_calls_per_item"])),
            "segments_at_500": int(math.ceil(n_missing_variants / segment_size)) if n_missing_variants else 0,
        },
    }

    ids_path = out_dir / "dev500_ids.jsonl"
    write_private_json(
        out_dir / "dev500_selection.json",
        {
            "n_selected": len(selected),
            "seed": SEED,
            "pool_tier_counts": pool_tier_counts,
            "quota": quota,
            "capped_quota": capped,
            "selected_tier_counts": {
                t: sum(1 for sid in sel_ids if sel_tier[sid] == t) for t in PRETEST_TIER_ORDER
            },
            "source_ids": sel_ids,
        },
    )
    write_private_text(
        ids_path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in per_problem),
    )

    return {
        "status": "OK",
        "inputs": {
            "t053_train_jsonl": t053["inventory"],
            "source_pretest_jsonl": file_inventory(DEFAULT_SOURCE_PRETEST_JSONL),
        },
        "pool": pool_meta,
        "id_check": id_check,
        "remaining_after_t053": len(remaining),
        "pool_tier_counts": pool_tier_counts,
        "tier_quota_largest_remainder": quota,
        "tier_quota_applied": capped,
        "selected_tier_counts": {
            t: sum(1 for sid in sel_ids if sel_tier[sid] == t) for t in PRETEST_TIER_ORDER
        },
        "tier_proportions": {
            "pool": {t: ratio(pool_tier_counts[t], len(remaining)) for t in PRETEST_TIER_ORDER},
            "selected": {t: ratio(sum(1 for sid in sel_ids if sel_tier[sid] == t), len(sel_ids)) for t in PRETEST_TIER_ORDER},
        },
        "coverage": coverage,
        "caliber": caliber,
        "backfill_estimate": backfill,
        "coverage_below_threshold": bool(
            (coverage["t031_source_coverage_ratio"] or 0.0) < COVERAGE_REPORT_THRESHOLD
            or (coverage["variant_coverage_ratio"] or 0.0) < COVERAGE_REPORT_THRESHOLD
        ),
        "coverage_threshold": COVERAGE_REPORT_THRESHOLD,
        "artifacts": {
            "dev500_ids_jsonl": file_inventory(ids_path),
            "dev500_selection_json": file_inventory(out_dir / "dev500_selection.json"),
        },
    }
