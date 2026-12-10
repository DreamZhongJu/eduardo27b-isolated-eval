"""T-056 500-problem deduplicated test-set union, 3-scope slicing, and strict pretest attachment.

Combines:
  * Self-built 3-tier test set (``$BASE/t021_bundle``): 499 unique original problems, 1,489 variants
    (easy=497, medium=497, hard=495).
  * Author test set (``data/author494_eval/test.parquet``): 494 rows -> 493 deduplicated original
    problems (1 duplicate original-problem hash occupying 2 rows).

Union deduplicated by T-023/T-038 normalized original-problem SHA-256 (user decision 12-10, after Stage 1 kit-v1 stop):
  * 499 unique original problems = 493 intersection + 6 selfbuilt-only + 0 author-only.
    The duplicated author problem (2 rows) is also in the self-built set; T-049 excluded duplicated
    hashes from 1-to-1 matching, hence its 492 (= ``in_t049_492``), which card v2 misread as
    492 + 7 + 1 = 500.
  * 1,982 posttest items = 1,489 selfbuilt variants + 493 deduplicated author transfer problems
    (for the 494-row original-table sensitivity, the duplicate author problem carries weight 2).

Privacy: NEVER prints or logs problem statements, answers, or variant text.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from training.headroom_test.author_overlap import (
    normalize_problem_text,
    problem_text_hash,
)
from training.cs_bsp_t051.dataset_and_pretest import classify_pretest_tier
from training.routeA_reward.rasch import difficulty_from_solve_count
from training.routeA_reward.simple_reward import wnorm_weight
from training.t049_test_sw.dataset import (
    DIFFICULTY_ORDER,
    load_and_verify_t021_bundle,
    load_author494_parquet,
)

EXPECTED_UNION_COUNT = 499
EXPECTED_INTERSECTION_COUNT = 493
EXPECTED_SELFBUILT_ONLY_COUNT = 6
EXPECTED_AUTHOR_ONLY_COUNT = 0
EXPECTED_T049_ALIGNED_COUNT = 492
EXPECTED_SELFBUILT_COUNT = 499
EXPECTED_SELFBUILT_VARIANTS = 1489
EXPECTED_AUTHOR_ROWS = 494
EXPECTED_AUTHOR_DEDUP_COUNT = 493
EXPECTED_POSTTEST_ITEMS = 1982
# t021_bundle tiers (简单 / 同档 / 加难) -> T-051 3-band keys used by compute_per_tier_gw_groups
SELFBUILT_TIER_TO_3BAND: dict[str, str] = {"easy": "easy", "medium": "moderate", "hard": "hard"}


def build_test500_union(
    bundle_dir: Path,
    author_parquet: Path,
    *,
    require_exact_totals: bool = True,
) -> dict[str, Any]:
    """Load and build the deduplicated 500-problem union of t021_bundle and author494."""
    loaded_bundle = load_and_verify_t021_bundle(
        bundle_dir, require_exact_totals=require_exact_totals
    )
    loaded_author = load_author494_parquet(author_parquet)

    # 1. Group self-built t021_bundle by source_id
    sb_by_sid: dict[str, dict[str, Any]] = {}
    inconsistent_sids: set[str] = set()
    for entry in loaded_bundle["eligible"]:
        sid = str(entry["source_id"]).strip()
        diff = str(entry["difficulty"])
        row = entry["row"]
        orig_p = str(row.get("problem") or "")
        orig_a = str(row.get("answer") or "")
        t_p = str(row.get("transfer_problem") or "")
        t_a = str(row.get("transfer_answer") or "")
        if not (orig_p.strip() and orig_a.strip() and t_p.strip() and t_a.strip()):
            raise ValueError(f"Incomplete fields in t021_bundle source_id={sid} diff={diff}")
        old_correct = int(row["student_correct"])
        old_n_scored = int(row.get("student_n_scored", 16))
        if old_n_scored <= 0 or not (0 <= old_correct <= old_n_scored):
            raise ValueError(
                f"Invalid historical pretest counts in t021_bundle source_id={sid} diff={diff}"
            )
        if sid not in sb_by_sid:
            sb_by_sid[sid] = {
                "source_id": sid,
                "orig_hash": problem_text_hash(orig_p),
                "orig_norm": normalize_problem_text(orig_p),
                "problem": orig_p,
                "answer": orig_a,
                "variants_by_tier": {},
            }
        else:
            if normalize_problem_text(orig_p) != sb_by_sid[sid]["orig_norm"]:
                inconsistent_sids.add(sid)
        sb_by_sid[sid]["variants_by_tier"][diff] = {
            "variant_id": diff,
            "tier": diff,
            "problem": t_p,
            "answer": t_a,
            "old_n_correct": old_correct,
            "old_n_scored": old_n_scored,
            "old_p_pre": old_correct / float(old_n_scored),
        }

    if inconsistent_sids:
        raise ValueError(
            f"Inconsistent original problems within source_id count={len(inconsistent_sids)}"
        )

    sb_by_hash: dict[str, list[dict[str, Any]]] = {}
    for srec in sb_by_sid.values():
        sb_by_hash.setdefault(srec["orig_hash"], []).append(srec)

    sb_dup_hashes = sum(1 for v in sb_by_hash.values() if len(v) > 1)
    if sb_dup_hashes != 0:
        raise ValueError(f"Unexpected duplicate original-problem hashes in t021_bundle: {sb_dup_hashes}")

    # 2. Group author494 rows by orig_hash (dedup while keeping exact row indices & weights)
    au_by_hash: dict[str, list[dict[str, Any]]] = {}
    for arec in loaded_author["rows"]:
        au_by_hash.setdefault(arec["orig_hash"], []).append(arec)

    au_dup_hashes = sum(1 for v in au_by_hash.values() if len(v) > 1)
    author_dup_transfer_identical = True
    author_dup_in_selfbuilt = 0
    for h, grp in au_by_hash.items():
        if len(grp) > 1:
            if h in sb_by_hash:
                author_dup_in_selfbuilt += 1
            tp0 = normalize_problem_text(grp[0]["transfer_problem"])
            ta0 = normalize_problem_text(grp[0]["transfer_answer"])
            for g in grp[1:]:
                if (
                    normalize_problem_text(g["transfer_problem"]) != tp0
                    or normalize_problem_text(g["transfer_answer"]) != ta0
                ):
                    author_dup_transfer_identical = False

    # 3. Build union across all unique orig_hashes
    all_hashes = set(sb_by_hash.keys()) | set(au_by_hash.keys())
    both_hashes = sorted(
        set(sb_by_hash.keys()) & set(au_by_hash.keys()),
        key=lambda h: int(au_by_hash[h][0]["author_row_index"]),
    )
    sb_only_hashes = sorted(
        set(sb_by_hash.keys()) - set(au_by_hash.keys()),
        key=lambda h: str(sb_by_hash[h][0]["source_id"]),
    )
    au_only_hashes = sorted(
        set(au_by_hash.keys()) - set(sb_by_hash.keys()),
        key=lambda h: int(au_by_hash[h][0]["author_row_index"]),
    )

    used_sids: set[str] = set()
    problems: list[dict[str, Any]] = []
    orig_answer_mismatch_count = 0
    tier_counts_union = {d: 0 for d in DIFFICULTY_ORDER}

    for h in both_hashes + sb_only_hashes + au_only_hashes:
        has_sb = h in sb_by_hash
        has_au = h in au_by_hash
        srec = sb_by_hash[h][0] if has_sb else None
        au_grp = au_by_hash[h] if has_au else []
        arec = au_grp[0] if has_au else None

        if has_sb and has_au:
            membership = "both"
            sid = str(srec["source_id"])
            if srec["answer"].strip() != arec["answer"].strip():
                orig_answer_mismatch_count += 1
            canon_problem = str(arec["problem"])
            canon_answer = str(arec["answer"])
        elif has_sb:
            membership = "selfbuilt_only"
            sid = str(srec["source_id"])
            canon_problem = str(srec["problem"])
            canon_answer = str(srec["answer"])
        else:
            membership = "author_only"
            sid = f"author_only_row_{int(arec['author_row_index'])}"
            canon_problem = str(arec["problem"])
            canon_answer = str(arec["answer"])

        if sid in used_sids:
            raise ValueError(f"Duplicate canonical source_id in union: {sid}")
        used_sids.add(sid)

        ordered_sb_vars: list[dict[str, Any]] = []
        if srec is not None:
            ordered_sb_vars = [
                dict(srec["variants_by_tier"][d])
                for d in DIFFICULTY_ORDER
                if d in srec["variants_by_tier"]
            ]
            for v in ordered_sb_vars:
                tier_counts_union[v["tier"]] += 1

        author_variant: dict[str, Any] | None = None
        if arec is not None:
            author_variant = {
                "variant_id": "author_transfer",
                "tier": "author",
                "problem": str(arec["transfer_problem"]),
                "answer": str(arec["transfer_answer"]),
                "old_p_pre": float(arec["pre_solve_rate_transfer_problem"]),
            }

        author_row_indices = [int(r["author_row_index"]) for r in au_grp]
        in_t049_492 = bool(has_sb and has_au and len(au_grp) == 1)

        problems.append(
            {
                "source_id": sid,
                "membership": membership,
                "in_selfbuilt_499": bool(has_sb),
                "in_author_493": bool(has_au),
                "in_t049_492": in_t049_492,
                "author_row_index": int(arec["author_row_index"]) if arec is not None else None,
                "author_row_indices": author_row_indices,
                "author_row_weight": len(author_row_indices),
                "author_source_id": arec["author_source_id"] if arec is not None else None,
                "orig_hash": h,
                "problem": canon_problem,
                "answer": canon_answer,
                "selfbuilt_answer": str(srec["answer"]) if srec is not None else None,
                "author_old_pre_solve_rate": (
                    float(arec["pre_solve_rate"]) if arec is not None else None
                ),
                "selfbuilt_variants": ordered_sb_vars,
                "author_variant": author_variant,
            }
        )

    n_sb_vars = sum(len(p["selfbuilt_variants"]) for p in problems)
    n_au_vars = sum(1 for p in problems if p["author_variant"] is not None)
    total_posttest_items = n_sb_vars + n_au_vars
    t049_492_count = sum(1 for p in problems if p["in_t049_492"])

    stats = {
        "union_count": len(problems),
        "intersection_count": len(both_hashes),
        "t049_492_count": t049_492_count,
        "selfbuilt_count": len(sb_by_sid),
        "selfbuilt_only_count": len(sb_only_hashes),
        "author_total_rows": loaded_author["row_count"],
        "author_dedup_count": len(au_by_hash),
        "author_only_count": len(au_only_hashes),
        "selfbuilt_dup_hashes": sb_dup_hashes,
        "author_dup_hashes": au_dup_hashes,
        "author_dup_in_selfbuilt": author_dup_in_selfbuilt,
        "author_dup_transfer_identical": author_dup_transfer_identical,
        "orig_answer_mismatch_count": orig_answer_mismatch_count,
        "selfbuilt_total_variants": n_sb_vars,
        "author_dedup_variants": n_au_vars,
        "total_posttest_items": total_posttest_items,
        "selfbuilt_tier_counts": tier_counts_union,
        "selfbuilt_skipped_in_manifest": loaded_bundle["skipped_count"],
        "author_parquet_sha256": loaded_author["parquet_sha256"],
        "author_orig_table_weight_sum": sum(int(p["author_row_weight"]) for p in problems),
    }

    if require_exact_totals:
        for key, want in (
            ("intersection_count", EXPECTED_INTERSECTION_COUNT),
            ("selfbuilt_only_count", EXPECTED_SELFBUILT_ONLY_COUNT),
            ("author_only_count", EXPECTED_AUTHOR_ONLY_COUNT),
            ("t049_492_count", EXPECTED_T049_ALIGNED_COUNT),
        ):
            if stats[key] != want:
                raise ValueError(f"Stage 1 stop gate: {key}={stats[key]} != {want}")
        if stats["union_count"] != EXPECTED_UNION_COUNT:
            raise ValueError(
                f"Stage 1 stop gate: union_count={stats['union_count']} != {EXPECTED_UNION_COUNT} "
                f"(inter={stats['intersection_count']}, sb_only={stats['selfbuilt_only_count']}, "
                f"au_only={stats['author_only_count']}, au_dup_in_sb={stats['author_dup_in_selfbuilt']})"
            )
        if stats["selfbuilt_count"] != EXPECTED_SELFBUILT_COUNT:
            raise ValueError(
                f"Stage 1 stop gate: selfbuilt_count={stats['selfbuilt_count']} != {EXPECTED_SELFBUILT_COUNT}"
            )
        if stats["author_dedup_count"] != EXPECTED_AUTHOR_DEDUP_COUNT:
            raise ValueError(
                f"Stage 1 stop gate: author_dedup_count={stats['author_dedup_count']} != {EXPECTED_AUTHOR_DEDUP_COUNT}"
            )
        if stats["author_total_rows"] != EXPECTED_AUTHOR_ROWS:
            raise ValueError(
                f"Stage 1 stop gate: author_total_rows={stats['author_total_rows']} != {EXPECTED_AUTHOR_ROWS}"
            )
        if stats["total_posttest_items"] != EXPECTED_POSTTEST_ITEMS:
            raise ValueError(
                f"Stage 1 stop gate: total_posttest_items={stats['total_posttest_items']} != {EXPECTED_POSTTEST_ITEMS} "
                f"(sb_vars={n_sb_vars}, au_vars={n_au_vars})"
            )
        if stats["author_orig_table_weight_sum"] != EXPECTED_AUTHOR_ROWS:
            raise ValueError(
                f"Stage 1 stop gate: author_orig_table_weight_sum={stats['author_orig_table_weight_sum']} != {EXPECTED_AUTHOR_ROWS}"
            )

    return {
        "problems": problems,
        "stats": stats,
    }


def build_pretest_items_500(problems: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build the flat 1,982-item pretest list (1,489 selfbuilt variants + 493 author transfer)."""
    items: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for prob in problems:
        sid = str(prob["source_id"])
        for v in prob.get("selfbuilt_variants") or []:
            vid = str(v["variant_id"])
            key = (sid, vid)
            if key in seen_keys:
                raise ValueError(f"Duplicate pretest item key: {key}")
            seen_keys.add(key)
            items.append(
                {
                    "source_id": sid,
                    "variant_id": vid,
                    "line": "selfbuilt",
                    "tier": str(v["tier"]),
                    "problem": str(v["problem"]),
                    "answer": str(v["answer"]),
                    "old_p_pre": float(v["old_p_pre"]),
                    "old_n_correct": int(v["old_n_correct"]),
                }
            )
        au = prob.get("author_variant")
        if au is not None:
            key = (sid, "author_transfer")
            if key in seen_keys:
                raise ValueError(f"Duplicate pretest item key: {key}")
            seen_keys.add(key)
            items.append(
                {
                    "source_id": sid,
                    "variant_id": "author_transfer",
                    "line": "author",
                    "tier": "author",
                    "problem": str(au["problem"]),
                    "answer": str(au["answer"]),
                    "old_p_pre": float(au["old_p_pre"]),
                    "old_n_correct": None,
                }
            )
    return items


def slice_test500_scopes(problems: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Slice the 500-problem union into the exact T-056 reporting scopes without leakage/overlap."""
    union_ids = [str(p["source_id"]) for p in problems]
    if len(union_ids) != len(set(union_ids)):
        raise ValueError("Duplicate source_id in union problems")

    sb_499 = [p for p in problems if p.get("in_selfbuilt_499")]
    au_493 = [p for p in problems if p.get("in_author_493")]
    inter_492 = [p for p in problems if p.get("in_t049_492")]
    au_494_weights = {
        str(p["source_id"]): int(p["author_row_weight"])
        for p in au_493
    }
    if any(w <= 0 for w in au_494_weights.values()):
        raise ValueError("Non-positive author_row_weight found in author_493 scope")

    return {
        "union_500_ids": union_ids,
        "selfbuilt_499_ids": [str(p["source_id"]) for p in sb_499],
        "author_493_dedup_ids": [str(p["source_id"]) for p in au_493],
        "author_494_weights": au_494_weights,
        "author_494_weight_sum": sum(au_494_weights.values()),
        "intersection_492_ids": [str(p["source_id"]) for p in inter_492],
        "selfbuilt_499_variant_count": sum(len(p["selfbuilt_variants"]) for p in sb_499),
        "author_493_variant_count": sum(1 for p in au_493 if p.get("author_variant") is not None),
    }


def apply_pretest_weights_500(
    problems: Sequence[Mapping[str, Any]],
    pretest_map: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    strict_no_extra: bool = True,
) -> list[dict[str, Any]]:
    """Strictly attach unified bf16+Qwen4 pretest p_pre, n_correct_hybrid, b, w to all 1,982 items."""
    used_keys: set[tuple[str, str]] = set()
    resolved: list[dict[str, Any]] = []

    for prob in problems:
        sid = str(prob["source_id"])
        new_sb_vars: list[dict[str, Any]] = []
        for v in prob.get("selfbuilt_variants") or []:
            vid = str(v["variant_id"])
            key = (sid, vid)
            pt = pretest_map.get(key)
            if pt is None:
                raise ValueError(f"Missing pretest record for selfbuilt item {key}")
            used_keys.add(key)
            n_scored = int(pt["n_scored"])
            if n_scored <= 0:
                raise ValueError(f"Invalid pretest n_scored={n_scored} for {key}")
            n_correct = int(pt["n_correct"])
            p_pre = n_correct / float(n_scored)
            n_corr_16 = (
                n_correct
                if n_scored == 16
                else max(0, min(16, int(round(p_pre * 16.0))))
            )
            _, b_val = difficulty_from_solve_count(n_corr_16, 16)
            w_val = wnorm_weight(n_corr_16)
            nv = dict(v)
            nv.update(
                {
                    "pretest_tier": classify_pretest_tier(float(p_pre)),
                    "gen_tier_3band": SELFBUILT_TIER_TO_3BAND[str(v["tier"])],
                    "p_pre": float(p_pre),
                    "n_correct": int(n_correct),
                    "n_scored": int(n_scored),
                    "n_correct_hybrid": int(n_corr_16),
                    "b": float(b_val),
                    "w": float(w_val),
                }
            )
            new_sb_vars.append(nv)

        new_au: dict[str, Any] | None = None
        au = prob.get("author_variant")
        if au is not None:
            key = (sid, "author_transfer")
            pt = pretest_map.get(key)
            if pt is None:
                raise ValueError(f"Missing pretest record for author item {key}")
            used_keys.add(key)
            n_scored = int(pt["n_scored"])
            if n_scored <= 0:
                raise ValueError(f"Invalid pretest n_scored={n_scored} for {key}")
            n_correct = int(pt["n_correct"])
            p_pre = n_correct / float(n_scored)
            n_corr_16 = (
                n_correct
                if n_scored == 16
                else max(0, min(16, int(round(p_pre * 16.0))))
            )
            _, b_val = difficulty_from_solve_count(n_corr_16, 16)
            w_val = wnorm_weight(n_corr_16)
            new_au = dict(au)
            new_au.update(
                {
                    "p_pre": float(p_pre),
                    "n_correct": int(n_correct),
                    "n_scored": int(n_scored),
                    "n_correct_hybrid": int(n_corr_16),
                    "b": float(b_val),
                    "w": float(w_val),
                }
            )

        np_doc = dict(prob)
        np_doc["selfbuilt_variants"] = new_sb_vars
        np_doc["author_variant"] = new_au
        resolved.append(np_doc)

    if strict_no_extra:
        extra = set(pretest_map.keys()) - used_keys
        if extra:
            raise ValueError(
                f"Pretest map contains {len(extra)} unexpected extra keys not in 500-problem union"
            )
    return resolved


def select_smoke_problems_500(
    problems: Sequence[Mapping[str, Any]],
    *,
    k: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically select k smoke problems covering the duplicated author problem (weight 2),
    both, selfbuilt_only, and author_only (when present)."""
    if len(problems) <= k:
        return [dict(p) for p in problems]
    rng = random.Random(seed)
    by_mem: dict[str, list[dict[str, Any]]] = {
        "both": sorted(
            [dict(p) for p in problems if p.get("membership") == "both"],
            key=lambda x: str(x["source_id"]),
        ),
        "selfbuilt_only": sorted(
            [dict(p) for p in problems if p.get("membership") == "selfbuilt_only"],
            key=lambda x: str(x["source_id"]),
        ),
        "author_only": sorted(
            [dict(p) for p in problems if p.get("membership") == "author_only"],
            key=lambda x: str(x["source_id"]),
        ),
    }

    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()
    dup_au = sorted(
        [dict(p) for p in problems if int(p.get("author_row_weight") or 0) > 1],
        key=lambda x: str(x["source_id"]),
    )
    if dup_au:
        picked.append(dup_au[0])
        picked_ids.add(str(dup_au[0]["source_id"]))
    by_mem = {m: [p for p in ps if str(p["source_id"]) not in picked_ids] for m, ps in by_mem.items()}
    # Guarantee at least 1 author_only, 1 selfbuilt_only, and 1 both when available
    for mem in ("author_only", "selfbuilt_only", "both"):
        if by_mem[mem] and len(picked) < k:
            chosen = rng.choice(by_mem[mem])
            picked.append(chosen)
            picked_ids.add(str(chosen["source_id"]))

    # Fill remaining slots from "both", then any remaining
    rem_both = [p for p in by_mem["both"] if str(p["source_id"]) not in picked_ids]
    need = k - len(picked)
    if need > 0 and rem_both:
        extra = rng.sample(rem_both, min(need, len(rem_both)))
        for p in extra:
            picked.append(p)
            picked_ids.add(str(p["source_id"]))
    need = k - len(picked)
    if need > 0:
        rem_all = [dict(p) for p in problems if str(p["source_id"]) not in picked_ids]
        picked.extend(rng.sample(rem_all, min(need, len(rem_all))))

    return sorted(picked, key=lambda x: str(x["source_id"]))
