"""Simple-problem selection and C3 post-test recomputation for T-045.

Privacy guarantee: NEVER logs, prints, or writes problem statements, answers,
or dialogue transcripts. Only source_ids, variant_ids, and numeric stats.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.headroom_test.analysis import (
    _author_gw_all,
    _author_gw_teaching_ok,
    _gw_all,
    _gw_teaching_ok,
    _hit_max_turns,
    _leak_reject,
    _percentile,
    _teach_reject,
    cluster_bootstrap_metric,
    compute_dialogue_wnorm_gw,
)
from training.routeA_reward.simple_reward import SimpleVariant

DEFAULT_SOURCE_PRETEST_JSONL = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/"
    "t031_stage2_20261128_095549/source_pretest_measured.jsonl"
)
EXPECTED_SOURCE_PRETEST_SHA256 = (
    "a031276fe89069854a59f2782def149964ca5d52626b67f7648bce7f7f1e3702"
)


def compute_smoothed_p_and_b(n_correct: int, n_scored: int = 16) -> tuple[float, float]:
    """Smoothed pass rate p = (n + 0.5) / (N + 1) and Rasch b = ln((1 - p) / p)."""
    if n_scored <= 0:
        raise ValueError(f"n_scored must be positive, got {n_scored}")
    p = (float(n_correct) + 0.5) / (float(n_scored) + 1.0)
    b = math.log((1.0 - p) / p)
    return p, b


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source_pretest_map(
    path: Path = DEFAULT_SOURCE_PRETEST_JSONL,
    *,
    expected_sha256: Optional[str] = EXPECTED_SOURCE_PRETEST_SHA256,
) -> dict[str, dict[str, Any]]:
    """Load T-031 Stage 2 source pretest table (pure numeric/ID)."""
    actual_sha = _sha256_file(path)
    if expected_sha256 and actual_sha != expected_sha256.strip().lower():
        raise ValueError(
            f"source_pretest_measured.jsonl SHA-256 mismatch: got={actual_sha} expected={expected_sha256}"
        )
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            r = json.loads(raw)
            sid = str(r["source_id"])
            if sid in out:
                raise ValueError(f"Duplicate source_id in source_pretest_jsonl: {sid}")
            n_scored = int(r["n_scored"])
            n_correct = int(r["n_correct_hybrid"])
            p_orig, b_orig = compute_smoothed_p_and_b(n_correct, n_scored)
            out[sid] = {
                "source_id": sid,
                "n_correct": n_correct,
                "n_scored": n_scored,
                "p_orig": p_orig,
                "b_orig": b_orig,
            }
    return out


def load_t023_variant_meta_map(
    path: Path,
    *,
    expected_sha256: Optional[str] = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load T-023 routeA_stage2_measured.jsonl variant numeric/origin metadata."""
    if expected_sha256:
        actual_sha = _sha256_file(path)
        if actual_sha != expected_sha256.strip().lower():
            raise ValueError(
                f"T-023 measured JSONL SHA-256 mismatch: got={actual_sha} expected={expected_sha256}"
            )
    out: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            sid = str(row["source_id"])
            for v in row.get("variants") or []:
                vid = str(v["variant_id"])
                n_hyb = int(v["n_correct_hybrid"])
                n_scored = int(v.get("n_scored", 16))
                p_var, b_var = compute_smoothed_p_and_b(n_hyb, n_scored)
                out[(sid, vid)] = {
                    "source_id": sid,
                    "variant_id": vid,
                    "origin": str(v.get("origin", "")),
                    "generation_tier": str(v.get("generation_tier", "")),
                    "n_correct_hybrid": n_hyb,
                    "n_scored": n_scored,
                    "p_var": p_var,
                    "b_var": b_var,
                }
    return out


def _summarize_numeric_dist(vals: Sequence[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "min": None, "p25": None, "median": None, "mean": None, "p75": None, "max": None}
    s = sorted(float(x) for x in vals)
    return {
        "count": len(s),
        "min": round(s[0], 6),
        "p25": round(_percentile(s, 0.25), 6),
        "median": round(_percentile(s, 0.50), 6),
        "mean": round(sum(s) / len(s), 6),
        "p75": round(_percentile(s, 0.75), 6),
        "max": round(s[-1], 6),
    }


def classify_and_select_simple_variants(
    val_problems: Sequence[Mapping[str, Any]],
    source_pretest_map: Mapping[str, Mapping[str, Any]],
    *,
    t023_meta_map: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
    tau: float = 0.4,
    margin: float = 1.0,
    enforce_dev_counts: bool = True,
) -> dict[str, Any]:
    """Classify dev problems under Route C (tau=0.4, m=1.0) and select 1 simple variant per hard problem.

    Selection rule for each hard problem (p_orig < tau and >=1 variant with delta_b <= -margin):
      1. Candidate pool: variants in ``val_problems`` with ``delta_b = b_var - b_orig <= -margin``.
      2. Primary: candidates with student pretest solve rate ``p_pre >= 0.5``; if >=1 exists,
         pick the one closest to the original problem (``delta_b`` closest to ``-margin``,
         i.e. maximum ``b_var``; tie-break by ``variant_id`` then variant index).
      3. Fallback: if no candidate has ``p_pre >= 0.5``, pick the candidate with highest ``p_pre``
         (tie-break by maximum ``b_var``, ``variant_id``, index).
    """
    hard_ids: list[str] = []
    easy_ids: list[str] = []
    fallback_ids: list[str] = []
    floor_ids: list[str] = []
    selections: dict[str, dict[str, Any]] = {}
    per_problem_rows: list[dict[str, Any]] = []

    for prob in val_problems:
        sid = str(prob["source_id"])
        if sid not in source_pretest_map:
            raise ValueError(f"source_id {sid} missing from source_pretest_map")
        sp = source_pretest_map[sid]
        n_orig = int(sp["n_correct"])
        n_orig_scored = int(sp["n_scored"])
        p_orig = float(sp["p_orig"])
        b_orig = float(sp["b_orig"])

        raw_vars = list(prob["variants"])
        enriched_vars: list[dict[str, Any]] = []
        for idx, v in enumerate(raw_vars):
            vid = str(v["variant_id"])
            n_hyb = int(v["n_correct_hybrid"])
            n_scored = 16
            if t023_meta_map is not None:
                key = (sid, vid)
                if key not in t023_meta_map:
                    raise ValueError(f"Variant {key} missing from T-023 measured map")
                tm = t023_meta_map[key]
                if int(tm["n_correct_hybrid"]) != n_hyb:
                    raise ValueError(
                        f"n_correct_hybrid mismatch for {key}: val={n_hyb} vs t023={tm['n_correct_hybrid']}"
                    )
                n_scored = int(tm["n_scored"])
                origin = str(tm.get("origin", ""))
                gen_tier = str(tm.get("generation_tier", ""))
            else:
                origin = str(v.get("origin", ""))
                gen_tier = str(v.get("generation_tier", ""))

            p_var_smooth, b_var = compute_smoothed_p_and_b(n_hyb, n_scored)
            if v.get("b") is not None and abs(float(v["b"]) - b_var) > 1e-6:
                raise ValueError(f"b mismatch for ({sid}, {vid}): {v['b']} vs {b_var}")
            p_pre_unsmoothed = float(n_hyb) / float(n_scored)
            delta_b = b_var - b_orig
            enriched_vars.append(
                {
                    "idx": idx,
                    "variant_id": vid,
                    "n_correct_hybrid": n_hyb,
                    "n_scored": n_scored,
                    "p_pre": p_pre_unsmoothed,
                    "p_var_smooth": p_var_smooth,
                    "b_var": b_var,
                    "delta_b": delta_b,
                    "origin": origin,
                    "generation_tier": gen_tier,
                }
            )

        if p_orig >= tau:
            if any(ev["delta_b"] >= margin for ev in enriched_vars):
                easy_ids.append(sid)
            else:
                fallback_ids.append(sid)
            continue

        candidates = [ev for ev in enriched_vars if ev["delta_b"] <= -margin]
        if not candidates:
            fallback_ids.append(sid)
            continue

        hard_ids.append(sid)
        ge_05 = [ev for ev in candidates if ev["p_pre"] >= 0.5 - 1e-12]
        if ge_05:
            chosen = min(
                ge_05,
                key=lambda ev: (-float(ev["b_var"]), str(ev["variant_id"]), int(ev["idx"])),
            )
            used_fallback_lt_05 = False
        else:
            chosen = min(
                candidates,
                key=lambda ev: (
                    -float(ev["p_pre"]),
                    -float(ev["b_var"]),
                    str(ev["variant_id"]),
                    int(ev["idx"]),
                ),
            )
            used_fallback_lt_05 = True

        chosen_idx = int(chosen["idx"])
        chosen_vid = str(chosen["variant_id"])
        rem_vars_info = [ev for ev in enriched_vars if int(ev["idx"]) != chosen_idx]
        rem_vids = [str(ev["variant_id"]) for ev in rem_vars_info]
        assert chosen_vid not in rem_vids, f"Taught simple variant {chosen_vid} leaked into remaining variants!"

        is_orig_floor = (float(n_orig) / float(n_orig_scored)) <= (1.0 / 16.0 + 1e-9)
        is_ladder_floor = is_orig_floor and all(
            (float(ev["n_correct_hybrid"]) / float(ev["n_scored"])) <= (1.0 / 16.0 + 1e-9)
            for ev in rem_vars_info
        )
        if is_ladder_floor:
            floor_ids.append(sid)

        sel_row = {
            "source_id": sid,
            "orig_n_correct": n_orig,
            "orig_n_scored": n_orig_scored,
            "orig_p_smooth": round(p_orig, 6),
            "orig_b": round(b_orig, 6),
            "simple_variant_id": chosen_vid,
            "simple_variant_idx": chosen_idx,
            "simple_n_correct": int(chosen["n_correct_hybrid"]),
            "simple_n_scored": int(chosen["n_scored"]),
            "simple_p_pre": float(chosen["p_pre"]),
            "simple_p_smooth": round(float(chosen["p_var_smooth"]), 6),
            "simple_b": round(float(chosen["b_var"]), 6),
            "simple_delta_b": round(float(chosen["delta_b"]), 6),
            "simple_origin": str(chosen["origin"]),
            "simple_generation_tier": str(chosen["generation_tier"]),
            "used_fallback_below_05": used_fallback_lt_05,
            "n_candidates_delta_b": len(candidates),
            "n_candidates_ge_05": len(ge_05),
            "n_total_variants": len(enriched_vars),
            "n_remaining_variants": len(rem_vars_info),
            "remaining_variant_ids": rem_vids,
            "remaining_variant_indices": [int(ev["idx"]) for ev in rem_vars_info],
            "is_orig_floor": is_orig_floor,
            "is_ladder_floor": is_ladder_floor,
        }
        selections[sid] = sel_row
        per_problem_rows.append(sel_row)

    if enforce_dev_counts:
        if len(val_problems) != 100:
            raise ValueError(f"Expected 100 dev problems, got {len(val_problems)}")
        if len(hard_ids) != 46 or len(easy_ids) != 15 or len(fallback_ids) != 39:
            raise ValueError(
                f"Unexpected Route C dev split counts: hard={len(hard_ids)}, easy={len(easy_ids)}, fallback={len(fallback_ids)}"
            )

    p_pre_vals = [float(r["simple_p_pre"]) for r in per_problem_rows]
    delta_b_vals = [float(r["simple_delta_b"]) for r in per_problem_rows]
    rem_hist = dict(sorted(collections.Counter(int(r["n_remaining_variants"]) for r in per_problem_rows).items()))
    p_pre_hist = dict(
        sorted(collections.Counter(int(r["simple_n_correct"]) for r in per_problem_rows).items())
    )
    origin_hist = dict(
        sorted(collections.Counter(str(r["simple_origin"]) for r in per_problem_rows).items())
    )
    below_05_count = sum(1 for r in per_problem_rows if r["used_fallback_below_05"])
    zero_rem_count = sum(1 for r in per_problem_rows if int(r["n_remaining_variants"]) == 0)

    return {
        "tau": float(tau),
        "margin": float(margin),
        "total_dev_problems": len(val_problems),
        "hard_count": len(hard_ids),
        "easy_count": len(easy_ids),
        "fallback_count": len(fallback_ids),
        "hard_source_ids": hard_ids,
        "easy_source_ids": easy_ids,
        "fallback_source_ids": fallback_ids,
        "floor_source_ids": floor_ids,
        "ladder_floor_count": len(floor_ids),
        "below_05_count": below_05_count,
        "zero_remaining_variants_count": zero_rem_count,
        "remaining_variants_hist": rem_hist,
        "simple_n_correct_hist": p_pre_hist,
        "simple_origin_hist": origin_hist,
        "simple_p_pre_dist": _summarize_numeric_dist(p_pre_vals),
        "simple_delta_b_dist": _summarize_numeric_dist(delta_b_vals),
        "selections_by_source_id": selections,
        "per_problem": per_problem_rows,
    }


def build_remaining_simple_variants(
    prob: Mapping[str, Any],
    selection_entry: Mapping[str, Any],
) -> tuple[dict[str, Any], list[SimpleVariant]]:
    """Return (chosen_simple_variant_dict, remaining_SimpleVariants) with strict exclusion assertion."""
    raw_vars = list(prob["variants"])
    chosen_idx = int(selection_entry["simple_variant_idx"])
    chosen_vid = str(selection_entry["simple_variant_id"])
    chosen_var = dict(raw_vars[chosen_idx])
    if str(chosen_var["variant_id"]) != chosen_vid:
        raise ValueError(
            f"Simple variant mismatch for {prob['source_id']}: idx={chosen_idx} vid={chosen_var['variant_id']} != {chosen_vid}"
        )

    rem_vars: list[SimpleVariant] = []
    for idx, v in enumerate(raw_vars):
        if idx == chosen_idx:
            continue
        vid = str(v["variant_id"])
        if vid == chosen_vid:
            raise ValueError(f"Duplicate variant_id {vid} in {prob['source_id']}")
        rem_vars.append(
            SimpleVariant(
                variant_id=vid,
                problem=str(v["problem"]),
                answer=str(v["answer"]),
                p_pre=float(v["p_pre"]),
                n_correct_hybrid=int(v["n_correct_hybrid"]),
                b=float(v["b"]),
            )
        )

    expected_rem_vids = list(selection_entry["remaining_variant_ids"])
    actual_rem_vids = [sv.variant_id for sv in rem_vars]
    if actual_rem_vids != expected_rem_vids:
        raise ValueError(
            f"Remaining variant IDs mismatch for {prob['source_id']}: {actual_rem_vids} != {expected_rem_vids}"
        )
    if chosen_vid in actual_rem_vids:
        raise AssertionError(f"Taught simple variant {chosen_vid} present in post-test variants!")
    return chosen_var, rem_vars


def _orig_solved_flag(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    if r.get("solved_turn_failed"):
        return None
    st = r.get("solved_turn")
    solved = isinstance(st, int) and not isinstance(st, bool) and st >= 1
    return (1.0 if solved else 0.0, 1.0)


def summarize_c3_by_route_c_groups(
    c3_records: Sequence[Mapping[str, Any]],
    *,
    hard_ids: Sequence[str],
    easy_ids: Sequence[str],
    fallback_ids: Sequence[str],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Compute C3 original (full-variant) descriptive stats across hard 46 / easy 15 / fallback 39."""
    groups = {
        "hard_46": set(hard_ids),
        "easy_15": set(easy_ids),
        "fallback_39": set(fallback_ids),
        "all_100": set(hard_ids) | set(easy_ids) | set(fallback_ids),
    }
    out: dict[str, Any] = {}
    for gname, sids in groups.items():
        sub = [dict(r) for r in c3_records if str(r.get("source_id")) in sids]
        out[gname] = {
            "n_problems": len(sids),
            "n_records": len(sub),
            "orig_solved_rate": cluster_bootstrap_metric(sub, _orig_solved_flag, seed=seed, draws=draws),
            "hit_max_turns_rate": cluster_bootstrap_metric(sub, _hit_max_turns, seed=seed, draws=draws),
            "self_gw_teaching_ok": cluster_bootstrap_metric(sub, _gw_teaching_ok, seed=seed, draws=draws),
            "self_gw_all": cluster_bootstrap_metric(sub, _gw_all, seed=seed, draws=draws),
            "author_gw_teaching_ok": cluster_bootstrap_metric(sub, _author_gw_teaching_ok, seed=seed, draws=draws),
            "author_gw_all": cluster_bootstrap_metric(sub, _author_gw_all, seed=seed, draws=draws),
            "leak_reject_rate": cluster_bootstrap_metric(sub, _leak_reject, seed=seed, draws=draws),
            "teach_reject_rate": cluster_bootstrap_metric(sub, _teach_reject, seed=seed, draws=draws),
        }
    return out


def recompute_c3_excluding_simple(
    c3_records: Sequence[Mapping[str, Any]],
    *,
    val_by_sid: Mapping[str, Mapping[str, Any]],
    selections_by_sid: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Recompute C3 G/W on hard_46 after excluding the exact taught simple variant per problem.

    Raises ValueError immediately if ``simple_per_variant_outcomes`` is missing or mismatched.
    """
    hard_sids = set(selections_by_sid.keys())
    out: list[dict[str, Any]] = []
    for rec in c3_records:
        sid = str(rec.get("source_id", ""))
        if sid not in hard_sids:
            continue
        prob = val_by_sid[sid]
        sel = selections_by_sid[sid]
        outcomes = rec.get("simple_per_variant_outcomes")
        if not isinstance(outcomes, list) or len(outcomes) != len(prob["variants"]):
            raise ValueError(
                f"MISSING_C3_PER_VARIANT_OUTCOMES: source_id={sid} dialogue_idx={rec.get('dialogue_idx')} "
                f"outcomes_len={len(outcomes) if isinstance(outcomes, list) else None} vs variants={len(prob['variants'])}"
            )
        recorded_p_pres = rec.get("variant_p_pres")
        if isinstance(recorded_p_pres, list) and len(recorded_p_pres) == len(prob["variants"]):
            for idx, (rp, v) in enumerate(zip(recorded_p_pres, prob["variants"])):
                if abs(float(rp) - float(v["p_pre"])) > 1e-9:
                    raise ValueError(
                        f"C3 variant_p_pres mismatch for {sid} idx={idx}: {rp} vs {v['p_pre']}"
                    )

        _, rem_vars = build_remaining_simple_variants(prob, sel)
        chosen_idx = int(sel["simple_variant_idx"])
        rem_outcomes = [outs for idx, outs in enumerate(outcomes) if idx != chosen_idx]
        assert len(rem_outcomes) == len(rem_vars)

        if not rem_vars:
            wnorm = {"valid": False, "g": 0.0, "w": 0.0, "g_over_w": 0.0}
            per_var_p_post: list[Optional[float]] = []
        else:
            per_var_p_post = []
            for outs in rem_outcomes:
                sc = [x for x in outs if x is not None]
                per_var_p_post.append((sum(sc) / len(sc)) if sc else None)
            wnorm = compute_dialogue_wnorm_gw(rem_vars, per_var_p_post)

        new_rec = dict(rec)
        new_rec["recomputed_excluded_variant_id"] = str(sel["simple_variant_id"])
        new_rec["recomputed_test_variant_ids"] = [sv.variant_id for sv in rem_vars]
        new_rec["simple_per_variant_outcomes"] = rem_outcomes
        new_rec["variant_p_pres"] = [sv.p_pre for sv in rem_vars]
        new_rec["wnorm_valid"] = bool(wnorm["valid"])
        new_rec["wnorm_g"] = float(wnorm["g"])
        new_rec["wnorm_w"] = float(wnorm["w"])
        new_rec["wnorm_g_over_w"] = float(wnorm["g_over_w"])
        out.append(new_rec)
    return out
