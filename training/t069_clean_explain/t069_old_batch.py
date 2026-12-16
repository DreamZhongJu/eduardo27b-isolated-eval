"""T-069 old-batch 0-GPU recomputation on T-063 and T-064 post-test records.

Card v3 / Inbox #3 must-report descriptive:
- Restricts the self-built line to the filtered (non-overlapping) variants and
  recomputes, using ``t063_posttest.score_rows_from_record(..., keep_self_idx=...)``
  and problem-level paired bootstrap (10,000 draws, seed=42):
  1. T-063 cross-line selection gain (EX-pick - EX-1, plus EX-pick - EX-mean),
     where both self-built picking and scoring use the filtered variants.
  2. T-064 main judge (Delta_SFT = EX-pick - SFT-mean) under TWO views:
     (a) keep original T-064 picks, filter self-built variants only at scoring;
     (b) re-pick on filtered T-063 self-built scores AND filter at scoring
         (explicitly reporting if any newly picked EX-j slot was not executed
         in T-064's 3-arm batch — never fabricating missing records).
- Pure stdlib at import time; outputs counts and statistics only (zero text).
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

from training.t069_clean_explain import t069_core as core

T064_SFT_ARM = "CS-BSP-27B-SFT"
T064_PICK_A_ARM = "EX-pickA"
T064_PICK_S_ARM = "EX-pickS"
T064_EX1_ARM = "EX-1"
T064_PA0_ARM = "PA-0"
T064_PA3_ARM = "PA-3"


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    return (sum(vals) / len(vals)) if vals else None


def _bootstrap(values: Mapping[str, float], *, seed: int, draws: int) -> dict:
    from training.t063_example_homework.t063_stats import bootstrap_mean

    return bootstrap_mean(values, seed=seed, draws=draws)


def _paired_diff(
    left: Mapping[str, Optional[float]],
    right: Mapping[str, Optional[float]],
    sids: Sequence[str],
    *,
    seed: int,
    draws: int,
) -> dict:
    vals: dict = {}
    for sid in sids:
        a = left.get(sid)
        b = right.get(sid)
        if a is not None and b is not None:
            vals[str(sid)] = float(a) - float(b)
    return _bootstrap(vals, seed=seed, draws=draws)


def _two_line_diff(
    left_self: Mapping[str, Optional[float]],
    right_self: Mapping[str, Optional[float]],
    left_auth: Mapping[str, Optional[float]],
    right_auth: Mapping[str, Optional[float]],
    sids: Sequence[str],
    *,
    seed: int,
    draws: int,
) -> dict:
    d_self = _paired_diff(left_self, right_self, sids, seed=seed, draws=draws)
    d_auth = _paired_diff(left_auth, right_auth, sids, seed=seed, draws=draws)
    avg: dict = {}
    for sid in sids:
        a1, b1 = left_self.get(sid), right_self.get(sid)
        a2, b2 = left_auth.get(sid), right_auth.get(sid)
        if None not in (a1, b1, a2, b2):
            avg[str(sid)] = 0.5 * ((float(a1) - float(b1)) + (float(a2) - float(b2)))
    return {
        "per_line": {"self_built": d_self, "author": d_auth},
        "two_line_mean": _bootstrap(avg, seed=seed, draws=draws),
    }


def _keep_indices_for_record(
    rec: Mapping[str, Any],
    kept_vids_by_sid: Mapping[str, Sequence[str]],
) -> Optional[list]:
    """Return indices of ``rec['self_variants']`` belonging to the kept set.

    Returns None if the record does not carry per-variant self_variants /
    self_outcomes.
    """
    sv = rec.get("self_variants")
    so = rec.get("self_outcomes")
    if not isinstance(sv, list) or not isinstance(so, list) or len(sv) != len(so):
        return None
    sid = str(rec.get("sid"))
    kept_set = set(str(x) for x in (kept_vids_by_sid.get(sid) or ()))
    return [i for i, v in enumerate(sv) if str(v.get("variant_id")) in kept_set]


def _score_record_lines(
    rec: Mapping[str, Any],
    *,
    keep_self_idx: Optional[Sequence[int]],
    score_fn: Any = None,
    wnorm_fn: Any = None,
) -> dict:
    if score_fn is None:
        from training.t063_example_homework.t063_posttest import score_rows_from_record

        score_fn = score_rows_from_record
    rows = score_fn(rec, keep_self_idx=keep_self_idx, wnorm_fn=wnorm_fn)
    out = {"self_built": None, "author": None}
    for r in rows:
        line = str(r.get("line"))
        if line in out and r.get("full") is not None:
            out[line] = float(r["full"])
    return out


def _attempt_count_stats(
    records: Sequence[Mapping[str, Any]],
    kept_vids_by_sid: Mapping[str, Sequence[str]],
    sids_set: set,
) -> dict:
    before_counts: list = []
    after_counts: list = []
    with_per_var = 0
    total = 0
    for rec in records:
        if str(rec.get("sid")) not in sids_set:
            continue
        total += 1
        sv = rec.get("self_variants")
        so = rec.get("self_outcomes")
        if not isinstance(sv, list) or not isinstance(so, list) or len(sv) != len(so):
            continue
        with_per_var += 1
        before_counts.append(sum(len(o) for o in so))
        keep = _keep_indices_for_record(rec, kept_vids_by_sid) or []
        after_counts.append(sum(len(so[i]) for i in keep))
    return {
        "records_total": total,
        "records_with_per_variant_outcomes": with_per_var,
        "computable": bool(total > 0 and with_per_var == total),
        "self_attempts_before_mean": _mean(before_counts),
        "self_attempts_after_mean": _mean(after_counts),
        "self_attempts_after_min": (min(after_counts) if after_counts else None),
        "self_attempts_after_max": (max(after_counts) if after_counts else None),
    }


def _recompute_t063_mode(
    records: Sequence[Mapping[str, Any]],
    *,
    sids: Sequence[str],
    kept_vids_by_sid: Optional[Mapping[str, Sequence[str]]],
    seed: int,
    draws: int,
    score_fn: Any = None,
    wnorm_fn: Any = None,
) -> dict:
    from training.t063_example_homework.t063_sft_compare import pick_arm

    sids_set = set(str(s) for s in sids)
    # sid -> arm -> {self_built, author}
    by_sid: dict = {}
    for rec in records:
        sid = str(rec.get("sid"))
        if sid not in sids_set:
            continue
        arm = str(rec.get("arm"))
        keep = (
            _keep_indices_for_record(rec, kept_vids_by_sid)
            if kept_vids_by_sid is not None
            else None
        )
        by_sid.setdefault(sid, {})[arm] = _score_record_lines(
            rec, keep_self_idx=keep, score_fn=score_fn, wnorm_fn=wnorm_fn
        )

    picks: dict = {}
    pick_a_self: dict = {}
    pick_s_auth: dict = {}
    ex1_self: dict = {}
    ex1_auth: dict = {}
    ex_mean_self: dict = {}
    ex_mean_auth: dict = {}

    for sid in sids:
        per = by_sid.get(sid) or {}
        avail = [a for a in core.EX_ARMS if a in per]
        auth_scores = {a: per[a].get("author") for a in avail}
        self_scores = {a: per[a].get("self_built") for a in avail}
        pa = pick_arm(auth_scores, avail)
        ps = pick_arm(self_scores, avail)
        picks[sid] = {"author_pick": pa, "self_pick": ps}
        pick_a_self[sid] = self_scores.get(pa) if pa else None
        pick_s_auth[sid] = auth_scores.get(ps) if ps else None
        ex1_self[sid] = self_scores.get("EX-1")
        ex1_auth[sid] = auth_scores.get("EX-1")
        ex_mean_self[sid] = _mean([self_scores[a] for a in avail])
        ex_mean_auth[sid] = _mean([auth_scores[a] for a in avail])

    return {
        "picks": picks,
        "by_sid_scores": by_sid,
        "ex_pick_minus_ex1": _two_line_diff(
            pick_a_self, ex1_self, pick_s_auth, ex1_auth, sids, seed=seed, draws=draws
        ),
        "ex_pick_minus_ex_mean": _two_line_diff(
            pick_a_self, ex_mean_self, pick_s_auth, ex_mean_auth, sids, seed=seed, draws=draws
        ),
        "levels": {
            "self_built": {
                "EX_pickA": _mean([pick_a_self.get(s) for s in sids]),
                "EX_1": _mean([ex1_self.get(s) for s in sids]),
                "EX_mean": _mean([ex_mean_self.get(s) for s in sids]),
            },
            "author": {
                "EX_pickS": _mean([pick_s_auth.get(s) for s in sids]),
                "EX_1": _mean([ex1_auth.get(s) for s in sids]),
                "EX_mean": _mean([ex_mean_auth.get(s) for s in sids]),
            },
        },
    }


def _recompute_t064_mode(
    records: Sequence[Mapping[str, Any]],
    *,
    sids: Sequence[str],
    kept_vids_by_sid: Optional[Mapping[str, Sequence[str]]],
    seed: int,
    draws: int,
    score_fn: Any = None,
    wnorm_fn: Any = None,
) -> dict:
    sids_set = set(str(s) for s in sids)
    # sid -> arm -> list of {self_built, author, picked_arm}
    by_sid: dict = {}
    for rec in records:
        sid = str(rec.get("sid"))
        if sid not in sids_set:
            continue
        arm = str(rec.get("arm"))
        keep = (
            _keep_indices_for_record(rec, kept_vids_by_sid)
            if kept_vids_by_sid is not None
            else None
        )
        sc = _score_record_lines(
            rec, keep_self_idx=keep, score_fn=score_fn, wnorm_fn=wnorm_fn
        )
        sc["picked_arm"] = rec.get("picked_arm")
        by_sid.setdefault(sid, {}).setdefault(arm, []).append(sc)

    pick_a_self: dict = {}
    pick_s_auth: dict = {}
    sft_self: dict = {}
    sft_auth: dict = {}
    ex1_self: dict = {}
    ex1_auth: dict = {}
    pa0_self: dict = {}
    pa0_auth: dict = {}
    pa3_self: dict = {}
    pa3_auth: dict = {}
    # Keep EX-pickA / EX-pickS / EX-1 separately so same-pick arms never swap seed draws
    t064_pick_a_arm: dict = {}
    t064_pick_s_arm: dict = {}
    t064_ex_scores_by_slot: dict = {}

    for sid in sids:
        per = by_sid.get(sid) or {}
        pa_rows = per.get(T064_PICK_A_ARM) or []
        ps_rows = per.get(T064_PICK_S_ARM) or []
        sft_rows = per.get(T064_SFT_ARM) or []
        ex1_rows = per.get(T064_EX1_ARM) or []
        pa0_rows = per.get(T064_PA0_ARM) or []
        pa3_rows = per.get(T064_PA3_ARM) or []

        pick_a_self[sid] = _mean([r["self_built"] for r in pa_rows])
        pick_s_auth[sid] = _mean([r["author"] for r in ps_rows])
        sft_self[sid] = _mean([r["self_built"] for r in sft_rows])
        sft_auth[sid] = _mean([r["author"] for r in sft_rows])
        ex1_self[sid] = _mean([r["self_built"] for r in ex1_rows])
        ex1_auth[sid] = _mean([r["author"] for r in ex1_rows])
        pa0_self[sid] = _mean([r["self_built"] for r in pa0_rows])
        pa0_auth[sid] = _mean([r["author"] for r in pa0_rows])
        pa3_self[sid] = _mean([r["self_built"] for r in pa3_rows])
        pa3_auth[sid] = _mean([r["author"] for r in pa3_rows])

        t064_pick_a_arm[sid] = str(pa_rows[0]["picked_arm"]) if (pa_rows and pa_rows[0].get("picked_arm")) else None
        t064_pick_s_arm[sid] = str(ps_rows[0]["picked_arm"]) if (ps_rows and ps_rows[0].get("picked_arm")) else None
        slot_map: dict = {}
        for r in ps_rows:
            pa_lbl = r.get("picked_arm")
            if pa_lbl:
                slot_map.setdefault(str(pa_lbl), r)
        for r in pa_rows:
            pa_lbl = r.get("picked_arm")
            if pa_lbl:
                slot_map.setdefault(str(pa_lbl), r)
        for r in ex1_rows:
            slot_map.setdefault("EX-1", r)
        t064_ex_scores_by_slot[sid] = slot_map

    delta = _two_line_diff(
        pick_a_self, sft_self, pick_s_auth, sft_auth, sids, seed=seed, draws=draws
    )
    pa_ctrl = _two_line_diff(
        pa3_self, pa0_self, pa3_auth, pa0_auth, sids, seed=seed, draws=draws
    )
    return {
        "delta_sft": delta["two_line_mean"],
        "per_line": delta["per_line"],
        "positive_control": pa_ctrl["per_line"],
        "levels": {
            "self_built": {
                "PA-0": _mean([pa0_self.get(s) for s in sids]),
                "PA-3": _mean([pa3_self.get(s) for s in sids]),
                "EX_pickA": _mean([pick_a_self.get(s) for s in sids]),
                "EX_1": _mean([ex1_self.get(s) for s in sids]),
                "SFT_mean": _mean([sft_self.get(s) for s in sids]),
            },
            "author": {
                "PA-0": _mean([pa0_auth.get(s) for s in sids]),
                "PA-3": _mean([pa3_auth.get(s) for s in sids]),
                "EX_pickS": _mean([pick_s_auth.get(s) for s in sids]),
                "EX_1": _mean([ex1_auth.get(s) for s in sids]),
                "SFT_mean": _mean([sft_auth.get(s) for s in sids]),
            },
        },
        "_sft_self": sft_self,
        "_sft_auth": sft_auth,
        "_pick_a_self": pick_a_self,
        "_pick_s_auth": pick_s_auth,
        "_pick_a_arm": t064_pick_a_arm,
        "_pick_s_arm": t064_pick_s_arm,
        "_t064_ex_scores_by_slot": t064_ex_scores_by_slot,
    }


def recompute_old_batches(
    *,
    t063_records: Optional[Sequence[Mapping[str, Any]]],
    t064_records: Optional[Sequence[Mapping[str, Any]]],
    kept_vids_by_sid: Mapping[str, Sequence[str]],
    sids: Sequence[str],
    seed: int = core.DEFAULT_SEED,
    draws: int = core.DEFAULT_DRAWS,
    score_fn: Any = None,
    wnorm_fn: Any = None,
) -> dict:
    """Run all card v3 0-GPU old-batch recomputations (counts and stats only)."""
    ordered_sids = [str(s) for s in sids]
    sids_set = set(ordered_sids)

    out: dict = {
        "n_problems": len(ordered_sids),
        "seed": int(seed),
        "draws": int(draws),
        "t063": {"computable": False},
        "t064_keep_pick_filter_scoring": {"computable": False},
        "t064_repick_and_filter_scoring": {"computable": False},
    }

    t063_orig = None
    t063_filt = None
    if t063_records:
        t063_att = _attempt_count_stats(t063_records, kept_vids_by_sid, sids_set)
        if t063_att["computable"]:
            t063_orig = _recompute_t063_mode(
                t063_records, sids=ordered_sids, kept_vids_by_sid=None,
                seed=seed, draws=draws, score_fn=score_fn, wnorm_fn=wnorm_fn,
            )
            t063_filt = _recompute_t063_mode(
                t063_records, sids=ordered_sids, kept_vids_by_sid=kept_vids_by_sid,
                seed=seed, draws=draws, score_fn=score_fn, wnorm_fn=wnorm_fn,
            )
            auth_changed = sum(
                1 for s in ordered_sids
                if t063_orig["picks"][s]["author_pick"] != t063_filt["picks"][s]["author_pick"]
            )
            self_changed = sum(
                1 for s in ordered_sids
                if t063_orig["picks"][s]["self_pick"] != t063_filt["picks"][s]["self_pick"]
            )
            out["t063"] = {
                "computable": True,
                "attempt_counts": t063_att,
                "author_pick_changed_problems": auth_changed,
                "self_pick_changed_problems": self_changed,
                "unfiltered_ex_pick_minus_ex1": t063_orig["ex_pick_minus_ex1"],
                "unfiltered_ex_pick_minus_ex_mean": t063_orig["ex_pick_minus_ex_mean"],
                "filtered_repicked_ex_pick_minus_ex1": t063_filt["ex_pick_minus_ex1"],
                "filtered_repicked_ex_pick_minus_ex_mean": t063_filt["ex_pick_minus_ex_mean"],
                "filtered_levels": t063_filt["levels"],
            }
        else:
            out["t063"] = {"computable": False, "attempt_counts": t063_att}

    if t064_records:
        t064_att = _attempt_count_stats(t064_records, kept_vids_by_sid, sids_set)
        if t064_att["computable"]:
            t064_unfilt = _recompute_t064_mode(
                t064_records, sids=ordered_sids, kept_vids_by_sid=None,
                seed=seed, draws=draws, score_fn=score_fn, wnorm_fn=wnorm_fn,
            )
            t064_keep = _recompute_t064_mode(
                t064_records, sids=ordered_sids, kept_vids_by_sid=kept_vids_by_sid,
                seed=seed, draws=draws, score_fn=score_fn, wnorm_fn=wnorm_fn,
            )
            out["t064_unfiltered_check"] = {
                "delta_sft": t064_unfilt["delta_sft"],
                "per_line": t064_unfilt["per_line"],
                "levels": t064_unfilt["levels"],
            }
            out["t064_keep_pick_filter_scoring"] = {
                "computable": True,
                "attempt_counts": t064_att,
                "delta_sft": t064_keep["delta_sft"],
                "per_line": t064_keep["per_line"],
                "positive_control": t064_keep["positive_control"],
                "levels": t064_keep["levels"],
            }

            if t063_filt is not None and t063_orig is not None:
                slot_scores_t064 = t064_keep["_t064_ex_scores_by_slot"]
                repick_a_self: dict = {}
                repick_s_auth_in_t064: dict = {}
                repick_s_auth_t063_fallback: dict = {}
                avail_sids: list = []
                missing_sids: list = []
                self_changed_n = 0

                for sid in ordered_sids:
                    new_pa = t063_filt["picks"][sid]["author_pick"]
                    new_ps = t063_filt["picks"][sid]["self_pick"]
                    old_ps = t063_orig["picks"][sid]["self_pick"]
                    if new_ps != old_ps:
                        self_changed_n += 1

                    # Author pick: always keep EX-pickA's own seed draw when unchanged
                    if new_pa == t064_keep["_pick_a_arm"].get(sid):
                        repick_a_self[sid] = t064_keep["_pick_a_self"].get(sid)
                    elif new_pa and new_pa in (slot_scores_t064.get(sid) or {}):
                        repick_a_self[sid] = slot_scores_t064[sid][new_pa]["self_built"]
                    else:
                        repick_a_self[sid] = None

                    # Self pick: always keep EX-pickS's own seed draw when unchanged;
                    # only fall back to EX-pickA / EX-1 if changed and that slot ran in T-064
                    if new_ps == t064_keep["_pick_s_arm"].get(sid):
                        repick_s_auth_in_t064[sid] = t064_keep["_pick_s_auth"].get(sid)
                        avail_sids.append(sid)
                    elif new_ps and new_ps in (slot_scores_t064.get(sid) or {}):
                        repick_s_auth_in_t064[sid] = slot_scores_t064[sid][new_ps]["author"]
                        avail_sids.append(sid)
                    else:
                        repick_s_auth_in_t064[sid] = None
                        missing_sids.append(sid)

                    # Full 94-problem cross-batch reference using T-063's author score for new_ps
                    if new_ps and new_ps in (t063_filt["by_sid_scores"].get(sid) or {}):
                        repick_s_auth_t063_fallback[sid] = t063_filt["by_sid_scores"][sid][new_ps].get("author")
                    else:
                        repick_s_auth_t063_fallback[sid] = None

                sft_self = t064_keep["_sft_self"]
                sft_auth = t064_keep["_sft_auth"]
                full_t064_ok = len(missing_sids) == 0

                same_batch_repick = _two_line_diff(
                    repick_a_self, sft_self, repick_s_auth_in_t064, sft_auth,
                    avail_sids, seed=seed, draws=draws,
                )
                self_line_full94 = _paired_diff(
                    repick_a_self, sft_self, ordered_sids, seed=seed, draws=draws
                )
                hybrid_full94 = _two_line_diff(
                    repick_a_self, sft_self, repick_s_auth_t063_fallback, sft_auth,
                    ordered_sids, seed=seed, draws=draws,
                )

                out["t064_repick_and_filter_scoring"] = {
                    "computable": full_t064_ok,
                    "full_same_batch_computable": full_t064_ok,
                    "n_problems_total": len(ordered_sids),
                    "n_self_pick_changed": self_changed_n,
                    "n_new_self_pick_available_in_t064": len(avail_sids),
                    "n_new_self_pick_missing_in_t064": len(missing_sids),
                    "self_built_full94": self_line_full94,
                    "same_batch_available_subset": {
                        "n_problems": len(avail_sids),
                        "delta_sft": same_batch_repick["two_line_mean"],
                        "per_line": same_batch_repick["per_line"],
                    },
                    "cross_batch_t063_author_fallback_full94": {
                        "n_problems": len(ordered_sids),
                        "delta_sft": hybrid_full94["two_line_mean"],
                        "per_line": hybrid_full94["per_line"],
                    },
                }
        else:
            out["t064_keep_pick_filter_scoring"] = {"computable": False, "attempt_counts": t064_att}

    core.assert_no_text_leak(out)
    return out
