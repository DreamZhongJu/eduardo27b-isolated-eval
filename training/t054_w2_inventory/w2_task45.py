"""T-054 W2 tasks 4a (method-distance label inventory) and 5 (CHANGED-subset floor check).

Both tasks are pure recount/recompute over already-landed records. No model inference,
no re-running of post-tests, no test-set access.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.headroom_test.analysis import (
    _gw_all,
    _gw_teaching_ok,
    cluster_bootstrap_metric,
    cluster_bootstrap_paired_diff,
)
from training.headroom_test.headroom_runner import load_val_problems
from training.routeA_train.prepare_parquet import (
    DEFAULT_T023_JSONL,
    EXPECTED_T023_JSONL_SHA256,
)
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.schema_grounded.method_split import (
    METHOD_SPLIT_LABELS,
    attach_transcript_per_variant_outcomes,
    filter_records_by_kept_variants,
    summarize_labeling_consistency,
)
from training.schema_grounded.probe_runner import (
    DEFAULT_PROBE_C_FULL_DIR,
    DEFAULT_STAGE1_PROBE_A_RECORDS_JSONL,
    DEFAULT_T038_RECORDS_JSONL,
    load_t038_condition_records,
)

from training.t054_w2_inventory.w2_common import (
    StopLine,
    file_inventory,
    key_names,
    ratio,
    read_jsonl,
    sha256_file,
)

SEED = 42
DRAWS = 10000
FLOOR_THRESHOLD = 0.16


def load_val_pool(val_parquet: Path = DEFAULT_T026_VAL_PARQUET) -> dict[str, Any]:
    problems, meta = load_val_problems(val_parquet, num_problems=100, seed=SEED, verify_sha256=True)
    prob_by_sid = {str(p["source_id"]): p for p in problems}
    return {"problems": problems, "prob_by_sid": prob_by_sid, "meta": meta}


def load_t023_pool_for_sids(
    sids: set[str], t023_jsonl: Path = DEFAULT_T023_JSONL
) -> dict[tuple[str, str], dict[str, Any]]:
    """Read T-023 variant metadata (sha256-verified) restricted to the given source_ids."""
    actual = sha256_file(t023_jsonl)
    if actual != EXPECTED_T023_JSONL_SHA256.strip().lower():
        raise StopLine(f"t023_sha256_mismatch: {actual}")
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(t023_jsonl):
        sid = str(row["source_id"])
        if sid not in sids:
            continue
        for v in row.get("variants") or []:
            vid = str(v["variant_id"])
            out[(sid, vid)] = {
                "n_correct_hybrid": int(v["n_correct_hybrid"]),
                "n_scored": int(v.get("n_scored", 16)),
                "generation_tier": str(v.get("generation_tier", "")),
                "origin": str(v.get("origin", "")),
            }
    return out


def build_kept_indices(
    label_records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, list[int]]], dict[str, set[str]], set[str]]:
    self_kept: dict[str, dict[str, list[int]]] = {lbl: {} for lbl in METHOD_SPLIT_LABELS}
    auth_kept: dict[str, set[str]] = {lbl: set() for lbl in METHOD_SPLIT_LABELS}
    dev_sids: set[str] = set()
    for r in label_records:
        lbl = str(r.get("final_label") or "").upper()
        if lbl not in METHOD_SPLIT_LABELS:
            continue
        sid = str(r["source_id"])
        dev_sids.add(sid)
        if r.get("track") == "self_built":
            self_kept[lbl].setdefault(sid, []).append(int(r["variant_idx"]))
        elif r.get("track") == "author":
            auth_kept[lbl].add(sid)
    for lbl in METHOD_SPLIT_LABELS:
        for sid in self_kept[lbl]:
            self_kept[lbl][sid].sort()
    return self_kept, auth_kept, dev_sids


def run_task4a(ctx: Mapping[str, Any]) -> dict[str, Any]:
    labels_path: Path = ctx["t042_run_dir"] / "method_split_pass_labels.jsonl"
    if not labels_path.is_file():
        raise StopLine(f"missing_label_file: {labels_path}")
    records = read_jsonl(labels_path)
    if not records:
        raise StopLine("empty_label_file")

    self_kept, auth_kept, dev_sids = build_kept_indices(records)
    consistency = summarize_labeling_consistency(records)

    def _count(track: str, lbl: str) -> int:
        return sum(1 for r in records if r.get("track") == track and str(r.get("final_label")) == lbl)

    distribution: dict[str, Any] = {}
    for track in ("self_built", "author"):
        same = _count(track, "SAME")
        chg = _count(track, "CHANGED")
        tot = same + chg
        distribution[track] = {
            "variants": tot,
            "SAME": same,
            "CHANGED": chg,
            "same_ratio": ratio(same, tot),
            "problems": len({str(r["source_id"]) for r in records if r.get("track") == track}),
        }
    tot_same = distribution["self_built"]["SAME"] + distribution["author"]["SAME"]
    tot_chg = distribution["self_built"]["CHANGED"] + distribution["author"]["CHANGED"]
    distribution["overall"] = {
        "variants": tot_same + tot_chg,
        "SAME": tot_same,
        "CHANGED": tot_chg,
        "same_ratio": ratio(tot_same, tot_same + tot_chg),
    }

    tier_table: dict[str, Any] = {}
    for tier in ("简单", "中等", "困难", "未知"):
        sub = [r for r in records if r.get("track") == "self_built" and str(r.get("tier") or "未知") == tier]
        if not sub:
            continue
        same = sum(1 for r in sub if r.get("final_label") == "SAME")
        chg = sum(1 for r in sub if r.get("final_label") == "CHANGED")
        tier_table[tier] = {
            "variants": len(sub),
            "SAME": same,
            "CHANGED": chg,
            "same_ratio": ratio(same, len(sub)),
            "problems": len({str(r["source_id"]) for r in sub}),
        }

    answer_ct: dict[str, Any] = {}
    for track in ("self_built", "author"):
        sub = [r for r in records if r.get("track") == track and r.get("answer_same_as_source") is not None]
        same_ans = [r for r in sub if r.get("answer_same_as_source")]
        diff_ans = [r for r in sub if not r.get("answer_same_as_source")]
        answer_ct[track] = {
            "answer_same_total": len(same_ans),
            "answer_same_SAME": sum(1 for r in same_ans if r.get("final_label") == "SAME"),
            "answer_same_CHANGED": sum(1 for r in same_ans if r.get("final_label") == "CHANGED"),
            "answer_diff_total": len(diff_ans),
            "answer_diff_SAME": sum(1 for r in diff_ans if r.get("final_label") == "SAME"),
            "answer_diff_CHANGED": sum(1 for r in diff_ans if r.get("final_label") == "CHANGED"),
        }

    # Self-built pool coverage: reusable (labeled) vs unlabeled.
    prob_by_sid: Mapping[str, Mapping[str, Any]] = ctx["prob_by_sid"]
    labeled_keys = {
        (sid, int(idx))
        for lbl in METHOD_SPLIT_LABELS
        for sid, idxs in self_kept[lbl].items()
        for idx in idxs
    }
    dev100_self_keys = {
        (sid, idx)
        for sid, p in prob_by_sid.items()
        for idx in range(len(p["variants"]))
    }
    dev94_self_keys = {k for k in dev100_self_keys if k[0] in dev_sids}
    unlabeled_dev100 = sorted(dev100_self_keys - labeled_keys)
    unlabeled_dev94 = sorted(dev94_self_keys - labeled_keys)

    t023_pool = load_t023_pool_for_sids(set(prob_by_sid.keys()))
    t023_keys = set(t023_pool.keys())
    val_vid_keys = {
        (sid, str(v["variant_id"]))
        for sid, p in prob_by_sid.items()
        for v in p["variants"]
    }
    labeled_vid_keys = {
        (sid, str(prob_by_sid[sid]["variants"][idx]["variant_id"]))
        for sid, idx in labeled_keys
        if sid in prob_by_sid and idx < len(prob_by_sid[sid]["variants"])
    }

    pure_same = {s for s in self_kept["SAME"] if s not in self_kept["CHANGED"]}
    pure_chg = {s for s in self_kept["CHANGED"] if s not in self_kept["SAME"]}
    mixed = set(self_kept["SAME"]) & set(self_kept["CHANGED"])

    return {
        "status": "OK",
        "label_file": file_inventory(labels_path),
        "label_record_keys": key_names(records),
        "label_records": len(records),
        "label_calls": sum(int(r.get("calls", 0)) for r in records),
        "label_tech_failed": sum(int(r.get("tech_failed", 0)) for r in records),
        "distribution": distribution,
        "self_built_by_tier": tier_table,
        "answer_same_as_source_crosstab": answer_ct,
        "labeling_consistency": consistency,
        "coverage": {
            "dev94_problems": len(dev_sids),
            "self_built_pure_same_problems": len(pure_same),
            "self_built_pure_changed_problems": len(pure_chg),
            "self_built_mixed_problems": len(mixed),
            "dev94_self_built_variants": len(dev94_self_keys),
            "dev94_labeled": len(dev94_self_keys & labeled_keys),
            "dev94_unlabeled": len(unlabeled_dev94),
            "dev100_self_built_variants": len(dev100_self_keys),
            "dev100_labeled": len(dev100_self_keys & labeled_keys),
            "dev100_unlabeled": len(unlabeled_dev100),
            "dev100_unlabeled_problems": len({sid for sid, _ in unlabeled_dev100}),
            "dev100_reusable_ratio": ratio(len(dev100_self_keys & labeled_keys), len(dev100_self_keys)),
            "t023_variants_for_dev100": len(t023_keys),
            "t023_only_not_in_val": len(t023_keys - val_vid_keys),
            "val_only_not_in_t023": len(val_vid_keys - t023_keys),
            "t023_labeled": len(t023_keys & labeled_vid_keys),
            "t023_unlabeled": len(t023_keys - labeled_vid_keys),
        },
        "author_track": {
            "SAME_problems": len(auth_kept["SAME"]),
            "CHANGED_problems": len(auth_kept["CHANGED"]),
        },
    }


def _level(records: Sequence[dict[str, Any]], ratio_fn: Any) -> dict[str, Any]:
    return cluster_bootstrap_metric(records, ratio_fn, seed=SEED, draws=DRAWS)


def _diff(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]], ratio_fn: Any) -> dict[str, Any]:
    return cluster_bootstrap_paired_diff(a, b, ratio_fn, seed=SEED, draws=DRAWS)


def run_task5(ctx: Mapping[str, Any]) -> dict[str, Any]:
    labels_path: Path = ctx["t042_run_dir"] / "method_split_pass_labels.jsonl"
    records = read_jsonl(labels_path)
    self_kept, _auth_kept, dev_sids = build_kept_indices(records)
    prob_by_sid: Mapping[str, Mapping[str, Any]] = ctx["prob_by_sid"]
    all_val_sids = set(prob_by_sid.keys())

    pa3_path = DEFAULT_STAGE1_PROBE_A_RECORDS_JSONL
    c3_path = DEFAULT_T038_RECORDS_JSONL
    sw_dir = DEFAULT_PROBE_C_FULL_DIR
    for p in (pa3_path, c3_path, sw_dir / "probe_c_records.jsonl", sw_dir / "transcripts"):
        if not Path(p).exists():
            raise StopLine(f"missing_input: {p}")

    pa3_all = load_t038_condition_records(pa3_path, condition_id="PA-3", allowed_source_ids=all_val_sids)
    c3_all = load_t038_condition_records(c3_path, condition_id="C3", allowed_source_ids=all_val_sids)
    sw_raw = load_t038_condition_records(
        sw_dir / "probe_c_records.jsonl", condition_id="SW", allowed_source_ids=all_val_sids
    )
    sw_all = attach_transcript_per_variant_outcomes(
        sw_raw, transcripts_dir=sw_dir / "transcripts", condition_id="SW"
    )

    def _dev94(rs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [dict(r) for r in rs if str(r.get("source_id")) in dev_sids]

    pa3 = _dev94(pa3_all)
    c3 = _dev94(c3_all)
    sw = _dev94(sw_all)
    if not pa3 or not c3 or not sw:
        raise StopLine("empty_condition_records_on_dev94")

    pa3_has_pvo = all(r.get("simple_per_variant_outcomes") is not None for r in pa3)

    def _split(rs: Sequence[dict[str, Any]], lbl: str) -> list[dict[str, Any]]:
        return filter_records_by_kept_variants(
            rs,
            track="self_built",
            prob_by_sid=prob_by_sid,
            kept_indices_by_sid=self_kept[lbl],
        )

    out: dict[str, Any] = {
        "status": "OK",
        "inputs": {
            "pa3_records": file_inventory(Path(pa3_path)),
            "c3_records": file_inventory(Path(c3_path)),
            "sw_records": file_inventory(sw_dir / "probe_c_records.jsonl"),
        },
        "record_keys": {
            "pa3": key_names(pa3),
            "c3": key_names(c3),
            "sw": key_names(sw),
        },
        "dev94_problems": len(dev_sids),
        "pa3_has_per_variant_outcomes": pa3_has_pvo,
        "variant_counts": {
            "SAME": sum(len(v) for v in self_kept["SAME"].values()),
            "CHANGED": sum(len(v) for v in self_kept["CHANGED"].values()),
        },
    }

    c3_same, c3_chg = _split(c3, "SAME"), _split(c3, "CHANGED")
    sw_same, sw_chg = _split(sw, "SAME"), _split(sw, "CHANGED")

    out["levels_self_built"] = {
        "C3": {"SAME": _level(c3_same, _gw_all), "CHANGED": _level(c3_chg, _gw_all)},
        "SW": {
            "SAME": _level(sw_same, _gw_all),
            "CHANGED": _level(sw_chg, _gw_all),
            "SAME_teaching_ok": _level(sw_same, _gw_teaching_ok),
            "CHANGED_teaching_ok": _level(sw_chg, _gw_teaching_ok),
        },
    }
    out["diffs_self_built"] = {
        "SW_minus_C3": {
            "SAME": _diff(sw_same, c3_same, _gw_all),
            "CHANGED": _diff(sw_chg, c3_chg, _gw_all),
            "SAME_teaching_ok": _diff(sw_same, c3_same, _gw_teaching_ok),
            "CHANGED_teaching_ok": _diff(sw_chg, c3_chg, _gw_teaching_ok),
        }
    }

    pure_same_sids = {
        sid
        for sid in self_kept["SAME"]
        if sid not in self_kept["CHANGED"]
        and len(self_kept["SAME"][sid]) == len(prob_by_sid[sid]["variants"])
    }
    pure_chg_sids = {
        sid
        for sid in self_kept["CHANGED"]
        if sid not in self_kept["SAME"]
        and len(self_kept["CHANGED"][sid]) == len(prob_by_sid[sid]["variants"])
    }
    mixed_sids = set(self_kept["SAME"]) & set(self_kept["CHANGED"])

    if pa3_has_pvo:
        pa3_same, pa3_chg = _split(pa3, "SAME"), _split(pa3, "CHANGED")
        out["pa3_granularity"] = "exact_variant_level"
        out["levels_self_built"]["PA-3"] = {
            "SAME": _level(pa3_same, _gw_all),
            "CHANGED": _level(pa3_chg, _gw_all),
        }
        out["diffs_self_built"]["PA3_minus_C3"] = {
            "SAME": _diff(pa3_same, c3_same, _gw_all),
            "CHANGED": _diff(pa3_chg, c3_chg, _gw_all),
        }
        pa3_changed_level = out["levels_self_built"]["PA-3"]["CHANGED"]["mean"]
        pa3_chg_diff = out["diffs_self_built"]["PA3_minus_C3"]["CHANGED"]
        pa3_evidence = "exact_variant_level"
    else:
        pa3_s = [dict(r) for r in pa3 if str(r["source_id"]) in pure_same_sids]
        c3_s = [dict(r) for r in c3 if str(r["source_id"]) in pure_same_sids]
        pa3_c = [dict(r) for r in pa3 if str(r["source_id"]) in pure_chg_sids]
        c3_c = [dict(r) for r in c3 if str(r["source_id"]) in pure_chg_sids]
        out["pa3_granularity"] = "pure_problems_only_no_pa3_per_variant_outcomes"
        out["pa3_stop_line"] = (
            "PA-3 records carry no simple_per_variant_outcomes: exact per-variant CHANGED split is "
            "impossible without re-running post-tests (GPU). Reported whole-problem fallback only."
        )
        out["pa3_fallback"] = {
            "pure_same_problems": len(pure_same_sids),
            "pure_changed_problems": len(pure_chg_sids),
            "mixed_problems_excluded": len(mixed_sids),
            "levels": {
                "PA-3": {"SAME": _level(pa3_s, _gw_all), "CHANGED": _level(pa3_c, _gw_all)},
                "C3": {"SAME": _level(c3_s, _gw_all), "CHANGED": _level(c3_c, _gw_all)},
            },
            "diff": {
                "SAME": _diff(pa3_s, c3_s, _gw_all),
                "CHANGED": _diff(pa3_c, c3_c, _gw_all),
            },
        }
        pa3_changed_level = out["pa3_fallback"]["levels"]["PA-3"]["CHANGED"]["mean"]
        pa3_chg_diff = out["pa3_fallback"]["diff"]["CHANGED"]
        pa3_evidence = "pure_problems_only"

    floor_confirmed = pa3_changed_level is not None and float(pa3_changed_level) <= FLOOR_THRESHOLD
    chg_lo = pa3_chg_diff.get("ci_lo")
    headroom = chg_lo is not None and float(chg_lo) > 0.0
    if floor_confirmed:
        readout = "floor_effect_confirmed"
    elif headroom:
        readout = "headroom_exists"
    else:
        readout = "descriptive_other"

    out["readout"] = {
        "pa3_changed_level": pa3_changed_level,
        "pa3_evidence": pa3_evidence,
        "floor_threshold": FLOOR_THRESHOLD,
        "pa3_changed_level_le_threshold": bool(floor_confirmed),
        "pa3_minus_c3_changed_ci_lo_gt_0": bool(headroom),
        "readout": readout,
        "method_distance_axis": "diagnostic_only_no_new_variants" if floor_confirmed else "undetermined",
    }

    stored = ctx["t042_run_dir"] / "method_split_summary.json"
    if stored.is_file():
        try:
            import json

            prev = json.loads(stored.read_text(encoding="utf-8"))
            checks: dict[str, Any] = {}
            sc = prev.get("split_comparisons") or {}
            sw_prev = (((sc.get("SW_minus_C3") or {}).get("self_all_gw") or {}).get("CHANGED") or {})
            got = out["diffs_self_built"]["SW_minus_C3"]["CHANGED"]
            for k in ("diff", "ci_lo", "ci_hi"):
                if sw_prev.get(k) is not None and got.get(k) is not None:
                    checks[f"SW_minus_C3_CHANGED_{k}"] = round(abs(float(got[k]) - float(sw_prev[k])), 10)
            out["crosscheck_vs_t042_summary"] = {
                "stored_summary": file_inventory(stored),
                "abs_diffs": checks,
                "max_abs_diff": max(checks.values()) if checks else None,
            }
        except Exception as exc:  # noqa: BLE001
            out["crosscheck_vs_t042_summary"] = {"error": type(exc).__name__}

    return out
