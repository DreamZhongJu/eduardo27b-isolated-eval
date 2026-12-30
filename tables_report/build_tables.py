"""Rebuild J-002 Section 6 Tables 2-10 strictly from machine-local persisted records (item 22)."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from t093_error_explanation.constants import BASELINE_ARM
from t093_error_explanation.isolation import assert_not_test_set_path
from t093_error_explanation.selection import _pick_best_slot_complete, paired_bootstrap_ci_pp
from .qwen4_classify_hook import (
    BACKFIRE_REASONS,
    ERROR_CATEGORIES,
    normalize_backfire_reason,
    normalize_error_category,
)

LOW_N_TAG = "题少，只看方向"
GRADE_LABEL_ZH = {"C": "步骤变", "D": "换方法"}
DIFF_ZH = {"easy": "简单", "medium": "中等", "hard": "困难", "": "未标难度", "none": "未标难度", "unmeasured": "未标难度"}


def _note(n: int) -> str:
    return LOW_N_TAG if int(n) < 20 else ""


def _fmt_pct(v: Optional[float]) -> str:
    return "未齐" if v is None else f"{v * 100.0:.2f}%"


def _fmt_pp(v: Optional[float]) -> str:
    return "未齐" if v is None else f"{v:+.2f}"


def _read_json(path: Path) -> dict[str, Any]:
    assert_not_test_set_path(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    assert_not_test_set_path(path)
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _write_text_excl_0600(path: Path, text: str) -> None:
    p = Path(path)
    assert_not_test_set_path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def _write_json_excl_0600(path: Path, obj: Any) -> None:
    _write_text_excl_0600(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def _rebuild_arm_score_from_attempts(arm_rec: Mapping[str, Any], expected_attempts: int = 8) -> dict[str, Any]:
    if arm_rec.get("skipped_tech_fail") is True:
        return {
            "valid": False, "complete": False, "score": None, "correct": 0,
            "truncated": 0, "planned": int(expected_attempts), "missing": int(expected_attempts), "unknown": 0, "tech_fail": 1,
            "rebuilt_from_attempts": True, "contradiction": False,
        }
    if arm_rec.get("skipped_invalid_slot") is True:
        return {
            "valid": False, "complete": True, "score": 0.0, "correct": 0,
            "truncated": 0, "planned": 0, "missing": 0, "unknown": 0, "tech_fail": 0,
            "rebuilt_from_attempts": True, "contradiction": False,
        }
    atts = list(arm_rec.get("attempts") or ())
    if not atts:
        return {
            "valid": True, "complete": False, "score": None, "correct": 0,
            "truncated": 0, "planned": int(expected_attempts),
            "missing": int(expected_attempts), "unknown": 0, "tech_fail": 0,
            "rebuilt_from_attempts": False, "contradiction": False,
        }
    corr = wrong = unk = tf = miss = trunc = 0
    seen_att_idxs: set[int] = set()
    dup_att = False
    for a in atts:
        ai = a.get("attempt_idx")
        if isinstance(ai, int) and not isinstance(ai, bool):
            if ai in seen_att_idxs:
                dup_att = True
            seen_att_idxs.add(ai)
        if a.get("truncated"):
            trunc += 1
        st = str(a.get("status") or "").lower()
        if st == "ok" and a.get("is_correct") is True:
            corr += 1
        elif st == "ok" and a.get("is_correct") is False:
            wrong += 1
        elif st == "unknown":
            unk += 1
        elif st == "missing":
            miss += 1
        else:
            tf += 1
    miss += max(0, int(expected_attempts) - len(atts))
    exp_idx_set = set(range(int(expected_attempts)))
    bad_idx = (seen_att_idxs != exp_idx_set)
    complete = (not dup_att and not bad_idx and unk == 0 and tf == 0 and miss == 0 and corr + wrong == int(expected_attempts))
    score = (corr / int(expected_attempts)) if complete else None
    contradiction = dup_att
    if "score" in arm_rec:
        cs = arm_rec.get("score")
        if (cs is None) != (score is None):
            contradiction = True
        elif cs is not None and score is not None and abs(float(cs) - float(score)) > 1e-9:
            contradiction = True
    if "correct_count" in arm_rec and arm_rec.get("correct_count") is not None and int(arm_rec["correct_count"]) != corr:
        contradiction = True
    if "truncated_count" in arm_rec and arm_rec.get("truncated_count") is not None and int(arm_rec["truncated_count"]) != trunc:
        contradiction = True
    return {
        "valid": True, "complete": complete and not contradiction, "score": None if contradiction else score,
        "correct": corr, "truncated": trunc, "planned": int(expected_attempts),
        "missing": miss, "unknown": unk, "tech_fail": tf,
        "rebuilt_from_attempts": True, "contradiction": contradiction,
    }


def _wld(deltas_pp: Sequence[float]) -> tuple[int, int, int]:
    w = sum(1 for d in deltas_pp if d > 1e-12)
    l = sum(1 for d in deltas_pp if d < -1e-12)
    return w, len(deltas_pp) - w - l, l


def _build_table2_to_6(
    run_dir: Path,
    *,
    expected_slots: int = 8,
    expected_attempts: int = 8,
    bootstrap_samples: int = 10000,
    seed: int = 42,
    allowed_grade_labels: Any = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    summary = _read_json(run_dir / "summary.json")
    cross_eval = _read_json(run_dir / "cross_homework_eval.json")
    ref_rows = _read_jsonl(run_dir / "ref_solutions.jsonl") if (run_dir / "ref_solutions.jsonl").is_file() else []
    example_rows = _read_jsonl(run_dir / "example_attempts.jsonl")
    teacher_rows = _read_jsonl(run_dir / "teacher_candidates.jsonl")
    hw_rows = _read_jsonl(run_dir / "homework_eval.jsonl")

    recon_errors: list[str] = []

    def _index_unique(rows: Sequence[Mapping[str, Any]], name: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            sid = str(r.get("source_id") or "")
            if sid in out:
                recon_errors.append(f"duplicate_source_id_in_{name}")
            else:
                out[sid] = dict(r)
        return out

    ref_by_sid = _index_unique(ref_rows, "ref_solutions") if ref_rows else {}
    ex_by_sid = _index_unique(example_rows, "example_attempts")
    hw_by_sid = _index_unique(hw_rows, "homework_eval")

    t_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for r in teacher_rows:
        key = (str(r.get("source_id") or ""), int(r["slot_idx"]))
        if key in t_by_key:
            recon_errors.append("duplicate_slot_in_teacher_candidates")
        else:
            t_by_key[key] = dict(r)

    if ref_rows:
        for sid in hw_by_sid:
            rr = ref_by_sid.get(sid)
            if rr is None or rr.get("verified") is not True or not str(rr.get("ref_solution_visible") or "").strip():
                recon_errors.append("missing_or_unverified_ref_solution")
    else:
        recon_errors.append("missing_ref_solutions_file")

    if int(summary.get("problems_ref_failed_4x", 0) or 0) > 0:
        recon_errors.append("ref_failed_4x_nonzero")
    if any((r.get("selection") or {}).get("incomplete_or_failed") is True for r in example_rows):
        recon_errors.append("example_incomplete_problem")
    sft_p = run_dir / "sft_selected.jsonl"
    if sft_p.is_file() and isinstance(summary.get("sft_selected_count"), int) and not isinstance(summary.get("sft_selected_count"), bool):
        if len(_read_jsonl(sft_p)) != int(summary["sft_selected_count"]):
            recon_errors.append("sft_selected_count_mismatch")

    per_prob_eval = {str(p["source_id"]): p for p in (cross_eval.get("per_problem") or ())}
    slot_order = list(range(int(expected_slots)))

    prob_stats: list[dict[str, Any]] = []
    base_trunc_num = base_trunc_den = expl_trunc_num = expl_trunc_den = sel_trunc_num = sel_trunc_den = 0

    for sid, hrec in sorted(hw_by_sid.items()):
        det = hrec.get("detail") or {}
        hm = hrec.get("homework_meta") or {}
        hw1_id = str((hm.get("hw1") or {}).get("homework_id") or "")
        hw2_id = str((hm.get("hw2") or {}).get("homework_id") or "")
        if not hw1_id or not hw2_id:
            recon_errors.append("missing_homework_id_meta")
        elif hw1_id == hw2_id:
            recon_errors.append("duplicate_homework_id")
        hw1_d = det.get("hw1") or {}
        hw2_d = det.get("hw2") or {}
        if BASELINE_ARM not in hw1_d or BASELINE_ARM not in hw2_d:
            recon_errors.append("missing_baseline_arm")
            continue
        b1 = _rebuild_arm_score_from_attempts(hw1_d[BASELINE_ARM], expected_attempts)
        b2 = _rebuild_arm_score_from_attempts(hw2_d[BASELINE_ARM], expected_attempts)
        if b1["contradiction"] or b2["contradiction"]:
            recon_errors.append("baseline_cache_contradiction")
        if not b1["rebuilt_from_attempts"] or not b2["rebuilt_from_attempts"]:
            recon_errors.append("baseline_missing_attempts")
        base_trunc_num += b1["truncated"] + b2["truncated"]
        base_trunc_den += b1["planned"] + b2["planned"]

        s1: dict[int, Optional[float]] = {}
        s2: dict[int, Optional[float]] = {}
        t1_info: dict[int, dict[str, Any]] = {}
        t2_info: dict[int, dict[str, Any]] = {}
        s_avg: dict[int, Optional[float]] = {}
        all_slots_ok = b1["complete"] and b2["complete"]
        for si in slot_order:
            if str(si) not in hw1_d or str(si) not in hw2_d:
                recon_errors.append("missing_slot_in_homework_eval")
                all_slots_ok = False
                s1[si] = s2[si] = s_avg[si] = None
                continue
            r1 = _rebuild_arm_score_from_attempts(hw1_d[str(si)], expected_attempts)
            r2 = _rebuild_arm_score_from_attempts(hw2_d[str(si)], expected_attempts)
            tr_chk = t_by_key.get((sid, si))
            if tr_chk is not None:
                if tr_chk.get("technical_failure") is True:
                    recon_errors.append("teacher_slot_tech_fail_incomplete")
                if tr_chk.get("valid") is True and (not r1["valid"] or not r2["valid"]):
                    recon_errors.append("valid_teacher_skipped_in_hw_eval")
                if tr_chk.get("valid") is False and (r1["valid"] or r2["valid"] or not (tr_chk.get("reasons") or ())):
                    recon_errors.append("skipped_slot_contradicts_teacher")
            if r1["contradiction"] or r2["contradiction"]:
                recon_errors.append("slot_cache_contradiction")
            if not r1["rebuilt_from_attempts"] or not r2["rebuilt_from_attempts"]:
                recon_errors.append("slot_missing_attempts")
            t1_info[si], t2_info[si] = r1, r2
            expl_trunc_num += r1["truncated"] + r2["truncated"]
            expl_trunc_den += r1["planned"] + r2["planned"]
            s1[si], s2[si] = r1["score"], r2["score"]
            if r1["complete"] and r2["complete"] and r1["score"] is not None and r2["score"] is not None:
                s_avg[si] = (r1["score"] + r2["score"]) / 2.0
            else:
                s_avg[si] = None
                all_slots_ok = False

        ex_sel = (ex_by_sid.get(sid) or {}).get("selection") or {}
        ex_corr = int(ex_sel["correct_count"]) if "correct_count" in ex_sel else None
        ex_inc = bool(ex_sel.get("incomplete_or_failed", False))

        base_avg = ((b1["score"] + b2["score"]) / 2.0) if (b1["complete"] and b2["complete"]) else None
        slot_avg_vals = [s_avg[si] for si in slot_order if s_avg[si] is not None]
        mean8 = (sum(slot_avg_vals) / len(slot_avg_vals)) if (all_slots_ok and len(slot_avg_vals) == expected_slots) else None

        pick_hw1 = pick_hw2 = None
        cross_d_pp = h12 = h21 = None
        if all_slots_ok and b1["score"] is not None and b2["score"] is not None:
            p1 = _pick_best_slot_complete(s1, slot_order)
            p2 = _pick_best_slot_complete(s2, slot_order)
            pick_hw1, pick_hw2 = int(p1["picked_slot"]), int(p2["picked_slot"])
            d12_pp = (float(s2[pick_hw1]) - float(b2["score"])) * 100.0
            d21_pp = (float(s1[pick_hw2]) - float(b1["score"])) * 100.0
            cross_d_pp = 0.5 * (d12_pp + d21_pp)
            r_p1, r_p2 = t2_info[pick_hw1], t1_info[pick_hw2]
            sel_trunc_num += r_p1["truncated"] + r_p2["truncated"]
            sel_trunc_den += r_p1["planned"] + r_p2["planned"]
            hw2_m8 = sum(float(s2[si]) for si in slot_order) / expected_slots
            hw1_m8 = sum(float(s1[si]) for si in slot_order) / expected_slots
            h12 = (float(s2[pick_hw1]) - hw2_m8) * 100.0
            h21 = (float(s1[pick_hw2]) - hw1_m8) * 100.0
            pe = per_prob_eval.get(sid) or {}
            if "avg_delta_pp" in pe and pe["avg_delta_pp"] is not None and abs(float(pe["avg_delta_pp"]) - cross_d_pp) > 1e-6:
                recon_errors.append("cross_eval_cache_contradiction")

        spread_pp = (max(slot_avg_vals) - min(slot_avg_vals)) * 100.0 if (all_slots_ok and len(slot_avg_vals) == expected_slots) else None
        all_same = (len(set(round(v, 12) for v in slot_avg_vals)) == 1) if (all_slots_ok and len(slot_avg_vals) == expected_slots) else None
        all_same_kind = None
        if all_same:
            v0 = slot_avg_vals[0]
            all_same_kind = "all_correct" if abs(v0 - 1.0) < 1e-12 else ("all_wrong" if abs(v0) < 1e-12 else "all_mid")

        prob_stats.append({
            "source_id": sid, "example_correct": ex_corr, "example_incomplete": ex_inc,
            "base_hw1": b1["score"], "base_hw2": b2["score"], "base_avg": base_avg,
            "mean8_hw1": (sum(float(s1[si]) for si in slot_order) / expected_slots) if all_slots_ok else None,
            "mean8_hw2": (sum(float(s2[si]) for si in slot_order) / expected_slots) if all_slots_ok else None,
            "mean8_avg": mean8, "slot_hw1": s1, "slot_hw2": s2, "slot_avg": s_avg,
            "cross_expl_acc": (base_avg + cross_d_pp / 100.0) if (base_avg is not None and cross_d_pp is not None) else None,
            "cross_delta_pp": cross_d_pp,
            "delta8_pp": ((mean8 - base_avg) * 100.0) if (mean8 is not None and base_avg is not None) else None,
            "spread_pp": spread_pp, "all_same": all_same, "all_same_kind": all_same_kind,
            "hw1_to_hw2_vs_avg8_pp": h12, "hw2_to_hw1_vs_avg8_pp": h21,
            "hw_meta": hm, "all_slots_ok": all_slots_ok,
        })

    expected_eval_cnt = int(cross_eval.get("evaluated_problems", len(prob_stats)) or 0)
    if len(prob_stats) != expected_eval_cnt and bool(cross_eval.get("comparison_complete", False)):
        recon_errors.append("evaluated_problem_count_mismatch")
    if prob_stats and all(p["cross_delta_pp"] is not None for p in prob_stats) and summary.get("cross_delta_pp") is not None:
        reb_cd = sum(p["cross_delta_pp"] for p in prob_stats) / len(prob_stats)
        if abs(reb_cd - float(summary["cross_delta_pp"])) > 1e-6:
            recon_errors.append("summary_cross_delta_mismatch")

    comp_ok = (
        bool(cross_eval.get("comparison_complete", False))
        and len(recon_errors) == 0
        and len(prob_stats) > 0
        and all(p["cross_delta_pp"] is not None for p in prob_stats)
    )
    base_accs = [p["base_avg"] for p in prob_stats if p["base_avg"] is not None]
    avg8_accs = [p["mean8_avg"] for p in prob_stats if p["mean8_avg"] is not None]
    avg8_deltas = [p["delta8_pp"] for p in prob_stats if p["delta8_pp"] is not None]
    cross_accs = [p["cross_expl_acc"] for p in prob_stats if p["cross_expl_acc"] is not None]
    cross_deltas = [p["cross_delta_pp"] for p in prob_stats if p["cross_delta_pp"] is not None]
    base_trunc = (base_trunc_num / base_trunc_den) if base_trunc_den > 0 else None
    expl_trunc_all8 = (expl_trunc_num / expl_trunc_den) if expl_trunc_den > 0 else None
    expl_trunc_sel = (sel_trunc_num / sel_trunc_den) if sel_trunc_den > 0 else None
    ci_avg8 = paired_bootstrap_ci_pp(avg8_deltas, n_resamples=bootstrap_samples, seed=seed) if (comp_ok and avg8_deltas) else {"ci_low_pp": None, "ci_high_pp": None}
    ci_cross = paired_bootstrap_ci_pp(cross_deltas, n_resamples=bootstrap_samples, seed=seed) if (comp_ok and cross_deltas) else {"ci_low_pp": None, "ci_high_pp": None}

    t2 = {
        "comparison_complete": comp_ok,
        "reconciliation_errors": sorted(set(recon_errors)),
        "problems_total": int(summary.get("problems_total", len(prob_stats)) or len(prob_stats)),
        "problems_evaluated": len(cross_deltas) if comp_ok else int(cross_eval.get("evaluated_problems", 0) or 0),
        "problems_in_hw_file": len(prob_stats),
        "problems_example_all_correct": int(summary.get("problems_example_all_correct", 0) or 0),
        "problems_example_no_usable_wrong": int(summary.get("problems_example_no_usable_wrong", 0) or 0),
        "truncation_rate_all8": expl_trunc_all8,
        "truncation_rate_selected": expl_trunc_sel,
        "rebuilt_cross_delta_pp": (sum(cross_deltas) / len(cross_deltas)) if (comp_ok and cross_deltas) else None,
        "rows": [
            {"arm": "只看解答", "n": len(base_accs), "acc": (sum(base_accs) / len(base_accs)) if (comp_ok and base_accs) else None, "delta_pp": 0.0 if (comp_ok and base_accs) else None, "ci95_pp": None, "w_t_l": None, "truncation_rate": base_trunc, "note": _note(len(base_accs))},
            {"arm": "加讲解 8 份平均", "n": len(avg8_deltas), "acc": (sum(avg8_accs) / len(avg8_accs)) if (comp_ok and avg8_accs) else None, "delta_pp": (sum(avg8_deltas) / len(avg8_deltas)) if (comp_ok and avg8_deltas) else None, "ci95_pp": [ci_avg8["ci_low_pp"], ci_avg8["ci_high_pp"]] if comp_ok else None, "w_t_l": list(_wld(avg8_deltas)) if comp_ok else None, "truncation_rate": expl_trunc_all8, "note": _note(len(avg8_deltas))},
            {"arm": "挑最好一份后换作业验收", "n": len(cross_deltas), "acc": (sum(cross_accs) / len(cross_accs)) if (comp_ok and cross_accs) else None, "delta_pp": (sum(cross_deltas) / len(cross_deltas)) if (comp_ok and cross_deltas) else None, "ci95_pp": [ci_cross["ci_low_pp"], ci_cross["ci_high_pp"]] if comp_ok else None, "w_t_l": list(_wld(cross_deltas)) if comp_ok else None, "truncation_rate": expl_trunc_sel, "note": _note(len(cross_deltas))},
        ],
        "training_admission_basis": "bidirectional_equal_weight_cross_delta_pp",
    }
    if comp_ok and cross_deltas:
        s_cd = summary.get("cross_delta_pp")
        rebuilt_cd = sum(cross_deltas) / len(cross_deltas)
        if s_cd is None or abs(float(s_cd) - float(rebuilt_cd)) > 1e-6:
            recon_errors.append("summary_cross_delta_mismatch")
            comp_ok = False
            t2["comparison_complete"] = False
            t2["reconciliation_errors"] = recon_errors
            t2["rebuilt_cross_delta_pp"] = None
            for _row in t2["rows"]:
                _row["acc"] = None
                _row["delta_pp"] = None
                _row["ci95_pp"] = None
                _row["w_t_l"] = None
    _orig_buckets: dict[str, dict[str, list[tuple[float, float]]]] = {"老题": defaultdict(list), "新题": defaultdict(list)}
    for _p in prob_stats:
        for _hk in ("hw1", "hw2"):
            _meta = _p["hw_meta"].get(_hk) or {}
            _orig_s = str(_meta.get("origin") or "").strip().lower()
            _st_s = str(_meta.get("source_type") or "").strip().lower()
            _is_new = any(tok in _orig_s for tok in ("supplement", "generated", "skill")) or ("generated" in _st_s)
            _grp = "新题" if _is_new else "老题"
            _bv = _p["base_hw1"] if _hk == "hw1" else _p["base_hw2"]
            _ev = _p["mean8_hw1"] if _hk == "hw1" else _p["mean8_hw2"]
            if _bv is not None and _ev is not None:
                _orig_buckets[_grp][_p["source_id"]].append((_bv, _ev))
    _by_origin = []
    for _gn in ("老题", "新题"):
        _bs = _orig_buckets[_gn]
        _pb = [sum(x[0] for x in vs) / len(vs) for vs in _bs.values()]
        _pe = [sum(x[1] for x in vs) / len(vs) for vs in _bs.values()]
        _pd = [(e - b) * 100.0 for b, e in zip(_pb, _pe)]
        _by_origin.append({
            "origin_group": _gn,
            "n": len(_bs),
            "base_acc": (sum(_pb) / len(_pb)) if (comp_ok and _pb) else None,
            "expl_acc": (sum(_pe) / len(_pe)) if (comp_ok and _pe) else None,
            "delta_pp": (sum(_pd) / len(_pd)) if (comp_ok and _pd) else None,
            "note": _note(len(_bs)),
        })
    t2["by_hw_origin"] = _by_origin

    t3_rows = []
    for label, pred in [("0", lambda c: c == 0), ("1-4", lambda c: 1 <= c <= 4), ("5-11", lambda c: 5 <= c <= 11), ("12-15", lambda c: 12 <= c <= 15), ("16", lambda c: c == 16)]:
        if label == "16":
            cnt16 = sum(1 for r in example_rows if ((r.get("selection") or {}).get("all_correct") is True))
            t3_rows.append({"bin": "16（全对，不写讲解）", "n": cnt16, "base_acc": None, "expl_acc": None, "delta_pp": None, "note": _note(cnt16)})
            continue
        grp = [p for p in prob_stats if p["example_correct"] is not None and pred(p["example_correct"]) and not p["example_incomplete"]]
        gb = [p["base_avg"] for p in grp if p["base_avg"] is not None]
        ge = [p["mean8_avg"] for p in grp if p["mean8_avg"] is not None]
        gd = [p["delta8_pp"] for p in grp if p["delta8_pp"] is not None]
        t3_rows.append({"bin": label, "n": len(grp), "base_acc": (sum(gb) / len(gb)) if (comp_ok and gb) else None, "expl_acc": (sum(ge) / len(ge)) if (comp_ok and ge) else None, "delta_pp": (sum(gd) / len(gd)) if (comp_ok and gd) else None, "note": _note(len(grp))})
    t3 = {"rows": t3_rows, "example_incomplete_count": sum(1 for r in example_rows if ((r.get("selection") or {}).get("incomplete_or_failed") is True))}

    from t093_error_explanation.constants import parse_allowed_grade_labels
    eff_grades = parse_allowed_grade_labels(
        allowed_grade_labels if allowed_grade_labels is not None else summary.get("allowed_grade_labels")
    )
    grade_probs: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    cell_probs: dict[tuple[str, str], dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for p in prob_stats:
        for hw_key in ("hw1", "hw2"):
            meta = p["hw_meta"].get(hw_key) or {}
            gl = GRADE_LABEL_ZH.get(str(meta.get("grade_label") or "").upper(), "未标类型")
            df = DIFF_ZH.get(str(meta.get("difficulty") or "").lower(), "未标难度")
            bv = p["base_hw1"] if hw_key == "hw1" else p["base_hw2"]
            ev = p["mean8_hw1"] if hw_key == "hw1" else p["mean8_hw2"]
            if bv is not None and ev is not None:
                grade_probs[gl][p["source_id"]].append((bv, ev))
                cell_probs[(gl, df)][p["source_id"]].append((bv, ev))
    t4_grade_summary = []
    for code in ("C", "D"):
        gl_zh = GRADE_LABEL_ZH[code]
        if code not in eff_grades:
            t4_grade_summary.append({"grade_code": code, "grade_label": gl_zh, "difficulty": "全部", "n": 0, "base_acc": None, "expl_acc": None, "delta_pp": None, "note": "本轮未纳入（仅收 C）"})
            continue
        by_sid = grade_probs.get(gl_zh) or {}
        pb = [sum(x[0] for x in vs) / len(vs) for vs in by_sid.values()]
        pe = [sum(x[1] for x in vs) / len(vs) for vs in by_sid.values()]
        pd = [(e - b) * 100.0 for b, e in zip(pb, pe)]
        t4_grade_summary.append({"grade_code": code, "grade_label": gl_zh, "difficulty": "全部", "n": len(by_sid), "base_acc": (sum(pb) / len(pb)) if (comp_ok and pb) else None, "expl_acc": (sum(pe) / len(pe)) if (comp_ok and pe) else None, "delta_pp": (sum(pd) / len(pd)) if (comp_ok and pd) else None, "note": _note(len(by_sid))})
    t4_rows = []
    for (gl, df), by_sid in sorted(cell_probs.items()):
        pb = [sum(x[0] for x in vs) / len(vs) for vs in by_sid.values()]
        pe = [sum(x[1] for x in vs) / len(vs) for vs in by_sid.values()]
        pd = [(e - b) * 100.0 for b, e in zip(pb, pe)]
        t4_rows.append({"grade_label": gl, "difficulty": df, "n": len(by_sid), "base_acc": (sum(pb) / len(pb)) if (comp_ok and pb) else None, "expl_acc": (sum(pe) / len(pe)) if (comp_ok and pe) else None, "delta_pp": (sum(pd) / len(pd)) if (comp_ok and pd) else None, "note": _note(len(by_sid))})
    if "D" not in eff_grades:
        t4_rows.append({"grade_label": "换方法", "difficulty": "全部", "n": 0, "base_acc": None, "expl_acc": None, "delta_pp": None, "note": "本轮未纳入（仅收 C）"})

    spreads = [p["spread_pp"] for p in prob_stats if p["spread_pp"] is not None]
    same_flags = [p["all_same"] for p in prob_stats if p["all_same"] is not None]
    h12 = [p["hw1_to_hw2_vs_avg8_pp"] for p in prob_stats if p["hw1_to_hw2_vs_avg8_pp"] is not None]
    h21 = [p["hw2_to_hw1_vs_avg8_pp"] for p in prob_stats if p["hw2_to_hw1_vs_avg8_pp"] is not None]
    t5 = {
        "n": len(spreads), "mean_spread_pp": (sum(spreads) / len(spreads)) if (comp_ok and spreads) else None,
        "all_same_count": sum(1 for x in same_flags if x),
        "all_same_rate": (sum(1 for x in same_flags if x) / len(same_flags)) if (comp_ok and same_flags) else None,
        "all_same_all_correct": sum(1 for p in prob_stats if p["all_same_kind"] == "all_correct"),
        "all_same_all_wrong": sum(1 for p in prob_stats if p["all_same_kind"] == "all_wrong"),
        "all_same_all_mid": sum(1 for p in prob_stats if p["all_same_kind"] == "all_mid"),
        "pick_hw1_on_hw2_minus_avg8_pp": (sum(h12) / len(h12)) if (comp_ok and h12) else None,
        "pick_hw2_on_hw1_minus_avg8_pp": (sum(h21) / len(h21)) if (comp_ok and h21) else None,
        "note": _note(len(spreads)),
    }

    valid_lens: list[int] = []
    inv_blank = inv_long = inv_tags = inv_other = inv_tech = 0
    for tr in teacher_rows:
        if tr.get("valid") is True:
            valid_lens.append(int(tr.get("explanation_tokens") or 0))
        else:
            rs = [str(x).lower() for x in (tr.get("reasons") or ())]
            if any("tech" in r for r in rs):
                inv_tech += 1
            elif any("empty" in r or "blank" in r for r in rs):
                inv_blank += 1
            elif any(r in ("explanation_too_long", "too_long", "over_length", "exceeds_token_cap") or "too_long" in r for r in rs):
                inv_long += 1
            elif any("thinking" in r or "unavailable" in r for r in rs):
                inv_other += 1
            elif any(k in r for r in rs for k in ("missing_diagnosis", "missing_explanation", "missing_tag", "bad_tag", "tag_count", "duplicate_", "unclosed", "unterminated", "malformed", "format")):
                inv_tags += 1
            else:
                inv_other += 1
    vs = sorted(valid_lens)
    c1, c2 = (vs[len(vs) // 3], vs[(2 * len(vs)) // 3]) if len(vs) >= 3 else ((vs[len(vs) // 2], vs[len(vs) // 2]) if vs else (0, 0))
    tertile_probs: dict[str, dict[str, list[float]]] = {"短": defaultdict(list), "中": defaultdict(list), "长": defaultdict(list)}
    for p in prob_stats:
        if p["base_avg"] is None:
            continue
        for si in slot_order:
            tr = t_by_key.get((p["source_id"], si))
            sv = p["slot_avg"].get(si)
            if not tr or tr.get("valid") is not True or sv is None:
                continue
            tok = int(tr.get("explanation_tokens") or 0)
            gn = "短" if tok <= c1 else ("中" if tok <= c2 else "长")
            tertile_probs[gn][p["source_id"]].append((sv - p["base_avg"]) * 100.0)
    t6_rows = []
    for gn, rng_s in [("短", f"<= {c1}"), ("中", f"{c1+1}–{c2}"), ("长", f"> {c2}")]:
        by_s = tertile_probs[gn]
        pd = [sum(xs) / len(xs) for xs in by_s.values()]
        t6_rows.append({"group": gn, "token_range": rng_s, "n_problems": len(by_s), "n_slots": sum(len(xs) for xs in by_s.values()), "delta_pp": (sum(pd) / len(pd)) if (comp_ok and pd) else None, "note": _note(len(by_s))})
    t6 = {"tertiles": t6_rows, "invalid_counts": {"空白": inv_blank, "超长": inv_long, "标签不齐": inv_tags, "技术失败": inv_tech, "其他无效": inv_other, "有效总数": len(valid_lens)}}
    return {"table2": t2, "table3": t3, "table4": {"grade_summary": t4_grade_summary, "rows": t4_rows, "allowed_grade_labels": sorted(eff_grades)}, "table5": t5, "table6": t6}, prob_stats, t_by_key


def build_table7_8(
    prob_stats: Sequence[Mapping[str, Any]],
    *,
    qwen4_table7_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    qwen4_table8_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    comparison_complete: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    delta_by_sid = {str(p["source_id"]): p["cross_delta_pp"] for p in prob_stats if p["cross_delta_pp"] is not None}
    if qwen4_table7_rows is None:
        t7: dict[str, Any] = {"status": "PENDING_QWEN4_LOCAL_CLASSIFICATION", "rows": []}
    else:
        by_cat: dict[str, dict[str, list[tuple[bool, float]]]] = defaultdict(lambda: defaultdict(list))
        t7_unclassified = 0
        for r in qwen4_table7_rows:
            sid = str(r.get("source_id") or "")
            if sid not in delta_by_sid:
                continue
            if (
                r.get("parse_ok") is False
                or r.get("error_category") is None
                or not isinstance(r.get("error_category"), str)
                or not str(r.get("error_category") or "").strip()
                or not isinstance(r.get("addressed_error"), bool)
            ):
                t7_unclassified += 1
                continue
            by_cat[normalize_error_category(r.get("error_category"))][sid].append((r["addressed_error"], float(delta_by_sid[sid])))
        t7_rows = []
        for cat in ERROR_CATEGORIES:
            b = by_cat.get(cat, {})
            if not b:
                t7_rows.append({"category": cat, "n": 0, "addressed_rate": None, "delta_pp": None, "note": _note(0)})
                continue
            ap_list = [sum(1 for a, _ in vs if a) / len(vs) for vs in b.values()]
            dp_list = [vs[0][1] for vs in b.values()]
            addr_dp = [vs[0][1] for vs in b.values() if (sum(1 for a, _ in vs if a) / len(vs)) >= 0.5]
            naddr_dp = [vs[0][1] for vs in b.values() if (sum(1 for a, _ in vs if a) / len(vs)) < 0.5]
            t7_rows.append({
                "category": cat, "n": len(b),
                "addressed_rate": sum(ap_list) / len(ap_list),
                "delta_pp": (sum(dp_list) / len(dp_list)) if comparison_complete else None,
                "addressed_n": len(addr_dp),
                "addressed_delta_pp": (sum(addr_dp) / len(addr_dp)) if (comparison_complete and addr_dp) else None,
                "not_addressed_n": len(naddr_dp),
                "not_addressed_delta_pp": (sum(naddr_dp) / len(naddr_dp)) if (comparison_complete and naddr_dp) else None,
                "note": _note(len(b)),
            })
        t7 = {"status": "OK" if t7_unclassified == 0 else "PARTIAL_CLASSIFIED", "unclassified": t7_unclassified, "rows": t7_rows}
    worst20 = sorted(delta_by_sid.items(), key=lambda kv: (kv[1], kv[0]))[:20]
    worst20_ids = {sid for sid, _ in worst20}
    if qwen4_table8_rows is None:
        t8: dict[str, Any] = {"status": "PENDING_QWEN4_LOCAL_CLASSIFICATION", "n": len(worst20), "counts": {}}
    else:
        cnt: Counter[str] = Counter()
        seen: set[str] = set()
        for r in qwen4_table8_rows:
            sid = str(r.get("source_id") or "")
            if sid not in worst20_ids or sid in seen:
                continue
            if r.get("parse_ok") is False or not isinstance(r.get("reason"), str) or not str(r.get("reason") or "").strip():
                continue
            seen.add(sid)
            cnt[normalize_backfire_reason(r.get("reason"))] += 1
        t8_complete = (len(seen) == len(worst20))
        t8 = {
            "status": "OK" if t8_complete else "PARTIAL_CLASSIFIED",
            "n": len(worst20),
            "classified": len(seen),
            "unclassified": len(worst20) - len(seen),
            "counts": {k: int(cnt.get(k, 0)) for k in BACKFIRE_REASONS},
            "note": _note(len(worst20)) if t8_complete else f"未分齐（已分类 {len(seen)}/{len(worst20)}）",
        }
    return t7, t8


def build_table9(dev_stage_summaries: Sequence[tuple[str, Optional[Mapping[str, Any]]]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    prev_acc: Optional[float] = None
    for label, d in dev_stage_summaries:
        if d is None:
            rows.append({"row": label, "n": 0, "acc": None, "delta_vs_base_pp": None, "delta_vs_prev_pp": None, "w_t_l": None, "mean_len_tokens": None, "invalid_rate": None, "note": "待补齐"})
            prev_acc = None
            continue
        comp = bool(d.get("comparison_complete", False))
        acc = d.get("dev_mean_acc") if comp else None
        vs_base = d.get("delta_vs_standard_pp") if comp else None
        vs_prev = ((acc - prev_acc) * 100.0) if (acc is not None and prev_acc is not None) else None
        n = int(d.get("expected_problems", d.get("total_problems", 0)) or 0)
        rows.append({"row": label, "n": n, "acc": acc, "delta_vs_base_pp": vs_base, "delta_vs_prev_pp": vs_prev, "w_t_l": d.get("w_t_l"), "mean_len_tokens": d.get("mean_explanation_tokens"), "invalid_rate": d.get("fallback_invalid_slot_rate"), "note": _note(n) if comp else "未齐不出全体效果"})
        prev_acc = acc
    return {"rows": rows}


def build_table10_gate(
    step3_summary: Mapping[str, Any],
    table2: Mapping[str, Any],
    ablation_results: Optional[Mapping[str, Mapping[str, Any]]] = None,
    outcome_check: Optional[Mapping[str, Any]] = None,
    final_run_verdict: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    s_mode = str(step3_summary.get("mode") or "").strip().lower()
    s_status = str(step3_summary.get("status") or "").upper()
    if s_mode == "smoke" or s_status.startswith("SMOKE"):
        return {"enabled": False, "reason": "STOPPED_SMOKE_RUN", "rows": []}
    if step3_summary.get("rc") is not None and step3_summary.get("rc") != 0:
        return {"enabled": False, "reason": "STOPPED_NONZERO_RC", "rows": []}
    if int(step3_summary.get("problems_ref_failed_4x", 0) or 0) > 0:
        return {"enabled": False, "reason": "STOPPED_REF_FAILED_4X", "rows": []}
    if outcome_check is not None:
        if outcome_check.get("rc") != 0 or int(outcome_check.get("problems_ref_failed_4x", 0) or 0) > 0:
            return {"enabled": False, "reason": "STOPPED_OUTCOME_CHECK_INVALID", "rows": []}
        if outcome_check.get("effect_valid") is not True or outcome_check.get("formal_admission_ok") is not True:
            return {"enabled": False, "reason": "STOPPED_OUTCOME_CHECK_NOT_ADMITTED", "rows": []}
    if final_run_verdict is not None:
        if (
            final_run_verdict.get("launcher_rc") != 0
            or final_run_verdict.get("gpu_release_ok") is not True
            or final_run_verdict.get("on_time_release") is not True
            or int(final_run_verdict.get("residual_pid", 0) or 0) != 0
        ):
            return {"enabled": False, "reason": "STOPPED_FINAL_RUN_VERDICT_INVALID", "rows": []}
    if step3_summary.get("proceed_to_step4") is not True:
        return {"enabled": False, "reason": "STOPPED_NOT_ADMITTED", "rows": []}
    if table2.get("comparison_complete") is not True:
        return {"enabled": False, "reason": "STOPPED_INCOMPLETE_OR_CONTRADICTORY", "rows": []}
    cd = table2.get("rebuilt_cross_delta_pp")
    if cd is None or float(cd) <= 0.0:
        return {"enabled": False, "reason": "STOPPED_CROSS_DELTA_NOT_POSITIVE", "rows": []}
    ref_avg8 = next((r.get("acc") for r in (table2.get("rows") or ()) if r.get("arm") == "加讲解 8 份平均"), None)
    specs = [
        ("bare_homework", "什么都不看，直接做作业", "完整解答本身值多少分"),
        ("blind_explanation", "完整解答 + 看不到学生错误的老师写的讲解", "“看错误”到底有没有用，最要紧"),
        ("wrong_problem_explanation", "完整解答 + 给别的题错误写的讲解", "是不是字多就能涨"),
        ("explanation_only", "只有讲解，没有完整解答", "讲解能不能单独顶用"),
    ]
    rows = []
    for key, label, purpose in specs:
        ar = (ablation_results or {}).get(key)
        if not ar:
            rows.append({"row": label, "purpose": purpose, "n": 0, "acc": None, "vs_table2_avg8_pp": None, "note": "待空卡补跑"})
            continue
        acc = ar.get("mean_acc") if ar.get("comparison_complete") is True else None
        n = int(ar.get("n", 0) or 0)
        rows.append({"row": label, "purpose": purpose, "n": n, "acc": acc, "vs_table2_avg8_pp": ((acc - ref_avg8) * 100.0) if (acc is not None and ref_avg8 is not None) else None, "note": _note(n)})
    return {"enabled": True, "reason": "CROSS_DELTA_POSITIVE", "rows": rows}


def render_markdown_tables(bundle: Mapping[str, Any]) -> str:
    lines: list[str] = []
    t2 = bundle["table2"]
    lines.extend([
        "## 表 2　主结果", "",
        f"总题数：{t2['problems_total']}（完整评估：{t2['problems_evaluated']}，例题全对未写讲解：{t2['problems_example_all_correct']}，无可用错题：{t2['problems_example_no_usable_wrong']}，比较完整：{'是' if t2['comparison_complete'] else '否'}）", "",
        "| 做法 | 题数 | 正确率 | 比只看解答高多少(百分点) | 95%区间 | 涨／平／跌题数 | 截断率 | 备注 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in t2["rows"]:
        ci = "—" if (not r["ci95_pp"] or r["ci95_pp"][0] is None or r["ci95_pp"][1] is None) else f"[{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}]"
        wtl = "—" if not r["w_t_l"] else f"{r['w_t_l'][0]}/{r['w_t_l'][1]}/{r['w_t_l'][2]}"
        lines.append(f"| {r['arm']} | {r['n']} | {_fmt_pct(r['acc'])} | {_fmt_pp(r['delta_pp'])} | {ci} | {wtl} | {_fmt_pct(r['truncation_rate'])} | {r['note']} |")
    if bundle["table2"].get("by_hw_origin"):
        lines.extend(["", "按验收作业来源（老题/新题，开训仍只看双向换题总差）：", "", "| 来源 | 例题数 | 只看解答 | 解答加讲解 | 差(百分点) | 备注 |", "|---|---:|---:|---:|---:|---|"])
        for _r in bundle["table2"]["by_hw_origin"]:
            lines.append(f"| {_r['origin_group']} | {_r['n']} | {_fmt_pct(_r['base_acc'])} | {_fmt_pct(_r['expl_acc'])} | {_fmt_pp(_r['delta_pp'])} | {_r['note']} |")
    lines.extend(["", "## 表 3　对谁有用（按例题 16 次答对几次）", "", "| 例题答对次数 | 题数 | 只看解答正确率 | 加讲解 8 份平均正确率 | 差(百分点) | 备注 |", "|---|---:|---:|---:|---:|---|"])
    for r in bundle["table3"]["rows"]:
        lines.append(f"| {r['bin']} | {r['n']} | {_fmt_pct(r['base_acc'])} | {_fmt_pct(r['expl_acc'])} | {_fmt_pp(r['delta_pp'])} | {r['note']} |")
    lines.extend(["", "## 表 4　对哪种作业有用（按题等权）", "", "| 作业变化 | 难度 | 题数 | 只看解答正确率 | 加讲解 8 份平均正确率 | 差(百分点) | 备注 |", "|---|---|---:|---:|---:|---:|---|"])
    for r in (bundle["table4"].get("grade_summary") or ()):
        lines.append(f"| {r['grade_label']}（{r['grade_code']}） | {r['difficulty']} | {r['n']} | {_fmt_pct(r['base_acc'])} | {_fmt_pct(r['expl_acc'])} | {_fmt_pp(r['delta_pp'])} | {r['note']} |")
    for r in bundle["table4"]["rows"]:
        lines.append(f"| {r['grade_label']} | {r['difficulty']} | {r['n']} | {_fmt_pct(r['base_acc'])} | {_fmt_pct(r['expl_acc'])} | {_fmt_pp(r['delta_pp'])} | {r['note']} |")
    t5 = bundle["table5"]
    lines.extend(["", "## 表 5　讲解之间差多大", "", "| 题数 | 最高减最低均值(百分点) | 8 份全同分题数 | 全同分占比 | 其中全对 | 其中全错 | 其中全中间分 | 作业一挑→作业二比均值(百分点) | 作业二挑→作业一比均值(百分点) | 备注 |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
                  f"| {t5['n']} | {_fmt_pp(t5['mean_spread_pp'])} | {t5['all_same_count']} | {_fmt_pct(t5['all_same_rate'])} | {t5['all_same_all_correct']} | {t5['all_same_all_wrong']} | {t5['all_same_all_mid']} | {_fmt_pp(t5['pick_hw1_on_hw2_minus_avg8_pp'])} | {_fmt_pp(t5['pick_hw2_on_hw1_minus_avg8_pp'])} | {t5['note']} |"])
    t6 = bundle["table6"]
    lines.extend(["", "## 表 6　讲解长什么样", "", "| 长度分组 | Token 区间 | 题数 | 讲解份数 | 差(百分点) | 备注 |", "|---|---|---:|---:|---:|---|"])
    for r in t6["tertiles"]:
        lines.append(f"| {r['group']} | {r['token_range']} | {r['n_problems']} | {r['n_slots']} | {_fmt_pp(r['delta_pp'])} | {r['note']} |")
    ic = t6["invalid_counts"]
    lines.extend(["", f"格式统计：有效 {ic['有效总数']} 份；空白 {ic['空白']}、超长 {ic['超长']}、标签不齐 {ic['标签不齐']}、技术失败 {ic['技术失败']}、其他无效 {ic['其他无效']}。"])
    t7 = bundle["table7"]
    lines.extend(["", "## 表 7　讲对了错点没有", ""])
    if t7["status"] == "PENDING_QWEN4_LOCAL_CLASSIFICATION":
        lines.append("状态：待本地裁判模型机内分类后生成。")
    else:
        if t7.get("unclassified", 0):
            lines.append(f"未分类（无候选／请求失败／解析失败，不计入其他或未讲到）：{t7['unclassified']}。")
        lines.extend(["| 错误类型 | 题数 | 讲到错点比例 | 总体差(百分点) | 讲到题数 | 讲到差(百分点) | 未讲到题数 | 未讲到差(百分点) | 备注 |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
        for r in t7["rows"]:
            lines.append(f"| {r['category']} | {r['n']} | {_fmt_pct(r['addressed_rate'])} | {_fmt_pp(r['delta_pp'])} | {r.get('addressed_n', 0)} | {_fmt_pp(r.get('addressed_delta_pp'))} | {r.get('not_addressed_n', 0)} | {_fmt_pp(r.get('not_addressed_delta_pp'))} | {r['note']} |")
    t8 = bundle["table8"]
    lines.extend(["", "## 表 8　帮倒忙的题（差最低的 20 题，仅报计数）", ""])
    if t8["status"] == "PENDING_QWEN4_LOCAL_CLASSIFICATION":
        lines.append(f"状态：待本地裁判模型机内分类后生成（待分题数：{t8['n']}）。")
    else:
        lines.append(f"已分类：{t8['classified']} / {t8['n']}（未分类：{t8['unclassified']}，不计为零）。")
        lines.extend(["| 原因 | 计数 |", "|---|---:|"])
        for k, v in t8["counts"].items():
            lines.append(f"| {k} | {v} |")
    if "table9" in bundle:
        lines.extend(["", "## 表 9　训练有没有用（开发集）", "", "| 行 | 题数 | 正确率 | 比只看解答高多少(百分点) | 比上一行高多少(百分点) | 涨／平／跌题数 | 讲解长度(token) | 格式无效率 | 备注 |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
        for r in bundle["table9"]["rows"]:
            wtl = "—" if not r["w_t_l"] else f"{r['w_t_l'][0]}/{r['w_t_l'][1]}/{r['w_t_l'][2]}"
            ml = "—" if r["mean_len_tokens"] is None else f"{r['mean_len_tokens']:.1f}"
            lines.append(f"| {r['row']} | {r['n']} | {_fmt_pct(r['acc'])} | {_fmt_pp(r['delta_vs_base_pp'])} | {_fmt_pp(r['delta_vs_prev_pp'])} | {wtl} | {ml} | {_fmt_pct(r['invalid_rate'])} | {r['note']} |")
    if "table10" in bundle:
        t10 = bundle["table10"]
        lines.extend(["", "## 表 10　对照实验（仅在首个换题差 > 0 时运行）", ""])
        if not t10["enabled"]:
            lines.append(f"未运行：{t10['reason']}，按规则停止。")
        else:
            lines.extend(["| 行 | 回答什么 | 题数 | 正确率 | 比表 2 的 8 份平均差(百分点) | 备注 |", "|---|---|---:|---:|---:|---|"])
            for r in t10["rows"]:
                lines.append(f"| {r['row']} | {r['purpose']} | {r['n']} | {_fmt_pct(r['acc'])} | {_fmt_pp(r['vs_table2_avg8_pp'])} | {r['note']} |")
    return "\n".join(lines) + "\n"


def build_all_tables(
    run_dir: Path,
    *,
    qwen4_table7_jsonl: Optional[Path] = None,
    qwen4_table8_jsonl: Optional[Path] = None,
    dev_table9_jsons: Optional[Sequence[tuple[str, Optional[Path]]]] = None,
    ablation_json: Optional[Path] = None,
    bootstrap_samples: int = 10000,
    seed: int = 42,
    allowed_grade_labels: Any = None,
) -> tuple[dict[str, Any], str]:
    summary = _read_json(run_dir / "summary.json")
    tables, prob_stats, _ = _build_table2_to_6(run_dir, bootstrap_samples=bootstrap_samples, seed=seed, allowed_grade_labels=allowed_grade_labels)
    t7_raw = _read_jsonl(qwen4_table7_jsonl) if qwen4_table7_jsonl else None
    t8_raw = _read_jsonl(qwen4_table8_jsonl) if qwen4_table8_jsonl else None
    t7, t8 = build_table7_8(prob_stats, qwen4_table7_rows=t7_raw, qwen4_table8_rows=t8_raw, comparison_complete=bool(tables["table2"]["comparison_complete"]))
    bundle: dict[str, Any] = {**tables, "table7": t7, "table8": t8}
    if dev_table9_jsons is not None:
        loaded = [(lbl, (_read_json(p) if p is not None else None)) for lbl, p in dev_table9_jsons]
        bundle["table9"] = build_table9(loaded)
    else:
        bundle["table9"] = build_table9([("只看解答", None), ("没训练的老师", None), ("微调后的老师", None), ("GRPO 后的老师", None)])
    oc_obj = None
    for cand_oc in (run_dir / "outcome_check.json", run_dir.parent / "outcome_check" / "outcome_check.json"):
        if cand_oc.is_file():
            oc_obj = _read_json(cand_oc)
            break
    fv_obj = None
    for cand_v in (run_dir / "final_run_verdict.json", run_dir.parent / "final_run_verdict.json"):
        if cand_v.is_file():
            fv_obj = _read_json(cand_v)
            break
    bundle["table10"] = build_table10_gate(summary, tables["table2"], _read_json(ablation_json) if ablation_json else None, outcome_check=oc_obj, final_run_verdict=fv_obj)
    _fv_ok = True if fv_obj is None else (fv_obj.get("launcher_rc") == 0 and fv_obj.get("gpu_release_ok") is True and fv_obj.get("on_time_release") is True and int(fv_obj.get("residual_pid", 0) or 0) == 0)
    bundle["table2"]["release_verdict_ok"] = _fv_ok
    bundle["table2"]["headline_valid"] = bool(bundle["table2"]["comparison_complete"] and _fv_ok)
    return bundle, render_markdown_tables(bundle)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build J-002 Section 6 Tables 2-10 from machine-local records")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--qwen4-table7-jsonl", type=Path, default=None)
    ap.add_argument("--qwen4-table8-jsonl", type=Path, default=None)
    ap.add_argument("--dev-base-json", type=Path, default=None)
    ap.add_argument("--dev-untrained-json", type=Path, default=None)
    ap.add_argument("--dev-sft-json", type=Path, default=None)
    ap.add_argument("--dev-grpo-json", type=Path, default=None)
    ap.add_argument("--ablation-json", type=Path, default=None)
    ap.add_argument("--bootstrap-samples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    t9_arg = [
        ("只看解答", args.dev_base_json),
        ("没训练的老师", args.dev_untrained_json),
        ("微调后的老师", args.dev_sft_json),
        ("GRPO 后的老师", args.dev_grpo_json),
    ]
    bundle, md = build_all_tables(args.run_dir, qwen4_table7_jsonl=args.qwen4_table7_jsonl, qwen4_table8_jsonl=args.qwen4_table8_jsonl, dev_table9_jsons=t9_arg, ablation_json=args.ablation_json, bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    _write_json_excl_0600(args.out_json, bundle)
    _write_text_excl_0600(args.out_md, md)
    print(f"status: TABLES_BUILT_OK\nrc: 0\ncomparison_complete: {bundle['table2']['comparison_complete']}\ntable10_enabled: {bundle['table10']['enabled']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
