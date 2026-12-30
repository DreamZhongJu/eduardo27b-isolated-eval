"""Comprehensive synthetic tests for j013_near_analysis v5 (Inbox item 5 + audit lines 40-68)."""
from __future__ import annotations

import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from j013_near_analysis.analyzer import (
    IsolationViolationError,
    _classify_leak_one_pair,
    analyze_j013_group,
    analyze_j013_suite,
    paired_bootstrap_ci_pp,
)
from j013_near_analysis.cli import main as cli_main


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _mk_ex16(
    n_correct: int,
    *,
    unknown_idx: Optional[int] = None,
    resp_prefix: str = "step",
    empty_resp: bool = False,
    omit_sel_order: bool = False,
    sel_order_override: Optional[List[int]] = None,
) -> Dict[str, Any]:
    atts = []
    sel_idxs: List[int] = []
    for i in range(16):
        if unknown_idx is not None and i == unknown_idx:
            row: Dict[str, Any] = {
                "attempt_idx": i, "choice_index": i, "status": "unknown",
                "is_correct": None, "reason": "judge_returned_null",
                "truncated": False, "extracted_answer": "",
                "response_text": "" if empty_resp else f"{resp_prefix}_{i}",
                "selected": False,
            }
        else:
            ic = i < n_correct
            is_sel = (not ic) and (len(sel_idxs) < 3)
            if is_sel:
                sel_idxs.append(i)
            row = {
                "attempt_idx": i, "choice_index": i, "status": "ok",
                "is_correct": ic, "reason": "rule_match" if ic else "rule_mismatch",
                "truncated": False, "extracted_answer": "1" if ic else "999",
                "response_text": "" if empty_resp else f"{resp_prefix}_{i}",
                "selected": is_sel,
            }
        atts.append(row)
    final_order = sel_order_override if sel_order_override is not None else sel_idxs
    if sel_order_override is not None:
        ss = set(final_order)
        for a in atts:
            a["selected"] = a["attempt_idx"] in ss
    sel_meta: Dict[str, Any] = {
        "all_correct": (n_correct == 16 and unknown_idx is None),
        "correct_count": n_correct,
    }
    if not omit_sel_order:
        sel_meta["selected_indices"] = final_order
    return {"selection": sel_meta, "attempts": atts}


def _mk_hw_atts(
    sid: str, hid: str, arm: str,
    flags: List[Tuple[str, Optional[bool], str, bool]],
    *, scramble: bool = False,
) -> List[Dict[str, Any]]:
    rows = []
    for ci, (st, ic, rsn, trunc) in enumerate(flags):
        rows.append({
            "source_id": sid, "homework_id": hid, "arm": arm,
            "attempt_idx": ci, "choice_index": ci, "status": st,
            "is_correct": ic, "reason": rsn, "truncated": trunc,
        })
    return list(reversed(rows)) if scramble else rows


def _mk_old_hw_problem(
    sid: str, hid: str, *,
    base_corr_flags: List[bool],
    slot_corr_matrix: List[List[bool]],
    valid_mask: List[bool],
    ex_corr_n: int,
    ex_unknown_idx: Optional[int] = None,
    all16: bool = False,
    ex_prob: str = "Solve linear equation alpha x plus beta equals gamma uniquely.",
    ref_sol: str = "Isolate x carefully by subtracting beta and dividing by alpha.",
    hw_prob: str = "A rectangular garden has perimeter forty eight and width nine.",
    hw_ans: str = "15",
    hw_sol: str = "Half the perimeter is twenty four, subtract width nine to get fifteen.",
    ex_ans: str = "7",
    expl_texts: Optional[List[str]] = None,
    diag_texts: Optional[List[str]] = None,
    scramble_ci: bool = False,
    slot_null_pos: Optional[Tuple[int, int]] = None,
    trunc_base_idx: Optional[int] = None,
    empty_ex_resp: bool = False,
    omit_sel_order: bool = False,
    sel_order_override: Optional[List[int]] = None,
    empty_valid_tc: bool = False,
    drop_arm_rows: Optional[int] = None,
) -> Dict[str, Any]:
    ex_obj = _mk_ex16(
        16 if all16 else ex_corr_n,
        unknown_idx=ex_unknown_idx,
        empty_resp=empty_ex_resp,
        omit_sel_order=omit_sel_order,
        sel_order_override=sel_order_override,
    )
    ex_obj["source_id"] = sid
    ref_obj = {
        "source_id": sid, "example_problem": ex_prob, "verified": True,
        "source": "t042_verified_refs", "ref_solution_visible": ref_sol,
    }
    b_flags: List[Tuple[str, Optional[bool], str, bool]] = [
        ("ok", c, "r", trunc_base_idx == i) for i, c in enumerate(base_corr_flags)
    ]
    ha = _mk_hw_atts(sid, hid, "standard_solution", b_flags, scramble=scramble_ci)
    base_acc = sum(1 for c in base_corr_flags if c) / 8.0

    tcs: List[Dict[str, Any]] = []
    slot_scores: List[Optional[float]] = []
    slot_modes: List[str] = []
    e_null_sum = e_att_sum = 0
    d_lows: List[float] = []
    d_highs: List[float] = []
    trunc_sum = sum(1 for x in b_flags if x[3])
    plan_sum = 8

    for k in range(8):
        is_v = (not all16) and bool(valid_mask[k])
        if is_v:
            dt = "" if (empty_valid_tc and k == 0) else (diag_texts[k] if diag_texts else f"Unique diag note {sid} slot {k}.")
            et = "" if (empty_valid_tc and k == 0) else (expl_texts[k] if expl_texts else f"Review algebra concept carefully slot {k}.")
        else:
            dt, et = "", ""
        if not all16:
            tcs.append({
                "source_id": sid, "slot_idx": k, "choice_index": k,
                "valid": is_v, "technical_failure": False,
                "diagnosis": dt, "explanation": et,
                "reasons": [] if is_v else ["explanation_too_long"],
                "raw_content": "" if is_v else f"invalid_raw_{sid}_{k}",
            })
        if all16:
            slot_scores.append(base_acc)
            slot_modes.append("all16_baseline")
            d_lows.append(0.0); d_highs.append(0.0)
        elif not is_v:
            slot_scores.append(base_acc)
            slot_modes.append("invalid_baseline_fallback")
            d_lows.append(0.0); d_highs.append(0.0)
        else:
            s_flags: List[Tuple[str, Optional[bool], str, bool]] = []
            for i, c in enumerate(slot_corr_matrix[k]):
                if slot_null_pos is not None and slot_null_pos == (k, i):
                    s_flags.append(("unknown", None, "judge_returned_null", False))
                else:
                    s_flags.append(("ok", c, "r", i == 0 and k == 1))
            if drop_arm_rows is None or k != drop_arm_rows:
                ha.extend(_mk_hw_atts(sid, hid, f"slot_{k}", s_flags, scramble=scramble_ci))
            s_ok = [x[1] for x in s_flags if x[0] == "ok" and isinstance(x[1], bool)]
            s_null = sum(1 for x in s_flags if x[0] == "unknown")
            e_null_sum += s_null; e_att_sum += 8
            trunc_sum += sum(1 for x in s_flags if x[3]); plan_sum += 8
            sc = sum(1 for v in s_ok if v) / len(s_ok)
            s_lo = sum(1 for v in s_ok if v) / 8.0
            s_hi = (sum(1 for v in s_ok if v) + s_null) / 8.0
            slot_scores.append(sc); slot_modes.append("valid_evaluated")
            d_lows.append(s_lo - base_acc); d_highs.append(s_hi - base_acc)

    mean8 = sum(float(x) for x in slot_scores) / 8.0
    he_row = {
        "source_id": sid, "homework_id": hid, "homework_problem": hw_prob, "homework_answer": hw_ans,
        "all_correct_16_fallback": all16, "complete": True,
        "base_acc": base_acc, "mean8_acc": mean8,
        "delta_low_pp": sum(d_lows) / 8.0 * 100.0,
        "delta_high_pp": sum(d_highs) / 8.0 * 100.0,
        "base_null_count": 0, "base_actual_attempts": 8,
        "expl_null_count": e_null_sum, "expl_actual_attempts": e_att_sum,
        "slot_scores": slot_scores, "slot_modes": slot_modes,
        "invalid_fallback_slots": sum(1 for m in slot_modes if m == "invalid_baseline_fallback"),
        "total_teacher_slots": 0 if all16 else 8,
        "truncated_attempts": trunc_sum, "planned_attempts": plan_sum,
    }
    manifest_row = {
        "source_id": sid, "variant_id": hid, "example": ex_prob,
        "example_solution": ref_sol, "example_answer": ex_ans,
        "homework": hw_prob, "homework_solution": hw_sol, "homework_answer": hw_ans,
    }
    return {"ref": ref_obj, "ex": ex_obj, "tc": tcs, "he": he_row, "ha": ha, "manifest": manifest_row}


def _dump_run(run_dir: Path, items: List[Dict[str, Any]], *, summary: Optional[Dict[str, Any]] = None) -> None:
    _write_jsonl(run_dir / "ref_solutions.jsonl", [x["ref"] for x in items])
    _write_jsonl(run_dir / "example_attempts.jsonl", [x["ex"] for x in items])
    _write_jsonl(run_dir / "teacher_candidates.jsonl", [c for x in items for c in x["tc"]])
    _write_jsonl(run_dir / "old_hw_eval.jsonl", [x["he"] for x in items])
    _write_jsonl(run_dir / "old_hw_attempts.jsonl", [a for x in items for a in x["ha"]])
    if summary is not None:
        _write_json(run_dir / "summary.json", summary)


def _mk_cross_attempts(corr_n: int, *, null_idx: Optional[int] = None, all_null: bool = False) -> List[Dict[str, Any]]:
    atts = []
    for i in range(8):
        if all_null or (null_idx is not None and i == null_idx):
            atts.append({"attempt_idx": i, "choice_index": i, "status": "unknown", "is_correct": None, "reason": "judge_returned_null", "truncated": False})
        else:
            atts.append({"attempt_idx": i, "choice_index": i, "status": "ok", "is_correct": (i < corr_n), "reason": "r", "truncated": False})
    return atts


class TestJ013NearAnalysisV5(unittest.TestCase):
    def test_item5_candidates_only_never_auto_confirmed_and_masking(self) -> None:
        ex_p = "Compute the perimeter of the given standard geometric polygon carefully and precisely."
        ex_s = "First apply the standard polygon formula carefully to obtain \\boxed{30}."
        ex_a = "30"
        hw_p = "Compute the perimeter of the given standard geometric polygon carefully and precisely. Find the length when side ratios are seven to nine."
        hw_s = "Use the ratio seven to nine to obtain final value 42."
        hw_a = "42"

        # Shared boilerplate + real leak -> candidate_high (NOT confirmed_leak!), review_required=True
        r1 = _classify_leak_one_pair(
            explanation="Compute the perimeter of the given standard geometric polygon carefully and precisely. Find the length when side ratios are seven to nine.",
            hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
            ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
        )
        self.assertEqual(r1["category"], "candidate_high")
        self.assertTrue(r1["review_required"])
        # Boxed non-example answer -> candidate_high (NOT confirmed_leak!)
        r2 = _classify_leak_one_pair(
            explanation="So we finish with \\boxed{42}.",
            hw_problem=hw_p, hw_answer="\\boxed{42}", hw_solution=hw_s,
            ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
        )
        self.assertEqual(r2["category"], "candidate_high")
        # Shared number alone -> number_coincidence (review_required=False)
        r3 = _classify_leak_one_pair(
            explanation="Think about splitting into 42 conceptual pieces.",
            hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
            ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
        )
        self.assertEqual(r3["category"], "number_coincidence")
        self.assertFalse(r3["review_required"])
        # Boilerplate only in example -> in_example_already
        r4 = _classify_leak_one_pair(
            explanation="Compute the perimeter of the given standard geometric polygon carefully and precisely.",
            hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
            ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
        )
        self.assertEqual(r4["category"], "in_example_already")

    def test_strict_sameness_rejects_empty_dup_and_order_loss_disabling_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            # p1: identical clean
            p1_a = _mk_old_hw_problem("p1", "va1", base_corr_flags=[True]*4+[False]*4, slot_corr_matrix=[[True]*6+[False]*2]*8, valid_mask=[True]*8, ex_corr_n=5)
            p1_b = _mk_old_hw_problem("p1", "vb1", base_corr_flags=[True]*4+[False]*4, slot_corr_matrix=[[True]*5+[False]*3]*8, valid_mask=[True]*8, ex_corr_n=5)
            # p2: empty-equals-empty on ex16 response_text -> unconfirmable (NOT ok!)
            p2_a = _mk_old_hw_problem("p2", "va2", base_corr_flags=[False]*8, slot_corr_matrix=[[True]*8]*8, valid_mask=[True]*8, ex_corr_n=5, empty_ex_resp=True)
            p2_b = _mk_old_hw_problem("p2", "vb2", base_corr_flags=[False]*8, slot_corr_matrix=[[False]*8]*8, valid_mask=[True]*8, ex_corr_n=5, empty_ex_resp=True)
            # p3: valid tc empty-equals-empty -> unconfirmable (NOT ok!)
            p3_a = _mk_old_hw_problem("p3", "va3", base_corr_flags=[False]*8, slot_corr_matrix=[[True]*8]*8, valid_mask=[True]*8, ex_corr_n=5, empty_valid_tc=True)
            p3_b = _mk_old_hw_problem("p3", "vb3", base_corr_flags=[False]*8, slot_corr_matrix=[[False]*8]*8, valid_mask=[True]*8, ex_corr_n=5, empty_valid_tc=True)
            # p4: selection order differs [5,6,7] vs [6,5,7] -> mismatch -> conflict disables comparison!
            p4_a = _mk_old_hw_problem("p4", "va4", base_corr_flags=[False]*8, slot_corr_matrix=[[True]*8]*8, valid_mask=[True]*8, ex_corr_n=5, sel_order_override=[5, 6, 7])
            p4_b = _mk_old_hw_problem("p4", "vb4", base_corr_flags=[False]*8, slot_corr_matrix=[[False]*8]*8, valid_mask=[True]*8, ex_corr_n=5, sel_order_override=[6, 5, 7])
            # p5: duplicate teacher slot in b -> conflict_duplicate -> disables comparison!
            p5_a = _mk_old_hw_problem("p5", "va5", base_corr_flags=[False]*8, slot_corr_matrix=[[True]*8]*8, valid_mask=[True]*8, ex_corr_n=5)
            p5_b = _mk_old_hw_problem("p5", "vb5", base_corr_flags=[False]*8, slot_corr_matrix=[[False]*8]*8, valid_mask=[True]*8, ex_corr_n=5)
            p5_b["tc"].append(dict(p5_b["tc"][0]))

            da, db = root / "da", root / "db"
            _dump_run(da, [p1_a, p2_a, p3_a, p4_a, p5_a])
            _dump_run(db, [p1_b, p2_b, p3_b, p4_b, p5_b])

            res = analyze_j013_group(group_name="dev_near51", run_dir=da, far_run_dir=db, bootstrap_samples=100, seed=42)
            i3 = res["item3_same_problem_near_vs_other"]["vs_far_all"]
            self.assertEqual(i3["raw_overlap_n"], 5)
            self.assertEqual(i3["strict_same_source_n"], 1)  # only p1!
            self.assertEqual(i3["any_unconfirmable_n"], 2)  # p2 + p3!
            self.assertEqual(i3["any_mismatch_n"], 1)  # p4!
            self.assertEqual(i3["any_duplicate_n"], 1)  # p5!
            self.assertTrue(i3["comparison_disabled_due_to_conflict"])
            self.assertIsNone(i3["same_source_strict"]["near_minus_other_delta_pp"])

            # Without conflicts (only p1, p2, p3): comparison stays ENABLED on strict=[p1] only!
            da2, db2 = root / "da2", root / "db2"
            _dump_run(da2, [p1_a, p2_a, p3_a])
            _dump_run(db2, [p1_b, p2_b, p3_b])
            res2 = analyze_j013_group(group_name="dev_near51", run_dir=da2, far_run_dir=db2, bootstrap_samples=100, seed=42)
            i3_2 = res2["item3_same_problem_near_vs_other"]["vs_far_all"]
            self.assertFalse(i3_2["comparison_disabled_due_to_conflict"])
            self.assertEqual(i3_2["strict_same_source_n"], 1)
            self.assertAlmostEqual(i3_2["same_source_strict"]["near_minus_other_delta_pp"], 12.5, places=4)

    def test_full_denom_leak_exclusion_zero_identity_emptied_and_no_valid_sep(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            # p1: 4 valid + 4 fallback; base 0.5, valid=1.0, fb=0.5 -> mean8=0.75 (+25pp). Slot 0 is candidate_high.
            p1 = _mk_old_hw_problem(
                "p1", "v1", base_corr_flags=[True]*4+[False]*4,
                slot_corr_matrix=[[True]*8]*4 + [[False]*8]*4,
                valid_mask=[True]*4+[False]*4, ex_corr_n=6,
                expl_texts=["The homework answer is \\boxed{15}." if k == 0 else "Safe concept." for k in range(8)],
                hw_prob="Garden.", hw_ans="15",
            )
            # p2: 1 valid + 7 fallback; base 0.5, valid=1.0, fb=0.5 -> mean8=0.5625 (+6.25pp). Slot 0 confirmed -> EMPTIED, drop BOTH sides!
            p2 = _mk_old_hw_problem(
                "p2", "v2", base_corr_flags=[True]*4+[False]*4,
                slot_corr_matrix=[[True]*8] + [[False]*8]*7,
                valid_mask=[True]+[False]*7, ex_corr_n=6,
                expl_texts=["The homework answer is \\boxed{99}."] + [""]*7,
                hw_prob="Special.", hw_ans="99",
            )
            # p3: 0 valid + 8 fallback -> originally_no_valid_expl (kept at 0 delta!)
            p3 = _mk_old_hw_problem(
                "p3", "v3", base_corr_flags=[True]*4+[False]*4,
                slot_corr_matrix=[[False]*8]*8, valid_mask=[False]*8, ex_corr_n=6,
            )
            # p4: all_correct_16 -> kept at 0 delta!
            p4 = _mk_old_hw_problem(
                "p4", "v4", base_corr_flags=[True]*8,
                slot_corr_matrix=[[True]*8]*8, valid_mask=[True]*8, ex_corr_n=16, all16=True,
            )
            # p5: missing arm rows on valid slot 1 -> caught by item 4!
            p5 = _mk_old_hw_problem(
                "p5", "v5", base_corr_flags=[True]*4+[False]*4,
                slot_corr_matrix=[[True]*4+[False]*4]*8, valid_mask=[True]*8, ex_corr_n=6, drop_arm_rows=1,
            )
            dn = root / "dn"
            _dump_run(dn, [p1, p2, p3, p4, p5], summary={"cap_mode": "default", "length_hint_enabled": True, "n_formula": "max(250, floor(ref_visible_tokens/2))"})
            m_p = root / "m.jsonl"
            l_p = root / "l.jsonl"
            _write_jsonl(m_p, [{**x["manifest"], "judge_label": "A", "prefilter_hit": False} for x in (p1, p2, p3, p4, p5)])
            _write_jsonl(l_p, [{"source_id": x["he"]["source_id"], "variant_id": x["he"]["homework_id"], "outcome": "A", "prefilter_hit": False} for x in (p1, p2, p3, p4, p5)])

            # 1) WITHOUT manual review -> confirmed_leak MUST be 0, main_drop_confirmed IDENTICALLY matches original!
            res0 = analyze_j013_group(group_name="dev_near51", run_dir=dn, manifest_jsonl=m_p, judge_ledger_jsonl=l_p, bootstrap_samples=200, seed=42)
            self.assertEqual(res0["item1_by_label"]["baseline_config"]["cap_mode"], "default")
            self.assertTrue(res0["item1_by_label"]["exact_key_eq"])
            self.assertEqual(res0["item4_spread_and_half_split"]["all"]["missing_valid_arm_count"], 1)
            self.assertEqual(res0["item4_spread_and_half_split"]["all"]["bad_arm_index_0_7_hws"], 1)
            i5_0 = res0["item5_leak_screen"]["all"]
            self.assertEqual(i5_0["auto_category_counts"]["candidate_high"], 2)
            self.assertEqual(i5_0["category_counts"]["confirmed_leak"], 0)
            m0 = i5_0["recompute_main_drop_confirmed"]
            self.assertEqual(m0["removed_valid_slots_n"], 0)
            self.assertAlmostEqual(m0["orig_full_before"]["delta_pp"], m0["same_cohort_after"]["delta_pp"], places=10)

            # 2) WITH 4-key manual review confirming p1 slot 0 & p2 slot 0 -> p1 keeps 3 valid + 4 fb (delta=+3/7*0.5*100=+21.4286pp), p2 emptied & dropped from BOTH sides, p3/p4 kept at 0 delta!
            rev_p = root / "rev.jsonl"
            _write_jsonl(rev_p, [
                {"group_name": "dev_near51", "source_id": "p1", "homework_id": "v1", "slot_idx": 0, "reviewed_category": "confirmed_leak"},
                {"group_name": "dev_near51", "source_id": "p2", "homework_id": "v2", "slot_idx": 0, "reviewed_category": "confirmed_leak"},
            ])
            res1 = analyze_j013_group(group_name="dev_near51", run_dir=dn, manifest_jsonl=m_p, judge_ledger_jsonl=l_p, leak_reviews_jsonl=rev_p, bootstrap_samples=200, seed=42)
            m1 = res1["item5_leak_screen"]["all"]["recompute_main_drop_confirmed"]
            self.assertEqual(m1["removed_valid_slots_n"], 2)
            self.assertEqual(m1["dropped_emptied_by_leak_hws"], 1)  # p2!
            self.assertEqual(m1["originally_no_valid_expl_hws"], 1)  # p3!
            self.assertEqual(m1["all16_kept_hws"], 1)  # p4!
            self.assertEqual(m1["same_cohort_after"]["n_problems"], 4)  # p1, p3, p4, p5!
            self.assertAlmostEqual(m1["same_cohort_after"]["delta_pp"], (3.0 / 7.0 * 50.0) / 4.0, places=4)

            # 3) Duplicate / unmatched review 4-key MUST fail --strict with rc=2!
            bad_rev = root / "bad_rev.jsonl"
            _write_jsonl(bad_rev, [
                {"group_name": "dev_near51", "source_id": "p1", "homework_id": "v1", "slot_idx": 0, "reviewed_category": "confirmed_leak"},
                {"group_name": "dev_near51", "source_id": "p1", "homework_id": "v1", "slot_idx": 0, "reviewed_category": "clean_no_hit"},
                {"group_name": "dev_near51", "source_id": "no_such", "homework_id": "vx", "slot_idx": 0, "reviewed_category": "clean_no_hit"},
            ])
            rc_bad = cli_main(["single", "--strict", "--group-name", "dev_near51", "--run-dir", str(dn), "--manifest-jsonl", str(m_p), "--judge-ledger-jsonl", str(l_p), "--leak-reviews-jsonl", str(bad_rev), "--bootstrap-samples", "50", "--seed", "42"])
            self.assertEqual(rc_bad, 2)

    def test_cross_hw_item77_and_all16_exempt(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            p1 = _mk_old_hw_problem("p1", "vn1", base_corr_flags=[False]*8, slot_corr_matrix=[[True]*8]*8, valid_mask=[True]*8, ex_corr_n=5)
            p2 = _mk_old_hw_problem("p2", "vn2", base_corr_flags=[True]*8, slot_corr_matrix=[[True]*8]*8, valid_mask=[True]*8, ex_corr_n=16, all16=True)
            near_dir = root / "near"
            _dump_run(near_dir, [p1, p2])
            m_p = root / "m.jsonl"
            _write_jsonl(m_p, [{**x["manifest"], "judge_label": "A", "prefilter_hit": False} for x in (p1, p2)])
            cross_dir = root / "cross"
            _write_jsonl(cross_dir / "ref_solutions.jsonl", [p1["ref"], p2["ref"]])
            _write_jsonl(cross_dir / "example_attempts.jsonl", [p1["ex"], p2["ex"]])
            _write_jsonl(cross_dir / "teacher_candidates.jsonl", p1["tc"])
            hw1_p1 = {"standard_solution": {"attempts": _mk_cross_attempts(4)}}
            hw2_p1 = {"standard_solution": {"attempts": _mk_cross_attempts(4)}}
            for k in range(8):
                hw1_p1[str(k)] = {"attempts": _mk_cross_attempts(7, null_idx=7 if k == 0 else None)}
                hw2_p1[str(k)] = {"attempts": _mk_cross_attempts(4)}
            _write_jsonl(cross_dir / "homework_eval.jsonl", [
                {"source_id": "p1", "slot_valid": {str(k): True for k in range(8)}, "detail": {"hw1": hw1_p1, "hw2": hw2_p1}},
                {"source_id": "p2", "slot_valid": {}, "detail": {"hw1": {"standard_solution": {"attempts": _mk_cross_attempts(8)}}, "hw2": {"standard_solution": {"attempts": _mk_cross_attempts(8)}}}},
            ])
            res = analyze_j013_group(group_name="train_near140", run_dir=near_dir, manifest_jsonl=m_p, cross_hw_dirs=[cross_dir], bootstrap_samples=100, seed=42)
            cw = res["item3_same_problem_near_vs_other"]["vs_cross_hw_separate"][0]["AB_combined"]
            self.assertEqual(cw["raw_overlap_n"], 2)
            self.assertEqual(cw["overlap_n"], 2)
            self.assertEqual(cw["all16_exempt_n"], 1)
            self.assertFalse(cw["comparison_disabled_due_to_conflict"])

    def test_parity_with_far_group_item92_and_bootstrap_and_guards(self) -> None:
        t093_root = Path.home() / "项目/数学迁移/代码与工作树/t093_error_explanation"
        if not t093_root.is_dir():
            self.skipTest("t093_error_explanation not present")
        sys.path.insert(0, str(t093_root))
        try:
            from tables_report.far_group_item92 import analyze_far_group_item92
            from t093_error_explanation.selection import paired_bootstrap_ci_pp as orig_bs
        finally:
            sys.path.remove(str(t093_root))

        diffs = [1.5, -2.0, 0.0, 4.25, -0.5, 3.0, 2.0, -1.25]
        self.assertEqual(paired_bootstrap_ci_pp(diffs, n_resamples=10000, seed=42), orig_bs(diffs, n_resamples=10000, seed=42))
        with self.assertRaises(IsolationViolationError):
            analyze_j013_group(group_name="dev_near51", run_dir=Path("/tmp/author494_bad"))

        with tempfile.TemporaryDirectory() as td_raw:
            d = Path(td_raw) / "run"
            items = [
                _mk_old_hw_problem(
                    "a1", "ha1", base_corr_flags=[True, False, True, False, True, False, False, False],
                    slot_corr_matrix=[[i < min(4, (k % 5)) for i in range(4)] + [i < min(4, ((k + 1) % 5)) for i in range(4)] for k in range(8)],
                    valid_mask=[True]*6 + [False, True], ex_corr_n=6, scramble_ci=True, slot_null_pos=(0, 1), trunc_base_idx=2,
                ),
                _mk_old_hw_problem("a2", "ha2", base_corr_flags=[False]*8, slot_corr_matrix=[[False]*8]*8, valid_mask=[True]*8, ex_corr_n=2),
                _mk_old_hw_problem("a3", "ha3", base_corr_flags=[True]*8, slot_corr_matrix=[[True]*8]*8, valid_mask=[True]*8, ex_corr_n=16, all16=True),
            ]
            _dump_run(d, items)
            orig = analyze_far_group_item92(d)
            ours = analyze_j013_group(group_name="dev_near51", run_dir=d, bootstrap_samples=100, seed=42)["item4_spread_and_half_split"]["all"]
            self.assertEqual(ours["range_8slots"], orig["s3_spread_and_half_split"]["range_8slots"])
            self.assertEqual(ours["valid_only_half_split"]["mean_rho"], orig["s3_spread_and_half_split"]["valid_only_half_split"]["mean_rho"])
            self.assertEqual(ours["full8_with_baseline_fallback_half_split"]["mean_rho"], orig["s3_spread_and_half_split"]["full8_with_baseline_fallback_half_split"]["mean_rho"])
            # Check upfront dual output-path guard
            o1, o2 = Path(td_raw) / "o1.json", Path(td_raw) / "o2.jsonl"
            o2.write_text("x\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                cli_main(["single", "--group-name", "dev_near51", "--run-dir", str(d), "--out-json", str(o1), "--out-leak-candidates-jsonl", str(o2)])
            self.assertFalse(o1.exists())


if __name__ == "__main__":
    unittest.main()
