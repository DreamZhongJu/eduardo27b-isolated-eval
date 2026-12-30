"""Comprehensive synthetic tests for j013_near_analysis v3 (items 1-5 + item 217 + audit fixes)."""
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
    bad_idx: bool = False,
    resp_prefix: str = "step",
    omit_response_text: bool = False,
    omit_choice_index: bool = False,
    omit_selected: bool = False,
) -> Dict[str, Any]:
    atts = []
    sel_idxs: List[int] = []
    for i in range(16):
        ai = 99 if (bad_idx and i == 0) else i
        if unknown_idx is not None and i == unknown_idx:
            row: Dict[str, Any] = {
                "attempt_idx": ai, "status": "unknown",
                "is_correct": None, "reason": "judge_returned_null",
                "truncated": False, "extracted_answer": "",
            }
        else:
            ic = i < n_correct
            is_sel = (not ic) and (len(sel_idxs) < 3)
            if is_sel:
                sel_idxs.append(ai)
            row = {
                "attempt_idx": ai, "status": "ok",
                "is_correct": ic, "reason": "rule_match" if ic else "rule_mismatch",
                "truncated": False, "extracted_answer": "1" if ic else "999",
            }
        if not omit_response_text:
            row["response_text"] = f"{resp_prefix}_{i}"
        if not omit_choice_index:
            row["choice_index"] = i
        if not omit_selected:
            row["selected"] = (ai in sel_idxs)
        atts.append(row)
    sel_meta: Dict[str, Any] = {
        "all_correct": (n_correct == 16 and unknown_idx is None and not bad_idx),
        "correct_count": n_correct,
    }
    if not omit_selected:
        sel_meta["selected_indices"] = sel_idxs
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
    base_null_idx: Optional[int] = None,
    slot_null_pos: Optional[Tuple[int, int]] = None,
    trunc_base_idx: Optional[int] = None,
    complete: bool = True,
    omit_ex_response_text: bool = False,
    omit_tc_choice_index: bool = False,
) -> Dict[str, Any]:
    ex_obj = _mk_ex16(
        16 if all16 else ex_corr_n,
        unknown_idx=ex_unknown_idx,
        omit_response_text=omit_ex_response_text,
    )
    ex_obj["source_id"] = sid
    ref_obj = {
        "source_id": sid, "example_problem": ex_prob, "verified": True,
        "source": "t042_verified_refs", "ref_solution_visible": ref_sol,
    }
    b_flags: List[Tuple[str, Optional[bool], str, bool]] = []
    for i, c in enumerate(base_corr_flags):
        if base_null_idx is not None and i == base_null_idx:
            b_flags.append(("unknown", None, "judge_returned_null", False))
        else:
            b_flags.append(("ok", c, "r", trunc_base_idx == i))
    ha = _mk_hw_atts(sid, hid, "standard_solution", b_flags, scramble=scramble_ci)
    b_ok_vals = [x[1] for x in b_flags if x[0] == "ok" and isinstance(x[1], bool)]
    b_null_n = sum(1 for x in b_flags if x[0] == "unknown")
    base_acc = sum(1 for v in b_ok_vals if v) / len(b_ok_vals)
    b_lo = sum(1 for v in b_ok_vals if v) / 8.0
    b_hi = (sum(1 for v in b_ok_vals if v) + b_null_n) / 8.0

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
        dt = (diag_texts[k] if diag_texts else f"Unique diagnostic note {sid} slot {k}.") if is_v else ""
        et = (expl_texts[k] if expl_texts else f"Review the key algebra manipulation carefully for slot {k}.") if is_v else ""
        if not all16:
            tc_rec: Dict[str, Any] = {
                "source_id": sid, "slot_idx": k, "valid": is_v,
                "technical_failure": False, "diagnosis": dt, "explanation": et,
            }
            if not omit_tc_choice_index:
                tc_rec["choice_index"] = k
            tcs.append(tc_rec)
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
            ha.extend(_mk_hw_atts(sid, hid, f"slot_{k}", s_flags, scramble=scramble_ci))
            s_ok = [x[1] for x in s_flags if x[0] == "ok" and isinstance(x[1], bool)]
            s_null = sum(1 for x in s_flags if x[0] == "unknown")
            e_null_sum += s_null; e_att_sum += 8
            trunc_sum += sum(1 for x in s_flags if x[3]); plan_sum += 8
            sc = sum(1 for v in s_ok if v) / len(s_ok)
            s_lo = sum(1 for v in s_ok if v) / 8.0
            s_hi = (sum(1 for v in s_ok if v) + s_null) / 8.0
            slot_scores.append(sc); slot_modes.append("valid_evaluated")
            d_lows.append(s_lo - b_hi); d_highs.append(s_hi - b_lo)

    mean8 = (sum(float(x) for x in slot_scores) / 8.0) if complete else None
    he_row = {
        "source_id": sid, "homework_id": hid, "homework_problem": hw_prob, "homework_answer": hw_ans,
        "all_correct_16_fallback": all16, "complete": complete,
        "base_acc": base_acc if complete else None, "mean8_acc": mean8,
        "delta_low_pp": (sum(d_lows) / 8.0 * 100.0) if complete else None,
        "delta_high_pp": (sum(d_highs) / 8.0 * 100.0) if complete else None,
        "base_null_count": b_null_n, "base_actual_attempts": 8,
        "expl_null_count": e_null_sum, "expl_actual_attempts": e_att_sum,
        "slot_scores": slot_scores if complete else [None] * 8,
        "slot_modes": slot_modes,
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


def _dump_run(run_dir: Path, items: List[Dict[str, Any]]) -> None:
    _write_jsonl(run_dir / "ref_solutions.jsonl", [x["ref"] for x in items])
    _write_jsonl(run_dir / "example_attempts.jsonl", [x["ex"] for x in items])
    _write_jsonl(run_dir / "teacher_candidates.jsonl", [c for x in items for c in x["tc"]])
    _write_jsonl(run_dir / "old_hw_eval.jsonl", [x["he"] for x in items])
    _write_jsonl(run_dir / "old_hw_attempts.jsonl", [a for x in items for a in x["ha"]])


def _mk_cross_attempts(corr_n: int, *, null_idx: Optional[int] = None, all_null: bool = False) -> List[Dict[str, Any]]:
    atts = []
    for i in range(8):
        if all_null or (null_idx is not None and i == null_idx):
            atts.append({"attempt_idx": i, "choice_index": i, "status": "unknown", "is_correct": None, "reason": "judge_returned_null", "truncated": False})
        else:
            ic = i < corr_n
            atts.append({"attempt_idx": i, "choice_index": i, "status": "ok", "is_correct": ic, "reason": "r", "truncated": False})
    return atts


class TestJ013NearAnalysisV3(unittest.TestCase):
    def test_item5_no_example_short_circuit_and_boilerplate_masking(self) -> None:
        ex_p = "Compute the perimeter of the given standard geometric polygon carefully and precisely."
        ex_s = "First apply the standard polygon formula carefully to obtain \\boxed{30}."
        ex_a = "30"
        hw_p = "Compute the perimeter of the given standard geometric polygon carefully and precisely. Find the length when side ratios are seven to nine."
        hw_s = "Use the ratio seven to nine to obtain final value 42."
        hw_a = "42"

        # 1. Shared boilerplate in example MUST NOT mask a real homework leak later!
        r1 = _classify_leak_one_pair(
            explanation="Compute the perimeter of the given standard geometric polygon carefully and precisely. Find the length when side ratios are seven to nine.",
            hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
            ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
        )
        self.assertEqual(r1["category"], "confirmed_leak")
        self.assertIn("hw_prob_span_in_example", r1["rules_hit"])
        self.assertIn("verbatim_hw_problem_non_example", r1["rules_hit"])

        # 2. Example boxed answer 30 MUST NOT mask explicit homework answer 42!
        r2 = _classify_leak_one_pair(
            explanation="In the example we got \\boxed{30}, and for the homework problem the answer is 42.",
            hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
            ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
        )
        self.assertEqual(r2["category"], "confirmed_leak")
        self.assertIn("hw_ref_plus_hw_answer", r2["rules_hit"])
        # 2b. Same boxed answer as example PLUS non-example verbatim homework sentence -> confirmed_leak!
        r2b = _classify_leak_one_pair(
            explanation="In the example we got \\boxed{42}; find the length when side ratios are seven to nine.",
            hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
            ex_problem=ex_p, ex_solution="Result is \\boxed{42}.", ex_answer="42",
        )
        self.assertEqual(r2b["category"], "confirmed_leak")
        self.assertIn("boxed_answer_same_as_example", r2b["rules_hit"])
        self.assertIn("verbatim_hw_problem_non_example", r2b["rules_hit"])

        # 3. Regression: bare equals, fraction boundary, \boxed{} hw_answer, single-digit 3
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="In the example, 5 times 25 equals 125 when checking.",
                hw_problem="Compute value.", hw_answer="125", hw_solution="",
                ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
            )["category"],
            "number_coincidence",
        )
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="The answer is NOT 15/20 here.",
                hw_problem="Compute ratio.", hw_answer="15/2", hw_solution="",
                ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
            )["category"],
            "clean_no_hit",
        )
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="So we finish with \\boxed{42}.",
                hw_problem=hw_p, hw_answer="\\boxed{42}", hw_solution=hw_s,
                ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
            )["category"],
            "confirmed_leak",
        )
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="In the second problem, remember to divide by 3 first.",
                hw_problem="Divide 9 by 3.", hw_answer="3", hw_solution="",
                ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
            )["category"],
            "suspect_uncertain",
        )
        # 4. Boilerplate ONLY present in example -> in_example_already (NOT false-positive leak!)
        r4 = _classify_leak_one_pair(
            explanation="Compute the perimeter of the given standard geometric polygon carefully and precisely.",
            hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
            ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
        )
        self.assertEqual(r4["category"], "in_example_already")
        # 5. Huge boilerplate + tiny 10-char shared phrase -> MUST NOT inflate into confirmed_leak!
        r5 = _classify_leak_one_pair(
            explanation="Compute the perimeter of the given standard geometric polygon carefully and precisely. Find the length.",
            hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
            ex_problem=ex_p, ex_solution=ex_s, ex_answer=ex_a,
        )
        self.assertEqual(r5["category"], "in_example_already")

    def test_cross_hw_item77_legit_null_all_null_and_missing_slot(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            p1 = _mk_old_hw_problem("p1", "vn1", base_corr_flags=[False] * 8, slot_corr_matrix=[[True] * 8] * 8, valid_mask=[True] * 8, ex_corr_n=5)
            p2 = _mk_old_hw_problem("p2", "vn2", base_corr_flags=[False] * 8, slot_corr_matrix=[[True] * 8] * 8, valid_mask=[True] * 8, ex_corr_n=5)
            p3 = _mk_old_hw_problem("p3", "vn3", base_corr_flags=[False] * 8, slot_corr_matrix=[[True] * 8] * 8, valid_mask=[True] * 8, ex_corr_n=5)
            p4 = _mk_old_hw_problem("p4", "vn4", base_corr_flags=[True] * 8, slot_corr_matrix=[[True] * 8] * 8, valid_mask=[True] * 8, ex_corr_n=16, all16=True)
            near_dir = root / "near"
            _dump_run(near_dir, [p1, p2, p3, p4])
            m_path = root / "m.jsonl"
            _write_jsonl(m_path, [{**x["manifest"], "judge_label": "A", "prefilter_hit": False} for x in (p1, p2, p3, p4)])

            cross_dir = root / "cross"
            _write_jsonl(cross_dir / "ref_solutions.jsonl", [x["ref"] for x in (p1, p2, p3, p4)])
            _write_jsonl(cross_dir / "example_attempts.jsonl", [x["ex"] for x in (p1, p2, p3, p4)])
            _write_jsonl(cross_dir / "teacher_candidates.jsonl", [c for x in (p1, p2, p3, p4) for c in x["tc"]])

            # p1: slot 0 has 1 legitimate null (7 ok, 7/7=1.0), base has 4/8=0.5 -> complete!
            hw1_p1 = {"standard_solution": {"attempts": _mk_cross_attempts(4)}}
            hw2_p1 = {"standard_solution": {"attempts": _mk_cross_attempts(4)}}
            for k in range(8):
                hw1_p1[str(k)] = {"attempts": _mk_cross_attempts(7, null_idx=7 if k == 0 else None)}
                hw2_p1[str(k)] = {"attempts": _mk_cross_attempts(4)}
            # p2: slot 0 ALL 8 legitimate null -> MUST be incomplete!
            hw1_p2 = {"standard_solution": {"attempts": _mk_cross_attempts(4)}}
            hw2_p2 = {"standard_solution": {"attempts": _mk_cross_attempts(4)}}
            for k in range(8):
                hw1_p2[str(k)] = {"attempts": _mk_cross_attempts(0, all_null=(k == 0))}
                hw2_p2[str(k)] = {"attempts": _mk_cross_attempts(4)}
            # p3: slot 7 MISSING completely from detail -> MUST be incomplete (never default fallback!)
            hw1_p3 = {"standard_solution": {"attempts": _mk_cross_attempts(4)}}
            hw2_p3 = {"standard_solution": {"attempts": _mk_cross_attempts(4)}}
            for k in range(8):
                if k < 7:
                    hw1_p3[str(k)] = {"attempts": _mk_cross_attempts(4)}
                hw2_p3[str(k)] = {"attempts": _mk_cross_attempts(4)}
            # p4: real v20 all_correct_16 row (slot_valid={}, ONLY standard_solution in detail!) -> complete, delta=0.0, all16_exempt!
            hw1_p4 = {"standard_solution": {"attempts": _mk_cross_attempts(8)}}
            hw2_p4 = {"standard_solution": {"attempts": _mk_cross_attempts(8)}}

            _write_jsonl(cross_dir / "homework_eval.jsonl", [
                {"source_id": "p1", "slot_valid": {str(k): True for k in range(8)}, "detail": {"hw1": hw1_p1, "hw2": hw2_p1}},
                {"source_id": "p2", "slot_valid": {str(k): True for k in range(8)}, "detail": {"hw1": hw1_p2, "hw2": hw2_p2}},
                {"source_id": "p3", "slot_valid": {str(k): True for k in range(8)}, "detail": {"hw1": hw1_p3, "hw2": hw2_p3}},
                {"source_id": "p4", "slot_valid": {}, "detail": {"hw1": hw1_p4, "hw2": hw2_p4}},
            ])

            res = analyze_j013_group(group_name="train_near140", run_dir=near_dir, manifest_jsonl=m_path, cross_hw_dirs=[cross_dir], bootstrap_samples=100, seed=42)
            cw = res["item3_same_problem_near_vs_other"]["vs_cross_hw_separate"][0]["AB_combined"]
            self.assertEqual(cw["raw_overlap_n"], 4)
            self.assertEqual(cw["overlap_n"], 2)  # p1 + p4!
            self.assertEqual(cw["other_incomplete_overlap_n"], 2)  # p2 + p3!
            self.assertEqual(cw["same_source_strict"]["n_problems"], 2)
            self.assertEqual(cw["all16_exempt_n"], 1)  # p4!
            # avg(p1=+19.53125, p4=0.0) = +9.765625pp
            self.assertAlmostEqual(cw["other"]["delta_pp"], 9.765625, places=4)

    def test_item217_did_strict_sameness_spotcheck_and_leak_review_backfill(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            # Shared p1 (A, valid expl, self delta +25pp, paper delta -12.5pp -> DiD +37.5pp)
            p1_dn = _mk_old_hw_problem(
                "p1", "v1", base_corr_flags=[True]*4 + [False]*4,
                slot_corr_matrix=[[True]*6 + [False]*2 for _ in range(8)], valid_mask=[True]*8, ex_corr_n=6,
                expl_texts=["The homework answer is \\boxed{15}." if k == 0 else "Safe algebra reminder." for k in range(8)],
                hw_prob="Garden length problem.", hw_ans="15",
            )
            p1_da = _mk_old_hw_problem(
                "p1", "author_p1", base_corr_flags=[True]*6 + [False]*2,
                slot_corr_matrix=[[True]*5 + [False]*3 for _ in range(8)], valid_mask=[True]*8, ex_corr_n=6,
                expl_texts=["The homework answer is \\boxed{15}." if k == 0 else "Safe algebra reminder." for k in range(8)],
                hw_prob="Author paper problem one.", hw_ans="22",
            )
            # Shared p2 (prefilter, all16 -> 0 delta on both sides -> DiD 0.0, all16_exempt!)
            p2_dn = _mk_old_hw_problem(
                "p2", "v2", base_corr_flags=[True]*8, slot_corr_matrix=[[True]*8]*8, valid_mask=[True]*8, ex_corr_n=16, all16=True,
            )
            p2_da = _mk_old_hw_problem(
                "p2", "author_p2", base_corr_flags=[True]*8, slot_corr_matrix=[[True]*8]*8, valid_mask=[True]*8, ex_corr_n=16, all16=True,
            )
            # Shared p3 (B, omits response_text on paper side -> UNCONFIRMABLE, excluded from strict comparable_n!)
            p3_dn = _mk_old_hw_problem(
                "p3", "v3", base_corr_flags=[False]*8, slot_corr_matrix=[[True]*8]*8, valid_mask=[True]*8, ex_corr_n=4,
            )
            p3_da = _mk_old_hw_problem(
                "p3", "author_p3", base_corr_flags=[False]*8, slot_corr_matrix=[[False]*8]*8, valid_mask=[True]*8, ex_corr_n=4,
                omit_ex_response_text=True,
            )
            # Far problem p4 (shares with p4_da)
            p4_df = _mk_old_hw_problem(
                "p4", "vf4", base_corr_flags=[True]*4 + [False]*4, slot_corr_matrix=[[True]*3 + [False]*5 for _ in range(8)],
                valid_mask=[True]*8, ex_corr_n=5,
            )
            p4_da = _mk_old_hw_problem(
                "p4", "author_p4", base_corr_flags=[True]*4 + [False]*4, slot_corr_matrix=[[True]*5 + [False]*3 for _ in range(8)],
                valid_mask=[True]*8, ex_corr_n=5,
            )

            dn_dir, da_dir, df_dir = root / "dn", root / "da", root / "df"
            _dump_run(dn_dir, [p1_dn, p2_dn, p3_dn])
            _dump_run(da_dir, [p1_da, p2_da, p3_da, p4_da])
            _dump_run(df_dir, [p4_df])

            m_dn = root / "m_dn.jsonl"
            l_dn = root / "l_dn.jsonl"
            m_da = root / "m_da.jsonl"
            sp_da = root / "calib_spotcheck_server_only.jsonl"
            cal = root / "calib_summary.json"
            _write_jsonl(m_dn, [
                {**p1_dn["manifest"], "judge_label": "A", "prefilter_hit": False},
                {**p2_dn["manifest"], "judge_label": "prefilter_dropped", "prefilter_hit": True},
                {**p3_dn["manifest"], "judge_label": "B", "prefilter_hit": False},
            ])
            _write_jsonl(l_dn, [
                {"source_id": "p1", "variant_id": "v1", "outcome": "A", "prefilter_hit": False},
                {"source_id": "p2", "variant_id": "v2", "outcome": "prefilter_dropped", "prefilter_hit": True},
                {"source_id": "p3", "variant_id": "v3", "outcome": "B", "prefilter_hit": False},
            ])
            _write_jsonl(m_da, [{**x["manifest"], "origin": "paper_transfer_author"} for x in (p1_da, p2_da, p3_da, p4_da)])
            # Spotcheck ONLY has p1=A and p4=C (plus one mismatch-group row ignored!)
            _write_jsonl(sp_da, [
                {"group": "author", "example_sid": "p1", "homework_sid": "p1", "label": "A"},
                {"group": "author", "example_sid": "p4", "homework_sid": "p4", "label": "C"},
                {"group": "mismatch", "example_sid": "p2", "homework_sid": "p9", "label": "E"},
            ])
            _write_json(cal, {"prompt_version": "v1", "calib_denom": 94, "author_dist": {"A": 85, "B": 1, "C": 2, "D": 1, "missing_solution": 5}})

            cand_out = root / "leak_cands.jsonl"
            out_json = root / "suite_out.json"
            rc = cli_main([
                "suite", "--strict",
                "--dev-near-dir", str(dn_dir), "--dev-near-manifest", str(m_dn), "--dev-near-ledger", str(l_dn),
                "--dev-author-dir", str(da_dir), "--dev-author-manifest", str(m_da), "--dev-author-spotcheck", str(sp_da),
                "--dev-calib-summary", str(cal), "--dev-far-dir", str(df_dir),
                "--out-leak-candidates-jsonl", str(cand_out),
                "--bootstrap-samples", "200", "--seed", "42", "--out-json", str(out_json),
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(stat.S_IMODE(cand_out.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(out_json.stat().st_mode), 0o600)
            data = json.loads(out_json.read_text(encoding="utf-8"))

            # Spotcheck joined ONLY p1 (A) and p4 (C); p2 & p3 stay missing_label (NEVER faked as A/B!)
            i1a = data["groups"]["dev_author89"]["item1_by_label"]
            self.assertEqual(i1a["spotcheck_joined_n"], 2)
            self.assertEqual(i1a["spotcheck_missing_n"], 2)
            self.assertEqual(i1a["rows"]["A"]["n_problems"], 1)
            self.assertEqual(i1a["other_label_rows"]["other_C"]["n_problems"], 1)
            self.assertEqual(i1a["rows"]["missing_label"]["n_problems"], 2)
            self.assertEqual(i1a["all_scope_key"], "paper_partial_spotcheck_only")

            # dev_author89 base 8/8 all_right count (p2)
            self.assertEqual(data["groups"]["dev_author89"]["item2_by_ex16_tier"]["paper_all"]["base_all_right_8_total_problems"], 1)

            # dev_near vs dev_far raw overlap is strictly 0
            self.assertEqual(data["groups"]["dev_near51"]["item3_same_problem_near_vs_other"]["vs_far_all"]["raw_overlap_n"], 0)

            # Item 217 DiD checks!
            did = data["item3b_same_expl_diff_in_diffs"]["rows"]
            r_all = did["dev_near51_vs_dev_author89"]
            self.assertEqual(r_all["raw_overlap_n"], 3)
            self.assertEqual(r_all["strict_same_source_n"], 2)  # p1, p2 (p3 unconfirmable!)
            self.assertEqual(r_all["gap_n"], 1)
            self.assertEqual(r_all["gap_unconfirmable_n"], 1)
            self.assertEqual(r_all["all16_in_comparable_n"], 1)  # p2
            self.assertEqual(r_all["has_real_expl_comparable_n"], 1)  # p1
            # mean(p1: +25 - (-12.5) = +37.5, p2: 0 - 0 = 0) = +18.75pp
            self.assertAlmostEqual(r_all["diff_in_diffs_pp"], 18.75, places=4)
            self.assertAlmostEqual(did["dev_near51_AB_vs_dev_author89"]["diff_in_diffs_pp"], 37.5, places=4)
            self.assertAlmostEqual(did["dev_near51_prefilter_vs_dev_author89"]["diff_in_diffs_pp"], 0.0, places=4)
            # far24 vs author89: p4 self -12.5, paper +12.5 -> DiD -25.0pp
            self.assertAlmostEqual(did["dev_far24_vs_dev_author89"]["diff_in_diffs_pp"], -25.0, places=4)

            # Leak candidates file written (p1 slot 0 confirmed_leak), never leaked into suite_out.json!
            cands = [json.loads(l) for l in cand_out.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(cands), 1)
            self.assertEqual(cands[0]["source_id"], "p1")
            self.assertNotIn("The homework answer is", out_json.read_text(encoding="utf-8"))

            # Backfill manual review marking p1 slot 0 as false_positive -> confirmed_leak_final drops to 0!
            rev_p = root / "reviews.jsonl"
            _write_jsonl(rev_p, [{"group_name": "dev_near51", "source_id": "p1", "homework_id": "v1", "slot_idx": 0, "reviewed_category": "false_positive"}])
            res_rev = analyze_j013_group(
                group_name="dev_near51", run_dir=dn_dir, manifest_jsonl=m_dn, judge_ledger_jsonl=l_dn,
                leak_reviews_jsonl=rev_p, bootstrap_samples=100, seed=42,
            )
            i5_ab = res_rev["item5_leak_screen"]["AB_combined"]
            self.assertEqual(i5_ab["auto_category_counts"]["confirmed_leak"], 1)
            self.assertEqual(i5_ab["category_counts"]["confirmed_leak"], 0)
            self.assertEqual(i5_ab["reviewed_override_n"], 1)

    def test_strict_flag_returns_rc2_on_missing_or_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            p1 = _mk_old_hw_problem("s1", "h1", base_corr_flags=[True]*4+[False]*4, slot_corr_matrix=[[True]*5+[False]*3]*8, valid_mask=[True]*8, ex_corr_n=7)
            dn = root / "dn"
            _dump_run(dn, [p1])
            rc = cli_main(["suite", "--strict", "--dev-near-dir", str(dn), "--train-near-dir", str(root / "missing_tr"), "--bootstrap-samples", "50", "--seed", "42"])
            self.assertEqual(rc, 2)
            with self.assertRaises(IsolationViolationError):
                analyze_j013_group(group_name="dev_near51", run_dir=root / "author494_forbidden")

    def test_parity_with_far_group_item92_and_bootstrap(self) -> None:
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
            self.assertEqual(ours["valid_only_half_split"], orig["s3_spread_and_half_split"]["valid_only_half_split"])
            self.assertEqual(ours["full8_with_baseline_fallback_half_split"], orig["s3_spread_and_half_split"]["full8_with_baseline_fallback_half_split"])


if __name__ == "__main__":
    unittest.main()
