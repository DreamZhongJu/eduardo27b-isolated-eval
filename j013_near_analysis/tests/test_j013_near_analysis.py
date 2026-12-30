"""Comprehensive synthetic tests for j013_near_analysis (all 5 items + parity + CLI + safety)."""
from __future__ import annotations

import json
import os
import stat
import subprocess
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


def _mk_ex16(n_correct: int, *, unknown_idx: Optional[int] = None, bad_idx: bool = False) -> Dict[str, Any]:
    atts = []
    for i in range(16):
        ai = 99 if (bad_idx and i == 0) else i
        if unknown_idx is not None and i == unknown_idx:
            atts.append({
                "attempt_idx": ai, "choice_index": i, "status": "unknown",
                "is_correct": None, "reason": "judge_returned_null",
                "truncated": False, "extracted_answer": "",
            })
        else:
            ic = i < n_correct
            atts.append({
                "attempt_idx": ai, "choice_index": i, "status": "ok",
                "is_correct": ic, "reason": "rule_match" if ic else "rule_mismatch",
                "truncated": False, "extracted_answer": "1" if ic else "999",
            })
    return {
        "selection": {"all_correct": (n_correct == 16 and unknown_idx is None and not bad_idx), "correct_count": n_correct},
        "attempts": atts,
    }


def _mk_hw_atts(
    sid: str,
    hid: str,
    arm: str,
    flags: List[Tuple[str, Optional[bool], str, bool]],
    *,
    scramble: bool = False,
) -> List[Dict[str, Any]]:
    rows = []
    for ci, (st, ic, rsn, trunc) in enumerate(flags):
        rows.append({
            "source_id": sid,
            "homework_id": hid,
            "arm": arm,
            "attempt_idx": ci,
            "choice_index": ci,
            "status": st,
            "is_correct": ic,
            "reason": rsn,
            "truncated": trunc,
        })
    if scramble:
        rows = list(reversed(rows))
    return rows


def _mk_old_hw_problem(
    sid: str,
    hid: str,
    *,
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
) -> Dict[str, Any]:
    ex_obj = _mk_ex16(16 if all16 else ex_corr_n, unknown_idx=ex_unknown_idx)
    ex_obj["source_id"] = sid
    ref_obj = {
        "source_id": sid,
        "example_problem": ex_prob,
        "verified": True,
        "source": "t042_verified_refs",
        "ref_solution_visible": ref_sol,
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
    e_null_sum = 0
    e_att_sum = 0
    d_lows: List[float] = []
    d_highs: List[float] = []
    trunc_sum = sum(1 for x in b_flags if x[3])
    plan_sum = 8

    for k in range(8):
        is_v = (not all16) and bool(valid_mask[k])
        dt = (diag_texts[k] if diag_texts else f"Unique diagnostic note {sid} slot {k}.") if is_v else ""
        et = (expl_texts[k] if expl_texts else f"Review the key algebra manipulation carefully for slot {k}.") if is_v else ""
        if not all16:
            tcs.append({
                "source_id": sid,
                "slot_idx": k,
                "choice_index": k,
                "valid": is_v,
                "technical_failure": False,
                "diagnosis": dt,
                "explanation": et,
            })
        if all16:
            slot_scores.append(base_acc)
            slot_modes.append("all16_baseline")
            d_lows.append(0.0)
            d_highs.append(0.0)
        elif not is_v:
            slot_scores.append(base_acc)
            slot_modes.append("invalid_baseline_fallback")
            d_lows.append(0.0)
            d_highs.append(0.0)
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
            e_null_sum += s_null
            e_att_sum += 8
            trunc_sum += sum(1 for x in s_flags if x[3])
            plan_sum += 8
            sc = sum(1 for v in s_ok if v) / len(s_ok)
            s_lo = sum(1 for v in s_ok if v) / 8.0
            s_hi = (sum(1 for v in s_ok if v) + s_null) / 8.0
            slot_scores.append(sc)
            slot_modes.append("valid_evaluated")
            d_lows.append(s_lo - b_hi)
            d_highs.append(s_hi - b_lo)

    mean8 = (sum(float(x) for x in slot_scores) / 8.0) if complete else None
    he_row = {
        "source_id": sid,
        "homework_id": hid,
        "homework_problem": hw_prob,
        "homework_answer": hw_ans,
        "all_correct_16_fallback": all16,
        "complete": complete,
        "base_acc": base_acc if complete else None,
        "mean8_acc": mean8,
        "delta_low_pp": (sum(d_lows) / 8.0 * 100.0) if complete else None,
        "delta_high_pp": (sum(d_highs) / 8.0 * 100.0) if complete else None,
        "base_null_count": b_null_n,
        "base_actual_attempts": 8,
        "expl_null_count": e_null_sum,
        "expl_actual_attempts": e_att_sum,
        "slot_scores": slot_scores if complete else [None] * 8,
        "slot_modes": slot_modes,
        "invalid_fallback_slots": sum(1 for m in slot_modes if m == "invalid_baseline_fallback"),
        "total_teacher_slots": 0 if all16 else 8,
        "truncated_attempts": trunc_sum,
        "planned_attempts": plan_sum,
    }
    manifest_row = {
        "source_id": sid,
        "variant_id": hid,
        "example": ex_prob,
        "example_solution": ref_sol,
        "example_answer": ex_ans,
        "homework": hw_prob,
        "homework_solution": hw_sol,
        "homework_answer": hw_ans,
    }
    return {"ref": ref_obj, "ex": ex_obj, "tc": tcs, "he": he_row, "ha": ha, "manifest": manifest_row}


def _dump_run(run_dir: Path, items: List[Dict[str, Any]]) -> None:
    _write_jsonl(run_dir / "ref_solutions.jsonl", [x["ref"] for x in items])
    _write_jsonl(run_dir / "example_attempts.jsonl", [x["ex"] for x in items])
    _write_jsonl(run_dir / "teacher_candidates.jsonl", [c for x in items for c in x["tc"]])
    _write_jsonl(run_dir / "old_hw_eval.jsonl", [x["he"] for x in items])
    _write_jsonl(run_dir / "old_hw_attempts.jsonl", [a for x in items for a in x["ha"]])


class TestJ013NearAnalysis(unittest.TestCase):
    def test_item5_leak_categories_mutually_exclusive(self) -> None:
        base_ex_p = "Find the area of a rectangle with length 10 and width 3."
        base_ex_s = "Multiply length 10 by width 3 to get \\boxed{30}."
        base_ex_a = "30"
        hw_p = "A rectangular garden has perimeter forty eight and width nine."
        hw_s = "Half of forty eight is twenty four; subtracting nine gives fifteen so the answer is 15."
        hw_a = "15"

        # 1. uncheckable
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="", hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "uncheckable",
        )
        # 2. confirmed_leak via boxed non-example answer
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="Double check your arithmetic and finish with \\boxed{15}.",
                hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "confirmed_leak",
        )
        # 3. confirmed_leak via hw ref + exact answer
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="For the homework problem, you will end up with 15.",
                hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "confirmed_leak",
        )
        # 4. confirmed_leak via verbatim homework restatement
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="Remember that a rectangular garden has perimeter forty eight and width nine so divide carefully.",
                hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "confirmed_leak",
        )
        # 5. confirmed_leak via verbatim homework solution
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="Look: half of forty eight is twenty four; subtracting nine gives fifteen so stop early.",
                hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "confirmed_leak",
        )
        # 6. in_example_already (boxed matches example answer 30)
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="Here we get \\boxed{30}.",
                hw_problem="Compute another value carefully.", hw_answer="30", hw_solution="",
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "in_example_already",
        )
        # 7. number_coincidence (NOT a leak!)
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="Think about splitting into 15 equal conceptual pieces when practicing.",
                hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "number_coincidence",
        )
        # 8. suspect_uncertain (moderate overlap or hw_ref + number)
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="Watch the units in the next problem involving 48.",
                hw_problem="Compute 48 divided by 3.", hw_answer="16", hw_solution="",
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "suspect_uncertain",
        )
        # 9. clean_no_hit
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="Always verify the sign change before moving a term across the equals sign.",
                hw_problem=hw_p, hw_answer=hw_a, hw_solution=hw_s,
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "clean_no_hit",
        )
        # 10. regression: bare 'equals' with 3-digit number must NOT false-positive
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="In the example, 5 times 25 equals 125 when checking the product.",
                hw_problem="Compute another value.", hw_answer="125", hw_solution="",
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "number_coincidence",
        )
        # 11. regression: fraction boundary '15/2' must NOT match '15/20'
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="The answer is NOT 15/20 in this case.",
                hw_problem="Compute ratio.", hw_answer="15/2", hw_solution="",
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "clean_no_hit",
        )
        # 12. regression: hw_answer wrapped in \boxed{...} must still trigger confirmed_leak
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="So we finish with \\boxed{15}.",
                hw_problem=hw_p, hw_answer="\\boxed{15}", hw_solution=hw_s,
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "confirmed_leak",
        )
        # 13. regression: single-digit hw_answer with hw_ref (no explicit answer phrase) -> suspect_uncertain, NOT confirmed_leak
        self.assertEqual(
            _classify_leak_one_pair(
                explanation="In the second problem, remember to divide by 3 first.",
                hw_problem="Divide 9 by 3.", hw_answer="3", hw_solution="",
                ex_problem=base_ex_p, ex_solution=base_ex_s, ex_answer=base_ex_a,
            )["category"],
            "suspect_uncertain",
        )

    def test_cross_hw_skipped_tech_fail_marks_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            p1 = _mk_old_hw_problem(
                "p1", "vn1",
                base_corr_flags=[False] * 8,
                slot_corr_matrix=[[True] * 8 for _ in range(8)],
                valid_mask=[True] * 8,
                ex_corr_n=5,
            )
            near_dir = root / "near"
            _dump_run(near_dir, [p1])
            m_path = root / "m.jsonl"
            _write_jsonl(m_path, [{**p1["manifest"], "judge_label": "A", "prefilter_hit": False}])
            cross_dir = root / "cross_tf"
            _write_jsonl(cross_dir / "ref_solutions.jsonl", [p1["ref"]])
            _write_jsonl(cross_dir / "example_attempts.jsonl", [p1["ex"]])
            _write_jsonl(cross_dir / "teacher_candidates.jsonl", p1["tc"])
            hw1_det = {"standard_solution": {"score_is_complete": True, "score": 0.5}}
            hw2_det = {"standard_solution": {"score_is_complete": True, "score": 0.5}}
            for k in range(8):
                hw1_det[str(k)] = {"skipped_tech_fail": True, "score_is_complete": False, "score": None} if k == 0 else {"score_is_complete": True, "score": 0.75}
                hw2_det[str(k)] = {"score_is_complete": True, "score": 0.25}
            sv = {str(k): (k != 0) for k in range(8)}
            _write_jsonl(cross_dir / "homework_eval.jsonl", [{
                "source_id": "p1",
                "slot_valid": sv,
                "homework_meta": {"hw1": {"homework_id": "c1"}, "hw2": {"homework_id": "c2"}},
                "detail": {"hw1": hw1_det, "hw2": hw2_det},
            }])
            res = analyze_j013_group(
                group_name="train_near140", run_dir=near_dir, manifest_jsonl=m_path,
                cross_hw_dirs=[cross_dir], bootstrap_samples=100, seed=42,
            )
            cw = res["item3_same_problem_near_vs_other"]["vs_cross_hw_separate"][0]["AB_combined"]
            self.assertEqual(cw["overlap_n"], 0)
            self.assertEqual(cw["other_incomplete_overlap_n"], 1)

    def test_all_five_items_end_to_end_and_author89_no_fake_ab(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            # p1: A, ex 3/16 (tier 0-4), base 0/8 (all_wrong), slot 0 has confirmed_leak, slot 7 invalid fallback
            p1 = _mk_old_hw_problem(
                "p1", "v1",
                base_corr_flags=[False] * 8,
                slot_corr_matrix=[[True] * 8] + [[True, False] * 4 for _ in range(6)] + [[False] * 8],
                valid_mask=[True] * 7 + [False],
                ex_corr_n=3,
                expl_texts=[
                    "For the homework problem, you get \\boxed{15}.",
                    "Review carefully how perimeter relates to sides.",
                    "Think about 15 conceptual markers only.",
                    "Watch the units in the next problem with 48.",
                    "Always isolate the unknown cleanly.",
                    "Double check subtraction steps.",
                    "Verify the final equation holds.",
                    "",
                ],
                hw_prob="Find side length when perimeter is 48 and width is 9.",
                hw_ans="15",
                scramble_ci=True,
                slot_null_pos=(1, 0),
                trunc_base_idx=0,
            )
            # p2: B, ex 8/16 (tier 5-11), base 4/8, ONLY 1 valid slot (which is confirmed_leak -> drops BOTH sides!)
            p2 = _mk_old_hw_problem(
                "p2", "v2",
                base_corr_flags=[True, True, True, True, False, False, False, False],
                slot_corr_matrix=[[True] * 8] + [[False] * 8 for _ in range(7)],
                valid_mask=[True] + [False] * 7,
                ex_corr_n=8,
                expl_texts=["The homework answer is clearly \\boxed{99}."] + [""] * 7,
                hw_prob="Special unique homework problem two asking for ninety nine.",
                hw_ans="99",
            )
            # p3: prefilter, ex 16/16 (all16 fallback), base 8/8 (all_right)
            p3 = _mk_old_hw_problem(
                "p3", "v3",
                base_corr_flags=[True] * 8,
                slot_corr_matrix=[[True] * 8] * 8,
                valid_mask=[True] * 8,
                ex_corr_n=16,
                all16=True,
                hw_prob="Easy prefilter homework three.",
                hw_ans="21",
            )
            # p4: A, ex 10/16 BUT 1 unknown attempt -> example_unjudged! Also label conflict (manifest B, ledger A)
            p4 = _mk_old_hw_problem(
                "p4", "v4",
                base_corr_flags=[True, False] * 4,
                slot_corr_matrix=[[True, True, False, False, True, False, True, False] for _ in range(8)],
                valid_mask=[True] * 8,
                ex_corr_n=10,
                ex_unknown_idx=5,
                hw_prob="Problem four with unjudged example attempt.",
                hw_ans="42",
                base_null_idx=2,
            )

            near_dir = root / "dev_near"
            _dump_run(near_dir, [p1, p2, p3, p4])
            manifest_rows = [
                {**p1["manifest"], "judge_label": "A", "prefilter_hit": False},
                {**p2["manifest"], "judge_label": "B", "prefilter_hit": False},
                {**p3["manifest"], "judge_label": "prefilter_dropped", "prefilter_hit": True},
                {**p4["manifest"], "judge_label": "B", "prefilter_hit": False},  # conflicts with ledger A!
            ]
            ledger_rows = [
                {"source_id": "p1", "variant_id": "v1", "outcome": "A", "prefilter_hit": False},
                {"source_id": "p2", "variant_id": "v2", "outcome": "B", "prefilter_hit": False},
                {"source_id": "p3", "variant_id": "v3", "outcome": "prefilter_dropped", "prefilter_hit": True},
                {"source_id": "p4", "variant_id": "v4", "outcome": "A", "prefilter_hit": False},
            ]
            m_path = root / "near_manifest.jsonl"
            l_path = root / "near_ledger.jsonl"
            _write_jsonl(m_path, manifest_rows)
            _write_jsonl(l_path, ledger_rows)

            # Far dir overlaps on p1 (exact same source) and p2 (modified ref_solution -> mismatch!)
            p1_far = _mk_old_hw_problem(
                "p1", "vf1",
                base_corr_flags=[True, False, False, False, False, False, False, False],
                slot_corr_matrix=[[False] * 8 for _ in range(8)],
                valid_mask=[True] * 7 + [False],
                ex_corr_n=3,
                expl_texts=[
                    "For the homework problem, you get \\boxed{15}.",
                    "Review carefully how perimeter relates to sides.",
                    "Think about 15 conceptual markers only.",
                    "Watch the units in the next problem with 48.",
                    "Always isolate the unknown cleanly.",
                    "Double check subtraction steps.",
                    "Verify the final equation holds.",
                    "",
                ],
                hw_prob="Distant transfer problem one.",
                hw_ans="77",
            )
            p2_far = _mk_old_hw_problem(
                "p2", "vf2",
                base_corr_flags=[False] * 8,
                slot_corr_matrix=[[True] * 8 for _ in range(8)],
                valid_mask=[True] + [False] * 7,
                ex_corr_n=8,
                ref_sol="DIFFERENT REF SOLUTION SHOULD FLAG MISMATCH.",
                hw_prob="Distant transfer problem two.",
                hw_ans="88",
            )
            far_dir = root / "dev_far"
            _dump_run(far_dir, [p1_far, p2_far])

            res = analyze_j013_group(
                group_name="dev_near51",
                run_dir=near_dir,
                manifest_jsonl=m_path,
                judge_ledger_jsonl=l_path,
                far_run_dir=far_dir,
                bootstrap_samples=200,
                seed=42,
            )
            # Item 1 assertions
            i1 = res["item1_by_label"]
            self.assertEqual(i1["label_conflict_n"], 1)
            self.assertEqual(i1["rows"]["A"]["n_problems"], 2)  # p1, p4 (ledger wins)
            self.assertEqual(i1["rows"]["B"]["n_problems"], 1)  # p2
            self.assertEqual(i1["rows"]["AB_combined"]["n_problems"], 3)
            self.assertEqual(i1["rows"]["prefilter"]["n_problems"], 1)
            self.assertEqual(i1["rows"]["prefilter"]["all_correct_16_problems"], 1)
            self.assertEqual(i1["rows"]["missing_label"]["n_problems"], 0)
            # Verify raw text never leaked
            serialized = json.dumps(res, ensure_ascii=False)
            self.assertNotIn("Special unique homework problem two", serialized)
            self.assertNotIn("For the homework problem, you get", serialized)

            # Item 2 assertions
            i2_ab = res["item2_by_ex16_tier"]["AB_combined"]["tiers"]
            self.assertEqual(i2_ab["0-4"]["n_problems"], 1)
            self.assertEqual(i2_ab["0-4"]["base_all_wrong_8_problems"], 1)
            self.assertEqual(i2_ab["5-11"]["n_problems"], 1)
            self.assertEqual(i2_ab["example_unjudged"]["n_problems"], 1)  # p4
            self.assertEqual(i2_ab["example_unjudged"]["base_null_problems"], 1)
            i2_pre = res["item2_by_ex16_tier"]["prefilter"]["tiers"]
            self.assertEqual(i2_pre["12-16"]["n_problems"], 1)
            self.assertEqual(i2_pre["12-16"]["base_all_right_8_problems"], 1)

            # Item 3 assertions
            i3 = res["item3_same_problem_near_vs_other"]["vs_far_AB_combined"]
            self.assertEqual(i3["overlap_n"], 2)
            self.assertEqual(i3["same_source_all_4_ok_n"], 1)  # only p1
            self.assertEqual(i3["ref_mismatch_n"], 1)  # p2
            self.assertEqual(i3["same_source_strict"]["n_problems"], 1)

            # Item 4 assertions
            i4 = res["item4_spread_and_half_split"]["all"]
            self.assertEqual(i4["all16_excluded_n"], 1)  # p3
            self.assertEqual(i4["bad_choice_index_count"], 0)

            # Item 5 assertions (denominator reconciliation + empty hw dropped on both sides!)
            i5_ab = res["item5_leak_screen"]["AB_combined"]
            cats = i5_ab["category_counts"]
            self.assertEqual(sum(cats.values()), i5_ab["total_valid_hw_slot_pairs"])
            self.assertEqual(cats["confirmed_leak"], 2)  # p1 slot 0 + p2 slot 0
            self.assertEqual(cats["number_coincidence"], 1)  # p1 slot 2
            self.assertEqual(cats["suspect_uncertain"], 1)  # p1 slot 3
            rc_c = i5_ab["recompute_drop_confirmed"]
            self.assertEqual(rc_c["removed_valid_slots_n"], 2)
            self.assertEqual(rc_c["dropped_empty_valid_only_hws"], 1)  # p2 dropped!
            self.assertEqual(rc_c["valid_only_after"]["n_problems"], 2)  # p1, p4
            rc_cs = i5_ab["recompute_drop_confirmed_and_suspect"]
            self.assertEqual(rc_cs["removed_valid_slots_n"], 3)

            # Author89 with aggregate-only calib_summary.json -> MUST NOT fake A/B!
            auth_dir = root / "dev_auth"
            _dump_run(auth_dir, [p1])
            calib_p = root / "calib_summary.json"
            _write_json(calib_p, {"prompt_version": "v1", "calib_denom": 94, "author_dist": {"A": 85, "B": 1, "C": 2, "D": 1, "missing_solution": 5}})
            res_auth = analyze_j013_group(
                group_name="dev_author89",
                run_dir=auth_dir,
                calib_summary_json=calib_p,
                is_paper_group=True,
                bootstrap_samples=200,
                seed=42,
            )
            self.assertEqual(res_auth["item1_by_label"]["rows"]["AB_combined"]["n_problems"], 0)
            self.assertEqual(res_auth["item1_by_label"]["rows"]["missing_label"]["n_problems"], 1)
            self.assertEqual(res_auth["item1_by_label"]["calib_summary_author_dist"]["dist"]["C"], 2)
            self.assertIn("missing_label", res_auth["item5_leak_screen"])
            self.assertEqual(res_auth["item5_leak_screen"]["missing_label"]["total_valid_hw_slot_pairs"], 7)

            # Author89 WITH per-item ledger containing C -> truthfully placed in other_C!
            auth_led = root / "auth_ledger.jsonl"
            _write_jsonl(auth_led, [{"pair_id": "v1", "example_sid": "p1", "group": "author", "outcome": "C"}])
            res_auth2 = analyze_j013_group(
                group_name="dev_author89",
                run_dir=auth_dir,
                judge_ledger_jsonl=auth_led,
                is_paper_group=True,
                bootstrap_samples=200,
                seed=42,
            )
            self.assertEqual(res_auth2["item1_by_label"]["rows"]["AB_combined"]["n_problems"], 0)
            self.assertEqual(res_auth2["item1_by_label"]["other_label_rows"]["other_C"]["n_problems"], 1)

    def test_cross_hw_multi_hw_equal_weight_and_zero_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            p1 = _mk_old_hw_problem(
                "p1", "vn1",
                base_corr_flags=[False] * 8,
                slot_corr_matrix=[[True] * 8 for _ in range(8)],
                valid_mask=[True] * 8,
                ex_corr_n=5,
            )
            near_dir = root / "tr_near"
            _dump_run(near_dir, [p1])
            m_path = root / "tr_m.jsonl"
            l_path = root / "tr_l.jsonl"
            _write_jsonl(m_path, [{**p1["manifest"], "judge_label": "A", "prefilter_hit": False}])
            _write_jsonl(l_path, [{"source_id": "p1", "variant_id": "vn1", "outcome": "A", "prefilter_hit": False}])

            # Empty far dir -> overlap_n == 0
            far_dir = root / "tr_far"
            _dump_run(far_dir, [])

            # Cross-hw v20 schema dir with hw1 (base=0.5, all8=0.75) and hw2 (base=0.5, all8=0.25) -> mean base=0.5, mean expl=0.5, delta=0.0
            cross_dir = root / "cross_hw"
            _write_jsonl(cross_dir / "ref_solutions.jsonl", [p1["ref"]])
            _write_jsonl(cross_dir / "example_attempts.jsonl", [p1["ex"]])
            _write_jsonl(cross_dir / "teacher_candidates.jsonl", p1["tc"])
            hw1_det = {"standard_solution": {"score_is_complete": True, "score": 0.5}}
            hw2_det = {"standard_solution": {"score_is_complete": True, "score": 0.5}}
            for k in range(8):
                hw1_det[str(k)] = {"score_is_complete": True, "score": 0.75}
                hw2_det[str(k)] = {"score_is_complete": True, "score": 0.25}
            _write_jsonl(cross_dir / "homework_eval.jsonl", [{
                "source_id": "p1",
                "slot_valid": {str(k): True for k in range(8)},
                "homework_meta": {"hw1": {"homework_id": "c1"}, "hw2": {"homework_id": "c2"}},
                "detail": {"hw1": hw1_det, "hw2": hw2_det},
            }])

            res = analyze_j013_group(
                group_name="train_near140",
                run_dir=near_dir,
                manifest_jsonl=m_path,
                judge_ledger_jsonl=l_path,
                far_run_dir=far_dir,
                cross_hw_dirs=[cross_dir],
                bootstrap_samples=200,
                seed=42,
            )
            self.assertEqual(res["item3_same_problem_near_vs_other"]["vs_far_AB_combined"]["overlap_n"], 0)
            cw = res["item3_same_problem_near_vs_other"]["vs_cross_hw_separate"][0]["AB_combined"]
            self.assertEqual(cw["overlap_n"], 1)
            self.assertEqual(cw["same_source_all_4_ok_n"], 1)
            self.assertAlmostEqual(cw["other"]["delta_pp"], 0.0, places=6)
            self.assertAlmostEqual(cw["near"]["delta_pp"], 100.0, places=6)
            self.assertAlmostEqual(cw["near_minus_other_delta_pp"], 100.0, places=6)

    def test_incomplete_hw_withholds_delta(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            p1 = _mk_old_hw_problem(
                "p1", "v1",
                base_corr_flags=[True] * 8,
                slot_corr_matrix=[[True] * 8] * 8,
                valid_mask=[True] * 8,
                ex_corr_n=5,
                complete=False,
            )
            near_dir = root / "near"
            _dump_run(near_dir, [p1])
            m_path = root / "m.jsonl"
            _write_jsonl(m_path, [{**p1["manifest"], "judge_label": "A", "prefilter_hit": False}])
            res = analyze_j013_group(group_name="dev_near51", run_dir=near_dir, manifest_jsonl=m_path, bootstrap_samples=100, seed=42)
            row_a = res["item1_by_label"]["rows"]["A"]
            self.assertFalse(row_a["complete"])
            self.assertIsNone(row_a["delta_pp"])
            self.assertEqual(row_a["incomplete_homeworks"], 1)

    def test_parity_with_far_group_item92_and_selection_bootstrap(self) -> None:
        t093_root = Path.home() / "项目/数学迁移/代码与工作树/t093_error_explanation"
        if not t093_root.is_dir():
            self.skipTest("t093_error_explanation not present on host")
        sys.path.insert(0, str(t093_root))
        try:
            from tables_report.far_group_item92 import analyze_far_group_item92
            from t093_error_explanation.selection import paired_bootstrap_ci_pp as orig_bs
        finally:
            sys.path.remove(str(t093_root))

        diffs = [1.5, -2.0, 0.0, 4.25, -0.5, 3.0, 2.0, -1.25]
        self.assertEqual(
            paired_bootstrap_ci_pp(diffs, n_resamples=10000, seed=42),
            orig_bs(diffs, n_resamples=10000, seed=42),
        )

        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            items = [
                _mk_old_hw_problem(
                    "a1", "ha1",
                    base_corr_flags=[True, False, True, False, True, False, False, False],
                    slot_corr_matrix=[
                        [i < min(4, (k % 5)) for i in range(4)] + [i < min(4, ((k + 1) % 5)) for i in range(4)]
                        for k in range(8)
                    ],
                    valid_mask=[True] * 6 + [False, True],
                    ex_corr_n=6,
                    scramble_ci=True,
                    slot_null_pos=(0, 1),
                    trunc_base_idx=2,
                ),
                _mk_old_hw_problem(
                    "a2", "ha2",
                    base_corr_flags=[False] * 8,
                    slot_corr_matrix=[[False] * 8 for _ in range(8)],
                    valid_mask=[True] * 8,
                    ex_corr_n=2,
                ),
                _mk_old_hw_problem(
                    "a3", "ha3",
                    base_corr_flags=[True] * 8,
                    slot_corr_matrix=[[True] * 8 for _ in range(8)],
                    valid_mask=[True] * 8,
                    ex_corr_n=16,
                    all16=True,
                ),
            ]
            d = root / "parity_run"
            _dump_run(d, items)
            orig = analyze_far_group_item92(d)
            ours = analyze_j013_group(group_name="dev_near51", run_dir=d, bootstrap_samples=100, seed=42)["item4_spread_and_half_split"]["all"]
            self.assertEqual(ours["range_8slots"], orig["s3_spread_and_half_split"]["range_8slots"])
            self.assertEqual(ours["all16_excluded_n"], orig["s3_spread_and_half_split"]["all16_excluded_n"])
            self.assertEqual(ours["half_all_null_excluded_n"], orig["s3_spread_and_half_split"]["half_all_null_excluded_n"])
            self.assertEqual(ours["valid_only_half_split"], orig["s3_spread_and_half_split"]["valid_only_half_split"])
            self.assertEqual(
                ours["full8_with_baseline_fallback_half_split"],
                orig["s3_spread_and_half_split"]["full8_with_baseline_fallback_half_split"],
            )
            self.assertEqual(ours["truncation_by_side"]["baseline_truncated"], orig["s1_truncation_by_side"]["baseline_truncated"])
            self.assertEqual(ours["truncation_by_side"]["expl_truncated"], orig["s1_truncation_by_side"]["expl_truncated"])
            self.assertEqual(ours["raw_diag_expl_overlap_all_slots"]["max_chars"], orig["s4_raw_overlap_all_slots"]["max_chars"])
            self.assertEqual(ours["raw_diag_expl_overlap_all_slots"]["unmeasurable_missing_slots"], orig["s4_raw_overlap_all_slots"]["unmeasurable_missing_slots"])

    def test_cli_suite_missing_group_0600_and_test_path_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            root = Path(td_raw)
            p1 = _mk_old_hw_problem(
                "s1", "h1",
                base_corr_flags=[True] * 4 + [False] * 4,
                slot_corr_matrix=[[True] * 5 + [False] * 3 for _ in range(8)],
                valid_mask=[True] * 8,
                ex_corr_n=7,
            )
            near_dir = root / "dn"
            _dump_run(near_dir, [p1])
            out_json = root / "out" / "j013_out.json"
            missing_tr = root / "does_not_exist_train_near"
            rc = cli_main([
                "suite",
                "--dev-near-dir", str(near_dir),
                "--train-near-dir", str(missing_tr),
                "--bootstrap-samples", "100",
                "--seed", "42",
                "--out-json", str(out_json),
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(stat.S_IMODE(out_json.stat().st_mode), 0o600)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "partial_missing_groups")
            self.assertEqual(data["groups"]["train_near140"]["status"], "missing_run_dir")
            self.assertIsNone(data["groups"]["train_near140"]["item1_by_label"])
            # Refuse overwrite
            with self.assertRaises(FileExistsError):
                cli_main(["suite", "--dev-near-dir", str(near_dir), "--out-json", str(out_json)])
            # Refuse test-set path
            with self.assertRaises(IsolationViolationError):
                analyze_j013_group(group_name="dev_near51", run_dir=root / "author494_eval")


if __name__ == "__main__":
    unittest.main()
