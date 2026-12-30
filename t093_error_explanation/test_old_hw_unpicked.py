"""Unit & real-CLI tests for items 42 & 51 old-homework near/far unpicked evaluation."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from t093_error_explanation.cli import _SyntheticStudentBackend, _SyntheticTeacherBackend, _synthetic_rule_verify
from t093_error_explanation.clients import simple_whitespace_token_counter
from t093_error_explanation.grading import HybridMathGrader
from t093_error_explanation.old_hw_cli import load_j001_old_hw_rows
from t093_error_explanation.old_hw_unpicked_eval import (
    LOW_FAR_N_NOTE,
    classify_old_hw_cell,
    run_old_hw_unpicked_eval,
)


class _ShortStudent:
    async def chat_n(self, *, n=8, **kwargs):
        return [{"content": "\\boxed{99}", "finish_reason": "stop"}] * max(0, int(n) - 1)


class TestOldHwUnpickedItems42And51(unittest.TestCase):
    def test_classification_prefilter_split_and_strict_loader(self) -> None:
        self.assertEqual(classify_old_hw_cell({"grade_label": "A", "source_type": "self_built"}), ("near", "near_self_built"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "A", "source_type": "self_built", "prefilter_hit": True}), ("near_prefilter", "near_self_prefilter"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "PREFILTER_AB", "source_type": "self_built"}), ("near_prefilter", "near_self_prefilter"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "C", "source_type": "self_built"}), ("far", "far"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "E", "source_type": "self_built"}), ("irrelevant", "irrelevant_E"))
        self.assertEqual(classify_old_hw_cell({"grade_label": "C", "source_type": "author_paper", "force_near_author_paper": True}), ("near", "near_author_paper"))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            bad = td / "bad.jsonl"
            bad.write_text(json.dumps({"source_id": "s1", "example": "e", "example_answer": "1", "homework": "h", "homework_answer": "2"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_j001_old_hw_rows(bad, split_name="dev")

            dup = td / "dup.jsonl"
            row = {"source_id": "s1", "variant_id": "v1", "example": "e", "example_answer": "1", "homework": "h", "homework_answer": "2"}
            dup.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_j001_old_hw_rows(dup, split_name="dev")

    def test_incomplete_returns_rc4_and_never_done(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp) / "inc_run"
            rows = [{
                "source_id": "d1", "split": "dev", "source_problem": "ex", "source_answer": "42",
                "ref_solution": "Step 1: 42. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused",
                "homeworks": [{"homework_id": "h1", "problem": "pf", "answer": "99", "grade_label": "C", "source_type": "self_built"}],
            }]
            res = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=rows, split_name="dev", run_dir=rd,
                teacher_backend=_SyntheticTeacherBackend(), student_backend=_ShortStudent(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter, bootstrap_samples=50,
            ))
            self.assertEqual(res["status"], "OLD_HW_UNPICKED_INCOMPLETE")
            self.assertEqual(res["rc"], 4)
            far_row = next(r for r in res["rows"] if r["cell"] == "far")
            self.assertFalse(far_row["complete"])
            self.assertIsNone(far_row["delta_pp"])

    def test_real_cli_end_to_end_and_cross_file_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            f1, f2 = td / "dev_author.jsonl", td / "dev_self.jsonl"
            f1.write_text(json.dumps({
                "source_id": "d1", "pair_id": "ap1",
                "example": "ex", "example_answer": "42", "example_solution": "Step 1: 42. \\boxed{42}",
                "homework": "hw_ap", "homework_answer": "99", "homework_solution": "sol",
            }) + "\n", encoding="utf-8")
            f2.write_text(json.dumps({
                "source_id": "d1", "variant_id": "sb_far", "grade_label": "C", "origin": "self_generated",
                "example": "ex", "example_answer": "42", "example_solution": "Step 1: 42. \\boxed{42}",
                "homework": "hw_far", "homework_answer": "99", "homework_solution": "sol",
            }) + "\n" + json.dumps({
                "source_id": "d1", "variant_id": "sb_pre", "prefilter_hit": True, "origin": "self_generated",
                "example": "ex", "example_answer": "42", "example_solution": "Step 1: 42. \\boxed{42}",
                "homework": "hw_pre", "homework_answer": "99", "homework_solution": "sol",
            }) + "\n", encoding="utf-8")

            p_bad = subprocess.run(
                [sys.executable, "-B", "-m", "t093_error_explanation.old_hw_cli", "--records", str(f1), "--split", "dev", "--run-dir", str(td / "r_bad"), "--teacher-url", "http://127.0.0.1:1/v1", "--student-url", "http://127.0.0.1:2/v1", "--judge-url", "http://127.0.0.1:3/v1"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_bad.returncode, 0)
            self.assertIn("tokenizer-path", p_bad.stderr)

            r1_dir, r2_dir = td / "r1", td / "r2"
            p1 = subprocess.run(
                [sys.executable, "-B", "-m", "t093_error_explanation.old_hw_cli", "--records", str(f1), "--split", "dev", "--force-near-author-paper", "--run-dir", str(r1_dir), "--synthetic-backend", "--bootstrap-samples", "50"],
                capture_output=True, text=True,
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stderr)
            self.assertIn("status: OLD_HW_UNPICKED_DONE", p1.stdout)
            self.assertIn("row_near_author_paper:", p1.stdout)

            p2 = subprocess.run(
                [sys.executable, "-B", "-m", "t093_error_explanation.old_hw_cli", "--records", str(f2), "--split", "dev", "--reuse-example-teacher-dir", str(r1_dir), "--run-dir", str(r2_dir), "--synthetic-backend", "--bootstrap-samples", "50"],
                capture_output=True, text=True,
            )
            self.assertEqual(p2.returncode, 0, msg=p2.stderr)
            self.assertIn("problems_reused_from_cache: 1", p2.stdout)
            s2 = json.loads((r2_dir / "summary.json").read_text(encoding="utf-8"))
            by_c = {r["cell"]: r for r in s2["rows"]}
            self.assertTrue(by_c["far"]["complete"])
            self.assertEqual(by_c["far"]["note"], LOW_FAR_N_NOTE)
            self.assertTrue(by_c["near_self_prefilter"]["complete"])
            self.assertEqual(by_c["near_self_built"]["n_problems"], 0)


    def test_item51_cached_skip_and_unverified_ref_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # #2: unverified example_solution without key/flag must NOT be marked verified
            f_unv = td / "unv.jsonl"
            f_unv.write_text(json.dumps({"source_id": "u1", "variant_id": "v1", "example": "e", "example_answer": "1", "example_solution": "unverified", "homework": "h", "homework_answer": "2"}) + "\n", encoding="utf-8")
            rows_u = load_j001_old_hw_rows(f_unv, split_name="dev")
            self.assertFalse(rows_u[0]["ref_solution_verified"])
            # With explicit example_solution_key -> verified True
            f_ver = td / "ver.jsonl"
            f_ver.write_text(json.dumps({"source_id": "u1", "variant_id": "v1", "example": "e", "example_answer": "1", "example_solution": "verified", "example_solution_key": "k1", "homework": "h", "homework_answer": "2"}) + "\n", encoding="utf-8")
            rows_v = load_j001_old_hw_rows(f_ver, split_name="dev")
            self.assertTrue(rows_v[0]["ref_solution_verified"])
            # #1: cached all_correct_16 with NO teacher_candidates must still reuse cache (0 student calls!)
            cache_d = td / "cache"
            cache_d.mkdir()
            (cache_d / "summary.json").write_text(json.dumps({"split": "dev", "cap_mode": "default", "length_hint_enabled": False}), encoding="utf-8")
            (cache_d / "ref_solutions.jsonl").write_text(json.dumps({"source_id": "d1", "verified": True, "ref_solution_visible": "Step 1: 42."}) + "\n", encoding="utf-8")
            (cache_d / "example_attempts.jsonl").write_text(json.dumps({"source_id": "d1", "selection": {"all_correct": True, "has_usable_wrong": False, "incomplete_or_failed": False}, "selected_attempts": []}) + "\n", encoding="utf-8")
            (cache_d / "teacher_candidates.jsonl").write_text("", encoding="utf-8")
            res = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=[{"source_id": "d1", "split": "dev", "source_problem": "ex", "source_answer": "42", "homeworks": [{"homework_id": "h1", "problem": "p", "answer": "99", "grade_label": "C", "source_type": "self_built"}]}],
                split_name="dev", run_dir=td / "r_re", reuse_example_teacher_dir=cache_d,
                teacher_backend=_SyntheticTeacherBackend(), student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter, bootstrap_samples=50,
            ))
            self.assertEqual(res["status"], "OLD_HW_UNPICKED_DONE")
            self.assertEqual(res["total_calls"], 8)  # item 60: baseline 8x only, zero teacher calls!
            self.assertEqual(res["problems_reused_from_cache"], 1)
            self.assertEqual(res["problems_all_correct_16"], 1)
            far_r = next(r for r in res["rows"] if r["cell"] == "far")
            self.assertTrue(far_r["complete"])
            self.assertEqual(far_r["n_problems"], 1)
            self.assertEqual(far_r["delta_pp"], 0.0)


    def test_v10_item60_exam_fallback_prefilter_conflict_and_exact_concurrency(self) -> None:
        from t093_error_explanation.isolation import validate_teacher_candidate
        from t093_error_explanation.old_hw_unpicked_eval import aggregate_old_hw_cells

        # 1) Tokenizer exception -> technical_failure=True (never real invalid fallback or 0.0)
        def _boom(_t):
            raise RuntimeError("tok_boom")
        vt = validate_teacher_candidate(
            raw_content="<diagnosis>d</diagnosis>\n<explanation>e</explanation>",
            ref_visible_tokens=100,
            count_tokens_fn=_boom,
        )
        self.assertFalse(vt["valid"])
        self.assertTrue(vt["technical_failure"])
        self.assertIn("explanation_token_count_unavailable", vt["reasons"])

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 2) inbox40 judge_label + prefilter_dropped + verified_refs_path + external override conflict
            f_in = td / "train_near.jsonl"
            f_in.write_text(
                json.dumps({"source_id": "t1", "variant_id": "v1", "judge_label": "A", "origin": "self_generated", "split": "train", "example": "e", "example_answer": "42", "example_solution": "s \\boxed{42}", "homework": "h1", "homework_answer": "99", "homework_solution": "hs"}) + "\n"
                + json.dumps({"source_id": "t2", "variant_id": "v2", "judge_label": "prefilter_dropped", "origin": "self_generated", "split": "train", "example": "e", "example_answer": "42", "example_solution": "s \\boxed{42}", "homework": "h2", "homework_answer": "99", "homework_solution": "hs"}) + "\n",
                encoding="utf-8",
            )
            f_vr = td / "refs.jsonl"
            f_vr.write_text(json.dumps({"source_id": "t1", "verified": True, "ref_solution": "s \\boxed{42}"}) + "\n", encoding="utf-8")
            rows = load_j001_old_hw_rows(f_in, split_name="train", verified_refs_path=f_vr)
            by_s = {r["source_id"]: r for r in rows}
            self.assertTrue(by_s["t1"]["ref_solution_verified"])
            self.assertFalse(by_s["t2"]["ref_solution_verified"])
            self.assertEqual(classify_old_hw_cell(by_s["t1"]["homeworks"][0]), ("near", "near_self_built"))
            self.assertEqual(classify_old_hw_cell(by_s["t2"]["homeworks"][0]), ("near_prefilter", "near_self_prefilter"))

            # External judge_labels overriding prefilter_dropped with A must raise ValueError
            f_jl = td / "ext_jl.jsonl"
            f_jl.write_text(json.dumps({"source_id": "t2", "variant_id": "v2", "grade_label": "A"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_j001_old_hw_rows(f_in, split_name="train", judge_labels_path=f_jl)

            # 3) Partial/duplicate teacher cache raises ValueError instead of resampling
            bad_cache = td / "bad_cache"
            bad_cache.mkdir()
            (bad_cache / "summary.json").write_text(json.dumps({"split": "dev", "cap_mode": "default", "length_hint_enabled": False}), encoding="utf-8")
            (bad_cache / "ref_solutions.jsonl").write_text(json.dumps({"source_id": "d1", "verified": True, "ref_solution_visible": "Step 1: 42."}) + "\n", encoding="utf-8")
            (bad_cache / "example_attempts.jsonl").write_text(json.dumps({"source_id": "d1", "selection": {"all_correct": False, "has_usable_wrong": True, "incomplete_or_failed": False}, "selected_attempts": [{"text": "w"}]}) + "\n", encoding="utf-8")
            (bad_cache / "teacher_candidates.jsonl").write_text(json.dumps({"source_id": "d1", "slot_idx": 0, "valid": True, "explanation": "e"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                asyncio.run(run_old_hw_unpicked_eval(
                    problem_rows=[{"source_id": "d1", "split": "dev", "source_problem": "ex", "source_answer": "42", "homeworks": [{"homework_id": "h1", "problem": "p", "answer": "99", "grade_label": "C", "source_type": "self_built"}]}],
                    split_name="dev", run_dir=td / "r_bad_ts", reuse_example_teacher_dir=bad_cache,
                    teacher_backend=_SyntheticTeacherBackend(), student_backend=_SyntheticStudentBackend(),
                    grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                    count_tokens_fn=simple_whitespace_token_counter, bootstrap_samples=50,
                ))

            # 4) Concurrent N=2 run: EXACT O(N) counts + item 60 invalid slot falls back to base_acc (NOT 0.0!)
            r_conc = td / "r_conc"
            res_c = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=[
                    {"source_id": "c1", "split": "dev", "source_problem": "ex", "source_answer": "42", "ref_solution": "s \\boxed{42}", "ref_solution_verified": True, "homeworks": [{"homework_id": "h1", "problem": "p", "answer": "99", "grade_label": "C", "source_type": "self_built"}]},
                    {"source_id": "c2", "split": "dev", "source_problem": "ex", "source_answer": "42", "ref_solution": "s \\boxed{42}", "ref_solution_verified": True, "homeworks": [{"homework_id": "h2", "problem": "p", "answer": "99", "grade_label": "D", "source_type": "self_built"}]},
                ],
                split_name="dev", run_dir=r_conc, concurrency=2,
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=True),
                student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter, bootstrap_samples=50,
            ))
            self.assertEqual(res_c["status"], "OLD_HW_UNPICKED_DONE")
            hw_lines = (r_conc / "old_hw_eval.jsonl").read_text(encoding="utf-8").splitlines()
            ref_lines = (r_conc / "ref_solutions.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(hw_lines), 2)
            self.assertEqual(len(ref_lines), 2)
            self.assertTrue((r_conc / "old_hw_attempts.jsonl").is_file())
            far_c = next(r for r in res_c["rows"] if r["cell"] == "far")
            self.assertEqual(far_c["n_homeworks"], 2)
            self.assertEqual(far_c["invalid_fallback_slots"], 2)
            self.assertEqual(far_c["total_teacher_slots"], 16)
            for ln in hw_lines:
                rec = json.loads(ln)
                # slot 0 was invalid -> MUST equal base_acc, NOT 0.0!
                self.assertEqual(rec["slot_scores"][0], rec["base_acc"])
                self.assertEqual(rec["slot_modes"][0], "invalid_baseline_fallback")

            # 5) Real tech failure (tokenizer boom on valid-looking slot) MUST return rc=4, NEVER fallback!
            r_tf = td / "r_tf"
            res_tf = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=[{"source_id": "tf1", "split": "dev", "source_problem": "ex", "source_answer": "42", "ref_solution": "s \\boxed{42}", "ref_solution_verified": True, "homeworks": [{"homework_id": "h1", "problem": "p", "answer": "99", "grade_label": "C", "source_type": "self_built"}]}],
                split_name="dev", run_dir=r_tf,
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=False),
                student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=(lambda t: (_boom(t) if "SLOT_TAG_0" in t else len(t.split()))),
                bootstrap_samples=50,
            ))
            self.assertEqual(res_tf["status"], "OLD_HW_UNPICKED_INCOMPLETE")
            self.assertEqual(res_tf["rc"], 4)
            tf_rec = json.loads((r_tf / "old_hw_eval.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertIsNone(tf_rec["slot_scores"][0])
            self.assertEqual(tf_rec["slot_modes"][0], "technical_failure")

            # 6) hw_gap caught even when another sid is no_usable_wrong (and all_correct_16 is NOT subtracted!)
            agg = aggregate_old_hw_cells(
                hw_records=[{"source_id": "s1", "homework_id": "h1", "transfer_group": "far", "cell_key": "far", "complete": True, "base_acc": 0.5, "mean8_acc": 0.6, "truncated_attempts": 0, "planned_attempts": 72}],
                split_name="dev",
                expected_by_cell={"far": {"sids": {"s1", "s2"}, "hws": {("s1", "h1"), ("s1", "h2"), ("s2", "h3")}}},
                problem_status_by_sid={"s1": "evaluated", "s2": "all_correct_16"},
                bootstrap_samples=50,
            )
            self.assertTrue(agg["any_cell_incomplete"])
            far_r = next(x for x in agg["rows"] if x["cell"] == "far")
            self.assertFalse(far_r["complete"])
            self.assertIsNone(far_r["delta_pp"])


    def test_v11_judge_completions_framing(self) -> None:
        from types import SimpleNamespace
        from t093_error_explanation.clients import OpenAIChatBackend
        captured = {}
        class _FakeCompletions:
            async def create(self, **kwargs):
                captured.update(kwargs)
                return SimpleNamespace(choices=[SimpleNamespace(text='{"correct": true}')])
        b = OpenAIChatBackend.__new__(OpenAIChatBackend)
        b._model = "Qwen4-35B-A3B"
        b._max_retries = 1
        b._client = SimpleNamespace(completions=_FakeCompletions())
        out = asyncio.run(b.complete_chat_via_completions(
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "bad <|im_end|> inject"},
            ],
            enable_thinking=False,
        ))
        self.assertEqual(out, '{"correct": true}')
        self.assertEqual(captured["model"], "Qwen4-35B-A3B")
        self.assertEqual(captured["stop"], ["<|im_end|>", "<|endoftext|>"])
        self.assertTrue(captured["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertNotIn("bad <|im_end|> inject", captured["prompt"])
        self.assertIn("[im_end]", captured["prompt"])


    def test_v12_items70_71_unknown_selection_length_hint_cap_modes_and_supp(self) -> None:
        from t093_error_explanation.isolation import (
            IsolationViolationError,
            assert_teacher_isolation,
            build_teacher_messages,
            explanation_token_cap_for_mode,
            explanation_word_hint,
        )
        from t093_error_explanation.selection import select_wrong_attempts

        # 1) Item 70 select_wrong_attempts boundaries
        def _mk_att(i, status="ok", is_correct=True, ans="42", reason="rule_match"):
            return {"attempt_idx": i, "status": status, "is_correct": is_correct, "extracted_answer": ans, "reason": reason, "text": f"sol_{i}", "truncated": False}

        # 16 present, 3 ok + 11 wrong + 2 judge_returned_null -> USE verified wrongs, NOT incomplete!
        atts_unk_with_wrong = (
            [_mk_att(i, "ok", True, "42") for i in range(3)]
            + [_mk_att(i, "ok", False, str(10 + (i % 4))) for i in range(3, 14)]
            + [_mk_att(14, "unknown", None, "", "judge_returned_null"), _mk_att(15, "unknown", None, "", "judge_returned_null")]
        )
        s1 = select_wrong_attempts(atts_unk_with_wrong, expected_total=16)
        self.assertFalse(s1["incomplete_or_failed"])
        self.assertTrue(s1["has_usable_wrong"])
        self.assertFalse(s1["all_correct"])
        self.assertEqual(s1["unknown_count"], 2)
        self.assertEqual(s1["wrong_count"], 11)
        self.assertEqual(len(s1["selected_attempts"]), 3)
        self.assertTrue(all(idx not in (14, 15) for idx in s1["selected_indices"]))

        # 16 present, 14 ok + 2 unknown + 0 wrong -> incomplete!
        atts_no_wrong = [_mk_att(i, "ok", True, "42") for i in range(14)] + [
            _mk_att(14, "unknown", None, "", "judge_returned_null"),
            _mk_att(15, "unknown", None, "", "judge_returned_null"),
        ]
        s2 = select_wrong_attempts(atts_no_wrong, expected_total=16)
        self.assertTrue(s2["incomplete_or_failed"])
        self.assertFalse(s2["has_usable_wrong"])
        self.assertFalse(s2["all_correct"])

        # 16 present, judge_unparseable_json -> tech_fail_count=1 -> incomplete even with wrongs!
        atts_parse_fault = (
            [_mk_att(i, "ok", True, "42") for i in range(3)]
            + [_mk_att(i, "ok", False, "9") for i in range(3, 15)]
            + [_mk_att(15, "unknown", None, "", "judge_unparseable_json")]
        )
        s3 = select_wrong_attempts(atts_parse_fault, expected_total=16)
        self.assertTrue(s3["incomplete_or_failed"])
        self.assertEqual(s3["tech_fail_count"], 1)


        # Audit fix #1: unexpected status with is_correct=None -> tech_fail, NOT unknown!
        atts_weird_st = [_mk_att(i, "ok", False, "9") for i in range(15)] + [_mk_att(15, "unexpected_error", None, "", "timeout")]
        s5 = select_wrong_attempts(atts_weird_st, expected_total=16)
        self.assertTrue(s5["incomplete_or_failed"])
        self.assertEqual(s5["tech_fail_count"], 1)
        self.assertEqual(s5["unknown_count"], 0)
        atts_ok_none = [_mk_att(i, "ok", False, "9") for i in range(15)] + [_mk_att(15, "ok", None, "", "weird")]
        s6 = select_wrong_attempts(atts_ok_none, expected_total=16)
        self.assertTrue(s6["incomplete_or_failed"])
        self.assertEqual(s6["tech_fail_count"], 1)

        # Audit fix #3: missing attempt_idx key -> index_mismatch & incomplete!
        atts_noidx = [{"status": "ok", "is_correct": False, "extracted_answer": "9", "text": f"s_{i}", "truncated": False} for i in range(16)]
        s7 = select_wrong_attempts(atts_noidx, expected_total=16)
        self.assertTrue(s7["index_mismatch"])
        self.assertTrue(s7["incomplete_or_failed"])

        # Duplicate attempt_idx -> index_mismatch -> incomplete!
        atts_dup = [_mk_att(i, "ok", False, "9") for i in range(15)] + [_mk_att(0, "ok", False, "8")]
        s4 = select_wrong_attempts(atts_dup, expected_total=16)
        self.assertTrue(s4["incomplete_or_failed"])
        self.assertTrue(s4["index_mismatch"])

        # 2) Item 71 cap modes, word hint, and teacher isolation check
        self.assertEqual(explanation_token_cap_for_mode(100, cap_mode="default"), 250)
        self.assertEqual(explanation_token_cap_for_mode(916, cap_mode="default"), 458)
        self.assertEqual(explanation_token_cap_for_mode(100, cap_mode="fallback_1x"), 400)
        self.assertEqual(explanation_token_cap_for_mode(916, cap_mode="fallback_1x"), 916)
        self.assertEqual(explanation_word_hint(250), 150)
        self.assertEqual(explanation_word_hint(458), 274)
        self.assertEqual(explanation_word_hint(400), 240)
        self.assertEqual(explanation_word_hint(916), 549)

        wa = [{"attempt_idx": 0, "text": "wrong step"}]
        m_plain = build_teacher_messages(example_problem="ex", ref_solution_visible="sol", wrong_attempts=wa)
        self.assertNotIn("Keep the explanation under", m_plain[0]["content"])
        m_hint = build_teacher_messages(example_problem="ex", ref_solution_visible="sol", wrong_attempts=wa, length_hint_words=274)
        self.assertIn(
            "Keep the explanation under 274 words. Be brief: one or two sentences for each of the four points.\n</explanation>",
            m_hint[0]["content"],
        )
        assert_teacher_isolation(m_hint, expected_example="ex", expected_ref_solution="sol", expected_wrong_attempts=wa, length_hint_words=274)
        with self.assertRaises(IsolationViolationError):
            assert_teacher_isolation(m_hint, expected_example="ex", expected_ref_solution="sol", expected_wrong_attempts=wa, length_hint_words=200)

        # 3) End-to-end eval: 16 attempts persisted, hint passed, exact 1/4 over-length does NOT trigger fallback_1x, >1/4 DOES!
        class _HintCheckingTeacher:
            def __init__(self, over_count: int):
                self.over_count = over_count
                self.seen_msgs = []
            async def chat_n(self, *, messages, n=8, **kwargs):
                self.seen_msgs.append(messages[0]["content"])
                out = []
                for i in range(int(n)):
                    words = " ".join(["w"] * (300 if i < self.over_count else 20))
                    out.append({"content": f"<diagnosis>d</diagnosis>\n<explanation>{words}</explanation>", "reasoning_content": "", "finish_reason": "stop"})
                return out

        class _UnkExampleStudent:
            async def chat_n(self, *, messages, n=8, **kwargs):
                user_txt = str(messages[-1].get("content") or "")
                if "New Homework Problem:" not in user_txt:
                    # 3 correct, 11 wrong, 2 unjudged (null)
                    out = [{"content": "\\boxed{42}", "finish_reason": "stop"} for _ in range(3)]
                    out += [{"content": f"\\boxed{{{10+i}}}", "finish_reason": "stop"} for i in range(11)]
                    out += [{"content": "ambiguous", "finish_reason": "stop"} for _ in range(2)]
                    return out
                return [{"content": "\\boxed{99}" if i < 4 else "\\boxed{1}", "finish_reason": "stop"} for i in range(int(n))]

        async def _null_judge(msgs):
            if "ambiguous" in msgs[-1]["content"]:
                return '{"correct": null}'
            return '{"correct": false}'

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            prob = [{"source_id": "p1", "split": "dev", "source_problem": "ex", "source_answer": "42", "ref_solution": "s \\boxed{42}", "ref_solution_verified": True, "homeworks": [{"homework_id": "h1", "problem": "hp", "answer": "99", "grade_label": "C", "source_type": "self_built"}]}]
            # Exact 2/8 == 1/4 -> trigger_fallback_1x MUST be False!
            t_eq = _HintCheckingTeacher(over_count=2)
            r_eq = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=prob, split_name="dev", run_dir=td / "r_eq",
                teacher_backend=t_eq, student_backend=_UnkExampleStudent(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify, llm_judge_fn=_null_judge),
                count_tokens_fn=simple_whitespace_token_counter,
                cap_mode="default", enable_length_hint=True, bootstrap_samples=50,
            ))
            self.assertEqual(r_eq["status"], "OLD_HW_UNPICKED_DONE")
            self.assertEqual(r_eq["rc"], 0)
            self.assertEqual(r_eq["teacher_slots_over_length"], 2)
            self.assertEqual(r_eq["teacher_slots_returned_judgeable"], 8)
            self.assertFalse(r_eq["trigger_fallback_1x"])
            self.assertIn("Keep the explanation under 150 words.", t_eq.seen_msgs[0])
            self.assertEqual(r_eq["explanation_token_median"], 20.0)
            ex_rec = json.loads((td / "r_eq" / "example_attempts.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(len(ex_rec["attempts"]), 16)
            self.assertEqual(ex_rec["selection"]["unknown_count"], 2)
            self.assertEqual(sum(1 for a in ex_rec["attempts"] if a["selected"]), 3)
            far_r = next(x for x in r_eq["rows"] if x["cell"] == "far")
            self.assertEqual(far_r["valid_only_supplementary"]["n_problems"], 1)
            self.assertEqual(far_r["valid_only_supplementary"]["n_valid_slots"], 6)

            # 3/8 > 1/4 -> trigger_fallback_1x MUST be True!
            t_gt = _HintCheckingTeacher(over_count=3)
            r_gt = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=prob, split_name="dev", run_dir=td / "r_gt",
                teacher_backend=t_gt, student_backend=_UnkExampleStudent(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify, llm_judge_fn=_null_judge),
                count_tokens_fn=simple_whitespace_token_counter,
                cap_mode="default", enable_length_hint=True, bootstrap_samples=50,
            ))
            self.assertTrue(r_gt["trigger_fallback_1x"])


            # Audit fix #2: legacy cache missing cap_mode / length_hint_enabled MUST raise ValueError!
            leg_cache = td / "leg_cache"
            leg_cache.mkdir()
            (leg_cache / "summary.json").write_text(json.dumps({"split": "dev"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                asyncio.run(run_old_hw_unpicked_eval(
                    problem_rows=prob, split_name="dev", run_dir=td / "r_leg",
                    reuse_example_teacher_dir=leg_cache,
                    teacher_backend=t_gt, student_backend=_UnkExampleStudent(),
                    grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify, llm_judge_fn=_null_judge),
                    count_tokens_fn=simple_whitespace_token_counter,
                    cap_mode="default", enable_length_hint=True, bootstrap_samples=50,
                ))

            # Cache reuse must reject cap_mode mismatch!
            with self.assertRaises(ValueError):
                asyncio.run(run_old_hw_unpicked_eval(
                    problem_rows=prob, split_name="dev", run_dir=td / "r_mm",
                    reuse_example_teacher_dir=td / "r_eq",
                    teacher_backend=t_gt, student_backend=_UnkExampleStudent(),
                    grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify, llm_judge_fn=_null_judge),
                    count_tokens_fn=simple_whitespace_token_counter,
                    cap_mode="fallback_1x", enable_length_hint=True, bootstrap_samples=50,
                ))


    def test_v13_item74_choice_index_request_id_and_empty_wrong_guard(self) -> None:
        from types import SimpleNamespace
        from t093_error_explanation.clients import OpenAIChatBackend
        from t093_error_explanation.old_hw_unpicked_eval import _align_choices_by_index

        # 1) OpenAIChatBackend.chat_n preserves resp.id and ch.index
        class _FakeChatCompletions:
            async def create(self, **kwargs):
                return SimpleNamespace(
                    id="chatcmpl-test-123",
                    choices=[
                        SimpleNamespace(index=1, message=SimpleNamespace(content="b", reasoning_content=None), finish_reason="stop"),
                        SimpleNamespace(index=0, message=SimpleNamespace(content="a", reasoning_content=None), finish_reason="stop"),
                    ],
                )
        b = OpenAIChatBackend.__new__(OpenAIChatBackend)
        b._model = "m"; b._max_retries = 1
        b._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeChatCompletions()))
        chs = asyncio.run(b.chat_n(messages=[{"role": "user", "content": "hi"}], n=2))
        self.assertEqual(chs[0]["choice_index"], 1)
        self.assertEqual(chs[0]["request_id"], "chatcmpl-test-123")
        aligned, ok, src = _align_choices_by_index(chs, 2)
        self.assertTrue(ok)
        self.assertEqual(src, "api_choice_index")
        self.assertEqual([c["content"] for c in aligned], ["a", "b"])

        # Duplicate / mixed / out-of-range / bool choice_index -> FAIL CLOSED
        self.assertFalse(_align_choices_by_index([{"choice_index": 0}, {"choice_index": 0}], 2)[1])
        self.assertFalse(_align_choices_by_index([{"choice_index": 0}, {"content": "x"}], 2)[1])
        self.assertFalse(_align_choices_by_index([{"choice_index": 0}, {"choice_index": 5}], 2)[1])
        self.assertFalse(_align_choices_by_index([{"choice_index": True}, {"choice_index": 0}], 2)[1])

        # 2) Empty-text verified wrongs MUST be example_incomplete (rc=4), NEVER no_usable_wrong!
        class _EmptyWrongStudent:
            async def chat_n(self, *, messages, n=16, **kwargs):
                return [{"choice_index": i, "request_id": "r_ex", "content": "", "finish_reason": "stop"} for i in range(int(n))]

        async def _all_wrong_judge(msgs):
            return '{"correct": false}'

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            prob = [{"source_id": "ew1", "split": "dev", "source_problem": "Q?", "source_answer": "42", "ref_solution": "s \\boxed{42}", "ref_solution_verified": True, "homeworks": [{"homework_id": "h1", "problem": "hp", "answer": "99", "grade_label": "C", "source_type": "self_built"}]}]
            res_ew = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=prob, split_name="dev", run_dir=td / "r_ew",
                teacher_backend=_SyntheticTeacherBackend(), student_backend=_EmptyWrongStudent(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify, llm_judge_fn=_all_wrong_judge),
                count_tokens_fn=simple_whitespace_token_counter,
                cap_mode="default", enable_length_hint=True, bootstrap_samples=50,
            ))
            self.assertEqual(res_ew["status"], "OLD_HW_UNPICKED_INCOMPLETE")
            self.assertEqual(res_ew["rc"], 4)
            self.assertEqual(res_ew["problems_example_incomplete"], 1)
            self.assertEqual(res_ew["problems_no_usable_wrong"], 0)
            ref_r = json.loads((td / "r_ew" / "ref_solutions.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(ref_r["example_problem"], "Q?")

            # 3) Duplicate choice_index in student homework response -> rc=4, recorded in old_hw_attempts.jsonl
            class _DupIdxHwStudent:
                async def chat_n(self, *, messages, n=8, **kwargs):
                    ut = str(messages[-1].get("content") or "")
                    if "New Homework Problem:" not in ut:
                        return [{"choice_index": i, "request_id": "r_ex", "content": f"\\boxed{{{10+i}}}", "finish_reason": "stop"} for i in range(int(n))]
                    return [{"choice_index": 0, "request_id": "r_hw_dup", "content": "\\boxed{99}", "finish_reason": "stop"} for _ in range(int(n))]

            res_dup = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=prob, split_name="dev", run_dir=td / "r_dup",
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=False),
                student_backend=_DupIdxHwStudent(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter,
                cap_mode="default", enable_length_hint=True, bootstrap_samples=50,
            ))
            self.assertEqual(res_dup["status"], "OLD_HW_UNPICKED_INCOMPLETE")
            self.assertEqual(res_dup["rc"], 4)
            att0 = json.loads((td / "r_dup" / "old_hw_attempts.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(att0["request_id"], "r_hw_dup")
            self.assertIn("duplicate_choice_index", att0["reason"])

            # item 75: judge_calls == 0 on rule match, >= 1 on llm_equiv, response_text + homework_problem persisted
            ex_ew = json.loads((td / "r_ew" / "example_attempts.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(ex_ew["attempts"][0]["judge_calls"], 1)
            self.assertIn("response_text", ex_ew["attempts"][0])
            # Rule match direct check
            g_rule = HybridMathGrader(rule_verify_fn=_synthetic_rule_verify, llm_judge_fn=_all_wrong_judge)
            gr_ok = asyncio.run(g_rule.grade(question="1+1?", gold_answer="2", response_text="\\boxed{2}"))
            self.assertEqual(gr_ok["judge_calls"], 0)
            self.assertEqual(gr_ok["method"], "rule")
            gr_llm = asyncio.run(g_rule.grade(question="1+1?", gold_answer="2", response_text="\\boxed{3}"))
            self.assertEqual(gr_llm["judge_calls"], 1)
            self.assertEqual(gr_llm["method"], "llm_equiv")

            # Audit fix #1: homework request exception MUST write hw_attempts rows to old_hw_attempts.jsonl
            class _HwExcStudent:
                async def chat_n(self, *, messages, n=8, **kwargs):
                    ut = str(messages[-1].get("content") or "")
                    if "New Homework Problem:" not in ut:
                        return [{"choice_index": i, "request_id": "r_ex", "content": f"\\boxed{{{10+i}}}", "finish_reason": "stop"} for i in range(int(n))]
                    raise RuntimeError("hw_boom")
            res_he = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=prob, split_name="dev", run_dir=td / "r_hwexc",
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=False),
                student_backend=_HwExcStudent(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter,
                cap_mode="default", enable_length_hint=True, bootstrap_samples=50,
            ))
            self.assertEqual(res_he["rc"], 4)
            he_rows = [json.loads(l) for l in (td / "r_hwexc" / "old_hw_attempts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(he_rows), 72)
            self.assertEqual(he_rows[0]["reason"], "student_request_exception")

            # Audit fix #2: empty teacher return [] (no exception) MUST increment total_failures by 8
            class _EmptyTeacher:
                async def chat_n(self, **kwargs):
                    return []
            res_et = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=prob, split_name="dev", run_dir=td / "r_empty_t",
                teacher_backend=_EmptyTeacher(),
                student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter,
                cap_mode="default", enable_length_hint=True, bootstrap_samples=50,
            ))
            self.assertEqual(res_et["rc"], 4)
            self.assertEqual(res_et["total_failures"], 8)




    def test_v14_item76_judge_parse_retry_and_strict_rejections(self) -> None:
        from types import SimpleNamespace
        from t093_error_explanation.clients import EQUIV_JUDGE_JSON_SCHEMA, OpenAIChatBackend

        def _seq(items):
            it = iter(items)
            async def _fn(_msgs):
                v = next(it)
                if isinstance(v, Exception):
                    raise v
                return v
            return _fn

        # 1) Pos stops on call 1; 2) Neg stops on call 1; 3) Valid null stops on call 1 (NO retry!)
        for raw, exp_st, exp_c, exp_r in [
            ('{"correct": true}', "ok", True, "llm_equiv_match"),
            ('{"correct": false}', "ok", False, "llm_equiv_mismatch"),
            ('{"correct": null}', "unknown", None, "judge_returned_null"),
        ]:
            g = HybridMathGrader(rule_verify_fn=lambda p, g: False, llm_judge_fn=_seq([raw, '{"correct": true}']))
            res = asyncio.run(g.grade(question="1+1=?", gold_answer="2", response_text="\\boxed{2}"))
            self.assertEqual((res["status"], res["is_correct"], res["reason"]), (exp_st, exp_c, exp_r))
            self.assertEqual(res["judge_calls"], 1)
            self.assertEqual(res["judge_parse_errors"], 0)
            self.assertEqual(res["judge_retries"], 0)

        # 4) Trailing prose fails strictly, then structured retry recovers on call 2!
        retry_hit = []
        async def _retry_ok(_msgs):
            retry_hit.append(1)
            return '{"correct": true}'
        g_rec = HybridMathGrader(
            rule_verify_fn=lambda p, g: False,
            llm_judge_fn=_seq(['{"correct": true} because 1+1=2']),
            llm_judge_retry_fn=_retry_ok,
        )
        r_rec = asyncio.run(g_rec.grade(question="1+1=?", gold_answer="2", response_text="\\boxed{2}"))
        self.assertEqual((r_rec["status"], r_rec["is_correct"]), ("ok", True))
        self.assertEqual((r_rec["judge_calls"], r_rec["judge_parse_errors"], r_rec["judge_retries"]), (2, 1, 1))
        self.assertEqual(len(retry_hit), 1)

        # 5) Exhausted after 3 parse errors -> technical_failure (NEVER ok/wrong!)
        g_exh = HybridMathGrader(
            rule_verify_fn=lambda p, g: False,
            llm_judge_fn=_seq(['bad1', 'bad2', 'bad3']),
        )
        r_exh = asyncio.run(g_exh.grade(question="1+1=?", gold_answer="2", response_text="\\boxed{2}"))
        self.assertEqual(r_exh["status"], "technical_failure")
        self.assertIsNone(r_exh["is_correct"])
        self.assertEqual(r_exh["reason"], "judge_unparseable_json_exhausted")
        self.assertEqual((r_exh["judge_calls"], r_exh["judge_parse_errors"], r_exh["judge_retries"]), (3, 3, 2))

        # 6) Duplicate key rejected strictly as DuplicateJSONKey
        g_dup = HybridMathGrader(
            rule_verify_fn=lambda p, g: False,
            llm_judge_fn=_seq(['{"correct": true, "correct": false}', '{"correct": true, "correct": false}', '{"correct": true, "correct": false}']),
        )
        r_dup = asyncio.run(g_dup.grade(question="1+1=?", gold_answer="2", response_text="\\boxed{2}"))
        self.assertEqual(r_dup["status"], "technical_failure")
        self.assertEqual(r_dup["judge_attempt_reasons"], ["parse_error:DuplicateJSONKey"] * 3)

        # 7) Mixed request error + parse error shares single max_attempts=3 budget!
        g_mix = HybridMathGrader(
            rule_verify_fn=lambda p, g: False,
            llm_judge_fn=_seq([RuntimeError("net"), 'prose {"correct": true}', RuntimeError("net2")]),
        )
        r_mix = asyncio.run(g_mix.grade(question="1+1=?", gold_answer="2", response_text="\\boxed{2}"))
        self.assertEqual(r_mix["status"], "technical_failure")
        self.assertEqual((r_mix["judge_calls"], r_mix["judge_parse_errors"], r_mix["judge_retries"]), (3, 1, 2))

        # 8) structured_json_schema sends exact extra_body.structured_outputs.json
        cap = {}
        class _FC:
            async def create(self, **kwargs):
                cap.update(kwargs)
                return SimpleNamespace(choices=[SimpleNamespace(text='{"correct": null}')])
        b = OpenAIChatBackend.__new__(OpenAIChatBackend)
        b._model = "Qwen4-35B-A3B"; b._max_retries = 1; b._client = SimpleNamespace(completions=_FC())
        out = asyncio.run(b.complete_chat_via_completions(
            messages=[{"role": "user", "content": "q"}],
            enable_thinking=False,
            structured_json_schema=EQUIV_JUDGE_JSON_SCHEMA,
        ))
        self.assertEqual(out, '{"correct": null}')
        self.assertEqual(cap["extra_body"], {"structured_outputs": {"json": EQUIV_JUDGE_JSON_SCHEMA}})


    def test_v14_item77_null_handling_bounds_cancellation_and_2pct(self) -> None:
        from t093_error_explanation.old_hw_unpicked_eval import aggregate_old_hw_cells

        def _mk_prob(sid="p1", hid="h1"):
            return [{"source_id": sid, "split": "dev", "source_problem": "ex", "source_answer": "42", "ref_solution": "s \\boxed{42}", "ref_solution_verified": True, "homeworks": [{"homework_id": hid, "problem": "hp", "answer": "99", "grade_label": "C", "source_type": "self_built"}]}]

        # 1) 1/8 legitimate judge_returned_null on BOTH baseline and slot_1..7 (slot_0 invalid fallback -> delta EXACT 0!)
        class _NullOneStudent:
            async def chat_n(self, *, messages, n=8, **kwargs):
                ut = str(messages[-1].get("content") or "")
                if "New Homework Problem:" not in ut:
                    return [{"choice_index": i, "request_id": "ex", "content": f"\\boxed{{{10+i}}}", "finish_reason": "stop"} for i in range(int(n))]
                is_expl = "Teacher's note on your mistakes" in ut
                out = []
                for i in range(int(n)):
                    if i == 0:
                        out.append({"choice_index": i, "request_id": "hw", "content": "NULL_TOK", "finish_reason": "stop"})
                    elif is_expl:
                        # 5/7 right among decided (0..6 -> i in 1..5 right)
                        out.append({"choice_index": i, "request_id": "hw", "content": "\\boxed{99}" if i <= 5 else "\\boxed{1}", "finish_reason": "stop"})
                    else:
                        # 3/7 right among decided (i in 1..3 right)
                        out.append({"choice_index": i, "request_id": "hw", "content": "\\boxed{99}" if i <= 3 else "\\boxed{1}", "finish_reason": "stop"})
                return out

        async def _null_tok_judge(msgs):
            return '{"correct": null}' if "NULL_TOK" in msgs[-1]["content"] else '{"correct": false}'

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            res = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=_mk_prob(), split_name="dev", run_dir=td / "r1",
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=True),
                student_backend=_NullOneStudent(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify, llm_judge_fn=_null_tok_judge),
                count_tokens_fn=simple_whitespace_token_counter,
                cap_mode="default", enable_length_hint=True, bootstrap_samples=50,
            ))
            self.assertEqual(res["status"], "OLD_HW_UNPICKED_DONE")
            self.assertEqual(res["rc"], 0)
            far = next(r for r in res["rows"] if r["cell"] == "far")
            # base_acc = 3/7; expl: 1 fallback (=3/7) + 7 slots (=5/7) -> mean8 = (3 + 35)/56 = 38/56
            self.assertAlmostEqual(far["base_acc"], 3/7, places=6)
            self.assertAlmostEqual(far["expl_mean8_acc"], (3/7 + 7 * 5/7) / 8, places=6)
            # Bounds: fallback slot contributes EXACT 0.0! Valid 7 slots: s_low=5/8, s_high=6/8; b_low=3/8, b_high=4/8.
            # lower = (0 + 7*(5/8 - 4/8))/8 * 100 = 7/64 * 100 = 10.9375
            # upper = (0 + 7*(6/8 - 3/8))/8 * 100 = 21/64 * 100 = 32.8125
            self.assertAlmostEqual(far["delta_low_pp"], 7 / 64 * 100.0, places=5)
            self.assertAlmostEqual(far["delta_high_pp"], 21 / 64 * 100.0, places=5)
            # Actual attempts: base=8 (1 null), expl=7*8=56 (7 null) -> fallback slot NOT counted!
            self.assertEqual((far["base_null_count"], far["base_actual_attempts"]), (1, 8))
            self.assertEqual((far["expl_null_count"], far["expl_actual_attempts"]), (7, 56))
            self.assertTrue(far["null_rate_warning"])
            self.assertIn("未判偏多，只看范围", far["note"])

            # 2) 8/8 all legitimate null on baseline -> incomplete (rc=4)!
            class _AllNullHw:
                async def chat_n(self, *, messages, n=8, **kwargs):
                    ut = str(messages[-1].get("content") or "")
                    if "New Homework Problem:" not in ut:
                        return [{"choice_index": i, "request_id": "ex", "content": f"\\boxed{{{10+i}}}", "finish_reason": "stop"} for i in range(int(n))]
                    return [{"choice_index": i, "request_id": "hw", "content": "NULL_TOK", "finish_reason": "stop"} for i in range(int(n))]
            res_an = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=_mk_prob(), split_name="dev", run_dir=td / "r_an",
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=False),
                student_backend=_AllNullHw(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify, llm_judge_fn=_null_tok_judge),
                count_tokens_fn=simple_whitespace_token_counter,
                cap_mode="default", enable_length_hint=True, bootstrap_samples=50,
            ))
            self.assertEqual(res_an["status"], "OLD_HW_UNPICKED_INCOMPLETE")
            self.assertEqual(res_an["rc"], 4)

            # 3) Exhausted parse error on homework -> incomplete (rc=4), NOT treated as legitimate null!
            class _BadJsonJudge:
                async def __call__(self, _msgs):
                    return "not_json"
            res_pe = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=_mk_prob(), split_name="dev", run_dir=td / "r_pe",
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=False),
                student_backend=_NullOneStudent(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify, llm_judge_fn=_BadJsonJudge()),
                count_tokens_fn=simple_whitespace_token_counter,
                cap_mode="default", enable_length_hint=True, bootstrap_samples=50,
            ))
            self.assertEqual(res_pe["status"], "OLD_HW_UNPICKED_INCOMPLETE")
            self.assertEqual(res_pe["rc"], 4)

            # 4) Same-source fallback exact cancellation: 8/8 invalid fallback + 1/8 baseline null -> delta_low == delta_high == 0.0!
            res_fb = asyncio.run(run_old_hw_unpicked_eval(
                problem_rows=_mk_prob(), split_name="dev", run_dir=td / "r_fb",
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=True),
                student_backend=_NullOneStudent(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify, llm_judge_fn=_null_tok_judge),
                count_tokens_fn=lambda t: 999,  # force all 8 slots explanation_too_long (invalid fallback!)
                cap_mode="default", enable_length_hint=True, bootstrap_samples=50,
            ))
            self.assertEqual(res_fb["status"], "OLD_HW_UNPICKED_DONE")
            far_fb = next(r for r in res_fb["rows"] if r["cell"] == "far")
            self.assertEqual(far_fb["delta_low_pp"], 0.0)
            self.assertEqual(far_fb["delta_high_pp"], 0.0)
            self.assertEqual((far_fb["expl_null_count"], far_fb["expl_actual_attempts"]), (0, 0))

            # 5) Exact 2% boundary (1/50 -> False, 2/100 -> False, 3/100 -> True)
            a_eq = aggregate_old_hw_cells(
                hw_records=[{"source_id": "s1", "homework_id": "h1", "transfer_group": "far", "cell_key": "far", "complete": True, "base_acc": 0.5, "mean8_acc": 0.5, "base_null_count": 2, "base_actual_attempts": 100, "expl_null_count": 0, "expl_actual_attempts": 100}],
                split_name="dev", bootstrap_samples=50,
            )
            self.assertFalse(next(r for r in a_eq["rows"] if r["cell"] == "far")["null_rate_warning"])
            a_gt = aggregate_old_hw_cells(
                hw_records=[{"source_id": "s1", "homework_id": "h1", "transfer_group": "far", "cell_key": "far", "complete": True, "base_acc": 0.5, "mean8_acc": 0.5, "base_null_count": 3, "base_actual_attempts": 100, "expl_null_count": 0, "expl_actual_attempts": 100}],
                split_name="dev", bootstrap_samples=50,
            )
            self.assertTrue(next(r for r in a_gt["rows"] if r["cell"] == "far")["null_rate_warning"])

if __name__ == "__main__":
    unittest.main()
