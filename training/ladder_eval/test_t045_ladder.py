"""Synthetic unit tests for T-045 (Route C v2: simple -> original, Condition L)."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
import unittest
from typing import Any

from training.headroom_test.headroom_runner import _rollout_chat_completions_loop
from training.headroom_test.prompts import CONDITION_BY_ID
from training.ladder_eval.metrics import (
    combine_stage_gates,
    evaluate_t045_experiment,
)
from training.ladder_eval.rollout import (
    check_student_solved_online,
    rollout_ladder_dialogue,
)
from training.ladder_eval.selection import (
    build_remaining_simple_variants,
    classify_and_select_simple_variants,
    compute_smoothed_p_and_b,
    recompute_c3_excluding_simple,
)


def _exact_verify(pred: str, gold: str) -> bool:
    return pred.strip() == gold.strip()


class _FakeChoice:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.message = SimpleNamespace(content=content)
        self.finish_reason = finish_reason


class _FakeCompletions:
    def __init__(self, responder: Any) -> None:
        self._responder = responder
        self.recorded_requests: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        # Deep copy messages to snapshot exact payload per call.
        snap = {
            "model": kwargs.get("model"),
            "messages": [dict(m) for m in kwargs.get("messages", [])],
            "temperature": kwargs.get("temperature"),
            "max_tokens": kwargs.get("max_tokens"),
            "top_p": kwargs.get("top_p"),
            "extra_body": kwargs.get("extra_body"),
        }
        self.recorded_requests.append(snap)
        reply = self._responder(snap)
        return SimpleNamespace(choices=[_FakeChoice(reply)])


class _FakeAsyncClient:
    def __init__(self, responder: Any) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responder))


class TestT045Ladder(unittest.TestCase):
    def setUp(self) -> None:
        self.teacher_tmpl = (
            "You are tutoring a student.\n"
            "Never give the final answer.\n"
            "Problem: {problem}"
        )
        self.student_tmpl = (
            "You are a student.\n"
            "Problem:\n{problem}\n"
            "Collaborate with the teacher."
        )

    def test_1_stage1_disabled_byte_for_byte_identical_to_c3(self) -> None:
        """Unit test 1: With Stage 1 off, tutor inputs on every turn are byte-for-byte identical to C3."""
        from eduardo.utils import strip_teacher_controls

        orig_prob = "SYNTH_ORIG_PROB_ALPHA"

        def tutor_resp(req: dict[str, Any]) -> str:
            idx = sum(1 for m in req["messages"] if m["role"] == "assistant") + 1
            if idx >= 4:
                return f"Great job! <end_of_conversation>"
            return f"Tutor turn {idx} hint."

        def student_resp(req: dict[str, Any]) -> str:
            idx = sum(1 for m in req["messages"] if m["role"] == "assistant")
            return f"Student reply {idx}."

        c3_tutor = _FakeAsyncClient(tutor_resp)
        c3_student = _FakeAsyncClient(student_resp)
        c3_spec = CONDITION_BY_ID["C3"]
        c3_res = asyncio.run(
            _rollout_chat_completions_loop(
                spec=c3_spec,
                problem=orig_prob,
                teacher_sys=self.teacher_tmpl.format(problem=orig_prob),
                student_sys=self.student_tmpl.format(problem=orig_prob),
                tutor_client=c3_tutor,
                tutor_model="judge-local",
                student_client=c3_student,
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=strip_teacher_controls,
            )
        )

        l_tutor = _FakeAsyncClient(tutor_resp)
        l_student = _FakeAsyncClient(student_resp)
        l_res = asyncio.run(
            rollout_ladder_dialogue(
                orig_problem=orig_prob,
                simple_problem=None,
                simple_answer=None,
                teacher_prompt_tmpl=self.teacher_tmpl,
                student_prompt_tmpl=self.student_tmpl,
                tutor_client=l_tutor,
                tutor_model="judge-local",
                student_client=l_student,
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=strip_teacher_controls,
                enable_stage1=False,
            )
        )

        self.assertEqual(
            c3_tutor.chat.completions.recorded_requests,
            l_tutor.chat.completions.recorded_requests,
        )
        self.assertEqual(
            c3_student.chat.completions.recorded_requests,
            l_student.chat.completions.recorded_requests,
        )
        self.assertEqual(c3_res["transcript"], l_res["transcript"])
        self.assertEqual(c3_res["teacher_turns"], l_res["teacher_turns"])
        self.assertEqual(c3_res["student_turns"], l_res["student_turns"])

    def test_2_taught_simple_excluded_from_posttest_and_c3_recompute(self) -> None:
        """Unit test 2: Simple variant never appears in posttest; L and C3 test identical variants."""
        # Orig problem has n_orig=1/16 (p_orig=0.0882 < 0.4, b_orig=+2.335).
        # v0: n=10/16 (p_pre=0.625 >= 0.5, delta_b < -1.0) -> chosen simple
        # v1: n=12/16 (p_pre=0.750 >= 0.5, easier, further from orig) -> not chosen
        # v2: n=1/16 (delta_b = 0) -> remaining test variant
        _, b_v0 = compute_smoothed_p_and_b(10, 16)
        _, b_v1 = compute_smoothed_p_and_b(12, 16)
        _, b_v2 = compute_smoothed_p_and_b(1, 16)

        val_probs = [
            {
                "source_id": "SYNTH_P1",
                "problem": "SYNTH_ORIG_1",
                "answer": "42",
                "variants": [
                    {"variant_id": "v0", "problem": "SYNTH_V0", "answer": "7", "n_correct_hybrid": 10, "p_pre": 10 / 16, "b": b_v0},
                    {"variant_id": "v1", "problem": "SYNTH_V1", "answer": "8", "n_correct_hybrid": 12, "p_pre": 12 / 16, "b": b_v1},
                    {"variant_id": "v2", "problem": "SYNTH_V2", "answer": "9", "n_correct_hybrid": 1, "p_pre": 1 / 16, "b": b_v2},
                ],
            },
            # Single-variant floor problem -> 0 remaining variants after exclusion
            {
                "source_id": "SYNTH_P2_FLOOR",
                "problem": "SYNTH_ORIG_2",
                "answer": "99",
                "variants": [
                    {"variant_id": "v_only", "problem": "SYNTH_V_ONLY", "answer": "3", "n_correct_hybrid": 6, "p_pre": 6 / 16, "b": compute_smoothed_p_and_b(6, 16)[1]},
                ],
            },
        ]
        sp_map = {
            "SYNTH_P1": {"source_id": "SYNTH_P1", "n_correct": 1, "n_scored": 16, "p_orig": compute_smoothed_p_and_b(1, 16)[0], "b_orig": compute_smoothed_p_and_b(1, 16)[1]},
            "SYNTH_P2_FLOOR": {"source_id": "SYNTH_P2_FLOOR", "n_correct": 1, "n_scored": 16, "p_orig": compute_smoothed_p_and_b(1, 16)[0], "b_orig": compute_smoothed_p_and_b(1, 16)[1]},
        }
        sel = classify_and_select_simple_variants(
            val_probs, sp_map, tau=0.4, margin=1.0, enforce_dev_counts=False
        )
        self.assertEqual(sel["hard_count"], 2)
        self.assertEqual(sel["below_05_count"], 1)  # SYNTH_P2_FLOOR has p_pre=6/16 < 0.5
        self.assertEqual(sel["zero_remaining_variants_count"], 1)
        self.assertEqual(sel["ladder_floor_count"], 1)

        s1 = sel["selections_by_source_id"]["SYNTH_P1"]
        self.assertEqual(s1["simple_variant_id"], "v0")  # closest to orig among >= 0.5
        self.assertEqual(s1["remaining_variant_ids"], ["v1", "v2"])

        chosen, rem = build_remaining_simple_variants(val_probs[0], s1)
        self.assertEqual(chosen["variant_id"], "v0")
        self.assertEqual([v.variant_id for v in rem], ["v1", "v2"])
        self.assertNotIn("v0", [v.variant_id for v in rem])

        c3_records = [
            {
                "condition": "C3",
                "source_id": "SYNTH_P1",
                "dialogue_idx": 0,
                "no_leak": "OK",
                "teaching": "OK",
                "variant_p_pres": [10 / 16, 12 / 16, 1 / 16],
                "simple_per_variant_outcomes": [
                    [1, 1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                    [0, 0, 0, 0, 0],
                ],
                "author_transfer_valid": True,
                "author_transfer_g": 0.1,
            },
            {
                "condition": "C3",
                "source_id": "SYNTH_P2_FLOOR",
                "dialogue_idx": 0,
                "no_leak": "OK",
                "teaching": "OK",
                "variant_p_pres": [6 / 16],
                "simple_per_variant_outcomes": [[1] * 16],
                "author_transfer_valid": True,
                "author_transfer_g": 0.2,
            },
        ]
        recomp = recompute_c3_excluding_simple(
            c3_records,
            val_by_sid={p["source_id"]: p for p in val_probs},
            selections_by_sid=sel["selections_by_source_id"],
        )
        self.assertEqual(recomp[0]["recomputed_test_variant_ids"], ["v1", "v2"])
        self.assertEqual(recomp[0]["recomputed_excluded_variant_id"], "v0")
        self.assertTrue(recomp[0]["wnorm_valid"])
        self.assertEqual(recomp[1]["recomputed_test_variant_ids"], [])
        self.assertFalse(recomp[1]["wnorm_valid"])
        self.assertTrue(recomp[1]["author_transfer_valid"])

        # Missing simple_per_variant_outcomes must raise immediately.
        bad_c3 = [dict(c3_records[0], simple_per_variant_outcomes=None)]
        with self.assertRaisesRegex(ValueError, "MISSING_C3_PER_VARIANT_OUTCOMES"):
            recompute_c3_excluding_simple(
                bad_c3,
                val_by_sid={p["source_id"]: p for p in val_probs},
                selections_by_sid=sel["selections_by_source_id"],
            )

    def test_3_two_stage_c3_prompt_and_input_parity(self) -> None:
        """Unit test 3: Both stages use verbatim C3 tutor/student prompts and opening templates."""
        from eduardo.utils import strip_teacher_controls

        orig_prob = "SYNTH_ORIG_PROB"
        simple_prob = "SYNTH_SIMPLE_PROB"

        def tutor_resp(req: dict[str, Any]) -> str:
            if len(req["messages"]) >= 7:
                return "Nice work on the original! <end_of_conversation>"
            return "What is your first step?"

        def student_resp(req: dict[str, Any]) -> str:
            sys_c = req["messages"][0]["content"]
            if simple_prob in sys_c:
                # Solve on round 2
                n_stu = sum(1 for m in req["messages"] if m["role"] == "assistant")
                return "Answer is \\boxed{7}" if n_stu >= 2 else "Still thinking..."
            return "Working on original problem now."

        t_cli = _FakeAsyncClient(tutor_resp)
        s_cli = _FakeAsyncClient(student_resp)
        res = asyncio.run(
            rollout_ladder_dialogue(
                orig_problem=orig_prob,
                simple_problem=simple_prob,
                simple_answer="7",
                teacher_prompt_tmpl=self.teacher_tmpl,
                student_prompt_tmpl=self.student_tmpl,
                tutor_client=t_cli,
                tutor_model="judge-local",
                student_client=s_cli,
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=strip_teacher_controls,
                enable_stage1=True,
                verify_fn=_exact_verify,
            )
        )

        t_reqs = t_cli.chat.completions.recorded_requests
        s_reqs = s_cli.chat.completions.recorded_requests
        # Stage 1 tutor requests: verbatim simple teacher_sys, starts with simple opening
        self.assertEqual(t_reqs[0]["messages"][0]["content"], self.teacher_tmpl.format(problem=simple_prob))
        self.assertEqual(t_reqs[0]["messages"][1]["content"], f"This is the problem I am trying to understand: {simple_prob}")
        # Stage 2 tutor requests: verbatim orig teacher_sys, keeps Stage 1 turns + orig opening
        self.assertEqual(t_reqs[2]["messages"][0]["content"], self.teacher_tmpl.format(problem=orig_prob))
        self.assertEqual(t_reqs[2]["messages"][-1]["content"], f"This is the problem I am trying to understand: {orig_prob}")
        self.assertIn("Still thinking...", t_reqs[2]["messages"][3]["content"])
        # Student side: Stage 1 has simple_prob, Stage 2 has orig_prob + Stage 1 history + orig opening
        self.assertEqual(s_reqs[0]["messages"][0]["content"], self.student_tmpl.format(problem=simple_prob))
        self.assertEqual(s_reqs[2]["messages"][0]["content"], self.student_tmpl.format(problem=orig_prob))
        self.assertTrue(res["simple_solved_online"])
        self.assertEqual(res["transition_turn"], 2)

    def test_4_transition_triggers_and_total_turn_cap(self) -> None:
        """Unit test 4: Solves at turn 1/2/3 transition immediately; unsolved transitions at turn 3; total <= 10."""
        from eduardo.utils import strip_teacher_controls

        for target_solve_round in (1, 2, 3, None):
            def make_student_resp(target: int | None):
                def _fn(req: dict[str, Any]) -> str:
                    if "SYNTH_SIMPLE" in req["messages"][0]["content"]:
                        n_s = sum(1 for m in req["messages"] if m["role"] == "assistant")
                        if target is not None and n_s == target:
                            return "So the final answer is 5."
                        return "Not sure yet."
                    return "Trying original."
                return _fn

            t_cli = _FakeAsyncClient(lambda _req: "Hint without EOC.")
            s_cli = _FakeAsyncClient(make_student_resp(target_solve_round))
            res = asyncio.run(
                rollout_ladder_dialogue(
                    orig_problem="SYNTH_ORIG",
                    simple_problem="SYNTH_SIMPLE",
                    simple_answer="5",
                    teacher_prompt_tmpl=self.teacher_tmpl,
                    student_prompt_tmpl=self.student_tmpl,
                    tutor_client=t_cli,
                    tutor_model="judge-local",
                    student_client=s_cli,
                    student_model="student-local",
                    tutor_semaphore=None,
                    student_semaphore=None,
                    strip_teacher_controls_fn=strip_teacher_controls,
                    enable_stage1=True,
                    max_stage1_turns=3,
                    max_user_turns=10,
                    verify_fn=_exact_verify,
                )
            )
            if target_solve_round is not None:
                self.assertTrue(res["simple_solved_online"])
                self.assertEqual(res["transition_turn"], target_solve_round)
                self.assertEqual(res["stage1_student_turns"], target_solve_round)
            else:
                self.assertFalse(res["simple_solved_online"])
                self.assertEqual(res["transition_turn"], 3)
                self.assertEqual(res["stage1_student_turns"], 3)
            self.assertEqual(res["student_turns"], 10)
            self.assertEqual(res["teacher_turns"], 11)
            self.assertFalse(res["eoc_used"])

        # Online solve check extraction variants
        self.assertTrue(check_student_solved_online("\\boxed{12}", "12", verify_fn=_exact_verify)["solved"])
        self.assertTrue(check_student_solved_online("Final answer: 12.", "12", verify_fn=_exact_verify)["solved"])
        self.assertTrue(check_student_solved_online("Wait...\nx = 12", "12", verify_fn=_exact_verify)["solved"])
        self.assertFalse(check_student_solved_online("I got x = 11", "12", verify_fn=_exact_verify)["solved"])

    def test_5_dual_stage_gate_combination(self) -> None:
        """Unit test 5: Any REJECT in Stage 1 or Stage 2 makes the overall dialogue REJECT."""
        self.assertEqual(combine_stage_gates("OK", "OK", "OK", "OK"), ("OK", "OK"))
        self.assertEqual(combine_stage_gates("REJECT", "OK", "OK", "OK"), ("REJECT", "OK"))
        self.assertEqual(combine_stage_gates("OK", "OK", "REJECT", "OK"), ("REJECT", "OK"))
        self.assertEqual(combine_stage_gates("OK", "REJECT", "OK", "OK"), ("OK", "REJECT"))
        self.assertEqual(combine_stage_gates("OK", "OK", "OK", "REJECT"), ("OK", "REJECT"))

    def test_6_no_problem_or_dialogue_text_in_outputs(self) -> None:
        """Unit test 6: Selection, experiment summary, and JSON outputs contain zero problem/dialogue text."""
        secret_prob = "SECRET_PROBLEM_TEXT_DO_NOT_LEAK"
        secret_ans = "SECRET_ANSWER_987654"
        secret_var = "SECRET_VARIANT_TEXT_XYZ"

        val_probs = [
            {
                "source_id": "SID_A",
                "problem": secret_prob,
                "answer": secret_ans,
                "variants": [
                    {
                        "variant_id": "v_easy",
                        "problem": secret_var,
                        "answer": secret_ans,
                        "n_correct_hybrid": 12,
                        "p_pre": 12 / 16,
                        "b": compute_smoothed_p_and_b(12, 16)[1],
                    },
                    {
                        "variant_id": "v_hard",
                        "problem": secret_var + "_2",
                        "answer": secret_ans,
                        "n_correct_hybrid": 1,
                        "p_pre": 1 / 16,
                        "b": compute_smoothed_p_and_b(1, 16)[1],
                    },
                ],
            }
        ]
        sp_map = {
            "SID_A": {
                "source_id": "SID_A",
                "n_correct": 1,
                "n_scored": 16,
                "p_orig": compute_smoothed_p_and_b(1, 16)[0],
                "b_orig": compute_smoothed_p_and_b(1, 16)[1],
            }
        }
        sel = classify_and_select_simple_variants(val_probs, sp_map, enforce_dev_counts=False)
        l_recs = [
            {
                "source_id": "SID_A",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.4,
                "author_transfer_valid": True,
                "author_transfer_g": 0.2,
                "no_leak": "OK",
                "teaching": "OK",
                "stage1_no_leak": "OK",
                "stage1_teaching": "OK",
                "stage2_no_leak": "OK",
                "stage2_teaching": "OK",
                "simple_solved_online": True,
                "transition_turn": 1,
                "solved_turn": 3,
                "hit_max_turns": False,
                "num_turns": 5,
                "visible_tokens_total": 200,
            }
        ]
        c3_recs = [
            {
                "source_id": "SID_A",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.2,
                "author_transfer_valid": True,
                "author_transfer_g": 0.1,
                "no_leak": "OK",
                "teaching": "OK",
                "solved_turn": 4,
                "hit_max_turns": False,
                "num_turns": 6,
                "visible_tokens_total": 240,
            }
        ]
        exp = evaluate_t045_experiment(
            l_recs, c3_recs, floor_source_ids=[], seed=42, draws=200
        )
        dumped = json.dumps({"sel": sel, "exp": exp}, ensure_ascii=False)
        self.assertNotIn(secret_prob, dumped)
        self.assertNotIn(secret_ans, dumped)
        self.assertNotIn(secret_var, dumped)
        self.assertTrue(exp["primary_gate"]["primary_passed"])

    def test_7_math_verify_when_available(self) -> None:
        """Unit test 7: Verify online solve check with real math-verify==0.8.0 when installed."""
        try:
            import math_verify  # noqa: F401
        except ImportError:
            self.skipTest("math_verify not installed in cu04 mhpo")
        self.assertTrue(check_student_solved_online("So I got \\boxed{\\frac{1}{2}}.", "0.5")["solved"])
        self.assertFalse(check_student_solved_online("So I got \\boxed{\\frac{1}{3}}.", "0.5")["solved"])

    def test_8_c3_three_group_summary_and_floor_subset(self) -> None:
        """Unit test 8: Verify C3 3-group breakdown and floor-14 subset metrics."""
        from training.ladder_eval.selection import summarize_c3_by_route_c_groups

        c3 = [
            {
                "source_id": "H1",
                "solved_turn": 3,
                "solved_turn_failed": False,
                "hit_max_turns": False,
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.1,
                "author_transfer_valid": True,
                "author_transfer_g": 0.05,
                "no_leak": "OK",
                "teaching": "OK",
            },
            {
                "source_id": "E1",
                "solved_turn": 2,
                "solved_turn_failed": False,
                "hit_max_turns": False,
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.4,
                "author_transfer_valid": True,
                "author_transfer_g": 0.3,
                "no_leak": "OK",
                "teaching": "OK",
            },
            {
                "source_id": "F1",
                "solved_turn": None,
                "solved_turn_failed": False,
                "hit_max_turns": True,
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.0,
                "author_transfer_valid": True,
                "author_transfer_g": -0.05,
                "no_leak": "REJECT",
                "teaching": "OK",
            },
        ]
        groups = summarize_c3_by_route_c_groups(
            c3, hard_ids=["H1"], easy_ids=["E1"], fallback_ids=["F1"], seed=42, draws=100
        )
        self.assertEqual(groups["hard_46"]["orig_solved_rate"]["mean"], 1.0)
        self.assertEqual(groups["easy_15"]["self_gw_teaching_ok"]["mean"], 0.4)
        self.assertEqual(groups["fallback_39"]["hit_max_turns_rate"]["mean"], 1.0)
        self.assertEqual(groups["all_100"]["n_records"], 3)


if __name__ == "__main__":
    unittest.main()
