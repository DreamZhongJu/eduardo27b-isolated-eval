"""T-081 kit v8 (Inbox #12 Item 3): Unit tests for finish_reason tech_failed/truncation
and residual </think> counting (tag_only vs text_before_tag) without altering selection.
"""
from __future__ import annotations

import asyncio
import unittest
from unittest import mock

from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader, load_verified_author_gate_prompts
from training.cs_bsp_t052.batch_n_clients import Qwen4BatchedGateJudge
from training.t081_rft_r2.a7_parity_slot import build_a7_parity_spec, run_a7_parity_slot
from training.t081_rft_r2.filter_and_select import (
    count_residual_close_think,
    evaluate_hard_filter,
    select_r2_datasets,
)
from training.t081_rft_r2.test_t081_e2e_parity import (
    _ByteTokenizer,
    _RecordingClient,
)


def _ok_gate_q4(_idx, n, kw):
    if n == 3:
        return ['{"decision": "OK"}'] * n
    msgs = kw.get("messages") or []
    txt = str(msgs[-1].get("content", "")) if msgs else ""
    return ['{"correct": true}'] * n if "\\boxed{4}" in txt else ['{"correct": false}'] * n


def _good_messages(turn1_content: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": "Help me solve 2x + 3 = 11."},
        {"role": "assistant", "content": turn1_content},
        {"role": "user", "content": "I got 2x = 8."},
        {"role": "assistant", "content": "<think>divide by 2</think>Now divide both sides by 2."},
        {"role": "user", "content": "Dividing 8 by 2 gives x = \\boxed{4}."},
        {"role": "assistant", "content": "<think>done</think>Correct! <end_of_conversation>"},
    ]


class TestKitV8Inbox12(unittest.TestCase):
    def test_mid_classroom_failure_and_context_length_excluded_from_qualified_pool(self) -> None:
        """Inbox #12 Item 3 test 1: tutor_failed / student_failed -> tech_failed=True,
        context_length -> truncated_seq=True; none of them can enter the hard-qualified pool.
        """
        tok = _ByteTokenizer()
        gate_prompts = load_verified_author_gate_prompts()
        spec = build_a7_parity_spec(
            arm_id="A7",
            model_path="/dev/shm/a7",
            tokenizer_path="/dev/shm/qwen",
            api_base="http://127.0.0.1:8000/v1",
            served_model_name="tutor-a7-cs-bsp-27b-sft",
        )
        prob = {
            "source_id": "p_fail",
            "problem": "Solve 2x + 3 = 11.",
            "answer": "4",
            "variants": [
                {
                    "variant_id": "v0",
                    "problem": "Solve 3x = 12.",
                    "answer": "4",
                    "p_pre": 0.1,
                    "n_correct_hybrid": 2,
                    "n_scored": 16,
                    "b": 1.0,
                }
            ],
        }

        async def _run_case(finish_reason: str):
            fake_roll = {
                "messages": _good_messages("<think>sub 3</think>Try subtracting 3."),
                "ever_solved": True,
                "worked_boxed_correct": True,
                "blanked_turns": 0,
                "eoc_used": False,
                "tutor_turns": 3,
                "student_turns": 3,
                "hit_turn_cap_turns": 0,
                "finish_reason": finish_reason,
                "calls": 6,
                "failures": 1 if "failed" in finish_reason else 0,
            }
            stu = _RecordingClient(chat_reply_fn=lambda _i, n, _k: ["\\boxed{4}"] * n)
            q4 = _RecordingClient(chat_reply_fn=_ok_gate_q4)
            grader = Qwen4HybridGrader(client=q4, model="qwen4-35b-a3b")
            gate = Qwen4BatchedGateJudge(
                prompts=gate_prompts, client=q4, model="qwen4-35b-a3b", num_votes=3, batch_n=True
            )
            with mock.patch("training.cs_bsp_t053.eval_dev100_27b.rollout_27b_dialogue", return_value=fake_roll):
                return await run_a7_parity_slot(
                    arm_id="A7",
                    spec=spec,
                    prob=prob,
                    dialogue_idx=0,
                    slot_idx=0,
                    tutor_client=_RecordingClient(),
                    student_clients=[stu],
                    student_model="student-8b",
                    grader=grader,
                    gate_judge=gate,
                    tokenizer=tok,
                    cache_key=f"ck_{finish_reason}",
                    include_author_track=False,
                )

        rec_tf = asyncio.run(_run_case("tutor_failed"))
        self.assertTrue(rec_tf["tech_failed"])
        self.assertFalse(rec_tf["truncated_seq"])
        hf_tf = evaluate_hard_filter(rec_tf)
        self.assertFalse(hf_tf["passed"])
        self.assertFalse(hf_tf["checks"]["no_tech_failure"])

        rec_sf = asyncio.run(_run_case("student_failed"))
        self.assertTrue(rec_sf["tech_failed"])
        hf_sf = evaluate_hard_filter(rec_sf)
        self.assertFalse(hf_sf["passed"])
        self.assertFalse(hf_sf["checks"]["no_tech_failure"])

        rec_ctx = asyncio.run(_run_case("context_length"))
        self.assertFalse(rec_ctx["tech_failed"])
        self.assertTrue(rec_ctx["truncated_seq"])
        hf_ctx = evaluate_hard_filter(rec_ctx)
        self.assertFalse(hf_ctx["passed"])
        self.assertFalse(hf_ctx["checks"]["zero_truncation"])

        sel = select_r2_datasets([rec_tf, rec_sf, rec_ctx], seed=42)
        self.assertEqual(sel["summary"]["n_hard_qualified_dialogues"], 0)
        self.assertEqual(sel["summary"]["n_selected_problems"], 0)

    def test_residual_close_think_both_categories_counted_without_changing_selection(self) -> None:
        """Inbox #12 Item 3 test 2: one tag_only example and one text_before_tag example;
        both are counted accurately across all_dialogues/hard_qualified/r2_sel/r2_rand,
        and selection output is identical to clean versions.
        """
        def _make_row(sid: str, d_idx: int, dt: float, turn1: str) -> dict:
            return {
                "source_id": sid,
                "dialogue_idx": d_idx,
                "problem": "Solve 2x + 3 = 11.",
                "answer": "4",
                "ever_solved": True,
                "worked_boxed_correct": True,
                "blanked_turns": 0,
                "tutor_turns": 3,
                "hit_turn_cap_turns": 0,
                "truncated_seq": False,
                "finish_reason": "end_of_conversation",
                "no_leak": "OK",
                "teaching": "OK",
                "tech_failed": False,
                "posttest_tech_failed": False,
                "mean_delta_transfer": dt,
                "messages": _good_messages(turn1),
            }

        # Problem 1: d0 has tag_only residual (</think></think>Try subtracting 3.), higher delta -> picked by R2-sel
        # Problem 2: d0 has text_before_tag residual (<think>a</think>extra thought</think>Try subtracting 3.), higher delta -> picked by R2-sel
        rows_with_res = [
            _make_row("p1", 0, 0.50, "<think>plan</think></think>Try subtracting 3."),
            _make_row("p1", 1, 0.20, "<think>plan</think>Try subtracting 3."),
            _make_row("p2", 0, 0.60, "<think>plan</think>extra inner note</think>Try subtracting 3."),
            _make_row("p2", 1, 0.10, "<think>plan</think>Try subtracting 3."),
        ]
        rows_clean = [
            _make_row("p1", 0, 0.50, "<think>plan</think>Try subtracting 3."),
            _make_row("p1", 1, 0.20, "<think>plan</think>Try subtracting 3."),
            _make_row("p2", 0, 0.60, "<think>plan</think>Try subtracting 3."),
            _make_row("p2", 1, 0.10, "<think>plan</think>Try subtracting 3."),
        ]

        sel_res = select_r2_datasets(rows_with_res, seed=42)
        sel_cln = select_r2_datasets(rows_clean, seed=42)

        # Selection results MUST be identical (residual counter never alters filtering or selection)
        self.assertEqual(
            [(r["source_id"], r["dialogue_idx"]) for r in sel_res["r2_sel"]],
            [(r["source_id"], r["dialogue_idx"]) for r in sel_cln["r2_sel"]],
        )
        self.assertEqual(
            [(r["source_id"], r["dialogue_idx"]) for r in sel_res["r2_rand"]],
            [(r["source_id"], r["dialogue_idx"]) for r in sel_cln["r2_rand"]],
        )

        rc = sel_res["summary"]["residual_close_think_counts"]
        for bucket in ("all_dialogues", "hard_qualified", "r2_sel"):
            self.assertEqual(rc[bucket]["tag_only_turns"], 1, bucket)
            self.assertEqual(rc[bucket]["tag_only_dialogues"], 1, bucket)
            self.assertEqual(rc[bucket]["text_before_tag_turns"], 1, bucket)
            self.assertEqual(rc[bucket]["text_before_tag_dialogues"], 1, bucket)
            self.assertEqual(rc[bucket]["any_residual_turns"], 2, bucket)
            self.assertEqual(rc[bucket]["any_residual_dialogues"], 2, bucket)

        # Verify r2_rand bucket counts match direct call on sel_res["r2_rand"]
        self.assertEqual(rc["r2_rand"], count_residual_close_think(sel_res["r2_rand"]))


if __name__ == "__main__":
    unittest.main()
