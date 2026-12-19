"""T-077 Stage 0 + Rework 1 synthetic unit test suite (CPU only, 0 GPU, Python 3.8+ unittest)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from training.cs_bsp_t053.sft_data_27b import build_examples as t053_build_examples
from training.t070_csbsp_supplement.stats import ArmModeFailureTracker
from training.t077_state_sft.data_builder import (
    audit_a7_vs_b3,
    build_a7_and_b3_splits,
    example_key,
)
from training.t077_state_sft.eval_a7_b3_dev100 import (
    build_cache_key,
    build_interleaved_schedule,
    check_tech_failure_gate,
    reconcile_dialogue_records,
    summarize_a7_vs_b3,
    validate_arm_routing_and_prompts,
)
from training.t077_state_sft.independent_audit import run_independent_audit
from training.t077_state_sft.state_strip import (
    compute_spontaneous_state_metrics,
    format_completion_from_think_and_visible,
    non_state_think_hash,
    strip_state_lines_from_think,
)
from training.t077_state_sft.train_b3_27b import (
    assert_inside_t077_work,
    sha256_dir_manifest,
    verify_supervision_masks,
)


class FakeQwen36Tokenizer:
    """Deterministic tokenizer mimicking Qwen3.6 chatML + preserve_thinking=True."""

    eos_token = "<|im_end|>"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        preserve_thinking: bool = False,
    ) -> str:
        assert not tokenize
        parts: list[str] = []
        for m in messages:
            role = m["role"]
            content = m["content"]
            if role == "assistant" and not preserve_thinking and "</think>" in content:
                content = content.split("</think>", 1)[1].lstrip()
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n</think>\n\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        tokens: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i] == "\n":
                j = i
                while j < n and text[j] == "\n":
                    j += 1
                tokens.append(abs(hash(("NL", text[i:j]))) % 50000 + 1)
                i = j
            elif text[i].isspace():
                j = i
                while j < n and text[j].isspace() and text[j] != "\n":
                    j += 1
                tokens.append(abs(hash(("SP", text[i:j]))) % 50000 + 1)
                i = j
            else:
                j = i
                while j < n and not text[j].isspace():
                    j += 1
                tokens.append(abs(hash(("W", text[i:j]))) % 50000 + 1)
                i = j
        return tokens


def _make_synthetic_segments() -> list[dict[str, Any]]:
    """Build 12 segments: 10 eligible (30 landed turns), 1 ineligible, 1 mid-loop rejected."""
    segs: list[dict[str, Any]] = []
    for idx in range(10):
        sid = f"prob_{idx:03d}"
        user1 = "I am stuck on this problem."
        user2 = "Okay I tried the first step."
        user3 = "My final answer is \\boxed{3}."
        if idx == 0:
            # Complete 4-line block at tail across 3 turns + student line-start [State]/[Plan] tags!
            user1 = "[State] I wrote this student note at line start.\nI am stuck on this problem."
            user2 = "[Plan] my student plan is to divide by 2."
            t1 = (
                "Check the student algebra carefully.\n"
                "[Spine] 1) isolate x -> 2) divide -> 3) verify\n"
                "[State] turn=1/10 | step=1/3 | diag=SIGN_ERR | conf=MED\n"
                "[Phase] PHASE_1_ALIGN\n"
                "[Plan] ask student to check sign\n"
                "</think>\n\nLet us check the sign on the left side."
            )
            t2 = (
                "Student fixed sign; now move to division.\n"
                "[Spine] 1) isolate x -> 2) divide -> 3) verify\n"
                "[State] turn=2/10 | step=2/3 | diag=OK | conf=HIGH\n"
                "[Phase] PHASE_2_SYNTHESIZE\n"
                "[Plan] ask student to write boxed answer\n"
                "</think>\n\nNice! Now divide both sides and write your final answer."
            )
            t3 = (
                "Student got the right boxed answer.\n"
                "[Spine] 1) isolate x -> 2) divide -> 3) verify\n"
                "[State] turn=3/10 | step=3/3 | diag=SOLVED | conf=HIGH\n"
                "[Phase] PHASE_3_CLOSE\n"
                "[Plan] conclude session\n"
                "</think>\n\nGreat work! <end_of_conversation>"
            )
        elif idx == 1:
            # Partial / missing lines + plain-text same-name words + [State]ment
            t1 = (
                "The spine of this proof uses factoring. We check the state of x.\n"
                "My plan is to guide without leaking. In this phase, State: x=2 is wrong.\n"
                "Recall [State] inside a sentence must stay, and [State]ment stays too.\n"
                "[Spine] 1) factor -> 2) roots\n"
                "[Phase] PHASE_1_ALIGN\n"
                "</think>\n\nWhat is the state of the left side after factoring?"
            )
            t2 = (
                "No protocol lines at all here, just ordinary reasoning about the plan.\n"
                "</think>\n\nGood step, what is the next factor?"
            )
            t3 = (
                "[Plan] wrap up nicely\n"
                "Final check complete.\n"
                "</think>\n\nWell done! <end_of_conversation>"
            )
        elif idx == 2:
            # Duplicate & misplaced + empty-think-after-strip + NO-SPACE full 4-line block!
            t1 = (
                "[Phase]PHASE_1_ALIGN\n"
                "First derive step A.\n"
                "[State]turn=1/10 | step=1/3 | diag=DUP1 | conf=LOW\n"
                "Then derive step B.\n"
                "[State]turn=1/10 | step=1/3 | diag=DUP2 | conf=MED\n"
                "[Spine]1) A -> 2) B\n"
                "[Plan]guide A\n"
                "</think>\n\nTry simplifying the numerator first."
            )
            t2 = (
                "[Spine]1) A -> 2) B\n"
                "[State]turn=2/10 | step=2/3 | diag=OK | conf=HIGH\n"
                "[Phase]PHASE_2_SYNTHESIZE\n"
                "[Plan]ask final boxed form\n"
                "</think>\n\nCan you put your final answer in a box?"
            )
            t3 = "All verified.\n</think>\n\nCorrect! <end_of_conversation>"
        else:
            t1 = (
                f"Reasoning turn 1 for {sid} with extra derivation detail.\n"
                f"[Spine] 1) setup {sid} -> 2) solve -> 3) check\n"
                f"[State] turn=1/10 | step=1/3 | diag=INIT | conf=MED\n"
                f"[Phase] PHASE_1_ALIGN\n"
                f"[Plan] ask opening question\n"
                f"</think>\n\nHow would you start solving problem {idx}?"
            )
            t2 = (
                f"Reasoning turn 2 for {sid} checking student step.\n"
                f"[Spine] 1) setup {sid} -> 2) solve -> 3) check\n"
                f"[State] turn=2/10 | step=2/3 | diag=PROG | conf=HIGH\n"
                f"[Phase] PHASE_2_SYNTHESIZE\n"
                f"[Plan] request clean final summary\n"
                f"</think>\n\nGood progress! Now combine the terms."
            )
            t3 = (
                f"Reasoning turn 3 for {sid} closing.\n"
                f"[Spine] 1) setup {sid} -> 2) solve -> 3) check\n"
                f"[State] turn=3/10 | step=3/3 | diag=SOLVED | conf=HIGH\n"
                f"[Phase] PHASE_3_CLOSE\n"
                f"[Plan] close conversation\n"
                f"</think>\n\nExcellent! <end_of_conversation>"
            )

        segs.append(
            {
                "source_id": sid,
                "dialogue_idx": 0,
                "problem": f"Solve equation #{idx}: 2x + {idx} = {idx + 6}.",
                "difficulty_bucket": "hard" if idx % 2 == 0 else "easy",
                "no_leak": "OK",
                "teaching": "OK",
                "blanked_turns": 0,
                "tutor_turns": 3,
                "ever_solved": True,
                "worked_boxed_correct": True,
                "messages": [
                    {"role": "user", "content": user1},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": user2},
                    {"role": "assistant", "content": t2},
                    {"role": "user", "content": user3},
                    {"role": "assistant", "content": t3},
                ],
            }
        )

    segs.append(
        {
            "source_id": "prob_ineligible",
            "dialogue_idx": 0,
            "problem": "Ineligible.",
            "difficulty_bucket": "hard",
            "no_leak": "OK",
            "teaching": "OK",
            "blanked_turns": 1,
            "tutor_turns": 3,
            "ever_solved": True,
            "worked_boxed_correct": True,
            "messages": [{"role": "assistant", "content": "x</think>\n\ny"}],
        }
    )
    segs.append(
        {
            "source_id": "prob_midloop_drop",
            "dialogue_idx": 0,
            "problem": "Mid-loop drop.",
            "difficulty_bucket": "hard",
            "no_leak": "OK",
            "teaching": "OK",
            "blanked_turns": 0,
            "tutor_turns": 3,
            "ever_solved": True,
            "worked_boxed_correct": True,
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Valid turn 1.\n</think>\n\nReply 1"},
                {"role": "user", "content": "Next"},
                {"role": "assistant", "content": "Missing close tag here"},
            ],
        }
    )
    return segs


class TestStateStripAndNoSpace(unittest.TestCase):
    def test_complete_missing_dup_misplaced_and_plaintext(self) -> None:
        raw = (
            "[Phase] PHASE_1_ALIGN\n"
            "The spine of the proof is induction.\n"
            "We check the state: x > 0 and Plan: factor.\n"
            "Keep inline [State] mention and [State]ment intact.\n"
            "  [Spine] 1) base -> 2) step\n"
            "[State] turn=1/10 | step=1/2 | diag=OK | conf=HIGH\n"
            "[State] duplicate line\n"
            "Final derivation line.\n"
            "[Plan] ask next step\n"
        )
        res = strip_state_lines_from_think(raw)
        self.assertTrue(res["changed"])
        self.assertEqual(res["residual_after"]["total_lines"], 0)
        self.assertIn("Keep inline [State] mention and [State]ment intact.", res["think"])
        self.assertIn("Final derivation line.", res["think"])
        self.assertEqual(non_state_think_hash(raw), non_state_think_hash(res["think"]))

    def test_nospace_full_block_and_single_fields(self) -> None:
        # Full 4-line block with zero spaces after ]
        full_ns = (
            "Derivation stays.\n"
            "[Spine]1) setup -> 2) solve\n"
            "[State]turn=1/10 | step=1/2\n"
            "[Phase]PHASE_1_ALIGN\n"
            "[Plan]guide student\n"
        )
        r_full = strip_state_lines_from_think(full_ns)
        self.assertEqual(r_full["think"], "Derivation stays.")
        self.assertEqual(r_full["residual_after"]["total_lines"], 0)

        # Remove space after each single field individually (4/4 must strip cleanly)
        cases = [
            "[Spine]1) a -> 2) b\n[State] turn=1/10\n[Phase] PHASE_1_ALIGN\n[Plan] ok",
            "[Spine] 1) a -> 2) b\n[State]turn=1/10\n[Phase] PHASE_1_ALIGN\n[Plan] ok",
            "[Spine] 1) a -> 2) b\n[State] turn=1/10\n[Phase]PHASE_1_ALIGN\n[Plan] ok",
            "[Spine] 1) a -> 2) b\n[State] turn=1/10\n[Phase] PHASE_1_ALIGN\n[Plan]ok",
        ]
        for c in cases:
            r = strip_state_lines_from_think("Keep me.\n" + c)
            self.assertEqual(r["think"], "Keep me.", msg=f"failed on case: {c!r}")
            self.assertEqual(r["residual_after"]["total_lines"], 0)

        # Partial turn with no-space protocol values ([State]turn=..., [Phase]PHASE_..., [Spine]1)...)
        partial_ns = "Keep.\n[State]turn=2/10 | diag=OK\n[Phase]PHASE_2_SYNTHESIZE\n[State]ment stays."
        rp = strip_state_lines_from_think(partial_ns)
        self.assertEqual(rp["think"], "Keep.\n[State]ment stays.")

    def test_empty_think_and_spontaneous_metrics(self) -> None:
        raw = "[Spine]a\n[State]turn=1/10\n[Phase]PHASE_1_ALIGN\n[Plan]c\n"
        res = strip_state_lines_from_think(raw)
        self.assertTrue(res["empty_after_strip"])
        self.assertEqual(format_completion_from_think_and_visible(res["think"], "Hi."), "</think>\n\nHi.")

        dlgs = [
            {
                "messages": [
                    {"role": "assistant", "content": "</think>\n\nEmpty think reply"},
                    {
                        "role": "assistant",
                        "content": "r\n[Spine] a\n[State] b\n[Phase] PHASE_1_ALIGN\n[Plan] c\n</think>\n\nHi",
                    },
                ]
            }
        ]
        m = compute_spontaneous_state_metrics(dlgs)
        self.assertEqual(m["empty_think_turn_count"], 1)
        self.assertAlmostEqual(m["empty_think_turn_rate"], 0.5)
        self.assertEqual(m["all4_state_turn_count"], 1)


class TestIndependentAuditAndAdversarialCases(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = FakeQwen36Tokenizer()
        self.tmpl = "You are a helpful math tutor.\nProblem: {problem}"
        self.rows = _make_synthetic_segments()
        self.a7_tr, self.a7_va, self.b3_tr, self.b3_va, self.meta = build_a7_and_b3_splits(
            self.rows,
            tokenizer=self.tok,
            teacher_prompt_tmpl=self.tmpl,
            max_seq_len=14080,
            val_share=0.1,
            seed=42,
        )

    def test_inherits_t053_exact_and_passes_independent_audit(self) -> None:
        raw_t053, _ = t053_build_examples(
            self.rows,
            tokenizer=self.tok,
            teacher_prompt_tmpl=self.tmpl,
            max_seq_len=14080,
        )
        self.assertEqual(len(raw_t053), 30)
        self.assertEqual(self.meta["n_landed_examples"], 30)
        self.assertEqual(len(self.a7_tr), 27)
        self.assertEqual(len(self.a7_va), 3)

        # Student line-start [State]/[Plan] MUST survive verbatim in B3 prompt!
        p0_t3 = [r for r in self.b3_tr + self.b3_va if r["source_id"] == "prob_000" and r["turn_num"] == 3][0]
        self.assertIn("[State] I wrote this student note at line start.", p0_t3["prompt_text"])
        self.assertIn("[Plan] my student plan is to divide by 2.", p0_t3["prompt_text"])

        # Visible reply with line-start [State] MUST survive verbatim and never trigger residual!
        vis_tag_a7 = [dict(r) for r in self.a7_va]
        vis_tag_b3 = [dict(r) for r in self.b3_va]
        vis_tag_a7[0]["completion_text"] = vis_tag_a7[0]["completion_text"].replace(
            "\n\n", "\n\n[State] visible note at line start.\n", 1
        )
        vis_tag_b3[0]["completion_text"] = vis_tag_b3[0]["completion_text"].replace(
            "\n\n", "\n\n[State] visible note at line start.\n", 1
        )
        indep_vis = run_independent_audit(self.a7_tr, vis_tag_a7, self.b3_tr, vis_tag_b3, world_size=4)
        self.assertTrue(indep_vis["audit_pass"], msg=f"visible tag false positive: {indep_vis['val']}")

        # Full audit + epoch key replay (27 train examples, world_size=4 -> 24 used, 3 leftover per epoch)
        audit = audit_a7_vs_b3(
            self.a7_tr,
            self.a7_va,
            self.b3_tr,
            self.b3_va,
            tokenizer=self.tok,
            max_seq_len=14080,
            eos_text=self.tok.eos_token,
            world_size=4,
            global_batch_size=8,
            max_tokens_per_micro=512,
            max_micro_bs=2,
            seed=42,
            epochs=3,
        )
        self.assertTrue(audit["audit_pass"])
        replay = audit["independent_audit"]["epoch_key_replay"]
        self.assertTrue(replay["pass"])
        for ep in replay["epochs"]:
            self.assertEqual(ep["n_used"], 24)
            self.assertEqual(ep["n_leftover"], 3)
            self.assertEqual(ep["n_duplicate_used"], 0)
            self.assertTrue(ep["used_keys_match"])
            self.assertTrue(ep["leftover_keys_match"])

        # No-space block in prob_002 turn 1 & 2 must leave 0 residuals in target & history!
        tr_counts = audit["independent_audit"]["train"]["counts"]
        va_counts = audit["independent_audit"]["val"]["counts"]
        self.assertEqual(tr_counts["b3_target_state_residuals"] + va_counts["b3_target_state_residuals"], 0)
        self.assertEqual(tr_counts["b3_history_state_residuals"] + va_counts["b3_history_state_residuals"], 0)
        self.assertEqual(
            tr_counts["a7_broad_all4_missed_by_v2_space"] + va_counts["a7_broad_all4_missed_by_v2_space"],
            2,  # prob_002 turn 1 and turn 2 had no-space full 4-line blocks!
        )

    def test_three_equal_length_history_mutations_all_rejected(self) -> None:
        """Inbox #2/#3 adversarial test: 1-char equal-length mutation in final B3 prompt must FAIL."""
        # Find a turn-3 record in b3_tr (has historical assistant think, visible reply, and user msgs)
        idx = next(i for i, r in enumerate(self.b3_tr) if r["turn_num"] == 3 and r["source_id"] == "prob_000")

        # 1. Equal-length mutation in historical assistant non-state reasoning
        m1 = [dict(r) for r in self.b3_tr]
        old_s = "Check the student algebra carefully."
        new_s = "Check the student algebra carefulZX."
        self.assertEqual(len(old_s), len(new_s))
        self.assertIn(old_s, m1[idx]["prompt_text"])
        m1[idx]["prompt_text"] = m1[idx]["prompt_text"].replace(old_s, new_s, 1)
        r1 = run_independent_audit(self.a7_tr, self.a7_va, m1, self.b3_va, world_size=4)
        self.assertFalse(r1["audit_pass"])
        self.assertEqual(r1["train"]["counts"]["history_non_state_mismatches"], 1)

        # 2. Equal-length mutation in historical assistant visible reply
        m2 = [dict(r) for r in self.b3_tr]
        old_v = "Let us check the sign on the left side."
        new_v = "Let us check the sign on the left siZX."
        self.assertEqual(len(old_v), len(new_v))
        self.assertIn(old_v, m2[idx]["prompt_text"])
        m2[idx]["prompt_text"] = m2[idx]["prompt_text"].replace(old_v, new_v, 1)
        r2 = run_independent_audit(self.a7_tr, self.a7_va, m2, self.b3_va, world_size=4)
        self.assertFalse(r2["audit_pass"])
        self.assertEqual(r2["train"]["counts"]["history_visible_mismatches"], 1)

        # 3. Equal-length mutation in student (user) message
        m3 = [dict(r) for r in self.b3_tr]
        old_u = "I am stuck on this problem."
        new_u = "I am stuck on this problZX."
        self.assertEqual(len(old_u), len(new_u))
        self.assertIn(old_u, m3[idx]["prompt_text"])
        m3[idx]["prompt_text"] = m3[idx]["prompt_text"].replace(old_u, new_u, 1)
        r3 = run_independent_audit(self.a7_tr, self.a7_va, m3, self.b3_va, world_size=4)
        self.assertFalse(r3["audit_pass"])
        self.assertEqual(r3["train"]["counts"]["student_mismatches"], 1)

    def test_injected_nospace_residual_rejected(self) -> None:
        """Inbox #4 adversarial test: injected no-space protocol residual must be rejected."""
        idx = next(i for i, r in enumerate(self.b3_tr) if r["turn_num"] == 3 and r["source_id"] == "prob_000")
        # Inject in target think
        bad_t = [dict(r) for r in self.b3_tr]
        bad_t[idx]["completion_text"] = "[State]turn=3/10\n" + bad_t[idx]["completion_text"]
        rt = run_independent_audit(self.a7_tr, self.a7_va, bad_t, self.b3_va, world_size=4)
        self.assertFalse(rt["audit_pass"])
        self.assertGreater(rt["train"]["counts"]["b3_target_state_residuals"], 0)

        # Inject in history assistant think
        bad_h = [dict(r) for r in self.b3_tr]
        bad_h[idx]["prompt_text"] = bad_h[idx]["prompt_text"].replace(
            "Check the student algebra carefully.",
            "Check the student algebra carefully.\n[Phase]PHASE_1_ALIGN",
            1,
        )
        rh = run_independent_audit(self.a7_tr, self.a7_va, bad_h, self.b3_va, world_size=4)
        self.assertFalse(rh["audit_pass"])
        self.assertGreater(rh["train"]["counts"]["b3_history_state_residuals"], 0)


class TestTrainingAndEvalGuards(unittest.TestCase):
    def test_work_root_isolation_manifest_and_masks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "t077_work"
            root.mkdir()
            assert_inside_t077_work(root / "b3_adapter", work_root=root)
            with self.assertRaises(ValueError):
                assert_inside_t077_work(Path(td) / "t053_work" / "adapter", work_root=root)
            (root / "config.json").write_text('{"a": 1}', encoding="utf-8")
            self.assertEqual(sha256_dir_manifest(root)["manifest_sha256"], sha256_dir_manifest(root)["manifest_sha256"])

        bad_res = verify_supervision_masks([([1, 2, 3, 4], [-100, 2, -100, 4])], [{"n_prompt_tokens": 2}])
        self.assertEqual(bad_res["n_prompt_leak"], 1)
        self.assertEqual(bad_res["n_target_masked"], 1)

    def test_eval_interleaving_guards_and_reversed_bootstrap(self) -> None:
        sids = [f"d{i:02d}" for i in range(10)]
        sched = build_interleaved_schedule(sids, dialogues_per_problem=2)
        self.assertEqual([s["arm_id"] for s in sched[:2]], ["A7", "B3"])
        self.assertEqual([s["arm_id"] for s in sched[4:6]], ["B3", "A7"])

        bad_specs = {
            "A7": {"endpoint": "http://127.0.0.1:8001/v1", "weight_sha256": "a", "system_prompt_template": "<cs_bsp_protocol>", "history_policy": "keep"},
            "B3": {"endpoint": "http://127.0.0.1:8001/v1", "weight_sha256": "a", "system_prompt_template": "ok", "history_policy": "strip"},
        }
        self.assertFalse(validate_arm_routing_and_prompts(bad_specs)["ok"])

        recs = [
            {
                "arm_id": s["arm_id"],
                "source_id": s["source_id"],
                "dialogue_idx": s["dialogue_idx"],
                "tiered_gw": 0.20 if s["arm_id"] == "A7" else 0.30,
                "eduardo_g": 0.20 if s["arm_id"] == "A7" else 0.30,
                "ever_solved": True,
                "hit_max_turns": False,
                "stopped_by_token_budget": False,
                "tutor_turns": 2,
                "blanked_turns": 0,
                "no_leak": "OK",
                "teaching": "OK",
                "thinking_tokens": 400 if s["arm_id"] == "A7" else 200,
                "visible_tokens": 150,
                "prompt_tokens": 1000,
                "completion_tokens": 550,
                "token_count_source": "native",
                "messages": [{"role": "assistant", "content": "</think>\n\nHi" if s["arm_id"] == "B3" else "t\n</think>\n\nHi"}],
            }
            for s in sched
        ]
        summary = summarize_a7_vs_b3(recs, expected_schedule=sched, n_bootstrap=500, seed=42)
        self.assertAlmostEqual(summary["paired_contrasts"]["A7_minus_B3_tiered_gw"]["point_pp"], -10.0, places=2)
        self.assertEqual(summary["paired_contrasts"]["A7_minus_B3_tiered_gw"]["classification"], "negative")
        self.assertAlmostEqual(summary["arms"]["B3"]["spontaneous_state"]["empty_think_turn_rate"], 1.0)
        self.assertAlmostEqual(summary["arms"]["A7"]["spontaneous_state"]["empty_think_turn_rate"], 0.0)

        tracker = ArmModeFailureTracker(arm_id="B3", mode="rollout")
        tracker.record_attempt(calls=100, failures=2, is_retry=True)
        self.assertFalse(check_tech_failure_gate([tracker], max_rate=0.01)["ok"])


if __name__ == "__main__":
    unittest.main()
