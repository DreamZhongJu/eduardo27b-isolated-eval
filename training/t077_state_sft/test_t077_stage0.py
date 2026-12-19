"""T-077 Stage 0 synthetic unit test suite (CPU only, 0 GPU, Python 3.8+ unittest compatible)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from training.cs_bsp_t053.sft_data_27b import split_train_val
from training.t070_csbsp_supplement.stats import ArmModeFailureTracker
from training.t077_state_sft.data_builder import (
    audit_a7_vs_b3,
    build_a7_and_b3_examples,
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
from training.t077_state_sft.state_strip import (
    classify_state_presence,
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
    """Deterministic whitespace+newline tokenizer mimicking Qwen3.6 preserve_thinking=True."""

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
        # Tokenize by splitting into lines and words while keeping exact prefix property
        # except merging consecutive newlines to test BPE newline-merge safety!
        tokens: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i] == "\n":
                j = i
                while j < n and text[j] == "\n":
                    j += 1
                tok = text[i:j]
                tokens.append(abs(hash(("NL", tok))) % 50000 + 1)
                i = j
            elif text[i].isspace():
                j = i
                while j < n and text[j].isspace() and text[j] != "\n":
                    j += 1
                tok = text[i:j]
                tokens.append(abs(hash(("SP", tok))) % 50000 + 1)
                i = j
            else:
                j = i
                while j < n and not text[j].isspace():
                    j += 1
                tok = text[i:j]
                tokens.append(abs(hash(("W", tok))) % 50000 + 1)
                i = j
        return tokens


def _make_synthetic_segments() -> list[dict[str, Any]]:
    """Build 12 synthetic segments covering all T-077 edge cases (including 10+ eligible problems)."""
    segs: list[dict[str, Any]] = []
    # 10 eligible multi-turn segments across 10 problems
    for idx in range(10):
        sid = f"prob_{idx:03d}"
        if idx == 0:
            # Complete 4-line block at tail across 3 turns (history repeated)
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
            # Partial / missing lines (only Spine + Phase) + plain-text same-name words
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
            # Duplicate & misplaced status lines + empty-think-after-strip turn!
            t1 = (
                "[Phase] PHASE_1_ALIGN\n"
                "First derive step A.\n"
                "[State] turn=1/10 | step=1/3 | diag=DUP1 | conf=LOW\n"
                "Then derive step B.\n"
                "[State] turn=1/10 | step=1/3 | diag=DUP2 | conf=MED\n"
                "[Spine] 1) A -> 2) B\n"
                "[Plan] guide A\n"
                "</think>\n\nTry simplifying the numerator first."
            )
            # Turn 2: ONLY status lines in think -> becomes empty think after B3 strip!
            t2 = (
                "[Spine] 1) A -> 2) B\n"
                "[State] turn=2/10 | step=2/3 | diag=OK | conf=HIGH\n"
                "[Phase] PHASE_2_SYNTHESIZE\n"
                "[Plan] ask final boxed form\n"
                "</think>\n\nCan you put your final answer in a box?"
            )
            t3 = (
                "All verified.\n"
                "</think>\n\nCorrect! <end_of_conversation>"
            )
        else:
            # Standard 3-turn complete segments for step-plan replay testing (30+ turns total)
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
                    {"role": "user", "content": "I am stuck on this problem."},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "Okay I tried the first step."},
                    {"role": "assistant", "content": t2},
                    {"role": "user", "content": "My final answer is \\boxed{3}."},
                    {"role": "assistant", "content": t3},
                ],
            }
        )

    # Segment 10: ineligible (blanked_turns > 0) -> must be filtered by A7
    segs.append(
        {
            "source_id": "prob_ineligible",
            "dialogue_idx": 0,
            "problem": "Ineligible problem.",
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
    # Segment 11: mid-loop rejected (turn 1 ok, turn 2 missing </think>) -> tests landed vs midloop count
    segs.append(
        {
            "source_id": "prob_midloop_drop",
            "dialogue_idx": 0,
            "problem": "Mid-loop drop problem.",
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


class TestStateStrip(unittest.TestCase):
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
        self.assertFalse(res["empty_after_strip"])
        self.assertEqual(res["lines_removed"], 5)
        self.assertEqual(res["residual_after"]["total_lines"], 0)
        self.assertIn("The spine of the proof is induction.", res["think"])
        self.assertIn("We check the state: x > 0 and Plan: factor.", res["think"])
        self.assertIn("Keep inline [State] mention and [State]ment intact.", res["think"])
        self.assertIn("Final derivation line.", res["think"])
        self.assertEqual(non_state_think_hash(raw), non_state_think_hash(res["think"]))

    def test_empty_think_after_strip(self) -> None:
        raw = "[Spine] a\n[State] b\n[Phase] PHASE_1_ALIGN\n[Plan] c\n"
        res = strip_state_lines_from_think(raw)
        self.assertTrue(res["empty_after_strip"])
        self.assertEqual(res["think"], "")
        comp = format_completion_from_think_and_visible(res["think"], "Hello student.")
        self.assertEqual(comp, "</think>\n\nHello student.")

    def test_spontaneous_state_metrics(self) -> None:
        dlgs = [
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "r\n[Spine] a\n[State] b\n[Phase] PHASE_1_ALIGN\n[Plan] c\n</think>\n\nHi",
                    },
                    {"role": "assistant", "content": "plain think\n</think>\n\nNext"},
                ]
            },
            {
                "messages": [
                    {"role": "assistant", "content": "[Spine] only one\n</think>\n\nTry"},
                    {"role": "assistant", "content": "no state\n</think>\n\n"},
                ]
            },
        ]
        m = compute_spontaneous_state_metrics(dlgs)
        self.assertEqual(m["turn_denominator"], 4)
        self.assertEqual(m["dialogue_denominator"], 2)
        self.assertEqual(m["spine_turn_count"], 2)
        self.assertEqual(m["all4_state_turn_count"], 1)
        self.assertEqual(m["any_state_turn_count"], 2)
        self.assertEqual(m["dialogue_all4_state_count"], 1)
        self.assertAlmostEqual(m["dialogue_all4_state_rate"], 0.5)


class TestDualPathDataBuilderAndAudit(unittest.TestCase):
    def test_a7_b3_build_audit_and_step_plan_replay(self) -> None:
        tok = FakeQwen36Tokenizer()
        tmpl = "You are a helpful math tutor.\nProblem: {problem}"
        rows = _make_synthetic_segments()

        a7_all, b3_all, meta = build_a7_and_b3_examples(
            rows, tokenizer=tok, teacher_prompt_tmpl=tmpl, max_seq_len=14080
        )
        # 10 eligible segments * 3 turns = 30 landed; mid-loop built 31 (segment 11 turn 1 dropped)
        self.assertEqual(meta["segments_with_examples"], 10)
        self.assertEqual(meta["problems_covered"], 10)
        self.assertEqual(meta["n_landed_examples"], 30)
        self.assertEqual(meta["examples_built_midloop"], 31)
        self.assertEqual(len(a7_all), 30)
        self.assertEqual(len(b3_all), 30)

        a7_tr, a7_va = split_train_val(a7_all, val_share=0.1, seed=42)
        b3_tr, b3_va = split_train_val(b3_all, val_share=0.1, seed=42)

        audit = audit_a7_vs_b3(
            a7_tr,
            a7_va,
            b3_tr,
            b3_va,
            tokenizer=tok,
            max_seq_len=14080,
            eos_text=tok.eos_token,
            world_size=4,
            global_batch_size=8,
            max_tokens_per_micro=512,
            max_micro_bs=2,
            seed=42,
            epochs=3,
            dev100_source_ids={"dev_001", "dev_002"},
        )
        self.assertTrue(audit["audit_pass"], msg=f"hard_checks={audit['hard_checks']}")
        self.assertEqual(audit["counts"]["train_key_mismatches"], 0)
        self.assertEqual(audit["counts"]["val_key_mismatches"], 0)
        self.assertEqual(audit["counts"]["non_state_think_mismatches"], 0)
        self.assertEqual(audit["counts"]["visible_reply_mismatches"], 0)
        self.assertEqual(audit["counts"]["b3_target_state_residuals"], 0)
        self.assertEqual(audit["counts"]["b3_history_state_residuals"], 0)
        self.assertEqual(audit["counts"]["b3_prefix_violations"], 0)
        self.assertEqual(audit["counts"]["b3_mask_check_failures"], 0)
        self.assertEqual(audit["counts"]["b3_empty_think_after_strip"], 1)
        self.assertLess(
            audit["tokens"]["b3_supervised_all"]["total"],
            audit["tokens"]["a7_supervised_all"]["total"],
        )
        self.assertLess(
            audit["tokens"]["b3_prompt_all"]["total"],
            audit["tokens"]["a7_prompt_all"]["total"],
        )
        self.assertTrue(audit["step_plan_replay"]["plan_exact_match_a7"])
        self.assertEqual(
            audit["step_plan_replay"]["a7_total_opt_steps"],
            audit["step_plan_replay"]["b3_replay_total_opt_steps"],
        )
        self.assertEqual(
            audit["key_hashes"]["a7_train_keys_sha256"],
            audit["key_hashes"]["b3_train_keys_sha256"],
        )

    def test_audit_catches_residual_and_visible_mutation(self) -> None:
        tok = FakeQwen36Tokenizer()
        tmpl = "Problem: {problem}"
        a7_all, b3_all, _ = build_a7_and_b3_examples(
            _make_synthetic_segments(), tokenizer=tok, teacher_prompt_tmpl=tmpl
        )
        a7_tr, a7_va = split_train_val(a7_all, val_share=0.1, seed=42)
        b3_tr, b3_va = split_train_val(b3_all, val_share=0.1, seed=42)

        # Inject a leaked [Plan] line in B3 completion and mutate visible reply
        bad_b3_tr = [dict(r) for r in b3_tr]
        bad_b3_tr[0]["completion_text"] = "[Plan] leaked\n" + bad_b3_tr[0]["completion_text"] + " EXTRA"
        audit = audit_a7_vs_b3(a7_tr, a7_va, bad_b3_tr, b3_va, eos_text=tok.eos_token, world_size=4)
        self.assertFalse(audit["audit_pass"])
        self.assertFalse(audit["hard_checks"]["zero_state_residuals_ok"])
        self.assertFalse(audit["hard_checks"]["non_state_content_ok"])


class TestTrainingGuards(unittest.TestCase):
    def test_work_root_isolation_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "t077_work"
            root.mkdir()
            assert_inside_t077_work(root / "b3_adapter", work_root=root)
            with self.assertRaises(ValueError):
                assert_inside_t077_work(Path(td) / "t053_work" / "adapter", work_root=root)

            (root / "config.json").write_text('{"a": 1}', encoding="utf-8")
            m1 = sha256_dir_manifest(root)
            m2 = sha256_dir_manifest(root)
            self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])
            self.assertEqual(m1["n_files"], 1)

    def test_supervision_mask_guard(self) -> None:
        ok_res = verify_supervision_masks(
            [([1, 2, 3, 4], [-100, -100, 3, 4])],
            [{"n_prompt_tokens": 2}],
        )
        self.assertEqual(ok_res["n_prompt_leak"], 0)
        self.assertEqual(ok_res["n_target_masked"], 0)
        bad_res = verify_supervision_masks(
            [([1, 2, 3, 4], [-100, 2, -100, 4])],
            [{"n_prompt_tokens": 2}],
        )
        self.assertEqual(bad_res["n_prompt_leak"], 1)
        self.assertEqual(bad_res["n_target_masked"], 1)


class TestEvalGuardsAndStats(unittest.TestCase):
    def test_interleaving_routing_cache_and_reconciliation(self) -> None:
        sched = build_interleaved_schedule(["p0", "p1", "p2"], dialogues_per_problem=2)
        self.assertEqual(len(sched), 12)
        self.assertEqual([s["arm_id"] for s in sched[:2]], ["A7", "B3"])
        self.assertEqual([s["arm_id"] for s in sched[4:6]], ["B3", "A7"])

        good_specs = {
            "A7": {
                "endpoint": "http://127.0.0.1:8001/v1",
                "weight_sha256": "aaa",
                "system_prompt_template": "Standard 21-line prompt {problem}",
                "history_policy": "keep",
            },
            "B3": {
                "endpoint": "http://127.0.0.1:8002/v1",
                "weight_sha256": "bbb",
                "system_prompt_template": "Standard 21-line prompt {problem}",
                "history_policy": "keep",
            },
        }
        self.assertTrue(validate_arm_routing_and_prompts(good_specs)["ok"])

        # Prompt contamination & endpoint collision
        bad_specs = {
            "A7": {**good_specs["A7"], "system_prompt_template": "<cs_bsp_protocol> bad"},
            "B3": {**good_specs["B3"], "endpoint": good_specs["A7"]["endpoint"]},
        }
        v = validate_arm_routing_and_prompts(bad_specs)
        self.assertFalse(v["ok"])
        self.assertGreaterEqual(len(v["errors"]), 2)

        # Cache key binding & missing/duplicate/out-of-order reconciliation
        ck = {
            (s["arm_id"], s["source_id"], s["dialogue_idx"]): build_cache_key(
                run_version="v1",
                arm_id=s["arm_id"],
                weight_sha256=good_specs[s["arm_id"]]["weight_sha256"],
                template_sha256="tmpl",
                prompt_sha256="prm",
                history_policy="keep",
                source_id=s["source_id"],
                dialogue_idx=s["dialogue_idx"],
            )
            for s in sched
        }
        recs = [
            {
                "arm_id": s["arm_id"],
                "source_id": s["source_id"],
                "dialogue_idx": s["dialogue_idx"],
                "cache_key": ck[(s["arm_id"], s["source_id"], s["dialogue_idx"])],
            }
            for s in reversed(sched)  # out-of-order should still reconcile cleanly
        ]
        self.assertTrue(reconcile_dialogue_records(recs, expected_schedule=sched, expected_cache_keys=ck)["ok"])

        # Missing + duplicate + bad cache key
        bad_recs = recs[:-1] + [recs[0]]
        bad_recs[1] = {**bad_recs[1], "cache_key": "wrong_cache"}
        r_bad = reconcile_dialogue_records(bad_recs, expected_schedule=sched, expected_cache_keys=ck)
        self.assertFalse(r_bad["ok"])
        self.assertEqual(r_bad["missing_count"], 1)
        self.assertEqual(r_bad["duplicate_count"], 1)
        self.assertEqual(r_bad["cache_mismatch_count"], 1)

    def test_paired_bootstrap_sign_reversed_and_tech_failure_gate(self) -> None:
        sids = [f"d{i:02d}" for i in range(10)]
        sched = build_interleaved_schedule(sids, dialogues_per_problem=2)
        recs: list[dict[str, Any]] = []
        for s in sched:
            is_a7 = s["arm_id"] == "A7"
            # Reversed direction test: B3 > A7 by +0.10 -> A7 - B3 must be -10.0 pp (negative preserved)
            gw = 0.20 if is_a7 else 0.30
            recs.append(
                {
                    "arm_id": s["arm_id"],
                    "source_id": s["source_id"],
                    "dialogue_idx": s["dialogue_idx"],
                    "tiered_gw": gw,
                    "eduardo_g": gw,
                    "ever_solved": True,
                    "hit_max_turns": (s["dialogue_idx"] == 1 and not is_a7),
                    "stopped_by_token_budget": False,
                    "tutor_turns": 4,
                    "blanked_turns": 1 if (s["dialogue_idx"] == 0 and is_a7) else 0,
                    "no_leak": "OK",
                    "teaching": "OK",
                    "thinking_tokens": 500 if is_a7 else 350,
                    "visible_tokens": 200,
                    "prompt_tokens": 1200,
                    "completion_tokens": 700 if is_a7 else 550,
                    "token_count_source": "native",
                    "messages": [
                        {
                            "role": "assistant",
                            "content": "[Spine] a\n[State] b\n[Phase] PHASE_1_ALIGN\n[Plan] c\n</think>\n\nHi"
                            if is_a7
                            else "plain\n</think>\n\nHi",
                        }
                    ],
                }
            )
        summary = summarize_a7_vs_b3(recs, expected_schedule=sched, n_bootstrap=500, seed=42)
        self.assertTrue(summary["reconciliation"]["ok"])
        c = summary["paired_contrasts"]["A7_minus_B3_tiered_gw"]
        self.assertAlmostEqual(c["point_pp"], -10.0, places=2)
        self.assertEqual(c["classification"], "negative")
        self.assertAlmostEqual(summary["arms"]["A7"]["spontaneous_state"]["all4_state_turn_rate"], 1.0)
        self.assertAlmostEqual(summary["arms"]["B3"]["spontaneous_state"]["all4_state_turn_rate"], 0.0)

        tracker = ArmModeFailureTracker(arm_id="B3", mode="rollout")
        tracker.record_attempt(calls=100, failures=1, is_retry=False)
        self.assertTrue(check_tech_failure_gate([tracker], max_rate=0.01)["ok"])  # 1/100 == 1.0%
        tracker.record_attempt(calls=1, failures=1, is_retry=True)
        self.assertFalse(check_tech_failure_gate([tracker], max_rate=0.01)["ok"])  # 2/101 > 1.0%


if __name__ == "__main__":
    unittest.main()
