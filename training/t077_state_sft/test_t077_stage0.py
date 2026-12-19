"""T-077 Stage 0 + Rework 2 synthetic unit test suite (CPU only, 0 GPU, Python 3.8+ unittest)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from training.cs_bsp_t053.sft_data_27b import build_examples as t053_build_examples, write_jsonl
from training.t070_csbsp_supplement.stats import ArmModeFailureTracker
from training.t077_state_sft.data_builder import (
    assert_fresh_output_dir,
    build_a7_and_b3_splits,
    main as data_builder_main,
)
from training.t077_state_sft.eval_a7_b3_dev100 import (
    build_interleaved_schedule,
    check_tech_failure_gate,
    summarize_a7_vs_b3,
    validate_arm_routing_and_prompts,
)
from training.t077_state_sft.independent_audit import (
    main as indep_audit_main,
    run_independent_audit,
)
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
    """Faithful mock of ``qwen36_27b_chat_template.jinja`` lines 87-106 + BPE newline-merge check."""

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
            if role == "assistant":
                reasoning = ""
                if "</think>" in content:
                    reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n").strip()
                    vis = content.split("</think>")[-1].lstrip("\n")
                else:
                    vis = content
                if preserve_thinking:
                    # Exact qwen36_27b_chat_template.jinja line 103:
                    # '<think>\n' + reasoning_content + '\n</think>\n\n' + content
                    rendered = "<think>\n" + reasoning + "\n</think>\n\n" + vis
                else:
                    rendered = vis
                parts.append(f"<|im_start|>assistant\n{rendered}<|im_end|>\n")
            else:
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
    """Build 12 segments covering all normal, no-space, empty-value, partial, and empty-think cases."""
    segs: list[dict[str, Any]] = []
    for idx in range(10):
        sid = f"prob_{idx:03d}"
        user1 = "I am stuck on this problem."
        user2 = "Okay I tried the first step."
        user3 = "My final answer is \\boxed{3}."
        if idx == 0:
            # Complete 4-line block + student line-start [State]/[Plan] tags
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
            # Partial block with standalone no-space [Plan]guide student + plain-text same-name words
            t1 = (
                "The spine of this proof uses factoring. We check the state of x.\n"
                "My plan is to guide without leaking. In this phase, State: x=2 is wrong.\n"
                "Recall [State] inside a sentence must stay, and [State]ment stays too.\n"
                "[Plan]guide student\n"
                "</think>\n\nWhat is the state of the left side after factoring?"
            )
            t2 = (
                "No protocol lines at all here, just ordinary reasoning about the plan.\n"
                "</think>\n\nGood step, what is the next factor?"
            )
            t3 = (
                "[Plan]guide student to close\n"
                "Final check complete.\n"
                "</think>\n\nWell done! <end_of_conversation>"
            )
        elif idx == 2:
            # No-space full 4-line block + empty-think-after-strip in turn 1 AND turn 2 (tests empty-think in history!)
            t1 = (
                "[Spine]1) A -> 2) B\n"
                "[State]turn=1/10 | step=1/3 | diag=OK | conf=LOW\n"
                "[Phase]PHASE_1_ALIGN\n"
                "[Plan]guide A\n"
                "</think>\n\nTry simplifying the numerator first."
            )
            t2 = (
                "[Spine] 1) A -> 2) B\n"
                "[State]\n"
                "[Phase] PHASE_2_SYNTHESIZE\n"
                "[Plan]\n"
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


class TestStateStripRework2(unittest.TestCase):
    def test_partial_nospace_plan_and_empty_value_tags(self) -> None:
        # Standalone partial [Plan]guide student must be stripped while sparing [State]ment & [Plan]ning
        raw = "Keep derivation.\n[Plan]guide student\n[State]ment stays.\n[Plan]ning stays.\n"
        r = strip_state_lines_from_think(raw)
        self.assertEqual(r["think"], "Keep derivation.\n[State]ment stays.\n[Plan]ning stays.")
        self.assertEqual(r["residual_after"]["total_lines"], 0)

        # Complete block with empty-value [State]\n and [Plan]\n
        raw_ev = "Keep.\n[Spine] 1) a\n[State]\n[Phase] PHASE_1_ALIGN\n[Plan]\n"
        r_ev = strip_state_lines_from_think(raw_ev)
        self.assertEqual(r_ev["think"], "Keep.")
        self.assertEqual(r_ev["residual_after"]["total_lines"], 0)

        # All 4 single-field no-space variants
        for c in (
            "[Spine]1) a\n[State] turn=1\n[Phase] PHASE_1_ALIGN\n[Plan] ok",
            "[Spine] 1) a\n[State]turn=1\n[Phase] PHASE_1_ALIGN\n[Plan] ok",
            "[Spine] 1) a\n[State] turn=1\n[Phase]PHASE_1_ALIGN\n[Plan] ok",
            "[Spine] 1) a\n[State] turn=1\n[Phase] PHASE_1_ALIGN\n[Plan]ok",
        ):
            rr = strip_state_lines_from_think("Keep.\n" + c)
            self.assertEqual(rr["think"], "Keep.")
            self.assertEqual(rr["residual_after"]["total_lines"], 0)

    def test_empty_think_and_spontaneous_metrics(self) -> None:
        raw = "[Spine]a\n[State]turn=1/10\n[Phase]PHASE_1_ALIGN\n[Plan]c\n"
        res = strip_state_lines_from_think(raw)
        self.assertTrue(res["empty_after_strip"])
        self.assertEqual(format_completion_from_think_and_visible(res["think"], "Hi."), "</think>\n\nHi.")
        m = compute_spontaneous_state_metrics(
            [{"messages": [{"role": "assistant", "content": "</think>\n\nHi"}]}]
        )
        self.assertEqual(m["empty_think_turn_count"], 1)
        self.assertAlmostEqual(m["empty_think_turn_rate"], 1.0)


class TestNativeEmptyThinkAndAdversarialAudit(unittest.TestCase):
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

    def test_native_two_newline_empty_think_history_and_missing_newline_rejected(self) -> None:
        # prob_002 turn 1 & turn 2 become empty-think -> in turn 3 prompt, history MUST have <think>\n\n</think>\n\n!
        p2_t3 = [r for r in self.b3_tr + self.b3_va if r["source_id"] == "prob_002" and r["turn_num"] == 3][0]
        self.assertIn("<think>\n\n</think>\n\nTry simplifying the numerator first.", p2_t3["prompt_text"])
        self.assertIn("<think>\n\n</think>\n\nCan you put your final answer in a box?", p2_t3["prompt_text"])

        # Independent audit with tokenizer passes 100% (including prob_001 partial [Plan]guide student!)
        indep = run_independent_audit(
            self.a7_tr,
            self.a7_va,
            self.b3_tr,
            self.b3_va,
            tokenizer=self.tok,
            eos_text=self.tok.eos_token,
            world_size=4,
            global_batch_size=8,
            max_tokens_per_micro=512,
            max_micro_bs=2,
        )
        self.assertTrue(indep["audit_pass"], msg=f"train={indep['train']['counts']} val={indep['val']['counts']}")

        # Adversarial: remove ONE newline from empty-think history (<think>\n\n</think> -> <think>\n</think>) -> MUST FAIL!
        all_tr = [dict(r) for r in self.b3_tr]
        idx_p2 = next((i for i, r in enumerate(all_tr) if r["source_id"] == "prob_002" and r["turn_num"] == 3), None)
        if idx_p2 is not None:
            all_tr[idx_p2]["prompt_text"] = all_tr[idx_p2]["prompt_text"].replace(
                "<think>\n\n</think>\n\nTry simplifying",
                "<think>\n</think>\n\nTry simplifying",
                1,
            )
            bad = run_independent_audit(self.a7_tr, self.a7_va, all_tr, self.b3_va, tokenizer=self.tok, world_size=4)
            self.assertFalse(bad["audit_pass"])
            self.assertEqual(bad["train"]["counts"]["history_render_mismatches"], 1)
            self.assertEqual(bad["train"]["counts"]["native_template_rerender_mismatches"], 1)

    def test_empty_value_tag_reconciliation_v2_exact_vs_v3_buggy(self) -> None:
        # prob_002 turn 2 has [State]\n and [Plan]\n (empty values):
        # broad=all4, v2_exact=all4, v3_buggy=not_all4 -> explains 3314/3313/3311!
        indep = run_independent_audit(self.a7_tr, self.a7_va, self.b3_tr, self.b3_va, world_size=4)
        tr_c = indep["train"]["counts"]
        va_c = indep["val"]["counts"]
        self.assertEqual(
            tr_c["a7_v2_exact_all4_missed_by_v3_keepends_bug"] + va_c["a7_v2_exact_all4_missed_by_v3_keepends_bug"],
            1,
        )
        self.assertEqual(
            tr_c["a7_broad_all4_missed_by_v2_exact"] + va_c["a7_broad_all4_missed_by_v2_exact"],
            1,  # prob_002 turn 1 had no-space [Spine]1)...
        )

    def test_three_equal_length_history_mutations_and_student_tags(self) -> None:
        p0_t3 = [r for r in self.b3_tr + self.b3_va if r["source_id"] == "prob_000" and r["turn_num"] == 3][0]
        self.assertIn("[State] I wrote this student note at line start.", p0_t3["prompt_text"])
        self.assertIn("[Plan] my student plan is to divide by 2.", p0_t3["prompt_text"])

        idx = next(i for i, r in enumerate(self.b3_tr) if r["turn_num"] == 3 and r["source_id"] == "prob_000")
        for old_s, new_s, err_field in (
            ("Check the student algebra carefully.", "Check the student algebra carefulZX.", "history_non_state_mismatches"),
            ("Let us check the sign on the left side.", "Let us check the sign on the left siZX.", "history_visible_mismatches"),
            ("I am stuck on this problem.", "I am stuck on this problZX.", "student_mismatches"),
        ):
            self.assertEqual(len(old_s), len(new_s))
            mut = [dict(r) for r in self.b3_tr]
            mut[idx]["prompt_text"] = mut[idx]["prompt_text"].replace(old_s, new_s, 1)
            r = run_independent_audit(self.a7_tr, self.a7_va, mut, self.b3_va, world_size=4)
            self.assertFalse(r["audit_pass"])
            self.assertEqual(r["train"]["counts"][err_field], 1)

    def test_directory_isolation_and_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "existing_dir"
            d.mkdir()
            (d / "old.txt").write_text("do not overwrite", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                assert_fresh_output_dir(d)
            # CLI refuses overwrite with rc=2
            rc_refuse = data_builder_main(
                [
                    "--train-jsonl", str(d / "dummy.jsonl"),
                    "--tokenizer-dir", str(d),
                    "--out-dir", str(d),
                    "--out-audit-json", str(Path(td) / "out.json"),
                ]
            )
            self.assertEqual(rc_refuse, 2)

            # Independent audit CLI returns 0 on clean files and 2 on residual files
            clean_dir = Path(td) / "clean_data"
            clean_dir.mkdir()
            write_jsonl(clean_dir / "a7_train.jsonl", self.a7_tr)
            write_jsonl(clean_dir / "a7_val.jsonl", self.a7_va)
            write_jsonl(clean_dir / "b3_train.jsonl", self.b3_tr)
            write_jsonl(clean_dir / "b3_val.jsonl", self.b3_va)
            rc_ok = indep_audit_main(
                [
                    "--data-dir", str(clean_dir),
                    "--out-json", str(Path(td) / "ok.json"),
                    "--world-size", "4",
                ]
            )
            self.assertEqual(rc_ok, 0)

            bad_b3 = [dict(r) for r in self.b3_tr]
            bad_b3[0]["completion_text"] = "[Plan]guide student\n" + bad_b3[0]["completion_text"]
            write_jsonl(clean_dir / "b3_train.jsonl", bad_b3)
            rc_fail = indep_audit_main(
                [
                    "--data-dir", str(clean_dir),
                    "--out-json", str(Path(td) / "fail.json"),
                    "--world-size", "4",
                ]
            )
            self.assertEqual(rc_fail, 2)


class TestTrainingAndEvalGuards(unittest.TestCase):
    def test_work_root_isolation_and_eval_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "t077_work"
            root.mkdir()
            assert_inside_t077_work(root / "b3_adapter", work_root=root)
            with self.assertRaises(ValueError):
                assert_inside_t077_work(Path(td) / "t053_work" / "adapter", work_root=root)
            (root / "config.json").write_text('{"a": 1}', encoding="utf-8")
            self.assertEqual(sha256_dir_manifest(root)["n_files"], 1)

        bad_res = verify_supervision_masks([([1, 2, 3, 4], [-100, 2, -100, 4])], [{"n_prompt_tokens": 2}])
        self.assertEqual(bad_res["n_prompt_leak"], 1)

        sids = [f"d{i:02d}" for i in range(6)]
        sched = build_interleaved_schedule(sids, dialogues_per_problem=2)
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
        summary = summarize_a7_vs_b3(recs, expected_schedule=sched, n_bootstrap=300, seed=42)
        self.assertAlmostEqual(summary["paired_contrasts"]["A7_minus_B3_tiered_gw"]["point_pp"], -10.0, places=2)
        self.assertEqual(summary["paired_contrasts"]["A7_minus_B3_tiered_gw"]["classification"], "negative")
        tracker = ArmModeFailureTracker(arm_id="B3", mode="rollout")
        tracker.record_attempt(calls=100, failures=2, is_retry=True)
        self.assertFalse(check_tech_failure_gate([tracker], max_rate=0.01)["ok"])




class TestStage1And2V4DataLock(unittest.TestCase):
    def test_refuses_legacy_dir_and_hash_mismatch_python_and_shell(self) -> None:
        import os
        import subprocess
        import sys
        from training.t077_state_sft.verify_v4_data_lock import (
            FROZEN_V4_FILE_SHA256,
            count_word_suffix_spared_lines,
            main as lock_main,
            sha256_file,
            verify_v4_data_dir_and_hashes,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            old_dir = root / "sft_data"
            v4_dir = root / "sft_data_v4"
            old_dir.mkdir()
            v4_dir.mkdir()
            for fname in FROZEN_V4_FILE_SHA256:
                (old_dir / fname).write_text("legacy\n", encoding="utf-8")
                (v4_dir / fname).write_text(f"synthetic_{fname}\n", encoding="utf-8")

            # 1. Legacy directory name MUST be refused (even if custom hashes matched!)
            custom_old_hashes = {fn: sha256_file(old_dir / fn) for fn in FROZEN_V4_FILE_SHA256}
            with self.assertRaises(ValueError):
                verify_v4_data_dir_and_hashes(old_dir, expected_hashes=custom_old_hashes)

            # 2. sft_data_v4 with matching hashes passes; tampering ANY of the 4 files fails
            custom_v4_hashes = {fn: sha256_file(v4_dir / fn) for fn in FROZEN_V4_FILE_SHA256}
            ok = verify_v4_data_dir_and_hashes(v4_dir, expected_hashes=custom_v4_hashes)
            self.assertTrue(ok["ok"])
            for target_fn in FROZEN_V4_FILE_SHA256:
                tampered = dict(custom_v4_hashes)
                tampered[target_fn] = "0" * 64
                with self.assertRaises(ValueError):
                    verify_v4_data_dir_and_hashes(v4_dir, expected_hashes=tampered)

            # 3. CLI returns rc=2 on both old dir and hash mismatch against frozen v4 hashes
            self.assertEqual(lock_main(["--data-dir", str(old_dir)]), 2)
            self.assertEqual(lock_main(["--data-dir", str(v4_dir)]), 2)

            # 4. Actual shell entry scripts (run_stage1_smoke.sh & run_stage2_train.sh) refuse both
            #    legacy sft_data AND tampered sft_data_v4 with non-zero exit code!
            script_dir = Path(__file__).resolve().parent
            for script_name in ("run_stage1_smoke.sh", "run_stage2_train.sh"):
                script_path = script_dir / script_name
                base_env = {
                    **os.environ,
                    "PRO5000_PY": sys.executable,
                    "T077_RUN_DIR": str(root / "run"),
                    "T077_WORK_ROOT": str(root),
                    "T077_PREFLIGHT_ONLY": "1",
                }
                # 4a. Pointing to legacy sft_data -> MUST exit non-zero
                r_old = subprocess.run(
                    ["bash", str(script_path)],
                    env={**base_env, "T077_SFT_DATA_DIR": str(old_dir)},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(r_old.returncode, 0, msg=f"{script_name} accepted legacy sft_data!")

                # 4b. Pointing to sft_data_v4 with wrong SHA-256 -> MUST exit non-zero
                r_bad = subprocess.run(
                    ["bash", str(script_path)],
                    env={**base_env, "T077_SFT_DATA_DIR": str(v4_dir)},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(r_bad.returncode, 0, msg=f"{script_name} accepted tampered sft_data_v4!")

        # 5. Word-suffix-spared line counter (Inbox #6 item 2)
        sample_rows = [
            {
                "prompt_text": (
                    "<|im_start|>assistant\n<think>\n[State]ment in history\nNormal line\n</think>\n\nHi<|im_end|>\n"
                ),
                "completion_text": "[Plan]ning in target\nNormal\n</think>\n\nReply<|im_end|>",
            },
            {
                "prompt_text": "<|im_start|>assistant\n<think>\nClean\n</think>\n\nHi<|im_end|>\n",
                "completion_text": "Clean\n</think>\n\nReply<|im_end|>",
            },
        ]
        cnt = count_word_suffix_spared_lines(sample_rows)
        self.assertEqual(cnt["n_examples"], 2)
        self.assertEqual(cnt["target_spared_lines"], 1)
        self.assertEqual(cnt["target_spared_examples"], 1)
        self.assertEqual(cnt["history_spared_lines"], 1)
        self.assertEqual(cnt["history_spared_turns"], 1)



    def test_base_manifest_lock_t053_ref_and_a7_adapter_guard(self) -> None:
        from training.t077_state_sft.verify_v4_data_lock import (
            sha256_file,
            verify_a7_adapter_backup,
            verify_base_model_and_lock,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir = root / "Qwen3.6-27B"
            base_dir.mkdir()
            (base_dir / "config.json").write_text('{"arch": "qwen36"}', encoding="utf-8")
            (base_dir / "model-00001.safetensors").write_bytes(b"shard_bytes_v1")
            lock_path = root / "base_lock.json"

            # 1. No T-053 ref -> records "未核实" and creates baseline lock
            r1 = verify_base_model_and_lock(base_dir, manifest_lock_path=lock_path)
            self.assertEqual(r1["t053_base_record_status"], "未核实")
            self.assertEqual(r1["base_manifest_lock_status"], "CREATED_BASELINE")

            # 2. Second run (Stage 2) matches baseline lock
            r2 = verify_base_model_and_lock(base_dir, manifest_lock_path=lock_path)
            self.assertEqual(r2["base_manifest_lock_status"], "MATCHED_LOCK")
            self.assertEqual(r1["manifest_sha256"], r2["manifest_sha256"])

            # 3. Valid T-053 sha256_27B.txt matches; tampered T-053 ref fails
            good_ref = root / "sha256_27B.txt"
            good_ref.write_text(
                f"{sha256_file(base_dir / 'model-00001.safetensors')}  model-00001.safetensors\n",
                encoding="utf-8",
            )
            r3 = verify_base_model_and_lock(base_dir, manifest_lock_path=lock_path, t053_ref_paths=[good_ref])
            self.assertIn("MATCHED", r3["t053_base_record_status"])

            bad_ref = root / "bad_sha256.txt"
            bad_ref.write_text(f"{'0' * 64}  model-00001.safetensors\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_base_model_and_lock(base_dir, manifest_lock_path=lock_path, t053_ref_paths=[bad_ref])

            # 4. Tampering base shard fails against locked baseline
            (base_dir / "model-00001.safetensors").write_bytes(b"tampered_shard")
            with self.assertRaises(ValueError):
                verify_base_model_and_lock(base_dir, manifest_lock_path=lock_path)

            # 5. A7 adapter backup check passes on expected hash and fails on tamper
            a7_dir = root / "a7_adapter"
            a7_dir.mkdir()
            af = a7_dir / "adapter_model.safetensors"
            af.write_bytes(b"fake_adapter_weights")
            a7_sha = sha256_file(af)
            self.assertTrue(verify_a7_adapter_backup(a7_dir, expected_sha256=a7_sha)["ok"])
            with self.assertRaises(ValueError):
                verify_a7_adapter_backup(a7_dir, expected_sha256="f" * 64)


if __name__ == "__main__":
    unittest.main()
