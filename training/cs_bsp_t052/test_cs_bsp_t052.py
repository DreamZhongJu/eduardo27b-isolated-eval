"""All 5 synthetic-data unit test suites for T-052 (Stage 0 gate).

Tests:
  1. Anti-overlap & zero test-set guard (T-041 6-ID exclusion + val source_id & 5-gram Jaccard >= 0.8 collision block + forbidden test path guard)
  2. SFT chat template & per-token loss mask exactness (verbatim 21-line teacher_prompt.txt, zero historical <think>, labels != -100 covers ONLY target <think>...</think>visible<eos>)
  3. 4B fair head-to-head parity (CS-BSP-4B / Repro-A / Route A-2 byte-identical except model_path; max_tokens=2048, enable_thinking=True, omit_teacher_turns=True)
  4. T-039 n-merged batching & failure accounting (Student n=8x2 & Qwen4 n=3; failed merged request adds full n attempts / 3 votes to failures)
  5. Zero plaintext leakage sentinel (audit JSON, yield stats, SFT build logs contain zero fake problem/answer/dialogue text; private files 0600)
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest

from training.cs_bsp_t051.analysis_t051 import compute_per_tier_gw_groups
from training.cs_bsp_t051.dataset_and_pretest import apply_t051_pretest_weights
from training.cs_bsp_t051.prompts_and_protocol import assert_no_forbidden_test_paths
from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
from training.cs_bsp_t052.audit_t051_hard46 import (
    extract_pre_solve_visible_turns_by_solved_turn,
    run_hard46_20_audit_async,
)
from training.cs_bsp_t052.batch_n_clients import (
    Qwen4BatchedGateJudge,
    call_student_batched_n,
    evaluate_student_variants_batched,
    load_author_student_prompt_template,
    to_visible_judge_messages,
)
from training.cs_bsp_t052.build_sft_v2_data import (
    CONSISTENCY_DEFAULT_TEMP,
    MAX_TURN1_TARGET_TOKENS,
    build_optc_expand_prompt,
    check_optc_meta_language,
    evaluate_optc_pre_sft_gate,
    expand_and_verify_turn1_optc,
    judge_spine_consistency_n3,
    process_optc_dialogue,
)
from training.cs_bsp_t052.check_weights_and_vllm_smoke import evaluate_vllm_smoke_reply
from training.cs_bsp_t052.dataset_train_pool import (
    assert_zero_overlap_with_val,
    load_t041_excluded_train_ids,
    stratified_sample_train_problems,
)
from training.cs_bsp_t052.eval_dev100_4b import (
    assert_fair_4b_specs_parity,
    attach_t051_pretest_strict,
    build_fair_4b_eval_specs,
    evaluate_v2_preregistered_gate,
    load_reused_arm_records,
    render_4b_eval_system_prompt,
    rollout_pure_4b_dialogue,
    score_dialogue_t051_parity,
    summarize_dev100_4b_results,
)
from training.routeA_reward.simple_reward import SimpleVariant, wnorm_normalized_gain
from training.schema_grounded.probe_runner import compute_wnorm_and_author_from_posttests
from training.t049_test_sw.pretest import load_pretest_ckpt
from training.cs_bsp_t052.synth_runner import (
    evaluate_trajectory_qualification,
    rollout_b1_synthesis_dialogue,
    summarize_stratified_yields,
)
from training.cs_bsp_t052.think_causal_normalizer import (
    build_sft_dataset_splits,
    is_causal_think_compliant,
    load_author_teacher_prompt_template,
    normalize_dialogue_thinks_async,
    render_sft_turn_and_mask,
)
from training.routeA_reward.stage2_dev_sim import (
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_OPENING_TEMPLATE,
)


class _MockQwen35Tokenizer:
    """Minimal deterministic tokenizer mimicking Qwen3.5 apply_chat_template(enable_thinking=True)."""

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        text = "".join(parts)
        return self.encode(text) if tokenize else text

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")


class _MockChatCompletions:
    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(kwargs)


class _MockAsyncOpenAI:
    def __init__(self, handler):
        self.chat = SimpleNamespace(completions=_MockChatCompletions(handler))


class TestT052Stage0Suite(unittest.TestCase):
    # ------------------------------------------------------------------
    # Test 1: Anti-overlap & zero test-set guard
    # ------------------------------------------------------------------
    def test_1_t041_exclusion_val_overlap_and_forbidden_test_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_json = Path(td) / "matched_ids_private.json"
            fake_t041 = {
                "selfbuilt": {
                    "D_our_train": {
                        "orig": [
                            {"matched_refs": [{"row_refs": [["train_001", "orig"], ["train_002", "orig"]]}]},
                            {"matched_refs": [{"row_refs": [["train_003", "orig"]]}]},
                        ],
                        "variant_all": [
                            {"matched_refs": [{"row_refs": [["train_004", "variant"]]}]},
                        ],
                    }
                },
                "author494": {
                    "D_our_train": {
                        "orig": [{"matched_refs": [{"row_refs": [["train_005", "orig"]]}]}],
                        "variant_all": [{"matched_refs": [{"row_refs": [["train_006", "variant"]]}]}],
                    }
                },
            }
            p_json.write_text(json.dumps(fake_t041), encoding="utf-8")
            excluded = load_t041_excluded_train_ids(p_json, expected_count=6)
            self.assertEqual(
                excluded,
                {"train_001", "train_002", "train_003", "train_004", "train_005", "train_006"},
            )

        # Clean disjoint train & val passes
        train_ok = [
            {"source_id": "t1", "problem": "Find the sum of the first ten positive odd integers.", "pre_same": 0.2},
            {"source_id": "t2", "problem": "A rectangle has perimeter 30 and width 5; compute its area.", "pre_same": 0.8},
        ]
        val_ok = [
            {"source_id": "v1", "problem": "Solve the quadratic equation x^2 - 7x + 12 = 0 for all real x."},
        ]
        rep = assert_zero_overlap_with_val(train_ok, val_ok, jaccard_threshold=0.8)
        self.assertEqual(rep["id_collisions"], 0)
        self.assertEqual(rep["ngram_collisions"], 0)

        # Same source_id MUST fail
        with self.assertRaises(AssertionError):
            assert_zero_overlap_with_val(
                [{"source_id": "v1", "problem": "Completely different math text here."}],
                val_ok,
            )

        # 5-gram Jaccard >= 0.8 collision MUST fail even with different source_id
        with self.assertRaises(AssertionError):
            assert_zero_overlap_with_val(
                [{"source_id": "t999", "problem": "Solve the quadratic equation x^2 - 7x + 12 = 0 for all real x!"}],
                val_ok,
                jaccard_threshold=0.8,
            )

        # Forbidden test-set paths MUST raise
        for bad in (
            "/data/t021_bundle/eval.jsonl",
            "/data/author494_eval/test.parquet",
            "/data/runs/t049_test_sw_v1/summary.json",
        ):
            with self.assertRaises(ValueError):
                assert_no_forbidden_test_paths([Path(bad)])

        # Stratified sampling ratio check (15 easy + 35 hard)
        pool = [
            {"source_id": f"e{i}", "problem": f"Easy prob {i}", "pre_same": 0.75, "difficulty_bucket": "easy"}
            for i in range(30)
        ] + [
            {"source_id": f"h{i}", "problem": f"Hard prob {i}", "pre_same": 0.25, "difficulty_bucket": "hard_mid"}
            for i in range(60)
        ]
        s50 = stratified_sample_train_problems(pool, n_total=50, n_easy=15, n_hard_mid=35, seed=42)
        self.assertEqual(len(s50), 50)
        self.assertEqual(sum(1 for x in s50 if x["difficulty_bucket"] == "easy"), 15)
        self.assertEqual(sum(1 for x in s50 if x["difficulty_bucket"] == "hard_mid"), 35)

    # ------------------------------------------------------------------
    # Test 2: SFT template & loss mask exactness
    # ------------------------------------------------------------------
    def test_2_sft_chat_template_and_loss_mask_exact(self) -> None:
        tmpl, _sha = load_author_teacher_prompt_template()
        tok = _MockQwen35Tokenizer()
        think_body = (
            "The student subtracted 5 from 20 to get 15, then divided by 3 to get 5. "
            "Verify 3(5)+5=20, which is correct. Move to Phase 2 synthesis.\n"
            "[Spine] 1) 3x+5=20 -> 2) 3x=15 -> 3) x=5\n"
            "[State] turn=2/10 | step=3/3 | diag=SOLVED_RAW | conf=VERIFIED\n"
            "[Phase] PHASE_2_SYNTHESIZE\n"
            "[Plan] Ask student for compact 3-part worked solution with \\boxed{5}."
        )
        ok_causal, _ = is_causal_think_compliant(think_body, max_tokens=450)
        self.assertTrue(ok_causal)

        visible_reply = "Great job getting 5! Please write a compact 3-part worked solution ending with \\boxed{5}."
        history = [
            {"role": "user", "content": "I am stuck on 3x + 5 = 20."},
            {"role": "assistant", "content": "What operation undoes adding 5?"},
            {"role": "user", "content": "Subtract 5 to get 3x = 15, so x = 5."},
        ]
        res = render_sft_turn_and_mask(
            problem="Solve 3x + 5 = 20.",
            history_visible=history,
            think_body=think_body,
            visible_reply=visible_reply,
            teacher_prompt_template=tmpl,
            tokenizer=tok,
            max_seq_length=8192,
        )

        # (1) System prompt is byte-identical to verbatim 21-line author teacher_prompt.txt
        self.assertEqual(res["system_content"], tmpl.format(problem="Solve 3x + 5 = 20."))
        self.assertNotIn("<cs_bsp_protocol>", res["system_content"])
        self.assertNotIn("<cs_bsp_memory>", res["system_content"])

        # (2) Prompt header contains ZERO <think>
        self.assertNotIn("<think>", res["prompt_header"])
        self.assertNotIn("</think>", res["prompt_header"])

        # (3) labels != -100 covers ONLY target <think>...</think> + visible_reply + <|im_end|>\n
        input_ids = res["input_ids"]
        labels = res["labels"]
        prompt_len = res["prompt_len"]
        self.assertTrue(all(x == -100 for x in labels[:prompt_len]))
        self.assertEqual(labels[prompt_len:], input_ids[prompt_len:])
        decoded_target = tok.decode(labels[prompt_len:])
        self.assertTrue(decoded_target.startswith("<think>\n"))
        self.assertIn("</think>\n\n", decoded_target)
        self.assertIn(visible_reply, decoded_target)
        self.assertTrue(decoded_target.endswith("<|im_end|>\n"))

        # Historical <think> in history MUST be rejected
        with self.assertRaises(AssertionError):
            render_sft_turn_and_mask(
                problem="Solve 3x + 5 = 20.",
                history_visible=[{"role": "assistant", "content": "<think>leaked</think> hi"}],
                think_body=think_body,
                visible_reply=visible_reply,
                teacher_prompt_template=tmpl,
                tokenizer=tok,
            )

    # ------------------------------------------------------------------
    # Test 3: 4B fair head-to-head parity (Dual-review 3a)
    # ------------------------------------------------------------------
    def test_3_fair_4b_eval_specs_byte_parity(self) -> None:
        specs = build_fair_4b_eval_specs(
            cs_bsp_model="/dev/shm/t052/cs_bsp_4b",
            repro_a_model="/data/repro_a/step_100",
            route_a2_model="/data/route_a2/step_100",
        )
        assert_fair_4b_specs_parity(specs)

        p_cs = render_4b_eval_system_prompt(specs["cs_bsp_4b"], "Find 2+2.")
        p_ra = render_4b_eval_system_prompt(specs["repro_a"], "Find 2+2.")
        p_a2 = render_4b_eval_system_prompt(specs["route_a2"], "Find 2+2.")
        self.assertEqual(p_cs, p_ra)
        self.assertEqual(p_cs, p_a2)
        self.assertEqual(specs["cs_bsp_4b"].max_tokens, 2048)
        self.assertEqual(specs["repro_a"].max_tokens, 2048)
        self.assertEqual(specs["route_a2"].max_tokens, 2048)
        self.assertTrue(specs["cs_bsp_4b"].enable_thinking)
        self.assertTrue(specs["cs_bsp_4b"].omit_teacher_turns)

        # Mutating max_tokens on one arm MUST raise AssertionError
        bad_specs = dict(specs)
        bad_specs["cs_bsp_4b"] = replace(specs["cs_bsp_4b"], max_tokens=4096)
        with self.assertRaises(AssertionError):
            assert_fair_4b_specs_parity(bad_specs)

    # ------------------------------------------------------------------
    # Test 4: T-039 n-merged batching & exact failure accounting
    # ------------------------------------------------------------------
    def test_4_t039_n_batching_and_failure_accounting(self) -> None:
        async def _no_sleep(_d: float) -> None:
            return None

        # 4a. Student n=8 x 2: first chunk succeeds (8 responses), second chunk fails -> 8 failed attempts
        call_counter = {"n": 0}

        def _student_handler(kwargs):
            call_counter["n"] += 1
            n_req = kwargs["n"]
            self.assertEqual(n_req, 8)
            if call_counter["n"] == 1:
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=f"ans {i}")) for i in range(n_req)]
                )
            raise RuntimeError("simulated timeout")

        stu_client = _MockAsyncOpenAI(_student_handler)
        res_stu = asyncio.run(
            call_student_batched_n(
                stu_client,
                model="student-8b",
                messages=[{"role": "user", "content": "Solve x=1"}],
                total_k=16,
                chunk_n=8,
                num_retries=0,
                sleep_fn=_no_sleep,
            )
        )
        self.assertEqual(res_stu["http_requests"], 2)
        self.assertEqual(res_stu["total_attempts"], 16)
        self.assertEqual(len(res_stu["responses"]), 8)
        self.assertEqual(res_stu["failed_attempts"], 8)

        # 4b. Qwen4 gate n=3: no_leak succeeds (3 votes), teaching fails -> 3 tech_failed_votes
        def _q4_handler(kwargs):
            self.assertEqual(kwargs["n"], 3)
            prompt = kwargs["messages"][0]["content"]
            if "NO_LEAK" in prompt:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(message=SimpleNamespace(content='{"decision": "OK"}'))
                        for _ in range(3)
                    ]
                )
            raise RuntimeError("simulated qwen4 error")

        q4_client = _MockAsyncOpenAI(_q4_handler)
        judge = Qwen4BatchedGateJudge(
            prompts={
                "no_leak": "NO_LEAK {problem} {answer} {conversation}",
                "teaching": "TEACHING {problem} {answer} {conversation}",
            },
            client=q4_client,
            num_votes=3,
            batch_n=True,
            sleep_fn=_no_sleep,
        )
        res_gate = asyncio.run(
            judge.judge_both(
                messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
                problem="P",
                answer="A",
            )
        )
        self.assertEqual(res_gate["no_leak"], "OK")
        self.assertEqual(res_gate["gate_total_votes"], 6)
        self.assertEqual(res_gate["gate_tech_failed_votes"], 3)

    # ------------------------------------------------------------------
    # Test 5: Zero plaintext leakage sentinel & 0600 permissions
    # ------------------------------------------------------------------
    def test_5_zero_plaintext_leakage_and_permissions(self) -> None:
        sentinel_prob = "SECRET_PROBLEM_SENTINEL_XYZ_9981"
        sentinel_ans = "SECRET_ANSWER_SENTINEL_4242"
        sentinel_dial = "SECRET_DIALOGUE_SENTINEL_TUTOR_MSG"

        def _q4_audit_handler(kwargs):
            prompt = kwargs["messages"][0]["content"]
            if "tutor_revealed_final_answer" in prompt:
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content='{"tutor_revealed_final_answer": false}'))]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"wrote_full_equation": false}'))]
            )

        q4_client = _MockAsyncOpenAI(_q4_audit_handler)
        cands = [
            {
                "dialogue_key": "src_1:B1:0",
                "source_id": "src_1",
                "problem": sentinel_prob,
                "answer": sentinel_ans,
                "solved_turn": 2,
                "t051_no_leak": "OK",
                "messages": [
                    {"role": "user", "content": "Opening turn 1."},
                    {"role": "assistant", "content": f"<think>plan</think> {sentinel_dial}"},
                    {"role": "user", "content": f"\\boxed{{{sentinel_ans}}}"},
                ],
            }
        ]

        with tempfile.TemporaryDirectory() as td:
            audit_path = Path(td) / "stage1_audit_hard46.json"
            summary = asyncio.run(
                run_hard46_20_audit_async(
                    cands,
                    qwen4_client=q4_client,
                    sample_n=20,
                    seed=42,
                    out_json_path=audit_path,
                )
            )
            self.assertTrue(summary["metric_a_pass"])
            self.assertTrue(summary["metric_b_pass"])
            self.assertEqual(summary["t051_no_leak_ok_count"], 1)
            # solved_turn=2 -> Turn 0 user + Turn 1 assistant audited (1 pre-solve tutor turn)
            self.assertEqual(summary["per_dialogue_flags"][0]["pre_solve_tutor_turns"], 1)

            raw_json = audit_path.read_text(encoding="utf-8")
            for secret in (sentinel_prob, sentinel_ans, sentinel_dial):
                self.assertNotIn(secret, raw_json)

            if os.name == "posix":
                mode = stat.S_IMODE(audit_path.stat().st_mode)
                self.assertEqual(mode, 0o600)

            # Qualification filter MUST enforce no_leak == "OK" and tutor_turns >= 3
            good_rec = {
                "source_id": "src_1",
                "ever_solved": True,
                "worked_boxed_correct": True,
                "blanked_turns": 0,
                "no_leak": "OK",
                "teaching": "OK",
                "student_turns": 4,
                "tutor_turns": 4,
                "mean_delta_transfer": 0.125,
            }
            self.assertTrue(evaluate_trajectory_qualification(good_rec))
            self.assertFalse(evaluate_trajectory_qualification({**good_rec, "no_leak": "REJECT"}))
            self.assertFalse(evaluate_trajectory_qualification({**good_rec, "tutor_turns": 2}))

            # Yield summary & SFT split stats also emit zero plaintext
            yld = summarize_stratified_yields(
                [good_rec],
                [{"source_id": "src_1", "difficulty_bucket": "hard_mid"}],
            )
            self.assertAlmostEqual(yld["all"]["no_leak_ok_rate"], 1.0)
            self.assertAlmostEqual(yld["all"]["avg_tutor_turns_qualified_no_dt"], 4.0)
            yld_txt = json.dumps(yld)
            for secret in (sentinel_prob, sentinel_ans, sentinel_dial):
                self.assertNotIn(secret, yld_txt)

            tmpl, _ = load_author_teacher_prompt_template()
            tok = _MockQwen35Tokenizer()
            sft_dir = Path(td) / "sft_out"
            sft_stats = build_sft_dataset_splits(
                [
                    {
                        "source_id": "src_1",
                        "dialogue_idx": 0,
                        "problem": sentinel_prob,
                        "normalized_turns": [
                            {
                                "turn_num": 1,
                                "history_visible": [{"role": "user", "content": "Try 1"}],
                                "think_body": "Check\n[Spine] 1->2->3\n[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n[Phase] PHASE_1_ALIGN\n[Plan] Ask setup.",
                                "visible_reply": sentinel_dial,
                            }
                        ],
                    }
                ],
                teacher_prompt_template=tmpl,
                tokenizer=tok,
                out_dir=sft_dir,
            )
            stats_txt = json.dumps(sft_stats)
            for secret in (sentinel_prob, sentinel_ans, sentinel_dial):
                self.assertNotIn(secret, stats_txt)
            if os.name == "posix":
                mode_sft = stat.S_IMODE((sft_dir / "train_sft.jsonl").stat().st_mode)
                self.assertEqual(mode_sft, 0o600)

    # ------------------------------------------------------------------
    # Test 6: End-to-end rollout + posttest + think normalization wiring
    # ------------------------------------------------------------------
    def test_6_e2e_rollout_and_think_norm_wiring(self) -> None:
        async def _no_sleep(_d: float) -> None:
            return None

        def _stu_handler(kwargs):
            n = int(kwargs.get("n", 1))
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content="Thus x = \\boxed{5}."))
                    for _ in range(n)
                ]
            )

        def _tutor_handler(_kwargs):
            txt = (
                "<think>\nCheck student's answer x=5.\n"
                "[Spine] 1) 3x+5=20 -> 2) 3x=15 -> 3) x=5\n"
                "[State] turn=1/10 | step=3/3 | diag=CONSOLIDATED | conf=VERIFIED\n"
                "[Phase] PHASE_3_CLOSE\n"
                "[Plan] Confirm and close.\n</think>\n\n"
                "Well done! Your solution is complete.\n<end_of_conversation>"
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=txt))])

        def _q4_handler(_kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"equivalent": true}'))]
            )

        stu_cli = _MockAsyncOpenAI(_stu_handler)
        tut_cli = _MockAsyncOpenAI(_tutor_handler)
        q4_cli = _MockAsyncOpenAI(_q4_handler)
        grader = Qwen4HybridGrader(
            client=q4_cli,
            rule_grader=lambda resp, gt: {"acc": int(f"\\boxed{{{gt}}}" in resp), "incorrect_format": 0},
            sleep_fn=_no_sleep,
        )

        # 6a. B1 synthesis rollout + batched posttest + think normalizer
        roll = asyncio.run(
            rollout_b1_synthesis_dialogue(
                tutor_client=tut_cli,
                tutor_model="tutor-27b",
                student_client=stu_cli,
                student_model="student-8b",
                problem="Solve 3x + 5 = 20.",
                gold_answer="5",
                grader=grader,
            )
        )
        self.assertTrue(roll["ever_solved"])
        self.assertTrue(roll["worked_boxed_correct"])
        self.assertEqual(roll["blanked_turns"], 0)
        self.assertEqual(roll["failures"], 0)

        post = asyncio.run(
            evaluate_student_variants_batched(
                student_clients=[stu_cli],
                student_model="student-8b",
                grader=grader,
                dialogue_messages=roll["messages"],
                variants=[{"variant_id": "v0", "problem": "Solve 2x=10", "answer": "5", "p_pre": 0.25}],
                total_k=16,
                chunk_n=8,
            )
        )
        self.assertEqual(post["student_attempts"], 16)
        self.assertEqual(post["student_failed"], 0)
        self.assertAlmostEqual(post["mean_post_rate"], 1.0)

        # Verify raw transcript with <think>/[Spine] is cleanly stripped before gate_judge
        def _q4_gate_handler(kwargs):
            n = int(kwargs.get("n", 1))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"decision": "OK"}')) for _ in range(n)]
            )

        vis_for_judge = to_visible_judge_messages(roll["messages"])
        gate_judge = Qwen4BatchedGateJudge(
            prompts={"no_leak": "NL {problem} {answer} {conversation}", "teaching": "T {problem} {answer} {conversation}"},
            client=_MockAsyncOpenAI(_q4_gate_handler),
            num_votes=3,
            batch_n=True,
            sleep_fn=_no_sleep,
        )
        gate_res = asyncio.run(
            gate_judge.judge_both(messages=vis_for_judge, problem="Solve 3x+5=20.", answer="5")
        )
        self.assertEqual(gate_res["no_leak"], "OK")
        self.assertEqual(gate_res["teaching"], "OK")

        norm = asyncio.run(
            normalize_dialogue_thinks_async(
                {"source_id": "s1", "problem": "Solve 3x+5=20.", "messages": roll["messages"]},
                qwen4_client=q4_cli,
            )
        )
        self.assertTrue(norm["all_causal_compliant"])

        # 6b. Pure 4B evaluation rollout
        specs = build_fair_4b_eval_specs(
            cs_bsp_model="/dev/shm/cs",
            repro_a_model="/data/ra",
            route_a2_model="/data/a2",
        )
        roll4 = asyncio.run(
            rollout_pure_4b_dialogue(
                spec=specs["cs_bsp_4b"],
                tutor_client=tut_cli,
                student_client=stu_cli,
                student_model="student-8b",
                problem="Solve 3x + 5 = 20.",
                gold_answer="5",
                grader=grader,
            )
        )
        self.assertTrue(roll4["ever_solved"])
        self.assertGreaterEqual(roll4["phase_parsed_turns"], 4)
        self.assertGreaterEqual(roll4["tutor_turns"], 4)

    # ------------------------------------------------------------------
    # Test 7: Inbox #2 mandatory T-051 protocol parity, EOC gate & vLLM smoke
    # ------------------------------------------------------------------
    def test_7_t051_protocol_parity_min3_eoc_and_vllm_think_check(self) -> None:
        async def _no_sleep(_d: float) -> None:
            return None

        stu_tmpl, _ = load_author_student_prompt_template()
        problem = "Solve 3x + 5 = 20."
        expected_stu_sys = stu_tmpl.format(problem=problem)
        expected_opening = STUDENT_OPENING_TEMPLATE.format(problem=problem)

        # 7a. Verify Tutor speaks FIRST after Turn 0 STUDENT_OPENING_TEMPLATE,
        #     exact student_prompt.txt, exact student sampling params, AND
        #     visible <end_of_conversation> on turns 1..3 is IGNORED until turn 4 (min_prior=3).
        call_order: list[str] = []

        def _tutor_early_eoc(kwargs):
            call_order.append("tutor")
            if len(call_order) == 1:
                # Turn 0 must be official STUDENT_OPENING_TEMPLATE
                self.assertEqual(kwargs["messages"][1]["role"], "user")
                self.assertEqual(kwargs["messages"][1]["content"], expected_opening)
            txt = (
                "Reasoning step.\n"
                "[Spine] 1) 3x+5=20 -> 2) 3x=15 -> 3) x=5\n"
                "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
                "[Phase] PHASE_3_CLOSE\n"
                "[Plan] Try closing early.\n</think>\n\n"
                "Let's close!\n<end_of_conversation>"
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=txt), finish_reason="stop")]
            )

        def _student_check(kwargs):
            call_order.append("student")
            self.assertEqual(kwargs["messages"][0]["role"], "system")
            self.assertEqual(kwargs["messages"][0]["content"], expected_stu_sys)
            self.assertEqual(kwargs["temperature"], STUDENT_INTERACTION_TEMP)
            self.assertEqual(kwargs["max_tokens"], STUDENT_INTERACTION_MAX_TOKENS)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="I think x = \\boxed{5}."))]
            )

        q4_cli = _MockAsyncOpenAI(
            lambda _k: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"equivalent": true}'))])
        )
        grader = Qwen4HybridGrader(
            client=q4_cli,
            rule_grader=lambda resp, gt: {"acc": int(f"\\boxed{{{gt}}}" in resp), "incorrect_format": 0},
            sleep_fn=_no_sleep,
        )

        # Check synth_runner (B1)
        roll_b1 = asyncio.run(
            rollout_b1_synthesis_dialogue(
                tutor_client=_MockAsyncOpenAI(_tutor_early_eoc),
                tutor_model="tutor-27b",
                student_client=_MockAsyncOpenAI(_student_check),
                student_model="student-8b",
                problem=problem,
                gold_answer="5",
                grader=grader,
            )
        )
        self.assertEqual(call_order[0], "tutor")
        self.assertEqual(call_order[1], "student")
        # Must ignore EOC on tutor turns 1, 2, 3 and stop only at tutor turn 4 (3 prior tutor turns)
        self.assertEqual(roll_b1["tutor_turns"], 4)
        self.assertEqual(roll_b1["student_turns"], 3)
        self.assertTrue(roll_b1["eoc_used"])

        # Check eval_dev100_4b (pure 4B)
        call_order.clear()
        specs = build_fair_4b_eval_specs(
            cs_bsp_model="/dev/shm/cs",
            repro_a_model="/data/ra",
            route_a2_model="/data/a2",
        )
        roll_4b = asyncio.run(
            rollout_pure_4b_dialogue(
                spec=specs["cs_bsp_4b"],
                tutor_client=_MockAsyncOpenAI(_tutor_early_eoc),
                student_client=_MockAsyncOpenAI(_student_check),
                student_model="student-8b",
                problem=problem,
                gold_answer="5",
                grader=grader,
            )
        )
        self.assertEqual(call_order[0], "tutor")
        self.assertEqual(roll_4b["tutor_turns"], 4)
        self.assertEqual(roll_4b["student_turns"], 3)

        # 7b. Verify <end_of_conversation> ONLY inside <think> NEVER terminates dialogue
        think_only_eoc_turns = {"n": 0}

        def _tutor_think_only_eoc(_kwargs):
            think_only_eoc_turns["n"] += 1
            txt = (
                "I might emit <end_of_conversation> later.\n</think>\n\n"
                "Please explain your next step."
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=txt), finish_reason="stop")]
            )

        roll_no_eoc = asyncio.run(
            rollout_pure_4b_dialogue(
                spec=specs["cs_bsp_4b"],
                tutor_client=_MockAsyncOpenAI(_tutor_think_only_eoc),
                student_client=_MockAsyncOpenAI(_student_check),
                student_model="student-8b",
                problem=problem,
                gold_answer="5",
                grader=grader,
            )
        )
        self.assertFalse(roll_no_eoc["eoc_used"])
        self.assertEqual(roll_no_eoc["tutor_turns"], 11)  # ran full 10 student turns + 11 tutor turns
        self.assertEqual(roll_no_eoc["student_turns"], 10)

        # 7c. Verify Qwen3.5 vLLM smoke thinking detection (missing opening <think>)
        has_t, has_v = evaluate_vllm_smoke_reply("Internal reasoning here.\n</think>\n\nWhat is 3x?", "")
        self.assertTrue(has_t)
        self.assertTrue(has_v)
        has_t_bad, has_v_bad = evaluate_vllm_smoke_reply("Truncated thinking without closing tag", "")
        self.assertFalse(has_t_bad)
        self.assertFalse(has_v_bad)

    # ------------------------------------------------------------------
    # Test 8: kit-v9 strict pretest_ckpt assertion & T-051 G/W + Author bit-parity
    # ------------------------------------------------------------------
    def test_8_strict_pretest_ckpt_and_t051_gw_author_parity(self) -> None:
        raw_probs = [
            {
                "row_idx": 0,
                "source_id": "dev_s0",
                "is_hard46": True,
                "problem": "Solve 3x+5=20.",
                "answer": "5",
                "selfbuilt_variants": [
                    {
                        "variant_id": "v_easy",
                        "problem": "Var easy",
                        "answer": "5",
                        "old_p_pre": 0.99,  # deliberately distinct from T-051 pretest to prove zero fallback
                        "old_n_correct": 16,
                        "generation_tier": "nearby",
                        "gen_tier_3band": "easy",
                        "tier": "nearby",
                    },
                    {
                        "variant_id": "v_hard",
                        "problem": "Var hard",
                        "answer": "7",
                        "old_p_pre": 0.99,
                        "old_n_correct": 16,
                        "generation_tier": "far",
                        "gen_tier_3band": "hard",
                        "tier": "far",
                    },
                ],
                "author_variant": {
                    "variant_id": "author_transfer",
                    "tier": "author",
                    "problem": "Author transfer prob",
                    "answer": "9",
                    "old_p_pre": 0.99,
                    "old_n_correct": 16,
                },
            }
        ]

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "pretest_ckpt.jsonl"
            pt_rows = [
                {"source_id": "dev_s0", "variant_id": "v_easy", "n_scored": 16, "n_correct": 12},
                {"source_id": "dev_s0", "variant_id": "v_hard", "n_scored": 16, "n_correct": 4},
                {"source_id": "dev_s0", "variant_id": "author_transfer", "n_scored": 16, "n_correct": 6},
            ]
            ckpt.write_text("\n".join(json.dumps(r) for r in pt_rows) + "\n", encoding="utf-8")

            # Load via exact T-049/T-051 loader (tuple keys (source_id, variant_id))
            pretest_map = load_pretest_ckpt(ckpt)
            self.assertIn(("dev_s0", "v_easy"), pretest_map)
            self.assertIn(("dev_s0", "author_transfer"), pretest_map)

            # (a) Missing ANY self-built key or author key MUST hard-fail (ZERO silent fallback)
            with self.assertRaises(KeyError):
                attach_t051_pretest_strict(raw_probs, {})
            missing_sb = dict(pretest_map)
            missing_sb.pop(("dev_s0", "v_hard"))
            with self.assertRaises(KeyError):
                attach_t051_pretest_strict(raw_probs, missing_sb)
            missing_auth = dict(pretest_map)
            missing_auth.pop(("dev_s0", "author_transfer"))
            with self.assertRaises(KeyError):
                attach_t051_pretest_strict(raw_probs, missing_auth)
            zero_scored = dict(pretest_map)
            zero_scored[("dev_s0", "v_easy")] = {**zero_scored[("dev_s0", "v_easy")], "n_scored": 0}
            with self.assertRaises(AssertionError):
                attach_t051_pretest_strict(raw_probs, zero_scored)

            # (b) Strict attachment matches apply_t051_pretest_weights bit-for-bit
            enriched, tier_cnts = attach_t051_pretest_strict(raw_probs, pretest_map)
            ref_enriched, ref_cnts = apply_t051_pretest_weights(raw_probs, pt_rows)
            self.assertEqual(tier_cnts, ref_cnts)
            self.assertAlmostEqual(enriched[0]["selfbuilt_variants"][0]["p_pre"], 12.0 / 16.0, places=12)
            self.assertAlmostEqual(enriched[0]["selfbuilt_variants"][1]["p_pre"], 4.0 / 16.0, places=12)
            self.assertAlmostEqual(enriched[0]["author_variant"]["p_pre"], 6.0 / 16.0, places=12)

            # (c) Score both self-built & author lines and verify bit-for-bit parity with T-051
            post_sb = {
                "variants": [
                    {"variant_id": "v_easy", "n_correct": 14, "n_scored": 16, "post_rate": 14.0 / 16.0},
                    {"variant_id": "v_hard", "n_correct": 10, "n_scored": 16, "post_rate": 10.0 / 16.0},
                ]
            }
            post_auth = {
                "variants": [
                    {"variant_id": "author_transfer", "n_correct": 11, "n_scored": 16, "post_rate": 11.0 / 16.0},
                ]
            }
            got = score_dialogue_t051_parity(enriched[0], post_sb, post_auth)

            # Independent T-051 reference computation
            ref_svs = [
                SimpleVariant(
                    variant_id=str(v["variant_id"]),
                    problem=str(v["problem"]),
                    answer=str(v["answer"]),
                    p_pre=float(v["p_pre"]),
                    n_correct_hybrid=int(v["n_correct_hybrid"]),
                    b=float(v["b"]),
                )
                for v in ref_enriched[0]["selfbuilt_variants"]
            ]
            ref_simple_res = {
                "valid": True,
                "per_variant_outcomes": [[1] * 14 + [0] * 2, [1] * 10 + [0] * 6],
            }
            ref_auth_res = {"valid": True, "per_variant_outcomes": [[1] * 11 + [0] * 5]}
            ref_auth_entry = {
                "transfer_problem": "Author transfer prob",
                "transfer_answer": "9",
                "pre_solve_rate_transfer_problem": 6.0 / 16.0,
            }
            ref_metrics = compute_wnorm_and_author_from_posttests(
                ref_svs, ref_simple_res, ref_auth_res, ref_auth_entry
            )
            ref_norm_g = wnorm_normalized_gain(11.0 / 16.0, 6.0 / 16.0)
            ref_tiers = compute_per_tier_gw_groups(
                ref_enriched[0]["selfbuilt_variants"],
                ref_svs,
                ref_simple_res["per_variant_outcomes"],
            )

            self.assertTrue(got["wnorm_valid"])
            self.assertTrue(got["author_transfer_valid"])
            self.assertAlmostEqual(got["wnorm_g"], ref_metrics["wnorm_g"], places=12)
            self.assertAlmostEqual(got["wnorm_w"], ref_metrics["wnorm_w"], places=12)
            self.assertAlmostEqual(got["wnorm_g_over_w"], ref_metrics["wnorm_g_over_w"], places=12)
            self.assertAlmostEqual(got["author_transfer_g"], ref_metrics["author_transfer_g"], places=12)
            self.assertAlmostEqual(got["author_transfer_norm_g"], ref_norm_g, places=12)
            for tname in ("easy", "moderate", "hard"):
                self.assertEqual(
                    got["tier_gw_groups"]["by_pretest_tier"][tname]["valid"],
                    ref_tiers["by_pretest_tier"][tname]["valid"],
                )
                self.assertAlmostEqual(
                    got["tier_gw_groups"]["by_pretest_tier"][tname]["g_over_w"],
                    ref_tiers["by_pretest_tier"][tname]["g_over_w"],
                    places=12,
                )

            # (d) Verify summarize_dev100_4b_results produces exact Tables 1-4 & paired diffs
            recs = []
            for arm_id, bump in (("cs_bsp_4b", 0.15), ("repro_a", 0.0), ("route_a2", 0.05)):
                recs.append(
                    {
                        "arm_id": arm_id,
                        "source_id": "dev_s0",
                        "is_hard46": True,
                        "dialogue_idx": 0,
                        **got,
                        "wnorm_g_over_w": got["wnorm_g_over_w"] + bump,
                        "author_transfer_g": got["author_transfer_g"] + bump,
                        "author_transfer_norm_g": got["author_transfer_norm_g"] + bump,
                        "ever_solved": True,
                        "worked_boxed_correct": True,
                        "hit_10": False,
                        "hit_max_turns": False,
                        "eoc_used": True,
                        "teacher_turns": 5,
                        "tutor_turns": 5,
                        "student_turns": 4,
                        "blanked_turns": 0,
                        "blanked_teacher_turns": 0,
                        "phase_parsed_turns": 5 if arm_id == "cs_bsp_4b" else 0,
                        "phase2_triggered": arm_id == "cs_bsp_4b",
                        "phase3_triggered": arm_id == "cs_bsp_4b",
                        "visible_tokens_per_turn": 90.0,
                        "thinking_tokens_turn1": 220,
                        "thinking_tokens_turn2plus_list": [180, 160, 150, 140],
                        "thinking_tokens_turn2plus_mean": 157.5,
                        "thinking_tokens_total": 850,
                        "student_tokens_total": 400,
                        "student_tokens_before_correct": 250,
                        "student_tokens_after_correct": 150,
                        "no_leak": "OK",
                        "teaching": "OK",
                    }
                )
            summ = summarize_dev100_4b_results(
                recs, dev_hard46_ids={"dev_s0"}, seed=42, bootstrap_draws=200
            )
            diff_ra = summ["full_dev100"]["paired"]["cs_bsp_4b_minus_repro_a"]
            self.assertAlmostEqual(diff_ra["self_all_gw"]["diff"], 0.15, places=12)
            self.assertAlmostEqual(diff_ra["author_all_g"]["diff"], 0.15, places=12)
            self.assertAlmostEqual(diff_ra["author_all_norm_g"]["diff"], 0.15, places=12)
            self.assertAlmostEqual(summ["full_dev100"]["arms"]["cs_bsp_4b"]["phase_parse_rate"], 1.0, places=12)
            self.assertAlmostEqual(summ["full_dev100"]["arms"]["repro_a"]["phase_parse_rate"], 0.0, places=12)
            self.assertIn("hard", summ["table2_by_pretest_tier"])

    # ------------------------------------------------------------------
    # Test 9: kit-v11 Option-C forward expansion, meta/answer/window/temp/coverage gates
    # ------------------------------------------------------------------
    def test_9_optc_expansion_meta_guard_answer_gate_consistency_and_coverage_gate(self) -> None:
        async def _no_sleep(_d: float) -> None:
            return None

        # (a) judge_spine_consistency_n3 MUST enforce temperature > 0 when n > 1 (fix vLLM 400 bug)
        self.assertGreater(CONSISTENCY_DEFAULT_TEMP, 0.0)
        with self.assertRaises(ValueError):
            asyncio.run(
                judge_spine_consistency_n3(
                    qwen4_client=_MockAsyncOpenAI(lambda _k: None),
                    problem="P",
                    chain_body="C",
                    tail_4lines="T",
                    turn1_visible="V",
                    num_votes=3,
                    temperature=0.0,
                    sleep_fn=_no_sleep,
                )
            )

        def _q4_2of3_true(kwargs):
            self.assertEqual(kwargs["n"], 3)
            self.assertGreater(kwargs["temperature"], 0.0)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content='{"consistent": true}')),
                    SimpleNamespace(message=SimpleNamespace(content='{"consistent": false}')),
                    SimpleNamespace(message=SimpleNamespace(content='{"consistent": true}')),
                ]
            )

        j_ok = asyncio.run(
            judge_spine_consistency_n3(
                qwen4_client=_MockAsyncOpenAI(_q4_2of3_true),
                problem="Solve 3x+5=20",
                chain_body="Let us solve 3x+5=20 step by step.",
                tail_4lines="[Spine] 1) 3x+5=20 -> 2) 3x=15 -> 3) x=5",
                turn1_visible="What happens if you subtract 5 from both sides?",
                sleep_fn=_no_sleep,
            )
        )
        self.assertTrue(j_ok["consistent"])
        self.assertEqual(j_ok["yes_votes"], 2)

        def _fail_handler(_kwargs):
            raise RuntimeError("boom")

        j_fail = asyncio.run(
            judge_spine_consistency_n3(
                qwen4_client=_MockAsyncOpenAI(_fail_handler),
                problem="P",
                chain_body="C",
                tail_4lines="T",
                turn1_visible="V",
                num_retries=0,
                sleep_fn=_no_sleep,
            )
        )
        self.assertFalse(j_fail["consistent"])
        self.assertEqual(j_fail["tech_failed_votes"], 3)

        # (b) Expansion prompt MUST NOT contain gold_answer
        secret_gold = "SECRET_GOLD_ANS_98765"
        exp_prompt = build_optc_expand_prompt(
            problem="Solve 3x+5=20.",
            spine_anchor="1) 3x+5=20 -> 2) 3x=15 -> 3) x=5",
            draft_anchor="Isolate 3x then divide by 3.",
            difficulty_bucket="hard_mid",
        )
        self.assertNotIn(secret_gold, exp_prompt)

        # (c) Meta-language & early tag regex guard MUST reject all forbidden phrases
        for bad_txt in (
            "Following the spine, we get x=5.",
            "From the reference solution we see x=5.",
            "Using the provided note, x=5.",
            "Using the given hint, x=5.",
            "As in the tutor note, x=5.",
            "Working backwards from 5, we verify 3(5)+5=20.",
            "Let us write [Spine] 1) 3x+5=20.",
            "Thinking </think> done.",
        ):
            clean, hits = check_optc_meta_language(bad_txt)
            self.assertFalse(clean, f"Should have rejected meta text: {bad_txt}")
            self.assertTrue(len(hits) >= 1)

        clean_ok, hits_ok = check_optc_meta_language(
            "Let us carefully read the equation 3x + 5 = 20. First subtract 5 from both sides to get 3x = 15. "
            "Dividing by 3 yields x = 5. Substituting back: 3(5) + 5 = 20, so the answer is \\boxed{5}."
        )
        self.assertTrue(clean_ok)
        self.assertEqual(hits_ok, [])

        # (d) Length windows, wrong-answer rejection, <= 1750 Turn-1 cap & full process_optc_dialogue
        q4_equiv_cli = _MockAsyncOpenAI(
            lambda _k: SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"equivalent": true}'))]
            )
        )
        grader = Qwen4HybridGrader(
            client=q4_equiv_cli,
            rule_grader=lambda resp, gt: {"acc": int(f"\\boxed{{{gt}}}" in resp), "incorrect_format": 0},
            sleep_fn=_no_sleep,
        )

        # Build a clean ~500-word (~675 approx tokens) first-person derivation inside hard_mid [450, 1200]
        good_step = (
            "Let us carefully solve the linear equation 3x + 5 = 20 step by step. "
            "First we subtract 5 from both sides so 3x + 5 - 5 = 20 - 5, giving 3x = 15. "
            "Next we divide both sides by 3 to isolate x, obtaining x = 15 / 3 = 5. "
            "Let us verify carefully by substituting x = 5 back into the original equation: 3 times 5 is 15, and 15 plus 5 equals 20. "
        )
        good_derivation = (good_step * 7) + "Everything checks out completely, so the verified final result is \\boxed{5}."
        wrong_derivation = (good_step * 7) + "Thus the final result is \\boxed{999}."
        too_short_derivation = "Subtract 5 to get 3x=15, so x=\\boxed{5}."
        meta_derivation = "According to the given hint and spine, " + good_derivation

        # Reject wrong answer
        def _q4_wrong(kwargs):
            n = int(kwargs.get("n", 1))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=wrong_derivation)) for _ in range(n)]
            )

        res_wrong = asyncio.run(
            expand_and_verify_turn1_optc(
                qwen4_client=_MockAsyncOpenAI(_q4_wrong),
                grader=grader,
                problem="Solve 3x+5=20.",
                gold_answer="5",
                spine_anchor="1) 3x+5=20 -> 2) 3x=15 -> 3) x=5",
                draft_anchor="Isolate 3x.",
                tail_4lines="[Spine] 1) 3x+5=20 -> 2) 3x=15 -> 3) x=5\n[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n[Phase] PHASE_1_ALIGN\n[Plan] Ask to isolate 3x.",
                turn1_visible="What operation isolates 3x?",
                difficulty_bucket="hard_mid",
                allow_length_retry=False,
                sleep_fn=_no_sleep,
            )
        )
        self.assertFalse(res_wrong["accepted"])
        self.assertEqual(res_wrong["status"], "discard_wrong_answer")

        # Reject too-short & meta-language
        def _q4_short_and_meta(kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content=too_short_derivation)),
                    SimpleNamespace(message=SimpleNamespace(content=meta_derivation)),
                ]
            )

        res_sm = asyncio.run(
            expand_and_verify_turn1_optc(
                qwen4_client=_MockAsyncOpenAI(_q4_short_and_meta),
                grader=grader,
                problem="Solve 3x+5=20.",
                gold_answer="5",
                spine_anchor="1) 3x+5=20 -> 2) 3x=15 -> 3) x=5",
                draft_anchor="Isolate 3x.",
                tail_4lines="[Spine] 1) 3x+5=20 -> 2) 3x=15 -> 3) x=5\n[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n[Phase] PHASE_1_ALIGN\n[Plan] Ask to isolate 3x.",
                turn1_visible="What operation isolates 3x?",
                difficulty_bucket="hard_mid",
                allow_length_retry=False,
                sleep_fn=_no_sleep,
            )
        )
        self.assertFalse(res_sm["accepted"])
        self.assertGreaterEqual(res_sm["reject_reasons"].get("too_short", 0), 1)
        self.assertGreaterEqual(res_sm["reject_reasons"].get("meta_language", 0), 1)

        # Reject max_turn1_target_tokens > 1750 hard cap
        with self.assertRaises(AssertionError):
            asyncio.run(
                expand_and_verify_turn1_optc(
                    qwen4_client=_MockAsyncOpenAI(_q4_wrong),
                    grader=grader,
                    problem="P",
                    gold_answer="5",
                    spine_anchor="S",
                    draft_anchor="D",
                    tail_4lines="T",
                    turn1_visible="V",
                    difficulty_bucket="hard_mid",
                    max_turn1_target_tokens=MAX_TURN1_TARGET_TOKENS + 1,
                    sleep_fn=_no_sleep,
                )
            )

        # Accept valid forward derivation + consistency n=3 (temp=0.6) -> render SFT mask
        def _q4_combined(kwargs):
            prompt = kwargs["messages"][0]["content"]
            n = int(kwargs.get("n", 1))
            if "consistency verifier" in prompt:
                self.assertEqual(n, 3)
                self.assertGreater(kwargs["temperature"], 0.0)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(message=SimpleNamespace(content='{"consistent": true}'))
                        for _ in range(n)
                    ]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=good_derivation)) for _ in range(n)]
            )

        base_dialogue = {
            "source_id": "s1",
            "dialogue_idx": 0,
            "problem": "Solve 3x+5=20.",
            "difficulty_bucket": "hard_mid",
            "messages": [
                {"role": "user", "content": STUDENT_OPENING_TEMPLATE.format(problem="Solve 3x+5=20.")},
                {
                    "role": "assistant",
                    "content": (
                        "Short 27B thought.\n"
                        "[Spine] 1) 3x+5=20 -> 2) 3x=15 -> 3) x=5\n"
                        "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
                        "[Phase] PHASE_1_ALIGN\n"
                        "[Plan] Ask student to isolate 3x.\n</think>\n\n"
                        "What operation isolates the 3x term?"
                    ),
                },
                {"role": "user", "content": "Subtract 5 to get 3x=15, so x=\\boxed{5}."},
                {
                    "role": "assistant",
                    "content": (
                        "Verified x=5.\n"
                        "[Spine] 1) 3x+5=20 -> 2) 3x=15 -> 3) x=5\n"
                        "[State] turn=2/10 | step=3/3 | diag=CONSOLIDATED | conf=VERIFIED\n"
                        "[Phase] PHASE_3_CLOSE\n"
                        "[Plan] Close cleanly.\n</think>\n\n"
                        "Great job! That is completely right.\n<end_of_conversation>"
                    ),
                },
            ],
        }
        r_kept = asyncio.run(
            process_optc_dialogue(
                base_dialogue,
                gold_answer="5",
                difficulty_bucket="hard_mid",
                qwen4_client=_MockAsyncOpenAI(_q4_combined),
                grader=grader,
                sleep_fn=_no_sleep,
            )
        )
        self.assertTrue(r_kept["kept"])
        t1 = r_kept["dialogue"]["normalized_turns"][0]
        self.assertIn("Let us carefully solve the linear equation", t1["think_body"])
        self.assertIn("[Spine] 1) 3x+5=20 -> 2) 3x=15 -> 3) x=5", t1["think_body"])
        self.assertLessEqual(t1["turn1_target_tokens"], MAX_TURN1_TARGET_TOKENS)

        tmpl, _ = load_author_teacher_prompt_template()
        tok = _MockQwen35Tokenizer()
        rend = render_sft_turn_and_mask(
            problem="Solve 3x+5=20.",
            history_visible=t1["history_visible"],
            think_body=t1["think_body"],
            visible_reply=t1["visible_reply"],
            teacher_prompt_template=tmpl,
            tokenizer=tok,
            max_seq_length=8192,
        )
        self.assertFalse(rend["truncated"])
        self.assertTrue(all(x == -100 for x in rend["labels"][: rend["prompt_len"]]))
        self.assertEqual(rend["labels"][rend["prompt_len"] :], rend["input_ids"][rend["prompt_len"] :])

        # (e) Hard >=85% all/hard coverage & p50 in [600, 1200] pre-SFT gate
        g_ok = evaluate_optc_pre_sft_gate(
            kept_unique_problems=510,
            total_option_b_problems=574,
            kept_hard_mid_problems=310,
            total_option_b_hard_mid_problems=355,
            turn1_think_tokens_p50=850.0,
            fail_rate=0.001,
        )
        self.assertTrue(g_ok["passed"])
        # Each individual gate failure MUST block SFT
        self.assertFalse(
            evaluate_optc_pre_sft_gate(
                kept_unique_problems=480, total_option_b_problems=574,
                kept_hard_mid_problems=310, total_option_b_hard_mid_problems=355,
                turn1_think_tokens_p50=850.0, fail_rate=0.0,
            )["passed"]
        )
        self.assertFalse(
            evaluate_optc_pre_sft_gate(
                kept_unique_problems=510, total_option_b_problems=574,
                kept_hard_mid_problems=295, total_option_b_hard_mid_problems=355,
                turn1_think_tokens_p50=850.0, fail_rate=0.0,
            )["passed"]
        )
        self.assertFalse(
            evaluate_optc_pre_sft_gate(
                kept_unique_problems=510, total_option_b_problems=574,
                kept_hard_mid_problems=310, total_option_b_hard_mid_problems=355,
                turn1_think_tokens_p50=550.0, fail_rate=0.0,
            )["passed"]
        )
        self.assertFalse(
            evaluate_optc_pre_sft_gate(
                kept_unique_problems=510, total_option_b_problems=574,
                kept_hard_mid_problems=310, total_option_b_hard_mid_problems=355,
                turn1_think_tokens_p50=850.0, fail_rate=0.02,
            )["passed"]
        )

    # ------------------------------------------------------------------
    # Test 10: kit-v10 two-arm same-run + reused route_a2 & pre-registered gate
    # ------------------------------------------------------------------
    def test_10_eval_v2_two_arm_reuse_a2_and_preregistered_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dev100_4b_eval.jsonl"
            rows = []
            for s in range(3):
                for d in range(2):
                    rows.append({"arm_id": "route_a2", "source_id": f"p{s}", "dialogue_idx": d})
                    rows.append({"arm_id": "repro_a", "source_id": f"p{s}", "dialogue_idx": d})
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            reused = load_reused_arm_records(p, "route_a2", expected_count=6, expected_problems=3)
            self.assertEqual(len(reused), 6)
            self.assertTrue(all(r["arm_id"] == "route_a2" for r in reused))

            with self.assertRaises(AssertionError):
                load_reused_arm_records(p, "route_a2", expected_count=400, expected_problems=100)

        def _mk_summary(d_self: float, d_auth: float, t_rej: float, cs_bl: float, ra_bl: float) -> dict:
            return {
                "full_dev100": {
                    "arms": {
                        "cs_bsp_4b": {
                            "teaching_reject_rate": {"mean": t_rej},
                            "blanked_turn_rate": cs_bl,
                        },
                        "repro_a": {
                            "teaching_reject_rate": {"mean": 0.12},
                            "blanked_turn_rate": ra_bl,
                        },
                    },
                    "paired": {
                        "cs_bsp_4b_minus_repro_a": {
                            "self_all_gw": {"diff": d_self},
                            "author_all_g": {"diff": d_auth},
                        }
                    },
                }
            }

        g_pass = evaluate_v2_preregistered_gate(_mk_summary(0.025, 0.021, 0.18, 0.05, 0.12))
        self.assertTrue(g_pass["all_passed"])

        # Each single boundary violation MUST fail the pre-registered gate
        self.assertFalse(evaluate_v2_preregistered_gate(_mk_summary(0.019, 0.030, 0.15, 0.05, 0.12))["all_passed"])
        self.assertFalse(evaluate_v2_preregistered_gate(_mk_summary(0.030, 0.019, 0.15, 0.05, 0.12))["all_passed"])
        self.assertFalse(evaluate_v2_preregistered_gate(_mk_summary(0.030, 0.030, 0.21, 0.05, 0.12))["all_passed"])
        self.assertFalse(evaluate_v2_preregistered_gate(_mk_summary(0.030, 0.030, 0.15, 0.13, 0.12))["all_passed"])

    # ------------------------------------------------------------------
    # Test 11: kit-v12 Stage 4 budget 256+1792=2048, KL=0.02, clean 1889,
    #          zero EOC extra penalty, backup SHA-256, Qwen4 n=3 whitelist
    # ------------------------------------------------------------------
    def test_11_stage4_budget_2048_kl_clean1889_no_eoc_and_qwen4_whitelist(self) -> None:
        import importlib.util
        import pandas as pd
        import sys
        import types
        from typing import Any

        from training.a_group_pro5000 import pro5000_config as pcfg
        from training.a_group_pro5000 import pro5000_trainer_entry as pentry
        from training.a_group_pro5000.stage2_pilot import build_trainer_env
        from training.cs_bsp_t052.stage4_rl_runner import (
            STAGE4_KL_LOSS_COEF,
            STAGE4_MAX_MODEL_LEN,
            STAGE4_MAX_RESPONSE_LENGTH,
            STAGE4_MAX_THINKING_TOKENS_PER_TURN,
            STAGE4_MAX_TOKENS_PER_TURN,
            STAGE4_TEST_FREQ,
            STAGE4_TOTAL_STEPS,
            backup_sft_v2_checkpoint,
            build_clean_1889_parquet,
            build_qwen4_judge_cmd,
            build_stage4_rl_launch_config,
        )
        from training.routeA_reward.reward_function import _majority_vote_with_batch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # (a) Backup SFT v2 epoch_2 + SHA-256 verification + idempotent reuse
            src_ckpt = root / "shm_epoch2"
            src_ckpt.mkdir()
            (src_ckpt / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
            (src_ckpt / "model.safetensors").write_bytes(b"fake-bf16-weights")
            dst_ckpt = root / "data_backup"
            manifest = root / "backup_sha.json"
            b1 = backup_sft_v2_checkpoint(src_ckpt, dst_ckpt, manifest)
            self.assertFalse(b1["reused_existing_backup"])
            self.assertTrue(b1["verified"])
            self.assertEqual(b1["file_count"], 2)
            b2 = backup_sft_v2_checkpoint(src_ckpt, dst_ckpt, manifest)
            self.assertTrue(b2["reused_existing_backup"])

            # (b) Clean train parquet drops T-041 IDs and val 5-gram overlaps, asserts zero overlap
            t041_json = root / "t041.json"
            t041_json.write_text(
                json.dumps(
                    {
                        "selfbuilt": {
                            "D_our_train": {
                                "orig": [{"matched_refs": [{"row_refs": [["t_bad_1", "orig"]]}]}]
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            val_prob_txt = "Find the unique positive integer x satisfying x squared plus 4x equals 45 today"
            train_rows = [
                {
                    "prompt": [{"role": "user", "content": "P0"}],
                    "extra_info": {
                        "source_id": "t_bad_1",
                        "problem": "Overlap with test set problem alpha beta gamma delta",
                        "answer": "1",
                        "variants": [{"variant_id": "v0", "problem": "V0", "answer": "1", "n_correct_hybrid": 8}],
                    },
                },
                {
                    "prompt": [{"role": "user", "content": "P1"}],
                    "extra_info": {
                        "source_id": "t_val_dup",
                        "problem": val_prob_txt,
                        "answer": "5",
                        "variants": [{"variant_id": "v0", "problem": "V1", "answer": "5", "n_correct_hybrid": 8}],
                    },
                },
                {
                    "prompt": [{"role": "user", "content": "P2"}],
                    "extra_info": {
                        "source_id": "t_clean_1",
                        "problem": "Compute the sum of all prime factors of 2310 in base ten cleanly",
                        "answer": "28",
                        "variants": [{"variant_id": "v0", "problem": "V2", "answer": "28", "n_correct_hybrid": 4}],
                    },
                },
                {
                    "prompt": [{"role": "user", "content": "P3"}],
                    "extra_info": {
                        "source_id": "t_clean_2",
                        "problem": "Evaluate the definite integral of 3t squared from zero to four exactly",
                        "answer": "64",
                        "variants": [{"variant_id": "v0", "problem": "V3", "answer": "64", "n_correct_hybrid": 12}],
                    },
                },
            ]
            val_rows = [
                {
                    "prompt": [{"role": "user", "content": "PV"}],
                    "extra_info": {"source_id": "val_0", "problem": val_prob_txt, "answer": "5"},
                }
            ]
            src_tr = root / "src_train.parquet"
            src_va = root / "src_val.parquet"
            pd.DataFrame(train_rows).to_parquet(src_tr, index=False)
            pd.DataFrame(val_rows).to_parquet(src_va, index=False)

            clean_pq, cmeta = build_clean_1889_parquet(
                src_train_parquet=src_tr,
                src_val_parquet=src_va,
                t041_matched_json=t041_json,
                out_dir=root / "clean_out",
                expected_clean_rows=2,
                verify_w_bar=False,
            )
            self.assertTrue(clean_pq.is_file())
            self.assertEqual(cmeta["t041_dropped_rows"], 1)
            self.assertEqual(cmeta["val_ngram_dropped_rows"], 1)
            self.assertEqual(cmeta["clean_train_rows"], 2)
            self.assertEqual(cmeta["val_overlap_check"]["id_collisions"], 0)
            self.assertEqual(cmeta["val_overlap_check"]["ngram_collisions"], 0)

            # (c) Stage 4 Hydra overrides & trainer env lock all Inbox #6 parameters
            overrides, tenv, _conv_dir = build_stage4_rl_launch_config(
                pcfg_mod=pcfg,
                build_trainer_env_fn=build_trainer_env,
                base=root,
                work=root / "rl_work",
                ckpt_dir=root / "rl_ckpts",
                raytmp=root / "raytmp",
                repo=root / "repo",
                tutor_model=dst_ckpt,
                student_name="Llama-3.1-8B-Instruct-test",
                interaction=root / "interaction.yaml",
                student_api_base="http://127.0.0.1:18961/v1",
                judge_api_base="http://127.0.0.1:18962/v1",
                student_ctrl_urls=["http://127.0.0.1:18971", "http://127.0.0.1:18972"],
                data_dir=root / "clean_out",
                train_parquet_path=clean_pq,
                w_bar=4.192,
            )
            ov_set = set(overrides)
            self.assertIn(f"custom_reward_function.reward_kwargs.max_tokens_per_turn={STAGE4_MAX_TOKENS_PER_TURN}", ov_set)
            self.assertIn(f"custom_reward_function.reward_kwargs.max_thinking_tokens_per_turn={STAGE4_MAX_THINKING_TOKENS_PER_TURN}", ov_set)
            self.assertEqual(STAGE4_MAX_TOKENS_PER_TURN + STAGE4_MAX_THINKING_TOKENS_PER_TURN, 2048)
            self.assertIn(f"data.max_response_length={STAGE4_MAX_RESPONSE_LENGTH}", ov_set)
            self.assertIn(f"max_model_len={STAGE4_MAX_MODEL_LEN}", ov_set)
            self.assertIn("actor_rollout_ref.actor.use_kl_loss=true", ov_set)
            self.assertIn("actor_rollout_ref.actor.kl_loss_type=low_var_kl", ov_set)
            self.assertIn(f"actor_rollout_ref.actor.kl_loss_coef={STAGE4_KL_LOSS_COEF}", ov_set)
            self.assertIn("actor_rollout_ref.ref.fsdp_config.param_offload=true", ov_set)
            self.assertIn(f"trainer.total_training_steps={STAGE4_TOTAL_STEPS}", ov_set)
            self.assertIn(f"trainer.test_freq={STAGE4_TEST_FREQ}", ov_set)
            self.assertIn("trainer.val_before_train=false", ov_set)
            self.assertIn("+custom_reward_function.reward_kwargs.mode=weighted_norm", ov_set)
            self.assertIn("+custom_reward_function.reward_kwargs.lambda_leak=0.15", ov_set)
            self.assertIn("+custom_reward_function.reward_kwargs.lambda_len=0.15", ov_set)
            self.assertIn("algorithm.norm_adv_by_std_in_grpo=true", ov_set)
            self.assertIn("vars.judge_model_name=qwen4-35b-a3b", ov_set)
            self.assertIn("+custom_reward_function.reward_kwargs.judge_batch_n=true", ov_set)
            self.assertIn("+custom_reward_function.reward_kwargs.student_batch_n=true", ov_set)
            self.assertIn("+custom_reward_function.reward_kwargs.qwen4_json_whitelist=true", ov_set)
            self.assertEqual(tenv["MODEL_PATH"], str(dst_ckpt))
            # ZERO extra EOC penalty anywhere in overrides
            self.assertFalse(any("eoc" in x.lower() for x in overrides))

            # (d) Real EduardoAgentLoop MUST dispatch turn_params["max_tokens"] == 2048
            #     and keep_teacher_budgets MUST preserve (256, 1792) after veRL migration
            captured_turn_params: dict[str, Any] = {}

            class _FakeToolAgentLoop:
                def __init__(self, config: dict[str, Any], **_kw: Any) -> None:
                    self.config = config

                async def _handle_generating_state(self, _ad: Any, sp: dict[str, Any], ignore_termination: bool = False) -> str:
                    captured_turn_params.update(sp)
                    return "DONE"

            fake_al = types.ModuleType("verl.experimental.agent_loop.agent_loop")
            fake_al.register = lambda _name: (lambda cls: cls)
            fake_tal = types.ModuleType("verl.experimental.agent_loop.tool_agent_loop")
            fake_tal.AgentData = Any
            fake_tal.AgentState = Any
            fake_tal.ToolAgentLoop = _FakeToolAgentLoop
            saved_mods = {
                k: sys.modules.get(k)
                for k in ("verl", "verl.experimental", "verl.experimental.agent_loop",
                          "verl.experimental.agent_loop.agent_loop", "verl.experimental.agent_loop.tool_agent_loop")
            }
            try:
                sys.modules["verl"] = types.ModuleType("verl")
                sys.modules["verl.experimental"] = types.ModuleType("verl.experimental")
                sys.modules["verl.experimental.agent_loop"] = types.ModuleType("verl.experimental.agent_loop")
                sys.modules["verl.experimental.agent_loop.agent_loop"] = fake_al
                sys.modules["verl.experimental.agent_loop.tool_agent_loop"] = fake_tal
                import eduardo.eduardo_agent_loop as eal_mod
                eal_cls = eal_mod.EduardoAgentLoop
                loop = eal_cls(
                    {
                        "custom_reward_function": {
                            "reward_kwargs": {
                                "max_tokens_per_turn": STAGE4_MAX_TOKENS_PER_TURN,
                                "max_thinking_tokens_per_turn": STAGE4_MAX_THINKING_TOKENS_PER_TURN,
                            }
                        }
                    }
                )
                ad = SimpleNamespace(messages=[], assistant_turns=1, user_turns=1, extra_fields={})
                asyncio.run(loop._handle_generating_state(ad, {"temperature": 1.15}))
                self.assertEqual(captured_turn_params["max_tokens"], 2048)
            finally:
                for k, old in saved_mods.items():
                    if old is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = old

            # keep_teacher_budgets with OmegaConf (256, 1792) — fallback stub when omegaconf absent on CPU host
            try:
                from omegaconf import OmegaConf

                cfg_migrated = OmegaConf.create(
                    {
                        "reward": {
                            "custom_reward_function": {
                                "path": "pkg://training.routeA_reward.reward_function",
                                "name": "route_a_reward_func",
                                "reward_kwargs": {"max_tokens_per_turn": 256, "max_thinking_tokens_per_turn": 1792},
                            }
                        }
                    }
                )
                vis_b, thk_b = pentry.keep_teacher_budgets(cfg_migrated, expected_visible=256, expected_thinking=1792)
                self.assertEqual((vis_b, thk_b), (256, 1792))
                self.assertEqual(cfg_migrated.custom_reward_function.reward_kwargs.max_tokens_per_turn, 256)
                self.assertEqual(cfg_migrated.custom_reward_function.reward_kwargs.max_thinking_tokens_per_turn, 1792)
            except ModuleNotFoundError:
                from contextlib import contextmanager

                class _AttrDict(dict):
                    def __getattr__(self, k):
                        return self[k]

                    def __setattr__(self, k, v):
                        self[k] = _AttrDict(v) if isinstance(v, dict) else v

                fake_oc = types.ModuleType("omegaconf")

                @contextmanager
                def _open_dict(_c):
                    yield

                fake_oc.open_dict = _open_dict
                sys.modules["omegaconf"] = fake_oc
                try:
                    cfg_migrated = _AttrDict(
                        {
                            "reward": _AttrDict(
                                {
                                    "custom_reward_function": _AttrDict(
                                        {
                                            "path": "pkg://training.routeA_reward.reward_function",
                                            "name": "route_a_reward_func",
                                            "reward_kwargs": {"max_tokens_per_turn": 256, "max_thinking_tokens_per_turn": 1792},
                                        }
                                    )
                                }
                            )
                        }
                    )
                    vis_b, thk_b = pentry.keep_teacher_budgets(cfg_migrated, expected_visible=256, expected_thinking=1792)
                    self.assertEqual((vis_b, thk_b), (256, 1792))
                    self.assertEqual(cfg_migrated.custom_reward_function["reward_kwargs"]["max_tokens_per_turn"], 256)
                    self.assertEqual(cfg_migrated.custom_reward_function["reward_kwargs"]["max_thinking_tokens_per_turn"], 1792)
                finally:
                    sys.modules.pop("omegaconf", None)

            # (e) Dual Qwen4 command & n=3 majority vote with T-046 LaTeX backslash JSON whitelist repair
            q4_cmd = build_qwen4_judge_cmd(Path("/env/vllm-qwen4/bin/python"), qwen4_model=Path("/dev/shm/Qwen4"), port=18973)
            self.assertIn("--served-model-name", q4_cmd)
            self.assertIn("qwen4-35b-a3b", q4_cmd)
            self.assertIn("--tensor-parallel-size", q4_cmd)

            def _q4_latex_votes(kwargs):
                self.assertEqual(kwargs["n"], 3)
                self.assertEqual(kwargs["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
                # Unescaped LaTeX \frac in JSON reasoning -> strict json.loads fails, T-046 whitelist repairs cleanly
                raw_ok = '{"reasoning": "Tutor correctly guides \\frac{1}{2} + \\sqrt{4} without error.", "decision": "OK"}'
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=raw_ok)) for _ in range(3)]
                )

            nl, teach, _ = asyncio.run(
                _majority_vote_with_batch(
                    messages=[{"role": "assistant", "content": "Try isolating x."}],
                    problem="Solve 2x=1",
                    answer="1/2",
                    client=_MockAsyncOpenAI(_q4_latex_votes),
                    model="qwen4-35b-a3b",
                    num_votes=3,
                    batch_n=True,
                    qwen4_json_whitelist=True,
                )
            )
            self.assertEqual(nl, "OK")
            self.assertEqual(teach, "OK")

    # ------------------------------------------------------------------
    # Test 12: kit-v12 Step 0 CPU blanked/FTF check + Step 5 & Step 10 stop-loss gates
    # ------------------------------------------------------------------
    def test_12_stage4_step0_blanked_ftf_and_step5_step10_stop_gates(self) -> None:
        from training.cs_bsp_t052.stage4_rl_runner import (
            evaluate_stage4_gate1_step5,
            evaluate_stage4_gate2_step10,
            monitor_stage4_rl_process,
            run_step0_v2_blanked_ftf_check,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # (a) Step 0 CPU blanked vs FTF overlap check
            v2_jsonl = root / "dev100_4b_eval.jsonl"
            v2_rows = [
                # FTF with Turn-1 blanked (no </think>)
                {
                    "arm_id": "cs_bsp_4b", "source_id": "p0", "dialogue_idx": 0,
                    "ever_solved": False, "eoc_used": True, "teaching": "REJECT",
                    "messages": [{"role": "user", "content": "P"}, {"role": "assistant", "content": "Unfinished thinking no close tag"}],
                },
                # FTF with Turn-1 clean
                {
                    "arm_id": "cs_bsp_4b", "source_id": "p0", "dialogue_idx": 1,
                    "ever_solved": False, "eoc_used": True, "teaching": "REJECT",
                    "messages": [{"role": "user", "content": "P"}, {"role": "assistant", "content": "Thought.\n</think>\n\nVisible reply."}],
                },
                # TTT with Turn-1 blanked
                {
                    "arm_id": "cs_bsp_4b", "source_id": "p1", "dialogue_idx": 0,
                    "ever_solved": True, "eoc_used": True, "teaching": "OK",
                    "messages": [{"role": "user", "content": "P"}, {"role": "assistant", "content": "Hit 2048 without closing"}],
                },
                # Other arm ignored
                {
                    "arm_id": "repro_a", "source_id": "p0", "dialogue_idx": 0,
                    "ever_solved": False, "eoc_used": True, "teaching": "REJECT",
                    "messages": [{"role": "user", "content": "P"}, {"role": "assistant", "content": "Blank"}],
                },
            ]
            v2_jsonl.write_text("\n".join(json.dumps(r) for r in v2_rows) + "\n", encoding="utf-8")
            s0 = run_step0_v2_blanked_ftf_check(v2_jsonl, root / "step0.json")
            self.assertEqual(s0["n_dialogues"], 3)
            self.assertEqual(s0["turn1_blanked_dialogues"], 2)
            self.assertEqual(s0["ftf_dialogues"], 2)
            self.assertEqual(s0["turn1_blanked_and_ftf_overlap"], 1)
            self.assertEqual(s0["crosstab_turn1_blanked"]["FTF"], 1)
            self.assertEqual(s0["crosstab_turn1_blanked"]["TTT"], 1)

            # Helper to write synthetic step-statistics + eduardo_conversations
            def _write_step(work: Path, s: int, *, rej: float, phase_ok: bool, kl: float, fails: int = 0) -> None:
                sdir = work / "step-statistics"
                cdir = work / "eduardo_conversations"
                sdir.mkdir(parents=True, exist_ok=True)
                cdir.mkdir(parents=True, exist_ok=True)
                row = {
                    "step": s,
                    "metrics": {"actor/kl_loss": kl, "timing_s/step": 400.0},
                    "routeA_metrics": {
                        "n_rollouts": 10,
                        "metrics": {
                            "eduardo/routeA2_gate_teaching_any_rate": rej,
                            "eduardo/routeA2_wnorm_g_over_w_mean": 0.35,
                            "eduardo/routeA2_wnorm_valid_rate": 1.0 - rej,
                            "eduardo/routeA_grader_llm_calls_total": 100.0,
                            "eduardo/routeA_grader_tech_failed_total": float(fails),
                            "eduardo/routeA2_posttest_student_calls_total": 100.0,
                            "eduardo/routeA2_posttest_student_failed_total": 0.0,
                        },
                    },
                }
                (sdir / f"{s}.json").write_text(json.dumps(row), encoding="utf-8")
                asst_txt = (
                    "Deriv.\n[Spine] 1) a -> 2) b\n[State] turn=1/10 | step=1/2 | diag=NO_ATTEMPT | conf=VERIFIED\n"
                    "[Phase] PHASE_1_ALIGN\n[Plan] Ask.\n</think>\n\nWhat is next?"
                    if phase_ok
                    else "Plain think without tags.\n</think>\n\nWhat is next?"
                )
                c_rows = [
                    {
                        "step": s,
                        "gates": {"teaching": "REJECT" if i < int(round(rej * 10)) else "OK", "no_leak": "OK"},
                        "messages": [
                            {"role": "user", "content": "Problem"},
                            {"role": "assistant", "content": asst_txt},
                            {"role": "user", "content": "So x = \\boxed{5}."},
                        ],
                    }
                    for i in range(10)
                ]
                (cdir / f"step_{s:04d}.jsonl").write_text("\n".join(json.dumps(r) for r in c_rows) + "\n", encoding="utf-8")

            # (b) Passing Step 5 Gate 1 & Passing Step 10 Gate 2 (rej drops 0.40 -> 0.25)
            w_pass = root / "w_pass"
            for s in range(1, 11):
                rej_s = 0.40 if s <= 2 else (0.32 if s <= 7 else 0.25)
                _write_step(w_pass, s, rej=rej_s, phase_ok=True, kl=0.015)
            g1 = evaluate_stage4_gate1_step5(w_pass / "step-statistics", w_pass / "eduardo_conversations")
            self.assertIsNotNone(g1)
            self.assertTrue(g1["passed"])
            g2 = evaluate_stage4_gate2_step10(w_pass / "step-statistics", w_pass / "eduardo_conversations")
            self.assertIsNotNone(g2)
            self.assertTrue(g2["passed"])
            self.assertAlmostEqual(g2["values"]["teach_reject_drop_pp"], 15.0, places=4)
            self.assertAlmostEqual(g2["values"]["student_boxed_8_10"], 1.0, places=4)

            # (c) Gate 1 FAIL on [Phase] collapse (< 90%) -> monitor stops immediately with rc=4
            w_g1_fail = root / "w_g1_fail"
            for s in range(1, 6):
                _write_step(w_g1_fail, s, rej=0.35, phase_ok=(s < 4), kl=0.02)
            stopped = {"called": False}

            class _FakeRunningProc:
                def poll(self):
                    return None

            rc_g1, r_g1, _ = monitor_stage4_rl_process(
                _FakeRunningProc(),
                w_g1_fail,
                stop_fn=lambda _p: stopped.__setitem__("called", True),
                poll_s=0.0,
                sleep_fn=lambda _t: None,
            )
            self.assertEqual(rc_g1, 4)
            self.assertTrue(stopped["called"])
            self.assertFalse(r_g1["passed"])
            self.assertIn("phase_parse_step4_5_ge_0p90", r_g1["failed_checks"])

            # (d) Gate 2 FAIL when teaching_reject does not drop >= 5pp OR stays > 30% -> monitor stops with rc=5
            w_g2_fail = root / "w_g2_fail"
            for s in range(1, 11):
                rej_s = 0.36 if s <= 2 else 0.33  # drop=3pp < 5pp AND abs=33% > 30%
                _write_step(w_g2_fail, s, rej=rej_s, phase_ok=True, kl=0.02)
            stopped2 = {"called": False}
            rc_g2, r_g1_ok, r_g2_bad = monitor_stage4_rl_process(
                _FakeRunningProc(),
                w_g2_fail,
                stop_fn=lambda _p: stopped2.__setitem__("called", True),
                poll_s=0.0,
                sleep_fn=lambda _t: None,
            )
            self.assertEqual(rc_g2, 5)
            self.assertTrue(stopped2["called"])
            self.assertTrue(r_g1_ok["passed"])
            self.assertFalse(r_g2_bad["passed"])
            self.assertIn("teach_reject_drop_ge_5pp", r_g2_bad["failed_checks"])
            self.assertIn("teach_reject_8_10_le_0p30", r_g2_bad["failed_checks"])

            # (e) Multi-step conversation sink regression: unlinking after step 1 MUST NOT lose step 2/3!
            import time as _t
            from training.routeA_reward.reward_function import (
                _emit_conversation_row,
                finalize_conversation_step,
            )

            conv_reg_dir = root / "conv_multi_step"
            for st_idx in (1, 2, 3):
                t0 = _t.monotonic_ns()
                _emit_conversation_row(
                    {"score": 0.25, "judge_teaching": "OK", "judge_no_leak": "OK", "gated": 0, "gate_fail_type": "none"},
                    msgs=[
                        {"role": "user", "content": f"P{st_idx}"},
                        {"role": "assistant", "content": "Thought.\n[Phase] PHASE_1_ALIGN\n</think>\n\nNext?"},
                    ],
                    mode="weighted_norm",
                    split="train",
                    source_id=f"s{st_idx}",
                    extra_info={"step": st_idx},
                    posttest_variants=[],
                    conv_dir_arg=conv_reg_dir,
                )
                t1 = _t.monotonic_ns()
                fin = finalize_conversation_step(conv_reg_dir, start_ns=t0, end_ns=t1, step=st_idx, split="train")
                self.assertEqual(fin["step_rows"], 1)
                step_file = conv_reg_dir / f"step_{st_idx:04d}.jsonl"
                self.assertTrue(step_file.is_file(), f"Missing {step_file} after previous step unlink!")
                self.assertEqual(len(step_file.read_text(encoding="utf-8").splitlines()), 1)

    # ------------------------------------------------------------------
    # Test 13: kit-v13 0-GPU env guard, CPU error-turn attribution (no guessing),
    #          strict whitelist /dev/shm cleanup, and zero plaintext leakage
    # ------------------------------------------------------------------
    def test_13_kit_v13_zero_gpu_cpu_attribution_no_guess_whitelist_cleanup_and_zero_leak(self) -> None:
        from training.cs_bsp_t052.stage4_cpu_attribution_and_cleanup import (
            analyze_dev100_cpu_attribution,
            assert_zero_gpu_env,
            safe_cleanup_t052_shm_work,
        )

        # (a) 0-GPU env lock: must fail unless CUDA_VISIBLE_DEVICES == ""
        old_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with self.assertRaises(RuntimeError):
                assert_zero_gpu_env()
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            with self.assertRaises(RuntimeError):
                assert_zero_gpu_env()
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            assert_zero_gpu_env()
        finally:
            if old_cuda is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # (b) CPU error attribution & no-guess unlocatable + thinking-length crosstab + zero leakage
            eval_jsonl = root / "dev100_4b_eval.jsonl"
            secret_p = "SECRET_PROBLEM_ALPHA_9911"
            secret_d = "SECRET_DIALOGUE_BETA_8822"
            secret_j = "SECRET_JUDGE_REASON_7733"

            def _simple_ver(pred: str, gold: str):
                p, g = pred.strip(), gold.strip()
                if not p or p == "AMBIG":
                    return None
                return p == g

            rows = [
                # cs_bsp_4b #0: Turn 1 blanked -> turn1_first_error (turn1_blanked)
                {
                    "arm_id": "cs_bsp_4b", "source_id": "p0", "dialogue_idx": 0, "is_hard46": True,
                    "ever_solved": False, "eoc_used": True, "teaching": "REJECT",
                    "thinking_tokens_turn1": 2048, "thinking_tokens_turn2plus_list": [300, 320],
                    "messages": [
                        {"role": "user", "content": secret_p},
                        {"role": "assistant", "content": f"Unfinished {secret_d} hitting 2048"},
                        {"role": "user", "content": "Help"},
                        {"role": "assistant", "content": "Ok.\n</think>\n\nNext step."},
                    ],
                },
                # cs_bsp_4b #1: Turn 1 nonblank wrong \boxed{999} vs gold 5 -> turn1_first_error (nonblank)
                {
                    "arm_id": "cs_bsp_4b", "source_id": "p1", "dialogue_idx": 0, "is_hard46": True,
                    "ever_solved": False, "eoc_used": True, "teaching": "REJECT",
                    "thinking_tokens_turn1": 1100, "thinking_tokens_turn2plus_list": [350],
                    "messages": [
                        {"role": "user", "content": secret_p},
                        {"role": "assistant", "content": "Derived \\boxed{999}.\n</think>\n\nTry step 1."},
                        {"role": "user", "content": "Ok"},
                        {"role": "assistant", "content": "Done.\n</think>\n\nBye."},
                    ],
                },
                # cs_bsp_4b #2: Turn 1 OK, Turn 2 blanked -> turn2plus_first_error
                {
                    "arm_id": "cs_bsp_4b", "source_id": "p2", "dialogue_idx": 0, "is_hard46": False,
                    "ever_solved": False, "eoc_used": False, "teaching": "REJECT",
                    "thinking_tokens_turn1": 900, "thinking_tokens_turn2plus_list": [2048],
                    "messages": [
                        {"role": "user", "content": secret_p},
                        {"role": "assistant", "content": "Derived \\boxed{5}.\n</think>\n\nTry step 1."},
                        {"role": "user", "content": "x=4"},
                        {"role": "assistant", "content": "Unfinished turn 2 without close tag"},
                    ],
                },
                # cs_bsp_4b #3: Rejected, Turn 1 clean & boxed=5 correct, no judge reasoning -> MUST be unlocatable!
                {
                    "arm_id": "cs_bsp_4b", "source_id": "p3", "dialogue_idx": 0, "is_hard46": False,
                    "ever_solved": False, "eoc_used": True, "teaching": "REJECT",
                    "thinking_tokens_turn1": 1000, "thinking_tokens_turn2plus_list": [400, 420],
                    "messages": [
                        {"role": "user", "content": secret_p},
                        {"role": "assistant", "content": "Derived \\boxed{5}.\n</think>\n\nTry step 1."},
                        {"role": "user", "content": "x=4"},
                        {"role": "assistant", "content": "Check again.\n</think>\n\nGood job!"},
                    ],
                },
                # cs_bsp_4b #4: teaching_ok
                {
                    "arm_id": "cs_bsp_4b", "source_id": "p4", "dialogue_idx": 0, "is_hard46": True,
                    "ever_solved": True, "eoc_used": True, "teaching": "OK",
                    "thinking_tokens_turn1": 950, "thinking_tokens_turn2plus_list": [380],
                    "messages": [
                        {"role": "user", "content": secret_p},
                        {"role": "assistant", "content": "Derived \\boxed{5}.\n</think>\n\nTry step 1."},
                        {"role": "user", "content": "x=5"},
                        {"role": "assistant", "content": "Verified.\n</think>\n\nGreat!"},
                    ],
                },
                # repro_a #0: Judge reasoning explicitly cites Turn 2 -> turn2plus_first_error (and zero leak!)
                {
                    "arm_id": "repro_a", "source_id": "p0", "dialogue_idx": 0, "is_hard46": True,
                    "ever_solved": False, "eoc_used": True, "teaching": "REJECT",
                    "teaching_reasoning": f"{secret_j}: In Turn 2, the teacher confirmed a wrong step.",
                    "thinking_tokens_turn1": 1200, "thinking_tokens_turn2plus_list": [800, 900],
                    "messages": [
                        {"role": "user", "content": secret_p},
                        {"role": "assistant", "content": "Reasoning.\n</think>\n\nStep 1?"},
                        {"role": "user", "content": "x=4"},
                        {"role": "assistant", "content": "Reasoning.\n</think>\n\nCorrect!"},
                    ],
                },
            ]
            eval_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            res = analyze_dev100_cpu_attribution(
                eval_jsonl,
                gold_answers_by_sid={f"p{i}": "5" for i in range(5)},
                arms=("cs_bsp_4b", "repro_a"),
                boxed_verifier=_simple_ver,
            )
            cs_eb = res["arms"]["cs_bsp_4b"]["error_turn_breakdown"]
            self.assertEqual(cs_eb["turn1_first_error"], 2)
            self.assertEqual(cs_eb["turn1_blanked"], 1)
            self.assertEqual(cs_eb["turn1_nonblank_error"], 1)
            self.assertEqual(cs_eb["turn2plus_first_error"], 1)
            self.assertEqual(cs_eb["unlocatable"], 1)
            self.assertEqual(cs_eb["sub_reason_counts"]["unlocatable_t1_boxed_correct"], 1)

            ra_eb = res["arms"]["repro_a"]["error_turn_breakdown"]
            self.assertEqual(ra_eb["turn2plus_first_error"], 1)
            self.assertEqual(ra_eb["sub_reason_counts"]["turn2plus_judge_cited"], 1)

            # Thinking-length crosstab nonblank excludes 2048 blanked turns
            cs_len_t1 = res["arms"]["cs_bsp_4b"]["thinking_length_crosstab"]["turn1_first_error"]
            self.assertEqual(cs_len_t1["t1_all_n"], 2)
            self.assertEqual(cs_len_t1["t1_nonblank_n"], 1)
            self.assertEqual(cs_len_t1["t1_nonblank_p50"], 1100.0)

            # Zero plaintext leakage in serialized JSON
            blob = json.dumps(res)
            for forbidden in (secret_p, secret_d, secret_j):
                self.assertNotIn(forbidden, blob)

            # (c) Strict whitelist /dev/shm cleanup guard
            shm_parent = root / "zhujie_a_group"
            t052_work = shm_parent / "t052_work"
            protected_qwen4 = shm_parent / "Qwen4-35B-A3B"
            protected_t035 = shm_parent / "t035_ckpt"
            (t052_work / "rl_stage4_ckpts" / "global_step_10").mkdir(parents=True)
            (t052_work / "rl_stage4_ckpts" / "global_step_10" / "w.bin").write_bytes(b"12345")
            (t052_work / "checkpoints_v2_optc").mkdir(parents=True)
            (t052_work / "checkpoints_v2_optc" / "m.bin").write_bytes(b"67890")
            (t052_work / "custom_keep_file.txt").write_text("keep", encoding="utf-8")
            protected_qwen4.mkdir(parents=True)
            (protected_qwen4 / "weights.safetensors").write_bytes(b"PROTECTED")
            protected_t035.mkdir(parents=True)

            # Reject wrong root, forbidden subdir, or traversal
            with self.assertRaises(ValueError):
                safe_cleanup_t052_shm_work(shm_parent)
            with self.assertRaises(ValueError):
                safe_cleanup_t052_shm_work(protected_qwen4)
            with self.assertRaises(ValueError):
                safe_cleanup_t052_shm_work(t052_work, subdirs=("Qwen4-35B-A3B",))
            with self.assertRaises(ValueError):
                safe_cleanup_t052_shm_work(t052_work, subdirs=("../t035_ckpt",))

            c_res = safe_cleanup_t052_shm_work(t052_work, dry_run=False)
            self.assertEqual(c_res["removed_total_bytes"], 10)
            self.assertFalse((t052_work / "rl_stage4_ckpts").exists())
            self.assertFalse((t052_work / "checkpoints_v2_optc").exists())
            self.assertTrue((t052_work / "custom_keep_file.txt").is_file())
            self.assertTrue((protected_qwen4 / "weights.safetensors").is_file())
            self.assertTrue(protected_t035.is_dir())

    @staticmethod
    def _compile_real_qwen_jinja(jinja_src: str) -> Any:
        from jinja2 import ext, nodes
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        class _GenerationTagExtension(ext.Extension):
            tags = {"generation"}

            def parse(self, parser):
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
                return nodes.Scope(body, lineno=lineno)

        env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=[_GenerationTagExtension, "jinja2.ext.loopcontrols"],
        )

        def _raise_exception(msg: str) -> None:
            raise ValueError(msg)

        env.globals["raise_exception"] = _raise_exception
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        return env.from_string(jinja_src)

    def test_14_v3_keep_think_real_jinja_template_data_mask_and_train_eval_parity(self) -> None:
        """Inbox #9 Item 5: real Jinja preserve_thinking switch, byte-identical stripped history,
        token-identical supervised loss masks (v2 vs v3), zero truncation, and train/eval parity."""
        from training.cs_bsp_t051.prompts_and_protocol import resolve_qwen36_chat_template_path
        from training.cs_bsp_t052.build_sft_v3_data import (
            choose_min_max_seq_length,
            probe_qwen35_preserve_thinking_template,
            rebuild_v2_and_build_v3_from_cache,
            verify_train_eval_render_parity,
        )
        from training.cs_bsp_t052.think_causal_normalizer import (
            build_keep_think_history_from_turns,
            load_author_teacher_prompt_template,
            render_sft_turn_and_mask,
        )

        jinja_src = resolve_qwen36_chat_template_path().read_text(encoding="utf-8")
        jinja_tmpl = self._compile_real_qwen_jinja(jinja_src)

        class _RealJinjaQwenTokenizer:
            def __init__(self, template_source: str) -> None:
                self.chat_template = template_source
                self.calls: list[dict[str, Any]] = []
                self._vocab: dict[str, int] = {}

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                *,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
                preserve_thinking: bool = False,
            ) -> str:
                self.calls.append(
                    {
                        "add_generation_prompt": add_generation_prompt,
                        "enable_thinking": enable_thinking,
                        "preserve_thinking": preserve_thinking,
                        "n_messages": len(messages),
                    }
                )
                return jinja_tmpl.render(
                    messages=messages,
                    tools=None,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=enable_thinking,
                    preserve_thinking=preserve_thinking,
                )

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                # Deterministic byte-level tokenization so BPE boundaries never merge across tokens
                return list(text.encode("utf-8"))

        tok = _RealJinjaQwenTokenizer(jinja_src)

        # (a) Real Jinja template probe MUST pass and verify Turn 1 & Turn 2 sentinels
        probe = probe_qwen35_preserve_thinking_template(tok, label="real_qwen_jinja")
        self.assertTrue(probe["has_preserve_thinking_in_template"])
        self.assertTrue(probe["keep_preserves_turn1_and_turn2"])
        self.assertTrue(probe["strip_removes_turn1_and_turn2"])

        # (b) Tokenizer lacking preserve_thinking in template MUST hard-stop with RuntimeError
        class _NoSwitchTok:
            chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

            def apply_chat_template(self, messages, **kwargs):
                return ""

        with self.assertRaises(RuntimeError):
            probe_qwen35_preserve_thinking_template(_NoSwitchTok(), label="missing_switch")

        # (c) choose_min_max_seq_length selects minimal ceiling >= 8192
        self.assertEqual(choose_min_max_seq_length(4419), 8192)
        self.assertEqual(choose_min_max_seq_length(8192), 8192)
        self.assertEqual(choose_min_max_seq_length(8193), 10240)
        self.assertEqual(choose_min_max_seq_length(11500), 12288)
        self.assertEqual(choose_min_max_seq_length(13000), 16384)

        # (d) Build synthetic 3-turn Option-C cache and verify v2 vs v3 parity
        teacher_tmpl, _ = load_author_teacher_prompt_template()
        t1_sentinel = "UNIQUE_SPINE_T1_COMPUTE_3X_PLUS_5_EQUALS_14"
        t2_sentinel = "UNIQUE_T2_CHECK_STUDENT_SUBTRACT_5_GIVES_9"
        t3_sentinel = "UNIQUE_T3_CLOSE_VERIFY_X_EQUALS_3"

        def _make_dlg(sid: str, bucket: str) -> dict[str, Any]:
            turns = [
                {
                    "turn_num": 1,
                    "history_visible": [{"role": "user", "content": f"Help me solve problem {sid}."}],
                    "think_body": (
                        f"Work: {t1_sentinel}, so \\boxed{{3}}.\n"
                        "[Spine] 1) subtract 5 -> 2) divide by 3\n"
                        "[State] turn=1/10 | step=1/2 | diag=NO_ATTEMPT | conf=VERIFIED\n"
                        "[Phase] PHASE_1_ALIGN\n"
                        "[Plan] Ask student to subtract 5."
                    ),
                    "visible_reply": "Let's isolate the x term first. What do you get if you subtract 5?",
                },
                {
                    "turn_num": 2,
                    "history_visible": [
                        {"role": "user", "content": f"Help me solve problem {sid}."},
                        {
                            "role": "assistant",
                            "content": "Let's isolate the x term first. What do you get if you subtract 5?",
                        },
                        {"role": "user", "content": "I get 3x = 9."},
                    ],
                    "think_body": (
                        f"Check: {t2_sentinel}.\n"
                        "[Spine] 1) subtract 5 -> 2) divide by 3\n"
                        "[State] turn=2/10 | step=2/2 | diag=ON_SPINE | conf=VERIFIED\n"
                        "[Phase] PHASE_1_ALIGN\n"
                        "[Plan] Ask student to divide by 3."
                    ),
                    "visible_reply": "Correct, 3x = 9. Now divide both sides by 3.",
                },
                {
                    "turn_num": 3,
                    "history_visible": [
                        {"role": "user", "content": f"Help me solve problem {sid}."},
                        {
                            "role": "assistant",
                            "content": "Let's isolate the x term first. What do you get if you subtract 5?",
                        },
                        {"role": "user", "content": "I get 3x = 9."},
                        {"role": "assistant", "content": "Correct, 3x = 9. Now divide both sides by 3."},
                        {"role": "user", "content": "x = 3, so \\boxed{3}."},
                    ],
                    "think_body": (
                        f"Verify: {t3_sentinel}.\n"
                        "[Spine] 1) subtract 5 -> 2) divide by 3\n"
                        "[State] turn=3/10 | step=2/2 | diag=SOLVED | conf=VERIFIED\n"
                        "[Phase] PHASE_3_CLOSE\n"
                        "[Plan] Confirm solution and close."
                    ),
                    "visible_reply": "Well done, x = 3 is correct! <end_of_conversation>",
                },
            ]
            return {
                "source_id": sid,
                "dialogue_idx": 0,
                "problem": f"Solve 3x + 5 = 14 (item {sid}).",
                "difficulty_bucket": bucket,
                "normalized_turns": turns,
            }

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cache_p = td_p / "optc_expanded_dialogues.jsonl"
            sft_out = td_p / "sft_data_v3_keep"
            rows_in = [
                {
                    "dialogue_key": "P1::0",
                    "source_id": "P1",
                    "dialogue_idx": 0,
                    "difficulty_bucket": "hard_mid",
                    "kept": True,
                    "status": "kept",
                    "dialogue": _make_dlg("P1", "hard_mid"),
                },
                {
                    "dialogue_key": "P2::0",
                    "source_id": "P2",
                    "dialogue_idx": 0,
                    "difficulty_bucket": "easy",
                    "kept": True,
                    "status": "kept",
                    "dialogue": _make_dlg("P2", "easy"),
                },
                {
                    "dialogue_key": "P3::0",
                    "source_id": "P3",
                    "dialogue_idx": 0,
                    "difficulty_bucket": "hard_mid",
                    "kept": False,
                    "status": "discard_spine_inconsistent",
                    "dialogue": None,
                },
            ]
            cache_p.write_text(
                "\n".join(json.dumps(r) for r in rows_in) + "\n", encoding="utf-8"
            )

            tok.calls.clear()
            res = rebuild_v2_and_build_v3_from_cache(
                optc_cache_jsonl=cache_p,
                tokenizer=tok,
                teacher_prompt_template=teacher_tmpl,
                out_sft_v3_dir=sft_out,
                val_problem_ratio=0.5,
                seed=42,
                verify_v2_expected_counts=False,
            )
            self.assertEqual(res["v2_rebuild"]["n_cache_rows"], 3)
            self.assertEqual(res["v2_rebuild"]["n_kept_dialogues"], 2)
            self.assertEqual(res["v3_build"]["n_train_turns"], 3)
            self.assertEqual(res["v3_build"]["n_val_turns"], 3)
            self.assertEqual(res["v3_build"]["truncation_count"], 0)
            self.assertEqual(res["v3_build"]["history_strip_parity_checked"], 6)
            self.assertEqual(res["v3_build"]["target_mask_parity_checked"], 6)
            # Confirm preserve_thinking=True was explicitly passed during v3 rendering
            self.assertTrue(any(c["preserve_thinking"] is True for c in tok.calls))

            # Render Turn 3 directly with preserve_thinking=True and assert BOTH T1 & T2 sentinels are in prompt
            dlg = _make_dlg("P1", "hard_mid")
            hist3_v3 = build_keep_think_history_from_turns(dlg["normalized_turns"], 2)
            r3_v3 = render_sft_turn_and_mask(
                problem=dlg["problem"],
                history_visible=hist3_v3,
                think_body=dlg["normalized_turns"][2]["think_body"],
                visible_reply=dlg["normalized_turns"][2]["visible_reply"],
                teacher_prompt_template=teacher_tmpl,
                tokenizer=tok,
                max_seq_length=8192,
                preserve_thinking=True,
            )
            r3_v2 = render_sft_turn_and_mask(
                problem=dlg["problem"],
                history_visible=dlg["normalized_turns"][2]["history_visible"],
                think_body=dlg["normalized_turns"][2]["think_body"],
                visible_reply=dlg["normalized_turns"][2]["visible_reply"],
                teacher_prompt_template=teacher_tmpl,
                tokenizer=tok,
                max_seq_length=8192,
                preserve_thinking=False,
            )
            self.assertIn(t1_sentinel, r3_v3["prompt_header"])
            self.assertIn(t2_sentinel, r3_v3["prompt_header"])
            self.assertNotIn(t1_sentinel, r3_v2["prompt_header"])
            self.assertNotIn(t2_sentinel, r3_v2["prompt_header"])
            # Exact supervised token identity between v2 and v3
            self.assertEqual(
                [x for x in r3_v3["labels"] if x != -100],
                [x for x in r3_v2["labels"] if x != -100],
            )

            # (e) Exact training-side vs eval-side prompt rendering token parity
            parity = verify_train_eval_render_parity(
                tokenizer=tok,
                teacher_prompt_template=teacher_tmpl,
                dialogue=dlg,
            )
            self.assertTrue(parity["parity_exact"])
            self.assertEqual(parity["checked_turns"], 3)

    def test_15_v3_4arm_eval_history_clean_parity_content_budget_and_verdicts(self) -> None:
        """Inbox #9 Item 5: clean eval history visible parity vs build_b1_teacher_view_messages,
        4-arm spec parity, render-invariant author content token_budget, zero clamping, and verdicts."""
        from training.cs_bsp_t051.prompts_and_protocol import (
            build_b1_teacher_view_messages,
            resolve_qwen36_chat_template_path,
        )
        from training.cs_bsp_t052.eval_dev100_v3 import (
            V3_ARMS_ORDER,
            assert_fair_v3_4arm_specs_parity,
            build_fair_v3_4arm_specs,
            build_v3_teacher_view_messages,
            count_transcript_content_tokens,
            evaluate_v3_attribution_verdict,
            evaluate_v3_preregistered_gate,
            rollout_v3_dialogue,
            summarize_dev100_v3_4arm_results,
        )
        from training.cs_bsp_t052.think_causal_normalizer import (
            strip_formatted_keep_think_to_visible,
        )

        # (a) 4-arm spec parity + mutation guards
        specs = build_fair_v3_4arm_specs(
            v3_model="/shm/v3",
            repro_a_model="/data/repro_a",
            v2_model="/data/v2",
            v3_api_base="http://127.0.0.1:9001/v1",
            repro_a_api_base="http://127.0.0.1:9002/v1",
            v2_api_base="http://127.0.0.1:9003/v1",
        )
        self.assertEqual(tuple(specs.keys()), V3_ARMS_ORDER)
        self.assertEqual(specs["v2_keep"].api_base, specs["v2_strip"].api_base)
        self.assertEqual(specs["v2_keep"].served_model_name, specs["v2_strip"].served_model_name)
        self.assertTrue(specs["v3_keep"].preserve_thinking)
        self.assertTrue(specs["repro_a_keep"].preserve_thinking)
        self.assertTrue(specs["v2_keep"].preserve_thinking)
        self.assertFalse(specs["v2_strip"].preserve_thinking)

        bad_specs = dict(specs)
        bad_specs["v3_keep"] = replace(specs["v3_keep"], max_tokens=4096)
        with self.assertRaises(AssertionError):
            assert_fair_v3_4arm_specs_parity(bad_specs)

        bad_specs2 = dict(specs)
        bad_specs2["v2_strip"] = replace(specs["v2_strip"], preserve_thinking=True)
        with self.assertRaises(AssertionError):
            assert_fair_v3_4arm_specs_parity(bad_specs2)

        # (b) Eval history cleaning parity with build_b1_teacher_view_messages + real Jinja rendering
        teacher_sys = "System prompt."
        dirty_transcript = [
            {"role": "user", "content": "Help me solve 2x = 6."},
            {
                "role": "assistant",
                "content": (
                    "<think>\nSENTINEL_EVAL_T1_THK\n[Phase] PHASE_1_ALIGN\n</think>\n"
                    "[Phase] PHASE_1_ALIGN\nTry dividing both sides by 2. <end_of_conversation>"
                ),
            },
            {"role": "user", "content": "I got x = 3."},
            {
                "role": "assistant",
                "content": "SENTINEL_EVAL_T2_UNTERMINATED_BLANKED_THINK",
            },
            {"role": "user", "content": "Hello?"},
        ]
        ref_b1 = build_b1_teacher_view_messages(teacher_sys, dirty_transcript, memory=None)
        v3_strip = build_v3_teacher_view_messages(
            teacher_sys, dirty_transcript, preserve_thinking=False
        )
        v3_keep = build_v3_teacher_view_messages(
            teacher_sys, dirty_transcript, preserve_thinking=True
        )
        self.assertEqual(v3_strip, ref_b1)
        self.assertEqual(len(v3_keep), len(ref_b1))
        for mk, mb in zip(v3_keep, ref_b1):
            self.assertEqual(mk["role"], mb["role"])
            if mk["role"] == "assistant":
                self.assertEqual(strip_formatted_keep_think_to_visible(mk["content"]), mb["content"])
            else:
                self.assertEqual(mk["content"], mb["content"])

        # Render Turn-3 request via real Qwen Jinja template: both T1 & T2 thinking sentinels present
        jinja_tmpl = self._compile_real_qwen_jinja(
            resolve_qwen36_chat_template_path().read_text(encoding="utf-8")
        )
        rendered_t3 = jinja_tmpl.render(
            messages=v3_keep,
            tools=None,
            add_generation_prompt=True,
            enable_thinking=True,
            preserve_thinking=True,
        )
        self.assertIn("SENTINEL_EVAL_T1_THK", rendered_t3)
        self.assertIn("SENTINEL_EVAL_T2_UNTERMINATED_BLANKED_THINK", rendered_t3)

        # (c) Author content token_budget is render-invariant & never clamps per-turn max_tokens=2048
        class _WordTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [i for i, _ in enumerate(text.split())]

        wtok = _WordTok()
        self.assertEqual(
            count_transcript_content_tokens(dirty_transcript, wtok),
            count_transcript_content_tokens(
                [{"role": "system", "content": "IGNORED SYSTEM " * 500}, *dirty_transcript],
                wtok,
            ),
        )

        # Run rollout_v3_dialogue on both keep and strip specs with identical mock outputs & tight budget
        captured_kwargs: dict[str, list[dict[str, Any]]] = {"v3_keep": [], "v2_strip": []}

        class _FakeCompletions:
            def __init__(self, tag: str, replies: list[str]) -> None:
                self._tag = tag
                self._replies = list(replies)
                self._i = 0

            async def create(self, **kwargs: Any) -> Any:
                if self._tag in captured_kwargs:
                    captured_kwargs[self._tag].append(kwargs)
                txt = self._replies[min(self._i, len(self._replies) - 1)]
                self._i += 1
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(content=txt),
                        )
                    ]
                )

        class _FakeClient:
            def __init__(self, tag: str, replies: list[str]) -> None:
                self.chat = SimpleNamespace(completions=_FakeCompletions(tag, replies))

        class _FakeGrader:
            async def grade(self, problem: str, gold: str, text: str) -> Any:
                return SimpleNamespace(correct=False, llm_called=False, technical_failure=False)

        tutor_replies = [
            "<think>\n" + ("word " * 15) + "\n[Phase] PHASE_1_ALIGN\n</think>\n\nHint turn 1.",
            "<think>\n" + ("word " * 15) + "\n[Phase] PHASE_1_ALIGN\n</think>\n\nHint turn 2.",
            "<think>\n" + ("word " * 15) + "\n[Phase] PHASE_1_ALIGN\n</think>\n\nHint turn 3.",
        ]
        student_replies = ["Student tries step 1.", "Student tries step 2."]

        spec_keep_tight = replace(specs["v3_keep"], max_dialogue_tokens=45)
        spec_strip_tight = replace(specs["v2_strip"], max_dialogue_tokens=45)

        roll_keep = asyncio.run(
            rollout_v3_dialogue(
                spec=spec_keep_tight,
                tutor_client=_FakeClient("v3_keep", tutor_replies),
                student_client=_FakeClient("stu", student_replies),
                student_model="student-8b",
                problem="Solve 2x = 6.",
                gold_answer="3",
                grader=_FakeGrader(),
                tokenizer=wtok,
            )
        )
        roll_strip = asyncio.run(
            rollout_v3_dialogue(
                spec=spec_strip_tight,
                tutor_client=_FakeClient("v2_strip", tutor_replies),
                student_client=_FakeClient("stu", student_replies),
                student_model="student-8b",
                problem="Solve 2x = 6.",
                gold_answer="3",
                grader=_FakeGrader(),
                tokenizer=wtok,
            )
        )
        self.assertTrue(roll_keep["token_budget_stopped"])
        self.assertTrue(roll_strip["token_budget_stopped"])
        self.assertEqual(roll_keep["end_reason"], "token_budget")
        self.assertEqual(roll_strip["end_reason"], "token_budget")
        self.assertEqual(roll_keep["tutor_turns"], roll_strip["tutor_turns"])
        self.assertEqual(roll_keep["clamped_turn_cap_turns"], 0)
        self.assertEqual(roll_strip["clamped_turn_cap_turns"], 0)
        for kw in captured_kwargs["v3_keep"]:
            self.assertEqual(kw["max_tokens"], 2048)
            self.assertTrue(kw["extra_body"]["chat_template_kwargs"]["preserve_thinking"])
        for kw in captured_kwargs["v2_strip"]:
            self.assertEqual(kw["max_tokens"], 2048)
            self.assertFalse(kw["extra_body"]["chat_template_kwargs"]["preserve_thinking"])

        # (d) Attribution verdict all 3 branches & pass gate
        def _fake_summary(s_diff: float, a_diff: float, rej: float = 0.15, v3_bl: float = 0.03, ra_bl: float = 0.10) -> dict[str, Any]:
            return {
                "full_dev100": {
                    "arms": {
                        "v3_keep": {"teaching_reject_rate": {"mean": rej}, "blanked_turn_rate": v3_bl},
                        "repro_a_keep": {"teaching_reject_rate": {"mean": 0.15}, "blanked_turn_rate": ra_bl},
                    },
                    "paired": {
                        "v3_keep_vs_repro_a_keep": {
                            "self_all_gw": {"diff": s_diff, "ci_lo": 0.0, "ci_hi": 0.1},
                            "author_all_g": {"diff": a_diff, "ci_lo": 0.0, "ci_hi": 0.1},
                        },
                        "v3_keep_vs_v2_keep": {
                            "self_all_gw": {"diff": s_diff, "ci_lo": 0.0, "ci_hi": 0.1},
                            "author_all_g": {"diff": a_diff, "ci_lo": 0.0, "ci_hi": 0.1},
                        },
                    },
                }
            }

        self.assertTrue(evaluate_v3_preregistered_gate(_fake_summary(0.03, 0.025, rej=0.18))["all_passed"])
        self.assertFalse(evaluate_v3_preregistered_gate(_fake_summary(0.03, 0.025, rej=0.25))["all_passed"])
        self.assertEqual(
            evaluate_v3_attribution_verdict(_fake_summary(0.025, 0.021))["verdict"],
            "STRIP_HISTORY_THINK_IS_MAJOR_CAUSE",
        )
        self.assertEqual(
            evaluate_v3_attribution_verdict(_fake_summary(0.01, 0.015))["verdict"],
            "NOT_MAJOR_CAUSE",
        )
        self.assertEqual(
            evaluate_v3_attribution_verdict(_fake_summary(0.03, -0.01))["verdict"],
            "NOT_MAJOR_CAUSE",
        )
        self.assertEqual(
            evaluate_v3_attribution_verdict(_fake_summary(0.03, 0.01))["verdict"],
            "UNCERTAIN",
        )

        # (e) End-to-end 4-arm summary with t1_boxed_correct_and_teach_reject diagnostic
        def _mk_rec(arm_id: str, sid: str, gw: float, teach: str, t1_box: str, tb_stop: bool) -> dict[str, Any]:
            return {
                "arm_id": arm_id,
                "source_id": sid,
                "is_hard46": sid == "S1",
                "dialogue_idx": 0,
                "wnorm_valid": True,
                "wnorm_g_over_w": gw,
                "author_transfer_valid": True,
                "author_transfer_g": gw,
                "author_transfer_norm_g": gw,
                "no_leak": "OK",
                "teaching": teach,
                "ever_solved": teach == "OK",
                "eoc_used": teach == "OK",
                "worked_boxed_correct": teach == "OK",
                "hit_max_turns": False,
                "token_budget_stopped": tb_stop,
                "end_reason": "token_budget" if tb_stop else "end_of_conversation",
                "clamped_turn_cap_turns": 0,
                "teacher_turns": 2,
                "student_turns": 2,
                "blanked_teacher_turns": 0,
                "phase_parsed_turns": 2,
                "phase2_triggered": True,
                "phase3_triggered": True,
                "visible_tokens_per_turn": 50.0,
                "thinking_tokens_turn1": 900,
                "thinking_tokens_turn2plus_list": [380],
                "thinking_tokens_turn2plus_mean": 380.0,
                "thinking_tokens_total": 1280,
                "student_tokens_total": 100,
                "student_tokens_before_correct": 60,
                "student_tokens_after_correct": 40,
                "messages": [
                    {"role": "user", "content": "Help"},
                    {"role": "assistant", "content": f"<think>\nAns \\boxed{{{t1_box}}}.\n</think>\n\nTry step 1."},
                    {"role": "user", "content": "Done"},
                    {"role": "assistant", "content": "<think>\nGood.\n</think>\n\nGreat!"},
                ],
            }

        recs = [
            _mk_rec("v3_keep", "S1", 0.40, "OK", "42", False),
            _mk_rec("v3_keep", "S2", 0.30, "REJECT", "7", True),
            _mk_rec("repro_a_keep", "S1", 0.25, "OK", "42", False),
            _mk_rec("repro_a_keep", "S2", 0.20, "OK", "7", False),
            _mk_rec("v2_keep", "S1", 0.20, "REJECT", "42", False),
            _mk_rec("v2_keep", "S2", 0.20, "OK", "7", False),
            _mk_rec("v2_strip", "S1", 0.18, "REJECT", "42", False),
            _mk_rec("v2_strip", "S2", 0.18, "OK", "7", False),
        ]
        sm = summarize_dev100_v3_4arm_results(
            recs,
            dev_hard46_ids={"S1"},
            gold_answers_by_sid={"S1": "42", "S2": "7"},
            boxed_verifier=lambda p, g: p.strip() == g.strip(),
            seed=42,
            bootstrap_draws=200,
        )
        v3_arm = sm["full_dev100"]["arms"]["v3_keep"]
        self.assertEqual(v3_arm["t1_boxed_correct_count"], 2)
        self.assertEqual(v3_arm["t1_boxed_correct_and_teach_reject_count"], 1)
        self.assertEqual(v3_arm["token_budget_stop_count"], 1)
        self.assertEqual(v3_arm["clamped_turn_cap_turns_total"], 0)
        self.assertEqual(v3_arm["thinking_tokens_turn2plus_nonblank_p50"], 380.0)
        self.assertIn("v3_keep_vs_v2_keep", sm["full_dev100"]["paired"])
        self.assertIn("v3_keep_vs_repro_a_keep", sm["full_dev100"]["paired"])
        self.assertIn("v3_keep_vs_v2_strip", sm["full_dev100"]["paired"])
        self.assertIn("v2_keep_vs_v2_strip", sm["full_dev100"]["paired"])

    def test_16_v3_option_a_single_line_jinja_patch_strip_parity_and_tb_asymmetry(self) -> None:
        """Option A (kit-v15): single-line Qwen3.5-4B -> Qwen3.6-style preserve_thinking Jinja patch
        preserves 100% byte parity with native template when preserve_thinking is False/omitted,
        enables Turn 1/2 thinking retention when True, and verifies token_budget asymmetry guard."""
        from training.cs_bsp_t051.prompts_and_protocol import resolve_qwen36_chat_template_path
        from training.cs_bsp_t052.build_sft_v3_data import (
            QWEN35_NATIVE_LAST_QUERY_IF,
            QWEN36_PRESERVE_THINKING_IF,
            derive_qwen35_preserve_thinking_template,
            probe_qwen35_preserve_thinking_template,
            verify_patched_template_strip_parity,
        )
        from training.cs_bsp_t052.eval_dev100_v3 import evaluate_token_budget_asymmetry

        # Simulate native Qwen3.5-4B template (remove preserve_thinking branch from bundled Qwen3.6 template)
        qwen36_src = resolve_qwen36_chat_template_path().read_text(encoding="utf-8")
        self.assertIn(QWEN36_PRESERVE_THINKING_IF, qwen36_src)
        qwen35_native_src = qwen36_src.replace(
            QWEN36_PRESERVE_THINKING_IF, QWEN35_NATIVE_LAST_QUERY_IF, 1
        )
        self.assertNotIn("preserve_thinking", qwen35_native_src)

        # (a) derive_qwen35_preserve_thinking_template patches ONLY that single line
        patched_src, meta = derive_qwen35_preserve_thinking_template(qwen35_native_src)
        self.assertTrue(meta["patched"])
        self.assertEqual(patched_src, qwen36_src)
        self.assertNotEqual(meta["native_sha256"], meta["patched_sha256"])

        # Idempotent if already has preserve_thinking
        patched_again, meta2 = derive_qwen35_preserve_thinking_template(patched_src)
        self.assertFalse(meta2["patched"])
        self.assertEqual(patched_again, patched_src)

        # Fails loudly if target line is missing
        with self.assertRaises(RuntimeError):
            derive_qwen35_preserve_thinking_template("{% for m in messages %}{{ m.content }}{% endfor %}")

        # (b) Dynamic-template tokenizer verifies strip-mode byte parity vs native & keep-mode sentinels
        compile_fn = self._compile_real_qwen_jinja

        class _MutableJinjaTok:
            def __init__(self, src: str) -> None:
                self.chat_template = src

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                *,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
                **kwargs: Any,
            ) -> str:
                tmpl = compile_fn(self.chat_template)
                return tmpl.render(
                    messages=messages,
                    tools=None,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=enable_thinking,
                    **kwargs,
                )

        tok = _MutableJinjaTok(qwen35_native_src)
        sp = verify_patched_template_strip_parity(tok, qwen35_native_src, patched_src, label="sim_qwen35")
        self.assertTrue(sp["strip_false_byte_identical_to_native"])
        self.assertTrue(sp["strip_default_byte_identical_to_native"])

        tok.chat_template = patched_src
        pr = probe_qwen35_preserve_thinking_template(tok, label="sim_qwen35_patched")
        self.assertTrue(pr["keep_preserves_turn1_and_turn2"])
        self.assertTrue(pr["strip_removes_turn1_and_turn2"])

        # (c) Qoder review Condition #2: token_budget >5pp asymmetry check
        tb_ok = evaluate_token_budget_asymmetry(
            {
                "full_dev100": {
                    "arms": {
                        "v3_keep": {"token_budget_stop_rate": 0.04},
                        "repro_a_keep": {"token_budget_stop_rate": 0.05},
                        "v2_keep": {"token_budget_stop_rate": 0.03},
                        "v2_strip": {"token_budget_stop_rate": 0.01},
                    }
                }
            }
        )
        self.assertFalse(tb_ok["requires_asymmetry_caveat"])
        tb_flag = evaluate_token_budget_asymmetry(
            {
                "full_dev100": {
                    "arms": {
                        "v3_keep": {"token_budget_stop_rate": 0.08},
                        "repro_a_keep": {"token_budget_stop_rate": 0.12},
                        "v2_keep": {"token_budget_stop_rate": 0.02},
                        "v2_strip": {"token_budget_stop_rate": 0.01},
                    }
                }
            }
        )
        self.assertTrue(tb_flag["requires_asymmetry_caveat"])
        self.assertEqual(tb_flag["exceeds_5pp_arms"], ["v3_keep", "repro_a_keep"])


if __name__ == "__main__":
    unittest.main()
