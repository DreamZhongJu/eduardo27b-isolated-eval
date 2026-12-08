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


if __name__ == "__main__":
    unittest.main()
