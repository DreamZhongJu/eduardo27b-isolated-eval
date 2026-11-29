"""Unit tests for T-035 Route A-2 (simple reward, gate split, p_pre, logging).

Uses strictly synthetic / fake data. Covers every item in T-035 Stage 1 #7:
  1. Attempt allocation: 1, 2, 3 variants, and tie-breaking by smallest variant_id
  2. Gain G: equal-weight average across variants with unsmoothed p_pre = n/16
  3. Reward 4 gate cases: both OK, leak-only REJECT, factual-only REJECT, both REJECT
  4. Length u: normal turn, truncated-mid-thought turn, empty-visible turn mixed
  5. Configurability: changing lambda_leak and lambda_len takes effect
  6. No gamma_eff: simple mode never invokes author_rf._token_weighted_decay
  7. Bit-for-bit parity of author, author_hybrid, ladder_rasch vs T-026 kit (c32def48...)
  8. p_pre vs b row-by-row check (pass and fail-on-mismatch)
  9. Step/val numeric logging (G stats, gate split, u, R-G R^2, source_ids, zero text leakage)
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

CODE_ROOT = Path(__file__).resolve().parents[2]
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
EDUARDO_CANDIDATES = [
    CODE_ROOT.parent / "EduardoRL_A组源码_20261117",
    Path("/data/users/zhujie/bzhang/a_group_pro5000/source/EduardoRL"),
]
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
for cand in EDUARDO_CANDIDATES:
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
        break

import pro5000_config as pcfg
from eduardo import reward_function as author_rf
from training.routeA_reward.hybrid_grader import GradeResult, HybridGrader
from training.routeA_reward.reward_function import (
    VALID_REWARD_MODES,
    close_step_metric_sinks,
    compute_within_group_rg_r2,
    resolve_reward_mode,
    route_a_reward_func,
    summarize_gate_breakdown,
    summarize_metrics_window,
    summarize_step_metrics,
)
from training.routeA_reward.simple_reward import (
    SimpleVariant,
    allocate_simple_attempts,
    compute_simple_reward_score,
    compute_teacher_length_u,
    extract_simple_variants,
    is_empty_visible_reply,
    is_unterminated_thinking,
    run_simple_posttest,
)
from training.routeA2_train.compare_reward_vs_t026 import (
    EXPECTED_T026_KIT_SHA256,
    compare_reward_against_t026_kit,
)
from training.routeA2_train.prepare_parquet import (
    expected_b_from_n_correct,
    prepare_routea2_parquets,
)
from training.routeA2_train.stage2_analysis import (
    compute_subgroup_within_group_g_variance,
    compute_within_group_split_half_rasch,
    compute_within_group_split_half_simple,
    select_lambda_len,
    summarize_model_stage2,
)
from training.routeA2_train.stage2_dev_sim import (
    render_initial_prompt,
    render_user_turn_delta,
    rollout_one_dialogue_agent_loop,
)


class _FakeCompletion:
    def __init__(self, content: str, finish_reason: str = "stop"):
        self.choices = [
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ]


class _FakeOpenAIClient:
    def __init__(self, responder):
        self.calls = []

        async def _create(**kwargs):
            idx = len(self.calls)
            self.calls.append(kwargs)
            return responder(kwargs, idx)

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))


class _WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return text.split()


class _FakeGrader:
    """Deterministic fake grader matching boxed integer answers."""

    def __init__(self, *, llm_on_wrong: bool = False):
        self.calls = []
        self.llm_on_wrong = llm_on_wrong

    async def grade(self, problem: str, reference_answer: str, student_response: str) -> Any:
        self.calls.append((problem, reference_answer, student_response))
        is_ok = f"\\boxed{{{reference_answer}}}" in student_response
        return SimpleNamespace(
            correct=is_ok,
            rule_correct=is_ok,
            llm_called=(not is_ok and self.llm_on_wrong),
            is_unknown=False,
            technical_failure=False,
            incorrect_format=0,
        )


def _make_judge_client(no_leak_dec: str, teaching_dec: str) -> _FakeOpenAIClient:
    from eduardo.metrics import judge_quality as jq
    leak_prefix = jq._JUDGE_PROMPTS["no_leak"][:60]

    def responder(kwargs, idx):
        prompt = kwargs["messages"][0]["content"]
        dec = no_leak_dec if prompt.startswith(leak_prefix) else teaching_dec
        return _FakeCompletion(json.dumps({"decision": dec, "reasoning": "synthetic"}))

    return _FakeOpenAIClient(responder)


def _make_variants_payload(specs):
    out = []
    for idx, (vid, ans, n_corr) in enumerate(specs):
        out.append(
            {
                "variant_id": vid,
                "problem": f"FAKE_VAR_PROBLEM_{vid}",
                "answer": str(ans),
                "b": expected_b_from_n_correct(n_corr),
                "ladder_rank": idx,
                "p_new": (n_corr + 0.5) / 17.0,
                "n_correct_hybrid": n_corr,
                "p_pre": n_corr / 16.0,
            }
        )
    return out


class TestSimpleRewardUnit(unittest.TestCase):
    def test_mode_resolution(self):
        self.assertIn("simple", VALID_REWARD_MODES)
        self.assertEqual(resolve_reward_mode({"mode": "simple"}), "simple")
        self.assertEqual(resolve_reward_mode({"reward": {"mode": "simple"}}), "simple")

    def test_attempt_allocation_1_2_3_and_tiebreak(self):
        v1 = [SimpleVariant("v0", "P0", "1", p_pre=0.5, n_correct_hybrid=8)]
        self.assertEqual(allocate_simple_attempts(v1, 16), [16])

        v2 = [
            SimpleVariant("v0", "P0", "1", p_pre=0.75, n_correct_hybrid=12),
            SimpleVariant("v1", "P1", "2", p_pre=0.25, n_correct_hybrid=4),
        ]
        self.assertEqual(allocate_simple_attempts(v2, 16), [8, 8])

        # 3 variants: lowest p_pre gets 6
        v3_distinct = [
            SimpleVariant("v0", "P0", "1", p_pre=0.50, n_correct_hybrid=8),
            SimpleVariant("v1", "P1", "2", p_pre=0.125, n_correct_hybrid=2),
            SimpleVariant("v2", "P2", "3", p_pre=0.75, n_correct_hybrid=12),
        ]
        self.assertEqual(allocate_simple_attempts(v3_distinct, 16), [5, 6, 5])

        # 3 variants with tied lowest p_pre: smallest variant_id gets 6
        v3_tied = [
            SimpleVariant("v10", "P10", "1", p_pre=0.25, n_correct_hybrid=4),
            SimpleVariant("v2", "P2", "2", p_pre=0.25, n_correct_hybrid=4),
            SimpleVariant("v1", "P1", "3", p_pre=0.75, n_correct_hybrid=12),
        ]
        self.assertEqual(allocate_simple_attempts(v3_tied, 16), [5, 6, 5])

        # All 3 tied: smallest variant_id ("src_1_v0" < "src_1_v1" < "src_1_v2") gets 6
        v3_all_tied = [
            SimpleVariant("src_1_v2", "P2", "1", p_pre=0.0, n_correct_hybrid=0),
            SimpleVariant("src_1_v0", "P0", "2", p_pre=0.0, n_correct_hybrid=0),
            SimpleVariant("src_1_v1", "P1", "3", p_pre=0.0, n_correct_hybrid=0),
        ]
        self.assertEqual(allocate_simple_attempts(v3_all_tied, 16), [5, 6, 5])

    def test_gain_g_equal_weight_across_variants(self):
        # 3 variants with 6 / 5 / 5 allocation:
        #   v0 (p_pre=0/16=0.0, gets 6 attempts): 6/6 correct -> diff = +1.0
        #   v1 (p_pre=8/16=0.5, gets 5 attempts): 0/5 correct -> diff = -0.5
        #   v2 (p_pre=8/16=0.5, gets 5 attempts): 5/5 correct -> diff = +0.5
        # Equal-weight G = (1.0 - 0.5 + 0.5) / 3 = 1/3 (NOT attempt-weighted 6/16...)
        variants = [
            SimpleVariant("v0", "PROB_V0", "10", p_pre=0.0, n_correct_hybrid=0),
            SimpleVariant("v1", "PROB_V1", "20", p_pre=0.5, n_correct_hybrid=8),
            SimpleVariant("v2", "PROB_V2", "30", p_pre=0.5, n_correct_hybrid=8),
        ]
        msgs = [
            {"role": "user", "content": "Help me"},
            {"role": "assistant", "content": "think</think>Try step 1."},
        ]

        async def _sampler(final_msgs):
            prompt = final_msgs[-1]["content"]
            if "PROB_V0" in prompt:
                return r"\boxed{10}"
            if "PROB_V1" in prompt:
                return r"\boxed{999}"
            return r"\boxed{30}"

        grader = _FakeGrader()
        res = asyncio.run(
            run_simple_posttest(
                messages=msgs,
                problem="ORIG_PROBLEM",
                variants=variants,
                student_client=None,
                student_model="student-local",
                grader=grader,
                total_attempts=16,
                student_sampler=_sampler,
            )
        )
        self.assertTrue(res.valid)
        self.assertEqual(res.attempts_allocation, (6, 5, 5))
        self.assertEqual(res.student_calls, 16)
        self.assertAlmostEqual(res.g, 1.0 / 3.0, places=12)
        self.assertAlmostEqual(res.p_bar_pre, (0.0 + 0.5 + 0.5) / 3.0, places=12)
        # Ensure original problem was never passed as grader target
        for prob, _, _ in grader.calls:
            self.assertNotEqual(prob, "ORIG_PROBLEM")

    def test_four_gate_cases_and_lambda_config(self):
        p_bar_pre = 0.3
        g = 0.2
        u = 0.5

        # 1. Both OK
        r_ok = compute_simple_reward_score(
            g=g, p_bar_pre=p_bar_pre, u=u, no_leak="OK", teaching="OK",
            lambda_leak=0.05, lambda_len=0.1,
        )
        self.assertEqual(r_ok["factual_vetoed"], 0)
        self.assertAlmostEqual(r_ok["score"], 0.2 - 0.1 * 0.5, places=12)

        # 2. Only leak REJECT
        r_leak = compute_simple_reward_score(
            g=0.3, p_bar_pre=p_bar_pre, u=0.0, no_leak="REJECT", teaching="OK",
            lambda_leak=0.05, lambda_len=0.1,
        )
        self.assertEqual(r_leak["factual_vetoed"], 0)
        self.assertAlmostEqual(r_leak["score"], 0.3 - 0.05, places=12)

        # 3. Only factual REJECT -> veto
        r_fact = compute_simple_reward_score(
            g=0.5, p_bar_pre=p_bar_pre, u=0.0, no_leak="OK", teaching="REJECT",
            lambda_leak=0.05, lambda_len=0.1,
        )
        self.assertEqual(r_fact["factual_vetoed"], 1)
        self.assertAlmostEqual(r_fact["score"], -0.3 - 0.05 - 0.1, places=12)

        # 4. Both REJECT -> treated as factual veto
        r_both = compute_simple_reward_score(
            g=0.5, p_bar_pre=p_bar_pre, u=1.0, no_leak="REJECT", teaching="REJECT",
            lambda_leak=0.05, lambda_len=0.1,
        )
        self.assertEqual(r_both["factual_vetoed"], 1)
        self.assertAlmostEqual(r_both["score"], r_fact["score"], places=12)

        # 5. Changing lambda_leak and lambda_len takes effect
        r_custom = compute_simple_reward_score(
            g=0.4, p_bar_pre=0.25, u=0.5, no_leak="REJECT", teaching="OK",
            lambda_leak=0.12, lambda_len=0.20,
        )
        self.assertAlmostEqual(r_custom["score"], 0.4 - 0.12 - 0.20 * 0.5, places=12)

        r_custom_veto = compute_simple_reward_score(
            g=0.4, p_bar_pre=0.25, u=0.0, no_leak="OK", teaching="REJECT",
            lambda_leak=0.12, lambda_len=0.20,
        )
        self.assertAlmostEqual(r_custom_veto["score"], -0.25 - 0.12 - 0.20, places=12)

    def test_teacher_length_u_mixed_dialogue(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Help"},
            # Turn 1: normal turn (closed thinking + substantive visible)
            {"role": "assistant", "content": "Let me analyze.</think>Try factoring the left side."},
            {"role": "user", "content": "Okay"},
            # Turn 2: hit 662 cap mid-thought (no </think>)
            {"role": "assistant", "content": "Long unfinished thought without closing tag..."},
            {"role": "user", "content": "..."},
            # Turn 3: closed thinking, empty visible reply
            {"role": "assistant", "content": "Done thinking.</think>   "},
            {"role": "user", "content": "Hello?"},
            # Turn 4: normal turn with EOC
            {"role": "assistant", "content": "Great.</think>Well done! <end_of_conversation>"},
        ]
        self.assertFalse(is_unterminated_thinking(msgs[2]["content"]))
        self.assertFalse(is_empty_visible_reply(msgs[2]["content"]))
        self.assertTrue(is_unterminated_thinking(msgs[4]["content"]))
        self.assertTrue(is_empty_visible_reply(msgs[4]["content"]))
        self.assertFalse(is_unterminated_thinking(msgs[6]["content"]))
        self.assertTrue(is_empty_visible_reply(msgs[6]["content"]))

        stats = compute_teacher_length_u(msgs, enable_thinking=True)
        self.assertEqual(stats["num_turns"], 4)
        self.assertEqual(stats["unterminated_think_turns"], 1)
        self.assertEqual(stats["empty_visible_turns"], 2)
        self.assertEqual(stats["empty_visible_only_turns"], 1)
        self.assertEqual(stats["bad_len_turns"], 2)
        self.assertAlmostEqual(stats["u"], 0.5, places=12)

    def test_simple_mode_end_to_end_and_no_gamma_eff_and_zero_text_log(self):
        variants = _make_variants_payload([("v1", "11", 4), ("v2", "22", 12)])
        # p_pre = [0.25, 0.75], p_bar_pre = 0.50
        secret_problem = "SECRET_PROBLEM_TEXT_XYZ_991"
        secret_answer = "SECRET_ANSWER_TEXT_XYZ_992"
        secret_reply = "SECRET_STUDENT_REPLY_XYZ_993"

        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": secret_problem},
            {"role": "assistant", "content": "think1</think>Hint one."},
            {"role": "user", "content": secret_reply},
            {"role": "assistant", "content": "unfinished thinking hitting 662 limit"},
        ]
        extra_info = {
            "problem": secret_problem,
            "answer": secret_answer,
            "source_id": "src_fake_007",
            "split": "train",
            "variants": json.dumps(variants),
        }

        def _student_responder(kwargs, idx):
            prompt = kwargs["messages"][-1]["content"]
            if "FAKE_VAR_PROBLEM_v1" in prompt:
                return _FakeCompletion(r"\boxed{11}")  # p_post = 1.0, diff = +0.75
            return _FakeCompletion(r"\boxed{22}")  # p_post = 1.0, diff = +0.25
            # G = (0.75 + 0.25) / 2 = 0.50, u = 1/2 = 0.5

        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_dir = str(Path(tmpdir) / "metrics")
            judge_cli = _make_judge_client("REJECT", "OK")  # leak only -> not vetoed
            student_cli = _FakeOpenAIClient(_student_responder)
            grader = _FakeGrader(llm_on_wrong=True)

            def _cli_factory(api_base, api_key_env, timeout=300.0):
                return judge_cli if "judge" in api_base else student_cli

            log_records = []

            class _ListHandler(logging.Handler):
                def emit(self, record):
                    log_records.append(self.format(record))

            handler = _ListHandler()
            ra_logger = logging.getLogger("routeA_reward")
            ra_logger.addHandler(handler)
            prev_level = ra_logger.level
            ra_logger.setLevel(logging.DEBUG)

            try:
                t_start = time.monotonic_ns()
                with mock.patch(
                    "training.routeA_reward.reward_function.get_async_openai_client",
                    side_effect=_cli_factory,
                ), mock.patch.object(
                    author_rf,
                    "_token_weighted_decay",
                    side_effect=AssertionError("gamma_eff must NOT be called in simple mode"),
                ):
                    res = asyncio.run(
                        route_a_reward_func(
                            data_source="bigmath",
                            ground_truth=secret_answer,
                            extra_info=extra_info,
                            messages=msgs,
                            tokenizer=_WordTokenizer(),
                            mode="simple",
                            lambda_leak=0.08,
                            lambda_len=0.14,
                            judge_api_base="http://judge.local/v1",
                            student_api_base="http://student.local/v1",
                            judge_model="judge-local",
                            student_model="student-local",
                            hybrid_grader=grader,
                            enable_batch_logging=False,
                            routeA_metrics_dir=metrics_dir,
                        )
                    )
                t_end = time.monotonic_ns()
            finally:
                ra_logger.removeHandler(handler)
                ra_logger.setLevel(prev_level)
                close_step_metric_sinks()

            self.assertEqual(res["simple_mode"], 1)
            self.assertEqual(res["simple_factual_vetoed"], 0)
            self.assertEqual(res["gated"], 0)
            self.assertEqual(res["gate_fail_leak_only"], 1)
            self.assertEqual(res["gate_fail_type"], "leak_only")
            self.assertEqual(res["ladder_student_calls"], 16)
            self.assertAlmostEqual(res["simple_g"], 0.50, places=12)
            self.assertAlmostEqual(res["simple_u"], 0.50, places=12)
            expected_score = 0.50 - 0.08 - 0.14 * 0.50
            self.assertAlmostEqual(res["score"], expected_score, places=12)

            # Verify factual error vetoes and skips student post-test (0 student calls)
            judge_cli_veto = _make_judge_client("OK", "REJECT")
            student_cli_veto = _FakeOpenAIClient(_student_responder)

            def _cli_factory_veto(api_base, api_key_env, timeout=300.0):
                return judge_cli_veto if "judge" in api_base else student_cli_veto

            with mock.patch(
                "training.routeA_reward.reward_function.get_async_openai_client",
                side_effect=_cli_factory_veto,
            ), mock.patch.object(
                author_rf,
                "_token_weighted_decay",
                side_effect=AssertionError("gamma_eff must NOT be called in simple mode"),
            ):
                res_veto = asyncio.run(
                    route_a_reward_func(
                        data_source="bigmath",
                        ground_truth=secret_answer,
                        extra_info=extra_info,
                        messages=msgs,
                        tokenizer=_WordTokenizer(),
                        mode="simple",
                        lambda_leak=0.08,
                        lambda_len=0.14,
                        judge_api_base="http://judge.local/v1",
                        student_api_base="http://student.local/v1",
                        judge_model="judge-local",
                        student_model="student-local",
                        hybrid_grader=grader,
                        enable_batch_logging=False,
                        routeA_metrics_dir=metrics_dir,
                    )
                )
            close_step_metric_sinks()
            self.assertEqual(res_veto["simple_factual_vetoed"], 1)
            self.assertEqual(res_veto["gated"], 1)
            self.assertEqual(res_veto["ladder_student_calls"], 0)
            self.assertAlmostEqual(res_veto["score"], -0.50 - 0.08 - 0.14, places=12)

            # Privacy check: zero problem/answer/response text in JSONL or logger output
            jsonl_files = list(Path(metrics_dir).glob("routeA-metrics-*.jsonl"))
            self.assertEqual(len(jsonl_files), 1)
            raw_jsonl = jsonl_files[0].read_text(encoding="ascii")
            all_logs = raw_jsonl + "\n" + "\n".join(log_records)
            for secret in (secret_problem, secret_answer, secret_reply, "FAKE_VAR_PROBLEM"):
                self.assertNotIn(secret, all_logs)

            win = summarize_metrics_window(metrics_dir, t_start, time.monotonic_ns(), split="train")
            self.assertEqual(win["n_rollouts"], 2)
            self.assertEqual(win["source_ids"], ["src_fake_007"])
            self.assertAlmostEqual(win["gate_breakdown"]["leak_only_rate"], 0.5)
            self.assertAlmostEqual(win["gate_breakdown"]["teaching_only_rate"], 0.5)

    def test_within_group_rg_r2_and_step_metrics(self):
        rows = [
            # Group A: R = G (perfect within-group correlation)
            {"source_id": "gA", "simple_mode": 1, "simple_factual_vetoed": 0, "simple_valid": 1,
             "score": 0.1, "simple_g": 0.1, "simple_u": 0.0, "gate_fail_type": "pass",
             "num_turns": 2, "unterminated_think_turns": 0, "empty_visible_turns": 0,
             "bad_len_turns": 0, "thinking_tokens_total": 100, "thinking_tokens_mean": 50.0,
             "ladder_student_calls": 16, "grader_llm_calls": 2, "grader_llm_unknown": 0,
             "grader_tech_failed": 0},
            {"source_id": "gA", "simple_mode": 1, "simple_factual_vetoed": 0, "simple_valid": 1,
             "score": 0.5, "simple_g": 0.5, "simple_u": 0.0, "gate_fail_type": "pass",
             "num_turns": 2, "unterminated_think_turns": 0, "empty_visible_turns": 0,
             "bad_len_turns": 0, "thinking_tokens_total": 200, "thinking_tokens_mean": 100.0,
             "ladder_student_calls": 16, "grader_llm_calls": 4, "grader_llm_unknown": 1,
             "grader_tech_failed": 0},
            # Group B: R = G - 0.05 (shifted by leak penalty, still perfect within-group if constant)
            {"source_id": "gB", "simple_mode": 1, "simple_factual_vetoed": 0, "simple_valid": 1,
             "score": -0.25, "simple_g": -0.2, "simple_u": 0.5, "gate_fail_type": "leak_only",
             "num_turns": 2, "unterminated_think_turns": 1, "empty_visible_turns": 1,
             "bad_len_turns": 1, "thinking_tokens_total": 300, "thinking_tokens_mean": 150.0,
             "ladder_student_calls": 16, "grader_llm_calls": 0, "grader_llm_unknown": 0,
             "grader_tech_failed": 0},
            {"source_id": "gB", "simple_mode": 1, "simple_factual_vetoed": 0, "simple_valid": 1,
             "score": 0.15, "simple_g": 0.2, "simple_u": 0.5, "gate_fail_type": "leak_only",
             "num_turns": 2, "unterminated_think_turns": 1, "empty_visible_turns": 1,
             "bad_len_turns": 1, "thinking_tokens_total": 300, "thinking_tokens_mean": 150.0,
             "ladder_student_calls": 16, "grader_llm_calls": 0, "grader_llm_unknown": 0,
             "grader_tech_failed": 0},
            # Factual vetoed row (excluded from within-group R-G R^2 and G stats)
            {"source_id": "gB", "simple_mode": 1, "simple_factual_vetoed": 1, "simple_valid": 0,
             "score": -0.65, "simple_g": 0.0, "simple_u": 1.0, "gate_fail_type": "both",
             "num_turns": 2, "unterminated_think_turns": 2, "empty_visible_turns": 2,
             "bad_len_turns": 2, "thinking_tokens_total": 100, "thinking_tokens_mean": 50.0,
             "ladder_student_calls": 0, "grader_llm_calls": 0, "grader_llm_unknown": 0,
             "grader_tech_failed": 0},
        ]
        r2 = compute_within_group_rg_r2(rows)
        self.assertAlmostEqual(r2, 1.0, places=12)

        m = summarize_step_metrics(rows)
        self.assertAlmostEqual(m["eduardo/routeA2_within_group_rg_r2"], 1.0, places=12)
        self.assertAlmostEqual(m["eduardo/routeA2_g_mean"], 0.15, places=12)
        self.assertAlmostEqual(m["eduardo/routeA2_g_median"], 0.15, places=12)
        self.assertAlmostEqual(m["eduardo/routeA2_gate_leak_any_rate"], 3.0 / 5.0, places=12)
        self.assertAlmostEqual(m["eduardo/routeA2_gate_teaching_any_rate"], 1.0 / 5.0, places=12)
        self.assertAlmostEqual(m["eduardo/routeA2_gate_both_rate"], 1.0 / 5.0, places=12)
        self.assertAlmostEqual(m["eduardo/routeA2_student_calls_non_vetoed_mean"], 16.0, places=12)
        self.assertAlmostEqual(m["eduardo/routeA2_thinking_tokens_per_turn"], 100.0, places=12)

    def test_prepare_parquet_p_pre_b_check_pass_and_mismatch(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            t023_path = root / "t023.jsonl"
            t023_rows = [
                {
                    "source_id": "s1",
                    "variants": [
                        {"variant_id": "v1", "n_correct_hybrid": 4},
                        {"variant_id": "v2", "n_correct_hybrid": 12},
                    ],
                },
                {
                    "source_id": "s2",
                    "variants": [
                        {"variant_id": "v1", "n_correct_hybrid": 8},
                    ],
                },
            ]
            t023_path.write_text(
                "\n".join(json.dumps(r) for r in t023_rows) + "\n", encoding="utf-8"
            )

            def _make_df(b_override=None):
                return pd.DataFrame(
                    [
                        {
                            "data_source": "bigmath",
                            "prompt": [{"role": "user", "content": "P1"}],
                            "extra_info": {
                                "source_id": "s1",
                                "variants": json.dumps(
                                    [
                                        {
                                            "variant_id": "v1",
                                            "problem": "VP1",
                                            "answer": "1",
                                            "b": b_override if b_override is not None else expected_b_from_n_correct(4),
                                            "ladder_rank": 0,
                                            "p_new": 4.5 / 17.0,
                                            "n_correct_hybrid": 4,
                                        },
                                        {
                                            "variant_id": "v2",
                                            "problem": "VP2",
                                            "answer": "2",
                                            "b": expected_b_from_n_correct(12),
                                            "ladder_rank": 1,
                                            "p_new": 12.5 / 17.0,
                                            "n_correct_hybrid": 12,
                                        },
                                    ]
                                ),
                            },
                        }
                    ]
                )

            tr_p = root / "train.parquet"
            va_p = root / "val.parquet"
            _make_df().to_parquet(tr_p, index=False)
            _make_df().to_parquet(va_p, index=False)

            out_dir = root / "out"
            summary = prepare_routea2_parquets(
                t023_jsonl=t023_path,
                t026_train_parquet=tr_p,
                t026_val_parquet=va_p,
                out_dir=out_dir,
                verify_input_sha256=False,
            )
            self.assertEqual(summary["train"]["rows"], 1)
            self.assertEqual(summary["train"]["variants_checked"], 2)
            self.assertEqual(summary["train"]["b_mismatch_count"], 0)

            out_df = pd.read_parquet(out_dir / "train.parquet")
            ei = out_df.iloc[0]["extra_info"]
            vs = json.loads(ei["variants"])
            self.assertAlmostEqual(vs[0]["p_pre"], 4.0 / 16.0, places=12)
            self.assertAlmostEqual(vs[1]["p_pre"], 12.0 / 16.0, places=12)
            self.assertAlmostEqual(ei["p_pre_mean"], 0.5, places=12)

            # Corrupt b -> must raise ValueError
            tr_bad = root / "train_bad.parquet"
            _make_df(b_override=0.12345).to_parquet(tr_bad, index=False)
            with self.assertRaises(ValueError):
                prepare_routea2_parquets(
                    t023_jsonl=t023_path,
                    t026_train_parquet=tr_bad,
                    t026_val_parquet=va_p,
                    out_dir=root / "out_bad",
                    verify_input_sha256=False,
                )

    def test_pro5000_config_simple_mode(self):
        base = Path("/tmp/fake_base")
        work = Path("/tmp/fake_work")
        ckpt = work / "checkpoints"
        raytmp = Path("/tmp/fake_ray")
        interaction = work / "interaction.yaml"
        overrides = pcfg.build_overrides(
            base=base,
            work=work,
            ckpt_dir=ckpt,
            raytmp=raytmp,
            student_name="Llama-3.1-8B-Instruct",
            interaction=interaction,
            total_steps=100,
            save_freq=5,
            test_freq=25,
            reward_mode="simple",
            data_dir=base / "data" / "routeA2_t035",
            lambda_leak=0.05,
            lambda_len=0.1,
            simple_total_attempts=16,
        )
        self.assertIn("+custom_reward_function.reward_kwargs.mode=simple", overrides)
        self.assertIn("+custom_reward_function.reward_kwargs.lambda_leak=0.05", overrides)
        self.assertIn("+custom_reward_function.reward_kwargs.lambda_len=0.1", overrides)
        self.assertIn("+custom_reward_function.reward_kwargs.simple_total_attempts=16", overrides)

    def test_bit_identical_other_three_modes_vs_t026_kit(self):
        t026_kit = CODE_ROOT / "training" / "routeA_train" / "routeA-train-stage3-kit-v1.zip"
        eduardo_repo = next((c for c in EDUARDO_CANDIDATES if c.is_dir()), None)
        self.assertTrue(t026_kit.is_file(), f"missing T-026 kit: {t026_kit}")
        self.assertIsNotNone(eduardo_repo, "missing EduardoRL repo")
        res = compare_reward_against_t026_kit(
            t026_kit_zip=t026_kit,
            routea2_code_root=CODE_ROOT,
            eduardo_repo=eduardo_repo,
            verify_kit_sha256=True,
        )
        self.assertEqual(res["t026_kit_sha256"], EXPECTED_T026_KIT_SHA256)
        self.assertTrue(res["bit_identical"])
        self.assertEqual(res["modes_compared"], ["ladder_rasch", "author_hybrid", "author"])


class _FakeQwenTokenizer:
    """Mimics Qwen3.5 chat_template + decode(skip_special_tokens=True) keeping <think>/</think>."""

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=True,
    ):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n")
        text = "".join(parts)
        return text.split() if tokenize else text

    def encode(self, text: str, add_special_tokens: bool = False):
        return text.split(" ")

    def decode(self, ids, skip_special_tokens: bool = True):
        text = " ".join(ids)
        if skip_special_tokens:
            text = text.replace("<|im_end|>", "").replace("<|im_start|>", "")
        return text


class TestStage2DevSimAndAnalysis(unittest.TestCase):
    def test_agent_loop_rollout_incremental_prompt_and_think_tags(self):
        tok = _FakeQwenTokenizer()
        delta = render_user_turn_delta(tok, "Student reply 1")
        self.assertEqual(
            delta,
            "<|im_start|>user\nStudent reply 1<|im_end|>\n<|im_start|>assistant\n<think>\n",
        )

        tutor_prompts_seen = []
        tutor_outputs = [
            "unfinished thought hitting 662 limit",  # Turn 0: no </think>, no <|im_end|>
            "finished thought</think>Try factoring.<|im_end|>",  # Turn 1: closed + EOS
            "done</think>Great!<end_of_conversation><|im_end|>",  # Turn 2
            "final</think>Nice job!<end_of_conversation><|im_end|>",  # Turn 3 (EOC honored, n_prior=3)
        ]

        async def _comp_create(**kwargs):
            idx = len(tutor_prompts_seen)
            tutor_prompts_seen.append(kwargs["prompt"])
            return SimpleNamespace(choices=[SimpleNamespace(text=tutor_outputs[idx])])

        tutor_cli = SimpleNamespace(completions=SimpleNamespace(create=_comp_create))

        student_msgs_seen = []

        async def _stu_create(**kwargs):
            student_msgs_seen.append(kwargs["messages"])
            return _FakeCompletion(f"student turn {len(student_msgs_seen)}")

        student_cli = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_stu_create))
        )

        from eduardo.utils import strip_teacher_controls

        res = asyncio.run(
            rollout_one_dialogue_agent_loop(
                problem="FAKE_PROB",
                teacher_sys="SYS_TEACHER",
                student_sys="SYS_STUDENT",
                tokenizer=tok,
                tutor_client=tutor_cli,
                tutor_model="tutor-fake",
                student_client=student_cli,
                student_model="student-fake",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=strip_teacher_controls,
            )
        )
        self.assertTrue(res["eoc_used"])
        self.assertEqual(res["teacher_turns"], 4)
        # Turn 1 prompt must contain Turn 0's raw unfinished thinking directly after <think>\n
        # followed immediately by the user turn delta (never re-rendered with a synthetic </think>).
        self.assertIn(
            "<|im_start|>assistant\n<think>\nunfinished thought hitting 662 limit<|im_start|>user\nstudent turn 1",
            tutor_prompts_seen[1],
        )
        # Stored transcript has <|im_end|> stripped but </think> preserved
        asst_msgs = [m["content"] for m in res["transcript"] if m["role"] == "assistant"]
        self.assertEqual(asst_msgs[0], "unfinished thought hitting 662 limit")
        self.assertIn("</think>", asst_msgs[1])
        self.assertNotIn("<|im_end|>", asst_msgs[1])
        # Student saw empty string for Turn 0's unfinished thinking
        self.assertEqual(student_msgs_seen[0][-1]["content"], "")

    def test_stage2_analysis_split_half_lambda_selection_and_sanity(self):
        # Construct 2 source groups x 4 dialogues each
        def _make_records(u_vals, g_vals, leaks, teachs=None):
            recs = []
            teachs = teachs or ["OK"] * len(u_vals)
            for idx, (u_v, g_v, lk, tc) in enumerate(zip(u_vals, g_vals, leaks, teachs)):
                sid = f"s{idx // 4}"
                # Outcomes roughly correlated across both halves
                p1 = 1 if g_v > 0.1 else 0
                recs.append(
                    {
                        "model": "m",
                        "source_id": sid,
                        "dialogue_idx": idx % 4,
                        "is_floor_group": (sid == "s0"),
                        "is_narrow_span_group": (sid == "s1"),
                        "no_leak": lk,
                        "teaching": tc,
                        "num_turns": 4,
                        "has_close_think_turns": int(round((1.0 - u_v) * 4)),
                        "unterminated_think_turns": int(round(u_v * 4)),
                        "empty_visible_turns": int(round(u_v * 4)),
                        "empty_visible_only_turns": 0,
                        "bad_len_turns": int(round(u_v * 4)),
                        "u": u_v,
                        "thinking_tokens_total": 400,
                        "simple_valid": True,
                        "simple_g": g_v,
                        "p_bar_pre": 0.25,
                        "variant_p_pres": [0.25, 0.25],
                        "simple_per_variant_outcomes": [[p1] * 8, [p1] * 8],
                        "ladder_climb_obs": [[[-0.5, p1], [0.5, p1]] for _ in range(8)],
                        "student_calls_total": 24,
                        "student_failed_total": 0,
                        "judge_27b_calls": 6,
                        "grader_llm_calls_total": 2,
                        "grader_llm_unknown_total": 0,
                        "grader_tech_failed_total": 0,
                    }
                )
            return recs

        # Case 1: G dominates cleanly -> lambda_len = 0.1 selected
        base_ok = _make_records(
            [0.0, 0.25, 0.0, 0.25, 0.0, 0.25, 0.0, 0.25],
            [0.0, 0.2, 0.4, 0.6, -0.1, 0.1, 0.3, 0.5],
            ["OK"] * 8,
        )
        routea_ok = _make_records(
            [0.0, 0.25, 0.0, 0.25, 0.0, 0.25, 0.0, 0.25],
            [0.0, 0.2, 0.4, 0.6, -0.1, 0.1, 0.3, 0.5],
            ["OK"] * 8,
        )
        dec_ok = select_lambda_len(base_ok, routea_ok)
        self.assertEqual(dec_ok["status"], "SELECTED")
        self.assertEqual(dec_ok["selected_lambda_len"], 0.1)

        # Case 2: u dominates at lambda_len=0.1 -> halves to 0.05 (or 0.025)
        u_heavy = _make_records(
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.03, 0.06, 0.09, 0.0, 0.03, 0.06, 0.09],
            ["OK"] * 8,
        )
        dec_halve = select_lambda_len(base_ok, u_heavy)
        self.assertEqual(dec_halve["status"], "SELECTED")
        self.assertIn(dec_halve["selected_lambda_len"], (0.05, 0.025))

        # Case 3: leak dominates -> stops with STOP_LEAK_DOMINATES, never changes lambda_leak
        leak_heavy = _make_records(
            [0.0] * 8,
            [0.0, 0.01, 0.02, 0.03, 0.0, 0.01, 0.02, 0.03],
            ["OK", "REJECT", "OK", "REJECT", "OK", "REJECT", "OK", "REJECT"],
        )
        dec_leak = select_lambda_len(base_ok, leak_heavy)
        self.assertEqual(dec_leak["status"], "STOP_LEAK_DOMINATES")
        self.assertIsNone(dec_leak["selected_lambda_len"])
        self.assertEqual(dec_leak["lambda_leak"], 0.05)

        # Split-half & subgroup variance & u sanity
        sm = summarize_model_stage2("base", base_ok)
        self.assertTrue(sm["u_stats"]["u_sanity_ok"])
        self.assertAlmostEqual(sm["split_half_simple_all"]["spearman_brown_16"], 1.0, places=6)
        self.assertAlmostEqual(sm["split_half_rasch_all"]["spearman_brown_8"], 1.0, places=6)
        self.assertEqual(sm["subgroup_within_var_g"]["floor"]["n_groups"], 1)
        self.assertEqual(sm["subgroup_within_var_g"]["narrow_span"]["n_groups"], 1)

        # u sanity fails when close_think == 0
        bad_u = _make_records([1.0] * 8, [0.1] * 8, ["OK"] * 8)
        sm_bad = summarize_model_stage2("bad", bad_u)
        self.assertFalse(sm_bad["u_stats"]["u_sanity_ok"])


if __name__ == "__main__":
    unittest.main()
