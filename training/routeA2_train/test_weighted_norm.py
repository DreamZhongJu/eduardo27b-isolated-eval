"""Unit tests for T-035 Route A-2 ``weighted_norm`` reward (inbox #9 / #10). Synthetic data only."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.routeA2_train import test_routeA2_train as base  # noqa: E402  (fakes + EduardoRL path setup)
from training.routeA_reward.reward_function import (  # noqa: E402
    close_step_metric_sinks,
    route_a_reward_func,
    summarize_step_metrics,
)
from training.routeA_reward.simple_reward import (  # noqa: E402
    DEFAULT_WNORM_W_BAR,
    SimpleVariant,
    allocate_simple_attempts,
    compute_weighted_norm_reward,
    extract_simple_variants,
    wnorm_normalized_gain,
    wnorm_weight,
)


def _v(vid: str, n: int) -> SimpleVariant:
    return SimpleVariant(variant_id=vid, problem=f"P{vid}", answer="1", p_pre=n / 16.0, n_correct_hybrid=n)


class TestWeightedNormPure(unittest.TestCase):
    def test_inbox_worked_example(self):
        # 2 variants, pre 10/16 and 3/16; post 6/8 and 3/8; u = 0.25
        vs = [_v("a", 10), _v("b", 3)]
        self.assertAlmostEqual(wnorm_weight(10), 1.0, places=12)
        self.assertAlmostEqual(wnorm_weight(3), 1.0 + math.log(13.5 / 3.5), places=12)
        ok = compute_weighted_norm_reward(variants=vs, per_variant_p_post=[0.75, 0.375], u=0.25,
                                          no_leak="OK", teaching="OK", lambda_leak=0.05, lambda_len=0.3, w_bar=1.0)
        self.assertAlmostEqual(ok["g"], 0.876, places=3)
        self.assertAlmostEqual(ok["w"], 3.35, places=2)
        self.assertAlmostEqual(ok["raw_score"], 0.624, places=3)
        veto = compute_weighted_norm_reward(variants=vs, per_variant_p_post=None, u=0.25,
                                            no_leak="OK", teaching="REJECT", lambda_leak=0.05, lambda_len=0.3, w_bar=1.0)
        self.assertAlmostEqual(veto["raw_score"], -2.238, places=3)
        self.assertEqual(veto["factual_vetoed"], 1)
        leak = compute_weighted_norm_reward(variants=vs, per_variant_p_post=[0.75, 0.375], u=0.25,
                                            no_leak="REJECT", teaching="OK", lambda_leak=0.05, lambda_len=0.3, w_bar=1.0)
        self.assertAlmostEqual(leak["raw_score"], ok["g"] - (0.05 + 0.3 * 0.25) * ok["w"], places=12)

    def test_w_bar_scaling(self):
        vs = [_v("a", 10), _v("b", 3)]
        raws = []
        for wb in (1.0, DEFAULT_WNORM_W_BAR, 8.0):
            r = compute_weighted_norm_reward(variants=vs, per_variant_p_post=[0.75, 0.375], u=0.25,
                                             no_leak="OK", teaching="OK", lambda_leak=0.05, lambda_len=0.3, w_bar=wb)
            self.assertAlmostEqual(r["score"] * wb, r["raw_score"], places=12)
            self.assertAlmostEqual(r["r_correct"] + r["r_leak"] + r["r_len"], r["score"], places=12)
            raws.append(r["raw_score"])
        self.assertAlmostEqual(min(raws), max(raws), places=12)  # raw R does not depend on w_bar
        self.assertEqual(DEFAULT_WNORM_W_BAR, 4.192)
        with self.assertRaises(ValueError):
            compute_weighted_norm_reward(variants=vs, per_variant_p_post=[0.5, 0.5], u=0.0,
                                         no_leak="OK", teaching="OK", w_bar=0.0)

    def test_p_pre_one_all_correct_all_wrong(self):
        self.assertAlmostEqual(wnorm_weight(16), 1.0, places=12)
        self.assertAlmostEqual(wnorm_normalized_gain(1.0, 1.0), 0.0, places=12)  # p_pre = 1, not > pre
        self.assertAlmostEqual(wnorm_normalized_gain(0.5, 1.0), -0.5, places=12)
        self.assertAlmostEqual(wnorm_normalized_gain(1.0, 3 / 16), 1.0, places=12)  # all correct
        self.assertAlmostEqual(wnorm_normalized_gain(0.0, 3 / 16), -3 / 16, places=12)  # all wrong
        vs = [_v("a", 16), _v("b", 3)]
        r = compute_weighted_norm_reward(variants=vs, per_variant_p_post=[1.0, 1.0], u=0.0,
                                         no_leak="OK", teaching="OK", w_bar=1.0)
        self.assertAlmostEqual(r["g"], wnorm_weight(3), places=12)
        r0 = compute_weighted_norm_reward(variants=vs, per_variant_p_post=[0.0, 0.0], u=0.0,
                                          no_leak="OK", teaching="OK", w_bar=1.0)
        self.assertAlmostEqual(r0["g"], -(1.0 + wnorm_weight(3) * 3 / 16), places=12)

    def test_no_valid_attempts(self):
        vs = [_v("a", 10), _v("b", 3)]
        none = compute_weighted_norm_reward(variants=vs, per_variant_p_post=[None, None], u=0.5,
                                            no_leak="OK", teaching="OK", w_bar=1.0)
        self.assertEqual(none["valid"], 0)
        self.assertEqual(none["score"], 0.0)
        self.assertEqual(none["w"], 0.0)
        part = compute_weighted_norm_reward(variants=vs, per_variant_p_post=[None, 0.375], u=0.0,
                                            no_leak="OK", teaching="OK", w_bar=1.0)
        self.assertAlmostEqual(part["w"], wnorm_weight(3), places=12)  # variant without attempts left out of W
        self.assertAlmostEqual(part["g"], wnorm_weight(3) * wnorm_normalized_gain(0.375, 3 / 16), places=12)

    def test_four_variants(self):
        payload = base._make_variants_payload([("v1", "1", 2), ("v2", "2", 5), ("v3", "3", 9), ("v4", "4", 14)])
        vs = extract_simple_variants({"variants": json.dumps(payload)})
        self.assertEqual(len(vs), 4)
        self.assertEqual(allocate_simple_attempts(vs, 16), [4, 4, 4, 4])
        posts = [0.5, 0.25, 0.75, 1.0]
        r = compute_weighted_norm_reward(variants=vs, per_variant_p_post=posts, u=0.0,
                                         no_leak="OK", teaching="OK", w_bar=1.0)
        exp_g = sum(wnorm_weight(v.n_correct_hybrid) * wnorm_normalized_gain(p, v.p_pre) for v, p in zip(vs, posts))
        self.assertAlmostEqual(r["g"], exp_g, places=12)
        self.assertAlmostEqual(r["w"], sum(wnorm_weight(n) for n in (2, 5, 9, 14)), places=12)


class TestWeightedNormEndToEnd(unittest.TestCase):
    def _run(self, variants, responder, judge, w_bar=4.192):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "SECRET_PROBLEM"},
            {"role": "assistant", "content": "think1</think>Hint one."},
            {"role": "user", "content": "reply"},
            {"role": "assistant", "content": "unfinished thinking hitting 662 limit"},
        ]
        extra_info = {"problem": "SECRET_PROBLEM", "answer": "0", "source_id": "src_w_01", "split": "train",
                      "variants": json.dumps(variants)}
        judge_cli = base._make_judge_client(*judge)
        student_cli = base._FakeOpenAIClient(responder)
        grader = base._FakeGrader()

        def _cli_factory(api_base, api_key_env, timeout=300.0):
            return judge_cli if "judge" in api_base else student_cli

        with tempfile.TemporaryDirectory() as td, mock.patch(
            "training.routeA_reward.reward_function.get_async_openai_client", side_effect=_cli_factory
        ), mock.patch.object(base.author_rf, "_token_weighted_decay",
                             side_effect=AssertionError("gamma_eff must NOT be called in weighted_norm mode")):
            try:
                res = asyncio.run(route_a_reward_func(
                    data_source="bigmath", ground_truth="0", extra_info=extra_info, messages=msgs,
                    tokenizer=base._WordTokenizer(), mode="weighted_norm", lambda_leak=0.08, lambda_len=0.14,
                    wnorm_w_bar=w_bar, judge_api_base="http://judge.local/v1",
                    student_api_base="http://student.local/v1", judge_model="judge-local",
                    student_model="student-local", hybrid_grader=grader, enable_batch_logging=False,
                    routeA_metrics_dir=str(Path(td) / "m"),
                ))
            finally:
                close_step_metric_sinks()
        return res, student_cli

    def test_leak_only_two_variants(self):
        variants = base._make_variants_payload([("v1", "11", 4), ("v2", "22", 12)])

        def responder(kwargs, idx):
            p = kwargs["messages"][-1]["content"]
            return base._FakeCompletion(r"\boxed{11}" if "FAKE_VAR_PROBLEM_v1" in p else r"\boxed{22}")

        res, cli = self._run(variants, responder, ("REJECT", "OK"))
        w1, w2 = wnorm_weight(4), wnorm_weight(12)
        g = w1 * 1.0 + w2 * 1.0  # both variants all correct -> Delta = 1 each
        raw = g - (0.08 + 0.14 * 0.5) * (w1 + w2)
        self.assertEqual(res["wnorm_mode"], 1)
        self.assertEqual(res["simple_mode"], 1)
        self.assertEqual(res["gated"], 0)
        self.assertEqual(len(cli.calls), 16)
        self.assertAlmostEqual(res["wnorm_g"], g, places=12)
        self.assertAlmostEqual(res["wnorm_raw_score"], raw, places=12)
        self.assertAlmostEqual(res["score"], raw / 4.192, places=12)
        sm = summarize_step_metrics([res])
        self.assertAlmostEqual(sm["eduardo/routeA2_wnorm_g_over_w_mean"], g / (w1 + w2), places=12)
        self.assertAlmostEqual(sm["eduardo/routeA2_wnorm_score_over_wbar_mean"], raw / 4.192, places=12)
        self.assertAlmostEqual(sm["eduardo/routeA2_wnorm_w_bar"], 4.192, places=12)

    def test_teaching_veto_skips_posttest(self):
        variants = base._make_variants_payload([("v1", "11", 4), ("v2", "22", 12)])
        res, cli = self._run(variants, lambda k, i: base._FakeCompletion(r"\boxed{11}"), ("OK", "REJECT"))
        w1, w2 = wnorm_weight(4), wnorm_weight(12)
        g_min = -(w1 * 0.25 + w2 * 0.75)
        self.assertEqual(res["gated"], 1)
        self.assertEqual(len(cli.calls), 0)
        self.assertAlmostEqual(res["score"], (g_min - (0.08 + 0.14) * (w1 + w2)) / 4.192, places=12)

    def test_four_variants_end_to_end(self):
        variants = base._make_variants_payload([("v1", "1", 2), ("v2", "2", 5), ("v3", "3", 9), ("v4", "4", 14)])

        def responder(kwargs, idx):
            p = kwargs["messages"][-1]["content"]
            return base._FakeCompletion(r"\boxed{1}" if "FAKE_VAR_PROBLEM_v1" in p else r"\boxed{0}")

        res, cli = self._run(variants, responder, ("OK", "OK"), w_bar=1.0)
        self.assertEqual(len(cli.calls), 16)
        ws = [wnorm_weight(n) for n in (2, 5, 9, 14)]
        pres = [2 / 16, 5 / 16, 9 / 16, 14 / 16]
        posts = [1.0, 0.0, 0.0, 0.0]
        g = sum(w * wnorm_normalized_gain(po, pr) for w, po, pr in zip(ws, posts, pres))
        self.assertAlmostEqual(res["wnorm_g"], g, places=12)
        self.assertAlmostEqual(res["wnorm_w"], sum(ws), places=12)
        self.assertAlmostEqual(res["score"], g - 0.14 * 0.5 * sum(ws), places=12)


if __name__ == "__main__":
    unittest.main()
