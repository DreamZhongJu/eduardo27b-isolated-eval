"""T-061 Stage 0 unit tests (synthetic data, no model, no server)."""
from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import tempfile
import unittest.mock as mock
import types
import unittest
from pathlib import Path

import numpy as np

from training.a_group_pro5000 import pro5000_config as pcfg
from training.t060_student_graph import qwen4_calls as qc
from training.t060_student_graph import student_graph as sg
from training.t062_dev_power import dev_power as dp
from training.t061_graph_rl import graph_advantage as ga
from training.t061_graph_rl import hyperparams as hp
from training.t061_graph_rl import launch_config as lc
from training.t061_graph_rl import online_labels as ol
from training.t061_graph_rl import pool_build as pb
from training.t061_graph_rl import pool_guard as pg
from training.t061_graph_rl import reward_t061 as rw
from training.t061_graph_rl import stage1_empirical as sie
from training.t061_graph_rl import stage1_spines as ss
from training.t061_graph_rl import stage2_prepare as sp
from training.t061_graph_rl import stage2_t061 as s2
from training.t061_graph_rl import stage3_eval as se
from training.t061_graph_rl import verl_hook as vh

PROBLEM = "A synthetic problem statement."
GOLD = "\\boxed{3}"


def messages_for(texts):
    msgs = [{"role": "user", "content": sg.STUDENT_OPENING_TEMPLATE.format(problem=PROBLEM)}]
    for i, t in enumerate(texts):
        msgs.append({"role": "assistant", "content": f"tutor turn {i + 1}"})
        msgs.append({"role": "user", "content": t})
    return msgs


def make_seg(sid, didx, big_k, labels, solved, *, teach="OK", no_leak="OK"):
    texts = [f"attempt {i}" for i in range(len(labels))]
    msgs = messages_for(texts)
    turns = sg.student_turns(msgs)
    return sg.build_segment(
        {"source_id": sid, "dialogue_idx": didx, "no_leak": no_leak, "teaching": teach,
         "ever_solved": False, "worked_boxed_correct": False},
        spine={"steps": [f"step {i}" for i in range(big_k)]},
        labels=list(labels),
        solved=list(solved),
        tutor_before=[n for n, _ in turns],
        delta=None,
    )


def sample_segs():
    # same problem, same anchor P0 -> one group of two dialogues
    a = make_seg("p1", 0, 3, [(0, False), (1, False), (3, True)], [False, False, True])
    b = make_seg("p1", 1, 3, [(0, False), (0, False), (0, False)], [False, False, False])
    return [a, b]


class TestPromptsAndGuards(unittest.TestCase):
    def test_prompt_hash_lock(self):
        self.assertEqual(sg.PROMPT_SHA256["spine_prompt.txt"],
                         "91af3a5ff1aa880366fc7aacf2b335c72226ec85d3e873a9368acd2ccaf79815")
        self.assertEqual(sg.PROMPT_SHA256["label_prompt.txt"],
                         "ce1a235b1cd22e58875a1728c05924155383f8370569ec62d4b5d3daa00979cb")
        texts = sg.assert_prompts_intact()
        self.assertEqual(set(texts), set(sg.PROMPT_SHA256))
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "spine_prompt.txt").write_text("tampered", encoding="utf-8")
            with self.assertRaises(sg.PromptHashError):
                sg.prompt_text("spine_prompt.txt", prompt_dir=Path(td))

    def test_guard_blocks_test_sets(self):
        pg.guard_paths([Path("/x/routeA2_t035/train.parquet")])
        for bad in ("test500", "author494_eval", "t021_bundle", "t049_test", "t056_test500"):
            with self.assertRaises(ValueError):
                pg.guard_paths([Path(f"/x/{bad}/a.jsonl")])

    def test_jsonl_is_0600(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "labels.jsonl"
            qc.append_jsonl(p, {"a": 1})
            self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)


class TestLadder(unittest.TestCase):
    def test_encode_decode_roundtrip(self):
        enc = ga.encode_segment([(1, "P0/3", "P1/3"), (2, "P1/3", "CONSOLIDATED")])
        self.assertEqual(len(enc), ga.MAX_STEPS)
        self.assertEqual(ga.decode_step(enc[0]), (1, "P0/3", "P1/3"))
        self.assertEqual(ga.decode_step(enc[1]), (2, "P1/3", "CONSOLIDATED"))
        self.assertTrue(all(v == 0 for v in enc[2:]))

    def test_segment_too_long(self):
        with self.assertRaises(ga.SegmentTooLong):
            ga.encode_segment([(1, "P0/2", "SOLVED")] * (ga.MAX_STEPS + 1))

    def test_a_g_matches_t060_offline(self):
        segs = sample_segs()
        ours = ga.step_advantages_with_veto(segs, veto_mode="zero_after")
        theirs, _ = sg.advantages_and_scores(segs, sg.CONSOLIDATED)
        self.assertEqual(ours, theirs)
        rows = [{"uid": s["source_id"], "dialogue_idx": s["dialogue_idx"],
                 "steps": s["steps"], "teach_rej": False} for s in segs]
        self.assertEqual(ga.a_g_rows(rows, veto_mode="zero_after"), theirs)
        self.assertTrue(any(abs(v) > 1e-9 for v in theirs[0]))

    def test_gate_veto_zero(self):
        good = make_seg("p1", 0, 3, [(0, False), (1, False), (3, True)], [False, False, True])
        veto = make_seg("p1", 1, 3, [(3, True)], [True], teach="REJECT")
        self.assertTrue(veto["teach_rej"])
        for mode in ga.VETO_MODES:
            adv = ga.step_advantages_with_veto([good, veto], veto_mode=mode)
            self.assertEqual(adv[1], [0.0] * len(veto["steps"]))
        alone = ga.step_advantages_with_veto([good], veto_mode="exclude")[0]
        excl = ga.step_advantages_with_veto([good, veto], veto_mode="exclude")[0]
        self.assertEqual(excl, alone)          # exclude: the vetoed segment never steers the group
        after = ga.step_advantages_with_veto([good, veto], veto_mode="zero_after")[0]
        self.assertNotEqual(after, alone)      # zero_after: it does, only its own result is zeroed


class TestTokenMapping(unittest.TestCase):
    def test_w_g_zero_returns_input_object(self):
        adv = np.arange(12, dtype=np.float64).reshape(2, 6)
        out = ga.compose_token_advantages(adv, [[(0, 3)], [(0, 6)]], [[1], [1]], [[1.0], [-1.0]], 0.0)
        self.assertIs(out, adv)

    def test_tutor_turn_alignment(self):
        adv = np.zeros((1, 6))
        spans = [[(0, 2), (2, 5), (5, 6)]]
        turns = [[1, 2, 3]]
        vals = [[1.0, -1.0, 2.0]]
        out = ga.compose_token_advantages(adv, spans, turns, vals, 1.0)
        np.testing.assert_array_equal(out[0], [1.0, 1.0, -1.0, -1.0, -1.0, 2.0])

    def test_student_turn_lands_on_preceding_tutor_turn(self):
        # step t is recorded on tutor_before[t]; with one tutor turn before each student turn
        # the second student turn must move the second tutor span, never the first
        adv = np.zeros((1, 4))
        out = ga.compose_token_advantages(adv, [[(0, 2), (2, 4)]], [[1, 2]], [[0.0, 5.0]], 1.0)
        np.testing.assert_array_equal(out[0], [0.0, 0.0, 5.0, 5.0])

    def test_misaligned_turn_raises(self):
        with self.assertRaises(ga.TurnAlignmentError):
            ga.compose_token_advantages(np.zeros((1, 4)), [[(0, 4)]], [[2]], [[1.0]], 1.0)

    def test_arm_g_equals_arm_b_at_w_g_zero(self):
        scores = np.array([0.10, 0.20, 0.30, 0.20])
        adv = ((scores - scores.mean()) / (scores.std() + 1e-6))[:, None] * np.ones((4, 6))
        spans = [[(0, 6)]] * 4
        turns = [[1]] * 4
        vals = [[0.3], [-0.2], [0.5], [-0.6]]
        arm_b = adv.copy()
        arm_g = ga.compose_token_advantages(adv, spans, turns, vals, 0.0)
        self.assertIs(arm_g, adv)
        np.testing.assert_array_equal(arm_b, arm_g)
        moved = ga.compose_token_advantages(adv, spans, turns, vals, 0.5)
        self.assertFalse(np.array_equal(moved, arm_b))
        np.testing.assert_allclose(moved[0], adv[0] + 0.15)


class TestOnlineLabels(unittest.TestCase):
    def _run(self, reply, n_turns=2):
        texts = ["x \\boxed{3}", "y"] if n_turns == 2 else ["y"]
        calls = {"n": 0}

        async def chat(prompt, sampling, seed):
            calls["n"] += 1
            return reply

        grade = lambda t, g: "boxed" in t  # noqa: E731
        res = asyncio.run(ol.build_rollout_segment(
            chat=chat, grade=grade, label_tmpl="tmpl", spine_steps=["s1", "s2", "s3"],
            problem=PROBLEM, gold=GOLD, messages=messages_for(texts),
            source_id="p1", dialogue_idx=0, judge_teaching="OK", judge_no_leak="OK",
            label_concurrency=2,
        ))
        return res, calls

    def test_good_labels(self):
        res, calls = self._run('{"progress": 3, "complete_writeup": "yes"}')
        self.assertEqual(calls["n"], 2)
        self.assertFalse(res["seg"]["excluded"])
        self.assertTrue(res["seg"]["reached_consolidated"])
        self.assertEqual(res["tutor_before"], [1, 2])

    def test_label_tech_fail_two_calls_per_turn_and_binary_false(self):
        res, calls = self._run("not a label")
        self.assertEqual(calls["n"], 4)                 # first call + one retry, per turn
        self.assertEqual(res["seg"]["exclude_reason"], "label_fail")
        self.assertFalse(res["seg"]["reached_consolidated"])
        self.assertEqual(res["stats"]["label_fail"], 1)
        self.assertEqual(res["stats"]["reached_consolidated"], 0)

    def test_no_spine(self):
        res = asyncio.run(ol.build_rollout_segment(
            chat=None, grade=lambda t, g: False, label_tmpl="tmpl", spine_steps=None,
            problem=PROBLEM, gold=GOLD, messages=messages_for(["a"]),
            source_id="p1", dialogue_idx=0, judge_teaching="OK", judge_no_leak="OK",
        ))
        self.assertEqual(res["seg"]["exclude_reason"], "no_spine")
        self.assertEqual(res["stats"]["label_fail"], 0)


class TestRewardSwitch(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.spine = Path(self.td.name) / "spines.jsonl"
        rec = {"source_id": "p1", "spine_prompt_sha256": sg.PROMPT_SHA256["spine_prompt.txt"],
               "spine": {"steps": ["s1", "s2", "s3"], "final": GOLD}, "outcomes": ["ok"]}
        self.spine.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        self.calls = []

        async def fake_a2(**kwargs):
            self.calls.append(kwargs)
            return {"score": 0.25, "judge_teaching": "OK", "judge_no_leak": "OK"}

        mod = types.ModuleType("training.routeA_reward.reward_function")
        mod.route_a_reward_func = fake_a2
        pkg = types.ModuleType("training.routeA_reward")
        pkg.__path__ = []          # shadows the real package, whose __init__ pulls in eduardo
        self._saved = {k: sys.modules.get(k) for k in
                       ("training.routeA_reward", "training.routeA_reward.reward_function")}
        sys.modules["training.routeA_reward"] = pkg
        sys.modules["training.routeA_reward.reward_function"] = mod
        self.addCleanup(self._restore)

    def _restore(self):
        for key, val in self._saved.items():
            if val is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = val

    async def _chat(self, prompt, sampling, seed):
        return '{"progress": 3, "complete_writeup": "yes"}'

    def _call(self, mode):
        return asyncio.run(rw.t061_reward_func(
            "math", solution_str="x", ground_truth=None,
            extra_info={"source_id": "p1", "problem": PROBLEM, "answer": GOLD},
            messages=messages_for(["x \\boxed{3}"]),
            t061_mode=mode, t061_spine_jsonl=str(self.spine),
            t061_chat_fn=self._chat, t061_grade_fn=lambda t, g: "boxed" in t,
        ))

    def test_switch_off_is_exact_delegation(self):
        res = self._call("off")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(res, {"score": 0.25, "judge_teaching": "OK", "judge_no_leak": "OK"})
        self.assertNotIn("t061_mode", res)

    def test_arm_b_adds_binary_only(self):
        res = self._call("arm_b")
        self.assertAlmostEqual(res["score"], 0.35)
        self.assertEqual(res["t061_mode"], rw.MODES.index("arm_b"))
        self.assertEqual(res["t061_reached_consolidated"], 1)
        self.assertEqual(res["t061_n_steps"], 1)

    def test_arm_g_carries_steps(self):
        res = self._call("arm_g")
        self.assertAlmostEqual(res["score"], 0.35)
        self.assertEqual(res["t061_n_steps"], 1)
        self.assertEqual(ga.decode_step(res["t061_steps"][0]), (1, "P0/3", "CONSOLIDATED"))

    def test_label_failure_keeps_base_score(self):
        async def bad_chat(prompt, sampling, seed):
            return "nope"

        res = asyncio.run(rw.t061_reward_func(
            "math", solution_str="x", ground_truth=None,
            extra_info={"source_id": "p1", "problem": PROBLEM, "answer": GOLD},
            messages=messages_for(["x \\boxed{3}"]),
            t061_mode="arm_b", t061_spine_jsonl=str(self.spine),
            t061_chat_fn=bad_chat, t061_grade_fn=lambda t, g: "boxed" in t,
        ))
        self.assertAlmostEqual(res["score"], 0.25)
        self.assertEqual(res["t061_label_fail"], 1)
        self.assertEqual(res["t061_n_steps"], 0)


class TestLaunchConfig(unittest.TestCase):
    def _kw(self, mode):
        return dict(
            mode=mode, base=Path("/base"), work=Path("/base/runs/x"),
            ckpt_dir=Path("/base/runs/x/ckpt"), raytmp=Path("/base/runs/x/ray"),
            student_name="qwen3.5-4b-local", interaction=Path("/base/runs/x/int.yaml"),
            conv_dir=Path("/base/runs/x/conv"),
            plan={"tutor_rollout_gpu_mem_util": 0.58, "judge_replicas": 2,
                  "student_gpus": [0, 1], "judge_batch_n": True, "student_batch_n": True},
            spine_jsonl=Path("/base/runs/x/spines.jsonl"),
            label_jsonl=Path("/base/runs/x/labels.jsonl"),
        )

    def test_off_matches_pre_port_overrides(self):
        got = lc.t061_overrides(**self._kw("off"))
        want = pcfg.build_overrides(
            base=Path("/base"), work=Path("/base/runs/x"), ckpt_dir=Path("/base/runs/x/ckpt"),
            raytmp=Path("/base/runs/x/ray"), student_name="qwen3.5-4b-local",
            interaction=Path("/base/runs/x/int.yaml"),
            total_steps=hp.T061["total_steps"], save_freq=hp.T061["save_freq"],
            test_freq=hp.T061["test_freq"], tutor_gpus=4,
            optimizer_offload=True, student_concurrency=32, judge_concurrency=16,
            grader_max_concurrency=32, max_actor_ckpt_to_keep=hp.T061["keep_ckpts"],
            reward_mode="weighted_norm", data_dir=hp.DATA_DIR, theta_scale=0.25,
            ladder_num_climbs=8, lambda_leak=0.15, lambda_len=0.15, simple_total_attempts=16,
            wnorm_w_bar=4.192, norm_adv_by_std_in_grpo=True,
            tutor_rollout_gpu_mem_util=0.58, num_judge_replicas=2, num_student_replicas=2,
            judge_batch_n=True, student_batch_n=True,
            eduardo_conv_dir="/base/runs/x/conv",
        )
        self.assertEqual(got, want)

    def test_on_adds_only_t061_items(self):
        off = lc.t061_overrides(**self._kw("off"))
        on = lc.t061_overrides(**self._kw("arm_g"))
        def base(seq):
            return [x for x in seq if "t061" not in x and "val_before_train" not in x
                    and not x.startswith("vars.judge_model_name=")]

        self.assertEqual(base(on), base(off))
        last = [x for x in on if x.startswith("vars.judge_model_name=")][-1]
        self.assertEqual(last, "vars.judge_model_name=judge-local")
        self.assertIn("trainer.val_before_train=true", on)
        self.assertIn("custom_reward_function.path=pkg://training.t061_graph_rl.reward_t061", on)
        self.assertIn("custom_reward_function.name=t061_reward_func", on)
        self.assertEqual(on[-1], "+custom_reward_function.reward_kwargs.t061_label_concurrency=4")
        arm_b = lc.t061_overrides(**self._kw("arm_b"))
        self.assertIn("+custom_reward_function.reward_kwargs.t061_w_g=0.0", arm_b)


class TestPoolGuard(unittest.TestCase):
    def test_disjoint_ok(self):
        rep = pg.guard_all(train_ids={"a", "b"}, dev500_ids={"c"}, dev100_ids={"d"})
        self.assertEqual(rep["train_dev500"]["n_common"], 0)

    def test_overlap_detected(self):
        with self.assertRaises(pg.PoolOverlapError):
            pg.check_disjoint({"a", "b"}, {"b", "c"}, label_a="train", label_b="dev500")
        with self.assertRaises(pg.PoolOverlapError):
            pg.guard_all(train_ids={"a"}, dev500_ids={"a"}, dev100_ids={"z"})

    def test_guard_all_reports_every_pair_before_raising(self):
        with self.assertRaises(pg.PoolOverlapError) as ctx:
            pg.guard_all(train_ids={"a", "b"}, dev500_ids={"b"}, dev100_ids={"c"})
        self.assertIn("train_dev500=1", str(ctx.exception))
        self.assertEqual(pg.overlap_counts({"a", "b"}, {"b"})["n_common"], 1)
        rep = pg.guard_all(train_ids={"a", "b", "c"}, dev500_ids={"d"}, dev100_ids={"e"})
        self.assertEqual((rep["pool_minus_dev500"], rep["pool_minus_dev500_dev100"]), (3, 3))

    def test_jsonl_ids(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ids.jsonl"
            p.write_text('{"source_id": "x"}\n"y"\n', encoding="utf-8")
            self.assertEqual(pg.load_jsonl_ids(p), {"x", "y"})


class TestStage3(unittest.TestCase):
    def _rows(self, per_problem=4):
        rows = []
        for arm, base in (("S0", 0.00), ("B40", 0.01), ("G40", 0.05)):
            for p in ("p1", "p2", "p3"):
                for d in range(per_problem):
                    val = base if d == 0 else 0.0       # only the first segment carries the arm signal
                    rows.append({"arm": arm, "source_id": p, "dialogue_idx": d,
                                 "wnorm_g_over_w": val, "author_transfer_g": val})
        return rows

    def test_k_is_a_parameter(self):
        rows = self._rows()
        d1 = se.paired_delta(rows, "G40", "B40", "self", 1)
        d4 = se.paired_delta(rows, "G40", "B40", "self", 4)
        self.assertEqual(d1["k"], 1)
        self.assertEqual(d4["k"], 4)
        self.assertAlmostEqual(d1["delta"], 0.05 - 0.01)
        self.assertAlmostEqual(d4["delta"], (0.05 - 0.01) / 4)
        self.assertEqual(d1["n"], 3)

    def test_matches_t062_formula(self):
        rows = self._rows()
        for k in (1, 4):
            for a, b in (("G40", "B40"), ("G40", "S0"), ("B40", "S0")):
                got = se.paired_delta(rows, a, b, "self", k)
                segs = se.select_segments(rows, k)
                va, ca = se._arrays(segs, a, "self")
                vb, cb = se._arrays(segs, b, "self")
                common, ma, mb = dp.paired_problem_means(va, ca, vb, cb)
                boot = dp.bootstrap_paired_delta(ma, mb, int(common.size))
                self.assertEqual(got["lo"], boot["lo"])
                self.assertEqual(got["hi"], boot["hi"])
                self.assertAlmostEqual(got["delta"], float(np.mean(ma - mb)))

    def test_verdicts(self):
        self.assertEqual(se.verdict({"n": 5, "lo": 0.001, "hi": 0.2, "delta": 0.05}), "useful")
        self.assertEqual(se.verdict({"n": 5, "lo": -0.01, "hi": 0.2, "delta": 0.05}),
                         "direction_not_significant")
        self.assertEqual(se.verdict({"n": 5, "lo": -0.2, "hi": 0.01, "delta": 0.005}), "dead")
        self.assertEqual(se.verdict({"n": 5, "lo": -0.2, "hi": -0.01, "delta": -0.05}), "dead_negative")
        self.assertEqual(se.verdict({"n": 0}), "no_data")


class TestVerlHook(unittest.TestCase):
    def _payload(self):
        steps0 = ga.encode_segment([(1, "P0/3", "P1/3"), (2, "P1/3", "CONSOLIDATED")])
        steps1 = ga.encode_segment([(1, "P0/3", "SOLVED")])
        return {
            "t061_n_steps": np.array([2, 1]),
            "t061_steps": np.array([steps0, steps1]),
            "t061_teach_rej": np.array([0, 0]),
            "uid": np.array(["p1", "p1"], dtype=object),
        }

    def test_applies_only_to_tutor_spans(self):
        batch = {"advantages": np.zeros((2, 6)),
                 "response_mask": np.array([[1, 1, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0]])}
        rep = vh.apply_graph_term(batch, self._payload(), w_g=1.0)
        self.assertEqual(rep["applied"], 2)
        self.assertEqual(rep["span_mismatch"], 0)
        self.assertTrue(any(abs(v) > 1e-12 for v in batch["advantages"][0]))
        self.assertGreater(rep["a_g_nonzero"], 0)
        # masked-out observation tokens stay untouched
        self.assertTrue(all(batch["advantages"][i, j] == 0.0 for i in range(2)
                            for j in range(6) if batch["response_mask"][i, j] == 0))

    def test_span_mismatch_counted_not_fatal(self):
        batch = {"advantages": np.zeros((2, 6)),
                 "response_mask": np.array([[1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0]])}
        rep = vh.apply_graph_term(batch, self._payload(), w_g=1.0, max_mismatch_share=1.0)
        self.assertEqual(rep["span_mismatch"], 1)
        self.assertEqual(rep["applied"], 1)
        np.testing.assert_array_equal(batch["advantages"][0], np.zeros(6))
        with self.assertRaises(ga.TurnAlignmentError):
            vh.apply_graph_term({"advantages": np.zeros((2, 6)),
                                 "response_mask": np.array([[1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0]])},
                                self._payload(), w_g=1.0, strict=True)

    def test_label_fail_stop_line(self):
        n = 200
        base = {"t061_n_steps": np.zeros(n, dtype=np.int64),
                "t061_steps": np.zeros((n, ga.MAX_STEPS), dtype=np.int64)}
        one = np.zeros(n, dtype=np.int64)
        one[:2] = 1                      # 2/200 = 1.0 %, not above the line
        over = one.copy()
        over[:3] = 1                     # 1.5 %
        self.assertEqual(vh.check_step_health(dict(base, t061_label_fail=one))["stop"], 0)
        with self.assertRaises(vh.StopLine):
            vh.check_step_health(dict(base, t061_label_fail=over))
        soft = vh.check_step_health(dict(base, t061_label_fail=over), strict=False)
        self.assertEqual(soft["stop"], 1)
        self.assertEqual(soft["label_fail"], 3)

    def test_stop_line_on_nan_advantages(self):
        payload = {"t061_n_steps": np.array([1, 1]), "t061_steps": np.zeros((2, ga.MAX_STEPS),
                                                                            dtype=np.int64)}
        with self.assertRaises(vh.StopLine):
            vh.check_step_health(payload, {"advantages": np.array([[np.nan, 0.0], [0.0, 0.0]])})
        self.assertEqual(vh.check_step_health(payload, {"advantages": np.zeros((2, 2))})["stop"], 0)

    def test_health_absent_payload(self):
        self.assertEqual(vh.step_health({}), {"samples": 0, "present": 0})
        self.assertEqual(vh.check_step_health({})["stop"], 0)

    def test_hook_edits_the_returned_dataproto(self):
        class Proto:
            def __init__(self, batch, non):
                self.batch = batch
                self.non_tensor_batch = non

        payload = self._payload()
        mask = np.array([[1, 1, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0]])

        class Fake:
            @staticmethod
            def compute_advantage(data, **kw):
                return Proto({"advantages": np.zeros((2, 6)), "response_mask": mask}, payload)

        before = Fake.compute_advantage
        self.assertTrue(vh.install_advantage_hook(Fake, enabled=True, w_g=1.0))
        inp = Proto({"advantages": np.zeros((2, 6))}, payload)
        out = Fake.compute_advantage(inp)
        self.assertIsNot(out, inp)
        self.assertTrue(any(abs(v) > 1e-12 for v in out.batch["advantages"][0]))
        np.testing.assert_array_equal(inp.batch["advantages"], np.zeros((2, 6)))
        vh.uninstall_advantage_hook(Fake, before)

    def test_switch_off_leaves_trainer_untouched(self):
        class Fake:
            @staticmethod
            def compute_advantage(data, **kw):
                return None

        fake = Fake()
        before = Fake.compute_advantage
        self.assertFalse(vh.install_advantage_hook(Fake, enabled=False, w_g=0.5))
        self.assertIs(Fake.compute_advantage, before)
        self.assertTrue(vh.install_advantage_hook(Fake, enabled=True, w_g=0.5))
        self.assertIsNot(Fake.compute_advantage, before)
        vh.uninstall_advantage_hook(Fake, before)
        self.assertIs(Fake.compute_advantage, before)


class TestPoolBuild(unittest.TestCase):
    def _ids(self):
        train = {f"s{i:04d}" for i in range(pb.RAW_EXPECTED)}
        ordered = sorted(train)
        i = 0
        t041 = set(ordered[i:i + pb.T041_EXPECTED]); i += pb.T041_EXPECTED
        ngram = {ordered[i]}; i += 1
        dev500 = set(ordered[i:i + pb.DEV500_EXPECTED])
        return train, t041, ngram, dev500

    def test_build_pool_1389(self):
        train, t041, ngram, dev500 = self._ids()
        pool, rep = pb.build_pool(train, t041, ngram, dev500, {"dev1"})
        self.assertEqual(len(pool), pb.POOL_EXPECTED)
        self.assertEqual((rep["clean"], rep["pool"]), (1889, 1389))
        self.assertFalse(set(pool) & (dev500 | ngram | t041))

    def test_build_pool_rejects_wrong_arithmetic(self):
        train, t041, ngram, dev500 = self._ids()
        with self.assertRaises(pb.PoolProvenanceError):
            pb.build_pool(train, set(list(t041)[:4]), ngram, dev500, {"dev1"})
        with self.assertRaises(pb.PoolProvenanceError):
            pb.build_pool(train, t041, set(), dev500, {"dev1"})
        with self.assertRaises(pb.PoolProvenanceError):
            pb.build_pool(train, t041, ngram, dev500 | {sorted(ngram)[0]}, {"dev1"})
        with self.assertRaises(pb.PoolProvenanceError):
            pb.build_pool(train, t041, ngram, dev500, {"dev1", sorted(train)[-1]})
        with self.assertRaises(pb.PoolProvenanceError):
            pb.build_pool(train | {"extra"}, t041, ngram, dev500, {"dev1"})

    def test_t041_reader_both_shapes(self):
        rec = {
            "selfbuilt": {"D_our_train": {"orig": [
                {"matched_refs": [{"row_refs": [["s1", "x"], ["s2", "y"]]}]}]}},
            "author494": {"D_our_all": {"orig": [
                {"matched_refs": [{"row_refs": [["Dtr:s3", "z"]]}]}]}},
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.json"
            p.write_text(json.dumps(rec), encoding="utf-8")
            self.assertEqual(pb.load_t041_excluded(p, expected_count=3), {"s1", "s2", "s3"})
            with self.assertRaises(pb.PoolProvenanceError):
                pb.load_t041_excluded(p, expected_count=5)

    def test_scan_ngram_numbers(self):
        text = "the quick brown fox jumps over the lazy dog"
        dropped, jac = pb.scan_ngram([("a", text), ("b", "totally different words here")],
                                     [("v1", text)])
        self.assertEqual(dropped, ["a"])
        self.assertGreaterEqual(jac["max_dropped"], 0.999)
        self.assertLess(jac["max_kept"], 0.8)

    def test_find_ngram_drop(self):
        text = "the quick brown fox jumps over the lazy dog"
        val = [("v1", text)]
        self.assertEqual(pb.find_ngram_drop([("a", text), ("b", "totally different words here")], val), ["a"])
        self.assertEqual(pb.find_ngram_drop([("b", "totally different words here")], val), [])
        self.assertGreaterEqual(pb.jaccard_5gram(text, text), 0.999)

    def test_w2_counts(self):
        self.assertEqual(pb.assert_w2_counts(dict(pb.W2_EXPECTED)), pb.W2_EXPECTED)
        self.assertEqual(pb.assert_w2_counts({}), {})
        with self.assertRaises(pb.PoolProvenanceError):
            pb.assert_w2_counts({"clean_train_count": 1888})

    def test_main_recompute_path_end_to_end(self):
        train = {f"s{i:04d}" for i in range(pb.RAW_EXPECTED)}
        ordered = sorted(train)
        t041 = set(ordered[:5])
        ngram_id = ordered[5]
        dev500 = set(ordered[6:6 + pb.DEV500_EXPECTED])
        t053 = set(ordered[900:900 + pb.T053_EXPECTED])
        train_problems = [("v-dup", "the quick brown fox jumps over the lazy dog")]
        val_problems = [("v-dup", "the quick brown fox jumps over the lazy dog")]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with mock.patch.object(pb.pg, "load_parquet_source_ids", side_effect=[train, {"dev1"}]),                  mock.patch.object(pb.pg, "load_jsonl_ids",
                                   side_effect=lambda p: dev500 if "dev500" in str(p) else t053),                  mock.patch.object(pb, "load_t041_excluded", return_value=t041),                  mock.patch.object(pb, "load_problems",
                                   side_effect=lambda p: train_problems if "train" in str(p) else val_problems),                  mock.patch.object(pb, "scan_ngram", return_value=([ngram_id], {"max_dropped": 0.8, "max_kept": 0.4})),                  mock.patch.object(pb, "filter_parquet_rows", return_value=pb.POOL_EXPECTED),                  mock.patch.object(pb, "write_ids_0600"), mock.patch.object(pb, "_write_json_0600"),                  mock.patch.object(pb, "_free_gib", return_value=1.0):
                rc = pb.main(["--base", str(d), "--run-dir", str(d / "run"),
                              "--train-parquet", str(d / "train.parquet"),
                              "--val-parquet", str(d / "val.parquet"),
                              "--dev500-ids", str(d / "dev500.jsonl"),
                              "--t053-jsonl", str(d / "t053.jsonl"),
                              "--w2-summary", str(d / "none.json"),
                              "--allow-ngram-recompute"])
        self.assertEqual(rc, 0)

    def test_w2_recorded_counts(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "w2.json"
            p.write_text(json.dumps({"a": {"clean_train_count": 1889,
                                           "nested": [{"t041_excluded_count": 5}]}}),
                         encoding="utf-8")
            self.assertEqual(pb.w2_recorded_counts(p),
                             {"clean_train_count": 1889, "t041_excluded_count": 5})


class TestStage2Prepare(unittest.TestCase):
    def test_spine_ids_keeps_only_ok(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 's.jsonl'
            ok = {'source_id': 'a', 'spine_prompt_sha256': sg.PROMPT_SHA256['spine_prompt.txt'],
                  'spine': {'steps': ['s1', 's2']}}
            bad = {'source_id': 'b', 'spine_prompt_sha256': sg.PROMPT_SHA256['spine_prompt.txt'],
                   'spine': None}
            p.write_text(chr(10).join([json.dumps(ok), json.dumps(bad)]) + chr(10), encoding='utf-8')
            self.assertEqual(sp.spine_ids(p), {'a'})
            p.write_text(json.dumps(dict(ok, spine_prompt_sha256='deadbeef')) + chr(10), encoding='utf-8')
            with self.assertRaises(pb.PoolProvenanceError):
                sp.spine_ids(p)

    def test_prepare_count_guard(self):
        with mock.patch.object(sp, 'spine_ids', return_value={'a', 'b'}), mock.patch.object(sp.pg, 'load_parquet_source_ids', return_value=set()), mock.patch.object(sp.pg, 'load_jsonl_ids', return_value=set()):
            with self.assertRaises(pb.PoolProvenanceError):
                sp.prepare(spines=Path('x'), pool_parquet=Path('y'), val_parquet=Path('z'),
                           dev500_ids=Path('w'), out_parquet=Path('o'))

class TestStage1Empirical(unittest.TestCase):
    def _rows(self):
        base = {"step": 1, "teach_rej": 0}
        return [dict(base, uid="p1", didx=0, tutor=[1, 2], anchor=["P0/3", "P1/3"],
                     **{"next": ["P1/3", "CONSOLIDATED"]}, a_g=[0.0, 0.0]),
                dict(base, uid="p1", didx=1, tutor=[1], anchor=["P0/3"],
                     **{"next": ["P0/3"]}, a_g=[0.0])]

    def test_to_segments(self):
        segs = sie.to_segments(self._rows())
        self.assertEqual(segs[0]["steps"], [(1, "P0/3", "P1/3"), (2, "P1/3", "CONSOLIDATED")])
        self.assertEqual(segs[1]["source_id"], "p1")

    def test_compare_empirical(self):
        res = sie.compare(self._rows())
        self.assertEqual(res["segments"], 2)
        self.assertEqual(res["steps"], 3)
        self.assertGreaterEqual(res["edges_observed"], 2)
        self.assertIn("CONSOLIDATED", res["dist_empirical"])
        self.assertEqual(res["dist_empirical"]["CONSOLIDATED"], 0.0)
        self.assertLessEqual(res["nodes_missing_in_empirical_graph"], 8)


class TestStage2Entry(unittest.TestCase):
    def test_layout_and_cmds(self):
        rep = s2.layout_report()
        self.assertEqual((rep["judge_tp"], rep["student_tp"], rep["tutor_tp"]), (2, 1, 1))
        self.assertEqual(rep["judge_gpus"], [[4, 5], [6, 7]])
        j = s2.qwen4_judge_cmd(Path("py"), 1234)
        self.assertIn("--tensor-parallel-size", j)
        self.assertEqual(j[j.index("--tensor-parallel-size") + 1], "2")
        self.assertEqual(j[j.index("--served-model-name") + 1], s2.QWEN4_SERVED)
        st = s2.student_cmd(Path("py"), 1235, served="s", access_cfg=Path("a.yaml"))
        self.assertIn("--enable-sleep-mode", st)
        self.assertEqual(st[st.index("--tensor-parallel-size") + 1], "1")

    def test_parse_step_seconds(self):
        log = chr(10).join(['step:1 ... timing_s/step: 1234.5', 'step:2 timing_s/step: 987.25', ''])
        self.assertEqual(s2.parse_step_seconds(log), [1234.5, 987.25])

    def test_env_extras(self):
        e = s2.env_extras(work=Path("/r/smoke_arm_b"), plan=s2.full_layout(),
                          ctrl_urls=["http://a", "http://b"])
        self.assertEqual(e["PRO5000_STUDENT_CTRL_URLS"], "http://a,http://b")
        self.assertEqual(e["PRO5000_WNORM_W_BAR"], "4.192")
        self.assertEqual(e["PRO5000_NORM_ADV_BY_STD"], "1")

    def test_advantage_and_sidecar_readers(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "a.jsonl").write_text(chr(10).join([
                json.dumps({"advantage": {"a_g_steps": 3, "a_g_nonzero": 2, "span_mismatch": 0,
                                          "teach_rej": 1, "applied": 4, "samples": 4},
                            "health": {"label_fail": 0, "stop": 0}}),
                json.dumps({"advantage": {"a_g_steps": 0, "a_g_nonzero": 0, "span_mismatch": 1,
                                          "teach_rej": 0, "applied": 3, "samples": 4},
                            "health": {"label_fail": 2, "stop": 1}}),
            ]) + chr(10), encoding="utf-8")
            rep = s2.advantage_report(d / "a.jsonl")
            self.assertEqual((rep["lines"], rep["a_g_steps"], rep["span_mismatch"],
                              rep["label_fail"], rep["stop"]), (2, 3, 1, 2, 1))
            (d / "l.jsonl").write_text(chr(10).join([
                json.dumps({"t061_n_label_calls": 4, "t061_label_fail": 0}),
                json.dumps({"t061_n_label_calls": 3, "t061_label_fail": 1}),
            ]) + chr(10), encoding="utf-8")
            lab = s2.label_sidecar(d / "l.jsonl")
            self.assertEqual((lab["label_calls"], lab["label_fail"]), (7, 1))
            self.assertAlmostEqual(lab["label_fail_share"], 0.5)


class TestStage1Spines(unittest.TestCase):
    def test_spine_stats(self):
        recs = {"a": {"spine": {"steps": ["x"] * 3}, "outcomes": ["ok"]},
                "b": {"spine": None, "outcomes": ["wrong_answer", "api_error"]}}
        st = ss.spine_stats(recs, ["a", "b", "c"])
        self.assertEqual((st["problems"], st["calls"], st["dropped"]), (2, 3, 1))
        self.assertAlmostEqual(st["drop_rate"], 0.5)
        self.assertEqual(st["missing"], 1)
        self.assertEqual(st["outcomes"], {"ok": 1, "wrong_answer": 1, "api_error": 1})

    def test_prompts_and_vendor_locked(self):
        got = ss.check_prompts_and_vendor()
        self.assertEqual(got["spine_prompt.txt"], sg.PROMPT_SHA256["spine_prompt.txt"])
        self.assertEqual(got["label_prompt.txt"], sg.PROMPT_SHA256["label_prompt.txt"])


if __name__ == "__main__":
    unittest.main()



class TestStage2FormalAdditions(unittest.TestCase):
    def test_arm_b_dumps_without_touching_advantages(self):
        import tempfile
        from training.t061_graph_rl import graph_advantage as ga
        from training.t061_graph_rl import verl_hook as vh
        with tempfile.TemporaryDirectory() as td:
            dump = Path(td) / "segs.jsonl"
            adv = np.array([[1.5, 2.5, 0.0, 0.0], [-0.5, 0.25, 0.0, 0.0]], dtype=np.float32)
            orig = adv.copy()
            mask = np.array([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=np.int32)
            s0 = ga.encode_step(1, "P0/3", "P1/3")
            s1 = ga.encode_step(1, "P0/3", "P0/3")
            ntb = {
                "uid": np.array(["p1", "p1"], dtype=object),
                "t061_n_steps": np.array([1, 1], dtype=np.int32),
                "t061_steps": np.array([[s0, 0], [s1, 0]], dtype=np.int64),
                "t061_teach_rej": np.array([0, 0], dtype=np.int32),
            }
            rep = vh.apply_graph_term({"advantages": adv, "response_mask": mask}, ntb, w_g=0.0, dump_path=dump)
            self.assertEqual(rep, {"present": 0, "applied": 0, "w_g": 0.0})
            self.assertTrue(np.array_equal(adv, orig))
            lines = dump.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)

    def test_empirical_dual_goal_defined_and_undefined(self):
        from training.t061_graph_rl import stage1_empirical as se
        rows = [
            {"step": 1, "uid": "p1", "didx": 0, "tutor": [1, 2], "anchor": ["P0/3", "P1/3"], "next": ["P1/3", "SOLVED"], "teach_rej": 0, "a_g": [0.1, 0.2]},
            {"step": 1, "uid": "p1", "didx": 1, "tutor": [1, 2], "anchor": ["P0/3", "P0/3"], "next": ["P0/3", "P1/3"], "teach_rej": 0, "a_g": [-0.1, 0.0]},
        ]
        res = se.compare_multi(rows, goals=("CONSOLIDATED", "SOLVED"))
        self.assertEqual(res["CONSOLIDATED"]["status"], "undefined")
        self.assertIsNone(res["CONSOLIDATED"]["corr"])
        self.assertEqual(res["SOLVED"]["status"], "ok")
        self.assertIn("SOLVED", res["SOLVED"]["dist_empirical"])
        self.assertEqual(res["SOLVED"]["dist_empirical"]["SOLVED"], 0.0)


class TestStage3ConvAndEval(unittest.TestCase):
    def test_stage2_conv_fix_survives_finalize_unlink(self):
        import sys, tempfile, time
        edu = Path.home() / "项目/数学迁移/代码与工作树/EduardoRL_A组源码_20261117"
        if edu.is_dir() and str(edu) not in sys.path:
            sys.path.insert(0, str(edu))
        from training.routeA_reward import reward_function as rf
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            t0 = time.monotonic_ns()
            rf._emit_conversation_row(
                {"score": 0.1, "judge_no_leak": "OK", "judge_teaching": "OK"},
                msgs=[{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
                mode="weighted_norm", split="val", source_id="p0",
                extra_info={"step": 0}, posttest_variants=[], conv_dir_arg=cdir,
            )
            t1 = time.monotonic_ns()
            s0 = rf.finalize_conversation_step(cdir, start_ns=t0, end_ns=t1, step=0, split="val")
            self.assertEqual(s0["step_rows"], 1)
            t2 = time.monotonic_ns()
            rf._emit_conversation_row(
                {"score": 0.2, "judge_no_leak": "OK", "judge_teaching": "OK"},
                msgs=[{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}],
                mode="weighted_norm", split="train", source_id="p1",
                extra_info={"step": 1}, posttest_variants=[], conv_dir_arg=cdir,
            )
            t3 = time.monotonic_ns()
            s1 = rf.finalize_conversation_step(cdir, start_ns=t2, end_ns=t3, step=1, split="train")
            self.assertEqual(s1["step_rows"], 1)
            self.assertTrue((cdir / "val_step_0000.jsonl").is_file())
            self.assertTrue((cdir / "step_0001.jsonl").is_file())

    def test_stage3_all_three_checkpoints_persist_n_times_4_times_3(self):
        import asyncio, tempfile
        from training.t061_graph_rl import stage3_runner as sr
        from training.t061_graph_rl import stage3_eval as s3e
        with tempfile.TemporaryDirectory() as td:
            conv_path = Path(td) / "conversations_stage3.jsonl"
            probs = [{"source_id": f"dev_{i}"} for i in range(2)]
            async def fake_eval(arm, prob, didx):
                rec = {
                    "arm": arm,
                    "source_id": prob["source_id"],
                    "dialogue_idx": didx,
                    "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                    "posttest_variants": [{"variant_id": "v0", "p_pre": 0.2, "p_post": 0.5}],
                    "gates": {"no_leak": "OK", "teaching": "OK", "leak_rej": 0, "teach_rej": 0},
                    "wnorm_g_over_w": 0.25 if arm == "G40" else 0.15,
                    "wnorm_valid": True,
                    "author_transfer_g": 0.10,
                    "author_transfer_valid": True,
                    "finish_reason": "eoc" if didx < 3 else "token_budget",
                    "ever_solved": didx < 3,
                    "worked_boxed_correct": didx < 2,
                }
                return rec, 5, 0
            stats = asyncio.run(
                sr.run_all_dialogues(problems=probs, k=4, arms=("S0", "B40", "G40"),
                                     conv_path=conv_path, eval_one_fn=fake_eval, max_concurrency=6)
            )
            self.assertEqual(stats["total_lines"], 2 * 4 * 3)
            self.assertEqual(stats["by_arm"], {"S0": 8, "B40": 8, "G40": 8})
            rows = s3e.load_records(conv_path)
            self.assertEqual(len(rows), 24)
            t2 = s3e.run_t062_task2(rows)
            self.assertEqual(t2["B40"]["n_segs"], 8)
            self.assertEqual(t2["G40"]["n_segs"], 8)
            self.assertIn("union", t2["G40"]["overlap"])

    def test_stage3_tightened_verdict_1214(self):
        from training.t061_graph_rl import stage3_eval as s3e
        self.assertEqual(s3e.tightened_verdict({"n": 500, "lo": 0.01, "hi": 0.05}, False), "useful")
        self.assertEqual(s3e.tightened_verdict({"n": 500, "lo": 0.01, "hi": 0.05}, True), "close_graphgpo_rl")
        self.assertEqual(s3e.tightened_verdict({"n": 500, "lo": -0.01, "hi": 0.05}, False), "close_graphgpo_rl")
