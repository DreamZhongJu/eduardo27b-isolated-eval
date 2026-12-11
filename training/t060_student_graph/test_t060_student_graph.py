"""Synthetic unit tests for T-060 Stage 0 (no real data, no GPU, no model server, no math-verify)."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from training.t059_graph_probe import graph_probe as gp
from training.t059_graph_probe.vendor_loader import VENDOR_SHA256, load_vendor, vendor_sha256
from training.t060_student_graph import qwen4_calls as qc
from training.t060_student_graph import split_analysis, stage1
from training.t060_student_graph import student_graph as sg

SECRET = "SECRET_TEXT_MUST_NOT_LEAK_60c1"
_BOX = re.compile(r"\\boxed\{([^{}]*)\}")


def fake_grade(text: str, gold: str) -> bool:
    m = _BOX.findall(text or "")
    return bool(m) and m[-1] == gold


def seg(sid, didx, big_k, labels, solved, *, delta=0.0, leak="OK", teach="OK", **kw):
    rec = {"source_id": sid, "dialogue_idx": didx, "no_leak": leak, "teaching": teach, **kw}
    spine = {"steps": [f"s{i}" for i in range(big_k)], "final": "\\boxed{1}"}
    return sg.build_segment(rec, spine=spine, labels=labels, solved=solved,
                            tutor_before=list(range(1, len(solved) + 1)), delta=delta)


# ------------------------------------------------------------------ 1. vendored code + hand-built graph

class VendorAndGraphTests(unittest.TestCase):
    def test_vendor_hash_unchanged(self):
        self.assertEqual(vendor_sha256(), VENDOR_SHA256)
        graph, gigpo, _ = load_vendor()
        self.assertTrue(graph.__file__.endswith("t059_graph_probe/vendor_graphgpo/core_graph.py"))
        self.assertTrue(gigpo.__file__.endswith("t059_graph_probe/vendor_graphgpo/core_gigpo.py"))

    def test_distances(self):
        self.assertEqual(sg.node_distance(3), {"CONSOLIDATED": 0, "SOLVED": 1, "P0/3": 4, "P1/3": 3, "P2/3": 2})
        self.assertEqual(sg.node_distance(2, endpoint=sg.SOLVED), {"SOLVED": 0, "P0/2": 2, "P1/2": 1})

    def test_hand_graph_k3_selfloop_single_group_never_reaching_goal(self):
        a = seg("P", 0, 3, [(1, False), (3, True)], [False, True])          # P0 -> P1 -> CONS
        b = seg("P", 1, 3, [(0, False), (2, False), (1, False)], [False] * 3)  # P0 -> P0 -> P2 -> P2 (never goal)
        self.assertEqual([s[1:] for s in a["steps"]], [("P0/3", "P1/3"), ("P1/3", "CONSOLIDATED")])
        self.assertEqual([s[1:] for s in b["steps"]], [("P0/3", "P0/3"), ("P0/3", "P2/3"), ("P2/3", "P2/3")])
        adv, sc = sg.advantages_and_scores([a, b])
        r = lambda d: 10 * 0.1 ** d  # noqa: E731  vendored: 10 * gamma ** d(s')
        grp = np.array([r(3), r(4), r(2)])                 # anchor P0/3: a1, b1 (self-loop), b2
        z = lambda x: (x - grp.mean()) / (grp.std(ddof=1) + 1e-6)  # noqa: E731
        self.assertAlmostEqual(adv[0][0], z(r(3)), places=4)
        self.assertEqual(adv[0][1], 0.0)                   # anchor P1/3 once -> single-member group
        self.assertAlmostEqual(adv[1][0], z(r(4)), places=4)
        self.assertAlmostEqual(adv[1][1], z(r(2)), places=4)
        self.assertEqual(adv[1][2], 0.0)                   # anchor P2/3 once
        self.assertAlmostEqual(sc[1], float(np.mean([z(r(4)), z(r(2)), 0.0])), places=4)
        self.assertFalse(b["reached_solved"] or b["reached_consolidated"])

    def test_groups_do_not_cross_problems(self):
        a = seg("P", 0, 2, [(1, False)], [False])
        b = seg("Q", 0, 2, [(0, False)], [False])
        adv, sc = sg.advantages_and_scores([a, b])
        self.assertEqual(adv, [[0.0], [0.0]])
        self.assertEqual(sc, [None, None])


# ------------------------------------------------------------------ 2. monotone progress, SOLVED only from grading

class ProgressTests(unittest.TestCase):
    def test_monotone_regression_is_self_loop(self):
        self.assertEqual(sg.node_path(4, [(2, False), (1, False), (0, False), (3, False)], [False] * 4),
                         ["P0/4", "P2/4", "P2/4", "P2/4", "P3/4"])

    def test_solved_only_from_grade(self):
        # label claims everything done and a full write-up, but the answer is wrong -> capped at P_{K-1}
        self.assertEqual(sg.node_path(3, [(3, True)], [False]), ["P0/3", "P2/3"])
        self.assertEqual(sg.node_path(3, [(0, False)], [True]), ["P0/3", "SOLVED"])
        self.assertEqual(sg.node_path(3, [(0, True)], [True]), ["P0/3", "CONSOLIDATED"])
        self.assertEqual(sg.node_path(3, [(0, True), (0, False)], [True, False]),
                         ["P0/3", "CONSOLIDATED", "CONSOLIDATED"])
        s = seg("P", 0, 3, [(3, True), (3, True)], [False, False])
        self.assertFalse(s["reached_solved"])
        self.assertIsNone(s["first_solved_turn"])

    def test_student_turns_skip_opener(self):
        msgs = [{"role": "user", "content": sg.STUDENT_OPENING_TEMPLATE.format(problem=SECRET)},
                {"role": "assistant", "content": "t1"}, {"role": "user", "content": "s1"},
                {"role": "assistant", "content": "t2"}, {"role": "user", "content": "s2"},
                {"role": "assistant", "content": "t3"}]
        self.assertEqual(sg.student_turns(msgs), [(1, "s1"), (2, "s2")])
        self.assertTrue(sg.opening_matches(msgs, SECRET))
        self.assertFalse(sg.opening_matches(msgs[1:], SECRET))

    def test_parse_label(self):
        self.assertEqual(sg.parse_label('{"progress": 2, "complete_writeup": "yes"}', 3), (2, True))
        self.assertEqual(sg.parse_label('x {"progress": 0, "complete_writeup": "No"}', 3), (0, False))
        for bad in ('{"progress": 4, "complete_writeup": "no"}', '{"progress": "2", "complete_writeup": "no"}',
                    '{"progress": true, "complete_writeup": "no"}', '{"progress": 1, "complete_writeup": "maybe"}',
                    "no json", '{"progress": 1'):
            self.assertIsNone(sg.parse_label(bad, 3), bad)

    def test_label_failure_excludes_segment(self):
        s = seg("P", 0, 3, [(1, False), None], [False, False])
        self.assertTrue(s["excluded"])
        self.assertEqual(s["exclude_reason"], "label_fail")
        self.assertEqual(s["steps"], [])


# ------------------------------------------------------------------ 3. spine check (+ label retry)

def scripted_chat(replies):
    it = iter(replies)

    async def chat(prompt, sampling, seed):
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r
    return chat


GOOD3 = "STEP 1: a\nSTEP 2: b\nSTEP 3: c\nFINAL ANSWER: \\boxed{7}"


class SpineTests(unittest.TestCase):
    def _gen(self, replies):
        return asyncio.run(qc.gen_spine(scripted_chat(replies), "P: <<PROBLEM>>", SECRET, "7", fake_grade))

    def test_wrong_answer_four_times_dropped(self):
        r = self._gen([GOOD3.replace("{7}", "{8}")] * 4)
        self.assertIsNone(r["spine"])
        self.assertEqual(r["outcomes"], ["wrong_answer"] * 4)

    def test_accept_on_second_try(self):
        r = self._gen([GOOD3.replace("{7}", "{8}"), GOOD3])
        self.assertEqual(r["spine"]["steps"], ["a", "b", "c"])
        self.assertEqual(r["outcomes"], ["wrong_answer", "ok"])

    def test_malformed_and_api_error(self):
        one = "STEP 1: a\nFINAL ANSWER: \\boxed{7}"
        five = "\n".join(f"STEP {i}: x" for i in range(1, 6)) + "\nFINAL ANSWER: \\boxed{7}"
        gap = "STEP 1: a\nSTEP 3: c\nFINAL ANSWER: \\boxed{7}"
        nobox = "STEP 1: a\nSTEP 2: b\nFINAL ANSWER: 7"
        r = self._gen([one, five, gap, RuntimeError("boom")])
        self.assertIsNone(r["spine"])
        self.assertEqual(r["outcomes"], ["unparsable"] * 3 + ["api_error"])
        self.assertIsNone(sg.parse_spine(nobox))

    def test_label_retry_once_then_tech_failure(self):
        lt = lambda rs: asyncio.run(qc.label_turn(scripted_chat(rs), "<<K>> <<SPINE>> <<STUDENT_TURNS>>",  # noqa: E731
                                                  SECRET, ["a", "b"], ["t1"]))
        self.assertEqual(lt(["junk", '{"progress": 1, "complete_writeup": "no"}']),
                         {"label": [1, False], "outcomes": ["invalid", "ok"]})
        self.assertEqual(lt(["junk", "junk"]), {"label": None, "outcomes": ["invalid", "invalid"]})

    def test_label_prompt_single_pass_fill(self):
        out = sg.render_label_prompt("<<PROBLEM>>|<<K>>|<<SPINE>>|<<STUDENT_TURNS>>", "x <<K>>", ["a", "b"], ["u"])
        self.assertEqual(out, "x <<K>>|2|STEP 1: a\nSTEP 2: b|[Student turn 1]\nu")


# ------------------------------------------------------------------ 4. concordance + verdict

class ConcordanceTests(unittest.TestCase):
    def _segs(self, n_per, n_prob):
        segs = []
        for k in range(n_prob):
            for j in range(n_per):
                segs.append({"source_id": f"p{k}", "dialogue_idx": j, "delta": None,
                             "wnorm_g_over_w": None, "leak_rej": False, "teach_rej": False})
        return segs

    def test_pair_same_opposite_random(self):
        rng = np.random.default_rng(0)
        sc = list(rng.normal(size=800))
        for name, dl, want in (("same", sc, 1.0), ("opp", [-x for x in sc], 0.0)):
            segs = self._segs(2, 400)
            for s, d in zip(segs, dl):
                s["delta"] = d
            self.assertEqual(gp.concordance(segs, sc.__getitem__)["C"], want, name)
        segs = self._segs(2, 400)
        for s, d in zip(segs, rng.normal(size=800)):
            s["delta"] = float(d)
        self.assertLess(abs(gp.concordance(segs, sc.__getitem__)["C"] - 0.5), 0.1)

    def test_four_segment_problem_concordance(self):
        rng = np.random.default_rng(1)
        sc = list(rng.normal(size=400))
        segs = self._segs(4, 100)
        for s, v in zip(segs, sc):
            s["wnorm_g_over_w"] = v
        c = sg.problem_pair_concordance(segs, sc.__getitem__, "wnorm_g_over_w")
        self.assertEqual((c["C"], c["n_problems"], c["n_pairs"]), (1.0, 100, 600))
        for s, v in zip(segs, sc):
            s["wnorm_g_over_w"] = -v
        self.assertEqual(sg.problem_pair_concordance(segs, sc.__getitem__, "wnorm_g_over_w")["C"], 0.0)
        for s in segs:
            s["wnorm_g_over_w"] = float(rng.normal())
        self.assertLess(abs(sg.problem_pair_concordance(segs, sc.__getitem__, "wnorm_g_over_w")["C"] - 0.5), 0.1)

    def test_ties_not_counted(self):
        segs = self._segs(4, 1)
        for s, v in zip(segs, (0.1, 0.1, 0.2, 0.3)):
            s["wnorm_g_over_w"] = v
        sc = [1.0, 2.0, 2.0, None]
        c = sg.problem_pair_concordance(segs, sc.__getitem__, "wnorm_g_over_w")
        self.assertEqual((c["n_pairs"], c["C"]), (1, 1.0))  # only (0,2): (0,1) metric tie, (1,2) score tie, 3 None

    def test_verdict_branches(self):
        self.assertEqual(gp.verdict({"n_eff": 199}, {}), "INSUFFICIENT_SAMPLE")
        self.assertEqual(gp.verdict({"n_eff": 300, "ci_lo": 0.6}, {"C": 0.7, "ci_lo": 0.55}), "GO")
        self.assertEqual(gp.verdict({"n_eff": 300, "ci_lo": 0.6}, {"C": 0.55, "ci_lo": 0.45}), "CONDITIONAL")
        self.assertEqual(gp.verdict({"n_eff": 300, "ci_lo": 0.5}, {"C": 0.7, "ci_lo": 0.6}), "NO_GO")
        self.assertEqual(gp.verdict({"n_eff": 300, "ci_lo": 0.6}, {"C": 0.5, "ci_lo": 0.4}), "NO_GO")


# ------------------------------------------------------------------ synthetic inputs for 5 / 6

def _problem(sid):
    return f"{SECRET} problem {sid} end"


def write_inputs(d: Path, *, overlap=False, n_train=900):
    import pandas as pd

    def opener(sid):
        return {"role": "user", "content": sg.STUDENT_OPENING_TEMPLATE.format(problem=_problem(sid))}

    def msgs(sid, student):
        m = [opener(sid)]
        for t in student:
            m += [{"role": "assistant", "content": f"{SECRET} tutor"}, {"role": "user", "content": t}]
        return m

    def good(sid, gold):
        return [f"{SECRET} step", f"{SECRET} \\boxed{{{gold}}} FULL"]

    bad = [f"{SECRET} a", f"{SECRET} b", f"{SECRET} \\boxed{{wrong}}"]
    rng = np.random.default_rng(3)
    train, tpq = [], []
    for k in range(n_train):
        sid, gold = f"ds:train:{k}", f"G{k}"
        tpq.append({"extra_info": json.dumps({"source_id": sid, "problem": _problem(sid), "answer": gold})})
        base = {"source_id": sid, "problem": _problem(sid), "teaching": "OK", "tutor_turns": 3}
        train.append({**base, "dialogue_idx": 0, "messages": msgs(sid, good(sid, gold)), "no_leak": "OK",
                      "ever_solved": True, "worked_boxed_correct": True,
                      "mean_delta_transfer": float(rng.uniform(0.1, 0.5))})
        train.append({**base, "dialogue_idx": 1, "messages": msgs(sid, bad),
                      "no_leak": "REJECT" if k % 7 == 0 else "OK", "ever_solved": False,
                      "worked_boxed_correct": False, "mean_delta_transfer": float(rng.uniform(-0.3, 0.0))})
    dev, vpq = [], []
    for k in range(100):
        sid, gold = f"ds:val:{k}", f"V{k}"
        vpq.append({"extra_info": json.dumps({"source_id": sid, "problem": _problem(sid), "answer": gold})})
        for j in range(4):
            ok = j < 2
            for arm in (sg.SFT_ARM, "C7_edu27b"):
                dev.append({"arm_id": arm, "source_id": sid, "dialogue_idx": j,
                            "messages": msgs(sid, good(sid, gold) if ok else bad),
                            "ever_solved": ok, "worked_boxed_correct": ok, "no_leak": "OK", "teaching": "OK",
                            "wnorm_g_over_w": 0.3 + 0.01 * j if ok else -0.1 - 0.01 * j,
                            "author_transfer_g": 0.5 if ok else 0.1 + 0.01 * j})
    dev500 = [{"source_id": f"ds:train:{10000 + i}"} for i in range(500)]
    if overlap:
        dev500[0] = {"source_id": "ds:train:3"}
    p = {k: d / f"{k}" for k in ("train.jsonl", "dev.jsonl", "dev500.jsonl", "train.parquet", "val.parquet")}
    for name, rows in (("train.jsonl", train), ("dev.jsonl", dev), ("dev500.jsonl", dev500)):
        p[name].write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    pd.DataFrame(tpq).to_parquet(p["train.parquet"])
    pd.DataFrame(vpq).to_parquet(p["val.parquet"])
    return p


def rewrite_jsonl(path: Path, fn):
    rows = [fn(json.loads(ln)) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_fake_qwen4(gold_by_sid):
    async def chat(prompt, sampling, seed):
        if "[Student turn " not in prompt:
            sid = re.search(r"problem (\S+) end", prompt).group(1)
            k = int(sid.rsplit(":", 1)[1])
            ans = "nope" if k % 50 == 0 else gold_by_sid[sid]
            return f"STEP 1: {SECRET}\nSTEP 2: x\nSTEP 3: y\nFINAL ANSWER: \\boxed{{{ans}}}"
        sid = re.search(r"problem (\S+) end", prompt).group(1)
        turns = prompt.count("[Student turn ")
        if int(sid.rsplit(":", 1)[1]) % 20 == 1 and sampling["temperature"] == 0.0 and turns == 1:
            return f"{SECRET} not json"
        last = prompt.rsplit("[Student turn ", 1)[1]
        return json.dumps({"progress": min(turns, 3), "complete_writeup": "yes" if "FULL" in last else "no"})
    return chat


class Stage1Tests(unittest.TestCase):
    def _args(self, p, run):
        return ["--train-synth", str(p["train.jsonl"]), "--dev100", str(p["dev.jsonl"]),
                "--dev500-ids", str(p["dev500.jsonl"]), "--train-parquet", str(p["train.parquet"]),
                "--val-parquet", str(p["val.parquet"]),
                "--train-parquet-sha256", gp.sha256_file(p["train.parquet"]),
                "--val-parquet-sha256", gp.sha256_file(p["val.parquet"]),
                "--run-dir", str(run), "--concurrency", "16"]

    def _run(self, args, gold):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = stage1.run(args, chat=make_fake_qwen4(gold), grade=fake_grade, check_versions=False)
        return rc, buf.getvalue()

    @staticmethod
    def _gold():
        g = {f"ds:train:{k}": f"G{k}" for k in range(900)}
        g.update({f"ds:val:{k}": f"V{k}" for k in range(100)})
        return g

    # ---- 5. prompt hash, test-set path guard, dev-500 overlap
    def test_prompt_hash_mismatch_stops(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for n in sg.PROMPT_SHA256:
                shutil.copy(sg.HERE / n, d / n)
            self.assertEqual(set(sg.assert_prompts_intact(d)), set(sg.PROMPT_SHA256))
            (d / "label_prompt.txt").write_text((d / "label_prompt.txt").read_text(encoding="utf-8") + " ",
                                                encoding="utf-8")
            with self.assertRaises(sg.PromptHashError):
                sg.assert_prompts_intact(d)
            p = write_inputs(d, n_train=3)
            bad = dict(sg.PROMPT_SHA256, **{"spine_prompt.txt": "0" * 64})
            with mock.patch.object(sg, "PROMPT_SHA256", bad):
                rc, log = self._run(self._args(p, d / "run"), self._gold())
            self.assertEqual(rc, 2)
            self.assertIn("status: T060_STAGE1_PROMPT_HASH_MISMATCH", log)
            self.assertFalse((d / "run" / "spines.jsonl").exists())

    def test_forbidden_test_paths(self):
        for bad in ("/data/x/t021_bundle/a.jsonl", "/data/runs/t056_test500_cs_bsp_27b_v1/x.jsonl",
                    "/data/author494_eval/test.parquet", "/data/runs/t049_test_sw_v1/x.jsonl"):
            with self.assertRaises(ValueError):
                gp.guard_paths([bad])
        with tempfile.TemporaryDirectory() as t:
            p = write_inputs(Path(t), n_train=3)
            with self.assertRaises(ValueError):
                self._run(self._args(p, Path(t) / "t056_test500" / "run"), self._gold())

    def test_dev500_overlap_stops_before_any_call(self):
        with tempfile.TemporaryDirectory() as t:
            p = write_inputs(Path(t), overlap=True)
            rc, log = self._run(self._args(p, Path(t) / "run"), self._gold())
            self.assertEqual(rc, 2)
            self.assertIn("DEV500_OVERLAP_OR_COUNT", log)
            self.assertIn("status: T060_STAGE1_STOP_PRECHECK", log)
            self.assertIn("calls: 0", log)

    # ---- 6. end to end on synthetic data: zero-text sentinel, 0600, verdict
    def test_end_to_end_go_and_no_text_leak(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            p = write_inputs(d)
            # kit-v2: CONSOLIDATED vs worked_boxed_correct is report-only, so a full mismatch must not stop
            rewrite_jsonl(p["train.jsonl"], lambda r: dict(r, worked_boxed_correct=False))
            run = d / "run"
            rc, log = self._run(self._args(p, run), self._gold())
            self.assertEqual(rc, 0, log[-3000:])
            self.assertIn("status: T060_STAGE1_DONE", log)
            self.assertIn("verdict: GO", log)
            self.assertIn("dropped_train=18/900", log)
            self.assertIn("train_rule_vs_ever_solved: 1.0000", log)
            summ = json.loads((run / "t060_stage1_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summ["solved_gate"]["train"]["n"], 1800)
            self.assertEqual(summ["train"]["excluded"]["no_spine"], 36)
            sc = summ["train"]["self_check"]
            self.assertEqual(sc["label_hi_given_rule_correct"], 1.0)
            self.assertEqual(sc["rule_correct_turns"], 882)
            self.assertEqual(sc["solved_vs_ever_solved"], 1.0)
            self.assertEqual(sc["consolidated_vs_worked_boxed"], 0.5)
            self.assertEqual(summ["stop"], [])
            self.assertGreater(summ["label"]["first_call_invalid"], 0)
            self.assertEqual(summ["label"]["tech_fail"], 0)
            self.assertEqual(summ["dev"]["n_segments"], 400)
            self.assertEqual(summ["dev"]["descriptive"]["wnorm_g_over_w"]["graph"]["C"], 1.0)
            for f in ("t060_stage1_summary.json", "spines.jsonl", "labels.jsonl", "student_turn_grades.json"):
                self.assertEqual((run / f).stat().st_mode & 0o777, 0o600, f)
                if f.endswith("summary.json"):
                    self.assertNotIn(SECRET, (run / f).read_text(encoding="utf-8"))
            self.assertEqual(run.stat().st_mode & 0o777, 0o700)
            self.assertNotIn(SECRET, log)
            self.assertNotIn("ds:train:", log)
            self.assertNotIn("ds:train:", (run / "t060_stage1_summary.json").read_text(encoding="utf-8"))
            # resume: a second run makes no new model calls and gives the same numbers
            n_lab = len((run / "labels.jsonl").read_text(encoding="utf-8").splitlines())
            rc2, log2 = self._run(self._args(p, run), self._gold())
            self.assertEqual(rc2, 0)
            self.assertEqual(n_lab, len((run / "labels.jsonl").read_text(encoding="utf-8").splitlines()))
            self.assertIn("graded_now=0 ", log2)
            grab = lambda s: [ln for ln in s.splitlines() if ln.startswith(("C_all", "n_eff"))]  # noqa: E731
            self.assertEqual(grab(log), grab(log2))

    # ---- 7. kit-v2 (review round 1): CPU SOLVED gate before any model call; label gate vs the rule grader
    def _small(self, d: Path, n_train=20):
        p = write_inputs(d, n_train=n_train)
        patches = [mock.patch.object(sg, "EXPECTED_TRAIN_ROWS", 2 * n_train),
                   mock.patch.object(sg, "EXPECTED_TRAIN_PROBLEMS", n_train)]
        for m in patches:
            m.start()
            self.addCleanup(m.stop)
        return p

    def test_precheck_only_makes_no_model_call(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            p = self._small(d)
            run = d / "run"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = stage1.run(self._args(p, run) + ["--precheck-only"], chat=None, grade=fake_grade,
                                check_versions=False)
            log = buf.getvalue()
            self.assertEqual(rc, 0, log[-2000:])
            self.assertIn("status: T060_PRECHECK_OK", log)
            self.assertIn("calls: 0", log)
            self.assertIn("train_solved_gate: n=40 no_student_turn=0 rule_vs_ever_solved=1.0000", log)
            self.assertFalse((run / "spines.jsonl").exists())
            self.assertEqual((run / "student_turn_grades.json").stat().st_mode & 0o777, 0o600)
            self.assertNotIn(SECRET, log)

    def test_solved_gate_stops_before_any_call(self):
        def boom(*_a, **_k):
            raise AssertionError("model called before the SOLVED gate")

        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            p = self._small(d)
            # every failed train dialogue claims ever_solved: 20/40 agree -> 0.5 < 0.85
            rewrite_jsonl(p["train.jsonl"], lambda r: dict(r, ever_solved=True))
            for extra in ([], ["--precheck-only"]):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = stage1.run(self._args(p, d / "run") + extra, chat=boom, grade=fake_grade,
                                    check_versions=False)
                log = buf.getvalue()
                self.assertEqual(rc, 2, log[-2000:])
                self.assertIn("status: T060_STAGE1_STOP_SOLVED_GATE", log)
                self.assertIn("stop_reasons: SOLVED_GATE_TRAIN", log)
                self.assertIn("mismatch_b_boxed_rule_wrong=20 ", log)
                self.assertFalse((d / "run" / "spines.jsonl").exists())

    def test_solved_precheck_mismatch_kinds(self):
        rows = [({"ever_solved": True}, ["no box"], [False]),
                ({"ever_solved": True}, ["\\boxed{x}"], [False]),
                ({"ever_solved": False}, ["\\boxed{G}"], [True]),
                ({"ever_solved": True}, ["\\boxed{G}"], [True]),
                ({"ever_solved": True}, [], [])]
        v = sg.solved_precheck(rows)
        self.assertEqual((v["n"], v["no_student_turn"]), (4, 1))
        self.assertEqual(v["rule_vs_ever_solved"], 0.25)
        self.assertEqual((v["mismatch_a_no_boxed"], v["mismatch_b_boxed_rule_wrong"],
                          v["mismatch_c_rule_correct_record_not"]), (1, 1, 1))

    def test_label_gate_counts_and_stop(self):
        segs = [seg("p", 0, 3, [(0, False), (3, True)], [False, True]),   # rule-correct, progress 3 >= K-1
                seg("p", 1, 3, [(1, False)], [True]),                     # rule-correct, progress 1 < K-1
                seg("q", 0, 3, [(3, False)], [False]),                    # progress K, rule wrong
                seg("q", 1, 3, [(3, False), None], [True, True])]         # label failure: not counted
        v = sg.self_check(segs)
        self.assertEqual((v["n"], v["rule_correct_turns"], v["label_full_turns"]), (3, 2, 2))
        self.assertEqual(v["label_hi_given_rule_correct"], 0.5)
        self.assertEqual(v["rule_wrong_given_label_full"], 0.5)
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            p = self._small(d)
            base = make_fake_qwen4(self._gold())

            async def low(prompt, sampling, seed):
                out = await base(prompt, sampling, seed)
                return out if "[Student turn " not in prompt else out.replace('"progress": 2', '"progress": 0')

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = stage1.run(self._args(p, d / "run"), chat=low, grade=fake_grade, check_versions=False)
            log = buf.getvalue()
            self.assertEqual(rc, 2, log[-2000:])
            self.assertIn("LABEL_GATE_TRAIN", log)
            self.assertIn("LABEL_GATE_DEV", log)
            self.assertIn("train_label_gate: rule_correct_turns=", log)

    # ---- 8. kit-v3: post-hoc split (reproduces Stage 1 exactly, no model call)
    def _split(self, p, run):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = split_analysis.main(["--train-synth", str(p["train.jsonl"]), "--dev100", str(p["dev.jsonl"]),
                                      "--run-dir", str(run)])
        return rc, buf.getvalue()

    def test_split_reproduces_stage1_and_classes(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            p = self._small(d, n_train=30)

            def both_reach(r):   # k % 3 == 0: the failed dialogue becomes a slower complete write-up
                k = int(r["source_id"].rsplit(":", 1)[1])
                if r["dialogue_idx"] != 1 or k % 3:
                    return r
                m = [{"role": "user", "content": sg.STUDENT_OPENING_TEMPLATE.format(problem=_problem(r["source_id"]))}]
                for s in (f"{SECRET} s1", f"{SECRET} s2", f"{SECRET} \\boxed{{G{k}}} FULL"):
                    m += [{"role": "assistant", "content": "tutor"}, {"role": "user", "content": s}]
                return dict(r, messages=m, ever_solved=True, worked_boxed_correct=True)

            rewrite_jsonl(p["train.jsonl"], both_reach)
            run = d / "run"
            rc, log = self._run(self._args(p, run), self._gold())
            self.assertEqual(rc, 0, log[-2000:])
            rc, log = self._split(p, run)
            self.assertEqual(rc, 0, log[-2000:])
            self.assertIn("repro_matches_stage1_summary: True", log)
            self.assertIn("status: T060_SPLIT_DONE", log)
            self.assertIn("model_calls: 0", log)
            self.assertNotIn(SECRET, log)
            out = run / "t060_split_summary.json"
            self.assertEqual(out.stat().st_mode & 0o777, 0o600)
            res = json.loads(out.read_text(encoding="utf-8"))
            tc = res["train"]["cons"]
            # k = 0 has no spine; k = 3..27 step 3 -> both reach (9); the other 20 problems differ
            self.assertEqual(tc["same_both"]["all"]["n_eff"], 9)
            self.assertEqual(tc["same_none"]["all"]["n_eff"], 0)
            self.assertEqual(tc["same"]["all"]["n_eff"], 9)
            self.assertEqual(tc["diff"]["all"]["n_eff"], 20)
            self.assertEqual(tc["diff_graph_picks_reached"], {"n": 20, "share": 1.0})
            dc = res["dev"]["cons"]["wnorm_g_over_w"]
            self.assertEqual(dc["same"]["n_pairs"], 0)      # identical paths inside each class tie
            self.assertEqual(dc["diff"]["C"], 1.0)
            self.assertIn(res["reading"], ("PATH_SIGNAL_BEYOND_BINARY", "NO_SIGNAL_BEYOND_BINARY"))
            # a summary that does not match the rebuilt segments stops the split
            sp = run / "t060_stage1_summary.json"
            s = json.loads(sp.read_text(encoding="utf-8"))
            s["train"]["primary"]["all"]["C"] = 0.123
            sp.write_text(json.dumps(s), encoding="utf-8")
            rc, log = self._split(p, run)
            self.assertEqual(rc, 2)
            self.assertIn("status: T060_SPLIT_STOP_REPRO_MISMATCH", log)


if __name__ == "__main__":
    unittest.main()
