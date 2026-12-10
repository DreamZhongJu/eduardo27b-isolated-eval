"""Synthetic unit tests for T-059 Stage 1 (no real data, no GPU)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from training.t059_graph_probe import graph_probe as gp
from training.t059_graph_probe.vendor_loader import (
    VENDOR_SHA256, load_vendor, official_yaml_params, vendor_sha256,
)

SECRET = "SECRET_TEXT_MUST_NOT_LEAK_7f3a"


def turn(diag, *, think_extra="", visible="ok"):
    tail = "" if diag is None else f"\n[State] turn=1/10 | step=?/? | diag={diag} | conf=VERIFIED\n"
    return {"role": "assistant", "content": f"<think>{SECRET} {think_extra}{tail}</think>{visible} {SECRET}"}


def rec(sid, idx, diags, *, delta=0.0, leak="OK", teach="OK"):
    msgs = [{"role": "system", "content": SECRET}]
    for d in diags:
        msgs.append({"role": "user", "content": SECRET})
        msgs.append(turn(d))
    return {"source_id": sid, "dialogue_idx": idx, "problem": SECRET, "messages": msgs,
            "mean_delta_transfer": delta, "no_leak": leak, "teaching": teach,
            "tutor_turns": len(diags)}


class VendorTests(unittest.TestCase):
    def test_vendor_hash_and_yaml(self):
        self.assertEqual(vendor_sha256(), VENDOR_SHA256)
        p = official_yaml_params()
        self.assertEqual(p["gamma"], 0.10)
        self.assertEqual(p["step_advantage_w"], 1.0)
        self.assertIn("episode_advantage_w", p)
        graph, gigpo, _ = load_vendor()
        self.assertTrue(gigpo.__file__.endswith("vendor_graphgpo/core_gigpo.py"))
        self.assertTrue(graph.__file__.endswith("vendor_graphgpo/core_graph.py"))

    def test_step_advantage_matches_hand_calc(self):
        rows = [rec("P", 0, ["NO_ATTEMPT", "ON_SPINE", "CONSOLIDATED"]),
                rec("P", 1, ["NO_ATTEMPT", "NO_ATTEMPT", "SOLVED_RAW"])]
        segs = gp.build_segments(rows, Counter())
        adv = gp.step_advantages(segs, gp.D_FIXED)
        r = {"NO>ON": 10 * 0.1 ** 3, "ON>CON": 10.0, "NO>NO": 10 * 0.1 ** 6, "NO>SR": 10 * 0.1 ** 1}
        grp = np.array([r["NO>ON"], r["NO>NO"], r["NO>SR"]])
        m, s = grp.mean(), grp.std(ddof=1)
        z = lambda x: (x - m) / (s + 1e-6)  # noqa: E731
        self.assertAlmostEqual(adv[0][0], z(r["NO>ON"]), places=4)
        self.assertEqual(adv[0][1], 0.0)  # ON_SPINE anchor appears once -> single-member group
        self.assertAlmostEqual(adv[1][0], z(r["NO>NO"]), places=4)
        self.assertAlmostEqual(adv[1][1], z(r["NO>SR"]), places=4)

    def test_groups_do_not_cross_problems(self):
        rows = [rec("P", 0, ["NO_ATTEMPT", "ON_SPINE"]), rec("Q", 0, ["NO_ATTEMPT", "NO_ATTEMPT"])]
        segs = gp.build_segments(rows, Counter())
        adv = gp.step_advantages(segs, gp.D_FIXED)
        self.assertEqual(adv, [[0.0], [0.0]])
        self.assertEqual(gp.segment_scores(segs, adv), [None, None])

    def test_empirical_infinite_distance_replaced(self):
        rows = [rec("P", 0, ["NO_ATTEMPT", "SOLVED_RAW", "CONSOLIDATED"]),
                rec("P", 1, ["STALLED", "STALLED", "STALLED"])]
        d = gp.empirical_distances(gp.build_segments(rows, Counter()))
        self.assertEqual(d["CONSOLIDATED"], 0)
        self.assertEqual(d["SOLVED_RAW"], 1)
        self.assertEqual(d["NO_ATTEMPT"], 2)
        self.assertEqual(d["STALLED"], 3)  # unreachable -> d_max + 1


class ConcordanceTests(unittest.TestCase):
    def _segs(self, scores, deltas):
        segs = []
        for k in range(len(scores) // 2):
            for j in (0, 1):
                i = 2 * k + j
                segs.append({"source_id": f"p{k}", "dialogue_idx": j, "delta": deltas[i],
                             "leak_rej": False, "teach_rej": False})
        return segs

    def test_same_opposite_random(self):
        rng = np.random.default_rng(0)
        sc = list(rng.normal(size=800))
        same = gp.concordance(self._segs(sc, sc), sc.__getitem__)
        opp = gp.concordance(self._segs(sc, [-x for x in sc]), sc.__getitem__)
        rnd = gp.concordance(self._segs(sc, list(rng.normal(size=800))), sc.__getitem__)
        self.assertEqual(same["C"], 1.0)
        self.assertEqual(opp["C"], 0.0)
        self.assertLess(abs(rnd["C"] - 0.5), 0.1)
        self.assertEqual(same["n_eff"], 400)

    def test_ties_and_missing_excluded(self):
        sc = [1.0, 1.0, 2.0, 1.0, None, 1.0]
        dl = [0.1, 0.2, 0.3, 0.3, 0.1, 0.2]
        c = gp.concordance(self._segs(sc, dl), sc.__getitem__)
        self.assertEqual(c["n_eff"], 0)

    def test_gate_subset_and_verdict(self):
        sc = [2.0, 1.0] * 300
        segs = self._segs(sc, sc)
        for s in segs[:200]:
            s["leak_rej"] = True
        g = gp.concordance(segs, sc.__getitem__, require_gate_ok=True)
        self.assertEqual(g["n_eff"], 200)
        a = gp.concordance(segs, sc.__getitem__)
        self.assertEqual(gp.verdict(a, g), "GO")
        self.assertEqual(gp.verdict({"n_eff": 10}, g), "INSUFFICIENT_SAMPLE")
        self.assertEqual(gp.verdict({"n_eff": 300, "ci_lo": 0.49}, g), "NO_GO")
        self.assertEqual(gp.verdict({"n_eff": 300, "ci_lo": 0.6}, {"C": 0.5, "ci_lo": 0.4}), "NO_GO")
        self.assertEqual(gp.verdict({"n_eff": 300, "ci_lo": 0.6}, {"C": 0.55, "ci_lo": 0.45}), "CONDITIONAL")


class ParseTests(unittest.TestCase):
    def test_turn_diag_sources(self):
        self.assertEqual(gp.turn_diag("x\n[State] turn=1/10 | diag=ON_SPINE | conf=U\n"), ("ON_SPINE", "state_line"))
        self.assertEqual(gp.turn_diag("blah diag=calc_slip"), ("CALC_SLIP", "fallback"))
        self.assertEqual(gp.turn_diag("[State] diag=VERIFIED"), (None, "invalid"))
        self.assertEqual(gp.turn_diag("nothing"), (None, "none"))
        two = "[State] diag=NO_ATTEMPT\n...\n[State] diag=SOLVED_RAW\n"
        self.assertEqual(gp.turn_diag(two)[0], "SOLVED_RAW")

    def test_unknown_turns_and_exclusion(self):
        st = Counter()
        segs = gp.build_segments([
            rec("P", 0, ["NO_ATTEMPT", None, "SOLVED_RAW", "CONSOLIDATED"]),
            rec("P", 1, ["NO_ATTEMPT", None, None]),
        ], st)
        self.assertFalse(segs[0]["excluded"])
        self.assertEqual([(a, b) for _, a, b in segs[0]["steps"]], [("SOLVED_RAW", "CONSOLIDATED")])
        self.assertTrue(segs[0]["reached_goal"])
        self.assertEqual(segs[0]["first_solved_turn"], 3)
        self.assertTrue(segs[1]["excluded"])
        self.assertEqual(segs[1]["steps"], [])
        self.assertEqual(st["turns"], 7)
        self.assertEqual(st["src_none"], 3)


class CliTests(unittest.TestCase):
    def _write(self, d: Path, n_problems=900, overlap=False):
        rng = np.random.default_rng(1)
        chain = ["NO_ATTEMPT", "ON_SPINE", "SOLVED_RAW", "CONSOLIDATED"]
        rows = []
        for k in range(n_problems):
            good = chain
            bad = ["NO_ATTEMPT", "NO_ATTEMPT", "CALC_SLIP", "SOLVED_RAW"]
            dg, db = float(rng.uniform(0.1, 0.5)), float(rng.uniform(-0.3, 0.0))
            rows.append(rec(f"ds:train:{k}", 0, good, delta=dg))
            rows.append(rec(f"ds:train:{k}", 1, bad, delta=db, leak="REJECT" if k % 7 == 0 else "OK"))
        ts = d / "train_synth_b1.jsonl"
        ts.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        dev = [{"source_id": f"ds:train:{10000 + i}"} for i in range(500)]
        if overlap:
            dev[0] = {"source_id": "ds:train:3"}
        dv = d / "dev500_ids.jsonl"
        dv.write_text("".join(json.dumps(r) + "\n" for r in dev), encoding="utf-8")
        return ts, dv

    def _run(self, args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gp.main(args)
        return rc, buf.getvalue()

    def test_end_to_end_go_and_no_text_leak(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            ts, dv = self._write(d)
            out = d / "run" / "summary.json"
            rc, log = self._run(["--train-synth", str(ts), "--dev500-ids", str(dv), "--out", str(out)])
            self.assertEqual(rc, 0, log)
            self.assertIn("primary_verdict: GO", log)
            self.assertNotIn(SECRET, log)
            self.assertNotIn(SECRET, out.read_text(encoding="utf-8"))
            self.assertEqual(out.stat().st_mode & 0o777, 0o600)

    def test_dev500_overlap_stops(self):
        with tempfile.TemporaryDirectory() as t:
            ts, dv = self._write(Path(t), overlap=True)
            rc, log = self._run(["--train-synth", str(ts), "--dev500-ids", str(dv), "--out", str(Path(t) / "o.json")])
            self.assertEqual(rc, 2)
            self.assertIn("DEV500_OVERLAP_OR_COUNT", log)

    def test_row_count_stops(self):
        with tempfile.TemporaryDirectory() as t:
            ts, dv = self._write(Path(t), n_problems=899)
            rc, log = self._run(["--train-synth", str(ts), "--dev500-ids", str(dv), "--out", str(Path(t) / "o.json")])
            self.assertEqual(rc, 2)
            self.assertIn("INPUT_COUNT_MISMATCH", log)

    def test_forbidden_paths(self):
        for bad in ("/data/x/t021_bundle/a.jsonl", "/data/runs/t056_test500_cs_bsp_27b_v1/x.jsonl",
                    "/data/author494_eval/test.parquet"):
            with self.assertRaises(ValueError):
                gp.guard_paths([bad])


if __name__ == "__main__":
    unittest.main()
