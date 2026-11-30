"""Unit tests for analyze_t033_stage3.py (synthetic data, frozen modules stubbed)."""
from __future__ import annotations

import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_t033_stage3 as s3  # noqa: E402


def _ng(pre: float, post: float) -> float:
    return (post - pre) / (1.0 - pre) if post > pre else post - pre


def _counts(rng: random.Random) -> dict:
    c = rng.randrange(17)
    u = rng.randrange(17 - c)
    return {"correct": c, "unknown": u, "incorrect": 16 - c - u}


class SelfBuiltTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = random.Random(1)
        self.entries = []
        for i in range(40):
            for t in s3.TIERS:
                if t == "hard" and i == 0:
                    continue  # one source missing a tier
                pre_o = rng.randrange(17)
                self.entries.append({
                    "difficulty": t, "source_id": f"s{i}",
                    "ref_counts": {
                        "原题": {"pre": {"correct": pre_o}, "control": {"correct": rng.randrange(17)}},
                        "迁移题": {"pre": {"correct": rng.randrange(17)}, "control": {"correct": rng.randrange(17)}},
                    },
                })
        self.cnt = {a: {(e["difficulty"], e["source_id"]): {"orig": _counts(rng), "trans": _counts(rng)} for e in self.entries}
                    for a in ("route_a", "a_group", "base")}
        cnt = self.cnt
        s3.M["ib"] = types.SimpleNamespace(load_and_verify_bundle=lambda p: {"eligible": self.entries})
        s3.M["mspc"] = types.SimpleNamespace(
            _load_results_dir_counts=lambda e, root, g: cnt["route_a"] if "sb" in str(root) else cnt["a_group"],
            _load_base4b_csv_counts=lambda p, g: cnt["base"],
        )

        def _hake(pre, post):
            mp, mq = np.mean(pre), np.mean(post)
            return (mq - mp) / (1 - mp) if mq > mp else mq - mp

        s3.M["sb4"] = types.SimpleNamespace(
            normalized_gain=_ng, _hake_g=_hake, _cohens_d=lambda a, b: 0.0,
            collect_base4b_records=lambda *a, **k: ([], {"per_tier": {}, "end_reasons": {}}),
        )
        self.args = types.SimpleNamespace(bundle_dir="b", sb_dir="sb", t021_dir="t021", t019_csv="x", v3_dir="v3")

    def test_raw_main_equals_post_difference(self) -> None:
        old = s3.DRAWS
        s3.DRAWS = 300
        try:
            res = s3.selfbuilt(self.args)
        finally:
            s3.DRAWS = old
        r = res["raw_main"]["route_a-a_group"]
        tier_means = []
        for t in s3.TIERS:
            d = [(self.cnt["route_a"][k]["trans"]["correct"] - self.cnt["a_group"][k]["trans"]["correct"]) / 16
                 for k in self.cnt["route_a"] if k[0] == t]
            tier_means.append(np.mean(d))
            self.assertAlmostEqual(r["trans_by_tier"][t], np.mean(d), places=12)
        self.assertAlmostEqual(r["trans_3tier_avg"], np.mean(tier_means), places=12)
        self.assertEqual(r["trans_by_tier_n"], {"easy": 40, "medium": 40, "hard": 39})
        # R1 path agrees with formula (4) on the same data
        st = res["r1_paired"]["route_a-a_group"]["easy"]["stats"]
        pre = {e["source_id"]: e["ref_counts"]["迁移题"]["pre"]["correct"] / 16 for e in self.entries if e["difficulty"] == "easy"}
        want = np.mean([_ng(pre[k[1]], self.cnt["route_a"][k]["trans"]["correct"] / 16) - _ng(pre[k[1]], self.cnt["a_group"][k]["trans"]["correct"] / 16)
                        for k in self.cnt["route_a"] if k[0] == "easy"])
        self.assertAlmostEqual(st["diff_mean"], want, places=12)
        self.assertFalse(res["t021_reproduced"])
        arm = res["arms"]["route_a"]["trans_easy"]
        self.assertEqual(arm["n"], 40)


class DevHelperTests(unittest.TestCase):
    def test_cond_unterminated(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            dlgs = [["U", "U", "T"], ["T", "U", "U"], ["U"]]
            for k, fl in enumerate(dlgs):
                msgs = [{"role": "user", "content": "x"}]
                for f in fl:
                    msgs.append({"role": "assistant", "content": "<think>a" + ("</think>b" if f == "T" else "")})
                    msgs.append({"role": "user", "content": "y"})
                (p / f"{k}.json").write_text(json.dumps({"messages": msgs}), encoding="utf-8")
            c = s3.cond_unterminated(p)
        self.assertEqual((c["UU"], c["UT"], c["TU"], c["TT"]), (2, 1, 1, 0))
        self.assertAlmostEqual(c["p_U_given_prev_U"], 2 / 3)
        self.assertAlmostEqual(c["p_U_given_prev_T"], 1.0)
        self.assertAlmostEqual(c["p_U_first_turn"], 2 / 3)

    def test_tercile_bins(self) -> None:
        vals = [i / 16 for i in range(16)] * 3
        q1, q2, labels = s3.tercile_bins(vals)
        self.assertLess(q1, q2)
        self.assertEqual(len(labels), len(vals))
        self.assertTrue(all(v <= q1 for v, l in zip(vals, labels) if l == "low"))
        self.assertTrue(all(v > q2 for v, l in zip(vals, labels) if l == "high"))

    def test_boot_cols_nan_and_ci(self) -> None:
        old = s3.DRAWS
        s3.DRAWS = 500
        try:
            m = np.array([[1.0, np.nan], [0.0, 2.0], [1.0, 2.0], [0.0, 2.0]])
            r = s3.boot_cols(m, 7)
        finally:
            s3.DRAWS = old
        self.assertEqual(r["n"], [4, 3])
        self.assertAlmostEqual(r["cols"][1], 2.0)
        self.assertAlmostEqual(r["avg"], (0.5 + 2.0) / 2)
        self.assertLessEqual(r["cols_ci"][0][0], 0.5)
        self.assertGreaterEqual(r["cols_ci"][0][1], 0.5)


class DevSectionTests(unittest.TestCase):
    def test_dev_overlap_and_pairing(self) -> None:
        rng = random.Random(3)
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            t023 = base / "t023.jsonl"
            t023.write_text("{}\n", encoding="utf-8")
            sids = [f"src{i}" for i in range(12)]

            def paired_bootstrap(diffs, draws, seed):
                m = float(np.mean(diffs))
                return {"n": len(diffs), "mean": m, "std": 1.0, "ci95_low": m - 1, "ci95_high": m + 1, "p_gt_0": 0.5, "cohen_dz": 0.1}

            s3.M["s2a"] = types.SimpleNamespace(
                score_dialogue_from_climbs=lambda climbs, v: {"theta_full": climbs[0]},
                paired_bootstrap=paired_bootstrap,
            )
            s3.M["sds"] = types.SimpleNamespace(
                EXPECTED_T023_JSONL_SHA256=s3.sha256_file(t023),
                load_dev_problems=lambda p: [{"source_id": s, "variants": []} for s in sids],
            )
            for lbl in ("base", "a_group"):
                cd = base / "t024" / "checkpoints" / lbl
                cd.mkdir(parents=True)
                for s in sids:
                    for k in range(2):
                        (cd / f"{s}_d{k}.json").write_text(json.dumps({"source_id": s, "climbs": [rng.uniform(-1, 1)]}), encoding="utf-8")
            t035 = base / "t035"
            t035.mkdir()
            (t035 / "sample_meta.json").write_text(json.dumps({"sampled_source_ids": sids[:5] + ["other"]}), encoding="utf-8")
            with (t035 / "stage2_records.jsonl").open("w", encoding="utf-8") as f:
                for s in sids[:5]:
                    f.write(json.dumps({"model": "routeA", "source_id": s, "no_leak": "OK", "teaching": "REJECT" if s == "src0" else "OK",
                                        "num_turns": 4, "unterminated_think_turns": 1}) + "\n")
            runs = {}
            for tag in ("3a", "3b"):
                rd = base / tag
                (rd / "checkpoints" / "routeA_step100").mkdir(parents=True)
                (rd / "private_dialogues" / "routeA_step100").mkdir(parents=True)
                for s in sids:
                    for k in range(2):
                        rec = {"source_id": s, "metrics": {"k16": {"theta_hat": rng.uniform(-1, 1) if k else None},
                                                          "gated": 1, "teaching_rejected": 1, "unterminated_think_turns": 3, "teacher_turns": 4}}
                        (rd / "checkpoints" / "routeA_step100" / f"{s}_d{k}.json").write_text(json.dumps(rec), encoding="utf-8")
                runs[tag] = str(rd)
            args = types.SimpleNamespace(t023_jsonl=str(t023), t024_dir=str(base / "t024"), t035_dir=str(t035),
                                         dev3a_dir=runs["3a"], dev3b_dir=runs["3b"])
            out = s3.dev(args, base)
        self.assertFalse(out["t024_reproduced"])
        ov = out["3a"]["t035_overlap"]
        self.assertEqual((ov["n_dev_ids"], ov["n_t035_ids"], ov["n_overlap"], ov["n_overlap_by_sha256"]), (12, 6, 5, 5))
        self.assertAlmostEqual(ov["t035_routeA"]["teaching_reject"], 0.2)
        self.assertAlmostEqual(ov["t035_routeA"]["unterminated_turns"], 0.25)
        self.assertAlmostEqual(ov["t033"]["unterminated_turns"], 0.75)
        self.assertEqual(out["3a"]["route_a-base"]["n"], 12)
        self.assertNotIn("route_a-base", out["3b"])
        self.assertNotIn("src", json.dumps(out))


if __name__ == "__main__":
    unittest.main()
