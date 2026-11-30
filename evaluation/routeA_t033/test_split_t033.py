"""Unit tests for analyze_author494_split_t033.py (synthetic data only)."""
from __future__ import annotations

import csv
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_author494_split_t033 as sp  # noqa: E402

K = 16


def _rec(ridx: int, pre_t: float, pre_s: float, c_t: int, c_s: int, end: str, n_blank: int) -> dict:
    return {
        "row_index": ridx,
        "pre_solve_rate_transfer": pre_t,
        "pre_solve_rate": pre_s,
        "post_solve_transfer": c_t / K,
        "post_solve_same": c_s / K,
        "delta_transfer": sp.pg.normalized_gain(pre_t, c_t / K),
        "delta_same": sp.pg.normalized_gain(pre_s, c_s / K),
        "end_reason": end,
        "num_teacher_turns": 4,
        "num_blanked_teacher_turns": n_blank,
        "thinking_tokens": [100.0, 200.0],
    }


def _doc(recs: list[dict]) -> dict:
    n = len(recs)
    return {
        "args": {"num_student_attempts": K},
        "metrics": {
            "delta_transfer": sum(r["delta_transfer"] for r in recs) / n,
            "delta_same": sum(r["delta_same"] for r in recs) / n,
            "token_budget_truncated_rate": sum(r["end_reason"] == "token_budget" for r in recs) / n,
            "thinking_tokens_avg_per_turn": 150.0,
        },
        "conversations": recs,
    }


class SplitTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = random.Random(0)
        self.n = 60
        self.pres = [(rng.randrange(17) / K, rng.randrange(17) / K) for _ in range(self.n)]
        ends = sp.END_REASONS
        self.ra = [
            _rec(i, pt, ps, rng.randrange(17), rng.randrange(17), ends[i % 3], i % 4)
            for i, (pt, ps) in enumerate(self.pres)
        ]
        self.ag = [
            _rec(i, pt, ps, rng.randrange(17), rng.randrange(17), ends[(i + 1) % 3], 0)
            for i, (pt, ps) in enumerate(self.pres)
        ]

    def _write(self, tmp: Path) -> tuple[Path, Path, Path]:
        ra_dir = tmp / "runs" / "t033_stage2_author494_x"
        ra_dir.mkdir(parents=True)
        ra_doc = _doc(self.ra)
        (ra_dir / "transfer_eval_x.json").write_text(json.dumps(ra_doc), encoding="utf-8")
        (ra_dir / "author494_summary.json").write_text(
            json.dumps({"result_json": "transfer_eval_x.json", "metrics": ra_doc["metrics"]}), encoding="utf-8"
        )
        ag_json = tmp / "ag.json"
        ag_json.write_text(json.dumps(_doc(self.ag)), encoding="utf-8")
        t018 = tmp / "t018_bundle" / "t018_per_problem.csv"
        t018.parent.mkdir()
        with t018.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "row_index", "pre_solve_rate", "pre_solve_rate_transfer", "post_same_correct",
                    "post_same_total", "post_transfer_correct", "post_transfer_total",
                    "is_truncated", "has_blanked_turn",
                ],
            )
            w.writeheader()
            for i, (pt, ps) in enumerate(self.pres):
                w.writerow({
                    "row_index": i, "pre_solve_rate": ps, "pre_solve_rate_transfer": pt,
                    "post_same_correct": 3, "post_same_total": K, "post_transfer_correct": 2,
                    "post_transfer_total": K, "is_truncated": int(i % 5 == 0), "has_blanked_turn": 1,
                })
        return ra_dir, ag_json, t018

    def _run(self, tmp: Path) -> dict:
        ra_dir, ag_json, t018 = self._write(tmp)
        old_pub, old_ag = sp.T020_PUBLISHED, sp.T020_AGROUP_DELTAS
        ag_m = _doc(self.ag)["metrics"]
        sp.T020_AGROUP_DELTAS = {k: ag_m[k] for k in ("delta_transfer", "delta_same")}
        try:
            args = sp.argparse.Namespace(
                base=str(tmp), routea_dir=None, agroup_json=str(ag_json), t018_csv=None, out_dir=str(tmp / "o")
            )
            return sp.run(args)
        finally:
            sp.T020_PUBLISHED, sp.T020_AGROUP_DELTAS = old_pub, old_ag

    def test_splits_add_up_and_match_direct_paired_gain(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            rep = self._run(Path(d))
        overall = rep["route_a_minus_a_group"]["author494_transfer"]["stats"]["diff_mean"]
        direct = sum(r["delta_transfer"] for r in self.ra) / self.n - sum(r["delta_transfer"] for r in self.ag) / self.n
        self.assertAlmostEqual(overall, direct, places=12)
        for table in (rep["split_by_end_reason"], rep["split_by_blank_turns"]):
            self.assertEqual(sum(c["n"] for c in table), self.n)
            self.assertAlmostEqual(sum(c.get("contrib_dt", 0.0) for c in table), overall, places=12)
        labels = [c["label"] for c in rep["split_by_blank_turns"]]
        self.assertEqual(labels, ["0", "1", "ge2"])
        counts = {c["label"]: c["n"] for c in rep["split_by_blank_turns"]}
        self.assertEqual(counts, {"0": 15, "1": 15, "ge2": 30})
        self.assertEqual(rep["diagnostics"]["route_a"]["end_reasons"]["token_budget"], 20)
        self.assertAlmostEqual(rep["diagnostics"]["base_t018"]["token_budget_rate"], 12 / 60)

    def test_output_has_no_row_ids(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            rep = self._run(Path(d))
        text = "\n".join(sp.machine_lines(rep))
        self.assertNotIn("row_index", text)
        self.assertNotIn("unit_id", json.dumps(rep))

    def test_pre_mismatch_raises(self) -> None:
        self.ag[3]["pre_solve_rate_transfer"] = (self.ag[3]["pre_solve_rate_transfer"] + 0.5) % 1.0
        self.ag[3]["delta_transfer"] = sp.pg.normalized_gain(
            self.ag[3]["pre_solve_rate_transfer"], self.ag[3]["post_solve_transfer"]
        )
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            self._run(Path(d))

    def test_delta_not_formula4_raises(self) -> None:
        self.ra[0]["delta_transfer"] += 0.01
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            self._run(Path(d))

    def test_blank_bucket(self) -> None:
        self.assertEqual([sp.blank_bucket(x) for x in (0, 1, 2, 7)], ["0", "1", "ge2", "ge2"])


if __name__ == "__main__":
    unittest.main()
