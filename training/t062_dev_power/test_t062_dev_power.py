"""T-062 stage-0 unit tests (synthetic data only, CPU only).

Card groups (card v2):
  1. variance components / ICC vs the analytic solution, incl. the k=1/2/4 half-width formula,
     plus a rho = 0.8 correlated-arms set where the paired formula matches the bootstrap and
     the v1 independent-arms formula comes out clearly too wide (counter-example assertion)
  2. group statistics and the by-problem bootstrap (10,000 draws, seed 42) vs the analytic
     solution; A/A split of one arm gives sigma2_{b,d} ~ 0; task-3 subset segment counts match
     the synthetic data
  3. zero-text-leak sentinel (markers never reach stdout / log / JSON; outputs are 0600)
  4. missing-field stop line: exit and name the missing field, never skip silently
"""
from __future__ import annotations

import io
import json
import math
import os
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

try:
    from . import dev_power as dp
    from . import stage1
except ImportError:  # pragma: no cover - direct execution fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import dev_power as dp  # type: ignore
    import stage1  # type: ignore


MARKERS = (
    "FAKE_PROBLEM_TEXT_SENTINEL_0001",
    "FAKE_ANSWER_TEXT_SENTINEL_0002",
    "FAKE_DIALOGUE_TEXT_SENTINEL_0003",
    "FAKE_STUDENT_TURN_SENTINEL_0004",
)


def make_records(
    n_problems: int = 100,
    k: int = 4,
    seed: int = 7,
    drop_fields: tuple[str, ...] = (),
    arm_field: str = "arm_id",
) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for arm in dp.EXPECTED_ARMS:
        shift = 0.16 if arm == "CS-BSP-27B-SFT" else 0.13
        for p in range(n_problems):
            b_self = rng.normal(0.0, 0.05)
            b_auth = rng.normal(0.0, 0.08)
            for s in range(k):
                rec = {
                    arm_field: arm,
                    "problem_id": f"dev_{p:04d}",
                    "dialogue_idx": s,
                    "wnorm_g_over_w": float(shift + b_self + rng.normal(0.0, 0.03)),
                    "author_transfer_g": float(0.2 + b_auth + rng.normal(0.0, 0.05)),
                    "wnorm_valid": True,
                    "author_transfer_valid": True,
                    "ever_solved": bool(rng.random() < 0.9),
                    "worked_boxed_correct": bool(rng.random() < 0.8),
                    "teach_rej": bool(rng.random() < 0.08),
                    "leak_rej": bool(rng.random() < 0.03),
                    "token_budget_stop": bool(rng.random() < 0.07),
                    "student_tokens_before_solve": float(rng.normal(400.0, 120.0)),
                    "problem_text": MARKERS[0] + " " + "x" * 40,
                    "answer_text": MARKERS[1],
                    "dialogue_text": MARKERS[2] + " " + "y" * 40,
                    "student_turns": [MARKERS[3], "z" * 30],
                }
                for name in drop_fields:
                    rec.pop(name, None)
                rows.append(rec)
    return rows


def write_jsonl(rows: list[dict], path: Path) -> Path:
    with path.open("w", encoding="utf-8") as fh:
        for rec in rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


class TestVarianceComponents(unittest.TestCase):
    """Card group 1."""

    def test_components_match_closed_form_on_exact_data(self) -> None:
        d, a = 2.0, 1.0
        mus = [10.0 + d, 10.0, 10.0 - d]
        resid = [a, -a, a, -a]
        values, codes = [], []
        for i, mu in enumerate(mus):
            for r in resid:
                values.append(mu + r)
                codes.append(i)
        comp = dp.variance_components(np.array(values), np.array(codes))
        msb_expected = 4.0 * (d**2 + 0.0 + d**2) / 2.0  # k * sum(mu_i - grand)^2 / (n - 1)
        msw_expected = 3 * 4.0 * a**2 / (3 * 3)  # sum resid^2 / (N - n)
        sb_expected = (msb_expected - msw_expected) / 4.0
        sw_expected = msw_expected
        icc_expected = sb_expected / (sb_expected + sw_expected)
        self.assertAlmostEqual(comp["msb"], msb_expected, places=12)
        self.assertAlmostEqual(comp["msw"], msw_expected, places=12)
        self.assertAlmostEqual(comp["sigma2_b"], sb_expected, places=12)
        self.assertAlmostEqual(comp["sigma2_w"], sw_expected, places=12)
        self.assertAlmostEqual(comp["icc"], icc_expected, places=12)
        self.assertAlmostEqual(comp["n0"], 4.0, places=12)

    def test_components_unbiased_on_simulated_data(self) -> None:
        rng = np.random.default_rng(42)
        n, k, sb, sw = 4000, 4, 0.04, 0.01
        b = rng.normal(0.0, math.sqrt(sb), size=n)
        values = (b[:, None] + rng.normal(0.0, math.sqrt(sw), size=(n, k))).ravel()
        codes = np.repeat(np.arange(n), k)
        comp = dp.variance_components(values, codes)
        self.assertLess(abs(comp["sigma2_b"] / sb - 1.0), 0.10)
        self.assertLess(abs(comp["sigma2_w"] / sw - 1.0), 0.05)

    def test_halfwidth_formula_k1_k2_k4(self) -> None:
        sb, sw, n = 0.02, 0.05, 100
        for k in (1, 2, 4):
            expected = 1.96 * math.sqrt(2.0 * (sb + sw / k) / n)
            self.assertAlmostEqual(dp.halfwidth_card(sb, sw, n, k), expected, places=12)
            self.assertAlmostEqual(
                dp.halfwidth_general(sb, sw, sb, sw, n, k), expected, places=12
            )
        # k = 4 must be narrower than k = 1
        self.assertLess(dp.halfwidth_card(sb, sw, n, 4), dp.halfwidth_card(sb, sw, n, 1))

    def test_halfwidth_formula_matches_monte_carlo(self) -> None:
        rng = np.random.default_rng(42)
        n, k, sb, sw, reps = 100, 4, 0.02, 0.05, 4000
        deltas = np.empty(reps)
        for r in range(reps):
            ba = rng.normal(0.0, math.sqrt(sb), size=n)
            bb = rng.normal(0.0, math.sqrt(sb), size=n)
            ma = (ba[:, None] + rng.normal(0.0, math.sqrt(sw), size=(n, k))).mean(axis=1)
            mb = (bb[:, None] + rng.normal(0.0, math.sqrt(sw), size=(n, k))).mean(axis=1)
            deltas[r] = (ma - mb).mean()
        analytic_var = 2.0 * (sb + sw / k) / n
        self.assertLess(abs(np.var(deltas, ddof=1) / analytic_var - 1.0), 0.08)
        analytic_hw = dp.halfwidth_card(sb, sw, n, k)
        self.assertLess(abs(1.96 * np.std(deltas, ddof=1) / analytic_hw - 1.0), 0.04)


    def test_paired_formula_beats_card_v1_on_correlated_arms(self) -> None:
        # Card v2 unit test 1: two arms whose problem effects correlate at rho = 0.8.
        # The paired formula must agree with the by-problem bootstrap, while the
        # v1 independent-arms formula must come out clearly too wide.
        rng = np.random.default_rng(42)
        n, k, sb, sw, rho = 200, 4, 0.05, 0.02, 0.8
        shared = rng.normal(0.0, math.sqrt(sb), size=n)
        b_a = shared + rng.normal(0.0, math.sqrt(sb * (1.0 - rho)), size=n)
        b_b = shared + rng.normal(0.0, math.sqrt(sb * (1.0 - rho)), size=n)
        vals_a = (b_a[:, None] + rng.normal(0.0, math.sqrt(sw), size=(n, k))).ravel()
        vals_b = (b_b[:, None] + rng.normal(0.0, math.sqrt(sw), size=(n, k))).ravel()
        codes = np.repeat(np.arange(n), k)
        _, mean_a, mean_b = dp.paired_problem_means(vals_a, codes, vals_b, codes)
        boot = dp.bootstrap_paired_delta(mean_a, mean_b, n, draws=dp.DRAWS, seed=dp.SEED)
        vc_a = dp.variance_components(vals_a, codes)
        vc_b = dp.variance_components(vals_b, codes)
        decomp = dp.paired_variance_decomposition(
            mean_a - mean_b, vc_a["sigma2_w"], vc_b["sigma2_w"], k
        )
        hw_pair = dp.halfwidth_paired(
            max(0.0, decomp["sigma2_b_pair"]), vc_a["sigma2_w"], vc_b["sigma2_w"], n, k
        )
        hw_v1 = dp.halfwidth_card(
            0.5 * (vc_a["sigma2_b"] + vc_b["sigma2_b"]),
            0.5 * (vc_a["sigma2_w"] + vc_b["sigma2_w"]),
            n,
            k,
        )
        self.assertLess(abs(boot["halfwidth"] / hw_pair - 1.0), 0.10)
        self.assertGreater(hw_v1 / hw_pair, 1.3)


class TestGroupStatsAndBootstrap(unittest.TestCase):
    """Card group 2."""

    def test_group_stats_exact(self) -> None:
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        codes = np.array([0, 0, 1, 1, 2, 2])
        mask = np.array([True, False, True, True, False, False])
        st = dp.group_bootstrap(values, mask, codes, 3, draws=200, seed=dp.SEED)
        self.assertEqual(st["count"], 3)
        self.assertAlmostEqual(st["mean"], (1.0 + 3.0 + 4.0) / 3.0, places=12)
        self.assertAlmostEqual(st["share"], 0.5, places=12)

    def test_group_bootstrap_is_by_problem(self) -> None:
        # zero within-problem variance: a segment-level bootstrap would add noise
        rng = np.random.default_rng(42)
        n = 200
        per_problem = rng.normal(0.3, 0.1, size=n)
        values = np.repeat(per_problem, 4)
        codes = np.repeat(np.arange(n), 4)
        mask = np.ones(values.size, dtype=bool)
        st = dp.group_bootstrap(values, mask, codes, n, draws=dp.DRAWS, seed=dp.SEED)
        analytic_hw = 1.96 * np.std(per_problem, ddof=1) / math.sqrt(n)
        self.assertLess(abs(st["halfwidth"] / analytic_hw - 1.0), 0.05)

    def test_bootstrap_seed_is_deterministic(self) -> None:
        rows = make_records(n_problems=20, k=4, seed=3)
        fmap = dp.resolve_fields(rows)
        pids = sorted({r[fmap.problem] for r in rows}, key=str)
        index = {pid: i for i, pid in enumerate(pids)}
        arms = dp.build_arm_data(rows, fmap, index)
        sft, c7 = arms["CS-BSP-27B-SFT"], arms["C7_edu27b"]
        _, mean_a, mean_b = dp.paired_problem_means(
            sft.metric["self"], sft.problem_codes, c7.metric["self"], c7.problem_codes
        )
        a = dp.bootstrap_paired_delta(mean_a, mean_b, 20, draws=dp.DRAWS, seed=dp.SEED)
        b = dp.bootstrap_paired_delta(mean_a, mean_b, 20, draws=dp.DRAWS, seed=dp.SEED)
        self.assertEqual(a, b)

    def test_rescale_halfwidth_is_exact_identity(self) -> None:
        hw_ref, sb_pair, sw_a, sw_b = 0.0231, 0.031, 0.012, 0.017
        self.assertAlmostEqual(
            dp.rescale_halfwidth(hw_ref, sb_pair, sw_a, sw_b, 4, 4), hw_ref, places=12
        )
        for k in (1, 2, 8):
            expected = (
                hw_ref
                * dp.halfwidth_paired(sb_pair, sw_a, sw_b, 500, k)
                / dp.halfwidth_paired(sb_pair, sw_a, sw_b, 500, 4)
            )
            self.assertAlmostEqual(
                dp.rescale_halfwidth(hw_ref, sb_pair, sw_a, sw_b, 4, k), expected, places=12
            )

    def test_one_stage_bootstrap_plus_rescaling_matches_analytic(self) -> None:
        rng = np.random.default_rng(42)
        n, k, sb, sw = 500, 4, 0.02, 0.05
        b_a = rng.normal(0.0, math.sqrt(sb), size=n)
        b_b = rng.normal(0.0, math.sqrt(sb), size=n)
        vals_a = (b_a[:, None] + rng.normal(0.0, math.sqrt(sw), size=(n, k))).ravel()
        vals_b = (b_b[:, None] + rng.normal(0.0, math.sqrt(sw), size=(n, k))).ravel()
        codes = np.repeat(np.arange(n), k)
        _, mean_a, mean_b = dp.paired_problem_means(vals_a, codes, vals_b, codes)
        boot = dp.bootstrap_paired_delta(mean_a, mean_b, n, draws=dp.DRAWS, seed=dp.SEED)
        for kk in (1, 2, 4):
            hw = dp.rescale_halfwidth(boot["halfwidth"], 2.0 * sb, sw, sw, k, kk)
            analytic = dp.halfwidth_paired(2.0 * sb, sw, sw, n, kk)
            self.assertLess(
                abs(hw / analytic - 1.0),
                0.10,
                msg=f"k={kk}: rescaled {hw:.5f} vs analytic {analytic:.5f}",
            )

    def test_one_stage_bootstrap_uses_all_segments(self) -> None:
        rng = np.random.default_rng(42)
        n, k, sb, sw = 400, 4, 0.02, 0.05
        b_a = rng.normal(0.0, math.sqrt(sb), size=n)
        b_b = rng.normal(0.0, math.sqrt(sb), size=n)
        vals_a = (b_a[:, None] + rng.normal(0.0, math.sqrt(sw), size=(n, k))).ravel()
        vals_b = (b_b[:, None] + rng.normal(0.0, math.sqrt(sw), size=(n, k))).ravel()
        codes = np.repeat(np.arange(n), k)
        _, mean_a, mean_b = dp.paired_problem_means(vals_a, codes, vals_b, codes)
        boot = dp.bootstrap_paired_delta(mean_a, mean_b, n, draws=dp.DRAWS, seed=dp.SEED)
        # the observed per-problem difference variance is the target here
        diffs = mean_a - mean_b
        analytic = 1.96 * np.std(diffs, ddof=1) / math.sqrt(n)
        self.assertLess(abs(boot["halfwidth"] / analytic - 1.0), 0.08)

    def test_interval_overlap_rule(self) -> None:
        a = {"lo": 1.0, "hi": 2.0}
        b = {"lo": 1.5, "hi": 3.0}
        c = {"lo": 2.5, "hi": 4.0}
        self.assertTrue(dp.intervals_overlap(a, b))
        self.assertFalse(dp.intervals_overlap(a, c))
        self.assertFalse(dp.intervals_overlap(c, a))

    def test_upper_bound_is_arithmetic(self) -> None:
        values = np.array([1.0, 1.0, 5.0, 5.0, 5.0, 5.0])
        codes = np.array([0, 0, 1, 1, 2, 2])
        mask = np.array([True, True, False, False, False, False])
        ub = dp.upper_bound_bootstrap(values, mask, codes, 3, draws=200, seed=dp.SEED)
        self.assertAlmostEqual(ub["mean_class"], 1.0, places=12)
        self.assertAlmostEqual(ub["mean_rest"], 5.0, places=12)
        self.assertAlmostEqual(ub["mean_all"], (2 * 1.0 + 4 * 5.0) / 6.0, places=12)
        self.assertAlmostEqual(ub["delta_upper_bound"], 5.0 - (2 * 1.0 + 4 * 5.0) / 6.0, places=12)
        self.assertAlmostEqual(ub["share_class"], 2.0 / 6.0, places=12)

    def test_partial_correlation_matches_direct_computation(self) -> None:
        rng = np.random.default_rng(42)
        n, k = 60, 4
        codes = np.repeat(np.arange(n), k)
        z = rng.integers(0, 2, size=n * k).astype(float)
        x = rng.normal(0.0, 1.0, size=n * k) + 0.5 * z
        y = -0.4 * x + 0.3 * z + rng.normal(0.0, 0.6, size=n * k)
        res = dp.within_problem_partial_corr(x, y, z, codes, n, draws=200, seed=dp.SEED)

        def demean(v: np.ndarray) -> np.ndarray:
            out = v.copy()
            for c in np.unique(codes):
                sel = codes == c
                out[sel] -= out[sel].mean()
            return out

        xd, yd, zd = demean(x), demean(y), demean(z)
        bx = (xd @ zd) / (zd @ zd)
        by = (yd @ zd) / (zd @ zd)
        xr, yr = xd - bx * zd, yd - by * zd
        direct = float((xr @ yr) / math.sqrt((xr @ xr) * (yr @ yr)))
        self.assertAlmostEqual(res["r"], direct, places=10)

    def test_aa_split_gives_zero_paired_between_problem_variance(self) -> None:
        # Card v2 unit test 2: the A/A split of one arm shares the problem effect
        # between both halves, so no paired between-problem variance may survive.
        rows = make_records(n_problems=100, k=4, seed=11)
        fmap = dp.resolve_fields(rows)
        pids = sorted({r[fmap.problem] for r in rows}, key=str)
        index = {pid: i for i, pid in enumerate(pids)}
        arms = dp.build_arm_data(rows, fmap, index)
        for arm in arms.values():
            for mkey in dp.METRIC_KEYS:
                split = dp.aa_split_by_segment_rank(
                    arm.metric[mkey], arm.problem_codes, arm.segment_idx
                )
                self.assertEqual(split["n_problems_split"], 100)
                vc_a = dp.variance_components(split["vals_a"], split["codes_a"])
                vc_b = dp.variance_components(split["vals_b"], split["codes_b"])
                common, mean_a, mean_b = dp.paired_problem_means(
                    split["vals_a"], split["codes_a"], split["vals_b"], split["codes_b"]
                )
                self.assertEqual(len(common), 100)
                diffs = mean_a - mean_b
                decomp = dp.paired_variance_decomposition(
                    diffs, vc_a["sigma2_w"], vc_b["sigma2_w"], 2
                )
                self.assertLess(
                    abs(decomp["sigma2_b_pair"]) / decomp["within_part"],
                    0.5,
                    msg=f"{arm.arm}/{mkey}: sigma2_b_pair={decomp['sigma2_b_pair']:.6f}",
                )
                self.assertLess(abs(float(np.mean(diffs))), 0.02)

    def test_task3_subset_counts_match_synthetic_data(self) -> None:
        rows = make_records(n_problems=100, k=4, seed=7)

        def expected(arm_name: str, gate_ok_required: bool) -> tuple[int, int, int]:
            per_problem: dict[str, int] = {}
            masked = 0
            for rec in rows:
                if rec["arm_id"] != arm_name or not rec["ever_solved"]:
                    continue
                if gate_ok_required and (rec["teach_rej"] or rec["leak_rej"]):
                    continue
                masked += 1
                per_problem[rec["problem_id"]] = per_problem.get(rec["problem_id"], 0) + 1
            kept = {pid: c for pid, c in per_problem.items() if c >= 2}
            return masked, sum(kept.values()), len(kept)

        with tempfile.TemporaryDirectory() as tmp:
            src = write_jsonl(rows, Path(tmp) / "in.jsonl")
            outdir = Path(tmp) / "out"
            with redirect_stdout(io.StringIO()):
                _lines, summary, rc = stage1.run(src, outdir, 200, dp.SEED)
            self.assertEqual(rc, 0)
            by_arm = summary["task3"]["by_arm"]
            for arm_name in dp.EXPECTED_ARMS:
                for key, gate_required in (("main", False), ("subset", True)):
                    masked, n_rows, n_problems = expected(arm_name, gate_required)
                    entry = by_arm[arm_name]["self"][key]
                    self.assertEqual(entry["n_rows_masked"], masked)
                    self.assertEqual(entry["n_rows"], n_rows)
                    self.assertEqual(entry["n_problems"], n_problems)
                self.assertLess(
                    by_arm[arm_name]["self"]["subset"]["n_rows"],
                    by_arm[arm_name]["self"]["main"]["n_rows"],
                )


class TestLeakSentinel(unittest.TestCase):
    """Card group 3."""

    def test_leak_guard_trips_on_injected_text(self) -> None:
        tokens = dp.forbidden_tokens(make_records(n_problems=2, k=2))
        self.assertTrue(any(t.startswith(MARKERS[0]) for t in tokens))
        with self.assertRaises(dp.PreflightStop):
            dp.assert_no_leak("harmless output " + MARKERS[1], tokens)
        dp.assert_no_leak("harmless output with only numbers 0.123", tokens)

    def test_end_to_end_emits_no_source_text(self) -> None:
        rows = make_records()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = write_jsonl(rows, tmp_path / "dev100_27b_eval.jsonl")
            outdir = tmp_path / "run"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = stage1.main(
                    ["--input", str(src), "--outdir", str(outdir), "--draws", "200"]
                )
            printed = buf.getvalue()
            self.assertEqual(rc, 0)
            summary_path = outdir / "t062_stage1_summary.json"
            summary_text = summary_path.read_text(encoding="utf-8")
            for marker in MARKERS:
                self.assertNotIn(marker, printed)
                self.assertNotIn(marker, summary_text)
            self.assertIn("status: T062_STAGE1_DONE", printed)
            self.assertIn("rc: 0", printed)

    @unittest.skipUnless(os.name == "posix", "0600 file mode is a POSIX concept")
    def test_outputs_are_0600(self) -> None:
        rows = make_records()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = write_jsonl(rows, tmp_path / "dev100_27b_eval.jsonl")
            outdir = tmp_path / "run"
            with redirect_stdout(io.StringIO()):
                rc = stage1.main(
                    ["--input", str(src), "--outdir", str(outdir), "--draws", "200"]
                )
            self.assertEqual(rc, 0)
            summary_path = outdir / "t062_stage1_summary.json"
            mode = stat.S_IMODE(os.stat(summary_path).st_mode)
            self.assertEqual(mode, 0o600)
            dir_mode = stat.S_IMODE(os.stat(outdir).st_mode)
            self.assertEqual(dir_mode, 0o700)


class TestStopLines(unittest.TestCase):
    """Card group 4."""

    def test_missing_metric_field_stops_and_names_it(self) -> None:
        rows = make_records(drop_fields=("wnorm_g_over_w",))
        with tempfile.TemporaryDirectory() as tmp:
            src = write_jsonl(rows, Path(tmp) / "in.jsonl")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = stage1.main(["--input", str(src), "--outdir", str(Path(tmp) / "out")])
            printed = buf.getvalue()
            self.assertEqual(rc, 2)
            self.assertIn("PREFLIGHT_STOP", printed)
            self.assertIn("missing_field: wnorm_g_over_w", printed)
            self.assertIn("status: T062_STAGE1_STOPPED", printed)

    def test_wrong_row_count_stops(self) -> None:
        rows = make_records(n_problems=50, k=4)
        with tempfile.TemporaryDirectory() as tmp:
            src = write_jsonl(rows, Path(tmp) / "in.jsonl")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = stage1.main(["--input", str(src), "--outdir", str(Path(tmp) / "out")])
            self.assertEqual(rc, 2)
            self.assertIn("PREFLIGHT_STOP", buf.getvalue())

    def test_missing_gate_field_stops_only_task2(self) -> None:
        rows = make_records(drop_fields=("teach_rej", "leak_rej"))
        with tempfile.TemporaryDirectory() as tmp:
            src = write_jsonl(rows, Path(tmp) / "in.jsonl")
            outdir = Path(tmp) / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = stage1.main(
                    ["--input", str(src), "--outdir", str(outdir), "--draws", "200"]
                )
            printed = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("TASK2_STOPPED", printed)
            self.assertIn("missing_field: gate fields", printed)
            self.assertIn("## 任务 1", printed)
            self.assertIn("## 任务 3", printed)
            self.assertIn("t062_task2: STOPPED_MISSING_FIELDS", printed)

    def test_missing_presolve_token_field_skips_only_task3(self) -> None:
        rows = make_records(drop_fields=("student_tokens_before_solve",))
        with tempfile.TemporaryDirectory() as tmp:
            src = write_jsonl(rows, Path(tmp) / "in.jsonl")
            outdir = Path(tmp) / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = stage1.main(
                    ["--input", str(src), "--outdir", str(outdir), "--draws", "200"]
                )
            printed = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("TASK3_SKIPPED", printed)
            self.assertIn("missing_field: pre-solve student token field", printed)
            self.assertIn("t062_task3: SKIPPED_MISSING_FIELDS", printed)

    def test_presolve_token_alias_resolves_project_field_name(self) -> None:
        rows = make_records()
        for rec in rows:
            rec["student_tokens_before_correct"] = rec.pop("student_tokens_before_solve")
        with tempfile.TemporaryDirectory() as tmp:
            src = write_jsonl(rows, Path(tmp) / "in.jsonl")
            outdir = Path(tmp) / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = stage1.main(
                    ["--input", str(src), "--outdir", str(outdir), "--draws", "200"]
                )
            printed = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("### 表 3", printed)
            self.assertIn("t062_task3: DONE", printed)

    def test_test_set_path_guard(self) -> None:
        with self.assertRaises(dp.PreflightStop):
            dp.assert_not_test_path("/data/runs/t056_test500_cs_bsp_27b_v1/full/x.jsonl")
        with self.assertRaises(dp.PreflightStop):
            dp.assert_not_test_path("/data/t021_bundle/eval.jsonl")
        dp.assert_not_test_path(
            "/data/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl"
        )


if __name__ == "__main__":
    unittest.main()
