"""Unit tests for T-081 Stage 0 Rework 1 CPU Criterion 1 estimator (Inbox #5 Item 1)."""
from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

from training.t081_rft_r2.split_half_cpu_estimator import (
    estimate_split_half_cpu,
    read_t052_recorded_failures,
)
from training.t081_rft_r2.split_half_reliability import compute_split_half_reliability


def _simulate_dataset(
    *,
    n_problems: int,
    signal_sd: float,
    seed: int,
    multi_variant: bool = True,
) -> tuple[list[dict], dict[str, int]]:
    """Simulate per-attempt binary posttest outcomes with known true within-problem signal."""
    rng = random.Random(seed)
    rows = []
    v_map: dict[str, int] = {}
    for i in range(n_problems):
        sid = f"sim_{i:04d}"
        v_cnt = (1 + (i % 3)) if multi_variant else 1
        v_map[sid] = v_cnt
        base_ps = [rng.uniform(0.15, 0.75) for _ in range(v_cnt)]
        pre_ps = [rng.uniform(0.10, 0.60) for _ in range(v_cnt)]
        # True dialogue-level shift (same across variants for each dialogue)
        shifts = [rng.gauss(0.0, signal_sd), rng.gauss(0.0, signal_sd)]
        for d_idx in (0, 1):
            chunks = {}
            post_rates = []
            deltas = []
            for vi in range(v_cnt):
                p = max(0.02, min(0.98, base_ps[vi] + shifts[d_idx]))
                ca = [1 if rng.random() < p else 0 for _ in range(8)]
                cb = [1 if rng.random() < p else 0 for _ in range(8)]
                pr = (sum(ca) + sum(cb)) / 16.0
                chunks[f"v{vi}"] = {"chunk_a": ca, "chunk_b": cb, "p_pre": pre_ps[vi]}
                post_rates.append(pr)
                deltas.append(pr - pre_ps[vi])
            rows.append(
                {
                    "source_id": sid,
                    "dialogue_idx": d_idx,
                    "mean_post_rate": sum(post_rates) / v_cnt,
                    "mean_delta_transfer": sum(deltas) / v_cnt,
                    "posttest_chunks": chunks,
                }
            )
    return rows, v_map


class TestSplitHalfCpuEstimator(unittest.TestCase):
    def test_synthetic_parity_against_true_split_half_across_signal_levels(self) -> None:
        # Zero signal: CPU estimate must NOT be meaningfully > 0 (conservative)
        rows_zero, vmap_zero = _simulate_dataset(n_problems=400, signal_sd=0.0, seed=101, multi_variant=True)
        cpu_zero = estimate_split_half_cpu(rows_zero, vmap_zero, n_bootstrap=300, seed=42)
        true_zero = compute_split_half_reliability(rows_zero, n_bootstrap=300, seed=42)
        self.assertEqual(cpu_zero["n_valid_problems"], 400)
        self.assertEqual(cpu_zero["n_excluded_problems"], 0)
        self.assertLessEqual(cpu_zero["full_set"]["r"], 0.08)
        self.assertLessEqual(cpu_zero["full_set"]["ci_low"], 0.0)
        self.assertEqual(cpu_zero["status"], "CRITERION1_INCONCLUSIVE")
        self.assertLessEqual(cpu_zero["full_set"]["r"], true_zero["split_half_r"] + 0.08)

        # Monotonic increase across weak -> medium -> strong signal, matching true split-half
        rs_cpu = []
        rs_true = []
        for idx, sd in enumerate((0.08, 0.16, 0.30)):
            rows, vmap = _simulate_dataset(n_problems=400, signal_sd=sd, seed=200 + idx, multi_variant=True)
            c_res = estimate_split_half_cpu(rows, vmap, n_bootstrap=300, seed=42)
            t_res = compute_split_half_reliability(rows, n_bootstrap=300, seed=42)
            rs_cpu.append(c_res["full_set"]["r"])
            rs_true.append(t_res["split_half_r"])
            # Conservative: CPU formula does not systematically overestimate true split-half
            self.assertLessEqual(c_res["full_set"]["r"], t_res["split_half_r"] + 0.05)

        self.assertLess(rs_cpu[0], rs_cpu[1])
        self.assertLess(rs_cpu[1], rs_cpu[2])
        self.assertGreater(rs_cpu[2], 0.50)

    def test_v_eq_1_subset_exact_parity_with_no_multivariant_approx(self) -> None:
        rows, vmap = _simulate_dataset(n_problems=300, signal_sd=0.22, seed=303, multi_variant=False)
        c_res = estimate_split_half_cpu(rows, vmap, n_bootstrap=400, seed=42)
        t_res = compute_split_half_reliability(rows, n_bootstrap=400, seed=42)
        self.assertEqual(c_res["full_set"]["n_problems"], 300)
        self.assertEqual(c_res["v_eq_1_subset"]["n_problems"], 300)
        self.assertEqual(c_res["full_set"]["r"], c_res["v_eq_1_subset"]["r"])
        self.assertEqual(c_res["status"], "CRITERION1_PASS")
        self.assertGreater(c_res["full_set"]["ci_low"], 0.0)
        self.assertAlmostEqual(c_res["full_set"]["r"], t_res["split_half_r"], delta=0.12)

    def test_consistency_checks_exclude_non_integer_and_delta_mismatch(self) -> None:
        rows = [
            # Valid V=1 problem (m*16 are integers 12 and 4; dt0-dt1 == m0-m1 == 0.5)
            {"source_id": "ok1", "dialogue_idx": 0, "mean_post_rate": 12 / 16, "mean_delta_transfer": 0.50},
            {"source_id": "ok1", "dialogue_idx": 1, "mean_post_rate": 4 / 16, "mean_delta_transfer": 0.00},
            # Valid V=2 problem (m*32 are integers 20 and 10; dt0-dt1 == m0-m1)
            {"source_id": "ok2", "dialogue_idx": 0, "mean_post_rate": 20 / 32, "mean_delta_transfer": 0.30},
            {"source_id": "ok2", "dialogue_idx": 1, "mean_post_rate": 10 / 32, "mean_delta_transfer": 0.30 - (10 / 32)},
            # Bad 1: m * N not integer (for V=1, 0.333 * 16 = 5.328)
            {"source_id": "bad_int", "dialogue_idx": 0, "mean_post_rate": 0.333, "mean_delta_transfer": 0.1},
            {"source_id": "bad_int", "dialogue_idx": 1, "mean_post_rate": 0.250, "mean_delta_transfer": 0.017},
            # Bad 2: delta_0 - delta_1 != m_0 - m_1
            {"source_id": "bad_delta", "dialogue_idx": 0, "mean_post_rate": 8 / 16, "mean_delta_transfer": 0.20},
            {"source_id": "bad_delta", "dialogue_idx": 1, "mean_post_rate": 4 / 16, "mean_delta_transfer": 0.10},
            # Bad 3: only 1 dialogue
            {"source_id": "bad_one", "dialogue_idx": 0, "mean_post_rate": 8 / 16, "mean_delta_transfer": 0.20},
        ]
        v_map = {"ok1": 1, "ok2": 2, "bad_int": 1, "bad_delta": 1, "bad_one": 1}
        res = estimate_split_half_cpu(rows, v_map, n_bootstrap=100, seed=42)
        self.assertEqual(res["n_valid_problems"], 2)
        self.assertEqual(res["n_excluded_problems"], 3)
        self.assertEqual(res["exclusions"]["m_times_N_not_integer"], 1)
        self.assertEqual(res["exclusions"]["delta_diff_mismatch_post_diff"], 1)
        self.assertEqual(res["exclusions"]["dialogue_count_not_2"], 1)
        self.assertEqual(res["v_eq_1_subset"]["n_problems"], 1)

    def test_read_t052_recorded_failures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "stage2_synth_summary.json").write_text(
                json.dumps({"calls": 123456, "failures": 0, "fail_rate": 0.0}),
                encoding="utf-8",
            )
            rec = read_t052_recorded_failures(p)
            self.assertEqual(rec["stage2_synth_summary.json"]["calls"], 123456)
            self.assertEqual(rec["stage2_synth_summary.json"]["failures"], 0)


if __name__ == "__main__":
    unittest.main()
