"""Unit tests for T-035 Stage 4 runner helpers, the Stage 3 turn baseline, and A-2 trainer stop rules.

Synthetic data only. The trainer-gate tests need the Pro 5000 env (veRL importable); they are skipped
elsewhere.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

CODE_ROOT = Path(__file__).resolve().parents[2]
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from training.routeA2_train import stage3_turn_baseline as tb  # noqa: E402
from training.routeA2_train import stage4_routea2_formal as s4  # noqa: E402


def _metrics(**over):
    m = {
        "reward_mean": 0.1, "g_mean": 0.12, "g_std": 0.3, "g_median": 0.09, "gate_leak_any_rate": 0.02,
        "gate_teaching_any_rate": 0.1, "gate_both_rate": 0.01, "gate_any_fail_rate": 0.11, "u_mean": 0.3,
        "unterminated_think_turn_rate": 0.25, "empty_visible_turn_rate": 0.3, "has_close_think_turn_rate": 0.75,
        "thinking_tokens_per_turn": 360.0, "visible_tokens_per_turn": 120.0, "turns_per_dialogue": 8.5,
        "within_group_rg_r2": 0.97, "simple_all_failed_dialogues": 0.0,
    }
    m.update(over)
    out = {f"eduardo/routeA2_{k}": float(v) for k, v in m.items()}
    out.update({"eduardo/routeA_grader_llm_calls_total": 3000.0, "eduardo/routeA_grader_tech_failed_total": 0.0,
                "eduardo/routeA_student_failed_total": 0.0, "eduardo/routeA_student_calls_total": 4096.0})
    return out


def _write_steps(d: Path, n: int, sec: float = 1300.0):
    (d / "step-statistics").mkdir(parents=True, exist_ok=True)
    for st in range(1, n + 1):
        row = {
            "step": st,
            "metrics": {"timing_s/step": sec + st},
            "routeA_metrics": {"n_rollouts": 2, "metrics": _metrics(visible_tokens_per_turn=100.0 + st)},
            "routeA_gates": {"gated_ma5": 0.1, "leak_ma5": 0.02, "passed": True},
            "disk_free_gb": 50.0,
        }
        (d / "step-statistics" / f"{st}.json").write_text(json.dumps(row))


class TestStage4Helpers(unittest.TestCase):
    def test_step_table_ratio_and_quarters(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_steps(d, 12)
            t026 = {s: 1000.0 for s in range(1, 13)}
            table = s4.build_step_table(d, t026)
            self.assertEqual(len(table), 12)
            r5 = table[4]
            self.assertEqual(r5["avg5_s"], round(sum(1300.0 + s for s in range(1, 6)) / 5, 1))
            self.assertAlmostEqual(r5["avg5_ratio_t026"], round(r5["avg5_s"] / 1000.0, 4), places=3)
            q = s4.quarter_averages(table, 12)
            self.assertEqual(list(q), ["1-3", "4-6", "7-9", "10-12"])
            self.assertAlmostEqual(q["1-3"]["visible_tokens_per_turn"], 102.0)
            line = s4.format_ckpt_line(table[4])
            for k in ("ckpt_step5:", "vis_tok_turn=105.0", "turns_dlg=8.50", "teach_rej=", "leak=", "u="):
                self.assertIn(k, line)

    def test_fixed_summary_fields(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_steps(d, 10)
            table = s4.build_step_table(d, {})
            summ = {"status": "STAGE4_FORMAL_DONE", "rc": 0, "steps": table, "steps_completed": 10,
                    "checkpoint_lines": [r for r in table if r["step"] % 5 == 0], "val": [], "quarters": s4.quarter_averages(table, 10)}
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                s4.print_fixed_summary(summ)
            out = buf.getvalue()
            for k in ("status: STAGE4_FORMAL_DONE", "rc: 0", "calls: 30000", "failures: 0", "ckpt_step10:", "quarter_"):
                self.assertIn(k, out)


class TestFreshRunDir(unittest.TestCase):
    def test_wrapper_files_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "run"
            self.assertTrue(s4.fresh_run_dir_ok(d))
            d.mkdir()
            (d / "stage4.pid").write_text("1")
            (d / "stage4_20261130_120000.log").write_text("x")
            (d / "stage4_bg.log").write_text("x")
            self.assertTrue(s4.fresh_run_dir_ok(d))
            (d / "run_meta.json").write_text("{}")
            self.assertFalse(s4.fresh_run_dir_ok(d))


class TestTurnBaseline(unittest.TestCase):
    def test_assign_rows_by_n_rollouts(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "step-statistics").mkdir()
            (d / "routeA-metrics").mkdir()
            rows = [
                {"ts_ns": 1, "split": "train", "num_turns": 4, "visible_tokens_mean": 10.0, "simple_u": 0.5},
                {"ts_ns": 2, "split": "train", "num_turns": 2, "visible_tokens_mean": 40.0, "simple_u": 1.0},
                {"ts_ns": 3, "split": "val", "num_turns": 9, "visible_tokens_mean": 99.0, "simple_u": 0.0},
                {"ts_ns": 4, "split": "train", "num_turns": 6, "visible_tokens_mean": 5.0, "simple_u": 0.0},
            ]
            (d / "routeA-metrics" / "routeA-metrics-1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            for st, n, u in ((1, 2, 0.75), (2, 1, 0.0)):
                (d / "step-statistics" / f"{st}.json").write_text(json.dumps(
                    {"step": st, "routeA_metrics": {"n_rollouts": n, "metrics": {"eduardo/routeA2_u_mean": u}}}))
            res = tb.step_baselines(d)
            self.assertAlmostEqual(res[0]["visible_tokens_per_turn"], (40.0 + 80.0) / 6)
            self.assertAlmostEqual(res[0]["turns_per_dialogue"], 3.0)
            self.assertTrue(res[0]["u_check_ok"])
            self.assertAlmostEqual(res[1]["visible_tokens_per_turn"], 5.0)
            self.assertTrue(res[1]["u_check_ok"])


class TestTrainerSimpleGates(unittest.TestCase):
    def setUp(self):
        try:
            import pro5000_trainer_entry as te  # noqa: F401
        except Exception as exc:  # pragma: no cover - only on hosts without veRL
            self.skipTest(f"pro5000_trainer_entry not importable here: {exc}")
        self.te = te

    def _row(self, teach=0.1, leak=0.02, stu_failed=0):
        return {"routeA_metrics": {"n_rollouts": 128, "metrics": {
            "eduardo/routeA_gated_rate": teach, "eduardo/routeA2_gate_leak_any_rate": leak,
            "eduardo/routeA_grader_llm_calls_total": 1000.0, "eduardo/routeA_grader_tech_failed_total": 0.0,
            "eduardo/routeA_student_calls_total": 2000.0, "eduardo/routeA_student_failed_total": float(stu_failed)}}}

    def test_leak_ma5_and_student_fail_only_in_simple_mode(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for s in range(1, 5):
                (d / f"{s}.json").write_text(json.dumps({"metrics": {"eduardo/routeA_gated_rate": 0.1,
                                                                     "eduardo/routeA2_gate_leak_any_rate": 0.6}}))
            g = self.te.assess_routea_stage3_gates(step=5, steps_dir=d, current_row=self._row(leak=0.6), simple_mode=True)
            self.assertFalse(g["passed"])
            self.assertAlmostEqual(g["leak_ma5"], 0.6)
            g0 = self.te.assess_routea_stage3_gates(step=5, steps_dir=d, current_row=self._row(leak=0.6))
            self.assertTrue(g0["passed"], g0["failures"])
            g2 = self.te.assess_routea_stage3_gates(step=1, steps_dir=Path(td) / "none", current_row=self._row(stu_failed=21), simple_mode=True)
            self.assertFalse(g2["passed"])
            g3 = self.te.assess_routea_stage3_gates(step=1, steps_dir=Path(td) / "none", current_row=self._row(stu_failed=20), simple_mode=True)
            self.assertTrue(g3["passed"], g3["failures"])

    def test_teaching_ma5_rules_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for s in range(1, 25):
                (d / f"{s}.json").write_text(json.dumps({"metrics": {"eduardo/routeA_gated_rate": 0.4,
                                                                     "eduardo/routeA2_gate_leak_any_rate": 0.0}}))
            g = self.te.assess_routea_stage3_gates(step=25, steps_dir=d, current_row=self._row(teach=0.4, leak=0.0), simple_mode=True)
            self.assertFalse(g["passed"])
            self.assertTrue(g["gated_abs_exceeded"])


if __name__ == "__main__":
    unittest.main()
