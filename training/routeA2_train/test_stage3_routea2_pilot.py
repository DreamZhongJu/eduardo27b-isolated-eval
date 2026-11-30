"""Unit tests for the T-035 Stage 3 pilot summary (synthetic step-statistics only)."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.routeA2_train import stage3_routea2_pilot as s3  # noqa: E402

LAYOUT = {"tutor_gpus": [0, 1, 2, 3], "student_gpus": [4, 6], "judge_gpus": [5, 7]}
SIDS = {1: [f"a{i}" for i in range(16)], 2: [f"b{i}" for i in range(16)], 3: [f"c{i}" for i in range(16)]}


def _ra2(**over):
    base = {
        "reward_mean": 0.05, "g_mean": 0.1, "g_std": 0.2, "g_median": 0.06, "g_valid_rate": 1.0,
        "within_group_rg_r2": 0.97, "u_mean": 0.85, "teacher_turns_total": 1200,
        "has_close_think_turns_total": 150, "has_close_think_turn_rate": 0.125,
        "unterminated_think_turns_total": 1050, "unterminated_think_turn_rate": 0.875,
        "empty_visible_turns_total": 1050, "empty_visible_turn_rate": 0.875,
        "empty_visible_only_turns_total": 2, "thinking_tokens_per_turn": 600.0,
        "gate_teaching_any_rate": 0.86, "gate_leak_any_rate": 0.02, "gate_both_rate": 0.01,
        "gate_any_fail_rate": 0.87, "simple_all_failed_dialogues": 0.0, "student_calls_non_vetoed_mean": 16.0,
    }
    base.update(over)
    return {f"eduardo/routeA2_{k}": float(v) for k, v in base.items()}


def _step_row(step, secs, *, ra2=None, parse=0, recovery=150, post_failed=0, sids=None):
    ram = dict(ra2 or _ra2())
    ram.update({
        "eduardo/routeA_grader_llm_calls_total": 3000.0,
        "eduardo/routeA_grader_tech_failed_total": 0.0,
        "eduardo/routeA_grader_llm_unknown_total": 0.0,
        "eduardo/routeA_student_calls_total": 4096.0,
        "eduardo/routeA_student_failed_total": float(post_failed),
    })
    return {
        "step": step,
        "metrics": {"timing_s/step": secs, "timing_s/gen": secs * 0.8, "perf/total_num_tokens": 1_000_000},
        "phase_timings": {p: {"minutes": 1.0, "ms_per_token": 0.01} for p in ("gen", "old_log_prob", "update_actor")},
        "telemetry": {"gen": {"gpus": {str(g): {"used_mib": {"max": 60000.0}, "util_pct": {"mean": 50.0}} for g in range(8)}}},
        "judge_proxy": {"total_chat_requests": 4500, "non_2xx": 0, "errors": 0},
        "student_proxy": {"total_chat_requests": 8000, "non_2xx": 0},
        "queues": {"groups": {
            "judge": {"calls": 1536, "service_p95_ms": 20000.0},
            "hybrid_grader": {"calls": 3000, "service_p95_ms": 30000.0},
        }},
        "vote_log_counts": {"requests": 1536, "parse": parse, "recovery": recovery},
        "routeA_metrics": {"n_rollouts": 128, "metrics": ram, "source_ids": list(sids if sids is not None else SIDS[step])},
        "step_source_ids": list(sids if sids is not None else SIDS[step]),
    }


class TestStage3Summary(unittest.TestCase):
    def _run(self, rows, restore=None, expected=SIDS):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "step-statistics").mkdir()
            for r in rows:
                (work / "step-statistics" / f"{r['step']}.json").write_text(json.dumps(r))
            (work / "restore_step_2.json").write_text(json.dumps(restore or {"global_step": 2, "data_batches": 2}))
            return s3.summarize_stage3_routea2(
                work, LAYOUT, 20_700_000_000,
                gpu_totals_mib={g: 73415.0 for g in range(8)}, expected_source_ids=expected,
            )

    def test_pass_case_and_fixed_summary(self):
        summ = self._run([_step_row(1, 1200.0), _step_row(2, 1250.0), _step_row(3, 1180.0)])
        self.assertTrue(summ["gates_passed"], summ["gate_failures"])
        self.assertEqual(summ["status"], "STAGE3_PILOT_DONE")
        self.assertEqual(summ["source_ids_mismatch_steps"], [])
        self.assertTrue(all(r["source_ids_match_stage1_dryrun"] for r in summ["steps"]))
        # regex recoveries are reported, never counted as failures
        self.assertAlmostEqual(summ["steps"][0]["gate_regex_recovery_rate"], 150 / 1536, places=6)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            s3.print_fixed_summary(dict(summ, pilot_ckpts_deleted=True, post_run_disk_free_gb=14.0))
        out = buf.getvalue()
        for field in ("status: ", "rc: 0", "calls: ", "failures: 0", "step1_turns: ", "step3_reward: "):
            self.assertIn(field, out)

    def test_parse_default_reject_over_1pct_fails(self):
        summ = self._run([_step_row(1, 1200.0, parse=16), _step_row(2, 1250.0), _step_row(3, 1180.0)])
        self.assertFalse(summ["per_gate"]["serving_quality"])
        summ_ok = self._run([_step_row(1, 1200.0, parse=15, recovery=900), _step_row(2, 1250.0), _step_row(3, 1180.0)])
        self.assertTrue(summ_ok["per_gate"]["serving_quality"], summ_ok["gate_failures"])

    def test_posttest_student_fail_over_1pct_fails(self):
        summ = self._run([_step_row(1, 1200.0), _step_row(2, 1250.0, post_failed=41), _step_row(3, 1180.0)])
        self.assertFalse(summ["gates_passed"])
        self.assertFalse(summ["per_gate"]["serving_quality"])

    def test_u_sanity_no_close_think_or_unterm_95(self):
        no_close = _ra2(has_close_think_turns_total=0, has_close_think_turn_rate=0.0)
        summ = self._run([_step_row(1, 1200.0, ra2=no_close), _step_row(2, 1250.0), _step_row(3, 1180.0)])
        self.assertFalse(summ["per_gate"]["u_sanity"])
        hi = _ra2(unterminated_think_turn_rate=0.95)
        summ2 = self._run([_step_row(1, 1200.0), _step_row(2, 1250.0), _step_row(3, 1180.0, ra2=hi)])
        self.assertFalse(summ2["per_gate"]["u_sanity"])

    def test_step_time_ratio_vs_t026(self):
        summ = self._run([_step_row(1, 1190.9 * 1.61), _step_row(2, 1250.0), _step_row(3, 1180.0)])
        self.assertFalse(summ["per_gate"]["step_time_within_1_6x"])

    def test_resume_and_missing_step(self):
        summ = self._run([_step_row(1, 1200.0), _step_row(2, 1250.0)], restore={"global_step": 3})
        self.assertFalse(summ["per_gate"]["steps_and_resume"])

    def test_source_id_mismatch_reported_not_gated(self):
        summ = self._run([_step_row(1, 1200.0, sids=SIDS[2]), _step_row(2, 1250.0), _step_row(3, 1180.0)])
        self.assertEqual(summ["source_ids_mismatch_steps"], [1])
        self.assertTrue(summ["gates_passed"], summ["gate_failures"])

    def test_flag_vs_stage2_base(self):
        far = _ra2(teaching_any_rate=0.0, gate_teaching_any_rate=0.70)
        summ = self._run([_step_row(1, 1200.0, ra2=far), _step_row(2, 1250.0), _step_row(3, 1180.0)])
        self.assertIn("teaching_any_rate", summ["steps"][0]["flag_vs_stage2_base_ge_15pp"])
        self.assertNotIn("u_mean", summ["steps"][0]["flag_vs_stage2_base_ge_15pp"])
        self.assertTrue(summ["gates_passed"], summ["gate_failures"])


if __name__ == "__main__":
    unittest.main()
