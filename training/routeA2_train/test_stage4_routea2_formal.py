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
        "wnorm_g_over_w_mean": 0.2, "wnorm_valid_rate": 0.5, "wnorm_w_mean": 4.0, "wnorm_g_mean": 0.8,
        "wnorm_raw_score_mean": 0.3, "wnorm_score_over_wbar_mean": 0.1, "wnorm_w_bar": 4.192,
    }
    m.update(over)
    out = {f"eduardo/routeA2_{k}": float(v) for k, v in m.items()}
    out.update({"eduardo/routeA_grader_llm_calls_total": 3000.0, "eduardo/routeA_grader_tech_failed_total": 0.0,
                "eduardo/routeA_student_failed_total": 0.0, "eduardo/routeA_student_calls_total": 4096.0})
    return out


def _write_steps(d: Path, n: int, sec: float = 1300.0, g_of_step=None, turns_of_step=None):
    (d / "step-statistics").mkdir(parents=True, exist_ok=True)
    for st in range(1, n + 1):
        over = {"visible_tokens_per_turn": 100.0 + st, "g_valid_rate": 0.5}
        if g_of_step is not None:
            over["wnorm_g_over_w_mean"] = g_of_step(st)
        if turns_of_step is not None:
            over["turns_per_dialogue"] = turns_of_step(st)
        row = {
            "step": st,
            "metrics": {"timing_s/step": sec + st},
            "routeA_metrics": {"n_rollouts": 2, "metrics": _metrics(**over)},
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
            for k in ("ckpt_step5:", "vis_tok_turn=105.0", "turns_dlg=8.50", "teach_rej=", "leak=0.0200", "u="):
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


class _FakeProc:
    def __init__(self, finish_after_polls=None):
        self.polls = 0
        self.finish_after = finish_after_polls
        self.stopped = False

    def poll(self):
        self.polls += 1
        if self.stopped:
            return -15
        if self.finish_after is not None and self.polls > self.finish_after:
            return 0
        return None


class TestGGainStopAtStep30(unittest.TestCase):
    """Inbox #8/#10: G/W (teaching-gate passing) steps 26-30 vs 1-5 must rise by >= 0.05."""

    def test_enough_gain_does_not_stop(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_steps(d, 32, g_of_step=lambda s: 0.10 if s <= 5 else 0.155)
            (d / "ckpt-verified-30.json").write_text("{}")
            proc = _FakeProc(finish_after_polls=3)
            calls = []
            rc, chk = s4.wait_trainer_with_g_check(proc, d, {}, stop_fn=lambda p: calls.append(p), poll_s=0, sleep_fn=lambda s: None)
            self.assertEqual(rc, 0)
            self.assertEqual(calls, [])
            self.assertTrue(chk["passed"])
            self.assertAlmostEqual(chk["delta"], 0.055, places=6)
            self.assertEqual(chk["key"], "wnorm_g_over_w")
            self.assertTrue((d / s4.G_GAIN_FILE).is_file())

    def test_insufficient_gain_stops_only_after_step30_ckpt_saved(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_steps(d, 30, g_of_step=lambda s: 0.10 if s <= 5 else 0.145)
            proc = _FakeProc()
            events = []

            def sleep_fn(_s):
                events.append("sleep")
                if len(events) == 2:  # checkpoint for step 30 gets verified a bit later
                    (d / "ckpt-verified-30.json").write_text("{}")

            def stop_fn(p):
                events.append("stop")
                self.assertTrue((d / "ckpt-verified-30.json").is_file(), "stopped before step-30 checkpoint was saved")
                p.stopped = True

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc, chk = s4.wait_trainer_with_g_check(proc, d, {}, stop_fn=stop_fn, poll_s=0, sleep_fn=sleep_fn)
            self.assertEqual(rc, -1)
            self.assertEqual(events, ["sleep", "sleep", "stop"])
            self.assertFalse(chk["passed"])
            self.assertAlmostEqual(chk["delta"], 0.045, places=6)
            for k in ("teaching_pass_rate", "any_gate_pass_rate", "wnorm_g_over_w_all", "g_all_mean", "u_mean",
                      "thinking_tokens_per_turn"):
                self.assertIn(k, chk["late_26_30"])
            self.assertAlmostEqual(chk["late_26_30"]["wnorm_g_over_w_all"], 0.145 * 0.5, places=6)
            self.assertIn("g_gain_check_step30: passed=False", buf.getvalue())
            # a later resume must not stop again on the same (already reported) check
            proc2 = _FakeProc(finish_after_polls=1)
            rc2, chk2 = s4.wait_trainer_with_g_check(proc2, d, {}, stop_fn=lambda p: self.fail("stopped twice"), poll_s=0, sleep_fn=lambda s: None)
            self.assertEqual(rc2, 0)
            self.assertFalse(chk2["passed"])

    def test_not_due_before_step30(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_steps(d, 25)
            (d / "ckpt-verified-25.json").write_text("{}")
            self.assertIsNone(s4.evaluate_g_gain_if_due(d, {}))

    def test_ckpt_line_g_columns_and_turns_flag(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_steps(d, 10, turns_of_step=lambda s: 8.0 if s <= 5 else 3.0)
            table = s4.build_step_table(d, {})
            line5, line10 = s4.format_ckpt_line(table[4]), s4.format_ckpt_line(table[9])
            self.assertIn("G/W_teach_ok=0.2000 G/W_all=0.1000", line5)
            self.assertIn("W=4.000 Wbar=4.192", line5)
            self.assertIn("G_simple_teach_ok=0.1200 G_simple_all=0.0600", line5)
            self.assertIn("R_raw=0.3000", s4.format_step_line(table[0]))
            self.assertNotIn("FLAG_TURNS_MA5_LT5", line5)
            self.assertIn("FLAG_TURNS_MA5_LT5", line10)



    def test_skip_g_gain_stop_on_resume_and_step60_monitor(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_steps(d, 60, g_of_step=lambda s: 0.10 if s <= 5 else (0.145 if s <= 30 else 0.22))
            (d / "ckpt-verified-30.json").write_text("{}")
            proc = _FakeProc(finish_after_polls=2)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc, chk = s4.wait_trainer_with_g_check(
                    proc, d, {}, stop_fn=lambda p: self.fail("should not stop when skip_g_gain_stop=True"),
                    poll_s=0, sleep_fn=lambda s: None, skip_g_gain_stop=True,
                )
            self.assertEqual(rc, 0)
            self.assertFalse(chk["passed"])
            self.assertFalse((d / "g_gain_stop_done.json").is_file())
            self.assertTrue((d / s4.STEP60_MONITOR_FILE).is_file())
            out = buf.getvalue()
            self.assertIn("step60_window_56_60:", out)
            m60 = json.loads((d / s4.STEP60_MONITOR_FILE).read_text(encoding="utf-8"))
            self.assertAlmostEqual(m60["window_56_60"][s4.G_GAIN_KEY], 0.22, places=6)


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

    def test_teaching_rebound_threshold_25pp(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for s in range(1, 10):
                (d / f"{s}.json").write_text(json.dumps({"metrics": {"eduardo/routeA_gated_rate": 0.10,
                                                                     "eduardo/routeA2_gate_leak_any_rate": 0.0}}))
            # 20pp rebound (0.10 -> 0.30 ma5 via 5 steps at 0.30): trips default T-026 0.15 limit, passes T-035 0.25 limit
            for s in range(10, 14):
                (d / f"{s}.json").write_text(json.dumps({"metrics": {"eduardo/routeA_gated_rate": 0.30,
                                                                     "eduardo/routeA2_gate_leak_any_rate": 0.0}}))
            g_default = self.te.assess_routea_stage3_gates(step=14, steps_dir=d, current_row=self._row(teach=0.30, leak=0.0), simple_mode=True)
            self.assertFalse(g_default["passed"])
            self.assertTrue(g_default["gated_rebound_exceeded"])

            g_ok = self.te.assess_routea_stage3_gates(
                step=14, steps_dir=d, current_row=self._row(teach=0.30, leak=0.0), simple_mode=True, gated_rebound_max=0.25,
            )
            self.assertTrue(g_ok["passed"], g_ok["failures"])
            self.assertFalse(g_ok["gated_rebound_exceeded"])
            # >25pp rebound (0.10 -> 0.36) must trip even under 0.25 limit
            for s in range(15, 19):
                (d / f"{s}.json").write_text(json.dumps({"metrics": {"eduardo/routeA_gated_rate": 0.36,
                                                                     "eduardo/routeA2_gate_leak_any_rate": 0.0}}))
            g_bad = self.te.assess_routea_stage3_gates(
                step=19, steps_dir=d, current_row=self._row(teach=0.36, leak=0.0), simple_mode=True, gated_rebound_max=0.25,
            )
            self.assertFalse(g_bad["passed"])
            self.assertTrue(g_bad["gated_rebound_exceeded"])




class TestStage4DefaultsAndNormAdvOverrides(unittest.TestCase):
    def test_defaults_and_pro5000_config_overrides_and_pin(self):
        import pro5000_config as pcfg

        self.assertEqual(s4.DEFAULT_LAMBDA_LEAK, 0.15)
        self.assertEqual(s4.DEFAULT_LAMBDA_LEN, 0.15)
        self.assertTrue(s4.DEFAULT_NORM_ADV_BY_STD)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            common = dict(
                base=d, work=d / "work", ckpt_dir=d / "ckpt", raytmp=d / "ray",
                student_name="stu", interaction=d / "inter.yaml", total_steps=100,
                save_freq=5, test_freq=25, tutor_gpus=4, optimizer_offload=True,
                student_concurrency=32, judge_concurrency=16, max_actor_ckpt_to_keep=1,
                resume_step=30, reward_mode="weighted_norm", data_dir=d / "data",
                theta_scale=0.25, ladder_num_climbs=8, grader_max_concurrency=32,
                lambda_leak=0.15, lambda_len=0.3, simple_total_attempts=16, wnorm_w_bar=4.192,
            )
            ovr_on = pcfg.build_overrides(**common, norm_adv_by_std_in_grpo=True)
            self.assertIn("algorithm.norm_adv_by_std_in_grpo=true", ovr_on)
            self.assertIn("+custom_reward_function.reward_kwargs.lambda_leak=0.15", ovr_on)

            ovr_off = pcfg.build_overrides(**common, norm_adv_by_std_in_grpo=False)
            self.assertNotIn("algorithm.norm_adv_by_std_in_grpo=true", ovr_off)

            cfg = {
                "trainer": {
                    "total_training_steps": 100, "save_freq": 5, "test_freq": 25,
                    "val_before_train": False, "val_only": False, "logger": ["console"],
                    "nnodes": 1, "n_gpus_per_node": 4, "max_actor_ckpt_to_keep": 1,
                    "del_local_ckpt_after_load": False, "default_local_dir": str(d / "ckpt"),
                    "resume_mode": "resume_path", "resume_from_path": str(d / "ckpt" / "global_step_30"),
                },
                "data": {
                    "train_batch_size": 16, "train_files": str(d / "data" / "train.parquet"),
                    "val_files": str(d / "data" / "val.parquet"), "shuffle": True,
                    "max_prompt_length": 2048, "max_response_length": 8192,
                },
                "actor_rollout_ref": {
                    "actor": {
                        "ppo_mini_batch_size": 8, "ppo_epochs": 1, "ppo_micro_batch_size_per_gpu": 1,
                        "use_dynamic_bsz": False, "loss_agg_mode": "token-mean", "use_kl_loss": False,
                        "optim": {"lr": 1e-6}, "policy_loss": {"loss_mode": "dppo_tv"},
                        "fsdp_config": {"fsdp_size": 4, "param_offload": False, "optimizer_offload": True},
                        "checkpoint": {"save_contents": ["model", "extra"], "load_contents": ["model", "extra"]},
                    },
                    "rollout": {
                        "n": 16, "temperature": 1.15, "gpu_memory_utilization": 0.58,
                        "free_cache_engine": True, "tensor_model_parallel_size": 1,
                        "calculate_log_probs": True, "max_model_len": 10240,
                        "multi_turn": {"enable": True, "interaction_config_path": str(d / "inter.yaml")},
                        "agent": {"num_workers": 2},
                    },
                },
                "reward": {"num_workers": pcfg.REWARD_NUM_WORKERS},
                "reward_model": {"num_workers": None},
                "custom_reward_function": {
                    "path": "pkg://training.routeA_reward.reward_function",
                    "name": "route_a_reward_func",
                    "reward_kwargs": {
                        "num_student_attempts": 16, "max_thinking_tokens_per_turn": 512,
                        "max_tokens_per_turn": 150, "judge_votes": 3, "judge_hard_gate": True,
                        "omit_teacher_turns": True, "test_on_transfer": True, "enable_thinking": True,
                        "judge_concurrency": 16, "student_concurrency": 32,
                        "student_temperature": 0.6, "judge_temperature": 0.6,
                        "eval_judge_model": "", "judge_model": "judge-local", "student_model": "stu",
                        "mode": "weighted_norm", "theta_scale": 0.25, "ladder_num_climbs": 8,
                        "grader_max_concurrency": 32, "lambda_leak": 0.15, "lambda_len": 0.3,
                        "simple_total_attempts": 16, "wnorm_w_bar": 4.192,
                    },
                },
                "algorithm": {"norm_adv_by_std_in_grpo": True},
                "ray_kwargs": {"ray_init": {"runtime_env": {
                    "worker_process_setup_hook": "queue_metrics.install",
                    "env_vars": {"EDU_QUEUE_METRICS_DIR": str(d / "work" / "queue-metrics")},
                }}},
            }
            pin_kw = {k: v for k, v in common.items() if k != "raytmp"}
            pcfg.pin_composed(cfg, **pin_kw, norm_adv_by_std_in_grpo=True)
            cfg["algorithm"]["norm_adv_by_std_in_grpo"] = False
            with self.assertRaises(ValueError):
                pcfg.pin_composed(cfg, **pin_kw, norm_adv_by_std_in_grpo=True)



    def test_prepare_resume_checkpoint_same_fs_tmp(self):
        import errno
        import os
        from unittest import mock
        from stage3_formal import prepare_resume_checkpoint
        from test_stage3_formal import _write_fake_ckpt

        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            work, ckpt_dir = Path(td1), Path(td2)
            _write_fake_ckpt(work, ckpt_dir, 30)

            real_replace = os.replace

            def guarded_replace(src, dst):
                if Path(src).parent != Path(dst).parent:
                    raise OSError(errno.EXDEV, "Invalid cross-device link")
                return real_replace(src, dst)

            with mock.patch("stage3_formal.os.replace", side_effect=guarded_replace):
                step = prepare_resume_checkpoint(work, ckpt_dir, world_size=4)
            self.assertEqual(step, 30)
            self.assertEqual((ckpt_dir / "latest_checkpointed_iteration.txt").read_text().strip(), "30")


if __name__ == "__main__":
    unittest.main()
