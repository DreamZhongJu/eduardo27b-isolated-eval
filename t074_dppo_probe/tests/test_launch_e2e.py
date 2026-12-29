"""End to end from the real ``run_probe`` command line to "8 GPUs empty" (R3, R4, R5, R7, R9, R10, R11).

Command -> live preflight -> orchestrator -> services -> Hydra + veRL migration -> real Ray 2.55.1 with the real
setup hook -> ``run_ppo`` -> ``T074TaskRunner`` -> real ``RayPPOTrainer.fit()`` with four real FSDP2 workers on
CPU -> release. What is a stand-in, and why, is listed at the top of ``stubs/toy_cluster.py``.
"""
from __future__ import annotations

import json
import signal
import subprocess
import time

import pytest

pytestmark = pytest.mark.real_stack

RELEASE_ORDER = ["release_begin", "ray_closed", "services_closed", "leftovers_reaped", "gpus_checked", "scratch_cleanup"]


@pytest.fixture
def box(short_dir):
    from t074_dppo_probe.tests.launch_fixture import LaunchBox

    return LaunchBox(short_dir)


def _assert_released(box, summary):
    names = [e["event"] for e in summary["events"]]
    assert [n for n in names if n in RELEASE_ORDER] == RELEASE_ORDER, names
    closed = [e["name"] for e in summary["events"] if e["event"] == "closed"]
    assert closed == ["trainer", "balancer", "judge_qwen4", "student_1", "student_0"]
    assert summary["post_release_gpu_check"]["all_empty"] is True
    assert summary["remaining_processes"] == []
    assert summary["cleanup_summary"]["post_cleanup_ephemeral_bytes"] == 0
    assert summary["cleanup_summary"]["unauthorized_checkpoints"] == []
    assert summary["released_cleanly"] is True
    assert not list(box.root.rglob("raylet*")), "Ray scratch must be gone"


def test_normal_two_steps(box):
    rc, s = box.launch("normal")
    assert rc == 0, box.tail()
    assert s["status"] == "completed_2_steps", box.tail()
    _assert_released(box, s)
    t = s["trainer"]
    assert t["steps_completed"] == 2 and len(t["steps"]) == 2
    assert t["config_assertions"]["reward_config_location"] == "reward.custom_reward_function"
    assert (box.run_dir / "logs" / "toy_agent_loop_cap.txt").read_text() == "662"
    assert t["step1_new_weights_loaded_on_rollout"] is True
    assert t["step1_new_weights_used_in_next_step"] is True
    assert t["weight_probe_plan"]["name_coverage"]["hit_rate"] == 1.0
    for n, step in enumerate(t["steps"], start=1):
        # problem_0 has 16 identical rewards; it shares minibatch 0 with a normal problem
        assert step["minibatch_composition"] == [{"problem_0": 16, "problem_1": 16}, {"problem_2": 16, "problem_3": 16}]
        assert [m["lessons"] for m in step["minibatches"]] == [32, 32]
        assert all(m["nonzero_advantage_elements"] > 0 for m in step["minibatches"])
        assert step["optimizer_updates_per_rank"] == [2 * n] * 4
        assert step["weight_sync"]["mismatched_elements"] == 0
        assert step["weight_sync"]["pre_sync_mismatched_elements"] == 0
        assert step["weight_sync"]["changed_elements"] > 0
        assert step["weight_sync"]["tp_ranks_checked"] == 4
        assert step["inline_grading"]["lessons"] == 64
        assert set(step["timings_s"]) == {"gen", "old_log_prob", "fwd_bwd", "cpu_adamw", "update_weights"}
    assert t["param_accounting_after_bwd"]["grad_bearing_vision_params"] == 0
    assert t["param_accounting_after_bwd"]["trainable_params"] == t["param_accounting_after_bwd"]["total_params"]
    assert t["release"]["performed_by"] == t["post_release_gpu_check"]["performed_by"] == "delegated_to_launch_orchestrator"
    assert s["phase_timings_total_s"]["release"] > 0
    assert s["watchdog_summary"]["samples_collected"] >= 5
    numa = (box.run_dir / "logs" / "worker_cpu_numa.jsonl").read_text().splitlines()
    assert len(numa) >= 6 and all(json.loads(x)["effective_torch_num_threads"] >= 8 for x in numa)


def test_gpu_memory_breach_stops_the_run(box):
    t0 = time.monotonic()
    rc, s = box.launch("gpu_breach")  # generation would sleep for 600 s
    assert rc == 1, box.tail()
    assert s["stop_reason"] == "gpu_mem_threshold_exceeded", box.tail()
    assert time.monotonic() - t0 < 240
    names = [e["event"] for e in s["events"]]
    assert names.index("breach") < names.index("release_begin")
    assert s["watchdog_summary"]["peak_gpu_mib"]["1"] >= 66_073
    _assert_released(box, s)


@pytest.mark.parametrize(
    "scenario,status,reason,failed",
    [
        ("crash", "stopped_unexpected_exception", "unexpected_exception", True),
        ("oom", "stopped_oom", "oom", True),
        ("actor_killed", "stopped_unexpected_exception", "unexpected_exception", True),
        ("corrupt_sync", "stopped_weight_sync_mismatch", "weight_sync_mismatch", True),
        ("zero_advantage", "not_verified_zero_advantage", "not_verified_zero_advantage", False),
    ],
)
def test_failures_get_a_final_status_and_release(box, scenario, status, reason, failed):
    rc, s = box.launch(scenario)
    assert (s.get("status"), s.get("stop_reason"), s.get("framework_failed")) == (status, reason, failed), box.tail()
    assert (rc == 0) is (not failed)
    assert s["trainer"]["status"] != "initializing"
    _assert_released(box, s)


def test_sigterm_to_the_launcher_releases_everything(box):
    proc = subprocess.Popen(box.command(), env=box.env("gpu_breach"), cwd=box.root,
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 60
        while not list(box.state.glob("6.*")) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert list(box.state.glob("6.*")), "student service never started"
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=120) == 1
    finally:
        if proc.poll() is None:
            proc.kill()
    s = json.loads((box.run_dir / "probe_summary.json").read_text(encoding="utf-8"))
    assert s["status"] == "terminated_by_signal"
    assert s["post_release_gpu_check"]["all_empty"] is True and s["remaining_processes"] == []


@pytest.mark.parametrize("approval", [None, "yes"])
def test_launch_is_blocked_without_the_approval_phrase(box, approval):
    rc, s = box.launch("normal", approval=approval)
    assert rc == 3 and s == {}
    assert "status: launch_blocked_awaiting_approval" in box.output
    assert not box.run_dir.exists() and not list(box.state.iterdir())
