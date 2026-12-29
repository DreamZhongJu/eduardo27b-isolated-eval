"""Direct v3 regression contracts for real veRL/EduardoRL interfaces.

These tests deliberately import the checked-in veRL 0.7.1 and EduardoRL source
when the scratch bundle is present.  They avoid GPU/model calls and use only
small tensors or subprocess-free contract objects.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from t074_dppo_probe.no_write_guard import prepare_isolated_layout
from t074_dppo_probe.resource_watchdog import ResourceSnapshot, WatchdogLimits
from t074_dppo_probe.run_probe import ProbeProcessOrchestrator, launch_approved_probe, run_approved_cli_launch
from t074_dppo_probe.verification_probes import (
    ZeroAdvantageStop,
    check_minibatch_advantages_global,
    map_rollout_parameter_name,
    resolve_parameter_name_mapping,
)


def test_v3_exception_pickle_and_mapping_contract():
    exc = ZeroAdvantageStop(1, 2)
    restored = pickle.loads(pickle.dumps(exc))
    assert type(restored) is type(exc)
    assert restored.reason_code == exc.reason_code
    assert map_rollout_parameter_name("language_model.model.layers.0.q_proj.weight") == (
        "model.language_model.layers.0.q_proj.weight"
    )
    assert resolve_parameter_name_mapping(
        ["language_model.model.layers.0.q_proj.weight"],
        ["model.language_model.layers.0.q_proj.weight"],
    )


def test_v3_global_advantage_count_does_not_stop_local_zero_rank():
    import torch

    # This simulates a rank that owns an all-zero slice while another rank has
    # non-zero examples.  The injected all-reduce count keeps the minibatch.
    out = check_minibatch_advantages_global(
        torch.zeros(8), step=1, minibatch_idx=0, all_reduce_count_fn=lambda local: 3
    )
    assert out["global_nonzero_advantage_elements"] == 3


def test_v3_real_eduardo_agent_loop_source_has_662_budget_path():
    root = Path(__file__).parents[2]
    source = root / "edu" / "eduardo" / "eduardo_agent_loop.py"
    if not source.is_file():
        pytest.skip("scratch bundle does not include EduardoRL source")
    text = source.read_text(encoding="utf-8")
    assert "max_tokens_per_turn" in text
    assert "max_thinking_tokens_per_turn" in text
    assert "max_tokens" in text and "max_thinking_tokens" in text


def test_v3_real_verl_http_server_class_name_is_used():
    root = Path(__file__).parents[2]
    source = root / "verl" / "verl" / "workers" / "rollout" / "vllm_rollout" / "vllm_async_server.py"
    if not source.is_file():
        pytest.skip("scratch bundle does not include veRL source")
    text = source.read_text(encoding="utf-8")
    assert "class vLLMHttpServer" in text
    assert "class vLLMHttpServerBase" not in text


def test_v3_launch_wrapper_cleanup_registration_watchdog_and_release_receipt(monkeypatch):
    import shutil

    root = Path.home() / "tmp" / "t074_v3_launch_contract"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    layout = prepare_isolated_layout(root / "run", permitted_ray_parents=(root, root.parent))

    class _Proc:
        is_trainer_process = True
        pid = 4321

        def __init__(self):
            self.active = True
            self.terminated = False

        def poll(self):
            return None if self.active else 0

        def terminate(self):
            self.terminated = True
            self.active = False

        def wait(self, timeout=None):
            return 0

    calls = {}
    monkeypatch.setattr("t074_dppo_probe.run_probe.build_real_t074_task_runner", lambda require_verl=True: "fake-runner")
    def _run_ppo(config, *, task_runner_class):
        calls["runner"] = task_runner_class
        return {"ran": True}

    collector = lambda: ResourceSnapshot(
        elapsed_s=0.0, step_elapsed_s=0.0, gpu_used_mib={},
        mem_available_gib=128.0, tmp_write_bytes=0, quota_used_gib=0.0,
        quota_soft_gib=300.0, quota_over_soft=False, unauthorized_tmp_sockets=[],
    )
    try:
        proc = _Proc()
        orch = ProbeProcessOrchestrator(
            layout=layout,
            verify_post_release_gpu_fn=lambda: {
                "by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0
            },
        )
        orch.mark_step_start(123.25)
        assert orch.current_step_start_monotonic() == 123.25
        outcome = launch_approved_probe(
            config={}, layout=layout, allow_approved_launch=True,
            orchestrator=orch, trainer_process=proc, watchdog_collector=collector,
            run_ppo_fn=_run_ppo,
        )
        assert calls["runner"] == "fake-runner"
        assert outcome["status"] == "ok"
        assert outcome["stop_reason"] is None
        assert proc.terminated is True
        assert orch._trainer_proc is proc
        assert float(orch._step_start_file.read_text(encoding="ascii")) == 123.25
        receipt = outcome["post_release_gpu_check"]
        assert receipt["all_empty"] is True
        assert receipt["verified"] is True
        assert receipt["expected_gpu_count"] == 8

        proc2 = _Proc()
        orch2 = ProbeProcessOrchestrator(
            layout=layout,
            verify_post_release_gpu_fn=lambda: {
                "by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0
            },
        )
        orch2.register_trainer_process(proc2)
        stopped = orch2.run_with_cleanup(
            lambda _orch: (_ for _ in ()).throw(RuntimeError("step_duration_exceeded"))
        )
        assert proc2.terminated is True
        assert stopped["status"] == "exception"
        assert "step_duration_exceeded" in stopped["stop_reason"]
        assert stopped["post_release_gpu_check"]["all_empty"] is True
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_v3_watchdog_terminates_active_trainer_on_step_breach():
    import shutil
    import time

    root = Path.home() / "tmp" / "t074_v3_active_watchdog"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    layout = prepare_isolated_layout(root / "run", permitted_ray_parents=(root, root.parent))

    class _ActiveProc:
        is_trainer_process = True
        pid = 9876

        def __init__(self):
            self.active = True
            self.terminated = False

        def poll(self):
            return None if self.active else 0

        def terminate(self):
            self.terminated = True
            self.active = False

        def wait(self, timeout=None):
            return 0

    proc = _ActiveProc()
    orch = ProbeProcessOrchestrator(
        layout=layout,
        verify_post_release_gpu_fn=lambda: {
            "by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0
        },
    )
    orch.register_trainer_process(proc)
    collector = lambda: ResourceSnapshot(
        elapsed_s=2.0, step_elapsed_s=2.0, gpu_used_mib={},
        mem_available_gib=128.0, tmp_write_bytes=0, quota_used_gib=0.0,
        quota_soft_gib=300.0, quota_over_soft=False, unauthorized_tmp_sockets=[],
    )
    try:
        orch.start_external_watchdog(
            collector,
            limits=WatchdogLimits(step_duration_stop_s=1.0, release_deadline_s=9999.0, hard_limit_s=99999.0),
        )
        deadline = time.monotonic() + 2.0
        while proc.active and time.monotonic() < deadline:
            time.sleep(0.01)
        summary = orch.stop_external_watchdog()
        assert proc.terminated is True
        assert summary["triggered_reason"] == "step_duration_exceeded"
        assert orch._stop_reason.startswith("step_duration_exceeded:")
    finally:
        orch.stop_external_watchdog()
        shutil.rmtree(root, ignore_errors=True)


def test_v3_launch_rejects_missing_trainer_handle():
    import shutil

    root = Path.home() / "tmp" / "t074_v3_missing_handle"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    layout = prepare_isolated_layout(root / "run", permitted_ray_parents=(root, root.parent))
    try:
        with pytest.raises(RuntimeError, match="active trainer_process handle"):
            launch_approved_probe(
                config={}, layout=layout, allow_approved_launch=True,
                run_ppo_fn=lambda config, *, task_runner_class: {"ran": True},
            )
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_v3_default_launch_wires_gpu_verifier_and_contract(monkeypatch):
    import shutil

    root = Path.home() / "tmp" / "t074_v3_default_verifier"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    layout = prepare_isolated_layout(root / "run", permitted_ray_parents=(root, root.parent))

    class _Proc:
        is_trainer_process = True
        pid = 2468

        def __init__(self):
            self.active = True
            self.terminated = False

        def poll(self):
            return None if self.active else 0

        def terminate(self):
            self.terminated = True
            self.active = False

        def wait(self, timeout=None):
            return 0

    try:
        monkeypatch.setattr("t074_dppo_probe.run_probe.build_real_t074_task_runner", lambda require_verl=True: "fake-runner")
        monkeypatch.setattr(
            "t074_dppo_probe.run_probe.query_gpu_state",
            lambda: {"by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0},
        )
        outcome = launch_approved_probe(
            config={}, layout=layout, allow_approved_launch=True,
            trainer_process=_Proc(),
            watchdog_collector=lambda: ResourceSnapshot(
                elapsed_s=0.0, step_elapsed_s=0.0, gpu_used_mib={},
                mem_available_gib=128.0, tmp_write_bytes=0, quota_used_gib=0.0,
                quota_soft_gib=300.0, quota_over_soft=False, unauthorized_tmp_sockets=[],
            ),
            run_ppo_fn=lambda config, *, task_runner_class: {"runner": task_runner_class},
        )
        receipt = outcome["post_release_gpu_check"]
        assert receipt["verified"] is True
        assert receipt["all_empty"] is True
        assert receipt["expected_gpu_count"] == 8
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_v3_watchdog_stop_reason_wins_over_later_runtime_error():
    import shutil

    root = Path.home() / "tmp" / "t074_v3_stop_reason_priority"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    layout = prepare_isolated_layout(root / "run", permitted_ray_parents=(root, root.parent))

    class _Proc:
        is_trainer_process = True

        def poll(self):
            return None

        def terminate(self):
            return None

        def wait(self, timeout=None):
            return 0

    try:
        orch = ProbeProcessOrchestrator(
            layout=layout,
            verify_post_release_gpu_fn=lambda: {
                "by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0
            },
        )
        orch.register_trainer_process(_Proc())
        orch.stop_process_group("step_duration_exceeded: watchdog")
        outcome = orch.run_with_cleanup(
            lambda _orch: (_ for _ in ()).throw(RuntimeError("later RuntimeError"))
        )
        assert outcome["stop_reason"] == "step_duration_exceeded: watchdog"
    finally:
        shutil.rmtree(root, ignore_errors=True)



def test_v3_real_entry_spawns_child_and_never_calls_sync_run_ppo():
    import shutil
    import sys

    root = Path.home() / "tmp" / "t074_v3_spawn_entry"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    layout = prepare_isolated_layout(root / "run", permitted_ray_parents=(root, root.parent))
    zero_gpu = lambda: {"by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0}
    collector = lambda: ResourceSnapshot(
        elapsed_s=0.0, step_elapsed_s=0.0, gpu_used_mib={},
        mem_available_gib=128.0, tmp_write_bytes=0, quota_used_gib=0.0,
        quota_soft_gib=300.0, quota_over_soft=False, unauthorized_tmp_sockets=[],
    )
    try:
        outcome = launch_approved_probe(
            config={}, layout=layout, allow_approved_launch=True,
            trainer_command=[sys.executable, "-c", "import time; time.sleep(0.2)"],
            watchdog_collector=collector,
            verify_post_release_gpu_fn=zero_gpu,
        )
        assert outcome["status"] == "ok"
        assert outcome["body_result"]["launcher"] == "external_subprocess"
        assert isinstance(outcome["body_result"]["trainer_pid"], int)
        assert outcome["body_result"]["trainer_returncode"] == 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_v3_watchdog_terminates_spawned_trainer_process_group_and_child():
    import os
    import shutil
    import sys
    import time

    from t074_dppo_probe.run_probe import spawn_trainer_process

    root = Path.home() / "tmp" / "t074_v3_spawn_tree"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    layout = prepare_isolated_layout(root / "run", permitted_ray_parents=(root, root.parent))
    child_pid_file = root / "child.pid"
    command = [
        sys.executable,
        "-c",
        (
            "import pathlib, subprocess, sys, time; "
            "child=subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); time.sleep(60)"
        ),
        str(child_pid_file),
    ]
    handle = spawn_trainer_process(command)
    orch = ProbeProcessOrchestrator(
        layout=layout,
        verify_post_release_gpu_fn=lambda: {
            "by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0
        },
    )
    orch.register_trainer_process(handle)
    try:
        deadline = time.monotonic() + 2.0
        while not child_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert child_pid_file.exists()
        child_pid = int(child_pid_file.read_text(encoding="ascii"))
        collector = lambda: ResourceSnapshot(
            elapsed_s=2.0, step_elapsed_s=2.0, gpu_used_mib={},
            mem_available_gib=128.0, tmp_write_bytes=0, quota_used_gib=0.0,
            quota_soft_gib=300.0, quota_over_soft=False, unauthorized_tmp_sockets=[],
        )
        orch.start_external_watchdog(
            collector,
            limits=WatchdogLimits(step_duration_stop_s=1.0, release_deadline_s=9999.0, hard_limit_s=99999.0),
        )
        deadline = time.monotonic() + 3.0
        while handle.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert handle.poll() is not None
        assert orch._stop_reason.startswith("step_duration_exceeded:")
        deadline = time.monotonic() + 2.0
        while Path(f"/proc/{child_pid}").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not Path(f"/proc/{child_pid}").exists()
    finally:
        orch.stop_external_watchdog()
        if handle.poll() is None:
            handle.kill_tree()
            handle.wait(timeout=5.0)
        shutil.rmtree(root, ignore_errors=True)


def test_v3_launch_rejects_dead_or_unconfirmed_trainer_handle():
    import shutil

    root = Path.home() / "tmp" / "t074_v3_bad_handle"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    layout = prepare_isolated_layout(root / "run", permitted_ray_parents=(root, root.parent))

    class _Dead:
        is_trainer_process = True

        def poll(self):
            return 7

    class _Unconfirmed:
        is_trainer_process = False

        def poll(self):
            return None

    try:
        for proc, message in ((_Dead(), "not an active"), (_Unconfirmed(), "not confirmed")):
            with pytest.raises(RuntimeError, match=message):
                launch_approved_probe(
                    config={}, layout=layout, allow_approved_launch=True,
                    trainer_process=proc,
                    run_ppo_fn=lambda config, *, task_runner_class: {"ran": True},
                )
    finally:
        shutil.rmtree(root, ignore_errors=True)



def test_v3_approved_cli_installs_adapter_starts_services_and_spawns_trainer(monkeypatch, tmp_path):
    import sys
    from argparse import Namespace
    import t074_dppo_probe.run_probe as run_probe

    import shutil
    root = Path.home() / "tmp" / "t074_cli_real_entry"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    calls = {"adapter": 0, "services": []}
    monkeypatch.setattr("t074_dppo_probe.probe_trainer_entry.install_real_verl_entrypoint", lambda **kwargs: calls.__setitem__("adapter", calls["adapter"] + 1))
    monkeypatch.setattr(run_probe, "build_isolated_env", lambda *args, **kwargs: {"T074_TEST": "1"})
    monkeypatch.setattr(run_probe, "build_serving_specs", lambda **kwargs: {
        "students": [{"name": "student_0", "cmd": [sys.executable, "-c", "pass"], "extra_env": {}}],
        "judge": {"name": "judge_qwen4", "cmd": [sys.executable, "-c", "pass"], "extra_env": {}},
    })
    monkeypatch.setattr(run_probe, "query_gpu_state", lambda: {"by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0})
    monkeypatch.setattr(
        run_probe,
        "make_live_snapshot_collector",
        lambda **kwargs: (lambda: ResourceSnapshot(
            elapsed_s=0.0, step_elapsed_s=0.0, gpu_used_mib={},
            mem_available_gib=128.0, tmp_write_bytes=0, quota_used_gib=0.0,
            quota_soft_gib=300.0, quota_over_soft=False, unauthorized_tmp_sockets=[],
        )),
    )
    original_start_service = ProbeProcessOrchestrator.start_service
    monkeypatch.setattr(
        ProbeProcessOrchestrator,
        "start_service",
        lambda self, cmd, *, env, name: calls["services"].append(name),
    )
    args = Namespace(
        trainer_command=[sys.executable, "-c", "import time; time.sleep(0.1)"],
        work_root=root,
        base=root,
        a7_model=root,
        judge_model=root,
        student_model=root,
        eduardorl_dir=root,
    )
    try:
        rc = run_approved_cli_launch(args)
        assert rc == 0
        assert calls["adapter"] == 1
        assert calls["services"] == ["student_0", "judge_qwen4"]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_v3_nonzero_trainer_exit_is_failure_and_sigterm_ignore_is_killed(tmp_path):
    import sys
    import time

    import shutil
    root = Path.home() / "tmp" / "t074_nonzero_exit"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    layout = prepare_isolated_layout(root / "run", permitted_ray_parents=(root, root.parent))
    collector = lambda: ResourceSnapshot(
        elapsed_s=2.0, step_elapsed_s=2.0, gpu_used_mib={},
        mem_available_gib=128.0, tmp_write_bytes=0, quota_used_gib=0.0,
        quota_soft_gib=300.0, quota_over_soft=False, unauthorized_tmp_sockets=[],
    )
    failure = launch_approved_probe(
        config={}, layout=layout, allow_approved_launch=True,
        trainer_command=[sys.executable, "-c", "import time; time.sleep(0.1); raise SystemExit(5)"],
        watchdog_collector=collector,
        verify_post_release_gpu_fn=lambda: {"by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0},
    )
    assert failure["status"] == "exception"
    assert "nonzero" in failure["error"]

    root2 = Path.home() / "tmp" / "t074_sigterm_ignore"
    shutil.rmtree(root2, ignore_errors=True)
    root2.mkdir(parents=True)
    layout2 = prepare_isolated_layout(root2 / "run", permitted_ray_parents=(root2, root2.parent))
    started = time.monotonic()
    killed = launch_approved_probe(
        config={}, layout=layout2, allow_approved_launch=True,
        trainer_command=[
            sys.executable, "-c",
            "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
        ],
        watchdog_collector=collector,
        watchdog_limits=WatchdogLimits(step_duration_stop_s=0.1, release_deadline_s=9999.0, hard_limit_s=99999.0),
        verify_post_release_gpu_fn=lambda: {"by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0},
    )
    assert time.monotonic() - started < 20.0
    assert killed["status"] == "exception"
    assert killed["stop_reason"].startswith("step_duration_exceeded:")
    assert "nonzero" in killed["error"]


def test_v3_residual_process_group_never_reports_ok(tmp_path):
    from t074_dppo_probe.run_probe import TrainerProcessHandle

    import shutil
    root = Path.home() / "tmp" / "t074_residual_group"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    layout = prepare_isolated_layout(root / "run", permitted_ray_parents=(root, root.parent))

    class _Proc:
        pid = 1
        def poll(self): return None
        def terminate(self): return None
        def kill(self): return None
        def wait(self, timeout=None): return 0

    class _Residual(TrainerProcessHandle):
        def remaining_processes(self): return [99999]

    handle = _Residual(_Proc(), ["trainer"], process_group_id=None)
    orch = ProbeProcessOrchestrator(
        layout=layout,
        verify_post_release_gpu_fn=lambda: {"by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0},
    )
    orch.register_trainer_process(handle)
    outcome = orch.run_with_cleanup(lambda _orch: {"done": True})
    assert outcome["status"] == "exception"
    assert "residuals" in outcome["error"]
    shutil.rmtree(root, ignore_errors=True)
