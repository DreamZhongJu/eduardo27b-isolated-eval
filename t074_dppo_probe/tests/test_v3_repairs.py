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
from t074_dppo_probe.resource_watchdog import ResourceSnapshot
from t074_dppo_probe.run_probe import ProbeProcessOrchestrator, launch_approved_probe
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
