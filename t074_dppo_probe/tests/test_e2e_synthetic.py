"""Formal-entry synthetic end-to-end tests for ProbeSessionRunner & CLI (pure CPU, 0 GPU, 0 real model calls).

Covers:
  1. Normal 2-step flow (Step 1 passes & time suffices -> enters Step 2, proves Step 2 rollout uses
     Step 1 updated weights, 4 CPU AdamW updates, 7 timing phases, 0 checkpoints, 8 GPUs empty).
  2. Step 1 stop due to insufficient remaining time before minute 105 -> stops cleanly after Step 1
     and separates ``step1_new_weights_loaded_on_rollout=True`` vs ``step1_new_weights_used_in_next_step=False``.
  3. Step 1 admission gate rejects incomplete evidence.
  4. Zero-advantage minibatch -> halts cleanly as ``not_verified_zero_advantage`` (framework_failed=False).
  5. Student unclosed tag -> immediate stop without scoring lesson.
  6. First-clip norm mismatch, weight-sync mismatch, checkpoint-save attempt, watchdog breach, and
     unexpected exception exit path -> all release services, clean temp, write 0 checkpoints, confirm 8 GPUs empty.
  7. CLI ``--check-only --mode cu04-dryrun`` (rc=0) and live-launch refusal without ``--check-only`` (rc=3).
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Optional

import pytest
import torch

from t074_dppo_probe.config_builder import build_probe_overrides
from t074_dppo_probe.constants import GPU_MEM_STOP_MIB, RELEASE_DEADLINE_S
from t074_dppo_probe.no_write_guard import (
    CheckpointSaveForbiddenError,
    prepare_isolated_layout,
)
from t074_dppo_probe.probe_trainer_entry import (
    ProbeSessionRunner,
    evaluate_step1_gate,
)
from t074_dppo_probe.resource_watchdog import OneHzResourceWatchdog, ResourceSnapshot
from t074_dppo_probe.run_probe import _overrides_to_nested_dict, main as cli_main


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += float(dt)


class SyntheticFullParamBackend:
    """Pure-CPU tiny synthetic model (language + unfrozen vision tower) + CPU AdamW + fake rollout weights."""

    def __init__(
        self,
        clock: FakeClock,
        *,
        step_gen_dt: float = 10.0,
        zero_advantage_at: Optional[tuple[int, int]] = None,
        corrupt_clip_norm: bool = False,
        corrupt_sync_weight: bool = False,
        student_unclosed_tag_step: Optional[int] = None,
        attempt_checkpoint_at_step: Optional[int] = None,
        raise_exception_at_step: Optional[int] = None,
        raise_oom_at_step: Optional[int] = None,
        tech_failure_in_judge_step: Optional[int] = None,
    ) -> None:
        torch.manual_seed(7)
        self.clock = clock
        self.step_gen_dt = step_gen_dt
        self.zero_advantage_at = zero_advantage_at
        self.corrupt_clip_norm = corrupt_clip_norm
        self.corrupt_sync_weight = corrupt_sync_weight
        self.student_unclosed_tag_step = student_unclosed_tag_step
        self.attempt_checkpoint_at_step = attempt_checkpoint_at_step
        self.raise_exception_at_step = raise_exception_at_step
        self.raise_oom_at_step = raise_oom_at_step
        self.tech_failure_in_judge_step = tech_failure_in_judge_step

        self.tutor_replicas = 1
        self.tutor_tp = 4
        # Small near-zero FP32 weights so lr=1e-6 visibly moves both FP32 and BF16 representations
        self.lang_emb = torch.nn.Parameter(torch.linspace(-1e-4, 1e-4, 64, dtype=torch.float32))
        self.lang_layer = torch.nn.Parameter(torch.linspace(-1e-4, 1e-4, 64, dtype=torch.float32))
        self.vision_block = torch.nn.Parameter(torch.linspace(-1e-4, 1e-4, 16, dtype=torch.float32))
        self.optimizer = torch.optim.AdamW(
            [self.lang_emb, self.lang_layer, self.vision_block],
            lr=1e-6,
            betas=(0.9, 0.95),
            eps=1e-15,
        )
        self.rollout_weights = {
            k: v.detach().to(torch.bfloat16).clone() for k, v in self.get_training_weights_view().items()
        }
        self.last_synced_step = 0
        self.judge_called_steps: list[int] = []
        self.release_called = False

    def named_parameters(self) -> list[tuple[str, Any]]:
        return [
            ("model.language_model.embed_tokens.weight", self.lang_emb),
            ("model.language_model.layers.0.mlp.weight", self.lang_layer),
            ("model.visual.blocks.0.weight", self.vision_block),
        ]

    def get_training_weights_view(self) -> dict[str, Any]:
        return {name: p.detach() for name, p in self.named_parameters()}

    def get_rollout_loaded_weights_view(self) -> dict[str, Any]:
        return {name: t.detach() for name, t in self.rollout_weights.items()}

    def run_gen(self, step: int) -> dict[str, Any]:
        self.clock.advance(self.step_gen_dt)
        if self.raise_oom_at_step == step:
            raise MemoryError("CUDA out of memory (synthetic)")
        if self.raise_exception_at_step == step:
            raise RuntimeError("Synthetic worker crash during gen")
        lessons = [
            {
                "student_system": "You are a student.",
                "messages": [
                    {"role": "assistant", "content": "<think>internal step</think>Try checking parity."},
                    {
                        "role": "user",
                        "content": (
                            "Wait <cs_bsp_memory>unclosed"
                            if self.student_unclosed_tag_step == step
                            else "[Plan] I will test even and odd cases."
                        ),
                    },
                ],
            }
        ]
        return {
            "step": step,
            "lessons": lessons,
            "used_synced_weights_from_step": self.last_synced_step,
            "technical_failures": 0,
        }

    def run_judge_and_grade(self, step: int, gen_out: dict[str, Any]) -> dict[str, Any]:
        self.clock.advance(5.0)
        self.judge_called_steps.append(step)
        if self.tech_failure_in_judge_step == step:
            return {"step": step, "technical_failures": 1}
        return {"step": step, "technical_failures": 0}

    def run_old_log_prob(self, step: int, graded: dict[str, Any]) -> dict[str, Any]:
        self.clock.advance(4.0)
        return {"step": step, "old_log_prob_computed": True}

    def run_fwd_bwd_minibatch(self, step: int, mb_idx: int, old_lp: dict[str, Any]) -> dict[str, Any]:
        self.clock.advance(6.0)
        if self.attempt_checkpoint_at_step == step and mb_idx == 0:
            raise CheckpointSaveForbiddenError("Simulated forbidden checkpoint save call")
        if self.zero_advantage_at == (step, mb_idx):
            adv = torch.zeros(32, dtype=torch.float32)
        else:
            adv = torch.tensor([0.25, -0.25] * 16, dtype=torch.float32)
        # Pure-text backward: language params receive finite non-zero grads; vision tower stays None
        self.lang_emb.grad = torch.full_like(self.lang_emb, 0.5 + 0.1 * mb_idx)
        self.lang_layer.grad = torch.full_like(self.lang_layer, -0.3 - 0.1 * mb_idx)
        self.vision_block.grad = None
        return {"advantages": adv}

    def clip_grad_norm(self) -> float:
        norm = float(
            torch.nn.utils.clip_grad_norm_([p for _, p in self.named_parameters()], max_norm=1.0).item()
        )
        return norm * 1.25 if self.corrupt_clip_norm else norm

    def optimizer_step(self) -> None:
        self.clock.advance(2.0)
        self.optimizer.step()

    def optimizer_zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def sync_weights_to_rollout(self, step: int) -> dict[str, Any]:
        self.clock.advance(3.0)
        self.rollout_weights = {
            k: v.detach().to(torch.bfloat16).clone() for k, v in self.get_training_weights_view().items()
        }
        if self.corrupt_sync_weight:
            self.rollout_weights["model.language_model.embed_tokens.weight"][0] += 1.0
        self.last_synced_step = step
        return {"rollout_probs_diff": {"mean": 1.2e-4, "max": 3.4e-4}}

    def release_services_and_check_gpus(self) -> dict[str, Any]:
        self.clock.advance(1.0)
        self.release_called = True
        return {"released": True}


def _make_work_dir(request: pytest.FixtureRequest) -> Path:
    d = Path.home() / "tmp" / f"t074_e2e_{os.getpid()}_{abs(hash(request.node.name)) % 100000}"
    d.mkdir(parents=True, exist_ok=True)
    request.addfinalizer(lambda: shutil.rmtree(d, ignore_errors=True))
    return d


def _build_layout_and_cfg(work_root: Path):
    layout = prepare_isolated_layout(work_root / "run", permitted_ray_parents=(work_root, work_root.parent))
    overrides = build_probe_overrides(
        layout=layout,
        a7_model_dir=work_root / "a7",
        train_parquet=layout.run_dir / "train.parquet",
        val_placeholder_parquet=layout.run_dir / "val_train_placeholder.parquet",
        interaction_config_path=work_root / "interaction.yaml",
        student_model_name="Meta-Llama-3.1-8B-Instruct",
        total_steps=2,
        cpu_threads_per_worker=4,
    )
    cfg = _overrides_to_nested_dict(overrides)
    return layout, cfg


def _empty_8_gpus() -> dict[str, Any]:
    return {"by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0}


def test_e2e_normal_2_step_flow_and_7_phase_timings(request):
    work_root = _make_work_dir(request)
    layout, cfg = _build_layout_and_cfg(work_root)
    clock = FakeClock()
    backend = SyntheticFullParamBackend(clock, step_gen_dt=10.0)
    # Write a small ephemeral temp file to confirm cleanup removes it
    (layout.tmp_dir / "scratch.tmp").write_bytes(b"x" * 1024)

    runner = ProbeSessionRunner(
        config=cfg,
        layout=layout,
        backend=backend,
        clock_fn=clock,
        cpu_threads_target=4,
        verify_post_release_gpu_fn=_empty_8_gpus,
    )
    res = runner.run()

    assert res["status"] == "completed_2_steps"
    assert res["steps_completed"] == 2
    assert res["minibatches_completed"] == 4
    assert res["step1_new_weights_loaded_on_rollout"] is True
    assert res["step1_new_weights_used_in_next_step"] is True
    assert res["step1_gate"]["allow_step2"] is True
    assert res["first_clip_verification"]["passed"] is True
    assert res["param_accounting_after_bwd"]["trainable_vision_params"] == 16
    assert res["param_accounting_after_bwd"]["grad_bearing_vision_params"] == 0
    assert res["param_accounting_after_bwd"]["grad_bearing_lang_params"] == 128
    assert res["unauthorized_checkpoints_found"] == []
    assert res["cleanup_summary"]["post_cleanup_ephemeral_bytes"] == 0
    assert res["post_release_gpu_check"]["all_empty"] is True
    assert backend.release_called is True
    for phase in ("gen", "judge_grade", "old_log_prob", "fwd_bwd", "cpu_adamw", "update_weights", "release"):
        assert res["phase_timings_total_s"][phase] > 0.0
    assert (layout.run_dir / "probe_summary.json").is_file()


def test_e2e_step1_stops_when_insufficient_time_separates_loaded_vs_used(request):
    work_root = _make_work_dir(request)
    layout, cfg = _build_layout_and_cfg(work_root)
    clock = FakeClock()
    # Step 1 takes ~3,200 s (> half of 105m = 6,300 s once 5m margin added -> projected > 6,300 s)
    backend = SyntheticFullParamBackend(clock, step_gen_dt=3100.0)
    runner = ProbeSessionRunner(
        config=cfg,
        layout=layout,
        backend=backend,
        clock_fn=clock,
        cpu_threads_target=4,
        verify_post_release_gpu_fn=_empty_8_gpus,
    )
    res = runner.run()

    assert res["status"] == "stopped_after_step1"
    assert res["stop_reason"] == "insufficient_time_before_105m_release_deadline"
    assert res["steps_completed"] == 1
    assert res["step1_gate"]["allow_step2"] is False
    # Critically: separates "loaded" (True) vs "used in next step" (False)!
    assert res["step1_new_weights_loaded_on_rollout"] is True
    assert res["step1_new_weights_used_in_next_step"] is False
    assert res["unauthorized_checkpoints_found"] == []
    assert res["post_release_gpu_check"]["all_empty"] is True


def test_step1_gate_blocks_missing_evidence():
    dec = evaluate_step1_gate(
        step1_evidence_complete=False,
        step1_all_passed=True,
        elapsed_s=1000.0,
        step1_duration_s=1000.0,
        release_deadline_s=RELEASE_DEADLINE_S,
    )
    assert dec.allow_step2 is False
    assert dec.reason == "step1_evidence_incomplete"


def test_e2e_zero_advantage_stops_cleanly_without_framework_failure(request):
    work_root = _make_work_dir(request)
    layout, cfg = _build_layout_and_cfg(work_root)
    clock = FakeClock()
    backend = SyntheticFullParamBackend(clock, zero_advantage_at=(1, 1))
    res = ProbeSessionRunner(
        config=cfg, layout=layout, backend=backend, clock_fn=clock, cpu_threads_target=4, verify_post_release_gpu_fn=_empty_8_gpus
    ).run()
    assert res["status"] == "not_verified_zero_advantage"
    assert res["framework_failed"] is False
    assert res["minibatches_completed"] == 1
    assert res["post_release_gpu_check"]["all_empty"] is True


def test_e2e_student_unclosed_tag_stops_immediately_without_scoring(request):
    work_root = _make_work_dir(request)
    layout, cfg = _build_layout_and_cfg(work_root)
    clock = FakeClock()
    backend = SyntheticFullParamBackend(clock, student_unclosed_tag_step=1)
    res = ProbeSessionRunner(
        config=cfg, layout=layout, backend=backend, clock_fn=clock, cpu_threads_target=4, verify_post_release_gpu_fn=_empty_8_gpus
    ).run()
    assert res["status"] == "stopped_student_unclosed_tag"
    assert res["stop_reason"] == "student_unclosed_tag"
    assert backend.judge_called_steps == []  # Lesson was NEVER scored!
    assert backend.release_called is True
    assert res["unauthorized_checkpoints_found"] == []


@pytest.mark.parametrize(
    "backend_kwargs,expected_reason",
    [
        ({"corrupt_clip_norm": True}, "clip_norm_mismatch"),
        ({"corrupt_sync_weight": True}, "weight_sync_mismatch"),
        ({"attempt_checkpoint_at_step": 1}, "forbidden_checkpoint_save"),
        ({"raise_oom_at_step": 1}, "oom"),
        ({"raise_exception_at_step": 1}, "RuntimeError"),
        ({"tech_failure_in_judge_step": 1}, "technical_failure_in_judge_grade"),
    ],
)
def test_e2e_exception_and_failure_paths_release_cleanly_no_checkpoints(request, backend_kwargs, expected_reason):
    work_root = _make_work_dir(request)
    layout, cfg = _build_layout_and_cfg(work_root)
    clock = FakeClock()
    (layout.tmp_dir / "ephemeral.bin").write_bytes(b"z" * 2048)
    backend = SyntheticFullParamBackend(clock, **backend_kwargs)
    res = ProbeSessionRunner(
        config=cfg, layout=layout, backend=backend, clock_fn=clock, cpu_threads_target=4, verify_post_release_gpu_fn=_empty_8_gpus
    ).run()
    assert res["stop_reason"] == expected_reason
    assert backend.release_called is True
    assert res["cleanup_summary"]["post_cleanup_ephemeral_bytes"] == 0
    assert res["unauthorized_checkpoints_found"] == []
    assert res["post_release_gpu_check"]["all_empty"] is True


def test_e2e_watchdog_breach_stops_run_and_releases(request):
    work_root = _make_work_dir(request)
    layout, cfg = _build_layout_and_cfg(work_root)
    clock = FakeClock()
    backend = SyntheticFullParamBackend(clock)
    bad_snap = ResourceSnapshot(
        elapsed_s=100.0,
        step_elapsed_s=50.0,
        gpu_used_mib={0: GPU_MEM_STOP_MIB, 1: 1000},
        mem_available_gib=300.0,
        tmp_write_bytes=0,
        quota_used_gib=290.0,
        quota_soft_gib=300.0,
        quota_over_soft=False,
    )
    wd = OneHzResourceWatchdog(sample_fn=lambda: bad_snap, interval_s=0.02)
    wd.sample_once()  # Pre-trigger deterministically
    res = ProbeSessionRunner(
        config=cfg,
        layout=layout,
        backend=backend,
        watchdog=wd,
        clock_fn=clock,
        cpu_threads_target=4,
        verify_post_release_gpu_fn=_empty_8_gpus,
    ).run()
    assert res["stop_reason"] == "gpu_mem_threshold_exceeded"
    assert backend.release_called is True
    assert res["post_release_gpu_check"]["all_empty"] is True


def test_cli_zero_gpu_preflight_and_launch_block(request, capsys):
    work_root = _make_work_dir(request)
    rc_ok = cli_main(["--check-only", "--mode", "cu04-dryrun", "--work-root", str(work_root)])
    out = capsys.readouterr().out
    assert rc_ok == 0
    assert "status: preflight_passed" in out
    assert "rc: 0" in out
    assert "calls: 0" in out
    assert "failures: 0" in out

    # Without --check-only, CLI refuses to launch GPU training
    rc_block = cli_main(["--work-root", str(work_root)])
    out2 = capsys.readouterr().out
    assert rc_block == 3
    assert "status: launch_blocked_awaiting_approval" in out2


def test_e2e_startup_failure_path_no_checkpoints_and_8gpu_release(request):
    """Verify startup-failure path (1 of 3 required no-checkpoint paths) cleans up & checks 8 GPUs."""
    work_root = _make_work_dir(request)
    layout, cfg = _build_layout_and_cfg(work_root)
    # Break resolved config at startup (FSDP1 instead of FSDP2)
    cfg["actor_rollout_ref"]["actor"]["strategy"] = "fsdp"
    clock = FakeClock()
    backend = SyntheticFullParamBackend(clock)
    res = ProbeSessionRunner(
        config=cfg,
        layout=layout,
        backend=backend,
        clock_fn=clock,
        cpu_threads_target=4,
        verify_post_release_gpu_fn=_empty_8_gpus,
    ).run()
    assert res["steps_completed"] == 0
    assert res["stop_reason"] == "ConfigAssertionError"
    assert backend.release_called is True
    assert res["unauthorized_checkpoints_found"] == []
    assert res["cleanup_summary"]["post_cleanup_ephemeral_bytes"] == 0
    assert res["post_release_gpu_check"]["all_empty"] is True


def test_install_eduardo_payload_hooks_on_interaction_and_reward():
    import asyncio
    from types import SimpleNamespace
    from t074_dppo_probe.probe_trainer_entry import install_eduardo_payload_hooks
    from t074_dppo_probe.sanitize_guard import StudentUnclosedTagStopError

    class FakeInteraction:
        @staticmethod
        def _flip_perspective(student_system, messages):
            return messages

    called = {"count": 0}

    async def fake_reward_func(*args, **kwargs):
        called["count"] += 1
        return {"score": 0.5}

    fake_mod = SimpleNamespace(eduardo_reward_func=fake_reward_func)
    status = install_eduardo_payload_hooks(interaction_cls=FakeInteraction, reward_module=fake_mod)
    assert status["interaction_hooked"] is True
    assert status["reward_hooked"] is True

    flipped = FakeInteraction._flip_perspective(
        "sys",
        [
            {"role": "assistant", "content": "<think>secret</think>Visible hint."},
            {"role": "user", "content": "[Plan] Step 1."},
        ],
    )
    assert flipped[1]["content"] == "Visible hint."

    # Clean reward call passes through
    out = asyncio.run(
        fake_mod.eduardo_reward_func(
            extra_info={"messages": [{"role": "assistant", "content": "<think>t</think>ok"}, {"role": "user", "content": "hi"}]}
        )
    )
    assert out == {"score": 0.5}
    assert called["count"] == 1

    # Student unclosed tag halts BEFORE scoring (fake_reward_func NOT called again!)
    with pytest.raises(StudentUnclosedTagStopError):
        asyncio.run(
            fake_mod.eduardo_reward_func(
                extra_info={"messages": [{"role": "user", "content": "bad <cs_bsp_memory>unclosed"}]}
            )
        )
    assert called["count"] == 1

