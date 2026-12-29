"""Runtime probes attached to the real veRL ``DataParallelPPOActor`` and ``ActorRolloutRefWorker`` classes.

Everything here runs inside the four training ranks. Local verdicts are always reduced across ranks before
anyone raises (see ``dist_utils``), otherwise a single failing rank would hang the other three.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping

from .constants import LESSONS_PER_MINIBATCH, MAX_SYNC_PROBE_COORDS_PER_TENSOR
from .dist_utils import raise_together, world_size
from .verification_probes import (
    NonFiniteOrSkippedUpdateError,
    check_minibatch_advantages,
    independent_grad_l2_norm_fp64,
    inspect_model_parameters,
    snapshot_fp32_param_samples,
    verify_cpu_adamw_update,
    verify_first_clip_grad_norm,
)
from .weight_probe import read_training_window, select_crossed_coords


def probe_state(actor: Any) -> dict[str, Any]:
    st = getattr(actor, "_t074_probe_state", None)
    if st is None:
        st = {
            "optim_step_count": 0,
            "update_calls": 0,
            "first_clip_verification": None,
            "param_accounting_init": None,
            "param_accounting_after_bwd": None,
            "last_adamw_check": None,
            "last_minibatches": [],
            "last_grad_norms": [],
            "last_step_cpu_adamw_s": 0.0,
            "last_step_fwd_bwd_s": 0.0,
            "last_step_probe_s": 0.0,
        }
        actor._t074_probe_state = st
    return st


def _capture(fn: Callable[[], Any]) -> tuple[Any, Any]:
    try:
        return fn(), None
    except Exception as exc:  # handed to raise_together, never swallowed
        return None, exc


def install_dp_actor_probes(*, dp_actor_cls: Any = None, require_verl: bool = False) -> dict[str, bool]:
    """Wrap ``update_policy`` and ``_optimizer_step`` (veRL ``dp_actor.py:391-422, 509-690``).

    * zero-advantage check on cross-rank counts, before any backward
    * independent FP64 global norm before the first clip
    * the silent skip on a non-finite norm (``dp_actor.py:410-412``) becomes an error
    * CPU AdamW moments, step count and FP32 change
    * forward/backward, clip + AdamW and probe overhead are timed separately
    """
    status = {"update_policy_hooked": False, "optimizer_step_hooked": False}
    if dp_actor_cls is None:
        try:
            from verl.workers.actor.dp_actor import DataParallelPPOActor as dp_actor_cls
        except Exception as exc:
            if require_verl:
                raise RuntimeError(f"Failed to import DataParallelPPOActor for runtime probes: {exc}") from exc
            return status

    orig_opt_step = dp_actor_cls._optimizer_step
    if not getattr(orig_opt_step, "_t074_probe_hooked", False):
        def _probed_optimizer_step(self):
            t_probe = time.monotonic()
            st = probe_state(self)
            named = list(self.actor_module.named_parameters())
            accounting = inspect_model_parameters(named)
            if st["param_accounting_after_bwd"] is None:
                st["param_accounting_after_bwd"] = accounting
            first_clip = st["first_clip_verification"] is None
            independent = independent_grad_l2_norm_fp64([p for _, p in named]) if first_clip else None
            before = snapshot_fp32_param_samples(named, max_elems_per_tensor=MAX_SYNC_PROBE_COORDS_PER_TENSOR)
            probe_s = time.monotonic() - t_probe

            optimizer = self.actor_optimizer
            real_step = optimizer.step
            calls = []

            def _counted_step(*args, **kwargs):
                calls.append(1)
                return real_step(*args, **kwargs)

            optimizer.step = _counted_step
            t0 = time.monotonic()
            try:
                grad_norm = orig_opt_step(self)
            finally:
                optimizer.step = real_step
            st["last_step_cpu_adamw_s"] += time.monotonic() - t0

            t_probe = time.monotonic()

            def _verify():
                norm = float(grad_norm)
                if norm != norm or norm in (float("inf"), float("-inf")):
                    raise NonFiniteOrSkippedUpdateError(
                        "nonfinite_grad_norm_skipped_update",
                        f"grad_norm={norm}: veRL dp_actor.py:410-412 skips this update silently; stopping instead.",
                        details={"framework_norm": norm},
                    )
                if len(calls) != 1:
                    raise NonFiniteOrSkippedUpdateError(
                        "optimizer_step_silently_skipped",
                        f"optimizer.step() ran {len(calls)} times (expected 1), grad_norm={norm}",
                    )
                if norm <= 0.0:
                    raise NonFiniteOrSkippedUpdateError("nonpositive_grad_norm", f"grad_norm={norm}")
                clip = verify_first_clip_grad_norm(
                    framework_norm=norm, independent_norm=independent) if first_clip else None
                adam = verify_cpu_adamw_update(
                    optimizer=optimizer,
                    named_parameters=named,
                    pre_snapshot=before,
                    expected_step_count=st["optim_step_count"] + 1,
                    max_elems_per_tensor=MAX_SYNC_PROBE_COORDS_PER_TENSOR,
                )
                return norm, clip, adam

            verdict, exc = _capture(_verify)
            raise_together(exc, stage="optimizer_step")
            norm, clip, adam = verdict
            if clip is not None:
                st["first_clip_verification"] = clip
            st["last_adamw_check"] = adam
            st["last_grad_norms"].append(norm)
            st["optim_step_count"] += 1
            st["last_step_probe_s"] += probe_s + time.monotonic() - t_probe
            return grad_norm

        _probed_optimizer_step._t074_probe_hooked = True  # type: ignore[attr-defined]
        dp_actor_cls._optimizer_step = _probed_optimizer_step
    status["optimizer_step_hooked"] = True

    orig_update_policy = dp_actor_cls.update_policy
    if not getattr(orig_update_policy, "_t074_probe_hooked", False):
        def _probed_update_policy(self, data):
            t0 = time.monotonic()
            st = probe_state(self)
            st["update_calls"] += 1
            st["last_step_cpu_adamw_s"] = st["last_step_fwd_bwd_s"] = st["last_step_probe_s"] = 0.0
            st["last_grad_norms"] = []
            if st["param_accounting_init"] is None:
                st["param_accounting_init"] = inspect_model_parameters(list(self.actor_module.named_parameters()))
            rank_mb = int(self.config.ppo_mini_batch_size)
            if rank_mb * world_size() != LESSONS_PER_MINIBATCH:
                raise RuntimeError(f"rank minibatch {rank_mb} x {world_size()} ranks != {LESSONS_PER_MINIBATCH}")
            st["last_minibatches"] = check_minibatch_advantages(
                data.batch["advantages"],
                step=st["update_calls"],
                rank_minibatch_size=rank_mb,
                expected_lessons=LESSONS_PER_MINIBATCH,
            )
            st["last_step_probe_s"] += time.monotonic() - t0
            metrics = orig_update_policy(self, data)
            total = time.monotonic() - t0
            st["last_step_fwd_bwd_s"] = max(0.0, total - st["last_step_cpu_adamw_s"] - st["last_step_probe_s"])
            return metrics

        _probed_update_policy._t074_probe_hooked = True  # type: ignore[attr-defined]
        dp_actor_cls.update_policy = _probed_update_policy
    status["update_policy_hooked"] = True
    return status


# --------------------------------------------------------------------------- worker RPCs

def _named(worker: Any) -> dict[str, Any]:
    return dict(worker.actor_module_fsdp.named_parameters())


def _rank() -> int:
    from .dist_utils import dist_ready

    if not dist_ready():
        return 0
    import torch

    return int(torch.distributed.get_rank())


def t074_training_metadata(self) -> dict[str, list[int]]:
    """Global parameter names and shapes."""
    return {name: [int(d) for d in p.shape] for name, p in _named(self).items()}


def t074_stash_training_window(self, plan: Mapping[str, Any]) -> int:
    """Before the update: keep the bf16 window of the planned tensors in this process."""
    self._t074_window = read_training_window(_named(self), plan)
    return sum(int(v.numel()) for v in self._t074_window.values())


def t074_select_after_update(self, plan: Mapping[str, Any]) -> dict[str, Any]:
    """After the update: pick <=64 coordinates per tensor. All ranks gather, only rank 0 returns values."""
    after = read_training_window(_named(self), plan)
    out = select_crossed_coords(plan, self._t074_window, after)
    self._t074_window = None
    return out if _rank() == 0 else {}


def t074_get_probe_report(self) -> dict[str, Any]:
    return dict(probe_state(self.actor))


WORKER_RPCS = (
    t074_training_metadata,
    t074_stash_training_window,
    t074_select_after_update,
    t074_get_probe_report,
)


def install_fsdp_worker_probes(*, worker_cls: Any = None, require_verl: bool = False) -> dict[str, bool]:
    """Add the read-only probe RPCs to ``ActorRolloutRefWorker``.

    Existing methods are left alone: veRL binds only methods carrying the ``@register`` marker, so wrapping
    ``init_model`` without it would make the worker group lose ``init_model`` altogether.
    """
    if worker_cls is None:
        try:
            from verl.workers.fsdp_workers import ActorRolloutRefWorker as worker_cls
        except Exception as exc:
            if require_verl:
                raise RuntimeError(f"Failed to import ActorRolloutRefWorker for runtime probes: {exc}") from exc
            return {"worker_hooked": False}
    from verl.single_controller.base.decorator import Dispatch, register

    for fn in WORKER_RPCS:
        if fn.__name__ not in vars(worker_cls):
            setattr(worker_cls, fn.__name__, register(dispatch_mode=Dispatch.ONE_TO_ALL)(fn))
    return {"worker_hooked": True}


__all__ = [
    "WORKER_RPCS",
    "install_dp_actor_probes",
    "install_fsdp_worker_probes",
    "probe_state",
]
