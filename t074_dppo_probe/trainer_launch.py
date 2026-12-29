"""Trainer subprocess: Hydra config -> veRL migration -> budgets kept -> ``run_ppo`` with ``T074TaskRunner``.

Started by ``launch_orchestrator.py`` as ``python -m t074_dppo_probe.trainer_launch --config-path ...``.
"""
from __future__ import annotations

import os
import signal
import sys
from pathlib import Path
from typing import Any

from .config_builder import assert_resolved_probe_config, keep_teacher_budgets
from .no_write_guard import SPILL_FORBIDDEN_DIR, disable_core_dumps


def finalize_config(config: Any) -> Any:
    """Apply veRL's migration, hand the 150+512 budget back to ``EduardoAgentLoop``, then assert everything."""
    from omegaconf import OmegaConf
    from verl.experimental.reward_loop import migrate_legacy_reward_impl

    config = migrate_legacy_reward_impl(config)
    keep_teacher_budgets(config)
    roots = tuple(Path(os.environ[k]) for k in ("T074_PERMITTED_ROOT", "T074_RAY_TMP"))
    assert_resolved_probe_config(OmegaConf.to_container(config, resolve=True), permitted_roots=roots)
    return config


def shutdown_ray() -> None:
    """``ray.shutdown()`` creates and removes a folder in the spill directory, which is locked (0500) during the run.

    Left locked, Ray raises PermissionError before it stops its own daemons, and a good run would exit non-zero.
    """
    import ray

    spill = Path(os.environ["T074_PERMITTED_ROOT"]) / SPILL_FORBIDDEN_DIR
    os.chmod(spill, 0o700)
    try:
        ray.shutdown()
    finally:
        os.chmod(spill, 0o500)


def _exit_on_signal(signum, _frame):
    raise SystemExit(128 + signum)


def main() -> None:
    import hydra
    import ray
    from verl.trainer import main_ppo
    from verl.utils.device import auto_set_device

    from .probe_trainer_entry import record_failure_outside_fit
    from .task_runner import T074TaskRunner

    disable_core_dumps()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, _exit_on_signal)

    @hydra.main(config_path=None, config_name=None, version_base=None)
    def execute(cfg):
        try:
            auto_set_device(cfg)
            cfg = finalize_config(cfg)
            main_ppo.run_ppo(cfg, task_runner_class=ray.remote(num_cpus=1)(T074TaskRunner))
        except BaseException as exc:
            record_failure_outside_fit(exc)
            raise
        finally:
            shutdown_ray()

    execute()


if __name__ == "__main__":
    sys.exit(main())
