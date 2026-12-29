"""Ray ``TaskRunner`` that runs veRL's own ``TaskRunner.run`` with the probe trainer swapped in.

Kept in its own importable module so that Ray workers load the class by reference.
"""
from __future__ import annotations

from verl.trainer import main_ppo

from .probe_trainer_entry import run_with_probe_trainer


class T074TaskRunner(main_ppo.TaskRunner):
    def run(self, config):
        return run_with_probe_trainer(main_ppo, lambda: super(T074TaskRunner, self).run(config))
