"""Loaded by every Python process of an end-to-end test (this directory is on PYTHONPATH there).

Replaces exactly one veRL method, ``RayPPOTrainer.init_workers``, because it needs GPUs. Everything around it is
the real code: launch CLI, orchestrator, Hydra, Ray, setup hook, ``run_ppo``, ``TaskRunner.run`` and ``fit()``.
"""
import importlib.abc
import importlib.util
import os
import sys

TARGET = "verl.trainer.ppo.ray_trainer"


class _PatchAfterImport(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        self._real = spec.loader
        spec.loader = self
        return spec

    def create_module(self, spec):
        return self._real.create_module(spec)

    def exec_module(self, module):
        self._real.exec_module(module)
        from toy_cluster import toy_init_workers

        module.RayPPOTrainer.init_workers = toy_init_workers


if os.environ.get("T074_TOY_CLUSTER") == "1":
    sys.meta_path.insert(0, _PatchAfterImport())
