"""Shared fixtures. Tests marked ``real_stack`` need the real ray 2.55.1 + verl 0.7.1 and skip without them."""
from __future__ import annotations

import importlib.util
import os
import secrets
import shutil
import sys
import time
from pathlib import Path

import pytest

sys.dont_write_bytecode = True  # never leave .pyc files in the frozen EduardoRL tree
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

STUBS = Path(__file__).resolve().parent / "stubs"
PKG_PARENT = Path(__file__).resolve().parent.parent.parent
EDUARDORL_DIR = Path(
    os.environ.get("T074_TEST_EDUARDORL_DIR")
    or Path.home() / "项目" / "数学迁移" / "代码与工作树" / "EduardoRL_A组源码_20261117"
)
REAL_STACK = all(importlib.util.find_spec(m) is not None for m in ("ray", "verl", "hydra", "tensordict", "torchdata"))
if REAL_STACK and importlib.util.find_spec("vllm") is None:
    sys.path.append(str(STUBS))  # import-only vllm stand-in; the veRL modules on top of it are the real ones


def pytest_configure(config):
    config.addinivalue_line("markers", "real_stack: needs real ray + verl 0.7.1 + EduardoRL sources")


def pytest_collection_modifyitems(items):
    if REAL_STACK and (EDUARDORL_DIR / "eduardo" / "reward_function.py").is_file():
        return
    skip = pytest.mark.skip(reason="real ray 2.55.1 / verl 0.7.1 / EduardoRL e8c89b7 not importable here")
    for item in items:
        if item.get_closest_marker("real_stack"):
            item.add_marker(skip)


@pytest.fixture
def short_dir():
    """Short directory under $HOME/tmp: /tmp is banned and AF_UNIX paths are limited to 107 bytes."""
    path = Path.home() / "tmp" / f"t{secrets.token_hex(3)}"
    path.mkdir(mode=0o700, parents=True)
    yield path
    for p in path.rglob("ray_spill_forbidden"):
        p.chmod(0o700)
    for _ in range(20):  # a Ray daemon may still be writing its last log line
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return
        time.sleep(0.5)
    shutil.rmtree(path)


@pytest.fixture(scope="session")
def composed_config():
    """The launch command's own overrides, composed by real Hydra from the frozen EduardoRL + veRL config tree.

    ``raw`` is before veRL's reward migration; ``final`` went through ``trainer_launch.finalize_config``.
    """
    import copy
    from types import SimpleNamespace

    from hydra import compose, initialize_config_dir

    from t074_dppo_probe.config_builder import build_probe_overrides, render_interaction_config
    from t074_dppo_probe.no_write_guard import build_isolated_env, cleanup_ephemeral_dirs, prepare_isolated_layout
    from t074_dppo_probe.trainer_launch import finalize_config

    root = Path.home() / "tmp" / f"t{secrets.token_hex(3)}"
    root.mkdir(mode=0o700, parents=True)
    layout = prepare_isolated_layout(root / "r", permitted_ray_parents=(root,))
    env = build_isolated_env(
        layout, cpu_threads=8, eduardorl_dir=EDUARDORL_DIR, serving_api_key="test-only",
        student_api_base="http://127.0.0.1:18101/v1", judge_api_base="http://127.0.0.1:18103/v1",
        require_runtime_vars=True)
    interaction = render_interaction_config(
        eduardorl_dir=EDUARDORL_DIR, output_path=layout.run_dir / "configs" / "interaction.yaml",
        student_model="Meta-Llama-3.1-8B-Instruct")
    overrides = build_probe_overrides(
        layout=layout, a7_model_dir=root / "a7", train_parquet=layout.run_dir / "train.parquet",
        val_placeholder_parquet=layout.run_dir / "val_train_placeholder.parquet", interaction_config_path=interaction,
        student_model_name="Meta-Llama-3.1-8B-Instruct", cpu_threads_per_worker=8, eduardorl_dir=EDUARDORL_DIR,
        runtime_env_vars=env)
    needed = {**{k: env[k] for k in ("WORK_DIR", "EDUARDO_RECIPE_DIR", "EXPERIMENT", "SERVING_API_KEY",
                                      "STUDENT_API_BASE", "JUDGE_API_BASE", "T074_PERMITTED_ROOT", "T074_RAY_TMP")},
              "USER": "t074", "MODEL_PATH": str(root / "a7")}
    with pytest.MonkeyPatch.context() as mp:
        for k, v in needed.items():
            mp.setenv(k, v)
        with initialize_config_dir(config_dir=str(EDUARDORL_DIR / "eduardo" / "configs"), version_base=None):
            cfg = compose("eduardo_base", overrides=[o for o in overrides if not o.startswith("hydra.")])
        # Resolve while the environment variables exist.
        from omegaconf import OmegaConf

        raw = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        final = finalize_config(copy.deepcopy(raw))
    yield SimpleNamespace(raw=raw, final=final, layout=layout, env=env, overrides=overrides)
    cleanup_ephemeral_dirs(layout)
    for p in root.rglob("ray_spill_forbidden"):
        p.chmod(0o700)
    shutil.rmtree(root)


@pytest.fixture
def eduardorl_dir():
    return EDUARDORL_DIR


@pytest.fixture
def eduardo_on_path(monkeypatch):
    monkeypatch.syspath_prepend(str(EDUARDORL_DIR))
