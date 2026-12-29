"""Contracts with the real installed stack: Hydra 1.3.2, veRL 0.7.1, Ray 2.55.1, EduardoRL e8c89b7 (R1, R2, R4, R5)."""
from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.real_stack


# --------------------------------------------------------------------------- R1

def test_r1_ray_accepts_the_composed_runtime_env(composed_config):
    from omegaconf import OmegaConf
    from ray._private.runtime_env.validation import parse_and_validate_env_vars
    from ray.runtime_env import RuntimeEnv
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

    # Same merge as main_ppo.run_ppo
    merged = OmegaConf.to_container(OmegaConf.merge(
        get_ppo_ray_runtime_env(), composed_config.final.ray_kwargs.ray_init.runtime_env))
    env_vars = merged["env_vars"]
    assert {k: type(v).__name__ for k, v in env_vars.items() if not isinstance(v, str)} == {}
    assert parse_and_validate_env_vars(env_vars) == env_vars
    RuntimeEnv(**merged)
    for key in ("T074_TARGET_CPU_THREADS", "T074_MIN_CPU_THREADS", "T074_STRICT_CPU_THREADS", "T074_REQUIRE_VERL",
                "T074_REQUIRE_EDUARDO", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        assert env_vars[key].isdigit(), key

    with pytest.raises(TypeError):  # what v2 sent
        parse_and_validate_env_vars({**env_vars, "OMP_NUM_THREADS": 32})


def test_r1_our_own_assertion_catches_an_int_before_ray_does(composed_config):
    from omegaconf import OmegaConf

    from t074_dppo_probe.config_builder import ConfigAssertionError, assert_resolved_probe_config

    cfg = OmegaConf.to_container(composed_config.final, resolve=True)
    roots = (composed_config.layout.run_dir, composed_config.layout.raytmp)
    summary = assert_resolved_probe_config(cfg, permitted_roots=roots)
    assert summary["strategy"] == "fsdp2"
    cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["OMP_NUM_THREADS"] = 32
    with pytest.raises(ConfigAssertionError, match="OMP_NUM_THREADS"):
        assert_resolved_probe_config(cfg, permitted_roots=roots)


def test_composed_config_keeps_author_layout(composed_config):
    from collections.abc import Mapping

    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(composed_config.final, resolve=True)
    assert isinstance(cfg["ray_kwargs"]["ray_init"]["_system_config"], Mapping)
    assert cfg["actor_rollout_ref"]["rollout"]["checkpoint_engine"]["update_weights_bucket_megabytes"] == 6144
    assert cfg["trainer"]["balance_batch"] is False


# --------------------------------------------------------------------------- R2

def _bound_methods(worker_cls):
    from verl.single_controller.base.worker_group import WorkerGroup

    group = WorkerGroup.__new__(WorkerGroup)
    group.execute_all = group.execute_rank_zero = lambda *a, **k: None
    return group._bind_worker_method(worker_cls, lambda *_a, **_k: (lambda *a, **k: None))


def test_r2_init_model_stays_bindable_after_install():
    from verl.single_controller.base.decorator import MAGIC_ATTR
    from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker

    from t074_dppo_probe.worker_probes import WORKER_RPCS, install_fsdp_worker_probes

    class Fresh(AsyncActorRolloutRefWorker):
        """Subclass so that the check does not depend on what earlier tests installed on the shared class."""

    before = set(_bound_methods(Fresh))
    native_init = Fresh.init_model
    assert "init_model" in before
    assert install_fsdp_worker_probes(worker_cls=Fresh, require_verl=True) == {"worker_hooked": True}
    after = set(_bound_methods(Fresh))
    assert before <= after
    assert {f.__name__ for f in WORKER_RPCS} <= after
    assert Fresh.init_model is native_init and hasattr(Fresh.init_model, MAGIC_ATTR)

    class Wrapped(Fresh):  # what v2 did
        def init_model(self):
            return super().init_model()

    assert "init_model" not in _bound_methods(Wrapped)


# --------------------------------------------------------------------------- R4

def _agent_loop(cls, cfg, tokenizer):
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap
    from verl.utils.dataset.rl_dataset import RLHFDataset

    async def build():
        return cls(trainer_config=DictConfigWrap(cfg), server_manager=None, tokenizer=tokenizer, processor=None,
                   dataset_cls=RLHFDataset, data_config=DictConfigWrap(cfg.data))

    return asyncio.run(build())


def test_r4_real_agent_loop_gets_662_after_the_real_migration(composed_config, eduardo_on_path, short_dir, monkeypatch):
    from transformers import AutoTokenizer
    from verl.experimental.reward_loop import migrate_legacy_reward_impl

    from eduardo.eduardo_agent_loop import EduardoAgentLoop
    from t074_dppo_probe.eduardo_hooks import install_eduardo_payload_hooks, resolved_per_turn_cap
    from t074_dppo_probe.tests.launch_fixture import write_tiny_tokenizer

    for key in ("STUDENT_API_BASE", "JUDGE_API_BASE", "SERVING_API_KEY"):
        monkeypatch.setenv(key, composed_config.env[key])  # read by EduardoInteraction when the loop is built
    write_tiny_tokenizer(short_dir / "tok")
    tok = AutoTokenizer.from_pretrained(short_dir / "tok")
    native_init = EduardoAgentLoop.__init__
    native = type("NativeLoop", (EduardoAgentLoop,), {})
    checked = type("CheckedLoop", (EduardoAgentLoop,), {})
    if getattr(native_init, "_t074_cap_checked", False):
        pytest.skip("hook already installed on the shared class")

    final = composed_config.final
    assert final.reward.custom_reward_function.reward_kwargs.max_thinking_tokens_per_turn == 512
    loop = _agent_loop(native, final, tok)
    assert (loop.max_tokens_per_turn, loop.max_thinking_tokens_per_turn) == (150, 512)
    assert resolved_per_turn_cap(loop) == 662

    # Without the budget hand-back the frozen loop falls back to 400 + 400, and the hook refuses to start.
    only_migrated = migrate_legacy_reward_impl(copy.deepcopy(composed_config.raw))
    assert resolved_per_turn_cap(_agent_loop(native, only_migrated, tok)) == 800
    dummy = SimpleNamespace()
    install_eduardo_payload_hooks(interaction_cls=type("I", (), {}), reward_module=dummy, judge_quality_module=dummy,
                                  correctness_module=dummy, agent_loop_cls=checked)
    assert resolved_per_turn_cap(_agent_loop(checked, final, tok)) == 662
    with pytest.raises(RuntimeError, match="800, expected 662"):
        _agent_loop(checked, only_migrated, tok)


# --------------------------------------------------------------------------- R5

def test_r5_real_http_server_returns_rpc_values_only_after_the_patch():
    from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

    from t074_dppo_probe.no_write_guard import patch_verl_collective_rpc_return

    async def engine_rpc(method, timeout=None, args=(), kwargs=None):
        return [{"rank": r, "method": method, "args": args} for r in range(4)]

    def call(cls):
        server = cls.__new__(cls)
        server.engine = SimpleNamespace(collective_rpc=engine_rpc)
        return asyncio.run(server.collective_rpc("t074_rollout_metadata", args=(1,)))

    fresh = type("Fresh", (vLLMHttpServer,), {})
    if not getattr(vLLMHttpServer.collective_rpc, "_t074_returns_result", False):
        assert call(fresh) is None, "native veRL 0.7.1 drops the value"
    assert patch_verl_collective_rpc_return(http_server_cls=fresh) is True
    assert [r["rank"] for r in call(fresh)] == [0, 1, 2, 3]
    assert patch_verl_collective_rpc_return() is True  # default target is the real class name
    assert call(vLLMHttpServer)[3]["args"] == (1,)


def test_r5_missing_class_is_fatal_by_default(monkeypatch):
    import verl.workers.rollout.vllm_rollout.vllm_async_server as mod

    from t074_dppo_probe.no_write_guard import patch_verl_collective_rpc_return

    monkeypatch.delattr(mod, "vLLMHttpServer")
    with pytest.raises(RuntimeError, match="Fail-closed"):
        patch_verl_collective_rpc_return()


# --------------------------------------------------------------------------- minor 1

def test_minor1_eduardo_hooks_are_required_by_default(monkeypatch, composed_config):
    import builtins

    from t074_dppo_probe.no_write_guard import install_worker_guards

    assert composed_config.final.ray_kwargs.ray_init.runtime_env.env_vars.T074_REQUIRE_EDUARDO == "1"
    for key in ("T074_REQUIRE_EDUARDO", "T074_REQUIRE_VERL", "T074_ZMQ_DIR"):
        monkeypatch.delenv(key, raising=False)
    real_import = builtins.__import__

    def no_eduardo(name, *args, **kwargs):
        if name.split(".")[0] == "eduardo":
            raise ImportError("eduardo is not on PYTHONPATH")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_eduardo)
    with pytest.raises(RuntimeError, match="EduardoInteraction"):
        install_worker_guards()


def test_all_hooks_install_on_the_real_eduardorl_modules():
    """In a child process: the hooks replace functions of the shared modules."""
    import os
    import subprocess
    import sys

    from t074_dppo_probe.tests.conftest import EDUARDORL_DIR, PKG_PARENT, STUBS

    code = """
import asyncio, types
from t074_dppo_probe.eduardo_hooks import install_eduardo_payload_hooks
status = install_eduardo_payload_hooks(require_eduardo=True)
assert all(status.values()) and len(status) == 5, status
from eduardo.metrics import correctness, judge_quality
import eduardo.reward_function as rw
seen = {}
judge_quality._render_conversation = lambda m: seen.setdefault("judge", [x["content"] for x in m]) and "" or ""
judge_quality._JUDGE_PROMPTS = {}
msgs = [{"role": "assistant", "content": "<think>private</think>[Spine] s\\n<cs_bsp_memory>m</cs_bsp_memory>Hint."},
        {"role": "user", "content": "ok"}, {"role": "assistant", "content": "cut off private thought"}]
try:
    asyncio.run(judge_quality.majority_vote(messages=msgs[:2], problem="p", answer="1", client=None, model="m"))
except Exception:
    pass  # no prompts and no client: only what reached the judge matters
assert seen["judge"] == ["Hint.", "ok"], seen
shown = correctness._build_final_attempt_messages(msgs, "p")
assert [m["content"] for m in shown[1:-1]] == ["Hint.", "ok", ""], shown
masked = correctness._build_final_attempt_messages(msgs, "p", omit_teacher_turns=True)
assert [m["content"] for m in masked[1:-1]] == ["(hidden)", "ok", "(hidden)"], masked
from t074_dppo_probe.sanitize_guard import StudentUnclosedTagStopError
bad = [{"role": "user", "content": "wait <cs_bsp_memory>open"}]
for kw in ({"messages": bad}, {"extra_info": {"messages": bad}}, {"solution_str": bad}):
    try:
        asyncio.run(rw.eduardo_reward_func("bigmath", **kw))
    except StudentUnclosedTagStopError:
        continue
    raise AssertionError("unclosed student tag was scored")
print("hooks ok")
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(EDUARDORL_DIR), str(PKG_PARENT), str(STUBS), *[p for p in sys.path if p]])}
    for key in ("T074_LOGS_DIR", "T074_TOY_CLUSTER"):
        env.pop(key, None)
    proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, text=True, capture_output=True, timeout=120)
    assert proc.returncode == 0 and "hooks ok" in proc.stdout, proc.stderr[-3000:]
