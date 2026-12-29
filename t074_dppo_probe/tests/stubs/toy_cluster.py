"""CPU stand-in for the GPU half of the probe: four real FSDP2 training ranks and a toy TP=4 vLLM engine.

Real here: ``AsyncActorRolloutRefWorker`` (constructor, ``update_actor``, ``compute_log_prob``, ``update_weights``),
``DataParallelPPOActor``, FSDP2 with ``CPUOffloadPolicy`` over gloo, ``RayWorkerGroup`` binding and dispatch,
``CheckpointEngineManager``, ``vLLMHttpServer.collective_rpc``/``sleep`` and ``T074vLLMColocateWorkerExtension``.
Toy here: the 27B network (two tiny layers with the same parameter names), the vLLM engine, and lesson content.
"""
import asyncio
import os
import time
from types import SimpleNamespace

import ray
import torch
from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker

HIDDEN, INNER, MIX = 64, 128, 96
SERVER_NAME = "t074-toy-vllm"


# ------------------------------------------------------------------ tiny network with Qwen3.5-27B names

class Norm(torch.nn.Module):
    """RMSNorm that multiplies by a copy: on CPU, FSDP2 refills the original in place before backward."""

    def __init__(self, size):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(size))

    def forward(self, x):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight.clone()


class Block(torch.nn.Module):
    def __init__(self, full_attention):
        super().__init__()
        lin = lambda i, o: torch.nn.Linear(i, o, bias=False)
        self.input_layernorm = Norm(HIDDEN)
        self.post_attention_layernorm = Norm(HIDDEN)
        self.mlp = torch.nn.ModuleDict(
            {"gate_proj": lin(HIDDEN, INNER), "up_proj": lin(HIDDEN, INNER), "down_proj": lin(INNER, HIDDEN)})
        if full_attention:
            self.self_attn = torch.nn.ModuleDict(
                {"q_proj": lin(HIDDEN, 2 * MIX), "k_proj": lin(HIDDEN, 32), "v_proj": lin(HIDDEN, 32),
                 "o_proj": lin(MIX, HIDDEN)})
        else:
            self.linear_attn = torch.nn.ModuleDict(
                {"in_proj_qkv": lin(HIDDEN, 2 * HIDDEN), "in_proj_z": lin(HIDDEN, MIX), "in_proj_a": lin(HIDDEN, 8),
                 "in_proj_b": lin(HIDDEN, 8), "out_proj": lin(MIX, HIDDEN)})

    def forward(self, x):
        h = self.input_layernorm(x)
        if hasattr(self, "self_attn"):
            a = self.self_attn
            mixed = a["q_proj"](h)[..., :MIX] * torch.sigmoid(a["k_proj"](h) + a["v_proj"](h)).mean(-1, keepdim=True)
            x = x + a["o_proj"](mixed)
        else:
            a = self.linear_attn
            gate = torch.sigmoid(a["in_proj_a"](h) + a["in_proj_b"](h)).mean(-1, keepdim=True)
            x = x + a["out_proj"](a["in_proj_z"](h) * gate * a["in_proj_qkv"](h).mean(-1, keepdim=True))
        h = self.post_attention_layernorm(x)
        return x + self.mlp["down_proj"](torch.nn.functional.silu(self.mlp["gate_proj"](h)) * self.mlp["up_proj"](h))


class ToyTutor(torch.nn.Module):
    """``model.language_model.*``, ``model.visual.*`` and ``lm_head`` as in the merged A7 checkpoint."""

    def __init__(self, vocab):
        super().__init__()
        self.model = torch.nn.Module()
        lm = self.model.language_model = torch.nn.Module()
        lm.embed_tokens = torch.nn.Embedding(vocab, HIDDEN)
        lm.layers = torch.nn.ModuleList([Block(False), Block(False), Block(False), Block(True)])
        lm.norm = Norm(HIDDEN)
        self.model.visual = torch.nn.Module()
        self.model.visual.merger = torch.nn.Linear(HIDDEN, HIDDEN)  # never used by text: requires_grad, no gradient
        self.lm_head = torch.nn.Linear(HIDDEN, vocab, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                if p.dim() == 2:
                    p.normal_(0.0, 0.02)  # usual initialiser scale: most weights sit where bf16 ticks are coarse

    def forward(self, input_ids=None, **_ignored):
        x = self.model.language_model.embed_tokens(input_ids)
        for layer in self.model.language_model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(self.model.language_model.norm(x)))


def to_vllm_ranks(hf, tp=4):
    """Split full HF tensors the way vLLM 0.19.1 Qwen3.5 lays them out, one dict per TP rank.

    Written out by hand from the vLLM source on purpose: reusing ``weight_probe``'s own mapping would let a
    wrong mapping agree with itself.
    """
    ranks = [{} for _ in range(tp)]
    lm, vl = "model.language_model.", "language_model.model."
    for r, out in enumerate(ranks):
        rows = lambda n: hf[n].chunk(tp, 0)[r]
        cols = lambda n: hf[n].chunk(tp, 1)[r]
        out["language_model.lm_head.weight"] = rows("lm_head.weight")
        out[vl + "embed_tokens.weight"] = rows(lm + "embed_tokens.weight")
        out[vl + "norm.weight"] = hf[lm + "norm.weight"]
        for name in hf:
            if name.startswith("model.visual."):
                out[name[len("model."):]] = hf[name]
        i = 0
        while f"{lm}layers.{i}.input_layernorm.weight" in hf:
            src, dst = f"{lm}layers.{i}.", f"{vl}layers.{i}."
            for n in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                out[dst + n] = hf[src + n]
            out[dst + "mlp.gate_up_proj.weight"] = torch.cat(
                [rows(src + "mlp.gate_proj.weight"), rows(src + "mlp.up_proj.weight")])
            out[dst + "mlp.down_proj.weight"] = cols(src + "mlp.down_proj.weight")
            if src + "self_attn.q_proj.weight" in hf:
                out[dst + "self_attn.qkv_proj.weight"] = torch.cat(
                    [rows(src + f"self_attn.{k}_proj.weight") for k in "qkv"])
                out[dst + "self_attn.o_proj.weight"] = cols(src + "self_attn.o_proj.weight")
            else:
                out[dst + "linear_attn.in_proj_qkvz.weight"] = torch.cat(
                    [rows(src + "linear_attn.in_proj_qkv.weight"), rows(src + "linear_attn.in_proj_z.weight")])
                out[dst + "linear_attn.in_proj_ba.weight"] = torch.cat(
                    [rows(src + "linear_attn.in_proj_b.weight"), rows(src + "linear_attn.in_proj_a.weight")])
                out[dst + "linear_attn.out_proj.weight"] = cols(src + "linear_attn.out_proj.weight")
            i += 1
        ranks[r] = {k: v.to(torch.bfloat16).clone() for k, v in out.items()}
    return ranks


# ------------------------------------------------------------------ training side

def patch_cpu_streams():
    """torch.cpu lacks some calls FSDP2 and veRL make on a device; CPU work is synchronous, so they are no-ops."""
    event = SimpleNamespace(wait=lambda *a: None, synchronize=lambda: None)
    torch.cpu.Stream.record_event = lambda self: event
    torch.cpu.Stream.wait_event = lambda self, e: None
    for name in ("max_memory_allocated", "max_memory_reserved", "memory_allocated", "memory_reserved", "empty_cache"):
        if not hasattr(torch.cpu, name):  # veRL reports these as metrics; torch.cpu has no counters
            setattr(torch.cpu, name, lambda *a, **k: 0)


def occupy_gpu(gpu, mib):
    path = os.path.join(os.environ["T074_FAKE_GPU_STATE"], f"{gpu}.{os.getpid()}")
    with open(path, "w", encoding="ascii") as fh:
        fh.write(f"{mib}\n")


class CpuTrainWorker(AsyncActorRolloutRefWorker):
    def __init__(self, config, role):
        assert not torch.cuda.is_available(), "tests must never see a real GPU"
        patch_cpu_streams()
        torch.distributed.init_process_group(
            "gloo", init_method="env://", rank=int(os.environ["RANK"]), world_size=int(os.environ["WORLD_SIZE"]))
        super().__init__(config=config, role=role)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """GPU-only model building replaced; attribute names are those of the real ``init_model``."""
        from torch.distributed._composable.fsdp import CPUOffloadPolicy, fully_shard
        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.actor import DataParallelPPOActor

        occupy_gpu(self.rank, 20_000)
        torch.manual_seed(7)
        module = ToyTutor(vocab=256)
        policy = CPUOffloadPolicy(pin_memory=False)
        for layer in module.model.language_model.layers:
            fully_shard(layer, mesh=self.device_mesh, offload_policy=policy)
        fully_shard(module, mesh=self.device_mesh, offload_policy=policy)
        optim = self.config.actor.optim
        self.actor_module_fsdp = module
        self.actor_optimizer = torch.optim.AdamW(
            module.parameters(), lr=optim.lr, betas=tuple(optim.betas), weight_decay=optim.weight_decay, eps=1e-15)
        self.actor_lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.actor_optimizer, lambda _s: 1.0)
        self.actor = DataParallelPPOActor(
            config=omega_conf_to_dataclass(self.config.actor), actor_module=module, actor_optimizer=self.actor_optimizer)
        self.flops_counter = SimpleNamespace(estimate_flops=lambda *a, **k: (0.0, 1.0))
        self.tokenizer = SimpleNamespace(pad_token_id=0)

    async def rollout_mode(self):
        """Same gather as the real method, then hands the weights to the toy engine instead of CUDA IPC."""
        full = {n: p.detach().to("cpu").full_tensor() for n, p in self.actor_module_fsdp.named_parameters()}
        if self.rank == 0:
            await ray.get_actor(SERVER_NAME).load_weights.remote(full)
        torch.distributed.barrier()


# ------------------------------------------------------------------ rollout side

class EngineAsleep(RuntimeError):
    pass


def make_toy_engine(corrupt_sync=False):
    from t074_dppo_probe.no_write_guard import T074vLLMColocateWorkerExtension

    class ToyVllmWorker(T074vLLMColocateWorkerExtension):
        """What vLLM builds by injecting ``worker_extension_cls`` into its Worker: rank + model_runner.model."""

        def __new__(cls, *_args, **_kwargs):
            return object.__new__(cls)

        def __init__(self, rank):
            self.rank = rank
            self._weights = None
            self.model_runner = SimpleNamespace(model=SimpleNamespace(named_parameters=self._named))

        def _named(self):
            if self._weights is None:
                raise EngineAsleep("level-2 sleep discarded the weights; reading them now would return garbage")
            return list(self._weights.items())

        def sleep(self, level):
            assert level == 2
            self._weights = None

    class ToyEngine:
        def __init__(self):
            self.workers = [ToyVllmWorker(r) for r in range(4)]
            self.syncs = 0

        def load(self, hf):
            for worker, weights in zip(self.workers, to_vllm_ranks(hf)):
                worker._weights = weights
            self.syncs += 1
            if corrupt_sync and self.syncs == 2:
                for t in self.workers[2]._weights.values():
                    t.add_(1.0)

        async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
            return [getattr(w, method)(*args, **(kwargs or {})) for w in self.workers]

    return ToyEngine()


def make_toy_server_class():
    from verl.workers.rollout.replica import RolloutMode
    from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

    class ToyServer(vLLMHttpServer):
        def __init__(self, corrupt_sync=False):  # the real constructor starts vLLM
            self.engine = make_toy_engine(corrupt_sync)
            self.node_rank = 0
            self.rollout_mode = RolloutMode.HYBRID
            self.config = SimpleNamespace(free_cache_engine=True)
            self.model_config = SimpleNamespace(lora_rank=0, lora={})

        async def load_weights(self, hf):
            self.engine.load(hf)

        async def assert_awake(self):
            for w in self.engine.workers:
                w._named()

    return ToyServer


class ToyReplica:
    def __init__(self, server):
        self.servers = [server]

    async def sleep(self):
        await asyncio.gather(*[s.sleep.remote() for s in self.servers])


def lesson_scores(step, scenario):
    """4 problems x 16 lessons. Problem 0 always gets 16 identical rewards (the original zero-advantage case)."""
    gen = torch.Generator().manual_seed(100 + step)
    scores = torch.rand(4, 16, generator=gen)
    scores[0] = 0.25
    if scenario == "zero_advantage":
        scores[1] = 0.5
    return scores.reshape(-1)


class ToyLessons:
    """Generation is synthetic; the per-turn cap comes from a real ``EduardoAgentLoop`` on the live config."""

    def __init__(self, config, tokenizer, server):
        from eduardo.eduardo_agent_loop import EduardoAgentLoop
        from t074_dppo_probe.eduardo_hooks import resolved_per_turn_cap
        from verl.experimental.agent_loop.agent_loop import DictConfigWrap
        from verl.utils.dataset.rl_dataset import RLHFDataset

        loop = EduardoAgentLoop(
            trainer_config=DictConfigWrap(config), server_manager=None, tokenizer=tokenizer, processor=None,
            dataset_cls=RLHFDataset, data_config=DictConfigWrap(config.data))
        with open(os.path.join(os.environ["T074_LOGS_DIR"], "toy_agent_loop_cap.txt"), "w") as fh:
            fh.write(str(resolved_per_turn_cap(loop)))
        self.rollout_replicas = [ToyReplica(server)]
        self.scenario = os.environ.get("T074_TOY_SCENARIO", "normal")
        self.calls = 0

    def generate_sequences(self, prompts):
        from t074_dppo_probe.eduardo_hooks import record_inline_grading

        self.calls += 1
        ray.get(self.rollout_replicas[0].servers[0].assert_awake.remote())
        if self.scenario == "gpu_breach":
            occupy_gpu(1, 70_000)
            time.sleep(600)
        if self.scenario == "crash":
            raise ValueError("toy crash in generation")
        if self.scenario == "oom":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 4.74 GiB")
        if self.scenario == "actor_killed":
            os._exit(9)
        n, p_len, r_len = len(prompts), 6, 8
        assert n == 64
        gen = torch.Generator().manual_seed(self.calls)
        ids = torch.randint(1, 256, (n, p_len + r_len), generator=gen)
        mask = torch.ones_like(ids)
        rm = torch.zeros(n, r_len)
        rm[:, -1] = lesson_scores(self.calls, self.scenario)
        now = time.time()
        for _ in range(n):
            record_inline_grading(now, time.time(), True)
        import numpy as np

        return DataProto.from_dict(
            tensors={
                "prompts": ids[:, :p_len], "responses": ids[:, p_len:], "response_mask": mask[:, p_len:],
                "input_ids": ids, "attention_mask": mask, "position_ids": torch.arange(p_len + r_len).repeat(n, 1),
                "rm_scores": rm, "rollout_log_probs": torch.full((n, r_len), -5.5),
            },
            non_tensors={"multi_modal_inputs": np.array([{} for _ in range(n)], dtype=object)},
            meta_info={"timing": {}, "reward_extra_keys": []},
        )


# ------------------------------------------------------------------ replaces RayPPOTrainer.init_workers

def toy_init_workers(self):
    from verl.checkpoint_engine import CheckpointEngineManager
    from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
    from verl.single_controller.ray.base import create_colocated_worker_cls
    from verl.utils.config import omega_conf_to_dataclass

    pool = RayResourcePool(process_on_nodes=[4], use_gpu=False, max_colocate_count=1)
    worker = RayClassWithInitArgs(
        cls=ray.remote(CpuTrainWorker), config=self.config.actor_rollout_ref, role="actor_rollout")
    group = RayWorkerGroup(
        resource_pool=pool, ray_cls_with_init=create_colocated_worker_cls({"actor_rollout": worker}), device_name="cpu")
    self.actor_rollout_wg = group.spawn(prefix_set={"actor_rollout"})["actor_rollout"]
    self.actor_rollout_wg.init_model()  # disappears when a hook drops the @register marker

    corrupt = os.environ.get("T074_TOY_SCENARIO") == "corrupt_sync"
    server = ray.remote(num_cpus=0)(make_toy_server_class()).options(name=SERVER_NAME).remote(corrupt)
    self.async_rollout_manager = ToyLessons(self.config, self.tokenizer, server)
    self.checkpoint_manager = CheckpointEngineManager(
        config=omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine),
        trainer=self.actor_rollout_wg,
        replicas=self.async_rollout_manager.rollout_replicas,
    )
    self.checkpoint_manager.sleep_replicas()
