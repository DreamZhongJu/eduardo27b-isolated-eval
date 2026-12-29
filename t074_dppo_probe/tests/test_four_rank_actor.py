"""Four gloo ranks running the real ``DataParallelPPOActor.update_policy`` on FSDP2 + CPUOffloadPolicy (R9, minor 3, 4)."""
from __future__ import annotations

import json
import os

import pytest

from t074_dppo_probe.constants import PPO_MINI_BATCH_SIZE, ROLLOUT_N, TRAIN_BATCH_SIZE
from t074_dppo_probe.probe_trainer_entry import minibatch_composition, two_problem_minibatch_order
from t074_dppo_probe.verification_probes import ProbeStopError

LESSONS = TRAIN_BATCH_SIZE * ROLLOUT_N


# --------------------------------------------------------------------------- order (no torch.distributed)

def test_r9_native_order_mixes_problems_and_ours_does_not():
    uids = [f"u{p}" for p in range(4) for _ in range(16)]
    # Native order: rank 0 holds only problem 0, so minibatch 0 is 8 lessons of each of the 4 problems.
    assert minibatch_composition(uids, dp_size=4) == [{f"problem_{p}": 8 for p in range(4)}] * 2
    order = two_problem_minibatch_order(uids, dp_size=4)
    assert sorted(order) == list(range(LESSONS))
    got = minibatch_composition([uids[i] for i in order], dp_size=4)
    assert [sorted(c.values()) for c in got] == [[ROLLOUT_N] * PPO_MINI_BATCH_SIZE] * 2
    assert not set(got[0]) & set(got[1])
    with pytest.raises(ProbeStopError):
        two_problem_minibatch_order(uids[:-1] + ["u0"], dp_size=4)


# --------------------------------------------------------------------------- four ranks

def _rank_main(rank, port, actor_cfg, out_dir, scenario):
    import torch
    import torch.distributed as dist

    import toy_cluster
    from t074_dppo_probe.verification_probes import independent_grad_l2_norm_fp64
    from t074_dppo_probe.weight_probe import build_probe_plan, read_training_window, to_bf16, take_flat
    from t074_dppo_probe.worker_probes import install_dp_actor_probes, probe_state
    from torch.distributed._composable.fsdp import CPUOffloadPolicy, fully_shard
    from torch.distributed.device_mesh import init_device_mesh
    from verl import DataProto
    from verl.utils.config import omega_conf_to_dataclass
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    from omegaconf import OmegaConf

    torch.set_num_threads(1)
    toy_cluster.patch_cpu_streams()
    store = dist.TCPStore("127.0.0.1", port, is_master=False)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=4)
    install_dp_actor_probes(require_verl=True)

    torch.manual_seed(3)
    module = toy_cluster.ToyTutor(vocab=256)
    original = {n: p.detach().clone() for n, p in module.named_parameters()}
    mesh, policy = init_device_mesh("cpu", (4,)), CPUOffloadPolicy(pin_memory=False)
    for layer in module.model.language_model.layers:
        fully_shard(layer, mesh=mesh, offload_policy=policy)
    fully_shard(module, mesh=mesh, offload_policy=policy)

    result = {"rank": rank}
    if scenario == "readback":  # minor 4: CPU-offloaded shard -> move to the mesh device -> full_tensor()
        shapes = {n: list(p.shape) for n, p in module.named_parameters()}
        ranks = [{k: list(v.shape) for k, v in r.items()} for r in toy_cluster.to_vllm_ranks(original)]
        plan = build_probe_plan(shapes, ranks)
        got = read_training_window(dict(module.named_parameters()), plan)
        result["equal"] = all(
            torch.equal(got[e["hf_name"]], to_bf16(take_flat(original[e["hf_name"]], e["coords"]))) for e in plan["tensors"])
        result["tensors"] = len(got)
    else:
        optimizer = torch.optim.AdamW(module.parameters(), lr=1e-6, betas=(0.9, 0.95), eps=1e-15)
        actor = DataParallelPPOActor(
            config=omega_conf_to_dataclass(OmegaConf.create(actor_cfg)), actor_module=module, actor_optimizer=optimizer)

        # 4 problems x 16 lessons; problem 0 has 16 identical rewards, so its advantages are all zero.
        rewards = torch.rand(4, 16, generator=torch.Generator().manual_seed(1))
        rewards[0] = 0.25
        if scenario == "all_zero_minibatch":
            rewards[1] = 0.5
        adv = (rewards - rewards.mean(1, keepdim=True)).reshape(-1)
        if scenario == "native_order":  # rank 0 then holds nothing but problem 0
            order = list(range(LESSONS))
        else:
            order = two_problem_minibatch_order([f"u{i // 16}" for i in range(LESSONS)], dp_size=4)
        mine = torch.tensor(order[rank * 16: (rank + 1) * 16])
        ids = torch.randint(1, 256, (LESSONS, 14), generator=torch.Generator().manual_seed(2))
        mask = torch.ones_like(ids)
        data = DataProto.from_dict(tensors={
            "responses": ids[mine, 6:], "response_mask": mask[mine, 6:], "input_ids": ids[mine],
            "attention_mask": mask[mine], "position_ids": torch.arange(14).repeat(16, 1),
            "old_log_probs": torch.full((16, 8), -5.5), "advantages": adv[mine].unsqueeze(1).expand(16, 8).clone(),
        }, meta_info={"temperature": 1.0})
        result["local_nonzero"] = int(torch.count_nonzero(data.batch["advantages"]))
        if scenario == "one_rank_nan_gradient" and rank == 2:
            # Only this rank's local gradient shard is broken, after FSDP2 has already reduced it.
            real = actor._optimizer_step.__func__

            def poisoned():
                p = next(p for n, p in module.named_parameters() if n.endswith("layers.0.mlp.gate_proj.weight"))
                p.grad.to_local().reshape(-1)[0] = float("nan")
                return real(actor)

            actor._optimizer_step = poisoned
        if scenario == "one_rank_local_error" and rank == 1:
            optimizer.step = lambda *a, **k: None  # no optimizer state appears on this rank only
        try:
            actor.update_policy(data)
            st = probe_state(actor)
            result.update(ok=True, updates=st["optim_step_count"], minibatches=st["last_minibatches"],
                          clip=st["first_clip_verification"], independent=independent_grad_l2_norm_fp64([]))
        except Exception as exc:
            result.update(ok=False, type=type(exc).__name__, reason=getattr(exc, "reason_code", None))
    with open(os.path.join(out_dir, f"{rank}.json"), "w") as fh:
        json.dump(result, fh)
    dist.barrier()  # a rank that raised alone would leave the others hanging before this point
    dist.destroy_process_group()


@pytest.fixture
def run_ranks(composed_config, short_dir, monkeypatch):
    import torch.multiprocessing as mp
    from omegaconf import OmegaConf
    from torch.distributed import TCPStore

    from t074_dppo_probe.tests.conftest import STUBS

    monkeypatch.syspath_prepend(str(STUBS))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    actor_cfg = OmegaConf.to_container(composed_config.final.actor_rollout_ref.actor, resolve=True)
    assert actor_cfg["ppo_mini_batch_size"] == PPO_MINI_BATCH_SIZE
    actor_cfg["ppo_mini_batch_size"] = PPO_MINI_BATCH_SIZE * ROLLOUT_N // 4  # as fsdp_workers.py:249-250

    def run(scenario):
        # The parent owns the rendezvous server, so no other process can take the port in between.
        store = TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
        ctx = mp.start_processes(_rank_main, args=(store.port, actor_cfg, str(short_dir), scenario), nprocs=4, join=False,
                                 start_method="spawn")
        import time

        deadline = time.monotonic() + 100
        while not ctx.join(timeout=5):
            if time.monotonic() > deadline:
                for p in ctx.processes:
                    p.kill()
                pytest.fail(f"{scenario}: ranks are hanging")
        return [json.loads((short_dir / f"{r}.json").read_text()) for r in range(4)]

    return run


@pytest.mark.real_stack
def test_r9_one_problem_with_identical_rewards_passes(run_ranks):
    for r in run_ranks("one_flat_problem"):
        assert r["ok"] and r["updates"] == 2, r
        assert [m["lessons"] for m in r["minibatches"]] == [32, 32]
        # minibatch 0 = flat problem + normal problem: 16 lessons x 8 tokens carry a signal
        assert [m["nonzero_advantage_elements"] for m in r["minibatches"]] == [128, 256]
        assert r["clip"]["passed"] is True


@pytest.mark.real_stack
def test_r9_a_rank_without_any_signal_is_not_a_stop(run_ranks):
    out = run_ranks("native_order")
    assert out[0]["local_nonzero"] == 0
    assert all(r["ok"] and r["updates"] == 2 for r in out), out


@pytest.mark.real_stack
def test_r9_a_minibatch_flat_on_every_rank_stops_everyone(run_ranks):
    out = run_ranks("all_zero_minibatch")
    assert {(r["ok"], r["type"], r["reason"]) for r in out} == {(False, "ZeroAdvantageStop", "not_verified_zero_advantage")}


@pytest.mark.real_stack
@pytest.mark.parametrize("scenario,reason", [
    ("one_rank_nan_gradient", "nonfinite_grad"),
    ("one_rank_local_error", "skipped_update_no_optimizer_state"),
])
def test_minor3_a_failure_on_one_rank_raises_on_all_four(run_ranks, scenario, reason):
    out = run_ranks(scenario)
    assert {(r["ok"], r["reason"]) for r in out} == {(False, reason)}, out


@pytest.mark.real_stack
def test_minor4_readback_of_cpu_offloaded_shards(run_ranks):
    out = run_ranks("readback")
    assert all(r["equal"] and r["tensors"] >= 3 for r in out), out
