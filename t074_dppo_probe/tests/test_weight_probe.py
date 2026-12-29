"""Weight-sync probe: 27B names (R6), sleep state (R7), bf16 crossings at lr=1e-6 (R8)."""
from __future__ import annotations

import json

import pytest
import torch

from t074_dppo_probe import weight_probe as wp
from t074_dppo_probe.tests.qwen35_27b_names import hf_shapes, rollout_shapes
from t074_dppo_probe.verification_probes import WeightSyncVerificationError

LM = "model.language_model.layers."


# --------------------------------------------------------------------------- R6

def test_r6_all_27b_names_map_to_vllm_names_and_back():
    hf, ro = hf_shapes(), rollout_shapes()
    assert len(hf) == 1184
    assert {wp.hf_to_rollout_name(n) for n in hf} == set(ro)
    back = [n for r in ro for n in wp.rollout_to_hf_names(r)]
    assert sorted(back) == sorted(hf)
    cov = wp.language_name_hit_rate(list(hf), list(ro))
    assert cov["hit_rate"] == 1.0 and cov["language_names"] == 1184 - 27 * 12 - 9


def test_r6_plan_uses_real_27b_tensors_and_stays_small():
    plan = wp.build_probe_plan(hf_shapes(), [rollout_shapes()] * 4)
    kinds = [t["kind"] for t in plan["tensors"]]
    assert kinds.count("norm") >= 1 and kinds.count("linear") >= 2
    assert {t["split"] for t in plan["tensors"]} == {"replicated", "row", "col"}
    for t in plan["tensors"]:
        owners = {wp.owner_and_local_index(t, c, 4)[0] for c in t["coords"]}
        assert owners == ({None} if t["kind"] == "norm" else {0, 1, 2, 3})
        assert len(t["coords"]) <= wp.SYNC_PROBE_WINDOW_PER_TENSOR


def test_r6_unmapped_names_stop_the_run():
    hf = hf_shapes()
    # v2 compared HF names with rollout names directly; a rollout model using HF names must not pass either
    with pytest.raises(WeightSyncVerificationError) as exc:
        wp.build_probe_plan(hf, [dict(hf)] * 4)
    assert exc.value.reason_code == "probe_name_mapping_miss"
    short = {k: v for k, v in rollout_shapes().items() if ".layers.10." not in k and ".layers.11." not in k}
    with pytest.raises(WeightSyncVerificationError) as exc:
        wp.build_probe_plan(hf, [rollout_shapes()] * 3 + [short])
    assert exc.value.reason_code == "probe_name_mapping_miss"
    with pytest.raises(WeightSyncVerificationError):
        wp.hf_to_rollout_name("something.else.weight")


def test_r6_wrong_tp_shape_stops_the_run():
    # Row-parallel layers left unsplit, as if the engine ran with TP=1
    bad = {k: ([v[0], v[1] * 4] if k.endswith(("down_proj.weight", "o_proj.weight", "out_proj.weight")) else v)
           for k, v in rollout_shapes().items()}
    with pytest.raises(WeightSyncVerificationError) as exc:
        wp.build_probe_plan(hf_shapes(), [bad] * 4)
    assert exc.value.reason_code == "probe_shape_mismatch"


# --------------------------------------------------------------------------- R7 / R8 on the toy network

real_stack = pytest.mark.real_stack


@pytest.fixture
def toy(monkeypatch):
    """FP32 network with the 27B names, a toy TP=4 engine whose weights vanish on level-2 sleep, and a plan."""
    from t074_dppo_probe.tests.conftest import STUBS

    monkeypatch.syspath_prepend(str(STUBS))
    import toy_cluster

    torch.manual_seed(0)
    model = toy_cluster.ToyTutor(vocab=256)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16))  # training starts from a bf16 checkpoint
    engine = toy_cluster.make_toy_engine()
    engine.load({n: p.detach() for n, p in model.named_parameters()})
    shapes = {n: list(p.shape) for n, p in model.named_parameters()}
    plan = wp.build_probe_plan(shapes, [w.t074_rollout_metadata()["shapes"] for w in engine.workers])
    return toy_cluster, model, engine, plan


def _train(model, steps, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-15, weight_decay=0.0)
    for i in range(steps):
        opt.zero_grad()
        ids = torch.randint(1, 256, (4, 12), generator=torch.Generator().manual_seed(i))
        model(ids).logits.logsumexp(-1).mean().backward()
        opt.step()


def _one_step(model, engine, plan, *, lr=1e-6, sync=True, corrupt=False):
    params = dict(model.named_parameters())
    for w in engine.workers:
        w.t074_stash_window(plan)  # awake: right after generation
        w.sleep(2)
    before = wp.read_training_window(params, plan)
    _train(model, 2, lr)
    selection = wp.select_crossed_coords(plan, before, wp.read_training_window(params, plan))
    stale = None if sync else _hf_from(before, params, plan)
    engine.load(stale or {n: p.detach() for n, p in params.items()})
    if corrupt:
        for t in engine.workers[2]._weights.values():
            t.add_(1.0)
    small = wp.narrow_plan(plan, selection["selected"])
    replies = [w.t074_read_selected(small) for w in engine.workers]
    return wp.verify_weight_sync(
        plan, selection, [{"rank": r["rank"], "values": r["stashed"]} for r in replies],
        [{"rank": r["rank"], "values": r["current"]} for r in replies]), selection


def _hf_from(before, params, plan):
    out = {n: p.detach().clone() for n, p in params.items()}
    for e in plan["tensors"]:
        out[e["hf_name"]].reshape(-1)[torch.tensor(e["coords"])] = before[e["hf_name"]].float()
    return out


@real_stack
def test_r7_reading_a_sleeping_engine_raises_so_order_matters(toy):
    toy_cluster, _model, engine, plan = toy
    for w in engine.workers:
        assert w.t074_stash_window(plan)["stashed"] > 0
        w.sleep(2)
        with pytest.raises(toy_cluster.EngineAsleep):
            w.t074_stash_window(plan)


@real_stack
def test_r8_two_updates_at_1e_6_are_seen_without_false_alarm(toy):
    _tc, model, engine, plan = toy
    norms = {n: p.detach().to(torch.bfloat16).clone() for n, p in model.named_parameters() if "layernorm" in n}
    result, selection = _one_step(model, engine, plan)
    assert result["mismatched_elements"] == result["pre_sync_mismatched_elements"] == 0
    assert result["changed_elements"] > 0 and result["loaded_verified"] is True
    assert result["norm_checked_elements"] > 0 and result["tp_ranks_checked"] == 4
    # Norm weights sit near 1.0: two 1e-6 steps cannot cross a 2**-7 tick, which v2 reported as a failed sync.
    params = dict(model.named_parameters())
    assert all(torch.equal(v, params[n].detach().to(torch.bfloat16)) for n, v in norms.items())
    assert all(len(c) <= 64 for c in selection["selected"].values())
    assert '"before"' not in json.dumps(result) and result["raw_weight_values_exported"] is False


@real_stack
def test_r8_no_crossing_is_not_verified_rather_than_failed(toy):
    _tc, model, engine, plan = toy
    result, _ = _one_step(model, engine, plan, lr=0.0)
    assert result["loaded_verified"] is False and result["evidence"] == "not_verified_no_bf16_crossing"


@real_stack
@pytest.mark.parametrize("fault", [{"sync": False}, {"corrupt": True}])
def test_r8_stale_or_corrupt_rollout_weights_are_a_mismatch(toy, fault):
    _tc, model, engine, plan = toy
    with pytest.raises(WeightSyncVerificationError) as exc:
        _one_step(model, engine, plan, **fault)
    assert exc.value.reason_code == "weight_sync_mismatch"


@real_stack
def test_r8_probe_never_copies_a_whole_tensor(toy, monkeypatch):
    _tc, model, engine, plan = toy
    biggest = max(p.numel() for p in model.parameters())
    window = max(len(t["coords"]) for t in plan["tensors"])
    assert window < biggest
    sizes = []
    for name in ("clone", "cpu"):
        real = getattr(torch.Tensor, name)
        monkeypatch.setattr(torch.Tensor, name, lambda t, *a, _r=real, **k: (sizes.append(t.numel()), _r(t, *a, **k))[1])
    params = dict(model.named_parameters())
    before = wp.read_training_window(params, plan)
    wp.select_crossed_coords(plan, before, before)
    for w in engine.workers:
        w.t074_stash_window(plan)
    assert max(sizes, default=0) <= window
