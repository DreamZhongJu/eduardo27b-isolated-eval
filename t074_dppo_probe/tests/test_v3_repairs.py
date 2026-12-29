"""Direct v3 regression contracts for real veRL/EduardoRL interfaces.

These tests deliberately import the checked-in veRL 0.7.1 and EduardoRL source
when the scratch bundle is present.  They avoid GPU/model calls and use only
small tensors or subprocess-free contract objects.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from t074_dppo_probe.verification_probes import (
    ZeroAdvantageStop,
    check_minibatch_advantages_global,
    map_rollout_parameter_name,
    resolve_parameter_name_mapping,
)


def test_v3_exception_pickle_and_mapping_contract():
    exc = ZeroAdvantageStop(1, 2)
    restored = pickle.loads(pickle.dumps(exc))
    assert type(restored) is type(exc)
    assert restored.reason_code == exc.reason_code
    assert map_rollout_parameter_name("language_model.model.layers.0.q_proj.weight") == (
        "model.language_model.layers.0.q_proj.weight"
    )
    assert resolve_parameter_name_mapping(
        ["language_model.model.layers.0.q_proj.weight"],
        ["model.language_model.layers.0.q_proj.weight"],
    )


def test_v3_global_advantage_count_does_not_stop_local_zero_rank():
    import torch

    # This simulates a rank that owns an all-zero slice while another rank has
    # non-zero examples.  The injected all-reduce count keeps the minibatch.
    out = check_minibatch_advantages_global(
        torch.zeros(8), step=1, minibatch_idx=0, all_reduce_count_fn=lambda local: 3
    )
    assert out["global_nonzero_advantage_elements"] == 3


def test_v3_real_eduardo_agent_loop_source_has_662_budget_path():
    root = Path(__file__).parents[2]
    source = root / "edu" / "eduardo" / "eduardo_agent_loop.py"
    if not source.is_file():
        pytest.skip("scratch bundle does not include EduardoRL source")
    text = source.read_text(encoding="utf-8")
    assert "max_tokens_per_turn" in text
    assert "max_thinking_tokens_per_turn" in text
    assert "max_tokens" in text and "max_thinking_tokens" in text


def test_v3_real_verl_http_server_class_name_is_used():
    root = Path(__file__).parents[2]
    source = root / "verl" / "verl" / "workers" / "rollout" / "vllm_rollout" / "vllm_async_server.py"
    if not source.is_file():
        pytest.skip("scratch bundle does not include veRL source")
    text = source.read_text(encoding="utf-8")
    assert "class vLLMHttpServer" in text
    assert "class vLLMHttpServerBase" not in text

