"""Regression tests kept from the first rework: vLLM child process (B3), payload cleaning (B4), T-023 pool schema and
EduardoRL row format (B5, B6), serving defaults and required environment variables.

The same hooks on the real EduardoRL modules are covered in ``test_verl_ray_contracts.py`` and ``test_launch_e2e.py``.
"""
from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import resource
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from t074_dppo_probe.config_builder import VLLM_WORKER_EXTENSION_CLS, build_serving_specs
from t074_dppo_probe.constants import REQUIRED_RUNTIME_ENV_VARS
from t074_dppo_probe.dataset_pool import (
    build_eduardo_row,
    load_frozen_teacher_prompt,
    select_deterministic_probe_problems,
)
from t074_dppo_probe.eduardo_hooks import install_eduardo_payload_hooks
from t074_dppo_probe.no_write_guard import (
    build_colocate_zmq_handle,
    build_isolated_env,
    cleanup_ephemeral_dirs,
    prepare_isolated_layout,
)
from t074_dppo_probe.sanitize_guard import StudentUnclosedTagStopError, sanitize_teacher_visible_text
from t074_dppo_probe.weight_probe import decode_bf16

NORM_HF = "model.language_model.layers.0.input_layernorm.weight"
NORM_VLLM = "language_model.model.layers.0.input_layernorm.weight"


def _make_non_tmp_dir(request: pytest.FixtureRequest) -> Path:
    base = Path.home() / "tmp" / f"t074_ri_{os.getpid()}_{abs(hash(request.node.name)) % 100000}"
    base.mkdir(parents=True, exist_ok=True)
    request.addfinalizer(lambda: shutil.rmtree(base, ignore_errors=True))
    return base


def _find_cu04_eduardorl_dir() -> Path | None:
    cand = Path.home() / "项目" / "数学迁移" / "代码与工作树" / "EduardoRL_A组源码_20261117"
    return cand if (cand / "eduardo" / "configs" / "eduardo_base.yaml").is_file() else None


# ---------------------------------------------------------------------------
# B3: Real multiprocessing(spawn) test for T074vLLMColocateWorkerExtension
# ---------------------------------------------------------------------------

def _spawn_vllm_extension_child(env_updates: dict[str, str], device_uuid: str, plan: dict[str, Any], q: Any) -> None:
    """Runs in a fresh spawned process, as vLLM's ``mp`` executor starts its workers."""
    os.environ.update(env_updates)
    import importlib
    import torch

    mod_name, cls_name = VLLM_WORKER_EXTENSION_CLS.rsplit(".", 1)
    ext_cls = getattr(importlib.import_module(mod_name), cls_name)

    class _FakeVLLMWorker(ext_cls):
        def __new__(cls):  # the real one patches vLLM internals
            return object.__new__(cls)

        def __init__(self) -> None:
            self.device_uuid = device_uuid
            self.rank = 0
            norm = torch.nn.Parameter(torch.linspace(-1e-3, 1e-3, 128, dtype=torch.bfloat16))
            self.model_runner = SimpleNamespace(model=SimpleNamespace(named_parameters=lambda: [(NORM_VLLM, norm)]))

    w = _FakeVLLMWorker()
    handle = w._get_zmq_handle()
    stash = w.t074_stash_window(plan)
    reply = w.t074_read_selected(plan)
    too_many = {"tp": 1, "tensors": [{**plan["tensors"][0], "coords": list(range(65))}]}
    cap_rejected = False
    try:
        w.t074_read_selected(too_many)
    except ValueError:
        cap_rejected = True
    q.put({"pid": os.getpid(), "handle": handle, "rlimit_core": list(resource.getrlimit(resource.RLIMIT_CORE)),
           "meta": w.t074_rollout_metadata(), "stash": stash, "reply": reply, "cap_rejected": cap_rejected})


def test_b3_spawn_subprocess_vllm_extension_zmq_core_limit_and_sampled_rpc(request):
    work_root = _make_non_tmp_dir(request)
    layout = prepare_isolated_layout(work_root / "b3run", permitted_ray_parents=(work_root, work_root.parent))
    try:
        env = build_isolated_env(
            layout,
            cpu_threads=8,
            eduardorl_dir=work_root / "EduardoRL",
            serving_api_key="DUMMY",
            student_api_base="http://127.0.0.1:18101/v1",
            judge_api_base="http://127.0.0.1:18103/v1",
            require_runtime_vars=True,
        )
        dev_uuid = "GPU-spawn-b3-0001"
        expected_sender_handle = build_colocate_zmq_handle(
            layout.zmq_dir, dev_uuid, permitted_roots=(layout.run_dir, layout.raytmp)
        )
        plan = {"tp": 1, "tensors": [{"hf_name": NORM_HF, "rollout_name": NORM_VLLM, "hf_shape": [128],
                                       "split": "replicated", "kind": "norm", "coords": [0, 1, 7, 15, 63]}]}

        ctx = multiprocessing.get_context("spawn")
        q = ctx.Queue()
        proc = ctx.Process(
            target=_spawn_vllm_extension_child,
            args=(
                {
                    "T074_ZMQ_DIR": env["T074_ZMQ_DIR"],
                    "T074_PERMITTED_ROOT": env["T074_PERMITTED_ROOT"],
                    "T074_RAY_TMP": env["T074_RAY_TMP"],
                    "PYTHONPATH": env["PYTHONPATH"],
                },
                dev_uuid,
                plan,
                q,
            ),
        )
        proc.start()
        proc.join(timeout=60)
        assert proc.exitcode == 0, f"Spawned child exited with {proc.exitcode}"
        child_res = q.get(timeout=5)

        assert child_res["pid"] != os.getpid()
        assert child_res["handle"] == expected_sender_handle
        assert not child_res["handle"].startswith("ipc:///tmp")
        assert str(layout.zmq_dir) in child_res["handle"]
        assert child_res["rlimit_core"] == [0, 0]
        assert child_res["cap_rejected"] is True
        assert child_res["meta"]["shapes"] == {NORM_VLLM: [128]} and child_res["stash"] == {"rank": 0, "stashed": 5}
        assert decode_bf16(child_res["reply"]["current"][NORM_VLLM]).numel() == 5
        assert child_res["reply"]["current"] == child_res["reply"]["stashed"]
    finally:
        cleanup_ephemeral_dirs(layout)


# ---------------------------------------------------------------------------
# B4 + Minor 2: 662 truncated thinking, judge/student hooks, _analyze_teacher_turn, worker guards
# ---------------------------------------------------------------------------

def test_b4_truncated_thinking_and_actual_judge_student_hooks_preserve_thinking_stats(monkeypatch):
    # 1. 662-token truncated thinking (no <think>, no </think>) MUST return ""
    assert sanitize_teacher_visible_text("Let me reason privately: the final answer is 42...", assume_thinking=True) == ""
    assert sanitize_teacher_visible_text("private chain</think>Visible hint.", assume_thinking=True) == "Visible hint."

    # 2. Full realistic EduardoRL reward_function flow:
    #    - reward_function passes strip_teacher_controls() output into judge_quality.majority_vote
    #    - reward_function passes RAW msgs into correctness._build_final_attempt_messages
    #    - reward_function runs _analyze_teacher_turn on RAW msgs (needs <think> intact!)
    captured_judge_msgs: list[Any] = []
    captured_thinking_len: list[int] = []

    class FakeInteraction:
        @staticmethod
        def _flip_perspective(student_system, messages):
            return messages

    async def fake_majority_vote(*, messages, problem, answer, **kw):
        captured_judge_msgs.append(messages)
        return ("OK", "OK", {"no_leak": "ok", "teaching": "ok"})

    def fake_build_final_attempt_messages(messages, problem, transfer_problem=None, omit_teacher_turns=False):
        out = [{"role": "system", "content": f"Student sys: {problem}"}]
        for m in messages:
            if m["role"] == "assistant":
                out.append({"role": "user", "content": "(hidden)" if omit_teacher_turns else m["content"]})
            elif m["role"] == "user":
                out.append({"role": "assistant", "content": m["content"]})
        out.append({"role": "user", "content": "Now solve it."})
        return out

    fake_jq = SimpleNamespace(majority_vote=fake_majority_vote)
    fake_corr = SimpleNamespace(_build_final_attempt_messages=fake_build_final_attempt_messages)

    async def fake_reward_func(data_source=None, solution_str=None, ground_truth=None, extra_info=None, messages=None, **kw):
        msgs = messages or (extra_info or {}).get("messages") or (solution_str if isinstance(solution_str, list) else [])
        # Simulate EduardoRL reward_function.py:643-648 which ONLY strips <think> (leaving <cs_bsp_memory> and [Spine]!)
        naive_judge_msgs = []
        for m in msgs:
            if m["role"] == "assistant":
                c = m["content"]
                if "</think>" in c:
                    c = c.split("</think>", 1)[-1]
                naive_judge_msgs.append({**m, "content": c})
            else:
                naive_judge_msgs.append(m)
        await fake_jq.majority_vote(messages=naive_judge_msgs, problem="P", answer="42")
        final_unmasked = fake_corr._build_final_attempt_messages(msgs, "P", omit_teacher_turns=False)
        final_masked = fake_corr._build_final_attempt_messages(msgs, "P", omit_teacher_turns=True)
        # Simulate reward_function.py:723 _analyze_teacher_turn on raw `msgs`
        for m in msgs:
            if m["role"] == "assistant" and "</think>" in m["content"]:
                captured_thinking_len.append(len(m["content"].split("</think>", 1)[0]))
        return {"score": 0.5, "final_unmasked": final_unmasked, "final_masked": final_masked}

    fake_rw = SimpleNamespace(eduardo_reward_func=fake_reward_func)

    status = install_eduardo_payload_hooks(
        interaction_cls=FakeInteraction, reward_module=fake_rw, judge_quality_module=fake_jq,
        correctness_module=fake_corr, agent_loop_cls=type("Loop", (), {}))
    assert all(status.values())
    monkeypatch.delenv("T074_LOGS_DIR", raising=False)
    raw_msgs = [
        {
            "role": "assistant",
            "content": "<think>deep secret derivation</think>\n[Spine] s1\n<cs_bsp_memory>mem1</cs_bsp_memory>Hint: factor.",
        },
        {"role": "user", "content": "[Plan] I will factor it."},
        {"role": "assistant", "content": "Truncated private thinking at 662 cap with no think tags"},
    ]
    res = asyncio.run(fake_rw.eduardo_reward_func(extra_info={"messages": raw_msgs}))

    # Verify judge saw ZERO private tags and truncated turn became ""
    assert len(captured_judge_msgs) == 1
    j_seen = captured_judge_msgs[0]
    assert j_seen[0]["content"] == "Hint: factor."
    assert j_seen[2]["content"] == ""
    for bad_tok in ("<think>", "</think>", "<cs_bsp_memory>", "[Spine]", "[State]", "[Phase]", "Truncated private"):
        assert bad_tok not in json.dumps(j_seen)

    # Verify post-test student (both unmasked and masked) saw ZERO private tags
    assert res["final_unmasked"][1]["content"] == "Hint: factor."
    assert res["final_unmasked"][3]["content"] == ""
    assert res["final_masked"][1]["content"] == "(hidden)"
    for bad_tok in ("<think>", "</think>", "<cs_bsp_memory>", "[Spine]", "Truncated private"):
        assert bad_tok not in json.dumps(res["final_unmasked"])

    # Verify raw msgs preserved for _analyze_teacher_turn thinking-token stats!
    assert captured_thinking_len and captured_thinking_len[0] > 0

    # Verify student unclosed tag in kwargs["messages"], extra_info, AND list solution_str ALL stop BEFORE scoring
    calls_before = len(captured_judge_msgs)
    bad_student = [{"role": "user", "content": "wait <cs_bsp_memory>unclosed"}]
    with pytest.raises(StudentUnclosedTagStopError):
        asyncio.run(fake_rw.eduardo_reward_func(messages=bad_student))
    with pytest.raises(StudentUnclosedTagStopError):
        asyncio.run(fake_rw.eduardo_reward_func(extra_info={"messages": bad_student}))
    with pytest.raises(StudentUnclosedTagStopError):
        asyncio.run(fake_rw.eduardo_reward_func(solution_str=bad_student))
    assert len(captured_judge_msgs) == calls_before


# ---------------------------------------------------------------------------
# B5 & B6: Real T-023 schema + EduardoRL process_dataset.py row contract
# ---------------------------------------------------------------------------

def test_b5_b6_real_t023_schema_and_author_eduardo_row_contract(request):
    work_root = _make_non_tmp_dir(request)
    pool_ids = work_root / "pool_ids.jsonl"
    measured = work_root / "routeA_stage2_measured.jsonl"

    pool_ids.write_text(
        "\n".join(json.dumps({"source_id": f"src_{i:03d}"}) for i in (3, 1, 2)) + "\n",
        encoding="utf-8",
    )
    # Exact real T-023 field names: n_scored=16, n_correct_hybrid, p_new, source_problem/source_answer,
    # transfer_problem/transfer_answer (NO pre_solve_rate or pre_denom keys!)
    t023_rows = [
        {
            "source_id": "src_002",
            "source_problem": "Solve 2x = 6",
            "source_answer": "3",
            "llama8b_solve_rate": 0.25,
            "variants": [
                {
                    "variant_id": "pt_z",
                    "origin": "paper_transfer",
                    "transfer_problem": "Solve 2y = 8",
                    "transfer_answer": "4",
                    "n_scored": 16,
                    "n_correct_hybrid": 6,
                    "p_new": 0.375,
                },
                {
                    "variant_id": "pt_a",
                    "origin": "paper_transfer",
                    "problem": "Solve 3y = 9",
                    "answer": "3",
                    "n_scored": 16,
                    "n_correct_hybrid": 4,
                    "p_new": 0.25,
                },
            ],
        },
        {
            "source_id": "src_001",
            "source_problem": "Solve x + 1 = 2",
            "source_answer": "1",
            "variants": [
                {
                    "variant_id": "pt_1",
                    "origin": "paper_transfer",
                    "problem": "Solve y + 2 = 5",
                    "answer": "3",
                    "n_scored": 16,
                    "n_correct_hybrid": 2,
                    "p_new": 0.125,
                }
            ],
        },
    ]
    measured.write_text("\n".join(json.dumps(r) for r in t023_rows) + "\n", encoding="utf-8")

    selected, manifest = select_deterministic_probe_problems(pool_ids, measured, num_problems=2)
    assert [r.source_id for r in selected] == ["src_001", "src_002"]
    assert selected[0].pre_solve_rate_transfer == pytest.approx(2 / 16)
    assert selected[1].variant_id == "pt_a"
    assert selected[1].pre_solve_rate_transfer == pytest.approx(4 / 16)
    assert selected[1].pre_solve_rate_original == pytest.approx(0.25)

    # Invalid n_scored != 16 MUST fail closed
    bad_meas = work_root / "bad_measured.jsonl"
    bad_row = json.loads(json.dumps(t023_rows[1]))
    bad_row["variants"][0]["n_scored"] = 8
    bad_meas.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="n_scored==16"):
        select_deterministic_probe_problems(pool_ids, bad_meas, num_problems=1)

    # B6: fail-closed if no frozen teacher_prompt.txt
    with pytest.raises(FileNotFoundError):
        build_eduardo_row(selected[0], split="train")
    with pytest.raises(FileNotFoundError):
        load_frozen_teacher_prompt(work_root / "nonexistent_eduardo")

    edu_dir = _find_cu04_eduardorl_dir()
    if edu_dir is None:
        edu_dir = work_root / "fake_edu"
        tp = edu_dir / "eduardo" / "configs" / "prompts" / "teacher_prompt.txt"
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text("Author prompt ending with <end_of_conversation>.\nProblem: {problem}\n", encoding="utf-8")

    row = build_eduardo_row(selected[0], split="train", eduardorl_dir=edu_dir)
    # Exact match with EduardoRL/eduardo/process_dataset.py required fields
    assert row["agent_name"] == "eduardo_agent"
    assert row["data_source"] == "bigmath"
    assert row["ability"] == "math"
    assert row["reward_model"] == {"style": "rule", "ground_truth": "1"}
    assert "<end_of_conversation>" in row["prompt"][0]["content"]
    assert row["extra_info"]["interaction_kwargs"] == {
        "name": "eduardo",
        "problem": "Solve x + 1 = 2",
        "answer": "1",
        "ground_truth": "1",
    }


# ---------------------------------------------------------------------------
# Minor 1 & 4: Safe GPU util defaults & build_isolated_env required vars check
# ---------------------------------------------------------------------------

def test_minor1_and_minor4_safe_serving_utils_and_env_validation(request):
    work_root = _make_non_tmp_dir(request)
    layout = prepare_isolated_layout(work_root / "m14", permitted_ray_parents=(work_root, work_root.parent))
    try:
        # Minor 1: defaults safely in [0.70, 0.75] with note referencing 66,073 MiB stop line
        specs = build_serving_specs(
            pro5000_fast_py=Path("/env/fast/bin/python"),
            qwen4_py=Path("/env/qwen4/bin/python"),
            student_model_dir=Path("/m/llama"),
            judge_model_dir=Path("/m/qwen4"),
            student_ports=(18001, 18002),
            judge_port=18003,
        )
        assert 0.70 <= specs["student_gpu_util"] <= 0.75
        assert 0.70 <= specs["judge_gpu_util"] <= 0.75
        assert "66,073" in specs["gpu_util_safety_note"]

        # Minor 4: build_isolated_env fails closed when require_runtime_vars=True and vars missing
        with pytest.raises(ValueError, match="Missing required EduardoRL/veRL runtime env vars"):
            build_isolated_env(layout, base_env={}, require_runtime_vars=True)

        env = build_isolated_env(
            layout,
            base_env={},
            eduardorl_dir=work_root / "EduardoRL",
            serving_api_key="KEY123",
            student_api_base="http://127.0.0.1:18101/v1",
            judge_api_base="http://127.0.0.1:18103/v1",
            require_runtime_vars=True,
        )
        for k in REQUIRED_RUNTIME_ENV_VARS:
            assert env[k]
        assert str(work_root / "EduardoRL") in env["PYTHONPATH"]
    finally:
        cleanup_ephemeral_dirs(layout)
