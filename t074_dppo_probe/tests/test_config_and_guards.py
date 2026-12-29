"""Unit tests covering Audit Requirements 1, 2, 3, 4, and 6 (pure CPU, 0 GPU, 0 model calls)."""
from __future__ import annotations

import json
import os
import resource
from pathlib import Path

import pytest

from t074_dppo_probe.config_builder import (
    ConfigAssertionError,
    assert_resolved_probe_config,
    assert_rollout_topology,
    build_probe_overrides,
    build_serving_specs,
)
from t074_dppo_probe.constants import RAY_OBJECT_STORE_BYTES
from t074_dppo_probe.cpu_numa import apply_and_record_cpu_threads
from t074_dppo_probe.dataset_pool import (
    ForbiddenDatasetError,
    SELECTION_RULE_ID,
    assert_training_pool_path,
    build_train_and_placeholder_val_rows,
    select_deterministic_probe_problems,
)
from t074_dppo_probe.no_write_guard import (
    CheckpointSaveForbiddenError,
    ForbiddenPathError,
    assert_not_tmp_path,
    build_isolated_env,
    cleanup_ephemeral_dirs,
    detect_unauthorized_checkpoint_artifacts,
    disable_core_dumps,
    install_checkpoint_save_traps,
    make_permitted_ray_tmp,
    patch_verl_zmq_both_ends,
    prepare_isolated_layout,
)
from t074_dppo_probe.run_probe import _overrides_to_nested_dict
from t074_dppo_probe.sanitize_guard import (
    PrivateTagLeakError,
    StudentUnclosedTagStopError,
    assert_messages_no_private_tags,
    prepare_judge_payload,
    prepare_student_payload,
)


def _make_non_tmp_dir(request: pytest.FixtureRequest) -> Path:
    """Create a short non-/tmp test directory under HOME so /tmp bans are genuinely exercised."""
    base = Path.home() / "tmp" / f"t074_ut_{os.getpid()}_{abs(hash(request.node.name)) % 100000}"
    base.mkdir(parents=True, exist_ok=True)
    request.addfinalizer(lambda: __import__("shutil").rmtree(base, ignore_errors=True))
    return base


def test_req1_and_req2_config_assertions_and_tp4_topology(request):
    work_root = _make_non_tmp_dir(request)
    layout = prepare_isolated_layout(work_root / "run1", permitted_ray_parents=(work_root, work_root.parent))
    try:
        overrides = build_probe_overrides(
            layout=layout,
            a7_model_dir=work_root / "a7",
            train_parquet=layout.run_dir / "train.parquet",
            val_placeholder_parquet=layout.run_dir / "val_train_placeholder.parquet",
            interaction_config_path=work_root / "interaction.yaml",
            student_model_name="Meta-Llama-3.1-8B-Instruct",
            total_steps=2,
            cpu_threads_per_worker=16,
        )
        cfg = _overrides_to_nested_dict(overrides)
        summary = assert_resolved_probe_config(cfg, permitted_roots=(layout.run_dir, layout.raytmp))
        assert summary["strategy"] == "fsdp2"
        assert summary["offload_policy"] is True
        assert summary["param_offload"] is False
        assert summary["optimizer_offload"] is False
        assert summary["freeze_vision_tower"] is False
        assert summary["lora_rank"] == 0
        assert summary["tutor_tp"] == 4
        assert summary["expected_tutor_replicas"] == 1
        assert summary["num_minibatches_per_step"] == 2
        assert summary["save_freq"] == -1
        assert summary["test_freq"] == -1
        assert summary["ray_object_store_memory"] == RAY_OBJECT_STORE_BYTES
        assert summary["teacher_turn_max_tokens"] == 662

        # Rollout topology: replicas * tp == 4
        topo = assert_rollout_topology(tutor_replicas=1, tutor_tp=4, tutor_gpus=4)
        assert topo == {"tutor_replicas": 1, "tutor_tp": 4, "tutor_gpus": 4}
        with pytest.raises(ConfigAssertionError):
            assert_rollout_topology(tutor_replicas=4, tutor_tp=1, tutor_gpus=4)
        with pytest.raises(ConfigAssertionError):
            assert_rollout_topology(tutor_replicas=2, tutor_tp=4, tutor_gpus=4)

        # Negative assertions: FSDP1 / manual offload / LoRA / frozen vision / single minibatch / preserve_thinking
        bad = json.loads(json.dumps(cfg))
        bad["actor_rollout_ref"]["actor"]["strategy"] = "fsdp"
        with pytest.raises(ConfigAssertionError):
            assert_resolved_probe_config(bad)

        bad2 = json.loads(json.dumps(cfg))
        bad2["actor_rollout_ref"]["actor"]["fsdp_config"]["optimizer_offload"] = True
        with pytest.raises(ConfigAssertionError):
            assert_resolved_probe_config(bad2)

        bad3 = json.loads(json.dumps(cfg))
        bad3["actor_rollout_ref"]["model"]["lora_rank"] = 16
        with pytest.raises(ConfigAssertionError):
            assert_resolved_probe_config(bad3)

        bad4 = json.loads(json.dumps(cfg))
        bad4["actor_rollout_ref"]["actor"]["freeze_vision_tower"] = True
        with pytest.raises(ConfigAssertionError):
            assert_resolved_probe_config(bad4)

        bad5 = json.loads(json.dumps(cfg))
        bad5["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"] = 4  # only 1 minibatch -> misses old_log_prob
        with pytest.raises(ConfigAssertionError):
            assert_resolved_probe_config(bad5)

        bad6 = json.loads(json.dumps(cfg))
        bad6["data"]["apply_chat_template_kwargs"] = {"preserve_thinking": True}
        with pytest.raises(ConfigAssertionError):
            assert_resolved_probe_config(bad6)
    finally:
        cleanup_ephemeral_dirs(layout)


def test_req3_ban_tmp_zmq_both_ends_ray_tmp_core_dump_and_ckpt_trap(request):
    work_root = _make_non_tmp_dir(request)
    layout = prepare_isolated_layout(work_root / "run_z", permitted_ray_parents=(work_root, work_root.parent))
    try:
        # Core dump = 0
        soft, hard = disable_core_dumps()
        assert (soft, hard) == (0, 0)
        assert resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)

        # /tmp strictly rejected everywhere
        with pytest.raises(ForbiddenPathError):
            assert_not_tmp_path(Path("/tmp/rl-colocate-zmq-abc.sock"))
        with pytest.raises(ForbiddenPathError):
            make_permitted_ray_tmp(Path("/tmp/bad_run"))
        # Overlong path with no permitted short parent refuses /tmp fallback!
        deep = work_root / ("a" * 80)
        deep.mkdir(parents=True, exist_ok=True)
        with pytest.raises(ForbiddenPathError):
            make_permitted_ray_tmp(deep, permitted_parents=())

        # Env isolation
        env = build_isolated_env(layout, cpu_threads=24)
        for k in ("TMPDIR", "RAY_TMPDIR", "T074_ZMQ_DIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "HF_HOME", "VLLM_CACHE_ROOT", "EDUARDO_CONV_DIR"):
            assert not env[k].startswith("/tmp")
        assert env["EDUARDO_CONV_DIR"] != "/dev/null"
        assert env["RAY_OBJECT_STORE_MEMORY"] == str(RAY_OBJECT_STORE_BYTES)

        # ZMQ BOTH ENDS patched & matching & <= 107 bytes & not in /tmp
        class FakeServerAdapter:
            def __init__(self, device_uuid: str):
                self.device_uuid = device_uuid
                self.zmq_handle = f"ipc:///tmp/rl-colocate-zmq-{device_uuid}.sock"

        class FakeWorkerExt:
            def __init__(self, device_uuid: str):
                self.device_uuid = device_uuid

            def _get_zmq_handle(self) -> str:
                return f"ipc:///tmp/rl-colocate-zmq-{self.device_uuid}.sock"

        patch_info = patch_verl_zmq_both_ends(
            layout.zmq_dir,
            permitted_roots=(layout.run_dir, layout.raytmp),
            server_adapter_cls=FakeServerAdapter,
            worker_ext_cls=FakeWorkerExt,
            require_verl=False,
        )
        assert patch_info["sender_patched"] is True
        assert patch_info["receiver_patched"] is True

        dev_uuid = "GPU-12345678-aaaa-bbbb-cccc-1234567890ab"
        sender = FakeServerAdapter(dev_uuid)
        receiver = FakeWorkerExt(dev_uuid)
        assert sender.zmq_handle == receiver._get_zmq_handle()
        assert not sender.zmq_handle.startswith("ipc:///tmp")
        assert len(sender.zmq_handle.removeprefix("ipc://").encode("utf-8")) <= 107

        # Checkpoint save traps on ALL 3 classes
        class FakeTrainer:
            def _save_checkpoint(self):
                return "bad"

        class FakeFSDPManager:
            def save_checkpoint(self, *a, **kw):
                return "bad"

        class FakeBaseManager:
            def save_checkpoint(self, *a, **kw):
                return "bad"

        trapped = install_checkpoint_save_traps(
            trainer_cls=FakeTrainer, fsdp_ckpt_cls=FakeFSDPManager, base_ckpt_cls=FakeBaseManager
        )
        assert all(trapped.values())
        with pytest.raises(CheckpointSaveForbiddenError):
            FakeTrainer()._save_checkpoint()
        with pytest.raises(CheckpointSaveForbiddenError):
            FakeFSDPManager().save_checkpoint()
        with pytest.raises(CheckpointSaveForbiddenError):
            FakeBaseManager().save_checkpoint()

        # Unauthorized checkpoint artifact scanner
        bad_ckpt = layout.run_dir / "global_step_1"
        bad_ckpt.mkdir()
        assert "global_step_1" in detect_unauthorized_checkpoint_artifacts(layout.run_dir)
        bad_ckpt.rmdir()
        assert detect_unauthorized_checkpoint_artifacts(layout.run_dir) == []
    finally:
        res = cleanup_ephemeral_dirs(layout)
        assert res["post_cleanup_ephemeral_bytes"] == 0
        assert res["spill_files_detected"] == []


def test_req4_cpu_threads_override_ray_single_thread_and_numa():
    import torch

    orig_threads = torch.get_num_threads()
    try:
        # Simulate Ray forcing single-thread mode
        torch.set_num_threads(1)
        sim_env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        info = apply_and_record_cpu_threads(
            target_threads=8,
            min_threads=2,
            environ=sim_env,
            torch_mod=torch,
            cpu_count_fn=lambda: 16,
            strict=True,
        )
        assert info["ray_forced_single_thread_detected"] is True
        assert info["effective_omp_num_threads"] == 8
        assert info["effective_mkl_num_threads"] == 8
        assert info["effective_torch_num_threads"] == 8
        assert "numa_nodes" in info["numa"]
    finally:
        torch.set_num_threads(orig_threads)


def test_req6_deterministic_single_transfer_pool_and_dev_test_block(request):
    work_root = _make_non_tmp_dir(request)
    # Dev/Test paths strictly forbidden
    for bad in ("/data/dev100.jsonl", "/data/dev_500.parquet", "/data/test499.jsonl", "/data/author494_eval.jsonl"):
        with pytest.raises(ForbiddenDatasetError):
            assert_training_pool_path(Path(bad))

    # Synthetic approved training pool (no real problem text)
    pool_ids = work_root / "pool_ids.jsonl"
    measured = work_root / "routeA_stage2_measured.jsonl"
    pool_ids.write_text(
        "\n".join(json.dumps({"source_id": f"src_{i:03d}"}) for i in (5, 2, 1, 4, 3, 6)) + "\n",
        encoding="utf-8",
    )
    rows = []
    # src_002 has TWO paper_transfer variants -> must deterministically pick lexicographically smallest variant_id ("v_a")
    for i in (5, 2, 1, 4, 3, 6):
        variants = [
            {"variant_id": f"self_{i}", "origin": "self_generated", "problem": f"S{i}", "answer": str(i), "pre_solve_rate": 0.2},
        ]
        if i == 2:
            variants.extend([
                {"variant_id": "v_b", "origin": "paper_transfer", "problem": "T2b", "answer": "22", "pre_solve_rate": 0.5},
                {"variant_id": "v_a", "origin": "paper_transfer", "problem": "T2a", "answer": "21", "pre_solve_rate": 0.25},
            ])
        elif i != 6:  # src_006 has no paper_transfer -> excluded
            variants.append(
                {"variant_id": f"v_{i}", "origin": "paper_transfer", "problem": f"T{i}", "answer": str(i * 10), "pre_solve_rate": 0.125}
            )
        rows.append({
            "source_id": f"src_{i:03d}",
            "problem": f"P{i}",
            "answer": str(i),
            "pre_solve_rate": 0.25,
            "variants": variants,
        })
    measured.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    selected, manifest = select_deterministic_probe_problems(pool_ids, measured, num_problems=4)
    assert manifest["selection_rule"] == SELECTION_RULE_ID
    assert manifest["dev_or_test_accessed"] is False
    assert [r.source_id for r in selected] == ["src_001", "src_002", "src_003", "src_004"]
    assert selected[1].variant_id == "v_a"
    assert manifest["multi_paper_transfer_source_count"] == 1
    # Manifest must NEVER contain raw problem/answer text
    manifest_json = json.dumps(manifest)
    assert "P1" not in manifest_json and "T2a" not in manifest_json

    train_rows, val_rows = build_train_and_placeholder_val_rows(
        selected,
        val_placeholder_count=2,
        teacher_system_template="Tutor prompt with <end_of_conversation>.\nProblem: {problem}",
    )
    assert len(train_rows) == 4
    assert len(val_rows) == 2
    assert all(r["agent_name"] == "eduardo_agent" for r in train_rows)
    assert all(r["extra_info"]["interaction_kwargs"]["answer"] == r["extra_info"]["answer"] for r in train_rows)
    assert all(r["extra_info"]["split"] == "train_placeholder_val" for r in val_rows)
    assert {r["extra_info"]["source_id"] for r in val_rows}.issubset({r["extra_info"]["source_id"] for r in train_rows})


def test_req6_visible_text_sanitize_and_student_unclosed_tag_immediate_stop():
    # Clean valid teacher + student (student [Plan] preserved, teacher private blocks stripped)
    msgs = [
        {"role": "assistant", "content": "<think>secret math</think>\n[Spine] s1\n[Plan] p1\n<cs_bsp_memory>m1</cs_bsp_memory>Hint: isolate x.<end_of_conversation>"},
        {"role": "user", "content": "[Plan] I will subtract 3 from both sides."},
    ]
    s_pay = prepare_student_payload("Student sys", msgs)
    j_pay = prepare_judge_payload(msgs)
    assert s_pay[1] == {"role": "user", "content": "Hint: isolate x."}
    assert s_pay[2] == {"role": "assistant", "content": "[Plan] I will subtract 3 from both sides."}
    assert j_pay[0]["content"] == "Hint: isolate x."
    assert j_pay[1]["content"] == "[Plan] I will subtract 3 from both sides."

    # Student unclosed <cs_bsp_memory> -> IMMEDIATE StudentUnclosedTagStopError (NO 0-score!)
    with pytest.raises(StudentUnclosedTagStopError):
        prepare_judge_payload([{"role": "user", "content": "My step <cs_bsp_memory>oops"}])
    with pytest.raises(StudentUnclosedTagStopError):
        prepare_student_payload("sys", [{"role": "user", "content": "My step <think>oops"}])

    # Teacher unclosed <think> or inline [State] (after closing think) -> PrivateTagLeakError
    with pytest.raises(PrivateTagLeakError):
        prepare_judge_payload([{"role": "assistant", "content": "<think>never closed"}])
    with pytest.raises(PrivateTagLeakError):
        prepare_judge_payload([{"role": "assistant", "content": "<think>ok</think>Here is inline [State] leak"}])
    # 662-token truncated private thinking (neither <think> nor </think>) -> MUST return "" (never leak!)
    trunc = prepare_judge_payload([{"role": "assistant", "content": "Let me reason privately: answer is 42"}])
    assert trunc[0]["content"] == ""

    # Raw payload assertion catches unstripped tags sent directly to student or judge
    with pytest.raises(PrivateTagLeakError):
        assert_messages_no_private_tags([{"role": "assistant", "content": "<think>leaked</think>hi"}], perspective="judge")
    with pytest.raises(PrivateTagLeakError):
        assert_messages_no_private_tags([{"role": "user", "content": "<think>leaked</think>hi"}], perspective="student")


def test_serving_specs_4_2_2_qwen4_no_thinking():
    specs = build_serving_specs(
        pro5000_fast_py=Path("/env/fast/bin/python"),
        qwen4_py=Path("/env/qwen4/bin/python"),
        student_model_dir=Path("/models/llama"),
        judge_model_dir=Path("/models/qwen4"),
        student_ports=(18001, 18002),
        judge_port=18003,
    )
    assert specs["layout"] == {"tutor_gpus": [0, 1, 2, 3], "judge_gpus": [4, 5], "student_gpus": [6, 7]}
    assert specs["student_gpu_util"] == pytest.approx(0.72)
    assert specs["judge_gpu_util"] == pytest.approx(0.72)
    assert "--language-model-only" in specs["judge"]["cmd"]
    assert specs["judge"]["extra_env"]["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert specs["judge"]["request_extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert len(specs["students"]) == 2
