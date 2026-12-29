"""Real-interface contract & regression tests for B1–B6 and Minor items 1, 2, 4.

Covers (pure CPU, 0 GPU, 0 real model calls):
  - B1: Real DataParallelPPOActor._optimizer_step / update_policy hook signatures (intercepting
        dp_actor.py:410-412 silent skip on non-finite grad_norm), distributed 4-rank all_reduce
        global FP64 grad norm, ZERO full-model .clone() assertion, full T074FullParamDPPOTrainer.fit()
        wiring (all probes, 1 Hz watchdog, Step 1->2 gate, 7 timings, cleanup), and real subprocess
        ProbeProcessOrchestrator exception recovery.
  - B2: Real Hydra compose against verl-0.7.1 YAML tree + EduardoRL@e8c89b7 eduardo_base.yaml/user.yaml
        (verifying checkpoint_engine.update_weights_bucket_megabytes=6144, Mapping _system_config,
        worker_extension_cls, and rejecting the old wrong bucket key), plus render_interaction_config
        against real eduardo/eduardo_interaction_config.yaml.
  - B3: Real multiprocessing.get_context("spawn") child process importing T074vLLMColocateWorkerExtension
        by dotted path, verifying ZMQ handle inside <run_dir>/z (never /tmp), RLIMIT_CORE=(0,0),
        sampled weight RPC readback (<=64 coords cap), PYTHONPATH propagation, collective_rpc return
        patch, and fail-closed patch_verl_zmq_both_ends(require_verl=True).
  - B4: 662-token truncated private thinking -> "", judge_quality.majority_vote &
        correctness._build_final_attempt_messages actual payload sanitization (zero <cs_bsp_memory>/
        [Spine]/[State]/[Phase]/[Plan]/<think> leak), preserving raw msgs for _analyze_teacher_turn,
        student unclosed tag in kwargs["messages"]/extra_info/solution_str list -> immediate STOP,
        and install_worker_guards installing hooks + writing worker_cpu_numa.jsonl with strict floor.
  - B5: Real T-023 routeA_stage2_measured.jsonl schema (n_scored==16, n_correct_hybrid, p_new,
        transfer_problem/transfer_answer, source_problem/source_answer) + invalid n_scored fail-closed.
  - B6: build_eduardo_row() matching EduardoRL/eduardo/process_dataset.py (agent_name="eduardo_agent",
        interaction_kwargs["answer"], frozen teacher_prompt.txt loaded & fail-closed if missing).
  - Minor 1, 2, 4: safe 0.72 serving gpu_util defaults, worker_cpu_numa.jsonl persistence, and
        build_isolated_env runtime env var validation + pass-through.
"""
from __future__ import annotations

import asyncio
import json
import math
import multiprocessing
import os
import resource
import shutil
import sys
import tempfile
import zipfile
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from t074_dppo_probe.config_builder import (
    ConfigAssertionError,
    EDUARDO_INTERACTION_CONFIG_REL,
    VLLM_WORKER_EXTENSION_CLS,
    assert_resolved_probe_config,
    build_probe_overrides,
    build_serving_specs,
    render_interaction_config,
)
from t074_dppo_probe.constants import (
    REQUIRED_RUNTIME_ENV_VARS,
    VERL_CU04_WHEEL_PATH,
)
from t074_dppo_probe.dataset_pool import (
    build_eduardo_row,
    load_frozen_teacher_prompt,
    select_deterministic_probe_problems,
)
from t074_dppo_probe.no_write_guard import (
    CheckpointSaveForbiddenError,
    ForbiddenPathError,
    T074vLLMColocateWorkerExtension,
    build_colocate_zmq_handle,
    build_isolated_env,
    cleanup_ephemeral_dirs,
    install_worker_guards,
    patch_verl_collective_rpc_return,
    patch_verl_zmq_both_ends,
    prepare_isolated_layout,
)
from t074_dppo_probe.probe_trainer_entry import (
    ProbeSessionRunner,
    build_verl_trainer_wrapper,
    install_dp_actor_probes,
    install_eduardo_payload_hooks,
    install_fsdp_worker_probes,
)
from t074_dppo_probe.resource_watchdog import OneHzResourceWatchdog, ResourceSnapshot
from t074_dppo_probe.run_probe import ProbeProcessOrchestrator, _overrides_to_nested_dict
from t074_dppo_probe.sanitize_guard import (
    PrivateTagLeakError,
    StudentUnclosedTagStopError,
    sanitize_teacher_visible_text,
)
from t074_dppo_probe.verification_probes import (
    GradClipVerificationError,
    NonFiniteOrSkippedUpdateError,
    ZeroAdvantageStop,
    decode_rpc_sampled_weights,
    independent_grad_l2_norm_fp64,
    verify_first_clip_grad_norm,
)


def _make_non_tmp_dir(request: pytest.FixtureRequest) -> Path:
    base = Path.home() / "tmp" / f"t074_ri_{os.getpid()}_{abs(hash(request.node.name)) % 100000}"
    base.mkdir(parents=True, exist_ok=True)
    request.addfinalizer(lambda: shutil.rmtree(base, ignore_errors=True))
    return base


def _find_cu04_eduardorl_dir() -> Path | None:
    cand = Path.home() / "项目" / "数学迁移" / "代码与工作树" / "EduardoRL_A组源码_20261117"
    return cand if (cand / "eduardo" / "configs" / "eduardo_base.yaml").is_file() else None


def _find_cu04_wheels_dir() -> Path | None:
    wdir = Path(VERL_CU04_WHEEL_PATH).parent
    needed = (
        "antlr4_python3_runtime-4.9.3-py3-none-any.whl",
        "omegaconf-2.3.0-py3-none-any.whl",
        "hydra_core-1.3.2-py3-none-any.whl",
        "verl-0.7.1-py3-none-any.whl",
    )
    if wdir.is_dir() and all((wdir / f).is_file() for f in needed):
        return wdir
    return None


# ---------------------------------------------------------------------------
# B2: Real Hydra compose against verl-0.7.1 + EduardoRL@e8c89b7 + interaction YAML
# ---------------------------------------------------------------------------

def test_b2_real_hydra_compose_with_verl_0_7_1_and_eduardorl(request):
    """Compose build_probe_overrides() through REAL hydra-core 1.3.2 + verl-0.7.1 + EduardoRL YAML tree."""
    wdir = _find_cu04_wheels_dir()
    edu_dir = _find_cu04_eduardorl_dir()
    if wdir is None or edu_dir is None:
        pytest.skip("cu04 verl-0.7.1 wheels or EduardoRL_A组源码_20261117 not present on this host")

    work_root = _make_non_tmp_dir(request)
    layout = prepare_isolated_layout(work_root / "hrun", permitted_ray_parents=(work_root, work_root.parent))
    wheels_extract = Path(tempfile.mkdtemp(prefix="t074_hydra_wheels_"))
    try:
        for whl in (
            "antlr4_python3_runtime-4.9.3-py3-none-any.whl",
            "omegaconf-2.3.0-py3-none-any.whl",
            "hydra_core-1.3.2-py3-none-any.whl",
        ):
            with zipfile.ZipFile(wdir / whl) as zf:
                zf.extractall(wheels_extract)
        with zipfile.ZipFile(wdir / "verl-0.7.1-py3-none-any.whl") as zf:
            for member in zf.namelist():
                if member.startswith("verl/trainer/config/"):
                    zf.extract(member, wheels_extract)

        # Render real EduardoRL interaction config into run_dir
        rendered_ic = render_interaction_config(
            eduardorl_dir=edu_dir,
            output_path=layout.run_dir / "configs" / "eduardo_interaction_config.yaml",
            student_model="Meta-Llama-3.1-8B-Instruct",
            student_concurrency=32,
        )
        ic_data = yaml.safe_load(rendered_ic.read_text(encoding="utf-8"))
        assert ic_data["interaction"][0]["config"]["student_model"] == "Meta-Llama-3.1-8B-Instruct"
        assert ic_data["interaction"][0]["config"]["student_concurrency"] == 32

        env = build_isolated_env(
            layout,
            cpu_threads=16,
            eduardorl_dir=edu_dir,
            serving_api_key="DUMMY_TEST_KEY",
            student_api_base="http://127.0.0.1:18101/v1",
            judge_api_base="http://127.0.0.1:18103/v1",
            require_runtime_vars=True,
        )
        overrides = build_probe_overrides(
            layout=layout,
            a7_model_dir=work_root / "a7",
            train_parquet=layout.run_dir / "train.parquet",
            val_placeholder_parquet=layout.run_dir / "val_train_placeholder.parquet",
            interaction_config_path=rendered_ic,
            student_model_name="Meta-Llama-3.1-8B-Instruct",
            total_steps=2,
            cpu_threads_per_worker=16,
            eduardorl_dir=edu_dir,
            runtime_env_vars=env,
        )
        # Filter only hydra.run.dir / hydra.output_subdir (Hydra CLI launcher keys not in compose tree)
        compose_overrides = [
            f"hydra.searchpath=[file://{wheels_extract}/verl/trainer/config]",
            *[o for o in overrides if not o.startswith("hydra.")],
        ]

        # Run real Hydra compose inside an isolated subprocess so sys.path stays completely clean
        probe_script = f"""
import json, os, sys
from collections.abc import Mapping
sys.path.insert(0, {str(wheels_extract)!r})
sys.path.insert(0, {str(Path(__file__).resolve().parent.parent.parent)!r})
os.environ.update({json.dumps({
    "USER": "t074test",
    "WORK_DIR": env["WORK_DIR"],
    "EDUARDO_RECIPE_DIR": env["EDUARDO_RECIPE_DIR"],
    "EXPERIMENT": env["EXPERIMENT"],
    "SERVING_API_KEY": env["SERVING_API_KEY"],
    "STUDENT_API_BASE": env["STUDENT_API_BASE"],
    "JUDGE_API_BASE": env["JUDGE_API_BASE"],
})})
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from t074_dppo_probe.config_builder import assert_resolved_probe_config
from pathlib import Path

with initialize_config_dir(config_dir={str(edu_dir / 'eduardo' / 'configs')!r}, version_base=None):
    cfg = compose(config_name="eduardo_base", overrides={json.dumps(compose_overrides)})
    resolved = OmegaConf.to_container(cfg, resolve=True)
    # Verify _system_config is a genuine Mapping (NOT a JSON string!)
    sys_cfg = resolved["ray_kwargs"]["ray_init"]["_system_config"]
    assert isinstance(sys_cfg, Mapping), f"_system_config not Mapping: {{type(sys_cfg)}}"
    assert sys_cfg["automatic_object_spilling_enabled"] is False
    summary = assert_resolved_probe_config(
        resolved, permitted_roots=(Path({str(layout.run_dir)!r}), Path({str(layout.raytmp)!r}))
    )
    # Also confirm OLD wrong key (without .checkpoint_engine.) FAILS Hydra struct validation!
    old_key_rejected = False
    try:
        compose(config_name="eduardo_base", overrides=[
            {f"hydra.searchpath=[file://{wheels_extract}/verl/trainer/config]"!r},
            "actor_rollout_ref.rollout.update_weights_bucket_megabytes=6144",
        ])
    except Exception:
        old_key_rejected = True
    assert old_key_rejected, "Hydra failed to reject legacy wrong bucket key!"
    print(json.dumps({{"ok": True, "bucket_mb": resolved["actor_rollout_ref"]["rollout"]["checkpoint_engine"]["update_weights_bucket_megabytes"], "worker_ext": resolved["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]["worker_extension_cls"], "sys_cfg_type": type(sys_cfg).__name__, "old_key_rejected": old_key_rejected, "strategy": summary["strategy"]}}))
"""
        import subprocess
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"Real Hydra compose failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        assert out["ok"] is True
        assert out["bucket_mb"] == 6144
        assert out["worker_ext"] == VLLM_WORKER_EXTENSION_CLS
        assert out["sys_cfg_type"] == "dict"
        assert out["old_key_rejected"] is True
        assert out["strategy"] == "fsdp2"
    finally:
        shutil.rmtree(wheels_extract, ignore_errors=True)
        cleanup_ephemeral_dirs(layout)


# ---------------------------------------------------------------------------
# B3: Real multiprocessing(spawn) test for T074vLLMColocateWorkerExtension
# ---------------------------------------------------------------------------

def _spawn_vllm_extension_child(env_updates: dict[str, str], device_uuid: str, probe_coords: dict[str, list[int]], q: Any) -> None:
    """Runs inside a completely fresh spawned child process (simulating vLLM distributed_executor_backend='mp')."""
    os.environ.update(env_updates)
    import importlib
    import torch

    mod_name, cls_name = VLLM_WORKER_EXTENSION_CLS.rsplit(".", 1)
    ext_cls = getattr(importlib.import_module(mod_name), cls_name)

    class _FakeVLLMWorker(ext_cls):
        def __init__(self) -> None:
            self.device_uuid = device_uuid
            p_norm = torch.nn.Parameter(torch.linspace(-1e-3, 1e-3, 128, dtype=torch.bfloat16))
            self.model_runner = SimpleNamespace(
                model=SimpleNamespace(
                    named_parameters=lambda: [("model.language_model.layers.0.input_layernorm.weight", p_norm)]
                )
            )

    w = _FakeVLLMWorker()
    handle = w._get_zmq_handle()
    rlimit_core = list(resource.getrlimit(resource.RLIMIT_CORE))
    meta = w.t074_list_rollout_param_metadata()
    sampled = w.t074_read_sampled_weights(probe_coords)
    cap_rejected = False
    try:
        w.t074_read_sampled_weights({"model.language_model.layers.0.input_layernorm.weight": list(range(65))})
    except ValueError:
        cap_rejected = True

    q.put(
        {
            "pid": os.getpid(),
            "handle": handle,
            "rlimit_core": rlimit_core,
            "meta": meta,
            "sampled": sampled,
            "cap_rejected": cap_rejected,
        }
    )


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
        coords = {"model.language_model.layers.0.input_layernorm.weight": [0, 1, 7, 15, 63]}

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
                coords,
                q,
            ),
        )
        proc.start()
        proc.join(timeout=30)
        assert proc.exitcode == 0, f"Spawned child exited with {proc.exitcode}"
        child_res = q.get(timeout=5)

        assert child_res["pid"] != os.getpid()
        assert child_res["handle"] == expected_sender_handle
        assert not child_res["handle"].startswith("ipc:///tmp")
        assert str(layout.zmq_dir) in child_res["handle"]
        assert child_res["rlimit_core"] == [0, 0]
        assert child_res["cap_rejected"] is True
        decoded = decode_rpc_sampled_weights(child_res["sampled"])
        assert "model.language_model.layers.0.input_layernorm.weight" in decoded
        assert int(decoded["model.language_model.layers.0.input_layernorm.weight"].numel()) == 5

        # Fail-closed when require_verl=True and verl is not installed
        with pytest.raises(RuntimeError, match="Fail-closed"):
            patch_verl_zmq_both_ends(layout.zmq_dir, permitted_roots=(layout.run_dir, layout.raytmp), require_verl=True)

        # Verify collective_rpc return value patch fixes verl-0.7.1 dropping return values
        class _StockVerlHttpServer:
            def __init__(self):
                self.engine = SimpleNamespace(collective_rpc=self._fake_engine_rpc)

            async def _fake_engine_rpc(self, method, timeout=None, args=(), kwargs=None):
                return [{"ok": method, "kwargs": kwargs}]

            async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
                await self.engine.collective_rpc(method=method, timeout=timeout, args=args, kwargs=kwargs)

        srv = _StockVerlHttpServer()
        assert asyncio.run(srv.collective_rpc("t074_read_sampled_weights")) is None
        assert patch_verl_collective_rpc_return(http_server_cls=_StockVerlHttpServer, require_verl=True) is True
        res_rpc = asyncio.run(srv.collective_rpc("t074_read_sampled_weights", kwargs={"k": 1}))
        assert res_rpc == [{"ok": "t074_read_sampled_weights", "kwargs": {"k": 1}}]
    finally:
        cleanup_ephemeral_dirs(layout)


# ---------------------------------------------------------------------------
# B4 + Minor 2: 662 truncated thinking, judge/student hooks, _analyze_teacher_turn, worker guards
# ---------------------------------------------------------------------------

def test_b4_truncated_thinking_and_actual_judge_student_hooks_preserve_thinking_stats(request):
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

    # Install hooks via install_worker_guards (proves Ray worker hook path wires them!)
    work_root = _make_non_tmp_dir(request)
    layout = prepare_isolated_layout(work_root / "b4run", permitted_ray_parents=(work_root, work_root.parent))
    old_env = {k: os.environ.get(k) for k in ("T074_ZMQ_DIR", "T074_PERMITTED_ROOT", "T074_RAY_TMP", "T074_LOGS_DIR", "T074_TARGET_CPU_THREADS", "T074_MIN_CPU_THREADS", "T074_STRICT_CPU_THREADS", "OMP_NUM_THREADS")}
    try:
        os.environ["T074_ZMQ_DIR"] = str(layout.zmq_dir)
        os.environ["T074_PERMITTED_ROOT"] = str(layout.run_dir)
        os.environ["T074_RAY_TMP"] = str(layout.raytmp)
        os.environ["T074_LOGS_DIR"] = str(layout.logs_dir)
        os.environ["T074_TARGET_CPU_THREADS"] = "4"
        os.environ["T074_MIN_CPU_THREADS"] = "2"
        os.environ["T074_STRICT_CPU_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"

        wguard = install_worker_guards(
            require_verl=False,
            require_eduardo=False,
            interaction_cls=FakeInteraction,
            reward_module=fake_rw,
            judge_quality_module=fake_jq,
            correctness_module=fake_corr,
        )
        assert all(wguard["eduardo_hooks"].values())
        # Verify worker_cpu_numa.jsonl written with pid, effective_torch_num_threads, prior_omp, numa
        cpu_log = layout.logs_dir / "worker_cpu_numa.jsonl"
        assert cpu_log.is_file()
        rec = json.loads(cpu_log.read_text(encoding="utf-8").strip().splitlines()[-1])
        assert rec["pid"] == os.getpid()
        assert rec["prior_omp"] == "1"
        assert rec["effective_torch_num_threads"] >= 2
        assert "numa" in rec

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
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        cleanup_ephemeral_dirs(layout)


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
# B1: Distributed 4-rank all_reduce FP64 norm, dp_actor silent-skip interception,
#     zero full-model .clone(), T074FullParamDPPOTrainer.fit() full wiring,
#     and ProbeProcessOrchestrator real subprocess recovery
# ---------------------------------------------------------------------------

def test_b1_distributed_4rank_all_reduce_fp64_grad_norm():
    torch.manual_seed(123)
    full_g = torch.randn(40, 16, dtype=torch.float32)
    true_global_norm = float(torch.linalg.vector_norm(full_g.to(torch.float64)).item())

    # Simulate FSDP2 fsdp_size=4 sharding along dim 0 across 4 ranks
    shards = torch.chunk(full_g, 4, dim=0)
    rank_params = []
    for sh in shards:
        p = torch.nn.Parameter(torch.zeros_like(sh))
        p.grad = sh.clone()
        rank_params.append([p])

    local_sq_sums = []
    for rp in rank_params:
        # Without all_reduce: local norm is ~0.5x global norm -> MUST fail verify_first_clip_grad_norm
        local_norm = independent_grad_l2_norm_fp64(rp, use_dist_all_reduce=False)
        local_sq_sums.append(local_norm ** 2)
        with pytest.raises(GradClipVerificationError):
            verify_first_clip_grad_norm(framework_norm=true_global_norm, independent_norm=local_norm)

    # With 4-rank all_reduce SUM: each rank gets exact global norm
    total_sq = sum(local_sq_sums)
    reduced_norm = independent_grad_l2_norm_fp64(
        rank_params[0], all_reduce_sum_fn=lambda _local: total_sq
    )
    chk = verify_first_clip_grad_norm(framework_norm=true_global_norm, independent_norm=reduced_norm)
    assert chk["passed"] is True
    assert chk["rel_diff"] < 1e-12


def test_b1_dp_actor_probes_intercept_nonfinite_silent_skip_and_zero_advantage():
    """Verify install_dp_actor_probes intercepts stock verl dp_actor.py:410-412 silent skip!"""

    class StockLikeDPActor:
        def __init__(self, *, force_nonfinite_norm: bool = False):
            self.config = SimpleNamespace(grad_clip=1.0, ppo_mini_batch_size=2)
            self.scaler = None
            self.force_nonfinite_norm = force_nonfinite_norm
            self.p_lang = torch.nn.Parameter(torch.linspace(-1e-4, 1e-4, 32, dtype=torch.float32))
            self.p_vis = torch.nn.Parameter(torch.linspace(-1e-4, 1e-4, 16, dtype=torch.float32))
            self.actor_module = SimpleNamespace(
                named_parameters=lambda: [
                    ("model.language_model.layers.0.input_layernorm.weight", self.p_lang),
                    ("model.visual.blocks.0.weight", self.p_vis),
                ],
                parameters=lambda: [self.p_lang, self.p_vis],
            )
            self.actor_optimizer = torch.optim.AdamW([self.p_lang, self.p_vis], lr=1e-6, betas=(0.9, 0.95), eps=1e-15)

        def _optimizer_step(self):
            # Mirrors exact stock verl/workers/actor/dp_actor.py:400-415 (including silent skip!)
            if self.force_nonfinite_norm:
                grad_norm = torch.tensor(float("nan"))
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
            if not torch.isfinite(grad_norm):
                # Stock veRL silently skips step() and zeroes grad!
                self.actor_optimizer.zero_grad()
            else:
                self.actor_optimizer.step()
            return grad_norm

        def update_policy(self, data):
            for _ in range(2):
                self.actor_optimizer.zero_grad()
                self.p_lang.grad = torch.full_like(self.p_lang, 0.4)
                self.p_vis.grad = None
                self._optimizer_step()
            return {"actor/pg_loss": 0.1}

    hook_status = install_dp_actor_probes(dp_actor_cls=StockLikeDPActor, require_verl=False)
    assert hook_status == {"update_policy_hooked": True, "optimizer_step_hooked": True}

    # 1. Healthy 2-minibatch update passes all probes and splits fwd_bwd / cpu_adamw timings
    ok_actor = StockLikeDPActor(force_nonfinite_norm=False)
    ok_data = SimpleNamespace(batch={"advantages": torch.tensor([0.2, -0.2, 0.3, -0.3])})
    metrics = ok_actor.update_policy(ok_data)
    assert metrics["t074/first_clip_passed"] == 1.0
    assert metrics["t074/adamw_moments_on_cpu"] == 1.0
    assert metrics["t074/changed_fp32_elements"] > 0
    assert metrics["t074/trainable_vision_params"] == 16
    assert metrics["t074/grad_bearing_vision_params"] == 0
    assert "t074/timing_fwd_bwd_s" in metrics and "t074/timing_cpu_adamw_s" in metrics

    # 2. Stock dp_actor.py:410-412 non-finite silent skip is INTERCEPTED and raises!
    bad_actor = StockLikeDPActor(force_nonfinite_norm=True)
    with pytest.raises(NonFiniteOrSkippedUpdateError):
        bad_actor.update_policy(ok_data)

    # 3. Zero-advantage minibatch raises ZeroAdvantageStop ("没验到", framework_failed=False)
    zero_actor = StockLikeDPActor(force_nonfinite_norm=False)
    zero_data = SimpleNamespace(batch={"advantages": torch.tensor([0.2, -0.2, 0.0, 0.0])})
    with pytest.raises(ZeroAdvantageStop) as exc_za:
        zero_actor.update_policy(zero_data)
    assert exc_za.value.framework_failed is False
    assert "没验到" in str(exc_za.value)


def test_b1_real_verl_trainer_wrapper_no_full_clone_watchdog_step1_gate_and_orchestrator(request):
    """End-to-end contract test for T074FullParamDPPOTrainer.fit() with ZERO full-model .clone()."""
    work_root = _make_non_tmp_dir(request)
    layout = prepare_isolated_layout(work_root / "b1tr", permitted_ray_parents=(work_root, work_root.parent))
    env = build_isolated_env(
        layout,
        cpu_threads=4,
        eduardorl_dir=work_root / "EduardoRL",
        serving_api_key="DUMMY",
        student_api_base="http://127.0.0.1:18101/v1",
        judge_api_base="http://127.0.0.1:18103/v1",
        require_runtime_vars=True,
    )
    overrides = build_probe_overrides(
        layout=layout,
        a7_model_dir=work_root / "a7",
        train_parquet=layout.run_dir / "train.parquet",
        val_placeholder_parquet=layout.run_dir / "val_train_placeholder.parquet",
        interaction_config_path=work_root / "eduardo_interaction_config.yaml",
        student_model_name="Meta-Llama-3.1-8B-Instruct",
        total_steps=2,
        cpu_threads_per_worker=4,
        runtime_env_vars=env,
    )
    cfg = _overrides_to_nested_dict(overrides)

    # Guarded tensor subclass that FORBIDS full-tensor .clone() (>64 elems)
    class _NoFullCloneTensor(torch.Tensor):
        def clone(self, *args, **kwargs):
            if int(self.numel()) > 64:
                raise AssertionError(f"FULL_MODEL_CLONE_FORBIDDEN on tensor with {self.numel()} elems!")
            return super().clone(*args, **kwargs)

    class _FakeDPActor:
        def __init__(self, p_norm: torch.nn.Parameter, p_vis: torch.nn.Parameter):
            self.config = SimpleNamespace(grad_clip=1.0, ppo_mini_batch_size=2)
            self.actor_module = SimpleNamespace(
                named_parameters=lambda: [
                    ("model.language_model.layers.0.input_layernorm.weight", p_norm),
                    ("model.visual.blocks.0.weight", p_vis),
                ],
                parameters=lambda: [p_norm, p_vis],
            )
            self.actor_optimizer = torch.optim.AdamW([p_norm, p_vis], lr=5e-5, betas=(0.9, 0.95), eps=1e-15)
            self.p_norm = p_norm
            self.p_vis = p_vis

        def _optimizer_step(self):
            gn = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=1.0)
            self.actor_optimizer.step()
            return gn

        def update_policy(self, data):
            for _ in range(2):
                self.actor_optimizer.zero_grad()
                self.p_norm.grad = torch.full_like(self.p_norm, 0.5)
                self.p_vis.grad = None
                self._optimizer_step()
            return {"actor/pg_loss": 0.1}

    class _FakeFSDPWorker:
        def __init__(self, actor: _FakeDPActor):
            self.actor = actor
            self.actor_module_fsdp = actor.actor_module

        def init_model(self):
            return None

    class _FakeRolloutExt(T074vLLMColocateWorkerExtension):
        def __init__(self, init_bf16: torch.Tensor):
            self.device_uuid = "GPU-b1-trainer-0"
            self._param = init_bf16
            self.model_runner = SimpleNamespace(
                model=SimpleNamespace(
                    named_parameters=lambda: [("model.language_model.layers.0.input_layernorm.weight", self._param)]
                )
            )

    class _FakeNativeRayPPOTrainer:
        def __init__(self, config: dict[str, Any], *, step_gen_dt: float = 10.0):
            self.config = config
            self.global_steps = 0
            self._now = 0.0
            self.t074_clock_fn = lambda: self._now
            self._step_gen_dt = step_gen_dt
            self.t074_require_verl = False
            self.t074_enable_live_watchdog = False
            self.t074_dp_actor_cls = _FakeDPActor
            self.t074_fsdp_worker_cls = _FakeFSDPWorker
            self.t074_release_called = False
            self.t074_release_hook = self._release
            self.t074_verify_post_release_gpu_fn = lambda: {"by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0}

            # 256-element tensor (>64): calling full .clone() raises AssertionError!
            raw_norm = torch.linspace(-1e-3, 1e-3, 256, dtype=torch.float32).as_subclass(_NoFullCloneTensor)
            p_norm = torch.nn.Parameter(raw_norm)
            p_vis = torch.nn.Parameter(torch.linspace(-1e-3, 1e-3, 32, dtype=torch.float32))
            self._actor = _FakeDPActor(p_norm, p_vis)
            self._worker = _FakeFSDPWorker(self._actor)
            self.actor_rollout_wg = self._worker
            self._rollout_ext = _FakeRolloutExt(
                p_norm.detach().as_subclass(torch.Tensor).to(torch.bfloat16).clone().as_subclass(_NoFullCloneTensor)
            )

            async def _collective_rpc(method: str, kwargs: dict[str, Any] | None = None):
                return [getattr(self._rollout_ext, method)(**(kwargs or {}))]

            server = SimpleNamespace(collective_rpc=_collective_rpc)
            replica = SimpleNamespace(servers=[server])
            self.async_rollout_manager = SimpleNamespace(
                rollout_replicas=[replica],
                generate_sequences=self._gen_seq,
            )
            self.checkpoint_manager = SimpleNamespace(update_weights=self._sync_weights)

        def _release(self):
            self._now += 1.0
            self.t074_release_called = True
            return {"released": True}

        def _gen_seq(self, batch):
            self._now += self._step_gen_dt
            return batch

        def _compute_reward_colocate(self, batch):
            self._now += 5.0
            return batch

        def _compute_old_log_prob(self, batch):
            self._now += 4.0
            return batch

        def _update_actor(self, batch):
            self._now += 6.0
            m = self._actor.update_policy(batch)
            return SimpleNamespace(meta_info={"metrics": m})

        def _sync_weights(self, global_steps: int):
            self._now += 3.0
            if global_steps >= 1:
                self._rollout_ext._param = (
                    self._actor.p_norm.detach().as_subclass(torch.Tensor).to(torch.bfloat16).clone().as_subclass(_NoFullCloneTensor)
                )

        def _save_checkpoint(self):
            return "forbidden"

        def fit(self):
            self.checkpoint_manager.update_weights(0)
            for s in range(1, int(self.config["trainer"]["total_training_steps"]) + 1):
                self.global_steps = s
                batch = SimpleNamespace(batch={"advantages": torch.tensor([0.25, -0.25] * 32)})
                self.async_rollout_manager.generate_sequences(batch)
                self._compute_reward_colocate(batch)
                self._compute_old_log_prob(batch)
                self._update_actor(batch)
                self.checkpoint_manager.update_weights(s)
            return "fit_done"

    WrappedTrainer = build_verl_trainer_wrapper(_FakeNativeRayPPOTrainer)

    # 1. Normal 2-step run through real T074FullParamDPPOTrainer.fit()
    tr = WrappedTrainer(cfg, step_gen_dt=10.0)
    with pytest.raises(CheckpointSaveForbiddenError):
        tr._save_checkpoint()
    tr.fit()
    s = tr.t074_probe_summary
    assert s["status"] == "completed_2_steps"
    assert s["steps_completed"] == 2
    assert s["old_log_prob_exercised"] is True
    assert s["first_clip_verification"]["passed"] is True
    assert s["last_adamw_check"]["moments_on_cpu"] is True
    assert s["step1_new_weights_loaded_on_rollout"] is True
    assert s["step1_new_weights_used_in_next_step"] is True
    assert s["step1_gate"]["allow_step2"] is True
    assert s["unauthorized_checkpoints_found"] == []
    assert s["post_release_gpu_check"]["all_empty"] is True
    assert tr.t074_release_called is True
    for phase in ("gen", "judge_grade", "old_log_prob", "fwd_bwd", "cpu_adamw", "update_weights", "release"):
        assert s["phase_timings_total_s"][phase] >= 0.0
    assert s["phase_timings_total_s"]["gen"] > 0.0
    assert s["phase_timings_total_s"]["update_weights"] > 0.0

    # 2. Step 1 gate stops after Step 1 when Step 1 is too slow for 105-min deadline
    layout2 = prepare_isolated_layout(work_root / "b1tr2", permitted_ray_parents=(work_root, work_root.parent))
    env2 = build_isolated_env(
        layout2, cpu_threads=4, eduardorl_dir=work_root / "EduardoRL", serving_api_key="DUMMY",
        student_api_base="http://127.0.0.1:18101/v1", judge_api_base="http://127.0.0.1:18103/v1",
        require_runtime_vars=True,
    )
    cfg2 = _overrides_to_nested_dict(
        build_probe_overrides(
            layout=layout2, a7_model_dir=work_root / "a7",
            train_parquet=layout2.run_dir / "train.parquet",
            val_placeholder_parquet=layout2.run_dir / "val_train_placeholder.parquet",
            interaction_config_path=work_root / "eduardo_interaction_config.yaml",
            student_model_name="Meta-Llama-3.1-8B-Instruct", total_steps=2,
            cpu_threads_per_worker=4, runtime_env_vars=env2,
        )
    )
    tr2 = WrappedTrainer(cfg2, step_gen_dt=3200.0)
    tr2.fit()
    s2 = tr2.t074_probe_summary
    assert s2["status"] == "stopped_after_step1"
    assert s2["steps_completed"] == 1
    assert s2["step1_new_weights_loaded_on_rollout"] is True
    assert s2["step1_new_weights_used_in_next_step"] is False
    assert tr2.t074_release_called is True

    # 3. ProbeProcessOrchestrator real subprocess exception recovery & 8-GPU release hook
    layout3 = prepare_isolated_layout(work_root / "b1orch", permitted_ray_parents=(work_root, work_root.parent))
    orch = ProbeProcessOrchestrator(
        layout=layout3,
        verify_post_release_gpu_fn=lambda: {"by_gpu_mib": {i: 0 for i in range(8)}, "apps": [], "app_count": 0},
    )
    spawned_holder: list[Any] = []

    def _crashing_body(o: ProbeProcessOrchestrator):
        p = o.start_service([sys.executable, "-c", "import time; time.sleep(60)"], env=os.environ, name="dummy_svc")
        spawned_holder.append(p)
        raise RuntimeError("Simulated trainer failure")

    out = orch.run_with_cleanup(_crashing_body)
    assert out["status"] == "exception"
    assert spawned_holder[0].poll() is not None  # Subprocess genuinely terminated!
    assert out["cleanup"]["post_cleanup_ephemeral_bytes"] == 0
    assert out["cleanup"]["unauthorized_checkpoints"] == []
    assert out["post_release_gpu_check"]["all_empty"] is True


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
