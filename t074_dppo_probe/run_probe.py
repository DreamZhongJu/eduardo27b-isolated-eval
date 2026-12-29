"""CLI entrypoint and zero-GPU preflight (--check-only) for T-074 Inbox #34 full-param DPPO probe."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .config_builder import (
    EDUARDO_INTERACTION_CONFIG_REL,
    assert_resolved_probe_config,
    assert_rollout_topology,
    build_probe_overrides,
    build_serving_specs,
    render_interaction_config,
)
from .constants import (
    A7_LANG_PARAMS,
    A7_TOTAL_PARAMS,
    A7_VISION_PARAMS,
    CLIP_NORM_ATOL,
    CLIP_NORM_RTOL,
    DEFAULT_A7_MERGED_DIR,
    DEFAULT_CPU_THREADS_PER_WORKER,
    DEFAULT_EDUARDORL_DIR,
    DEFAULT_POOL_IDS_REL,
    DEFAULT_PRO5000_BASE,
    DEFAULT_QWEN4_JUDGE_DIR,
    DEFAULT_STUDENT_LLAMA_DIR,
    DEFAULT_T023_MEASURED_REL,
    EDUARDORL_FROZEN_COMMIT,
    GPU_MEM_STOP_MIB,
    HARD_LIMIT_S,
    MAX_STEPS,
    MEM_AVAILABLE_MIN_GIB,
    PPO_MINI_BATCH_SIZE,
    QUOTA_SOFT_LIMIT_GIB,
    RAY_OBJECT_STORE_BYTES,
    RELEASE_DEADLINE_S,
    ROLLOUT_N,
    STATE_4X_POW2_ALL_GRAD_GIB,
    STATE_4X_POW2_TEXT_ONLY_GIB,
    STEP_DURATION_STOP_S,
    SYNC_PEAK_REVISED_RANGE_GIB,
    T017_FROZEN_COMMIT,
    TMP_WRITE_STOP_GIB,
    TRAIN_BATCH_SIZE,
    TUTOR_GPUS,
    TUTOR_REPLICAS,
    TUTOR_TP,
)
from .cpu_numa import apply_and_record_cpu_threads
from .dataset_pool import ForbiddenDatasetError, assert_training_pool_path
from .no_write_guard import (
    CheckpointSaveForbiddenError,
    ForbiddenPathError,
    assert_not_tmp_path,
    build_colocate_zmq_handle,
    build_isolated_env,
    cleanup_ephemeral_dirs,
    disable_core_dumps,
    install_checkpoint_save_traps,
    prepare_isolated_layout,
)
from .resource_watchdog import (
    OneHzResourceWatchdog,
    WatchdogLimits,
    make_live_snapshot_collector,
    assert_all_8_gpus_empty,
    check_eduardorl_version_readonly,
    query_gpu_state,
    query_personal_quota,
    read_mem_available_gib,
)
from .sanitize_guard import (
    PrivateTagLeakError,
    StudentUnclosedTagStopError,
    prepare_judge_payload,
    prepare_student_payload,
)


def build_real_t074_task_runner(*, require_verl: bool = True) -> Any:
    """Return veRL's real TaskRunner after installing the T-074 trainer adapter."""
    from .probe_trainer_entry import install_real_verl_entrypoint
    install_real_verl_entrypoint(require_verl=require_verl)
    try:
        from verl.trainer.main_ppo import TaskRunner
    except Exception as exc:
        if require_verl:
            raise RuntimeError(f"Unable to import real veRL TaskRunner: {exc}") from exc
        return None
    return TaskRunner


class TrainerProcessHandle:
    """Managed external trainer process with a process-group termination boundary."""

    is_trainer_process = True

    def __init__(self, process: Any, command: Sequence[str], *, process_group_id: Optional[int] = None) -> None:
        self._process = process
        self.command = tuple(str(part) for part in command)
        self.pid = getattr(process, "pid", None)
        self.process_group_id = process_group_id

    def poll(self) -> Any:
        return self._process.poll()

    def wait(self, timeout: Optional[float] = None) -> Any:
        return self._process.wait(timeout=timeout)

    def terminate(self) -> None:
        self.terminate_tree()

    def kill(self) -> None:
        self.kill_tree()

    def terminate_tree(self) -> None:
        if self.poll() is not None:
            return
        if self.process_group_id is not None and os.name != "nt":
            try:
                os.killpg(self.process_group_id, signal.SIGTERM)
                return
            except (ProcessLookupError, OSError):
                pass
        self._process.terminate()

    def kill_tree(self) -> None:
        if self.poll() is not None:
            return
        if self.process_group_id is not None and os.name != "nt":
            try:
                os.killpg(self.process_group_id, signal.SIGKILL)
                return
            except (ProcessLookupError, OSError):
                pass
        self._process.kill()

    def remaining_processes(self) -> list[int]:
        """Return non-zombie processes left in this trainer's process group."""
        if self.process_group_id is None or os.name == "nt":
            return []
        remaining: list[int] = []
        proc_root = Path("/proc")
        if not proc_root.is_dir():
            return []
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                if os.getpgid(pid) != self.process_group_id:
                    continue
                stat = (entry / "stat").read_text(encoding="ascii")
                close = stat.rfind(")")
                state = stat[close + 2] if close >= 0 and len(stat) > close + 2 else "?"
                if state != "Z":
                    remaining.append(pid)
            except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
                continue
        return sorted(set(remaining))


def spawn_trainer_process(
    command: Sequence[str],
    *,
    env: Optional[Mapping[str, str]] = None,
    cwd: Optional[Path] = None,
) -> TrainerProcessHandle:
    """Create the real trainer child before registering it with the watchdog."""
    if not command:
        raise RuntimeError("T-074 trainer command must not be empty")
    popen_kwargs: dict[str, Any] = {"env": None if env is None else dict(env), "cwd": None if cwd is None else str(cwd)}
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        process_group_id = None
    else:
        popen_kwargs["start_new_session"] = True
        process_group_id = None
    process = subprocess.Popen([str(part) for part in command], **popen_kwargs)
    if os.name != "nt":
        process_group_id = process.pid
    handle = TrainerProcessHandle(process, command, process_group_id=process_group_id)
    if handle.poll() is not None:
        raise RuntimeError(f"T-074 trainer child exited before registration: rc={handle.poll()}")
    return handle


def launch_approved_probe(
    *,
    config: Any,
    layout: Any,
    allow_approved_launch: bool = False,
    orchestrator: Optional["ProbeProcessOrchestrator"] = None,
    trainer_process: Any = None,
    trainer_command: Optional[Sequence[str]] = None,
    trainer_env: Optional[Mapping[str, str]] = None,
    trainer_cwd: Optional[Path] = None,
    watchdog_collector: Any = None,
    watchdog_limits: Optional[WatchdogLimits] = None,
    run_ppo_fn: Any = None,
    verify_post_release_gpu_fn: Any = None,
) -> Any:
    """Launch veRL only after approval, with external cleanup and watchdog ownership.

    ``trainer_process`` is the process handle created by the approved terminal
    wrapper.  It is registered before ``run_ppo`` starts so an external watchdog
    breach terminates the trainer before services and run directories are cleaned.
    ``run_ppo_fn`` and ``watchdog_collector`` are injectable for zero-GPU contract
    tests.
    """
    if not allow_approved_launch:
        raise PermissionError("T-074 launch requires explicit approved-launch flag")
    if trainer_process is None:
        if isinstance(config, Mapping):
            trainer_process = config.get("t074_trainer_process")
            trainer_command = trainer_command or config.get("t074_trainer_command")
            trainer_env = trainer_env or config.get("t074_trainer_env")
            trainer_cwd = trainer_cwd or config.get("t074_trainer_cwd")
        else:
            trainer_process = getattr(config, "t074_trainer_process", None)
            trainer_command = trainer_command or getattr(config, "t074_trainer_command", None)
            trainer_env = trainer_env or getattr(config, "t074_trainer_env", None)
            trainer_cwd = trainer_cwd or getattr(config, "t074_trainer_cwd", None)
    spawned_external = trainer_process is None and trainer_command is not None
    if spawned_external:
        trainer_process = spawn_trainer_process(trainer_command, env=trainer_env, cwd=trainer_cwd)
    if trainer_process is None:
        raise RuntimeError(
            "T-074 approved launch requires an active trainer_process handle or trainer_command."
        )
    poll_fn = getattr(trainer_process, "poll", None)
    if not callable(poll_fn) or poll_fn() is not None:
        raise RuntimeError("T-074 trainer_process handle is not an active training process")
    if getattr(trainer_process, "is_trainer_process", None) is not True:
        raise RuntimeError("T-074 trainer_process handle is not confirmed as a training process")
    using_default_run_ppo = run_ppo_fn is None
    if using_default_run_ppo and not spawned_external:
        raise RuntimeError("T-074 real launch requires trainer_command so run_ppo runs in a child process")
    runner_cls = None if spawned_external else build_real_t074_task_runner(require_verl=True)
    if using_default_run_ppo and not spawned_external:
        from verl.trainer.main_ppo import run_ppo as run_ppo_fn
    if orchestrator is None:
        # The real launch always gets a live 8-GPU verifier. Contract tests may
        # inject their own orchestrator and verifier without touching hardware.
        orchestrator = ProbeProcessOrchestrator(
            layout=layout, verify_post_release_gpu_fn=verify_post_release_gpu_fn or query_gpu_state
        )
    # Real launches get an external 1 Hz collector.  Contract tests inject a
    # collector and therefore do not touch nvidia-smi or any GPU.
    if watchdog_collector is None and using_default_run_ppo:
        run_t0 = time.monotonic()
        orchestrator.mark_step_start(run_t0)
        watchdog_collector = make_live_snapshot_collector(
            run_start_monotonic=run_t0,
            get_step_start_monotonic=orchestrator.current_step_start_monotonic,
            ephemeral_dirs=(layout.tmp_dir, layout.cache_dir, layout.raytmp, layout.zmq_dir),
            clock_fn=time.monotonic,
        )
    try:
        config.t074_external_orchestrator = orchestrator
    except Exception:
        if isinstance(config, dict):
            config["t074_external_orchestrator"] = orchestrator

    def _run(orch: "ProbeProcessOrchestrator") -> Any:
        orch.register_trainer_process(trainer_process)
        if watchdog_collector is not None:
            orch.start_external_watchdog(watchdog_collector, limits=watchdog_limits)
        if spawned_external:
            while trainer_process.poll() is None:
                time.sleep(0.2)
            returncode = trainer_process.poll()
            if returncode != 0:
                raise RuntimeError(f"T-074 trainer child exited nonzero: rc={returncode}")
            return {"trainer_pid": getattr(trainer_process, "pid", None), "trainer_returncode": returncode, "launcher": "external_subprocess"}
        return run_ppo_fn(config, task_runner_class=runner_cls)

    return orchestrator.run_with_cleanup(_run)


def _overrides_to_nested_dict(overrides: Sequence[str]) -> dict[str, Any]:
    """Parse Hydra key=value override list into a nested dict for pure-CPU preflight validation."""
    root: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            continue
        raw_k, raw_v = item.split("=", 1)
        key = raw_k.lstrip("+")
        val: Any
        low = raw_v.lower()
        if low == "true":
            val = True
        elif low == "false":
            val = False
        elif low == "null":
            val = None
        elif raw_v == "''" or raw_v == '""':
            val = ""
        elif (raw_v.startswith("'") and raw_v.endswith("'")) or (raw_v.startswith('"') and raw_v.endswith('"')):
            val = raw_v[1:-1]
        elif raw_v.startswith("[") and raw_v.endswith("]"):
            inner = raw_v[1:-1].strip()
            if not inner:
                val = []
            else:
                parts = [p.strip().strip("'\"") for p in inner.split(",")]
                parsed_list: list[Any] = []
                for p in parts:
                    try:
                        parsed_list.append(float(p) if ("." in p or "e" in p.lower()) else int(p))
                    except ValueError:
                        parsed_list.append(p)
                val = parsed_list
        else:
            try:
                val = int(raw_v)
            except ValueError:
                try:
                    val = float(raw_v)
                except ValueError:
                    val = raw_v
        cur = root
        parts_k = key.split(".")
        for seg in parts_k[:-1]:
            nxt = cur.get(seg)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[seg] = nxt
            cur = nxt
        cur[parts_k[-1]] = val
    return root


def run_zero_gpu_preflight(
    *,
    work_root: Path,
    base_dir: Path = DEFAULT_PRO5000_BASE,
    a7_model_dir: Path = DEFAULT_A7_MERGED_DIR,
    judge_model_dir: Path = DEFAULT_QWEN4_JUDGE_DIR,
    student_model_dir: Path = DEFAULT_STUDENT_LLAMA_DIR,
    eduardorl_dir: Path = DEFAULT_EDUARDORL_DIR,
    mode: str = "cu04-dryrun",
    cpu_threads_per_worker: int = DEFAULT_CPU_THREADS_PER_WORKER,
    total_steps: int = MAX_STEPS,
) -> tuple[int, dict[str, Any]]:
    """Run zero-GPU preflight verification (--check-only).

    Modes:
      - ``cu04-dryrun``: Pure CPU, 0 GPU, 0 Pro 5000 access. Verifies all local guards, config locks,
        /tmp ban, core dump = 0, CPU thread override, checkpoint trap, sanitizer/unclosed-tag stop,
        and explicitly lists Pro 5000 live checks as ``pending_pro5000_live``.
      - ``pro5000-live``: Runs ALL local checks PLUS live Pro 5000 read-only checks (8 GPUs empty,
        MemAvailable >= 96 GiB, personal /data quota not over soft limit, asset existence, and
        read-only EduardoRL version check without auto-switching).
    """
    if mode not in ("cu04-dryrun", "pro5000-live"):
        raise ValueError(f"Unsupported preflight mode: {mode!r}")

    report: dict[str, Any] = {
        "mode": mode,
        "gpu_used": 0,
        "model_calls": 0,
        "frozen_refs": {
            "t017_commit": T017_FROZEN_COMMIT,
            "eduardorl_commit": EDUARDORL_FROZEN_COMMIT,
        },
        "locked_thresholds": {
            "gpu_mem_stop_mib": GPU_MEM_STOP_MIB,
            "mem_available_min_gib": MEM_AVAILABLE_MIN_GIB,
            "tmp_write_stop_gib": TMP_WRITE_STOP_GIB,
            "quota_soft_limit_gib": QUOTA_SOFT_LIMIT_GIB,
            "step_duration_stop_min": STEP_DURATION_STOP_S // 60,
            "release_deadline_min": RELEASE_DEADLINE_S // 60,
            "hard_limit_min": HARD_LIMIT_S // 60,
            "clip_norm_rtol": CLIP_NORM_RTOL,
            "clip_norm_atol": CLIP_NORM_ATOL,
            "ray_object_store_bytes": RAY_OBJECT_STORE_BYTES,
        },
        "recomputed_budgets": {
            "a7_total_params": A7_TOTAL_PARAMS,
            "a7_lang_params": A7_LANG_PARAMS,
            "a7_vision_params": A7_VISION_PARAMS,
            "state_4x_pow2_all_grad_gib": STATE_4X_POW2_ALL_GRAD_GIB,
            "state_4x_pow2_text_only_gib": STATE_4X_POW2_TEXT_ONLY_GIB,
            "sync_peak_revised_gib_range": list(SYNC_PEAK_REVISED_RANGE_GIB),
        },
        "checks": {},
        "pro5000_live_pending": [],
        "failures": [],
    }

    wroot = Path(work_root).resolve(strict=False)
    assert_not_tmp_path(wroot, label="work_root")
    probe_dir = wroot / "preflight_scratch"
    layout = prepare_isolated_layout(probe_dir, permitted_ray_parents=(wroot, wroot.parent), create_dirs=True)

    try:
        # 1. Core dump disabled
        rlimit = disable_core_dumps()
        report["checks"]["rlimit_core_zero"] = {"passed": rlimit == (0, 0), "value": list(rlimit)}

        # 2. Isolated non-/tmp env + ZMQ both-end handle validation
        env = build_isolated_env(
            layout,
            cpu_threads=cpu_threads_per_worker,
            eduardorl_dir=eduardorl_dir,
            serving_api_key="PREFLIGHT_DUMMY_KEY",
            student_api_base="http://127.0.0.1:18101/v1",
            judge_api_base="http://127.0.0.1:18103/v1",
            require_runtime_vars=True,
        )
        zmq_sender = build_colocate_zmq_handle(layout.zmq_dir, "GPU-preflight-uuid-0", permitted_roots=(layout.run_dir, layout.raytmp))
        zmq_receiver = build_colocate_zmq_handle(layout.zmq_dir, "GPU-preflight-uuid-0", permitted_roots=(layout.run_dir, layout.raytmp))
        tmp_rejected = False
        try:
            assert_not_tmp_path(Path("/tmp/rl-colocate-zmq-test.sock"), label="tmp_probe")
        except ForbiddenPathError:
            tmp_rejected = True
        report["checks"]["no_tmp_and_zmq_both_ends"] = {
            "passed": (zmq_sender == zmq_receiver) and (not zmq_sender.startswith("ipc:///tmp")) and tmp_rejected,
            "zmq_handle_bytes": len(zmq_sender.removeprefix("ipc://").encode("utf-8")),
            "eduardo_conv_dir_not_devnull": env["EDUARDO_CONV_DIR"] != "/dev/null",
            "tmp_fallback_rejected": tmp_rejected,
        }

        # 3. Config override construction & resolved-config assertions
        train_pq = layout.run_dir / "data" / "train_probe.parquet"
        val_pq = layout.run_dir / "data" / "val_train_placeholder.parquet"
        raw_interaction_cfg = eduardorl_dir / EDUARDO_INTERACTION_CONFIG_REL
        if raw_interaction_cfg.is_file():
            interaction_cfg = render_interaction_config(
                eduardorl_dir=eduardorl_dir,
                output_path=layout.run_dir / "configs" / "eduardo_interaction_config.yaml",
                student_model="Meta-Llama-3.1-8B-Instruct",
                student_concurrency=32,
            )
            interaction_rendered = True
        else:
            # The real launch cannot resolve a missing interaction tree.  A
            # dry-run must fail closed instead of counting this as a pass.
            raise FileNotFoundError(f"Missing required EduardoRL interaction YAML: {raw_interaction_cfg}")
        overrides = build_probe_overrides(
            layout=layout,
            a7_model_dir=a7_model_dir,
            train_parquet=train_pq,
            val_placeholder_parquet=val_pq,
            interaction_config_path=interaction_cfg,
            student_model_name="Meta-Llama-3.1-8B-Instruct",
            total_steps=total_steps,
            cpu_threads_per_worker=cpu_threads_per_worker,
            eduardorl_dir=eduardorl_dir,
            runtime_env_vars=env,
        )
        resolved = _overrides_to_nested_dict(overrides)
        cfg_summary = assert_resolved_probe_config(resolved, permitted_roots=(layout.run_dir, layout.raytmp))
        topo_summary = assert_rollout_topology(TUTOR_REPLICAS, TUTOR_TP, len(TUTOR_GPUS))
        report["checks"]["resolved_config_and_topology"] = {
            "passed": True,
            "override_count": len(overrides),
            "interaction_config_rel": str(EDUARDO_INTERACTION_CONFIG_REL),
            "interaction_config_rendered": interaction_rendered,
            "summary": cfg_summary,
            "topology": topo_summary,
        }

        # 4. Serving plan (4+2+2: Qwen4 no-thinking TP=2, 2x Llama-8B TP=1)
        serving = build_serving_specs(
            pro5000_fast_py=base_dir / "envs" / "pro5000-fast" / "bin" / "python",
            qwen4_py=base_dir / "envs" / "vllm-qwen4" / "bin" / "python",
            student_model_dir=student_model_dir,
            judge_model_dir=judge_model_dir,
            student_ports=(18101, 18102),
            judge_port=18103,
        )
        report["checks"]["serving_layout_4_2_2"] = {
            "passed": serving["layout"] == {"tutor_gpus": [0, 1, 2, 3], "judge_gpus": [4, 5], "student_gpus": [6, 7]},
            "judge_has_language_model_only": "--language-model-only" in serving["judge"]["cmd"],
            "judge_thinking_disabled": serving["judge"]["request_extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}},
            "student_replicas": len(serving["students"]),
        }

        # 5. Checkpoint trap hard-fail self-check
        class _DummyTrainer:
            def _save_checkpoint(self):
                return "should_not_run"

        class _DummyCkptMgr:
            def save_checkpoint(self):
                return "should_not_run"

        install_checkpoint_save_traps(trainer_cls=_DummyTrainer, fsdp_ckpt_cls=_DummyCkptMgr)
        trapped_trainer = False
        trapped_mgr = False
        try:
            _DummyTrainer()._save_checkpoint()
        except CheckpointSaveForbiddenError:
            trapped_trainer = True
        try:
            _DummyCkptMgr().save_checkpoint()
        except CheckpointSaveForbiddenError:
            trapped_mgr = True
        report["checks"]["checkpoint_save_trap"] = {
            "passed": trapped_trainer and trapped_mgr,
            "trainer_trapped": trapped_trainer,
            "fsdp_ckpt_mgr_trapped": trapped_mgr,
        }

        # 6. CPU threads & NUMA check (simulate Ray single-thread override in isolated env copy)
        sim_env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        cpu_info = apply_and_record_cpu_threads(
            target_threads=cpu_threads_per_worker,
            environ=sim_env,
            strict=False,
        )
        report["checks"]["cpu_threads_and_numa"] = {
            "passed": cpu_info["ray_forced_single_thread_detected"] and cpu_info["effective_omp_num_threads"] == cpu_info["effective_target_threads"],
            "ray_forced_single_thread_detected": cpu_info["ray_forced_single_thread_detected"],
            "effective_target_threads": cpu_info["effective_target_threads"],
            "effective_torch_num_threads": cpu_info["effective_torch_num_threads"],
            "numa_node_count": cpu_info["numa"]["numa_node_count"],
        }

        # 7. Dataset Dev/Test guard + Visible-text sanitizer & student unclosed-tag immediate STOP self-check
        dev_blocked = False
        try:
            assert_training_pool_path(Path("/data/dev100.jsonl"))
        except ForbiddenDatasetError:
            dev_blocked = True

        clean_msgs = [
            {"role": "assistant", "content": "<think>private reasoning</think>Try factoring first."},
            {"role": "user", "content": "[Plan] I will factor x^2 - 1."},
        ]
        s_pay = prepare_student_payload("You are a student.", clean_msgs)
        j_pay = prepare_judge_payload(clean_msgs)
        student_unclosed_stopped = False
        try:
            prepare_judge_payload([{"role": "user", "content": "Wait <cs_bsp_memory>unclosed"}])
        except StudentUnclosedTagStopError:
            student_unclosed_stopped = True
        teacher_leak_stopped = False
        try:
            prepare_judge_payload([{"role": "assistant", "content": "<think>t</think>Look at [State] hidden inline."}])
        except PrivateTagLeakError:
            teacher_leak_stopped = True
        truncated_think_cleared = (
            prepare_judge_payload([{"role": "assistant", "content": "Let me reason privately: answer is 42"}])[0]["content"]
            == ""
        )

        report["checks"]["data_and_sanitize_guards"] = {
            "passed": (
                dev_blocked
                and student_unclosed_stopped
                and teacher_leak_stopped
                and truncated_think_cleared
                and len(s_pay) == 3
                and len(j_pay) == 2
            ),
            "dev_test_path_blocked": dev_blocked,
            "student_unclosed_tag_immediate_stop": student_unclosed_stopped,
            "teacher_private_tag_leak_blocked": teacher_leak_stopped,
            "truncated_thinking_cleared_to_empty": truncated_think_cleared,
        }

        # 8. Live Pro 5000 hardware / asset / EduardoRL read-only checks
        if mode == "cu04-dryrun":
            report["pro5000_live_pending"] = [
                "8_gpus_empty_and_no_compute_apps",
                "host_mem_available_ge_96gib",
                "personal_data_quota_under_300gib_soft_limit",
                "a7_qwen4_llama_assets_present",
                "eduardorl_readonly_version_match_no_autoswitch",
                "real_fsdp2_cpu_offload_27b_forward_backward_peak_vram_and_ram",
                "real_27b_cpu_adamw_moments_and_fp32_delta",
                "real_vllm_tp4_weight_sync_peak_and_loaded_weight_match",
                "real_step2_rollout_uses_step1_weights_within_105m",
            ]
        else:
            # Live Pro 5000 read-only checks
            try:
                gpu_state = query_gpu_state()
                gpu_ok = assert_all_8_gpus_empty(gpu_state, context="pro5000-live-preflight")
                report["checks"]["live_8_gpus_empty"] = {"passed": True, **gpu_ok}
            except Exception as exc:
                report["checks"]["live_8_gpus_empty"] = {"passed": False, "error": str(exc)}
                report["failures"].append("live_8_gpus_empty")

            try:
                mem_gib = read_mem_available_gib()
                ok_mem = mem_gib >= MEM_AVAILABLE_MIN_GIB
                report["checks"]["live_mem_available"] = {"passed": ok_mem, "mem_available_gib": round(mem_gib, 2)}
                if not ok_mem:
                    report["failures"].append("live_mem_available")
            except Exception as exc:
                report["checks"]["live_mem_available"] = {"passed": False, "error": str(exc)}
                report["failures"].append("live_mem_available")

            try:
                quota = query_personal_quota()
                ok_q = (not quota["quota_over_soft"]) and (quota["quota_used_gib"] < QUOTA_SOFT_LIMIT_GIB)
                report["checks"]["live_personal_quota"] = {"passed": ok_q, **quota}
                if not ok_q:
                    report["failures"].append("live_personal_quota")
            except Exception as exc:
                report["checks"]["live_personal_quota"] = {"passed": False, "error": str(exc)}
                report["failures"].append("live_personal_quota")

            edu_ver = check_eduardorl_version_readonly(eduardorl_dir)
            report["checks"]["live_eduardorl_readonly_version"] = {"passed": bool(edu_ver["ok"]), **edu_ver}
            if not edu_ver["ok"]:
                report["failures"].append("live_eduardorl_readonly_version")

            assets = {
                "a7_merged_dir": a7_model_dir.is_dir(),
                "judge_qwen4_dir": judge_model_dir.is_dir(),
                "student_llama_dir": student_model_dir.is_dir(),
                "pool_ids_jsonl": (base_dir / DEFAULT_POOL_IDS_REL).is_file(),
                "t023_measured_jsonl": (base_dir / DEFAULT_T023_MEASURED_REL).is_file(),
            }
            assets_ok = all(assets.values())
            report["checks"]["live_assets_present"] = {"passed": assets_ok, **assets}
            if not assets_ok:
                report["failures"].append("live_assets_present")

        for name, detail in report["checks"].items():
            if not detail.get("passed", False) and name not in report["failures"]:
                report["failures"].append(name)

    finally:
        cleanup = cleanup_ephemeral_dirs(layout)
        report["cleanup"] = cleanup
        # Remove empty preflight_scratch dir after confirming 0 unauthorized checkpoints
        try:
            import shutil
            if probe_dir.exists():
                shutil.rmtree(probe_dir, ignore_errors=True)
        except OSError:
            pass

    all_passed = len(report["failures"]) == 0
    report["status"] = "preflight_passed" if all_passed else "preflight_failed"
    rc = 0 if all_passed else 2
    report["rc"] = rc
    return rc, report


def format_machine_summary(report: Mapping[str, Any]) -> str:
    """Fixed key: value summary block per Worker Notice #13."""
    lines = [
        f"status: {report.get('status', 'unknown')}",
        f"rc: {report.get('rc', 1)}",
        f"calls: {report.get('model_calls', 0)}",
        f"failures: {len(report.get('failures', []))}",
        f"mode: {report.get('mode', 'unknown')}",
        f"checks_passed: {sum(1 for v in report.get('checks', {}).values() if v.get('passed'))}/{len(report.get('checks', {}))}",
        f"unauthorized_checkpoints: {len(report.get('cleanup', {}).get('unauthorized_checkpoints', []))}",
        f"pro5000_live_pending_count: {len(report.get('pro5000_live_pending', []))}",
    ]
    return "\n".join(lines)


class ProbeProcessOrchestrator:
    """Real orchestration wrapper managing serving subprocesses + trainer execution + guaranteed 8-GPU release.

    Guarantees on normal completion, early stop, OR any exception:
      1. Terminates all spawned service & trainer child processes (SIGTERM -> SIGKILL fallback).
      2. Cleans ephemeral run directories and verifies 0 unauthorized checkpoints.
      3. Runs ``verify_post_release_gpu_fn`` to confirm all 8 GPUs are empty.
    """

    def __init__(
        self,
        *,
        layout: IsolatedRunLayout,
        spawn_fn: Any = None,
        verify_post_release_gpu_fn: Any = None,
    ) -> None:
        self.layout = layout
        self._spawn_fn = spawn_fn
        self._verify_post_release_gpu_fn = verify_post_release_gpu_fn
        self._procs: list[Any] = []
        self._trainer_proc: Any = None
        self._stop_reason: Optional[str] = None
        self._watchdog: Any = None
        self._cleanup_error: Optional[str] = None
        self._step_start_monotonic = time.monotonic()
        self._step_start_file = self.layout.run_dir / "t074_step_start.monotonic"

    def mark_step_start(self, when: Optional[float] = None) -> float:
        """Publish the current trainer step start for the external watchdog."""
        self._step_start_monotonic = time.monotonic() if when is None else float(when)
        self._step_start_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._step_start_file.with_suffix(".tmp")
        tmp.write_text(f"{self._step_start_monotonic:.9f}\n", encoding="ascii")
        tmp.replace(self._step_start_file)
        return self._step_start_monotonic

    def current_step_start_monotonic(self) -> float:
        """Read the trainer's current step timestamp, then process fallback, then memory."""
        try:
            if self._step_start_file.is_file():
                return float(self._step_start_file.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            pass
        proc = self._trainer_proc
        getter = getattr(proc, "get_step_start_monotonic", None) if proc is not None else None
        if callable(getter):
            try:
                return float(getter())
            except Exception:
                pass
        value = getattr(proc, "step_start_monotonic", None) if proc is not None else None
        if isinstance(value, (int, float)):
            return float(value)
        return float(self._step_start_monotonic)

    def start_external_watchdog(self, collector: Any, *, limits: Optional[WatchdogLimits] = None) -> None:
        """Run the 1 Hz stop monitor outside Ray actors and kill on first breach."""
        self._watchdog = OneHzResourceWatchdog(
            sample_fn=collector,
            limits=limits or WatchdogLimits(),
            on_stop=lambda code, message: self.stop_process_group(f"{code}: {message}"),
        )
        self._watchdog.start()

    def stop_external_watchdog(self) -> dict[str, Any]:
        if self._watchdog is None:
            return {}
        self._watchdog.stop()
        result = self._watchdog.summary()
        self._watchdog = None
        return result

    def register_trainer_process(self, proc: Any) -> Any:
        """Register the external trainer process for immediate watchdog termination."""
        self._trainer_proc = proc
        return proc

    def stop_process_group(self, reason: Optional[str] = None) -> None:
        """Terminate trainer and services before cleanup, recording only real stop reasons."""
        if reason is not None and self._stop_reason is None:
            self._stop_reason = str(reason)
        proc = self._trainer_proc
        if proc is not None:
            try:
                if proc.poll() is None:
                    terminate_tree = getattr(proc, "terminate_tree", None)
                    if callable(terminate_tree):
                        terminate_tree()
                    else:
                        proc.terminate()
                    proc.wait(timeout=10.0)
            except Exception:
                try:
                    kill_tree = getattr(proc, "kill_tree", None)
                    if callable(kill_tree):
                        kill_tree()
                    else:
                        proc.kill()
                except Exception:
                    pass
        remaining = getattr(proc, "remaining_processes", None) if proc is not None else None
        if callable(remaining):
            left = remaining()
            if left:
                try:
                    kill_tree = getattr(proc, "kill_tree", None)
                    if callable(kill_tree):
                        kill_tree()
                    else:
                        proc.kill()
                except Exception:
                    pass
                left = remaining()
            if left:
                self._cleanup_error = f"trainer process group residuals: {left}"
        self.release_all_services()

    def start_service(self, cmd: Sequence[str], *, env: Mapping[str, str], name: str) -> Any:
        import subprocess
        if self._spawn_fn is not None:
            proc = self._spawn_fn(list(cmd), env=dict(env), name=name)
        else:
            proc = subprocess.Popen(list(cmd), env=dict(env))
        self._procs.append((name, proc))
        return proc

    def release_all_services(self, *, terminate_timeout_s: float = 10.0) -> dict[str, Any]:
        released: list[dict[str, Any]] = []
        for name, proc in reversed(self._procs):
            rec = {"name": name, "pid": getattr(proc, "pid", None), "terminated": False, "killed": False}
            try:
                if proc.poll() is None:
                    proc.terminate()
                    rec["terminated"] = True
                    try:
                        proc.wait(timeout=terminate_timeout_s)
                    except Exception:
                        proc.kill()
                        rec["killed"] = True
                        proc.wait(timeout=5.0)
                rec["returncode"] = proc.poll()
            except Exception as exc:
                rec["error"] = str(exc)
            released.append(rec)
        self._procs.clear()
        return {"released_services": released, "remaining_active": 0}

    def run_with_cleanup(self, body_fn: Any) -> dict[str, Any]:
        outcome: dict[str, Any] = {"status": "ok", "error": None, "body_result": None}
        try:
            outcome["body_result"] = body_fn(self)
        except Exception as exc:
            outcome["status"] = "exception"
            outcome["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            # Ray/trainer process first, all serving services second, GPU
            # emptiness third, and only then remove the permitted run tree.
            outcome["watchdog_summary"] = self.stop_external_watchdog()
            if self._trainer_proc is not None:
                # Normal completion still terminates the handle but must not
                # fabricate a stop reason. Watchdog/exception paths pass one.
                self.stop_process_group(outcome.get("error") if outcome["status"] == "exception" else None)
            else:
                outcome["service_release"] = self.release_all_services()
            if self._cleanup_error is not None:
                outcome["status"] = "exception"
                outcome["error"] = self._cleanup_error
            if callable(self._verify_post_release_gpu_fn):
                try:
                    receipt = assert_all_8_gpus_empty(
                        self._verify_post_release_gpu_fn(), context="orchestrator_post_release"
                    )
                    outcome["post_release_gpu_check"] = {
                        **receipt,
                        "verified": True,
                        "expected_gpu_count": 8,
                    }
                except Exception as exc:
                    outcome["post_release_gpu_check"] = {
                        "all_empty": False,
                        "verified": True,
                        "expected_gpu_count": 8,
                        "error": str(exc),
                    }
            else:
                # Keep a stable machine-readable receipt when a caller only
                # performs the zero-GPU contract path.  Never claim empty GPUs
                # without an injected live verifier.
                outcome["post_release_gpu_check"] = {
                    "all_empty": False,
                    "verified": False,
                    "expected_gpu_count": 8,
                    "reason": "verifier_not_configured",
                }
            outcome["cleanup"] = cleanup_ephemeral_dirs(self.layout)
            outcome["stop_reason"] = self._stop_reason
        return outcome



def run_approved_cli_launch(args: argparse.Namespace) -> int:
    """Run the explicitly approved real launch path with adapter and services."""
    if not args.trainer_command:
        print("approved launch requires --trainer-command", file=sys.stderr)
        return 2
    work_root = args.work_root if args.work_root is not None else Path.cwd()
    layout = prepare_isolated_layout(work_root / "t074_approved_launch", permitted_ray_parents=(work_root, work_root.parent))
    env = build_isolated_env(
        layout,
        package_root=Path(__file__).resolve().parent.parent,
        eduardorl_dir=args.eduardorl_dir,
        work_dir=layout.run_dir,
        student_api_base="http://127.0.0.1:18101/v1",
        judge_api_base="http://127.0.0.1:18103/v1",
        require_runtime_vars=True,
    )
    # Install the adapter in the parent before the child imports veRL/Ray.
    from . import probe_trainer_entry
    probe_trainer_entry.install_real_verl_entrypoint(require_verl=True)
    orchestrator = ProbeProcessOrchestrator(layout=layout, verify_post_release_gpu_fn=query_gpu_state)
    serving = build_serving_specs(
        pro5000_fast_py=args.base / "envs" / "pro5000-fast" / "bin" / "python",
        qwen4_py=args.base / "envs" / "vllm-qwen4" / "bin" / "python",
        student_model_dir=args.student_model,
        judge_model_dir=args.judge_model,
        student_ports=(18101, 18102), judge_port=18103,
    )
    for spec in [*serving["students"], serving["judge"]]:
        service_env = dict(env)
        service_env.update({str(k): str(v) for k, v in spec.get("extra_env", {}).items()})
        orchestrator.start_service(spec["cmd"], env=service_env, name=str(spec["name"]))
    config = {"t074_trainer_command": list(args.trainer_command)}
    outcome = launch_approved_probe(
        config=config,
        layout=layout,
        allow_approved_launch=True,
        orchestrator=orchestrator,
        trainer_command=args.trainer_command,
        trainer_env=env,
        trainer_cwd=work_root,
    )
    print(json.dumps(outcome, ensure_ascii=False, indent=2, default=str))
    return 0 if outcome.get("status") == "ok" else 2

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-074 Inbox #34 27B full-parameter DPPO probe CLI")
    parser.add_argument("--check-only", action="store_true", help="Run zero-GPU preflight checks and exit")
    parser.add_argument("--approved-launch", action="store_true", help="Run the explicitly approved real child-process launch")
    parser.add_argument("--trainer-command", nargs="+", help="Approved child trainer command, executed outside this CLI process")
    parser.add_argument("--mode", choices=("cu04-dryrun", "pro5000-live"), default="cu04-dryrun")
    parser.add_argument("--work-root", type=Path, default=None, help="Permitted non-/tmp directory for preflight scratch")
    parser.add_argument("--base", type=Path, default=DEFAULT_PRO5000_BASE)
    parser.add_argument("--a7-model", type=Path, default=DEFAULT_A7_MERGED_DIR)
    parser.add_argument("--judge-model", type=Path, default=DEFAULT_QWEN4_JUDGE_DIR)
    parser.add_argument("--student-model", type=Path, default=DEFAULT_STUDENT_LLAMA_DIR)
    parser.add_argument("--eduardorl-dir", type=Path, default=DEFAULT_EDUARDORL_DIR)
    parser.add_argument("--cpu-threads", type=int, default=DEFAULT_CPU_THREADS_PER_WORKER)
    parser.add_argument("--total-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.approved_launch:
        return run_approved_cli_launch(args)

    if not args.check_only:
        print(
            "STOP: Live GPU launch is NOT authorized until code-diff review passes and lead assigns 8 GPUs. "
            "Use --check-only for zero-GPU preflight.",
            file=sys.stderr,
        )
        print("status: launch_blocked_awaiting_approval\nrc: 3\ncalls: 0\nfailures: 0")
        return 3

    work_root = args.work_root if args.work_root is not None else Path.cwd()
    rc, report = run_zero_gpu_preflight(
        work_root=work_root,
        base_dir=args.base,
        a7_model_dir=args.a7_model,
        judge_model_dir=args.judge_model,
        student_model_dir=args.student_model,
        eduardorl_dir=args.eduardorl_dir,
        mode=args.mode,
        cpu_threads_per_worker=args.cpu_threads,
        total_steps=args.total_steps,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("--- MACHINE SUMMARY ---")
    print(format_machine_summary(report))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
