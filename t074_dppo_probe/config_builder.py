"""Requirements 1, 2, 3, 4, 6: Hydra override builder and strict resolved-config assertions
for T-074 Inbox #34 27B full-parameter DPPO probe.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .constants import (
    ADAM_BETAS,
    ADAM_EPS,
    DEFAULT_JUDGE_GPU_UTIL,
    DEFAULT_STUDENT_GPU_UTIL,
    DPPO_CLIP_RATIO_C,
    DPPO_CLIP_RATIO_HIGH,
    DPPO_CLIP_RATIO_LOW,
    GATE_PENALTY,
    GRAD_CLIP,
    JUDGE_GPUS,
    JUDGE_TEMPERATURE,
    JUDGE_TP,
    JUDGE_VOTES,
    LR,
    MAX_MODEL_LEN,
    MAX_PROMPT_LENGTH,
    MAX_RESPONSE_LENGTH,
    MAX_STEPS,
    MIN_EFFECTIVE_CPU_THREADS,
    NUM_STUDENT_ATTEMPTS,
    PPO_MICRO_BATCH_PER_GPU,
    PPO_MINI_BATCH_SIZE,
    RAY_OBJECT_STORE_BYTES,
    REQUIRED_RUNTIME_ENV_VARS,
    ROLLOUT_N,
    STUDENT_GPUS,
    STUDENT_TEMPERATURE,
    TEACHER_TEMPERATURE,
    TEACHER_THINKING_BUDGET,
    TEACHER_TURN_MAX_TOKENS,
    TEACHER_VISIBLE_BUDGET,
    TRAIN_BATCH_SIZE,
    TUTOR_GPUS,
    TUTOR_REPLICAS,
    TUTOR_TP,
    UPDATE_WEIGHTS_BUCKET_MB,
)
from .dataset_pool import assert_training_pool_path
from .no_write_guard import IsolatedRunLayout, assert_not_tmp_path, build_pythonpath_value

QWEN35_WRAP_CLASSES = ("Qwen3_5DecoderLayer", "Qwen3_5VisionBlock")
QWEN4_SERVED_MODEL_NAME = "judge-local"
QWEN4_NO_THINKING_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
VLLM_WORKER_EXTENSION_CLS = "t074_dppo_probe.no_write_guard.T074vLLMColocateWorkerExtension"
EDUARDO_INTERACTION_CONFIG_REL = Path("eduardo") / "eduardo_interaction_config.yaml"
EDUARDO_AGENT_LOOP_CONFIG_REL = Path("eduardo") / "eduardo_agent_loop_config.yaml"


def render_interaction_config(
    *,
    eduardorl_dir: Path,
    output_path: Path,
    student_model: str,
    student_concurrency: int = 32,
) -> Path:
    """Render task-local interaction YAML from frozen ``eduardo/eduardo_interaction_config.yaml``.

    Replaces the hardcoded ``student_model: Llama-3.1-8B-Instruct-${oc.env:USER}`` and
    ``student_concurrency: 256`` without modifying frozen EduardoRL.
    """
    import yaml

    src = Path(eduardorl_dir) / EDUARDO_INTERACTION_CONFIG_REL
    if not src.is_file():
        raise FileNotFoundError(
            f"Missing frozen EduardoRL interaction config at {src} "
            f"(expected relative path {EDUARDO_INTERACTION_CONFIG_REL})"
        )
    out = assert_not_tmp_path(Path(output_path), label="rendered_interaction_config")
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("interaction"), list) or not data["interaction"]:
        raise ConfigAssertionError(f"Unexpected interaction YAML structure in {src}")
    updated = False
    for entry in data["interaction"]:
        if isinstance(entry, dict) and entry.get("name") == "eduardo":
            cfg_block = entry.setdefault("config", {})
            cfg_block["student_model"] = str(student_model)
            cfg_block["student_concurrency"] = int(student_concurrency)
            updated = True
    if not updated:
        raise ConfigAssertionError(f"No 'eduardo' entry found in {src}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


class ConfigAssertionError(ValueError):
    """Raised when resolved training/rollout/guard configuration violates Inbox #34."""


def _hydra_quote(val: Any) -> str:
    """Safely single-quote a string/path value for Hydra override grammar (handles Unicode, colons, JSON)."""
    s = str(val).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{s}'"


def keep_teacher_budgets(config: Any) -> None:
    """Give ``EduardoAgentLoop`` its 150 + 512 budget back after veRL's reward-config migration.

    ``migrate_legacy_reward_impl`` moves ``custom_reward_function`` under ``reward`` and deletes the original,
    but the frozen agent loop reads only the original key and would fall back to 400 + 400 = 800 tokens per
    turn. Same approach as frozen T-017 ``pro5000_trainer_entry.py``.
    """
    from omegaconf import open_dict

    kwargs = config.reward.custom_reward_function.reward_kwargs
    budgets = {k: int(kwargs[k]) for k in ("max_tokens_per_turn", "max_thinking_tokens_per_turn")}
    if tuple(budgets.values()) != (TEACHER_VISIBLE_BUDGET, TEACHER_THINKING_BUDGET):
        raise ConfigAssertionError(f"Teacher budgets after migration are {budgets}, expected 150/512")
    with open_dict(config):
        config.custom_reward_function = {"reward_kwargs": budgets}


def _get_nested(cfg: Mapping[str, Any], dotted_key: str) -> Any:
    cur: Any = cfg
    for part in dotted_key.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            raise ConfigAssertionError(f"Missing required config key: {dotted_key}")
    return cur


def _assert_eq(cfg: Mapping[str, Any], dotted_key: str, expected: Any) -> None:
    got = _get_nested(cfg, dotted_key)
    if isinstance(expected, float):
        try:
            got_val = float(got)
        except (TypeError, ValueError) as exc:
            raise ConfigAssertionError(f"{dotted_key}: expected {expected!r}, got {got!r}") from exc
        if abs(got_val - expected) > 1e-12 * max(1.0, abs(expected)):
            raise ConfigAssertionError(f"{dotted_key}: expected {expected!r}, got {got!r}")
        return
    if isinstance(expected, (list, tuple)):
        if list(got) != list(expected):
            raise ConfigAssertionError(f"{dotted_key}: expected {list(expected)!r}, got {got!r}")
        return
    if got != expected:
        raise ConfigAssertionError(f"{dotted_key}: expected {expected!r}, got {got!r}")


def build_probe_overrides(
    *,
    layout: IsolatedRunLayout,
    a7_model_dir: Path,
    train_parquet: Path,
    val_placeholder_parquet: Path,
    interaction_config_path: Path,
    student_model_name: str,
    judge_model_name: str = QWEN4_SERVED_MODEL_NAME,
    total_steps: int = MAX_STEPS,
    student_concurrency: int = 32,
    judge_concurrency: int = 16,
    cpu_threads_per_worker: int = 32,
    eduardorl_dir: Path | None = None,
    package_root: Path | None = None,
    runtime_env_vars: Mapping[str, str] | None = None,
) -> list[str]:
    """Construct complete Hydra override list for T-074 Inbox #34 full-param 27B DPPO probe."""
    if not (1 <= int(total_steps) <= MAX_STEPS):
        raise ConfigAssertionError(f"total_steps must be in [1, {MAX_STEPS}], got {total_steps}")
    assert_training_pool_path(train_parquet, label="train_parquet")
    assert_training_pool_path(val_placeholder_parquet, label="val_placeholder_parquet")
    assert_not_tmp_path(layout.raytmp, label="raytmp")
    assert_not_tmp_path(layout.zmq_dir, label="zmq_dir")
    assert_not_tmp_path(layout.hydra_dir, label="hydra_dir")
    assert_not_tmp_path(layout.conversations_dir, label="conversations_dir")

    # Ray _system_config per-subkey overrides (Hydra parses into Mapping, never raw str!)
    spill_cfg_json = json.dumps(
        {
            "type": "filesystem",
            "params": {"directory_path": str(layout.spill_forbidden_dir)},
        },
        separators=(",", ":"),
    )

    py_path = build_pythonpath_value(
        package_root=package_root,
        eduardorl_dir=eduardorl_dir,
        existing=(runtime_env_vars.get("PYTHONPATH") if runtime_env_vars else None),
    )

    edu_recipe_dir = (
        str(runtime_env_vars["EDUARDO_RECIPE_DIR"])
        if runtime_env_vars and runtime_env_vars.get("EDUARDO_RECIPE_DIR")
        else (str(Path(eduardorl_dir) / "eduardo") if eduardorl_dir is not None else str(interaction_config_path.parent))
    )
    work_dir_val = (
        str(runtime_env_vars["WORK_DIR"])
        if runtime_env_vars and runtime_env_vars.get("WORK_DIR")
        else str(layout.run_dir)
    )
    experiment_val = (
        str(runtime_env_vars["EXPERIMENT"])
        if runtime_env_vars and runtime_env_vars.get("EXPERIMENT")
        else layout.run_dir.name
    )
    serving_api_key_val = (
        str(runtime_env_vars["SERVING_API_KEY"])
        if runtime_env_vars and runtime_env_vars.get("SERVING_API_KEY")
        else "EMPTY"
    )
    student_api_base_val = (
        str(runtime_env_vars["STUDENT_API_BASE"])
        if runtime_env_vars and runtime_env_vars.get("STUDENT_API_BASE")
        else "http://127.0.0.1:18101/v1"
    )
    judge_api_base_val = (
        str(runtime_env_vars["JUDGE_API_BASE"])
        if runtime_env_vars and runtime_env_vars.get("JUDGE_API_BASE")
        else "http://127.0.0.1:18103/v1"
    )

    run_start_val = str((runtime_env_vars or {}).get("T074_RUN_START_MONOTONIC") or "")

    overrides = [
        # Hydra output strictly inside permitted run dir
        f"hydra.run.dir={_hydra_quote(layout.hydra_dir)}",
        "hydra.output_subdir=null",
        # 4 tutor GPUs, TP=4, 1 replica (4+2+2 layout)
        "trainer.nnodes=1",
        # Token balancing would scatter problems over ranks; the probe trainer orders minibatches itself
        "trainer.balance_batch=false",
        f"trainer.n_gpus_per_node={len(TUTOR_GPUS)}",
        f"actor_rollout_ref.model.path={_hydra_quote(a7_model_dir)}",
        "actor_rollout_ref.model.use_shm=false",
        "actor_rollout_ref.model.enable_gradient_checkpointing=true",
        "actor_rollout_ref.model.lora_rank=0",
        # Req 1: FSDP2 + CPUOffloadPolicy (param/optimizer manual offload OFF, vision tower UNFROZEN)
        "actor_rollout_ref.actor.strategy=fsdp2",
        "++actor_rollout_ref.actor.fsdp_config.offload_policy=true",
        "actor_rollout_ref.actor.fsdp_config.param_offload=false",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=false",
        f"actor_rollout_ref.actor.fsdp_config.fsdp_size={len(TUTOR_GPUS)}",
        "actor_rollout_ref.actor.fsdp_config.reshard_after_forward=true",
        "actor_rollout_ref.actor.fsdp_config.model_dtype=fp32",
        "++actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[Qwen3_5DecoderLayer,Qwen3_5VisionBlock]",
        "++actor_rollout_ref.actor.freeze_vision_tower=false",
        # Req 2: 4 problems x 16 lessons, 2 minibatches of 2 problems (exercises old_log_prob)
        f"data.train_batch_size={TRAIN_BATCH_SIZE}",
        f"data.train_files={_hydra_quote(train_parquet)}",
        f"data.val_files={_hydra_quote(val_placeholder_parquet)}",
        f"data.max_prompt_length={MAX_PROMPT_LENGTH}",
        f"data.max_response_length={MAX_RESPONSE_LENGTH}",
        "data.shuffle=false",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={PPO_MINI_BATCH_SIZE}",
        "actor_rollout_ref.actor.ppo_epochs=1",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={PPO_MICRO_BATCH_PER_GPU}",
        "actor_rollout_ref.actor.use_dynamic_bsz=false",
        # Author DPPO-TV & AdamW (KL off, token-mean)
        "algorithm.adv_estimator=grpo",
        "algorithm.norm_adv_by_std_in_grpo=false",
        "algorithm.use_kl_in_reward=false",
        "actor_rollout_ref.actor.use_kl_loss=false",
        "actor_rollout_ref.actor.policy_loss.loss_mode=dppo_tv",
        f"actor_rollout_ref.actor.clip_ratio_low={DPPO_CLIP_RATIO_LOW}",
        f"actor_rollout_ref.actor.clip_ratio_high={DPPO_CLIP_RATIO_HIGH}",
        f"actor_rollout_ref.actor.clip_ratio_c={DPPO_CLIP_RATIO_C}",
        f"actor_rollout_ref.actor.grad_clip={GRAD_CLIP}",
        "actor_rollout_ref.actor.loss_agg_mode=token-mean",
        f"actor_rollout_ref.actor.optim.lr={LR}",
        f"actor_rollout_ref.actor.optim.betas=[{ADAM_BETAS[0]},{ADAM_BETAS[1]}]",
        f"actor_rollout_ref.actor.optim.override_optimizer_config.eps={ADAM_EPS}",
        # Rollout: TP=4, n=16, 6144 MiB bucket, T-017 thinking policy (strict prefix check, 662/turn)
        f"actor_rollout_ref.rollout.n={ROLLOUT_N}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={TUTOR_TP}",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.58",
        "actor_rollout_ref.rollout.free_cache_engine=true",
        f"actor_rollout_ref.rollout.temperature={TEACHER_TEMPERATURE}",
        "actor_rollout_ref.rollout.calculate_log_probs=true",
        f"actor_rollout_ref.rollout.max_model_len={MAX_MODEL_LEN}",
        f"actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes={UPDATE_WEIGHTS_BUCKET_MB}",
        f"++actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls={VLLM_WORKER_EXTENSION_CLS}",
        "actor_rollout_ref.rollout.multi_turn.enable=true",
        "actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=strict",
        f"actor_rollout_ref.rollout.multi_turn.interaction_config_path={_hydra_quote(interaction_config_path)}",
        "actor_rollout_ref.rollout.agent.num_workers=2",
        # Author EduardoRL learning-gain reward + hard double gate (no legacy accuracy reward / no v10 0-score)
        "reward.num_workers=2",
        "reward_model.num_workers=null",
        "custom_reward_function.path=pkg://eduardo.reward_function",
        "custom_reward_function.name=eduardo_reward_func",
        f"custom_reward_function.reward_kwargs.num_student_attempts={NUM_STUDENT_ATTEMPTS}",
        f"custom_reward_function.reward_kwargs.max_tokens_per_turn={TEACHER_VISIBLE_BUDGET}",
        f"custom_reward_function.reward_kwargs.max_thinking_tokens_per_turn={TEACHER_THINKING_BUDGET}",
        "custom_reward_function.reward_kwargs.judge_hard_gate=true",
        f"custom_reward_function.reward_kwargs.gate_penalty={GATE_PENALTY}",
        f"custom_reward_function.reward_kwargs.judge_votes={JUDGE_VOTES}",
        "custom_reward_function.reward_kwargs.omit_teacher_turns=true",
        "custom_reward_function.reward_kwargs.test_on_transfer=true",
        "custom_reward_function.reward_kwargs.enable_thinking=true",
        "custom_reward_function.reward_kwargs.eoc_bonus=0.0",
        "custom_reward_function.reward_kwargs.think_reward=0.0",
        f"custom_reward_function.reward_kwargs.student_temperature={STUDENT_TEMPERATURE}",
        f"custom_reward_function.reward_kwargs.judge_temperature={JUDGE_TEMPERATURE}",
        f"custom_reward_function.reward_kwargs.judge_concurrency={judge_concurrency}",
        f"custom_reward_function.reward_kwargs.student_concurrency={student_concurrency}",
        "custom_reward_function.reward_kwargs.eval_judge_model=''",
        f"vars.student_model_name={_hydra_quote(student_model_name)}",
        f"vars.judge_model_name={_hydra_quote(judge_model_name)}",
        # Req 3: Zero checkpoints, zero extra validation, Ray 8 GiB no-spill, non-/tmp raytmp, worker hook
        f"trainer.total_training_steps={int(total_steps)}",
        "trainer.save_freq=-1",
        "trainer.test_freq=-1",
        "trainer.val_before_train=false",
        "trainer.val_only=false",
        "trainer.resume_mode=disable",
        "trainer.max_actor_ckpt_to_keep=0",
        "trainer.del_local_ckpt_after_load=false",
        f"trainer.default_local_dir={_hydra_quote(layout.run_dir / 'forbidden_ckpt_dir')}",
        "trainer.logger=[console]",
        "+ray_kwargs.ray_init.address=local",
        f"+ray_kwargs.ray_init._temp_dir={_hydra_quote(layout.raytmp)}",
        f"+ray_kwargs.ray_init.object_store_memory={RAY_OBJECT_STORE_BYTES}",
        "+ray_kwargs.ray_init._system_config.automatic_object_spilling_enabled=false",
        f"+ray_kwargs.ray_init._system_config.object_spilling_config={_hydra_quote(spill_cfg_json)}",
        "+ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=t074_dppo_probe.no_write_guard.install_worker_guards",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH={_hydra_quote(py_path)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.EDUARDO_RECIPE_DIR={_hydra_quote(edu_recipe_dir)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.WORK_DIR={_hydra_quote(work_dir_val)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.EXPERIMENT={_hydra_quote(experiment_val)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.SERVING_API_KEY={_hydra_quote(serving_api_key_val)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.STUDENT_API_BASE={_hydra_quote(student_api_base_val)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.JUDGE_API_BASE={_hydra_quote(judge_api_base_val)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.EDUARDO_CONV_DIR={_hydra_quote(layout.conversations_dir)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.EDU_QUEUE_METRICS_DIR={_hydra_quote(layout.queue_metrics_dir)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.T074_ZMQ_DIR={_hydra_quote(layout.zmq_dir)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.T074_PERMITTED_ROOT={_hydra_quote(layout.run_dir)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.T074_RAY_TMP={_hydra_quote(layout.raytmp)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.T074_LOGS_DIR={_hydra_quote(layout.logs_dir)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.T074_TARGET_CPU_THREADS={_hydra_quote(int(cpu_threads_per_worker))}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.T074_MIN_CPU_THREADS={_hydra_quote(int(MIN_EFFECTIVE_CPU_THREADS))}",
        # Ray rejects non-string env_vars, and unquoted digits come out of Hydra as int
        "+ray_kwargs.ray_init.runtime_env.env_vars.T074_STRICT_CPU_THREADS='1'",
        "+ray_kwargs.ray_init.runtime_env.env_vars.T074_REQUIRE_VERL='1'",
        "+ray_kwargs.ray_init.runtime_env.env_vars.T074_REQUIRE_EDUARDO='1'",
        # The setup hook imports veRL before Ray assigns GPUs; without this the import would initialise CUDA
        "+ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_NVML_BASED_CUDA_CHECK='1'",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_RPC_BASE_PATH={_hydra_quote(layout.raytmp)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.T074_RUN_START_MONOTONIC={_hydra_quote(run_start_val)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS={_hydra_quote(int(cpu_threads_per_worker))}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.MKL_NUM_THREADS={_hydra_quote(int(cpu_threads_per_worker))}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.TMPDIR={_hydra_quote(layout.tmp_dir)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.TRITON_CACHE_DIR={_hydra_quote(layout.triton_cache_dir)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.TORCHINDUCTOR_CACHE_DIR={_hydra_quote(layout.inductor_cache_dir)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.HF_HOME={_hydra_quote(layout.hf_home)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT={_hydra_quote(layout.vllm_cache_root)}",
    ]
    return overrides


def assert_resolved_probe_config(
    config: Mapping[str, Any],
    *,
    permitted_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    """Startup assertion on the ACTUAL resolved config (Requirements 1, 2, 3, 4, 6)."""
    # Req 1: FSDP2 + CPUOffloadPolicy + NO manual offload + NO LoRA + vision tower NOT frozen
    _assert_eq(config, "actor_rollout_ref.actor.strategy", "fsdp2")
    _assert_eq(config, "actor_rollout_ref.actor.fsdp_config.offload_policy", True)
    _assert_eq(config, "actor_rollout_ref.actor.fsdp_config.param_offload", False)
    _assert_eq(config, "actor_rollout_ref.actor.fsdp_config.optimizer_offload", False)
    _assert_eq(config, "actor_rollout_ref.actor.fsdp_config.fsdp_size", len(TUTOR_GPUS))
    _assert_eq(config, "actor_rollout_ref.actor.fsdp_config.reshard_after_forward", True)
    _assert_eq(config, "actor_rollout_ref.actor.fsdp_config.model_dtype", "fp32")
    _assert_eq(config, "actor_rollout_ref.actor.freeze_vision_tower", False)
    lora_rank = _get_nested(config, "actor_rollout_ref.model.lora_rank")
    if lora_rank not in (0, None):
        raise ConfigAssertionError(f"Full-param probe forbids LoRA; got lora_rank={lora_rank!r}")
    _assert_eq(config, "actor_rollout_ref.model.use_shm", False)

    # Req 2: TP=4, 4x16 batch, 2x2-problem minibatches (old_log_prob path exercised)
    n_gpus = int(_get_nested(config, "trainer.n_gpus_per_node"))
    tp = int(_get_nested(config, "actor_rollout_ref.rollout.tensor_model_parallel_size"))
    if n_gpus != len(TUTOR_GPUS) or tp != TUTOR_TP:
        raise ConfigAssertionError(f"Expected n_gpus_per_node={len(TUTOR_GPUS)}, TP={TUTOR_TP}; got {n_gpus}, {tp}")
    if n_gpus % tp != 0:
        raise ConfigAssertionError(f"n_gpus_per_node ({n_gpus}) not divisible by TP ({tp})")
    expected_replicas = n_gpus // tp
    if expected_replicas * tp != len(TUTOR_GPUS):
        raise ConfigAssertionError(f"replicas * tp ({expected_replicas}*{tp}) != {len(TUTOR_GPUS)}")

    train_bs = int(_get_nested(config, "data.train_batch_size"))
    mini_bs = int(_get_nested(config, "actor_rollout_ref.actor.ppo_mini_batch_size"))
    if train_bs != TRAIN_BATCH_SIZE or mini_bs != PPO_MINI_BATCH_SIZE:
        raise ConfigAssertionError(
            f"Expected train_batch_size={TRAIN_BATCH_SIZE}, ppo_mini_batch_size={PPO_MINI_BATCH_SIZE}; "
            f"got {train_bs}, {mini_bs}"
        )
    num_minibatches = train_bs // mini_bs
    if num_minibatches < 2 or train_bs % mini_bs != 0:
        raise ConfigAssertionError(
            f"Must have >=2 exact minibatches to exercise old_log_prob path; got {train_bs}/{mini_bs}"
        )
    _assert_eq(config, "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu", PPO_MICRO_BATCH_PER_GPU)
    _assert_eq(config, "actor_rollout_ref.rollout.n", ROLLOUT_N)
    _assert_eq(
        config,
        "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes",
        UPDATE_WEIGHTS_BUCKET_MB,
    )
    _assert_eq(
        config,
        "actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls",
        VLLM_WORKER_EXTENSION_CLS,
    )
    _assert_eq(config, "data.max_prompt_length", MAX_PROMPT_LENGTH)
    _assert_eq(config, "data.max_response_length", MAX_RESPONSE_LENGTH)
    _assert_eq(config, "actor_rollout_ref.rollout.max_model_len", MAX_MODEL_LEN)
    _assert_eq(config, "actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode", "strict")

    # Teacher history thinking follows T-017 (not additionally enabling preserve_thinking)
    chat_kwargs = config.get("data", {}).get("apply_chat_template_kwargs", {})
    if isinstance(chat_kwargs, Mapping) and chat_kwargs.get("preserve_thinking") is True:
        raise ConfigAssertionError(
            "preserve_thinking must NOT be additionally enabled (Inbox #34: follow T-017)"
        )

    # DPPO-TV + Author learning gain reward
    _assert_eq(config, "algorithm.adv_estimator", "grpo")
    _assert_eq(config, "algorithm.norm_adv_by_std_in_grpo", False)
    _assert_eq(config, "algorithm.use_kl_in_reward", False)
    _assert_eq(config, "actor_rollout_ref.actor.use_kl_loss", False)
    _assert_eq(config, "actor_rollout_ref.actor.policy_loss.loss_mode", "dppo_tv")
    _assert_eq(config, "actor_rollout_ref.actor.loss_agg_mode", "token-mean")
    _assert_eq(config, "actor_rollout_ref.actor.optim.lr", LR)
    _assert_eq(config, "actor_rollout_ref.actor.grad_clip", GRAD_CLIP)

    # veRL's migration moves custom_reward_function under `reward`; accept either stage, prefer the migrated one
    migrated = config.get("reward") if isinstance(config, Mapping) else None
    has_migrated = isinstance(migrated, Mapping) and bool((migrated.get("custom_reward_function") or {}).get("path"))
    crf = "reward.custom_reward_function" if has_migrated else "custom_reward_function"
    rw = _get_nested(config, f"{crf}.reward_kwargs")
    if has_migrated:
        # This is the only place EduardoAgentLoop looks at
        loop_kwargs = _get_nested(config, "custom_reward_function.reward_kwargs")
        for key in ("max_tokens_per_turn", "max_thinking_tokens_per_turn"):
            if int(loop_kwargs[key]) != int(rw[key]):
                raise ConfigAssertionError(f"Agent loop and reward disagree on {key}")
    vis_b = int(rw["max_tokens_per_turn"])
    thk_b = int(rw["max_thinking_tokens_per_turn"])
    if (vis_b, thk_b) != (TEACHER_VISIBLE_BUDGET, TEACHER_THINKING_BUDGET) or (vis_b + thk_b) != TEACHER_TURN_MAX_TOKENS:
        raise ConfigAssertionError(f"Teacher turn budget must be 150+512=662, got {vis_b}+{thk_b}")
    _assert_eq(config, f"{crf}.path", "pkg://eduardo.reward_function")
    _assert_eq(config, f"{crf}.name", "eduardo_reward_func")
    _assert_eq(config, f"{crf}.reward_kwargs.num_student_attempts", NUM_STUDENT_ATTEMPTS)
    _assert_eq(config, f"{crf}.reward_kwargs.judge_hard_gate", True)
    _assert_eq(config, f"{crf}.reward_kwargs.gate_penalty", GATE_PENALTY)
    _assert_eq(config, f"{crf}.reward_kwargs.omit_teacher_turns", True)
    _assert_eq(config, f"{crf}.reward_kwargs.test_on_transfer", True)

    _assert_eq(config, "trainer.balance_batch", False)

    # Req 3: Zero checkpoints, zero extra validation, Ray 8 GiB, non-/tmp raytmp & conv dir
    total_steps = int(_get_nested(config, "trainer.total_training_steps"))
    if not (1 <= total_steps <= MAX_STEPS):
        raise ConfigAssertionError(f"trainer.total_training_steps must be in [1, {MAX_STEPS}], got {total_steps}")
    _assert_eq(config, "trainer.save_freq", -1)
    _assert_eq(config, "trainer.test_freq", -1)
    _assert_eq(config, "trainer.val_before_train", False)
    _assert_eq(config, "trainer.resume_mode", "disable")

    ray_init = _get_nested(config, "ray_kwargs.ray_init")
    if int(ray_init["object_store_memory"]) != RAY_OBJECT_STORE_BYTES:
        raise ConfigAssertionError(
            f"Ray object_store_memory must be {RAY_OBJECT_STORE_BYTES}, got {ray_init['object_store_memory']}"
        )
    sys_cfg = ray_init.get("_system_config")
    if not isinstance(sys_cfg, Mapping):
        raise ConfigAssertionError(
            f"ray_kwargs.ray_init._system_config must be a Mapping (not str), got {type(sys_cfg).__name__}"
        )
    if sys_cfg.get("automatic_object_spilling_enabled") is not False:
        raise ConfigAssertionError(
            f"ray_init._system_config.automatic_object_spilling_enabled must be False, got {sys_cfg.get('automatic_object_spilling_enabled')!r}"
        )
    spill_raw = sys_cfg.get("object_spilling_config")
    if not isinstance(spill_raw, str) or not spill_raw.strip():
        raise ConfigAssertionError("ray_init._system_config.object_spilling_config must be a non-empty JSON string")
    try:
        spill_parsed = json.loads(spill_raw)
    except json.JSONDecodeError as exc:
        raise ConfigAssertionError(f"Invalid JSON in object_spilling_config: {exc}") from exc
    spill_dir = spill_parsed.get("params", {}).get("directory_path", "")
    assert_not_tmp_path(Path(str(spill_dir)), label="object_spilling_config.directory_path", permitted_roots=permitted_roots)

    ray_tmp = Path(str(ray_init["_temp_dir"]))
    assert_not_tmp_path(ray_tmp, label="ray_init._temp_dir", permitted_roots=permitted_roots)

    ray_env_vars = _get_nested(config, "ray_kwargs.ray_init.runtime_env.env_vars")
    non_str = {k: type(v).__name__ for k, v in ray_env_vars.items() if not isinstance(v, str)}
    if non_str:
        raise ConfigAssertionError(f"Ray requires string env_vars, got {non_str}")
    if not str(ray_env_vars.get("PYTHONPATH") or "").strip():
        raise ConfigAssertionError("ray_init.runtime_env.env_vars.PYTHONPATH must be explicitly populated")
    for req_key in REQUIRED_RUNTIME_ENV_VARS:
        if not str(ray_env_vars.get(req_key) or "").strip():
            raise ConfigAssertionError(f"ray_init.runtime_env.env_vars.{req_key} must be non-empty")
    conv_dir = str(ray_env_vars["EDUARDO_CONV_DIR"])
    if conv_dir == "/dev/null":
        raise ConfigAssertionError("EDUARDO_CONV_DIR cannot be /dev/null (Worker Notice #20)")
    assert_not_tmp_path(Path(conv_dir), label="EDUARDO_CONV_DIR", permitted_roots=permitted_roots)
    assert_not_tmp_path(Path(str(ray_env_vars["T074_ZMQ_DIR"])), label="T074_ZMQ_DIR", permitted_roots=permitted_roots)

    # Req 6: Train & placeholder val paths cannot reference Dev/Test
    assert_training_pool_path(Path(str(_get_nested(config, "data.train_files"))), label="data.train_files")
    assert_training_pool_path(Path(str(_get_nested(config, "data.val_files"))), label="data.val_files")

    return {
        "strategy": "fsdp2",
        "offload_policy": True,
        "param_offload": False,
        "optimizer_offload": False,
        "freeze_vision_tower": False,
        "lora_rank": 0,
        "tutor_gpus": n_gpus,
        "tutor_tp": tp,
        "expected_tutor_replicas": expected_replicas,
        "train_batch_size": train_bs,
        "rollout_n": ROLLOUT_N,
        "ppo_mini_batch_size": mini_bs,
        "num_minibatches_per_step": num_minibatches,
        "total_training_steps": total_steps,
        "save_freq": -1,
        "test_freq": -1,
        "ray_object_store_memory": RAY_OBJECT_STORE_BYTES,
        "teacher_turn_max_tokens": vis_b + thk_b,
        "reward_config_location": crf,
    }


def assert_rollout_topology(tutor_replicas: int, tutor_tp: int, tutor_gpus: int = len(TUTOR_GPUS)) -> dict[str, int]:
    """Requirement 2: Replace T-017 `replicas == tutor_gpus` with `replicas * tp == tutor_gpus`."""
    if tutor_replicas <= 0 or tutor_tp <= 0:
        raise ConfigAssertionError(f"Invalid rollout topology: replicas={tutor_replicas}, tp={tutor_tp}")
    if tutor_replicas * tutor_tp != tutor_gpus:
        raise ConfigAssertionError(
            f"Rollout topology mismatch: tutor_replicas ({tutor_replicas}) * tutor_tp ({tutor_tp}) "
            f"!= tutor_gpus ({tutor_gpus})"
        )
    if tutor_tp != TUTOR_TP or tutor_replicas != TUTOR_REPLICAS:
        raise ConfigAssertionError(
            f"Inbox #34 requires TP={TUTOR_TP}, replicas={TUTOR_REPLICAS}; got TP={tutor_tp}, replicas={tutor_replicas}"
        )
    return {"tutor_replicas": tutor_replicas, "tutor_tp": tutor_tp, "tutor_gpus": tutor_gpus}


def build_serving_specs(
    *,
    pro5000_fast_py: Path,
    qwen4_py: Path,
    student_model_dir: Path,
    judge_model_dir: Path,
    student_ports: tuple[int, int],
    judge_port: int,
    student_gpu_util: float = DEFAULT_STUDENT_GPU_UTIL,
    judge_gpu_util: float = DEFAULT_JUDGE_GPU_UTIL,
) -> dict[str, Any]:
    """Build 4+2+2 service launch specs (GPU 4-5 Qwen4 no-thinking TP=2, GPU 6 & 7 2x Llama-8B TP=1).

    Default ``student_gpu_util=0.72`` and ``judge_gpu_util=0.72`` intentionally keep safe VRAM
    headroom below the 66,073 MiB (90%) hard stop line: historical Pro 5000 runs reached
    65,645 MiB on Qwen4 (428 MiB below stop) and 66,927–67,771 MiB on Llama-8B (above stop)
    at higher utilization settings.
    """
    if not (0.10 <= float(student_gpu_util) <= 0.85):
        raise ConfigAssertionError(f"student_gpu_util out of safe bounds: {student_gpu_util}")
    if not (0.10 <= float(judge_gpu_util) <= 0.85):
        raise ConfigAssertionError(f"judge_gpu_util out of safe bounds: {judge_gpu_util}")
    students = []
    for idx, (gpu_id, port) in enumerate(zip(STUDENT_GPUS, student_ports)):
        students.append(
            {
                "name": f"student_{idx}",
                "gpus": [gpu_id],
                "port": port,
                "cmd": [
                    str(pro5000_fast_py),
                    "-B",
                    "-m",
                    "vllm.entrypoints.openai.api_server",
                    "--model",
                    str(student_model_dir),
                    "--served-model-name",
                    "Meta-Llama-3.1-8B-Instruct",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--dtype",
                    "bfloat16",
                    "--gpu-memory-utilization",
                    f"{student_gpu_util:.2f}",
                    "--max-model-len",
                    "32768",
                    "--max-num-seqs",
                    "256",
                    "--tensor-parallel-size",
                    "1",
                    "--data-parallel-size",
                    "1",
                    "--enable-chunked-prefill",
                    "--enable-prefix-caching",
                ],
            }
        )

    judge = {
        "name": "judge_qwen4",
        "gpus": list(JUDGE_GPUS),
        "port": judge_port,
        "extra_env": {
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "PYTHONPATH": "",
        },
        "request_extra_body": dict(QWEN4_NO_THINKING_EXTRA_BODY),
        "cmd": [
            str(qwen4_py),
            "-B",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            str(judge_model_dir),
            "--served-model-name",
            QWEN4_SERVED_MODEL_NAME,
            "--host",
            "127.0.0.1",
            "--port",
            str(judge_port),
            "--dtype",
            "bfloat16",
            "--gpu-memory-utilization",
            f"{judge_gpu_util:.2f}",
            "--max-model-len",
            "32768",
            "--tensor-parallel-size",
            str(JUDGE_TP),
            "--language-model-only",
            "--default-chat-template-kwargs",
            json.dumps({"enable_thinking": False}, separators=(",", ":")),
        ],
    }
    return {
        "layout": {
            "tutor_gpus": list(TUTOR_GPUS),
            "judge_gpus": list(JUDGE_GPUS),
            "student_gpus": list(STUDENT_GPUS),
        },
        "gpu_util_safety_note": (
            "Defaults student_gpu_util=0.72, judge_gpu_util=0.72 leave safe headroom below 66,073 MiB "
            "(90% stop line) given historical Pro 5000 peaks (Qwen4 65,645 MiB, Llama-8B 66,927-67,771 MiB)."
        ),
        "student_gpu_util": float(student_gpu_util),
        "judge_gpu_util": float(judge_gpu_util),
        "students": students,
        "judge": judge,
    }
