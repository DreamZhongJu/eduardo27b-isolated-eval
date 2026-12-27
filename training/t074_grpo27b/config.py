"""Locked configuration, Hydra overrides, and policy-loss verification for T-074.

Every hyperparameter is pinned explicitly here (worker rule 23); nothing is left
to an entry-script default.  Differences from the legacy 4B / Eduardo / T-061
entrypoints are recorded in ``LEGACY_DIFFS`` for Stage 0 review.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Mapping, Optional

# ---------------------------------------------------------------- Pro 5000 paths
BASE = Path("/data/users/zhujie/bzhang/a_group_pro5000")
RUN_DIR = BASE / "runs" / "t074_grpo27b_v1"

# Read-only T-053 SFT merged weights (bf16, verified in T-053 wrapup)
SFT_MERGED_DIR = Path("/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged")
SFT_BASE_DIR = BASE / "weights" / "Qwen3.6-27B"
SFT_ADAPTER_BACKUP_DIR = BASE / "runs" / "t053_cs_bsp_27b_v1" / "sft_best_adapter_backup"
EXPECTED_SFT_SHARD_SHA256 = {
    "model-00001-of-00002.safetensors": "4fc7b022fda9907e783284fa11ff452b46f78f36104fe4dd6f3b806e4f36e11f",
    "model-00002-of-00002.safetensors": "61818ebfd69ab989b02d09d2cdd3056dca652738d1df703d77fc651627738cfe",
}
EXPECTED_SFT_ADAPTER_SHA256 = {
    "adapter_model.safetensors": "23b4df394d853ccc914288cf04f53c30c4de9c9ab9a1cf43b4bbbe292e850693",
    "adapter_config.json": "9f7d763b3f12b961c4c800e6a35dbbd711702313ad8509dd0fc31f20a2eef594",
}

# Frozen student & local Qwen4 judge (worker rules 24, 25)
STUDENT_MODEL_DIR = BASE / "weights" / "Meta-Llama-3.1-8B-Instruct"
QWEN4_JUDGE_DIR = BASE / "weights" / "Qwen4-35B-A3B"
QWEN4_SERVED_NAME = "judge-local"
STUDENT_SERVED_NAME = "student-llama8b"

# Pre-spine 1,389-problem pool from T-061 Stage 1 (read-only)
T061_POOL_IDS_JSONL = BASE / "runs" / "t061_graph_rl_v1" / "pool" / "pool_ids.jsonl"
T061_POOL_TRAIN_PARQUET = BASE / "runs" / "t061_graph_rl_v1" / "data" / "train.parquet"
DEV100_VAL_PARQUET = BASE / "data" / "routeA2_t035" / "val.parquet"
DEV500_IDS_JSONL = BASE / "runs" / "t054_w2_inventory_v1" / "dev500_ids.jsonl"

# Expected grader versions (worker rule 10, matching pro5000-fast & T-061)
EXPECTED_GRADER_VERSIONS = {
    "math-verify": "0.8.0",
    "latex2sympy2-extended": "1.10.2",
}

# ---------------------------------------------------------------- Locked recipe
T074_HYPERPARAMS: dict[str, Any] = {
    # Precision & seed
    "dtype": "bfloat16",
    "seed": 42,
    "agnes_concurrency": 0,
    # Pool split (from 1,389 pre-spine pool, sorted by source_id, seed=42)
    "pool_expected_count": 1389,
    "train_pool_size": 128,
    "smoke_pool_size": 24,
    "pool_sample_seed": 42,
    # GRPO & policy loss (explicitly vanilla, NOT dppo_tv)
    "adv_estimator": "grpo",
    "norm_adv_by_std_in_grpo": True,
    "policy_loss_mode": "vanilla",
    "clip_ratio": 0.2,
    "clip_ratio_low": 0.2,
    "clip_ratio_high": 0.2,
    "clip_ratio_c": 3.0,
    "loss_agg_mode": "token-mean",
    "entropy_coeff": 0.0,
    "use_kl_in_reward": False,
    "use_kl_loss": True,
    "kl_loss_coef": 0.001,
    "kl_loss_type": "low_var_kl",
    "rollout_is": None,
    # LoRA (read-only SFT merged base + fresh trainable language-only LoRA)
    "lora_rank": 32,
    "lora_alpha": 64,
    "lora_target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    "lora_exclude_modules": ".*(visual|mtp).*",
    "freeze_vision_tower": True,
    # Optimization
    "lr": 5e-6,
    "adam_betas": [0.9, 0.95],
    "adam_eps": 1e-15,
    "grad_clip": 1.0,
    "ppo_epochs": 1,
    "train_batch_size": 8,          # 8 problems / step
    "rollout_n": 4,                 # 4 lessons / problem -> 32 lessons / step
    "ppo_mini_batch_size": 4,       # 2 mini-batches / step -> clipping activates
    "ppo_micro_batch_size_per_gpu": 1,
    "use_dynamic_bsz": False,
    "param_offload": False,
    "optimizer_offload": True,
    "enable_gradient_checkpointing": True,
    # Context & multi-turn limits (NO 4B 662-token cap!)
    "max_prompt_length": 2048,
    "max_response_length": 16384,
    "max_model_len": 18432,         # 2048 + 16384
    "per_turn_max_tokens": 4192,    # total per-turn cap (thinking + visible)
    "min_teacher_turns_before_eoc": 3,
    "max_user_turns": 10,
    "max_assistant_turns": 11,
    "enable_thinking": True,
    "preserve_thinking": True,
    "tokenization_sanity_check_mode": "strict",
    # Rollout sampling (teacher)
    "rollout_temperature": 1.0,
    "rollout_top_p": 0.95,
    "rollout_do_sample": True,
    "calculate_log_probs": True,
    "rollout_load_format": "safetensors",
    "rollout_layered_summon": True,
    "rollout_free_cache_engine": True,
    "rollout_sleep_level": 1,
    # Student & judge sampling
    "student_temperature": 0.6,
    "student_classroom_max_tokens": 500,
    "student_posttest_max_tokens": 2048,
    "posttest_total_attempts": 16,
    "omit_teacher_turns": True,
    "judge_temperature": 0.6,
    "judge_votes": 3,
    "judge_max_tokens": 4096,
    "judge_timeout_s": 180.0,
    "tech_failure_stop_rate": 0.01,
    # Stages
    "stage1_smoke_steps": 2,
    "stage1_v2_gate_steps": 3,
    "stage2_short_steps": 16,
    "stage3_dev_n_per_problem": 2,
    "stage3_bootstrap_iters": 10000,
    "stage3_bootstrap_seed": 42,
    # Disabled legacy / graph features (all asserted 0 calls at runtime)
    "graph_module_enabled": False,
    "spine_enabled": False,
    "writeup_bonus_enabled": False,
    "length_reward_enabled": False,
    "online_progress_label_enabled": False,
    "lambda_len": 0.0,
    "beta_bin": 0.0,
    "w_g": 0.0,
    # Space & memory-disk control (kit v6, inbox #10)
    "checkpoint_save_contents": ["extra"],   # LoRA-only (no 27B full FSDP shards)
    "checkpoint_load_contents": ["extra"],
    "model_use_shm": False,                  # never copy 51 GiB weights to /dev/shm/verl-cache
    "ray_object_store_memory_bytes": 8 * 1024 ** 3,  # explicit 8 GiB cap (never 30% RAM default)
    "estimated_shm_peak_gib": 16.0,          # 8 Ray + 2 LoRA ckpt + 3 vLLM/NCCL + 2 sync + 1 misc
    "shm_safety_margin_gib": 20.0,           # inbox #10: peak + 20 GiB
    "min_shm_free_gib": 36.0,                # 16.0 + 20.0
    "min_data_free_gib": 5.0,                # inbox #10: ~20 MiB write -> 5 GiB quota floor
}

# 8-GPU layout for 27B LoRA GRPO on RTX PRO 5000 (8 x 72 GiB)
# Uses v2 request batching (judge_batch_n, student_batch_n) while giving 27B
# Tutor dedicated 4 GPUs (0-3) to prevent 16k-context colocation OOM.
LAYOUT_27B_DEDICATED = {
    "mode": "8gpu_27b_lora_tp4_dedicated_student_v2batch",
    "speedup": "v2_batch_no_coloc",
    "tutor_gpus": [0, 1, 2, 3],
    "tutor_tp": 4,
    "tutor_rollout_gpu_mem_util": 0.70,
    "judge_gpus": [[4, 5]],
    "judge_replicas": 1,
    "judge_tp": 2,
    "judge_gpu_mem_util": 0.90,
    "student_gpus": [6, 7],
    "student_replicas": 2,
    "student_tp": 1,
    "student_gpu_mem_util": 0.80,
    "student_sleep_mode": False,
    "judge_batch_n": True,
    "student_batch_n": True,
    "student_concurrency": 32,
    "judge_concurrency": 16,
    "grader_max_concurrency": 32,
}

# Explicit diff table vs legacy 4B / Eduardo / T-061 entrypoints
LEGACY_DIFFS: tuple[dict[str, str], ...] = (
    {
        "item": "actor_rollout_ref.actor.policy_loss.loss_mode",
        "legacy": "dppo_tv (eduardo_base.yaml & pro5000_config.py)",
        "t074": "vanilla (standard clipped PPO/GRPO)",
        "reason": "T-074 card requires vanilla clipped policy loss, never dppo_tv",
    },
    {
        "item": "clip_ratio / clip_ratio_low / clip_ratio_high / clip_ratio_c",
        "legacy": "0.10 / 0.10 / 10.0 (Eduardo dppo_tv)",
        "t074": "0.20 / 0.20 / 0.20 / 3.0",
        "reason": "Standard PPO/GRPO clipping range for vanilla policy loss",
    },
    {
        "item": "use_kl_loss / kl_loss_coef",
        "legacy": "false / 0.0",
        "t074": "true / 0.001 (low_var_kl via LoRA disable_adapter, 0 extra ref VRAM)",
        "reason": "Mild KL anchor to preserve CS-BSP-27B-SFT prior during 16-step short RL",
    },
    {
        "item": "model & LoRA",
        "legacy": "4B full-parameter (lora_rank=0)",
        "t074": "CS-BSP-27B-SFT read-only merged + LoRA r=32, alpha=64 (language-only, exclude visual/mtp)",
        "reason": "27B online RL fits 4x72GiB with LoRA + layered_summon + load_format=safetensors",
    },
    {
        "item": "optim.lr",
        "legacy": "1e-6 (4B full-param)",
        "t074": "5e-6 (27B LoRA)",
        "reason": "LoRA requires higher LR than full-parameter SFT/RL; verified in Stage 1 smoke",
    },
    {
        "item": "train_batch_size / rollout.n / ppo_mini_batch_size",
        "legacy": "16 / 16 / 8 (256 lessons/step)",
        "t074": "8 / 4 / 4 (32 lessons/step, 2 mini-batches/step)",
        "reason": "T-074 card fixes 8 problems x 4 lessons/step; mini-batch 4 activates clipping",
    },
    {
        "item": "per_turn_max_tokens / max_response_length / max_model_len",
        "legacy": "150+512=662 / 8192 / 10240 (4B cap)",
        "t074": "4192 / 16384 / 18432 (matches T-053 27B eval)",
        "reason": "T-074 card forbids copying 4B 662-token cap",
    },
    {
        "item": "apply_chat_template_kwargs.preserve_thinking",
        "legacy": "unset (default False)",
        "t074": "True (keep historical <think>)",
        "reason": "Matches CS-BSP-27B-SFT keep-think rendering and ToolAgentLoop incremental prefix",
    },
    {
        "item": "reward & disabled modules",
        "legacy": "A-2 weighted_norm + lambda_len + T-061 spine/graph/online_labels",
        "t074": "whole-lesson equal-weight posttest accuracy, gate->0, all graph/spine/len/label=0",
        "reason": "Pure whole-lesson homework GRPO control against SFT",
    },
    {
        "item": "GPU layout & speedup v2",
        "legacy": "4B TP=1 + colocated sleep Student on GPU 0-1 + 2 Qwen4 Judges on GPU 4-7",
        "t074": "27B TP=4 on GPU 0-3 + 1 Qwen4 Judge (GPU 4-5) + 2 dedicated Students (GPU 6-7), v2 n-batching ON",
        "reason": "Avoids 16k-context 27B colocation OOM while retaining v2 n-batching for 32 lessons/step",
    },
)


# transformers 5.x stores ``_no_split_modules`` as a set, but veRL's ``apply_fsdp2`` indexes it with [0],
# so the wrap classes must be explicit. Names are for Qwen3.6-27B (Qwen3_5ForConditionalGeneration).
TUTOR_ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
FSDP_WRAP_CLASSES = ("Qwen3_5DecoderLayer", "Qwen3_5VisionBlock")


def build_t074_overrides(
    *,
    work_dir: Path,
    ckpt_dir: Path,
    raytmp: Path,
    train_parquet: Path,
    val_parquet: Path,
    interaction_config: Path,
    agent_loop_config: Path,
    conv_dir: Path,
    total_steps: int,
    save_freq: int = 1000,
    test_freq: int = -1,  # veRL validates on the last step whenever test_freq > 0
    val_before_train: bool = False,
    model_path: Path = SFT_MERGED_DIR,
    layout: Mapping[str, Any] = LAYOUT_27B_DEDICATED,
    hp: Mapping[str, Any] = T074_HYPERPARAMS,
) -> list[str]:
    """Build complete, explicit Hydra CLI overrides for T-074 verl main_ppo."""
    if hp["policy_loss_mode"] != "vanilla":
        raise ValueError(f"T-074 requires policy_loss_mode='vanilla', got {hp['policy_loss_mode']!r}")
    if int(hp["per_turn_max_tokens"]) <= 662:
        raise ValueError(f"Forbidden 4B-style per_turn_max_tokens={hp['per_turn_max_tokens']}")
    if any(
        bool(hp[k])
        for k in (
            "graph_module_enabled",
            "spine_enabled",
            "writeup_bonus_enabled",
            "length_reward_enabled",
            "online_progress_label_enabled",
        )
    ):
        raise ValueError("Graph/spine/writeup/length/online-label features must all be disabled in T-074")

    tutor_gpus = len(layout["tutor_gpus"])
    target_mods = "[" + ",".join(hp["lora_target_modules"]) + "]"
    betas = "[" + ",".join(str(x) for x in hp["adam_betas"]) + "]"

    return [
        # Cluster / GPU
        "trainer.nnodes=1",
        f"trainer.n_gpus_per_node={tutor_gpus}",
        f"actor_rollout_ref.actor.fsdp_config.fsdp_size={tutor_gpus}",
        f"trainer.seed={int(hp['seed'])}",
        f"trainer.total_training_steps={int(total_steps)}",
        f"trainer.save_freq={int(save_freq)}",
        f"trainer.test_freq={int(test_freq)}",
        f"trainer.val_before_train={str(bool(val_before_train)).lower()}",
        "trainer.max_actor_ckpt_to_keep=2",
        "trainer.del_local_ckpt_after_load=false",
        f"trainer.default_local_dir={ckpt_dir}",
        "trainer.logger=[console]",
        "trainer.critic_warmup=0",
        # Data & context (NO 662 cap!)
        f"max_model_len={int(hp['max_model_len'])}",
        f"data.train_files={train_parquet}",
        f"data.val_files={val_parquet}",
        f"data.train_batch_size={int(hp['train_batch_size'])}",
        f"data.max_prompt_length={int(hp['max_prompt_length'])}",
        f"data.max_response_length={int(hp['max_response_length'])}",
        "data.shuffle=false",  # deterministic order from seed-42 manifest
        "data.filter_overlong_prompts=true",
        "data.trust_remote_code=true",
        "data.return_raw_chat=true",
        f"data.apply_chat_template_kwargs.enable_thinking={str(bool(hp['enable_thinking'])).lower()}",
        f"++data.apply_chat_template_kwargs.preserve_thinking={str(bool(hp['preserve_thinking'])).lower()}",
        # Model & LoRA (read-only SFT merged + language-only LoRA)
        f"actor_rollout_ref.model.path={model_path}",
        f"actor_rollout_ref.model.use_shm={str(bool(hp['model_use_shm'])).lower()}",
        "actor_rollout_ref.model.trust_remote_code=true",
        f"actor_rollout_ref.model.enable_gradient_checkpointing={str(bool(hp['enable_gradient_checkpointing'])).lower()}",
        f"actor_rollout_ref.model.lora_rank={int(hp['lora_rank'])}",
        f"actor_rollout_ref.model.lora_alpha={int(hp['lora_alpha'])}",
        f"actor_rollout_ref.model.target_modules={target_mods}",
        f"actor_rollout_ref.model.exclude_modules='{hp['lora_exclude_modules']}'",
        f"actor_rollout_ref.actor.freeze_vision_tower={str(bool(hp['freeze_vision_tower'])).lower()}",
        # Algorithm: GRPO with group std norm, no reward KL
        f"algorithm.adv_estimator={hp['adv_estimator']}",
        f"algorithm.norm_adv_by_std_in_grpo={str(bool(hp['norm_adv_by_std_in_grpo'])).lower()}",
        f"algorithm.use_kl_in_reward={str(bool(hp['use_kl_in_reward'])).lower()}",
        "algorithm.rollout_correction.rollout_is=null",
        # Actor: vanilla clipped policy loss (NOT dppo_tv!)
        "actor_rollout_ref.actor.strategy=fsdp2",
        f"actor_rollout_ref.actor.policy_loss.loss_mode={hp['policy_loss_mode']}",
        f"actor_rollout_ref.actor.clip_ratio={float(hp['clip_ratio'])}",
        f"actor_rollout_ref.actor.clip_ratio_low={float(hp['clip_ratio_low'])}",
        f"actor_rollout_ref.actor.clip_ratio_high={float(hp['clip_ratio_high'])}",
        f"actor_rollout_ref.actor.clip_ratio_c={float(hp['clip_ratio_c'])}",
        f"actor_rollout_ref.actor.loss_agg_mode={hp['loss_agg_mode']}",
        f"actor_rollout_ref.actor.entropy_coeff={float(hp['entropy_coeff'])}",
        f"actor_rollout_ref.actor.use_kl_loss={str(bool(hp['use_kl_loss'])).lower()}",
        f"actor_rollout_ref.actor.kl_loss_coef={float(hp['kl_loss_coef'])}",
        f"actor_rollout_ref.actor.kl_loss_type={hp['kl_loss_type']}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={int(hp['ppo_mini_batch_size'])}",
        f"actor_rollout_ref.actor.ppo_epochs={int(hp['ppo_epochs'])}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={int(hp['ppo_micro_batch_size_per_gpu'])}",
        f"actor_rollout_ref.actor.use_dynamic_bsz={str(bool(hp['use_dynamic_bsz'])).lower()}",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={int(hp['max_model_len'])}",
        f"actor_rollout_ref.actor.grad_clip={float(hp['grad_clip'])}",
        f"actor_rollout_ref.actor.optim.lr={hp['lr']}",
        f"actor_rollout_ref.actor.optim.betas={betas}",
        f"actor_rollout_ref.actor.optim.override_optimizer_config.eps={hp['adam_eps']}",
        # veRL defaults the actor to fp32 (~25.5 GiB/GPU), which leaves too little free memory for vLLM.
        # bf16 applies to the frozen base; PEFT keeps the trainable LoRA weights in fp32 (as in T-053).
        f"actor_rollout_ref.actor.fsdp_config.model_dtype={hp['dtype']}",
        "++actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap="
        f"[{','.join(FSDP_WRAP_CLASSES)}]",
        f"actor_rollout_ref.actor.fsdp_config.param_offload={str(bool(hp['param_offload'])).lower()}",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={str(bool(hp['optimizer_offload'])).lower()}",
        f"actor_rollout_ref.actor.checkpoint.save_contents=[{','.join(hp['checkpoint_save_contents'])}]",
        f"actor_rollout_ref.actor.checkpoint.load_contents=[{','.join(hp['checkpoint_load_contents'])}]",
        # Rollout: vLLM async + LoRA sync via safetensors & layered_summon
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.mode=async",
        f"actor_rollout_ref.rollout.dtype={hp['dtype']}",
        f"actor_rollout_ref.rollout.n={int(hp['rollout_n'])}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={int(layout['tutor_tp'])}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={float(layout['tutor_rollout_gpu_mem_util'])}",
        f"actor_rollout_ref.rollout.load_format={hp['rollout_load_format']}",
        f"actor_rollout_ref.rollout.layered_summon={str(bool(hp['rollout_layered_summon'])).lower()}",
        f"actor_rollout_ref.rollout.free_cache_engine={str(bool(hp['rollout_free_cache_engine'])).lower()}",
        f"actor_rollout_ref.rollout.temperature={float(hp['rollout_temperature'])}",
        f"actor_rollout_ref.rollout.top_p={float(hp['rollout_top_p'])}",
        f"actor_rollout_ref.rollout.calculate_log_probs={str(bool(hp['calculate_log_probs'])).lower()}",
        f"actor_rollout_ref.rollout.prompt_length={int(hp['max_prompt_length'])}",
        f"actor_rollout_ref.rollout.response_length={int(hp['max_response_length'])}",
        f"actor_rollout_ref.rollout.max_model_len={int(hp['max_model_len'])}",
        f"actor_rollout_ref.rollout.max_num_batched_tokens={int(hp['max_model_len'])}",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.agent.num_workers=2",
        "actor_rollout_ref.rollout.agent.default_agent_loop=t074_agent",
        f"actor_rollout_ref.rollout.agent.agent_loop_config_path={agent_loop_config}",
        "actor_rollout_ref.rollout.multi_turn.enable=true",
        "actor_rollout_ref.rollout.multi_turn.format=hermes",
        f"actor_rollout_ref.rollout.multi_turn.max_user_turns={int(hp['max_user_turns'])}",
        f"actor_rollout_ref.rollout.multi_turn.max_assistant_turns={int(hp['max_assistant_turns'])}",
        f"actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode={hp['tokenization_sanity_check_mode']}",
        f"actor_rollout_ref.rollout.multi_turn.interaction_config_path={interaction_config}",
        # Reward: T-074 whole-lesson homework reward (all graph/spine/len/label OFF)
        "reward.num_workers=2",
        "reward_model.enable=false",
        "reward_model.num_workers=null",
        "custom_reward_function.path=pkg://training.t074_grpo27b.reward_t074",
        "custom_reward_function.name=t074_reward_func",
        f"vars.student_model_name={STUDENT_SERVED_NAME}",
        f"vars.judge_model_name={QWEN4_SERVED_NAME}",
        f"custom_reward_function.reward_kwargs.num_student_attempts={int(hp['posttest_total_attempts'])}",
        f"custom_reward_function.reward_kwargs.student_concurrency={int(layout['student_concurrency'])}",
        f"custom_reward_function.reward_kwargs.judge_concurrency={int(layout['judge_concurrency'])}",
        f"++custom_reward_function.reward_kwargs.grader_max_concurrency={int(layout['grader_max_concurrency'])}",
        f"++custom_reward_function.reward_kwargs.per_turn_max_tokens={int(hp['per_turn_max_tokens'])}",
        f"custom_reward_function.reward_kwargs.max_tokens_per_turn={int(hp['per_turn_max_tokens'])}",
        "custom_reward_function.reward_kwargs.max_thinking_tokens_per_turn=0",
        "custom_reward_function.reward_kwargs.omit_teacher_turns=true",
        "custom_reward_function.reward_kwargs.eval_judge_model=''",
        f"++custom_reward_function.reward_kwargs.judge_batch_n={str(bool(layout['judge_batch_n'])).lower()}",
        f"++custom_reward_function.reward_kwargs.student_batch_n={str(bool(layout['student_batch_n'])).lower()}",
        f"++custom_reward_function.reward_kwargs.judge_timeout_s={float(hp['judge_timeout_s'])}",
        "++custom_reward_function.reward_kwargs.graph_module_enabled=false",
        "++custom_reward_function.reward_kwargs.spine_enabled=false",
        "++custom_reward_function.reward_kwargs.writeup_bonus_enabled=false",
        "++custom_reward_function.reward_kwargs.length_reward_enabled=false",
        "++custom_reward_function.reward_kwargs.online_progress_label_enabled=false",
        # Ray & transcript persistence (worker rule 20)
        "++ray_kwargs.ray_init.address=local",
        f"++ray_kwargs.ray_init._temp_dir={raytmp}",
        f"++ray_kwargs.ray_init.object_store_memory={int(hp['ray_object_store_memory_bytes'])}",
        f"++ray_kwargs.ray_init.runtime_env.env_vars.EDUARDO_CONV_DIR={conv_dir}",
        f"++ray_kwargs.ray_init.runtime_env.env_vars.T074_WORK_DIR={work_dir}",
        *(
            [f"++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH={os.environ['PYTHONPATH']}"]
            if os.environ.get("PYTHONPATH")
            else []
        ),
    ]


def verify_resolved_config(cfg: Any, *, check_verl_registry: bool = False) -> dict[str, Any]:
    """Verify final resolved Hydra/OmegaConf config against every T-074 invariant.

    Raises ValueError on any violation (e.g. accidental retention of ``dppo_tv``
    or 4B 662-token cap).
    """
    def _get(obj: Any, dotted: str, default: Any = None) -> Any:
        cur = obj
        for part in dotted.split("."):
            if cur is None:
                return default
            if isinstance(cur, Mapping):
                cur = cur.get(part, default)
            else:
                cur = getattr(cur, part, default)
        return cur

    loss_mode = _get(cfg, "actor_rollout_ref.actor.policy_loss.loss_mode")
    if loss_mode != "vanilla":
        raise ValueError(f"Resolved policy_loss.loss_mode must be 'vanilla', got {loss_mode!r}")

    adv_est = _get(cfg, "algorithm.adv_estimator")
    if adv_est != "grpo":
        raise ValueError(f"Resolved algorithm.adv_estimator must be 'grpo', got {adv_est!r}")

    norm_std = _get(cfg, "algorithm.norm_adv_by_std_in_grpo")
    if norm_std is not True:
        raise ValueError(f"Resolved algorithm.norm_adv_by_std_in_grpo must be True, got {norm_std!r}")

    max_resp = int(_get(cfg, "data.max_response_length", 0) or 0)
    if max_resp != 16384:
        raise ValueError(f"Resolved data.max_response_length must be 16384, got {max_resp}")

    per_turn = int(_get(cfg, "custom_reward_function.reward_kwargs.per_turn_max_tokens", 0) or 0)
    if per_turn != 4192:
        raise ValueError(f"Resolved per_turn_max_tokens must be 4192 (never 662), got {per_turn}")

    lora_rank = int(_get(cfg, "actor_rollout_ref.model.lora_rank", 0) or 0)
    if lora_rank <= 0:
        raise ValueError(f"Resolved lora_rank must be > 0 for 27B LoRA GRPO, got {lora_rank}")

    preserve_think = _get(cfg, "data.apply_chat_template_kwargs.preserve_thinking")
    if preserve_think is not True:
        raise ValueError(f"Resolved preserve_thinking must be True, got {preserve_think!r}")

    omit_teacher = _get(cfg, "custom_reward_function.reward_kwargs.omit_teacher_turns")
    if omit_teacher is not True:
        raise ValueError(f"Resolved omit_teacher_turns must be True, got {omit_teacher!r}")

    for flag in (
        "graph_module_enabled",
        "spine_enabled",
        "writeup_bonus_enabled",
        "length_reward_enabled",
        "online_progress_label_enabled",
    ):
        val = _get(cfg, f"custom_reward_function.reward_kwargs.{flag}")
        if val is not False:
            raise ValueError(f"Disabled feature {flag} must be False, got {val!r}")

    raw_save_contents = _get(cfg, "actor_rollout_ref.actor.checkpoint.save_contents")
    if isinstance(raw_save_contents, str):
        save_contents = [x.strip() for x in raw_save_contents.strip("[]").split(",") if x.strip()]
    elif raw_save_contents is None:
        save_contents = []
    else:
        save_contents = [str(x).strip() for x in raw_save_contents if str(x).strip()]
    forbidden_save = [x for x in ("model", "optimizer", "hf_model") if x in save_contents]
    if forbidden_save:
        raise ValueError(
            f"T-074 kit v6 forbids full-model/optimizer checkpoint saving ({forbidden_save}); "
            f"got save_contents={save_contents!r}"
        )

    model_use_shm = _get(cfg, "actor_rollout_ref.model.use_shm", False)
    if model_use_shm is True or str(model_use_shm).lower() == "true":
        raise ValueError(f"Resolved actor_rollout_ref.model.use_shm must be False, got {model_use_shm!r}")

    model_dtype = str(_get(cfg, "actor_rollout_ref.actor.fsdp_config.model_dtype"))
    if model_dtype not in ("bfloat16", "bf16"):
        raise ValueError(f"Resolved actor fsdp_config.model_dtype must be bf16, got {model_dtype!r}")
    wrap = _get(cfg, "actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap")
    if wrap is None or isinstance(wrap, str) or tuple(str(x) for x in wrap) != FSDP_WRAP_CLASSES:
        raise ValueError(f"Resolved fsdp_config.wrap_policy must list {FSDP_WRAP_CLASSES}, got {wrap!r}")
    test_freq = int(_get(cfg, "trainer.test_freq"))
    if test_freq > 0:
        raise ValueError(f"Resolved trainer.test_freq must be <= 0 (no Dev-100 validation), got {test_freq}")

    raw_obj_store = _get(cfg, "ray_kwargs.ray_init.object_store_memory")
    if raw_obj_store is None:
        raise ValueError("Resolved ray_kwargs.ray_init.object_store_memory must be explicitly set (not None)")
    obj_store_bytes = int(raw_obj_store)
    max_obj_store = int(T074_HYPERPARAMS["ray_object_store_memory_bytes"])
    if obj_store_bytes <= 0 or obj_store_bytes > max_obj_store:
        raise ValueError(
            f"Resolved ray_kwargs.ray_init.object_store_memory={obj_store_bytes} "
            f"must be in (0, {max_obj_store}]"
        )

    resolved_fn_name = "not_checked"
    if check_verl_registry:
        from verl.trainer.ppo.core_algos import (
            compute_policy_loss_dppo_tv,
            compute_policy_loss_vanilla,
            get_policy_loss_fn,
        )
        fn = get_policy_loss_fn(loss_mode)
        if fn is compute_policy_loss_dppo_tv or fn is not compute_policy_loss_vanilla:
            raise ValueError(f"get_policy_loss_fn({loss_mode!r}) resolved to {fn!r}, expected compute_policy_loss_vanilla")
        resolved_fn_name = getattr(fn, "__name__", str(fn))

    return {
        "policy_loss_mode": loss_mode,
        "policy_loss_fn": resolved_fn_name,
        "adv_estimator": adv_est,
        "norm_adv_by_std_in_grpo": norm_std,
        "max_response_length": max_resp,
        "per_turn_max_tokens": per_turn,
        "lora_rank": lora_rank,
        "preserve_thinking": preserve_think,
        "omit_teacher_turns": omit_teacher,
        "checkpoint_save_contents": save_contents,
        "model_use_shm": False,
        "ray_object_store_memory_bytes": obj_store_bytes,
    }
