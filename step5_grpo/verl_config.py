"""Decoupled single-turn veRL 0.7.1 Hydra override builder for J-002 Step 5 (zero eduardo imports)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from t093_error_explanation.constants import T065_LORA_HYPERPARAMS, TEACHER_SLOTS_TRAIN
from t093_error_explanation.isolation import IsolationViolationError, assert_not_test_set_path

SHM_ROOT_PREFIX = "/dev/shm/zhujie_a_group"


def assert_step5_prereqs(
    *,
    step3_summary: Mapping[str, Any],
    step4_dev_summary: Mapping[str, Any],
    step4_adapter_dir: str,
    outcome_check: dict[str, Any] | None = None,
) -> None:
    """Hard gate: Step 5 GRPO MUST NOT run until Step 3 is positive AND Step 4 finished."""
    s_mode = str(step3_summary.get("mode") or "").strip().lower()
    s_st = str(step3_summary.get("status") or "").upper()
    if s_mode == "smoke" or s_st.startswith("SMOKE"):
        raise RuntimeError("STEP5_BLOCKED: smoke run cannot enter Step 5")
    if step3_summary.get("rc") is not None and step3_summary.get("rc") != 0:
        raise RuntimeError(f"STEP5_BLOCKED: step3 rc={step3_summary.get('rc')!r} != 0")
    if int(step3_summary.get("problems_ref_failed_4x", 0) or 0) > 0:
        raise RuntimeError("STEP5_BLOCKED: step3 problems_ref_failed_4x > 0")
    if step3_summary.get("comparison_complete") is not True or step3_summary.get("proceed_to_step4") is not True:
        raise RuntimeError("STEP5_BLOCKED: step3 not complete/passed")
    cd = step3_summary.get("cross_delta_pp")
    if cd is None or float(cd) <= 0.0:
        raise RuntimeError(f"STEP5_BLOCKED: step3 cross_delta_pp={cd!r} <= 0")
    if outcome_check is not None:
        if outcome_check.get("rc") != 0:
            raise RuntimeError(f"STEP5_BLOCKED: outcome_check rc={outcome_check.get('rc')!r} != 0")
        if int(outcome_check.get("problems_ref_failed_4x", 0) or 0) > 0:
            raise RuntimeError("STEP5_BLOCKED: outcome_check problems_ref_failed_4x > 0")
        if outcome_check.get("effect_valid") is not True or outcome_check.get("formal_admission_ok") is not True:
            raise RuntimeError("STEP5_BLOCKED: outcome_check did not confirm formal admission")
    if step4_dev_summary.get("comparison_complete") is not True:
        raise RuntimeError("STEP5_BLOCKED: step4 dev evaluation not complete")
    assert_not_test_set_path(step4_adapter_dir)
    if not str(step4_adapter_dir).startswith(SHM_ROOT_PREFIX + "/"):
        raise IsolationViolationError(f"step4_adapter_dir must reside under {SHM_ROOT_PREFIX}/")


def build_verl_single_turn_overrides(
    *,
    base_model: str,
    init_adapter_dir: str,
    train_data_path: str,
    val_data_path: str,
    shm_ckpt_dir: str,
    reward_fn_path: str,
    student_url: str,
    judge_url: str,
    n_gpus: int = 8,
    train_batch_size: int = 8,
    max_prompt_len: int = 8192,
    max_response_len: int = 2048,
) -> list[str]:
    """Generate pure single-turn veRL 0.7.1 overrides aligned with T-074 verified knobs."""
    if n_gpus < 1 or n_gpus > 8:
        raise ValueError(f"n_gpus must be in 1..8, got {n_gpus}")
    for p in (base_model, init_adapter_dir, train_data_path, val_data_path, shm_ckpt_dir, reward_fn_path):
        assert_not_test_set_path(p)
    if not str(shm_ckpt_dir).startswith(SHM_ROOT_PREFIX + "/"):
        raise IsolationViolationError(f"shm_ckpt_dir must be strictly inside {SHM_ROOT_PREFIX}/")
    hp = T065_LORA_HYPERPARAMS
    return [
        f"data.train_files={train_data_path}",
        f"data.val_files={val_data_path}",
        f"data.train_batch_size={int(train_batch_size)}",
        f"data.max_prompt_length={int(max_prompt_len)}",
        f"data.max_response_length={int(max_response_len)}",
        f"actor_rollout_ref.model.path={base_model}",
        f"actor_rollout_ref.model.lora_rank={hp['lora_r']}",
        f"actor_rollout_ref.model.lora_alpha={hp['lora_alpha']}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=true",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.n={TEACHER_SLOTS_TRAIN}",
        "actor_rollout_ref.rollout.temperature=1.0",
        "actor_rollout_ref.rollout.top_p=0.95",
        "actor_rollout_ref.rollout.multi_turn.enable=false",
        "algorithm.adv_estimator=grpo",
        "algorithm.norm_adv_by_std_in_grpo=false",
        "algorithm.use_kl_in_reward=false",
        f"trainer.n_gpus_per_node={int(n_gpus)}",
        "trainer.nnodes=1",
        f"trainer.default_local_dir={shm_ckpt_dir}",
        f"reward.custom_reward_function.path={reward_fn_path}",
        "reward.custom_reward_function.name=j002_adaptive_grpo_reward",
        f"reward.custom_reward_function.reward_kwargs.student_url={student_url}",
        f"reward.custom_reward_function.reward_kwargs.judge_url={judge_url}",
        "reward.custom_reward_function.reward_kwargs.enable_thinking=false",
        f"reward.custom_reward_function.reward_kwargs.init_adapter_dir={init_adapter_dir}",
    ]
