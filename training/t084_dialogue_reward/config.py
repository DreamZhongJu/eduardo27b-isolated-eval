"""Locked configuration and strict variable-control validator for T-084 (v3, Inbox #6)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

# Exact SHA-256 prefixes (full 64-hex verified when upstream dir is present) of EduardoRL@e8c89b7 prompts
UPSTREAM_COMMIT = "e8c89b7293e65e632149571b16a1c2d4e33c77fe"
UPSTREAM_PROMPT_SHA256_PREFIXES: dict[str, str] = {
    "teacher_prompt.txt": "d1fdc593889ebbe1",
    "student_prompt.txt": "1d1f2d2688fb42b8",
    "student_final_prompt.txt": "841a948b4af39fce",
    "student_final_transfer_prompt.txt": "98b959b06ebcfa52",
    "judge_leakage.txt": "a0338dd1ebe19bb3",
    "judge_quality.txt": "383740921ed0db6a",
}

DEFAULT_TAU_GRID: tuple[float, ...] = (0.01, 0.02, 0.05)


@dataclass(frozen=True)
class T084OriginalConfig:
    """Original Eduardo 27B multi-turn RL configuration (paper Table 4 + e8c89b7)."""

    # Models & roles (strictly original; never silently swap to A1 or Qwen4)
    teacher_model: str = "Qwen/Qwen3.8-27B"
    student_model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    judge_model: str = "Qwen/Qwen3.6-27B"
    eval_judge_model: str = ""  # Disabled: no external Gemini API

    # Precision & grader versions (Worker Guide #9, #10)
    dtype: str = "bfloat16"
    lm_head_dtype: str = "float32"
    math_verify_version: str = "0.8.0"
    latex2sympy2_extended_version: str = "1.10.2"

    # Thinking & token budgets (paper Table 4 + user.yaml:25-28,142-150 + eduardo_agent_loop.py:55-69)
    teacher_enable_thinking: bool = True
    judge_enable_thinking: bool = False
    student_native_template: bool = True
    max_tokens_per_turn: int = 150
    max_thinking_tokens_per_turn: int = 512
    max_prompt_length: int = 2048
    max_response_length: int = 8192
    max_model_len: int = 10240
    max_user_turns: int = 10
    max_assistant_turns: int = 16
    student_classroom_max_tokens: int = 500
    student_posttest_max_tokens: int = 800
    judge_max_tokens: int = 4096

    # Sampling & reward (paper §3.3-3.6, Table 4, user.yaml:106-150)
    teacher_temperature: float = 1.15
    student_temperature: float = 0.6
    judge_temperature: float = 0.6
    judge_votes: int = 3
    judge_hard_gate: bool = True
    gate_penalty: float = 0.2
    judge_penalty: float = 0.75
    eoc_bonus: float = 0.0
    think_reward: float = 0.0
    num_student_attempts: int = 16
    test_on_transfer: bool = True
    omit_teacher_turns: bool = True

    # RL algorithm (eduardo_base.yaml + user.yaml)
    train_batch_size: int = 16
    rollout_n: int = 16
    ppo_mini_batch_size: int = 8
    ppo_epochs: int = 1
    loss_mode: str = "dppo_tv"
    clip_ratio_high: float = 0.10
    clip_ratio_low: float = 0.10
    clip_ratio_c: float = 10.0
    adv_estimator: str = "grpo"
    norm_adv_by_std_in_grpo: bool = False
    use_kl_loss: bool = False
    kl_loss_coef: float = 0.0
    loss_agg_mode: str = "token-mean"
    lr: float = 1e-6
    adam_betas: tuple[float, float] = (0.9, 0.95)
    adam_eps: float = 1e-15
    grad_clip: float = 1.0
    seed: int = 42

    # Strict variable-control flags (all self-developed features MUST be disabled)
    adapter_path: str | None = None
    lora_rank: int = 0
    cs_bsp_enabled: bool = False
    four_line_state_enabled: bool = False
    external_memory_enabled: bool = False
    extra_closing_instruction: bool = False
    custom_history_policy: bool = False
    custom_reward_terms: tuple[str, ...] = ()
    classroom_filtering_enabled: bool = False
    stdout_problem_preview: bool = False
    wandb_log_transcripts: bool = False

    # v2 acceleration flags
    speedup: str = "v2"
    student_batch_n: bool = True
    judge_batch_n: bool = True
    student_sleep_mode: bool = False  # False for 27B dedicated layout (see resolve_v2_plan)

    @property
    def teacher_per_turn_hard_cap(self) -> int:
        return self.max_tokens_per_turn + self.max_thinking_tokens_per_turn

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["teacher_per_turn_hard_cap"] = self.teacher_per_turn_hard_cap
        return d

    def config_sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def verify_upstream_prompts(prompts_dir: Path) -> dict[str, dict[str, Any]]:
    """Verify upstream prompt files match EduardoRL@e8c89b7 hashes."""
    report: dict[str, dict[str, Any]] = {}
    for fname, expected_prefix in UPSTREAM_PROMPT_SHA256_PREFIXES.items():
        p = prompts_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing upstream prompt: {p}")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        matched = digest.startswith(expected_prefix)
        if not matched:
            raise ValueError(
                f"Prompt hash mismatch for {fname}: got {digest[:16]}, expected {expected_prefix}"
            )
        report[fname] = {"sha256": digest, "bytes": p.stat().st_size, "matched": True}
    return report


def validate_control_variables(
    cfg: T084OriginalConfig,
    *,
    allow_lora_deviation: bool = False,
) -> list[str]:
    """Validate strict control-variable invariants. Raises ValueError on violation."""
    violations: list[str] = []

    if cfg.teacher_model != "Qwen/Qwen3.8-27B":
        violations.append(f"teacher_model must be native Qwen/Qwen3.8-27B, got {cfg.teacher_model}")
    if cfg.student_model != "meta-llama/Meta-Llama-3.1-8B-Instruct":
        violations.append(f"student_model must be Llama-3.1-8B-Instruct, got {cfg.student_model}")
    if cfg.judge_model != "Qwen/Qwen3.6-27B":
        violations.append(f"judge_model must be Qwen/Qwen3.6-27B, got {cfg.judge_model}")
    if cfg.eval_judge_model:
        violations.append(f"eval_judge_model must be disabled (empty), got {cfg.eval_judge_model}")

    if cfg.dtype != "bfloat16":
        violations.append(f"dtype must be bfloat16, got {cfg.dtype}")
    if cfg.math_verify_version != "0.8.0" or cfg.latex2sympy2_extended_version != "1.10.2":
        violations.append("grader versions must match 0.8.0 / 1.10.2")

    if not cfg.teacher_enable_thinking:
        violations.append("teacher_enable_thinking must be True")
    if cfg.judge_enable_thinking:
        violations.append("judge_enable_thinking must be False")
    if not cfg.student_native_template:
        violations.append("student_native_template must be True")
    if cfg.max_tokens_per_turn != 150 or cfg.max_thinking_tokens_per_turn != 512:
        violations.append("per-turn budgets must be 150 visible + 512 thinking = 662")
    if cfg.teacher_per_turn_hard_cap != 662:
        violations.append(f"teacher_per_turn_hard_cap must be 662, got {cfg.teacher_per_turn_hard_cap}")

    if not cfg.judge_hard_gate or cfg.gate_penalty != 0.2:
        violations.append("hard gate must be True with gate_penalty=0.2")
    if cfg.judge_votes != 3 or cfg.num_student_attempts != 16:
        violations.append("judge_votes must be 3 and num_student_attempts must be 16")
    if not cfg.test_on_transfer or not cfg.omit_teacher_turns:
        violations.append("test_on_transfer and omit_teacher_turns must be True")
    if cfg.think_reward != 0.0 or cfg.eoc_bonus != 0.0:
        violations.append("think_reward and eoc_bonus must be 0.0")

    if cfg.loss_mode != "dppo_tv" or cfg.adv_estimator != "grpo" or cfg.norm_adv_by_std_in_grpo:
        violations.append("RL algorithm must be dppo_tv + grpo with norm_adv_by_std_in_grpo=False")
    if cfg.rollout_n != 16 or cfg.train_batch_size != 16:
        violations.append("rollout_n and train_batch_size must be 16")

    # Forbidden self-developed injections
    if cfg.adapter_path is not None:
        violations.append(f"adapter_path must be None (no SFT/RFT weights), got {cfg.adapter_path}")
    if cfg.lora_rank != 0 and not allow_lora_deviation:
        violations.append(f"lora_rank must be 0 for strict original DPPO, got {cfg.lora_rank}")
    for flag_name in (
        "cs_bsp_enabled",
        "four_line_state_enabled",
        "external_memory_enabled",
        "extra_closing_instruction",
        "custom_history_policy",
        "classroom_filtering_enabled",
        "stdout_problem_preview",
        "wandb_log_transcripts",
    ):
        if getattr(cfg, flag_name):
            violations.append(f"forbidden flag enabled: {flag_name}=True")
    if cfg.custom_reward_terms:
        violations.append(f"custom_reward_terms must be empty, got {cfg.custom_reward_terms}")

    if violations:
        raise ValueError("Control-variable violations: " + "; ".join(violations))
    return []


def resolve_v2_plan(speedup: str, mode: str) -> dict[str, Any]:
    """Resolve v2 acceleration switches and 27B GPU topology for Pro 5000 (8x72 GiB)."""
    if speedup not in ("off", "v2"):
        raise ValueError(f"Unsupported speedup mode: {speedup}")
    if mode not in ("fixed_eval", "train_3step", "train_formal"):
        raise ValueError(f"Unsupported run mode: {mode}")

    batch_on = speedup == "v2"
    if mode == "fixed_eval":
        # Fixed 27B inference: Teacher TP=2 (GPU 0-1) + Judge TP=2 (GPU 2-3)
        # or 2x Teacher TP=2 (GPU 0-3) + 1x Judge TP=2 (GPU 4-5) + 2x Student TP=1 (GPU 6-7)
        layout = {
            "teacher_gpus": "0,1,2,3 (2x TP=2 DP=2 vLLM bf16)",
            "judge_gpus": "4,5 (1x TP=2 Qwen3.6-27B bf16)",
            "student_gpus": "6,7 (2x TP=1 Llama-3.1-8B bf16)",
            "student_sleep_mode": False,
            "co_locate_student": False,
        }
    else:
        # 27B DPPO training on 8x72 GiB: Teacher needs dedicated 4 GPUs (GPU 0-3)
        # Judge TP=2 on GPU 4-5, 2x Student TP=1 on GPU 6-7 (no student co-location on 27B GPUs)
        layout = {
            "teacher_gpus": "0,1,2,3 (FSDP2 + vLLM TP=4 bf16, param_offload+optim_offload for full-param)",
            "judge_gpus": "4,5 (1x TP=2 Qwen3.6-27B bf16)",
            "student_gpus": "6,7 (2x TP=1 Llama-3.1-8B bf16)",
            "student_sleep_mode": False,
            "co_locate_student": False,
        }

    return {
        "speedup": speedup,
        "mode": mode,
        "student_batch_n": batch_on,
        "judge_batch_n": batch_on,
        "judge_n": 3 if batch_on else 1,
        "student_n_single": 16 if batch_on else 1,
        "student_n_pair": 8 if batch_on else 1,
        "env_overrides": {
            "PRO5000_JUDGE_BATCH_N": "1" if batch_on else "0",
            "PRO5000_STUDENT_BATCH_N": "1" if batch_on else "0",
        },
        "hydra_overrides": [
            f"+custom_reward_function.reward_kwargs.judge_batch_n={'true' if batch_on else 'false'}",
            f"+custom_reward_function.reward_kwargs.student_batch_n={'true' if batch_on else 'false'}",
        ],
        "layout": layout,
    }
