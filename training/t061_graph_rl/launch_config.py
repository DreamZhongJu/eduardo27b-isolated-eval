"""Stage 2 launch configuration: T-035 Stage 4 values written out, plus the T-061 additions.

``mode="off"`` returns exactly ``pro5000_config.build_overrides`` with the T-035 Stage 4 values and
nothing else, so the pre-port command line is reproduced string for string.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from training.a_group_pro5000 import pro5000_config as pcfg
from training.t061_graph_rl import hyperparams as hp

MODES = ("off", "arm_b", "arm_g")
VETO_MODE = "exclude"


def t061_overrides(
    *,
    mode: str,
    base: Path,
    work: Path,
    ckpt_dir: Path,
    raytmp: Path,
    student_name: str,
    interaction: Path,
    conv_dir: Path,
    plan: Mapping[str, Any],
    spine_jsonl: Path = hp.SPINE_JSONL,
    label_jsonl: Path = hp.LABEL_JSONL,
    data_dir: Optional[Path] = None,
    judge_served_name: str = "qwen4-35b-a3b",
    code_root: Optional[Path] = None,
    total_steps: Optional[int] = None,
    save_freq: Optional[int] = None,
    test_freq: Optional[int] = None,
    keep_ckpts: Optional[int] = None,
    val_before_train: Optional[bool] = None,
) -> list[str]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    overrides = pcfg.build_overrides(
        base=base,
        work=work,
        ckpt_dir=ckpt_dir,
        raytmp=raytmp,
        student_name=student_name,
        interaction=interaction,
        total_steps=int(hp.T061["total_steps"] if total_steps is None else total_steps),
        save_freq=int(hp.T061["save_freq"] if save_freq is None else save_freq),
        test_freq=int(hp.T061["test_freq"] if test_freq is None else test_freq),
        tutor_gpus=4,
        optimizer_offload=hp.T035_STAGE4["optimizer_offload"],
        student_concurrency=hp.T035_STAGE4["student_concurrency"],
        judge_concurrency=hp.T035_STAGE4["judge_concurrency"],
        max_actor_ckpt_to_keep=int(hp.T061["keep_ckpts"] if keep_ckpts is None else keep_ckpts),
        reward_mode=hp.T035_STAGE4["reward_mode"],
        data_dir=Path(hp.DATA_DIR if data_dir is None else data_dir),
        theta_scale=hp.T035_STAGE4["theta_scale"],
        ladder_num_climbs=hp.T035_STAGE4["ladder_num_climbs"],
        grader_max_concurrency=hp.T035_STAGE4["grader_max_concurrency"],
        lambda_leak=hp.T035_STAGE4["lambda_leak"],
        lambda_len=hp.T035_STAGE4["lambda_len"],
        simple_total_attempts=hp.T035_STAGE4["simple_total_attempts"],
        wnorm_w_bar=hp.T035_STAGE4["wnorm_w_bar"],
        norm_adv_by_std_in_grpo=hp.T035_STAGE4["norm_adv_by_std_in_grpo"],
        tutor_rollout_gpu_mem_util=plan["tutor_rollout_gpu_mem_util"],
        num_judge_replicas=int(plan["judge_replicas"]),
        num_student_replicas=len(plan["student_gpus"]),
        judge_batch_n=bool(plan["judge_batch_n"]),
        student_batch_n=bool(plan["student_batch_n"]),
        eduardo_conv_dir=str(conv_dir),
        code_root=code_root,
    )
    if mode == "off":
        return overrides
    val0 = bool(hp.T061["val_before_train"] if val_before_train is None else val_before_train)
    return overrides + [
        f"trainer.val_before_train={str(val0).lower()}",   # step-0 point of the Dev-100 curve
        "custom_reward_function.path=pkg://training.t061_graph_rl.reward_t061",
        "custom_reward_function.name=t061_reward_func",
        f"vars.judge_model_name={judge_served_name}",
        f"+custom_reward_function.reward_kwargs.t061_mode={mode}",
        f"+custom_reward_function.reward_kwargs.t061_beta_bin={hp.T061['beta_bin']}",
        f"+custom_reward_function.reward_kwargs.t061_w_g={hp.T061['w_g'] if mode == 'arm_g' else 0.0}",
        f"+custom_reward_function.reward_kwargs.t061_spine_jsonl={spine_jsonl}",
        f"+custom_reward_function.reward_kwargs.t061_label_jsonl={label_jsonl}",
        f"+custom_reward_function.reward_kwargs.t061_veto_mode={VETO_MODE}",
        "+custom_reward_function.reward_kwargs.t061_label_concurrency=4",
    ]
