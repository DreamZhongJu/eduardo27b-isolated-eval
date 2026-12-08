"""Frozen recipe overrides and Hydra preflight checks for RTX PRO 5000."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

TEACHER_MODEL_DEFAULT = Path('/data/models/Qwen3.5-4B')
AUTHOR_COMMIT = 'e8c89b7293e65e632149571b16a1c2d4e33c77fe'
SPLIT_ROWS = {'train.parquet': 4712, 'val.parquet': 100}
VLLM_MAX_NUM_SEQS_27B = 256
VLLM_MAX_NUM_SEQS_8B = 256
REWARD_NUM_WORKERS = 2


def build_overrides(
    *,
    base: Path,
    work: Path,
    ckpt_dir: Path,
    raytmp: Path,
    student_name: str,
    interaction: Path,
    total_steps: int,
    save_freq: int,
    test_freq: int,
    tutor_gpus: int = 4,
    optimizer_offload: bool = True,
    student_concurrency: int = 32,
    judge_concurrency: int = 16,
    max_actor_ckpt_to_keep: int | None = None,
    resume_step: int | None = None,
    reward_mode: str = 'author',
    data_dir: Path | None = None,
    theta_scale: float = 0.25,
    ladder_num_climbs: int = 8,
    grader_max_concurrency: int = 32,
    lambda_leak: float = 0.05,
    lambda_len: float = 0.1,
    simple_total_attempts: int = 16,
    wnorm_w_bar: float = 4.192,
    norm_adv_by_std_in_grpo: bool = False,
    tutor_rollout_gpu_mem_util: float = 0.58,
    num_judge_replicas: int = 1,
    num_student_replicas: int = 2,
    judge_batch_n: bool = False,
    student_batch_n: bool = False,
    eduardo_conv_dir: str = '/dev/null',
    code_root: Path | None = None,
    max_tokens_per_turn: int | None = None,
    max_thinking_tokens_per_turn: int | None = None,
    max_response_length: int = 8192,
    max_model_len: int | None = None,
    use_kl_loss: bool = False,
    kl_loss_type: str = 'low_var_kl',
    kl_loss_coef: float = 0.0,
    ref_param_offload: bool = True,
    train_parquet_path: Path | None = None,
    judge_model_name: str = 'judge-local',
    qwen4_json_whitelist: bool = False,
) -> list[str]:
    if num_judge_replicas < 1:
        raise ValueError(f'num_judge_replicas must be >= 1, got {num_judge_replicas}')
    if num_student_replicas < 1:
        raise ValueError(f'num_student_replicas must be >= 1, got {num_student_replicas}')
    if not (0.0 < float(tutor_rollout_gpu_mem_util) <= 1.0):
        raise ValueError(f'tutor_rollout_gpu_mem_util must be in (0, 1], got {tutor_rollout_gpu_mem_util}')
    resolved_data_dir = data_dir if data_dir is not None else (base / 'data' / 'author_prepared')
    resolved_train_file = train_parquet_path if train_parquet_path is not None else (resolved_data_dir / 'train.parquet')
    overrides = [
        'trainer.nnodes=1',
        f'trainer.n_gpus_per_node={tutor_gpus}',
        f'actor_rollout_ref.actor.fsdp_config.fsdp_size={tutor_gpus}',
        'data.train_batch_size=16',
        'actor_rollout_ref.actor.ppo_mini_batch_size=8',
        'actor_rollout_ref.actor.ppo_epochs=1',
        'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1',
        'actor_rollout_ref.actor.use_dynamic_bsz=false',
        'actor_rollout_ref.actor.optim.lr=1e-6',
        'actor_rollout_ref.actor.policy_loss.loss_mode=dppo_tv',
        'actor_rollout_ref.actor.fsdp_config.param_offload=false',
        f'actor_rollout_ref.actor.fsdp_config.optimizer_offload={str(optimizer_offload).lower()}',
        'actor_rollout_ref.actor.checkpoint.save_contents=[model,extra]',
        'actor_rollout_ref.actor.checkpoint.load_contents=[model,extra]',
        'actor_rollout_ref.rollout.n=16',
        'actor_rollout_ref.rollout.tensor_model_parallel_size=1',
        f'actor_rollout_ref.rollout.gpu_memory_utilization={tutor_rollout_gpu_mem_util}',
        'actor_rollout_ref.rollout.free_cache_engine=true',
        'actor_rollout_ref.rollout.temperature=1.15',
        'actor_rollout_ref.rollout.calculate_log_probs=true',
        'actor_rollout_ref.rollout.agent.num_workers=2',
        f'reward.num_workers={REWARD_NUM_WORKERS}',
        'reward_model.num_workers=null',
        'custom_reward_function.reward_kwargs.num_student_attempts=16',
        f'custom_reward_function.reward_kwargs.judge_concurrency={judge_concurrency}',
        f'custom_reward_function.reward_kwargs.student_concurrency={student_concurrency}',
        f'actor_rollout_ref.rollout.multi_turn.interaction_config_path={interaction}',
        f'vars.student_model_name={student_name}',
        f'vars.judge_model_name={judge_model_name}',
        f'data.train_files={resolved_train_file}',
        f'data.val_files={resolved_data_dir}/val.parquet',
        f'trainer.total_training_steps={total_steps}',
        f'trainer.save_freq={save_freq}',
        f'trainer.test_freq={test_freq}',
        'trainer.val_before_train=false',
        f'trainer.max_actor_ckpt_to_keep={"null" if max_actor_ckpt_to_keep is None else max_actor_ckpt_to_keep}',
        'trainer.del_local_ckpt_after_load=false',
        f'trainer.default_local_dir={ckpt_dir}',
        'trainer.logger=[console]',
        "custom_reward_function.reward_kwargs.eval_judge_model=''",
        '+ray_kwargs.ray_init.address=local',
        f'+ray_kwargs.ray_init._temp_dir={raytmp}',
        '+ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=queue_metrics.install',
        f'+ray_kwargs.ray_init.runtime_env.env_vars.EDU_QUEUE_METRICS_DIR={work}/queue-metrics',
        f'+ray_kwargs.ray_init.runtime_env.env_vars.EDUARDO_CONV_DIR={eduardo_conv_dir}',
    ]
    if reward_mode != 'author':
        judge_n = 3 if judge_batch_n else 1
        max_27b_seqs = VLLM_MAX_NUM_SEQS_27B * num_judge_replicas
        total_27b_conc = REWARD_NUM_WORKERS * (judge_concurrency * judge_n + grader_max_concurrency)
        if total_27b_conc > max_27b_seqs:
            raise ValueError(
                f'27B 并发超限: {REWARD_NUM_WORKERS} * ({judge_concurrency} * {judge_n} + {grader_max_concurrency}) '
                f'= {total_27b_conc} > {max_27b_seqs}'
            )
        if student_batch_n:
            max_8b_seqs = VLLM_MAX_NUM_SEQS_8B * num_student_replicas
            total_8b_post_seqs = REWARD_NUM_WORKERS * student_concurrency * 8
            if total_8b_post_seqs > max_8b_seqs:
                raise ValueError(
                    f'8B 后测并发超限: {REWARD_NUM_WORKERS} * {student_concurrency} * 8 '
                    f'= {total_8b_post_seqs} > {max_8b_seqs}'
                )
        overrides.extend([
            'custom_reward_function.path=pkg://training.routeA_reward.reward_function',
            'custom_reward_function.name=route_a_reward_func',
            f'+custom_reward_function.reward_kwargs.mode={reward_mode}',
            f'+custom_reward_function.reward_kwargs.theta_scale={theta_scale}',
            f'+custom_reward_function.reward_kwargs.ladder_num_climbs={ladder_num_climbs}',
            f'+custom_reward_function.reward_kwargs.grader_max_concurrency={grader_max_concurrency}',
            f'+custom_reward_function.reward_kwargs.routeA_metrics_dir={work}/routeA-metrics',
            f'+ray_kwargs.ray_init.runtime_env.env_vars.ROUTEA_STEP_METRICS_DIR={work}/routeA-metrics',
        ])
        if reward_mode in ('simple', 'weighted_norm'):
            overrides.extend([
                f'+custom_reward_function.reward_kwargs.lambda_leak={lambda_leak}',
                f'+custom_reward_function.reward_kwargs.lambda_len={lambda_len}',
                f'+custom_reward_function.reward_kwargs.simple_total_attempts={simple_total_attempts}',
            ])
        if reward_mode == 'weighted_norm':
            overrides.append(f'+custom_reward_function.reward_kwargs.wnorm_w_bar={wnorm_w_bar}')
        if judge_batch_n:
            overrides.append('+custom_reward_function.reward_kwargs.judge_batch_n=true')
        if student_batch_n:
            overrides.append('+custom_reward_function.reward_kwargs.student_batch_n=true')
        if qwen4_json_whitelist:
            overrides.append('+custom_reward_function.reward_kwargs.qwen4_json_whitelist=true')
    if max_tokens_per_turn is not None:
        overrides.append(f'custom_reward_function.reward_kwargs.max_tokens_per_turn={int(max_tokens_per_turn)}')
    if max_thinking_tokens_per_turn is not None:
        overrides.append(
            f'custom_reward_function.reward_kwargs.max_thinking_tokens_per_turn={int(max_thinking_tokens_per_turn)}'
        )
    if int(max_response_length) != 8192 or max_model_len is not None:
        resolved_mml = int(max_model_len) if max_model_len is not None else (2048 + int(max_response_length))
        overrides.extend([
            'data.max_prompt_length=2048',
            f'data.max_response_length={int(max_response_length)}',
            f'max_model_len={resolved_mml}',
        ])
    if use_kl_loss:
        overrides.extend([
            'actor_rollout_ref.actor.use_kl_loss=true',
            f'actor_rollout_ref.actor.kl_loss_type={kl_loss_type}',
            f'actor_rollout_ref.actor.kl_loss_coef={float(kl_loss_coef)}',
            f'actor_rollout_ref.ref.fsdp_config.param_offload={str(ref_param_offload).lower()}',
        ])
    if norm_adv_by_std_in_grpo:
        overrides.append('algorithm.norm_adv_by_std_in_grpo=true')
    if code_root is not None:
        overrides.append(
            f'+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH={code_root}:{code_root}/training/a_group_pro5000:{base}/source/EduardoRL'
        )
    if resume_step is not None:
        overrides.extend([
            'trainer.resume_mode=resume_path',
            f'trainer.resume_from_path={ckpt_dir}/global_step_{resume_step}',
        ])
    else:
        overrides.append('trainer.resume_mode=disable')
    return overrides


def _expect(mapping, expected):
    for key, want in expected.items():
        got = mapping.get(key)
        if isinstance(want, float) and isinstance(got, str):
            try:
                got = float(got)
            except ValueError:
                pass
        if key not in mapping or got != want:
            raise ValueError(f'配置核对不符: {key}')


def pin_composed(
    config: dict,
    *,
    base: Path,
    work: Path,
    ckpt_dir: Path,
    student_name: str,
    interaction: Path,
    total_steps: int,
    save_freq: int,
    test_freq: int,
    tutor_gpus: int = 4,
    optimizer_offload: bool = True,
    student_concurrency: int = 32,
    judge_concurrency: int = 16,
    max_actor_ckpt_to_keep: int | None = None,
    resume_step: int | None = None,
    reward_mode: str = 'author',
    data_dir: Path | None = None,
    theta_scale: float = 0.25,
    ladder_num_climbs: int = 8,
    grader_max_concurrency: int = 32,
    lambda_leak: float = 0.05,
    lambda_len: float = 0.1,
    simple_total_attempts: int = 16,
    wnorm_w_bar: float = 4.192,
    norm_adv_by_std_in_grpo: bool = False,
    tutor_rollout_gpu_mem_util: float = 0.58,
    num_judge_replicas: int = 1,
    num_student_replicas: int = 2,
    judge_batch_n: bool = False,
    student_batch_n: bool = False,
    max_tokens_per_turn: int = 150,
    max_thinking_tokens_per_turn: int = 512,
    max_response_length: int = 8192,
    max_model_len: int | None = None,
    use_kl_loss: bool = False,
    kl_loss_type: str = 'low_var_kl',
    kl_loss_coef: float = 0.0,
    ref_param_offload: bool = True,
    train_parquet_path: Path | None = None,
    judge_model_name: str = 'judge-local',
    qwen4_json_whitelist: bool = False,
):
    trainer = config['trainer']
    ar = config['actor_rollout_ref']
    roll = ar['rollout']
    act = ar['actor']
    reward = config['custom_reward_function']['reward_kwargs']
    resolved_data_dir = data_dir if data_dir is not None else (base / 'data' / 'author_prepared')
    resolved_train_file = train_parquet_path if train_parquet_path is not None else (resolved_data_dir / 'train.parquet')
    expected_mml = int(max_model_len) if max_model_len is not None else (2048 + int(max_response_length))

    _expect(trainer, {
        'total_training_steps': total_steps,
        'save_freq': save_freq,
        'test_freq': test_freq,
        'val_before_train': False,
        'val_only': False,
        'logger': ['console'],
        'nnodes': 1,
        'n_gpus_per_node': tutor_gpus,
        'max_actor_ckpt_to_keep': max_actor_ckpt_to_keep,
        'del_local_ckpt_after_load': False,
        'default_local_dir': str(ckpt_dir),
        'resume_mode': 'disable' if resume_step is None else 'resume_path',
        'resume_from_path': None if resume_step is None else str(ckpt_dir / f'global_step_{resume_step}'),
    })
    _expect(config['data'], {
        'train_batch_size': 16,
        'train_files': str(resolved_train_file),
        'val_files': str(resolved_data_dir / 'val.parquet'),
        'shuffle': True,
        'max_prompt_length': 2048,
        'max_response_length': int(max_response_length),
    })
    _expect(act, {
        'ppo_mini_batch_size': 8,
        'ppo_epochs': 1,
        'ppo_micro_batch_size_per_gpu': 1,
        'use_dynamic_bsz': False,
        'loss_agg_mode': 'token-mean',
        'use_kl_loss': bool(use_kl_loss),
    })
    if use_kl_loss:
        _expect(act, {
            'kl_loss_type': kl_loss_type,
            'kl_loss_coef': float(kl_loss_coef),
        })
        _expect(ar['ref']['fsdp_config'], {'param_offload': bool(ref_param_offload)})
    _expect(act['optim'], {'lr': 1e-6})
    _expect(act['policy_loss'], {'loss_mode': 'dppo_tv'})
    _expect(act['fsdp_config'], {
        'fsdp_size': tutor_gpus,
        'param_offload': False,
        'optimizer_offload': optimizer_offload,
    })
    _expect(act['checkpoint'], {
        'save_contents': ['model', 'extra'],
        'load_contents': ['model', 'extra'],
    })
    _expect(roll, {
        'n': 16,
        'temperature': 1.15,
        'gpu_memory_utilization': float(tutor_rollout_gpu_mem_util),
        'free_cache_engine': True,
        'tensor_model_parallel_size': 1,
        'calculate_log_probs': True,
        'max_model_len': expected_mml,
    })
    _expect(roll['multi_turn'], {'enable': True, 'interaction_config_path': str(interaction)})
    _expect(roll['agent'], {'num_workers': 2})
    _expect(config['reward'], {'num_workers': REWARD_NUM_WORKERS})
    _expect(config['reward_model'], {'num_workers': None})
    _expect(reward, {
        'num_student_attempts': 16,
        'max_thinking_tokens_per_turn': int(max_thinking_tokens_per_turn),
        'max_tokens_per_turn': int(max_tokens_per_turn),
        'judge_votes': 3,
        'judge_hard_gate': True,
        'omit_teacher_turns': True,
        'test_on_transfer': True,
        'enable_thinking': True,
        'judge_concurrency': judge_concurrency,
        'student_concurrency': student_concurrency,
        'student_temperature': 0.6,
        'judge_temperature': 0.6,
        'eval_judge_model': '',
        'judge_model': judge_model_name,
        'student_model': student_name,
    })
    if num_judge_replicas < 1:
        raise ValueError(f'num_judge_replicas must be >= 1, got {num_judge_replicas}')
    if num_student_replicas < 1:
        raise ValueError(f'num_student_replicas must be >= 1, got {num_student_replicas}')
    if reward_mode != 'author':
        judge_n = 3 if judge_batch_n else 1
        max_27b_seqs = VLLM_MAX_NUM_SEQS_27B * num_judge_replicas
        total_27b_conc = REWARD_NUM_WORKERS * (judge_concurrency * judge_n + grader_max_concurrency)
        if total_27b_conc > max_27b_seqs:
            raise ValueError(
                f'27B 并发超限: {REWARD_NUM_WORKERS} * ({judge_concurrency} * {judge_n} + {grader_max_concurrency}) '
                f'= {total_27b_conc} > {max_27b_seqs}'
            )
        if student_batch_n:
            max_8b_seqs = VLLM_MAX_NUM_SEQS_8B * num_student_replicas
            total_8b_post_seqs = REWARD_NUM_WORKERS * student_concurrency * 8
            if total_8b_post_seqs > max_8b_seqs:
                raise ValueError(
                    f'8B 后测并发超限: {REWARD_NUM_WORKERS} * {student_concurrency} * 8 '
                    f'= {total_8b_post_seqs} > {max_8b_seqs}'
                )
        _expect(config['custom_reward_function'], {
            'path': 'pkg://training.routeA_reward.reward_function',
            'name': 'route_a_reward_func',
        })
        _expect(reward, {
            'mode': reward_mode,
            'theta_scale': theta_scale,
            'ladder_num_climbs': ladder_num_climbs,
            'grader_max_concurrency': grader_max_concurrency,
        })
        if reward_mode in ('simple', 'weighted_norm'):
            _expect(reward, {
                'lambda_leak': lambda_leak,
                'lambda_len': lambda_len,
                'simple_total_attempts': simple_total_attempts,
            })
        if reward_mode == 'weighted_norm':
            _expect(reward, {'wnorm_w_bar': wnorm_w_bar})
        if judge_batch_n or 'judge_batch_n' in reward:
            _expect(reward, {'judge_batch_n': judge_batch_n})
        if student_batch_n or 'student_batch_n' in reward:
            _expect(reward, {'student_batch_n': student_batch_n})
        if qwen4_json_whitelist or 'qwen4_json_whitelist' in reward:
            _expect(reward, {'qwen4_json_whitelist': qwen4_json_whitelist})
    if norm_adv_by_std_in_grpo or 'algorithm' in config:
        _expect(config['algorithm'], {'norm_adv_by_std_in_grpo': norm_adv_by_std_in_grpo})
    ray_env = config['ray_kwargs']['ray_init']['runtime_env']
    _expect(ray_env, {'worker_process_setup_hook': 'queue_metrics.install'})
    _expect(ray_env['env_vars'], {'EDU_QUEUE_METRICS_DIR': str(work / 'queue-metrics')})


def run_preflight(
    *,
    python_exe: Path,
    trainer_entry: Path,
    repo: Path,
    work: Path,
    tutor_model: Path,
    student_api_base: str,
    judge_api_base: str,
    overrides: list[str],
    check_env: dict[str, str],
    code_root: Path | None = None,
):
    cmd = [
        str(python_exe), '-B', str(trainer_entry), '--check-only',
        '--config-path', str(repo / 'eduardo' / 'configs'),
        '--config-name', 'eduardo_base',
        *overrides,
        f'hydra.run.dir={work}/hydra-preflight',
        'hydra.output_subdir=null',
    ]
    inferred_root = code_root
    if inferred_root is None:
        candidate = trainer_entry.resolve().parent.parent.parent
        if (candidate / 'training' / 'routeA_reward').is_dir():
            inferred_root = candidate
    py_parts = [str(trainer_entry.parent)]
    if inferred_root is not None:
        py_parts.append(str(inferred_root))
    py_parts.append(str(repo))
    env = dict(
        check_env,
        CUDA_VISIBLE_DEVICES='',
        CUDA_DEVICE_ORDER='PCI_BUS_ID',
        PYTHONPATH=':'.join(py_parts),
        WORK_DIR=str(work),
        EDUARDO_RECIPE_DIR=str(repo / 'eduardo'),
        MODEL_PATH=str(tutor_model),
        EXPERIMENT=check_env.get('EXPERIMENT', 'pro5000-stage2'),
        SERVING_API_KEY='preflight-placeholder',
        STUDENT_API_BASE=student_api_base,
        JUDGE_API_BASE=judge_api_base,
        WANDB_MODE='disabled',
        HF_HUB_OFFLINE='1',
        HF_DATASETS_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',
        RAY_USAGE_STATS_ENABLED='0',
    )
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    if proc.returncode or 'PRO5000_PRECHECK_OK' not in proc.stdout.splitlines():
        raise RuntimeError(f'Hydra 预检失败 rc={proc.returncode}: {proc.stderr[-600:]}')
