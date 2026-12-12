"""T-061 fixed settings: the T-035 Stage 4 values this card reproduces, plus its own parameters.

Every number the Stage 2 command line needs is written out here (worker rule 23); nothing is left
to an entry-script default. ``preflight_server_facts.py`` re-reads the T-035 Stage 4 run's
``run_meta.json`` on Pro 5000 and prints the same keys, so this copy can be checked against the
run that actually happened instead of being trusted.
"""
from __future__ import annotations

from pathlib import Path

# ------------------------------------------------------------------ Pro 5000 paths
# default_base() of a_group_pro5000/stage2_precheck.py on Pro 5000 (Path.home()/"bzhang"/...).
BASE = Path("/data/users/zhujie/bzhang/a_group_pro5000")
RUN_DIR = BASE / "runs" / "t061_graph_rl_v1"
DATA_DIR = BASE / "data" / "routeA2_t035"
TUTOR_MODEL = Path("/data/models/Qwen3.5-4B")
DEV500_IDS = BASE / "runs" / "t054_w2_inventory_v1" / "dev500_ids.jsonl"
T035_STAGE4_RUN = BASE / "runs" / "t035_stage4_formal_20261130_164515"

SPINE_JSONL = RUN_DIR / "spines" / "spines.jsonl"
LABEL_JSONL = RUN_DIR / "labels" / "labels.jsonl"
CONV_SUBDIR = "eduardo_conversations"
CKPT_DIR = RUN_DIR / "ckpt"

# A-2 enriched copies (identical rows and order to T-026; the weighted_norm reward needs p_pre
# on the variants). a_group_pro5000/routeA2_train/stage3_routea2_pilot.EXPECTED_PARQUET_SHA256.
EXPECTED_PARQUET_SHA256 = {
    "train.parquet": "8d201dbccbb9af356e4a4cd0c5ea220ca4a70051c87eec44288444a112c18ebd",
    "val.parquet": "5be59e11ea3fbf38d09c7e7c62412e0ba09ee8fd2c2e7ff2235adaa76ade7a0f",
}
# The card names the pool as T-026 train.parquet; the preflight hashes both files and asserts the
# source_id sequences are identical.
EXPECTED_T026_PARQUET_SHA256 = {
    "train.parquet": "1e85fd0f2d1282b409e8617b62591fd157b165b397aa3ad514ba3a95d1adee22",
    "val.parquet": "9a6808eacdf3facfdeb39566dce26f13f6b46c8b9c332e1fd2853709f398355f",
}

# ------------------------------------------------------------------ T-035 Stage 4, steps 36-100
# Copied from a_group_pro5000/routeA2_train/stage4_routea2_formal.py defaults and the Stage 4
# command in 结果/T-035_命令.md; cross-checked by the preflight against run_meta.json["layout"].
T035_STAGE4 = {
    "reward_mode": "weighted_norm",
    "wnorm_w_bar": 4.192,
    "lambda_leak": 0.15,
    "lambda_len": 0.15,
    "norm_adv_by_std_in_grpo": True,
    "simple_total_attempts": 16,
    "theta_scale": 0.25,
    "ladder_num_climbs": 8,
    "gated_rebound_max": 0.25,
    "judge_concurrency": 16,
    "student_concurrency": 32,
    "grader_max_concurrency": 32,
    "optimizer_offload": True,
}
# Frozen recipe, identical in T-026 / T-035 / kit v12 (a_group_pro5000/pro5000_config.py).
FROZEN_RECIPE = {
    "train_batch_size": 16,
    "ppo_mini_batch_size": 8,
    "ppo_epochs": 1,
    "ppo_micro_batch_size_per_gpu": 1,
    "use_dynamic_bsz": False,
    "lr": 1e-6,
    "loss_mode": "dppo_tv",
    "param_offload": False,
    "rollout_n": 16,
    "tensor_model_parallel_size": 1,
    "free_cache_engine": True,
    "rollout_temperature": 1.15,
    "calculate_log_probs": True,
    "rollout_agent_num_workers": 2,
    "reward_num_workers": 2,
    "num_student_attempts": 16,
    "teacher_max_tokens_per_turn": 150,
    "teacher_max_thinking_tokens_per_turn": 512,
}

# ------------------------------------------------------------------ this card
T061 = {
    "beta_bin": 0.10,          # card 预定参数, same order as A-2's G
    "w_g": 0.5,                # T-060 card took a small value; official yaml is 1.0
    "total_steps": 40,         # per arm
    "save_freq": 20,           # keeps exactly steps 20 and 40
    "test_freq": 20,           # Dev-100 at steps 0 / 20 / 40
    "keep_ckpts": 2,
    "val_before_train": False,  # pin_composed requires false; Dev-100 curve = steps 20/40
    "speedup": "v2",           # worker rule 23
    "data_floor_gb": 120,      # card 磁盘 row
    "label_tech_fail_stop": 0.01,
}
ARMS = ("arm_b", "arm_g")
ARM_CONDITION = {"arm_b": "B40", "arm_g": "G40"}
S0_CONDITION = "S0"

# Card 读法, written before any Stage 3 number is seen.
READ_CI_LOW = 0.0            # CI lower bound > 0 -> useful
READ_POINT_HINT = 0.02       # direction-right-but-not-significant helper, not a gate
