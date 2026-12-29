"""Locked constants, frozen references, and hard stop thresholds for T-074 Inbox #34."""
from __future__ import annotations

from pathlib import Path

# Frozen upstream / baseline commits (read-only reference)
T017_FROZEN_COMMIT = "526ee983679e9406f3eb517eefb972f4ed214f82"
EDUARDORL_FROZEN_COMMIT = "e8c89b7293e65e632149571b16a1c2d4e33c77fe"
VERL_EXPECTED_VERSION = "0.7.1"
VERL_CU04_WHEEL_PATH = "/data/m20265227048/eduardo4b-dppo-env-20261108/wheels/verl-0.7.1-py3-none-any.whl"

# Exact A7 (CS-BSP-27B-SFT merged) parameter counts from Pro 5000 2026-12-29 20:55:16 CST receipt
A7_TOTAL_PARAMS = 27_356_728_560
A7_LANG_PARAMS = 26_895_998_464
A7_VISION_PARAMS = 460_730_096
A7_TENSOR_COUNT = 1_184

# Default Pro 5000 read-only asset paths (never hardcoded to require /dev/shm via realpath)
DEFAULT_PRO5000_BASE = Path("/data/users/zhujie/bzhang/a_group_pro5000")
DEFAULT_A7_MERGED_DIR = Path("/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged")
DEFAULT_QWEN4_JUDGE_DIR = Path("/dev/shm/zhujie_a_group/Qwen4-35B-A3B")
DEFAULT_STUDENT_LLAMA_DIR = DEFAULT_PRO5000_BASE / "weights" / "Meta-Llama-3.1-8B-Instruct"
DEFAULT_EDUARDORL_DIR = DEFAULT_PRO5000_BASE / "source" / "EduardoRL"
DEFAULT_POOL_IDS_REL = "runs/t061_graph_rl_v1/pool/pool_ids.jsonl"
DEFAULT_T023_MEASURED_REL = "runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl"

# 8-GPU 4+2+2 layout (strictly per Inbox #34)
TUTOR_GPUS = (0, 1, 2, 3)
JUDGE_GPUS = (4, 5)
STUDENT_GPUS = (6, 7)
ALL_GPUS = (0, 1, 2, 3, 4, 5, 6, 7)
TUTOR_TP = 4
TUTOR_REPLICAS = 1
JUDGE_TP = 2
STUDENT_REPLICAS = 2

# Training & rollout probe geometry (Inbox #34)
TRAIN_BATCH_SIZE = 4           # 4 problems/step
ROLLOUT_N = 16                 # 16 lessons/problem -> 64 lessons/step
PPO_MINI_BATCH_SIZE = 2        # 2 minibatches of 2 problems/step (exercises old_log_prob path)
PPO_MICRO_BATCH_PER_GPU = 1
LESSONS_PER_MINIBATCH = PPO_MINI_BATCH_SIZE * ROLLOUT_N  # 32
MAX_STEPS = 2                  # At most 2 steps (128 lessons, 4 optimizer updates)
NUM_STUDENT_ATTEMPTS = 16      # Up to 16 masked post-test attempts per lesson
MAX_PROMPT_LENGTH = 2048
MAX_RESPONSE_LENGTH = 8192
MAX_MODEL_LEN = MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH  # 10240
TEACHER_VISIBLE_BUDGET = 150
TEACHER_THINKING_BUDGET = 512
TEACHER_TURN_MAX_TOKENS = TEACHER_VISIBLE_BUDGET + TEACHER_THINKING_BUDGET  # 662
UPDATE_WEIGHTS_BUCKET_MB = 6144  # Required for 4.736 GiB FP32 lm_head/embed_tokens

# DPPO-TV & optimizer hyperparameters (paper / T-017 locked)
LR = 1e-6
ADAM_BETAS = (0.9, 0.95)
ADAM_EPS = 1e-15
GRAD_CLIP = 1.0
DPPO_CLIP_RATIO_LOW = 0.10
DPPO_CLIP_RATIO_HIGH = 0.10
DPPO_CLIP_RATIO_C = 10.0
GATE_PENALTY = 0.2
JUDGE_VOTES = 3
TEACHER_TEMPERATURE = 1.15
STUDENT_TEMPERATURE = 0.6
JUDGE_TEMPERATURE = 0.6

# First-clip independent norm verification tolerance (locked & documented):
# PyTorch fsdp2_clip_grad_norm_ accumulates FP32 per-tensor L2 norms while the
# independent check sums squared gradients directly in FP64. Across 1,184 FP32
# tensors (27.36B params), FP32 vs FP64 rounding drift is ~1e-7..1e-5.
# rtol=1e-4 / atol=1e-6 absorbs benign FP32 rounding while reliably catching
# missing shard/rank reductions (e.g. 2x error), cross-device bugs, or NaN/Inf.
CLIP_NORM_RTOL = 1e-4
CLIP_NORM_ATOL = 1e-6

# Hard resource & time stop lines (strictly locked per Inbox #34)
GPU_TOTAL_MIB = 73_415
GPU_MEM_STOP_MIB = 66_073              # 90% gate on 73,415 MiB RTX PRO 5000
GPU_IDLE_MAX_USED_MIB = 500            # Pre-run & post-release idle gate
MEM_AVAILABLE_MIN_GIB = 96.0           # Strict GPT threshold
TMP_WRITE_STOP_GIB = 2.0               # Strict Claude threshold
TMP_WRITE_STOP_BYTES = int(TMP_WRITE_STOP_GIB * (1024 ** 3))
QUOTA_SOFT_LIMIT_GIB = 300.0           # Personal /data soft quota
STEP_DURATION_STOP_S = 45 * 60         # 45 minutes max per step
RELEASE_DEADLINE_S = 105 * 60          # Begin release no later than minute 105
HARD_LIMIT_S = 120 * 60                # Finish cleanup & confirm 8 GPUs empty by minute 120
RELEASE_SAFETY_MARGIN_S = 5 * 60       # Reserve 5 min for release when gating Step 2
WATCHDOG_INTERVAL_S = 1.0              # 1 Hz sampling

# Ray & CPU threading constraints
RAY_OBJECT_STORE_BYTES = 8_589_934_592  # Exact 8 GiB
AF_UNIX_MAX_BYTES = 107
DEFAULT_CPU_THREADS_PER_WORKER = 32    # 4 workers x 32 = 128 logical CPUs (matches NUMA 0)
MIN_EFFECTIVE_CPU_THREADS = 8

# Safe default serving GPU memory utilizations (leaves headroom below 66,073 MiB 90% stop line;
# historical Pro 5000 peaks: Qwen4 65,645 MiB, Llama-8B 66,927-67,771 MiB at higher util).
DEFAULT_STUDENT_GPU_UTIL = 0.72
DEFAULT_JUDGE_GPU_UTIL = 0.72
MAX_SYNC_PROBE_COORDS_PER_TENSOR = 64
SYNC_PROBE_NORM_TENSORS = 4            # mismatch check only (norms do not cross bf16 ticks at lr=1e-6)
SYNC_PROBE_LINEAR_TENSORS = 4          # mismatch check + proof of change
SYNC_PROBE_WINDOW_PER_TENSOR = 4096    # scanned in-process; at most 64 values per tensor leave a process

# Required runtime env vars for EduardoRL/veRL OmegaConf ${oc.env:...} resolution
LAUNCH_APPROVAL_PHRASE = "T074-INBOX34-LEAD-APPROVED"  # required by run_probe --launch-approval

REQUIRED_RUNTIME_ENV_VARS = (
    "EDUARDO_RECIPE_DIR",
    "WORK_DIR",
    "EXPERIMENT",
    "SERVING_API_KEY",
    "STUDENT_API_BASE",
    "JUDGE_API_BASE",
)

# Pinned-memory & sync-peak reference constants (recomputed per Audit item 7)
GIB = 1024 ** 3
PINNED_1X_FP32_RAW_GIB = (A7_TOTAL_PARAMS * 4) / GIB          # 101.9118 GiB
PINNED_1X_FP32_POW2_GIB = 145.7060                            # Exact bit_ceil_512 across 1,184 shards
STATE_4X_RAW_GIB = (A7_TOTAL_PARAMS * 16) / GIB               # 407.6470 GiB
STATE_4X_POW2_ALL_GRAD_GIB = 495.24                           # 2*145.7060 + 2*101.9118
STATE_4X_POW2_TEXT_ONLY_GIB = 489.21                          # 145.7060 + 143.1097 + 2*100.1954
SYNC_PEAK_REVISED_RANGE_GIB = (32.2, 38.5)                    # With receiver-side clone (matches 32-39)

# Six wall-clock phases. Judge/grading streams inside ``gen`` (veRL agent reward loop, use_rm=False), so it
# has no wall-clock phase of its own and is reported separately under ``inline_grading``.
TIMING_PHASES = (
    "gen",
    "old_log_prob",
    "fwd_bwd",
    "cpu_adamw",
    "update_weights",
    "release",  # measured by the external orchestrator
)
