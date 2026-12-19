#!/usr/bin/env bash
# T-077 Stage 2 formal 8-GPU 27B FSDP LoRA SFT for B3 + CPU merge + Hard Gate A (run ONLY after Stage 1 dual review & GPU handoff).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
SHM="/dev/shm/zhujie_a_group"

QWEN_DIR="${T077_QWEN_DIR:-${BASE}/weights/Qwen3.6-27B}"
[ -d "${QWEN_DIR}" ] || QWEN_DIR="${SHM}/Qwen3.6-27B"
RUN_DIR="${T077_RUN_DIR:-${BASE}/runs/t077_state_sft_v1}"
WORK="${SHM}/t077_work"
SFT_DATA_DIR="${WORK}/sft_data"
BEST_ADAPTER_DIR="${WORK}/b3_best_adapter"
MERGED_DIR="${WORK}/b3_27b_sft_merged"

umask 077
mkdir -p "${RUN_DIR}/stage2_train" "${WORK}"
LOG="${RUN_DIR}/stage2_train/stage2_b3_train.log"
exec > >(tee -a "${LOG}") 2>&1

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export HF_HUB_DISABLE_TELEMETRY=1

[ -f "${SFT_DATA_DIR}/b3_train.jsonl" ] || { echo "ERROR missing ${SFT_DATA_DIR}/b3_train.jsonl"; exit 2; }

torchrun --standalone --nproc_per_node=8 -m training.t077_state_sft.train_b3_27b train \
  --base-model "${QWEN_DIR}" \
  --train-jsonl "${SFT_DATA_DIR}/b3_train.jsonl" \
  --val-jsonl "${SFT_DATA_DIR}/b3_val.jsonl" \
  --best-adapter-dir "${BEST_ADAPTER_DIR}" \
  --history-json "${RUN_DIR}/stage2_train/b3_train_history.json" \
  --work-root "${WORK}" \
  --step-plan-length-key a7_n_total_tokens \
  --max-opt-steps 0 \
  --epochs 3 \
  --lr 2e-5 \
  --warmup-ratio 0.10 \
  --global-batch-size 32 \
  --max-tokens-per-micro 9216 \
  --max-micro-bs 4 \
  --max-seq-len 14080 \
  --lora-r 64 \
  --lora-alpha 128 \
  --seed 42

"${PY_EXE}" -m training.t077_state_sft.train_b3_27b merge \
  --base-model "${QWEN_DIR}" \
  --adapter-dir "${BEST_ADAPTER_DIR}" \
  --merged-dir "${MERGED_DIR}" \
  --work-root "${WORK}" \
  --out-json "${RUN_DIR}/stage2_train/b3_merge_gate_a.json"

# Persist compact ~1.2 GiB B3 adapter backup to /data (never copy 51 GiB merged model to /data)
cp -a "${BEST_ADAPTER_DIR}" "${RUN_DIR}/b3_best_adapter_backup"

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo "status: T077_STAGE2_B3_TRAIN_AND_MERGE_DONE"
echo "rc: 0"
echo "calls: 0"
echo "failures: 0"
