#!/usr/bin/env bash
# T-077 Stage 2 formal 8-GPU 27B FSDP LoRA SFT for B3 + CPU merge + Hard Gate A (run ONLY after Stage 1 dual review & GPU handoff).
# Strictly locked to sft_data_v4 + 4-file SHA-256 + Qwen3.6-27B full manifest + A7 adapter SHA-256 (Inbox #6/#7).
# Zero silent fallback to legacy sft_data or /dev/shm base copy.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
SHM="${T077_SHM_ROOT:-/dev/shm/zhujie_a_group}"

QWEN_DIR="${T077_QWEN_DIR:-${BASE}/weights/Qwen3.6-27B}"
A7_ADAPTER_DIR="${T077_A7_ADAPTER_DIR:-${BASE}/runs/t053_cs_bsp_27b_v1/sft_best_adapter_backup}"
RUN_DIR="${T077_RUN_DIR:-${BASE}/runs/t077_state_sft_v1}"
WORK="${T077_WORK_ROOT:-${SHM}/t077_work}"
SFT_DATA_DIR="${T077_SFT_DATA_DIR:-${WORK}/sft_data_v4}"
BASE_MANIFEST_LOCK="${T077_BASE_MANIFEST_LOCK:-${RUN_DIR}/b3_base_qwen36_manifest_lock.json}"
BEST_ADAPTER_DIR="${WORK}/b3_best_adapter"
MERGED_DIR="${WORK}/b3_27b_sft_merged"

export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

if [ "$(basename "${SFT_DATA_DIR}")" != "sft_data_v4" ]; then
  echo "ERROR: Stage 2 refuses non-sft_data_v4 directory: ${SFT_DATA_DIR}" >&2
  exit 2
fi

"${PY_EXE}" -m training.t077_state_sft.verify_v4_data_lock \
  --data-dir "${SFT_DATA_DIR}" \
  --base-model "${QWEN_DIR}" \
  --base-manifest-lock "${BASE_MANIFEST_LOCK}" \
  --t053-ref "${BASE}/models/sha256_27B.txt" \
  --t053-ref "${BASE}/runs/t053_cs_bsp_27b_v1/stage1/weights_templates.json" \
  --t053-ref "${BASE}/runs/t053_cs_bsp_27b_v1/precheck/weights_templates.json" \
  --a7-adapter-dir "${A7_ADAPTER_DIR}" \
  --out-json "${RUN_DIR}/stage2_train/v4_data_lock_receipt.json"

if [ "${T077_PREFLIGHT_ONLY:-0}" = "1" ]; then
  echo "status: T077_STAGE2_PREFLIGHT_ONLY_PASS"
  echo "rc: 0"
  exit 0
fi

umask 077
mkdir -p "${RUN_DIR}/stage2_train" "${WORK}"
LOG="${RUN_DIR}/stage2_train/stage2_b3_train.log"
exec > >(tee -a "${LOG}") 2>&1

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export HF_HUB_DISABLE_TELEMETRY=1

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
