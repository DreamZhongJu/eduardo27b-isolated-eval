#!/usr/bin/env bash
# T-077 Stage 1 isolated 2-step B3 smoke + CPU merge + Hard Gate A (run ONLY after entry quick-review & GPU handoff).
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
SMOKE_DIR="${WORK}/stage1_smoke_tmp"

export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

if [ "$(basename "${SFT_DATA_DIR}")" != "sft_data_v4" ]; then
  echo "ERROR: Stage 1 refuses non-sft_data_v4 directory: ${SFT_DATA_DIR}" >&2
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
  --count-suffix-spared \
  --out-json "${RUN_DIR}/stage1_smoke/v4_data_lock_receipt.json"

if [ "${T077_PREFLIGHT_ONLY:-0}" = "1" ]; then
  echo "status: T077_STAGE1_PREFLIGHT_ONLY_PASS"
  echo "rc: 0"
  exit 0
fi

umask 077
mkdir -p "${RUN_DIR}/stage1_smoke" "${SMOKE_DIR}"
LOG="${RUN_DIR}/stage1_smoke/stage1_smoke.log"
exec > >(tee -a "${LOG}") 2>&1

cleanup() {
  rm -rf "${SMOKE_DIR}" || true
}
trap cleanup EXIT

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export HF_HUB_DISABLE_TELEMETRY=1

echo "=== [Stage 1 Preflight] sft_data_v4 + base + A7 lock & word-suffix-spared counts ==="
cat "${RUN_DIR}/stage1_smoke/v4_data_lock_receipt.json"

torchrun --standalone --nproc_per_node=8 -m training.t077_state_sft.train_b3_27b train \
  --base-model "${QWEN_DIR}" \
  --train-jsonl "${SFT_DATA_DIR}/b3_train.jsonl" \
  --val-jsonl "${SFT_DATA_DIR}/b3_val.jsonl" \
  --best-adapter-dir "${SMOKE_DIR}/smoke_adapter" \
  --history-json "${RUN_DIR}/stage1_smoke/smoke_train_history.json" \
  --work-root "${WORK}" \
  --step-plan-length-key a7_n_total_tokens \
  --max-opt-steps 2 \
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
  --adapter-dir "${SMOKE_DIR}/smoke_adapter" \
  --merged-dir "${SMOKE_DIR}/smoke_merged" \
  --work-root "${WORK}" \
  --out-json "${RUN_DIR}/stage1_smoke/smoke_merge_gate_a.json"

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo "status: T077_STAGE1_SMOKE_DONE"
echo "rc: 0"
echo "calls: 0"
echo "failures: 0"
