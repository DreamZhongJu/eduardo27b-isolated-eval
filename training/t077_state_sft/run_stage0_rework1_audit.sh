#!/usr/bin/env bash
# T-077 Stage 0 Rework 1 strictly READ-ONLY Pro 5000 CPU audit (0 GPU, 0 model calls, 0 Agnes).
# Does NOT modify or overwrite existing /dev/shm/zhujie_a_group/t077_work/sft_data/{a7,b3}_{train,val}.jsonl.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
SHM="/dev/shm/zhujie_a_group"

DATA_DIR="${T077_DATA_DIR:-${SHM}/t077_work/sft_data}"
RUN_DIR="${T077_RUN_DIR:-${BASE}/runs/t077_state_sft_v1}"
OUT_DIR="${RUN_DIR}/stage0_rework1_audit"

QWEN_DIR="${T077_QWEN_DIR:-${BASE}/weights/Qwen3.6-27B}"
[ -d "${QWEN_DIR}" ] || QWEN_DIR="${SHM}/Qwen3.6-27B"
STUDENT_DIR="${T077_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
[ -d "${STUDENT_DIR}" ] || STUDENT_DIR="${SHM}/Meta-Llama-3.1-8B-Instruct"
QWEN4_DIR="${T077_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
[ -d "${QWEN4_DIR}" ] || QWEN4_DIR="${SHM}/Qwen4-35B-A3B"
A7_ADAPTER_DIR="${BASE}/runs/t053_cs_bsp_27b_v1/sft_best_adapter_backup"
A7_MERGED_DIR="${SHM}/t053_work/cs_bsp_27b_sft_merged"

umask 077
mkdir -p "${OUT_DIR}"
LOG="${OUT_DIR}/rework1_readonly_audit.log"
exec > >(tee -a "${LOG}") 2>&1

export CUDA_VISIBLE_DEVICES=""
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export HF_HUB_DISABLE_TELEMETRY=1

echo "=== [1/4] Kit-v3 synthetic unit tests (normal + adversarial) ==="
cd "${CODE_ROOT}"
nice -n 19 "${PY_EXE}" -m unittest -v training.t077_state_sft.test_t077_stage0

echo "=== [2/4] Weight paths vs key config/adapter file SHA-256 ==="
for f in \
  "${DATA_DIR}/a7_train.jsonl" \
  "${DATA_DIR}/a7_val.jsonl" \
  "${DATA_DIR}/b3_train.jsonl" \
  "${DATA_DIR}/b3_val.jsonl" \
  "${A7_ADAPTER_DIR}/adapter_model.safetensors" \
  "${A7_ADAPTER_DIR}/adapter_config.json" \
  "${QWEN_DIR}/config.json" \
  "${QWEN_DIR}/model.safetensors.index.json" \
  "${STUDENT_DIR}/config.json" \
  "${QWEN4_DIR}/config.json" \
  "${A7_MERGED_DIR}/config.json" \
  "${A7_MERGED_DIR}/model.safetensors.index.json"
do
  if [ -f "${f}" ]; then
    sha256sum "${f}"
  else
    echo "ABSENT: ${f}"
  fi
done

echo "=== [3/4] Independent read-only audit on existing {a7,b3}_{train,val}.jsonl ==="
set +e
nice -n 19 "${PY_EXE}" -m training.t077_state_sft.independent_audit \
  --data-dir "${DATA_DIR}" \
  --out-json "${OUT_DIR}/rework1_audit_summary.json" \
  --eos-text "<|im_end|>" \
  --world-size 8 \
  --global-batch-size 32 \
  --max-tokens-per-micro 9216 \
  --max-micro-bs 4 \
  --seed 42 \
  --epochs 3
AUDIT_RC=$?
set -e

echo "=== [4/4] Aggregate JSON (zero plaintext) ==="
cat "${OUT_DIR}/rework1_audit_summary.json"
echo "audit_rc: ${AUDIT_RC}"
echo "status: T077_STAGE0_REWORK1_READONLY_AUDIT_DONE"
echo "rc: ${AUDIT_RC}"
echo "calls: 0"
echo "failures: $([ "${AUDIT_RC}" -eq 0 ] && echo 0 || echo 1)"
exit "${AUDIT_RC}"
