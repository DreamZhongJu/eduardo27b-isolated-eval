#!/usr/bin/env bash
# T-071 runner (Pro 5000, max 3 GPUs: Qwen4 TP=2 + 1 Llama-3.1-8B student):
#   --phase preflight : CPU-only input/package/unit-test verification (CUDA_VISIBLE_DEVICES="")
#   --phase smoke     : Stage 1 external synthetic smoke (2 families x 6 cells x 1 = 12 draws), STOP after
#   --phase formal    : Stage 2 formal static calibration (24 x 6 x 32 = 4,608 draws) + stats, STOP after
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T071_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"
STUDENT_DIR="${T071_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
QWEN4_DIR="${T071_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
DATA_DIR="${T071_DATA_DIR:-${CODE_ROOT}/data/t071_pilot_v1}"
RUN_DIR="${T071_RUN_DIR:-${BASE}/runs/t071_dual_solution_v1}"
CONCURRENCY="${T071_CONCURRENCY:-24}"

PHASE="preflight"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    *) echo "unknown arg: $1"; exit 64 ;;
  esac
done

umask 077
mkdir -p "${RUN_DIR}/logs"
chmod 700 "${RUN_DIR}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp" HF_HOME="${BASE}/cache/hf"

if [[ "${PHASE}" == "preflight" ]]; then
  cd "${CODE_ROOT}"
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t071_dual_solution.test_t071_stage0
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t071_dual_solution.t071_stage1_2 \
    --phase preflight --data-dir "${DATA_DIR}" --run-dir "${RUN_DIR}"
  exit 0
fi

echo "GPU phases (smoke/formal) require explicit Stage 1/2 release and Pro 5000 3-GPU slot confirmation."
echo "Preflight verified; launch vLLM Qwen4 (GPU 0-1) + Llama-3.1-8B (GPU 2) only after Stage approval."
exit 64
