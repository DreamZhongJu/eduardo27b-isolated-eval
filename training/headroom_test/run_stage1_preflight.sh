#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 card-free Stage 1 preflight for T-038 (CUDA_VISIBLE_DEVICES="").

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${T038_RUN_DIR:-${BASE}/runs/t038_stage1_preflight_${TS}}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/preflight.log"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
unset HF_TOKEN HUGGINGFACE_HUB_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE HF_DATASETS_OFFLINE || true
mkdir -p "${TMPDIR}" "${HF_HOME}"

set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/preflight_t038.py" \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  "$@" 2>&1 | tee "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

if [[ "${RC}" -ne 0 ]]; then
  exit "${RC}"
fi
