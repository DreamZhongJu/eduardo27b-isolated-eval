#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 2 dev-set simulation for T-035 (Route A-2, select lambda_len).
# Acquires 4-5 free GPUs (used_mib < 500 & 0 apps), runs base + routeA step 100.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T035_STAGE2_RUN_DIR:-${BASE}/runs/t035_stage2_devsim_$(date +%Y%m%d_%H%M%S)}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/stage2.log"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"
mkdir -p "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"

echo "[run_stage2_dev_sim] code_root=${CODE_ROOT} py=${PY_EXE} run_dir=${RUN_DIR}" | tee "${LOG}"

set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/stage2_dev_sim.py" \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  "$@" 2>&1 | tee -a "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

if [[ "${RC}" -ne 0 ]]; then
  echo "status: STAGE2_DEVSIM_FAILED" | tee -a "${LOG}"
  echo "rc: ${RC}" | tee -a "${LOG}"
  echo "calls: 0" | tee -a "${LOG}"
  echo "failures: 1" | tee -a "${LOG}"
  exit "${RC}"
fi

echo "[run_stage2_dev_sim] done; summary=${RUN_DIR}/stage2_summary.json log=${LOG}"
