#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 card-free Stage 1 preflight for T-035 Route A-2 training.
# Strictly CPU-only (CUDA_VISIBLE_DEVICES=""); safe to run while T-033 uses GPUs.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
PY_EXE="${PRO5000_PY:-/data/users/zhujie/miniconda3/envs/pro5000-fast/bin/python}"
CONDA_LIB="$(dirname "${PY_EXE}")/../lib"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${BASE}/runs/t035_stage1_preflight_${TS}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/preflight.log"

export CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="${CONDA_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"

echo "[run_stage1_preflight] code_root=${CODE_ROOT} run_dir=${RUN_DIR}" | tee "${LOG}"

set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/preflight_stage1.py" \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  "$@" 2>&1 | tee -a "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

if [[ "${RC}" -ne 0 ]]; then
  echo "status: STAGE1_PREFLIGHT_FAILED" | tee -a "${LOG}"
  echo "rc: ${RC}" | tee -a "${LOG}"
  echo "calls: 0" | tee -a "${LOG}"
  echo "failures: 1" | tee -a "${LOG}"
  exit "${RC}"
fi

echo "[run_stage1_preflight] done; summary log=${LOG}"
