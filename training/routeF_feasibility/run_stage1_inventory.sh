#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 CPU-only Stage 1 read-only inventory for T-037 Route F feasibility.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${BASE}/runs/t037_routeF_inventory_${TS}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/inventory.log"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
mkdir -p "${TMPDIR}"

echo "[run_stage1_inventory] code_root=${CODE_ROOT} py=${PY_EXE} run_dir=${RUN_DIR}" | tee "${LOG}"

set +e
nice -n 19 "${PY_EXE}" -B "${SCRIPT_DIR}/inventory_stage1.py" \
  --base "${BASE}" \
  --out-json "${RUN_DIR}/inventory.json" \
  "$@" 2>&1 | tee -a "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

if [[ "${RC}" -ne 0 ]] && ! grep -q '^status: ' "${LOG}"; then
  echo "status: ROUTEF_INVENTORY_FAILED" | tee -a "${LOG}"
  echo "rc: ${RC}" | tee -a "${LOG}"
  echo "calls: 0" | tee -a "${LOG}"
  echo "failures: 1" | tee -a "${LOG}"
fi
echo "[run_stage1_inventory] done rc=${RC}; log=${LOG}"
exit "${RC}"
