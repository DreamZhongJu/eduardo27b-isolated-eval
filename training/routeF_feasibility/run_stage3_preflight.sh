#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 card-free Stage 3 preflight + full Route F unit tests in pro5000-fast.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${BASE}/runs/t037_stage3_preflight_${TS}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/preflight_stage3.log"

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

echo "[run_stage3_preflight] code_root=${CODE_ROOT} py=${PY_EXE} run_dir=${RUN_DIR}" | tee "${LOG}"

set +e
"${PY_EXE}" -B -m unittest -v \
  training.routeF_feasibility.test_routeF_feasibility \
  training.routeF_feasibility.test_stage3_generate 2>&1 | tee -a "${LOG}"
RC_TEST="${PIPESTATUS[0]}"
if [[ "${RC_TEST}" -ne 0 ]]; then
  echo "status: ROUTEF_STAGE3_PREFLIGHT_FAILED" | tee -a "${LOG}"
  echo "rc: ${RC_TEST}" | tee -a "${LOG}"
  echo "calls: 0" | tee -a "${LOG}"
  echo "failures: 1" | tee -a "${LOG}"
  exit "${RC_TEST}"
fi

"${PY_EXE}" -B "${SCRIPT_DIR}/preflight_stage3.py" \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  "$@" 2>&1 | tee -a "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

if [[ "${RC}" -ne 0 ]] && ! grep -q '^status: ' "${LOG}"; then
  echo "status: ROUTEF_STAGE3_PREFLIGHT_FAILED" | tee -a "${LOG}"
  echo "rc: ${RC}" | tee -a "${LOG}"
  echo "calls: 0" | tee -a "${LOG}"
  echo "failures: 1" | tee -a "${LOG}"
fi
echo "[run_stage3_preflight] done rc=${RC}; log=${LOG}"
exit "${RC}"
