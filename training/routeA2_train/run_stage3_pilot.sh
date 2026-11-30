#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 3 for T-035 (Route A-2): 8-GPU 3-step pilot, reward.mode=simple, step-2 resume.
# Needs all 8 GPUs free. Usage:
#   run_stage3_pilot.sh [--lambda-len 0.1] [--preflight-only]   # run (RUN_DIR from T035_STAGE3_RUN_DIR)
#   run_stage3_pilot.sh --status [--run-dir DIR]                  # progress (numbers only)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"

unset LD_LIBRARY_PATH HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="${BASE}/tmp" HF_HOME="${BASE}/cache/hf" TRITON_CACHE_DIR="${BASE}/cache/triton" \
       TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor" VLLM_CACHE_ROOT="${BASE}/cache/vllm" XDG_CACHE_HOME="${BASE}/cache/xdg"

if [[ "${1:-}" == "--status" ]]; then
  shift
  exec "${PY_EXE}" -B "${SCRIPT_DIR}/stage3_routea2_pilot.py" --base "${BASE}" --status "$@"
fi

umask 077
mkdir -p "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}" "${BASE}/runs"
RUN_DIR="${T035_STAGE3_RUN_DIR:-${BASE}/runs/t035_stage3_pilot_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RUN_DIR}"
echo "$$" > "${RUN_DIR}/stage3.pid"
LOG="${RUN_DIR}/stage3.log"

echo "[run_stage3_pilot] code_root=${CODE_ROOT} py=${PY_EXE} run_dir=${RUN_DIR}" | tee "${LOG}"

set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/stage3_routea2_pilot.py" \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  "$@" 2>&1 | tee -a "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

if [[ "${RC}" -ne 0 ]] && ! grep -q '^status: ' "${LOG}"; then
  echo "status: STAGE3_PILOT_FAILED" | tee -a "${LOG}"
  echo "rc: ${RC}" | tee -a "${LOG}"
  echo "calls: 0" | tee -a "${LOG}"
  echo "failures: 1" | tee -a "${LOG}"
fi
echo "[run_stage3_pilot] done rc=${RC}; summary=${RUN_DIR}/stage3_summary.json log=${LOG}"
exit "${RC}"
