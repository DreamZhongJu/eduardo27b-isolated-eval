#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 4 for T-035 (Route A-2): formal 100 steps, reward.mode=simple, checkpoints in shm.
# Usage:
#   run_stage4_formal.sh [--lambda-len 0.3] [--check-only]     # fresh run (RUN_DIR from T035_STAGE4_RUN_DIR)
#   run_stage4_formal.sh --resume [--run-dir DIR] [--lambda-len 0.3]
#   run_stage4_formal.sh --status [--run-dir DIR]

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
  exec "${PY_EXE}" -B "${SCRIPT_DIR}/stage4_routea2_formal.py" --base "${BASE}" --status "$@"
fi

umask 077
mkdir -p "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}" "${BASE}/runs"

ARGS=("$@")
RUN_DIR=""
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  if [[ "${ARGS[$i]}" == "--run-dir" ]]; then RUN_DIR="${ARGS[$((i + 1))]}"; fi
done
if [[ -z "${RUN_DIR}" && -n "${T035_STAGE4_RUN_DIR:-}" ]]; then
  RUN_DIR="${T035_STAGE4_RUN_DIR}"
  ARGS+=(--run-dir "${RUN_DIR}")
fi
LOG_DIR="${RUN_DIR:-${BASE}/runs}"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/stage4_$(date +%Y%m%d_%H%M%S).log"
echo "$$" > "${LOG_DIR}/stage4.pid"
echo "[run_stage4_formal] code_root=${CODE_ROOT} py=${PY_EXE} log=${LOG}" | tee "${LOG}"

set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/stage4_routea2_formal.py" --base "${BASE}" "${ARGS[@]}" 2>&1 | tee -a "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

if [[ "${RC}" -ne 0 ]] && ! grep -q '^status: ' "${LOG}"; then
  echo "status: STAGE4_FORMAL_FAILED" | tee -a "${LOG}"
  echo "rc: ${RC}" | tee -a "${LOG}"
  echo "calls: 0" | tee -a "${LOG}"
  echo "failures: 1" | tee -a "${LOG}"
fi
echo "[run_stage4_formal] done rc=${RC}; log=${LOG}"
exit "${RC}"
