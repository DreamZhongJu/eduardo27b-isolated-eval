#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T046_RUN_DIR:-${BASE}/runs/t046_qwen4_datagen}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/stage0_gaps.log"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}"

RC=0
{
  echo "[t046_stage0] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) run_dir=${RUN_DIR}"
  if [[ -f "${CODE_ROOT}/SHA256SUMS" ]]; then
    (cd "${CODE_ROOT}" && sha256sum -c SHA256SUMS >/dev/null && echo "T046_KIT_SHA256SUMS_OK")
  fi
  nice -n 19 "${PY_EXE}" -B -m unittest discover -s "${CODE_ROOT}/tests_stream" -p "test_qwen4_datagen.py" 2>&1 | tail -n 5
  nice -n 19 "${PY_EXE}" -B "${SCRIPT_DIR}/gap_and_inputs.py" \
    --base "${BASE}" \
    --out-dir "${RUN_DIR}/stage0_gaps" \
    --trial-per-band 10 \
    --trial-seed 42
} 2>&1 | tee "${LOG}" || RC=$?

{
  if [[ "${RC}" -eq 0 ]]; then
    echo "status: T046_STAGE0_GAPS_DONE"
  else
    echo "status: T046_STAGE0_GAPS_FAILED"
  fi
  echo "rc: ${RC}"
  echo "calls: 0"
  echo "failures: $(( RC == 0 ? 0 : 1 ))"
} | tee -a "${LOG}"
exit "${RC}"
