#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 CPU-only Stage 1 runner for T-047 (nice -n 19, zero GPUs, zero servers).
# Fixed run directory: ${BASE}/runs/t047_context_mining_v1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T047_RUN_DIR:-${BASE}/runs/t047_context_mining_v1}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/stage1.log"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
mkdir -p "${TMPDIR}" "${HF_HOME}"

set +e
{
  echo "[t047_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "[t047_stage1] step=unit_tests"
  "${PY_EXE}" -B -m unittest -v training.context_mining.test_context_mining
  UT_RC=$?
  if [[ "${UT_RC}" -ne 0 ]]; then
    echo "status: T047_UNIT_TESTS_FAILED"
    echo "rc: ${UT_RC}"
    exit "${UT_RC}"
  fi
  echo "[t047_stage1] step=mining_runner"
  nice -n 19 "${PY_EXE}" -B "${SCRIPT_DIR}/mining_runner.py" \
    --base "${BASE}" \
    --run-dir "${RUN_DIR}" \
    --seed 42 \
    --bootstrap-draws 10000
} 2>&1 | tee -a "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

echo "[t047_stage1] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC}" | tee -a "${LOG}"
exit "${RC}"
