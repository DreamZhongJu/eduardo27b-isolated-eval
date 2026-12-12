#!/usr/bin/env bash
# T-062 Stage 1 runner (Pro 5000, CPU only, 0 GPUs, STOP afterwards):
#   0. Preflight: unit tests, input path guard, 800 rows / 2 arms / 100 problems / 4 segments,
#      required metric fields; missing gate or budget fields stop task 2 only.
#   1. Task 1 variance components + (n, k) half-width table + A/A noise floor + external check
#      against the published T-056 intervals (summary numbers only, no test-set file is opened).
#   2. Task 2 kept for traceability only: v1 method, void, not for any downstream conclusion.
#   3. Task 3 within-problem correlation of pre-solve student tokens, solved segments only,
#      plus the double-gate-OK subset.
#   4. Machine receipt, then STOP for review.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${T062_RUN_DIR:-${BASE}/runs/t062_dev_power_v2}"
INPUT="${T062_INPUT:-${BASE}/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl}"

# 0 GPUs, low priority, at most 4 processes / threads.
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CODE_ROOT}"

pick_python() {
  local cand
  for cand in "${T062_PY:-}" "${BASE}/envs/pro5000-fast/bin/python" "${BASE}/envs/vllm-qwen4/bin/python" python3 python; do
    [[ -n "${cand}" ]] || continue
    if command -v "${cand}" >/dev/null 2>&1 || [[ -x "${cand}" ]]; then
      if "${cand}" -c "import numpy" >/dev/null 2>&1; then
        echo "${cand}"
        return 0
      fi
    fi
  done
  return 1
}

PY_EXE="$(pick_python)" || { echo "PREFLIGHT_STOP: no python with numpy found"; exit 2; }

umask 077
mkdir -p "${RUN_DIR}"
chmod 700 "${RUN_DIR}"
LOG="${RUN_DIR}/stage1.log"
exec > >(tee -a "${LOG}") 2>&1

echo "t062_python: ${PY_EXE}"
"${PY_EXE}" -c "import sys, numpy; print('t062_numpy:', numpy.__version__, 'python', sys.version.split()[0])"

echo "== unit tests =="
if ! nice -n 19 "${PY_EXE}" -B -m unittest training.t062_dev_power.test_t062_dev_power \
    > "${RUN_DIR}/unittest.log" 2>&1; then
  tail -n 30 "${RUN_DIR}/unittest.log"
  echo "PREFLIGHT_STOP: unit tests failed"
  exit 3
fi
tail -n 4 "${RUN_DIR}/unittest.log"

echo "== stage 1 =="
set +e
nice -n 19 "${PY_EXE}" -B -m training.t062_dev_power.stage1 \
  --input "${INPUT}" --outdir "${RUN_DIR}"
RC=$?
set -e
echo "t062_runner_rc: ${RC}"
echo "t062_stage1_runner_stop: runner finished, 0 GPUs used, STOP for review"
exit "${RC}"
