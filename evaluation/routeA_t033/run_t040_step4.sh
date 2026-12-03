#!/usr/bin/env bash
# T-040 Step 4: CPU-only read-only summary (no GPU, no Agnes). Usage: run_t040_step4.sh [OUT_DIR]
set -euo pipefail
HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_ROOT="$(cd "${HERE_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PYTHON_BIN="${PYTHON_BIN:-${ENV_DIR}/bin/python}"
if [ -n "${T033_V3_DIR:-}" ]; then
  V3="${T033_V3_DIR}"
elif [ -d "${BASE}/routeA_eval_t033_stage1_v4" ]; then
  V3="${BASE}/routeA_eval_t033_stage1_v4"
else
  V3="${BASE}/routeA_eval_t033_stage1_v3"
fi
EDU="${EDUARDO_REPO:-${BASE}/source/EduardoRL}"
OUT_DIR="${1:-${BASE}/runs/t040_step4_summary_$(date +%Y%m%d_%H%M%S)}"
if [ "$#" -gt 0 ]; then
  shift
fi

unset CUDA_VISIBLE_DEVICES GEMINI_API_KEY || true
export LD_LIBRARY_PATH="${ENV_DIR}/lib" PYTHONUNBUFFERED=1 PYTHONPATH="${V3}:${EDU}"
mkdir -p "$(dirname "${OUT_DIR}")"
LOG="${OUT_DIR}.log"
{
  echo "[t040_step4] out_dir=${OUT_DIR} v3=${V3}"
  if [ -f "${KIT_ROOT}/SHA256SUMS" ]; then
    (cd "${KIT_ROOT}" && sha256sum -c SHA256SUMS >/dev/null && echo "T040_KIT_SHA256SUMS_OK")
  fi
  (cd "${V3}" && sha256sum -c SHA256SUMS >/dev/null && echo "V3_SHA256SUMS_OK")
  "${PYTHON_BIN}" -B -m unittest discover -s "${HERE_DIR}" -p "test_t040_step4.py" 2>&1 | tail -n 3
  set +e
  "${PYTHON_BIN}" -B "${HERE_DIR}/analyze_t040_step4.py" --base "${BASE}" --v3-dir "${V3}" --out-dir "${OUT_DIR}" "$@"
  RC=$?
  set -e
  [ -f "${OUT_DIR}/t040_step4_summary.txt" ] || printf 'status: T040_STEP4_FAILED\nrc: %s\ncalls: 0\nfailures: 1\n' "${RC}"
} 2>&1 | tee "${LOG}"
echo "LOG=${LOG}"
