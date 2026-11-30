#!/usr/bin/env bash
# T-033 stage 3: CPU-only read-only summary (no GPU, no Agnes). Usage: run_t033_stage3.sh [OUT_DIR]
set -euo pipefail
HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PYTHON_BIN="${PYTHON_BIN:-${ENV_DIR}/bin/python}"
V3="${T033_V3_DIR:-${BASE}/routeA_eval_t033_stage1_v3}"
EDU="${EDUARDO_REPO:-${BASE}/source/EduardoRL}"
OUT_DIR="${1:-${BASE}/runs/t033_stage3_$(date +%Y%m%d_%H%M%S)}"

unset CUDA_VISIBLE_DEVICES GEMINI_API_KEY || true
export LD_LIBRARY_PATH="${ENV_DIR}/lib" PYTHONUNBUFFERED=1 PYTHONPATH="${V3}:${EDU}"
mkdir -p "$(dirname "${OUT_DIR}")"
LOG="${OUT_DIR}.log"
{
  echo "[t033_stage3] out_dir=${OUT_DIR}"
  (cd "${V3}" && sha256sum -c SHA256SUMS >/dev/null && echo "V3_SHA256SUMS_OK")
  "${PYTHON_BIN}" -B -m unittest discover -s "${HERE_DIR}" -p "test_s*_t033.py" 2>&1 | tail -n 3
  set +e
  "${PYTHON_BIN}" -B "${HERE_DIR}/analyze_t033_stage3.py" --base "${BASE}" --v3-dir "${V3}" --out-dir "${OUT_DIR}"
  RC=$?
  set -e
  [ -f "${OUT_DIR}/stage3_summary.txt" ] || printf 'status: T033_STAGE3_FAILED\nrc: %s\ncalls: 0\nfailures: 1\n' "${RC}"
} 2>&1 | tee "${LOG}"
echo "LOG=${LOG}"
