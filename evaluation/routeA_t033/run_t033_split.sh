#!/usr/bin/env bash
# T-033 inbox #6/#7: CPU-only paired diff + splits on existing Author 494 outputs (no GPU, no Agnes).
set -euo pipefail
HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PYTHON_BIN="${PYTHON_BIN:-${ENV_DIR}/bin/python}"
OUT_DIR="${1:-${BASE}/runs/t033_stage2_split_$(date +%Y%m%d_%H%M%S)}"
shift || true

unset CUDA_VISIBLE_DEVICES || true
export LD_LIBRARY_PATH="${ENV_DIR}/lib" PYTHONUNBUFFERED=1
mkdir -p "$(dirname "${OUT_DIR}")"
LOG="${OUT_DIR}.log"
{
  echo "[t033_split] out_dir=${OUT_DIR}"
  "${PYTHON_BIN}" -B -m unittest discover -s "${HERE_DIR}" -p "test_split_t033.py" 2>&1 | tail -n 3
  set +e
  "${PYTHON_BIN}" -B "${HERE_DIR}/analyze_author494_split_t033.py" --base "${BASE}" --out-dir "${OUT_DIR}" "$@"
  RC=$?
  set -e
  [ -f "${OUT_DIR}/split_summary.txt" ] || printf 'status: T033_SPLIT_FAILED\nrc: %s\ncalls: 0\nfailures: 1\n' "${RC}"
} 2>&1 | tee "${LOG}"
echo "LOG=${LOG}"
