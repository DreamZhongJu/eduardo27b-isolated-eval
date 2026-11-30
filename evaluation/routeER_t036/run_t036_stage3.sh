#!/usr/bin/env bash
# T-036 stage 3 entry (Pro 5000, idle GPUs only): for one selected rank, materialize the
# merged model, run the unchanged T-033 pipeline ③ dev sim on it, then delete the model.
#   run_t036_stage3.sh --rank R --adapter-dir <stage2 run>/adapters/rR --t033-kit <dir> --run-dir <dir> [dev-sim args]
#   run_t036_stage3.sh --compare --base-csv .. --agroup-csv .. --lora-csv .. [--*-summary ..] --out ..
set -euo pipefail

HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_BIN="${ENV_DIR}/bin/python"

unset LD_LIBRARY_PATH HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy GEMINI_API_KEY || true
export LD_LIBRARY_PATH="${ENV_DIR}/lib"
export PATH="${ENV_DIR}/bin:${PATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 TMPDIR="${BASE}/tmp"
cd "${HERE_DIR}"

if [ "${1:-}" = "--compare" ]; then
  shift
  exec "${PY_BIN}" -B stage3_dev_eval.py compare "$@"
fi

RANK="" ADAPTER="" KIT="" RUN_DIR=""
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --rank) RANK="$2"; shift 2 ;;
    --adapter-dir) ADAPTER="$2"; shift 2 ;;
    --t033-kit) KIT="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
[ -n "${RANK}" ] && [ -n "${ADAPTER}" ] && [ -n "${KIT}" ] && [ -n "${RUN_DIR}" ] || { echo "missing --rank/--adapter-dir/--t033-kit/--run-dir" >&2; exit 2; }
mkdir -p "${RUN_DIR}"
MODEL="${RUN_DIR}/merged_r${RANK}"
FREE=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)
[ "${FREE}" -ge 25 ] || { echo "status: T036_STAGE3_DISK_LOW"; echo "rc: 1"; echo "calls: 0"; echo "failures: 1"; exit 1; }
"${PY_BIN}" -B stage3_dev_eval.py materialize --adapter-dir "${ADAPTER}" --out-dir "${MODEL}"
set +e
PYTHONPATH="${KIT}:${KIT}/evaluation/routeA_t033${PYTHONPATH:+:${PYTHONPATH}}" "${PY_BIN}" -B stage3_dev_eval.py devsim \
  --t033-kit "${KIT}" --tutor-model "${MODEL}" --manifest "${MODEL}_sha256.txt" \
  --base "${BASE}" --run-dir "${RUN_DIR}/devsim" ${EXTRA[@]+"${EXTRA[@]}"}
RC=$?
set -e
rm -rf "${MODEL}"
echo "merged_model_deleted: yes"
exit ${RC}
