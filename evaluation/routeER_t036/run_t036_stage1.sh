#!/usr/bin/env bash
# T-036 stage 1 entry (Pro 5000, CPU only, 8 threads, nice 19, idle I/O):
# unit tests, then the A-group step-100 weight-delta spectrum.
#   run_t036_stage1.sh --run-dir <dir>      run (put it under nohup)
#   run_t036_stage1.sh --status <dir>       progress and the final summary block
set -euo pipefail

HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_BIN="${ENV_DIR}/bin/python"

if [ "${1:-}" = "--status" ]; then
  RD="${2:?missing run dir}"
  if [ -f "${RD}/stage1.pid" ] && kill -0 "$(cat "${RD}/stage1.pid")" 2>/dev/null; then echo "state=RUNNING pid=$(cat "${RD}/stage1.pid")"; else echo "state=EXITED"; fi
  grep -E '^\[(preflight|progress|guard|fatal|error)\]' "${RD}/stage1.log" | cut -c1-220 | tail -n 6 || true
  grep -E '^(status|rc|calls|failures):' "${RD}/stage1.log" || true
  exit 0
fi

RUN_DIR=""
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
[ -n "${RUN_DIR}" ] || { echo "usage: $0 --run-dir <dir>" >&2; exit 2; }
mkdir -p "${RUN_DIR}" "${BASE}/tmp"
echo $$ > "${RUN_DIR}/stage1.pid"

unset LD_LIBRARY_PATH HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy GEMINI_API_KEY || true
export LD_LIBRARY_PATH="${ENV_DIR}/lib"
export PATH="${ENV_DIR}/bin:${PATH}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TORCH_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 TMPDIR="${BASE}/tmp"

renice -n 19 -p $$ >/dev/null
command -v ionice >/dev/null && ionice -c3 -p $$ 2>/dev/null || true

echo "[preflight] kit=${HERE_DIR} sha256sums_ok=$(cd "${HERE_DIR}" && sha256sum -c --quiet SHA256SUMS >/dev/null 2>&1 && echo yes || echo NO)"
echo "[preflight] cpus=$(nproc) load1=$(cut -d' ' -f1 /proc/loadavg) mem_avail_gb=$(awk '/MemAvailable/{printf "%.1f",$2/1048576}' /proc/meminfo) data_free_gb=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)"
"${PY_BIN}" -c "import torch, safetensors; print(f'[preflight] torch={torch.__version__} safetensors={safetensors.__version__}')"
UT="$(cd "${HERE_DIR}" && "${PY_BIN}" -B -m unittest test_t036 2>&1 | tail -n 3 | tr '\n' ' ')"
echo "[preflight] unittests: ${UT}"
case "${UT}" in *OK*) ;; *) echo "status: T036_STAGE1_UNITTEST_FAILED"; echo "rc: 1"; echo "calls: 0"; echo "failures: 1"; exit 1 ;; esac

cd "${HERE_DIR}"
exec "${PY_BIN}" -B stage1_spectrum.py --pro5000-base "${BASE}" --run-dir "${RUN_DIR}" --threads 8 ${EXTRA[@]+"${EXTRA[@]}"}
