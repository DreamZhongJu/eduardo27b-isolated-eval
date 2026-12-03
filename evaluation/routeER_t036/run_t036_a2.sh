#!/usr/bin/env bash
# T-036 A2-0 + A2-1 entry (card v2, inbox #3/#4; Pro 5000, CPU only, 4 threads, nice 19, idle I/O, read-only on the checkpoint):
# unit tests, A2-0 checks (same base, repro-A export, free space), then A-2 (T-035 step 100) fp32-vs-bf16 spectrum,
# LoRA r32/128/512 from the fp32 delta, and the full-rank delta stored as bf16 in /dev/shm.
# Refuses to start while T-035 stage 4 is still running.
# Card v3 RA-0 + RA-1: add --source routea (route A = T-026 step 100; stops with rc 7 if its fp32 checkpoint
# in /dev/shm/zhujie_a_group/t026_archive/ is missing or incomplete).
#   run_t036_a2.sh --run-dir <dir> [--source routea]      run (put it under nohup)
#   run_t036_a2.sh --status <dir>       progress and the final summary block
set -euo pipefail

HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_BIN="${ENV_DIR}/bin/python"

if [ "${1:-}" = "--status" ]; then
  RD="${2:?missing run dir}"
  if [ -f "${RD}/a2.pid" ] && kill -0 "$(cat "${RD}/a2.pid")" 2>/dev/null; then echo "state=RUNNING pid=$(cat "${RD}/a2.pid")"; else echo "state=EXITED"; fi
  grep -E '^\[(preflight|a2-0|progress|guard|yield|full_delta|adapter|cleanup|fatal|error)\]' "${RD}/a2.log" | cut -c1-220 | tail -n 6 || true
  grep -E '^(status|rc|calls|failures):' "${RD}/a2.log" || true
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
echo $$ > "${RUN_DIR}/a2.pid"

unset LD_LIBRARY_PATH HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy GEMINI_API_KEY || true
export LD_LIBRARY_PATH="${ENV_DIR}/lib"
export PATH="${ENV_DIR}/bin:${PATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 TMPDIR="${BASE}/tmp"

renice -n 19 -p $$ >/dev/null
command -v ionice >/dev/null && ionice -c3 -p $$ 2>/dev/null || true

echo "[preflight] kit=${HERE_DIR} sha256sums_ok=$(cd "${HERE_DIR}" && sha256sum -c --quiet SHA256SUMS >/dev/null 2>&1 && echo yes || echo NO)"
echo "[preflight] cpus=$(nproc) load1=$(cut -d' ' -f1 /proc/loadavg) mem_avail_gb=$(awk '/MemAvailable/{printf "%.1f",$2/1048576}' /proc/meminfo) data_free_gb=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)"
"${PY_BIN}" -c "import torch, safetensors; print(f'[preflight] torch={torch.__version__} safetensors={safetensors.__version__}')"
UT="$(cd "${HERE_DIR}" && "${PY_BIN}" -B -m unittest test_t036 2>&1 | tail -n 3 | tr '\n' ' ')"
echo "[preflight] unittests: ${UT}"
case "${UT}" in *OK*) ;; *) echo "status: T036_A2SPEC_UNITTEST_FAILED"; echo "rc: 1"; echo "calls: 0"; echo "failures: 1"; exit 1 ;; esac

if pgrep -f "stage4_routea2_formal" >/dev/null 2>&1; then
  echo "status: T036_A2SPEC_T035_STILL_RUNNING"; echo "rc: 2"; echo "calls: 0"; echo "failures: 0"; exit 2
fi

cd "${HERE_DIR}"
exec "${PY_BIN}" -B a2_spectrum.py --pro5000-base "${BASE}" --run-dir "${RUN_DIR}" --threads 4 ${EXTRA[@]+"${EXTRA[@]}"}
