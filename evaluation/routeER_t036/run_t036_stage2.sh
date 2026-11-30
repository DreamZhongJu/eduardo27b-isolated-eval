#!/usr/bin/env bash
# T-036 stage 2 entry (Pro 5000, 1 free GPU): LoRA factors + fidelity + vLLM LoRA check.
#   run_t036_stage2.sh --run-dir <dir> [--dialogue-dir <dir>] [--gpu N] [...]   (under nohup)
#   run_t036_stage2.sh --status <dir>
set -euo pipefail

HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_BIN="${ENV_DIR}/bin/python"

if [ "${1:-}" = "--status" ]; then
  RD="${2:?missing run dir}"
  if [ -f "${RD}/stage2.pid" ] && kill -0 "$(cat "${RD}/stage2.pid")" 2>/dev/null; then echo "state=RUNNING pid=$(cat "${RD}/stage2.pid")"; else echo "state=EXITED"; fi
  grep -E '^\[(preflight|factors|fidelity|vllm|fatal)\]' "${RD}/stage2.log" | cut -c1-240 | tail -n 6 || true
  grep -E '^(status|rc|calls|failures|fidelity_r[0-9]+|selected_ranks):' "${RD}/stage2.log" || true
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
echo $$ > "${RUN_DIR}/stage2.pid"

unset LD_LIBRARY_PATH HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy GEMINI_API_KEY || true
export LD_LIBRARY_PATH="${ENV_DIR}/lib"
export PATH="${ENV_DIR}/bin:${PATH}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf" VLLM_CACHE_ROOT="${BASE}/cache/vllm"

echo "[preflight] kit=${HERE_DIR} sha256sums_ok=$(cd "${HERE_DIR}" && sha256sum -c --quiet SHA256SUMS >/dev/null 2>&1 && echo yes || echo NO) data_free_gb=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)"
"${PY_BIN}" -c "import torch, transformers, vllm; print(f'[preflight] torch={torch.__version__} transformers={transformers.__version__} vllm={vllm.__version__}')"
UT="$(cd "${HERE_DIR}" && CUDA_VISIBLE_DEVICES="" "${PY_BIN}" -B -m unittest test_t036 2>&1 | tail -n 3 | tr '\n' ' ')"
echo "[preflight] unittests: ${UT}"
case "${UT}" in *OK*) ;; *) echo "status: T036_STAGE2_UNITTEST_FAILED"; echo "rc: 1"; echo "calls: 0"; echo "failures: 1"; exit 1 ;; esac

cd "${HERE_DIR}"
exec "${PY_BIN}" -B stage2_fidelity.py --pro5000-base "${BASE}" --run-dir "${RUN_DIR}" ${EXTRA[@]+"${EXTRA[@]}"}
