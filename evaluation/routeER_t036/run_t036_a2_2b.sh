#!/usr/bin/env bash
# T-036 A2-2b entry (inbox #11 item 2; Pro 5000, 1 GPU from --gpus, no student / judge): vLLM plugged LoRA vs
# merged vs an HF fp32 reference, base and repro-A, rank-32 adapter, alpha 1.0.  Can run next to A2-3.
#   run_t036_a2_2b.sh --run-dir <dir> --a2-lora-dir <A2-1 shm dir> --gpus 7 [--rank 32]
#   run_t036_a2_2b.sh --status <dir>
set -euo pipefail

HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_BIN="${ENV_DIR}/bin/python"

if [ "${1:-}" = "--status" ]; then
  RD="${2:?missing run dir}"
  if [ -f "${RD}/run.pid" ] && kill -0 "$(cat "${RD}/run.pid")" 2>/dev/null; then echo "state=RUNNING"; else echo "state=EXITED"; fi
  grep -hE '^\[(preflight|diag|mount|fatal)\]' "${RD}/a2_2b.log" 2>/dev/null | cut -c1-300 | tail -n 8 || true
  grep -E '^(status|rc):' "${RD}/a2_2b.log" 2>/dev/null | tail -n 2 || true
  exit 0
fi

RUN_DIR="" LORA="" GPUS="" RANK="32" T038_KIT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --a2-lora-dir) LORA="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --rank) RANK="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
[ -n "${RUN_DIR}" ] && [ -n "${LORA}" ] && [ -n "${GPUS}" ] || { echo "usage: see header" >&2; exit 2; }

source "${HERE_DIR}/t036_gpu_env.sh"

cd "${HERE_DIR}"
exec "${PY_BIN}" -B a2_mount_diag.py --pro5000-base "${BASE}" --adapters "${LORA}" --rank "${RANK}" \
  --run-dir "${RUN_DIR}" --gpus "${GPUS}"
