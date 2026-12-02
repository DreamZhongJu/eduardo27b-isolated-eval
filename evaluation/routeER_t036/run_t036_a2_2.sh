#!/usr/bin/env bash
# T-036 A2-2 entry (card v2, inbox #5; Pro 5000, GPUs from --gpus only, after T-035 has released its GPUs):
#  1. A-2 dev dialogues = D2 (T-038 caliber: 100 dev problems x 4, token continuation, T-035 student, post-test with
#     omit_teacher_turns, both 27B gates), run through T-038's own runner; also usable as T-038's C2.
#  2. fidelity KL(A-2 || base + LoRA_r) on those dialogues and the vLLM mount check (1 GPU).
#   run_t036_a2_2.sh --run-dir <dir> --t038-kit <dir> --a2-lora-dir <A2-1 shm dir> --gpus 0,1,...  [--mode smoke]
#   run_t036_a2_2.sh --status <dir>
set -euo pipefail

HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_BIN="${ENV_DIR}/bin/python"

if [ "${1:-}" = "--status" ]; then
  RD="${2:?missing run dir}"
  if [ -f "${RD}/run.pid" ] && kill -0 "$(cat "${RD}/run.pid")" 2>/dev/null; then echo "state=RUNNING"; else echo "state=EXITED"; fi
  grep -hE '^\[(preflight|servers|merge|condition|t038:C[0-9]|t038_gpu|fidelity|vllm|fatal)\]' "${RD}/a2_2.log" 2>/dev/null | cut -c1-240 | tail -n 6 || true
  grep -E '^(status|rc):' "${RD}/a2_2.log" | tail -n 4 || true
  exit 0
fi

RUN_DIR="" T038_KIT="" LORA="" GPUS="" MODE="full"
while [ $# -gt 0 ]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --t038-kit) T038_KIT="$2"; shift 2 ;;
    --a2-lora-dir) LORA="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
[ -n "${RUN_DIR}" ] && [ -n "${T038_KIT}" ] && [ -n "${LORA}" ] && [ -n "${GPUS}" ] || { echo "usage: see header" >&2; exit 2; }

source "${HERE_DIR}/t036_gpu_env.sh"

cd "${HERE_DIR}"
set +e
"${PY_BIN}" -B a2_dev_sim.py --pro5000-base "${BASE}" --t038-kit "${T038_KIT}" --run-dir "${RUN_DIR}/devsim" \
  --conditions D2 --mode "${MODE}" --gpus "${GPUS}"
RC=$?
set -e
[ "${RC}" -eq 0 ] || exit "${RC}"
MAXD=0
[ "${MODE}" = "smoke" ] && MAXD=5
exec "${PY_BIN}" -B a2_fidelity.py --pro5000-base "${BASE}" --adapters "${LORA}" \
  --transcripts "${RUN_DIR}/devsim/t036_transcripts/D2.jsonl" --run-dir "${RUN_DIR}/fidelity" \
  --gpus "${GPUS}" --models-per-pass 2 --max-dialogues "${MAXD}"
