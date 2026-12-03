#!/usr/bin/env bash
# T-036 A2-3 entry (card v2, inbox #5; Pro 5000, GPUs from --gpus only): D0, D1, D3-D6 on the dev set with the
# same T-038 caliber as A2-2's D2 (reused via --reuse-spec), then the A2-3 rules (a2_tools decide).
# Merged tutors (D3-D6) live in /dev/shm only and are deleted after their condition.
#   run_t036_a2_3.sh --run-dir <dir> --t038-kit <dir> --a2-lora-dir <A2-1 shm dir> --rank <r> --gpus 0,1,...
#                    --reuse-spec <A2-2 run>/devsim/a2_conditions.json --blind-seed <A2-4 seed>
#                    [--conditions D0,D1,D3,D4,D5,D6] [--mode smoke]
#   run_t036_a2_3.sh --status <dir>
set -euo pipefail

HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_BIN="${ENV_DIR}/bin/python"

if [ "${1:-}" = "--status" ]; then
  RD="${2:?missing run dir}"
  if [ -f "${RD}/run.pid" ] && kill -0 "$(cat "${RD}/run.pid")" 2>/dev/null; then echo "state=RUNNING"; else echo "state=EXITED"; fi
  grep -hE '^\[(preflight|blind_sample|servers|merge|condition|t038:C[0-9]|t038_gpu|fatal)\]' "${RD}/a2_3.log" 2>/dev/null | cut -c1-240 | tail -n 6 || true
  grep -E '^(status|rc):' "${RD}/a2_3.log" | tail -n 4 || true
  exit 0
fi

RUN_DIR="" T038_KIT="" LORA="" GPUS="" RANK="" REUSE="" SEED="" CONDS="D0,D1,D3,D4,D5,D6" MODE="full"
while [ $# -gt 0 ]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --t038-kit) T038_KIT="$2"; shift 2 ;;
    --a2-lora-dir) LORA="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --rank) RANK="$2"; shift 2 ;;
    --reuse-spec) REUSE="$2"; shift 2 ;;
    --blind-seed) SEED="$2"; shift 2 ;;
    --conditions) CONDS="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
[ -n "${RUN_DIR}" ] && [ -n "${T038_KIT}" ] && [ -n "${LORA}" ] && [ -n "${GPUS}" ] && [ -n "${RANK}" ] && [ -n "${REUSE}" ] && [ -n "${SEED}" ] \
  || { echo "usage: see header" >&2; exit 2; }

source "${HERE_DIR}/t036_gpu_env.sh"

cd "${HERE_DIR}"
set +e
"${PY_BIN}" -B a2_dev_sim.py --pro5000-base "${BASE}" --t038-kit "${T038_KIT}" --run-dir "${RUN_DIR}/devsim" \
  --conditions "${CONDS}" --rank "${RANK}" --a2-lora-dir "${LORA}" --reuse-spec "${REUSE}" --blind-seed "${SEED}" --mode "${MODE}" --gpus "${GPUS}"
RC=$?
set -e
[ "${RC}" -eq 0 ] || exit "${RC}"
echo "==== T036 A2 DECIDE ===="
for M in gw_teach_ok gw_all g_simple; do
  echo "metric_block: ${M}"
  "${PY_BIN}" -B a2_tools.py decide --spec "${RUN_DIR}/devsim/a2_conditions.json" --metric "${M}" --out "${RUN_DIR}/decide_${M}.json"
done
