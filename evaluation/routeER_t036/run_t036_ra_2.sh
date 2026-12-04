#!/usr/bin/env bash
# T-036 RA-2 entry (card v3, inbox #14; Pro 5000, GPUs from --gpus only):
#  0. read-only CPU check: the extra checkpoint tensor vs lm_head / embed_tokens (not part of the gate).
#  1. dev dialogues DR (route A tutor) and D1 (repro-A tutor), caliber = D2 of A2-2 (T-038 kit headroom_runner).
#  2. fidelity KL(route A || base + LoRA_r) on DR's tutor tokens, r32/128/512, plus base + r32 + embedding delta.
#  3. gate numbers (card RA-2 item 4) and the side-by-side table with D2; reported, not decided.
# The vLLM mount check is RA-2b (run_t036_a2_2b.sh), started separately on its own GPU.
#   run_t036_ra_2.sh --run-dir <dir> --t038-kit <dir> --ra-lora-dir <RA-1 shm dir> --d2-dir <A2-2 devsim/D2> --gpus 0,1,... [--mode smoke]
#   run_t036_ra_2.sh --status <dir>
set -euo pipefail

HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_BIN="${ENV_DIR}/bin/python"
RA_RUN="${BASE}/runs/t026_stage3_formal_20261126_140508"

if [ "${1:-}" = "--status" ]; then
  RD="${2:?missing run dir}"
  if [ -f "${RD}/run.pid" ] && kill -0 "$(cat "${RD}/run.pid")" 2>/dev/null; then echo "state=RUNNING"; else echo "state=EXITED"; fi
  grep -hE '^\[(preflight|tied|servers|condition|t038:C[0-9]|t038_gpu|fidelity|fatal)\]' "${RD}/ra_2.log" 2>/dev/null | cut -c1-260 | tail -n 8 || true
  grep -E '^(status|rc|all_three_met|smallest_passing_rank|gate_.*|extra_read_only):' "${RD}/ra_2.log" 2>/dev/null | cut -c1-400 | tail -n 12 || true
  exit 0
fi

RUN_DIR="" T038_KIT="" LORA="" D2_DIR="" GPUS="" MODE="full"
while [ $# -gt 0 ]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --t038-kit) T038_KIT="$2"; shift 2 ;;
    --ra-lora-dir) LORA="$2"; shift 2 ;;
    --d2-dir) D2_DIR="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
[ -n "${RUN_DIR}" ] && [ -n "${T038_KIT}" ] && [ -n "${LORA}" ] && [ -n "${D2_DIR}" ] && [ -n "${GPUS}" ] || { echo "usage: see header" >&2; exit 2; }

source "${HERE_DIR}/t036_gpu_env.sh"

cd "${HERE_DIR}"
nice -n 19 "${PY_BIN}" -B ra_tied_check.py --ckpt-step "${RA_RUN}/checkpoints/global_step_100" \
  --export-dir "${RA_RUN}/exports/step_100" --out "${RUN_DIR}/ra_tied_check.json" || echo "[tied] check failed (reported, not blocking)"

set +e
"${PY_BIN}" -B a2_dev_sim.py --pro5000-base "${BASE}" --t038-kit "${T038_KIT}" --run-dir "${RUN_DIR}/devsim" \
  --conditions DR,D1 --mode "${MODE}" --gpus "${GPUS}"
RC=$?
set -e
[ "${RC}" -eq 0 ] || exit "${RC}"
MAXD=0
[ "${MODE}" = "smoke" ] && MAXD=5
set +e
"${PY_BIN}" -B a2_fidelity.py --pro5000-base "${BASE}" --a2-dir "${RA_RUN}/exports/step_100" \
  --ref-sha-file "${RA_RUN}/export_step100_sha256.txt" --adapters "${LORA}" --emb-variant-rank 32 --skip-vllm \
  --transcripts "${RUN_DIR}/devsim/t036_transcripts/DR.jsonl" --run-dir "${RUN_DIR}/fidelity" \
  --gpus "${GPUS}" --models-per-pass 2 --max-dialogues "${MAXD}"
RC=$?
set -e
[ "${RC}" -eq 0 ] || exit "${RC}"
exec "${PY_BIN}" -B a2_tools.py ra-gate --cond "DR=${RUN_DIR}/devsim/DR" --cond "D1=${RUN_DIR}/devsim/D1" --cond "D2=${D2_DIR}" \
  --fidelity "${RUN_DIR}/fidelity/a2_fidelity_summary.json" --out "${RUN_DIR}/ra_gate.json"
