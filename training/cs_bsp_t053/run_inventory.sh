#!/usr/bin/env bash
# T-053 inventory (CPU only, 0 GPU, aggregate output only).
set -euo pipefail
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
PY_EXE="${PRO5000_PY:-${BASE}/envs/pro5000-fast/bin/python}"
RUN_DIR="${T053_RUN_DIR:-${BASE}/runs/t053_cs_bsp_27b_v1}"
TRAIN="${T053_TRAIN_JSONL:-${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl}"
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${TRAIN}" in *author494*|*t021_bundle*|*t049_test*) echo "ERROR forbidden path"; exit 2;; esac
[ -f "${TRAIN}" ] || { echo "ERROR missing ${TRAIN}"; echo "status: FAILED"; echo "rc: 2"; exit 2; }
mkdir -p "${RUN_DIR}/inventory" "${RUN_DIR}/logs"
LOG="${RUN_DIR}/logs/inventory.log"
export PYTHONPATH="${CODE_ROOT}"
set +e
CUDA_VISIBLE_DEVICES="" nice -n 19 "${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t053/inventory_cli.py" \
  --train-jsonl "${TRAIN}" --out-json "${RUN_DIR}/inventory/inventory_summary.json" >"${LOG}" 2>&1
RC=$?
set -e
echo "inventory_rc: ${RC}"
grep -E '^(status|rc|calls|failures|sft_problems_covered|sft_mid_hard_share|dpo_pairs|line2_sft_pass|line2_dpo_pass):' "${LOG}" || tail -n 20 "${LOG}"
echo "log: ${LOG}"
exit "${RC}"
