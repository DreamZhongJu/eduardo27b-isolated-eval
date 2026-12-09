#!/usr/bin/env bash
# T-053 pure-CPU precheck (0 GPU, no vLLM): imports + unit tests, template probe, inventory re-run.
set -euo pipefail
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
PY_EXE="${PRO5000_PY:-${BASE}/envs/pro5000-fast/bin/python}"
RUN_DIR="${T053_RUN_DIR:-${BASE}/runs/t053_cs_bsp_27b_v1}"
TRAIN="${T053_TRAIN_JSONL:-${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl}"
QWEN_DIR="${T053_QWEN_DIR:-/dev/shm/zhujie_a_group/Qwen3.6-27B}"
EDUARDO_DIR="${T053_EDUARDO_DIR:-/dev/shm/zhujie_a_group/Eduardo-27b-3bbf17e}"
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${TRAIN}" in *author494*|*t021_bundle*|*t049_test*) echo "ERROR forbidden path"; exit 2;; esac
[ -f "${TRAIN}" ] || { echo "ERROR missing ${TRAIN}"; echo "status: FAILED"; echo "rc: 2"; exit 2; }
mkdir -p "${RUN_DIR}/precheck" "${RUN_DIR}/logs"
LOG="${RUN_DIR}/logs/precheck.log"
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
unset CUDA_VISIBLE_DEVICES || true
set +e
CUDA_VISIBLE_DEVICES="" nice -n 19 "${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t053/precheck_cli.py" \
  --train-jsonl "${TRAIN}" \
  --out-json "${RUN_DIR}/precheck/precheck_report.json" \
  --qwen-dir "${QWEN_DIR}" \
  --eduardo-dir "${EDUARDO_DIR}" >"${LOG}" 2>&1
RC=$?
set -e
echo "precheck_rc: ${RC}"
grep -E '^(status|rc|calls|failures|failed_steps|import_|tests_|dpo_gradient_test_skipped|probe_|inv_|report)' "${LOG}" || tail -n 30 "${LOG}"
echo "log: ${LOG}"
exit "${RC}"
