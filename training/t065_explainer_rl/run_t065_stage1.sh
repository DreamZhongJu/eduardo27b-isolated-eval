#!/usr/bin/env bash
# T-065 Stage 1 runner (Pro 5000, 8 GPUs): preflight -> wait (optional) -> smoke (3 problems) -> RFT.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_FILE="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
PY_EXE="${PRO5000_PY:-${BASE}/envs/pro5000-fast/bin/python}"
T053_CODE_ROOT="${T065_T053_CODE_ROOT:-${BASE}/code/t053_code_v5}"
RUN_DIR="${T065_RUN_DIR:-${BASE}/runs/t065_explainer_rl_v1}"

TRAIN_PARQUET="${T065_TRAIN_PARQUET:-${BASE}/data/routeA2_t035/train.parquet}"
VAL_PARQUET="${T065_VAL_PARQUET:-${BASE}/data/routeA2_t035/val.parquet}"
T041_MATCHED="${T065_T041_MATCHED:-${BASE}/runs/t041_overlap_20261205_v1/matched_ids_private.json}"
DEV500_IDS="${T065_DEV500_IDS:-${BASE}/runs/t054_w2_inventory_v1/dev500_ids.jsonl}"

export PYTHONPATH="${T053_CODE_ROOT}:${CODE_ROOT}:${BASE}/source/EduardoRL"

MODE="run"
for arg in "$@"; do
  case "$arg" in
    --preflight-only) MODE="preflight" ;;
    --wait-for-gpus) MODE="wait" ;;
    --after-wait) MODE="after_wait" ;;
  esac
done

mkdir -p "${RUN_DIR}"

if [[ "${MODE}" == "preflight" ]]; then
  "${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage1 \
    --train-parquet "${TRAIN_PARQUET}" \
    --val-parquet "${VAL_PARQUET}" \
    --t041-matched "${T041_MATCHED}" \
    --dev500-ids "${DEV500_IDS}" \
    --run-dir "${RUN_DIR}" \
    --preflight-only
  exit 0
fi

if [[ "${MODE}" == "wait" ]]; then
  "${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage1 \
    --train-parquet "${TRAIN_PARQUET}" \
    --val-parquet "${VAL_PARQUET}" \
    --t041-matched "${T041_MATCHED}" \
    --dev500-ids "${DEV500_IDS}" \
    --run-dir "${RUN_DIR}" \
    --preflight-only
  setsid nohup "${PY_EXE}" -B -m training.t064_same_batch_sft.t064_wait \
    --log "${RUN_DIR}/wait_stage1.log" \
    --lock "${RUN_DIR}/wait_stage1.lock" \
    --then "${SCRIPT_FILE} --after-wait" \
    > /dev/null 2>&1 < /dev/null &
  echo "status: T065_STAGE1_WAIT_ARMED pid=$!"
  exit 0
fi

# Auto 3-problem smoke before full run
"${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage1 \
  --train-parquet "${TRAIN_PARQUET}" \
  --val-parquet "${VAL_PARQUET}" \
  --t041-matched "${T041_MATCHED}" \
  --dev500-ids "${DEV500_IDS}" \
  --run-dir "${RUN_DIR}/smoke" \
  --smoke-problems 3

"${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage1 \
  --train-parquet "${TRAIN_PARQUET}" \
  --val-parquet "${VAL_PARQUET}" \
  --t041-matched "${T041_MATCHED}" \
  --dev500-ids "${DEV500_IDS}" \
  --run-dir "${RUN_DIR}" \
  --smoke-problems 0
