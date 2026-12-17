#!/usr/bin/env bash
# T-065 Stage 1 runner (Pro 5000, 8 GPUs):
#   --preflight-only : 0-GPU input/prompt/package check
#   --dry-run        : print GPU allocation, servers, and training commands (0-GPU)
#   --smoke-only     : run 3-problem smoke and STOP (can combine with --wait-for-gpus)
#   --wait-for-gpus  : wait until 8 GPUs < 500 MiB for 10 consecutive minutes, then run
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

MODE="full"
WAIT_FOR_GPUS=0
SMOKE_ONLY=0
BACKGROUND=0
VERIFY_SAMPLE="${T065_VERIFY_CONCURRENT_SAMPLE:-0}"
MIN_QUOTA_FREE_GB="${T065_MIN_QUOTA_FREE_GB:-0}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --preflight-only) MODE="preflight"; shift ;;
    --dry-run) MODE="dry_run"; shift ;;
    --wait-for-gpus) WAIT_FOR_GPUS=1; shift ;;
    --smoke-only) SMOKE_ONLY=1; shift ;;
    --background) BACKGROUND=1; shift ;;
    --after-wait) WAIT_FOR_GPUS=0; shift ;;
    --verify-concurrent-sample) VERIFY_SAMPLE="$2"; shift 2 ;;
    --verify-concurrent-sample=*) VERIFY_SAMPLE="${1#*=}"; shift ;;
    --min-quota-free-gb) MIN_QUOTA_FREE_GB="$2"; shift 2 ;;
    --min-quota-free-gb=*) MIN_QUOTA_FREE_GB="${1#*=}"; shift ;;
    *) shift ;;
  esac
done

mkdir -p "${RUN_DIR}"

check_quota_if_enabled() {
  if [[ "${MIN_QUOTA_FREE_GB}" != "0" && "${MIN_QUOTA_FREE_GB}" != "0.0" ]]; then
    "${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage1 --check-quota-min-gb "${MIN_QUOTA_FREE_GB}"
  fi
}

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

if [[ "${MODE}" == "dry_run" ]]; then
  "${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage1 \
    --train-parquet "${TRAIN_PARQUET}" \
    --val-parquet "${VAL_PARQUET}" \
    --t041-matched "${T041_MATCHED}" \
    --dev500-ids "${DEV500_IDS}" \
    --run-dir "${RUN_DIR}" \
    --base-dir "${BASE}" \
    --smoke-problems "$([[ ${SMOKE_ONLY} -eq 1 ]] && echo 3 || echo 0)" \
    --dry-run
  exit 0
fi

if [[ "${WAIT_FOR_GPUS}" -eq 1 ]]; then
  check_quota_if_enabled
  "${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage1 \
    --train-parquet "${TRAIN_PARQUET}" \
    --val-parquet "${VAL_PARQUET}" \
    --t041-matched "${T041_MATCHED}" \
    --dev500-ids "${DEV500_IDS}" \
    --run-dir "${RUN_DIR}" \
    --preflight-only
  AFTER_FLAG=""
  if [[ "${SMOKE_ONLY}" -eq 1 ]]; then
    AFTER_FLAG="${AFTER_FLAG} --smoke-only"
  fi
  if [[ "${VERIFY_SAMPLE}" != "0" ]]; then
    AFTER_FLAG="${AFTER_FLAG} --verify-concurrent-sample ${VERIFY_SAMPLE}"
  fi
  if [[ "${MIN_QUOTA_FREE_GB}" != "0" && "${MIN_QUOTA_FREE_GB}" != "0.0" ]]; then
    AFTER_FLAG="${AFTER_FLAG} --min-quota-free-gb ${MIN_QUOTA_FREE_GB}"
  fi
  setsid nohup bash -c "set -euo pipefail; echo \$\$ > '${RUN_DIR}/wait_stage1.lock'; trap 'rm -f ${RUN_DIR}/wait_stage1.lock' EXIT; '${PY_EXE}' -B -m training.t064_same_batch_sft.t064_wait --wait-log '${RUN_DIR}/wait_stage1.log'; exec bash '${SCRIPT_FILE}' --after-wait ${AFTER_FLAG}" \
    >> "${RUN_DIR}/wait_stage1.log" 2>&1 < /dev/null &
  echo "status: T065_STAGE1_WAIT_ARMED pid=$! smoke_only=${SMOKE_ONLY} verify_sample=${VERIFY_SAMPLE} min_quota_gb=${MIN_QUOTA_FREE_GB}"
  exit 0
fi

if [[ "${SMOKE_ONLY}" -eq 1 ]]; then
  if [[ "${BACKGROUND}" -eq 1 ]]; then
    setsid nohup "${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage1 \
      --train-parquet "${TRAIN_PARQUET}" \
      --val-parquet "${VAL_PARQUET}" \
      --t041-matched "${T041_MATCHED}" \
      --dev500-ids "${DEV500_IDS}" \
      --run-dir "${RUN_DIR}/smoke" \
      --base-dir "${BASE}" \
      --smoke-problems 3 \
      >> "${RUN_DIR}/stage1_smoke.log" 2>&1 < /dev/null &
    echo "status: T065_STAGE1_SMOKE_BG_STARTED pid=$! log=${RUN_DIR}/stage1_smoke.log"
    exit 0
  fi
  "${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage1 \
    --train-parquet "${TRAIN_PARQUET}" \
    --val-parquet "${VAL_PARQUET}" \
    --t041-matched "${T041_MATCHED}" \
    --dev500-ids "${DEV500_IDS}" \
    --run-dir "${RUN_DIR}/smoke" \
    --base-dir "${BASE}" \
    --smoke-problems 3 \
    2>&1 | tee -a "${RUN_DIR}/stage1_smoke.log"
  exit 0
fi

check_quota_if_enabled
"${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage1 \
  --train-parquet "${TRAIN_PARQUET}" \
  --val-parquet "${VAL_PARQUET}" \
  --t041-matched "${T041_MATCHED}" \
  --dev500-ids "${DEV500_IDS}" \
  --run-dir "${RUN_DIR}" \
  --base-dir "${BASE}" \
  --smoke-problems 0 \
  --verify-concurrent-sample "${VERIFY_SAMPLE}" \
  2>&1 | tee -a "${RUN_DIR}/stage1_full.log"
