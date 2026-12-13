#!/usr/bin/env bash
# T-065 Stage 2 runner (Pro 5000, 8 GPUs): preflight / dry-run / wait / smoke-only / full.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_FILE="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
PY_EXE="${PRO5000_PY:-${BASE}/envs/pro5000-fast/bin/python}"
T053_CODE_ROOT="${T065_T053_CODE_ROOT:-${BASE}/code/t053_code_v5}"
RUN_DIR="${T065_RUN_DIR:-${BASE}/runs/t065_explainer_rl_v1}"

VAL_PARQUET="${T065_VAL_PARQUET:-${BASE}/data/routeA2_t035/val.parquet}"
REF_SOLUTIONS_DEV="${T065_REF_SOLUTIONS_DEV:-${BASE}/runs/t042_smoke_run2/selfsolve/ref_solutions.jsonl}"
AUTHOR_LOOKUP_DEV="${T065_AUTHOR_LOOKUP_DEV:-${BASE}/runs/t042_method_split_dev94/author_transfer_lookup.json}"
T053_SFT="${T065_T053_SFT:-${BASE}/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl}"

export PYTHONPATH="${T053_CODE_ROOT}:${CODE_ROOT}:${BASE}/source/EduardoRL"

MODE="full"
WAIT_FOR_GPUS=0
SMOKE_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --preflight-only) MODE="preflight" ;;
    --dry-run) MODE="dry_run" ;;
    --wait-for-gpus) WAIT_FOR_GPUS=1 ;;
    --smoke-only) SMOKE_ONLY=1 ;;
    --after-wait) WAIT_FOR_GPUS=0 ;;
  esac
done

mkdir -p "${RUN_DIR}"

if [[ "${MODE}" == "preflight" ]]; then
  "${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage2 \
    --val-parquet "${VAL_PARQUET}" \
    --ref-solutions-dev "${REF_SOLUTIONS_DEV}" \
    --author-lookup-dev "${AUTHOR_LOOKUP_DEV}" \
    --t053-sft "${T053_SFT}" \
    --run-dir "${RUN_DIR}" \
    --preflight-only
  exit 0
fi

if [[ "${MODE}" == "dry_run" ]]; then
  "${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage2 \
    --val-parquet "${VAL_PARQUET}" \
    --ref-solutions-dev "${REF_SOLUTIONS_DEV}" \
    --author-lookup-dev "${AUTHOR_LOOKUP_DEV}" \
    --t053-sft "${T053_SFT}" \
    --run-dir "${RUN_DIR}" \
    --base-dir "${BASE}" \
    --smoke-problems "$([[ ${SMOKE_ONLY} -eq 1 ]] && echo 3 || echo 0)" \
    --dry-run
  exit 0
fi

if [[ "${WAIT_FOR_GPUS}" -eq 1 ]]; then
  "${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage2 \
    --val-parquet "${VAL_PARQUET}" \
    --ref-solutions-dev "${REF_SOLUTIONS_DEV}" \
    --author-lookup-dev "${AUTHOR_LOOKUP_DEV}" \
    --t053-sft "${T053_SFT}" \
    --run-dir "${RUN_DIR}" \
    --preflight-only
  AFTER_FLAG=""
  if [[ "${SMOKE_ONLY}" -eq 1 ]]; then
    AFTER_FLAG="--smoke-only"
  fi
  setsid nohup bash -c "set -euo pipefail; echo \$\$ > '${RUN_DIR}/wait_stage2.lock'; trap 'rm -f ${RUN_DIR}/wait_stage2.lock' EXIT; '${PY_EXE}' -B -m training.t064_same_batch_sft.t064_wait --wait-log '${RUN_DIR}/wait_stage2.log'; exec bash '${SCRIPT_FILE}' --after-wait ${AFTER_FLAG}" \
    >> "${RUN_DIR}/wait_stage2.log" 2>&1 < /dev/null &
  echo "status: T065_STAGE2_WAIT_ARMED pid=$! smoke_only=${SMOKE_ONLY}"
  exit 0
fi

"${PY_EXE}" -B -m training.t065_explainer_rl.t065_stage2 \
  --val-parquet "${VAL_PARQUET}" \
  --ref-solutions-dev "${REF_SOLUTIONS_DEV}" \
  --author-lookup-dev "${AUTHOR_LOOKUP_DEV}" \
  --t053-sft "${T053_SFT}" \
  --run-dir "${RUN_DIR}" \
  --base-dir "${BASE}" \
  --smoke-problems "$([[ ${SMOKE_ONLY} -eq 1 ]] && echo 3 || echo 0)" \
  2>&1 | tee -a "${RUN_DIR}/stage2.log"
