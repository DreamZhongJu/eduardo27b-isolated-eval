#!/usr/bin/env bash
set -euo pipefail

# T-070 Stage 0 (0 GPU, pure CPU): unit tests + Dev-100 provenance audit on existing T-053 dialogues.
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${BASE}/runs/t070_csbsp_supplement_v1/stage0"
mkdir -p "${RUN_DIR}"
chmod 700 "${RUN_DIR}"

echo "[t070_stage0] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[t070_stage0] running_unit_tests..."
python3 -m unittest -v training.t070_csbsp_supplement.test_t070_stage0

T053_DIR="${BASE}/runs/t053_cs_bsp_27b_v1"
ARGS=()
for cand in \
  "${T053_DIR}/stage1_eval/transcripts/dev100_27b_eval.jsonl" \
  "${T053_DIR}/stage3_eval/transcripts/dev100_27b_eval.jsonl"; do
  if [[ -f "${cand}" ]]; then
    ARGS+=(--transcript-jsonl "${cand}")
  fi
done

if [[ ${#ARGS[@]} -eq 0 ]]; then
  echo "status: T070_STAGE0_MISSING_T053_DEV100"
  echo "rc: 2"
  exit 2
fi

DEV100_PROB_CAND="${BASE}/runs/t051_cs_bsp_dev100_v1/dataset_dev100.json"
PROB_ARGS=()
if [[ -f "${DEV100_PROB_CAND}" ]]; then
  PROB_ARGS=(--dev100-problems "${DEV100_PROB_CAND}")
fi

nice -n 19 python3 -m training.t070_csbsp_supplement.dev100_provenance_audit \
  "${ARGS[@]}" \
  "${PROB_ARGS[@]}" \
  --out-json "${RUN_DIR}/dev100_provenance_summary.json"

echo "[t070_stage0] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
