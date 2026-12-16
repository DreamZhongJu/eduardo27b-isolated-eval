#!/usr/bin/env bash
set -euo pipefail

# T-070 Stage 1 entrypoint (Dev-100, 8 GPUs: Table 5 4 arms + A6 matched + Echo + 3 post-test modes).
# Gated behind Stage 0 dual review & approval.
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${BASE}/runs/t070_csbsp_supplement_v1/stage1"
mkdir -p "${RUN_DIR}"
chmod 700 "${RUN_DIR}"

python3 -m training.t070_csbsp_supplement.stage1_runner \
  --run-dir "${RUN_DIR}" \
  --dev100-path "${BASE}/runs/t051_cs_bsp_dev100_v1/dataset_dev100.json" \
  --pretest-path "${BASE}/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl" \
  "$@"
