#!/usr/bin/env bash
set -euo pipefail

# T-070 Stage 2 entrypoint (Test-500, 8 GPUs: 7 arms same-batch + A7/A1 source-masked post-test).
# Gated behind Stage 1 dual review & explicit user approval (--confirm-stage2-approved).
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${BASE}/runs/t070_csbsp_supplement_v1/stage2"
mkdir -p "${RUN_DIR}"
chmod 700 "${RUN_DIR}"

python3 -m training.t070_csbsp_supplement.stage2_runner \
  --run-dir "${RUN_DIR}" \
  "$@"
