#!/usr/bin/env bash
set -euo pipefail

# T-070 Stage 1 RQ3b 0-GPU, 0-model-call CPU supplement (Inbox #6 item 1).
# Does NOT touch GPU, does NOT modify v7 outputs, outputs aggregate statistics only.
export CUDA_VISIBLE_DEVICES=""
BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
CODE_ROOT="$(pwd)"
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"

PY_EXE="${BASE}/envs/pro5000-fast/bin/python"
if [[ ! -x "${PY_EXE}" ]]; then
  PY_EXE="python3"
fi

FULL_DIR="${BASE}/runs/t070_csbsp_supplement_v1/stage1/full"
OUT_JSON="${BASE}/runs/t070_csbsp_supplement_v1/stage1/rq3b_cpu_summary.json"

nice -n 19 "${PY_EXE}" -B -m training.t070_csbsp_supplement.rq3b_stage1_supplement \
  --full-dir "${FULL_DIR}" \
  --out-json "${OUT_JSON}"
