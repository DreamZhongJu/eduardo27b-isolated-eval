#!/usr/bin/env bash
# T-081 Stage 0 real-data CPU preflight on Pro 5000 (Inbox #9 Item 4).
# 0 GPU, 0 model calls, strictly read-only on input data, prints counts/hashes ONLY (zero plaintext).
# Supports --run-dir override for intermediate files.
set -euo pipefail

RUN_DIR_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --run-dir) RUN_DIR_ARG="${2:-}"; shift 2;;
    *) echo "ERROR unknown arg: $1" >&2; exit 2;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
SHM="${T081_SHM_ROOT:-/dev/shm/zhujie_a_group}"
RUN_DIR="${RUN_DIR_ARG:-${T081_RUN_DIR:-${SHM}/t081_stage0_preflight}}"

for p in "${RUN_DIR}"; do
  case "${p}" in *author494*|*t021_bundle*|*t049_test*|*t056_test*) echo "ERROR forbidden test path: ${p}"; exit 2;; esac
done

umask 077
mkdir -p "${RUN_DIR}"
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_DISABLE_TELEMETRY=1

"${PY_EXE}" -m training.t081_rft_r2.pro5000_cpu_preflight \
  --base "${BASE}" \
  --shm-root "${SHM}" \
  --run-dir "${RUN_DIR}"
