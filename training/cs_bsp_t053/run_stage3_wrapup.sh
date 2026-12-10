#!/usr/bin/env bash
# T-053 Stage 3 wrapup (Inbox item 8B): pure CPU, 0 GPU, ~2-3 min.
#   1. Check persistent /data copy of Qwen3.6-27B & verify SHA-256 (never copies 54G).
#   2. Backup sft_best_adapter -> runs/t053_cs_bsp_27b_v1/sft_best_adapter_backup/ with SHA256SUMS
#      + persist val_347_ids.json & training config metadata on /data.
#   3. Re-merge on CPU from /data backup + /data base -> /dev/shm/.../t053_work/remerge_check/
#      and compare per-shard SHA-256 against existing cs_bsp_27b_sft_merged/.
#      Delete remerge_check/ only if every shard matches; never delete cs_bsp_27b_sft_merged/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T053_RUN_DIR:-${BASE}/runs/t053_cs_bsp_27b_v1}"
SHM_WORK="${T053_SHM_WORK_DIR:-/dev/shm/zhujie_a_group/t053_work}"

umask 077
mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/wrapup"
LOG="${RUN_DIR}/logs/stage3_wrapup.log"
exec > >(tee -a "${LOG}") 2>&1

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"

echo "[t053_wrapup] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) gpus=0"
echo "restate: T-053 card v1, inbox read to item 8: 0 GPU pure CPU, backup sft_best_adapter & verify bit-exact re-merge"
df -h /data /dev/shm | awk 'NR==1||NR==2||NR==3'

echo "== wrapup_unit_tests (0 GPU) =="
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.cs_bsp_t053.test_cs_bsp_t053_wrapup

echo "== wrapup_execute (0 GPU) =="
set +e
CUDA_VISIBLE_DEVICES="" nice -n 10 "${PY_EXE}" -B "${SCRIPT_DIR}/stage3_wrapup_backup.py" \
  --base-root "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --shm-work-dir "${SHM_WORK}" \
  --out-json "${RUN_DIR}/wrapup/wrapup_report.json"
RC=$?
set -e

if [[ -f "${RUN_DIR}/sft_best_adapter_backup/SHA256SUMS" ]]; then
  echo "=== ADAPTER_BACKUP_SHA256SUMS ==="
  cat "${RUN_DIR}/sft_best_adapter_backup/SHA256SUMS"
fi
df -h /data /dev/shm | awk 'NR==1||NR==2||NR==3'
du -sh "${RUN_DIR}/sft_best_adapter_backup" "${SHM_WORK}/"* 2>/dev/null || true
exit "${RC}"
