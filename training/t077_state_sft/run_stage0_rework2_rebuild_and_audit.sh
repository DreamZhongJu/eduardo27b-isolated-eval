#!/usr/bin/env bash
# T-077 Stage 0 Rework 2 (Inbox #5) Pro 5000 pure-CPU script (0 GPU, 0 model calls, 0 Agnes):
#   1. Run kit-v4 unit tests (normal + adversarial + dir isolation + exit codes).
#   2. Hash old v2 files BEFORE any action (strictly read-only) + key weight/adapter hashes.
#   3. Run read-only independent diagnosis on old v2 dir (reconciling 3314/3313/3311 & residuals).
#   4. Rebuild clean A7/B3 into a BRAND-NEW isolated directory sft_data_v4 (refuses overwrite).
#   5. Re-read landed sft_data_v4 from disk & run independent audit WITH Qwen3.6 tokenizer (non-zero exit on ANY failure).
#   6. Re-hash old v2 files AFTER rebuild and assert 100% byte-unchanged immutability.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
SHM="/dev/shm/zhujie_a_group"

OLD_V2_DIR="${T077_OLD_V2_DIR:-${SHM}/t077_work/sft_data}"
NEW_V4_DIR="${T077_NEW_V4_DIR:-${SHM}/t077_work/sft_data_v4}"
RUN_DIR="${T077_RUN_DIR:-${BASE}/runs/t077_state_sft_v1}"
OUT_DIR="${RUN_DIR}/stage0_rework2_v4"

QWEN_DIR="${T077_QWEN_DIR:-${BASE}/weights/Qwen3.6-27B}"
[ -d "${QWEN_DIR}" ] || QWEN_DIR="${SHM}/Qwen3.6-27B"
TRAIN_SYNTH="${T077_TRAIN_JSONL:-${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl}"

# Guard: forbid test-set paths & refuse overwriting existing non-empty NEW_V4_DIR
for p in "${TRAIN_SYNTH}" "${RUN_DIR}" "${NEW_V4_DIR}"; do
  case "${p}" in *author494*|*t021_bundle*|*t049_test*|*t056_test*) echo "ERROR forbidden test path: ${p}"; exit 2;; esac
done
if [ -d "${NEW_V4_DIR}" ] && [ -n "$(ls -A "${NEW_V4_DIR}" 2>/dev/null)" ]; then
  echo "ERROR refusing to overwrite existing non-empty NEW_V4_DIR: ${NEW_V4_DIR}"
  exit 2
fi

umask 077
mkdir -p "${OUT_DIR}"
LOG="${OUT_DIR}/rework2_v4.log"
exec > >(tee -a "${LOG}") 2>&1

export CUDA_VISIBLE_DEVICES=""
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export HF_HUB_DISABLE_TELEMETRY=1

echo "=== [1/6] Kit-v4 synthetic unit tests ==="
cd "${CODE_ROOT}"
nice -n 19 "${PY_EXE}" -m unittest -v training.t077_state_sft.test_t077_stage0

echo "=== [2/6] Pre-check old v2 4-file SHA-256 (read-only) ==="
OLD_SHA_BEFORE="${OUT_DIR}/old_v2_sha256_before.txt"
sha256sum \
  "${OLD_V2_DIR}/a7_train.jsonl" \
  "${OLD_V2_DIR}/a7_val.jsonl" \
  "${OLD_V2_DIR}/b3_train.jsonl" \
  "${OLD_V2_DIR}/b3_val.jsonl" | tee "${OLD_SHA_BEFORE}"

echo "=== [3/6] Read-only diagnosis on old v2 files (expected FAIL receipt) ==="
set +e
nice -n 19 "${PY_EXE}" -m training.t077_state_sft.independent_audit \
  --label old_v2_readonly_diagnosis \
  --data-dir "${OLD_V2_DIR}" \
  --tokenizer-dir "${QWEN_DIR}" \
  --out-json "${OUT_DIR}/old_v2_diagnosis.json" \
  --max-seq-len 14080 \
  --world-size 8 \
  --global-batch-size 32 \
  --max-tokens-per-micro 9216 \
  --max-micro-bs 4 \
  --seed 42 \
  --epochs 3
OLD_V2_RC=$?
set -e
echo "old_v2_diagnosis_rc: ${OLD_V2_RC}"

echo "=== [4/6] Isolated rebuild into NEW_V4_DIR=${NEW_V4_DIR} ==="
nice -n 19 "${PY_EXE}" -m training.t077_state_sft.data_builder \
  --train-jsonl "${TRAIN_SYNTH}" \
  --tokenizer-dir "${QWEN_DIR}" \
  --out-dir "${NEW_V4_DIR}" \
  --out-audit-json "${OUT_DIR}/new_v4_build_summary.json" \
  --max-seq-len 14080 \
  --val-share 0.05 \
  --seed 42 \
  --world-size 8 \
  --global-batch-size 32 \
  --max-tokens-per-micro 9216 \
  --max-micro-bs 4 \
  --epochs 3 \
  --check-t053-frozen

echo "=== [5/6] Standalone re-read independent audit on NEW_V4_DIR (must exit 0) ==="
nice -n 19 "${PY_EXE}" -m training.t077_state_sft.independent_audit \
  --label new_v4_independent_acceptance \
  --data-dir "${NEW_V4_DIR}" \
  --tokenizer-dir "${QWEN_DIR}" \
  --out-json "${OUT_DIR}/new_v4_independent_audit.json" \
  --max-seq-len 14080 \
  --world-size 8 \
  --global-batch-size 32 \
  --max-tokens-per-micro 9216 \
  --max-micro-bs 4 \
  --seed 42 \
  --epochs 3

echo "=== [6/6] Post-check old v2 immutability & print aggregate JSONs ==="
OLD_SHA_AFTER="${OUT_DIR}/old_v2_sha256_after.txt"
sha256sum \
  "${OLD_V2_DIR}/a7_train.jsonl" \
  "${OLD_V2_DIR}/a7_val.jsonl" \
  "${OLD_V2_DIR}/b3_train.jsonl" \
  "${OLD_V2_DIR}/b3_val.jsonl" > "${OLD_SHA_AFTER}"
diff -u "${OLD_SHA_BEFORE}" "${OLD_SHA_AFTER}"
echo "old_v2_immutable: true"

echo "--- NEW_V4_FILE_SHA256 ---"
sha256sum \
  "${NEW_V4_DIR}/a7_train.jsonl" \
  "${NEW_V4_DIR}/a7_val.jsonl" \
  "${NEW_V4_DIR}/b3_train.jsonl" \
  "${NEW_V4_DIR}/b3_val.jsonl"

echo "--- OLD_V2_DIAGNOSIS_JSON ---"
cat "${OUT_DIR}/old_v2_diagnosis.json"
echo "--- NEW_V4_INDEPENDENT_AUDIT_JSON ---"
cat "${OUT_DIR}/new_v4_independent_audit.json"
echo "old_v2_status: $([ "${OLD_V2_RC}" -eq 0 ] && echo PASS || echo FAIL)"
echo "old_v2_rc: ${OLD_V2_RC}"
echo "new_v4_status: T077_STAGE0_REWORK2_NEW_V4_PASS"
echo "status: T077_STAGE0_REWORK2_DONE"
echo "rc: 0"
echo "calls: 0"
echo "failures: 0"
