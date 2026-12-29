#!/usr/bin/env bash
set -euo pipefail

# T-076 Stage 0 read-only CPU precheck on Pro 5000 (GPU 0, Model calls 0, Agnes 0, zero file hashing).
# Checks: /dev/shm free, /data quota (safe device-name parser), existing weights (count/bytes only),
# 3 grading packages (versions + import origins), Dev-100 manifest, pretest evidence (all three checks).

# Pretest evidence is fixed to all three checks (Inbox #16); any other request stops here.
PRETEST_EVIDENCE_MODE="${PRETEST_EVIDENCE_MODE:-raw_and_report}"
if [[ "${PRETEST_EVIDENCE_MODE}" != "raw_and_report" ]]; then
  echo "HARD STOP: PRETEST_EVIDENCE_MODE must be raw_and_report" >&2
  exit 2
fi

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${RUN_DIR:-${BASE}/runs/t076_cross_backbone_v9/stage0_precheck}"
QWEN38_DIR="${QWEN38_DIR:-/dev/shm/zhujie_a_group/weights/Qwen3.8-27B}"
EDUARDO_DIR="${EDUARDO_DIR:-${BASE}/weights/Eduardo-27b-3bbf17e}"
QWEN4_DIR="${QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
STUDENT_DIR="${STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
T076_L2S_SITE="${T076_L2S_SITE:-${BASE}/runs/t076_cross_backbone_v1/deps_l2s154/site}"
CODE_ROOT="$(pwd)"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

ENV_DIR="${BASE}/envs/pro5000-fast"
if [[ ! -d "${ENV_DIR}" ]]; then
  ENV_DIR="/data/users/zhujie/miniconda3/envs/pro5000-fast"
fi
python3 -I -S -B "${CODE_ROOT}/training/t076_cross_backbone/path_guards.py" \
  "${BASE}" "${ENV_DIR}" "${T076_L2S_SITE}" "${RUN_DIR}" "stage0_precheck_receipt.json"
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL${T076_L2S_SITE:+:${T076_L2S_SITE}}"
PY_EXE="${ENV_DIR}/bin/python"
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

mkdir -p "${RUN_DIR}"
chmod 700 "${RUN_DIR}"

echo "[t076_stage0_precheck] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

echo "=== SHM & DATA SPACE (NUMBERS ONLY) ==="
df -B1 /dev/shm /data | awk 'NR>1{printf "fs=%s total_gib=%.2f used_gib=%.2f avail_gib=%.2f\n",$6,$2/1073741824,$3/1073741824,$4/1073741824}' || true
if command -v quota >/dev/null 2>&1; then
  quota -w 2>/dev/null | awk '/^\/dev\// { if (NF >= 4) { u=$2; s=$3; h=$4; pending=0 } else { pending=1; next } } pending && NF >= 3 { u=$1; s=$2; h=$3; pending=0 } u != "" { gsub(/\*/,"",u); if (u ~ /^[0-9]+$/ && s ~ /^[0-9]+$/ && h ~ /^[0-9]+$/) { found=1; printf "quota_used_gib=%.2f quota_soft_gib=%.2f quota_hard_gib=%.2f quota_rem_gib=%.2f\n",u/1048576,s/1048576,h/1048576,(s-u)/1048576 } else { print "quota_parse_failed=1" }; u=""; s=""; h="" } END { if (!found) print "quota_parse_failed=1" }' || true
fi

echo "=== GRADING PACKAGES (ISOLATED SITE: ${T076_L2S_SITE}) ==="
"${PY_EXE}" -B -m training.t076_cross_backbone.weight_locks \
  --check-grading-packages --base "${BASE}" \
  --base-env-dir "${ENV_DIR}" \
  --isolated-site-dir "${T076_L2S_SITE}"

echo "=== WEIGHT & DEV-100 MANIFEST LOCKS (NO FILE HASHING) ==="
"${PY_EXE}" -B -m training.t076_cross_backbone.weight_locks \
  --base "${BASE}" \
  --qwen38-dir "${QWEN38_DIR}" --eduardo-dir "${EDUARDO_DIR}" \
  --qwen4-dir "${QWEN4_DIR}" --student-dir "${STUDENT_DIR}" \
  --pretest-evidence-mode "${PRETEST_EVIDENCE_MODE}" \
  --base-env-dir "${ENV_DIR}" \
  --isolated-site-dir "${T076_L2S_SITE}" \
  --out-json "${RUN_DIR}/stage0_precheck_receipt.json"

echo "[t076_stage0_precheck] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
