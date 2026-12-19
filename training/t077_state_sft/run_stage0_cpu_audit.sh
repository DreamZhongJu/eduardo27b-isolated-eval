#!/usr/bin/env bash
# T-077 Stage 0 Pro 5000 pure-CPU real-data alignment & preflight audit (0 GPU, 0 model calls, 0 Agnes).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
SHM="/dev/shm/zhujie_a_group"

# Official /data/weights paths with compat fallback (never assert realpath is under /dev/shm)
QWEN_DIR="${T077_QWEN_DIR:-${BASE}/weights/Qwen3.6-27B}"
[ -d "${QWEN_DIR}" ] || QWEN_DIR="${SHM}/Qwen3.6-27B"
STUDENT_DIR="${T077_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
[ -d "${STUDENT_DIR}" ] || STUDENT_DIR="${SHM}/Meta-Llama-3.1-8B-Instruct"
QWEN4_DIR="${T077_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
[ -d "${QWEN4_DIR}" ] || QWEN4_DIR="${SHM}/Qwen4-35B-A3B"

A7_ADAPTER_DIR="${BASE}/runs/t053_cs_bsp_27b_v1/sft_best_adapter_backup"
A7_MERGED_DIR="${SHM}/t053_work/cs_bsp_27b_sft_merged"
TRAIN_SYNTH="${T077_TRAIN_JSONL:-${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl}"
DEV100_PARQUET="${BASE}/runs/t026_routeA_train_v1/data/val.parquet"
PRETEST_CKPT="${BASE}/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl"

RUN_DIR="${T077_RUN_DIR:-${BASE}/runs/t077_state_sft_v1}"
WORK="${SHM}/t077_work"
SFT_DATA_DIR="${WORK}/sft_data"
AUDIT_DIR="${RUN_DIR}/stage0_audit"

# Guard: forbid test-set paths
for p in "${TRAIN_SYNTH}" "${RUN_DIR}" "${WORK}" "${DEV100_PARQUET}"; do
  case "${p}" in *author494*|*t021_bundle*|*t049_test*|*t056_test*) echo "ERROR forbidden test path: ${p}"; exit 2;; esac
done

umask 077
mkdir -p "${AUDIT_DIR}" "${SFT_DATA_DIR}"
LOG="${AUDIT_DIR}/stage0_cpu_audit.log"
exec > >(tee -a "${LOG}") 2>&1

export CUDA_VISIBLE_DEVICES=""
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export HF_HUB_DISABLE_TELEMETRY=1

echo "=== [1/5] Storage, quota & RAM snapshot ==="
df -h /data /dev/shm || true
free -h || true
quota -s 2>/dev/null || true

echo "=== [2/5] Weights, A7 backup & package versions ==="
for d in "${QWEN_DIR}" "${STUDENT_DIR}" "${QWEN4_DIR}" "${A7_ADAPTER_DIR}"; do
  if [ -e "${d}" ]; then
    echo "PRESENT: ${d} -> $(readlink -f "${d}")"
  else
    echo "MISSING: ${d}"
  fi
done
if [ -d "${A7_MERGED_DIR}" ]; then
  echo "PRESENT_A7_MERGED: ${A7_MERGED_DIR}"
else
  echo "ABSENT_A7_MERGED: ${A7_MERGED_DIR} (can re-merge bit-exact from A7_ADAPTER_DIR in ~30s)"
fi
for f in "${TRAIN_SYNTH}" "${PRETEST_CKPT}"; do
  [ -f "${f}" ] || { echo "ERROR missing required input: ${f}"; exit 2; }
  echo "INPUT_OK: ${f} ($(stat -c%s "${f}") bytes)"
done

"${PY_EXE}" -c '
import importlib.metadata as md, torch, transformers, peft
mv = md.version("math-verify")
l2 = md.version("latex2sympy2-extended")
print(f"versions: torch={torch.__version__} transformers={transformers.__version__} peft={peft.__version__} math-verify={mv} latex2sympy2-extended={l2}")
assert mv == "0.8.0", f"expected math-verify==0.8.0, got {mv}"
assert l2 == "1.10.2", f"expected latex2sympy2-extended==1.10.2, got {l2}"
'

echo "=== [3/5] T-077 Stage 0 unit tests ==="
cd "${CODE_ROOT}"
nice -n 19 "${PY_EXE}" -m unittest -v training.t077_state_sft.test_t077_stage0

echo "=== [4/5] Real-data A7 reproduction + B3 build + diff & step-plan audit ==="
DEV_ARG=()
if [ -f "${DEV100_PARQUET}" ]; then
  DEV_ARG=(--dev100-val-parquet "${DEV100_PARQUET}")
fi

nice -n 19 "${PY_EXE}" -m training.t077_state_sft.data_builder \
  --train-jsonl "${TRAIN_SYNTH}" \
  --tokenizer-dir "${QWEN_DIR}" \
  --out-dir "${SFT_DATA_DIR}" \
  --out-audit-json "${AUDIT_DIR}/data_audit_summary.json" \
  "${DEV_ARG[@]}" \
  --max-seq-len 14080 \
  --val-share 0.05 \
  --seed 42 \
  --world-size 8 \
  --global-batch-size 32 \
  --max-tokens-per-micro 9216 \
  --max-micro-bs 4 \
  --epochs 3 \
  --check-t053-frozen

echo "=== [5/5] Summary JSON (aggregate counts & hashes only, zero plaintext) ==="
cat "${AUDIT_DIR}/data_audit_summary.json"
echo "status: T077_STAGE0_PRO5000_CPU_DONE"
echo "rc: 0"
echo "calls: 0"
echo "failures: 0"
