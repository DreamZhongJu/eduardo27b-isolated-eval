#!/usr/bin/env bash
# T-081 Stage 0 (v2, Inbox #1 + #3 + #4): Strictly read-only CPU audit on Pro 5000.
# GPU=0, model calls=0, Agnes=0, zero test set access, zero plaintext output.
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T081_RUN_DIR:-${BASE}/runs/t081_rft_r2_v1/stage0_audit}"

export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
mkdir -p "${RUN_DIR}"

echo "=== [1/4] T-081 Stage 0 Criterion 1: Split-Half Reliability (T-052 train_synth_b1.jsonl) ==="
nice -n 19 "${PY_EXE}" -m training.t081_rft_r2.split_half_reliability \
  --synth-jsonl "${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl" \
  --t052-run-dir "${BASE}/runs/t052_cs_bsp_4b_v1" \
  --n-bootstrap 10000 \
  --seed 42 \
  --out-json "${RUN_DIR}/split_half_summary.json"

echo ""
echo "=== [2/4] T-081 Stage 0 Dev-500 Disjointness & Pretest Audit ==="
DEV100_PQ="${BASE}/runs/t026_routeA_20261125/data/val.parquet"
if [ ! -f "${DEV100_PQ}" ]; then
  DEV100_PQ="$(find "${BASE}" -maxdepth 4 -name 'val.parquet' 2>/dev/null | head -n 1 || true)"
fi
T023_PRE="${BASE}/runs/t023_routeA_data/pretest_variants_bf16.jsonl"
if [ ! -f "${T023_PRE}" ]; then
  T023_PRE="$(find "${BASE}/runs" -maxdepth 3 -name '*pretest*variant*.jsonl' 2>/dev/null | head -n 1 || true)"
fi
nice -n 19 "${PY_EXE}" -m training.t081_rft_r2.dev500_audit \
  --dev500-jsonl "${BASE}/runs/t054_w2_inventory_v1/dev500_ids.jsonl" \
  --t053-synth-jsonl "${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl" \
  --dev100-parquet "${DEV100_PQ}" \
  --t023-pretest-jsonl "${T023_PRE}" \
  --out-json "${RUN_DIR}/dev500_audit_summary.json"

echo ""
echo "=== [3/4] T-081 Stage 0 Grader Versions & Disk/Weights Existence Check (Read-Only) ==="
"${PY_EXE}" - <<'PY'
import importlib.metadata as md
for pkg in ("math-verify", "latex2sympy2-extended", "latex2sympy2"):
    try:
        print(f"pkg_{pkg.replace('-', '_')}: {md.version(pkg)}")
    except Exception:
        print(f"pkg_{pkg.replace('-', '_')}: MISSING")
PY
df -h /data /dev/shm | awk 'NR==1 || /\/data|\/dev\/shm/'
quota -s 2>/dev/null || true
ls -ld "${BASE}/weights/Qwen3.6-27B" \
       "${BASE}/weights/Qwen4-35B-A3B" \
       "${BASE}/weights/Meta-Llama-3.1-8B-Instruct" \
       "${BASE}/runs/t053_cs_bsp_27b_v1/sft_best_adapter_backup" \
       /dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged 2>&1 || true

echo ""
echo "=== [4/4] Machine Summary ==="
echo "status: T081_STAGE0_CPU_AUDIT_DONE"
echo "rc: 0"
echo "calls: 0"
echo "failures: 0"
