#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="$KIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

BASE="/data/users/zhujie/bzhang/a_group_pro5000"
INPUT="${1:-$BASE/runs/t061_graph_rl_v1/stage3_dev500_k4/conversations_stage3.jsonl}"
OUTDIR="${2:-$BASE/runs/t073_source_audit_v1}"

echo "=== T-073 Stage 0 Pre-check (CPU-only, GPU=0, Agnes=0, model_calls=0) ==="
df -BG "$(dirname "$OUTDIR")" | tail -n 1 || true
if command -v quota >/dev/null 2>&1; then
  quota -s 2>/dev/null | head -n 6 || true
fi

RUNNER=(nice -n 19)
if command -v ionice >/dev/null 2>&1; then
  RUNNER=(ionice -c3 nice -n 19)
fi

cd "$KIT_ROOT"
"${RUNNER[@]}" python3 -m training.t073_source_audit.stage0_prepare \
  --input "$INPUT" \
  --output-dir "$OUTDIR"
