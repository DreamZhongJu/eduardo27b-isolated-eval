#!/usr/bin/env bash
set -euo pipefail

# T-080 Stage 1 yellow-zone Dev-100 smoke blueprint (DO NOT RUN IN STAGE 0; awaits Stage 0 audit & GPU handoff).
# Scope: 3 fixed Dev-100 problems x 2 students (Mistral-7B-v0.3, Qwen2.5-7B) x 3 teachers (A7, A4, A1) x 1 slot = 18 segments.
# Strictly yellow-zone Dev-100 ONLY; NEVER reads red-zone test set.

BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${BASE}/runs/t080_student_family_test_v1/stage1_dev_smoke"
mkdir -p "${RUN_DIR}"

echo "[T-080 Stage 1] Pre-GPU environment & quota check"
python3 -c '
import importlib.metadata as md
mv = md.version("math-verify")
l2s = md.version("latex2sympy2-extended")
assert mv == "0.8.0", f"math-verify={mv} != 0.8.0"
assert l2s == "1.10.2", f"latex2sympy2-extended={l2s} != 1.10.2"
print(f"grading_packages_ok: math-verify=={mv}, latex2sympy2-extended=={l2s}")
'

df -h /data /dev/shm
quota -s 2>/dev/null || true

echo "[T-080 Stage 1] GPU idle check (all 8 GPUs must be < 500 MiB, 0 procs)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits

echo "[T-080 Stage 1] Stage 1 execution entry ready (awaits Stage 0 audit sign-off and explicit GPU handoff)."
