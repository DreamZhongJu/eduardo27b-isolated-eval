#!/usr/bin/env bash
set -euo pipefail

# T-076 Stage 0 read-only CPU precheck on Pro 5000 (GPU 0, Model calls 0, Agnes 0).
# Checks: /data quota & /dev/shm free, existing weights & symlinks, Qwen3.8 presence,
# pro5000-fast / vllm-qwen4 versions, Dev-100 manifest hashes, and free GPU count.

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${RUN_DIR:-${BASE}/runs/t076_cross_backbone_v1/stage0_precheck}"
QWEN38_DIR="${QWEN38_DIR:-/dev/shm/zhujie_a_group/weights/Qwen3.8-27B}"
CODE_ROOT="$(pwd)"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"

ENV_DIR="${BASE}/envs/pro5000-fast"
if [[ ! -d "${ENV_DIR}" ]]; then
  ENV_DIR="/data/users/zhujie/miniconda3/envs/pro5000-fast"
fi
PY_EXE="${ENV_DIR}/bin/python"
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

mkdir -p "${RUN_DIR}"
chmod 700 "${RUN_DIR}"

echo "[t076_stage0_precheck] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

echo "=== DISK & SHM ==="
df -h /data /dev/shm || true
if command -v quota >/dev/null 2>&1; then
  quota -s 2>/dev/null || true
fi

echo "=== WEIGHTS & SYMLINKS ==="
ls -la "${BASE}/weights" /dev/shm/zhujie_a_group 2>/dev/null || true
find "${BASE}" /dev/shm -maxdepth 4 -iname "*qwen3.8*" -o -iname "*qwen3_8*" 2>/dev/null || true

echo "=== PACKAGE VERSIONS (Worker Rule #10) ==="
"${PY_EXE}" -B - <<'PY'
import importlib.metadata as md, json
pkgs = {}
for p in ("math-verify", "latex2sympy2-extended", "latex2sympy2", "vllm", "transformers", "torch"):
    try:
        pkgs[p] = md.version(p)
    except Exception:
        pkgs[p] = "MISSING"
print("grading_and_runtime_packages:", json.dumps(pkgs, sort_keys=True))
assert pkgs["math-verify"] == "0.8.0", f"math-verify mismatch: {pkgs['math-verify']}"
assert pkgs["latex2sympy2-extended"] == "1.10.2", f"latex2sympy2-extended mismatch: {pkgs['latex2sympy2-extended']}"
PY

echo "=== CPU UNIT TESTS ==="
"${PY_EXE}" -B -m unittest training.t076_cross_backbone.test_t076_stage0

echo "=== WEIGHT & DEV-100 MANIFEST LOCKS ==="
"${PY_EXE}" -B -m training.t076_cross_backbone.weight_locks \
  --base "${BASE}" \
  --qwen38-dir "${QWEN38_DIR}" \
  --allow-missing-qwen38 \
  --stage0-collect-evidence \
  --out-json "${RUN_DIR}/stage0_precheck_receipt.json"

echo "[t076_stage0_precheck] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
