#!/usr/bin/env bash
set -euo pipefail

# T-078 Stage 0 read-only CPU precheck on Pro 5000 (GPU 0, Model calls 0, Agnes 0).
# Verifies: /data quota & /dev/shm free, Qwen3.6/Qwen4/Llama-8B weight locks & symlinks,
# math-verify==0.8.0 & latex2sympy2-extended==1.10.2, CPU unit tests, and collects confirmed
# Dev-100 frozen pretest SHA-256 for Stage 1/2.

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${RUN_DIR:-${BASE}/runs/t078_state_prompt_v1/stage0_precheck}"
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

echo "[t078_stage0_precheck] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

echo "=== DISK & SHM ==="
df -h /data /dev/shm || true
if command -v quota >/dev/null 2>&1; then
  quota -s 2>/dev/null || true
fi

echo "=== WEIGHTS & SYMLINKS ==="
ls -la "${BASE}/weights" /dev/shm/zhujie_a_group 2>/dev/null || true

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
"${PY_EXE}" -B -m unittest training.t078_state_prompt.test_t078_stage0

echo "=== WEIGHT & DEV-100 FROZEN PRETEST LOCKS ==="
"${PY_EXE}" -B -m training.t078_state_prompt.weight_locks \
  --base "${BASE}" \
  --stage0-collect-evidence \
  --out-json "${RUN_DIR}/stage0_precheck_receipt.json"

echo "=== GPU SNAPSHOT (READ-ONLY) ==="
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits || true

echo "status: STAGE0_PRECHECK_OK"
echo "rc: 0"
echo "calls: 0"
echo "failures: 0"
echo "[t078_stage0_precheck] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
