#!/usr/bin/env bash
# T-083 v2 Stage 1 Read-Only Coverage Inventory & Deterministic Prefix Lock Entrypoint (Pro 5000, CPU-only)
#
# GATE NOTICE:
#   - Stage 0 delivers this script for dual-review ONLY. DO NOT run until Stage 1 is approved.
#   - Hard resource bounds: GPU = 0 (CUDA_VISIBLE_DEVICES=""), Agnes = 0, model calls = 0.
#   - Strictly read-only on T-078 inputs; writes only to a new T-083 v2 output directory.
#   - Obeys 2026-12-26 rule: NO file md5/sha256 recomputation, NO byte-by-byte file checks.
#   - Obeys Worker Rule #25: NEVER uses realpath to assert weights under /dev/shm.
#   - Enforces >= 60 locked prefixes gate (stops with rc=2 if < 60).
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM="false"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

BASE="${BASE:-${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}}"
T078_RUN_DIR="${T078_RUN_DIR:-${BASE}/runs/t078_state_prompt_v1/full.v6.lxlpA3}"
T078_INPUT_JSONL="${1:-${T078_RUN_DIR}/transcripts/t078_dialogues.jsonl}"
PROBLEMS_FILE="${2:-${BASE}/data/routeA_t026/val.parquet}"
OUTPUT_DIR="${3:-${BASE}/runs/t083_diagnostic_v2/stage1_inventory}"
EXPECTED_T078_VER="${4:-t078_state_prompt_v1}"
TOKENIZER_DIR="${TOKENIZER_DIR:-${BASE}/weights/Qwen3.6-27B}"
MIN_PREFIXES="${MIN_PREFIXES:-60}"

ENV_DIR="${BASE}/envs/pro5000-fast"
[[ -d "${ENV_DIR}" ]] || ENV_DIR="/data/users/zhujie/miniconda3/envs/pro5000-fast"
if [[ -x "${ENV_DIR}/bin/python" ]]; then
  PY_EXE="${ENV_DIR}/bin/python"
else
  PY_EXE="python3"
fi

if [ -e "${OUTPUT_DIR}" ] && [ -n "$(ls -A "${OUTPUT_DIR}" 2>/dev/null || true)" ]; then
  echo "ERROR: Refusing to overwrite non-empty output directory: ${OUTPUT_DIR}" >&2
  exit 2
fi
if [ ! -f "${T078_INPUT_JSONL}" ]; then
  echo "ERROR: Missing T-078 input JSONL: ${T078_INPUT_JSONL}" >&2
  exit 2
fi
if [ ! -f "${PROBLEMS_FILE}" ]; then
  echo "ERROR: Missing Dev-100 problems file: ${PROBLEMS_FILE}" >&2
  exit 2
fi
if [ ! -d "${TOKENIZER_DIR}" ]; then
  echo "ERROR: Missing Qwen3.6 tokenizer dir: ${TOKENIZER_DIR}" >&2
  exit 2
fi

# Preflight: report grading library versions (Worker Rule #10) without mutating anything
"${PY_EXE}" -B - <<'PY'
import importlib.metadata as md
for pkg, exp in (("math-verify", "0.8.0"), ("latex2sympy2-extended", "1.10.2")):
    try:
        ver = md.version(pkg)
    except md.PackageNotFoundError:
        ver = "NOT_INSTALLED"
    print(f"preflight_pkg_{pkg}: {ver} (expected {exp})")
PY

mkdir -p "${OUTPUT_DIR}"
chmod 700 "${OUTPUT_DIR}"

nice -n 19 "${PY_EXE}" -B -m training.t083_diagnostic.inventory_cli \
  --protocol v2 \
  --input-jsonl "${T078_INPUT_JSONL}" \
  --t078-run-dir "${T078_RUN_DIR}" \
  --problems-file "${PROBLEMS_FILE}" \
  --output-dir "${OUTPUT_DIR}" \
  --tokenizer-dir "${TOKENIZER_DIR}" \
  --expected-t078-run-version "${EXPECTED_T078_VER}" \
  --min-prefixes "${MIN_PREFIXES}" \
  --mode inventory_and_lock
