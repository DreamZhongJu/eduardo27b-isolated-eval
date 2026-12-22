#!/usr/bin/env bash
# T-083 Stage 1 Read-Only Coverage Inventory & Deterministic Prefix Lock Entrypoint (Pro 5000, CPU-only)
#
# GATE NOTICE:
#   - Stage 0 delivers this script for review ONLY. DO NOT execute on Pro 5000 until:
#       1) T-078 formal Dev-100 B2M evaluation is accepted; AND
#       2) T-083 Stage 1 receives explicit Gate 1 approval.
#   - Hard resource bounds: GPU = 0 (CUDA_VISIBLE_DEVICES=""), Agnes = 0, model calls = 0.
#   - Strictly read-only on T-078 inputs; writes only to a new T-083 output directory.
#   - Never prints raw problem text, answers, dialogue text, or private thinking.
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM="false"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
T078_INPUT_JSONL="${1:?Usage: $0 <t078_formal_transcripts.jsonl> <dev100_problems.json> <output_dir> [expected_t078_run_version]}"
PROBLEMS_FILE="${2:?Missing dev100_problems.json}"
OUTPUT_DIR="${3:?Missing new T-083 output_dir}"
EXPECTED_T078_VER="${4:-t078_state_prompt_v1}"
TOKENIZER_DIR="${TOKENIZER_DIR:-${BASE}/weights/Qwen3.6-27B}"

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
  echo "ERROR: Missing Qwen3.6 tokenizer dir (formal path under /data): ${TOKENIZER_DIR}" >&2
  exit 2
fi

# Preflight: check grading library versions (Worker Rule #10) without mutating anything
python3 - <<'PY'
import importlib.metadata as md
for pkg, exp in (("math-verify", "0.8.0"), ("latex2sympy2-extended", "1.10.2")):
    try:
        ver = md.version(pkg)
    except md.PackageNotFoundError:
        ver = "NOT_INSTALLED"
    print(f"preflight_pkg_{pkg}: {ver} (expected {exp})")
PY

mkdir -p "${OUTPUT_DIR}"

nice -n 19 python3 -m training.t083_diagnostic.inventory_cli \
  --input-jsonl "${T078_INPUT_JSONL}" \
  --problems-file "${PROBLEMS_FILE}" \
  --output-dir "${OUTPUT_DIR}" \
  --tokenizer-dir "${TOKENIZER_DIR}" \
  --expected-t078-run-version "${EXPECTED_T078_VER}" \
  --mode inventory_and_lock
