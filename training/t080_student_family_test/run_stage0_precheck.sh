#!/usr/bin/env bash
set -euo pipefail

# T-080 Stage 0 pure-CPU verification (cu04, GPU 0, model calls 0, Agnes 0, zero test-set reads)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=""

python3 -m unittest discover -s "${REPO_ROOT}/training/t080_student_family_test" -p "test_t080_*.py" -v
python3 -m training.t080_student_family_test.stage0_precheck
python3 -m training.t080_student_family_test.parity_check
