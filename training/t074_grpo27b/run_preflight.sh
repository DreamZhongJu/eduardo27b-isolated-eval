#!/usr/bin/env bash
# T-074 Stage 0 read-only CPU preflight on Pro 5000 (0 GPU, 0 model calls, 0 Agnes).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${BASE}/source/EduardoRL"

exec nice -n 19 "${PY_EXE}" -B -m training.t074_grpo27b.preflight_cpu --base "${BASE}" --write-manifests "$@"
