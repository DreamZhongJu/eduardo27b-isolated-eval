#!/usr/bin/env bash
# T-074 Stage 1 smoke self-contained 8-GPU launcher (3 steps default).
# Starts Student (GPU 6,7) + Proxy + Qwen4 Judge (GPU 4,5), waits for /health,
# pins trainer to CUDA_VISIBLE_DEVICES=0,1,2,3, cleans up all services on exit.
# Only run after dual-review sign-off and explicit GPU handoff.
# Keep interpreter startup, shell errors and native writes off the public channel.
exec 3>&1 >/dev/null 2>&1
set -euo pipefail
trap 'printf "status: T074_SMOKE_FAILED\nrc: 1\ncalls: 0\nfailures: 1\nfailure_stage: bootstrap\n" >&3' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp" HF_HOME="${BASE}/hf_cache" TRITON_CACHE_DIR="${BASE}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/torchinductor_cache" VLLM_CACHE_ROOT="${BASE}/vllm_cache"
export XDG_CACHE_HOME="${BASE}/xdg_cache"

test -x "${PY_EXE}"
exec "${PY_EXE}" -B -c '
import os
os.set_inheritable(3, False)
with os.fdopen(3, "w") as output:
    try:
        from training.t074_grpo27b.stage1_smoke import main
        rc = main(output=output)
    except BaseException:
        output.write("status: T074_SMOKE_FAILED\nrc: 1\ncalls: 0\nfailures: 1\nfailure_stage: bootstrap\n")
        rc = 1
raise SystemExit(rc)
' --base "${BASE}" "$@"
