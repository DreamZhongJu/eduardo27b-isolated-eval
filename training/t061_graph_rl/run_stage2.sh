#!/usr/bin/env bash
# T-061 Stage 2 launcher: one arm per invocation.
#   bash run_stage2.sh arm_b [--total-steps 3 --save-freq 1000 --test-freq 1000 --check-only]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"

MODE="${1:-}"
if [[ "${MODE}" != "arm_b" && "${MODE}" != "arm_g" ]]; then
  echo "usage: $0 arm_b|arm_g [args...]" >&2
  exit 2
fi
shift

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp" HF_HOME="${BASE}/hf_cache" TRITON_CACHE_DIR="${BASE}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/torchinductor_cache" VLLM_CACHE_ROOT="${BASE}/vllm_cache"
export XDG_CACHE_HOME="${BASE}/xdg_cache"

set +e
"${PY_EXE}" -B -m training.t061_graph_rl.stage2_t061 --base "${BASE}" --mode "${MODE}" "$@"
RC=$?
if [[ "${T061_ANALYZE:-0}" == "1" ]]; then
  W="${T061_RUN_DIR:-${BASE}/runs/t061_graph_rl_v1/${MODE}}"
  echo "=== empirical compare (CONSOLIDATED,SOLVED) ==="
  "${PY_EXE}" -B -m training.t061_graph_rl.stage1_empirical --segments "${W}/t061-segments.jsonl" --goals CONSOLIDATED,SOLVED --out "${W}/empirical_compare.json"
  echo "analysis_rc=$?"
fi
exit "${RC}"
