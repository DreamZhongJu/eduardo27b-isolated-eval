#!/usr/bin/env bash
# J-002 Step 5 auditable single-turn veRL GRPO wrapper (offline prepare only until Step 3>0 & Step 4 done)
set -euo pipefail
umask 077

SUBCMD="${1:-prepare}"
shift || true
if [[ "$SUBCMD" != "prepare" ]]; then
  echo "Usage: $0 prepare [args...]" >&2
  exit 2
fi
BASE_DIR="${BASE_DIR:-/data/users/zhujie/bzhang/a_group_pro5000}"
PY_BIN="${PY_BIN:-$BASE_DIR/envs/pro5000-fast/bin/python}"
FAST_ENV_DIR="${FAST_ENV_DIR:-$(dirname "$(dirname "$PY_BIN")")}"
MAX_WALL_SECONDS="${MAX_WALL_SECONDS:-10800}"
TEARDOWN_MARGIN_SECONDS=120
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

NOW_EPOCH="$(date +%s)"
DEADLINE_EPOCH="${DEADLINE_EPOCH:-$((NOW_EPOCH + MAX_WALL_SECONDS))}"
if [[ "$DEADLINE_EPOCH" -gt "$((NOW_EPOCH + MAX_WALL_SECONDS))" ]]; then
  echo "status: DEADLINE_EXCEEDS_10800S_CAP" >&2; exit 2
fi
REM="$((DEADLINE_EPOCH - NOW_EPOCH - TEARDOWN_MARGIN_SECONDS))"
if [[ "$REM" -le 30 ]]; then echo "status: DEADLINE_EXHAUSTED" >&2; exit 124; fi

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="${FAST_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export NO_PROXY="127.0.0.1,localhost,::1"
export no_proxy="127.0.0.1,localhost,::1"

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ "${SKIP_GPU_RELEASE_CHECK:-0}" -eq 0 ]]; then
    if ! command -v nvidia-smi >/dev/null 2>&1; then
      echo "status: GPU_RELEASE_QUERY_UNAVAILABLE" >&2
      if [[ "$rc" -eq 0 ]]; then rc=4; fi
    else
      local smi_out
      if ! smi_out="$(nvidia-smi --id="$GPU_IDS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null)"; then
        echo "status: GPU_RELEASE_QUERY_FAILED" >&2
        if [[ "$rc" -eq 0 ]]; then rc=4; fi
      else
        local apps
        apps="$(echo "$smi_out" | sed '/^$/d' | wc -l)"
        echo "gpu_release_check: ${apps} active_apps"
        if [[ "$apps" -ne 0 ]]; then
          echo "status: GPU_RELEASE_BUSY apps=$apps" >&2
          if [[ "$rc" -eq 0 ]]; then rc=4; fi
        fi
      fi
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

timeout --signal=TERM --kill-after=30 "$REM" "$PY_BIN" -B -m step5_grpo.step5_cli "$SUBCMD" "$@"
