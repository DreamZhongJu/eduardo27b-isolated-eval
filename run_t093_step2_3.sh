#!/usr/bin/env bash
set -euo pipefail
umask 077

# J-002 (orig. T-093) v2 Steps 2-3 auditable launcher (Pro 5000, fresh dir only)
# Does NOT touch shared envs, existing data, or other processes.
MODE="${1:-preflight}"
MANIFEST="${2:-}"
RUN_DIR="${3:-}"
EXTRA_ARGS=("${@:4}")

BASE_DIR="${BASE_DIR:-/data/users/zhujie/bzhang/a_group_pro5000}"
PY_BIN="${PY_BIN:-$BASE_DIR/envs/pro5000-fast/bin/python}"
DEPS_SITE="${DEPS_SITE:-$BASE_DIR/runs/t074_grpo27b_v1/deps_l2s154/site}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "$MANIFEST" || -z "$RUN_DIR" ]]; then
  echo "Usage: $0 <preflight|smoke|full> <manifest.jsonl> <fresh_run_dir> [extra CLI args...]" >&2
  exit 2
fi

LC_PATHS="$(printf '%s%s' "$MANIFEST" "$RUN_DIR" | tr '[:upper:]' '[:lower:]')"
case "$LC_PATHS" in
  *author494*|*t021_bundle*|*t049_test*|*t049_sw*|*t056_test500*|*test500*|*test_set*|*testset*)
    echo "status: BLOCKED_TEST_SET_PATH" >&2
    exit 2
    ;;
esac

if [[ -d "$RUN_DIR" && -n "$(ls -A "$RUN_DIR" 2>/dev/null)" ]]; then
  echo "status: REFUSED_NONEMPTY_RUN_DIR" >&2
  exit 2
fi

PIDS=()
cleanup() {
  local rc=$?
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "gpu_release_check: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l) active_compute_apps"
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

export PYTHONPATH="${DEPS_SITE}:${SCRIPT_DIR}${PYTHONPATH:+:$PYTHONPATH}"
MAX_WALL_SECONDS="${MAX_WALL_SECONDS:-10800}"
if [[ "$MODE" != "preflight" ]] && command -v df >/dev/null 2>&1; then
  FREE_KB="$(df -Pk "$(dirname "$RUN_DIR")" 2>/dev/null | awk 'NR==2{print $4}' || echo 0)"
  echo "run_dir_fs_free_gib: $(awk -v k="${FREE_KB:-0}" 'BEGIN{printf "%.2f", k/1048576}')"
fi
if command -v timeout >/dev/null 2>&1; then
  timeout --signal=TERM --kill-after=30 "$MAX_WALL_SECONDS" "$PY_BIN" -B -m t093_error_explanation.cli --mode "$MODE" --manifest "$MANIFEST" --run-dir "$RUN_DIR" "${EXTRA_ARGS[@]}"
else
  "$PY_BIN" -B -m t093_error_explanation.cli --mode "$MODE" --manifest "$MANIFEST" --run-dir "$RUN_DIR" "${EXTRA_ARGS[@]}"
fi
