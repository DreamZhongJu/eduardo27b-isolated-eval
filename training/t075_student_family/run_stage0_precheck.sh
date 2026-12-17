#!/usr/bin/env bash
set -euo pipefail

# T-075 Stage 0 CPU-only precheck on Pro 5000 (0 GPU, 0 model calls, no weight downloads).
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${BASE}/runs/t075_student_family_v1/stage0"
mkdir -p "${RUN_DIR}"
chmod 700 "${RUN_DIR}"

if [[ -d "${BASE}/source/EduardoRL" ]]; then
  export PYTHONPATH="${BASE}/source/EduardoRL:${PYTHONPATH}"
fi

PY_EXE="python3"
for cand_py in \
  "${BASE}/envs/pro5000-fast/bin/python" \
  "/data/users/zhujie/miniconda3/envs/pro5000-fast/bin/python" \
  "$(command -v python3)"; do
  if [[ -x "${cand_py}" ]] && "${cand_py}" -c "import pandas, pyarrow, jinja2" >/dev/null 2>&1; then
    PY_EXE="${cand_py}"
    break
  fi
done

echo "[t075_stage0] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) py=${PY_EXE}"
echo "[t075_stage0] running_unit_tests..."
nice -n 19 "${PY_EXE}" -m unittest -v training.t075_student_family.test_t075_stage0

echo "[t075_stage0] running_pro5000_cpu_precheck..."
nice -n 19 "${PY_EXE}" -m training.t075_student_family.stage0_precheck \
  --base "${BASE}" \
  --out-dir "${RUN_DIR}"

echo "[t075_stage0] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
