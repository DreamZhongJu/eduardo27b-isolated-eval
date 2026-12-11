#!/usr/bin/env bash
# T-060 post-hoc split (Pro 5000, CPU only, 0 GPU, no model call, a few minutes, STOP afterwards):
#   rebuild the Stage 1 segments from runs/t060_student_graph_v1 (spines / labels / turn grades),
#   check they reproduce the logged primary result exactly, then split the primary concordance by
#   whether the two segments agree on reaching CONSOLIDATED (and SOLVED). Counts / statistics only.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
PY_EXE="${PRO5000_PY:-${BASE}/envs/pro5000-fast/bin/python}"
RUN_DIR="${BASE}/runs/t060_student_graph_v1"
TRAIN_SYNTH="${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl"
DEV100="${BASE}/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl"

umask 077
LOG="${RUN_DIR}/split.log"
exec > >(tee -a "${LOG}") 2>&1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CODE_ROOT}:${BASE}/source/EduardoRL"

echo "restate: T-060 post-hoc split (user 12-11 \"再进行一次分析吧\"), CPU only, 0 GPU, Agnes 0, no model call; descriptive, Stage 1 verdict unchanged"
echo "code_root: ${CODE_ROOT}"
echo "started: $(date -Is)"
cd "${CODE_ROOT}"
set +e
"${PY_EXE}" -B -m unittest training.t060_student_graph.test_t060_student_graph 2>&1 | tail -n 3
UT_RC=${PIPESTATUS[0]}
set -e
if [[ "${UT_RC}" -ne 0 ]]; then echo "status: T060_SPLIT_UNITTEST_FAIL"; exit "${UT_RC}"; fi
set +e
"${PY_EXE}" -B -m training.t060_student_graph.split_analysis \
  --train-synth "${TRAIN_SYNTH}" --dev100 "${DEV100}" --run-dir "${RUN_DIR}"
RC=$?
set -e
echo "finished: $(date -Is) / rc: ${RC}"
exit "${RC}"
