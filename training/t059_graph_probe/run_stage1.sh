#!/usr/bin/env bash
# T-059 Stage 1 runner (Pro 5000, CPU only, nice -n 19, <= 4 threads, ~30 min, STOP afterwards):
#   0. Run all T-059 synthetic unit tests (vendored GraphGPO hashes, A^G hand calc, concordance,
#      parsing/exclusion, stop lines, path guard, zero-text sentinel).
#   1. Read train_synth_b1.jsonl (1,800 segments / 900 problems, T-052 synthetic 27B B1 dialogues),
#      assert zero overlap with T-054 dev-500, compute G-fixed primary concordance C (all / gate-OK),
#      H2a saturation, H3 leak relation and descriptive numbers; write summary JSON (0600).
#   2. Print fixed machine receipt and STOP for dual review. No GPU is touched.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T059_RUN_DIR:-${BASE}/runs/t059_graph_probe_v1}"
TRAIN_SYNTH="${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl"
DEV500_IDS="${BASE}/runs/t054_w2_inventory_v1/dev500_ids.jsonl"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/stage1.log"
exec > >(tee -a "${LOG}") 2>&1

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CODE_ROOT}"
export TMPDIR="${BASE}/tmp"
mkdir -p "${TMPDIR}"

echo "restate: T-059 card v1 (draft, user go-ahead 12-10), inbox read to item 1: CPU only, GPUs 0, Agnes 0, bf16 n/a, speedup off"
echo "code_root: ${CODE_ROOT}"
echo "started: $(date -Is)"
"${PY_EXE}" -c "import sys, numpy, torch; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'torch', torch.__version__)"

cd "${CODE_ROOT}"
set +e
nice -n 19 "${PY_EXE}" -m unittest training.t059_graph_probe.test_t059_graph_probe 2>&1 | tail -n 4
UT_RC=${PIPESTATUS[0]}
set -e
if [ "${UT_RC}" -ne 0 ]; then
  echo "status: T059_STAGE1_UNITTEST_FAIL / rc: ${UT_RC}"
  exit "${UT_RC}"
fi

set +e
nice -n 19 "${PY_EXE}" -m training.t059_graph_probe.graph_probe \
  --train-synth "${TRAIN_SYNTH}" \
  --dev500-ids "${DEV500_IDS}" \
  --out "${RUN_DIR}/t059_stage1_summary.json"
RC=$?
set -e
echo "finished: $(date -Is)"
echo "stage1_stop: Stage 1 complete (CPU only, no GPU used), STOP for dual review / probe_rc: ${RC}"
exit "${RC}"
