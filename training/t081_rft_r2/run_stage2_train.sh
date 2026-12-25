#!/usr/bin/env bash
# T-081 Stage 2 paired 8-GPU FSDP LoRA training for R2-sel & R2-rand (Inbox #8 Items 1, 2, 5).
# Supports --mode smoke (2 steps/arm, isolated stage2_smoke/ dir, never merged) | full (3 epochs + /dev/shm merge)
# and --run-dir override. Verifies/auto-remerges A7 base on /dev/shm BEFORE launching torchrun.
set -euo pipefail

MODE="full"
RUN_DIR_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="${2:-}"; shift 2;;
    --run-dir) RUN_DIR_ARG="${2:-}"; shift 2;;
    *) echo "ERROR unknown arg: $1" >&2; exit 2;;
  esac
done
if [ "${MODE}" != "smoke" ] && [ "${MODE}" != "full" ]; then
  echo "ERROR must pass --mode smoke or --mode full" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
SHM="${T081_SHM_ROOT:-/dev/shm/zhujie_a_group}"
WORK="${T081_WORK_ROOT:-${SHM}/t081_work}"
RUN_DIR="${RUN_DIR_ARG:-${T081_RUN_DIR:-${WORK}/run_v1}}"
QWEN_BASE="${T081_QWEN_DIR:-${BASE}/weights/Qwen3.6-27B}"
A7_ADAPTER_DIR="${T081_A7_ADAPTER_DIR:-${BASE}/runs/t053_cs_bsp_27b_v1/sft_best_adapter_backup}"
A7_MERGED_DIR="${T081_A7_MERGED_DIR:-${SHM}/t053_work/cs_bsp_27b_sft_merged}"
STAGE1_FROZEN_DIR="${T081_STAGE1_FROZEN_DIR:-${RUN_DIR}/stage1_full/frozen}"
STAGE1_SUMMARY_JSON="${STAGE1_FROZEN_DIR}/stage1_full_summary.json"
SFT_DIR="${RUN_DIR}/stage2_sft_data"
if [ "${MODE}" = "smoke" ]; then
  OUT_DIR="${RUN_DIR}/stage2_smoke"
else
  OUT_DIR="${RUN_DIR}/stage2_train"
fi

export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export HF_HUB_DISABLE_TELEMETRY=1
export TMPDIR="${WORK}/tmp"
export VLLM_CACHE_ROOT="${WORK}/cache/vllm"
export TRITON_CACHE_DIR="${WORK}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${WORK}/cache/inductor"
export XDG_CACHE_HOME="${WORK}/cache/xdg"

umask 077

echo "=== [0/5] Pre-launch existing-artifact check (both arms, mode=${MODE}; refuses delete/overwrite) ==="
"${PY_EXE}" -m training.t081_rft_r2.train_r2_27b check-clean \
  --mode "${MODE}" \
  --run-dir "${RUN_DIR}" \
  --work-root "${WORK}"

mkdir -p "${WORK}" "${RUN_DIR}" "${OUT_DIR}" "${TMPDIR}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${XDG_CACHE_HOME}"
chmod 700 "${WORK}" "${RUN_DIR}"

echo "=== [1/5] Pre-launch /dev/shm write-dir lock, 8 idle GPUs & /dev/shm gate (BEFORE torchrun) ==="
"${PY_EXE}" -c "
import json, sys
from training.t081_rft_r2.runtime_guards import compute_required_shm_gib, run_preflight_guards
req_shm = compute_required_shm_gib(2, a7_merged_dir='${A7_MERGED_DIR}')
res = run_preflight_guards(
    required_gpus=8,
    min_shm_free_gib=req_shm,
    write_dirs=[
        '${WORK}', '${RUN_DIR}', '${OUT_DIR}', '${SFT_DIR}',
        '${TMPDIR}', '${VLLM_CACHE_ROOT}', '${TRITON_CACHE_DIR}',
        '${TORCHINDUCTOR_CACHE_DIR}', '${XDG_CACHE_HOME}',
    ],
    merged_dirs=['${A7_MERGED_DIR}', '${WORK}/r2_sel_27b_merged', '${WORK}/r2_rand_27b_merged'],
)
print(json.dumps(res, indent=2, sort_keys=True))
sys.exit(0 if res['ok'] else 2)
"

echo "=== [2/5] Verify / auto-remerge A7 base on /dev/shm ==="
"${PY_EXE}" -m training.t081_rft_r2.weight_preflight \
  --base-model "${QWEN_BASE}" \
  --a7-merged-dir "${A7_MERGED_DIR}" \
  --a7-adapter-dir "${A7_ADAPTER_DIR}" \
  --allow-a7-remerge \
  --out-json "${OUT_DIR}/a7_base_preflight.json"

echo "=== [3/5] Build paired SFT data & matched 3-epoch step plan (CPU, verifying Stage 1 formal frozen SHA-256) ==="
"${PY_EXE}" -m training.t081_rft_r2.data_builder \
  --r2-sel-dialogues "${STAGE1_FROZEN_DIR}/r2_sel_dialogues.jsonl" \
  --r2-rand-dialogues "${STAGE1_FROZEN_DIR}/r2_rand_dialogues.jsonl" \
  --stage1-summary-json "${STAGE1_SUMMARY_JSON}" \
  --tokenizer-dir "${QWEN_BASE}" \
  --out-dir "${SFT_DIR}"

PLAN_JSON="${OUT_DIR}/paired_step_plan.json"
"${PY_EXE}" -m training.t081_rft_r2.train_r2_27b plan \
  --r2-sel-train-jsonl "${SFT_DIR}/r2_sel_train.jsonl" \
  --r2-rand-train-jsonl "${SFT_DIR}/r2_rand_train.jsonl" \
  --out-plan-json "${PLAN_JSON}"

CAPS="$("${PY_EXE}" -c "import json; d=json.load(open('${PLAN_JSON}')); print(','.join(str(x) for x in d['per_epoch_step_caps']))")"
echo "matched_per_epoch_step_caps: ${CAPS}"

if [ "${MODE}" = "smoke" ]; then
  echo "=== [4/5] Isolated 2-step SMOKE 8-GPU FSDP LoRA training (R2-sel then R2-rand) ==="
  for ARM in R2-sel R2-rand; do
    TAG="$(echo "${ARM}" | tr '[:upper:]-' '[:lower:]_')"
    torchrun --standalone --nproc_per_node=8 -m training.t081_rft_r2.train_r2_27b train \
      --arm "${ARM}" \
      --smoke \
      --base-model "${A7_MERGED_DIR}" \
      --train-jsonl "${SFT_DIR}/${TAG}_train.jsonl" \
      --val-jsonl "${SFT_DIR}/${TAG}_val.jsonl" \
      --best-adapter-dir "${OUT_DIR}/${TAG}_smoke_adapter" \
      --history-json "${OUT_DIR}/${TAG}_smoke_history.json" \
      --step-log-jsonl "${OUT_DIR}/${TAG}_smoke_steps.jsonl" \
      --per-epoch-step-caps "${CAPS}" \
      --epochs 3 --lr 2e-5 --warmup-ratio 0.10 \
      --global-batch-size 32 --max-tokens-per-micro 9216 --max-micro-bs 4 --max-seq-len 14080 \
      --lora-r 64 --lora-alpha 128 --seed 42
  done
  echo "status: T081_STAGE2_SMOKE_DONE"
  echo "rc: 0"
  exit 0
fi

echo "=== [4/5] Formal 3-epoch 8-GPU FSDP LoRA training: R2-sel then R2-rand ==="
for ARM in R2-sel R2-rand; do
  TAG="$(echo "${ARM}" | tr '[:upper:]-' '[:lower:]_')"
  torchrun --standalone --nproc_per_node=8 -m training.t081_rft_r2.train_r2_27b train \
    --arm "${ARM}" \
    --base-model "${A7_MERGED_DIR}" \
    --train-jsonl "${SFT_DIR}/${TAG}_train.jsonl" \
    --val-jsonl "${SFT_DIR}/${TAG}_val.jsonl" \
    --best-adapter-dir "${OUT_DIR}/${TAG}_best_adapter" \
    --history-json "${OUT_DIR}/${TAG}_train_history.json" \
    --step-log-jsonl "${OUT_DIR}/${TAG}_train_steps.jsonl" \
    --per-epoch-step-caps "${CAPS}" \
    --epochs 3 \
    --lr 2e-5 \
    --warmup-ratio 0.10 \
    --global-batch-size 32 \
    --max-tokens-per-micro 9216 \
    --max-micro-bs 4 \
    --max-seq-len 14080 \
    --lora-r 64 \
    --lora-alpha 128 \
    --seed 42
done

echo "=== [5/5] CPU merge onto /dev/shm ONLY (never /data; A7 base expected_missing_mtp=0) ==="
for ARM in r2_sel r2_rand; do
  "${PY_EXE}" -m training.t081_rft_r2.train_r2_27b merge \
    --base-model "${A7_MERGED_DIR}" \
    --adapter-dir "${OUT_DIR}/${ARM}_best_adapter" \
    --merged-dir "${WORK}/${ARM}_27b_merged" \
    --work-root "${WORK}" \
    --expected-missing-mtp 0 \
    --out-json "${OUT_DIR}/${ARM}_merge_receipt.json"
done

echo "status: T081_STAGE2_ALL_DONE"
echo "rc: 0"
