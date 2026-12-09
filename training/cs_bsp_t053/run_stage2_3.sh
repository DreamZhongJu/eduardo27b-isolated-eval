#!/usr/bin/env bash
# T-053 Stage 2+3 end-to-end runner (Inbox item 7):
#   0. CPU preflight: disk, T-043 cache symlinks, math-verify==0.8.0 & latex2sympy2-extended==1.10.2,
#      peft, 8 free GPUs, ALL T-053 unit tests (0 skips/0 fails), anti-leakage source_id guard vs
#      Dev-100 val.parquet, Stage 1 C3_think 39-vs-361 token_budget split, build keep SFT data (0 trunc).
#   1. Stage 2 formal 8-GPU 27B FSDP fp32-master LoRA SFT (r=64, alpha=128, 256 LM layers, lr=2e-5,
#      cosine + 10% warmup, 3 epochs, first-2-step fail-fast, 5% held-out val_loss selection).
#      Keeps best LoRA adapter at /dev/shm/zhujie_a_group/t053_work/sft_best_adapter/.
#   2. CPU merge_and_unload -> /dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged/ (never /data)
#      + Hard Gate A (CPU static keys/visual/byte-exact non-LoRA/0 NaN)
#      + Hard Gate B (16 held-out val prompts merged vs base vLLM TP=2 ratio check, 0 Dev-100 contact).
#      Either gate failing aborts immediately before Dev-100.
#   3. Stage 3 Dev-100 same-batch head-to-head (800 dlgs): CS-BSP-27B-SFT (GPU 0-1) + C7_edu27b
#      (GPU 2-3) + Qwen4 (GPU 4-5) + 2x Student 8B (GPU 6-7), keep rendering, 16,384 cap, fixed
#      4192 max_tokens, T-051 278/278 pretest, 10k bootstrap, reusing Stage 1 C3_think & T-051 B1/SWp/C3p.
#   4. Stop all servers, verify all 8 GPUs released to 0 MiB, print receipt, STOP for dual review.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T053_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${T053_QWEN4_PY:-${QWEN4_ENV_DIR}/bin/python}"
SHM="/dev/shm/zhujie_a_group"
QWEN_DIR="${T053_QWEN_DIR:-${SHM}/Qwen3.6-27B}"
EDU_DIR="${T053_EDUARDO_DIR:-${SHM}/Eduardo-27b-3bbf17e}"
QWEN4_DIR="${T053_QWEN4_DIR:-${SHM}/Qwen4-35B-A3B}"
STUDENT_DIR="${T053_STUDENT_DIR:-${SHM}/Meta-Llama-3.1-8B-Instruct}"
RUN_DIR="${T053_RUN_DIR:-${BASE}/runs/t053_cs_bsp_27b_v1}"
WORK="${SHM}/t053_work"
SFT_DATA_DIR="${WORK}/sft_data"
BEST_ADAPTER_DIR="${WORK}/sft_best_adapter"
MERGED_MODEL_DIR="${WORK}/cs_bsp_27b_sft_merged"
TRAIN_SYNTH="${T053_TRAIN_JSONL:-${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl}"
T051_DIR="${BASE}/runs/t051_cs_bsp_dev100_v1"
PRETEST_CKPT="${T051_DIR}/pretest/pretest_ckpt.jsonl"
STAGE1_EVAL_JSONL="${RUN_DIR}/stage1_eval/transcripts/dev100_27b_eval.jsonl"
T051_CKPT_JSONL="${T051_DIR}/full/dialogues_ckpt.jsonl"

LR="${T053_SFT_LR:-2e-5}"
EPOCHS="${T053_SFT_EPOCHS:-3}"
GLOBAL_BS="${T053_SFT_GLOBAL_BS:-32}"
MAX_SEQ_LEN="${T053_SFT_MAX_SEQ_LEN:-14080}"
CONCURRENCY="${T053_CONCURRENCY:-48}"
RESUME_FROM="${T053_RESUME_FROM:-start}" # start | merge | eval

for p in "${TRAIN_SYNTH}" "${RUN_DIR}" "${WORK}"; do
  case "${p}" in *author494*|*t021_bundle*|*t049_test*) echo "ERROR forbidden path ${p}"; exit 2;; esac
done
for f in "${TRAIN_SYNTH}" "${PRETEST_CKPT}" "${STAGE1_EVAL_JSONL}" "${T051_CKPT_JSONL}"; do
  [ -f "${f}" ] || { echo "ERROR missing required input: ${f}"; exit 2; }
done

umask 077
mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/stage2_sft" "${RUN_DIR}/stage2_merge" "${RUN_DIR}/stage3_eval" "${WORK}" "${SFT_DATA_DIR}"
LOG="${RUN_DIR}/stage2_3.log"
exec > >(tee -a "${LOG}") 2>&1

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_HUB_DISABLE_TELEMETRY=1
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"

PIDS=()
ALLOC_GPUS=""
FINAL_STATUS="FAILED"
FINAL_RC=2

kill_pgid() {
  local pid="$1"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    for _ in $(seq 1 15); do kill -0 "${pid}" 2>/dev/null || return 0; sleep 1; done
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
  fi
}
stop_servers() { for pid in "${PIDS[@]:-}"; do kill_pgid "${pid}"; done; PIDS=(); }

wait_gpus_released() {
  local csv="$1"
  [[ -z "${csv}" ]] && return 0
  "${PY_EXE}" -B - "${csv}" <<'PY'
import subprocess, sys, time
targets = {int(x) for x in sys.argv[1].split(",") if x.strip()}
deadline = time.monotonic() + 90.0
while time.monotonic() < deadline:
    mem = {}
    for ln in subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True).splitlines():
        if ln.strip():
            i, m = [p.strip() for p in ln.split(",")]
            mem[int(i)] = int(m)
    if all(mem.get(g, 10**9) < 500 for g in targets):
        print("gpus_after_release: " + " | ".join(f"{g},{mem[g]}" for g in sorted(mem)), flush=True)
        sys.exit(0)
    time.sleep(2.0)
print("gpus_after_release: TIMEOUT", flush=True)
sys.exit(1)
PY
}

cleanup() {
  local rc=$?
  stop_servers
  if [[ "${FINAL_STATUS}" == "FAILED" ]]; then FINAL_RC="${rc}"; fi
  wait_gpus_released "${ALLOC_GPUS}" || true
  echo "---- stage2_3_receipt ----"
  echo "status: ${FINAL_STATUS}"
  echo "rc: ${FINAL_RC}"
  return 0
}
trap cleanup EXIT INT TERM

pick_ports() {
  "${PY_EXE}" -B - "$1" <<'PY'
import socket, sys
socks, ports = [], []
for _ in range(int(sys.argv[1])):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); s.bind(("127.0.0.1", 0))
    ports.append(s.getsockname()[1]); socks.append(s)
for s in socks: s.close()
print(" ".join(map(str, ports)))
PY
}

wait_url() {
  "${PY_EXE}" -B - "$1" "$2" "$3" "$4" <<'PY'
import os, sys, time, urllib.request
url, timeout_s, pid, label = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
deadline = time.monotonic() + timeout_s
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        raise SystemExit(f"ERROR: {label} server pid={pid} exited before ready")
    try:
        with opener.open(url, timeout=5) as r:
            if r.status == 200:
                print(f"[t053_stage2_3] server_ready={label}", flush=True); sys.exit(0)
    except Exception:
        pass
    time.sleep(2.0)
raise SystemExit(f"ERROR: timeout waiting for {label} server")
PY
}

echo "[t053_stage2_3] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) resume_from=${RESUME_FROM}"
echo "restate: T-053 card v1, inbox read to item 7: bf16, Agnes 0, speedup off, history_think=keep, SFT-only lr=${LR} epochs=${EPOCHS} global_bs=${GLOBAL_BS} max_seq_len=${MAX_SEQ_LEN}"
df -BG /data /dev/shm | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4} NR==3{printf "shm_disk_avail_gb: %s\n", $4}'

# ---------------------------------------------------------------- Step 0: CPU preflight + unit tests + anti-leakage + C3_think split
for d in "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"; do
  if [[ -L "${d}" && ! -e "${d}" ]]; then echo "ERROR: dangling cache symlink ${d}"; exit 2; fi
  [[ -L "${d}" ]] || mkdir -p "${d}"
done

"${PY_EXE}" -B - "${QWEN_DIR}" "${EDU_DIR}" "${QWEN4_DIR}" "${STUDENT_DIR}" "${QWEN4_PY}" <<'PY'
import importlib.metadata as md, shutil, sys
from pathlib import Path
mv, l2s = md.version("math-verify"), md.version("latex2sympy2-extended")
print(f"math_verify_version: {mv}\nlatex2sympy2_extended_version: {l2s}")
if mv != "0.8.0" or l2s != "1.10.2":
    raise SystemExit(f"ERROR: grading package mismatch math-verify={mv} latex2sympy2-extended={l2s}")
import peft, safetensors
print(f"peft_version: {peft.__version__}\nsafetensors_version: {safetensors.__version__}")
for label, p in zip(("qwen27b", "eduardo27b", "qwen4", "student8b"), sys.argv[1:5]):
    if not (Path(p) / "config.json").is_file():
        raise SystemExit(f"ERROR: missing {label} at {p}")
if not Path(sys.argv[5]).is_file():
    raise SystemExit("ERROR: missing vllm-qwen4 python")
shm_free_gb = shutil.disk_usage("/dev/shm").free / (1024.0 ** 3)
print(f"shm_free_gib: {shm_free_gb:.1f}")
if shm_free_gb < 100.0:
    raise SystemExit(f"ERROR: /dev/shm free {shm_free_gb:.1f} GiB < 100 GiB")
mem = [int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")][0] / 1048576.0
print(f"mem_avail_gib: {mem:.2f}")
if mem < 80.0:
    raise SystemExit(f"ERROR: MemAvailable {mem:.1f} GiB < 80 GiB")
PY

echo "== step0: unit tests + anti-leakage guard + Stage 1 C3_think 39/361 split =="
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest \
  training.cs_bsp_t053.test_cs_bsp_t053 \
  training.cs_bsp_t053.test_cs_bsp_t053_stage0 \
  training.cs_bsp_t053.test_cs_bsp_t053_stage2_3 > "${RUN_DIR}/logs/stage2_3_tests.log" 2>&1 || {
  tail -n 30 "${RUN_DIR}/logs/stage2_3_tests.log"; echo "stage2_3_tests_gate: FAIL"; exit 4; }
tail -n 5 "${RUN_DIR}/logs/stage2_3_tests.log"
echo "stage2_3_tests_gate: PASS"

CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - "${TRAIN_SYNTH}" "${STAGE1_EVAL_JSONL}" "${RUN_DIR}/stage3_eval/stage1_c3_think_budget_split.json" "${BASE}" "${RUN_DIR}" <<'PY'
import json, sys
from pathlib import Path
from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
from training.cs_bsp_t053.eval_dev100_27b import analyze_c3_think_budget_split
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET

ds = load_t051_dev100_dataset(
    base=Path(sys.argv[4]),
    run_dir=Path(sys.argv[5]),
    val_parquet=DEFAULT_T026_VAL_PARQUET,
    verify_sha256=True,
)
dev_sids = {str(p["source_id"]) for p in ds["problems"]}
train_sids = set()
with open(sys.argv[1], "r", encoding="utf-8") as f:
    for ln in f:
        if ln.strip():
            train_sids.add(str(json.loads(ln)["source_id"]))
overlap = sorted(train_sids & dev_sids)
print(f"anti_leakage_train_sids: {len(train_sids)} dev_sids: {len(dev_sids)} overlap: {len(overlap)}")
if overlap:
    raise SystemExit(f"ERROR: train/Dev-100 source_id overlap count={len(overlap)}")

sp = analyze_c3_think_budget_split(Path(sys.argv[2]), out_json=Path(sys.argv[3]))
tr = sp["token_budget_truncated"]
nt = sp["not_truncated"]
print(f"stage1_c3_think_budget_split: trunc={tr['n_dialogues']}(self={tr['self_all_gw']},auth={tr['author_all_g']}) non_trunc={nt['n_dialogues']}(self={nt['self_all_gw']},auth={nt['author_all_g']})")
PY

FREE_LINE="$("${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_DIR}")"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then echo "ERROR: expected 8 free GPUs, got ${#G[@]}"; exit 3; fi
ALLOC_GPUS="${G[0]},${G[1]},${G[2]},${G[3]},${G[4]},${G[5]},${G[6]},${G[7]}"

# Build keep SFT train/val split (deterministic seed=42, 0 Dev-100 contact)
if [[ ! -f "${SFT_DATA_DIR}/train_full.jsonl" || ! -f "${SFT_DATA_DIR}/val_full.jsonl" || "${RESUME_FROM}" == "start" ]]; then
  echo "== step0: build keep SFT train/val dataset (CPU) =="
  CUDA_VISIBLE_DEVICES="" nice -n 10 "${PY_EXE}" -B "${SCRIPT_DIR}/sft_data_27b.py" \
    --train-jsonl "${TRAIN_SYNTH}" --tokenizer-dir "${QWEN_DIR}" \
    --out-train-jsonl "${SFT_DATA_DIR}/train_full.jsonl" --out-val-jsonl "${SFT_DATA_DIR}/val_full.jsonl" \
    --out-stats-json "${RUN_DIR}/stage2_sft/sft_data_stats.json" \
    --missing-tail-policy skip --history-think keep --max-seq-len "${MAX_SEQ_LEN}" --val-share 0.05 --seed 42 \
    > "${RUN_DIR}/logs/stage2_sft_data.log" 2>&1
  grep -E '^(status|rc|sft_|tail_policy|history_think|examples_|ctx_tokens|history_anchor)' "${RUN_DIR}/logs/stage2_sft_data.log"
  "${PY_EXE}" -B - "${RUN_DIR}/stage2_sft/sft_data_stats.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
if s.get("examples_rejected_too_long", 0) != 0 or s.get("history_anchor_turns_stripped", 0) != 0:
    raise SystemExit("ERROR: SFT data truncation or anchor strip nonzero")
PY
fi

# ---------------------------------------------------------------- Step 1: Stage 2 formal 8-GPU 27B FSDP LoRA SFT
if [[ "${RESUME_FROM}" == "start" ]]; then
  echo "== stage2: formal 8-GPU 27B FSDP LoRA SFT (lr=${LR}, epochs=${EPOCHS}, global_bs=${GLOBAL_BS}) =="
  read -r P_DIST <<< "$(pick_ports 1)"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 15 > "${RUN_DIR}/logs/stage2_sft_gpu_mem.csv" &
  SAMPLER=$!
  set +e
  "${PY_EXE}" -B -m torch.distributed.run --nproc_per_node=8 --master_port="${P_DIST}" \
    "${SCRIPT_DIR}/sft_train_27b.py" \
    --base-model "${QWEN_DIR}" \
    --train-jsonl "${SFT_DATA_DIR}/train_full.jsonl" \
    --val-jsonl "${SFT_DATA_DIR}/val_full.jsonl" \
    --best-adapter-dir "${BEST_ADAPTER_DIR}" \
    --history-json "${RUN_DIR}/stage2_sft/sft_train_history.json" \
    --epochs "${EPOCHS}" --lr "${LR}" --warmup-ratio 0.10 \
    --global-batch-size "${GLOBAL_BS}" --max-tokens-per-micro 9216 --max-micro-bs 4 \
    --max-seq-len "${MAX_SEQ_LEN}" --lora-r 64 --lora-alpha 128 --seed 42 \
    > "${RUN_DIR}/logs/stage2_sft_train.log" 2>&1
  SFT_RC=$?
  set -e
  kill "${SAMPLER}" 2>/dev/null || true
  grep -E 'failfast_step=|epoch_done=|^(status|rc|best_|val_loss_epoch0|total_opt_steps|train_seconds|peak_)' "${RUN_DIR}/logs/stage2_sft_train.log" || tail -n 35 "${RUN_DIR}/logs/stage2_sft_train.log"
  "${PY_EXE}" -B - "${RUN_DIR}/logs/stage2_sft_gpu_mem.csv" <<'PY'
import collections, sys
peak = collections.defaultdict(int)
for ln in open(sys.argv[1]):
    p = ln.strip().split(",")
    if len(p) == 2:
        peak[int(p[0])] = max(peak[int(p[0])], int(p[1]))
print("sft_nvidia_smi_peak_mib: " + " | ".join(f"{k},{v}" for k, v in sorted(peak.items())))
PY
  wait_gpus_released "${ALLOC_GPUS}"
  [ "${SFT_RC}" -eq 0 ] || { echo "stage2_sft_gate: FAIL"; exit 5; }
fi

# ---------------------------------------------------------------- Step 2: CPU merge + Hard Gate A + Hard Gate B
if [[ "${RESUME_FROM}" == "start" || "${RESUME_FROM}" == "merge" ]]; then
  echo "== stage2_merge: CPU merge_and_unload (keeping ${BEST_ADAPTER_DIR}) =="
  rm -rf "${MERGED_MODEL_DIR}"
  set +e
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B "${SCRIPT_DIR}/sft_smoke_27b.py" merge \
    --base-model "${QWEN_DIR}" \
    --adapter-dir "${BEST_ADAPTER_DIR}" \
    --out-dir "${MERGED_MODEL_DIR}" \
    > "${RUN_DIR}/logs/stage2_merge.log" 2>&1
  MERGE_RC=$?
  set -e
  grep -E '^(status|rc|merged_|merge_seconds)' "${RUN_DIR}/logs/stage2_merge.log" || tail -n 20 "${RUN_DIR}/logs/stage2_merge.log"
  [ "${MERGE_RC}" -eq 0 ] || { echo "stage2_merge_gate: FAIL"; exit 6; }

  echo "== stage2_gate_a: CPU static safetensors audit (keys/visual/non-LoRA byte-exact/0 NaN) =="
  set +e
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B "${SCRIPT_DIR}/stage2_merge_gates.py" gate-a \
    --base-model "${QWEN_DIR}" \
    --merged-model "${MERGED_MODEL_DIR}" \
    --adapter-dir "${BEST_ADAPTER_DIR}" \
    --expected-missing-mtp 15 --expected-visual-keys 333 \
    --out-json "${RUN_DIR}/stage2_merge/gate_a_static.json" \
    > "${RUN_DIR}/logs/stage2_gate_a.log" 2>&1
  GA_RC=$?
  set -e
  cat "${RUN_DIR}/logs/stage2_gate_a.log"
  [ "${GA_RC}" -eq 0 ] || { echo "stage2_gate_a: FAIL (stopping before Dev-100)"; exit 7; }

  echo "== stage2_gate_b: 16 held-out val prompts merged vs base vLLM TP=2 ratio check =="
  set +e
  CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B "${SCRIPT_DIR}/stage2_merge_gates.py" gate-b-gen \
    --label merged --model-dir "${MERGED_MODEL_DIR}" --val-jsonl "${SFT_DATA_DIR}/val_full.jsonl" \
    --out-json "${RUN_DIR}/stage2_merge/gate_b_merged.json" --n-prompts 16 --tp 2 \
    --max-tokens 4192 --max-model-len 32768 --gpu-memory-utilization 0.88 --seed 42 \
    > "${RUN_DIR}/logs/stage2_gate_b_merged.log" 2>&1
  GBM_RC=$?
  set -e
  wait_gpus_released "${G[0]},${G[1]}"
  grep -E '^(status|rc|calls|failures|gate_b_)' "${RUN_DIR}/logs/stage2_gate_b_merged.log" || tail -n 20 "${RUN_DIR}/logs/stage2_gate_b_merged.log"
  [ "${GBM_RC}" -eq 0 ] || { echo "stage2_gate_b_merged: FAIL"; exit 7; }

  set +e
  CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B "${SCRIPT_DIR}/stage2_merge_gates.py" gate-b-gen \
    --label base --model-dir "${QWEN_DIR}" --val-jsonl "${SFT_DATA_DIR}/val_full.jsonl" \
    --out-json "${RUN_DIR}/stage2_merge/gate_b_base.json" --n-prompts 16 --tp 2 \
    --max-tokens 4192 --max-model-len 32768 --gpu-memory-utilization 0.88 --seed 42 \
    > "${RUN_DIR}/logs/stage2_gate_b_base.log" 2>&1
  GBB_RC=$?
  set -e
  wait_gpus_released "${G[0]},${G[1]}"
  grep -E '^(status|rc|calls|failures|gate_b_)' "${RUN_DIR}/logs/stage2_gate_b_base.log" || tail -n 20 "${RUN_DIR}/logs/stage2_gate_b_base.log"
  [ "${GBB_RC}" -eq 0 ] || { echo "stage2_gate_b_base: FAIL"; exit 7; }

  set +e
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B "${SCRIPT_DIR}/stage2_merge_gates.py" gate-b-judge \
    --merged-json "${RUN_DIR}/stage2_merge/gate_b_merged.json" \
    --base-json "${RUN_DIR}/stage2_merge/gate_b_base.json" \
    --out-json "${RUN_DIR}/stage2_merge/gate_b_val16.json" \
    > "${RUN_DIR}/logs/stage2_gate_b_judge.log" 2>&1
  GBJ_RC=$?
  set -e
  cat "${RUN_DIR}/logs/stage2_gate_b_judge.log"
  [ "${GBJ_RC}" -eq 0 ] || { echo "stage2_gate_b: FAIL (stopping before Dev-100)"; exit 7; }
fi

# ---------------------------------------------------------------- Step 3: Stage 3 Dev-100 same-batch eval (CS-BSP-27B-SFT + C7_edu27b)
echo "== stage3: Dev-100 same-batch head-to-head CS-BSP-27B-SFT vs C7_edu27b (800 dlgs, keep, cap=16384) =="
read -r P_M P_E P_4 P_S0 P_S1 <<< "$(pick_ports 5)"

setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${MERGED_MODEL_DIR}" --served-model-name tutor-cs-bsp-27b-sft --host 127.0.0.1 --port "${P_M}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/stage3_vllm_sft27b.log" 2>&1 < /dev/null &
PID_M=$!; PIDS+=("${PID_M}")

setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${EDU_DIR}" --served-model-name tutor-eduardo27b --host 127.0.0.1 --port "${P_E}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching --trust-remote-code \
  > "${RUN_DIR}/logs/stage3_vllm_eduardo27b.log" 2>&1 < /dev/null &
PID_E=$!; PIDS+=("${PID_E}")

EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then EXTRA_Q4+=("--language-model-only"); fi
setsid env CUDA_VISIBLE_DEVICES="${G[4]},${G[5]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
  > "${RUN_DIR}/logs/stage3_vllm_qwen4.log" 2>&1 < /dev/null &
PID_4=$!; PIDS+=("${PID_4}")

SPORTS=("${P_S0}" "${P_S1}"); SPIDS=()
for i in 0 1; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$((6 + i))]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-8b --host 127.0.0.1 --port "${SPORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/stage3_vllm_student_${i}.log" 2>&1 < /dev/null &
  SPIDS+=("$!"); PIDS+=("$!")
done

wait_url "http://127.0.0.1:${P_M}/v1/models" 900 "${PID_M}" cs-bsp-27b-sft
wait_url "http://127.0.0.1:${P_E}/v1/models" 900 "${PID_E}" eduardo27b
wait_url "http://127.0.0.1:${P_4}/v1/models" 900 "${PID_4}" qwen4
for i in 0 1; do wait_url "http://127.0.0.1:${SPORTS[$i]}/v1/models" 900 "${SPIDS[$i]}" "student${i}"; done

ARMCFG="${RUN_DIR}/arm_config_stage3.json"
"${PY_EXE}" -B - "${ARMCFG}" "${MERGED_MODEL_DIR}" "${EDU_DIR}" "${P_M}" "${P_E}" <<'PY'
import json, sys
out, md, ed, pm, pe = sys.argv[1:6]
cfg = {
    "CS-BSP-27B-SFT": {"model_path": md, "tokenizer_path": md, "api_base": f"http://127.0.0.1:{pm}/v1",
                       "served_model_name": "tutor-cs-bsp-27b-sft", "tutor_family": "cs_bsp_27b_sft"},
    "C7_edu27b": {"model_path": ed, "tokenizer_path": ed, "api_base": f"http://127.0.0.1:{pe}/v1",
                  "served_model_name": "tutor-eduardo27b", "tutor_family": "eduardo_27b"},
}
open(out, "w").write(json.dumps(cfg, indent=1))
PY

EVAL_START=$(date +%s)
set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/eval_dev100_27b.py" \
  --base "${BASE}" --run-dir "${RUN_DIR}" --pretest-ckpt "${PRETEST_CKPT}" --expect-pretest-keys 278 \
  --arm-config "${ARMCFG}" --eval-arms CS-BSP-27B-SFT,C7_edu27b --reuse-arms C3_think,B1,SWp,C3p \
  --reuse-arm-jsonl "${STAGE1_EVAL_JSONL}" \
  --reuse-arm-jsonl "${T051_CKPT_JSONL}" \
  --history-think keep --out-subdir stage3_eval \
  --qwen4-api-base "http://127.0.0.1:${P_4}/v1" \
  --student-api-bases "http://127.0.0.1:${SPORTS[0]}/v1,http://127.0.0.1:${SPORTS[1]}/v1" \
  --dialogues-per-problem 4 --concurrency "${CONCURRENCY}" --seed 42 --bootstrap-draws 10000 \
  > "${RUN_DIR}/logs/stage3_eval.log" 2>&1
EVAL_RC=$?
set -e
EVAL_SECONDS=$(( $(date +%s) - EVAL_START ))
echo "stage3_eval_rc: ${EVAL_RC}"
echo "stage3_eval_seconds: ${EVAL_SECONDS}"
grep -E '^(status|rc|calls|failures|dev100_|hard46_|stage3_|token_budget|context_length_stops|clamped_turns|gap_qualifier|all_clamped)' "${RUN_DIR}/logs/stage3_eval.log" || tail -n 35 "${RUN_DIR}/logs/stage3_eval.log"

stop_servers
wait_gpus_released "${ALLOC_GPUS}"
[ "${EVAL_RC}" -eq 0 ] || { echo "stage3_eval_gate: FAIL"; exit 8; }

FINAL_STATUS="STAGE2_3_DONE"; FINAL_RC=0
echo "calls: $(grep -E '^calls:' "${RUN_DIR}/logs/stage3_eval.log" | tail -n1 | awk '{print $2}')"
echo "failures: $(grep -E '^failures:' "${RUN_DIR}/logs/stage3_eval.log" | tail -n1 | awk '{print $2}')"
echo "kept_shm_artifacts: ${BEST_ADAPTER_DIR} ${MERGED_MODEL_DIR}"
echo "stage2_3_stop: done, 8 GPUs released, awaiting dual review before any test-set or /data persistence"
