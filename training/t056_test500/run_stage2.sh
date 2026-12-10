#!/usr/bin/env bash
# T-056 Stage 2 full 499-problem final exam runner (DO NOT LAUNCH until Stage 1 passes dual review!):
#   * Batch A (unique primary head-to-head, ~6.0-7.0 h): CS-BSP-27B-SFT (GPU 0-1) vs C7_edu27b
#     (GPU 2-3) problem-interleaved 499 x 4 = 1,996 segs/arm (3,992 segs), with Qwen4 (GPU 4-5)
#     and 2x Student 8B (GPU 6-7).
#   * Batch B (same-base control, ~2.5-3.0 h): release GPU 0-3 and start 2x C3_think (TP=2 each),
#     KEEPING THE EXACT SAME Qwen4 (GPU 4-5) and 2x Student 8B (GPU 6-7), run 499 x 4 = 1,996 segs.
#   * Pre-batch SHA-256 verification of all active weights + pretest_ckpt.jsonl before BOTH Batch A
#     and Batch B.
#   * Pure-CPU summary (10,000 problem-clustered bootstrap, seed=42), release all 8 GPUs to 0 MiB.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T056_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${T056_QWEN4_PY:-${QWEN4_ENV_DIR}/bin/python}"

RUN_DIR="${T056_RUN_DIR:-${BASE}/runs/t056_test500_cs_bsp_27b_v1}"
BUNDLE_DIR="${T056_BUNDLE_DIR:-${BASE}/t021_bundle}"
AUTHOR_PARQUET="${T056_AUTHOR_PARQUET:-${BASE}/data/author494_eval/test.parquet}"
PATHS_JSON="${RUN_DIR}/locks/resolved_paths.json"
WEIGHTS_LOCK_JSON="${RUN_DIR}/locks/weights_lock.json"
PRETEST_LOCK_JSON="${RUN_DIR}/locks/pretest_lock.json"
PRETEST_CKPT="${RUN_DIR}/pretest/pretest_ckpt.jsonl"
ANTI_LEAKAGE_JSON="${RUN_DIR}/locks/anti_leakage_report.json"
T049_SW_JSONL="${T056_T049_SW_JSONL:-${BASE}/runs/t049_test_sw_v1/checkpoint.jsonl}"
CONCURRENCY="${T056_CONCURRENCY:-48}"
SKIP_BATCH_A="${T056_SKIP_BATCH_A:-0}"
SKIP_BATCH_B="${T056_SKIP_BATCH_B:-0}"

umask 077
mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/full/transcripts"
LOG="${RUN_DIR}/stage2.log"
exec > >(tee -a "${LOG}") 2>&1

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/hf_cache"
export TRITON_CACHE_DIR="${BASE}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/torchinductor_cache"
export VLLM_CACHE_ROOT="${BASE}/vllm_cache"
export XDG_CACHE_HOME="${BASE}/xdg_cache"

PIDS=()
FINAL_STATUS="STAGE2_ABORTED"
FINAL_RC=1

kill_pid_group() {
  local pid="$1"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "${pid}" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
  fi
}

stop_all_servers() {
  local p
  for p in "${PIDS[@]:-}"; do
    [[ -n "${p}" ]] && kill_pid_group "${p}"
  done
  PIDS=()
}

wait_gpus_released() {
  local gcsv="$1"
  "${PY_EXE}" -B - "${gcsv}" <<'PY'
import subprocess, sys, time
want = [x.strip() for x in sys.argv[1].split(",") if x.strip()]
deadline = time.time() + 180
while time.time() < deadline:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    mem = {}
    for ln in out.strip().splitlines():
        idx, mb = [x.strip() for x in ln.split(",")[:2]]
        mem[idx] = int(mb)
    if all(mem.get(g, 999999) <= 50 for g in want):
        print("gpus_after_release: " + " | ".join(f"{g},{mem.get(g,-1)}" for g in want), flush=True)
        sys.exit(0)
    time.sleep(2.0)
sys.exit(1)
PY
}

on_exit() {
  local rc=$?
  stop_all_servers
  if [[ -n "${ALLOC_GPUS:-}" ]]; then
    wait_gpus_released "${ALLOC_GPUS}" || true
  fi
  echo "==== T056 STAGE2 FINAL ===="
  echo "status: ${FINAL_STATUS}"
  echo "rc: ${FINAL_RC}"
  exit "${FINAL_RC:-$rc}"
}
trap on_exit EXIT

pick_ports() {
  "${PY_EXE}" -B - "$1" <<'PY'
import socket, sys
n = int(sys.argv[1])
socks, ports = [], []
for _ in range(n):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    ports.append(str(s.getsockname()[1]))
    socks.append(s)
for s in socks:
    s.close()
print(" ".join(ports))
PY
}

wait_url() {
  local url="$1" timeout_s="$2" pid="$3" label="$4"
  "${PY_EXE}" -B - "${url}" "${timeout_s}" "${pid}" "${label}" <<'PY'
import os, sys, time, urllib.request
url, timeout_s, pid, label = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
deadline = time.time() + timeout_s
while time.time() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        raise SystemExit(f"ERROR: {label} process pid={pid} exited before ready")
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            if r.status == 200:
                print(f"[t056_stage2] server_ready={label}", flush=True)
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2.0)
raise SystemExit(f"ERROR: timeout waiting for {label} server at {url}")
PY
}

for f in "${PATHS_JSON}" "${WEIGHTS_LOCK_JSON}" "${PRETEST_LOCK_JSON}" "${PRETEST_CKPT}"; do
  [[ -f "${f}" ]] || { echo "ERROR: missing Stage 1 lock/pretest artifact: ${f}"; FINAL_RC=2; exit 2; }
done

QWEN36_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${PATHS_JSON}'))['qwen36_27b'])")"
EDU_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${PATHS_JSON}'))['eduardo_27b'])")"
QWEN4_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${PATHS_JSON}'))['qwen4_35b'])")"
STUDENT_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${PATHS_JSON}'))['student_8b'])")"
MERGED_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${PATHS_JSON}'))['cs_bsp_27b_sft_merged'])")"

FREE_LINE="$("${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_DIR}")"
echo "restate: T-056 card v2 + user decision 12-10 (union 499 = 493+6+0, 494 sensitivity option A), Stage 1 approved by user 12-10: bf16, Agnes 0, Qwen4 judge, history_think=keep, max_model_len=32768"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then echo "ERROR: expected 8 free GPUs, got ${#G[@]}"; FINAL_RC=3; exit 3; fi
ALLOC_GPUS="${G[0]},${G[1]},${G[2]},${G[3]},${G[4]},${G[5]},${G[6]},${G[7]}"

# Launch persistent Qwen4 (GPU 4-5) + 2x Student 8B (GPU 6-7) shared across Batch A AND Batch B
read -r P_Q4 P_S0 P_S1 <<< "$(pick_ports 3)"
EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4+=("--language-model-only")
fi
setsid env CUDA_VISIBLE_DEVICES="${G[4]},${G[5]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_Q4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
  > "${RUN_DIR}/logs/stage2_vllm_qwen4.log" 2>&1 < /dev/null &
PID_Q4=$!; PIDS+=("${PID_Q4}")

SPORTS=("${P_S0}" "${P_S1}"); SPIDS=()
for i in 0 1; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$((6 + i))]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-8b --host 127.0.0.1 --port "${SPORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/stage2_vllm_student_${i}.log" 2>&1 < /dev/null &
  SPIDS+=("$!"); PIDS+=("$!")
done

wait_url "http://127.0.0.1:${P_Q4}/v1/models" 900 "${PID_Q4}" qwen4
for i in 0 1; do wait_url "http://127.0.0.1:${SPORTS[$i]}/v1/models" 900 "${SPIDS[$i]}" "student${i}"; done
STUDENT_BASES="http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1"

# ---------------------------------------------------------------- Batch A: CS-BSP-27B-SFT vs C7_edu27b
if [[ "${SKIP_BATCH_A}" != "1" ]]; then
  echo "== stage2 batch A: verify weights/pretest locks & run CS-BSP-27B-SFT vs C7_edu27b =="
  read -r P_M P_E <<< "$(pick_ports 2)"
  setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${MERGED_DIR}" --served-model-name tutor-cs-bsp-27b-sft --host 127.0.0.1 --port "${P_M}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/stage2_vllm_sft27b.log" 2>&1 < /dev/null &
  PID_M=$!; PIDS+=("${PID_M}")

  setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${EDU_DIR}" --served-model-name tutor-eduardo27b --host 127.0.0.1 --port "${P_E}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching --trust-remote-code \
    > "${RUN_DIR}/logs/stage2_vllm_edu27b.log" 2>&1 < /dev/null &
  PID_E=$!; PIDS+=("${PID_E}")

  wait_url "http://127.0.0.1:${P_M}/v1/models" 900 "${PID_M}" cs-bsp-27b-sft
  wait_url "http://127.0.0.1:${P_E}/v1/models" 900 "${PID_E}" eduardo27b

  CFG_A="${RUN_DIR}/full/arm_config_batch_a.json"
  "${PY_EXE}" -B - "${CFG_A}" "${MERGED_DIR}" "${EDU_DIR}" "${P_M}" "${P_E}" <<'PY'
import json, os, sys
out, md, ed, pm, pe = sys.argv[1:6]
cfg = {
    "CS-BSP-27B-SFT": {"model_path": md, "tokenizer_path": md, "api_base": f"http://127.0.0.1:{pm}/v1",
                       "served_model_name": "tutor-cs-bsp-27b-sft", "tutor_family": "cs_bsp_27b_sft"},
    "C7_edu27b": {"model_path": ed, "tokenizer_path": ed, "api_base": f"http://127.0.0.1:{pe}/v1",
                  "served_model_name": "tutor-eduardo27b", "tutor_family": "eduardo_27b"},
}
fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
PY

  "${PY_EXE}" -B "${SCRIPT_DIR}/eval_test500.py" \
    --mode full --bundle-dir "${BUNDLE_DIR}" --author-parquet "${AUTHOR_PARQUET}" \
    --run-dir "${RUN_DIR}" --pretest-ckpt "${PRETEST_CKPT}" --expect-pretest-keys 1982 \
    --arm-config "${CFG_A}" --eval-arms CS-BSP-27B-SFT,C7_edu27b \
    --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" --student-api-bases "${STUDENT_BASES}" \
    --dialogues-per-problem 4 --concurrency "${CONCURRENCY}" --seed 42 --max-segment-retries 2 \
    --weights-lock-json "${WEIGHTS_LOCK_JSON}" --lock-paths-json "${PATHS_JSON}" \
    --lock-required-keys "sft_best_adapter_backup,cs_bsp_27b_sft_merged,eduardo_27b,qwen36_27b,qwen4_35b,student_8b" \
    --pretest-lock-json "${PRETEST_LOCK_JSON}" --ckpt-name test500_eval.jsonl

  kill_pid_group "${PID_M}"
  kill_pid_group "${PID_E}"
  wait_gpus_released "${G[0]},${G[1]},${G[2]},${G[3]}"
  PIDS=("${PID_Q4}" "${SPIDS[0]}" "${SPIDS[1]}")
fi

# ---------------------------------------------------------------- Batch B: 2x C3_think on SAME Qwen4 + Student 8B
if [[ "${SKIP_BATCH_B}" != "1" ]]; then
  echo "== stage2 batch B: verify weights/pretest locks & run 2x C3_think =="
  read -r P_C0 P_C1 <<< "$(pick_ports 2)"
  setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${QWEN36_DIR}" --served-model-name tutor-c3-think --host 127.0.0.1 --port "${P_C0}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/stage2_vllm_c3_0.log" 2>&1 < /dev/null &
  PID_C0=$!; PIDS+=("${PID_C0}")

  setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${QWEN36_DIR}" --served-model-name tutor-c3-think --host 127.0.0.1 --port "${P_C1}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/stage2_vllm_c3_1.log" 2>&1 < /dev/null &
  PID_C1=$!; PIDS+=("${PID_C1}")

  wait_url "http://127.0.0.1:${P_C0}/v1/models" 900 "${PID_C0}" c3-think-0
  wait_url "http://127.0.0.1:${P_C1}/v1/models" 900 "${PID_C1}" c3-think-1

  CFG_B="${RUN_DIR}/full/arm_config_batch_b.json"
  "${PY_EXE}" -B - "${CFG_B}" "${QWEN36_DIR}" "${P_C0}" "${P_C1}" <<'PY'
import json, os, sys
out, qd, p0, p1 = sys.argv[1:5]
cfg = {
    "C3_think": {
        "model_path": qd,
        "tokenizer_path": qd,
        "api_base": f"http://127.0.0.1:{p0}/v1",
        "api_bases": [f"http://127.0.0.1:{p0}/v1", f"http://127.0.0.1:{p1}/v1"],
        "served_model_name": "tutor-c3-think",
        "tutor_family": "qwen36_27b",
    },
}
fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
PY

  "${PY_EXE}" -B "${SCRIPT_DIR}/eval_test500.py" \
    --mode full --bundle-dir "${BUNDLE_DIR}" --author-parquet "${AUTHOR_PARQUET}" \
    --run-dir "${RUN_DIR}" --pretest-ckpt "${PRETEST_CKPT}" --expect-pretest-keys 1982 \
    --arm-config "${CFG_B}" --eval-arms C3_think \
    --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" --student-api-bases "${STUDENT_BASES}" \
    --dialogues-per-problem 4 --concurrency "${CONCURRENCY}" --seed 42 --max-segment-retries 2 \
    --weights-lock-json "${WEIGHTS_LOCK_JSON}" --lock-paths-json "${PATHS_JSON}" \
    --lock-required-keys "sft_best_adapter_backup,cs_bsp_27b_sft_merged,eduardo_27b,qwen36_27b,qwen4_35b,student_8b" \
    --pretest-lock-json "${PRETEST_LOCK_JSON}" --ckpt-name test500_eval.jsonl
fi

stop_all_servers
wait_gpus_released "${ALLOC_GPUS}"

echo "== stage2 CPU summary (10,000 problem-clustered bootstrap, seed=42) =="
EXTRA_SW=()
if [[ -f "${T049_SW_JSONL}" ]]; then EXTRA_SW+=(--t049-sw-jsonl "${T049_SW_JSONL}"); fi
echo "t049_sw_jsonl_present: $([[ -f "${T049_SW_JSONL}" ]] && echo True || echo False)"
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B "${SCRIPT_DIR}/summarize_test500.py" \
  --eval-jsonl "${RUN_DIR}/full/transcripts/test500_eval.jsonl" \
  --arms CS-BSP-27B-SFT,C7_edu27b,C3_think \
  --anti-leakage-json "${ANTI_LEAKAGE_JSON}" \
  "${EXTRA_SW[@]}" \
  --out-json "${RUN_DIR}/full/t056_stage2_summary.json" \
  --seed 42 --bootstrap-draws 10000

FINAL_STATUS="T056_STAGE2_DONE"
FINAL_RC=0
echo "stage2_stop: Stage 2 complete, 8 GPUs released to 0 MiB, STOP for dual review"
