#!/usr/bin/env bash
# T-053 stage 1 (inbox item 5): history-think = keep, bf16, Agnes 0, speedup off.
#   bash run_stage1.sh step0   -> pure CPU step 0 only (0 GPU, no vLLM)
#   bash run_stage1.sh smoke   -> 8-GPU 2-step 27B SFT smoke + merge + vLLM TP=2 load + cleanup only
#                                 (skips already-completed Dev-100 eval)
#   bash run_stage1.sh full    -> step 0, then 8-GPU Dev-100 eval (C3_think + C7_edu27b) and the
#                                 2-step 27B SFT smoke; exits before any service if step 0 fails.
# Stops after the receipt; never starts stage 2.
set -euo pipefail

MODE="${1:-full}"
case "${MODE}" in step0|smoke|full) ;; *) echo "usage: run_stage1.sh step0|smoke|full"; exit 2;; esac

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
SMOKE="${WORK}/smoke_tmp"
TRAIN="${T053_TRAIN_JSONL:-${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl}"
T051_DIR="${BASE}/runs/t051_cs_bsp_dev100_v1"
PRETEST_CKPT="${T051_DIR}/pretest/pretest_ckpt.jsonl"
CONCURRENCY="${T053_CONCURRENCY:-48}"

for p in "${TRAIN}" "${RUN_DIR}" "${WORK}"; do
  case "${p}" in *author494*|*t021_bundle*|*t049_test*) echo "ERROR forbidden path ${p}"; exit 2;; esac
done
[ -f "${TRAIN}" ] || { echo "ERROR missing ${TRAIN}"; exit 2; }

umask 077
mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/precheck" "${WORK}"
LOG="${RUN_DIR}/stage1_${MODE}.log"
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
  if [[ -d "${SMOKE}" ]]; then
    "${PY_EXE}" -B "${SCRIPT_DIR}/sft_smoke_27b.py" cleanup --dir "${SMOKE}" >/dev/null 2>&1 || true
  fi
  wait_gpus_released "${ALLOC_GPUS}" || true
  echo "---- stage1_receipt (${MODE}) ----"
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
                print(f"[t053_stage1] server_ready={label}", flush=True); sys.exit(0)
    except Exception:
        pass
    time.sleep(2.0)
raise SystemExit(f"ERROR: timeout waiting for {label} server")
PY
}

echo "[t053_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) mode=${MODE}"
echo "restate: T-053 card v1, inbox read to item 5: bf16, Agnes 0, speedup off, history_think=keep, step0 mode=${MODE}"
df -BG /data /dev/shm | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4} NR==3{printf "shm_disk_avail_gb: %s\n", $4}'

# ---------------------------------------------------------------- step 0 (pure CPU)
for d in "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"; do
  if [[ -L "${d}" && ! -e "${d}" ]]; then echo "ERROR: dangling cache symlink ${d}"; exit 2; fi
  [[ -L "${d}" ]] || mkdir -p "${d}"
done

"${PY_EXE}" -B - "${QWEN_DIR}" "${EDU_DIR}" "${QWEN4_DIR}" "${STUDENT_DIR}" "${QWEN4_PY}" <<'PY'
import importlib.metadata as md, sys
from pathlib import Path
mv, l2s = md.version("math-verify"), md.version("latex2sympy2-extended")
print(f"math_verify_version: {mv}\nlatex2sympy2_extended_version: {l2s}")
if mv != "0.8.0" or l2s != "1.10.2":
    raise SystemExit(f"ERROR: grading package mismatch math-verify={mv} latex2sympy2-extended={l2s}")
for label, p in zip(("qwen27b", "eduardo27b", "qwen4", "student8b"), sys.argv[1:5]):
    if not (Path(p) / "config.json").is_file():
        raise SystemExit(f"ERROR: missing {label} at {p}")
    print(f"model_dir_ok_{label}: {p}")
if not Path(sys.argv[5]).is_file():
    raise SystemExit("ERROR: missing vllm-qwen4 python")
mem = [int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")][0] / 1048576.0
print(f"mem_avail_gib: {mem:.2f}")
if mem < 80.0:
    raise SystemExit(f"ERROR: MemAvailable {mem:.1f} GiB < 80 GiB")
PY

if [[ "${MODE}" != "smoke" ]]; then
echo "== step0: imports + unit tests + template probes + close-only gate + keep inventory =="
set +e
CUDA_VISIBLE_DEVICES="" nice -n 10 "${PY_EXE}" -B "${SCRIPT_DIR}/precheck_cli.py" \
  --train-jsonl "${TRAIN}" --out-json "${RUN_DIR}/precheck/precheck_report.json" \
  --qwen-dir "${QWEN_DIR}" --eduardo-dir "${EDU_DIR}" > "${RUN_DIR}/logs/step0_precheck.log" 2>&1
PRE_RC=$?
set -e
grep -E '^(status|rc|failed_steps|tests_|dpo_gradient|probe_|gate_|info_|inv_sft|inv_ctx_tokens_keep)' "${RUN_DIR}/logs/step0_precheck.log" || tail -n 20 "${RUN_DIR}/logs/step0_precheck.log"
"${PY_EXE}" -B - "${RUN_DIR}/precheck/precheck_report.json" "${PRE_RC}" <<'PY'
import json, sys
rep = json.load(open(sys.argv[1])); bad = []
if int(sys.argv[2]) != 0 or rep.get("status") != "DONE": bad.append("precheck_status")
t = rep["steps"].get("tests") or {}
if t.get("n_failures") or t.get("n_errors"): bad.append("tests_failed")
if t.get("dpo_gradient_test_skipped"): bad.append("dpo_gradient_test_skipped")
if any("rollout" in s.lower() for s in t.get("skipped_tests", [])): bad.append("rollout_tests_skipped")
pr = rep["steps"].get("probe") or {}
if not (pr.get("train_eval_parity") or {}).get("all_tokens_identical"): bad.append("train_eval_tokens_not_identical")
co = rep["steps"].get("close_only") or {}
if not co.get("gate_pass"): bad.append("close_only_gate")
rt = rep["steps"].get("sft_runtime") or {}
if not rt.get("gate_pass"): bad.append("sft_runtime")
keep = ((rep["steps"].get("inventory") or {}).get("context_token_lengths") or {}).get("keep") or {}
if int(keep.get("max_tokens", 0)) <= 0 or int(keep.get("max_tokens", 999999)) > 32768: bad.append("keep_max_tokens_out_of_range")
if keep.get("history_anchor_turns_stripped", 1) != 0: bad.append("keep_history_anchor_stripped")
print("step0_precheck_gate: " + ("PASS" if not bad else "FAIL " + ",".join(bad)))
sys.exit(0 if not bad else 4)
PY

SEQ_LEN="$("${PY_EXE}" -B - "${RUN_DIR}/precheck/precheck_report.json" <<'PY'
import json, math, sys
rep = json.load(open(sys.argv[1]))
keep = ((rep["steps"].get("inventory") or {}).get("context_token_lengths") or {}).get("keep") or {}
mx = int(keep.get("max_tokens", 0))
if mx <= 0 or mx > 32768:
    raise SystemExit(f"ERROR: invalid keep max_tokens={mx}")
print(int(math.ceil(mx / 256.0) * 256))
PY
)"
echo "sft_max_seq_len_chosen: ${SEQ_LEN}"

CUDA_VISIBLE_DEVICES="" nice -n 10 "${PY_EXE}" -B "${SCRIPT_DIR}/verify_weights_templates.py" \
  --qwen-dir "${QWEN_DIR}" --eduardo-dir "${EDU_DIR}" \
  --out-json "${RUN_DIR}/precheck/weights_templates.json" > "${RUN_DIR}/logs/step0_weights.log" 2>&1 || {
  tail -n 15 "${RUN_DIR}/logs/step0_weights.log"; echo "step0_weights_gate: FAIL"; exit 4; }
grep -E '^(status|rc|eduardo27b_|qwen27b_|template_|enable_thinking|think_open|eval_loop|preflight_ok)' "${RUN_DIR}/logs/step0_weights.log"
echo "step0_weights_gate: PASS"
else
  SEQ_LEN="${T053_SMOKE_SEQ_LEN:-14080}"
  echo "sft_max_seq_len_chosen: ${SEQ_LEN}"
fi

echo "== step0: SFT data under keep (CPU) =="
mkdir -p "${SMOKE}"
set +e
CUDA_VISIBLE_DEVICES="" nice -n 10 "${PY_EXE}" -B "${SCRIPT_DIR}/sft_data_27b.py" \
  --train-jsonl "${TRAIN}" --tokenizer-dir "${QWEN_DIR}" \
  --out-train-jsonl "${SMOKE}/train_full.jsonl" --out-val-jsonl "${SMOKE}/val_full.jsonl" \
  --out-stats-json "${RUN_DIR}/precheck/sft_data_stats_keep.json" \
  --missing-tail-policy skip --history-think keep --max-seq-len "${SEQ_LEN}" > "${RUN_DIR}/logs/step0_sft_data.log" 2>&1
DATA_RC=$?
set -e
grep -E '^(status|rc|sft_|tail_policy|history_think|turns_tail|examples_|ctx_tokens|history_anchor)' "${RUN_DIR}/logs/step0_sft_data.log" || tail -n 15 "${RUN_DIR}/logs/step0_sft_data.log"
[ "${DATA_RC}" -eq 0 ] || { echo "step0_sft_data_gate: FAIL"; exit 4; }
"${PY_EXE}" -B - "${RUN_DIR}/precheck/sft_data_stats_keep.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
if s.get("examples_rejected_too_long", 0) != 0:
    raise SystemExit(f"ERROR: truncation/rejection nonzero: {s.get('examples_rejected_too_long')}")
if s.get("history_anchor_turns_stripped", 0) != 0:
    raise SystemExit(f"ERROR: history anchors stripped: {s.get('history_anchor_turns_stripped')}")
PY
echo "step0_sft_data_gate: PASS"

if [[ "${MODE}" == "step0" ]]; then
  "${PY_EXE}" -B "${SCRIPT_DIR}/sft_smoke_27b.py" cleanup --dir "${SMOKE}" >/dev/null 2>&1 || true
  FINAL_STATUS="STEP0_DONE"; FINAL_RC=0
  echo "calls: 0"; echo "failures: 0"
  exit 0
fi

# ---------------------------------------------------------------- 8-GPU part
FREE_LINE="$("${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_DIR}")"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then echo "ERROR: expected 8 free GPUs, got ${#G[@]}"; exit 3; fi
ALLOC_GPUS="${G[0]},${G[1]},${G[2]},${G[3]},${G[4]},${G[5]},${G[6]},${G[7]}"

if [[ "${MODE}" == "full" ]]; then
read -r P_Q P_E P_4 P_S0 P_S1 <<< "$(pick_ports 5)"
setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN_DIR}" --served-model-name tutor-qwen27b --host 127.0.0.1 --port "${P_Q}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_qwen27b.log" 2>&1 < /dev/null &
PID_Q=$!; PIDS+=("${PID_Q}")

setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${EDU_DIR}" --served-model-name tutor-eduardo27b --host 127.0.0.1 --port "${P_E}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching --trust-remote-code \
  > "${RUN_DIR}/logs/vllm_eduardo27b.log" 2>&1 < /dev/null &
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
  > "${RUN_DIR}/logs/vllm_qwen4.log" 2>&1 < /dev/null &
PID_4=$!; PIDS+=("${PID_4}")
SPORTS=("${P_S0}" "${P_S1}"); SPIDS=()
for i in 0 1; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$((6 + i))]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-8b --host 127.0.0.1 --port "${SPORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/vllm_student_${i}.log" 2>&1 < /dev/null &
  SPIDS+=("$!"); PIDS+=("$!")
done
wait_url "http://127.0.0.1:${P_Q}/v1/models" 900 "${PID_Q}" qwen27b
wait_url "http://127.0.0.1:${P_E}/v1/models" 900 "${PID_E}" eduardo27b
wait_url "http://127.0.0.1:${P_4}/v1/models" 900 "${PID_4}" qwen4
for i in 0 1; do wait_url "http://127.0.0.1:${SPORTS[$i]}/v1/models" 900 "${SPIDS[$i]}" "student${i}"; done

ARMCFG="${RUN_DIR}/arm_config_stage1.json"
"${PY_EXE}" -B - "${ARMCFG}" "${QWEN_DIR}" "${EDU_DIR}" "${P_Q}" "${P_E}" <<'PY'
import json, sys
out, qd, ed, pq, pe = sys.argv[1:6]
cfg = {
    "C3_think": {"model_path": qd, "tokenizer_path": qd, "api_base": f"http://127.0.0.1:{pq}/v1",
                 "served_model_name": "tutor-qwen27b", "tutor_family": "judge_27b"},
    "C7_edu27b": {"model_path": ed, "tokenizer_path": ed, "api_base": f"http://127.0.0.1:{pe}/v1",
                  "served_model_name": "tutor-eduardo27b", "tutor_family": "eduardo_27b"},
}
open(out, "w").write(json.dumps(cfg, indent=1))
PY

echo "== stage1: Dev-100 eval C3_think + C7_edu27b (history_think=keep) =="
EVAL_START=$(date +%s)
set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/eval_dev100_27b.py" \
  --base "${BASE}" --run-dir "${RUN_DIR}" --pretest-ckpt "${PRETEST_CKPT}" --expect-pretest-keys 278 \
  --arm-config "${ARMCFG}" --eval-arms C3_think,C7_edu27b --reuse-arms B1,SWp,C3p \
  --reuse-arm-jsonl "${T051_DIR}/full/dialogues_ckpt.jsonl" \
  --history-think keep --out-subdir stage1_eval \
  --qwen4-api-base "http://127.0.0.1:${P_4}/v1" \
  --student-api-bases "http://127.0.0.1:${SPORTS[0]}/v1,http://127.0.0.1:${SPORTS[1]}/v1" \
  --dialogues-per-problem 4 --concurrency "${CONCURRENCY}" --seed 42 --bootstrap-draws 10000 \
  > "${RUN_DIR}/logs/stage1_eval.log" 2>&1
EVAL_RC=$?
set -e
EVAL_SECONDS=$(( $(date +%s) - EVAL_START ))
echo "eval_rc: ${EVAL_RC}"
echo "eval_seconds: ${EVAL_SECONDS}"
grep -E '^(status|rc|calls|failures|dev100_|hard46_|lifeline_|token_budget|context_length_stops|clamped_turns|gap_qualifier|all_clamped)' "${RUN_DIR}/logs/stage1_eval.log" || tail -n 30 "${RUN_DIR}/logs/stage1_eval.log"

stop_servers
wait_gpus_released "${ALLOC_GPUS}"
[ "${EVAL_RC}" -eq 0 ] || { echo "stage1_eval_gate: FAIL"; exit 5; }
fi

# ---------------------------------------------------------------- 2-step 27B SFT smoke
echo "== stage1: 2-step 8-GPU 27B LoRA SFT smoke (SFT only; DPO smoke not part of this stage) =="
"${PY_EXE}" -B - "${SMOKE}/train_full.jsonl" "${SMOKE}/train_smoke.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rows.sort(key=lambda r: -int(r["n_total_tokens"]))
sel = rows[:8] + rows[8:64]
with open(sys.argv[2], "w") as f:
    for r in sel:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"smoke_examples: {len(sel)} longest_tokens: {int(rows[0]['n_total_tokens'])}")
PY
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > "${RUN_DIR}/logs/smoke_gpu_mem.csv" &
SAMPLER=$!
read -r P_D <<< "$(pick_ports 1)"
set +e
"${PY_EXE}" -B -m torch.distributed.run --nproc_per_node=8 --master_port="${P_D}" \
  "${SCRIPT_DIR}/sft_smoke_27b.py" train --base-model "${QWEN_DIR}" \
  --train-jsonl "${SMOKE}/train_smoke.jsonl" --adapter-dir "${SMOKE}/adapter" \
  --steps 2 --backend fsdp --max-seq-len "${SEQ_LEN}" > "${RUN_DIR}/logs/smoke_train.log" 2>&1
TRAIN_RC=$?
set -e
kill "${SAMPLER}" 2>/dev/null || true
grep -E '^(status|rc|calls|failures|trainable_params|steps|loss_|step_seconds_max|peak_|backend)' "${RUN_DIR}/logs/smoke_train.log" || tail -n 30 "${RUN_DIR}/logs/smoke_train.log"
"${PY_EXE}" -B - "${RUN_DIR}/logs/smoke_gpu_mem.csv" <<'PY'
import collections, sys
peak = collections.defaultdict(int)
for ln in open(sys.argv[1]):
    p = ln.strip().split(",")
    if len(p) == 2:
        peak[int(p[0])] = max(peak[int(p[0])], int(p[1]))
print("smoke_nvidia_smi_peak_mib: " + " | ".join(f"{k},{v}" for k, v in sorted(peak.items())))
PY
[ "${TRAIN_RC}" -eq 0 ] || { echo "smoke_train_gate: FAIL"; exit 6; }
wait_gpus_released "${ALLOC_GPUS}"

set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/sft_smoke_27b.py" merge --base-model "${QWEN_DIR}" \
  --adapter-dir "${SMOKE}/adapter" --out-dir "${SMOKE}/merged" > "${RUN_DIR}/logs/smoke_merge.log" 2>&1
MERGE_RC=$?
set -e
grep -E '^(status|rc|merged_|merge_seconds)' "${RUN_DIR}/logs/smoke_merge.log" || tail -n 20 "${RUN_DIR}/logs/smoke_merge.log"
[ "${MERGE_RC}" -eq 0 ] || { echo "smoke_merge_gate: FAIL"; exit 6; }

set +e
CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B "${SCRIPT_DIR}/sft_smoke_27b.py" vllm-smoke \
  --model-dir "${SMOKE}/merged" --tp 2 --n-prompts 2 --max-tokens 4192 \
  --max-model-len 32768 --gpu-memory-utilization 0.85 > "${RUN_DIR}/logs/smoke_vllm.log" 2>&1
VLLM_RC=$?
set -e
grep -E '^(status|rc|failures|think_closed|vllm_)|^peak_alloc' "${RUN_DIR}/logs/smoke_vllm.log" || tail -n 20 "${RUN_DIR}/logs/smoke_vllm.log"
[ "${VLLM_RC}" -eq 0 ] || { echo "smoke_vllm_gate: FAIL"; exit 6; }

"${PY_EXE}" -B "${SCRIPT_DIR}/sft_smoke_27b.py" cleanup --dir "${SMOKE}"
wait_gpus_released "${ALLOC_GPUS}"
if [[ "${MODE}" == "smoke" ]]; then
  FINAL_STATUS="STAGE1_SMOKE_DONE"; FINAL_RC=0
  echo "calls: 0"
  echo "failures: 0"
else
  FINAL_STATUS="STAGE1_DONE"; FINAL_RC=0
  echo "calls: $(grep -E '^calls:' "${RUN_DIR}/logs/stage1_eval.log" | tail -n1 | awk '{print $2}')"
  echo "failures: $(grep -E '^failures:' "${RUN_DIR}/logs/stage1_eval.log" | tail -n1 | awk '{print $2}')"
fi
echo "stage1_stop: done, nothing else is started (stage 2 needs review)"
