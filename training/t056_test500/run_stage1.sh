#!/usr/bin/env bash
# T-056 Stage 1 runner (Pro 5000, 8 GPUs, ~40-60 min, STOP after completion for dual review):
#   0. Check 8 free GPUs (< 500 MiB, no procs), bf16, math-verify==0.8.0,
#      latex2sympy2-extended==1.10.2, cache symlinks, and run all T-056 synthetic unit tests.
#   1. Verify T-053 locked adapter (23b4df39...) & merged shards (4fc7b022... / 61818ebf...;
#      CPU 30s re-merge to /dev/shm if absent), hash-lock all 5 model directories -> weights_lock.json.
#   2. Step 0 anti-leakage check (T-041 / author_overlap.py): 722 actual SFT problems & 900 pool
#      vs 500 test original problems & 1,982 variants; rc=2 stop on any 722 collision; verify
#      500 union / 492 inter / 1,982 posttest items.
#   3. Unified bf16 + Qwen4 pretest over all 1,982 items x 16 samples (T-039 n=8x2 batched on
#      GPU 4-5 Qwen4 + 6x Student 8B on GPU 0-3,6-7), lock pretest_ckpt.jsonl sha256, report
#      descriptive correlation vs T-049 pretest on 492 intersection.
#   4. 5-problem x 1-seg smoke across all 3 arms (CS-BSP-27B-SFT, C7_edu27b, C3_think) sharing
#      the EXACT same GPU 4-5 Qwen4 + GPU 6-7 2x Student 8B; ZERO G/W printed; stored in smoke/.
#   5. Stop all vLLM servers, verify all 8 GPUs released to 0 MiB, print machine receipt, STOP.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T056_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${T056_QWEN4_PY:-${QWEN4_ENV_DIR}/bin/python}"
SHM="/dev/shm/zhujie_a_group"

RUN_DIR="${T056_RUN_DIR:-${BASE}/runs/t056_test500_cs_bsp_27b_v1}"
BUNDLE_DIR="${T056_BUNDLE_DIR:-${BASE}/t021_bundle}"
AUTHOR_PARQUET="${T056_AUTHOR_PARQUET:-${BASE}/data/author494_eval/test.parquet}"
T053_RUN_DIR="${BASE}/runs/t053_cs_bsp_27b_v1"
ADAPTER_BACKUP_DIR="${T053_RUN_DIR}/sft_best_adapter_backup"
SHM_MERGED_DIR="${SHM}/t053_work/cs_bsp_27b_sft_merged"
TRAIN_SYNTH="${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl"
SFT_TRAIN_JSONL="${SHM}/t053_work/sft_data/train_full.jsonl"
SFT_VAL_JSONL="${SHM}/t053_work/sft_data/val_full.jsonl"
VAL_IDS_JSON="${T053_RUN_DIR}/stage2_sft/val_347_ids.json"
T041_PRIVATE_JSON="${BASE}/runs/t041_overlap_20261205_v1/matched_ids_private.json"
CONCURRENCY="${T056_CONCURRENCY:-48}"

umask 077
mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/locks" "${RUN_DIR}/pretest" "${RUN_DIR}/smoke"
LOG="${RUN_DIR}/stage1.log"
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
FINAL_STATUS="STAGE1_ABORTED"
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
print("gpus_after_release_timeout: " + " | ".join(f"{g},{mem.get(g,-1)}" for g in want), flush=True)
sys.exit(1)
PY
}

on_exit() {
  local rc=$?
  stop_all_servers
  if [[ -n "${ALLOC_GPUS:-}" ]]; then
    wait_gpus_released "${ALLOC_GPUS}" || true
  fi
  echo "==== T056 STAGE1 FINAL ===="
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
                print(f"[t056_stage1] server_ready={label}", flush=True)
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2.0)
raise SystemExit(f"ERROR: timeout waiting for {label} server at {url}")
PY
}

echo "[t056_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "restate: T-056 card v2 + user decision 12-10 (union 499 = 493+6+0), inbox read to item 2: bf16, Agnes 0, Qwen4 judge, math-verify==0.8.0, latex2sympy2_extended==1.10.2, history_think=keep, max_model_len=32768"
df -BG /data /dev/shm | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4} NR==3{printf "shm_disk_avail_gb: %s\n", $4}'

# ---------------------------------------------------------------- Step 0: Preflight, env versions, unit tests, 8 free GPUs
for d in "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"; do
  if [[ -L "${d}" && ! -e "${d}" ]]; then echo "ERROR: dangling cache symlink ${d}"; FINAL_RC=2; exit 2; fi
  [[ -L "${d}" ]] || mkdir -p "${d}"
done

"${PY_EXE}" -B - "${QWEN4_PY}" "${BUNDLE_DIR}" "${AUTHOR_PARQUET}" "${ADAPTER_BACKUP_DIR}" "${TRAIN_SYNTH}" <<'PY'
import importlib.metadata as md, sys
from pathlib import Path
mv, l2s = md.version("math-verify"), md.version("latex2sympy2-extended")
print(f"math_verify_version: {mv}")
print(f"latex2sympy2_extended_version: {l2s}")
if mv != "0.8.0" or l2s != "1.10.2":
    raise SystemExit(f"ERROR: grading package mismatch math-verify={mv} latex2sympy2-extended={l2s}")
for label, p in zip(("qwen4_py", "bundle_dir", "author_parquet", "adapter_backup", "train_synth"), sys.argv[1:6]):
    if not Path(p).exists():
        raise SystemExit(f"ERROR: missing required {label} at {p}")
PY

echo "== step0: Pro 5000 unit tests =="
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest \
  training.t056_test500.test_t056_test500 > "${RUN_DIR}/logs/stage1_tests.log" 2>&1 || {
  tail -n 40 "${RUN_DIR}/logs/stage1_tests.log"
  echo "stage1_unit_tests: FAIL"
  FINAL_STATUS="STAGE1_UNIT_TESTS_FAIL"
  FINAL_RC=4
  exit 4
}
tail -n 5 "${RUN_DIR}/logs/stage1_tests.log"
echo "stage1_unit_tests: PASS"

FREE_LINE="$("${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_DIR}")"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then
  echo "ERROR: expected 8 free GPUs (< 500 MiB, no procs), got ${#G[@]}"
  FINAL_STATUS="STAGE1_GPUS_NOT_FREE"
  FINAL_RC=3
  exit 3
fi
ALLOC_GPUS="${G[0]},${G[1]},${G[2]},${G[3]},${G[4]},${G[5]},${G[6]},${G[7]}"

# ---------------------------------------------------------------- Step 1: Resolve paths & SHA-256 lock all 5 weights + adapter
echo "== step1: verify T-053 adapter/merged & SHA-256 lock all 5 models =="
PATHS_JSON="${RUN_DIR}/locks/resolved_paths.json"
WEIGHTS_LOCK_JSON="${RUN_DIR}/locks/weights_lock.json"

CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - \
  "${BASE}" "${SHM}" "${ADAPTER_BACKUP_DIR}" "${SHM_MERGED_DIR}" "${PATHS_JSON}" "${WEIGHTS_LOCK_JSON}" <<'PY'
import json, os, sys
from pathlib import Path
from training.t056_test500.weights_lock import lock_all_weights, resolve_model_dir

base, shm, ad_dir, shm_merged, paths_out, lock_out = [Path(x) for x in sys.argv[1:7]]

qwen36 = resolve_model_dir([
    Path(os.environ.get("T056_QWEN36_DIR", "")) if os.environ.get("T056_QWEN36_DIR") else base / "weights" / "Qwen3.6-27B",
    base / "weights" / "Qwen3.6-27B",
    shm / "Qwen3.6-27B",
])
edu27b = resolve_model_dir([
    Path(os.environ.get("T056_EDUARDO_DIR", "")) if os.environ.get("T056_EDUARDO_DIR") else base / "weights" / "Eduardo-27b-3bbf17e",
    base / "weights" / "Eduardo-27b-3bbf17e",
    shm / "Eduardo-27b-3bbf17e",
])
qwen4 = resolve_model_dir([
    Path(os.environ.get("T056_QWEN4_DIR", "")) if os.environ.get("T056_QWEN4_DIR") else base / "weights" / "Qwen4-35B-A3B",
    base / "weights" / "Qwen4-35B-A3B",
    shm / "Qwen4-35B-A3B",
])
student = resolve_model_dir([
    Path(os.environ.get("T056_STUDENT_DIR", "")) if os.environ.get("T056_STUDENT_DIR") else base / "weights" / "Meta-Llama-3.1-8B-Instruct",
    base / "weights" / "Meta-Llama-3.1-8B-Instruct",
    shm / "Meta-Llama-3.1-8B-Instruct",
])

lock_doc = lock_all_weights(
    adapter_backup_dir=ad_dir,
    shm_merged_dir=shm_merged,
    qwen36_27b_dir=qwen36,
    eduardo_27b_dir=edu27b,
    qwen4_35b_dir=qwen4,
    student_8b_dir=student,
    out_lock_json=lock_out,
    allow_cpu_remerge=True,
    require_shm_prefix="/dev/shm/",
)
resolved = {
    "sft_best_adapter_backup": str(ad_dir),
    "cs_bsp_27b_sft_merged": str(shm_merged),
    "eduardo_27b": str(edu27b),
    "qwen36_27b": str(qwen36),
    "qwen4_35b": str(qwen4),
    "student_8b": str(student),
}
fd = os.open(paths_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as f:
    json.dump(resolved, f, indent=2, sort_keys=True)

print(f"sft_remerged: {lock_doc['remerged']}")
for name, info in sorted(lock_doc["models"].items()):
    print(
        f"weight_lock_{name}: manifest_sha256={info['manifest_sha256']} "
        f"files={info['n_files']} bytes={info['total_bytes']} "
        f"elapsed_s={info['elapsed_seconds']} realpath={info['realpath']}"
    )
PY

QWEN36_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${PATHS_JSON}'))['qwen36_27b'])")"
EDU_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${PATHS_JSON}'))['eduardo_27b'])")"
QWEN4_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${PATHS_JSON}'))['qwen4_35b'])")"
STUDENT_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${PATHS_JSON}'))['student_8b'])")"
MERGED_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${PATHS_JSON}'))['cs_bsp_27b_sft_merged'])")"

# ---------------------------------------------------------------- Step 2: 500-problem union & Step 0 anti-leakage hard gate
echo "== step2: 500-problem union verification & Step 0 anti-leakage hard check =="
set +e
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - \
  "${BUNDLE_DIR}" "${AUTHOR_PARQUET}" "${TRAIN_SYNTH}" \
  "${SFT_TRAIN_JSONL}" "${SFT_VAL_JSONL}" "${VAL_IDS_JSON}" \
  "${T041_PRIVATE_JSON}" "${RUN_DIR}/locks" <<'PY'
import json, os, sys
from pathlib import Path
from training.t056_test500.anti_leakage import extract_t053_train_sets, run_anti_leakage_check
from training.t056_test500.dataset_500 import build_test500_union, slice_test500_scopes

bundle_dir, au_pq, synth_p, sft_tr, sft_va, val_ids, t041_priv, out_dir = [Path(x) for x in sys.argv[1:9]]
ds = build_test500_union(bundle_dir, au_pq, require_exact_totals=True)
st = ds["stats"]
scopes = slice_test500_scopes(ds["problems"])
print(f"dataset_union_count: {st['union_count']}")
print(f"dataset_intersection_count: {st['intersection_count']}")
print(f"dataset_t049_492_count: {st['t049_492_count']}")
print(f"dataset_selfbuilt_count: {st['selfbuilt_count']}")
print(f"dataset_selfbuilt_only_count: {st['selfbuilt_only_count']}")
print(f"dataset_author_total_rows: {st['author_total_rows']}")
print(f"dataset_author_dedup_count: {st['author_dedup_count']}")
print(f"dataset_author_only_count: {st['author_only_count']}")
print(f"dataset_author_dup_hashes: {st['author_dup_hashes']}")
print(f"dataset_author_dup_transfer_identical: {st['author_dup_transfer_identical']}")
print(f"dataset_selfbuilt_variants: {st['selfbuilt_total_variants']}")
print(f"dataset_author_dedup_variants: {st['author_dedup_variants']}")
print(f"dataset_total_posttest_items: {st['total_posttest_items']}")
print(f"dataset_author_494_weight_sum: {scopes['author_494_weight_sum']}")
print(f"dataset_author_parquet_sha256: {st['author_parquet_sha256']}")

fd = os.open(out_dir / "dataset_500_stats.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as f:
    json.dump({"stats": st, "scope_counts": {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in scopes.items()}}, f, indent=2, sort_keys=True)

tr = extract_t053_train_sets(
    synth_p,
    sft_train_jsonl=sft_tr if sft_tr.is_file() else None,
    sft_val_jsonl=sft_va if sft_va.is_file() else None,
    val_ids_json=val_ids if val_ids.is_file() else None,
    expect_sft_count=722,
    expect_pool_count=900,
)
rep = run_anti_leakage_check(
    test_problems=ds["problems"],
    sft_actual_map=tr["sft_actual_map"],
    pool_900_map=tr["pool_900_map"],
    t041_private_json=t041_priv if t041_priv.is_file() else None,
    out_dir=out_dir,
)
s722 = rep["sft_722_actual"]
p900 = rep["synth_pool_900"]
print(f"anti_leakage_status: {rep['status']}")
print(f"anti_leakage_sft_source: {tr['meta']['sft_source']}")
print(f"anti_leakage_sft722_orig_exact: {s722['orig_exact_count']}")
print(f"anti_leakage_sft722_orig_approx: {s722['orig_approx_count']}")
print(f"anti_leakage_sft722_var_exact: {s722['total_variant_exact_count']}")
print(f"anti_leakage_sft722_var_approx: {s722['total_variant_approx_count']}")
print(f"anti_leakage_sft722_total_collided_problems: {s722['total_collided_test_problems']}")
print(f"anti_leakage_pool900_orig_exact: {p900['orig_exact_count']}")
print(f"anti_leakage_pool900_orig_approx: {p900['orig_approx_count']}")
print(f"anti_leakage_pool900_var_exact: {p900['total_variant_exact_count']}")
print(f"anti_leakage_pool900_var_approx: {p900['total_variant_approx_count']}")
print(f"anti_leakage_pool900_total_collided_problems: {p900['total_collided_test_problems']}")
t41 = rep["t041_upstream_overlap"]
print(f"t041_upstream_present: {t41['present']} c_exact={t41.get('c_official_exact_count', 0)} c_approx={t41.get('c_official_approx_count', 0)} a_approx={t41.get('a_t017_approx_count', 0)}")
sys.exit(int(rep["rc"]))
PY
AL_RC=$?
set -e
if [[ "${AL_RC}" -ne 0 ]]; then
  FINAL_STATUS="STOP_TRAIN_TEST_OVERLAP_OR_DATASET_GATE"
  FINAL_RC="${AL_RC}"
  exit "${AL_RC}"
fi

# ---------------------------------------------------------------- Step 3: Unified bf16 + Qwen4 pretest (1,982 items x 16)
echo "== step3: start Qwen4 (GPU 4-5) + 2 persistent Student 8B (GPU 6-7) + 4 temp Student 8B (GPU 0-3) =="
read -r P_Q4 P_S0 P_S1 P_T0 P_T1 P_T2 P_T3 <<< "$(pick_ports 7)"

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
  > "${RUN_DIR}/logs/stage1_vllm_qwen4.log" 2>&1 < /dev/null &
PID_Q4=$!; PIDS+=("${PID_Q4}")

# Persistent 2x Student 8B on GPU 6-7 (shared across pretest + smoke Batch A + smoke Batch B)
PERSIST_SPIDS=()
PERSIST_SPORTS=("${P_S0}" "${P_S1}")
for i in 0 1; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$((6 + i))]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-8b --host 127.0.0.1 --port "${PERSIST_SPORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/stage1_vllm_student_persist_${i}.log" 2>&1 < /dev/null &
  PERSIST_SPIDS+=("$!"); PIDS+=("$!")
done

# Temporary 4x Student 8B on GPU 0-3 for fast pretest only
TEMP_SPIDS=()
TEMP_SPORTS=("${P_T0}" "${P_T1}" "${P_T2}" "${P_T3}")
for i in 0 1 2 3; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$i]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-8b --host 127.0.0.1 --port "${TEMP_SPORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/stage1_vllm_student_temp_${i}.log" 2>&1 < /dev/null &
  TEMP_SPIDS+=("$!"); PIDS+=("$!")
done

wait_url "http://127.0.0.1:${P_Q4}/v1/models" 900 "${PID_Q4}" qwen4
for i in 0 1; do wait_url "http://127.0.0.1:${PERSIST_SPORTS[$i]}/v1/models" 900 "${PERSIST_SPIDS[$i]}" "student_persist_${i}"; done
for i in 0 1 2 3; do wait_url "http://127.0.0.1:${TEMP_SPORTS[$i]}/v1/models" 900 "${TEMP_SPIDS[$i]}" "student_temp_${i}"; done

ALL_PRETEST_STUDENT_BASES="http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1,http://127.0.0.1:${P_T0}/v1,http://127.0.0.1:${P_T1}/v1,http://127.0.0.1:${P_T2}/v1,http://127.0.0.1:${P_T3}/v1"
PRETEST_CKPT="${RUN_DIR}/pretest/pretest_ckpt.jsonl"
PRETEST_LOCK_JSON="${RUN_DIR}/locks/pretest_lock.json"

PRETEST_START=$(date +%s)
"${PY_EXE}" -B - \
  "${BUNDLE_DIR}" "${AUTHOR_PARQUET}" "${RUN_DIR}/pretest" "${PRETEST_LOCK_JSON}" \
  "http://127.0.0.1:${P_Q4}/v1" "${ALL_PRETEST_STUDENT_BASES}" "${BASE}" <<'PY'
import asyncio, json, os, sys
from pathlib import Path
from openai import AsyncOpenAI
from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
from training.t056_test500.dataset_500 import build_pretest_items_500, build_test500_union, slice_test500_scopes
from training.t056_test500.pretest_500 import compare_pretest_vs_t049, run_batched_pretest_500_async
from training.t056_test500.weights_lock import lock_pretest_file

bundle_dir, au_pq, pt_dir, pt_lock = [Path(x) for x in sys.argv[1:5]]
q4_url, stu_urls_csv, base_dir = sys.argv[5], sys.argv[6], Path(sys.argv[7])

ds = build_test500_union(bundle_dir, au_pq, require_exact_totals=True)
scopes = slice_test500_scopes(ds["problems"])
items = build_pretest_items_500(ds["problems"])
assert len(items) == 1982, f"Expected 1982 pretest items, got {len(items)}"

async def _run():
    q4_client = AsyncOpenAI(base_url=q4_url, api_key="EMPTY", timeout=300.0, max_retries=0)
    stu_clients = [
        AsyncOpenAI(base_url=u.strip(), api_key="EMPTY", timeout=300.0, max_retries=0)
        for u in stu_urls_csv.split(",") if u.strip()
    ]
    grader = Qwen4HybridGrader(client=q4_client, model="qwen4-35b-a3b", semaphore=asyncio.Semaphore(32))
    res = await run_batched_pretest_500_async(
        items=items,
        pretest_dir=pt_dir,
        student_clients=stu_clients,
        student_model="student-8b",
        grader=grader,
        k_samples=16,
        chunk_n=8,
        concurrency=64,
    )
    return res

res = asyncio.run(_run())
lock_doc = lock_pretest_file(pt_dir / "pretest_ckpt.jsonl", pt_lock, expected_lines=1982)
cmp_t049 = compare_pretest_vs_t049(
    new_records_by_key=res["records_by_key"],
    t049_ckpt_candidates=[
        base_dir / "runs" / "t049_test_sw_v1" / "pretest" / "pretest_ckpt.jsonl",
        base_dir / "runs" / "t049_stage1_v1" / "pretest" / "pretest_ckpt.jsonl",
    ],
    intersection_492_ids=scopes["intersection_492_ids"],
)
fd = os.open(pt_dir / "pretest_vs_t049.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as f:
    json.dump(cmp_t049, f, indent=2, sort_keys=True)

print(f"pretest_items: {res['n_items']}")
print(f"pretest_calls: {res['calls']}")
print(f"pretest_failures: {res['failures']}")
print(f"pretest_fail_rate: {res['fail_rate']:.6f}")
print(f"pretest_ckpt_sha256: {lock_doc['sha256']}")
print(f"pretest_ckpt_bytes: {lock_doc['bytes']}")
print(f"pretest_vs_t049_found: {cmp_t049.get('t049_found')}")
if cmp_t049.get("t049_found"):
    sb = cmp_t049["selfbuilt_492"]
    au = cmp_t049["author_492"]
    print(f"pretest_vs_t049_sb492: n={sb.get('n_paired')} diff={sb.get('mean_diff_t056_minus_t049')} r={sb.get('pearson_r')} rho={sb.get('spearman_rho')}")
    print(f"pretest_vs_t049_au492: n={au.get('n_paired')} diff={au.get('mean_diff_t056_minus_t049')} r={au.get('pearson_r')} rho={au.get('spearman_rho')}")
if res["fail_rate"] > 0.01:
    raise SystemExit(f"ERROR: pretest fail_rate={res['fail_rate']:.6f} > 1%")
PY
echo "pretest_wall_seconds: $(( $(date +%s) - PRETEST_START ))"

# Stop ONLY the 4 temporary Student 8B servers on GPU 0-3 (keep Qwen4 GPU 4-5 & 2x Student GPU 6-7!)
for p in "${TEMP_SPIDS[@]}"; do kill_pid_group "${p}"; done
wait_gpus_released "${G[0]},${G[1]},${G[2]},${G[3]}"
PIDS=("${PID_Q4}" "${PERSIST_SPIDS[0]}" "${PERSIST_SPIDS[1]}")

# ---------------------------------------------------------------- Step 4: 5-problem x 1-seg smoke (3 arms, ZERO G/W!)
echo "== step4a: smoke CS-BSP-27B-SFT (GPU 0-1) + C7_edu27b (GPU 2-3) =="
read -r P_M P_E <<< "$(pick_ports 2)"
setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${MERGED_DIR}" --served-model-name tutor-cs-bsp-27b-sft --host 127.0.0.1 --port "${P_M}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/stage1_smoke_vllm_sft.log" 2>&1 < /dev/null &
PID_M=$!; PIDS+=("${PID_M}")

setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${EDU_DIR}" --served-model-name tutor-eduardo27b --host 127.0.0.1 --port "${P_E}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching --trust-remote-code \
  > "${RUN_DIR}/logs/stage1_smoke_vllm_edu.log" 2>&1 < /dev/null &
PID_E=$!; PIDS+=("${PID_E}")

wait_url "http://127.0.0.1:${P_M}/v1/models" 900 "${PID_M}" cs-bsp-27b-sft
wait_url "http://127.0.0.1:${P_E}/v1/models" 900 "${PID_E}" eduardo27b

SMOKE_CFG_A="${RUN_DIR}/smoke/arm_config_smoke_a.json"
"${PY_EXE}" -B - "${SMOKE_CFG_A}" "${MERGED_DIR}" "${EDU_DIR}" "${P_M}" "${P_E}" <<'PY'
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

PERSIST_STUDENT_BASES="http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1"
set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/eval_test500.py" \
  --mode smoke --bundle-dir "${BUNDLE_DIR}" --author-parquet "${AUTHOR_PARQUET}" \
  --run-dir "${RUN_DIR}" --pretest-ckpt "${PRETEST_CKPT}" --expect-pretest-keys 1982 \
  --arm-config "${SMOKE_CFG_A}" --eval-arms CS-BSP-27B-SFT,C7_edu27b \
  --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" --student-api-bases "${PERSIST_STUDENT_BASES}" \
  --smoke-k 5 --concurrency 10 --seed 42
SMOKE_A_RC=$?
set -e
if [[ "${SMOKE_A_RC}" -ne 0 ]]; then
  FINAL_STATUS="STAGE1_SMOKE_A_FAIL"; FINAL_RC="${SMOKE_A_RC}"; exit "${SMOKE_A_RC}"
fi

kill_pid_group "${PID_M}"
kill_pid_group "${PID_E}"
wait_gpus_released "${G[0]},${G[1]},${G[2]},${G[3]}"
PIDS=("${PID_Q4}" "${PERSIST_SPIDS[0]}" "${PERSIST_SPIDS[1]}")

echo "== step4b: smoke C3_think (GPU 0-1) on EXACT SAME Qwen4 + Student 8B =="
read -r P_C3 <<< "$(pick_ports 1)"
setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN36_DIR}" --served-model-name tutor-c3-think --host 127.0.0.1 --port "${P_C3}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/stage1_smoke_vllm_c3.log" 2>&1 < /dev/null &
PID_C3=$!; PIDS+=("${PID_C3}")
wait_url "http://127.0.0.1:${P_C3}/v1/models" 900 "${PID_C3}" c3-think

SMOKE_CFG_B="${RUN_DIR}/smoke/arm_config_smoke_b.json"
"${PY_EXE}" -B - "${SMOKE_CFG_B}" "${QWEN36_DIR}" "${P_C3}" <<'PY'
import json, os, sys
out, qd, pc3 = sys.argv[1:4]
cfg = {
    "C3_think": {"model_path": qd, "tokenizer_path": qd, "api_base": f"http://127.0.0.1:{pc3}/v1",
                 "served_model_name": "tutor-c3-think", "tutor_family": "qwen36_27b"},
}
fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
PY

set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/eval_test500.py" \
  --mode smoke --bundle-dir "${BUNDLE_DIR}" --author-parquet "${AUTHOR_PARQUET}" \
  --run-dir "${RUN_DIR}" --pretest-ckpt "${PRETEST_CKPT}" --expect-pretest-keys 1982 \
  --arm-config "${SMOKE_CFG_B}" --eval-arms C3_think \
  --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" --student-api-bases "${PERSIST_STUDENT_BASES}" \
  --smoke-k 5 --concurrency 5 --seed 42
SMOKE_B_RC=$?
set -e
if [[ "${SMOKE_B_RC}" -ne 0 ]]; then
  FINAL_STATUS="STAGE1_SMOKE_B_FAIL"; FINAL_RC="${SMOKE_B_RC}"; exit "${SMOKE_B_RC}"
fi

stop_all_servers
wait_gpus_released "${ALLOC_GPUS}"

# Aggregate calls & failures across pretest + smoke
"${PY_EXE}" -B - "${RUN_DIR}" <<'PY'
import json, sys
from pathlib import Path
rd = Path(sys.argv[1])
pt = json.loads((rd / "pretest" / "pretest_run_meta.json").read_text(encoding="utf-8"))
sa = json.loads((rd / "smoke" / "smoke_summary_CS-BSP-27B-SFT_C7_edu27b.json").read_text(encoding="utf-8"))
sb = json.loads((rd / "smoke" / "smoke_summary_C3_think.json").read_text(encoding="utf-8"))
# Note: smoke_eval.jsonl accumulates all 3 arms, so sum per-arm smoke calls from the arm dicts
s_calls = sum(v["calls"] for v in sa["arms"].values()) + sum(v["calls"] for v in sb["arms"].values())
s_fails = sum(v["failures"] for v in sa["arms"].values()) + sum(v["failures"] for v in sb["arms"].values())
tot_calls = int(pt["calls"]) + int(s_calls)
tot_fails = int(pt["failures"]) + int(s_fails)
print(f"calls: {tot_calls}")
print(f"failures: {tot_fails}")
print(f"stage1_fail_rate: {(tot_fails / tot_calls) if tot_calls else 0.0:.6f}")
print(f"smoke_total_calls: {s_calls}")
print(f"smoke_total_failures: {s_fails}")
print(f"smoke_all_clamped_zero: {sa['clamped_turns'] == 0 and sb['clamped_turns'] == 0}")
PY

FINAL_STATUS="T056_STAGE1_DONE"
FINAL_RC=0
echo "stage1_stop: Stage 1 complete, 8 GPUs released to 0 MiB, STOP and await dual review before Stage 2"
