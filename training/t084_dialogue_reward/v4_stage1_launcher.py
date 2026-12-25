"""T-084 Stage 1 one-command launcher (Inbox #18 Items 2–5).

Single entrypoint performing:
1. Run-dir 0700/0600 setup (no-overwrite by default; --resume skips already-completed batches cleanly).
2. Pre-dispatch validation of all planned groups, disk/quota, grader packages, and real veRL v0.7.1.
3. Managed vLLM service lifecycle (8 GPUs: teacher 0-1 & 2-3 TP=2, Qwen4 judge 4-5 TP=2 via vllm-qwen4,
   student 6 & 7 TP=1) OR external mock endpoints (--external-endpoints-json for CPU end-to-end testing),
   terminating ONLY its own spawned process groups in finally:.
4. Batched execution (first 2 groups gate batch -> batches of <=4 groups / 64 classrooms), strictly
   via run_fixed_teacher_classrooms -> check every item for BaseException -> close classroom_session
   -> score via T084V4Runner(..., speedup="v2").collect_single_variant (zero overlap!).
5. Automated 5-item First-2-Groups Gate Check (stops immediately if any fails; continues if all pass).
6. Final offline disk reconstruction, main table + Wilson 95% CI, and random-fluctuation baseline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from .v4_config import (
    CLASSROOM_TECH_FAILURE_REASONS,
    DEFAULT_BASE_DIR,
    DEFAULT_JUDGE_SERVED_MODEL,
    DEFAULT_POSTRL_TEACHER_MODEL_ID,
    DEFAULT_POSTRL_TEACHER_WEIGHT_DIR,
    DEFAULT_QWEN4_VLLM_ENV,
    DEFAULT_STUDENT_SERVED_MODEL,
    DEFAULT_TEACHER_MODEL_ID,
    DEFAULT_TEACHER_WEIGHT_DIR,
    PROTOCOL_LABEL,
    T084V4Config,
    assert_grader_versions,
    build_qwen4_vllm_launch_cmd,
    validate_v4_config,
)
from .v4_runner import (
    T084V4Runner,
    V4ClassroomRecordInput,
    load_eduardo_agent_loop,
    load_model_tokenizer_and_processor,
    run_fixed_teacher_classrooms,
)
from .v4_stage1_pool_and_clients import (
    OpenAIChatTransport,
    POOL_SHUFFLE_SEED,
    PoolProblemRecord,
    VllmTeacherTokenTransport,
    load_author_single_pool,
    slice_pool_groups,
    validate_all_group_specs,
)
from .v4_stage1_preflight import inspect_idle_gpus_readonly
from .v4_stage1_random_baseline import (
    compute_main_table_with_ci,
    compute_random_fluctuation_baseline,
)
from .v4_store_and_stats import V4DiskStore, _atomic_write_text_0600, reconstruct_v4_from_disk

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.S)


def _pick_free_ports(count: int) -> list[int]:
    socks: list[socket.socket] = []
    ports: list[int] = []
    for _ in range(count):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        socks.append(s)
    for s in socks:
        s.close()
    return ports


def _query_gpu_mem_used_mib() -> dict[int, int] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        res: dict[int, int] = {}
        for ln in out.strip().splitlines():
            if not ln.strip():
                continue
            i_s, m_s = [p.strip() for p in ln.split(",")]
            res[int(i_s)] = int(m_s)
        return res
    except Exception:
        return None


def _plan_batches(
    records: list[PoolProblemRecord], *, gate_groups: int = 2, batch_size: int = 4
) -> list[tuple[str, list[tuple[int, PoolProblemRecord]]]]:
    """Partition planned groups with contiguous global prompt_slot indices: gate batch -> remainder -> chunks of 4."""
    if not records:
        return []
    indexed = list(enumerate(records))
    batches: list[tuple[str, list[tuple[int, PoolProblemRecord]]]] = []
    idx = 0
    if gate_groups > 0 and len(indexed) >= gate_groups:
        batches.append((f"batch_{len(batches):03d}", indexed[0:gate_groups]))
        idx = gate_groups
        # Complete the first 4-group block cleanly (e.g. groups 2..3) before 4-group chunks
        rem_first = min(batch_size - gate_groups, len(indexed) - idx)
        if rem_first > 0:
            batches.append((f"batch_{len(batches):03d}", indexed[idx : idx + rem_first]))
            idx += rem_first
    while idx < len(indexed):
        batches.append((f"batch_{len(batches):03d}", indexed[idx : idx + batch_size]))
        idx += batch_size
    return batches


def build_teacher_vllm_cmd(
    *,
    python_exe: str,
    model_dir: str,
    served_model: str,
    port: int,
    max_model_len: int = 10240,
) -> list[str]:
    return [
        python_exe,
        "-B",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_dir,
        "--served-model-name",
        served_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        "0.90",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        "128",
        "--tensor-parallel-size",
        "2",
        "--trust-remote-code",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
    ]


def build_student_vllm_cmd(
    *,
    python_exe: str,
    model_dir: str,
    served_model: str,
    port: int,
) -> list[str]:
    """Mirrors T-017 stage3_formal.py:456-466 student serving parameters."""
    return [
        python_exe,
        "-B",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_dir,
        "--served-model-name",
        served_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        "0.90",
        "--max-model-len",
        "32768",
        "--max-num-seqs",
        "256",
        "--tensor-parallel-size",
        "1",
        "--data-parallel-size",
        "1",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
    ]


class ManagedVllmServices:
    """Launches and cleanly stops ONLY its own spawned vLLM process groups (8 GPUs: 0-3 teacher, 4-5 judge, 6-7 student)."""

    def __init__(self, *, base_dir: Path, run_dir: Path, cfg: T084V4Config, api_key: str) -> None:
        self.base_dir = Path(base_dir)
        self.run_dir = Path(run_dir)
        self.cfg = cfg
        self.api_key = api_key
        self._procs: list[tuple[str, subprocess.Popen, Any]] = []
        self.endpoints: dict[str, Any] = {}

    def start(self, *, wait_timeout_s: float = 600.0) -> dict[str, Any]:
        gpu_snap = inspect_idle_gpus_readonly()
        idle = gpu_snap.get("idle_gpus") or []
        if len(idle) < 8:
            raise RuntimeError(f"Need 8 idle GPUs (0-3 teacher, 4-5 judge, 6-7 student), found idle={idle}")
        g = idle[:8]
        ports = _pick_free_ports(5)
        log_dir = self.run_dir / "service_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(log_dir, 0o700)

        fast_env_dir = self.base_dir / "envs" / "pro5000-fast"
        py_fast = str(fast_env_dir / "bin" / "python")
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "cuda_visible_devices")
        }
        cur_ld = base_env.get("LD_LIBRARY_PATH", "")
        base_env["LD_LIBRARY_PATH"] = f"{fast_env_dir}/lib:{cur_ld}" if cur_ld else f"{fast_env_dir}/lib"
        base_env["PATH"] = f"{fast_env_dir}/bin:{base_env.get('PATH', '')}"
        base_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        base_env["VLLM_API_KEY"] = self.api_key
        base_env["HF_HUB_OFFLINE"] = "1"
        base_env["TRANSFORMERS_OFFLINE"] = "1"

        def _spawn(name: str, cmd: list[str], gpus_csv: str, extra_env: dict[str, str] | None = None) -> None:
            env = dict(base_env, CUDA_VISIBLE_DEVICES=gpus_csv)
            if extra_env:
                env.update(extra_env)
            lf = (log_dir / f"{name}.log").open("wb")
            os.chmod(log_dir / f"{name}.log", 0o600)
            p = subprocess.Popen(
                cmd,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            self._procs.append((name, p, lf))

        teacher_served = self.cfg.teacher_model_id
        _spawn("teacher_0", build_teacher_vllm_cmd(python_exe=py_fast, model_dir=self.cfg.teacher_model_dir, served_model=teacher_served, port=ports[0], max_model_len=self.cfg.max_model_len), f"{g[0]},{g[1]}")
        _spawn("teacher_1", build_teacher_vllm_cmd(python_exe=py_fast, model_dir=self.cfg.teacher_model_dir, served_model=teacher_served, port=ports[1], max_model_len=self.cfg.max_model_len), f"{g[2]},{g[3]}")

        # Mirror T-048 run_stage1.sh:197-199,203 (--language-model-only skips VL encoder profiling on Blackwell)
        q4_env_extra, q4_cmd = build_qwen4_vllm_launch_cmd(self.cfg, port=ports[2], language_model_only=True)
        q4_env_extra = dict(q4_env_extra, LD_LIBRARY_PATH=f"{self.cfg.judge_vllm_env}/lib:{base_env['LD_LIBRARY_PATH']}")
        _spawn("judge_qwen4", q4_cmd, f"{g[4]},{g[5]}", q4_env_extra)

        _spawn("student_0", build_student_vllm_cmd(python_exe=py_fast, model_dir=self.cfg.student_model_dir, served_model=self.cfg.student_served_model, port=ports[3]), str(g[6]))
        _spawn("student_1", build_student_vllm_cmd(python_exe=py_fast, model_dir=self.cfg.student_model_dir, served_model=self.cfg.student_served_model, port=ports[4]), str(g[7]))

        urls = [f"http://127.0.0.1:{p}/v1/models" for p in ports]
        self._wait_all_ready(urls, timeout_s=wait_timeout_s)

        self.endpoints = {
            "teacher_api_bases": [f"http://127.0.0.1:{ports[0]}/v1", f"http://127.0.0.1:{ports[1]}/v1"],
            "teacher_served_model": teacher_served,
            "judge_api_bases": [f"http://127.0.0.1:{ports[2]}/v1"],
            "student_api_bases": [f"http://127.0.0.1:{ports[3]}/v1", f"http://127.0.0.1:{ports[4]}/v1"],
            "allocated_gpus": g,
        }
        return self.endpoints

    def _wait_all_ready(self, urls: list[str], *, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        ready = [False] * len(urls)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            while time.monotonic() < deadline:
                for idx, (name, proc, _) in enumerate(self._procs):
                    if proc.poll() is not None:
                        raise RuntimeError(f"Spawned service {name} exited early rc={proc.returncode}")
                    if ready[idx]:
                        continue
                    try:
                        r = client.get(urls[idx], headers=headers)
                        if r.status_code == 200:
                            ready[idx] = True
                    except Exception:
                        pass
                if all(ready):
                    return
                time.sleep(1.5)
        raise TimeoutError(f"Timed out waiting for vLLM services: ready={ready}")

    def stop(self) -> None:
        for _, proc, lf in self._procs:
            try:
                if proc.poll() is None:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            except Exception:
                pass
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and any(proc.poll() is None for _, proc, _ in self._procs):
            time.sleep(0.5)
        for _, proc, lf in self._procs:
            try:
                if proc.poll() is None:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            finally:
                try:
                    lf.close()
                except Exception:
                    pass
        self._procs.clear()


def run_first2_gate_checks(
    *,
    run_dir: Path,
    cfg: T084V4Config,
    gate_records: list[PoolProblemRecord],
    classroom_metas: list[dict[str, Any]],
    score_result: dict[str, Any],
    wall_seconds: float,
    peak_gpu_mem_mib: dict[int, int] | None,
) -> dict[str, Any]:
    """Enforce ALL 5 mandatory First-2-Groups Auto-Checks (Inbox #18 Item 4 + Codex Review Item 3)."""
    gate_sids = [r.source_id for r in gate_records]
    expected_lessons = len(gate_sids) * 16

    # Check 1: 32 classrooms read back & offline reconstruction passes
    rec = reconstruct_v4_from_disk(run_dir, cfg=cfg, planned_groups=gate_sids)
    store = V4DiskStore(run_dir)
    lessons, votes, trials, load_errs = store.load_all(include_incomplete=False)
    gate_lessons = [l for l in lessons if str(l["source_id"]) in set(gate_sids)]
    distinct_slots = {(str(l["source_id"]), int(l["lesson_slot"])) for l in gate_lessons}
    check1_ok = (
        bool(rec["ok"])
        and not load_errs
        and len(gate_lessons) == expected_lessons
        and len(distinct_slots) == expected_lessons
    )

    # Check 2: Every turn k>=1 prompt_ids starts with prev_prompt_ids + prev_token_ids
    prefix_failures: list[str] = []
    total_teacher_turns = 0
    truncated_teacher_turns = 0
    for idx, meta in enumerate(classroom_metas):
        traces = meta.get("teacher_turn_traces") or []
        for t in traces:
            total_teacher_turns += 1
            if t.get("truncated"):
                truncated_teacher_turns += 1
            if int(t.get("turn_idx", 0)) >= 1 and not t.get("prefix_ok", False):
                prefix_failures.append(f"lesson_idx={idx}:turn={t.get('turn_idx')}")
    check2_ok = (len(classroom_metas) == expected_lessons) and (len(prefix_failures) == 0)

    # Check 3: Zero teacher <think> leaked to student classroom/post-test or judge inputs
    thinking_leak_errors: list[str] = []
    for l in gate_lessons:
        lk = l["lesson_key"]
        # Collect non-empty thinking blocks from raw teacher messages
        think_snippets: list[str] = []
        for m in l["messages"]:
            if m.get("role") == "assistant":
                for blk in _THINK_BLOCK_RE.findall(str(m.get("content") or "")):
                    s = blk.strip()
                    if len(s) >= 6:
                        think_snippets.append(s)
        # Check student_judge_view (what judge sees) and masked_posttest_messages (what student post-test sees)
        for view_name in ("student_judge_view", "masked_posttest_messages"):
            for m in l.get(view_name) or []:
                c = str(m.get("content") or "")
                if "<think>" in c or "</think>" in c:
                    thinking_leak_errors.append(f"{lk}:{view_name}:think_tag")
                for sn in think_snippets:
                    if sn in c:
                        thinking_leak_errors.append(f"{lk}:{view_name}:think_snippet")
                        break
    # Also check actual classroom student interaction messages recorded in meta
    for idx, meta in enumerate(classroom_metas):
        if meta.get("student_interaction_think_leaked"):
            thinking_leak_errors.append(f"lesson_idx={idx}:student_interaction_think_leaked")
    check3_ok = len(thinking_leak_errors) == 0

    # Check 4: Exact 3 votes/criterion (192 votes) and 16*P post-test trials with unique slot & (phys_id, choice_index)
    gate_lks = {tuple(l["lesson_key"]) for l in gate_lessons}
    gate_votes = [v for v in votes if tuple(v["lesson_key"]) in gate_lks]
    gate_trials = [t for t in trials if tuple(t["lesson_key"]) in gate_lks]

    vote_slot_keys = {(tuple(v["lesson_key"]), str(v["role"]), int(v["logical_slot"])) for v in gate_votes}
    vote_phys_keys = {(int(v["physical_request_id"]), int(v["choice_index"])) for v in gate_votes}
    expected_vote_slots = {
        (lk, role, slot)
        for lk in gate_lks
        for role in ("judge_no_leak", "judge_teaching")
        for slot in range(cfg.judge_votes)
    }

    passed_lks = {tuple(l["lesson_key"]) for l in gate_lessons if not bool(l.get("skipped_gate"))}
    gated_lks = gate_lks - passed_lks
    trial_slot_keys = {(tuple(t["lesson_key"]), int(t["logical_slot"])) for t in gate_trials}
    trial_phys_keys = {(int(t["physical_request_id"]), int(t["choice_index"])) for t in gate_trials}
    expected_trial_slots = {
        (lk, slot) for lk in passed_lks for slot in range(cfg.num_student_attempts)
    }
    gated_with_trials = [t for t in gate_trials if tuple(t["lesson_key"]) in gated_lks]

    check4_ok = (
        len(gate_votes) == expected_lessons * 2 * cfg.judge_votes
        and vote_slot_keys == expected_vote_slots
        and len(vote_phys_keys) == len(gate_votes)
        and len(gate_trials) == len(passed_lks) * cfg.num_student_attempts
        and trial_slot_keys == expected_trial_slots
        and len(trial_phys_keys) == len(gate_trials)
        and len(gated_with_trials) == 0
    )

    # Check 5: Technical failure rate <= 1% (checked separately for judge votes, student post-test, classrooms)
    j_rate = float(score_result["judge_metrics"]["final_failure_rate"])
    s_rate = float(score_result["student_metrics"]["final_failure_rate"])
    cls_fails = sum(
        1
        for l in gate_lessons
        if bool(l.get("classroom_tech_failed")) or (str(l.get("finish_reason") or "") in CLASSROOM_TECH_FAILURE_REASONS)
    )
    cls_rate = (cls_fails / expected_lessons) if expected_lessons > 0 else 0.0
    check5_ok = (
        not bool(score_result.get("stop_gate_triggered"))
        and j_rate <= cfg.stop_failure_rate_threshold
        and s_rate <= cfg.stop_failure_rate_threshold
        and cls_rate <= cfg.stop_failure_rate_threshold
    )

    all_passed = check1_ok and check2_ok and check3_ok and check4_ok and check5_ok
    return {
        "passed": all_passed,
        "gate_groups": gate_sids,
        "checks": {
            "1_readback_32_lessons": {
                "ok": check1_ok,
                "lessons_found": len(gate_lessons),
                "expected": expected_lessons,
                "reconstruct_ok": bool(rec["ok"]),
            },
            "2_prompt_prefix_continuity": {
                "ok": check2_ok,
                "prefix_failures_count": len(prefix_failures),
            },
            "3_no_thinking_leak": {
                "ok": check3_ok,
                "leak_errors_count": len(thinking_leak_errors),
            },
            "4_independent_votes_and_posttests": {
                "ok": check4_ok,
                "votes_count": len(gate_votes),
                "expected_votes": expected_lessons * 2 * cfg.judge_votes,
                "unique_vote_phys_choice": len(vote_phys_keys),
                "passed_lessons": len(passed_lks),
                "trials_count": len(gate_trials),
                "expected_trials": len(passed_lks) * cfg.num_student_attempts,
                "unique_trial_phys_choice": len(trial_phys_keys),
            },
            "5_tech_failure_le_1pct": {
                "ok": check5_ok,
                "judge_failure_rate": j_rate,
                "student_failure_rate": s_rate,
                "classroom_failure_rate": cls_rate,
                "classroom_failures": cls_fails,
            },
        },
        "diagnostics_non_stopping": {
            "teacher_total_turns": total_teacher_turns,
            "teacher_truncated_turns": truncated_teacher_turns,
            "teacher_truncation_rate": (truncated_teacher_turns / total_teacher_turns) if total_teacher_turns > 0 else 0.0,
            "wall_seconds": round(wall_seconds, 3),
            "sec_per_group": round(wall_seconds / max(1, len(gate_sids)), 3),
            "peak_gpu_mem_mib": peak_gpu_mem_mib,
        },
    }


def run_stage1_pipeline(
    *,
    base_dir: Path,
    run_id: str,
    run_dir: Path | None = None,
    cfg: T084V4Config | None = None,
    num_groups: int = 32,
    offset: int = 0,
    gate_groups: int = 2,
    batch_size: int = 4,
    resume: bool = False,
    expected_slice_sha256: str | None = None,
    pool_ids_path: Path | None = None,
    t023_path: Path | None = None,
    expected_author_single: int | None = 1080,
    external_endpoints: dict[str, Any] | None = None,
    tokenizer: Any | None = None,
    processor: Any | None = None,
    dataset_cls: type | None = None,
    require_real_verl: bool = True,
    verl_ref_dir: Path | None = None,
    retry_override: dict[str, Any] | None = None,
    api_key: str = "t084-local-serving-key",
    min_data_free_gib: float = 2.0,
    min_shm_free_gib: float = 1.0,
) -> dict[str, Any]:
    """Execute full Stage 1 single-variant collection pipeline (preflight -> services -> collect -> score -> stats)."""
    cfg = cfg or T084V4Config()
    validate_v4_config(cfg)
    grader_versions = assert_grader_versions()

    # Enforce real veRL v0.7.1 upfront before touching GPUs or issuing requests
    _, loop_mode = load_eduardo_agent_loop(verl_ref_dir=verl_ref_dir, require_real_verl=require_real_verl)

    base_dir = Path(base_dir)
    actual_run_dir = Path(run_dir) if run_dir is not None else (base_dir / "runs" / "t084_dialogue_reward" / run_id)

    # Storage headroom check before starting
    data_free_gib = shutil.disk_usage(str(base_dir)).free / (1024**3) if base_dir.exists() else 0.0
    shm_free_gib = shutil.disk_usage("/dev/shm").free / (1024**3) if Path("/dev/shm").exists() else 0.0
    if data_free_gib < min_data_free_gib:
        raise RuntimeError(f"Insufficient /data free space: {data_free_gib:.2f} GiB < {min_data_free_gib:.2f} GiB")
    if Path("/dev/shm").exists() and shm_free_gib < min_shm_free_gib:
        raise RuntimeError(f"Insufficient /dev/shm free space: {shm_free_gib:.2f} GiB < {min_shm_free_gib:.2f} GiB")

    # Load deterministic pool & validate ALL planned groups BEFORE issuing any request!
    ordered_pool, pool_manifest = load_author_single_pool(
        base_dir,
        pool_ids_path=pool_ids_path,
        t023_path=t023_path,
        seed=POOL_SHUFFLE_SEED,
        expected_author_single=expected_author_single,
    )
    planned_records, slice_manifest = slice_pool_groups(ordered_pool, count=num_groups, offset=offset)
    if expected_slice_sha256 and slice_manifest["slice_manifest_sha256"] != expected_slice_sha256:
        raise ValueError(
            "Planned slice_manifest_sha256 mismatch before dispatch: "
            f"got {slice_manifest['slice_manifest_sha256']}, expected {expected_slice_sha256}"
        )
    if external_endpoints is None:
        t_dir_p = Path(cfg.teacher_model_dir)
        if not (t_dir_p.is_dir() and (t_dir_p / "config.json").is_file() and (t_dir_p / "model.safetensors.index.json").is_file()):
            raise FileNotFoundError(
                f"Teacher weight directory missing config.json or model.safetensors.index.json: {t_dir_p}"
            )
    validate_all_group_specs(planned_records)
    batches = _plan_batches(planned_records, gate_groups=gate_groups, batch_size=batch_size)

    # Run-dir no-overwrite / resume state management (0700 dir, 0600 files)
    state_path = actual_run_dir / "run_state.json"
    if actual_run_dir.exists() and not resume:
        raise FileExistsError(f"Run dir already exists and --resume not set (refusing overwrite): {actual_run_dir}")
    actual_run_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(actual_run_dir, 0o700)

    store = V4DiskStore(actual_run_dir / "sidecar")
    if resume and state_path.is_file():
        run_state = json.loads(state_path.read_text(encoding="utf-8"))
        if run_state.get("slice_manifest_sha256") != slice_manifest["slice_manifest_sha256"]:
            raise ValueError("Resume manifest SHA-256 mismatch; refusing to mix different group lists")
        if run_state.get("status") == "GATE_FAILED":
            raise RuntimeError("Refusing to --resume a GATE_FAILED run; inspect first2_gate_check.json and start a new run_id")
    else:
        run_state = {
            "run_id": run_id,
            "protocol_label": PROTOCOL_LABEL,
            "teacher_arm": cfg.teacher_arm,
            "teacher_model_id": cfg.teacher_model_id,
            "teacher_model_dir": cfg.teacher_model_dir,
            "loop_mode": loop_mode,
            "grader_versions": grader_versions,
            "pool_manifest_sha256": pool_manifest["pool_manifest_sha256"],
            "slice_manifest_sha256": slice_manifest["slice_manifest_sha256"],
            "planned_source_ids": [r.source_id for r in planned_records],
            "completed_batches": [],
            "gate_check": None,
            "status": "RUNNING",
        }
        _atomic_write_text_0600(state_path, json.dumps(run_state, ensure_ascii=False, indent=2) + "\n", allow_overwrite=True)

    # Save frozen slice manifest (IDs & numbers ONLY)
    manifest_file = actual_run_dir / "planned_groups_manifest.json"
    if not manifest_file.exists():
        _atomic_write_text_0600(manifest_file, json.dumps(slice_manifest, ensure_ascii=False, indent=2) + "\n", allow_overwrite=False)

    # Load real teacher tokenizer & processor if not provided by caller (e.g. CPU test)
    if tokenizer is None:
        tokenizer, processor = load_model_tokenizer_and_processor(cfg.teacher_model_dir, trust_remote_code=True)

    managed_services: ManagedVllmServices | None = None
    teacher_tx: VllmTeacherTokenTransport | None = None
    student_tx: OpenAIChatTransport | None = None
    judge_tx: OpenAIChatTransport | None = None

    peak_gpu_mem: dict[int, int] = {}

    def _sample_gpu_mem() -> None:
        snap = _query_gpu_mem_used_mib()
        if snap:
            for gi, mb in snap.items():
                peak_gpu_mem[gi] = max(peak_gpu_mem.get(gi, 0), mb)

    total_calls = 0
    total_failures = 0
    call_breakdown = {
        "teacher_turns": 0,
        "student_classroom_turns": 0,
        "judge_votes": 0,
        "posttest_trials": 0,
    }
    failure_breakdown = {
        "judge_vote_failures": 0,
        "posttest_trial_failures": 0,
        "classroom_tech_failures": 0,
    }

    try:
        if external_endpoints is not None:
            endpoints = external_endpoints
        else:
            managed_services = ManagedVllmServices(base_dir=base_dir, run_dir=actual_run_dir, cfg=cfg, api_key=api_key)
            endpoints = managed_services.start()

        teacher_tx = VllmTeacherTokenTransport(
            endpoints["teacher_api_bases"],
            served_model=endpoints.get("teacher_served_model", cfg.teacher_model_id),
            api_key=api_key,
            num_retries=int((retry_override or {}).get("num_retries", cfg.num_retries)),
            backoff_base=float((retry_override or {}).get("backoff_base", 1.0)),
            backoff_cap=float((retry_override or {}).get("backoff_cap", 15.0)),
        )
        student_tx = OpenAIChatTransport(endpoints["student_api_bases"], api_key=api_key)
        judge_tx = OpenAIChatTransport(endpoints["judge_api_bases"], api_key=api_key)

        runner = T084V4Runner(cfg, speedup="v2")
        completed_set = set(run_state.get("completed_batches") or [])

        for batch_idx, (batch_name, batch_indexed_recs) in enumerate(batches):
            if batch_name in completed_set:
                continue

            t0 = time.monotonic()
            _sample_gpu_mem()

            batch_recs = [rec for _, rec in batch_indexed_recs]
            # Build full lesson kwargs for this batch (<= 4 groups = 64 classrooms)
            lesson_kwargs_list: list[dict[str, Any]] = []
            for global_p_slot, rec in batch_indexed_recs:
                for l_slot in range(cfg.group_size):
                    lesson_kwargs_list.append(
                        dict(
                            cfg=cfg,
                            run_id=run_id,
                            step=1,
                            prompt_slot=global_p_slot,
                            source_id=rec.source_id,
                            lesson_slot=l_slot,
                            problem=rec.problem,
                            answer=rec.answer,
                            pre_solve_rate_original=rec.pre_solve_rate_original,
                            variant=rec.variant,
                            teacher_transport=teacher_tx,
                            student_interaction_transport=student_tx,
                            tokenizer=tokenizer,
                            processor=processor,
                            dataset_cls=dataset_cls,
                            require_real_verl=require_real_verl,
                            verl_ref_dir=verl_ref_dir,
                            retry_override=retry_override,
                        )
                    )

            # Phase A: Concurrent classrooms inside ONE classroom_session (finishes ALL before scoring!)
            raw_results = asyncio.run(run_fixed_teacher_classrooms(lesson_kwargs_list))
            _sample_gpu_mem()

            # Strictly check EVERY returned item against BaseException before proceeding!
            for idx_r, res_item in enumerate(raw_results):
                if isinstance(res_item, BaseException):
                    run_state["status"] = "ERROR_STOPPED"
                    run_state["last_error"] = f"{batch_name}[{idx_r}]: {type(res_item).__name__}: {res_item}"
                    _atomic_write_text_0600(state_path, json.dumps(run_state, ensure_ascii=False, indent=2) + "\n", allow_overwrite=True)
                    raise RuntimeError(
                        f"Classroom batch {batch_name} item {idx_r} raised {type(res_item).__name__}: {res_item}"
                    ) from res_item

            classroom_items: list[V4ClassroomRecordInput] = [r[0] for r in raw_results]
            classroom_metas: list[dict[str, Any]] = [r[1] for r in raw_results]

            # Phase B: Scoring AFTER classroom_session is closed (zero overlap!)
            score_res = runner.collect_single_variant(
                shard_name=batch_name,
                items=classroom_items,
                store=store,
                judge_transport=judge_tx,
                student_transport=student_tx,
                retry_override=retry_override,
            )
            _sample_gpu_mem()
            wall_s = time.monotonic() - t0

            b_teacher_turns = sum(m["teacher_calls"] for m in classroom_metas)
            b_student_cls_turns = sum(m["student_interaction_metrics"]["physical_requests"] for m in classroom_metas)
            b_judge_votes = score_res["judge_metrics"]["logical_slots"]
            b_posttest_trials = score_res["student_metrics"]["logical_slots"]
            b_cls_tech_fails = sum(
                1 for it in classroom_items if str(it.finish_reason or "") in CLASSROOM_TECH_FAILURE_REASONS
            )
            call_breakdown["teacher_turns"] += b_teacher_turns
            call_breakdown["student_classroom_turns"] += b_student_cls_turns
            call_breakdown["judge_votes"] += b_judge_votes
            call_breakdown["posttest_trials"] += b_posttest_trials
            failure_breakdown["judge_vote_failures"] += score_res["judge_metrics"]["final_failures"]
            failure_breakdown["posttest_trial_failures"] += score_res["student_metrics"]["final_failures"]
            failure_breakdown["classroom_tech_failures"] += b_cls_tech_fails

            total_calls += b_teacher_turns + b_student_cls_turns + b_judge_votes + b_posttest_trials
            total_failures += (
                score_res["judge_metrics"]["final_failures"]
                + score_res["student_metrics"]["final_failures"]
                + b_cls_tech_fails
            )

            # Persist compact per-batch turn audit (IDs & numbers ONLY, zero raw text)
            audit_rows = [
                {
                    "lesson_key": list(it.lesson_key),
                    "finish_reason": it.finish_reason,
                    "teacher_calls": m["teacher_calls"],
                    "teacher_truncated_turns": m.get("teacher_truncated_turns", 0),
                    "prefix_all_ok": all(t.get("prefix_ok", True) for t in (m.get("teacher_turn_traces") or []) if t.get("turn_idx", 0) >= 1),
                }
                for it, m in zip(classroom_items, classroom_metas)
            ]
            _atomic_write_text_0600(
                actual_run_dir / f"audit_{batch_name}.json",
                json.dumps({"batch": batch_name, "wall_seconds": round(wall_s, 3), "lessons": audit_rows}, ensure_ascii=False, indent=2) + "\n",
                allow_overwrite=True,
            )

            # Check First-2-Groups Auto-Gate immediately after batch_000 (when gate_groups > 0)
            if batch_idx == 0 and gate_groups > 0 and run_state.get("gate_check") is None:
                gate_report = run_first2_gate_checks(
                    run_dir=actual_run_dir / "sidecar",
                    cfg=cfg,
                    gate_records=batch_recs,
                    classroom_metas=classroom_metas,
                    score_result=score_res,
                    wall_seconds=wall_s,
                    peak_gpu_mem_mib=peak_gpu_mem or None,
                )
                run_state["gate_check"] = gate_report
                _atomic_write_text_0600(
                    actual_run_dir / "first2_gate_check.json",
                    json.dumps(gate_report, ensure_ascii=False, indent=2) + "\n",
                    allow_overwrite=True,
                )
                if not gate_report["passed"]:
                    run_state["status"] = "GATE_FAILED"
                    _atomic_write_text_0600(state_path, json.dumps(run_state, ensure_ascii=False, indent=2) + "\n", allow_overwrite=True)
                    return {
                        "status": "GATE_FAILED",
                        "rc": 3,
                        "calls": total_calls,
                        "failures": total_failures,
                        "run_dir": str(actual_run_dir),
                        "gate_check": gate_report,
                        "completed_batches": list(run_state["completed_batches"]),
                    }

            if not score_res["completed"]:
                run_state["status"] = "STOP_GATE_TRIGGERED"
                run_state["interrupted_batch"] = batch_name
                run_state["interrupted_reason"] = score_res.get("interrupted_reason")
                _atomic_write_text_0600(state_path, json.dumps(run_state, ensure_ascii=False, indent=2) + "\n", allow_overwrite=True)
                return {
                    "status": "STOP_GATE_TRIGGERED",
                    "rc": 4,
                    "calls": total_calls,
                    "failures": total_failures,
                    "run_dir": str(actual_run_dir),
                    "interrupted_batch": batch_name,
                    "interrupted_reason": score_res.get("interrupted_reason"),
                    "completed_batches": list(run_state["completed_batches"]),
                }

            run_state["completed_batches"].append(batch_name)
            completed_set.add(batch_name)
            _atomic_write_text_0600(state_path, json.dumps(run_state, ensure_ascii=False, indent=2) + "\n", allow_overwrite=True)

        # All batches completed -> offline reconstruction + main table with CI + random-fluctuation baseline
        planned_sids = [r.source_id for r in planned_records]
        recon = reconstruct_v4_from_disk(actual_run_dir / "sidecar", cfg=cfg, planned_groups=planned_sids)
        main_table = compute_main_table_with_ci(actual_run_dir / "sidecar", planned_groups=planned_sids, taus=cfg.taus)
        rand_base = compute_random_fluctuation_baseline(actual_run_dir / "sidecar", planned_groups=planned_sids)

        audit_files = sorted(actual_run_dir.glob("audit_batch_*.json"))
        aud_wall = 0.0
        aud_lessons = 0
        aud_turns = 0
        aud_trunc = 0
        aud_pref_bad = 0
        for af in audit_files:
            ad = json.loads(af.read_text(encoding="utf-8"))
            aud_wall += float(ad.get("wall_seconds", 0.0))
            al = ad.get("lessons") or []
            aud_lessons += len(al)
            aud_turns += sum(int(x.get("teacher_calls", 0)) for x in al)
            aud_trunc += sum(int(x.get("teacher_truncated_turns", 0)) for x in al)
            aud_pref_bad += sum(1 for x in al if not x.get("prefix_all_ok", True))

        summary = {
            "status": "STAGE1_DONE" if recon["ok"] else "STAGE1_RECON_FAIL",
            "rc": 0 if recon["ok"] else 5,
            "run_id": run_id,
            "protocol_label": PROTOCOL_LABEL,
            "teacher_arm": cfg.teacher_arm,
            "teacher_model_id": cfg.teacher_model_id,
            "teacher_model_dir": cfg.teacher_model_dir,
            "calls": total_calls,
            "call_breakdown": call_breakdown,
            "failures": total_failures,
            "failure_breakdown": failure_breakdown,
            "length_truncation_summary": {
                "batches": len(audit_files),
                "total_wall_s": round(aud_wall, 3),
                "total_lessons": aud_lessons,
                "total_teacher_turns": aud_turns,
                "total_truncated_turns": aud_trunc,
                "length_truncation_rate": (aud_trunc / aud_turns) if aud_turns > 0 else 0.0,
                "prefix_bad_lessons": aud_pref_bad,
            },
            "pool_manifest_sha256": pool_manifest["pool_manifest_sha256"],
            "slice_manifest_sha256": slice_manifest["slice_manifest_sha256"],
            "completed_batches": list(run_state["completed_batches"]),
            "gate_check": run_state.get("gate_check"),
            "reconstruct_ok": recon["ok"],
            "max_abs_score_diff": recon["replay"]["max_abs_score_diff"],
            "main_table": main_table,
            "random_fluctuation_baseline": {k: v for k, v in rand_base.items() if k != "per_group"},
            "peak_gpu_mem_mib": peak_gpu_mem or None,
        }
        run_state["status"] = summary["status"]
        _atomic_write_text_0600(state_path, json.dumps(run_state, ensure_ascii=False, indent=2) + "\n", allow_overwrite=True)
        _atomic_write_text_0600(actual_run_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n", allow_overwrite=True)
        return summary
    finally:
        for tx in (teacher_tx, student_tx, judge_tx):
            if tx is not None:
                try:
                    asyncio.run(tx.aclose())
                except Exception:
                    pass
        if managed_services is not None:
            managed_services.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-084 Stage 1 one-command single-variant collection launcher")
    parser.add_argument("--base", default=DEFAULT_BASE_DIR)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--num-groups", type=int, default=32)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--gate-groups", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--teacher-arm", choices=["native_qwen38_27b", "eduardo_27b_postrl"], default="native_qwen38_27b")
    parser.add_argument("--teacher-model-dir", default=None)
    parser.add_argument("--teacher-model-id", default=None)
    parser.add_argument("--expected-slice-sha256", default=None)
    parser.add_argument("--external-endpoints-json", default=None)
    args = parser.parse_args(argv)

    if args.teacher_arm == "eduardo_27b_postrl":
        t_dir = args.teacher_model_dir or str(Path(args.base) / "weights" / "Eduardo-27b-3bbf17e")
        t_id = args.teacher_model_id or DEFAULT_POSTRL_TEACHER_MODEL_ID
    else:
        t_dir = args.teacher_model_dir or DEFAULT_TEACHER_WEIGHT_DIR
        t_id = args.teacher_model_id or DEFAULT_TEACHER_MODEL_ID

    cfg = T084V4Config(
        teacher_arm=args.teacher_arm,
        teacher_model_id=t_id,
        teacher_model_dir=t_dir,
    )

    ext = json.loads(Path(args.external_endpoints_json).read_text(encoding="utf-8")) if args.external_endpoints_json else None
    res = run_stage1_pipeline(
        base_dir=Path(args.base),
        run_id=args.run_id,
        run_dir=Path(args.run_dir) if args.run_dir else None,
        cfg=cfg,
        num_groups=args.num_groups,
        offset=args.offset,
        gate_groups=args.gate_groups,
        batch_size=args.batch_size,
        resume=args.resume,
        expected_slice_sha256=args.expected_slice_sha256,
        external_endpoints=ext,
        require_real_verl=True,
    )
    print(f"status: {res['status']}")
    print(f"rc: {res['rc']}")
    print(f"calls: {res['calls']}")
    print(f"failures: {res['failures']}")
    if "main_table" in res:
        mt = res["main_table"]
        print(f"N: {mt['base_stats']['N']}")
        print(f"exact_tie_n: {mt['exact_tie_with_ci']['n']}")
        print(f"exact_tie_rate: {mt['exact_tie_with_ci']['rate']}")
    if "random_fluctuation_baseline" in res:
        rb = res["random_fluctuation_baseline"]
        print(f"rand_comparable_groups: {rb['comparable_groups']}")
        print(f"rand_exceed_p95_n: {rb['exceed_p95_n']}")
    return int(res["rc"])


if __name__ == "__main__":
    sys.exit(main())
