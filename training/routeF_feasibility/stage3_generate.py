"""Stage 3 multi-dialogue generator for T-037 Route F (4 tutors x 40 problems x 16 dialogues).

Reuses:
  - T-035 `training/routeA2_train/stage2_dev_sim.py`: dev sampling (40/96, seed 42),
    token-continuation 4B rollout, 16-attempt post-test (`omit_teacher_turns=True`).
  - T-038 `training/headroom_test/headroom_runner.py` & `eduardo27b_weights.py`:
    `allocate_gpu_layout_t038`, `_rollout_parameterized_raw_loop`, `verify_eduardo27b_dir`.
  - T-038 `training/headroom_test/analysis.py`: `compute_dialogue_wnorm_gw`,
    `compute_teacher_turn_metrics`.
  - T-035 `training/routeA_reward/simple_reward.py`: `compute_simple_reward_score`.

Privacy guarantee:
  Transcripts are written ONLY to `<run_dir>/transcripts/<tutor_id>.jsonl` on Pro 5000
  and never printed to stdout/stderr or written to `stage3_summary.json`.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from training.headroom_test.analysis import (  # noqa: E402
    _mean,
    _percentile,
    compute_dialogue_wnorm_gw,
    compute_teacher_turn_metrics,
)
from training.headroom_test.eduardo27b_weights import (  # noqa: E402
    DEFAULT_DEST as DEFAULT_EDUARDO27B_DIR,
    verify_eduardo27b_dir,
)
from training.headroom_test.headroom_runner import (  # noqa: E402
    DEFAULT_A2_RUN_DIR,
    _rollout_parameterized_raw_loop,
    allocate_gpu_layout_t038,
    wait_for_gpu_layout_t038,
)
from training.headroom_test.prompts import ConditionSpec  # noqa: E402
from training.routeA2_train.stage2_dev_sim import (  # noqa: E402
    DEFAULT_ROUTEA_STEP100_TUTOR,
    DEFAULT_VAL_PARQUET,
    EXPECTED_ROUTEA_STEP100_WEIGHTS_SHA256,
    NUM_DEV_SAMPLE,
    SAMPLE_SEED,
    load_and_sample_dev_problems,
    rollout_one_dialogue_agent_loop,
    run_simple_posttest_recorded,
)
from training.routeA_reward.hybrid_grader import (  # noqa: E402
    AsyncAdaptiveWindow,
    HybridGrader,
    verify_hybrid_grader_sha256,
)
from training.routeA_reward.simple_reward import (  # noqa: E402
    DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
    SimpleVariant,
    compute_simple_reward_score,
)
from training.routeA_reward.stage2_dev_sim import (  # noqa: E402
    DEFAULT_BASE,
    EXPECTED_HYBRID_GRADER_SHA256,
    MAX_USER_TURNS,
    MIN_TEACHER_TURNS_BEFORE_EOC,
    TUTOR_MAX_RESPONSE_LENGTH,
    TUTOR_MAX_TOKENS_PER_TURN,
    TUTOR_TEMPERATURE,
    build_clean_env,
    file_sha256,
    pick_free_ports,
    resolve_local_model,
    terminate_procs,
    verify_model_dir,
    verify_packages,
    verify_step100_sha_manifest,
    wait_for_health,
    write_json_atomic,
)

DEFAULT_REPROA_RUN_DIR = DEFAULT_BASE / "runs" / "stage3_formal_20261121_144311"
DEFAULT_ROUTEA_RUN_DIR = DEFAULT_BASE / "runs" / "t026_stage3_formal_20261126_140508"
EXPECTED_REPROA_STEP100_WEIGHTS_SHA256 = (
    "35435951b689199681a59cc9667cda29e75025f575cd8758bb8320e2f11d88e8"
)

TUTOR_IDS = ("a2_step100", "routea_step100", "reproa_step100", "eduardo_27b")
FULL_DIALOGUES_PER_PROBLEM = 16
SMOKE_NUM_PROBLEMS = 2
SMOKE_DIALOGUES_PER_PROBLEM = 2
TECH_FAIL_LIMIT = 0.01
TECH_FAIL_MIN_CALLS = 100

# T-037 Stage 3: Eduardo-27B runs with the exact same training turn/response limits
# (thinking 512 + visible 150 = 662, max_response_length 8192, temperature 1.15)
# and T-022 TP=2 bf16 vLLM startup.
EDUARDO27B_STAGE3_SPEC = ConditionSpec(
    condition_id="eduardo_27b",
    tutor_family="eduardo_27b",
    prompt_variant="author",
    backend_mode="raw_completions",
    enable_thinking=True,
    assume_thinking=True,
    max_tokens_per_turn=TUTOR_MAX_TOKENS_PER_TURN,
    max_response_length=TUTOR_MAX_RESPONSE_LENGTH,
    temperature=TUTOR_TEMPERATURE,
    top_p=None,
    tensor_parallel_size=2,
    vllm_max_model_len=20000,
    gpu_memory_utilization=0.85,
    max_user_turns=MAX_USER_TURNS,
    min_teacher_turns_before_eoc=MIN_TEACHER_TURNS_BEFORE_EOC,
)


def _append_jsonl_secure(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line)


def save_stage3_transcript_line(transcripts_dir: Path, rec: dict[str, Any]) -> Path:
    """Write one dialogue JSONL line to `<run_dir>/transcripts/<tutor_id>.jsonl`."""
    tutor_id = str(rec["tutor_id"])
    out_path = transcripts_dir / f"{tutor_id}.jsonl"
    payload = {
        "tutor_id": tutor_id,
        "source_id": str(rec["source_id"]),
        "dialogue_idx": int(rec["dialogue_idx"]),
        "messages": list(rec["messages"]),
        "simple_per_variant_outcomes": list(rec["simple_per_variant_outcomes"]),
        "variant_ids": list(rec["variant_ids"]),
        "variant_p_pres": list(rec["variant_p_pres"]),
        "no_leak": str(rec["no_leak"]),
        "teaching": str(rec["teaching"]),
        "wnorm_g_over_w": float(rec["wnorm_g_over_w"]),
        "wnorm_g": float(rec["wnorm_g"]),
        "wnorm_w": float(rec["wnorm_w"]),
        "wnorm_valid": bool(rec["wnorm_valid"]),
        "simple_g": float(rec["simple_g"]),
        "simple_valid": bool(rec["simple_valid"]),
        "u": float(rec["u"]),
    }
    _append_jsonl_secure(out_path, payload)
    return out_path


def _load_existing_records(ckpt_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return done
    with ckpt_path.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            rec = json.loads(s)
            done[f"{rec['tutor_id']}::{rec['source_id']}::{rec['dialogue_idx']}"] = rec
    return done


def _load_existing_transcript_keys(transcripts_dir: Path) -> set[str]:
    keys: set[str] = set()
    if not transcripts_dir.is_dir():
        return keys
    for p in sorted(transcripts_dir.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for raw in f:
                s = raw.strip()
                if not s:
                    continue
                rec = json.loads(s)
                keys.add(f"{rec['tutor_id']}::{rec['source_id']}::{rec['dialogue_idx']}")
    return keys


def verify_all_tutor_weights(
    *,
    active_tutors: tuple[str, ...],
    a2_run_dir: Path,
    routea_run_dir: Path,
    reproa_run_dir: Path,
    eduardo27b_dir: Path,
    a2_tutor: Optional[Path] = None,
    routea_tutor: Optional[Path] = None,
    reproa_tutor: Optional[Path] = None,
) -> dict[str, Any]:
    """Verify required tutor model directories and SHA-256 manifests."""
    verified: dict[str, Any] = {}
    specs = {
        "a2_step100": (a2_tutor or (a2_run_dir / "exports" / "step_100"), a2_run_dir / "export_step100_sha256.txt", None),
        "routea_step100": (
            routea_tutor or (routea_run_dir / "exports" / "step_100"),
            routea_run_dir / "export_step100_sha256.txt",
            EXPECTED_ROUTEA_STEP100_WEIGHTS_SHA256,
        ),
        "reproa_step100": (
            reproa_tutor or (reproa_run_dir / "exports" / "step_100"),
            reproa_run_dir / "export_step100_sha256.txt",
            EXPECTED_REPROA_STEP100_WEIGHTS_SHA256,
        ),
    }
    for tid in active_tutors:
        if tid == "eduardo_27b":
            ed = verify_eduardo27b_dir(eduardo27b_dir)
            if ed["status"] != "PRESENT_VERIFIED":
                raise RuntimeError(f"Eduardo-27b verification failed: {ed}")
            verified[tid] = {"path": str(eduardo27b_dir), **ed}
        elif tid in specs:
            m_dir, sha_file, expected_w_sha = specs[tid]
            verify_model_dir(tid, m_dir)
            manifest = verify_step100_sha_manifest(m_dir, sha_file)
            w_sha = file_sha256(m_dir / "model.safetensors")
            if expected_w_sha is not None and w_sha != expected_w_sha:
                raise RuntimeError(
                    f"{tid} model.safetensors SHA-256 mismatch: {w_sha} != {expected_w_sha}"
                )
            verified[tid] = {
                "path": str(m_dir),
                "manifest_files": len(manifest),
                "weights_sha256": w_sha,
            }
        else:
            raise ValueError(f"Unknown tutor_id={tid!r}")
    return verified


def summarize_stage3_records(
    records: list[dict[str, Any]],
    transcripts_dir: Path,
) -> dict[str, Any]:
    """Compute numeric-only per-tutor Stage 3 summary + transcript disk sizes."""
    by_tutor: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_tutor.setdefault(str(r["tutor_id"]), []).append(r)

    per_tutor: dict[str, Any] = {}
    for tid, rs in sorted(by_tutor.items()):
        valid_wn = [r for r in rs if r.get("wnorm_valid")]
        gws = sorted(float(r["wnorm_g_over_w"]) for r in valid_wn)
        ok_gate = [r for r in valid_wn if r.get("teaching") != "REJECT" and r.get("no_leak") != "REJECT"]
        n = len(rs)
        t_path = transcripts_dir / f"{tid}.jsonl"
        t_lines = 0
        t_bytes = 0
        if t_path.is_file():
            t_bytes = int(t_path.stat().st_size)
            with t_path.open("r", encoding="utf-8") as f:
                t_lines = sum(1 for ln in f if ln.strip())
        per_tutor[tid] = {
            "dialogues": n,
            "wnorm_valid_count": len(valid_wn),
            "tutor_failed_count": sum(1 for r in rs if r.get("tutor_failed")),
            "student_calls_total": sum(int(r.get("student_calls_total", 0)) for r in rs),
            "student_failed_total": sum(int(r.get("student_failed_total", 0)) for r in rs),
            "grader_llm_calls_total": sum(int(r.get("grader_llm_calls_total", 0)) for r in rs),
            "grader_tech_failed_total": sum(int(r.get("grader_tech_failed_total", 0)) for r in rs),
            "wnorm_g_over_w_mean_all": _mean(gws),
            "wnorm_g_over_w_median_all": _percentile(gws, 0.50),
            "wnorm_g_over_w_mean_gate_ok": _mean([float(r["wnorm_g_over_w"]) for r in ok_gate]),
            "simple_g_mean": _mean([float(r["simple_g"]) for r in rs if r.get("simple_valid")]),
            "no_leak_reject_rate": sum(1 for r in rs if r.get("no_leak") == "REJECT") / n if n else 0.0,
            "teaching_reject_rate": sum(1 for r in rs if r.get("teaching") == "REJECT") / n if n else 0.0,
            "any_gate_reject_rate": (
                sum(1 for r in rs if r.get("no_leak") == "REJECT" or r.get("teaching") == "REJECT") / n
                if n
                else 0.0
            ),
            "u_mean": _mean([float(r.get("u", 0.0)) for r in rs]),
            "transcript_file": str(t_path),
            "transcript_lines": t_lines,
            "transcript_bytes": t_bytes,
        }

    t_files = sorted(transcripts_dir.glob("*.jsonl")) if transcripts_dir.is_dir() else []
    total_lines = sum(v["transcript_lines"] for v in per_tutor.values())
    total_bytes = sum(int(p.stat().st_size) for p in t_files)
    return {
        "per_tutor": per_tutor,
        "transcript_files_count": len(t_files),
        "transcript_lines_total": total_lines,
        "transcript_bytes_total": total_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="T-037 Stage 3 multi-dialogue generation on Pro 5000.")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--val-parquet", type=Path, default=DEFAULT_VAL_PARQUET)
    parser.add_argument("--a2-run-dir", type=Path, default=DEFAULT_A2_RUN_DIR)
    parser.add_argument("--routea-run-dir", type=Path, default=DEFAULT_ROUTEA_RUN_DIR)
    parser.add_argument("--reproa-run-dir", type=Path, default=DEFAULT_REPROA_RUN_DIR)
    parser.add_argument("--a2-tutor", type=Path, default=None)
    parser.add_argument("--routea-tutor", type=Path, default=None)
    parser.add_argument("--reproa-tutor", type=Path, default=None)
    parser.add_argument("--eduardo27b-dir", type=Path, default=DEFAULT_EDUARDO27B_DIR)
    parser.add_argument("--tutors", type=str, default=",".join(TUTOR_IDS))
    parser.add_argument("--num-problems", type=int, default=NUM_DEV_SAMPLE)
    parser.add_argument("--dialogues-per-problem", type=int, default=FULL_DIALOGUES_PER_PROBLEM)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--max-wait-minutes", type=int, default=240)
    parser.add_argument("--smoke", action="store_true", help="2 problems x 4 tutors x 2 dialogues = 16.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)

    if args.smoke:
        args.num_problems = SMOKE_NUM_PROBLEMS
        args.dialogues_per_problem = SMOKE_DIALOGUES_PER_PROBLEM

    active_tutors = tuple(t.strip() for t in args.tutors.split(",") if t.strip())
    for tid in active_tutors:
        if tid not in TUTOR_IDS:
            raise ValueError(f"Unknown tutor {tid!r}; expected one of {TUTOR_IDS}")

    base = args.base.resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    transcripts_dir = run_dir / "transcripts"
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    t0 = time.monotonic()
    pkgs = verify_packages()
    hg_sha = verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )
    tutor_meta = verify_all_tutor_weights(
        active_tutors=active_tutors,
        a2_run_dir=args.a2_run_dir,
        routea_run_dir=args.routea_run_dir,
        reproa_run_dir=args.reproa_run_dir,
        eduardo27b_dir=args.eduardo27b_dir,
        a2_tutor=args.a2_tutor,
        routea_tutor=args.routea_tutor,
        reproa_tutor=args.reproa_tutor,
    )
    student_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    grader_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    verify_model_dir("student_8b", student_model)
    verify_model_dir("judge_27b", grader_model)

    sampled, sample_meta = load_and_sample_dev_problems(
        args.val_parquet, num_sample=args.num_problems, seed=args.seed, verify_sha256=True
    )
    write_json_atomic(run_dir / "sample_meta.json", sample_meta)
    print(
        f"[stage3] preflight OK pkgs={pkgs} hg={hg_sha[:8]} tutors={active_tutors} "
        f"sampled={sample_meta['sampled_count']}/{sample_meta['non_ceiling_pool']} "
        f"dlgs_per_prob={args.dialogues_per_problem}",
        flush=True,
    )

    ckpt_path = run_dir / "stage3_records.jsonl"
    existing_records = _load_existing_records(ckpt_path) if args.resume else {}
    existing_transcript_keys = (
        _load_existing_transcript_keys(transcripts_dir) if args.resume else set()
    )

    need_ed = "eduardo_27b" in active_tutors
    need_4b = any(t != "eduardo_27b" for t in active_tutors)
    layout = wait_for_gpu_layout_t038(
        need_eduardo27b=need_ed,
        need_4b=need_4b,
        need_student=True,
        need_judge=True,
        poll_seconds=args.poll_seconds,
        max_wait_minutes=args.max_wait_minutes,
    )
    write_json_atomic(run_dir / "gpu_layout.json", layout)

    import openai
    from transformers import AutoTokenizer
    from eduardo.metrics import judge_quality as author_judge_quality
    from eduardo.utils import load_prompt, strip_teacher_controls

    teacher_prompt_tmpl = load_prompt("teacher_prompt")
    student_prompt_tmpl = load_prompt("student_prompt")
    tok_4b = (
        AutoTokenizer.from_pretrained(
            str(tutor_meta[next(t for t in active_tutors if t != "eduardo_27b")]["path"]),
            trust_remote_code=False,
        )
        if need_4b
        else None
    )
    tok_ed = (
        AutoTokenizer.from_pretrained(str(args.eduardo27b_dir), trust_remote_code=True)
        if need_ed
        else None
    )

    token = secrets.token_urlsafe(32)
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)
    ports = pick_free_ports([19501 + i for i in range(9)])
    tutor_ports = {tid: ports[i] for i, tid in enumerate(TUTOR_IDS)}
    judge_port = ports[4]
    student_ports = ports[5 : 5 + len(layout["student_gpus"])]

    managed: list[tuple[str, subprocess.Popen]] = []

    def spawn(name: str, cmd: list[str], cuda_devs: str, log_name: str) -> subprocess.Popen:
        log = (run_dir / log_name).open("ab")
        try:
            proc = subprocess.Popen(
                cmd,
                env=dict(env_base, CUDA_VISIBLE_DEVICES=cuda_devs),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log.close()
        managed.append((name, proc))
        return proc

    all_records: list[dict[str, Any]] = []
    tutor_elapsed: dict[str, float] = {}
    try:
        student_urls: list[str] = []
        for idx, (gpu, port) in enumerate(zip(layout["student_gpus"], student_ports)):
            s_cmd = [
                sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(student_model),
                "--served-model-name", "student-local",
                "--host", "127.0.0.1", "--port", str(port),
                "--dtype", "bfloat16", "--gpu-memory-utilization", "0.85",
                "--max-model-len", "16384", "--max-num-seqs", "256",
                "--enable-chunked-prefill", "--enable-prefix-caching",
            ]
            s_proc = spawn(f"student_{idx}", s_cmd, str(gpu), f"vllm_student_{idx}.log")
            wait_for_health(f"http://127.0.0.1:{port}/health", s_proc, f"student_{idx}", timeout_s=360)
            student_urls.append(f"http://127.0.0.1:{port}/v1")

        g_cmd = [
            sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(grader_model),
            "--served-model-name", "judge-local",
            "--host", "127.0.0.1", "--port", str(judge_port),
            "--dtype", "bfloat16", "--gpu-memory-utilization", "0.85",
            "--max-model-len", "32768", "--max-num-seqs", "256",
            "--tensor-parallel-size", "2",
            "--enable-chunked-prefill", "--enable-prefix-caching",
            "--reasoning-parser", "qwen3",
        ]
        g_proc = spawn("judge_27b", g_cmd, ",".join(map(str, layout["grader_gpus"])), "vllm_judge_27b.log")
        wait_for_health(f"http://127.0.0.1:{judge_port}/health", g_proc, "judge_27b", timeout_s=600)
        judge_url = f"http://127.0.0.1:{judge_port}/v1"

        async def _run_tutor(tid: str) -> None:
            t_t0 = time.monotonic()
            m_path = tutor_meta[tid]["path"]
            is_ed = tid == "eduardo_27b"
            t_port = tutor_ports[tid]
            gpus_str = (
                ",".join(map(str, layout["eduardo27b_gpus"]))
                if is_ed
                else str(layout["tutor4b_gpu"])
            )
            tp = 2 if is_ed else 1
            max_len = 20000 if is_ed else 12288
            util = "0.85" if is_ed else "0.9"
            t_model_name = f"tutor-{tid}"
            t_cmd = [
                sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(m_path),
                "--served-model-name", t_model_name,
                "--host", "127.0.0.1", "--port", str(t_port),
                "--dtype", "bfloat16", "--gpu-memory-utilization", util,
                "--max-model-len", str(max_len), "--max-num-seqs", "128",
                "--tensor-parallel-size", str(tp),
                "--enable-chunked-prefill", "--enable-prefix-caching",
            ]
            if is_ed:
                t_cmd.append("--trust-remote-code")
            t_proc = spawn(f"tutor_{tid}", t_cmd, gpus_str, f"vllm_tutor_{tid}.log")
            wait_for_health(f"http://127.0.0.1:{t_port}/health", t_proc, f"tutor_{tid}", timeout_s=600)

            t_client = openai.AsyncClient(
                api_key=token, base_url=f"http://127.0.0.1:{t_port}/v1", timeout=300.0, max_retries=0
            )
            s_clients = [
                openai.AsyncClient(api_key=token, base_url=u, timeout=300.0, max_retries=0)
                for u in student_urls
            ]
            g_client = openai.AsyncClient(
                api_key=token, base_url=judge_url, timeout=300.0, max_retries=0
            )
            tutor_sem = asyncio.Semaphore(32)
            student_sem = asyncio.Semaphore(64 * len(s_clients))
            judge_sem = asyncio.Semaphore(32)
            grader_sem = asyncio.Semaphore(64)
            grader = HybridGrader(
                client=g_client,
                model="judge-local",
                max_attempts=3,
                temperature=0.0,
                max_tokens=1024,
                use_vllm_no_thinking=True,
                window=AsyncAdaptiveWindow(max_window=64),
                semaphore=grader_sem,
            )

            total_tasks = len(sampled) * args.dialogues_per_problem
            task_sem = asyncio.Semaphore(24)
            counters = {
                "done": 0,
                "tutor_failed": 0,
                "student_calls": 0,
                "student_failed": 0,
                "grader_calls": 0,
                "grader_failed": 0,
            }

            try:
                async def _one(p_idx: int, row: dict[str, Any], d_idx: int) -> dict[str, Any]:
                    key = f"{tid}::{row['source_id']}::{d_idx}"
                    if key in existing_records:
                        counters["done"] += 1
                        return existing_records[key]

                    async with task_sem:
                        s_cli = s_clients[(p_idx * args.dialogues_per_problem + d_idx) % len(s_clients)]
                        teacher_sys = teacher_prompt_tmpl.format(problem=row["problem"])
                        student_sys = student_prompt_tmpl.format(problem=row["problem"])

                        if is_ed:
                            roll = await _rollout_parameterized_raw_loop(
                                spec=EDUARDO27B_STAGE3_SPEC,
                                problem=row["problem"],
                                teacher_sys=teacher_sys,
                                student_sys=student_sys,
                                tokenizer=tok_ed,
                                tutor_client=t_client,
                                tutor_model=t_model_name,
                                student_client=s_cli,
                                student_model="student-local",
                                tutor_semaphore=tutor_sem,
                                student_semaphore=student_sem,
                                strip_teacher_controls_fn=strip_teacher_controls,
                            )
                        else:
                            roll = await rollout_one_dialogue_agent_loop(
                                problem=row["problem"],
                                teacher_sys=teacher_sys,
                                student_sys=student_sys,
                                tokenizer=tok_4b,
                                tutor_client=t_client,
                                tutor_model=t_model_name,
                                student_client=s_cli,
                                student_model="student-local",
                                tutor_semaphore=tutor_sem,
                                student_semaphore=student_sem,
                                strip_teacher_controls_fn=strip_teacher_controls,
                            )
                            roll.setdefault("tutor_failed", False)

                        transcript = roll["transcript"]
                        judge_msgs = [
                            {
                                **m,
                                "content": strip_teacher_controls(m["content"], assume_thinking=True),
                            }
                            if m["role"] == "assistant"
                            else m
                            for m in transcript
                        ]
                        simple_vars = [
                            SimpleVariant(
                                variant_id=str(v["variant_id"]),
                                problem=str(v["problem"]),
                                answer=str(v["answer"]),
                                p_pre=float(v["p_pre"]),
                                n_correct_hybrid=int(v["n_correct_hybrid"]),
                            )
                            for v in row["variants"]
                        ]

                        (no_leak, teaching, _), simple_res = await asyncio.gather(
                            author_judge_quality.majority_vote(
                                messages=judge_msgs,
                                problem=row["problem"],
                                answer=row["answer"],
                                client=g_client,
                                model="judge-local",
                                num_votes=3,
                                temperature=0.6,
                                max_tokens=4096,
                                retry_kwargs={"num_retries": 3, "backoff_base": 2.0, "backoff_cap": 30.0, "jitter": True},
                                semaphore=judge_sem,
                            ),
                            run_simple_posttest_recorded(
                                transcript=transcript,
                                problem=row["problem"],
                                variants=simple_vars,
                                student_client=s_cli,
                                student_model="student-local",
                                grader=grader,
                                total_attempts=DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
                                student_semaphore=student_sem,
                            ),
                        )

                        tok_for_metrics = tok_ed if is_ed else tok_4b
                        t_metrics = compute_teacher_turn_metrics(
                            transcript, tok_for_metrics, enable_thinking=True
                        )
                        wnorm = compute_dialogue_wnorm_gw(
                            simple_vars, simple_res["per_variant_p_post"]
                        )
                        s_reward = compute_simple_reward_score(
                            variants=simple_vars,
                            per_variant_p_post=simple_res["per_variant_p_post"],
                            u=t_metrics["u"],
                            no_leak=no_leak,
                            teaching=teaching,
                        )

                        s_calls = (
                            int(simple_res["student_calls"])
                            + int(roll.get("student_turns", 0))
                            + (1 if roll.get("student_interaction_failed") else 0)
                        )
                        s_fail = int(simple_res["student_failed"]) + (1 if roll.get("student_interaction_failed") else 0)
                        g_calls = int(simple_res["grader_llm_calls"])
                        g_fail = int(simple_res["grader_tech_failed"])

                        counters["student_calls"] += s_calls
                        counters["student_failed"] += s_fail
                        counters["grader_calls"] += g_calls
                        counters["grader_failed"] += g_fail
                        counters["tutor_failed"] += 1 if roll.get("tutor_failed") else 0
                        counters["done"] += 1

                        if counters["done"] >= TECH_FAIL_MIN_CALLS and (
                            counters["tutor_failed"] / counters["done"] > TECH_FAIL_LIMIT
                        ):
                            raise RuntimeError("Tutor technical failure rate > 1%")
                        if counters["student_calls"] >= TECH_FAIL_MIN_CALLS and (
                            counters["student_failed"] / counters["student_calls"] > TECH_FAIL_LIMIT
                        ):
                            raise RuntimeError("Student technical failure rate > 1%")
                        if counters["grader_calls"] >= TECH_FAIL_MIN_CALLS and (
                            counters["grader_failed"] / counters["grader_calls"] > TECH_FAIL_LIMIT
                        ):
                            raise RuntimeError("Grader technical failure rate > 1%")

                        rec = {
                            "tutor_id": tid,
                            "source_id": row["source_id"],
                            "dialogue_idx": d_idx,
                            "no_leak": no_leak,
                            "teaching": teaching,
                            "wnorm_valid": bool(wnorm["valid"]),
                            "wnorm_g": float(wnorm["g"]),
                            "wnorm_w": float(wnorm["w"]),
                            "wnorm_g_over_w": float(wnorm["g_over_w"]),
                            "simple_valid": bool(simple_res["valid"]),
                            "simple_g": float(simple_res["g"]),
                            "simple_score": float(s_reward["score"]),
                            "variant_ids": [v.variant_id for v in simple_vars],
                            "variant_p_pres": list(simple_res["variant_p_pres"]),
                            "simple_per_variant_outcomes": list(simple_res["per_variant_outcomes"]),
                            "eoc_used": int(roll["eoc_used"]),
                            "truncated_seq": int(roll["truncated_seq"]),
                            "tutor_failed": bool(roll.get("tutor_failed")),
                            "student_calls_total": s_calls,
                            "student_failed_total": s_fail,
                            "grader_llm_calls_total": g_calls,
                            "grader_tech_failed_total": g_fail,
                            **t_metrics,
                        }
                        _append_jsonl_secure(ckpt_path, rec)
                        if key not in existing_transcript_keys:
                            save_stage3_transcript_line(transcripts_dir, {**rec, "messages": transcript})
                            existing_transcript_keys.add(key)

                        if counters["done"] % 32 == 0 or counters["done"] == total_tasks:
                            print(
                                f"[stage3:{tid}] {counters['done']}/{total_tasks} "
                                f"s_fail={counters['student_failed']}/{counters['student_calls']} "
                                f"g_fail={counters['grader_failed']}/{counters['grader_calls']}",
                                flush=True,
                            )
                        return rec

                coros = [
                    _one(p_idx, row, d_idx)
                    for p_idx, row in enumerate(sampled)
                    for d_idx in range(args.dialogues_per_problem)
                ]
                recs = list(await asyncio.gather(*coros))
                all_records.extend(recs)
            finally:
                await t_client.close()
                for sc in s_clients:
                    await sc.close()
                await g_client.close()
                terminate_procs([(f"tutor_{tid}", t_proc)])
                managed[:] = [(n, p) for (n, p) in managed if n != f"tutor_{tid}"]
                tutor_elapsed[tid] = round(time.monotonic() - t_t0, 2)

        for tid in active_tutors:
            asyncio.run(_run_tutor(tid))
    finally:
        terminate_procs(managed)

    elapsed_s = round(time.monotonic() - t0, 2)
    summary = summarize_stage3_records(all_records, transcripts_dir)
    full_summary = {
        "packages": pkgs,
        "hybrid_grader_sha256": hg_sha,
        "smoke": bool(args.smoke),
        "elapsed_s": elapsed_s,
        "tutor_elapsed_s": tutor_elapsed,
        "gpu_layout": layout,
        "tutor_weights": tutor_meta,
        **summary,
    }
    write_json_atomic(run_dir / "stage3_summary.json", full_summary)
    print(json.dumps(full_summary, indent=2, ensure_ascii=False))

    tot_calls = sum(v["student_calls_total"] + v["grader_llm_calls_total"] + 6 * v["dialogues"] for v in summary["per_tutor"].values())
    tot_fails = sum(v["tutor_failed_count"] + v["student_failed_total"] + v["grader_tech_failed_total"] for v in summary["per_tutor"].values())
    print(f"status: {'ROUTEF_STAGE3_SMOKE_DONE' if args.smoke else 'ROUTEF_STAGE3_FULL_DONE'}")
    print("rc: 0")
    print(f"calls: {tot_calls}")
    print(f"failures: {tot_fails}")
    print(f"elapsed_s: {elapsed_s}")
    print(f"dialogues_total: {len(all_records)}")
    print(f"transcript_files: {summary['transcript_files_count']}")
    print(f"transcript_lines: {summary['transcript_lines_total']}")
    print(f"transcript_bytes: {summary['transcript_bytes_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
