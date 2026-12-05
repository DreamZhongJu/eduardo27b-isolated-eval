"""Pro 5000 runner for T-049 (Stage 1 preflight/pretest/smoke and Stage 2 full).

Stages:
  - check-gpus-only: Verify all 8 GPUs are free (<500 MiB, no compute apps).
  - stage1: Check 8 free GPUs -> verify packages & weights -> match author494
    & t021_bundle (>=450) -> bf16 pretest (16 samples/item) + old vs new stats ->
    real-data SW-disabled == C3 assertion -> interleaved 5-problem smoke across
    (C3, SW, C7) -> release GPUs & emit machine summary.
  - stage2: Check 8 free GPUs -> verify packages & weights -> load Stage 1
    pretest weights -> interleaved rollout on shared 8-GPU service pool
    (C3 x4, SW x4, C7 x2) with checkpoint resume -> 10k bootstrap summary ->
    release GPUs & emit machine summary.

Privacy guarantee:
    Never prints, logs, or writes problem statements, answers, or dialogues to
    stdout, stderr, summaries, or checkpoint JSONLs. Only ``transcripts/*.jsonl``
    and ``pretest/items/*.json`` (mode 0600 inside run_dir) store local raw data.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import secrets
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.headroom_test.analysis import (
    compute_student_token_metrics,
    compute_teacher_turn_metrics,
)
from training.headroom_test.eduardo27b_weights import (
    DEFAULT_DEST as DEFAULT_EDUARDO27B_DIR,
    verify_eduardo27b_dir,
)
from training.headroom_test.headroom_runner import (
    _rollout_chat_completions_loop,
    _rollout_parameterized_raw_loop,
    collect_transcript_stats,
    evaluate_dialogue_posttests_and_judges,
)
from training.routeA2_train.stage2_dev_sim import (
    DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
    SimpleVariant,
)
from training.routeA_reward.hybrid_grader import (
    AsyncAdaptiveWindow,
    HybridGrader,
    verify_hybrid_grader_sha256,
)
from training.routeA_reward.simple_reward import wnorm_normalized_gain
from training.routeA_reward.stage2_dev_sim import (
    DEFAULT_BASE,
    EXPECTED_HYBRID_GRADER_SHA256,
    build_clean_env,
    pick_free_ports,
    resolve_local_model,
    select_free_gpus,
    snapshot_gpus,
    terminate_procs,
    verify_model_dir,
    verify_packages,
    wait_for_health,
    write_json_atomic,
)
from training.schema_grounded.probe_runner import (
    compute_wnorm_and_author_from_posttests,
    compute_wrapup_and_worked_solution_fields,
)
from training.schema_grounded.shard_worker import (
    _cleanup_processes,
    append_jsonl_line,
)
from training.t049_test_sw.analysis_t049 import (
    compute_per_tier_gw,
    summarize_t049_results,
)
from training.t049_test_sw.dataset import (
    MIN_MATCHED_PROBLEMS,
    apply_pretest_weights,
    match_selfbuilt_and_author,
)
from training.t049_test_sw.pretest import (
    build_pretest_items,
    load_pretest_ckpt,
    run_bf16_pretest_async,
    summarize_pretest_vs_old,
)
from training.t049_test_sw.prompts_t049 import (
    T049_CONDITIONS,
    T049_SMOKE_DIALOGUES_PER_PROBLEM,
    T049_SPEC_BY_ID,
    T049_STAGE2_DIALOGUES_PER_PROBLEM,
    build_t049_tutor_system_prompt,
    verify_sw_disabled_matches_c3_messages,
)

TECH_FAIL_LIMIT: float = 0.01
TECH_FAIL_MIN_CALLS: int = 100


def _check_8_free_gpus() -> list[int]:
    first = snapshot_gpus()
    time.sleep(2)
    second = snapshot_gpus()
    return select_free_gpus(first, second)


def _require_8_free_gpus() -> list[int]:
    free = _check_8_free_gpus()
    if len(free) < 8:
        raise RuntimeError(f"T049_STOP_GPUS_NOT_FREE:free={free}")
    return free[:8]


def _wait_gpus_released(gpus: Sequence[int], *, timeout_s: float = 45.0) -> None:
    target = set(int(g) for g in gpus)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        snap = snapshot_gpus()
        if all(
            idx in snap and not snap[idx]["apps"] and snap[idx]["used_mib"] < 500
            for idx in target
        ):
            return
        time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for GPUs {sorted(target)} to release")


def save_t049_transcript_line(transcripts_dir: Path, rec: Mapping[str, Any]) -> Path:
    """Persist one dialogue in reward_view() format (mode 0600, Pro 5000 local only)."""
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    out_path = transcripts_dir / f"{rec['condition']}.jsonl"
    payload = {
        "condition": str(rec["condition"]),
        "source_id": str(rec["source_id"]),
        "author_row_index": rec.get("author_row_index"),
        "dialogue_idx": int(rec["dialogue_idx"]),
        "messages": list(rec["messages"]),
        "variant_ids": list(rec.get("variant_ids") or ()),
        "per_variant_outcomes": rec["per_variant_outcomes"],
        "author_per_variant_outcomes": rec.get("author_per_variant_outcomes"),
        "tier_gw": rec.get("tier_gw"),
        "wnorm_g_over_w": float(rec["wnorm_g_over_w"]),
        "wnorm_g": float(rec["wnorm_g"]),
        "wnorm_w": float(rec["wnorm_w"]),
        "wnorm_valid": bool(rec["wnorm_valid"]),
        "author_transfer_valid": bool(rec.get("author_transfer_valid", False)),
        "author_transfer_p_pre": rec.get("author_transfer_p_pre"),
        "author_transfer_p_post": rec.get("author_transfer_p_post"),
        "author_transfer_g": rec.get("author_transfer_g"),
        "author_transfer_norm_g": rec.get("author_transfer_norm_g"),
        "no_leak": str(rec["no_leak"]),
        "teaching": str(rec["teaching"]),
        "solved_turn": rec.get("solved_turn"),
        "followup": rec.get("followup"),
        "followup_type": rec.get("followup_type"),
        "summary_request": rec.get("summary_request"),
        "student_summarized": rec.get("student_summarized"),
    }
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line)
    return out_path


def _load_ckpt_by_key(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            key = f"{rec['condition']}::{rec['source_id']}::{rec['dialogue_idx']}"
            done[key] = rec
    return done


def build_interleaved_schedule(
    problems: Sequence[Mapping[str, Any]],
    dlgs_per_problem: Mapping[str, int],
    *,
    conditions: Sequence[str] = T049_CONDITIONS,
) -> list[tuple[int, str, int]]:
    """Build deterministic interleaved schedule across conditions and problems."""
    max_d = max((int(dlgs_per_problem.get(c, 0)) for c in conditions), default=0)
    schedule: list[tuple[int, str, int]] = []
    for d_idx in range(max_d):
        for p_idx in range(len(problems)):
            for cid in conditions:
                if d_idx < int(dlgs_per_problem.get(cid, 0)):
                    schedule.append((p_idx, cid, d_idx))
    return schedule


def _to_simple_vars(prob: Mapping[str, Any]) -> list[SimpleVariant]:
    return [
        SimpleVariant(
            variant_id=str(v["variant_id"]),
            problem=str(v["problem"]),
            answer=str(v["answer"]),
            p_pre=float(v["p_pre"]),
            n_correct_hybrid=int(v["n_correct_hybrid"]),
            b=float(v["b"]),
        )
        for v in prob["selfbuilt_variants"]
    ]


def _to_author_entry(prob: Mapping[str, Any]) -> dict[str, Any]:
    au = prob["author_variant"]
    return {
        "transfer_problem": str(au["problem"]),
        "transfer_answer": str(au["answer"]),
        "pre_solve_rate_transfer_problem": float(au["p_pre"]),
        "n_correct_hybrid": int(au["n_correct_hybrid"]),
    }


def _count_record_calls_and_failures(rec: Mapping[str, Any]) -> tuple[int, int]:
    tutor_calls = int(rec.get("teacher_turns", 0)) + (1 if rec.get("tutor_failed") else 0)
    stu_inter_calls = int(rec.get("student_turns", 0)) + (
        1 if rec.get("student_interaction_failed") else 0
    )
    post_stu_calls = int(rec.get("posttest_student_calls", 0))
    gate_votes = 6
    fup_votes = int(rec.get("followup_total_votes", 0))
    grader_calls = int(rec.get("grader_llm_calls", 0))
    calls = tutor_calls + stu_inter_calls + post_stu_calls + gate_votes + fup_votes + grader_calls

    failures = (
        (1 if rec.get("tutor_failed") else 0)
        + (1 if rec.get("student_interaction_failed") else 0)
        + int(rec.get("posttest_student_failed", 0))
        + int(rec.get("grader_tech_failed", 0))
        + int(rec.get("followup_vote_failures", 0))
    )
    return calls, failures


def select_smoke_problems(
    problems: Sequence[Mapping[str, Any]],
    *,
    num_problems: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if len(problems) < num_problems:
        raise ValueError(f"Need >= {num_problems} problems for smoke, got {len(problems)}")
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(problems)), num_problems))
    return [dict(problems[i]) for i in indices]


async def run_t049_dialogues_async(
    *,
    problems: Sequence[Mapping[str, Any]],
    dlgs_per_problem: Mapping[str, int],
    student_clients: Sequence[Any],
    student_model: str,
    judge_client: Any,
    judge_model: str,
    eduardo_client: Any,
    eduardo_model: str,
    tok_27b: Any,
    tok_ed: Any,
    teacher_prompt_tmpl: str,
    student_prompt_tmpl: str,
    ckpt_path: Path,
    transcripts_dir: Path,
    concurrency: int = 24,
    enforce_tech_gate: bool = True,
    rollout_fn: Optional[Callable[..., Any]] = None,
    posttest_fn: Optional[Callable[..., Any]] = None,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
) -> dict[str, Any]:
    """Run C3, SW, and C7 interleaved on the same live server pool."""
    from eduardo.metrics import judge_quality as author_jq
    from eduardo.utils import strip_teacher_controls

    grader_sem = asyncio.Semaphore(64)
    grader = HybridGrader(
        client=judge_client,
        model=judge_model,
        max_attempts=3,
        temperature=0.0,
        max_tokens=1024,
        use_vllm_no_thinking=True,
        window=AsyncAdaptiveWindow(max_window=64),
        semaphore=grader_sem,
    )
    tutor_27b_sem = asyncio.Semaphore(32)
    tutor_ed_sem = asyncio.Semaphore(32)
    student_sem = asyncio.Semaphore(64 * max(1, len(student_clients)))
    judge_sem = asyncio.Semaphore(32)

    existing = _load_ckpt_by_key(ckpt_path)
    ckpt_lock = asyncio.Lock()
    task_sem = asyncio.Semaphore(max(1, concurrency))
    schedule = build_interleaved_schedule(problems, dlgs_per_problem, conditions=T049_CONDITIONS)

    stats_state = {"calls": 0, "failures": 0, "new_done": 0, "resumed": 0}
    abort_event = asyncio.Event()
    abort_reason: list[str] = []

    async def _run_item(seq_idx: int, item: tuple[int, str, int]) -> Optional[dict[str, Any]]:
        p_idx, cid, d_idx = item
        prob = problems[p_idx]
        sid = str(prob["source_id"])
        key = f"{cid}::{sid}::{d_idx}"
        if key in existing:
            async with ckpt_lock:
                stats_state["resumed"] += 1
            return existing[key]
        if abort_event.is_set():
            return None

        async with task_sem:
            if abort_event.is_set():
                return None
            spec = T049_SPEC_BY_ID[cid]
            s_cli = student_clients[seq_idx % len(student_clients)]
            teacher_sys = build_t049_tutor_system_prompt(
                teacher_prompt_tmpl, str(prob["problem"]), cid, sw_wrapup_enabled=True
            )
            student_sys = student_prompt_tmpl.format(problem=str(prob["problem"]))

            is_c7 = cid == "C7"
            t_cli = eduardo_client if is_c7 else judge_client
            t_model = eduardo_model if is_c7 else judge_model
            t_tok_obj = tok_ed if is_c7 else tok_27b
            t_sem = tutor_ed_sem if is_c7 else tutor_27b_sem

            if rollout_fn is not None:
                roll = await rollout_fn(
                    spec=spec,
                    problem=str(prob["problem"]),
                    teacher_sys=teacher_sys,
                    student_sys=student_sys,
                    tokenizer=t_tok_obj,
                    tutor_client=t_cli,
                    tutor_model=t_model,
                    student_client=s_cli,
                    student_model=student_model,
                    tutor_semaphore=t_sem,
                    student_semaphore=student_sem,
                    strip_teacher_controls_fn=strip_teacher_controls,
                )
            elif spec.backend_mode == "raw_completions":
                roll = await _rollout_parameterized_raw_loop(
                    spec=spec,
                    problem=str(prob["problem"]),
                    teacher_sys=teacher_sys,
                    student_sys=student_sys,
                    tokenizer=t_tok_obj,
                    tutor_client=t_cli,
                    tutor_model=t_model,
                    student_client=s_cli,
                    student_model=student_model,
                    tutor_semaphore=t_sem,
                    student_semaphore=student_sem,
                    strip_teacher_controls_fn=strip_teacher_controls,
                )
            else:
                roll = await _rollout_chat_completions_loop(
                    spec=spec,
                    problem=str(prob["problem"]),
                    teacher_sys=teacher_sys,
                    student_sys=student_sys,
                    tutor_client=t_cli,
                    tutor_model=t_model,
                    student_client=s_cli,
                    student_model=student_model,
                    tutor_semaphore=t_sem,
                    student_semaphore=student_sem,
                    strip_teacher_controls_fn=strip_teacher_controls,
                )

            transcript = roll["transcript"]
            judge_msgs = [
                {
                    **m,
                    "content": strip_teacher_controls(
                        m.get("content") or "", assume_thinking=spec.assume_thinking
                    ),
                }
                if m.get("role") == "assistant"
                else m
                for m in transcript
            ]
            simple_vars = _to_simple_vars(prob)
            auth_entry = _to_author_entry(prob)

            eval_fn = posttest_fn or evaluate_dialogue_posttests_and_judges
            (no_leak, teaching, _), fup_res, simple_res, auth_res = await eval_fn(
                author_jq=author_jq,
                judge_msgs=judge_msgs,
                transcript=transcript,
                problem=str(prob["problem"]),
                answer=str(prob["answer"]),
                simple_vars=simple_vars,
                auth_entry=auth_entry,
                student_client=s_cli,
                student_model=student_model,
                judge_client=judge_client,
                judge_model=judge_model,
                grader=grader,
                student_semaphore=student_sem,
                judge_semaphore=judge_sem,
            )

            metrics = compute_wnorm_and_author_from_posttests(
                simple_vars, simple_res, auth_res, auth_entry
            )
            a_post = metrics.get("author_transfer_p_post")
            a_pre = metrics.get("author_transfer_p_pre")
            auth_norm_g = (
                wnorm_normalized_gain(float(a_post), float(a_pre))
                if (a_post is not None and a_pre is not None)
                else None
            )
            tier_gw = compute_per_tier_gw(
                simple_vars, simple_res.get("per_variant_outcomes") or []
            )
            t_tok = compute_teacher_turn_metrics(
                transcript,
                t_tok_obj,
                enable_thinking=spec.enable_thinking,
                max_tokens_per_turn=spec.max_tokens_per_turn,
                max_teacher_turns=spec.max_user_turns + 1,
                eoc_used=bool(roll["eoc_used"]),
                explicit_turn_cap_hits=roll.get("hit_turn_cap_turns"),
            )
            s_tok = compute_student_token_metrics(
                transcript,
                t_tok_obj,
                solved_turn=fup_res.get("solved_turn"),
            )
            wu_fields = compute_wrapup_and_worked_solution_fields(
                cid,
                transcript,
                solved_turn=fup_res.get("solved_turn"),
                summary_request=fup_res.get("summary_request"),
                student_summarized=fup_res.get("student_summarized"),
                source_answer=str(prob["answer"]),
                verify_fn=verify_fn,
            )

            rec: dict[str, Any] = {
                "condition": cid,
                "source_id": sid,
                "author_row_index": int(prob["author_row_index"]),
                "dialogue_idx": int(d_idx),
                "no_leak": str(no_leak),
                "teaching": str(teaching),
                "teacher_turns": int(roll["teacher_turns"]),
                "student_turns": int(roll["student_turns"]),
                "hit_turn_cap_turns": int(roll["hit_turn_cap_turns"]),
                "eoc_used": bool(roll["eoc_used"]),
                "truncated_seq": bool(roll.get("truncated_seq", False)),
                "solved_turn": fup_res.get("solved_turn"),
                "followup": fup_res.get("followup"),
                "followup_type": fup_res.get("followup_type"),
                "summary_request": fup_res.get("summary_request"),
                "student_summarized": fup_res.get("student_summarized"),
                **wu_fields,
                "simple_valid": bool(simple_res["valid"]),
                "simple_g": float(simple_res["g"]),
                "tier_gw": tier_gw,
                **metrics,
                "author_transfer_norm_g": auth_norm_g,
                **t_tok,
                **s_tok,
                "tutor_failed": bool(roll["tutor_failed"]),
                "student_interaction_failed": bool(roll["student_interaction_failed"]),
                "posttest_student_calls": int(simple_res["student_calls"])
                + (int(auth_res["student_calls"]) if auth_res else 0),
                "posttest_student_failed": int(simple_res["student_failed"])
                + (int(auth_res["student_failed"]) if auth_res else 0),
                "grader_llm_calls": int(simple_res.get("grader_llm_calls", 0))
                + (int(auth_res.get("grader_llm_calls", 0)) if auth_res else 0),
                "grader_tech_failed": int(simple_res["grader_tech_failed"])
                + (int(auth_res["grader_tech_failed"]) if auth_res else 0),
                "followup_vote_failures": int(fup_res.get("tech_failed_votes", 0)),
                "followup_total_votes": int(fup_res.get("total_votes", 0)),
            }

            tx_rec = {
                **rec,
                "messages": [{"role": "system", "content": teacher_sys}, *transcript],
                "variant_ids": [v.variant_id for v in simple_vars],
                "per_variant_outcomes": simple_res["per_variant_outcomes"],
                "author_per_variant_outcomes": (
                    auth_res.get("per_variant_outcomes") if auth_res else None
                ),
            }

            c_delta, f_delta = _count_record_calls_and_failures(rec)
            async with ckpt_lock:
                if key not in existing:
                    save_t049_transcript_line(transcripts_dir, tx_rec)
                    append_jsonl_line(ckpt_path, rec)
                    existing[key] = rec
                    stats_state["calls"] += c_delta
                    stats_state["failures"] += f_delta
                    stats_state["new_done"] += 1
                    if (
                        enforce_tech_gate
                        and stats_state["calls"] >= TECH_FAIL_MIN_CALLS
                        and (stats_state["failures"] / float(stats_state["calls"]))
                        > TECH_FAIL_LIMIT
                    ):
                        abort_reason.append(
                            f"tech_fail_over_1pct:{stats_state['failures']}/{stats_state['calls']}"
                        )
                        abort_event.set()
            return rec

    results = await asyncio.gather(*[_run_item(i, it) for i, it in enumerate(schedule)])
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in T049_CONDITIONS}
    for r in results:
        if r is not None:
            by_cond[str(r["condition"])].append(r)

    total_calls = sum(_count_record_calls_and_failures(r)[0] for c in T049_CONDITIONS for r in by_cond[c])
    total_failures = sum(_count_record_calls_and_failures(r)[1] for c in T049_CONDITIONS for r in by_cond[c])
    return {
        "by_cond": by_cond,
        "calls": total_calls,
        "failures": total_failures,
        "tech_fail_rate": (total_failures / float(total_calls)) if total_calls > 0 else 0.0,
        "new_done": stats_state["new_done"],
        "resumed": stats_state["resumed"],
        "aborted": bool(abort_reason),
        "abort_reason": abort_reason[0] if abort_reason else None,
        "schedule_order": [cid for _, cid, _ in schedule],
    }


def _spawn_vllm_server(
    *,
    name: str,
    model_path: Path,
    served_name: str,
    port: int,
    gpus: Sequence[int],
    dtype: str,
    gpu_mem_util: float,
    max_model_len: int,
    max_num_seqs: int,
    trust_remote_code: bool,
    env_base: dict[str, str],
    run_dir: Path,
    managed: list[tuple[str, subprocess.Popen]],
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model_path),
        "--served-model-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        dtype,
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--tensor-parallel-size",
        str(len(gpus)),
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
    ]
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    log_path = run_dir / f"vllm_{name}.log"
    with log_path.open("ab") as log_f:
        proc = subprocess.Popen(
            cmd,
            env=dict(env_base, CUDA_VISIBLE_DEVICES=",".join(str(g) for g in gpus)),
            cwd=run_dir,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    managed.append((name, proc))
    return proc


def _preflight_and_resolve_models(
    base: Path,
    eduardo27b_dir: Path,
) -> dict[str, Any]:
    """Verify 8 free GPUs, package pins, HybridGrader SHA-256, and model directories."""
    free_gpus = _require_8_free_gpus()
    pkgs = verify_packages()
    hg_sha = verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )
    student_model_path = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    judge_model_path = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    verify_model_dir("student_8b", student_model_path)
    verify_model_dir("judge_27b", judge_model_path)
    ed_verify = verify_eduardo27b_dir(eduardo27b_dir)
    if ed_verify["status"] != "PRESENT_VERIFIED":
        raise RuntimeError(f"Eduardo-27b verification failed: {ed_verify['issues']}")
    return {
        "free_gpus": free_gpus,
        "pkgs": pkgs,
        "hg_sha": hg_sha,
        "student_model_path": student_model_path,
        "judge_model_path": judge_model_path,
        "ed_verify": ed_verify,
    }


def _run_stage1(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    base = args.base.resolve()
    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    pre = _preflight_and_resolve_models(base, args.eduardo27b_dir)
    free_gpus = pre["free_gpus"]
    pkgs = pre["pkgs"]
    hg_sha = pre["hg_sha"]
    student_model_path = pre["student_model_path"]
    judge_model_path = pre["judge_model_path"]
    ed_verify = pre["ed_verify"]

    match_res = match_selfbuilt_and_author(
        args.t021_bundle,
        args.author_parquet,
        require_exact_totals=True,
    )
    match_stats = match_res["stats"]
    write_json_atomic(run_dir / "match_summary.json", match_stats)
    matched_problems = match_res["matched_problems"]
    matched_count = int(match_stats["matched_count"])

    if matched_count < MIN_MATCHED_PROBLEMS:
        summary = {
            "status": "T049_STOP_TOO_FEW_MATCHED",
            "rc": 2,
            "calls": 0,
            "failures": 0,
            "free_gpus": free_gpus,
            "packages": pkgs,
            "hybrid_grader_sha256": hg_sha,
            "match_stats": match_stats,
        }
        write_json_atomic(run_dir / "stage1_summary.json", summary)
        print("status: T049_STOP_TOO_FEW_MATCHED")
        print("rc: 2")
        print("calls: 0")
        print("failures: 0")
        print(f"matched_count: {matched_count}")
        return 2

    import openai
    from transformers import AutoTokenizer
    from eduardo.utils import load_prompt

    teacher_prompt_tmpl = load_prompt("teacher_prompt")
    student_prompt_tmpl = load_prompt("student_prompt")
    tok_27b = AutoTokenizer.from_pretrained(str(judge_model_path), trust_remote_code=False)
    tok_ed = AutoTokenizer.from_pretrained(str(args.eduardo27b_dir), trust_remote_code=True)

    token = secrets.token_urlsafe(32)
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)
    # Ports: [0]=judge_27b, [1]=eduardo_27b, [2..7]=up to 6 student servers
    ports = pick_free_ports([19461, 19462, 19463, 19464, 19465, 19466, 19467, 19468])
    j_port, ed_port, s_ports = ports[0], ports[1], ports[2:8]
    judge_gpus = free_gpus[0:2]
    ed_gpus = free_gpus[2:4]
    perm_student_gpus = free_gpus[4:8]
    temp_student_gpus = free_gpus[2:4]
    managed: list[tuple[str, subprocess.Popen]] = []

    try:
        # Start Judge 27B (TP=2) on GPUs 0-1
        j_proc = _spawn_vllm_server(
            name="judge_27b",
            model_path=judge_model_path,
            served_name="judge-local",
            port=j_port,
            gpus=judge_gpus,
            dtype="bfloat16",
            gpu_mem_util=0.9,
            max_model_len=32768,
            max_num_seqs=256,
            trust_remote_code=False,
            env_base=env_base,
            run_dir=run_dir,
            managed=managed,
        )

        # Start 4 permanent Student servers (GPUs 4-7) + 2 temporary Student servers (GPUs 2-3) for pretest
        all_s_gpus = list(perm_student_gpus) + list(temp_student_gpus)
        temp_student_procs: list[tuple[str, subprocess.Popen]] = []
        perm_student_procs: list[tuple[str, subprocess.Popen]] = []
        for idx, (gpu_id, port) in enumerate(zip(all_s_gpus, s_ports)):
            p = _spawn_vllm_server(
                name=f"student_{idx}",
                model_path=student_model_path,
                served_name="student-local",
                port=port,
                gpus=[gpu_id],
                dtype="bfloat16",
                gpu_mem_util=0.9,
                max_model_len=32768,
                max_num_seqs=256,
                trust_remote_code=False,
                env_base=env_base,
                run_dir=run_dir,
                managed=managed,
            )
            if idx < len(perm_student_gpus):
                perm_student_procs.append((f"student_{idx}", p))
            else:
                temp_student_procs.append((f"student_{idx}", p))

        wait_for_health(f"http://127.0.0.1:{j_port}/health", j_proc, "judge_27b", timeout_s=600)
        for idx, (_, p) in enumerate(perm_student_procs + temp_student_procs):
            wait_for_health(
                f"http://127.0.0.1:{s_ports[idx]}/health", p, f"student_{idx}", timeout_s=420
            )

        pretest_items = build_pretest_items(matched_problems)

        async def _run_pretest_step() -> dict[str, Any]:
            g_cli = openai.AsyncClient(
                api_key=token, base_url=f"http://127.0.0.1:{j_port}/v1", timeout=300.0, max_retries=0
            )
            s_clis = [
                openai.AsyncClient(
                    api_key=token, base_url=f"http://127.0.0.1:{p}/v1", timeout=300.0, max_retries=0
                )
                for p in s_ports
            ]
            grader = HybridGrader(
                client=g_cli,
                model="judge-local",
                max_attempts=3,
                temperature=0.0,
                max_tokens=1024,
                use_vllm_no_thinking=True,
                window=AsyncAdaptiveWindow(max_window=64),
                semaphore=asyncio.Semaphore(64),
            )
            try:
                return await run_bf16_pretest_async(
                    items=pretest_items,
                    pretest_dir=run_dir / "pretest",
                    student_clients=s_clis,
                    student_model="student-local",
                    grader=grader,
                    item_concurrency=48,
                    student_concurrency=384,
                )
            finally:
                await asyncio.gather(*[c.close() for c in [g_cli, *s_clis]], return_exceptions=True)

        pre_res = asyncio.run(_run_pretest_step())
        write_json_atomic(run_dir / "pretest_summary.json", pre_res["comparison"])

        pre_calls = int(pre_res["calls"])
        pre_fail = int(pre_res["failures"])
        if pre_calls >= TECH_FAIL_MIN_CALLS and (pre_fail / float(pre_calls)) > TECH_FAIL_LIMIT:
            raise RuntimeError(f"T049_STOP_PRETEST_TECH_FAIL:{pre_fail}/{pre_calls}")

        # Release the 2 temporary student servers on GPUs 2-3 before launching Eduardo-27B
        terminate_procs(temp_student_procs)
        managed[:] = [item for item in managed if item[0] not in {n for n, _ in temp_student_procs}]
        _wait_gpus_released(ed_gpus, timeout_s=60.0)

        resolved_problems = apply_pretest_weights(matched_problems, pre_res["records"])
        smoke_problems = select_smoke_problems(resolved_problems, num_problems=5, seed=args.seed)
        sw_parity = verify_sw_disabled_matches_c3_messages(
            problems=smoke_problems,
            teacher_prompt_tmpl=teacher_prompt_tmpl,
            student_opening_tmpl="This is the problem I am trying to understand: {problem}",
        )

        # Launch Eduardo-27B (TP=2) on GPUs 2-3
        ed_proc = _spawn_vllm_server(
            name="eduardo_27b",
            model_path=args.eduardo27b_dir,
            served_name="tutor-eduardo_27b",
            port=ed_port,
            gpus=ed_gpus,
            dtype="bfloat16",
            gpu_mem_util=0.85,
            max_model_len=20000,
            max_num_seqs=128,
            trust_remote_code=True,
            env_base=env_base,
            run_dir=run_dir,
            managed=managed,
        )
        wait_for_health(f"http://127.0.0.1:{ed_port}/health", ed_proc, "eduardo_27b", timeout_s=600)

        smoke_dir = run_dir / "smoke"
        smoke_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        perm_s_ports = s_ports[: len(perm_student_gpus)]

        async def _run_smoke_step() -> dict[str, Any]:
            g_cli = openai.AsyncClient(
                api_key=token, base_url=f"http://127.0.0.1:{j_port}/v1", timeout=300.0, max_retries=0
            )
            ed_cli = openai.AsyncClient(
                api_key=token, base_url=f"http://127.0.0.1:{ed_port}/v1", timeout=300.0, max_retries=0
            )
            s_clis = [
                openai.AsyncClient(
                    api_key=token, base_url=f"http://127.0.0.1:{p}/v1", timeout=300.0, max_retries=0
                )
                for p in perm_s_ports
            ]
            try:
                return await run_t049_dialogues_async(
                    problems=smoke_problems,
                    dlgs_per_problem=T049_SMOKE_DIALOGUES_PER_PROBLEM,
                    student_clients=s_clis,
                    student_model="student-local",
                    judge_client=g_cli,
                    judge_model="judge-local",
                    eduardo_client=ed_cli,
                    eduardo_model="tutor-eduardo_27b",
                    tok_27b=tok_27b,
                    tok_ed=tok_ed,
                    teacher_prompt_tmpl=teacher_prompt_tmpl,
                    student_prompt_tmpl=student_prompt_tmpl,
                    ckpt_path=smoke_dir / "checkpoint.jsonl",
                    transcripts_dir=smoke_dir / "transcripts",
                    concurrency=15,
                    enforce_tech_gate=False,
                )
            finally:
                await asyncio.gather(
                    *[c.close() for c in [g_cli, ed_cli, *s_clis]], return_exceptions=True
                )

        smoke_res = asyncio.run(_run_smoke_step())
    finally:
        terminate_procs(managed)
        _cleanup_processes(managed)

    smoke_summary = summarize_t049_results(
        smoke_res["by_cond"], seed=args.seed, draws=args.bootstrap_draws
    )
    tx_stats = collect_transcript_stats(run_dir / "smoke" / "transcripts")

    # Stage 1 acceptance checks
    smoke_failures = int(smoke_res["failures"])
    smoke_calls = int(smoke_res["calls"])
    all_lines_valid = all(
        sum(1 for r in smoke_res["by_cond"][c] if r.get("wnorm_valid")) == len(smoke_problems)
        and sum(1 for r in smoke_res["by_cond"][c] if r.get("author_transfer_valid"))
        == len(smoke_problems)
        for c in T049_CONDITIONS
    )
    total_calls = pre_calls + smoke_calls
    total_failures = pre_fail + smoke_failures
    overall_fail_rate = (total_failures / float(total_calls)) if total_calls > 0 else 0.0

    passed = (
        matched_count >= MIN_MATCHED_PROBLEMS
        and overall_fail_rate <= TECH_FAIL_LIMIT
        and smoke_failures == 0
        and bool(sw_parity["passed"])
        and all_lines_valid
    )
    status = "T049_STAGE1_DONE" if passed else "T049_STAGE1_FAILED_GATE"
    rc = 0 if passed else 2

    final_doc = {
        "status": status,
        "rc": rc,
        "calls": total_calls,
        "failures": total_failures,
        "overall_tech_fail_rate": overall_fail_rate,
        "free_gpus": free_gpus,
        "packages": pkgs,
        "hybrid_grader_sha256": hg_sha,
        "eduardo27b_verified": ed_verify,
        "match_stats": match_stats,
        "pretest_calls": pre_calls,
        "pretest_failures": pre_fail,
        "pretest_comparison": pre_res["comparison"],
        "sw_parity_real": sw_parity,
        "smoke_calls": smoke_calls,
        "smoke_failures": smoke_failures,
        "smoke_all_lines_valid": all_lines_valid,
        "smoke_summary": smoke_summary,
        "transcripts": tx_stats,
    }
    write_json_atomic(run_dir / "stage1_summary.json", final_doc)

    sb_cmp = pre_res["comparison"]["selfbuilt_all"]
    au_cmp = pre_res["comparison"]["author_transfer"]
    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"matched_count: {matched_count}")
    print(f"pretest_items: {len(pre_res['records'])}")
    print(f"pretest_mean_diff_selfbuilt: {sb_cmp['mean_diff']}")
    print(f"pretest_pearson_selfbuilt: {sb_cmp['pearson_r']}")
    print(f"pretest_mean_diff_author: {au_cmp['mean_diff']}")
    print(f"pretest_pearson_author: {au_cmp['pearson_r']}")
    print(f"smoke_dialogues: {sum(len(smoke_res['by_cond'][c]) for c in T049_CONDITIONS)}")
    print(f"smoke_tech_failures: {smoke_failures}")
    print(f"sw_parity_real_ok: {sw_parity['passed']}")
    print(f"smoke_all_lines_valid: {all_lines_valid}")
    print(f"transcript_files: {tx_stats['files']}")
    print(f"transcript_lines: {tx_stats['lines']}")
    print(f"transcript_bytes: {tx_stats['bytes']}")
    return rc


def _run_stage2(args: argparse.Namespace) -> int:
    if args.stage1_dir is None:
        raise ValueError("--stage1-dir is required for --mode stage2")
    stage1_dir = args.stage1_dir.resolve()
    pretest_ckpt = stage1_dir / "pretest" / "pretest_ckpt.jsonl"
    if not pretest_ckpt.is_file():
        raise FileNotFoundError(f"Missing Stage 1 pretest_ckpt.jsonl: {pretest_ckpt}")

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    base = args.base.resolve()
    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    pre = _preflight_and_resolve_models(base, args.eduardo27b_dir)
    free_gpus = pre["free_gpus"]
    pkgs = pre["pkgs"]
    hg_sha = pre["hg_sha"]
    student_model_path = pre["student_model_path"]
    judge_model_path = pre["judge_model_path"]

    match_res = match_selfbuilt_and_author(
        args.t021_bundle,
        args.author_parquet,
        require_exact_totals=True,
    )
    matched_problems = match_res["matched_problems"]
    pretest_records = list(load_pretest_ckpt(pretest_ckpt).values())
    resolved_problems = apply_pretest_weights(matched_problems, pretest_records)

    import openai
    from transformers import AutoTokenizer
    from eduardo.utils import load_prompt

    teacher_prompt_tmpl = load_prompt("teacher_prompt")
    student_prompt_tmpl = load_prompt("student_prompt")
    tok_27b = AutoTokenizer.from_pretrained(str(judge_model_path), trust_remote_code=False)
    tok_ed = AutoTokenizer.from_pretrained(str(args.eduardo27b_dir), trust_remote_code=True)

    token = secrets.token_urlsafe(32)
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)
    ports = pick_free_ports([19561, 19562, 19563, 19564, 19565, 19566])
    j_port, ed_port, s_ports = ports[0], ports[1], ports[2:6]
    judge_gpus = free_gpus[0:2]
    ed_gpus = free_gpus[2:4]
    student_gpus = free_gpus[4:8]
    managed: list[tuple[str, subprocess.Popen]] = []

    try:
        j_proc = _spawn_vllm_server(
            name="judge_27b",
            model_path=judge_model_path,
            served_name="judge-local",
            port=j_port,
            gpus=judge_gpus,
            dtype="bfloat16",
            gpu_mem_util=0.9,
            max_model_len=32768,
            max_num_seqs=256,
            trust_remote_code=False,
            env_base=env_base,
            run_dir=run_dir,
            managed=managed,
        )
        ed_proc = _spawn_vllm_server(
            name="eduardo_27b",
            model_path=args.eduardo27b_dir,
            served_name="tutor-eduardo_27b",
            port=ed_port,
            gpus=ed_gpus,
            dtype="bfloat16",
            gpu_mem_util=0.85,
            max_model_len=20000,
            max_num_seqs=128,
            trust_remote_code=True,
            env_base=env_base,
            run_dir=run_dir,
            managed=managed,
        )
        s_procs: list[tuple[str, subprocess.Popen]] = []
        for idx, (gpu_id, port) in enumerate(zip(student_gpus, s_ports)):
            p = _spawn_vllm_server(
                name=f"student_{idx}",
                model_path=student_model_path,
                served_name="student-local",
                port=port,
                gpus=[gpu_id],
                dtype="bfloat16",
                gpu_mem_util=0.9,
                max_model_len=32768,
                max_num_seqs=256,
                trust_remote_code=False,
                env_base=env_base,
                run_dir=run_dir,
                managed=managed,
            )
            s_procs.append((f"student_{idx}", p))

        wait_for_health(f"http://127.0.0.1:{j_port}/health", j_proc, "judge_27b", timeout_s=600)
        wait_for_health(f"http://127.0.0.1:{ed_port}/health", ed_proc, "eduardo_27b", timeout_s=600)
        for idx, (n, p) in enumerate(s_procs):
            wait_for_health(f"http://127.0.0.1:{s_ports[idx]}/health", p, n, timeout_s=420)

        async def _run_full() -> dict[str, Any]:
            g_cli = openai.AsyncClient(
                api_key=token, base_url=f"http://127.0.0.1:{j_port}/v1", timeout=300.0, max_retries=0
            )
            ed_cli = openai.AsyncClient(
                api_key=token, base_url=f"http://127.0.0.1:{ed_port}/v1", timeout=300.0, max_retries=0
            )
            s_clis = [
                openai.AsyncClient(
                    api_key=token, base_url=f"http://127.0.0.1:{p}/v1", timeout=300.0, max_retries=0
                )
                for p in s_ports
            ]
            try:
                return await run_t049_dialogues_async(
                    problems=resolved_problems,
                    dlgs_per_problem=T049_STAGE2_DIALOGUES_PER_PROBLEM,
                    student_clients=s_clis,
                    student_model="student-local",
                    judge_client=g_cli,
                    judge_model="judge-local",
                    eduardo_client=ed_cli,
                    eduardo_model="tutor-eduardo_27b",
                    tok_27b=tok_27b,
                    tok_ed=tok_ed,
                    teacher_prompt_tmpl=teacher_prompt_tmpl,
                    student_prompt_tmpl=student_prompt_tmpl,
                    ckpt_path=run_dir / "checkpoint.jsonl",
                    transcripts_dir=run_dir / "transcripts",
                    concurrency=args.concurrency,
                    enforce_tech_gate=True,
                )
            finally:
                await asyncio.gather(
                    *[c.close() for c in [g_cli, ed_cli, *s_clis]], return_exceptions=True
                )

        full_res = asyncio.run(_run_full())
    finally:
        terminate_procs(managed)
        _cleanup_processes(managed)

    if full_res["aborted"]:
        write_json_atomic(
            run_dir / "stage2_abort.json",
            {
                "status": "T049_STAGE2_ABORTED_TECH_FAIL",
                "reason": full_res["abort_reason"],
                "calls": full_res["calls"],
                "failures": full_res["failures"],
            },
        )
        print("status: T049_STAGE2_ABORTED_TECH_FAIL")
        print("rc: 2")
        print(f"calls: {full_res['calls']}")
        print(f"failures: {full_res['failures']}")
        return 2

    summary = summarize_t049_results(
        full_res["by_cond"], seed=args.seed, draws=args.bootstrap_draws
    )
    tx_stats = collect_transcript_stats(run_dir / "transcripts")
    p1 = summary["primary_verdicts"]["primary_1_SW_minus_C3"]
    p2 = summary["primary_verdicts"]["primary_2_SW_minus_C7"]

    doc = {
        "status": "T049_STAGE2_DONE",
        "rc": 0,
        "calls": full_res["calls"],
        "failures": full_res["failures"],
        "tech_fail_rate": full_res["tech_fail_rate"],
        "new_done": full_res["new_done"],
        "resumed": full_res["resumed"],
        "free_gpus": free_gpus,
        "packages": pkgs,
        "hybrid_grader_sha256": hg_sha,
        "match_stats": match_res["stats"],
        "pretest_comparison": summarize_pretest_vs_old(pretest_records),
        "summary": summary,
        "transcripts": tx_stats,
    }
    write_json_atomic(run_dir / "stage2_summary.json", doc)

    print("status: T049_STAGE2_DONE")
    print("rc: 0")
    print(f"calls: {full_res['calls']}")
    print(f"failures: {full_res['failures']}")
    print(f"sw_minus_c3_self_all_diff: {p1['self_all_diff']}")
    print(f"sw_minus_c3_self_all_ci_lo: {p1['self_all_ci_lo']}")
    print(f"sw_minus_c3_author_all_diff: {p1['author_all_diff']}")
    print(f"sw_minus_c7_self_all_diff: {p2['self_all_diff']}")
    print(f"sw_minus_c7_self_all_ci_lo: {p2['self_all_ci_lo']}")
    print(f"sw_minus_c7_author_all_diff: {p2['author_all_diff']}")
    print(f"transcript_files: {tx_stats['files']}")
    print(f"transcript_lines: {tx_stats['lines']}")
    print(f"transcript_bytes: {tx_stats['bytes']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="T-049 test-set runner (C3 vs SW vs C7).")
    ap.add_argument(
        "--mode",
        choices=("check-gpus-only", "stage1", "stage2"),
        required=True,
    )
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--stage1-dir", type=Path, default=None)
    ap.add_argument("--t021-bundle", type=Path, default=None)
    ap.add_argument("--author-parquet", type=Path, default=None)
    ap.add_argument("--eduardo27b-dir", type=Path, default=DEFAULT_EDUARDO27B_DIR)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    args = ap.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    if args.t021_bundle is None:
        args.t021_bundle = base / "t021_bundle"
    if args.author_parquet is None:
        args.author_parquet = base / "data" / "author494_eval" / "test.parquet"

    if args.mode == "check-gpus-only":
        free = _check_8_free_gpus()
        ok = len(free) >= 8
        print(f"free_gpus_count: {len(free)}")
        print(f"free_gpus: {free}")
        if not ok:
            print("status: T049_STOP_GPUS_NOT_FREE")
            print("rc: 2")
            return 2
        print("status: T049_GPUS_OK")
        print("rc: 0")
        return 0

    if args.mode == "stage1":
        return _run_stage1(args)
    return _run_stage2(args)


if __name__ == "__main__":
    raise SystemExit(main())
