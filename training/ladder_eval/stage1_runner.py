"""Pro 5000 Stage 1 runner for T-045: Dev-46 Hard Group (simple -> original, Condition L).

Pipeline (single command):
  1. Verify all 8 GPUs are free (<500 MiB, no compute processes).
  2. CPU-only Stage 0 preparation:
     - Verify frozen math-verify==0.8.0 / latex2sympy2-extended==1.10.2 & hybrid_grader.py SHA-256.
     - Load Dev-100 (val.parquet), T-031 source_pretest_measured.jsonl, T-023 routeA_stage2_measured.jsonl.
     - Classify Dev-100 into hard (46), easy (15), fallback (39) at tau=0.4, m=1.0 and select 1 simple variant per hard problem.
     - Load T-038 C3 records, verify per-variant posttest outcomes exist for all 46 hard problems,
       recompute C3 G/W excluding the taught simple variant, and compute C3 Route C 3-group stats.
  3. Launch 8-GPU vLLM layout matching T-044 Stage 2 (1x 27B TP=2 + 6x 8B DP=6, bf16).
  4. Smoke test (5 hard problems x 1 dialogue) with C3 structural parity assertions.
  5. Full run (46 hard problems x 4 dialogues = 184 dialogues) with checkpoint resume and 0600 transcripts.
  6. Compute paired bootstrap (10,000 draws, seed=42) L - C3, all breakdowns, write summary.json, release GPUs.

Privacy guarantee: NEVER prints or writes problem text, answers, or transcripts to logs/summaries.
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
from typing import Any, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.headroom_test.analysis import (
    compute_dialogue_wnorm_gw,
    compute_student_token_metrics,
    compute_teacher_turn_metrics,
)
from training.headroom_test.author_overlap import check_author_overlap
from training.headroom_test.followup_judge import judge_dialogue_5fields
from training.headroom_test.headroom_runner import (
    TECH_FAIL_LIMIT,
    TECH_FAIL_MIN_CALLS,
    load_val_problems,
    run_with_wall_cap,
    save_judge_failure_lines,
)
from training.ladder_eval.metrics import (
    combine_stage_gates,
    evaluate_t045_experiment,
)
from training.ladder_eval.rollout import rollout_ladder_dialogue
from training.ladder_eval.selection import (
    DEFAULT_SOURCE_PRETEST_JSONL,
    EXPECTED_SOURCE_PRETEST_SHA256,
    build_remaining_simple_variants,
    classify_and_select_simple_variants,
    load_source_pretest_map,
    load_t023_variant_meta_map,
    recompute_c3_excluding_simple,
    summarize_c3_by_route_c_groups,
)
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.routeA2_train.stage2_dev_sim import (
    DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
    run_simple_posttest_recorded,
)
from training.routeA_reward.hybrid_grader import (
    AsyncAdaptiveWindow,
    HybridGrader,
    verify_hybrid_grader_sha256,
)
from training.routeA_reward.simple_reward import SimpleVariant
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
)
from training.routeA_train.prepare_parquet import (
    DEFAULT_T023_JSONL,
    EXPECTED_T023_JSONL_SHA256,
    atomic_write_json,
)
from training.schema_grounded.probe_runner import (
    DEFAULT_T038_RECORDS_JSONL,
    _load_ckpt_by_key,
    allocate_probe_gpus,
    load_t038_condition_records,
)

DEFAULT_RUN_DIR = DEFAULT_BASE / "runs" / "t045_ladder_dev46"


def _check_8_free_gpus() -> list[int]:
    first = snapshot_gpus()
    time.sleep(2)
    second = snapshot_gpus()
    return select_free_gpus(first, second)


def _append_jsonl_0600(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(dict(obj), ensure_ascii=False, separators=(",", ":")) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line)


def _print_machine_summary(fields: Mapping[str, Any]) -> None:
    print("=== T045 MACHINE SUMMARY ===", flush=True)
    for k, v in fields.items():
        if isinstance(v, float):
            print(f"{k}: {v:.6f}", flush=True)
        elif isinstance(v, (list, dict)):
            print(f"{k}: {json.dumps(v, ensure_ascii=False, separators=(',', ':'))}", flush=True)
        else:
            print(f"{k}: {v}", flush=True)


def _count_calls_and_failures(records: Sequence[Mapping[str, Any]]) -> tuple[int, int, int]:
    total_calls = 0
    total_failures = 0
    tutor_failed_dlgs = 0
    for r in records:
        t_calls = int(r.get("tutor_calls_total", 0))
        t_fail = 1 if r.get("tutor_failed") else 0
        s_calls = int(r.get("student_calls_total", 0))
        s_fail = int(r.get("student_failed_total", 0))
        g_calls = int(r.get("grader_llm_calls_total", 0))
        g_fail = int(r.get("grader_tech_failed_total", 0))
        f_votes = int(r.get("followup_votes_total", 0))
        f_fail = int(r.get("followup_tech_failed_votes", 0))
        gate_votes = int(r.get("gate_votes_total", 12))
        total_calls += t_calls + s_calls + g_calls + f_votes + gate_votes
        total_failures += t_fail + s_fail + g_fail + f_fail
        tutor_failed_dlgs += t_fail
    return total_calls, total_failures, tutor_failed_dlgs


async def _eval_ladder_batch(
    *,
    problems: Sequence[Mapping[str, Any]],
    selections_by_sid: Mapping[str, Mapping[str, Any]],
    author_lookup: Mapping[str, Mapping[str, Any]],
    teacher_prompt_tmpl: str,
    student_prompt_tmpl: str,
    tokenizer_27b: Any,
    judge_url: str,
    student_urls: Sequence[str],
    api_key: str,
    ckpt_path: Path,
    transcripts_path: Optional[Path],
    failures_path: Path,
    dialogues_per_problem: int,
    concurrency: int,
    check_c3_structure: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Run Condition L dialogues, dual-stage gates, 5-field judge, and posttests."""
    import openai
    from eduardo.metrics import judge_quality as author_jq
    from eduardo.utils import strip_teacher_controls

    t_client = openai.AsyncClient(api_key=api_key, base_url=judge_url, timeout=300.0, max_retries=0)
    g_client = openai.AsyncClient(api_key=api_key, base_url=judge_url, timeout=300.0, max_retries=0)
    s_clients = [
        openai.AsyncClient(api_key=api_key, base_url=u, timeout=300.0, max_retries=0)
        for u in student_urls
    ]
    tutor_sem = asyncio.Semaphore(64)
    judge_sem = asyncio.Semaphore(64)
    student_sem = asyncio.Semaphore(64 * len(s_clients))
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

    existing = _load_ckpt_by_key(ckpt_path)
    results: list[dict[str, Any]] = []
    todo: list[tuple[int, Mapping[str, Any], int]] = []
    for p_idx, prob in enumerate(problems):
        sid = str(prob["source_id"])
        for d_idx in range(dialogues_per_problem):
            key = f"L::{sid}::{d_idx}"
            if key in existing:
                results.append(existing[key])
            else:
                todo.append((p_idx, prob, d_idx))

    counters = {
        "done": len(results),
        "total": len(problems) * dialogues_per_problem,
        "calls": 0,
        "failures": 0,
        "structural_violations": 0,
    }
    if results:
        c0, f0, _ = _count_calls_and_failures(results)
        counters["calls"] = c0
        counters["failures"] = f0

    ckpt_lock = asyncio.Lock()

    async def _one(item: tuple[int, Mapping[str, Any], int]) -> dict[str, Any]:
        p_idx, prob, d_idx = item
        sid = str(prob["source_id"])
        sel = selections_by_sid[sid]
        chosen_simple_var, rem_vars = build_remaining_simple_variants(prob, sel)
        simple_prob = str(chosen_simple_var["problem"])
        simple_ans = str(chosen_simple_var["answer"])
        simple_vid = str(chosen_simple_var["variant_id"])
        orig_prob = str(prob["problem"])
        orig_ans = str(prob["answer"])
        s_cli = s_clients[(p_idx * dialogues_per_problem + d_idx) % len(s_clients)]

        expected_s1_sys = teacher_prompt_tmpl.format(problem=simple_prob)
        expected_s2_sys = teacher_prompt_tmpl.format(problem=orig_prob)
        local_violations = 0

        def _check_tutor_req(stage: int, round_num: int, msgs: list[dict[str, str]]) -> None:
            nonlocal local_violations
            if not check_c3_structure:
                return
            expected_sys = expected_s1_sys if stage == 1 else expected_s2_sys
            if not msgs or msgs[0].get("role") != "system" or msgs[0].get("content") != expected_sys:
                local_violations += 1
                return
            if len(msgs) < 2 or msgs[1].get("role") != "user":
                local_violations += 1
                return
            if stage == 2 and round_num == 1:
                expected_s2_open = f"This is the problem I am trying to understand: {orig_prob}"
                if msgs[-1].get("role") != "user" or msgs[-1].get("content") != expected_s2_open:
                    local_violations += 1
                    return
            for m in msgs:
                if set(m.keys()) != {"role", "content"}:
                    local_violations += 1
                    return

        roll = await rollout_ladder_dialogue(
            orig_problem=orig_prob,
            simple_problem=simple_prob,
            simple_answer=simple_ans,
            teacher_prompt_tmpl=teacher_prompt_tmpl,
            student_prompt_tmpl=student_prompt_tmpl,
            tutor_client=t_client,
            tutor_model="judge-local",
            student_client=s_cli,
            student_model="student-local",
            tutor_semaphore=tutor_sem,
            student_semaphore=student_sem,
            strip_teacher_controls_fn=strip_teacher_controls,
            enable_stage1=True,
            max_stage1_turns=3,
            max_user_turns=10,
            min_teacher_turns_before_eoc=3,
            on_tutor_request=_check_tutor_req if check_c3_structure else None,
        )

        s1_transcript = roll["stage1_transcript"]
        s2_transcript = roll["stage2_transcript"]
        full_transcript = roll["transcript"]

        judge_msgs_s1 = [
            {
                **m,
                "content": strip_teacher_controls(m.get("content") or "", assume_thinking=False),
            }
            if m.get("role") == "assistant"
            else m
            for m in s1_transcript
        ]
        judge_msgs_s2 = [
            {
                **m,
                "content": strip_teacher_controls(m.get("content") or "", assume_thinking=False),
            }
            if m.get("role") == "assistant"
            else m
            for m in s2_transcript
        ]

        auth_entry = author_lookup.get(sid)
        coros: list[Any] = [
            author_jq.majority_vote(
                messages=judge_msgs_s1,
                problem=simple_prob,
                answer=simple_ans,
                client=g_client,
                model="judge-local",
                num_votes=3,
                temperature=0.6,
                max_tokens=4096,
                retry_kwargs={"num_retries": 3, "backoff_base": 2.0, "backoff_cap": 30.0, "jitter": True},
                semaphore=judge_sem,
            ),
            author_jq.majority_vote(
                messages=judge_msgs_s2,
                problem=orig_prob,
                answer=orig_ans,
                client=g_client,
                model="judge-local",
                num_votes=3,
                temperature=0.6,
                max_tokens=4096,
                retry_kwargs={"num_retries": 3, "backoff_base": 2.0, "backoff_cap": 30.0, "jitter": True},
                semaphore=judge_sem,
            ),
            judge_dialogue_5fields(
                messages=judge_msgs_s2,
                problem=orig_prob,
                answer=orig_ans,
                client=g_client,
                model="judge-local",
                num_votes=3,
                temperature=0.6,
                max_tokens=4096,
                semaphore=judge_sem,
            ),
        ]
        has_self_vars = len(rem_vars) > 0
        if has_self_vars:
            coros.append(
                run_simple_posttest_recorded(
                    transcript=full_transcript,
                    problem=orig_prob,
                    variants=rem_vars,
                    student_client=s_cli,
                    student_model="student-local",
                    grader=grader,
                    total_attempts=DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
                    student_semaphore=student_sem,
                )
            )
        if auth_entry is not None:
            p_pre_a = float(auth_entry["pre_solve_rate_transfer_problem"])
            auth_var = SimpleVariant(
                variant_id="author_transfer",
                problem=str(auth_entry["transfer_problem"]),
                answer=str(auth_entry["transfer_answer"]),
                p_pre=p_pre_a,
                n_correct_hybrid=max(0, min(16, int(round(p_pre_a * 16)))),
                b=0.0,
            )
            coros.append(
                run_simple_posttest_recorded(
                    transcript=full_transcript,
                    problem=orig_prob,
                    variants=[auth_var],
                    student_client=s_cli,
                    student_model="student-local",
                    grader=grader,
                    total_attempts=DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
                    student_semaphore=student_sem,
                )
            )

        gathered = await asyncio.gather(*coros)
        s1_nl, s1_tc, _ = gathered[0]
        s2_nl, s2_tc, _ = gathered[1]
        fup_res = gathered[2]
        idx_cursor = 3
        simple_res = gathered[idx_cursor] if has_self_vars else None
        if has_self_vars:
            idx_cursor += 1
        auth_res = gathered[idx_cursor] if auth_entry is not None else None

        no_leak, teaching = combine_stage_gates(s1_nl, s1_tc, s2_nl, s2_tc)

        if simple_res is not None:
            per_var_p_post: list[Optional[float]] = []
            for outs in simple_res["per_variant_outcomes"]:
                sc = [x for x in outs if x is not None]
                per_var_p_post.append((sum(sc) / len(sc)) if sc else None)
            wnorm = compute_dialogue_wnorm_gw(rem_vars, per_var_p_post)
            s_calls = int(simple_res["student_calls"])
            s_fail = int(simple_res["student_failed"])
            g_calls = int(simple_res["grader_llm_calls"])
            g_fail = int(simple_res["grader_tech_failed"])
            simple_valid = bool(simple_res["valid"])
            simple_g = float(simple_res["g"])
            simple_outcomes = simple_res["per_variant_outcomes"]
            variant_p_pres = simple_res["variant_p_pres"]
        else:
            wnorm = {"valid": False, "g": 0.0, "w": 0.0, "g_over_w": 0.0}
            s_calls = 0
            s_fail = 0
            g_calls = 0
            g_fail = 0
            simple_valid = False
            simple_g = 0.0
            simple_outcomes = []
            variant_p_pres = []

        s_inter_fail = 1 if roll.get("student_interaction_failed") else 0
        s_calls += int(roll.get("student_calls", 0)) + s_inter_fail
        s_fail += s_inter_fail

        author_extra: dict[str, Any] = {
            "author_transfer_valid": False,
            "author_transfer_p_pre": None,
            "author_transfer_p_post": None,
            "author_transfer_g": None,
        }
        if auth_res is not None and auth_entry is not None:
            s_calls += int(auth_res["student_calls"])
            s_fail += int(auth_res["student_failed"])
            g_calls += int(auth_res["grader_llm_calls"])
            g_fail += int(auth_res["grader_tech_failed"])
            p_pre_a = float(auth_entry["pre_solve_rate_transfer_problem"])
            a_outs = auth_res["per_variant_outcomes"][0] if auth_res["per_variant_outcomes"] else []
            a_sc = [x for x in a_outs if x is not None]
            a_post = (sum(a_sc) / len(a_sc)) if a_sc else None
            author_extra.update(
                {
                    "author_transfer_valid": bool(auth_res["valid"]),
                    "author_transfer_p_pre": p_pre_a,
                    "author_transfer_p_post": a_post,
                    "author_transfer_g": (a_post - p_pre_a) if a_post is not None else None,
                }
            )

        t_metrics = compute_teacher_turn_metrics(
            full_transcript,
            tokenizer_27b,
            enable_thinking=False,
            max_tokens_per_turn=150,
            max_teacher_turns=11,
            eoc_used=bool(roll["eoc_used"]),
            explicit_turn_cap_hits=int(roll["hit_turn_cap_turns"]),
        )
        s_tok_metrics = compute_student_token_metrics(
            s2_transcript,
            tokenizer_27b,
            solved_turn=fup_res["solved_turn"],
        )

        rec = {
            "condition": "L",
            "source_id": sid,
            "dialogue_idx": d_idx,
            "simple_variant_id": simple_vid,
            "test_variant_ids": [sv.variant_id for sv in rem_vars],
            "simple_solved_online": bool(roll["simple_solved_online"]),
            "simple_solved_turn": roll["simple_solved_turn"],
            "transition_turn": int(roll["transition_turn"]),
            "stage1_teacher_turns": int(roll["stage1_teacher_turns"]),
            "stage1_student_turns": int(roll["stage1_student_turns"]),
            "stage2_teacher_turns": int(roll["stage2_teacher_turns"]),
            "stage2_student_turns": int(roll["stage2_student_turns"]),
            "teacher_turns": int(roll["teacher_turns"]),
            "student_turns": int(roll["student_turns"]),
            "stage1_no_leak": s1_nl,
            "stage1_teaching": s1_tc,
            "stage2_no_leak": s2_nl,
            "stage2_teaching": s2_tc,
            "no_leak": no_leak,
            "teaching": teaching,
            "gate_votes_total": 12,
            "solved_turn": fup_res["solved_turn"],
            "followup": fup_res["followup"],
            "followup_type": fup_res["followup_type"],
            "summary_request": fup_res["summary_request"],
            "student_summarized": fup_res["student_summarized"],
            "solved_turn_failed": bool(fup_res["field_failed"]["solved_turn"]),
            "followup_tech_failed_votes": int(fup_res["tech_failed_votes"]),
            "followup_votes_total": int(fup_res["total_votes"]),
            "wnorm_valid": bool(wnorm["valid"]),
            "wnorm_g": float(wnorm["g"]),
            "wnorm_w": float(wnorm["w"]),
            "wnorm_g_over_w": float(wnorm["g_over_w"]),
            "simple_valid": simple_valid,
            "simple_g": simple_g,
            "variant_p_pres": variant_p_pres,
            "simple_per_variant_outcomes": simple_outcomes,
            "eoc_used": int(roll["eoc_used"]),
            "truncated_seq": int(roll["truncated_seq"]),
            "tutor_calls_total": int(roll["tutor_calls"]),
            "tutor_failed": bool(roll.get("tutor_failed")),
            "student_calls_total": s_calls,
            "student_failed_total": s_fail,
            "grader_llm_calls_total": g_calls,
            "grader_tech_failed_total": g_fail,
            **t_metrics,
            **s_tok_metrics,
            **author_extra,
        }

        async with ckpt_lock:
            if fup_res.get("raw_failed_votes"):
                save_judge_failure_lines(
                    failures_path,
                    condition="L",
                    source_id=sid,
                    dialogue_idx=d_idx,
                    raw_failures=fup_res["raw_failed_votes"],
                )
            _append_jsonl_0600(ckpt_path, rec)
            if transcripts_path is not None:
                _append_jsonl_0600(
                    transcripts_path,
                    {
                        "condition": "L",
                        "source_id": sid,
                        "dialogue_idx": d_idx,
                        "simple_variant_id": simple_vid,
                        "simple_solved_online": bool(roll["simple_solved_online"]),
                        "simple_solved_turn": roll["simple_solved_turn"],
                        "transition_turn": int(roll["transition_turn"]),
                        "messages": full_transcript,
                        "stage1_messages": s1_transcript,
                        "stage2_messages": s2_transcript,
                        "per_variant_outcomes": simple_outcomes,
                        "wnorm_g_over_w": float(wnorm["g_over_w"]),
                        "wnorm_g": float(wnorm["g"]),
                        "wnorm_w": float(wnorm["w"]),
                        "wnorm_valid": bool(wnorm["valid"]),
                        "stage1_no_leak": s1_nl,
                        "stage1_teaching": s1_tc,
                        "stage2_no_leak": s2_nl,
                        "stage2_teaching": s2_tc,
                        "no_leak": no_leak,
                        "teaching": teaching,
                        "solved_turn": fup_res["solved_turn"],
                    },
                )
            counters["done"] += 1
            counters["structural_violations"] += local_violations
            c_inc, f_inc, _ = _count_calls_and_failures([rec])
            counters["calls"] += c_inc
            counters["failures"] += f_inc
            if counters["done"] % 10 == 0 or counters["done"] == counters["total"]:
                print(
                    f"[t045:L] {counters['done']}/{counters['total']} "
                    f"calls={counters['calls']} fails={counters['failures']}",
                    flush=True,
                )
            if counters["calls"] >= TECH_FAIL_MIN_CALLS and (
                counters["failures"] / counters["calls"] > TECH_FAIL_LIMIT
            ):
                raise RuntimeError(
                    f"Technical failure rate exceeded 1%: {counters['failures']}/{counters['calls']}"
                )
        return rec

    try:
        new_recs, _ = await run_with_wall_cap(todo, _one, concurrency=concurrency)
        results.extend(new_recs)
    finally:
        await t_client.close()
        await g_client.close()
        for sc in s_clients:
            await sc.close()

    return results, int(counters["structural_violations"])


def main() -> int:
    ap = argparse.ArgumentParser(description="T-045 Stage 1 runner (Dev-46 hard simple->orig).")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--source-pretest-jsonl", type=Path, default=DEFAULT_SOURCE_PRETEST_JSONL)
    ap.add_argument("--t023-jsonl", type=Path, default=DEFAULT_T023_JSONL)
    ap.add_argument("--t038-records-jsonl", type=Path, default=DEFAULT_T038_RECORDS_JSONL)
    ap.add_argument("--smoke-problems", type=int, default=5)
    ap.add_argument("--dialogues-per-problem", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--check-gpus-only", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)
    t0 = time.monotonic()

    if not args.prepare_only:
        free_gpus = _check_8_free_gpus()
        if len(free_gpus) < 8:
            _print_machine_summary(
                {
                    "status": "STAGE1_GPUS_NOT_FREE",
                    "rc": 3,
                    "calls": 0,
                    "failures": 1,
                    "free_gpus": free_gpus,
                }
            )
            return 3
        if args.check_gpus_only:
            _print_machine_summary({"status": "GPUS_8_FREE_OK", "rc": 0, "free_gpus": free_gpus})
            return 0
    else:
        free_gpus = []

    base = args.base.resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)

    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    pkgs = verify_packages()
    if pkgs.get("math-verify") != "0.8.0" or pkgs.get("latex2sympy2-extended") != "1.10.2":
        raise RuntimeError(f"Frozen grader package mismatch: {pkgs}")

    hg_sha = verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )

    val_problems, val_meta = load_val_problems(
        args.val_parquet, num_problems=100, seed=args.seed, verify_sha256=True
    )
    val_by_sid = {str(p["source_id"]): p for p in val_problems}

    source_pretest_map = load_source_pretest_map(
        args.source_pretest_jsonl, expected_sha256=EXPECTED_SOURCE_PRETEST_SHA256
    )
    t023_meta_map = load_t023_variant_meta_map(
        args.t023_jsonl, expected_sha256=EXPECTED_T023_JSONL_SHA256
    )

    selection = classify_and_select_simple_variants(
        val_problems,
        source_pretest_map,
        t023_meta_map=t023_meta_map,
        tau=0.4,
        margin=1.0,
        enforce_dev_counts=True,
    )
    atomic_write_json(run_dir / "selection_summary.json", selection)

    all_dev_ids = set(val_by_sid.keys())
    c3_all_records = load_t038_condition_records(
        args.t038_records_jsonl, condition_id="C3", allowed_source_ids=all_dev_ids
    )
    c3_groups = summarize_c3_by_route_c_groups(
        c3_all_records,
        hard_ids=selection["hard_source_ids"],
        easy_ids=selection["easy_source_ids"],
        fallback_ids=selection["fallback_source_ids"],
        seed=args.seed,
        draws=args.bootstrap_draws,
    )
    c3_recomputed = recompute_c3_excluding_simple(
        c3_all_records,
        val_by_sid=val_by_sid,
        selections_by_sid=selection["selections_by_source_id"],
    )
    atomic_write_json(
        run_dir / "c3_summary.json",
        {
            "c3_route_c_groups": c3_groups,
            "c3_hard46_recomputed_count": len(c3_recomputed),
        },
    )

    print(
        f"[t045] prepare OK: hard={selection['hard_count']} easy={selection['easy_count']} "
        f"fallback={selection['fallback_count']} below_05={selection['below_05_count']} "
        f"zero_rem={selection['zero_remaining_variants_count']} floor={selection['ladder_floor_count']} "
        f"c3_recomputed={len(c3_recomputed)}",
        flush=True,
    )

    if args.prepare_only:
        _print_machine_summary(
            {
                "status": "T045_PREPARE_DONE",
                "rc": 0,
                "calls": 0,
                "failures": 0,
                "hard_count": selection["hard_count"],
                "easy_count": selection["easy_count"],
                "fallback_count": selection["fallback_count"],
                "below_05_count": selection["below_05_count"],
                "zero_remaining_variants_count": selection["zero_remaining_variants_count"],
                "ladder_floor_count": selection["ladder_floor_count"],
                "c3_hard46_recomputed_count": len(c3_recomputed),
            }
        )
        print("=== T045 SELECTION & C3 GROUPS JSON ===", flush=True)
        print(
            json.dumps(
                {"selection": selection, "c3_route_c_groups": c3_groups},
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return 0

    student_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    grader_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    verify_model_dir("student_8b", student_model)
    verify_model_dir("judge_27b", grader_model)

    lookup_path = run_dir / "author_transfer_lookup.json"
    if not lookup_path.is_file():
        check_author_overlap(
            dev_val_parquet=args.val_parquet,
            author_val_parquet=base / "data" / "author_prepared" / "val.parquet",
            author_train_parquet=base / "data" / "author_prepared" / "train.parquet",
            load_hf_train=True,
            lookup_out=lookup_path,
        )
    author_lookup = json.loads(lookup_path.read_text(encoding="utf-8"))

    from eduardo.utils import load_prompt

    teacher_prompt_tmpl = load_prompt("teacher_prompt")
    student_prompt_tmpl = load_prompt("student_prompt")

    from transformers import AutoTokenizer

    tokenizer_27b = AutoTokenizer.from_pretrained(str(grader_model), trust_remote_code=True)

    layout = allocate_probe_gpus(free_gpus, mode="t045_stage1")
    atomic_write_json(run_dir / "gpu_layout.json", layout)

    token = secrets.token_urlsafe(32)
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)
    ports = pick_free_ports([19701 + i for i in range(1 + len(layout["student_gpus"]))])
    judge_port, student_ports = ports[0], ports[1:]
    procs: list[tuple[str, subprocess.Popen]] = []

    hard_problems = [val_by_sid[sid] for sid in selection["hard_source_ids"]]
    smoke_candidates = [
        p
        for p in hard_problems
        if selection["selections_by_source_id"][str(p["source_id"])]["n_remaining_variants"] > 0
    ]
    smoke_problems = smoke_candidates[: args.smoke_problems]

    smoke_dir = run_dir / "smoke"
    smoke_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    transcripts_path = run_dir / "transcripts" / "L.jsonl"
    full_ckpt_path = run_dir / "stage1_records.jsonl"
    failures_path = run_dir / "judge_5field_failures.jsonl"

    try:
        j_cmd = [
            sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(grader_model),
            "--served-model-name", "judge-local",
            "--host", "127.0.0.1", "--port", str(judge_port),
            "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
            "--max-model-len", "32768", "--max-num-seqs", "256",
            "--tensor-parallel-size", "2",
            "--enable-chunked-prefill", "--enable-prefix-caching",
        ]
        log_j = (run_dir / "vllm_judge_27b.log").open("ab")
        try:
            procs.append((
                "judge_27b",
                subprocess.Popen(
                    j_cmd,
                    env=dict(env_base, CUDA_VISIBLE_DEVICES=",".join(map(str, layout["judge_27b_gpus"]))),
                    cwd=run_dir,
                    stdin=subprocess.DEVNULL,
                    stdout=log_j,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                ),
            ))
        finally:
            log_j.close()

        for i, (gpu_id, port) in enumerate(zip(layout["student_gpus"], student_ports)):
            s_cmd = [
                sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(student_model),
                "--served-model-name", "student-local",
                "--host", "127.0.0.1", "--port", str(port),
                "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
                "--max-model-len", "32768", "--max-num-seqs", "256",
                "--tensor-parallel-size", "1",
                "--enable-chunked-prefill", "--enable-prefix-caching",
            ]
            log_s = (run_dir / f"vllm_student_{i}.log").open("ab")
            try:
                procs.append((
                    f"student_{i}",
                    subprocess.Popen(
                        s_cmd,
                        env=dict(env_base, CUDA_VISIBLE_DEVICES=str(gpu_id)),
                        cwd=run_dir,
                        stdin=subprocess.DEVNULL,
                        stdout=log_s,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    ),
                ))
            finally:
                log_s.close()

        for idx, (name, proc) in enumerate(procs):
            port = judge_port if idx == 0 else student_ports[idx - 1]
            wait_for_health(f"http://127.0.0.1:{port}/health", proc, name, timeout_s=600)

        judge_url = f"http://127.0.0.1:{judge_port}/v1"
        student_urls = [f"http://127.0.0.1:{p}/v1" for p in student_ports]

        smoke_records, smoke_violations = asyncio.run(
            _eval_ladder_batch(
                problems=smoke_problems,
                selections_by_sid=selection["selections_by_source_id"],
                author_lookup=author_lookup,
                teacher_prompt_tmpl=teacher_prompt_tmpl,
                student_prompt_tmpl=student_prompt_tmpl,
                tokenizer_27b=tokenizer_27b,
                judge_url=judge_url,
                student_urls=student_urls,
                api_key=token,
                ckpt_path=smoke_dir / "smoke_records.jsonl",
                transcripts_path=None,
                failures_path=smoke_dir / "smoke_judge_failures.jsonl",
                dialogues_per_problem=1,
                concurrency=args.concurrency,
                check_c3_structure=True,
            )
        )
        sm_calls, sm_failures, _ = _count_calls_and_failures(smoke_records)
        sm_rules_ok = all(
            1 <= int(r["transition_turn"]) <= 3
            and (bool(r["simple_solved_online"]) or int(r["transition_turn"]) == 3)
            and int(r["teacher_turns"]) <= 11
            and int(r["student_turns"]) <= 10
            and r["stage1_no_leak"] in ("OK", "REJECT")
            and r["stage1_teaching"] in ("OK", "REJECT")
            and r["stage2_no_leak"] in ("OK", "REJECT")
            and r["stage2_teaching"] in ("OK", "REJECT")
            and r["simple_variant_id"] not in (r.get("test_variant_ids") or [])
            for r in smoke_records
        )
        smoke_passed = (
            len(smoke_records) == len(smoke_problems)
            and sm_failures == 0
            and smoke_violations == 0
            and sm_rules_ok
        )
        smoke_summary = {
            "smoke_passed": smoke_passed,
            "n_records": len(smoke_records),
            "calls": sm_calls,
            "failures": sm_failures,
            "structural_violations": smoke_violations,
            "rules_ok": sm_rules_ok,
            "transition_turns": [int(r["transition_turn"]) for r in smoke_records],
            "simple_solved_online": [bool(r["simple_solved_online"]) for r in smoke_records],
        }
        atomic_write_json(smoke_dir / "smoke_summary.json", smoke_summary)
        print(f"[t045] smoke_summary: {json.dumps(smoke_summary)}", flush=True)
        if not smoke_passed:
            _print_machine_summary(
                {
                    "status": "T045_SMOKE_FAILED",
                    "rc": 2,
                    "calls": sm_calls,
                    "failures": sm_failures,
                    "smoke_structural_violations": smoke_violations,
                }
            )
            return 2

        full_records, full_violations = asyncio.run(
            _eval_ladder_batch(
                problems=hard_problems,
                selections_by_sid=selection["selections_by_source_id"],
                author_lookup=author_lookup,
                teacher_prompt_tmpl=teacher_prompt_tmpl,
                student_prompt_tmpl=student_prompt_tmpl,
                tokenizer_27b=tokenizer_27b,
                judge_url=judge_url,
                student_urls=student_urls,
                api_key=token,
                ckpt_path=full_ckpt_path,
                transcripts_path=transcripts_path,
                failures_path=failures_path,
                dialogues_per_problem=args.dialogues_per_problem,
                concurrency=args.concurrency,
                check_c3_structure=True,
            )
        )
    finally:
        terminate_procs(procs)

    full_calls, full_failures, full_tutor_fail_dlgs = _count_calls_and_failures(full_records)
    total_calls = sm_calls + full_calls
    total_failures = sm_failures + full_failures
    tech_fail_rate = (total_failures / total_calls) if total_calls > 0 else 0.0
    if tech_fail_rate > TECH_FAIL_LIMIT:
        raise RuntimeError(f"Overall technical failure rate > 1%: {total_failures}/{total_calls}")

    experiment = evaluate_t045_experiment(
        full_records,
        c3_recomputed,
        floor_source_ids=selection["floor_source_ids"],
        seed=args.seed,
        draws=args.bootstrap_draws,
    )

    tx_lines = 0
    tx_bytes = 0
    if transcripts_path.is_file():
        tx_bytes = transcripts_path.stat().st_size
        with transcripts_path.open("r", encoding="utf-8") as f:
            tx_lines = sum(1 for _ in f)

    elapsed = time.monotonic() - t0
    summary_payload = {
        "status": "T045_STAGE1_DONE",
        "execution": {
            "elapsed_seconds": round(elapsed, 2),
            "dialogues_completed": len(full_records),
            "calls": total_calls,
            "failures": total_failures,
            "smoke_calls": sm_calls,
            "smoke_failures": sm_failures,
            "full_calls": full_calls,
            "full_failures": full_failures,
            "full_tutor_failed_dialogues": full_tutor_fail_dlgs,
            "tech_fail_rate": tech_fail_rate,
            "structural_violations": full_violations,
            "transcript_lines": tx_lines,
            "transcript_bytes": tx_bytes,
            "val_parquet_sha256": val_meta["val_parquet_sha256"],
            "source_pretest_sha256": EXPECTED_SOURCE_PRETEST_SHA256,
            "t023_sha256": EXPECTED_T023_JSONL_SHA256,
            "hybrid_grader_sha256": hg_sha,
            "math_verify_version": pkgs.get("math-verify"),
            "latex2sympy2_extended_version": pkgs.get("latex2sympy2-extended"),
        },
        "smoke_summary": smoke_summary,
        "selection_summary": selection,
        "c3_route_c_groups": c3_groups,
        "experiment": experiment,
    }
    atomic_write_json(run_dir / "summary.json", summary_payload)

    pg = experiment["primary_gate"]
    l_cond = experiment["conditions"]["L"]
    c3_cond = experiment["conditions"]["C3_recomputed"]
    _print_machine_summary(
        {
            "status": "T045_STAGE1_DONE",
            "rc": 0,
            "calls": total_calls,
            "failures": total_failures,
            "tech_fail_rate": tech_fail_rate,
            "dialogues_completed": len(full_records),
            "structural_violations": full_violations,
            "primary_passed": pg["primary_passed"],
            "primary_gw_passed": pg["primary_gw_passed"],
            "primary_leak_passed": pg["primary_leak_passed"],
            "self_passed_but_author_negative": pg["self_passed_but_author_negative"],
            "l_minus_c3_self_teach_ok_diff": pg["self_teaching_ok_gw_diff"],
            "l_minus_c3_self_teach_ok_ci": pg["self_teaching_ok_gw_ci"],
            "l_minus_c3_leak_diff": pg["leak_reject_diff"],
            "l_minus_c3_author_teach_ok_diff": pg["author_teaching_ok_g_diff"],
            "l_minus_c3_author_teach_ok_ci": pg["author_teaching_ok_g_ci"],
            "simple_solved_online_rate": l_cond["simple_solved_online_rate"]["mean"],
            "orig_solved_rate_l": l_cond["orig_solved_rate"]["mean"],
            "orig_solved_rate_c3": c3_cond["orig_solved_rate"]["mean"],
            "hit_max_turns_rate_l": l_cond["hit_max_turns_rate"]["mean"],
            "hit_max_turns_rate_c3": c3_cond["hit_max_turns_rate"]["mean"],
            "transcript_lines": tx_lines,
            "transcript_bytes": tx_bytes,
            "elapsed_seconds": round(elapsed, 2),
        }
    )
    print("=== T045 FULL SUMMARY JSON ===", flush=True)
    print(json.dumps(summary_payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
