"""Pro 5000 Stage 2 runner for T-044: Dev-100 evaluation of C3 + Doctor-R1 retrieval (Condition R).

Flow (per T-044 card & Inbox #3):
  0. Check all 8 GPUs are idle (used_mib < 500, no compute processes; GPU 6 ignores util).
     If < 8 GPUs free, exit immediately with rc=3 (STAGE2_GPUS_NOT_FREE).
  1. CPU-only library pruning: read T-041 matched_ids_private.json, remove any matched
     problems from Stage 1's library, write a NEW pruned library copy under run_dir,
     and assert zero excluded IDs remain. Original Stage 1 library is untouched.
  2. Verify math-verify==0.8.0, latex2sympy2-extended==1.10.2, hybrid_grader sha256,
     models, val.parquet (100 dev), T-038 baselines (C3, C7), and author_transfer_lookup.
  3. Launch 1 x Qwen3.6-27B TP=2 + 6 x Llama-3.1-8B DP=1 (student_0 gpu_mem=0.85 so
     retrieval models share student_gpus[0] safely without extra GPUs).
  4. Load query embedding encoder matching pruned library's index_meta.json (BAAI/bge-m3)
     AND load + warm up BAAI/bge-reranker-base (stop immediately with rc=2 on load error;
     never skip reranking).
  5. Smoke: 5 dev problems x 1 dialogue -> 0 tech failures, 0 student leaks, retrieval
     telemetry on every turn.
  6. Full: 100 dev problems x 4 dialogues = 400 dialogues, self-built + author post-tests,
     2 gates, 5-field judge, transcripts persisted with 0600.
  7. Compute paired bootstrap (10,000 draws, seed=42) R - C3 and R - C7, all descriptive
     metrics, release all 8 GPUs, and print machine summary.

Privacy guarantee: NEVER prints or writes problem text, answers, transcripts, or entries.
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
import threading
import time
from typing import Any, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.exp_retrieval.experience_repo import (
    ALPHA_REWARD,
    COARSE_TOP_N,
    DEFAULT_BETA_STD,
    DEFAULT_RERANK_MODEL,
    DEFAULT_TAU_NOVELTY,
    RERANK_TOP_K,
    HFEmbeddingEncoder,
    HFReranker,
    load_experience_library,
    retrieve_from_arrays,
)
from training.exp_retrieval.prune_library import (
    DEFAULT_T041_MATCHED_IDS,
    assert_no_excluded_ids_in_library,
    assert_query_embed_matches_library,
    prune_experience_library,
)
from training.exp_retrieval.rollout import rollout_c3_with_retrieval
from training.exp_retrieval.stage1_runner import (
    DEFAULT_STAGE1_RUN_DIR,
    _append_ckpt_0600,
    _check_8_free_gpus,
    _count_calls_and_failures,
    _print_machine_summary,
)
from training.headroom_test.analysis import (
    _author_gw_all,
    _author_gw_teaching_ok,
    _both_reject,
    _gw_all,
    _gw_teaching_ok,
    _hit_max_turns,
    _leak_reject,
    _teach_reject,
    _turns,
    _vis_tok_per_turn,
    cluster_bootstrap_metric,
    cluster_bootstrap_paired_diff,
    compute_dialogue_wnorm_gw,
    compute_student_token_metrics,
    compute_teacher_turn_metrics,
)
from training.headroom_test.author_overlap import check_author_overlap
from training.headroom_test.headroom_runner import (
    TECH_FAIL_LIMIT,
    TECH_FAIL_MIN_CALLS,
    collect_transcript_stats,
    evaluate_dialogue_posttests_and_judges,
    load_val_problems,
    run_with_wall_cap,
    save_judge_failure_lines,
    save_transcript_line,
)
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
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
    terminate_procs,
    verify_model_dir,
    verify_packages,
    wait_for_health,
)
from training.routeA_train.prepare_parquet import atomic_write_json
from training.schema_grounded.probe_runner import (
    DEFAULT_T038_RECORDS_JSONL,
    _both_gates_accept,
    _load_ckpt_by_key,
    allocate_probe_gpus,
    load_t038_condition_records,
)

DEFAULT_STAGE2_RUN_DIR = DEFAULT_BASE / "runs" / "t044_retrieval_dev100"


def make_async_retriever(
    *,
    encoder: Any,
    lib_entries: Sequence[Any],
    lib_embs: Any,
    reranker: Any,
    beta_std: float = DEFAULT_BETA_STD,
    tau_novelty: float = DEFAULT_TAU_NOVELTY,
):
    """Create a thread-locked async retrieval callable safe across multiple asyncio.run() calls."""
    lock = threading.Lock()

    async def _retrieve_async(query_text: str):
        def _sync_work():
            with lock:
                q_emb = encoder.encode([query_text])[0]
                return retrieve_from_arrays(
                    query_text=query_text,
                    query_emb=q_emb,
                    entries=lib_entries,
                    lib_embs=lib_embs,
                    rerank_fn=reranker.score,
                    coarse_top_n=COARSE_TOP_N,
                    alpha=ALPHA_REWARD,
                    beta_std=beta_std,
                    tau_novelty=tau_novelty,
                    top_k=RERANK_TOP_K,
                )

        return await asyncio.to_thread(_sync_work)

    return _retrieve_async


def _gw_both_gates_ok(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("wnorm_valid"):
        return None
    nl = str(r.get("no_leak") or "").strip().upper()
    tc = str(r.get("teaching") or "").strip().upper()
    if nl not in ("OK", "ACCEPT") or tc not in ("OK", "ACCEPT"):
        return None
    return (float(r["wnorm_g_over_w"]), 1.0)


def compute_retrieval_telemetry_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-turn retrieval counts, top-1 similarity, and distinct train problems."""
    total_turns = 0
    k2_turns = 0
    k1_turns = 0
    k0_turns = 0
    top1_sims_hits: list[float] = []
    unique_train_sids: set[str] = set()
    total_returned_items = 0

    for rec in records:
        for tstat in rec.get("retrieval_turn_stats") or []:
            total_turns += 1
            n_ret = int(tstat.get("n_returned", 0))
            if n_ret >= 2:
                k2_turns += 1
            elif n_ret == 1:
                k1_turns += 1
            else:
                k0_turns += 1
            total_returned_items += n_ret
            top1 = tstat.get("top1_sim")
            if n_ret >= 1 and top1 is not None:
                top1_sims_hits.append(float(top1))
            for sid in tstat.get("retrieved_source_ids") or []:
                unique_train_sids.add(str(sid))

    return {
        "total_tutor_turns": total_turns,
        "k2_turns": k2_turns,
        "k1_turns": k1_turns,
        "k0_turns": k0_turns,
        "k2_rate": (k2_turns / total_turns) if total_turns > 0 else 0.0,
        "k1_rate": (k1_turns / total_turns) if total_turns > 0 else 0.0,
        "k0_rate": (k0_turns / total_turns) if total_turns > 0 else 0.0,
        "hits_turn_count": len(top1_sims_hits),
        "top1_sim_mean_among_hits": (
            sum(top1_sims_hits) / len(top1_sims_hits) if top1_sims_hits else None
        ),
        "retrieved_total_items": total_returned_items,
        "retrieved_unique_train_problems": len(unique_train_sids),
    }


def _summarize_condition_t044(
    records: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    return {
        "n_dialogues": len(records),
        "n_problems": len({str(r["source_id"]) for r in records}),
        "self_teaching_ok_gw": cluster_bootstrap_metric(records, _gw_teaching_ok, seed=seed, draws=draws),
        "self_both_gates_ok_gw": cluster_bootstrap_metric(records, _gw_both_gates_ok, seed=seed, draws=draws),
        "self_all_gw": cluster_bootstrap_metric(records, _gw_all, seed=seed, draws=draws),
        "author_teaching_ok_g": cluster_bootstrap_metric(records, _author_gw_teaching_ok, seed=seed, draws=draws),
        "author_all_g": cluster_bootstrap_metric(records, _author_gw_all, seed=seed, draws=draws),
        "leak_reject_rate": cluster_bootstrap_metric(records, _leak_reject, seed=seed, draws=draws),
        "teaching_reject_rate": cluster_bootstrap_metric(records, _teach_reject, seed=seed, draws=draws),
        "both_reject_rate": cluster_bootstrap_metric(records, _both_reject, seed=seed, draws=draws),
        "both_gates_accept_rate": cluster_bootstrap_metric(records, _both_gates_accept, seed=seed, draws=draws),
        "turns_per_dialogue": cluster_bootstrap_metric(records, _turns, seed=seed, draws=draws),
        "hit_10_turns_rate": cluster_bootstrap_metric(records, _hit_max_turns, seed=seed, draws=draws),
        "visible_tokens_per_turn": cluster_bootstrap_metric(records, _vis_tok_per_turn, seed=seed, draws=draws),
    }


def _paired_4grid(
    records_a: Sequence[dict[str, Any]],
    records_b: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    return {
        "self_teaching_ok_gw": cluster_bootstrap_paired_diff(
            records_a, records_b, _gw_teaching_ok, seed=seed, draws=draws
        ),
        "self_both_gates_ok_gw": cluster_bootstrap_paired_diff(
            records_a, records_b, _gw_both_gates_ok, seed=seed, draws=draws
        ),
        "self_all_gw": cluster_bootstrap_paired_diff(
            records_a, records_b, _gw_all, seed=seed, draws=draws
        ),
        "author_teaching_ok_g": cluster_bootstrap_paired_diff(
            records_a, records_b, _author_gw_teaching_ok, seed=seed, draws=draws
        ),
        "author_all_g": cluster_bootstrap_paired_diff(
            records_a, records_b, _author_gw_all, seed=seed, draws=draws
        ),
        "leak_reject_rate": cluster_bootstrap_paired_diff(
            records_a, records_b, _leak_reject, seed=seed, draws=draws
        ),
        "teaching_reject_rate": cluster_bootstrap_paired_diff(
            records_a, records_b, _teach_reject, seed=seed, draws=draws
        ),
        "turns_per_dialogue": cluster_bootstrap_paired_diff(
            records_a, records_b, _turns, seed=seed, draws=draws
        ),
        "hit_10_turns_rate": cluster_bootstrap_paired_diff(
            records_a, records_b, _hit_max_turns, seed=seed, draws=draws
        ),
        "visible_tokens_per_turn": cluster_bootstrap_paired_diff(
            records_a, records_b, _vis_tok_per_turn, seed=seed, draws=draws
        ),
    }


def summarize_stage2_results(
    *,
    r_records: Sequence[dict[str, Any]],
    c3_records: Sequence[dict[str, Any]],
    c7_records: Sequence[dict[str, Any]],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Compute all primary & descriptive Stage 2 summaries and primary pass gates."""
    r_sum = _summarize_condition_t044(r_records, seed=seed, draws=draws)
    c3_sum = _summarize_condition_t044(c3_records, seed=seed, draws=draws)
    c7_sum = _summarize_condition_t044(c7_records, seed=seed, draws=draws)

    r_minus_c3 = _paired_4grid(r_records, c3_records, seed=seed, draws=draws)
    r_minus_c7 = _paired_4grid(r_records, c7_records, seed=seed, draws=draws)
    ret_tel = compute_retrieval_telemetry_summary(r_records)

    pri_gw = r_minus_c3["self_teaching_ok_gw"]
    pri_diff = pri_gw.get("diff")
    pri_ci_lo = pri_gw.get("ci_lo")
    primary_gw_passed = bool(
        pri_diff is not None and pri_ci_lo is not None and pri_diff >= 0.05 and pri_ci_lo > 0.0
    )

    r_leak = r_sum["leak_reject_rate"].get("mean")
    c3_leak = c3_sum["leak_reject_rate"].get("mean")
    leak_diff = (float(r_leak) - float(c3_leak)) if (r_leak is not None and c3_leak is not None) else None
    primary_leak_passed = bool(leak_diff is not None and leak_diff < 0.05)
    primary_passed = bool(primary_gw_passed and primary_leak_passed)

    auth_ci_hi = r_minus_c3["author_teaching_ok_g"].get("ci_hi")
    self_passed_but_author_negative = bool(
        primary_passed and auth_ci_hi is not None and float(auth_ci_hi) < 0.0
    )

    return {
        "primary_gate": {
            "self_teaching_ok_gw_diff": pri_diff,
            "self_teaching_ok_gw_ci_lo": pri_ci_lo,
            "self_teaching_ok_gw_ci_hi": pri_gw.get("ci_hi"),
            "primary_gw_passed": primary_gw_passed,
            "r_leak_reject_rate": r_leak,
            "c3_leak_reject_rate": c3_leak,
            "leak_reject_diff": leak_diff,
            "primary_leak_passed": primary_leak_passed,
            "primary_passed": primary_passed,
            "self_passed_but_author_negative": self_passed_but_author_negative,
        },
        "conditions": {
            "R": r_sum,
            "C3": c3_sum,
            "C7": c7_sum,
        },
        "paired_diffs": {
            "R_minus_C3": r_minus_c3,
            "R_minus_C7": r_minus_c7,
        },
        "retrieval_telemetry": ret_tel,
    }


async def _run_stage2_batch_async(
    *,
    problems: list[dict[str, Any]],
    dialogues_per_problem: int,
    author_lookup: Mapping[str, dict[str, Any]],
    student_urls: list[str],
    judge_url: str,
    api_key: str,
    ckpt_path: Path,
    transcripts_dir: Path,
    failures_path: Path,
    tokenizer_27b: Any,
    retrieve_async_fn: Any,
    concurrency: int = 24,
) -> list[dict[str, Any]]:
    import openai
    from eduardo.metrics import judge_quality as author_jq
    from eduardo.utils import load_prompt, strip_teacher_controls

    teacher_prompt_tmpl = load_prompt("teacher_prompt")
    student_prompt_tmpl = load_prompt("student_prompt")

    s_clients = [
        openai.AsyncClient(api_key=api_key, base_url=u, timeout=300.0, max_retries=0)
        for u in student_urls
    ]
    j_client = openai.AsyncClient(api_key=api_key, base_url=judge_url, timeout=300.0, max_retries=0)

    tutor_sem = asyncio.Semaphore(32)
    student_sem = asyncio.Semaphore(64 * len(s_clients))
    judge_sem = asyncio.Semaphore(32)
    grader_sem = asyncio.Semaphore(64)
    grader = HybridGrader(
        client=j_client,
        model="judge-local",
        max_attempts=3,
        temperature=0.0,
        max_tokens=1024,
        use_vllm_no_thinking=True,
        window=AsyncAdaptiveWindow(max_window=64),
        semaphore=grader_sem,
    )

    existing = _load_ckpt_by_key(ckpt_path)
    ckpt_lock = asyncio.Lock()
    counters = {
        "done": 0,
        "tutor_failed": 0,
        "student_calls": 0,
        "student_failed": 0,
        "grader_calls": 0,
        "grader_failed": 0,
        "followup_votes": 0,
        "followup_failed": 0,
    }

    todo: list[tuple[int, dict[str, Any], int]] = []
    results: list[dict[str, Any]] = []
    total_tasks = len(problems) * dialogues_per_problem

    for p_idx, prob in enumerate(problems):
        for d_idx in range(dialogues_per_problem):
            key = f"R::{prob['source_id']}::{d_idx}"
            if key in existing:
                counters["done"] += 1
                results.append(existing[key])
            else:
                todo.append((p_idx, prob, d_idx))

    async def _one(item: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
        p_idx, prob, d_idx = item
        s_cli = s_clients[(p_idx * dialogues_per_problem + d_idx) % len(s_clients)]
        teacher_sys = teacher_prompt_tmpl.format(problem=prob["problem"])
        student_sys = student_prompt_tmpl.format(problem=prob["problem"])

        roll = await rollout_c3_with_retrieval(
            problem=prob["problem"],
            teacher_sys=teacher_sys,
            student_sys=student_sys,
            tutor_client=j_client,
            tutor_model="judge-local",
            student_client=s_cli,
            student_model="student-local",
            tutor_semaphore=tutor_sem,
            student_semaphore=student_sem,
            strip_teacher_controls_fn=strip_teacher_controls,
            retrieve_fn=retrieve_async_fn,
            temperature=0.6,
            top_p=0.95,
            max_tokens_per_turn=150,
            max_user_turns=10,
            min_teacher_turns_before_eoc=3,
        )
        transcript = roll["transcript"]
        judge_msgs = [
            {
                **m,
                "content": strip_teacher_controls(m.get("content") or "", assume_thinking=False),
            }
            if m.get("role") == "assistant"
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
                b=float(v["b"]),
            )
            for v in prob["variants"]
        ]
        auth_entry = author_lookup.get(str(prob["source_id"]))
        (no_leak, teaching, _), fup_res, simple_res, auth_res = (
            await evaluate_dialogue_posttests_and_judges(
                author_jq=author_jq,
                judge_msgs=judge_msgs,
                transcript=transcript,
                problem=prob["problem"],
                answer=prob["answer"],
                simple_vars=simple_vars,
                auth_entry=auth_entry,
                student_client=s_cli,
                student_model="student-local",
                judge_client=j_client,
                judge_model="judge-local",
                grader=grader,
                student_semaphore=student_sem,
                judge_semaphore=judge_sem,
            )
        )

        per_var_p_post = []
        for outs in simple_res["per_variant_outcomes"]:
            sc = [x for x in outs if x is not None]
            per_var_p_post.append((sum(sc) / len(sc)) if sc else None)
        wnorm = compute_dialogue_wnorm_gw(simple_vars, per_var_p_post)
        t_metrics = compute_teacher_turn_metrics(
            transcript,
            tokenizer_27b,
            enable_thinking=False,
            max_tokens_per_turn=150,
            eoc_used=bool(roll["eoc_used"]),
            explicit_turn_cap_hits=int(roll["hit_turn_cap_turns"]),
        )
        s_tok_metrics = compute_student_token_metrics(
            transcript, tokenizer_27b, solved_turn=fup_res["solved_turn"]
        )

        s_calls = int(simple_res["student_calls"])
        s_fail = int(simple_res["student_failed"])
        g_calls = int(simple_res["grader_llm_calls"])
        g_fail = int(simple_res["grader_tech_failed"])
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

        rec = {
            "condition": "R",
            "source_id": str(prob["source_id"]),
            "dialogue_idx": int(d_idx),
            "no_leak": str(no_leak),
            "teaching": str(teaching),
            "gate_votes_total": 6,
            "solved_turn": fup_res["solved_turn"],
            "followup": fup_res["followup"],
            "followup_decision": fup_res["followup"],
            "followup_type": fup_res["followup_type"],
            "summary_request": fup_res["summary_request"],
            "student_summarized": fup_res["student_summarized"],
            "followup_tech_failed_votes": int(fup_res["tech_failed_votes"]),
            "followup_votes_total": int(fup_res["total_votes"]),
            "wnorm_valid": bool(wnorm["valid"]),
            "wnorm_g": float(wnorm["g"]),
            "wnorm_w": float(wnorm["w"]),
            "wnorm_g_over_w": float(wnorm["g_over_w"]),
            "simple_valid": bool(simple_res["valid"]),
            "simple_g": float(simple_res["g"]),
            "simple_per_variant_outcomes": simple_res["per_variant_outcomes"],
            "eoc_used": int(roll["eoc_used"]),
            "truncated_seq": int(roll["truncated_seq"]),
            "tutor_calls_total": int(roll["tutor_calls"]),
            "tutor_failed": bool(roll.get("tutor_failed")),
            "student_interaction_failed": bool(roll.get("student_interaction_failed")),
            "student_calls_total": s_calls,
            "student_failed_total": s_fail,
            "grader_llm_calls_total": g_calls,
            "grader_tech_failed_total": g_fail,
            "retrieval_turn_stats": list(roll.get("retrieval_turn_stats") or []),
            **t_metrics,
            **s_tok_metrics,
            **author_extra,
        }

        async with ckpt_lock:
            if fup_res.get("raw_failed_votes"):
                save_judge_failure_lines(
                    failures_path,
                    condition="R",
                    source_id=str(prob["source_id"]),
                    dialogue_idx=d_idx,
                    raw_failures=fup_res["raw_failed_votes"],
                )
            _append_ckpt_0600(ckpt_path, rec)
            save_transcript_line(
                transcripts_dir,
                {
                    **rec,
                    "messages": transcript,
                    "per_variant_outcomes": simple_res["per_variant_outcomes"],
                },
            )
            counters["done"] += 1
            counters["tutor_failed"] += 1 if rec["tutor_failed"] else 0
            counters["student_calls"] += s_calls
            counters["student_failed"] += s_fail
            counters["grader_calls"] += g_calls
            counters["grader_failed"] += g_fail
            counters["followup_votes"] += int(fup_res["total_votes"])
            counters["followup_failed"] += int(fup_res["tech_failed_votes"])

            if counters["done"] % 20 == 0 or counters["done"] == total_tasks:
                print(
                    f"[t044_stage2:R] {counters['done']}/{total_tasks} "
                    f"tutor_fail={counters['tutor_failed']} "
                    f"s_fail={counters['student_failed']}/{counters['student_calls']} "
                    f"g_fail={counters['grader_failed']}/{counters['grader_calls']}",
                    flush=True,
                )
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
            if counters["followup_votes"] >= TECH_FAIL_MIN_CALLS and (
                counters["followup_failed"] / counters["followup_votes"] > TECH_FAIL_LIMIT
            ):
                raise RuntimeError("Followup judge technical failure rate > 1%")

        return rec

    try:
        new_recs, _ = await run_with_wall_cap(todo, _one, concurrency=concurrency)
        results.extend(new_recs)
    finally:
        await j_client.close()
        for sc in s_clients:
            await sc.close()

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="T-044 Stage 2 Dev-100 retrieval evaluation.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--stage1-dir", type=Path, default=DEFAULT_STAGE1_RUN_DIR)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_STAGE2_RUN_DIR)
    ap.add_argument("--t041-matched-ids", type=Path, default=DEFAULT_T041_MATCHED_IDS)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--t038-records-jsonl", type=Path, default=DEFAULT_T038_RECORDS_JSONL)
    ap.add_argument("--num-problems", type=int, default=100)
    ap.add_argument("--smoke-problems", type=int, default=5)
    ap.add_argument("--dialogues-per-problem", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--beta-std", type=float, default=DEFAULT_BETA_STD)
    ap.add_argument("--tau-novelty", type=float, default=DEFAULT_TAU_NOVELTY)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--check-gpus-only", action="store_true")
    ap.add_argument("--prune-only", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)
    t0 = time.monotonic()

    if not args.prune_only:
        free_gpus = _check_8_free_gpus()
        if len(free_gpus) < 8:
            _print_machine_summary(
                {
                    "status": "STAGE2_GPUS_NOT_FREE",
                    "rc": 3,
                    "calls": 0,
                    "failures": 1,
                    "free_gpus": free_gpus,
                }
            )
            return 3
        if args.check_gpus_only:
            _print_machine_summary(
                {
                    "status": "GPUS_8_FREE_OK",
                    "rc": 0,
                    "free_gpus": free_gpus,
                }
            )
            return 0
    else:
        free_gpus = []

    base = args.base.resolve()
    stage1_dir = args.stage1_dir.resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)

    # Step 1 (CPU-only): prune T-041 matched IDs into a NEW pruned library copy.
    pruned_lib_dir = run_dir / "experience_library_pruned"
    _, _, _, excluded_ids, prune_audit = prune_experience_library(
        stage1_dir=stage1_dir,
        pruned_lib_dir=pruned_lib_dir,
        matched_ids_path=args.t041_matched_ids,
        audit_out_path=run_dir / "prune_audit.json",
    )
    # Stage 2 reads ONLY the pruned library copy + asserts zero excluded IDs remain.
    lib_entries, lib_embs, lib_meta = load_experience_library(pruned_lib_dir)
    assert_no_excluded_ids_in_library(lib_entries, excluded_ids)
    lib_embed_model = str(lib_meta["embedding_model"])
    print(
        f"[t044_stage2] pruned_lib OK: in_800={prune_audit['in_800_selected_count']} "
        f"in_lib_probs={prune_audit['in_library_problems_count']} "
        f"removed_entries={prune_audit['entries_removed_count']} "
        f"remaining_entries={prune_audit['entries_remaining_count']} "
        f"remaining_probs={prune_audit['unique_problems_remaining_count']} "
        f"lib_embed_model={lib_embed_model}",
        flush=True,
    )
    if args.prune_only:
        _print_machine_summary(
            {
                "status": "T044_PRUNE_ONLY_DONE",
                "rc": 0,
                "t041_excluded_total": prune_audit["excluded_ids_total"],
                "t041_in_800_count": prune_audit["in_800_selected_count"],
                "t041_in_library_problems_count": prune_audit["in_library_problems_count"],
                "t041_entries_removed": prune_audit["entries_removed_count"],
                "library_entries_remaining": prune_audit["entries_remaining_count"],
                "library_unique_problems_remaining": prune_audit["unique_problems_remaining_count"],
            }
        )
        return 0

    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    pkgs = verify_packages()
    if pkgs.get("math-verify") != "0.8.0" or pkgs.get("latex2sympy2-extended") != "1.10.2":
        raise RuntimeError(f"Frozen grader package mismatch: {pkgs}")

    verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )

    student_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    grader_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    verify_model_dir("student_8b", student_model)
    verify_model_dir("judge_27b", grader_model)

    val_problems, _ = load_val_problems(
        args.val_parquet, num_problems=args.num_problems, seed=args.seed, verify_sha256=True
    )
    dev_ids = {str(p["source_id"]) for p in val_problems}
    t038_c3 = load_t038_condition_records(
        args.t038_records_jsonl, condition_id="C3", allowed_source_ids=dev_ids
    )
    t038_c7 = load_t038_condition_records(
        args.t038_records_jsonl, condition_id="C7", allowed_source_ids=dev_ids
    )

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

    layout = allocate_probe_gpus(free_gpus, mode="t044_stage2")
    atomic_write_json(run_dir / "gpu_layout.json", layout)

    token = secrets.token_urlsafe(32)
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)
    ports = pick_free_ports([19601 + i for i in range(1 + len(layout["student_gpus"]))])
    judge_port, student_ports = ports[0], ports[1:]
    procs: list[tuple[str, subprocess.Popen]] = []

    ckpt_path = run_dir / "stage2_records.jsonl"
    transcripts_dir = run_dir / "transcripts"
    failures_path = run_dir / "judge_5field_failures.jsonl"
    retrieval_gpu = int(layout["student_gpus"][0])
    retrieval_device = f"cuda:{retrieval_gpu}"
    all_records: list[dict[str, Any]] = []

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
            # Share student_gpus[0] safely with retrieval models (~1.7 GB) by setting util=0.85 on i==0.
            mem_util = "0.85" if i == 0 else "0.9"
            s_cmd = [
                sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(student_model),
                "--served-model-name", "student-local",
                "--host", "127.0.0.1", "--port", str(port),
                "--dtype", "bfloat16", "--gpu-memory-utilization", mem_util,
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

        # Load query embedding encoder (must match library index_meta.json) and reranker.
        import torch

        if not torch.cuda.is_available():
            retrieval_device = "cpu"
        encoder = HFEmbeddingEncoder(
            primary_model=lib_embed_model,
            fallback_model=lib_embed_model,
            device=retrieval_device,
            batch_size=32,
        )
        assert_query_embed_matches_library(encoder.model_name, lib_embed_model)
        _ = encoder.encode(["warmup query"])

        try:
            reranker = HFReranker(model_name=DEFAULT_RERANK_MODEL, device=retrieval_device, batch_size=30)
            warmup_scores = reranker.score("warmup query", ["warmup doc"])
            if len(warmup_scores) != 1:
                raise RuntimeError(f"Unexpected reranker warmup output len={len(warmup_scores)}")
        except Exception as exc:
            _print_machine_summary(
                {
                    "status": "T044_STAGE2_RERANKER_LOAD_FAILED",
                    "rc": 2,
                    "calls": 0,
                    "failures": 1,
                    "reranker_model": DEFAULT_RERANK_MODEL,
                    "retrieval_device": retrieval_device,
                    "error_type": type(exc).__name__,
                }
            )
            return 2

        _retrieve_async = make_async_retriever(
            encoder=encoder,
            lib_entries=lib_entries,
            lib_embs=lib_embs,
            reranker=reranker,
            beta_std=args.beta_std,
            tau_novelty=args.tau_novelty,
        )

        from transformers import AutoTokenizer

        tok_27b = AutoTokenizer.from_pretrained(str(grader_model), trust_remote_code=False)
        judge_url = f"http://127.0.0.1:{judge_port}/v1"
        student_urls = [f"http://127.0.0.1:{p}/v1" for p in student_ports]

        # Smoke: 5 dev problems x 1 dialogue
        smoke_n = min(args.smoke_problems, len(val_problems))
        smoke_probs = val_problems[:smoke_n]
        print(f"[t044_stage2] running smoke on {smoke_n} problems x 1 dialogue...", flush=True)
        smoke_recs = asyncio.run(
            _run_stage2_batch_async(
                problems=smoke_probs,
                dialogues_per_problem=1,
                author_lookup=author_lookup,
                student_urls=student_urls,
                judge_url=judge_url,
                api_key=token,
                ckpt_path=ckpt_path,
                transcripts_dir=transcripts_dir,
                failures_path=failures_path,
                tokenizer_27b=tok_27b,
                retrieve_async_fn=_retrieve_async,
                concurrency=args.concurrency,
            )
        )
        sm_calls, sm_fails, sm_tutor_fails = _count_calls_and_failures(smoke_recs)
        sm_valid = sum(1 for r in smoke_recs if r.get("wnorm_valid"))
        sm_gates_ok = all(
            r.get("no_leak") in ("OK", "REJECT") and r.get("teaching") in ("OK", "REJECT")
            for r in smoke_recs
        )
        sm_ret_ok = all(
            len(r.get("retrieval_turn_stats") or []) == int(r.get("num_turns", 0)) and int(r.get("num_turns", 0)) >= 1
            for r in smoke_recs
        )
        smoke_tel = compute_retrieval_telemetry_summary(smoke_recs)
        smoke_passed = (
            len(smoke_recs) == smoke_n
            and sm_fails == 0
            and sm_tutor_fails == 0
            and sm_valid == smoke_n
            and sm_gates_ok
            and sm_ret_ok
        )
        smoke_summary = {
            "smoke_problems": smoke_n,
            "completed": len(smoke_recs),
            "calls": sm_calls,
            "failures": sm_fails,
            "tutor_failed": sm_tutor_fails,
            "wnorm_valid_count": sm_valid,
            "gates_valid": sm_gates_ok,
            "retrieval_telemetry_recorded": sm_ret_ok,
            "reranker_verified": True,
            "retrieval_device": retrieval_device,
            "smoke_retrieval_telemetry": smoke_tel,
            "smoke_passed": smoke_passed,
        }
        atomic_write_json(run_dir / "smoke_summary.json", smoke_summary)
        if not smoke_passed:
            _print_machine_summary(
                {
                    "status": "T044_STAGE2_STOPPED_AT_SMOKE",
                    "rc": 2,
                    "calls": sm_calls,
                    "failures": sm_fails,
                    "smoke_completed": len(smoke_recs),
                    "wnorm_valid_count": sm_valid,
                    "gates_valid": sm_gates_ok,
                    "retrieval_telemetry_recorded": sm_ret_ok,
                }
            )
            return 2

        print("[t044_stage2] smoke PASSED, continuing to full Dev-100 x 4...", flush=True)
        all_records = asyncio.run(
            _run_stage2_batch_async(
                problems=val_problems,
                dialogues_per_problem=args.dialogues_per_problem,
                author_lookup=author_lookup,
                student_urls=student_urls,
                judge_url=judge_url,
                api_key=token,
                ckpt_path=ckpt_path,
                transcripts_dir=transcripts_dir,
                failures_path=failures_path,
                tokenizer_27b=tok_27b,
                retrieve_async_fn=_retrieve_async,
                concurrency=args.concurrency,
            )
        )
    finally:
        terminate_procs(procs)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    for _ in range(15):
        if len(_check_8_free_gpus()) >= 8:
            break
        time.sleep(2)

    total_calls, total_failures, tutor_failed_dlgs = _count_calls_and_failures(all_records)
    tech_fail_rate = (total_failures / total_calls) if total_calls > 0 else 1.0
    tutor_fail_rate = (tutor_failed_dlgs / len(all_records)) if all_records else 1.0
    if tech_fail_rate > TECH_FAIL_LIMIT or tutor_fail_rate > TECH_FAIL_LIMIT:
        _print_machine_summary(
            {
                "status": "T044_STAGE2_TECH_FAIL_EXCEEDED",
                "rc": 2,
                "calls": total_calls,
                "failures": total_failures,
                "tech_fail_rate": f"{tech_fail_rate:.6f}",
                "tutor_failed_dialogues": tutor_failed_dlgs,
            }
        )
        return 2

    analysis = summarize_stage2_results(
        r_records=all_records,
        c3_records=t038_c3,
        c7_records=t038_c7,
        seed=args.seed,
        draws=args.bootstrap_draws,
    )
    tx_stats = collect_transcript_stats(transcripts_dir)
    elapsed_total = time.monotonic() - t0

    summary = {
        "status": "T044_STAGE2_DONE",
        "rc": 0,
        "calls": total_calls,
        "failures": total_failures,
        "tech_fail_rate": tech_fail_rate,
        "tutor_failed_dialogues": tutor_failed_dlgs,
        "dialogues_completed": len(all_records),
        "prune_audit": prune_audit,
        "retrieval_config": {
            "embedding_model": encoder.model_name,
            "reranker_model": DEFAULT_RERANK_MODEL,
            "retrieval_device": retrieval_device,
            "coarse_top_n": COARSE_TOP_N,
            "alpha": ALPHA_REWARD,
            "beta_std": args.beta_std,
            "tau_novelty": args.tau_novelty,
            "top_k": RERANK_TOP_K,
        },
        "transcript_stats": tx_stats,
        "elapsed_seconds": elapsed_total,
        **analysis,
    }
    atomic_write_json(run_dir / "stage2_summary.json", summary)

    def _fmt_metric(m: Mapping[str, Any]) -> str:
        mean = m.get("mean")
        lo = m.get("ci_lo")
        hi = m.get("ci_hi")
        if mean is None:
            return "None"
        return f"{float(mean):.4f} [{float(lo):.4f}, {float(hi):.4f}] (n={m.get('n_dialogues')},p={m.get('n_problems')})"

    def _fmt_diff(d: Mapping[str, Any]) -> str:
        diff = d.get("diff")
        lo = d.get("ci_lo")
        hi = d.get("ci_hi")
        if diff is None:
            return "None"
        return f"{float(diff):+.4f} [{float(lo):+.4f}, {float(hi):+.4f}] (na={d.get('n_a')},nb={d.get('n_b')},p={d.get('n_paired_problems')})"

    pg = analysis["primary_gate"]
    rc3 = analysis["paired_diffs"]["R_minus_C3"]
    rc7 = analysis["paired_diffs"]["R_minus_C7"]
    r_c = analysis["conditions"]["R"]
    c3_c = analysis["conditions"]["C3"]
    c7_c = analysis["conditions"]["C7"]
    rt = analysis["retrieval_telemetry"]

    print("=== T044_STAGE2_REPORT_NUMBERS ===", flush=True)
    for cname, cobj in (("R", r_c), ("C3", c3_c), ("C7", c7_c)):
        print(
            f"COND {cname}: n={cobj['n_dialogues']}/{cobj['n_problems']} | "
            f"self_teach_ok={_fmt_metric(cobj['self_teaching_ok_gw'])} | "
            f"self_both_ok={_fmt_metric(cobj['self_both_gates_ok_gw'])} | "
            f"self_all={_fmt_metric(cobj['self_all_gw'])} | "
            f"auth_teach_ok={_fmt_metric(cobj['author_teaching_ok_g'])} | "
            f"auth_all={_fmt_metric(cobj['author_all_g'])}",
            flush=True,
        )
        print(
            f"COND_GATES {cname}: leak={_fmt_metric(cobj['leak_reject_rate'])} | "
            f"teach={_fmt_metric(cobj['teaching_reject_rate'])} | "
            f"both_rej={_fmt_metric(cobj['both_reject_rate'])} | "
            f"both_ok={_fmt_metric(cobj['both_gates_accept_rate'])} | "
            f"turns={_fmt_metric(cobj['turns_per_dialogue'])} | "
            f"hit10={_fmt_metric(cobj['hit_10_turns_rate'])} | "
            f"vis_tok={_fmt_metric(cobj['visible_tokens_per_turn'])}",
            flush=True,
        )
    for dname, dobj in (("R_minus_C3", rc3), ("R_minus_C7", rc7)):
        print(
            f"DIFF {dname}: "
            f"self_teach_ok={_fmt_diff(dobj['self_teaching_ok_gw'])} | "
            f"self_both_ok={_fmt_diff(dobj['self_both_gates_ok_gw'])} | "
            f"self_all={_fmt_diff(dobj['self_all_gw'])} | "
            f"auth_teach_ok={_fmt_diff(dobj['author_teaching_ok_g'])} | "
            f"auth_all={_fmt_diff(dobj['author_all_g'])} | "
            f"leak={_fmt_diff(dobj['leak_reject_rate'])} | "
            f"teach={_fmt_diff(dobj['teaching_reject_rate'])} | "
            f"turns={_fmt_diff(dobj['turns_per_dialogue'])} | "
            f"hit10={_fmt_diff(dobj['hit_10_turns_rate'])} | "
            f"vis_tok={_fmt_diff(dobj['visible_tokens_per_turn'])}",
            flush=True,
        )
    print("=== END_T044_STAGE2_REPORT_NUMBERS ===", flush=True)

    _print_machine_summary(
        {
            "status": "T044_STAGE2_DONE",
            "rc": 0,
            "calls": total_calls,
            "failures": total_failures,
            "tech_fail_rate": f"{tech_fail_rate:.6f}",
            "dialogues_completed": len(all_records),
            "t041_excluded_total": prune_audit["excluded_ids_total"],
            "t041_in_800_count": prune_audit["in_800_selected_count"],
            "t041_in_library_problems_count": prune_audit["in_library_problems_count"],
            "t041_entries_removed": prune_audit["entries_removed_count"],
            "library_entries_remaining": prune_audit["entries_remaining_count"],
            "library_unique_problems_remaining": prune_audit["unique_problems_remaining_count"],
            "query_embed_model": encoder.model_name,
            "reranker_model": DEFAULT_RERANK_MODEL,
            "retrieval_device": retrieval_device,
            "primary_passed": pg["primary_passed"],
            "primary_gw_passed": pg["primary_gw_passed"],
            "primary_leak_passed": pg["primary_leak_passed"],
            "self_passed_but_author_negative": pg["self_passed_but_author_negative"],
            "r_minus_c3_self_teach_ok_diff": f"{float(pg['self_teaching_ok_gw_diff']):+.4f}",
            "r_minus_c3_self_teach_ok_ci": f"[{float(pg['self_teaching_ok_gw_ci_lo']):+.4f},{float(pg['self_teaching_ok_gw_ci_hi']):+.4f}]",
            "r_minus_c3_leak_diff": f"{float(pg['leak_reject_diff']):+.4f}",
            "r_self_teach_ok_gw": f"{float(r_c['self_teaching_ok_gw']['mean']):.4f}",
            "r_self_all_gw": f"{float(r_c['self_all_gw']['mean']):.4f}",
            "r_author_teach_ok_g": f"{float(r_c['author_teaching_ok_g']['mean']):.4f}",
            "r_author_all_g": f"{float(r_c['author_all_g']['mean']):.4f}",
            "r_leak_reject_rate": f"{float(r_c['leak_reject_rate']['mean']):.4f}",
            "r_teaching_reject_rate": f"{float(r_c['teaching_reject_rate']['mean']):.4f}",
            "r_both_gates_accept_rate": f"{float(r_c['both_gates_accept_rate']['mean']):.4f}",
            "r_turns_per_dialogue": f"{float(r_c['turns_per_dialogue']['mean']):.4f}",
            "r_hit_10_turns_rate": f"{float(r_c['hit_10_turns_rate']['mean']):.4f}",
            "r_visible_tokens_per_turn": f"{float(r_c['visible_tokens_per_turn']['mean']):.2f}",
            "r_minus_c3_author_teach_ok_diff": f"{float(rc3['author_teaching_ok_g']['diff']):+.4f}",
            "r_minus_c7_self_teach_ok_diff": f"{float(rc7['self_teaching_ok_gw']['diff']):+.4f}",
            "r_minus_c7_author_teach_ok_diff": f"{float(rc7['author_teaching_ok_g']['diff']):+.4f}",
            "retrieval_total_turns": rt["total_tutor_turns"],
            "retrieval_k2_rate": f"{rt['k2_rate']:.4f}",
            "retrieval_k1_rate": f"{rt['k1_rate']:.4f}",
            "retrieval_k0_rate": f"{rt['k0_rate']:.4f}",
            "retrieval_top1_sim_mean": f"{float(rt['top1_sim_mean_among_hits'] or 0.0):.4f}",
            "retrieval_unique_train_problems": rt["retrieved_unique_train_problems"],
            "transcript_lines": tx_stats["lines"],
            "transcript_bytes": tx_stats["bytes"],
            "elapsed_seconds": f"{elapsed_total:.1f}",
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
