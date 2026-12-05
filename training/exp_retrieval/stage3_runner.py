"""Pro 5000 Stage 3 runner for T-044: Revised Doctor-R1 retrieval (R2) vs paired k=0 control (C3').

Fixes applied in Stage 3 vs Stage 2 (per T-044 card "阶段 3：修正版"):
  1. Turn-bucketed state/query: turn 1 uses problem text only (matches turn-1 entries);
     turn >=2 uses student's last utterance only (matches turn >=2 entries).
  2. Scoring & diversity: coarse rank by pure cosine similarity (no reward term), top-30,
     bge-reranker-base rerank, no dynamic reward threshold, novelty < 0.95, top-2 from
     DISTINCT training dialogues.
  3. Prompt placement: retrieval block injected ONLY into the final user message of the
     current tutor turn (block + blank line + student utterance). System prompt & all
     earlier history messages remain byte-for-byte identical to C3, and retrieval blocks
     are never stored in dialogue history.
  4. Example formatting: student utterance truncated to last 300 chars + tutor visible reply.
  5. Paired control: runs C3' (k=0) and R2 in the same run on the same live servers/code.

Privacy guarantee: NEVER prints or writes problem text, answers, transcripts, or entries.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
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
    COARSE_TOP_N,
    DEFAULT_RERANK_MODEL,
    DEFAULT_TAU_NOVELTY,
    MAX_STUDENT_EXAMPLE_CHARS,
    RERANK_TOP_K,
    ExperienceEntry,
    HFEmbeddingEncoder,
    HFReranker,
    format_retrieved_examples_v2,
    load_experience_library,
    recompute_v2_entries_from_pruned,
    retrieve_v2_from_arrays,
    save_experience_library,
)
from training.exp_retrieval.prune_library import (
    DEFAULT_T041_MATCHED_IDS,
    assert_no_excluded_ids_in_library,
    assert_query_embed_matches_library,
    extract_t041_excluded_train_ids,
)
from training.exp_retrieval.rollout import rollout_c3_with_retrieval
from training.exp_retrieval.stage1_runner import (
    _append_ckpt_0600,
    _check_8_free_gpus,
    _count_calls_and_failures,
    _print_machine_summary,
)
from training.exp_retrieval.stage2_runner import (
    DEFAULT_STAGE2_RUN_DIR,
    _paired_4grid,
    _summarize_condition_t044,
)
from training.headroom_test.analysis import (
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
    _load_ckpt_by_key,
    allocate_probe_gpus,
    load_t038_condition_records,
)

DEFAULT_STAGE3_RUN_DIR = DEFAULT_BASE / "runs" / "t044_retrieval_v2_dev100"
STAGE3_CONDITIONS: tuple[str, str] = ("C3_PRIME", "R2")


def _count_question_turns(
    transcript: Sequence[Mapping[str, str]],
    strip_teacher_controls_fn: Any,
) -> tuple[int, int]:
    """Count (turns_with_question_mark, total_tutor_turns) in visible assistant turns."""
    q_turns = 0
    total = 0
    for m in transcript:
        if m.get("role") != "assistant":
            continue
        total += 1
        vis = strip_teacher_controls_fn(m.get("content") or "", assume_thinking=False)
        if "?" in vis or "？" in vis:
            q_turns += 1
    return q_turns, total


def _question_mark_turn_rate_metric(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    qt = r.get("tutor_question_turns")
    nt = r.get("num_turns")
    if qt is None or nt is None or int(nt) <= 0:
        return None
    return (float(qt), float(nt))


def _attach_t038_c3_question_counts(
    c3_records: list[dict[str, Any]],
    t038_records_jsonl: Path,
    strip_teacher_controls_fn: Any,
) -> bool:
    """Populate tutor_question_turns for T-038 C3 records from its transcripts if present."""
    tx_path = t038_records_jsonl.parent / "transcripts" / "C3.jsonl"
    if not tx_path.is_file():
        return False
    q_map: dict[tuple[str, int], int] = {}
    with tx_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            sid = str(obj.get("source_id") or "")
            d_idx = int(obj.get("dialogue_idx", 0))
            qt, _ = _count_question_turns(obj.get("messages") or [], strip_teacher_controls_fn)
            q_map[(sid, d_idx)] = qt
    matched = 0
    for r in c3_records:
        key = (str(r.get("source_id") or ""), int(r.get("dialogue_idx", 0)))
        if key in q_map:
            r["tutor_question_turns"] = q_map[key]
            matched += 1
    return matched > 0


def audit_stage2_retrieval_blocks(
    *,
    stage2_dir: Path,
    tok_27b: Any,
) -> dict[str, Any]:
    """Inbox #4 check 1: verify 100% of Stage 2 R tutor turns carried retrieval blocks
    and estimate Stage 2 retrieval block average token length."""
    rec_path = stage2_dir / "stage2_records.jsonl"
    lib_entries_path = stage2_dir / "experience_library_pruned" / "entries.jsonl"
    if not rec_path.is_file() or not lib_entries_path.is_file():
        return {"available": False, "reason": "missing_stage2_artifacts"}

    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    with rec_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            by_key[(str(obj["source_id"]), int(obj.get("dialogue_idx", 0)))] = obj

    by_sid_entries: dict[str, list[ExperienceEntry]] = collections.defaultdict(list)
    with lib_entries_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            e = ExperienceEntry(
                source_id=str(obj["source_id"]),
                dialogue_idx=int(obj["dialogue_idx"]),
                turn_idx=int(obj["turn_idx"]),
                state=str(obj["state"]),
                student_last_message=str(obj.get("student_last_message") or ""),
                action=str(obj["action"]),
                reward=float(obj["reward"]),
            )
            by_sid_entries[e.source_id].append(e)

    # Compute average per-example token length per source_id + wrapper overhead
    from training.exp_retrieval.experience_repo import (
        RETRIEVAL_BLOCK_FOOTER,
        RETRIEVAL_BLOCK_HEADER,
        RETRIEVAL_INSTRUCTION,
    )

    wrapper_tokens = len(
        tok_27b.encode(
            f"{RETRIEVAL_BLOCK_HEADER}\n{RETRIEVAL_INSTRUCTION}\n\n{RETRIEVAL_BLOCK_FOOTER}",
            add_special_tokens=False,
        )
    )
    sid_mean_example_tokens: dict[str, float] = {}
    for sid, es in by_sid_entries.items():
        toks = []
        for e in es:
            stu_txt = (
                e.student_last_message.strip()
                if e.student_last_message.strip()
                else "(Opening turn: student just presented the problem)"
            )
            ex_txt = f"Example 1:\nStudent: {stu_txt}\nTutor: {e.action.strip()}\n"
            toks.append(len(tok_27b.encode(ex_txt, add_special_tokens=False)))
        sid_mean_example_tokens[sid] = sum(toks) / len(toks)

    total_turns = 0
    turns_with_block = 0
    turn_mismatch_dlgs = 0
    est_tokens_list: list[float] = []
    for rec in by_key.values():
        stats = rec.get("retrieval_turn_stats") or []
        nt = int(rec.get("num_turns", 0))
        if len(stats) != nt:
            turn_mismatch_dlgs += 1
        for ts in stats:
            total_turns += 1
            n_ret = int(ts.get("n_returned", 0))
            if n_ret > 0:
                turns_with_block += 1
                sids = list(ts.get("retrieved_source_ids") or [])
                ex_tok = sum(sid_mean_example_tokens.get(str(s), 0.0) for s in sids)
                est_tokens_list.append(wrapper_tokens + ex_tok)

    ratio = (turns_with_block / total_turns) if total_turns > 0 else 0.0
    return {
        "available": True,
        "dialogues": len(by_key),
        "total_tutor_turns": total_turns,
        "turns_with_block": turns_with_block,
        "block_ratio": ratio,
        "turn_mismatch_dlgs": turn_mismatch_dlgs,
        "is_100pct": (total_turns > 0 and turns_with_block == total_turns and turn_mismatch_dlgs == 0),
        "block_tokens_est_mean": (
            sum(est_tokens_list) / len(est_tokens_list) if est_tokens_list else 0.0
        ),
    }


def make_async_v2_retriever(
    *,
    encoder: Any,
    v2_entries: Sequence[ExperienceEntry],
    v2_embs: Any,
    reranker: Any,
    coarse_top_n: int = COARSE_TOP_N,
    tau_novelty: float = DEFAULT_TAU_NOVELTY,
    top_k: int = RERANK_TOP_K,
):
    """Create a thread-locked async v2 retriever safe across multiple asyncio.run() calls."""
    lock = threading.Lock()

    async def _retrieve_v2_async(query_turn: int, query_text: str):
        def _sync_work():
            with lock:
                q_emb = encoder.encode([query_text])[0]
                return retrieve_v2_from_arrays(
                    query_turn=query_turn,
                    query_text=query_text,
                    query_emb=q_emb,
                    entries=v2_entries,
                    lib_embs=v2_embs,
                    rerank_fn=reranker.score,
                    coarse_top_n=coarse_top_n,
                    tau_novelty=tau_novelty,
                    top_k=top_k,
                )

        return await asyncio.to_thread(_sync_work)

    return _retrieve_v2_async


def compute_stage3_retrieval_telemetry(r2_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute Stage 3 retrieval telemetry: k2/k1/k0, avg block tokens, turn-split sim, dialogue share."""
    total_turns = 0
    k2_turns = 0
    k1_turns = 0
    k0_turns = 0
    block_tokens: list[int] = []
    top1_t1: list[float] = []
    top1_t2p: list[float] = []
    top1_all: list[float] = []
    unique_train_sids: set[str] = set()
    dlg_counter: collections.Counter[str] = collections.Counter()
    total_returned_items = 0

    for rec in r2_records:
        for ts in rec.get("retrieval_turn_stats") or []:
            total_turns += 1
            n_ret = int(ts.get("n_returned", 0))
            if n_ret >= 2:
                k2_turns += 1
            elif n_ret == 1:
                k1_turns += 1
            else:
                k0_turns += 1
            total_returned_items += n_ret
            if ts.get("has_retrieval_block"):
                block_tokens.append(int(ts.get("retrieval_block_tokens", 0)))
            top1 = ts.get("top1_sim")
            if n_ret >= 1 and top1 is not None:
                val = float(top1)
                top1_all.append(val)
                if int(ts.get("tutor_turn", 0)) <= 1:
                    top1_t1.append(val)
                else:
                    top1_t2p.append(val)
            sids = list(ts.get("retrieved_source_ids") or [])
            for sid in sids:
                unique_train_sids.add(str(sid))
            d_keys = list(ts.get("retrieved_dialogue_keys") or [])
            if not d_keys and sids:
                d_keys = [f"{s}::0" for s in sids]
            for dk in d_keys:
                dlg_counter[str(dk)] += 1

    max_dlg_count = max(dlg_counter.values()) if dlg_counter else 0
    max_dlg_share = (max_dlg_count / total_returned_items) if total_returned_items > 0 else 0.0

    return {
        "total_tutor_turns": total_turns,
        "k2_turns": k2_turns,
        "k1_turns": k1_turns,
        "k0_turns": k0_turns,
        "k2_rate": (k2_turns / total_turns) if total_turns > 0 else 0.0,
        "k1_rate": (k1_turns / total_turns) if total_turns > 0 else 0.0,
        "k0_rate": (k0_turns / total_turns) if total_turns > 0 else 0.0,
        "retrieval_block_tokens_mean": (
            sum(block_tokens) / len(block_tokens) if block_tokens else 0.0
        ),
        "top1_sim_mean_turn1": (sum(top1_t1) / len(top1_t1) if top1_t1 else None),
        "top1_sim_mean_turn2_plus": (sum(top1_t2p) / len(top1_t2p) if top1_t2p else None),
        "top1_sim_mean_all_hits": (sum(top1_all) / len(top1_all) if top1_all else None),
        "hits_turn1_count": len(top1_t1),
        "hits_turn2_plus_count": len(top1_t2p),
        "retrieved_total_items": total_returned_items,
        "retrieved_unique_train_problems": len(unique_train_sids),
        "retrieved_unique_train_dialogues": len(dlg_counter),
        "max_single_dialogue_count": max_dlg_count,
        "max_single_dialogue_share": max_dlg_share,
    }


def _summarize_condition_stage3(
    records: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    out = _summarize_condition_t044(records, seed=seed, draws=draws)
    out["tutor_question_mark_turn_rate"] = cluster_bootstrap_metric(
        records, _question_mark_turn_rate_metric, seed=seed, draws=draws
    )
    return out


def _paired_stage3_grid(
    records_a: Sequence[dict[str, Any]],
    records_b: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    out = _paired_4grid(records_a, records_b, seed=seed, draws=draws)
    out["tutor_question_mark_turn_rate"] = cluster_bootstrap_paired_diff(
        records_a, records_b, _question_mark_turn_rate_metric, seed=seed, draws=draws
    )
    return out


def summarize_stage3_results(
    *,
    r2_records: Sequence[dict[str, Any]],
    c3p_records: Sequence[dict[str, Any]],
    c3_records: Sequence[dict[str, Any]],
    c7_records: Sequence[dict[str, Any]],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Compute Stage 3 primary gate (R2 - C3') and all descriptive tables."""
    r2_sum = _summarize_condition_stage3(r2_records, seed=seed, draws=draws)
    c3p_sum = _summarize_condition_stage3(c3p_records, seed=seed, draws=draws)
    c3_sum = _summarize_condition_stage3(c3_records, seed=seed, draws=draws)
    c7_sum = _summarize_condition_stage3(c7_records, seed=seed, draws=draws)

    r2_minus_c3p = _paired_stage3_grid(r2_records, c3p_records, seed=seed, draws=draws)
    r2_minus_c3 = _paired_stage3_grid(r2_records, c3_records, seed=seed, draws=draws)
    c3p_minus_c3 = _paired_stage3_grid(c3p_records, c3_records, seed=seed, draws=draws)
    r2_minus_c7 = _paired_stage3_grid(r2_records, c7_records, seed=seed, draws=draws)

    ret_tel = compute_stage3_retrieval_telemetry(r2_records)

    pri_gw = r2_minus_c3p["self_teaching_ok_gw"]
    pri_diff = pri_gw.get("diff")
    pri_ci_lo = pri_gw.get("ci_lo")
    primary_gw_passed = bool(
        pri_diff is not None and pri_ci_lo is not None and pri_diff >= 0.05 and pri_ci_lo > 0.0
    )

    r2_leak = r2_sum["leak_reject_rate"].get("mean")
    c3p_leak = c3p_sum["leak_reject_rate"].get("mean")
    leak_diff = (
        (float(r2_leak) - float(c3p_leak))
        if (r2_leak is not None and c3p_leak is not None)
        else None
    )
    primary_leak_passed = bool(leak_diff is not None and leak_diff < 0.05)
    primary_passed = bool(primary_gw_passed and primary_leak_passed)

    auth_ci_hi = r2_minus_c3p["author_teaching_ok_g"].get("ci_hi")
    self_passed_but_author_negative = bool(
        primary_passed and auth_ci_hi is not None and float(auth_ci_hi) < 0.0
    )

    return {
        "primary_gate": {
            "self_teaching_ok_gw_diff": pri_diff,
            "self_teaching_ok_gw_ci_lo": pri_ci_lo,
            "self_teaching_ok_gw_ci_hi": pri_gw.get("ci_hi"),
            "primary_gw_passed": primary_gw_passed,
            "r2_leak_reject_rate": r2_leak,
            "c3p_leak_reject_rate": c3p_leak,
            "leak_reject_diff": leak_diff,
            "primary_leak_passed": primary_leak_passed,
            "primary_passed": primary_passed,
            "self_passed_but_author_negative": self_passed_but_author_negative,
        },
        "conditions": {
            "R2": r2_sum,
            "C3_PRIME": c3p_sum,
            "C3": c3_sum,
            "C7": c7_sum,
        },
        "paired_diffs": {
            "R2_minus_C3_PRIME": r2_minus_c3p,
            "R2_minus_C3": r2_minus_c3,
            "C3_PRIME_minus_C3": c3p_minus_c3,
            "R2_minus_C7": r2_minus_c7,
        },
        "retrieval_telemetry": ret_tel,
    }


async def _run_stage3_batch_async(
    *,
    problems: list[dict[str, Any]],
    conditions: Sequence[str],
    dialogues_per_problem: int,
    author_lookup: Mapping[str, dict[str, Any]],
    student_urls: list[str],
    judge_url: str,
    api_key: str,
    ckpt_path: Path,
    transcripts_dir: Path,
    failures_path: Path,
    tokenizer_27b: Any,
    retrieve_v2_async_fn: Any,
    concurrency: int = 24,
) -> dict[str, list[dict[str, Any]]]:
    import openai
    from eduardo.metrics import judge_quality as author_jq
    from eduardo.utils import load_prompt, strip_teacher_controls

    teacher_prompt_tmpl = load_prompt("teacher_prompt")
    student_prompt_tmpl = load_prompt("student_prompt")

    def _token_count(txt: str) -> int:
        return len(tokenizer_27b.encode(txt, add_special_tokens=False))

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

    todo: list[tuple[int, str, dict[str, Any], int]] = []
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in conditions}
    total_tasks = len(problems) * dialogues_per_problem * len(conditions)

    for p_idx, prob in enumerate(problems):
        for d_idx in range(dialogues_per_problem):
            for cid in conditions:
                key = f"{cid}::{prob['source_id']}::{d_idx}"
                if key in existing:
                    counters["done"] += 1
                    by_cond[cid].append(existing[key])
                else:
                    todo.append((p_idx, cid, prob, d_idx))

    async def _one(item: tuple[int, str, dict[str, Any], int]) -> dict[str, Any]:
        p_idx, cid, prob, d_idx = item
        s_cli = s_clients[(p_idx * dialogues_per_problem + d_idx) % len(s_clients)]
        teacher_sys = teacher_prompt_tmpl.format(problem=prob["problem"])
        student_sys = student_prompt_tmpl.format(problem=prob["problem"])
        ret_fn = retrieve_v2_async_fn if cid == "R2" else None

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
            retrieve_fn=ret_fn,
            retrieval_mode="v2",
            token_count_fn=_token_count,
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
        q_turns, _ = _count_question_turns(transcript, strip_teacher_controls)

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
            "condition": cid,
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
            "tutor_question_turns": int(q_turns),
            "retrieval_turn_stats": list(roll.get("retrieval_turn_stats") or []),
            **t_metrics,
            **s_tok_metrics,
            **author_extra,
        }

        async with ckpt_lock:
            if fup_res.get("raw_failed_votes"):
                save_judge_failure_lines(
                    failures_path,
                    condition=cid,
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

            if counters["done"] % 25 == 0 or counters["done"] == total_tasks:
                print(
                    f"[t044_stage3] {counters['done']}/{total_tasks} "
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
        for rec in new_recs:
            by_cond[str(rec["condition"])].append(rec)
    finally:
        await j_client.close()
        for sc in s_clients:
            await sc.close()

    return by_cond


def main() -> int:
    ap = argparse.ArgumentParser(description="T-044 Stage 3 revised retrieval Dev-100 evaluation.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--stage2-dir", type=Path, default=DEFAULT_STAGE2_RUN_DIR)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_STAGE3_RUN_DIR)
    ap.add_argument("--t041-matched-ids", type=Path, default=DEFAULT_T041_MATCHED_IDS)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--t038-records-jsonl", type=Path, default=DEFAULT_T038_RECORDS_JSONL)
    ap.add_argument("--num-problems", type=int, default=100)
    ap.add_argument("--smoke-problems", type=int, default=5)
    ap.add_argument("--dialogues-per-problem", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--tau-novelty", type=float, default=DEFAULT_TAU_NOVELTY)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--check-gpus-only", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)
    t0 = time.monotonic()

    free_gpus = _check_8_free_gpus()
    if len(free_gpus) < 8:
        _print_machine_summary(
            {
                "status": "STAGE3_GPUS_NOT_FREE",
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

    base = args.base.resolve()
    stage2_dir = args.stage2_dir.resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)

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

    from transformers import AutoTokenizer
    from eduardo.utils import strip_teacher_controls

    tok_27b = AutoTokenizer.from_pretrained(str(grader_model), trust_remote_code=False)

    # Inbox #4 check 1: verify Stage 2 R had retrieval blocks on 100% of tutor calls
    stage2_audit = audit_stage2_retrieval_blocks(stage2_dir=stage2_dir, tok_27b=tok_27b)
    atomic_write_json(run_dir / "stage2_block_audit.json", stage2_audit)
    if stage2_audit.get("available") and not stage2_audit.get("is_100pct"):
        _print_machine_summary(
            {
                "status": "T044_STAGE2_BLOCK_RATIO_NOT_100",
                "rc": 2,
                "calls": 0,
                "failures": 1,
                "stage2_r_total_turns": stage2_audit.get("total_tutor_turns"),
                "stage2_r_turns_with_block": stage2_audit.get("turns_with_block"),
                "stage2_r_block_ratio": stage2_audit.get("block_ratio"),
            }
        )
        return 2

    # Load Stage 2 pruned library + assert zero T-041 exclusions
    pruned_src_dir = stage2_dir / "experience_library_pruned"
    pruned_entries, _, pruned_meta = load_experience_library(pruned_src_dir)
    excluded_ids, _ = extract_t041_excluded_train_ids(args.t041_matched_ids)
    assert_no_excluded_ids_in_library(pruned_entries, excluded_ids)
    lib_embed_model = str(pruned_meta["embedding_model"])
    v2_entries = recompute_v2_entries_from_pruned(pruned_entries)

    val_problems, _ = load_val_problems(
        args.val_parquet, num_problems=args.num_problems, seed=args.seed, verify_sha256=True
    )
    dev_ids = {str(p["source_id"]) for p in val_problems}
    t038_c3 = load_t038_condition_records(
        args.t038_records_jsonl, condition_id="C3", allowed_source_ids=dev_ids
    )
    _attach_t038_c3_question_counts(t038_c3, args.t038_records_jsonl, strip_teacher_controls)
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

    layout = allocate_probe_gpus(free_gpus, mode="t044_stage3")
    atomic_write_json(run_dir / "gpu_layout.json", layout)

    token = secrets.token_urlsafe(32)
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)
    ports = pick_free_ports([19701 + i for i in range(1 + len(layout["student_gpus"]))])
    judge_port, student_ports = ports[0], ports[1:]
    procs: list[tuple[str, subprocess.Popen]] = []

    ckpt_path = run_dir / "stage3_records.jsonl"
    transcripts_dir = run_dir / "transcripts"
    failures_path = run_dir / "judge_5field_failures.jsonl"
    retrieval_gpu = int(layout["student_gpus"][0])
    retrieval_device = f"cuda:{retrieval_gpu}"
    by_cond_all: dict[str, list[dict[str, Any]]] = {c: [] for c in STAGE3_CONDITIONS}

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

        # Recompute v2 embeddings (turn 1: problem; turn >=2: student_last_message)
        v2_embs = encoder.encode([e.state for e in v2_entries])
        v2_lib_meta = {
            "embedding_model": encoder.model_name,
            "state_schema": "v2_turn_bucketed_student_last_msg",
            "embedding_dim": int(v2_embs.shape[1]) if v2_embs.ndim == 2 else 0,
            "n_entries": len(v2_entries),
            "n_turn1_entries": sum(1 for e in v2_entries if int(e.turn_idx) <= 1),
            "n_turn2p_entries": sum(1 for e in v2_entries if int(e.turn_idx) >= 2),
            "n_unique_problems": len({e.source_id for e in v2_entries}),
            "source_pruned_library": str(pruned_src_dir),
            "recompute_device": retrieval_device,
        }
        v2_lib_dir = run_dir / "experience_library_v2"
        save_experience_library(v2_lib_dir, v2_entries, v2_embs, v2_lib_meta)
        v2_loaded_entries, v2_loaded_embs, _ = load_experience_library(v2_lib_dir)
        assert_no_excluded_ids_in_library(v2_loaded_entries, excluded_ids)

        try:
            reranker = HFReranker(model_name=DEFAULT_RERANK_MODEL, device=retrieval_device, batch_size=30)
            warmup_scores = reranker.score("warmup query", ["warmup doc"])
            if len(warmup_scores) != 1:
                raise RuntimeError(f"Unexpected reranker warmup output len={len(warmup_scores)}")
        except Exception as exc:
            _print_machine_summary(
                {
                    "status": "T044_STAGE3_RERANKER_LOAD_FAILED",
                    "rc": 2,
                    "calls": 0,
                    "failures": 1,
                    "reranker_model": DEFAULT_RERANK_MODEL,
                    "retrieval_device": retrieval_device,
                    "error_type": type(exc).__name__,
                }
            )
            return 2

        _retrieve_v2_async = make_async_v2_retriever(
            encoder=encoder,
            v2_entries=v2_loaded_entries,
            v2_embs=v2_loaded_embs,
            reranker=reranker,
            coarse_top_n=COARSE_TOP_N,
            tau_novelty=args.tau_novelty,
            top_k=RERANK_TOP_K,
        )

        judge_url = f"http://127.0.0.1:{judge_port}/v1"
        student_urls = [f"http://127.0.0.1:{p}/v1" for p in student_ports]

        # Smoke: 5 dev problems x 1 dialogue x 2 conditions (C3_PRIME, R2)
        smoke_n = min(args.smoke_problems, len(val_problems))
        smoke_probs = val_problems[:smoke_n]
        print(f"[t044_stage3] running smoke on {smoke_n} problems x 1 dialogue x 2 arms...", flush=True)
        smoke_by_cond = asyncio.run(
            _run_stage3_batch_async(
                problems=smoke_probs,
                conditions=STAGE3_CONDITIONS,
                dialogues_per_problem=1,
                author_lookup=author_lookup,
                student_urls=student_urls,
                judge_url=judge_url,
                api_key=token,
                ckpt_path=ckpt_path,
                transcripts_dir=transcripts_dir,
                failures_path=failures_path,
                tokenizer_27b=tok_27b,
                retrieve_v2_async_fn=_retrieve_v2_async,
                concurrency=args.concurrency,
            )
        )
        smoke_flat = [r for c in STAGE3_CONDITIONS for r in smoke_by_cond[c]]
        sm_calls, sm_fails, sm_tutor_fails = _count_calls_and_failures(smoke_flat)
        sm_valid = sum(1 for r in smoke_flat if r.get("wnorm_valid"))
        sm_gates_ok = all(
            r.get("no_leak") in ("OK", "REJECT") and r.get("teaching") in ("OK", "REJECT")
            for r in smoke_flat
        )
        sm_r2_all_turns_have_block = all(
            bool(r.get("retrieval_turn_stats"))
            and len(r.get("retrieval_turn_stats") or []) == int(r.get("num_turns", 0))
            and all(bool(ts.get("has_retrieval_block")) for ts in (r.get("retrieval_turn_stats") or []))
            for r in smoke_by_cond["R2"]
        )
        sm_c3p_zero_blocks = all(
            len(r.get("retrieval_turn_stats") or []) == int(r.get("num_turns", 0))
            and all(not bool(ts.get("has_retrieval_block")) for ts in (r.get("retrieval_turn_stats") or []))
            for r in smoke_by_cond["C3_PRIME"]
        )
        smoke_passed = (
            len(smoke_by_cond["C3_PRIME"]) == smoke_n
            and len(smoke_by_cond["R2"]) == smoke_n
            and sm_fails == 0
            and sm_tutor_fails == 0
            and sm_valid == 2 * smoke_n
            and sm_gates_ok
            and sm_r2_all_turns_have_block
            and sm_c3p_zero_blocks
        )
        smoke_summary = {
            "smoke_problems": smoke_n,
            "completed_c3p": len(smoke_by_cond["C3_PRIME"]),
            "completed_r2": len(smoke_by_cond["R2"]),
            "calls": sm_calls,
            "failures": sm_fails,
            "tutor_failed": sm_tutor_fails,
            "wnorm_valid_count": sm_valid,
            "gates_valid": sm_gates_ok,
            "r2_all_turns_have_block": sm_r2_all_turns_have_block,
            "c3p_zero_blocks": sm_c3p_zero_blocks,
            "smoke_passed": smoke_passed,
        }
        atomic_write_json(run_dir / "smoke_summary.json", smoke_summary)
        if not smoke_passed:
            _print_machine_summary(
                {
                    "status": "T044_STAGE3_STOPPED_AT_SMOKE",
                    "rc": 2,
                    "calls": sm_calls,
                    "failures": sm_fails,
                    "r2_all_turns_have_block": sm_r2_all_turns_have_block,
                    "c3p_zero_blocks": sm_c3p_zero_blocks,
                }
            )
            return 2

        print("[t044_stage3] smoke PASSED, continuing to full Dev-100 x 4 x 2 arms...", flush=True)
        by_cond_all = asyncio.run(
            _run_stage3_batch_async(
                problems=val_problems,
                conditions=STAGE3_CONDITIONS,
                dialogues_per_problem=args.dialogues_per_problem,
                author_lookup=author_lookup,
                student_urls=student_urls,
                judge_url=judge_url,
                api_key=token,
                ckpt_path=ckpt_path,
                transcripts_dir=transcripts_dir,
                failures_path=failures_path,
                tokenizer_27b=tok_27b,
                retrieve_v2_async_fn=_retrieve_v2_async,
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

    all_records = by_cond_all["C3_PRIME"] + by_cond_all["R2"]
    total_calls, total_failures, tutor_failed_dlgs = _count_calls_and_failures(all_records)
    tech_fail_rate = (total_failures / total_calls) if total_calls > 0 else 1.0
    tutor_fail_rate = (tutor_failed_dlgs / len(all_records)) if all_records else 1.0
    if tech_fail_rate > TECH_FAIL_LIMIT or tutor_fail_rate > TECH_FAIL_LIMIT:
        _print_machine_summary(
            {
                "status": "T044_STAGE3_TECH_FAIL_EXCEEDED",
                "rc": 2,
                "calls": total_calls,
                "failures": total_failures,
                "tech_fail_rate": f"{tech_fail_rate:.6f}",
                "tutor_failed_dialogues": tutor_failed_dlgs,
            }
        )
        return 2

    analysis = summarize_stage3_results(
        r2_records=by_cond_all["R2"],
        c3p_records=by_cond_all["C3_PRIME"],
        c3_records=t038_c3,
        c7_records=t038_c7,
        seed=args.seed,
        draws=args.bootstrap_draws,
    )
    tx_stats = collect_transcript_stats(transcripts_dir)
    elapsed_total = time.monotonic() - t0

    summary = {
        "status": "T044_STAGE3_DONE",
        "rc": 0,
        "calls": total_calls,
        "failures": total_failures,
        "tech_fail_rate": tech_fail_rate,
        "tutor_failed_dialogues": tutor_failed_dlgs,
        "dialogues_completed_c3_prime": len(by_cond_all["C3_PRIME"]),
        "dialogues_completed_r2": len(by_cond_all["R2"]),
        "stage2_block_audit": stage2_audit,
        "v2_library_meta": v2_lib_meta,
        "retrieval_config": {
            "embedding_model": encoder.model_name,
            "reranker_model": DEFAULT_RERANK_MODEL,
            "retrieval_device": retrieval_device,
            "coarse_top_n": COARSE_TOP_N,
            "reward_weight_in_coarse": 0.0,
            "dynamic_reward_filter": False,
            "tau_novelty": args.tau_novelty,
            "top_k": RERANK_TOP_K,
            "distinct_dialogues": True,
            "max_student_example_chars": MAX_STUDENT_EXAMPLE_CHARS,
            "placement": "last_user_message_only_ephemeral",
        },
        "transcript_stats": tx_stats,
        "elapsed_seconds": elapsed_total,
        **analysis,
    }
    atomic_write_json(run_dir / "stage3_summary.json", summary)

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

    conds = analysis["conditions"]
    diffs = analysis["paired_diffs"]
    pg = analysis["primary_gate"]
    rt = analysis["retrieval_telemetry"]

    print("=== T044_STAGE3_REPORT_NUMBERS ===", flush=True)
    for cname in ("R2", "C3_PRIME", "C3", "C7"):
        cobj = conds[cname]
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
            f"vis_tok={_fmt_metric(cobj['visible_tokens_per_turn'])} | "
            f"q_rate={_fmt_metric(cobj['tutor_question_mark_turn_rate'])}",
            flush=True,
        )
    for dname in ("R2_minus_C3_PRIME", "R2_minus_C3", "C3_PRIME_minus_C3", "R2_minus_C7"):
        dobj = diffs[dname]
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
            f"vis_tok={_fmt_diff(dobj['visible_tokens_per_turn'])} | "
            f"q_rate={_fmt_diff(dobj['tutor_question_mark_turn_rate'])}",
            flush=True,
        )
    print("=== END_T044_STAGE3_REPORT_NUMBERS ===", flush=True)

    _print_machine_summary(
        {
            "status": "T044_STAGE3_DONE",
            "rc": 0,
            "calls": total_calls,
            "failures": total_failures,
            "tech_fail_rate": f"{tech_fail_rate:.6f}",
            "dialogues_completed_c3_prime": len(by_cond_all["C3_PRIME"]),
            "dialogues_completed_r2": len(by_cond_all["R2"]),
            "stage2_r_block_ratio": f"{float(stage2_audit.get('block_ratio') or 0.0):.4f}",
            "stage2_r_turns_with_block": stage2_audit.get("turns_with_block"),
            "stage2_r_total_turns": stage2_audit.get("total_tutor_turns"),
            "stage2_r_block_tokens_est_mean": f"{float(stage2_audit.get('block_tokens_est_mean') or 0.0):.2f}",
            "v2_library_entries": v2_lib_meta["n_entries"],
            "v2_library_turn1_entries": v2_lib_meta["n_turn1_entries"],
            "v2_library_turn2p_entries": v2_lib_meta["n_turn2p_entries"],
            "v2_library_unique_problems": v2_lib_meta["n_unique_problems"],
            "primary_passed": pg["primary_passed"],
            "primary_gw_passed": pg["primary_gw_passed"],
            "primary_leak_passed": pg["primary_leak_passed"],
            "self_passed_but_author_negative": pg["self_passed_but_author_negative"],
            "r2_minus_c3p_self_teach_ok_diff": f"{float(pg['self_teaching_ok_gw_diff']):+.4f}",
            "r2_minus_c3p_self_teach_ok_ci": f"[{float(pg['self_teaching_ok_gw_ci_lo']):+.4f},{float(pg['self_teaching_ok_gw_ci_hi']):+.4f}]",
            "r2_minus_c3p_leak_diff": f"{float(pg['leak_reject_diff']):+.4f}",
            "retrieval_total_turns": rt["total_tutor_turns"],
            "retrieval_k2_rate": f"{rt['k2_rate']:.4f}",
            "retrieval_k1_rate": f"{rt['k1_rate']:.4f}",
            "retrieval_k0_rate": f"{rt['k0_rate']:.4f}",
            "retrieval_block_tokens_mean": f"{rt['retrieval_block_tokens_mean']:.2f}",
            "retrieval_top1_sim_turn1": f"{float(rt['top1_sim_mean_turn1'] or 0.0):.4f}",
            "retrieval_top1_sim_turn2_plus": f"{float(rt['top1_sim_mean_turn2_plus'] or 0.0):.4f}",
            "retrieval_unique_train_problems": rt["retrieved_unique_train_problems"],
            "retrieval_unique_train_dialogues": rt["retrieved_unique_train_dialogues"],
            "retrieval_max_single_dialogue_share": f"{rt['max_single_dialogue_share']:.4f}",
            "transcript_lines": tx_stats["lines"],
            "transcript_bytes": tx_stats["bytes"],
            "elapsed_seconds": f"{elapsed_total:.1f}",
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
