"""Stage 3 v2 Offline SFT Data Builder (T-052 Inbox #4, kit-v10).

Zero 27B re-synthesis! Reuses ``runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl``
(Option B: 902 dialogues across 574 unique training problems) and implements:
  1. Same-base ``Qwen3.5-4B`` (``bf16``, ``enable_thinking=True``, ``max_tokens <= 1700``,
     ``k=4`` via T-039 ``n=4`` merged request) self-solve rejection sampling on the 574
     training problems, graded with ``Qwen4HybridGrader`` (``math-verify==0.8.0`` + Qwen4).
  2. Turn-1 splicing (``4B verified <think> chain + 27B 4-line status tail + 27B Turn-1 visible``)
     with hard target budget ``<= 2000`` tokens (strictly inside eval ``max_tokens=2048``).
  3. Local ``Qwen4`` (``n=3`` merged majority vote, strict JSON) ``[Spine]`` consistency filter:
     checks whether 27B's ``[Spine]`` and Turn-1 opening can be logically derived from the 4B
     reasoning chain; inconsistent dialogues are DISCARDED (zero broken causal chains).
  4. Turn 2+ retains compact causal ``<think>`` (``<= 450`` tokens) + untouched 27B visible replies.
  5. Renders per-turn SFT splits under ``/dev/shm/zhujie_a_group/t052_work/sft_data_v2/`` using
     verbatim 21-line author ``teacher_prompt.txt`` and native ``apply_chat_template(enable_thinking=True)``.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    assert_no_forbidden_test_paths,
    extract_cs_bsp_status_lines,
    split_teacher_thinking_and_visible,
)
from training.cs_bsp_t051.qwen4_judges import (
    QWEN4_NO_THINKING_EXTRA_BODY,
    Qwen4HybridGrader,
    parse_json_with_whitelist_repair,
)
from training.cs_bsp_t052.batch_n_clients import (
    _call_openai_n_with_retries,
    load_author_student_prompt_template,
)
from training.cs_bsp_t052.dataset_train_pool import (
    DEFAULT_T041_MATCHED_IDS_JSON,
    load_clean_train_pool,
)
from training.cs_bsp_t052.synth_runner import evaluate_trajectory_qualification
from training.cs_bsp_t052.think_causal_normalizer import (
    approx_token_count,
    build_sft_dataset_splits,
    is_causal_think_compliant,
    load_author_teacher_prompt_template,
    normalize_dialogue_thinks_async,
)
from training.t049_test_sw.pretest import AUTHOR_SOLVE_PROMPT

SPINE_CONSISTENCY_PROMPT = (
    "You are a strict mathematical pedagogy consistency verifier.\n"
    "Given a math problem, a 4B model's private solution derivation chain, "
    "a 27B tutor's canonical [Spine] summary, and the tutor's Turn-1 visible reply:\n"
    "Determine whether the 27B tutor's [Spine] (and the mathematical setup/direction of "
    "the Turn-1 visible reply) can be logically derived from this 4B derivation chain "
    "WITHOUT contradicting the 4B chain's method, key equations, intermediate values, or final answer.\n"
    "Answer false if the 4B chain uses an incompatible method/decomposition that does not lead to the [Spine], "
    "or contains any mathematical contradiction with the [Spine] or Turn-1 visible reply.\n\n"
    "Problem:\n{problem}\n\n"
    "4B Solver Private Derivation Chain:\n{chain_4b}\n\n"
    "27B Tutor [Spine] & Status Tail:\n{tail_4lines}\n\n"
    "27B Tutor Turn-1 Visible Reply:\n{turn1_visible}\n\n"
    'Respond ONLY with a single JSON object: {{"consistent": true}} or {{"consistent": false}}.'
)

_TAIL_4LINE_RE = re.compile(
    r"(\[Spine\]\s*[^\n]+\n"
    r"\[State\]\s*[^\n]+\n"
    r"\[Phase\]\s*(?:PHASE_1_ALIGN|PHASE_2_SYNTHESIZE|PHASE_3_CLOSE)\s*\n"
    r"\[Plan\]\s*[^\n]+)\s*$",
    re.IGNORECASE,
)


def extract_4line_tail(think_body: str) -> tuple[str, str]:
    """Extract the trailing 4 canonical status lines and the ``[Spine]`` line text."""
    m = _TAIL_4LINE_RE.search((think_body or "").strip())
    if not m:
        raise ValueError("Missing canonical 4-line status tail in normalized Turn-1 <think>")
    tail = m.group(1).strip()
    lines = extract_cs_bsp_status_lines(tail)
    spine = str(lines.get("spine") or "").strip()
    if not spine:
        raise ValueError("Empty [Spine] in normalized Turn-1 status tail")
    return tail, spine


def _pct(vals: Sequence[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(float(x) for x in vals)
    idx = q * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (idx - lo) * (s[hi] - s[lo]), 2)


async def sample_4b_self_solve_k4(
    *,
    client: Any,
    model: str,
    problem: str,
    gold_answer: str,
    grader: Qwen4HybridGrader,
    k_samples: int = 4,
    max_tokens: int = 1700,
    temperature: float = 0.6,
    top_p: float = 0.95,
    tokenizer: Any = None,
    semaphore: Optional[asyncio.Semaphore] = None,
    num_retries: int = 2,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """Run ``k`` self-solve attempts via T-039 ``n=k`` merged request under hard ``max_tokens <= 1700``."""
    k = int(k_samples)
    if int(max_tokens) > 1700:
        raise AssertionError(
            f"Inbox #4 Constraint 1 requires self-solve max_tokens <= 1700, got {max_tokens}"
        )

    msgs = [{"role": "user", "content": AUTHOR_SOLVE_PROMPT.format(problem=problem)}]
    ok, raw_texts = await _call_openai_n_with_retries(
        client,
        model=model,
        messages=msgs,
        n=k,
        temperature=float(temperature),
        max_tokens=int(max_tokens),
        top_p=float(top_p),
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        semaphore=semaphore,
        num_retries=num_retries,
        sleep_fn=sleep_fn,
    )

    if not ok:
        return {
            "total_attempts": k,
            "failed_attempts": k,
            "complete_attempts": 0,
            "blanked_attempts": 0,
            "correct_attempts": 0,
            "grader_calls": 0,
            "grader_failures": 0,
            "verified_chains": [],
        }

    complete_attempts = 0
    blanked_attempts = 0
    correct_attempts = 0
    grader_calls = 0
    grader_failures = 0
    verified_chains: list[dict[str, Any]] = []

    for idx, raw in enumerate(raw_texts):
        sp = split_teacher_thinking_and_visible(str(raw or ""), assume_thinking=True)
        think_body = str(sp["thinking"] or "").strip()
        vis_clean = str(sp["visible_clean"] or "").strip()
        is_blanked = (
            bool(sp["blanked"])
            or bool(sp["unterminated_think"])
            or (not think_body)
            or (not vis_clean)
        )
        if is_blanked:
            blanked_attempts += 1
            continue
        complete_attempts += 1
        g = await grader.grade(problem, gold_answer, vis_clean)
        used_llm = bool(
            getattr(g, "llm_called", g.get("used_llm", False) if isinstance(g, Mapping) else False)
        )
        tech_fail = bool(
            getattr(
                g, "technical_failure", g.get("tech_failed", False) if isinstance(g, Mapping) else False
            )
        )
        is_ok = bool(
            getattr(g, "correct", g.get("correct", False) if isinstance(g, Mapping) else False)
        )
        if used_llm:
            grader_calls += 1
        if tech_fail:
            grader_failures += 1
        if is_ok:
            correct_attempts += 1
            t_tok = approx_token_count(think_body, tokenizer=tokenizer)
            tot_tok = approx_token_count(str(raw or ""), tokenizer=tokenizer)
            if t_tok <= int(max_tokens):
                verified_chains.append(
                    {
                        "sample_idx": idx,
                        "think_body": think_body,
                        "think_tokens": int(t_tok),
                        "total_tokens": int(tot_tok),
                    }
                )

    return {
        "total_attempts": k,
        "failed_attempts": max(0, k - len(raw_texts)),
        "complete_attempts": complete_attempts,
        "blanked_attempts": blanked_attempts,
        "correct_attempts": correct_attempts,
        "grader_calls": grader_calls,
        "grader_failures": grader_failures,
        "verified_chains": verified_chains,
    }


async def judge_spine_consistency_n3(
    *,
    qwen4_client: Any,
    qwen4_model: str = "qwen4-35b-a3b",
    problem: str,
    chain_4b: str,
    tail_4lines: str,
    turn1_visible: str,
    num_votes: int = 3,
    semaphore: Optional[asyncio.Semaphore] = None,
    num_retries: int = 2,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """Judge via local Qwen4 (``n=3`` merged majority vote) whether 27B ``[Spine]`` follows from ``chain_4b``."""
    n = int(num_votes)
    prompt = SPINE_CONSISTENCY_PROMPT.format(
        problem=problem,
        chain_4b=chain_4b,
        tail_4lines=tail_4lines,
        turn1_visible=turn1_visible,
    )
    ok, raw_texts = await _call_openai_n_with_retries(
        qwen4_client,
        model=qwen4_model,
        messages=[{"role": "user", "content": prompt}],
        n=n,
        temperature=0.0,
        max_tokens=128,
        extra_body=dict(QWEN4_NO_THINKING_EXTRA_BODY),
        semaphore=semaphore,
        num_retries=num_retries,
        sleep_fn=sleep_fn,
    )
    if not ok:
        return {
            "consistent": False,
            "yes_votes": 0,
            "no_votes": 0,
            "parse_failed_votes": 0,
            "total_votes": n,
            "tech_failed_votes": n,
        }

    yes_v = 0
    no_v = 0
    parse_fail = 0
    for txt in raw_texts:
        parsed, _mode = parse_json_with_whitelist_repair(txt)
        val = parsed.get("consistent") if isinstance(parsed, dict) else None
        if isinstance(val, bool):
            if val:
                yes_v += 1
            else:
                no_v += 1
        else:
            parse_fail += 1

    tech_fail = max(0, n - len(raw_texts))
    consistent = yes_v >= (n // 2 + 1)
    return {
        "consistent": bool(consistent),
        "yes_votes": yes_v,
        "no_votes": no_v,
        "parse_failed_votes": parse_fail,
        "total_votes": n,
        "tech_failed_votes": tech_fail,
    }


def _estimate_turn1_target_tokens(
    chain_4b: str,
    tail_4lines: str,
    turn1_visible: str,
    tokenizer: Any = None,
) -> int:
    target = f"<think>\n{chain_4b.strip()}\n{tail_4lines.strip()}\n</think>\n\n{turn1_visible.strip()}<|im_end|>\n"
    return int(approx_token_count(target, tokenizer=tokenizer))


async def splice_and_normalize_v2_dialogue(
    dialogue: Mapping[str, Any],
    *,
    verified_chains: Sequence[Mapping[str, Any]],
    qwen4_client: Any,
    qwen4_model: str = "qwen4-35b-a3b",
    max_turn1_target_tokens: int = 2000,
    turn2plus_max_think_tokens: int = 450,
    consistency_num_votes: int = 3,
    tokenizer: Any = None,
    semaphore: Optional[asyncio.Semaphore] = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """Splice a verified 4B Turn-1 chain onto 27B's Turn-1 status tail & Turn 2+ dialogue.

    Returns dict with ``kept: bool``, ``status: str``, ``dialogue`` (when kept), and call/failure counts.
    """
    if int(max_turn1_target_tokens) > 2048:
        raise AssertionError(
            f"max_turn1_target_tokens must be <= 2048, got {max_turn1_target_tokens}"
        )
    if not verified_chains:
        return {
            "kept": False,
            "status": "discard_no_4b_solve",
            "calls": 0,
            "failures": 0,
            "first_candidate_consistent": False,
        }

    norm = await normalize_dialogue_thinks_async(
        dialogue,
        qwen4_client=qwen4_client,
        qwen4_model=qwen4_model,
        max_think_tokens=int(turn2plus_max_think_tokens),
        tokenizer=tokenizer,
        semaphore=semaphore,
    )
    calls = int(norm["qwen4_calls"])
    failures = int(norm["qwen4_failures"])
    turns = list(norm.get("normalized_turns") or [])
    if not turns:
        return {
            "kept": False,
            "status": "discard_empty_turns",
            "calls": calls,
            "failures": failures,
            "first_candidate_consistent": False,
        }

    t1 = dict(turns[0])
    try:
        tail_4lines, _spine = extract_4line_tail(str(t1["think_body"]))
    except ValueError:
        return {
            "kept": False,
            "status": "discard_missing_tail",
            "calls": calls,
            "failures": failures,
            "first_candidate_consistent": False,
        }

    turn1_visible = str(t1["visible_reply"])
    eligible: list[tuple[int, Mapping[str, Any]]] = []
    for ch in verified_chains:
        c_txt = str(ch["think_body"]).strip()
        if not c_txt:
            continue
        tgt_tok = _estimate_turn1_target_tokens(c_txt, tail_4lines, turn1_visible, tokenizer=tokenizer)
        if tgt_tok <= int(max_turn1_target_tokens):
            eligible.append((tgt_tok, ch))

    if not eligible:
        return {
            "kept": False,
            "status": "discard_turn1_over_budget",
            "calls": calls,
            "failures": failures,
            "first_candidate_consistent": False,
        }

    # Prefer shortest complete verified 4B chain that fits comfortably inside <= 2000 target tokens
    eligible.sort(key=lambda x: (x[0], int(x[1].get("sample_idx", 0))))

    chosen_chain: Optional[str] = None
    chosen_tgt_tok = 0
    first_cand_ok = False
    for cand_idx, (tgt_tok, ch) in enumerate(eligible):
        c_txt = str(ch["think_body"]).strip()
        j = await judge_spine_consistency_n3(
            qwen4_client=qwen4_client,
            qwen4_model=qwen4_model,
            problem=str(dialogue["problem"]),
            chain_4b=c_txt,
            tail_4lines=tail_4lines,
            turn1_visible=turn1_visible,
            num_votes=int(consistency_num_votes),
            semaphore=semaphore,
            sleep_fn=sleep_fn,
        )
        calls += int(j["total_votes"])
        failures += int(j["tech_failed_votes"])
        if cand_idx == 0:
            first_cand_ok = bool(j["consistent"])
        if j["consistent"]:
            chosen_chain = c_txt
            chosen_tgt_tok = int(tgt_tok)
            break

    if chosen_chain is None:
        return {
            "kept": False,
            "status": "discard_spine_inconsistent",
            "calls": calls,
            "failures": failures,
            "first_candidate_consistent": first_cand_ok,
        }

    spliced_t1_think = f"{chosen_chain}\n{tail_4lines}"
    ok_t1, info_t1 = is_causal_think_compliant(
        spliced_t1_think, max_tokens=int(max_turn1_target_tokens), tokenizer=tokenizer
    )
    if not ok_t1:
        return {
            "kept": False,
            "status": "discard_noncompliant_splice",
            "calls": calls,
            "failures": failures,
            "first_candidate_consistent": first_cand_ok,
        }

    t1["think_body"] = spliced_t1_think
    t1["think_tokens"] = int(info_t1.get("tokens", 0))
    t1["turn1_target_tokens"] = chosen_tgt_tok
    t1["spliced_4b_turn1"] = True
    turns[0] = t1

    out_dialogue = dict(norm)
    out_dialogue["normalized_turns"] = turns
    out_dialogue["turn1_think_tokens"] = int(t1["think_tokens"])
    out_dialogue["turn1_target_tokens"] = chosen_tgt_tok
    out_dialogue["turn2plus_think_tokens"] = [int(x.get("think_tokens", 0)) for x in turns[1:]]
    return {
        "kept": True,
        "status": "kept",
        "dialogue": out_dialogue,
        "calls": calls,
        "failures": failures,
        "first_candidate_consistent": first_cand_ok,
    }


def summarize_self_solve_stats(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize k=4 self-solve pass@1 / pass@4 and think token length by bucket (zero plaintext)."""
    def _agg(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n_p = len(sub)
        tot_att = sum(int(r.get("total_attempts", 0)) for r in sub)
        comp_att = sum(int(r.get("complete_attempts", 0)) for r in sub)
        blank_att = sum(int(r.get("blanked_attempts", 0)) for r in sub)
        corr_att = sum(int(r.get("correct_attempts", 0)) for r in sub)
        solved_p = sum(1 for r in sub if len(r.get("verified_chains") or []) > 0)
        v_toks = [
            int(ch["think_tokens"])
            for r in sub
            for ch in (r.get("verified_chains") or [])
        ]
        return {
            "n_problems": n_p,
            "total_attempts": tot_att,
            "complete_attempts": comp_att,
            "blanked_attempts": blank_att,
            "blanked_attempt_rate": (blank_att / tot_att) if tot_att else 0.0,
            "correct_attempts": corr_att,
            "pass_at_1": (corr_att / tot_att) if tot_att else 0.0,
            "solved_problems": solved_p,
            "pass_at_4": (solved_p / n_p) if n_p else 0.0,
            "verified_think_tokens_p50": _pct(v_toks, 0.50),
            "verified_think_tokens_p90": _pct(v_toks, 0.90),
            "verified_think_tokens_max": max(v_toks) if v_toks else None,
        }

    return {
        "all": _agg(rows),
        "easy": _agg([r for r in rows if r.get("difficulty_bucket") == "easy"]),
        "hard_mid": _agg([r for r in rows if r.get("difficulty_bucket") == "hard_mid"]),
    }


async def run_build_sft_v2_async(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer

    run_dir = Path(args.run_dir)
    shm_work_dir = Path(args.shm_work_dir)
    out_dir = run_dir / args.out_subdir
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    sft_v2_dir = shm_work_dir / "sft_data_v2"
    sft_v2_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    synth_jsonl = run_dir / "transcripts" / "train_synth_b1.jsonl"
    assert_no_forbidden_test_paths([run_dir, shm_work_dir, synth_jsonl])
    if not synth_jsonl.is_file():
        raise FileNotFoundError(f"Missing Stage 2 transcripts: {synth_jsonl}")

    # 1. Load clean train pool (for ground-truth answers & difficulty buckets; zero test/val overlap)
    pool, pool_meta = load_clean_train_pool(
        t041_matched_json=DEFAULT_T041_MATCHED_IDS_JSON,
        verify_sha256=True,
    )
    pool_by_sid = {str(p["source_id"]): p for p in pool}

    # 2. Load existing 1,800 Stage 2 dialogues & select Option B (902 dialogues across 574 problems)
    dedup: dict[str, dict[str, Any]] = {}
    with synth_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            k = f"{rec['source_id']}::{rec['dialogue_idx']}"
            dedup[k] = rec

    all_recs = list(dedup.values())
    option_b_recs = [
        r for r in all_recs if evaluate_trajectory_qualification(r, require_pos_delta_transfer=True)
    ]
    option_b_sids = sorted({str(r["source_id"]) for r in option_b_recs})
    missing_answers = [s for s in option_b_sids if s not in pool_by_sid]
    if missing_answers:
        raise KeyError(f"Option-B source_ids missing from clean train pool: {missing_answers[:5]}")

    opt_b_hard_sids = {
        s for s in option_b_sids if str(pool_by_sid[s]["difficulty_bucket"]) == "hard_mid"
    }
    opt_b_easy_sids = {
        s for s in option_b_sids if str(pool_by_sid[s]["difficulty_bucket"]) == "easy"
    }
    sampled_hard_sids = {
        str(r["source_id"])
        for r in all_recs
        if str(r.get("difficulty_bucket")) == "hard_mid"
    }
    print(
        f"[t052_v2_data] loaded_stage2_dialogues={len(all_recs)} "
        f"option_b_dialogues={len(option_b_recs)} option_b_problems={len(option_b_sids)} "
        f"(hard_mid={len(opt_b_hard_sids)}, easy={len(opt_b_easy_sids)})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_4b_model_dir, local_files_only=True, trust_remote_code=False
    )

    solver_bases = [x.strip() for x in args.solver_api_bases.split(",") if x.strip()]
    if not solver_bases:
        raise ValueError("--solver-api-bases must be non-empty")
    solver_clients = [
        AsyncOpenAI(base_url=b, api_key=args.api_key, timeout=300.0, max_retries=0)
        for b in solver_bases
    ]
    qwen4_client = AsyncOpenAI(
        base_url=args.qwen4_api_base, api_key=args.api_key, timeout=300.0, max_retries=0
    )
    qwen4_sem = asyncio.Semaphore(24)
    grader = Qwen4HybridGrader(
        client=qwen4_client,
        model=args.qwen4_model_name,
        semaphore=qwen4_sem,
    )

    # 3. Step A: Same-base Qwen3.5-4B k=4 (max_tokens <= 1700) self-solve on the 574 training problems
    self_solve_ckpt = out_dir / "self_solve_574.jsonl"
    solve_by_sid: dict[str, dict[str, Any]] = {}
    if self_solve_ckpt.is_file():
        with self_solve_ckpt.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if raw:
                    r = json.loads(raw)
                    solve_by_sid[str(r["source_id"])] = r

    pending_sids = [s for s in option_b_sids if s not in solve_by_sid]
    total_calls = sum(
        int(r.get("total_attempts", 0)) + int(r.get("grader_calls", 0))
        for r in solve_by_sid.values()
    )
    total_failures = sum(
        int(r.get("failed_attempts", 0)) + int(r.get("grader_failures", 0))
        for r in solve_by_sid.values()
    )

    solve_sem = asyncio.Semaphore(int(args.concurrency))
    write_lock = asyncio.Lock()

    async def _solve_one(idx: int, sid: str) -> None:
        nonlocal total_calls, total_failures
        p = pool_by_sid[sid]
        async with solve_sem:
            res = await sample_4b_self_solve_k4(
                client=solver_clients[idx % len(solver_clients)],
                model=args.solver_model_name,
                problem=str(p["problem"]),
                gold_answer=str(p["answer"]),
                grader=grader,
                k_samples=int(args.k_samples),
                max_tokens=int(args.max_solve_tokens),
                tokenizer=tokenizer,
            )
            row = {
                "source_id": sid,
                "difficulty_bucket": str(p["difficulty_bucket"]),
                **res,
            }
            async with write_lock:
                solve_by_sid[sid] = row
                total_calls += int(res["total_attempts"]) + int(res["grader_calls"])
                total_failures += int(res["failed_attempts"]) + int(res["grader_failures"])
                fd = os.open(self_solve_ckpt, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done_n = len(solve_by_sid)
                if done_n % 50 == 0 or done_n == len(option_b_sids):
                    print(
                        f"[t052_v2_solve] done={done_n}/{len(option_b_sids)} "
                        f"calls={total_calls} failures={total_failures}",
                        flush=True,
                    )

    await asyncio.gather(*[_solve_one(i, s) for i, s in enumerate(pending_sids)])

    ordered_solve_rows = [solve_by_sid[s] for s in option_b_sids]
    self_solve_stats = summarize_self_solve_stats(ordered_solve_rows)
    print(
        f"[t052_v2_solve] summary all_pass1={self_solve_stats['all']['pass_at_1']:.4f} "
        f"all_pass4={self_solve_stats['all']['pass_at_4']:.4f} "
        f"hard_pass4={self_solve_stats['hard_mid']['pass_at_4']:.4f} "
        f"easy_pass4={self_solve_stats['easy']['pass_at_4']:.4f} "
        f"blank_rate={self_solve_stats['all']['blanked_attempt_rate']:.4f} "
        f"think_p50_p90={self_solve_stats['all']['verified_think_tokens_p50']}/"
        f"{self_solve_stats['all']['verified_think_tokens_p90']}",
        flush=True,
    )

    # 4. Step B: Turn-1 splice + Qwen4 n=3 [Spine] consistency filter + Turn 2+ normalization
    splice_sem = asyncio.Semaphore(int(args.concurrency))
    kept_dialogues: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}
    first_cand_ok_cnt = 0
    tested_consistency_cnt = 0
    splice_done = 0

    async def _splice_one(rec: Mapping[str, Any]) -> None:
        nonlocal total_calls, total_failures, first_cand_ok_cnt, tested_consistency_cnt, splice_done
        sid = str(rec["source_id"])
        chains = list((solve_by_sid.get(sid) or {}).get("verified_chains") or [])
        async with splice_sem:
            res = await splice_and_normalize_v2_dialogue(
                rec,
                verified_chains=chains,
                qwen4_client=qwen4_client,
                qwen4_model=args.qwen4_model_name,
                max_turn1_target_tokens=int(args.max_turn1_target_tokens),
                turn2plus_max_think_tokens=int(args.turn2plus_max_think_tokens),
                consistency_num_votes=3,
                tokenizer=tokenizer,
                semaphore=qwen4_sem,
            )
            async with write_lock:
                total_calls += int(res["calls"])
                total_failures += int(res["failures"])
                st = str(res["status"])
                status_counts[st] = status_counts.get(st, 0) + 1
                if st in ("kept", "discard_spine_inconsistent", "discard_noncompliant_splice"):
                    tested_consistency_cnt += 1
                    if res.get("first_candidate_consistent"):
                        first_cand_ok_cnt += 1
                if res["kept"]:
                    kept_dialogues.append(res["dialogue"])
                splice_done += 1
                if splice_done % 100 == 0 or splice_done == len(option_b_recs):
                    print(
                        f"[t052_v2_splice] done={splice_done}/{len(option_b_recs)} "
                        f"kept={len(kept_dialogues)} calls={total_calls} failures={total_failures}",
                        flush=True,
                    )

    await asyncio.gather(*[_splice_one(r) for r in option_b_recs])

    if not kept_dialogues:
        raise RuntimeError(f"Zero dialogues survived SFT v2 splicing/consistency filter: {status_counts}")

    # Deterministic order for reproducible 95%/5% split
    kept_dialogues.sort(key=lambda d: (str(d["source_id"]), int(d.get("dialogue_idx", 0))))

    teacher_tmpl, teacher_sha = load_author_teacher_prompt_template()
    _, student_sha = load_author_student_prompt_template()
    sft_stats = build_sft_dataset_splits(
        kept_dialogues,
        teacher_prompt_template=teacher_tmpl,
        tokenizer=tokenizer,
        max_seq_length=8192,
        val_problem_ratio=0.05,
        seed=int(args.seed),
        out_dir=sft_v2_dir,
    )

    kept_sids = {str(d["source_id"]) for d in kept_dialogues}
    kept_hard_sids = kept_sids & opt_b_hard_sids
    kept_easy_sids = kept_sids & opt_b_easy_sids
    n_in = len(option_b_recs)
    n_kept = len(kept_dialogues)
    discard_rate = (n_in - n_kept) / float(n_in) if n_in else 0.0

    t1_think_toks = [int(d["turn1_think_tokens"]) for d in kept_dialogues]
    t1_tgt_toks = [int(d["turn1_target_tokens"]) for d in kept_dialogues]
    t2p_think_toks = [
        int(x) for d in kept_dialogues for x in (d.get("turn2plus_think_tokens") or [])
    ]

    summary = {
        "stage": "stage3_v2_data",
        "base_model_dir": str(args.base_4b_model_dir),
        "pool_meta": pool_meta,
        "self_solve_config": {
            "k_samples": int(args.k_samples),
            "max_solve_tokens": int(args.max_solve_tokens),
            "max_turn1_target_tokens": int(args.max_turn1_target_tokens),
            "turn2plus_max_think_tokens": int(args.turn2plus_max_think_tokens),
            "consistency_num_votes": 3,
        },
        "self_solve_574": self_solve_stats,
        "splicing_filter": {
            "input_option_b_dialogues": n_in,
            "input_option_b_problems": len(option_b_sids),
            "input_option_b_hard_mid_problems": len(opt_b_hard_sids),
            "input_option_b_easy_problems": len(opt_b_easy_sids),
            "sampled_stage2_hard_mid_problems": len(sampled_hard_sids),
            "kept_dialogues": n_kept,
            "discarded_dialogues": n_in - n_kept,
            "discard_rate": discard_rate,
            "status_counts": dict(sorted(status_counts.items())),
            "tested_consistency_dialogues": tested_consistency_cnt,
            "first_candidate_consistency_rate": (
                first_cand_ok_cnt / float(tested_consistency_cnt)
                if tested_consistency_cnt
                else 0.0
            ),
            "any_candidate_consistency_rate": (
                n_kept / float(tested_consistency_cnt) if tested_consistency_cnt else 0.0
            ),
            "kept_unique_problems": len(kept_sids),
            "kept_hard_mid_problems": len(kept_hard_sids),
            "kept_easy_problems": len(kept_easy_sids),
            "kept_hard_mid_cov_of_option_b": (
                len(kept_hard_sids) / float(len(opt_b_hard_sids)) if opt_b_hard_sids else 0.0
            ),
            "kept_hard_mid_cov_of_stage2_585": (
                len(kept_hard_sids) / float(len(sampled_hard_sids)) if sampled_hard_sids else 0.0
            ),
            "kept_easy_cov_of_option_b": (
                len(kept_easy_sids) / float(len(opt_b_easy_sids)) if opt_b_easy_sids else 0.0
            ),
            "turn1_think_tokens_p50": _pct(t1_think_toks, 0.50),
            "turn1_think_tokens_p90": _pct(t1_think_toks, 0.90),
            "turn1_think_tokens_max": max(t1_think_toks) if t1_think_toks else None,
            "turn1_target_tokens_p50": _pct(t1_tgt_toks, 0.50),
            "turn1_target_tokens_p90": _pct(t1_tgt_toks, 0.90),
            "turn1_target_tokens_max": max(t1_tgt_toks) if t1_tgt_toks else None,
            "turn2plus_think_tokens_p50": _pct(t2p_think_toks, 0.50),
            "turn2plus_think_tokens_p90": _pct(t2p_think_toks, 0.90),
            "turn2plus_think_tokens_max": max(t2p_think_toks) if t2p_think_toks else None,
        },
        "teacher_prompt_sha256": teacher_sha,
        "student_prompt_sha256": student_sha,
        "sft_data_dir": str(sft_v2_dir),
        "sft_stats": sft_stats,
        "calls": total_calls,
        "failures": total_failures,
        "fail_rate": (total_failures / float(total_calls)) if total_calls else 0.0,
    }

    sum_path = out_dir / "sft_v2_data_summary.json"
    fd = os.open(sum_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("v2_data_status: SFT_V2_DATA_DONE")
    print(f"v2_data_calls: {total_calls}")
    print(f"v2_data_failures: {total_failures}")
    print(f"v2_self_solve_pass1_all: {self_solve_stats['all']['pass_at_1']:.4f}")
    print(f"v2_self_solve_pass4_all: {self_solve_stats['all']['pass_at_4']:.4f}")
    print(f"v2_self_solve_pass4_hard: {self_solve_stats['hard_mid']['pass_at_4']:.4f}")
    print(f"v2_self_solve_pass4_easy: {self_solve_stats['easy']['pass_at_4']:.4f}")
    print(f"v2_splice_kept_dialogues: {n_kept}/{n_in}")
    print(f"v2_splice_discard_rate: {discard_rate:.4f}")
    print(
        f"v2_splice_hard_cov_optb: {len(kept_hard_sids)}/{len(opt_b_hard_sids)} "
        f"({summary['splicing_filter']['kept_hard_mid_cov_of_option_b']:.4f})"
    )
    print(
        f"v2_turn1_target_p50_p90_max: "
        f"{summary['splicing_filter']['turn1_target_tokens_p50']}/"
        f"{summary['splicing_filter']['turn1_target_tokens_p90']}/"
        f"{summary['splicing_filter']['turn1_target_tokens_max']}"
    )
    print(f"v2_sft_train_turns: {sft_stats['n_train_turns']}")
    print(f"v2_sft_val_turns: {sft_stats['n_val_turns']}")
    print(f"v2_sft_truncation_count: {sft_stats['truncation_count']}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-052 Stage 3 v2 SFT Data Builder (Zero 27B Re-Synthesis)")
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--shm-work-dir", type=str, required=True)
    ap.add_argument("--out-subdir", type=str, default="stage3_v2_qwen35")
    ap.add_argument("--base-4b-model-dir", type=str, required=True)
    ap.add_argument("--solver-api-bases", type=str, required=True)
    ap.add_argument("--solver-model-name", type=str, default="base-4b")
    ap.add_argument("--qwen4-api-base", type=str, required=True)
    ap.add_argument("--qwen4-model-name", type=str, default="qwen4-35b-a3b")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--k-samples", type=int, default=4)
    ap.add_argument("--max-solve-tokens", type=int, default=1700)
    ap.add_argument("--max-turn1-target-tokens", type=int, default=2000)
    ap.add_argument("--turn2plus-max-think-tokens", type=int, default=450)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    return asyncio.run(run_build_sft_v2_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
