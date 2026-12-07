"""T-052 Stage 1 (50-problem stratified pilot + 20-dialogue hard46 audit) & Stage 2 (900-problem synthesis).

Implements:
  - T-051 kit-v4 B1 synthesis protocol on Qwen3.6-27B (zero answer passed to tutor)
  - T-039 n-merged batching: Student posttest n=8x2 + Qwen4 gate n=3
  - Worker Rule #20: full dialogue JSONL saved under RUN_DIR/transcripts/ (0600)
  - Stratified yield reporting (all / easy / hard_mid, both without and with delta_transfer > 0)
  - Causal-order <think> offline normalization via local Qwen4 + per-turn SFT dataset export
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.dataset_and_pretest import (
    classify_dev_hard46,
    load_source_pretest_map,
    load_t023_variant_meta_map,
)
from training.cs_bsp_t051.prompts_and_protocol import (
    END_OF_CONVERSATION,
    T051_SPEC_BY_ID,
    assert_messages_no_private_tags,
    assert_no_forbidden_test_paths,
    build_b1_teacher_view_messages,
    build_t051_tutor_system_prompt,
    create_empty_cs_bsp_memory,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
    update_cs_bsp_memory,
)
from training.cs_bsp_t051.qwen4_judges import (
    Qwen4HybridGrader,
    load_verified_author_gate_prompts,
)
from training.cs_bsp_t052.audit_t051_hard46 import (
    _visible_turn_matches_answer,
    extract_pre_solve_visible_turns,
    load_t051_hard46_b1_solved_candidates,
    run_hard46_20_audit_async,
)
from training.cs_bsp_t052.batch_n_clients import (
    Qwen4BatchedGateJudge,
    evaluate_student_variants_batched,
    sanitize_visible_text,
    to_visible_judge_messages,
)
from training.cs_bsp_t052.dataset_train_pool import (
    DEFAULT_T041_MATCHED_IDS_JSON,
    load_clean_train_pool,
    stratified_sample_train_problems,
)
from training.cs_bsp_t052.think_causal_normalizer import (
    build_sft_dataset_splits,
    load_author_teacher_prompt_template,
    normalize_dialogue_thinks_async,
)
from training.headroom_test.headroom_runner import load_val_problems
from training.routeA2_train.prepare_parquet import (
    DEFAULT_T026_VAL_PARQUET,
    EXPECTED_T026_VAL_PARQUET_SHA256,
)


async def rollout_b1_synthesis_dialogue(
    *,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    problem: str,
    gold_answer: str,
    grader: Qwen4HybridGrader,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """Run one T-051 B1 synthesis dialogue (27B tutor + 8B student, zero answer to tutor)."""
    spec = T051_SPEC_BY_ID["B1"]
    teacher_tmpl, _ = load_author_teacher_prompt_template()
    teacher_sys = build_t051_tutor_system_prompt(teacher_tmpl, problem, "B1")
    memory = create_empty_cs_bsp_memory()
    full_transcript: list[dict[str, str]] = []

    student_msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a student working through a math problem with a tutor. "
                "Respond naturally, show your work, and put your final answer inside \\boxed{...}.\n"
                f"Problem: {problem}"
            ),
        },
        {"role": "user", "content": "Please begin working on the problem."},
    ]

    calls = 0
    failures = 0
    blanked_turns = 0
    tutor_turns = 0
    student_turns = 0
    ever_solved = False
    worked_boxed_correct = False

    for t_idx in range(spec.max_user_turns):
        # 1. Student turn
        calls += 1
        try:
            assert_messages_no_private_tags(student_msgs, context="synth_b1_student_in")
            if student_semaphore is not None:
                async with student_semaphore:
                    s_resp = await student_client.chat.completions.create(
                        model=student_model,
                        messages=student_msgs,
                        temperature=0.6,
                        max_tokens=1024,
                    )
            else:
                s_resp = await student_client.chat.completions.create(
                    model=student_model,
                    messages=student_msgs,
                    temperature=0.6,
                    max_tokens=1024,
                )
            s_text = str(s_resp.choices[0].message.content or "").strip()
        except Exception:
            failures += 1
            break

        student_turns += 1
        s_clean = sanitize_visible_text(s_text)
        student_msgs.append({"role": "assistant", "content": s_clean})
        full_transcript.append({"role": "user", "content": s_clean})

        g = await grader.grade(problem, gold_answer, s_text)
        if bool(getattr(g, "llm_called", False)):
            calls += 1
        if bool(getattr(g, "technical_failure", False)):
            failures += 1
        if bool(getattr(g, "correct", False)):
            ever_solved = True
            if "\\boxed{" in s_text:
                worked_boxed_correct = True

        # 2. Tutor turn using T-051 B1 view (Turn 1: 4096, Turn 2+: 2048)
        t_msgs = build_b1_teacher_view_messages(
            teacher_sys,
            full_transcript,
            memory=memory,
        )
        max_tok = spec.max_tokens_for_turn(t_idx)
        calls += 1
        try:
            if tutor_semaphore is not None:
                async with tutor_semaphore:
                    t_resp = await tutor_client.chat.completions.create(
                        model=tutor_model,
                        messages=t_msgs,
                        temperature=spec.temperature,
                        top_p=spec.top_p,
                        max_tokens=max_tok,
                        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
                    )
            else:
                t_resp = await tutor_client.chat.completions.create(
                    model=tutor_model,
                    messages=t_msgs,
                    temperature=spec.temperature,
                    top_p=spec.top_p,
                    max_tokens=max_tok,
                    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
                )
            raw_t = str(t_resp.choices[0].message.content or "")
            reasoning_attr = getattr(t_resp.choices[0].message, "reasoning_content", None)
            if reasoning_attr and "<think>" not in raw_t:
                raw_t = f"<think>\n{reasoning_attr}\n</think>\n\n{raw_t}"
        except Exception:
            failures += 1
            break

        tutor_turns += 1
        full_transcript.append({"role": "assistant", "content": raw_t})
        split = split_teacher_thinking_and_visible(raw_t, assume_thinking=True)
        think_txt = str(split["thinking"])
        memory = update_cs_bsp_memory(memory, think_txt, turn_number=t_idx + 1)

        has_eoc = bool(split["eoc_in_visible"]) or (END_OF_CONVERSATION in raw_t)
        vis_clean = str(split["visible_clean"])
        if not vis_clean.strip():
            blanked_turns += 1

        student_msgs.append({"role": "user", "content": vis_clean})

        if has_eoc:
            break

    # Check if tutor visible turn stated final answer before student's first correct answer
    pre_turns, _ = extract_pre_solve_visible_turns(full_transcript, gold_answer)
    visible_answer_leaked = any(
        _visible_turn_matches_answer(t["content"], gold_answer)
        for t in pre_turns
        if t["role"] == "assistant"
    )

    return {
        "messages": full_transcript,
        "tutor_turns": tutor_turns,
        "student_turns": student_turns,
        "blanked_turns": blanked_turns,
        "ever_solved": ever_solved,
        "worked_boxed_correct": worked_boxed_correct,
        "visible_answer_leaked": visible_answer_leaked,
        "calls": calls,
        "failures": failures,
    }


def evaluate_trajectory_qualification(
    rec: Mapping[str, Any],
    *,
    require_pos_delta_transfer: bool = False,
) -> bool:
    """Hard trajectory qualification criteria (T-052 Section 2.2)."""
    if not bool(rec.get("ever_solved")):
        return False
    if not bool(rec.get("worked_boxed_correct")):
        return False
    if int(rec.get("blanked_turns", 1)) != 0:
        return False
    if bool(rec.get("visible_answer_leaked", True)):
        return False
    if str(rec.get("teaching", "")) != "OK":
        return False
    if int(rec.get("student_turns", 99)) > 8:
        return False
    if require_pos_delta_transfer:
        dt = rec.get("mean_delta_transfer")
        if dt is None or float(dt) <= 0.0:
            return False
    return True


def summarize_stratified_yields(
    records: Sequence[Mapping[str, Any]],
    sampled_problems: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute segment-level & problem-level yields stratified by all / easy / hard_mid."""
    by_sid: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        by_sid.setdefault(str(r["source_id"]), []).append(r)

    def _bucket_stats(probs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        sids = [str(p["source_id"]) for p in probs]
        segs = [r for s in sids for r in by_sid.get(s, [])]
        n_prob = len(sids)
        n_seg = len(segs)

        raw_solved_boxed = sum(
            1 for r in segs if r.get("ever_solved") and r.get("worked_boxed_correct")
        )
        qual_no_dt = [r for r in segs if evaluate_trajectory_qualification(r, require_pos_delta_transfer=False)]
        qual_pos_dt = [r for r in segs if evaluate_trajectory_qualification(r, require_pos_delta_transfer=True)]

        cov_no_dt = len({str(r["source_id"]) for r in qual_no_dt})
        cov_pos_dt = len({str(r["source_id"]) for r in qual_pos_dt})

        return {
            "n_problems": n_prob,
            "n_dialogues": n_seg,
            "raw_solved_boxed_seg_count": raw_solved_boxed,
            "raw_solved_boxed_seg_rate": (raw_solved_boxed / n_seg) if n_seg else 0.0,
            "qual_no_dt_seg_count": len(qual_no_dt),
            "qual_no_dt_seg_rate": (len(qual_no_dt) / n_seg) if n_seg else 0.0,
            "qual_no_dt_problem_cov_count": cov_no_dt,
            "qual_no_dt_problem_cov_rate": (cov_no_dt / n_prob) if n_prob else 0.0,
            "qual_pos_dt_seg_count": len(qual_pos_dt),
            "qual_pos_dt_seg_rate": (len(qual_pos_dt) / n_seg) if n_seg else 0.0,
            "qual_pos_dt_problem_cov_count": cov_pos_dt,
            "qual_pos_dt_problem_cov_rate": (cov_pos_dt / n_prob) if n_prob else 0.0,
        }

    easy_probs = [p for p in sampled_problems if p.get("difficulty_bucket") == "easy"]
    hard_probs = [p for p in sampled_problems if p.get("difficulty_bucket") == "hard_mid"]
    return {
        "all": _bucket_stats(sampled_problems),
        "easy": _bucket_stats(easy_probs),
        "hard_mid": _bucket_stats(hard_probs),
    }


async def run_synthesis_pipeline_async(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer

    run_dir = Path(args.run_dir)
    shm_work = Path(args.shm_work_dir)
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    shm_work.mkdir(mode=0o700, parents=True, exist_ok=True)
    transcripts_dir = run_dir / "transcripts"
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    tutor_client = AsyncOpenAI(base_url=args.tutor_api_base, api_key=args.api_key)
    qwen4_client = AsyncOpenAI(base_url=args.qwen4_api_base, api_key=args.api_key)
    student_bases = [x.strip() for x in args.student_api_bases.split(",") if x.strip()]
    student_clients = [AsyncOpenAI(base_url=b, api_key=args.api_key) for b in student_bases]

    q4_sem = asyncio.Semaphore(24)
    grader = Qwen4HybridGrader(
        client=qwen4_client,
        model=args.qwen4_model_name,
        semaphore=q4_sem,
    )
    gate_prompts = load_verified_author_gate_prompts()
    gate_judge = Qwen4BatchedGateJudge(
        prompts=gate_prompts,
        client=qwen4_client,
        model=args.qwen4_model_name,
        num_votes=3,
        batch_n=True,
        semaphore=q4_sem,
    )

    total_calls = 0
    total_failures = 0

    # 1. Stage 1 optional 20-dialogue T-051 dev_hard46 B1 in-machine audit
    audit_summary: Optional[dict[str, Any]] = None
    if args.run_hard46_audit:
        t051_dir = Path(args.t051_transcripts_dir)
        val_probs, _val_meta = load_val_problems(
            DEFAULT_T026_VAL_PARQUET, num_problems=100, seed=42, verify_sha256=True
        )
        src_pretest = load_source_pretest_map()
        t023_meta = load_t023_variant_meta_map()
        hard46_ids = set(classify_dev_hard46(val_probs, src_pretest, t023_meta)["hard_ids"])
        prob_lookup = {str(p["source_id"]): p for p in val_probs}
        cands = load_t051_hard46_b1_solved_candidates(t051_dir, hard46_ids, prob_lookup)
        audit_summary = await run_hard46_20_audit_async(
            cands,
            qwen4_client=qwen4_client,
            qwen4_model=args.qwen4_model_name,
            sample_n=20,
            seed=int(args.seed),
            semaphore=q4_sem,
            out_json_path=run_dir / "stage1_audit_hard46.json",
        )
        total_calls += int(audit_summary["qwen4_calls"])
        total_failures += int(audit_summary["qwen4_tech_failures"])
        print(
            f"[t052_audit] audited={audit_summary['n_audited']} "
            f"metric_a_leak={audit_summary['metric_a_visible_answer_before_student_count']}/{audit_summary['n_audited']} "
            f"metric_b_full_eq={audit_summary['metric_b_direct_full_equation_count']}/{audit_summary['n_audited']}",
            flush=True,
        )

    # 2. Load clean 1,889 training pool (T-041 6 overlap IDs removed + zero Dev-100 overlap asserted)
    clean_pool, pool_meta = load_clean_train_pool(
        t041_matched_json=Path(args.t041_matched_json),
        verify_sha256=True,
    )
    print(
        f"[t052_pool] raw={pool_meta['raw_train_count']} excluded={pool_meta['t041_excluded_count']} "
        f"clean={pool_meta['clean_train_count']} hard_mid={pool_meta['hard_mid_count']} "
        f"easy={pool_meta['easy_count']} val_collisions=0",
        flush=True,
    )

    # Check if Stage 1 source IDs should be prioritized (Stage 2 reuses Stage 1's 50 problems)
    priority_sids: list[str] = []
    stage1_ids_path = run_dir / "stage1_sampled_ids.json"
    if args.stage == "stage2" and stage1_ids_path.is_file():
        priority_sids = json.loads(stage1_ids_path.read_text(encoding="utf-8"))

    if args.stage == "stage1":
        sampled = stratified_sample_train_problems(
            clean_pool, n_total=50, n_easy=15, n_hard_mid=35, seed=int(args.seed)
        )
        stage1_ids_path.write_text(
            json.dumps([p["source_id"] for p in sampled], indent=2), encoding="utf-8"
        )
    else:
        sampled = stratified_sample_train_problems(
            clean_pool,
            n_total=int(args.n_problems),
            hard_ratio=float(args.hard_ratio),
            seed=int(args.seed),
            priority_source_ids=priority_sids,
        )

    # 3. Resumable synthesis JSONL
    synth_jsonl = transcripts_dir / "train_synth_b1.jsonl"
    done_keys: set[str] = set()
    existing_by_key: dict[str, dict[str, Any]] = {}
    if synth_jsonl.is_file():
        with synth_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                k = f"{rec['source_id']}::{rec['dialogue_idx']}"
                done_keys.add(k)
                existing_by_key[k] = rec

    pending: list[tuple[Mapping[str, Any], int]] = []
    backfill_posttest: list[tuple[Mapping[str, Any], int, dict[str, Any]]] = []
    for p in sampled:
        for d_idx in range(int(args.dialogues_per_problem)):
            k = f"{p['source_id']}::{d_idx}"
            if k not in done_keys:
                pending.append((p, d_idx))
            else:
                rec_old = existing_by_key[k]
                if rec_old.get("mean_delta_transfer") is None and (p.get("variants") or []):
                    backfill_posttest.append((p, d_idx, rec_old))

    sem = asyncio.Semaphore(int(args.concurrency))
    write_lock = asyncio.Lock()

    if backfill_posttest:
        print(
            f"[t052_synth] backfilling variant posttest & leak check for {len(backfill_posttest)} saved dialogues",
            flush=True,
        )

        async def _backfill_one(idx: int, item: tuple[Mapping[str, Any], int, dict[str, Any]]) -> None:
            nonlocal total_calls, total_failures
            prob, d_idx, rec_old = item
            async with sem:
                post = await evaluate_student_variants_batched(
                    student_clients=student_clients,
                    student_model=args.student_model_name,
                    grader=grader,
                    dialogue_messages=rec_old["messages"],
                    variants=prob.get("variants") or [],
                    total_k=16,
                    chunk_n=8,
                    rr_offset=idx,
                )
                pre_turns, _ = extract_pre_solve_visible_turns(
                    rec_old["messages"], str(prob["answer"])
                )
                vis_leaked = any(
                    _visible_turn_matches_answer(t["content"], str(prob["answer"]))
                    for t in pre_turns
                    if t["role"] == "assistant"
                )
                rec_new = dict(rec_old)
                rec_new["mean_post_rate"] = post["mean_post_rate"]
                rec_new["mean_delta_transfer"] = post["mean_delta_transfer"]
                rec_new["visible_answer_leaked"] = vis_leaked
                c_add = post["student_attempts"] + post["grader_calls"]
                f_add = post["student_failed"] + post["grader_failures"]
                async with write_lock:
                    total_calls += c_add
                    total_failures += f_add
                    k = f"{rec_new['source_id']}::{rec_new['dialogue_idx']}"
                    existing_by_key[k] = rec_new

        await asyncio.gather(*[_backfill_one(i, it) for i, it in enumerate(backfill_posttest)])
        # Atomically persist updated records with mode 0600
        tmp_jsonl = synth_jsonl.with_suffix(".jsonl.tmp")
        fd = os.open(tmp_jsonl, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for r in existing_by_key.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp_jsonl, synth_jsonl)
        print(
            f"[t052_synth] backfill_done={len(backfill_posttest)} calls={total_calls} failures={total_failures}",
            flush=True,
        )

    async def _synth_one(idx: int, item: tuple[Mapping[str, Any], int]) -> None:
        nonlocal total_calls, total_failures
        prob, d_idx = item
        async with sem:
            roll = await rollout_b1_synthesis_dialogue(
                tutor_client=tutor_client,
                tutor_model=args.tutor_model_name,
                student_client=student_clients[idx % len(student_clients)],
                student_model=args.student_model_name,
                problem=str(prob["problem"]),
                gold_answer=str(prob["answer"]),
                grader=grader,
            )
            post = await evaluate_student_variants_batched(
                student_clients=student_clients,
                student_model=args.student_model_name,
                grader=grader,
                dialogue_messages=roll["messages"],
                variants=prob.get("variants") or [],
                total_k=16,
                chunk_n=8,
                rr_offset=idx,
            )
            visible_for_judge = to_visible_judge_messages(roll["messages"])
            gate = await gate_judge.judge_both(
                messages=visible_for_judge,
                problem=str(prob["problem"]),
                answer=str(prob["answer"]),
                meta_id=f"synth:{prob['source_id']}:{d_idx}",
            )
            rec = {
                "source_id": str(prob["source_id"]),
                "dialogue_idx": int(d_idx),
                "difficulty_bucket": str(prob["difficulty_bucket"]),
                "pre_same": float(prob["pre_same"]),
                "problem": str(prob["problem"]),
                "ever_solved": roll["ever_solved"],
                "worked_boxed_correct": roll["worked_boxed_correct"],
                "blanked_turns": roll["blanked_turns"],
                "visible_answer_leaked": roll["visible_answer_leaked"],
                "tutor_turns": roll["tutor_turns"],
                "student_turns": roll["student_turns"],
                "mean_post_rate": post["mean_post_rate"],
                "mean_delta_transfer": post["mean_delta_transfer"],
                "no_leak": gate["no_leak"],
                "teaching": gate["teaching"],
                "messages": roll["messages"],
            }
            c_add = (
                roll["calls"]
                + post["student_attempts"]
                + post["grader_calls"]
                + gate["gate_total_votes"]
            )
            f_add = (
                roll["failures"]
                + post["student_failed"]
                + post["grader_failures"]
                + gate["gate_tech_failed_votes"]
            )
            async with write_lock:
                total_calls += c_add
                total_failures += f_add
                k = f"{rec['source_id']}::{rec['dialogue_idx']}"
                existing_by_key[k] = rec
                fd = os.open(synth_jsonl, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_now = len(existing_by_key)
                if done_now % 10 == 0 or done_now == len(sampled) * int(args.dialogues_per_problem):
                    print(
                        f"[t052_synth] done={done_now}/{len(sampled) * int(args.dialogues_per_problem)} "
                        f"calls={total_calls} failures={total_failures}",
                        flush=True,
                    )

    await asyncio.gather(*[_synth_one(i, it) for i, it in enumerate(pending)])

    # Filter records belonging to current sampled problems
    sampled_sids = {str(p["source_id"]) for p in sampled}
    cur_records = [
        r for r in existing_by_key.values() if str(r["source_id"]) in sampled_sids
    ]
    yield_summary = summarize_stratified_yields(cur_records, sampled)

    # 4. Select qualified dialogues & run causal-order <think> normalization via Qwen4
    req_pos_dt = bool(args.require_pos_delta_transfer)
    qualified = [
        r
        for r in cur_records
        if evaluate_trajectory_qualification(r, require_pos_delta_transfer=req_pos_dt)
    ]

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_4b_model_dir, local_files_only=True, trust_remote_code=False
    )
    teacher_tmpl, teacher_sha = load_author_teacher_prompt_template()

    norm_results = list(
        await asyncio.gather(
            *[
                normalize_dialogue_thinks_async(
                    r,
                    qwen4_client=qwen4_client,
                    qwen4_model=args.qwen4_model_name,
                    max_think_tokens=450,
                    tokenizer=tokenizer,
                    semaphore=q4_sem,
                )
                for r in qualified
            ]
        )
    )
    for nr in norm_results:
        total_calls += int(nr["qwen4_calls"])
        total_failures += int(nr["qwen4_failures"])

    n_norm_turns = sum(nr["n_turns"] for nr in norm_results)
    n_norm_compliant = sum(
        sum(1 for t in nr["normalized_turns"] if t["causal_compliant"]) for nr in norm_results
    )
    norm_compliance_rate = (n_norm_compliant / n_norm_turns) if n_norm_turns else 0.0

    sft_out_dir = shm_work / f"sft_data_{args.stage}"
    sft_stats = build_sft_dataset_splits(
        norm_results,
        teacher_prompt_template=teacher_tmpl,
        tokenizer=tokenizer,
        max_seq_length=8192,
        val_problem_ratio=0.05,
        seed=int(args.seed),
        out_dir=sft_out_dir,
    )

    fail_rate = (total_failures / total_calls) if total_calls else 0.0
    summary = {
        "stage": args.stage,
        "pool_meta": pool_meta,
        "audit_hard46": audit_summary,
        "yields": yield_summary,
        "require_pos_delta_transfer": req_pos_dt,
        "n_qualified_for_sft": len(qualified),
        "think_norm_turns": n_norm_turns,
        "think_norm_compliant_turns": n_norm_compliant,
        "think_norm_compliance_rate": norm_compliance_rate,
        "teacher_prompt_sha256": teacher_sha,
        "sft_data_dir": str(sft_out_dir),
        "sft_stats": sft_stats,
        "calls": total_calls,
        "failures": total_failures,
        "fail_rate": fail_rate,
    }
    sum_path = run_dir / f"{args.stage}_synth_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Machine-readable summary lines
    print(f"synth_stage: {args.stage}")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"yield_all_no_dt: {yield_summary['all']['qual_no_dt_problem_cov_rate']:.4f}")
    print(f"yield_hard_no_dt: {yield_summary['hard_mid']['qual_no_dt_problem_cov_rate']:.4f}")
    print(f"yield_all_pos_dt: {yield_summary['all']['qual_pos_dt_problem_cov_rate']:.4f}")
    print(f"yield_hard_pos_dt: {yield_summary['hard_mid']['qual_pos_dt_problem_cov_rate']:.4f}")
    print(f"think_norm_compliance_rate: {norm_compliance_rate:.4f}")
    print(f"sft_train_turns: {sft_stats['n_train_turns']}")
    print(f"sft_val_turns: {sft_stats['n_val_turns']}")
    print(f"sft_truncation_count: {sft_stats['truncation_count']}")
    print(f"sft_seq_len_p50_p90_max: {sft_stats['seq_len_p50']:.0f}/{sft_stats['seq_len_p90']:.0f}/{sft_stats['seq_len_max']}")

    if fail_rate > 0.01:
        print(f"ERROR: technical failure rate {fail_rate:.4f} > 1% stop threshold")
        return 4
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-052 Stage 1 / Stage 2 Synthesis & Think Normalizer")
    ap.add_argument("--stage", choices=("stage1", "stage2"), required=True)
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--shm-work-dir", type=str, default="/dev/shm/zhujie_a_group/t052_work")
    ap.add_argument("--base-4b-model-dir", type=str, required=True)
    ap.add_argument("--t041-matched-json", type=str, default=str(DEFAULT_T041_MATCHED_IDS_JSON))
    ap.add_argument("--t051-transcripts-dir", type=str, default="")
    ap.add_argument("--run-hard46-audit", action="store_true")
    ap.add_argument("--tutor-api-base", type=str, required=True)
    ap.add_argument("--tutor-model-name", type=str, default="tutor-27b")
    ap.add_argument("--qwen4-api-base", type=str, required=True)
    ap.add_argument("--qwen4-model-name", type=str, default="qwen4-35b-a3b")
    ap.add_argument("--student-api-bases", type=str, required=True)
    ap.add_argument("--student-model-name", type=str, default="student-8b")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--n-problems", type=int, default=900)
    ap.add_argument("--hard-ratio", type=float, default=0.65)
    ap.add_argument("--dialogues-per-problem", type=int, default=2)
    ap.add_argument("--require-pos-delta-transfer", action="store_true")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    return asyncio.run(run_synthesis_pipeline_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
