"""Pro 5000 Stage 1 runner for T-051: CS-BSP Dev-100 three-arm interleaved probe.

Stages executed inside a single command (via run_stage1.sh):
  1. Preflight: verify 8 idle GPUs, frozen grading packages (math-verify==0.8.0,
     latex2sympy2-extended==1.10.2), local weights in /dev/shm, prompt SHA-256s,
     C3p/SWp/B1 byte parity, and Dev-100 + dev_hard46 (46 hard problems).
  2. Same-judge bf16 pretest: Llama-3.1-8B-Instruct (4x GPU 4-7) + Qwen4HybridGrader
     (GPU 2-3), 16 samples per item across all ~268 dev self-built & author items
     (resumable pretest_ckpt.jsonl), report correlation vs T-023 old pretest.
  3. 5-problem 3-arm automatic smoke hard gate (15 dialogues):
     - tech_failures == 0
     - student/judge <think> & protocol tag leaks == 0
     - B1 blanked_teacher_turn_rate <= 10% AND phase_tag_parse_rate >= 80%
     - self-built & author posttests valid, Qwen4 gate n_missing == 0
     If ANY check fails, stops immediately with rc=2 so run_stage1.sh releases all 8 GPUs.
  4. Full Dev-100 interleaved run (100 problems x 4 dialogues x 3 arms = 1,200 dialogues,
     resumable checkpoint, 0600 transcripts in transcripts/{C3p,SWp,B1}.jsonl),
     16 posttest attempts PER variant (omit_teacher_turns=True), Qwen4 gates + 5-field judge,
     Tables 1-4 summary (10,000 cluster bootstrap draws, seed=42), fixed machine receipt.

Privacy guarantee:
    Never prints or writes problem text, reference answers, dialogue text, or
    judge reasoning to stdout, stderr, checkpoints, or summaries.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.cs_bsp_t051.analysis_t051 import (
    compute_per_tier_gw_groups,
    compute_t051_teacher_and_student_tokens,
    compute_uniform_worked_solution_fields,
    summarize_t051_results,
)
from training.cs_bsp_t051.dataset_and_pretest import (
    apply_t051_pretest_weights,
    build_t051_pretest_items,
    load_t051_dev100_dataset,
)
from training.cs_bsp_t051.prompts_and_protocol import (
    T051_CONDITIONS,
    T051_FULL_DIALOGUES_PER_PROBLEM,
    T051_SMOKE_DIALOGUES_PER_PROBLEM,
    T051_SPEC_BY_ID,
    T051ConditionSpec,
    assert_messages_no_private_tags,
    assert_no_forbidden_test_paths,
    assert_no_private_tags,
    build_b1_teacher_view_messages,
    build_t051_tutor_system_prompt,
    create_empty_cs_bsp_memory,
    extract_b1_dialogue_protocol_stats,
    render_qwen36_chat_template,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
    update_cs_bsp_memory,
    verify_t051_prompt_parity,
)
from training.cs_bsp_t051.qwen4_judges import (
    Qwen4FiveFieldJudge,
    Qwen4GateJudge,
    Qwen4HybridGrader,
    load_verified_author_gate_prompts,
)
from training.headroom_test.analysis import _percentile
from training.headroom_test.headroom_runner import collect_transcript_stats
from training.routeA_reward.hybrid_grader import AsyncAdaptiveWindow
from training.routeA_reward.simple_reward import SimpleVariant, wnorm_normalized_gain
from training.routeA_reward.stage2_dev_sim import (
    DEFAULT_BASE,
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_OPENING_TEMPLATE,
    resolve_local_model,
    select_free_gpus,
    snapshot_gpus,
    verify_model_dir,
    verify_packages,
    write_json_atomic,
)
from training.routeA2_train.stage2_dev_sim import run_simple_posttest_recorded
from training.schema_grounded.probe_runner import compute_wnorm_and_author_from_posttests
from training.schema_grounded.shard_worker import append_jsonl_line
from training.t049_test_sw.pretest import (
    PRETEST_K_SAMPLES,
    run_bf16_pretest_async,
    summarize_pretest_vs_old,
)

TECH_FAIL_LIMIT: float = 0.01
TECH_FAIL_MIN_CALLS: int = 100
POSTTEST_ATTEMPTS_PER_VARIANT: int = 16


def _check_8_free_gpus() -> list[int]:
    first = snapshot_gpus()
    time.sleep(2)
    second = snapshot_gpus()
    return select_free_gpus(first, second)


def _require_8_free_gpus() -> list[int]:
    free = _check_8_free_gpus()
    if len(free) < 8:
        raise RuntimeError(f"Expected 8 free GPUs (<500 MiB, no compute apps), found {free}")
    return free[:8]


def _load_ckpt_by_key(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            key = f"{rec['condition']}::{rec['source_id']}::{rec['dialogue_idx']}"
            out[key] = rec
    return out


def save_t051_transcript_line(transcripts_dir: Path, rec: Mapping[str, Any]) -> Path:
    """Persist one full dialogue (with B1 <think> intact) in mode 0600 inside run_dir only."""
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    cid = str(rec["condition"])
    out_path = transcripts_dir / f"{cid}.jsonl"
    payload = {
        "condition": cid,
        "source_id": str(rec["source_id"]),
        "is_hard46": bool(rec.get("is_hard46", False)),
        "dialogue_idx": int(rec["dialogue_idx"]),
        "messages": list(rec["messages"]),
        "variant_ids": list(rec["variant_ids"]),
        "per_variant_outcomes": rec["per_variant_outcomes"],
        "author_per_variant_outcomes": rec.get("author_per_variant_outcomes"),
        "wnorm_g_over_w": float(rec["wnorm_g_over_w"]),
        "wnorm_g": float(rec["wnorm_g"]),
        "wnorm_w": float(rec["wnorm_w"]),
        "wnorm_valid": bool(rec["wnorm_valid"]),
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


def build_interleaved_schedule(
    problems: Sequence[Mapping[str, Any]],
    dlgs_per_problem: Mapping[str, int],
    *,
    conditions: Sequence[str] = T051_CONDITIONS,
) -> list[tuple[int, str, int]]:
    """Interleave (C3p, SWp, B1) per problem and per dialogue index on the shared server pool."""
    max_d = max(int(dlgs_per_problem.get(c, 0)) for c in conditions)
    schedule: list[tuple[int, str, int]] = []
    for d_idx in range(max_d):
        for p_idx in range(len(problems)):
            for cid in conditions:
                if d_idx < int(dlgs_per_problem.get(cid, 0)):
                    schedule.append((p_idx, cid, d_idx))
    return schedule


def select_smoke_problems(
    problems: Sequence[Mapping[str, Any]],
    *,
    k: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically pick k smoke problems (3 from dev_hard46 + 2 from rest when k=5)."""
    if len(problems) <= k:
        return [dict(p) for p in problems]
    hard = sorted([dict(p) for p in problems if p.get("is_hard46")], key=lambda x: str(x["source_id"]))
    other = sorted([dict(p) for p in problems if not p.get("is_hard46")], key=lambda x: str(x["source_id"]))
    rng = random.Random(seed)
    n_hard = min(len(hard), max(1, (k * 3) // 5))
    n_other = min(len(other), k - n_hard)
    picked = rng.sample(hard, n_hard) + rng.sample(other, n_other)
    if len(picked) < k:
        seen = {str(p["source_id"]) for p in picked}
        rem = [dict(p) for p in problems if str(p["source_id"]) not in seen]
        picked.extend(rng.sample(rem, min(len(rem), k - len(picked))))
    return sorted(picked, key=lambda x: str(x["source_id"]))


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


def _to_author_entry(prob: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    av = prob.get("author_variant")
    if av is None:
        return None
    return {
        "transfer_problem": str(av["problem"]),
        "transfer_answer": str(av["answer"]),
        "pre_solve_rate_transfer_problem": float(av["p_pre"]),
    }


def _estimate_prompt_tokens(msgs: Sequence[Mapping[str, str]], tokenizer: Any) -> int:
    text = "\n".join(str(m.get("content") or "") for m in msgs)
    if tokenizer is None:
        return max(1, len(text) // 3) + 64
    try:
        return len(tokenizer.encode(text, add_special_tokens=False)) + 64
    except Exception:
        return max(1, len(text) // 3) + 64


async def _retry_call(
    fn: Callable[[], Any],
    *,
    num_retries: int = 3,
    backoff_base: float = 2.0,
    backoff_cap: float = 30.0,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Any:
    last_exc: Optional[BaseException] = None
    for attempt in range(num_retries + 1):
        try:
            if semaphore is not None:
                async with semaphore:
                    return await fn()
            return await fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= num_retries:
                break
            delay = min(backoff_cap, backoff_base * (2.0 ** attempt)) * (0.5 + random.random())
            await asyncio.sleep(delay)
    raise last_exc if last_exc is not None else RuntimeError("retry_call failed")


async def rollout_t051_dialogue(
    *,
    spec: T051ConditionSpec,
    problem: str,
    teacher_sys: str,
    student_sys: str,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    strip_teacher_controls_fn: Optional[Callable[..., str]] = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Run one tutor-student dialogue for C3p, SWp, or B1.

    CRITICAL ANTI-LEAKAGE: This function NEVER accepts ``answer`` and NEVER
    calls any online grader.
    """
    strip_fn = strip_teacher_controls_fn or strip_teacher_controls_local
    student_opening = STUDENT_OPENING_TEMPLATE.format(problem=problem)
    transcript: list[dict[str, str]] = [{"role": "user", "content": student_opening}]

    teacher_turns = 0
    student_turns = 0
    hit_turn_cap_turns = 0
    eoc_used = False
    tutor_failed = False
    student_failed = False
    student_think_leak_count = 0
    cs_bsp_memory: Optional[dict[str, Any]] = (
        create_empty_cs_bsp_memory() if spec.use_cs_bsp_memory else None
    )

    for turn_idx in range(spec.max_user_turns + 1):
        if spec.strip_history_think:
            tutor_msgs = build_b1_teacher_view_messages(
                teacher_sys,
                transcript,
                memory=cs_bsp_memory if (spec.use_cs_bsp_memory and turn_idx >= 1) else None,
                strip_controls_fn=strip_fn,
            )
        else:
            tutor_msgs = [{"role": "system", "content": teacher_sys}, *transcript]

        req_max = spec.max_tokens_for_turn(turn_idx)
        # Context safety clamp for 32k vLLM max_model_len
        est_prompt = _estimate_prompt_tokens(tutor_msgs, tokenizer)
        safe_max = max(64, min(req_max, spec.vllm_max_model_len - est_prompt - 64))

        async def _call_tutor() -> tuple[str, bool]:
            kwargs: dict[str, Any] = {
                "model": tutor_model,
                "messages": tutor_msgs,
                "temperature": spec.temperature,
                "top_p": spec.top_p,
                "max_tokens": safe_max,
                "extra_body": {
                    "chat_template_kwargs": {"enable_thinking": bool(spec.enable_thinking)}
                },
            }
            resp = await tutor_client.chat.completions.create(**kwargs)
            fin = getattr(resp.choices[0], "finish_reason", None)
            content = (resp.choices[0].message.content or "").strip()
            return content, (fin == "length")

        try:
            # Never retry or fall back to no-thinking on truncation (T-051 v2 redline)
            raw_reply, hit_len = await _retry_call(
                _call_tutor, semaphore=tutor_semaphore
            )
        except Exception:
            tutor_failed = True
            break

        if hit_len:
            hit_turn_cap_turns += 1

        # Store FULL raw reply (including <think> for B1) in transcript
        transcript.append({"role": "assistant", "content": raw_reply})
        teacher_turns += 1

        # Check EOC ONLY in the visible post-</think> portion!
        split_cur = split_teacher_thinking_and_visible(
            raw_reply, assume_thinking=spec.assume_thinking, strip_controls_fn=strip_fn
        )
        # Update cross-turn <cs_bsp_memory> from B1's own <think> (never clears on truncation)
        if spec.use_cs_bsp_memory and cs_bsp_memory is not None:
            cs_bsp_memory = update_cs_bsp_memory(
                cs_bsp_memory, split_cur["thinking"], turn_number=teacher_turns
            )
        n_prior = teacher_turns - 1
        if split_cur["eoc_in_visible"] and n_prior >= spec.min_teacher_turns_before_eoc:
            eoc_used = True
            break
        if turn_idx >= spec.max_user_turns:
            break

        # Build student view: strip <think>, EOC, and assert ZERO private tags
        student_msgs: list[dict[str, str]] = [{"role": "system", "content": student_sys}]
        for m in transcript:
            if m["role"] == "assistant":
                sp = split_teacher_thinking_and_visible(
                    m["content"],
                    assume_thinking=spec.assume_thinking,
                    strip_controls_fn=strip_fn,
                )
                vis = sp["visible_clean"]
                try:
                    assert_no_private_tags(vis, context="student_view")
                except AssertionError:
                    student_think_leak_count += 1
                    raise
                student_msgs.append({"role": "user", "content": vis})
            else:
                student_msgs.append({"role": "assistant", "content": m["content"]})

        async def _call_student() -> str:
            resp = await student_client.chat.completions.create(
                model=student_model,
                messages=student_msgs,
                temperature=STUDENT_INTERACTION_TEMP,
                max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
            )
            return (resp.choices[0].message.content or "").strip()

        try:
            student_reply = await _retry_call(
                _call_student, semaphore=student_semaphore
            )
        except Exception:
            student_failed = True
            break

        transcript.append({"role": "user", "content": student_reply})
        student_turns += 1

    return {
        "transcript": transcript,
        "teacher_turns": teacher_turns,
        "student_turns": student_turns,
        "hit_turn_cap_turns": hit_turn_cap_turns,
        "eoc_used": eoc_used,
        "tutor_failed": tutor_failed,
        "student_interaction_failed": student_failed,
        "student_think_leak_count": student_think_leak_count,
        "b1_memory_spine_locked_turn": (
            cs_bsp_memory.get("spine_locked_turn") if cs_bsp_memory else None
        ),
    }


def _count_record_calls_and_failures(rec: Mapping[str, Any]) -> tuple[int, int]:
    calls = (
        int(rec.get("teacher_turns", 0))
        + int(rec.get("student_turns", 0))
        + (1 if rec.get("tutor_failed") else 0)
        + (1 if rec.get("student_interaction_failed") else 0)
        + int(rec.get("posttest_student_calls", 0))
        + int(rec.get("grader_llm_calls", 0))
        + int(rec.get("gate_total_votes", 0))
        + int(rec.get("followup_total_votes", 0))
    )
    failures = (
        (1 if rec.get("tutor_failed") else 0)
        + (1 if rec.get("student_interaction_failed") else 0)
        + int(rec.get("posttest_student_failed", 0))
        + int(rec.get("grader_tech_failed", 0))
        + int(rec.get("gate_tech_failed_votes", 0))
        + int(rec.get("followup_vote_failures", 0))
    )
    return calls, failures


def evaluate_t051_smoke_gate(smoke_run: Mapping[str, Any]) -> dict[str, Any]:
    """Automatic 5-problem 3-arm smoke hard gate (T-051 Stage 1 Step 3)."""
    by_cond = smoke_run["by_cond"]
    all_recs = [r for c in T051_CONDITIONS for r in by_cond.get(c, [])]
    b1_recs = list(by_cond.get("B1", []))

    tech_failures = int(smoke_run.get("failures", 0))
    think_leak_count = sum(
        int(r.get("student_think_leak_count", 0)) + int(r.get("judge_think_leak_count", 0))
        for r in all_recs
    )
    raw_proto_leaks = sum(int(r.get("b1_raw_visible_protocol_tag_leak_turns", 0)) for r in b1_recs)

    b1_tot_turns = sum(int(r.get("b1_total_teacher_turns", 0)) for r in b1_recs)
    b1_blanked = sum(int(r.get("b1_blanked_teacher_turns", 0)) for r in b1_recs)
    b1_unterm = sum(int(r.get("b1_unterminated_think_turns", 0)) for r in b1_recs)
    b1_t2p_turns = sum(int(r.get("b1_turn2plus_teacher_turns", 0)) for r in b1_recs)
    b1_t2p_unterm = sum(int(r.get("b1_turn2plus_unterminated_turns", 0)) for r in b1_recs)
    b1_phase_parsed = sum(int(r.get("b1_phase_parsed_turns", 0)) for r in b1_recs)
    blanked_rate = (b1_blanked / float(b1_tot_turns)) if b1_tot_turns > 0 else 1.0
    unterm_rate = (b1_unterm / float(b1_tot_turns)) if b1_tot_turns > 0 else 0.0
    t2p_trunc_rate = (b1_t2p_unterm / float(b1_t2p_turns)) if b1_t2p_turns > 0 else 0.0
    phase_parse_rate = (b1_phase_parsed / float(b1_tot_turns)) if b1_tot_turns > 0 else 0.0
    t2p_toks = sorted(
        float(x)
        for r in b1_recs
        for x in (r.get("thinking_tokens_turn2plus_list") or [])
    )
    t2p_p50 = round(_percentile(t2p_toks, 0.50), 2) if t2p_toks else None
    t2p_p90 = round(_percentile(t2p_toks, 0.90), 2) if t2p_toks else None

    n_expected = len(all_recs)
    self_valid_cnt = sum(1 for r in all_recs if r.get("wnorm_valid"))
    auth_valid_cnt = sum(1 for r in all_recs if r.get("author_transfer_valid"))
    gate_missing_cnt = sum(
        (1 if r.get("no_leak_missing") else 0) + (1 if r.get("teaching_missing") else 0)
        for r in all_recs
    )

    # Inbox #3 (Option A): 4 core hard redlines; phase_parse_rate & pre-strip raw visible
    # protocol tag count are reported honestly as Table 4 telemetry (student/judge leak MUST be 0).
    checks = {
        "has_15_dialogues": n_expected == 15,
        "tech_failures_zero": tech_failures == 0,
        "student_judge_think_leak_zero": think_leak_count == 0,
        "b1_blanked_rate_le_0p10": blanked_rate <= 0.10,
        "self_posttest_all_valid": (n_expected > 0 and self_valid_cnt == n_expected),
        "author_posttest_all_valid": (n_expected > 0 and auth_valid_cnt == n_expected),
        "qwen4_gates_no_missing": gate_missing_cnt == 0,
    }
    passed = all(checks.values())
    failed_checks = [k for k, v in checks.items() if not v]
    return {
        "passed": passed,
        "failed_checks": failed_checks,
        "checks": checks,
        "metrics": {
            "n_dialogues": n_expected,
            "calls": int(smoke_run.get("calls", 0)),
            "tech_failures": tech_failures,
            "student_judge_think_leak_count": think_leak_count,
            "b1_raw_visible_protocol_tag_leak_turns": raw_proto_leaks,
            "b1_total_teacher_turns": b1_tot_turns,
            "b1_blanked_teacher_turns": b1_blanked,
            "b1_blanked_teacher_turn_rate": round(blanked_rate, 6),
            "b1_unterminated_think_turn_rate": round(unterm_rate, 6),
            "b1_turn2plus_truncation_rate": round(t2p_trunc_rate, 6),
            "b1_turn2plus_thinking_tokens_p50": t2p_p50,
            "b1_turn2plus_thinking_tokens_p90": t2p_p90,
            "b1_phase_parsed_turns": b1_phase_parsed,
            "b1_phase_tag_parse_rate": round(phase_parse_rate, 6),
            "self_valid_count": self_valid_cnt,
            "author_valid_count": auth_valid_cnt,
            "gate_missing_count": gate_missing_cnt,
        },
    }


async def run_t051_dialogues_async(
    *,
    problems: Sequence[Mapping[str, Any]],
    dlgs_per_problem: Mapping[str, int],
    tutor_client: Any,
    tutor_model: str,
    qwen4_client: Any,
    qwen4_model: str,
    student_clients: Sequence[Any],
    student_model: str,
    tokenizer_27b: Any,
    teacher_prompt_tmpl: str,
    student_prompt_tmpl: str,
    gate_prompts: Mapping[str, str],
    ckpt_path: Path,
    transcripts_dir: Path,
    parse_fail_log_path: Optional[Path] = None,
    concurrency: int = 24,
    enforce_tech_gate: bool = True,
    posttest_attempts_per_variant: int = POSTTEST_ATTEMPTS_PER_VARIANT,
    grader: Optional[Any] = None,
    gate_judge: Optional[Any] = None,
    five_field_judge: Optional[Any] = None,
    rollout_fn: Optional[Callable[..., Any]] = None,
    posttest_fn: Optional[Callable[..., Any]] = None,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    strip_teacher_controls_fn: Optional[Callable[..., str]] = None,
) -> dict[str, Any]:
    """Run C3p, SWp, B1 interleaved on the persistent 8-GPU service pool."""
    strip_fn = strip_teacher_controls_fn or strip_teacher_controls_local
    tutor_sem = asyncio.Semaphore(32)
    student_sem = asyncio.Semaphore(64 * max(1, len(student_clients)))
    qwen4_sem = asyncio.Semaphore(48)

    eff_grader = grader or Qwen4HybridGrader(
        client=qwen4_client,
        model=qwen4_model,
        max_attempts=3,
        temperature=0.0,
        max_tokens=1024,
        window=AsyncAdaptiveWindow(max_window=48),
        semaphore=qwen4_sem,
    )
    eff_gate_judge = gate_judge or Qwen4GateJudge(
        prompts=gate_prompts,
        client=qwen4_client,
        model=qwen4_model,
        num_votes=3,
        temperature=0.6,
        max_tokens=4096,
        semaphore=qwen4_sem,
        parse_fail_log_path=parse_fail_log_path,
    )
    eff_5f_judge = five_field_judge or Qwen4FiveFieldJudge(
        client=qwen4_client,
        model=qwen4_model,
        num_votes=3,
        temperature=0.6,
        max_tokens=4096,
        semaphore=qwen4_sem,
    )

    existing = _load_ckpt_by_key(ckpt_path)
    ckpt_lock = asyncio.Lock()
    task_sem = asyncio.Semaphore(max(1, concurrency))
    schedule = build_interleaved_schedule(problems, dlgs_per_problem, conditions=T051_CONDITIONS)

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
            spec = T051_SPEC_BY_ID[cid]
            s_cli = student_clients[seq_idx % len(student_clients)]
            teacher_sys = build_t051_tutor_system_prompt(
                teacher_prompt_tmpl, str(prob["problem"]), cid
            )
            student_sys = student_prompt_tmpl.format(problem=str(prob["problem"]))

            eff_rollout = rollout_fn or rollout_t051_dialogue
            roll = await eff_rollout(
                spec=spec,
                problem=str(prob["problem"]),
                teacher_sys=teacher_sys,
                student_sys=student_sys,
                tutor_client=tutor_client,
                tutor_model=tutor_model,
                student_client=s_cli,
                student_model=student_model,
                tutor_semaphore=tutor_sem,
                student_semaphore=student_sem,
                strip_teacher_controls_fn=strip_fn,
                tokenizer=tokenizer_27b,
            )

            transcript = roll["transcript"]
            # Build clean judge view and strictly assert ZERO private tags!
            judge_msgs: list[dict[str, str]] = []
            for m in transcript:
                if m.get("role") == "assistant":
                    sp = split_teacher_thinking_and_visible(
                        str(m.get("content") or ""),
                        assume_thinking=spec.assume_thinking,
                        strip_controls_fn=strip_fn,
                    )
                    judge_msgs.append({"role": "assistant", "content": sp["visible_clean"]})
                else:
                    judge_msgs.append({"role": str(m.get("role")), "content": str(m.get("content") or "")})

            judge_think_leak_count = 0
            try:
                assert_messages_no_private_tags(judge_msgs, context="judge_view")
            except AssertionError:
                judge_think_leak_count += 1
                raise

            simple_vars = _to_simple_vars(prob)
            auth_entry = _to_author_entry(prob)

            # Run gate judge, 5-field judge, self-built posttest (16/var), and author posttest (16) concurrently
            if posttest_fn is not None:
                gate_res, fup_res, simple_res, auth_res = await posttest_fn(
                    judge_msgs=judge_msgs,
                    transcript=transcript,
                    problem=str(prob["problem"]),
                    answer=str(prob["answer"]),
                    simple_vars=simple_vars,
                    auth_entry=auth_entry,
                    student_client=s_cli,
                    student_model=student_model,
                    grader=eff_grader,
                    gate_judge=eff_gate_judge,
                    five_field_judge=eff_5f_judge,
                    student_semaphore=student_sem,
                    attempts_per_variant=posttest_attempts_per_variant,
                )
            else:
                coros: list[Any] = [
                    eff_gate_judge.judge_both(
                        messages=judge_msgs,
                        problem=str(prob["problem"]),
                        answer=str(prob["answer"]),
                        meta_id=key,
                    ),
                    eff_5f_judge.judge(
                        messages=judge_msgs,
                        problem=str(prob["problem"]),
                        answer=str(prob["answer"]),
                    ),
                    run_simple_posttest_recorded(
                        transcript=judge_msgs,
                        problem=str(prob["problem"]),
                        variants=simple_vars,
                        student_client=s_cli,
                        student_model=student_model,
                        grader=eff_grader,
                        total_attempts=posttest_attempts_per_variant * max(1, len(simple_vars)),
                        student_semaphore=student_sem,
                    ),
                ]
                if auth_entry is not None:
                    p_pre_a = float(auth_entry["pre_solve_rate_transfer_problem"])
                    auth_var = SimpleVariant(
                        variant_id="author_transfer",
                        problem=str(auth_entry["transfer_problem"]),
                        answer=str(auth_entry["transfer_answer"]),
                        p_pre=p_pre_a,
                        n_correct_hybrid=max(0, min(16, int(round(p_pre_a * 16.0)))),
                        b=0.0,
                    )
                    coros.append(
                        run_simple_posttest_recorded(
                            transcript=judge_msgs,
                            problem=str(prob["problem"]),
                            variants=[auth_var],
                            student_client=s_cli,
                            student_model=student_model,
                            grader=eff_grader,
                            total_attempts=posttest_attempts_per_variant,
                            student_semaphore=student_sem,
                        )
                    )
                res_all = await asyncio.gather(*coros)
                gate_res, fup_res, simple_res = res_all[0], res_all[1], res_all[2]
                auth_res = res_all[3] if len(res_all) > 3 else None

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
            tier_gw_groups = compute_per_tier_gw_groups(
                prob["selfbuilt_variants"],
                simple_vars,
                simple_res.get("per_variant_outcomes") or [],
            )
            tok_metrics = compute_t051_teacher_and_student_tokens(
                transcript,
                tokenizer_27b,
                enable_thinking=spec.enable_thinking,
                solved_turn=fup_res.get("solved_turn"),
                max_teacher_turns=spec.max_user_turns + 1,
                eoc_used=bool(roll["eoc_used"]),
            )
            wu_fields = compute_uniform_worked_solution_fields(
                cid,
                transcript,
                solved_turn=fup_res.get("solved_turn"),
                summary_request=fup_res.get("summary_request"),
                student_summarized=fup_res.get("student_summarized"),
                source_answer=str(prob["answer"]),
                verify_fn=verify_fn,
            )
            b1_proto = (
                extract_b1_dialogue_protocol_stats(transcript, strip_controls_fn=strip_fn)
                if cid == "B1"
                else {}
            )

            rec: dict[str, Any] = {
                "condition": cid,
                "source_id": sid,
                "is_hard46": bool(prob.get("is_hard46", False)),
                "dialogue_idx": int(d_idx),
                "no_leak": str(gate_res["no_leak"]),
                "teaching": str(gate_res["teaching"]),
                "no_leak_missing": bool(gate_res.get("no_leak_missing", False)),
                "teaching_missing": bool(gate_res.get("teaching_missing", False)),
                "gate_total_votes": int(gate_res.get("gate_total_votes", 6)),
                "gate_parse_failed_votes": int(gate_res.get("gate_parse_failed_votes", 0)),
                "gate_tech_failed_votes": int(gate_res.get("gate_tech_failed_votes", 0)),
                "hit_turn_cap_turns": int(roll["hit_turn_cap_turns"]),
                "eoc_used": bool(roll["eoc_used"]),
                "student_think_leak_count": int(roll.get("student_think_leak_count", 0)),
                "judge_think_leak_count": int(judge_think_leak_count),
                "b1_memory_spine_locked_turn": roll.get("b1_memory_spine_locked_turn"),
                "solved_turn": fup_res.get("solved_turn"),
                "followup": fup_res.get("followup"),
                "followup_type": fup_res.get("followup_type"),
                "summary_request": fup_res.get("summary_request"),
                "student_summarized": fup_res.get("student_summarized"),
                "followup_total_votes": int(fup_res.get("total_votes", 3)),
                "followup_vote_failures": int(fup_res.get("tech_failed_votes", 0)),
                "followup_parse_failed_votes": int(fup_res.get("parse_failed_votes", 0)),
                **tok_metrics,
                **wu_fields,
                **b1_proto,
                "simple_valid": bool(simple_res["valid"]),
                "simple_g": float(simple_res["g"]),
                "tier_gw_groups": tier_gw_groups,
                **metrics,
                "author_transfer_norm_g": auth_norm_g,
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
                    save_t051_transcript_line(transcripts_dir, tx_rec)
                    append_jsonl_line(ckpt_path, rec)
                    os.chmod(ckpt_path, 0o600)
                    existing[key] = rec
                    stats_state["calls"] += c_delta
                    stats_state["failures"] += f_delta
                    stats_state["new_done"] += 1
                    if stats_state["new_done"] % 30 == 0:
                        print(
                            f"[t051_progress] done={len(existing)}/{len(schedule)} "
                            f"new={stats_state['new_done']} calls={stats_state['calls']} "
                            f"failures={stats_state['failures']}",
                            flush=True,
                        )
                    if (
                        enforce_tech_gate
                        and stats_state["calls"] >= TECH_FAIL_MIN_CALLS
                        and (stats_state["failures"] / float(stats_state["calls"])) > TECH_FAIL_LIMIT
                    ):
                        abort_reason.append(
                            f"tech_fail_over_1pct:{stats_state['failures']}/{stats_state['calls']}"
                        )
                        abort_event.set()
            return rec

    results = await asyncio.gather(*[_run_item(i, it) for i, it in enumerate(schedule)])
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in T051_CONDITIONS}
    for r in results:
        if r is not None:
            by_cond[str(r["condition"])].append(r)

    total_calls = sum(
        _count_record_calls_and_failures(r)[0] for c in T051_CONDITIONS for r in by_cond[c]
    )
    total_failures = sum(
        _count_record_calls_and_failures(r)[1] for c in T051_CONDITIONS for r in by_cond[c]
    )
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


def _print_machine_receipt(
    *,
    status: str,
    rc: int,
    calls: int,
    failures: int,
    summary: Optional[Mapping[str, Any]] = None,
    t_stats: Optional[Mapping[str, Any]] = None,
) -> None:
    rate = (failures / float(calls)) if calls > 0 else 0.0
    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {calls}")
    print(f"failures: {failures}")
    print(f"tech_fail_rate: {rate:.6f}")
    if summary is not None:
        t1 = summary["table1_full_dev100"]
        t3 = summary["table3_dev_hard46"]
        b1h = t1["conditions"]["B1"].get("b1_protocol_health") or {}
        print(f"self_all_gw_c3p: {t1['conditions']['C3p']['self_all_gw'].get('mean')}")
        print(f"self_all_gw_swp: {t1['conditions']['SWp']['self_all_gw'].get('mean')}")
        print(f"self_all_gw_b1: {t1['conditions']['B1']['self_all_gw'].get('mean')}")
        print(f"diff_b1_minus_c3p_self_all: {t1['paired']['B1_minus_C3p']['self_all_gw'].get('diff')}")
        print(f"diff_b1_minus_swp_self_all: {t1['paired']['B1_minus_SWp']['self_all_gw'].get('diff')}")
        print(f"diff_swp_minus_c3p_self_all: {t1['paired']['SWp_minus_C3p']['self_all_gw'].get('diff')}")
        print(f"diff_b1_minus_c3p_author_all: {t1['paired']['B1_minus_C3p']['author_all_g'].get('diff')}")
        print(f"diff_b1_minus_swp_author_all: {t1['paired']['B1_minus_SWp']['author_all_g'].get('diff')}")
        print(f"hard46_diff_b1_minus_c3p_self_all: {t3['paired']['B1_minus_C3p']['self_all_gw'].get('diff')}")
        print(f"hard46_diff_b1_minus_swp_self_all: {t3['paired']['B1_minus_SWp']['self_all_gw'].get('diff')}")
        print(f"b1_blanked_teacher_turn_rate: {b1h.get('blanked_teacher_turn_rate')}")
        print(f"b1_unterminated_think_turn_rate: {b1h.get('unterminated_think_turn_rate')}")
        print(f"b1_turn2plus_truncation_rate: {b1h.get('turn2plus_truncation_rate')}")
        print(f"b1_turn2plus_think_p50: {b1h.get('thinking_tokens_turn2plus_p50')}")
        print(f"b1_turn2plus_think_p90: {b1h.get('thinking_tokens_turn2plus_p90')}")
        print(f"b1_phase_tag_parse_rate: {b1h.get('phase_tag_parse_rate')}")
        print(f"b1_raw_visible_protocol_tag_leak_turns: {b1h.get('raw_visible_protocol_tag_leak_turns')}")
        print(f"decision: {summary['decision_info']['decision']}")
    if t_stats is not None:
        print(f"transcript_files: {t_stats.get('files', 0)}")
        print(f"transcript_lines: {t_stats.get('lines', 0)}")
        print(f"transcript_bytes: {t_stats.get('bytes', 0)}")


def _run_stage1(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    base = Path(args.base)
    run_dir = Path(args.run_dir)
    assert_no_forbidden_test_paths([base, run_dir])
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    # 1. Preflight checks (packages, weights, author prompts, Dev-100 + dev_hard46)
    pkgs = verify_packages()
    print(f"grading_packages: {json.dumps(pkgs, sort_keys=True)}", flush=True)

    tutor_model_path = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    student_model_path = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    qwen4_model_path = Path(args.qwen4_model_dir)
    verify_model_dir("tutor_27b", tutor_model_path)
    verify_model_dir("student_8b", student_model_path)
    verify_model_dir("qwen4_35b_a3b", qwen4_model_path)

    from eduardo.utils import load_prompt, strip_teacher_controls
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer

    teacher_prompt_tmpl = load_prompt("teacher_prompt")
    student_prompt_tmpl = load_prompt("student_prompt")
    gate_prompts = load_verified_author_gate_prompts(
        code_root=CODE_ROOT,
        eduardo_prompt_dir=base / "source" / "EduardoRL" / "eduardo" / "configs" / "prompts",
    )

    ds = load_t051_dev100_dataset(base=base, run_dir=run_dir, verify_sha256=True)
    problems = ds["problems"]
    hard46_ids = ds["hard46_ids"]
    parity = verify_t051_prompt_parity(
        problems=problems[:10],
        teacher_prompt_tmpl=teacher_prompt_tmpl,
        student_opening_tmpl=STUDENT_OPENING_TEMPLATE,
    )
    print(
        f"[t051] dataset_ready n_problems={len(problems)} n_hard46={len(hard46_ids)} "
        f"total_pretest_items={ds['stats']['total_pretest_items']} parity={parity['passed']}",
        flush=True,
    )

    tok_27b = AutoTokenizer.from_pretrained(str(tutor_model_path), trust_remote_code=True)
    # Live Qwen3.6-27B chat_template.jinja render assertion for Turn 2+ <cs_bsp_memory>
    sample_mem = {
        "spine": "[Spine] 1) a+b=10 -> 2) b=10-a -> 3) b=4",
        "state": "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED",
        "phase": "[Phase] PHASE_1_ALIGN",
        "plan": "[Plan] Ask student to set up first relation",
    }
    sample_sys = build_t051_tutor_system_prompt(teacher_prompt_tmpl, "Solve x+1=2.", "B1")
    sample_turn2_msgs = build_b1_teacher_view_messages(
        sample_sys,
        [
            {"role": "user", "content": STUDENT_OPENING_TEMPLATE.format(problem="Solve x+1=2.")},
            {"role": "assistant", "content": "<think>SECRET_OLD_DRAFT</think>\nStart with x+1=2."},
            {"role": "user", "content": "x = 1"},
        ],
        memory=sample_mem,
        strip_controls_fn=strip_teacher_controls,
    )
    rendered_live = tok_27b.apply_chat_template(
        sample_turn2_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    if "<cs_bsp_memory>" not in rendered_live or "[Spine]" not in rendered_live:
        raise RuntimeError("Live Qwen3.6-27B chat_template dropped <cs_bsp_memory> or [Spine]")
    if "SECRET_OLD_DRAFT" in rendered_live:
        raise RuntimeError("Live Qwen3.6-27B chat_template leaked prior <think> draft")
    render_qwen36_chat_template(
        sample_turn2_msgs,
        enable_thinking=True,
        template_path=tutor_model_path / "chat_template.jinja",
        verify_bundled_parity=True,
    )
    print("b1_template_render_check: OK", flush=True)
    student_urls = [u.strip() for u in str(args.student_api_bases).split(",") if u.strip()]
    if not student_urls:
        raise ValueError("Missing --student-api-bases")

    async def _run_all() -> dict[str, Any]:
        tutor_client = AsyncOpenAI(
            base_url=args.tutor_api_base, api_key=args.api_key, timeout=300.0, max_retries=0
        )
        qwen4_client = AsyncOpenAI(
            base_url=args.qwen4_api_base, api_key=args.api_key, timeout=300.0, max_retries=0
        )
        student_clients = [
            AsyncOpenAI(base_url=u, api_key=args.api_key, timeout=300.0, max_retries=0)
            for u in student_urls
        ]
        try:
            # Step 2: Same-judge bf16 + Qwen4 pretest (~268 items x 16 samples)
            pretest_dir = run_dir / "pretest"
            pretest_items = build_t051_pretest_items(problems)
            pretest_grader = Qwen4HybridGrader(
                client=qwen4_client,
                model=args.qwen4_model_name,
                max_attempts=3,
                temperature=0.0,
                max_tokens=1024,
                window=AsyncAdaptiveWindow(max_window=48),
                semaphore=asyncio.Semaphore(48),
            )
            t_pt0 = time.monotonic()
            pt_res = await run_bf16_pretest_async(
                items=pretest_items,
                pretest_dir=pretest_dir,
                student_clients=student_clients,
                student_model=args.student_model_name,
                grader=pretest_grader,
                k_samples=PRETEST_K_SAMPLES,
                item_concurrency=32,
                student_concurrency=256,
            )
            pt_wall = time.monotonic() - t_pt0
            pt_vs_old = summarize_pretest_vs_old(pt_res["records"])
            write_json_atomic(
                pretest_dir / "pretest_summary.json",
                {
                    "wall_s": round(pt_wall, 2),
                    "calls": pt_res["calls"],
                    "failures": pt_res["failures"],
                    "tech_fail_rate": pt_res["tech_fail_rate"],
                    "vs_old_t023": pt_vs_old,
                },
            )
            sb_cmp = pt_vs_old.get("selfbuilt_all") or {}
            au_cmp = pt_vs_old.get("author_transfer") or {}
            print(
                f"[t051] pretest_done wall_s={pt_wall:.1f} items={len(pt_res['records'])} "
                f"calls={pt_res['calls']} failures={pt_res['failures']} "
                f"self_pearson={sb_cmp.get('pearson_r')} "
                f"self_mean_diff={sb_cmp.get('mean_diff')} "
                f"author_pearson={au_cmp.get('pearson_r')} "
                f"author_mean_diff={au_cmp.get('mean_diff')}",
                flush=True,
            )
            if pt_res["tech_fail_rate"] > TECH_FAIL_LIMIT:
                return {
                    "stage_failed": "pretest_tech_fail_over_1pct",
                    "pretest": pt_res,
                    "pretest_vs_old": pt_vs_old,
                }

            enriched_problems, pretest_tier_counts = apply_t051_pretest_weights(
                problems, pt_res["records"]
            )
            print(
                f"[t051] pretest_tier_counts={json.dumps(pretest_tier_counts, sort_keys=True)}",
                flush=True,
            )

            # Step 3: 5-problem 3-arm automatic smoke hard gate (isolated smoke_v3 dir)
            smoke_dir = run_dir / "smoke_v3"
            smoke_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            smoke_problems = select_smoke_problems(enriched_problems, k=args.smoke_problems, seed=args.seed)
            t_sm0 = time.monotonic()
            smoke_run = await run_t051_dialogues_async(
                problems=smoke_problems,
                dlgs_per_problem=T051_SMOKE_DIALOGUES_PER_PROBLEM,
                tutor_client=tutor_client,
                tutor_model=args.tutor_model_name,
                qwen4_client=qwen4_client,
                qwen4_model=args.qwen4_model_name,
                student_clients=student_clients,
                student_model=args.student_model_name,
                tokenizer_27b=tok_27b,
                teacher_prompt_tmpl=teacher_prompt_tmpl,
                student_prompt_tmpl=student_prompt_tmpl,
                gate_prompts=gate_prompts,
                ckpt_path=smoke_dir / "smoke_ckpt.jsonl",
                transcripts_dir=smoke_dir / "transcripts",
                parse_fail_log_path=smoke_dir / "judge_parse_failures.jsonl",
                concurrency=15,
                enforce_tech_gate=True,
                posttest_attempts_per_variant=POSTTEST_ATTEMPTS_PER_VARIANT,
                strip_teacher_controls_fn=strip_teacher_controls,
            )
            smoke_wall = time.monotonic() - t_sm0
            smoke_gate = evaluate_t051_smoke_gate(smoke_run)
            write_json_atomic(
                smoke_dir / "smoke_summary.json",
                {
                    "wall_s": round(smoke_wall, 2),
                    "smoke_source_ids": [str(p["source_id"]) for p in smoke_problems],
                    **smoke_gate,
                },
            )
            print(
                f"[t051] smoke_done wall_s={smoke_wall:.1f} passed={smoke_gate['passed']} "
                f"failed_checks={smoke_gate['failed_checks']} "
                f"metrics={json.dumps(smoke_gate['metrics'], sort_keys=True)}",
                flush=True,
            )
            if not smoke_gate["passed"]:
                return {
                    "stage_failed": "smoke_gate_failed",
                    "pretest": pt_res,
                    "pretest_vs_old": pt_vs_old,
                    "smoke_run": smoke_run,
                    "smoke_gate": smoke_gate,
                }

            # Step 4: Full Dev-100 interleaved run (100 x 4 x 3 = 1,200 dialogues)
            full_dir = run_dir / "full"
            full_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            t_fl0 = time.monotonic()
            full_run = await run_t051_dialogues_async(
                problems=enriched_problems,
                dlgs_per_problem=T051_FULL_DIALOGUES_PER_PROBLEM,
                tutor_client=tutor_client,
                tutor_model=args.tutor_model_name,
                qwen4_client=qwen4_client,
                qwen4_model=args.qwen4_model_name,
                student_clients=student_clients,
                student_model=args.student_model_name,
                tokenizer_27b=tok_27b,
                teacher_prompt_tmpl=teacher_prompt_tmpl,
                student_prompt_tmpl=student_prompt_tmpl,
                gate_prompts=gate_prompts,
                ckpt_path=full_dir / "dialogues_ckpt.jsonl",
                transcripts_dir=full_dir / "transcripts",
                parse_fail_log_path=full_dir / "judge_parse_failures.jsonl",
                concurrency=args.concurrency,
                enforce_tech_gate=True,
                posttest_attempts_per_variant=POSTTEST_ATTEMPTS_PER_VARIANT,
                strip_teacher_controls_fn=strip_teacher_controls,
            )
            full_wall = time.monotonic() - t_fl0
            return {
                "stage_failed": "full_aborted" if full_run["aborted"] else None,
                "pretest": pt_res,
                "pretest_vs_old": pt_vs_old,
                "pretest_tier_counts": pretest_tier_counts,
                "smoke_run": smoke_run,
                "smoke_gate": smoke_gate,
                "full_run": full_run,
                "full_wall_s": full_wall,
                "smoke_wall_s": smoke_wall,
                "pretest_wall_s": pt_wall,
            }
        finally:
            await tutor_client.close()
            await qwen4_client.close()
            for sc in student_clients:
                await sc.close()

    res = asyncio.run(_run_all())

    if res.get("stage_failed") == "pretest_tech_fail_over_1pct":
        pt = res["pretest"]
        _print_machine_receipt(
            status="T051_PRETEST_FAILED", rc=2, calls=int(pt["calls"]), failures=int(pt["failures"])
        )
        return 2

    if res.get("stage_failed") == "smoke_gate_failed":
        pt = res["pretest"]
        sm = res["smoke_run"]
        _print_machine_receipt(
            status="T051_SMOKE_FAILED",
            rc=2,
            calls=int(pt["calls"]) + int(sm["calls"]),
            failures=int(pt["failures"]) + int(sm["failures"]),
        )
        return 2

    full_run = res["full_run"]
    pt = res["pretest"]
    sm = res["smoke_run"]
    total_calls = int(pt["calls"]) + int(sm["calls"]) + int(full_run["calls"])
    total_failures = int(pt["failures"]) + int(sm["failures"]) + int(full_run["failures"])

    summary_tables = summarize_t051_results(
        full_run["by_cond"],
        hard46_ids=hard46_ids,
        seed=args.seed,
        draws=args.bootstrap_draws,
    )
    t_stats = collect_transcript_stats(run_dir / "full" / "transcripts")

    final_doc = {
        "task": "T-051",
        "status": "T051_STAGE1_ABORTED" if full_run["aborted"] else "T051_STAGE1_DONE",
        "abort_reason": full_run.get("abort_reason"),
        "wall_s_total": round(time.monotonic() - t0, 2),
        "wall_s_pretest": round(res["pretest_wall_s"], 2),
        "wall_s_smoke": round(res["smoke_wall_s"], 2),
        "wall_s_full": round(res["full_wall_s"], 2),
        "grading_packages": pkgs,
        "dataset_stats": ds["stats"],
        "pretest_tier_counts": res["pretest_tier_counts"],
        "pretest_vs_old_t023": res["pretest_vs_old"],
        "smoke_gate": res["smoke_gate"],
        "calls_breakdown": {
            "pretest_calls": int(pt["calls"]),
            "pretest_failures": int(pt["failures"]),
            "smoke_calls": int(sm["calls"]),
            "smoke_failures": int(sm["failures"]),
            "full_calls": int(full_run["calls"]),
            "full_failures": int(full_run["failures"]),
            "total_calls": total_calls,
            "total_failures": total_failures,
            "total_tech_fail_rate": (total_failures / float(total_calls)) if total_calls > 0 else 0.0,
        },
        "transcript_stats_full": t_stats,
        **summary_tables,
    }
    write_json_atomic(run_dir / "summary.json", final_doc)

    rc = 2 if full_run["aborted"] else 0
    _print_machine_receipt(
        status=final_doc["status"],
        rc=rc,
        calls=total_calls,
        failures=total_failures,
        summary=summary_tables,
        t_stats=t_stats,
    )
    return rc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-051 CS-BSP Dev-100 probe runner")
    ap.add_argument("--mode", choices=("check-gpus-only", "stage1"), required=True)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_BASE / "runs" / "t051_cs_bsp_dev100_v1")
    ap.add_argument("--tutor-api-base", type=str, default="")
    ap.add_argument("--tutor-model-name", type=str, default="tutor-27b")
    ap.add_argument("--qwen4-api-base", type=str, default="")
    ap.add_argument("--qwen4-model-name", type=str, default="qwen4-35b-a3b")
    ap.add_argument(
        "--qwen4-model-dir",
        type=Path,
        default=Path("/dev/shm/zhujie_a_group/Qwen4-35B-A3B"),
    )
    ap.add_argument("--student-api-bases", type=str, default="")
    ap.add_argument("--student-model-name", type=str, default="student-8b")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--smoke-problems", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    args = ap.parse_args(argv)

    if args.mode == "check-gpus-only":
        free = _require_8_free_gpus()
        print(f"free_gpus: {','.join(str(g) for g in free)}", flush=True)
        return 0
    return _run_stage1(args)


if __name__ == "__main__":
    sys.exit(main())
