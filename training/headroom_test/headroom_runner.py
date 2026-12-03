"""Pro 5000 runner for T-038 headroom test (Stage 2 smoke & Stage 3 full).

Reuses T-035 ``stage2_dev_sim.py`` rollout, 16-attempt simple post-test,
HybridGrader, GPU allocation helpers, and ``compute_weighted_norm_reward``.

Privacy guarantee:
    Never prints or writes problem statements, answers, dialogues, or student
    responses to stdout, stderr, or summary JSON files.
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
from typing import Any, Callable, Optional

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from training.headroom_test.analysis import (
    compute_dialogue_wnorm_gw,
    compute_student_token_metrics,
    compute_teacher_turn_metrics,
    evaluate_stage2_smoke_gates,
    summarize_headroom_records,
)
from training.headroom_test.eduardo27b_weights import (
    DEFAULT_DEST as DEFAULT_EDUARDO27B_DIR,
    verify_eduardo27b_dir,
)
from training.headroom_test.author_overlap import check_author_overlap
from training.headroom_test.followup_judge import judge_dialogue_5fields
from training.headroom_test.prompts import (
    CONDITION_BY_ID,
    CONDITIONS,
    ConditionSpec,
    build_tutor_system_prompt,
)
from training.headroom_test.replay_5field_judge import (
    load_smoke_transcripts_for_replay,
    run_600_vote_replay,
)
from training.routeA2_train.stage2_dev_sim import (
    EXPECTED_VAL_PARQUET_SHA256 as EXPECTED_RA2_VAL_SHA256,
    render_initial_prompt,
    run_simple_posttest_recorded,
)
from training.routeA2_train.prepare_parquet import (
    DEFAULT_T026_VAL_PARQUET,
    EXPECTED_T026_VAL_PARQUET_SHA256,
)
from training.routeA_reward.hybrid_grader import (
    AsyncAdaptiveWindow,
    HybridGrader,
    verify_hybrid_grader_sha256,
)
from training.routeA_reward.simple_reward import (
    DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
    SimpleVariant,
)
from training.routeA_reward.stage2_dev_sim import (
    DEFAULT_BASE,
    DEFAULT_BASE_TUTOR,
    END_OF_CONVERSATION,
    EXPECTED_HYBRID_GRADER_SHA256,
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_OPENING_TEMPLATE,
    build_clean_env,
    file_sha256,
    pick_free_ports,
    resolve_local_model,
    select_free_gpus,
    snapshot_gpus,
    terminate_procs,
    verify_model_dir,
    verify_packages,
    verify_step100_sha_manifest,
    wait_for_health,
    write_json_atomic,
)

DEFAULT_A2_RUN_DIR = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/t035_stage4_formal_20261130_164515"
)
EXPECTED_VAL_SHA256S = {
    EXPECTED_T026_VAL_PARQUET_SHA256,
    EXPECTED_RA2_VAL_SHA256,
}
TECH_FAIL_LIMIT = 0.01
TECH_FAIL_MIN_CALLS = 100


def load_val_problems(
    val_parquet: Path,
    *,
    num_problems: int = 100,
    seed: int = 42,
    verify_sha256: bool = True,
    author_val_mode: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load all 100 dev problems from val.parquet (or deterministic sample for smoke)."""
    import math
    import pandas as pd

    sha = file_sha256(val_parquet)
    if verify_sha256 and not author_val_mode and sha not in EXPECTED_VAL_SHA256S:
        raise ValueError(
            f"val.parquet SHA-256 mismatch: got {sha}, expected one of {sorted(EXPECTED_VAL_SHA256S)}"
        )

    df = pd.read_parquet(val_parquet)
    rows: list[dict[str, Any]] = []
    for idx in range(len(df)):
        ei_raw = df.iloc[idx]["extra_info"]
        ei = dict(ei_raw) if isinstance(ei_raw, dict) else json.loads(str(ei_raw))
        raw_vars = ei.get("variants")
        if raw_vars is None and author_val_mode:
            tp = str(ei.get("transfer_problem") or "").strip()
            ta = str(ei.get("transfer_answer") or "")
            p_pre = float(ei["pre_solve_rate_transfer_problem"])
            n_corr = max(0, min(16, int(round(p_pre * 16))))
            p_clip = max(1e-6, min(1.0 - 1e-6, p_pre))
            norm_vars = [
                {
                    "variant_id": "author_transfer",
                    "problem": tp,
                    "answer": ta,
                    "n_correct_hybrid": n_corr,
                    "p_pre": p_pre,
                    "b": math.log((1.0 - p_clip) / p_clip),
                }
            ]
        else:
            variants = json.loads(raw_vars) if isinstance(raw_vars, str) else list(raw_vars)
            norm_vars = []
            for v in variants:
                vc = dict(v)
                n_corr = int(vc["n_correct_hybrid"])
                p_pre = n_corr / 16.0
                if vc.get("p_pre") is not None and abs(float(vc["p_pre"]) - p_pre) > 1e-12:
                    raise ValueError(f"p_pre mismatch at row {idx}")
                vc["n_correct_hybrid"] = n_corr
                vc["p_pre"] = p_pre
                norm_vars.append(vc)
        rows.append(
            {
                "row_idx": idx,
                "source_id": str(ei.get("source_id") or idx),
                "problem": str(ei["problem"]),
                "answer": str(ei["answer"]),
                "variants": norm_vars,
            }
        )

    if num_problems <= 0 or num_problems >= len(rows):
        selected = rows
    else:
        rng = random.Random(seed)
        selected = rng.sample(rows, num_problems)

    meta = {
        "val_parquet": str(val_parquet),
        "val_parquet_sha256": sha,
        "total_val_rows": len(rows),
        "selected_count": len(selected),
        "sample_seed": seed,
        "selected_source_ids": [r["source_id"] for r in selected],
    }
    return selected, meta


def allocate_gpu_layout_t038(
    free_gpus: list[int],
    *,
    need_eduardo27b: bool = True,
    need_4b: bool = True,
    need_student: bool = True,
    need_judge: bool = True,
) -> Optional[dict[str, Any]]:
    """Assign up to 8 GPUs: optional Student DP + 27B TP=2 + 4B/Eduardo-27B tutor slot."""
    usable = list(free_gpus)[:8]
    idx = 0
    grader_gpus: Optional[list[int]] = None
    if need_judge:
        if len(usable) - idx < 2:
            return None
        grader_gpus = usable[idx : idx + 2]
        idx += 2

    tutor_slot_need = 2 if need_eduardo27b else (1 if need_4b else 0)
    if len(usable) - idx < tutor_slot_need + (1 if need_student else 0):
        return None

    eduardo_gpus: Optional[list[int]] = None
    tutor4b_gpu: Optional[int] = None
    if need_eduardo27b:
        eduardo_gpus = usable[idx : idx + 2]
        tutor4b_gpu = eduardo_gpus[0] if need_4b else None
        idx += 2
    elif need_4b:
        tutor4b_gpu = usable[idx]
        idx += 1

    student_gpus = usable[idx : min(len(usable), idx + 4)] if need_student else []
    if need_student and not student_gpus:
        return None
    return {
        "num_gpus": len(grader_gpus or []) + tutor_slot_need + len(student_gpus),
        "grader_gpus": grader_gpus,
        "eduardo27b_gpus": eduardo_gpus,
        "tutor4b_gpu": tutor4b_gpu,
        "student_gpus": student_gpus,
    }


def wait_for_gpu_layout_t038(
    *,
    need_eduardo27b: bool = True,
    need_4b: bool = True,
    need_student: bool = True,
    need_judge: bool = True,
    poll_seconds: int = 60,
    max_wait_minutes: int = 0,
) -> dict[str, Any]:
    """Poll nvidia-smi until required free GPUs are idle across 2 consecutive checks."""
    deadline = (time.monotonic() + max_wait_minutes * 60.0) if max_wait_minutes > 0 else None
    polls = 0
    while True:
        first = snapshot_gpus()
        time.sleep(2)
        second = snapshot_gpus()
        free = select_free_gpus(first, second)
        layout = allocate_gpu_layout_t038(
            free,
            need_eduardo27b=need_eduardo27b,
            need_4b=need_4b,
            need_student=need_student,
            need_judge=need_judge,
        )
        if layout is not None:
            print(f"[t038_gpu] acquired layout={layout} (all_free={free})", flush=True)
            return layout
        polls += 1
        if deadline is not None and time.monotonic() >= deadline:
            raise RuntimeError(f"Timed out waiting for GPUs (free={free})")
        print(f"[t038_gpu] poll={polls} free={free}, sleeping {poll_seconds}s...", flush=True)
        time.sleep(poll_seconds)


def render_user_turn_delta_for_system(
    tokenizer: Any,
    teacher_sys: str,
    student_reply: str,
    *,
    enable_thinking: bool = True,
) -> str:
    """Render incremental user turn + next assistant generation prefix safely.

    Unlike ``stage2_dev_sim.render_user_turn_delta`` (which passes a systemless list
    and fails if a template like Eduardo-27B injects ``default_system_prompt``),
    this renders ``[system, user]`` and slices off the identical system prefix.
    """
    probe = str(
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": teacher_sys},
                {"role": "user", "content": "__T038_SENTINEL__"},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )
    )
    marker = "<|im_start|>user"
    if marker not in probe:
        raise RuntimeError("unexpected chat template: missing <|im_start|>user")
    sys_prefix = probe.split(marker, 1)[0]
    full = str(
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": teacher_sys},
                {"role": "user", "content": student_reply},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    )
    if not full.startswith(sys_prefix):
        raise RuntimeError("unexpected chat template system prefix mismatch")
    delta = full[len(sys_prefix) :]
    if not delta.startswith(marker):
        raise RuntimeError("unexpected user turn delta prefix")
    return delta


async def _rollout_parameterized_raw_loop(
    *,
    spec: ConditionSpec,
    problem: str,
    teacher_sys: str,
    student_sys: str,
    tokenizer: Any,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    tutor_semaphore: Optional[asyncio.Semaphore],
    student_semaphore: Optional[asyncio.Semaphore],
    strip_teacher_controls_fn: Callable[..., str],
) -> dict[str, Any]:
    """Token-continuation rollout parameterized by ConditionSpec (used for C7 Eduardo-27B)."""
    from eduardo.utils import call_openai_with_retries

    student_opening = STUDENT_OPENING_TEMPLATE.format(problem=problem)
    prompt_str = render_initial_prompt(tokenizer, teacher_sys, student_opening)
    initial_prompt_tokens = len(tokenizer.encode(prompt_str, add_special_tokens=False))
    transcript: list[dict[str, str]] = [{"role": "user", "content": student_opening}]

    used_response_tokens = 0
    teacher_turns = 0
    student_turns = 0
    hit_turn_cap_turns = 0
    eoc_used = False
    truncated_seq = False
    student_failed = False
    tutor_failed = False

    async def _call_tutor_raw(p_str: str, max_tokens: int) -> tuple[Optional[str], bool]:
        kwargs: dict[str, Any] = {
            "model": tutor_model,
            "prompt": p_str,
            "temperature": spec.temperature,
            "max_tokens": max_tokens,
            "extra_body": {
                "skip_special_tokens": False,
                "include_stop_str_in_output": True,
            },
        }
        if spec.top_p is not None:
            kwargs["top_p"] = spec.top_p
        try:
            resp = await tutor_client.completions.create(**kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            if getattr(exc, "status_code", None) == 400 and (
                "maximum context length" in msg or "context_length_exceeded" in msg
            ):
                return None, False
            raise
        text = resp.choices[0].text or ""
        fin = getattr(resp.choices[0], "finish_reason", None)
        if fin == "stop" and not text.endswith("<|im_end|>"):
            text += "<|im_end|>"
        return text, (fin == "length")

    async def _call_student(msgs: list[dict[str, str]]) -> str:
        resp = await student_client.chat.completions.create(
            model=student_model,
            messages=msgs,
            temperature=STUDENT_INTERACTION_TEMP,
            max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
        )
        return (resp.choices[0].message.content or "").strip()

    for turn_idx in range(spec.max_user_turns + 1):
        remaining = spec.max_response_length - used_response_tokens
        if remaining <= 0:
            truncated_seq = True
            break
        turn_max_tokens = min(spec.max_tokens_per_turn, remaining)

        try:
            raw_text, hit_len = await call_openai_with_retries(
                _call_tutor_raw,
                prompt_str,
                turn_max_tokens,
                label="tutor_rollout",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=False,
                semaphore=tutor_semaphore,
            )
        except Exception:
            tutor_failed = True
            break

        if raw_text is None:
            truncated_seq = True
            break
        if hit_len:
            hit_turn_cap_turns += 1

        prompt_str += raw_text
        raw_ids = tokenizer.encode(raw_text, add_special_tokens=False)
        clean_text = tokenizer.decode(raw_ids, skip_special_tokens=True)
        transcript.append({"role": "assistant", "content": clean_text})
        teacher_turns += 1

        used_response_tokens = (
            len(tokenizer.encode(prompt_str, add_special_tokens=False))
            - initial_prompt_tokens
        )

        n_prior = teacher_turns - 1
        if END_OF_CONVERSATION in clean_text and n_prior >= spec.min_teacher_turns_before_eoc:
            eoc_used = True
            break
        if turn_idx >= spec.max_user_turns:
            break
        if used_response_tokens >= spec.max_response_length:
            truncated_seq = True
            break

        student_msgs: list[dict[str, str]] = [{"role": "system", "content": student_sys}]
        for m in transcript:
            if m["role"] == "assistant":
                student_msgs.append(
                    {
                        "role": "user",
                        "content": strip_teacher_controls_fn(
                            m["content"], assume_thinking=spec.assume_thinking
                        ),
                    }
                )
            else:
                student_msgs.append({"role": "assistant", "content": m["content"]})

        try:
            student_reply = await call_openai_with_retries(
                _call_student,
                student_msgs,
                label="student_interaction",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=False,
                semaphore=student_semaphore,
            )
        except Exception:
            student_failed = True
            break

        transcript.append({"role": "user", "content": student_reply})
        student_turns += 1
        prompt_str += render_user_turn_delta_for_system(
            tokenizer, teacher_sys, student_reply, enable_thinking=spec.enable_thinking
        )
        used_response_tokens = (
            len(tokenizer.encode(prompt_str, add_special_tokens=False))
            - initial_prompt_tokens
        )
        if used_response_tokens >= spec.max_response_length:
            truncated_seq = True
            break

    return {
        "transcript": transcript,
        "teacher_turns": teacher_turns,
        "student_turns": student_turns,
        "hit_turn_cap_turns": hit_turn_cap_turns,
        "eoc_used": eoc_used,
        "truncated_seq": truncated_seq,
        "student_interaction_failed": student_failed,
        "tutor_failed": tutor_failed,
    }


async def _rollout_chat_completions_loop(
    *,
    spec: ConditionSpec,
    problem: str,
    teacher_sys: str,
    student_sys: str,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    tutor_semaphore: Optional[asyncio.Semaphore],
    student_semaphore: Optional[asyncio.Semaphore],
    strip_teacher_controls_fn: Callable[..., str],
) -> dict[str, Any]:
    """OpenAI chat-completions rollout for C3/C4/C5/C8 (27B, enable_thinking=False)."""
    from eduardo.utils import call_openai_with_retries

    student_opening = STUDENT_OPENING_TEMPLATE.format(problem=problem)
    transcript: list[dict[str, str]] = [{"role": "user", "content": student_opening}]
    teacher_turns = 0
    student_turns = 0
    hit_turn_cap_turns = 0
    eoc_used = False
    student_failed = False
    tutor_failed = False

    async def _call_tutor_chat(msgs: list[dict[str, str]]) -> tuple[str, bool]:
        kwargs: dict[str, Any] = {
            "model": tutor_model,
            "messages": msgs,
            "temperature": spec.temperature,
            "max_tokens": spec.max_tokens_per_turn,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        if spec.top_p is not None:
            kwargs["top_p"] = spec.top_p
        resp = await tutor_client.chat.completions.create(**kwargs)
        fin = getattr(resp.choices[0], "finish_reason", None)
        return (resp.choices[0].message.content or "").strip(), (fin == "length")

    async def _call_student(msgs: list[dict[str, str]]) -> str:
        resp = await student_client.chat.completions.create(
            model=student_model,
            messages=msgs,
            temperature=STUDENT_INTERACTION_TEMP,
            max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
        )
        return (resp.choices[0].message.content or "").strip()

    for turn_idx in range(spec.max_user_turns + 1):
        tutor_msgs = [{"role": "system", "content": teacher_sys}, *transcript]
        try:
            reply, hit_len = await call_openai_with_retries(
                _call_tutor_chat,
                tutor_msgs,
                label="tutor_27b_chat",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=False,
                semaphore=tutor_semaphore,
            )
        except Exception:
            tutor_failed = True
            break

        if hit_len:
            hit_turn_cap_turns += 1
        transcript.append({"role": "assistant", "content": reply})
        teacher_turns += 1

        n_prior = teacher_turns - 1
        if END_OF_CONVERSATION in reply and n_prior >= spec.min_teacher_turns_before_eoc:
            eoc_used = True
            break
        if turn_idx >= spec.max_user_turns:
            break

        student_msgs: list[dict[str, str]] = [{"role": "system", "content": student_sys}]
        for m in transcript:
            if m["role"] == "assistant":
                student_msgs.append(
                    {
                        "role": "user",
                        "content": strip_teacher_controls_fn(
                            m["content"], assume_thinking=False
                        ),
                    }
                )
            else:
                student_msgs.append({"role": "assistant", "content": m["content"]})

        try:
            student_reply = await call_openai_with_retries(
                _call_student,
                student_msgs,
                label="student_interaction",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=False,
                semaphore=student_semaphore,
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
        "truncated_seq": False,
        "student_interaction_failed": student_failed,
        "tutor_failed": tutor_failed,
    }


async def rollout_dialogue_for_condition(
    *,
    spec: ConditionSpec,
    problem: str,
    teacher_sys: str,
    student_sys: str,
    tokenizer: Any,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    tutor_semaphore: Optional[asyncio.Semaphore],
    student_semaphore: Optional[asyncio.Semaphore],
    strip_teacher_controls_fn: Callable[..., str],
) -> dict[str, Any]:
    """Dispatch rollout to T-035 Stage 2 loop (C1/C2/C6), C7 raw loop, or C3-C5 chat loop."""
    if spec.backend_mode == "chat_completions":
        return await _rollout_chat_completions_loop(
            spec=spec,
            problem=problem,
            teacher_sys=teacher_sys,
            student_sys=student_sys,
            tutor_client=tutor_client,
            tutor_model=tutor_model,
            student_client=student_client,
            student_model=student_model,
            tutor_semaphore=tutor_semaphore,
            student_semaphore=student_semaphore,
            strip_teacher_controls_fn=strip_teacher_controls_fn,
        )
    if spec.condition_id in ("C1", "C2", "C6"):
        from training.routeA2_train.stage2_dev_sim import rollout_one_dialogue_agent_loop

        roll = await rollout_one_dialogue_agent_loop(
            problem=problem,
            teacher_sys=teacher_sys,
            student_sys=student_sys,
            tokenizer=tokenizer,
            tutor_client=tutor_client,
            tutor_model=tutor_model,
            student_client=student_client,
            student_model=student_model,
            tutor_semaphore=tutor_semaphore,
            student_semaphore=student_semaphore,
            strip_teacher_controls_fn=strip_teacher_controls_fn,
            max_user_turns=spec.max_user_turns,
            min_teacher_turns_before_eoc=spec.min_teacher_turns_before_eoc,
        )
        roll.setdefault("tutor_failed", False)
        return roll
    return await _rollout_parameterized_raw_loop(
        spec=spec,
        problem=problem,
        teacher_sys=teacher_sys,
        student_sys=student_sys,
        tokenizer=tokenizer,
        tutor_client=tutor_client,
        tutor_model=tutor_model,
        student_client=student_client,
        student_model=student_model,
        tutor_semaphore=tutor_semaphore,
        student_semaphore=student_semaphore,
        strip_teacher_controls_fn=strip_teacher_controls_fn,
    )


def _load_ckpt(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            done[f"{rec['condition']}::{rec['source_id']}::{rec['dialogue_idx']}"] = rec
    return done


def _append_ckpt(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("a", encoding="ascii") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def save_judge_failure_lines(
    failures_path: Path,
    *,
    condition: str,
    source_id: str,
    dialogue_idx: int,
    raw_failures: list[dict[str, Any]],
) -> None:
    """Persist raw failed 5-field judge responses strictly locally in run_dir (mode 0600)."""
    if not raw_failures:
        return
    failures_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(failures_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        for item in raw_failures:
            payload = {
                "condition": condition,
                "source_id": source_id,
                "dialogue_idx": dialogue_idx,
                **item,
            }
            f.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


async def evaluate_dialogue_posttests_and_judges(
    *,
    author_jq: Any,
    judge_msgs: list[dict[str, str]],
    transcript: list[dict[str, str]],
    problem: str,
    answer: str,
    simple_vars: list[SimpleVariant],
    auth_entry: Optional[dict[str, Any]],
    student_client: Any,
    student_model: str,
    judge_client: Any,
    judge_model: str,
    grader: Any,
    student_semaphore: Optional[asyncio.Semaphore],
    judge_semaphore: Optional[asyncio.Semaphore],
) -> tuple[tuple[str, str, Any], dict[str, Any], dict[str, Any], Optional[dict[str, Any]]]:
    """Run gate judge, 5-field judge, simple post-test, and optional author post-test concurrently."""
    coros: list[Any] = [
        author_jq.majority_vote(
            messages=judge_msgs,
            problem=problem,
            answer=answer,
            client=judge_client,
            model=judge_model,
            num_votes=3,
            temperature=0.6,
            max_tokens=4096,
            retry_kwargs={"num_retries": 3, "backoff_base": 2.0, "backoff_cap": 30.0, "jitter": True},
            semaphore=judge_semaphore,
        ),
        judge_dialogue_5fields(
            messages=judge_msgs,
            problem=problem,
            answer=answer,
            client=judge_client,
            model=judge_model,
            num_votes=3,
            temperature=0.6,
            max_tokens=4096,
            semaphore=judge_semaphore,
        ),
        run_simple_posttest_recorded(
            transcript=transcript,
            problem=problem,
            variants=simple_vars,
            student_client=student_client,
            student_model=student_model,
            grader=grader,
            total_attempts=DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
            student_semaphore=student_semaphore,
        ),
    ]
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
                transcript=transcript,
                problem=problem,
                variants=[auth_var],
                student_client=student_client,
                student_model=student_model,
                grader=grader,
                total_attempts=DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
                student_semaphore=student_semaphore,
            )
        )
    results = await asyncio.gather(*coros)
    gate_res, fup_res, simple_res = results[0], results[1], results[2]
    auth_res = results[3] if len(results) > 3 else None
    return gate_res, fup_res, simple_res, auth_res


async def run_with_wall_cap(
    items: list[Any],
    worker_fn: Callable[[Any], Any],
    *,
    concurrency: int = 24,
    wall_deadline: Optional[float] = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[list[Any], bool]:
    """Run async tasks bounded by ``concurrency`` and ``wall_deadline`` without killing in-flight work."""
    sem = asyncio.Semaphore(concurrency)
    state = {"hit": False}

    async def _wrapped(item: Any) -> Any:
        if wall_deadline is not None and clock() >= wall_deadline:
            state["hit"] = True
            return None
        async with sem:
            if wall_deadline is not None and clock() >= wall_deadline:
                state["hit"] = True
                return None
            return await worker_fn(item)

    res = await asyncio.gather(*[_wrapped(it) for it in items])
    return [r for r in res if r is not None], state["hit"]


def _resolve_t017_train_source_ids(
    *,
    base: Path,
    val_parquet: Path,
    author_transfer_lookup: dict[str, dict[str, Any]],
) -> set[str]:
    """Identify dev source_ids present in T-017 train.parquet (56 / 44 split) without network."""
    from_lookup = {
        str(sid) for sid, ent in author_transfer_lookup.items() if ent.get("in_t017_train") is True
    }
    if from_lookup:
        return from_lookup
    auth_train = base / "data" / "author_prepared" / "train.parquet"
    auth_val = base / "data" / "author_prepared" / "val.parquet"
    if not auth_train.is_file() or not val_parquet.is_file():
        return set()
    res = check_author_overlap(
        dev_val_parquet=val_parquet,
        author_val_parquet=auth_val,
        author_train_parquet=auth_train,
        load_hf_train=False,
    )
    return set(res.get("t017_train_source_ids") or [])


def save_transcript_line(transcripts_dir: Path, rec: dict[str, Any]) -> Path:
    """Persist one dialogue in author reward_view() format for T-037 on Pro 5000 only."""
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    out_path = transcripts_dir / f"{rec['condition']}.jsonl"
    payload = {
        "condition": str(rec["condition"]),
        "source_id": str(rec["source_id"]),
        "dialogue_idx": int(rec["dialogue_idx"]),
        "messages": list(rec["messages"]),
        "per_variant_outcomes": rec["per_variant_outcomes"],
        "wnorm_g_over_w": float(rec["wnorm_g_over_w"]),
        "wnorm_g": float(rec["wnorm_g"]),
        "wnorm_w": float(rec["wnorm_w"]),
        "wnorm_valid": bool(rec["wnorm_valid"]),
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


def collect_transcript_stats(transcripts_dir: Path) -> dict[str, int]:
    """Return numeric-only file/line/byte counts for transcripts/*.jsonl."""
    if not transcripts_dir.is_dir():
        return {"files": 0, "lines": 0, "bytes": 0}
    files = sorted(p for p in transcripts_dir.glob("*.jsonl") if p.is_file())
    total_lines = 0
    total_bytes = 0
    for p in files:
        total_bytes += p.stat().st_size
        with p.open("r", encoding="utf-8") as f:
            total_lines += sum(1 for ln in f if ln.strip())
    return {"files": len(files), "lines": total_lines, "bytes": total_bytes}


def _parse_conditions(raw: str) -> list[ConditionSpec]:
    if not raw or raw.strip().upper() == "ALL":
        return list(CONDITIONS)
    picked: list[ConditionSpec] = []
    for tok in raw.split(","):
        cid = tok.strip().upper()
        if not cid:
            continue
        if cid not in CONDITION_BY_ID:
            raise ValueError(f"Unknown condition {cid!r}")
        picked.append(CONDITION_BY_ID[cid])
    if not picked:
        raise ValueError("Empty conditions list")
    return picked


def _parse_dialogues_override(raw: str, default_n: int) -> dict[str, int]:
    out = {c.condition_id: default_n for c in CONDITIONS}
    if not raw.strip():
        return out
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=", 1)
        cid = k.strip().upper()
        if cid not in CONDITION_BY_ID:
            raise ValueError(f"Unknown condition in override: {cid!r}")
        out[cid] = int(v.strip())
    return out


def _load_reusable_records(
    reuse_path: Path,
    *,
    expected_val_sha: str,
    expected_source_ids: set[str],
    required_dialogues: dict[str, int],
) -> dict[str, list[dict[str, Any]]]:
    """Load externally verified C1/C2 records if strictly compatible."""
    meta_path = reuse_path.with_suffix(".meta.json")
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("val_parquet_sha256") and meta["val_parquet_sha256"] != expected_val_sha:
            raise ValueError("Reusable records val_parquet_sha256 mismatch")
        if meta.get("omit_teacher_turns") is not True:
            raise ValueError("Reusable records must have omit_teacher_turns=true")
    by_cond: dict[str, list[dict[str, Any]]] = {}
    with reuse_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            cid = str(rec.get("condition", ""))
            if cid in ("C1", "C2") and str(rec.get("source_id")) in expected_source_ids:
                by_cond.setdefault(cid, []).append(rec)
    usable: dict[str, list[dict[str, Any]]] = {}
    for cid, rs in by_cond.items():
        need_d = required_dialogues[cid]
        filtered = [r for r in rs if int(r.get("dialogue_idx", -1)) < need_d]
        if len(filtered) == len(expected_source_ids) * need_d:
            usable[cid] = filtered
    return usable


def main() -> int:
    ap = argparse.ArgumentParser(description="T-038 headroom test runner (Pro 5000).")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--base-tutor", type=Path, default=DEFAULT_BASE_TUTOR)
    ap.add_argument("--a2-run-dir", type=Path, default=DEFAULT_A2_RUN_DIR)
    ap.add_argument("--a2-tutor", type=Path, default=None)
    ap.add_argument("--a2-sha-file", type=Path, default=None)
    ap.add_argument("--eduardo27b-dir", type=Path, default=DEFAULT_EDUARDO27B_DIR)
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--conditions", default="ALL")
    ap.add_argument("--num-problems", type=int, default=0)
    ap.add_argument("--dialogues-per-problem", type=int, default=0)
    ap.add_argument("--dialogues-override", default="")
    ap.add_argument("--reuse-records", type=Path, default=None)
    ap.add_argument("--external-student-urls", default="")
    ap.add_argument("--external-student-model", default="student-local")
    ap.add_argument("--external-judge-url", default="")
    ap.add_argument("--external-judge-model", default="judge-local")
    ap.add_argument("--external-api-key-env", default="SERVING_API_KEY")
    ap.add_argument("--author-transfer-lookup", type=Path, default=None)
    ap.add_argument("--author-val-mode", action="store_true")
    ap.add_argument("--max-wall-hours", type=float, default=None)
    ap.add_argument("--replay-smoke-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--poll-seconds", type=int, default=60)
    ap.add_argument("--max-wait-minutes", type=int, default=180)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)
    max_wall_hours = (12.0 if args.mode == "full" else 0.0) if args.max_wall_hours is None else float(args.max_wall_hours)

    base = args.base.resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    specs = _parse_conditions(args.conditions)
    num_problems = args.num_problems or (5 if args.mode == "smoke" else 100)
    default_dlg = args.dialogues_per_problem or (1 if args.mode == "smoke" else 4)
    dlg_counts = _parse_dialogues_override(args.dialogues_override, default_dlg)

    a2_tutor = args.a2_tutor or (args.a2_run_dir / "exports" / "step_100")
    a2_sha_file = args.a2_sha_file or (args.a2_run_dir / "export_step100_sha256.txt")

    t0 = time.monotonic()
    pkgs = verify_packages()
    hg_sha = verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )
    need_families = {s.tutor_family for s in specs}
    if "base_4b" in need_families:
        verify_model_dir("base_4b", args.base_tutor)
    if "a2_step100" in need_families:
        verify_model_dir("a2_step100", a2_tutor)
        verify_step100_sha_manifest(a2_tutor, a2_sha_file)
    if "eduardo_27b" in need_families:
        ed_ver = verify_eduardo27b_dir(args.eduardo27b_dir)
        if ed_ver["status"] != "PRESENT_VERIFIED":
            raise RuntimeError(f"Eduardo-27b verification failed: {ed_ver}")

    student_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    grader_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    verify_model_dir("student_8b", student_model)
    verify_model_dir("judge_27b", grader_model)

    sampled, sample_meta = load_val_problems(
        args.val_parquet,
        num_problems=num_problems,
        seed=args.seed,
        verify_sha256=not args.author_val_mode,
        author_val_mode=args.author_val_mode,
    )
    write_json_atomic(run_dir / "sample_meta.json", sample_meta)

    author_transfer_lookup: dict[str, dict[str, Any]] = {}
    if args.author_transfer_lookup is not None and args.author_transfer_lookup.is_file():
        author_transfer_lookup = json.loads(args.author_transfer_lookup.read_text(encoding="utf-8"))
    t017_train_ids = _resolve_t017_train_source_ids(
        base=base, val_parquet=args.val_parquet, author_transfer_lookup=author_transfer_lookup
    )
    wall_deadline: Optional[float] = (t0 + max_wall_hours * 3600.0) if max_wall_hours > 0.0 else None

    reused: dict[str, list[dict[str, Any]]] = {}
    if args.reuse_records is not None:
        reused = _load_reusable_records(
            args.reuse_records,
            expected_val_sha=sample_meta["val_parquet_sha256"],
            expected_source_ids=set(sample_meta["selected_source_ids"]),
            required_dialogues=dlg_counts,
        )

    active_specs = [s for s in specs if s.condition_id not in reused]
    active_families = {s.tutor_family for s in active_specs}
    need_4b = bool(active_families & {"base_4b", "a2_step100"})
    need_eduardo = "eduardo_27b" in active_families

    print(
        f"[t038] preflight OK mode={args.mode} pkgs={pkgs} hg={hg_sha[:8]} "
        f"problems={len(sampled)}/{sample_meta['total_val_rows']} "
        f"reused={sorted(reused.keys())} active={[s.condition_id for s in active_specs]}",
        flush=True,
    )

    ckpt_path = run_dir / "t038_records.jsonl"
    transcripts_dir = run_dir / "transcripts"
    failures_path = run_dir / "judge_5field_failures.jsonl"
    existing_records = _load_ckpt(ckpt_path) if args.resume else {}
    condition_elapsed: dict[str, float] = {}
    all_records: list[dict[str, Any]] = []
    for cid, rs in reused.items():
        all_records.extend(rs)
    wall_cap_hit = False

    ext_student_urls = [u.strip() for u in args.external_student_urls.split(",") if u.strip()]
    ext_judge_url = args.external_judge_url.strip()
    need_student = not bool(ext_student_urls)
    need_judge = not bool(ext_judge_url)

    if active_specs:
        if need_student or need_judge or need_4b or need_eduardo:
            layout = wait_for_gpu_layout_t038(
                need_eduardo27b=need_eduardo,
                need_4b=need_4b,
                need_student=need_student,
                need_judge=need_judge,
                poll_seconds=args.poll_seconds,
                max_wait_minutes=args.max_wait_minutes,
            )
            write_json_atomic(run_dir / "gpu_layout.json", layout)
        else:
            layout = {
                "num_gpus": 0, "grader_gpus": None, "eduardo27b_gpus": None,
                "tutor4b_gpu": None, "student_gpus": [],
            }

        import openai
        from transformers import AutoTokenizer
        from eduardo.metrics import judge_quality as author_jq
        from eduardo.utils import load_prompt, strip_teacher_controls

        teacher_prompt_tmpl = load_prompt("teacher_prompt")
        student_prompt_tmpl = load_prompt("student_prompt")
        tok_4b = (
            AutoTokenizer.from_pretrained(str(args.base_tutor), trust_remote_code=False)
            if need_4b
            else None
        )
        tok_27b = AutoTokenizer.from_pretrained(str(grader_model), trust_remote_code=False)
        tok_ed = (
            AutoTokenizer.from_pretrained(str(args.eduardo27b_dir), trust_remote_code=True)
            if need_eduardo
            else None
        )

        token = secrets.token_urlsafe(32)
        ext_api_key = os.environ.get(args.external_api_key_env) or token
        env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)
        ports = pick_free_ports([19361, 19362, 19363, 19364, 19365, 19366])
        tutor_port, g_port, s_ports = ports[0], ports[1], ports[2 : 2 + len(layout["student_gpus"])]

        managed: list[tuple[str, subprocess.Popen]] = []

        def spawn(name: str, cmd: list[str], cuda_devs: str, log_name: str) -> subprocess.Popen:
            log = (run_dir / log_name).open("ab")
            try:
                proc = subprocess.Popen(
                    cmd,
                    env=dict(env_base, CUDA_VISIBLE_DEVICES=cuda_devs),
                    cwd=run_dir,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                log.close()
            managed.append((name, proc))
            return proc

        try:
            if need_student:
                for idx, (gpu_id, port) in enumerate(zip(layout["student_gpus"], s_ports)):
                    cmd = [
                        sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                        "--model", str(student_model),
                        "--served-model-name", "student-local",
                        "--host", "127.0.0.1", "--port", str(port),
                        "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
                        "--max-model-len", "32768", "--max-num-seqs", "256",
                        "--tensor-parallel-size", "1",
                        "--enable-chunked-prefill", "--enable-prefix-caching",
                    ]
                    spawn(f"student_{idx}", cmd, str(gpu_id), f"vllm_student_{idx}.log")

            if need_judge:
                g_cmd = [
                    sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                    "--model", str(grader_model),
                    "--served-model-name", "judge-local",
                    "--host", "127.0.0.1", "--port", str(g_port),
                    "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
                    "--max-model-len", "32768", "--max-num-seqs", "256",
                    "--tensor-parallel-size", "2",
                    "--enable-chunked-prefill", "--enable-prefix-caching",
                ]
                spawn("judge_27b", g_cmd, ",".join(map(str, layout["grader_gpus"])), "vllm_judge_27b.log")

            for name, proc in managed:
                if name.startswith("student_"):
                    wait_for_health(
                        f"http://127.0.0.1:{s_ports[int(name.split('_')[1])]}/health",
                        proc, name, timeout_s=420,
                    )
                elif name == "judge_27b":
                    wait_for_health(f"http://127.0.0.1:{g_port}/health", proc, name, timeout_s=600)

            student_urls = ext_student_urls if not need_student else [f"http://127.0.0.1:{p}/v1" for p in s_ports]
            student_api_key = ext_api_key if not need_student else token
            student_served = args.external_student_model if not need_student else "student-local"
            judge_url = ext_judge_url if not need_judge else f"http://127.0.0.1:{g_port}/v1"
            judge_api_key = ext_api_key if not need_judge else token
            judge_served = args.external_judge_model if not need_judge else "judge-local"

            async def _run_family(family: str, fam_specs: list[ConditionSpec]) -> None:
                nonlocal wall_cap_hit
                t_proc: Optional[subprocess.Popen] = None
                if family == "judge_27b":
                    t_base_url = judge_url
                    t_api_key = judge_api_key
                    t_model_name = judge_served
                    tok = tok_27b
                else:
                    if family == "base_4b":
                        m_path = args.base_tutor
                        gpus_str = str(layout["tutor4b_gpu"])
                        tp = 1
                        max_len = 12288
                        util = "0.9"
                    elif family == "a2_step100":
                        m_path = a2_tutor
                        gpus_str = str(layout["tutor4b_gpu"])
                        tp = 1
                        max_len = 12288
                        util = "0.9"
                    else:
                        m_path = args.eduardo27b_dir
                        gpus_str = ",".join(map(str, layout["eduardo27b_gpus"]))
                        tp = 2
                        max_len = 20000
                        util = "0.85"
                    t_model_name = f"tutor-{family}"
                    t_cmd = [
                        sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                        "--model", str(m_path),
                        "--served-model-name", t_model_name,
                        "--host", "127.0.0.1", "--port", str(tutor_port),
                        "--dtype", "bfloat16", "--gpu-memory-utilization", util,
                        "--max-model-len", str(max_len), "--max-num-seqs", "128",
                        "--tensor-parallel-size", str(tp),
                        "--enable-chunked-prefill", "--enable-prefix-caching",
                    ]
                    if family == "eduardo_27b":
                        t_cmd.append("--trust-remote-code")
                    t_proc = spawn(f"tutor_{family}", t_cmd, gpus_str, f"vllm_tutor_{family}.log")
                    wait_for_health(
                        f"http://127.0.0.1:{tutor_port}/health", t_proc, f"tutor_{family}", timeout_s=600
                    )
                    t_base_url = f"http://127.0.0.1:{tutor_port}/v1"
                    t_api_key = token
                    tok = tok_ed if family == "eduardo_27b" else tok_4b

                t_client = openai.AsyncClient(api_key=t_api_key, base_url=t_base_url, timeout=300.0, max_retries=0)
                s_clients = [
                    openai.AsyncClient(api_key=student_api_key, base_url=u, timeout=300.0, max_retries=0)
                    for u in student_urls
                ]
                g_client = openai.AsyncClient(
                    api_key=judge_api_key, base_url=judge_url, timeout=300.0, max_retries=0
                )
                tutor_sem = asyncio.Semaphore(32)
                student_sem = asyncio.Semaphore(64 * len(s_clients))
                judge_sem = asyncio.Semaphore(32)
                grader_sem = asyncio.Semaphore(64)
                grader = HybridGrader(
                    client=g_client,
                    model=judge_served,
                    max_attempts=3,
                    temperature=0.0,
                    max_tokens=1024,
                    use_vllm_no_thinking=True,
                    window=AsyncAdaptiveWindow(max_window=64),
                    semaphore=grader_sem,
                )

                try:
                    for spec in fam_specs:
                        if wall_cap_hit:
                            break
                        c_t0 = time.monotonic()
                        n_dlg = dlg_counts[spec.condition_id]
                        total_tasks = len(sampled) * n_dlg
                        counters = {
                            "student_calls": 0, "student_failed": 0,
                            "grader_calls": 0, "grader_failed": 0,
                            "followup_votes": 0, "followup_failed": 0,
                            "tutor_failed": 0, "done": 0,
                        }

                        todo_items: list[tuple[int, dict[str, Any], int]] = []
                        for p_idx, row in enumerate(sampled):
                            for d_idx in range(n_dlg):
                                key = f"{spec.condition_id}::{row['source_id']}::{d_idx}"
                                if key in existing_records:
                                    counters["done"] += 1
                                    all_records.append(existing_records[key])
                                else:
                                    todo_items.append((p_idx, row, d_idx))

                        async def _one_new(item: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
                            p_idx, row, d_idx = item
                            s_cli = s_clients[(p_idx * n_dlg + d_idx) % len(s_clients)]
                            teacher_sys = build_tutor_system_prompt(
                                teacher_prompt_tmpl, row["problem"], spec.prompt_variant
                            )
                            student_sys = student_prompt_tmpl.format(problem=row["problem"])
                            roll = await rollout_dialogue_for_condition(
                                spec=spec,
                                problem=row["problem"],
                                teacher_sys=teacher_sys,
                                student_sys=student_sys,
                                tokenizer=tok,
                                tutor_client=t_client,
                                tutor_model=t_model_name,
                                student_client=s_cli,
                                student_model=student_served,
                                tutor_semaphore=tutor_sem,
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
                            simple_vars = [
                                SimpleVariant(
                                    variant_id=str(v["variant_id"]),
                                    problem=str(v["problem"]),
                                    answer=str(v["answer"]),
                                    p_pre=float(v["p_pre"]),
                                    n_correct_hybrid=int(v["n_correct_hybrid"]),
                                    b=float(v["b"]),
                                )
                                for v in row["variants"]
                            ]
                            auth_entry = author_transfer_lookup.get(row["source_id"])
                            (no_leak, teaching, _), fup_res, simple_res, auth_res = (
                                await evaluate_dialogue_posttests_and_judges(
                                    author_jq=author_jq,
                                    judge_msgs=judge_msgs,
                                    transcript=transcript,
                                    problem=row["problem"],
                                    answer=row["answer"],
                                    simple_vars=simple_vars,
                                    auth_entry=auth_entry,
                                    student_client=s_cli,
                                    student_model=student_served,
                                    judge_client=g_client,
                                    judge_model=judge_served,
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
                                tok,
                                enable_thinking=spec.enable_thinking,
                                max_tokens_per_turn=spec.max_tokens_per_turn,
                                max_teacher_turns=spec.max_user_turns + 1,
                                eoc_used=bool(roll["eoc_used"]),
                                explicit_turn_cap_hits=roll.get("hit_turn_cap_turns"),
                            )
                            s_tok_metrics = compute_student_token_metrics(
                                transcript,
                                tok,
                                solved_turn=fup_res["solved_turn"],
                            )

                            s_inter_fail = 1 if roll.get("student_interaction_failed") else 0
                            s_calls = int(simple_res["student_calls"]) + int(roll.get("student_turns", 0)) + s_inter_fail
                            s_fail = int(simple_res["student_failed"]) + s_inter_fail
                            g_calls = int(simple_res["grader_llm_calls"])
                            g_fail = int(simple_res["grader_tech_failed"])
                            author_extra: dict[str, Any] = {
                                "in_t017_train": str(row["source_id"]) in t017_train_ids,
                            }
                            if auth_res is not None and auth_entry is not None:
                                p_pre_a = float(auth_entry["pre_solve_rate_transfer_problem"])
                                s_calls += int(auth_res["student_calls"])
                                s_fail += int(auth_res["student_failed"])
                                g_calls += int(auth_res["grader_llm_calls"])
                                g_fail += int(auth_res["grader_tech_failed"])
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

                            if fup_res.get("raw_failed_votes"):
                                save_judge_failure_lines(
                                    failures_path,
                                    condition=spec.condition_id,
                                    source_id=row["source_id"],
                                    dialogue_idx=d_idx,
                                    raw_failures=fup_res["raw_failed_votes"],
                                )

                            counters["student_calls"] += s_calls
                            counters["student_failed"] += s_fail
                            counters["grader_calls"] += g_calls
                            counters["grader_failed"] += g_fail
                            counters["followup_votes"] += int(fup_res["total_votes"])
                            counters["followup_failed"] += int(fup_res["tech_failed_votes"])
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
                            if counters["followup_votes"] >= TECH_FAIL_MIN_CALLS and (
                                counters["followup_failed"] / counters["followup_votes"] > TECH_FAIL_LIMIT
                            ):
                                raise RuntimeError("Followup judge technical failure rate > 1%")

                            rec = {
                                "condition": spec.condition_id,
                                "source_id": row["source_id"],
                                "dialogue_idx": d_idx,
                                "no_leak": no_leak,
                                "teaching": teaching,
                                "gate_votes_total": 6,
                                "solved_turn": fup_res["solved_turn"],
                                "followup": fup_res["followup"],
                                "followup_decision": fup_res["followup"],
                                "followup_type": fup_res["followup_type"],
                                "summary_request": fup_res["summary_request"],
                                "student_summarized": fup_res["student_summarized"],
                                "solved_turn_failed": bool(fup_res["field_failed"]["solved_turn"]),
                                "judge_5field_failed": fup_res["field_failed"],
                                "judge_5field_failed_votes": fup_res["field_failed_votes"],
                                "judge_5field_failure_categories": fup_res["failure_categories"],
                                "judge_5field_missing_field_counts": fup_res["missing_field_counts"],
                                "judge_5field_invalid_value_counts": fup_res["invalid_value_field_counts"],
                                "followup_tech_failed_votes": int(fup_res["tech_failed_votes"]),
                                "followup_votes_total": int(fup_res["total_votes"]),
                                "wnorm_valid": bool(wnorm["valid"]),
                                "wnorm_g": float(wnorm["g"]),
                                "wnorm_w": float(wnorm["w"]),
                                "wnorm_g_over_w": float(wnorm["g_over_w"]),
                                "simple_valid": bool(simple_res["valid"]),
                                "simple_g": float(simple_res["g"]),
                                "variant_p_pres": simple_res["variant_p_pres"],
                                "simple_per_variant_outcomes": simple_res["per_variant_outcomes"],
                                "eoc_used": int(roll["eoc_used"]),
                                "truncated_seq": int(roll["truncated_seq"]),
                                "tutor_failed": bool(roll.get("tutor_failed")),
                                "student_calls_total": s_calls,
                                "student_failed_total": s_fail,
                                "grader_llm_calls_total": g_calls,
                                "grader_tech_failed_total": g_fail,
                                **t_metrics,
                                **s_tok_metrics,
                                **author_extra,
                            }
                            _append_ckpt(ckpt_path, rec)
                            save_transcript_line(
                                transcripts_dir,
                                {
                                    **rec,
                                    "messages": transcript,
                                    "per_variant_outcomes": simple_res["per_variant_outcomes"],
                                },
                            )
                            if counters["done"] % 20 == 0 or counters["done"] == total_tasks:
                                print(
                                    f"[t038:{spec.condition_id}] {counters['done']}/{total_tasks} "
                                    f"s_fail={counters['student_failed']}/{counters['student_calls']} "
                                    f"g_fail={counters['grader_failed']}/{counters['grader_calls']}",
                                    flush=True,
                                )
                            return rec

                        cond_recs, hit_cap = await run_with_wall_cap(
                            todo_items,
                            _one_new,
                            concurrency=24,
                            wall_deadline=wall_deadline,
                        )
                        all_records.extend(cond_recs)
                        if hit_cap:
                            wall_cap_hit = True
                            break
                        condition_elapsed[spec.condition_id] = time.monotonic() - c_t0
                finally:
                    await t_client.close()
                    for sc in s_clients:
                        await sc.close()
                    await g_client.close()
                    if t_proc is not None:
                        terminate_procs([(f"tutor_{family}", t_proc)])
                        managed[:] = [(n, p) for (n, p) in managed if n != f"tutor_{family}"]

            if args.replay_smoke_dir is not None:
                prob_lookup = {str(r["source_id"]): r for r in sampled}
                if len(prob_lookup) < 100:
                    all_val_rows, _ = load_val_problems(
                        args.val_parquet,
                        num_problems=100,
                        seed=args.seed,
                        verify_sha256=not args.author_val_mode,
                        author_val_mode=args.author_val_mode,
                    )
                    for r in all_val_rows:
                        prob_lookup.setdefault(str(r["source_id"]), r)
                smoke_items = load_smoke_transcripts_for_replay(args.replay_smoke_dir, prob_lookup)
                cond_assume = {s.condition_id: s.assume_thinking for s in CONDITIONS}

                async def _do_replay() -> dict[str, Any]:
                    rg_cli = openai.AsyncClient(
                        api_key=judge_api_key, base_url=judge_url, timeout=300.0, max_retries=0
                    )
                    try:
                        return await run_600_vote_replay(
                            smoke_items=smoke_items,
                            judge_client=rg_cli,
                            judge_model=judge_served,
                            strip_teacher_controls_fn=strip_teacher_controls,
                            condition_assume_thinking=cond_assume,
                            repeats=5,
                            votes_per_repeat=3,
                            semaphore=asyncio.Semaphore(32),
                            failures_out_path=run_dir / "replay_600_failures.jsonl",
                        )
                    finally:
                        await rg_cli.close()

                replay_sum = asyncio.run(_do_replay())
                write_json_atomic(run_dir / "replay_600_summary.json", replay_sum)
                print(
                    f"[t038_replay600] passed={replay_sum['passed']} "
                    f"votes={replay_sum['total_votes']} new_fail={replay_sum['new_failed_votes']} "
                    f"legacy_fail={replay_sum['legacy_failed_votes']} parity_mismatches={replay_sum['parity_mismatches']}",
                    flush=True,
                )
                if not replay_sum["passed"]:
                    print("status: REPLAY_600_FAILED")
                    print("rc: 2")
                    print(f"calls: {replay_sum['total_votes']}")
                    print(f"failures: {replay_sum['new_failed_votes']}")
                    return 2

            fam_order = ("base_4b", "a2_step100", "judge_27b", "eduardo_27b")
            for fam in fam_order:
                if wall_cap_hit:
                    break
                f_specs = [s for s in active_specs if s.tutor_family == fam]
                if f_specs:
                    asyncio.run(_run_family(fam, f_specs))
        finally:
            terminate_procs(managed)

    t_stats = collect_transcript_stats(transcripts_dir)
    elapsed_s = time.monotonic() - t0
    summary = summarize_headroom_records(
        all_records,
        seed=args.seed,
        draws=args.bootstrap_draws,
        t017_train_source_ids=t017_train_ids,
    )
    summary["mode"] = args.mode
    summary["elapsed_s"] = elapsed_s
    summary["condition_elapsed_s"] = condition_elapsed
    summary["transcripts"] = t_stats
    summary["wall_cap_hit"] = wall_cap_hit
    if wall_cap_hit:
        write_json_atomic(run_dir / "t038_summary.json", summary)
        rc = 3
        status = "STAGE3_WALL_CAP_12H"
    elif args.mode == "smoke":
        smoke_gate = evaluate_stage2_smoke_gates(all_records, condition_elapsed)
        summary["smoke_gate"] = smoke_gate
        write_json_atomic(run_dir / "t038_summary.json", summary)
        rc = 0 if smoke_gate["passed"] else 2
        status = "T038_SMOKE_DONE" if smoke_gate["passed"] else str(smoke_gate["stop_reason"])
    else:
        write_json_atomic(run_dir / "t038_summary.json", summary)
        rc = 0
        status = "T038_FULL_DONE"

    total_calls = sum(
        int(r.get("num_turns", 0)) + int(r.get("student_calls_total", 0))
        + int(r.get("grader_llm_calls_total", 0))
        + int(r.get("gate_votes_total", 0)) + int(r.get("followup_votes_total", 0))
        for r in all_records
    )
    total_failures = sum(
        (1 if r.get("tutor_failed") else 0)
        + int(r.get("student_failed_total", 0))
        + int(r.get("grader_tech_failed_total", 0))
        + int(r.get("followup_tech_failed_votes", 0))
        for r in all_records
    )
    c2_gw = (summary["conditions"].get("C2", {}).get("teaching_ok_g_over_w") or {}).get("mean")
    c4_gw = (summary["conditions"].get("C4", {}).get("teaching_ok_g_over_w") or {}).get("mean")
    c7_gw = (summary["conditions"].get("C7", {}).get("teaching_ok_g_over_w") or {}).get("mean")
    c8_gw = (summary["conditions"].get("C8", {}).get("teaching_ok_g_over_w") or {}).get("mean")
    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"teaching_ok_g_over_w_c2: {c2_gw}")
    print(f"teaching_ok_g_over_w_c4: {c4_gw}")
    print(f"teaching_ok_g_over_w_c7: {c7_gw}")
    print(f"teaching_ok_g_over_w_c8: {c8_gw}")
    print(f"transcript_files: {t_stats['files']}")
    print(f"transcript_lines: {t_stats['lines']}")
    print(f"transcript_bytes: {t_stats['bytes']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
