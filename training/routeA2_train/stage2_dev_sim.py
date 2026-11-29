"""Pro 5000 Stage 2 dev-set simulation for T-035 (Route A-2, select lambda_len).

Reuses T-024's ``stage2_dev_sim.py`` GPU allocation, vLLM serving, and hybrid
grader infrastructure, with two key Route A-2 upgrades:
  1. Multi-turn rollout uses incremental raw-prompt continuation via vLLM
     ``/v1/completions`` (matching veRL ``ToolAgentLoop`` token concatenation
     so unfinished thinking is NEVER re-rendered as visible assistant history).
     Stored ``transcript`` messages decode ``raw_text`` with
     ``skip_special_tokens=True`` (identical to ``ToolAgentLoop``; preserves
     ``<think>`` and ``</think>`` in Qwen3.5-4B).
  2. Each dialogue runs BOTH post-tests:
       - New 16-attempt equal-weight ``simple`` post-test (per-variant outcomes
         recorded for seed-42 within-group split-half reliability), AND
       - Route A ``ladder_rasch`` 8-climb post-test (per-climb observations
         recorded for 4+4 within-group split-half reliability),
     plus author's split gates (``no_leak`` & ``teaching``, 3 votes each).

Privacy guarantee:
    Never prints or writes problem statements, answers, dialogues, or student
    responses to stdout, stderr, checkpoints, or summary JSON files.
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

from training.routeA_reward.hybrid_grader import (
    AsyncAdaptiveWindow,
    HybridGrader,
    verify_hybrid_grader_sha256,
)
from training.routeA_reward.ladder import LadderVariant
from training.routeA_reward.simple_reward import (
    DEFAULT_LAMBDA_LEAK,
    DEFAULT_LAMBDA_LEN,
    DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
    SimpleVariant,
    allocate_simple_attempts,
    compute_teacher_length_u,
)
from training.routeA_reward.stage2_dev_sim import (
    DEFAULT_BASE,
    DEFAULT_BASE_TUTOR,
    END_OF_CONVERSATION,
    EXPECTED_HYBRID_GRADER_SHA256,
    MAX_USER_TURNS,
    MIN_TEACHER_TURNS_BEFORE_EOC,
    STUDENT_FINAL_MAX_TOKENS,
    STUDENT_FINAL_TEMP,
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_OPENING_TEMPLATE,
    TUTOR_MAX_RESPONSE_LENGTH,
    TUTOR_MAX_TOKENS_PER_TURN,
    TUTOR_TEMPERATURE,
    TUTOR_VLLM_MAX_MODEL_LEN,
    build_clean_env,
    file_sha256,
    pick_free_ports,
    resolve_local_model,
    terminate_procs,
    verify_model_dir,
    verify_packages,
    wait_for_gpu_layout,
    wait_for_health,
    write_json_atomic,
)
from training.routeA2_train.stage2_analysis import (
    select_lambda_len,
    summarize_model_stage2,
)

DEFAULT_ROUTEA_STEP100_TUTOR = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/"
    "t026_stage3_formal_20261126_140508/exports/step_100"
)
EXPECTED_ROUTEA_STEP100_WEIGHTS_SHA256 = (
    "9411088e35efc7106fa0f7ed2d9cc3990bfebb4180faa6f3bab2dce7501a96dd"
)
DEFAULT_VAL_PARQUET = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/data/routeA2_t035/val.parquet"
)
EXPECTED_VAL_PARQUET_SHA256 = (
    "5be59e11ea3fbf38d09c7e7c62412e0ba09ee8fd2c2e7ff2235adaa76ade7a0f"
)

NUM_DEV_SAMPLE = 40
SAMPLE_SEED = 42
DIALOGUES_PER_PROBLEM = 8
LADDER_CLIMBS = 8
TECH_FAIL_LIMIT = 0.01
TECH_FAIL_MIN_CALLS = 100


def load_and_sample_dev_problems(
    val_parquet: Path,
    *,
    num_sample: int = NUM_DEV_SAMPLE,
    seed: int = SAMPLE_SEED,
    verify_sha256: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load val.parquet (100 rows), drop ceiling groups, sample 40 problems with seed 42."""
    import pandas as pd

    sha = file_sha256(val_parquet)
    if verify_sha256 and sha != EXPECTED_VAL_PARQUET_SHA256:
        raise ValueError(
            f"val.parquet SHA-256 mismatch: got {sha}, expected {EXPECTED_VAL_PARQUET_SHA256}"
        )

    df = pd.read_parquet(val_parquet)
    total_rows = len(df)
    non_ceiling: list[dict[str, Any]] = []
    n_ceiling = 0

    for idx in range(total_rows):
        ei_raw = df.iloc[idx]["extra_info"]
        ei = dict(ei_raw) if isinstance(ei_raw, dict) else json.loads(str(ei_raw))
        raw_vars = ei.get("variants")
        variants = json.loads(raw_vars) if isinstance(raw_vars, str) else list(raw_vars)
        if all(int(v["n_correct_hybrid"]) >= 15 for v in variants):
            n_ceiling += 1
            continue
        bs = [float(v["b"]) for v in variants]
        b_span = (max(bs) - min(bs)) if bs else 0.0
        is_floor = all(int(v["n_correct_hybrid"]) <= 1 for v in variants)
        is_narrow = b_span < 0.5
        non_ceiling.append(
            {
                "row_idx": idx,
                "source_id": str(ei["source_id"]),
                "problem": str(ei["problem"]),
                "answer": str(ei["answer"]),
                "variants": variants,
                "is_floor_group": is_floor,
                "is_narrow_span_group": is_narrow,
                "b_span": b_span,
            }
        )

    if len(non_ceiling) < num_sample:
        raise ValueError(
            f"Only {len(non_ceiling)} non-ceiling dev problems available, need {num_sample}"
        )

    rng = random.Random(seed)
    sampled = rng.sample(non_ceiling, num_sample)
    meta = {
        "val_parquet": str(val_parquet),
        "val_parquet_sha256": sha,
        "total_val_rows": total_rows,
        "ceiling_dropped": n_ceiling,
        "non_ceiling_pool": len(non_ceiling),
        "sampled_count": len(sampled),
        "sample_seed": seed,
        "sampled_floor_count": sum(1 for r in sampled if r["is_floor_group"]),
        "sampled_narrow_span_count": sum(1 for r in sampled if r["is_narrow_span_group"]),
        "sampled_source_ids": [r["source_id"] for r in sampled],
    }
    return sampled, meta


def render_initial_prompt(
    tokenizer: Any,
    teacher_sys: str,
    student_opening: str,
) -> str:
    """Render initial [system, user] prompt with add_generation_prompt & enable_thinking=True."""
    return str(
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": teacher_sys},
                {"role": "user", "content": student_opening},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    )


def render_user_turn_delta(tokenizer: Any, student_reply: str) -> str:
    """Render only the incremental user turn + next assistant generation prefix.

    Qwen3.5's chat template raises on a system-only message list ("No user query
    found"), and with no system message it starts directly at ``<|im_start|>user``,
    so rendering ``[user]`` alone yields exactly the incremental delta (like veRL
    ``ToolAgentLoop.apply_chat_template(..., remove_system_prompt=True)``). Prior
    assistant turns are never re-rendered.
    """
    out = str(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": student_reply}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    )
    if not out.startswith("<|im_start|>user"):
        raise RuntimeError("unexpected chat template prefix for a user-only message list")
    return out


async def rollout_one_dialogue_agent_loop(
    *,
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
    max_user_turns: int = MAX_USER_TURNS,
    min_teacher_turns_before_eoc: int = MIN_TEACHER_TURNS_BEFORE_EOC,
) -> dict[str, Any]:
    """Generate one multi-turn dialogue matching veRL ToolAgentLoop token concatenation."""
    from eduardo.utils import call_openai_with_retries

    student_opening = STUDENT_OPENING_TEMPLATE.format(problem=problem)
    prompt_str = render_initial_prompt(tokenizer, teacher_sys, student_opening)
    initial_prompt_tokens = len(tokenizer.encode(prompt_str, add_special_tokens=False))
    transcript: list[dict[str, str]] = [{"role": "user", "content": student_opening}]

    used_response_tokens = 0
    teacher_turns = 0
    student_turns = 0
    eoc_used = False
    truncated_seq = False
    student_failed = False

    async def _call_tutor_raw(p_str: str, max_tokens: int) -> Optional[str]:
        # Returns raw text; a naturally finished turn (finish_reason == "stop") ends with
        # <|im_end|> (the EOS token veRL keeps in response_ids); length-truncated turns do not.
        try:
            resp = await tutor_client.completions.create(
                model=tutor_model,
                prompt=p_str,
                temperature=TUTOR_TEMPERATURE,
                max_tokens=max_tokens,
                extra_body={
                    "skip_special_tokens": False,
                    "include_stop_str_in_output": True,
                },
            )
        except Exception as exc:
            msg = str(exc).lower()
            if getattr(exc, "status_code", None) == 400 and (
                "maximum context length" in msg or "context_length_exceeded" in msg
            ):
                return None
            raise
        text = resp.choices[0].text or ""
        if getattr(resp.choices[0], "finish_reason", None) == "stop" and not text.endswith("<|im_end|>"):
            text += "<|im_end|>"
        return text

    async def _call_student(msgs: list[dict[str, str]]) -> str:
        resp = await student_client.chat.completions.create(
            model=student_model,
            messages=msgs,
            temperature=STUDENT_INTERACTION_TEMP,
            max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
        )
        return (resp.choices[0].message.content or "").strip()

    for turn_idx in range(max_user_turns + 1):
        remaining = TUTOR_MAX_RESPONSE_LENGTH - used_response_tokens
        if remaining <= 0:
            truncated_seq = True
            break
        turn_max_tokens = min(TUTOR_MAX_TOKENS_PER_TURN, remaining)

        raw_text = await call_openai_with_retries(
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
        if raw_text is None:
            truncated_seq = True
            break

        # Append raw_text directly to prompt_str (exact ToolAgentLoop continuation;
        # unfinished thinking is NEVER re-rendered as visible assistant history).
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
        if END_OF_CONVERSATION in clean_text and n_prior >= min_teacher_turns_before_eoc:
            eoc_used = True
            break

        if turn_idx >= max_user_turns:
            break
        if used_response_tokens >= TUTOR_MAX_RESPONSE_LENGTH:
            truncated_seq = True
            break

        # Student sees masked teacher turns (identical to EduardoInteraction).
        student_msgs: list[dict[str, str]] = [{"role": "system", "content": student_sys}]
        for m in transcript:
            if m["role"] == "assistant":
                student_msgs.append(
                    {
                        "role": "user",
                        "content": strip_teacher_controls_fn(
                            m["content"], assume_thinking=True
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
        prompt_str += render_user_turn_delta(tokenizer, student_reply)
        used_response_tokens = (
            len(tokenizer.encode(prompt_str, add_special_tokens=False))
            - initial_prompt_tokens
        )
        if used_response_tokens >= TUTOR_MAX_RESPONSE_LENGTH:
            truncated_seq = True
            break

    return {
        "transcript": transcript,
        "teacher_turns": teacher_turns,
        "student_turns": student_turns,
        "eoc_used": eoc_used,
        "truncated_seq": truncated_seq,
        "student_interaction_failed": student_failed,
    }


async def run_simple_posttest_recorded(
    *,
    transcript: list[dict[str, str]],
    problem: str,
    variants: list[SimpleVariant],
    student_client: Any,
    student_model: str,
    grader: Any,
    total_attempts: int = DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
    student_semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """Run 16-attempt simple post-test and record per-variant [1/0/None] outcomes."""
    from eduardo.metrics import correctness as author_correctness
    from eduardo.utils import call_openai_with_retries

    alloc = allocate_simple_attempts(variants, total_attempts=total_attempts)
    p_bar_pre = sum(v.p_pre for v in variants) / len(variants)

    async def _eval_var(v: SimpleVariant, n_att: int) -> dict[str, Any]:
        final_msgs = author_correctness._build_final_attempt_messages(
            transcript,
            problem,
            transfer_problem=v.problem,
            omit_teacher_turns=True,
        )

        async def _one() -> Optional[str]:
            return await call_openai_with_retries(
                author_correctness._sample_once,
                student_client,
                student_model,
                final_msgs,
                STUDENT_FINAL_TEMP,
                STUDENT_FINAL_MAX_TOKENS,
                label="student_simple",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=True,
                fallback=None,
                semaphore=student_semaphore,
            )

        texts = await asyncio.gather(*[_one() for _ in range(n_att)])
        outcomes: list[Optional[int]] = []
        n_student_failed = 0
        n_llm_calls = 0
        n_llm_unknown = 0
        n_tech_failed = 0

        async def _grade_one(txt: Optional[str]) -> Optional[int]:
            nonlocal n_student_failed, n_llm_calls, n_llm_unknown, n_tech_failed
            if txt is None:
                n_student_failed += 1
                return None
            gr = await grader.grade(v.problem, v.answer, txt)
            if getattr(gr, "llm_called", False):
                n_llm_calls += 1
            if getattr(gr, "is_unknown", False):
                n_llm_unknown += 1
            if getattr(gr, "technical_failure", False):
                n_tech_failed += 1
                return None
            return 1 if bool(getattr(gr, "correct", False)) else 0

        outcomes = list(await asyncio.gather(*[_grade_one(t) for t in texts]))
        scored = [x for x in outcomes if x is not None]
        p_post = (sum(scored) / len(scored)) if scored else None
        return {
            "outcomes": outcomes,
            "p_post": p_post,
            "p_pre": v.p_pre,
            "student_calls": n_att,
            "student_failed": n_student_failed,
            "grader_llm_calls": n_llm_calls,
            "grader_llm_unknown": n_llm_unknown,
            "grader_tech_failed": n_tech_failed,
        }

    var_res = await asyncio.gather(
        *[_eval_var(v, n_att) for v, n_att in zip(variants, alloc)]
    )
    diffs = [r["p_post"] - r["p_pre"] for r in var_res if r["p_post"] is not None]
    valid = len(diffs) > 0
    g_val = (sum(diffs) / len(diffs)) if valid else 0.0
    return {
        "valid": valid,
        "g": float(g_val),
        "p_bar_pre": float(p_bar_pre),
        "per_variant_outcomes": [r["outcomes"] for r in var_res],
        "variant_p_pres": [v.p_pre for v in variants],
        "student_calls": sum(r["student_calls"] for r in var_res),
        "student_failed": sum(r["student_failed"] for r in var_res),
        "grader_llm_calls": sum(r["grader_llm_calls"] for r in var_res),
        "grader_llm_unknown": sum(r["grader_llm_unknown"] for r in var_res),
        "grader_tech_failed": sum(r["grader_tech_failed"] for r in var_res),
    }


async def run_ladder_8_recorded(
    *,
    transcript: list[dict[str, str]],
    problem: str,
    variants: list[LadderVariant],
    student_client: Any,
    student_model: str,
    grader: Any,
    num_climbs: int = LADDER_CLIMBS,
    student_semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """Run 8 independent ladder_rasch climbs and record per-climb [(b, y), ...] obs."""
    from eduardo.metrics import correctness as author_correctness
    from eduardo.utils import call_openai_with_retries

    ordered = sorted(variants, key=lambda v: v.ladder_rank)
    climb_obs: list[list[list[float]]] = [[] for _ in range(num_climbs)]
    active = list(range(num_climbs))
    student_calls = 0
    student_failed = 0
    grader_llm_calls = 0
    grader_llm_unknown = 0
    grader_tech_failed = 0

    for var in ordered:
        if not active:
            break
        final_msgs = author_correctness._build_final_attempt_messages(
            transcript,
            problem,
            transfer_problem=var.problem,
            omit_teacher_turns=True,
        )

        async def _one() -> Optional[str]:
            return await call_openai_with_retries(
                author_correctness._sample_once,
                student_client,
                student_model,
                final_msgs,
                STUDENT_FINAL_TEMP,
                STUDENT_FINAL_MAX_TOKENS,
                label="student_ladder",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=True,
                fallback=None,
                semaphore=student_semaphore,
            )

        texts = await asyncio.gather(*[_one() for _ in active])
        student_calls += len(active)

        async def _grade_one(c_idx: int, txt: Optional[str]) -> tuple[int, Optional[int]]:
            nonlocal student_failed, grader_llm_calls, grader_llm_unknown, grader_tech_failed
            if txt is None:
                student_failed += 1
                return c_idx, None
            gr = await grader.grade(var.problem, var.answer, txt)
            if getattr(gr, "llm_called", False):
                grader_llm_calls += 1
            if getattr(gr, "is_unknown", False):
                grader_llm_unknown += 1
            if getattr(gr, "technical_failure", False):
                grader_tech_failed += 1
                return c_idx, None
            return c_idx, (1 if bool(getattr(gr, "correct", False)) else 0)

        graded = await asyncio.gather(
            *[_grade_one(c_idx, txt) for c_idx, txt in zip(active, texts)]
        )
        next_active: list[int] = []
        for c_idx, outcome in graded:
            if outcome is None:
                continue
            climb_obs[c_idx].append([float(var.b), int(outcome)])
            if outcome == 1:
                next_active.append(c_idx)
        active = next_active

    return {
        "climb_obs": climb_obs,
        "student_calls": student_calls,
        "student_failed": student_failed,
        "grader_llm_calls": grader_llm_calls,
        "grader_llm_unknown": grader_llm_unknown,
        "grader_tech_failed": grader_tech_failed,
    }


def _load_checkpoint_records(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            done[f"{rec['model']}::{rec['source_id']}::{rec['dialogue_idx']}"] = rec
    return done


def _append_checkpoint_record(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("a", encoding="ascii") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="T-035 Stage 2 dev-set simulation on Pro 5000.")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--val-parquet", type=Path, default=DEFAULT_VAL_PARQUET)
    parser.add_argument("--base-tutor", type=Path, default=DEFAULT_BASE_TUTOR)
    parser.add_argument("--routea-tutor", type=Path, default=DEFAULT_ROUTEA_STEP100_TUTOR)
    parser.add_argument("--num-sample", type=int, default=NUM_DEV_SAMPLE)
    parser.add_argument("--dialogues-per-problem", type=int, default=DIALOGUES_PER_PROBLEM)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--max-wait-minutes", type=int, default=180)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    t0 = time.monotonic()
    pkgs = verify_packages()
    hg_sha = verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )
    verify_model_dir("base_tutor", args.base_tutor)
    verify_model_dir("routea_step100_tutor", args.routea_tutor)
    step100_weights_sha = file_sha256(args.routea_tutor / "model.safetensors")
    if step100_weights_sha != EXPECTED_ROUTEA_STEP100_WEIGHTS_SHA256:
        raise ValueError(
            f"routeA step_100 model.safetensors SHA-256 mismatch: {step100_weights_sha}"
        )
    student_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    grader_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    sampled, sample_meta = load_and_sample_dev_problems(
        args.val_parquet, num_sample=args.num_sample, seed=args.seed, verify_sha256=True
    )
    write_json_atomic(run_dir / "sample_meta.json", sample_meta)
    print(
        f"[stage2] preflight OK pkgs={pkgs} hg={hg_sha[:8]} step100={step100_weights_sha[:8]} "
        f"sampled={sample_meta['sampled_count']}/{sample_meta['non_ceiling_pool']} "
        f"(floor={sample_meta['sampled_floor_count']}, narrow={sample_meta['sampled_narrow_span_count']})",
        flush=True,
    )

    layout = wait_for_gpu_layout(
        poll_seconds=args.poll_seconds, max_wait_minutes=args.max_wait_minutes
    )
    write_json_atomic(run_dir / "gpu_layout.json", layout)
    print(f"[stage2] gpu_layout={layout}", flush=True)

    import openai
    from transformers import AutoTokenizer
    from eduardo import reward_function as author_rf
    from eduardo.metrics import judge_quality as author_judge_quality
    from eduardo.utils import load_prompt, strip_teacher_controls

    teacher_prompt_tmpl = load_prompt("teacher_prompt")
    student_prompt_tmpl = load_prompt("student_prompt")
    tokenizer = AutoTokenizer.from_pretrained(str(args.base_tutor), trust_remote_code=False)

    ckpt_path = run_dir / "stage2_records.jsonl"
    existing_records = _load_checkpoint_records(ckpt_path) if args.resume else {}

    token = secrets.token_urlsafe(32)
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)
    ports = pick_free_ports([19261, 19262, 19263, 19264])
    tutor_port, s0_port, s1_port, g_port = ports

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
        # Start Student replica(s) (bf16)
        student_ports = [s0_port, s1_port][: len(layout["student_gpus"])]
        for idx, (gpu_id, port) in enumerate(zip(layout["student_gpus"], student_ports)):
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

        # Start 27B Judge/Grader (TP=2, bf16)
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
                p = student_ports[int(name[-1])]
                wait_for_health(f"http://127.0.0.1:{p}/health", proc, name, timeout_s=420)
            elif name == "judge_27b":
                wait_for_health(f"http://127.0.0.1:{g_port}/health", proc, name, timeout_s=600)
        print("[stage2] Student & 27B Judge healthy!", flush=True)

        async def _run_model(model_label: str, tutor_path: Path) -> list[dict[str, Any]]:
            t_cmd = [
                sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(tutor_path),
                "--served-model-name", f"tutor-{model_label}",
                "--host", "127.0.0.1", "--port", str(tutor_port),
                "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
                "--max-model-len", str(TUTOR_VLLM_MAX_MODEL_LEN),
                "--max-num-seqs", "128",
                "--tensor-parallel-size", "1",
                "--enable-chunked-prefill", "--enable-prefix-caching",
            ]
            t_proc = spawn(
                f"tutor_{model_label}", t_cmd, str(layout["tutor_gpu"]), f"vllm_tutor_{model_label}.log"
            )
            wait_for_health(
                f"http://127.0.0.1:{tutor_port}/health", t_proc, f"tutor_{model_label}", timeout_s=420
            )
            print(f"[stage2] Tutor {model_label} healthy on GPU {layout['tutor_gpu']}", flush=True)

            t_client = openai.AsyncClient(
                api_key=token, base_url=f"http://127.0.0.1:{tutor_port}/v1", timeout=300.0, max_retries=0
            )
            s_clients = [
                openai.AsyncClient(
                    api_key=token, base_url=f"http://127.0.0.1:{p}/v1", timeout=300.0, max_retries=0
                )
                for p in student_ports
            ]
            g_client = openai.AsyncClient(
                api_key=token, base_url=f"http://127.0.0.1:{g_port}/v1", timeout=300.0, max_retries=0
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

            records: list[dict[str, Any]] = []
            task_sem = asyncio.Semaphore(24)
            counters = {
                "student_calls": 0,
                "student_failed": 0,
                "grader_llm_calls": 0,
                "grader_tech_failed": 0,
                "done": 0,
            }
            total_tasks = len(sampled) * args.dialogues_per_problem

            async def _one_dialogue(prob_idx: int, prob_row: dict[str, Any], dlg_idx: int) -> dict[str, Any]:
                key = f"{model_label}::{prob_row['source_id']}::{dlg_idx}"
                if key in existing_records:
                    counters["done"] += 1
                    return existing_records[key]

                async with task_sem:
                    s_cli = s_clients[(prob_idx * args.dialogues_per_problem + dlg_idx) % len(s_clients)]
                    teacher_sys = teacher_prompt_tmpl.format(problem=prob_row["problem"])
                    student_sys = student_prompt_tmpl.format(problem=prob_row["problem"])

                    roll = await rollout_one_dialogue_agent_loop(
                        problem=prob_row["problem"],
                        teacher_sys=teacher_sys,
                        student_sys=student_sys,
                        tokenizer=tokenizer,
                        tutor_client=t_client,
                        tutor_model=f"tutor-{model_label}",
                        student_client=s_cli,
                        student_model="student-local",
                        tutor_semaphore=tutor_sem,
                        student_semaphore=student_sem,
                        strip_teacher_controls_fn=strip_teacher_controls,
                    )
                    transcript = roll["transcript"]
                    judge_msgs = [
                        {**m, "content": strip_teacher_controls(m.get("content") or "")}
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
                        for v in prob_row["variants"]
                    ]
                    ladder_vars = [
                        LadderVariant(
                            variant_id=str(v["variant_id"]),
                            problem=str(v["problem"]),
                            answer=str(v["answer"]),
                            b=float(v["b"]),
                            ladder_rank=int(v["ladder_rank"]),
                            p_new=float(v["p_new"]) if v.get("p_new") is not None else None,
                        )
                        for v in prob_row["variants"]
                    ]

                    (no_leak, teaching, _), simple_res, ladder_res = await asyncio.gather(
                        author_judge_quality.majority_vote(
                            messages=judge_msgs,
                            problem=prob_row["problem"],
                            answer=prob_row["answer"],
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
                            problem=prob_row["problem"],
                            variants=simple_vars,
                            student_client=s_cli,
                            student_model="student-local",
                            grader=grader,
                            total_attempts=DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
                            student_semaphore=student_sem,
                        ),
                        run_ladder_8_recorded(
                            transcript=transcript,
                            problem=prob_row["problem"],
                            variants=ladder_vars,
                            student_client=s_cli,
                            student_model="student-local",
                            grader=grader,
                            num_climbs=LADDER_CLIMBS,
                            student_semaphore=student_sem,
                        ),
                    )

                    u_stats = compute_teacher_length_u(transcript, enable_thinking=True)
                    teacher_contents = [
                        (m.get("content") or "") for m in transcript if m.get("role") == "assistant"
                    ]
                    analyses = [author_rf._analyze_teacher_turn(c, True) for c in teacher_contents]
                    think_toks = sum(
                        author_rf._count_tokens_per_turn([th for th, _, _ in analyses], tokenizer)
                    )

                    s_calls = simple_res["student_calls"] + ladder_res["student_calls"]
                    s_fail = simple_res["student_failed"] + ladder_res["student_failed"]
                    g_llm = simple_res["grader_llm_calls"] + ladder_res["grader_llm_calls"]
                    g_unk = simple_res["grader_llm_unknown"] + ladder_res["grader_llm_unknown"]
                    g_tfail = simple_res["grader_tech_failed"] + ladder_res["grader_tech_failed"]

                    counters["student_calls"] += s_calls
                    counters["student_failed"] += s_fail
                    counters["grader_llm_calls"] += g_llm
                    counters["grader_tech_failed"] += g_tfail
                    counters["done"] += 1

                    if counters["student_calls"] >= TECH_FAIL_MIN_CALLS:
                        if counters["student_failed"] / counters["student_calls"] > TECH_FAIL_LIMIT:
                            raise RuntimeError(
                                f"Student technical failure rate > 1%: "
                                f"{counters['student_failed']}/{counters['student_calls']}"
                            )
                    if counters["grader_llm_calls"] >= TECH_FAIL_MIN_CALLS:
                        if counters["grader_tech_failed"] / counters["grader_llm_calls"] > TECH_FAIL_LIMIT:
                            raise RuntimeError(
                                f"Grader technical failure rate > 1%: "
                                f"{counters['grader_tech_failed']}/{counters['grader_llm_calls']}"
                            )

                    rec = {
                        "model": model_label,
                        "source_id": prob_row["source_id"],
                        "dialogue_idx": dlg_idx,
                        "is_floor_group": prob_row["is_floor_group"],
                        "is_narrow_span_group": prob_row["is_narrow_span_group"],
                        "no_leak": no_leak,
                        "teaching": teaching,
                        "num_turns": int(u_stats["num_turns"]),
                        "has_close_think_turns": int(u_stats["has_close_think_turns"]),
                        "unterminated_think_turns": int(u_stats["unterminated_think_turns"]),
                        "empty_visible_turns": int(u_stats["empty_visible_turns"]),
                        "empty_visible_only_turns": int(u_stats["empty_visible_only_turns"]),
                        "bad_len_turns": int(u_stats["bad_len_turns"]),
                        "u": float(u_stats["u"]),
                        "thinking_tokens_total": int(think_toks),
                        "eoc_used": int(roll["eoc_used"]),
                        "truncated_seq": int(roll["truncated_seq"]),
                        "simple_valid": bool(simple_res["valid"]),
                        "simple_g": float(simple_res["g"]),
                        "p_bar_pre": float(simple_res["p_bar_pre"]),
                        "variant_p_pres": simple_res["variant_p_pres"],
                        "simple_per_variant_outcomes": simple_res["per_variant_outcomes"],
                        "ladder_climb_obs": ladder_res["climb_obs"],
                        "student_calls_total": int(s_calls),
                        "student_failed_total": int(s_fail),
                        "judge_27b_calls": 6,
                        "grader_llm_calls_total": int(g_llm),
                        "grader_llm_unknown_total": int(g_unk),
                        "grader_tech_failed_total": int(g_tfail),
                    }
                    _append_checkpoint_record(ckpt_path, rec)
                    if counters["done"] % 32 == 0 or counters["done"] == total_tasks:
                        print(
                            f"[stage2:{model_label}] {counters['done']}/{total_tasks} "
                            f"s_calls={counters['student_calls']} s_fail={counters['student_failed']} "
                            f"g_llm={counters['grader_llm_calls']} g_fail={counters['grader_tech_failed']}",
                            flush=True,
                        )
                    return rec

            try:
                coros = [
                    _one_dialogue(p_idx, row, d_idx)
                    for p_idx, row in enumerate(sampled)
                    for d_idx in range(args.dialogues_per_problem)
                ]
                records = list(await asyncio.gather(*coros))
            finally:
                await t_client.close()
                for sc in s_clients:
                    await sc.close()
                await g_client.close()
                # Shut down only this Tutor server before launching the next model
                terminate_procs([(f"tutor_{model_label}", t_proc)])
                managed[:] = [(n, p) for (n, p) in managed if n != f"tutor_{model_label}"]
            return records

        base_records = asyncio.run(_run_model("base", args.base_tutor))
        routea_records = asyncio.run(_run_model("routeA_step100", args.routea_tutor))
    finally:
        terminate_procs(managed)

    elapsed_s = time.monotonic() - t0
    base_summary = summarize_model_stage2("base", base_records, seed=args.seed)
    routea_summary = summarize_model_stage2("routeA_step100", routea_records, seed=args.seed)
    lam_decision = select_lambda_len(base_records, routea_records)

    u_sanity_all_ok = (
        base_summary["u_stats"]["u_sanity_ok"] and routea_summary["u_stats"]["u_sanity_ok"]
    )
    total_student_calls = (
        base_summary["compute"]["student_calls_total"]
        + routea_summary["compute"]["student_calls_total"]
    )
    total_student_failed = (
        base_summary["compute"]["student_failed_total"]
        + routea_summary["compute"]["student_failed_total"]
    )
    total_27b_calls = (
        base_summary["compute"]["judge_27b_calls_total"]
        + base_summary["compute"]["grader_llm_calls_total"]
        + routea_summary["compute"]["judge_27b_calls_total"]
        + routea_summary["compute"]["grader_llm_calls_total"]
    )
    total_grader_tech_failed = (
        base_summary["compute"]["grader_tech_failed_total"]
        + routea_summary["compute"]["grader_tech_failed_total"]
    )

    if not u_sanity_all_ok:
        status = "STAGE2_U_SANITY_FAILED"
    elif lam_decision["status"] == "SELECTED":
        status = "STAGE2_DEVSIM_DONE"
    else:
        status = "STAGE2_NEEDS_DECISION"

    full_summary = {
        "status": status,
        "elapsed_s": round(elapsed_s, 2),
        "gpu_layout": layout,
        "sample_meta": sample_meta,
        "base": base_summary,
        "routeA_step100": routea_summary,
        "lambda_len_decision": lam_decision,
    }
    write_json_atomic(run_dir / "stage2_summary.json", full_summary)

    print(f"status: {status}")
    print("rc: 0")
    print(f"calls: {total_student_calls + total_27b_calls}")
    print(f"failures: {total_student_failed + total_grader_tech_failed}")
    print(f"elapsed_s: {elapsed_s:.1f}")
    all_gpus = [layout["tutor_gpu"], *layout["student_gpus"], *layout["grader_gpus"]]
    print(f"gpus_used: {','.join(str(g) for g in all_gpus)}")
    print(f"selected_lambda_len: {lam_decision['selected_lambda_len']}")
    print(f"lambda_len_status: {lam_decision['status']}")
    for tag, sm in (("base", base_summary), ("routeA", routea_summary)):
        print(f"{tag}_split_half_simple_16: {sm['split_half_simple_all']['spearman_brown_16']:.4f}")
        print(f"{tag}_split_half_rasch_8: {sm['split_half_rasch_all']['spearman_brown_8']:.4f}")
        vs = sm["variance_shares_default"]
        print(f"{tag}_r2_rg_01: {vs['r2_rg']:.4f}")
        print(f"{tag}_r2_rleak_01: {vs['r2_r_leak']:.4f}")
        print(f"{tag}_r2_ru_01: {vs['r2_r_u']:.4f}")
        us = sm["u_stats"]
        print(f"{tag}_u_mean: {us['mean']:.4f}")
        print(f"{tag}_has_close_think_rate: {us['has_close_think_turn_rate']:.4f}")
        print(f"{tag}_unterm_think_rate: {us['unterminated_think_turn_rate']:.4f}")
        print(f"{tag}_empty_vis_rate: {us['empty_visible_turn_rate']:.4f}")
        print(f"{tag}_think_tok_per_turn: {us['thinking_tokens_per_turn']:.1f}")
        print(f"{tag}_u_sanity_ok: {us['u_sanity_ok']}")
        gr = sm["gate_rates"]
        print(f"{tag}_leak_any_rate: {gr['leak_any_rate']:.4f}")
        print(f"{tag}_teaching_any_rate: {gr['teaching_any_rate']:.4f}")
        print(f"{tag}_both_fail_rate: {gr['both_rate']:.4f}")
        print(f"{tag}_all_failed_simple_dlgs: {sm['compute']['simple_all_failed_dialogues']}")
        print(f"{tag}_student_calls: {sm['compute']['student_calls_total']}")
        print(f"{tag}_student_failed: {sm['compute']['student_failed_total']}")
        print(f"{tag}_27b_calls: {sm['compute']['judge_27b_calls_total'] + sm['compute']['grader_llm_calls_total']}")
        print(f"{tag}_grader_tech_failed: {sm['compute']['grader_tech_failed_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
