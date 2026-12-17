"""T-071 evaluation engine: seeded student sampling, HybridGrader (Qwen4), and resume.

Import time is stdlib only; ``eduardo`` and ``training.routeA_reward`` imports
occur inside execution helpers so cu04 unit tests run without Pro 5000 deps.
"""
from __future__ import annotations

import asyncio
import random
from typing import Any, Mapping, Optional, Sequence

from training.t071_dual_solution.t071_core import (
    ATTEMPTS_PER_ROW,
    DTYPE,
    JUDGE_MODEL_NAME,
    STUDENT_MAX_TOKENS,
    STUDENT_MODEL_NAME,
    STUDENT_TEMP,
    build_draw_schedule,
    render_student_messages,
)

TECH_FAILURE_LIMIT = 0.01


async def _sample_student_once(
    client: Any,
    model: str,
    msgs: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    resp = await client.chat.completions.create(
        model=model,
        messages=msgs,
        temperature=float(temperature),
        max_tokens=int(max_tokens),
        seed=int(seed),
    )
    choice = resp.choices[0]
    usage = getattr(resp, "usage", None)
    return {
        "text": (getattr(choice.message, "content", None) or ""),
        "finish_reason": getattr(choice, "finish_reason", None),
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage is not None else None,
        "completion_tokens": (
            getattr(usage, "completion_tokens", None) if usage is not None else None
        ),
    }


def build_grader(
    *,
    judge_api_base: str,
    api_key: str = "EMPTY",
    judge_model: str = "judge-local",
    max_attempts: int = 3,
    max_window: int = 64,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Any:
    from training.t064_same_batch_sft.t064_posttest import build_grader as t064_build_grader

    return t064_build_grader(
        judge_api_base=judge_api_base,
        api_key=api_key,
        judge_model=judge_model,
        max_attempts=max_attempts,
        max_window=max_window,
        semaphore=semaphore,
    )


def summarize_existing_attempts(
    existing_records: Sequence[Mapping[str, Any]],
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[tuple[str, int], int]]:
    """Return latest valid records and failure counts per (row_id, attempt_idx)."""
    valid: dict[tuple[str, int], dict[str, Any]] = {}
    fail_counts: dict[tuple[str, int], int] = {}
    for rec in existing_records:
        key = (str(rec["row_id"]), int(rec["attempt_idx"]))
        corr = rec.get("correct")
        if bool(rec.get("technical_failure")) or isinstance(corr, bool) or corr not in (0, 1):
            fail_counts[key] = fail_counts.get(key, 0) + 1
        else:
            if key not in valid:
                valid[key] = dict(rec)
    return valid, fail_counts


def tech_failure_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute student & judge technical failure rates separately on latest attempts."""
    latest: dict[tuple[str, int], Mapping[str, Any]] = {}
    for rec in records:
        key = (str(rec["row_id"]), int(rec["attempt_idx"]))
        latest[key] = rec
    vals = list(latest.values())
    student_calls = len(vals)
    student_failed = sum(1 for r in vals if bool(r.get("student_failed")))
    grader_calls = sum(1 for r in vals if not bool(r.get("student_failed")))
    grader_failed = sum(1 for r in vals if bool(r.get("grader_tech_failed")))
    s_rate = (student_failed / student_calls) if student_calls else 0.0
    g_rate = (grader_failed / grader_calls) if grader_calls else 0.0
    total_failures = student_failed + grader_failed
    return {
        "draws_total": student_calls,
        "student_calls": student_calls,
        "student_failed": student_failed,
        "student_tech_fail_rate": s_rate,
        "grader_calls": grader_calls,
        "grader_tech_failed": grader_failed,
        "grader_tech_fail_rate": g_rate,
        "failures": total_failures,
        "stop_tech_failure": bool(
            s_rate > TECH_FAILURE_LIMIT or g_rate > TECH_FAILURE_LIMIT
        ),
    }


async def run_calibration_draws(
    *,
    student_inputs: Sequence[Mapping[str, Any]],
    private_key: Sequence[Mapping[str, Any]],
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    namespace: str,
    attempts_per_row: int = ATTEMPTS_PER_ROW,
    existing_records: Sequence[Mapping[str, Any]] = (),
    student_semaphores: Optional[Sequence[asyncio.Semaphore]] = None,
    on_record: Optional[Any] = None,
    model_version: str = f"{STUDENT_MODEL_NAME}|{DTYPE}",
    judge_version: str = JUDGE_MODEL_NAME,
) -> list[dict[str, Any]]:
    """Run interleaved seeded draws; generator sees only ``material`` and ``question``."""
    from eduardo.utils import call_openai_with_retries

    if not student_clients:
        raise ValueError("need at least one student client")
    in_by_id = {str(r["row_id"]): r for r in student_inputs}
    key_by_id = {str(r["row_id"]): r for r in private_key}
    if set(in_by_id) != set(key_by_id):
        raise ValueError("student_inputs and private_key row_ids do not match")

    valid_done, fail_counts = summarize_existing_attempts(existing_records)
    schedule = build_draw_schedule(
        student_inputs, attempts_per_row=attempts_per_row, namespace=namespace
    )
    pending = [
        item for item in schedule if (item["row_id"], item["attempt_idx"]) not in valid_done
    ]

    async def _one(item: Mapping[str, Any], worker_idx: int) -> dict[str, Any]:
        rid = str(item["row_id"])
        att = int(item["attempt_idx"])
        seed = int(item["seed"])
        in_row = in_by_id[rid]
        # Isolation: render_student_messages reads ONLY material and question.
        msgs = render_student_messages(in_row)
        client = student_clients[worker_idx % len(student_clients)]
        sem = (
            student_semaphores[worker_idx % len(student_semaphores)]
            if student_semaphores
            else None
        )
        prior_fails = fail_counts.get((rid, att), 0)

        sample = await call_openai_with_retries(
            _sample_student_once,
            client,
            student_model,
            msgs,
            STUDENT_TEMP,
            STUDENT_MAX_TOKENS,
            seed=seed,
            label="t071_student",
            num_retries=3,
            backoff_base=2.0,
            backoff_cap=30.0,
            jitter=True,
            use_fallback=True,
            fallback=None,
            semaphore=sem,
        )
        if sample is None:
            return {
                "draw_idx": int(item["draw_idx"]),
                "row_id": rid,
                "attempt_idx": att,
                "seed": seed,
                "namespace": namespace,
                "model_version": model_version,
                "judge_version": judge_version,
                "prompt_tokens": None,
                "completion_tokens": None,
                "finish_reason": None,
                "grading_path": "student_failed",
                "llm_called": False,
                "is_unknown": False,
                "student_failed": True,
                "grader_tech_failed": False,
                "technical_failure": True,
                "retry_count": prior_fails,
                "correct": None,
                "raw_response": None,
            }

        raw_text = str(sample.get("text") or "")
        key_info = key_by_id[rid]
        gr = await grader.grade(
            str(in_row["question"]), str(key_info["answer"]), raw_text
        )
        llm_called = bool(getattr(gr, "llm_called", False))
        is_unknown = bool(getattr(gr, "is_unknown", False))
        g_fail = bool(getattr(gr, "technical_failure", False))
        if g_fail:
            grading_path = "grader_tech_failed"
            correct: Optional[int] = None
        else:
            grading_path = "qwen4_fallback" if llm_called else "rule"
            correct = 1 if bool(getattr(gr, "correct", False)) else 0

        return {
            "draw_idx": int(item["draw_idx"]),
            "row_id": rid,
            "attempt_idx": att,
            "seed": seed,
            "namespace": namespace,
            "model_version": model_version,
            "judge_version": judge_version,
            "prompt_tokens": sample.get("prompt_tokens"),
            "completion_tokens": sample.get("completion_tokens"),
            "finish_reason": sample.get("finish_reason"),
            "grading_path": grading_path,
            "llm_called": llm_called,
            "is_unknown": is_unknown,
            "student_failed": False,
            "grader_tech_failed": g_fail,
            "technical_failure": g_fail,
            "retry_count": prior_fails,
            "correct": correct,
            "raw_response": raw_text,
        }

    tasks = [_one(item, idx) for idx, item in enumerate(pending)]
    new_records: list[dict[str, Any]] = []
    for fut in asyncio.as_completed(tasks):
        rec = await fut
        if on_record is not None:
            on_record(rec)
        new_records.append(rec)
    return new_records


def build_blind_method_packets(
    *,
    records: Sequence[Mapping[str, Any]],
    student_inputs: Sequence[Mapping[str, Any]],
    private_key: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    attempt_idx: int = 0,
    seed: int = 20261216,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Prepare 144 blind method-usage packets (attempt 0) and a private unblinding key.

    Hides lesson, expected direction, and correctness from the annotator.
    """
    in_by_id = {str(r["row_id"]): r for r in student_inputs}
    key_by_id = {str(r["row_id"]): r for r in private_key}
    cand_by_fam = {str(c["id"]): c for c in candidates}
    rec_by_id = {
        str(r["row_id"]): r
        for r in records
        if int(r.get("attempt_idx", -1)) == int(attempt_idx)
        and not bool(r.get("technical_failure"))
    }

    rng = random.Random(int(seed))
    order = sorted(in_by_id.keys())
    rng.shuffle(order)

    packets: list[dict[str, Any]] = []
    unblind_key: list[dict[str, Any]] = []
    for idx, rid in enumerate(order, 1):
        if rid not in rec_by_id:
            raise ValueError(f"missing attempt_idx={attempt_idx} record for {rid}")
        k = key_by_id[rid]
        fam = cand_by_fam[str(k["family"])]
        x_is = "A" if rng.random() < 0.5 else "B"
        y_is = "B" if x_is == "A" else "A"
        blind_id = f"M-{idx:03d}"
        packets.append(
            {
                "blind_id": blind_id,
                "question": in_by_id[rid]["question"],
                "response": rec_by_id[rid]["raw_response"],
                "method_X_desc": fam["markers"][x_is],
                "method_Y_desc": fam["markers"][y_is],
            }
        )
        unblind_key.append(
            {
                "blind_id": blind_id,
                "row_id": rid,
                "X_is": x_is,
                "Y_is": y_is,
            }
        )
    return packets, unblind_key
