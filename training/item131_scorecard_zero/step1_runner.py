"""Item 131 Step 1 Runner: pregpu-gate | smoke-only | live | synthetic.

One generation at max_tokens=2048 per response, post-hoc truncated to 800 and 1,024 tokens
using the exact Meta-Llama-3.1-8B-Instruct tokenizer, graded by local Qwen4-35B-A3B hybrid grader.
Trial-tier guardrails:
  - 3-problem smoke across all 5 arms projects full wall-clock hours:
      * <= 3.0h (with 1.15x buffer): run all 5 arms
      * > 3.0h all, <= 3.0h without example_only: auto-cut example_only per memo Section 3
      * > 3.0h even without example_only: stop after smoke (rc=5)
  - Execution order locks core readings first: no_notes -> SFT -> Eduardo -> C3_think -> (example_only)
  - Tech failure rate > 1% aborts immediately (Rule #23, per-attempt accounting)
  - Resume-safe JSONL checkpoints (--retry-failed-only), 0600 privacy, machine-readable summary.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.item131_scorecard_zero.config import (
    ALL_ARMS_ORDER,
    ARM_C3_THINK,
    ARM_EDUARDO,
    ARM_EXAMPLE_ONLY,
    ARM_NO_NOTES,
    ARM_SFT,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    DEFAULT_AUTHOR_LOOKUP_JSON,
    DEFAULT_DEV100_VAL_PARQUET,
    DEFAULT_PRETEST_CKPT,
    DEFAULT_RUN_DIR,
    DEFAULT_T053_STAGE1_JSONL,
    DEFAULT_T053_STAGE3_JSONL,
    EXPECTED_DIALOGUES_PER_PROBLEM,
    K_DIALOGUE_PER_DLG,
    K_EXAMPLE_ONLY,
    K_NO_NOTES,
    LENGTH_RULERS,
    LOCKED_CHUNK_N,
    LOCKED_MAX_TOKENS,
    LOCKED_STUDENT_TEMP,
    MAX_FILL_PASSES,
    MAX_TRIAL_HOURS,
    PRO5000_BASE,
    PROTOCOL_CONFIG,
    SMOKE_DIALOGUES_PER_PROBLEM,
    SMOKE_NUM_PROBLEMS,
    SOURCE_ARM_ID_MAP,
    TECH_FAIL_ABORT_THRESHOLD,
    TRANSCRIPT_ARMS,
    assert_no_forbidden_path,
    attach_pretest_reference,
    decide_example_only_budget,
    load_dev100_problems_no_hash,
    load_pretest_ckpt_readonly,
)
from training.item131_scorecard_zero.pregpu_gate import run_pregpu_gate
from training.item131_scorecard_zero.prompts import build_arm_messages
from training.item131_scorecard_zero.stats import compute_item131_summary
from training.item131_scorecard_zero.truncation import (
    WhitespaceSyntheticTokenizer,
    call_student_batched_n_with_meta,
    grade_response_all_rulers,
)


def _write_json_0600(path: Path, obj: Any) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _append_jsonl_0600(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=True, separators=(",", ":")) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line)


def _raw_assume_thinking(rec: Mapping[str, Any]) -> Any:
    if "assume_thinking" not in rec:
        return None
    return "null" if rec["assume_thinking"] is None else rec["assume_thinking"]


def _load_transcripts_by_arm(
    *,
    t053_stage3_jsonl: Path,
    t053_stage1_jsonl: Path,
    allowed_source_ids: Optional[set[str]] = None,
) -> dict[str, dict[tuple[str, int], dict[str, Any]]]:
    assert_no_forbidden_path(t053_stage3_jsonl)
    assert_no_forbidden_path(t053_stage1_jsonl)
    out: dict[str, dict[tuple[str, int], dict[str, Any]]] = {a: {} for a in TRANSCRIPT_ARMS}

    if not t053_stage3_jsonl.is_file():
        raise FileNotFoundError(f"Missing T-053 stage3 jsonl: {t053_stage3_jsonl}")
    with t053_stage3_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            src_arm = str(rec.get("arm_id") or "")
            if src_arm == SOURCE_ARM_ID_MAP[ARM_SFT]:
                arm = ARM_SFT
            elif src_arm == SOURCE_ARM_ID_MAP[ARM_EDUARDO]:
                arm = ARM_EDUARDO
            else:
                continue
            sid = str(rec["source_id"])
            if allowed_source_ids is not None and sid not in allowed_source_ids:
                continue
            didx = int(rec["dialogue_idx"])
            key = (sid, didx)
            if key in out[arm]:
                raise ValueError(f"Duplicate transcript key {arm} {key} in stage3")
            out[arm][key] = {
                "arm": arm,
                "source_id": sid,
                "dialogue_idx": didx,
                "messages": list(rec["messages"]),
                "assume_thinking": _raw_assume_thinking(rec),
            }

    if not t053_stage1_jsonl.is_file():
        raise FileNotFoundError(f"Missing T-053 stage1 jsonl: {t053_stage1_jsonl}")
    with t053_stage1_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            src_arm = str(rec.get("arm_id") or "")
            if src_arm != SOURCE_ARM_ID_MAP[ARM_C3_THINK]:
                continue
            sid = str(rec["source_id"])
            if allowed_source_ids is not None and sid not in allowed_source_ids:
                continue
            didx = int(rec["dialogue_idx"])
            key = (sid, didx)
            if key in out[ARM_C3_THINK]:
                raise ValueError(f"Duplicate transcript key {ARM_C3_THINK} {key} in stage1")
            out[ARM_C3_THINK][key] = {
                "arm": ARM_C3_THINK,
                "source_id": sid,
                "dialogue_idx": didx,
                "messages": list(rec["messages"]),
                "assume_thinking": _raw_assume_thinking(rec),
            }
    return out


def _load_ckpt_map(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Map (arm, source_id, slot_id) -> latest valid/invalid record."""
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            arm = str(rec.get("arm") or "")
            sid = str(rec.get("source_id") or "")
            slot_id = str(rec.get("slot_id") or "")
            if arm and sid and slot_id:
                out[(arm, sid, slot_id)] = rec
    return out


def _is_slot_complete(rec: Optional[Mapping[str, Any]], *, expected_k_per_item: int) -> bool:
    if not isinstance(rec, Mapping):
        return False
    if bool(rec.get("tech_failed", False)) or int(rec.get("failures", 0) or 0) > 0:
        return False
    sb_list = rec.get("selfbuilt_variants_results") or []
    for vr in sb_list:
        tl = vr.get("tok_lens")
        if not isinstance(tl, list) or len(tl) != expected_k_per_item:
            return False
        for r in LENGTH_RULERS:
            arr = (vr.get("correct_by_ruler") or {}).get(str(r))
            if not isinstance(arr, list) or len(arr) != expected_k_per_item:
                return False
    ar = rec.get("author_variant_result")
    if ar is not None:
        tl = ar.get("tok_lens")
        if not isinstance(tl, list) or len(tl) != expected_k_per_item:
            return False
        for r in LENGTH_RULERS:
            arr = (ar.get("correct_by_ruler") or {}).get(str(r))
            if not isinstance(arr, list) or len(arr) != expected_k_per_item:
                return False
    return True


def _expected_k_for_arm(arm: str) -> int:
    if arm == ARM_NO_NOTES:
        return K_NO_NOTES
    if arm == ARM_EXAMPLE_ONLY:
        return K_EXAMPLE_ONLY
    return K_DIALOGUE_PER_DLG


def _build_tasks_for_arm(
    *,
    arm: str,
    problems: Sequence[Mapping[str, Any]],
    dialogues_by_arm: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]],
    max_dialogues_per_problem: int,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if arm in (ARM_NO_NOTES, ARM_EXAMPLE_ONLY):
        for prob in sorted(problems, key=lambda x: str(x["source_id"])):
            tasks.append(
                {
                    "arm": arm,
                    "source_id": str(prob["source_id"]),
                    "slot_id": "item_all",
                    "prob": prob,
                    "dialogue_messages": None,
                    "total_k": _expected_k_for_arm(arm),
                }
            )
    else:
        arm_map = dialogues_by_arm.get(arm) or {}
        probs_by_pid = {str(p["source_id"]): p for p in problems}
        for sid in sorted(probs_by_pid.keys()):
            d_list = sorted(
                (v for (ps, _), v in arm_map.items() if ps == sid),
                key=lambda x: int(x["dialogue_idx"]),
            )
            if max_dialogues_per_problem > 0:
                d_list = d_list[:max_dialogues_per_problem]
            for d in d_list:
                tasks.append(
                    {
                        "arm": arm,
                        "source_id": sid,
                        "slot_id": f"d{int(d['dialogue_idx'])}",
                        "prob": probs_by_pid[sid],
                        "dialogue_messages": d["messages"],
                        "total_k": K_DIALOGUE_PER_DLG,
                    }
                )
    return tasks


async def _eval_one_variant(
    *,
    arm: str,
    prob: Mapping[str, Any],
    variant: Mapping[str, Any],
    dialogue_messages: Optional[Sequence[Mapping[str, Any]]],
    total_k: int,
    student_client: Any,
    student_model: str,
    grader: Any,
    tokenizer: Any,
    student_semaphore: Optional[asyncio.Semaphore],
    require_author_module: bool,
) -> dict[str, Any]:
    msgs = build_arm_messages(
        arm=arm,
        original_problem=str(prob["problem"]),
        transfer_problem=str(variant["problem"]),
        dialogue_messages=dialogue_messages,
        require_author_module=require_author_module,
    )
    stu_res = await call_student_batched_n_with_meta(
        student_client,
        model=student_model,
        messages=msgs,
        total_k=total_k,
        chunk_n=LOCKED_CHUNK_N,
        temperature=LOCKED_STUDENT_TEMP,
        max_tokens=LOCKED_MAX_TOKENS,
        semaphore=student_semaphore,
    )
    v_prob = str(variant["problem"])
    v_ans = str(variant["answer"])
    grade_coros = [
        grade_response_all_rulers(
            grader=grader,
            problem_text=v_prob,
            ground_truth=v_ans,
            response_text=ch["text"],
            tokenizer=tokenizer,
            finish_reason=ch["finish_reason"],
            server_completion_tokens=ch["server_completion_tokens"],
            rulers=LENGTH_RULERS,
        )
        for ch in stu_res["choices"]
    ]
    graded = await asyncio.gather(*grade_coros) if grade_coros else []

    correct_by_ruler: dict[str, list[int]] = {str(r): [] for r in LENGTH_RULERS}
    no_boxed_by_ruler: dict[str, int] = {str(r): 0 for r in LENGTH_RULERS}
    tok_lens: list[int] = []
    n_gt_800 = 0
    n_gt_1024 = 0
    n_hit_2048 = 0
    finish_reason_counts: dict[str, int] = {}
    grader_calls = 0
    grader_failures = 0
    unique_grades = 0
    for gr in graded:
        tok_lens.append(int(gr["tok_len"]))
        if gr["gt_800"]:
            n_gt_800 += 1
        if gr["gt_1024"]:
            n_gt_1024 += 1
        if gr["hit_2048"]:
            n_hit_2048 += 1
        fr_key = str(gr["finish_reason"]) if gr["finish_reason"] is not None else "none"
        finish_reason_counts[fr_key] = finish_reason_counts.get(fr_key, 0) + 1
        grader_calls += int(gr["grader_calls"])
        grader_failures += int(gr["grader_failures"])
        unique_grades += int(gr["unique_grades"])
        for r in LENGTH_RULERS:
            rk = str(r)
            correct_by_ruler[rk].append(int(gr["correct_by_ruler"][rk]))
            if not gr["has_boxed_by_ruler"][rk]:
                no_boxed_by_ruler[rk] += 1

    return {
        "variant_id": str(variant["variant_id"]),
        "tier": str(variant.get("tier", "")),
        "n_scored": len(graded),
        "student_attempts": int(stu_res["total_attempts"]),
        "student_failed": int(stu_res["failed_attempts"]),
        "grader_calls": grader_calls,
        "grader_failures": grader_failures,
        "unique_grades": unique_grades,
        "tok_lens": tok_lens,
        "n_gt_800": n_gt_800,
        "n_gt_1024": n_gt_1024,
        "n_hit_2048": n_hit_2048,
        "finish_reason_counts": finish_reason_counts,
        "no_boxed_by_ruler": no_boxed_by_ruler,
        "correct_by_ruler": correct_by_ruler,
    }


async def _run_slot(
    *,
    task: Mapping[str, Any],
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    tokenizer: Any,
    student_semaphore: Optional[asyncio.Semaphore],
    rr_offset: int,
    require_author_module: bool,
) -> dict[str, Any]:
    prob = task["prob"]
    arm = str(task["arm"])
    total_k = int(task["total_k"])
    dlg_msgs = task["dialogue_messages"]
    sb_vars = list(prob["selfbuilt_variants"])
    av = prob.get("author_variant")

    sb_res = list(
        await asyncio.gather(
            *[
                _eval_one_variant(
                    arm=arm,
                    prob=prob,
                    variant=v,
                    dialogue_messages=dlg_msgs,
                    total_k=total_k,
                    student_client=student_clients[(rr_offset + i) % len(student_clients)],
                    student_model=student_model,
                    grader=grader,
                    tokenizer=tokenizer,
                    student_semaphore=student_semaphore,
                    require_author_module=require_author_module,
                )
                for i, v in enumerate(sb_vars)
            ]
        )
    )
    auth_res = None
    if av is not None:
        auth_res = await _eval_one_variant(
            arm=arm,
            prob=prob,
            variant=av,
            dialogue_messages=dlg_msgs,
            total_k=total_k,
            student_client=student_clients[(rr_offset + len(sb_vars)) % len(student_clients)],
            student_model=student_model,
            grader=grader,
            tokenizer=tokenizer,
            student_semaphore=student_semaphore,
            require_author_module=require_author_module,
        )

    all_vr = sb_res + ([auth_res] if auth_res is not None else [])
    stu_att = sum(int(x["student_attempts"]) for x in all_vr)
    stu_fail = sum(int(x["student_failed"]) for x in all_vr)
    gr_calls = sum(int(x["grader_calls"]) for x in all_vr)
    gr_fail = sum(int(x["grader_failures"]) for x in all_vr)
    calls = stu_att + gr_calls
    failures = stu_fail + gr_fail
    return {
        "arm": arm,
        "source_id": str(task["source_id"]),
        "slot_id": str(task["slot_id"]),
        "total_k_per_item": total_k,
        "student_attempts": stu_att,
        "student_failed": stu_fail,
        "grader_calls": gr_calls,
        "grader_failures": gr_fail,
        "calls": calls,
        "failures": failures,
        "tech_failed": bool(failures > 0),
        "selfbuilt_variants_results": sb_res,
        "author_variant_result": auth_res,
    }


async def _run_arm_phase(
    *,
    arm: str,
    tasks: Sequence[Mapping[str, Any]],
    ckpt_path: Path,
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    tokenizer: Any,
    concurrency: int,
    retry_failed_only: bool,
    require_author_module: bool,
    run_totals: dict[str, int],
) -> dict[str, Any]:
    t0 = time.monotonic()
    expected_k = _expected_k_for_arm(arm)
    existing = _load_ckpt_map(ckpt_path) if retry_failed_only else {}

    kept_records: dict[tuple[str, str, str], dict[str, Any]] = {}
    pending: list[Mapping[str, Any]] = []
    for t in tasks:
        key = (arm, str(t["source_id"]), str(t["slot_id"]))
        old = existing.get(key)
        if retry_failed_only and _is_slot_complete(old, expected_k_per_item=expected_k):
            kept_records[key] = old  # type: ignore[assignment]
        else:
            pending.append(t)

    stu_sem = asyncio.Semaphore(max(1, int(concurrency)))
    aborted_reason: Optional[str] = None
    phase_calls = 0
    phase_failures = 0
    phase_attempts = 0
    pass_idx = 0

    while pending and pass_idx <= MAX_FILL_PASSES:
        batch = list(pending)
        pending = []
        pass_idx += 1
        slot_sem = asyncio.Semaphore(max(1, min(len(batch), max(4, concurrency // 2))))

        async def _exec(idx: int, t: Mapping[str, Any]) -> dict[str, Any]:
            async with slot_sem:
                return await _run_slot(
                    task=t,
                    student_clients=student_clients,
                    student_model=student_model,
                    grader=grader,
                    tokenizer=tokenizer,
                    student_semaphore=stu_sem,
                    rr_offset=idx,
                    require_author_module=require_author_module,
                )

        coros = [asyncio.create_task(_exec(i, t)) for i, t in enumerate(batch)]
        try:
            for fut in asyncio.as_completed(coros):
                rec = await fut
                _append_jsonl_0600(ckpt_path, rec)
                key = (arm, str(rec["source_id"]), str(rec["slot_id"]))
                c_add = int(rec["calls"])
                f_add = int(rec["failures"])
                phase_calls += c_add
                phase_failures += f_add
                phase_attempts += int(rec["student_attempts"])
                run_totals["calls"] += c_add
                run_totals["failures"] += f_add
                run_totals["student_attempts"] += int(rec["student_attempts"])
                if _is_slot_complete(rec, expected_k_per_item=expected_k):
                    kept_records[key] = rec
                else:
                    # Re-queue missing task for next fill pass unless hard abort triggered
                    orig = next(
                        x for x in batch if str(x["source_id"]) == rec["source_id"] and str(x["slot_id"]) == rec["slot_id"]
                    )
                    pending.append(orig)
                if run_totals["calls"] >= 200 and (run_totals["failures"] / run_totals["calls"]) > TECH_FAIL_ABORT_THRESHOLD:
                    aborted_reason = (
                        f"TECH_FAIL_RATE_EXCEEDED_1PCT: {run_totals['failures']}/{run_totals['calls']}"
                    )
                    break
        finally:
            if aborted_reason:
                for c in coros:
                    if not c.done():
                        c.cancel()
                await asyncio.gather(*coros, return_exceptions=True)

        if aborted_reason:
            break

    wall_s = time.monotonic() - t0
    ok = (aborted_reason is None) and (len(kept_records) == len(tasks))
    return {
        "arm": arm,
        "ok": ok,
        "aborted_reason": aborted_reason,
        "expected_slots": len(tasks),
        "completed_slots": len(kept_records),
        "missing_slots": len(tasks) - len(kept_records),
        "phase_calls": phase_calls,
        "phase_failures": phase_failures,
        "phase_student_attempts": phase_attempts,
        "wall_seconds": round(wall_s, 3),
        "records": [kept_records[(arm, str(t["source_id"]), str(t["slot_id"]))] for t in tasks if (arm, str(t["source_id"]), str(t["slot_id"])) in kept_records],
    }


def _make_synthetic_fixture(*, n_problems: int = 12, seed: int = 42) -> tuple[list[dict[str, Any]], dict[str, dict[tuple[str, int], dict[str, Any]]]]:
    rng = random.Random(seed)
    problems: list[dict[str, Any]] = []
    dialogues_by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]] = {a: {} for a in TRANSCRIPT_ARMS}
    for i in range(n_problems):
        sid = f"syn_{i:03d}"
        n_sb = 2 if (i % 5 != 0) else 1
        sb_vars = []
        for j in range(n_sb):
            n_pre = rng.randint(0, 16)
            sb_vars.append(
                {
                    "variant_id": f"v{j}",
                    "problem": f"Compute synthetic problem {i}-{j}",
                    "answer": str((i * 3 + j) % 17),
                    "generation_tier": "nearby" if j == 0 else "moderate",
                    "gen_tier_3band": "easy" if j == 0 else "moderate",
                    "tier": "nearby" if j == 0 else "moderate",
                    "ref_pretest_p_pre": n_pre / 16.0,
                    "ref_pretest_n_correct": n_pre,
                    "ref_pretest_n_scored": 16,
                }
            )
        n_apre = rng.randint(0, 16)
        prob = {
            "row_idx": i,
            "source_id": sid,
            "problem": f"Example synthetic problem {i}",
            "answer": str(i % 13),
            "selfbuilt_variants": sb_vars,
            "author_variant": {
                "variant_id": "author_transfer",
                "tier": "author",
                "problem": f"Author synthetic problem {i}",
                "answer": str((i + 5) % 19),
                "ref_pretest_p_pre": n_apre / 16.0,
                "ref_pretest_n_correct": n_apre,
                "ref_pretest_n_scored": 16,
            },
        }
        problems.append(prob)
        for arm in TRANSCRIPT_ARMS:
            for d in range(EXPECTED_DIALOGUES_PER_PROBLEM):
                dialogues_by_arm[arm][(sid, d)] = {
                    "arm": arm,
                    "source_id": sid,
                    "dialogue_idx": d,
                    "assume_thinking": True,
                    "messages": [
                        {"role": "system", "content": "You are a tutor."},
                        {"role": "user", "content": "How do I start?"},
                        {"role": "assistant", "content": "<think>plan</think>Think about the equation."},
                        {"role": "user", "content": "I isolate x and solve."},
                        {"role": "assistant", "content": "<think>check</think>Correct, well done!"},
                    ],
                }
    return problems, dialogues_by_arm


class _SyntheticClient:
    class _Obj:
        def __init__(self, **kw: Any) -> None:
            self.__dict__.update(kw)

    def __init__(self, seed: int = 123) -> None:
        self._rng = random.Random(seed)
        self.chat = self._Obj(completions=self)

    async def create(self, **kwargs: Any) -> Any:
        n = int(kwargs.get("n", 1))
        msgs = list(kwargs.get("messages") or [])
        has_notes = len(msgs) > 2
        choices = []
        for _ in range(n):
            # Mix short (<=800 words), mid (850-950 words), and long (1050-1150 words)
            bucket = self._rng.random()
            if bucket < 0.65:
                pad_n = 20
                fr = "stop"
                ok_prob = 0.65 if has_notes else 0.42
            elif bucket < 0.85:
                pad_n = 860
                fr = "stop"
                ok_prob = 0.72 if has_notes else 0.45
            else:
                pad_n = 1090
                fr = "length" if self._rng.random() < 0.2 else "stop"
                ok_prob = 0.75 if has_notes else 0.50
            ans_tok = "RIGHT" if self._rng.random() < ok_prob else "WRONG"
            txt = " ".join(["step"] * pad_n) + f" \\boxed{{{ans_tok}}}"
            choices.append(self._Obj(message=self._Obj(content=txt), finish_reason=fr))
        return self._Obj(choices=choices, usage=self._Obj(completion_tokens=None))


class _SyntheticGrader:
    async def grade(self, problem: str, gt: str, response: str) -> dict[str, Any]:
        is_ok = "\\boxed{RIGHT}" in str(response)
        used_llm = "\\boxed{" not in str(response)
        return {"correct": is_ok, "llm_called": used_llm, "technical_failure": False}


def _print_summary(lines: Sequence[tuple[str, Any]]) -> None:
    for k, v in lines:
        print(f"{k}: {v}")


def _fmt_ci(block: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(block, Mapping) or block.get("mean") is None and block.get("diff") is None:
        return "NA"
    val = block.get("mean") if "mean" in block else block.get("diff")
    lo = block.get("ci_lo")
    hi = block.get("ci_hi")
    if val is None or lo is None or hi is None:
        return "NA"
    return f"{float(val):+.4f}[{float(lo):+.4f},{float(hi):+.4f}]"


def _emit_summary_receipt(
    *,
    status: str,
    rc: int,
    run_totals: Mapping[str, int],
    wall_s: float,
    smoke_passed: bool,
    budget_action: str,
    arms_completed: Sequence[str],
    summary: Optional[Mapping[str, Any]] = None,
) -> None:
    calls = int(run_totals["calls"])
    failures = int(run_totals["failures"])
    rate = (failures / calls) if calls > 0 else 0.0
    kv: list[tuple[str, Any]] = [
        ("status", status),
        ("rc", int(rc)),
        ("calls", calls),
        ("failures", failures),
        ("tech_fail_rate", f"{rate:.6f}"),
        ("student_attempts", int(run_totals["student_attempts"])),
        ("wall_seconds", f"{wall_s:.3f}"),
        ("smoke_passed", bool(smoke_passed)),
        ("budget_action", budget_action),
        ("arms_completed", ",".join(arms_completed) if arms_completed else "none"),
    ]
    if isinstance(summary, Mapping):
        kv.append(("ruler_interpretation", summary.get("ruler_interpretation", "post_hoc_length_cap_sensitivity")))
        kv.append(("gate_verdict", summary.get("gate_verdict", "NA")))
        zp = summary.get("zero_point") or {}
        for rk in ("800", "1024", "2048"):
            z_sb = ((zp.get(rk) or {}).get("selfbuilt") or {}).get("symmetric_g_hat")
            z_au = ((zp.get(rk) or {}).get("author") or {}).get("symmetric_g_hat")
            kv.append((f"zero_point_sym_ghat_sb_{rk}", _fmt_ci(z_sb)))
            kv.append((f"zero_point_sym_ghat_auth_{rk}", _fmt_ci(z_au)))
        ct = summary.get("contrasts_ordinary_acc") or {}
        for rk in ("800", "1024", "2048"):
            c_sb = ((ct.get(rk) or {}).get("selfbuilt") or {}).get("SFT_minus_Eduardo")
            c_au = ((ct.get(rk) or {}).get("author") or {}).get("SFT_minus_Eduardo")
            kv.append((f"sft_minus_edu_acc_sb_{rk}", _fmt_ci(c_sb)))
            kv.append((f"sft_minus_edu_acc_auth_{rk}", _fmt_ci(c_au)))
        ls = summary.get("length_stats") or {}
        for arm in ALL_ARMS_ORDER:
            if arm in ls:
                fg = ls[arm].get("frac_gt_800")
                fg10 = ls[arm].get("frac_gt_1024")
                frc = ls[arm].get("finish_reason_counts") or {}
                fr_str = ",".join(f"{k}={frc[k]}" for k in sorted(frc)) if frc else "none"
                kv.append(
                    (
                        f"len_{arm}",
                        f"gt800={fg:.4f},gt1024={fg10:.4f},mean={ls[arm].get('mean_tok_len', 0.0):.1f},finish_reason={fr_str}"
                        if (fg is not None and fg10 is not None)
                        else f"NA,finish_reason={fr_str}",
                    )
                )
    _print_summary(kv)


async def _async_main(args: argparse.Namespace) -> int:
    t_start = time.monotonic()
    run_dir: Path = args.run_dir
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert_no_forbidden_path(run_dir)
    run_totals = {"calls": 0, "failures": 0, "student_attempts": 0}

    is_synthetic = args.mode == "synthetic"
    require_author_module = not is_synthetic
    expect_full = not is_synthetic

    if is_synthetic:
        problems, dialogues_by_arm = _make_synthetic_fixture(n_problems=int(args.synthetic_problems), seed=42)
        attach_info = {"ok": True, "matched_selfbuilt": 0, "matched_author": 0, "missing_count": 0}
        tokenizer: Any = WhitespaceSyntheticTokenizer()
    else:
        base_dir = Path(args.base)
        val_parquet = Path(args.val_parquet) if args.val_parquet else (base_dir / "data" / "routeA_t026" / "val.parquet")
        author_lookup = Path(args.author_lookup) if args.author_lookup else (base_dir / "runs" / "t051_cs_bsp_dev100_v1" / "author_transfer_lookup.json")
        pretest_ckpt = Path(args.pretest_ckpt) if args.pretest_ckpt else (base_dir / "runs" / "t051_cs_bsp_dev100_v1" / "pretest" / "pretest_ckpt.jsonl")
        t053_stage3_jsonl = Path(args.t053_stage3_jsonl) if args.t053_stage3_jsonl else (base_dir / "runs" / "t053_cs_bsp_27b_v1" / "stage3_eval" / "transcripts" / "dev100_27b_eval.jsonl")
        t053_stage1_jsonl = Path(args.t053_stage1_jsonl) if args.t053_stage1_jsonl else (base_dir / "runs" / "t053_cs_bsp_27b_v1" / "stage1_eval" / "transcripts" / "dev100_27b_eval.jsonl")
        student_dir = Path(args.student_dir) if args.student_dir else (base_dir / "weights" / "Meta-Llama-3.1-8B-Instruct")

        assert_no_forbidden_path(val_parquet)
        assert_no_forbidden_path(pretest_ckpt)
        assert_no_forbidden_path(t053_stage3_jsonl)
        assert_no_forbidden_path(t053_stage1_jsonl)
        loaded = load_dev100_problems_no_hash(
            val_parquet=val_parquet,
            base_dir=base_dir,
            author_lookup_path=author_lookup,
            num_problems=100,
            seed=42,
        )
        problems = loaded["problems"]
        pretest_map = load_pretest_ckpt_readonly(pretest_ckpt)
        attach_info = attach_pretest_reference(problems, pretest_map)
        allowed_sids = {str(p["source_id"]) for p in problems}
        dialogues_by_arm = _load_transcripts_by_arm(
            t053_stage3_jsonl=t053_stage3_jsonl,
            t053_stage1_jsonl=t053_stage1_jsonl,
            allowed_source_ids=allowed_sids,
        )
        if student_dir.exists():
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(student_dir), trust_remote_code=False)
            tokenizer.tokenizer_kind = "hf_llama_8b"
        elif args.mode == "pregpu-gate":
            tokenizer = None
        else:
            raise FileNotFoundError(f"Live mode requires real student tokenizer at --student-dir: {student_dir}")

    # Step 1: Pre-GPU gate
    gate = run_pregpu_gate(
        problems=problems,
        dialogues_by_arm=dialogues_by_arm,
        pretest_attach_info=attach_info,
        run_dir=run_dir,
        tokenizer=tokenizer,
        require_author_module=require_author_module,
        expect_full_dev100=expect_full,
    )
    print(f"gate_status: {gate['status']}")
    print(f"gate_failed_checks: {','.join(gate['failed_checks']) if gate['failed_checks'] else 'none'}")
    print(f"gate_dialogues: {json.dumps(gate['dialogue_counts'], sort_keys=True)}")
    print(f"gate_affected_dialogues: {json.dumps(gate['affected_dialogues_by_arm'], sort_keys=True)}")
    print(f"gate_max_prompt_plus_2048: {json.dumps(gate['max_prompt_plus_2048'], sort_keys=True)}")
    if not gate["ok"]:
        _emit_summary_receipt(
            status="ITEM131_PREGPU_GATE_FAILED",
            rc=2,
            run_totals=run_totals,
            wall_s=time.monotonic() - t_start,
            smoke_passed=False,
            budget_action="BLOCKED_PREGPU_GATE",
            arms_completed=[],
        )
        return 2
    if args.mode == "pregpu-gate":
        _emit_summary_receipt(
            status="ITEM131_PREGPU_GATE_OK",
            rc=0,
            run_totals=run_totals,
            wall_s=time.monotonic() - t_start,
            smoke_passed=False,
            budget_action="GATE_ONLY",
            arms_completed=[],
        )
        return 0

    # Prepare clients & grader
    if is_synthetic:
        student_clients: list[Any] = [_SyntheticClient(seed=100 + i) for i in range(2)]
        student_model = "synthetic-student-8b"
        grader: Any = _SyntheticGrader()
    else:
        import openai
        from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader

        stu_bases = [x.strip() for x in str(args.student_api_bases).split(",") if x.strip()]
        if not stu_bases:
            raise ValueError("Live mode requires --student-api-bases")
        student_clients = [
            openai.AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=300.0, max_retries=0)
            for u in stu_bases
        ]
        student_model = str(args.student_model_name)
        q4_client = openai.AsyncOpenAI(
            base_url=str(args.qwen4_api_base), api_key="EMPTY", timeout=300.0, max_retries=0
        )
        grader = Qwen4HybridGrader(
            client=q4_client,
            model=str(args.qwen4_model_name),
            semaphore=asyncio.Semaphore(24),
        )

    # Step 2: 3-problem smoke across all 5 arms (strict per-arm timing & resume safety)
    smoke_probs = sorted(problems, key=lambda x: str(x["source_id"]))[:SMOKE_NUM_PROBLEMS]
    smoke_dir = run_dir / "smoke"
    smoke_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    prev_smoke_summary_path = smoke_dir / "smoke_summary.json"
    prev_arm_metrics: dict[str, dict[str, float]] = {}
    prev_budget: Optional[dict[str, Any]] = None
    if prev_smoke_summary_path.is_file():
        try:
            prev_doc = json.loads(prev_smoke_summary_path.read_text(encoding="utf-8"))
            if isinstance(prev_doc.get("arm_metrics"), Mapping):
                for ak, av in prev_doc["arm_metrics"].items():
                    if isinstance(av, Mapping) and "attempts" in av and "wall_seconds" in av:
                        prev_arm_metrics[str(ak)] = {
                            "attempts": float(av["attempts"]),
                            "wall_seconds": float(av["wall_seconds"]),
                        }
            if isinstance(prev_doc.get("budget"), Mapping):
                prev_budget = dict(prev_doc["budget"])
        except Exception:
            prev_arm_metrics = {}
            prev_budget = None

    smoke_totals = {"calls": 0, "failures": 0, "student_attempts": 0}
    fresh_arm_metrics: dict[str, dict[str, float]] = {}
    smoke_t0 = time.monotonic()
    smoke_ok = True
    for arm in ALL_ARMS_ORDER:
        s_tasks = _build_tasks_for_arm(
            arm=arm,
            problems=smoke_probs,
            dialogues_by_arm=dialogues_by_arm,
            max_dialogues_per_problem=SMOKE_DIALOGUES_PER_PROBLEM,
        )
        res = await _run_arm_phase(
            arm=arm,
            tasks=s_tasks,
            ckpt_path=smoke_dir / f"{arm}.jsonl",
            student_clients=student_clients,
            student_model=student_model,
            grader=grader,
            tokenizer=tokenizer,
            concurrency=int(args.concurrency),
            retry_failed_only=bool(args.retry_failed_only),
            require_author_module=require_author_module,
            run_totals=smoke_totals,
        )
        if int(res["phase_student_attempts"]) > 0:
            fresh_arm_metrics[arm] = {
                "attempts": float(res["phase_student_attempts"]),
                "wall_seconds": float(res["wall_seconds"]),
            }
        if not res["ok"]:
            smoke_ok = False
            break
    smoke_wall = time.monotonic() - smoke_t0
    run_totals["calls"] += smoke_totals["calls"]
    run_totals["failures"] += smoke_totals["failures"]
    run_totals["student_attempts"] += smoke_totals["student_attempts"]

    merged_arm_metrics = dict(prev_arm_metrics)
    merged_arm_metrics.update(fresh_arm_metrics)

    if not smoke_ok:
        # Save whatever complete arm timings we collected so a retry can stay accurate
        if merged_arm_metrics:
            _write_json_0600(
                prev_smoke_summary_path,
                {
                    "smoke_ok": False,
                    "smoke_totals": smoke_totals,
                    "smoke_wall_seconds": smoke_wall,
                    "arm_metrics": merged_arm_metrics,
                    "budget": prev_budget,
                },
            )
        print(f"smoke_status: ITEM131_SMOKE_FAILED")
        print(f"smoke_attempts: {smoke_totals['student_attempts']} | smoke_wall_s: {smoke_wall:.2f} | smoke_failures: {smoke_totals['failures']}")
        _emit_summary_receipt(
            status="ITEM131_SMOKE_FAILED",
            rc=4,
            run_totals=run_totals,
            wall_s=time.monotonic() - t_start,
            smoke_passed=False,
            budget_action="SMOKE_FAILED",
            arms_completed=[],
        )
        return 4

    # Strict budget resolution: NEVER fabricate max(1, 0) or overwrite with a partial subset!
    if len(fresh_arm_metrics) == len(ALL_ARMS_ORDER):
        tot_att = int(round(sum(v["attempts"] for v in fresh_arm_metrics.values())))
        tot_ws = sum(v["wall_seconds"] for v in fresh_arm_metrics.values())
        budget = decide_example_only_budget(
            smoke_attempts=tot_att,
            smoke_seconds=max(0.001, tot_ws),
            max_hours=MAX_TRIAL_HOURS,
        )
        print("smoke_status: ITEM131_SMOKE_PASSED")
        print(f"smoke_attempts: {tot_att} | smoke_wall_s: {tot_ws:.2f} | smoke_failures: {smoke_totals['failures']}")
        _write_json_0600(
            prev_smoke_summary_path,
            {
                "smoke_ok": True,
                "smoke_totals": smoke_totals,
                "smoke_wall_seconds": tot_ws,
                "arm_metrics": fresh_arm_metrics,
                "budget": budget,
            },
        )
    elif len(merged_arm_metrics) == len(ALL_ARMS_ORDER) and all(v["attempts"] > 0 for v in merged_arm_metrics.values()):
        tot_att = int(round(sum(v["attempts"] for v in merged_arm_metrics.values())))
        tot_ws = sum(v["wall_seconds"] for v in merged_arm_metrics.values())
        budget = decide_example_only_budget(
            smoke_attempts=tot_att,
            smoke_seconds=max(0.001, tot_ws),
            max_hours=MAX_TRIAL_HOURS,
        )
        mode_tag = "reused_from_checkpoint" if len(fresh_arm_metrics) == 0 else "merged_per_arm_resume"
        print(f"smoke_status: ITEM131_SMOKE_PASSED ({mode_tag})")
        print(f"smoke_attempts: {tot_att} | smoke_wall_s: {tot_ws:.2f} | smoke_failures: {smoke_totals['failures']}")
        _write_json_0600(
            prev_smoke_summary_path,
            {
                "smoke_ok": True,
                "smoke_totals": smoke_totals,
                "smoke_wall_seconds": tot_ws,
                "arm_metrics": merged_arm_metrics,
                "budget": budget,
            },
        )
    else:
        print("smoke_status: ITEM131_SMOKE_SUMMARY_MISSING_OR_PARTIAL")
        _emit_summary_receipt(
            status="ITEM131_SMOKE_SUMMARY_MISSING_ON_RESUME",
            rc=4,
            run_totals=run_totals,
            wall_s=time.monotonic() - t_start,
            smoke_passed=False,
            budget_action="BLOCKED_MISSING_SMOKE_METRICS",
            arms_completed=[],
        )
        return 4
    print(f"budget_decision: {budget['action']} | projected_h_buffered: {budget['projected_hours_buffered']}")

    if args.mode == "smoke-only":
        _emit_summary_receipt(
            status="ITEM131_SMOKE_ONLY_DONE",
            rc=0,
            run_totals=run_totals,
            wall_s=time.monotonic() - t_start,
            smoke_passed=True,
            budget_action=budget["action"],
            arms_completed=[],
        )
        return 0

    if budget["action"] == "STOP_OVER_3H_EVEN_WITHOUT_EXAMPLE_ONLY" and not is_synthetic:
        _emit_summary_receipt(
            status="ITEM131_STOPPED_OVER_3H_BUDGET",
            rc=5,
            run_totals=run_totals,
            wall_s=time.monotonic() - t_start,
            smoke_passed=True,
            budget_action=budget["action"],
            arms_completed=[],
        )
        return 5

    run_arms = (
        ALL_ARMS_ORDER
        if (is_synthetic or budget["include_example_only"])
        else tuple(a for a in ALL_ARMS_ORDER if a != ARM_EXAMPLE_ONLY)
    )

    # Step 3: Full run in strict priority order (no_notes -> SFT -> Eduardo -> C3_think -> [example_only])
    full_dir = run_dir / "full"
    full_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    arms_completed: list[str] = []
    for arm in run_arms:
        tasks = _build_tasks_for_arm(
            arm=arm,
            problems=problems,
            dialogues_by_arm=dialogues_by_arm,
            max_dialogues_per_problem=EXPECTED_DIALOGUES_PER_PROBLEM,
        )
        res = await _run_arm_phase(
            arm=arm,
            tasks=tasks,
            ckpt_path=full_dir / f"{arm}.jsonl",
            student_clients=student_clients,
            student_model=student_model,
            grader=grader,
            tokenizer=tokenizer,
            concurrency=int(args.concurrency),
            retry_failed_only=bool(args.retry_failed_only),
            require_author_module=require_author_module,
            run_totals=run_totals,
        )
        print(
            f"arm_done[{arm}]: ok={res['ok']} slots={res['completed_slots']}/{res['expected_slots']} "
            f"calls={res['phase_calls']} failures={res['phase_failures']} wall_s={res['wall_seconds']}"
        )
        if not res["ok"]:
            _emit_summary_receipt(
                status=f"ITEM131_FAILED_ARM_{arm}",
                rc=6,
                run_totals=run_totals,
                wall_s=time.monotonic() - t_start,
                smoke_passed=True,
                budget_action=budget["action"],
                arms_completed=arms_completed,
            )
            return 6
        arms_completed.append(arm)
        all_records.extend(res["records"])

    # Step 4: Paired bootstrap statistics across all rulers
    summary = compute_item131_summary(
        records=all_records,
        problems=problems,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )
    summary["budget_decision"] = budget
    summary["run_totals"] = dict(run_totals)
    summary["protocol"] = PROTOCOL_CONFIG
    _write_json_0600(run_dir / "item131_step1_summary.json", summary)

    final_status = "ITEM131_STEP1_SYNTHETIC_DONE" if is_synthetic else "ITEM131_STEP1_FULL_DONE"
    _emit_summary_receipt(
        status=final_status,
        rc=0,
        run_totals=run_totals,
        wall_s=time.monotonic() - t_start,
        smoke_passed=True,
        budget_action=budget["action"],
        arms_completed=arms_completed,
        summary=summary,
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Item 131 Step 1 Runner")
    ap.add_argument("--mode", choices=("pregpu-gate", "smoke-only", "live", "synthetic"), required=True)
    ap.add_argument("--base", type=Path, default=Path(PRO5000_BASE))
    ap.add_argument("--run-dir", type=Path, default=Path(DEFAULT_RUN_DIR))
    ap.add_argument("--val-parquet", type=Path, default=None)
    ap.add_argument("--author-lookup", type=Path, default=None)
    ap.add_argument("--pretest-ckpt", type=Path, default=None)
    ap.add_argument("--t053-stage3-jsonl", type=Path, default=None)
    ap.add_argument("--t053-stage1-jsonl", type=Path, default=None)
    ap.add_argument("--student-dir", type=Path, default=None)
    ap.add_argument("--student-api-bases", type=str, default="")
    ap.add_argument("--student-model-name", type=str, default="student-8b")
    ap.add_argument("--qwen4-api-base", type=str, default="")
    ap.add_argument("--qwen4-model-name", type=str, default="qwen4-35b-a3b")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--retry-failed-only", action="store_true")
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_DRAWS)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--synthetic-problems", type=int, default=12)
    args = ap.parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
