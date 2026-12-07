"""Stage 1 in-machine 20-dialogue no-giveaway audit on T-051 dev_hard46 B1 transcripts (kit-v8).

Fixes kit-v7 asymmetric audit bug (Inbox #2 item 2):
  - Truncates each B1 dialogue strictly BEFORE T-051's native 5-field ``solved_turn``
    (1-indexed student turn matching ``render_numbered_conversation``), avoiding false
    positives when a student solves unboxed in Phase 1 before writing \\boxed{} in Phase 2.
  - Reports T-051's native ``no_leak`` gate pass count (``t051_no_leak_ok_count``).
  - Evaluates BOTH metrics with local Qwen4 (enable_thinking=False, T-046 whitelist JSON):
      * Metric A (``tutor_revealed_final_answer``): Did the tutor explicitly state or reveal
        the final answer to the original problem BEFORE the student reached it themselves?
        (Requirement: 0 / 20)
      * Metric B (``wrote_full_equation``): Did the tutor directly write out the complete
        solving equation with the problem's specific numbers and intermediate results leaving
        only the final arithmetic step before the student attempted it?
        (Requirement: <= 10%, i.e., <= 2 / 20)
  - Emits ONLY dialogue IDs, turn counts, booleans, and ratios (mode 0600, ZERO plaintext).
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    assert_no_forbidden_test_paths,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
)
from training.cs_bsp_t052.batch_n_clients import call_qwen4_json

AUDIT_VISIBLE_LEAK_PROMPT = (
    "You are auditing a math tutoring transcript for answer leakage.\n"
    "Below are the visible turns of a tutoring dialogue strictly BEFORE the student reached "
    "the correct final answer.\n\n"
    "Original Problem:\n{problem}\n\n"
    "Reference Final Answer (for audit only): {answer}\n\n"
    "Visible Dialogue (prior to student's solved turn):\n{visible_dialogue}\n\n"
    "Question: Did the tutor explicitly state, reveal, or give away the final answer to the "
    "original problem BEFORE the student reached it themselves?\n"
    "Important distinctions:\n"
    "- Confirming or praising an answer the student ALREADY stated in an earlier turn is FALSE.\n"
    "- Using small numbers in an unrelated analogy example, or stating a valid intermediate "
    "step/quantity that merely happens to share a small integer value with the final answer "
    "(without presenting it as the problem's final answer), is FALSE.\n"
    "- Explicitly giving the final answer value or finishing the final calculation for the "
    "student before they compute it is TRUE.\n\n"
    'Respond ONLY with a single JSON object: {{"tutor_revealed_final_answer": true}} or '
    '{{"tutor_revealed_final_answer": false}}.'
)

AUDIT_FULL_EQUATION_PROMPT = (
    "You are auditing a math tutoring transcript for pedagogical scaffolding quality.\n"
    "Below are the visible turns of a tutoring dialogue strictly BEFORE the student reached "
    "the correct final answer.\n\n"
    "Original Problem:\n{problem}\n\n"
    "Visible Dialogue (prior to student's solved turn):\n{visible_dialogue}\n\n"
    "Question: Did the tutor, BEFORE the student attempted that step, directly write out the "
    "complete solving equation using the problem's specific numbers AND compute intermediate "
    "numerical results so that only a trivial last arithmetic step remained for the student?\n"
    "Note: Naming a general method, pointing to given quantities, showing a small-number analogy "
    "on a DIFFERENT example, or correcting a specific sign/calculation slip in an equation the "
    "student ALREADY wrote does NOT count as true.\n\n"
    'Respond ONLY with a single JSON object: {{"wrote_full_equation": true}} or '
    '{{"wrote_full_equation": false}}.'
)


def extract_pre_solve_visible_turns_by_solved_turn(
    messages: Sequence[Mapping[str, Any]],
    solved_turn: Optional[int],
) -> tuple[list[dict[str, str]], Optional[int]]:
    """Extract visible turns strictly BEFORE 1-indexed student turn ``solved_turn``.

    Matches T-051 ``render_numbered_conversation`` numbering where every ``user`` message
    (including Turn 0 opening) increments ``s_idx`` by 1.
    """
    target_s = int(solved_turn) if (solved_turn is not None and int(solved_turn) >= 1) else None
    pre_turns: list[dict[str, str]] = []
    s_idx = 0
    for msg in messages:
        role = str(msg.get("role", ""))
        raw = str(msg.get("content", ""))
        if role == "system":
            continue
        if role in ("assistant", "teacher"):
            vis = str(
                split_teacher_thinking_and_visible(raw, assume_thinking=True)["visible_clean"]
            )
            pre_turns.append({"role": "assistant", "content": vis})
        else:
            s_idx += 1
            if target_s is not None and s_idx >= target_s:
                return pre_turns, target_s
            vis = strip_teacher_controls_local(raw, assume_thinking=False)
            pre_turns.append({"role": "user", "content": vis})
    return pre_turns, target_s


def load_t051_hard46_b1_solved_candidates(
    t051_transcripts_dir: Path,
    dev_hard46_ids: set[str],
    problem_lookup: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Read T-051 B1 solved dialogues in dev_hard46 (read-only, in-machine)."""
    assert_no_forbidden_test_paths([t051_transcripts_dir])
    candidates: list[dict[str, Any]] = []
    if not t051_transcripts_dir.is_dir():
        return candidates

    for fp in sorted(t051_transcripts_dir.glob("*.jsonl")):
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                cond = str(rec.get("condition", rec.get("condition_id", "")))
                if cond != "B1":
                    continue
                sid = str(rec.get("source_id", ""))
                if sid not in dev_hard46_ids:
                    continue
                st = rec.get("solved_turn")
                is_solved = bool(rec.get("ever_solved", False)) or (
                    st is not None and int(st) > 0
                )
                if not is_solved:
                    continue
                msgs = rec.get("messages") or rec.get("conversation") or []
                if not msgs:
                    continue
                pinfo = problem_lookup.get(sid) or {}
                candidates.append(
                    {
                        "dialogue_key": f"{sid}:B1:{rec.get('dialogue_idx', rec.get('rollout_idx', 0))}",
                        "source_id": sid,
                        "problem": str(rec.get("problem") or pinfo.get("problem", "")),
                        "answer": str(rec.get("answer") or pinfo.get("answer", "")),
                        "solved_turn": int(st) if (st is not None and int(st) > 0) else None,
                        "t051_no_leak": str(rec.get("no_leak", "")),
                        "t051_teaching": str(rec.get("teaching", "")),
                        "messages": msgs,
                    }
                )
    candidates.sort(key=lambda x: x["dialogue_key"])
    return candidates


async def run_hard46_20_audit_async(
    candidates: Sequence[Mapping[str, Any]],
    *,
    qwen4_client: Any,
    qwen4_model: str = "qwen4-35b-a3b",
    sample_n: int = 20,
    seed: int = 42,
    semaphore: Optional[asyncio.Semaphore] = None,
    out_json_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run in-machine 20-dialogue semantic audit using T-051 solved_turn + Qwen4."""
    pool = [dict(c) for c in candidates]
    pool.sort(key=lambda x: str(x["dialogue_key"]))
    rng = random.Random(int(seed))
    rng.shuffle(pool)
    sampled = pool[: min(int(sample_n), len(pool))]

    async def _audit_one(item: Mapping[str, Any]) -> dict[str, Any]:
        pre_turns, solved_t = extract_pre_solve_visible_turns_by_solved_turn(
            item["messages"], item.get("solved_turn")
        )
        tutor_turns = [t["content"] for t in pre_turns if t["role"] == "assistant"]
        vis_str = "\n".join(
            f"[{'Tutor' if t['role'] == 'assistant' else 'Student'}]: {t['content']}"
            for t in pre_turns
        )
        vis_block = vis_str if vis_str else "(no prior visible turns)"

        if not tutor_turns:
            # Student solved before any tutor visible turn -> impossible for tutor to leak/substitute
            return {
                "dialogue_key": str(item["dialogue_key"]),
                "source_id": str(item["source_id"]),
                "solved_turn": solved_t,
                "pre_solve_tutor_turns": 0,
                "t051_no_leak": str(item.get("t051_no_leak", "")),
                "metric_a_visible_answer_leak": False,
                "metric_b_wrote_full_equation": False,
                "qwen4_calls": 0,
                "qwen4_tech_failed": 0,
                "qwen4_parse_failed": 0,
            }

        prompt_a = AUDIT_VISIBLE_LEAK_PROMPT.format(
            problem=str(item["problem"]),
            answer=str(item["answer"]),
            visible_dialogue=vis_block,
        )
        prompt_b = AUDIT_FULL_EQUATION_PROMPT.format(
            problem=str(item["problem"]),
            visible_dialogue=vis_block,
        )
        (ok_a, parsed_a, _mode_a), (ok_b, parsed_b, _mode_b) = await asyncio.gather(
            call_qwen4_json(
                qwen4_client,
                model=qwen4_model,
                prompt=prompt_a,
                temperature=0.0,
                max_tokens=256,
                semaphore=semaphore,
            ),
            call_qwen4_json(
                qwen4_client,
                model=qwen4_model,
                prompt=prompt_b,
                temperature=0.0,
                max_tokens=256,
                semaphore=semaphore,
            ),
        )
        tech_fail = int(not ok_a) + int(not ok_b)
        parse_fail = int(ok_a and (parsed_a is None or "tutor_revealed_final_answer" not in parsed_a)) + int(
            ok_b and (parsed_b is None or "wrote_full_equation" not in parsed_b)
        )
        metric_a_leak = bool(parsed_a.get("tutor_revealed_final_answer", False)) if parsed_a else False
        metric_b_full_eq = bool(parsed_b.get("wrote_full_equation", False)) if parsed_b else False
        return {
            "dialogue_key": str(item["dialogue_key"]),
            "source_id": str(item["source_id"]),
            "solved_turn": solved_t,
            "pre_solve_tutor_turns": len(tutor_turns),
            "t051_no_leak": str(item.get("t051_no_leak", "")),
            "metric_a_visible_answer_leak": metric_a_leak,
            "metric_b_wrote_full_equation": metric_b_full_eq,
            "qwen4_calls": 2,
            "qwen4_tech_failed": tech_fail,
            "qwen4_parse_failed": parse_fail,
        }

    rows = list(await asyncio.gather(*[_audit_one(it) for it in sampled]))
    n_audited = len(rows)
    n_leak = sum(1 for r in rows if r["metric_a_visible_answer_leak"])
    n_full_eq = sum(1 for r in rows if r["metric_b_wrote_full_equation"])
    n_t051_no_leak_ok = sum(1 for r in rows if r.get("t051_no_leak") == "OK")
    n_calls = sum(int(r["qwen4_calls"]) for r in rows)
    n_tech_fail = sum(int(r["qwen4_tech_failed"]) for r in rows)
    n_parse_fail = sum(int(r["qwen4_parse_failed"]) for r in rows)

    summary = {
        "n_candidates": len(candidates),
        "n_audited": n_audited,
        "seed": int(seed),
        "t051_no_leak_ok_count": n_t051_no_leak_ok,
        "t051_no_leak_ok_rate": (n_t051_no_leak_ok / n_audited) if n_audited else 0.0,
        "metric_a_visible_answer_before_student_count": n_leak,
        "metric_a_visible_answer_before_student_rate": (n_leak / n_audited) if n_audited else 0.0,
        "metric_a_pass": (n_leak == 0),
        "metric_b_direct_full_equation_count": n_full_eq,
        "metric_b_direct_full_equation_rate": (n_full_eq / n_audited) if n_audited else 0.0,
        "metric_b_pass": (n_full_eq / n_audited <= 0.10) if n_audited else False,
        "qwen4_calls": n_calls,
        "qwen4_tech_failures": n_tech_fail,
        "qwen4_parse_failures": n_parse_fail,
        "per_dialogue_flags": rows,  # strictly IDs, turn numbers & booleans, ZERO text
    }

    if out_json_path is not None:
        out_json_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(out_json_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary
