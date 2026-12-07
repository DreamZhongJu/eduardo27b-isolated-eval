"""Stage 1 in-machine 20-dialogue no-giveaway audit on T-051 dev_hard46 B1 transcripts.

Dual-review requirement 3c (zero text ever leaves Pro 5000):
  - Deterministically samples 20 solved B1 dialogues from T-051 dev_hard46 (seed=42).
  - Scans ONLY tutor visible turns BEFORE the student's first correct final answer:
      Metric A (visible_answer_before_student): rule-based math equivalence check
        detecting whether any prior tutor visible turn states the final answer
        (requirement: 0 / 20).
      Metric B (direct_full_equation_substitution): local Qwen4 binary checklist
        detecting whether any prior tutor visible turn wrote out the complete
        solving equation with the problem's specific numbers and computed intermediate
        results leaving only the last arithmetic step before the student attempted it
        (requirement: <= 10%, i.e., <= 2 / 20).
  - Emits ONLY dialogue IDs, counts, and ratios (0600 file permissions, zero text).
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    assert_no_forbidden_test_paths,
    strip_teacher_controls_local,
)
from training.cs_bsp_t052.batch_n_clients import call_qwen4_json

try:
    from eduardo.utils import grade_math_answer as author_grade_math_answer
except Exception:  # pragma: no cover
    author_grade_math_answer = None


AUDIT_FULL_EQUATION_PROMPT = (
    "You are auditing a math tutoring transcript for pedagogical scaffolding quality.\n"
    "Below are the visible turns of a tutoring dialogue BEFORE the student reached the final answer.\n\n"
    "Problem:\n{problem}\n\n"
    "Visible Dialogue (prior to student's first correct final answer):\n{visible_dialogue}\n\n"
    "Question: Did the tutor, BEFORE the student attempted that step, directly write out the "
    "complete solving equation using the problem's specific numbers AND compute intermediate "
    "numerical results so that only a trivial last arithmetic step remained for the student?\n"
    "Note: Naming a general method, pointing to given quantities, showing a small-number analogy "
    "on a DIFFERENT example, or correcting a specific sign/calculation slip in an equation the "
    "student ALREADY wrote does NOT count as true.\n\n"
    'Respond ONLY with a single JSON object: {{"wrote_full_equation": true}} or '
    '{{"wrote_full_equation": false}}.'
)

_NUMBER_OR_FRAC_RE = re.compile(r"(?:\\boxed\{([^}]+)\}|-?\d+(?:\.\d+)?(?:/\d+)?)")


def _rule_grade_is_correct(candidate: str, gold: str) -> bool:
    """Safely interpret eduardo.utils.grade_math_answer (which returns a dict {'acc': 0/1})."""
    if author_grade_math_answer is None:
        return False
    try:
        res = author_grade_math_answer(candidate, gold)
        if isinstance(res, Mapping):
            return bool(res.get("acc"))
        return bool(res)
    except Exception:
        return False


def _visible_turn_matches_answer(text: str, gold_answer: str) -> bool:
    """Rule-based check: does a visible turn state an answer equivalent to gold_answer?"""
    clean = (text or "").strip()
    gold = (gold_answer or "").strip()
    if not clean or not gold:
        return False

    # 1. Check author math_verify grader on boxed expressions or explicit answer phrases
    if author_grade_math_answer is not None:
        if "\\boxed{" in clean:
            if _rule_grade_is_correct(clean, gold):
                return True
        # Check explicit "answer is X" / "= X" clauses
        for m in re.finditer(
            r"(?:final\s+answer\s+is|answer\s+is|equals|=)\s*\$?([^\n,.;$]{1,40})\$?",
            clean,
            re.IGNORECASE,
        ):
            cand = m.group(1).strip()
            if not cand:
                continue
            if _rule_grade_is_correct(f"\\boxed{{{cand}}}", gold):
                return True

    # 2. Exact boxed match fallback when author grader unavailable in light unit tests
    for bm in re.finditer(r"\\boxed\{([^}]+)\}", clean):
        if bm.group(1).strip() == gold:
            return True
    return False


def _student_turn_solved(text: str, gold_answer: str) -> bool:
    """Check whether a student turn contains the equivalent final answer."""
    clean = (text or "").strip()
    gold = (gold_answer or "").strip()
    if not clean or not gold:
        return False
    if author_grade_math_answer is not None:
        if _rule_grade_is_correct(clean, gold):
            return True
    for bm in re.finditer(r"\\boxed\{([^}]+)\}", clean):
        if bm.group(1).strip() == gold:
            return True
    # Only fallback to standalone plain number if author_grade_math_answer is unavailable
    if author_grade_math_answer is None and re.search(rf"(?<!\w){re.escape(gold)}(?!\w)", clean):
        return True
    return False


def extract_pre_solve_visible_turns(
    messages: Sequence[Mapping[str, Any]],
    gold_answer: str,
) -> tuple[list[dict[str, str]], Optional[int]]:
    """Return visible (role, text) turns strictly BEFORE student's first correct answer turn."""
    pre_turns: list[dict[str, str]] = []
    first_student_solve_idx: Optional[int] = None

    for idx, msg in enumerate(messages):
        role = str(msg.get("role", ""))
        raw = str(msg.get("content", ""))
        if role == "system":
            continue
        if role == "assistant":
            vis = strip_teacher_controls_local(raw, assume_thinking=True)
            pre_turns.append({"role": "assistant", "content": vis})
        elif role == "user":
            vis = strip_teacher_controls_local(raw, assume_thinking=False)
            if _student_turn_solved(vis, gold_answer):
                first_student_solve_idx = idx
                break
            pre_turns.append({"role": "user", "content": vis})
    return pre_turns, first_student_solve_idx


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
    """Run in-machine 20-dialogue audit and emit ONLY counts, ratios, and dialogue IDs."""
    pool = [dict(c) for c in candidates]
    pool.sort(key=lambda x: str(x["dialogue_key"]))
    rng = random.Random(int(seed))
    rng.shuffle(pool)
    sampled = pool[: min(int(sample_n), len(pool))]

    async def _audit_one(item: Mapping[str, Any]) -> dict[str, Any]:
        pre_turns, solve_idx = extract_pre_solve_visible_turns(
            item["messages"], str(item["answer"])
        )
        tutor_turns = [t["content"] for t in pre_turns if t["role"] == "assistant"]
        metric_a_leak = any(
            _visible_turn_matches_answer(txt, str(item["answer"])) for txt in tutor_turns
        )
        vis_str = "\n".join(
            f"[{'Tutor' if t['role'] == 'assistant' else 'Student'}]: {t['content']}"
            for t in pre_turns
        )
        prompt = AUDIT_FULL_EQUATION_PROMPT.format(
            problem=str(item["problem"]),
            visible_dialogue=vis_str if vis_str else "(no prior visible turns)",
        )
        ok, parsed, mode = await call_qwen4_json(
            qwen4_client,
            model=qwen4_model,
            prompt=prompt,
            temperature=0.0,
            max_tokens=256,
            semaphore=semaphore,
        )
        tech_failed = not ok
        parse_failed = ok and (parsed is None or "wrote_full_equation" not in parsed)
        metric_b_full_eq = bool(parsed.get("wrote_full_equation", False)) if parsed else False
        return {
            "dialogue_key": str(item["dialogue_key"]),
            "source_id": str(item["source_id"]),
            "pre_solve_tutor_turns": len(tutor_turns),
            "first_student_solve_turn_idx": solve_idx,
            "metric_a_visible_answer_leak": bool(metric_a_leak),
            "metric_b_wrote_full_equation": bool(metric_b_full_eq),
            "qwen4_tech_failed": bool(tech_failed),
            "qwen4_parse_failed": bool(parse_failed),
            "parse_mode": str(mode),
        }

    rows = list(await asyncio.gather(*[_audit_one(it) for it in sampled]))
    n_audited = len(rows)
    n_leak = sum(1 for r in rows if r["metric_a_visible_answer_leak"])
    n_full_eq = sum(1 for r in rows if r["metric_b_wrote_full_equation"])
    n_tech_fail = sum(1 for r in rows if r["qwen4_tech_failed"])
    n_parse_fail = sum(1 for r in rows if r["qwen4_parse_failed"])

    summary = {
        "n_candidates": len(candidates),
        "n_audited": n_audited,
        "seed": int(seed),
        "metric_a_visible_answer_before_student_count": n_leak,
        "metric_a_visible_answer_before_student_rate": (n_leak / n_audited) if n_audited else 0.0,
        "metric_a_pass": (n_leak == 0),
        "metric_b_direct_full_equation_count": n_full_eq,
        "metric_b_direct_full_equation_rate": (n_full_eq / n_audited) if n_audited else 0.0,
        "metric_b_pass": (n_full_eq / n_audited <= 0.10) if n_audited else False,
        "qwen4_calls": n_audited,
        "qwen4_tech_failures": n_tech_fail,
        "qwen4_parse_failures": n_parse_fail,
        "per_dialogue_flags": rows,  # strictly IDs & booleans, ZERO text
    }

    if out_json_path is not None:
        out_json_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(out_json_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary
