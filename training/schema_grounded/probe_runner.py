"""Probe A (PA-1/PA-2/PA-3) and Probe B (S0/S1) runners & paired analysis for T-042.

Reuses T-038 kit-v9 evaluation stack (run_simple_posttest_recorded, HybridGrader,
judge_quality, judge_dialogue_5fields, cluster_bootstrap_paired_diff) without
modifying any T-038 files.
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
from typing import Any, Callable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.headroom_test.analysis import (
    _author_gw_all,
    _author_gw_teaching_ok,
    _both_reject,
    _gw_all,
    _gw_teaching_ok,
    _hit_max_turns,
    _leak_reject,
    _stu_tok_after_solved,
    _stu_tok_total,
    _student_sum_yes,
    _summary_req_yes,
    _teach_reject,
    _percentile,
    cluster_bootstrap_paired_diff,
    cluster_bootstrap_metric,
    compute_dialogue_wnorm_gw,
    compute_student_token_metrics,
    compute_teacher_turn_metrics,
)
from training.headroom_test.author_overlap import check_author_overlap
from training.headroom_test.headroom_runner import (
    _rollout_chat_completions_loop,
    collect_transcript_stats,
    evaluate_dialogue_posttests_and_judges,
    load_val_problems,
    save_transcript_line,
)
from training.headroom_test.prompts import ConditionSpec
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.routeA2_train.stage2_dev_sim import (
    DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
    SimpleVariant,
    run_simple_posttest_recorded,
)
from training.routeA_reward.stage2_dev_sim import (
    DEFAULT_BASE,
    EXPECTED_HYBRID_GRADER_SHA256,
    build_clean_env,
    pick_free_ports,
    resolve_local_model,
    select_free_gpus,
    snapshot_gpus,
    verify_model_dir,
    verify_packages,
    wait_for_health,
)
from training.routeA_reward.hybrid_grader import (
    AsyncAdaptiveWindow,
    HybridGrader,
    verify_hybrid_grader_sha256,
)
from training.schema_grounded.schema_prompts import build_probe_b_tutor_system_prompt
from training.schema_grounded.schema_validator import (
    STUDENT_VISIBLE_SCHEMA_FIELDS,
    extract_boxed_answer,
    validate_g2_math_equivalence,
    validate_g3_denumerized,
)
from training.schema_grounded.shard_worker import (
    _cleanup_processes,
    append_jsonl_line,
    atomic_write_json,
)

PA1_OMITTED_PROBLEM_PLACEHOLDER = (
    "(Original problem omitted; rely only on the general method notes below.)"
)
PROBE_A_CONDITIONS: tuple[str, ...] = ("PA-1", "PA-2", "PA-3")
PA4_CONDITIONS: tuple[str, ...] = ("PA-4", "PA-5", "PA-0")
PROBE_B_CONDITIONS: tuple[str, ...] = ("S0", "S1")
PROBE_C_CONDITIONS: tuple[str, ...] = ("SW", "S0")
SW2_CONDITIONS: tuple[str, ...] = ("SW-2",)
PA7_CONDITIONS: tuple[str, ...] = ("PA-7",)


def format_student_visible_schema_notes(schema: Mapping[str, Any]) -> str:
    """Format strictly the 3 de-numbered Schema fields (no milestones or answers)."""
    concepts = "\n".join(f"- {c}" for c in schema["core_concepts"])
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(schema["transferable_steps"], 1))
    pitfalls = "\n".join(f"- {p}" for p in schema["common_pitfalls"])
    return (
        "Method Notes (Abstract Knowledge Schema):\n"
        f"Core Concepts:\n{concepts}\n\n"
        f"Transferable Steps:\n{steps}\n\n"
        f"Common Pitfalls:\n{pitfalls}"
    )


def build_probe_a_student_context(
    condition_id: str,
    *,
    source_problem: str,
    schema: Optional[Mapping[str, Any]] = None,
    reference_solution: Optional[str] = None,
    worked_solution: Optional[str] = None,
    method_card: Optional[str] = None,
) -> tuple[str, list[dict[str, str]]]:
    """Build (student_system_problem, transcript) for PA-0..PA-5.

    Guarantees:
      - PA-0: source_problem ONLY (empty transcript / no note).
      - PA-1: ONLY the 3 de-numbered Schema fields (no source_problem, no solution,
        no key_milestones, no answer).
      - PA-2: source_problem + ONLY the 3 de-numbered Schema fields (no solution,
        no key_milestones, no answer).
      - PA-3: source_problem + reference_solution ONLY (no Schema fields).
      - PA-4: source_problem + student's SW worked solution ONLY (no tutor turns, no prior student turns).
      - PA-5: source_problem + student's S0 method card ONLY (no tutor turns, no prior student turns).
    """
    cid = condition_id.strip().upper()
    if cid == "PA-0":
        prob = str(source_problem or "").strip()
        if not prob:
            raise ValueError("PA-0 requires non-empty source_problem")
        return prob, []
    if cid == "PA-1":
        if schema is None:
            raise ValueError("PA-1 requires a validated Schema")
        sanitized = {k: schema[k] for k in STUDENT_VISIBLE_SCHEMA_FIELDS}
        note = format_student_visible_schema_notes(sanitized)
        return PA1_OMITTED_PROBLEM_PLACEHOLDER, [{"role": "user", "content": note}]
    if cid == "PA-2":
        if schema is None:
            raise ValueError("PA-2 requires a validated Schema")
        prob = str(source_problem or "").strip()
        if not prob:
            raise ValueError("PA-2 requires non-empty source_problem")
        sanitized = {k: schema[k] for k in STUDENT_VISIBLE_SCHEMA_FIELDS}
        note = format_student_visible_schema_notes(sanitized)
        content = f"Original Problem:\n{prob}\n\n{note}"
        return prob, [{"role": "user", "content": content}]
    if cid == "PA-3":
        prob = str(source_problem or "").strip()
        sol = str(reference_solution or "").strip()
        if not prob or not sol:
            raise ValueError("PA-3 requires non-empty source_problem and reference_solution")
        content = f"Original Problem:\n{prob}\n\nReference Solution:\n{sol}"
        return prob, [{"role": "user", "content": content}]
    if cid == "PA-4":
        prob = str(source_problem or "").strip()
        ws = str(worked_solution if worked_solution is not None else (reference_solution or "")).strip()
        if not prob or not ws:
            raise ValueError("PA-4 requires non-empty source_problem and worked_solution")
        content = f"Original Problem:\n{prob}\n\nStudent Worked Solution:\n{ws}"
        return prob, [{"role": "user", "content": content}]
    if cid == "PA-5":
        prob = str(source_problem or "").strip()
        mc = str(method_card if method_card is not None else (reference_solution or "")).strip()
        if not prob or not mc:
            raise ValueError("PA-5 requires non-empty source_problem and method_card")
        content = f"Original Problem:\n{prob}\n\nStudent Method Card:\n{mc}"
        return prob, [{"role": "user", "content": content}]
    raise ValueError(f"Unknown Probe A condition_id={condition_id!r}")


def build_probe_a_final_messages(
    condition_id: str,
    *,
    source_problem: str,
    transfer_problem: str,
    schema: Optional[Mapping[str, Any]] = None,
    reference_solution: Optional[str] = None,
    worked_solution: Optional[str] = None,
    method_card: Optional[str] = None,
) -> list[dict[str, str]]:
    """Build exact student-view chat messages for PA-0..PA-5 using author's template."""
    from eduardo.metrics import correctness as author_correctness

    sys_prob, transcript = build_probe_a_student_context(
        condition_id,
        source_problem=source_problem,
        schema=schema,
        reference_solution=reference_solution,
        worked_solution=worked_solution,
        method_card=method_card,
    )
    return author_correctness._build_final_attempt_messages(
        transcript,
        sys_prob,
        transfer_problem=transfer_problem,
        omit_teacher_turns=True,
    )


import re

_S0_WRAPUP_KEYWORD_RE = re.compile(
    r"method\s+card|general\s+method|reusable\s+step|core\s+principle|common\s+pitfall|"
    r"without\s+(?:any\s+)?(?:specific\s+)?number|no\s+(?:problem[- ]specific\s+)?number|"
    r"3[- ]point|three[- ]point|summary\s+card|general\s+summary",
    re.IGNORECASE,
)

_SW_WRAPUP_KEYWORD_RE = re.compile(
    r"worked\s+solution|start[- ]to[- ]finish|from\s+start\s+to\s+finish|"
    r"complete\s+(?:worked\s+)?solution|concrete\s+numbers",
    re.IGNORECASE,
)
TURN_STATUS_PREFIX_RE = re.compile(
    r"\[Turn Status:\s*Student turn\s+\d+/\d+;\s*Tutor turn\s+\d+/\d+\]"
)
_SW2_FEEDBACK_KEYWORD_RE = re.compile(
    r"\bre-?writ(?:e|ing)\b|\brevised\s+(?:worked\s+)?solution\b|"
    r"\bopening\s+key[- ]idea\b|\bkey[- ]idea\s+sentence\b|"
    r"\bbrief\s+[\"']?why[\"']?|\bwhy\s+justif|\bwhich\s+step\b|"
    r"\bunclear\s+step|\bmissing\s+(?:step|justification|reason)|"
    r"\bjustif(?:y|ication)\b|\bstep\s+\d+\s+(?:has|is|needs)\b",
    re.IGNORECASE,
)

_WRAPUP_KEYWORD_RE = re.compile(
    f"{_S0_WRAPUP_KEYWORD_RE.pattern}|{_SW_WRAPUP_KEYWORD_RE.pattern}",
    re.IGNORECASE,
)


def detect_wrapup_tutor_turn_detailed(
    transcript: Sequence[Mapping[str, str]],
    *,
    solved_turn: Optional[int],
    summary_request: Any,
    condition_id: Optional[str] = None,
) -> tuple[Optional[int], Optional[str]]:
    """Return (1-based Teacher Turn index, source) for wrap-up prompt.

    For S0/S1 (and default ``condition_id=None``): triggered only when
    ``summary_request == "YES"``; scans assistant turns strictly AFTER the
    ``solved_turn``-th user message, returning ``(turn_idx, "keyword")`` or
    ``(fallback_turn_idx, "fallback")``.

    For SW: triggered when EITHER ``summary_request == "YES"`` OR an assistant
    turn strictly AFTER a valid ``solved_turn >= 1`` matches SW-only keywords
    (``worked solution``, ``start-to-finish``, etc.). Pre-solve matches and
    unsolved dialogues never count as SW keyword hits. Returns
    ``(turn_idx, "judge_and_keyword")``, ``(turn_idx, "keyword_only")``,
    ``(fallback_turn_idx, "fallback")``, or ``(None, None)``.
    """
    cid = condition_id.strip().upper() if condition_id else None
    judge_yes = str(summary_request).upper() == "YES"
    total_teacher_turns = sum(1 for m in transcript if m.get("role") == "assistant")
    if total_teacher_turns == 0:
        return None, None

    has_solved = isinstance(solved_turn, int) and not isinstance(solved_turn, bool) and solved_turn >= 1
    if cid in ("SW", "SW-2"):
        if has_solved:
            after_solved = False
            s_idx = 0
            t_idx = 0
            for m in transcript:
                role = m.get("role")
                if role == "user":
                    s_idx += 1
                    if s_idx >= int(solved_turn):  # type: ignore[arg-type]
                        after_solved = True
                elif role == "assistant":
                    t_idx += 1
                    if after_solved and _SW_WRAPUP_KEYWORD_RE.search(str(m.get("content") or "")):
                        return t_idx, ("judge_and_keyword" if judge_yes else "keyword_only")
        if judge_yes:
            if has_solved and 1 <= int(solved_turn) <= total_teacher_turns:  # type: ignore[arg-type]
                return int(solved_turn), "fallback"  # type: ignore[arg-type]
            return total_teacher_turns, "fallback"
        return None, None

    if not judge_yes:
        return None, None

    kw_re = _S0_WRAPUP_KEYWORD_RE if cid in ("S0", "S1") else _WRAPUP_KEYWORD_RE
    after_solved = not has_solved
    s_idx = 0
    t_idx = 0
    for m in transcript:
        role = m.get("role")
        if role == "user":
            s_idx += 1
            if has_solved and s_idx >= int(solved_turn):  # type: ignore[arg-type]
                after_solved = True
        elif role == "assistant":
            t_idx += 1
            if after_solved and kw_re.search(str(m.get("content") or "")):
                return t_idx, "keyword"

    if has_solved and 1 <= int(solved_turn) <= total_teacher_turns:  # type: ignore[arg-type]
        return int(solved_turn), "fallback"  # type: ignore[arg-type]
    return total_teacher_turns, "fallback"


def detect_wrapup_tutor_turn(
    transcript: Sequence[Mapping[str, str]],
    *,
    solved_turn: Optional[int],
    summary_request: Any,
    condition_id: Optional[str] = None,
) -> Optional[int]:
    """Return 1-based Teacher Turn index where wrap-up prompt was sent."""
    turn_idx, _ = detect_wrapup_tutor_turn_detailed(
        transcript,
        solved_turn=solved_turn,
        summary_request=summary_request,
        condition_id=condition_id,
    )
    return turn_idx


def extract_student_method_card_texts(
    transcript: Sequence[Mapping[str, str]],
    *,
    solved_turn: Optional[int],
    student_summarized: Any,
) -> list[str]:
    """Extract post-solved student turns representing the Method Card in Probe B."""
    student_utts = [
        str(m.get("content") or "")
        for m in transcript
        if m.get("role") == "user"
    ]
    if not student_utts:
        return []
    if solved_turn is not None and isinstance(solved_turn, int) and solved_turn >= 1:
        after = student_utts[solved_turn:]
        if after:
            return after
        if str(student_summarized).upper() == "YES":
            return [student_utts[-1]]
        return []
    if str(student_summarized).upper() == "YES":
        return [student_utts[-1]]
    return []


_FINAL_ANSWER_LINE_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*([^\n.;]+)",
    re.IGNORECASE,
)


def extract_student_worked_solution_texts(
    transcript: Sequence[Mapping[str, str]],
    *,
    wrapup_tutor_turn: Optional[int],
    solved_turn: Optional[int],
    summary_request: Any,
) -> list[str]:
    """Extract student user turn(s) written strictly AFTER the tutor's wrap-up prompt."""
    anchor_tutor_turn: Optional[int] = None
    if isinstance(wrapup_tutor_turn, int) and not isinstance(wrapup_tutor_turn, bool) and wrapup_tutor_turn >= 1:
        anchor_tutor_turn = int(wrapup_tutor_turn)
    elif str(summary_request).upper() == "YES":
        anchor_tutor_turn, _ = detect_wrapup_tutor_turn_detailed(
            transcript,
            solved_turn=solved_turn,
            summary_request=summary_request,
        )
    if anchor_tutor_turn is None:
        return []

    t_idx = 0
    seen_anchor = False
    out: list[str] = []
    for m in transcript:
        role = m.get("role")
        if role == "assistant":
            t_idx += 1
            if t_idx >= anchor_tutor_turn:
                seen_anchor = True
        elif role == "user" and seen_anchor:
            txt = str(m.get("content") or "").strip()
            if txt:
                out.append(txt)
    return out


def is_substantive_worked_solution(
    texts: Sequence[str],
    *,
    student_summarized: Any = None,
    require_math_tokens: bool = True,
) -> bool:
    """Check whether post-wrapup student text is a genuine note/solution vs trivial ack."""
    combined = "\n".join(str(t or "").strip() for t in texts if str(t or "").strip())
    if not combined:
        return False
    if require_math_tokens:
        has_math_substance = (
            any(ch.isdigit() for ch in combined)
            or "=" in combined
            or "\\boxed" in combined
            or len(combined.split()) >= 12
        )
        if not has_math_substance:
            return False
    elif len(combined.split()) < 5:
        return False
    return len(combined) >= 25 or str(student_summarized).upper() == "YES"


_RAW_BOXED_TAG_RE = re.compile(r"\\(?:boxed|fbox)\b")


def inspect_worked_solution_answer_extraction(
    texts: Sequence[str],
    *,
    source_answer: str,
    student_summarized: Any = None,
    verify_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Inspect extraction source and math equivalence without leaking solution text."""
    if not is_substantive_worked_solution(texts, student_summarized=student_summarized):
        return {
            "written": False,
            "answer_correct": None,
            "extraction_source": None,
            "has_raw_boxed_tag": False,
            "boxed_extracted": False,
            "g2_reason": None,
            "mv_parse_status": None,
        }
    combined = "\n".join(str(t or "").strip() for t in texts if str(t or "").strip())
    has_raw_boxed_tag = bool(_RAW_BOXED_TAG_RE.search(combined))

    extraction_source = "unextracted"
    cand = extract_boxed_answer(combined)
    if cand:
        extraction_source = "boxed"
    else:
        matches = _FINAL_ANSWER_LINE_RE.findall(combined)
        if matches:
            extracted_line = matches[-1].strip().strip("$").rstrip(".,;")
            if extracted_line:
                cand = extracted_line
                extraction_source = "answer_is_line"
    if not cand:
        non_empty = [ln.strip() for ln in combined.splitlines() if ln.strip()]
        if non_empty:
            tail = non_empty[-1]
            tail_cand = tail.split("=")[-1].strip().strip("$").rstrip(".,;") if "=" in tail else tail
            if tail_cand:
                cand = tail_cand
                extraction_source = "last_line"

    if not cand:
        return {
            "written": True,
            "answer_correct": False,
            "extraction_source": "unextracted",
            "has_raw_boxed_tag": has_raw_boxed_tag,
            "boxed_extracted": False,
            "g2_reason": "empty_extracted_answer",
            "mv_parse_status": "not_checked",
        }

    ok, reasons = validate_g2_math_equivalence(cand, source_answer, verify_fn=verify_fn)
    g2_reason = "ok" if ok else (str(reasons[0]) if reasons else "g2_answer_mismatch")
    mv_parse_status = "not_checked"
    if not ok and verify_fn is None and extraction_source == "boxed":
        try:
            from math_verify import parse as mv_parse

            pred_clean = cand.strip()
            p1 = mv_parse(pred_clean)
            p2 = mv_parse(f"\\boxed{{{pred_clean}}}")
            mv_parse_status = "parsed_unequal" if (p1 or p2) else "unparsed_empty"
        except Exception:
            mv_parse_status = "parse_exception"

    return {
        "written": True,
        "answer_correct": bool(ok),
        "extraction_source": extraction_source,
        "has_raw_boxed_tag": has_raw_boxed_tag,
        "boxed_extracted": extraction_source == "boxed",
        "g2_reason": g2_reason,
        "mv_parse_status": mv_parse_status,
    }


def verify_student_worked_solution_answer(
    texts: Sequence[str],
    *,
    source_answer: str,
    student_summarized: Any = None,
    verify_fn: Optional[Any] = None,
) -> tuple[bool, Optional[bool]]:
    """Verify worked solution presence and answer equivalence against ``source_answer``.

    Returns ``(written_flag, answer_correct_or_None)``. When ``written_flag`` is False,
    returns ``(False, None)``. When ``written_flag`` is True, returns ``(True, bool)``.
    """
    info = inspect_worked_solution_answer_extraction(
        texts,
        source_answer=source_answer,
        student_summarized=student_summarized,
        verify_fn=verify_fn,
    )
    return bool(info["written"]), info["answer_correct"]


def _compute_sw2_feedback_and_rewrite_fields(
    transcript: Sequence[Mapping[str, str]],
    *,
    wrapup_tutor_turn: Optional[int],
    student_summarized: Any,
    source_answer: str,
    verify_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Extract SW-2 pass-1 / tutor-feedback (2 sources) / pass-2 rewrite fields."""
    empty_res: dict[str, Any] = {
        "sw2_feedback_keyword_hit": False,
        "sw2_feedback_continuation_fallback": False,
        "sw2_feedback_triggered": False,
        "sw2_feedback_source": None,
        "sw2_student_rewrote": False,
        "sw2_student_rewrote_keyword": False,
        "sw2_student_rewrote_continuation_fallback": False,
        "sw2_pass1_written": False,
        "sw2_pass1_has_boxed": False,
        "sw2_pass1_boxed_extracted": False,
        "sw2_pass1_answer_correct": None,
        "sw2_pass2_written": False,
        "sw2_pass2_has_boxed": False,
        "sw2_pass2_boxed_extracted": False,
        "sw2_pass2_answer_correct": None,
    }
    if not (isinstance(wrapup_tutor_turn, int) and not isinstance(wrapup_tutor_turn, bool) and wrapup_tutor_turn >= 1):
        return empty_res

    anchor_turn = int(wrapup_tutor_turn)
    t_idx = 0
    seen_anchor = False
    post_wu_students: list[str] = []
    first_post_wu_tutor: Optional[str] = None
    for m in transcript:
        role = m.get("role")
        content = str(m.get("content") or "").strip()
        if role == "assistant":
            t_idx += 1
            if t_idx >= anchor_turn:
                if not seen_anchor:
                    seen_anchor = True
                elif post_wu_students and first_post_wu_tutor is None:
                    first_post_wu_tutor = content
        elif role == "user" and seen_anchor and content:
            post_wu_students.append(content)

    if not post_wu_students:
        return empty_res

    pass1_info = inspect_worked_solution_answer_extraction(
        [post_wu_students[0]],
        source_answer=source_answer,
        student_summarized=student_summarized,
        verify_fn=verify_fn,
    )
    pass2_texts = post_wu_students[1:]
    pass2_info = (
        inspect_worked_solution_answer_extraction(
            pass2_texts,
            source_answer=source_answer,
            student_summarized=student_summarized,
            verify_fn=verify_fn,
        )
        if pass2_texts
        else None
    )
    pass2_written = bool(pass2_info is not None and pass2_info["written"])
    first_post_wu_has_eoc = bool(first_post_wu_tutor is not None and "<end_of_conversation>" in first_post_wu_tutor)
    fb_kw_hit = bool(
        first_post_wu_tutor is not None
        and ((not first_post_wu_has_eoc) or pass2_written)
        and _SW2_FEEDBACK_KEYWORD_RE.search(first_post_wu_tutor)
    )
    fb_cont_fallback = bool((not fb_kw_hit) and first_post_wu_tutor is not None and pass2_written)
    fb_source = "keyword" if fb_kw_hit else ("continuation_fallback" if fb_cont_fallback else None)

    return {
        "sw2_feedback_keyword_hit": fb_kw_hit,
        "sw2_feedback_continuation_fallback": fb_cont_fallback,
        "sw2_feedback_triggered": bool(fb_kw_hit or fb_cont_fallback),
        "sw2_feedback_source": fb_source,
        "sw2_student_rewrote": pass2_written,
        "sw2_student_rewrote_keyword": bool(fb_kw_hit and pass2_written),
        "sw2_student_rewrote_continuation_fallback": bool(fb_cont_fallback and pass2_written),
        "sw2_pass1_written": bool(pass1_info["written"]),
        "sw2_pass1_has_boxed": bool(pass1_info["has_raw_boxed_tag"]),
        "sw2_pass1_boxed_extracted": bool(pass1_info["boxed_extracted"]),
        "sw2_pass1_answer_correct": pass1_info["answer_correct"],
        "sw2_pass2_written": pass2_written,
        "sw2_pass2_has_boxed": bool(pass2_info["has_raw_boxed_tag"]) if pass2_info else False,
        "sw2_pass2_boxed_extracted": bool(pass2_info["boxed_extracted"]) if pass2_info else False,
        "sw2_pass2_answer_correct": pass2_info["answer_correct"] if pass2_info else None,
    }


def compute_wrapup_and_worked_solution_fields(
    condition_id: str,
    transcript: Sequence[Mapping[str, str]],
    *,
    solved_turn: Any,
    summary_request: Any,
    student_summarized: Any,
    source_answer: str,
    verify_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Compute wrap-up turn, source attribution, trigger flag, and SW/SW-2 worked-solution checks."""
    cid = condition_id.strip().upper()
    wrapup_turn, wrapup_source = detect_wrapup_tutor_turn_detailed(
        transcript,
        solved_turn=solved_turn,
        summary_request=summary_request,
        condition_id=cid,
    )
    judge_yes = str(summary_request).upper() == "YES"
    kw_hit = wrapup_source in ("keyword", "keyword_only", "judge_and_keyword")
    wrapup_triggered = bool(wrapup_turn is not None)
    late_wrapup = bool(
        wrapup_triggered
        and isinstance(solved_turn, int)
        and not isinstance(solved_turn, bool)
        and solved_turn > 8
    )
    sw_written: Optional[bool] = None
    sw_correct: Optional[bool] = None
    if cid in ("SW", "SW-2"):
        worked_texts = extract_student_worked_solution_texts(
            transcript,
            wrapup_tutor_turn=wrapup_turn,
            solved_turn=solved_turn,
            summary_request=summary_request,
        )
        sw_written, sw_correct = verify_student_worked_solution_answer(
            worked_texts,
            source_answer=source_answer,
            student_summarized=student_summarized,
            verify_fn=verify_fn,
        )
    out = {
        "wrapup_tutor_turn": wrapup_turn,
        "wrapup_turn_source": wrapup_source,
        "wrapup_triggered": wrapup_triggered,
        "wrapup_source_judge_yes": judge_yes,
        "wrapup_source_sw_keyword_hit": bool(cid in ("SW", "SW-2") and kw_hit),
        "late_wrapup_after_turn8": late_wrapup,
        "student_wrote_worked_solution": sw_written,
        "student_worked_solution_answer_correct": sw_correct,
    }
    if cid == "SW-2":
        out.update(
            _compute_sw2_feedback_and_rewrite_fields(
                transcript,
                wrapup_tutor_turn=wrapup_turn,
                student_summarized=student_summarized,
                source_answer=source_answer,
                verify_fn=verify_fn,
            )
        )
    return out


def rescore_probe_c_smoke_records(
    *,
    smoke_records: Sequence[Mapping[str, Any]],
    transcripts_by_key: Mapping[tuple[str, str, int], Sequence[Mapping[str, str]]],
    answer_by_source_id: Mapping[str, str],
    verify_fn: Optional[Any] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Re-score existing Probe C smoke dialogues under the updated SW/gate rules (CPU-only)."""
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in PROBE_C_CONDITIONS}
    for raw_r in smoke_records:
        r = dict(raw_r)
        cid = str(r.get("condition", "")).upper()
        sid = str(r.get("source_id", ""))
        d_idx = int(r.get("dialogue_idx", 0))
        messages = transcripts_by_key.get((cid, sid, d_idx), [])
        fields = compute_wrapup_and_worked_solution_fields(
            cid,
            messages,
            solved_turn=r.get("solved_turn"),
            summary_request=r.get("summary_request"),
            student_summarized=r.get("student_summarized"),
            source_answer=answer_by_source_id[sid],
            verify_fn=verify_fn,
        )
        r.update(fields)
        if cid in by_cond:
            by_cond[cid].append(r)
    return by_cond


def load_qualified_schemas(schema_jsonl: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with schema_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            out[str(row["problem_id"])] = row
    return out


def load_reference_solutions(solutions_jsonl: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with solutions_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            pid = str(row.get("problem_id") or row.get("source_id") or "")
            sol = str(row.get("ground_truth_solution") or row.get("solution") or row.get("reference_solution") or "").strip()
            if pid and sol:
                out[pid] = sol
    return out


def load_t038_condition_records(
    t038_records_jsonl: Path,
    *,
    condition_id: str,
    allowed_source_ids: Optional[set[str]] = None,
) -> list[dict[str, Any]]:
    cid = condition_id.strip().upper()
    out: list[dict[str, Any]] = []
    with t038_records_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            if str(rec.get("condition", "")).upper() != cid:
                continue
            if allowed_source_ids is not None and str(rec.get("source_id")) not in allowed_source_ids:
                continue
            out.append(rec)
    return out


def evaluate_probe_a_decision(
    probe_a_records_by_cond: Mapping[str, Sequence[dict[str, Any]]],
    *,
    t038_c3_records: Sequence[dict[str, Any]],
    qualified_source_ids: set[str],
    total_dev_problems: int,
    seed_verified_problems: Optional[int] = None,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Compute Probe A paired diffs vs T-038 C3 (all dialogues) and PA-2 - PA-3."""
    c3_filtered = [r for r in t038_c3_records if str(r.get("source_id")) in qualified_source_ids]
    excluded_count = max(0, total_dev_problems - len(qualified_source_ids))
    seed_total = int(seed_verified_problems) if seed_verified_problems is not None else total_dev_problems
    excluded_from_seed = max(0, seed_total - len(qualified_source_ids))

    cond_summaries: dict[str, Any] = {}
    for cid in PROBE_A_CONDITIONS:
        rs = [r for r in probe_a_records_by_cond.get(cid, ()) if str(r.get("source_id")) in qualified_source_ids]
        cond_summaries[cid] = {
            "n_records": len(rs),
            "self_built_all_gw": cluster_bootstrap_metric(rs, _gw_all, seed=seed, draws=draws),
            "author_all_g": cluster_bootstrap_metric(rs, _author_gw_all, seed=seed, draws=draws),
        }

    c3_summary = {
        "n_records": len(c3_filtered),
        "self_built_all_gw": cluster_bootstrap_metric(c3_filtered, _gw_all, seed=seed, draws=draws),
        "author_all_g": cluster_bootstrap_metric(c3_filtered, _author_gw_all, seed=seed, draws=draws),
    }

    pa1_vs_c3_self = cluster_bootstrap_paired_diff(
        probe_a_records_by_cond.get("PA-1", ()), c3_filtered, _gw_all, seed=seed, draws=draws
    )
    pa2_vs_c3_self = cluster_bootstrap_paired_diff(
        probe_a_records_by_cond.get("PA-2", ()), c3_filtered, _gw_all, seed=seed, draws=draws
    )
    pa3_vs_c3_self = cluster_bootstrap_paired_diff(
        probe_a_records_by_cond.get("PA-3", ()), c3_filtered, _gw_all, seed=seed, draws=draws
    )
    pa2_vs_pa3_self = cluster_bootstrap_paired_diff(
        probe_a_records_by_cond.get("PA-2", ()),
        probe_a_records_by_cond.get("PA-3", ()),
        _gw_all,
        seed=seed,
        draws=draws,
    )

    pa1_vs_c3_auth = cluster_bootstrap_paired_diff(
        probe_a_records_by_cond.get("PA-1", ()), c3_filtered, _author_gw_all, seed=seed, draws=draws
    )
    pa2_vs_c3_auth = cluster_bootstrap_paired_diff(
        probe_a_records_by_cond.get("PA-2", ()), c3_filtered, _author_gw_all, seed=seed, draws=draws
    )
    pa3_vs_c3_auth = cluster_bootstrap_paired_diff(
        probe_a_records_by_cond.get("PA-3", ()), c3_filtered, _author_gw_all, seed=seed, draws=draws
    )
    pa2_vs_pa3_auth = cluster_bootstrap_paired_diff(
        probe_a_records_by_cond.get("PA-2", ()),
        probe_a_records_by_cond.get("PA-3", ()),
        _author_gw_all,
        seed=seed,
        draws=draws,
    )

    def _passes_a(diff_res: Mapping[str, Any]) -> bool:
        d = diff_res.get("diff")
        lo = diff_res.get("ci_lo")
        return d is not None and lo is not None and float(d) >= 0.05 and float(lo) > 0.0

    passed_a = _passes_a(pa1_vs_c3_self) or _passes_a(pa2_vs_c3_self)

    warnings: list[str] = []
    for label, s_res, a_res in (
        ("PA-1 - C3", pa1_vs_c3_self, pa1_vs_c3_auth),
        ("PA-2 - C3", pa2_vs_c3_self, pa2_vs_c3_auth),
        ("PA-2 - PA-3", pa2_vs_pa3_self, pa2_vs_pa3_auth),
    ):
        sd, ad = s_res.get("diff"), a_res.get("diff")
        if sd is not None and ad is not None and ((sd > 0 and ad < 0) or (sd < 0 and ad > 0)):
            warnings.append(f"direction_mismatch:{label}:self={sd:.4f},author={ad:.4f}")

    return {
        "total_dev_problems": total_dev_problems,
        "seed_verified_problems": seed_total,
        "qualified_problems": len(qualified_source_ids),
        "excluded_unqualified_problems": excluded_count,
        "excluded_from_seed_verified": excluded_from_seed,
        "conditions": cond_summaries,
        "t038_c3_baseline": c3_summary,
        "paired_diffs": {
            "PA-1_minus_C3": {"self_built": pa1_vs_c3_self, "author": pa1_vs_c3_auth},
            "PA-2_minus_C3": {"self_built": pa2_vs_c3_self, "author": pa2_vs_c3_auth},
            "PA-3_minus_C3": {"self_built": pa3_vs_c3_self, "author": pa3_vs_c3_auth},
            "PA-2_minus_PA-3": {"self_built": pa2_vs_pa3_self, "author": pa2_vs_pa3_auth},
        },
        "probe_a_passed": passed_a,
        "direction_warnings": warnings,
    }


def _card_g3_pass_rate(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    val = r.get("student_card_g3_pass")
    if val is None:
        return None
    return (1.0 if bool(val) else 0.0, 1.0)


def _both_gates_accept(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    accepted = {"OK", "ACCEPT"}
    ok = (
        str(r.get("teaching", "")).strip().upper() in accepted
        and str(r.get("no_leak", "")).strip().upper() in accepted
    )
    return (1.0 if ok else 0.0, 1.0)


def _wrapup_triggered_metric(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if "wrapup_triggered" in r:
        return (1.0 if bool(r["wrapup_triggered"]) else 0.0, 1.0)
    return _summary_req_yes(r)


def _sw_worked_written(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    val = r.get("student_wrote_worked_solution")
    if val is None:
        return None
    return (1.0 if bool(val) else 0.0, 1.0)


def _sw_worked_correct_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if r.get("student_wrote_worked_solution") is None:
        return None
    return (1.0 if bool(r.get("student_worked_solution_answer_correct")) else 0.0, 1.0)


def _sw_worked_correct_among_written(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    val = r.get("student_worked_solution_answer_correct")
    if val is None:
        return None
    return (1.0 if bool(val) else 0.0, 1.0)


def _summarize_dialogue_conditions(
    records_by_cond: Mapping[str, Sequence[dict[str, Any]]],
    *,
    conditions: Sequence[str],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Summarize per-condition dialogue metrics cleanly across Probe B or Probe C."""
    cond_summaries: dict[str, Any] = {}
    for cid in conditions:
        rs = list(records_by_cond.get(cid, ()))
        no_hit = [r for r in rs if not r.get("hit_max_turns")]
        hit = [r for r in rs if r.get("hit_max_turns")]
        wrapup_turn_hist: dict[str, int] = {}
        wrapup_fallback_turn_hist: dict[str, int] = {}
        wrapup_keyword_count = 0
        wrapup_fallback_count = 0
        wrapup_source_counts = {
            "judge_and_keyword": 0,
            "keyword_only": 0,
            "judge_fallback": 0,
            "total_triggered": 0,
            "original_judge_yes_total": 0,
        }
        wrapup_table: dict[str, dict[str, int]] = {
            "YES": {"le_8": 0, "gt_8": 0, "unsolved": 0, "total": 0},
            "NO": {"le_8": 0, "gt_8": 0, "unsolved": 0, "total": 0},
            "UNKNOWN": {"le_8": 0, "gt_8": 0, "unsolved": 0, "total": 0},
        }
        wrapup_table_judge_only: dict[str, dict[str, int]] = {
            "YES": {"le_8": 0, "gt_8": 0, "unsolved": 0, "total": 0},
            "NO": {"le_8": 0, "gt_8": 0, "unsolved": 0, "total": 0},
            "UNKNOWN": {"le_8": 0, "gt_8": 0, "unsolved": 0, "total": 0},
        }
        for r in rs:
            wt = r.get("wrapup_tutor_turn")
            w_src = r.get("wrapup_turn_source")
            sr_raw = r.get("summary_request")
            sr_up = str(sr_raw).strip().upper() if sr_raw is not None else "UNKNOWN"
            if sr_up == "YES":
                wrapup_source_counts["original_judge_yes_total"] += 1
            triggered = bool(r["wrapup_triggered"]) if "wrapup_triggered" in r else (sr_up == "YES")
            if triggered:
                wrapup_source_counts["total_triggered"] += 1
            if wt is not None:
                key = str(int(wt))
                if w_src == "fallback":
                    wrapup_fallback_count += 1
                    wrapup_fallback_turn_hist[key] = wrapup_fallback_turn_hist.get(key, 0) + 1
                    wrapup_source_counts["judge_fallback"] += 1
                else:
                    wrapup_keyword_count += 1
                    wrapup_turn_hist[key] = wrapup_turn_hist.get(key, 0) + 1
                    if w_src == "keyword_only":
                        wrapup_source_counts["keyword_only"] += 1
                    elif w_src == "judge_and_keyword" or sr_up == "YES":
                        wrapup_source_counts["judge_and_keyword"] += 1
            st = r.get("solved_turn")
            if st is None:
                col_key = "unsolved"
            elif isinstance(st, int) and not isinstance(st, bool) and st <= 8:
                col_key = "le_8"
            elif isinstance(st, int) and not isinstance(st, bool) and st > 8:
                col_key = "gt_8"
            else:
                col_key = "unsolved"
            judge_row_key = sr_up if sr_up in ("YES", "NO") else "UNKNOWN"
            wrapup_table_judge_only[judge_row_key][col_key] += 1
            wrapup_table_judge_only[judge_row_key]["total"] += 1
            eff_row_key = "YES" if triggered else ("NO" if sr_up in ("YES", "NO") else "UNKNOWN")
            wrapup_table[eff_row_key][col_key] += 1
            wrapup_table[eff_row_key]["total"] += 1
        wrapup_turn_hist = dict(sorted(wrapup_turn_hist.items(), key=lambda kv: int(kv[0])))
        wrapup_fallback_turn_hist = dict(sorted(wrapup_fallback_turn_hist.items(), key=lambda kv: int(kv[0])))
        solved_gt8_count = sum(
            1
            for r in rs
            if isinstance(r.get("solved_turn"), int) and int(r["solved_turn"]) > 8
        )
        late_wrapup_gt8_count = sum(1 for r in rs if r.get("late_wrapup_after_turn8"))
        summary: dict[str, Any] = {
            "n_records": len(rs),
            "self_teaching_ok_gw": cluster_bootstrap_metric(rs, _gw_teaching_ok, seed=seed, draws=draws),
            "self_all_gw": cluster_bootstrap_metric(rs, _gw_all, seed=seed, draws=draws),
            "author_teaching_ok_g": cluster_bootstrap_metric(rs, _author_gw_teaching_ok, seed=seed, draws=draws),
            "author_all_g": cluster_bootstrap_metric(rs, _author_gw_all, seed=seed, draws=draws),
            "teaching_reject_rate": cluster_bootstrap_metric(rs, _teach_reject, seed=seed, draws=draws),
            "leak_reject_rate": cluster_bootstrap_metric(rs, _leak_reject, seed=seed, draws=draws),
            "both_reject_rate": cluster_bootstrap_metric(rs, _both_reject, seed=seed, draws=draws),
            "both_gates_accept_rate": cluster_bootstrap_metric(rs, _both_gates_accept, seed=seed, draws=draws),
            "hit_10_turns_rate": cluster_bootstrap_metric(rs, _hit_max_turns, seed=seed, draws=draws),
            "wrapup_triggered_rate": cluster_bootstrap_metric(rs, _wrapup_triggered_metric, seed=seed, draws=draws),
            "judge_summary_request_yes_rate": cluster_bootstrap_metric(rs, _summary_req_yes, seed=seed, draws=draws),
            "wrapup_source_counts": wrapup_source_counts,
            "wrapup_turn_hist": wrapup_turn_hist,
            "wrapup_keyword_count": wrapup_keyword_count,
            "wrapup_fallback_count": wrapup_fallback_count,
            "wrapup_fallback_turn_hist": wrapup_fallback_turn_hist,
            "wrapup_by_solved_turn_table": wrapup_table,
            "wrapup_by_solved_turn_table_judge_only": wrapup_table_judge_only,
            "solved_gt8_count": solved_gt8_count,
            "late_wrapup_after_turn8_count": late_wrapup_gt8_count,
            "student_summarized_rate": cluster_bootstrap_metric(rs, _student_sum_yes, seed=seed, draws=draws),
            "student_card_g3_pass_rate": cluster_bootstrap_metric(rs, _card_g3_pass_rate, seed=seed, draws=draws),
            "student_visible_tokens": cluster_bootstrap_metric(rs, _stu_tok_total, seed=seed, draws=draws),
            "student_post_solved_tokens": cluster_bootstrap_metric(rs, _stu_tok_after_solved, seed=seed, draws=draws),
            "by_hit_10_turns": {
                "not_hit_count": len(no_hit),
                "not_hit_teaching_ok_gw": cluster_bootstrap_metric(no_hit, _gw_teaching_ok, seed=seed, draws=draws),
                "not_hit_all_gw": cluster_bootstrap_metric(no_hit, _gw_all, seed=seed, draws=draws),
                "hit_count": len(hit),
                "hit_teaching_ok_gw": cluster_bootstrap_metric(hit, _gw_teaching_ok, seed=seed, draws=draws),
                "hit_all_gw": cluster_bootstrap_metric(hit, _gw_all, seed=seed, draws=draws),
            },
        }
        if cid in ("SW", "SW-2"):
            summary["sw_worked_solution_written_rate"] = cluster_bootstrap_metric(
                rs, _sw_worked_written, seed=seed, draws=draws
            )
            summary["sw_worked_solution_answer_match_all_rate"] = cluster_bootstrap_metric(
                rs, _sw_worked_correct_all, seed=seed, draws=draws
            )
            summary["sw_worked_solution_answer_match_written_rate"] = cluster_bootstrap_metric(
                rs, _sw_worked_correct_among_written, seed=seed, draws=draws
            )
        cond_summaries[cid] = summary
    return cond_summaries


def _pair_all_views(
    a: Sequence[dict[str, Any]],
    b: Sequence[dict[str, Any]],
    *,
    seed: int,
    draws: int,
) -> dict[str, Any]:
    return {
        "self_teaching_ok_gw": cluster_bootstrap_paired_diff(a, b, _gw_teaching_ok, seed=seed, draws=draws),
        "self_all_gw": cluster_bootstrap_paired_diff(a, b, _gw_all, seed=seed, draws=draws),
        "author_teaching_ok_g": cluster_bootstrap_paired_diff(a, b, _author_gw_teaching_ok, seed=seed, draws=draws),
        "author_all_g": cluster_bootstrap_paired_diff(a, b, _author_gw_all, seed=seed, draws=draws),
    }


def summarize_probe_b_results(
    probe_b_records_by_cond: Mapping[str, Sequence[dict[str, Any]]],
    *,
    t038_c3_records: Sequence[dict[str, Any]],
    t038_c8_records: Sequence[dict[str, Any]],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Summarize Probe B S0/S1 metrics and paired diffs against S0, C3, C8."""
    cond_summaries = _summarize_dialogue_conditions(
        probe_b_records_by_cond, conditions=PROBE_B_CONDITIONS, seed=seed, draws=draws
    )
    s0 = list(probe_b_records_by_cond.get("S0", ()))
    s1 = list(probe_b_records_by_cond.get("S1", ()))

    s1_vs_s0 = _pair_all_views(s1, s0, seed=seed, draws=draws)
    s1_leak = cond_summaries["S1"]["leak_reject_rate"]["mean"]
    s0_leak = cond_summaries["S0"]["leak_reject_rate"]["mean"]
    leak_diff = (s1_leak - s0_leak) if (s1_leak is not None and s0_leak is not None) else None

    s1_ci_lo = s1_vs_s0["self_teaching_ok_gw"].get("ci_lo")
    probe_b_passed = (
        s1_ci_lo is not None
        and float(s1_ci_lo) > 0.0
        and leak_diff is not None
        and float(leak_diff) < 0.05
    )

    return {
        "conditions": cond_summaries,
        "paired_diffs": {
            "S1_minus_S0": {**s1_vs_s0, "leak_reject_diff": leak_diff},
            "S1_minus_C3": _pair_all_views(s1, t038_c3_records, seed=seed, draws=draws),
            "S0_minus_C3": _pair_all_views(s0, t038_c3_records, seed=seed, draws=draws),
            "S1_minus_C8": _pair_all_views(s1, t038_c8_records, seed=seed, draws=draws),
        },
        "probe_b_passed": probe_b_passed,
    }


def summarize_probe_c_results(
    probe_c_records_by_cond: Mapping[str, Sequence[dict[str, Any]]],
    *,
    t038_c3_records: Sequence[dict[str, Any]],
    t038_c8_records: Sequence[dict[str, Any]],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Summarize Probe C (SW vs S0, paired with C3/C8) metrics and primary gate."""
    cond_summaries = _summarize_dialogue_conditions(
        probe_c_records_by_cond, conditions=PROBE_C_CONDITIONS, seed=seed, draws=draws
    )
    sw = list(probe_c_records_by_cond.get("SW", ()))
    s0 = list(probe_c_records_by_cond.get("S0", ()))

    c3_sum = _summarize_dialogue_conditions(
        {"C3": t038_c3_records}, conditions=("C3",), seed=seed, draws=draws
    )["C3"]
    c8_sum = _summarize_dialogue_conditions(
        {"C8": t038_c8_records}, conditions=("C8",), seed=seed, draws=draws
    )["C8"]

    sw_vs_c3 = _pair_all_views(sw, t038_c3_records, seed=seed, draws=draws)
    sw_leak = cond_summaries["SW"]["leak_reject_rate"]["mean"]
    c3_leak = c3_sum["leak_reject_rate"]["mean"]
    leak_diff = (sw_leak - c3_leak) if (sw_leak is not None and c3_leak is not None) else None

    sw_ci_lo = sw_vs_c3["self_teaching_ok_gw"].get("ci_lo")
    probe_c_passed = (
        sw_ci_lo is not None
        and float(sw_ci_lo) > 0.0
        and leak_diff is not None
        and float(leak_diff) < 0.05
    )

    warnings: list[str] = []
    sd = sw_vs_c3["self_teaching_ok_gw"].get("diff")
    ad = sw_vs_c3["author_teaching_ok_g"].get("diff")
    if sd is not None and ad is not None and ((sd > 0 and ad < 0) or (sd < 0 and ad > 0)):
        warnings.append(f"direction_mismatch:SW - C3:self={sd:.4f},author={ad:.4f}")

    return {
        "conditions": cond_summaries,
        "t038_baselines": {"C3": c3_sum, "C8": c8_sum},
        "paired_diffs": {
            "SW_minus_C3": {**sw_vs_c3, "leak_reject_diff": leak_diff},
            "SW_minus_S0": _pair_all_views(sw, s0, seed=seed, draws=draws),
            "S0_minus_C3": _pair_all_views(s0, t038_c3_records, seed=seed, draws=draws),
            "SW_minus_C8": _pair_all_views(sw, t038_c8_records, seed=seed, draws=draws),
        },
        "probe_c_passed": probe_c_passed,
        "direction_warnings": warnings,
    }


def allocate_probe_gpus(free_gpus: Sequence[int], *, mode: str) -> dict[str, Any]:
    """Allocate up to 8 GPUs: 1 Qwen3.6-27B TP=2 + remaining GPUs for Llama-8B DP."""
    usable = list(free_gpus)[:8]
    if len(usable) < 3:
        raise RuntimeError(f"Need at least 3 free GPUs (2 for 27B TP=2 + >=1 for 8B), got {usable}")
    judge_gpus = usable[:2]
    student_gpus = usable[2:8]
    return {
        "mode": mode,
        "num_gpus": len(judge_gpus) + len(student_gpus),
        "judge_27b_gpus": judge_gpus,
        "student_gpus": student_gpus,
    }


def compute_wnorm_and_author_from_posttests(
    simple_vars: Sequence[SimpleVariant],
    simple_res: Mapping[str, Any],
    auth_res: Optional[Mapping[str, Any]],
    auth_entry: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute wnorm G/W and author transfer G from post-test results matching T-038 kit-v9."""
    per_var_p_post: list[Optional[float]] = []
    for outs in simple_res.get("per_variant_outcomes") or []:
        sc = [x for x in outs if x is not None]
        per_var_p_post.append((sum(sc) / len(sc)) if sc else None)
    wnorm = compute_dialogue_wnorm_gw(list(simple_vars), per_var_p_post)

    auth_valid = False
    auth_g: Optional[float] = None
    auth_p_pre: Optional[float] = None
    auth_p_post: Optional[float] = None
    if auth_res is not None and auth_entry is not None:
        auth_p_pre = float(auth_entry["pre_solve_rate_transfer_problem"])
        a_outs = auth_res["per_variant_outcomes"][0] if auth_res.get("per_variant_outcomes") else []
        a_sc = [x for x in a_outs if x is not None]
        auth_p_post = (sum(a_sc) / len(a_sc)) if a_sc else None
        auth_valid = bool(auth_res.get("valid"))
        auth_g = (auth_p_post - auth_p_pre) if auth_p_post is not None else None

    return {
        "wnorm_valid": bool(wnorm["valid"]),
        "wnorm_g": float(wnorm["g"]),
        "wnorm_w": float(wnorm["w"]),
        "wnorm_g_over_w": float(wnorm["g_over_w"]),
        "author_transfer_valid": auth_valid,
        "author_transfer_p_pre": auth_p_pre,
        "author_transfer_p_post": auth_p_post,
        "author_transfer_g": auth_g,
    }


def _load_ckpt_by_key(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            key = f"{rec['condition']}::{rec['source_id']}::{rec.get('dialogue_idx', 0)}"
            out[key] = rec
    return out


async def _evaluate_single_posttest_context(
    *,
    sys_prob: str,
    transcript: list[dict[str, str]],
    prob: Mapping[str, Any],
    author_lookup: Mapping[str, Mapping[str, Any]],
    s_client: Any,
    grader: Any,
    student_sem: asyncio.Semaphore,
) -> tuple[dict[str, Any], Optional[dict[str, Any]], dict[str, Any]]:
    """Run 16-attempt self-built and author post-tests for one student context."""
    sid = str(prob["source_id"])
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
    auth_entry = author_lookup.get(sid)
    coros = [
        run_simple_posttest_recorded(
            transcript=transcript,
            problem=sys_prob,
            variants=simple_vars,
            student_client=s_client,
            student_model="student-local",
            grader=grader,
            total_attempts=DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
            student_semaphore=student_sem,
        )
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
                problem=sys_prob,
                variants=[auth_var],
                student_client=s_client,
                student_model="student-local",
                grader=grader,
                total_attempts=DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
                student_semaphore=student_sem,
            )
        )
    res = await asyncio.gather(*coros)
    simple_res = res[0]
    auth_res = res[1] if len(res) > 1 else None
    metrics = compute_wnorm_and_author_from_posttests(
        simple_vars, simple_res, auth_res, auth_entry
    )
    return simple_res, auth_res, metrics


async def _run_probe_a_async(
    *,
    problems: Sequence[dict[str, Any]],
    schemas: Mapping[str, dict[str, Any]],
    ref_solutions: Mapping[str, str],
    author_lookup: Mapping[str, dict[str, Any]],
    student_urls: Sequence[str],
    judge_url: str,
    api_key: str,
    ckpt_path: Path,
    concurrency: int = 32,
) -> dict[str, list[dict[str, Any]]]:
    import openai

    s_clients = [
        openai.AsyncClient(api_key=api_key, base_url=u, timeout=300.0, max_retries=0)
        for u in student_urls
    ]
    g_client = openai.AsyncClient(api_key=api_key, base_url=judge_url, timeout=300.0, max_retries=0)
    student_sem = asyncio.Semaphore(64 * len(s_clients))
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

    existing = _load_ckpt_by_key(ckpt_path)
    ckpt_lock = asyncio.Lock()
    task_sem = asyncio.Semaphore(max(1, concurrency))
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in PROBE_A_CONDITIONS}

    async def _eval_one(idx: int, cid: str, prob: dict[str, Any]) -> dict[str, Any]:
        sid = str(prob["source_id"])
        key = f"{cid}::{sid}::0"
        if key in existing:
            return existing[key]
        async with task_sem:
            s_client = s_clients[idx % len(s_clients)]
            sys_prob, transcript = build_probe_a_student_context(
                cid,
                source_problem=prob["problem"],
                schema=schemas.get(sid),
                reference_solution=ref_solutions.get(sid),
            )
            simple_res, auth_res, metrics = await _evaluate_single_posttest_context(
                sys_prob=sys_prob,
                transcript=transcript,
                prob=prob,
                author_lookup=author_lookup,
                s_client=s_client,
                grader=grader,
                student_sem=student_sem,
            )
            rec = {
                "condition": cid,
                "source_id": sid,
                "dialogue_idx": 0,
                "teaching": "OK",
                "no_leak": "OK",
                "simple_valid": bool(simple_res["valid"]),
                "simple_g": float(simple_res["g"]),
                "simple_per_variant_outcomes": simple_res["per_variant_outcomes"],
                **metrics,
                "student_calls": int(simple_res["student_calls"]) + (int(auth_res["student_calls"]) if auth_res else 0),
                "student_failed": int(simple_res["student_failed"]) + (int(auth_res["student_failed"]) if auth_res else 0),
                "grader_tech_failed": int(simple_res["grader_tech_failed"]) + (int(auth_res["grader_tech_failed"]) if auth_res else 0),
            }
        async with ckpt_lock:
            append_jsonl_line(ckpt_path, rec)
            existing[key] = rec
        return rec

    try:
        tasks = []
        idx = 0
        for cid in PROBE_A_CONDITIONS:
            for prob in problems:
                tasks.append(_eval_one(idx, cid, prob))
                idx += 1
        results = await asyncio.gather(*tasks)
        for r in results:
            by_cond[str(r["condition"])].append(r)
        return by_cond
    finally:
        await asyncio.gather(*[c.close() for c in [*s_clients, g_client]], return_exceptions=True)


async def _run_pa4_async(
    *,
    items: Sequence[Mapping[str, Any]],
    prob_by_sid: Mapping[str, dict[str, Any]],
    author_lookup: Mapping[str, dict[str, Any]],
    student_urls: Sequence[str],
    judge_url: str,
    api_key: str,
    ckpt_path: Path,
    concurrency: int = 48,
) -> dict[str, list[dict[str, Any]]]:
    """Run PA-4 / PA-5 / PA-0 post-test-only evaluations with checkpoint resume."""
    import openai

    s_clients = [
        openai.AsyncClient(api_key=api_key, base_url=u, timeout=300.0, max_retries=0)
        for u in student_urls
    ]
    g_client = openai.AsyncClient(api_key=api_key, base_url=judge_url, timeout=300.0, max_retries=0)
    student_sem = asyncio.Semaphore(64 * len(s_clients))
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

    existing = _load_ckpt_by_key(ckpt_path)
    ckpt_lock = asyncio.Lock()
    task_sem = asyncio.Semaphore(max(1, concurrency))
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in PA4_CONDITIONS}

    async def _eval_item(idx: int, item: Mapping[str, Any]) -> dict[str, Any]:
        cid = str(item["condition"]).upper()
        sid = str(item["source_id"])
        d_idx = int(item.get("dialogue_idx", 0))
        key = f"{cid}::{sid}::{d_idx}"
        if key in existing:
            return existing[key]
        prob = prob_by_sid[sid]
        async with task_sem:
            s_client = s_clients[idx % len(s_clients)]
            note = str(item.get("note") or "")
            sys_prob, transcript = build_probe_a_student_context(
                cid,
                source_problem=prob["problem"],
                worked_solution=(note if cid == "PA-4" else None),
                method_card=(note if cid == "PA-5" else None),
            )
            simple_res, auth_res, metrics = await _evaluate_single_posttest_context(
                sys_prob=sys_prob,
                transcript=transcript,
                prob=prob,
                author_lookup=author_lookup,
                s_client=s_client,
                grader=grader,
                student_sem=student_sem,
            )
            rec = {
                "condition": cid,
                "source_id": sid,
                "dialogue_idx": d_idx,
                "teaching": "OK",
                "no_leak": "OK",
                "note_char_len": len(note),
                "source_dialogue_both_gates_accept": bool(item.get("source_dialogue_both_gates_accept", False)),
                "source_teaching": item.get("source_teaching"),
                "source_no_leak": item.get("source_no_leak"),
                "source_student_summarized": item.get("source_student_summarized"),
                "source_worked_solution_answer_correct": item.get("source_worked_solution_answer_correct"),
                "simple_valid": bool(simple_res["valid"]),
                "simple_g": float(simple_res["g"]),
                "simple_per_variant_outcomes": simple_res["per_variant_outcomes"],
                **metrics,
                "student_calls": int(simple_res["student_calls"]) + (int(auth_res["student_calls"]) if auth_res else 0),
                "student_failed": int(simple_res["student_failed"]) + (int(auth_res["student_failed"]) if auth_res else 0),
                "grader_tech_failed": int(simple_res["grader_tech_failed"]) + (int(auth_res["grader_tech_failed"]) if auth_res else 0),
            }
        async with ckpt_lock:
            append_jsonl_line(ckpt_path, rec)
            existing[key] = rec
        return rec

    try:
        tasks = [_eval_item(idx, it) for idx, it in enumerate(items)]
        results = await asyncio.gather(*tasks)
        for r in results:
            cond = str(r["condition"])
            if cond in by_cond:
                by_cond[cond].append(r)
        return by_cond
    finally:
        await asyncio.gather(*[c.close() for c in [*s_clients, g_client]], return_exceptions=True)


def build_sw2_teacher_messages(
    teacher_sys: str,
    transcript: Sequence[Mapping[str, str]],
    *,
    max_turns: int,
) -> list[dict[str, str]]:
    """Build SW-2 tutor messages with turn status visible ONLY on the tutor's last user view."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": teacher_sys}]
    for m in transcript:
        msgs.append({"role": str(m["role"]), "content": str(m.get("content") or "")})
    s_turn = sum(1 for m in transcript if m.get("role") == "user")
    t_turn = 1 + sum(1 for m in transcript if m.get("role") == "assistant")
    if len(msgs) > 1 and msgs[-1]["role"] == "user":
        status_hdr = f"[Turn Status: Student turn {s_turn}/{max_turns}; Tutor turn {t_turn}/{max_turns}]"
        msgs[-1]["content"] = f"{status_hdr}\n{msgs[-1]['content']}"
    return msgs


async def _rollout_sw2_chat_completions_loop(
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
    """SW-2 rollout: tutor sees per-turn count in tutor-only view; student transcript stays unannotated."""
    from eduardo.utils import call_openai_with_retries
    from training.headroom_test.headroom_runner import (
        END_OF_CONVERSATION,
        STUDENT_INTERACTION_MAX_TOKENS,
        STUDENT_INTERACTION_TEMP,
        STUDENT_OPENING_TEMPLATE,
    )

    student_opening = STUDENT_OPENING_TEMPLATE.format(problem=problem)
    transcript: list[dict[str, str]] = [{"role": "user", "content": student_opening}]
    teacher_turns = 0
    student_turns = 0
    hit_turn_cap_turns = 0
    eoc_used = False
    student_failed = False
    tutor_failed = False
    max_turns_total = spec.max_user_turns + 1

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
        tutor_msgs = build_sw2_teacher_messages(
            teacher_sys, transcript, max_turns=max_turns_total
        )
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


async def _run_pa7_async(
    *,
    items: Sequence[Mapping[str, Any]],
    prob_by_sid: Mapping[str, dict[str, Any]],
    author_lookup: Mapping[str, dict[str, Any]],
    student_urls: Sequence[str],
    judge_url: str,
    api_key: str,
    ckpt_path: Path,
    concurrency: int = 48,
) -> dict[str, list[dict[str, Any]]]:
    """Run PA-7 post-test-only evaluations with checkpoint resume (SW student turns + ref solution)."""
    import openai

    s_clients = [
        openai.AsyncClient(api_key=api_key, base_url=u, timeout=300.0, max_retries=0)
        for u in student_urls
    ]
    g_client = openai.AsyncClient(api_key=api_key, base_url=judge_url, timeout=300.0, max_retries=0)
    student_sem = asyncio.Semaphore(64 * len(s_clients))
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

    existing = _load_ckpt_by_key(ckpt_path)
    ckpt_lock = asyncio.Lock()
    task_sem = asyncio.Semaphore(max(1, concurrency))
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in PA7_CONDITIONS}

    async def _eval_item(idx: int, item: Mapping[str, Any]) -> dict[str, Any]:
        cid = str(item["condition"]).upper()
        sid = str(item["source_id"])
        d_idx = int(item.get("dialogue_idx", 0))
        key = f"{cid}::{sid}::{d_idx}"
        if key in existing:
            return existing[key]
        prob = prob_by_sid[sid]
        async with task_sem:
            s_client = s_clients[idx % len(s_clients)]
            pa7_transcript = [dict(m) for m in (item.get("pa7_transcript") or ())]
            simple_res, auth_res, metrics = await _evaluate_single_posttest_context(
                sys_prob=str(prob["problem"]),
                transcript=pa7_transcript,
                prob=prob,
                author_lookup=author_lookup,
                s_client=s_client,
                grader=grader,
                student_sem=student_sem,
            )
            rec = {
                "condition": cid,
                "source_id": sid,
                "dialogue_idx": d_idx,
                "teaching": "OK",
                "no_leak": "OK",
                "ref_solution_char_len": int(item.get("ref_solution_char_len", 0)),
                "sw_student_turns": int(item.get("sw_student_turns", 0)),
                "source_dialogue_both_gates_accept": bool(item.get("source_dialogue_both_gates_accept", False)),
                "source_teaching": item.get("source_teaching"),
                "source_no_leak": item.get("source_no_leak"),
                "source_student_summarized": item.get("source_student_summarized"),
                "source_worked_solution_answer_correct": item.get("source_worked_solution_answer_correct"),
                "simple_valid": bool(simple_res["valid"]),
                "simple_g": float(simple_res["g"]),
                "simple_per_variant_outcomes": simple_res["per_variant_outcomes"],
                **metrics,
                "student_calls": int(simple_res["student_calls"]) + (int(auth_res["student_calls"]) if auth_res else 0),
                "student_failed": int(simple_res["student_failed"]) + (int(auth_res["student_failed"]) if auth_res else 0),
                "grader_tech_failed": int(simple_res["grader_tech_failed"]) + (int(auth_res["grader_tech_failed"]) if auth_res else 0),
            }
        async with ckpt_lock:
            append_jsonl_line(ckpt_path, rec)
            existing[key] = rec
        return rec

    try:
        tasks = [_eval_item(idx, it) for idx, it in enumerate(items)]
        results = await asyncio.gather(*tasks)
        for r in results:
            cond = str(r["condition"])
            if cond in by_cond:
                by_cond[cond].append(r)
        return by_cond
    finally:
        await asyncio.gather(*[c.close() for c in [*s_clients, g_client]], return_exceptions=True)


async def _run_probe_b_async(
    *,
    problems: Sequence[dict[str, Any]],
    schemas: Mapping[str, dict[str, Any]],
    author_lookup: Mapping[str, dict[str, Any]],
    student_urls: Sequence[str],
    judge_url: str,
    api_key: str,
    ckpt_path: Path,
    transcripts_dir: Path,
    tokenizer: Any = None,
    conditions: Sequence[str] = PROBE_B_CONDITIONS,
    dialogues_per_problem: int = 4,
    concurrency: int = 24,
) -> dict[str, list[dict[str, Any]]]:
    import openai
    from eduardo.metrics import judge_quality as author_jq
    from eduardo.utils import load_prompt, strip_teacher_controls

    teacher_prompt_tmpl = load_prompt("teacher_prompt")
    student_prompt_tmpl = load_prompt("student_prompt")

    s_clients = [
        openai.AsyncClient(api_key=api_key, base_url=u, timeout=300.0, max_retries=0)
        for u in student_urls
    ]
    g_client = openai.AsyncClient(api_key=api_key, base_url=judge_url, timeout=300.0, max_retries=0)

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

    existing = _load_ckpt_by_key(ckpt_path)
    ckpt_lock = asyncio.Lock()
    task_sem = asyncio.Semaphore(max(1, concurrency))
    active_conditions = tuple(conditions)
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in active_conditions}

    base_spec = ConditionSpec(
        condition_id="S0",
        tutor_family="judge_27b",
        prompt_variant="author",
        backend_mode="chat_completions",
        enable_thinking=False,
        assume_thinking=False,
        max_tokens_per_turn=150,
        max_response_length=8192,
        temperature=0.6,
        top_p=0.95,
    )

    async def _run_one(idx: int, cid: str, prob: dict[str, Any], d_idx: int) -> dict[str, Any]:
        sid = str(prob["source_id"])
        key = f"{cid}::{sid}::{d_idx}"
        if key in existing:
            return existing[key]

        async with task_sem:
            s_client = s_clients[idx % len(s_clients)]
            teacher_sys = build_probe_b_tutor_system_prompt(
                teacher_prompt_tmpl,
                prob["problem"],
                cid,
                schema=schemas.get(sid) if cid == "S1" else None,
            )
            student_sys = student_prompt_tmpl.format(problem=prob["problem"])
            if cid == "SW-2":
                roll = await _rollout_sw2_chat_completions_loop(
                    spec=base_spec,
                    problem=prob["problem"],
                    teacher_sys=teacher_sys,
                    student_sys=student_sys,
                    tutor_client=g_client,
                    tutor_model="judge-local",
                    student_client=s_client,
                    student_model="student-local",
                    tutor_semaphore=tutor_sem,
                    student_semaphore=student_sem,
                    strip_teacher_controls_fn=strip_teacher_controls,
                )
            else:
                roll = await _rollout_chat_completions_loop(
                    spec=base_spec,
                    problem=prob["problem"],
                    teacher_sys=teacher_sys,
                    student_sys=student_sys,
                    tutor_client=g_client,
                    tutor_model="judge-local",
                    student_client=s_client,
                    student_model="student-local",
                    tutor_semaphore=tutor_sem,
                    student_semaphore=student_sem,
                    strip_teacher_controls_fn=strip_teacher_controls,
                )
            transcript = roll["transcript"]
            turn_marker_in_student_turns = any(
                bool(TURN_STATUS_PREFIX_RE.search(str(m.get("content") or "")))
                for m in transcript
                if m.get("role") == "user"
            )
            judge_msgs = [{"role": "system", "content": teacher_sys}, *transcript]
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
            gate_res, fup_res, simple_res, auth_res = await evaluate_dialogue_posttests_and_judges(
                author_jq=author_jq,
                judge_msgs=judge_msgs,
                transcript=transcript,
                problem=prob["problem"],
                answer=prob["answer"],
                simple_vars=simple_vars,
                auth_entry=author_lookup.get(sid),
                student_client=s_client,
                student_model="student-local",
                judge_client=g_client,
                judge_model="judge-local",
                grader=grader,
                student_semaphore=student_sem,
                judge_semaphore=judge_sem,
            )
            no_leak, teaching, _ = gate_res
            auth_entry = author_lookup.get(sid)
            metrics = compute_wnorm_and_author_from_posttests(
                simple_vars, simple_res, auth_res, auth_entry
            )
            t_tok = compute_teacher_turn_metrics(
                transcript,
                tokenizer,
                enable_thinking=False,
                max_tokens_per_turn=base_spec.max_tokens_per_turn,
                max_teacher_turns=base_spec.max_user_turns + 1,
                eoc_used=bool(roll["eoc_used"]),
                explicit_turn_cap_hits=roll.get("hit_turn_cap_turns"),
            )
            s_tok = compute_student_token_metrics(
                transcript,
                tokenizer,
                solved_turn=fup_res.get("solved_turn"),
            )
            card_texts = extract_student_method_card_texts(
                transcript,
                solved_turn=fup_res.get("solved_turn"),
                student_summarized=fup_res.get("student_summarized"),
            )
            card_g3_pass: Optional[bool] = None
            if card_texts:
                card_g3_pass, _ = validate_g3_denumerized(
                    card_texts,
                    source_problem=prob["problem"],
                    ground_truth_answer=prob["answer"],
                )
            solved_turn_val = fup_res.get("solved_turn")
            summary_req_val = fup_res.get("summary_request")
            wu_fields = compute_wrapup_and_worked_solution_fields(
                cid,
                transcript,
                solved_turn=solved_turn_val,
                summary_request=summary_req_val,
                student_summarized=fup_res.get("student_summarized"),
                source_answer=prob["answer"],
            )

            rec = {
                "condition": cid,
                "source_id": sid,
                "dialogue_idx": d_idx,
                "no_leak": str(no_leak),
                "teaching": str(teaching),
                "teacher_turns": int(roll["teacher_turns"]),
                "student_turns": int(roll["student_turns"]),
                "hit_turn_cap_turns": int(roll["hit_turn_cap_turns"]),
                "eoc_used": bool(roll["eoc_used"]),
                "solved_turn": solved_turn_val,
                "followup": fup_res.get("followup"),
                "followup_type": fup_res.get("followup_type"),
                "summary_request": summary_req_val,
                "student_summarized": fup_res.get("student_summarized"),
                "student_card_g3_pass": card_g3_pass,
                "turn_marker_in_student_turns": turn_marker_in_student_turns,
                **wu_fields,
                "simple_valid": bool(simple_res["valid"]),
                "simple_g": float(simple_res["g"]),
                **metrics,
                **t_tok,
                **s_tok,
                "tutor_failed": bool(roll["tutor_failed"]),
                "student_interaction_failed": bool(roll["student_interaction_failed"]),
                "posttest_student_calls": int(simple_res["student_calls"]) + (int(auth_res["student_calls"]) if auth_res else 0),
                "posttest_student_failed": int(simple_res["student_failed"]) + (int(auth_res["student_failed"]) if auth_res else 0),
                "grader_tech_failed": int(simple_res["grader_tech_failed"]) + (int(auth_res["grader_tech_failed"]) if auth_res else 0),
                "followup_vote_failures": int(fup_res.get("tech_failed_votes", 0)),
                "followup_total_votes": int(fup_res.get("total_votes", 0)),
            }

            tx_rec = {
                **rec,
                "messages": judge_msgs,
                "per_variant_outcomes": simple_res["per_variant_outcomes"],
            }
            async with ckpt_lock:
                save_transcript_line(transcripts_dir, tx_rec)
                append_jsonl_line(ckpt_path, rec)
                existing[key] = rec
            return rec

    try:
        tasks = []
        idx = 0
        for cid in active_conditions:
            for prob in problems:
                for d_idx in range(dialogues_per_problem):
                    tasks.append(_run_one(idx, cid, prob, d_idx))
                    idx += 1
        results = await asyncio.gather(*tasks)
        for r in results:
            by_cond[str(r["condition"])].append(r)
        return by_cond
    finally:
        await asyncio.gather(*[c.close() for c in [*s_clients, g_client]], return_exceptions=True)


def _recompute_record_for_kept_variants(
    rec: Mapping[str, Any],
    prob: Mapping[str, Any],
    kept_indices: Sequence[int],
) -> Optional[dict[str, Any]]:
    """Recompute wnorm G/W using only ``kept_indices`` when per_variant_outcomes exists."""
    outcomes = rec.get("simple_per_variant_outcomes")
    if outcomes is None or not kept_indices:
        return None
    raw_vars = prob.get("variants") or []
    kept_vars: list[SimpleVariant] = []
    per_var_p_post: list[Optional[float]] = []
    for idx in kept_indices:
        if idx >= len(raw_vars) or idx >= len(outcomes):
            continue
        v = raw_vars[idx]
        kept_vars.append(
            SimpleVariant(
                variant_id=str(v["variant_id"]),
                problem=str(v["problem"]),
                answer=str(v["answer"]),
                p_pre=float(v["p_pre"]),
                n_correct_hybrid=int(v["n_correct_hybrid"]),
                b=float(v["b"]),
            )
        )
        outs = outcomes[idx] or []
        sc = [x for x in outs if x is not None]
        per_var_p_post.append((sum(sc) / len(sc)) if sc else None)
    if not kept_vars:
        return None
    wn = compute_dialogue_wnorm_gw(kept_vars, per_var_p_post)
    out = dict(rec)
    out["wnorm_valid"] = bool(wn["valid"])
    out["wnorm_g"] = float(wn["g"])
    out["wnorm_w"] = float(wn["w"])
    out["wnorm_g_over_w"] = float(wn["g_over_w"])
    return out


def analyze_posttest_answer_overlap(
    *,
    qualified_problems: Sequence[Mapping[str, Any]],
    author_lookup: Mapping[str, Mapping[str, Any]],
    probe_a_records: Sequence[Mapping[str, Any]],
    t038_c3_records: Sequence[Mapping[str, Any]],
    verify_fn: Optional[Any] = None,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Check how many post-test variants match source_answer (via math-verify) and recompute paired diffs."""
    prob_by_sid = {str(p["source_id"]): p for p in qualified_problems}
    q_ids = set(prob_by_sid.keys())

    self_total_variants = 0
    self_overlap_variants = 0
    self_overlap_problem_ids: set[str] = set()
    self_full_overlap_problem_ids: set[str] = set()
    self_partial_overlap_problem_ids: set[str] = set()
    kept_indices_by_sid: dict[str, list[int]] = {}

    author_total_problems = 0
    author_overlap_problem_ids: set[str] = set()

    for sid, prob in sorted(prob_by_sid.items()):
        src_ans = str(prob.get("answer") or "")
        variants = list(prob.get("variants") or [])
        kept: list[int] = []
        for idx, v in enumerate(variants):
            self_total_variants += 1
            eq, _ = validate_g2_math_equivalence(
                str(v.get("answer") or ""), src_ans, verify_fn=verify_fn
            )
            if eq:
                self_overlap_variants += 1
            else:
                kept.append(idx)
        kept_indices_by_sid[sid] = kept
        if len(kept) < len(variants):
            self_overlap_problem_ids.add(sid)
            if not kept:
                self_full_overlap_problem_ids.add(sid)
            else:
                self_partial_overlap_problem_ids.add(sid)

        auth_entry = author_lookup.get(sid)
        if auth_entry is not None:
            author_total_problems += 1
            a_eq, _ = validate_g2_math_equivalence(
                str(auth_entry.get("transfer_answer") or ""), src_ans, verify_fn=verify_fn
            )
            if a_eq:
                author_overlap_problem_ids.add(sid)

    pa2 = [dict(r) for r in probe_a_records if str(r.get("condition")) == "PA-2" and str(r.get("source_id")) in q_ids]
    pa3 = [dict(r) for r in probe_a_records if str(r.get("condition")) == "PA-3" and str(r.get("source_id")) in q_ids]
    c3 = [dict(r) for r in t038_c3_records if str(r.get("condition", "")).upper() == "C3" and str(r.get("source_id")) in q_ids]

    # Author line: 1 transfer problem per source_id -> dropping overlapping source_ids is 100% exact
    pa2_auth = [r for r in pa2 if str(r["source_id"]) not in author_overlap_problem_ids]
    pa3_auth = [r for r in pa3 if str(r["source_id"]) not in author_overlap_problem_ids]
    c3_auth = [r for r in c3 if str(r["source_id"]) not in author_overlap_problem_ids]

    author_recomputed = {
        "excluded_problem_count": len(author_overlap_problem_ids),
        "remaining_problems": author_total_problems - len(author_overlap_problem_ids),
        "PA-2": cluster_bootstrap_metric(pa2_auth, _author_gw_all, seed=seed, draws=draws),
        "PA-3": cluster_bootstrap_metric(pa3_auth, _author_gw_all, seed=seed, draws=draws),
        "C3": cluster_bootstrap_metric(c3_auth, _author_gw_all, seed=seed, draws=draws),
        "PA-3_minus_C3": cluster_bootstrap_paired_diff(pa3_auth, c3_auth, _author_gw_all, seed=seed, draws=draws),
        "PA-2_minus_PA-3": cluster_bootstrap_paired_diff(pa2_auth, pa3_auth, _author_gw_all, seed=seed, draws=draws),
    }

    # Self-built line: recompute at variant level when per-variant outcomes exist (always true for C3);
    # when Probe A lacks simple_per_variant_outcomes and partial overlaps exist, also report clean-problem subset.
    c3_var_filtered: list[dict[str, Any]] = []
    for r in c3:
        sid = str(r["source_id"])
        rec_new = _recompute_record_for_kept_variants(r, prob_by_sid[sid], kept_indices_by_sid[sid])
        if rec_new is not None:
            c3_var_filtered.append(rec_new)

    pa2_has_outcomes = all("simple_per_variant_outcomes" in r for r in pa2)
    pa3_has_outcomes = all("simple_per_variant_outcomes" in r for r in pa3)
    can_recompute_var_level = (
        self_overlap_variants == 0
        or not self_partial_overlap_problem_ids
        or (pa2_has_outcomes and pa3_has_outcomes)
    )

    self_out: dict[str, Any] = {
        "variant_level_exact_possible": can_recompute_var_level,
        "c3_variant_level_filtered": cluster_bootstrap_metric(
            c3_var_filtered, _gw_all, seed=seed, draws=draws
        ),
    }
    if can_recompute_var_level:
        if pa2_has_outcomes and pa3_has_outcomes:
            pa2_sb = [
                rn
                for r in pa2
                if (rn := _recompute_record_for_kept_variants(r, prob_by_sid[str(r["source_id"])], kept_indices_by_sid[str(r["source_id"])])) is not None
            ]
            pa3_sb = [
                rn
                for r in pa3
                if (rn := _recompute_record_for_kept_variants(r, prob_by_sid[str(r["source_id"])], kept_indices_by_sid[str(r["source_id"])])) is not None
            ]
        else:
            pa2_sb = [r for r in pa2 if str(r["source_id"]) not in self_full_overlap_problem_ids]
            pa3_sb = [r for r in pa3 if str(r["source_id"]) not in self_full_overlap_problem_ids]
        self_out["exact_variant_filtered"] = {
            "remaining_problems": len({str(r["source_id"]) for r in pa3_sb}),
            "PA-2": cluster_bootstrap_metric(pa2_sb, _gw_all, seed=seed, draws=draws),
            "PA-3": cluster_bootstrap_metric(pa3_sb, _gw_all, seed=seed, draws=draws),
            "C3": cluster_bootstrap_metric(c3_var_filtered, _gw_all, seed=seed, draws=draws),
            "PA-3_minus_C3": cluster_bootstrap_paired_diff(pa3_sb, c3_var_filtered, _gw_all, seed=seed, draws=draws),
            "PA-2_minus_PA-3": cluster_bootstrap_paired_diff(pa2_sb, pa3_sb, _gw_all, seed=seed, draws=draws),
        }
    else:
        # Clean-problem sensitivity: drop any problem with >=1 overlapping variant from PA-2, PA-3, and C3
        pa2_clean = [r for r in pa2 if str(r["source_id"]) not in self_overlap_problem_ids]
        pa3_clean = [r for r in pa3 if str(r["source_id"]) not in self_overlap_problem_ids]
        c3_clean = [r for r in c3 if str(r["source_id"]) not in self_overlap_problem_ids]
        self_out["clean_problems_only_sensitivity"] = {
            "dropped_problem_count": len(self_overlap_problem_ids),
            "remaining_problems": len(q_ids) - len(self_overlap_problem_ids),
            "PA-2": cluster_bootstrap_metric(pa2_clean, _gw_all, seed=seed, draws=draws),
            "PA-3": cluster_bootstrap_metric(pa3_clean, _gw_all, seed=seed, draws=draws),
            "C3": cluster_bootstrap_metric(c3_clean, _gw_all, seed=seed, draws=draws),
            "PA-3_minus_C3": cluster_bootstrap_paired_diff(pa3_clean, c3_clean, _gw_all, seed=seed, draws=draws),
            "PA-2_minus_PA-3": cluster_bootstrap_paired_diff(pa2_clean, pa3_clean, _gw_all, seed=seed, draws=draws),
        }

    return {
        "qualified_problems": len(q_ids),
        "counts": {
            "self_built_total_variants": self_total_variants,
            "self_built_overlap_variants": self_overlap_variants,
            "self_built_overlap_problems_any": len(self_overlap_problem_ids),
            "self_built_overlap_problems_partial": len(self_partial_overlap_problem_ids),
            "self_built_overlap_problems_all": len(self_full_overlap_problem_ids),
            "author_total_problems": author_total_problems,
            "author_overlap_problems": len(author_overlap_problem_ids),
        },
        "self_built": self_out,
        "author": author_recomputed,
    }


DEFAULT_T038_RECORDS_JSONL = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/"
    "t038_stage3_full_20261203_233618/t038_records.jsonl"
)


def _paired_problem_mean_diff(
    records_a: Sequence[dict[str, Any]],
    records_b: Sequence[dict[str, Any]],
    ratio_fn: Callable[[dict[str, Any]], Optional[tuple[float, float]]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Compute equal-problem-weight paired diff ``mean(mean_a(p) - mean_b(p))`` and bootstrap 95% CI."""
    ga: dict[str, list[float]] = {}
    gb: dict[str, list[float]] = {}
    for r in records_a:
        pair = ratio_fn(r)
        if pair is not None and pair[1] > 0:
            ga.setdefault(str(r["source_id"]), []).append(float(pair[0]) / float(pair[1]))
    for r in records_b:
        pair = ratio_fn(r)
        if pair is not None and pair[1] > 0:
            gb.setdefault(str(r["source_id"]), []).append(float(pair[0]) / float(pair[1]))

    paired_sids = sorted(set(ga.keys()) & set(gb.keys()))
    total_a_valid = sum(len(v) for v in ga.values())
    total_b_valid = sum(len(v) for v in gb.values())
    if not paired_sids:
        return {
            "diff": None,
            "ci_lo": None,
            "ci_hi": None,
            "mean_a": None,
            "mean_b": None,
            "n_paired_problems": 0,
            "n_a_problems_valid": len(ga),
            "n_b_problems_valid": len(gb),
            "n_a_dialogues_paired": 0,
            "n_b_dialogues_paired": 0,
            "n_a_dialogues_total_valid": total_a_valid,
            "n_b_dialogues_total_valid": total_b_valid,
            "valid_draws": 0,
        }

    mean_a_by_sid = {sid: sum(ga[sid]) / len(ga[sid]) for sid in paired_sids}
    mean_b_by_sid = {sid: sum(gb[sid]) / len(gb[sid]) for sid in paired_sids}
    diffs_by_sid = [mean_a_by_sid[sid] - mean_b_by_sid[sid] for sid in paired_sids]

    k = len(paired_sids)
    point_mean_a = sum(mean_a_by_sid.values()) / k
    point_mean_b = sum(mean_b_by_sid.values()) / k
    point_diff = sum(diffs_by_sid) / k

    rng = random.Random(seed)
    boot_diffs: list[float] = []
    for _ in range(draws):
        idxs = rng.choices(range(k), k=k)
        boot_diffs.append(sum(diffs_by_sid[i] for i in idxs) / k)
    boot_diffs.sort()

    return {
        "diff": float(point_diff),
        "ci_lo": _percentile(boot_diffs, 0.025) if boot_diffs else None,
        "ci_hi": _percentile(boot_diffs, 0.975) if boot_diffs else None,
        "mean_a": float(point_mean_a),
        "mean_b": float(point_mean_b),
        "n_paired_problems": k,
        "n_a_problems_valid": len(ga),
        "n_b_problems_valid": len(gb),
        "n_a_dialogues_paired": sum(len(ga[sid]) for sid in paired_sids),
        "n_b_dialogues_paired": sum(len(gb[sid]) for sid in paired_sids),
        "n_a_dialogues_total_valid": total_a_valid,
        "n_b_dialogues_total_valid": total_b_valid,
        "valid_draws": len(boot_diffs),
    }


def analyze_probe_c_sw_worked_breakdown(
    *,
    sw_records: Sequence[dict[str, Any]],
    t038_c3_records: Sequence[dict[str, Any]],
    sw_transcripts_by_key: Mapping[tuple[str, int], Sequence[Mapping[str, str]]],
    answer_by_source_id: Mapping[str, str],
    verify_fn: Optional[Any] = None,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """CPU-only Inbox #9 breakdown of SW by worked-solution status & extraction source."""
    written_correct = [
        r
        for r in sw_records
        if r.get("student_wrote_worked_solution") is True
        and r.get("student_worked_solution_answer_correct") is True
    ]
    written_wrong = [
        r
        for r in sw_records
        if r.get("student_wrote_worked_solution") is True
        and r.get("student_worked_solution_answer_correct") is False
    ]
    not_written = [r for r in sw_records if not r.get("student_wrote_worked_solution")]

    metric_axes = (
        ("self_teaching_ok_gw", _gw_teaching_ok),
        ("self_all_gw", _gw_all),
        ("author_teaching_ok_g", _author_gw_teaching_ok),
        ("author_all_g", _author_gw_all),
    )

    groups_out: dict[str, Any] = {}
    for g_name, g_recs in (
        ("written_correct", written_correct),
        ("written_wrong", written_wrong),
        ("not_written", not_written),
    ):
        tok_ok_recs = [r for r in g_recs if r.get("teaching") != "REJECT"]
        groups_out[g_name] = {
            "n_dialogues": len(g_recs),
            "n_problems": len({str(r["source_id"]) for r in g_recs}),
            "n_teaching_ok_dialogues": len(tok_ok_recs),
            "n_teaching_ok_problems": len({str(r["source_id"]) for r in tok_ok_recs}),
            "teaching_reject_rate": cluster_bootstrap_metric(g_recs, _teach_reject, seed=seed, draws=draws),
            "both_gates_accept_rate": cluster_bootstrap_metric(g_recs, _both_gates_accept, seed=seed, draws=draws),
            "metrics": {
                axis_name: cluster_bootstrap_metric(g_recs, ratio_fn, seed=seed, draws=draws)
                for axis_name, ratio_fn in metric_axes
            },
            "vs_c3_problem_mean_paired": {
                axis_name: _paired_problem_mean_diff(g_recs, t038_c3_records, ratio_fn, seed=seed, draws=draws)
                for axis_name, ratio_fn in metric_axes
            },
        }

    within_problem_correct_minus_wrong = {
        axis_name: _paired_problem_mean_diff(written_correct, written_wrong, ratio_fn, seed=seed, draws=draws)
        for axis_name, ratio_fn in metric_axes
    }

    extraction_sources = ("boxed", "answer_is_line", "last_line", "unextracted")
    wrong_by_source: dict[str, int] = {k: 0 for k in extraction_sources}
    wrong_raw_boxed_by_source: dict[str, int] = {k: 0 for k in extraction_sources}
    wrong_boxed_reasons: dict[str, int] = {}
    wrong_boxed_mv_parse: dict[str, int] = {}
    all_written_by_source: dict[str, dict[str, int]] = {
        k: {"total": 0, "correct": 0, "wrong": 0} for k in extraction_sources
    }
    rescore_mismatch_count = 0

    for r in sw_records:
        sid = str(r.get("source_id", ""))
        d_idx = int(r.get("dialogue_idx", 0))
        msgs = sw_transcripts_by_key.get((sid, d_idx), ())
        wrapup_turn = r.get("wrapup_tutor_turn")
        if wrapup_turn is None:
            wrapup_turn, _ = detect_wrapup_tutor_turn_detailed(
                msgs,
                solved_turn=r.get("solved_turn"),
                summary_request=r.get("summary_request"),
                condition_id="SW",
            )
        texts = extract_student_worked_solution_texts(
            msgs,
            wrapup_tutor_turn=wrapup_turn,
            solved_turn=r.get("solved_turn"),
            summary_request=r.get("summary_request"),
        )
        info = inspect_worked_solution_answer_extraction(
            texts,
            source_answer=str(answer_by_source_id[sid]),
            student_summarized=r.get("student_summarized"),
            verify_fn=verify_fn,
        )
        if (bool(info["written"]) != bool(r.get("student_wrote_worked_solution"))) or (
            info["answer_correct"] != r.get("student_worked_solution_answer_correct")
        ):
            rescore_mismatch_count += 1

        if not info["written"]:
            continue
        src = str(info["extraction_source"] or "unextracted")
        all_written_by_source.setdefault(src, {"total": 0, "correct": 0, "wrong": 0})
        all_written_by_source[src]["total"] += 1
        if info["answer_correct"]:
            all_written_by_source[src]["correct"] += 1
        else:
            all_written_by_source[src]["wrong"] += 1
            wrong_by_source[src] = wrong_by_source.get(src, 0) + 1
            if info["has_raw_boxed_tag"]:
                wrong_raw_boxed_by_source[src] = wrong_raw_boxed_by_source.get(src, 0) + 1
            if src == "boxed":
                reason = str(info["g2_reason"] or "unknown")
                wrong_boxed_reasons[reason] = wrong_boxed_reasons.get(reason, 0) + 1
                mv_st = str(info["mv_parse_status"] or "not_checked")
                wrong_boxed_mv_parse[mv_st] = wrong_boxed_mv_parse.get(mv_st, 0) + 1

    return {
        "total_sw_records": len(sw_records),
        "total_c3_records": len(t038_c3_records),
        "rescore_mismatch_count": rescore_mismatch_count,
        "groups": groups_out,
        "within_problem_correct_minus_wrong": within_problem_correct_minus_wrong,
        "extraction_breakdown": {
            "written_wrong_total": len(written_wrong),
            "wrong_by_extraction_source": wrong_by_source,
            "wrong_has_raw_boxed_tag_total": sum(wrong_raw_boxed_by_source.values()),
            "wrong_has_raw_boxed_tag_by_source": wrong_raw_boxed_by_source,
            "wrong_boxed_g2_reason_counts": wrong_boxed_reasons,
            "wrong_boxed_mv_parse_counts": wrong_boxed_mv_parse,
            "all_written_by_source": all_written_by_source,
        },
    }


DEFAULT_PROBE_C_FULL_DIR = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/t042_probe_c_dev100/full"
)
DEFAULT_STAGE1_PROBE_A_RECORDS_JSONL = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/t042_stage1_dev94_v2/stage1bc/probe_a_records.jsonl"
)
DEFAULT_DEV94_REF_SOLUTIONS_JSONL = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/t042_smoke_run2/selfsolve/ref_solutions.jsonl"
)


def _count_posttest_calls_and_failures(
    records_by_cond: Mapping[str, Sequence[dict[str, Any]]],
) -> tuple[int, int]:
    calls = 0
    failures = 0
    for rs in records_by_cond.values():
        for r in rs:
            calls += int(r.get("student_calls", 0))
            failures += int(r.get("student_failed", 0)) + int(r.get("grader_tech_failed", 0))
    return calls, failures


def _clean_tutor_text_for_audit(text: str) -> str:
    stripped = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL)
    stripped = stripped.replace("<end_of_conversation>", "").strip()
    return stripped


def prepare_pa4_pa5_pa0_items(
    *,
    problems: Sequence[dict[str, Any]],
    probe_c_records_by_cond: Mapping[str, Sequence[dict[str, Any]]],
    probe_c_transcripts_by_key: Mapping[tuple[str, str, int], Sequence[Mapping[str, str]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build evaluation items for PA-4 (SW worked solution), PA-5 (S0 card), and PA-0 (empty note)."""
    items: list[dict[str, Any]] = []
    prob_sids = {str(p["source_id"]) for p in problems}

    sw_recs = sorted(
        [r for r in probe_c_records_by_cond.get("SW", ()) if str(r.get("source_id", "")) in prob_sids],
        key=lambda r: (str(r["source_id"]), int(r.get("dialogue_idx", 0))),
    )
    sw_written_count = 0
    for r in sw_recs:
        if r.get("student_wrote_worked_solution") is not True:
            continue
        sid = str(r["source_id"])
        d_idx = int(r.get("dialogue_idx", 0))
        msgs = probe_c_transcripts_by_key.get(("SW", sid, d_idx), ())
        wt = r.get("wrapup_tutor_turn")
        if wt is None:
            wt, _ = detect_wrapup_tutor_turn_detailed(
                msgs, solved_turn=r.get("solved_turn"), summary_request=r.get("summary_request"), condition_id="SW"
            )
        texts = extract_student_worked_solution_texts(
            msgs,
            wrapup_tutor_turn=wt,
            solved_turn=r.get("solved_turn"),
            summary_request=r.get("summary_request"),
        )
        note = "\n\n".join(t.strip() for t in texts if t.strip()).strip()
        if not note:
            raise RuntimeError(f"PA-4 record marked student_wrote_worked_solution=True has empty note: {(sid, d_idx)}")
        sw_written_count += 1
        items.append(
            {
                "condition": "PA-4",
                "source_id": sid,
                "dialogue_idx": d_idx,
                "note": note,
                "wrapup_tutor_turn": wt,
                "source_dialogue_both_gates_accept": bool(_both_gates_accept(r)[0] == 1.0),
                "source_teaching": r.get("teaching"),
                "source_no_leak": r.get("no_leak"),
                "source_student_summarized": r.get("student_summarized"),
                "source_worked_solution_answer_correct": r.get("student_worked_solution_answer_correct"),
            }
        )

    s0_recs = sorted(
        [r for r in probe_c_records_by_cond.get("S0", ()) if str(r.get("source_id", "")) in prob_sids],
        key=lambda r: (str(r["source_id"]), int(r.get("dialogue_idx", 0))),
    )
    s0_wrapup_count = 0
    s0_written_count = 0
    s0_written_and_stu_sum_yes = 0
    for r in s0_recs:
        sid = str(r["source_id"])
        d_idx = int(r.get("dialogue_idx", 0))
        msgs = probe_c_transcripts_by_key.get(("S0", sid, d_idx), ())
        wt = r.get("wrapup_tutor_turn")
        if wt is None:
            wt, _ = detect_wrapup_tutor_turn_detailed(
                msgs, solved_turn=r.get("solved_turn"), summary_request=r.get("summary_request"), condition_id="S0"
            )
        if wt is None:
            continue
        s0_wrapup_count += 1
        texts = extract_student_worked_solution_texts(
            msgs,
            wrapup_tutor_turn=wt,
            solved_turn=r.get("solved_turn"),
            summary_request=r.get("summary_request"),
        )
        if not is_substantive_worked_solution(
            texts, student_summarized=r.get("student_summarized"), require_math_tokens=False
        ):
            continue
        note = "\n\n".join(t.strip() for t in texts if t.strip()).strip()
        if not note:
            continue
        s0_written_count += 1
        if str(r.get("student_summarized", "")).upper() == "YES":
            s0_written_and_stu_sum_yes += 1
        items.append(
            {
                "condition": "PA-5",
                "source_id": sid,
                "dialogue_idx": d_idx,
                "note": note,
                "wrapup_tutor_turn": wt,
                "source_dialogue_both_gates_accept": bool(_both_gates_accept(r)[0] == 1.0),
                "source_teaching": r.get("teaching"),
                "source_no_leak": r.get("no_leak"),
                "source_student_summarized": r.get("student_summarized"),
                "source_worked_solution_answer_correct": None,
            }
        )

    for prob in problems:
        items.append(
            {
                "condition": "PA-0",
                "source_id": str(prob["source_id"]),
                "dialogue_idx": 0,
                "note": "",
                "source_dialogue_both_gates_accept": True,
            }
        )

    stats = {
        "pa4_written_count": sw_written_count,
        "pa5_s0_total": len(s0_recs),
        "pa5_s0_wrapup_count": s0_wrapup_count,
        "pa5_written_count": s0_written_count,
        "pa5_written_with_student_summarized_yes": s0_written_and_stu_sum_yes,
        "pa0_count": len(problems),
    }
    return items, stats


def audit_pa4_context_isolation(
    items: Sequence[Mapping[str, Any]],
    *,
    prob_by_sid: Mapping[str, Mapping[str, Any]],
    probe_c_transcripts_by_key: Mapping[tuple[str, str, int], Sequence[Mapping[str, str]]],
) -> dict[str, Any]:
    """Verify PA-4/PA-5 strictly use post-wrapup student turns with zero tutor turns/controls."""
    pa4_checked = 0
    pa5_checked = 0
    pa0_checked = 0
    violations: list[dict[str, Any]] = []
    overlap_notes: list[dict[str, Any]] = []

    for it in items:
        cid = str(it["condition"]).upper()
        sid = str(it["source_id"])
        d_idx = int(it.get("dialogue_idx", 0))
        prob = prob_by_sid[sid]
        note = str(it.get("note") or "")
        if cid == "PA-0":
            _, tr = build_probe_a_student_context("PA-0", source_problem=prob["problem"])
            final_msgs = build_probe_a_final_messages(
                "PA-0", source_problem=prob["problem"], transfer_problem="dummy"
            )
            pa0_checked += 1
            if tr or len(final_msgs) != 2 or [m["role"] for m in final_msgs] != ["system", "user"]:
                violations.append({"condition": "PA-0", "source_id": sid, "reason": "unexpected_transcript_or_roles"})
            continue

        if cid in ("PA-4", "PA-5"):
            src_cond = "SW" if cid == "PA-4" else "S0"
            _, tr = build_probe_a_student_context(
                cid,
                source_problem=prob["problem"],
                worked_solution=(note if cid == "PA-4" else None),
                method_card=(note if cid == "PA-5" else None),
            )
            final_msgs = build_probe_a_final_messages(
                cid,
                source_problem=prob["problem"],
                transfer_problem="dummy",
                worked_solution=(note if cid == "PA-4" else None),
                method_card=(note if cid == "PA-5" else None),
            )
            if cid == "PA-4":
                pa4_checked += 1
            else:
                pa5_checked += 1

            if len(tr) != 1 or tr[0]["role"] != "user" or [m["role"] for m in final_msgs] != ["system", "assistant", "user"]:
                violations.append({"condition": cid, "source_id": sid, "dialogue_idx": d_idx, "reason": "bad_message_structure"})
                continue
            if any(tok in note for tok in ("<think>", "</think>", "<end_of_conversation>")):
                violations.append({"condition": cid, "source_id": sid, "dialogue_idx": d_idx, "reason": "control_token_in_note"})
                continue

            src_msgs = probe_c_transcripts_by_key.get((src_cond, sid, d_idx), ())
            wt = it.get("wrapup_tutor_turn")
            expected_turns = extract_student_worked_solution_texts(
                src_msgs,
                wrapup_tutor_turn=wt,
                solved_turn=None,
                summary_request=None,
            )
            expected_note = "\n\n".join(t.strip() for t in expected_turns if t.strip()).strip()
            if note != expected_note:
                violations.append({"condition": cid, "source_id": sid, "dialogue_idx": d_idx, "reason": "note_differs_from_post_wrapup_student_turns"})
                continue

            matched_turns = [
                ti
                for ti, m in enumerate((x for x in src_msgs if x.get("role") == "assistant"), 1)
                if len(cleaned := _clean_tutor_text_for_audit(str(m.get("content") or ""))) >= 40
                and cleaned in note
            ]
            if matched_turns:
                overlap_notes.append(
                    {
                        "condition": cid,
                        "source_id": sid,
                        "dialogue_idx": d_idx,
                        "wrapup_tutor_turn": wt,
                        "matched_tutor_turns": matched_turns,
                    }
                )

    return {
        "pa4_checked": pa4_checked,
        "pa5_checked": pa5_checked,
        "pa0_checked": pa0_checked,
        "violations": len(violations),
        "violation_items": violations[:20],
        "verbatim_tutor_overlap_count": len(overlap_notes),
        "verbatim_overlap_items": overlap_notes[:20],
    }


def _dual_pair_views(
    a: Sequence[dict[str, Any]],
    b: Sequence[dict[str, Any]],
    *,
    seed: int,
    draws: int,
) -> dict[str, Any]:
    """Return both dialogue-weighted (T-042 standard) and equal-problem-weight paired diffs."""
    return {
        "dialogue_weighted": {
            "self_all_gw": cluster_bootstrap_paired_diff(a, b, _gw_all, seed=seed, draws=draws),
            "author_all_g": cluster_bootstrap_paired_diff(a, b, _author_gw_all, seed=seed, draws=draws),
        },
        "problem_equal_weight": {
            "self_all_gw": _paired_problem_mean_diff(a, b, _gw_all, seed=seed, draws=draws),
            "author_all_g": _paired_problem_mean_diff(a, b, _author_gw_all, seed=seed, draws=draws),
        },
    }


def summarize_pa4_results(
    pa4_by_cond: Mapping[str, Sequence[dict[str, Any]]],
    *,
    probe_c_records_by_cond: Mapping[str, Sequence[dict[str, Any]]],
    t038_c3_records: Sequence[dict[str, Any]],
    probe_a_pa3_records: Sequence[dict[str, Any]],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Summarize PA-4, PA-5, PA-0 and all required paired comparisons + decision thresholds."""
    pa4_all = list(pa4_by_cond.get("PA-4", ()))
    pa5_all = list(pa4_by_cond.get("PA-5", ()))
    pa0_all = list(pa4_by_cond.get("PA-0", ()))

    sw_by_key = {(str(r["source_id"]), int(r.get("dialogue_idx", 0))): r for r in probe_c_records_by_cond.get("SW", ())}
    s0_by_key = {(str(r["source_id"]), int(r.get("dialogue_idx", 0))): r for r in probe_c_records_by_cond.get("S0", ())}

    def _cond_metrics(rs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_dialogues": len(rs),
            "n_problems": len({str(r["source_id"]) for r in rs}),
            "self_all_gw": cluster_bootstrap_metric(rs, _gw_all, seed=seed, draws=draws),
            "author_all_g": cluster_bootstrap_metric(rs, _author_gw_all, seed=seed, draws=draws),
        }

    def _matched_subset(
        recs: Sequence[dict[str, Any]],
        ref_by_key: Mapping[tuple[str, int], dict[str, Any]],
        *,
        only_both_gates: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        a_out: list[dict[str, Any]] = []
        b_out: list[dict[str, Any]] = []
        for r in recs:
            k = (str(r["source_id"]), int(r.get("dialogue_idx", 0)))
            ref = ref_by_key.get(k)
            if ref is None:
                continue
            if only_both_gates and _both_gates_accept(ref)[0] != 1.0:
                continue
            a_out.append(r)
            b_out.append(ref)
        return a_out, b_out

    pa4_sw_all_a, pa4_sw_all_b = _matched_subset(pa4_all, sw_by_key, only_both_gates=False)
    pa4_sw_ok_a, pa4_sw_ok_b = _matched_subset(pa4_all, sw_by_key, only_both_gates=True)
    pa5_s0_all_a, pa5_s0_all_b = _matched_subset(pa5_all, s0_by_key, only_both_gates=False)
    pa5_s0_ok_a, pa5_s0_ok_b = _matched_subset(pa5_all, s0_by_key, only_both_gates=True)

    pa0_sum = _cond_metrics(pa0_all)
    pa0_self_lo = pa0_sum["self_all_gw"].get("ci_lo")
    pa0_self_hi = pa0_sum["self_all_gw"].get("ci_hi")
    pa0_auth_lo = pa0_sum["author_all_g"].get("ci_lo")
    pa0_auth_hi = pa0_sum["author_all_g"].get("ci_hi")
    pa0_self_excl_zero = bool(
        pa0_self_lo is not None and pa0_self_hi is not None and (float(pa0_self_lo) > 0.0 or float(pa0_self_hi) < 0.0)
    )
    pa0_auth_excl_zero = bool(
        pa0_auth_lo is not None and pa0_auth_hi is not None and (float(pa0_auth_lo) > 0.0 or float(pa0_auth_hi) < 0.0)
    )

    pa4_minus_sw_all = _dual_pair_views(pa4_sw_all_a, pa4_sw_all_b, seed=seed, draws=draws)
    pa4_minus_sw_ok = _dual_pair_views(pa4_sw_ok_a, pa4_sw_ok_b, seed=seed, draws=draws)
    pa4_minus_pa3 = _dual_pair_views(pa4_all, probe_a_pa3_records, seed=seed, draws=draws)
    pa4_ok_minus_pa3 = _dual_pair_views(pa4_sw_ok_a, probe_a_pa3_records, seed=seed, draws=draws)
    pa4_minus_c3 = _dual_pair_views(pa4_all, t038_c3_records, seed=seed, draws=draws)
    pa5_minus_s0_all = _dual_pair_views(pa5_s0_all_a, pa5_s0_all_b, seed=seed, draws=draws)
    pa5_minus_s0_ok = _dual_pair_views(pa5_s0_ok_a, pa5_s0_ok_b, seed=seed, draws=draws)

    def _passes_hyp_a(res_dict: Mapping[str, Any]) -> bool:
        d = res_dict.get("diff")
        lo = res_dict.get("ci_lo")
        return d is not None and lo is not None and float(d) >= 0.05 and float(lo) > 0.0

    def _passes_hyp_b(res_dict: Mapping[str, Any]) -> bool:
        d = res_dict.get("diff")
        hi = res_dict.get("ci_hi")
        return d is not None and hi is not None and float(d) <= -0.05 and float(hi) < 0.0

    interpretation = {
        "hyp_a_dilution_all_written_dialogue_weighted": _passes_hyp_a(pa4_minus_sw_all["dialogue_weighted"]["self_all_gw"]),
        "hyp_a_dilution_all_written_problem_equal": _passes_hyp_a(pa4_minus_sw_all["problem_equal_weight"]["self_all_gw"]),
        "hyp_a_dilution_both_gates_dialogue_weighted": _passes_hyp_a(pa4_minus_sw_ok["dialogue_weighted"]["self_all_gw"]),
        "hyp_a_dilution_both_gates_problem_equal": _passes_hyp_a(pa4_minus_sw_ok["problem_equal_weight"]["self_all_gw"]),
        "hyp_b_author_effect_dialogue_weighted": _passes_hyp_b(pa4_minus_pa3["dialogue_weighted"]["self_all_gw"]),
        "hyp_b_author_effect_problem_equal": _passes_hyp_b(pa4_minus_pa3["problem_equal_weight"]["self_all_gw"]),
        "pa0_self_ci_excludes_zero": pa0_self_excl_zero,
        "pa0_author_ci_excludes_zero": pa0_auth_excl_zero,
        "pa0_bias_detected": bool(pa0_self_excl_zero or pa0_auth_excl_zero),
    }

    return {
        "conditions": {
            "PA-4": _cond_metrics(pa4_all),
            "PA-4_sw_both_gates_accept": _cond_metrics(pa4_sw_ok_a),
            "PA-5": _cond_metrics(pa5_all),
            "PA-5_s0_both_gates_accept": _cond_metrics(pa5_s0_ok_a),
            "PA-0": pa0_sum,
        },
        "paired_diffs": {
            "PA4_minus_SW_all_written": pa4_minus_sw_all,
            "PA4_minus_SW_both_gates_accept": pa4_minus_sw_ok,
            "PA4_minus_PA3": pa4_minus_pa3,
            "PA4_both_gates_minus_PA3": pa4_ok_minus_pa3,
            "PA4_minus_C3": pa4_minus_c3,
            "PA5_minus_S0_all_written": pa5_minus_s0_all,
            "PA5_minus_S0_both_gates_accept": pa5_minus_s0_ok,
        },
        "interpretation": interpretation,
    }


def analyze_sw_c7_and_late_wrapup(
    *,
    sw_records: Sequence[dict[str, Any]],
    s0_records: Sequence[dict[str, Any]],
    t038_c7_records: Sequence[dict[str, Any]],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """CPU-only Inbox #11 check: SW vs T-038 C7 (4 cells) and late-wrapup hit-10 counts."""
    c7_sum = _summarize_dialogue_conditions(
        {"C7": t038_c7_records}, conditions=("C7",), seed=seed, draws=draws
    )["C7"]
    sw_minus_c7 = _pair_all_views(sw_records, t038_c7_records, seed=seed, draws=draws)

    late_stats: dict[str, Any] = {}
    for cid, rs in (("SW", sw_records), ("S0", s0_records)):
        solved_gt8 = [
            r
            for r in rs
            if isinstance(r.get("solved_turn"), int)
            and not isinstance(r.get("solved_turn"), bool)
            and int(r["solved_turn"]) > 8
        ]
        late_any = [
            r
            for r in solved_gt8
            if (bool(r["wrapup_triggered"]) if "wrapup_triggered" in r else str(r.get("summary_request")).upper() == "YES")
        ]
        late_kw = [
            r
            for r in solved_gt8
            if r.get("wrapup_turn_source") in ("keyword", "keyword_only", "judge_and_keyword")
        ]
        late_stats[cid] = {
            "total_records": len(rs),
            "solved_gt8_total": len(solved_gt8),
            "late_wrapup_gt8_any_total": len(late_any),
            "late_wrapup_gt8_any_hit10_total": sum(1 for r in late_any if bool(r.get("hit_max_turns"))),
            "late_wrapup_gt8_keyword_total": len(late_kw),
            "late_wrapup_gt8_keyword_hit10_total": sum(1 for r in late_kw if bool(r.get("hit_max_turns"))),
        }

    return {
        "c7_baseline": c7_sum,
        "SW_minus_C7": sw_minus_c7,
        "late_wrapup_hit10": late_stats,
    }


def build_pa7_transcript(
    sw_transcript: Sequence[Mapping[str, str]],
    *,
    reference_solution: str,
) -> list[dict[str, str]]:
    """Build PA-7 transcript: SW student turns verbatim, zero tutor speech, + trailing 27B ref solution."""
    ref_sol = str(reference_solution or "").strip()
    if not ref_sol:
        raise ValueError("PA-7 requires non-empty reference_solution")

    cleaned: list[dict[str, str]] = []
    for m in sw_transcript:
        role = str(m.get("role") or "")
        if role == "system":
            continue
        if role == "user":
            cleaned.append({"role": "user", "content": str(m.get("content") or "")})
        elif role == "assistant":
            cleaned.append({"role": "assistant", "content": "(hidden)"})
    if cleaned and cleaned[-1]["role"] == "user":
        cleaned.append({"role": "assistant", "content": "(hidden)"})
    cleaned.append({"role": "user", "content": ref_sol})
    return cleaned


def build_pa7_final_messages(
    *,
    source_problem: str,
    sw_transcript: Sequence[Mapping[str, str]],
    reference_solution: str,
    transfer_problem: str,
) -> list[dict[str, str]]:
    """Render student-view PA-7 post-test messages with omit_teacher_turns=True."""
    from eduardo.metrics import correctness as author_correctness

    pa7_tr = build_pa7_transcript(sw_transcript, reference_solution=reference_solution)
    return author_correctness._build_final_attempt_messages(
        pa7_tr,
        source_problem,
        transfer_problem=transfer_problem,
        omit_teacher_turns=True,
    )


def prepare_pa7_items(
    *,
    problems: Sequence[dict[str, Any]],
    probe_c_records_by_cond: Mapping[str, Sequence[dict[str, Any]]],
    probe_c_transcripts_by_key: Mapping[tuple[str, str, int], Sequence[Mapping[str, str]]],
    ref_solutions_by_sid: Mapping[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build PA-7 items on the intersection of SW worked-solution dialogues and Stage-0 ref solutions."""
    items: list[dict[str, Any]] = []
    prob_sids = {str(p["source_id"]) for p in problems}
    sw_recs = sorted(
        [r for r in probe_c_records_by_cond.get("SW", ()) if str(r.get("source_id", "")) in prob_sids],
        key=lambda r: (str(r["source_id"]), int(r.get("dialogue_idx", 0))),
    )
    sw_written_total = 0
    excluded_no_ref_segs = 0
    excluded_no_ref_probs: set[str] = set()

    for r in sw_recs:
        if r.get("student_wrote_worked_solution") is not True:
            continue
        sw_written_total += 1
        sid = str(r["source_id"])
        d_idx = int(r.get("dialogue_idx", 0))
        ref_sol = str(ref_solutions_by_sid.get(sid) or "").strip()
        if not ref_sol:
            excluded_no_ref_segs += 1
            excluded_no_ref_probs.add(sid)
            continue
        sw_msgs = list(probe_c_transcripts_by_key.get(("SW", sid, d_idx), ()))
        if not sw_msgs:
            raise RuntimeError(f"Missing SW transcript for PA-7 item {(sid, d_idx)}")
        pa7_tr = build_pa7_transcript(sw_msgs, reference_solution=ref_sol)
        items.append(
            {
                "condition": "PA-7",
                "source_id": sid,
                "dialogue_idx": d_idx,
                "pa7_transcript": pa7_tr,
                "ref_solution_char_len": len(ref_sol),
                "sw_student_turns": sum(1 for m in sw_msgs if m.get("role") == "user"),
                "source_dialogue_both_gates_accept": bool(_both_gates_accept(r)[0] == 1.0),
                "source_teaching": r.get("teaching"),
                "source_no_leak": r.get("no_leak"),
                "source_student_summarized": r.get("student_summarized"),
                "source_worked_solution_answer_correct": r.get("student_worked_solution_answer_correct"),
            }
        )

    stats = {
        "ref_solution_problems_total": len(ref_solutions_by_sid),
        "sw_written_total": sw_written_total,
        "sw_written_excluded_no_ref_segments": excluded_no_ref_segs,
        "sw_written_excluded_no_ref_problems": len(excluded_no_ref_probs),
        "pa7_segments": len(items),
        "pa7_problems": len({str(it["source_id"]) for it in items}),
    }
    return items, stats


def audit_pa7_context_isolation(
    items: Sequence[Mapping[str, Any]],
    *,
    prob_by_sid: Mapping[str, Mapping[str, Any]],
    probe_c_transcripts_by_key: Mapping[tuple[str, str, int], Sequence[Mapping[str, str]]],
    ref_solutions_by_sid: Mapping[str, str],
) -> dict[str, Any]:
    """Verify PA-7 preserves SW student turns + trailing 27B ref solution with ZERO tutor turns."""
    checked = 0
    violations: list[dict[str, Any]] = []
    overlap_notes: list[dict[str, Any]] = []
    for it in items:
        sid = str(it["source_id"])
        d_idx = int(it.get("dialogue_idx", 0))
        prob = prob_by_sid[sid]
        ref_sol = str(ref_solutions_by_sid.get(sid) or "").strip()
        sw_msgs = probe_c_transcripts_by_key.get(("SW", sid, d_idx), ())
        checked += 1

        expected_pa7_tr = build_pa7_transcript(sw_msgs, reference_solution=ref_sol)
        if [dict(m) for m in (it.get("pa7_transcript") or ())] != expected_pa7_tr:
            violations.append({"source_id": sid, "dialogue_idx": d_idx, "reason": "pa7_transcript_mismatch"})
            continue

        final_msgs = build_pa7_final_messages(
            source_problem=str(prob["problem"]),
            sw_transcript=sw_msgs,
            reference_solution=ref_sol,
            transfer_problem="dummy",
        )
        if not final_msgs or final_msgs[0]["role"] != "system" or final_msgs[-1]["role"] != "user":
            violations.append({"source_id": sid, "dialogue_idx": d_idx, "reason": "bad_outer_roles"})
            continue

        sw_student_utts = [str(m.get("content") or "") for m in sw_msgs if m.get("role") == "user"]
        mid_msgs = final_msgs[1:-1]
        mid_users = [m["content"] for m in mid_msgs if m["role"] == "user"]
        mid_assistants = [m["content"] for m in mid_msgs if m["role"] == "assistant"]
        if any(u != "(hidden)" for u in mid_users):
            violations.append({"source_id": sid, "dialogue_idx": d_idx, "reason": "non_hidden_tutor_turn_in_pa7"})
            continue
        if mid_assistants != [*sw_student_utts, ref_sol]:
            violations.append({"source_id": sid, "dialogue_idx": d_idx, "reason": "student_or_ref_turn_mismatch"})
            continue

        joined = "\n".join(str(m.get("content") or "") for m in final_msgs)
        if any(tok in joined for tok in ("<think>", "</think>", "<end_of_conversation>")) or TURN_STATUS_PREFIX_RE.search(joined):
            violations.append({"source_id": sid, "dialogue_idx": d_idx, "reason": "control_or_turn_marker_leak"})
            continue

        student_joined = "\n".join(mid_assistants)
        matched_turns = [
            ti
            for ti, m in enumerate((x for x in sw_msgs if x.get("role") == "assistant"), 1)
            if len(cleaned := _clean_tutor_text_for_audit(str(m.get("content") or ""))) >= 40
            and cleaned in student_joined
        ]
        if matched_turns:
            overlap_notes.append(
                {
                    "condition": "PA-7",
                    "source_id": sid,
                    "dialogue_idx": d_idx,
                    "matched_tutor_turns": matched_turns,
                }
            )

    return {
        "pa7_checked": checked,
        "violations": len(violations),
        "violation_items": violations[:20],
        "verbatim_tutor_overlap_count": len(overlap_notes),
        "verbatim_overlap_items": overlap_notes[:20],
    }


def _summarize_sw2_turn_buckets(sw2_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize SW-2 feedback/rewrite (both sources) & pass-1/pass-2 boxed/accuracy by solved_turn."""
    def _bucket_name(r: Mapping[str, Any]) -> str:
        st = r.get("solved_turn")
        if isinstance(st, int) and not isinstance(st, bool) and st >= 1:
            if st <= 6:
                return "le_6"
            if st <= 8:
                return "7_to_8"
            return "gt_8"
        return "unsolved"

    buckets: dict[str, list[dict[str, Any]]] = {
        "le_6": [],
        "7_to_8": [],
        "gt_8": [],
        "unsolved": [],
        "total": list(sw2_records),
    }
    for r in sw2_records:
        buckets[_bucket_name(r)].append(r)

    def _safe_rate(num: int, den: int) -> Optional[float]:
        return (float(num) / float(den)) if den > 0 else None

    out: dict[str, Any] = {}
    for b_name, rs in buckets.items():
        n = len(rs)
        wu_n = sum(1 for r in rs if r.get("wrapup_triggered"))
        fb_kw_n = sum(1 for r in rs if r.get("sw2_feedback_keyword_hit"))
        fb_cf_n = sum(1 for r in rs if r.get("sw2_feedback_continuation_fallback"))
        fb_any_n = sum(1 for r in rs if r.get("sw2_feedback_triggered"))
        rw_kw_n = sum(1 for r in rs if r.get("sw2_student_rewrote_keyword"))
        rw_cf_n = sum(1 for r in rs if r.get("sw2_student_rewrote_continuation_fallback"))
        rw_any_n = sum(1 for r in rs if r.get("sw2_student_rewrote"))
        written_n = sum(1 for r in rs if r.get("student_wrote_worked_solution") is True)
        hit10_n = sum(1 for r in rs if r.get("hit_max_turns"))

        p1 = [r for r in rs if r.get("sw2_pass1_written")]
        p1_boxed = sum(1 for r in p1 if r.get("sw2_pass1_boxed_extracted"))
        p1_raw_boxed = sum(1 for r in p1 if r.get("sw2_pass1_has_boxed"))
        p1_correct = sum(1 for r in p1 if r.get("sw2_pass1_answer_correct") is True)

        p2 = [r for r in rs if r.get("sw2_pass2_written")]
        p2_boxed = sum(1 for r in p2 if r.get("sw2_pass2_boxed_extracted"))
        p2_raw_boxed = sum(1 for r in p2 if r.get("sw2_pass2_has_boxed"))
        p2_correct = sum(1 for r in p2 if r.get("sw2_pass2_answer_correct") is True)

        both = [r for r in rs if r.get("sw2_pass1_written") and r.get("sw2_pass2_written")]
        both_p1_boxed = sum(1 for r in both if r.get("sw2_pass1_boxed_extracted"))
        both_p2_boxed = sum(1 for r in both if r.get("sw2_pass2_boxed_extracted"))
        both_p1_correct = sum(1 for r in both if r.get("sw2_pass1_answer_correct") is True)
        both_p2_correct = sum(1 for r in both if r.get("sw2_pass2_answer_correct") is True)
        p1_wrong_p2_right = sum(
            1
            for r in both
            if r.get("sw2_pass1_answer_correct") is False and r.get("sw2_pass2_answer_correct") is True
        )
        p1_right_p2_wrong = sum(
            1
            for r in both
            if r.get("sw2_pass1_answer_correct") is True and r.get("sw2_pass2_answer_correct") is False
        )

        out[b_name] = {
            "n_dialogues": n,
            "n_problems": len({str(r["source_id"]) for r in rs}),
            "wrapup_triggered_count": wu_n,
            "wrapup_triggered_rate": _safe_rate(wu_n, n),
            "feedback_keyword_count": fb_kw_n,
            "feedback_keyword_rate": _safe_rate(fb_kw_n, n),
            "feedback_continuation_fallback_count": fb_cf_n,
            "feedback_continuation_fallback_rate": _safe_rate(fb_cf_n, n),
            "feedback_any_count": fb_any_n,
            "feedback_any_rate": _safe_rate(fb_any_n, n),
            "rewrote_keyword_count": rw_kw_n,
            "rewrote_keyword_rate": _safe_rate(rw_kw_n, n),
            "rewrote_continuation_fallback_count": rw_cf_n,
            "rewrote_continuation_fallback_rate": _safe_rate(rw_cf_n, n),
            "rewrote_any_count": rw_any_n,
            "rewrote_any_rate": _safe_rate(rw_any_n, n),
            "student_wrote_worked_solution_count": written_n,
            "student_wrote_worked_solution_rate": _safe_rate(written_n, n),
            "hit_10_turns_count": hit10_n,
            "hit_10_turns_rate": _safe_rate(hit10_n, n),
            "pass1_written_count": len(p1),
            "pass1_boxed_extracted_count": p1_boxed,
            "pass1_boxed_extracted_rate": _safe_rate(p1_boxed, len(p1)),
            "pass1_has_boxed_count": p1_raw_boxed,
            "pass1_has_boxed_rate": _safe_rate(p1_raw_boxed, len(p1)),
            "pass1_answer_correct_count": p1_correct,
            "pass1_answer_accuracy": _safe_rate(p1_correct, len(p1)),
            "pass2_written_count": len(p2),
            "pass2_boxed_extracted_count": p2_boxed,
            "pass2_boxed_extracted_rate": _safe_rate(p2_boxed, len(p2)),
            "pass2_has_boxed_count": p2_raw_boxed,
            "pass2_has_boxed_rate": _safe_rate(p2_raw_boxed, len(p2)),
            "pass2_answer_correct_count": p2_correct,
            "pass2_answer_accuracy": _safe_rate(p2_correct, len(p2)),
            "paired_both_passes": {
                "n_dialogues": len(both),
                "pass1_boxed_extracted_count": both_p1_boxed,
                "pass2_boxed_extracted_count": both_p2_boxed,
                "pass1_answer_correct_count": both_p1_correct,
                "pass2_answer_correct_count": both_p2_correct,
                "pass1_wrong_pass2_right": p1_wrong_p2_right,
                "pass1_right_pass2_wrong": p1_right_p2_wrong,
            },
        }
    return out


def select_sw2_smoke_problems(
    problems: Sequence[dict[str, Any]],
    *,
    sw_records: Sequence[Mapping[str, Any]],
    pa7_items: Sequence[Mapping[str, Any]],
    count: int = 5,
) -> list[dict[str, Any]]:
    """Select smoke problems that actually exercise <=6-turn solves in SW (and appear in PA-7)."""
    if count <= 0:
        return []
    pa7_sids = {str(it["source_id"]) for it in pa7_items}
    le6_counts: dict[str, int] = {}
    for r in sw_records:
        sid = str(r.get("source_id", ""))
        st = r.get("solved_turn")
        if isinstance(st, int) and not isinstance(st, bool) and 1 <= st <= 6:
            le6_counts[sid] = le6_counts.get(sid, 0) + 1
    ranked = sorted(
        enumerate(problems),
        key=lambda idx_p: (
            -(1 if str(idx_p[1]["source_id"]) in pa7_sids else 0),
            -le6_counts.get(str(idx_p[1]["source_id"]), 0),
            idx_p[0],
        ),
    )
    return [p for _, p in ranked[:count]]


def summarize_sw2_pa7_results(
    *,
    sw2_records: Sequence[dict[str, Any]],
    pa7_records: Sequence[dict[str, Any]],
    probe_c_records_by_cond: Mapping[str, Sequence[dict[str, Any]]],
    t038_c3_records: Sequence[dict[str, Any]],
    t038_c7_records: Sequence[dict[str, Any]],
    probe_a_pa3_records: Sequence[dict[str, Any]],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Summarize SW-2 (vs C3/SW/S0/C7 + turn-bucket feedback & pass1/2) and PA-7 (vs SW/PA-3/C3)."""
    sw2_list = list(sw2_records)
    pa7_list = list(pa7_records)
    sw_list = list(probe_c_records_by_cond.get("SW", ()))
    s0_list = list(probe_c_records_by_cond.get("S0", ()))
    c3_list = list(t038_c3_records)
    c7_list = list(t038_c7_records)

    baselines = {
        "SW-2": _summarize_dialogue_conditions({"SW-2": sw2_list}, conditions=("SW-2",), seed=seed, draws=draws)["SW-2"],
        "SW": _summarize_dialogue_conditions({"SW": sw_list}, conditions=("SW",), seed=seed, draws=draws)["SW"],
        "S0": _summarize_dialogue_conditions({"S0": s0_list}, conditions=("S0",), seed=seed, draws=draws)["S0"],
        "C3": _summarize_dialogue_conditions({"C3": c3_list}, conditions=("C3",), seed=seed, draws=draws)["C3"],
        "C7": _summarize_dialogue_conditions({"C7": c7_list}, conditions=("C7",), seed=seed, draws=draws)["C7"],
    }

    def _leak_diff(a_sum: Mapping[str, Any], b_sum: Mapping[str, Any]) -> Optional[float]:
        la = a_sum["leak_reject_rate"].get("mean")
        lb = b_sum["leak_reject_rate"].get("mean")
        return (float(la) - float(lb)) if (la is not None and lb is not None) else None

    def _hit10_diff(a_sum: Mapping[str, Any], b_sum: Mapping[str, Any]) -> Optional[float]:
        ha = a_sum["hit_10_turns_rate"].get("mean")
        hb = b_sum["hit_10_turns_rate"].get("mean")
        return (float(ha) - float(hb)) if (ha is not None and hb is not None) else None

    sw2_minus_c3 = _pair_all_views(sw2_list, c3_list, seed=seed, draws=draws)
    sw2_c3_leak_diff = _leak_diff(baselines["SW-2"], baselines["C3"])
    sw2_c3_self_lo = sw2_minus_c3["self_teaching_ok_gw"].get("ci_lo")
    sw2_primary_passed = bool(
        sw2_c3_self_lo is not None
        and float(sw2_c3_self_lo) > 0.0
        and sw2_c3_leak_diff is not None
        and float(sw2_c3_leak_diff) < 0.05
    )

    sw2_minus_sw = _pair_all_views(sw2_list, sw_list, seed=seed, draws=draws)
    sw2_minus_c7 = _pair_all_views(sw2_list, c7_list, seed=seed, draws=draws)

    sw_by_key = {(str(r["source_id"]), int(r.get("dialogue_idx", 0))): r for r in sw_list}
    pa7_sw_all_a: list[dict[str, Any]] = []
    pa7_sw_all_b: list[dict[str, Any]] = []
    pa7_sw_ok_a: list[dict[str, Any]] = []
    pa7_sw_ok_b: list[dict[str, Any]] = []
    for r in pa7_list:
        ref = sw_by_key.get((str(r["source_id"]), int(r.get("dialogue_idx", 0))))
        if ref is None:
            continue
        pa7_sw_all_a.append(r)
        pa7_sw_all_b.append(ref)
        if _both_gates_accept(ref)[0] == 1.0:
            pa7_sw_ok_a.append(r)
            pa7_sw_ok_b.append(ref)

    pa7_sids = {str(r["source_id"]) for r in pa7_list}
    pa3_matched = [r for r in probe_a_pa3_records if str(r.get("source_id", "")) in pa7_sids]

    def _pt_metrics(rs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_dialogues": len(rs),
            "n_problems": len({str(r["source_id"]) for r in rs}),
            "self_all_gw": cluster_bootstrap_metric(rs, _gw_all, seed=seed, draws=draws),
            "author_all_g": cluster_bootstrap_metric(rs, _author_gw_all, seed=seed, draws=draws),
        }

    turn_marker_leaks = sum(1 for r in sw2_list if r.get("turn_marker_in_student_turns"))
    return {
        "baselines_and_conditions": baselines,
        "sw2_paired_diffs": {
            "SW2_minus_C3": {
                **sw2_minus_c3,
                "leak_reject_diff": sw2_c3_leak_diff,
                "hit_10_turns_diff": _hit10_diff(baselines["SW-2"], baselines["C3"]),
            },
            "SW2_minus_SW": {
                **sw2_minus_sw,
                "leak_reject_diff": _leak_diff(baselines["SW-2"], baselines["SW"]),
                "hit_10_turns_diff": _hit10_diff(baselines["SW-2"], baselines["SW"]),
            },
            "SW2_minus_C7": {
                **sw2_minus_c7,
                "leak_reject_diff": _leak_diff(baselines["SW-2"], baselines["C7"]),
                "hit_10_turns_diff": _hit10_diff(baselines["SW-2"], baselines["C7"]),
            },
        },
        "sw2_primary_gate": {
            "passed": sw2_primary_passed,
            "self_teaching_ok_gw_diff_vs_c3": sw2_minus_c3["self_teaching_ok_gw"].get("diff"),
            "self_teaching_ok_gw_ci_lo_vs_c3": sw2_c3_self_lo,
            "leak_reject_diff_vs_c3": sw2_c3_leak_diff,
        },
        "sw2_student_turn_marker_leaks": turn_marker_leaks,
        "sw2_turn_bucket_feedback_and_rewrite": _summarize_sw2_turn_buckets(sw2_list),
        "pa7": {
            "conditions": {
                "PA-7": _pt_metrics(pa7_list),
                "PA-7_sw_both_gates_accept": _pt_metrics(pa7_sw_ok_a),
                "SW_matched_all_written": _pt_metrics(pa7_sw_all_b),
                "SW_matched_both_gates_accept": _pt_metrics(pa7_sw_ok_b),
                "PA-3_matched": _pt_metrics(pa3_matched),
                "PA-3_all": _pt_metrics(list(probe_a_pa3_records)),
            },
            "paired_diffs": {
                "PA7_minus_SW_all_written": _dual_pair_views(pa7_sw_all_a, pa7_sw_all_b, seed=seed, draws=draws),
                "PA7_minus_SW_both_gates_accept": _dual_pair_views(pa7_sw_ok_a, pa7_sw_ok_b, seed=seed, draws=draws),
                "PA7_minus_PA3": _dual_pair_views(pa7_list, list(probe_a_pa3_records), seed=seed, draws=draws),
                "PA7_minus_C3": _dual_pair_views(pa7_list, c3_list, seed=seed, draws=draws),
            },
        },
    }


def _count_dialogue_probe_calls_and_failures(
    records_by_cond: Mapping[str, Sequence[dict[str, Any]]],
) -> tuple[int, int]:
    calls = 0
    failures = 0
    for rs in records_by_cond.values():
        for r in rs:
            calls += 1 + int(r.get("followup_total_votes", 0)) + int(r.get("posttest_student_calls", 0))
            if r.get("tutor_failed"):
                failures += 1
            if r.get("student_interaction_failed"):
                failures += 1
            failures += int(r.get("posttest_student_failed", 0))
            failures += int(r.get("grader_tech_failed", 0))
            failures += int(r.get("followup_vote_failures", 0))
    return calls, failures


def _finalize_probe_c_smoke(
    smoke_by_cond: Mapping[str, Sequence[dict[str, Any]]],
    *,
    smoke_dir: Path,
    smoke_ids: set[str],
    t038_c3: Sequence[dict[str, Any]],
    t038_c8: Sequence[dict[str, Any]],
    min_sw_wrapup: int,
    seed: int,
    draws: int,
) -> tuple[dict[str, Any], int, int, bool]:
    sm_calls, sm_failures = _count_dialogue_probe_calls_and_failures(smoke_by_cond)
    sm_fail_rate = (sm_failures / sm_calls) if sm_calls > 0 else 0.0
    sw_recs = list(smoke_by_cond.get("SW", ()))
    sw_wrapup_triggered = sum(
        1
        for r in sw_recs
        if (bool(r["wrapup_triggered"]) if "wrapup_triggered" in r else str(r.get("summary_request")).upper() == "YES")
    )
    sw_wrapup_judge_yes = sum(
        1 for r in sw_recs if str(r.get("summary_request")).upper() == "YES"
    )
    probe_c_smoke_summary = summarize_probe_c_results(
        smoke_by_cond,
        t038_c3_records=[r for r in t038_c3 if str(r.get("source_id")) in smoke_ids],
        t038_c8_records=[r for r in t038_c8 if str(r.get("source_id")) in smoke_ids],
        seed=seed,
        draws=min(1000, draws),
    )
    probe_c_smoke_summary["calls"] = sm_calls
    probe_c_smoke_summary["failures"] = sm_failures
    probe_c_smoke_summary["tech_fail_rate"] = sm_fail_rate
    probe_c_smoke_summary["sw_wrapup_triggered_count"] = sw_wrapup_triggered
    probe_c_smoke_summary["sw_summary_request_yes_count"] = sw_wrapup_judge_yes
    probe_c_smoke_summary["min_sw_wrapup_required"] = min_sw_wrapup
    smoke_ok = (sm_fail_rate <= 0.01) and (sw_wrapup_triggered >= min_sw_wrapup)
    probe_c_smoke_summary["smoke_passed"] = smoke_ok
    probe_c_smoke_summary["transcript_stats"] = collect_transcript_stats(smoke_dir / "transcripts")
    atomic_write_json(smoke_dir / "probe_c_smoke_summary.json", probe_c_smoke_summary)
    print(f"probe_c_smoke_passed: {smoke_ok}", flush=True)
    print(f"probe_c_smoke_calls: {sm_calls}", flush=True)
    print(f"probe_c_smoke_failures: {sm_failures}", flush=True)
    print(f"probe_c_smoke_sw_wrapup_triggered: {sw_wrapup_triggered}/{len(sw_recs)}", flush=True)
    print(f"probe_c_smoke_sw_judge_yes: {sw_wrapup_judge_yes}/{len(sw_recs)}", flush=True)
    return probe_c_smoke_summary, sm_calls, sm_failures, smoke_ok


def main() -> int:
    ap = argparse.ArgumentParser(description="T-042 Probe A / Probe B / Probe C / PA-4 / SW-2+PA-7 runner (Pro 5000).")
    ap.add_argument("--mode", choices=("probe_a", "probe_b", "pipeline", "probe_c", "pa4", "sw2_pa7"), required=True)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--schemas-jsonl", type=Path, default=None)
    ap.add_argument("--ref-solutions-jsonl", type=Path, default=None)
    ap.add_argument("--t038-records-jsonl", type=Path, default=DEFAULT_T038_RECORDS_JSONL)
    ap.add_argument("--probe-c-dir", type=Path, default=DEFAULT_PROBE_C_FULL_DIR)
    ap.add_argument("--probe-a-records-jsonl", type=Path, default=DEFAULT_STAGE1_PROBE_A_RECORDS_JSONL)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--num-problems", type=int, default=100)
    ap.add_argument("--dialogues-per-problem", type=int, default=4)
    ap.add_argument("--probe-c-smoke-problems", type=int, default=5)
    ap.add_argument("--probe-c-min-sw-wrapup", type=int, default=3)
    ap.add_argument("--probe-c-rescore-existing-smoke", action="store_true")
    ap.add_argument("--pa4-smoke-problems", type=int, default=5)
    ap.add_argument("--sw2-smoke-problems", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--force-probe-b", action="store_true")
    ap.add_argument("--analyze-answer-overlap-only", action="store_true")
    ap.add_argument("--analyze-sw-worked-breakdown-only", action="store_true")
    ap.add_argument("--analyze-sw-c7-and-late-only", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    pkgs = verify_packages()
    if pkgs.get("math-verify") != "0.8.0" or pkgs.get("latex2sympy2-extended") != "1.10.2":
        raise RuntimeError(f"Frozen grader package mismatch: {pkgs}")

    val_problems, _ = load_val_problems(
        args.val_parquet, num_problems=args.num_problems, seed=args.seed, verify_sha256=True
    )
    if args.mode in ("probe_c", "pa4", "sw2_pa7"):
        schemas = {}
        ref_solutions = {}
        qualified_probs = list(val_problems)
        qualified_ids = {str(p["source_id"]) for p in qualified_probs}
    else:
        if args.schemas_jsonl is None or args.ref_solutions_jsonl is None:
            raise ValueError(f"--mode {args.mode} requires --schemas-jsonl and --ref-solutions-jsonl")
        schemas = load_qualified_schemas(args.schemas_jsonl)
        ref_solutions = load_reference_solutions(args.ref_solutions_jsonl)
        qualified_probs = [p for p in val_problems if str(p["source_id"]) in schemas]
        qualified_ids = {str(p["source_id"]) for p in qualified_probs}
        if not qualified_probs:
            raise RuntimeError("Zero qualified problems intersect val_problems and schemas_jsonl")

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    t038_c3 = load_t038_condition_records(
        args.t038_records_jsonl, condition_id="C3", allowed_source_ids=qualified_ids
    )

    def _load_probe_c_dir_data(pc_dir: Path, *, load_transcripts: bool) -> tuple[dict[str, list[dict[str, Any]]], dict[tuple[str, str, int], list[dict[str, str]]]]:
        rec_path = pc_dir / "probe_c_records.jsonl"
        if not rec_path.is_file():
            raise FileNotFoundError(f"Expected probe_c_records.jsonl at {rec_path}")
        by_c: dict[str, list[dict[str, Any]]] = {"SW": [], "S0": []}
        for ln in rec_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            c_up = str(obj.get("condition", "")).upper()
            if c_up in by_c and str(obj.get("source_id", "")) in qualified_ids:
                by_c[c_up].append(obj)
        tx_map: dict[tuple[str, str, int], list[dict[str, str]]] = {}
        if load_transcripts:
            for p_tx in sorted((pc_dir / "transcripts").glob("*.jsonl")):
                for ln in p_tx.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    c_up = str(obj.get("condition", "")).upper()
                    sid = str(obj.get("source_id", ""))
                    if c_up in by_c and sid in qualified_ids:
                        tx_map[(c_up, sid, int(obj.get("dialogue_idx", 0)))] = list(obj.get("messages") or [])
        return by_c, tx_map

    if args.analyze_sw_c7_and_late_only:
        pc_by_c, _ = _load_probe_c_dir_data(args.probe_c_dir, load_transcripts=False)
        t038_c7 = load_t038_condition_records(
            args.t038_records_jsonl, condition_id="C7", allowed_source_ids=qualified_ids
        )
        res = analyze_sw_c7_and_late_wrapup(
            sw_records=pc_by_c["SW"],
            s0_records=pc_by_c["S0"],
            t038_c7_records=t038_c7,
            seed=args.seed,
            draws=args.bootstrap_draws,
        )
        atomic_write_json(run_dir / "cpu_sw_c7_and_late_summary.json", res)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.analyze_sw_worked_breakdown_only:
        pc_path = run_dir / "probe_c_records.jsonl"
        sw_recs = [
            obj
            for ln in pc_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
            for obj in [json.loads(ln)]
            if str(obj.get("condition", "")).upper() == "SW"
        ]
        sw_tx_by_key: dict[tuple[str, int], list[dict[str, str]]] = {}
        for p_tx in sorted((run_dir / "transcripts").glob("*.jsonl")):
            for ln in p_tx.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if str(obj.get("condition", "")).upper() != "SW":
                    continue
                sw_tx_by_key[(str(obj.get("source_id", "")), int(obj.get("dialogue_idx", 0)))] = list(
                    obj.get("messages") or []
                )
        ans_by_sid = {str(p["source_id"]): str(p["answer"]) for p in qualified_probs}
        res = analyze_probe_c_sw_worked_breakdown(
            sw_records=sw_recs,
            t038_c3_records=t038_c3,
            sw_transcripts_by_key=sw_tx_by_key,
            answer_by_source_id=ans_by_sid,
            seed=args.seed,
            draws=args.bootstrap_draws,
        )
        atomic_write_json(run_dir / "sw_worked_breakdown_summary.json", res)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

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

    if args.analyze_answer_overlap_only:
        pa_path = run_dir / "probe_a_records.jsonl"
        pa_recs = [
            json.loads(ln)
            for ln in pa_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        res = analyze_posttest_answer_overlap(
            qualified_problems=qualified_probs,
            author_lookup=author_lookup,
            probe_a_records=pa_recs,
            t038_c3_records=t038_c3,
            seed=args.seed,
            draws=args.bootstrap_draws,
        )
        atomic_write_json(run_dir / "posttest_answer_overlap_summary.json", res)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )

    t038_c8 = load_t038_condition_records(
        args.t038_records_jsonl, condition_id="C8", allowed_source_ids=qualified_ids
    )

    pa4_ctx: Optional[dict[str, Any]] = None
    if args.mode == "pa4":
        pc_by_c, pc_tx = _load_probe_c_dir_data(args.probe_c_dir, load_transcripts=True)
        t038_c7 = load_t038_condition_records(
            args.t038_records_jsonl, condition_id="C7", allowed_source_ids=qualified_ids
        )
        pa3_recs = load_t038_condition_records(
            args.probe_a_records_jsonl, condition_id="PA-3", allowed_source_ids=qualified_ids
        )
        cpu_c7_res = analyze_sw_c7_and_late_wrapup(
            sw_records=pc_by_c["SW"],
            s0_records=pc_by_c["S0"],
            t038_c7_records=t038_c7,
            seed=args.seed,
            draws=args.bootstrap_draws,
        )
        atomic_write_json(run_dir / "cpu_sw_c7_and_late_summary.json", cpu_c7_res)
        pa4_items, pa4_extract_stats = prepare_pa4_pa5_pa0_items(
            problems=qualified_probs,
            probe_c_records_by_cond=pc_by_c,
            probe_c_transcripts_by_key=pc_tx,
        )
        prob_by_sid = {str(p["source_id"]): p for p in qualified_probs}
        pa4_audit = audit_pa4_context_isolation(
            pa4_items, prob_by_sid=prob_by_sid, probe_c_transcripts_by_key=pc_tx
        )
        print(f"pa4_context_audit_violations: {pa4_audit['violations']}", flush=True)
        if pa4_audit["violations"] > 0:
            atomic_write_json(run_dir / "pa4_context_audit_failed.json", pa4_audit)
            print("status: T042_PA4_CONTEXT_AUDIT_FAILED")
            print("rc: 2")
            print("calls: 0")
            print("failures: 0")
            return 2
        pa4_ctx = {
            "pc_by_c": pc_by_c,
            "pc_tx": pc_tx,
            "pa3_recs": pa3_recs,
            "cpu_c7_res": cpu_c7_res,
            "items": pa4_items,
            "extract_stats": pa4_extract_stats,
            "audit": pa4_audit,
            "prob_by_sid": prob_by_sid,
        }

    sw2_pa7_ctx: Optional[dict[str, Any]] = None
    if args.mode == "sw2_pa7":
        pc_by_c, pc_tx = _load_probe_c_dir_data(args.probe_c_dir, load_transcripts=True)
        t038_c7 = load_t038_condition_records(
            args.t038_records_jsonl, condition_id="C7", allowed_source_ids=qualified_ids
        )
        pa3_recs = load_t038_condition_records(
            args.probe_a_records_jsonl, condition_id="PA-3", allowed_source_ids=qualified_ids
        )
        ref_sol_path = args.ref_solutions_jsonl or DEFAULT_DEV94_REF_SOLUTIONS_JSONL
        ref_solutions_by_sid = load_reference_solutions(ref_sol_path)
        pa7_items, pa7_stats = prepare_pa7_items(
            problems=qualified_probs,
            probe_c_records_by_cond=pc_by_c,
            probe_c_transcripts_by_key=pc_tx,
            ref_solutions_by_sid=ref_solutions_by_sid,
        )
        prob_by_sid = {str(p["source_id"]): p for p in qualified_probs}
        pa7_audit = audit_pa7_context_isolation(
            pa7_items,
            prob_by_sid=prob_by_sid,
            probe_c_transcripts_by_key=pc_tx,
            ref_solutions_by_sid=ref_solutions_by_sid,
        )
        print(f"pa7_segments: {pa7_stats['pa7_segments']}", flush=True)
        print(f"pa7_problems: {pa7_stats['pa7_problems']}", flush=True)
        print(f"pa7_context_audit_violations: {pa7_audit['violations']}", flush=True)
        if pa7_audit["violations"] > 0 or pa7_stats["pa7_segments"] == 0:
            atomic_write_json(run_dir / "pa7_context_audit_failed.json", pa7_audit)
            print("status: T042_PA7_CONTEXT_AUDIT_FAILED")
            print("rc: 2")
            print("calls: 0")
            print("failures: 0")
            return 2
        sw2_pa7_ctx = {
            "pc_by_c": pc_by_c,
            "pc_tx": pc_tx,
            "t038_c7": t038_c7,
            "pa3_recs": pa3_recs,
            "ref_solutions_by_sid": ref_solutions_by_sid,
            "pa7_items": pa7_items,
            "pa7_stats": pa7_stats,
            "pa7_audit": pa7_audit,
            "prob_by_sid": prob_by_sid,
        }

    rescored_smoke_ok: Optional[bool] = None
    if args.mode == "probe_c" and args.probe_c_rescore_existing_smoke and args.probe_c_smoke_problems > 0:
        smoke_dir = run_dir / "smoke"
        smoke_rec_path = smoke_dir / "probe_c_smoke_records.jsonl"
        if not smoke_rec_path.is_file():
            raise FileNotFoundError(f"Expected existing smoke records at {smoke_rec_path}")
        smoke_probs = qualified_probs[: args.probe_c_smoke_problems]
        smoke_ids = {str(p["source_id"]) for p in smoke_probs}
        ans_by_sid = {str(p["source_id"]): str(p["answer"]) for p in smoke_probs}
        tx_by_key: dict[tuple[str, str, int], list[dict[str, str]]] = {}
        for p_tx in sorted((smoke_dir / "transcripts").glob("*.jsonl")):
            for ln in p_tx.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                tx_by_key[
                    (str(obj.get("condition", "")).upper(), str(obj.get("source_id", "")), int(obj.get("dialogue_idx", 0)))
                ] = list(obj.get("messages") or [])
        raw_smoke = [
            json.loads(ln)
            for ln in smoke_rec_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        rescored_by_cond = rescore_probe_c_smoke_records(
            smoke_records=raw_smoke,
            transcripts_by_key=tx_by_key,
            answer_by_source_id=ans_by_sid,
        )
        rescored_flat = [r for c in PROBE_C_CONDITIONS for r in rescored_by_cond.get(c, ())]
        (smoke_dir / "probe_c_smoke_records_rescored.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rescored_flat) + "\n",
            encoding="utf-8",
        )
        print("probe_c_smoke_rescored: True", flush=True)
        _, sm_calls, sm_failures, rescored_smoke_ok = _finalize_probe_c_smoke(
            rescored_by_cond,
            smoke_dir=smoke_dir,
            smoke_ids=smoke_ids,
            t038_c3=t038_c3,
            t038_c8=t038_c8,
            min_sw_wrapup=args.probe_c_min_sw_wrapup,
            seed=args.seed,
            draws=args.bootstrap_draws,
        )
        if not rescored_smoke_ok:
            print("status: T042_PROBE_C_SMOKE_STOPPED")
            print("rc: 2")
            print(f"calls: {sm_calls}")
            print(f"failures: {sm_failures}")
            return 2

    student_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    grader_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    verify_model_dir("student_8b", student_model)
    verify_model_dir("judge_27b", grader_model)

    first = snapshot_gpus()
    time.sleep(2)
    second = snapshot_gpus()
    free_gpus = select_free_gpus(first, second)
    layout = allocate_probe_gpus(free_gpus, mode=args.mode)
    atomic_write_json(run_dir / "gpu_layout.json", layout)

    token = secrets.token_urlsafe(32)
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)
    ports = pick_free_ports([19401 + i for i in range(1 + len(layout["student_gpus"]))])
    judge_port, student_ports = ports[0], ports[1:]
    procs: list[tuple[str, subprocess.Popen]] = []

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
            s_cmd = [
                sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(student_model),
                "--served-model-name", "student-local",
                "--host", "127.0.0.1", "--port", str(port),
                "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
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

        judge_url = f"http://127.0.0.1:{judge_port}/v1"
        student_urls = [f"http://127.0.0.1:{p}/v1" for p in student_ports]

        probe_a_summary: Optional[dict[str, Any]] = None
        probe_b_summary: Optional[dict[str, Any]] = None
        total_calls = 0
        total_failures = 0

        if args.mode in ("probe_a", "pipeline"):
            pa_by_cond = asyncio.run(
                _run_probe_a_async(
                    problems=qualified_probs,
                    schemas=schemas,
                    ref_solutions=ref_solutions,
                    author_lookup=author_lookup,
                    student_urls=student_urls,
                    judge_url=judge_url,
                    api_key=token,
                    ckpt_path=run_dir / "probe_a_records.jsonl",
                )
            )
            pa_calls = 0
            pa_failures = 0
            for rs in pa_by_cond.values():
                for r in rs:
                    pa_calls += int(r.get("student_calls", 0))
                    pa_failures += int(r.get("student_failed", 0)) + int(r.get("grader_tech_failed", 0))
            total_calls += pa_calls
            total_failures += pa_failures
            probe_a_summary = evaluate_probe_a_decision(
                pa_by_cond,
                t038_c3_records=t038_c3,
                qualified_source_ids=qualified_ids,
                total_dev_problems=len(val_problems),
                seed_verified_problems=len(ref_solutions),
                seed=args.seed,
                draws=args.bootstrap_draws,
            )
            probe_a_summary["calls"] = pa_calls
            probe_a_summary["failures"] = pa_failures
            probe_a_summary["tech_fail_rate"] = (pa_failures / pa_calls) if pa_calls > 0 else 0.0
            atomic_write_json(run_dir / "probe_a_summary.json", probe_a_summary)

        tech_fail_rate_a = (total_failures / total_calls) if total_calls > 0 else 0.0
        run_b = (tech_fail_rate_a <= 0.01) and (
            args.mode == "probe_b"
            or (
                args.mode == "pipeline"
                and (args.force_probe_b or (probe_a_summary and probe_a_summary["probe_a_passed"]))
            )
        )
        if run_b:
            from transformers import AutoTokenizer

            tok_27b = AutoTokenizer.from_pretrained(str(grader_model), trust_remote_code=False)
            pb_by_cond = asyncio.run(
                _run_probe_b_async(
                    problems=qualified_probs,
                    schemas=schemas,
                    author_lookup=author_lookup,
                    student_urls=student_urls,
                    judge_url=judge_url,
                    api_key=token,
                    ckpt_path=run_dir / "probe_b_records.jsonl",
                    transcripts_dir=run_dir / "transcripts",
                    tokenizer=tok_27b,
                    conditions=PROBE_B_CONDITIONS,
                    dialogues_per_problem=args.dialogues_per_problem,
                )
            )
            pb_calls, pb_failures = _count_dialogue_probe_calls_and_failures(pb_by_cond)
            total_calls += pb_calls
            total_failures += pb_failures
            probe_b_summary = summarize_probe_b_results(
                pb_by_cond,
                t038_c3_records=t038_c3,
                t038_c8_records=t038_c8,
                seed=args.seed,
                draws=args.bootstrap_draws,
            )
            probe_b_summary["calls"] = pb_calls
            probe_b_summary["failures"] = pb_failures
            probe_b_summary["tech_fail_rate"] = (pb_failures / pb_calls) if pb_calls > 0 else 0.0
            probe_b_summary["transcript_stats"] = collect_transcript_stats(run_dir / "transcripts")
            atomic_write_json(run_dir / "probe_b_summary.json", probe_b_summary)

        probe_c_smoke_summary: Optional[dict[str, Any]] = None
        probe_c_summary: Optional[dict[str, Any]] = None
        if args.mode == "probe_c":
            from transformers import AutoTokenizer

            tok_27b = AutoTokenizer.from_pretrained(str(grader_model), trust_remote_code=False)
            if args.probe_c_smoke_problems > 0 and rescored_smoke_ok is None:
                smoke_probs = qualified_probs[: args.probe_c_smoke_problems]
                smoke_ids = {str(p["source_id"]) for p in smoke_probs}
                smoke_dir = run_dir / "smoke"
                smoke_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                smoke_by_cond = asyncio.run(
                    _run_probe_b_async(
                        problems=smoke_probs,
                        schemas={},
                        author_lookup=author_lookup,
                        student_urls=student_urls,
                        judge_url=judge_url,
                        api_key=token,
                        ckpt_path=smoke_dir / "probe_c_smoke_records.jsonl",
                        transcripts_dir=smoke_dir / "transcripts",
                        tokenizer=tok_27b,
                        conditions=PROBE_C_CONDITIONS,
                        dialogues_per_problem=1,
                    )
                )
                probe_c_smoke_summary, sm_calls, sm_failures, smoke_ok = _finalize_probe_c_smoke(
                    smoke_by_cond,
                    smoke_dir=smoke_dir,
                    smoke_ids=smoke_ids,
                    t038_c3=t038_c3,
                    t038_c8=t038_c8,
                    min_sw_wrapup=args.probe_c_min_sw_wrapup,
                    seed=args.seed,
                    draws=args.bootstrap_draws,
                )
                total_calls += sm_calls
                total_failures += sm_failures
                if not smoke_ok:
                    print("status: T042_PROBE_C_SMOKE_STOPPED")
                    print("rc: 2")
                    print(f"calls: {total_calls}")
                    print(f"failures: {total_failures}")
                    return 2

            full_dir = run_dir / "full"
            full_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            pc_by_cond = asyncio.run(
                _run_probe_b_async(
                    problems=qualified_probs,
                    schemas={},
                    author_lookup=author_lookup,
                    student_urls=student_urls,
                    judge_url=judge_url,
                    api_key=token,
                    ckpt_path=full_dir / "probe_c_records.jsonl",
                    transcripts_dir=full_dir / "transcripts",
                    tokenizer=tok_27b,
                    conditions=PROBE_C_CONDITIONS,
                    dialogues_per_problem=args.dialogues_per_problem,
                )
            )
            pc_calls, pc_failures = _count_dialogue_probe_calls_and_failures(pc_by_cond)
            total_calls += pc_calls
            total_failures += pc_failures
            probe_c_summary = summarize_probe_c_results(
                pc_by_cond,
                t038_c3_records=t038_c3,
                t038_c8_records=t038_c8,
                seed=args.seed,
                draws=args.bootstrap_draws,
            )
            probe_c_summary["calls"] = pc_calls
            probe_c_summary["failures"] = pc_failures
            probe_c_summary["tech_fail_rate"] = (pc_failures / pc_calls) if pc_calls > 0 else 0.0
            probe_c_summary["transcript_stats"] = collect_transcript_stats(full_dir / "transcripts")
            atomic_write_json(full_dir / "probe_c_summary.json", probe_c_summary)

        pa4_summary: Optional[dict[str, Any]] = None
        if args.mode == "pa4" and pa4_ctx is not None:
            prob_by_sid = pa4_ctx["prob_by_sid"]
            pa4_items = pa4_ctx["items"]
            pc_by_c = pa4_ctx["pc_by_c"]
            pa3_recs = pa4_ctx["pa3_recs"]
            if args.pa4_smoke_problems > 0:
                smoke_probs = qualified_probs[: args.pa4_smoke_problems]
                smoke_ids = {str(p["source_id"]) for p in smoke_probs}
                smoke_items = [it for it in pa4_items if str(it["source_id"]) in smoke_ids]
                smoke_audit = audit_pa4_context_isolation(
                    smoke_items, prob_by_sid=prob_by_sid, probe_c_transcripts_by_key=pa4_ctx["pc_tx"]
                )
                smoke_dir = run_dir / "smoke"
                smoke_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                sm_by_cond = asyncio.run(
                    _run_pa4_async(
                        items=smoke_items,
                        prob_by_sid=prob_by_sid,
                        author_lookup=author_lookup,
                        student_urls=student_urls,
                        judge_url=judge_url,
                        api_key=token,
                        ckpt_path=smoke_dir / "pa4_smoke_records.jsonl",
                    )
                )
                sm_calls, sm_failures = _count_posttest_calls_and_failures(sm_by_cond)
                total_calls += sm_calls
                total_failures += sm_failures
                sm_fail_rate = (sm_failures / sm_calls) if sm_calls > 0 else 0.0
                sm_ok = (sm_fail_rate <= 0.01) and (smoke_audit["violations"] == 0)
                pa4_smoke_summary = summarize_pa4_results(
                    sm_by_cond,
                    probe_c_records_by_cond=pc_by_c,
                    t038_c3_records=[r for r in t038_c3 if str(r.get("source_id")) in smoke_ids],
                    probe_a_pa3_records=[r for r in pa3_recs if str(r.get("source_id")) in smoke_ids],
                    seed=args.seed,
                    draws=min(1000, args.bootstrap_draws),
                )
                pa4_smoke_summary["calls"] = sm_calls
                pa4_smoke_summary["failures"] = sm_failures
                pa4_smoke_summary["tech_fail_rate"] = sm_fail_rate
                pa4_smoke_summary["context_audit"] = smoke_audit
                pa4_smoke_summary["smoke_passed"] = sm_ok
                atomic_write_json(smoke_dir / "pa4_smoke_summary.json", pa4_smoke_summary)
                print(f"pa4_smoke_passed: {sm_ok}", flush=True)
                print(f"pa4_smoke_calls: {sm_calls}", flush=True)
                print(f"pa4_smoke_failures: {sm_failures}", flush=True)
                print(f"pa4_smoke_context_violations: {smoke_audit['violations']}", flush=True)
                if not sm_ok:
                    print("status: T042_PA4_SMOKE_STOPPED")
                    print("rc: 2")
                    print(f"calls: {total_calls}")
                    print(f"failures: {total_failures}")
                    return 2

            full_dir = run_dir / "full"
            full_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            full_by_cond = asyncio.run(
                _run_pa4_async(
                    items=pa4_items,
                    prob_by_sid=prob_by_sid,
                    author_lookup=author_lookup,
                    student_urls=student_urls,
                    judge_url=judge_url,
                    api_key=token,
                    ckpt_path=full_dir / "pa4_records.jsonl",
                )
            )
            full_calls, full_failures = _count_posttest_calls_and_failures(full_by_cond)
            total_calls += full_calls
            total_failures += full_failures
            pa4_summary = summarize_pa4_results(
                full_by_cond,
                probe_c_records_by_cond=pc_by_c,
                t038_c3_records=t038_c3,
                probe_a_pa3_records=pa3_recs,
                seed=args.seed,
                draws=args.bootstrap_draws,
            )
            pa4_summary["calls"] = full_calls
            pa4_summary["failures"] = full_failures
            pa4_summary["tech_fail_rate"] = (full_failures / full_calls) if full_calls > 0 else 0.0
            pa4_summary["extraction_stats"] = pa4_ctx["extract_stats"]
            pa4_summary["context_audit"] = pa4_ctx["audit"]
            pa4_summary["cpu_sw_c7_and_late_summary"] = pa4_ctx["cpu_c7_res"]
            atomic_write_json(full_dir / "pa4_summary.json", pa4_summary)

        sw2_pa7_summary: Optional[dict[str, Any]] = None
        if args.mode == "sw2_pa7" and sw2_pa7_ctx is not None:
            from transformers import AutoTokenizer

            tok_27b = AutoTokenizer.from_pretrained(str(grader_model), trust_remote_code=False)
            prob_by_sid = sw2_pa7_ctx["prob_by_sid"]
            pc_by_c = sw2_pa7_ctx["pc_by_c"]
            pa7_items = sw2_pa7_ctx["pa7_items"]
            t038_c7 = sw2_pa7_ctx["t038_c7"]
            pa3_recs = sw2_pa7_ctx["pa3_recs"]

            if args.sw2_smoke_problems > 0:
                smoke_probs = select_sw2_smoke_problems(
                    qualified_probs,
                    sw_records=pc_by_c["SW"],
                    pa7_items=pa7_items,
                    count=args.sw2_smoke_problems,
                )
                smoke_ids = {str(p["source_id"]) for p in smoke_probs}
                smoke_pa7_items = [it for it in pa7_items if str(it["source_id"]) in smoke_ids]
                smoke_dir = run_dir / "smoke"
                smoke_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                sm_sw2_by_cond = asyncio.run(
                    _run_probe_b_async(
                        problems=smoke_probs,
                        schemas={},
                        author_lookup=author_lookup,
                        student_urls=student_urls,
                        judge_url=judge_url,
                        api_key=token,
                        ckpt_path=smoke_dir / "sw2_smoke_records.jsonl",
                        transcripts_dir=smoke_dir / "transcripts",
                        tokenizer=tok_27b,
                        conditions=SW2_CONDITIONS,
                        dialogues_per_problem=1,
                    )
                )
                sm_pa7_by_cond = asyncio.run(
                    _run_pa7_async(
                        items=smoke_pa7_items,
                        prob_by_sid=prob_by_sid,
                        author_lookup=author_lookup,
                        student_urls=student_urls,
                        judge_url=judge_url,
                        api_key=token,
                        ckpt_path=smoke_dir / "pa7_smoke_records.jsonl",
                    )
                )
                sm_d_calls, sm_d_fails = _count_dialogue_probe_calls_and_failures(sm_sw2_by_cond)
                sm_p_calls, sm_p_fails = _count_posttest_calls_and_failures(sm_pa7_by_cond)
                sm_calls = sm_d_calls + sm_p_calls
                sm_failures = sm_d_fails + sm_p_fails
                total_calls += sm_calls
                total_failures += sm_failures
                sm_fail_rate = (sm_failures / sm_calls) if sm_calls > 0 else 0.0

                sm_pa7_audit = audit_pa7_context_isolation(
                    smoke_pa7_items,
                    prob_by_sid=prob_by_sid,
                    probe_c_transcripts_by_key=sw2_pa7_ctx["pc_tx"],
                    ref_solutions_by_sid=sw2_pa7_ctx["ref_solutions_by_sid"],
                )
                sm_sum = summarize_sw2_pa7_results(
                    sw2_records=sm_sw2_by_cond.get("SW-2", ()),
                    pa7_records=sm_pa7_by_cond.get("PA-7", ()),
                    probe_c_records_by_cond={
                        "SW": [r for r in pc_by_c["SW"] if str(r.get("source_id")) in smoke_ids],
                        "S0": [r for r in pc_by_c["S0"] if str(r.get("source_id")) in smoke_ids],
                    },
                    t038_c3_records=[r for r in t038_c3 if str(r.get("source_id")) in smoke_ids],
                    t038_c7_records=[r for r in t038_c7 if str(r.get("source_id")) in smoke_ids],
                    probe_a_pa3_records=[r for r in pa3_recs if str(r.get("source_id")) in smoke_ids],
                    seed=args.seed,
                    draws=min(1000, args.bootstrap_draws),
                )
                le6_b = sm_sum["sw2_turn_bucket_feedback_and_rewrite"]["le_6"]
                n_le6 = int(le6_b["n_dialogues"])
                rewrote_le6 = int(le6_b["rewrote_any_count"])
                marker_leaks = int(sm_sum["sw2_student_turn_marker_leaks"])
                sm_ok = (
                    (sm_fail_rate <= 0.01)
                    and (marker_leaks == 0)
                    and (sm_pa7_audit["violations"] == 0)
                    and (n_le6 > 0 and (rewrote_le6 / n_le6) >= 0.5)
                )
                sm_sum["calls"] = sm_calls
                sm_sum["failures"] = sm_failures
                sm_sum["tech_fail_rate"] = sm_fail_rate
                sm_sum["pa7_context_audit"] = sm_pa7_audit
                sm_sum["smoke_passed"] = sm_ok
                sm_sum["transcript_stats"] = collect_transcript_stats(smoke_dir / "transcripts")
                atomic_write_json(smoke_dir / "sw2_pa7_smoke_summary.json", sm_sum)
                print(f"sw2_pa7_smoke_passed: {sm_ok}", flush=True)
                print(f"sw2_pa7_smoke_calls: {sm_calls}", flush=True)
                print(f"sw2_pa7_smoke_failures: {sm_failures}", flush=True)
                print(f"sw2_smoke_le6_rewrote: {rewrote_le6}/{n_le6}", flush=True)
                print(f"sw2_smoke_turn_marker_leaks: {marker_leaks}", flush=True)
                print(f"pa7_smoke_context_violations: {sm_pa7_audit['violations']}", flush=True)
                if not sm_ok:
                    print("status: T042_SW2_PA7_SMOKE_STOPPED")
                    print("rc: 2")
                    print(f"calls: {total_calls}")
                    print(f"failures: {total_failures}")
                    return 2

            full_dir = run_dir / "full"
            full_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            full_sw2_by_cond = asyncio.run(
                _run_probe_b_async(
                    problems=qualified_probs,
                    schemas={},
                    author_lookup=author_lookup,
                    student_urls=student_urls,
                    judge_url=judge_url,
                    api_key=token,
                    ckpt_path=full_dir / "sw2_records.jsonl",
                    transcripts_dir=full_dir / "transcripts",
                    tokenizer=tok_27b,
                    conditions=SW2_CONDITIONS,
                    dialogues_per_problem=args.dialogues_per_problem,
                )
            )
            full_pa7_by_cond = asyncio.run(
                _run_pa7_async(
                    items=pa7_items,
                    prob_by_sid=prob_by_sid,
                    author_lookup=author_lookup,
                    student_urls=student_urls,
                    judge_url=judge_url,
                    api_key=token,
                    ckpt_path=full_dir / "pa7_records.jsonl",
                )
            )
            full_d_calls, full_d_fails = _count_dialogue_probe_calls_and_failures(full_sw2_by_cond)
            full_p_calls, full_p_fails = _count_posttest_calls_and_failures(full_pa7_by_cond)
            full_calls = full_d_calls + full_p_calls
            full_failures = full_d_fails + full_p_fails
            total_calls += full_calls
            total_failures += full_failures

            sw2_pa7_summary = summarize_sw2_pa7_results(
                sw2_records=full_sw2_by_cond.get("SW-2", ()),
                pa7_records=full_pa7_by_cond.get("PA-7", ()),
                probe_c_records_by_cond=pc_by_c,
                t038_c3_records=t038_c3,
                t038_c7_records=t038_c7,
                probe_a_pa3_records=pa3_recs,
                seed=args.seed,
                draws=args.bootstrap_draws,
            )
            sw2_pa7_summary["calls"] = full_calls
            sw2_pa7_summary["failures"] = full_failures
            sw2_pa7_summary["tech_fail_rate"] = (full_failures / full_calls) if full_calls > 0 else 0.0
            sw2_pa7_summary["pa7_coverage_stats"] = sw2_pa7_ctx["pa7_stats"]
            sw2_pa7_summary["pa7_context_audit"] = sw2_pa7_ctx["pa7_audit"]
            sw2_pa7_summary["transcript_stats"] = collect_transcript_stats(full_dir / "transcripts")
            atomic_write_json(full_dir / "sw2_pa7_summary.json", sw2_pa7_summary)

        overall_fail_rate = (total_failures / total_calls) if total_calls > 0 else 0.0
        rc = 2 if overall_fail_rate > 0.01 else 0
        if sw2_pa7_summary and int(sw2_pa7_summary["sw2_student_turn_marker_leaks"]) > 0:
            rc = 2
        status = f"T042_{args.mode.upper()}_DONE"
        if rc != 0:
            status = (
                "T042_SW2_TURN_MARKER_LEAK"
                if (sw2_pa7_summary and int(sw2_pa7_summary["sw2_student_turn_marker_leaks"]) > 0)
                else "T042_TECH_FAIL_OVER_1PCT"
            )
        elif args.mode == "pipeline" and not run_b:
            status = "T042_STOPPED_AT_PROBE_A_NOT_PASSED"
        print(f"status: {status}")
        print(f"rc: {rc}")
        print(f"calls: {total_calls}")
        print(f"failures: {total_failures}")
        if probe_a_summary:
            print(f"probe_a_passed: {probe_a_summary['probe_a_passed']}")
        if probe_b_summary:
            print(f"probe_b_passed: {probe_b_summary['probe_b_passed']}")
        if probe_c_summary:
            print(f"probe_c_passed: {probe_c_summary['probe_c_passed']}")
        if pa4_summary:
            interp = pa4_summary["interpretation"]
            print(f"pa4_context_violations: {pa4_summary['context_audit']['violations']}")
            print(f"pa4_hyp_a_dilution_all_written: {interp['hyp_a_dilution_all_written_dialogue_weighted']}")
            print(f"pa4_hyp_a_dilution_both_gates: {interp['hyp_a_dilution_both_gates_dialogue_weighted']}")
            print(f"pa4_hyp_b_author_effect: {interp['hyp_b_author_effect_problem_equal']}")
            print(f"pa0_bias_detected: {interp['pa0_bias_detected']}")
        if sw2_pa7_summary:
            print(f"sw2_primary_passed: {sw2_pa7_summary['sw2_primary_gate']['passed']}")
            print(f"sw2_student_turn_marker_leaks: {sw2_pa7_summary['sw2_student_turn_marker_leaks']}")
            print(f"pa7_context_violations: {sw2_pa7_summary['pa7_context_audit']['violations']}")
            print(f"pa7_segments: {sw2_pa7_summary['pa7_coverage_stats']['pa7_segments']}")
            print(f"pa7_problems: {sw2_pa7_summary['pa7_coverage_stats']['pa7_problems']}")
        return rc
    finally:
        _cleanup_processes(procs)


if __name__ == "__main__":
    sys.exit(main())
