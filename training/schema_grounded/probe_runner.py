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
PROBE_B_CONDITIONS: tuple[str, ...] = ("S0", "S1")
PROBE_C_CONDITIONS: tuple[str, ...] = ("SW", "S0")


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
) -> tuple[str, list[dict[str, str]]]:
    """Build (student_system_problem, transcript) for PA-1 / PA-2 / PA-3.

    Guarantees:
      - PA-1: ONLY the 3 de-numbered Schema fields (no source_problem, no solution,
        no key_milestones, no answer).
      - PA-2: source_problem + ONLY the 3 de-numbered Schema fields (no solution,
        no key_milestones, no answer).
      - PA-3: source_problem + reference_solution ONLY (no Schema fields).
    """
    cid = condition_id.strip().upper()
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
    raise ValueError(f"Unknown Probe A condition_id={condition_id!r}")


def build_probe_a_final_messages(
    condition_id: str,
    *,
    source_problem: str,
    transfer_problem: str,
    schema: Optional[Mapping[str, Any]] = None,
    reference_solution: Optional[str] = None,
) -> list[dict[str, str]]:
    """Build exact student-view chat messages for Probe A using author's template."""
    from eduardo.metrics import correctness as author_correctness

    sys_prob, transcript = build_probe_a_student_context(
        condition_id,
        source_problem=source_problem,
        schema=schema,
        reference_solution=reference_solution,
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
    if cid == "SW":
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
) -> bool:
    """Check whether post-wrapup student text is a genuine worked solution vs trivial ack."""
    combined = "\n".join(str(t or "").strip() for t in texts if str(t or "").strip())
    if not combined:
        return False
    has_math_substance = (
        any(ch.isdigit() for ch in combined)
        or "=" in combined
        or "\\boxed" in combined
        or len(combined.split()) >= 12
    )
    if not has_math_substance:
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
    """Compute wrap-up turn, source attribution, trigger flag, and SW worked-solution checks."""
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
    if cid == "SW":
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
    return {
        "wrapup_tutor_turn": wrapup_turn,
        "wrapup_turn_source": wrapup_source,
        "wrapup_triggered": wrapup_triggered,
        "wrapup_source_judge_yes": judge_yes,
        "wrapup_source_sw_keyword_hit": bool(cid == "SW" and kw_hit),
        "late_wrapup_after_turn8": late_wrapup,
        "student_wrote_worked_solution": sw_written,
        "student_worked_solution_answer_correct": sw_correct,
    }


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
            sol = str(row.get("ground_truth_solution") or row.get("solution") or "").strip()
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
        if cid == "SW":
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
    ap = argparse.ArgumentParser(description="T-042 Probe A / Probe B / Probe C runner (Pro 5000).")
    ap.add_argument("--mode", choices=("probe_a", "probe_b", "pipeline", "probe_c"), required=True)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--schemas-jsonl", type=Path, default=None)
    ap.add_argument("--ref-solutions-jsonl", type=Path, default=None)
    ap.add_argument("--t038-records-jsonl", type=Path, default=DEFAULT_T038_RECORDS_JSONL)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--num-problems", type=int, default=100)
    ap.add_argument("--dialogues-per-problem", type=int, default=4)
    ap.add_argument("--probe-c-smoke-problems", type=int, default=5)
    ap.add_argument("--probe-c-min-sw-wrapup", type=int, default=3)
    ap.add_argument("--probe-c-rescore-existing-smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--force-probe-b", action="store_true")
    ap.add_argument("--analyze-answer-overlap-only", action="store_true")
    ap.add_argument("--analyze-sw-worked-breakdown-only", action="store_true")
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
    if args.mode == "probe_c":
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

        overall_fail_rate = (total_failures / total_calls) if total_calls > 0 else 0.0
        rc = 2 if overall_fail_rate > 0.01 else 0
        status = f"T042_{args.mode.upper()}_DONE"
        if rc != 0:
            status = "T042_TECH_FAIL_OVER_1PCT"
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
        return rc
    finally:
        _cleanup_processes(procs)


if __name__ == "__main__":
    sys.exit(main())
