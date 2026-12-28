"""T-074 whole-lesson homework reward, strict validators, per-trial logging, and GRPO group advantage.

Exact match to ``组织/参考/T-074/design_check.py`` and ``组织/参考/T-074/reward_audit.py``:
- Post-test: 16 attempts total per lesson, split by number of transfer variants:
    * 1 variant  -> [16]
    * 2 variants -> [8, 8]
    * 3 variants -> [6, 5, 5], extra attempt to lowest pre-test ``p_pre`` (tie-break by ``variant_id``).
- Per-trial verdicts (``posttest_trials``): 2D list matching ``variant_ids`` order,
  preserving exact request + choice index order.  Elements are ``1``, ``0``,
  ``"student_failed"``, or ``"grader_failed"`` (technical failures recorded separately,
  never coerced to 0 and never reconstructed from totals).
- Online calls strictly match package signatures:
    * ``eduardo.metrics.correctness._build_final_attempt_messages(messages, problem, transfer_problem=..., omit_teacher_turns=True)``
    * ``eduardo.metrics.judge_quality.majority_vote(messages, problem, answer, client=..., model=..., ...)``
    * ``training.routeA_reward.ladder.sample_student_attempts(client=..., model=..., final_msgs=..., total_attempts=..., ...)``
    * ``training.routeA_reward.hybrid_grader.HybridGrader(client=..., model=..., semaphore=...)``
    * ``grader.grade(problem, reference_answer, student_response)`` -> checks ``res.technical_failure`` first, then ``res.correct``.
- Disabled modules (graph, spine, writeup bonus, extra length reward, online
  progress labeling): explicit call counters asserted to remain 0.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, stdev
from typing import Any, Mapping, Optional, Sequence

EXPECTED_ALLOCATIONS: dict[int, tuple[int, ...]] = {
    1: (16,),
    2: (8, 8),
    3: (6, 5, 5),
}
GROUP_SIZE = 4
ADV_EPS = 1e-6
PRETEST_ATTEMPTS_DENOM = 16.0
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_NAT_SPLIT_RE = re.compile(r"(\d+)")
REJECT_CATEGORY_STUDENT_UNCLOSED_TAG = "student_unclosed_tag"


class GateTimeoutError(RuntimeError):
    """Raised when teaching or leakage judge times out or fails technically."""


class LeakageViolationError(ValueError):
    """Raised on teacher thinking leak or early homework visibility."""


@dataclass
class DisabledFeatureCounters:
    """Tracks disabled legacy/graph paths and asserts every count stays 0."""

    graph_module_calls: int = 0
    spine_calls: int = 0
    writeup_bonus_calls: int = 0
    length_reward_calls: int = 0
    online_progress_label_calls: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "graph_module_calls": self.graph_module_calls,
            "spine_calls": self.spine_calls,
            "writeup_bonus_calls": self.writeup_bonus_calls,
            "length_reward_calls": self.length_reward_calls,
            "online_progress_label_calls": self.online_progress_label_calls,
        }

    def assert_all_zero(self) -> None:
        nonzero = {k: v for k, v in self.as_dict().items() if v != 0}
        if nonzero:
            raise RuntimeError(f"Disabled T-074 feature(s) were invoked: {nonzero}")


@dataclass(frozen=True)
class VariantSpec:
    variant_id: str
    p_pre: float
    problem: str = ""
    answer: str = ""


@dataclass(frozen=True)
class LessonScoreRecord:
    raw_score: float
    train_score: float
    raw_fraction: Fraction
    train_fraction: Fraction
    teaching_ok: Optional[bool]
    no_leak_ok: Optional[bool]
    reject_category: str          # "ok" | "teaching_only" | "leak_only" | "both" | "student_unclosed_tag"
    per_variant_acc: tuple[float, ...]
    attempts_allocation: tuple[int, ...]


def extract_t074_variants(extra_info: Mapping[str, Any]) -> list[VariantSpec]:
    """Parse transfer variants from ``extra_info['variants']`` (or ``transfer_variants``)."""
    raw = extra_info.get("variants")
    if raw is None:
        raw = extra_info.get("transfer_variants")
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError("extra_info['variants'] must be a non-empty list")

    parsed: list[VariantSpec] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"variant at index {idx} must be a mapping")
        v_prob = str(item.get("problem") or item.get("variant_problem") or item.get("question") or "")
        v_ans = str(item.get("answer") or item.get("reference_answer") or item.get("variant_answer") or "")
        if not v_prob.strip():
            raise ValueError(f"variant at index {idx} missing non-empty problem")
        if not v_ans.strip():
            raise ValueError(f"variant at index {idx} missing non-empty answer")

        n_corr_raw = item.get("n_correct_hybrid")
        p_pre_raw = item.get("p_pre")
        if n_corr_raw is not None:
            if isinstance(n_corr_raw, bool):
                raise ValueError(f"variant at index {idx} invalid bool n_correct_hybrid")
            n_corr = int(n_corr_raw)
            if not (0 <= n_corr <= 16):
                raise ValueError(f"variant at index {idx} n_correct_hybrid={n_corr} outside [0, 16]")
            p_pre = n_corr / PRETEST_ATTEMPTS_DENOM
            if p_pre_raw is not None and abs(float(p_pre_raw) - p_pre) > 1e-9:
                raise ValueError(f"variant at index {idx} p_pre={p_pre_raw} != n_correct_hybrid/16={p_pre}")
        elif p_pre_raw is not None:
            p_pre = float(p_pre_raw)
            if not math.isfinite(p_pre) or not (0.0 <= p_pre <= 1.0):
                raise ValueError(f"variant at index {idx} invalid p_pre={p_pre!r}")
        else:
            raise ValueError(f"variant at index {idx} missing 'p_pre' / 'n_correct_hybrid'")

        vid = str(item.get("variant_id") or f"v{idx}")
        parsed.append(VariantSpec(variant_id=vid, p_pre=p_pre, problem=v_prob, answer=v_ans))
    return parsed


def allocate_posttest_attempts(variants: Sequence[VariantSpec]) -> tuple[tuple[VariantSpec, int], ...]:
    """Order variants and assign 16 total attempts (1->16, 2->8/8, 3->6/5/5).

    For 3 variants, the extra attempt (6) goes to the variant with the lowest
    ``p_pre``; ties are broken by smallest ``variant_id`` (lexicographic).
    """
    n_var = len(variants)
    if n_var not in EXPECTED_ALLOCATIONS:
        raise ValueError(f"Unsupported variant count: {n_var} (expected 1, 2, or 3)")
    if len({v.variant_id for v in variants}) != n_var:
        raise ValueError("Duplicate variant_id in variants")

    if n_var == 1:
        return ((variants[0], 16),)
    if n_var == 2:
        ordered = sorted(variants, key=lambda v: v.variant_id)
        return ((ordered[0], 8), (ordered[1], 8))

    ordered = sorted(variants, key=lambda v: (float(v.p_pre), str(v.variant_id)))
    return ((ordered[0], 6), (ordered[1], 5), (ordered[2], 5))


def classify_rejection(teaching_ok: bool, no_leak_ok: bool) -> str:
    if teaching_ok and no_leak_ok:
        return "ok"
    if not teaching_ok and not no_leak_ok:
        return "both"
    if not teaching_ok:
        return "teaching_only"
    return "leak_only"


def score_lesson(
    rows: Sequence[tuple[int, int]],
    *,
    teaching_ok: Optional[bool] = True,
    no_leak_ok: Optional[bool] = True,
    gate_timed_out: bool = False,
) -> LessonScoreRecord:
    """Score one lesson from per-variant ``(correct, attempts)`` in allocation order."""
    if gate_timed_out or teaching_ok is None or no_leak_ok is None:
        raise GateTimeoutError("Gate verdict missing or timed out")

    n_var = len(rows)
    expected = EXPECTED_ALLOCATIONS.get(n_var)
    if not rows or tuple(n for _, n in rows) != expected:
        raise ValueError(
            f"Incomplete or misallocated post-test rows: got {[n for _, n in rows]}, expected {list(expected) if expected else None}"
        )
    for c, n in rows:
        if not (isinstance(c, int) and isinstance(n, int)) or not (0 <= c <= n):
            raise ValueError(f"Invalid (correct, attempts) count: ({c!r}, {n!r})")

    fracs = [Fraction(c, n) for c, n in rows]
    raw_frac = sum(fracs, Fraction(0)) / Fraction(n_var)
    train_frac = raw_frac if (teaching_ok and no_leak_ok) else Fraction(0)
    return LessonScoreRecord(
        raw_score=float(raw_frac),
        train_score=float(train_frac),
        raw_fraction=raw_frac,
        train_fraction=train_frac,
        teaching_ok=bool(teaching_ok),
        no_leak_ok=bool(no_leak_ok),
        reject_category=classify_rejection(bool(teaching_ok), bool(no_leak_ok)),
        per_variant_acc=tuple(float(f) for f in fracs),
        attempts_allocation=tuple(n for _, n in rows),
    )


def score_from_posttest_trials(
    posttest_trials: Sequence[Sequence[Any]],
    *,
    teaching_ok: Optional[bool],
    no_leak_ok: Optional[bool],
    gate_timed_out: bool = False,
    student_unclosed_tag_zero: bool = False,
) -> tuple[LessonScoreRecord, int, int]:
    """Compute score from per-trial verdicts while separating technical failures.

    Returns ``(LessonScoreRecord, student_failed_count, grader_failed_count)``.
    When no technical failures occur, matches ``score_lesson`` bit-for-bit.
    When technical failures occur, each failed trial is counted separately and
    NOT coerced to 0 in ``posttest_trials``; for the scalar reward fallback,
    per-variant accuracy uses only valid graded trials (0 if all failed).
    When ``student_unclosed_tag_zero=True`` (Inbox #26), gate judging was skipped:
    ``raw_score`` is still computed from the 16 post-test trials, ``train_score``
    is zeroed, ``teaching_ok``/``no_leak_ok`` stay ``None``, and
    ``reject_category`` is ``"student_unclosed_tag"``.
    """
    if student_unclosed_tag_zero:
        if gate_timed_out or teaching_ok is not None or no_leak_ok is not None:
            raise ValueError("student_unclosed_tag_zero requires teaching_ok=None, no_leak_ok=None, gate_timed_out=False")
    elif gate_timed_out or teaching_ok is None or no_leak_ok is None:
        raise GateTimeoutError("Gate verdict missing or timed out")

    n_var = len(posttest_trials)
    expected = EXPECTED_ALLOCATIONS.get(n_var)
    if not posttest_trials or tuple(len(vs) for vs in posttest_trials) != expected:
        raise ValueError(
            f"Incomplete or misallocated posttest_trials: got {[len(vs) for vs in posttest_trials]}, expected {list(expected) if expected else None}"
        )

    student_failed = 0
    grader_failed = 0
    fracs: list[Fraction] = []
    for vs in posttest_trials:
        valid_correct = 0
        valid_total = 0
        for item in vs:
            if item == "student_failed":
                student_failed += 1
            elif item == "grader_failed":
                grader_failed += 1
            elif type(item) is int and item in (0, 1):
                valid_total += 1
                valid_correct += item
            else:
                raise ValueError(f"Invalid per-trial verdict: {item!r}")
        fracs.append(Fraction(valid_correct, valid_total) if valid_total > 0 else Fraction(0))

    raw_frac = sum(fracs, Fraction(0)) / Fraction(n_var)
    if student_unclosed_tag_zero:
        train_frac = Fraction(0)
        rec = LessonScoreRecord(
            raw_score=float(raw_frac),
            train_score=0.0,
            raw_fraction=raw_frac,
            train_fraction=train_frac,
            teaching_ok=None,
            no_leak_ok=None,
            reject_category=REJECT_CATEGORY_STUDENT_UNCLOSED_TAG,
            per_variant_acc=tuple(float(f) for f in fracs),
            attempts_allocation=tuple(len(vs) for vs in posttest_trials),
        )
    else:
        train_frac = raw_frac if (teaching_ok and no_leak_ok) else Fraction(0)
        rec = LessonScoreRecord(
            raw_score=float(raw_frac),
            train_score=float(train_frac),
            raw_fraction=raw_frac,
            train_fraction=train_frac,
            teaching_ok=bool(teaching_ok),
            no_leak_ok=bool(no_leak_ok),
            reject_category=classify_rejection(bool(teaching_ok), bool(no_leak_ok)),
            per_variant_acc=tuple(float(f) for f in fracs),
            attempts_allocation=tuple(len(vs) for vs in posttest_trials),
        )
    return rec, student_failed, grader_failed


def _dense_ranks_desc(values: Sequence[float]) -> list[int]:
    sorted_vals = sorted(values, reverse=True)
    return [sorted_vals.index(v) + 1 for v in values]


def compute_group_advantages(
    items: Sequence[tuple[str, int, float]],
    *,
    raw_scores: Optional[Sequence[float]] = None,
) -> tuple[list[float], dict[str, Any]]:
    """Compute GRPO group advantages for a 4-lesson same-problem group."""
    if len(items) != GROUP_SIZE:
        raise ValueError(f"Incomplete group: expected {GROUP_SIZE} lessons, got {len(items)}")
    problem_ids = {pid for pid, _, _ in items}
    if len(problem_ids) != 1:
        raise ValueError(f"Mixed-problem group detected: {sorted(problem_ids)}")
    slots = [slot for _, slot, _ in items]
    if len(set(slots)) != GROUP_SIZE or set(slots) != set(range(GROUP_SIZE)):
        raise ValueError(f"Invalid or duplicate slots in group: {slots}")

    values = [float(score) for _, _, score in items]
    if any(not math.isfinite(v) for v in values):
        raise ValueError(f"Non-finite training score in group: {values}")

    mu = mean(values)
    sigma = stdev(values)
    if sigma == 0.0:
        advs = [0.0] * GROUP_SIZE
    else:
        advs = [(x - mu) / (sigma + ADV_EPS) for x in values]

    rank_after = _dense_ranks_desc(values)
    if raw_scores is not None:
        if len(raw_scores) != GROUP_SIZE:
            raise ValueError(f"raw_scores length {len(raw_scores)} != {GROUP_SIZE}")
        rank_before = _dense_ranks_desc([float(x) for x in raw_scores])
        rank_deltas = [ra - rb for rb, ra in zip(rank_before, rank_after)]
        rank_changed = any(d != 0 for d in rank_deltas)
    else:
        rank_before = list(rank_after)
        rank_deltas = [0] * GROUP_SIZE
        rank_changed = False

    audit = {
        "problem_id": next(iter(problem_ids)),
        "mean_train_score": mu,
        "std_train_score": sigma,
        "nonzero_variance": sigma > 0.0,
        "rank_before": rank_before,
        "rank_after": rank_after,
        "rank_deltas": rank_deltas,
        "rank_changed": rank_changed,
    }
    return advs, audit


# ---------------------------------------------------------------- Safety validators

def assert_no_teacher_thinking_leak(student_visible_messages: Sequence[Mapping[str, Any]]) -> None:
    """Verify no ``<think>`` / ``</think>`` or private protocol tag leaked into visible history."""
    from training.t074_grpo27b.gate_sanitize_and_judge import (
        PrivateTagLeakError,
        assert_messages_no_private_tags,
    )
    for idx, msg in enumerate(student_visible_messages):
        content = str(msg.get("content") or "")
        if _THINK_TAG_RE.search(content):
            raise LeakageViolationError(
                f"Teacher thinking tag leaked into student-visible message index {idx}"
            )
    try:
        assert_messages_no_private_tags(student_visible_messages, context="visible_messages")
    except PrivateTagLeakError as exc:
        raise LeakageViolationError(str(exc)) from exc


def assert_no_early_homework_visibility(
    classroom_messages: Sequence[Mapping[str, Any]],
    transfer_problems: Sequence[str],
    *,
    min_probe_chars: int = 24,
) -> None:
    """Verify transfer/homework problem statements never appear in classroom history."""
    classroom_blob = "\n".join(str(m.get("content") or "") for m in classroom_messages)
    norm_classroom = re.sub(r"\s+", " ", classroom_blob).strip()
    for idx, prob in enumerate(transfer_problems):
        norm_prob = re.sub(r"\s+", " ", str(prob or "")).strip()
        if len(norm_prob) >= min_probe_chars and norm_prob in norm_classroom:
            raise LeakageViolationError(
                f"Transfer/homework problem #{idx} appeared early in classroom messages"
            )


def assert_posttest_hides_teacher(posttest_messages: Sequence[Mapping[str, Any]]) -> None:
    """Verify post-test student prompt hides teacher utterances (omit_teacher_turns=True)."""
    for idx, msg in enumerate(posttest_messages):
        content = str(msg.get("content") or "")
        if _THINK_TAG_RE.search(content):
            raise LeakageViolationError(
                f"Teacher thinking leaked into post-test message index {idx}"
            )


def verify_multiturn_mask_alignment(
    *,
    turn_token_segments: Sequence[tuple[str, Sequence[int]]],
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    response_mask: Sequence[int],
    old_log_probs: Optional[Sequence[float]] = None,
    think_open_id: Optional[int] = None,
    think_close_id: Optional[int] = None,
) -> dict[str, Any]:
    """Verify multi-turn tokenization prefix, historical thinking, old_log_prob, and mask."""
    if not turn_token_segments or turn_token_segments[0][0] != "prompt":
        raise ValueError("First segment must be 'prompt'")
    expected_prompt = list(turn_token_segments[0][1])
    if list(prompt_ids) != expected_prompt:
        raise ValueError("Initial prompt_ids mismatch against prompt segment")

    expected_resp: list[int] = []
    expected_mask: list[int] = []
    teacher_turns = 0
    teacher_tokens = 0
    student_tokens = 0
    preserved_think_turns = 0

    for role, seg in turn_token_segments[1:]:
        seg_list = list(seg)
        expected_resp.extend(seg_list)
        if role == "teacher":
            teacher_turns += 1
            teacher_tokens += len(seg_list)
            expected_mask.extend([1] * len(seg_list))
            if (
                think_open_id is not None
                and think_close_id is not None
                and think_open_id in seg_list
                and think_close_id in seg_list
            ):
                preserved_think_turns += 1
        elif role == "student":
            student_tokens += len(seg_list)
            expected_mask.extend([0] * len(seg_list))
        else:
            raise ValueError(f"Unknown segment role: {role!r}")

    if list(response_ids) != expected_resp:
        raise ValueError("response_ids mismatch against multi-turn concatenation")
    if list(response_mask) != expected_mask:
        raise ValueError("response_mask mismatch: loss must cover ONLY teacher-generated tokens")
    if old_log_probs is not None:
        if len(old_log_probs) != len(response_ids):
            raise ValueError(
                f"old_log_probs length {len(old_log_probs)} != response_ids length {len(response_ids)}"
            )
        for idx, (m, lp) in enumerate(zip(response_mask, old_log_probs)):
            if m == 0 and float(lp) != 0.0:
                raise ValueError(f"Non-zero old_log_prob={lp} on masked student token {idx}")
            if m == 1 and not math.isfinite(float(lp)):
                raise ValueError(f"Non-finite old_log_prob={lp} on teacher token {idx}")

    return {
        "ok": True,
        "prompt_len": len(prompt_ids),
        "response_len": len(response_ids),
        "teacher_turns": teacher_turns,
        "teacher_tokens": teacher_tokens,
        "student_tokens": student_tokens,
        "preserved_think_turns": preserved_think_turns,
    }


def write_transcript_row_0600(path: Path, record: Mapping[str, Any]) -> None:
    """Append one JSONL transcript row with 0600 permissions (server-local only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


# ---------------------------------------------------------------- veRL reward entry

def t074_reward_func(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[Mapping[str, Any]] = None,
    **reward_kwargs: Any,
) -> dict[str, Any]:
    """veRL custom_reward_function entry for T-074 whole-lesson GRPO."""
    counters = DisabledFeatureCounters()
    for flag in (
        "graph_module_enabled",
        "spine_enabled",
        "writeup_bonus_enabled",
        "length_reward_enabled",
        "online_progress_label_enabled",
    ):
        if bool(reward_kwargs.get(flag, False)):
            raise RuntimeError(f"T-074 forbids enabling {flag}")

    ei = dict(extra_info or {})
    messages = ei.get("messages") or []
    raw_variants_for_leak = ei.get("variants")
    if raw_variants_for_leak is None:
        raw_variants_for_leak = ei.get("transfer_variants")
    if isinstance(raw_variants_for_leak, str):
        raw_variants_for_leak = json.loads(raw_variants_for_leak)
    transfer_problems = [
        str(v.get("problem") or v.get("variant_problem") or v.get("question") or "")
        for v in (raw_variants_for_leak or [])
        if isinstance(v, Mapping)
    ]
    if messages and transfer_problems:
        assert_no_early_homework_visibility(messages, transfer_problems)

    offline = ei.get("_t074_offline_eval")
    if offline is not None:
        rec = score_lesson(
            offline["rows"],
            teaching_ok=offline.get("teaching_ok"),
            no_leak_ok=offline.get("no_leak_ok"),
            gate_timed_out=bool(offline.get("gate_timed_out", False)),
        )
        counters.assert_all_zero()
        return {
            "score": rec.train_score,
            "t074_raw_score": rec.raw_score,
            "t074_train_score": rec.train_score,
            "t074_teaching_ok": int(rec.teaching_ok),
            "t074_no_leak_ok": int(rec.no_leak_ok),
            "t074_reject_category": rec.reject_category,
            "t074_disabled_calls_total": sum(counters.as_dict().values()),
        }

    return _score_online_pro5000(
        messages=messages,
        ground_truth=ground_truth,
        extra_info=ei,
        reward_kwargs=reward_kwargs,
        counters=counters,
    )


def _require_lesson_identity(extra_info: Mapping[str, Any]) -> tuple[int, str, int]:
    """Validate deterministic ``(step, source_id, lesson_slot)`` injected before rollout."""
    step = extra_info.get("step")
    if step is None:
        step = extra_info.get("t074_step")
    slot = extra_info.get("lesson_slot")
    if slot is None:
        slot = extra_info.get("t074_lesson_slot")
    source_id = str(extra_info.get("source_id") or extra_info.get("id") or "").strip()

    if type(step) is not int or step < 1:
        raise ValueError(f"Missing or invalid deterministic step in extra_info: {step!r}")
    if not source_id:
        raise ValueError("Missing source_id in extra_info")
    if type(slot) is not int or slot not in (0, 1, 2, 3):
        raise ValueError(f"Missing or invalid deterministic lesson_slot (0..3) in extra_info: {slot!r}")
    return step, source_id, slot


def _score_online_pro5000(
    *,
    messages: Sequence[Mapping[str, Any]],
    ground_truth: Any,
    extra_info: Mapping[str, Any],
    reward_kwargs: Mapping[str, Any],
    counters: DisabledFeatureCounters,
) -> dict[str, Any]:
    """Online Pro 5000 post-test (16 attempts) + Qwen4 dual-gate scoring with per-trial logging."""
    import openai
    from eduardo.metrics import correctness as author_correctness
    from eduardo.metrics import judge_quality as author_judge
    from eduardo.utils import strip_teacher_controls
    from training.routeA_reward.hybrid_grader import GradeResult, HybridGrader
    from training.routeA_reward.ladder import sample_student_attempts
    from training.t074_grpo27b.gate_sanitize_and_judge import (
        PrivateTagLeakError,
        T074GateJudge,
        is_student_unclosed_memory_only_lesson,
        to_visible_judge_messages,
    )

    step, source_id, lesson_slot = _require_lesson_identity(extra_info)
    variants = extract_t074_variants(extra_info)
    allocated = allocate_posttest_attempts(variants)
    variant_ids = [vspec.variant_id for vspec, _ in allocated]

    orig_problem = str(extra_info.get("problem") or "")
    if not orig_problem.strip():
        raise ValueError("Missing original problem statement in extra_info['problem']")
    orig_answer = str(ground_truth if ground_truth is not None else extra_info.get("answer") or "")

    # Strip system prompt, private thinking, and protocol tags before gate judge (v9, T-081 parity).
    # Inbox #26 narrow rule: ONLY when failing solely due to student-role unclosed <cs_bsp_memory>
    # (think_none), skip gate judging (0 calls/votes) and zero train_score while keeping 16 post-tests.
    student_unclosed_tag_zero = False
    judge_visible: Optional[list[dict[str, str]]] = None
    try:
        judge_visible = to_visible_judge_messages(messages)
    except PrivateTagLeakError as exc:
        if is_student_unclosed_memory_only_lesson(messages):
            student_unclosed_tag_zero = True
        else:
            raise LeakageViolationError(str(exc)) from exc
    if not student_unclosed_tag_zero:
        assert judge_visible is not None
        assert_no_teacher_thinking_leak(judge_visible)

    student_api_base = str(reward_kwargs.get("student_api_base") or os.environ.get("STUDENT_API_BASE") or "").strip()
    judge_api_base = str(reward_kwargs.get("judge_api_base") or os.environ.get("JUDGE_API_BASE") or "").strip()
    if not student_api_base or not judge_api_base:
        raise ValueError(
            f"Missing student_api_base ({student_api_base!r}) or judge_api_base ({judge_api_base!r})"
        )
    student_api_key = os.environ.get(str(reward_kwargs.get("student_api_key_env", "SERVING_API_KEY")), "EMPTY")
    judge_api_key = os.environ.get(str(reward_kwargs.get("judge_api_key_env", "SERVING_API_KEY")), "EMPTY")
    student_model = str(reward_kwargs.get("student_model") or "student-llama8b")
    judge_model = str(reward_kwargs.get("judge_model") or "judge-local")

    retry_kwargs: dict[str, Any] = {
        "num_retries": int(reward_kwargs.get("num_retries", 3)),
        "backoff_base": float(reward_kwargs.get("backoff_base", 2.0)),
        "backoff_cap": float(reward_kwargs.get("backoff_cap", 30.0)),
        "jitter": bool(reward_kwargs.get("jitter", True)),
    }

    def _zero_skipped_gate_counts() -> dict[str, Any]:
        return {
            "decision": "SKIPPED_STUDENT_UNCLOSED_TAG",
            "missing": False,
            "skipped_student_unclosed_tag": True,
            "total_votes": 0,
            "valid_votes": 0,
            "ok_votes": 0,
            "reject_votes": 0,
            "parse_failed_votes": 0,
            "tech_failed_votes": 0,
            "failed_votes": 0,
        }

    async def _run_all() -> tuple[list[list[Any]], Optional[bool], Optional[bool], int, int, int, int, int, int, dict[str, Any]]:
        student_client = openai.AsyncOpenAI(base_url=student_api_base, api_key=student_api_key)
        judge_client = openai.AsyncOpenAI(base_url=judge_api_base, api_key=judge_api_key)
        student_sem = asyncio.Semaphore(int(reward_kwargs.get("student_concurrency", 32)))
        judge_sem = asyncio.Semaphore(int(reward_kwargs.get("judge_concurrency", 16)))
        grader_sem = asyncio.Semaphore(int(reward_kwargs.get("grader_max_concurrency", 32)))
        timeout_s = float(reward_kwargs.get("judge_timeout_s", 180.0))

        try:
            judge_task = None
            if not student_unclosed_tag_zero:
                assert judge_visible is not None
                gate_judge = T074GateJudge(
                    prompts=author_judge._JUDGE_PROMPTS,
                    client=judge_client,
                    model=judge_model,
                    num_votes=int(reward_kwargs.get("judge_votes", 3)),
                    batch_n=False,
                    temperature=float(reward_kwargs.get("judge_temperature", 0.6)),
                    max_tokens=int(reward_kwargs.get("judge_max_tokens", 4096)),
                    semaphore=judge_sem,
                    retry_kwargs=retry_kwargs,
                )
                judge_task = asyncio.wait_for(
                    gate_judge.judge_both(
                        messages=judge_visible,
                        problem=orig_problem,
                        answer=orig_answer,
                    ),
                    timeout=timeout_s,
                )

            grader = HybridGrader(
                client=judge_client,
                model=judge_model,
                semaphore=grader_sem,
            )

            async def _eval_variant(vspec: VariantSpec, n_att: int) -> list[Any]:
                final_msgs = author_correctness._build_final_attempt_messages(
                    list(messages),
                    orig_problem,
                    transfer_problem=vspec.problem,
                    omit_teacher_turns=True,
                )
                assert_posttest_hides_teacher(final_msgs)
                attempts = await sample_student_attempts(
                    client=student_client,
                    model=student_model,
                    final_msgs=final_msgs,
                    total_attempts=n_att,
                    temperature=float(reward_kwargs.get("student_temperature", 0.6)),
                    max_tokens=int(reward_kwargs.get("student_posttest_max_tokens", 2048)),
                    retry_kwargs=retry_kwargs,
                    student_semaphore=student_sem,
                    batch_n=bool(reward_kwargs.get("student_batch_n", True)),
                )
                if len(attempts) != n_att:
                    raise RuntimeError(
                        f"sample_student_attempts returned {len(attempts)} items, expected {n_att}"
                    )

                async def _grade_one(att: Optional[str]) -> Any:
                    if att is None:
                        return "student_failed"
                    res: GradeResult = await grader.grade(
                        problem=vspec.problem,
                        reference_answer=vspec.answer,
                        student_response=att,
                    )
                    if res.technical_failure:
                        return "grader_failed"
                    return 1 if res.correct else 0

                # Preserve exact request + choice index order via asyncio.gather
                return list(await asyncio.gather(*[_grade_one(att) for att in attempts]))

            per_variant_trials = list(
                await asyncio.gather(*[_eval_variant(vspec, n_att) for vspec, n_att in allocated])
            )

            total_student_calls = sum(n_att for _, n_att in allocated)
            total_grader_calls = sum(
                1 for vs in per_variant_trials for x in vs if x != "student_failed"
            )
            if student_unclosed_tag_zero:
                no_leak_ok: Optional[bool] = None
                teaching_ok: Optional[bool] = None
                total_judge_calls = 0
                j_failed = 0
                j_parse_failed = 0
                j_tech_failed = 0
                gate_counts = {
                    "no_leak": _zero_skipped_gate_counts(),
                    "teaching": _zero_skipped_gate_counts(),
                }
            else:
                assert judge_task is not None
                try:
                    gate_res = await judge_task
                except asyncio.TimeoutError as exc:
                    raise GateTimeoutError(f"Judge timed out after {timeout_s}s") from exc

                no_leak_dec = str(gate_res["no_leak"])
                teaching_dec = str(gate_res["teaching"])
                j_parse_failed = int(gate_res["gate_parse_failed_votes"])
                j_tech_failed = int(gate_res["gate_tech_failed_votes"])
                j_failed = int(gate_res["gate_failed_votes"])
                gate_counts = {
                    "no_leak": gate_res["no_leak_counts"],
                    "teaching": gate_res["teaching_counts"],
                }
                if no_leak_dec not in ("OK", "REJECT") or teaching_dec not in ("OK", "REJECT"):
                    raise GateTimeoutError(
                        f"Unexpected judge decision: no_leak={no_leak_dec!r}, teaching={teaching_dec!r}, "
                        f"parse_failed={j_parse_failed}, tech_failed={j_tech_failed}"
                    )
                no_leak_ok = (no_leak_dec == "OK")
                teaching_ok = (teaching_dec == "OK")
                total_judge_calls = int(gate_res["gate_total_votes"])
            return (
                per_variant_trials,
                teaching_ok,
                no_leak_ok,
                total_student_calls,
                total_grader_calls,
                total_judge_calls,
                j_failed,
                j_parse_failed,
                j_tech_failed,
                gate_counts,
            )
        finally:
            await student_client.close()
            await judge_client.close()

    (
        posttest_trials,
        teaching_ok,
        no_leak_ok,
        s_calls,
        g_calls,
        j_calls,
        j_fail,
        j_parse_fail,
        j_tech_fail,
        gate_counts,
    ) = asyncio.run(_run_all())

    rec, s_fail, g_fail = score_from_posttest_trials(
        posttest_trials,
        teaching_ok=teaching_ok,
        no_leak_ok=no_leak_ok,
        student_unclosed_tag_zero=student_unclosed_tag_zero,
    )
    counters.assert_all_zero()

    per_variant_rows = [
        [sum(1 for x in vs if x == 1), len(vs)]
        for vs in posttest_trials
    ]

    conv_dir = os.environ.get("EDUARDO_CONV_DIR")
    if conv_dir and conv_dir != "/dev/null":
        out_path = Path(conv_dir) / "t074_lessons.jsonl"
        write_transcript_row_0600(
            out_path,
            {
                "step": step,
                "source_id": source_id,
                "lesson_slot": lesson_slot,
                "variant_ids": variant_ids,
                "posttest_trials": posttest_trials,
                "teaching_ok": rec.teaching_ok,
                "no_leak_ok": rec.no_leak_ok,
                "reject_category": rec.reject_category,
                "raw_score": rec.raw_score,
                "train_score": rec.train_score,
                "per_variant_rows": per_variant_rows,
                "per_variant_acc": list(rec.per_variant_acc),
                "lesson_wall_s": extra_info.get("t074_lesson_wall_s"),
                "student_calls": s_calls,
                "student_failed": s_fail,
                "grader_calls": g_calls,
                "grader_failed": g_fail,
                "judge_calls": j_calls,
                "judge_failed": j_fail,
                "judge_parse_failed": j_parse_fail,
                "judge_tech_failed": j_tech_fail,
                "judge_gate_counts": gate_counts,
                "messages": list(messages),
            },
        )

    return {
        "score": rec.train_score,
        "t074_raw_score": rec.raw_score,
        "t074_train_score": rec.train_score,
        "t074_teaching_ok": (-1 if rec.teaching_ok is None else int(rec.teaching_ok)),
        "t074_no_leak_ok": (-1 if rec.no_leak_ok is None else int(rec.no_leak_ok)),
        "t074_reject_category": rec.reject_category,
        "t074_student_unclosed_tag": int(student_unclosed_tag_zero),
        "t074_student_calls": s_calls,
        "t074_student_failed": s_fail,
        "t074_grader_calls": g_calls,
        "t074_grader_failed": g_fail,
        "t074_judge_calls": j_calls,
        "t074_judge_failed": j_fail,
        "t074_judge_parse_failed": j_parse_fail,
        "t074_judge_tech_failed": j_tech_fail,
        "t074_disabled_calls_total": sum(counters.as_dict().values()),
    }
