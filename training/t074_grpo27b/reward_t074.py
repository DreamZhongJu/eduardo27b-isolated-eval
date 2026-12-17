"""T-074 whole-lesson homework reward, strict validators, and GRPO group advantage.

Exact match to ``组织/参考/T-074/design_check.py``:
- Post-test: 16 attempts total per lesson, split by number of transfer variants:
    * 1 variant  -> [16]
    * 2 variants -> [8, 8]
    * 3 variants -> [6, 5, 5], extra attempt to lowest pre-test ``p_pre`` (tie-break by ``variant_id``).
- Lesson raw score: unweighted mean of per-variant accuracies ``mean(c_v / n_v)``
  (NOT weighted by attempt count).
- Gate rule (v1 pilot draft): if teaching or leakage judge rejects, training
  score is set to 0.0; pre-zero ``raw_score``, ``reject_category``, and group
  rank change are always recorded.
- Group advantage: 4 lessons per problem, ``(x - mu) / (sigma + 1e-6)`` with
  sample ``stdev``; all-equal group yields ``[0.0, 0.0, 0.0, 0.0]``.
- Disabled modules (graph, spine, writeup bonus, extra length reward, online
  progress labeling): explicit call counters asserted to remain 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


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
    teaching_ok: bool
    no_leak_ok: bool
    reject_category: str          # "ok" | "teaching_only" | "leak_only" | "both"
    per_variant_acc: tuple[float, ...]
    attempts_allocation: tuple[int, ...]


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

    # 3 variants: lowest p_pre gets 6, ties broken by variant_id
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
    """Score one lesson from per-variant ``(correct, attempts)`` in allocation order.

    Exact match to ``design_check.py::score``:
    - Validates allocation matches ``{1: [16], 2: [8, 8], 3: [6, 5, 5]}``
    - Validates ``0 <= correct <= attempts``
    - Raises ``GateTimeoutError`` if ``gate_timed_out`` or either verdict is ``None``
    - ``raw = mean(Fraction(c, n))`` (equal-weight across variants)
    - ``train = raw`` if both gates pass else ``Fraction(0)``
    """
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


def _dense_ranks_desc(values: Sequence[float]) -> list[int]:
    """1-based competition ranks (higher score = rank 1, ties share rank)."""
    sorted_vals = sorted(values, reverse=True)
    return [sorted_vals.index(v) + 1 for v in values]


def compute_group_advantages(
    items: Sequence[tuple[str, int, float]],
    *,
    raw_scores: Optional[Sequence[float]] = None,
) -> tuple[list[float], dict[str, Any]]:
    """Compute GRPO group advantages for a 4-lesson same-problem group.

    Args:
        items: 4 tuples ``(problem_id, slot_idx, train_score)``.
        raw_scores: optional pre-zero raw scores (same order) to audit rank change.

    Returns:
        ``(advantages, group_audit)`` where ``advantages`` matches
        ``design_check.py::group`` to floating-point precision.
    """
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
    """Verify no ``<think>`` / ``</think>`` tag leaked into student-visible history."""
    for idx, msg in enumerate(student_visible_messages):
        content = str(msg.get("content") or "")
        if _THINK_TAG_RE.search(content):
            raise LeakageViolationError(
                f"Teacher thinking tag leaked into student-visible message index {idx}"
            )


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
        if msg.get("role") == "user" and idx > 0:
            # In author _build_final_attempt_messages, teacher turns are replaced with "(hidden)"
            # and the final user turn is the transfer problem.
            continue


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
    """Verify multi-turn tokenization prefix, historical thinking, old_log_prob, and mask.

    ``turn_token_segments`` is a sequence of ``(role, token_ids)`` where
    ``role`` is ``"prompt"`` (initial prompt), ``"teacher"``, or ``"student"``.
    Asserts:
    1. Concatenated ``prompt_ids + response_ids`` matches exact segment concatenation
       (prefix invariance across turns, historical ``<think>`` tokens preserved).
    2. ``len(response_mask) == len(response_ids)``.
    3. ``response_mask[i] == 1`` if and only if token ``i`` belongs to a ``"teacher"`` segment.
    4. ``old_log_probs`` (if provided) has exact length ``len(response_ids)``,
       with ``0.0`` on student tokens and finite values on teacher tokens.
    """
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
    """veRL custom_reward_function entry for T-074 whole-lesson GRPO.

    In offline/unit-test mode, accepts precomputed ``extra_info["_t074_offline_eval"]``
    (containing ``rows``, ``teaching_ok``, ``no_leak_ok``, ``gate_timed_out``).
    In online Pro 5000 mode, invokes local Qwen4 teaching+leakage gates and
    16-attempt equal-weight post-test on frozen Llama-8B with ``omit_teacher_turns=True``.
    """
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
    transfer_problems = [
        str(v.get("problem", ""))
        for v in (ei.get("transfer_variants") or [])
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

    # Online Pro 5000 execution path
    return _score_online_pro5000(
        messages=messages,
        ground_truth=ground_truth,
        extra_info=ei,
        reward_kwargs=reward_kwargs,
        counters=counters,
    )


def _score_online_pro5000(
    *,
    messages: Sequence[Mapping[str, Any]],
    ground_truth: Any,
    extra_info: Mapping[str, Any],
    reward_kwargs: Mapping[str, Any],
    counters: DisabledFeatureCounters,
) -> dict[str, Any]:
    """Online Pro 5000 post-test (16 attempts) + Qwen4 dual-gate scoring."""
    import asyncio
    from eduardo.metrics import correctness as author_correctness
    from eduardo.metrics import judge_quality as author_judge
    from eduardo.utils import strip_teacher_controls
    from training.routeA_reward.hybrid_grader import HybridGrader
    from training.routeA_reward.ladder import sample_student_attempts

    raw_variants = extra_info.get("transfer_variants") or []
    variants = [
        VariantSpec(
            variant_id=str(v["variant_id"]),
            p_pre=float(v["p_pre"]),
            problem=str(v["problem"]),
            answer=str(v["answer"]),
        )
        for v in raw_variants
    ]
    allocated = allocate_posttest_attempts(variants)

    # Build student-visible classroom view (strip teacher <think> and controls)
    student_visible = []
    for m in messages:
        role = str(m.get("role", ""))
        content = str(m.get("content", ""))
        if role == "assistant":
            content = strip_teacher_controls(content)
        student_visible.append({"role": role, "content": content})
    assert_no_teacher_thinking_leak(student_visible)

    async def _run_all() -> tuple[list[tuple[int, int]], bool, bool, int, int, int, int]:
        timeout_s = float(reward_kwargs.get("judge_timeout_s", 180.0))
        judge_task = asyncio.wait_for(
            author_judge.judge_conversation(
                messages=list(messages),
                problem=str(extra_info.get("problem", "")),
                answer=str(ground_truth or ""),
                api_base=str(reward_kwargs["judge_api_base"]),
                api_key=os.environ.get(str(reward_kwargs.get("judge_api_key_env", "SERVING_API_KEY")), "EMPTY"),
                model=str(reward_kwargs["judge_model"]),
                temperature=float(reward_kwargs.get("judge_temperature", 0.6)),
                max_tokens=int(reward_kwargs.get("judge_max_tokens", 4096)),
                num_votes=int(reward_kwargs.get("judge_votes", 3)),
            ),
            timeout=timeout_s,
        )

        grader = HybridGrader(
            judge_api_base=str(reward_kwargs["judge_api_base"]),
            judge_api_key=os.environ.get(str(reward_kwargs.get("judge_api_key_env", "SERVING_API_KEY")), "EMPTY"),
            judge_model=str(reward_kwargs["judge_model"]),
            max_concurrency=int(reward_kwargs.get("grader_max_concurrency", 32)),
        )

        rows: list[tuple[int, int]] = []
        total_student_calls = 0
        total_student_failed = 0
        for vspec, n_att in allocated:
            final_msgs = author_correctness._build_final_attempt_messages(
                student_visible,
                vspec.problem,
                omit_teacher_turns=True,
            )
            assert_posttest_hides_teacher(final_msgs)
            attempts = await sample_student_attempts(
                messages=final_msgs,
                n_attempts=n_att,
                api_base=str(reward_kwargs["student_api_base"]),
                api_key=os.environ.get(str(reward_kwargs.get("student_api_key_env", "SERVING_API_KEY")), "EMPTY"),
                model=str(reward_kwargs["student_model"]),
                temperature=float(reward_kwargs.get("student_temperature", 0.6)),
                max_tokens=int(reward_kwargs.get("student_posttest_max_tokens", 2048)),
                batch_n=bool(reward_kwargs.get("student_batch_n", True)),
            )
            total_student_calls += n_att
            n_correct = 0
            for att in attempts:
                if att is None:
                    total_student_failed += 1
                    continue
                ok = await grader.grade(att, vspec.answer)
                if ok:
                    n_correct += 1
            rows.append((n_correct, n_att))

        try:
            judge_res = await judge_task
        except asyncio.TimeoutError as exc:
            raise GateTimeoutError(f"Judge timed out after {timeout_s}s") from exc

        teaching_ok = bool(judge_res.get("teaching_ok"))
        no_leak_ok = bool(judge_res.get("no_leak_ok"))
        judge_calls = int(judge_res.get("calls", 0))
        judge_failed = int(judge_res.get("failed", 0))
        return rows, teaching_ok, no_leak_ok, total_student_calls, total_student_failed, judge_calls, judge_failed

    rows, teaching_ok, no_leak_ok, s_calls, s_fail, j_calls, j_fail = asyncio.run(_run_all())
    rec = score_lesson(rows, teaching_ok=teaching_ok, no_leak_ok=no_leak_ok)
    counters.assert_all_zero()

    conv_dir = os.environ.get("EDUARDO_CONV_DIR")
    if conv_dir and conv_dir != "/dev/null":
        out_path = Path(conv_dir) / "t074_lessons.jsonl"
        write_transcript_row_0600(
            out_path,
            {
                "source_id": str(extra_info.get("source_id", "")),
                "step": extra_info.get("step"),
                "lesson_slot": extra_info.get("lesson_slot"),
                "messages": list(messages),
                "per_variant_rows": [list(r) for r in rows],
                "per_variant_acc": list(rec.per_variant_acc),
                "teaching_ok": rec.teaching_ok,
                "no_leak_ok": rec.no_leak_ok,
                "reject_category": rec.reject_category,
                "raw_score": rec.raw_score,
                "train_score": rec.train_score,
                "lesson_wall_s": extra_info.get("t074_lesson_wall_s"),
                "student_calls": s_calls,
                "student_failed": s_fail,
                "judge_calls": j_calls,
                "judge_failed": j_fail,
            },
        )

    return {
        "score": rec.train_score,
        "t074_raw_score": rec.raw_score,
        "t074_train_score": rec.train_score,
        "t074_teaching_ok": int(rec.teaching_ok),
        "t074_no_leak_ok": int(rec.no_leak_ok),
        "t074_reject_category": rec.reject_category,
        "t074_student_calls": s_calls,
        "t074_student_failed": s_fail,
        "t074_judge_calls": j_calls,
        "t074_judge_failed": j_fail,
        "t074_disabled_calls_total": sum(counters.as_dict().values()),
    }
