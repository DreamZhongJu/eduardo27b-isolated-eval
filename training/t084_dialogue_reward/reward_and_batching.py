"""Exact Eduardo reward recomputation, multi-variant aggregation, and T-039 v2 request batching."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .views_and_thinking import (
    analyze_teacher_turn,
    default_token_counter,
    is_substantive_visible,
)


def normalized_delta(post: float, pre: float) -> float:
    """Exact match to EduardoRL@e8c89b7 reward_function.py:_normalized_delta."""
    if post <= pre:
        return post - pre
    if pre >= 1.0:
        return 0.0
    return (post - pre) / (1.0 - pre)


def token_weighted_decay(
    token_counts: Sequence[int], target: float, power: float = 2.0
) -> float:
    """Exact match to EduardoRL@e8c89b7 reward_function.py:_token_weighted_decay."""
    total = sum(token_counts)
    if total <= 0 or target <= 0:
        return 1.0
    weighted = 0.0
    for t_i in token_counts:
        overage = max(0.0, t_i - target) / target
        weighted += t_i / (1.0 + overage**power)
    return weighted / total


def majority_vote_decision(votes: Sequence[str | None]) -> tuple[str, int]:
    """Majority vote over 3 judge votes; None (tech failure) counts as REJECT (upstream judge_quality.py:120)."""
    if not votes:
        raise ValueError("votes cannot be empty")
    n_failed = sum(1 for v in votes if v is None)
    n_reject = sum(1 for v in votes if v != "OK")
    decision = "REJECT" if n_reject > (len(votes) / 2.0) else "OK"
    return decision, n_failed


def classify_gate_status(no_leak: str, teaching: str, *, tech_failed: bool = False) -> str:
    if tech_failed and no_leak != "OK" and teaching != "OK":
        return "tech_failed"
    if no_leak == "OK" and teaching == "OK":
        return "pass"
    if no_leak == "REJECT" and teaching == "REJECT":
        return "reject_both"
    if no_leak == "REJECT":
        return "reject_leak"
    return "reject_teaching"


def recompute_eduardo_reward(
    *,
    messages: Sequence[Mapping[str, Any]],
    pre_solve_rate: float,
    no_leak_votes: Sequence[str | None],
    teaching_votes: Sequence[str | None],
    posttest_results: Sequence[int | None] | None,
    enable_thinking: bool = True,
    judge_hard_gate: bool = True,
    gate_penalty: float = 0.2,
    judge_penalty: float = 0.75,
    max_tokens_per_turn: float = 150.0,
    max_thinking_tokens_per_turn: float = 512.0,
    eoc_bonus: float = 0.0,
    think_reward: float = 0.0,
    expected_attempts: int = 16,
    token_counter: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Offline bit-exact recomputation of EduardoRL@e8c89b7 reward_function.py.

    Strictly separates:
      - hard-gate skipped post-test (`posttest_status='skipped_gate'`, measured values = None)
      - true all-wrong (`posttest_status='complete'`, `measured_post_rate=0.0`)
      - technical failure (`posttest_status='tech_failed'`, online value preserved separately)
    """
    counter = token_counter or default_token_counter
    no_leak, leak_vote_fails = majority_vote_decision(no_leak_votes)
    teaching, teach_vote_fails = majority_vote_decision(teaching_votes)
    pedagogy_violated = (no_leak == "REJECT") or (teaching == "REJECT")
    gated = judge_hard_gate and pedagogy_violated
    gate_status = classify_gate_status(
        no_leak, teaching, tech_failed=(leak_vote_fails + teach_vote_fails) > 0
    )

    r_judge = -judge_penalty if (pedagogy_violated and not judge_hard_gate) else 0.0
    r_gate = -gate_penalty if gated else 0.0

    if gated:
        posttest_status = "skipped_gate"
        n_correct = None
        n_scored = 0
        n_failed = 0
        online_post_rate = 0.0
        online_delta_raw = 0.0
        online_delta = 0.0
        measured_post_rate = None
        measured_delta_raw = None
        measured_delta = None
    else:
        if posttest_results is None or len(posttest_results) != expected_attempts:
            raise ValueError(
                f"Expected {expected_attempts} posttest_results for ungated lesson, got {None if posttest_results is None else len(posttest_results)}"
            )
        n_failed = sum(1 for x in posttest_results if x is None)
        scored = [int(x) for x in posttest_results if x is not None]
        n_scored = len(scored)
        n_correct = sum(scored)
        online_post_rate = (n_correct / n_scored) if n_scored > 0 else 0.0
        online_delta_raw = online_post_rate - pre_solve_rate
        online_delta = normalized_delta(online_post_rate, pre_solve_rate)
        if n_failed > 0:
            posttest_status = "tech_failed"
            measured_post_rate = None
            measured_delta_raw = None
            measured_delta = None
        else:
            posttest_status = "complete"
            measured_post_rate = online_post_rate
            measured_delta_raw = online_delta_raw
            measured_delta = online_delta

    r_correct = online_delta

    teacher_contents = [
        str(m.get("content") or "") for m in messages if m.get("role") == "assistant"
    ]
    num_turns = len(teacher_contents)
    turn_analyses = [analyze_teacher_turn(c, enable_thinking=enable_thinking) for c in teacher_contents]
    thinking_counts = [counter(th) if th else 0 for th, _, _ in turn_analyses]
    visible_counts = [counter(vis) if vis else 0 for _, vis, _ in turn_analyses]

    length_decay = token_weighted_decay(visible_counts, max_tokens_per_turn)
    thinking_decay = token_weighted_decay(thinking_counts, max_thinking_tokens_per_turn)

    if online_delta > 0.0:
        r_length = online_delta * (length_decay - 1.0)
        r_think_length = online_delta * length_decay * (thinking_decay - 1.0)
    else:
        r_length = 0.0
        r_think_length = 0.0

    eoc_used = any("<end_of_conversation>" in c for c in teacher_contents)
    r_eoc = eoc_bonus if (eoc_used and online_delta > 0.0) else 0.0

    n_correct_think_turns = sum(
        1
        for th, vis, viol in turn_analyses
        if viol == 0 and (bool(th.strip()) or not is_substantive_visible(vis))
    )
    correct_think_rate = (n_correct_think_turns / num_turns) if num_turns > 0 else 0.0
    r_think = 0.0 if gated else think_reward * correct_think_rate

    score = float(r_correct + r_judge + r_gate + r_length + r_think_length + r_eoc + r_think)

    return {
        "score": score,
        "gated": int(gated),
        "gate_status": gate_status,
        "judge_no_leak": no_leak,
        "judge_teaching": teaching,
        "judge_vote_failures": leak_vote_fails + teach_vote_fails,
        "posttest_status": posttest_status,
        "pre_solve_rate": float(pre_solve_rate),
        "online_post_rate": float(online_post_rate),
        "online_delta_raw": float(online_delta_raw),
        "online_delta": float(online_delta),
        "measured_post_rate": measured_post_rate,
        "measured_delta_raw": measured_delta_raw,
        "measured_delta": measured_delta,
        "n_correct": n_correct,
        "n_scored": n_scored,
        "n_failed": n_failed,
        "length_decay": float(length_decay),
        "thinking_decay": float(thinking_decay),
        "r_correctness": float(r_correct),
        "r_judge": float(r_judge),
        "r_gate": float(r_gate),
        "r_length": float(r_length),
        "r_think_length": float(r_think_length),
        "r_eoc": float(r_eoc),
        "r_think": float(r_think),
        "num_turns": num_turns,
        "eoc_used": int(eoc_used),
        "thinking_tokens_total": sum(thinking_counts),
        "visible_tokens_total": sum(visible_counts),
    }


def allocate_triple_budget(source_index: int) -> tuple[int, int, int]:
    """Equal-budget 16-attempt split for 3 variants: 5/6/5 with extra attempt rotated by source_index."""
    base = [5, 5, 5]
    base[source_index % 3] += 1
    return (base[0], base[1], base[2])


def recompute_multi_variant_reward(
    *,
    variant_trials: Sequence[tuple[float, Sequence[int | None]]],
    gated: bool,
    length_decay: float,
    thinking_decay: float,
    gate_penalty: float = 0.2,
    expected_total_budget: int = 16,
) -> dict[str, Any]:
    """Compute per-variant normalized gain first, then equal-weight average, with same gate & efficiency."""
    if gated:
        return {
            "score": -float(gate_penalty),
            "posttest_status": "skipped_gate",
            "measured_delta": None,
            "per_variant_deltas": None,
            "total_attempts": 0,
        }
    total_attempts = sum(len(res) for _, res in variant_trials)
    if total_attempts != expected_total_budget:
        raise ValueError(f"Expected total budget {expected_total_budget}, got {total_attempts}")
    per_deltas: list[float] = []
    any_failed = False
    for pre, res in variant_trials:
        if any(x is None for x in res):
            any_failed = True
        scored = [int(x) for x in res if x is not None]
        post = (sum(scored) / len(scored)) if scored else 0.0
        per_deltas.append(normalized_delta(post, pre))
    agg_delta = sum(per_deltas) / len(per_deltas)
    if agg_delta > 0.0:
        score = agg_delta * length_decay * thinking_decay
    else:
        score = agg_delta
    return {
        "score": float(score),
        "posttest_status": "tech_failed" if any_failed else "complete",
        "measured_delta": None if any_failed else float(agg_delta),
        "per_variant_deltas": [float(d) for d in per_deltas],
        "total_attempts": total_attempts,
    }


def compute_grpo_advantages(
    scores: Sequence[float], *, norm_adv_by_std_in_grpo: bool = False
) -> list[float]:
    """Eduardo GRPO advantage (norm_adv_by_std_in_grpo=False -> pure mean-centering)."""
    if not scores:
        return []
    if len(set(scores)) == 1:
        return [0.0 for _ in scores]
    mean_s = sum(scores) / len(scores)
    centered = [float(s - mean_s) for s in scores]
    if not norm_adv_by_std_in_grpo:
        return centered
    var = sum(c * c for c in centered) / len(centered)
    std = var**0.5
    if std == 0.0:
        return [0.0 for _ in centered]
    return [c / (std + 1e-6) for c in centered]


@dataclass(frozen=True)
class SlotRequest:
    """One logical sampling slot (either a judge vote or a student post-test attempt)."""
    group_key: tuple[Any, ...]  # Must uniquely identify (lesson_key, criterion_or_variant, sampling_sig)
    slot_id: int


class BatchingDispatcher:
    """T-039 v2 request batching (student_batch_n / judge_batch_n) with strict slot isolation & accounting."""

    def __init__(self, *, batch_n: bool) -> None:
        self.batch_n = bool(batch_n)
        self.logical_samples = 0
        self.physical_requests = 0
        self.n_distribution: Counter[int] = Counter()
        self.failed_slot_events = 0
        self.retried_slot_events = 0
        self.completed: dict[tuple[tuple[Any, ...], int], Any] = {}
        self.failed: set[tuple[tuple[Any, ...], int]] = set()

    def build_physical_batches(
        self, requests: Sequence[SlotRequest]
    ) -> list[tuple[tuple[Any, ...], tuple[int, ...]]]:
        """Group requests ONLY when batch_n=True and group_key is strictly identical."""
        if not self.batch_n:
            return [(r.group_key, (r.slot_id,)) for r in requests]
        grouped: dict[tuple[Any, ...], list[int]] = {}
        order: list[tuple[Any, ...]] = []
        for r in requests:
            if r.group_key not in grouped:
                grouped[r.group_key] = []
                order.append(r.group_key)
            if r.slot_id in grouped[r.group_key]:
                raise ValueError(f"Duplicate slot_id {r.slot_id} in group {r.group_key}")
            grouped[r.group_key].append(r.slot_id)
        return [(gk, tuple(grouped[gk])) for gk in order]

    def execute_batches(
        self,
        batches: Sequence[tuple[tuple[Any, ...], tuple[int, ...]]],
        transport: Callable[[tuple[Any, ...], int], Sequence[tuple[int, Any]] | None],
        *,
        is_retry: bool = False,
    ) -> None:
        """Send physical batches to transport(group_key, n) -> [(choice_index, value), ...] or None on failure.

        - Validates choice indices are a permutation of 0..n-1 (supports reversed/out-of-order choices).
        - Full batch failure (`None`) marks all `n` slots as failed and counts `n` failed slot events.
        - Refuses to overwrite an already completed slot.
        """
        for gk, slots in batches:
            n = len(slots)
            self.physical_requests += 1
            self.n_distribution[n] += 1
            if is_retry:
                self.retried_slot_events += n
            else:
                self.logical_samples += n

            for s in slots:
                if (gk, s) in self.completed:
                    raise ValueError(f"Refusing to overwrite completed slot {(gk, s)}")

            choices = transport(gk, n)
            if choices is None:
                self.failed_slot_events += n
                for s in slots:
                    self.failed.add((gk, s))
                continue

            indices = [idx for idx, _ in choices]
            if sorted(indices) != list(range(n)):
                raise ValueError(f"Malformed choices for {gk}: indices={indices}, expected 0..{n-1}")

            for idx, val in choices:
                slot = slots[idx]
                self.completed[(gk, slot)] = val
                self.failed.discard((gk, slot))

    def metrics(self) -> dict[str, Any]:
        final_failed = len(self.failed)
        rate = (final_failed / self.logical_samples) if self.logical_samples > 0 else 0.0
        return {
            "batch_n": self.batch_n,
            "logical_samples": self.logical_samples,
            "physical_requests": self.physical_requests,
            "n_distribution": dict(sorted(self.n_distribution.items())),
            "failed_slot_events": self.failed_slot_events,
            "retried_slot_events": self.retried_slot_events,
            "final_failed_slots": final_failed,
            "final_failure_rate": rate,
            "exceeds_1pct_stop_gate": rate > 0.01,
        }
