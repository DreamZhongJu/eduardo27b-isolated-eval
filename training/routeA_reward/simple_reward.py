"""Simple migration-gain reward (Route A-2, ``reward.mode = simple``).

Design (T-035):
- Post-test: test EVERY transfer variant (1..3 variants, never the original
  problem), no ladder, no early stopping, total 16 student attempts per
  dialogue:
    * 1 variant  -> [16]
    * 2 variants -> [8, 8]
    * 3 variants -> 6 / 5 / 5, with 6 assigned to the variant with the lowest
      unsmoothed pretest pass rate ``p_pre = n_correct_hybrid / 16`` (ties
      broken by smallest ``variant_id``).
- Each attempt runs under the author's masked history
  (``eduardo.metrics.correctness._build_final_attempt_messages``), mutually
  independent, graded with ``HybridGrader`` (unchanged).
- Gain:
    ``G = (1 / V) * sum_v (p_post,v - p_pre,v)`` (equal weight per variant;
    unsmoothed ``p_pre,v = n_correct_hybrid / 16``).
- Length penalty ``u``:
    ``u = (# teacher turns with unfinished thinking OR empty visible reply) / (# teacher turns)``
    Read from ``extra_info["messages"]`` (``role == "assistant"``, ``content``)
    because ``EduardoAgentLoop._stash_transcript`` only stashes ``messages``,
    ``num_assistant_turns``, and ``num_user_turns`` (no per-turn ``finish_reason``).
    Efficiency decay ``gamma_eff`` is NOT called in ``simple`` mode.
- Gate-split reward:
    * Factual error (``teaching == "REJECT"``, including both gates failing):
      veto -> ``R = -p_bar_pre - lambda_leak - lambda_len`` (post-test skipped).
    * Otherwise (``teaching == "OK"``):
      ``R = G - lambda_leak * [no_leak == "REJECT"] - lambda_len * u``.

Privacy guarantee:
    Never logs problem statements, answers, transcripts, or student responses.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import math
import re
from typing import Any, Awaitable, Callable, Optional, Sequence

from eduardo.metrics import correctness as author_correctness
from eduardo.utils import strip_teacher_controls

from .ladder import (
    AsyncGraderProtocol,
    DEFAULT_STUDENT_FINAL_MAX_TOKENS,
    DEFAULT_STUDENT_MAX_BATCH_N,
    DEFAULT_STUDENT_TEMPERATURE,
    sample_student_attempts,
)

DEFAULT_LAMBDA_LEAK = 0.05
DEFAULT_LAMBDA_LEN = 0.1
DEFAULT_SIMPLE_TOTAL_ATTEMPTS = 16
PRETEST_ATTEMPTS_DENOM = 16.0

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_NAT_SPLIT_RE = re.compile(r"(\d+)")


@dataclass(frozen=True)
class SimpleVariant:
    """One transfer variant for Route A-2 simple post-test (never original)."""

    variant_id: str
    problem: str
    answer: str
    p_pre: float
    n_correct_hybrid: int
    b: Optional[float] = None


@dataclass(frozen=True)
class SimplePosttestResult:
    """Aggregated outcome of the 16-attempt equal-weight simple post-test."""

    valid: bool
    g: float
    p_bar_pre: float
    p_bar_post: float
    num_variants: int
    attempts_allocation: tuple[int, ...]
    per_variant_p_post: tuple[Optional[float], ...]
    student_calls: int
    student_failed: int
    student_incorrect_format: int
    grader_total_calls: int
    grader_rule_correct: int
    grader_llm_calls: int
    grader_llm_unknown: int
    grader_tech_failed: int
    per_variant_details: tuple[dict[str, Any], ...] = ()


def _variant_id_sort_key(variant_id: str) -> tuple[tuple[int, Any], ...]:
    """Natural ascending sort key for variant IDs (e.g. v2 < v10, a < b)."""
    parts: list[tuple[int, Any]] = []
    for tok in _NAT_SPLIT_RE.split(str(variant_id)):
        if not tok:
            continue
        if tok.isdigit():
            parts.append((0, int(tok)))
        else:
            parts.append((1, tok))
    return tuple(parts)


def extract_simple_variants(extra_info: dict[str, Any]) -> list[SimpleVariant]:
    """Parse transfer variants with unsmoothed ``p_pre = n_correct_hybrid / 16``.

    Any non-empty number of variants is accepted (training data has 1..3, plus one
    problem with 4; ``allocate_simple_attempts`` then gives 4 x 4).
    Never falls back to smoothed ``p_new`` so ``p_pre`` is guaranteed unsmoothed.
    """
    raw_variants = extra_info.get("variants")
    if isinstance(raw_variants, str):
        raw_variants = json.loads(raw_variants)
    if not isinstance(raw_variants, (list, tuple)) or len(raw_variants) == 0:
        raise ValueError("extra_info['variants'] must be a non-empty list of variants")

    parsed: list[SimpleVariant] = []
    for idx, item in enumerate(raw_variants):
        if not isinstance(item, dict):
            raise ValueError(f"variant at index {idx} must be a dict")
        v_prob = item.get("problem") or item.get("variant_problem") or item.get("question") or ""
        v_ans = item.get("answer") or item.get("reference_answer") or item.get("variant_answer") or ""
        if not isinstance(v_prob, str) or not v_prob.strip():
            raise ValueError(f"variant at index {idx} missing non-empty problem")
        if not isinstance(v_ans, str) or not v_ans.strip():
            raise ValueError(f"variant at index {idx} missing non-empty answer")

        n_corr_raw = item.get("n_correct_hybrid")
        p_pre_raw = item.get("p_pre")
        if n_corr_raw is not None:
            if isinstance(n_corr_raw, bool):
                raise ValueError(f"variant at index {idx} invalid bool n_correct_hybrid")
            n_corr = int(n_corr_raw)
            if not (0 <= n_corr <= 16):
                raise ValueError(
                    f"variant at index {idx} n_correct_hybrid={n_corr} outside [0, 16]"
                )
            p_from_n = n_corr / PRETEST_ATTEMPTS_DENOM
            if p_pre_raw is not None:
                p_pre = float(p_pre_raw)
                if not math.isfinite(p_pre) or abs(p_pre - p_from_n) > 1e-9:
                    raise ValueError(
                        f"variant at index {idx} p_pre={p_pre} != n_correct_hybrid/16={p_from_n}"
                    )
            else:
                p_pre = p_from_n
        elif p_pre_raw is not None:
            p_pre = float(p_pre_raw)
            if not math.isfinite(p_pre) or not (0.0 <= p_pre <= 1.0):
                raise ValueError(f"variant at index {idx} invalid p_pre={p_pre!r}")
            n_corr = int(round(p_pre * PRETEST_ATTEMPTS_DENOM))
        else:
            raise ValueError(
                f"variant at index {idx} missing unsmoothed 'p_pre' / 'n_correct_hybrid'"
            )

        b_val = float(item["b"]) if item.get("b") is not None else None
        vid = str(item.get("variant_id") or f"v{idx}")
        parsed.append(
            SimpleVariant(
                variant_id=vid,
                problem=v_prob,
                answer=v_ans,
                p_pre=p_pre,
                n_correct_hybrid=n_corr,
                b=b_val,
            )
        )
    return parsed


def allocate_simple_attempts(
    variants: Sequence[SimpleVariant],
    total_attempts: int = DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
) -> list[int]:
    """Allocate ``total_attempts`` (default 16) across variants.

    - 1 variant  -> [16]
    - 2 variants -> [8, 8]
    - 3 variants -> 6 / 5 / 5, with the extra attempt given to the variant with
      the lowest ``p_pre`` (ties broken by smallest ``variant_id``).
    """
    n = len(variants)
    if n == 0:
        raise ValueError("variants must be non-empty")
    if total_attempts < n:
        raise ValueError(
            f"total_attempts={total_attempts} must be >= num_variants={n}"
        )

    base, rem = divmod(int(total_attempts), n)
    alloc = [base] * n
    if rem > 0:
        ranked_indices = sorted(
            range(n),
            key=lambda i: (
                variants[i].p_pre,
                _variant_id_sort_key(variants[i].variant_id),
                i,
            ),
        )
        for idx in ranked_indices[:rem]:
            alloc[idx] += 1
    return alloc


def is_unterminated_thinking(content: str, *, enable_thinking: bool = True) -> bool:
    """Return True if a teacher turn left thinking unclosed (hit per-turn cap).

    Qwen3.5 chat template pre-fills ``<think>\\n``, so a well-formed turn
    contains ``</think>``. A turn has unfinished thinking iff:
    1. ``content`` is non-empty and has no ``</think>`` at all (prefilled think
       block never closed before hitting the 662-token cap), OR
    2. After removing closed ``<think>...</think>`` blocks and the prefill
       ``... </think>`` prefix, an unclosed ``<think>`` tag remains.
    """
    if not enable_thinking:
        return False
    if not content or not content.strip():
        return False
    if "</think>" not in content:
        return True
    rest = _THINK_BLOCK_RE.sub("", content)
    if "</think>" in rest:
        _, _, rest = rest.partition("</think>")
    return "<think>" in rest


def is_empty_visible_reply(content: str, *, enable_thinking: bool = True) -> bool:
    """Return True if the visible teacher reply (after stripping thinking & EOC) is empty."""
    visible = strip_teacher_controls(content or "", assume_thinking=enable_thinking)
    return not bool(visible.strip())


def compute_teacher_length_u(
    messages: Sequence[dict[str, Any]],
    *,
    enable_thinking: bool = True,
) -> dict[str, Any]:
    """Compute Route A-2 length penalty fraction ``u`` and per-turn counts.

    Reads ``messages`` (filtering ``role == "assistant"``, field ``content``).
    A turn counts once in ``bad_len_turns`` if it has unfinished thinking OR
    an empty visible reply (union, so ``0.0 <= u <= 1.0``).
    """
    teacher_contents = [
        (m.get("content") or "")
        for m in messages
        if isinstance(m, dict) and m.get("role") == "assistant"
    ]
    num_turns = len(teacher_contents)
    if num_turns == 0:
        return {
            "num_turns": 0,
            "has_close_think_turns": 0,
            "unterminated_think_turns": 0,
            "empty_visible_turns": 0,
            "empty_visible_only_turns": 0,
            "bad_len_turns": 0,
            "u": 0.0,
        }

    has_close_think_turns = 0
    unterm_turns = 0
    empty_vis_turns = 0
    empty_vis_only_turns = 0
    bad_len_turns = 0

    for content in teacher_contents:
        if "</think>" in content:
            has_close_think_turns += 1
        unterm = is_unterminated_thinking(content, enable_thinking=enable_thinking)
        empty_vis = is_empty_visible_reply(content, enable_thinking=enable_thinking)
        if unterm:
            unterm_turns += 1
        if empty_vis:
            empty_vis_turns += 1
            if not unterm:
                empty_vis_only_turns += 1
        if unterm or empty_vis:
            bad_len_turns += 1

    return {
        "num_turns": num_turns,
        "has_close_think_turns": has_close_think_turns,
        "unterminated_think_turns": unterm_turns,
        "empty_visible_turns": empty_vis_turns,
        "empty_visible_only_turns": empty_vis_only_turns,
        "bad_len_turns": bad_len_turns,
        "u": bad_len_turns / num_turns,
    }


def compute_simple_reward_score(
    *,
    g: float,
    p_bar_pre: float,
    u: float,
    no_leak: str,
    teaching: str,
    lambda_leak: float = DEFAULT_LAMBDA_LEAK,
    lambda_len: float = DEFAULT_LAMBDA_LEN,
) -> dict[str, Any]:
    """Compute Route A-2 scalar reward for all four gate combinations.

    - ``teaching == "REJECT"`` (factual error, whether or not ``no_leak`` failed):
      veto -> ``R = -p_bar_pre - lambda_leak - lambda_len``.
    - ``teaching == "OK"`` and ``no_leak == "REJECT"``:
      ``R = G - lambda_leak - lambda_len * u``.
    - ``teaching == "OK"`` and ``no_leak == "OK"``:
      ``R = G - lambda_len * u``.
    """
    factual_vetoed = teaching == "REJECT"
    leak_rejected = no_leak == "REJECT"

    if factual_vetoed:
        score = -float(p_bar_pre) - float(lambda_leak) - float(lambda_len)
        return {
            "score": float(score),
            "factual_vetoed": 1,
            "leak_penalized": int(leak_rejected),
            "r_correct": 0.0,
            "r_leak": -float(lambda_leak),
            "r_len": -float(lambda_len),
            "r_gate": float(score),
        }

    r_leak = -float(lambda_leak) if leak_rejected else 0.0
    r_len = -float(lambda_len) * float(u)
    score = float(g) + r_leak + r_len
    return {
        "score": float(score),
        "factual_vetoed": 0,
        "leak_penalized": int(leak_rejected),
        "r_correct": float(g),
        "r_leak": float(r_leak),
        "r_len": float(r_len),
        "r_gate": 0.0,
    }


DEFAULT_WNORM_W_BAR = 4.192  # T-035 inbox #10: mean W over train.parquet, fixed before training


def wnorm_weight(n_correct_hybrid: int) -> float:
    """Route A Rasch difficulty weight ``w = 1 + max(0, b)``, ``b = ln((1 - p~)/p~)``, ``p~ = (n + 0.5)/17``."""
    p_tilde = (float(n_correct_hybrid) + 0.5) / 17.0
    return 1.0 + max(0.0, math.log((1.0 - p_tilde) / p_tilde))


def wnorm_normalized_gain(p_post: float, p_pre: float) -> float:
    """Author eq. (4): ``(post - pre)/(1 - pre)`` if post > pre, else ``post - pre``."""
    if p_post > p_pre:
        return (p_post - p_pre) / (1.0 - p_pre)
    return p_post - p_pre


def compute_weighted_norm_reward(
    *,
    variants: Sequence[SimpleVariant],
    per_variant_p_post: Optional[Sequence[Optional[float]]],
    u: float,
    no_leak: str,
    teaching: str,
    lambda_leak: float = DEFAULT_LAMBDA_LEAK,
    lambda_len: float = DEFAULT_LAMBDA_LEN,
    w_bar: float = DEFAULT_WNORM_W_BAR,
) -> dict[str, Any]:
    """Route A-2 ``weighted_norm`` reward (T-035 inbox #9/#10), divided by the fixed ``w_bar``.

    ``G = sum_v w_v * Delta_v`` and ``W = sum_v w_v`` over variants with a valid post-test
    (a variant without any gradable attempt is left out of both; none at all -> ``valid = 0``).
    - normal:   ``R = G - lambda_len * u * W``
    - leak:     ``R = G - (lambda_leak + lambda_len * u) * W``
    - teaching-gate reject (post-test skipped, all variants):
      ``R = G_min - (lambda_leak + lambda_len) * W`` with ``G_min = -sum_v w_v * p_pre,v``
    Returned ``score = R / w_bar``.
    """
    if not math.isfinite(w_bar) or w_bar <= 0.0:
        raise ValueError(f"invalid w_bar={w_bar!r}; must be finite > 0")
    vetoed = teaching == "REJECT"
    leak = no_leak == "REJECT"
    if vetoed:
        w_tot = sum(wnorm_weight(v.n_correct_hybrid) for v in variants)
        g_min = -sum(wnorm_weight(v.n_correct_hybrid) * v.p_pre for v in variants)
        raw = g_min - (float(lambda_leak) + float(lambda_len)) * w_tot
        return {
            "valid": 1, "factual_vetoed": 1, "leak_penalized": int(leak), "g": float(g_min),
            "w": float(w_tot), "g_over_w": float(g_min / w_tot) if w_tot > 0 else 0.0,
            "raw_score": float(raw), "score": float(raw / w_bar),
            "r_correct": 0.0, "r_leak": 0.0, "r_len": 0.0, "r_gate": float(raw / w_bar),
        }
    g = w_tot = 0.0
    used = 0
    for v, pp in zip(variants, per_variant_p_post or ()):
        if pp is None:
            continue
        w = wnorm_weight(v.n_correct_hybrid)
        g += w * wnorm_normalized_gain(float(pp), float(v.p_pre))
        w_tot += w
        used += 1
    if used == 0:
        return {
            "valid": 0, "factual_vetoed": 0, "leak_penalized": int(leak), "g": 0.0, "w": 0.0,
            "g_over_w": 0.0, "raw_score": 0.0, "score": 0.0,
            "r_correct": 0.0, "r_leak": 0.0, "r_len": 0.0, "r_gate": 0.0,
        }
    r_leak = -float(lambda_leak) * w_tot if leak else 0.0
    r_len = -float(lambda_len) * float(u) * w_tot
    raw = g + r_leak + r_len
    return {
        "valid": 1, "factual_vetoed": 0, "leak_penalized": int(leak), "g": float(g), "w": float(w_tot),
        "g_over_w": float(g / w_tot), "raw_score": float(raw), "score": float(raw / w_bar),
        "r_correct": float(g / w_bar), "r_leak": float(r_leak / w_bar), "r_len": float(r_len / w_bar),
        "r_gate": 0.0,
    }


async def run_simple_posttest(
    *,
    messages: list[dict[str, Any]],
    problem: str,
    variants: Sequence[SimpleVariant],
    student_client: Any,
    student_model: str,
    grader: AsyncGraderProtocol,
    total_attempts: int = DEFAULT_SIMPLE_TOTAL_ATTEMPTS,
    temperature: float = DEFAULT_STUDENT_TEMPERATURE,
    max_tokens: int = DEFAULT_STUDENT_FINAL_MAX_TOKENS,
    omit_teacher_turns: bool = True,
    retry_kwargs: Optional[dict[str, Any]] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    student_sampler: Optional[
        Callable[[list[dict[str, Any]]], Awaitable[Optional[str]]]
    ] = None,
    student_batch_n: bool = False,
    max_batch_n: int = DEFAULT_STUDENT_MAX_BATCH_N,
) -> SimplePosttestResult:
    """Run all ``V`` variants independently with total ``total_attempts`` (16) student calls.

    Each attempt sees only the masked original dialogue + that single variant's
    problem statement (never the original problem as test item, never other
    variants or other attempts).
    """
    alloc = allocate_simple_attempts(variants, total_attempts=total_attempts)
    retry_kw = dict(retry_kwargs or {})
    p_bar_pre = sum(v.p_pre for v in variants) / len(variants)

    async def _eval_variant(variant: SimpleVariant, n_att: int) -> dict[str, Any]:
        final_msgs = author_correctness._build_final_attempt_messages(
            messages,
            problem,
            transfer_problem=variant.problem,
            omit_teacher_turns=omit_teacher_turns,
        )

        texts = await sample_student_attempts(
            client=student_client,
            model=student_model,
            final_msgs=final_msgs,
            total_attempts=n_att,
            temperature=temperature,
            max_tokens=max_tokens,
            retry_kwargs=retry_kw,
            student_semaphore=student_semaphore,
            batch_n=student_batch_n,
            max_batch_n=max_batch_n,
            student_sampler=student_sampler,
        )
        n_student_failed = 0
        gradable: list[str] = []
        for t in texts:
            if t is None:
                n_student_failed += 1
            else:
                gradable.append(t)

        grade_results = (
            await asyncio.gather(
                *[grader.grade(variant.problem, variant.answer, t) for t in gradable]
            )
            if gradable
            else []
        )

        n_correct = 0
        n_scored = 0
        n_format = 0
        n_rule_correct = 0
        n_llm_calls = 0
        n_llm_unknown = 0
        n_grader_tech_failed = 0

        for g_res in grade_results:
            n_format += int(getattr(g_res, "incorrect_format", 0))
            if getattr(g_res, "rule_correct", False):
                n_rule_correct += 1
            if getattr(g_res, "llm_called", False):
                n_llm_calls += 1
            if getattr(g_res, "is_unknown", False):
                n_llm_unknown += 1
            if getattr(g_res, "technical_failure", False):
                n_grader_tech_failed += 1
                continue
            n_scored += 1
            if bool(getattr(g_res, "correct", False)):
                n_correct += 1

        attempts: list[dict[str, Any]] = []
        g_idx = 0
        for idx, t in enumerate(texts):
            if t is None:
                attempts.append({
                    "attempt_idx": idx,
                    "correct": None,
                    "student_failed": True,
                    "technical_failure": False,
                    "incorrect_format": False,
                    "rule_correct": False,
                    "llm_called": False,
                    "is_unknown": False,
                })
                continue
            g_res = grade_results[g_idx]
            g_idx += 1
            tech_fail = bool(getattr(g_res, "technical_failure", False))
            attempts.append({
                "attempt_idx": idx,
                "correct": (None if tech_fail else bool(getattr(g_res, "correct", False))),
                "student_failed": False,
                "technical_failure": tech_fail,
                "incorrect_format": bool(getattr(g_res, "incorrect_format", 0)),
                "rule_correct": bool(getattr(g_res, "rule_correct", False)),
                "llm_called": bool(getattr(g_res, "llm_called", False)),
                "is_unknown": bool(getattr(g_res, "is_unknown", False)),
            })

        p_post: Optional[float] = (n_correct / n_scored) if n_scored > 0 else None
        return {
            "variant_id": variant.variant_id,
            "p_post": p_post,
            "p_pre": variant.p_pre,
            "student_calls": n_att,
            "student_failed": n_student_failed,
            "student_incorrect_format": n_format,
            "grader_total_calls": len(grade_results),
            "grader_rule_correct": n_rule_correct,
            "grader_llm_calls": n_llm_calls,
            "grader_llm_unknown": n_llm_unknown,
            "grader_tech_failed": n_grader_tech_failed,
            "attempts": attempts,
        }

    variant_outcomes = await asyncio.gather(
        *[_eval_variant(v, n_att) for v, n_att in zip(variants, alloc)]
    )

    valid_diffs: list[float] = []
    valid_posts: list[float] = []
    per_variant_p_post: list[Optional[float]] = []

    for out in variant_outcomes:
        pp = out["p_post"]
        per_variant_p_post.append(pp)
        if pp is not None:
            valid_posts.append(pp)
            valid_diffs.append(pp - out["p_pre"])

    is_valid = len(valid_diffs) > 0
    g_val = (sum(valid_diffs) / len(valid_diffs)) if is_valid else 0.0
    p_bar_post = (sum(valid_posts) / len(valid_posts)) if is_valid else 0.0

    return SimplePosttestResult(
        valid=is_valid,
        g=float(g_val),
        p_bar_pre=float(p_bar_pre),
        p_bar_post=float(p_bar_post),
        num_variants=len(variants),
        attempts_allocation=tuple(alloc),
        per_variant_p_post=tuple(per_variant_p_post),
        student_calls=sum(o["student_calls"] for o in variant_outcomes),
        student_failed=sum(o["student_failed"] for o in variant_outcomes),
        student_incorrect_format=sum(o["student_incorrect_format"] for o in variant_outcomes),
        grader_total_calls=sum(o["grader_total_calls"] for o in variant_outcomes),
        grader_rule_correct=sum(o["grader_rule_correct"] for o in variant_outcomes),
        grader_llm_calls=sum(o["grader_llm_calls"] for o in variant_outcomes),
        grader_llm_unknown=sum(o["grader_llm_unknown"] for o in variant_outcomes),
        grader_tech_failed=sum(o["grader_tech_failed"] for o in variant_outcomes),
        per_variant_details=tuple(
            {
                "variant_id": o["variant_id"],
                "p_pre": o["p_pre"],
                "n_attempts": o["student_calls"],
                "p_post": o["p_post"],
                "attempts": o["attempts"],
            }
            for o in variant_outcomes
        ),
    )
