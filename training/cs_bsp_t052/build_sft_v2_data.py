"""Stage 3 v2 Option-C Offline SFT Data Builder (T-052 Inbox #5, kit-v11).

Zero 27B re-synthesis! Reuses ``runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl``
(Option B: 902 dialogues across 574 unique training problems: 355 hard_mid + 219 easy):
  1. Uses local ``Qwen4-35B-A3B`` (``enable_thinking=False``, ``n=2`` merged sampling)
     to forward-expand 27B's terse Turn-1 draft into a natural, first-person, step-by-step
     internal math derivation for ``Qwen3.5-4B`` (NEVER passes ``gold_answer`` into the
     expansion prompt!).
  2. Hard deterministic regex rejects any backward-solving / meta-language leakage
     (``spine``, ``reference``, ``provided note``, ``given hint``, ``tutor note``,
     ``working backwards``, early ``[Spine]/[State]/[Phase]/[Plan]``, ``<think>``).
  3. Hard objective mathematical correctness check via ``Qwen4HybridGrader``
     (``math-verify==0.8.0`` + local Qwen4 fallback) against training ``gold_answer``.
  4. Golden length windows:
       - ``hard_mid`` Turn-1 body: ``450 <= tokens <= 1200``
       - ``easy`` Turn-1 body:     ``300 <= tokens <= 1100``
       - Complete Turn-1 target (``<think>body + 4-line tail</think> + visible + eos``): ``<= 1750`` tokens
  5. Fixed ``judge_spine_consistency_n3`` (``n=3``, ``temperature=0.6 > 0`` hard-asserted)
     verifies 27B's ``[Spine]`` & Turn-1 visible reply logically follow from the expanded chain.
  6. Hard Pre-SFT Quality Gate before training:
       - All-problem coverage >= 85% (>= 488/574)
       - Hard/mid-problem coverage >= 85% (>= 302/355)
       - Spliced Turn-1 ``<think>`` token median p50 in [600, 1200]
       - Technical failure rate <= 1%
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    assert_no_forbidden_test_paths,
    extract_cs_bsp_status_lines,
)
from training.cs_bsp_t051.qwen4_judges import (
    QWEN4_NO_THINKING_EXTRA_BODY,
    Qwen4HybridGrader,
    parse_json_with_whitelist_repair,
)
from training.cs_bsp_t052.batch_n_clients import (
    _call_openai_n_with_retries,
    load_author_student_prompt_template,
)
from training.cs_bsp_t052.dataset_train_pool import (
    DEFAULT_T041_MATCHED_IDS_JSON,
    load_clean_train_pool,
)
from training.cs_bsp_t052.synth_runner import evaluate_trajectory_qualification
from training.cs_bsp_t052.think_causal_normalizer import (
    approx_token_count,
    build_sft_dataset_splits,
    is_causal_think_compliant,
    load_author_teacher_prompt_template,
    normalize_dialogue_thinks_async,
)

# Golden length windows (Inbox #5 Constraint 2)
HARD_MID_BODY_MIN_TOKENS = 450
HARD_MID_BODY_MAX_TOKENS = 1200
EASY_BODY_MIN_TOKENS = 300
EASY_BODY_MAX_TOKENS = 1100
MAX_TURN1_TARGET_TOKENS = 1750
CONSISTENCY_DEFAULT_TEMP = 0.6

# Hard deterministic regex blocking meta-language / backward-solving / leaked tags (Inbox #5 Constraint 1)
_META_LANGUAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("spine_word", re.compile(r"\bspine\b", re.IGNORECASE)),
    ("reference_word", re.compile(r"\breference\b", re.IGNORECASE)),
    ("provided_note", re.compile(r"\bprovided\s+note\b", re.IGNORECASE)),
    ("given_hint", re.compile(r"\bgiven\s+hint\b", re.IGNORECASE)),
    ("tutor_note", re.compile(r"\btutor\s+note\b", re.IGNORECASE)),
    ("working_backwards", re.compile(r"\bwork(?:ing)?\s+backwards?\b", re.IGNORECASE)),
    ("from_the_hint_or_note", re.compile(r"\bfrom\s+the\s+(?:hint|note|solution\s+outline)\b", re.IGNORECASE)),
    ("early_status_tag", re.compile(r"\[(?:Spine|State|Phase|Plan)\]", re.IGNORECASE)),
    ("think_xml_tag", re.compile(r"</?think>", re.IGNORECASE)),
    ("cs_bsp_xml_tag", re.compile(r"</?cs_bsp_(?:protocol|memory)>", re.IGNORECASE)),
)

_TAIL_4LINE_RE = re.compile(
    r"(\[Spine\]\s*[^\n]+\n"
    r"\[State\]\s*[^\n]+\n"
    r"\[Phase\]\s*(?:PHASE_1_ALIGN|PHASE_2_SYNTHESIZE|PHASE_3_CLOSE)\s*\n"
    r"\[Plan\]\s*[^\n]+)\s*$",
    re.IGNORECASE,
)

OPTC_EXPAND_PROMPT = (
    "You are writing a math tutor's private first-person internal scratchpad for Turn 1, "
    "before speaking to the student.\n"
    "Your goal is to solve the problem completely from scratch, forward from the given conditions, "
    "with explicit step-by-step algebra and arithmetic (no skipped steps) so a 4B model can follow "
    "every transformation reliably.\n\n"
    "Problem:\n{problem}\n\n"
    "High-level mathematical approach to follow (use this method naturally in your own forward derivation, "
    "NEVER mention or cite it as a note/hint/outline):\n"
    "Approach: {spine_anchor}\n"
    "Brief draft thoughts: {draft_anchor}\n\n"
    "Strict writing rules:\n"
    "1. Write ONLY in natural first-person internal reasoning (e.g., 'Let us carefully analyze the problem...', "
    "'Setting up the equation...', 'Let me verify by substituting back...').\n"
    "2. Show EVERY equation setup, algebraic manipulation, intermediate calculation, case check, and final "
    "verification explicitly — do NOT skip arithmetic steps.\n"
    "3. Target length: {length_guidance}.\n"
    "4. End your scratchpad with a final verification sentence stating the derived final answer inside "
    "\\boxed{{...}}.\n"
    "5. FORBIDDEN: Do NOT include <think>, </think>, [Spine], [State], [Phase], [Plan], or any meta-phrases "
    "like 'spine', 'reference', 'provided note', 'given hint', 'tutor note', or 'working backwards'. "
    "Output ONLY the raw internal scratchpad text.\n"
    "{extra_nudge}"
)

SPINE_CONSISTENCY_PROMPT = (
    "You are a strict mathematical pedagogy consistency verifier.\n"
    "Given a math problem, a tutor's Turn-1 private derivation scratchpad, "
    "a canonical [Spine] summary, and the tutor's Turn-1 visible reply:\n"
    "Determine whether the [Spine] (and the mathematical setup/direction of "
    "the Turn-1 visible reply) can be logically derived from this private derivation scratchpad "
    "WITHOUT contradicting its method, key equations, intermediate values, or final answer.\n"
    "Answer false if the scratchpad uses an incompatible method that does not lead to the [Spine], "
    "or contains any mathematical contradiction with the [Spine] or Turn-1 visible reply.\n\n"
    "Problem:\n{problem}\n\n"
    "Turn-1 Private Derivation Scratchpad:\n{chain_body}\n\n"
    "Canonical [Spine] & Status Tail:\n{tail_4lines}\n\n"
    "Tutor Turn-1 Visible Reply:\n{turn1_visible}\n\n"
    'Respond ONLY with a single JSON object: {{"consistent": true}} or {{"consistent": false}}.'
)


def extract_4line_tail(think_body: str) -> tuple[str, str]:
    """Extract the trailing 4 canonical status lines and the ``[Spine]`` line text."""
    m = _TAIL_4LINE_RE.search((think_body or "").strip())
    if not m:
        raise ValueError("Missing canonical 4-line status tail in normalized Turn-1 <think>")
    tail = m.group(1).strip()
    lines = extract_cs_bsp_status_lines(tail)
    spine = str(lines.get("spine") or "").strip()
    if not spine:
        raise ValueError("Empty [Spine] in normalized Turn-1 status tail")
    return tail, spine


def check_optc_meta_language(text: str) -> tuple[bool, list[str]]:
    """Return ``(is_clean, hit_names)`` checking forbidden meta-language & leaked tags."""
    s = str(text or "")
    hits = [name for name, pat in _META_LANGUAGE_PATTERNS if pat.search(s)]
    return (len(hits) == 0), hits


def get_body_length_window(difficulty_bucket: str) -> tuple[int, int]:
    """Return ``(min_tokens, max_tokens)`` golden window for Turn-1 expanded body."""
    if str(difficulty_bucket).lower() == "easy":
        return (EASY_BODY_MIN_TOKENS, EASY_BODY_MAX_TOKENS)
    return (HARD_MID_BODY_MIN_TOKENS, HARD_MID_BODY_MAX_TOKENS)


def build_optc_expand_prompt(
    *,
    problem: str,
    spine_anchor: str,
    draft_anchor: str,
    difficulty_bucket: str,
    extra_nudge: str = "",
) -> str:
    """Build Option-C forward expansion prompt (STRICTLY NEVER accepts ``gold_answer``)."""
    if str(difficulty_bucket).lower() == "easy":
        lg = "roughly 380 to 620 words (about 500 to 850 tokens)"
    else:
        lg = "roughly 520 to 820 words (about 680 to 1,050 tokens)"
    nudge_line = f"\nAdditional length adjustment: {extra_nudge}\n" if extra_nudge.strip() else ""
    return OPTC_EXPAND_PROMPT.format(
        problem=str(problem),
        spine_anchor=str(spine_anchor),
        draft_anchor=str(draft_anchor)[:1200],
        length_guidance=lg,
        extra_nudge=nudge_line,
    )


def _pct(vals: Sequence[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(float(x) for x in vals)
    idx = q * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (idx - lo) * (s[hi] - s[lo]), 2)


def _estimate_turn1_target_tokens(
    body: str,
    tail_4lines: str,
    turn1_visible: str,
    tokenizer: Any = None,
) -> int:
    target = f"<think>\n{body.strip()}\n{tail_4lines.strip()}\n</think>\n\n{turn1_visible.strip()}<|im_end|>\n"
    return int(approx_token_count(target, tokenizer=tokenizer))


async def judge_spine_consistency_n3(
    *,
    qwen4_client: Any,
    qwen4_model: str = "qwen4-35b-a3b",
    problem: str,
    chain_body: str,
    tail_4lines: str,
    turn1_visible: str,
    num_votes: int = 3,
    temperature: float = CONSISTENCY_DEFAULT_TEMP,
    semaphore: Optional[asyncio.Semaphore] = None,
    num_retries: int = 2,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """Judge via local Qwen4 (``n=3`` merged majority vote, ``temperature=0.6 > 0``) whether ``[Spine]`` follows."""
    n = int(num_votes)
    temp = float(temperature)
    if n > 1 and temp <= 0.0:
        raise ValueError(
            f"vLLM forbids n={n} > 1 with greedy temperature={temp}; must use temperature > 0 (e.g. 0.6)"
        )
    prompt = SPINE_CONSISTENCY_PROMPT.format(
        problem=problem,
        chain_body=chain_body,
        tail_4lines=tail_4lines,
        turn1_visible=turn1_visible,
    )
    ok, raw_texts = await _call_openai_n_with_retries(
        qwen4_client,
        model=qwen4_model,
        messages=[{"role": "user", "content": prompt}],
        n=n,
        temperature=temp,
        max_tokens=128,
        top_p=0.95,
        extra_body=dict(QWEN4_NO_THINKING_EXTRA_BODY),
        semaphore=semaphore,
        num_retries=num_retries,
        sleep_fn=sleep_fn,
    )
    if not ok:
        return {
            "consistent": False,
            "yes_votes": 0,
            "no_votes": 0,
            "parse_failed_votes": 0,
            "total_votes": n,
            "tech_failed_votes": n,
        }

    yes_v = 0
    no_v = 0
    parse_fail = 0
    for txt in raw_texts:
        parsed, _mode = parse_json_with_whitelist_repair(txt)
        val = parsed.get("consistent") if isinstance(parsed, dict) else None
        if isinstance(val, bool):
            if val:
                yes_v += 1
            else:
                no_v += 1
        else:
            parse_fail += 1

    tech_fail = max(0, n - len(raw_texts))
    consistent = yes_v >= (n // 2 + 1)
    return {
        "consistent": bool(consistent),
        "yes_votes": yes_v,
        "no_votes": no_v,
        "parse_failed_votes": parse_fail,
        "total_votes": n,
        "tech_failed_votes": tech_fail,
    }


async def expand_and_verify_turn1_optc(
    *,
    qwen4_client: Any,
    qwen4_model: str = "qwen4-35b-a3b",
    grader: Qwen4HybridGrader,
    problem: str,
    gold_answer: str,
    spine_anchor: str,
    draft_anchor: str,
    tail_4lines: str,
    turn1_visible: str,
    difficulty_bucket: str,
    n_candidates: int = 2,
    max_expand_tokens: int = 1350,
    max_turn1_target_tokens: int = MAX_TURN1_TARGET_TOKENS,
    consistency_num_votes: int = 3,
    consistency_temperature: float = CONSISTENCY_DEFAULT_TEMP,
    allow_length_retry: bool = True,
    tokenizer: Any = None,
    semaphore: Optional[asyncio.Semaphore] = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """Expand Turn-1 forward derivation (zero ``gold_answer`` in prompt), check meta/length/answer/consistency."""
    if int(max_turn1_target_tokens) > MAX_TURN1_TARGET_TOKENS:
        raise AssertionError(
            f"Inbox #5 Constraint 2 requires max_turn1_target_tokens <= {MAX_TURN1_TARGET_TOKENS}, "
            f"got {max_turn1_target_tokens}"
        )
    min_body, max_body = get_body_length_window(difficulty_bucket)
    n_cand = max(1, int(n_candidates))
    calls = 0
    failures = 0
    reject_reasons: dict[str, int] = {}

    async def _sample_and_screen(extra_nudge: str) -> tuple[list[tuple[int, int, str]], list[str]]:
        nonlocal calls, failures
        prompt = build_optc_expand_prompt(
            problem=problem,
            spine_anchor=spine_anchor,
            draft_anchor=draft_anchor,
            difficulty_bucket=difficulty_bucket,
            extra_nudge=extra_nudge,
        )
        ok, texts = await _call_openai_n_with_retries(
            qwen4_client,
            model=qwen4_model,
            messages=[{"role": "user", "content": prompt}],
            n=n_cand,
            temperature=0.6 if n_cand > 1 else 0.3,
            max_tokens=int(max_expand_tokens),
            top_p=0.95,
            extra_body=dict(QWEN4_NO_THINKING_EXTRA_BODY),
            semaphore=semaphore,
            sleep_fn=sleep_fn,
        )
        calls += n_cand
        if not ok:
            failures += n_cand
            reject_reasons["expand_http_fail"] = reject_reasons.get("expand_http_fail", 0) + n_cand
            return [], ["http_fail"]

        passed_screen: list[tuple[int, int, str]] = []
        round_hints: list[str] = []
        for raw_txt in texts:
            cand = str(raw_txt or "").strip()
            if not cand:
                reject_reasons["empty"] = reject_reasons.get("empty", 0) + 1
                continue

            clean_meta, meta_hits = check_optc_meta_language(cand)
            if not clean_meta:
                reject_reasons["meta_language"] = reject_reasons.get("meta_language", 0) + 1
                round_hints.append(f"avoid_meta:{meta_hits[0]}")
                continue

            b_tok = int(approx_token_count(cand, tokenizer=tokenizer))
            if b_tok < min_body:
                reject_reasons["too_short"] = reject_reasons.get("too_short", 0) + 1
                round_hints.append("too_short")
                continue
            if b_tok > max_body:
                reject_reasons["too_long"] = reject_reasons.get("too_long", 0) + 1
                round_hints.append("too_long")
                continue

            tgt_tok = _estimate_turn1_target_tokens(cand, tail_4lines, turn1_visible, tokenizer=tokenizer)
            if tgt_tok > int(max_turn1_target_tokens):
                reject_reasons["turn1_over_1750"] = reject_reasons.get("turn1_over_1750", 0) + 1
                round_hints.append("too_long")
                continue

            # Objective mathematical correctness check against training gold_answer
            g = await grader.grade(problem, gold_answer, cand)
            used_llm = bool(
                getattr(g, "llm_called", g.get("used_llm", False) if isinstance(g, Mapping) else False)
            )
            tech_fail = bool(
                getattr(
                    g, "technical_failure", g.get("tech_failed", False) if isinstance(g, Mapping) else False
                )
            )
            is_ok = bool(
                getattr(g, "correct", g.get("correct", False) if isinstance(g, Mapping) else False)
            )
            if used_llm:
                calls += 1
            if tech_fail:
                failures += 1
            if not is_ok:
                reject_reasons["wrong_answer"] = reject_reasons.get("wrong_answer", 0) + 1
                round_hints.append("wrong_answer")
                continue

            passed_screen.append((abs(b_tok - (min_body + max_body) // 2), tgt_tok, cand))

        return passed_screen, round_hints

    screened, hints = await _sample_and_screen("")
    if not screened and allow_length_retry:
        nudge = ""
        if "too_short" in hints:
            nudge = (
                f"Your previous draft was too short. Expand every algebraic manipulation, intermediate "
                f"calculation, and verification check explicitly so the draft reaches {min_body + 150}–{max_body - 150} tokens."
            )
        elif "too_long" in hints:
            nudge = (
                f"Your previous draft was too long. Keep each step crisp and eliminate repetition so "
                f"the draft stays cleanly within {min_body + 100}–{max_body - 200} tokens."
            )
        elif any(h.startswith("avoid_meta:") for h in hints):
            nudge = (
                "Write purely as your own forward first-person math scratchpad without any meta-words "
                "or bracketed status tags."
            )
        elif "wrong_answer" in hints:
            nudge = (
                "Double-check every single arithmetic step carefully and put the verified final result "
                "inside \\boxed{...} at the end."
            )
        if nudge:
            screened, _ = await _sample_and_screen(nudge)

    if not screened:
        # Pick dominant rejection status for clean accounting
        top_reason = max(reject_reasons.items(), key=lambda kv: kv[1])[0] if reject_reasons else "unknown"
        return {
            "accepted": False,
            "status": f"discard_{top_reason}",
            "calls": calls,
            "failures": failures,
            "reject_reasons": reject_reasons,
            "first_candidate_consistent": False,
        }

    # Prefer candidate closest to center of the golden window
    screened.sort(key=lambda x: (x[0], x[1]))

    first_cand_ok = False
    for idx, (_dist, tgt_tok, cand_body) in enumerate(screened):
        j = await judge_spine_consistency_n3(
            qwen4_client=qwen4_client,
            qwen4_model=qwen4_model,
            problem=problem,
            chain_body=cand_body,
            tail_4lines=tail_4lines,
            turn1_visible=turn1_visible,
            num_votes=int(consistency_num_votes),
            temperature=float(consistency_temperature),
            semaphore=semaphore,
            sleep_fn=sleep_fn,
        )
        calls += int(j["total_votes"])
        failures += int(j["tech_failed_votes"])
        if idx == 0:
            first_cand_ok = bool(j["consistent"])
        if j["consistent"]:
            b_tok = int(approx_token_count(cand_body, tokenizer=tokenizer))
            return {
                "accepted": True,
                "status": "kept",
                "chain_body": cand_body,
                "body_tokens": b_tok,
                "turn1_target_tokens": int(tgt_tok),
                "calls": calls,
                "failures": failures,
                "reject_reasons": reject_reasons,
                "first_candidate_consistent": first_cand_ok,
            }

    return {
        "accepted": False,
        "status": "discard_spine_inconsistent",
        "calls": calls,
        "failures": failures,
        "reject_reasons": reject_reasons,
        "first_candidate_consistent": first_cand_ok,
    }


async def process_optc_dialogue(
    dialogue: Mapping[str, Any],
    *,
    gold_answer: str,
    difficulty_bucket: str,
    qwen4_client: Any,
    qwen4_model: str = "qwen4-35b-a3b",
    grader: Qwen4HybridGrader,
    n_candidates: int = 2,
    max_turn1_target_tokens: int = MAX_TURN1_TARGET_TOKENS,
    turn2plus_max_think_tokens: int = 450,
    consistency_num_votes: int = 3,
    consistency_temperature: float = CONSISTENCY_DEFAULT_TEMP,
    tokenizer: Any = None,
    semaphore: Optional[asyncio.Semaphore] = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """Normalize Turn 2+ and forward-expand + verify Turn-1 for one Option-B dialogue."""
    norm = await normalize_dialogue_thinks_async(
        dialogue,
        qwen4_client=qwen4_client,
        qwen4_model=qwen4_model,
        max_think_tokens=int(turn2plus_max_think_tokens),
        tokenizer=tokenizer,
        semaphore=semaphore,
    )
    calls = int(norm["qwen4_calls"])
    failures = int(norm["qwen4_failures"])
    turns = list(norm.get("normalized_turns") or [])
    if not turns:
        return {
            "kept": False,
            "status": "discard_empty_turns",
            "calls": calls,
            "failures": failures,
            "first_candidate_consistent": False,
        }

    t1 = dict(turns[0])
    try:
        tail_4lines, spine_anchor = extract_4line_tail(str(t1["think_body"]))
    except ValueError:
        return {
            "kept": False,
            "status": "discard_missing_tail",
            "calls": calls,
            "failures": failures,
            "first_candidate_consistent": False,
        }

    # Extract 27B raw Turn-1 reasoning body (without tags) as approach anchor
    raw_t1_body = str(t1["think_body"]).split("[Spine]")[0].strip()
    turn1_visible = str(t1["visible_reply"])

    exp = await expand_and_verify_turn1_optc(
        qwen4_client=qwen4_client,
        qwen4_model=qwen4_model,
        grader=grader,
        problem=str(dialogue["problem"]),
        gold_answer=str(gold_answer),
        spine_anchor=spine_anchor,
        draft_anchor=raw_t1_body,
        tail_4lines=tail_4lines,
        turn1_visible=turn1_visible,
        difficulty_bucket=str(difficulty_bucket),
        n_candidates=int(n_candidates),
        max_turn1_target_tokens=int(max_turn1_target_tokens),
        consistency_num_votes=int(consistency_num_votes),
        consistency_temperature=float(consistency_temperature),
        tokenizer=tokenizer,
        semaphore=semaphore,
        sleep_fn=sleep_fn,
    )
    calls += int(exp["calls"])
    failures += int(exp["failures"])

    if not exp["accepted"]:
        return {
            "kept": False,
            "status": str(exp["status"]),
            "calls": calls,
            "failures": failures,
            "first_candidate_consistent": bool(exp.get("first_candidate_consistent", False)),
        }

    spliced_t1_think = f"{exp['chain_body'].strip()}\n{tail_4lines}"
    ok_t1, info_t1 = is_causal_think_compliant(
        spliced_t1_think, max_tokens=int(max_turn1_target_tokens), tokenizer=tokenizer
    )
    if not ok_t1:
        return {
            "kept": False,
            "status": "discard_noncompliant_splice",
            "calls": calls,
            "failures": failures,
            "first_candidate_consistent": bool(exp.get("first_candidate_consistent", False)),
        }

    t1["think_body"] = spliced_t1_think
    t1["think_tokens"] = int(info_t1.get("tokens", 0))
    t1["body_tokens"] = int(exp["body_tokens"])
    t1["turn1_target_tokens"] = int(exp["turn1_target_tokens"])
    t1["optc_expanded_turn1"] = True
    turns[0] = t1

    out_dialogue = dict(norm)
    out_dialogue["normalized_turns"] = turns
    out_dialogue["difficulty_bucket"] = str(difficulty_bucket)
    out_dialogue["turn1_body_tokens"] = int(exp["body_tokens"])
    out_dialogue["turn1_think_tokens"] = int(t1["think_tokens"])
    out_dialogue["turn1_target_tokens"] = int(exp["turn1_target_tokens"])
    out_dialogue["turn2plus_think_tokens"] = [int(x.get("think_tokens", 0)) for x in turns[1:]]
    return {
        "kept": True,
        "status": "kept",
        "dialogue": out_dialogue,
        "calls": calls,
        "failures": failures,
        "first_candidate_consistent": bool(exp.get("first_candidate_consistent", False)),
    }


def evaluate_optc_pre_sft_gate(
    *,
    kept_unique_problems: int,
    total_option_b_problems: int,
    kept_hard_mid_problems: int,
    total_option_b_hard_mid_problems: int,
    turn1_think_tokens_p50: Optional[float],
    fail_rate: float,
) -> dict[str, Any]:
    """Evaluate Inbox #5 Constraint 2 hard pre-SFT quality gate."""
    all_cov = (
        kept_unique_problems / float(total_option_b_problems)
        if total_option_b_problems > 0
        else 0.0
    )
    hard_cov = (
        kept_hard_mid_problems / float(total_option_b_hard_mid_problems)
        if total_option_b_hard_mid_problems > 0
        else 0.0
    )
    p50_ok = (turn1_think_tokens_p50 is not None) and (600.0 <= float(turn1_think_tokens_p50) <= 1200.0)
    checks = {
        "all_problem_cov_ge_0p85": bool(all_cov >= 0.85),
        "hard_mid_problem_cov_ge_0p85": bool(hard_cov >= 0.85),
        "turn1_think_p50_in_600_1200": bool(p50_ok),
        "tech_fail_rate_le_0p01": bool(float(fail_rate) <= 0.01),
    }
    return {
        "passed": all(checks.values()),
        "failed_checks": [k for k, v in checks.items() if not v],
        "checks": checks,
        "values": {
            "all_problem_cov": round(all_cov, 6),
            "hard_mid_problem_cov": round(hard_cov, 6),
            "turn1_think_tokens_p50": turn1_think_tokens_p50,
            "tech_fail_rate": round(float(fail_rate), 6),
        },
    }


async def run_build_sft_v2_optc_async(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer

    run_dir = Path(args.run_dir)
    shm_work_dir = Path(args.shm_work_dir)
    out_dir = run_dir / args.out_subdir
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    sft_v2_dir = shm_work_dir / "sft_data_v2_optc"
    sft_v2_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    synth_jsonl = run_dir / "transcripts" / "train_synth_b1.jsonl"
    assert_no_forbidden_test_paths([run_dir, shm_work_dir, synth_jsonl])
    if not synth_jsonl.is_file():
        raise FileNotFoundError(f"Missing Stage 2 transcripts: {synth_jsonl}")

    pool, pool_meta = load_clean_train_pool(
        t041_matched_json=DEFAULT_T041_MATCHED_IDS_JSON,
        verify_sha256=True,
    )
    pool_by_sid = {str(p["source_id"]): p for p in pool}

    dedup: dict[str, dict[str, Any]] = {}
    with synth_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            dedup[f"{rec['source_id']}::{rec['dialogue_idx']}"] = rec

    all_recs = list(dedup.values())
    option_b_recs = [
        r for r in all_recs if evaluate_trajectory_qualification(r, require_pos_delta_transfer=True)
    ]
    option_b_sids = sorted({str(r["source_id"]) for r in option_b_recs})
    missing_answers = [s for s in option_b_sids if s not in pool_by_sid]
    if missing_answers:
        raise KeyError(f"Option-B source_ids missing from clean train pool: {missing_answers[:5]}")

    opt_b_hard_sids = {
        s for s in option_b_sids if str(pool_by_sid[s]["difficulty_bucket"]) == "hard_mid"
    }
    opt_b_easy_sids = {
        s for s in option_b_sids if str(pool_by_sid[s]["difficulty_bucket"]) == "easy"
    }
    print(
        f"[t052_optc] loaded_stage2_dialogues={len(all_recs)} "
        f"option_b_dialogues={len(option_b_recs)} option_b_problems={len(option_b_sids)} "
        f"(hard_mid={len(opt_b_hard_sids)}, easy={len(opt_b_easy_sids)})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_4b_model_dir, local_files_only=True, trust_remote_code=False
    )

    qwen4_bases = [x.strip() for x in args.qwen4_api_bases.split(",") if x.strip()]
    if not qwen4_bases:
        raise ValueError("--qwen4-api-bases must be non-empty")
    qwen4_clients = [
        AsyncOpenAI(base_url=b, api_key=args.api_key, timeout=300.0, max_retries=0)
        for b in qwen4_bases
    ]
    qwen4_sems = [asyncio.Semaphore(24) for _ in qwen4_clients]
    graders = [
        Qwen4HybridGrader(client=cli, model=args.qwen4_model_name, semaphore=sem)
        for cli, sem in zip(qwen4_clients, qwen4_sems)
    ]

    # Resumable per-dialogue Option-C cache (0600)
    optc_ckpt = out_dir / "optc_expanded_dialogues.jsonl"
    done_by_key: dict[str, dict[str, Any]] = {}
    if optc_ckpt.is_file():
        with optc_ckpt.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if raw:
                    r = json.loads(raw)
                    done_by_key[str(r["dialogue_key"])] = r

    pending_recs = [
        r for r in option_b_recs if f"{r['source_id']}::{r['dialogue_idx']}" not in done_by_key
    ]
    total_calls = sum(int(r.get("calls", 0)) for r in done_by_key.values())
    total_failures = sum(int(r.get("failures", 0)) for r in done_by_key.values())

    sem = asyncio.Semaphore(int(args.concurrency))
    write_lock = asyncio.Lock()

    async def _run_one(idx: int, rec: Mapping[str, Any]) -> None:
        nonlocal total_calls, total_failures
        sid = str(rec["source_id"])
        d_idx = int(rec.get("dialogue_idx", 0))
        dkey = f"{sid}::{d_idx}"
        p = pool_by_sid[sid]
        slot = idx % len(qwen4_clients)
        async with sem:
            res = await process_optc_dialogue(
                rec,
                gold_answer=str(p["answer"]),
                difficulty_bucket=str(p["difficulty_bucket"]),
                qwen4_client=qwen4_clients[slot],
                qwen4_model=args.qwen4_model_name,
                grader=graders[slot],
                n_candidates=int(args.n_candidates),
                max_turn1_target_tokens=int(args.max_turn1_target_tokens),
                turn2plus_max_think_tokens=int(args.turn2plus_max_think_tokens),
                consistency_num_votes=3,
                consistency_temperature=float(args.consistency_temperature),
                tokenizer=tokenizer,
                semaphore=qwen4_sems[slot],
            )
            row = {
                "dialogue_key": dkey,
                "source_id": sid,
                "dialogue_idx": d_idx,
                "difficulty_bucket": str(p["difficulty_bucket"]),
                **res,
            }
            async with write_lock:
                done_by_key[dkey] = row
                total_calls += int(res["calls"])
                total_failures += int(res["failures"])
                fd = os.open(optc_ckpt, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_done = len(done_by_key)
                n_kept_now = sum(1 for x in done_by_key.values() if x.get("kept"))
                if n_done % 50 == 0 or n_done == len(option_b_recs):
                    print(
                        f"[t052_optc] done={n_done}/{len(option_b_recs)} kept={n_kept_now} "
                        f"calls={total_calls} failures={total_failures}",
                        flush=True,
                    )

    await asyncio.gather(*[_run_one(i, r) for i, r in enumerate(pending_recs)])

    status_counts: dict[str, int] = {}
    kept_dialogues: list[dict[str, Any]] = []
    first_cand_ok_cnt = 0
    tested_cons_cnt = 0
    for rec in option_b_recs:
        dkey = f"{rec['source_id']}::{rec.get('dialogue_idx', 0)}"
        row = done_by_key[dkey]
        st = str(row["status"])
        status_counts[st] = status_counts.get(st, 0) + 1
        if st in ("kept", "discard_spine_inconsistent", "discard_noncompliant_splice"):
            tested_cons_cnt += 1
            if row.get("first_candidate_consistent"):
                first_cand_ok_cnt += 1
        if row.get("kept"):
            kept_dialogues.append(row["dialogue"])

    kept_dialogues.sort(key=lambda d: (str(d["source_id"]), int(d.get("dialogue_idx", 0))))
    kept_sids = {str(d["source_id"]) for d in kept_dialogues}
    kept_hard_sids = kept_sids & opt_b_hard_sids
    kept_easy_sids = kept_sids & opt_b_easy_sids

    t1_body_toks = [int(d["turn1_body_tokens"]) for d in kept_dialogues]
    t1_think_toks = [int(d["turn1_think_tokens"]) for d in kept_dialogues]
    t1_tgt_toks = [int(d["turn1_target_tokens"]) for d in kept_dialogues]
    t2p_think_toks = [
        int(x) for d in kept_dialogues for x in (d.get("turn2plus_think_tokens") or [])
    ]
    t1_think_p50 = _pct(t1_think_toks, 0.50)
    fail_rate = (total_failures / float(total_calls)) if total_calls else 0.0

    gate = evaluate_optc_pre_sft_gate(
        kept_unique_problems=len(kept_sids),
        total_option_b_problems=len(option_b_sids),
        kept_hard_mid_problems=len(kept_hard_sids),
        total_option_b_hard_mid_problems=len(opt_b_hard_sids),
        turn1_think_tokens_p50=t1_think_p50,
        fail_rate=fail_rate,
    )

    teacher_tmpl, teacher_sha = load_author_teacher_prompt_template()
    _, student_sha = load_author_student_prompt_template()
    sft_stats = (
        build_sft_dataset_splits(
            kept_dialogues,
            teacher_prompt_template=teacher_tmpl,
            tokenizer=tokenizer,
            max_seq_length=8192,
            val_problem_ratio=0.05,
            seed=int(args.seed),
            out_dir=sft_v2_dir,
        )
        if kept_dialogues
        else {}
    )

    n_in = len(option_b_recs)
    n_kept = len(kept_dialogues)
    discard_rate = (n_in - n_kept) / float(n_in) if n_in else 0.0
    summary = {
        "stage": "stage3_v2_optc_data",
        "base_model_dir": str(args.base_4b_model_dir),
        "pool_meta": pool_meta,
        "optc_config": {
            "n_candidates": int(args.n_candidates),
            "hard_mid_body_window": [HARD_MID_BODY_MIN_TOKENS, HARD_MID_BODY_MAX_TOKENS],
            "easy_body_window": [EASY_BODY_MIN_TOKENS, EASY_BODY_MAX_TOKENS],
            "max_turn1_target_tokens": int(args.max_turn1_target_tokens),
            "turn2plus_max_think_tokens": int(args.turn2plus_max_think_tokens),
            "consistency_num_votes": 3,
            "consistency_temperature": float(args.consistency_temperature),
        },
        "expansion_filter": {
            "input_option_b_dialogues": n_in,
            "input_option_b_problems": len(option_b_sids),
            "input_option_b_hard_mid_problems": len(opt_b_hard_sids),
            "input_option_b_easy_problems": len(opt_b_easy_sids),
            "kept_dialogues": n_kept,
            "discarded_dialogues": n_in - n_kept,
            "discard_rate": discard_rate,
            "status_counts": dict(sorted(status_counts.items())),
            "tested_consistency_dialogues": tested_cons_cnt,
            "first_candidate_consistency_rate": (
                first_cand_ok_cnt / float(tested_cons_cnt) if tested_cons_cnt else 0.0
            ),
            "kept_unique_problems": len(kept_sids),
            "kept_hard_mid_problems": len(kept_hard_sids),
            "kept_easy_problems": len(kept_easy_sids),
            "all_problem_cov": (len(kept_sids) / float(len(option_b_sids))) if option_b_sids else 0.0,
            "hard_mid_problem_cov": (
                len(kept_hard_sids) / float(len(opt_b_hard_sids)) if opt_b_hard_sids else 0.0
            ),
            "easy_problem_cov": (
                len(kept_easy_sids) / float(len(opt_b_easy_sids)) if opt_b_easy_sids else 0.0
            ),
            "turn1_body_tokens_p50": _pct(t1_body_toks, 0.50),
            "turn1_body_tokens_p90": _pct(t1_body_toks, 0.90),
            "turn1_body_tokens_max": max(t1_body_toks) if t1_body_toks else None,
            "turn1_think_tokens_p50": t1_think_p50,
            "turn1_think_tokens_p90": _pct(t1_think_toks, 0.90),
            "turn1_think_tokens_max": max(t1_think_toks) if t1_think_toks else None,
            "turn1_target_tokens_p50": _pct(t1_tgt_toks, 0.50),
            "turn1_target_tokens_p90": _pct(t1_tgt_toks, 0.90),
            "turn1_target_tokens_max": max(t1_tgt_toks) if t1_tgt_toks else None,
            "turn2plus_think_tokens_p50": _pct(t2p_think_toks, 0.50),
            "turn2plus_think_tokens_p90": _pct(t2p_think_toks, 0.90),
            "turn2plus_think_tokens_max": max(t2p_think_toks) if t2p_think_toks else None,
        },
        "pre_sft_gate": gate,
        "teacher_prompt_sha256": teacher_sha,
        "student_prompt_sha256": student_sha,
        "sft_data_dir": str(sft_v2_dir),
        "sft_stats": sft_stats,
        "calls": total_calls,
        "failures": total_failures,
        "fail_rate": fail_rate,
    }

    sum_path = out_dir / "sft_v2_optc_data_summary.json"
    fd = os.open(sum_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"optc_data_calls: {total_calls}")
    print(f"optc_data_failures: {total_failures}")
    print(f"optc_kept_dialogues: {n_kept}/{n_in}")
    print(f"optc_discard_rate: {discard_rate:.4f}")
    print(f"optc_all_prob_cov: {len(kept_sids)}/{len(option_b_sids)} ({gate['values']['all_problem_cov']:.4f})")
    print(f"optc_hard_prob_cov: {len(kept_hard_sids)}/{len(opt_b_hard_sids)} ({gate['values']['hard_mid_problem_cov']:.4f})")
    print(
        f"optc_turn1_think_p50_p90_max: "
        f"{t1_think_p50}/{summary['expansion_filter']['turn1_think_tokens_p90']}/"
        f"{summary['expansion_filter']['turn1_think_tokens_max']}"
    )
    print(
        f"optc_turn1_target_p50_p90_max: "
        f"{summary['expansion_filter']['turn1_target_tokens_p50']}/"
        f"{summary['expansion_filter']['turn1_target_tokens_p90']}/"
        f"{summary['expansion_filter']['turn1_target_tokens_max']}"
    )
    print(f"optc_pre_sft_gate_passed: {gate['passed']}")
    if not gate["passed"]:
        print(f"optc_pre_sft_gate_failed_checks: {gate['failed_checks']}")
        print("optc_data_status: PRE_SFT_GATE_FAILED_STOP")
        return 3

    print("optc_data_status: SFT_V2_OPTC_DATA_DONE")
    print(f"optc_sft_train_turns: {sft_stats.get('n_train_turns', 0)}")
    print(f"optc_sft_val_turns: {sft_stats.get('n_val_turns', 0)}")
    print(f"optc_sft_truncation_count: {sft_stats.get('truncation_count', 0)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-052 Stage 3 v2 Option-C Data Builder (kit-v11)")
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--shm-work-dir", type=str, required=True)
    ap.add_argument("--out-subdir", type=str, default="stage3_v2_optc")
    ap.add_argument("--base-4b-model-dir", type=str, required=True)
    ap.add_argument("--qwen4-api-bases", type=str, required=True)
    ap.add_argument("--qwen4-model-name", type=str, default="qwen4-35b-a3b")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--n-candidates", type=int, default=2)
    ap.add_argument("--max-turn1-target-tokens", type=int, default=MAX_TURN1_TARGET_TOKENS)
    ap.add_argument("--turn2plus-max-think-tokens", type=int, default=450)
    ap.add_argument("--consistency-temperature", type=float, default=CONSISTENCY_DEFAULT_TEMP)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    return asyncio.run(run_build_sft_v2_optc_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
