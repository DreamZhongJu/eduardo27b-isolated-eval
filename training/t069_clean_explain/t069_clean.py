"""T-069 clean-explanation extraction, re-judging, and RAW/CLEAN slot pairing.

Card v2 specification (frozen):
- Input is ``rejudge.jsonl`` (94 x 8 slots).
- Cut every originally valid explanation at the FIRST ``</think>``, keep only
  the text after it, strip leading/trailing whitespace. Do not edit any text
  and do not regenerate.
- Re-judge validity with T-063's original ``check_explanation_validity``:
  non-empty, visible length <= 8,192 tokens, final ``\\boxed{}`` matches
  ``source_answer``.
- Stop if an originally valid slot lacks ``</think>`` or if ``<think>`` /
  ``</think>`` remains after cutting.
- Pair RAW and CLEAN strictly by ``(source_id, slot)`` keeping ONLY slots valid
  on BOTH sides (no backfill).
- Unified problem set: drop problems with < 6 paired slots from ALL arms; stop
  if > 10 problems are dropped.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

from training.t069_clean_explain.t069_core import (
    EXPLANATIONS_PER_PROBLEM,
    MAX_EXCLUDED_PROBLEMS,
    MAX_VISIBLE_TOKENS,
    MIN_PAIRED_SLOTS,
    assert_no_text_leak,
    ex_arm_name,
)

CLOSE_THINK_TAG = "</think>"
OPEN_THINK_TAG = "<think>"


class CleanExplanationError(RuntimeError):
    """Raised when a clean-explanation stop line is violated."""


def has_think_tag(text: str) -> bool:
    low = str(text or "").lower()
    return (OPEN_THINK_TAG in low) or (CLOSE_THINK_TAG in low)


def strip_first_close_think(raw_text: str) -> dict:
    """Split at the FIRST ``</think>`` and return thinking + stripped clean body."""
    raw = str(raw_text or "")
    idx = raw.find(CLOSE_THINK_TAG)
    if idx < 0:
        return {
            "has_close_think": False,
            "thinking": "",
            "clean": "",
            "residual_think_tag": False,
        }
    thinking = raw[:idx]
    clean = raw[idx + len(CLOSE_THINK_TAG) :].strip()
    return {
        "has_close_think": True,
        "thinking": thinking,
        "clean": clean,
        "residual_think_tag": has_think_tag(clean),
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("empty sample")
    idx = min(n - 1, max(0, int(round(q * (n - 1)))))
    return float(sorted_vals[idx])


def _dist(values: Sequence[Optional[int]]) -> dict:
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
        }
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "median": _percentile(vals, 0.5),
        "p25": _percentile(vals, 0.25),
        "p75": _percentile(vals, 0.75),
        "min": vals[0],
        "max": vals[-1],
    }


def assert_clean_texts_no_think_tags(
    paired_by_sid: Mapping[str, Mapping[int, Mapping[str, Any]]],
) -> int:
    """Assert zero ``<think>`` or ``</think>`` tags in every clean explanation."""
    checked = 0
    for sid, slots in paired_by_sid.items():
        for slot_idx, entry in slots.items():
            clean = str(entry.get("clean_text") or "")
            if has_think_tag(clean):
                raise AssertionError(
                    f"residual thinking tag in clean explanation ({sid}, slot={slot_idx})"
                )
            checked += 1
    return checked


def rejudge_and_pair_explanations(
    *,
    rejudge_records: Sequence[Mapping[str, Any]],
    problems: Mapping[str, Mapping[str, Any]],
    sids: Sequence[str],
    count_tokens: Callable[[str], int],
    boxed_extract: Optional[Callable[[str], str]] = None,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    answer_check: Optional[Callable[[str, str], tuple]] = None,
    expected_slots_per_problem: int = EXPLANATIONS_PER_PROBLEM,
    max_visible_tokens: int = MAX_VISIBLE_TOKENS,
    min_paired_slots: int = MIN_PAIRED_SLOTS,
    max_excluded_problems: int = MAX_EXCLUDED_PROBLEMS,
) -> dict:
    """Cut, re-judge, and pair RAW & CLEAN slots across ``sids``."""
    from training.t063_example_homework.t063_core import check_explanation_validity

    rec_by_sid: dict = {}
    for rec in rejudge_records:
        rec_by_sid[str(rec.get("source_id"))] = rec

    ordered_sids = [str(s) for s in sids]
    expected_slot_set = set(range(1, int(expected_slots_per_problem) + 1))

    problems_present = 0
    problems_missing_record = 0
    problems_bad_slot_layout = 0
    slots_total = 0
    slots_expected = len(ordered_sids) * int(expected_slots_per_problem)

    raw_valid_slots = 0
    raw_valid_inconsistent_explanations_map = 0
    raw_valid_with_close_think = 0
    raw_valid_missing_close_think = 0
    clean_residual_think_tags = 0
    clean_valid_slots = 0
    clean_invalid_slots = 0
    clean_invalid_reasons: dict = {}

    paired_by_sid: dict = {}
    paired_counts_all: dict = {}
    included_sids: list = []
    excluded_sids: list = []

    raw_tokens_all: list = []
    clean_tokens_all: list = []
    thinking_tokens_all: list = []
    paired_clean_tokens: list = []
    paired_raw_tokens: list = []

    for sid in ordered_sids:
        rec = rec_by_sid.get(sid)
        if rec is None:
            problems_missing_record += 1
            paired_counts_all[sid] = 0
            excluded_sids.append(sid)
            continue
        problems_present += 1
        slots = list(rec.get("slots") or [])
        slots_total += len(slots)
        seen_slots: set = set()
        layout_ok = len(slots) == int(expected_slots_per_problem)
        for s in slots:
            slot_num = s.get("slot")
            arm = str(s.get("arm") or "")
            if (
                isinstance(slot_num, int)
                and slot_num in expected_slot_set
                and arm == ex_arm_name(slot_num)
            ):
                seen_slots.add(slot_num)
            else:
                layout_ok = False
        if not layout_ok or seen_slots != expected_slot_set:
            problems_bad_slot_layout += 1

        exp_map = rec.get("explanations") or {}
        source_answer = str(problems[sid]["answer"])
        sid_paired: dict = {}

        for s in sorted(slots, key=lambda x: int(x.get("slot") or 0)):
            slot_num = int(s.get("slot") or 0)
            arm = str(s.get("arm") or ex_arm_name(slot_num))
            raw_vis = s.get("visible")
            raw_summary_valid = bool((s.get("summary") or {}).get("valid"))
            raw_valid = bool(
                raw_summary_valid
                and raw_vis is not None
                and bool(str(raw_vis).strip())
            )
            if not raw_valid:
                continue

            raw_valid_slots += 1
            raw_text = str(raw_vis)
            if exp_map.get(arm) != raw_text:
                raw_valid_inconsistent_explanations_map += 1

            raw_tok = int(count_tokens(raw_text))
            raw_tokens_all.append(raw_tok)

            cut = strip_first_close_think(raw_text)
            if not cut["has_close_think"]:
                raw_valid_missing_close_think += 1
                continue
            raw_valid_with_close_think += 1

            thinking_tok = int(count_tokens(cut["thinking"]))
            thinking_tokens_all.append(thinking_tok)

            clean_text = cut["clean"]
            if cut["residual_think_tag"]:
                clean_residual_think_tags += 1
                continue

            clean_tok = int(count_tokens(clean_text))
            clean_tokens_all.append(clean_tok)

            is_valid, reasons = check_explanation_validity(
                visible=clean_text,
                source_answer=source_answer,
                visible_tokens=clean_tok,
                technical_failure=False,
                unterminated_thinking=False,
                max_visible_tokens=int(max_visible_tokens),
                boxed_extract=boxed_extract,
                verify_fn=verify_fn,
                answer_check=answer_check,
            )
            if is_valid:
                clean_valid_slots += 1
                sid_paired[slot_num] = {
                    "slot": slot_num,
                    "arm": arm,
                    "raw_text": raw_text,
                    "clean_text": clean_text,
                    "raw_tokens": raw_tok,
                    "clean_tokens": clean_tok,
                    "thinking_tokens": thinking_tok,
                }
                paired_clean_tokens.append(clean_tok)
                paired_raw_tokens.append(raw_tok)
            else:
                clean_invalid_slots += 1
                for r in reasons:
                    key = str(r)
                    clean_invalid_reasons[key] = clean_invalid_reasons.get(key, 0) + 1

        paired_counts_all[sid] = len(sid_paired)
        if len(sid_paired) >= int(min_paired_slots):
            included_sids.append(sid)
            paired_by_sid[sid] = sid_paired
        else:
            excluded_sids.append(sid)

    clean_checked = assert_clean_texts_no_think_tags(paired_by_sid)

    slots_complete = bool(
        problems_present == len(ordered_sids)
        and problems_missing_record == 0
        and problems_bad_slot_layout == 0
        and slots_total == slots_expected
        and raw_valid_inconsistent_explanations_map == 0
    )
    close_think_ratio = (
        (raw_valid_with_close_think / raw_valid_slots) if raw_valid_slots else None
    )

    included_paired_counts = {sid: paired_counts_all[sid] for sid in included_sids}
    paired_slots_included = sum(included_paired_counts.values())
    paired_slots_all_problems = sum(paired_counts_all.values())
    ex1_valid_included = sum(1 for sid in included_sids if 1 in paired_by_sid[sid])

    hist_all: dict = {}
    for c in paired_counts_all.values():
        k = str(c)
        hist_all[k] = hist_all.get(k, 0) + 1
    hist_included: dict = {}
    for c in included_paired_counts.values():
        k = str(c)
        hist_included[k] = hist_included.get(k, 0) + 1

    stop_slots_incomplete = not slots_complete
    stop_missing_close_think = raw_valid_missing_close_think > 0
    stop_residual_think_tag = clean_residual_think_tags > 0
    stop_too_many_excluded = len(excluded_sids) > int(max_excluded_problems)
    any_stop = bool(
        stop_slots_incomplete
        or stop_missing_close_think
        or stop_residual_think_tag
        or stop_too_many_excluded
    )

    summary = {
        "problems_input": len(ordered_sids),
        "problems_present": problems_present,
        "problems_missing_record": problems_missing_record,
        "problems_bad_slot_layout": problems_bad_slot_layout,
        "slots_expected": slots_expected,
        "slots_total": slots_total,
        "slots_complete": slots_complete,
        "raw_valid_inconsistent_explanations_map": raw_valid_inconsistent_explanations_map,
        "raw_valid_slots": raw_valid_slots,
        "raw_valid_with_close_think": raw_valid_with_close_think,
        "raw_valid_close_think_ratio": close_think_ratio,
        "raw_valid_missing_close_think": raw_valid_missing_close_think,
        "clean_residual_think_tags": clean_residual_think_tags,
        "clean_valid_slots": clean_valid_slots,
        "clean_invalid_slots": clean_invalid_slots,
        "clean_invalid_reasons": dict(sorted(clean_invalid_reasons.items())),
        "clean_texts_no_think_tags_checked": clean_checked,
        "paired_slots_all_problems": paired_slots_all_problems,
        "paired_slots_included": paired_slots_included,
        "included_problems": len(included_sids),
        "excluded_problems": len(excluded_sids),
        "excluded_sids": list(excluded_sids),
        "min_paired_slots": int(min_paired_slots),
        "max_excluded_problems": int(max_excluded_problems),
        "ex1_valid_included_problems": ex1_valid_included,
        "paired_slots_per_problem_hist_all": dict(
            sorted(hist_all.items(), key=lambda kv: int(kv[0]))
        ),
        "paired_slots_per_problem_hist_included": dict(
            sorted(hist_included.items(), key=lambda kv: int(kv[0]))
        ),
        "paired_slots_per_problem": dict(sorted(included_paired_counts.items())),
        "paired_slot_ids_per_problem": {
            sid: sorted(int(k) for k in paired_by_sid[sid]) for sid in included_sids
        },
        "token_lengths": {
            "raw_valid_all": _dist(raw_tokens_all),
            "clean_cut_all": _dist(clean_tokens_all),
            "thinking_all": _dist(thinking_tokens_all),
            "paired_clean": _dist(paired_clean_tokens),
            "paired_raw": _dist(paired_raw_tokens),
        },
        "stops": {
            "slots_incomplete": stop_slots_incomplete,
            "missing_close_think": stop_missing_close_think,
            "residual_think_tag": stop_residual_think_tag,
            "too_many_excluded": stop_too_many_excluded,
            "any_stop": any_stop,
        },
    }
    assert_no_text_leak(summary)
    return {
        "summary": summary,
        "paired_by_sid": paired_by_sid,
        "included_sids": included_sids,
        "excluded_sids": excluded_sids,
    }
