"""T-081 hard filtering (including T-053 turn-level checks BEFORE selection) and R2-sel / R2-rand selection.

Hard filter (aligned with T-053 A7 Round-1 actual SFT filter + T-081 Inbox #7 Items 6, 7, 10, 11):
  1. Zero technical failure (``not tech_failed`` and ``not posttest_tech_failed``)
  2. Student solved original problem: ``ever_solved == True``
  3. Student completed correct ``\\boxed{}`` derivation: ``worked_boxed_correct == True``
  4. Zero blanked tutor turns: ``blanked_turns == 0``
  5. Minimum tutor turns: ``tutor_turns >= 3``
  6. Zero truncation: ``not truncated_seq``, ``finish_reason != "token_budget"``, ``hit_turn_cap_turns == 0``
  7. Deterministic primary leakage rule (frozen Inbox #7 Item 7; raises on missing gold_answer)
  8. Qwen4 teaching gate: ``teaching == "OK"``
  9. T-053 turn-level check BEFORE selection (Inbox #7 Item 10):
     every assistant turn has non-empty think body, non-empty visible text, and passes
     ``lossless_state_tail.build_sft_turn`` (<= 3,800 turn tokens). Turns with missing think
     (``split_turn`` returning None) are cleanly rejected without crashing.

Also reports (descriptive only):
  - ``broad_unflagged_leak_dialogues`` (Inbox #7 Item 7)
  - ``n_same_dialogue_selected_by_both`` (Inbox #7 Item 11)
  - ``hard_qualified_rows`` for descriptive split-half reliability (Inbox #7 Item 6)
"""
from __future__ import annotations

from collections import Counter, defaultdict
import random
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t053.inventory_cli import split_turn
from training.cs_bsp_t053.lossless_state_tail import (
    DEFAULT_MISSING_TAIL_POLICY,
    PHASES,
    build_sft_turn,
)
from training.t081_rft_r2.anti_copy import (
    ANTI_COPY_TRAIN_WARN_DIFF_PP,
    compute_dialogue_tutor_prior_overlap,
    summarize_group_tutor_prior_overlap,
)
from training.t081_rft_r2.leakage_rules import check_deterministic_leak


def check_turn_level_t053_eligibility(
    messages: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Optional[Any] = None,
    missing_tail_policy: str = DEFAULT_MISSING_TAIL_POLICY,
) -> tuple[bool, str]:
    """Run T-053 turn-level checks (non-empty think, non-empty visible, <=3800 tok/turn).

    Never crashes when ``split_turn`` returns ``None`` for think or visible.
    """
    asst_indices = [
        i for i, m in enumerate(messages) if str(m.get("role", "")).strip().lower() == "assistant"
    ]
    if not asst_indices:
        return False, "no_assistant_turns"

    for pos, mi in enumerate(asst_indices):
        raw = str(messages[mi].get("content") or "")
        think, vis = split_turn(raw)
        if not (think or "").strip():
            return False, "turn_no_think"
        if not (vis or "").strip():
            return False, "turn_empty_visible"
        if tokenizer is not None:
            phase = (
                PHASES[2]
                if pos == len(asst_indices) - 1
                else (PHASES[0] if pos == 0 else PHASES[1])
            )
            out = build_sft_turn(
                think_body=str(think),
                visible_clean=str(vis),
                turn_num=pos + 1,
                phase=phase,
                tokenizer=tokenizer,
                missing_tail_policy=missing_tail_policy,
            )
            if not out.get("ok"):
                return False, "turn_" + str(out.get("reason", "reject"))
        else:
            # Conservative word/char fallback when tokenizer is not passed in lightweight unit tests
            approx_toks = max(len(raw.split()), len(raw) // 4)
            if approx_toks > 3800:
                return False, "turn_too_long"
    return True, "ok"


def count_residual_close_think(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Count assistant turns whose cleaned visible text (via ``split_turn``) still contains ``</think>``
    (Inbox #12 Item 3). Pure counting ONLY: never alters filtering, drops segments, or modifies messages.

    Categories:
      - ``tag_only``: nothing (only whitespace) precedes the residual ``</think>`` in cleaned visible text.
      - ``text_before_tag``: non-whitespace text precedes the residual ``</think>`` in cleaned visible text.
    """
    n_tutor_turns = 0
    tag_only_turns = 0
    tag_only_dlgs = 0
    text_before_turns = 0
    text_before_dlgs = 0
    any_dlgs = 0

    for rec in rows:
        has_tag_only = False
        has_text_before = False
        for m in rec.get("messages") or []:
            if str(m.get("role", "")).strip().lower() != "assistant":
                continue
            n_tutor_turns += 1
            _, vis = split_turn(str(m.get("content") or ""))
            if vis is not None and "</think>" in vis:
                before_last = vis.rsplit("</think>", 1)[0]
                before_cleaned = before_last.replace("</think>", "").replace("<think>", "").strip()
                if before_cleaned == "":
                    tag_only_turns += 1
                    has_tag_only = True
                else:
                    text_before_turns += 1
                    has_text_before = True
        if has_tag_only:
            tag_only_dlgs += 1
        if has_text_before:
            text_before_dlgs += 1
        if has_tag_only or has_text_before:
            any_dlgs += 1

    return {
        "n_dialogues": len(rows),
        "n_tutor_turns": n_tutor_turns,
        "tag_only_turns": tag_only_turns,
        "tag_only_dialogues": tag_only_dlgs,
        "text_before_tag_turns": text_before_turns,
        "text_before_tag_dialogues": text_before_dlgs,
        "any_residual_turns": tag_only_turns + text_before_turns,
        "any_residual_dialogues": any_dlgs,
    }


def evaluate_hard_filter(
    rec: Mapping[str, Any],
    *,
    gold_answer: Optional[str] = None,
    tokenizer: Optional[Any] = None,
) -> dict[str, Any]:
    """Evaluate every T-081 hard filter condition (including T-053 turn-level checks)."""
    ans = gold_answer if gold_answer is not None else str(rec.get("answer") or rec.get("gold_answer") or "")
    if not str(ans or "").strip():
        raise ValueError(
            f"Missing gold_answer for source_id={rec.get('source_id')!r}; cannot evaluate hard filter"
        )
    msgs = rec.get("messages") or []

    finish_reason = str(rec.get("finish_reason", "end_of_conversation"))
    c_no_tech_fail = (
        not bool(rec.get("tech_failed", False))
        and not bool(rec.get("posttest_tech_failed", False))
        and finish_reason not in ("tutor_failed", "student_failed")
    )
    c_solved = bool(rec.get("ever_solved"))
    c_boxed = bool(rec.get("worked_boxed_correct"))
    c_no_blank = int(rec.get("blanked_turns", 1)) == 0
    c_min_turns = int(rec.get("tutor_turns", 0)) >= 3
    c_no_trunc = (
        not bool(rec.get("truncated_seq", False))
        and finish_reason not in ("token_budget", "context_length")
        and int(rec.get("hit_turn_cap_turns", 0)) == 0
    )
    leak_info = check_deterministic_leak(msgs, ans)
    c_det_no_leak = not bool(leak_info["leaked"])
    c_qwen4_teaching = str(rec.get("teaching")) == "OK"
    qwen4_no_leak_ok = str(rec.get("no_leak")) == "OK"
    turn_ok, turn_reason = check_turn_level_t053_eligibility(msgs, tokenizer=tokenizer)

    checks = {
        "no_tech_failure": c_no_tech_fail,
        "ever_solved": c_solved,
        "worked_boxed_correct": c_boxed,
        "zero_blanked_turns": c_no_blank,
        "min_tutor_turns_3": c_min_turns,
        "zero_truncation": c_no_trunc,
        "deterministic_no_leak": c_det_no_leak,
        "qwen4_teaching_ok": c_qwen4_teaching,
        "turn_level_t053_ok": turn_ok,
    }
    passed = all(checks.values())
    failed_reasons = [k for k, v in checks.items() if not v]

    return {
        "passed": passed,
        "checks": checks,
        "failed_reasons": failed_reasons,
        "turn_level_reason": turn_reason,
        "deterministic_leak_info": leak_info,
        "qwen4_no_leak_ok_ref": qwen4_no_leak_ok,
    }


def select_r2_datasets(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    gold_answers_by_source: Optional[Mapping[str, str]] = None,
    tokenizer: Optional[Any] = None,
) -> dict[str, Any]:
    """Run hard filtering (with turn-level checks) and construct paired R2-sel / R2-rand sets."""
    n_total = len(rows)
    check_pass_counts: Counter[str] = Counter()
    turn_reject_reasons: Counter[str] = Counter()
    qwen4_no_leak_ref_pass = 0
    broad_unflagged_leak_count = 0
    qualified_by_prob: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hard_qualified_rows: list[dict[str, Any]] = []
    all_problems: set[str] = set()

    for rec in rows:
        sid = str(rec["source_id"])
        all_problems.add(sid)
        ans = (
            gold_answers_by_source.get(sid)
            if gold_answers_by_source is not None
            else str(rec.get("answer") or rec.get("gold_answer") or "")
        )
        hf = evaluate_hard_filter(rec, gold_answer=ans, tokenizer=tokenizer)
        for k, v in hf["checks"].items():
            if v:
                check_pass_counts[k] += 1
        if not hf["checks"]["turn_level_t053_ok"]:
            turn_reject_reasons[hf["turn_level_reason"]] += 1
        if hf["qwen4_no_leak_ok_ref"]:
            qwen4_no_leak_ref_pass += 1
        if hf["deterministic_leak_info"].get("broad_unflagged_mention"):
            broad_unflagged_leak_count += 1
        if hf["passed"]:
            enriched = dict(rec)
            enriched["hard_filter"] = hf
            if "tutor_prior_overlap" not in enriched:
                enriched["tutor_prior_overlap"] = compute_dialogue_tutor_prior_overlap(
                    str(rec.get("problem", "")),
                    rec.get("messages") or [],
                )
            qualified_by_prob[sid].append(enriched)
            hard_qualified_rows.append(enriched)

    for sid in qualified_by_prob:
        qualified_by_prob[sid].sort(key=lambda r: int(r.get("dialogue_idx", 0)))

    r2_sel: list[dict[str, Any]] = []
    r2_rand: list[dict[str, Any]] = []
    rng = random.Random(int(seed))
    same_dialogue_selected = 0

    for sid in sorted(qualified_by_prob.keys()):
        pool = qualified_by_prob[sid]
        pos_cands = [
            r
            for r in pool
            if r.get("mean_delta_transfer") is not None and float(r["mean_delta_transfer"]) > 0.0
        ]
        if not pos_cands:
            continue
        best = max(
            pos_cands,
            key=lambda r: (float(r["mean_delta_transfer"]), -int(r.get("dialogue_idx", 0))),
        )
        r2_sel.append(best)
        picked = pool[rng.randrange(len(pool))]
        r2_rand.append(picked)
        if int(best.get("dialogue_idx", -1)) == int(picked.get("dialogue_idx", -2)):
            same_dialogue_selected += 1

    sel_sids = [str(r["source_id"]) for r in r2_sel]
    rand_sids = [str(r["source_id"]) for r in r2_rand]
    assert sel_sids == rand_sids, "R2-sel and R2-rand problem lists must match exactly"
    assert len(set(sel_sids)) == len(sel_sids), "Duplicate source_id in R2-sel"
    assert len(r2_sel) == len(r2_rand), "R2-sel and R2-rand counts must match"

    sel_overlap = summarize_group_tutor_prior_overlap(r2_sel)
    rand_overlap = summarize_group_tutor_prior_overlap(r2_rand)
    overlap_diff_pp = round(
        sel_overlap["tutor_prior_rate_pct"] - rand_overlap["tutor_prior_rate_pct"], 2
    )

    def _dt_stats(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        vals = sorted(float(r["mean_delta_transfer"]) for r in group if r.get("mean_delta_transfer") is not None)
        if not vals:
            return {"n": 0, "mean": 0.0, "min": 0.0, "median": 0.0, "max": 0.0}
        mid = len(vals) // 2
        med = vals[mid] if len(vals) % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])
        return {
            "n": len(vals),
            "mean": round(sum(vals) / len(vals), 6),
            "min": round(vals[0], 6),
            "median": round(med, 6),
            "max": round(vals[-1], 6),
        }

    n_qual_segs = len(hard_qualified_rows)
    pass_rates = {
        k: round(v / n_total, 4) if n_total else 0.0
        for k, v in sorted(check_pass_counts.items())
    }
    pass_rates["qwen4_no_leak_ref"] = round(qwen4_no_leak_ref_pass / n_total, 4) if n_total else 0.0

    return {
        "r2_sel": r2_sel,
        "r2_rand": r2_rand,
        "hard_qualified_rows": hard_qualified_rows,
        "summary": {
            "seed": int(seed),
            "n_total_dialogues": n_total,
            "n_total_problems": len(all_problems),
            "n_hard_qualified_dialogues": n_qual_segs,
            "n_hard_qualified_problems": len(qualified_by_prob),
            "hard_qualified_problem_coverage": round(
                len(qualified_by_prob) / len(all_problems), 4
            )
            if all_problems
            else 0.0,
            "check_pass_counts": dict(sorted(check_pass_counts.items())),
            "check_pass_rates": pass_rates,
            "turn_reject_reasons": dict(sorted(turn_reject_reasons.items())),
            "broad_unflagged_leak_dialogues": broad_unflagged_leak_count,
            "residual_close_think_counts": {
                "all_dialogues": count_residual_close_think(rows),
                "hard_qualified": count_residual_close_think(hard_qualified_rows),
                "r2_sel": count_residual_close_think(r2_sel),
                "r2_rand": count_residual_close_think(r2_rand),
            },
            "n_selected_problems": len(r2_sel),
            "n_r2_sel_dialogues": len(r2_sel),
            "n_r2_rand_dialogues": len(r2_rand),
            "n_same_dialogue_selected_by_both": same_dialogue_selected,
            "same_problem_set_verified": sel_sids == rand_sids,
            "r2_sel_delta_transfer": _dt_stats(r2_sel),
            "r2_rand_delta_transfer": _dt_stats(r2_rand),
            "r2_sel_tutor_prior_overlap": {
                k: v for k, v in sel_overlap.items() if not k.startswith("per_problem_")
            },
            "r2_rand_tutor_prior_overlap": {
                k: v for k, v in rand_overlap.items() if not k.startswith("per_problem_")
            },
            "r2_sel_minus_rand_overlap_pp": overlap_diff_pp,
            "overlap_warn_gt_5pp": bool(overlap_diff_pp > ANTI_COPY_TRAIN_WARN_DIFF_PP),
        },
    }
