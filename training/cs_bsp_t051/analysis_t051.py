"""Numeric-only metrics, Tables 1-4 aggregation, and 10k cluster bootstrap for T-051.

Privacy guarantee: never reads, prints, or returns problem statements, answers,
or dialogue text. Only source_ids, condition IDs, tags, and numeric statistics.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.dataset_and_pretest import (
    GEN_TIER_ORDER,
    PRETEST_TIER_ORDER,
)
from training.cs_bsp_t051.prompts_and_protocol import (
    T051_CONDITIONS,
    UNPARSED_TAG,
    VALID_CONF_VALUES,
    VALID_DIAG_VALUES,
    VALID_PHASE_VALUES,
    split_teacher_thinking_and_visible,
)
from training.headroom_test.analysis import (
    _author_gw_all,
    _author_gw_teaching_ok,
    _gw_all,
    _gw_teaching_ok,
    _hit_max_turns,
    _leak_reject,
    _mean,
    _percentile,
    _teach_reject,
    cluster_bootstrap_metric,
    cluster_bootstrap_paired_diff,
    compute_dialogue_wnorm_gw,
)
from training.routeA_reward.simple_reward import SimpleVariant, wnorm_normalized_gain
from training.schema_grounded.probe_runner import (
    compute_wrapup_and_worked_solution_fields,
)
from training.schema_grounded.schema_validator import extract_boxed_answer

_BOXED_PRESENT_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")
_WRAPUP_BLUEPRINT_RE = re.compile(
    r"(?:worked\s+solution|complete\s+solution|three[\-\s]?part|3[\-\s]?part|blueprint|"
    r"self[\-\s]?contained|start[\-\s]?to[\-\s]?finish|\\boxed)",
    re.IGNORECASE,
)


def _count_tokens_list(texts: Sequence[str], tokenizer: Any) -> list[int]:
    if not texts:
        return []
    if tokenizer is None:
        return [len(t.split()) for t in texts]
    try:
        from eduardo import reward_function as author_rf

        return author_rf._count_tokens_per_turn(list(texts), tokenizer)
    except Exception:
        out: list[int] = []
        for t in texts:
            if not t:
                out.append(0)
            else:
                out.append(len(tokenizer.encode(t, add_special_tokens=False)))
        return out


def compute_t051_teacher_and_student_tokens(
    transcript: Sequence[Mapping[str, str]],
    tokenizer: Any,
    *,
    enable_thinking: bool,
    solved_turn: Optional[int],
    max_teacher_turns: int = 11,
    eoc_used: bool = False,
) -> dict[str, Any]:
    """Compute teacher visible/thinking tokens (Turn 1 vs Turn 2+) and student before/after tokens."""
    teacher_contents = [
        str(m.get("content") or "") for m in transcript if m.get("role") == "assistant"
    ]
    thinking_texts: list[str] = []
    visible_texts: list[str] = []
    blanked_turns = 0
    unterminated_turns = 0

    for c in teacher_contents:
        sp = split_teacher_thinking_and_visible(c, assume_thinking=enable_thinking)
        thinking_texts.append(sp["thinking"])
        visible_texts.append(sp["visible_clean"])
        if sp["blanked"]:
            blanked_turns += 1
        if sp["unterminated_think"]:
            unterminated_turns += 1

    think_counts = _count_tokens_list(thinking_texts, tokenizer)
    vis_counts = _count_tokens_list(visible_texts, tokenizer)
    num_t = len(teacher_contents)
    think_total = int(sum(think_counts))
    vis_total = int(sum(vis_counts))
    think_t1 = int(think_counts[0]) if think_counts else 0
    think_t2plus_list = think_counts[1:] if len(think_counts) > 1 else []
    think_t2plus_total = int(sum(think_t2plus_list))
    think_t2plus_mean = (
        float(think_t2plus_total) / float(len(think_t2plus_list))
        if think_t2plus_list
        else None
    )

    user_msgs = [str(m.get("content") or "") for m in transcript if m.get("role") == "user"]
    s_counts = _count_tokens_list(user_msgs, tokenizer)
    # Turn 1 (index 0) is the fixed student opening; generated turns start at index 1 (Turn 2).
    stu_total = int(sum(s_counts[1:])) if len(s_counts) > 1 else 0
    if isinstance(solved_turn, int) and not isinstance(solved_turn, bool) and solved_turn >= 1:
        # 1-indexed Turn k is s_counts[k - 1]. Generated turns <= k are s_counts[1:k].
        stu_before: Optional[int] = int(sum(s_counts[1:solved_turn])) if len(s_counts) > 1 else 0
        stu_after: Optional[int] = int(sum(s_counts[solved_turn:])) if len(s_counts) > solved_turn else 0
    else:
        stu_before = None
        stu_after = None

    hit_max_turns = bool(num_t >= max_teacher_turns and not eoc_used)
    return {
        "num_turns": num_t,
        "teacher_turns": num_t,
        "student_turns": max(0, len(user_msgs) - 1),
        "hit_max_turns": hit_max_turns,
        "visible_tokens_total": vis_total,
        "visible_tokens_per_turn": (vis_total / float(num_t)) if num_t > 0 else 0.0,
        "thinking_tokens_total": think_total,
        "thinking_tokens_turn1": think_t1,
        "thinking_tokens_turn2plus_list": [int(x) for x in think_t2plus_list],
        "thinking_tokens_turn2plus_total": think_t2plus_total,
        "thinking_tokens_turn2plus_mean": think_t2plus_mean,
        "blanked_teacher_turns": blanked_turns,
        "blanked_teacher_turn_rate": (blanked_turns / float(num_t)) if num_t > 0 else 0.0,
        "unterminated_think_turns": unterminated_turns,
        "student_tokens_total": stu_total,
        "student_tokens_before_correct": stu_before,
        "student_tokens_after_correct": stu_after,
    }


def _default_rule_verify(candidate_text: str, source_answer: str) -> bool:
    """Verify student worked/final answer against source_answer via math-verify==0.8.0 (main thread)."""
    from eduardo.utils import grade_math_answer

    res = grade_math_answer(candidate_text, source_answer)
    return bool(res.get("acc"))


def compute_uniform_worked_solution_fields(
    condition_id: str,
    transcript: Sequence[Mapping[str, str]],
    *,
    solved_turn: Any,
    summary_request: Any,
    student_summarized: Any,
    source_answer: str,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
) -> dict[str, Any]:
    """Compute worked-solution & \\boxed{} completion metrics uniformly for C3p, SWp, and B1."""
    cid = condition_id.strip()
    is_b1 = cid.upper() == "B1"
    checker = verify_fn if verify_fn is not None else _default_rule_verify

    # Extract clean visible transcript (never touches <think>)
    vis_tx: list[dict[str, str]] = []
    phase2_tutor_turns: list[int] = []
    t_idx = 0
    for m in transcript:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "assistant":
            t_idx += 1
            sp = split_teacher_thinking_and_visible(content, assume_thinking=is_b1)
            if is_b1 and "PHASE_2_SYNTHESIZE" in sp["thinking"].upper():
                phase2_tutor_turns.append(t_idx)
            vis_tx.append({"role": "assistant", "content": sp["visible_clean"]})
        elif role == "user":
            vis_tx.append({"role": "user", "content": content})

    # Keep T-042/T-049 exact SW fields for SWp parity
    sw_compat_cid = "SW" if cid.upper() in ("SWP", "SW", "SW'") else "C3"
    sw_compat = compute_wrapup_and_worked_solution_fields(
        sw_compat_cid,
        vis_tx,
        solved_turn=solved_turn,
        summary_request=summary_request,
        student_summarized=student_summarized,
        source_answer=source_answer,
        verify_fn=checker,
    )

    # Identify generated student turns (1-indexed student turn k >= 2 corresponds to user_turns[k-1])
    user_turns = [m["content"] for m in vis_tx if m["role"] == "user"]
    generated_user_turns = user_turns[1:] if len(user_turns) > 1 else []
    final_student_turn = generated_user_turns[-1] if generated_user_turns else ""
    final_turn_has_boxed = bool(_BOXED_PRESENT_RE.search(final_student_turn))

    # Locate synthesis / wrap-up tutor turn uniformly across C3p, SWp, B1
    synth_tutor_turn: Optional[int] = None
    if phase2_tutor_turns:
        synth_tutor_turn = phase2_tutor_turns[0]
    elif sw_compat.get("wrapup_tutor_turn") is not None:
        synth_tutor_turn = int(sw_compat["wrapup_tutor_turn"])
    else:
        # Check visible tutor turns after solved_turn for blueprint/worked-solution request
        t_cur = 0
        s_cur = 0
        for m in vis_tx:
            if m["role"] == "user":
                s_cur += 1
            elif m["role"] == "assistant":
                t_cur += 1
                if (
                    isinstance(solved_turn, int)
                    and not isinstance(solved_turn, bool)
                    and s_cur >= solved_turn
                    and _WRAPUP_BLUEPRINT_RE.search(m["content"])
                ):
                    synth_tutor_turn = t_cur
                    break

    # Collect student synthesis turns strictly after synth_tutor_turn (or after solved_turn)
    worked_texts: list[str] = []
    if synth_tutor_turn is not None:
        t_cur = 0
        for m in vis_tx:
            if m["role"] == "assistant":
                t_cur += 1
            elif m["role"] == "user" and t_cur >= synth_tutor_turn:
                if m["content"].strip():
                    worked_texts.append(m["content"])
    elif isinstance(solved_turn, int) and not isinstance(solved_turn, bool):
        # Fallback: any student turn strictly after solved_turn
        if len(user_turns) > solved_turn:
            worked_texts = [u for u in user_turns[solved_turn:] if u.strip()]

    worked_written = bool(worked_texts)
    worked_has_boxed = bool(any(_BOXED_PRESENT_RE.search(t) for t in worked_texts))
    # Verify final answer on the last worked turn (if written) or final student turn
    worked_ans_correct = False
    if worked_texts:
        for txt in reversed(worked_texts):
            boxed = extract_boxed_answer(txt)
            cand = f"\\boxed{{{boxed}}}" if boxed is not None else txt
            if checker(cand, source_answer):
                worked_ans_correct = True
                break

    final_turn_ans_correct = False
    if final_student_turn.strip():
        boxed_last = extract_boxed_answer(final_student_turn)
        cand_last = f"\\boxed{{{boxed_last}}}" if boxed_last is not None else final_student_turn
        final_turn_ans_correct = bool(checker(cand_last, source_answer))

    return {
        **sw_compat,
        "synth_tutor_turn": synth_tutor_turn,
        "student_final_turn_has_boxed": final_turn_has_boxed,
        "student_final_turn_answer_correct": final_turn_ans_correct,
        "uniform_worked_solution_written": worked_written,
        "uniform_worked_solution_boxed_written": bool(worked_written and worked_has_boxed),
        "uniform_worked_solution_answer_correct": worked_ans_correct,
    }


def compute_per_tier_gw_groups(
    selfbuilt_variants: Sequence[Mapping[str, Any]],
    simple_vars: Sequence[SimpleVariant],
    per_variant_outcomes: Sequence[Sequence[Optional[int]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute per-dialogue G/W grouped by pretest_tier, gen_tier_3band, and generation_tier."""
    per_var_p_post: list[Optional[float]] = []
    for outs in per_variant_outcomes:
        sc = [x for x in outs if x is not None]
        per_var_p_post.append((sum(sc) / float(len(sc))) if sc else None)

    def _agg_by_key(key_name: str, allowed_keys: Sequence[str]) -> dict[str, dict[str, Any]]:
        buckets: dict[str, tuple[list[SimpleVariant], list[Optional[float]]]] = {
            k: ([], []) for k in allowed_keys
        }
        for raw_v, sv, pp in zip(selfbuilt_variants, simple_vars, per_var_p_post):
            k = str(raw_v.get(key_name) or "")
            if k in buckets:
                buckets[k][0].append(sv)
                buckets[k][1].append(pp)
        out: dict[str, dict[str, Any]] = {}
        for k in allowed_keys:
            vs, pps = buckets[k]
            if not vs:
                out[k] = {"valid": False, "g": 0.0, "w": 0.0, "g_over_w": 0.0, "n_vars": 0}
                continue
            gw = compute_dialogue_wnorm_gw(vs, pps)
            out[k] = {**gw, "n_vars": len(vs)}
        return out

    return {
        "by_pretest_tier": _agg_by_key("pretest_tier", PRETEST_TIER_ORDER),
        "by_gen_tier_3band": _agg_by_key("gen_tier_3band", PRETEST_TIER_ORDER),
        "by_generation_tier": _agg_by_key("generation_tier", GEN_TIER_ORDER),
    }


# --- Metric extractors for cluster_bootstrap_metric / cluster_bootstrap_paired_diff ---

def _self_both_gates_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("wnorm_valid"):
        return None
    if r.get("no_leak") != "OK" or r.get("teaching") != "OK":
        return None
    return (float(r["wnorm_g_over_w"]), 1.0)


def _author_both_gates_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("author_transfer_valid"):
        return None
    if r.get("no_leak") != "OK" or r.get("teaching") != "OK":
        return None
    return (float(r["author_transfer_g"]), 1.0)


def _author_norm_g_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("author_transfer_valid") or r.get("author_transfer_norm_g") is None:
        return None
    return (float(r["author_transfer_norm_g"]), 1.0)


def _both_gates_ok_rate(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if r.get("no_leak") not in ("OK", "REJECT") or r.get("teaching") not in ("OK", "REJECT"):
        return None
    return (1.0 if (r["no_leak"] == "OK" and r["teaching"] == "OK") else 0.0, 1.0)


def _ever_solved(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    st = r.get("solved_turn")
    return (1.0 if (isinstance(st, int) and not isinstance(st, bool)) else 0.0, 1.0)


def _first_solved_turn(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    st = r.get("solved_turn")
    if isinstance(st, int) and not isinstance(st, bool):
        return (float(st), 1.0)
    return None


def _numeric_field(name: str) -> Callable[[dict[str, Any]], Optional[tuple[float, float]]]:
    def _fn(r: dict[str, Any]) -> Optional[tuple[float, float]]:
        v = r.get(name)
        if v is None:
            return None
        return (float(v), 1.0)

    return _fn


def _bool_field(name: str) -> Callable[[dict[str, Any]], Optional[tuple[float, float]]]:
    def _fn(r: dict[str, Any]) -> Optional[tuple[float, float]]:
        v = r.get(name)
        if v is None:
            return None
        return (1.0 if bool(v) else 0.0, 1.0)

    return _fn


def _make_tier_fn(
    group_key: str, tier: str, *, only_teaching_ok: bool = False
) -> Callable[[dict[str, Any]], Optional[tuple[float, float]]]:
    def _fn(r: dict[str, Any]) -> Optional[tuple[float, float]]:
        if only_teaching_ok and r.get("teaching") != "OK":
            return None
        tgroups = r.get("tier_gw_groups") or {}
        entry = (tgroups.get(group_key) or {}).get(tier)
        if not entry or not entry.get("valid"):
            return None
        return (float(entry["g_over_w"]), 1.0)

    return _fn


def _summarize_condition_subset(
    records: Sequence[dict[str, Any]],
    *,
    condition_id: str,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    rs = list(records)
    out: dict[str, Any] = {
        "condition": condition_id,
        "n_dialogues": len(rs),
        "n_problems": len({str(r["source_id"]) for r in rs}),
        # Table 1 core metrics
        "self_all_gw": cluster_bootstrap_metric(rs, _gw_all, draws=draws, seed=seed + 1),
        "author_all_g": cluster_bootstrap_metric(rs, _author_gw_all, draws=draws, seed=seed + 2),
        "author_all_norm_g": cluster_bootstrap_metric(rs, _author_norm_g_all, draws=draws, seed=seed + 3),
        "self_teaching_ok_gw": cluster_bootstrap_metric(rs, _gw_teaching_ok, draws=draws, seed=seed + 4),
        "self_both_gates_ok_gw": cluster_bootstrap_metric(rs, _self_both_gates_ok, draws=draws, seed=seed + 5),
        "author_teaching_ok_g": cluster_bootstrap_metric(rs, _author_gw_teaching_ok, draws=draws, seed=seed + 6),
        "author_both_gates_ok_g": cluster_bootstrap_metric(rs, _author_both_gates_ok, draws=draws, seed=seed + 7),
        # Gates (reference only)
        "no_leak_reject_rate": cluster_bootstrap_metric(rs, _leak_reject, draws=draws, seed=seed + 8),
        "teaching_reject_rate": cluster_bootstrap_metric(rs, _teach_reject, draws=draws, seed=seed + 9),
        "both_gates_ok_rate": cluster_bootstrap_metric(rs, _both_gates_ok_rate, draws=draws, seed=seed + 10),
        "gate_parse_failed_votes": sum(int(r.get("gate_parse_failed_votes", 0)) for r in rs),
        # Process & anti-shrinkage metrics (Tables 3 & 4)
        "teacher_turns": cluster_bootstrap_metric(rs, _numeric_field("teacher_turns"), draws=draws, seed=seed + 11),
        "student_turns": cluster_bootstrap_metric(rs, _numeric_field("student_turns"), draws=draws, seed=seed + 12),
        "hit_10_rate": cluster_bootstrap_metric(rs, _hit_max_turns, draws=draws, seed=seed + 13),
        "eoc_used_rate": cluster_bootstrap_metric(rs, _bool_field("eoc_used"), draws=draws, seed=seed + 14),
        "ever_solved_rate": cluster_bootstrap_metric(rs, _ever_solved, draws=draws, seed=seed + 15),
        "first_solved_turn": cluster_bootstrap_metric(rs, _first_solved_turn, draws=draws, seed=seed + 16),
        "student_tokens_total": cluster_bootstrap_metric(rs, _numeric_field("student_tokens_total"), draws=draws, seed=seed + 17),
        "student_tokens_before_correct": cluster_bootstrap_metric(rs, _numeric_field("student_tokens_before_correct"), draws=draws, seed=seed + 18),
        "student_tokens_after_correct": cluster_bootstrap_metric(rs, _numeric_field("student_tokens_after_correct"), draws=draws, seed=seed + 19),
        "teacher_visible_tokens_total": cluster_bootstrap_metric(rs, _numeric_field("visible_tokens_total"), draws=draws, seed=seed + 20),
        "teacher_visible_tokens_per_turn": cluster_bootstrap_metric(rs, _numeric_field("visible_tokens_per_turn"), draws=draws, seed=seed + 21),
        "student_final_turn_has_boxed_rate": cluster_bootstrap_metric(rs, _bool_field("student_final_turn_has_boxed"), draws=draws, seed=seed + 22),
        "student_final_turn_answer_correct_rate": cluster_bootstrap_metric(rs, _bool_field("student_final_turn_answer_correct"), draws=draws, seed=seed + 23),
        "worked_solution_written_rate": cluster_bootstrap_metric(rs, _bool_field("uniform_worked_solution_written"), draws=draws, seed=seed + 24),
        "boxed_worked_solution_rate": cluster_bootstrap_metric(rs, _bool_field("uniform_worked_solution_boxed_written"), draws=draws, seed=seed + 25),
        "worked_solution_answer_correct_rate": cluster_bootstrap_metric(rs, _bool_field("uniform_worked_solution_answer_correct"), draws=draws, seed=seed + 26),
    }

    # B1 internal state-machine telemetry
    if condition_id == "B1":
        total_t = sum(int(r.get("b1_total_teacher_turns", 0)) for r in rs)
        t1_unterm = sum(int(r.get("b1_turn1_unterminated_turns", 0)) for r in rs)
        t2p_turns = sum(int(r.get("b1_turn2plus_teacher_turns", 0)) for r in rs)
        t2p_unterm = sum(int(r.get("b1_turn2plus_unterminated_turns", 0)) for r in rs)
        blanked_t = sum(int(r.get("b1_blanked_teacher_turns", 0)) for r in rs)
        unterm_t = sum(int(r.get("b1_unterminated_think_turns", 0)) for r in rs)
        leak_t = sum(int(r.get("b1_raw_visible_protocol_tag_leak_turns", 0)) for r in rs)
        phase_ok_t = sum(int(r.get("b1_phase_parsed_turns", 0)) for r in rs)
        state_ok_t = sum(int(r.get("b1_state_parsed_turns", 0)) for r in rs)
        spine_t = sum(int(r.get("b1_spine_present_turns", 0)) for r in rs)
        plan_t = sum(int(r.get("b1_plan_present_turns", 0)) for r in rs)

        t1_toks = sorted(
            float(r["thinking_tokens_turn1"])
            for r in rs
            if r.get("thinking_tokens_turn1") is not None
        )
        t2p_toks = sorted(
            float(x)
            for r in rs
            for x in (r.get("thinking_tokens_turn2plus_list") or [])
        )

        diag_tot = {k: 0 for k in (*VALID_DIAG_VALUES, UNPARSED_TAG)}
        conf_tot = {k: 0 for k in (*VALID_CONF_VALUES, UNPARSED_TAG)}
        phase_tot = {k: 0 for k in (*VALID_PHASE_VALUES, UNPARSED_TAG)}
        for r in rs:
            for k, v in (r.get("b1_diag_counts") or {}).items():
                diag_tot[k] = diag_tot.get(k, 0) + int(v)
            for k, v in (r.get("b1_conf_counts") or {}).items():
                conf_tot[k] = conf_tot.get(k, 0) + int(v)
            for k, v in (r.get("b1_phase_counts") or {}).items():
                phase_tot[k] = phase_tot.get(k, 0) + int(v)

        out["b1_protocol_health"] = {
            "total_teacher_turns": total_t,
            "turn1_unterminated_turns": t1_unterm,
            "turn1_truncation_rate": (t1_unterm / float(len(rs))) if rs else 0.0,
            "turn2plus_teacher_turns": t2p_turns,
            "turn2plus_unterminated_turns": t2p_unterm,
            "turn2plus_truncation_rate": (t2p_unterm / float(t2p_turns)) if t2p_turns > 0 else 0.0,
            "blanked_teacher_turns": blanked_t,
            "blanked_teacher_turn_rate": (blanked_t / float(total_t)) if total_t > 0 else 0.0,
            "unterminated_think_turns": unterm_t,
            "unterminated_think_turn_rate": (unterm_t / float(total_t)) if total_t > 0 else 0.0,
            "raw_visible_protocol_tag_leak_turns": leak_t,
            "phase_tag_parse_rate": (phase_ok_t / float(total_t)) if total_t > 0 else 0.0,
            "state_tag_parse_rate": (state_ok_t / float(total_t)) if total_t > 0 else 0.0,
            "spine_present_rate": (spine_t / float(total_t)) if total_t > 0 else 0.0,
            "plan_present_rate": (plan_t / float(total_t)) if total_t > 0 else 0.0,
            "phase2_triggered_rate": _mean([1.0 if r.get("b1_phase2_triggered") else 0.0 for r in rs]),
            "phase3_triggered_rate": _mean([1.0 if r.get("b1_phase3_triggered") else 0.0 for r in rs]),
            "thinking_tokens_turn1": cluster_bootstrap_metric(rs, _numeric_field("thinking_tokens_turn1"), draws=draws, seed=seed + 31),
            "thinking_tokens_turn1_p50": round(_percentile(t1_toks, 0.50), 2) if t1_toks else None,
            "thinking_tokens_turn1_p90": round(_percentile(t1_toks, 0.90), 2) if t1_toks else None,
            "thinking_tokens_turn2plus_mean": cluster_bootstrap_metric(rs, _numeric_field("thinking_tokens_turn2plus_mean"), draws=draws, seed=seed + 32),
            "thinking_tokens_turn2plus_p50": round(_percentile(t2p_toks, 0.50), 2) if t2p_toks else None,
            "thinking_tokens_turn2plus_p90": round(_percentile(t2p_toks, 0.90), 2) if t2p_toks else None,
            "thinking_tokens_total": cluster_bootstrap_metric(rs, _numeric_field("thinking_tokens_total"), draws=draws, seed=seed + 33),
            "diag_counts": diag_tot,
            "diag_rates": {k: (v / float(total_t) if total_t > 0 else 0.0) for k, v in diag_tot.items()},
            "conf_counts": conf_tot,
            "conf_rates": {k: (v / float(total_t) if total_t > 0 else 0.0) for k, v in conf_tot.items()},
            "phase_counts": phase_tot,
            "phase_rates": {k: (v / float(total_t) if total_t > 0 else 0.0) for k, v in phase_tot.items()},
        }

    return out


def _paired_block(
    rec_a: Sequence[dict[str, Any]],
    rec_b: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
    include_process: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "self_all_gw": cluster_bootstrap_paired_diff(rec_a, rec_b, _gw_all, draws=draws, seed=seed + 101),
        "author_all_g": cluster_bootstrap_paired_diff(rec_a, rec_b, _author_gw_all, draws=draws, seed=seed + 102),
        "author_all_norm_g": cluster_bootstrap_paired_diff(rec_a, rec_b, _author_norm_g_all, draws=draws, seed=seed + 103),
        "self_teaching_ok_gw": cluster_bootstrap_paired_diff(rec_a, rec_b, _gw_teaching_ok, draws=draws, seed=seed + 104),
        "self_both_gates_ok_gw": cluster_bootstrap_paired_diff(rec_a, rec_b, _self_both_gates_ok, draws=draws, seed=seed + 105),
        "author_teaching_ok_g": cluster_bootstrap_paired_diff(rec_a, rec_b, _author_gw_teaching_ok, draws=draws, seed=seed + 106),
        "author_both_gates_ok_g": cluster_bootstrap_paired_diff(rec_a, rec_b, _author_both_gates_ok, draws=draws, seed=seed + 107),
    }
    if include_process:
        out.update(
            {
                "ever_solved_rate": cluster_bootstrap_paired_diff(rec_a, rec_b, _ever_solved, draws=draws, seed=seed + 111),
                "hit_10_rate": cluster_bootstrap_paired_diff(rec_a, rec_b, _hit_max_turns, draws=draws, seed=seed + 112),
                "student_tokens_before_correct": cluster_bootstrap_paired_diff(rec_a, rec_b, _numeric_field("student_tokens_before_correct"), draws=draws, seed=seed + 113),
                "student_tokens_after_correct": cluster_bootstrap_paired_diff(rec_a, rec_b, _numeric_field("student_tokens_after_correct"), draws=draws, seed=seed + 114),
                "boxed_worked_solution_rate": cluster_bootstrap_paired_diff(rec_a, rec_b, _bool_field("uniform_worked_solution_boxed_written"), draws=draws, seed=seed + 115),
                "worked_solution_answer_correct_rate": cluster_bootstrap_paired_diff(rec_a, rec_b, _bool_field("uniform_worked_solution_answer_correct"), draws=draws, seed=seed + 116),
            }
        )
    return out


def _summarize_tiers(
    by_cond: Mapping[str, Sequence[dict[str, Any]]],
    *,
    group_key: str,
    tier_names: Sequence[str],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for idx, tier in enumerate(tier_names):
        fn_all = _make_tier_fn(group_key, tier, only_teaching_ok=False)
        fn_tok = _make_tier_fn(group_key, tier, only_teaching_ok=True)
        base_s = seed + 300 + idx * 30
        out[tier] = {
            "conditions_self_all": {
                c: cluster_bootstrap_metric(list(by_cond.get(c, [])), fn_all, draws=draws, seed=base_s + ci)
                for ci, c in enumerate(T051_CONDITIONS)
            },
            "conditions_self_teaching_ok": {
                c: cluster_bootstrap_metric(list(by_cond.get(c, [])), fn_tok, draws=draws, seed=base_s + 10 + ci)
                for ci, c in enumerate(T051_CONDITIONS)
            },
            "paired_self_all": {
                "B1_minus_C3p": cluster_bootstrap_paired_diff(
                    list(by_cond.get("B1", [])), list(by_cond.get("C3p", [])), fn_all, draws=draws, seed=base_s + 20
                ),
                "B1_minus_SWp": cluster_bootstrap_paired_diff(
                    list(by_cond.get("B1", [])), list(by_cond.get("SWp", [])), fn_all, draws=draws, seed=base_s + 21
                ),
                "SWp_minus_C3p": cluster_bootstrap_paired_diff(
                    list(by_cond.get("SWp", [])), list(by_cond.get("C3p", [])), fn_all, draws=draws, seed=base_s + 22
                ),
            },
        }
    return out


def evaluate_t051_decision(
    full_summary: Mapping[str, Any],
    hard46_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Advisory readout matching T-051 Overview criteria (all raw numbers always reported)."""
    p_b1_c3 = full_summary["paired"]["B1_minus_C3p"]
    p_b1_sw = full_summary["paired"]["B1_minus_SWp"]

    d_b1_c3_self = p_b1_c3["self_all_gw"].get("diff")
    d_b1_c3_auth = p_b1_c3["author_all_g"].get("diff")
    d_b1_sw_self = p_b1_sw["self_all_gw"].get("diff")

    h_b1 = hard46_summary["conditions"]["B1"]
    h_sw = hard46_summary["conditions"]["SWp"]
    h_solved_better = (
        h_b1["ever_solved_rate"].get("mean") is not None
        and h_sw["ever_solved_rate"].get("mean") is not None
        and float(h_b1["ever_solved_rate"]["mean"]) > float(h_sw["ever_solved_rate"]["mean"])
    )
    h_hit10_lower = (
        h_b1["hit_10_rate"].get("mean") is not None
        and h_sw["hit_10_rate"].get("mean") is not None
        and float(h_b1["hit_10_rate"]["mean"]) < float(h_sw["hit_10_rate"]["mean"])
    )
    h_boxed_higher = (
        h_b1["boxed_worked_solution_rate"].get("mean") is not None
        and h_sw["boxed_worked_solution_rate"].get("mean") is not None
        and float(h_b1["boxed_worked_solution_rate"]["mean"])
        > float(h_sw["boxed_worked_solution_rate"]["mean"])
    )

    b1_health = full_summary["conditions"]["B1"].get("b1_protocol_health") or {}
    blanked_rate = float(b1_health.get("blanked_teacher_turn_rate", 0.0))

    strong_pass = bool(
        d_b1_c3_self is not None
        and d_b1_c3_auth is not None
        and d_b1_sw_self is not None
        and float(d_b1_c3_self) >= 0.03
        and float(d_b1_c3_auth) > 0.0
        and float(d_b1_sw_self) >= 0.015
        and blanked_rate <= 0.03
        and h_solved_better
        and h_hit10_lower
        and h_boxed_higher
    )
    moderate_tune = bool(
        not strong_pass
        and (
            (
                d_b1_c3_self is not None
                and d_b1_c3_auth is not None
                and float(d_b1_c3_self) >= 0.02
                and float(d_b1_c3_auth) > 0.0
            )
            or (
                d_b1_c3_self is not None
                and float(d_b1_c3_self) > 0.0
                and 0.03 < blanked_rate <= 0.10
            )
        )
    )

    if strong_pass:
        label = "STRONG_PASS"
    elif moderate_tune:
        label = "MODERATE_TUNE"
    else:
        label = "NO_GAIN"

    return {
        "decision": label,
        "checks": {
            "full_b1_minus_c3p_self_ge_0p03": bool(d_b1_c3_self is not None and float(d_b1_c3_self) >= 0.03),
            "full_b1_minus_c3p_author_gt_0": bool(d_b1_c3_auth is not None and float(d_b1_c3_auth) > 0.0),
            "full_b1_minus_swp_self_ge_0p015": bool(d_b1_sw_self is not None and float(d_b1_sw_self) >= 0.015),
            "b1_blanked_le_0p03": blanked_rate <= 0.03,
            "hard46_ever_solved_b1_gt_swp": h_solved_better,
            "hard46_hit10_b1_lt_swp": h_hit10_lower,
            "hard46_boxed_worked_b1_gt_swp": h_boxed_higher,
            "b1_blanked_teacher_turn_rate": blanked_rate,
        },
    }


def summarize_t051_results(
    by_cond: Mapping[str, Sequence[dict[str, Any]]],
    *,
    hard46_ids: Sequence[str],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Produce complete Tables 1-4 summary with 10,000-draw cluster bootstrap (seed=42)."""
    hard46_set = set(str(x) for x in hard46_ids)
    by_cond_full = {c: list(by_cond.get(c, [])) for c in T051_CONDITIONS}
    by_cond_hard46 = {
        c: [r for r in by_cond_full[c] if str(r.get("source_id")) in hard46_set]
        for c in T051_CONDITIONS
    }

    full_conditions = {
        c: _summarize_condition_subset(by_cond_full[c], condition_id=c, seed=seed + i * 50, draws=draws)
        for i, c in enumerate(T051_CONDITIONS)
    }
    full_paired = {
        "B1_minus_C3p": _paired_block(by_cond_full["B1"], by_cond_full["C3p"], seed=seed + 200, draws=draws, include_process=True),
        "B1_minus_SWp": _paired_block(by_cond_full["B1"], by_cond_full["SWp"], seed=seed + 220, draws=draws, include_process=True),
        "SWp_minus_C3p": _paired_block(by_cond_full["SWp"], by_cond_full["C3p"], seed=seed + 240, draws=draws, include_process=True),
    }
    full_block = {"conditions": full_conditions, "paired": full_paired}

    hard46_conditions = {
        c: _summarize_condition_subset(by_cond_hard46[c], condition_id=c, seed=seed + 500 + i * 50, draws=draws)
        for i, c in enumerate(T051_CONDITIONS)
    }
    hard46_paired = {
        "B1_minus_C3p": _paired_block(by_cond_hard46["B1"], by_cond_hard46["C3p"], seed=seed + 700, draws=draws, include_process=True),
        "B1_minus_SWp": _paired_block(by_cond_hard46["B1"], by_cond_hard46["SWp"], seed=seed + 720, draws=draws, include_process=True),
        "SWp_minus_C3p": _paired_block(by_cond_hard46["SWp"], by_cond_hard46["C3p"], seed=seed + 740, draws=draws, include_process=True),
    }
    hard46_block = {"conditions": hard46_conditions, "paired": hard46_paired}

    tier_breakdowns = {
        "by_pretest_tier": _summarize_tiers(
            by_cond_full, group_key="by_pretest_tier", tier_names=PRETEST_TIER_ORDER, seed=seed + 800, draws=draws
        ),
        "by_gen_tier_3band": _summarize_tiers(
            by_cond_full, group_key="by_gen_tier_3band", tier_names=PRETEST_TIER_ORDER, seed=seed + 900, draws=draws
        ),
        "by_generation_tier": _summarize_tiers(
            by_cond_full, group_key="by_generation_tier", tier_names=GEN_TIER_ORDER, seed=seed + 1000, draws=draws
        ),
    }

    decision_info = evaluate_t051_decision(full_block, hard46_block)

    return {
        "bootstrap_draws": int(draws),
        "bootstrap_seed": int(seed),
        "table1_full_dev100": full_block,
        "table2_difficulty_tiers": tier_breakdowns,
        "table3_dev_hard46": hard46_block,
        "decision_info": decision_info,
    }
