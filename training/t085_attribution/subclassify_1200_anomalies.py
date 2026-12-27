"""T-085 Read-Only CPU Sub-Classification of All 8,037 Teacher Turns & 11 Anomalies (补审第二节).

Strictly read-only (0 GPU, 0 model calls, 0 hashes, 0 raw text printed):
  1. Classifies every teacher turn where ``<think>`` appears (the 7 A7 cases + full scan):
     before first ``</think>``, after first ``</think>`` (closed vs unclosed), or unclosed
     with no ``</think>``; split by final unseen turn (末轮_学生未见) vs non-final seen turn
     (非末轮_学生已见).
  2. Classifies every turn where rollout ``strip_teacher_controls_local`` != T/B visible text
     (the 3 mismatch turns + full scan): whether ONLY format tags/markers/whitespace were
     removed vs substantive text content removed (closed memory block, protocol line, text
     before extra ``</think>``, text after extra ``<think>``, other); split by 末轮 vs 非末轮.
  3. Scans ALL 8,037 teacher turns for thinking leakage into T/B (even when rollout and T/B
     both leaked it!): structural thinking leak, private/protocol/think header leak, and
     tutor self-talk heuristic; split by 末轮 vs 非末轮.
  4. Deduplicates affected dialogues per arm (A7/Eduardo/Echo), reports anonymous registry
     keys (arm, source_id, dialogue_idx, turn_idx — ZERO text), and audits ``assume_thinking``
     field presence & value across all 1,200 dialogue records.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    END_OF_CONVERSATION,
    FORBIDDEN_VISIBLE_PRIVATE_TOKENS,
    strip_teacher_controls_local,
)
from training.t085_attribution.config import (
    EXPECTED_DIALOGUES_PER_ARM,
    PRO5000_BASE,
    T085_ARMS_ORDER,
    T085_SOURCE_ARM_ID,
    assert_no_forbidden_t085_path,
)
from training.t085_attribution.posttest import (
    EXTRA_FORBIDDEN_POSTTEST_TOKENS,
    build_posttest_messages_B,
    build_posttest_messages_T,
)
from training.t085_attribution.preflight_1200_check import (
    _MEMORY_BLOCK_RE,
    _PROTOCOL_BLOCK_RE,
    _PROTOCOL_MARKER_RE,
    _RESIDUAL_TAG_RE,
    _THINK_BLOCK_RE,
    _has_abnormal_text_before_think,
    _load_dialogues_readonly,
)

_ONLY_TAG_TOKENS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<cs_bsp_memory>",
    "</cs_bsp_memory>",
    "<cs_bsp_protocol>",
    "</cs_bsp_protocol>",
    END_OF_CONVERSATION,
    "[Spine]",
    "[Phase]",
    "[Check]",
    "[Next]",
    "[Mode]",
)

_THINK_OR_PROTOCOL_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:Thinking Process:|\[(?:Spine|Phase|Check|Next|Mode)\])",
    flags=re.IGNORECASE,
)

_META_TUTOR_SELF_TALK_RE = re.compile(
    r"\b(?:"
    r"thinking process|"
    r"the student(?:'s| is| has| got| seems| did| tried| wrote| already| correctly| incorrectly)|"
    r"my goal is to|"
    r"i need to guide the student|"
    r"i should (?:ask|guide|prompt|check if) the student|"
    r"do not give away the (?:final )?answer"
    r")\b",
    flags=re.IGNORECASE,
)


def _strip_only_tag_tokens_and_ws(text: str) -> str:
    s = str(text or "")
    for tok in _ONLY_TAG_TOKENS:
        s = s.replace(tok, "")
    return re.sub(r"\s+", " ", s).strip()


def _classify_open_think_position(raw: str) -> Optional[str]:
    """Classify where ``<think>`` appears relative to ``</think>`` in a raw teacher turn."""
    if "<think>" not in raw:
        return None
    i_open = raw.find("<think>")
    i_close = raw.find("</think>")
    if i_close == -1:
        if raw[:i_open].strip():
            return "no_close_think_with_pre_text"
        return "no_close_think_empty_pre"
    if i_open < i_close:
        if raw[:i_open].strip():
            return "before_first_close_with_pre_text"
        return "before_first_close_empty_pre"
    # First </think> comes BEFORE <think>
    tail_after_open = raw[i_open + len("<think>") :]
    if "</think>" in tail_after_open:
        return "after_first_close_reclosed"
    return "after_first_close_unclosed"


def _classify_mismatch_diff(
    raw: str,
    rollout_seen: str,
    tb_visible: str,
) -> dict[str, Any]:
    """Classify what differed between rollout ``strip_teacher_controls_local`` and T/B visible text."""
    norm_roll = _strip_only_tag_tokens_and_ws(rollout_seen)
    norm_tb = _strip_only_tag_tokens_and_ws(tb_visible)
    only_format_or_ws = bool(norm_roll == norm_tb)

    # Identify exact structural cause of removal (ZERO raw text in output)
    causes: list[str] = []
    if _MEMORY_BLOCK_RE.search(rollout_seen):
        causes.append("removed_closed_memory_block")
    if _PROTOCOL_BLOCK_RE.search(rollout_seen):
        causes.append("removed_closed_protocol_block")
    if _PROTOCOL_MARKER_RE.search(rollout_seen):
        causes.append("removed_protocol_marker_or_line")
    if "</think>" in rollout_seen:
        causes.append("extra_close_think_in_rollout_seen")
    if "<think>" in rollout_seen:
        causes.append("extra_open_think_in_rollout_seen")
    if END_OF_CONVERSATION in rollout_seen:
        causes.append("eoc_in_rollout_seen")
    if not causes:
        causes.append("other_sanitization_diff")

    return {
        "only_format_tags_and_whitespace": only_format_or_ws,
        "substantive_text_removed_or_changed": not only_format_or_ws,
        "causes": causes,
        "rollout_len_chars": len(rollout_seen),
        "tb_len_chars": len(tb_visible),
        "char_len_delta": len(rollout_seen) - len(tb_visible),
        "non_tag_chars_delta": len(norm_roll) - len(norm_tb),
    }


def _check_thinking_leak_in_tb(
    raw: str,
    tb_visible: str,
    *,
    assume_thinking: bool = True,
) -> dict[str, bool]:
    """Check whether thinking text leaked into T/B visible output (even if rollout also leaked)."""
    leaked_pre_think_before_first_close = False
    leaked_unclosed_think_prefix = False
    leaked_between_multiple_close_thinks = False

    if assume_thinking and tb_visible:
        i_open = raw.find("<think>")
        i_close = raw.find("</think>")
        raw_no_blocks = _THINK_BLOCK_RE.sub("", raw)
        has_remaining_close = "</think>" in raw_no_blocks

        # Case 1 (exact structural condition):
        # When raw begins with thinking text (assume_thinking=True) and contains <think> before
        # any </think>, _THINK_BLOCK_RE removes <think>...</think>. If NO </think> remains after
        # removing paired blocks, strip_teacher_controls keeps raw[:i_open] verbatim in visible text!
        if i_open != -1 and (i_close == -1 or i_open < i_close):
            pre_txt = raw[:i_open].strip()
            if pre_txt and not has_remaining_close:
                if i_close != -1:
                    leaked_pre_think_before_first_close = True
                else:
                    leaked_unclosed_think_prefix = True

        # Case 2: Multiple </think> tags where text between 1st and last </think> remains in tb_visible
        # (only after paired <think>...</think> blocks are removed so normal re-closed blocks don't false-hit).
        if raw_no_blocks.count("</think>") >= 2:
            first_c = raw_no_blocks.find("</think>")
            last_c = raw_no_blocks.rfind("</think>")
            between = re.sub(r"\s+", " ", raw_no_blocks[first_c + len("</think>") : last_c]).strip()
            tb_norm = re.sub(r"\s+", " ", tb_visible).strip()
            if between and between[:40] in tb_norm:
                leaked_between_multiple_close_thinks = True

    has_residual_xml = bool(
        _RESIDUAL_TAG_RE.search(tb_visible)
        or any(tok in tb_visible for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS + EXTRA_FORBIDDEN_POSTTEST_TOKENS)
    )
    has_header = bool(_THINK_OR_PROTOCOL_HEADER_RE.search(tb_visible))
    has_meta_self_talk = bool(_META_TUTOR_SELF_TALK_RE.search(tb_visible))

    structural_think_leak = bool(
        leaked_pre_think_before_first_close
        or leaked_unclosed_think_prefix
        or has_residual_xml
        or has_header
    )
    return {
        "structural_think_leak": structural_think_leak,
        "leaked_pre_think_before_first_close": leaked_pre_think_before_first_close,
        "leaked_unclosed_think_prefix": leaked_unclosed_think_prefix,
        "leaked_between_multiple_close_thinks": leaked_between_multiple_close_thinks,
        "residual_xml_or_private_token_in_tb": has_residual_xml,
        "protocol_or_think_header_in_tb": has_header,
        "meta_tutor_self_talk_heuristic": has_meta_self_talk,
    }


def _author_strip_teacher_controls(raw: str, *, assume_thinking: bool = True) -> Optional[str]:
    """Call upstream ``eduardo.utils.strip_teacher_controls`` if available."""
    try:
        from eduardo.utils import strip_teacher_controls as author_strip

        return str(author_strip(raw, assume_thinking=assume_thinking))
    except Exception:
        return None


def run_subclassify_1200(
    *,
    dialogues_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    expected_dialogues_per_arm: int = EXPECTED_DIALOGUES_PER_ARM,
) -> dict[str, Any]:
    """Run all 4 sub-classification items across all 8,037 teacher turns (counts ONLY)."""
    author_fn_available = _author_strip_teacher_controls("<think>x</think>y", assume_thinking=True) is not None

    assume_thinking_audit: dict[str, dict[str, int]] = {}
    item1_open_think_counts: dict[str, dict[str, Any]] = {}
    item2_mismatch_counts: dict[str, dict[str, Any]] = {}
    item3_all_turns_think_leak: dict[str, dict[str, dict[str, int]]] = {}
    author_fn_diff_counts: dict[str, dict[str, int]] = {}

    affected_dialogue_keys_by_arm: dict[str, set[tuple[str, int]]] = {a: set() for a in T085_ARMS_ORDER}
    affected_problem_ids_by_arm: dict[str, set[str]] = {a: set() for a in T085_ARMS_ORDER}
    turn_registry: list[dict[str, Any]] = []

    total_dialogues = 0
    total_teacher_turns = 0
    total_final_unseen_turns = 0
    total_nonfinal_seen_turns = 0
    total_tb_internal_mismatch = 0

    for arm in T085_ARMS_ORDER:
        dlgs = list(dialogues_by_arm.get(arm) or [])
        at_c = {"present_true": 0, "present_false": 0, "missing": 0, "other": 0}
        i1_c: dict[str, Counter[str]] = {"final_unseen": Counter(), "nonfinal_seen": Counter()}
        i1_details: list[dict[str, Any]] = []
        i2_c: dict[str, Counter[str]] = {"final_unseen": Counter(), "nonfinal_seen": Counter()}
        i2_details: list[dict[str, Any]] = []
        i3_c: dict[str, Counter[str]] = {"final_unseen": Counter(), "nonfinal_seen": Counter()}
        af_c = {"rollout_local_vs_author_diff": 0, "tb_vs_author_diff": 0}

        for rec in dlgs:
            total_dialogues += 1
            sid = str(rec.get("source_id") or "")
            didx = int(rec.get("dialogue_idx", -1))

            if "assume_thinking" not in rec or rec["assume_thinking"] is None:
                at_c["missing"] += 1
                assume_think = True
            elif rec["assume_thinking"] is True:
                at_c["present_true"] += 1
                assume_think = True
            elif rec["assume_thinking"] is False:
                at_c["present_false"] += 1
                assume_think = False
            else:
                at_c["other"] += 1
                assume_think = bool(rec["assume_thinking"])

            raw_msgs = list(rec.get("messages") or [])
            non_sys = [m for m in raw_msgs if str(m.get("role", "")) != "system"]
            t_msgs = build_posttest_messages_T(raw_msgs, "TRANSFER_PLACEHOLDER", original_problem="ORIG_PLACEHOLDER")
            b_msgs = build_posttest_messages_B(raw_msgs, "TRANSFER_PLACEHOLDER", original_problem="ORIG_PLACEHOLDER")

            teacher_turn_ordinal = 0
            for pos_idx, (raw_m, t_m, b_m) in enumerate(zip(non_sys, t_msgs[1:-1], b_msgs[1:-1])):
                role = str(raw_m.get("role", ""))
                if role not in ("assistant", "teacher"):
                    continue
                total_teacher_turns += 1
                # A teacher turn was NOT seen by the student during rollout iff no student turn follows it
                has_later_student = any(
                    str(later.get("role", "")) in ("user", "student") for later in non_sys[pos_idx + 1 :]
                )
                bucket = "nonfinal_seen" if has_later_student else "final_unseen"
                if bucket == "final_unseen":
                    total_final_unseen_turns += 1
                else:
                    total_nonfinal_seen_turns += 1

                raw_txt = str(raw_m.get("content") or "")
                t_txt = str(t_m.get("content") or "")
                b_txt = str(b_m.get("content") or "")
                if t_txt != b_txt:
                    total_tb_internal_mismatch += 1
                rollout_seen = strip_teacher_controls_local(raw_txt, assume_thinking=assume_think)
                if author_fn_available:
                    auth_seen = _author_strip_teacher_controls(raw_txt, assume_thinking=assume_think)
                    if auth_seen != rollout_seen:
                        af_c["rollout_local_vs_author_diff"] += 1
                    if auth_seen != t_txt or auth_seen != b_txt:
                        af_c["tb_vs_author_diff"] += 1

                reasons_for_registry: list[str] = []

                # Item 3 (compute early so Item 1 details can include structural_think_leak flag)
                lk_t = _check_thinking_leak_in_tb(raw_txt, t_txt, assume_thinking=assume_think)
                lk_b = _check_thinking_leak_in_tb(raw_txt, b_txt, assume_thinking=assume_think)
                lk = {k: bool(lk_t[k] or lk_b[k]) for k in lk_t}

                # Item 1: classify <think> occurrence / abnormal_text_before_think
                open_cls = _classify_open_think_position(raw_txt)
                if open_cls is not None:
                    i1_c[bucket][open_cls] += 1
                    if _has_abnormal_text_before_think(raw_txt):
                        i1_c[bucket]["flagged_abnormal_text_before_think"] += 1
                        i_open = raw_txt.find("<think>")
                        raw_no_blocks = _THINK_BLOCK_RE.sub("", raw_txt)
                        i1_details.append(
                            {
                                "arm": arm,
                                "source_id": sid,
                                "dialogue_idx": didx,
                                "teacher_turn_idx": teacher_turn_ordinal,
                                "bucket": bucket,
                                "open_think_class": open_cls,
                                "n_open_think": raw_txt.count("<think>"),
                                "n_close_think": raw_txt.count("</think>"),
                                "remaining_close_think_after_block_sub": raw_no_blocks.count("</think>"),
                                "pre_text_len_chars": len(raw_txt[:i_open].strip()),
                                "rollout_len_chars": len(rollout_seen),
                                "tb_len_chars": len(t_txt),
                                "rollout_equals_tb": bool(rollout_seen == t_txt == b_txt),
                                "structural_think_leak": bool(lk["structural_think_leak"]),
                            }
                        )
                        reasons_for_registry.append(f"open_think:{open_cls}")

                # Track closed memory/protocol block in rollout_seen (the 1 A7 case)
                if _MEMORY_BLOCK_RE.search(rollout_seen) or _PROTOCOL_BLOCK_RE.search(rollout_seen):
                    i2_c[bucket]["closed_memory_or_protocol_in_rollout_seen"] += 1

                # Item 2: classify mismatch between rollout_seen and T/B
                if t_txt != rollout_seen or b_txt != rollout_seen:
                    diff_info = _classify_mismatch_diff(raw_txt, rollout_seen, t_txt)
                    i2_c[bucket]["total_mismatch"] += 1
                    if diff_info["only_format_tags_and_whitespace"]:
                        i2_c[bucket]["only_format_tags_and_whitespace"] += 1
                    else:
                        i2_c[bucket]["substantive_text_removed_or_changed"] += 1
                    for cause in diff_info["causes"]:
                        i2_c[bucket][cause] += 1
                    i2_details.append(
                        {
                            "arm": arm,
                            "source_id": sid,
                            "dialogue_idx": didx,
                            "teacher_turn_idx": teacher_turn_ordinal,
                            "bucket": bucket,
                            **diff_info,
                        }
                    )
                    reasons_for_registry.append(
                        "mismatch:" + ("format_only" if diff_info["only_format_tags_and_whitespace"] else "substantive")
                    )

                # Item 3 tally: ALL 8,037 teacher turns
                i3_c[bucket]["turns_checked"] += 1
                for k, hit in lk.items():
                    if hit:
                        i3_c[bucket][k] += 1
                if lk["structural_think_leak"]:
                    reasons_for_registry.append("structural_think_leak")

                if reasons_for_registry:
                    affected_dialogue_keys_by_arm[arm].add((sid, didx))
                    affected_problem_ids_by_arm[arm].add(sid)
                    turn_registry.append(
                        {
                            "arm": arm,
                            "source_id": sid,
                            "dialogue_idx": didx,
                            "teacher_turn_idx": teacher_turn_ordinal,
                            "bucket": bucket,
                            "reasons": reasons_for_registry,
                        }
                    )

                teacher_turn_ordinal += 1

        assume_thinking_audit[arm] = at_c
        item1_open_think_counts[arm] = {
            "counts": {b: dict(sorted(i1_c[b].items())) for b in ("final_unseen", "nonfinal_seen")},
            "abnormal_details_no_text": i1_details,
        }
        item2_mismatch_counts[arm] = {
            "counts": {b: dict(sorted(i2_c[b].items())) for b in ("final_unseen", "nonfinal_seen")},
            "mismatch_turn_details_no_text": i2_details,
        }
        item3_all_turns_think_leak[arm] = {b: dict(sorted(i3_c[b].items())) for b in ("final_unseen", "nonfinal_seen")}
        author_fn_diff_counts[arm] = af_c

    # Decision summary per 补审第三节
    final_unseen_think_leaks = sum(
        item3_all_turns_think_leak[a]["final_unseen"].get("structural_think_leak", 0)
        for a in T085_ARMS_ORDER
    )
    nonfinal_seen_think_leaks = sum(
        item3_all_turns_think_leak[a]["nonfinal_seen"].get("structural_think_leak", 0)
        for a in T085_ARMS_ORDER
    )
    total_substantive_mismatch = sum(
        item2_mismatch_counts[a]["counts"][b].get("substantive_text_removed_or_changed", 0)
        for a in T085_ARMS_ORDER
        for b in ("final_unseen", "nonfinal_seen")
    )
    total_format_only_mismatch = sum(
        item2_mismatch_counts[a]["counts"][b].get("only_format_tags_and_whitespace", 0)
        for a in T085_ARMS_ORDER
        for b in ("final_unseen", "nonfinal_seen")
    )
    total_meta_self_talk_final = sum(
        item3_all_turns_think_leak[a]["final_unseen"].get("meta_tutor_self_talk_heuristic", 0)
        for a in T085_ARMS_ORDER
    )
    total_meta_self_talk_nonfinal = sum(
        item3_all_turns_think_leak[a]["nonfinal_seen"].get("meta_tutor_self_talk_heuristic", 0)
        for a in T085_ARMS_ORDER
    )
    total_between_multi_close_final = sum(
        item3_all_turns_think_leak[a]["final_unseen"].get("leaked_between_multiple_close_thinks", 0)
        for a in T085_ARMS_ORDER
    )
    total_between_multi_close_nonfinal = sum(
        item3_all_turns_think_leak[a]["nonfinal_seen"].get("leaked_between_multiple_close_thinks", 0)
        for a in T085_ARMS_ORDER
    )

    clean_by_rule = bool(
        final_unseen_think_leaks == 0
        and nonfinal_seen_think_leaks == 0
        and total_substantive_mismatch == 0
        and total_between_multi_close_final == 0
        and total_between_multi_close_nonfinal == 0
        and total_tb_internal_mismatch == 0
    )

    if final_unseen_think_leaks > 0 or total_between_multi_close_final > 0:
        routing = "STOP_RETURN_TO_DUAL_REVIEW_FINAL_TURN_THINK_LEAK"
    elif (
        nonfinal_seen_think_leaks > 0
        or total_substantive_mismatch > 0
        or total_between_multi_close_nonfinal > 0
        or total_tb_internal_mismatch > 0
    ):
        routing = "STOP_ESCALATE_TO_OWNER_NONFINAL_LEAK_OR_SUBSTANTIVE_DIFF"
    else:
        routing = "CLEAN_KEEP_V5_CLEANING_REGISTER_AND_BUILD_V6"

    return {
        "status": "T085_SUBCLASSIFY_1200_DONE",
        "rc": 0,
        "clean_by_supplemental_rule": clean_by_rule,
        "routing": routing,
        "author_strip_fn_available": author_fn_available,
        "totals": {
            "dialogues": total_dialogues,
            "expected_dialogues": int(expected_dialogues_per_arm) * len(T085_ARMS_ORDER),
            "teacher_turns": total_teacher_turns,
            "final_unseen_turns": total_final_unseen_turns,
            "nonfinal_seen_turns": total_nonfinal_seen_turns,
            "tb_internal_mismatch": total_tb_internal_mismatch,
            "final_unseen_structural_think_leaks": final_unseen_think_leaks,
            "nonfinal_seen_structural_think_leaks": nonfinal_seen_think_leaks,
            "final_unseen_between_multi_close_think": total_between_multi_close_final,
            "nonfinal_seen_between_multi_close_think": total_between_multi_close_nonfinal,
            "mismatch_format_only": total_format_only_mismatch,
            "mismatch_substantive_removed": total_substantive_mismatch,
            "meta_self_talk_heuristic_final": total_meta_self_talk_final,
            "meta_self_talk_heuristic_nonfinal": total_meta_self_talk_nonfinal,
        },
        "item1_open_think_breakdown": item1_open_think_counts,
        "item2_mismatch_breakdown": item2_mismatch_counts,
        "item3_all_turns_think_leak": item3_all_turns_think_leak,
        "item4_dedup_and_assume_thinking": {
            "affected_dialogues_per_arm": {a: len(affected_dialogue_keys_by_arm[a]) for a in T085_ARMS_ORDER},
            "affected_problems_per_arm": {a: len(affected_problem_ids_by_arm[a]) for a in T085_ARMS_ORDER},
            "assume_thinking_audit": assume_thinking_audit,
            "affected_turn_registry_no_text": turn_registry,
        },
        "author_fn_comparison": author_fn_diff_counts,
        "hash_computed": False,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="T-085 Read-Only CPU Sub-Classification of All 8,037 Teacher Turns (Counts Only)"
    )
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--t053-stage3-jsonl", default="")
    parser.add_argument("--t070-echo-jsonl", default="")
    parser.add_argument("--expected-dialogues-per-arm", type=int, default=EXPECTED_DIALOGUES_PER_ARM)
    args = parser.parse_args(argv)

    base_p = Path(args.base)
    t053_p = (
        Path(args.t053_stage3_jsonl)
        if args.t053_stage3_jsonl
        else base_p / "runs" / "t053_cs_bsp_27b_v1" / "stage3_eval" / "transcripts" / "dev100_27b_eval.jsonl"
    )
    echo_p = (
        Path(args.t070_echo_jsonl)
        if args.t070_echo_jsonl
        else base_p / "runs" / "t070_csbsp_supplement_v1" / "stage1" / "full" / "transcripts" / "ECHO.jsonl"
    )
    for p in (base_p, t053_p, echo_p):
        assert_no_forbidden_t085_path(p)

    dialogues_by_arm = _load_dialogues_readonly(t053_stage3_jsonl=t053_p, t070_echo_jsonl=echo_p)
    res = run_subclassify_1200(
        dialogues_by_arm=dialogues_by_arm,
        expected_dialogues_per_arm=int(args.expected_dialogues_per_arm),
    )

    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("---")
    t = res["totals"]
    d4 = res["item4_dedup_and_assume_thinking"]
    print(f"status: {res['status']}")
    print(f"rc: {res['rc']}")
    print("calls: 0")
    print("failures: 0")
    print(f"clean_by_supplemental_rule: {res['clean_by_supplemental_rule']}")
    print(f"routing: {res['routing']}")
    print(
        f"turns_checked: total={t['teacher_turns']} final_unseen={t['final_unseen_turns']} "
        f"nonfinal_seen={t['nonfinal_seen_turns']}"
    )
    print(
        f"think_leaks: final_unseen={t['final_unseen_structural_think_leaks']} "
        f"nonfinal_seen={t['nonfinal_seen_structural_think_leaks']} "
        f"multi_close_final={t['final_unseen_between_multi_close_think']} "
        f"multi_close_nonfinal={t['nonfinal_seen_between_multi_close_think']} "
        f"meta_self_talk_final={t['meta_self_talk_heuristic_final']} "
        f"meta_self_talk_nonfinal={t['meta_self_talk_heuristic_nonfinal']}"
    )
    print(
        f"mismatch_3turns: format_only={t['mismatch_format_only']} "
        f"substantive_removed={t['mismatch_substantive_removed']}"
    )
    print(f"affected_dialogues_dedup: {json.dumps(d4['affected_dialogues_per_arm'], sort_keys=True)}")
    print(f"assume_thinking_audit: {json.dumps(d4['assume_thinking_audit'], sort_keys=True)}")
    print(f"author_strip_fn_available: {res['author_strip_fn_available']} author_fn_comparison: {json.dumps(res['author_fn_comparison'], sort_keys=True)}")
    print(f"hash_computed: {res['hash_computed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
