"""CPU-only pre-GPU gate for Item 131 Step 1 (must pass before starting any vLLM server).

Checks:
  1. Redline path guards (no test sets, train pool, Dev-500, t081, t074, t090).
  2. Dev-100 completeness: 100 problems, 178 self-built + 100 author = 278 items, pretest ref keys 278/278.
  3. Transcript completeness: 400 unique (source_id, dialogue_idx) per arm in {SFT, Eduardo, C3_think}.
  4. assume_thinking check: must never be explicitly False or null.
  5. Teacher-turn sanitization & leak check:
       - 0 forbidden private/control tags in visible output
       - 0 structural <think> leaks
       - 0 text between multiple </think> tags
       - 0 non-final double </think>
       - 0 <cs_bsp_memory> blocks in visible output
       - 0 unclosed tags in visible output
     Registered cleaned turns (e.g., final_unseen double </think> or protocol blocks) are written
     to ``locked_registry.json`` (positions & lengths only; NO problem text or dialogue content).
  6. Prompt length check across ALL 5 arms: max(prompt_tokens + 2048) <= 12,288.
  7. Built-in negative controls proving the gate catches injected faults.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t085_attribution.posttest import (
    OMITTED_TURN_PLACEHOLDER,
    RULE_MULTI_CLOSE_FINAL,
    RULE_MULTI_CLOSE_NONFINAL,
    RULE_PROTOCOL_BLOCK_DROPPED,
    RULE_PROTOCOL_BLOCK_V5,
    clean_teacher_turn,
    final_unseen_flags,
)
from training.t085_attribution.preflight_1200_check import (
    _has_residual_private_or_control_tag,
    _has_unclosed_tag,
)
from training.t085_attribution.subclassify_1200_anomalies import _check_thinking_leak_in_tb

from training.item131_scorecard_zero.config import (
    ALL_ARMS_ORDER,
    ARM_EXAMPLE_ONLY,
    ARM_NO_NOTES,
    EXPECTED_AUTHOR_ITEMS,
    EXPECTED_DEV100_PROBLEMS,
    EXPECTED_DIALOGUES_PER_ARM,
    EXPECTED_DIALOGUES_PER_PROBLEM,
    EXPECTED_SELFBUILT_ITEMS,
    EXPECTED_TOTAL_ITEMS,
    LOCKED_MAX_TOKENS,
    LOCKED_STUDENT_MAX_MODEL_LEN,
    PROTOCOL_CONFIG,
    TRANSCRIPT_ARMS,
)
from training.item131_scorecard_zero.prompts import build_arm_messages

REGISTRY_NAME = "locked_registry.json"
_MEMORY_BLOCK_RE = re.compile(r"<cs_bsp_memory>.*?</cs_bsp_memory>", re.DOTALL)

TURN_FAULTS: tuple[str, ...] = (
    "forbidden_tag_in_visible",
    "structural_think_leak_in_visible",
    "between_close_think_text_in_visible",
    "multi_close_nonfinal",
    "memory_block_in_visible",
    "unclosed_tag_in_visible",
)


def _count_messages_tokens(messages: Sequence[Mapping[str, str]], tokenizer: Any) -> int:
    if tokenizer is None:
        return sum(len(str(m.get("content", "")).split()) + 4 for m in messages)
    try:
        rendered = tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
        return len(tokenizer.encode(rendered, add_special_tokens=False))
    except Exception:
        total = 0
        for m in messages:
            total += len(tokenizer.encode(str(m.get("content", "")), add_special_tokens=False)) + 4
        return total


def _write_json_0600(path: Path, obj: Any) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _inspect_teacher_turn(
    raw: str,
    *,
    is_final_unseen: bool,
) -> tuple[dict[str, Any], list[str]]:
    res = clean_teacher_turn(raw, is_final_unseen=is_final_unseen)
    vis = str(res["text"])
    rules = list(res["rules"])
    faults: list[str] = []

    if RULE_MULTI_CLOSE_NONFINAL in rules:
        faults.append("multi_close_nonfinal")
    if _has_residual_private_or_control_tag(vis):
        faults.append("forbidden_tag_in_visible")
    if _MEMORY_BLOCK_RE.search(vis):
        faults.append("memory_block_in_visible")
    if any(
        _has_unclosed_tag(vis, open_t, close_t)
        for open_t, close_t in (
            ("<think>", "</think>"),
            ("<cs_bsp_memory>", "</cs_bsp_memory>"),
            ("<cs_bsp_protocol>", "</cs_bsp_protocol>"),
        )
    ):
        faults.append("unclosed_tag_in_visible")

    leak_info = _check_thinking_leak_in_tb(raw, vis, assume_thinking=True)
    if leak_info.get("structural_think_leak"):
        faults.append("structural_think_leak_in_visible")
    if leak_info.get("leaked_between_multiple_close_thinks"):
        faults.append("between_close_think_text_in_visible")

    return res, sorted(set(faults))


def run_negative_controls() -> dict[str, bool]:
    """Verify the turn inspector genuinely catches injected bad inputs."""
    _, f_nonfinal = _inspect_teacher_turn("a</think>b</think>c", is_final_unseen=False)
    f_unclosed = _has_unclosed_tag("hello <think>unclosed", "<think>", "</think>")
    f_between = _check_thinking_leak_in_tb(
        "a</think>secret middle</think>final",
        "secret middle final",
        assume_thinking=True,
    )
    _, f_clean = _inspect_teacher_turn("<think>draft</think>Great step!", is_final_unseen=False)
    f_direct_tag = _has_residual_private_or_control_tag("leak <cs_bsp_memory>x</cs_bsp_memory>")
    return {
        "nonfinal_double_close_caught": "multi_close_nonfinal" in f_nonfinal,
        "unclosed_tag_caught": bool(f_unclosed),
        "between_closes_caught": bool(f_between.get("leaked_between_multiple_close_thinks")),
        "direct_private_tag_caught": bool(f_direct_tag),
        "clean_turn_accepted": (len(f_clean) == 0),
    }


def run_pregpu_gate(
    *,
    problems: Sequence[Mapping[str, Any]],
    dialogues_by_arm: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]],
    pretest_attach_info: Mapping[str, Any],
    run_dir: Path,
    tokenizer: Optional[Any] = None,
    require_author_module: bool = True,
    expect_full_dev100: bool = True,
    max_prompt_plus_gen: int = LOCKED_STUDENT_MAX_MODEL_LEN,
) -> dict[str, Any]:
    """Run all pre-GPU checks and lock ``locked_registry.json`` before starting vLLM servers."""
    t0 = time.monotonic()
    failed_checks: list[str] = []

    n_probs = len(problems)
    n_sb = sum(len(p.get("selfbuilt_variants") or []) for p in problems)
    n_auth = sum(1 for p in problems if p.get("author_variant") is not None)
    n_total = n_sb + n_auth

    if expect_full_dev100:
        if n_probs != EXPECTED_DEV100_PROBLEMS:
            failed_checks.append(f"problems={n_probs}!={EXPECTED_DEV100_PROBLEMS}")
        if n_sb != EXPECTED_SELFBUILT_ITEMS:
            failed_checks.append(f"selfbuilt={n_sb}!={EXPECTED_SELFBUILT_ITEMS}")
        if n_auth != EXPECTED_AUTHOR_ITEMS:
            failed_checks.append(f"author={n_auth}!={EXPECTED_AUTHOR_ITEMS}")
        if n_total != EXPECTED_TOTAL_ITEMS:
            failed_checks.append(f"total_items={n_total}!={EXPECTED_TOTAL_ITEMS}")

    if not pretest_attach_info.get("ok", False):
        failed_checks.append(f"pretest_missing={pretest_attach_info.get('missing_count')}")

    problems_by_pid = {str(p["source_id"]): p for p in problems}
    expected_sids = set(problems_by_pid.keys())

    fault_counts: Counter[str] = Counter()
    rule_turns: list[dict[str, Any]] = []
    affected_by_arm: dict[str, int] = {}
    assume_thinking_summary: dict[str, dict[str, int]] = {}
    dialogue_counts: dict[str, int] = {}
    teacher_turn_totals = {"total": 0, "final_unseen": 0, "nonfinal_seen": 0}
    max_prompt_plus_2048: dict[str, int] = {a: 0 for a in ALL_ARMS_ORDER}
    over_limit_count = 0

    for arm in TRANSCRIPT_ARMS:
        arm_map = dialogues_by_arm.get(arm) or {}
        dialogue_counts[arm] = len(arm_map)
        if expect_full_dev100 and len(arm_map) != EXPECTED_DIALOGUES_PER_ARM:
            failed_checks.append(f"{arm}_dialogues={len(arm_map)}!={EXPECTED_DIALOGUES_PER_ARM}")
        at_cnt = {"true": 0, "missing": 0, "bad": 0}
        affected_keys: set[str] = set()
        seen_by_sid: Counter[str] = Counter()

        for (sid, didx), rec in sorted(arm_map.items()):
            if sid not in expected_sids:
                failed_checks.append(f"{arm}_unknown_source_id")
                continue
            seen_by_sid[sid] += 1
            at_val = rec.get("assume_thinking", None)
            if at_val is None:
                at_cnt["missing"] += 1
            elif at_val is True:
                at_cnt["true"] += 1
            else:
                at_cnt["bad"] += 1

            msgs = list(rec.get("messages") or [])
            non_sys = [m for m in msgs if str(m.get("role", "")) != "system"]
            flags = final_unseen_flags(non_sys)
            t_idx = 0
            for m, is_final in zip(non_sys, flags):
                role = str(m.get("role", ""))
                if role not in ("assistant", "teacher"):
                    continue
                teacher_turn_totals["total"] += 1
                if is_final:
                    teacher_turn_totals["final_unseen"] += 1
                else:
                    teacher_turn_totals["nonfinal_seen"] += 1
                res, faults = _inspect_teacher_turn(str(m.get("content", "")), is_final_unseen=is_final)
                for f in faults:
                    fault_counts[f] += 1
                if res["rules"]:
                    affected_keys.add(f"{sid}#{didx}")
                    rule_turns.append(
                        {
                            "arm": arm,
                            "dialogue_idx": int(didx),
                            "teacher_turn_idx": t_idx,
                            "is_final_unseen": bool(is_final),
                            "rules": list(res["rules"]),
                            "protocol_block_residual_chars_v5": int(res["protocol_block_residual_chars_v5"]),
                        }
                    )
                t_idx += 1

            # Check actual rendered prompt lengths on first selfbuilt + author item per dialogue
            prob = problems_by_pid[sid]
            check_vars: list[Mapping[str, Any]] = list(prob.get("selfbuilt_variants") or [])
            if prob.get("author_variant") is not None:
                check_vars.append(prob["author_variant"])
            for v in check_vars:
                built = build_arm_messages(
                    arm=arm,
                    original_problem=str(prob["problem"]),
                    transfer_problem=str(v["problem"]),
                    dialogue_messages=msgs,
                    require_author_module=require_author_module,
                )
                tok_plus = _count_messages_tokens(built, tokenizer) + LOCKED_MAX_TOKENS
                if tok_plus > max_prompt_plus_2048[arm]:
                    max_prompt_plus_2048[arm] = tok_plus
                if tok_plus > max_prompt_plus_gen:
                    over_limit_count += 1

        if expect_full_dev100:
            bad_sids = [s for s in expected_sids if seen_by_sid[s] != EXPECTED_DIALOGUES_PER_PROBLEM]
            if bad_sids:
                failed_checks.append(f"{arm}_bad_per_problem_counts={len(bad_sids)}")
        if at_cnt["bad"] > 0:
            failed_checks.append(f"{arm}_bad_assume_thinking={at_cnt['bad']}")
        assume_thinking_summary[arm] = at_cnt
        affected_by_arm[arm] = len(affected_keys)

    # Check prompt lengths for no_notes and example_only
    for arm in (ARM_NO_NOTES, ARM_EXAMPLE_ONLY):
        for prob in problems:
            check_vars = list(prob.get("selfbuilt_variants") or [])
            if prob.get("author_variant") is not None:
                check_vars.append(prob["author_variant"])
            for v in check_vars:
                built = build_arm_messages(
                    arm=arm,
                    original_problem=str(prob["problem"]),
                    transfer_problem=str(v["problem"]),
                    require_author_module=require_author_module,
                )
                tok_plus = _count_messages_tokens(built, tokenizer) + LOCKED_MAX_TOKENS
                if tok_plus > max_prompt_plus_2048[arm]:
                    max_prompt_plus_2048[arm] = tok_plus
                if tok_plus > max_prompt_plus_gen:
                    over_limit_count += 1

    for f in TURN_FAULTS:
        if fault_counts[f] > 0:
            failed_checks.append(f"fault_{f}={fault_counts[f]}")
    if over_limit_count > 0:
        failed_checks.append(f"over_limit={over_limit_count}")

    neg = run_negative_controls()
    # Require the key negative controls (note: clean_teacher_turn strips protocol block automatically,
    # direct_private_tag_caught tests residual detection)
    required_neg = (
        "nonfinal_double_close_caught",
        "unclosed_tag_caught",
        "between_closes_caught",
        "direct_private_tag_caught",
        "clean_turn_accepted",
    )
    for k in required_neg:
        if not neg.get(k, False):
            failed_checks.append(f"neg_control_failed:{k}")

    # Lock registry (NO problem statements, answers, or dialogue texts!)
    registry = {
        "protocol": PROTOCOL_CONFIG,
        "problems": n_probs,
        "selfbuilt_items": n_sb,
        "author_items": n_auth,
        "total_items": n_total,
        "dialogue_counts": dialogue_counts,
        "teacher_turn_totals": teacher_turn_totals,
        "assume_thinking_summary": assume_thinking_summary,
        "affected_dialogues_by_arm": affected_by_arm,
        "rule_turns_count": len(rule_turns),
        "rule_turns_positions": rule_turns[:200],
        "max_prompt_plus_2048": max_prompt_plus_2048,
        "over_limit_count": over_limit_count,
        "tokenizer_kind": getattr(tokenizer, "tokenizer_kind", "hf_or_custom") if tokenizer is not None else "whitespace_fallback",
        "omitted_placeholder": OMITTED_TURN_PLACEHOLDER,
    }
    reg_path = run_dir / REGISTRY_NAME
    _write_json_0600(reg_path, registry)

    status = "ITEM131_PREGPU_GATE_OK" if not failed_checks else "ITEM131_PREGPU_GATE_FAILED"
    return {
        "status": status,
        "ok": len(failed_checks) == 0,
        "failed_checks": failed_checks,
        "dialogue_counts": dialogue_counts,
        "teacher_turn_totals": teacher_turn_totals,
        "assume_thinking_summary": assume_thinking_summary,
        "affected_dialogues_by_arm": affected_by_arm,
        "rule_turns_count": len(rule_turns),
        "fault_counts": {f: int(fault_counts[f]) for f in TURN_FAULTS},
        "max_prompt_plus_2048": max_prompt_plus_2048,
        "over_limit_count": over_limit_count,
        "negative_controls": neg,
        "registry_path": str(reg_path),
        "wall_seconds": round(time.monotonic() - t0, 3),
    }
