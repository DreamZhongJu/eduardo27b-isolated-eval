"""T-085 Pre-GPU Read-Only CPU Check on All 1,200 Dialogues (Audit Section 3 Item 4).

Strictly read-only (0 GPU, 0 model calls, 0 hashes, 0 raw text printed):
  1. Turn-by-turn text parity between what the student saw during classroom rollout
     (``strip_teacher_controls_local(raw, assume_thinking=True)`` for teacher turns,
     raw content for student turns) and what Mode T / Mode B place in posttest messages.
  2. Residual & unclosed tag counts (unclosed ``<cs_bsp_memory>``, unclosed
     ``<cs_bsp_protocol>``, closed memory/protocol tags in visible text, abnormal text
     before ``<think>``, residual private/control tags in final T/B messages, private
     tags in student turns).
  3. Rendered chat-template prompt length + ``STUDENT_FINAL_MAX_TOKENS`` (800) vs
     ``LOCKED_STUDENT_MAX_MODEL_LEN`` (12288) across ALL 1,200 dialogues x ALL 278 items
     for both T and B (plus N for reference) using the real Llama-3.1-8B-Instruct tokenizer.

If ``total_anomalies != 0``, exits non-zero (rc=2) and reports counts ONLY — never alters
cleaning logic automatically.
"""
from __future__ import annotations

import argparse
import json
import math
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
    LOCKED_STUDENT_FINAL_MAX_TOKENS,
    PRO5000_BASE,
    T085_ARMS_ORDER,
    T085_PROTOCOL_CONFIG,
    T085_SOURCE_ARM_ID,
    assert_no_forbidden_t085_path,
    load_dev100_problems_no_hash,
)
from training.t085_attribution.posttest import (
    EXTRA_FORBIDDEN_POSTTEST_TOKENS,
    OMITTED_TURN_PLACEHOLDER,
    build_posttest_messages_B,
    build_posttest_messages_N,
    build_posttest_messages_T,
    verify_posttest_messages_integrity,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_MEMORY_BLOCK_RE = re.compile(r"<cs_bsp_memory>.*?</cs_bsp_memory>", flags=re.DOTALL)
_PROTOCOL_BLOCK_RE = re.compile(r"<cs_bsp_protocol>.*?</cs_bsp_protocol>", flags=re.DOTALL)
_PROTOCOL_MARKER_RE = re.compile(r"\[(?:Spine|Phase|Check|Next|Mode)\]")
_RESIDUAL_TAG_RE = re.compile(
    r"</?(?:think|cs_bsp_memory|cs_bsp_protocol|end_of_conversation)[^>]*>",
    flags=re.IGNORECASE,
)

MAX_MODEL_LEN: int = int(T085_PROTOCOL_CONFIG["student_max_model_len"])  # 12288
GEN_MAX_TOKENS: int = int(LOCKED_STUDENT_FINAL_MAX_TOKENS)  # 800


def _has_unclosed_tag(text: str, open_tag: str, close_tag: str) -> bool:
    """Return True if open_tag/close_tag are unbalanced or improperly nested."""
    pos = 0
    depth = 0
    while True:
        i_open = text.find(open_tag, pos)
        i_close = text.find(close_tag, pos)
        if i_open == -1 and i_close == -1:
            break
        if i_open != -1 and (i_close == -1 or i_open < i_close):
            depth += 1
            pos = i_open + len(open_tag)
        else:
            if depth == 0:
                return True
            depth -= 1
            pos = i_close + len(close_tag)
    return depth != 0


def _extract_think_internals(raw: str) -> str:
    """Return concatenated text inside closed <think>...</think> blocks."""
    parts = [m.group(0)[len("<think>") : -len("</think>")] for m in _THINK_BLOCK_RE.finditer(raw)]
    return "\n".join(parts)


def _has_abnormal_text_before_think(raw: str) -> bool:
    """Return True if non-whitespace text appears before <think> (closed or unclosed)."""
    if "<think>" not in raw:
        return False
    # Check before the very first <think>
    first_idx = raw.find("<think>")
    if raw[:first_idx].strip():
        return True
    # Also check if after removing closed <think>...</think> blocks, an unclosed <think>
    # has non-whitespace text before it (which strip_teacher_controls_local keeps!)
    rest = _THINK_BLOCK_RE.sub("", raw)
    if "</think>" in rest:
        rest = rest.split("</think>", 1)[-1]
    if "<think>" in rest:
        pre = rest.split("<think>", 1)[0]
        if pre.strip():
            return True
    return False


def _has_residual_private_or_control_tag(text: str) -> bool:
    if _RESIDUAL_TAG_RE.search(text):
        return True
    if _PROTOCOL_MARKER_RE.search(text):
        return True
    for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS + EXTRA_FORBIDDEN_POSTTEST_TOKENS:
        if tok in text:
            return True
    return False


def inspect_teacher_turn(raw: str, t_content: str, b_content: str, *, assume_thinking: bool = True) -> dict[str, bool]:
    """Inspect a single teacher turn for rollout parity and residual/unclosed tag anomalies."""
    rollout_seen = strip_teacher_controls_local(raw, assume_thinking=assume_thinking)
    vis_base = rollout_seen

    has_open_think = "<think>" in raw
    has_close_think = "</think>" in raw
    raw_no_think_tags_blanked = bool(assume_thinking and (not has_open_think) and (not has_close_think))
    raw_unclosed_think = _has_unclosed_tag(raw, "<think>", "</think>")
    raw_orphan_close_think = bool((not has_open_think) and has_close_think)
    abnormal_before_think = _has_abnormal_text_before_think(raw)

    unclosed_mem_vis = _has_unclosed_tag(vis_base, "<cs_bsp_memory>", "</cs_bsp_memory>")
    unclosed_proto_vis = _has_unclosed_tag(vis_base, "<cs_bsp_protocol>", "</cs_bsp_protocol>")
    closed_mem_or_proto_vis = bool(
        _MEMORY_BLOCK_RE.search(vis_base)
        or _PROTOCOL_BLOCK_RE.search(vis_base)
        or _PROTOCOL_MARKER_RE.search(vis_base)
    )

    think_inner = _extract_think_internals(raw)
    unclosed_mem_in_think = _has_unclosed_tag(think_inner, "<cs_bsp_memory>", "</cs_bsp_memory>")
    unclosed_proto_in_think = _has_unclosed_tag(think_inner, "<cs_bsp_protocol>", "</cs_bsp_protocol>")

    return {
        "teacher_turn_mismatch_vs_rollout": bool((t_content != rollout_seen) or (b_content != rollout_seen)),
        "tb_teacher_mismatch": bool(t_content != b_content),
        "abnormal_text_before_think": abnormal_before_think,
        "unclosed_memory_in_visible_base": unclosed_mem_vis,
        "unclosed_protocol_in_visible_base": unclosed_proto_vis,
        "closed_memory_or_protocol_in_visible_base": closed_mem_or_proto_vis,
        "residual_tags_in_T_final": _has_residual_private_or_control_tag(t_content),
        "residual_tags_in_B_final": _has_residual_private_or_control_tag(b_content),
        # Informational counters (already stripped/blanked during rollout, reported transparently)
        "raw_no_think_tags_blanked": raw_no_think_tags_blanked,
        "raw_unclosed_think": raw_unclosed_think,
        "raw_orphan_close_think": raw_orphan_close_think,
        "unclosed_memory_inside_think": unclosed_mem_in_think,
        "unclosed_protocol_inside_think": unclosed_proto_in_think,
    }


def _count_prompt_tokens(
    tokenizer: Any,
    msgs: Sequence[Mapping[str, str]],
) -> int:
    """Count exact chat-template prompt tokens matching vLLM chat completions."""
    if hasattr(tokenizer, "apply_chat_template"):
        ids = tokenizer.apply_chat_template(
            list(msgs), tokenize=True, add_generation_prompt=True
        )
        # transformers v5 may return BatchEncoding / dict or list[int]
        if isinstance(ids, Mapping) and "input_ids" in ids:
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return int(len(ids))
    # Only reachable with synthetic test tokenizer in cu04 unit tests
    return int(tokenizer.count_messages(msgs))


def _p99(values: Sequence[int]) -> int:
    if not values:
        return 0
    s = sorted(values)
    idx = min(len(s) - 1, int(math.ceil(0.99 * len(s))) - 1)
    return int(s[max(0, idx)])


def run_preflight_1200_check(
    *,
    prob_by_id: Mapping[str, Mapping[str, Any]],
    dialogues_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    tokenizer: Any,
    expected_dialogues_per_arm: int = EXPECTED_DIALOGUES_PER_ARM,
    max_model_len: int = MAX_MODEL_LEN,
    gen_max_tokens: int = GEN_MAX_TOKENS,
    require_author_module: bool = False,
) -> dict[str, Any]:
    """Run full pre-GPU check across all dialogues x all transfer items (counts only, 0 raw text)."""
    hard_anomaly_keys = (
        "teacher_turn_mismatch_vs_rollout",
        "tb_teacher_mismatch",
        "student_turn_mismatch_vs_rollout_stripped",
        "student_turn_mismatch_vs_N",
        "abnormal_text_before_think",
        "unclosed_memory_in_visible_base",
        "unclosed_protocol_in_visible_base",
        "closed_memory_or_protocol_in_visible_base",
        "residual_tags_in_T_final",
        "residual_tags_in_B_final",
        "student_turn_has_private_tags",
        "integrity_errors",
        "T_prompt_plus_gen_exceeds_max_len",
        "B_prompt_plus_gen_exceeds_max_len",
    )
    info_keys = (
        "student_turn_mismatch_vs_rollout_exact",
        "student_turn_whitespace_only_diff",
        "raw_no_think_tags_blanked",
        "raw_unclosed_think",
        "raw_orphan_close_think",
        "unclosed_memory_inside_think",
        "unclosed_protocol_inside_think",
        "N_prompt_plus_gen_exceeds_max_len",
    )

    per_arm: dict[str, Any] = {}
    totals_hard: dict[str, int] = {k: 0 for k in hard_anomaly_keys}
    totals_info: dict[str, int] = {k: 0 for k in info_keys}
    missing_dialogue_anomalies = 0
    total_dialogues_checked = 0
    total_teacher_turns = 0
    total_student_turns = 0
    total_prompts_checked = {"N": 0, "T": 0, "B": 0}
    global_max_prompt = {"N": 0, "T": 0, "B": 0}
    global_max_total = {"N": 0, "T": 0, "B": 0}

    for arm in T085_ARMS_ORDER:
        dlgs = list(dialogues_by_arm.get(arm) or [])
        if expected_dialogues_per_arm > 0 and len(dlgs) != expected_dialogues_per_arm:
            missing_dialogue_anomalies += abs(len(dlgs) - expected_dialogues_per_arm)

        hard_c: dict[str, int] = {k: 0 for k in hard_anomaly_keys}
        info_c: dict[str, int] = {k: 0 for k in info_keys}
        arm_t_turns = 0
        arm_s_turns = 0
        arm_prompt_lens: dict[str, list[int]] = {"N": [], "T": [], "B": []}
        arm_total_lens: dict[str, list[int]] = {"N": [], "T": [], "B": []}
        missing_prob_refs = 0

        for rec in dlgs:
            total_dialogues_checked += 1
            sid = str(rec.get("source_id") or "")
            prob = prob_by_id.get(sid)
            if prob is None:
                missing_prob_refs += 1
                hard_c["integrity_errors"] += 1
                continue

            orig_prob = str(prob["problem"])
            raw_msgs = list(rec.get("messages") or [])
            assume_think = bool(rec.get("assume_thinking", True))

            # Collect all transfer items for this problem (self-built + author)
            items: list[str] = [str(v["problem"]) for v in (prob.get("selfbuilt_variants") or [])]
            av = prob.get("author_variant")
            if av is not None:
                items.append(str(av["problem"]))
            if not items:
                hard_c["integrity_errors"] += 1
                continue

            # 1 & 2. Turn-by-turn text parity & residual tag check (once per dialogue on first item)
            first_tp = items[0]
            try:
                n_msgs = build_posttest_messages_N(
                    raw_msgs, first_tp, original_problem=orig_prob, require_author_module=require_author_module
                )
                t_msgs = build_posttest_messages_T(raw_msgs, first_tp, original_problem=orig_prob)
                b_msgs = build_posttest_messages_B(raw_msgs, first_tp, original_problem=orig_prob)
                verify_posttest_messages_integrity(
                    n_msgs, mode="N", original_problem=orig_prob, transfer_problem=first_tp, raw_dialogue_messages=raw_msgs
                )
                verify_posttest_messages_integrity(
                    t_msgs, mode="T", original_problem=orig_prob, transfer_problem=first_tp, raw_dialogue_messages=raw_msgs
                )
                verify_posttest_messages_integrity(
                    b_msgs, mode="B", original_problem=orig_prob, transfer_problem=first_tp, raw_dialogue_messages=raw_msgs
                )
            except Exception:
                hard_c["integrity_errors"] += 1
                continue

            non_sys_raw = [m for m in raw_msgs if str(m.get("role", "")) != "system"]
            if len(non_sys_raw) != len(t_msgs) - 2 or len(non_sys_raw) != len(b_msgs) - 2:
                hard_c["integrity_errors"] += 1
                continue

            for raw_m, n_m, t_m, b_m in zip(non_sys_raw, n_msgs[1:-1], t_msgs[1:-1], b_msgs[1:-1]):
                role = str(raw_m.get("role", ""))
                raw_txt = str(raw_m.get("content") or "")
                if role in ("assistant", "teacher"):
                    arm_t_turns += 1
                    total_teacher_turns += 1
                    t_chk = inspect_teacher_turn(
                        raw_txt,
                        str(t_m.get("content") or ""),
                        str(b_m.get("content") or ""),
                        assume_thinking=assume_think,
                    )
                    for k, hit in t_chk.items():
                        if hit:
                            if k in hard_c:
                                hard_c[k] += 1
                            elif k in info_c:
                                info_c[k] += 1
                else:
                    arm_s_turns += 1
                    total_student_turns += 1
                    b_txt = str(b_m.get("content") or "")
                    n_txt = str(n_m.get("content") or "")
                    t_txt = str(t_m.get("content") or "")
                    if t_txt != OMITTED_TURN_PLACEHOLDER:
                        hard_c["integrity_errors"] += 1
                    if b_txt != raw_txt:
                        info_c["student_turn_mismatch_vs_rollout_exact"] += 1
                        if b_txt == raw_txt.strip():
                            info_c["student_turn_whitespace_only_diff"] += 1
                        else:
                            hard_c["student_turn_mismatch_vs_rollout_stripped"] += 1
                    if b_txt != n_txt:
                        hard_c["student_turn_mismatch_vs_N"] += 1
                    if _has_residual_private_or_control_tag(raw_txt):
                        hard_c["student_turn_has_private_tags"] += 1
                    if _has_residual_private_or_control_tag(b_txt):
                        hard_c["residual_tags_in_B_final"] += 1

            # 3. Exact template token length + 800 <= 12288 across ALL items for this dialogue
            for tp in items:
                if tp == first_tp:
                    m_map = {"N": n_msgs, "T": t_msgs, "B": b_msgs}
                else:
                    m_map = {
                        "N": build_posttest_messages_N(
                            raw_msgs, tp, original_problem=orig_prob, require_author_module=False
                        ),
                        "T": build_posttest_messages_T(raw_msgs, tp, original_problem=orig_prob),
                        "B": build_posttest_messages_B(raw_msgs, tp, original_problem=orig_prob),
                    }
                for mode_k, m_list in m_map.items():
                    p_len = _count_prompt_tokens(tokenizer, m_list)
                    tot_len = p_len + int(gen_max_tokens)
                    arm_prompt_lens[mode_k].append(p_len)
                    arm_total_lens[mode_k].append(tot_len)
                    total_prompts_checked[mode_k] += 1
                    if p_len > global_max_prompt[mode_k]:
                        global_max_prompt[mode_k] = p_len
                    if tot_len > global_max_total[mode_k]:
                        global_max_total[mode_k] = tot_len
                    if tot_len > int(max_model_len):
                        if mode_k == "T":
                            hard_c["T_prompt_plus_gen_exceeds_max_len"] += 1
                        elif mode_k == "B":
                            hard_c["B_prompt_plus_gen_exceeds_max_len"] += 1
                        else:
                            info_c["N_prompt_plus_gen_exceeds_max_len"] += 1

        for k in hard_anomaly_keys:
            totals_hard[k] += hard_c[k]
        for k in info_keys:
            totals_info[k] += info_c[k]

        per_arm[arm] = {
            "n_dialogues": len(dlgs),
            "missing_prob_refs": missing_prob_refs,
            "teacher_turns": arm_t_turns,
            "student_turns": arm_s_turns,
            "hard_anomalies_total": sum(hard_c.values()),
            "hard_anomalies": hard_c,
            "informational": info_c,
            "length_check": {
                mode_k: {
                    "n_prompts": len(arm_prompt_lens[mode_k]),
                    "max_prompt_tokens": max(arm_prompt_lens[mode_k]) if arm_prompt_lens[mode_k] else 0,
                    "max_total_tokens_plus_gen": max(arm_total_lens[mode_k]) if arm_total_lens[mode_k] else 0,
                    "p99_total_tokens_plus_gen": _p99(arm_total_lens[mode_k]),
                    "exceeds_max_model_len": sum(
                        1 for x in arm_total_lens[mode_k] if x > int(max_model_len)
                    ),
                }
                for mode_k in ("N", "T", "B")
            },
        }

    total_hard_anomalies = sum(totals_hard.values()) + missing_dialogue_anomalies
    passed = total_hard_anomalies == 0
    return {
        "status": "T085_PREFLIGHT_1200_OK" if passed else "T085_PREFLIGHT_1200_ANOMALIES",
        "rc": 0 if passed else 2,
        "passed": passed,
        "total_anomalies": total_hard_anomalies,
        "missing_dialogue_anomalies": missing_dialogue_anomalies,
        "max_model_len": int(max_model_len),
        "gen_max_tokens": int(gen_max_tokens),
        "total_dialogues_checked": total_dialogues_checked,
        "total_teacher_turns": total_teacher_turns,
        "total_student_turns": total_student_turns,
        "total_prompts_checked": total_prompts_checked,
        "global_max_prompt_tokens": global_max_prompt,
        "global_max_total_tokens_plus_gen": global_max_total,
        "totals_hard_anomalies": totals_hard,
        "totals_informational": totals_info,
        "arms": per_arm,
        "hash_computed": False,
    }


def _load_dialogues_readonly(
    *,
    t053_stage3_jsonl: Path,
    t070_echo_jsonl: Path,
) -> dict[str, list[dict[str, Any]]]:
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in T085_ARMS_ORDER}
    if t053_stage3_jsonl.is_file():
        with t053_stage3_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                aid = str(rec.get("arm_id") or "")
                if aid == T085_SOURCE_ARM_ID["A7"]:
                    by_arm["A7"].append(rec)
                elif aid == T085_SOURCE_ARM_ID["Eduardo"]:
                    by_arm["Eduardo"].append(rec)
    if t070_echo_jsonl.is_file():
        with t070_echo_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                by_arm["Echo"].append(json.loads(raw))
    return by_arm


class _SyntheticWhitespaceTokenizer:
    """Only used when --allow-synthetic-tokenizer is explicitly set on cu04 CPU."""

    def count_messages(self, msgs: Sequence[Mapping[str, str]]) -> int:
        toks = 0
        for m in msgs:
            toks += 6 + len(str(m.get("content") or "").split())
        return toks


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="T-085 Pre-GPU Read-Only CPU Check on All 1,200 Dialogues (Counts Only)"
    )
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--t053-stage3-jsonl", default="")
    parser.add_argument("--t070-echo-jsonl", default="")
    parser.add_argument("--val-parquet", default="")
    parser.add_argument("--author-lookup-path", default="")
    parser.add_argument("--student-dir", default="")
    parser.add_argument("--expected-dialogues-per-arm", type=int, default=EXPECTED_DIALOGUES_PER_ARM)
    parser.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    parser.add_argument("--gen-max-tokens", type=int, default=GEN_MAX_TOKENS)
    parser.add_argument("--synthetic-problems-json", default="")
    parser.add_argument("--allow-synthetic-tokenizer", action="store_true")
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
    val_p = (
        Path(args.val_parquet)
        if args.val_parquet
        else base_p / "data" / "routeA_t026" / "val.parquet"
    )
    al_p = (
        Path(args.author_lookup_path)
        if args.author_lookup_path
        else base_p / "runs" / "t051_cs_bsp_dev100_v1" / "author_transfer_lookup.json"
    )
    stu_dir = (
        Path(args.student_dir)
        if args.student_dir
        else base_p / "weights" / "Meta-Llama-3.1-8B-Instruct"
    )

    for p in (base_p, t053_p, echo_p, val_p, al_p, stu_dir):
        assert_no_forbidden_t085_path(p)

    if args.synthetic_problems_json:
        probs = json.loads(Path(args.synthetic_problems_json).read_text(encoding="utf-8"))
    else:
        ds = load_dev100_problems_no_hash(
            val_parquet=val_p, base_dir=base_p, author_lookup_path=al_p, num_problems=100, seed=42
        )
        probs = ds["problems"]
    prob_by_id = {str(p["source_id"]): p for p in probs}
    dialogues_by_arm = _load_dialogues_readonly(t053_stage3_jsonl=t053_p, t070_echo_jsonl=echo_p)

    if args.allow_synthetic_tokenizer:
        tokenizer: Any = _SyntheticWhitespaceTokenizer()
        tok_source = "synthetic_whitespace"
        require_auth = False
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(stu_dir), local_files_only=True, trust_remote_code=False
        )
        tok_source = str(stu_dir)
        require_auth = True

    res = run_preflight_1200_check(
        prob_by_id=prob_by_id,
        dialogues_by_arm=dialogues_by_arm,
        tokenizer=tokenizer,
        expected_dialogues_per_arm=int(args.expected_dialogues_per_arm),
        max_model_len=int(args.max_model_len),
        gen_max_tokens=int(args.gen_max_tokens),
        require_author_module=require_auth,
    )
    res["tokenizer_source"] = tok_source

    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("---")
    print(f"status: {res['status']}")
    print(f"rc: {res['rc']}")
    print("calls: 0")
    print(f"failures: {res['total_anomalies']}")
    print(f"total_anomalies: {res['total_anomalies']}")
    print(f"total_dialogues_checked: {res['total_dialogues_checked']}")
    print(f"total_teacher_turns: {res['total_teacher_turns']}")
    print(f"total_student_turns: {res['total_student_turns']}")
    print(
        f"max_total_tokens_plus_800: N={res['global_max_total_tokens_plus_gen']['N']} "
        f"T={res['global_max_total_tokens_plus_gen']['T']} "
        f"B={res['global_max_total_tokens_plus_gen']['B']} "
        f"limit={res['max_model_len']}"
    )
    th = res["totals_hard_anomalies"]
    print(
        f"hard_anomalies_breakdown: teacher_mismatch={th['teacher_turn_mismatch_vs_rollout']} "
        f"student_mismatch_stripped={th['student_turn_mismatch_vs_rollout_stripped']} "
        f"abnormal_before_think={th['abnormal_text_before_think']} "
        f"unclosed_mem_vis={th['unclosed_memory_in_visible_base']} "
        f"unclosed_proto_vis={th['unclosed_protocol_in_visible_base']} "
        f"closed_mem_proto_vis={th['closed_memory_or_protocol_in_visible_base']} "
        f"residual_T={th['residual_tags_in_T_final']} "
        f"residual_B={th['residual_tags_in_B_final']} "
        f"T_over_12288={th['T_prompt_plus_gen_exceeds_max_len']} "
        f"B_over_12288={th['B_prompt_plus_gen_exceeds_max_len']}"
    )
    ti = res["totals_informational"]
    print(
        f"informational: student_ws_only_diff={ti['student_turn_whitespace_only_diff']} "
        f"raw_blanked={ti['raw_no_think_tags_blanked']} "
        f"raw_unclosed_think={ti['raw_unclosed_think']} "
        f"raw_orphan_close_think={ti['raw_orphan_close_think']} "
        f"unclosed_mem_in_think={ti['unclosed_memory_inside_think']} "
        f"N_over_12288={ti['N_prompt_plus_gen_exceeds_max_len']}"
    )
    print(f"hash_computed: {res['hash_computed']}")
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
