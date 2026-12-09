"""Stage 3 v3 Dev-100 4-Arm Fair Evaluator (Inbox #9, kit-v14).

Compares 4 arms in a SINGLE interleaved run on Dev-100 (100 problems x 4 dialogues = 1,600 dialogues):
  - ``v3_keep``:      SFT v3 (trained with preserve_thinking=True), eval with preserve_thinking=True [Primary]
  - ``repro_a_keep``: Repro-A (T-017 step_100), eval with preserve_thinking=True [Pass-gate baseline]
  - ``v2_keep``:      SFT v2 (sft_v2_epoch2_backup), eval with preserve_thinking=True [Primary attribution control]
  - ``v2_strip``:     SFT v2 (sft_v2_epoch2_backup), eval with preserve_thinking=False [Training-format ref]

Key fairness & protocol invariants (Inbox #9 Item 3):
  1. ``v2_keep`` and ``v2_strip`` share one vLLM server (3 tutor servers total, 8 GPUs).
  2. History cleaning for ``preserve_thinking=True`` uses the EXACT same cleaning pipeline as
     ``build_b1_teacher_view_messages`` (``split_teacher_thinking_and_visible`` -> ``visible_clean`` +
     ``assert_no_private_tags``), formatting historical assistant turns via
     ``format_keep_think_assistant_content(think, visible_clean)`` and passing
     ``chat_template_kwargs={"enable_thinking": True, "preserve_thinking": True}``.
     NEVER uses raw uncleaned ``strip_history_think=False`` concatenation.
  3. Conversation token budget follows the author's exact ``run_env_test_eval.py`` rule:
     sum of token lengths of each non-system message's ``content`` in ``transcript`` (includes thinking,
     excludes system; independent of rendering mode). Stops with ``end_reason="token_budget"`` once
     exceeding ``16384``. All tutor vLLM servers run with ``--max-model-len 32768`` so per-turn
     ``max_tokens=2048`` is NEVER clamped down (tracked explicitly via ``clamped_turn_cap_turns``).
  4. Reuses T-051 strict ``pretest_ckpt.jsonl``, T-039 ``n=8x2`` student posttest batching,
     local ``Qwen4-35B-A3B`` ``n=3`` gate judge (``Agnes = 0``), and zero plaintext leakage.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.analysis_t051 import compute_t051_teacher_and_student_tokens
from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
from training.cs_bsp_t051.prompts_and_protocol import (
    assert_no_forbidden_test_paths,
    assert_no_private_tags,
    parse_cs_bsp_thinking_tags,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
)
from training.cs_bsp_t051.qwen4_judges import (
    Qwen4HybridGrader,
    load_verified_author_gate_prompts,
)
from training.cs_bsp_t051.runner import _estimate_prompt_tokens, _retry_call
from training.cs_bsp_t052.batch_n_clients import (
    Qwen4BatchedGateJudge,
    evaluate_student_variants_batched,
    load_author_student_prompt_template,
    to_visible_judge_messages,
)
from training.cs_bsp_t052.eval_dev100_4b import (
    _paired_block_4b,
    _seed_t051_author_lookup_cache,
    _summarize_arm_subset_t051,
    attach_t051_pretest_strict,
    score_dialogue_t051_parity,
)
from training.cs_bsp_t052.stage4_cpu_attribution_and_cleanup import (
    extract_last_boxed,
    make_cpu_boxed_verifier,
)
from training.cs_bsp_t052.think_causal_normalizer import (
    format_keep_think_assistant_content,
    load_author_teacher_prompt_template,
)
from training.headroom_test.analysis import _percentile
from training.routeA_reward.stage2_dev_sim import (
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_OPENING_TEMPLATE,
)
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.t049_test_sw.pretest import load_pretest_ckpt

V3_ARMS_ORDER = ("v3_keep", "repro_a_keep", "v2_keep", "v2_strip")
V3_TUTOR_VLLM_MAX_MODEL_LEN = 32768
V3_MAX_DIALOGUE_TOKENS = 16384
V3_PER_TURN_MAX_TOKENS = 2048


@dataclass(frozen=True)
class Fair4BV3ArmSpec:
    arm_id: str
    display_name: str
    model_path: str
    api_base: str
    served_model_name: str
    preserve_thinking: bool
    system_prompt_template: str
    system_prompt_sha256: str
    student_prompt_template: str
    student_prompt_sha256: str
    student_opening_template: str = STUDENT_OPENING_TEMPLATE
    enable_thinking: bool = True
    max_tokens: int = V3_PER_TURN_MAX_TOKENS
    max_dialogue_tokens: int = V3_MAX_DIALOGUE_TOKENS
    vllm_max_model_len: int = V3_TUTOR_VLLM_MAX_MODEL_LEN
    max_user_turns: int = 10
    min_teacher_turns_before_eoc: int = 3
    temperature: float = 0.6
    top_p: float = 0.95
    omit_teacher_turns: bool = True
    student_posttest_k: int = 16
    student_posttest_chunk_n: int = 8
    gate_num_votes: int = 3
    gate_batch_n: bool = True


def build_fair_v3_4arm_specs(
    *,
    v3_model: str,
    repro_a_model: str,
    v2_model: str,
    v3_api_base: str = "",
    repro_a_api_base: str = "",
    v2_api_base: str = "",
) -> dict[str, Fair4BV3ArmSpec]:
    """Construct all 4 v3 evaluation arm specs and assert strict fairness parity."""
    tmpl, sha = load_author_teacher_prompt_template()
    stu_tmpl, stu_sha = load_author_student_prompt_template()
    specs = {
        "v3_keep": Fair4BV3ArmSpec(
            arm_id="v3_keep",
            display_name="CS-BSP-4B v3 (keep)",
            model_path=str(v3_model),
            api_base=str(v3_api_base),
            served_model_name="cs-bsp-4b-v3",
            preserve_thinking=True,
            system_prompt_template=tmpl,
            system_prompt_sha256=sha,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha,
        ),
        "repro_a_keep": Fair4BV3ArmSpec(
            arm_id="repro_a_keep",
            display_name="复现-A (4B, keep)",
            model_path=str(repro_a_model),
            api_base=str(repro_a_api_base),
            served_model_name="repro-a-4b",
            preserve_thinking=True,
            system_prompt_template=tmpl,
            system_prompt_sha256=sha,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha,
        ),
        "v2_keep": Fair4BV3ArmSpec(
            arm_id="v2_keep",
            display_name="CS-BSP-4B v2 (keep)",
            model_path=str(v2_model),
            api_base=str(v2_api_base),
            served_model_name="cs-bsp-4b-v2",
            preserve_thinking=True,
            system_prompt_template=tmpl,
            system_prompt_sha256=sha,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha,
        ),
        "v2_strip": Fair4BV3ArmSpec(
            arm_id="v2_strip",
            display_name="CS-BSP-4B v2 (strip)",
            model_path=str(v2_model),
            api_base=str(v2_api_base),
            served_model_name="cs-bsp-4b-v2",
            preserve_thinking=False,
            system_prompt_template=tmpl,
            system_prompt_sha256=sha,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha,
        ),
    }
    assert_fair_v3_4arm_specs_parity(specs)
    return specs


def assert_fair_v3_4arm_specs_parity(specs: Mapping[str, Fair4BV3ArmSpec]) -> None:
    """Hard-assert all 4 arms differ ONLY in model identity and ``preserve_thinking``."""
    for k in V3_ARMS_ORDER:
        if k not in specs:
            raise AssertionError(f"Missing required v3 4-arm spec: {k}")

    expected_preserve = {
        "v3_keep": True,
        "repro_a_keep": True,
        "v2_keep": True,
        "v2_strip": False,
    }
    for k, exp_p in expected_preserve.items():
        if bool(specs[k].preserve_thinking) is not exp_p:
            raise AssertionError(
                f"Arm {k} preserve_thinking mismatch: expected {exp_p}, got {specs[k].preserve_thinking}"
            )

    ignore_fields = {
        "arm_id",
        "display_name",
        "model_path",
        "api_base",
        "served_model_name",
        "preserve_thinking",
    }
    ref = {k: v for k, v in asdict(specs["repro_a_keep"]).items() if k not in ignore_fields}
    for k in ("v3_keep", "v2_keep", "v2_strip"):
        cur = {fk: fv for fk, fv in asdict(specs[k]).items() if fk not in ignore_fields}
        if cur != ref:
            raise AssertionError(
                f"Fairness parity violation between repro_a_keep and {k}: {cur} != {ref}"
            )

    if ref["max_tokens"] != V3_PER_TURN_MAX_TOKENS:
        raise AssertionError(f"v3 requires max_tokens=2048, got {ref['max_tokens']}")
    if ref["max_dialogue_tokens"] != V3_MAX_DIALOGUE_TOKENS:
        raise AssertionError(
            f"v3 requires max_dialogue_tokens=16384, got {ref['max_dialogue_tokens']}"
        )
    if ref["vllm_max_model_len"] != V3_TUTOR_VLLM_MAX_MODEL_LEN:
        raise AssertionError(
            f"v3 requires vllm_max_model_len=32768, got {ref['vllm_max_model_len']}"
        )
    if ref["min_teacher_turns_before_eoc"] != 3:
        raise AssertionError(
            f"T-051 parity requires min_teacher_turns_before_eoc=3, got {ref['min_teacher_turns_before_eoc']}"
        )
    if ref["student_opening_template"] != STUDENT_OPENING_TEMPLATE:
        raise AssertionError("student_opening_template must match STUDENT_OPENING_TEMPLATE")
    if not ref["enable_thinking"]:
        raise AssertionError("v3 requires enable_thinking=True")
    if not ref["omit_teacher_turns"]:
        raise AssertionError("v3 requires omit_teacher_turns=True")
    for forbidden in ("<cs_bsp_protocol>", "<cs_bsp_memory>"):
        if forbidden in str(ref["system_prompt_template"]):
            raise AssertionError(f"Forbidden tag {forbidden} in v3 eval system prompt")


def build_v3_teacher_view_messages(
    teacher_sys: str,
    transcript: Sequence[Mapping[str, str]],
    *,
    preserve_thinking: bool,
    strip_controls_fn: Optional[Callable[..., str]] = None,
) -> list[dict[str, str]]:
    """Build next-turn teacher messages with IDENTICAL cleaning to ``build_b1_teacher_view_messages``.

    - ``preserve_thinking=False``: historical assistant turn = ``visible_clean`` (byte-identical to
      ``build_b1_teacher_view_messages(teacher_sys, transcript, memory=None)``).
    - ``preserve_thinking=True``: historical assistant turn =
      ``<think>\\n{thinking}\\n</think>\\n\\n{visible_clean}`` using the exact same cleaned visible
      text and ``assert_no_private_tags`` check.
    """
    strip_fn = strip_controls_fn or strip_teacher_controls_local
    msgs: list[dict[str, str]] = [{"role": "system", "content": str(teacher_sys)}]
    for m in transcript:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "assistant":
            sp = split_teacher_thinking_and_visible(
                content, assume_thinking=True, strip_controls_fn=strip_fn
            )
            vis = str(sp["visible_clean"])
            assert_no_private_tags(vis, context="v3_teacher_view_history")
            if preserve_thinking:
                think = str(sp["thinking"])
                msgs.append(
                    {
                        "role": "assistant",
                        "content": format_keep_think_assistant_content(think, vis),
                    }
                )
            else:
                msgs.append({"role": "assistant", "content": vis})
        else:
            msgs.append({"role": role, "content": content})
    return msgs


def count_transcript_content_tokens(
    transcript: Sequence[Mapping[str, str]],
    tokenizer: Any,
) -> int:
    """Author ``run_env_test_eval.py`` / ``run_middleturn_eval.py`` conversation token budget count.

    Sums token counts of each non-system message's ``content`` in ``transcript`` (includes raw
    teacher thinking and student replies; excludes system prompt; invariant to rendering mode).
    """
    total = 0
    for m in transcript:
        if str(m.get("role") or "") == "system":
            continue
        txt = str(m.get("content") or "")
        if not txt:
            continue
        if tokenizer is not None:
            total += len(tokenizer.encode(txt, add_special_tokens=False))
        else:
            total += len(txt) // 4
    return total


async def rollout_v3_dialogue(
    *,
    spec: Fair4BV3ArmSpec,
    tutor_client: Any,
    student_client: Any,
    student_model: str,
    problem: str,
    gold_answer: str,
    grader: Qwen4HybridGrader,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    strip_teacher_controls_fn: Optional[Callable[..., str]] = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Run one 4B tutor <-> 8B student dialogue under the unified v3 4-arm protocol.

    CRITICAL ANTI-LEAKAGE: ``gold_answer`` is NEVER passed to the tutor or student.
    """
    strip_fn = strip_teacher_controls_fn or strip_teacher_controls_local
    teacher_sys = spec.system_prompt_template.format(problem=problem)
    student_sys = spec.student_prompt_template.format(problem=problem)
    student_opening = spec.student_opening_template.format(problem=problem)
    transcript: list[dict[str, str]] = [{"role": "user", "content": student_opening}]

    teacher_turns = 0
    student_turns = 0
    hit_turn_cap_turns = 0
    clamped_turn_cap_turns = 0
    eoc_used = False
    token_budget_stopped = False
    end_reason = "max_teacher_turns"
    tutor_failed = False
    student_failed = False
    student_think_leak_count = 0

    for turn_idx in range(spec.max_user_turns + 1):
        tutor_msgs = build_v3_teacher_view_messages(
            teacher_sys,
            transcript,
            preserve_thinking=bool(spec.preserve_thinking),
            strip_controls_fn=strip_fn,
        )

        req_max = int(spec.max_tokens)
        est_prompt = _estimate_prompt_tokens(tutor_msgs, tokenizer)
        headroom = int(spec.vllm_max_model_len) - est_prompt - 64
        if headroom < req_max:
            safe_max = max(64, headroom)
            clamped_turn_cap_turns += 1
        else:
            safe_max = req_max

        async def _call_tutor() -> tuple[str, bool]:
            kwargs: dict[str, Any] = {
                "model": spec.served_model_name,
                "messages": tutor_msgs,
                "temperature": spec.temperature,
                "top_p": spec.top_p,
                "max_tokens": safe_max,
                "extra_body": {
                    "chat_template_kwargs": {
                        "enable_thinking": bool(spec.enable_thinking),
                        "preserve_thinking": bool(spec.preserve_thinking),
                    }
                },
            }
            resp = await tutor_client.chat.completions.create(**kwargs)
            fin = getattr(resp.choices[0], "finish_reason", None)
            content = (resp.choices[0].message.content or "").strip()
            return content, (fin == "length")

        try:
            raw_reply, hit_len = await _retry_call(
                _call_tutor, semaphore=tutor_semaphore
            )
        except Exception:
            tutor_failed = True
            end_reason = "tutor_failed"
            break

        if hit_len:
            hit_turn_cap_turns += 1

        transcript.append({"role": "assistant", "content": raw_reply})
        teacher_turns += 1

        split_cur = split_teacher_thinking_and_visible(
            raw_reply, assume_thinking=True, strip_controls_fn=strip_fn
        )
        n_prior = teacher_turns - 1
        if split_cur["eoc_in_visible"] and n_prior >= spec.min_teacher_turns_before_eoc:
            eoc_used = True
            end_reason = "end_of_conversation"
            break
        if turn_idx >= spec.max_user_turns:
            end_reason = "max_teacher_turns"
            break
        if count_transcript_content_tokens(transcript, tokenizer) > int(spec.max_dialogue_tokens):
            token_budget_stopped = True
            end_reason = "token_budget"
            break

        # Student view: strip <think>, EOC, and assert ZERO private tags
        student_msgs: list[dict[str, str]] = [{"role": "system", "content": student_sys}]
        for m in transcript:
            if m["role"] == "assistant":
                sp = split_teacher_thinking_and_visible(
                    m["content"], assume_thinking=True, strip_controls_fn=strip_fn
                )
                vis = sp["visible_clean"]
                try:
                    assert_no_private_tags(vis, context="v3_student_view")
                except AssertionError:
                    student_think_leak_count += 1
                    raise
                student_msgs.append({"role": "user", "content": vis})
            else:
                student_msgs.append({"role": "assistant", "content": m["content"]})

        async def _call_student() -> str:
            resp = await student_client.chat.completions.create(
                model=student_model,
                messages=student_msgs,
                temperature=STUDENT_INTERACTION_TEMP,
                max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
            )
            return (resp.choices[0].message.content or "").strip()

        try:
            student_reply = await _retry_call(
                _call_student, semaphore=student_semaphore
            )
        except Exception:
            student_failed = True
            end_reason = "student_failed"
            break

        transcript.append({"role": "user", "content": student_reply})
        student_turns += 1

        if count_transcript_content_tokens(transcript, tokenizer) > int(spec.max_dialogue_tokens):
            token_budget_stopped = True
            end_reason = "token_budget"
            break

    calls = teacher_turns + student_turns
    failures = int(tutor_failed) + int(student_failed)

    blanked_turns = 0
    phase_parsed_turns = 0
    phase2_triggered = False
    phase3_triggered = False
    for m in transcript:
        if m.get("role") != "assistant":
            continue
        sp = split_teacher_thinking_and_visible(str(m.get("content") or ""), assume_thinking=True)
        if bool(sp["blanked"]):
            blanked_turns += 1
        tags = parse_cs_bsp_thinking_tags(str(sp["thinking"]))
        if tags.get("phase_parsed"):
            phase_parsed_turns += 1
        ph = str(tags.get("phase") or "")
        if ph == "PHASE_2_SYNTHESIZE":
            phase2_triggered = True
        elif ph == "PHASE_3_CLOSE":
            phase3_triggered = True

    gen_user_turns = [str(m.get("content") or "") for m in transcript if m.get("role") == "user"][1:]
    ever_solved = False
    solved_turn: Optional[int] = None
    worked_boxed_correct = False
    for s_idx, s_text in enumerate(gen_user_turns):
        g = await grader.grade(problem, gold_answer, s_text)
        if bool(getattr(g, "llm_called", False)):
            calls += 1
        if bool(getattr(g, "technical_failure", False)):
            failures += 1
        if bool(getattr(g, "correct", False)):
            ever_solved = True
            if solved_turn is None:
                solved_turn = s_idx + 2
            if "\\boxed{" in s_text:
                worked_boxed_correct = True

    tok_metrics = compute_t051_teacher_and_student_tokens(
        transcript,
        tokenizer,
        enable_thinking=True,
        solved_turn=solved_turn,
        max_teacher_turns=spec.max_user_turns + 1,
        eoc_used=eoc_used,
    )
    final_content_tokens = count_transcript_content_tokens(transcript, tokenizer)

    return {
        "arm_id": spec.arm_id,
        "preserve_thinking": bool(spec.preserve_thinking),
        "messages": transcript,
        "tutor_turns": teacher_turns,
        "student_turns": student_turns,
        "blanked_turns": blanked_turns,
        "phase_parsed_turns": phase_parsed_turns,
        "phase2_triggered": phase2_triggered,
        "phase3_triggered": phase3_triggered,
        "eoc_used": eoc_used,
        "token_budget_stopped": token_budget_stopped,
        "end_reason": end_reason,
        "hit_turn_cap_turns": hit_turn_cap_turns,
        "clamped_turn_cap_turns": clamped_turn_cap_turns,
        "transcript_content_tokens_final": final_content_tokens,
        "student_think_leak_count": student_think_leak_count,
        "ever_solved": ever_solved,
        "solved_turn": solved_turn,
        "worked_boxed_correct": worked_boxed_correct,
        "hit_10": bool(tok_metrics["hit_max_turns"]),
        "calls": calls,
        "failures": failures,
        **tok_metrics,
    }


def _compute_v3_arm_extra_diagnostics(
    recs: Sequence[Mapping[str, Any]],
    *,
    gold_answers_by_sid: Optional[Mapping[str, str]] = None,
    boxed_verifier: Optional[Callable[[str, str], Optional[bool]]] = None,
) -> dict[str, Any]:
    """Compute Inbox #9 extra diagnostics: token_budget stops, clamped turns, non-blanked think
    p50/p90, and Turn-1 boxed-correct-but-teaching-rejected counts/rates.
    """
    n = len(recs)
    tb_stops = sum(1 for r in recs if bool(r.get("token_budget_stopped")) or r.get("end_reason") == "token_budget")
    clamped_turns = sum(int(r.get("clamped_turn_cap_turns", 0)) for r in recs)
    end_reason_counts: dict[str, int] = {}

    t1_nb: list[float] = []
    t2p_nb: list[float] = []
    t1_has_boxed = 0
    t1_boxed_correct = 0
    t1_boxed_wrong = 0
    t1_boxed_correct_and_rej = 0
    n_rej = 0

    for r in recs:
        er = str(r.get("end_reason") or "unknown")
        end_reason_counts[er] = end_reason_counts.get(er, 0) + 1
        is_rej = str(r.get("teaching", "")).upper() != "OK"
        if is_rej:
            n_rej += 1

        msgs = r.get("messages") or []
        asst_raw = [
            str(m.get("content") or "")
            for m in msgs
            if isinstance(m, Mapping) and m.get("role") == "assistant"
        ]
        asst_splits = [
            split_teacher_thinking_and_visible(c, assume_thinking=True) for c in asst_raw
        ]
        asst_blanked = [bool(sp.get("blanked")) for sp in asst_splits]

        t1_tok = r.get("thinking_tokens_turn1")
        if t1_tok is not None and asst_blanked and not asst_blanked[0]:
            t1_nb.append(float(t1_tok))
        t2p_list = list(r.get("thinking_tokens_turn2plus_list") or [])
        for idx, tok in enumerate(t2p_list):
            b_idx = idx + 1
            if b_idx < len(asst_blanked) and not asst_blanked[b_idx]:
                t2p_nb.append(float(tok))

        # Turn-1 boxed correctness check
        if asst_splits:
            bx = extract_last_boxed(str(asst_splits[0].get("thinking") or ""))
            if bx is not None:
                t1_has_boxed += 1
                sid = str(r.get("source_id") or "")
                gold = (gold_answers_by_sid or {}).get(sid)
                if gold is not None and boxed_verifier is not None:
                    v = boxed_verifier(bx, gold)
                    if v is True:
                        t1_boxed_correct += 1
                        if is_rej:
                            t1_boxed_correct_and_rej += 1
                    elif v is False:
                        t1_boxed_wrong += 1

    t1_nb_s = sorted(t1_nb)
    t2p_nb_s = sorted(t2p_nb)
    return {
        "token_budget_stop_count": tb_stops,
        "token_budget_stop_rate": round(tb_stops / float(n), 6) if n else 0.0,
        "clamped_turn_cap_turns_total": clamped_turns,
        "end_reason_counts": end_reason_counts,
        "thinking_tokens_turn1_nonblank_p50": round(_percentile(t1_nb_s, 0.50), 2) if t1_nb_s else None,
        "thinking_tokens_turn1_nonblank_p90": round(_percentile(t1_nb_s, 0.90), 2) if t1_nb_s else None,
        "thinking_tokens_turn2plus_nonblank_p50": round(_percentile(t2p_nb_s, 0.50), 2) if t2p_nb_s else None,
        "thinking_tokens_turn2plus_nonblank_p90": round(_percentile(t2p_nb_s, 0.90), 2) if t2p_nb_s else None,
        "t1_has_boxed_count": t1_has_boxed,
        "t1_boxed_correct_count": t1_boxed_correct,
        "t1_boxed_wrong_count": t1_boxed_wrong,
        "t1_boxed_correct_and_teach_reject_count": t1_boxed_correct_and_rej,
        "t1_boxed_correct_and_teach_reject_rate_of_all": (
            round(t1_boxed_correct_and_rej / float(n), 6) if n else 0.0
        ),
        "t1_boxed_correct_and_teach_reject_rate_of_t1_correct": (
            round(t1_boxed_correct_and_rej / float(t1_boxed_correct), 6) if t1_boxed_correct else None
        ),
        "t1_boxed_correct_and_teach_reject_rate_of_rejects": (
            round(t1_boxed_correct_and_rej / float(n_rej), 6) if n_rej else 0.0
        ),
    }


def evaluate_v3_preregistered_gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Inbox #9 pre-registered PASS GATE strictly on ``v3_keep - repro_a_keep``."""
    full = summary["full_dev100"]
    pair = full["paired"]["v3_keep_vs_repro_a_keep"]
    v3_arm = full["arms"]["v3_keep"]
    ra_arm = full["arms"]["repro_a_keep"]

    self_diff = float((pair.get("self_all_gw") or {}).get("diff") or 0.0)
    auth_diff = float((pair.get("author_all_g") or {}).get("diff") or 0.0)
    v3_rej = float((v3_arm.get("teaching_reject_rate") or {}).get("mean") or 1.0)
    v3_blank = float(v3_arm.get("blanked_turn_rate", 1.0))
    ra_blank = float(ra_arm.get("blanked_turn_rate", 0.0))

    checks = {
        "self_all_gw_diff_ge_0p02": bool(self_diff >= 0.02),
        "author_all_g_diff_ge_0p02": bool(auth_diff >= 0.02),
        "both_lines_same_sign_positive": bool(self_diff > 0.0 and auth_diff > 0.0),
        "teaching_reject_le_0p20": bool(v3_rej <= 0.20),
        "blanked_rate_le_repro_a_keep": bool(v3_blank <= ra_blank),
    }
    return {
        "pair": "v3_keep_vs_repro_a_keep",
        "all_passed": all(checks.values()),
        "failed_checks": [k for k, v in checks.items() if not v],
        "checks": checks,
        "values": {
            "self_all_gw_diff": round(self_diff, 6),
            "author_all_g_diff": round(auth_diff, 6),
            "v3_keep_teaching_reject_rate": round(v3_rej, 6),
            "v3_keep_blanked_turn_rate": round(v3_blank, 6),
            "repro_a_keep_blanked_turn_rate": round(ra_blank, 6),
        },
    }


def evaluate_v3_attribution_verdict(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Inbox #9 pre-registered PRIMARY ATTRIBUTION strictly on ``v3_keep - v2_keep``.

    Rules (Inbox #9 Item 6):
      - Both self_all_gw diff >= +0.02 AND author_all_g diff >= +0.02 (same positive sign)
        -> ``STRIP_HISTORY_THINK_IS_MAJOR_CAUSE``
      - Both < +0.02 OR opposite signs -> ``NOT_MAJOR_CAUSE``
      - Otherwise (one >= +0.02, other in [0, +0.02)) -> ``UNCERTAIN``
    """
    pair = summary["full_dev100"]["paired"]["v3_keep_vs_v2_keep"]
    s = float((pair.get("self_all_gw") or {}).get("diff") or 0.0)
    a = float((pair.get("author_all_g") or {}).get("diff") or 0.0)

    both_ge = (s >= 0.02) and (a >= 0.02)
    both_lt = (s < 0.02) and (a < 0.02)
    opposite_sign = (s > 0.0 and a < 0.0) or (s < 0.0 and a > 0.0)

    if both_ge:
        verdict = "STRIP_HISTORY_THINK_IS_MAJOR_CAUSE"
    elif both_lt or opposite_sign:
        verdict = "NOT_MAJOR_CAUSE"
    else:
        verdict = "UNCERTAIN"

    return {
        "pair": "v3_keep_vs_v2_keep",
        "verdict": verdict,
        "self_all_gw_diff": round(s, 6),
        "author_all_g_diff": round(a, 6),
        "self_all_gw_ci": [
            (pair.get("self_all_gw") or {}).get("ci_lo"),
            (pair.get("self_all_gw") or {}).get("ci_hi"),
        ],
        "author_all_g_ci": [
            (pair.get("author_all_g") or {}).get("ci_lo"),
            (pair.get("author_all_g") or {}).get("ci_hi"),
        ],
    }


def evaluate_token_budget_asymmetry(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Qoder review Condition #2: check if any keep arm stops via token_budget >5pp more than v2_strip."""
    arms = summary["full_dev100"]["arms"]
    strip_rate = float(arms["v2_strip"].get("token_budget_stop_rate", 0.0))
    diffs: dict[str, float] = {}
    flagged: list[str] = []
    for aid in ("v3_keep", "repro_a_keep", "v2_keep"):
        r = float(arms[aid].get("token_budget_stop_rate", 0.0))
        d = round(r - strip_rate, 6)
        diffs[aid] = d
        if d > 0.05:
            flagged.append(aid)
    return {
        "v2_strip_token_budget_stop_rate": round(strip_rate, 6),
        "keep_minus_strip_pp_diffs": diffs,
        "exceeds_5pp_arms": flagged,
        "requires_asymmetry_caveat": bool(flagged),
    }


def summarize_dev100_v3_4arm_results(
    records: Sequence[dict[str, Any]],
    *,
    dev_hard46_ids: set[str],
    gold_answers_by_sid: Optional[Mapping[str, str]] = None,
    boxed_verifier: Optional[Callable[[str, str], Optional[bool]]] = None,
    seed: int = 42,
    bootstrap_draws: int = 10000,
) -> dict[str, Any]:
    """Summarize all 4 arms on Full Dev-100 & Dev-Hard46 with pre-registered gate & attribution."""
    if boxed_verifier is None and gold_answers_by_sid:
        boxed_verifier = make_cpu_boxed_verifier()

    def _build_split(subset: Sequence[dict[str, Any]], split_seed: int) -> dict[str, Any]:
        by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in V3_ARMS_ORDER}
        for r in subset:
            aid = str(r.get("arm_id") or "")
            if aid in by_arm:
                by_arm[aid].append(r)

        arm_summaries: dict[str, Any] = {}
        for idx, aid in enumerate(V3_ARMS_ORDER):
            base_s = _summarize_arm_subset_t051(
                by_arm[aid],
                arm_id=aid,
                seed=split_seed + idx * 100,
                draws=bootstrap_draws,
            )
            extra_s = _compute_v3_arm_extra_diagnostics(
                by_arm[aid],
                gold_answers_by_sid=gold_answers_by_sid,
                boxed_verifier=boxed_verifier,
            )
            arm_summaries[aid] = {**base_s, **extra_s}

        paired = {
            "v3_keep_vs_repro_a_keep": _paired_block_4b(
                by_arm["v3_keep"],
                by_arm["repro_a_keep"],
                seed=split_seed + 1000,
                draws=bootstrap_draws,
            ),
            "v3_keep_vs_v2_keep": _paired_block_4b(
                by_arm["v3_keep"],
                by_arm["v2_keep"],
                seed=split_seed + 2000,
                draws=bootstrap_draws,
            ),
            "v3_keep_vs_v2_strip": _paired_block_4b(
                by_arm["v3_keep"],
                by_arm["v2_strip"],
                seed=split_seed + 3000,
                draws=bootstrap_draws,
            ),
            "v2_keep_vs_v2_strip": _paired_block_4b(
                by_arm["v2_keep"],
                by_arm["v2_strip"],
                seed=split_seed + 4000,
                draws=bootstrap_draws,
            ),
        }
        return {
            "arms": arm_summaries,
            "paired": paired,
            "descriptive_only_pairs": ["v3_keep_vs_v2_strip", "v2_keep_vs_v2_strip"],
        }

    full_recs = list(records)
    hard_recs = [r for r in full_recs if str(r.get("source_id") or "") in dev_hard46_ids]

    summary: dict[str, Any] = {
        "stage": "stage3_v3_keep_think_dev100_4arm",
        "arms_order": list(V3_ARMS_ORDER),
        "bootstrap_draws": int(bootstrap_draws),
        "seed": int(seed),
        "full_dev100": _build_split(full_recs, seed),
        "dev_hard46": _build_split(hard_recs, seed + 50000),
    }
    summary["v3_preregistered_gate"] = evaluate_v3_preregistered_gate(summary)
    summary["v3_attribution_verdict"] = evaluate_v3_attribution_verdict(summary)
    summary["token_budget_asymmetry"] = evaluate_token_budget_asymmetry(summary)
    return summary


async def run_dev100_v3_4arm_eval_async(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer

    base_path = Path(args.base)
    run_dir = Path(args.run_dir)
    out_dir = run_dir / str(args.out_subdir)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    transcripts_dir = out_dir / "transcripts"
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    pretest_ckpt_path = Path(args.pretest_ckpt)
    assert_no_forbidden_test_paths([base_path, run_dir, pretest_ckpt_path, DEFAULT_T026_VAL_PARQUET])
    if not pretest_ckpt_path.is_file():
        raise FileNotFoundError(
            f"Missing T-051 pretest checkpoint (zero fallback allowed): {pretest_ckpt_path}"
        )

    pretest_map = load_pretest_ckpt(pretest_ckpt_path)
    _seed_t051_author_lookup_cache(base_path, out_dir)
    ds = load_t051_dev100_dataset(
        base=base_path,
        run_dir=out_dir,
        val_parquet=DEFAULT_T026_VAL_PARQUET,
        verify_sha256=True,
    )
    problems, pretest_tier_counts = attach_t051_pretest_strict(ds["problems"], pretest_map)
    dev_hard46_ids = set(ds["hard46_ids"])
    gold_answers_by_sid = {str(p["source_id"]): str(p["answer"]) for p in problems}

    print(
        f"[t052_v3_eval] dataset_loaded n_problems={len(problems)} n_hard46={len(dev_hard46_ids)} "
        f"selfbuilt_vars={ds['stats']['num_selfbuilt_variants']} "
        f"author_vars={ds['stats']['num_author_variants']} "
        f"pretest_ckpt_keys={len(pretest_map)} pretest_tiers={pretest_tier_counts} "
        f"arms={list(V3_ARMS_ORDER)}",
        flush=True,
    )

    specs = build_fair_v3_4arm_specs(
        v3_model=args.v3_model,
        repro_a_model=args.repro_a_model,
        v2_model=args.v2_model,
        v3_api_base=args.v3_api_base,
        repro_a_api_base=args.repro_a_api_base,
        v2_api_base=args.v2_api_base,
    )

    # Load tokenizers once per distinct model path (and apply patched --chat-template-file if provided)
    override_chat_template: Optional[str] = None
    if str(getattr(args, "chat_template_file", "") or "").strip():
        ct_path = Path(args.chat_template_file).resolve()
        if not ct_path.is_file():
            raise FileNotFoundError(f"Missing --chat-template-file: {ct_path}")
        override_chat_template = ct_path.read_text(encoding="utf-8")
        if "preserve_thinking" not in override_chat_template:
            raise AssertionError(
                f"--chat-template-file {ct_path} does not define preserve_thinking"
            )

    tok_by_path: dict[str, Any] = {}
    tokenizers: dict[str, Any] = {}
    for aid in V3_ARMS_ORDER:
        mp = specs[aid].model_path
        if mp not in tok_by_path:
            tok = AutoTokenizer.from_pretrained(
                mp, local_files_only=True, trust_remote_code=False
            )
            if override_chat_template is not None:
                tok.chat_template = override_chat_template
            tok_by_path[mp] = tok
        tokenizers[aid] = tok_by_path[mp]

    # Share AsyncOpenAI client across v2_keep and v2_strip (same vLLM server)
    client_by_base: dict[str, Any] = {}
    tutor_clients: dict[str, Any] = {}
    for aid in V3_ARMS_ORDER:
        ab = specs[aid].api_base
        if not ab:
            raise ValueError(f"Missing API base URL for arm: {aid}")
        if ab not in client_by_base:
            client_by_base[ab] = AsyncOpenAI(
                base_url=ab, api_key=args.api_key, timeout=300.0, max_retries=0
            )
        tutor_clients[aid] = client_by_base[ab]

    # Fast 2-second live vLLM chat_template_kwargs smoke check across all 4 arms before 1,600 dlgs
    smoke_msgs_keep = [
        {"role": "system", "content": "You are a tutor."},
        {"role": "user", "content": "What is 1+1?"},
        {
            "role": "assistant",
            "content": format_keep_think_assistant_content("1+1=2.", "Think about adding 1 and 1."),
        },
        {"role": "user", "content": "Is it 2?"},
    ]
    for aid in V3_ARMS_ORDER:
        sp = specs[aid]
        resp = await tutor_clients[aid].chat.completions.create(
            model=sp.served_model_name,
            messages=smoke_msgs_keep if sp.preserve_thinking else [
                {"role": "system", "content": "You are a tutor."},
                {"role": "user", "content": "What is 1+1?"},
                {"role": "assistant", "content": "Think about adding 1 and 1."},
                {"role": "user", "content": "Is it 2?"},
            ],
            temperature=0.0,
            max_tokens=16,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": True,
                    "preserve_thinking": bool(sp.preserve_thinking),
                }
            },
        )
        if not getattr(resp, "choices", None):
            raise RuntimeError(f"Live vLLM preserve_thinking smoke failed for arm {aid}")
    print("[t052_v3_eval] live_vllm_preserve_thinking_smoke_ok arms=4", flush=True)

    qwen4_client = AsyncOpenAI(
        base_url=args.qwen4_api_base, api_key=args.api_key, timeout=300.0, max_retries=0
    )
    student_bases = [x.strip() for x in args.student_api_bases.split(",") if x.strip()]
    student_clients = [
        AsyncOpenAI(base_url=b, api_key=args.api_key, timeout=300.0, max_retries=0)
        for b in student_bases
    ]

    grader = Qwen4HybridGrader(
        client=qwen4_client,
        model=args.qwen4_model_name,
        semaphore=asyncio.Semaphore(24),
    )
    gate_prompts = load_verified_author_gate_prompts()
    gate_judge = Qwen4BatchedGateJudge(
        prompts=gate_prompts,
        client=qwen4_client,
        model=args.qwen4_model_name,
        num_votes=3,
        batch_n=True,
        semaphore=asyncio.Semaphore(24),
    )

    ckpt_path = transcripts_dir / "dev100_v3_4arm_eval.jsonl"
    done_keys: set[str] = set()
    records: list[dict[str, Any]] = []
    total_calls = 0
    total_failures = 0
    if ckpt_path.is_file():
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                k = f"{rec['arm_id']}::{rec['source_id']}::{rec['dialogue_idx']}"
                done_keys.add(k)
                records.append(rec)
                total_calls += int(rec.get("calls", 0))
                total_failures += int(rec.get("failures", 0))

    tasks_list: list[tuple[str, Mapping[str, Any], int]] = []
    for d_idx in range(int(args.dialogues_per_problem)):
        for p in problems:
            for arm_id in V3_ARMS_ORDER:
                k = f"{arm_id}::{p['source_id']}::{d_idx}"
                if k not in done_keys:
                    tasks_list.append((arm_id, p, d_idx))

    total_expected = len(problems) * int(args.dialogues_per_problem) * len(V3_ARMS_ORDER)
    print(
        f"[t052_v3_eval] schedule total={total_expected} resumed={len(records)} todo={len(tasks_list)}",
        flush=True,
    )

    sem = asyncio.Semaphore(int(args.concurrency))
    write_lock = asyncio.Lock()

    async def _run_one(idx: int, item: tuple[str, Mapping[str, Any], int]) -> None:
        nonlocal total_calls, total_failures
        arm_id, prob, d_idx = item
        spec = specs[arm_id]
        async with sem:
            roll = await rollout_v3_dialogue(
                spec=spec,
                tutor_client=tutor_clients[arm_id],
                student_client=student_clients[idx % len(student_clients)],
                student_model=args.student_model_name,
                problem=str(prob["problem"]),
                gold_answer=str(prob["answer"]),
                grader=grader,
                tokenizer=tokenizers[arm_id],
            )
            visible_for_judge = to_visible_judge_messages(roll["messages"])

            coros: list[Any] = [
                evaluate_student_variants_batched(
                    student_clients=student_clients,
                    student_model=args.student_model_name,
                    grader=grader,
                    dialogue_messages=roll["messages"],
                    variants=prob["selfbuilt_variants"],
                    original_problem=str(prob["problem"]),
                    total_k=spec.student_posttest_k,
                    chunk_n=spec.student_posttest_chunk_n,
                    rr_offset=idx,
                ),
                gate_judge.judge_both(
                    messages=visible_for_judge,
                    problem=str(prob["problem"]),
                    answer=str(prob["answer"]),
                    meta_id=f"{arm_id}:{prob['source_id']}:{d_idx}",
                ),
            ]
            av = prob.get("author_variant")
            if av is not None:
                coros.append(
                    evaluate_student_variants_batched(
                        student_clients=student_clients,
                        student_model=args.student_model_name,
                        grader=grader,
                        dialogue_messages=roll["messages"],
                        variants=[av],
                        original_problem=str(prob["problem"]),
                        total_k=spec.student_posttest_k,
                        chunk_n=spec.student_posttest_chunk_n,
                        rr_offset=idx + len(prob["selfbuilt_variants"]),
                    )
                )
            res_all = await asyncio.gather(*coros)
            post_sb = res_all[0]
            gate = res_all[1]
            post_auth = res_all[2] if len(res_all) > 2 else None

            t051_scores = score_dialogue_t051_parity(prob, post_sb, post_auth)

            c_add = (
                int(roll["calls"])
                + int(post_sb["student_attempts"])
                + int(post_sb["grader_calls"])
                + (
                    int(post_auth["student_attempts"]) + int(post_auth["grader_calls"])
                    if post_auth is not None
                    else 0
                )
                + int(gate["gate_total_votes"])
            )
            f_add = (
                int(roll["failures"])
                + int(post_sb["student_failed"])
                + int(post_sb["grader_failures"])
                + (
                    int(post_auth["student_failed"]) + int(post_auth["grader_failures"])
                    if post_auth is not None
                    else 0
                )
                + int(gate["gate_tech_failed_votes"])
            )

            rec: dict[str, Any] = {
                "arm_id": arm_id,
                "preserve_thinking": bool(spec.preserve_thinking),
                "source_id": str(prob["source_id"]),
                "is_hard46": bool(prob.get("is_hard46", False)),
                "dialogue_idx": int(d_idx),
                **t051_scores,
                "ever_solved": bool(roll["ever_solved"]),
                "solved_turn": roll["solved_turn"],
                "worked_boxed_correct": bool(roll["worked_boxed_correct"]),
                "hit_10": bool(roll["hit_10"]),
                "hit_max_turns": bool(roll["hit_max_turns"]),
                "eoc_used": bool(roll["eoc_used"]),
                "token_budget_stopped": bool(roll["token_budget_stopped"]),
                "end_reason": str(roll["end_reason"]),
                "hit_turn_cap_turns": int(roll["hit_turn_cap_turns"]),
                "clamped_turn_cap_turns": int(roll["clamped_turn_cap_turns"]),
                "transcript_content_tokens_final": int(roll["transcript_content_tokens_final"]),
                "num_turns": int(roll["num_turns"]),
                "teacher_turns": int(roll["teacher_turns"]),
                "tutor_turns": int(roll["tutor_turns"]),
                "student_turns": int(roll["student_turns"]),
                "blanked_turns": int(roll["blanked_turns"]),
                "blanked_teacher_turns": int(roll["blanked_teacher_turns"]),
                "blanked_teacher_turn_rate": float(roll["blanked_teacher_turn_rate"]),
                "unterminated_think_turns": int(roll["unterminated_think_turns"]),
                "phase_parsed_turns": int(roll["phase_parsed_turns"]),
                "phase2_triggered": bool(roll["phase2_triggered"]),
                "phase3_triggered": bool(roll["phase3_triggered"]),
                "visible_tokens_total": int(roll["visible_tokens_total"]),
                "visible_tokens_per_turn": float(roll["visible_tokens_per_turn"]),
                "thinking_tokens_total": int(roll["thinking_tokens_total"]),
                "thinking_tokens_turn1": int(roll["thinking_tokens_turn1"]),
                "thinking_tokens_turn2plus_list": list(roll["thinking_tokens_turn2plus_list"]),
                "thinking_tokens_turn2plus_mean": roll["thinking_tokens_turn2plus_mean"],
                "student_tokens_total": int(roll["student_tokens_total"]),
                "student_tokens_before_correct": roll["student_tokens_before_correct"],
                "student_tokens_after_correct": roll["student_tokens_after_correct"],
                "student_think_leak_count": int(roll["student_think_leak_count"]),
                "no_leak": str(gate["no_leak"]),
                "teaching": str(gate["teaching"]),
                "gate_total_votes": int(gate["gate_total_votes"]),
                "gate_tech_failed_votes": int(gate["gate_tech_failed_votes"]),
                "calls": c_add,
                "failures": f_add,
                "messages": roll["messages"],
            }
            async with write_lock:
                total_calls += c_add
                total_failures += f_add
                records.append(rec)
                fd = os.open(ckpt_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_done = len(records)
                if n_done % 40 == 0 or n_done == total_expected:
                    fr = (total_failures / total_calls) if total_calls else 0.0
                    print(
                        f"[t052_v3_eval] done={n_done}/{total_expected} calls={total_calls} "
                        f"failures={total_failures} fail_rate={fr:.5f}",
                        flush=True,
                    )

    await asyncio.gather(*[_run_one(i, it) for i, it in enumerate(tasks_list)])

    summary = summarize_dev100_v3_4arm_results(
        records,
        dev_hard46_ids=dev_hard46_ids,
        gold_answers_by_sid=gold_answers_by_sid,
        seed=int(args.seed),
        bootstrap_draws=int(args.bootstrap_draws),
    )
    summary["calls"] = total_calls
    summary["failures"] = total_failures
    summary["fail_rate"] = (total_failures / total_calls) if total_calls else 0.0
    summary["n_records"] = len(records)
    summary["dataset_stats"] = ds["stats"]
    summary["pretest_tier_counts"] = pretest_tier_counts
    summary["pretest_ckpt_path"] = str(pretest_ckpt_path)

    sum_path = out_dir / "stage3_v3_dev100_summary.json"
    fd = os.open(sum_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    def _m(node: Mapping[str, Any], key: str) -> float:
        v = (node.get(key) or {}).get("mean")
        return float(v) if v is not None else 0.0

    full_arms = summary["full_dev100"]["arms"]
    full_paired = summary["full_dev100"]["paired"]
    hard_arms = summary["dev_hard46"]["arms"]
    gate = summary["v3_preregistered_gate"]
    attr = summary["v3_attribution_verdict"]

    print("status: T052_V3_DONE")
    print("rc: 0")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    for aid in V3_ARMS_ORDER:
        a = full_arms[aid]
        print(
            f"dev100_{aid}: self_gw={_m(a,'self_all_gw'):.6f} auth_g={_m(a,'author_all_g'):.6f} "
            f"auth_norm_g={_m(a,'author_all_norm_g'):.6f} teach_rej={_m(a,'teaching_reject_rate'):.6f} "
            f"blank={float(a.get('blanked_turn_rate',0.0)):.6f} phase={float(a.get('phase_parse_rate',0.0)):.6f} "
            f"t2p_p50={a.get('thinking_tokens_turn2plus_p50')} t2p_p90={a.get('thinking_tokens_turn2plus_p90')} "
            f"t1_ok_rej={a.get('t1_boxed_correct_and_teach_reject_count')}/{a.get('t1_boxed_correct_count')} "
            f"tb_stop={a.get('token_budget_stop_count')} clamped={a.get('clamped_turn_cap_turns_total')}"
        )
    for aid in V3_ARMS_ORDER:
        h = hard_arms[aid]
        print(
            f"hard46_{aid}: self_gw={_m(h,'self_all_gw'):.6f} auth_g={_m(h,'author_all_g'):.6f} "
            f"teach_rej={_m(h,'teaching_reject_rate'):.6f}"
        )
    for pkey in ("v3_keep_vs_repro_a_keep", "v3_keep_vs_v2_keep", "v3_keep_vs_v2_strip", "v2_keep_vs_v2_strip"):
        pb = full_paired[pkey]
        print(
            f"pair_{pkey}: self_diff={pb['self_all_gw']['diff']:.6f} "
            f"[{pb['self_all_gw']['ci_lo']:.6f},{pb['self_all_gw']['ci_hi']:.6f}] "
            f"auth_diff={pb['author_all_g']['diff']:.6f} "
            f"[{pb['author_all_g']['ci_lo']:.6f},{pb['author_all_g']['ci_hi']:.6f}]"
        )
    print(f"v3_preregistered_gate_all_passed: {gate['all_passed']}")
    print(f"v3_attribution_verdict: {attr['verdict']}")
    print(
        f"token_budget_asymmetry_caveat: {summary['token_budget_asymmetry']['requires_asymmetry_caveat']} "
        f"exceeds_5pp={summary['token_budget_asymmetry']['exceeds_5pp_arms']}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-052 Stage 3 v3 Dev-100 4-Arm Fair Evaluator")
    ap.add_argument("--base", type=str, default="/data/users/zhujie/bzhang/a_group_pro5000")
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--pretest-ckpt", type=str, required=True)
    ap.add_argument("--v3-model", type=str, required=True)
    ap.add_argument("--repro-a-model", type=str, required=True)
    ap.add_argument("--v2-model", type=str, required=True)
    ap.add_argument("--v3-api-base", type=str, required=True)
    ap.add_argument("--repro-a-api-base", type=str, required=True)
    ap.add_argument("--v2-api-base", type=str, required=True)
    ap.add_argument("--chat-template-file", type=str, default="")
    ap.add_argument("--out-subdir", type=str, default="stage3_v3_keep")
    ap.add_argument("--qwen4-api-base", type=str, required=True)
    ap.add_argument("--qwen4-model-name", type=str, default="qwen4-35b-a3b")
    ap.add_argument("--student-api-bases", type=str, required=True)
    ap.add_argument("--student-model-name", type=str, default="student-8b")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--dialogues-per-problem", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    args = ap.parse_args(argv)
    return asyncio.run(run_dev100_v3_4arm_eval_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
