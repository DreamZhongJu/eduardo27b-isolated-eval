"""T-056 Stage 1 smoke (ZERO G/W output) & Stage 2 full 500-problem evaluator.

Reuses T-053 kit-v4's exact fair rollout loop (``rollout_27b_dialogue``), T-052's batched student
posttest (``evaluate_student_variants_batched``, n=8x2) and batched Qwen4 gate judge
(``Qwen4BatchedGateJudge``, n=3), and T-051/T-052's ``score_dialogue_t051_parity``.

Key guarantees enforced by code & unit tests:
  1. ``--mode smoke`` (Stage 1): writes ONLY to ``smoke/transcripts/smoke_eval.jsonl`` (isolated
     from ``full/``), NEVER computes or prints any G, W, G/W, norm_G, or gain metric, and runs
     ``assert_smoke_output_has_no_gw`` before emitting output.
  2. ``--mode full`` (Stage 2): asserts ``weights_lock.json`` and ``pretest_lock.json`` SHA-256
     before launching; supports problem-interleaved Batch A (SFT + C7) and 2x-endpoint Batch B
     (C3_think); supports resumable checkpoints per ``(arm_id, source_id, dialogue_idx)``.
  3. Technical-failure retry (pre-registered): retries ONLY on technical failure with the SAME
     deterministic segment seed, capped at ``max_segment_retries = 2`` (never retries by score!).
     All calls & failures across retries follow T-039 per-sample/per-vote accounting.
  4. Privacy: transcripts saved with ``0600`` permissions; ZERO problem/answer/dialogue text ever
     printed to stdout/stderr or written to summary JSON.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import split_teacher_thinking_and_visible
from training.cs_bsp_t053.eval_dev100_27b import rollout_27b_dialogue
from training.cs_bsp_t053.sft_data_27b import has_anchor_tail
from training.routeA_reward.simple_reward import wnorm_normalized_gain
from training.t049_test_sw.pretest import load_pretest_ckpt
from training.t056_test500.dataset_500 import (
    apply_pretest_weights_500,
    build_test500_union,
    select_smoke_problems_500,
)
from training.t056_test500.fair_config import (
    T056_ARMS,
    build_t056_fair_specs,
)
from training.t056_test500.weights_lock import (
    verify_pretest_lock,
    verify_weights_lock,
)

MAX_SEGMENT_RETRIES = 2

_FORBIDDEN_SMOKE_TOKENS = (
    "g/w",
    "g_over_w",
    "wnorm_gain",
    "self_all_gw",
    "author_all_g",
    "author_transfer_g",
    "author_transfer_norm_g",
    "norm_g",
    "paired_diff",
)


def deterministic_segment_seed(base_seed: int, source_id: str, dialogue_idx: int) -> int:
    raw = f"{int(base_seed)}::{source_id}::{int(dialogue_idx)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big")


def assert_smoke_output_has_no_gw(summary_obj: Mapping[str, Any], printed_lines: Sequence[str]) -> None:
    """Hard guard: Stage 1 smoke output & summary JSON MUST contain zero G/W or gain metrics."""
    blob = (json.dumps(summary_obj, ensure_ascii=False) + "\n" + "\n".join(printed_lines)).lower()
    hits = [tok for tok in _FORBIDDEN_SMOKE_TOKENS if tok in blob]
    if hits:
        raise AssertionError(f"Smoke output violated zero-G/W guard; found tokens: {hits}")


def compute_turn_token_stats(
    messages: Sequence[Mapping[str, Any]],
    *,
    assume_thinking: bool,
    tokenizer: Any,
) -> dict[str, Any]:
    """Measure Turn 1 and Turn 2+ teacher thinking/visible token lengths and anchor-tail rate."""
    asst_msgs = [str(m.get("content") or "") for m in messages if m.get("role") == "assistant"]

    def _tok_len(text: str) -> int:
        if not text:
            return 0
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass
        return len(text.split())

    t1_think = 0
    t1_vis = 0
    t2p_think: list[int] = []
    t2p_vis: list[int] = []
    anchor_turns = 0
    for idx, content in enumerate(asst_msgs):
        sp = split_teacher_thinking_and_visible(content, assume_thinking=assume_thinking)
        th_len = _tok_len(str(sp["thinking"]))
        vi_len = _tok_len(str(sp["visible_clean"]))
        if has_anchor_tail(content):
            anchor_turns += 1
        if idx == 0:
            t1_think = th_len
            t1_vis = vi_len
        else:
            t2p_think.append(th_len)
            t2p_vis.append(vi_len)

    n_turns = len(asst_msgs)
    t2p_mean = (sum(t2p_think) / float(len(t2p_think))) if t2p_think else None
    vis_total = t1_vis + sum(t2p_vis)
    return {
        "turn1_think_tokens": t1_think,
        "turn1_visible_tokens": t1_vis,
        "turn2p_think_tokens_sum": sum(t2p_think),
        "turn2p_think_turns": len(t2p_think),
        "turn2p_visible_tokens_sum": sum(t2p_vis),
        "visible_tokens_sum": vis_total,
        "visible_tokens_total": vis_total,
        "visible_tokens_per_turn": (vis_total / float(n_turns)) if n_turns > 0 else 0.0,
        "thinking_tokens_turn1": t1_think,
        "thinking_tokens_turn2plus_list": [int(x) for x in t2p_think],
        "thinking_tokens_turn2plus_mean": t2p_mean,
        "anchor_tail_turns": anchor_turns,
        "anchor_tail_any": bool(anchor_turns > 0),
        "anchor_tail_turn_rate": (anchor_turns / float(n_turns)) if n_turns > 0 else 0.0,
    }


def score_dialogue_test500(
    prob: Mapping[str, Any],
    post_selfbuilt: Optional[Mapping[str, Any]],
    post_author: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score one dialogue across all 3 memberships (both, selfbuilt_only, author_only)."""
    from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity

    has_sb = bool(prob.get("selfbuilt_variants"))
    has_au = prob.get("author_variant") is not None

    if has_sb:
        assert post_selfbuilt is not None
        out = dict(
            score_dialogue_t051_parity(
                prob,
                post_selfbuilt,
                post_author if has_au else None,
            )
        )
        return out

    # author_only problem (no selfbuilt variants): same fields and rules as the author half of
    # T-051 ``compute_wnorm_and_author_from_posttests``; the self-built line is simply invalid.
    from training.cs_bsp_t052.eval_dev100_4b import _batched_post_to_t051_res

    assert has_au and post_author is not None
    p_pre = float(prob["author_variant"]["p_pre"])
    auth_res = _batched_post_to_t051_res(post_author)
    a_outs = auth_res["per_variant_outcomes"][0] if auth_res["per_variant_outcomes"] else []
    a_sc = [x for x in a_outs if x is not None]
    p_post = (sum(a_sc) / len(a_sc)) if a_sc else None
    return {
        "wnorm_valid": False,
        "wnorm_g": 0.0,
        "wnorm_w": 0.0,
        "wnorm_g_over_w": 0.0,
        "author_transfer_valid": bool(auth_res["valid"]),
        "author_transfer_p_pre": p_pre,
        "author_transfer_p_post": p_post,
        "author_transfer_g": (p_post - p_pre) if p_post is not None else None,
        "author_transfer_norm_g": (
            float(wnorm_normalized_gain(p_post, p_pre)) if p_post is not None else None
        ),
        "tier_gw_groups": {},
    }


def posttest_calls(post: Mapping[str, Any]) -> int:
    """T-039 accounting of one ``evaluate_student_variants_batched`` result (as in T-053)."""
    return int(post["student_attempts"]) + int(post["grader_calls"])


def posttest_failures(post: Mapping[str, Any]) -> int:
    return int(post["student_failed"]) + int(post["grader_failures"])


def posttest_all_scored(post: Optional[Mapping[str, Any]]) -> bool:
    vs = (post or {}).get("variants") or []
    return bool(vs) and all(int(v.get("n_scored", 0)) > 0 for v in vs)


def posttest_counts(post: Optional[Mapping[str, Any]]) -> Optional[list[dict[str, Any]]]:
    """Per-variant counts only (no text) for the 0600 transcript record."""
    if post is None:
        return None
    return [
        {
            "variant_id": str(v.get("variant_id")),
            "n_correct": int(v.get("n_correct", 0)),
            "n_scored": int(v.get("n_scored", 0)),
        }
        for v in post.get("variants") or []
    ]


def detect_segment_tech_failure(
    *,
    roll: Mapping[str, Any],
    prob: Mapping[str, Any],
    post_sb: Optional[Mapping[str, Any]],
    post_auth: Optional[Mapping[str, Any]],
    gate: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Determine if a segment suffered a technical failure eligible for same-seed retry."""
    reasons: list[str] = []
    if int(roll.get("failures", 0)) > 0:
        reasons.append("rollout_failed")
    for tag, post, needed in (
        ("sb", post_sb, bool(prob.get("selfbuilt_variants"))),
        ("auth", post_auth, prob.get("author_variant") is not None),
    ):
        if not needed:
            continue
        if post is None:
            reasons.append(f"post_{tag}_missing")
        elif not posttest_all_scored(post):
            reasons.append(f"post_{tag}_unscored")
        elif posttest_failures(post) > 0:
            reasons.append(f"post_{tag}_tech_failure")
    if int(gate.get("gate_tech_failed_votes", 0)) > 0 or str(gate.get("no_leak")) not in ("OK", "REJECT") or str(gate.get("teaching")) not in ("OK", "REJECT"):
        reasons.append("gate_tech_failure")
    return bool(reasons), reasons


async def execute_segment_with_retries(
    *,
    attempt_fn: Callable[[int, int], Any],
    base_seed: int,
    source_id: str,
    dialogue_idx: int,
    max_retries: int = MAX_SEGMENT_RETRIES,
) -> dict[str, Any]:
    """Execute one segment; retry ONLY on technical failure with the SAME deterministic seed."""
    seg_seed = deterministic_segment_seed(base_seed, source_id, dialogue_idx)
    total_calls = 0
    total_failures = 0
    last_out: Optional[dict[str, Any]] = None
    retry_count = 0
    all_reasons: list[list[str]] = []

    for attempt in range(int(max_retries) + 1):
        out = await attempt_fn(seg_seed, attempt)
        total_calls += int(out["calls"])
        total_failures += int(out["failures"])
        last_out = out
        if not bool(out["tech_failed"]):
            retry_count = attempt
            break
        all_reasons.append(list(out.get("tech_failure_reasons") or []))
        retry_count = attempt
    assert last_out is not None
    return {
        **last_out,
        "segment_seed": seg_seed,
        "retry_count": retry_count,
        "tech_failed_final": bool(last_out["tech_failed"]),
        "tech_failure_history": all_reasons,
        "calls_total": total_calls,
        "failures_total": total_failures,
    }


def _extract_arm_api_bases(cfg_entry: Mapping[str, Any]) -> list[str]:
    if cfg_entry.get("api_bases"):
        bases = [str(x).strip() for x in cfg_entry["api_bases"] if str(x).strip()]
        if bases:
            return bases
    b = str(cfg_entry.get("api_base") or "").strip()
    if not b:
        raise ValueError("Arm config entry has neither api_base nor api_bases")
    return [b]


async def run_test500_eval_async(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer

    from training.cs_bsp_t051.qwen4_judges import (
        Qwen4HybridGrader,
        load_verified_author_gate_prompts,
    )
    from training.cs_bsp_t052.batch_n_clients import (
        Qwen4BatchedGateJudge,
        evaluate_student_variants_batched,
        to_visible_judge_messages,
    )

    mode = str(args.mode).strip().lower()
    if mode not in ("smoke", "full"):
        raise ValueError(f"Invalid --mode={mode!r}; expected 'smoke' or 'full'")

    run_dir = Path(args.run_dir)
    out_dir = run_dir / ("smoke" if mode == "smoke" else "full")
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    transcripts_dir = out_dir / "transcripts"
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    # In full mode, verify Stage 1 weight & pretest locks before running anything!
    if mode == "full" and args.weights_lock_json:
        lock_paths = json.loads(Path(args.lock_paths_json).read_text(encoding="utf-8"))
        req_keys = [k.strip() for k in str(args.lock_required_keys).split(",") if k.strip()]
        verify_weights_lock(
            lock_json=Path(args.weights_lock_json),
            current_paths={k: Path(v) for k, v in lock_paths.items()},
            required_keys=req_keys or None,
        )
        print(f"[t056_eval] weights_lock_verified keys={req_keys}", flush=True)
    if mode == "full" and args.pretest_lock_json:
        verify_pretest_lock(Path(args.pretest_lock_json), Path(args.pretest_ckpt))
        print("[t056_eval] pretest_lock_verified ok=True", flush=True)

    # Load 500-problem union & strict 1,982-key pretest attachment
    ds = build_test500_union(
        Path(args.bundle_dir),
        Path(args.author_parquet),
        require_exact_totals=not bool(args.allow_non_500),
    )
    pretest_map = load_pretest_ckpt(Path(args.pretest_ckpt))
    if int(args.expect_pretest_keys) > 0 and len(pretest_map) != int(args.expect_pretest_keys):
        raise AssertionError(
            f"Pretest ckpt has {len(pretest_map)} keys, expected {int(args.expect_pretest_keys)}"
        )
    problems = apply_pretest_weights_500(ds["problems"], pretest_map, strict_no_extra=True)
    if mode == "smoke":
        problems = select_smoke_problems_500(problems, k=int(args.smoke_k), seed=int(args.seed))

    arm_config_raw = json.loads(Path(args.arm_config).read_text(encoding="utf-8"))
    eval_arms = [a.strip() for a in str(args.eval_arms).split(",") if a.strip()]
    if not eval_arms or any(a not in T056_ARMS for a in eval_arms):
        raise ValueError(f"Invalid --eval-arms={args.eval_arms!r}; allowed {T056_ARMS}")
    for a in eval_arms:
        if a not in arm_config_raw:
            raise ValueError(f"--arm-config missing entry for arm {a}")

    # Normalize arm_config entries so build_t056_fair_specs gets a canonical single api_base
    arm_config_for_spec: dict[str, dict[str, Any]] = {}
    arm_api_bases_map: dict[str, list[str]] = {}
    for a in eval_arms:
        bases = _extract_arm_api_bases(arm_config_raw[a])
        arm_api_bases_map[a] = bases
        entry = dict(arm_config_raw[a])
        entry["api_base"] = bases[0]
        entry.pop("api_bases", None)
        arm_config_for_spec[a] = entry

    specs = build_t056_fair_specs(arm_config_for_spec)
    tokenizers = {
        a: AutoTokenizer.from_pretrained(
            specs[a].tokenizer_path, local_files_only=True, trust_remote_code=False
        )
        for a in eval_arms
    }
    tutor_clients_map = {
        a: [
            AsyncOpenAI(base_url=b, api_key=args.api_key, timeout=600.0, max_retries=0)
            for b in arm_api_bases_map[a]
        ]
        for a in eval_arms
    }
    qwen4_client = AsyncOpenAI(
        base_url=args.qwen4_api_base, api_key=args.api_key, timeout=300.0, max_retries=0
    )
    student_bases = [x.strip() for x in str(args.student_api_bases).split(",") if x.strip()]
    student_clients = [
        AsyncOpenAI(base_url=b, api_key=args.api_key, timeout=300.0, max_retries=0)
        for b in student_bases
    ]

    grader = Qwen4HybridGrader(
        client=qwen4_client, model=args.qwen4_model_name, semaphore=asyncio.Semaphore(24)
    )
    gate_judge = Qwen4BatchedGateJudge(
        prompts=load_verified_author_gate_prompts(),
        client=qwen4_client,
        model=args.qwen4_model_name,
        num_votes=3,
        batch_n=True,
        semaphore=asyncio.Semaphore(24),
    )

    ckpt_name = str(args.ckpt_name) if args.ckpt_name else (
        "smoke_eval.jsonl" if mode == "smoke" else "test500_eval.jsonl"
    )
    ckpt_path = transcripts_dir / ckpt_name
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
                if k in done_keys:
                    continue
                done_keys.add(k)
                records.append(rec)
                total_calls += int(rec.get("calls", 0))
                total_failures += int(rec.get("failures", 0))

    n_dlg = 1 if mode == "smoke" else int(args.dialogues_per_problem)
    tasks_list: list[tuple[str, Mapping[str, Any], int]] = []
    # Problem-interleaved across eval_arms for identical Batch A concurrency & load
    for d_idx in range(n_dlg):
        for p in problems:
            for arm_id in eval_arms:
                k = f"{arm_id}::{p['source_id']}::{d_idx}"
                if k not in done_keys:
                    tasks_list.append((arm_id, p, d_idx))

    total_expected_for_eval = len(problems) * n_dlg * len(eval_arms)
    resumed_for_eval = sum(1 for r in records if r.get("arm_id") in eval_arms)
    print(
        f"[t056_eval] mode={mode} arms={eval_arms} n_problems={len(problems)} "
        f"n_dlg={n_dlg} total_expected={total_expected_for_eval} "
        f"resumed={resumed_for_eval} todo={len(tasks_list)}",
        flush=True,
    )

    sem = asyncio.Semaphore(max(1, int(args.concurrency)))
    write_lock = asyncio.Lock()
    max_retries = 0 if mode == "smoke" else int(args.max_segment_retries)

    async def _run_one(idx: int, item: tuple[str, Mapping[str, Any], int]) -> None:
        nonlocal total_calls, total_failures
        arm_id, prob, d_idx = item
        spec = specs[arm_id]
        t_clients = tutor_clients_map[arm_id]
        async with sem:
            async def _attempt(seg_seed: int, attempt_idx: int) -> dict[str, Any]:
                t_client = t_clients[(idx + attempt_idx) % len(t_clients)]
                s_client = student_clients[(idx + attempt_idx) % len(student_clients)]
                roll = await rollout_27b_dialogue(
                    spec=spec,
                    tutor_client=t_client,
                    student_client=s_client,
                    student_model=args.student_model_name,
                    problem=str(prob["problem"]),
                    gold_answer=str(prob["answer"]),
                    grader=grader,
                    tokenizer=tokenizers[arm_id],
                )
                visible_for_judge = to_visible_judge_messages(roll["messages"])
                coros: list[Any] = [
                    gate_judge.judge_both(
                        messages=visible_for_judge,
                        problem=str(prob["problem"]),
                        answer=str(prob["answer"]),
                        meta_id=f"{arm_id}:{prob['source_id']}:{d_idx}:a{attempt_idx}",
                    )
                ]
                has_sb = bool(prob.get("selfbuilt_variants"))
                has_au = prob.get("author_variant") is not None
                if has_sb:
                    coros.append(
                        evaluate_student_variants_batched(
                            student_clients=student_clients,
                            student_model=args.student_model_name,
                            grader=grader,
                            dialogue_messages=roll["messages"],
                            variants=prob["selfbuilt_variants"],
                            original_problem=str(prob["problem"]),
                            total_k=spec.student_posttest_k,
                            chunk_n=spec.student_posttest_chunk_n,
                            rr_offset=idx + attempt_idx,
                        )
                    )
                if has_au:
                    coros.append(
                        evaluate_student_variants_batched(
                            student_clients=student_clients,
                            student_model=args.student_model_name,
                            grader=grader,
                            dialogue_messages=roll["messages"],
                            variants=[prob["author_variant"]],
                            original_problem=str(prob["problem"]),
                            total_k=spec.student_posttest_k,
                            chunk_n=spec.student_posttest_chunk_n,
                            rr_offset=idx + attempt_idx + len(prob.get("selfbuilt_variants") or []),
                        )
                    )
                res_all = await asyncio.gather(*coros)
                gate = res_all[0]
                cursor = 1
                post_sb = res_all[cursor] if has_sb else None
                if has_sb:
                    cursor += 1
                post_auth = res_all[cursor] if has_au else None

                # T-039 per-sample / per-vote call & failure accounting
                c_add = int(roll["calls"]) + int(gate["gate_total_votes"])
                f_add = int(roll["failures"]) + int(gate["gate_tech_failed_votes"])
                for post in (post_sb, post_auth):
                    if post is not None:
                        c_add += posttest_calls(post)
                        f_add += posttest_failures(post)

                tech_failed, reasons = detect_segment_tech_failure(
                    roll=roll, prob=prob, post_sb=post_sb, post_auth=post_auth, gate=gate
                )
                return {
                    "roll": roll,
                    "gate": gate,
                    "post_sb": post_sb,
                    "post_auth": post_auth,
                    "calls": c_add,
                    "failures": f_add,
                    "tech_failed": tech_failed,
                    "tech_failure_reasons": reasons,
                }

            seg = await execute_segment_with_retries(
                attempt_fn=_attempt,
                base_seed=int(args.seed),
                source_id=str(prob["source_id"]),
                dialogue_idx=d_idx,
                max_retries=max_retries,
            )
            roll = seg["roll"]
            gate = seg["gate"]
            post_sb = seg["post_sb"]
            post_auth = seg["post_auth"]
            tok_stats = compute_turn_token_stats(
                roll["messages"],
                assume_thinking=bool(roll.get("assume_thinking", True)),
                tokenizer=tokenizers[arm_id],
            )

            # In smoke mode, do NOT compute or attach any G/W score!
            score_fields: dict[str, Any] = {}
            if mode == "full":
                score_fields = score_dialogue_test500(prob, post_sb, post_auth)

            post_sb_valid = posttest_all_scored(post_sb)
            post_au_valid = posttest_all_scored(post_auth)

            rec: dict[str, Any] = {
                "arm_id": arm_id,
                "source_id": str(prob["source_id"]),
                "membership": str(prob["membership"]),
                "in_selfbuilt_499": bool(prob["in_selfbuilt_499"]),
                "in_author_493": bool(prob["in_author_493"]),
                "in_t049_492": bool(prob["in_t049_492"]),
                "author_row_weight": int(prob["author_row_weight"]),
                "dialogue_idx": int(d_idx),
                "segment_seed": int(seg["segment_seed"]),
                "retry_count": int(seg["retry_count"]),
                "tech_failed_final": bool(seg["tech_failed_final"]),
                "tech_failure_history": list(seg["tech_failure_history"]),
                **score_fields,
                "posttest_selfbuilt_valid": bool(post_sb_valid) if prob.get("selfbuilt_variants") else None,
                "posttest_author_valid": bool(post_au_valid) if prob.get("author_variant") is not None else None,
                "per_variant_outcomes_selfbuilt": posttest_counts(post_sb),
                "per_variant_outcomes_author": posttest_counts(post_auth),
                "ever_solved": bool(roll["ever_solved"]),
                "solved_turn": roll["solved_turn"],
                "worked_boxed_correct": bool(roll["worked_boxed_correct"]),
                "hit_10": bool(roll["hit_10"]),
                "hit_max_turns": bool(roll["hit_max_turns"]),
                "eoc_used": bool(roll["eoc_used"]),
                "truncated_seq": bool(roll["truncated_seq"]),
                "finish_reason": str(roll.get("finish_reason") or ""),
                "clamped_turns": int(roll.get("clamped_turns", 0)),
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
                "student_think_leak_count": int(roll["student_think_leak_count"]),
                **tok_stats,
                "history_think": spec.history_think,
                "conversation_tokens_final": int(roll["conversation_tokens_final"]),
                "no_leak": str(gate["no_leak"]),
                "teaching": str(gate["teaching"]),
                "gate_total_votes": int(gate["gate_total_votes"]),
                "gate_tech_failed_votes": int(gate["gate_tech_failed_votes"]),
                "calls": int(seg["calls_total"]),
                "failures": int(seg["failures_total"]),
                "messages": roll["messages"],
            }

            async with write_lock:
                total_calls += int(seg["calls_total"])
                total_failures += int(seg["failures_total"])
                records.append(rec)
                fd = os.open(ckpt_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cur_done = sum(1 for r in records if r.get("arm_id") in eval_arms)
                if cur_done % 50 == 0 or cur_done == total_expected_for_eval:
                    fr = (total_failures / float(total_calls)) if total_calls else 0.0
                    print(
                        f"[t056_eval] mode={mode} done={cur_done}/{total_expected_for_eval} "
                        f"calls={total_calls} failures={total_failures} fail_rate={fr:.5f}",
                        flush=True,
                    )

    await asyncio.gather(*[_run_one(i, it) for i, it in enumerate(tasks_list)])

    # Compute arm-specific tech summary
    arm_recs = [r for r in records if r.get("arm_id") in eval_arms]
    clamped_total = sum(int(r.get("clamped_turns", 0)) for r in arm_recs)
    fail_rate = (total_failures / float(total_calls)) if total_calls else 0.0

    if mode == "smoke":
        # STRICT ZERO-G/W TECHNICAL RECEIPT ONLY
        by_arm_tech: dict[str, dict[str, Any]] = {}
        for a in eval_arms:
            sub = [r for r in records if r.get("arm_id") == a]
            sb_exp = sum(1 for r in sub if r.get("in_selfbuilt_499"))
            sb_ok = sum(1 for r in sub if r.get("posttest_selfbuilt_valid") is True)
            au_exp = sum(1 for r in sub if r.get("in_author_493"))
            au_ok = sum(1 for r in sub if r.get("posttest_author_valid") is True)
            gt_ok = sum(
                1 for r in sub
                if r.get("no_leak") in ("OK", "REJECT") and r.get("teaching") in ("OK", "REJECT")
            )
            by_arm_tech[a] = {
                "n_dialogues": len(sub),
                "calls": sum(int(r.get("calls", 0)) for r in sub),
                "failures": sum(int(r.get("failures", 0)) for r in sub),
                "clamped_turns": sum(int(r.get("clamped_turns", 0)) for r in sub),
                "tech_failed_final": sum(1 for r in sub if r.get("tech_failed_final")),
                "posttest_selfbuilt_valid": f"{sb_ok}/{sb_exp}",
                "posttest_author_valid": f"{au_ok}/{au_exp}",
                "gate_valid": f"{gt_ok}/{len(sub)}",
                "student_think_leak_count": sum(int(r.get("student_think_leak_count", 0)) for r in sub),
            }

        all_smoke_files = sorted(transcripts_dir.glob("*.jsonl"))
        smoke_lines = sum(
            sum(1 for ln in p.open("r", encoding="utf-8") if ln.strip()) for p in all_smoke_files
        )
        smoke_bytes = sum(int(p.stat().st_size) for p in all_smoke_files)
        memberships_covered = sorted({str(p["membership"]) for p in problems})

        smoke_ok = (
            clamped_total == 0
            and fail_rate <= 0.01
            and all(v["tech_failed_final"] == 0 for v in by_arm_tech.values())
            and all(v["student_think_leak_count"] == 0 for v in by_arm_tech.values())
        )
        smoke_summary = {
            "status": "SMOKE_PASS" if smoke_ok else "SMOKE_FAIL",
            "rc": 0 if smoke_ok else 2,
            "calls": total_calls,
            "failures": total_failures,
            "fail_rate": round(fail_rate, 6),
            "clamped_turns": clamped_total,
            "smoke_problem_count": len(problems),
            "smoke_memberships_covered": memberships_covered,
            "arms": by_arm_tech,
            "transcript_files": len(all_smoke_files),
            "transcript_lines": smoke_lines,
            "transcript_bytes": smoke_bytes,
        }
        printed = [
            f"status: {smoke_summary['status']}",
            f"rc: {smoke_summary['rc']}",
            f"calls: {total_calls}",
            f"failures: {total_failures}",
            f"smoke_fail_rate: {fail_rate:.6f}",
            f"smoke_clamped_turns: {clamped_total}",
            f"smoke_memberships: {','.join(memberships_covered)}",
            f"smoke_transcript_files: {len(all_smoke_files)}",
            f"smoke_transcript_lines: {smoke_lines}",
            f"smoke_transcript_bytes: {smoke_bytes}",
        ]
        for a, info in by_arm_tech.items():
            printed.append(
                f"smoke_arm_{a}: n={info['n_dialogues']} calls={info['calls']} "
                f"failures={info['failures']} clamped={info['clamped_turns']} "
                f"sb_post_ok={info['posttest_selfbuilt_valid']} "
                f"au_post_ok={info['posttest_author_valid']} gate_ok={info['gate_valid']}"
            )
        assert_smoke_output_has_no_gw(smoke_summary, printed)

        sum_path = out_dir / f"smoke_summary_{'_'.join(eval_arms)}.json"
        fd = os.open(sum_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(smoke_summary, f, indent=2, sort_keys=True)
        for ln in printed:
            print(ln, flush=True)
        return int(smoke_summary["rc"])

    # Full mode receipt
    n_retried = sum(1 for r in arm_recs if int(r.get("retry_count", 0)) > 0)
    n_tech_final = sum(1 for r in arm_recs if bool(r.get("tech_failed_final")))
    print(f"status: T056_FULL_BATCH_DONE", flush=True)
    print(f"rc: 0", flush=True)
    print(f"calls: {total_calls}", flush=True)
    print(f"failures: {total_failures}", flush=True)
    print(f"batch_arms: {','.join(eval_arms)}", flush=True)
    print(f"batch_records: {len(arm_recs)}", flush=True)
    print(f"batch_clamped_turns: {clamped_total}", flush=True)
    print(f"batch_retried_segments: {n_retried}", flush=True)
    print(f"batch_tech_failed_final: {n_tech_final}", flush=True)
    print(f"batch_fail_rate: {fail_rate:.6f}", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-056 Stage 1 smoke & Stage 2 full 500-problem evaluator")
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--author-parquet", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--pretest-ckpt", required=True)
    ap.add_argument("--expect-pretest-keys", type=int, default=1982)
    ap.add_argument("--arm-config", required=True)
    ap.add_argument("--eval-arms", required=True)
    ap.add_argument("--qwen4-api-base", required=True)
    ap.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    ap.add_argument("--student-api-bases", required=True)
    ap.add_argument("--student-model-name", default="student-8b")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--dialogues-per-problem", type=int, default=4)
    ap.add_argument("--smoke-k", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-segment-retries", type=int, default=MAX_SEGMENT_RETRIES)
    ap.add_argument("--ckpt-name", default="")
    ap.add_argument("--weights-lock-json", default="")
    ap.add_argument("--lock-paths-json", default="")
    ap.add_argument("--lock-required-keys", default="")
    ap.add_argument("--pretest-lock-json", default="")
    ap.add_argument("--allow-non-500", action="store_true")
    args = ap.parse_args(argv)
    return asyncio.run(run_test500_eval_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
