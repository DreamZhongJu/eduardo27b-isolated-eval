"""T-081 Stage 1: A7 on-policy dialogue generation, batched posttest (with per-attempt logging),
Qwen4 gate judging, hard filtering, and R2-sel / R2-rand dataset freezing.

Stage 0 note: This module is implemented and unit-tested on CPU in Stage 0; GPU execution is
strictly gated behind Stage 0 dual review + user GPU handoff.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import split_teacher_thinking_and_visible
from training.cs_bsp_t052.batch_n_clients import (
    Qwen4BatchedGateJudge,
    build_posttest_messages_omit_teacher,
    call_student_batched_n,
    load_author_student_prompt_template,
    to_visible_judge_messages,
)
from training.cs_bsp_t053.author_render import visible_only
from training.cs_bsp_t053.author_rollout import rollout_author_rerender_loop
from training.t081_rft_r2.config import (
    T081_A7_INFERENCE_PROTOCOL,
    render_a7_system_prompt,
    verify_a7_inference_parity,
)
from training.t081_rft_r2.filter_and_select import select_r2_datasets


async def evaluate_variants_with_per_attempt_log(
    *,
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    dialogue_messages: Sequence[Mapping[str, Any]],
    variants: Sequence[Mapping[str, Any]],
    original_problem: str,
    total_k: int = 16,
    chunk_n: int = 8,
    rr_offset: int = 0,
) -> dict[str, Any]:
    """Run two independent n=8 student posttest requests per variant and persist BOTH
    per-attempt binary outcomes (length 16) and explicit chunk_a / chunk_b halves (Rule #20).
    """
    from training.routeA_reward.stage2_dev_sim import STUDENT_FINAL_MAX_TOKENS, STUDENT_FINAL_TEMP

    if total_k != 16 or chunk_n != 8:
        raise ValueError(f"T-081 requires total_k=16, chunk_n=8; got {total_k}/{chunk_n}")

    per_variant_outcomes: dict[str, list[int]] = {}
    posttest_chunks: dict[str, dict[str, Any]] = {}
    deltas: list[float] = []
    post_rates: list[float] = []
    total_attempts = 0
    total_failed = 0
    grader_calls = 0
    grader_failures = 0

    for idx, v in enumerate(variants):
        vid = str(v.get("variant_id", f"v{idx}"))
        client = student_clients[(rr_offset + idx) % len(student_clients)]
        msgs = build_posttest_messages_omit_teacher(
            dialogue_messages, str(v["problem"]), original_problem=original_problem
        )
        # Two independent n=8 requests
        res_a, res_b = await asyncio.gather(
            call_student_batched_n(
                client,
                model=student_model,
                messages=msgs,
                total_k=chunk_n,
                chunk_n=chunk_n,
                temperature=STUDENT_FINAL_TEMP,
                max_tokens=STUDENT_FINAL_MAX_TOKENS,
            ),
            call_student_batched_n(
                client,
                model=student_model,
                messages=msgs,
                total_k=chunk_n,
                chunk_n=chunk_n,
                temperature=STUDENT_FINAL_TEMP,
                max_tokens=STUDENT_FINAL_MAX_TOKENS,
            ),
        )
        total_attempts += int(res_a["total_attempts"]) + int(res_b["total_attempts"])
        total_failed += int(res_a["failed_attempts"]) + int(res_b["failed_attempts"])

        async def _grade_list(resps: Sequence[str]) -> list[int]:
            nonlocal grader_calls, grader_failures
            bits: list[int] = []
            for resp_text in resps:
                g = await grader.grade(str(v["problem"]), str(v["answer"]), resp_text)
                used_llm = bool(getattr(g, "llm_called", g.get("used_llm", False) if isinstance(g, Mapping) else False))
                tech_fail = bool(getattr(g, "technical_failure", g.get("tech_failed", False) if isinstance(g, Mapping) else False))
                is_ok = bool(getattr(g, "correct", g.get("correct", False) if isinstance(g, Mapping) else False))
                if used_llm:
                    grader_calls += 1
                if tech_fail:
                    grader_failures += 1
                bits.append(1 if is_ok else 0)
            return bits

        bits_a = await _grade_list(res_a["responses"])
        bits_b = await _grade_list(res_b["responses"])
        all_bits = bits_a + bits_b
        per_variant_outcomes[vid] = all_bits
        p_pre = v.get("p_pre")
        if p_pre is None and v.get("n_correct_hybrid") is not None:
            p_pre = float(v["n_correct_hybrid"]) / float(v.get("n_scored", 16))
        post_rate = (sum(all_bits) / len(all_bits)) if all_bits else 0.0
        post_rates.append(post_rate)
        delta = (post_rate - float(p_pre)) if p_pre is not None else None
        if delta is not None:
            deltas.append(delta)
        posttest_chunks[vid] = {
            "chunk_a": bits_a,
            "chunk_b": bits_b,
            "p_pre": float(p_pre) if p_pre is not None else None,
            "post_rate": post_rate,
            "delta_transfer": delta,
        }

    return {
        "per_variant_outcomes": per_variant_outcomes,
        "posttest_chunks": posttest_chunks,
        "mean_post_rate": (sum(post_rates) / len(post_rates)) if post_rates else 0.0,
        "mean_delta_transfer": (sum(deltas) / len(deltas)) if deltas else None,
        "student_attempts": total_attempts,
        "student_failed": total_failed,
        "grader_calls": grader_calls,
        "grader_failures": grader_failures,
    }


def write_jsonl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Write JSONL with mode 0600 and return file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_stage1_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="T-081 Stage 1: A7 on-policy rollout + posttest + gate + R2-sel/R2-rand freeze"
    )
    ap.add_argument("--mode", choices=("smoke", "full", "filter-only"), required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--train-problems-jsonl", required=True)
    ap.add_argument("--k-per-problem", type=int, default=4, choices=(2, 4))
    ap.add_argument("--smoke-dialogues", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tutor-api-base", default="")
    ap.add_argument("--tutor-model-name", default="tutor-a7-cs-bsp-27b-sft")
    ap.add_argument("--qwen4-api-base", default="")
    ap.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    ap.add_argument("--student-api-bases", default="")
    ap.add_argument("--student-model-name", default="student-8b")
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--concurrency", type=int, default=32)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_stage1_parser()
    args = ap.parse_args(argv)

    parity = verify_a7_inference_parity()
    if not parity["ok"]:
        print("ERROR: A7 inference parity check failed:", parity["errors"])
        return 2

    run_dir = Path(args.run_dir)
    if args.mode == "filter-only":
        src = run_dir / "transcripts" / "a7_r2_rollouts.jsonl"
        rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
        sel = select_r2_datasets(rows, seed=int(args.seed))
        sel_sha = write_jsonl_0600(run_dir / "frozen" / "r2_sel_dialogues.jsonl", sel["r2_sel"])
        rand_sha = write_jsonl_0600(run_dir / "frozen" / "r2_rand_dialogues.jsonl", sel["r2_rand"])
        summary = {
            **sel["summary"],
            "r2_sel_dialogues_sha256": sel_sha,
            "r2_rand_dialogues_sha256": rand_sha,
        }
        (run_dir / "frozen" / "stage1_filter_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        print("status: STAGE1_FILTER_DONE")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"n_selected_problems: {summary['n_selected_problems']}")
        print(f"r2_sel_dialogues_sha256: {sel_sha}")
        print(f"r2_rand_dialogues_sha256: {rand_sha}")
        return 0

    raise NotImplementedError(
        "GPU rollout execution is gated until Stage 0 dual review & user GPU handoff."
    )


if __name__ == "__main__":
    raise SystemExit(main())
