"""Formal CLI entrypoint for J-002 (orig. T-093) v2 Steps 2 & 3."""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .clients import (
    OpenAIChatBackend,
    make_hf_token_counter,
    simple_whitespace_token_counter,
)
from .constants import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_SEED,
    EXAMPLE_ATTEMPTS_PER_PROBLEM,
    HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    JUDGE_MODEL_NAME,
    SPEC_VERSION,
    STUDENT_MAX_TOKENS,
    STUDENT_MODEL_NAME,
    TEACHER_MODEL_NAME,
    TEACHER_NOTE_HEADER,
    TEACHER_SLOTS_TRAIN,
)
from .grading import HybridMathGrader, verify_grader_packages
from .isolation import assert_paths_safe
from .manifest import assert_train_dev_disjoint, load_manifest
from .pipeline import format_summary_block, run_step2_3_pipeline


class _SyntheticTeacherBackend:
    def __init__(self, *, make_first_slot_invalid: bool = True) -> None:
        self._make_first_slot_invalid = make_first_slot_invalid

    async def chat_n(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        n: int = 1,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        enable_thinking: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        if enable_thinking:
            return [
                {
                    "content": "<think>checking algebra steps</think>\nStep 1: isolate variable. Step 2: compute result. \\boxed{42}",
                    "reasoning_content": "",
                    "finish_reason": "stop",
                }
                for _ in range(int(n))
            ]
        out: list[dict[str, Any]] = []
        for i in range(int(n)):
            if self._make_first_slot_invalid and i == 0:
                out.append({"content": "missing tags invalid", "reasoning_content": "", "finish_reason": "stop"})
            else:
                out.append(
                    {
                        "content": (
                            f"<diagnosis>PRIVATE_DIAG_SLOT_{i}: Student skipped sign check in step 1.</diagnosis>\n"
                            f"<explanation>Focus on the sign when moving terms across equals. "
                            f"Check the sign rule and verify by plugging back in. SLOT_TAG_{i}</explanation>"
                        ),
                        "reasoning_content": "",
                        "finish_reason": "stop",
                    }
                )
        return out


class _SyntheticStudentBackend:
    async def chat_n(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        n: int = 1,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        enable_thinking: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        user_txt = str(messages[-1].get("content") or "")
        is_hw = "New Homework Problem:" in user_txt
        out: list[dict[str, Any]] = []
        if not is_hw:
            for i in range(int(n)):
                if i < 4:
                    out.append({"content": "Work... \\boxed{42}", "finish_reason": "stop"})
                else:
                    wrong_val = 10 + (i % 4)
                    out.append({"content": f"Wrong step... \\boxed{{{wrong_val}}}", "finish_reason": "stop"})
            return out

        has_note = TEACHER_NOTE_HEADER in user_txt
        m = re.search(r"SLOT_TAG_(\d+)", user_txt)
        slot_id = int(m.group(1)) if m else -1
        for i in range(int(n)):
            if has_note and slot_id in (1, 2):
                ans = "99" if i < 6 else "1"
            elif has_note:
                ans = "99" if i < 4 else "1"
            else:
                ans = "99" if i < 3 else "1"
            out.append({"content": f"HW attempt {i} \\boxed{{{ans}}}", "finish_reason": "stop"})
        return out


def _synthetic_rule_verify(pred: str, gold: str) -> bool:
    return pred.strip() == gold.strip()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="J-002 (T-093) v2 Steps 2-3 CLI")
    ap.add_argument("--manifest", type=Path, required=True, help="J-001 train_manifest.jsonl")
    ap.add_argument("--dev-manifest", type=Path, default=None, help="Optional J-001 dev_manifest.jsonl for train/dev disjoint check")
    ap.add_argument("--run-dir", type=Path, required=True, help="Fresh empty output directory")
    ap.add_argument("--mode", choices=("preflight", "smoke", "full"), default="preflight")
    ap.add_argument("--limit", type=int, default=0, help="Optional problem limit for smoke")
    ap.add_argument("--smoke-timing-json", type=Path, default=None, help="Timing JSON from smoke for full budget")
    ap.add_argument("--teacher-url", type=str, default=None)
    ap.add_argument("--student-url", type=str, default=None)
    ap.add_argument("--judge-url", type=str, default=None)
    ap.add_argument("--tokenizer-path", type=Path, default=None)
    ap.add_argument("--teacher-model", type=str, default=TEACHER_MODEL_NAME)
    ap.add_argument("--student-model", type=str, default=STUDENT_MODEL_NAME)
    ap.add_argument("--judge-model", type=str, default=JUDGE_MODEL_NAME)
    ap.add_argument("--example-attempts", type=int, default=EXAMPLE_ATTEMPTS_PER_PROBLEM)
    ap.add_argument("--teacher-slots", type=int, default=TEACHER_SLOTS_TRAIN)
    ap.add_argument("--hw-attempts", type=int, default=HOMEWORK_ATTEMPTS_PER_CANDIDATE)
    ap.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-budget-s", type=float, default=None)
    ap.add_argument("--synthetic-backend", action="store_true", help="CPU-only synthetic transport for cu04 self-test")
    ap.add_argument("--skip-pkg-check", action="store_true", help="Only for cu04 synthetic testing")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    assert_paths_safe([args.manifest, args.run_dir])

    if not args.skip_pkg_check:
        pkg = verify_grader_packages()
        if not pkg["ok"]:
            print(
                f"status: PREFLIGHT_FAILED_PACKAGES\nrc: 1\ncalls: 0\nfailures: 0\nmismatches: {','.join(pkg['mismatches'])}"
            )
            return 1

    rows = load_manifest(args.manifest, expected_split="train")
    if args.dev_manifest is not None:
        assert_paths_safe([args.dev_manifest])
        assert_train_dev_disjoint(rows, load_manifest(args.dev_manifest, expected_split="dev"))
    if args.limit > 0:
        rows = rows[: int(args.limit)]

    if args.mode == "preflight":
        reused = sum(1 for r in rows if r["ref_solution_verified"])
        print(
            "\n".join(
                [
                    "status: PREFLIGHT_OK",
                    "rc: 0",
                    "calls: 0",
                    "failures: 0",
                    f"spec_version: {SPEC_VERSION}",
                    f"manifest_problems: {len(rows)}",
                    f"ref_solutions_reused: {reused}",
                    f"ref_solutions_need_gen: {len(rows) - reused}",
                ]
            )
        )
        return 0

    smoke_timing = None
    if args.smoke_timing_json is not None:
        smoke_timing = json.loads(args.smoke_timing_json.read_text(encoding="utf-8"))

    if args.synthetic_backend:
        t_backend = _SyntheticTeacherBackend(make_first_slot_invalid=True)
        s_backend = _SyntheticStudentBackend()
        grader = HybridMathGrader(rule_verify_fn=_synthetic_rule_verify)
        tok_counter = simple_whitespace_token_counter
    else:
        if not (args.teacher_url and args.student_url and args.judge_url and args.tokenizer_path):
            raise ValueError("Live mode requires --teacher-url, --student-url, --judge-url, and --tokenizer-path")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(args.tokenizer_path), trust_remote_code=False)
        tok_counter = make_hf_token_counter(tok)
        t_backend = OpenAIChatBackend(base_url=args.teacher_url, model=args.teacher_model)
        s_backend = OpenAIChatBackend(base_url=args.student_url, model=args.student_model)
        j_backend = OpenAIChatBackend(base_url=args.judge_url, model=args.judge_model)

        async def _llm_judge(msgs: list[dict[str, str]]) -> str:
            res = await j_backend.chat_n(
                messages=msgs,
                n=1,
                temperature=0.0,
                top_p=1.0,
                max_tokens=256,
                enable_thinking=False,
            )
            return str(res[0]["content"])

        grader = HybridMathGrader(llm_judge_fn=_llm_judge)

    closables = [b for b in (t_backend, s_backend, locals().get("j_backend")) if hasattr(b, "close")]

    async def _run_and_close() -> dict[str, Any]:
        try:
            return await run_step2_3_pipeline(
                manifest_rows=rows,
                run_dir=args.run_dir,
                teacher_backend=t_backend,
                student_backend=s_backend,
                grader=grader,
                count_tokens_fn=tok_counter,
                mode=args.mode,
                smoke_timing=smoke_timing,
                example_attempts=args.example_attempts,
                teacher_slots=args.teacher_slots,
                hw_attempts=args.hw_attempts,
                student_max_tokens=STUDENT_MAX_TOKENS,
                bootstrap_samples=args.bootstrap_samples,
                seed=args.seed,
                max_budget_s=args.max_budget_s,
            )
        finally:
            for b in closables:
                try:
                    await b.close()
                except Exception:
                    pass

    result = asyncio.run(_run_and_close())
    print(format_summary_block(result["summary"]))
    return int(result["summary"]["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
