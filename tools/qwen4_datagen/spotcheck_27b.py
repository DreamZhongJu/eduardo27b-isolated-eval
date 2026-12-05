"""Stage 1 Step 5: Independent Qwen3.6-27B TP=2 answer spot-check on up to 50 trial candidates.

Privacy guarantee: NEVER prints or logs problem statements, answers, or solutions.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from stream_train import pipeline as p
from stream_train.store import encode

SOLVE_PROMPT = "Solve the following math problem step by step. Put your final answer in \\boxed{{}}.\n\nProblem: {problem}"


def strip_think_tags(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def rule_grade_answer(pred_text: str, ref_answer: str) -> bool:
    """Check pred_text against ref_answer using math-verify==0.8.0 (author rule grader)."""
    try:
        from eduardo.utils import grade_math_answer  # type: ignore

        return bool(grade_math_answer(pred_text, ref_answer))
    except ImportError:
        pass
    from math_verify import parse, verify  # type: ignore

    parsed_ref = parse(f"\\boxed{{{ref_answer}}}") if "\\boxed" not in ref_answer else parse(ref_answer)
    parsed_pred = parse(pred_text)
    return bool(verify(parsed_ref, parsed_pred))


def solve_one_27b(
    question: str,
    *,
    judge_base: str,
    judge_model: str,
) -> str:
    body = {
        "model": judge_model,
        "messages": [{"role": "user", "content": SOLVE_PROMPT.format(problem=question)}],
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 8192,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    raw, _statuses = p.request_json(judge_base.rstrip("/") + "/chat/completions", body, "local", timeout=900)
    choices = raw.get("choices") or []
    if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        raise p.UnknownOutcome("spotcheck_27b_incomplete")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise p.UnknownOutcome("spotcheck_27b_empty")
    return strip_think_tags(content)


def equivalence_check_qwen4(
    question: str,
    ref_answer: str,
    independent_solution: str,
    *,
    api_base: str,
    api_model: str,
    api_key: str,
) -> bool:
    prompt = (
        "Compare these two answers to the same problem for mathematical equivalence. "
        "Return JSON with string fields equivalence (yes/no/uncertain), reason. Data: "
        + encode(
            {
                "problem": question,
                "reference_answer": ref_answer,
                "independent_answer": independent_solution,
            }
        )
    )
    value, _ = p.api_message(api_base, api_key, api_model, prompt, thinking=True, limit=8192)
    return value.get("equivalence") == "yes"


def run_spotcheck(
    *,
    export_paths: Sequence[Path],
    judge_base: str,
    judge_model: str,
    api_base: str,
    api_model: str,
    api_key: str,
    out_dir: Path,
    sample_n: int = 50,
    seed: int = 42,
    min_agree_rate: float = 0.95,
    solver_fn: Callable[[str], str] = None,  # type: ignore
    rule_fn: Callable[[str, str], bool] = rule_grade_answer,
    equiv_fn: Callable[[str, str, str], bool] = None,  # type: ignore
) -> Tuple[Dict[str, Any], int]:
    os.umask(0o077)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    candidates: List[Dict[str, Any]] = []
    for ep in export_paths:
        if not ep.is_file():
            continue
        with ep.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("complete") and row.get("candidate", {}).get("origin") == "self_generated":
                    candidates.append(row)

    candidates.sort(key=lambda r: (str(r["source"]["source_id"]), str(r["candidate"]["candidate_id"])))
    rng = random.Random(seed)
    k = min(sample_n, len(candidates))
    sampled = [candidates[i] for i in sorted(rng.sample(range(len(candidates)), k))] if k > 0 else []

    solve = solver_fn or (lambda q: solve_one_27b(q, judge_base=judge_base, judge_model=judge_model))
    equiv = equiv_fn or (
        lambda q, ref, sol: equivalence_check_qwen4(
            q, ref, sol, api_base=api_base, api_model=api_model, api_key=api_key
        )
    )

    def _check_one(row: Dict[str, Any]) -> Dict[str, Any]:
        c = row["candidate"]
        cid = str(c["candidate_id"])
        sid = str(row["source"]["source_id"])
        try:
            sol_27b = solve(c["question"])
        except Exception as exc:
            return {
                "source_id": sid,
                "candidate_id": cid,
                "tech_failed": True,
                "error": type(exc).__name__,
                "rule_match": False,
                "hybrid_match": False,
            }
        r_ok = False
        try:
            r_ok = bool(rule_fn(sol_27b, c["answer"]))
        except Exception:
            r_ok = False
        h_ok = r_ok
        if not h_ok:
            try:
                h_ok = bool(equiv(c["question"], c["answer"], sol_27b))
            except Exception as exc:
                return {
                    "source_id": sid,
                    "candidate_id": cid,
                    "tech_failed": True,
                    "error": f"equiv:{type(exc).__name__}",
                    "rule_match": False,
                    "hybrid_match": False,
                }
        return {
            "source_id": sid,
            "candidate_id": cid,
            "tech_failed": False,
            "rule_match": r_ok,
            "hybrid_match": h_ok,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(_check_one, sampled))

    total = len(results)
    tech_failed = sum(1 for r in results if r["tech_failed"])
    valid = [r for r in results if not r["tech_failed"]]
    rule_match = sum(1 for r in valid if r["rule_match"])
    hybrid_match = sum(1 for r in valid if r["hybrid_match"])
    hybrid_rate = (hybrid_match / len(valid)) if valid else 0.0
    rule_rate = (rule_match / len(valid)) if valid else 0.0
    tech_fail_rate = (tech_failed / total) if total else 0.0

    passed = total > 0 and tech_fail_rate <= 0.01 and hybrid_rate >= min_agree_rate
    rc = 0 if passed else 2

    receipts_path = out_dir / "spotcheck_27b_receipts.jsonl"
    receipts_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + ("\n" if results else ""),
        encoding="utf-8",
    )
    os.chmod(receipts_path, 0o600)

    summary = {
        "rc": rc,
        "available_completed_candidates": len(candidates),
        "sampled_count": total,
        "tech_failed": tech_failed,
        "tech_fail_rate": round(tech_fail_rate, 6),
        "rule_match": rule_match,
        "rule_match_rate": round(rule_rate, 6),
        "hybrid_match": hybrid_match,
        "hybrid_match_rate": round(hybrid_rate, 6),
        "min_agree_rate": min_agree_rate,
        "passed": passed,
    }
    sum_path = out_dir / "spotcheck_27b_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(sum_path, 0o600)
    return summary, rc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-046 Stage 1 27B answer spot-check.")
    ap.add_argument("--exports", nargs="+", type=Path, required=True)
    ap.add_argument("--judge-base", required=True)
    ap.add_argument("--judge-model", default="judge-local")
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--api-model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sample-n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    api_key = os.environ.get("AGNES_API_KEY", "local-qwen4").strip() or "local-qwen4"
    summary, rc = run_spotcheck(
        export_paths=args.exports,
        judge_base=args.judge_base,
        judge_model=args.judge_model,
        api_base=args.api_base,
        api_model=args.api_model,
        api_key=api_key,
        out_dir=args.out_dir,
        sample_n=args.sample_n,
        seed=args.seed,
    )
    print(f"spotcheck_sampled: {summary['sampled_count']}")
    print(f"spotcheck_tech_failed: {summary['tech_failed']}")
    print(f"spotcheck_rule_match_rate: {summary['rule_match_rate']}")
    print(f"spotcheck_hybrid_match_rate: {summary['hybrid_match_rate']}")
    print(f"spotcheck_passed: {summary['passed']}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
