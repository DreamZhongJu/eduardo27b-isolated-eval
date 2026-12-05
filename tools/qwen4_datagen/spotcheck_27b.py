"""Stage 1 Step 5: Independent Qwen3.6-27B TP=2 answer spot-check on completed trial candidates.

Inbox #11 #3 rules:
  - Sample all completed candidates from trial (sample_n=50 covers all 28).
  - Independent solve with enable_thinking=True, max_tokens=30000.
  - If truncated or no extractable final answer, retry ONCE with the same settings.
  - Still unsolved after 2 attempts: record separately as unsolved (do NOT count as disagreement).
  - Grade solved answers strictly with math-verify==0.8.0 (rule_only=True by default).
  - Pass threshold: >= 95% agreement among solved items (& tech_fail_rate <= 1%).
  - Mismatches log ONLY candidate_id, source_id, direction_band, answer_form (never question/answer text).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import random
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from stream_train import pipeline as p
from stream_train.store import encode
from tools.qwen4_datagen.calibrate_grader import classify_answer_form

SOLVE_PROMPT = "Solve the following math problem step by step. Put your final answer in \\boxed{{}}.\n\nProblem: {problem}"


def strip_think_tags(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def _last_boxed_only(text: str) -> Optional[str]:
    """Return the last \\boxed{...} substring using balanced braces, or None."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        idx = text.rfind("\\fbox")
    if idx < 0:
        return None
    brace_start = text.find("{", idx)
    if brace_start < 0:
        return None
    depth = 0
    for pos in range(brace_start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[idx : pos + 1]
    return None


def _remove_boxed(boxed: str) -> str:
    if boxed.startswith("\\boxed{") and boxed.endswith("}"):
        return boxed[len("\\boxed{") : -1]
    if boxed.startswith("\\fbox{") and boxed.endswith("}"):
        return boxed[len("\\fbox{") : -1]
    brace_start = boxed.find("{")
    if brace_start >= 0 and boxed.endswith("}"):
        return boxed[brace_start + 1 : -1]
    return boxed


def _mv_parse(parse_fn: Any, expr: str) -> Any:
    if threading.current_thread() is threading.main_thread():
        return parse_fn(expr)
    try:
        return parse_fn(expr, parsing_timeout=None)
    except TypeError:
        return parse_fn(expr)


def _mv_verify(verify_fn: Any, gold: Any, pred: Any) -> bool:
    if threading.current_thread() is threading.main_thread():
        return bool(verify_fn(gold, pred))
    try:
        return bool(verify_fn(gold, pred, timeout_seconds=None))
    except TypeError:
        return bool(verify_fn(gold, pred))


def has_extractable_answer(raw_content: str) -> bool:
    if not isinstance(raw_content, str) or not raw_content.strip():
        return False
    if "<think>" in raw_content and "</think>" not in raw_content:
        return False
    visible = strip_think_tags(raw_content)
    if not visible:
        return False
    if "\\boxed" in visible:
        return True
    try:
        from math_verify import parse  # type: ignore

        return len(_mv_parse(parse, visible)) > 0
    except ImportError:
        return True


def rule_grade_answer(pred_text: str, ref_answer: str) -> bool:
    """Check pred_text against ref_answer strictly using math-verify==0.8.0 (prefers final \\boxed{})."""
    from math_verify import parse, verify  # type: ignore

    ref_s = str(ref_answer or "").strip()
    pred_s = str(pred_text or "").strip()
    boxed = _last_boxed_only(pred_s)
    pred_inner = _remove_boxed(boxed).strip() if boxed else pred_s
    ref_boxed = _last_boxed_only(ref_s)
    ref_inner = _remove_boxed(ref_boxed).strip() if ref_boxed else ref_s
    if pred_inner and ref_inner and pred_inner == ref_inner:
        return True

    gold_input = f"\\boxed{{{ref_inner}}}" if ref_inner else ref_s
    pred_input = boxed if boxed else pred_s

    parsed_ref = _mv_parse(parse, gold_input)
    if not parsed_ref and ref_inner:
        parsed_ref = _mv_parse(parse, ref_inner)
    parsed_pred = _mv_parse(parse, pred_input)
    if not parsed_pred and boxed and pred_inner:
        parsed_pred = _mv_parse(parse, pred_inner)
    if not parsed_ref or not parsed_pred:
        return False
    return _mv_verify(verify, parsed_ref, parsed_pred)


def solve_one_27b(
    question: str,
    *,
    judge_base: str,
    judge_model: str,
    max_tokens: int = 30000,
) -> Tuple[str, Optional[str]]:
    """Return (visible_solution, fail_reason_or_None). Never raises on truncation/no-answer so caller can retry."""
    body = {
        "model": judge_model,
        "messages": [{"role": "user", "content": SOLVE_PROMPT.format(problem=question)}],
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    raw, _statuses = p.request_json(judge_base.rstrip("/") + "/chat/completions", body, "local", timeout=1800)
    choices = raw.get("choices") or []
    if len(choices) != 1:
        raise p.UnknownOutcome("spotcheck_27b_output_count")
    finish_reason = choices[0].get("finish_reason")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if finish_reason != "stop":
        return "", f"truncated:{finish_reason}"
    if not isinstance(content, str) or not content.strip():
        return "", "empty_content"
    if not has_extractable_answer(content):
        return "", "no_extractable_answer"
    return strip_think_tags(content), None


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
    value, _ = p.api_message(api_base, api_key, api_model, prompt, thinking=True, limit=24576)
    return value.get("equivalence") == "yes"


def run_spotcheck(
    *,
    export_paths: Sequence[Path],
    judge_base: str,
    judge_model: str,
    out_dir: Path,
    api_base: Optional[str] = None,
    api_model: Optional[str] = None,
    api_key: str = "local-qwen4",
    sample_n: int = 50,
    seed: int = 42,
    min_agree_rate: float = 0.95,
    max_tokens: int = 30000,
    max_attempts: int = 2,
    rule_only: bool = True,
    solver_fn: Optional[Callable[[str], Any]] = None,
    rule_fn: Callable[[str, str], bool] = rule_grade_answer,
    equiv_fn: Optional[Callable[[str, str, str], bool]] = None,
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

    def _default_solver(q: str) -> Tuple[str, Optional[str]]:
        return solve_one_27b(q, judge_base=judge_base, judge_model=judge_model, max_tokens=max_tokens)

    solve = solver_fn or _default_solver
    use_equiv = (not rule_only) and (equiv_fn is not None or (api_base is not None and api_model is not None))
    equiv = equiv_fn or (
        lambda q, ref, sol: equivalence_check_qwen4(
            q, ref, sol, api_base=api_base or "", api_model=api_model or "", api_key=api_key
        )
    )

    def _call_solver_once(q: str) -> Tuple[str, Optional[str]]:
        out = solve(q)
        if isinstance(out, tuple) and len(out) == 2:
            return str(out[0]), out[1]
        text = str(out)
        if not has_extractable_answer(text):
            return "", "no_extractable_answer"
        return strip_think_tags(text), None

    def _solve_one_item(row: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
        c = row["candidate"]
        src = row.get("source") or {}
        cid = str(c["candidate_id"])
        sid = str(src.get("source_id") or "")
        band = str(src.get("direction_band") or "unknown")
        ans_form = classify_answer_form(str(c.get("answer") or ""))

        attempt_reasons: List[str] = []
        sol_27b = ""
        solved = False
        attempts_used = 0

        for att in range(1, max_attempts + 1):
            attempts_used = att
            try:
                vis, fail_reason = _call_solver_once(c["question"])
            except Exception as exc:
                return row, {
                    "source_id": sid,
                    "candidate_id": cid,
                    "direction_band": band,
                    "answer_form": ans_form,
                    "tech_failed": True,
                    "unsolved": False,
                    "attempts_used": att,
                    "attempt_reasons": attempt_reasons,
                    "error": type(exc).__name__,
                    "rule_match": False,
                    "hybrid_match": False,
                }, ""
            if fail_reason is None:
                sol_27b = vis
                solved = True
                break
            attempt_reasons.append(fail_reason)

        if not solved:
            return row, {
                "source_id": sid,
                "candidate_id": cid,
                "direction_band": band,
                "answer_form": ans_form,
                "tech_failed": False,
                "unsolved": True,
                "attempts_used": attempts_used,
                "attempt_reasons": attempt_reasons,
                "rule_match": None,
                "hybrid_match": None,
            }, ""

        return row, {
            "source_id": sid,
            "candidate_id": cid,
            "direction_band": band,
            "answer_form": ans_form,
            "tech_failed": False,
            "unsolved": False,
            "attempts_used": attempts_used,
            "attempt_reasons": attempt_reasons,
            "rule_match": False,
            "hybrid_match": False,
        }, sol_27b

    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as pool:
        solved_items = list(pool.map(_solve_one_item, sampled))

    # Grade solved outputs on the main thread so math-verify==0.8.0 signal timeouts work cleanly.
    results: List[Dict[str, Any]] = []
    for row, rec, sol_27b in solved_items:
        if rec["tech_failed"] or rec["unsolved"]:
            results.append(rec)
            continue
        c = row["candidate"]
        try:
            r_ok = bool(rule_fn(sol_27b, c["answer"]))
        except Exception as exc:
            rec["tech_failed"] = True
            rec["error"] = f"rule:{type(exc).__name__}"
            results.append(rec)
            continue
        h_ok = r_ok
        if (not h_ok) and use_equiv:
            try:
                h_ok = bool(equiv(c["question"], c["answer"], sol_27b))
            except Exception as exc:
                rec["tech_failed"] = True
                rec["error"] = f"equiv:{type(exc).__name__}"
                results.append(rec)
                continue
        rec["rule_match"] = r_ok
        rec["hybrid_match"] = h_ok
        results.append(rec)

    total = len(results)
    tech_failed = sum(1 for r in results if r["tech_failed"])
    unsolved_list = [r for r in results if (not r["tech_failed"]) and r["unsolved"]]
    solved_list = [r for r in results if (not r["tech_failed"]) and (not r["unsolved"])]
    solved_att1 = sum(1 for r in solved_list if r["attempts_used"] == 1)
    solved_att2 = sum(1 for r in solved_list if r["attempts_used"] == 2)
    rule_match = sum(1 for r in solved_list if r["rule_match"])
    hybrid_match = sum(1 for r in solved_list if r["hybrid_match"])

    n_solved = len(solved_list)
    rule_rate = (rule_match / n_solved) if n_solved else 0.0
    hybrid_rate = (hybrid_match / n_solved) if n_solved else 0.0
    primary_rate = rule_rate if rule_only else hybrid_rate
    tech_fail_rate = (tech_failed / total) if total else 0.0

    mismatches = [
        {
            "candidate_id": r["candidate_id"],
            "source_id": r["source_id"],
            "direction_band": r["direction_band"],
            "answer_form": r["answer_form"],
            "attempts_used": r["attempts_used"],
        }
        for r in solved_list
        if not (r["rule_match"] if rule_only else r["hybrid_match"])
    ]
    unsolved_records = [
        {
            "candidate_id": r["candidate_id"],
            "source_id": r["source_id"],
            "direction_band": r["direction_band"],
            "answer_form": r["answer_form"],
            "attempt_reasons": r["attempt_reasons"],
        }
        for r in unsolved_list
    ]

    passed = (
        total > 0
        and tech_fail_rate <= 0.01
        and n_solved > 0
        and primary_rate >= min_agree_rate
    )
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
        "max_tokens": max_tokens,
        "max_attempts": max_attempts,
        "rule_only": rule_only,
        "tech_failed": tech_failed,
        "tech_fail_rate": round(tech_fail_rate, 6),
        "solved_count": n_solved,
        "solved_on_attempt_1": solved_att1,
        "solved_on_attempt_2": solved_att2,
        "unsolved_count": len(unsolved_list),
        "unsolved_records": unsolved_records,
        "rule_match": rule_match,
        "rule_match_rate": round(rule_rate, 6),
        "hybrid_match": hybrid_match,
        "hybrid_match_rate": round(hybrid_rate, 6),
        "mismatches": mismatches,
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
    ap.add_argument("--api-base", default=None)
    ap.add_argument("--api-model", default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sample-n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=30000)
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--use-equiv", action="store_true")
    args = ap.parse_args(argv)

    api_key = os.environ.get("AGNES_API_KEY", "local-qwen4").strip() or "local-qwen4"
    rule_only = not args.use_equiv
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
        max_tokens=args.max_tokens,
        max_attempts=args.max_attempts,
        rule_only=rule_only,
    )
    print(f"spotcheck_sampled: {summary['sampled_count']}")
    print(f"spotcheck_solved: {summary['solved_count']}")
    print(f"spotcheck_solved_att1: {summary['solved_on_attempt_1']}")
    print(f"spotcheck_solved_att2: {summary['solved_on_attempt_2']}")
    print(f"spotcheck_unsolved: {summary['unsolved_count']}")
    print(f"spotcheck_tech_failed: {summary['tech_failed']}")
    print(f"spotcheck_rule_match: {summary['rule_match']}")
    print(f"spotcheck_rule_match_rate: {summary['rule_match_rate']}")
    print(f"spotcheck_mismatches: {json.dumps(summary['mismatches'], separators=(',', ':'))}")
    print(f"spotcheck_passed: {summary['passed']}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
