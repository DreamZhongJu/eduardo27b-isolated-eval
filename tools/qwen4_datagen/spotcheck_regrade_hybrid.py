"""Inbox #12 & #13: Regrade ONLY the 5 rule mismatches using unmodified T-024 hybrid_grader.py (7d2a5f46...).

Privacy guarantee: NEVER writes or prints problem statements, reference answers, or model solutions.
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from tools.qwen4_datagen.spotcheck_27b import solve_one_27b

EXPECTED_HYBRID_GRADER_SHA256 = "7d2a5f46619218e92ed11efc4e7e07f190027ac0f1cca9336905c090ff62709a"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_hybrid_grader_path(
    *,
    base_dir: Optional[Path] = None,
    explicit_path: Optional[Path] = None,
) -> Path:
    candidates: List[Path] = []
    if explicit_path is not None:
        candidates.append(explicit_path)
    if base_dir is not None:
        candidates.append(base_dir / "source/EduardoRL/training/routeA_reward/hybrid_grader.py")
    candidates.append(Path(__file__).resolve().parent / "t024_hybrid_grader.py")
    for cand in candidates:
        if cand.is_file() and _file_sha256(cand) == EXPECTED_HYBRID_GRADER_SHA256:
            return cand
    raise FileNotFoundError(
        f"No hybrid_grader.py matching sha256={EXPECTED_HYBRID_GRADER_SHA256} found in {candidates}"
    )


def load_t024_hybrid_grader_module(path: Path) -> types.ModuleType:
    actual = _file_sha256(path)
    if actual != EXPECTED_HYBRID_GRADER_SHA256:
        raise ValueError(f"hybrid_grader.py sha256 mismatch: actual={actual} expected={EXPECTED_HYBRID_GRADER_SHA256}")
    spec = importlib.util.spec_from_file_location("t024_hybrid_grader_loaded", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.verify_hybrid_grader_sha256(path, EXPECTED_HYBRID_GRADER_SHA256)
    return mod


def _make_direct_llm_caller(judge_base: str, judge_model: str, max_tokens: int = 1024):
    url = judge_base.rstrip("/") + "/chat/completions"

    def _sync_call(messages: List[Dict[str, str]]) -> Tuple[Optional[str], Optional[str]]:
        body = {
            "model": judge_model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Authorization": "Bearer EMPTY", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with opener.open(req, timeout=600) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            exc.status_code = exc.code  # type: ignore[attr-defined]
            raise
        choices = raw.get("choices") or []
        if len(choices) != 1:
            raise ValueError(f"unexpected choices count: {len(choices)}")
        choice = choices[0]
        content = (choice.get("message") or {}).get("content")
        finish_reason = choice.get("finish_reason", "stop")
        return content, finish_reason

    async def _async_call(messages: List[Dict[str, str]]) -> Tuple[Optional[str], Optional[str]]:
        return await asyncio.to_thread(_sync_call, messages)

    return _async_call


def run_regrade(
    *,
    prior_summary_path: Path,
    export_paths: Sequence[Path],
    judge_base: str,
    judge_model: str,
    out_dir: Path,
    hybrid_grader_path: Path,
    max_solve_tokens: int = 30000,
    max_solve_attempts: int = 2,
    min_agree_count: int = 27,
    solver_fn: Optional[Callable[[str], Any]] = None,
    llm_caller: Optional[Any] = None,
    rule_grader: Optional[Callable[[str, str], Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], int]:
    os.umask(0o077)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    prior = json.loads(prior_summary_path.read_text(encoding="utf-8"))
    prior_total = int(prior["sampled_count"])
    prior_rule_match = int(prior["rule_match"])
    mismatch_rows = list(prior["mismatches"])
    mismatch_ids = [str(m["candidate_id"]) for m in mismatch_rows]

    by_cid: Dict[str, Dict[str, Any]] = {}
    for ep in export_paths:
        if not ep.is_file():
            continue
        with ep.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                cid = str((row.get("candidate") or {}).get("candidate_id") or "")
                if cid:
                    by_cid[cid] = row

    targets: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for m in mismatch_rows:
        cid = str(m["candidate_id"])
        if cid not in by_cid:
            raise KeyError(f"Mismatched candidate_id {cid} not found in export_paths")
        targets.append((m, by_cid[cid]))

    hg_mod = load_t024_hybrid_grader_module(hybrid_grader_path)
    caller = llm_caller or _make_direct_llm_caller(judge_base, judge_model)
    grader_kwargs: Dict[str, Any] = {
        "model": judge_model,
        "llm_caller": caller,
        "use_vllm_no_thinking": True,
    }
    if rule_grader is not None:
        grader_kwargs["rule_grader"] = rule_grader
    grader = hg_mod.HybridGrader(**grader_kwargs)

    solve = solver_fn or (
        lambda q: solve_one_27b(q, judge_base=judge_base, judge_model=judge_model, max_tokens=max_solve_tokens)
    )

    def _solve_one(pair: Tuple[Dict[str, Any], Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any], str, bool, List[str], Optional[str]]:
        meta, row = pair
        q = str(row["candidate"]["question"])
        reasons: List[str] = []
        for att in range(1, max_solve_attempts + 1):
            try:
                out = solve(q)
                if isinstance(out, tuple) and len(out) == 2:
                    vis, fail_reason = str(out[0]), out[1]
                else:
                    vis, fail_reason = str(out), None
            except Exception as exc:
                return meta, row, "", True, reasons + [f"solve_exc:{type(exc).__name__}"], None
            if fail_reason is None:
                return meta, row, vis, False, reasons, att
            reasons.append(str(fail_reason))
        return meta, row, "", False, reasons, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(8, len(targets)))) as pool:
        solved_pairs = list(pool.map(_solve_one, targets))

    async def _grade_all() -> List[Dict[str, Any]]:
        recs: List[Dict[str, Any]] = []
        for meta, row, sol_27b, solve_tech_err, solve_reasons, solve_att in solved_pairs:
            c = row["candidate"]
            cid = str(meta["candidate_id"])
            sid = str(meta["source_id"])
            band = str(meta["direction_band"])
            ans_form = str(meta["answer_form"])
            if solve_tech_err:
                recs.append(
                    {
                        "candidate_id": cid,
                        "source_id": sid,
                        "direction_band": band,
                        "answer_form": ans_form,
                        "solve_unsolved": False,
                        "tech_failed": True,
                        "solve_attempts_used": len(solve_reasons),
                        "solve_reasons": solve_reasons,
                        "correct": False,
                        "rule_correct": False,
                        "llm_called": False,
                        "is_unknown": False,
                        "grade_status": "solve_technical_error",
                        "grade_source": "solve",
                        "grade_attempts": 0,
                    }
                )
                continue
            if solve_att is None:
                recs.append(
                    {
                        "candidate_id": cid,
                        "source_id": sid,
                        "direction_band": band,
                        "answer_form": ans_form,
                        "solve_unsolved": True,
                        "tech_failed": False,
                        "solve_attempts_used": len(solve_reasons),
                        "solve_reasons": solve_reasons,
                        "correct": False,
                        "rule_correct": False,
                        "llm_called": False,
                        "is_unknown": False,
                        "grade_status": "solve_unsolved",
                        "grade_source": "solve",
                        "grade_attempts": 0,
                    }
                )
                continue
            gres = await grader.grade(str(c["question"]), str(c["answer"]), sol_27b)
            recs.append(
                {
                    "candidate_id": cid,
                    "source_id": sid,
                    "direction_band": band,
                    "answer_form": ans_form,
                    "solve_unsolved": False,
                    "tech_failed": bool(gres.technical_failure),
                    "solve_attempts_used": solve_att,
                    "solve_reasons": solve_reasons,
                    "correct": bool(gres.correct),
                    "rule_correct": bool(gres.rule_correct),
                    "llm_called": bool(gres.llm_called),
                    "is_unknown": bool(gres.is_unknown),
                    "grade_status": str(gres.status),
                    "grade_source": str(gres.source),
                    "grade_attempts": int(gres.attempts),
                }
            )
        return recs

    regrade_results = asyncio.run(_grade_all())

    regraded_count = len(regrade_results)
    regraded_agreed = sum(1 for r in regrade_results if r["correct"])
    regraded_rule_agreed = sum(1 for r in regrade_results if r["rule_correct"])
    regraded_llm_agreed = sum(1 for r in regrade_results if r["correct"] and not r["rule_correct"])
    regraded_unknown = sum(1 for r in regrade_results if r["is_unknown"])
    solve_unsolved = sum(1 for r in regrade_results if r["solve_unsolved"])
    tech_failed = sum(1 for r in regrade_results if r["tech_failed"])

    combined_hybrid_match = prior_rule_match + regraded_agreed
    combined_hybrid_rate = (combined_hybrid_match / prior_total) if prior_total else 0.0
    baseline_rule_rate = (prior_rule_match / prior_total) if prior_total else 0.0

    remaining_mismatches = [
        {
            "candidate_id": r["candidate_id"],
            "source_id": r["source_id"],
            "direction_band": r["direction_band"],
            "answer_form": r["answer_form"],
            "grade_status": r["grade_status"],
            "grade_source": r["grade_source"],
            "is_unknown": r["is_unknown"],
        }
        for r in regrade_results
        if not r["correct"]
    ]

    passed = (
        prior_total == 28
        and regraded_count == len(mismatch_ids)
        and tech_failed == 0
        and solve_unsolved == 0
        and combined_hybrid_match >= min_agree_count
    )
    rc = 0 if passed else 2

    receipts_path = out_dir / "spotcheck_regrade_receipts.jsonl"
    receipts_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in regrade_results) + ("\n" if regrade_results else ""),
        encoding="utf-8",
    )
    os.chmod(receipts_path, 0o600)

    summary = {
        "rc": rc,
        "hybrid_grader_path": str(hybrid_grader_path),
        "hybrid_grader_sha256": EXPECTED_HYBRID_GRADER_SHA256,
        "prior_total": prior_total,
        "prior_rule_match": prior_rule_match,
        "baseline_rule_rate": round(baseline_rule_rate, 6),
        "regraded_count": regraded_count,
        "regraded_agreed": regraded_agreed,
        "regraded_rule_agreed": regraded_rule_agreed,
        "regraded_llm_agreed": regraded_llm_agreed,
        "regraded_unknown": regraded_unknown,
        "solve_unsolved": solve_unsolved,
        "tech_failed": tech_failed,
        "combined_hybrid_match": combined_hybrid_match,
        "combined_hybrid_rate": round(combined_hybrid_rate, 6),
        "min_agree_count": min_agree_count,
        "remaining_mismatches": remaining_mismatches,
        "passed": passed,
    }
    sum_path = out_dir / "spotcheck_regrade_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(sum_path, 0o600)
    return summary, rc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=None)
    ap.add_argument("--prior-summary", type=Path, required=True)
    ap.add_argument("--exports", nargs="+", type=Path, required=True)
    ap.add_argument("--judge-base", required=True)
    ap.add_argument("--judge-model", default="judge-local")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hybrid-grader", type=Path, default=None)
    ap.add_argument("--max-solve-tokens", type=int, default=30000)
    ap.add_argument("--max-solve-attempts", type=int, default=2)
    ap.add_argument("--min-agree-count", type=int, default=27)
    args = ap.parse_args(argv)

    hg_path = resolve_hybrid_grader_path(base_dir=args.base, explicit_path=args.hybrid_grader)
    summary, rc = run_regrade(
        prior_summary_path=args.prior_summary,
        export_paths=args.exports,
        judge_base=args.judge_base,
        judge_model=args.judge_model,
        out_dir=args.out_dir,
        hybrid_grader_path=hg_path,
        max_solve_tokens=args.max_solve_tokens,
        max_solve_attempts=args.max_solve_attempts,
        min_agree_count=args.min_agree_count,
    )
    print(f"regraded_count: {summary['regraded_count']}")
    print(f"regraded_agreed: {summary['regraded_agreed']}")
    print(f"combined_hybrid_match: {summary['combined_hybrid_match']}")
    print(f"combined_hybrid_rate: {summary['combined_hybrid_rate']}")
    print(f"remaining_mismatches: {json.dumps(summary['remaining_mismatches'], separators=(',', ':'))}")
    print(f"passed: {summary['passed']}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
