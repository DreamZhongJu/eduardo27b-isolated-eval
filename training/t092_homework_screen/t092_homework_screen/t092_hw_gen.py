"""Supplement homework generation & independent solve-verification (Inbox #16, scheme §5.4).

Uses local Qwen3.6-27B (different model family/size from Qwen4-35B-A3B judge) to:
1. Draft new C/D-style homework problems that test the SAME core concept with changed key steps
   or a different method (strictly forbidding number-swaps or story-only reskins).
2. Run a completely INDEPENDENT second solve on the drafted problem (without seeing the draft
   solution) and verify final answer equivalence via `math-verify==0.8.0`.
3. Tag accepted outputs explicitly as `origin: "supplement_self_generated"` so Table 1 reports
   original pool and supplemented items separately.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set

from t092_homework_screen.t092_client import (
    default_answer_equiv,
    extract_last_boxed,
    verify_solution_on_main_thread,
)
from t092_homework_screen.t092_core import (
    append_jsonl_0600,
    assert_no_text_leak_in_summary,
    assert_not_test_path,
    check_prefilter_similar,
    is_answer_only_solution,
    normalize_t023_text,
    read_jsonl,
    write_json_0600,
)

DRAFT_PROMPT_TEMPLATE = (
    "You are an expert math problem writer.\n"
    "Given an EXAMPLE math problem and its solution, write ONE NEW math homework problem that:\n"
    "1. Uses the SAME core mathematical concept.\n"
    "2. CANNOT be solved by simply copying the example's steps with new numbers, names, or story.\n"
    "   It must add/reverse a key relationship, require setting up a changed key step, or use a different method.\n"
    "3. Has a unique, verifiable final answer (a number, fraction, expression, or ordered pair).\n"
    "\n"
    "Output in this exact format:\n"
    "[PROBLEM]\n"
    "<the new math problem statement only>\n"
    "[ANSWER]\n"
    "\\boxed{<final answer>}\n"
    "\n"
    "[EXAMPLE]\n"
    "{example}\n"
    "[EXAMPLE SOLUTION]\n"
    "{example_solution}\n"
    "{avoid_block}"
)


def parse_drafted_homework(raw_text: str) -> Optional[Dict[str, str]]:
    text = str(raw_text or "").strip()
    if "[PROBLEM]" not in text or "[ANSWER]" not in text:
        return None
    after_prob = text.split("[PROBLEM]", 1)[1]
    prob_part, ans_part = after_prob.split("[ANSWER]", 1)
    prob = prob_part.strip()
    ans = extract_last_boxed(ans_part) or ans_part.strip().splitlines()[0].strip()
    if len(prob) < 20 or not ans:
        return None
    return {"problem": prob, "answer": ans}


def run_supplement_hw_generation(
    *,
    targets: Sequence[Mapping[str, Any]],
    drafter_fn: Callable[[str], str],
    solver_fn: Callable[[str], str],
    out_jsonl_path: Path,
    summary_path: Path,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    require_math_verify: bool = True,
    candidates_per_problem: int = 2,
    exclude_sids: Optional[Set[str]] = None,
    concurrency: int = 16,
    max_wall_seconds: int = 3600,
    resume: bool = False,
) -> Dict[str, Any]:
    """Draft new C/D homework + independent second solve & answer verification."""
    assert_not_test_path(out_jsonl_path)
    assert_not_test_path(summary_path)
    checker = verify_fn
    excl = set(exclude_sids or ())

    done_keys: Set[str] = set()
    existing_rows: List[Dict[str, Any]] = []
    if out_jsonl_path.exists():
        if not resume:
            raise FileExistsError(f"supplement_out_exists_without_resume:{out_jsonl_path}")
        for r in read_jsonl(out_jsonl_path):
            vid = str(r.get("variant_id") or "")
            sid = str(r.get("source_id") or "")
            if sid and vid:
                if sid in excl:
                    continue
                done_keys.add(f"{sid}|{vid}")
                existing_rows.append(r)

    jobs: List[Dict[str, Any]] = []
    skipped_excl = 0
    for t in targets:
        sid = str(t.get("source_id") or "").strip()
        if not sid:
            continue
        if sid in excl:
            skipped_excl += 1
            continue
        ex = str(t.get("example") or "").strip()
        ex_sol = str(t.get("example_solution") or "").strip()
        ex_ans = str(t.get("example_answer") or "").strip()
        if not ex or not ex_sol or not ex_ans:
            continue
        existing_hw = str(t.get("existing_homework") or "").strip()
        for c_idx in range(max(1, int(candidates_per_problem))):
            vid = f"supp_q36_{sid}_c{c_idx}"
            if f"{sid}|{vid}" in done_keys:
                continue
            jobs.append({
                "source_id": sid,
                "variant_id": vid,
                "example": ex,
                "example_solution": ex_sol,
                "example_answer": ex_ans,
                "existing_homework": existing_hw,
                "difficulty": str(t.get("difficulty") or "unknown"),
            })

    t_start = time.monotonic()
    stats: Counter = Counter()
    partial = False
    new_rows: List[Dict[str, Any]] = []
    total_calls = 0
    total_fails = 0

    def _draft_http(job: Mapping[str, Any]) -> Dict[str, Any]:
        """Thread-only step: HTTP draft generation (NO math-verify inside worker threads)."""
        avoid = f"[EXISTING HOMEWORK TO DIFFER FROM]\n{job['existing_homework']}\n" if job["existing_homework"] else ""
        prompt = (
            DRAFT_PROMPT_TEMPLATE
            .replace("{example}", job["example"])
            .replace("{example_solution}", job["example_solution"])
            .replace("{avoid_block}", avoid)
        )
        try:
            raw = drafter_fn(prompt)
            return {"job": job, "raw": raw, "calls": 1, "error": ""}
        except Exception as exc:
            return {"job": job, "raw": "", "calls": 1, "error": f"{type(exc).__name__}:{str(exc)[:80]}"}

    def _solve_http(item: Mapping[str, Any]) -> Dict[str, Any]:
        """Thread-only step: independent second solve HTTP call (NO math-verify inside worker threads)."""
        job = item["job"]
        new_prob = str(item["new_prob"])
        solve_prompt = (
            "Solve the following math problem step by step. Show every key step clearly, "
            "and put the final answer in \\boxed{...}.\n\n"
            f"[PROBLEM]\n{new_prob.strip()}"
        )
        try:
            sol = str(solver_fn(solve_prompt) or "").strip()
            return {"item": item, "sol": sol, "calls": 1, "error": ""}
        except Exception as exc:
            return {"item": item, "sol": "", "calls": 1, "error": f"{type(exc).__name__}:{str(exc)[:80]}"}

    workers = max(1, int(concurrency))
    wave_size = workers * 2
    for start in range(0, len(jobs), wave_size):
        if (time.monotonic() - t_start) > max_wall_seconds:
            partial = True
            break
        wave = jobs[start : start + wave_size]
        # Phase 1: draft concurrently (HTTP only)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            draft_results = [f.result() for f in as_completed([ex.submit(_draft_http, j) for j in wave])]
        # Main thread: parse drafts & prefilter copy rejections (no math-verify)
        to_solve: List[Dict[str, Any]] = []
        for dr in draft_results:
            total_calls += int(dr["calls"])
            if dr["error"]:
                stats["draft_failed"] += 1
                total_fails += 1
                continue
            job = dr["job"]
            parsed = parse_drafted_homework(dr["raw"])
            if parsed is None:
                stats["draft_unparsed"] += 1
                continue
            new_prob = parsed["problem"]
            draft_ans = parsed["answer"]
            if check_prefilter_similar(job["example"], new_prob)["prefilter_hit"]:
                stats["rejected_copy_example"] += 1
                continue
            if job["existing_homework"] and check_prefilter_similar(job["existing_homework"], new_prob)["prefilter_hit"]:
                stats["rejected_copy_existing"] += 1
                continue
            if normalize_t023_text(new_prob) == normalize_t023_text(job["example"]):
                stats["rejected_copy_example"] += 1
                continue
            to_solve.append({"job": job, "new_prob": new_prob, "draft_ans": draft_ans})

        if not to_solve:
            continue
        # Phase 2: independent second solve concurrently (HTTP only)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            solve_results = [f.result() for f in as_completed([ex.submit(_solve_http, it) for it in to_solve])]
        # Main thread: run math-verify==0.8.0 STRICTLY on the main thread (Inbox #20!)
        for sr in solve_results:
            total_calls += int(sr["calls"])
            if sr["error"]:
                stats["verify_solver_failed"] += 1
                total_fails += 1
                continue
            it = sr["item"]
            job = it["job"]
            new_prob = str(it["new_prob"])
            draft_ans = str(it["draft_ans"])
            vr = verify_solution_on_main_thread(
                solution=str(sr["sol"]),
                known_answer=draft_ans,
                verify_fn=checker,
                require_math_verify=require_math_verify,
            )
            total_fails += int(vr["tech_failures"])
            if vr["status"] != "verified":
                stats[f"verify_{vr['status']}"] += 1
                continue
            sol = str(vr["solution"])
            rec = {
                "source_id": job["source_id"],
                "variant_id": job["variant_id"],
                "origin": "supplement_self_generated",
                "difficulty": "unmeasured",
                "difficulty_source": "new_hw_unmeasured",
                "parent_difficulty": job["difficulty"],
                "example": job["example"],
                "example_solution": job["example_solution"],
                "example_answer": job["example_answer"],
                "homework": new_prob,
                "homework_solution": sol,
                "homework_answer": draft_ans,
            }
            append_jsonl_0600(out_jsonl_path, rec)
            stats["verified"] += 1
            new_rows.append(rec)

    summary = {
        "status": "T092_SUPP_HW_GEN_PARTIAL" if partial else "T092_SUPP_HW_GEN_OK",
        "rc": 2 if partial else 0,
        "calls": total_calls,
        "failures": total_fails,
        "jobs_submitted": len(jobs),
        "skipped_excluded_sids": skipped_excl,
        "existing_verified": len(existing_rows),
        "new_verified": len(new_rows),
        "verifier_error_count": int(stats.get("verify_verifier_error", 0)),
        "by_status": {k: int(v) for k, v in sorted(stats.items())},
    }
    assert_no_text_leak_in_summary(summary)
    write_json_0600(summary_path, summary, allow_overwrite=True if resume else False)
    return summary
