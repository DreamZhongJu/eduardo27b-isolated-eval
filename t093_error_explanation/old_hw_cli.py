"""CLI entrypoint for item 42 old-homework Near/Far unpicked evaluation.

Directly reads J-001's verified JSONL schemas (`dev_author_smoke_ready.jsonl`, `dev_author_94.jsonl`,
`dev_records.jsonl`, `train_records_288.jsonl`) and optional J-001 judge-label JSONL.
Zero raw text printed to stdout; writes 0600 exclusive JSONL details inside `/dev/shm/zhujie_a_group/...`.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .clients import OpenAIChatBackend, simple_whitespace_token_counter
from .constants import DTYPE, JUDGE_MODEL_NAME, STUDENT_MODEL_NAME, TEACHER_MODEL_NAME
from .grading import HybridMathGrader
from .isolation import assert_not_test_set_path
from .old_hw_unpicked_eval import run_old_hw_unpicked_eval


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    assert_not_test_set_path(path)
    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def load_j001_old_hw_rows(
    records_path: Path,
    *,
    split_name: str,
    judge_labels_path: Optional[Path] = None,
    force_near_author_paper: bool = False,
    limit_problems: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Group J-001 per-(example, homework) JSONL rows into per-source_id problem records."""
    lbl_map: dict[tuple[str, str], str] = {}
    if judge_labels_path is not None and judge_labels_path.is_file():
        for jr in _read_jsonl(judge_labels_path):
            sid = str(jr.get("source_id") or "").strip()
            vid = str(jr.get("variant_id") or jr.get("homework_id") or "").strip()
            lbl = str(jr.get("final_label") or jr.get("grade_label") or jr.get("label") or "").strip().upper()
            if sid and vid and lbl:
                lbl_map[(sid, vid)] = lbl

    raw_rows = _read_jsonl(records_path)
    by_sid: dict[str, dict[str, Any]] = {}
    seen_hw: dict[str, set[str]] = defaultdict(set)
    for r in raw_rows:
        sid = str(r.get("source_id") or "").strip()
        if not sid:
            continue
        assert_not_test_set_path(sid)
        ex_p = str(r.get("example") or "").strip()
        ex_a = str(r.get("example_answer") or "").strip()
        ex_s = str(r.get("example_solution") or "").strip()
        hw_p = str(r.get("homework") or "").strip()
        hw_a = str(r.get("homework_answer") or "").strip()
        hw_s = str(r.get("homework_solution") or "").strip()
        if not ex_p or not ex_a or not hw_p or not hw_a:
            continue
        vid = str(r.get("variant_id") or r.get("homework_sid") or r.get("pair_id") or "").strip()
        if not vid or vid in seen_hw[sid]:
            continue
        seen_hw[sid].add(vid)

        orig = str(r.get("origin") or ("author_paper" if force_near_author_paper else "")).strip().lower()
        st = "author_paper" if (force_near_author_paper or "paper" in orig or "author" in orig) else "self_built"
        lbl = lbl_map.get((sid, vid)) or str(r.get("grade_label") or r.get("final_label") or ("A" if force_near_author_paper else "")).strip().upper()

        entry = by_sid.get(sid)
        if entry is None:
            entry = {
                "source_id": sid,
                "split": split_name,
                "source_problem": ex_p,
                "source_answer": ex_a,
                "ref_solution": ex_s if ex_s else None,
                "ref_solution_verified": bool(ex_s),
                "ref_solution_source": "j001_attached_verified" if ex_s else "missing",
                "homeworks": [],
            }
            by_sid[sid] = entry
        entry["homeworks"].append({
            "homework_id": vid,
            "problem": hw_p,
            "answer": hw_a,
            "solution": hw_s,
            "grade_label": lbl,
            "source_type": st,
            "origin": orig,
            "force_near_author_paper": bool(force_near_author_paper),
        })

    rows = [by_sid[k] for k in sorted(by_sid.keys())]
    if limit_problems is not None and int(limit_problems) > 0:
        rows = rows[: int(limit_problems)]
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="J-002 item 42 old-homework near/far unpicked eval CLI")
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--split", choices=("train", "dev"), required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--judge-labels", type=Path, default=None)
    ap.add_argument("--force-near-author-paper", action="store_true")
    ap.add_argument("--limit-problems", type=int, default=None)
    ap.add_argument("--teacher-base-url", type=str, required=True)
    ap.add_argument("--student-base-url", type=str, required=True)
    ap.add_argument("--judge-base-url", type=str, required=True)
    ap.add_argument("--teacher-model", type=str, default=TEACHER_MODEL_NAME)
    ap.add_argument("--student-model", type=str, default=STUDENT_MODEL_NAME)
    ap.add_argument("--judge-model", type=str, default=JUDGE_MODEL_NAME)
    ap.add_argument("--bootstrap-samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    rows = load_j001_old_hw_rows(
        args.records,
        split_name=args.split,
        judge_labels_path=args.judge_labels,
        force_near_author_paper=args.force_near_author_paper,
        limit_problems=args.limit_problems,
    )
    if not rows:
        raise RuntimeError(f"NO_ELIGIBLE_ROWS loaded from {args.records}")

    teacher_backend = OpenAIChatBackend(base_url=args.teacher_base_url, model=args.teacher_model)
    student_backend = OpenAIChatBackend(base_url=args.student_base_url, model=args.student_model)
    judge_backend = OpenAIChatBackend(base_url=args.judge_base_url, model=args.judge_model)
    grader = HybridMathGrader(judge_backend=judge_backend)
    summary = asyncio.run(
        run_old_hw_unpicked_eval(
            problem_rows=rows,
            split_name=args.split,
            run_dir=args.run_dir,
            teacher_backend=teacher_backend,
            student_backend=student_backend,
            grader=grader,
            count_tokens_fn=simple_whitespace_token_counter,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
    )
    print(f"status: {summary['status']}")
    print(f"rc: {summary['rc']}")
    print(f"split: {summary['split']}")
    print(f"dtype: {DTYPE}")
    print(f"calls: {summary['total_calls']}")
    print(f"failures: {summary['total_failures']}")
    print(f"problems_total: {summary['problems_total']}")
    print(f"elapsed_s: {summary['elapsed_s']}")
    for r in summary["rows"]:
        b = "NA" if r["base_acc"] is None else f"{r['base_acc']*100:.2f}%"
        e = "NA" if r["expl_mean8_acc"] is None else f"{r['expl_mean8_acc']*100:.2f}%"
        d = "NA" if r["delta_pp"] is None else f"{r['delta_pp']:+.2f}pp"
        ci = r["ci95_pp"]
        cs = "NA" if ci["ci_low_pp"] is None else f"[{ci['ci_low_pp']:+.2f},{ci['ci_high_pp']:+.2f}]"
        print(f"row_{r['cell']}: n_prob={r['n_problems']} n_hw={r['n_homeworks']} base={b} expl8={e} delta={d} ci95={cs} note={r['note']}")
    print(f"excluded_E: {summary['excluded_homeworks'].get('irrelevant_E', 0)}")
    print(f"excluded_unjudged: {summary['excluded_homeworks'].get('unjudged', 0)}")
    return int(summary["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
