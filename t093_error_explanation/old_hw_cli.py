"""CLI entrypoint for item 42/51 old-homework Near/Far unpicked evaluation.

Live mode requires --teacher-url, --student-url, --judge-url, and --tokenizer-path:
  - Uses real async `llm_judge_fn` wired to `OpenAIChatBackend` (exact cli.py pattern).
  - Uses real HF `AutoTokenizer.from_pretrained(..., trust_remote_code=False)` + `make_hf_token_counter`.
  - Cleanly closes all async HTTP backends in `finally`.
CPU tests may explicitly pass `--synthetic-backend`.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

from .cli import _SyntheticStudentBackend, _SyntheticTeacherBackend, _synthetic_rule_verify
from .clients import EQUIV_JUDGE_JSON_SCHEMA, OpenAIChatBackend, make_hf_token_counter, simple_whitespace_token_counter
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
    verified_refs_path: Optional[Path] = None,
    force_near_author_paper: bool = False,
    limit_problems: Optional[int] = None,
) -> list[dict[str, Any]]:
    verified_ref_sids: set[str] = set()
    if verified_refs_path is not None:
        if not verified_refs_path.is_file():
            raise FileNotFoundError(f"missing verified_refs_path: {verified_refs_path}")
        for vr in _read_jsonl(verified_refs_path):
            vsid = str(vr.get("source_id") or "").strip()
            if vsid and vr.get("verified") is True and str(vr.get("ref_solution") or vr.get("ref_solution_visible") or "").strip():
                verified_ref_sids.add(vsid)
    lbl_map: dict[tuple[str, str], str] = {}
    if judge_labels_path is not None:
        if not judge_labels_path.is_file():
            raise FileNotFoundError(f"missing judge_labels_path: {judge_labels_path}")
        for jr in _read_jsonl(judge_labels_path):
            sid = str(jr.get("source_id") or "").strip()
            vid = str(jr.get("variant_id") or jr.get("homework_id") or "").strip()
            lbl = str(jr.get("final_label") or jr.get("grade_label") or jr.get("label") or "").strip().upper()
            if not sid or not vid or not lbl:
                raise ValueError(f"incomplete judge label row: source_id={sid!r} vid={vid!r} label={lbl!r}")
            lbl_map[(sid, vid)] = lbl

    raw_rows = _read_jsonl(records_path)
    by_sid: dict[str, dict[str, Any]] = {}
    seen_hw: dict[str, set[str]] = defaultdict(set)
    for idx, r in enumerate(raw_rows):
        sid = str(r.get("source_id") or "").strip()
        if not sid:
            raise ValueError(f"row {idx}: missing required source_id")
        assert_not_test_set_path(sid)
        row_sp_raw = r.get("split")
        if row_sp_raw is not None and str(row_sp_raw).strip().lower() != split_name:
            raise ValueError(f"row {idx} ({sid}): split={row_sp_raw!r} != expected {split_name!r}")
        ex_p = str(r.get("example") or "").strip()
        ex_a = str(r.get("example_answer") or "").strip()
        ex_s = str(r.get("example_solution") or "").strip()
        hw_p = str(r.get("homework") or "").strip()
        hw_a = str(r.get("homework_answer") or "").strip()
        hw_s = str(r.get("homework_solution") or "").strip()
        if not ex_p or not ex_a or not hw_p or not hw_a:
            raise ValueError(f"row {idx} ({sid}): missing required example/homework problem or answer")
        vid = str(r.get("variant_id") or r.get("homework_sid") or r.get("pair_id") or "").strip()
        if not vid:
            raise ValueError(f"row {idx} ({sid}): missing variant_id/homework_sid/pair_id")
        if vid in seen_hw[sid]:
            raise ValueError(f"row {idx} ({sid}): duplicate homework id {vid!r}")
        seen_hw[sid].add(vid)

        orig = str(r.get("origin") or ("author_paper" if force_near_author_paper else "")).strip().lower()
        st = "author_paper" if (force_near_author_paper or "paper" in orig or "author" in orig) else "self_built"
        _pre_toks = ("PREFILTER_DROPPED", "PREFILTER_AB", "PREFILTER", "RULE_AB")
        row_lbl_up = str(r.get("grade_label") or r.get("judge_label") or r.get("final_label") or r.get("label") or ("A" if force_near_author_paper else "")).strip().upper()
        ext_lbl_up = str(lbl_map.get((sid, vid)) or "").strip().upper()
        if row_lbl_up in _pre_toks and ext_lbl_up and ext_lbl_up not in _pre_toks:
            raise ValueError(f"row {idx} ({sid}/{vid}): prefilter label {row_lbl_up!r} conflicts with external judge label {ext_lbl_up!r}")
        raw_lbl_up = ext_lbl_up or row_lbl_up
        prefilter_hit = bool(
            r.get("prefilter_hit") is True
            or str(r.get("label_source") or "").strip().lower() == "prefilter"
            or row_lbl_up in _pre_toks
            or raw_lbl_up in _pre_toks
        )
        lbl = raw_lbl_up

        entry = by_sid.get(sid)
        if entry is None:
            entry = {
                "source_id": sid, "split": split_name,
                "source_problem": ex_p, "source_answer": ex_a,
                "ref_solution": ex_s if ex_s else None,
                "ref_solution_verified": bool(
                    ex_s and (
                        r.get("example_solution_verified") is True
                        or r.get("ref_solution_verified") is True
                        or bool(str(r.get("example_solution_key") or "").strip())
                        or sid in verified_ref_sids
                        or force_near_author_paper
                    )
                ),
                "ref_solution_source": (
                    "t065_verified_refs" if (ex_s and sid in verified_ref_sids)
                    else ("j001_attached_verified" if (ex_s and (r.get("example_solution_verified") is True or r.get("ref_solution_verified") is True or bool(str(r.get("example_solution_key") or "").strip()) or force_near_author_paper)) else "missing")
                ),
                "homeworks": [],
            }
            by_sid[sid] = entry
        entry["homeworks"].append({
            "homework_id": vid, "problem": hw_p, "answer": hw_a, "solution": hw_s,
            "grade_label": lbl, "prefilter_hit": prefilter_hit,
            "source_type": st, "origin": orig,
            "force_near_author_paper": bool(force_near_author_paper),
        })

    rows = [by_sid[k] for k in sorted(by_sid.keys())]
    if limit_problems is not None and int(limit_problems) > 0:
        rows = rows[: int(limit_problems)]
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="J-002 item 42/51 old-homework near/far unpicked eval CLI")
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--split", choices=("train", "dev"), required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--judge-labels", type=Path, default=None)
    ap.add_argument("--reuse-example-teacher-dir", type=Path, default=None)
    ap.add_argument("--verified-refs-jsonl", type=Path, default=None)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--deadline-epoch", type=int, default=None)
    ap.add_argument("--judge-use-completions", action="store_true")
    ap.add_argument("--judge-structured-retry", action="store_true")
    ap.add_argument("--cap-mode", choices=("default",), default="default")
    ap.add_argument("--teacher-length-hint", action="store_true")
    ap.add_argument("--force-near-author-paper", action="store_true")
    ap.add_argument("--limit-problems", type=int, default=None)
    ap.add_argument("--teacher-url", type=str, default=None)
    ap.add_argument("--student-url", type=str, default=None)
    ap.add_argument("--judge-url", type=str, default=None)
    ap.add_argument("--tokenizer-path", type=Path, default=None)
    ap.add_argument("--teacher-model", type=str, default=TEACHER_MODEL_NAME)
    ap.add_argument("--student-model", type=str, default=STUDENT_MODEL_NAME)
    ap.add_argument("--judge-model", type=str, default=JUDGE_MODEL_NAME)
    ap.add_argument("--bootstrap-samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic-backend", action="store_true")
    args = ap.parse_args(argv)

    rows = load_j001_old_hw_rows(
        args.records, split_name=args.split, judge_labels_path=args.judge_labels,
        verified_refs_path=args.verified_refs_jsonl,
        force_near_author_paper=args.force_near_author_paper, limit_problems=args.limit_problems,
    )
    if not rows:
        raise RuntimeError(f"NO_ELIGIBLE_ROWS loaded from {args.records}")

    j_backend: Optional[OpenAIChatBackend] = None
    if args.synthetic_backend:
        t_backend: Any = _SyntheticTeacherBackend(make_first_slot_invalid=True)
        s_backend: Any = _SyntheticStudentBackend()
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
            if args.judge_use_completions:
                return await j_backend.complete_chat_via_completions(
                    messages=msgs, temperature=0.0, top_p=1.0, max_tokens=256, enable_thinking=False,
                )
            res = await j_backend.chat_n(
                messages=msgs, n=1, temperature=0.0, top_p=1.0, max_tokens=256, enable_thinking=False,
            )
            return str(res[0]["content"])

        _llm_judge_retry = None
        if args.judge_use_completions and args.judge_structured_retry:
            async def _llm_judge_retry(msgs: list[dict[str, str]]) -> str:
                return await j_backend.complete_chat_via_completions(
                    messages=msgs, temperature=0.0, top_p=1.0, max_tokens=256,
                    enable_thinking=False, structured_json_schema=EQUIV_JUDGE_JSON_SCHEMA,
                )

        grader = HybridMathGrader(llm_judge_fn=_llm_judge, llm_judge_retry_fn=_llm_judge_retry)

    closables = [b for b in (t_backend, s_backend, j_backend) if hasattr(b, "close")]

    async def _run_and_close() -> dict[str, Any]:
        try:
            return await run_old_hw_unpicked_eval(
                problem_rows=rows, split_name=args.split, run_dir=args.run_dir,
                teacher_backend=t_backend, student_backend=s_backend, grader=grader,
                count_tokens_fn=tok_counter, reuse_example_teacher_dir=args.reuse_example_teacher_dir,
                concurrency=args.concurrency, deadline_epoch=args.deadline_epoch,
                cap_mode=args.cap_mode, enable_length_hint=args.teacher_length_hint,
                bootstrap_samples=args.bootstrap_samples, seed=args.seed,
            )
        finally:
            for c in closables:
                await c.close()

    summary = asyncio.run(_run_and_close())
    print(f"status: {summary['status']}")
    print(f"rc: {summary['rc']}")
    print(f"split: {summary['split']}")
    print(f"dtype: {DTYPE}")
    print(f"calls: {summary['total_calls']}")
    print(f"failures: {summary['total_failures']}")
    print(f"problems_total: {summary['problems_total']}")
    print(f"problems_reused_from_cache: {summary['problems_reused_from_cache']}")
    print(f"elapsed_s: {summary['elapsed_s']}")
    print(f"cap_mode: {summary.get('cap_mode')} length_hint: {summary.get('length_hint_enabled')} loc: {summary.get('hint_sentence_location')} N={summary.get('n_formula')} W={summary.get('w_formula')}")
    _olr = "NA" if summary.get("teacher_over_length_rate") is None else f"{summary['teacher_over_length_rate']*100:.2f}%"
    print(f"teacher_over_len: {summary.get('teacher_slots_over_length')}/{summary.get('teacher_slots_returned_judgeable')}({_olr}) tech_fail={summary.get('teacher_slots_tech_fail')} trigger_fallback_1x={summary.get('trigger_fallback_1x')} median_tok={summary.get('explanation_token_median')} countable={summary.get('countable_explanation_slots')} reasons={summary.get('teacher_invalid_reason_counts')}")
    for r in summary["rows"]:
        b = "NA" if r["base_acc"] is None else f"{r['base_acc']*100:.2f}%"
        e = "NA" if r["expl_mean8_acc"] is None else f"{r['expl_mean8_acc']*100:.2f}%"
        d = "NA" if r["delta_pp"] is None else f"{r['delta_pp']:+.2f}pp"
        ci = r["ci95_pp"]
        cs = "NA" if ci["ci_low_pp"] is None else f"[{ci['ci_low_pp']:+.2f},{ci['ci_high_pp']:+.2f}]"
        fb_r = "NA" if r.get("invalid_fallback_rate") is None else f"{r['invalid_fallback_rate']*100:.2f}%"
        dl = "NA" if r.get("delta_low_pp") is None else f"{r['delta_low_pp']:+.2f}"
        dh = "NA" if r.get("delta_high_pp") is None else f"{r['delta_high_pp']:+.2f}"
        print(f"row_{r['cell']}: exp_p={r['expected_problems']} n_prob={r['n_problems']} n_hw={r['n_homeworks']} all16={r['all_correct_16_problems']} inv_fb={r.get('invalid_fallback_slots',0)}/{r.get('total_teacher_slots',0)}({fb_r}) base_null={r.get('base_null_count',0)}/{r.get('base_actual_attempts',0)} expl_null={r.get('expl_null_count',0)}/{r.get('expl_actual_attempts',0)} inc_hw={r['incomplete_homeworks']} base={b} expl8={e} delta={d} range=[{dl},{dh}]pp ci95={cs} note={r['note']}")
        vo = r.get("valid_only_supplementary") or {}
        if vo.get("n_problems", 0) > 0:
            print(f"supp_valid_only_{r['cell']}: n_prob={vo['n_problems']} n_hw={vo['n_homeworks']} n_valid_slots={vo['n_valid_slots']} base={vo['base_acc']*100:.2f}% valid_only={vo['valid_only_acc']*100:.2f}% delta={vo['delta_pp']:+.2f}pp note={vo['note']}")
    print(f"excluded_E: {summary['excluded_homeworks'].get('irrelevant_E', 0)}")
    print(f"excluded_unjudged: {summary['excluded_homeworks'].get('unjudged', 0)}")
    return int(summary["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
