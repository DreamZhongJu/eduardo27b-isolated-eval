"""Formal CLI entrypoint for T-092: inventory, calibrate, screen, test-tag (hard-gated)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from t092_homework_screen.t092_client import JudgeRunner, MockJudgeClient, VLLMChatClient, default_answer_equiv
from t092_homework_screen.t092_core import (
    CALIB_DENOM,
    CALIB_MIN_PASS,
    JUDGE_PROMPT_V0,
    SecurityBoundaryError,
    assert_not_test_path,
    format_machine_summary,
    parse_variants_field,
    read_jsonl,
    write_json_0600,
)
from t092_homework_screen.t092_inventory import run_inventory
from t092_homework_screen.t092_pipeline import (
    assert_test_tag_gate,
    build_mismatch_pairs,
    run_calibration,
    run_screening,
)


def _load_records(path: Path) -> List[Dict[str, Any]]:
    assert_not_test_path(path)
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return [dict(r) for r in obj]
        raise ValueError("json_records_must_be_list")
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        schema_names = pq.read_schema(str(path)).names
        if "extra_info" not in schema_names:
            raise ValueError("missing_extra_info_column_in_parquet")
        tbl = pq.read_table(str(path), columns=["extra_info"])
        out: List[Dict[str, Any]] = []
        for item in tbl.to_pylist():
            ei = item.get("extra_info") if isinstance(item, dict) else None
            if isinstance(ei, str):
                ei = json.loads(ei)
            if not isinstance(ei, dict):
                raise ValueError("extra_info_row_not_mapping")
            r = ei
            sid = str(r.get("source_id") or r.get("problem_id") or "")
            ex = str(r.get("problem") or r.get("source_problem") or "")
            ex_sol = str(r.get("ref_solution") or r.get("solution") or "")
            ex_ans = r.get("answer") or r.get("source_answer")
            for v in parse_variants_field(r.get("variants")):
                # Explicitly strip all student score keys; keep only allowed fields.
                out.append(
                    {
                        "source_id": sid,
                        "variant_id": str(v.get("variant_id") or ""),
                        "example": ex,
                        "example_solution": ex_sol,
                        "example_answer": ex_ans,
                        "homework": str(v.get("problem") or ""),
                        "homework_solution": str(v.get("solution") or v.get("ref_solution") or ""),
                        "homework_answer": v.get("answer"),
                        "origin": v.get("origin") or v.get("source") or v.get("generation_tier"),
                        "ladder_rank": v.get("ladder_rank"),
                        "difficulty": v.get("difficulty") or v.get("difficulty_tier"),
                    }
                )
        return out
    raise ValueError(f"unsupported_records_format:{path.suffix}")


def _load_id_set(path: Optional[Path], *, required: bool = False) -> Set[str]:
    """Load one or more comma-separated ID files strictly (missing/empty fails when required!)."""
    if path is None:
        if required:
            raise SecurityBoundaryError("required_exclude_sids_missing")
        return set()
    raw_parts = [p.strip() for p in str(path).split(",") if p.strip()]
    if not raw_parts:
        if required:
            raise SecurityBoundaryError("required_exclude_sids_empty")
        return set()
    out: Set[str] = set()
    for part in raw_parts:
        p = Path(part)
        assert_not_test_path(p)
        if not p.exists():
            raise FileNotFoundError(f"id_set_file_missing:{p}")
        if p.suffix.lower() == ".jsonl":
            for r in read_jsonl(p):
                sid = str(r.get("source_id") or r.get("problem_id") or "").strip()
                if sid:
                    out.add(sid)
        elif p.suffix.lower() == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, str):
                        if item.strip():
                            out.add(item.strip())
                    elif isinstance(item, dict):
                        sid = str(item.get("source_id") or item.get("problem_id") or "").strip()
                        if sid:
                            out.add(sid)
            else:
                raise ValueError(f"id_set_json_must_be_list:{p}")
        else:
            raise ValueError(f"unsupported_id_set_format:{p.suffix}")
    if required and not out:
        raise SecurityBoundaryError("required_exclude_sids_loaded_empty")
    return out


def _load_ref_solutions(path: Optional[Path]) -> Dict[str, str]:
    if path is None or not path.exists():
        return {}
    assert_not_test_path(path)
    out: Dict[str, str] = {}
    for r in read_jsonl(path):
        sid = str(r.get("source_id") or r.get("problem_id") or "").strip()
        if not sid:
            continue
        payload = r.get("_solution_payload") if isinstance(r.get("_solution_payload"), dict) else {}
        sol = str(r.get("ref_solution") or payload.get("ground_truth_solution") or r.get("selected_solution") or r.get("solution") or "").strip()
        if r.get("verified") is True and sol:
            out[sid] = sol
    return out


def _load_author_lookup(path: Optional[Path]) -> Dict[str, str]:
    if path is None or not path.exists():
        return {}
    assert_not_test_path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v.get("transfer_problem") or "") for k, v in data.items() if isinstance(v, dict)}


def _load_origin_map(path: Optional[Path]) -> Dict[Tuple[str, str], str]:
    if path is None or not path.exists():
        return {}
    assert_not_test_path(path)
    out: Dict[Tuple[str, str], str] = {}
    for r in read_jsonl(path):
        sid = str(r.get("source_id") or "")
        for v in r.get("variants") or []:
            if isinstance(v, dict) and v.get("origin"):
                out[(sid, str(v.get("variant_id") or ""))] = str(v["origin"])
    return out


def _make_judge(args: argparse.Namespace) -> JudgeRunner:
    if args.mock_mode:
        if args.mock_mode == "calib_pass":
            def _script(prompt: str, seed: Optional[int], idx: int) -> str:
                # Deterministic mock: author pairs -> A, mismatch pairs -> E
                if "MISMATCH_TAG" in prompt:
                    return '1. Diff concept.\n{"label":"E","failing_step":"different concept","copy_works":false}'
                if "CHANGED_TAG" in prompt:
                    return '1. Step 1.\n2. Step 2 new.\n{"label":"C","failing_step":"step 2 requires a new equation","copy_works":false}'
                return '1. Step 1.\n2. Matches.\n{"label":"A","failing_step":"","copy_works":true}'
        elif args.mock_mode == "calib_fail":
            def _script(prompt: str, seed: Optional[int], idx: int) -> str:
                return '1. Same.\n{"label":"A","failing_step":"","copy_works":true}'
        elif args.mock_mode == "screen_mix":
            def _script(prompt: str, seed: Optional[int], idx: int) -> str:
                if "DIFF_METHOD" in prompt:
                    return '1. New method.\n{"label":"D","failing_step":"method does not apply","copy_works":false}'
                if "CHANGED_KEY" in prompt:
                    return '1. Key step changed.\n{"label":"C","failing_step":"must set up new ratio","copy_works":false}'
                if "UNRELATED" in prompt:
                    return '1. Unrelated.\n{"label":"E","failing_step":"no shared concept","copy_works":false}'
                return '1. Same.\n{"label":"A","failing_step":"","copy_works":true}'
        else:
            raise ValueError(f"unknown_mock_mode:{args.mock_mode}")
        return JudgeRunner(MockJudgeClient(_script))

    urls = [u.strip() for u in str(args.vllm_urls or "").split(",") if u.strip()]
    if not urls:
        raise ValueError("vllm_urls_required_without_mock_mode")
    client = VLLMChatClient(urls, model=args.model, enable_thinking=False)
    return JudgeRunner(client.complete, concurrency=max(1, min(3, int(args.vote_concurrency))))


def _make_solver(args: argparse.Namespace):
    if getattr(args, "mock_solver", None):
        mode = str(args.mock_solver)
        if mode == "verified":
            return lambda _p: "Step 1: Set up the equation from the problem. Step 2: Solve for the unknown cleanly. Final answer: \\boxed{5}."
        if mode == "unverified":
            return lambda _p: "Step 1: Compute the wrong sum to get the value. Final answer: \\boxed{999}."
        if mode == "answer_only":
            return lambda _p: "\\boxed{5}"
        raise ValueError(f"unknown_mock_solver:{mode}")
    urls = [u.strip() for u in str(getattr(args, "solver_vllm_urls", "") or "").split(",") if u.strip()]
    if not urls:
        return None
    client = VLLMChatClient(
        urls,
        model=str(getattr(args, "solver_model", None) or args.model),
        max_tokens=int(getattr(args, "solver_max_tokens", 2048)),
        enable_thinking=bool(getattr(args, "solver_enable_thinking", False)),
    )
    return lambda prompt: client.complete(prompt)


def _cmd_inventory(args: argparse.Namespace) -> int:
    res = run_inventory(
        base_dir=Path(args.base_dir) if args.base_dir else None,
        shm_dir=Path(args.shm_dir) if args.shm_dir else None,
        train_path=Path(args.train_path) if args.train_path else None,
        val_path=Path(args.val_path) if args.val_path else None,
        t065_ref_path=Path(args.t065_ref_path) if args.t065_ref_path else None,
        dev_ref_path=Path(args.dev_ref_path) if args.dev_ref_path else None,
        author_lookup_path=Path(args.author_lookup_path) if args.author_lookup_path else None,
        t023_measured_path=Path(args.t023_measured_path) if args.t023_measured_path else None,
        dev500_ids_path=Path(args.dev500_ids_path) if args.dev500_ids_path else None,
        check_imports=bool(args.check_imports),
    )
    if args.out_json:
        out_p = Path(args.out_json)
        assert_not_test_path(out_p)
        write_json_0600(out_p, res, allow_overwrite=args.allow_overwrite)
    print(format_machine_summary(res))
    return int(res["rc"])


def _cmd_calibrate(args: argparse.Namespace) -> int:
    author_pairs = _load_records(Path(args.author_pairs))
    if args.mismatch_pairs:
        mismatch_pairs = _load_records(Path(args.mismatch_pairs))
    else:
        mismatch_pairs = build_mismatch_pairs(author_pairs, seed=args.seed)
    old_changed = _load_records(Path(args.old_changed_pairs)) if args.old_changed_pairs else None
    prompt_tpl = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else JUDGE_PROMPT_V0
    judge = _make_judge(args)
    solver_fn = _make_solver(args)
    verify_fn = None if (args.mock_mode or args.allow_fallback_equiv) else (lambda s, g: default_answer_equiv(s, g, require_math_verify=True))
    res = run_calibration(
        author_pairs=author_pairs,
        mismatch_pairs=mismatch_pairs,
        judge=judge,
        run_dir=Path(args.run_dir),
        prompt_template=prompt_tpl,
        prompt_version=args.prompt_version,
        prompt_revision=args.prompt_revision,
        expected_denom=args.expected_denom,
        min_pass=args.min_pass,
        old_changed_pairs=old_changed,
        solver_fn=solver_fn,
        verify_fn=verify_fn,
        concurrency=max(1, int(args.concurrency)),
        num_gpus=args.num_gpus,
        max_wall_seconds=args.max_wall_seconds,
        smoke=args.smoke,
        is_mock=bool(args.mock_mode),
        history_file=Path(args.history_file) if args.history_file else None,
        allow_overwrite=args.allow_overwrite,
    )
    print(format_machine_summary(res))
    return int(res["rc"])


def _cmd_screen(args: argparse.Namespace) -> int:
    records = _load_records(Path(args.records))
    ref_map = _load_ref_solutions(Path(args.ref_solutions)) if args.ref_solutions else {}
    if ref_map:
        for r in records:
            if not str(r.get("example_solution") or "").strip():
                sid = str(r.get("source_id") or "")
                if sid in ref_map:
                    r["example_solution"] = ref_map[sid]
    prompt_tpl = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else JUDGE_PROMPT_V0
    judge = _make_judge(args)
    solver_fn = _make_solver(args)
    verify_fn = None if (args.mock_mode or args.allow_fallback_equiv) else (lambda s, g: default_answer_equiv(s, g, require_math_verify=True))
    if str(args.split).strip().lower() == "train" and not args.exclude_sids and not args.allow_empty_exclude:
        raise SecurityBoundaryError("train_screen_requires_exclude_sids")
    excl_required = (str(args.split).strip().lower() == "train" and not args.allow_empty_exclude)
    excl_sids = _load_id_set(Path(args.exclude_sids) if args.exclude_sids else None, required=excl_required)
    t065_sids = _load_id_set(Path(args.t065_ref_sids), required=False) if args.t065_ref_sids else (set(ref_map) if ref_map else None)
    res = run_screening(
        split=args.split,
        records=records,
        judge=judge,
        run_dir=Path(args.run_dir),
        calib_lock_path=Path(args.calib_lock),
        prompt_template=prompt_tpl,
        prompt_version=args.prompt_version,
        author_transfer_by_sid=_load_author_lookup(Path(args.author_lookup)) if args.author_lookup else None,
        origin_map=_load_origin_map(Path(args.t023_measured)) if args.t023_measured else None,
        exclude_sids=excl_sids,
        t065_ref_sids=t065_sids,
        solver_fn=solver_fn,
        verify_fn=verify_fn,
        resume=args.resume,
        concurrency=max(1, int(args.concurrency)),
        num_gpus=args.num_gpus,
        max_wall_seconds=args.max_wall_seconds,
        smoke=args.smoke,
        is_mock=bool(args.mock_mode),
        allow_mock_calib=bool(args.allow_mock_calib),
        allow_overwrite=args.allow_overwrite,
    )
    print(format_machine_summary(res))
    return int(res["rc"])


def _cmd_test_tag(args: argparse.Namespace) -> int:
    assert_test_tag_gate(
        freeze_manifest_path=Path(args.freeze_manifest) if args.freeze_manifest else None,
        dual_review_approved=bool(args.dual_review_approved),
        owner_approved_test_tag=bool(args.owner_approved_test_tag),
    )
    # Gate passed, but Stage 0 does not run test tagging.
    print(format_machine_summary({"status": "T092_TEST_TAG_NOT_IMPLEMENTED_IN_STAGE0", "rc": 3, "calls": 0, "failures": 0}))
    return 3


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="t092_cli", description="T-092 homework similarity screening CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_inv = sub.add_parser("inventory", help="Read-only 0-GPU asset inventory")
    for flag in ("--base-dir", "--shm-dir", "--train-path", "--val-path", "--t065-ref-path", "--dev-ref-path", "--author-lookup-path", "--t023-measured-path", "--dev500-ids-path", "--out-json"):
        p_inv.add_argument(flag, default=None)
    p_inv.add_argument("--check-imports", action="store_true")
    p_inv.add_argument("--allow-overwrite", action="store_true")

    p_cal = sub.add_parser("calibrate", help="Run Qwen4 calibration on author + deranged mismatch pairs")
    p_cal.add_argument("--author-pairs", required=True)
    p_cal.add_argument("--mismatch-pairs", default=None)
    p_cal.add_argument("--old-changed-pairs", default=None)
    p_cal.add_argument("--run-dir", required=True)
    p_cal.add_argument("--prompt-file", default=None)
    p_cal.add_argument("--prompt-version", default="v0")
    p_cal.add_argument("--prompt-revision", type=int, default=0)
    p_cal.add_argument("--expected-denom", type=int, default=CALIB_DENOM)
    p_cal.add_argument("--min-pass", type=int, default=CALIB_MIN_PASS)
    p_cal.add_argument("--seed", type=int, default=42)
    p_cal.add_argument("--vllm-urls", default="")
    p_cal.add_argument("--model", default="qwen4-35b-a3b")
    p_cal.add_argument("--mock-mode", default=None)
    p_cal.add_argument("--solver-vllm-urls", default="")
    p_cal.add_argument("--solver-model", default=None)
    p_cal.add_argument("--solver-max-tokens", type=int, default=2048)
    p_cal.add_argument("--solver-enable-thinking", action="store_true")
    p_cal.add_argument("--mock-solver", default=None)
    p_cal.add_argument("--concurrency", type=int, default=1)
    p_cal.add_argument("--vote-concurrency", type=int, default=1)
    p_cal.add_argument("--num-gpus", type=int, default=0)
    p_cal.add_argument("--max-wall-seconds", type=int, default=3600)
    p_cal.add_argument("--smoke", action="store_true")
    p_cal.add_argument("--history-file", default=None)
    p_cal.add_argument("--allow-fallback-equiv", action="store_true")
    p_cal.add_argument("--allow-overwrite", action="store_true")

    p_scr = sub.add_parser("screen", help="Screen train or dev self-built homework items")
    p_scr.add_argument("--split", required=True)
    p_scr.add_argument("--records", required=True)
    p_scr.add_argument("--run-dir", required=True)
    p_scr.add_argument("--calib-lock", required=True)
    p_scr.add_argument("--ref-solutions", default=None)
    p_scr.add_argument("--author-lookup", default=None)
    p_scr.add_argument("--t023-measured", default=None)
    p_scr.add_argument("--exclude-sids", default=None)
    p_scr.add_argument("--t065-ref-sids", default=None)
    p_scr.add_argument("--prompt-file", default=None)
    p_scr.add_argument("--prompt-version", default="v0")
    p_scr.add_argument("--vllm-urls", default="")
    p_scr.add_argument("--model", default="qwen4-35b-a3b")
    p_scr.add_argument("--mock-mode", default=None)
    p_scr.add_argument("--solver-vllm-urls", default="")
    p_scr.add_argument("--solver-model", default=None)
    p_scr.add_argument("--solver-max-tokens", type=int, default=2048)
    p_scr.add_argument("--solver-enable-thinking", action="store_true")
    p_scr.add_argument("--mock-solver", default=None)
    p_scr.add_argument("--concurrency", type=int, default=1)
    p_scr.add_argument("--vote-concurrency", type=int, default=1)
    p_scr.add_argument("--resume", action="store_true")
    p_scr.add_argument("--num-gpus", type=int, default=0)
    p_scr.add_argument("--max-wall-seconds", type=int, default=10800)
    p_scr.add_argument("--smoke", action="store_true")
    p_scr.add_argument("--allow-mock-calib", action="store_true")
    p_scr.add_argument("--allow-empty-exclude", action="store_true")
    p_scr.add_argument("--allow-fallback-equiv", action="store_true")
    p_scr.add_argument("--allow-overwrite", action="store_true")

    p_tst = sub.add_parser("test-tag", help="Hard-gated test similarity tag stub (blocked in Stage 0)")
    p_tst.add_argument("--freeze-manifest", default=None)
    p_tst.add_argument("--dual-review-approved", action="store_true")
    p_tst.add_argument("--owner-approved-test-tag", action="store_true")

    p_exp = sub.add_parser("export-j002", help="Export validated J-002 (t093_error_explanation) handoff JSONL")
    p_exp.add_argument("--split", required=True)
    p_exp.add_argument("--screen-manifest", required=True)
    p_exp.add_argument("--screen-summary", required=True)
    p_exp.add_argument("--records", required=True)
    p_exp.add_argument("--out-jsonl", required=True)
    p_exp.add_argument("--t065-ref-solutions", default=None)
    p_exp.add_argument("--t023-measured", default=None)
    p_exp.add_argument("--exclude-sids", default=None)
    p_exp.add_argument("--allow-below-min", action="store_true")
    p_exp.add_argument("--allow-overwrite", action="store_true")

    p_prep = sub.add_parser("prepare-calib", help="Assemble non-test dev author calibration pairs (no student scores)")
    p_prep.add_argument("--val-path", required=True)
    p_prep.add_argument("--dev-ref-path", required=True)
    p_prep.add_argument("--author-lookup", required=True)
    p_prep.add_argument("--out-dir", required=True)
    p_prep.add_argument("--smoke-count", type=int, default=4)
    p_prep.add_argument("--solver-vllm-urls", default="")
    p_prep.add_argument("--solver-model", default="qwen3.6-27b")
    p_prep.add_argument("--solver-max-tokens", type=int, default=2048)
    p_prep.add_argument("--solver-enable-thinking", action="store_true")
    p_prep.add_argument("--mock-solver", default=None)
    p_prep.add_argument("--allow-fallback-equiv", action="store_true")
    p_prep.add_argument("--allow-overwrite", action="store_true")

    p_pa = sub.add_parser("prepare-all", help="Build score-stripped base JSONLs and deduplicated solve queue")
    p_pa.add_argument("--val-path", required=True)
    p_pa.add_argument("--dev-ref-path", required=True)
    p_pa.add_argument("--author-lookup", required=True)
    p_pa.add_argument("--train-path", required=True)
    p_pa.add_argument("--t065-ref-path", required=True)
    p_pa.add_argument("--t023-measured", required=True)
    p_pa.add_argument("--dev500-ids", required=True)
    p_pa.add_argument("--out-dir", required=True)
    p_pa.add_argument("--allow-overwrite", action="store_true")

    p_bs = sub.add_parser("batch-solve", help="Concurrently solve queued items and verify with math-verify 0.8.0")
    p_bs.add_argument("--queue", required=True)
    p_bs.add_argument("--out-jsonl", required=True)
    p_bs.add_argument("--summary-json", required=True)
    p_bs.add_argument("--solver-vllm-urls", default="")
    p_bs.add_argument("--solver-model", default="qwen3.6-27b")
    p_bs.add_argument("--solver-max-tokens", type=int, default=2048)
    p_bs.add_argument("--solver-enable-thinking", action="store_true")
    p_bs.add_argument("--mock-solver", default=None)
    p_bs.add_argument("--concurrency", type=int, default=32)
    p_bs.add_argument("--max-wall-seconds", type=int, default=10800)
    p_bs.add_argument("--resume", action="store_true")
    p_bs.add_argument("--allow-fallback-equiv", action="store_true")

    p_at = sub.add_parser("attach-solved", help="Attach verified supplemented solutions to base JSONL")
    p_at.add_argument("--in-jsonl", required=True)
    p_at.add_argument("--solved-jsonl", required=True)
    p_at.add_argument("--out-jsonl", required=True)
    p_at.add_argument("--allow-overwrite", action="store_true")

    p_t1 = sub.add_parser("gen-table1", help="Render Section 6 Table 1 markdown from summary JSONs")
    p_t1.add_argument("--calib-summary", required=True)
    p_t1.add_argument("--dev-summary", required=True)
    p_t1.add_argument("--train-summary", required=True)
    p_t1.add_argument("--out-md", required=True)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "inventory":
            return _cmd_inventory(args)
        if args.cmd == "calibrate":
            return _cmd_calibrate(args)
        if args.cmd == "screen":
            return _cmd_screen(args)
        if args.cmd == "test-tag":
            return _cmd_test_tag(args)
        if args.cmd == "prepare-all":
            from t092_homework_screen.t092_supplement import build_solve_queue_and_base_records
            res = build_solve_queue_and_base_records(
                val_path=Path(args.val_path),
                dev_ref_path=Path(args.dev_ref_path),
                author_lookup_path=Path(args.author_lookup),
                train_path=Path(args.train_path),
                t065_ref_path=Path(args.t065_ref_path),
                t023_measured_path=Path(args.t023_measured),
                dev500_ids_path=Path(args.dev500_ids),
                out_dir=Path(args.out_dir),
                allow_overwrite=bool(args.allow_overwrite),
            )
            print(format_machine_summary(res))
            return int(res["rc"])
        if args.cmd == "batch-solve":
            from t092_homework_screen.t092_supplement import run_batch_solve
            solver_fn = _make_solver(args)
            if solver_fn is None:
                raise ValueError("solver_vllm_urls_or_mock_solver_required")
            verify_fn = None if (args.mock_solver or args.allow_fallback_equiv) else (lambda s, g: default_answer_equiv(s, g, require_math_verify=True))
            res = run_batch_solve(
                queue_path=Path(args.queue),
                out_path=Path(args.out_jsonl),
                summary_path=Path(args.summary_json),
                solver_fn=solver_fn,
                verify_fn=verify_fn,
                concurrency=max(1, int(args.concurrency)),
                max_wall_seconds=int(args.max_wall_seconds),
                resume=bool(args.resume),
            )
            print(format_machine_summary(res))
            return int(res["rc"])
        if args.cmd == "attach-solved":
            from t092_homework_screen.t092_supplement import attach_solved_solutions
            res = attach_solved_solutions(
                in_jsonl=Path(args.in_jsonl),
                solved_jsonl=Path(args.solved_jsonl),
                out_jsonl=Path(args.out_jsonl),
                allow_overwrite=bool(args.allow_overwrite),
            )
            print(format_machine_summary(res))
            return int(res["rc"])
        if args.cmd == "gen-table1":
            from t092_homework_screen.t092_supplement import render_table1_markdown
            cs = json.loads(Path(args.calib_summary).read_text(encoding="utf-8"))
            ds = json.loads(Path(args.dev_summary).read_text(encoding="utf-8"))
            ts = json.loads(Path(args.train_summary).read_text(encoding="utf-8"))
            md = render_table1_markdown(calib_summary=cs, dev_summary=ds, train_summary=ts)
            out_p = Path(args.out_md)
            assert_not_test_path(out_p)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(md, encoding="utf-8")
            print(format_machine_summary({"status": "T092_TABLE1_OK", "rc": 0, "calls": 0, "failures": 0}))
            return 0
        if args.cmd == "prepare-calib":
            from t092_homework_screen.t092_prepare import prepare_calibration_inputs
            solver_fn = _make_solver(args)
            verify_fn = None if (args.mock_solver or args.allow_fallback_equiv) else (lambda s, g: default_answer_equiv(s, g, require_math_verify=True))
            res = prepare_calibration_inputs(
                val_path=Path(args.val_path),
                dev_ref_path=Path(args.dev_ref_path),
                author_lookup_path=Path(args.author_lookup),
                out_dir=Path(args.out_dir),
                smoke_count=args.smoke_count,
                solver_fn=solver_fn,
                verify_fn=verify_fn,
                allow_overwrite=bool(args.allow_overwrite),
            )
            print(format_machine_summary(res))
            return int(res["rc"])
        if args.cmd == "export-j002":
            from t092_homework_screen.t092_pipeline import export_j002_manifest
            ref_map = _load_ref_solutions(Path(args.t065_ref_solutions)) if args.t065_ref_solutions else {}
            excl_sids = _load_id_set(Path(args.exclude_sids), required=False) if args.exclude_sids else None
            origin_map = _load_origin_map(Path(args.t023_measured)) if args.t023_measured else None
            res = export_j002_manifest(
                split=args.split,
                screen_manifest_path=Path(args.screen_manifest),
                screen_summary_path=Path(args.screen_summary),
                records=_load_records(Path(args.records)),
                out_jsonl_path=Path(args.out_jsonl),
                t065_ref_map=ref_map,
                origin_map=origin_map,
                exclude_sids=excl_sids,
                enforce_min_threshold=not bool(args.allow_below_min),
                allow_overwrite=bool(args.allow_overwrite),
            )
            print(format_machine_summary(res))
            return int(res["rc"])
    except SecurityBoundaryError as exc:
        print(format_machine_summary({"status": "T092_SECURITY_BLOCKED", "rc": 4, "calls": 0, "failures": 1, "reason": str(exc)}))
        return 4
    except Exception as exc:
        print(format_machine_summary({"status": "T092_ERROR", "rc": 5, "calls": 0, "failures": 1, "error_type": type(exc).__name__, "reason": str(exc)[:160]}))
        return 5
    return 1


if __name__ == "__main__":
    sys.exit(main())
