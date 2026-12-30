"""Read-only CLI entrypoint for J-013 v3 (5-part decomposition + item 217 DiD + leak locator)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .analyzer import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_SEED,
    analyze_j013_group,
    analyze_j013_suite,
    assert_not_test_set_path,
)


def _assert_output_path_free(path: Optional[Path]) -> None:
    if path is None:
        return
    p = Path(path)
    assert_not_test_set_path(p)
    if p.exists() or p.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing {p}")


def _write_json_excl_0600(path: Path, obj: Dict[str, Any]) -> None:
    _assert_output_path_free(path)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _write_jsonl_excl_0600(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    p = Path(path)
    assert_not_test_set_path(p)
    if p.exists() or p.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def _print_footer(
    *,
    status: str,
    rc: int,
    groups_ok: int,
    groups_missing: int,
    groups_incomplete: int,
    leak_confirmed: int,
    leak_suspect: int,
    leak_candidates_written: int,
) -> None:
    print(f"status: {status}")
    print(f"rc: {rc}")
    print("calls: 0")
    print("failures: 0")
    print(f"groups_ok: {groups_ok}")
    print(f"groups_missing: {groups_missing}")
    print(f"groups_incomplete: {groups_incomplete}")
    print(f"leak_confirmed_pairs: {leak_confirmed}")
    print(f"leak_suspect_pairs: {leak_suspect}")
    print(f"leak_candidates_written: {leak_candidates_written}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="J-013 v3 read-only near-transfer analyzer (CPU only, zero LLM)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_one = sub.add_parser("single", help="Analyze one near group")
    sp_one.add_argument("--group-name", required=True)
    sp_one.add_argument("--run-dir", type=Path, required=True)
    sp_one.add_argument("--manifest-jsonl", type=Path, default=None)
    sp_one.add_argument("--judge-ledger-jsonl", type=Path, default=None)
    sp_one.add_argument("--spotcheck-jsonl", type=Path, default=None)
    sp_one.add_argument("--calib-summary-json", type=Path, default=None)
    sp_one.add_argument("--far-run-dir", type=Path, default=None)
    sp_one.add_argument("--cross-hw-dir", type=Path, action="append", default=[])
    sp_one.add_argument("--leak-reviews-jsonl", type=Path, default=None)
    sp_one.add_argument("--out-leak-candidates-jsonl", type=Path, default=None)
    sp_one.add_argument("--is-paper-group", action="store_true")
    sp_one.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    sp_one.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sp_one.add_argument("--strict", action="store_true")
    sp_one.add_argument("--out-json", type=Path, default=None)

    sp_s = sub.add_parser("suite", help="Analyze dev_near51, dev_author89 (+ DiD vs dev_far24), and optional train_near140")
    sp_s.add_argument("--dev-near-dir", type=Path, default=None)
    sp_s.add_argument("--dev-near-manifest", type=Path, default=None)
    sp_s.add_argument("--dev-near-ledger", type=Path, default=None)
    sp_s.add_argument("--dev-author-dir", type=Path, default=None)
    sp_s.add_argument("--dev-author-manifest", type=Path, default=None)
    sp_s.add_argument("--dev-author-ledger", type=Path, default=None)
    sp_s.add_argument("--dev-author-spotcheck", type=Path, default=None)
    sp_s.add_argument("--dev-calib-summary", type=Path, default=None)
    sp_s.add_argument("--dev-far-dir", type=Path, default=None)
    sp_s.add_argument("--train-near-dir", type=Path, default=None)
    sp_s.add_argument("--train-near-manifest", type=Path, default=None)
    sp_s.add_argument("--train-near-ledger", type=Path, default=None)
    sp_s.add_argument("--train-far-dir", type=Path, default=None)
    sp_s.add_argument("--train-cross-hw-dir", type=Path, action="append", default=[])
    sp_s.add_argument("--leak-reviews-jsonl", type=Path, default=None)
    sp_s.add_argument("--out-leak-candidates-jsonl", type=Path, default=None)
    sp_s.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    sp_s.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sp_s.add_argument("--strict", action="store_true")
    sp_s.add_argument("--out-json", type=Path, default=None)

    args = ap.parse_args(argv)
    _assert_output_path_free(args.out_json)
    _assert_output_path_free(args.out_leak_candidates_jsonl)
    cand_rows: Optional[List[Dict[str, Any]]] = [] if args.out_leak_candidates_jsonl is not None else None

    if args.cmd == "single":
        res = analyze_j013_group(
            group_name=args.group_name,
            run_dir=args.run_dir,
            manifest_jsonl=args.manifest_jsonl,
            judge_ledger_jsonl=args.judge_ledger_jsonl,
            spotcheck_jsonl=args.spotcheck_jsonl,
            calib_summary_json=args.calib_summary_json,
            far_run_dir=args.far_run_dir,
            cross_hw_dirs=args.cross_hw_dir,
            leak_reviews_jsonl=args.leak_reviews_jsonl,
            out_leak_candidates_collector=cand_rows,
            is_paper_group=bool(args.is_paper_group),
            bootstrap_samples=int(args.bootstrap_samples),
            seed=int(args.seed),
        )
        if args.out_json is not None:
            _write_json_excl_0600(args.out_json, res)
        if args.out_leak_candidates_jsonl is not None and cand_rows is not None:
            _write_jsonl_excl_0600(args.out_leak_candidates_jsonl, cand_rows)
        print(json.dumps(res, ensure_ascii=False))
        lc = int(((res.get("item5_leak_screen") or {}).get("all") or {}).get("category_counts", {}).get("confirmed_leak", 0))
        ls = int(((res.get("item5_leak_screen") or {}).get("all") or {}).get("category_counts", {}).get("suspect_uncertain", 0))
        ok = 1 if res["status"] == "ok" else 0
        miss = 0 if ok else 1
        all_ref = ((res.get("item1_by_label") or {}).get("all_total_reference") or {})
        inc = 1 if (int(all_ref.get("incomplete_homeworks", 0) or 0) > 0 or int(all_ref.get("missing_eval_homeworks", 0) or 0) > 0) else 0
        rc = 0 if (ok and (not args.strict or inc == 0)) else 2
        _print_footer(
            status=f"J013_{res['status'].upper()}", rc=rc,
            groups_ok=ok, groups_missing=miss, groups_incomplete=inc,
            leak_confirmed=lc, leak_suspect=ls,
            leak_candidates_written=(len(cand_rows) if cand_rows is not None else 0),
        )
        return rc

    cfgs: List[Dict[str, Any]] = []
    if args.dev_near_dir is not None:
        cfgs.append({
            "group_name": "dev_near51",
            "run_dir": args.dev_near_dir,
            "manifest_jsonl": args.dev_near_manifest,
            "judge_ledger_jsonl": args.dev_near_ledger,
            "far_run_dir": args.dev_far_dir,
            "is_paper_group": False,
        })
    if args.dev_author_dir is not None:
        cfgs.append({
            "group_name": "dev_author89",
            "run_dir": args.dev_author_dir,
            "manifest_jsonl": args.dev_author_manifest,
            "judge_ledger_jsonl": args.dev_author_ledger,
            "spotcheck_jsonl": args.dev_author_spotcheck,
            "calib_summary_json": args.dev_calib_summary,
            "far_run_dir": args.dev_far_dir,
            "is_paper_group": True,
        })
    if args.train_near_dir is not None:
        cfgs.append({
            "group_name": "train_near140",
            "run_dir": args.train_near_dir,
            "manifest_jsonl": args.train_near_manifest,
            "judge_ledger_jsonl": args.train_near_ledger,
            "far_run_dir": args.train_far_dir,
            "cross_hw_dirs": args.train_cross_hw_dir,
            "is_paper_group": False,
        })
    if not cfgs:
        raise ValueError("suite requires at least one of --dev-near-dir, --dev-author-dir, --train-near-dir")
    res = analyze_j013_suite(
        cfgs,
        dev_far_dir=args.dev_far_dir,
        leak_reviews_jsonl=args.leak_reviews_jsonl,
        out_leak_candidates_collector=cand_rows,
        bootstrap_samples=int(args.bootstrap_samples),
        seed=int(args.seed),
    )
    if args.out_json is not None:
        _write_json_excl_0600(args.out_json, res)
    if args.out_leak_candidates_jsonl is not None and cand_rows is not None:
        _write_jsonl_excl_0600(args.out_leak_candidates_jsonl, cand_rows)
    print(json.dumps(res, ensure_ascii=False))
    lc = ls = 0
    for g in (res.get("groups") or {}).values():
        cats = ((g.get("item5_leak_screen") or {}).get("all") or {}).get("category_counts") or {}
        lc += int(cats.get("confirmed_leak", 0))
        ls += int(cats.get("suspect_uncertain", 0))
    has_bad = (int(res["groups_missing"]) > 0 or int(res["groups_incomplete"]) > 0)
    rc = 2 if (args.strict and has_bad) else 0
    st = "J013_SUITE_OK" if not has_bad else ("J013_SUITE_PARTIAL_MISSING" if int(res["groups_missing"]) > 0 else "J013_SUITE_INCOMPLETE")
    _print_footer(
        status=st, rc=rc,
        groups_ok=int(res["groups_ok"]), groups_missing=int(res["groups_missing"]),
        groups_incomplete=int(res["groups_incomplete"]),
        leak_confirmed=lc, leak_suspect=ls,
        leak_candidates_written=(len(cand_rows) if cand_rows is not None else 0),
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
