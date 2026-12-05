"""CPU-only Stage 1 runner for T-047: inventory -> student features -> within-problem analysis.

Strictly read-only on val.parquet and existing dev runs (T-038, T-042, T-044).
Never touches GPU, never launches model servers, never reads test/train splits,
and never writes or prints problem statements, answers, or dialogue text.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.context_mining.analysis import (
    ALL_DIALOGUE_FEATURES,
    SCORE_CELLS,
    SOLVED_FULL_REGRESSION_FEATURES,
    SOLVED_UNIVARIATE_FEATURES,
    run_full_analysis,
    run_within_condition_robustness_checks,
)
from training.context_mining.features import (
    CachedMathGrader,
    compute_dialogue_student_features,
)
from training.context_mining.inventory import (
    ALLOWED_DEV_RUN_SPECS,
    ConditionInventoryEntry,
    discover_and_load_dev_dialogues,
)
from training.routeA2_train.prepare_parquet import (
    DEFAULT_T026_VAL_PARQUET,
    EXPECTED_T026_VAL_PARQUET_SHA256,
)
from training.routeA_train.prepare_parquet import sha256_file


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)


EXPECTED_RA2_VAL_PARQUET_SHA256 = (
    "5be59e11ea3fbf38d09c7e7c62412e0ba09ee8fd2c2e7ff2235adaa76ade7a0f"
)
EXPECTED_VAL_SHA256S = {
    EXPECTED_T026_VAL_PARQUET_SHA256,
    EXPECTED_RA2_VAL_PARQUET_SHA256,
}


def _load_dev_val_answers(
    val_parquet: Path,
    *,
    verify_sha256: bool = True,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Read source_id -> answer from dev val.parquet (zero text logged)."""
    import pandas as pd

    sha = sha256_file(val_parquet)
    if verify_sha256 and sha not in EXPECTED_VAL_SHA256S:
        raise ValueError(
            f"val.parquet SHA-256 mismatch: got {sha}, expected one of {sorted(EXPECTED_VAL_SHA256S)}"
        )
    df = pd.read_parquet(val_parquet)
    answer_by_sid: dict[str, str] = {}
    for idx in range(len(df)):
        ei_raw = df.iloc[idx]["extra_info"]
        ei = dict(ei_raw) if isinstance(ei_raw, dict) else json.loads(str(ei_raw))
        sid = str(ei.get("source_id") or idx)
        answer_by_sid[sid] = str(ei["answer"])
    return answer_by_sid, {
        "val_parquet_sha256": sha,
        "total_val_rows": int(len(df)),
    }

GRADING_FAIL_RATE_STOP_THRESHOLD = 0.01
MIN_USABLE_CONDITIONS = 5


def _atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)


def _fmt_num(val: Optional[float], signed: bool = False) -> str:
    if val is None:
        return "None"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _fmt_ci(lo: Optional[float], hi: Optional[float]) -> str:
    if lo is None or hi is None:
        return "[None, None]"
    return f"[{lo:+.4f}, {hi:+.4f}]"


def _print_machine_summary(fields: Mapping[str, Any]) -> None:
    for k, v in fields.items():
        print(f"{k}: {v}", flush=True)


def _print_report_tables(
    inventory: Sequence[ConditionInventoryEntry],
    analysis: Mapping[str, Any],
) -> None:
    print("\n=== T-047 INVENTORY ===", flush=True)
    for e in inventory:
        print(
            f"  task={e.source_task} dir={e.run_dir_name} cond={e.condition} "
            f"dlgs={e.n_dialogues} probs={e.n_problems} tx={e.has_transcripts}({e.n_with_transcripts}) "
            f"self_gw={e.has_self_wnorm_gw}({e.n_self_wnorm_valid}) "
            f"author_gw={e.has_author_gw}({e.n_author_valid}) "
            f"gates={e.has_two_gates}({e.n_both_gates_ok}/{e.n_with_two_gates}) "
            f"included={e.included} skip={e.skip_reason}",
            flush=True,
        )

    pri = analysis["primary"]
    sa = pri["self_all"]
    aa = pri["author_all"]
    print("\n=== T-047 PRIMARY (final_turn_correct==True, median split tokens_before_correct: low - high) ===", flush=True)
    print(
        f"  self_all: diff={_fmt_num(sa['diff'], True)} CI={_fmt_ci(sa['ci_lo'], sa['ci_hi'])} "
        f"probs={sa['n_problems']} dlgs={sa['n_dialogues']} (low={sa['n_low']}, high={sa['n_high']}) "
        f"mean_low={_fmt_num(sa['mean_low'])} mean_high={_fmt_num(sa['mean_high'])}",
        flush=True,
    )
    print(
        f"  author_all: diff={_fmt_num(aa['diff'], True)} CI={_fmt_ci(aa['ci_lo'], aa['ci_hi'])} "
        f"probs={aa['n_problems']} dlgs={aa['n_dialogues']}",
        flush=True,
    )

    print("\n=== T-047 MEDIAN SPLITS (final_turn_correct==True, 4 cells) ===", flush=True)
    for fk in SOLVED_UNIVARIATE_FEATURES:
        cells = analysis["median_splits_final_correct"][fk]
        parts = []
        for c in SCORE_CELLS:
            obj = cells[c]
            parts.append(f"{c}={_fmt_num(obj['diff'], True)}{_fmt_ci(obj['ci_lo'], obj['ci_hi'])}(p={obj['n_problems']})")
        print(f"  {fk}: " + " | ".join(parts), flush=True)

    print("\n=== T-047 MEDIAN SPLITS (all_dialogues, 4 cells) ===", flush=True)
    for fk in ("student_tokens_total", "student_turns", "wrong_answers_count"):
        cells = analysis["median_splits_all_dialogues"][fk]
        parts = []
        for c in SCORE_CELLS:
            obj = cells[c]
            parts.append(f"{c}={_fmt_num(obj['diff'], True)}{_fmt_ci(obj['ci_lo'], obj['ci_hi'])}(p={obj['n_problems']})")
        print(f"  {fk}: " + " | ".join(parts), flush=True)

    print("\n=== T-047 UNIVARIATE REGRESSIONS (per +1 within-SD, final_turn_correct==True) ===", flush=True)
    for fk in SOLVED_UNIVARIATE_FEATURES:
        cells = analysis["univariate_final_correct"][fk]
        parts = []
        for c in SCORE_CELLS:
            co = cells[c]["coefficients"].get(fk, {})
            parts.append(f"{c}={_fmt_num(co.get('beta_per_1sd'), True)}{_fmt_ci(co.get('ci_lo'), co.get('ci_hi'))}")
        print(f"  {fk}: " + " | ".join(parts), flush=True)

    print("\n=== T-047 UNIVARIATE REGRESSIONS (per +1 within-SD, all_dialogues) ===", flush=True)
    for fk in ALL_DIALOGUE_FEATURES:
        cells = analysis["univariate_all_dialogues"][fk]
        parts = []
        for c in SCORE_CELLS:
            co = cells[c]["coefficients"].get(fk, {})
            parts.append(f"{c}={_fmt_num(co.get('beta_per_1sd'), True)}{_fmt_ci(co.get('ci_lo'), co.get('ci_hi'))}")
        print(f"  {fk}: " + " | ".join(parts), flush=True)

    print("\n=== T-047 MULTIVARIATE REGRESSION (final_turn_correct==True, 4 cells) ===", flush=True)
    for c in SCORE_CELLS:
        reg = analysis["multivariate_final_correct"][c]
        r2 = reg.get("r2_within")
        parts = []
        for fk in SOLVED_FULL_REGRESSION_FEATURES:
            co = reg["coefficients"].get(fk, {})
            parts.append(f"{fk}={_fmt_num(co.get('beta_per_1sd'), True)}{_fmt_ci(co.get('ci_lo'), co.get('ci_hi'))}")
        print(f"  [{c}] p={reg['n_problems']} n={reg['n_dialogues']} r2={_fmt_num(r2)}: " + " | ".join(parts), flush=True)

    print("\n=== T-047 MULTIVARIATE REGRESSION (all_dialogues, 4 cells) ===", flush=True)
    for c in SCORE_CELLS:
        reg = analysis["multivariate_all_dialogues"][c]
        r2 = reg.get("r2_within")
        parts = []
        for fk in ALL_DIALOGUE_FEATURES:
            co = reg["coefficients"].get(fk, {})
            parts.append(f"{fk}={_fmt_num(co.get('beta_per_1sd'), True)}{_fmt_ci(co.get('ci_lo'), co.get('ci_hi'))}")
        print(f"  [{c}] p={reg['n_problems']} n={reg['n_dialogues']} r2={_fmt_num(r2)}: " + " | ".join(parts), flush=True)

    print("\n=== T-047 CORRECT VS WRONG CONTRAST (within-problem, 4 cells) ===", flush=True)
    for label, block in (
        ("final_turn_correct", analysis["correct_vs_wrong_final_turn"]),
        ("ever_solved", analysis["correct_vs_wrong_ever_solved"]),
    ):
        parts = []
        for c in SCORE_CELLS:
            obj = block[c]
            parts.append(f"{c}={_fmt_num(obj['diff'], True)}{_fmt_ci(obj['ci_lo'], obj['ci_hi'])}(p={obj['n_problems']})")
        print(f"  {label}: " + " | ".join(parts), flush=True)

    print("\n=== T-047 PER-CONDITION MEANS ===", flush=True)
    for cid, cobj in analysis["condition_summaries"].items():
        fa = cobj["features_all"]
        fc = cobj["features_among_final_correct"]
        cells = cobj["cells"]
        print(
            f"  {cid}: n={cobj['n_dialogues']} self_all={_fmt_num(cells['self_all']['mean'])} "
            f"self_ok={_fmt_num(cells['self_both_gates']['mean'])} "
            f"auth_all={_fmt_num(cells['author_all']['mean'])} "
            f"auth_ok={_fmt_num(cells['author_both_gates']['mean'])} "
            f"final_ok_rate={_fmt_num(fa['final_turn_correct_rate'])} "
            f"turns={_fmt_num(fa['student_turns_mean'])} "
            f"tok={_fmt_num(fa['student_tokens_total_mean'])} "
            f"wrong={_fmt_num(fa['wrong_answers_count_mean'])} "
            f"tok_before_ok={_fmt_num(fc['tokens_before_correct_mean'])} "
            f"tok_at_ok={_fmt_num(fc['tokens_at_correct_turn_mean'])} "
            f"tok_after_ok={_fmt_num(fc['tokens_after_correct_mean'])}",
            flush=True,
        )


    print("\n=== T-047 CROSS-CONDITION EXPLANATION ===", flush=True)
    for c in SCORE_CELLS:
        cc = analysis.get("cross_condition_explanation", {}).get(c, {})
        print(
            f"  [{c}] ref={cc.get('ref_condition')} pearson_r={_fmt_num(cc.get('pearson_r'), True)} "
            f"mae_delta={_fmt_num(cc.get('mae_delta'))}",
            flush=True,
        )


def assert_no_forbidden_text_leak(obj: Any, forbidden_substrings: Sequence[str]) -> None:
    """Assert serialized summary contains zero forbidden problem/answer/utterance text."""
    blob = json.dumps(obj, ensure_ascii=False)
    for needle in forbidden_substrings:
        if needle and needle in blob:
            raise AssertionError(f"Privacy leak detected in output JSON (len={len(needle)})")


def run_pipeline(
    *,
    run_dir: Path,
    runs_root: Path,
    val_parquet: Path,
    tokenizer: Any,
    grader: Optional[CachedMathGrader] = None,
    run_specs: Sequence[Mapping[str, Any]] = ALLOWED_DEV_RUN_SPECS,
    seed: int = 42,
    bootstrap_draws: int = 10000,
    verify_val_sha256: bool = True,
    pkg_versions: Optional[Mapping[str, Optional[str]]] = None,
) -> tuple[int, dict[str, Any]]:
    """Execute full T-047 CPU pipeline: inventory -> features -> analysis -> JSON artifacts."""
    t0 = time.monotonic()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    answer_by_sid, val_meta = _load_dev_val_answers(
        val_parquet,
        verify_sha256=verify_val_sha256,
    )
    dev_sids = set(answer_by_sid.keys())

    inventory, loaded_records = discover_and_load_dev_dialogues(
        runs_root,
        dev_source_ids=dev_sids,
        run_specs=run_specs,
    )
    inv_dicts = [e.to_dict() for e in inventory]
    atomic_write_json(run_dir / "inventory.json", {"conditions": inv_dicts})

    usable_conditions = [e.condition for e in inventory if e.included]
    if len(usable_conditions) < MIN_USABLE_CONDITIONS:
        summary = {
            "status": "T047_STOP_FEWER_THAN_5_CONDITIONS",
            "rc": 2,
            "usable_conditions": len(usable_conditions),
            "usable_condition_names": usable_conditions,
            "inventory": inv_dicts,
            "packages": dict(pkg_versions or {}),
            "elapsed_sec": float(time.monotonic() - t0),
        }
        atomic_write_json(run_dir / "t047_summary.json", summary)
        print("\n=== T-047 INVENTORY ===", flush=True)
        for e in inventory:
            print(f"  task={e.source_task} dir={e.run_dir_name} cond={e.condition} included={e.included} skip={e.skip_reason}", flush=True)
        _print_machine_summary(
            {
                "status": "T047_STOP_FEWER_THAN_5_CONDITIONS",
                "rc": 2,
                "calls": 0,
                "failures": 0,
                "usable_conditions": len(usable_conditions),
                "total_dialogues": len(loaded_records),
            }
        )
        return 2, summary

    math_grader = grader if grader is not None else CachedMathGrader()

    feature_rows: list[dict[str, Any]] = []
    total_calls = 0
    total_failures = 0

    for rec in loaded_records:
        gold = answer_by_sid[rec.source_id]
        feats = compute_dialogue_student_features(
            rec.messages,
            source_answer=gold,
            tokenizer=tokenizer,
            grader=math_grader,
            strip_opening=True,
        )
        total_calls += feats.grading_calls
        total_failures += feats.grading_failures
        both_ok = rec.no_leak == "OK" and rec.teaching == "OK"
        row = {
            "source_task": rec.source_task,
            "condition": rec.condition,
            "source_id": rec.source_id,
            "dialogue_idx": rec.dialogue_idx,
            "no_leak": rec.no_leak,
            "teaching": rec.teaching,
            "both_gates_ok": both_ok,
            "wnorm_valid": rec.wnorm_valid,
            "wnorm_g_over_w": rec.wnorm_g_over_w,
            "author_transfer_valid": rec.author_transfer_valid,
            "author_transfer_g": rec.author_transfer_g,
            **feats.to_dict(),
        }
        feature_rows.append(row)

    _atomic_write_jsonl(run_dir / "dialogue_features.jsonl", feature_rows)

    fail_rate = (total_failures / total_calls) if total_calls > 0 else 0.0
    if total_calls > 0 and fail_rate > GRADING_FAIL_RATE_STOP_THRESHOLD:
        summary = {
            "status": "T047_STOP_GRADING_FAIL_OVER_1PCT",
            "rc": 2,
            "calls": total_calls,
            "failures": total_failures,
            "grading_fail_rate": fail_rate,
            "usable_conditions": len(usable_conditions),
            "total_dialogues": len(feature_rows),
            "inventory": inv_dicts,
            "packages": dict(pkg_versions or {}),
            "elapsed_sec": float(time.monotonic() - t0),
        }
        atomic_write_json(run_dir / "t047_summary.json", summary)
        _print_machine_summary(
            {
                "status": "T047_STOP_GRADING_FAIL_OVER_1PCT",
                "rc": 2,
                "calls": total_calls,
                "failures": total_failures,
                "usable_conditions": len(usable_conditions),
                "total_dialogues": len(feature_rows),
                "grading_fail_rate": f"{fail_rate:.6f}",
            }
        )
        return 2, summary

    analysis = run_full_analysis(
        feature_rows,
        seed=seed,
        draws=bootstrap_draws,
    )
    elapsed = float(time.monotonic() - t0)
    summary = {
        "status": "T047_STAGE1_DONE",
        "rc": 0,
        "calls": total_calls,
        "failures": total_failures,
        "grading_fail_rate": fail_rate,
        "usable_conditions": len(usable_conditions),
        "usable_condition_names": usable_conditions,
        "total_dialogues": len(feature_rows),
        "val_meta": {
            "val_parquet_sha256": val_meta["val_parquet_sha256"],
            "total_val_rows": val_meta["total_val_rows"],
        },
        "packages": dict(pkg_versions or {}),
        "inventory": inv_dicts,
        "analysis": analysis,
        "elapsed_sec": elapsed,
    }
    atomic_write_json(run_dir / "t047_summary.json", summary)

    _print_report_tables(inventory, analysis)

    sa = analysis["primary"]["self_all"]
    aa = analysis["primary"]["author_all"]
    _print_machine_summary(
        {
            "status": "T047_STAGE1_DONE",
            "rc": 0,
            "calls": total_calls,
            "failures": total_failures,
            "usable_conditions": len(usable_conditions),
            "total_dialogues": len(feature_rows),
            "primary_diff_self_all": _fmt_num(sa["diff"], True),
            "primary_ci_lo_self_all": _fmt_num(sa["ci_lo"], True),
            "primary_ci_hi_self_all": _fmt_num(sa["ci_hi"], True),
            "primary_diff_author_all": _fmt_num(aa["diff"], True),
            "primary_n_problems": sa["n_problems"],
            "primary_n_dialogues": sa["n_dialogues"],
            "grading_fail_rate": f"{fail_rate:.6f}",
            "elapsed_sec": f"{elapsed:.2f}",
        }
    )
    return 0, summary


def run_within_condition_check_from_features(
    *,
    run_dir: Path,
    seed: int = 42,
    bootstrap_draws: int = 10000,
) -> tuple[int, dict[str, Any]]:
    """Run T-047 Inbox #2 within-condition robustness checks directly on dialogue_features.jsonl."""
    t0 = time.monotonic()
    feat_path = run_dir / "dialogue_features.jsonl"
    if not feat_path.is_file():
        raise FileNotFoundError(f"Missing dialogue_features.jsonl at {feat_path}")

    rows: list[dict[str, Any]] = []
    with feat_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))

    checks = run_within_condition_robustness_checks(
        rows,
        seed=seed,
        draws=bootstrap_draws,
    )
    elapsed = float(time.monotonic() - t0)
    summary = {
        "status": "T047_WITHIN_COND_CHECK_DONE",
        "rc": 0,
        "calls": 0,
        "failures": 0,
        "total_dialogues": len(rows),
        "checks": checks,
        "elapsed_sec": elapsed,
    }
    atomic_write_json(run_dir / "within_condition_summary.json", summary)

    print("\n=== T-047 INBOX #2 CHECK 1: WITHIN (PROBLEM, CONDITION) MEDIAN SPLIT (all conditions) ===", flush=True)
    c1 = checks["within_problem_condition_split_all"]
    for cell in SCORE_CELLS:
        obj = c1[cell]
        print(
            f"  {cell}: cell_diff={_fmt_num(obj['diff'], True)}{_fmt_ci(obj['ci_lo'], obj['ci_hi'])} "
            f"prob_eq_diff={_fmt_num(obj['problem_equal_diff'], True)}{_fmt_ci(obj['problem_equal_ci_lo'], obj['problem_equal_ci_hi'])} "
            f"cells={obj['n_cells']} probs={obj['n_problems']} dlgs={obj['n_dialogues']} "
            f"(low={obj['n_low']}, high={obj['n_high']})",
            flush=True,
        )

    print("\n=== T-047 INBOX #2 CHECK 2: JOINT OLS + CONDITION DUMMIES (final_turn_correct==True) ===", flush=True)
    c2 = checks["multivariate_with_condition_dummies_final_correct"]
    for cell in SCORE_CELLS:
        reg = c2[cell]
        parts = []
        for fk in ("student_turns", "tokens_before_correct", "tokens_after_correct", "tokens_at_correct_turn", "first_correct_turn", "wrong_answers_count"):
            co = reg["coefficients"].get(fk, {})
            parts.append(f"{fk}={_fmt_num(co.get('beta_per_1sd'), True)}{_fmt_ci(co.get('ci_lo'), co.get('ci_hi'))}")
        print(
            f"  [{cell}] p={reg['n_problems']} n={reg['n_dialogues']} dummies={reg.get('n_condition_dummies')} "
            f"r2={_fmt_num(reg.get('r2_within'))}: " + " | ".join(parts),
            flush=True,
        )

    print("\n=== T-047 INBOX #2 CHECK 2B: JOINT OLS + CONDITION DUMMIES (all_dialogues) ===", flush=True)
    c2_all = checks["multivariate_with_condition_dummies_all_dialogues"]
    for cell in SCORE_CELLS:
        reg = c2_all[cell]
        parts = []
        for fk in ALL_DIALOGUE_FEATURES:
            co = reg["coefficients"].get(fk, {})
            parts.append(f"{fk}={_fmt_num(co.get('beta_per_1sd'), True)}{_fmt_ci(co.get('ci_lo'), co.get('ci_hi'))}")
        print(
            f"  [{cell}] p={reg['n_problems']} n={reg['n_dialogues']} dummies={reg.get('n_condition_dummies')} "
            f"r2={_fmt_num(reg.get('r2_within'))}: " + " | ".join(parts),
            flush=True,
        )

    print("\n=== T-047 INBOX #2 CHECK 3: WITHIN (PROBLEM, CONDITION) MEDIAN SPLIT (C3 + C3_PRIME ONLY) ===", flush=True)
    c3 = checks["within_problem_condition_split_c3_c3prime"]
    for cell in SCORE_CELLS:
        obj = c3[cell]
        print(
            f"  {cell}: cell_diff={_fmt_num(obj['diff'], True)}{_fmt_ci(obj['ci_lo'], obj['ci_hi'])} "
            f"prob_eq_diff={_fmt_num(obj['problem_equal_diff'], True)}{_fmt_ci(obj['problem_equal_ci_lo'], obj['problem_equal_ci_hi'])} "
            f"cells={obj['n_cells']} probs={obj['n_problems']} dlgs={obj['n_dialogues']} "
            f"(low={obj['n_low']}, high={obj['n_high']})",
            flush=True,
        )

    _print_machine_summary(
        {
            "status": "T047_WITHIN_COND_CHECK_DONE",
            "rc": 0,
            "calls": 0,
            "failures": 0,
            "total_dialogues": len(rows),
            "check1_self_all_diff": _fmt_num(c1["self_all"]["diff"], True),
            "check1_self_all_ci": _fmt_ci(c1["self_all"]["ci_lo"], c1["self_all"]["ci_hi"]),
            "check1_author_all_diff": _fmt_num(c1["author_all"]["diff"], True),
            "check1_author_all_ci": _fmt_ci(c1["author_all"]["ci_lo"], c1["author_all"]["ci_hi"]),
            "check3_c3_self_all_diff": _fmt_num(c3["self_all"]["diff"], True),
            "check3_c3_self_all_ci": _fmt_ci(c3["self_all"]["ci_lo"], c3["self_all"]["ci_hi"]),
            "check3_c3_author_all_diff": _fmt_num(c3["author_all"]["diff"], True),
            "check3_c3_author_all_ci": _fmt_ci(c3["author_all"]["ci_lo"], c3["author_all"]["ci_hi"]),
            "elapsed_sec": f"{elapsed:.2f}",
        }
    )
    return 0, summary


def main() -> int:
    from training.routeA_reward.stage2_dev_sim import (
        DEFAULT_BASE,
        resolve_local_model,
        verify_model_dir,
        verify_packages,
    )

    ap = argparse.ArgumentParser(description="T-047 CPU-only student context mining Stage 1 runner.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--skip-pkg-check", action="store_true")
    ap.add_argument("--within-condition-check", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)

    if args.within_condition_check:
        rc, _ = run_within_condition_check_from_features(
            run_dir=args.run_dir.resolve(),
            seed=args.seed,
            bootstrap_draws=args.bootstrap_draws,
        )
        return rc

    base = args.base.resolve()
    runs_root = args.runs_root.resolve() if args.runs_root else (base / "runs")

    pkg_versions: dict[str, Optional[str]] = {}
    if not args.skip_pkg_check:
        pkgs = verify_packages()
        pkg_versions = dict(pkgs)
        if pkgs.get("math-verify") != "0.8.0" or pkgs.get("latex2sympy2-extended") != "1.10.2":
            raise RuntimeError(f"Frozen grader version mismatch: {pkgs}")
        print(
            f"math_verify_version: {pkgs.get('math-verify')} "
            f"latex2sympy2_extended_version: {pkgs.get('latex2sympy2-extended')}",
            flush=True,
        )

    tok_dir = (
        args.tokenizer_dir.resolve()
        if args.tokenizer_dir
        else resolve_local_model(
            base,
            Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"),
            ("llama", "3.1", "8b"),
        )
    )
    verify_model_dir("student_8b_tokenizer", tok_dir)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True, trust_remote_code=False)

    rc, _ = run_pipeline(
        run_dir=args.run_dir.resolve(),
        runs_root=runs_root,
        val_parquet=args.val_parquet.resolve(),
        tokenizer=tokenizer,
        seed=args.seed,
        bootstrap_draws=args.bootstrap_draws,
        verify_val_sha256=True,
        pkg_versions=pkg_versions,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
