"""CPU-only Stage 1 runner for T-050 (Author-494 solve-status split & cross-model analysis).

Strictly read-only on existing Author-494 evaluation artifacts (T-020, T-022, T-033, T-040).
Zero GPUs, zero model servers, zero Agnes calls, zero post-test re-runs, zero text leakage.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Optional, Sequence

# Force CPU-only before importing torch/transformers
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.context_mining.features import (  # noqa: E402
    CachedMathGrader,
    compute_dialogue_student_features,
)
from training.t050_author494_solve_split.analysis import (  # noqa: E402
    CONTEXT_FEATURES,
    MODEL_ORDER,
    MODEL_PAIRS,
    run_full_t050_analysis,
)
from training.t050_author494_solve_split.loader import (  # noqa: E402
    ModelEvalSpec,
    ModelInventoryEntry,
    REQUIRED_MODEL_SPECS,
    discover_and_load_all,
)

GRADING_FAIL_RATE_STOP_THRESHOLD = 0.01
EXPECTED_MATH_VERIFY_VERSION = "0.8.0"
EXPECTED_LATEX2SYMPY2_EXTENDED_VERSION = "1.10.2"


def assert_frozen_grader_versions(pkgs: Mapping[str, Optional[str]]) -> None:
    """Enforce math-verify==0.8.0 & latex2sympy2_extended==1.10.2 (Worker Rule 10)."""
    mv = pkgs.get("math-verify")
    l2s = pkgs.get("latex2sympy2-extended")
    if mv != EXPECTED_MATH_VERIFY_VERSION or l2s != EXPECTED_LATEX2SYMPY2_EXTENDED_VERSION:
        raise RuntimeError(
            f"Frozen grader version mismatch: got math-verify={mv!r}, "
            f"latex2sympy2-extended={l2s!r}, expected "
            f"({EXPECTED_MATH_VERIFY_VERSION!r}, {EXPECTED_LATEX2SYMPY2_EXTENDED_VERSION!r})"
        )


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)


def assert_no_forbidden_text_leak(obj: Any, forbidden_substrings: Sequence[str]) -> None:
    """Assert serialized summary/log contains zero forbidden problem/answer/utterance text."""
    blob = json.dumps(obj, ensure_ascii=False)
    for needle in forbidden_substrings:
        if needle and needle in blob:
            raise AssertionError(f"Privacy leak detected in output JSON (len={len(needle)})")


def _fmt_num(val: Optional[float], signed: bool = False) -> str:
    if val is None:
        return "None"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "None"
    return f"{val * 100.0:.2f}%"


def _fmt_ci(lo: Optional[float], hi: Optional[float]) -> str:
    if lo is None or hi is None:
        return "[None, None]"
    return f"[{lo:+.4f}, {hi:+.4f}]"


def _print_machine_summary(fields: Mapping[str, Any]) -> None:
    for k, v in fields.items():
        print(f"{k}: {v}", flush=True)


def _print_inventory(inventory: Sequence[ModelInventoryEntry], alignment: Mapping[str, Any]) -> None:
    print("\n=== T-050 INPUT INVENTORY & SELF-CHECK ===", flush=True)
    for e in inventory:
        print(
            f"  model={e.model_key} task={e.source_task} found={e.found} sha8={e.sha256_prefix} "
            f"sha_ok={e.sha256_ok} probs={e.n_problems} dlgs={e.n_dialogues} "
            f"stu_txt={e.has_student_text}({e.n_with_student_text}) "
            f"gold={e.has_gold_answer}({e.n_with_gold_answer}) "
            f"gates={e.has_agnes_gates} "
            f"dt={_fmt_num(e.recomputed_delta_transfer, True)}(exp={_fmt_num(e.expected_delta_transfer, True)},err={e.abs_err_delta_transfer}) "
            f"ds={_fmt_num(e.recomputed_delta_same, True)}(exp={_fmt_num(e.expected_delta_same, True)},err={e.abs_err_delta_same}) "
            f"selfcheck={e.selfcheck_ok} included={e.included} skip={e.skip_reason}",
            flush=True,
        )
    print(
        f"  alignment: aligned_rows={alignment.get('n_aligned_rows')} "
        f"row_mismatch={alignment.get('row_set_mismatch')} "
        f"hash_mismatch={alignment.get('problem_hash_mismatch_rows')} "
        f"pre_mismatch={alignment.get('pre_transfer_mismatch_rows')} "
        f"dup_groups={alignment.get('dup_hash_groups')} "
        f"dup_rows={alignment.get('dup_row_count')} "
        f"unique_rows={alignment.get('unique_row_count')}",
        flush=True,
    )


def _print_analysis_tables(analysis: Mapping[str, Any]) -> None:
    t1 = analysis["table1"]
    print("\n=== TABLE 1: SINGLE-MODEL SOLVE-STATUS SPLITS (494, ALL DIALOGUES) ===", flush=True)
    for mk in MODEL_ORDER:
        if mk not in t1:
            continue
        mb = t1[mk]
        for sk in ("ever_solved", "final_turn_correct"):
            sb = mb[sk]
            s = sb["solved"]
            u = sb["unsolved"]
            d = sb["diff_solved_minus_unsolved"]
            print(
                f"  [{mk} | {sk}] "
                f"SOLVED(n={s['n']}, {_fmt_pct(s['share'])}): "
                f"dt={_fmt_num(s['delta_transfer']['mean'], True)}{_fmt_ci(s['delta_transfer']['ci_lo'], s['delta_transfer']['ci_hi'])} "
                f"ds={_fmt_num(s['delta_same']['mean'], True)}{_fmt_ci(s['delta_same']['ci_lo'], s['delta_same']['ci_hi'])} "
                f"raw_t={_fmt_num(s['raw_transfer']['mean'], True)}{_fmt_ci(s['raw_transfer']['ci_lo'], s['raw_transfer']['ci_hi'])} "
                f"raw_s={_fmt_num(s['raw_same']['mean'], True)}{_fmt_ci(s['raw_same']['ci_lo'], s['raw_same']['ci_hi'])} "
                f"pre_t={_fmt_num(s['pre_transfer_mean'])} cap={_fmt_pct(s['hit_cap_rate'])} leak={_fmt_pct(s['leak_rate'])} "
                f"dt_gated={_fmt_num(s['delta_transfer_gated']['mean'], True)}{_fmt_ci(s['delta_transfer_gated']['ci_lo'], s['delta_transfer_gated']['ci_hi'])}",
                flush=True,
            )
            print(
                f"  [{mk} | {sk}] "
                f"UNSOLVED(n={u['n']}, {_fmt_pct(u['share'])}): "
                f"dt={_fmt_num(u['delta_transfer']['mean'], True)}{_fmt_ci(u['delta_transfer']['ci_lo'], u['delta_transfer']['ci_hi'])} "
                f"ds={_fmt_num(u['delta_same']['mean'], True)}{_fmt_ci(u['delta_same']['ci_lo'], u['delta_same']['ci_hi'])} "
                f"raw_t={_fmt_num(u['raw_transfer']['mean'], True)}{_fmt_ci(u['raw_transfer']['ci_lo'], u['raw_transfer']['ci_hi'])} "
                f"raw_s={_fmt_num(u['raw_same']['mean'], True)}{_fmt_ci(u['raw_same']['ci_lo'], u['raw_same']['ci_hi'])} "
                f"pre_t={_fmt_num(u['pre_transfer_mean'])} cap={_fmt_pct(u['hit_cap_rate'])} leak={_fmt_pct(u['leak_rate'])} "
                f"dt_gated={_fmt_num(u['delta_transfer_gated']['mean'], True)}{_fmt_ci(u['delta_transfer_gated']['ci_lo'], u['delta_transfer_gated']['ci_hi'])}",
                flush=True,
            )
            print(
                f"  [{mk} | {sk}] DIFF(S-U): "
                f"dt={_fmt_num(d['delta_transfer']['diff'], True)}{_fmt_ci(d['delta_transfer']['ci_lo'], d['delta_transfer']['ci_hi'])} "
                f"ds={_fmt_num(d['delta_same']['diff'], True)}{_fmt_ci(d['delta_same']['ci_lo'], d['delta_same']['ci_hi'])} "
                f"raw_t={_fmt_num(d['raw_transfer']['diff'], True)}{_fmt_ci(d['raw_transfer']['ci_lo'], d['raw_transfer']['ci_hi'])} "
                f"raw_s={_fmt_num(d['raw_same']['diff'], True)}{_fmt_ci(d['raw_same']['ci_lo'], d['raw_same']['ci_hi'])}",
                flush=True,
            )

    t2 = analysis["table2"]
    print("\n=== TABLE 2: PAIRWISE MATCHED COMPARISONS (ALL / BOTH SOLVED / BOTH SOLVED NO CAP / DISCORDANT) ===", flush=True)
    for target, base in MODEL_PAIRS:
        pk = f"{target}_minus_{base}"
        if pk not in t2:
            continue
        pb = t2[pk]
        print(f"  -- Pair: {target} - {base} --", flush=True)
        for sname in (
            "all",
            "both_ever_solved",
            "both_ever_solved_no_cap",
            "only_target_solved",
            "only_base_solved",
        ):
            sub = pb["subsets"][sname]
            dt = sub["delta_transfer"]
            rt = sub["raw_transfer"]
            dtg = sub["delta_transfer_gated"]
            rtg = sub["raw_transfer_gated"]
            print(
                f"    {sname} (n={sub['n_problems']}, {_fmt_pct(sub['share_of_total'])}): "
                f"dt_diff={_fmt_num(dt['diff'], True)}{_fmt_ci(dt['ci_lo'], dt['ci_hi'])} "
                f"(A={_fmt_num(dt['target_mean'], True)}, B={_fmt_num(dt['base_mean'], True)}) | "
                f"raw_diff={_fmt_num(rt['diff'], True)}{_fmt_ci(rt['ci_lo'], rt['ci_hi'])} | "
                f"dt_gated_diff={_fmt_num(dtg['diff'], True)}{_fmt_ci(dtg['ci_lo'], dtg['ci_hi'])} | "
                f"raw_gated_diff={_fmt_num(rtg['diff'], True)}{_fmt_ci(rtg['ci_lo'], rtg['ci_hi'])}",
                flush=True,
            )

    t3 = analysis["table3"]
    print("\n=== TABLE 3: PRETEST TERTILE x EVER_SOLVED ===", flush=True)
    for tier in ("low", "mid", "high"):
        tb = t3["tiers"][tier]
        sp_sol = tb["cross_model_spread"]["ever_solved_true"]
        sp_all = tb["cross_model_spread"]["all_in_tier"]
        print(
            f"  Tier={tier} (n={tb['n_problems']}, pre_t={_fmt_num(tb['pre_transfer_mean'])}) "
            f"spread_all_dt={_fmt_num(sp_all['delta_transfer_range'])} spread_solved_dt={_fmt_num(sp_sol['delta_transfer_range'])} "
            f"spread_solved_raw={_fmt_num(sp_sol['raw_transfer_range'])}",
            flush=True,
        )
        for mk in MODEL_ORDER:
            if mk not in tb["models"]:
                continue
            ms = tb["models"][mk]["ever_solved_true"]
            mu = tb["models"][mk]["ever_solved_false"]
            print(
                f"    {mk}: SOLVED(n={ms['n']}, {_fmt_pct(ms['share'])}) "
                f"dt={_fmt_num(ms['delta_transfer']['mean'], True)}{_fmt_ci(ms['delta_transfer']['ci_lo'], ms['delta_transfer']['ci_hi'])} "
                f"raw_t={_fmt_num(ms['raw_transfer']['mean'], True)}{_fmt_ci(ms['raw_transfer']['ci_lo'], ms['raw_transfer']['ci_hi'])} | "
                f"UNSOLVED(n={mu['n']}) "
                f"dt={_fmt_num(mu['delta_transfer']['mean'], True)}{_fmt_ci(mu['delta_transfer']['ci_lo'], mu['delta_transfer']['ci_hi'])} "
                f"raw_t={_fmt_num(mu['raw_transfer']['mean'], True)}{_fmt_ci(mu['raw_transfer']['ci_lo'], mu['raw_transfer']['ci_hi'])}",
                flush=True,
            )

    t4 = analysis["table4"]
    print("\n=== TABLE 4: WITHIN-MODEL CONTEXT CHECKS (ever_solved==True, OLS ctrl pre_transfer & median split) ===", flush=True)
    for mk in MODEL_ORDER:
        if mk not in t4:
            continue
        m4 = t4[mk]
        for fk in CONTEXT_FEATURES:
            u = m4["univariate_ols_delta_transfer"][fk]
            ur = m4["univariate_ols_raw_transfer"][fk]
            ms = m4["median_split_delta_transfer"][fk]
            print(
                f"  [{mk} | {fk}] n={u['n_problems']} mean={_fmt_num(u.get('mean_raw'))} med={_fmt_num(ms.get('median'))} "
                f"dt_beta_1sd={_fmt_num(u['beta_per_1sd'], True)}{_fmt_ci(u['ci_lo'], u['ci_hi'])} "
                f"raw_beta_1sd={_fmt_num(ur['beta_per_1sd'], True)}{_fmt_ci(ur['ci_lo'], ur['ci_hi'])} | "
                f"med_split(low-high)={_fmt_num(ms['diff_low_minus_high'], True)}{_fmt_ci(ms['ci_lo'], ms['ci_hi'])} "
                f"(low={ms['n_low']}:{_fmt_num(ms['mean_low'], True)}, high={ms['n_high']}:{_fmt_num(ms['mean_high'], True)})",
                flush=True,
            )
        j = m4["joint_ols_delta_transfer"]
        j_parts = [
            f"{fk}={_fmt_num(j['coefficients'][fk]['beta_per_1sd'], True)}{_fmt_ci(j['coefficients'][fk]['ci_lo'], j['coefficients'][fk]['ci_hi'])}"
            for fk in CONTEXT_FEATURES
        ]
        print(f"  [{mk} | joint_ols_dt] n={j['n_problems']} r2={_fmt_num(j.get('r2'))}: " + " | ".join(j_parts), flush=True)

    ded = analysis["dedup_492"]
    print(
        f"\n=== DEDUP 492 SENSITIVITY (excluded={ded['n_excluded_rows']}, remaining={ded['n_remaining_rows']}) ===",
        flush=True,
    )
    print(
        f"  max_abs_shift_table1_ever_solved_dt={ded['max_abs_shift_table1_ever_solved_delta_transfer']:.6f} "
        f"max_abs_shift_table2_dt_diff={ded['max_abs_shift_table2_delta_transfer_diff']:.6f}",
        flush=True,
    )
    for mk in MODEL_ORDER:
        if mk not in ded["table1_492"]:
            continue
        es = ded["table1_492"][mk]["ever_solved"]
        print(
            f"  492_t1 [{mk}]: SOLVED(n={es['solved']['n']}) dt={_fmt_num(es['solved']['delta_transfer']['mean'], True)} | "
            f"UNSOLVED(n={es['unsolved']['n']}) dt={_fmt_num(es['unsolved']['delta_transfer']['mean'], True)} | "
            f"DIFF={_fmt_num(es['diff_solved_minus_unsolved']['delta_transfer']['diff'], True)}",
            flush=True,
        )
    for target, base in MODEL_PAIRS:
        pk = f"{target}_minus_{base}"
        if pk not in ded["table2_492"]:
            continue
        pb = ded["table2_492"][pk]["subsets"]
        a_dt = pb["all"]["delta_transfer"]
        b_dt = pb["both_ever_solved"]["delta_transfer"]
        print(
            f"  492_t2 [{target}-{base}]: all(n={pb['all']['n_problems']})={_fmt_num(a_dt['diff'], True)}{_fmt_ci(a_dt['ci_lo'], a_dt['ci_hi'])} | "
            f"both_solved(n={pb['both_ever_solved']['n_problems']})={_fmt_num(b_dt['diff'], True)}{_fmt_ci(b_dt['ci_lo'], b_dt['ci_hi'])}",
            flush=True,
        )


def run_pipeline(
    *,
    run_dir: Path,
    base: Path,
    tokenizer: Any,
    grader: Optional[CachedMathGrader] = None,
    specs: Sequence[ModelEvalSpec] = REQUIRED_MODEL_SPECS,
    include_optional_t018: bool = True,
    seed: int = 42,
    bootstrap_draws: int = 10000,
    pkg_versions: Optional[Mapping[str, Optional[str]]] = None,
) -> tuple[int, dict[str, Any]]:
    """Execute full T-050 CPU pipeline: inventory/selfcheck -> features -> analysis -> JSON artifacts."""
    t0 = time.monotonic()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    inventory, records_by_model, alignment = discover_and_load_all(
        base,
        specs=specs,
        include_optional_t018=include_optional_t018,
    )
    inv_dicts = [e.to_dict() for e in inventory]
    atomic_write_json(run_dir / "inventory.json", {"models": inv_dicts})
    _print_inventory(inventory, alignment)

    alignment_public = {k: v for k, v in alignment.items() if k != "dup_row_indices"}

    inputs_ok = (
        bool(alignment.get("all_required_included"))
        and not bool(alignment.get("row_set_mismatch"))
        and int(alignment.get("problem_hash_mismatch_rows", 1)) == 0
    )
    if not inputs_ok:
        elapsed = float(time.monotonic() - t0)
        summary = {
            "status": "T050_STOP_INPUT_OR_SELFCHECK",
            "rc": 2,
            "calls": 0,
            "failures": 0,
            "models_loaded": len(records_by_model),
            "inventory": inv_dicts,
            "alignment": alignment_public,
            "packages": dict(pkg_versions or {}),
            "elapsed_sec": elapsed,
        }
        atomic_write_json(run_dir / "t050_summary.json", summary)
        _print_machine_summary(
            {
                "status": "T050_STOP_INPUT_OR_SELFCHECK",
                "rc": 2,
                "calls": 0,
                "failures": 0,
                "models_loaded": len(records_by_model),
                "total_dialogues": sum(len(v) for v in records_by_model.values()),
            }
        )
        return 2, summary

    math_grader = grader if grader is not None else CachedMathGrader()
    dup_set = set(int(x) for x in alignment.get("dup_row_indices") or [])

    feature_rows_all: list[dict[str, Any]] = []
    rows_by_model: dict[str, list[dict[str, Any]]] = {}
    total_calls = 0
    total_failures = 0

    for spec in specs:
        mk = spec.model_key
        rmap = records_by_model[mk]
        model_rows: list[dict[str, Any]] = []
        for ridx in sorted(rmap.keys()):
            rec = rmap[ridx]
            feats = compute_dialogue_student_features(
                rec.messages,
                source_answer=rec.answer,
                tokenizer=tokenizer,
                grader=math_grader,
                strip_opening=True,
            )
            total_calls += feats.grading_calls
            total_failures += feats.grading_failures
            row = {
                "model_key": mk,
                "row_index": ridx,
                "is_dup_problem": ridx in dup_set,
                "pre_transfer": rec.pre_transfer,
                "pre_same": rec.pre_same,
                "post_transfer": rec.post_transfer,
                "post_same": rec.post_same,
                "delta_transfer": rec.delta_transfer,
                "delta_same": rec.delta_same,
                "raw_transfer": rec.raw_transfer,
                "raw_same": rec.raw_same,
                "delta_transfer_gated": rec.delta_transfer_gated,
                "delta_same_gated": rec.delta_same_gated,
                "raw_transfer_gated": rec.raw_transfer_gated,
                "raw_same_gated": rec.raw_same_gated,
                "leaked": rec.leaked,
                "teaching_rejected": rec.teaching_rejected,
                "end_reason": rec.end_reason,
                "hit_cap": rec.hit_cap,
                **feats.to_dict(),
            }
            model_rows.append(row)
            feature_rows_all.append(row)
        rows_by_model[mk] = model_rows

    atomic_write_jsonl(run_dir / "dialogue_features.jsonl", feature_rows_all)

    fail_rate = (total_failures / total_calls) if total_calls > 0 else 0.0
    if total_calls > 0 and fail_rate > GRADING_FAIL_RATE_STOP_THRESHOLD:
        elapsed = float(time.monotonic() - t0)
        summary = {
            "status": "T050_STOP_GRADING_FAIL_OVER_1PCT",
            "rc": 2,
            "calls": total_calls,
            "failures": total_failures,
            "grading_fail_rate": fail_rate,
            "models_loaded": len(rows_by_model),
            "total_dialogues": len(feature_rows_all),
            "inventory": inv_dicts,
            "alignment": alignment_public,
            "packages": dict(pkg_versions or {}),
            "elapsed_sec": elapsed,
        }
        atomic_write_json(run_dir / "t050_summary.json", summary)
        _print_machine_summary(
            {
                "status": "T050_STOP_GRADING_FAIL_OVER_1PCT",
                "rc": 2,
                "calls": total_calls,
                "failures": total_failures,
                "models_loaded": len(rows_by_model),
                "total_dialogues": len(feature_rows_all),
                "grading_fail_rate": f"{fail_rate:.6f}",
            }
        )
        return 2, summary

    analysis = run_full_t050_analysis(
        rows_by_model,
        dup_row_indices=sorted(dup_set),
        seed=seed,
        draws=bootstrap_draws,
    )

    max_err = max(
        (
            max(e.abs_err_delta_transfer or 0.0, e.abs_err_delta_same or 0.0)
            for e in inventory
            if e.included
        ),
        default=0.0,
    )
    elapsed = float(time.monotonic() - t0)
    summary = {
        "status": "T050_STAGE1_DONE",
        "rc": 0,
        "calls": total_calls,
        "failures": total_failures,
        "grading_fail_rate": fail_rate,
        "models_loaded": len(rows_by_model),
        "total_dialogues": len(feature_rows_all),
        "max_selfcheck_abs_err": max_err,
        "packages": dict(pkg_versions or {}),
        "inventory": inv_dicts,
        "alignment": alignment_public,
        "analysis": analysis,
        "elapsed_sec": elapsed,
    }
    atomic_write_json(run_dir / "t050_summary.json", summary)
    _print_analysis_tables(analysis)

    t1 = analysis["table1"]
    machine_fields: dict[str, Any] = {
        "status": "T050_STAGE1_DONE",
        "rc": 0,
        "calls": total_calls,
        "failures": total_failures,
        "models_loaded": len(rows_by_model),
        "total_dialogues": len(feature_rows_all),
        "max_selfcheck_abs_err": f"{max_err:.6f}",
        "grading_fail_rate": f"{fail_rate:.6f}",
        "dup_rows_excluded": len(dup_set),
    }
    for mk in MODEL_ORDER:
        if mk in t1:
            machine_fields[f"{mk}_ever_solved_rate"] = f"{t1[mk]['ever_solved']['solved']['share']:.4f}"
            machine_fields[f"{mk}_ever_solved_dt"] = _fmt_num(
                t1[mk]["ever_solved"]["solved"]["delta_transfer"]["mean"], True
            )
    machine_fields["elapsed_sec"] = f"{elapsed:.2f}"
    _print_machine_summary(machine_fields)
    return 0, summary


def main() -> int:
    from training.routeA_reward.stage2_dev_sim import (
        DEFAULT_BASE,
        resolve_local_model,
        verify_model_dir,
        verify_packages,
    )

    ap = argparse.ArgumentParser(description="T-050 CPU-only Author-494 solve-status split runner.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--skip-pkg-check", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    pkg_versions: dict[str, Optional[str]] = {}
    if not args.skip_pkg_check:
        pkgs = verify_packages()
        pkg_versions = dict(pkgs)
        assert_frozen_grader_versions(pkgs)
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
        base=base,
        tokenizer=tokenizer,
        seed=args.seed,
        bootstrap_draws=args.bootstrap_draws,
        pkg_versions=pkg_versions,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
