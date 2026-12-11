"""T-054 W1 runner: input preflight + Stage 1 trace-proxy analysis (CPU only, 0 GPU).

Read-only on every pre-existing run directory. Never prints or writes problem statements,
reference answers, or student/tutor utterances: only ids, counts, ratios and statistics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.context_mining.analysis import (  # noqa: E402
    extract_cell_gw,
    within_problem_ols_regression,
)
from training.context_mining.features import (  # noqa: E402
    CachedMathGrader,
    extract_student_turn_candidate,
)
from training.context_mining.mining_runner import assert_no_forbidden_text_leak  # noqa: E402
from training.trace_proxy.analysis_ext import (  # noqa: E402
    defect_remedy_gain,
    paired_condition_gap,
    paired_gain_difference,
)
from training.trace_proxy.inventory_ext import T054_RUN_SPECS, load_all_runs  # noqa: E402
from training.trace_proxy.proxy_metrics import (  # noqa: E402
    DEFECT_VERBOSE_TOKENS,
    compute_proxy_metrics,
    compute_schema_coverage,
    extract_final_student_solution,
    structure_flags,
)

# ---------------------------------------------------------------------------
# Pre-registered gates / anchors (fixed before any data is read).
# ---------------------------------------------------------------------------
EXTRACT_MISSING_STOP_RATE = 0.05
GRADING_FAIL_STOP_RATE = 0.01

ANCHOR_SW_MINUS_C3 = {
    "self_all": {"point": 0.0142, "lo": 0.0024, "hi": 0.0262, "n": 492},
    "author_all": {"point": 0.0284, "lo": 0.0119, "hi": 0.0451, "n": 492},
}

SW_CONDITION = ("t042_probe_c_dev100", "SW")
C3_CONDITION = ("t038_stage3_full_20261203_233618", "C3")

SCORE_CELLS: tuple[str, ...] = (
    "self_all",
    "self_both_gates",
    "author_all",
    "author_both_gates",
)
PRIMARY_CELLS: tuple[str, ...] = ("self_all", "author_all")

DEFECT_FLAGS: tuple[str, ...] = (
    "defect_missing_key_steps",
    "defect_wrong_conclusion",
    "defect_unclosed",
    "defect_verbose",
)

SCHEMA_CANDIDATE_RELPATHS: tuple[str, ...] = (
    "runs/t042_stage1_dev94_v2/stage1a/qualified_schemas.jsonl",
    "runs/t042_stage1_dev94/stage1a/qualified_schemas.jsonl",
    "runs/t042_smoke_run2/stage1a/qualified_schemas.jsonl",
)
REF_SOLUTION_CANDIDATE_RELPATHS: tuple[str, ...] = (
    "runs/t042_smoke_run2/selfsolve/ref_solutions.jsonl",
)

# SHA-256 of the T-042 artefacts as recorded in 组织/结果/T-042_阶段1.md (89/94 qualified; 94 ref solutions).
EXPECTED_SCHEMA_SHA256 = "ad47d801e7415ffd6f265a500aae549f3e4251b5894de3c3205e3592e34faec1"
EXPECTED_REF_SHA256 = "2816082b0eb4136b5716c2d217e46e7aeedf84a90900ea25e07636ad08a35279"

MIN_FORBIDDEN_LEN = 12


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _fmt_num(val: Optional[float], signed: bool = False) -> str:
    if val is None:
        return "None"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _fmt_ci(lo: Optional[float], hi: Optional[float]) -> str:
    if lo is None or hi is None:
        return "[None, None]"
    return f"[{lo:+.4f}, {hi:+.4f}]"


def verify_grader_versions() -> dict[str, Optional[str]]:
    import importlib.metadata as md

    out: dict[str, Optional[str]] = {}
    for pkg in ("math-verify", "latex2sympy2-extended", "latex2sympy2"):
        try:
            out[pkg] = md.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def assert_grader_versions(pkgs: Mapping[str, Optional[str]]) -> None:
    if pkgs.get("math-verify") != "0.8.0" or pkgs.get("latex2sympy2-extended") != "1.10.2":
        raise RuntimeError(f"Frozen grader version mismatch: {dict(pkgs)}")


def assert_artefact_hashes(schema_sha: Optional[str], ref_sha: Optional[str]) -> None:
    """Stop line: the pinned T-042 artefacts must be the ones the card names."""
    if schema_sha != EXPECTED_SCHEMA_SHA256:
        raise RuntimeError(
            f"qualified_schemas.jsonl sha256 mismatch: got={schema_sha} "
            f"expected={EXPECTED_SCHEMA_SHA256}"
        )
    if ref_sha != EXPECTED_REF_SHA256:
        raise RuntimeError(
            f"ref_solutions.jsonl sha256 mismatch: got={ref_sha} "
            f"expected={EXPECTED_REF_SHA256}"
        )


def load_jsonl_by_key(path: Path, key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            pid = str(row.get(key) or "")
            if pid:
                out[pid] = row
    return out


def load_ref_solutions(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            pid = str(row.get("problem_id") or row.get("source_id") or "")
            sol = str(
                row.get("ground_truth_solution")
                or row.get("solution")
                or row.get("reference_solution")
                or ""
            ).strip()
            if pid and sol:
                out[pid] = sol
    return out


def resolve_candidate(base: Path, relpaths: Sequence[str]) -> Optional[Path]:
    for rel in relpaths:
        cand = base / rel
        if cand.is_file():
            return cand
    return None


def _sentinel_strings(rows: Sequence[Mapping[str, Any]], limit: int = 300) -> list[str]:
    """Sample real answer / solution strings (in memory only) for the runtime leak sentinel."""
    out: list[str] = []
    for r in rows:
        for val in (r.get("source_answer"), r.get("_final_text")):
            s = str(val or "").strip()
            if len(s) >= MIN_FORBIDDEN_LEN:
                out.append(s[:80])
        if len(out) >= limit:
            break
    return out


def scan_named_files(
    root: Path, basenames: Sequence[str], *, max_depth: int = 4, limit: int = 20
) -> list[str]:
    """Names-only scan used to diagnose pre-registered schema / reference-solution paths."""
    wanted = set(basenames)
    found: list[str] = []
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack and len(found) < limit:
        cur, depth = stack.pop()
        try:
            children = sorted(cur.iterdir())
        except OSError:
            continue
        for child in children:
            if child.is_dir():
                if child.name.startswith(".") or child.name in ("transcripts", "__pycache__"):
                    continue
                if depth + 1 <= max_depth:
                    stack.append((child, depth + 1))
            elif child.name in wanted:
                found.append(str(child.relative_to(root)))
                if len(found) >= limit:
                    break
    return sorted(found)


def _emit(lines: list[str], forbidden: Sequence[str], log_path: Optional[Path]) -> None:
    blob = "\n".join(lines)
    for needle in forbidden:
        if needle and needle in blob:
            raise AssertionError(f"Privacy leak detected in console/log output (len={len(needle)})")
    print(blob, flush=True)
    if log_path is not None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(blob + "\n")
        os.chmod(log_path, 0o600)


# ---------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------
def run_preflight(
    *,
    run_dir: Path,
    runs_root: Path,
    base: Path,
    answers_by_sid: Mapping[str, str],
    pkg_versions: Mapping[str, Optional[str]],
    run_specs: Sequence[Mapping[str, Any]] = T054_RUN_SPECS,
) -> tuple[int, dict[str, Any]]:
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows, entries, metas = load_all_runs(
        runs_root, dev_source_ids=set(answers_by_sid.keys()), run_specs=run_specs
    )

    cond_stats: dict[str, dict[str, Any]] = {}
    for r in rows:
        key = f"{r['run_dir_name']}::{r['condition']}"
        st = cond_stats.setdefault(
            key,
            {
                "n_rows": 0,
                "n_with_final_solution": 0,
                "n_think_open": 0,
                "n_think_unbalanced": 0,
                "n_has_boxed": 0,
                "n_answer_extractable": 0,
                "n_student_turns_missing": 0,
            },
        )
        st["n_rows"] += 1
        final_text = extract_final_student_solution(r["messages"])
        if final_text is None:
            st["n_student_turns_missing"] += 1
            continue
        st["n_with_final_solution"] += 1
        flags = structure_flags(final_text)
        if flags["think_open"] or flags["think_close"]:
            st["n_think_open"] += 1
        if not flags["think_balanced"]:
            st["n_think_unbalanced"] += 1
        if flags["has_boxed"]:
            st["n_has_boxed"] += 1
        cand, _src, _raw = extract_student_turn_candidate(final_text)
        if cand:
            st["n_answer_extractable"] += 1

    schema_path = resolve_candidate(base, SCHEMA_CANDIDATE_RELPATHS)
    ref_path = resolve_candidate(base, REF_SOLUTION_CANDIDATE_RELPATHS)
    schemas = load_jsonl_by_key(schema_path, "problem_id") if schema_path else {}
    refs = load_ref_solutions(ref_path) if ref_path else {}

    row_sids = {str(r["source_id"]) for r in rows}
    answer_sids = set(answers_by_sid.keys())

    schema_sha = file_sha256(schema_path) if schema_path else None
    ref_sha = file_sha256(ref_path) if ref_path else None

    preflight = {
        "status": "PREFLIGHT_DONE",
        "packages": dict(pkg_versions),
        "runs": list(metas),
        "conditions": entries,
        "condition_structure": cond_stats,
        "ref_solutions": {
            "path": str(ref_path) if ref_path else None,
            "sha256": ref_sha,
            "sha256_matches_t042": (ref_sha == EXPECTED_REF_SHA256) if ref_sha else None,
            "n_rows": len(refs),
            "n_overlap_with_segments": len(set(refs.keys()) & row_sids),
            "candidates": scan_named_files(runs_root, ("ref_solutions.jsonl",)),
        },
        "schema": {
            "path": str(schema_path) if schema_path else None,
            "sha256": schema_sha,
            "sha256_matches_t042": (schema_sha == EXPECTED_SCHEMA_SHA256) if schema_sha else None,
            "n_rows": len(schemas),
            "n_overlap_with_segments": len(set(schemas.keys()) & row_sids),
            "n_overlap_with_dev_answers": len(set(schemas.keys()) & answer_sids),
            "candidates": scan_named_files(runs_root, ("qualified_schemas.jsonl",)),
        },
        "segments": {
            "n_rows": len(rows),
            "n_source_ids": len(row_sids),
            "n_missing_answer": sum(1 for r in rows if not (answers_by_sid.get(str(r["source_id"])) or r.get("record_answer"))),
        },
    }
    atomic_write_json(run_dir / "preflight.json", preflight)

    lines: list[str] = []
    lines.append("=== T-054 W1 PREFLIGHT ===")
    for m in metas:
        lines.append(
            f"  dir={m['run_dir_name']} exists={m['run_dir_exists']} "
            f"records={m['records_path']} transcripts={m['transcripts_dir']} pool={m.get('pool')}"
        )
        for name in m.get("dir_listing") or []:
            lines.append(f"      listing: {name}")
        for name in m.get("jsonl_candidates") or []:
            lines.append(f"      jsonl_candidate: {name}")
        if m.get("records_discovered"):
            lines.append("      records_discovered: True")
    for e in entries:
        lines.append(
            f"  task={e['source_task']} dir={e['run_dir_name']} cond={e['condition']} "
            f"dlgs={e['n_dialogues']} probs={e['n_problems']} tx={e['n_with_transcripts']} "
            f"self_gw={e['n_self_wnorm_valid']} author_gw={e['n_author_valid']} "
            f"gates={e['n_both_gates_ok']}/{e['n_with_two_gates']} "
            f"included={e['included']} skip={e['skip_reason']}"
        )
    for key in sorted(cond_stats.keys()):
        st = cond_stats[key]
        lines.append(
            f"  struct {key} rows={st['n_rows']} final={st['n_with_final_solution']} "
            f"think_tags={st['n_think_open']} think_unbalanced={st['n_think_unbalanced']} "
            f"boxed={st['n_has_boxed']} answer_extractable={st['n_answer_extractable']}"
        )
    lines.append(
        f"  schema path={preflight['schema']['path']} rows={preflight['schema']['n_rows']} "
        f"overlap_segments={preflight['schema']['n_overlap_with_segments']} "
        f"sha256_matches_t042={preflight['schema']['sha256_matches_t042']}"
    )
    for cand in preflight["schema"]["candidates"]:
        lines.append(f"      schema_candidate: {cand}")
    lines.append(
        f"  ref_solutions path={preflight['ref_solutions']['path']} "
        f"rows={preflight['ref_solutions']['n_rows']} "
        f"overlap_segments={preflight['ref_solutions']['n_overlap_with_segments']} "
        f"sha256_matches_t042={preflight['ref_solutions']['sha256_matches_t042']}"
    )
    for cand in preflight["ref_solutions"]["candidates"]:
        lines.append(f"      ref_candidate: {cand}")
    lines.append(
        f"  segments rows={preflight['segments']['n_rows']} "
        f"source_ids={preflight['segments']['n_source_ids']} "
        f"missing_answer={preflight['segments']['n_missing_answer']}"
    )
    lines.append(f"status: {preflight['status']}")
    lines.append("rc: 0")
    lines.append("calls: 0")
    lines.append("failures: 0")
    lines.append(f"segments_total: {preflight['segments']['n_rows']}")
    lines.append(f"usable_conditions: {sum(1 for e in entries if e['included'])}")
    lines.append(f"schema_rows: {preflight['schema']['n_rows']}")
    lines.append(f"ref_solution_rows: {preflight['ref_solutions']['n_rows']}")

    _emit(lines, [], run_dir / "preflight.log")
    return 0, preflight


def reference_solution_anchor(
    refs: Mapping[str, str],
    schemas: Mapping[str, Mapping[str, Any]],
    answers_by_sid: Mapping[str, str],
    grader: Any,
) -> dict[str, Any]:
    """Same deterministic metrics evaluated on the 27B canonical solutions (calibration only)."""
    n = 0
    n_with_schema = 0
    covs: list[float] = []
    expr_covs: list[float] = []
    n_correct = 0
    n_boxed = 0
    n_struct_ok = 0
    for pid, sol in sorted(refs.items()):
        ans = answers_by_sid.get(pid)
        if ans is None:
            continue
        n += 1
        cov = compute_schema_coverage(schemas.get(pid), sol)
        if cov["schema_cov"] is not None:
            n_with_schema += 1
            covs.append(float(cov["schema_cov"]))
        if cov["milestone_expr_cov"] is not None:
            expr_covs.append(float(cov["milestone_expr_cov"]))
        flags = structure_flags(sol)
        if flags["has_boxed"]:
            n_boxed += 1
        if flags["struct_ok"]:
            n_struct_ok += 1
        cand, _src, _raw = extract_student_turn_candidate(sol)
        if cand:
            ok, _fail = grader.grade(cand, ans)
            if ok:
                n_correct += 1
    return {
        "n_ref_solutions": n,
        "n_with_schema": n_with_schema,
        "mean_schema_cov": (sum(covs) / len(covs)) if covs else None,
        "mean_milestone_expr_cov": (sum(expr_covs) / len(expr_covs)) if expr_covs else None,
        "final_answer_correct_rate": (n_correct / n) if n else None,
        "has_boxed_rate": (n_boxed / n) if n else None,
        "struct_ok_rate": (n_struct_ok / n) if n else None,
    }


# ---------------------------------------------------------------------------
# stage 1
# ---------------------------------------------------------------------------
def run_stage1(
    *,
    run_dir: Path,
    runs_root: Path,
    answers_by_sid: Mapping[str, str],
    schemas_by_pid: Mapping[str, Mapping[str, Any]],
    ref_solutions_by_pid: Mapping[str, str],
    tokenizer: Any,
    grader: Any,
    pkg_versions: Mapping[str, Optional[str]],
    seed: int = 42,
    bootstrap_draws: int = 10000,
    run_specs: Sequence[Mapping[str, Any]] = T054_RUN_SPECS,
    verbose_threshold: int = DEFECT_VERBOSE_TOKENS,
) -> tuple[int, dict[str, Any]]:
    t0 = time.monotonic()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    log_path = run_dir / "stage1.log"

    rows, entries, metas = load_all_runs(
        runs_root, dev_source_ids=set(answers_by_sid.keys()), run_specs=run_specs
    )

    n_rows = len(rows)
    grading_calls = 0
    grading_failures = 0
    n_missing_final = 0
    n_missing_answer = 0
    n_missing_schema = 0

    for r in rows:
        sid = str(r["source_id"])
        ans = answers_by_sid.get(sid) or r.get("record_answer")
        r["source_answer"] = ans
        if not ans:
            n_missing_answer += 1
        schema_row = schemas_by_pid.get(sid)
        if schema_row is None:
            n_missing_schema += 1
        metrics = compute_proxy_metrics(
            r["messages"],
            source_answer=ans,
            schema_row=schema_row,
            tokenizer=tokenizer,
            grader=grader,
            verbose_threshold=verbose_threshold,
        )
        r["_final_text"] = extract_final_student_solution(r["messages"])
        r.update(metrics.to_dict())
        grading_calls += int(metrics.grading_calls)
        grading_failures += int(metrics.grading_failures)
        if not metrics.has_final_solution:
            n_missing_final += 1

    forbidden = _sentinel_strings(rows)
    for r in rows:
        for key in ("messages", "record_answer", "source_answer", "_final_text"):
            r.pop(key, None)

    cond_struct: dict[str, dict[str, int]] = {}
    for r in rows:
        key = f"{r['run_dir_name']}::{r['condition']}"
        st = cond_struct.setdefault(
            key,
            {
                "n_rows": 0,
                "n_final": 0,
                "n_think_tags": 0,
                "n_think_unbalanced": 0,
                "n_boxed": 0,
                "n_struct_ok": 0,
                "n_schema_available": 0,
                "n_answer_available": 0,
            },
        )
        st["n_rows"] += 1
        st["n_final"] += int(bool(r.get("has_final_solution")))
        st["n_think_tags"] += int((int(r.get("think_open") or 0) + int(r.get("think_close") or 0)) > 0)
        st["n_think_unbalanced"] += int(not bool(r.get("think_balanced", True)))
        st["n_boxed"] += int(bool(r.get("has_boxed")))
        st["n_struct_ok"] += int(bool(r.get("struct_ok")))
        st["n_schema_available"] += int(bool(r.get("schema_available")))
        st["n_answer_available"] += int(r.get("final_answer_correct") is not None)

    extract_missing_rate = (n_missing_final / n_rows) if n_rows else 1.0
    grading_fail_rate = (grading_failures / grading_calls) if grading_calls else 0.0

    summary: dict[str, Any] = {
        "status": "T054_W1_STAGE1_RUNNING",
        "rc": 0,
        "packages": dict(pkg_versions),
        "inventory": entries,
        "runs": list(metas),
        "condition_structure": cond_struct,
        "counts": {
            "n_rows": n_rows,
            "n_usable_conditions": sum(1 for e in entries if e["included"]),
            "n_missing_final_solution": n_missing_final,
            "extract_missing_rate": extract_missing_rate,
            "n_missing_answer": n_missing_answer,
            "n_missing_schema": n_missing_schema,
            "grading_calls": grading_calls,
            "grading_failures": grading_failures,
            "grading_fail_rate": grading_fail_rate,
        },
        "thresholds": {
            "extract_missing_stop_rate": EXTRACT_MISSING_STOP_RATE,
            "grading_fail_stop_rate": GRADING_FAIL_STOP_RATE,
            "verbose_tokens": verbose_threshold,
        },
    }

    stop_status: Optional[str] = None
    if n_rows == 0:
        stop_status = "T054_W1_STOP_NO_SEGMENTS"
    elif extract_missing_rate > EXTRACT_MISSING_STOP_RATE:
        stop_status = "T054_W1_STOP_EXTRACT_MISSING"
    elif grading_fail_rate > GRADING_FAIL_STOP_RATE:
        stop_status = "T054_W1_STOP_GRADING_FAIL"

    if stop_status is not None:
        summary["status"] = stop_status
        summary["rc"] = 3
        atomic_write_json(run_dir / "t054_w1_summary.json", summary)
        lines = [
            "=== T-054 W1 STAGE 1 STOPPED ===",
            f"  rows={n_rows} missing_final={n_missing_final} "
            f"extract_missing_rate={extract_missing_rate:.6f} "
            f"grading_calls={grading_calls} grading_failures={grading_failures} "
            f"grading_fail_rate={grading_fail_rate:.6f}",
        ]
        lines.append(f"status: {stop_status}")
        lines.append("rc: 3")
        lines.append(f"calls: {grading_calls}")
        lines.append(f"failures: {grading_failures}")
        lines.append(f"extract_missing_rate: {extract_missing_rate:.6f}")
        lines.append(f"grading_fail_rate: {grading_fail_rate:.6f}")
        _emit(lines, forbidden, log_path)
        return 3, summary

    # ---------------- task 1 ----------------
    task1: dict[str, Any] = {}
    for cell in SCORE_CELLS:
        task1[cell] = {
            "full": within_problem_ols_regression(
                rows,
                feature_keys=["proxy_full"],
                cell=cell,
                only_final_correct=False,
                seed=seed,
                draws=bootstrap_draws,
            ),
            "schema_only": within_problem_ols_regression(
                rows,
                feature_keys=["proxy_schema_only"],
                cell=cell,
                only_final_correct=False,
                seed=seed,
                draws=bootstrap_draws,
            ),
            "bc_only": within_problem_ols_regression(
                rows,
                feature_keys=["proxy_bc"],
                cell=cell,
                only_final_correct=False,
                seed=seed,
                draws=bootstrap_draws,
            ),
            "components": within_problem_ols_regression(
                rows,
                feature_keys=["schema_cov", "final_answer_correct", "struct_ok"],
                cell=cell,
                only_final_correct=False,
                seed=seed,
                draws=bootstrap_draws,
            ),
            "aux": within_problem_ols_regression(
                rows,
                feature_keys=["schema_recall_mean", "milestone_expr_cov"],
                cell=cell,
                only_final_correct=False,
                seed=seed,
                draws=bootstrap_draws,
            ),
        }

    # SW - C3 prediction (external anchor from the 492-problem test set)
    sw_dir, sw_cond = SW_CONDITION
    c3_dir, c3_cond = C3_CONDITION
    prediction: dict[str, Any] = {}
    for cell in PRIMARY_CELLS:
        anchor = ANCHOR_SW_MINUS_C3[cell]
        entry: dict[str, Any] = {"anchor": dict(anchor)}
        for version in ("full", "schema_only"):
            reg = task1[cell][version]
            coef = reg["coefficients"].get(
                "proxy_full" if version == "full" else "proxy_schema_only", {}
            )
            slope_raw = coef.get("slope_per_raw_unit")
            gap = paired_condition_gap(
                rows,
                cond_a=sw_cond,
                cond_b=c3_cond,
                value_key="proxy_full" if version == "full" else "proxy_schema_only",
                run_dir_a=sw_dir,
                run_dir_b=c3_dir,
                seed=seed,
                draws=bootstrap_draws,
            )
            predicted = (
                float(slope_raw) * float(gap["diff"])
                if slope_raw is not None and gap["diff"] is not None
                else None
            )
            in_interval = (
                bool(anchor["lo"] <= predicted <= anchor["hi"]) if predicted is not None else False
            )
            same_sign = (
                bool((predicted > 0) == (anchor["point"] > 0)) if predicted is not None else False
            )
            entry[version] = {
                "slope_per_raw_unit": slope_raw,
                "proxy_gap_sw_minus_c3": gap["diff"],
                "proxy_gap_ci": [gap["ci_lo"], gap["ci_hi"]],
                "n_problems": gap["n_problems"],
                "predicted_sw_minus_c3": predicted,
                "in_anchor_interval": in_interval,
                "same_sign_as_anchor": same_sign,
            }
        entry["measured_dev_sw_minus_c3"] = paired_condition_gap(
            rows,
            cond_a=sw_cond,
            cond_b=c3_cond,
            cell=cell,
            run_dir_a=sw_dir,
            run_dir_b=c3_dir,
            seed=seed,
            draws=bootstrap_draws,
        )
        prediction[cell] = entry

    # ---------------- task 2 ----------------
    task2: dict[str, Any] = {"gains": {}, "pairwise": {}}
    for flag in DEFECT_FLAGS:
        task2["gains"][flag] = {
            cell: defect_remedy_gain(
                rows, flag_key=flag, cell=cell, seed=seed, draws=bootstrap_draws
            )
            for cell in PRIMARY_CELLS
        }
    for cell in PRIMARY_CELLS:
        pairs: list[dict[str, Any]] = []
        for i in range(len(DEFECT_FLAGS)):
            for j in range(i + 1, len(DEFECT_FLAGS)):
                pairs.append(
                    paired_gain_difference(
                        rows,
                        flag_a=DEFECT_FLAGS[i],
                        flag_b=DEFECT_FLAGS[j],
                        cell=cell,
                        seed=seed,
                        draws=bootstrap_draws,
                    )
                )
        task2["pairwise"][cell] = pairs

    # ---------------- verdicts ----------------
    def _ci_excludes_zero(coef: Mapping[str, Any]) -> Optional[bool]:
        lo, hi = coef.get("ci_lo"), coef.get("ci_hi")
        if lo is None or hi is None:
            return None
        return bool(lo > 0 or hi < 0)

    verdicts: dict[str, Any] = {}
    for cell in PRIMARY_CELLS:
        full_coef = task1[cell]["full"]["coefficients"].get("proxy_full", {})
        schema_coef = task1[cell]["schema_only"]["coefficients"].get("proxy_schema_only", {})
        ci_ok = _ci_excludes_zero(full_coef)
        pred = prediction[cell]["full"]
        verdicts[cell] = {
            "full_ci_excludes_zero": ci_ok,
            "full_predicted_sw_minus_c3": pred["predicted_sw_minus_c3"],
            "full_pred_in_anchor_interval": pred["in_anchor_interval"],
            "full_pred_same_sign": pred["same_sign_as_anchor"],
            "schema_only_ci_excludes_zero": _ci_excludes_zero(schema_coef),
        }
        verdicts[cell]["task1_holds"] = bool(
            ci_ok is True
            and pred["in_anchor_interval"]
            and pred["same_sign_as_anchor"]
        )

    any_pair_excludes_zero = False
    for cell in PRIMARY_CELLS:
        for p in task2["pairwise"][cell]:
            if p["ci_lo"] is not None and p["ci_hi"] is not None:
                if p["ci_lo"] > 0 or p["ci_hi"] < 0:
                    any_pair_excludes_zero = True

    summary["task1"] = task1
    summary["task1_prediction"] = prediction
    summary["task2"] = task2
    summary["reference_solution_anchor"] = reference_solution_anchor(
        ref_solutions_by_pid, schemas_by_pid, answers_by_sid, grader
    )
    summary["verdicts"] = verdicts
    summary["task2_any_pair_excludes_zero"] = any_pair_excludes_zero
    summary["elapsed_sec"] = round(time.monotonic() - t0, 2)
    summary["status"] = "T054_W1_STAGE1_DONE"

    assert_no_forbidden_text_leak(summary, forbidden)
    atomic_write_json(run_dir / "t054_w1_summary.json", summary)
    atomic_write_jsonl(
        run_dir / "segment_metrics.jsonl",
        [
            {
                "run_dir_name": r["run_dir_name"],
                "condition": r["condition"],
                "source_id": r["source_id"],
                "dialogue_idx": r["dialogue_idx"],
                **{k: v for k, v in r.items() if k not in ("_final_text",)},
            }
            for r in rows
        ],
    )

    # ---------------- console ----------------
    lines: list[str] = []
    lines.append("=== T-054 W1 INVENTORY ===")
    for e in entries:
        lines.append(
            f"  task={e['source_task']} dir={e['run_dir_name']} cond={e['condition']} "
            f"dlgs={e['n_dialogues']} probs={e['n_problems']} tx={e['n_with_transcripts']} "
            f"self_gw={e['n_self_wnorm_valid']} author_gw={e['n_author_valid']} "
            f"gates={e['n_both_gates_ok']}/{e['n_with_two_gates']} "
            f"included={e['included']} skip={e['skip_reason']}"
        )
    c = summary["counts"]
    lines.append(
        f"  rows={c['n_rows']} missing_final={c['n_missing_final_solution']} "
        f"missing_answer={c['n_missing_answer']} missing_schema={c['n_missing_schema']}"
    )
    for key in sorted(cond_struct.keys()):
        st = cond_struct[key]
        lines.append(
            f"  struct {key} rows={st['n_rows']} final={st['n_final']} "
            f"think_tags={st['n_think_tags']} think_unbalanced={st['n_think_unbalanced']} "
            f"boxed={st['n_boxed']} struct_ok={st['n_struct_ok']} "
            f"schema_avail={st['n_schema_available']} answer_avail={st['n_answer_available']}"
        )

    for version, label in (
        ("full", "TASK 1 / FULL PROXY (schema_cov + final_answer + struct)"),
        ("schema_only", "TASK 1 / SCHEMA-COVERAGE ONLY"),
        ("bc_only", "TASK 1 / AUX: ANSWER+STRUCT ONLY (no schema)"),
    ):
        lines.append(f"=== {label} ===")
        for cell in SCORE_CELLS:
            reg = task1[cell][version]
            key = {
                "full": "proxy_full",
                "schema_only": "proxy_schema_only",
                "bc_only": "proxy_bc",
            }[version]
            coef = reg["coefficients"].get(key, {})
            lines.append(
                f"  cell={cell} beta_per_1sd={_fmt_num(coef.get('beta_per_1sd'), True)} "
                f"ci={_fmt_ci(coef.get('ci_lo'), coef.get('ci_hi'))} "
                f"slope_raw={_fmt_num(coef.get('slope_per_raw_unit'), True)} "
                f"n_problems={reg['n_problems']} n_dialogues={reg['n_dialogues']} "
                f"r2_within={_fmt_num(reg.get('r2_within'))}"
            )

    lines.append("=== TASK 1 / COMPONENT REGRESSION (schema_cov, final_answer, struct_ok) ===")
    for cell in SCORE_CELLS:
        reg = task1[cell]["components"]
        for fk in ("schema_cov", "final_answer_correct", "struct_ok"):
            coef = reg["coefficients"].get(fk, {})
            lines.append(
                f"  cell={cell} feat={fk} beta_per_1sd={_fmt_num(coef.get('beta_per_1sd'), True)} "
                f"ci={_fmt_ci(coef.get('ci_lo'), coef.get('ci_hi'))}"
            )

    lines.append("=== TASK 1 / SW - C3 PREDICTION vs 492-PROBLEM ANCHOR ===")
    for cell in PRIMARY_CELLS:
        p = prediction[cell]
        a = p["anchor"]
        for version in ("full", "schema_only"):
            v = p[version]
            lines.append(
                f"  cell={cell} version={version} slope_raw={_fmt_num(v['slope_per_raw_unit'], True)} "
                f"proxy_gap={_fmt_num(v['proxy_gap_sw_minus_c3'], True)} "
                f"n_problems={v['n_problems']} predicted={_fmt_num(v['predicted_sw_minus_c3'], True)} "
                f"anchor=[{a['lo']:+.4f}, {a['hi']:+.4f}] "
                f"in_interval={v['in_anchor_interval']} same_sign={v['same_sign_as_anchor']}"
            )
        m = p["measured_dev_sw_minus_c3"]
        lines.append(
            f"  cell={cell} measured_dev_sw_minus_c3={_fmt_num(m['diff'], True)} "
            f"ci={_fmt_ci(m['ci_lo'], m['ci_hi'])} n_problems={m['n_problems']}"
        )

    lines.append("=== TASK 2 / DEFECT REMEDY GAIN (no-defect minus defect, within problem) ===")
    for flag in DEFECT_FLAGS:
        for cell in PRIMARY_CELLS:
            g = task2["gains"][flag][cell]
            lines.append(
                f"  flag={flag} cell={cell} gain={_fmt_num(g['gain'], True)} "
                f"ci={_fmt_ci(g['ci_lo'], g['ci_hi'])} "
                f"mean_no_defect={_fmt_num(g['mean_no_defect'])} "
                f"mean_defect={_fmt_num(g['mean_defect'])} "
                f"n_problems={g['n_problems']} n_defect={g['n_defect']} n_no_defect={g['n_no_defect']}"
            )

    lines.append("=== TASK 2 / PAIRWISE GAIN DIFFERENCE ===")
    for cell in PRIMARY_CELLS:
        for p in task2["pairwise"][cell]:
            lines.append(
                f"  cell={cell} a={p['flag_a']} b={p['flag_b']} diff={_fmt_num(p['diff'], True)} "
                f"ci={_fmt_ci(p['ci_lo'], p['ci_hi'])} n_problems={p['n_problems']}"
            )

    lines.append("=== VERDICTS ===")
    ref_anchor = summary["reference_solution_anchor"]
    lines.append(
        f"  ref_solutions n={ref_anchor['n_ref_solutions']} "
        f"with_schema={ref_anchor['n_with_schema']} "
        f"mean_schema_cov={_fmt_num(ref_anchor['mean_schema_cov'])} "
        f"mean_milestone_expr_cov={_fmt_num(ref_anchor['mean_milestone_expr_cov'])} "
        f"final_correct_rate={_fmt_num(ref_anchor['final_answer_correct_rate'])} "
        f"boxed_rate={_fmt_num(ref_anchor['has_boxed_rate'])} "
        f"struct_ok_rate={_fmt_num(ref_anchor['struct_ok_rate'])}"
    )
    for cell in PRIMARY_CELLS:
        v = verdicts[cell]
        lines.append(
            f"  cell={cell} full_ci_excludes_zero={v['full_ci_excludes_zero']} "
            f"pred_in_anchor={v['full_pred_in_anchor_interval']} "
            f"same_sign={v['full_pred_same_sign']} task1_holds={v['task1_holds']} "
            f"schema_only_ci_excludes_zero={v['schema_only_ci_excludes_zero']}"
        )

    lines.append(f"status: {summary['status']}")
    lines.append("rc: 0")
    lines.append(f"calls: {grading_calls}")
    lines.append(f"failures: {grading_failures}")
    lines.append(f"segments_total: {n_rows}")
    lines.append(f"usable_conditions: {c['n_usable_conditions']}")
    lines.append(f"extract_missing_rate: {extract_missing_rate:.6f}")
    lines.append(f"grading_fail_rate: {grading_fail_rate:.6f}")
    for cell in PRIMARY_CELLS:
        coef = task1[cell]["full"]["coefficients"].get("proxy_full", {})
        lines.append(f"task1_full_beta_{cell}: {_fmt_num(coef.get('beta_per_1sd'), True)}")
        lines.append(
            f"task1_full_ci_{cell}: {_fmt_ci(coef.get('ci_lo'), coef.get('ci_hi'))}"
        )
        scoef = task1[cell]["schema_only"]["coefficients"].get("proxy_schema_only", {})
        lines.append(f"task1_schema_beta_{cell}: {_fmt_num(scoef.get('beta_per_1sd'), True)}")
        lines.append(
            f"task1_schema_ci_{cell}: {_fmt_ci(scoef.get('ci_lo'), scoef.get('ci_hi'))}"
        )
        lines.append(
            f"task1_pred_sw_minus_c3_{cell}: "
            f"{_fmt_num(prediction[cell]['full']['predicted_sw_minus_c3'], True)}"
        )
        lines.append(f"task1_holds_{cell}: {verdicts[cell]['task1_holds']}")
    lines.append(f"task2_any_pair_excludes_zero: {any_pair_excludes_zero}")
    lines.append(f"elapsed_sec: {summary['elapsed_sec']}")

    _emit(lines, forbidden, log_path)
    return 0, summary


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------
def main() -> int:
    from training.routeA_reward.stage2_dev_sim import (
        DEFAULT_BASE,
        resolve_local_model,
        verify_model_dir,
    )
    from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
    from training.context_mining.mining_runner import _load_dev_val_answers

    ap = argparse.ArgumentParser(description="T-054 W1 CPU-only trace-proxy runner.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--verbose-tokens", type=int, default=DEFECT_VERBOSE_TOKENS)
    args = ap.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    runs_root = args.runs_root.resolve() if args.runs_root else (base / "runs")
    run_dir = args.run_dir.resolve()

    pkgs = verify_grader_versions()
    assert_grader_versions(pkgs)
    print(
        f"math_verify_version: {pkgs.get('math-verify')} "
        f"latex2sympy2_extended_version: {pkgs.get('latex2sympy2-extended')}",
        flush=True,
    )

    try:
        answers_by_sid, _val_meta = _load_dev_val_answers(
            args.val_parquet.resolve(), verify_sha256=True
        )
    except Exception as exc:  # noqa: BLE001 - stop line: required input missing / mismatched
        print(f"status: T054_W1_INPUT_MISSING", flush=True)
        print(f"rc: 3", flush=True)
        print(f"failures: 1", flush=True)
        print(f"missing_input: dev_val_parquet path={args.val_parquet}", flush=True)
        print(f"error_type: {type(exc).__name__}", flush=True)
        return 3

    if args.preflight:
        rc, _ = run_preflight(
            run_dir=run_dir,
            runs_root=runs_root,
            base=base,
            answers_by_sid=answers_by_sid,
            pkg_versions=pkgs,
        )
        return rc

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

    tokenizer = AutoTokenizer.from_pretrained(
        str(tok_dir), local_files_only=True, trust_remote_code=False
    )

    schema_path = resolve_candidate(base, SCHEMA_CANDIDATE_RELPATHS)
    ref_path = resolve_candidate(base, REF_SOLUTION_CANDIDATE_RELPATHS)
    if schema_path is None:
        raise RuntimeError(f"qualified schema file not found in {list(SCHEMA_CANDIDATE_RELPATHS)}")
    if ref_path is None:
        raise RuntimeError(
            f"reference solution file not found in {list(REF_SOLUTION_CANDIDATE_RELPATHS)}"
        )
    schemas = load_jsonl_by_key(schema_path, "problem_id")
    refs = load_ref_solutions(ref_path)

    schema_sha = file_sha256(schema_path)
    ref_sha = file_sha256(ref_path)
    print(f"schema_path: {schema_path}", flush=True)
    print(f"schema_sha256_matches_t042: {schema_sha == EXPECTED_SCHEMA_SHA256}", flush=True)
    print(f"ref_solutions_path: {ref_path}", flush=True)
    print(f"ref_solutions_sha256_matches_t042: {ref_sha == EXPECTED_REF_SHA256}", flush=True)

    try:
        assert_artefact_hashes(schema_sha, ref_sha)
    except RuntimeError as exc:  # noqa: BLE001 - stop line: pinned artefact mismatch
        print("status: T054_W1_INPUT_MISMATCH", flush=True)
        print("rc: 3", flush=True)
        print("calls: 0", flush=True)
        print("failures: 1", flush=True)
        print(f"error_type: {type(exc).__name__}", flush=True)
        print(f"mismatch_detail: {exc}", flush=True)
        return 3

    grader = CachedMathGrader()

    rc, _ = run_stage1(
        run_dir=run_dir,
        runs_root=runs_root,
        answers_by_sid=answers_by_sid,
        schemas_by_pid=schemas,
        ref_solutions_by_pid=refs,
        tokenizer=tokenizer,
        grader=grader,
        pkg_versions=pkgs,
        seed=args.seed,
        bootstrap_draws=args.bootstrap_draws,
        verbose_threshold=args.verbose_tokens,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
