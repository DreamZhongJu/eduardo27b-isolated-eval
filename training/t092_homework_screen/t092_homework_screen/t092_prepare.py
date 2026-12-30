"""Prepare non-test calibration & screening JSONL inputs for J-001 (with optional local supplement solve).

Strictly read-only on source datasets:
- Never accesses test sets (hard-checked via assert_not_test_path).
- Never reads or copies student score columns (strictly reads `extra_info` only from parquet).
- Never computes file hashes or byte-by-byte comparisons.
- Outputs server-local 0600 JSONL + counts-only summary.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from t092_homework_screen.t092_client import supplement_solve_one
from t092_homework_screen.t092_core import (
    assert_no_text_leak_in_summary,
    assert_not_test_path,
    check_author_overlap_3way,
    is_answer_only_solution,
    normalize_t023_text,
    parse_variants_field,
    read_jsonl,
    write_json_0600,
    write_jsonl_0600,
)


def _read_extra_info_rows(path: Path) -> List[Dict[str, Any]]:
    assert_not_test_path(path)
    suf = path.suffix.lower()
    if suf == ".parquet":
        import pyarrow.parquet as pq

        schema_names = pq.read_schema(str(path)).names
        if "extra_info" not in schema_names:
            raise ValueError("missing_extra_info_column_in_parquet")
        tbl = pq.read_table(str(path), columns=["extra_info"])
        out: List[Dict[str, Any]] = []
        for item in tbl.to_pylist():
            ei = item.get("extra_info") if isinstance(item, Mapping) else None
            if isinstance(ei, str):
                ei = json.loads(ei)
            if not isinstance(ei, Mapping):
                raise ValueError("extra_info_row_not_mapping")
            out.append(dict(ei))
        return out
    if suf in (".jsonl", ".ndjson"):
        return read_jsonl(path)
    raise ValueError(f"unsupported_format:{suf}")


def _load_verified_ref_map(path: Path) -> Dict[str, str]:
    assert_not_test_path(path)
    out: Dict[str, str] = {}
    for r in read_jsonl(path):
        sid = str(r.get("source_id") or r.get("problem_id") or "").strip()
        if not sid or r.get("verified") is not True:
            continue
        payload = r.get("_solution_payload") if isinstance(r.get("_solution_payload"), Mapping) else {}
        sol = str(
            r.get("ref_solution")
            or payload.get("ground_truth_solution")
            or r.get("selected_solution")
            or r.get("solution")
            or ""
        ).strip()
        ans = r.get("source_answer") or r.get("answer")
        if sol and not is_answer_only_solution(sol, ans):
            out[sid] = sol
    return out


def prepare_calibration_inputs(
    *,
    val_path: Path,
    dev_ref_path: Path,
    author_lookup_path: Path,
    out_dir: Path,
    smoke_count: int = 4,
    solver_fn: Optional[Callable[[str], str]] = None,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """Assemble dev author calibration pairs (94 + 4 smoke) strictly without student scores."""
    for p in (val_path, dev_ref_path, author_lookup_path, out_dir):
        assert_not_test_path(p)

    val_rows = _read_extra_info_rows(val_path)
    ref_map = _load_verified_ref_map(dev_ref_path)
    author_lookup = json.loads(author_lookup_path.read_text(encoding="utf-8"))
    if not isinstance(author_lookup, Mapping):
        raise ValueError("author_lookup_must_be_mapping")

    pairs: List[Dict[str, Any]] = []
    counts: Counter = Counter()
    seen_sids: Set[str] = set()
    solver_calls = 0
    solver_failures = 0

    for r in val_rows:
        sid = str(r.get("source_id") or r.get("problem_id") or "").strip()
        if not sid or sid in seen_sids:
            continue
        auth = author_lookup.get(sid)
        if not isinstance(auth, Mapping):
            counts["missing_author_lookup"] += 1
            continue
        ex_text = str(r.get("problem") or r.get("source_problem") or "").strip()
        ex_ans = r.get("answer") if r.get("answer") is not None else r.get("source_answer")
        hw_text = str(auth.get("transfer_problem") or "").strip()
        hw_ans = auth.get("transfer_answer")
        if not ex_text or not hw_text:
            counts["missing_problem_text"] += 1
            continue
        if ex_ans is None or str(ex_ans).strip() == "" or hw_ans is None or str(hw_ans).strip() == "":
            counts["missing_answer"] += 1
            continue

        ex_sol = ref_map.get(sid, "")
        if not ex_sol and solver_fn is not None:
            sr = supplement_solve_one(
                problem_text=ex_text,
                known_answer=str(ex_ans),
                solver_fn=solver_fn,
                verify_fn=verify_fn,
            )
            solver_calls += int(sr["calls"])
            solver_failures += int(sr["tech_failures"])
            if sr["status"] == "verified":
                ex_sol = str(sr["solution"])
                counts["supplemented_example_sol"] += 1
            else:
                counts[f"example_sol_{sr['status']}"] += 1
        elif not ex_sol:
            counts["missing_example_sol"] += 1

        hw_sol = str(auth.get("transfer_solution") or auth.get("solution") or "").strip()
        if hw_sol and is_answer_only_solution(hw_sol, hw_ans):
            hw_sol = ""
            counts["dropped_answer_only_hw_sol"] += 1
        if not hw_sol and solver_fn is not None:
            sr = supplement_solve_one(
                problem_text=hw_text,
                known_answer=str(hw_ans),
                solver_fn=solver_fn,
                verify_fn=verify_fn,
            )
            solver_calls += int(sr["calls"])
            solver_failures += int(sr["tech_failures"])
            if sr["status"] == "verified":
                hw_sol = str(sr["solution"])
                counts["supplemented_hw_sol"] += 1
            else:
                counts[f"hw_sol_{sr['status']}"] += 1
        elif not hw_sol:
            counts["missing_hw_sol"] += 1

        seen_sids.add(sid)
        pairs.append(
            {
                "pair_id": f"auth_{sid}",
                "source_id": sid,
                "example_sid": sid,
                "homework_sid": sid,
                "example": ex_text,
                "example_solution": ex_sol,
                "example_answer": str(ex_ans).strip(),
                "homework": hw_text,
                "homework_solution": hw_sol,
                "homework_answer": str(hw_ans).strip(),
            }
        )

    pairs.sort(key=lambda x: x["source_id"])
    full_path = out_dir / "dev_author_94.jsonl"
    smoke_path = out_dir / "dev_author_smoke.jsonl"
    n_full = write_jsonl_0600(full_path, pairs, allow_overwrite=allow_overwrite)
    n_smoke = write_jsonl_0600(smoke_path, pairs[: max(0, int(smoke_count))], allow_overwrite=allow_overwrite)
    ready_both_sol = sum(1 for p in pairs if p["example_solution"] and p["homework_solution"])

    summary = {
        "status": "T092_PREPARE_CALIB_OK",
        "rc": 0,
        "calls": solver_calls,
        "failures": solver_failures,
        "total_pairs": n_full,
        "smoke_pairs": n_smoke,
        "ready_both_solutions": ready_both_sol,
        "counts": {k: int(v) for k, v in sorted(counts.items())},
    }
    assert_no_text_leak_in_summary(summary)
    write_json_0600(out_dir / "prepare_calib_summary.json", summary, allow_overwrite=allow_overwrite)
    return summary
