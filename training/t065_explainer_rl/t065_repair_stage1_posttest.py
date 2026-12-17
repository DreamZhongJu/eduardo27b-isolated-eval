#!/usr/bin/env python3
"""Pure-CPU repair & completeness audit for interrupted T-065 Stage 1 artifacts (Inbox Item 18)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Optional, Sequence

from training.t065_explainer_rl.t065_core import assert_no_text_leak, assert_paths_safe
from training.t065_explainer_rl.t065_stage1 import stage1_explain_already_complete


def _parse_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("rb") as fh:
        for idx, raw_line in enumerate(fh, start=1):
            txt = raw_line.decode("utf-8")
            if not txt.strip():
                raise ValueError(f"unexpected blank line at {path}:{idx}")
            rows.append(json.loads(txt))
    return rows


def repair_and_verify_stage1_artifacts(
    run_dir: Path,
    *,
    apply: bool = False,
) -> dict[str, Any]:
    """Audit (and optionally repair) Stage 1 posttest_300.jsonl + verify ref & explain files.

    When apply=True:
      1. Creates posttest_300.jsonl.bak (0600) if not already present (refuses to clobber).
      2. Drops ONLY an unparseable trailing line (refuses if any interior line fails JSON parse).
      3. Atomically rewrites posttest_300.jsonl (0600) if modified.
    Reports before/after lines, deduplicated (source_id, slot_idx) count, duplicate keys,
    ref_solutions_300 / explanations_300 integrity, pending slot count, and resume flags.
    """
    run_dir = Path(run_dir)
    assert_paths_safe([run_dir])

    ss_path = run_dir / "selfsolve" / "ref_solutions_300.jsonl"
    exp_path = run_dir / "explanations" / "explanations_300.jsonl"
    pt_path = run_dir / "posttest" / "posttest_300.jsonl"
    bak_path = pt_path.with_name(f"{pt_path.name}.bak")
    meta_path = run_dir / "run_meta.json"

    if not ss_path.is_file():
        raise FileNotFoundError(f"missing ref_solutions: {ss_path}")
    if not exp_path.is_file():
        raise FileNotFoundError(f"missing explanations: {exp_path}")
    if not pt_path.is_file():
        raise FileNotFoundError(f"missing posttest: {pt_path}")

    # 1. Verify ref_solutions_300.jsonl and explanations_300.jsonl line-by-line
    ss_rows = _parse_jsonl_strict(ss_path)
    ss_sids = [str(r["source_id"]) for r in ss_rows]
    verified_sids = sorted(
        {str(r["source_id"]) for r in ss_rows if bool(r.get("verified")) and str(r.get("ref_solution") or "").strip()}
    )

    exp_rows = _parse_jsonl_strict(exp_path)
    exp_by_sid = {str(r["source_id"]): r for r in exp_rows}
    missing_verified = sorted(set(verified_sids) - set(exp_by_sid))
    slot_counts = [len(r.get("slots") or []) for r in exp_rows]

    # 2. Inspect posttest_300.jsonl raw lines
    raw_bytes = pt_path.read_bytes()
    raw_lines = raw_bytes.splitlines(keepends=True)
    before_lines = len(raw_lines)
    if before_lines == 0:
        raise ValueError(f"empty posttest file: {pt_path}")

    valid_lines_bytes: list[bytes] = []
    valid_rows: list[dict[str, Any]] = []
    bad_trailing_line_dropped = False

    for i, raw_line in enumerate(raw_lines):
        is_last = i == (before_lines - 1)
        try:
            txt = raw_line.decode("utf-8")
            obj = json.loads(txt)
            if not raw_line.endswith(b"\n"):
                # Syntactically complete JSON even without newline? Treat as valid unless parse fails.
                raw_line = raw_line + b"\n"
            valid_lines_bytes.append(raw_line)
            valid_rows.append(obj)
        except Exception as exc:
            if not is_last:
                raise RuntimeError(f"corrupt interior line {i + 1}/{before_lines} in {pt_path}: {exc}") from exc
            bad_trailing_line_dropped = True

    after_lines = len(valid_rows)
    if apply:
        if not bak_path.exists():
            shutil.copy2(pt_path, bak_path)
            os.chmod(bak_path, 0o600)
        if bad_trailing_line_dropped:
            tmp_path = pt_path.with_name(f".{pt_path.name}.repair_tmp")
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.writelines(valid_lines_bytes)
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, pt_path)

    # 3. Check uniqueness and compute exact remaining slots
    seen_keys: set[tuple[str, int]] = set()
    dup_count = 0
    valid_slot_rows = 0
    invalid_slot_rows = 0
    total_calls = 0
    total_failures = 0
    for r in valid_rows:
        k = (str(r["source_id"]), int(r["slot_idx"]))
        if k in seen_keys:
            dup_count += 1
        seen_keys.add(k)
        if bool(r.get("is_valid")):
            valid_slot_rows += 1
        else:
            invalid_slot_rows += 1
        total_calls += int(r.get("student_calls") or 0)
        total_failures += int(r.get("failures") or 0)

    expected_keys: set[tuple[str, int]] = set()
    expected_valid_pending = 0
    expected_invalid_pending = 0
    for sid in verified_sids:
        rec = exp_by_sid.get(sid) or {}
        for idx, slot in enumerate(rec.get("slots") or []):
            s_idx = int(slot.get("slot_idx", slot.get("slot", idx)))
            k = (sid, s_idx)
            expected_keys.add(k)
            if k not in seen_keys:
                summary_slot = slot.get("summary") or {}
                if bool(summary_slot.get("valid", slot.get("valid"))):
                    expected_valid_pending += 1
                else:
                    expected_invalid_pending += 1

    meta_info: dict[str, Any] = {}
    if meta_path.is_file():
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_info = {
            "schema_version": m.get("schema_version"),
            "stage": m.get("stage"),
            "budget_k": m.get("budget_k"),
            "mode": m.get("mode"),
        }

    report = {
        "applied": bool(apply),
        "backup_exists": bak_path.is_file(),
        "posttest": {
            "before_lines": before_lines,
            "after_lines": after_lines,
            "bad_trailing_line_dropped": bad_trailing_line_dropped,
            "unique_pair_count": len(seen_keys),
            "duplicate_key_count": dup_count,
            "done_valid_slots": valid_slot_rows,
            "done_invalid_slots": invalid_slot_rows,
            "done_student_calls": total_calls,
            "done_failures": total_failures,
        },
        "ref_solutions": {
            "lines": len(ss_rows),
            "unique_source_ids": len(set(ss_sids)),
            "verified_count": len(verified_sids),
            "parse_errors": 0,
        },
        "explanations": {
            "lines": len(exp_rows),
            "unique_source_ids": len(exp_by_sid),
            "missing_verified_ids_count": len(missing_verified),
            "min_slots": min(slot_counts) if slot_counts else 0,
            "max_slots": max(slot_counts) if slot_counts else 0,
            "parse_errors": 0,
        },
        "resume_check": {
            "expected_total_slots": len(expected_keys),
            "done_slots_matching_expected": len(expected_keys & seen_keys),
            "remaining_total_slots": len(expected_keys - seen_keys),
            "remaining_valid_slots": expected_valid_pending,
            "remaining_invalid_slots": expected_invalid_pending,
            "resume_will_skip_selfsolve": ss_path.is_file(),
            "resume_will_skip_explain_eval": len(missing_verified) == 0,
            "kit_v20_skips_teacher_server_boot": stage1_explain_already_complete(run_dir),
            "run_meta": meta_info,
        },
    }
    assert_no_text_leak(report)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Repair & verify Stage 1 posttest_300.jsonl (pure CPU)")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--apply", action="store_true", help="Create .bak and drop bad trailing line in-place")
    args = ap.parse_args(argv)

    rep = repair_and_verify_stage1_artifacts(args.run_dir, apply=bool(args.apply))
    status = "T065_STAGE1_REPAIR_APPLIED_OK" if args.apply else "T065_STAGE1_REPAIR_CHECK_OK"
    out = {"status": status, "rc": 0, "report": rep}
    assert_no_text_leak(out)
    print(f"status: {status}", flush=True)
    print(json.dumps(out, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
