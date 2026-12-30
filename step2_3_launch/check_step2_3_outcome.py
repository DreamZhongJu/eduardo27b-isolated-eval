"""Post-run outcome checker & replacement-manifest builder for J-002 Step 2-3 (item 16 Risk 2).

Reads ONLY IDs/flags/counts from summary.json and ref_solutions.jsonl (no raw text output).
Also stamps shared deadline_epoch into timing.json after smoke so full inherits the exact
same 10,800s wall-clock budget.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from t093_error_explanation.isolation import IsolationViolationError, assert_paths_safe  # noqa: E402
from t093_error_explanation.constants import parse_allowed_grade_labels
from t093_error_explanation.manifest import assert_train_dev_disjoint, load_manifest, read_jsonl  # noqa: E402
from step2_3_launch.preflight_handoff_check import _check_homework_provenance  # noqa: E402


def _write_json_excl_0600(path: Path, obj: Any) -> None:
    p = Path(path)
    assert_paths_safe([p])
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _write_jsonl_excl_0600(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    p = Path(path)
    assert_paths_safe([p])
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def stamp_deadline_into_timing(timing_path: Path, deadline_epoch: int) -> None:
    if not timing_path.is_file():
        return
    data = json.loads(timing_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("deadline_epoch") is None:
        data["deadline_epoch"] = int(deadline_epoch)
        tmp = timing_path.with_suffix(".json.tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(str(tmp), str(timing_path))
        os.chmod(str(timing_path), 0o600)


def check_outcome(
    *,
    cli_run_dir: Path,
    train_manifest: Path,
    dev_manifest: Path,
    out_dir: Path,
    reserve_manifest: Path | None = None,
    deadline_epoch: int | None = None,
    cli_rc: int | None = None,
    allowed_grade_labels: Any = None,
) -> dict[str, Any]:
    paths = [cli_run_dir, train_manifest, dev_manifest, out_dir]
    if reserve_manifest is not None:
        paths.append(reserve_manifest)
    assert_paths_safe(paths)

    if deadline_epoch is not None:
        stamp_deadline_into_timing(cli_run_dir / "timing.json", int(deadline_epoch))

    summary_p = cli_run_dir / "summary.json"
    refs_p = cli_run_dir / "ref_solutions.jsonl"
    if not summary_p.is_file():
        raise FileNotFoundError(f"missing summary.json: {summary_p}")
    summary = json.loads(summary_p.read_text(encoding="utf-8"))

    failed_ids: list[str] = []
    if refs_p.is_file():
        for row in read_jsonl(refs_p):
            if row.get("verified") is False and str(row.get("source") or "") == "failed_4x":
                sid = str(row.get("source_id") or "").strip()
                if sid:
                    failed_ids.append(sid)

    reported_failed = int(summary.get("problems_ref_failed_4x", 0) or 0)
    failed_count = max(reported_failed, len(failed_ids))

    s_rc = summary.get("rc")
    effective_rc = cli_rc if (cli_rc is not None and cli_rc != 0) else s_rc
    s_mode = str(summary.get("mode") or "").strip().lower()
    s_status = str(summary.get("status") or "")
    s_comp = summary.get("comparison_complete") is True
    s_is_smoke = (s_mode == "smoke" or s_status.upper().startswith("SMOKE"))
    eff_ok = (effective_rc == 0 and s_rc == 0 and failed_count == 0 and s_comp and not s_is_smoke)
    adm_ok = (eff_ok and summary.get("proceed_to_step4") is True and summary.get("stop_reason") is None)
    result: dict[str, Any] = {
        "status": "OUTCOME_OK" if eff_ok else ("STOP_INCOMPLETE_OR_INVALID_BATCH" if not s_is_smoke else "SMOKE_NOT_FORMAL_ADMISSION"),
        "rc": 0 if (s_rc == 0 and failed_count == 0) else (int(s_rc) if isinstance(s_rc, int) and s_rc != 0 else 5),
        "summary_rc": s_rc,
        "summary_mode": s_mode or None,
        "comparison_complete": s_comp,
        "effect_valid": eff_ok,
        "formal_admission_ok": adm_ok,
        "proceed_to_step4": adm_ok,
        "problems_ref_failed_4x": failed_count,
        "failed_source_ids_count": len(failed_ids),
        "failed_source_ids": sorted(set(failed_ids)),
        "replacement_needed": failed_count,
        "replacement_selected_count": 0,
        "reserve_shortfall": 0,
        "replacement_manifest_path": None,
        "deadline_epoch": int(deadline_epoch) if deadline_epoch is not None else None,
    }

    if failed_count > 0:
        result["status"] = "STOP_REF_FAILED_4X_NEEDS_REPLACEMENT"
        result["rc"] = 5
        result["effect_valid"] = False
        result["formal_admission_ok"] = False
        result["proceed_to_step4"] = False

        if reserve_manifest is not None:
            locked_grades = parse_allowed_grade_labels(allowed_grade_labels)
            train_rows = load_manifest(train_manifest, expected_split="train", allowed_grade_labels=locked_grades)
            dev_rows = load_manifest(dev_manifest, expected_split="dev", allowed_grade_labels=locked_grades)
            assert_train_dev_disjoint(train_rows, dev_rows)
            reserve_rows = load_manifest(reserve_manifest, expected_split="train", allowed_grade_labels=locked_grades)
            assert_train_dev_disjoint(reserve_rows, dev_rows)
            raw_reserve = read_jsonl(reserve_manifest)
            for j, rr in enumerate(raw_reserve):
                rsid = str(rr.get("source_id") or f"reserve[{j}]")
                for k, hw in enumerate(rr.get("homeworks") or ()):
                    _check_homework_provenance(hw, sid=rsid, hw_idx=k, split_name="reserve")

            used_ids = {str(r["source_id"]) for r in train_rows}
            failed_set = set(failed_ids)
            dev_ids = {str(r["source_id"]) for r in dev_rows}
            raw_train = read_jsonl(train_manifest)
            chosen_n = int(summary.get("chosen_problems") or summary.get("problems_total") or len(raw_train))
            candidates = []
            for rr in raw_reserve:
                rsid = str(rr.get("source_id") or "").strip()
                if not rsid or rsid in used_ids or rsid in failed_set or rsid in dev_ids:
                    continue
                candidates.append(rr)
            picked = candidates[:failed_count]
            pick_iter = iter(picked)
            replaced_rows = []
            replaced_positions = []
            picked_ids_placed = []
            for idx, orig in enumerate(raw_train):
                if str(orig.get("source_id") or "") in failed_set:
                    repl = next(pick_iter, None)
                    if repl is not None:
                        replaced_rows.append(repl)
                        replaced_positions.append(idx)
                        picked_ids_placed.append(str(repl.get("source_id") or ""))
                else:
                    replaced_rows.append(orig)
            for rem_r in pick_iter:
                replaced_rows.append(rem_r)
                picked_ids_placed.append(str(rem_r.get("source_id") or ""))
            first_n_ids = {str(r.get("source_id") or "") for r in replaced_rows[:chosen_n]}
            result["replacement_selected_count"] = len(picked)
            result["reserve_shortfall"] = max(0, failed_count - len(picked))
            result["replaced_positions"] = replaced_positions
            result["verified_in_first_n"] = all(pid in first_n_ids for pid in picked_ids_placed)

            repl_path = out_dir / "train_replacement_manifest.jsonl"
            _write_jsonl_excl_0600(repl_path, replaced_rows)
            result["replacement_manifest_path"] = str(repl_path)
        else:
            result["reserve_shortfall"] = failed_count

    _write_json_excl_0600(out_dir / "outcome_check.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="J-002 Step 2-3 post-run outcome & replacement checker")
    ap.add_argument("--cli-run-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dev-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--reserve-manifest", type=Path, default=None)
    ap.add_argument("--deadline-epoch", type=int, default=None)
    ap.add_argument("--cli-rc", type=int, default=None)
    ap.add_argument("--allowed-grades", type=str, default=None)
    args = ap.parse_args(argv)

    res = check_outcome(
        cli_run_dir=args.cli_run_dir,
        train_manifest=args.manifest,
        dev_manifest=args.dev_manifest,
        out_dir=args.out_dir,
        reserve_manifest=args.reserve_manifest,
        deadline_epoch=args.deadline_epoch,
        cli_rc=args.cli_rc,
        allowed_grade_labels=args.allowed_grades,
    )
    print(
        "\n".join(
            [
                f"status: {res['status']}",
                f"rc: {res['rc']}",
                "calls: 0",
                f"failures: {res['problems_ref_failed_4x']}",
                f"effect_valid: {res['effect_valid']}",
                f"proceed_to_step4: {res['proceed_to_step4']}",
                f"replacement_needed: {res['replacement_needed']}",
                f"replacement_selected_count: {res['replacement_selected_count']}",
                f"reserve_shortfall: {res['reserve_shortfall']}",
            ]
        )
    )
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
