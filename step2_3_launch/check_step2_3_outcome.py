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

    result: dict[str, Any] = {
        "status": "OUTCOME_OK",
        "rc": 0,
        "effect_valid": True,
        "proceed_to_step4": bool(summary.get("proceed_to_step4", False)),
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
        result["proceed_to_step4"] = False

        if reserve_manifest is not None:
            train_rows = load_manifest(train_manifest, expected_split="train")
            dev_rows = load_manifest(dev_manifest, expected_split="dev")
            assert_train_dev_disjoint(train_rows, dev_rows)
            reserve_rows = load_manifest(reserve_manifest, expected_split="train")
            assert_train_dev_disjoint(reserve_rows, dev_rows)
            raw_reserve = read_jsonl(reserve_manifest)
            for j, rr in enumerate(raw_reserve):
                rsid = str(rr.get("source_id") or f"reserve[{j}]")
                for k, hw in enumerate(rr.get("homeworks") or ()):
                    _check_homework_provenance(hw, sid=rsid, hw_idx=k, split_name="reserve")

            used_ids = {str(r["source_id"]) for r in train_rows}
            failed_set = set(failed_ids)
            dev_ids = {str(r["source_id"]) for r in dev_rows}
            kept_train = [r for r in read_jsonl(train_manifest) if str(r.get("source_id") or "") not in failed_set]

            candidates = []
            for rr in raw_reserve:
                rsid = str(rr.get("source_id") or "").strip()
                if not rsid or rsid in used_ids or rsid in failed_set or rsid in dev_ids:
                    continue
                candidates.append(rr)
            picked = candidates[:failed_count]
            result["replacement_selected_count"] = len(picked)
            result["reserve_shortfall"] = max(0, failed_count - len(picked))

            repl_path = out_dir / "train_replacement_manifest.jsonl"
            _write_jsonl_excl_0600(repl_path, kept_train + picked)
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
    args = ap.parse_args(argv)

    res = check_outcome(
        cli_run_dir=args.cli_run_dir,
        train_manifest=args.manifest,
        dev_manifest=args.dev_manifest,
        out_dir=args.out_dir,
        reserve_manifest=args.reserve_manifest,
        deadline_epoch=args.deadline_epoch,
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
