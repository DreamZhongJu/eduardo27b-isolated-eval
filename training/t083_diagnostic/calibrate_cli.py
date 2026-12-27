"""CPU-only CLI to score the owner's 60 blind labels against auto Qwen4 action labels (7-class Macro-F1).

Rework 1 (Inbox #6 item 3 & #7 item 2):
  - Reports present-class Macro-F1 (decided primary, >= 0.70 gate) + fixed-7 zero_div0 reference.
  - Reports `calc_check` ("计算复核") & `concept_clarify` ("概念澄清") F1 and human counts + 60-item point-estimate note.
  - Per owner decision (Inbox #7), no per-class threshold toggle: states "这两类只报数，不设门槛".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from .config import JUDGE_MIN_F1_THRESHOLD
from .v2_stats_and_calibration import score_v2_macro_f1_calibration


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score 60-item human blind calibration sheet (7-class Macro-F1, CPU-only).",
        allow_abbrev=False,
    )
    parser.add_argument("--blind-sheet", required=True, help="Filled server_only_human_blind_sheet_60.jsonl")
    parser.add_argument("--sealed-key", required=True, help="Sealed server_only_human_blind_key_60.jsonl")
    parser.add_argument("--out-json", required=True, help="Public-safe calibration report JSON (no text)")
    parser.add_argument(
        "--stage2-summary-json",
        default=None,
        help="Optional t083_v2_stage2_summary.json to update with calibration verdict",
    )
    parser.add_argument("--min-f1", type=float, default=JUDGE_MIN_F1_THRESHOLD)
    args = parser.parse_args(argv)

    sheet_rows = _load_jsonl(Path(args.blind_sheet))
    key_rows = _load_jsonl(Path(args.sealed_key))
    human_map = {
        str(r.get("blind_item_id") or ""): str(r.get("human_action") or "").strip()
        for r in sheet_rows
    }

    cal = score_v2_macro_f1_calibration(
        human_labels_by_id=human_map,
        sealed_key_rows=key_rows,
        min_f1_threshold=float(args.min_f1),
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(cal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.stage2_summary_json:
        sp = Path(args.stage2_summary_json)
        if sp.is_file():
            data = json.loads(sp.read_text(encoding="utf-8"))
            data["calibration_result"] = cal
            if isinstance(data.get("stats"), dict):
                if cal.get("ok") and cal.get("status") == "calibrated_pass":
                    data["stats"]["interpretation_scope"] = "calibrated_conclusive"
                    data["stats"]["interpretation_verdict_zh"] = "校准通过，可按规则解读结论"
                else:
                    data["stats"]["interpretation_scope"] = "descriptive_only"
                    data["stats"]["interpretation_verdict_zh"] = "只作描述"
            sp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rc = 0 if cal.get("ok") else 2
    kc = cal.get("key_classes_summary") or {}
    calc_kc = kc.get("calc_check") or {}
    conc_kc = kc.get("concept_clarify") or {}

    print(f"status: {cal.get('status')}")
    print(f"rc: {rc}")
    print("calls: 0")
    print(f"failures: {0 if cal.get('ok') else 1}")
    print(f"n_scored: {cal.get('n_scored', 0)}")
    print(f"macro_f1: {cal.get('macro_f1')}")
    print(f"macro_f1_fixed7_zero_div0: {cal.get('macro_f1_fixed7_zero_div0')}")
    if kc:
        print(f"calc_check_human_n: {calc_kc.get('human_count')}")
        print(f"calc_check_f1: {calc_kc.get('f1')}")
        print(f"concept_clarify_human_n: {conc_kc.get('human_count')}")
        print(f"concept_clarify_f1: {conc_kc.get('f1')}")
        print(f"key_classes_gate_policy: {kc.get('gate_policy')}")
        print(f"key_classes_gate_note: {kc.get('gate_note_zh')}")
        print(f"point_estimate_note: {kc.get('point_estimate_note_zh')}")
    print(f"verdict_zh: {cal.get('verdict_zh')}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
