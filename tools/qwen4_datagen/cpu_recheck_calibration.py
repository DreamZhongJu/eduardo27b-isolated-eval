"""CPU-only re-check of stored Stage 1 calibration receipts & 1,994 vs 854 split."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from stream_train import pipeline as p
from tools.qwen4_datagen.calibrate_grader import cohens_kappa, load_t023_dev_items


def _classify_old_failure_cause(raw_text: str) -> str:
    t = raw_text.strip()
    if t.startswith("```"):
        m = __import__("re").fullmatch(r"```(?:json)?\s*\n(.*?)\n```", t, __import__("re").S | __import__("re").I)
        if not m:
            return "fence_format_only"
        try:
            json.loads(m.group(1))
        except ValueError as exc:
            if "escape" in str(exc).lower():
                return "invalid_latex_backslash"
            return "other"
        return "other"
    if "{" in t and "}" in t and not t.startswith("{"):
        return "prose_prefix"
    try:
        json.loads(t)
    except ValueError as exc:
        if "escape" in str(exc).lower():
            return "invalid_latex_backslash"
    return "other"


def _extract_raw_content(rec: Dict[str, Any]) -> Optional[str]:
    if isinstance(rec.get("raw_content"), str):
        return rec["raw_content"]
    raw_resp = rec.get("raw_response")
    if isinstance(raw_resp, dict):
        choices = raw_resp.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg.get("content"), str):
                return msg["content"]
    receipt = rec.get("receipt")
    if isinstance(receipt, dict):
        return _extract_raw_content(receipt)
    return None


def _compute_pair_metrics(pairs_ag: List[Tuple[bool, bool]], pairs_strict: List[Tuple[bool, bool]], pairs_hy: List[Tuple[bool, bool]]) -> Dict[str, Any]:
    n = len(pairs_ag)
    ag_acc = (sum(1 for a, b in pairs_ag if a == b) / n) if n else 0.0
    hy_acc = (sum(1 for a, b in pairs_hy if a == b) / len(pairs_hy)) if pairs_hy else 0.0
    st_acc = (sum(1 for a, b in pairs_strict if a == b) / len(pairs_strict)) if pairs_strict else 0.0
    return {
        "n": n,
        "vs_agnes_unk_as_false": {
            "n": n,
            "agreement": round(ag_acc, 6),
            "kappa": round(cohens_kappa(pairs_ag), 6),
        },
        "vs_agnes_strict_bool": {
            "n": len(pairs_strict),
            "agreement": round(st_acc, 6),
            "kappa": round(cohens_kappa(pairs_strict), 6),
        },
        "vs_t023_hybrid": {
            "n": len(pairs_hy),
            "agreement": round(hy_acc, 6),
            "kappa": round(cohens_kappa(pairs_hy), 6),
        },
    }


def run_cpu_recheck(
    *,
    items: Sequence[Dict[str, Any]],
    calibration_dir: Path,
    out_dir: Path,
    min_rescued_agree_agnes: int = 104,
) -> Tuple[Dict[str, Any], int]:
    os.umask(0o077)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    receipts_path = calibration_dir / "calibration_receipts.jsonl"
    prior_summary_path = calibration_dir / "calibration_summary.json"
    prior_summary = (
        json.loads(prior_summary_path.read_text(encoding="utf-8"))
        if prior_summary_path.is_file()
        else {}
    )

    by_key: Dict[str, Dict[str, Any]] = {}
    if receipts_path.is_file():
        with receipts_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    by_key[str(rec["item_key"])] = rec

    failed_or_missing: List[Dict[str, Any]] = []
    truncated_agnes: Counter = Counter()
    truncated_hybrid: Counter = Counter()
    api_pairs_ag: List[Tuple[bool, bool]] = []
    api_pairs_strict: List[Tuple[bool, bool]] = []
    api_pairs_hy: List[Tuple[bool, bool]] = []
    api_confusion_agnes: Counter = Counter()

    for it in items:
        rec = by_key.get(it["item_key"])
        if it["finish_reason"] == "length":
            truncated_agnes[str(it["agnes_verdict"])] += 1
            truncated_hybrid[str(bool(it["hybrid_verdict"]))] += 1
            continue

        if rec is None or rec.get("tech_failed"):
            failed_or_missing.append({"item": it, "rec": rec or {}})
            q_raw = "unknown"
        else:
            q_raw = rec.get("decision") or "unknown"

        q_bool = q_raw == "correct"
        ag_raw = it["agnes_verdict"]
        ag_bool = ag_raw is True
        hy_bool = bool(it["hybrid_verdict"])
        api_pairs_ag.append((q_bool, ag_bool))
        api_confusion_agnes[f"qwen4={q_raw}|agnes={ag_raw}"] += 1
        if q_raw in ("correct", "incorrect") and isinstance(ag_raw, bool):
            api_pairs_strict.append((q_bool, ag_raw))
        api_pairs_hy.append((q_bool, hy_bool))

    stored_raw_count = 0
    rescued_count = 0
    rescued_agree_agnes = 0
    still_failed_count = 0
    control_char_rejected = 0
    old_cause_counts: Counter = Counter()

    for entry in failed_or_missing:
        it = entry["item"]
        rec = entry["rec"]
        raw_content = _extract_raw_content(rec)
        if raw_content is None:
            continue
        stored_raw_count += 1
        old_cause_counts[_classify_old_failure_cause(raw_content)] += 1
        parsed, err_reason, parse_error, _info = p.parse_json_response(raw_content)
        if err_reason is not None or parsed is None:
            still_failed_count += 1
            if parse_error == "control_char":
                control_char_rejected += 1
            continue
        if (
            parsed.get("decision") not in ("correct", "incorrect", "unknown")
            or parsed.get("final_answer_complete") not in ("yes", "no", "uncertain")
            or not isinstance(parsed.get("student_final_answer"), str)
            or not isinstance(parsed.get("reason"), str)
        ):
            still_failed_count += 1
            continue
        rescued_count += 1
        complete = parsed["final_answer_complete"]
        decision = "incorrect" if complete == "no" else "unknown" if complete == "uncertain" else parsed["decision"]
        q_bool = decision == "correct"
        ag_bool = it["agnes_verdict"] is True
        if q_bool == ag_bool:
            rescued_agree_agnes += 1

    missing_raw_count = len(failed_or_missing) - stored_raw_count
    reparsed_hy_pairs = list(api_pairs_hy)  # placeholder if stored_raw_count == 0
    if stored_raw_count > 0:
        reparsed_hy_pairs = []
        reparsed_by_key = {}
        for entry in failed_or_missing:
            it = entry["item"]
            raw_content = _extract_raw_content(entry["rec"])
            q_bool = False
            if raw_content is not None:
                parsed, err_reason, _pe, _info = p.parse_json_response(raw_content)
                if err_reason is None and isinstance(parsed, dict) and parsed.get("final_answer_complete") == "yes" and parsed.get("decision") == "correct":
                    q_bool = True
            reparsed_by_key[it["item_key"]] = q_bool
        for it in items:
            if it["finish_reason"] == "length":
                q_b = False
            elif it["item_key"] in reparsed_by_key:
                q_b = reparsed_by_key[it["item_key"]]
            else:
                r = by_key.get(it["item_key"])
                q_b = (r is not None and r.get("decision") == "correct")
            reparsed_hy_pairs.append((q_b, bool(it["hybrid_verdict"])))
        re_hy_acc = sum(1 for a, b in reparsed_hy_pairs if a == b) / len(reparsed_hy_pairs)
        re_hy_kap = cohens_kappa(reparsed_hy_pairs)
        blocked = (re_hy_acc < 0.985) or (re_hy_kap < 0.97)
    else:
        blocked = False
    rc = 2 if blocked else 0

    summary = {
        "rc": rc,
        "blocked": blocked,
        "min_rescued_agree_agnes": min_rescued_agree_agnes,
        "total_items": len(items),
        "prior_tech_failures": int(prior_summary.get("tech_failures", len(failed_or_missing))),
        "failed_or_missing_items": len(failed_or_missing),
        "raw_responses_stored": stored_raw_count,
        "raw_responses_missing": missing_raw_count,
        "reparse_note": (
            "raw_responses_present_reparsed"
            if stored_raw_count > 0
            else "calibration_receipts.jsonl did not store raw_response for failed calls; skipped re-parse without backfill"
        ),
        "old_failure_cause_breakdown": dict(sorted(old_cause_counts.items())),
        "rescued_count": rescued_count,
        "rescued_agree_agnes": rescued_agree_agnes,
        "still_failed_count": still_failed_count,
        "control_char_rejected": control_char_rejected,
        "truncated_854_vs_agnes": dict(sorted(truncated_agnes.items())),
        "truncated_854_vs_hybrid": dict(sorted(truncated_hybrid.items())),
        "api_only_subset": _compute_pair_metrics(api_pairs_ag, api_pairs_strict, api_pairs_hy),
        "api_only_confusion_vs_agnes": dict(sorted(api_confusion_agnes.items())),
    }
    sum_path = out_dir / "cpu_recheck_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(sum_path, 0o600)
    return summary, rc


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_base = Path(os.environ.get("PRO5000_BASE", str(Path.home() / "bzhang" / "a_group_pro5000")))
    ap = argparse.ArgumentParser(description="T-046 CPU-only recheck of prior calibration receipts.")
    ap.add_argument("--base", type=Path, default=default_base)
    ap.add_argument("--t023-dir", type=Path, default=None)
    ap.add_argument("--calibration-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-rescued-agree-agnes", type=int, default=104)
    args = ap.parse_args(argv)

    t023_dir = args.t023_dir or (args.base / "runs" / "t023_stage2_20261125_163319")
    items = load_t023_dev_items(t023_dir)
    summary, rc = run_cpu_recheck(
        items=items,
        calibration_dir=args.calibration_dir,
        out_dir=args.out_dir,
        min_rescued_agree_agnes=args.min_rescued_agree_agnes,
    )
    api_ag = summary["api_only_subset"]["vs_agnes_unk_as_false"]
    print(f"cpu_recheck_failed_items: {summary['failed_or_missing_items']}")
    print(f"cpu_recheck_stored_raw: {summary['raw_responses_stored']}")
    print(f"cpu_recheck_missing_raw: {summary['raw_responses_missing']}")
    print(f"cpu_recheck_rescued: {summary['rescued_count']}")
    print(f"cpu_recheck_rescued_agree_agnes: {summary['rescued_agree_agnes']}")
    print(f"cpu_recheck_truncated_agnes: {json.dumps(summary['truncated_854_vs_agnes'], separators=(',',':'))}")
    print(f"cpu_recheck_api_only_n: {summary['api_only_subset']['n']}")
    print(f"cpu_recheck_api_only_agree_agnes: {api_ag['agreement']}")
    print(f"cpu_recheck_api_only_kappa_agnes: {api_ag['kappa']}")
    print(f"cpu_recheck_blocked: {summary['blocked']}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
