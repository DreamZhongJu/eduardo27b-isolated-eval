"""T-053 offline inventory: lossless-SFT eligibility and strict same-problem DPO pairs.

Pure CPU, aggregate numbers only (no problem/answer/dialogue text is ever printed).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

DELTA_GAP = 0.15
NEG_TYPES = ("blanked", "gate_reject", "no_boxed_or_hit10", "delta_gap")


def is_positive(rec: Mapping[str, Any]) -> bool:
    """tau+: both gates OK, no blanked turn, >=3 tutor turns, solved, worked boxed correct, delta>0."""
    try:
        dt = rec.get("mean_delta_transfer")
        return (
            str(rec.get("no_leak")) == "OK"
            and str(rec.get("teaching")) == "OK"
            and int(rec.get("blanked_turns", 1)) == 0
            and int(rec.get("tutor_turns", 0)) >= 3
            and bool(rec.get("ever_solved"))
            and bool(rec.get("worked_boxed_correct"))
            and dt is not None
            and float(dt) > 0.0
        )
    except (TypeError, ValueError):
        return False


def _hit10(rec: Mapping[str, Any]) -> bool:
    return int(rec.get("tutor_turns", 0)) >= 11 and not bool(rec.get("eoc_used"))


def negative_types(neg: Mapping[str, Any], pos: Mapping[str, Any]) -> list[str]:
    """All applicable negative types of ``neg`` relative to ``pos`` (same problem)."""
    out: list[str] = []
    if int(neg.get("blanked_turns", 0) or 0) > 0:
        out.append("blanked")
    if str(neg.get("teaching")) == "REJECT" or str(neg.get("no_leak")) == "REJECT":
        out.append("gate_reject")
    if (not bool(neg.get("worked_boxed_correct"))) or _hit10(neg):
        out.append("no_boxed_or_hit10")
    dp = pos.get("mean_delta_transfer")
    dn = neg.get("mean_delta_transfer")
    if dp is not None and dn is not None and float(dp) - float(dn) >= DELTA_GAP and float(dn) <= 0.0:
        out.append("delta_gap")
    return out


def build_same_problem_pairs(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_src: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r["source_id"])].append(r)
    pairs: list[dict[str, Any]] = []
    type_counts: Counter[str] = Counter()
    for sid, segs in sorted(by_src.items()):
        pos = [s for s in segs if is_positive(s)]
        for p in pos:
            for n in segs:
                if n is p or int(n.get("dialogue_idx", -1)) == int(p.get("dialogue_idx", -2)):
                    continue
                types = negative_types(n, p)
                if not types:
                    continue
                primary = types[0]
                type_counts[primary] += 1
                pairs.append({
                    "source_id": sid,
                    "pos_idx": int(p["dialogue_idx"]),
                    "neg_idx": int(n["dialogue_idx"]),
                    "neg_types": types,
                    "primary_type": primary,
                })
    seen: set[tuple[str, int, int]] = set()
    uniq = []
    for pr in pairs:
        k = (pr["source_id"], pr["pos_idx"], pr["neg_idx"])
        if k not in seen:
            seen.add(k)
            uniq.append(pr)
    return {
        "n_pairs": len(uniq),
        "n_problems_with_pair": len({p["source_id"] for p in uniq}),
        "primary_type_counts": dict(type_counts),
        "pairs": uniq,
    }


def is_mid_hard(bucket: str) -> bool:
    return str(bucket).strip().lower() not in ("easy", "e", "0")


def sft_eligibility(
    rows: Sequence[Mapping[str, Any]],
    *,
    turn_ok_fn,
) -> dict[str, Any]:
    """Segment-level lossless SFT eligibility. ``turn_ok_fn(row) -> (ok, info)`` checks all turns."""
    elig: list[Mapping[str, Any]] = []
    reasons: Counter[str] = Counter()
    for r in rows:
        if not (
            str(r.get("no_leak")) == "OK"
            and str(r.get("teaching")) == "OK"
            and int(r.get("blanked_turns", 1)) == 0
            and int(r.get("tutor_turns", 0)) >= 3
            and bool(r.get("ever_solved"))
            and bool(r.get("worked_boxed_correct"))
        ):
            reasons["segment_filter"] += 1
            continue
        ok, info = turn_ok_fn(r)
        if not ok:
            reasons[str(info.get("reason", "turn_reject"))] += 1
            continue
        elig.append(r)
    probs = {str(r["source_id"]) for r in elig}
    bucket_of = {str(r["source_id"]): str(r.get("difficulty_bucket", "")) for r in rows}
    mid = {s for s in probs if is_mid_hard(bucket_of.get(s, ""))}
    all_probs = {str(r["source_id"]) for r in rows}
    return {
        "n_segments_total": len(rows),
        "n_segments_eligible": len(elig),
        "n_problems_total": len(all_probs),
        "n_problems_covered": len(probs),
        "n_problems_covered_mid_hard": len(mid),
        "mid_hard_share": (len(mid) / len(probs)) if probs else 0.0,
        "reject_reasons": dict(reasons),
        "bucket_counts": dict(Counter(bucket_of.get(s, "") for s in probs)),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows
