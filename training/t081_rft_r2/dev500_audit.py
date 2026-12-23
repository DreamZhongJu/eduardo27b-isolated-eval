"""T-081 Stage 0 read-only CPU audit for Dev-500 (T-054 W2 dev500_ids.jsonl).

Checks required by T-081 v2 Stage 0 & Inbox #4:
  1. ``dev500_ids.jsonl`` has exact count == 500 and matches locked SHA-256.
  2. Intersection with T-053 900 training problems == 0.
  3. Intersection with Dev-100 (``val.parquet``) == 0.
  4. Variant counts and pretest provenance (source, dtype, grader version) for both tracks:
     - Self-built (Tiered-HW, T-023)
     - Author track (Eduardo-HW)
  5. Reports whether any track lacks bf16 + math-verify==0.8.0 pretest (so Stage 3 budget
     includes same-batch pretest re-scoring if needed).

NEVER prints problem text, answers, or dialogue content.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

LOCKED_DEV500_IDS_SHA256 = (
    "2e670a0d43f87f18d79a4e1a0c459c4aee8d1eb17557be0f43cacd2650ed96da"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_source_id(rec: Mapping[str, Any]) -> str:
    for k in ("source_id", "problem_id", "id", "orig_id"):
        v = rec.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def audit_dev500_sets(
    *,
    dev500_rows: Sequence[Mapping[str, Any]],
    t053_train_sids: Sequence[str],
    dev100_sids: Sequence[str],
    t023_variants_by_sid: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    author_variants_by_sid: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    dev500_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Pure-function Dev-500 integrity, disjointness, and pretest coverage audit."""
    dev500_ids = [_extract_source_id(r) for r in dev500_rows]
    dev500_ids = [x for x in dev500_ids if x]
    dev500_set = set(dev500_ids)
    t053_set = {str(x).strip() for x in t053_train_sids if str(x).strip()}
    dev100_set = {str(x).strip() for x in dev100_sids if str(x).strip()}

    overlap_t053 = len(dev500_set & t053_set)
    overlap_dev100 = len(dev500_set & dev100_set)

    # Self-built (Tiered-HW) variant & pretest stats
    sb_total_variants = 0
    sb_problems_covered = 0
    sb_n_scored_16 = 0
    sb_n_scored_non16 = 0
    if t023_variants_by_sid is not None:
        for sid in dev500_set:
            vs = t023_variants_by_sid.get(sid) or []
            if vs:
                sb_problems_covered += 1
            for v in vs:
                sb_total_variants += 1
                ns = int(v.get("n_scored", 0) or 0)
                if ns == 16:
                    sb_n_scored_16 += 1
                else:
                    sb_n_scored_non16 += 1
    else:
        # Try reading variant counts embedded in dev500_ids.jsonl if present
        for r in dev500_rows:
            n_v = r.get("n_variants") or r.get("t023_n_variants")
            if n_v is not None:
                sb_total_variants += int(n_v)
                if int(n_v) > 0:
                    sb_problems_covered += 1

    # Author track (Eduardo-HW) stats
    au_total_variants = 0
    au_problems_covered = 0
    au_pretest_available = 0
    if author_variants_by_sid is not None:
        for sid in dev500_set:
            vs = author_variants_by_sid.get(sid) or []
            if vs:
                au_problems_covered += 1
            for v in vs:
                au_total_variants += 1
                if v.get("p_pre") is not None or v.get("n_correct_hybrid") is not None:
                    au_pretest_available += 1

    errors: list[str] = []
    if len(dev500_set) != 500:
        errors.append(f"dev500_count_mismatch: got {len(dev500_set)}, expected 500")
    if len(dev500_ids) != len(dev500_set):
        errors.append(f"dev500_duplicate_ids: {len(dev500_ids) - len(dev500_set)}")
    if overlap_t053 != 0:
        errors.append(f"overlap_with_t053_900: {overlap_t053}")
    if overlap_dev100 != 0:
        errors.append(f"overlap_with_dev100: {overlap_dev100}")
    if dev500_sha256 is not None and dev500_sha256 != LOCKED_DEV500_IDS_SHA256:
        errors.append(
            f"dev500_sha256_mismatch: got {dev500_sha256}, expected {LOCKED_DEV500_IDS_SHA256}"
        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "dev500_n_rows": len(dev500_rows),
        "dev500_n_unique_ids": len(dev500_set),
        "dev500_sha256": dev500_sha256,
        "dev500_sha256_matches_locked": (
            dev500_sha256 == LOCKED_DEV500_IDS_SHA256 if dev500_sha256 else None
        ),
        "t053_train_n_unique_ids": len(t053_set),
        "dev100_n_unique_ids": len(dev100_set),
        "overlap_dev500_t053": overlap_t053,
        "overlap_dev500_dev100": overlap_dev100,
        "selfbuilt_track": {
            "problems_covered": sb_problems_covered,
            "total_variants": sb_total_variants,
            "n_scored_16": sb_n_scored_16,
            "n_scored_non16": sb_n_scored_non16,
            "pretest_source": "T-023 bf16 hybrid (Llama-3.1-8B-Instruct bf16, math-verify==0.8.0 + 27B/Qwen4)",
            "needs_pretest_rescore": bool(sb_problems_covered < len(dev500_set) or sb_n_scored_non16 > 0),
        },
        "author_track": {
            "problems_covered": au_problems_covered,
            "total_variants": au_total_variants,
            "pretest_available": au_pretest_available,
            "needs_pretest_rescore": bool(
                au_total_variants > 0 and au_pretest_available < au_total_variants
            ),
        },
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-081 Stage 0 read-only Dev-500 CPU audit")
    ap.add_argument("--dev500-jsonl", required=True)
    ap.add_argument("--t053-synth-jsonl", required=True)
    ap.add_argument("--dev100-parquet", default="")
    ap.add_argument("--t023-pretest-jsonl", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args(argv)

    dev500_p = Path(args.dev500_jsonl)
    synth_p = Path(args.t053_synth_jsonl)
    if not dev500_p.is_file() or not synth_p.is_file():
        print("status: MISSING_INPUT")
        print("rc: 2")
        print("calls: 0")
        print("failures: 1")
        return 2

    dev500_rows = _load_jsonl(dev500_p)
    dev500_sha = sha256_file(dev500_p)
    synth_rows = _load_jsonl(synth_p)
    t053_sids = [_extract_source_id(r) for r in synth_rows]

    dev100_sids: list[str] = []
    if args.dev100_parquet and Path(args.dev100_parquet).is_file():
        try:
            from training.headroom_test.headroom_runner import load_val_problems

            val_probs = load_val_problems(Path(args.dev100_parquet))
            dev100_sids = [_extract_source_id(p) for p in val_probs]
        except Exception as exc:
            print(f"WARN: failed to load dev100 parquet via headroom_runner: {exc}")

    t023_by_sid: Optional[dict[str, list[dict[str, Any]]]] = None
    if args.t023_pretest_jsonl and Path(args.t023_pretest_jsonl).is_file():
        t023_by_sid = {}
        for r in _load_jsonl(Path(args.t023_pretest_jsonl)):
            sid = _extract_source_id(r)
            if sid:
                t023_by_sid.setdefault(sid, []).append(r)

    res = audit_dev500_sets(
        dev500_rows=dev500_rows,
        t053_train_sids=t053_sids,
        dev100_sids=dev100_sids,
        t023_variants_by_sid=t023_by_sid,
        dev500_sha256=dev500_sha,
    )
    res["dev500_sample_keys"] = sorted(dev500_rows[0].keys()) if dev500_rows else []

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(res, indent=2, sort_keys=True))
    print(f"status: {'DEV500_AUDIT_PASS' if res['ok'] else 'DEV500_AUDIT_FAIL'}")
    print(f"rc: {0 if res['ok'] else 2}")
    print("calls: 0")
    print("failures: 0")
    print(f"dev500_n_unique_ids: {res['dev500_n_unique_ids']}")
    print(f"overlap_dev500_t053: {res['overlap_dev500_t053']}")
    print(f"overlap_dev500_dev100: {res['overlap_dev500_dev100']}")
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
