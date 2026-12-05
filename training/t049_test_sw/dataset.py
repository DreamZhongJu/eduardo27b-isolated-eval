"""Dataset loading, verification, matching, and bf16 pretest weight binding for T-049.

Reads strictly:
  - Self-built 3-tier bundle: ``$BASE/t021_bundle`` (499 sources, 1,489 variants)
  - Author 494 test parquet: ``$BASE/data/author494_eval/test.parquet`` (494 rows)

Privacy guarantee:
    Never prints, logs, or returns problem statements, answers, or transcripts
    in summary/stat outputs.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from training.headroom_test.author_overlap import (
    normalize_problem_text,
    problem_text_hash,
)
from training.routeA_reward.rasch import difficulty_from_solve_count
from training.routeA_reward.simple_reward import wnorm_weight

DIFFICULTY_ORDER: tuple[str, ...] = ("easy", "medium", "hard")
MIN_MATCHED_PROBLEMS: int = 450


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _source_key(source_id: str) -> str:
    return hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:24]


def _parse_extra_info(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    raise ValueError("Row extra_info must be a dict or JSON object string")


def load_and_verify_t021_bundle(
    bundle_dir: Path,
    *,
    require_exact_totals: bool = True,
) -> dict[str, Any]:
    """Verify SHA-256 hashes and strict (difficulty, source_id) alignment in t021_bundle."""
    if not bundle_dir.is_dir():
        raise ValueError(f"t021_bundle directory does not exist: {bundle_dir}")

    man_path = bundle_dir / "manifest_export.json"
    inputs_path = bundle_dir / "selfbuilt_eval_inputs_1489.jsonl"
    counts_path = bundle_dir / "ref27b_counts.csv"
    for p in (man_path, inputs_path, counts_path):
        if p.is_symlink() or not p.is_file():
            raise ValueError(f"Missing or symlink bundle file: {p.name}")

    manifest_doc = json.loads(man_path.read_text(encoding="utf-8"))
    if manifest_doc.get("schema") != "t021_a100_export_v1":
        raise ValueError("Unexpected t021_bundle manifest schema")
    files_sha = manifest_doc.get("files_sha256") or {}
    if _sha256_file(inputs_path) != files_sha.get(inputs_path.name):
        raise ValueError("selfbuilt_eval_inputs_1489.jsonl SHA-256 mismatch with manifest_export.json")
    if _sha256_file(counts_path) != files_sha.get(counts_path.name):
        raise ValueError("ref27b_counts.csv SHA-256 mismatch with manifest_export.json")

    entries: list[dict[str, Any]] = []
    seen_inputs: set[tuple[str, str]] = set()
    tier_counts = {d: 0 for d in DIFFICULTY_ORDER}
    for line in inputs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        diff = str(item["difficulty"])
        sid = str(item["source_id"])
        row = item["row"]
        if diff not in DIFFICULTY_ORDER or str(row.get("source_id")) != sid:
            raise ValueError("Invalid difficulty or source_id in selfbuilt_eval_inputs_1489.jsonl")
        if item.get("source_key") != _source_key(sid):
            raise ValueError("source_key hash mismatch in selfbuilt_eval_inputs_1489.jsonl")
        key = (diff, sid)
        if key in seen_inputs:
            raise ValueError(f"Duplicate (difficulty, source_id) in eval inputs: {diff}")
        seen_inputs.add(key)
        tier_counts[diff] += 1
        entries.append(item)

    with counts_path.open("r", encoding="utf-8", newline="") as cf:
        csv_rows = list(csv.DictReader(cf))
    seen_counts: set[tuple[str, str]] = set()
    for crow in csv_rows:
        diff = str(crow["difficulty"])
        sid = str(crow["source_id"])
        if crow.get("source_key") != _source_key(sid):
            raise ValueError("source_key hash mismatch in ref27b_counts.csv")
        key = (diff, sid)
        if key in seen_counts:
            raise ValueError(f"Duplicate (difficulty, source_id) in ref27b_counts.csv: {diff}")
        seen_counts.add(key)

    if seen_inputs != seen_counts:
        only_in = len(seen_inputs - seen_counts)
        only_cnt = len(seen_counts - seen_inputs)
        raise ValueError(
            f"(difficulty, source_id) mismatch between inputs and counts (only_inputs={only_in}, only_counts={only_cnt})"
        )

    if require_exact_totals:
        if (
            len(entries) != 1489
            or manifest_doc.get("eligible_count") != 1489
            or manifest_doc.get("skipped_count") != 8
        ):
            raise ValueError(
                f"Expected 1489 eligible & 8 skipped, got entries={len(entries)} "
                f"manifest=({manifest_doc.get('eligible_count')}, {manifest_doc.get('skipped_count')})"
            )
        if tier_counts != {"easy": 497, "medium": 497, "hard": 495}:
            raise ValueError(f"Unexpected per-tier counts: {tier_counts}")

    return {
        "manifest_export": manifest_doc,
        "eligible_count": len(entries),
        "skipped_count": int(manifest_doc.get("skipped_count", 0)),
        "per_tier_counts": tier_counts,
        "eligible": entries,
    }


def load_author494_parquet(parquet_path: Path) -> dict[str, Any]:
    """Load author 494 test.parquet without printing or leaking problem/answer strings."""
    import pandas as pd

    if not parquet_path.is_file():
        raise ValueError(f"Author test parquet does not exist: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    rows: list[dict[str, Any]] = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        ei = _parse_extra_info(row["extra_info"])
        prob = str(ei.get("problem") or "")
        ans = str(ei.get("answer") or "")
        t_prob = str(ei.get("transfer_problem") or "")
        t_ans = str(ei.get("transfer_answer") or "")
        if not (prob.strip() and ans.strip() and t_prob.strip() and t_ans.strip()):
            raise ValueError(f"Incomplete problem/transfer fields at author row_index={idx}")
        pre_same = float(ei["pre_solve_rate"])
        pre_transfer = float(ei["pre_solve_rate_transfer_problem"])
        rows.append(
            {
                "author_row_index": idx,
                "author_source_id": (
                    str(ei["source_id"]) if ei.get("source_id") is not None else None
                ),
                "orig_hash": problem_text_hash(prob),
                "problem": prob,
                "answer": ans,
                "transfer_problem": t_prob,
                "transfer_answer": t_ans,
                "pre_solve_rate": pre_same,
                "pre_solve_rate_transfer_problem": pre_transfer,
            }
        )
    if not rows:
        raise ValueError(f"Author parquet is empty: {parquet_path}")
    return {
        "parquet_sha256": _sha256_file(parquet_path),
        "row_count": len(rows),
        "rows": rows,
    }


def match_selfbuilt_and_author(
    bundle_dir: Path,
    author_parquet: Path,
    *,
    require_exact_totals: bool = True,
) -> dict[str, Any]:
    """Match author494 and self-built t021_bundle strictly by normalized original problem text.

    Extra unmatched problems on either side are excluded. Duplicate normalized-text
    hashes on either side are counted and excluded from 1-to-1 matching.
    """
    loaded_bundle = load_and_verify_t021_bundle(
        bundle_dir, require_exact_totals=require_exact_totals
    )
    loaded_author = load_author494_parquet(author_parquet)

    # Group t021_bundle entries by source_id
    sb_by_sid: dict[str, dict[str, Any]] = {}
    inconsistent_sids: set[str] = set()
    for entry in loaded_bundle["eligible"]:
        sid = str(entry["source_id"]).strip()
        diff = str(entry["difficulty"])
        row = entry["row"]
        orig_p = str(row.get("problem") or "")
        orig_a = str(row.get("answer") or "")
        t_p = str(row.get("transfer_problem") or "")
        t_a = str(row.get("transfer_answer") or "")
        if not (orig_p.strip() and orig_a.strip() and t_p.strip() and t_a.strip()):
            raise ValueError(f"Incomplete fields in t021_bundle source_id={sid} diff={diff}")
        old_correct = int(row["student_correct"])
        old_n_scored = int(row.get("student_n_scored", 16))
        if old_n_scored <= 0 or not (0 <= old_correct <= old_n_scored):
            raise ValueError(
                f"Invalid historical pretest counts in t021_bundle source_id={sid} diff={diff}"
            )
        if sid not in sb_by_sid:
            sb_by_sid[sid] = {
                "source_id": sid,
                "orig_hash": problem_text_hash(orig_p),
                "orig_norm": normalize_problem_text(orig_p),
                "problem": orig_p,
                "answer": orig_a,
                "variants_by_tier": {},
            }
        else:
            if normalize_problem_text(orig_p) != sb_by_sid[sid]["orig_norm"]:
                inconsistent_sids.add(sid)
        sb_by_sid[sid]["variants_by_tier"][diff] = {
            "variant_id": diff,
            "tier": diff,
            "problem": t_p,
            "answer": t_a,
            "old_n_correct": old_correct,
            "old_n_scored": old_n_scored,
            "old_p_pre": old_correct / float(old_n_scored),
        }

    if inconsistent_sids:
        raise ValueError(
            f"Inconsistent original problems within source_id count={len(inconsistent_sids)}"
        )

    sb_by_hash: dict[str, list[dict[str, Any]]] = {}
    for srec in sb_by_sid.values():
        sb_by_hash.setdefault(srec["orig_hash"], []).append(srec)

    au_by_hash: dict[str, list[dict[str, Any]]] = {}
    for arec in loaded_author["rows"]:
        au_by_hash.setdefault(arec["orig_hash"], []).append(arec)

    sb_dup_hashes = sum(1 for v in sb_by_hash.values() if len(v) > 1)
    au_dup_hashes = sum(1 for v in au_by_hash.values() if len(v) > 1)

    unique_sb = {h: v[0] for h, v in sb_by_hash.items() if len(v) == 1}
    unique_au = {h: v[0] for h, v in au_by_hash.items() if len(v) == 1}

    matched_hashes = sorted(
        set(unique_sb.keys()) & set(unique_au.keys()),
        key=lambda h: int(unique_au[h]["author_row_index"]),
    )

    matched_problems: list[dict[str, Any]] = []
    tier_counts = {d: 0 for d in DIFFICULTY_ORDER}
    var_count_hist: dict[str, int] = {"1": 0, "2": 0, "3": 0}
    orig_answer_mismatch_count = 0

    for h in matched_hashes:
        srec = unique_sb[h]
        arec = unique_au[h]
        if srec["answer"].strip() != arec["answer"].strip():
            orig_answer_mismatch_count += 1
        ordered_vars = [
            dict(srec["variants_by_tier"][d])
            for d in DIFFICULTY_ORDER
            if d in srec["variants_by_tier"]
        ]
        for v in ordered_vars:
            tier_counts[v["tier"]] += 1
        v_len_key = str(len(ordered_vars))
        var_count_hist[v_len_key] = var_count_hist.get(v_len_key, 0) + 1

        matched_problems.append(
            {
                "source_id": srec["source_id"],
                "author_row_index": int(arec["author_row_index"]),
                "orig_hash": h,
                # Keep author's canonical original problem/answer string (same normalized text)
                "problem": arec["problem"],
                "answer": arec["answer"],
                "selfbuilt_answer": srec["answer"],
                "author_old_pre_solve_rate": float(arec["pre_solve_rate"]),
                "selfbuilt_variants": ordered_vars,
                "author_variant": {
                    "variant_id": "author_transfer",
                    "tier": "author",
                    "problem": arec["transfer_problem"],
                    "answer": arec["transfer_answer"],
                    "old_p_pre": float(arec["pre_solve_rate_transfer_problem"]),
                },
            }
        )

    matched_count = len(matched_problems)
    stats = {
        "selfbuilt_total_sources": len(sb_by_sid),
        "selfbuilt_total_variants": loaded_bundle["eligible_count"],
        "selfbuilt_skipped_in_manifest": loaded_bundle["skipped_count"],
        "selfbuilt_bundle_per_tier_counts": loaded_bundle["per_tier_counts"],
        "author_total_rows": loaded_author["row_count"],
        "author_parquet_sha256": loaded_author["parquet_sha256"],
        "selfbuilt_dup_hashes": sb_dup_hashes,
        "author_dup_hashes": au_dup_hashes,
        "matched_count": matched_count,
        "author_only_count": loaded_author["row_count"] - matched_count,
        "selfbuilt_only_count": len(sb_by_sid) - matched_count,
        "orig_answer_mismatch_count": orig_answer_mismatch_count,
        "matched_selfbuilt_total_variants": sum(tier_counts.values()),
        "matched_variant_count_hist": var_count_hist,
        "matched_tier_counts": tier_counts,
        "matched_source_ids": [p["source_id"] for p in matched_problems],
    }
    return {
        "matched_problems": matched_problems,
        "stats": stats,
    }


def apply_pretest_weights(
    matched_problems: Sequence[Mapping[str, Any]],
    pretest_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Attach bf16 pretest p_pre, n_correct_hybrid, Rasch b, and kit-v19 w to every item."""
    by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for rec in pretest_records:
        key = (str(rec["source_id"]), str(rec["variant_id"]))
        if key in by_key:
            raise ValueError(f"Duplicate pretest record for {key}")
        by_key[key] = rec

    resolved: list[dict[str, Any]] = []
    for prob in matched_problems:
        sid = str(prob["source_id"])
        new_sb_vars: list[dict[str, Any]] = []
        for v in prob["selfbuilt_variants"]:
            vid = str(v["variant_id"])
            pt = by_key.get((sid, vid))
            if pt is None:
                raise ValueError(f"Missing bf16 pretest record for selfbuilt ({sid}, {vid})")
            n_scored = int(pt["n_scored"])
            if n_scored <= 0:
                raise ValueError(f"Invalid pretest n_scored={n_scored} for ({sid}, {vid})")
            n_corr_raw = int(pt["n_correct"])
            p_pre = float(n_corr_raw) / float(n_scored)
            n_corr_16 = (
                n_corr_raw
                if n_scored == 16
                else max(0, min(16, int(round(p_pre * 16.0))))
            )
            _, b_val = difficulty_from_solve_count(n_corr_16, 16)
            w_val = wnorm_weight(n_corr_16)
            new_sb_vars.append(
                {
                    **v,
                    "p_pre": p_pre,
                    "n_correct_hybrid": n_corr_16,
                    "n_correct_raw": n_corr_raw,
                    "n_scored": n_scored,
                    "b": float(b_val),
                    "w": float(w_val),
                }
            )

        au_v = dict(prob["author_variant"])
        pt_a = by_key.get((sid, "author_transfer"))
        if pt_a is None:
            raise ValueError(f"Missing bf16 pretest record for author ({sid}, author_transfer)")
        n_scored_a = int(pt_a["n_scored"])
        if n_scored_a <= 0:
            raise ValueError(f"Invalid author pretest n_scored={n_scored_a} for {sid}")
        n_corr_a_raw = int(pt_a["n_correct"])
        p_pre_a = float(n_corr_a_raw) / float(n_scored_a)
        n_corr_a_16 = (
            n_corr_a_raw
            if n_scored_a == 16
            else max(0, min(16, int(round(p_pre_a * 16.0))))
        )
        _, b_a = difficulty_from_solve_count(n_corr_a_16, 16)
        w_a = wnorm_weight(n_corr_a_16)
        au_v.update(
            {
                "p_pre": p_pre_a,
                "n_correct_hybrid": n_corr_a_16,
                "n_correct_raw": n_corr_a_raw,
                "n_scored": n_scored_a,
                "b": float(b_a),
                "w": float(w_a),
            }
        )

        resolved.append(
            {
                **prob,
                "selfbuilt_variants": new_sb_vars,
                "author_variant": au_v,
            }
        )
    return resolved
