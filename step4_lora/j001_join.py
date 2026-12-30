"""Join J-001 ID+label manifest with read-only pool/ref assets into J-002 manifest.

Provenance mapping (item 16 Risk 3, verified against J-001 t092_core.py:classify_origin
and t092_pipeline.py:export_j002_manifest):
  - Directly allows confirmed source_type == 'self_built'.
  - Maps source_type == 'self_generated' -> 'self_built' ONLY when origin_verified is True
    AND explicit origin/source is in CONFIRMED_SELF_GEN_ORIGINS.
  - NEVER relabels bare/unknown 'self_generated', 'paper_transfer', 'author', or missing origin.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from t093_error_explanation.constants import QUALIFIED_HOMEWORK_LABELS, parse_allowed_grade_labels
from t093_error_explanation.isolation import (
    IsolationViolationError,
    assert_not_test_set_path,
    strip_thinking,
)

CONFIRMED_SELF_GEN_ORIGINS: frozenset[str] = frozenset(
    {"self_generated", "self_gen", "self_built", "supplement_self_generated"}
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    assert_not_test_set_path(path)
    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _write_jsonl_excl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    p = Path(path)
    assert_not_test_set_path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def join_j001_to_j002(
    *,
    j001_manifest_rows: Sequence[Mapping[str, Any]],
    pool_by_source_id: Mapping[str, Mapping[str, Any]],
    ref_solutions_by_source_id: Mapping[str, Mapping[str, Any]],
    expected_split: str,
    other_split_source_ids: Iterable[str],
    allowed_grade_labels: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    exp = str(expected_split).strip().lower()
    if exp not in ("train", "dev"):
        raise ValueError(f"unsupported expected_split={expected_split!r}")
    if other_split_source_ids is None:
        raise ValueError("other_split_source_ids is mandatory (pass explicit opposite-split IDs)")
    forbid = frozenset(str(x) for x in other_split_source_ids)
    allowed_lbls = parse_allowed_grade_labels(allowed_grade_labels)
    req_hw = 2 if exp == "train" else 1

    out_rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "expected_split": exp,
        "input_rows": len(j001_manifest_rows),
        "output_rows": 0,
        "dropped_missing_pool": 0,
        "dropped_missing_variant": 0,
        "dropped_too_few_qualified": 0,
        "rejected_non_self_built": 0,
        "rejected_unverified_self_generated": 0,
        "mapped_self_generated_verified": 0,
        "t065_ref_verified_overlap": 0,
        "other_source_ref_verified": 0,
        "need_ref_generation": 0,
        "other_split_checked_count": len(forbid),
        "allowed_grade_labels": sorted(allowed_lbls),
        "dropped_disallowed_grade": 0,
    }
    seen: set[str] = set()
    for row in j001_manifest_rows:
        sid = str(row.get("source_id") or "").strip()
        if not sid:
            raise ValueError("missing source_id")
        assert_not_test_set_path(sid)
        if sid in forbid:
            raise IsolationViolationError(f"source_id {sid!r} overlaps opposite split")
        if sid in seen:
            raise ValueError(f"duplicate source_id {sid!r}")
        seen.add(sid)

        raw_split = row.get("split")
        if raw_split is None or not str(raw_split).strip():
            raise ValueError(f"{sid}: missing explicit split field")
        row_split = str(raw_split).strip().lower()
        assert_not_test_set_path(row_split)
        if row_split != exp:
            raise IsolationViolationError(f"{sid}: split={row_split!r} != expected {exp!r}")

        pool_item = pool_by_source_id.get(sid)
        if pool_item is None:
            stats["dropped_missing_pool"] += 1
            continue
        variants_map = {str(v["variant_id"]): v for v in (pool_item.get("variants") or ())}
        hws: list[dict[str, Any]] = []
        seen_vids: set[str] = set()
        for q in (row.get("qualified") or ()):
            lbl = str(q.get("label") or "").strip().upper()
            if lbl not in allowed_lbls:
                if lbl in ("C", "D"):
                    stats["dropped_disallowed_grade"] += 1
                continue
            vid = str(q.get("variant_id") or "").strip()
            if not vid:
                raise ValueError(f"{sid}: empty variant_id")
            if vid in seen_vids:
                raise ValueError(f"{sid}: duplicate variant_id {vid!r}")
            seen_vids.add(vid)
            vobj = variants_map.get(vid)
            if vobj is None:
                stats["dropped_missing_variant"] += 1
                continue
            raw_st = vobj.get("source_type")
            if raw_st is None or not str(raw_st).strip():
                raise ValueError(f"{sid}: variant {vid!r} missing explicit source_type")
            st_norm = str(raw_st).strip().lower()
            origin_raw = str(vobj.get("origin") or vobj.get("source") or "").strip().lower()
            if st_norm == "self_built":
                mapped_st = "self_built"
            elif st_norm == "self_generated":
                if vobj.get("origin_verified") is True and origin_raw in CONFIRMED_SELF_GEN_ORIGINS:
                    mapped_st = "self_built"
                    stats["mapped_self_generated_verified"] += 1
                else:
                    stats["rejected_unverified_self_generated"] += 1
                    continue
            else:
                stats["rejected_non_self_built"] += 1
                continue
            hws.append(
                {
                    "homework_id": vid,
                    "problem": str(vobj["problem"]),
                    "answer": str(vobj["answer"]),
                    "solution": str(vobj.get("solution") or ""),
                    "grade_label": lbl,
                    "source_type": mapped_st,
                    "difficulty": str(q.get("difficulty") or vobj.get("difficulty") or "").strip().lower() or None,
                }
            )
        if len(hws) < req_hw:
            stats["dropped_too_few_qualified"] += 1
            continue

        ref_entry = ref_solutions_by_source_id.get(sid)
        ref_vis = None
        ref_ok = False
        ref_src = "missing"
        if ref_entry and ref_entry.get("verified") is True:
            rsrc = str(ref_entry.get("source") or "").strip()
            if not rsrc:
                raise ValueError(f"{sid}: verified ref_solution missing explicit source")
            vis, _, unterm = strip_thinking(str(ref_entry.get("ref_solution") or ""))
            if not unterm and vis.strip():
                ref_vis = vis.strip()
                ref_ok = True
                ref_src = rsrc
                if rsrc == "t065_reused":
                    stats["t065_ref_verified_overlap"] += 1
                else:
                    stats["other_source_ref_verified"] += 1
        if not ref_ok:
            stats["need_ref_generation"] += 1

        out_rows.append(
            {
                "source_id": sid,
                "split": exp,
                "source_problem": str(pool_item["source_problem"]),
                "source_answer": str(pool_item["source_answer"]),
                "ref_solution": ref_vis,
                "ref_solution_verified": ref_ok,
                "ref_solution_source": ref_src,
                "homeworks": hws,
            }
        )
    stats["output_rows"] = len(out_rows)
    return out_rows, stats
