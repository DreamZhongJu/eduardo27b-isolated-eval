"""T-092 -> T-093 manifest contract loader and strict validator.

No file hashing is performed (per worker rule 12-26). Checks existence, JSONL
schema, test-set exclusion, C/D qualification, distinct homework pairs,
train/dev disjointness, and T-065 reference-solution reuse normalization.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from .constants import DISALLOWED_HOMEWORK_SOURCES, QUALIFIED_HOMEWORK_LABELS, parse_allowed_grade_labels
from .isolation import (
    IsolationViolationError,
    assert_not_test_set_path,
    assert_paths_safe,
    strip_thinking,
)

_WS_RE = re.compile(r"\s+")


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", str(text or "")).strip().lower()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    p = Path(path)
    assert_not_test_set_path(p)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if not isinstance(obj, Mapping):
                raise ValueError(f"{p}:{line_no}: expected JSON object")
            rows.append(dict(obj))
    return rows


def _validate_homework(hw: Mapping[str, Any], *, source_id: str, hw_idx: int, allowed_grade_labels: frozenset[str] = QUALIFIED_HOMEWORK_LABELS) -> dict[str, Any]:
    hw_id = str(hw.get("homework_id") or "").strip()
    if not hw_id:
        raise ValueError(f"{source_id}: homework[{hw_idx}] missing homework_id")
    assert_not_test_set_path(hw_id)

    problem = str(hw.get("problem") or "").strip()
    if not problem:
        raise ValueError(f"{source_id}: homework[{hw_idx}] missing problem")
    answer = str(hw.get("answer") or "").strip()
    if not answer:
        raise ValueError(f"{source_id}: homework[{hw_idx}] missing answer")

    label = str(hw.get("grade_label") or "").strip().upper()
    if label not in allowed_grade_labels:
        raise ValueError(
            f"{source_id}: homework[{hw_idx}] grade_label={label!r} not in {sorted(allowed_grade_labels)}"
        )

    raw_st = hw.get("source_type")
    if raw_st is None or not str(raw_st).strip():
        raise ValueError(f"{source_id}: homework[{hw_idx}] missing explicit source_type")
    source_type = str(raw_st).strip().lower()
    if source_type in DISALLOWED_HOMEWORK_SOURCES:
        raise IsolationViolationError(
            f"{source_id}: homework[{hw_idx}] uses disallowed source_type={source_type!r}"
        )

    solution = str(hw.get("solution") or "").strip()
    difficulty = str(hw.get("difficulty") or "").strip().lower() or None
    return {
        "homework_id": hw_id,
        "problem": problem,
        "answer": answer,
        "solution": solution,
        "grade_label": label,
        "source_type": source_type,
        "origin": str(hw.get("origin") or "").strip().lower() or None,
        "difficulty": difficulty,
    }


def _normalize_ref_solution(row: Mapping[str, Any]) -> tuple[Optional[str], bool, str]:
    """Reuse T-065 verified visible solution when present (stripping any thinking)."""
    raw_ref = row.get("ref_solution")
    raw_ver = row.get("ref_solution_verified", False)
    if not isinstance(raw_ver, bool):
        raise ValueError("ref_solution_verified must be a strict JSON boolean")
    verified = raw_ver
    src = str(row.get("ref_solution_source") or "").strip() or "missing"
    if not raw_ref or not verified:
        return None, False, "missing"
    vis, _, unterminated = strip_thinking(str(raw_ref))
    if unterminated or not vis.strip():
        return None, False, "missing"
    if src == "missing":
        src = "t065_reused"
    return vis.strip(), True, src


def load_manifest(
    path: Path,
    *,
    expected_split: str = "train",
    min_homeworks: Optional[int] = None,
    forbidden_source_ids: Optional[Iterable[str]] = None,
    allowed_grade_labels: Optional[Iterable[str] | str] = None,
) -> list[dict[str, Any]]:
    """Load and validate a T-092 JSONL manifest for T-093."""
    exp_split = str(expected_split).strip().lower()
    if exp_split not in ("train", "dev"):
        raise IsolationViolationError(f"unsupported split {exp_split!r}; test split is forbidden")
    req_hw = min_homeworks if min_homeworks is not None else (2 if exp_split == "train" else 1)
    forbidden_ids = frozenset(str(x) for x in (forbidden_source_ids or ()))
    allowed_lbls = parse_allowed_grade_labels(allowed_grade_labels)

    assert_paths_safe([path])
    raw_rows = read_jsonl(Path(path))
    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        sid = str(row.get("source_id") or "").strip()
        if not sid:
            raise ValueError(f"row {idx}: missing source_id")
        assert_not_test_set_path(sid)
        if sid in seen_ids:
            raise ValueError(f"duplicate source_id {sid!r} in manifest")
        if sid in forbidden_ids:
            raise IsolationViolationError(f"source_id {sid!r} overlaps forbidden split")
        seen_ids.add(sid)

        raw_sp = row.get("split")
        if raw_sp is None or not str(raw_sp).strip():
            raise ValueError(f"{sid}: missing explicit split field")
        row_split = str(raw_sp).strip().lower()
        assert_not_test_set_path(row_split)
        if row_split != exp_split:
            raise IsolationViolationError(
                f"{sid}: row split={row_split!r} does not match expected {exp_split!r}"
            )

        src_prob = str(row.get("source_problem") or "").strip()
        src_ans = str(row.get("source_answer") or "").strip()
        if not src_prob or not src_ans:
            raise ValueError(f"{sid}: missing source_problem or source_answer")

        hws_raw = row.get("homeworks")
        if not isinstance(hws_raw, Sequence) or isinstance(hws_raw, (str, bytes)):
            raise ValueError(f"{sid}: homeworks must be a list")
        if len(hws_raw) < req_hw:
            raise ValueError(f"{sid}: expected >= {req_hw} qualified homeworks, got {len(hws_raw)}")

        hws = [_validate_homework(hw, source_id=sid, hw_idx=j, allowed_grade_labels=allowed_lbls) for j, hw in enumerate(hws_raw)]
        seen_hw_ids: set[str] = set()
        seen_hw_norms: set[str] = set()
        for hw in hws:
            if hw["homework_id"] in seen_hw_ids:
                raise ValueError(f"{sid}: duplicate homework_id {hw['homework_id']!r}")
            norm_p = _norm_ws(hw["problem"])
            if norm_p in seen_hw_norms:
                raise ValueError(f"{sid}: duplicate normalized homework problem text")
            if norm_p == _norm_ws(src_prob):
                raise ValueError(f"{sid}: homework problem identical to example problem")
            seen_hw_ids.add(hw["homework_id"])
            seen_hw_norms.add(norm_p)

        ref_vis, ref_ok, ref_src = _normalize_ref_solution(row)
        validated.append(
            {
                "source_id": sid,
                "split": exp_split,
                "source_problem": src_prob,
                "source_answer": src_ans,
                "ref_solution": ref_vis,
                "ref_solution_verified": ref_ok,
                "ref_solution_source": ref_src,
                "homeworks": hws,
                "locked_pair": (hws[0], hws[1]) if len(hws) >= 2 else (hws[0],),
            }
        )
    return validated


def assert_train_dev_disjoint(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
) -> None:
    t_ids = {str(r["source_id"]) for r in train_rows}
    d_ids = {str(r["source_id"]) for r in dev_rows}
    overlap = t_ids & d_ids
    if overlap:
        raise IsolationViolationError(f"train/dev source_id overlap count={len(overlap)}")
