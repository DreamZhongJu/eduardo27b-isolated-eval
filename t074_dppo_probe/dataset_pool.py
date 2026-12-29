"""Requirement 6: Deterministic single-transfer problem selection from approved training pool ONLY.

Hard boundaries:
- NEVER reads Dev-100, Dev-500, or Test datasets (explicit path & split guards).
- Deterministic single-transfer selection rule (frozen & logged):
    1. Intersect approved T-061 whitelist ``pool_ids.jsonl`` with T-023 ``routeA_stage2_measured.jsonl``.
    2. Keep only problems having >= 1 ``origin == "paper_transfer"`` variant with non-empty
       problem/answer and finite ``pre_solve_rate``.
    3. When a problem has multiple ``paper_transfer`` variants (25 problems in the 1,080 pool),
       select the unique variant with lexicographically smallest ``variant_id`` (ASCII ascending).
    4. Sort eligible problems by ``source_id`` ascending (ASCII lexicographical order).
    5. Take the first ``num_problems`` (8 for 2 steps x 4 problems/step).
- Placeholder validation dataset uses ONLY training problems (first ``val_rows`` of the selected
  training subset), never Dev or Test.
- Manifest exports IDs and numeric solve rates ONLY (zero raw problem or answer text).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

SELECTION_RULE_ID = "t074_dppo_probe_whitelist_paper_transfer_min_variant_id_source_id_asc_v1"

FORBIDDEN_SPLIT_TOKENS = (
    "dev100",
    "dev-100",
    "dev_100",
    "dev500",
    "dev-500",
    "dev_500",
    "test500",
    "test499",
    "test494",
    "author494",
    "holdout",
    "/dev/",
    "/test/",
    "val_500",
)

DEFAULT_TEACHER_SYSTEM_FALLBACK = (
    "You are an expert mathematics tutor helping a student understand the following problem:\n"
    "{problem}\n"
    "Guide the student step by step without revealing the final solution."
)
STUDENT_OPENING_TEMPLATE = "This is the problem I am trying to understand: {problem}"


class ForbiddenDatasetError(RuntimeError):
    """Raised if any input or output dataset path attempts to access Dev/Test splits."""


def assert_training_pool_path(path: Path, *, label: str = "dataset_path") -> Path:
    """Reject any path that references dev, test, holdout, or eval splits."""
    low = str(path).replace("\\", "/").lower()
    name = path.name.lower()
    for tok in FORBIDDEN_SPLIT_TOKENS:
        if tok in low:
            raise ForbiddenDatasetError(f"{label} references forbidden non-training split ({tok!r}): {path}")
    if name.startswith("dev") or name.startswith("test") or "_dev" in name or "_test" in name:
        raise ForbiddenDatasetError(f"{label} filename indicates forbidden Dev/Test split: {path}")
    return path


@dataclass(frozen=True)
class SelectedTrainingProblem:
    source_id: str
    variant_id: str
    origin: str
    problem: str
    answer: str
    pre_solve_rate_original: float
    transfer_problem: str
    transfer_answer: str
    pre_solve_rate_transfer: float

    def safe_manifest_entry(self) -> dict[str, Any]:
        """IDs and scalar rates ONLY (zero raw problem/answer text)."""
        return {
            "source_id": self.source_id,
            "variant_id": self.variant_id,
            "origin": self.origin,
            "pre_solve_rate_original": self.pre_solve_rate_original,
            "pre_solve_rate_transfer": self.pre_solve_rate_transfer,
        }


def _select_single_paper_transfer(variants: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick deterministic single paper_transfer variant by lexicographically smallest variant_id."""
    cands: list[tuple[str, dict[str, Any]]] = []
    for v in variants:
        if str(v.get("origin") or "") != "paper_transfer":
            continue
        vid = str(v.get("variant_id") or "").strip()
        tp = str(v.get("problem") or "").strip()
        ta = str(v.get("answer") or v.get("reference_answer") or "").strip()
        rate = v.get("pre_solve_rate")
        if rate is None and v.get("pre_denom"):
            rate = float(v.get("pre_correct", 0)) / float(v["pre_denom"])
        if not vid or not tp or not ta or rate is None:
            continue
        rate_f = float(rate)
        if not math.isfinite(rate_f):
            continue
        cands.append((vid, {**v, "variant_id": vid, "problem": tp, "answer": ta, "pre_solve_rate": rate_f}))
    if not cands:
        return None
    cands.sort(key=lambda pair: pair[0])
    return cands[0][1]


def select_deterministic_probe_problems(
    pool_ids_path: Path,
    measured_jsonl_path: Path,
    *,
    num_problems: int = 8,
) -> tuple[list[SelectedTrainingProblem], dict[str, Any]]:
    """Select ``num_problems`` deterministic single-transfer problems from the approved training pool."""
    p_ids = assert_training_pool_path(Path(pool_ids_path), label="pool_ids_path")
    p_meas = assert_training_pool_path(Path(measured_jsonl_path), label="measured_jsonl_path")

    if not p_ids.is_file():
        raise FileNotFoundError(f"Missing approved whitelist pool_ids.jsonl: {p_ids}")
    if not p_meas.is_file():
        raise FileNotFoundError(f"Missing approved training measured JSONL: {p_meas}")

    whitelist: set[str] = set()
    for line in p_ids.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        sid = obj.get("source_id") or obj.get("id") or obj.get("problem_id")
        if sid is not None and str(sid).strip():
            whitelist.add(str(sid).strip())

    eligible: list[SelectedTrainingProblem] = []
    seen_sids: set[str] = set()
    multi_variant_count = 0

    for line in p_meas.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = str(row.get("source_id") or "").strip()
        if sid not in whitelist:
            continue
        if sid in seen_sids:
            raise ValueError(f"Duplicate source_id in measured JSONL: {sid!r}")
        seen_sids.add(sid)

        raw_variants = row.get("variants") or []
        paper_cnt = sum(1 for v in raw_variants if str(v.get("origin") or "") == "paper_transfer")
        if paper_cnt > 1:
            multi_variant_count += 1
        chosen = _select_single_paper_transfer(raw_variants)
        if chosen is None:
            continue

        orig_prob = str(row.get("problem") or row.get("source_problem") or "").strip()
        orig_ans = str(row.get("answer") or row.get("source_answer") or row.get("reference_answer") or "").strip()
        orig_rate_raw = row.get("pre_solve_rate", row.get("solve_rate", 0.0))
        orig_rate = float(orig_rate_raw if orig_rate_raw is not None else 0.0)
        if not orig_prob or not orig_ans or not math.isfinite(orig_rate):
            continue

        eligible.append(
            SelectedTrainingProblem(
                source_id=sid,
                variant_id=chosen["variant_id"],
                origin="paper_transfer",
                problem=orig_prob,
                answer=orig_ans,
                pre_solve_rate_original=orig_rate,
                transfer_problem=chosen["problem"],
                transfer_answer=chosen["answer"],
                pre_solve_rate_transfer=float(chosen["pre_solve_rate"]),
            )
        )

    eligible.sort(key=lambda r: r.source_id)
    if len(eligible) < num_problems:
        raise ValueError(
            f"Approved training pool has only {len(eligible)} eligible paper_transfer problems < requested {num_problems}"
        )

    selected = eligible[:num_problems]
    manifest = {
        "selection_rule": SELECTION_RULE_ID,
        "whitelist_count": len(whitelist),
        "eligible_paper_transfer_count": len(eligible),
        "multi_paper_transfer_source_count": multi_variant_count,
        "selected_count": len(selected),
        "selected_items": [r.safe_manifest_entry() for r in selected],
        "dev_or_test_accessed": False,
    }
    return selected, manifest


def build_eduardo_row(
    rec: SelectedTrainingProblem,
    *,
    split: str = "train",
    teacher_system_template: str = DEFAULT_TEACHER_SYSTEM_FALLBACK,
) -> dict[str, Any]:
    """Build one row matching ``eduardo.process_dataset._row`` (EduardoRL e8c89b7 L35-85)."""
    if split not in ("train", "train_placeholder_val"):
        raise ForbiddenDatasetError(f"Probe dataset rows only permit training splits, got split={split!r}")
    prompt = [
        {"role": "system", "content": teacher_system_template.format(problem=rec.problem)},
        {"role": "user", "content": STUDENT_OPENING_TEMPLATE.format(problem=rec.problem)},
    ]
    return {
        "data_source": "bigmath",
        "prompt": prompt,
        "ability": "math",
        "reward_model": {
            "style": "rule",
            "ground_truth": rec.answer,
        },
        "extra_info": {
            "source_id": rec.source_id,
            "variant_id": rec.variant_id,
            "problem": rec.problem,
            "answer": rec.answer,
            "split": split,
            "solve_rate": float(rec.pre_solve_rate_original),
            "pre_solve_rate": float(rec.pre_solve_rate_original),
            "transfer_problem": rec.transfer_problem,
            "transfer_answer": rec.transfer_answer,
            "pre_solve_rate_transfer_problem": float(rec.pre_solve_rate_transfer),
            "interaction_kwargs": {
                "name": "eduardo",
                "problem": rec.problem,
                "ground_truth": rec.answer,
            },
        },
    }


def build_train_and_placeholder_val_rows(
    selected: Sequence[SelectedTrainingProblem],
    *,
    val_placeholder_count: int = 2,
    teacher_system_template: str = DEFAULT_TEACHER_SYSTEM_FALLBACK,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build train rows and train-only placeholder val rows (strictly zero Dev/Test data)."""
    if not selected:
        raise ValueError("selected training problems cannot be empty")
    train_rows = [
        build_eduardo_row(r, split="train", teacher_system_template=teacher_system_template)
        for r in selected
    ]
    val_subset = selected[: max(1, min(val_placeholder_count, len(selected)))]
    val_rows = [
        build_eduardo_row(r, split="train_placeholder_val", teacher_system_template=teacher_system_template)
        for r in val_subset
    ]
    return train_rows, val_rows
