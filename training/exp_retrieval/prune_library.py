"""CPU-only library pruning against T-041 test-overlap exclusions (Inbox #2 / #3).

Reads T-041's ``matched_ids_private.json``, finds any excluded training
``source_id``s present in Stage 1's 800-problem sample or 181-problem library,
and writes a clean pruned library copy without modifying the original Stage 1
library.

Privacy guarantee: NEVER prints or writes problem text, answers, or transcripts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from training.exp_retrieval.experience_repo import (
    ExperienceEntry,
    load_experience_library,
    save_experience_library,
)
from training.routeA_reward.stage2_dev_sim import DEFAULT_BASE
from training.routeA_train.prepare_parquet import atomic_write_json

DEFAULT_T041_MATCHED_IDS = (
    DEFAULT_BASE / "runs" / "t041_overlap_20261205_v1" / "matched_ids_private.json"
)


def extract_t041_excluded_train_ids(matched_ids_path: Path) -> tuple[set[str], dict[str, Any]]:
    """Extract D_our_train source_ids flagged by T-041 in matched_ids_private.json."""
    if not matched_ids_path.is_file():
        raise FileNotFoundError(f"T-041 matched_ids_private.json not found: {matched_ids_path}")
    data = json.loads(matched_ids_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("matched_ids_private.json top-level must be a JSON object")

    excluded: set[str] = set()
    by_left_counts: dict[str, int] = {}

    for left_name in ("selfbuilt", "author494"):
        left_obj = data.get(left_name)
        if not isinstance(left_obj, Mapping):
            continue
        left_ids: set[str] = set()

        # Prefer D_our_train; fallback to D_our_all (stripping "Dtr:") if needed.
        right_key = "D_our_train" if isinstance(left_obj.get("D_our_train"), Mapping) else "D_our_all"
        right_obj = left_obj.get(right_key)
        if not isinstance(right_obj, Mapping):
            by_left_counts[left_name] = 0
            continue

        for bucket_name in ("orig", "variant_all"):
            hits = right_obj.get(bucket_name)
            if not isinstance(hits, list):
                continue
            for hit in hits:
                if not isinstance(hit, Mapping):
                    continue
                for ref in hit.get("matched_refs") or []:
                    if not isinstance(ref, Mapping):
                        continue
                    for row_ref in ref.get("row_refs") or []:
                        raw_id: str | None = None
                        if isinstance(row_ref, (list, tuple)) and len(row_ref) >= 1:
                            raw_id = str(row_ref[0])
                        elif isinstance(row_ref, Mapping) and row_ref.get("source_id") is not None:
                            raw_id = str(row_ref["source_id"])
                        elif isinstance(row_ref, str):
                            raw_id = row_ref
                        if raw_id is None:
                            continue
                        if right_key == "D_our_all":
                            if raw_id.startswith("Dtr:"):
                                raw_id = raw_id[len("Dtr:") :]
                            elif raw_id.startswith("Dva:"):
                                continue
                        left_ids.add(raw_id)

        excluded.update(left_ids)
        by_left_counts[left_name] = len(left_ids)

    meta = {
        "matched_ids_path": str(matched_ids_path),
        "excluded_train_ids_count": len(excluded),
        "by_left_counts": by_left_counts,
    }
    return excluded, meta


def assert_no_excluded_ids_in_library(
    entries: Sequence[ExperienceEntry],
    excluded_ids: set[str],
) -> None:
    """Hard runtime assertion: no entry in the library may belong to ``excluded_ids``."""
    bad = {str(e.source_id) for e in entries if str(e.source_id) in excluded_ids}
    if bad:
        raise AssertionError(
            f"Anti-leakage violation: {len(bad)} T-041 excluded problem(s) found in library"
        )


def assert_query_embed_matches_library(query_model_name: str, lib_model_name: str) -> None:
    """Hard runtime assertion: Stage 2 query encoder must match Stage 1 index model."""
    if str(query_model_name).strip() != str(lib_model_name).strip():
        raise AssertionError(
            f"Query embedding model mismatch: query={query_model_name!r} vs library={lib_model_name!r}"
        )


def prune_experience_library(
    *,
    stage1_dir: Path,
    pruned_lib_dir: Path,
    matched_ids_path: Path = DEFAULT_T041_MATCHED_IDS,
    audit_out_path: Path | None = None,
) -> tuple[list[ExperienceEntry], np.ndarray, dict[str, Any], set[str], dict[str, Any]]:
    """Create a pruned copy of Stage 1's library excluding all T-041 matched IDs."""
    excluded_ids, t041_meta = extract_t041_excluded_train_ids(matched_ids_path)

    selected_ids_path = stage1_dir / "selected_train_ids.json"
    selected_800_ids: set[str] = set()
    if selected_ids_path.is_file():
        sel_obj = json.loads(selected_ids_path.read_text(encoding="utf-8"))
        selected_800_ids = {str(x) for x in (sel_obj.get("source_ids") or [])}

    src_lib_dir = stage1_dir / "experience_library"
    entries, embeddings, lib_meta = load_experience_library(src_lib_dir)
    if len(entries) != int(embeddings.shape[0]):
        raise ValueError(
            f"Stage 1 library mismatch: entries={len(entries)} vs embeddings={embeddings.shape[0]}"
        )

    lib_problem_ids = {str(e.source_id) for e in entries}
    in_800_ids = selected_800_ids & excluded_ids
    in_lib_ids = lib_problem_ids & excluded_ids

    keep_indices: list[int] = []
    pruned_entries: list[ExperienceEntry] = []
    for idx, entry in enumerate(entries):
        if str(entry.source_id) in excluded_ids:
            continue
        keep_indices.append(idx)
        pruned_entries.append(entry)

    pruned_embeddings = (
        embeddings[keep_indices]
        if keep_indices
        else np.zeros((0, embeddings.shape[1] if embeddings.ndim == 2 else 0), dtype=np.float32)
    )
    assert_no_excluded_ids_in_library(pruned_entries, excluded_ids)

    remaining_unique_problems = len({str(e.source_id) for e in pruned_entries})
    entries_removed = len(entries) - len(pruned_entries)

    pruned_meta = dict(lib_meta)
    pruned_meta.update(
        {
            "pruned_from_stage1_dir": str(stage1_dir),
            "t041_excluded_ids_count": len(excluded_ids),
            "t041_in_800_count": len(in_800_ids),
            "t041_in_library_problems_count": len(in_lib_ids),
            "entries_before_prune": len(entries),
            "entries_removed_by_t041": entries_removed,
            "n_entries": len(pruned_entries),
            "n_unique_problems": remaining_unique_problems,
        }
    )
    save_experience_library(pruned_lib_dir, pruned_entries, pruned_embeddings, pruned_meta)

    audit = {
        "t041_matched_ids_path": str(matched_ids_path),
        "t041_by_left_counts": t041_meta["by_left_counts"],
        "excluded_ids_total": len(excluded_ids),
        "in_800_selected_count": len(in_800_ids),
        "in_library_problems_count": len(in_lib_ids),
        "entries_before_count": len(entries),
        "entries_removed_count": entries_removed,
        "entries_remaining_count": len(pruned_entries),
        "unique_problems_before_count": len(lib_problem_ids),
        "unique_problems_remaining_count": remaining_unique_problems,
        "source_library_preserved": str(src_lib_dir),
        "pruned_library_dir": str(pruned_lib_dir),
    }
    if audit_out_path is not None:
        atomic_write_json(audit_out_path, audit)

    return pruned_entries, pruned_embeddings, pruned_meta, excluded_ids, audit
