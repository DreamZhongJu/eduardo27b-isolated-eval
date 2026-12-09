"""T-054 W1 run inventory: read-only loading of the pre-registered T-038/T-042/T-044/T-051 runs.

Reuses T-047's transcript-directory parser; records parsing is extended so that runs whose
condition id lives in a different field can still be joined (no metric definition changes).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.context_mining.inventory import (
    _load_transcripts_dir,
    _resolve_first_existing,
)

# Pre-registered input list of T-054 W1 (card "输入" section + Inbox #2/#3).
T054_RUN_SPECS: tuple[dict[str, Any], ...] = (
    {
        "source_task": "T-038",
        "run_dir_name": "t038_stage3_full_20261203_233618",
        "records_relpaths": ("t038_records.jsonl",),
        "transcripts_relpaths": ("transcripts",),
        "pool": "dev",
    },
    {
        "source_task": "T-038",
        "run_dir_name": "t038_stage3_full_20261203_222412",
        "records_relpaths": ("t038_records.jsonl",),
        "transcripts_relpaths": ("transcripts",),
        "pool": "dev",
    },
    {
        "source_task": "T-042",
        "run_dir_name": "t042_stage1_dev94_v2",
        "records_relpaths": (
            "stage1bc/probe_b_records.jsonl",
            "probe_b_records.jsonl",
            "stage1bc/probe_a_records.jsonl",
            "probe_a_records.jsonl",
        ),
        "transcripts_relpaths": ("stage1bc/transcripts", "transcripts"),
        "pool": "dev",
    },
    {
        "source_task": "T-042",
        "run_dir_name": "t042_probe_c_dev100",
        "records_relpaths": ("full/probe_c_records.jsonl", "probe_c_records.jsonl"),
        "transcripts_relpaths": ("full/transcripts", "transcripts"),
        "pool": "dev",
    },
    {
        "source_task": "T-042",
        "run_dir_name": "t042_pa4_dev100",
        "records_relpaths": ("full/pa4_records.jsonl", "pa4_records.jsonl"),
        "transcripts_relpaths": ("full/transcripts", "transcripts"),
        "pool": "dev",
    },
    {
        "source_task": "T-042",
        "run_dir_name": "t042_sw2_pa7_dev100",
        "records_relpaths": ("full/sw2_records.jsonl", "sw2_records.jsonl"),
        "transcripts_relpaths": ("full/transcripts", "transcripts"),
        "pool": "dev",
    },
    {
        "source_task": "T-044",
        "run_dir_name": "t044_library_train800",
        "records_relpaths": (
            "stage1_records.jsonl",
            "full/stage1_records.jsonl",
            "records.jsonl",
        ),
        "transcripts_relpaths": ("transcripts", "full/transcripts"),
        "pool": "train",
    },
    {
        "source_task": "T-044",
        "run_dir_name": "t044_retrieval_dev100",
        "records_relpaths": ("stage2_records.jsonl",),
        "transcripts_relpaths": ("transcripts",),
        "pool": "dev",
    },
    {
        "source_task": "T-044",
        "run_dir_name": "t044_retrieval_v2_dev100",
        "records_relpaths": ("stage3_records.jsonl",),
        "transcripts_relpaths": ("transcripts",),
        "pool": "dev",
    },
    {
        "source_task": "T-051",
        "run_dir_name": "t051_cs_bsp_dev100_v1",
        "records_relpaths": (
            "full/dialogues_ckpt.jsonl",
            "full/stage1_records.jsonl",
            "full/records.jsonl",
            "stage1_records.jsonl",
            "records.jsonl",
        ),
        "transcripts_relpaths": ("full/transcripts", "transcripts"),
        "pool": "dev",
    },
)


def read_records_jsonl(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Read a records JSONL keyed by (condition, source_id, dialogue_idx); last row wins."""
    by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            cid = str(obj.get("condition") or "")
            sid = str(obj.get("source_id") or "")
            try:
                d_idx = int(obj.get("dialogue_idx", 0))
            except (TypeError, ValueError):
                d_idx = 0
            by_key[(cid, sid, d_idx)] = obj
    return by_key


def _record_answer(rec: Mapping[str, Any]) -> Optional[str]:
    for key in ("source_answer", "answer", "gt_answer"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _dir_listing(run_dir: Path, *, max_depth: int = 2, limit: int = 40) -> list[str]:
    """Names-only listing used only to diagnose unresolved records/transcripts paths."""
    out: list[str] = []
    stack: list[tuple[Path, int]] = [(run_dir, 0)]
    while stack and len(out) < limit:
        cur, depth = stack.pop()
        try:
            children = sorted(cur.iterdir())
        except OSError:
            continue
        for child in children:
            rel = str(child.relative_to(run_dir))
            if child.is_dir():
                if rel == "transcripts" or child.name.startswith("."):
                    out.append(rel + "/")
                elif depth + 1 <= max_depth:
                    stack.append((child, depth + 1))
                    out.append(rel + "/")
            else:
                out.append(rel)
            if len(out) >= limit:
                break
    return sorted(out)[:limit]


def _discover_records(run_dir: Path) -> tuple[Optional[Path], list[str]]:
    """Locate a records file inside the same pre-registered run dir when the fixed name misses.

    Only an unambiguous ``*records*.jsonl`` is auto-used; every ``*.jsonl`` under the run dir is
    returned as names-only candidates so a wrong pick is visible in the preflight log.
    """
    skip_dir_tokens = ("smoke", "pretest", "logs", "__pycache__")
    records_hits: list[Path] = []
    jsonl_hits: list[str] = []
    stack: list[tuple[Path, int]] = [(run_dir, 0)]
    while stack:
        cur, depth = stack.pop()
        try:
            children = sorted(cur.iterdir())
        except OSError:
            continue
        for child in children:
            rel = str(child.relative_to(run_dir))
            if child.is_dir():
                if depth + 1 <= 3 and not any(tok in child.name.lower() for tok in skip_dir_tokens):
                    stack.append((child, depth + 1))
            elif child.suffix == ".jsonl":
                jsonl_hits.append(rel)
                if "records" in child.name.lower():
                    records_hits.append(child)
    chosen = records_hits[0] if len(records_hits) == 1 else None
    return chosen, sorted(jsonl_hits)


def load_run(
    runs_root: Path,
    spec: Mapping[str, Any],
    *,
    allowed_source_ids: Optional[set[str]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Return (rows, inventory_entries, dir_meta) for one pre-registered run directory."""
    source_task = str(spec["source_task"])
    run_dir_name = str(spec["run_dir_name"])
    run_dir = runs_root / run_dir_name
    meta: dict[str, Any] = {
        "source_task": source_task,
        "run_dir_name": run_dir_name,
        "run_dir_exists": run_dir.is_dir(),
        "records_path": None,
        "transcripts_dir": None,
    }

    if not run_dir.is_dir():
        return [], [], meta

    rec_path = _resolve_first_existing(run_dir, spec["records_relpaths"])
    tx_dir = _resolve_first_existing(run_dir, spec["transcripts_relpaths"])
    if rec_path is None:
        discovered, jsonl_candidates = _discover_records(run_dir)
        meta["jsonl_candidates"] = jsonl_candidates
        if discovered is not None:
            rec_path = discovered
            meta["records_discovered"] = True
    meta["records_path"] = str(rec_path.relative_to(run_dir)) if rec_path else None
    meta["transcripts_dir"] = str(tx_dir.relative_to(run_dir)) if tx_dir else None

    if rec_path is None or tx_dir is None:
        meta["dir_listing"] = _dir_listing(run_dir)

    if rec_path is None or not rec_path.is_file():
        return [], [], meta

    recs_by_key = read_records_jsonl(rec_path)
    tx_by_key = _load_transcripts_dir(tx_dir) if tx_dir is not None else {}

    cond_groups: dict[str, list[tuple[tuple[str, str, int], dict[str, Any]]]] = {}
    for key, rec in recs_by_key.items():
        cid, sid, _ = key
        if allowed_source_ids is not None and sid not in allowed_source_ids:
            raise ValueError(
                f"Unexpected source_id in {run_dir_name}: condition={cid} source_id={sid!r}"
            )
        cond_groups.setdefault(cid, []).append((key, rec))

    rows: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    for cid in sorted(cond_groups.keys()):
        items = sorted(cond_groups[cid], key=lambda kv: (kv[0][1], kv[0][2]))
        n_dlgs = len(items)
        n_probs = len({k[1] for k, _ in items})
        n_with_tx = 0
        n_wnorm = 0
        n_author = 0
        n_two_gates = 0
        n_both_ok = 0
        cond_rows: list[dict[str, Any]] = []

        for key, rec in items:
            _, sid, d_idx = key
            msgs = tx_by_key.get(key)
            has_tx = msgs is not None and any(
                m.get("role") == "user" and str(m.get("content") or "").strip() for m in msgs
            )
            if has_tx:
                n_with_tx += 1

            w_valid = bool(rec.get("wnorm_valid")) and rec.get("wnorm_g_over_w") is not None
            a_valid = bool(rec.get("author_transfer_valid")) and (
                rec.get("author_transfer_g") is not None
            )
            if w_valid:
                n_wnorm += 1
            if a_valid:
                n_author += 1

            nl = str(rec.get("no_leak") or "")
            tc = str(rec.get("teaching") or "")
            if nl in ("OK", "REJECT") and tc in ("OK", "REJECT"):
                n_two_gates += 1
                if nl == "OK" and tc == "OK":
                    n_both_ok += 1

            if has_tx:
                cond_rows.append(
                    {
                        "source_task": source_task,
                        "run_dir_name": run_dir_name,
                        "condition": cid,
                        "source_id": sid,
                        "dialogue_idx": d_idx,
                        "no_leak": nl,
                        "teaching": tc,
                        "wnorm_valid": w_valid,
                        "wnorm_g_over_w": float(rec["wnorm_g_over_w"]) if w_valid else None,
                        "author_transfer_valid": a_valid,
                        "author_transfer_g": float(rec["author_transfer_g"]) if a_valid else None,
                        "record_answer": _record_answer(rec),
                        "messages": msgs or [],
                    }
                )

        reasons: list[str] = []
        if n_with_tx == 0:
            reasons.append("missing_transcripts")
        elif n_with_tx != n_dlgs:
            reasons.append(f"partial_transcripts({n_with_tx}/{n_dlgs})")
        if n_wnorm == 0:
            reasons.append("missing_self_wnorm_gw")
        if n_author == 0:
            reasons.append("missing_author_gw")
        if n_two_gates == 0:
            reasons.append("missing_two_gates")

        # W1 needs dialogues + per-segment post-test G/W; gates/author line are reported only.
        blocking = [r for r in reasons if r in ("missing_transcripts", "missing_self_wnorm_gw")]
        included = len(blocking) == 0

        entries.append(
            {
                "source_task": source_task,
                "run_dir_name": run_dir_name,
                "condition": cid,
                "n_dialogues": n_dlgs,
                "n_problems": n_probs,
                "n_with_transcripts": n_with_tx,
                "n_self_wnorm_valid": n_wnorm,
                "n_author_valid": n_author,
                "n_with_two_gates": n_two_gates,
                "n_both_gates_ok": n_both_ok,
                "included": included,
                "skip_reason": ",".join(reasons) if reasons else None,
            }
        )
        if included:
            rows.extend(cond_rows)

    return rows, entries, meta


def load_all_runs(
    runs_root: Path,
    *,
    dev_source_ids: Optional[set[str]],
    run_specs: Sequence[Mapping[str, Any]] = T054_RUN_SPECS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load every pre-registered run; dev runs are restricted to the dev source-id set."""
    all_rows: list[dict[str, Any]] = []
    all_entries: list[dict[str, Any]] = []
    all_meta: list[dict[str, Any]] = []
    for spec in run_specs:
        pool = str(spec.get("pool") or "dev")
        allowed = dev_source_ids if pool == "dev" else None
        try:
            rows, entries, meta = load_run(runs_root, spec, allowed_source_ids=allowed)
        except ValueError:
            rows, entries, meta = [], [], {
                "source_task": str(spec["source_task"]),
                "run_dir_name": str(spec["run_dir_name"]),
                "run_dir_exists": (runs_root / str(spec["run_dir_name"])).is_dir(),
                "records_path": None,
                "transcripts_dir": None,
            }
            entries.append(
                {
                    "source_task": str(spec["source_task"]),
                    "run_dir_name": str(spec["run_dir_name"]),
                    "condition": "(none)",
                    "n_dialogues": 0,
                    "n_problems": 0,
                    "n_with_transcripts": 0,
                    "n_self_wnorm_valid": 0,
                    "n_author_valid": 0,
                    "n_with_two_gates": 0,
                    "n_both_gates_ok": 0,
                    "included": False,
                    "skip_reason": "source_id_not_in_dev_answers",
                }
            )
        meta["pool"] = pool
        if not entries:
            entries.append(
                {
                    "source_task": str(spec["source_task"]),
                    "run_dir_name": str(spec["run_dir_name"]),
                    "condition": "(none)",
                    "n_dialogues": 0,
                    "n_problems": 0,
                    "n_with_transcripts": 0,
                    "n_self_wnorm_valid": 0,
                    "n_author_valid": 0,
                    "n_with_two_gates": 0,
                    "n_both_gates_ok": 0,
                    "included": False,
                    "skip_reason": (
                        "run_dir_missing"
                        if not meta["run_dir_exists"]
                        else "records_file_missing"
                    ),
                }
            )
        all_rows.extend(rows)
        all_entries.extend(entries)
        all_meta.append(meta)
    return all_rows, all_entries, all_meta
