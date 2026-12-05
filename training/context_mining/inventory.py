"""Read-only dev-set run discovery and inventory checks for T-047."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

# Explicit allowlist of dev-set runs specified in T-047 (T-045 & all train/test splits strictly excluded).
ALLOWED_DEV_RUN_SPECS: tuple[dict[str, Any], ...] = (
    {
        "source_task": "T-038",
        "run_dir_name": "t038_stage3_full_20261203_233618",
        "records_relpaths": ("t038_records.jsonl",),
        "transcripts_relpaths": ("transcripts",),
        "allowed_conditions": None,  # C1..C8
        "skipped_placeholder_condition": None,
    },
    {
        "source_task": "T-042",
        "run_dir_name": "t042_stage1_dev94_v2",
        "records_relpaths": ("stage1bc/probe_b_records.jsonl", "probe_b_records.jsonl"),
        "transcripts_relpaths": ("stage1bc/transcripts", "transcripts"),
        "allowed_conditions": None,
        "skipped_placeholder_condition": "S0/S1(stage1_probe_b)",
    },
    {
        "source_task": "T-042",
        "run_dir_name": "t042_probe_c_dev100",
        "records_relpaths": ("full/probe_c_records.jsonl", "probe_c_records.jsonl"),
        "transcripts_relpaths": ("full/transcripts", "transcripts"),
        "allowed_conditions": None,  # SW, S0
        "skipped_placeholder_condition": None,
    },
    {
        "source_task": "T-042",
        "run_dir_name": "t042_pa4_dev100",
        "records_relpaths": ("full/pa4_records.jsonl", "pa4_records.jsonl"),
        "transcripts_relpaths": ("full/transcripts", "transcripts"),
        "allowed_conditions": None,
        "skipped_placeholder_condition": "PA-4/PA-5/PA-0",
    },
    {
        "source_task": "T-042",
        "run_dir_name": "t042_sw2_pa7_dev100",
        "records_relpaths": ("full/sw2_records.jsonl", "sw2_records.jsonl"),
        "transcripts_relpaths": ("full/transcripts", "transcripts"),
        "allowed_conditions": ("SW-2",),
        "skipped_placeholder_condition": "PA-7(posttest_only)",
    },
    {
        "source_task": "T-044",
        "run_dir_name": "t044_retrieval_dev100",
        "records_relpaths": ("stage2_records.jsonl",),
        "transcripts_relpaths": ("transcripts",),
        "allowed_conditions": None,  # R
        "skipped_placeholder_condition": None,
    },
    {
        "source_task": "T-044",
        "run_dir_name": "t044_retrieval_v2_dev100",
        "records_relpaths": ("stage3_records.jsonl",),
        "transcripts_relpaths": ("transcripts",),
        "allowed_conditions": None,  # C3_PRIME, R2
        "skipped_placeholder_condition": None,
    },
)


@dataclass(frozen=True)
class LoadedDialogueRecord:
    """In-memory joined dialogue record + messages (raw messages stay in-memory only)."""

    source_task: str
    run_dir_name: str
    condition: str
    source_id: str
    dialogue_idx: int
    no_leak: str
    teaching: str
    wnorm_valid: bool
    wnorm_g_over_w: Optional[float]
    author_transfer_valid: bool
    author_transfer_g: Optional[float]
    messages: list[dict[str, str]]


@dataclass(frozen=True)
class ConditionInventoryEntry:
    """Numeric/boolean-only inventory report row for one condition (zero raw text)."""

    source_task: str
    run_dir_name: str
    condition: str
    n_dialogues: int
    n_problems: int
    n_with_transcripts: int
    has_transcripts: bool
    n_self_wnorm_valid: int
    has_self_wnorm_gw: bool
    n_author_valid: int
    has_author_gw: bool
    n_with_two_gates: int
    n_both_gates_ok: int
    has_two_gates: bool
    included: bool
    skip_reason: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_task": self.source_task,
            "run_dir_name": self.run_dir_name,
            "condition": self.condition,
            "n_dialogues": self.n_dialogues,
            "n_problems": self.n_problems,
            "n_with_transcripts": self.n_with_transcripts,
            "has_transcripts": self.has_transcripts,
            "n_self_wnorm_valid": self.n_self_wnorm_valid,
            "has_self_wnorm_gw": self.has_self_wnorm_gw,
            "n_author_valid": self.n_author_valid,
            "has_author_gw": self.has_author_gw,
            "n_with_two_gates": self.n_with_two_gates,
            "n_both_gates_ok": self.n_both_gates_ok,
            "has_two_gates": self.has_two_gates,
            "included": self.included,
            "skip_reason": self.skip_reason,
        }


def _resolve_first_existing(base_dir: Path, relpaths: Sequence[str]) -> Optional[Path]:
    for rel in relpaths:
        cand = base_dir / rel
        if cand.exists():
            return cand
    return None


def _read_jsonl_dedup(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            cid = str(obj.get("condition") or "")
            sid = str(obj.get("source_id") or "")
            d_idx = int(obj.get("dialogue_idx", 0))
            by_key[(cid, sid, d_idx)] = obj
    return by_key


def _load_transcripts_dir(transcripts_dir: Path) -> dict[tuple[str, str, int], list[dict[str, str]]]:
    tx_by_key: dict[tuple[str, str, int], list[dict[str, str]]] = {}
    if not transcripts_dir.is_dir():
        return tx_by_key
    for p in sorted(transcripts_dir.glob("*.jsonl")):
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                cid = str(obj.get("condition") or p.stem)
                sid = str(obj.get("source_id") or "")
                d_idx = int(obj.get("dialogue_idx", 0))
                msgs = obj.get("messages")
                if isinstance(msgs, list) and msgs:
                    tx_by_key[(cid, sid, d_idx)] = [
                        {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
                        for m in msgs
                        if isinstance(m, Mapping)
                    ]
    return tx_by_key


def _has_nonempty_generated_student_or_user(msgs: Sequence[Mapping[str, str]]) -> bool:
    return any(m.get("role") == "user" and str(m.get("content") or "").strip() for m in msgs)


def discover_and_load_dev_dialogues(
    runs_root: Path,
    *,
    dev_source_ids: set[str],
    run_specs: Sequence[Mapping[str, Any]] = ALLOWED_DEV_RUN_SPECS,
) -> tuple[list[ConditionInventoryEntry], list[LoadedDialogueRecord]]:
    """Inventory all allowed dev-set runs and load complete dialogue conditions (read-only)."""
    inventory: list[ConditionInventoryEntry] = []
    loaded: list[LoadedDialogueRecord] = []

    for spec in run_specs:
        source_task = str(spec["source_task"])
        run_dir_name = str(spec["run_dir_name"])
        run_dir = runs_root / run_dir_name
        allowed_conds = set(spec["allowed_conditions"]) if spec.get("allowed_conditions") else None
        placeholder = spec.get("skipped_placeholder_condition")

        if not run_dir.is_dir():
            inventory.append(
                ConditionInventoryEntry(
                    source_task=source_task,
                    run_dir_name=run_dir_name,
                    condition=str(placeholder or run_dir_name),
                    n_dialogues=0,
                    n_problems=0,
                    n_with_transcripts=0,
                    has_transcripts=False,
                    n_self_wnorm_valid=0,
                    has_self_wnorm_gw=False,
                    n_author_valid=0,
                    has_author_gw=False,
                    n_with_two_gates=0,
                    n_both_gates_ok=0,
                    has_two_gates=False,
                    included=False,
                    skip_reason="run_dir_missing",
                )
            )
            continue

        rec_path = _resolve_first_existing(run_dir, spec["records_relpaths"])
        tx_dir = _resolve_first_existing(run_dir, spec["transcripts_relpaths"])

        if rec_path is None or not rec_path.is_file():
            inventory.append(
                ConditionInventoryEntry(
                    source_task=source_task,
                    run_dir_name=run_dir_name,
                    condition=str(placeholder or run_dir_name),
                    n_dialogues=0,
                    n_problems=0,
                    n_with_transcripts=0,
                    has_transcripts=False,
                    n_self_wnorm_valid=0,
                    has_self_wnorm_gw=False,
                    n_author_valid=0,
                    has_author_gw=False,
                    n_with_two_gates=0,
                    n_both_gates_ok=0,
                    has_two_gates=False,
                    included=False,
                    skip_reason="records_file_missing",
                )
            )
            continue

        recs_by_key = _read_jsonl_dedup(rec_path)
        tx_by_key = _load_transcripts_dir(tx_dir) if tx_dir is not None else {}

        # Group records by condition
        cond_groups: dict[str, list[tuple[tuple[str, str, int], dict[str, Any]]]] = {}
        for key, rec in recs_by_key.items():
            cid, sid, _ = key
            if sid not in dev_source_ids:
                raise ValueError(
                    f"Non-dev source_id detected in {run_dir_name}: condition={cid} source_id={sid!r}"
                )
            cond_groups.setdefault(cid, []).append((key, rec))

        if not cond_groups:
            inventory.append(
                ConditionInventoryEntry(
                    source_task=source_task,
                    run_dir_name=run_dir_name,
                    condition=str(placeholder or run_dir_name),
                    n_dialogues=0,
                    n_problems=0,
                    n_with_transcripts=0,
                    has_transcripts=False,
                    n_self_wnorm_valid=0,
                    has_self_wnorm_gw=False,
                    n_author_valid=0,
                    has_author_gw=False,
                    n_with_two_gates=0,
                    n_both_gates_ok=0,
                    has_two_gates=False,
                    included=False,
                    skip_reason="empty_records",
                )
            )
            continue

        for cid in sorted(cond_groups.keys()):
            items = sorted(cond_groups[cid], key=lambda kv: (kv[0][1], kv[0][2]))
            n_dlgs = len(items)
            n_probs = len({k[1] for k, _ in items})

            if allowed_conds is not None and cid not in allowed_conds:
                inventory.append(
                    ConditionInventoryEntry(
                        source_task=source_task,
                        run_dir_name=run_dir_name,
                        condition=cid,
                        n_dialogues=n_dlgs,
                        n_problems=n_probs,
                        n_with_transcripts=0,
                        has_transcripts=False,
                        n_self_wnorm_valid=0,
                        has_self_wnorm_gw=False,
                        n_author_valid=0,
                        has_author_gw=False,
                        n_with_two_gates=0,
                        n_both_gates_ok=0,
                        has_two_gates=False,
                        included=False,
                        skip_reason="excluded_non_dialogue_condition",
                    )
                )
                continue

            n_with_tx = 0
            n_wnorm = 0
            n_author = 0
            n_two_gates = 0
            n_both_ok = 0

            cond_loaded: list[LoadedDialogueRecord] = []
            for key, rec in items:
                _, sid, d_idx = key
                msgs = tx_by_key.get(key)
                has_tx = msgs is not None and _has_nonempty_generated_student_or_user(msgs)
                if has_tx:
                    n_with_tx += 1

                w_valid = bool(rec.get("wnorm_valid")) and (rec.get("wnorm_g_over_w") is not None)
                w_val = float(rec["wnorm_g_over_w"]) if w_valid else None
                if w_valid:
                    n_wnorm += 1

                a_valid = bool(rec.get("author_transfer_valid")) and (
                    rec.get("author_transfer_g") is not None
                )
                a_val = float(rec["author_transfer_g"]) if a_valid else None
                if a_valid:
                    n_author += 1

                nl = str(rec.get("no_leak") or "")
                tc = str(rec.get("teaching") or "")
                has_g = nl in ("OK", "REJECT") and tc in ("OK", "REJECT")
                if has_g:
                    n_two_gates += 1
                    if nl == "OK" and tc == "OK":
                        n_both_ok += 1

                if has_tx:
                    cond_loaded.append(
                        LoadedDialogueRecord(
                            source_task=source_task,
                            run_dir_name=run_dir_name,
                            condition=cid,
                            source_id=sid,
                            dialogue_idx=d_idx,
                            no_leak=nl,
                            teaching=tc,
                            wnorm_valid=w_valid,
                            wnorm_g_over_w=w_val,
                            author_transfer_valid=a_valid,
                            author_transfer_g=a_val,
                            messages=msgs or [],
                        )
                    )

            has_transcripts = n_with_tx > 0 and n_with_tx == n_dlgs
            has_self_wnorm = n_wnorm > 0
            has_author = n_author > 0
            has_gates = n_two_gates > 0

            missing_reasons: list[str] = []
            if not has_transcripts:
                if n_with_tx == 0:
                    missing_reasons.append("missing_transcripts")
                else:
                    missing_reasons.append(f"partial_transcripts({n_with_tx}/{n_dlgs})")
            if not has_self_wnorm:
                missing_reasons.append("missing_self_wnorm_gw")
            if not has_author:
                missing_reasons.append("missing_author_gw")
            if not has_gates:
                missing_reasons.append("missing_two_gates")

            included = len(missing_reasons) == 0
            skip_reason = ",".join(missing_reasons) if missing_reasons else None

            inventory.append(
                ConditionInventoryEntry(
                    source_task=source_task,
                    run_dir_name=run_dir_name,
                    condition=cid,
                    n_dialogues=n_dlgs,
                    n_problems=n_probs,
                    n_with_transcripts=n_with_tx,
                    has_transcripts=has_transcripts,
                    n_self_wnorm_valid=n_wnorm,
                    has_self_wnorm_gw=has_self_wnorm,
                    n_author_valid=n_author,
                    has_author_gw=has_author,
                    n_with_two_gates=n_two_gates,
                    n_both_gates_ok=n_both_ok,
                    has_two_gates=has_gates,
                    included=included,
                    skip_reason=skip_reason,
                )
            )
            if included:
                loaded.extend(cond_loaded)

        # Explicitly log placeholder for excluded PA-7 in t042_sw2_pa7_dev100 if not in records
        if run_dir_name == "t042_sw2_pa7_dev100" and placeholder:
            inventory.append(
                ConditionInventoryEntry(
                    source_task=source_task,
                    run_dir_name=run_dir_name,
                    condition=str(placeholder),
                    n_dialogues=0,
                    n_problems=0,
                    n_with_transcripts=0,
                    has_transcripts=False,
                    n_self_wnorm_valid=0,
                    has_self_wnorm_gw=False,
                    n_author_valid=0,
                    has_author_gw=False,
                    n_with_two_gates=0,
                    n_both_gates_ok=0,
                    has_two_gates=False,
                    included=False,
                    skip_reason="pa_posttest_only_no_dialogues",
                )
            )

    return inventory, loaded
