"""Input validation and isolated deterministic stratified topic sampling."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .constants import (
    ARMS,
    DIALOGUE_INDICES,
    EVAL_ARMS,
    EXPECTED_F_TOPICS,
    EXPECTED_GATE_COUNTS,
    EXPECTED_ROWS,
    EXPECTED_TOPICS,
    EXPECTED_U_TOPICS,
    PICK_PER_STRATUM,
    SAMPLING_PREFIX,
)


class ValidationError(ValueError):
    """Raised when input integrity or gate invariants fail."""


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file by streaming."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _strict_bit(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
        raise ValidationError(f"invalid bit for {name}")
    return val


def extract_sampling_rows_and_verify_gates(
    records: Iterable[Mapping[str, Any]],
    *,
    expected_gate_counts: Mapping[str, Mapping[str, int]] | None = EXPECTED_GATE_COUNTS,
) -> tuple[list[tuple[str, str, int, int]], dict[str, dict[str, int]]]:
    """Extract ONLY (sid, arm, dialogue_idx, leak_rej) for the sampler and check gates.

    The sampler never sees scores, lengths, budgets, text, or arm differences.
    """
    sampling_rows: list[tuple[str, str, int, int]] = []
    gate_counts: dict[str, dict[str, int]] = {
        arm: {"both_pass": 0, "teach_only": 0, "leak_only": 0, "both_rej": 0}
        for arm in EVAL_ARMS
    }

    for row_num, rec in enumerate(records, start=1):
        if not isinstance(rec, Mapping):
            raise ValidationError(f"row {row_num} is not a JSON object")
        arm = rec.get("arm")
        if arm not in ARMS:
            raise ValidationError(f"row {row_num} has unknown arm")
        raw_sid = rec.get("source_id")
        if raw_sid is None or str(raw_sid).strip() == "":
            raise ValidationError(f"row {row_num} missing source_id")
        sid = str(raw_sid)
        didx = rec.get("dialogue_idx")
        if isinstance(didx, bool) or not isinstance(didx, int) or didx not in DIALOGUE_INDICES:
            raise ValidationError(f"row {row_num} has invalid dialogue_idx")

        gates = rec.get("gates")
        if not isinstance(gates, Mapping):
            raise ValidationError(f"row {row_num} missing gates mapping")

        leak_rej = _strict_bit(gates.get("leak_rej"), "gates.leak_rej")
        teach_rej = _strict_bit(gates.get("teach_rej"), "gates.teach_rej")

        if arm in EVAL_ARMS:
            no_leak = str(gates.get("no_leak", "")).upper()
            teaching = str(gates.get("teaching", "")).upper()
            if no_leak not in ("ACCEPT", "REJECT") or teaching not in ("ACCEPT", "REJECT"):
                raise ValidationError(f"row {row_num} has invalid gate verdict string")
            if int(no_leak == "REJECT") != leak_rej:
                raise ValidationError(f"row {row_num} gates.no_leak disagrees with leak_rej")
            if int(teaching == "REJECT") != teach_rej:
                raise ValidationError(f"row {row_num} gates.teaching disagrees with teach_rej")

            if leak_rej == 0 and teach_rej == 0:
                gate_counts[arm]["both_pass"] += 1
            elif leak_rej == 0 and teach_rej == 1:
                gate_counts[arm]["teach_only"] += 1
            elif leak_rej == 1 and teach_rej == 0:
                gate_counts[arm]["leak_only"] += 1
            else:
                gate_counts[arm]["both_rej"] += 1

        sampling_rows.append((sid, arm, didx, leak_rej))

    if expected_gate_counts is not None:
        for arm in EVAL_ARMS:
            if gate_counts[arm] != dict(expected_gate_counts[arm]):
                raise ValidationError(
                    f"gate 2x2 counts mismatch for {arm}: got {gate_counts[arm]}"
                )

    return sampling_rows, gate_counts


def topic_rank_key(sid: str) -> tuple[bytes, str]:
    """Deterministic ranking key specified by T-073 v1."""
    return (
        hashlib.sha256((SAMPLING_PREFIX + sid).encode("utf-8")).digest(),
        sid,
    )


def stratified_sample_topics(
    rows: Sequence[tuple[str, str, int, int]],
    *,
    expected_rows: int = EXPECTED_ROWS,
    expected_topics: int = EXPECTED_TOPICS,
    expected_u: int = EXPECTED_U_TOPICS,
    expected_f: int = EXPECTED_F_TOPICS,
    pick_per_stratum: int = PICK_PER_STRATUM,
) -> dict[str, Any]:
    """Deterministically stratify topics into U/F and pick top-k per stratum.

    Input rows MUST contain ONLY (sid, arm, dialogue_idx, leak_rej).
    """
    if len(rows) != expected_rows:
        raise ValidationError(
            f"row count mismatch: expected {expected_rows}, got {len(rows)}"
        )

    flags: dict[str, dict[tuple[str, int], int]] = {}
    for item in rows:
        if len(item) != 4:
            raise ValidationError("sampling row must have exactly 4 elements")
        sid, arm, idx, flag = item
        if arm not in ARMS or isinstance(idx, bool) or idx not in DIALOGUE_INDICES:
            raise ValidationError("invalid arm or dialogue_idx in sampling row")
        if isinstance(flag, bool) or flag not in (0, 1):
            raise ValidationError("invalid leak_rej bit in sampling row")
        key = (arm, idx)
        bucket = flags.setdefault(str(sid), {})
        if key in bucket:
            raise ValidationError("duplicate (arm, source_id, dialogue_idx) key")
        bucket[key] = flag

    if len(flags) != expected_topics:
        raise ValidationError(
            f"topic count mismatch: expected {expected_topics}, got {len(flags)}"
        )

    expected_keys = {(a, i) for a in ARMS for i in DIALOGUE_INDICES}
    strata: dict[str, list[str]] = {"U": [], "F": []}
    for sid, bucket in flags.items():
        if bucket.keys() != expected_keys:
            raise ValidationError("topic missing or extra (arm, dialogue_idx) entries")
        tagged = any(v for (arm, _), v in bucket.items() if arm in EVAL_ARMS)
        strata["F" if tagged else "U"].append(sid)

    if len(strata["U"]) != expected_u or len(strata["F"]) != expected_f:
        raise ValidationError(
            f"stratum size mismatch: U={len(strata['U'])}, F={len(strata['F'])}"
        )

    picked_u = sorted(strata["U"], key=topic_rank_key)[:pick_per_stratum]
    picked_f = sorted(strata["F"], key=topic_rank_key)[:pick_per_stratum]
    if len(picked_u) != pick_per_stratum or len(picked_f) != pick_per_stratum:
        raise ValidationError("insufficient topics in stratum")
    if set(picked_u) & set(picked_f):
        raise ValidationError("stratum overlap detected")

    return {
        "rows": len(rows),
        "topics": len(flags),
        "U_total": len(strata["U"]),
        "F_total": len(strata["F"]),
        "picked_U": picked_u,
        "picked_F": picked_f,
    }
