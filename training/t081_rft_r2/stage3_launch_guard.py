"""T-081 Stage 3 Dev-500 single-launch guard & same-batch Wave 1 -> Wave 2 gate (Inbox #19 B.2, #20 v2).

Guarantees:
  1. Fixed default ``RUN_DIR`` (``<work_root>/run_v1``) and ``OUT_DIR`` (``<run_dir>/stage3_full``).
  2. Before launching ANY vLLM server or Wave 1, scans all formal Stage 3 artifact paths
     AND atomically creates a single-launch marker (``O_CREAT | O_EXCL``). Any existing
     formal artifact or existing marker immediately stops with rc=2 (never deletes/overwrites
     or auto-resumes on re-paste).
  3. Wave 1 (``A7,R2-sel``) and Wave 2 (``R2-rand``) share the same ``batch_id``.
  4. Reads JSONL strictly split by ``\\n`` (never ``str.splitlines()``).
  5. After Wave 1 exits and all Wave 1 records are verified complete/unique/exact-key,
     BEFORE authorizing Wave 2, checks for U+2028, U+2029, and U+0085. If any exist:
       - preserves the untouched original under a separate backup filename;
       - writes an equivalent JSON-escaped version to a temporary file;
       - re-reads the temporary file using kit v10's exact ``splitlines()`` method and
         verifies record-by-record equality with the original;
       - atomically replaces the transcripts file and records both original and rewritten
         SHA-256 hashes in the batch marker;
       - stops (rc=2, refusing Wave 2) if ANY verification step fails.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Optional, Sequence
import uuid

from training.t077_state_sft.eval_a7_b3_dev100 import build_cache_key
from training.t081_rft_r2.config import (
    ARMS_T081,
    LOCKED_TEACHER_PROMPT_SHA256,
    sha256_text,
)
from training.t081_rft_r2.eval_r2_dev500 import build_three_arm_interleaved_schedule

T081_WORK_ROOT = Path("/dev/shm/zhujie_a_group/t081_work")
WAVE1_ARMS: tuple[str, ...] = ("A7", "R2-sel")
WAVE2_ARMS: tuple[str, ...] = ("R2-rand",)
LAUNCH_MARKER_FILENAME = "stage3_full_launch.lock.json"

SPECIAL_LINE_SEPARATORS: tuple[tuple[str, str, str], ...] = (
    ("\u2028", "\\u2028", "U+2028"),
    ("\u2029", "\\u2029", "U+2029"),
    ("\u0085", "\\u0085", "U+0085"),
)


def split_jsonl_lf_only(raw_bytes: bytes) -> list[str]:
    """Split UTF-8 JSONL strictly on ASCII LF (0x0A) so U+2028/U+2029/U+0085 never break rows."""
    text = raw_bytes.decode("utf-8")
    out: list[str] = []
    for ln in text.split("\n"):
        if ln.endswith("\r"):
            ln = ln[:-1]
        if ln.strip():
            out.append(ln)
    return out


def resolve_fixed_full_paths(work_root: Path = T081_WORK_ROOT) -> dict[str, Path]:
    """Resolve the fixed default RUN_DIR, OUT_DIR, marker, and formal artifact paths."""
    work = Path(work_root)
    run_dir = work / "run_v1"
    out_dir = run_dir / "stage3_full"
    marker = run_dir / LAUNCH_MARKER_FILENAME
    transcripts = out_dir / "transcripts" / "stage3_full_3arm.jsonl"
    summary = out_dir / "stage3_full_summary.json"
    weight_preflight = out_dir / "stage3_weight_preflight.json"
    problems = out_dir / "stage3_dev500_problems.jsonl"
    dev500_ids = out_dir / "dev500_ids.json"
    return {
        "work_root": work,
        "run_dir": run_dir,
        "out_dir": out_dir,
        "marker": marker,
        "transcripts": transcripts,
        "summary": summary,
        "weight_preflight": weight_preflight,
        "problems": problems,
        "dev500_ids": dev500_ids,
    }


def _atomic_write_json_0600(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def acquire_full_launch_guard(
    *,
    work_root: Path = T081_WORK_ROOT,
    run_version: str = "t081_stage3_v1",
    batch_id: Optional[str] = None,
) -> dict[str, Any]:
    """Check existing formal artifacts & marker, then atomically create the single-launch marker."""
    paths = resolve_fixed_full_paths(work_root)
    run_dir = paths["run_dir"]
    marker = paths["marker"]

    if os.path.lexists(marker):
        return {
            "ok": False,
            "reason": "EXISTING_LAUNCH_MARKER",
            "existing_paths": [str(marker)],
            "marker_path": str(marker),
            "run_dir": str(run_dir),
            "out_dir": str(paths["out_dir"]),
        }

    formal_candidates = [
        paths["out_dir"],
        paths["transcripts"],
        paths["summary"],
        paths["weight_preflight"],
        paths["problems"],
        paths["dev500_ids"],
    ]
    existing_formal = [str(p) for p in formal_candidates if os.path.lexists(p)]
    if existing_formal:
        return {
            "ok": False,
            "reason": "EXISTING_FORMAL_ARTIFACT",
            "existing_paths": existing_formal,
            "marker_path": str(marker),
            "run_dir": str(run_dir),
            "out_dir": str(paths["out_dir"]),
        }

    run_dir.mkdir(parents=True, exist_ok=True)
    bid = str(batch_id or uuid.uuid4().hex)
    payload = {
        "batch_id": bid,
        "mode": "full",
        "status": "LAUNCHED_PRE_WAVE1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "run_version": str(run_version),
        "run_dir": str(run_dir),
        "out_dir": str(paths["out_dir"]),
        "wave1_arms": list(WAVE1_ARMS),
        "wave2_arms": list(WAVE2_ARMS),
        "wave1_verified": False,
        "wave2_verified": False,
    }
    try:
        fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return {
            "ok": False,
            "reason": "EXISTING_LAUNCH_MARKER",
            "existing_paths": [str(marker)],
            "marker_path": str(marker),
            "run_dir": str(run_dir),
            "out_dir": str(paths["out_dir"]),
        }
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())

    return {
        "ok": True,
        "reason": "ACQUIRED",
        "batch_id": bid,
        "marker_path": str(marker),
        "run_dir": str(run_dir),
        "out_dir": str(paths["out_dir"]),
    }


def bind_batch_spec(
    *,
    work_root: Path = T081_WORK_ROOT,
    batch_id: str,
    arm_weight_shas: Mapping[str, str],
    problems_jsonl: Path,
    template_sha256: str,
    prompt_sha256: str = LOCKED_TEACHER_PROMPT_SHA256,
    dialogues_per_problem: int = 4,
    expected_arm_weight_shas: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Bind 3-arm weight hashes, template/prompt hashes, and problem IDs to the active batch marker."""
    paths = resolve_fixed_full_paths(work_root)
    marker = paths["marker"]
    if not marker.is_file():
        return {"ok": False, "reason": "MISSING_LAUNCH_MARKER", "marker_path": str(marker)}
    state = json.loads(marker.read_text(encoding="utf-8"))
    if str(state.get("batch_id")) != str(batch_id):
        return {
            "ok": False,
            "reason": "BATCH_ID_MISMATCH",
            "expected_batch_id": state.get("batch_id"),
            "got_batch_id": batch_id,
        }
    if str(state.get("status")) != "LAUNCHED_PRE_WAVE1":
        return {"ok": False, "reason": "INVALID_BATCH_STATE", "status": state.get("status")}

    clean_shas: dict[str, str] = {}
    for arm in ARMS_T081:
        got = str(arm_weight_shas.get(arm, "") or "").strip().lower()
        if len(got) != 64 or any(c not in "0123456789abcdef" for c in got):
            return {"ok": False, "reason": "INVALID_WEIGHT_SHA256", "arm": arm, "value": got}
        if expected_arm_weight_shas is not None and arm in expected_arm_weight_shas:
            exp = str(expected_arm_weight_shas[arm]).strip().lower()
            if got != exp:
                return {
                    "ok": False,
                    "reason": "WEIGHT_SHA256_MISMATCH",
                    "arm": arm,
                    "expected": exp,
                    "actual": got,
                }
        clean_shas[arm] = got

    raw_probs = problems_jsonl.read_bytes()
    probs = [json.loads(ln) for ln in split_jsonl_lf_only(raw_probs)]
    problem_ids = sorted(str(p["source_id"]) for p in probs)
    if not problem_ids:
        return {"ok": False, "reason": "EMPTY_PROBLEMS_LIST"}

    d_per_p = int(dialogues_per_problem)
    state.update(
        {
            "status": "WAVE1_STARTING",
            "arm_weight_shas": clean_shas,
            "template_sha256": str(template_sha256),
            "prompt_sha256": str(prompt_sha256),
            "problems_jsonl": str(problems_jsonl),
            "problems_sha256": hashlib.sha256(raw_probs).hexdigest(),
            "problem_ids": problem_ids,
            "n_problems": len(problem_ids),
            "dialogues_per_problem": d_per_p,
            "expected_wave1_slots": len(problem_ids) * d_per_p * len(WAVE1_ARMS),
            "expected_wave2_slots": len(problem_ids) * d_per_p * len(WAVE2_ARMS),
            "expected_total_slots": len(problem_ids) * d_per_p * len(ARMS_T081),
            "bound_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    _atomic_write_json_0600(marker, state)
    return {
        "ok": True,
        "reason": "BATCH_BOUND",
        "batch_id": batch_id,
        "n_problems": len(problem_ids),
        "expected_wave1_slots": state["expected_wave1_slots"],
        "expected_total_slots": state["expected_total_slots"],
    }


def _build_batch_expected_keys(
    state: Mapping[str, Any],
    *,
    allowed_arms: Sequence[str],
) -> dict[tuple[str, str, int], str]:
    sched = build_three_arm_interleaved_schedule(
        state["problem_ids"],
        dialogues_per_problem=int(state["dialogues_per_problem"]),
    )
    allowed_set = set(allowed_arms)
    w_shas = state["arm_weight_shas"]
    return {
        (s["arm_id"], s["source_id"], int(s["dialogue_idx"])): build_cache_key(
            run_version=str(state["run_version"]),
            arm_id=s["arm_id"],
            weight_sha256=str(w_shas[s["arm_id"]]),
            template_sha256=str(state["template_sha256"]),
            prompt_sha256=str(state["prompt_sha256"]),
            history_policy="keep",
            source_id=s["source_id"],
            dialogue_idx=int(s["dialogue_idx"]),
        )
        for s in sched
        if s["arm_id"] in allowed_set
    }


def _verify_transcripts_against_expected(
    transcripts_path: Path,
    expected_ck: Mapping[tuple[str, str, int], str],
) -> dict[str, Any]:
    if not transcripts_path.is_file():
        return {"ok": False, "reason": "MISSING_TRANSCRIPTS_FILE", "path": str(transcripts_path)}

    raw = transcripts_path.read_bytes()
    lines = split_jsonl_lf_only(raw)
    seen: set[tuple[str, str, int]] = set()
    duplicates: list[list[Any]] = []
    unexpected: list[list[Any]] = []
    wrong_keys: list[dict[str, Any]] = []

    for idx, ln in enumerate(lines):
        try:
            r = json.loads(ln)
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "reason": "MALFORMED_JSONL",
                "line_index": idx,
                "error": str(exc),
            }
        key = (str(r.get("arm_id")), str(r.get("source_id")), int(r.get("dialogue_idx", -1)))
        if key not in expected_ck:
            unexpected.append([key[0], key[1], key[2], idx])
            continue
        if key in seen:
            duplicates.append([key[0], key[1], key[2], idx])
            continue
        seen.add(key)
        got_ck = str(r.get("cache_key") or "")
        exp_ck = expected_ck[key]
        if got_ck != exp_ck:
            wrong_keys.append({"slot": list(key), "actual_cache_key": got_ck, "expected_cache_key": exp_ck})

    missing = [list(k) for k in sorted(expected_ck.keys()) if k not in seen]
    if duplicates:
        return {
            "ok": False,
            "reason": "DUPLICATE_KEY",
            "n_duplicates": len(duplicates),
            "duplicates_sample": duplicates[:20],
        }
    if wrong_keys:
        return {
            "ok": False,
            "reason": "WRONG_CACHE_KEY",
            "n_wrong_keys": len(wrong_keys),
            "wrong_keys_sample": wrong_keys[:20],
        }
    if unexpected:
        return {
            "ok": False,
            "reason": "UNEXPECTED_OR_CROSS_WAVE_KEY",
            "n_unexpected": len(unexpected),
            "unexpected_sample": unexpected[:20],
        }
    if missing:
        return {
            "ok": False,
            "reason": "INCOMPLETE_SLOTS",
            "n_missing": len(missing),
            "expected_count": len(expected_ck),
            "actual_count": len(seen),
            "missing_sample": missing[:20],
        }
    return {
        "ok": True,
        "reason": "VERIFIED",
        "records_count": len(seen),
        "transcripts_sha256": hashlib.sha256(raw).hexdigest(),
    }


def sanitize_wave1_transcripts_if_needed(
    transcripts_path: Path,
    *,
    batch_id: str,
    transform_fn: Optional[Callable[[str], str]] = None,
) -> dict[str, Any]:
    """Escape literal U+2028/U+2029/U+0085 to equivalent JSON escapes before kit v10 Wave 2 reads.

    Steps (Inbox #20 / Audit Section 2 Item 2):
      1. Detect U+2028, U+2029, U+0085 in UTF-8 decoded Wave 1 transcripts.
      2. If none present, leave file untouched.
      3. If present:
         - Preserve untouched original under ``<name>.wave1_orig.<batch_id>.bak`` (O_CREAT|O_EXCL, 0600)
           and verify backup SHA-256 matches original.
         - Write escaped text to temp file in the same directory (0600, fsync).
         - Re-read temp file with kit v10's exact ``splitlines()`` method and assert
           record-by-record parsed equality with original LF-split records and zero residual special chars.
         - Only if every check passes, atomically replace ``transcripts_path`` via ``os.replace``
           and verify final on-disk SHA-256.
         - If any step fails, clean up temp file, leave original untouched, and return ``ok=False``.
    """
    orig_bytes = transcripts_path.read_bytes()
    orig_sha256 = hashlib.sha256(orig_bytes).hexdigest()
    orig_text = orig_bytes.decode("utf-8")

    counts = {label: orig_text.count(ch) for ch, _, label in SPECIAL_LINE_SEPARATORS}
    if sum(counts.values()) == 0:
        return {
            "ok": True,
            "sanitized": False,
            "special_char_counts": counts,
            "original_sha256": orig_sha256,
            "sanitized_sha256": orig_sha256,
            "backup_path": None,
        }

    orig_lines = split_jsonl_lf_only(orig_bytes)
    orig_records = [json.loads(ln) for ln in orig_lines]

    backup_path = transcripts_path.with_name(f"{transcripts_path.name}.wave1_orig.{batch_id}.bak")
    if os.path.lexists(backup_path):
        return {
            "ok": False,
            "reason": "SANITIZE_BACKUP_ALREADY_EXISTS",
            "backup_path": str(backup_path),
            "original_sha256": orig_sha256,
        }
    try:
        bfd = os.open(backup_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(bfd, "wb") as bf:
            bf.write(orig_bytes)
            bf.flush()
            os.fsync(bf.fileno())
    except OSError as exc:
        return {
            "ok": False,
            "reason": "SANITIZE_BACKUP_WRITE_FAILED",
            "error": str(exc),
            "original_sha256": orig_sha256,
        }
    if hashlib.sha256(backup_path.read_bytes()).hexdigest() != orig_sha256:
        return {
            "ok": False,
            "reason": "SANITIZE_BACKUP_HASH_MISMATCH",
            "backup_path": str(backup_path),
            "original_sha256": orig_sha256,
        }

    if transform_fn is not None:
        sanitized_text = transform_fn(orig_text)
    else:
        sanitized_text = orig_text
        for ch, esc, _ in SPECIAL_LINE_SEPARATORS:
            sanitized_text = sanitized_text.replace(ch, esc)
    sanitized_bytes = sanitized_text.encode("utf-8")
    expected_sanitized_sha256 = hashlib.sha256(sanitized_bytes).hexdigest()

    tmp_path = transcripts_path.with_name(f".{transcripts_path.name}.sanitize_tmp.{os.getpid()}")
    try:
        tfd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(tfd, "wb") as tf:
            tf.write(sanitized_bytes)
            tf.flush()
            os.fsync(tf.fileno())

        # Re-read temp file using kit v10's exact eval_r2_dev500.py:563 read method (splitlines)
        v10_text = tmp_path.read_text(encoding="utf-8")
        residual = {label: v10_text.count(ch) for ch, _, label in SPECIAL_LINE_SEPARATORS}
        if sum(residual.values()) != 0:
            return {
                "ok": False,
                "reason": "SANITIZE_VERIFICATION_FAILED",
                "detail": f"residual_special_chars:{residual}",
                "backup_path": str(backup_path),
                "original_sha256": orig_sha256,
            }
        v10_lines = [ln for ln in v10_text.splitlines() if ln.strip()]
        v10_records = [json.loads(ln) for ln in v10_lines]
        if len(v10_records) != len(orig_records):
            return {
                "ok": False,
                "reason": "SANITIZE_VERIFICATION_FAILED",
                "detail": f"record_count_mismatch:{len(v10_records)}!={len(orig_records)}",
                "backup_path": str(backup_path),
                "original_sha256": orig_sha256,
            }
        for i, (r_orig, r_new) in enumerate(zip(orig_records, v10_records)):
            if r_orig != r_new:
                return {
                    "ok": False,
                    "reason": "SANITIZE_VERIFICATION_FAILED",
                    "detail": f"parsed_record_mismatch_at_index:{i}",
                    "backup_path": str(backup_path),
                    "original_sha256": orig_sha256,
                }

        os.replace(tmp_path, transcripts_path)
    except Exception as exc:
        return {
            "ok": False,
            "reason": "SANITIZE_VERIFICATION_FAILED",
            "detail": str(exc),
            "backup_path": str(backup_path),
            "original_sha256": orig_sha256,
        }
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    actual_after_sha256 = hashlib.sha256(transcripts_path.read_bytes()).hexdigest()
    if actual_after_sha256 != expected_sanitized_sha256:
        return {
            "ok": False,
            "reason": "SANITIZE_FINAL_HASH_MISMATCH",
            "expected_sha256": expected_sanitized_sha256,
            "actual_sha256": actual_after_sha256,
            "backup_path": str(backup_path),
            "original_sha256": orig_sha256,
        }

    return {
        "ok": True,
        "sanitized": True,
        "special_char_counts": counts,
        "original_sha256": orig_sha256,
        "sanitized_sha256": actual_after_sha256,
        "backup_path": str(backup_path),
    }


def verify_wave1_before_wave2(
    *,
    work_root: Path = T081_WORK_ROOT,
    batch_id: str,
    sanitize_transform_fn: Optional[Callable[[str], str]] = None,
) -> dict[str, Any]:
    """Ensure Wave 2 ONLY continues THIS batch's verified Wave 1, escaping U+2028/U+2029/U+0085 if present."""
    paths = resolve_fixed_full_paths(work_root)
    marker = paths["marker"]
    if not marker.is_file():
        return {"ok": False, "reason": "MISSING_LAUNCH_MARKER", "marker_path": str(marker)}
    state = json.loads(marker.read_text(encoding="utf-8"))
    if str(state.get("batch_id")) != str(batch_id):
        return {
            "ok": False,
            "reason": "BATCH_ID_MISMATCH",
            "expected_batch_id": state.get("batch_id"),
            "got_batch_id": batch_id,
        }
    if str(state.get("status")) != "WAVE1_STARTING":
        return {"ok": False, "reason": "INVALID_BATCH_STATE", "status": state.get("status")}

    expected_w1 = _build_batch_expected_keys(state, allowed_arms=WAVE1_ARMS)
    chk = _verify_transcripts_against_expected(paths["transcripts"], expected_w1)
    if not chk["ok"]:
        return {"ok": False, "batch_id": batch_id, **chk}

    san = sanitize_wave1_transcripts_if_needed(
        paths["transcripts"],
        batch_id=str(batch_id),
        transform_fn=sanitize_transform_fn,
    )
    if not san["ok"]:
        return {"ok": False, "batch_id": batch_id, **san}

    state.update(
        {
            "status": "WAVE2_AUTHORIZED",
            "wave1_verified": True,
            "wave1_records_count": chk["records_count"],
            "wave1_sanitized": bool(san["sanitized"]),
            "wave1_special_line_sep_counts": san["special_char_counts"],
            "wave1_original_backup_path": san["backup_path"],
            "wave1_original_transcripts_sha256": san["original_sha256"],
            "wave1_sanitized_transcripts_sha256": san["sanitized_sha256"],
            "wave1_transcripts_sha256": san["sanitized_sha256"],
            "wave1_verified_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    _atomic_write_json_0600(marker, state)
    return {
        "ok": True,
        "reason": "WAVE2_AUTHORIZED",
        "batch_id": batch_id,
        "wave1_records_count": chk["records_count"],
        "wave1_sanitized": bool(san["sanitized"]),
        "wave1_special_line_sep_counts": san["special_char_counts"],
        "wave1_original_backup_path": san["backup_path"],
        "wave1_original_transcripts_sha256": san["original_sha256"],
        "wave1_sanitized_transcripts_sha256": san["sanitized_sha256"],
        "wave1_transcripts_sha256": san["sanitized_sha256"],
    }


def finalize_batch_after_wave2(
    *,
    work_root: Path = T081_WORK_ROOT,
    batch_id: str,
) -> dict[str, Any]:
    """Verify complete 3-arm same-batch transcripts after Wave 2 and mark batch finalized."""
    paths = resolve_fixed_full_paths(work_root)
    marker = paths["marker"]
    if not marker.is_file():
        return {"ok": False, "reason": "MISSING_LAUNCH_MARKER", "marker_path": str(marker)}
    state = json.loads(marker.read_text(encoding="utf-8"))
    if str(state.get("batch_id")) != str(batch_id):
        return {
            "ok": False,
            "reason": "BATCH_ID_MISMATCH",
            "expected_batch_id": state.get("batch_id"),
            "got_batch_id": batch_id,
        }
    if str(state.get("status")) != "WAVE2_AUTHORIZED":
        return {"ok": False, "reason": "INVALID_BATCH_STATE", "status": state.get("status")}

    expected_all = _build_batch_expected_keys(state, allowed_arms=ARMS_T081)
    chk = _verify_transcripts_against_expected(paths["transcripts"], expected_all)
    if not chk["ok"]:
        return {"ok": False, "batch_id": batch_id, **chk}

    state.update(
        {
            "status": "COMPLETED_VERIFIED",
            "wave2_verified": True,
            "total_records_count": chk["records_count"],
            "final_transcripts_sha256": chk["transcripts_sha256"],
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    _atomic_write_json_0600(marker, state)
    return {
        "ok": True,
        "reason": "COMPLETED_VERIFIED",
        "batch_id": batch_id,
        "total_records_count": chk["records_count"],
        "final_transcripts_sha256": chk["transcripts_sha256"],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-081 Stage 3 Dev-500 single-launch & same-batch wave guard")
    ap.add_argument("--work-root", default=str(T081_WORK_ROOT))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_acq = sub.add_parser("acquire", help="Check clean formal state & atomically create single-launch marker")
    p_acq.add_argument("--run-version", default="t081_stage3_v1")
    p_acq.add_argument("--batch-id", default="")

    p_bind = sub.add_parser("bind-batch", help="Bind 3-arm weight hashes, template, and schedule to batch marker")
    p_bind.add_argument("--batch-id", required=True)
    p_bind.add_argument("--weight-preflight-json", required=True)
    p_bind.add_argument("--problems-jsonl", required=True)
    p_bind.add_argument("--tokenizer-dir", default="")
    p_bind.add_argument("--template-sha256", default="")
    p_bind.add_argument("--dialogues-per-problem", type=int, default=4)
    p_bind.add_argument("--expected-a7-weight-sha256", default="")
    p_bind.add_argument("--expected-r2-sel-weight-sha256", default="")
    p_bind.add_argument("--expected-r2-rand-weight-sha256", default="")

    p_w2 = sub.add_parser("verify-wave1-for-wave2", help="Verify Wave 1 transcripts belong strictly to this batch")
    p_w2.add_argument("--batch-id", required=True)

    p_fin = sub.add_parser("finalize-batch", help="Verify complete 3-arm transcripts after Wave 2")
    p_fin.add_argument("--batch-id", required=True)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    work_root = Path(args.work_root)

    if args.cmd == "acquire":
        res = acquire_full_launch_guard(
            work_root=work_root,
            run_version=str(args.run_version),
            batch_id=str(args.batch_id) or None,
        )
    elif args.cmd == "bind-batch":
        wp = json.loads(Path(args.weight_preflight_json).read_text(encoding="utf-8"))
        arm_shas = {
            "A7": str(wp.get("a7_weight_sha256") or ""),
            "R2-sel": str(wp.get("r2_sel_weight_sha256") or ""),
            "R2-rand": str(wp.get("r2_rand_weight_sha256") or ""),
        }
        exp_shas: dict[str, str] = {}
        if args.expected_a7_weight_sha256:
            exp_shas["A7"] = str(args.expected_a7_weight_sha256)
        if args.expected_r2_sel_weight_sha256:
            exp_shas["R2-sel"] = str(args.expected_r2_sel_weight_sha256)
        if args.expected_r2_rand_weight_sha256:
            exp_shas["R2-rand"] = str(args.expected_r2_rand_weight_sha256)
        if args.tokenizer_dir:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(
                args.tokenizer_dir, local_files_only=True, trust_remote_code=False
            )
            tmpl_sha = sha256_text(str(getattr(tok, "chat_template", "") or "custom_tok"))
        elif args.template_sha256:
            tmpl_sha = str(args.template_sha256)
        else:
            raise ValueError("Must provide --tokenizer-dir or --template-sha256")
        res = bind_batch_spec(
            work_root=work_root,
            batch_id=str(args.batch_id),
            arm_weight_shas=arm_shas,
            problems_jsonl=Path(args.problems_jsonl),
            template_sha256=tmpl_sha,
            dialogues_per_problem=int(args.dialogues_per_problem),
            expected_arm_weight_shas=exp_shas or None,
        )
    elif args.cmd == "verify-wave1-for-wave2":
        res = verify_wave1_before_wave2(work_root=work_root, batch_id=str(args.batch_id))
    elif args.cmd == "finalize-batch":
        res = finalize_batch_after_wave2(work_root=work_root, batch_id=str(args.batch_id))
    else:
        raise ValueError(f"Unknown cmd: {args.cmd}")

    print(json.dumps(res, indent=2, sort_keys=True))
    if res.get("ok"):
        print(f"status: T081_STAGE3_GUARD_{res['reason']}")
        print("rc: 0")
        return 0
    print(f"status: T081_STAGE3_GUARD_BLOCKED_{res['reason']}", file=sys.stderr)
    print("rc: 2", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
