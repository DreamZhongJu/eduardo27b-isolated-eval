"""T-073 Stage 0: Lock sampling, build blinded packets, verify isolation, and freeze manifest.

CPU-only, GPU=0, model_calls=0, Agnes=0.
Read-only on T-061 Stage 3 Dev-500 JSONL.
Never prints raw text, source_ids, blind_ids, or per-item fingerprints.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .constants import (
    DEFAULT_INPUT_PATH,
    DEFAULT_OUTPUT_DIR,
    DIALOGUE_INDICES,
    EVAL_ARMS,
    EXPECTED_F_TOPICS,
    EXPECTED_GATE_COUNTS,
    EXPECTED_INPUT_SHA256,
    EXPECTED_ROWS,
    EXPECTED_TOPICS,
    EXPECTED_U_TOPICS,
    LABEL_SCHEMA_VERSION,
    PICK_PER_STRATUM,
    PROMPT_VERSION,
    RUBRIC_VERSION,
    SPEC_VERSION,
    STATS_VERSION,
    TOTAL_SEGMENTS,
)
from .rubric import RUBRIC_SPEC, SYSTEM_PROMPT
from .sampler import (
    ValidationError,
    extract_sampling_rows_and_verify_gates,
    sha256_file,
    stratified_sample_topics,
)
from .visibility import (
    VisibilityError,
    reconstruct_visible_classroom,
    validate_blind_item,
)

LOCKED_FILES = (
    "selected_topics.json",
    "blind_items.jsonl",
    "mapping.jsonl",
    "frozen_spec.json",
)


def _write_secure_bytes(path: Path, data: bytes) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    except BaseException:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.chmod(path, 0o600)


def _code_hashes() -> dict[str, str]:
    pkg_dir = Path(__file__).resolve().parent
    out: dict[str, str] = {}
    for name in (
        "constants.py",
        "visibility.py",
        "sampler.py",
        "rubric.py",
        "stats_eval.py",
        "stage0_prepare.py",
    ):
        p = pkg_dir / name
        if p.is_file():
            out[name] = sha256_file(p)
    return out


def _verify_blind_and_mapping_files(
    blind_path: Path,
    mapping_path: Path,
    expected_selected_keys: set[tuple[str, str, int]],
    expected_strata_by_sid: Mapping[str, str],
) -> dict[str, Any]:
    """Read back blind_items.jsonl and mapping.jsonl and assert 1-to-1 bijection & isolation."""
    blind_ids: list[str] = []
    blind_id_set: set[str] = set()
    total_chars = 0
    max_chars = 0
    total_turns = 0
    max_turns = 0
    empty_teacher_turns = 0

    with blind_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                raise VisibilityError(f"blank line in blind_items.jsonl at {line_no}")
            item = json.loads(line)
            validate_blind_item(item)
            bid = item["blind_id"]
            if bid in blind_id_set:
                raise VisibilityError("duplicate blind_id in blind_items.jsonl")
            blind_id_set.add(bid)
            blind_ids.append(bid)

            item_chars = len(item["problem"]) + sum(len(t["text"]) for t in item["turns"])
            total_chars += item_chars
            if item_chars > max_chars:
                max_chars = item_chars
            n_t = len(item["turns"])
            total_turns += n_t
            if n_t > max_turns:
                max_turns = n_t
            empty_teacher_turns += sum(
                1 for t in item["turns"] if t["role"] == "teacher" and t["text"] == ""
            )

    if len(blind_ids) != TOTAL_SEGMENTS:
        raise ValidationError(
            f"blind_items count mismatch: expected {TOTAL_SEGMENTS}, got {len(blind_ids)}"
        )

    map_blind_ids: set[str] = set()
    map_keys: set[tuple[str, str, int]] = set()
    with mapping_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                raise ValidationError(f"blank line in mapping.jsonl at {line_no}")
            mrow = json.loads(line)
            if set(mrow.keys()) != {
                "blind_id",
                "stratum",
                "arm",
                "source_id",
                "dialogue_idx",
            }:
                raise ValidationError("mapping row key mismatch")
            bid = mrow["blind_id"]
            st = mrow["stratum"]
            arm = mrow["arm"]
            sid = str(mrow["source_id"])
            didx = mrow["dialogue_idx"]
            if bid in map_blind_ids:
                raise ValidationError("duplicate blind_id in mapping.jsonl")
            map_blind_ids.add(bid)
            skey = (arm, sid, didx)
            if skey in map_keys:
                raise ValidationError("duplicate source key in mapping.jsonl")
            map_keys.add(skey)
            if expected_strata_by_sid.get(sid) != st:
                raise ValidationError("mapping stratum disagrees with selected_topics")

    if map_blind_ids != blind_id_set:
        raise ValidationError(
            "blind_id set mismatch between blind_items.jsonl and mapping.jsonl"
        )
    if map_keys != expected_selected_keys:
        raise ValidationError("mapped source keys do not match selected 512 segments")

    est_tokens = int(round(total_chars / 3.5)) + TOTAL_SEGMENTS * 450

    return {
        "segments": len(blind_ids),
        "unique_ids": len(blind_id_set),
        "visible_chars_total": total_chars,
        "visible_chars_mean": round(total_chars / len(blind_ids), 1),
        "visible_chars_max": max_chars,
        "visible_turns_mean": round(total_turns / len(blind_ids), 2),
        "visible_turns_max": max_turns,
        "empty_visible_teacher_turns": empty_teacher_turns,
        "est_stage1_input_tokens_total": est_tokens,
    }


def _print_receipt(fields: Mapping[str, Any]) -> None:
    ordered = (
        "status",
        "rc",
        "calls",
        "failures",
        "gpu",
        "rows",
        "topics",
        "U",
        "F",
        "picked_U",
        "picked_F",
        "segments",
        "unique_ids",
        "visible_checks",
        "mapping_checks",
        "frozen",
        "input_sha256_ok",
        "gate_counts_ok",
        "reverify_mode",
        "visible_chars_total",
        "visible_chars_mean",
        "visible_chars_max",
        "visible_turns_mean",
        "visible_turns_max",
        "empty_visible_teacher_turns",
        "est_stage1_input_tokens_total",
        "output_dir_bytes",
    )
    for k in ordered:
        if k in fields:
            print(f"{k}: {fields[k]}")


def run_stage0(
    *,
    input_path: Path,
    output_dir: Path,
    expected_sha256: str = EXPECTED_INPUT_SHA256,
    expected_gate_counts: Mapping[str, Mapping[str, int]] | None = EXPECTED_GATE_COUNTS,
    min_free_gib: float = 0.5,
) -> dict[str, Any]:
    """Execute Stage 0 prepare or strict verify-only check if already frozen."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    stage = "init"
    receipt: dict[str, Any] = {
        "status": "T073_STAGE0_FAIL",
        "rc": 1,
        "calls": 0,
        "failures": 1,
        "gpu": 0,
        "rows": 0,
        "topics": 0,
        "U": 0,
        "F": 0,
        "picked_U": 0,
        "picked_F": 0,
        "segments": 0,
        "unique_ids": 0,
        "visible_checks": "FAIL",
        "mapping_checks": "FAIL",
        "frozen": "FAIL",
        "input_sha256_ok": "FAIL",
        "gate_counts_ok": "FAIL",
        "reverify_mode": 0,
    }

    try:
        stage = "input_hash"
        if not input_path.is_file():
            raise ValidationError("input jsonl file not found")
        actual_sha = sha256_file(input_path)
        if actual_sha != expected_sha256:
            raise ValidationError("input file sha256 mismatch")
        receipt["input_sha256_ok"] = "PASS"

        stage = "load_and_validate_input"
        raw_records: list[dict[str, Any]] = []
        with input_path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    raise ValidationError(f"blank line in input jsonl at {line_no}")
                raw_records.append(json.loads(line))

        sampling_rows, gate_counts = extract_sampling_rows_and_verify_gates(
            raw_records,
            expected_gate_counts=expected_gate_counts,
        )
        receipt["gate_counts_ok"] = "PASS"

        stage = "stratified_sampling"
        sample_res = stratified_sample_topics(
            sampling_rows,
            expected_rows=EXPECTED_ROWS,
            expected_topics=EXPECTED_TOPICS,
            expected_u=EXPECTED_U_TOPICS,
            expected_f=EXPECTED_F_TOPICS,
            pick_per_stratum=PICK_PER_STRATUM,
        )
        receipt["rows"] = sample_res["rows"]
        receipt["topics"] = sample_res["topics"]
        receipt["U"] = sample_res["U_total"]
        receipt["F"] = sample_res["F_total"]
        receipt["picked_U"] = len(sample_res["picked_U"])
        receipt["picked_F"] = len(sample_res["picked_F"])

        expected_strata_by_sid: dict[str, str] = {}
        for sid in sample_res["picked_U"]:
            expected_strata_by_sid[sid] = "U"
        for sid in sample_res["picked_F"]:
            expected_strata_by_sid[sid] = "F"
        expected_selected_keys: set[tuple[str, str, int]] = {
            (arm, sid, didx)
            for sid in expected_strata_by_sid
            for arm in EVAL_ARMS
            for didx in DIALOGUE_INDICES
        }

        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            stage = "reverify_locked_manifest"
            receipt["reverify_mode"] = 1
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("input_sha256") != expected_sha256:
                raise ValidationError("manifest input_sha256 mismatch")
            locked_hashes = manifest.get("locked_files")
            if not isinstance(locked_hashes, Mapping) or set(
                locked_hashes.keys()
            ) != set(LOCKED_FILES):
                raise ValidationError("manifest locked_files incomplete")
            for fname in LOCKED_FILES:
                fpath = output_dir / fname
                if not fpath.is_file():
                    raise ValidationError(f"missing locked file: {fname}")
                if sha256_file(fpath) != locked_hashes[fname]:
                    raise ValidationError(f"locked file hash mismatch: {fname}")

            sel_obj = json.loads(
                (output_dir / "selected_topics.json").read_text(encoding="utf-8")
            )
            if (
                sel_obj.get("picked_U") != sample_res["picked_U"]
                or sel_obj.get("picked_F") != sample_res["picked_F"]
            ):
                raise ValidationError(
                    "locked selected_topics disagrees with deterministic sampler"
                )

            vstats = _verify_blind_and_mapping_files(
                output_dir / "blind_items.jsonl",
                output_dir / "mapping.jsonl",
                expected_selected_keys,
                expected_strata_by_sid,
            )
            receipt.update(vstats)
            receipt["visible_checks"] = "PASS"
            receipt["mapping_checks"] = "PASS"
            receipt["frozen"] = "PASS"
            receipt["output_dir_bytes"] = sum(
                p.stat().st_size for p in output_dir.iterdir() if p.is_file()
            )
            receipt["status"] = "T073_STAGE0_DONE"
            receipt["rc"] = 0
            receipt["failures"] = 0
            return receipt

        stage = "check_output_dir_and_quota"
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValidationError(
                "output_dir already exists without manifest.json; refusing to overwrite"
            )
        parent = output_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        free_gib = shutil.disk_usage(parent).free / (1024**3)
        if free_gib < min_free_gib:
            raise ValidationError(
                f"insufficient disk space on target filesystem: {free_gib:.2f} GiB free"
            )
        output_dir.mkdir(mode=0o700, exist_ok=True)
        os.chmod(output_dir, 0o700)

        stage = "reconstruct_visible_and_blind"
        selected_by_key: dict[tuple[str, str, int], Mapping[str, Any]] = {}
        for rec in raw_records:
            skey = (str(rec["arm"]), str(rec["source_id"]), int(rec["dialogue_idx"]))
            if skey in expected_selected_keys:
                selected_by_key[skey] = rec
        if len(selected_by_key) != TOTAL_SEGMENTS:
            raise ValidationError("failed to index all 512 selected segments")

        sys_rng = secrets.SystemRandom()
        used_blind_ids: set[str] = set()
        paired_entries: list[tuple[dict[str, Any], dict[str, Any]]] = []

        for skey in sorted(expected_selected_keys):
            arm, sid, didx = skey
            rec = selected_by_key[skey]
            problem, turns, _ = reconstruct_visible_classroom(rec.get("messages"))
            while True:
                bid = f"BLIND-{secrets.token_hex(8)}"
                if bid not in used_blind_ids:
                    used_blind_ids.add(bid)
                    break
            blind_item = {
                "blind_id": bid,
                "problem": problem,
                "turns": turns,
            }
            validate_blind_item(blind_item)
            mapping_row = {
                "blind_id": bid,
                "stratum": expected_strata_by_sid[sid],
                "arm": arm,
                "source_id": sid,
                "dialogue_idx": didx,
            }
            paired_entries.append((blind_item, mapping_row))

        sys_rng.shuffle(paired_entries)

        stage = "write_locked_artifacts"
        selected_topics_bytes = (
            json.dumps(
                {
                    "spec_version": SPEC_VERSION,
                    "picked_U": sample_res["picked_U"],
                    "picked_F": sample_res["picked_F"],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        ).encode("utf-8")
        _write_secure_bytes(output_dir / "selected_topics.json", selected_topics_bytes)

        blind_lines = "".join(
            json.dumps(b_item, ensure_ascii=False) + "\n"
            for b_item, _ in paired_entries
        ).encode("utf-8")
        _write_secure_bytes(output_dir / "blind_items.jsonl", blind_lines)

        mapping_lines = "".join(
            json.dumps(m_row, ensure_ascii=False) + "\n"
            for _, m_row in paired_entries
        ).encode("utf-8")
        _write_secure_bytes(output_dir / "mapping.jsonl", mapping_lines)

        frozen_spec_bytes = (
            json.dumps(
                {
                    "spec_version": SPEC_VERSION,
                    "rubric_version": RUBRIC_VERSION,
                    "prompt_version": PROMPT_VERSION,
                    "label_schema_version": LABEL_SCHEMA_VERSION,
                    "stats_version": STATS_VERSION,
                    "rubric": RUBRIC_SPEC,
                    "system_prompt": SYSTEM_PROMPT,
                    "code_sha256": _code_hashes(),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        ).encode("utf-8")
        _write_secure_bytes(output_dir / "frozen_spec.json", frozen_spec_bytes)

        stage = "post_write_verification"
        vstats = _verify_blind_and_mapping_files(
            output_dir / "blind_items.jsonl",
            output_dir / "mapping.jsonl",
            expected_selected_keys,
            expected_strata_by_sid,
        )
        receipt.update(vstats)
        receipt["visible_checks"] = "PASS"
        receipt["mapping_checks"] = "PASS"

        locked_hashes = {
            fname: sha256_file(output_dir / fname) for fname in LOCKED_FILES
        }
        manifest_obj = {
            "spec_version": SPEC_VERSION,
            "rubric_version": RUBRIC_VERSION,
            "prompt_version": PROMPT_VERSION,
            "label_schema_version": LABEL_SCHEMA_VERSION,
            "stats_version": STATS_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input_path": str(input_path),
            "input_sha256": actual_sha,
            "rows": sample_res["rows"],
            "topics": sample_res["topics"],
            "U": sample_res["U_total"],
            "F": sample_res["F_total"],
            "picked_U": len(sample_res["picked_U"]),
            "picked_F": len(sample_res["picked_F"]),
            "segments": vstats["segments"],
            "unique_ids": vstats["unique_ids"],
            "gate_counts": gate_counts,
            "locked_files": locked_hashes,
        }
        _write_secure_bytes(
            output_dir / "manifest.json",
            (json.dumps(manifest_obj, ensure_ascii=False, indent=2) + "\n").encode(
                "utf-8"
            ),
        )
        receipt["frozen"] = "PASS"
        receipt["status"] = "T073_STAGE0_DONE"
        receipt["rc"] = 0
        receipt["failures"] = 0

        summary_obj = {
            "spec_version": SPEC_VERSION,
            "rubric_version": RUBRIC_VERSION,
            "prompt_version": PROMPT_VERSION,
            "label_schema_version": LABEL_SCHEMA_VERSION,
            "stats_version": STATS_VERSION,
            "gate_counts": gate_counts,
            "receipt": dict(receipt),
        }
        _write_secure_bytes(
            output_dir / "stage0_summary.json",
            (json.dumps(summary_obj, ensure_ascii=False, indent=2) + "\n").encode(
                "utf-8"
            ),
        )
        receipt["output_dir_bytes"] = sum(
            p.stat().st_size for p in output_dir.iterdir() if p.is_file()
        )
        return receipt

    except (ValidationError, VisibilityError, OSError, json.JSONDecodeError) as exc:
        print(f"error_stage: {stage}", file=sys.stderr)
        print(f"error_type: {type(exc).__name__}", file=sys.stderr)
        print(f"error_summary: {exc}", file=sys.stderr)
        return receipt
    except Exception as exc:  # noqa: BLE001
        print(f"error_stage: {stage}", file=sys.stderr)
        print(f"error_type: {type(exc).__name__}", file=sys.stderr)
        return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="T-073 Stage 0 blind audit preparation (CPU-only)"
    )
    ap.add_argument("--input", default=DEFAULT_INPUT_PATH)
    ap.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--expected-sha256", default=EXPECTED_INPUT_SHA256)
    ap.add_argument("--min-free-gib", type=float, default=0.5)
    args = ap.parse_args(argv)

    receipt = run_stage0(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        expected_sha256=str(args.expected_sha256),
        min_free_gib=float(args.min_free_gib),
    )
    _print_receipt(receipt)
    return int(receipt["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
