"""T-080 Stage 2 read-only archive verification script (Inbox #12).

Pure CPU, strictly read-only on /data archive; prints ONLY summary counts, hashes,
weight/config preflight extracts, incident SHA-256 verification, and timing info.
NEVER prints problem text, answers, or raw transcripts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Optional

from training.t080_student_family_test.parity_check import _ensure_cpu_host_optional_stubs

_ensure_cpu_host_optional_stubs()

from training.t070_csbsp_supplement.arm_configs import sha256_canonical_json
from training.t080_student_family_test.cache_and_resume import (
    T080LessonKey,
    T080PosttestKey,
)
from training.t080_student_family_test.specs import STUDENT_ORDER
from training.t080_student_family_test.stage2_summary import (
    incident_line_sha256,
    load_incident_resolutions,
)


def _fmt_utc_from_mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def verify_stage2_archive(
    archive_root: Path,
    *,
    log_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Read-only verification of all archived transcripts, lesson keys, posttest keys, preflight, and incidents."""
    per_student: dict[str, Any] = {}
    totals = {
        "dialogues_total": 0,
        "transcript_sha_missing": 0,
        "transcript_sha_mismatch": 0,
        "lesson_key_missing": 0,
        "lesson_key_mismatch": 0,
        "posttest_keys_total": 0,
        "posttest_key_missing": 0,
        "posttest_key_mismatch": 0,
    }
    incidents_summary: dict[str, Any] = {
        "total_incident_lines": 0,
        "total_resolution_lines": 0,
        "matched_resolutions": 0,
        "unresolved_incidents": 0,
        "details": [],
    }
    timing_summary: dict[str, Any] = {}

    for slug in STUDENT_ORDER:
        sdir = archive_root / slug
        st = {
            "dialogues_total": 0,
            "transcript_sha_missing": 0,
            "transcript_sha_mismatch": 0,
            "lesson_key_missing": 0,
            "lesson_key_mismatch": 0,
            "posttest_keys_total": 0,
            "posttest_key_missing": 0,
            "posttest_key_mismatch": 0,
        }
        st_timing: dict[str, Any] = {}

        # Pretest timestamps from pretest_ckpt.jsonl
        pre_path = sdir / "pretest/pretest_ckpt.jsonl"
        if pre_path.is_file():
            pre_ts = []
            with pre_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    ts = r.get("timestamp_utc")
                    if ts:
                        pre_ts.append(str(ts))
            st_timing["pretest_start_utc"] = min(pre_ts) if pre_ts else "未核实"
            st_timing["pretest_end_utc"] = max(pre_ts) if pre_ts else "未核实"
            st_timing["pretest_mtime_utc"] = _fmt_utc_from_mtime(pre_path)
        else:
            st_timing["pretest_start_utc"] = "未核实"
            st_timing["pretest_end_utc"] = "未核实"

        for batch_name in ("batch_a7_a4", "batch_a1"):
            bdir = sdir / batch_name
            dlg_path = bdir / "dialogues.jsonl"
            if dlg_path.is_file():
                st_timing[f"{batch_name}_mtime_utc"] = _fmt_utc_from_mtime(dlg_path)
                with dlg_path.open("r", encoding="utf-8") as f:
                    for raw_line in f:
                        if not raw_line.strip():
                            continue
                        rec = json.loads(raw_line)
                        st["dialogues_total"] += 1

                        # 1a. Recompute transcript_sha256 from full archived transcript
                        persisted_tsha = rec.get("transcript_sha256")
                        transcript = rec.get("transcript")
                        if not persisted_tsha or transcript is None:
                            st["transcript_sha_missing"] += 1
                            recomp_tsha = ""
                        else:
                            recomp_tsha = sha256_canonical_json({"transcript": transcript})
                            if str(persisted_tsha) != recomp_tsha:
                                st["transcript_sha_mismatch"] += 1

                        # 1b. Recompute lesson_key_digest from persisted fields
                        persisted_lkey = rec.get("lesson_key_digest")
                        req_lkey_fields = (
                            "student_id",
                            "student_revision",
                            "template_config_hash",
                            "sampling_config_hash",
                            "grading_version_hash",
                            "dataset_version",
                            "split_zone",
                            "teacher_id",
                            "teacher_config_hash",
                            "source_id",
                            "slot_idx",
                        )
                        les_key_obj: Optional[T080LessonKey] = None
                        if not persisted_lkey or any(rec.get(k) is None for k in req_lkey_fields):
                            st["lesson_key_missing"] += 1
                        else:
                            les_key_obj = T080LessonKey(
                                student_id=str(rec["student_id"]),
                                student_revision=str(rec["student_revision"]),
                                template_config_hash=str(rec["template_config_hash"]),
                                sampling_config_hash=str(rec["sampling_config_hash"]),
                                grading_version_hash=str(rec["grading_version_hash"]),
                                dataset_version=str(rec["dataset_version"]),
                                split_zone=str(rec["split_zone"]),
                                teacher_id=str(rec["teacher_id"]),
                                teacher_config_hash=str(rec["teacher_config_hash"]),
                                source_id=str(rec["source_id"]),
                                slot_idx=int(rec["slot_idx"]),
                            )
                            if str(persisted_lkey) != les_key_obj.digest():
                                st["lesson_key_mismatch"] += 1

                        # 1c. Recompute every posttest_key_digest in per_variant_posttest
                        pv = rec.get("per_variant_posttest") or {}
                        for vid, vrec in pv.items():
                            st["posttest_keys_total"] += 1
                            persisted_pkey = vrec.get("posttest_key_digest")
                            if not persisted_pkey or les_key_obj is None or not recomp_tsha:
                                st["posttest_key_missing"] += 1
                            else:
                                pt_key = T080PosttestKey(
                                    lesson_key=les_key_obj,
                                    variant_id=str(vid),
                                    transcript_sha256=recomp_tsha,
                                    posttest_sampling_hash=str(rec["sampling_config_hash"]),
                                )
                                if str(persisted_pkey) != pt_key.digest():
                                    st["posttest_key_mismatch"] += 1
            else:
                st_timing[f"{batch_name}_mtime_utc"] = "未核实"

            # 3a. Incident & resolution SHA-256 verification
            inc_path = bdir / "incidents.jsonl"
            res_path = bdir / "incident_resolutions.jsonl"
            resolutions = load_incident_resolutions(res_path)
            if res_path.is_file():
                res_lines = [l for l in res_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                incidents_summary["total_resolution_lines"] += len(res_lines)
            if inc_path.is_file():
                inc_lines = [l for l in inc_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                incidents_summary["total_incident_lines"] += len(inc_lines)
                for raw_l in inc_lines:
                    sha = incident_line_sha256(raw_l)
                    matched = sha in resolutions
                    if matched:
                        incidents_summary["matched_resolutions"] += 1
                    else:
                        incidents_summary["unresolved_incidents"] += 1
                    rec_i = json.loads(raw_l)
                    incidents_summary["details"].append(
                        {
                            "student_slug": slug,
                            "batch": batch_name,
                            "teacher_id": rec_i.get("teacher_id"),
                            "slot_idx": rec_i.get("slot_idx"),
                            "reason": rec_i.get("reason"),
                            "incident_line_sha256": sha,
                            "resolution_sha256_match": matched,
                            "authority": resolutions[sha].get("authority") if matched else None,
                            "kit_commit": resolutions[sha].get("kit_commit") if matched else None,
                        }
                    )

        per_student[slug] = st
        timing_summary[slug] = st_timing
        for k in totals:
            totals[k] += st[k]

    # 2. Extract preflight_receipt.json weight & config summaries
    preflight_path = archive_root / "preflight_receipt.json"
    preflight_extract: dict[str, Any] = {"present": preflight_path.is_file()}
    if preflight_path.is_file():
        pf = json.loads(preflight_path.read_text(encoding="utf-8"))
        preflight_extract["sha256"] = hashlib.sha256(preflight_path.read_bytes()).hexdigest()
        preflight_extract["timestamp_utc"] = pf.get("timestamp_utc") or _fmt_utc_from_mtime(preflight_path)
        for key in ("weights", "weight_locks", "a7_lock", "qwen4_lock", "student_locks", "a4_a1_config_lock", "packages", "shm", "disk", "gpus"):
            if key in pf:
                preflight_extract[key] = pf[key]
        # Fallback: include top-level keys if schema uses different names
        if len(preflight_extract) <= 3:
            preflight_extract["raw"] = pf

    # Optional log mtime / final summary mtime for total duration
    summary_path = archive_root / "stage2_final_summary.json"
    timing_summary["preflight_mtime_utc"] = _fmt_utc_from_mtime(preflight_path) if preflight_path.is_file() else "未核实"
    timing_summary["final_summary_mtime_utc"] = _fmt_utc_from_mtime(summary_path) if summary_path.is_file() else "未核实"
    if log_path is not None and log_path.is_file():
        timing_summary["log_mtime_utc"] = _fmt_utc_from_mtime(log_path)

    all_zero = (
        totals["transcript_sha_missing"] == 0
        and totals["transcript_sha_mismatch"] == 0
        and totals["lesson_key_missing"] == 0
        and totals["lesson_key_mismatch"] == 0
        and totals["posttest_key_missing"] == 0
        and totals["posttest_key_mismatch"] == 0
        and incidents_summary["unresolved_incidents"] == 0
    )

    return {
        "status": "ARCHIVE_VERIFY_OK" if all_zero else "ARCHIVE_VERIFY_MISMATCH",
        "rc": 0 if all_zero else 1,
        "totals": totals,
        "per_student": per_student,
        "incidents": incidents_summary,
        "preflight_extract": preflight_extract,
        "timing": timing_summary,
    }


def _run_synthetic_self_test() -> dict[str, Any]:
    """Inbox #12 self-test: clean archive -> 0 mismatch; mutating transcript, lesson_key, posttest_key each caught."""
    import tempfile

    def _build_clean_archive(root: Path) -> Path:
        for slug in STUDENT_ORDER:
            sdir = root / slug
            (sdir / "pretest").mkdir(parents=True, exist_ok=True)
            (sdir / "batch_a7_a4").mkdir(parents=True, exist_ok=True)
            (sdir / "batch_a1").mkdir(parents=True, exist_ok=True)
            (sdir / "pretest/pretest_ckpt.jsonl").write_text(
                json.dumps({"timestamp_utc": "2026-12-23T08:00:00Z", "source_id": "p0", "variant_id": "easy"}) + "\n",
                encoding="utf-8",
            )
            transcript = [
                {"role": "user", "content": "Solve x=1"},
                {"role": "assistant", "content": "ok</think>Hint"},
                {"role": "user", "content": "x=1"},
            ]
            tsha = sha256_canonical_json({"transcript": transcript})
            for batch_name, tid in (("batch_a7_a4", "A7"), ("batch_a1", "A1")):
                lk = T080LessonKey(
                    student_id=f"stu/{slug}",
                    student_revision="rev1",
                    template_config_hash="th",
                    sampling_config_hash="sh",
                    grading_version_hash="gh",
                    dataset_version="dv",
                    split_zone="red",
                    teacher_id=tid,
                    teacher_config_hash="tch",
                    source_id="p0",
                    slot_idx=0,
                )
                pk = T080PosttestKey(lesson_key=lk, variant_id="easy", transcript_sha256=tsha, posttest_sampling_hash="sh")
                rec = {
                    "student_id": f"stu/{slug}",
                    "student_revision": "rev1",
                    "template_config_hash": "th",
                    "sampling_config_hash": "sh",
                    "grading_version_hash": "gh",
                    "dataset_version": "dv",
                    "split_zone": "red",
                    "teacher_id": tid,
                    "teacher_config_hash": "tch",
                    "source_id": "p0",
                    "slot_idx": 0,
                    "transcript_sha256": tsha,
                    "lesson_key_digest": lk.digest(),
                    "per_variant_posttest": {
                        "easy": {"n_correct": 8, "n_scored": 16, "posttest_key_digest": pk.digest()}
                    },
                    "transcript": transcript,
                }
                (sdir / batch_name / "dialogues.jsonl").write_text(
                    json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8"
                )
        return root

    with tempfile.TemporaryDirectory() as td:
        base = _build_clean_archive(Path(td) / "clean")
        r_clean = verify_stage2_archive(base)
        assert r_clean["status"] == "ARCHIVE_VERIFY_OK", r_clean
        assert r_clean["totals"]["dialogues_total"] == 4
        assert r_clean["totals"]["posttest_keys_total"] == 4
        assert r_clean["totals"]["transcript_sha_mismatch"] == 0
        assert r_clean["totals"]["lesson_key_mismatch"] == 0
        assert r_clean["totals"]["posttest_key_mismatch"] == 0

        # Mutate 1: transcript text -> transcript_sha_mismatch == 1 (and posttest_key_mismatch == 1)
        m1 = _build_clean_archive(Path(td) / "mut_transcript")
        p1 = m1 / "mistral_7b_v03/batch_a7_a4/dialogues.jsonl"
        rec1 = json.loads(p1.read_text(encoding="utf-8"))
        rec1["transcript"][1]["content"] = "TAMPERED"
        p1.write_text(json.dumps(rec1) + "\n", encoding="utf-8")
        r_m1 = verify_stage2_archive(m1)
        assert r_m1["status"] == "ARCHIVE_VERIFY_MISMATCH"
        assert r_m1["totals"]["transcript_sha_mismatch"] == 1
        assert r_m1["totals"]["posttest_key_mismatch"] == 1

        # Mutate 2: lesson_key_digest -> lesson_key_mismatch == 1
        m2 = _build_clean_archive(Path(td) / "mut_lesson_key")
        p2 = m2 / "mistral_7b_v03/batch_a7_a4/dialogues.jsonl"
        rec2 = json.loads(p2.read_text(encoding="utf-8"))
        rec2["lesson_key_digest"] = "0" * 64
        p2.write_text(json.dumps(rec2) + "\n", encoding="utf-8")
        r_m2 = verify_stage2_archive(m2)
        assert r_m2["status"] == "ARCHIVE_VERIFY_MISMATCH"
        assert r_m2["totals"]["lesson_key_mismatch"] == 1

        # Mutate 3: posttest_key_digest -> posttest_key_mismatch == 1
        m3 = _build_clean_archive(Path(td) / "mut_posttest_key")
        p3 = m3 / "mistral_7b_v03/batch_a7_a4/dialogues.jsonl"
        rec3 = json.loads(p3.read_text(encoding="utf-8"))
        rec3["per_variant_posttest"]["easy"]["posttest_key_digest"] = "f" * 64
        p3.write_text(json.dumps(rec3) + "\n", encoding="utf-8")
        r_m3 = verify_stage2_archive(m3)
        assert r_m3["status"] == "ARCHIVE_VERIFY_MISMATCH"
        assert r_m3["totals"]["posttest_key_mismatch"] == 1

    return {
        "self_test_status": "SELF_TEST_OK",
        "clean_mismatches": 0,
        "mut_transcript_detected": r_m1["totals"]["transcript_sha_mismatch"],
        "mut_lesson_key_detected": r_m2["totals"]["lesson_key_mismatch"],
        "mut_posttest_key_detected": r_m3["totals"]["posttest_key_mismatch"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="T-080 Stage 2 read-only archive verification (Inbox #12)")
    parser.add_argument("--archive-root", default=None)
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        res = _run_synthetic_self_test()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if not args.archive_root:
        print("ERROR: --archive-root is required unless --self-test is set", file=sys.stderr)
        return 2
    res = verify_stage2_archive(
        Path(args.archive_root),
        log_path=Path(args.log_path) if args.log_path else None,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
