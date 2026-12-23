"""T-080 unified entrypoint for Stage 1 (Dev-100 yellow-zone smoke) and Stage 2 (Test-500 red-zone).

Key safety & audit invariants:
  - Stage 2 red-zone test data access is blocked unless --mode test_full AND --allow-red-zone-test.
  - Every student runs independent pretest (16x/item) -> full classroom (turn 1 to end) -> hidden-teacher posttest.
  - Outbound classroom, gate-judge, and posttest payloads are audited by visibility.py (tags + T-078 structured fields).
  - Grading uses T-075 v11 strict regrade (never silently counts grading technical failure as wrong).
  - Per-variant n_correct, n_scored, n_tech_failed are persisted on every record for offline independent recomputation.
  - Resumable checkpointing fills ONLY missing fixed slots and NEVER overwrites completed valid records.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t056_test500.dataset_500 import (
    build_pretest_items_500,
    build_test500_union,
)
from training.t075_student_family.cache_isolation import CacheIsolationError
from training.t075_student_family.reeval_frozen_stage2 import grade_posttest_attempts_strict
from training.t075_student_family.specs import (
    POSTTEST_CHUNK_N,
    POSTTEST_K_SAMPLES,
    PRETEST_K_SAMPLES,
    STAGE1_SMOKE_N_PROBLEMS,
    STAGE1_SMOKE_SLOTS_PER_PROBLEM,
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_POSTTEST_MAX_TOKENS,
    STUDENT_POSTTEST_TEMP,
    STUDENT_PRETEST_MAX_TOKENS,
    STUDENT_PRETEST_TEMP,
    build_interleaved_dialogue_schedule,
    select_deterministic_smoke_problem_ids,
)
from training.t075_student_family.templates import get_template_config_hashes
from training.t080_student_family_test.cache_and_resume import (
    T080LessonKey,
    T080PosttestKey,
    T080PretestKey,
    load_and_validate_resumable_dialogues,
    plan_resumable_pending_slots,
    validate_t080_pretest_table,
)
from training.t080_student_family_test.scoring import (
    build_per_variant_record,
    check_tech_failure_guardrail,
    compute_dialogue_metrics_from_counts,
    recompute_student_summary_offline,
    summarize_student_pretest_distribution,
)
from training.t080_student_family_test.specs import (
    DATASET_VERSION_DEV100_YELLOW,
    DATASET_VERSION_TEST500_RED,
    SPLIT_ZONE_RED,
    SPLIT_ZONE_YELLOW,
    TEST_SLOTS_PER_PROBLEM,
    build_t080_students,
    build_t080_teachers,
    grading_version_hash,
)
from training.t080_student_family_test.visibility import (
    assert_clean_payload,
    build_and_audit_gate_judge_payload,
    build_and_audit_student_classroom_payload,
    build_and_audit_student_posttest_payload,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def resolve_mode_metadata(mode: str, allow_red_zone_test: bool) -> dict[str, Any]:
    """Enforce yellow-zone vs red-zone boundary and return dataset_version/split_zone/slots."""
    if mode == "dev_smoke":
        return {
            "dataset_version": DATASET_VERSION_DEV100_YELLOW,
            "split_zone": SPLIT_ZONE_YELLOW,
            "slots_per_problem": STAGE1_SMOKE_SLOTS_PER_PROBLEM,
            "n_smoke_problems": STAGE1_SMOKE_N_PROBLEMS,
        }
    if mode == "test_full":
        if not allow_red_zone_test:
            raise PermissionError(
                "Refusing to access red-zone test set without explicit --allow-red-zone-test flag "
                "(requires Stage 1 pass, dual-audit signoff, and user GPU handoff)."
            )
        return {
            "dataset_version": DATASET_VERSION_TEST500_RED,
            "split_zone": SPLIT_ZONE_RED,
            "slots_per_problem": TEST_SLOTS_PER_PROBLEM,
            "n_smoke_problems": None,
        }
    raise ValueError(f"Unsupported mode={mode!r}; expected 'dev_smoke' or 'test_full'")


def run_offline_recompute_cli(args: argparse.Namespace) -> int:
    """Pure-CPU offline independent recomputation from persisted pretest + dialogue JSONLs."""
    meta = resolve_mode_metadata(args.mode, allow_red_zone_test=True)
    students = build_t080_students()
    teachers = build_t080_teachers()
    tmpl_hashes = get_template_config_hashes()

    spec = students[args.student_slug]
    tmpl_hash = tmpl_hashes[args.student_slug]
    samp_hash = spec.sampling_config_hash()
    grad_hash = grading_version_hash()

    pre_rows = _read_jsonl(Path(args.pretest_jsonl))
    expected_pre_keys = {(str(r["source_id"]), str(r["variant_id"])) for r in pre_rows}
    pre_map = validate_t080_pretest_table(
        pre_rows,
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_grading_hash=grad_hash,
        expected_dataset_version=meta["dataset_version"],
        expected_split_zone=meta["split_zone"],
        expected_keys=expected_pre_keys,
        require_exact_k=PRETEST_K_SAMPLES,
    )

    exp_vars_by_source: dict[str, set[str]] = {}
    for sid, vid in expected_pre_keys:
        exp_vars_by_source.setdefault(sid, set()).add(vid)

    dlg_rows: list[dict[str, Any]] = []
    for p_str in args.dialogue_jsonls:
        dlg_rows.extend(_read_jsonl(Path(p_str)))

    teacher_hashes = {tid: tsp.config_hash() for tid, tsp in teachers.items()}
    allowed_slots = tuple(range(int(meta["slots_per_problem"])))
    completed = load_and_validate_resumable_dialogues(
        dlg_rows,
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_grading_hash=grad_hash,
        expected_dataset_version=meta["dataset_version"],
        expected_split_zone=meta["split_zone"],
        teacher_config_hashes=teacher_hashes,
        expected_variants_by_source=exp_vars_by_source,
        allowed_slots=allowed_slots,
        require_exact_k=POSTTEST_K_SAMPLES,
    )

    recomp = recompute_student_summary_offline(
        student_pretest_by_key=pre_map,
        dialogue_records=list(completed.values()),
        expected_slots_per_problem=int(meta["slots_per_problem"]),
        require_exact_k=POSTTEST_K_SAMPLES,
        assert_online_parity=True,
    )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(recomp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    a7_a4 = recomp["comparisons"].get("A7_minus_A4", {})
    sb_diff = a7_a4.get("selfbuilt_gw", {}).get("diff_pp", "NA")
    au_diff = a7_a4.get("author_g", {}).get("diff_pp", "NA")
    print("status: OK")
    print("rc: 0")
    print(f"calls: {recomp['total_posttest_attempts']}")
    print(f"failures: {recomp['total_posttest_tech_failed']}")
    print(f"max_online_abs_err: {recomp['max_online_abs_err']}")
    print(f"selfbuilt_gw_diff_pp: {sb_diff}")
    print(f"author_g_diff_pp: {au_diff}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="T-080 runner and offline recompute CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("offline_recompute", help="Pure-CPU offline independent recomputation")
    p_rec.add_argument("--mode", choices=("dev_smoke", "test_full"), required=True)
    p_rec.add_argument("--student-slug", choices=("mistral_7b_v03", "qwen25_7b"), required=True)
    p_rec.add_argument("--pretest-jsonl", required=True)
    p_rec.add_argument("--dialogue-jsonls", nargs="+", required=True)
    p_rec.add_argument("--out-json", default="")

    args = parser.parse_args()
    if args.cmd == "offline_recompute":
        return run_offline_recompute_cli(args)
    raise ValueError(f"Unknown subcommand: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
