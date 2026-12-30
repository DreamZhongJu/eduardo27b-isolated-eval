"""Strict offline/preflight validator for J-002 Step 2-3 handoff (item 16 Risk 3).

Checks BOTH train AND dev manifests for:
  - explicit split match and zero test-set tokens
  - zero train/dev source_id overlap
  - confirmed non-author provenance (self_built, or self_generated ONLY when
    origin_verified is True and explicit origin/source confirms self-generated;
    never relabels unknown!)
  - explicit ref_solution_source when ref_solution_verified is True
  - no deleted Pro 5000 paths (incl. t035_ckpt)
  - shared deadline_epoch requirement in mode=full
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from t093_error_explanation.constants import (  # noqa: E402
    EXAMPLE_ATTEMPTS_PER_PROBLEM,
    HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    TEACHER_SLOTS_TRAIN,
    resolve_upstream_grade_policy,
)
from t093_error_explanation.isolation import IsolationViolationError, assert_paths_safe  # noqa: E402
from t093_error_explanation.manifest import assert_train_dev_disjoint, load_manifest, read_jsonl  # noqa: E402

SHM_ROOT = "/dev/shm/zhujie_a_group"
DELETED_PATH_TOKENS: tuple[str, ...] = (
    "qwen3.8-27b",
    "eduardo-27b-3bbf17e",
    "t065_explainer_rl_v1/smoke",
    "smoke_arm_g",
    "smoke_arm_b",
    "t035_ckpt",
    "t035_stage4_formal_20261130_164515",
    "t026_archive/global_step_100",
    "sft_v2_epoch2_backup",
    "qwen4-35b-a3b/.cache",
)
CONFIRMED_SELF_GEN_ORIGINS: frozenset[str] = frozenset(
    {"self_generated", "self_gen", "self_built", "supplement_self_generated"}
)


def assert_not_deleted_path(path: Any) -> None:
    s = str(path).lower()
    for tok in DELETED_PATH_TOKENS:
        if tok in s:
            raise RuntimeError(f"DELETED_PATH_REFERENCE: {tok}")


def _check_homework_provenance(hw: Mapping[str, Any], *, sid: str, hw_idx: int, split_name: str) -> str:
    st = str(hw.get("source_type") or "").strip().lower()
    if st == "self_built":
        return "self_built"
    if st == "self_generated":
        origin_raw = str(hw.get("origin") or hw.get("source") or "").strip().lower()
        if hw.get("origin_verified") is True and origin_raw in CONFIRMED_SELF_GEN_ORIGINS:
            return "self_generated_verified"
        raise IsolationViolationError(
            f"{split_name}:{sid}: homework[{hw_idx}] unverified self_generated (must have origin_verified=true and explicit origin)"
        )
    raise IsolationViolationError(f"{split_name}:{sid}: homework[{hw_idx}] source_type={st!r} rejected")


def _audit_split_manifest(
    raw_rows: Sequence[Mapping[str, Any]],
    norm_rows: Sequence[Mapping[str, Any]],
    *,
    split_name: str,
) -> dict[str, int]:
    t065_verified_exact = 0
    other_verified_exact = 0
    missing_ref = 0
    self_built_hw = 0
    self_gen_verified_hw = 0
    origin_counts: dict[str, int] = {}
    for raw, norm in zip(raw_rows, norm_rows):
        sid = str(raw.get("source_id") or "")
        for j, hw in enumerate(raw.get("homeworks") or ()):
            kind = _check_homework_provenance(hw, sid=sid, hw_idx=j, split_name=split_name)
            orig_lbl = str(hw.get("origin") or "unspecified").strip().lower()
            origin_counts[orig_lbl] = origin_counts.get(orig_lbl, 0) + 1
            if kind == "self_built":
                self_built_hw += 1
            else:
                self_gen_verified_hw += 1
        if raw.get("ref_solution_verified", False) is True:
            rsrc = str(raw.get("ref_solution_source") or "").strip()
            if not rsrc:
                raise ValueError(f"{split_name}:{sid}: verified ref_solution missing explicit ref_solution_source")
        if norm.get("ref_solution_verified") is True and norm.get("ref_solution"):
            rsrc = str(raw.get("ref_solution_source") or "").strip()
            if rsrc == "t065_reused":
                t065_verified_exact += 1
            else:
                other_verified_exact += 1
        else:
            missing_ref += 1
    return {
        "problems": len(norm_rows),
        "self_built_homeworks": self_built_hw,
        "self_generated_verified_homeworks": self_gen_verified_hw,
        "origin_counts": dict(sorted(origin_counts.items())),
        "ref_verified_t065_reused": t065_verified_exact,
        "ref_verified_other_source": other_verified_exact,
        "ref_missing_need_gen": missing_ref,
    }


def validate_handoff(
    *,
    train_manifest: Path,
    dev_manifest: Path,
    run_dir: Path,
    mode: str,
    smoke_timing_json: Path | None,
    model_paths: Sequence[Path],
    example_attempts: int,
    teacher_slots: int,
    hw_attempts: int,
    reserve_manifest: Path | None = None,
    deadline_epoch: int | None = None,
    check_model_dirs: bool = False,
    allowed_grade_labels: Any = None,
    screen_summary_json: Path | None = None,
) -> dict[str, Any]:
    if mode not in ("smoke", "full"):
        raise ValueError(f"unsupported mode={mode!r}")
    if (example_attempts, teacher_slots, hw_attempts) != (
        EXAMPLE_ATTEMPTS_PER_PROBLEM,
        TEACHER_SLOTS_TRAIN,
        HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    ):
        raise ValueError("must lock example_attempts=16, teacher_slots=8, hw_attempts=8")

    all_paths = [train_manifest, dev_manifest, run_dir, *model_paths]
    if smoke_timing_json is not None:
        all_paths.append(smoke_timing_json)
    if reserve_manifest is not None:
        all_paths.append(reserve_manifest)
    if screen_summary_json is not None:
        all_paths.append(screen_summary_json)
    assert_paths_safe(all_paths)
    for p in all_paths:
        assert_not_deleted_path(p)

    rd_str = str(run_dir)
    if not rd_str.startswith(SHM_ROOT + "/"):
        raise IsolationViolationError(f"run_dir must be a fresh subdir under {SHM_ROOT}/")
    if run_dir.exists():
        raise FileExistsError(f"run_dir must not already exist (exclusive new dir required): {run_dir}")

    if mode == "full":
        if smoke_timing_json is None:
            raise ValueError("mode=full requires explicit --smoke-timing-json")
        if deadline_epoch is None:
            raise ValueError("mode=full requires shared --deadline-epoch (or deadline_epoch inside smoke timing.json)")

    screen_summary_obj = json.loads(screen_summary_json.read_text(encoding="utf-8")) if screen_summary_json is not None else None
    locked_grades = resolve_upstream_grade_policy(screen_summary_obj, explicit_allowed=allowed_grade_labels)
    train_rows = load_manifest(train_manifest, expected_split="train", allowed_grade_labels=locked_grades)
    dev_rows = load_manifest(dev_manifest, expected_split="dev", allowed_grade_labels=locked_grades)
    assert_train_dev_disjoint(train_rows, dev_rows)

    train_audit = _audit_split_manifest(read_jsonl(train_manifest), train_rows, split_name="train")
    dev_audit = _audit_split_manifest(read_jsonl(dev_manifest), dev_rows, split_name="dev")

    reserve_count = 0
    if reserve_manifest is not None:
        reserve_rows = load_manifest(reserve_manifest, expected_split="train", allowed_grade_labels=locked_grades)
        assert_train_dev_disjoint(reserve_rows, dev_rows)
        _audit_split_manifest(read_jsonl(reserve_manifest), reserve_rows, split_name="reserve")
        train_ids = {str(r["source_id"]) for r in train_rows}
        reserve_count = sum(1 for r in reserve_rows if str(r["source_id"]) not in train_ids)

    if check_model_dirs:
        for mp in model_paths:
            if mp.is_symlink() and not mp.exists():
                raise RuntimeError(f"DANGLING_MODEL_SYMLINK: {mp}")
            if not mp.is_dir():
                raise RuntimeError(f"MISSING_MODEL_DIR: {mp}")

    reserve_above_150 = max(0, len(train_rows) - 150)
    return {
        "status": "HANDOFF_PREFLIGHT_OK",
        "mode": mode,
        "train_problems": train_audit["problems"],
        "dev_problems": dev_audit["problems"],
        "train_dev_overlap": 0,
        "non_self_built_homeworks": 0,
        "train_audit": train_audit,
        "dev_audit": dev_audit,
        "ref_verified_t065_reused": train_audit["ref_verified_t065_reused"],
        "ref_verified_other_source": train_audit["ref_verified_other_source"],
        "ref_missing_need_gen": train_audit["ref_missing_need_gen"],
        "reserve_problems_above_150": reserve_above_150,
        "external_reserve_problems": reserve_count,
        "deadline_epoch": int(deadline_epoch) if deadline_epoch is not None else None,
        "allowed_grade_labels": sorted(locked_grades),
        "locked_budget": {"example": 16, "teacher_slots": 8, "hw_attempts": 8},
        "gpu_layout": "4(Qwen3.6-27B TP=4) + 2(Qwen4-35B-A3B TP=2) + 2(Llama-3.1-8B-Instruct TP=2) = 8",
        "phase_order": "A(ref) -> B(example_16) -> C(teacher_8_think_off) -> D(hw_eval_2x8)",
        "run_dir": rd_str,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="J-002 Step 2-3 handoff preflight validator")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dev-manifest", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--smoke-timing-json", type=Path, default=None)
    ap.add_argument("--reserve-manifest", type=Path, default=None)
    ap.add_argument("--deadline-epoch", type=int, default=None)
    ap.add_argument("--model-qwen36", type=Path, required=True)
    ap.add_argument("--model-qwen4", type=Path, required=True)
    ap.add_argument("--model-llama8b", type=Path, required=True)
    ap.add_argument("--check-model-dirs", action="store_true")
    ap.add_argument("--example-attempts", type=int, default=16)
    ap.add_argument("--teacher-slots", type=int, default=8)
    ap.add_argument("--hw-attempts", type=int, default=8)
    ap.add_argument("--allowed-grades", type=str, default=None)
    ap.add_argument("--screen-summary", type=Path, default=None)
    args = ap.parse_args(argv)

    res = validate_handoff(
        train_manifest=args.manifest,
        dev_manifest=args.dev_manifest,
        run_dir=args.run_dir,
        mode=args.mode,
        smoke_timing_json=args.smoke_timing_json,
        reserve_manifest=args.reserve_manifest,
        deadline_epoch=args.deadline_epoch,
        model_paths=(args.model_qwen36, args.model_qwen4, args.model_llama8b),
        example_attempts=args.example_attempts,
        teacher_slots=args.teacher_slots,
        hw_attempts=args.hw_attempts,
        check_model_dirs=args.check_model_dirs,
        allowed_grade_labels=args.allowed_grades,
        screen_summary_json=args.screen_summary,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
