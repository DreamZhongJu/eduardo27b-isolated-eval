"""T-070 Stage 1 entrypoint (Dev-100, 8 GPUs):
  1. Table 5 four arms same-batch rerun (T5_NONE, T5_SUMMARY, T5_METHOD_CARD, T5_WORKED)
  2. A6 matched full-protocol arm validation on Dev-100
  3. Echo pressure-test arm paired with T5_NONE (same-batch no-request base)
  4. Standard, source-masked, and random-masked post-tests + Echo screening verdict.

Hard rules:
  - Stage 1 NEVER touches any test set, train pool, or Dev-500 (assert_no_forbidden_stage01_path).
  - All transcripts stored 0600 inside run_dir only; stdout/summary contain zero text.
  - Supports --dry-run (0 GPU) for Stage 0 verification and unit testing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    STAGE1_ARMS,
    TABLE5_ARMS,
    assert_no_forbidden_stage01_path,
    build_all_t070_arm_specs,
    export_locked_config_manifest,
)
from training.t070_csbsp_supplement.gpu_budget import estimate_t070_gpu_hours

DEFAULT_STAGE1_MASK_ARMS: tuple[str, ...] = ("ECHO", "T5_NONE", "A6")


def build_stage1_interleaved_schedule(
    problem_ids: Sequence[str],
    *,
    arms: Sequence[str] = STAGE1_ARMS,
    dialogues_per_problem: int = 4,
) -> list[tuple[str, str, int]]:
    """Interleave all Stage 1 arms per problem and dialogue index on shared Qwen3.6-27B slots."""
    schedule: list[tuple[str, str, int]] = []
    for d_idx in range(int(dialogues_per_problem)):
        for pid in problem_ids:
            for arm_id in arms:
                schedule.append((str(pid), str(arm_id), d_idx))
    return schedule


def build_stage1_plan(
    *,
    run_dir: str,
    dev100_path: str,
    pretest_path: str,
    arms: Sequence[str] = STAGE1_ARMS,
    mask_arms: Sequence[str] = DEFAULT_STAGE1_MASK_ARMS,
    dialogues_per_problem: int = 4,
    n_problems: int = 100,
) -> dict[str, Any]:
    """Validate paths and return the frozen Stage 1 execution plan."""
    assert_no_forbidden_stage01_path(run_dir)
    assert_no_forbidden_stage01_path(dev100_path)
    assert_no_forbidden_stage01_path(pretest_path)

    specs = build_all_t070_arm_specs()
    for a in arms:
        if a not in specs:
            raise ValueError(f"Unknown Stage 1 arm: {a!r}")
    for a in mask_arms:
        if a not in arms:
            raise ValueError(f"Mask arm {a!r} not in Stage 1 arms {arms}")

    # Verify Table 5 four arms are all present and same-batch
    table5_present = all(a in arms for a in TABLE5_ARMS)
    echo_paired = ("ECHO" in arms) and ("T5_NONE" in arms)

    return {
        "stage": "stage1_dev100",
        "run_dir": str(run_dir),
        "dev100_path": str(dev100_path),
        "pretest_path": str(pretest_path),
        "gpu_layout": {
            "tutor_tp2_slots": ["0,1", "2,3"],
            "qwen4_tp2": "4,5",
            "students_2x": ["6", "7"],
        },
        "arms": list(arms),
        "mask_arms": list(mask_arms),
        "mask_modes": ["standard", "source_masked", "random_masked"],
        "table5_complete_same_batch": table5_present,
        "echo_paired_with_t5_none": echo_paired,
        "n_problems": int(n_problems),
        "dialogues_per_problem": int(dialogues_per_problem),
        "total_dialogues": int(n_problems) * int(dialogues_per_problem) * len(arms),
        "arm_config_hashes": {a: specs[a].config_hash() for a in arms},
        "gpu_budget": estimate_t070_gpu_hours()["stage1_dev100"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-070 Stage 1 Dev-100 runner")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dev100-path", required=True)
    parser.add_argument("--pretest-path", required=True)
    parser.add_argument("--dialogues-per-problem", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="Validate config/plan without GPU")
    args = parser.parse_args(argv)

    plan = build_stage1_plan(
        run_dir=args.run_dir,
        dev100_path=args.dev100_path,
        pretest_path=args.pretest_path,
        dialogues_per_problem=args.dialogues_per_problem,
    )

    if args.dry_run:
        out_dir = Path(args.run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "stage1_plan.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out_dir / "locked_manifest.json").write_text(
            json.dumps(export_locked_config_manifest(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print("status: T070_STAGE1_DRYRUN_OK")
        print("rc: 0")
        print(f"calls: 0")
        print("failures: 0")
        print(f"planned_dialogues: {plan['total_dialogues']}")
        return 0

    raise NotImplementedError(
        "Live GPU execution of Stage 1 is gated behind Stage 0 dual review & approval. "
        "Run via run_stage1.sh on Pro 5000 once Stage 1 is released."
    )


if __name__ == "__main__":
    raise SystemExit(main())
