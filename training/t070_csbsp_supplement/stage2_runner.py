"""T-070 Stage 2 entrypoint (Test-500 full ablation grid + A7/A1 source-masked post-test).

Per T-070 v2 Inbox #2 (user approved same-batch rerun of A1 / A4 / A7):
  - 7 arms same-batch standard rollout + post-test: A1..A7 (499 unique problems x 4 = 1,996 segs/arm)
  - Interleaving across 2 tutor TP2 slots on 8 GPUs (Student 8B + Qwen4 resident across both groups):
      * Group 1 (base_sft_group): A1, A2, A3, A6 (Qwen3.6-27B TP2) + A7 (CS-BSP-27B-SFT TP2),
        interleaved per problem.
      * Group 2 (eduardo_group): A4, A5 (2 x Eduardo-27B TP2), interleaved per problem.
      * Cross-group comparisons explicitly annotated.
  - Source-masked post-test on A7 and A1 (gated on Stage 1 Echo screening passing).
  - Pre-flight hard assertions: T-056 6 weight manifests, pretest SHA-256 prefix ``4ae4cf5f``,
    499 self-built / 493 author unique problems, 1,996 segs/arm, 16x post-test, bf16,
    math-verify==0.8.0, latex2sympy2_extended==1.10.2, GPU release <= 50 MiB.

Hard safety gate:
  - Stage 2 refuses live execution without explicit ``--confirm-stage2-approved``.
  - Supports ``--dry-run`` (0 GPU, zero test-file reads) for Stage 0 verification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    STAGE2_ARMS,
    build_all_t070_arm_specs,
    export_locked_config_manifest,
)
from training.t070_csbsp_supplement.gpu_budget import estimate_t070_gpu_hours

LOCKED_T056_PRETEST_SHA256_PREFIX = "4ae4cf5f"
EXPECTED_TEST_SELFBUILT_PROBLEMS = 499
EXPECTED_TEST_AUTHOR_PROBLEMS = 493
EXPECTED_TEST_POSTTEST_ITEMS = 1982
EXPECTED_SEGS_PER_ARM = 1996
EXPECTED_POSTTEST_K = 16
EXPECTED_WEIGHT_MANIFEST_COUNT = 6

GROUP1_BASE_SFT_ARMS: tuple[str, ...] = ("A1", "A2", "A3", "A6", "A7")
GROUP2_EDUARDO_ARMS: tuple[str, ...] = ("A4", "A5")
DEFAULT_STAGE2_MASK_ARMS: tuple[str, ...] = ("A7", "A1")


def build_stage2_interleaved_schedules(
    problem_ids: Sequence[str],
    *,
    dialogues_per_problem: int = 4,
) -> dict[str, list[tuple[str, str, int]]]:
    """Build per-problem interleaved schedules for Group 1 (base/SFT) and Group 2 (Eduardo)."""
    g1: list[tuple[str, str, int]] = []
    g2: list[tuple[str, str, int]] = []
    for d_idx in range(int(dialogues_per_problem)):
        for pid in problem_ids:
            for arm in GROUP1_BASE_SFT_ARMS:
                g1.append((str(pid), arm, d_idx))
            for arm in GROUP2_EDUARDO_ARMS:
                g2.append((str(pid), arm, d_idx))
    return {"base_sft_group": g1, "eduardo_group": g2}


def assert_t056_preflight_locks(
    *,
    weight_manifests: Sequence[str],
    pretest_sha256: str,
    n_selfbuilt_problems: int,
    n_author_problems: int,
    n_posttest_items: int,
    segs_per_arm: int,
    posttest_k: int,
) -> None:
    """Hard pre-flight checks required by T-070 v2 Review #12."""
    if len(weight_manifests) != EXPECTED_WEIGHT_MANIFEST_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_WEIGHT_MANIFEST_COUNT} T-056 weight manifests, got {len(weight_manifests)}"
        )
    if not str(pretest_sha256).startswith(LOCKED_T056_PRETEST_SHA256_PREFIX):
        raise AssertionError(
            f"Pretest SHA-256 {pretest_sha256!r} does not match locked prefix {LOCKED_T056_PRETEST_SHA256_PREFIX!r}"
        )
    if int(n_selfbuilt_problems) != EXPECTED_TEST_SELFBUILT_PROBLEMS:
        raise AssertionError(f"Expected {EXPECTED_TEST_SELFBUILT_PROBLEMS} selfbuilt problems, got {n_selfbuilt_problems}")
    if int(n_author_problems) != EXPECTED_TEST_AUTHOR_PROBLEMS:
        raise AssertionError(f"Expected {EXPECTED_TEST_AUTHOR_PROBLEMS} author problems, got {n_author_problems}")
    if int(n_posttest_items) != EXPECTED_TEST_POSTTEST_ITEMS:
        raise AssertionError(f"Expected {EXPECTED_TEST_POSTTEST_ITEMS} posttest items, got {n_posttest_items}")
    if int(segs_per_arm) != EXPECTED_SEGS_PER_ARM:
        raise AssertionError(f"Expected {EXPECTED_SEGS_PER_ARM} segs/arm, got {segs_per_arm}")
    if int(posttest_k) != EXPECTED_POSTTEST_K:
        raise AssertionError(f"Expected posttest_k={EXPECTED_POSTTEST_K}, got {posttest_k}")


def build_stage2_plan(
    *,
    run_dir: str,
    enable_source_mask: bool = True,
    mask_arms: Sequence[str] = DEFAULT_STAGE2_MASK_ARMS,
) -> dict[str, Any]:
    """Return the frozen Stage 2 execution plan (zero test-set files read)."""
    specs = build_all_t070_arm_specs()
    assert set(GROUP1_BASE_SFT_ARMS) | set(GROUP2_EDUARDO_ARMS) == set(STAGE2_ARMS)
    for a in mask_arms:
        if a not in STAGE2_ARMS:
            raise ValueError(f"Invalid Stage 2 mask arm: {a!r}")

    return {
        "stage": "stage2_test500",
        "run_dir": str(run_dir),
        "same_batch_rerun_approved": True,
        "arms_all": list(STAGE2_ARMS),
        "interleave_groups": {
            "group1_base_sft": {
                "arms": list(GROUP1_BASE_SFT_ARMS),
                "gpu_layout": {
                    "qwen36_27b_tp2": "0,1",
                    "cs_bsp_27b_sft_tp2": "2,3",
                    "qwen4_tp2": "4,5",
                    "students_2x": ["6", "7"],
                },
            },
            "group2_eduardo": {
                "arms": list(GROUP2_EDUARDO_ARMS),
                "gpu_layout": {
                    "eduardo_27b_tp2_slot0": "0,1",
                    "eduardo_27b_tp2_slot1": "2,3",
                    "qwen4_tp2": "4,5 (resident)",
                    "students_2x": ["6", "7 (resident)"],
                },
            },
        },
        "source_mask_enabled": bool(enable_source_mask),
        "source_mask_arms": list(mask_arms) if enable_source_mask else [],
        "expected_locks": {
            "weight_manifests": EXPECTED_WEIGHT_MANIFEST_COUNT,
            "pretest_sha256_prefix": LOCKED_T056_PRETEST_SHA256_PREFIX,
            "selfbuilt_problems": EXPECTED_TEST_SELFBUILT_PROBLEMS,
            "author_problems": EXPECTED_TEST_AUTHOR_PROBLEMS,
            "posttest_items": EXPECTED_TEST_POSTTEST_ITEMS,
            "segs_per_arm": EXPECTED_SEGS_PER_ARM,
            "posttest_k": EXPECTED_POSTTEST_K,
        },
        "arm_config_hashes": {a: specs[a].config_hash() for a in STAGE2_ARMS},
        "gpu_budget": estimate_t070_gpu_hours()["stage2_test500_7arms_plus_2mask"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-070 Stage 2 Test-500 runner")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--enable-source-mask", action="store_true", default=True)
    parser.add_argument("--no-source-mask", dest="enable_source_mask", action="store_false")
    parser.add_argument("--dry-run", action="store_true", help="Validate plan without GPU or test data")
    parser.add_argument(
        "--confirm-stage2-approved",
        action="store_true",
        help="Required safety flag confirming Stage 1 dual review & user release of Stage 2",
    )
    args = parser.parse_args(argv)

    plan = build_stage2_plan(
        run_dir=args.run_dir,
        enable_source_mask=args.enable_source_mask,
    )

    if args.dry_run:
        out_dir = Path(args.run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "stage2_plan.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out_dir / "locked_manifest.json").write_text(
            json.dumps(export_locked_config_manifest(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print("status: T070_STAGE2_DRYRUN_OK")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"planned_standard_dialogues: {len(STAGE2_ARMS) * EXPECTED_SEGS_PER_ARM}")
        return 0

    if not args.confirm_stage2_approved:
        raise PermissionError(
            "HARD STOP: Stage 2 touches the red-zone Test-500 set and requires "
            "--confirm-stage2-approved after Stage 1 dual review and explicit user release."
        )

    raise NotImplementedError(
        "Live GPU execution of Stage 2 is gated behind Stage 1 dual review & user release."
    )


if __name__ == "__main__":
    raise SystemExit(main())
