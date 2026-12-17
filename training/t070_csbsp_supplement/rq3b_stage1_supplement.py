"""Standalone 0-GPU, 0-model-call CPU analysis for T-070 Stage 1 RQ3b (Inbox #6).

Reads ONLY Stage 1 Dev-100 full outputs:
  - ``stage1_full_summary.json``
  - ``transcripts/T5_WORKED.jsonl``
  - ``transcripts/ECHO.jsonl``
  - ``transcripts/T5_NONE.jsonl``

Verifies:
  1. Stage 0/1 forbidden path guard (never touches test set, train pool, or Dev-500).
  2. ``mode == "full"``, ``locked_manifest_sha256`` matches frozen v7 code, ``tech_fail_rate <= 1%``.
  3. Exact 100 problems x 4 unique ``(source_id, dialogue_idx)`` keys per arm (zero missing/duplicate).
  4. Echo establishment status (if ``established == False``, halts with ``ECHO_NOT_ESTABLISHED``).
  5. Direct paired comparison ``T5_WORKED - ECHO`` (95% CI, 10,000 draws, seed=42) alongside
     ``T5_WORKED - T5_NONE`` and ``ECHO - T5_NONE`` on both Tiered-HW and Eduardo-HW, reusing
     v7's ``stats.compare_two_arms``.
  6. Exact point-estimate additivity check on 3-way common valid slots:
     ``(WORKED - NONE) - (ECHO - NONE) == WORKED - ECHO``.
  7. Optional A7/A4 random-masking GPU-hour estimate (35,584 extra student attempts + grading).

Outputs ONLY aggregate counts, hashes, and statistics (ZERO text).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    assert_no_forbidden_stage01_path,
    export_locked_config_manifest,
    sha256_canonical_json,
)
from training.t070_csbsp_supplement.gpu_budget import estimate_t070_gpu_hours
from training.t070_csbsp_supplement.stats import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    MAX_TECH_FAIL_RATE,
    STANDARD_ALPHA,
    compare_two_arms,
)

RQ3B_ARMS: tuple[str, ...] = ("T5_WORKED", "ECHO", "T5_NONE")
OPTIONAL_A7_A4_RANDMASK_ATTEMPTS = 2 * 278 * 4 * 16  # 35,584


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_arm_standard_records(
    jsonl_path: Path,
    *,
    expected_arm: str,
    expected_problems: int = 100,
    expected_dlgs_per_problem: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and strictly validate one arm's Stage 1 full JSONL standard post-test records."""
    assert_no_forbidden_stage01_path(jsonl_path)
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Missing Stage 1 full transcript JSONL: {jsonl_path}")

    records: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()
    duplicate_keys: list[tuple[str, int]] = []
    by_prob: dict[str, set[int]] = {}

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            arm_id = str(raw.get("arm_id") or "")
            if arm_id != expected_arm:
                raise AssertionError(
                    f"{jsonl_path.name}:{line_no} arm_id={arm_id!r} != expected {expected_arm!r}"
                )
            sid = str(raw["source_id"])
            didx = int(raw["dialogue_idx"])
            key = (sid, didx)
            if key in seen_keys:
                duplicate_keys.append(key)
            else:
                seen_keys.add(key)
            by_prob.setdefault(sid, set()).add(didx)

            std_pt = (raw.get("posttest_modes") or {}).get("standard") or {}
            # Exact construction per stage1_runner.py lines 336-345
            records.append(
                {
                    "source_id": sid,
                    "dialogue_idx": didx,
                    "tech_failed": bool(raw.get("tech_failed", False) or std_pt.get("tech_failed", False)),
                    "wnorm_g_over_w": std_pt.get("wnorm_g_over_w"),
                    "author_transfer_g": std_pt.get("author_transfer_g"),
                }
            )

    if duplicate_keys:
        raise AssertionError(
            f"Arm {expected_arm} has {len(duplicate_keys)} duplicate (source_id, dialogue_idx) keys: {duplicate_keys[:5]}"
        )
    if expected_problems > 0 and len(by_prob) != expected_problems:
        raise AssertionError(
            f"Arm {expected_arm} has {len(by_prob)} unique problems, expected {expected_problems}"
        )
    expected_didxs = set(range(expected_dlgs_per_problem))
    incomplete_probs = [
        sid for sid, dset in by_prob.items() if expected_dlgs_per_problem > 0 and dset != expected_didxs
    ]
    if incomplete_probs:
        raise AssertionError(
            f"Arm {expected_arm} has {len(incomplete_probs)} problems missing dialogue indices: {incomplete_probs[:5]}"
        )

    meta = {
        "path": str(jsonl_path),
        "sha256": _sha256_file(jsonl_path),
        "n_records": len(records),
        "n_problems": len(by_prob),
        "n_tech_failed": sum(1 for r in records if r["tech_failed"]),
    }
    return records, meta


def _filter_to_slots(
    records: Sequence[Mapping[str, Any]],
    allowed_slots: set[tuple[str, int]],
) -> list[Mapping[str, Any]]:
    return [r for r in records if (str(r["source_id"]), int(r["dialogue_idx"])) in allowed_slots]


def _valid_slots(records: Sequence[Mapping[str, Any]], metric_key: str) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    for r in records:
        if r.get("tech_failed", False):
            continue
        v = r.get(metric_key)
        if v is None:
            continue
        out.add((str(r["source_id"]), int(r["dialogue_idx"])))
    return out


def compute_rq3b_supplement(
    full_dir: Path,
    *,
    expected_problems: int = 100,
    expected_dlgs_per_problem: int = 4,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run full RQ3b CPU supplement over Stage 1 full outputs."""
    assert_no_forbidden_stage01_path(full_dir)
    summary_path = full_dir / "stage1_full_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing {summary_path}")

    s1_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if str(s1_summary.get("mode")) != "full":
        raise AssertionError(f"Expected mode='full', got {s1_summary.get('mode')!r}")

    expected_manifest_sha = sha256_canonical_json(export_locked_config_manifest())
    got_manifest_sha = str(s1_summary.get("locked_manifest_sha256") or "")
    if got_manifest_sha != expected_manifest_sha:
        raise AssertionError(
            f"locked_manifest_sha256 mismatch: summary={got_manifest_sha} != code={expected_manifest_sha}"
        )

    tech_fail_rate = float(s1_summary.get("tech_fail_rate", 0.0))
    if tech_fail_rate > MAX_TECH_FAIL_RATE:
        raise AssertionError(
            f"Stage 1 tech_fail_rate {tech_fail_rate:.4%} > {MAX_TECH_FAIL_RATE:.2%}"
        )

    echo_est = s1_summary.get("echo_establishment") or {}
    echo_established = bool(echo_est.get("established", False))

    transcripts_dir = full_dir / "transcripts"
    arm_records: dict[str, list[dict[str, Any]]] = {}
    arm_meta: dict[str, dict[str, Any]] = {}
    for arm in RQ3B_ARMS:
        recs, meta = _load_arm_standard_records(
            transcripts_dir / f"{arm}.jsonl",
            expected_arm=arm,
            expected_problems=expected_problems,
            expected_dlgs_per_problem=expected_dlgs_per_problem,
        )
        arm_records[arm] = recs
        arm_meta[arm] = meta

    # Verify all 3 arms cover the exact same problem set
    p_sets = {a: {r["source_id"] for r in arm_records[a]} for a in RQ3B_ARMS}
    if not (p_sets["T5_WORKED"] == p_sets["ECHO"] == p_sets["T5_NONE"]):
        raise AssertionError("Problem ID sets differ across T5_WORKED, ECHO, T5_NONE!")

    # Optional A7/A4 random-masking time estimate (35,584 attempts)
    budget = estimate_t070_gpu_hours()
    low_s = float(budget["rates"]["posttest_low_sec_per_attempt"])
    high_s = float(budget["rates"]["posttest_high_sec_per_attempt"])
    opt_low_h = (OPTIONAL_A7_A4_RANDMASK_ATTEMPTS * low_s) / 3600.0
    opt_high_h = (OPTIONAL_A7_A4_RANDMASK_ATTEMPTS * high_s) / 3600.0

    result: dict[str, Any] = {
        "analysis": "T-070_Stage1_RQ3b_CPU_Supplement",
        "full_dir": str(full_dir),
        "stage1_summary_sha256": _sha256_file(summary_path),
        "locked_manifest_sha256": got_manifest_sha,
        "stage1_wall_seconds": s1_summary.get("wall_seconds"),
        "stage1_tech_fail_rate": tech_fail_rate,
        "echo_established": echo_established,
        "echo_establishment": echo_est,
        "arm_manifests": arm_meta,
        "optional_a7_a4_random_mask_estimate": {
            "extra_student_attempts": OPTIONAL_A7_A4_RANDMASK_ATTEMPTS,
            "pure_compute_hours_range": [round(opt_low_h, 2), round(opt_high_h, 2)],
            "with_15pct_buffer_hours_range": [round(opt_low_h * 1.15, 2), round(opt_high_h * 1.15, 2)],
            "note": "Only run if idle 8-GPU window is available without delaying Stage 2.",
        },
    }

    if not echo_established:
        result["verification_status"] = "STOP_ECHO_NOT_ESTABLISHED"
        result["comparisons"] = {}
        return result

    comparisons: dict[str, Any] = {}
    for line_name, mkey in (("tiered_hw", "wnorm_g_over_w"), ("eduardo_hw", "author_transfer_g")):
        w_vs_e = compare_two_arms(
            arm_records["T5_WORKED"], arm_records["ECHO"],
            metric_key=mkey, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed,
        )
        w_vs_n = compare_two_arms(
            arm_records["T5_WORKED"], arm_records["T5_NONE"],
            metric_key=mkey, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed,
        )
        e_vs_n = compare_two_arms(
            arm_records["ECHO"], arm_records["T5_NONE"],
            metric_key=mkey, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed,
        )

        # Additivity check on 3-way common valid slots
        s_w = _valid_slots(arm_records["T5_WORKED"], mkey)
        s_e = _valid_slots(arm_records["ECHO"], mkey)
        s_n = _valid_slots(arm_records["T5_NONE"], mkey)
        common_3way = s_w & s_e & s_n
        pairwise_slots_equal_3way = (
            len(s_w & s_e) == len(common_3way)
            and len(s_w & s_n) == len(common_3way)
            and len(s_e & s_n) == len(common_3way)
        )

        if pairwise_slots_equal_3way:
            d_we = w_vs_e["diff"]["mean"]
            d_wn = w_vs_n["diff"]["mean"]
            d_en = e_vs_n["diff"]["mean"]
        else:
            c_we = compare_two_arms(
                _filter_to_slots(arm_records["T5_WORKED"], common_3way),
                _filter_to_slots(arm_records["ECHO"], common_3way),
                metric_key=mkey, alpha=STANDARD_ALPHA, n_boot=1, seed=seed,
            )
            c_wn = compare_two_arms(
                _filter_to_slots(arm_records["T5_WORKED"], common_3way),
                _filter_to_slots(arm_records["T5_NONE"], common_3way),
                metric_key=mkey, alpha=STANDARD_ALPHA, n_boot=1, seed=seed,
            )
            c_en = compare_two_arms(
                _filter_to_slots(arm_records["ECHO"], common_3way),
                _filter_to_slots(arm_records["T5_NONE"], common_3way),
                metric_key=mkey, alpha=STANDARD_ALPHA, n_boot=1, seed=seed,
            )
            d_we = c_we["diff"]["mean"]
            d_wn = c_wn["diff"]["mean"]
            d_en = c_en["diff"]["mean"]

        additivity_err = abs((d_wn - d_en) - d_we)
        if additivity_err > 1e-12:
            raise AssertionError(
                f"Additivity check failed on {line_name}: |({d_wn}-{d_en})-{d_we}| = {additivity_err}"
            )

        comparisons[line_name] = {
            "metric_key": mkey,
            "T5_WORKED_minus_ECHO": w_vs_e,
            "T5_WORKED_minus_T5_NONE": w_vs_n,
            "ECHO_minus_T5_NONE": e_vs_n,
            "additivity_check": {
                "passed": True,
                "common_3way_slots": len(common_3way),
                "pairwise_slots_equal_3way": pairwise_slots_equal_3way,
                "abs_error": additivity_err,
            },
        }

    result["verification_status"] = "VERIFIED_OK"
    result["comparisons"] = comparisons
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-070 Stage 1 RQ3b 0-GPU CPU supplement")
    parser.add_argument(
        "--full-dir",
        required=True,
        help="Path to runs/t070_csbsp_supplement_v1/stage1/full",
    )
    parser.add_argument("--out-json", required=True, help="Output aggregate JSON path")
    args = parser.parse_args(argv)

    res = compute_rq3b_supplement(Path(args.full_dir))
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Machine-readable receipt (Worker Rule #13; ZERO text)
    print(f"status: T070_RQ3B_{res['verification_status']}")
    print(f"rc: {0 if res['verification_status'] == 'VERIFIED_OK' else 2}")
    print("calls: 0")
    print("failures: 0")
    print(f"locked_manifest_sha256: {res['locked_manifest_sha256']}")
    print(f"echo_established: {res['echo_established']}")
    print(f"verification_status: {res['verification_status']}")
    for line_name, obj in res.get("comparisons", {}).items():
        we = obj["T5_WORKED_minus_ECHO"]
        wn = obj["T5_WORKED_minus_T5_NONE"]
        en = obj["ECHO_minus_T5_NONE"]
        ac = obj["additivity_check"]
        print(
            f"rq3b_{line_name}_WORKED_minus_ECHO: n_prob={we['slot_stats']['n_problems']} "
            f"slots={we['slot_stats']['n_common_slots']} dropped={we['slot_stats']['n_pairwise_dropped_slots']} "
            f"worked={we['arm_a']['mean']:.4f} echo={we['arm_b']['mean']:.4f} "
            f"diff={we['diff']['mean']:+.4f} ci95=[{we['diff']['ci_low']:+.4f},{we['diff']['ci_high']:+.4f}]"
        )
        print(
            f"rq3b_{line_name}_WORKED_minus_NONE: diff={wn['diff']['mean']:+.4f} "
            f"ci95=[{wn['diff']['ci_low']:+.4f},{wn['diff']['ci_high']:+.4f}]"
        )
        print(
            f"rq3b_{line_name}_ECHO_minus_NONE: diff={en['diff']['mean']:+.4f} "
            f"ci95=[{en['diff']['ci_low']:+.4f},{en['diff']['ci_high']:+.4f}]"
        )
        print(
            f"rq3b_{line_name}_additivity: passed={ac['passed']} common_3way={ac['common_3way_slots']} "
            f"equal_3way={ac['pairwise_slots_equal_3way']} err={ac['abs_error']:.2e}"
        )
    opt = res["optional_a7_a4_random_mask_estimate"]
    print(
        f"opt_a7_a4_randmask_hours: attempts={opt['extra_student_attempts']} "
        f"pure={opt['pure_compute_hours_range']} buffered15={opt['with_15pct_buffer_hours_range']}"
    )
    return 0 if res["verification_status"] == "VERIFIED_OK" else 2


if __name__ == "__main__":
    raise SystemExit(main())
