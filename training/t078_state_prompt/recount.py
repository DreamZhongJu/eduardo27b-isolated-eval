"""Read-only CPU recount and integrity verifier for T-078 transcripts and summaries (T-077 audited pattern).

Independently re-verifies from raw JSONL files:
  1. Exact slot closure (problems x 6 arms x rollouts_per_problem), zero duplicates/missing.
  2. Every single homework item (Tiered-HW `sb::*` AND Eduardo-HW `auth::*`) has EXACTLY 16 valid
     non-tech-failed boolean outcomes (indices 0..15). Rejects 15 attempts (`rc=2`).
  3. Author line present and complete on every dialogue. Rejects missing/empty author line (`rc=2`).
  4. Exact per-dialogue `tiered_gw` and `eduardo_g` match recomputation via `score_dialogue_t051_parity`
     (within 1e-9). Rejects tampered single-dialogue score (`rc=2`).
  5. Exact summary JSON paired bootstrap point estimates and 95% CIs match recomputation (within 1e-4 pp).
     Rejects tampered summary (`rc=2`).
  6. `t078_B2` actual memory injection == 0 on every dialogue.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t078_state_prompt.arm_configs import T078_ALL_ARMS, assert_no_forbidden_t078_path
from training.t078_state_prompt.memory_and_rollout import (
    build_expected_hw_keys_for_problem,
    compute_scores_from_posttest_samples,
    get_problem_key,
)
from training.t078_state_prompt.stats import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    T078_METRIC_KEYS,
    compute_t078_paired_bootstrap,
)


def recount_t078_artifacts(
    *,
    transcripts_path: Path,
    problems_manifest: Sequence[Mapping[str, Any]],
    summary_json_path: Optional[Path] = None,
    expected_arms: Sequence[str] = T078_ALL_ARMS,
    rollouts_per_problem: int = 4,
    k_samples: int = 16,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Read-only recount of T-078 transcripts JSONL + optional summary JSON.

    Returns `{"ok": bool, "rc": 0|2, "failing_keys": [...], "counts": {...}, "recomputed_bootstrap": {...}}`.
    """
    assert_no_forbidden_t078_path(transcripts_path)
    if summary_json_path is not None:
        assert_no_forbidden_t078_path(summary_json_path)

    failing_keys: list[str] = []
    probs_by_id: dict[str, dict[str, Any]] = {}
    for p in problems_manifest:
        p_norm = dict(p)
        p_norm["selfbuilt_variants"] = [
            {"problem": "", "answer": "", **dict(v)} for v in (p.get("selfbuilt_variants") or [])
        ]
        if isinstance(p.get("author_variant"), Mapping):
            p_norm["author_variant"] = {"problem": "", "answer": "", **dict(p["author_variant"])}
        probs_by_id[get_problem_key(p_norm)] = p_norm
    expected_hw_by_pid = {
        pid: build_expected_hw_keys_for_problem(p) for pid, p in probs_by_id.items()
    }

    records: list[dict[str, Any]] = []
    if not transcripts_path.is_file():
        return {
            "ok": False,
            "rc": 2,
            "failing_keys": [f"missing_file::{transcripts_path}"],
            "counts": {},
            "recomputed_bootstrap": {},
        }

    for line_no, raw_line in enumerate(transcripts_path.read_text(encoding="utf-8").splitlines(), start=1):
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        records.append(json.loads(raw_line))

    expected_slots = {
        (pid, str(arm), int(ridx))
        for pid in probs_by_id
        for arm in expected_arms
        for ridx in range(int(rollouts_per_problem))
    }
    seen_slots: set[tuple[str, str, int]] = set()
    sb_attempts_ok = 0
    auth_attempts_ok = 0

    for rec in records:
        pid = str(rec.get("source_id") or rec.get("problem_id") or "")
        arm = str(rec.get("arm_id", ""))
        ridx = int(rec.get("rollout_idx", -1))
        slot = (pid, arm, ridx)
        base_key = f"{arm}::{pid}::{ridx}"

        if slot in seen_slots:
            failing_keys.append(f"{base_key}::duplicate_slot")
        seen_slots.add(slot)
        if slot not in expected_slots:
            failing_keys.append(f"{base_key}::unexpected_slot")
            continue

        # B2 zero injection check
        mt = rec.get("memory_telemetry") or {}
        if arm == "t078_B2" and int(mt.get("turn2plus_actual_injected_turns", 0)) != 0:
            failing_keys.append(f"{base_key}::b2_nonzero_injection")

        pt = rec.get("posttest_samples")
        exp_hks = expected_hw_by_pid[pid]
        if not isinstance(pt, Mapping):
            failing_keys.append(f"{base_key}::missing_posttest")
            continue

        # Author line check
        exp_auth_keys = [k for k in exp_hks if k.startswith("auth::")]
        if exp_auth_keys:
            missing_auth = [k for k in exp_auth_keys if k not in pt or not isinstance(pt.get(k), list) or len(pt[k]) == 0]
            if missing_auth:
                failing_keys.append(f"{base_key}::author")

        # Per-item exact 16-attempt check
        for hk in exp_hks:
            items = pt.get(hk)
            if not isinstance(items, list) or len(items) != int(k_samples):
                failing_keys.append(f"{base_key}::{hk}")
                continue
            sidxs = set()
            item_ok = True
            for x in items:
                if not isinstance(x, Mapping) or bool(x.get("tech_failed", False)) or not isinstance(x.get("correct"), bool):
                    item_ok = False
                    break
                sidxs.add(int(x.get("sample_idx", -1)))
            if (not item_ok) or (sidxs != set(range(int(k_samples)))):
                failing_keys.append(f"{base_key}::{hk}")
            else:
                if hk.startswith("sb::"):
                    sb_attempts_ok += int(k_samples)
                elif hk.startswith("auth::"):
                    auth_attempts_ok += int(k_samples)

        # Recompute G/W and Eduardo-G strictly via score_dialogue_t051_parity
        recomp = compute_scores_from_posttest_samples(probs_by_id[pid], pt, k_samples=k_samples)
        if not recomp["all_posttest_complete"]:
            failing_keys.append(f"{base_key}::incomplete_score")
        else:
            for mk in ("tiered_gw", "eduardo_g"):
                exp_v = recomp.get(mk)
                got_v = rec.get(mk)
                if exp_v is None and got_v is None:
                    continue
                if exp_v is None or got_v is None or abs(float(got_v) - float(exp_v)) > 1e-9:
                    failing_keys.append(f"{base_key}::score")
                    break

    for missing in sorted(expected_slots - seen_slots):
        failing_keys.append(f"{missing[1]}::{missing[0]}::{missing[2]}::missing_slot")

    recomp_boot: dict[str, Any] = {}
    if not failing_keys:
        for mk in T078_METRIC_KEYS:
            recomp_boot[mk] = compute_t078_paired_bootstrap(
                records, metric_key=mk, arms=expected_arms, n_draws=n_draws, seed=seed
            )

    if summary_json_path is not None and summary_json_path.is_file() and not failing_keys:
        summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
        saved_boot = summary.get("paired_bootstrap") or {}
        for mk in ("tiered_gw", "eduardo_g"):
            exp_comps = {c["label"]: c for c in (recomp_boot.get(mk, {}).get("comparisons") or [])}
            got_comps = {c["label"]: c for c in (saved_boot.get(mk, {}).get("comparisons") or [])}
            if set(exp_comps.keys()) != set(got_comps.keys()):
                failing_keys.append(f"summary::{mk}::comparisons_keys_mismatch")
                continue
            for lbl, ec in exp_comps.items():
                gc = got_comps[lbl]
                for field in ("point_pp", "ci95_low_pp", "ci95_high_pp"):
                    if abs(float(gc.get(field, 9999.0)) - float(ec[field])) > 1e-4:
                        failing_keys.append(f"summary::{mk}::{lbl}::{field}")

    dedup_failing = list(dict.fromkeys(failing_keys))
    ok = len(dedup_failing) == 0
    return {
        "ok": ok,
        "rc": 0 if ok else 2,
        "failing_keys": dedup_failing,
        "counts": {
            "expected_slots": len(expected_slots),
            "observed_records": len(records),
            "sb_attempts_ok": sb_attempts_ok,
            "auth_attempts_ok": auth_attempts_ok,
            "total_attempts_ok": sb_attempts_ok + auth_attempts_ok,
        },
        "recomputed_bootstrap": recomp_boot,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-078 read-only CPU recount & audit verifier")
    parser.add_argument("--transcripts", required=True)
    parser.add_argument("--problems-manifest", required=True)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--rollouts-per-problem", type=int, default=4)
    parser.add_argument("--k-samples", type=int, default=16)
    parser.add_argument("--bootstrap-draws", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)

    manifest = json.loads(Path(args.problems_manifest).read_text(encoding="utf-8"))
    problems = manifest["problems"] if isinstance(manifest, Mapping) and "problems" in manifest else manifest
    res = recount_t078_artifacts(
        transcripts_path=Path(args.transcripts),
        problems_manifest=problems,
        summary_json_path=Path(args.summary_json) if args.summary_json else None,
        rollouts_per_problem=int(args.rollouts_per_problem),
        k_samples=int(args.k_samples),
        n_draws=int(args.bootstrap_draws),
        seed=int(args.bootstrap_seed),
    )
    print(json.dumps({k: v for k, v in res.items() if k != "recomputed_bootstrap"}, indent=2, ensure_ascii=False))
    print(f"status: {'PASS' if res['ok'] else 'FAIL'}")
    print(f"rc: {res['rc']}")
    print(f"failing_keys_count: {len(res['failing_keys'])}")
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
