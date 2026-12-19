"""Pure-CPU (0 GPU) recoverability audit for T-075 v9 Stage 2 dialogue records (Inbox #8 Item 2).

Checks how many saved dialogues can be uniquely inverted from segment-level fields ONLY:
  - V == 1 selfbuilt variant: directly recoverable from `selfbuilt_post_acc`, verified on 1/16 grid.
  - V == 2 selfbuilt variants with distinct pretest counts (n1 != n2): algebraically inverted from
    `selfbuilt_post_acc` (mean) and old v9 `selfbuilt_gw` (weighted by `w_old = 1/(1 - p_pre + 1/16)`),
    verified on 1/16 grid (|16*p - round(16*p)| <= tol and 0 <= round(16*p) <= 16).
  - V == 2 with equal pretest counts (n1 == n2): singular (w1_old == w2_old), unrecoverable.
  - V >= 3 selfbuilt variants: underdetermined, unrecoverable.

Never guesses values, never drops problems, never prints problem/dialogue text.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from training.t075_student_family.specs import T075_RUN_ROOT


def _v9_buggy_weight(n_correct_pre: int, n_scored: int = 16) -> float:
    p = float(n_correct_pre) / float(n_scored)
    return 1.0 / (1.0 - p + (1.0 / float(n_scored)))


def attempt_recover_selfbuilt_variant_posts(
    *,
    variant_pretest_items: Sequence[Mapping[str, Any]],
    old_selfbuilt_post_acc: float,
    old_selfbuilt_gw: float,
    k_denom: int = 16,
    grid_tol: float = 1e-4,
) -> dict[str, Any]:
    """Attempt exact algebraic recovery of per-variant posttest accuracies from v9 segment fields."""
    v_items = sorted(variant_pretest_items, key=lambda x: str(x["variant_id"]))
    v_count = len(v_items)
    if v_count == 0:
        return {"recoverable": False, "reason": "no_variants", "v_count": 0}

    if v_count == 1:
        vid = str(v_items[0]["variant_id"])
        p1 = float(old_selfbuilt_post_acc)
        n1_f = p1 * k_denom
        n1 = int(round(n1_f))
        if abs(n1_f - n1) <= grid_tol and 0 <= n1 <= k_denom:
            return {
                "recoverable": True,
                "reason": "v1_direct",
                "v_count": 1,
                "recovered_posts": {vid: float(n1) / float(k_denom)},
                "recovered_counts": {vid: n1},
            }
        return {"recoverable": False, "reason": "v1_grid_check_failed", "v_count": 1}

    if v_count == 2:
        v1, v2 = v_items[0], v_items[1]
        n_pre1 = int(v1["n_correct_hybrid"])
        n_pre2 = int(v2["n_correct_hybrid"])
        s1 = int(v1.get("n_scored", k_denom))
        s2 = int(v2.get("n_scored", k_denom))
        p_pre1 = float(n_pre1) / float(s1)
        p_pre2 = float(n_pre2) / float(s2)
        w1 = _v9_buggy_weight(n_pre1, s1)
        w2 = _v9_buggy_weight(n_pre2, s2)
        if abs(w1 - w2) < 1e-12:
            return {"recoverable": False, "reason": "v2_equal_pretest_singular", "v_count": 2}

        # System:
        #   p1 + p2 = 2 * old_selfbuilt_post_acc  (= S)
        #   w1*(p1 - p_pre1) + w2*(p2 - p_pre2) = (w1 + w2) * old_selfbuilt_gw
        # => w1*p1 + w2*(S - p1) = (w1 + w2)*old_selfbuilt_gw + w1*p_pre1 + w2*p_pre2
        # => (w1 - w2)*p1 = (w1 + w2)*old_selfbuilt_gw + w1*p_pre1 + w2*p_pre2 - w2*S
        s_sum = 2.0 * float(old_selfbuilt_post_acc)
        rhs = (w1 + w2) * float(old_selfbuilt_gw) + w1 * p_pre1 + w2 * p_pre2 - w2 * s_sum
        p1 = rhs / (w1 - w2)
        p2 = s_sum - p1
        c1_f, c2_f = p1 * k_denom, p2 * k_denom
        c1, c2 = int(round(c1_f)), int(round(c2_f))
        if (
            abs(c1_f - c1) <= grid_tol
            and abs(c2_f - c2) <= grid_tol
            and 0 <= c1 <= k_denom
            and 0 <= c2 <= k_denom
        ):
            return {
                "recoverable": True,
                "reason": "v2_distinct_inverted",
                "v_count": 2,
                "recovered_posts": {
                    str(v1["variant_id"]): float(c1) / float(k_denom),
                    str(v2["variant_id"]): float(c2) / float(k_denom),
                },
                "recovered_counts": {str(v1["variant_id"]): c1, str(v2["variant_id"]): c2},
            }
        return {"recoverable": False, "reason": "v2_grid_check_failed", "v_count": 2}

    return {"recoverable": False, "reason": "v_ge_3_underdetermined", "v_count": v_count}


def audit_student_recoverability(student_dir: Path) -> dict[str, Any]:
    """Audit exact recoverability rate for one student's v9 Stage 2 run directory."""
    pre_path = student_dir / "pretest_ckpt.jsonl"
    tr_files = sorted((student_dir / "transcripts").glob("dialogues_*.jsonl"))
    if not pre_path.is_file():
        raise FileNotFoundError(f"Missing {pre_path}")

    sb_by_problem: dict[str, list[dict[str, Any]]] = {}
    for line in pre_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("line") == "selfbuilt" or r.get("variant_id") != "author_transfer":
            sb_by_problem.setdefault(str(r["source_id"]), []).append(r)

    # Problem-level static breakdown
    prob_reasons: dict[str, int] = {}
    for sid, vlist in sorted(sb_by_problem.items()):
        vc = len(vlist)
        if vc == 1:
            key = "v1_direct"
        elif vc == 2:
            key = "v2_distinct_pretest" if int(vlist[0]["n_correct_hybrid"]) != int(vlist[1]["n_correct_hybrid"]) else "v2_equal_pretest_singular"
        else:
            key = f"v{vc}_underdetermined"
        prob_reasons[key] = prob_reasons.get(key, 0) + 1

    # Dialogue-level actual verification
    total_dlgs = 0
    recoverable_dlgs = 0
    dlg_reasons: dict[str, int] = {}
    for tf in tr_files:
        for line in tf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            total_dlgs += 1
            sid = str(r["source_id"])
            res = attempt_recover_selfbuilt_variant_posts(
                variant_pretest_items=sb_by_problem.get(sid, []),
                old_selfbuilt_post_acc=float(r["selfbuilt_post_acc"]),
                old_selfbuilt_gw=float(r["selfbuilt_gw"]),
            )
            reason = str(res["reason"])
            dlg_reasons[reason] = dlg_reasons.get(reason, 0) + 1
            if res["recoverable"]:
                recoverable_dlgs += 1

    cov = round(float(recoverable_dlgs) / float(total_dlgs), 6) if total_dlgs > 0 else 0.0
    return {
        "n_problems": len(sb_by_problem),
        "problem_breakdown": prob_reasons,
        "total_dialogues": total_dlgs,
        "recoverable_dialogues": recoverable_dlgs,
        "coverage_rate": cov,
        "dialogue_breakdown": dlg_reasons,
        "full_recovery_possible": (total_dlgs > 0 and recoverable_dlgs == total_dlgs),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="T-075 CPU-only v9 Stage 2 recoverability audit")
    parser.add_argument("--run-root", default=T075_RUN_ROOT)
    parser.add_argument("--out-json", default=f"{T075_RUN_ROOT}/stage2_dev100/v9_recoverability_audit.json")
    args = parser.parse_args()

    root = Path(args.run_root)
    report: dict[str, Any] = {}
    for slug in ("mistral_7b_v03", "qwen25_7b"):
        report[slug] = audit_student_recoverability(root / slug / "stage2_dev100")
        r = report[slug]
        print(
            f"recover_{slug}: {r['recoverable_dialogues']}/{r['total_dialogues']} "
            f"({r['coverage_rate']:.4%}) breakdown={json.dumps(r['dialogue_breakdown'], sort_keys=True)}"
        )
    all_full = all(v["full_recovery_possible"] for v in report.values())
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(out_p, 0o600)
    print(f"full_recovery_possible: {all_full}")
    print("status: T075_RECOVER_AUDIT_OK")
    print("rc: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
