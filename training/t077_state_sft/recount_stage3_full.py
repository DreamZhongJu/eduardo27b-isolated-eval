"""T-077 Stage 3 read-only CPU recount & bit-exact audit script (kit v14, Inbox #19).

Strictly read-only, 0 GPU, 0 model calls (never touches vLLM / Qwen4 / test sets):
  1. Verifies every self-built and author transfer item has EXACTLY 16 binary (0/1) attempts
     from persisted ``per_variant_outcomes`` / ``author_per_variant_outcomes`` (no reliance on
     planned counts). Checks exact per-arm totals (11,392 + 6,400 = 17,792) and grand total 35,584.
  2. Recomputes every dialogue's Tiered-HW ``wnorm_g_over_w`` (and ``wnorm_g``, ``wnorm_w``) and
     Eduardo-HW ``author_transfer_g`` via ``training.cs_bsp_t052.eval_dev100_4b.score_dialogue_t051_parity``
     from ``per_variant_outcomes`` + ``pretest_ckpt.jsonl``, asserting ``max_abs_diff <= 1e-12``.
  3. Recomputes paired ``A7 - B3`` point estimates and 95% CIs (10,000 paired problem bootstrap,
     seed=42) from the recomputed dialogue scores and verifies agreement with
     ``stage3_eval_summary.json`` to 6 decimal places.

Prints ``T077_RECOUNT_PASS`` (rc=0) on full pass; prints ``T077_RECOUNT_FAIL`` with failing record
keys and exits 2 on ANY mismatch. Never modifies any persisted data.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t077_state_sft.eval_a7_b3_dev100 import paired_problem_bootstrap

ARMS_T077: tuple[str, str] = ("A7", "B3")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def _build_problems_from_pretest_only(pretest_path: Path) -> dict[str, dict[str, Any]]:
    """Fallback builder from ``pretest_ckpt.jsonl`` alone (used in standalone unit tests)."""
    rows = _load_jsonl(pretest_path)
    sb_by_sid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    au_by_sid: dict[str, dict[str, Any]] = {}
    for r in rows:
        sid = str(r["source_id"])
        vid = str(r["variant_id"])
        ns = int(r.get("n_scored", 16))
        nc = int(r["n_correct_hybrid"])
        p_pre = float(nc) / float(ns) if ns > 0 else 0.0
        entry = {
            "variant_id": vid,
            "problem": str(r.get("problem") or ""),
            "answer": str(r.get("answer") or ""),
            "p_pre": p_pre,
            "n_correct_hybrid": nc,
            "b": float(r.get("b", 0.0)),
            "generation_tier": str(r.get("generation_tier") or ""),
            "pretest_tier": str(r.get("pretest_tier") or ""),
            "gen_tier_3band": str(r.get("gen_tier_3band") or ""),
        }
        if vid == "author_transfer" or str(r.get("line") or "") == "author":
            au_by_sid[sid] = entry
        else:
            sb_by_sid[sid].append(entry)

    out: dict[str, dict[str, Any]] = {}
    for sid in sorted(set(sb_by_sid.keys()) | set(au_by_sid.keys())):
        out[sid] = {
            "source_id": sid,
            "problem": "",
            "answer": "",
            "selfbuilt_variants": sb_by_sid.get(sid, []),
            "author_variant": au_by_sid.get(sid),
        }
    return out


def _load_canonical_problems(
    *,
    base: Optional[Path],
    pretest_path: Path,
) -> dict[str, dict[str, Any]]:
    """Load canonical Dev-100 problem + pretest variant list (read-only, temp cache dir)."""
    if base is None:
        return _build_problems_from_pretest_only(pretest_path)

    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t052.eval_dev100_4b import (
        _seed_t051_author_lookup_cache,
        attach_t051_pretest_strict,
    )
    from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
    from training.t049_test_sw.pretest import load_pretest_ckpt

    pretest_map = load_pretest_ckpt(pretest_path)
    with tempfile.TemporaryDirectory(prefix="t077_recount_ro_") as td:
        td_path = Path(td)
        _seed_t051_author_lookup_cache(base, td_path)
        ds = load_t051_dev100_dataset(
            base=base,
            run_dir=td_path,
            val_parquet=DEFAULT_T026_VAL_PARQUET,
            verify_sha256=True,
        )
        problems, _ = attach_t051_pretest_strict(ds["problems"], pretest_map)
    return {str(p["source_id"]): p for p in problems}


def _validate_outcome_list(outs: Any, expected_k: int) -> tuple[bool, str]:
    if not isinstance(outs, list):
        return False, f"not_a_list({type(outs).__name__})"
    if len(outs) != int(expected_k):
        return False, f"len={len(outs)}!=expected_{expected_k}"
    for x in outs:
        if isinstance(x, bool) or x not in (0, 1):
            return False, f"non_binary_element({x!r})"
    return True, "ok"


def recount_stage3_artifacts(
    *,
    transcripts_path: Path,
    pretest_ckpt_path: Path,
    summary_json_path: Path,
    base: Optional[Path] = None,
    expected_problems: int = 100,
    expected_dlgs_per_problem: int = 4,
    expected_selfbuilt_items_per_arm: int = 178,
    expected_author_items_per_arm: int = 100,
    expected_attempts_per_item: int = 16,
    n_bootstrap: int = 10000,
    seed: int = 42,
    score_tol: float = 1e-12,
    summary_tol: float = 1e-6,
) -> dict[str, Any]:
    """Run full read-only CPU recount on landed Stage 3 artifacts."""
    from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity

    errors: list[str] = []
    failing_keys: list[str] = []

    for label, p in (
        ("transcripts", transcripts_path),
        ("pretest_ckpt", pretest_ckpt_path),
        ("summary_json", summary_json_path),
    ):
        if not p.is_file():
            errors.append(f"missing_input_{label}: {p}")
    if errors:
        return {"ok": False, "errors": errors, "failing_keys": failing_keys}

    records = _load_jsonl(transcripts_path)
    summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
    problems_by_sid = _load_canonical_problems(base=base, pretest_path=pretest_ckpt_path)

    expected_dlgs_per_arm = int(expected_problems) * int(expected_dlgs_per_problem)
    expected_total_dlgs = 2 * expected_dlgs_per_arm
    if len(records) != expected_total_dlgs:
        errors.append(f"total_records={len(records)} != expected={expected_total_dlgs}")

    seen_keys: set[tuple[str, str, int]] = set()
    sb_items_by_arm: dict[str, int] = {a: 0 for a in ARMS_T077}
    sb_attempts_by_arm: dict[str, int] = {a: 0 for a in ARMS_T077}
    au_items_by_arm: dict[str, int] = {a: 0 for a in ARMS_T077}
    au_attempts_by_arm: dict[str, int] = {a: 0 for a in ARMS_T077}
    dlgs_by_arm: dict[str, int] = {a: 0 for a in ARMS_T077}
    calls_by_arm: dict[str, int] = {a: 0 for a in ARMS_T077}
    fails_by_arm: dict[str, int] = {a: 0 for a in ARMS_T077}

    recomp_gw_by_arm_prob: dict[str, dict[str, list[float]]] = {
        a: collections.defaultdict(list) for a in ARMS_T077
    }
    recomp_edu_by_arm_prob: dict[str, dict[str, list[float]]] = {
        a: collections.defaultdict(list) for a in ARMS_T077
    }

    max_abs_diff_gw = 0.0
    max_abs_diff_w = 0.0
    max_abs_diff_g = 0.0
    max_abs_diff_edu = 0.0
    score_mismatches = 0
    attempt_mismatches = 0

    for rec in records:
        arm = str(rec.get("arm_id") or "")
        sid = str(rec.get("source_id") or "")
        d_idx = int(rec.get("dialogue_idx", -1))
        key_str = f"{arm}::{sid}::{d_idx}"
        key_tup = (arm, sid, d_idx)

        if arm not in ARMS_T077:
            errors.append(f"{key_str}: unexpected_arm={arm!r}")
            failing_keys.append(key_str)
            continue
        if key_tup in seen_keys:
            errors.append(f"{key_str}: duplicate_dialogue_key")
            failing_keys.append(key_str)
            continue
        seen_keys.add(key_tup)
        dlgs_by_arm[arm] += 1
        calls_by_arm[arm] += int(rec.get("calls", 0))
        fails_by_arm[arm] += int(rec.get("failures", 0))

        prob = problems_by_sid.get(sid)
        if prob is None:
            errors.append(f"{key_str}: source_id_not_in_pretest")
            failing_keys.append(key_str)
            continue

        # --- 1. Per-item exact 16-attempt recount (self-built) ---
        expected_sb_n = len(prob.get("selfbuilt_variants") or [])
        pvo = rec.get("per_variant_outcomes")
        sb_ok = True
        if not isinstance(pvo, list) or len(pvo) != expected_sb_n or expected_sb_n == 0:
            sb_ok = False
            attempt_mismatches += 1
            errors.append(
                f"{key_str}: selfbuilt per_variant_outcomes count={len(pvo) if isinstance(pvo, list) else None} != expected={expected_sb_n}"
            )
            failing_keys.append(f"{key_str}::selfbuilt")
        else:
            sb_variants_post: list[dict[str, int]] = []
            for v_idx, outs in enumerate(pvo):
                ok_v, reason = _validate_outcome_list(outs, expected_attempts_per_item)
                if not ok_v:
                    sb_ok = False
                    attempt_mismatches += 1
                    errors.append(f"{key_str}::selfbuilt[{v_idx}]: {reason}")
                    failing_keys.append(f"{key_str}::selfbuilt[{v_idx}]")
                else:
                    sb_items_by_arm[arm] += 1
                    sb_attempts_by_arm[arm] += len(outs)
                    sb_variants_post.append({"n_scored": len(outs), "n_correct": int(sum(outs))})

        # --- 2. Per-item exact 16-attempt recount (author) ---
        has_author = prob.get("author_variant") is not None
        apvo = rec.get("author_per_variant_outcomes")
        au_ok = True
        post_auth: Optional[dict[str, Any]] = None
        if has_author:
            if not isinstance(apvo, list) or len(apvo) != 1:
                au_ok = False
                attempt_mismatches += 1
                errors.append(
                    f"{key_str}::author: author_per_variant_outcomes missing/empty/len={len(apvo) if isinstance(apvo, list) else None}"
                )
                failing_keys.append(f"{key_str}::author")
            else:
                ok_a, reason_a = _validate_outcome_list(apvo[0], expected_attempts_per_item)
                if not ok_a:
                    au_ok = False
                    attempt_mismatches += 1
                    errors.append(f"{key_str}::author[0]: {reason_a}")
                    failing_keys.append(f"{key_str}::author[0]")
                else:
                    au_items_by_arm[arm] += 1
                    au_attempts_by_arm[arm] += len(apvo[0])
                    post_auth = {
                        "variants": [{"n_scored": len(apvo[0]), "n_correct": int(sum(apvo[0]))}]
                    }

        if not (sb_ok and au_ok):
            continue

        # --- 3. Per-dialogue score recomputation via score_dialogue_t051_parity ---
        post_sb = {"variants": sb_variants_post}
        recomp = score_dialogue_t051_parity(prob, post_sb, post_auth)

        stored_gw = rec.get("wnorm_g_over_w")
        stored_tiered_gw = rec.get("tiered_gw", stored_gw)
        stored_g = rec.get("wnorm_g")
        stored_w = rec.get("wnorm_w")
        stored_edu_g = rec.get("author_transfer_g")
        stored_edu_alias = rec.get("eduardo_g", stored_edu_g)

        rec_score_err = False
        for lbl, got_v, st_v in (
            ("wnorm_g_over_w", recomp["wnorm_g_over_w"], stored_gw),
            ("tiered_gw", recomp["wnorm_g_over_w"], stored_tiered_gw),
        ):
            if st_v is None or not math.isfinite(float(st_v)):
                rec_score_err = True
                errors.append(f"{key_str}: missing/non-finite {lbl}={st_v!r}")
            else:
                d = abs(float(got_v) - float(st_v))
                if d > max_abs_diff_gw:
                    max_abs_diff_gw = d
                if d > float(score_tol):
                    rec_score_err = True
                    errors.append(f"{key_str}: {lbl} diff={d:.3e} > {score_tol:.1e} (recomp={got_v}, stored={st_v})")

        if stored_g is not None:
            dg = abs(float(recomp["wnorm_g"]) - float(stored_g))
            max_abs_diff_g = max(max_abs_diff_g, dg)
            if dg > float(score_tol):
                rec_score_err = True
                errors.append(f"{key_str}: wnorm_g diff={dg:.3e}")
        if stored_w is not None:
            dw = abs(float(recomp["wnorm_w"]) - float(stored_w))
            max_abs_diff_w = max(max_abs_diff_w, dw)
            if dw > float(score_tol):
                rec_score_err = True
                errors.append(f"{key_str}: wnorm_w diff={dw:.3e}")

        if has_author:
            for lbl, got_v, st_v in (
                ("author_transfer_g", recomp.get("author_transfer_g"), stored_edu_g),
                ("eduardo_g", recomp.get("author_transfer_g"), stored_edu_alias),
            ):
                if got_v is None or st_v is None or not math.isfinite(float(st_v)):
                    rec_score_err = True
                    errors.append(f"{key_str}: missing/non-finite {lbl} (recomp={got_v!r}, stored={st_v!r})")
                else:
                    de = abs(float(got_v) - float(st_v))
                    if de > max_abs_diff_edu:
                        max_abs_diff_edu = de
                    if de > float(score_tol):
                        rec_score_err = True
                        errors.append(f"{key_str}: {lbl} diff={de:.3e} > {score_tol:.1e} (recomp={got_v}, stored={st_v})")

        if rec_score_err:
            score_mismatches += 1
            failing_keys.append(f"{key_str}::score")

        recomp_gw_by_arm_prob[arm][sid].append(float(recomp["wnorm_g_over_w"]))
        recomp_edu_by_arm_prob[arm][sid].append(float(recomp.get("author_transfer_g") or 0.0))

    # --- 4. Verify per-arm & grand attempt totals ---
    exp_sb_items_arm = int(expected_selfbuilt_items_per_arm) * int(expected_dlgs_per_problem)
    exp_sb_att_arm = exp_sb_items_arm * int(expected_attempts_per_item)
    exp_au_items_arm = int(expected_author_items_per_arm) * int(expected_dlgs_per_problem)
    exp_au_att_arm = exp_au_items_arm * int(expected_attempts_per_item)
    exp_grand_att = 2 * (exp_sb_att_arm + exp_au_att_arm)

    for arm in ARMS_T077:
        if dlgs_by_arm[arm] != expected_dlgs_per_arm:
            errors.append(f"{arm}: dialogues={dlgs_by_arm[arm]} != expected={expected_dlgs_per_arm}")
        if sb_items_by_arm[arm] != exp_sb_items_arm:
            errors.append(f"{arm}: selfbuilt_item_dlgs={sb_items_by_arm[arm]} != expected={exp_sb_items_arm}")
        if sb_attempts_by_arm[arm] != exp_sb_att_arm:
            errors.append(f"{arm}: selfbuilt_attempts={sb_attempts_by_arm[arm]} != expected={exp_sb_att_arm}")
        if au_items_by_arm[arm] != exp_au_items_arm:
            errors.append(f"{arm}: author_item_dlgs={au_items_by_arm[arm]} != expected={exp_au_items_arm}")
        if au_attempts_by_arm[arm] != exp_au_att_arm:
            errors.append(f"{arm}: author_attempts={au_attempts_by_arm[arm]} != expected={exp_au_att_arm}")

    grand_total_attempts = sum(sb_attempts_by_arm.values()) + sum(au_attempts_by_arm.values())
    if grand_total_attempts != exp_grand_att:
        errors.append(f"grand_total_attempts={grand_total_attempts} != expected={exp_grand_att}")

    # --- 5. Recompute paired A7 - B3 point estimates & 95% CIs (10,000 draws, seed=42) ---
    common_sids = sorted(
        set(recomp_gw_by_arm_prob["A7"].keys()) & set(recomp_gw_by_arm_prob["B3"].keys())
    )
    if len(common_sids) != int(expected_problems):
        errors.append(f"common_paired_problems={len(common_sids)} != expected={expected_problems}")

    recomputed_contrasts: dict[str, dict[str, float]] = {}
    summary_diffs: dict[str, float] = {}

    if common_sids:
        for metric_key, store in (
            ("tiered_gw", recomp_gw_by_arm_prob),
            ("eduardo_g", recomp_edu_by_arm_prob),
        ):
            p_a7 = {sid: sum(store["A7"][sid]) / len(store["A7"][sid]) for sid in common_sids}
            p_b3 = {sid: sum(store["B3"][sid]) / len(store["B3"][sid]) for sid in common_sids}
            diffs_by_prob = {sid: p_a7[sid] - p_b3[sid] for sid in common_sids}
            boot = paired_problem_bootstrap(diffs_by_prob, n_boot=int(n_bootstrap), seed=int(seed))
            rec_c = {
                "a7_mean": round(sum(p_a7.values()) / len(common_sids), 6),
                "b3_mean": round(sum(p_b3.values()) / len(common_sids), 6),
                "point": round(float(boot["mean"]), 6),
                "ci_low": round(float(boot["ci_low"]), 6),
                "ci_high": round(float(boot["ci_high"]), 6),
                "point_pp": round(float(boot["mean"]) * 100.0, 2),
                "ci_low_pp": round(float(boot["ci_low"]) * 100.0, 2),
                "ci_high_pp": round(float(boot["ci_high"]) * 100.0, 2),
            }
            recomputed_contrasts[f"A7_minus_B3_{metric_key}"] = rec_c

            stored_c = (summary.get("paired_contrasts") or {}).get(f"A7_minus_B3_{metric_key}") or {}
            for fld in ("point", "ci_low", "ci_high"):
                st_val = stored_c.get(fld)
                if st_val is None:
                    errors.append(f"summary.paired_contrasts.A7_minus_B3_{metric_key}.{fld} missing")
                    failing_keys.append(f"summary::A7_minus_B3_{metric_key}::{fld}")
                else:
                    diff_val = abs(round(rec_c[fld], 6) - round(float(st_val), 6))
                    summary_diffs[f"A7_minus_B3_{metric_key}.{fld}"] = diff_val
                    if diff_val > float(summary_tol):
                        errors.append(
                            f"summary mismatch A7_minus_B3_{metric_key}.{fld}: recomp={rec_c[fld]} stored={st_val} diff={diff_val:.3e}"
                        )
                        failing_keys.append(f"summary::A7_minus_B3_{metric_key}::{fld}")

            for arm, mean_key in (("A7", "a7_mean"), ("B3", "b3_mean")):
                st_arm_mean = (((summary.get("arms") or {}).get(arm) or {}).get("outcomes") or {}).get(
                    f"{metric_key}_mean"
                )
                if st_arm_mean is None:
                    errors.append(f"summary.arms.{arm}.outcomes.{metric_key}_mean missing")
                    failing_keys.append(f"summary::{arm}::{metric_key}_mean")
                else:
                    dm = abs(round(rec_c[mean_key], 6) - round(float(st_arm_mean), 6))
                    summary_diffs[f"{arm}.{metric_key}_mean"] = dm
                    if dm > float(summary_tol):
                        errors.append(
                            f"summary mismatch {arm}.{metric_key}_mean: recomp={rec_c[mean_key]} stored={st_arm_mean}"
                        )
                        failing_keys.append(f"summary::{arm}::{metric_key}_mean")

    # Verify calls & failures match summary tech_failure_gate
    by_arm_gate = (summary.get("tech_failure_gate") or {}).get("by_arm") or {}
    for arm in ARMS_T077:
        g = by_arm_gate.get(f"{arm}:eval") or {}
        if int(g.get("calls", -1)) != calls_by_arm[arm]:
            errors.append(f"summary tech_failure_gate {arm} calls={g.get('calls')} != recounted={calls_by_arm[arm]}")
            failing_keys.append(f"summary::{arm}::calls")
        if int(g.get("failures", -1)) != fails_by_arm[arm]:
            errors.append(f"summary tech_failure_gate {arm} failures={g.get('failures')} != recounted={fails_by_arm[arm]}")
            failing_keys.append(f"summary::{arm}::failures")

    ok = len(errors) == 0
    return {
        "ok": ok,
        "status": "T077_RECOUNT_PASS" if ok else "T077_RECOUNT_FAIL",
        "counts": {
            "dialogues_by_arm": dlgs_by_arm,
            "common_paired_problems": len(common_sids),
            "selfbuilt_item_dlgs_by_arm": sb_items_by_arm,
            "selfbuilt_attempts_by_arm": sb_attempts_by_arm,
            "author_item_dlgs_by_arm": au_items_by_arm,
            "author_attempts_by_arm": au_attempts_by_arm,
            "per_arm_total_attempts": {
                a: sb_attempts_by_arm[a] + au_attempts_by_arm[a] for a in ARMS_T077
            },
            "grand_total_attempts": grand_total_attempts,
            "calls_by_arm": calls_by_arm,
            "failures_by_arm": fails_by_arm,
        },
        "score_recomputation": {
            "scorer": "training.cs_bsp_t052.eval_dev100_4b.score_dialogue_t051_parity",
            "tol": float(score_tol),
            "attempt_mismatches": attempt_mismatches,
            "score_mismatches": score_mismatches,
            "max_abs_diff_gw": max_abs_diff_gw,
            "max_abs_diff_g": max_abs_diff_g,
            "max_abs_diff_w": max_abs_diff_w,
            "max_abs_diff_eduardo_g": max_abs_diff_edu,
        },
        "bootstrap_recomputation": {
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
            "summary_tol": float(summary_tol),
            "recomputed_contrasts": recomputed_contrasts,
            "max_summary_abs_diff": max(summary_diffs.values()) if summary_diffs else 0.0,
            "summary_diffs": summary_diffs,
        },
        "n_errors": len(errors),
        "failing_keys": failing_keys[:50],
        "errors": errors[:50],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="T-077 Stage 3 read-only CPU recount (per-item 16 attempts + score parity + paired bootstrap)"
    )
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--pretest-ckpt", required=True)
    ap.add_argument("--summary-json", required=True)
    ap.add_argument("--base", default="", help="Optional Pro 5000 base path for canonical Dev-100 dataset loader")
    ap.add_argument("--expected-problems", type=int, default=100)
    ap.add_argument("--expected-dlgs-per-problem", type=int, default=4)
    ap.add_argument("--expected-selfbuilt-items-per-arm", type=int, default=178)
    ap.add_argument("--expected-author-items-per-arm", type=int, default=100)
    ap.add_argument("--expected-attempts-per-item", type=int, default=16)
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    res = recount_stage3_artifacts(
        transcripts_path=Path(args.transcripts),
        pretest_ckpt_path=Path(args.pretest_ckpt),
        summary_json_path=Path(args.summary_json),
        base=Path(args.base) if args.base else None,
        expected_problems=args.expected_problems,
        expected_dlgs_per_problem=args.expected_dlgs_per_problem,
        expected_selfbuilt_items_per_arm=args.expected_selfbuilt_items_per_arm,
        expected_author_items_per_arm=args.expected_author_items_per_arm,
        expected_attempts_per_item=args.expected_attempts_per_item,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print(res["status"])
    print(f"rc: {0 if res['ok'] else 2}")
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
