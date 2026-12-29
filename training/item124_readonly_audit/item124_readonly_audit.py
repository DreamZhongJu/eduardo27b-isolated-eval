#!/usr/bin/env python3
"""Item 124 read-only CPU-only audit & supplementary summary script for Pro 5000.

Strictly read-only (never writes/modifies any data file; never touches GPU;
never computes md5/sha256; never prints problem statements, answers, dialogue
text, or secrets).

Covers four checks:
  1. T-080 stage2_test/: inspect schema & compute WITHIN-STUDENT plain post-test
     accuracy and plain accuracy gain diffs (A7 - A4, A7 - A1) with 95% paired
     problem bootstrap CIs (10,000 draws, seed=42). Never subtracts across students.
  2. T-070 stage2/transcripts/: inspect all 7 JSONL schemas first; only compute
     7-arm plain accuracy, paired diffs, and 95% CIs if per-homework counts exist.
     Otherwise STOP and report exact keys found (no back-calculation from G/W).
  3. T-056 full/transcripts/test500_eval.jsonl: apply unmodified T-070 Stage 0
     provenance.analyze_dialogue_provenance() to compute per-arm "tutor-first"
     ratios on Test-500 (requires problem text map from t021_bundle/author parquet
     to exclude problem-given numbers; stops if missing).
  4. Memo Section 6 (T-070 Stage 1 Dev-100): split ECHO - T5_WORKED (and vs T5_NONE)
     across easy / moderate / hard homework tiers using persisted tier_gw_groups
     (or stops if missing; no back-calculation). Also checks overall ECHO - T5_WORKED.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import zipfile
from typing import Any, Callable, Mapping, Optional, Sequence

DEFAULT_BASE = "/data/users/zhujie/bzhang/a_group_pro5000"
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 42
T080_STUDENTS = ("mistral_7b_v03", "qwen25_7b")
T080_TEACHERS = ("A7", "A4", "A1")
T070_STAGE2_ARMS = ("A1", "A2", "A3", "A4", "A5", "A6", "A7")
T070_STAGE1_RQ3B_ARMS = ("ECHO", "T5_WORKED", "T5_NONE")
PRETEST_TIER_ORDER = ("easy", "moderate", "hard")
GEN_TIER_ORDER = ("easier", "nearby", "paper_transfer", "harder")


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Empty bootstrap sample")
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _bootstrap_values(
    vals_by_problem: Mapping[str, float],
    *,
    alpha: float = 0.05,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    pids = sorted(vals_by_problem.keys())
    n = len(pids)
    if n == 0:
        return {"n_problems": 0, "mean": None, "ci_low": None, "ci_high": None}
    vals = [float(vals_by_problem[pid]) for pid in pids]
    mean_obs = sum(vals) / float(n)
    rng = random.Random(int(seed))
    boot: list[float] = []
    for _ in range(int(n_draws)):
        s = 0.0
        for _i in range(n):
            s += vals[rng.randrange(n)]
        boot.append(s / float(n))
    boot.sort()
    return {
        "n_problems": n,
        "mean": mean_obs,
        "ci_low": _percentile(boot, alpha / 2.0),
        "ci_high": _percentile(boot, 1.0 - alpha / 2.0),
    }


def _paired_problem_bootstrap_t075(
    arm_a_by_problem: Mapping[str, Sequence[float]],
    arm_b_by_problem: Mapping[str, Sequence[float]],
    *,
    expected_slots_per_problem: Optional[int] = 4,
    n_resamples: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Exact replica of T-075 stats.paired_problem_bootstrap (within-problem mean, 10k, seed=42)."""
    if not arm_a_by_problem or set(arm_a_by_problem.keys()) != set(arm_b_by_problem.keys()):
        raise ValueError("Unpaired problem sets between arm A and arm B")
    pids = sorted(arm_a_by_problem.keys())
    diffs: list[float] = []
    mean_a_list: list[float] = []
    mean_b_list: list[float] = []
    for pid in pids:
        va = [float(x) for x in arm_a_by_problem[pid]]
        vb = [float(x) for x in arm_b_by_problem[pid]]
        if not va or not vb:
            raise ValueError(f"Empty dialogue list for problem {pid}")
        if expected_slots_per_problem is not None:
            if len(va) != expected_slots_per_problem or len(vb) != expected_slots_per_problem:
                raise ValueError(
                    f"Slot count mismatch for problem {pid}: ({len(va)}, {len(vb)}) vs {expected_slots_per_problem}"
                )
        ma = sum(va) / float(len(va))
        mb = sum(vb) / float(len(vb))
        mean_a_list.append(ma)
        mean_b_list.append(mb)
        diffs.append(ma - mb)
    n_p = len(pids)
    point = sum(diffs) / float(n_p)
    rng = random.Random(int(seed))
    boot: list[float] = []
    for _ in range(int(n_resamples)):
        s = 0.0
        for _i in range(n_p):
            s += diffs[rng.randrange(n_p)]
        boot.append(s / float(n_p))
    boot.sort()
    return {
        "n_problems": n_p,
        "mean_a_pct": round(100.0 * (sum(mean_a_list) / float(n_p)), 4),
        "mean_b_pct": round(100.0 * (sum(mean_b_list) / float(n_p)), 4),
        "diff_pp": round(100.0 * point, 4),
        "ci_low_pp": round(100.0 * _percentile(boot, 0.025), 4),
        "ci_high_pp": round(100.0 * _percentile(boot, 0.975), 4),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def _compare_slot_records_t070(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    *,
    metric_fn: Callable[[Mapping[str, Any]], Optional[float]],
    alpha: float = 0.05,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Exact replica of T-070 stats.compare_two_arms pairing on (source_id, dialogue_idx)."""
    map_a: dict[tuple[str, int], float] = {}
    map_b: dict[tuple[str, int], float] = {}
    for r in records_a:
        if r.get("tech_failed", False):
            continue
        v = metric_fn(r)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        map_a[(str(r["source_id"]), int(r["dialogue_idx"]))] = float(v)
    for r in records_b:
        if r.get("tech_failed", False):
            continue
        v = metric_fn(r)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        map_b[(str(r["source_id"]), int(r["dialogue_idx"]))] = float(v)

    all_slots = set(map_a.keys()) | set(map_b.keys())
    common_slots = sorted(set(map_a.keys()) & set(map_b.keys()))
    by_prob_a: dict[str, list[float]] = defaultdict(list)
    by_prob_b: dict[str, list[float]] = defaultdict(list)
    for sid, didx in common_slots:
        by_prob_a[sid].append(map_a[(sid, didx)])
        by_prob_b[sid].append(map_b[(sid, didx)])

    mean_a: dict[str, float] = {}
    mean_b: dict[str, float] = {}
    diff: dict[str, float] = {}
    for sid in sorted(by_prob_a.keys()):
        ma = sum(by_prob_a[sid]) / float(len(by_prob_a[sid]))
        mb = sum(by_prob_b[sid]) / float(len(by_prob_b[sid]))
        mean_a[sid] = ma
        mean_b[sid] = mb
        diff[sid] = ma - mb

    ba = _bootstrap_values(mean_a, alpha=alpha, n_draws=n_draws, seed=seed)
    bb = _bootstrap_values(mean_b, alpha=alpha, n_draws=n_draws, seed=seed)
    bd = _bootstrap_values(diff, alpha=alpha, n_draws=n_draws, seed=seed)

    def _pp(x: Optional[float]) -> Optional[float]:
        return round(100.0 * x, 4) if x is not None else None

    return {
        "n_slots_a": len(map_a),
        "n_slots_b": len(map_b),
        "n_common_slots": len(common_slots),
        "n_pairwise_dropped_slots": len(all_slots) - len(common_slots),
        "n_problems": bd["n_problems"],
        "mean_a_pp": _pp(ba["mean"]),
        "ci_a_low_pp": _pp(ba["ci_low"]),
        "ci_a_high_pp": _pp(ba["ci_high"]),
        "mean_b_pp": _pp(bb["mean"]),
        "ci_b_low_pp": _pp(bb["ci_low"]),
        "ci_b_high_pp": _pp(bb["ci_high"]),
        "diff_pp": _pp(bd["mean"]),
        "ci_diff_low_pp": _pp(bd["ci_low"]),
        "ci_diff_high_pp": _pp(bd["ci_high"]),
    }


def _file_info(path: Path) -> dict[str, Any]:
    exists = path.is_file()
    return {
        "path": str(path),
        "exists": exists,
        "bytes": int(path.stat().st_size) if exists else 0,
    }


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            yield json.loads(s)


def _is_valid_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and not math.isnan(float(x))


# ---------------------------------------------------------------------------
# Item 1: T-080 within-student plain post-test accuracy & gain diffs
# ---------------------------------------------------------------------------

def audit_item1_t080(
    stage2_dir: Path,
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "item": "1_T080_within_student_plain_accuracy",
        "dir": str(stage2_dir),
        "dir_exists": stage2_dir.is_dir(),
        "students": {},
        "totals": {
            "dialogues": 0,
            "per_variant_posttest_entries": 0,
        },
        "cross_student_subtraction_performed": False,
    }
    if not stage2_dir.is_dir():
        out["status"] = "STOP_MISSING_DIR"
        return out

    all_ok = True
    for slug in T080_STUDENTS:
        sdir = stage2_dir / slug
        pre_path = sdir / "pretest/pretest_ckpt.jsonl"
        mf_path = sdir / "pretest/expected_manifest.json"
        b1_path = sdir / "batch_a7_a4/dialogues.jsonl"
        b2_path = sdir / "batch_a1/dialogues.jsonl"
        files_meta = {
            "expected_manifest": _file_info(mf_path),
            "pretest_ckpt": _file_info(pre_path),
            "batch_a7_a4": _file_info(b1_path),
            "batch_a1": _file_info(b2_path),
        }
        st_out: dict[str, Any] = {"files": files_meta}
        if not (pre_path.is_file() and b1_path.is_file() and b2_path.is_file()):
            st_out["status"] = "STOP_MISSING_FILE"
            out["students"][slug] = st_out
            all_ok = False
            continue

        # Pretest schema & map
        pre_keys: set[str] = set()
        pre_map: dict[tuple[str, str], float] = {}
        sb_pre_all: list[float] = []
        sb_pre_by_prob: dict[str, list[float]] = defaultdict(list)
        au_pre_by_prob: dict[str, list[float]] = defaultdict(list)
        n_pre_rows = 0
        pre_missing_fields = 0
        dup_pretest_rows = 0
        for r in _iter_jsonl(pre_path):
            n_pre_rows += 1
            pre_keys.update(r.keys())
            if not all(k in r for k in ("source_id", "variant_id", "n_correct_hybrid", "n_scored")):
                pre_missing_fields += 1
                continue
            ns = int(r["n_scored"])
            if ns <= 0:
                pre_missing_fields += 1
                continue
            p_pre = float(r["n_correct_hybrid"]) / float(ns)
            sid = str(r["source_id"])
            vid = str(r["variant_id"])
            if (sid, vid) in pre_map:
                dup_pretest_rows += 1
                continue
            pre_map[(sid, vid)] = p_pre
            if vid == "author_transfer":
                au_pre_by_prob[sid].append(p_pre)
            else:
                sb_pre_all.append(p_pre)
                sb_pre_by_prob[sid].append(p_pre)

        # Dialogues schema & per-variant extraction
        dlg_keys: set[str] = set()
        pv_keys: set[str] = set()
        sb_post: dict[str, dict[str, list[float]]] = {t: defaultdict(list) for t in T080_TEACHERS}
        sb_gain_calc: dict[str, dict[str, list[float]]] = {t: defaultdict(list) for t in T080_TEACHERS}
        sb_gain_stored: dict[str, dict[str, list[float]]] = {t: defaultdict(list) for t in T080_TEACHERS}
        au_post: dict[str, dict[str, list[float]]] = {t: defaultdict(list) for t in T080_TEACHERS}
        au_gain_calc: dict[str, dict[str, list[float]]] = {t: defaultdict(list) for t in T080_TEACHERS}
        au_gain_stored: dict[str, dict[str, list[float]]] = {t: defaultdict(list) for t in T080_TEACHERS}
        teacher_counts: Counter[str] = Counter()
        n_dlg = 0
        n_pv_entries = 0
        dlg_missing_fields = 0
        pv_missing_fields = 0
        missing_pretest_join = 0
        duplicate_slots = 0
        seen_slots: set[tuple[str, str, int]] = set()
        n_scored_values: set[int] = set()
        max_sb_gain_abs_err = 0.0
        max_au_gain_abs_err = 0.0

        for dpath in (b1_path, b2_path):
            for r in _iter_jsonl(dpath):
                n_dlg += 1
                dlg_keys.update(r.keys())
                if not all(k in r for k in ("teacher_id", "source_id", "slot_idx", "per_variant_posttest")):
                    dlg_missing_fields += 1
                    continue
                tid = str(r["teacher_id"])
                sid = str(r["source_id"])
                slot_idx = int(r["slot_idx"])
                skey = (tid, sid, slot_idx)
                if skey in seen_slots:
                    duplicate_slots += 1
                    continue
                seen_slots.add(skey)
                pv = r.get("per_variant_posttest")
                if not isinstance(pv, dict):
                    dlg_missing_fields += 1
                    continue
                teacher_counts[tid] += 1
                if tid not in T080_TEACHERS:
                    continue

                sb_p_vals: list[float] = []
                sb_pre_vals: list[float] = []
                au_p_val: Optional[float] = None
                au_pre_val: Optional[float] = None
                for vid, vrec in pv.items():
                    n_pv_entries += 1
                    if isinstance(vrec, dict):
                        pv_keys.update(vrec.keys())
                    if not isinstance(vrec, dict) or "n_correct" not in vrec or "n_scored" not in vrec:
                        pv_missing_fields += 1
                        continue
                    ns = int(vrec["n_scored"])
                    if ns <= 0:
                        pv_missing_fields += 1
                        continue
                    n_scored_values.add(ns)
                    p_post = float(vrec["n_correct"]) / float(ns)
                    vkey = (sid, str(vid))
                    if vkey not in pre_map:
                        missing_pretest_join += 1
                        p_pre_v: Optional[float] = None
                    else:
                        p_pre_v = pre_map[vkey]
                    if str(vid) == "author_transfer":
                        au_p_val = p_post
                        au_pre_val = p_pre_v
                    else:
                        sb_p_vals.append(p_post)
                        if p_pre_v is not None:
                            sb_pre_vals.append(p_pre_v)

                if sb_p_vals:
                    p_sb_post = sum(sb_p_vals) / float(len(sb_p_vals))
                    sb_post[tid][sid].append(p_sb_post)
                    if len(sb_pre_vals) == len(sb_p_vals):
                        p_sb_pre = sum(sb_pre_vals) / float(len(sb_pre_vals))
                        g_calc = p_sb_post - p_sb_pre
                        sb_gain_calc[tid][sid].append(g_calc)
                        if _is_valid_num(r.get("selfbuilt_raw_gain")):
                            g_st = float(r["selfbuilt_raw_gain"])
                            sb_gain_stored[tid][sid].append(g_st)
                            max_sb_gain_abs_err = max(max_sb_gain_abs_err, abs(g_calc - g_st))

                if au_p_val is not None:
                    au_post[tid][sid].append(au_p_val)
                    if au_pre_val is not None:
                        g_calc = au_p_val - au_pre_val
                        au_gain_calc[tid][sid].append(g_calc)
                        if _is_valid_num(r.get("author_g")):
                            g_st = float(r["author_g"])
                            au_gain_stored[tid][sid].append(g_st)
                            max_au_gain_abs_err = max(max_au_gain_abs_err, abs(g_calc - g_st))

        out["totals"]["dialogues"] += n_dlg
        out["totals"]["per_variant_posttest_entries"] += n_pv_entries

        st_out["schema"] = {
            "pretest_rows": n_pre_rows,
            "pretest_keys": sorted(pre_keys),
            "pretest_missing_fields_rows": pre_missing_fields,
            "duplicate_pretest_rows": dup_pretest_rows,
            "dialogue_rows": n_dlg,
            "dialogue_keys": sorted(dlg_keys),
            "dialogue_missing_fields_rows": dlg_missing_fields,
            "per_variant_posttest_entries": n_pv_entries,
            "per_variant_posttest_keys": sorted(pv_keys),
            "per_variant_missing_fields_entries": pv_missing_fields,
            "missing_pretest_join": missing_pretest_join,
            "duplicate_slots": duplicate_slots,
            "n_scored_values": sorted(n_scored_values),
            "teacher_dialogue_counts": dict(sorted(teacher_counts.items())),
        }

        if (
            dlg_missing_fields > 0
            or pv_missing_fields > 0
            or pre_missing_fields > 0
            or dup_pretest_rows > 0
            or missing_pretest_join > 0
            or duplicate_slots > 0
        ):
            if dup_pretest_rows > 0:
                st_out["status"] = "STOP_DUPLICATE_PRETEST_ROWS"
            elif duplicate_slots > 0:
                st_out["status"] = "STOP_DUPLICATE_SLOTS"
            else:
                st_out["status"] = "STOP_MISSING_FIELDS"
            out["students"][slug] = st_out
            all_ok = False
            continue

        # Detect uniform slot count per problem
        sb_slot_counts = {
            len(vs) for t in T080_TEACHERS for vs in sb_post[t].values()
        }
        au_slot_counts = {
            len(vs) for t in T080_TEACHERS for vs in au_post[t].values()
        }
        sb_exp_slots = next(iter(sb_slot_counts)) if len(sb_slot_counts) == 1 else None
        au_exp_slots = next(iter(au_slot_counts)) if len(au_slot_counts) == 1 else None

        comparisons: dict[str, Any] = {}
        try:
            for pair_name, a_id, b_id, note in (
                ("A7_minus_A4", "A7", "A4", "same_batch_primary"),
                ("A7_minus_A1", "A7", "A1", "cross_batch_reference"),
            ):
                sb_post_res = _paired_problem_bootstrap_t075(
                    sb_post[a_id], sb_post[b_id],
                    expected_slots_per_problem=sb_exp_slots,
                    n_resamples=n_draws, seed=seed,
                )
                sb_gain_res = _paired_problem_bootstrap_t075(
                    sb_gain_calc[a_id], sb_gain_calc[b_id],
                    expected_slots_per_problem=sb_exp_slots,
                    n_resamples=n_draws, seed=seed,
                )
                au_post_res = _paired_problem_bootstrap_t075(
                    au_post[a_id], au_post[b_id],
                    expected_slots_per_problem=au_exp_slots,
                    n_resamples=n_draws, seed=seed,
                )
                au_gain_res = _paired_problem_bootstrap_t075(
                    au_gain_calc[a_id], au_gain_calc[b_id],
                    expected_slots_per_problem=au_exp_slots,
                    n_resamples=n_draws, seed=seed,
                )
                comparisons[pair_name] = {
                    "batch_note": note,
                    "selfbuilt_plain_post_acc": sb_post_res,
                    "selfbuilt_plain_gain": sb_gain_res,
                    "author_plain_post_acc": au_post_res,
                    "author_plain_gain_g": au_gain_res,
                    "selfbuilt_post_vs_gain_diff_abs_err_pp": round(
                        abs(sb_post_res["diff_pp"] - sb_gain_res["diff_pp"]), 6
                    ),
                    "author_post_vs_gain_diff_abs_err_pp": round(
                        abs(au_post_res["diff_pp"] - au_gain_res["diff_pp"]), 6
                    ),
                }
        except ValueError as exc:
            st_out["status"] = "STOP_PAIRING_ERROR"
            st_out["error"] = str(exc)
            out["students"][slug] = st_out
            all_ok = False
            continue

        st_out["pretest_summary"] = {
            "selfbuilt_by_variant_pct": round(100.0 * sum(sb_pre_all) / max(1, len(sb_pre_all)), 4),
            "selfbuilt_by_problem_pct": round(
                100.0 * sum(sum(v) / len(v) for v in sb_pre_by_prob.values()) / max(1, len(sb_pre_by_prob)), 4
            ),
            "author_by_problem_pct": round(
                100.0 * sum(sum(v) / len(v) for v in au_pre_by_prob.values()) / max(1, len(au_pre_by_prob)), 4
            ),
            "n_selfbuilt_variants": len(sb_pre_all),
            "n_selfbuilt_problems": len(sb_pre_by_prob),
            "n_author_problems": len(au_pre_by_prob),
        }
        st_out["per_arm_plain_means"] = {
            tid: {
                "selfbuilt_post_pct": round(
                    100.0 * sum(sum(v) / len(v) for v in sb_post[tid].values()) / max(1, len(sb_post[tid])), 4
                ),
                "selfbuilt_gain_pp": round(
                    100.0 * sum(sum(v) / len(v) for v in sb_gain_calc[tid].values()) / max(1, len(sb_gain_calc[tid])), 4
                ),
                "author_post_pct": round(
                    100.0 * sum(sum(v) / len(v) for v in au_post[tid].values()) / max(1, len(au_post[tid])), 4
                ),
                "author_gain_g_pp": round(
                    100.0 * sum(sum(v) / len(v) for v in au_gain_calc[tid].values()) / max(1, len(au_gain_calc[tid])), 4
                ),
            }
            for tid in T080_TEACHERS
        }
        st_out["recompute_checks"] = {
            "max_selfbuilt_gain_vs_stored_abs_err": round(max_sb_gain_abs_err, 9),
            "max_author_g_vs_stored_abs_err": round(max_au_gain_abs_err, 9),
        }
        st_out["within_student_comparisons"] = comparisons
        st_out["status"] = "OK"
        out["students"][slug] = st_out

    out["status"] = "OK" if all_ok else "STOP_PARTIAL_OR_MISSING"
    return out


# ---------------------------------------------------------------------------
# Item 2: T-070 Stage 2 schema-first check (stop if no per-homework counts)
# ---------------------------------------------------------------------------

def audit_item2_t070_stage2(
    stage2_transcripts_dir: Path,
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "item": "2_T070_stage2_plain_accuracy_check",
        "dir": str(stage2_transcripts_dir),
        "dir_exists": stage2_transcripts_dir.is_dir(),
        "arms": {},
        "total_lines": 0,
        "back_calculation_performed": False,
    }
    if not stage2_transcripts_dir.is_dir():
        out["status"] = "STOP_MISSING_DIR"
        return out

    found_any_missing_file = False
    all_arms_have_selfbuilt_counts = True
    all_arms_have_author_p_post = True
    records_by_arm: dict[str, list[dict[str, Any]]] = {}

    def _extract_sb_plain_post_strict(rec: Mapping[str, Any]) -> Optional[float]:
        std = (rec.get("posttest_modes") or {}).get("standard") or {}
        pv = std.get("per_variant_posttest") if "per_variant_posttest" in std else rec.get("per_variant_posttest")
        if isinstance(pv, dict):
            vals = []
            sb_entries = [(vid, vrec) for vid, vrec in pv.items() if str(vid) != "author_transfer"]
            if not sb_entries:
                return None
            for _vid, vrec in sb_entries:
                if (
                    not isinstance(vrec, dict)
                    or not _is_valid_num(vrec.get("n_correct"))
                    or not _is_valid_num(vrec.get("n_scored"))
                    or float(vrec["n_scored"]) <= 0.0
                ):
                    return None
                vals.append(float(vrec["n_correct"]) / float(vrec["n_scored"]))
            return (sum(vals) / float(len(vals))) if vals else None
        pvo = (
            std.get("per_variant_outcomes_selfbuilt")
            if "per_variant_outcomes_selfbuilt" in std
            else rec.get("per_variant_outcomes_selfbuilt")
        )
        if isinstance(pvo, list):
            if not pvo:
                return None
            vals = []
            for v_outs in pvo:
                if not isinstance(v_outs, list):
                    return None
                sc = [float(x) for x in v_outs if _is_valid_num(x)]
                if not sc:
                    return None
                vals.append(sum(sc) / float(len(sc)))
            return (sum(vals) / float(len(vals))) if vals else None
        return None

    def _extract_auth_plain_post_strict(rec: Mapping[str, Any]) -> Optional[float]:
        std = (rec.get("posttest_modes") or {}).get("standard") or {}
        if _is_valid_num(std.get("author_transfer_p_post")):
            return float(std["author_transfer_p_post"])
        pv = std.get("per_variant_posttest") if "per_variant_posttest" in std else rec.get("per_variant_posttest")
        if isinstance(pv, dict) and "author_transfer" in pv:
            vrec = pv["author_transfer"]
            if (
                isinstance(vrec, dict)
                and _is_valid_num(vrec.get("n_correct"))
                and _is_valid_num(vrec.get("n_scored"))
                and float(vrec["n_scored"]) > 0.0
            ):
                return float(vrec["n_correct"]) / float(vrec["n_scored"])
        return None

    def _has_valid_slot_key(obj: Mapping[str, Any]) -> bool:
        sid = obj.get("source_id")
        didx = obj.get("dialogue_idx")
        if not isinstance(sid, str) or not sid.strip():
            return False
        if not isinstance(didx, int) or isinstance(didx, bool):
            return False
        return True

    structured_hw_keys = (
        "per_variant_posttest",
        "per_variant_outcomes_selfbuilt",
    )
    unrecognized_hw_keys = (
        "per_variant_outcomes",
        "selfbuilt_variant_counts",
        "variant_results",
        "variant_posttest",
    )
    generic_summary_keys = (
        "n_correct",
        "n_scored",
        "selfbuilt_p_post",
    )

    missing_slot_keys_by_arm: dict[str, int] = {}
    dup_by_arm: dict[str, int] = {}
    extracted_counts_by_arm: dict[str, int] = {}
    total_lines_by_arm: dict[str, int] = {}
    saw_structured_or_unrec_by_arm: dict[str, int] = {}
    saw_generic_only_by_arm: dict[str, int] = {}

    for arm in T070_STAGE2_ARMS:
        fpath = stage2_transcripts_dir / f"{arm}.jsonl"
        finfo = _file_info(fpath)
        if not fpath.is_file():
            out["arms"][arm] = {"file": finfo, "status": "MISSING_FILE"}
            found_any_missing_file = True
            all_arms_have_selfbuilt_counts = False
            all_arms_have_author_p_post = False
            continue

        top_keys: set[str] = set()
        pm_keys: set[str] = set()
        std_keys: set[str] = set()
        tgg_keys: set[str] = set()
        tgg_sub_keys: dict[str, set[str]] = defaultdict(set)
        n_lines = 0
        n_with_sb_counts = 0
        n_with_auth_ppost = 0
        n_with_auth_ppre = 0
        n_missing_slot_keys = 0
        n_dup_slots = 0
        n_saw_struct_or_unrec = 0
        n_saw_generic_only = 0
        seen_slots: set[tuple[str, int]] = set()
        arm_recs: list[dict[str, Any]] = []

        for obj in _iter_jsonl(fpath):
            n_lines += 1
            top_keys.update(obj.keys())
            if not _has_valid_slot_key(obj):
                n_missing_slot_keys += 1
            else:
                skey = (str(obj["source_id"]), int(obj["dialogue_idx"]))
                if skey in seen_slots:
                    n_dup_slots += 1
                else:
                    seen_slots.add(skey)
            pm = obj.get("posttest_modes") or {}
            if isinstance(pm, dict):
                pm_keys.update(pm.keys())
                std = pm.get("standard") or {}
            else:
                std = {}
            if isinstance(std, dict):
                std_keys.update(std.keys())
                tgg = std.get("tier_gw_groups") or {}
                if isinstance(tgg, dict):
                    tgg_keys.update(tgg.keys())
                    for gk, gv in tgg.items():
                        if isinstance(gv, dict):
                            for tk, tv in gv.items():
                                if isinstance(tv, dict):
                                    tgg_sub_keys[f"{gk}.{tk}"].update(tv.keys())
                has_struct_key = any(k in std or k in obj for k in structured_hw_keys)
                has_unrec_key = any(k in std or k in obj for k in unrecognized_hw_keys)
                has_gen_key = any(k in std or k in obj for k in generic_summary_keys)
                if has_struct_key or has_unrec_key:
                    n_saw_struct_or_unrec += 1
                elif has_gen_key:
                    n_saw_generic_only += 1
                if _extract_sb_plain_post_strict(obj) is not None:
                    n_with_sb_counts += 1
                if _is_valid_num(std.get("author_transfer_p_post")):
                    n_with_auth_ppost += 1
                if _is_valid_num(std.get("author_transfer_p_pre")):
                    n_with_auth_ppre += 1
                slim_obj = {k: v for k, v in obj.items() if k not in ("messages", "transcript")}
                arm_recs.append(slim_obj)

        out["total_lines"] += n_lines
        records_by_arm[arm] = arm_recs
        total_lines_by_arm[arm] = n_lines
        extracted_counts_by_arm[arm] = n_with_sb_counts
        missing_slot_keys_by_arm[arm] = n_missing_slot_keys
        dup_by_arm[arm] = n_dup_slots
        saw_structured_or_unrec_by_arm[arm] = n_saw_struct_or_unrec
        saw_generic_only_by_arm[arm] = n_saw_generic_only

        if n_lines == 0 or n_with_sb_counts < n_lines:
            all_arms_have_selfbuilt_counts = False
        if n_lines == 0 or n_with_auth_ppost < n_lines:
            all_arms_have_author_p_post = False

        out["arms"][arm] = {
            "file": finfo,
            "lines": n_lines,
            "top_keys": sorted(top_keys),
            "posttest_modes_keys": sorted(pm_keys),
            "standard_keys": sorted(std_keys),
            "tier_gw_groups_keys": sorted(tgg_keys),
            "tier_gw_entry_keys_sample": sorted(
                next(iter(tgg_sub_keys.values()), set())
            ),
            "rows_with_selfbuilt_per_hw_counts": n_with_sb_counts,
            "rows_with_generic_summary_keys_only": n_saw_generic_only,
            "rows_with_author_transfer_p_post": n_with_auth_ppost,
            "rows_with_author_transfer_p_pre": n_with_auth_ppre,
            "rows_missing_slot_keys": n_missing_slot_keys,
            "duplicate_slots": n_dup_slots,
        }

    out["schema_check"] = {
        "missing_any_arm_file": found_any_missing_file,
        "all_arms_have_selfbuilt_per_homework_counts": all_arms_have_selfbuilt_counts,
        "all_arms_have_author_transfer_p_post": all_arms_have_author_p_post,
        "extracted_selfbuilt_counts_by_arm": extracted_counts_by_arm,
        "rows_missing_slot_keys_by_arm": missing_slot_keys_by_arm,
        "duplicate_slots_by_arm": dup_by_arm,
    }

    if found_any_missing_file:
        out["status"] = "STOP_MISSING_FILE"
        return out

    if any(missing_slot_keys_by_arm.get(a, 0) > 0 for a in T070_STAGE2_ARMS):
        out["status"] = "STOP_MISSING_FIELDS"
        out["stop_reason"] = (
            "One or more T-070 stage2 JSONL rows are missing valid source_id or dialogue_idx."
        )
        return out

    if not all_arms_have_selfbuilt_counts:
        any_generic_only = any(saw_generic_only_by_arm.get(a, 0) > 0 for a in T070_STAGE2_ARMS)
        any_struct_or_unrec = any(saw_structured_or_unrec_by_arm.get(a, 0) > 0 for a in T070_STAGE2_ARMS)
        any_partial = any(extracted_counts_by_arm.get(a, 0) > 0 for a in T070_STAGE2_ARMS)
        all_lines_seen = sum(total_lines_by_arm.values())
        any_unrec_rows = any(
            saw_structured_or_unrec_by_arm.get(a, 0) > extracted_counts_by_arm.get(a, 0)
            for a in T070_STAGE2_ARMS
        )
        if any_generic_only or any_unrec_rows or (any_struct_or_unrec and not any_partial):
            out["status"] = "STOP_UNRECOGNIZED_COUNT_SCHEMA"
            out["stop_reason"] = (
                "Detected generic summary keys only or unrecognized/malformed per-homework count schema "
                "in T-070 stage2 JSONLs; stopped without back-calculation."
            )
        elif any_partial or all_lines_seen >= 0:
            out["status"] = "STOP_MISSING_PER_HOMEWORK_COUNTS"
            out["stop_reason"] = (
                "T-070 stage2 JSONLs are missing complete per-homework self-built counts "
                "(absent or partial extraction across rows/arms); stopped without back-calculation."
            )
        return out

    if any(dup_by_arm.get(a, 0) > 0 for a in T070_STAGE2_ARMS):
        out["status"] = "STOP_DUPLICATE_SLOTS"
        out["duplicate_slots_by_arm"] = dup_by_arm
        return out

    def _norm_rec(r: Mapping[str, Any]) -> dict[str, Any]:
        std = (r.get("posttest_modes") or {}).get("standard") or {}
        return {
            **r,
            "tech_failed": bool(r.get("tech_failed", False) or std.get("tech_failed", False)),
        }

    norm_by_arm = {a: [_norm_rec(r) for r in records_by_arm[a]] for a in T070_STAGE2_ARMS}
    _extract_sb_plain_post = _extract_sb_plain_post_strict
    _extract_auth_plain_post = _extract_auth_plain_post_strict

    arm_means: dict[str, Any] = {}
    for a in T070_STAGE2_ARMS:
        sb_by_p: dict[str, list[float]] = defaultdict(list)
        au_by_p: dict[str, list[float]] = defaultdict(list)
        for r in norm_by_arm[a]:
            if r.get("tech_failed"):
                continue
            sv = _extract_sb_plain_post(r)
            if sv is not None:
                sb_by_p[str(r["source_id"])].append(sv)
            av = _extract_auth_plain_post(r)
            if av is not None:
                au_by_p[str(r["source_id"])].append(av)
        sb_b = _bootstrap_values({k: sum(v) / len(v) for k, v in sb_by_p.items()}, n_draws=n_draws, seed=seed)
        au_b = _bootstrap_values({k: sum(v) / len(v) for k, v in au_by_p.items()}, n_draws=n_draws, seed=seed)
        arm_means[a] = {
            "selfbuilt_plain_post_pct": round(100.0 * sb_b["mean"], 4) if sb_b["mean"] is not None else None,
            "selfbuilt_ci95_pct": [round(100.0 * sb_b["ci_low"], 4), round(100.0 * sb_b["ci_high"], 4)] if sb_b["ci_low"] is not None else None,
            "selfbuilt_n_problems": sb_b["n_problems"],
            "author_plain_post_pct": round(100.0 * au_b["mean"], 4) if au_b["mean"] is not None else None,
            "author_ci95_pct": [round(100.0 * au_b["ci_low"], 4), round(100.0 * au_b["ci_high"], 4)] if au_b["ci_low"] is not None else None,
            "author_n_problems": au_b["n_problems"],
        }

    paired_diffs: dict[str, Any] = {}
    for other in ("A6", "A5", "A4", "A3", "A2", "A1"):
        paired_diffs[f"A7_minus_{other}"] = {
            "selfbuilt_plain_post": _compare_slot_records_t070(
                norm_by_arm["A7"], norm_by_arm[other], metric_fn=_extract_sb_plain_post, n_draws=n_draws, seed=seed
            ),
            "author_plain_post": _compare_slot_records_t070(
                norm_by_arm["A7"], norm_by_arm[other], metric_fn=_extract_auth_plain_post, n_draws=n_draws, seed=seed
            ),
        }
    out["arm_means"] = arm_means
    out["paired_diffs_vs_A7"] = paired_diffs
    out["status"] = "OK"
    return out


# ---------------------------------------------------------------------------
# Item 3: T-056 Test-500 provenance via unmodified T-070 Stage 0 algorithm
# ---------------------------------------------------------------------------

def _load_t070_provenance_module(base_dir: Path, explicit_py: Optional[Path]) -> tuple[Optional[Any], str]:
    """Load unmodified T-070 provenance.py (explicit -> PYTHONPATH -> shallow scan -> kit zip)."""
    if explicit_py is not None:
        if explicit_py.is_file():
            spec = importlib.util.spec_from_file_location("t070_provenance_mod", str(explicit_py))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["t070_provenance_mod"] = mod
                spec.loader.exec_module(mod)
                return mod, f"explicit:{explicit_py}"
        return None, f"explicit_not_found:{explicit_py}"

    try:
        from training.t070_csbsp_supplement import provenance as mod  # type: ignore
        return mod, f"pythonpath:{getattr(mod, '__file__', 'unknown')}"
    except Exception:
        pass

    # Shallow search for extracted provenance.py (never deep-walk /data)
    search_roots = [
        Path.cwd(),
        base_dir,
        base_dir / "kits",
        base_dir / "code",
        base_dir / "runs/t070_csbsp_supplement_v1",
        Path("/dev/shm/zhujie_a_group"),
    ]
    patterns = (
        "training/t070_csbsp_supplement/provenance.py",
        "*/training/t070_csbsp_supplement/provenance.py",
        "*/*/training/t070_csbsp_supplement/provenance.py",
    )
    for root in search_roots:
        if not root.is_dir():
            continue
        for pat in patterns:
            for cand in sorted(root.glob(pat)):
                if cand.is_file():
                    spec = importlib.util.spec_from_file_location("t070_provenance_mod", str(cand))
                    if spec and spec.loader:
                        mod = importlib.util.module_from_spec(spec)
                        sys.modules["t070_provenance_mod"] = mod
                        spec.loader.exec_module(mod)
                        return mod, f"file:{cand}"

    # Read-only lookup inside any t070-csbsp-supplement-kit-*.zip (numeric version descending)
    import re as _re

    def _zip_sort_key(zp: Path) -> tuple[int, str]:
        m = _re.search(r"-v(\d+)\.zip$", zp.name)
        return (int(m.group(1)) if m else -1, zp.name)

    zip_patterns = ("t070-csbsp-supplement-kit-*.zip", "*/t070-csbsp-supplement-kit-*.zip")
    for root in search_roots:
        if not root.is_dir():
            continue
        for pat in zip_patterns:
            cands = sorted(root.glob(pat), key=_zip_sort_key, reverse=True)
            for zpath in cands:
                if not zpath.is_file():
                    continue
                try:
                    with zipfile.ZipFile(zpath, "r") as zf:
                        target = next(
                            (n for n in zf.namelist() if n.endswith("training/t070_csbsp_supplement/provenance.py")),
                            None,
                        )
                        if target:
                            src = zf.read(target).decode("utf-8")
                            spec = importlib.util.spec_from_loader("t070_provenance_mod", loader=None)
                            mod = importlib.util.module_from_spec(spec)
                            mod.__file__ = f"{zpath}!{target}"
                            sys.modules["t070_provenance_mod"] = mod
                            exec(compile(src, mod.__file__, "exec"), mod.__dict__)
                            return mod, f"zip:{zpath}!{target}"
                except Exception:
                    continue

    return None, "not_found"


def _load_test500_problem_map(
    t021_bundle_dir: Path,
    author_parquet: Path,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Load {source_id: problem_text} strictly in memory (NEVER printed)."""
    pmap: dict[str, str] = {}
    meta: dict[str, Any] = {
        "t021_inputs_file": _file_info(t021_bundle_dir / "selfbuilt_eval_inputs_1489.jsonl"),
        "author_parquet_file": _file_info(author_parquet),
        "t021_unique_source_ids": 0,
        "author_parquet_loaded": False,
        "author_parquet_error": None,
    }
    inp = t021_bundle_dir / "selfbuilt_eval_inputs_1489.jsonl"
    if inp.is_file():
        for obj in _iter_jsonl(inp):
            sid = str(obj.get("source_id") or "").strip()
            row = obj.get("row") if isinstance(obj.get("row"), dict) else obj
            prob = str((row or {}).get("problem") or "")
            if sid and prob and sid not in pmap:
                pmap[sid] = prob
        meta["t021_unique_source_ids"] = len(pmap)

    if author_parquet.is_file():
        try:
            import pandas as pd  # type: ignore

            df = pd.read_parquet(author_parquet)
            added = 0
            for idx in range(len(df)):
                ei_raw = df.iloc[idx]["extra_info"]
                ei = dict(ei_raw) if isinstance(ei_raw, dict) else json.loads(str(ei_raw))
                sid = str(ei.get("source_id") or "").strip()
                prob = str(ei.get("problem") or "")
                if sid and prob and sid not in pmap:
                    pmap[sid] = prob
                    added += 1
            meta["author_parquet_loaded"] = True
            meta["author_parquet_rows"] = int(len(df))
            meta["author_parquet_added_sids"] = added
        except Exception as exc:
            meta["author_parquet_error"] = type(exc).__name__

    return pmap, meta


def _extract_problem_text_for_record(
    rec: Mapping[str, Any],
    pmap: Mapping[str, str],
) -> tuple[str, str]:
    sid = str(rec.get("source_id") or rec.get("problem_id") or "").strip()
    if sid and sid in pmap:
        return pmap[sid], "problem_map"
    if rec.get("problem"):
        return str(rec["problem"]), "record_field"
    if rec.get("source_problem"):
        return str(rec["source_problem"]), "record_field"
    for m in rec.get("messages") or []:
        if isinstance(m, dict) and str(m.get("role", "")).lower() == "system":
            content = str(m.get("content", ""))
            if "Problem:" in content:
                return content.split("Problem:", 1)[1].strip(), "system_msg"
    return "", "missing"


def audit_item3_t056_provenance(
    eval_jsonl: Path,
    *,
    base_dir: Path,
    t021_bundle_dir: Path,
    author_parquet: Path,
    explicit_provenance_py: Optional[Path] = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "item": "3_T056_test500_tutor_first_provenance",
        "eval_jsonl": _file_info(eval_jsonl),
    }
    if not eval_jsonl.is_file():
        out["status"] = "STOP_MISSING_FILE"
        return out

    prov_mod, prov_src = _load_t070_provenance_module(base_dir, explicit_provenance_py)
    out["provenance_module_source"] = prov_src
    if prov_mod is None or not hasattr(prov_mod, "analyze_dialogue_provenance"):
        out["status"] = "STOP_MISSING_PROVENANCE_MODULE"
        return out

    pmap, pmap_meta = _load_test500_problem_map(t021_bundle_dir, author_parquet)
    out["problem_map_meta"] = pmap_meta

    def _init_acc() -> dict[str, Any]:
        return {
            "dialogues": 0,
            "zero_denom_dialogues": 0,
            "denominator_eligible_units": 0,
            "eligible_numbers": 0,
            "eligible_equations": 0,
            "tutor_prior_hits": 0,
            "tutor_prior_numbers": 0,
            "tutor_prior_equations": 0,
            "excluded_problem_given": 0,
            "excluded_ordinals": 0,
            "excluded_constants": 0,
            "total_display_tokens": 0,
            "masked_display_tokens": 0,
            "dialogues_with_any_hit": 0,
            "dialogue_rate_sum": 0.0,
            "dialogue_rate_count": 0,
            "ngram5_denominator": 0,
            "ngram5_tutor_prior_hits": 0,
            "ngram5_total_words": 0,
            "ngram5_covered_words": 0,
        }

    def _finalize(acc: dict[str, Any]) -> dict[str, Any]:
        d = acc["denominator_eligible_units"]
        h = acc["tutor_prior_hits"]
        tt = acc["total_display_tokens"]
        mt = acc["masked_display_tokens"]
        ngd = acc["ngram5_denominator"]
        ngh = acc["ngram5_tutor_prior_hits"]
        ngw = acc["ngram5_total_words"]
        ngc = acc["ngram5_covered_words"]
        return {
            "dialogues": acc["dialogues"],
            "zero_denom_dialogues": acc["zero_denom_dialogues"],
            "denominator_eligible_units": d,
            "eligible_numbers": acc["eligible_numbers"],
            "eligible_equations": acc["eligible_equations"],
            "tutor_prior_hits": h,
            "tutor_prior_numbers": acc["tutor_prior_numbers"],
            "tutor_prior_equations": acc["tutor_prior_equations"],
            "tutor_prior_rate_pct": round(100.0 * h / d, 4) if d > 0 else None,
            "dialogue_mean_tutor_prior_rate_pct": (
                round(100.0 * acc["dialogue_rate_sum"] / acc["dialogue_rate_count"], 4)
                if acc["dialogue_rate_count"] > 0 else None
            ),
            "masked_token_ratio_pct": round(100.0 * mt / tt, 4) if tt > 0 else None,
            "dialogue_any_hit_rate_pct": (
                round(100.0 * acc["dialogues_with_any_hit"] / acc["dialogues"], 4)
                if acc["dialogues"] > 0 else None
            ),
            "excluded_problem_given": acc["excluded_problem_given"],
            "excluded_ordinals": acc["excluded_ordinals"],
            "excluded_constants": acc["excluded_constants"],
            "ngram5_denominator": ngd,
            "ngram5_tutor_prior_hits": ngh,
            "ngram5_tutor_prior_rate_pct": round(100.0 * ngh / ngd, 4) if ngd > 0 else None,
            "ngram5_masked_word_ratio_pct": round(100.0 * ngc / ngw, 4) if ngw > 0 else None,
        }

    top_keys: set[str] = set()
    by_arm_full: dict[str, dict[str, Any]] = defaultdict(_init_acc)
    by_arm_final: dict[str, dict[str, Any]] = defaultdict(_init_acc)
    by_arm_sids: dict[str, set[str]] = defaultdict(set)
    prob_source_counts: Counter[str] = Counter()
    total_lines = 0
    missing_msgs = 0
    tech_failed_skipped = 0

    for rec in _iter_jsonl(eval_jsonl):
        total_lines += 1
        top_keys.update(rec.keys())
        if bool(rec.get("tech_failed_final", False)):
            tech_failed_skipped += 1
            continue
        arm = str(rec.get("arm_id") or rec.get("condition") or "unknown")
        sid = str(rec.get("source_id") or "").strip()
        if sid:
            by_arm_sids[arm].add(sid)
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or not msgs:
            missing_msgs += 1
            continue
        prob_text, psrc = _extract_problem_text_for_record(rec, pmap)
        prob_source_counts[psrc] += 1
        if psrc == "missing":
            continue
        analysis = prov_mod.analyze_dialogue_provenance(prob_text, msgs)
        for acc, sc_key in ((by_arm_full[arm], "full_notes"), (by_arm_final[arm], "final_draft")):
            sc = analysis[sc_key]
            denom = int(sc["denominator_eligible_units"])
            hits = int(sc["tutor_prior_hits"])
            acc["dialogues"] += 1
            if denom == 0:
                acc["zero_denom_dialogues"] += 1
            else:
                acc["dialogue_rate_sum"] += hits / float(denom)
                acc["dialogue_rate_count"] += 1
            acc["denominator_eligible_units"] += denom
            acc["eligible_numbers"] += int(sc["eligible_numbers"])
            acc["eligible_equations"] += int(sc["eligible_equations"])
            acc["tutor_prior_hits"] += hits
            acc["tutor_prior_numbers"] += int(sc["tutor_prior_numbers"])
            acc["tutor_prior_equations"] += int(sc["tutor_prior_equations"])
            acc["excluded_problem_given"] += int(sc["excluded_problem_given"])
            acc["excluded_ordinals"] += int(sc["excluded_ordinals"])
            acc["excluded_constants"] += int(sc["excluded_constants"])
            acc["total_display_tokens"] += int(sc["total_display_tokens"])
            acc["masked_display_tokens"] += int(sc["masked_display_tokens"])
            if hits > 0:
                acc["dialogues_with_any_hit"] += 1
            ng = sc["word_5gram"]
            acc["ngram5_denominator"] += int(ng["denominator"])
            acc["ngram5_tutor_prior_hits"] += int(ng["tutor_prior_hits"])
            acc["ngram5_total_words"] += int(ng["total_words"])
            acc["ngram5_covered_words"] += int(ng["covered_words"])

    missing_prob_cnt = int(prob_source_counts.get("missing", 0))
    out["schema"] = {
        "total_lines": total_lines,
        "top_keys": sorted(top_keys),
        "missing_messages_rows": missing_msgs,
        "tech_failed_final_skipped": tech_failed_skipped,
        "problem_text_source_counts": dict(sorted(prob_source_counts.items())),
        "missing_problem_text_count": missing_prob_cnt,
        "arms_seen": sorted(by_arm_sids.keys()),
    }
    if missing_msgs > 0:
        out["status"] = "STOP_MISSING_MESSAGES"
        return out
    if missing_prob_cnt > 0:
        out["status"] = "STOP_MISSING_PROBLEM_TEXT"
        return out

    out["arms"] = {
        arm: {
            "n_unique_problems": len(by_arm_sids[arm]),
            "full_notes": _finalize(by_arm_full[arm]),
            "final_draft": _finalize(by_arm_final[arm]),
        }
        for arm in sorted(by_arm_full.keys())
    }
    out["status"] = "OK"
    return out


# ---------------------------------------------------------------------------
# Item 4: Memo Section 6 — Echo advantage split across 3 homework tiers (Dev-100)
# ---------------------------------------------------------------------------

def audit_item4_echo_3tier_split(
    stage1_transcripts_dir: Path,
    *,
    allow_empty_tier_slots: bool = False,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    required_tier_groups: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("by_gen_tier_3band", PRETEST_TIER_ORDER),
        ("by_pretest_tier", PRETEST_TIER_ORDER),
        ("by_generation_tier", GEN_TIER_ORDER),
    )
    out: dict[str, Any] = {
        "item": "4_memo_sec6_echo_advantage_3tier_split",
        "dir": str(stage1_transcripts_dir),
        "dir_exists": stage1_transcripts_dir.is_dir(),
        "allow_empty_tier_slots": bool(allow_empty_tier_slots),
        "metric_note": "T-070 Stage 1 tier_gw_groups stores wnorm G/W (not plain accuracy).",
        "arms": {},
        "back_calculation_performed": False,
    }
    if not stage1_transcripts_dir.is_dir():
        out["status"] = "STOP_MISSING_DIR"
        return out

    norm_by_arm: dict[str, list[dict[str, Any]]] = {}
    has_all_files = True
    has_all_tgg = True
    has_any_dups = False
    has_any_missing_keys = False
    has_any_per_var_plain = False
    tier_validation: dict[str, int] = {
        "missing_group": 0,
        "missing_tier": 0,
        "bad_entry_type": 0,
        "bad_valid_or_gw": 0,
        "valid_false_nvars_zero": 0,
        "valid_false_nvars_pos_or_missing": 0,
    }

    for arm in T070_STAGE1_RQ3B_ARMS:
        fpath = stage1_transcripts_dir / f"{arm}.jsonl"
        finfo = _file_info(fpath)
        if not fpath.is_file():
            out["arms"][arm] = {"file": finfo, "status": "MISSING_FILE"}
            has_all_files = False
            has_all_tgg = False
            continue
        top_keys: set[str] = set()
        std_keys: set[str] = set()
        tgg_keys: set[str] = set()
        n_lines = 0
        n_with_tgg = 0
        n_with_plain = 0
        dup_slots = 0
        seen_slots: set[tuple[str, int]] = set()
        recs: list[dict[str, Any]] = []
        for obj in _iter_jsonl(fpath):
            n_lines += 1
            top_keys.update(obj.keys())
            sid_raw = obj.get("source_id")
            didx_raw = obj.get("dialogue_idx")
            if (
                not isinstance(sid_raw, str)
                or not sid_raw.strip()
                or not isinstance(didx_raw, int)
                or isinstance(didx_raw, bool)
            ):
                has_any_missing_keys = True
                continue
            skey = (sid_raw, didx_raw)
            if skey in seen_slots:
                dup_slots += 1
                continue
            seen_slots.add(skey)
            std = (obj.get("posttest_modes") or {}).get("standard") or {}
            if isinstance(std, dict):
                std_keys.update(std.keys())
                tgg = std.get("tier_gw_groups")
                row_tgg_ok = False
                if isinstance(tgg, dict):
                    tgg_keys.update(tgg.keys())
                    row_tgg_ok = True
                    for gkey, order in required_tier_groups:
                        grp = tgg.get(gkey)
                        if not isinstance(grp, dict):
                            tier_validation["missing_group"] += 1
                            row_tgg_ok = False
                            continue
                        for tier in order:
                            if tier not in grp:
                                tier_validation["missing_tier"] += 1
                                row_tgg_ok = False
                                continue
                            entry = grp[tier]
                            if not isinstance(entry, dict):
                                tier_validation["bad_entry_type"] += 1
                                row_tgg_ok = False
                                continue
                            valid_flag = entry.get("valid")
                            gw_val = entry.get("g_over_w")
                            if not isinstance(valid_flag, bool) or not _is_valid_num(gw_val):
                                tier_validation["bad_valid_or_gw"] += 1
                                row_tgg_ok = False
                                continue
                            if not valid_flag:
                                nv = entry.get("n_vars")
                                if isinstance(nv, int) and not isinstance(nv, bool) and nv == 0:
                                    tier_validation["valid_false_nvars_zero"] += 1
                                    if not allow_empty_tier_slots:
                                        row_tgg_ok = False
                                else:
                                    tier_validation["valid_false_nvars_pos_or_missing"] += 1
                                    row_tgg_ok = False
                else:
                    tier_validation["missing_group"] += len(required_tier_groups)
                if row_tgg_ok:
                    n_with_tgg += 1
                if any(k in std for k in ("per_variant_posttest", "per_variant_outcomes_selfbuilt")):
                    n_with_plain += 1
                recs.append(
                    {
                        "source_id": sid_raw,
                        "dialogue_idx": didx_raw,
                        "tech_failed": bool(obj.get("tech_failed", False) or std.get("tech_failed", False)),
                        "wnorm_g_over_w": std.get("wnorm_g_over_w"),
                        "author_transfer_g": std.get("author_transfer_g"),
                        "tier_gw_groups": tgg if isinstance(tgg, dict) else {},
                    }
                )
        if n_with_plain > 0:
            has_any_per_var_plain = True
        if n_lines == 0 or n_with_tgg < n_lines:
            has_all_tgg = False
        norm_by_arm[arm] = recs
        out["arms"][arm] = {
            "file": finfo,
            "lines": n_lines,
            "top_keys": sorted(top_keys),
            "standard_keys": sorted(std_keys),
            "tier_gw_groups_keys": sorted(tgg_keys),
            "rows_with_valid_tier_gw_groups": n_with_tgg,
            "rows_with_per_variant_plain_counts": n_with_plain,
            "duplicate_slots": dup_slots,
        }
        if dup_slots > 0:
            has_any_dups = True

    out["tier_validation"] = tier_validation
    out["has_per_variant_plain_counts"] = has_any_per_var_plain
    if not has_all_files:
        out["status"] = "STOP_MISSING_FILE"
        return out
    if has_any_missing_keys:
        out["status"] = "STOP_MISSING_FIELDS"
        out["stop_reason"] = "Stage 1 ECHO/T5_WORKED/T5_NONE JSONLs missing valid source_id or dialogue_idx."
        return out
    if has_any_dups:
        out["status"] = "STOP_DUPLICATE_SLOTS"
        out["stop_reason"] = "Stage 1 ECHO/T5_WORKED/T5_NONE JSONLs contain duplicate (source_id, dialogue_idx) slots."
        return out
    if not has_all_tgg:
        out["status"] = "STOP_MISSING_TIER_SCORES"
        out["stop_reason"] = (
            "Stage 1 ECHO/T5_WORKED/T5_NONE JSONLs failed strict per-row tier_gw_groups validation "
            "(all 3 groups, all required tiers, bool valid=true, numeric g_over_w)."
        )
        return out

    # Overall check (reproduces RQ3b: ECHO - T5_WORKED ≈ +16.13 pp on Tiered-HW G/W)
    def _mk_overall(key: str) -> Callable[[Mapping[str, Any]], Optional[float]]:
        def _fn(r: Mapping[str, Any]) -> Optional[float]:
            v = r.get(key)
            return float(v) if _is_valid_num(v) else None
        return _fn

    out["overall_check_gw"] = {
        "tiered_hw": {
            "ECHO_minus_T5_WORKED": _compare_slot_records_t070(
                norm_by_arm["ECHO"], norm_by_arm["T5_WORKED"],
                metric_fn=_mk_overall("wnorm_g_over_w"), n_draws=n_draws, seed=seed,
            ),
            "ECHO_minus_T5_NONE": _compare_slot_records_t070(
                norm_by_arm["ECHO"], norm_by_arm["T5_NONE"],
                metric_fn=_mk_overall("wnorm_g_over_w"), n_draws=n_draws, seed=seed,
            ),
            "T5_WORKED_minus_T5_NONE": _compare_slot_records_t070(
                norm_by_arm["T5_WORKED"], norm_by_arm["T5_NONE"],
                metric_fn=_mk_overall("wnorm_g_over_w"), n_draws=n_draws, seed=seed,
            ),
        },
        "eduardo_hw": {
            "ECHO_minus_T5_WORKED": _compare_slot_records_t070(
                norm_by_arm["ECHO"], norm_by_arm["T5_WORKED"],
                metric_fn=_mk_overall("author_transfer_g"), n_draws=n_draws, seed=seed,
            ),
        },
    }

    def _mk_tier(group_key: str, tier: str) -> Callable[[Mapping[str, Any]], Optional[float]]:
        def _fn(r: Mapping[str, Any]) -> Optional[float]:
            entry = ((r.get("tier_gw_groups") or {}).get(group_key) or {}).get(tier)
            if not isinstance(entry, dict) or not entry.get("valid"):
                return None
            v = entry.get("g_over_w")
            return float(v) if _is_valid_num(v) else None
        return _fn

    tier_splits: dict[str, Any] = {}
    for gkey, order in (
        ("by_gen_tier_3band", PRETEST_TIER_ORDER),
        ("by_pretest_tier", PRETEST_TIER_ORDER),
        ("by_generation_tier", GEN_TIER_ORDER),
    ):
        gout: dict[str, Any] = {}
        for tier in order:
            # Count unique (source_id, n_vars) in ECHO as descriptive variant count check
            seen_prob_nvars: dict[str, int] = {}
            for r in norm_by_arm["ECHO"]:
                entry = ((r.get("tier_gw_groups") or {}).get(gkey) or {}).get(tier)
                if isinstance(entry, dict) and entry.get("n_vars"):
                    seen_prob_nvars[r["source_id"]] = int(entry["n_vars"])
            gout[tier] = {
                "n_unique_problems_with_tier_echo": len(seen_prob_nvars),
                "sum_variant_slots_across_unique_problems_echo": sum(seen_prob_nvars.values()),
                "ECHO_minus_T5_WORKED": _compare_slot_records_t070(
                    norm_by_arm["ECHO"], norm_by_arm["T5_WORKED"],
                    metric_fn=_mk_tier(gkey, tier), n_draws=n_draws, seed=seed,
                ),
                "ECHO_minus_T5_NONE": _compare_slot_records_t070(
                    norm_by_arm["ECHO"], norm_by_arm["T5_NONE"],
                    metric_fn=_mk_tier(gkey, tier), n_draws=n_draws, seed=seed,
                ),
                "T5_WORKED_minus_T5_NONE": _compare_slot_records_t070(
                    norm_by_arm["T5_WORKED"], norm_by_arm["T5_NONE"],
                    metric_fn=_mk_tier(gkey, tier), n_draws=n_draws, seed=seed,
                ),
            }
        tier_splits[gkey] = gout

    out["tier_splits_gw"] = tier_splits
    asymmetric_drops = {}
    for gkey, gout in tier_splits.items():
        for tier, tinfo in gout.items():
            for cname in ("ECHO_minus_T5_WORKED", "ECHO_minus_T5_NONE", "T5_WORKED_minus_T5_NONE"):
                d = int(tinfo[cname]["n_pairwise_dropped_slots"])
                if d > 0:
                    asymmetric_drops[f"{gkey}.{tier}.{cname}"] = d
    if asymmetric_drops:
        out["asymmetric_pairwise_dropped_slots"] = asymmetric_drops
        out["status"] = "STOP_MISSING_TIER_SCORES"
        out["stop_reason"] = "Asymmetric valid/invalid tier slots detected across arms; refusing silent slot drops."
        return out
    out["status"] = "OK"
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    p = argparse.ArgumentParser(description="Item 124 read-only CPU-only audit (no GPU, no writes)")
    p.add_argument("--base", default=DEFAULT_BASE)
    p.add_argument("--t080-dir", default=None)
    p.add_argument("--t070-stage2-dir", default=None)
    p.add_argument("--t056-eval-jsonl", default=None)
    p.add_argument("--t070-stage1-dir", default=None)
    p.add_argument("--t021-bundle", default=None)
    p.add_argument("--author-parquet", default=None)
    p.add_argument("--t070-provenance-py", default=None)
    p.add_argument("--allow-empty-tier-slots", action="store_true")
    p.add_argument("--n-draws", type=int, default=BOOTSTRAP_DRAWS)
    p.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = p.parse_args(argv)

    base = Path(args.base)
    t080_dir = Path(args.t080_dir) if args.t080_dir else base / "runs/t080_student_family_test_v1/stage2_test"
    t070_s2_dir = Path(args.t070_stage2_dir) if args.t070_stage2_dir else base / "runs/t070_csbsp_supplement_v1/stage2/transcripts"
    t056_jsonl = Path(args.t056_eval_jsonl) if args.t056_eval_jsonl else base / "runs/t056_test500_cs_bsp_27b_v1/full/transcripts/test500_eval.jsonl"
    t070_s1_dir = Path(args.t070_stage1_dir) if args.t070_stage1_dir else base / "runs/t070_csbsp_supplement_v1/stage1/full/transcripts"
    t021_bundle = Path(args.t021_bundle) if args.t021_bundle else base / "t021_bundle"
    author_pq = Path(args.author_parquet) if args.author_parquet else base / "data/author494_eval/test.parquet"
    prov_py = Path(args.t070_provenance_py) if args.t070_provenance_py else None

    res1 = audit_item1_t080(t080_dir, n_draws=args.n_draws, seed=args.seed)
    res2 = audit_item2_t070_stage2(t070_s2_dir, n_draws=args.n_draws, seed=args.seed)
    res3 = audit_item3_t056_provenance(
        t056_jsonl,
        base_dir=base,
        t021_bundle_dir=t021_bundle,
        author_parquet=author_pq,
        explicit_provenance_py=prov_py,
    )
    res4 = audit_item4_echo_3tier_split(
        t070_s1_dir,
        allow_empty_tier_slots=bool(args.allow_empty_tier_slots),
        n_draws=args.n_draws,
        seed=args.seed,
    )

    payload = {
        "audit": "item124_readonly_cpu_audit",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "bootstrap_draws": args.n_draws,
        "bootstrap_seed": args.seed,
        "item1_t080": res1,
        "item2_t070_stage2": res2,
        "item3_t056_provenance": res3,
        "item4_echo_3tier_split": res4,
    }

    print("status: ITEM124_READONLY_AUDIT_DONE")
    print("rc: 0")
    print(f"item1_status: {res1['status']}")
    print(f"item2_status: {res2['status']}")
    print(f"item3_status: {res3['status']}")
    print(f"item4_status: {res4['status']}")
    print("----JSON_START----")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("----JSON_END----")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
