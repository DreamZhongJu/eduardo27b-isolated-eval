"""Standalone read-only CPU analyzer for J-013 v5 (item 217 strict sameness + full-denom leak exclusion).

Zero GPU, zero model requests, zero writes unless explicit --out-json / --out-leak-candidates-jsonl,
zero test-set paths, zero raw-text or problem-ID leakage in summary JSON, zero hash recomputation.
Python 3.8+ stdlib only.

Key v5 guarantees (Inbox item 5 + dual-audit lines 40-68):
- Strict 4-way sameness rejects: duplicate overwrites (ref/ex/tc slot), empty-equals-empty
  ("同空" on example_problem, ref_solution_visible, ex16 content, valid tc diag/expl),
  missing/unordered selection.selected_indices, missing choice_index/flags. Any conflict
  (mismatch or duplicate) disables the affected comparison while reporting counts.
- Item 1 reports double-key equality, duplicates, unmatched, conflicts, baseline config
  from summary.json, author spotcheck counts (zero IDs printed), full 5-col A/B/prefilter/missing.
- Item 2 reports ex16 3-tier + example_unjudged with full 5-col metrics incl. CI95.
- Item 3/3b keep raw overlap, strict comparable, and all 4 same-expl DiD rows (no merging of
  the two near groups; cross_hw uses exact cross_hw_item77 per-arm null denom and exempts
  real v20 all_correct_16 rows with slot_valid={} and no "0".."7" keys).
- Item 4 checks 0..7 attempts on EVERY expected valid arm (even zero-row missing arms) and
  reports non_comparable_n explicitly.
- Item 5 treats shared numbers and shared long spans as CANDIDATES ONLY (never auto-confirmed).
  Masks >=16-char example spans FIRST, then evaluates all rules. 4-key manual review backfill
  enforces strict uniqueness & full join; unreviewed items NEVER become confirmed_leak.
  Main recomputation retains invalid fallback slots & all16 examples as zero-delta, separates
  originally_no_valid_expl hws, drops leak-emptied hws from BOTH sides, and reports same-cohort
  before/after delta, CI95, and problem/homework/slot denominators. Valid-only reported separately.
"""
from __future__ import annotations

import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

DEFAULT_BOOTSTRAP_SAMPLES = 10000
DEFAULT_SEED = 42

FORBIDDEN_PATH_TOKENS: Tuple[str, ...] = (
    "author494",
    "t021_bundle",
    "t049_test",
    "t049_sw",
    "t056_test500",
    "test500",
    "test_set",
    "testset",
)

_BASELINE_ARM_NAMES = frozenset({"standard_solution", "baseline", "base", "baseline_ref_only"})
_PREFILTER_LABELS = frozenset({"PREFILTER_DROPPED", "PREFILTER_AB", "PREFILTER", "RULE_AB"})
_WS_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"(?<![A-Za-z_])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?(?![A-Za-z_])")
_TRIVIAL_NUMS = frozenset({"0", "1", "2", "-1", "+1", "0.0", "1.0", "2.0"})
_HW_REF_RE = re.compile(
    r"\b(?:homework|next\s+problem|next\s+question|following\s+problem|target\s+problem|this\s+new\s+problem|practice\s+problem|second\s+problem|given\s+exercise)\b|作业|下一题|这道题的答案|目标题",
    re.IGNORECASE,
)
_EXPLICIT_ANS_RE = re.compile(
    r"\b(?:the\s+answer\s+is|final\s+answer(?:\s+is|:)|homework\s+answer(?:\s+is|:)|answer\s*[:=]|gives\s+the\s+answer|result\s+is)\b|答案是|最终答案",
    re.IGNORECASE,
)
_TEX_STRIP_RE = re.compile(r"\\(?:left|right|displaystyle|quad|qquad|,|;|!|:|\s+)")
_TEX_TEXT_RE = re.compile(r"\\(?:text|mathrm|textbf|textit)\{([^{}]*)\}")
_REVIEW_CAT_MAP = {
    "confirmed_leak": "confirmed_leak",
    "leak": "confirmed_leak",
    "suspect_uncertain": "suspect_uncertain",
    "suspect": "suspect_uncertain",
    "in_example_already": "in_example_already",
    "number_coincidence": "number_coincidence",
    "clean_no_hit": "clean_no_hit",
    "false_positive": "clean_no_hit",
    "not_leak": "clean_no_hit",
    "uncheckable": "uncheckable",
}
_SAFE_ENUM_STRINGS = frozenset({
    "A", "B", "C", "D", "E", "prefilter", "missing_label", "AB_combined", "all",
    "paper_all", "paper_all_no_per_item_ledger", "paper_partial_spotcheck_only",
    "confirmed_leak", "candidate_high", "suspect_uncertain", "in_example_already",
    "number_coincidence", "clean_no_hit", "uncheckable",
    "0-4", "5-11", "12-16", "example_unjudged",
    "dev_near51", "dev_author89", "dev_far24", "train_near140",
    "train_far55", "train_cross_hw",
    "ok", "missing_run_dir", "missing_manifest", "missing_old_hw_eval",
    "partial_missing_groups", "incomplete_groups", "conflict_detected",
    "j013_near_analysis_v5", "j013_near_analysis_suite_v5",
    "norm_ws_raw_longest_common_substring_all_slots",
    "rule_based_v5_zero_llm_candidates_only_masked_multi_rule",
    "dev_near51_vs_dev_author89", "dev_near51_AB_vs_dev_author89",
    "dev_near51_prefilter_vs_dev_author89", "dev_far24_vs_dev_author89",
    "same_expl_diff_in_diffs_v2",
})
_NON_TEXT_ALLOWED_KEY_SUBSTRINGS = (
    "schema", "group", "label", "bucket", "tier", "status", "algo", "mode", "name",
    "key", "note", "reason", "warning", "method", "limit", "source", "arms_seen",
    "provenance", "dist", "version", "split", "scope", "rule", "formula",
)
_ALL_LEAK_CATS = (
    "confirmed_leak", "candidate_high", "suspect_uncertain",
    "number_coincidence", "in_example_already", "clean_no_hit", "uncheckable",
)


class IsolationViolationError(RuntimeError):
    """Raised immediately on any forbidden test-set path or text-leak violation."""


def assert_not_test_set_path(path: Any) -> None:
    s = str(path).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in s:
            raise IsolationViolationError(f"forbidden test-set token {tok!r} in path/id")


def _norm_ws(s: Any) -> str:
    return _WS_RE.sub(" ", str(s or "")).strip()


def _norm_lower_ws(s: Any) -> str:
    return _norm_ws(s).lower()


def _extract_boxed_values(text: str) -> List[str]:
    out: List[str] = []
    marker = "\\boxed{"
    s = str(text or "")
    pos = 0
    while True:
        idx = s.find(marker, pos)
        if idx < 0:
            break
        start = idx + len(marker)
        depth = 1
        cur = start
        while cur < len(s) and depth > 0:
            ch = s[cur]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            cur += 1
        if depth == 0:
            out.append(s[start : cur - 1])
            pos = cur
        else:
            break
    return out


def _norm_math(s: Any) -> str:
    t = str(s or "").strip()
    boxed_vals = _extract_boxed_values(t)
    if len(boxed_vals) == 1 and t.startswith("\\boxed{") and t.endswith("}"):
        t = boxed_vals[0].strip()
    t = _TEX_TEXT_RE.sub(r"\1", t)
    t = _TEX_STRIP_RE.sub(" ", t)
    t = t.replace("$", "")
    t = t.strip().rstrip(".,;:!?")
    t = _norm_ws(t).lower()
    t = re.sub(r"\s*([=+\-*/^(),])\s*", r"\1", t)
    return t


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    p = Path(path)
    assert_not_test_set_path(p)
    if not p.is_file():
        return []
    out: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            st = line.strip()
            if not st:
                continue
            obj = json.loads(st)
            if not isinstance(obj, Mapping):
                raise ValueError(f"JSONL line {line_no} in {p.name} is not an object")
            out.append(dict(obj))
    return out


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    p = Path(path)
    assert_not_test_set_path(p)
    if not p.is_file():
        return None
    obj = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(obj, Mapping):
        raise ValueError(f"JSON file {p.name} is not an object")
    return dict(obj)


def _is_baseline_arm(arm: Any) -> bool:
    s = str(arm or "").strip()
    if s in _BASELINE_ARM_NAMES:
        return True
    return not s.startswith("slot_")


def _as_int_strict(val: Any) -> Optional[int]:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return int(val)


def _is_legit_null_attempt(att: Mapping[str, Any]) -> bool:
    st = str(att.get("status") or "").strip().lower()
    ic = att.get("is_correct")
    rsn = str(att.get("reason") or "").strip()
    return st == "unknown" and ic is None and rsn == "judge_returned_null"


def _is_ok_attempt(att: Mapping[str, Any]) -> Optional[bool]:
    st = str(att.get("status") or "").strip().lower()
    ic = att.get("is_correct")
    if st == "ok" and isinstance(ic, bool):
        return ic
    return None


def paired_bootstrap_ci_pp(
    diffs_pp: Sequence[float],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Optional[float]]:
    n = len(diffs_pp)
    if n == 0:
        return {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None}
    vals = [float(x) for x in diffs_pp]
    mean_pp = sum(vals) / n
    if n == 1:
        return {"mean_pp": mean_pp, "ci_low_pp": mean_pp, "ci_high_pp": mean_pp}
    rng = random.Random(int(seed))
    boot: List[float] = []
    for _ in range(int(n_resamples)):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        boot.append(s / n)
    boot.sort()
    lo_idx = int(0.025 * (len(boot) - 1))
    hi_idx = int(0.975 * (len(boot) - 1))
    return {"mean_pp": mean_pp, "ci_low_pp": boot[lo_idx], "ci_high_pp": boot[hi_idx]}


def _score_arm_item77(arm_rec: Mapping[str, Any], *, expected_attempts: int = 8) -> Dict[str, Any]:
    m = int(expected_attempts)
    if bool(arm_rec.get("skipped_tech_fail")):
        return {
            "kind": "tech_fail", "ok": False, "acc": None, "low": None, "high": None,
            "corr": 0, "ok_n": 0, "null_n": 0, "bad_n": m, "actual_n": 0, "trunc_n": 0,
        }
    if bool(arm_rec.get("skipped_invalid_slot")):
        return {
            "kind": "invalid_fallback", "ok": True, "acc": None, "low": None, "high": None,
            "corr": 0, "ok_n": 0, "null_n": 0, "bad_n": 0, "actual_n": 0, "trunc_n": 0,
        }
    if bool(arm_rec.get("skipped_all16_fallback")):
        return {
            "kind": "all16_fallback", "ok": True, "acc": None, "low": None, "high": None,
            "corr": 0, "ok_n": 0, "null_n": 0, "bad_n": 0, "actual_n": 0, "trunc_n": 0,
        }
    atts = list(arm_rec.get("attempts") or ())
    if not atts:
        return {
            "kind": "evaluated", "ok": False, "acc": None, "low": None, "high": None,
            "corr": 0, "ok_n": 0, "null_n": 0, "bad_n": m, "actual_n": 0, "trunc_n": 0,
        }
    seen_idxs: Set[int] = set()
    dup_or_bad = False
    corr = ok_n = null_n = bad_n = trunc_n = 0
    for a in atts:
        ai = _as_int_strict(a.get("attempt_idx"))
        if ai is None or ai in seen_idxs:
            dup_or_bad = True
        else:
            seen_idxs.add(ai)
        if bool(a.get("truncated")):
            trunc_n += 1
        ok_ic = _is_ok_attempt(a)
        if ok_ic is not None:
            ok_n += 1
            if ok_ic:
                corr += 1
        elif _is_legit_null_attempt(a):
            null_n += 1
        else:
            bad_n += 1
    actual_n = sum(
        1 for a in atts
        if not bool(a.get("_placeholder_not_actual"))
        and str(a.get("reason") or "") not in ("student_generation_failed", "student_request_exception", "missing_choice")
    )
    if dup_or_bad or seen_idxs != set(range(m)) or bad_n > 0 or (ok_n + null_n) != m or ok_n == 0:
        return {
            "kind": "evaluated", "ok": False, "acc": None, "low": None, "high": None,
            "corr": corr, "ok_n": ok_n, "null_n": null_n,
            "bad_n": bad_n + (0 if not dup_or_bad else 1), "actual_n": actual_n, "trunc_n": trunc_n,
        }
    return {
        "kind": "evaluated", "ok": True, "acc": corr / float(ok_n),
        "low": corr / float(m), "high": (corr + null_n) / float(m),
        "corr": corr, "ok_n": ok_n, "null_n": null_n, "bad_n": 0,
        "actual_n": actual_n, "trunc_n": trunc_n,
    }


def _avg_ranks(vals: Sequence[float]) -> List[float]:
    ranks: List[float] = []
    for x in vals:
        less = sum(1 for y in vals if y < x)
        eq = sum(1 for y in vals if y == x)
        ranks.append(less + (eq + 1.0) / 2.0)
    return ranks


def _spearman_avg_rank(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if len(a) != len(b) or len(a) < 2:
        return None
    ra = _avg_ranks(a)
    rb = _avg_ranks(b)
    ma = sum(ra) / len(ra)
    mb = sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra)
    db = sum((y - mb) ** 2 for y in rb)
    if da <= 0.0 or db <= 0.0:
        return None
    return num / math.sqrt(da * db)


def _half_acc(atts: Sequence[Mapping[str, Any]], lo: int, hi: int) -> Tuple[Optional[float], int, int]:
    ok_vals: List[bool] = []
    null_n = 0
    for a in atts:
        ci = _as_int_strict(a.get("choice_index"))
        if ci is None or not (lo <= ci <= hi):
            continue
        ok_ic = _is_ok_attempt(a)
        if ok_ic is not None:
            ok_vals.append(ok_ic)
        elif _is_legit_null_attempt(a):
            null_n += 1
    if not ok_vals:
        return None, 0, null_n
    return (sum(1 for x in ok_vals if x) / len(ok_vals)), len(ok_vals), null_n


def _summarize_split_pairs(pairs: Sequence[Tuple[List[float], List[float]]]) -> Dict[str, Any]:
    rhos: List[float] = []
    picks_pp: List[float] = []
    tied_first_n = const_non_comp_n = too_few_slots_n = 0
    for a, b in pairs:
        if len(a) < 2 or len(b) < 2:
            too_few_slots_n += 1
            continue
        if all(x == a[0] for x in a):
            tied_first_n += 1
        r = _spearman_avg_rank(a, b)
        if r is None:
            const_non_comp_n += 1
        else:
            rhos.append(r)
        mx = max(a)
        idx_mx = [i for i, x in enumerate(a) if x == mx]
        pick_b = sum(b[i] for i in idx_mx) / len(idx_mx)
        mean_b = sum(b) / len(b)
        picks_pp.append((pick_b - mean_b) * 100.0)
    return {
        "problems_in_set": len(pairs),
        "too_few_slots_n": too_few_slots_n,
        "comparable_n": len(rhos),
        "constant_non_comparable_n": const_non_comp_n,
        "non_comparable_n": too_few_slots_n + const_non_comp_n,
        "mean_rho": (sum(rhos) / len(rhos)) if rhos else None,
        "median_rho": statistics.median(rhos) if rhos else None,
        "pos_n": sum(1 for r in rhos if r > 0.0),
        "zero_n": sum(1 for r in rhos if r == 0.0),
        "neg_n": sum(1 for r in rhos if r < 0.0),
        "pick_n": len(picks_pp),
        "pick_gain_mean_pp": (sum(picks_pp) / len(picks_pp)) if picks_pp else None,
        "pick_gain_median_pp": statistics.median(picks_pp) if picks_pp else None,
        "tied_first_half_n": tied_first_n,
    }


def _aggregate_hw_records_row(
    recs: Sequence[Mapping[str, Any]],
    *,
    expected_hw_count: Optional[int] = None,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
    label_note: str = "",
) -> Dict[str, Any]:
    by_sid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    bounds_by_sid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    valid_only_by_sid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    valid_only_slots = valid_only_hws = incomplete_hws = 0
    all16_sids: Set[str] = set()
    inv_fb_slots = total_t_slots = 0
    b_null = b_att = e_null = e_att = trunc_n = plan_n = 0
    seen_hw_keys: Set[Tuple[str, str]] = set()
    for r in recs:
        sid = str(r.get("source_id") or "").strip()
        hid = str(r.get("homework_id") or "").strip()
        seen_hw_keys.add((sid, hid))
        inv_fb_slots += int(r.get("invalid_fallback_slots", 0) or 0)
        total_t_slots += int(r.get("total_teacher_slots", 0) or 0)
        b_null += int(r.get("base_null_count", 0) or 0)
        b_att += int(r.get("base_actual_attempts", 0) or 0)
        e_null += int(r.get("expl_null_count", 0) or 0)
        e_att += int(r.get("expl_actual_attempts", 0) or 0)
        trunc_n += int(r.get("truncated_attempts", 0) or 0)
        plan_n += int(r.get("planned_attempts", 0) or 0)
        if r.get("all_correct_16_fallback"):
            all16_sids.add(sid)
        if not r.get("complete", False) or r.get("base_acc") is None or r.get("mean8_acc") is None:
            incomplete_hws += 1
            continue
        ba = float(r["base_acc"])
        ma = float(r["mean8_acc"])
        by_sid[sid].append((ba, ma))
        def_d = (ma - ba) * 100.0
        d_lo = float(r["delta_low_pp"]) if r.get("delta_low_pp") is not None else def_d
        d_hi = float(r["delta_high_pp"]) if r.get("delta_high_pp") is not None else def_d
        bounds_by_sid[sid].append((d_lo, d_hi))
        if not r.get("all_correct_16_fallback", False):
            s_scores = list(r.get("slot_scores") or ())
            s_modes = list(r.get("slot_modes") or ())
            if s_scores and s_modes and len(s_scores) == len(s_modes):
                vvals = [float(sc) for sc, md in zip(s_scores, s_modes) if md == "valid_evaluated" and sc is not None]
                if vvals:
                    valid_only_by_sid[sid].append((ba, sum(vvals) / len(vvals)))
                    valid_only_slots += len(vvals)
                    valid_only_hws += 1

    n_hw_present = len(seen_hw_keys)
    missing_eval_hws = max(0, int(expected_hw_count) - n_hw_present) if expected_hw_count is not None else 0
    complete = (incomplete_hws == 0 and missing_eval_hws == 0)
    out: Dict[str, Any] = {
        "expected_homeworks": expected_hw_count if expected_hw_count is not None else n_hw_present,
        "n_homeworks_present": n_hw_present,
        "missing_eval_homeworks": missing_eval_hws,
        "incomplete_homeworks": incomplete_hws,
        "n_problems": len(by_sid),
        "all_correct_16_problems": len(all16_sids),
        "invalid_fallback_slots": inv_fb_slots,
        "total_teacher_slots": total_t_slots,
        "invalid_fallback_rate": (inv_fb_slots / total_t_slots) if total_t_slots > 0 else None,
        "base_null_count": b_null, "base_actual_attempts": b_att,
        "expl_null_count": e_null, "expl_actual_attempts": e_att,
        "truncated_attempts": trunc_n, "planned_attempts": plan_n,
        "truncation_rate": (trunc_n / plan_n) if plan_n > 0 else None,
        "complete": bool(complete and len(by_sid) > 0),
    }
    if not by_sid or not complete:
        out.update({
            "base_acc": None, "expl_mean8_acc": None, "delta_pp": None,
            "delta_low_pp": None, "delta_high_pp": None,
            "ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None},
            "valid_only_supplementary": {
                "n_problems": 0, "n_homeworks": 0, "n_valid_slots": 0,
                "base_acc": None, "valid_only_acc": None, "delta_pp": None,
            },
            "note": ("存在缺测或未完成，不出全体差" if (incomplete_hws > 0 or missing_eval_hws > 0) else "无样本"),
        })
        if label_note:
            out["note"] = f"{out['note']}；{label_note}" if out["note"] else label_note
        return out

    sids_sorted = sorted(by_sid.keys())
    pb = [sum(x[0] for x in by_sid[s]) / len(by_sid[s]) for s in sids_sorted]
    pe = [sum(x[1] for x in by_sid[s]) / len(by_sid[s]) for s in sids_sorted]
    pd = [(e - b) * 100.0 for b, e in zip(pb, pe)]
    ci = paired_bootstrap_ci_pp(pd, n_resamples=bootstrap_samples, seed=seed)
    b_lo = [sum(x[0] for x in bounds_by_sid[s]) / len(bounds_by_sid[s]) for s in sids_sorted]
    b_hi = [sum(x[1] for x in bounds_by_sid[s]) / len(bounds_by_sid[s]) for s in sids_sorted]

    vo_sids = sorted(valid_only_by_sid.keys())
    if vo_sids:
        vo_b = sum(sum(x[0] for x in valid_only_by_sid[s]) / len(valid_only_by_sid[s]) for s in vo_sids) / len(vo_sids)
        vo_e = sum(sum(x[1] for x in valid_only_by_sid[s]) / len(valid_only_by_sid[s]) for s in vo_sids) / len(vo_sids)
        vo_obj: Dict[str, Any] = {
            "n_problems": len(vo_sids), "n_homeworks": valid_only_hws, "n_valid_slots": valid_only_slots,
            "base_acc": vo_b, "valid_only_acc": vo_e, "delta_pp": (vo_e - vo_b) * 100.0,
        }
    else:
        vo_obj = {"n_problems": 0, "n_homeworks": 0, "n_valid_slots": 0, "base_acc": None, "valid_only_acc": None, "delta_pp": None}

    notes: List[str] = []
    if len(sids_sorted) < 20:
        notes.append("题数少，只看方向")
    if label_note:
        notes.append(label_note)
    if (b_att > 0 and b_null * 50 > b_att) or (e_att > 0 and e_null * 50 > e_att):
        notes.append("未判偏多，只看范围")
    out.update({
        "base_acc": sum(pb) / len(pb), "expl_mean8_acc": sum(pe) / len(pe),
        "delta_pp": sum(pd) / len(pd), "delta_low_pp": sum(b_lo) / len(b_lo),
        "delta_high_pp": sum(b_hi) / len(b_hi), "ci95_pp": ci,
        "valid_only_supplementary": vo_obj, "note": "；".join(notes),
    })
    return out


def _index_manifest_and_ledger(
    manifest_rows: Sequence[Mapping[str, Any]],
    ledger_rows: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], int, Dict[Tuple[str, str], Dict[str, Any]], int]:
    manifest_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    manifest_dup_n = 0
    for mr in manifest_rows:
        sid = str(mr.get("source_id") or "").strip()
        vid = str(mr.get("variant_id") or mr.get("homework_id") or "").strip()
        if sid and vid:
            if (sid, vid) in manifest_by_key:
                manifest_dup_n += 1
            else:
                manifest_by_key[(sid, vid)] = dict(mr)

    ledger_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    ledger_dup_n = 0
    for lr in ledger_rows:
        if lr.get("group") is not None and str(lr.get("group")).strip().lower() != "author":
            continue
        sid = str(lr.get("source_id") or lr.get("example_sid") or "").strip()
        vid = str(lr.get("variant_id") or lr.get("homework_id") or lr.get("pair_id") or "").strip()
        if not sid or not vid:
            continue
        if (sid, vid) in ledger_by_key:
            ledger_dup_n += 1
        else:
            ledger_by_key[(sid, vid)] = dict(lr)
    return manifest_by_key, manifest_dup_n, ledger_by_key, ledger_dup_n


def _classify_label_from_sources(
    *,
    manifest_row: Optional[Mapping[str, Any]],
    ledger_row: Optional[Mapping[str, Any]],
    spotcheck_row: Optional[Mapping[str, Any]],
    is_paper_group: bool,
) -> Tuple[str, str, bool]:
    m_lbl = ""
    m_pre = False
    if manifest_row is not None:
        m_lbl = str(manifest_row.get("judge_label") or manifest_row.get("grade_label") or manifest_row.get("outcome") or "").strip()
        m_pre = bool(manifest_row.get("prefilter_hit") is True) or (m_lbl.upper() in _PREFILTER_LABELS)

    l_lbl = ""
    l_pre = False
    if ledger_row is not None:
        l_lbl = str(ledger_row.get("outcome") or ledger_row.get("judge_label") or ledger_row.get("grade_label") or ledger_row.get("label") or "").strip()
        l_pre = bool(ledger_row.get("prefilter_hit") is True) or (l_lbl.upper() in _PREFILTER_LABELS)

    s_lbl = str((spotcheck_row or {}).get("label") or (spotcheck_row or {}).get("outcome") or "").strip()

    conflict = False
    if ledger_row is not None and manifest_row is not None and m_lbl and l_lbl:
        m_up = "PREFILTER" if m_pre else m_lbl.upper()
        l_up = "PREFILTER" if l_pre else l_lbl.upper()
        if m_up != l_up:
            conflict = True
    if spotcheck_row is not None and ledger_row is not None and s_lbl and l_lbl and s_lbl.upper() != l_lbl.upper():
        conflict = True
    if spotcheck_row is not None and manifest_row is not None and s_lbl and m_lbl and s_lbl.upper() != m_lbl.upper():
        conflict = True

    def _to_bucket(lbl: str, pre: bool) -> Tuple[str, str]:
        if pre:
            return "prefilter", (lbl or "prefilter_dropped")
        lu = lbl.upper()
        if lu == "A":
            return "A", "A"
        if lu == "B":
            return "B", "B"
        if lu in ("C", "D", "E"):
            return f"other_{lu}", lu
        if lbl:
            return f"other_{lbl}", lbl
        return "missing_label", "missing_label"

    if ledger_row is not None:
        return (*_to_bucket(l_lbl, l_pre), conflict)
    if spotcheck_row is not None and s_lbl:
        return (*_to_bucket(s_lbl, False), conflict)
    if manifest_row is not None and (m_lbl or m_pre):
        return (*_to_bucket(m_lbl, m_pre), conflict)
    if is_paper_group:
        return "missing_label", "paper_all_no_per_item_ledger", conflict
    return "missing_label", "missing_label", conflict


def _inspect_example_16_tier(ex_row: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if ex_row is None:
        return {"tier": "example_unjudged", "reason": "missing_example_row", "correct_count": None, "unknown_count": 0, "bad_index": False, "attempts_n": 0}
    atts = list(ex_row.get("attempts") or ())
    if len(atts) != 16:
        return {"tier": "example_unjudged", "reason": "attempts_len_not_16", "correct_count": None, "unknown_count": 0, "bad_index": True, "attempts_n": len(atts)}
    idxs: List[int] = []
    corr = unk = tf = 0
    bad_idx = False
    for a in atts:
        idx = _as_int_strict(a.get("attempt_idx"))
        if idx is None:
            bad_idx = True
        else:
            idxs.append(idx)
        ok_ic = _is_ok_attempt(a)
        if ok_ic is True:
            corr += 1
        elif ok_ic is False:
            pass
        elif _is_legit_null_attempt(a):
            unk += 1
        else:
            tf += 1
    if bad_idx or sorted(idxs) != list(range(16)):
        return {"tier": "example_unjudged", "reason": "bad_attempt_indices_0_15", "correct_count": None, "unknown_count": unk, "bad_index": True, "attempts_n": len(atts)}
    if unk > 0 or tf > 0:
        return {"tier": "example_unjudged", "reason": "has_unjudged_or_failed_attempt", "correct_count": None, "unknown_count": unk + tf, "bad_index": False, "attempts_n": 16}
    tier = "0-4" if corr <= 4 else ("5-11" if corr <= 11 else "12-16")
    return {"tier": tier, "reason": "ok", "correct_count": corr, "unknown_count": 0, "bad_index": False, "attempts_n": 16}


def _baseline_hw_all_status(batts: Sequence[Mapping[str, Any]]) -> Tuple[bool, bool, bool]:
    if len(batts) != 8:
        return False, False, True
    ok_vals: List[bool] = []
    has_null = False
    for a in batts:
        ok_ic = _is_ok_attempt(a)
        if ok_ic is not None:
            ok_vals.append(ok_ic)
        else:
            has_null = True
    if has_null or len(ok_vals) != 8:
        return False, False, True
    return all(not v for v in ok_vals), all(v for v in ok_vals), False


def _load_run_bundle(run_dir: Path) -> Dict[str, Any]:
    """Load run bundle strictly WITHOUT silent duplicate overwrite."""
    d = Path(run_dir)
    assert_not_test_set_path(d)
    if not d.is_dir():
        return {"exists": False, "dir_name": d.name, "kind": "missing"}
    is_cross = (d / "homework_eval.jsonl").is_file() and not (d / "old_hw_eval.jsonl").is_file()
    refs = _read_jsonl(d / "ref_solutions.jsonl")
    exs = _read_jsonl(d / "example_attempts.jsonl")
    tcs = _read_jsonl(d / "teacher_candidates.jsonl")

    ref_by_sid: Dict[str, Dict[str, Any]] = {}
    ref_dup_sids: Set[str] = set()
    for r in refs:
        sid = str(r.get("source_id") or "").strip()
        if not sid:
            continue
        if sid in ref_by_sid:
            ref_dup_sids.add(sid)
        else:
            ref_by_sid[sid] = r

    ex_by_sid: Dict[str, Dict[str, Any]] = {}
    ex_dup_sids: Set[str] = set()
    for e in exs:
        sid = str(e.get("source_id") or "").strip()
        if not sid:
            continue
        if sid in ex_by_sid:
            ex_dup_sids.add(sid)
        else:
            ex_by_sid[sid] = e

    tc_by_sid: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    tc_dup_sids: Set[str] = set()
    for c in tcs:
        sid = str(c.get("source_id") or "").strip()
        si = _as_int_strict(c.get("slot_idx"))
        if not sid or si is None:
            if sid:
                tc_dup_sids.add(sid)
            continue
        if si in tc_by_sid[sid]:
            tc_dup_sids.add(sid)
        else:
            tc_by_sid[sid][si] = c

    summary = _read_json(d / "summary.json") or _read_json(d / "old_hw_summary.json")
    if is_cross:
        hw_eval = _read_jsonl(d / "homework_eval.jsonl")
        seen_hw: Set[str] = set()
        hw_dup_sids: Set[str] = set()
        for r in hw_eval:
            sid = str(r.get("source_id") or "").strip()
            if sid in seen_hw:
                hw_dup_sids.add(sid)
            else:
                seen_hw.add(sid)
        return {
            "exists": True, "dir_name": d.name, "kind": "cross_hw",
            "ref_by_sid": ref_by_sid, "ref_dup_sids": ref_dup_sids,
            "ex_by_sid": ex_by_sid, "ex_dup_sids": ex_dup_sids,
            "tc_by_sid": tc_by_sid, "tc_dup_sids": tc_dup_sids,
            "hw_dup_sids": hw_dup_sids,
            "tc_rows": tcs, "hw_eval_rows": hw_eval, "summary": summary,
        }

    old_he = _read_jsonl(d / "old_hw_eval.jsonl")
    old_ha = _read_jsonl(d / "old_hw_attempts.jsonl")
    seen_he: Set[Tuple[str, str]] = set()
    he_dup_keys: Set[Tuple[str, str]] = set()
    for r in old_he:
        k = (str(r.get("source_id") or "").strip(), str(r.get("homework_id") or "").strip())
        if k in seen_he:
            he_dup_keys.add(k)
        else:
            seen_he.add(k)
    return {
        "exists": True, "dir_name": d.name, "kind": "old_hw",
        "ref_by_sid": ref_by_sid, "ref_dup_sids": ref_dup_sids,
        "ex_by_sid": ex_by_sid, "ex_dup_sids": ex_dup_sids,
        "tc_by_sid": tc_by_sid, "tc_dup_sids": tc_dup_sids,
        "he_dup_keys": he_dup_keys,
        "tc_rows": tcs, "old_hw_eval": old_he, "old_hw_attempts": old_ha, "summary": summary,
    }


def _check_sameness_4way(
    sid: str,
    b_a: Mapping[str, Any],
    b_b: Mapping[str, Any],
) -> Dict[str, Any]:
    """Strict 4-way sameness check (item 217 01:30 & 01:34 rulings):
    - NO duplicate overwrites on either side (ref / ex / tc slot) -> conflict_duplicate
    - NO empty-equals-empty ("同空") on example_problem, ref_solution_visible, ex16 content,
      or valid teacher slot diagnosis/explanation -> unconfirmable
    - EXACT selection.selected_indices list ORDER preserved on both sides (missing -> unconfirmable,
      order or content mismatch -> mismatch)
    - ALL 4 fields checked independently; all_correct_16 exempts tc8 only when bool True on both.
    """
    dup_ref = (sid in (b_a.get("ref_dup_sids") or set())) or (sid in (b_b.get("ref_dup_sids") or set()))
    dup_ex = (sid in (b_a.get("ex_dup_sids") or set())) or (sid in (b_b.get("ex_dup_sids") or set()))
    dup_tc = (sid in (b_a.get("tc_dup_sids") or set())) or (sid in (b_b.get("tc_dup_sids") or set()))
    any_dup = bool(dup_ref or dup_ex or dup_tc)

    r1 = (b_a.get("ref_by_sid") or {}).get(sid)
    r2 = (b_b.get("ref_by_sid") or {}).get(sid)
    e1 = (b_a.get("ex_by_sid") or {}).get(sid)
    e2 = (b_b.get("ex_by_sid") or {}).get(sid)
    t1 = (b_a.get("tc_by_sid") or {}).get(sid) or {}
    t2 = (b_b.get("tc_by_sid") or {}).get(sid) or {}

    if dup_ref:
        ex_prob_st = "conflict_duplicate"
        ref_st = "conflict_duplicate"
    else:
        if r1 is None or r2 is None or "example_problem" not in r1 or "example_problem" not in r2:
            ex_prob_st = "unconfirmable"
        else:
            v1, v2 = _norm_ws(r1.get("example_problem")), _norm_ws(r2.get("example_problem"))
            ex_prob_st = "unconfirmable" if (not v1 or not v2) else ("ok" if v1 == v2 else "mismatch")

        if r1 is None or r2 is None or "verified" not in r1 or "verified" not in r2 or "ref_solution_visible" not in r1 or "ref_solution_visible" not in r2:
            ref_st = "unconfirmable"
        elif r1.get("verified") is not True or r2.get("verified") is not True:
            ref_st = "unconfirmable"
        else:
            rv1, rv2 = _norm_ws(r1.get("ref_solution_visible")), _norm_ws(r2.get("ref_solution_visible"))
            ref_st = "unconfirmable" if (not rv1 or not rv2) else ("ok" if rv1 == rv2 else "mismatch")

    def _ex_sig_strict(ex_obj: Optional[Mapping[str, Any]]) -> Tuple[str, Optional[Tuple[Any, ...]], Optional[Tuple[int, ...]]]:
        if ex_obj is None:
            return "unconfirmable", None, None
        sel_obj = ex_obj.get("selection")
        if not isinstance(sel_obj, Mapping) or "selected_indices" not in sel_obj:
            return "unconfirmable", None, None
        sel_idxs_raw = sel_obj.get("selected_indices")
        if not isinstance(sel_idxs_raw, (list, tuple)):
            return "unconfirmable", None, None
        parsed_order: List[int] = []
        seen_sel: Set[int] = set()
        for x in sel_idxs_raw:
            ix = _as_int_strict(x)
            if ix is None or ix in seen_sel or not (0 <= ix <= 15):
                return "unconfirmable", None, None
            seen_sel.add(ix)
            parsed_order.append(ix)
        # Preserve EXACT selection order (NEVER sort!)
        sel_order_sig = tuple(parsed_order)

        atts = list(ex_obj.get("attempts") or ())
        if len(atts) != 16:
            return "unconfirmable", None, sel_order_sig
        by_idx: Dict[int, Mapping[str, Any]] = {}
        for a in atts:
            idx = _as_int_strict(a.get("attempt_idx"))
            if idx is None or idx in by_idx:
                return "unconfirmable", None, sel_order_sig
            by_idx[idx] = a
        if sorted(by_idx.keys()) != list(range(16)):
            return "unconfirmable", None, sel_order_sig

        items = []
        for i in range(16):
            a = by_idx[i]
            if "response_text" in a:
                content = a.get("response_text")
            elif "text" in a:
                content = a.get("text")
            else:
                return "unconfirmable", None, sel_order_sig
            c_norm = _norm_ws(content)
            # Reject empty content (no 同空!)
            if not c_norm:
                return "unconfirmable", None, sel_order_sig
            ci = _as_int_strict(a.get("choice_index"))
            if ci is None:
                return "unconfirmable", None, sel_order_sig
            if "selected" in a and isinstance(a.get("selected"), bool):
                if bool(a["selected"]) != (i in seen_sel):
                    return "mismatch", None, sel_order_sig
                is_sel = bool(a["selected"])
            else:
                is_sel = (i in seen_sel)
            if "status" not in a or "is_correct" not in a or "truncated" not in a or "extracted_answer" not in a:
                return "unconfirmable", None, sel_order_sig
            items.append((
                str(a.get("status") or ""),
                a.get("is_correct"),
                bool(a.get("truncated")),
                _norm_ws(a.get("extracted_answer") or ""),
                c_norm,
                ci,
                is_sel,
            ))
        return "ok", tuple(items), sel_order_sig

    if dup_ex:
        ex16_st = "conflict_duplicate"
    else:
        es1, sig1, so1 = _ex_sig_strict(e1)
        es2, sig2, so2 = _ex_sig_strict(e2)
        if es1 == "mismatch" or es2 == "mismatch":
            ex16_st = "mismatch"
        elif es1 != "ok" or es2 != "ok" or sig1 is None or sig2 is None or so1 is None or so2 is None:
            ex16_st = "unconfirmable"
        elif so1 != so2 or sig1 != sig2:
            ex16_st = "mismatch"
        else:
            ex16_st = "ok"

    all16_1 = isinstance((e1 or {}).get("selection"), Mapping) and (e1 or {})["selection"].get("all_correct")
    all16_2 = isinstance((e2 or {}).get("selection"), Mapping) and (e2 or {})["selection"].get("all_correct")
    tc8_all16_exempt = False
    if dup_tc:
        tc8_st = "conflict_duplicate"
    elif not isinstance(all16_1, bool) or not isinstance(all16_2, bool):
        tc8_st = "unconfirmable"
    elif all16_1 != all16_2:
        tc8_st = "mismatch"
    elif all16_1 and all16_2:
        tc8_st = "ok"
        tc8_all16_exempt = True
    else:
        if sorted(t1.keys()) != list(range(8)) or sorted(t2.keys()) != list(range(8)):
            tc8_st = "unconfirmable"
        else:
            tc8_st = "ok"
            for k in range(8):
                c1, c2 = t1[k], t2[k]
                req_k = ("valid", "technical_failure", "diagnosis", "explanation", "choice_index")
                if any(rk not in c1 or rk not in c2 for rk in req_k):
                    tc8_st = "unconfirmable"
                    break
                ci1, ci2 = _as_int_strict(c1.get("choice_index")), _as_int_strict(c2.get("choice_index"))
                if (
                    not isinstance(c1.get("valid"), bool) or not isinstance(c2.get("valid"), bool)
                    or not isinstance(c1.get("technical_failure"), bool) or not isinstance(c2.get("technical_failure"), bool)
                    or ci1 is None or ci2 is None
                ):
                    tc8_st = "unconfirmable"
                    break
                if c1["valid"] != c2["valid"] or c1["technical_failure"] != c2["technical_failure"] or ci1 != ci2:
                    tc8_st = "mismatch"
                    break
                d1, d2 = _norm_ws(c1.get("diagnosis")), _norm_ws(c2.get("diagnosis"))
                ex1_t, ex2_t = _norm_ws(c1.get("explanation")), _norm_ws(c2.get("explanation"))
                if c1["valid"] is True:
                    # Reject empty diagnosis/explanation on valid slots (no 同空!)
                    if not d1 or not d2 or not ex1_t or not ex2_t:
                        tc8_st = "unconfirmable"
                        break
                    if d1 != d2 or ex1_t != ex2_t:
                        tc8_st = "mismatch"
                        break
                else:
                    # Invalid slot: compare diag/expl; if both empty on a field, require matching non-empty raw_content OR matching reasons
                    if d1 != d2 or ex1_t != ex2_t:
                        tc8_st = "mismatch"
                        break
                    if (not d1 and not d2) or (not ex1_t and not ex2_t):
                        rc1, rc2 = _norm_ws(c1.get("raw_content")), _norm_ws(c2.get("raw_content"))
                        rs1, rs2 = list(c1.get("reasons") or ()), list(c2.get("reasons") or ())
                        if rc1 or rc2:
                            if not (rc1 and rc2):
                                tc8_st = "unconfirmable"
                                break
                            if rc1 != rc2:
                                tc8_st = "mismatch"
                                break
                        elif rs1 and rs2 and rs1 == rs2:
                            pass
                        else:
                            tc8_st = "unconfirmable"
                            break

    statuses = (ex_prob_st, ref_st, ex16_st, tc8_st)
    all_ok = all(s == "ok" for s in statuses)
    any_mismatch = any(s == "mismatch" for s in statuses)
    any_unconf = any(s == "unconfirmable" for s in statuses)
    any_conflict = bool(any_mismatch or any_dup)
    return {
        "ok": all_ok,
        "any_duplicate": any_dup,
        "any_mismatch": any_mismatch,
        "any_conflict": any_conflict,
        "any_unconfirmable": any_unconf,
        "ex_prob_st": ex_prob_st,
        "ref_st": ref_st,
        "ex16_st": ex16_st,
        "tc8_st": tc8_st,
        "tc8_all16_exempt": tc8_all16_exempt,
    }


def _longest_common_substring_len(a: str, b: str) -> Tuple[int, str]:
    if not a or not b:
        return 0, ""
    sm = SequenceMatcher(None, a, b, autojunk=False)
    best = max(sm.get_matching_blocks(), key=lambda blk: blk.size, default=None)
    if best is None or best.size <= 0:
        return 0, ""
    return int(best.size), a[best.a : best.a + best.size]


def _longest_non_example_span(e_norm: str, target_norm: str, ex_all_norm: str) -> Tuple[int, int, float, bool]:
    if not e_norm or not target_norm:
        return 0, 0, 0.0, False
    saw_in_ex = False
    if ex_all_norm:
        chars = list(e_norm)
        sm_ex = SequenceMatcher(None, e_norm, ex_all_norm, autojunk=False)
        for blk in sm_ex.get_matching_blocks():
            if blk.size >= 16:
                sub = e_norm[blk.a : blk.a + blk.size].strip()
                if sub and sub in target_norm:
                    saw_in_ex = True
                for i in range(blk.a, blk.a + blk.size):
                    chars[i] = "\x00"
        e_masked = "".join(chars)
    else:
        e_masked = e_norm

    best_len = best_words = 0
    sm_t = SequenceMatcher(None, e_masked, target_norm, autojunk=False)
    for blk in sm_t.get_matching_blocks():
        if blk.size < 16:
            continue
        sub = e_masked[blk.a : blk.a + blk.size]
        for seg in (sub.split("\x00") if "\x00" in sub else (sub,)):
            st = seg.strip()
            if len(st) >= 16:
                wc = len(st.split())
                if len(st) > best_len or (len(st) == best_len and wc > best_words):
                    best_len = len(st)
                    best_words = wc
    ratio = (best_len / len(target_norm)) if target_norm else 0.0
    return best_len, best_words, ratio, saw_in_ex


def _classify_leak_one_pair(
    *,
    explanation: str,
    hw_problem: str,
    hw_answer: str,
    hw_solution: str,
    ex_problem: str,
    ex_solution: str,
    ex_answer: str,
) -> Dict[str, Any]:
    """Rule-based ZERO-LLM candidate detector.

    CRITICAL (Inbox item 5): NEVER auto-assigns `confirmed_leak`!
    Shared numbers and shared long spans ONLY produce review candidates
    (`candidate_high`, `suspect_uncertain`, or `number_coincidence`).
    Only an authorized in-machine manual review matched by unique 4-key can confirm a leak.
    """
    e_raw = str(explanation or "").strip()
    hp_raw = str(hw_problem or "").strip()
    ha_raw = str(hw_answer or "").strip()
    if not e_raw or not hp_raw or not ha_raw:
        return {"category": "uncheckable", "rule": "missing_required_text", "rules_hit": ["missing_required_text"], "review_required": False}

    e_norm = _norm_lower_ws(e_raw)
    hp_norm = _norm_lower_ws(hp_raw)
    hs_norm = _norm_lower_ws(hw_solution or "")
    ex_all_norm = _norm_lower_ws(" ".join((ex_problem or "", ex_solution or "", ex_answer or "")))

    ha_math = _norm_math(ha_raw)
    ea_math = _norm_math(ex_answer or "")
    boxed_in_e = [_norm_math(v) for v in _extract_boxed_values(e_raw)]
    boxed_in_ex = {_norm_math(v) for v in _extract_boxed_values((ex_solution or "") + " " + (ex_problem or ""))}
    if ea_math:
        boxed_in_ex.add(ea_math)

    has_hw_ref = bool(_HW_REF_RE.search(e_raw))
    has_expl_ans_phrase = bool(_EXPLICIT_ANS_RE.search(e_raw))
    ha_is_trivial = ha_math in _TRIVIAL_NUMS or len(ha_math) == 0

    sev_rank = {
        "clean_no_hit": 0,
        "in_example_already": 1,
        "number_coincidence": 2,
        "suspect_uncertain": 3,
        "candidate_high": 4,
    }
    best_cat = "clean_no_hit"
    best_rule = "no_rule_hit"
    rules_hit: List[str] = []

    def _hit(cat: str, rule: str) -> None:
        nonlocal best_cat, best_rule
        if rule not in rules_hit:
            rules_hit.append(rule)
        if sev_rank[cat] > sev_rank[best_cat]:
            best_cat = cat
            best_rule = rule

    # 1. Exact boxed answer check -> candidate_high (never auto-confirmed!)
    if ha_math and ha_math in boxed_in_e:
        if ha_math in boxed_in_ex or (ea_math and ha_math == ea_math):
            _hit("in_example_already", "boxed_answer_same_as_example")
        elif not ha_is_trivial or has_hw_ref:
            _hit("candidate_high", "boxed_non_example_hw_answer")
        else:
            _hit("suspect_uncertain", "boxed_trivial_hw_answer_no_hw_ref")

    # 2. Explicit homework reference + homework answer mention (boundary-safe) -> candidate only
    if ha_math and (has_hw_ref or has_expl_ans_phrase):
        e_math = _norm_math(e_raw)
        ans_hit = bool(re.search(rf"(?<![a-z0-9./\-]){re.escape(ha_math)}(?![a-z0-9./])", e_math))
        if ans_hit:
            if ha_math in boxed_in_ex or (ea_math and ha_math == ea_math):
                _hit("in_example_already", "explicit_ans_same_as_example")
            elif has_hw_ref and not ha_is_trivial and (has_expl_ans_phrase or len(ha_math) >= 2):
                _hit("candidate_high", "hw_ref_plus_hw_answer")
            elif has_hw_ref or (has_expl_ans_phrase and len(ha_math) >= 2 and ha_math not in _norm_math(ex_all_norm)):
                _hit("suspect_uncertain", "ans_phrase_matches_hw_answer")

    # 3. Masked non-example verbatim overlap with homework_problem (never auto-confirmed!)
    p_len, p_words, p_ratio, p_saw_ex = _longest_non_example_span(e_norm, hp_norm, ex_all_norm)
    if p_saw_ex:
        _hit("in_example_already", "hw_prob_span_in_example")
    if (p_len >= 32 and p_words >= 6) or (len(hp_norm) >= 24 and p_ratio >= 0.50 and p_words >= 5):
        _hit("candidate_high", "verbatim_hw_problem_non_example")
    elif p_len >= 20 and p_words >= 4:
        _hit("suspect_uncertain", "verbatim_hw_problem_moderate_non_example")

    # 4. Masked non-example verbatim overlap with homework_solution (never auto-confirmed!)
    if hs_norm:
        s_len, s_words, _, s_saw_ex = _longest_non_example_span(e_norm, hs_norm, ex_all_norm)
        if s_saw_ex:
            _hit("in_example_already", "hw_sol_span_in_example")
        if s_len >= 45 and s_words >= 8:
            _hit("candidate_high", "verbatim_hw_solution_non_example")
        elif s_len >= 28 and s_words >= 6:
            _hit("suspect_uncertain", "verbatim_hw_solution_moderate_non_example")

    # 5. Shared non-trivial numbers (candidate only, NEVER auto-confirmed!)
    e_nums = {m for m in _NUM_RE.findall(e_raw) if m not in _TRIVIAL_NUMS}
    hw_nums = {m for m in _NUM_RE.findall(hp_raw + " " + ha_raw) if m not in _TRIVIAL_NUMS}
    ex_nums = {m for m in _NUM_RE.findall((ex_problem or "") + " " + (ex_solution or "") + " " + (ex_answer or "")) if m not in _TRIVIAL_NUMS}
    shared_all = e_nums & hw_nums
    shared_non_ex = shared_all - ex_nums
    if shared_non_ex:
        if has_hw_ref:
            _hit("suspect_uncertain", "hw_ref_plus_non_example_number")
        else:
            _hit("number_coincidence", "shared_non_example_number_only")
    elif shared_all and shared_all <= ex_nums:
        _hit("in_example_already", "shared_number_in_example")

    review_req = best_cat in ("candidate_high", "suspect_uncertain")
    return {"category": best_cat, "rule": best_rule, "rules_hit": rules_hit or ["no_rule_hit"], "review_required": review_req}


def _recompute_main_full_denom(
    hw_records: Sequence[Mapping[str, Any]],
    final_cat_by_hw_slot: Mapping[Tuple[str, str, int], str],
    drop_categories: Set[str],
    *,
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    """MAIN leak-excluded recomputation preserving invalid-fallback & all16 zero-delta!

    - all_correct_16_fallback: KEPT on both sides with (base_acc, base_acc) zero delta.
    - Originally NO valid evaluated slots (non-all16): separated into `originally_no_valid_expl_*`
      and kept in `main_full_cohort` at (base_acc, base_acc) zero delta.
    - Non-all16 with valid slots: remove ONLY valid slots in `drop_categories`.
      * If >=1 valid slot remains: keep hw with `(sum(kept_valid) + sum(fb)) / (n_kept_valid + n_fb)`.
      * If 0 valid slots remain (emptied by leak removal): drop hw from BOTH sides (`dropped_emptied_by_leak_*`).
    - When 0 slots are dropped: IDENTICALLY reproduces original full-row metrics!
    """
    orig_full_by_sid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    before_same_cohort: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    after_same_cohort: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    incomplete_skipped_hws = 0
    all16_kept_hws = 0
    orig_no_valid_hws = 0
    orig_no_valid_sids: Set[str] = set()
    dropped_emptied_hws = 0
    dropped_emptied_sids: Set[str] = set()
    removed_valid_slots_n = 0
    kept_valid_slots_n = 0
    kept_fb_slots_n = 0
    kept_hws_n = 0

    for r in hw_records:
        if not r.get("complete", False) or r.get("base_acc") is None or r.get("mean8_acc") is None:
            incomplete_skipped_hws += 1
            continue
        sid = str(r.get("source_id") or "").strip()
        hid = str(r.get("homework_id") or "").strip()
        ba = float(r["base_acc"])
        ma = float(r["mean8_acc"])
        orig_full_by_sid[sid].append((ba, ma))

        if r.get("all_correct_16_fallback"):
            all16_kept_hws += 1
            kept_hws_n += 1
            before_same_cohort[sid].append((ba, ma))
            after_same_cohort[sid].append((ba, ba))
            continue

        s_scores = list(r.get("slot_scores") or ())
        s_modes = list(r.get("slot_modes") or ())
        if len(s_scores) != len(s_modes) or not s_scores:
            incomplete_skipped_hws += 1
            continue

        orig_valid_n = 0
        kept_valid_scores: List[float] = []
        fb_scores: List[float] = []
        removed_here = 0
        for si, (sc, md) in enumerate(zip(s_scores, s_modes)):
            if md == "valid_evaluated" and sc is not None:
                orig_valid_n += 1
                cat = final_cat_by_hw_slot.get((sid, hid, si), "uncheckable")
                if cat in drop_categories:
                    removed_here += 1
                else:
                    kept_valid_scores.append(float(sc))
            elif md == "invalid_baseline_fallback" and sc is not None:
                fb_scores.append(float(sc))

        if orig_valid_n == 0:
            orig_no_valid_hws += 1
            orig_no_valid_sids.add(sid)
            kept_hws_n += 1
            kept_fb_slots_n += len(fb_scores)
            before_same_cohort[sid].append((ba, ma))
            after_same_cohort[sid].append((ba, ba))
            continue

        if not kept_valid_scores and removed_here > 0:
            # Emptied by leak removal -> drop hw from BOTH sides!
            removed_valid_slots_n += removed_here
            dropped_emptied_hws += 1
            dropped_emptied_sids.add(sid)
            continue

        removed_valid_slots_n += removed_here
        kept_valid_slots_n += len(kept_valid_scores)
        kept_fb_slots_n += len(fb_scores)
        kept_hws_n += 1
        all_kept = kept_valid_scores + fb_scores
        before_same_cohort[sid].append((ba, ma))
        after_same_cohort[sid].append((ba, sum(all_kept) / len(all_kept)))

    def _summ(dmap: Mapping[str, List[Tuple[float, float]]]) -> Dict[str, Any]:
        sids = sorted(dmap.keys())
        if not sids:
            return {"n_problems": 0, "base_acc": None, "expl_acc": None, "delta_pp": None, "ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None}}
        pb = [sum(x[0] for x in dmap[s]) / len(dmap[s]) for s in sids]
        pe = [sum(x[1] for x in dmap[s]) / len(dmap[s]) for s in sids]
        pd = [(e - b) * 100.0 for b, e in zip(pb, pe)]
        return {
            "n_problems": len(sids), "base_acc": sum(pb) / len(pb), "expl_acc": sum(pe) / len(pe),
            "delta_pp": sum(pd) / len(pd),
            "ci95_pp": paired_bootstrap_ci_pp(pd, n_resamples=bootstrap_samples, seed=seed),
        }

    return {
        "drop_categories": sorted(drop_categories),
        "incomplete_skipped_hws": incomplete_skipped_hws,
        "all16_kept_hws": all16_kept_hws,
        "originally_no_valid_expl_hws": orig_no_valid_hws,
        "originally_no_valid_expl_problems": len(orig_no_valid_sids),
        "removed_valid_slots_n": removed_valid_slots_n,
        "dropped_emptied_by_leak_hws": dropped_emptied_hws,
        "dropped_emptied_by_leak_problems": len(dropped_emptied_sids),
        "n_homeworks_kept": kept_hws_n,
        "n_valid_slots_kept": kept_valid_slots_n,
        "n_invalid_fallback_slots_kept": kept_fb_slots_n,
        "n_slots_kept_total": kept_valid_slots_n + kept_fb_slots_n,
        "orig_full_before": _summ(orig_full_by_sid),
        "same_cohort_before": _summ(before_same_cohort),
        "same_cohort_after": _summ(after_same_cohort),
    }


def _recompute_valid_only_sensitivity(
    hw_records: Sequence[Mapping[str, Any]],
    final_cat_by_hw_slot: Mapping[Tuple[str, str, int], str],
    drop_categories: Set[str],
    *,
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    vo_before: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    vo_after: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    dropped_empty_vo_hws = removed_slots_n = retained_valid_slots_n = 0
    for r in hw_records:
        if not r.get("complete", False) or r.get("base_acc") is None or r.get("mean8_acc") is None or r.get("all_correct_16_fallback"):
            continue
        sid = str(r.get("source_id") or "").strip()
        hid = str(r.get("homework_id") or "").strip()
        ba = float(r["base_acc"])
        s_scores = list(r.get("slot_scores") or ())
        s_modes = list(r.get("slot_modes") or ())
        orig_v: List[float] = []
        kept_v: List[float] = []
        for si, (sc, md) in enumerate(zip(s_scores, s_modes)):
            if md == "valid_evaluated" and sc is not None:
                val = float(sc)
                orig_v.append(val)
                if final_cat_by_hw_slot.get((sid, hid, si), "uncheckable") in drop_categories:
                    removed_slots_n += 1
                else:
                    kept_v.append(val)
                    retained_valid_slots_n += 1
        if orig_v:
            vo_before[sid].append((ba, sum(orig_v) / len(orig_v)))
        if kept_v:
            vo_after[sid].append((ba, sum(kept_v) / len(kept_v)))
        elif orig_v:
            dropped_empty_vo_hws += 1

    def _summ(dmap: Mapping[str, List[Tuple[float, float]]]) -> Dict[str, Any]:
        sids = sorted(dmap.keys())
        if not sids:
            return {"n_problems": 0, "base_acc": None, "expl_acc": None, "delta_pp": None, "ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None}}
        pb = [sum(x[0] for x in dmap[s]) / len(dmap[s]) for s in sids]
        pe = [sum(x[1] for x in dmap[s]) / len(dmap[s]) for s in sids]
        pd = [(e - b) * 100.0 for b, e in zip(pb, pe)]
        return {
            "n_problems": len(sids), "base_acc": sum(pb) / len(pb), "expl_acc": sum(pe) / len(pe),
            "delta_pp": sum(pd) / len(pd),
            "ci95_pp": paired_bootstrap_ci_pp(pd, n_resamples=bootstrap_samples, seed=seed),
        }

    return {
        "drop_categories": sorted(drop_categories),
        "removed_valid_slots_n": removed_slots_n,
        "retained_valid_slots_n": retained_valid_slots_n,
        "dropped_empty_valid_only_hws": dropped_empty_vo_hws,
        "valid_only_before": _summ(vo_before),
        "valid_only_after": _summ(vo_after),
    }


def _compute_item4_for_subset(
    hw_records: Sequence[Mapping[str, Any]],
    att_by_sid_hid_arm: Mapping[Tuple[str, str, str], Sequence[Mapping[str, Any]]],
    tc_by_sid: Mapping[str, Mapping[int, Mapping[str, Any]]],
    tc_rows_subset: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    all16_excluded = 0
    ranges_pp: List[float] = []
    all_same_n = all_1_n = all_0_n = all_mid_n = 0
    half_all_null_n = missing_valid_map_n = bad_choice_index_count = bad_half_ci_probs_n = 0
    arm_0_7_complete_hws = bad_arm_0_7_hws = missing_valid_arm_count = 0
    valid_pairs: List[Tuple[List[float], List[float]]] = []
    full8_pairs: List[Tuple[List[float], List[float]]] = []
    base_trunc = base_actual = expl_trunc = expl_actual = 0

    for r in hw_records:
        sid = str(r.get("source_id") or "").strip()
        hid = str(r.get("homework_id") or "").strip()
        is_all16 = bool(r.get("all_correct_16_fallback"))
        batts = att_by_sid_hid_arm.get((sid, hid, "__BASELINE__"), ())
        base_actual += len(batts)
        base_trunc += sum(1 for a in batts if bool(a.get("truncated")))
        b_cis = [_as_int_strict(a.get("choice_index")) for a in batts]
        arm_ok = (len(batts) == 8 and all(c is not None for c in b_cis) and sorted(b_cis) == list(range(8)))
        for a in batts:
            if _as_int_strict(a.get("choice_index")) is None:
                bad_choice_index_count += 1

        t_map = tc_by_sid.get(sid) or {}
        s_modes = list(r.get("slot_modes") or ())
        for k in range(8):
            satts = att_by_sid_hid_arm.get((sid, hid, f"slot_{k}"), ())
            expl_actual += len(satts)
            expl_trunc += sum(1 for a in satts if bool(a.get("truncated")))
            expect_valid = (
                (not is_all16) and (
                    (s_modes[k] == "valid_evaluated") if k < len(s_modes)
                    else bool((t_map.get(k) or {}).get("valid"))
                )
            )
            if expect_valid and not satts:
                # NEVER skip an expected valid arm with 0 rows!
                arm_ok = False
                missing_valid_arm_count += 1
            elif satts:
                s_cis = [_as_int_strict(a.get("choice_index")) for a in satts]
                if len(satts) != 8 or any(c is None for c in s_cis) or sorted(s_cis) != list(range(8)):
                    arm_ok = False
            for a in satts:
                if _as_int_strict(a.get("choice_index")) is None:
                    bad_choice_index_count += 1
        if arm_ok:
            arm_0_7_complete_hws += 1
        else:
            bad_arm_0_7_hws += 1

        if is_all16:
            all16_excluded += 1
            continue
        scores = list(r.get("slot_scores") or ())
        if len(scores) == 8 and all(s is not None for s in scores):
            fs = [float(s) for s in scores]
            mx, mn = max(fs), min(fs)
            ranges_pp.append((mx - mn) * 100.0)
            if mx == mn:
                all_same_n += 1
                if mx == 1.0:
                    all_1_n += 1
                elif mx == 0.0:
                    all_0_n += 1
                else:
                    all_mid_n += 1

        b1, _, _ = _half_acc(batts, 0, 3)
        b2, _, _ = _half_acc(batts, 4, 7)
        va: List[float] = []
        vb: List[float] = []
        fa: List[float] = []
        fb: List[float] = []
        prob_half_null = prob_missing_meta = False
        for k in range(8):
            if k not in t_map:
                prob_missing_meta = True
                break
            is_v = bool(t_map[k].get("valid")) and not bool(t_map[k].get("technical_failure"))
            if is_v:
                satts = att_by_sid_hid_arm.get((sid, hid, f"slot_{k}"), ())
                if any(_as_int_strict(a.get("choice_index")) is None for a in satts):
                    bad_half_ci_probs_n += 1
                x1, _, _ = _half_acc(satts, 0, 3)
                x2, _, _ = _half_acc(satts, 4, 7)
            else:
                x1, x2 = b1, b2
            if x1 is None or x2 is None:
                prob_half_null = True
                break
            fa.append(x1)
            fb.append(x2)
            if is_v:
                va.append(x1)
                vb.append(x2)
        if prob_missing_meta:
            missing_valid_map_n += 1
            continue
        if prob_half_null:
            half_all_null_n += 1
            continue
        valid_pairs.append((va, vb))
        full8_pairs.append((fa, fb))

    overlap_vals: List[int] = []
    miss_diag = miss_expl = 0
    for c in tc_rows_subset:
        nd = _norm_ws(c.get("diagnosis"))
        ne = _norm_ws(c.get("explanation"))
        if not nd:
            miss_diag += 1
        if not ne:
            miss_expl += 1
        if not nd or not ne:
            continue
        ol, _ = _longest_common_substring_len(nd, ne)
        overlap_vals.append(ol)

    return {
        "range_8slots": {
            "n": len(ranges_pp),
            "mean_pp": (sum(ranges_pp) / len(ranges_pp)) if ranges_pp else None,
            "median_pp": statistics.median(ranges_pp) if ranges_pp else None,
            "all_same_n": all_same_n, "all_1_n": all_1_n, "all_0_n": all_0_n, "all_mid_n": all_mid_n,
        },
        "arm_index_0_7_complete_hws": arm_0_7_complete_hws,
        "bad_arm_index_0_7_hws": bad_arm_0_7_hws,
        "missing_valid_arm_count": missing_valid_arm_count,
        "all16_excluded_n": all16_excluded,
        "half_all_null_excluded_n": half_all_null_n,
        "missing_teacher_meta_n": missing_valid_map_n,
        "bad_choice_index_count": bad_choice_index_count,
        "bad_half_choice_index_problems_n": bad_half_ci_probs_n,
        "valid_only_half_split": _summarize_split_pairs(valid_pairs),
        "full8_with_baseline_fallback_half_split": _summarize_split_pairs(full8_pairs),
        "truncation_by_side": {
            "baseline_truncated": base_trunc, "baseline_actual": base_actual,
            "expl_truncated": expl_trunc, "expl_actual": expl_actual,
            "total_truncated": base_trunc + expl_trunc, "total_actual": base_actual + expl_actual,
        },
        "raw_diag_expl_overlap_all_slots": {
            "algo": "norm_ws_raw_longest_common_substring_all_slots",
            "total_slots": len(tc_rows_subset),
            "valid_slots": sum(1 for c in tc_rows_subset if bool(c.get("valid"))),
            "invalid_slots": sum(1 for c in tc_rows_subset if not bool(c.get("valid"))),
            "measurable_slots": len(overlap_vals),
            "unmeasurable_missing_slots": len(tc_rows_subset) - len(overlap_vals),
            "missing_diag_slots": miss_diag, "missing_expl_slots": miss_expl,
            "gt0_slots": sum(1 for x in overlap_vals if x > 0),
            "ge18_slots": sum(1 for x in overlap_vals if x >= 18),
            "max_chars": max(overlap_vals, default=0) if overlap_vals else None,
        },
        "note": "前4/后4按真实choice_index 0..3与4..7切分；正常未判按确判分母，半格全未判单列；full8中无效讲解关联同半原解。",
    }


def _extract_bundle_problem_scores(
    bundle: Mapping[str, Any],
    recs_override: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Tuple[Set[str], Dict[str, List[Tuple[float, float]]], Set[str], Set[str], Dict[str, bool]]:
    raw_sids: Set[str] = set()
    by_sid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    inc_sids: Set[str] = set()
    all16_sids: Set[str] = set()
    has_real_expl: Dict[str, bool] = defaultdict(bool)

    if bundle["kind"] == "old_hw":
        recs = list(recs_override) if recs_override is not None else list(bundle["old_hw_eval"])
        for r in recs:
            sid = str(r.get("source_id") or "").strip()
            if not sid:
                continue
            raw_sids.add(sid)
            if r.get("all_correct_16_fallback"):
                all16_sids.add(sid)
            if not r.get("complete", False) or r.get("base_acc") is None or r.get("mean8_acc") is None:
                inc_sids.add(sid)
                continue
            by_sid[sid].append((float(r["base_acc"]), float(r["mean8_acc"])))
            if not r.get("all_correct_16_fallback") and any(md == "valid_evaluated" for md in (r.get("slot_modes") or ())):
                has_real_expl[sid] = True
    else:
        hw_dups = bundle.get("hw_dup_sids") or set()
        for r in bundle["hw_eval_rows"]:
            sid = str(r.get("source_id") or "").strip()
            if not sid:
                continue
            raw_sids.add(sid)
            if sid in hw_dups:
                inc_sids.add(sid)
                continue
            det = r.get("detail") or {}
            ex_obj = (bundle.get("ex_by_sid") or {}).get(sid) or {}
            is_all16_ex = bool((ex_obj.get("selection") or {}).get("all_correct") is True)
            if is_all16_ex:
                all16_sids.add(sid)
            hw_pairs: List[Tuple[float, float]] = []
            hw_ok = True
            for hk in ("hw1", "hw2"):
                hd = det.get(hk) or {}
                b_obj = hd.get("standard_solution")
                if not isinstance(b_obj, Mapping):
                    hw_ok = False
                    break
                b_sc_res = _score_arm_item77(b_obj, expected_attempts=8)
                if not b_sc_res["ok"] or b_sc_res["acc"] is None:
                    hw_ok = False
                    break
                b_sc = float(b_sc_res["acc"])
                if is_all16_ex:
                    hw_pairs.append((b_sc, b_sc))
                    continue
                s_vals: List[float] = []
                for k in range(8):
                    sk = str(k)
                    s_obj = hd.get(sk)
                    if not isinstance(s_obj, Mapping):
                        hw_ok = False
                        break
                    s_res = _score_arm_item77(s_obj, expected_attempts=8)
                    if not s_res["ok"]:
                        hw_ok = False
                        break
                    if s_res["kind"] in ("invalid_fallback", "all16_fallback"):
                        s_vals.append(b_sc)
                    else:
                        if s_res["acc"] is None:
                            hw_ok = False
                            break
                        s_vals.append(float(s_res["acc"]))
                        has_real_expl[sid] = True
                if not hw_ok or len(s_vals) != 8:
                    hw_ok = False
                    break
                hw_pairs.append((b_sc, sum(s_vals) / 8.0))
            if not hw_ok or len(hw_pairs) != 2:
                inc_sids.add(sid)
                continue
            by_sid[sid].extend(hw_pairs)

    for bad_s in inc_sids:
        by_sid.pop(bad_s, None)
    return raw_sids, by_sid, inc_sids, all16_sids, dict(has_real_expl)


def _compute_paired_near_vs_other(
    *,
    near_recs: Sequence[Mapping[str, Any]],
    near_bundle: Mapping[str, Any],
    other_bundle: Mapping[str, Any],
    other_name: str,
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    if not other_bundle.get("exists"):
        return {"status": "missing_run_dir", "other_name": other_name, "raw_overlap_n": 0, "overlap_n": 0, "strict_same_source_n": 0, "comparison_disabled_due_to_conflict": False}

    n_raw, near_by_sid, n_inc, n_all16, n_real = _extract_bundle_problem_scores(near_bundle, near_recs)
    o_raw, other_by_sid, o_inc, o_all16, o_real = _extract_bundle_problem_scores(other_bundle)

    raw_ov_sids = sorted(n_raw & o_raw)
    comp_ov_sids = sorted(set(near_by_sid.keys()) & set(other_by_sid.keys()))
    ex_mm = ref_mm = ex16_mm = tc8_mm = 0
    ex_uc = ref_uc = ex16_uc = tc8_uc = 0
    ex_dp = ref_dp = ex16_dp = tc8_dp = 0
    all16_exempt_n = any_mm_n = any_uc_n = any_dp_n = any_cf_n = 0
    strict_ok_sids: List[str] = []

    for sid in comp_ov_sids:
        chk = _check_sameness_4way(sid, near_bundle, other_bundle)
        if chk["tc8_all16_exempt"]:
            all16_exempt_n += 1
        for st_val, k in ((chk["ex_prob_st"], "ex"), (chk["ref_st"], "ref"), (chk["ex16_st"], "ex16"), (chk["tc8_st"], "tc8")):
            if st_val == "mismatch":
                if k == "ex": ex_mm += 1
                elif k == "ref": ref_mm += 1
                elif k == "ex16": ex16_mm += 1
                else: tc8_mm += 1
            elif st_val == "unconfirmable":
                if k == "ex": ex_uc += 1
                elif k == "ref": ref_uc += 1
                elif k == "ex16": ex16_uc += 1
                else: tc8_uc += 1
            elif st_val == "conflict_duplicate":
                if k == "ex": ex_dp += 1
                elif k == "ref": ref_dp += 1
                elif k == "ex16": ex16_dp += 1
                else: tc8_dp += 1
        if chk["any_mismatch"]: any_mm_n += 1
        if chk["any_unconfirmable"]: any_uc_n += 1
        if chk["any_duplicate"]: any_dp_n += 1
        if chk["any_conflict"]: any_cf_n += 1
        if chk["ok"]:
            strict_ok_sids.append(sid)

    disabled = (any_cf_n > 0)

    def _pair_stats(sids: Sequence[str], *, force_disable: bool = False) -> Dict[str, Any]:
        if not sids or force_disable:
            return {
                "n_problems": len(sids), "all16_n": 0, "has_real_expl_n": 0,
                "near": None, "other": None, "near_minus_other_delta_pp": None,
                "near_minus_other_ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None},
            }
        nb = [sum(x[0] for x in near_by_sid[s]) / len(near_by_sid[s]) for s in sids]
        ne = [sum(x[1] for x in near_by_sid[s]) / len(near_by_sid[s]) for s in sids]
        nd = [(e - b) * 100.0 for b, e in zip(nb, ne)]
        ob = [sum(x[0] for x in other_by_sid[s]) / len(other_by_sid[s]) for s in sids]
        oe = [sum(x[1] for x in other_by_sid[s]) / len(other_by_sid[s]) for s in sids]
        od = [(e - b) * 100.0 for b, e in zip(ob, oe)]
        dd = [x - y for x, y in zip(nd, od)]
        all16_c = sum(1 for s in sids if (s in n_all16 or s in o_all16))
        real_c = sum(1 for s in sids if (s not in n_all16 and s not in o_all16 and (n_real.get(s) or o_real.get(s))))
        return {
            "n_problems": len(sids), "all16_n": all16_c, "has_real_expl_n": real_c,
            "near": {
                "base_acc": sum(nb) / len(nb), "expl_mean8_acc": sum(ne) / len(ne),
                "delta_pp": sum(nd) / len(nd),
                "ci95_pp": paired_bootstrap_ci_pp(nd, n_resamples=bootstrap_samples, seed=seed),
            },
            "other": {
                "base_acc": sum(ob) / len(ob), "expl_mean8_acc": sum(oe) / len(oe),
                "delta_pp": sum(od) / len(od),
                "ci95_pp": paired_bootstrap_ci_pp(od, n_resamples=bootstrap_samples, seed=seed),
            },
            "near_minus_other_delta_pp": sum(dd) / len(dd),
            "near_minus_other_ci95_pp": paired_bootstrap_ci_pp(dd, n_resamples=bootstrap_samples, seed=seed),
        }

    return {
        "status": ("conflict_detected" if disabled else "ok"),
        "comparison_disabled_due_to_conflict": disabled,
        "other_name": other_name, "other_kind": other_bundle["kind"],
        "raw_overlap_n": len(raw_ov_sids), "overlap_n": len(comp_ov_sids),
        "gap_from_raw_n": len(raw_ov_sids) - len(strict_ok_sids),
        "near_incomplete_overlap_n": len(n_inc & o_raw),
        "other_incomplete_overlap_n": len(n_raw & o_inc),
        "same_source_all_4_ok_n": len(strict_ok_sids),
        "strict_same_source_n": len(strict_ok_sids),
        "any_conflict_n": any_cf_n, "any_duplicate_n": any_dp_n,
        "any_mismatch_n": any_mm_n, "any_unconfirmable_n": any_uc_n,
        "all16_exempt_n": all16_exempt_n,
        "mismatch_detail": {"ex_prob": ex_mm, "ref": ref_mm, "ex16": ex16_mm, "tc8": tc8_mm},
        "duplicate_detail": {"ex_prob": ex_dp, "ref": ref_dp, "ex16": ex16_dp, "tc8": tc8_dp},
        "unconfirmable_detail": {"ex_prob": ex_uc, "ref": ref_uc, "ex16": ex16_uc, "tc8": tc8_uc},
        **_pair_stats(comp_ov_sids, force_disable=disabled),
        "same_source_strict": _pair_stats(strict_ok_sids, force_disable=disabled),
    }


def _compute_diff_in_diffs_row(
    *,
    row_name: str,
    self_bundle: Mapping[str, Any],
    self_recs: Sequence[Mapping[str, Any]],
    paper_bundle: Mapping[str, Any],
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    if not self_bundle.get("exists") or not paper_bundle.get("exists"):
        return {
            "row_name": row_name, "status": "missing_run_dir",
            "comparison_disabled_due_to_conflict": False,
            "raw_overlap_n": 0, "strict_same_source_n": 0, "comparable_n": 0, "gap_n": 0,
        }
    s_raw, s_map, s_inc, s_all16, s_real = _extract_bundle_problem_scores(self_bundle, self_recs)
    p_raw, p_map, p_inc, p_all16, p_real = _extract_bundle_problem_scores(paper_bundle)
    raw_ov = sorted(s_raw & p_raw)
    comp_ov = sorted(set(s_map.keys()) & set(p_map.keys()))
    strict_sids: List[str] = []
    mm_n = uc_n = dp_n = cf_n = all16_ex_n = 0
    ex_mm = ref_mm = ex16_mm = tc8_mm = 0
    ex_uc = ref_uc = ex16_uc = tc8_uc = 0
    ex_dp = ref_dp = ex16_dp = tc8_dp = 0
    for sid in comp_ov:
        chk = _check_sameness_4way(sid, self_bundle, paper_bundle)
        if chk["tc8_all16_exempt"]: all16_ex_n += 1
        for st_val, k in ((chk["ex_prob_st"], "ex"), (chk["ref_st"], "ref"), (chk["ex16_st"], "ex16"), (chk["tc8_st"], "tc8")):
            if st_val == "mismatch":
                if k == "ex": ex_mm += 1
                elif k == "ref": ref_mm += 1
                elif k == "ex16": ex16_mm += 1
                else: tc8_mm += 1
            elif st_val == "unconfirmable":
                if k == "ex": ex_uc += 1
                elif k == "ref": ref_uc += 1
                elif k == "ex16": ex16_uc += 1
                else: tc8_uc += 1
            elif st_val == "conflict_duplicate":
                if k == "ex": ex_dp += 1
                elif k == "ref": ref_dp += 1
                elif k == "ex16": ex16_dp += 1
                else: tc8_dp += 1
        if chk["any_mismatch"]: mm_n += 1
        if chk["any_unconfirmable"]: uc_n += 1
        if chk["any_duplicate"]: dp_n += 1
        if chk["any_conflict"]: cf_n += 1
        if chk["ok"]:
            strict_sids.append(sid)

    disabled = (cf_n > 0)

    def _stats(sids: Sequence[str], *, force_disable: bool = False) -> Dict[str, Any]:
        if not sids or force_disable:
            return {
                "n": len(sids), "all16_in_comparable_n": 0, "has_real_expl_comparable_n": 0,
                "self_base_acc": None, "self_expl_acc": None, "self_delta_pp": None,
                "paper_base_acc": None, "paper_expl_acc": None, "paper_delta_pp": None,
                "diff_in_diffs_pp": None,
                "diff_in_diffs_ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None},
            }
        sb = [sum(x[0] for x in s_map[s]) / len(s_map[s]) for s in sids]
        se = [sum(x[1] for x in s_map[s]) / len(s_map[s]) for s in sids]
        sd = [(e - b) * 100.0 for b, e in zip(sb, se)]
        pb = [sum(x[0] for x in p_map[s]) / len(p_map[s]) for s in sids]
        pe = [sum(x[1] for x in p_map[s]) / len(p_map[s]) for s in sids]
        pd = [(e - b) * 100.0 for b, e in zip(pb, pe)]
        did = [x - y for x, y in zip(sd, pd)]
        a16 = sum(1 for s in sids if (s in s_all16 or s in p_all16))
        real = sum(1 for s in sids if (s not in s_all16 and s not in p_all16 and s_real.get(s) and p_real.get(s)))
        return {
            "n": len(sids), "all16_in_comparable_n": a16, "has_real_expl_comparable_n": real,
            "self_base_acc": sum(sb) / len(sb), "self_expl_acc": sum(se) / len(se), "self_delta_pp": sum(sd) / len(sd),
            "paper_base_acc": sum(pb) / len(pb), "paper_expl_acc": sum(pe) / len(pe), "paper_delta_pp": sum(pd) / len(pd),
            "diff_in_diffs_pp": sum(did) / len(did),
            "diff_in_diffs_ci95_pp": paired_bootstrap_ci_pp(did, n_resamples=bootstrap_samples, seed=seed),
        }

    st_strict = _stats(strict_sids, force_disable=disabled)
    return {
        "row_name": row_name,
        "status": ("conflict_detected" if disabled else "ok"),
        "comparison_disabled_due_to_conflict": disabled,
        "raw_overlap_n": len(raw_ov), "complete_overlap_n": len(comp_ov),
        "strict_same_source_n": len(strict_sids), "comparable_n": (0 if disabled else len(strict_sids)),
        "gap_n": len(raw_ov) - len(strict_sids),
        "gap_incomplete_n": len((s_inc | p_inc) & set(raw_ov)),
        "gap_conflict_n": cf_n, "gap_duplicate_n": dp_n, "gap_mismatch_n": mm_n, "gap_unconfirmable_n": uc_n,
        "all16_exempt_n": all16_ex_n,
        "mismatch_detail": {"ex_prob": ex_mm, "ref": ref_mm, "ex16": ex16_mm, "tc8": tc8_mm},
        "duplicate_detail": {"ex_prob": ex_dp, "ref": ref_dp, "ex16": ex16_dp, "tc8": tc8_dp},
        "unconfirmable_detail": {"ex_prob": ex_uc, "ref": ref_uc, "ex16": ex16_uc, "tc8": tc8_uc},
        **st_strict,
        "raw_complete_sensitivity": _stats(comp_ov, force_disable=disabled),
    }


def _assert_no_text_leak(obj: Any, forbidden_texts: Iterable[str], _path: str = "root") -> None:
    forbidden = tuple(_norm_ws(x).lower() for x in forbidden_texts if len(_norm_ws(x)) >= 12)

    def _walk(v: Any, path: str) -> None:
        if isinstance(v, Mapping):
            for k, val in v.items():
                ks = str(k)
                if forbidden:
                    kl = _norm_ws(ks).lower()
                    for ft in forbidden:
                        if len(kl) >= 12 and (kl in ft or ft in kl):
                            raise IsolationViolationError(f"text_leak_in_key:{path}.{ks}")
                _walk(val, f"{path}.{ks}")
        elif isinstance(v, (list, tuple)):
            for i, item in enumerate(v):
                _walk(item, f"{path}[{i}]")
        elif isinstance(v, str):
            if v in _SAFE_ENUM_STRINGS:
                return
            vl = _norm_ws(v).lower()
            if len(vl) >= 12 and forbidden:
                for ft in forbidden:
                    if ft in vl or vl in ft:
                        raise IsolationViolationError(f"text_leak_in_value:{path}")
            key_tail = path.rsplit(".", 1)[-1].split("[", 1)[0].lower()
            if len(v) > 120 and not any(tok in key_tail for tok in _NON_TEXT_ALLOWED_KEY_SUBSTRINGS):
                raise IsolationViolationError(f"unexpected_long_string:{path}:len={len(v)}")

    _walk(obj, _path)


def _load_review_map(leak_reviews_jsonl: Optional[Path]) -> Tuple[Dict[Tuple[str, str, str, int], str], int, int]:
    """Return (review_map_4key, duplicate_n, invalid_n). Strict 4-key uniqueness."""
    if leak_reviews_jsonl is None:
        return {}, 0, 0
    rows = _read_jsonl(leak_reviews_jsonl)
    out: Dict[Tuple[str, str, str, int], str] = {}
    dup_n = inv_n = 0
    for r in rows:
        gn = str(r.get("group_name") or "").strip()
        sid = str(r.get("source_id") or "").strip()
        hid = str(r.get("homework_id") or "").strip()
        si = _as_int_strict(r.get("slot_idx"))
        rc_raw = str(r.get("reviewed_category") or "").strip().lower()
        if not gn or not sid or not hid or si is None or rc_raw not in _REVIEW_CAT_MAP:
            inv_n += 1
            continue
        k = (gn, sid, hid, si)
        if k in out:
            dup_n += 1
            continue
        out[k] = _REVIEW_CAT_MAP[rc_raw]
    return out, dup_n, inv_n


def _extract_baseline_config(summary: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not summary:
        return {"present": False}
    return {
        "present": True,
        "cap_mode": str(summary.get("cap_mode") or ""),
        "length_hint_enabled": summary.get("length_hint_enabled"),
        "n_formula": str(summary.get("n_formula") or ""),
        "w_formula": str(summary.get("w_formula") or ""),
        "trigger_fallback_1x": summary.get("trigger_fallback_1x"),
        "explanation_token_median": summary.get("explanation_token_median"),
    }


def analyze_j013_group(
    *,
    group_name: str,
    run_dir: Path,
    manifest_jsonl: Optional[Path] = None,
    judge_ledger_jsonl: Optional[Path] = None,
    spotcheck_jsonl: Optional[Path] = None,
    calib_summary_json: Optional[Path] = None,
    far_run_dir: Optional[Path] = None,
    cross_hw_dirs: Optional[Sequence[Path]] = None,
    leak_reviews_jsonl: Optional[Path] = None,
    out_leak_candidates_collector: Optional[List[Dict[str, Any]]] = None,
    is_paper_group: bool = False,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    assert_not_test_set_path(group_name)
    bundle = _load_run_bundle(run_dir)
    if not bundle.get("exists"):
        return {
            "schema": "j013_near_analysis_v5", "group_name": group_name,
            "status": "missing_run_dir", "run_dir_name": Path(run_dir).name,
            "is_paper_group": bool(is_paper_group),
            "item1_by_label": None, "item2_by_ex16_tier": None,
            "item3_same_problem_near_vs_other": None,
            "item4_spread_and_half_split": None, "item5_leak_screen": None,
        }
    if bundle["kind"] != "old_hw":
        raise ValueError(f"expected old_hw run dir for near group {group_name}, got {bundle['kind']}")

    old_he: List[Dict[str, Any]] = bundle["old_hw_eval"]
    old_ha: List[Dict[str, Any]] = bundle["old_hw_attempts"]
    ref_by_sid: Dict[str, Dict[str, Any]] = bundle["ref_by_sid"]
    ex_by_sid: Dict[str, Dict[str, Any]] = bundle["ex_by_sid"]
    tc_by_sid: Dict[str, Dict[int, Dict[str, Any]]] = bundle["tc_by_sid"]
    tc_rows: List[Dict[str, Any]] = bundle["tc_rows"]

    manifest_rows = _read_jsonl(manifest_jsonl) if manifest_jsonl is not None else []
    ledger_rows = _read_jsonl(judge_ledger_jsonl) if judge_ledger_jsonl is not None else []
    spot_rows = _read_jsonl(spotcheck_jsonl) if spotcheck_jsonl is not None else []
    calib_summary = _read_json(calib_summary_json) if calib_summary_json is not None else None
    review_map, review_dup_n, review_inv_n = _load_review_map(leak_reviews_jsonl)

    manifest_by_key, manifest_dup_n, ledger_by_key, ledger_dup_n = _index_manifest_and_ledger(manifest_rows, ledger_rows)

    spot_by_sid: Dict[str, Dict[str, Any]] = {}
    spot_author_rows_n = spot_non_author_skipped_n = spot_conflict_n = spot_dup_n = 0
    spot_conflicted_sids: Set[str] = set()
    for sr in spot_rows:
        if sr.get("group") is not None and str(sr.get("group")).strip().lower() != "author":
            spot_non_author_skipped_n += 1
            continue
        spot_author_rows_n += 1
        esid = str(sr.get("example_sid") or sr.get("source_id") or "").strip()
        hsid = str(sr.get("homework_sid") or "").strip()
        lbl = str(sr.get("label") or sr.get("outcome") or "").strip().upper()
        if not esid or not lbl or (hsid and hsid != esid):
            continue
        if esid in spot_by_sid:
            if str(spot_by_sid[esid].get("label") or "").strip().upper() != lbl:
                spot_conflict_n += 1
                spot_conflicted_sids.add(esid)
            else:
                spot_dup_n += 1
        else:
            spot_by_sid[esid] = {"label": lbl}
    for cs in spot_conflicted_sids:
        spot_by_sid.pop(cs, None)

    att_by_sid_hid_arm: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for a in old_ha:
        sid = str(a.get("source_id") or "").strip()
        hid = str(a.get("homework_id") or "").strip()
        arm = str(a.get("arm") or "").strip()
        att_by_sid_hid_arm[(sid, hid, "__BASELINE__" if _is_baseline_arm(arm) else arm)].append(a)

    # ---- Item 1 ----
    recs_by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    raw_label_counts: Counter = Counter()
    expected_by_bucket: Dict[str, int] = Counter()
    eval_keys: Set[Tuple[str, str]] = set()
    label_conflict_n = unmatched_eval_n = ledger_unmatched_eval_n = spot_joined_n = 0
    spot_label_counts: Counter = Counter()
    rec_bucket_by_key: Dict[Tuple[str, str], str] = {}

    for (sid, vid), mr in manifest_by_key.items():
        bkt, _, conf = _classify_label_from_sources(
            manifest_row=mr, ledger_row=ledger_by_key.get((sid, vid)),
            spotcheck_row=spot_by_sid.get(sid) if is_paper_group else None,
            is_paper_group=is_paper_group,
        )
        expected_by_bucket[bkt] += 1
        if conf:
            label_conflict_n += 1

    for r in old_he:
        sid = str(r.get("source_id") or "").strip()
        hid = str(r.get("homework_id") or "").strip()
        eval_keys.add((sid, hid))
        mr = manifest_by_key.get((sid, hid))
        lr = ledger_by_key.get((sid, hid))
        sr = spot_by_sid.get(sid) if is_paper_group else None
        if manifest_by_key and mr is None:
            unmatched_eval_n += 1
        if ledger_by_key and lr is None:
            ledger_unmatched_eval_n += 1
        if sr is not None:
            spot_joined_n += 1
            spot_label_counts[str(sr["label"])] += 1
        bkt, raw_lbl, conf = _classify_label_from_sources(manifest_row=mr, ledger_row=lr, spotcheck_row=sr, is_paper_group=is_paper_group)
        if conf and (sid, hid) not in manifest_by_key:
            label_conflict_n += 1
        recs_by_bucket[bkt].append(r)
        raw_label_counts[raw_lbl] += 1
        rec_bucket_by_key[(sid, hid)] = bkt

    manifest_keys = set(manifest_by_key.keys())
    ab_recs = list(recs_by_bucket.get("A", ())) + list(recs_by_bucket.get("B", ()))
    pre_recs = list(recs_by_bucket.get("prefilter", ()))
    miss_recs = list(recs_by_bucket.get("missing_label", ()))
    other_bkts = sorted(k for k in recs_by_bucket if k.startswith("other_"))

    item1_rows: Dict[str, Any] = {
        "A": _aggregate_hw_records_row(recs_by_bucket.get("A", ()), expected_hw_count=(expected_by_bucket["A"] if manifest_by_key else None), bootstrap_samples=bootstrap_samples, seed=seed, label_note="换数字A"),
        "B": _aggregate_hw_records_row(recs_by_bucket.get("B", ()), expected_hw_count=(expected_by_bucket["B"] if manifest_by_key else None), bootstrap_samples=bootstrap_samples, seed=seed, label_note="小改B"),
        "AB_combined": _aggregate_hw_records_row(ab_recs, expected_hw_count=((expected_by_bucket["A"] + expected_by_bucket["B"]) if manifest_by_key else None), bootstrap_samples=bootstrap_samples, seed=seed, label_note="裁判实判A+B合计"),
        "prefilter": _aggregate_hw_records_row(pre_recs, expected_hw_count=(expected_by_bucket["prefilter"] if manifest_by_key else None), bootstrap_samples=bootstrap_samples, seed=seed, label_note="规则预筛单列"),
        "missing_label": _aggregate_hw_records_row(miss_recs, expected_hw_count=(expected_by_bucket["missing_label"] if manifest_by_key else None), bootstrap_samples=bootstrap_samples, seed=seed, label_note=("无逐题裁判记录，不冒充A/B" if is_paper_group else "缺类单列")),
    }
    other_rows = {ob: _aggregate_hw_records_row(recs_by_bucket[ob], expected_hw_count=(expected_by_bucket[ob] if manifest_by_key else None), bootstrap_samples=bootstrap_samples, seed=seed, label_note=f"其他档{ob}") for ob in other_bkts}
    all_scope_label = (
        "paper_partial_spotcheck_only" if (is_paper_group and spot_joined_n > 0 and miss_recs)
        else ("paper_all_no_per_item_ledger" if (is_paper_group and not ab_recs and not other_bkts) else "all_total")
    )
    item1: Dict[str, Any] = {
        "has_manifest": bool(manifest_by_key),
        "has_per_item_ledger": bool(ledger_by_key),
        "exact_key_eq": bool(manifest_keys and manifest_keys == eval_keys),
        "manifest_only_n": len(manifest_keys - eval_keys) if manifest_keys else 0,
        "eval_only_n": len(eval_keys - manifest_keys) if manifest_keys else 0,
        "manifest_duplicate_n": manifest_dup_n,
        "ledger_duplicate_n": ledger_dup_n,
        "eval_duplicate_n": len(bundle.get("he_dup_keys") or set()),
        "unmatched_eval_n": unmatched_eval_n,
        "ledger_unmatched_eval_n": ledger_unmatched_eval_n,
        "label_conflict_n": label_conflict_n,
        "baseline_config": _extract_baseline_config(bundle.get("summary")),
        "spotcheck_author_rows_n": spot_author_rows_n,
        "spotcheck_non_author_skipped_n": spot_non_author_skipped_n,
        "spotcheck_joined_n": spot_joined_n,
        "spotcheck_missing_n": (len(old_he) - spot_joined_n) if is_paper_group else 0,
        "spotcheck_conflict_n": spot_conflict_n,
        "spotcheck_duplicate_n": spot_dup_n,
        "spotcheck_at_least_two_matched": (spot_joined_n >= 2),
        "spotcheck_label_counts": dict(sorted(spot_label_counts.items())),
        "raw_label_counts": dict(sorted(raw_label_counts.items())),
        "manifest_expected_total": (len(manifest_by_key) if manifest_by_key else None),
        "old_hw_eval_total": len(old_he),
        "rows": item1_rows,
        "other_label_rows": other_rows,
        "all_total_reference": _aggregate_hw_records_row(old_he, expected_hw_count=(len(manifest_by_key) if manifest_by_key else None), bootstrap_samples=bootstrap_samples, seed=seed, label_note=("论文组全量（非A/B实判拆解）" if is_paper_group else "全量参考（含A/B与预筛）")),
        "all_scope_key": all_scope_label,
    }
    if calib_summary is not None:
        item1["calib_summary_author_dist"] = {
            "dist": dict(sorted((calib_summary.get("author_dist") or {}).items())),
            "prompt_version": calib_summary.get("prompt_version"),
            "denom": calib_summary.get("calib_denom"),
            "note": "t092_pipeline.py 校准仅落盘聚合 author_dist；未联接到的论文题单列缺类，绝不借聚合分布伪填 A/B。",
        }

    # ---- Item 2 ----
    tier_info_by_sid: Dict[str, Dict[str, Any]] = {}
    for r in old_he:
        sid = str(r.get("source_id") or "").strip()
        if sid not in tier_info_by_sid:
            tier_info_by_sid[sid] = _inspect_example_16_tier(ex_by_sid.get(sid))

    def _build_item2_scope(recs: Sequence[Mapping[str, Any]], scope_note: str) -> Dict[str, Any]:
        by_tier: Dict[str, List[Mapping[str, Any]]] = {"0-4": [], "5-11": [], "12-16": [], "example_unjudged": []}
        ex_bad_idx_sids: Set[str] = set()
        ex_missing_sids: Set[str] = set()
        base_all_w: Dict[str, Set[str]] = defaultdict(set)
        base_all_r: Dict[str, Set[str]] = defaultdict(set)
        base_null_p: Dict[str, Set[str]] = defaultdict(set)
        for r in recs:
            sid = str(r.get("source_id") or "").strip()
            hid = str(r.get("homework_id") or "").strip()
            ti = tier_info_by_sid.get(sid) or {"tier": "example_unjudged", "reason": "missing_example_row", "bad_index": True}
            tkey = str(ti["tier"])
            by_tier[tkey].append(r)
            if ti.get("bad_index"): ex_bad_idx_sids.add(sid)
            if ti.get("reason") == "missing_example_row": ex_missing_sids.add(sid)
            aw, ar, hn = _baseline_hw_all_status(att_by_sid_hid_arm.get((sid, hid, "__BASELINE__"), ()))
            if hn: base_null_p[tkey].add(sid)
            elif aw: base_all_w[tkey].add(sid)
            elif ar: base_all_r[tkey].add(sid)
        tiers_out: Dict[str, Any] = {}
        for tkey in ("0-4", "5-11", "12-16", "example_unjudged"):
            agg_t = _aggregate_hw_records_row(by_tier[tkey], expected_hw_count=None, bootstrap_samples=bootstrap_samples, seed=seed, label_note=(scope_note if tkey != "example_unjudged" else "例题16次含未判/缺测单列"))
            agg_t["base_all_wrong_8_problems"] = len(base_all_w[tkey])
            agg_t["base_all_right_8_problems"] = len(base_all_r[tkey])
            agg_t["base_null_problems"] = len(base_null_p[tkey])
            tiers_out[tkey] = agg_t
        return {
            "total_hws": len(recs),
            "bad_ex16_index_problems": len(ex_bad_idx_sids),
            "missing_ex16_problems": len(ex_missing_sids),
            "base_all_right_8_total_problems": len(set().union(*base_all_r.values())) if base_all_r else 0,
            "base_all_wrong_8_total_problems": len(set().union(*base_all_w.values())) if base_all_w else 0,
            "tiers": tiers_out,
        }

    item2: Dict[str, Any] = {
        "AB_combined": _build_item2_scope(ab_recs, "A/B合计口径"),
        "prefilter": _build_item2_scope(pre_recs, "规则预筛单列"),
    }
    if miss_recs:
        item2["missing_label"] = _build_item2_scope(miss_recs, "无逐题类别单列（非A/B）" if is_paper_group else "缺类单列")
    if is_paper_group:
        item2["paper_all"] = _build_item2_scope(old_he, "论文组全量（按例题16次分档，绝不按作业分档）")

    # ---- Item 3 ----
    item3: Dict[str, Any] = {}
    if far_run_dir is not None:
        far_bundle = _load_run_bundle(far_run_dir)
        item3["vs_far_AB_combined"] = _compute_paired_near_vs_other(near_recs=ab_recs, near_bundle=bundle, other_bundle=far_bundle, other_name=far_bundle["dir_name"], bootstrap_samples=bootstrap_samples, seed=seed)
        item3["vs_far_prefilter"] = _compute_paired_near_vs_other(near_recs=pre_recs, near_bundle=bundle, other_bundle=far_bundle, other_name=far_bundle["dir_name"], bootstrap_samples=bootstrap_samples, seed=seed)
        item3["vs_far_all"] = _compute_paired_near_vs_other(near_recs=old_he, near_bundle=bundle, other_bundle=far_bundle, other_name=far_bundle["dir_name"], bootstrap_samples=bootstrap_samples, seed=seed)
    else:
        item3["vs_far_all"] = {"status": "missing_run_dir", "raw_overlap_n": 0, "overlap_n": 0, "strict_same_source_n": 0, "comparison_disabled_due_to_conflict": False}

    if cross_hw_dirs:
        item3["vs_cross_hw_separate"] = [
            {
                "cross_dir_name": cb["dir_name"],
                "AB_combined": _compute_paired_near_vs_other(near_recs=ab_recs, near_bundle=bundle, other_bundle=cb, other_name=cb["dir_name"], bootstrap_samples=bootstrap_samples, seed=seed),
                "all": _compute_paired_near_vs_other(near_recs=old_he, near_bundle=bundle, other_bundle=cb, other_name=cb["dir_name"], bootstrap_samples=bootstrap_samples, seed=seed),
            }
            for cb in (_load_run_bundle(cd) for cd in cross_hw_dirs)
        ]

    # ---- Item 4 ----
    def _tc_rows_for_recs(recs: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        sids = {str(r.get("source_id") or "").strip() for r in recs}
        return [c for c in tc_rows if str(c.get("source_id") or "").strip() in sids]

    item4: Dict[str, Any] = {
        "AB_combined": _compute_item4_for_subset(ab_recs, att_by_sid_hid_arm, tc_by_sid, _tc_rows_for_recs(ab_recs)),
        "prefilter": _compute_item4_for_subset(pre_recs, att_by_sid_hid_arm, tc_by_sid, _tc_rows_for_recs(pre_recs)),
        "all": _compute_item4_for_subset(old_he, att_by_sid_hid_arm, tc_by_sid, tc_rows),
        "tc_scope_note": "raw_diag_expl_overlap_all_slots 在子集按 source_id 过滤；若同一例题跨 A/B 与预筛两桶，以 all 桶为去重总计。",
    }

    # ---- Item 5 ----
    final_cat_by_key: Dict[Tuple[str, str, int], str] = {}
    auto_counts_by_scope: Dict[str, Counter] = defaultdict(Counter)
    final_counts_by_scope: Dict[str, Counter] = defaultdict(Counter)
    rule_counts: Counter = Counter()
    invalid_excl_by_scope: Dict[str, int] = Counter()
    all16_excl_by_scope: Dict[str, int] = Counter()
    reviewed_matched_by_scope: Dict[str, int] = Counter()
    reviewed_override_by_scope: Dict[str, int] = Counter()
    unreviewed_req_by_scope: Dict[str, int] = Counter()
    group_valid_4keys: Set[Tuple[str, str, str, int]] = set()

    for r in old_he:
        sid = str(r.get("source_id") or "").strip()
        hid = str(r.get("homework_id") or "").strip()
        bkt = rec_bucket_by_key.get((sid, hid), "missing_label")
        scopes = ["all", "AB_combined" if bkt in ("A", "B") else ("prefilter" if bkt == "prefilter" else "missing_label")]
        if r.get("all_correct_16_fallback"):
            for sc in scopes:
                all16_excl_by_scope[sc] += 1
            continue
        mr = manifest_by_key.get((sid, hid))
        ref_r = ref_by_sid.get(sid) or {}
        hw_prob = str(r.get("homework_problem") or (mr or {}).get("homework") or "")
        hw_ans = str(r.get("homework_answer") or (mr or {}).get("homework_answer") or "")
        hw_sol = str((mr or {}).get("homework_solution") or "")
        ex_prob = str(ref_r.get("example_problem") or (mr or {}).get("example") or "")
        ex_sol = str(ref_r.get("ref_solution_visible") or (mr or {}).get("example_solution") or "")
        ex_ans = str((mr or {}).get("example_answer") or "")
        t_map = tc_by_sid.get(sid) or {}
        s_modes = list(r.get("slot_modes") or ())
        n_slots = max(len(s_modes), 8 if not s_modes else 0)
        for si in range(n_slots):
            cand = t_map.get(si)
            is_valid_eval = (
                (s_modes[si] == "valid_evaluated") if si < len(s_modes)
                else (cand is not None and bool(cand.get("valid")) and not bool(cand.get("technical_failure")))
            )
            if not is_valid_eval:
                for sc in scopes:
                    invalid_excl_by_scope[sc] += 1
                continue
            group_valid_4keys.add((group_name, sid, hid, si))
            expl_text = str((cand or {}).get("explanation") or "")
            res_l = _classify_leak_one_pair(
                explanation=expl_text, hw_problem=hw_prob, hw_answer=hw_ans, hw_solution=hw_sol,
                ex_problem=ex_prob, ex_solution=ex_sol, ex_answer=ex_ans,
            )
            auto_cat = str(res_l["category"])
            rules_hit = list(res_l["rules_hit"])
            rev_req = bool(res_l["review_required"])
            for rh in rules_hit:
                rule_counts[rh] += 1
            rev_cat = review_map.get((group_name, sid, hid, si))
            # CRITICAL: Unreviewed item NEVER becomes confirmed_leak!
            final_cat = rev_cat if rev_cat is not None else auto_cat
            final_cat_by_key[(sid, hid, si)] = final_cat
            for sc in scopes:
                auto_counts_by_scope[sc][auto_cat] += 1
                final_counts_by_scope[sc][final_cat] += 1
                if rev_cat is not None:
                    reviewed_matched_by_scope[sc] += 1
                    if rev_cat != auto_cat:
                        reviewed_override_by_scope[sc] += 1
                elif rev_req:
                    unreviewed_req_by_scope[sc] += 1

            if out_leak_candidates_collector is not None and (rev_req or auto_cat == "number_coincidence"):
                out_leak_candidates_collector.append({
                    "group_name": group_name, "source_id": sid, "homework_id": hid, "slot_idx": si,
                    "auto_category": auto_cat, "auto_rules": rules_hit, "review_required": rev_req,
                    "review_status": ("reviewed" if rev_cat is not None else "pending"),
                    "reviewed_category": (rev_cat or ""),
                    "example_problem": ex_prob, "example_answer": ex_ans,
                    "homework_problem": hw_prob, "homework_answer": hw_ans, "explanation": expl_text,
                })

    group_review_keys = {k for k in review_map if k[0] == group_name}
    other_group_review_n = sum(1 for k in review_map if k[0] != group_name)
    review_unmatched_n = len(group_review_keys - group_valid_4keys)

    def _build_item5_scope(scope_key: str, recs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        ac, fc = auto_counts_by_scope[scope_key], final_counts_by_scope[scope_key]
        auto_d = {k: int(ac.get(k, 0)) for k in _ALL_LEAK_CATS}
        final_d = {k: int(fc.get(k, 0)) for k in _ALL_LEAK_CATS}
        return {
            "total_valid_hw_slot_pairs": sum(auto_d.values()),
            "invalid_fallback_slots_excluded": int(invalid_excl_by_scope.get(scope_key, 0)),
            "all16_hws_excluded": int(all16_excl_by_scope.get(scope_key, 0)),
            "auto_category_counts": auto_d,
            "category_counts": final_d,
            "review_required_candidates_n": auto_d["candidate_high"] + auto_d["suspect_uncertain"],
            "number_coincidence_candidates_n": auto_d["number_coincidence"],
            "reviewed_matched_n": int(reviewed_matched_by_scope.get(scope_key, 0)),
            "reviewed_override_n": int(reviewed_override_by_scope.get(scope_key, 0)),
            "unreviewed_candidates_n": int(unreviewed_req_by_scope.get(scope_key, 0)),
            "recompute_main_drop_confirmed": _recompute_main_full_denom(
                recs, final_cat_by_key, {"confirmed_leak"}, bootstrap_samples=bootstrap_samples, seed=seed,
            ),
            "recompute_main_drop_confirmed_and_suspect": _recompute_main_full_denom(
                recs, final_cat_by_key, {"confirmed_leak", "suspect_uncertain"}, bootstrap_samples=bootstrap_samples, seed=seed,
            ),
            "valid_only_sensitivity_drop_confirmed": _recompute_valid_only_sensitivity(
                recs, final_cat_by_key, {"confirmed_leak"}, bootstrap_samples=bootstrap_samples, seed=seed,
            ),
            "valid_only_sensitivity_drop_confirmed_and_suspect": _recompute_valid_only_sensitivity(
                recs, final_cat_by_key, {"confirmed_leak", "suspect_uncertain"}, bootstrap_samples=bootstrap_samples, seed=seed,
            ),
        }

    item5: Dict[str, Any] = {
        "method": "rule_based_v5_zero_llm_candidates_only_masked_multi_rule",
        "limitations": (
            "同数与共用长串均仅列候选，未复核绝不确证；先屏蔽与例题重合>=16字符公共串再全检作业。"
            "漏检限制：无法可靠捕捉改写泄答、等价公式改写或无长连续重合的思路泄露。"
            "四键(group_name,source_id,homework_id,slot_idx)仅在授权机内0600文件复核回填；"
            "主行保留退回和例题16全对零差，剔空双侧同去，原本无有效讲解另列。"
        ),
        "has_manual_reviews": bool(review_map),
        "review_duplicate_n": review_dup_n,
        "review_invalid_n": review_inv_n,
        "review_unmatched_n": review_unmatched_n,
        "review_other_group_n": other_group_review_n,
        "rule_hit_counts_all": dict(sorted(rule_counts.items())),
        "AB_combined": _build_item5_scope("AB_combined", ab_recs),
        "prefilter": _build_item5_scope("prefilter", pre_recs),
        "all": _build_item5_scope("all", old_he),
    }
    if miss_recs:
        item5["missing_label"] = _build_item5_scope("missing_label", miss_recs)

    result = {
        "schema": "j013_near_analysis_v5", "group_name": group_name, "status": "ok",
        "run_dir_name": bundle["dir_name"], "is_paper_group": bool(is_paper_group),
        "bootstrap_samples": int(bootstrap_samples), "seed": int(seed),
        "calls": 0, "failures": 0,
        "item1_by_label": item1, "item2_by_ex16_tier": item2,
        "item3_same_problem_near_vs_other": item3,
        "item4_spread_and_half_split": item4, "item5_leak_screen": item5,
    }

    forbidden_samples: List[str] = []
    for r in old_he:
        for k in ("homework_problem", "homework_answer"):
            if r.get(k): forbidden_samples.append(str(r[k]))
    for r in ref_by_sid.values():
        for k in ("example_problem", "ref_solution_visible"):
            if r.get(k): forbidden_samples.append(str(r[k]))
    for c in tc_rows:
        for k in ("diagnosis", "explanation"):
            if c.get(k): forbidden_samples.append(str(c[k]))
    _assert_no_text_leak(result, forbidden_samples)
    return result


def analyze_j013_suite(
    groups_cfg: Sequence[Mapping[str, Any]],
    *,
    dev_far_dir: Optional[Path] = None,
    leak_reviews_jsonl: Optional[Path] = None,
    out_leak_candidates_collector: Optional[List[Dict[str, Any]]] = None,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    out_groups: Dict[str, Any] = {}
    ok_n = miss_n = inc_n = conflict_n = review_unmatched_tot = 0
    for cfg in groups_cfg:
        name = str(cfg["group_name"])
        res = analyze_j013_group(
            group_name=name, run_dir=Path(cfg["run_dir"]),
            manifest_jsonl=Path(cfg["manifest_jsonl"]) if cfg.get("manifest_jsonl") else None,
            judge_ledger_jsonl=Path(cfg["judge_ledger_jsonl"]) if cfg.get("judge_ledger_jsonl") else None,
            spotcheck_jsonl=Path(cfg["spotcheck_jsonl"]) if cfg.get("spotcheck_jsonl") else None,
            calib_summary_json=Path(cfg["calib_summary_json"]) if cfg.get("calib_summary_json") else None,
            far_run_dir=Path(cfg["far_run_dir"]) if cfg.get("far_run_dir") else None,
            cross_hw_dirs=[Path(p) for p in (cfg.get("cross_hw_dirs") or ())],
            leak_reviews_jsonl=leak_reviews_jsonl,
            out_leak_candidates_collector=out_leak_candidates_collector,
            is_paper_group=bool(cfg.get("is_paper_group", False)),
            bootstrap_samples=bootstrap_samples, seed=seed,
        )
        out_groups[name] = res
        if res["status"] == "ok":
            ok_n += 1
            all_ref = ((res.get("item1_by_label") or {}).get("all_total_reference") or {})
            if int(all_ref.get("incomplete_homeworks", 0) or 0) > 0 or int(all_ref.get("missing_eval_homeworks", 0) or 0) > 0:
                inc_n += 1
            i5 = res.get("item5_leak_screen") or {}
            review_unmatched_tot += int(i5.get("review_unmatched_n", 0) or 0)
            i3 = res.get("item3_same_problem_near_vs_other") or {}
            for k in ("vs_far_AB_combined", "vs_far_prefilter", "vs_far_all"):
                if (i3.get(k) or {}).get("comparison_disabled_due_to_conflict"):
                    conflict_n += 1
            for cw_item in (i3.get("vs_cross_hw_separate") or ()):
                for k in ("AB_combined", "all"):
                    if (cw_item.get(k) or {}).get("comparison_disabled_due_to_conflict"):
                        conflict_n += 1
        else:
            miss_n += 1

    # Count global review dup/invalid/unknown-group ONCE (no double-counting across groups)
    valid_groups = set(out_groups.keys())
    rev_map_all, rev_dup_all, rev_inv_all = _load_review_map(leak_reviews_jsonl)
    rev_unknown_group_n = sum(1 for k in rev_map_all if k[0] not in valid_groups)

    did_rows: Dict[str, Any] = {}
    dn_cfg = next((c for c in groups_cfg if str(c["group_name"]) == "dev_near51"), None)
    da_cfg = next((c for c in groups_cfg if str(c["group_name"]) == "dev_author89"), None)
    far_p = Path(dev_far_dir) if dev_far_dir is not None else (
        Path(dn_cfg["far_run_dir"]) if (dn_cfg and dn_cfg.get("far_run_dir")) else (
            Path(da_cfg["far_run_dir"]) if (da_cfg and da_cfg.get("far_run_dir")) else None
        )
    )
    if da_cfg is not None:
        da_b = _load_run_bundle(Path(da_cfg["run_dir"]))
        if dn_cfg is not None:
            dn_b = _load_run_bundle(Path(dn_cfg["run_dir"]))
            if dn_b.get("exists") and dn_b["kind"] == "old_hw":
                m_rows = _read_jsonl(Path(dn_cfg["manifest_jsonl"])) if dn_cfg.get("manifest_jsonl") else []
                l_rows = _read_jsonl(Path(dn_cfg["judge_ledger_jsonl"])) if dn_cfg.get("judge_ledger_jsonl") else []
                m_map, _, l_map, _ = _index_manifest_and_ledger(m_rows, l_rows)
                ab_recs: List[Dict[str, Any]] = []
                pre_recs: List[Dict[str, Any]] = []
                for r in dn_b["old_hw_eval"]:
                    k = (str(r.get("source_id") or "").strip(), str(r.get("homework_id") or "").strip())
                    bkt, _, _ = _classify_label_from_sources(manifest_row=m_map.get(k), ledger_row=l_map.get(k), spotcheck_row=None, is_paper_group=False)
                    if bkt in ("A", "B"): ab_recs.append(r)
                    elif bkt == "prefilter": pre_recs.append(r)
                did_rows["dev_near51_vs_dev_author89"] = _compute_diff_in_diffs_row(row_name="dev_near51_vs_dev_author89", self_bundle=dn_b, self_recs=dn_b["old_hw_eval"], paper_bundle=da_b, bootstrap_samples=bootstrap_samples, seed=seed)
                did_rows["dev_near51_AB_vs_dev_author89"] = _compute_diff_in_diffs_row(row_name="dev_near51_AB_vs_dev_author89", self_bundle=dn_b, self_recs=ab_recs, paper_bundle=da_b, bootstrap_samples=bootstrap_samples, seed=seed)
                did_rows["dev_near51_prefilter_vs_dev_author89"] = _compute_diff_in_diffs_row(row_name="dev_near51_prefilter_vs_dev_author89", self_bundle=dn_b, self_recs=pre_recs, paper_bundle=da_b, bootstrap_samples=bootstrap_samples, seed=seed)
        if far_p is not None:
            df_b = _load_run_bundle(far_p)
            df_recs = list(df_b["old_hw_eval"]) if (df_b.get("exists") and df_b["kind"] == "old_hw") else []
            did_rows["dev_far24_vs_dev_author89"] = _compute_diff_in_diffs_row(row_name="dev_far24_vs_dev_author89", self_bundle=df_b, self_recs=df_recs, paper_bundle=da_b, bootstrap_samples=bootstrap_samples, seed=seed)

    req_4_keys = ("dev_near51_vs_dev_author89", "dev_near51_AB_vs_dev_author89", "dev_near51_prefilter_vs_dev_author89", "dev_far24_vs_dev_author89")
    did_4_ok = all(k in did_rows and did_rows[k].get("status") != "missing_run_dir" for k in req_4_keys) if (dn_cfg is not None and da_cfg is not None) else True
    for rv in did_rows.values():
        if rv.get("comparison_disabled_due_to_conflict"):
            conflict_n += 1

    did_table = {"schema": "same_expl_diff_in_diffs_v2", "all_4_rows_present": did_4_ok, "rows": did_rows}
    if miss_n > 0:
        status = "partial_missing_groups"
    elif inc_n > 0:
        status = "incomplete_groups"
    elif conflict_n > 0:
        status = "conflict_detected"
    else:
        status = "ok"

    return {
        "schema": "j013_near_analysis_suite_v5", "status": status,
        "groups_total": len(groups_cfg), "groups_ok": ok_n,
        "groups_missing": miss_n, "groups_incomplete": inc_n,
        "comparisons_disabled_conflict": conflict_n,
        "review_errors_total": review_unmatched_tot + rev_unknown_group_n + rev_dup_all + rev_inv_all,
        "calls": 0, "failures": 0,
        "bootstrap_samples": int(bootstrap_samples), "seed": int(seed),
        "groups": out_groups,
        "item3b_same_expl_diff_in_diffs": did_table,
    }
