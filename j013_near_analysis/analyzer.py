"""Standalone read-only CPU analyzer for J-013 (5-part near-transfer decomposition).

Zero GPU, zero model requests, zero writes (unless CLI --out-json is explicitly provided),
zero test-set paths, zero raw-text leakage in output JSON.
Python 3.8+ stdlib only.

Aligned strictly with:
- t093_error_explanation v17 / v20 / item97 v2 actual on-disk JSONL schemas
- t092_homework_screen (J-001) export_inbox40 manifests & screen_*_per_item_ledger.jsonl
- tables_report/far_group_item92.py (items 92 & 96 exact choice_index half-split logic)
- selection.paired_bootstrap_ci_pp (seed=42, n_resamples=10000, sorted source_id)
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
_SAFE_ENUM_STRINGS = frozenset({
    "A", "B", "C", "D", "E", "prefilter", "missing_label", "AB_combined", "all",
    "paper_all", "paper_all_no_per_item_ledger", "confirmed_leak", "suspect_uncertain",
    "in_example_already", "number_coincidence", "clean_no_hit", "uncheckable",
    "0-4", "5-11", "12-16", "example_unjudged",
    "dev_near51", "dev_author89", "train_near140",
    "dev_far24", "train_far55", "train_cross_hw",
    "ok", "missing_run_dir", "missing_manifest", "missing_old_hw_eval",
    "j013_near_analysis_v1", "j013_near_analysis_suite_v1",
    "norm_ws_raw_longest_common_substring_all_slots",
    "rule_based_v1_zero_llm",
})
_NON_TEXT_ALLOWED_KEY_SUBSTRINGS = (
    "schema", "group", "label", "bucket", "tier", "status", "algo", "mode", "name",
    "key", "note", "reason", "warning", "method", "limit", "source", "arms_seen",
    "provenance", "dist", "version", "split", "scope",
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
    # Collapse spaces around simple operators/equals for comparison
    t = re.sub(r"\s*([=+\-*/^(),])\s*", r"\1", t)
    return t


def _extract_boxed_values(text: str) -> List[str]:
    """Balanced-brace extractor for \\boxed{...}."""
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


def _as_bool_strict(val: Any) -> Optional[bool]:
    return val if isinstance(val, bool) else None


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
    """Exact replica of t093_error_explanation.selection.paired_bootstrap_ci_pp."""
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
    """Return (acc_or_None, ok_count, null_count) for real choice_index in [lo, hi]."""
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
    tied_first_n = 0
    const_non_comp_n = 0
    too_few_slots_n = 0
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
    """Aggregate old_hw_eval records by problem (equal-weight across homeworks within source_id)."""
    by_sid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    bounds_by_sid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    valid_only_by_sid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    valid_only_slots = 0
    valid_only_hws = 0
    incomplete_hws = 0
    all16_sids: Set[str] = set()
    inv_fb_slots = 0
    total_t_slots = 0
    b_null = 0
    b_att = 0
    e_null = 0
    e_att = 0
    trunc_n = 0
    plan_n = 0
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
    missing_eval_hws = (
        max(0, int(expected_hw_count) - n_hw_present)
        if expected_hw_count is not None
        else 0
    )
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
        "base_null_count": b_null,
        "base_actual_attempts": b_att,
        "expl_null_count": e_null,
        "expl_actual_attempts": e_att,
        "truncated_attempts": trunc_n,
        "planned_attempts": plan_n,
        "truncation_rate": (trunc_n / plan_n) if plan_n > 0 else None,
        "complete": bool(complete and len(by_sid) > 0),
    }
    if not by_sid or not complete:
        out.update({
            "base_acc": None,
            "expl_mean8_acc": None,
            "delta_pp": None,
            "delta_low_pp": None,
            "delta_high_pp": None,
            "ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None},
            "valid_only_supplementary": {
                "n_problems": 0, "n_homeworks": 0, "n_valid_slots": 0,
                "base_acc": None, "valid_only_acc": None, "delta_pp": None,
            },
            "note": (
                "存在缺测或未完成，不出全体差"
                if (incomplete_hws > 0 or missing_eval_hws > 0)
                else "无样本"
            ),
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
            "n_problems": len(vo_sids),
            "n_homeworks": valid_only_hws,
            "n_valid_slots": valid_only_slots,
            "base_acc": vo_b,
            "valid_only_acc": vo_e,
            "delta_pp": (vo_e - vo_b) * 100.0,
        }
    else:
        vo_obj = {
            "n_problems": 0, "n_homeworks": 0, "n_valid_slots": 0,
            "base_acc": None, "valid_only_acc": None, "delta_pp": None,
        }

    notes: List[str] = []
    if len(sids_sorted) < 20:
        notes.append("题数少，只看方向")
    if label_note:
        notes.append(label_note)
    null_warn = (
        (b_att > 0 and b_null * 50 > b_att)
        or (e_att > 0 and e_null * 50 > e_att)
    )
    if null_warn:
        notes.append("未判偏多，只看范围")
    out.update({
        "base_acc": sum(pb) / len(pb),
        "expl_mean8_acc": sum(pe) / len(pe),
        "delta_pp": sum(pd) / len(pd),
        "delta_low_pp": sum(b_lo) / len(b_lo),
        "delta_high_pp": sum(b_hi) / len(b_hi),
        "ci95_pp": ci,
        "valid_only_supplementary": vo_obj,
        "note": "；".join(notes),
    })
    return out


def _classify_label_from_sources(
    *,
    sid: str,
    hid: str,
    manifest_row: Optional[Mapping[str, Any]],
    ledger_row: Optional[Mapping[str, Any]],
    is_paper_group: bool,
) -> Tuple[str, str, bool]:
    """Return (bucket, raw_label, had_conflict).

    Buckets: 'A', 'B', 'prefilter', 'other_<LBL>', 'missing_label'.
    Never fabricates A/B for paper_author89 when per-item ledger is missing!
    """
    m_lbl = ""
    m_pre = False
    if manifest_row is not None:
        m_lbl = str(manifest_row.get("judge_label") or manifest_row.get("grade_label") or manifest_row.get("outcome") or "").strip()
        m_pre = bool(manifest_row.get("prefilter_hit") is True) or (m_lbl.upper() in _PREFILTER_LABELS)

    l_lbl = ""
    l_pre = False
    if ledger_row is not None:
        l_lbl = str(ledger_row.get("outcome") or ledger_row.get("judge_label") or ledger_row.get("grade_label") or "").strip()
        l_pre = bool(ledger_row.get("prefilter_hit") is True) or (l_lbl.upper() in _PREFILTER_LABELS)

    conflict = False
    if ledger_row is not None and manifest_row is not None and m_lbl and l_lbl:
        m_up = "PREFILTER" if m_pre else m_lbl.upper()
        l_up = "PREFILTER" if l_pre else l_lbl.upper()
        if m_up != l_up:
            conflict = True

    if ledger_row is not None:
        if l_pre:
            return "prefilter", (l_lbl or "prefilter_dropped"), conflict
        lu = l_lbl.upper()
        if lu == "A":
            return "A", "A", conflict
        if lu == "B":
            return "B", "B", conflict
        if lu in ("C", "D", "E"):
            return f"other_{lu}", lu, conflict
        if l_lbl:
            return f"other_{l_lbl}", l_lbl, conflict
        return "missing_label", "missing_label", conflict

    # No per-item ledger row
    if manifest_row is not None:
        if m_pre:
            return "prefilter", (m_lbl or "prefilter_dropped"), conflict
        mu = m_lbl.upper()
        if mu == "A":
            return "A", "A", conflict
        if mu == "B":
            return "B", "B", conflict
        if mu in ("C", "D", "E"):
            return f"other_{mu}", mu, conflict
        if m_lbl:
            return f"other_{m_lbl}", m_lbl, conflict

    if is_paper_group:
        return "missing_label", "paper_all_no_per_item_ledger", conflict
    return "missing_label", "missing_label", conflict


def _inspect_example_16_tier(ex_row: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Classify one example by real 16 example attempts (0-4, 5-11, 12-16, or example_unjudged)."""
    if ex_row is None:
        return {"tier": "example_unjudged", "reason": "missing_example_row", "correct_count": None, "unknown_count": 0, "bad_index": False, "attempts_n": 0}
    atts = list(ex_row.get("attempts") or ())
    if len(atts) != 16:
        return {"tier": "example_unjudged", "reason": "attempts_len_not_16", "correct_count": None, "unknown_count": 0, "bad_index": True, "attempts_n": len(atts)}
    idxs: List[int] = []
    corr = 0
    unk = 0
    tf = 0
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
    if corr <= 4:
        tier = "0-4"
    elif corr <= 11:
        tier = "5-11"
    else:
        tier = "12-16"
    return {"tier": tier, "reason": "ok", "correct_count": corr, "unknown_count": 0, "bad_index": False, "attempts_n": 16}


def _baseline_hw_all_status(batts: Sequence[Mapping[str, Any]]) -> Tuple[bool, bool, bool]:
    """Return (all_wrong_8, all_right_8, has_null_or_fail)."""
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
    d = Path(run_dir)
    assert_not_test_set_path(d)
    exists = d.is_dir()
    if not exists:
        return {"exists": False, "dir_name": d.name, "kind": "missing"}
    is_cross = (d / "homework_eval.jsonl").is_file() and not (d / "old_hw_eval.jsonl").is_file()
    refs = _read_jsonl(d / "ref_solutions.jsonl")
    exs = _read_jsonl(d / "example_attempts.jsonl")
    tcs = _read_jsonl(d / "teacher_candidates.jsonl")
    ref_by_sid = {str(r.get("source_id") or "").strip(): r for r in refs if str(r.get("source_id") or "").strip()}
    ex_by_sid = {str(r.get("source_id") or "").strip(): r for r in exs if str(r.get("source_id") or "").strip()}
    tc_by_sid: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for c in tcs:
        sid = str(c.get("source_id") or "").strip()
        si = _as_int_strict(c.get("slot_idx"))
        if sid and si is not None:
            tc_by_sid[sid][si] = c
    if is_cross:
        hw_eval = _read_jsonl(d / "homework_eval.jsonl")
        return {
            "exists": True,
            "dir_name": d.name,
            "kind": "cross_hw",
            "ref_by_sid": ref_by_sid,
            "ex_by_sid": ex_by_sid,
            "tc_by_sid": tc_by_sid,
            "tc_rows": tcs,
            "hw_eval_rows": hw_eval,
        }
    old_he = _read_jsonl(d / "old_hw_eval.jsonl")
    old_ha = _read_jsonl(d / "old_hw_attempts.jsonl")
    summary = _read_json(d / "old_hw_summary.json")
    return {
        "exists": True,
        "dir_name": d.name,
        "kind": "old_hw",
        "ref_by_sid": ref_by_sid,
        "ex_by_sid": ex_by_sid,
        "tc_by_sid": tc_by_sid,
        "tc_rows": tcs,
        "old_hw_eval": old_he,
        "old_hw_attempts": old_ha,
        "summary": summary,
    }


def _check_sameness_4way(
    sid: str,
    b_near: Mapping[str, Any],
    b_other: Mapping[str, Any],
    manifest_ex_prob: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify example problem, ref solution, 16 example attempts, and 8 teacher slots are same-source."""
    r1 = (b_near.get("ref_by_sid") or {}).get(sid)
    r2 = (b_other.get("ref_by_sid") or {}).get(sid)
    e1 = (b_near.get("ex_by_sid") or {}).get(sid)
    e2 = (b_other.get("ex_by_sid") or {}).get(sid)
    t1 = (b_near.get("tc_by_sid") or {}).get(sid) or {}
    t2 = (b_other.get("tc_by_sid") or {}).get(sid) or {}

    missing: List[str] = []
    if r1 is None or r2 is None:
        missing.append("ref")
    if e1 is None or e2 is None:
        missing.append("ex16")
    if missing:
        return {"ok": False, "missing": missing, "ex_prob_ok": False, "ref_ok": False, "ex16_ok": False, "tc8_ok": False}

    ep1 = _norm_ws(r1.get("example_problem") or manifest_ex_prob or "")
    ep2 = _norm_ws(r2.get("example_problem") or "")
    ex_prob_ok = bool(ep1 and ep2 and ep1 == ep2)

    rs1 = _norm_ws(r1.get("ref_solution_visible") or "")
    rs2 = _norm_ws(r2.get("ref_solution_visible") or "")
    ref_ok = bool(r1.get("verified") is True and r2.get("verified") is True and rs1 and rs2 and rs1 == rs2)

    def _ex_sig(ex_obj: Mapping[str, Any]) -> Optional[Tuple[Any, ...]]:
        atts = list(ex_obj.get("attempts") or ())
        if len(atts) != 16:
            return None
        by_idx: Dict[int, Mapping[str, Any]] = {}
        for a in atts:
            idx = _as_int_strict(a.get("attempt_idx"))
            if idx is None or idx in by_idx:
                return None
            by_idx[idx] = a
        if sorted(by_idx.keys()) != list(range(16)):
            return None
        sig_items = []
        for i in range(16):
            a = by_idx[i]
            sig_items.append((
                str(a.get("status") or ""),
                a.get("is_correct"),
                bool(a.get("truncated")),
                _norm_ws(a.get("extracted_answer") or ""),
            ))
        return tuple(sig_items)

    s1_ex = _ex_sig(e1)
    s2_ex = _ex_sig(e2)
    ex16_ok = (s1_ex is not None and s2_ex is not None and s1_ex == s2_ex)

    all16_1 = bool((e1.get("selection") or {}).get("all_correct") is True)
    all16_2 = bool((e2.get("selection") or {}).get("all_correct") is True)
    if all16_1 != all16_2:
        tc8_ok = False
    elif all16_1 and all16_2:
        tc8_ok = True
    else:
        if sorted(t1.keys()) != list(range(8)) or sorted(t2.keys()) != list(range(8)):
            tc8_ok = False
        else:
            tc8_ok = True
            for k in range(8):
                c1, c2 = t1[k], t2[k]
                if (
                    bool(c1.get("valid")) != bool(c2.get("valid"))
                    or bool(c1.get("technical_failure")) != bool(c2.get("technical_failure"))
                    or _norm_ws(c1.get("diagnosis") or "") != _norm_ws(c2.get("diagnosis") or "")
                    or _norm_ws(c1.get("explanation") or "") != _norm_ws(c2.get("explanation") or "")
                ):
                    tc8_ok = False
                    break

    return {
        "ok": bool(ex_prob_ok and ref_ok and ex16_ok and tc8_ok),
        "missing": [],
        "ex_prob_ok": ex_prob_ok,
        "ref_ok": ref_ok,
        "ex16_ok": ex16_ok,
        "tc8_ok": tc8_ok,
    }


def _longest_common_substring_len(a: str, b: str) -> Tuple[int, str]:
    if not a or not b:
        return 0, ""
    sm = SequenceMatcher(None, a, b, autojunk=False)
    best = max(sm.get_matching_blocks(), key=lambda blk: blk.size, default=None)
    if best is None or best.size <= 0:
        return 0, ""
    return int(best.size), a[best.a : best.a + best.size]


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
    """Rule-based zero-LLM leak screening for one valid (hw, slot) student-visible explanation.

    Categories (mutually exclusive):
    - uncheckable: missing explanation, homework_problem, or homework_answer
    - confirmed_leak: explicit hw ref + exact non-example hw_answer, OR non-example boxed hw_answer
      when non-trivial and distinct from example answer, OR long non-example verbatim hw_problem
      (>=32 chars & >=6 words, or >=50% of hw_problem when >=24 chars) or hw_solution (>=45 chars & >=8 words)
    - suspect_uncertain: weaker verbatim overlap (>=20 chars & >=4 words for prob, >=28 chars & >=6 words for sol),
      ambiguous boxed hw_answer, or hw-ref wording + non-example hw-specific number
    - in_example_already: matched answer/span already present verbatim in example_problem/solution/answer
    - number_coincidence: shared non-trivial numbers between explanation & homework (absent in example)
      WITHOUT any verbatim span or explicit homework reference/answer statement (NOT a leak!)
    - clean_no_hit: no trigger fired (still subject to false-negative limits of rule checks)
    """
    e_raw = str(explanation or "").strip()
    hp_raw = str(hw_problem or "").strip()
    ha_raw = str(hw_answer or "").strip()
    if not e_raw or not hp_raw or not ha_raw:
        return {"category": "uncheckable", "rule": "missing_required_text"}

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

    # 1. Exact boxed answer check
    ha_is_trivial = ha_math in _TRIVIAL_NUMS or len(ha_math) == 0
    if ha_math and ha_math in boxed_in_e:
        if ha_math in boxed_in_ex or (ea_math and ha_math == ea_math):
            return {"category": "in_example_already", "rule": "boxed_answer_same_as_example"}
        if not ha_is_trivial or has_hw_ref:
            return {"category": "confirmed_leak", "rule": "boxed_non_example_hw_answer"}
        return {"category": "suspect_uncertain", "rule": "boxed_trivial_hw_answer_no_hw_ref"}

    # 2. Explicit homework reference + homework answer mention
    if ha_math and (has_hw_ref or has_expl_ans_phrase):
        e_math = _norm_math(e_raw)
        # Boundary-safe match prevents "15/2" matching "15/20" or "-15" matching "x-15"
        ans_hit = bool(re.search(rf"(?<![a-z0-9./\-]){re.escape(ha_math)}(?![a-z0-9./])", e_math))
        if ans_hit:
            if ha_math in boxed_in_ex or (ea_math and ha_math == ea_math):
                return {"category": "in_example_already", "rule": "explicit_ans_same_as_example"}
            if has_hw_ref and not ha_is_trivial and (has_expl_ans_phrase or len(ha_math) >= 2):
                return {"category": "confirmed_leak", "rule": "hw_ref_plus_hw_answer"}
            if has_hw_ref or (has_expl_ans_phrase and len(ha_math) >= 2 and ha_math not in _norm_math(ex_all_norm)):
                return {"category": "suspect_uncertain", "rule": "ans_phrase_matches_hw_answer"}

    # 3. Verbatim overlap with homework_problem (excluding spans already in example)
    lcs_p_len, lcs_p_sub = _longest_common_substring_len(e_norm, hp_norm)
    lcs_p_words = len(lcs_p_sub.split())
    p_ratio = (lcs_p_len / len(hp_norm)) if hp_norm else 0.0
    p_in_example = bool(lcs_p_sub.strip() and lcs_p_sub.strip() in ex_all_norm)
    if lcs_p_len >= 32 and lcs_p_words >= 6:
        if p_in_example:
            return {"category": "in_example_already", "rule": "hw_prob_span_in_example"}
        return {"category": "confirmed_leak", "rule": "verbatim_hw_problem_long"}
    if len(hp_norm) >= 24 and p_ratio >= 0.50 and lcs_p_words >= 5:
        if p_in_example:
            return {"category": "in_example_already", "rule": "hw_prob_ratio_span_in_example"}
        return {"category": "confirmed_leak", "rule": "verbatim_hw_problem_ratio"}

    # 4. Verbatim overlap with homework_solution (excluding spans already in example)
    if hs_norm:
        lcs_s_len, lcs_s_sub = _longest_common_substring_len(e_norm, hs_norm)
        lcs_s_words = len(lcs_s_sub.split())
        s_in_example = bool(lcs_s_sub.strip() and lcs_s_sub.strip() in ex_all_norm)
        if lcs_s_len >= 45 and lcs_s_words >= 8:
            if s_in_example:
                return {"category": "in_example_already", "rule": "hw_sol_span_in_example"}
            return {"category": "confirmed_leak", "rule": "verbatim_hw_solution_long"}
    else:
        lcs_s_len, lcs_s_sub, lcs_s_words, s_in_example = 0, "", 0, False

    # 5. Suspect moderate overlaps
    if lcs_p_len >= 20 and lcs_p_words >= 4:
        if p_in_example:
            return {"category": "in_example_already", "rule": "hw_prob_mod_span_in_example"}
        return {"category": "suspect_uncertain", "rule": "verbatim_hw_problem_moderate"}
    if hs_norm and lcs_s_len >= 28 and lcs_s_words >= 6:
        if s_in_example:
            return {"category": "in_example_already", "rule": "hw_sol_mod_span_in_example"}
        return {"category": "suspect_uncertain", "rule": "verbatim_hw_solution_moderate"}

    # 6. Shared non-trivial numbers (NEVER classified as confirmed leak by itself!)
    e_nums = {m for m in _NUM_RE.findall(e_raw) if m not in _TRIVIAL_NUMS}
    hw_nums = {m for m in _NUM_RE.findall(hp_raw + " " + ha_raw) if m not in _TRIVIAL_NUMS}
    ex_nums = {m for m in _NUM_RE.findall((ex_problem or "") + " " + (ex_solution or "") + " " + (ex_answer or "")) if m not in _TRIVIAL_NUMS}
    shared_all = e_nums & hw_nums
    shared_non_ex = shared_all - ex_nums
    if shared_non_ex:
        if has_hw_ref:
            return {"category": "suspect_uncertain", "rule": "hw_ref_plus_non_example_number"}
        return {"category": "number_coincidence", "rule": "shared_non_example_number_only"}
    if shared_all and shared_all <= ex_nums:
        return {"category": "in_example_already", "rule": "shared_number_in_example"}

    return {"category": "clean_no_hit", "rule": "no_rule_hit"}


def _recompute_after_leak_exclusion(
    hw_records: Sequence[Mapping[str, Any]],
    leak_cat_by_hw_slot: Mapping[Tuple[str, str, int], str],
    drop_categories: Set[str],
    *,
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    """Recompute paired metrics after removing leaked valid slots; empty hws dropped from BOTH sides."""
    vo_before: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    vo_after: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    fb_after: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    dropped_empty_vo_hws = 0
    dropped_empty_fb_hws = 0
    removed_slots_n = 0
    retained_valid_slots_n = 0
    incomplete_skipped_hws = 0
    all16_excluded_hws = 0

    for r in hw_records:
        if not r.get("complete", False) or r.get("base_acc") is None or r.get("mean8_acc") is None:
            incomplete_skipped_hws += 1
            continue
        if r.get("all_correct_16_fallback"):
            all16_excluded_hws += 1
            continue
        sid = str(r.get("source_id") or "").strip()
        hid = str(r.get("homework_id") or "").strip()
        ba = float(r["base_acc"])
        s_scores = list(r.get("slot_scores") or ())
        s_modes = list(r.get("slot_modes") or ())
        if len(s_scores) != len(s_modes) or not s_scores:
            incomplete_skipped_hws += 1
            continue

        orig_valid: List[float] = []
        kept_valid: List[float] = []
        kept_with_fb: List[float] = []
        for si, (sc, md) in enumerate(zip(s_scores, s_modes)):
            if md == "valid_evaluated" and sc is not None:
                val = float(sc)
                orig_valid.append(val)
                cat = leak_cat_by_hw_slot.get((sid, hid, si), "uncheckable")
                if cat in drop_categories:
                    removed_slots_n += 1
                else:
                    kept_valid.append(val)
                    kept_with_fb.append(val)
                    retained_valid_slots_n += 1
            elif md == "invalid_baseline_fallback" and sc is not None:
                kept_with_fb.append(float(sc))

        if orig_valid:
            vo_before[sid].append((ba, sum(orig_valid) / len(orig_valid)))
        if kept_valid:
            vo_after[sid].append((ba, sum(kept_valid) / len(kept_valid)))
        else:
            dropped_empty_vo_hws += 1
        if kept_with_fb:
            fb_after[sid].append((ba, sum(kept_with_fb) / len(kept_with_fb)))
        else:
            dropped_empty_fb_hws += 1

    def _summ(dmap: Mapping[str, List[Tuple[float, float]]]) -> Dict[str, Any]:
        sids = sorted(dmap.keys())
        if not sids:
            return {
                "n_problems": 0, "base_acc": None, "expl_acc": None,
                "delta_pp": None, "ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None},
            }
        pb = [sum(x[0] for x in dmap[s]) / len(dmap[s]) for s in sids]
        pe = [sum(x[1] for x in dmap[s]) / len(dmap[s]) for s in sids]
        pd = [(e - b) * 100.0 for b, e in zip(pb, pe)]
        return {
            "n_problems": len(sids),
            "base_acc": sum(pb) / len(pb),
            "expl_acc": sum(pe) / len(pe),
            "delta_pp": sum(pd) / len(pd),
            "ci95_pp": paired_bootstrap_ci_pp(pd, n_resamples=bootstrap_samples, seed=seed),
        }

    return {
        "drop_categories": sorted(drop_categories),
        "incomplete_skipped_hws": incomplete_skipped_hws,
        "all16_excluded_hws": all16_excluded_hws,
        "removed_valid_slots_n": removed_slots_n,
        "retained_valid_slots_n": retained_valid_slots_n,
        "dropped_empty_valid_only_hws": dropped_empty_vo_hws,
        "dropped_empty_with_fallback_hws": dropped_empty_fb_hws,
        "valid_only_before": _summ(vo_before),
        "valid_only_after": _summ(vo_after),
        "with_invalid_fallback_after": _summ(fb_after),
    }


def _compute_item4_for_subset(
    hw_records: Sequence[Mapping[str, Any]],
    att_by_sid_hid_arm: Mapping[Tuple[str, str, str], Sequence[Mapping[str, Any]]],
    tc_by_sid: Mapping[str, Mapping[int, Mapping[str, Any]]],
    tc_rows_subset: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Exact item 92/96 half-split spread & Spearman logic scoped to a homework subset."""
    all16_excluded = 0
    ranges_pp: List[float] = []
    all_same_n = all_1_n = all_0_n = all_mid_n = 0
    half_all_null_n = 0
    missing_valid_map_n = 0
    bad_choice_index_count = 0
    bad_half_ci_probs_n = 0
    valid_pairs: List[Tuple[List[float], List[float]]] = []
    full8_pairs: List[Tuple[List[float], List[float]]] = []
    base_trunc = base_actual = expl_trunc = expl_actual = 0

    for r in hw_records:
        sid = str(r.get("source_id") or "").strip()
        hid = str(r.get("homework_id") or "").strip()
        batts = att_by_sid_hid_arm.get((sid, hid, "__BASELINE__"), ())
        base_actual += len(batts)
        base_trunc += sum(1 for a in batts if bool(a.get("truncated")))
        for k in range(8):
            satts = att_by_sid_hid_arm.get((sid, hid, f"slot_{k}"), ())
            expl_actual += len(satts)
            expl_trunc += sum(1 for a in satts if bool(a.get("truncated")))
        for a in batts:
            if _as_int_strict(a.get("choice_index")) is None:
                bad_choice_index_count += 1
        for k in range(8):
            for a in att_by_sid_hid_arm.get((sid, hid, f"slot_{k}"), ()):
                if _as_int_strict(a.get("choice_index")) is None:
                    bad_choice_index_count += 1

        if r.get("all_correct_16_fallback"):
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
        t_map = tc_by_sid.get(sid) or {}
        va: List[float] = []
        vb: List[float] = []
        fa: List[float] = []
        fb: List[float] = []
        prob_half_null = False
        prob_missing_meta = False
        for k in range(8):
            if k not in t_map:
                prob_missing_meta = True
                break
            is_v = bool(t_map[k].get("valid"))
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
            "all_same_n": all_same_n,
            "all_1_n": all_1_n,
            "all_0_n": all_0_n,
            "all_mid_n": all_mid_n,
        },
        "all16_excluded_n": all16_excluded,
        "half_all_null_excluded_n": half_all_null_n,
        "missing_teacher_meta_n": missing_valid_map_n,
        "bad_choice_index_count": bad_choice_index_count,
        "bad_half_choice_index_problems_n": bad_half_ci_probs_n,
        "valid_only_half_split": _summarize_split_pairs(valid_pairs),
        "full8_with_baseline_fallback_half_split": _summarize_split_pairs(full8_pairs),
        "truncation_by_side": {
            "baseline_truncated": base_trunc,
            "baseline_actual": base_actual,
            "expl_truncated": expl_trunc,
            "expl_actual": expl_actual,
            "total_truncated": base_trunc + expl_trunc,
            "total_actual": base_actual + expl_actual,
        },
        "raw_diag_expl_overlap_all_slots": {
            "algo": "norm_ws_raw_longest_common_substring_all_slots",
            "total_slots": len(tc_rows_subset),
            "valid_slots": sum(1 for c in tc_rows_subset if bool(c.get("valid"))),
            "invalid_slots": sum(1 for c in tc_rows_subset if not bool(c.get("valid"))),
            "measurable_slots": len(overlap_vals),
            "unmeasurable_missing_slots": len(tc_rows_subset) - len(overlap_vals),
            "missing_diag_slots": miss_diag,
            "missing_expl_slots": miss_expl,
            "gt0_slots": sum(1 for x in overlap_vals if x > 0),
            "ge18_slots": sum(1 for x in overlap_vals if x >= 18),
            "max_chars": max(overlap_vals, default=0) if overlap_vals else None,
        },
        "note": "前4/后4按真实choice_index 0..3与4..7切分；正常未判按确判分母，半格全未判单列；full8中无效讲解关联同半原解。",
    }


def _compute_paired_near_vs_other(
    *,
    near_recs: Sequence[Mapping[str, Any]],
    near_bundle: Mapping[str, Any],
    other_bundle: Mapping[str, Any],
    other_name: str,
    manifest_by_sid_hid: Mapping[Tuple[str, str], Mapping[str, Any]],
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    """Item 3: paired same-problem comparison (near vs far OR near vs cross_hw)."""
    if not other_bundle.get("exists"):
        return {"status": "missing_run_dir", "other_name": other_name, "overlap_n": 0}

    near_by_sid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    near_incomplete_sids: Set[str] = set()
    near_ex_prob: Dict[str, str] = {}
    for r in near_recs:
        sid = str(r.get("source_id") or "").strip()
        if not r.get("complete", False) or r.get("base_acc") is None or r.get("mean8_acc") is None:
            near_incomplete_sids.add(sid)
            continue
        hid = str(r.get("homework_id") or "").strip()
        near_by_sid[sid].append((float(r["base_acc"]), float(r["mean8_acc"])))
        mr = manifest_by_sid_hid.get((sid, hid))
        if mr and mr.get("example"):
            near_ex_prob.setdefault(sid, str(mr["example"]))
    for bad_sid in near_incomplete_sids:
        near_by_sid.pop(bad_sid, None)

    other_by_sid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    other_incomplete_sids: Set[str] = set()

    if other_bundle["kind"] == "old_hw":
        for r in other_bundle["old_hw_eval"]:
            sid = str(r.get("source_id") or "").strip()
            if not r.get("complete", False) or r.get("base_acc") is None or r.get("mean8_acc") is None:
                other_incomplete_sids.add(sid)
                continue
            other_by_sid[sid].append((float(r["base_acc"]), float(r["mean8_acc"])))
    else:
        # pipeline.py v20 cross-hw homework_eval.jsonl: average hw1/hw2 equally within source_id!
        for r in other_bundle["hw_eval_rows"]:
            sid = str(r.get("source_id") or "").strip()
            det = r.get("detail") or {}
            sv = r.get("slot_valid") or {}
            hw_pairs: List[Tuple[float, float]] = []
            hw_ok = True
            for hk in ("hw1", "hw2"):
                hd = det.get(hk) or {}
                b_obj = hd.get("standard_solution") or {}
                if not b_obj.get("score_is_complete") or b_obj.get("score") is None:
                    hw_ok = False
                    break
                b_sc = float(b_obj["score"])
                s_vals: List[float] = []
                for k in range(8):
                    sk = str(k)
                    s_obj = hd.get(sk) or {}
                    if s_obj.get("skipped_tech_fail") is True:
                        hw_ok = False
                        break
                    is_v = bool(sv.get(sk, sv.get(k, False)))
                    if not is_v:
                        s_vals.append(b_sc)
                        continue
                    if not s_obj.get("score_is_complete") or s_obj.get("score") is None:
                        hw_ok = False
                        break
                    s_vals.append(float(s_obj["score"]))
                if not hw_ok or len(s_vals) != 8:
                    hw_ok = False
                    break
                hw_pairs.append((b_sc, sum(s_vals) / 8.0))
            if not hw_ok or len(hw_pairs) != 2:
                other_incomplete_sids.add(sid)
                continue
            other_by_sid[sid].extend(hw_pairs)

    ov_sids = sorted(set(near_by_sid.keys()) & set(other_by_sid.keys()))
    if not ov_sids:
        return {
            "status": "ok",
            "other_name": other_name,
            "other_kind": other_bundle["kind"],
            "overlap_n": 0,
            "same_source_all_4_ok_n": 0,
            "example_problem_mismatch_n": 0,
            "ref_mismatch_n": 0,
            "ex16_mismatch_n": 0,
            "tc8_mismatch_n": 0,
            "missing_provenance_n": 0,
            "near_incomplete_overlap_n": len(near_incomplete_sids & (set(other_by_sid.keys()) | other_incomplete_sids)),
            "other_incomplete_overlap_n": len(set(near_by_sid.keys()) & other_incomplete_sids),
            "near": None,
            "other": None,
            "near_minus_other_delta_pp": None,
            "near_minus_other_ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None},
            "same_source_strict": None,
        }

    ex_mm = ref_mm = ex16_mm = tc8_mm = miss_p = 0
    same_ok_sids: List[str] = []
    for sid in ov_sids:
        chk = _check_sameness_4way(sid, near_bundle, other_bundle, manifest_ex_prob=near_ex_prob.get(sid))
        if chk["missing"]:
            miss_p += 1
        else:
            if not chk["ex_prob_ok"]:
                ex_mm += 1
            if not chk["ref_ok"]:
                ref_mm += 1
            if not chk["ex16_ok"]:
                ex16_mm += 1
            if not chk["tc8_ok"]:
                tc8_mm += 1
        if chk["ok"]:
            same_ok_sids.append(sid)

    def _pair_stats(sids: Sequence[str]) -> Dict[str, Any]:
        if not sids:
            return {
                "n_problems": 0, "near": None, "other": None,
                "near_minus_other_delta_pp": None,
                "near_minus_other_ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None},
            }
        nb = [sum(x[0] for x in near_by_sid[s]) / len(near_by_sid[s]) for s in sids]
        ne = [sum(x[1] for x in near_by_sid[s]) / len(near_by_sid[s]) for s in sids]
        nd = [(e - b) * 100.0 for b, e in zip(nb, ne)]
        ob = [sum(x[0] for x in other_by_sid[s]) / len(other_by_sid[s]) for s in sids]
        oe = [sum(x[1] for x in other_by_sid[s]) / len(other_by_sid[s]) for s in sids]
        od = [(e - b) * 100.0 for b, e in zip(ob, oe)]
        dd = [x - y for x, y in zip(nd, od)]
        return {
            "n_problems": len(sids),
            "near": {
                "base_acc": sum(nb) / len(nb),
                "expl_mean8_acc": sum(ne) / len(ne),
                "delta_pp": sum(nd) / len(nd),
                "ci95_pp": paired_bootstrap_ci_pp(nd, n_resamples=bootstrap_samples, seed=seed),
            },
            "other": {
                "base_acc": sum(ob) / len(ob),
                "expl_mean8_acc": sum(oe) / len(oe),
                "delta_pp": sum(od) / len(od),
                "ci95_pp": paired_bootstrap_ci_pp(od, n_resamples=bootstrap_samples, seed=seed),
            },
            "near_minus_other_delta_pp": sum(dd) / len(dd),
            "near_minus_other_ci95_pp": paired_bootstrap_ci_pp(dd, n_resamples=bootstrap_samples, seed=seed),
        }

    all_stats = _pair_stats(ov_sids)
    strict_stats = _pair_stats(same_ok_sids)
    return {
        "status": "ok",
        "other_name": other_name,
        "other_kind": other_bundle["kind"],
        "overlap_n": len(ov_sids),
        "near_incomplete_overlap_n": len(near_incomplete_sids & (set(other_by_sid.keys()) | other_incomplete_sids)),
        "other_incomplete_overlap_n": len(set(near_by_sid.keys()) & other_incomplete_sids),
        "same_source_all_4_ok_n": len(same_ok_sids),
        "example_problem_mismatch_n": ex_mm,
        "ref_mismatch_n": ref_mm,
        "ex16_mismatch_n": ex16_mm,
        "tc8_mismatch_n": tc8_mm,
        "missing_provenance_n": miss_p,
        **all_stats,
        "same_source_strict": strict_stats,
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


def analyze_j013_group(
    *,
    group_name: str,
    run_dir: Path,
    manifest_jsonl: Optional[Path] = None,
    judge_ledger_jsonl: Optional[Path] = None,
    calib_summary_json: Optional[Path] = None,
    far_run_dir: Optional[Path] = None,
    cross_hw_dirs: Optional[Sequence[Path]] = None,
    is_paper_group: bool = False,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Run all 5 read-only J-013 diagnostic analyses for one near group."""
    assert_not_test_set_path(group_name)
    bundle = _load_run_bundle(run_dir)
    if not bundle.get("exists"):
        return {
            "schema": "j013_near_analysis_v1",
            "group_name": group_name,
            "status": "missing_run_dir",
            "run_dir_name": Path(run_dir).name,
            "is_paper_group": bool(is_paper_group),
            "item1_by_label": None,
            "item2_by_ex16_tier": None,
            "item3_same_problem_near_vs_other": None,
            "item4_spread_and_half_split": None,
            "item5_leak_screen": None,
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
    calib_summary = _read_json(calib_summary_json) if calib_summary_json is not None else None

    manifest_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for mr in manifest_rows:
        sid = str(mr.get("source_id") or "").strip()
        vid = str(mr.get("variant_id") or mr.get("homework_id") or "").strip()
        if sid and vid:
            manifest_by_key[(sid, vid)] = mr

    ledger_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for lr in ledger_rows:
        sid = str(lr.get("source_id") or lr.get("example_sid") or "").strip()
        vid = str(lr.get("variant_id") or lr.get("homework_id") or lr.get("pair_id") or "").strip()
        if not sid or not vid:
            continue
        # Only use calibration rows from author group if present
        if lr.get("group") is not None and str(lr.get("group")).strip().lower() != "author":
            continue
        ledger_by_key[(sid, vid)] = lr

    # Index attempts strictly by (source_id, homework_id, arm)
    att_by_sid_hid_arm: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for a in old_ha:
        sid = str(a.get("source_id") or "").strip()
        hid = str(a.get("homework_id") or "").strip()
        arm = str(a.get("arm") or "").strip()
        k_arm = "__BASELINE__" if _is_baseline_arm(arm) else arm
        att_by_sid_hid_arm[(sid, hid, k_arm)].append(a)

    # ---- Item 1: label classification & join ----
    recs_by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    raw_label_counts: Counter = Counter()
    expected_by_bucket: Dict[str, int] = Counter()
    label_conflict_n = 0
    rec_bucket_by_key: Dict[Tuple[str, str], str] = {}

    for (sid, vid), mr in manifest_by_key.items():
        lr = ledger_by_key.get((sid, vid))
        bkt, raw_lbl, conf = _classify_label_from_sources(
            sid=sid, hid=vid, manifest_row=mr, ledger_row=lr, is_paper_group=is_paper_group,
        )
        expected_by_bucket[bkt] += 1
        if conf:
            label_conflict_n += 1

    for r in old_he:
        sid = str(r.get("source_id") or "").strip()
        hid = str(r.get("homework_id") or "").strip()
        mr = manifest_by_key.get((sid, hid))
        lr = ledger_by_key.get((sid, hid))
        bkt, raw_lbl, conf = _classify_label_from_sources(
            sid=sid, hid=hid, manifest_row=mr, ledger_row=lr, is_paper_group=is_paper_group,
        )
        if conf and (sid, hid) not in manifest_by_key:
            label_conflict_n += 1
        recs_by_bucket[bkt].append(r)
        raw_label_counts[raw_lbl] += 1
        rec_bucket_by_key[(sid, hid)] = bkt

    ab_recs = list(recs_by_bucket.get("A", ())) + list(recs_by_bucket.get("B", ()))
    pre_recs = list(recs_by_bucket.get("prefilter", ()))
    miss_recs = list(recs_by_bucket.get("missing_label", ()))
    other_bkts = sorted(k for k in recs_by_bucket if k.startswith("other_"))

    exp_ab = (expected_by_bucket["A"] + expected_by_bucket["B"]) if manifest_by_key else None
    exp_pre = expected_by_bucket["prefilter"] if manifest_by_key else None
    exp_miss = expected_by_bucket["missing_label"] if manifest_by_key else None
    exp_all = len(manifest_by_key) if manifest_by_key else None

    item1_rows: Dict[str, Any] = {
        "A": _aggregate_hw_records_row(
            recs_by_bucket.get("A", ()),
            expected_hw_count=(expected_by_bucket["A"] if manifest_by_key else None),
            bootstrap_samples=bootstrap_samples, seed=seed, label_note="换数字A",
        ),
        "B": _aggregate_hw_records_row(
            recs_by_bucket.get("B", ()),
            expected_hw_count=(expected_by_bucket["B"] if manifest_by_key else None),
            bootstrap_samples=bootstrap_samples, seed=seed, label_note="小改B",
        ),
        "AB_combined": _aggregate_hw_records_row(
            ab_recs,
            expected_hw_count=exp_ab,
            bootstrap_samples=bootstrap_samples, seed=seed, label_note="裁判实判A+B合计",
        ),
        "prefilter": _aggregate_hw_records_row(
            pre_recs,
            expected_hw_count=exp_pre,
            bootstrap_samples=bootstrap_samples, seed=seed, label_note="规则预筛单列",
        ),
        "missing_label": _aggregate_hw_records_row(
            miss_recs,
            expected_hw_count=exp_miss,
            bootstrap_samples=bootstrap_samples, seed=seed,
            label_note=("无逐题裁判记录，不冒充A/B" if is_paper_group else "缺类单列"),
        ),
    }
    other_rows: Dict[str, Any] = {}
    for ob in other_bkts:
        other_rows[ob] = _aggregate_hw_records_row(
            recs_by_bucket[ob],
            expected_hw_count=(expected_by_bucket[ob] if manifest_by_key else None),
            bootstrap_samples=bootstrap_samples, seed=seed, label_note=f"其他档{ob}",
        )
    all_scope_label = "paper_all_no_per_item_ledger" if (is_paper_group and not ab_recs and not other_bkts) else "all_total"
    item1: Dict[str, Any] = {
        "has_manifest": bool(manifest_by_key),
        "has_per_item_ledger": bool(ledger_by_key),
        "label_conflict_n": label_conflict_n,
        "raw_label_counts": dict(sorted(raw_label_counts.items())),
        "manifest_expected_total": exp_all,
        "old_hw_eval_total": len(old_he),
        "rows": item1_rows,
        "other_label_rows": other_rows,
        "all_total_reference": _aggregate_hw_records_row(
            old_he, expected_hw_count=exp_all,
            bootstrap_samples=bootstrap_samples, seed=seed,
            label_note=("论文组全量（非A/B实判拆解）" if is_paper_group else "全量参考（含A/B与预筛）"),
        ),
        "all_scope_key": all_scope_label,
    }
    if calib_summary is not None:
        item1["calib_summary_author_dist"] = {
            "dist": dict(sorted((calib_summary.get("author_dist") or {}).items())),
            "prompt_version": calib_summary.get("prompt_version"),
            "denom": calib_summary.get("calib_denom"),
            "note": "t092_pipeline.py 校准仅落盘聚合 author_dist，未落盘逐题 author 类别；绝不把论文 89 统一冒充 A/B。",
        }

    # ---- Item 2: example 16-attempt tiers (0-4, 5-11, 12-16, example_unjudged) ----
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
            if ti.get("bad_index"):
                ex_bad_idx_sids.add(sid)
            if ti.get("reason") == "missing_example_row":
                ex_missing_sids.add(sid)
            aw, ar, hn = _baseline_hw_all_status(att_by_sid_hid_arm.get((sid, hid, "__BASELINE__"), ()))
            if hn:
                base_null_p[tkey].add(sid)
            elif aw:
                base_all_w[tkey].add(sid)
            elif ar:
                base_all_r[tkey].add(sid)
        tiers_out: Dict[str, Any] = {}
        for tkey in ("0-4", "5-11", "12-16", "example_unjudged"):
            agg_t = _aggregate_hw_records_row(
                by_tier[tkey], expected_hw_count=None,
                bootstrap_samples=bootstrap_samples, seed=seed,
                label_note=(scope_note if tkey != "example_unjudged" else "例题16次含未判/缺测单列"),
            )
            agg_t["base_all_wrong_8_problems"] = len(base_all_w[tkey])
            agg_t["base_all_right_8_problems"] = len(base_all_r[tkey])
            agg_t["base_null_problems"] = len(base_null_p[tkey])
            tiers_out[tkey] = agg_t
        return {
            "total_hws": len(recs),
            "bad_ex16_index_problems": len(ex_bad_idx_sids),
            "missing_ex16_problems": len(ex_missing_sids),
            "tiers": tiers_out,
        }

    item2: Dict[str, Any] = {
        "AB_combined": _build_item2_scope(ab_recs, "A/B合计口径"),
        "prefilter": _build_item2_scope(pre_recs, "规则预筛单列"),
    }
    if miss_recs:
        item2["missing_label"] = _build_item2_scope(miss_recs, "无逐题类别单列（非A/B）" if is_paper_group else "缺类单列")
    if is_paper_group:
        item2["paper_all"] = _build_item2_scope(old_he, "论文组全量（按例题16次分档）")

    # ---- Item 3: same-problem near vs far (+ optional cross_hw separately) ----
    item3: Dict[str, Any] = {}
    if far_run_dir is not None:
        far_bundle = _load_run_bundle(far_run_dir)
        item3["vs_far_AB_combined"] = _compute_paired_near_vs_other(
            near_recs=ab_recs, near_bundle=bundle, other_bundle=far_bundle,
            other_name=far_bundle["dir_name"], manifest_by_sid_hid=manifest_by_key,
            bootstrap_samples=bootstrap_samples, seed=seed,
        )
        item3["vs_far_prefilter"] = _compute_paired_near_vs_other(
            near_recs=pre_recs, near_bundle=bundle, other_bundle=far_bundle,
            other_name=far_bundle["dir_name"], manifest_by_sid_hid=manifest_by_key,
            bootstrap_samples=bootstrap_samples, seed=seed,
        )
        item3["vs_far_all"] = _compute_paired_near_vs_other(
            near_recs=old_he, near_bundle=bundle, other_bundle=far_bundle,
            other_name=far_bundle["dir_name"], manifest_by_sid_hid=manifest_by_key,
            bootstrap_samples=bootstrap_samples, seed=seed,
        )
    else:
        item3["vs_far_all"] = {"status": "missing_run_dir", "overlap_n": 0}

    if cross_hw_dirs:
        cross_list: List[Dict[str, Any]] = []
        for cd in cross_hw_dirs:
            cb = _load_run_bundle(cd)
            cross_list.append({
                "cross_dir_name": cb["dir_name"],
                "AB_combined": _compute_paired_near_vs_other(
                    near_recs=ab_recs, near_bundle=bundle, other_bundle=cb,
                    other_name=cb["dir_name"], manifest_by_sid_hid=manifest_by_key,
                    bootstrap_samples=bootstrap_samples, seed=seed,
                ),
                "all": _compute_paired_near_vs_other(
                    near_recs=old_he, near_bundle=bundle, other_bundle=cb,
                    other_name=cb["dir_name"], manifest_by_sid_hid=manifest_by_key,
                    bootstrap_samples=bootstrap_samples, seed=seed,
                ),
            })
        item3["vs_cross_hw_separate"] = cross_list

    # ---- Item 4: spread & front-4 / back-4 Spearman (items 92 & 96 exact logic) ----
    def _tc_rows_for_recs(recs: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        sids = {str(r.get("source_id") or "").strip() for r in recs}
        return [c for c in tc_rows if str(c.get("source_id") or "").strip() in sids]

    item4: Dict[str, Any] = {
        "AB_combined": _compute_item4_for_subset(ab_recs, att_by_sid_hid_arm, tc_by_sid, _tc_rows_for_recs(ab_recs)),
        "prefilter": _compute_item4_for_subset(pre_recs, att_by_sid_hid_arm, tc_by_sid, _tc_rows_for_recs(pre_recs)),
        "all": _compute_item4_for_subset(old_he, att_by_sid_hid_arm, tc_by_sid, tc_rows),
        "tc_scope_note": "raw_diag_expl_overlap_all_slots 在子集按 source_id 过滤；若同一例题跨 A/B 与预筛两桶，以 all 桶为去重总计。",
    }

    # ---- Item 5: leak screen & sensitivity recomputation ----
    leak_cat_by_key: Dict[Tuple[str, str, int], str] = {}
    leak_counts_by_scope: Dict[str, Counter] = defaultdict(Counter)
    leak_rule_counts: Counter = Counter()
    invalid_slots_excluded_by_scope: Dict[str, int] = Counter()
    all16_hws_excluded_by_scope: Dict[str, int] = Counter()

    for r in old_he:
        sid = str(r.get("source_id") or "").strip()
        hid = str(r.get("homework_id") or "").strip()
        bkt = rec_bucket_by_key.get((sid, hid), "missing_label")
        scopes = ["all"]
        if bkt in ("A", "B"):
            scopes.append("AB_combined")
        elif bkt == "prefilter":
            scopes.append("prefilter")
        else:
            scopes.append("missing_label")

        if r.get("all_correct_16_fallback"):
            for sc in scopes:
                all16_hws_excluded_by_scope[sc] += 1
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
                    invalid_slots_excluded_by_scope[sc] += 1
                continue
            expl_text = str((cand or {}).get("explanation") or "")
            res_l = _classify_leak_one_pair(
                explanation=expl_text,
                hw_problem=hw_prob,
                hw_answer=hw_ans,
                hw_solution=hw_sol,
                ex_problem=ex_prob,
                ex_solution=ex_sol,
                ex_answer=ex_ans,
            )
            cat = str(res_l["category"])
            rule = str(res_l["rule"])
            leak_cat_by_key[(sid, hid, si)] = cat
            leak_rule_counts[rule] += 1
            for sc in scopes:
                leak_counts_by_scope[sc][cat] += 1

    def _build_item5_scope(scope_key: str, recs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        c = leak_counts_by_scope[scope_key]
        cats = ("confirmed_leak", "suspect_uncertain", "in_example_already", "number_coincidence", "clean_no_hit", "uncheckable")
        cat_dict = {k: int(c.get(k, 0)) for k in cats}
        total_checked = sum(cat_dict.values())
        return {
            "total_valid_hw_slot_pairs": total_checked,
            "invalid_fallback_slots_excluded": int(invalid_slots_excluded_by_scope.get(scope_key, 0)),
            "all16_hws_excluded": int(all16_hws_excluded_by_scope.get(scope_key, 0)),
            "category_counts": cat_dict,
            "human_review_candidate_pairs": cat_dict["confirmed_leak"] + cat_dict["suspect_uncertain"],
            "recompute_drop_confirmed": _recompute_after_leak_exclusion(
                recs, leak_cat_by_key, {"confirmed_leak"},
                bootstrap_samples=bootstrap_samples, seed=seed,
            ),
            "recompute_drop_confirmed_and_suspect": _recompute_after_leak_exclusion(
                recs, leak_cat_by_key, {"confirmed_leak", "suspect_uncertain"},
                bootstrap_samples=bootstrap_samples, seed=seed,
            ),
        }

    item5: Dict[str, Any] = {
        "method": "rule_based_v1_zero_llm",
        "limitations": (
            "仅用现成文本做确定性规则筛查，零新增模型调用；不把数字相同直接认泄答。"
            "漏检限制：无法可靠捕捉改写泄答、等价公式改写（如分数/小数未全覆盖）、"
            "仅泄露关键中间数或解法思路但无长连续重合的情况；"
            "若 candidate>0 需在授权机内由人工复核，严禁将原文抄出报告。"
        ),
        "rule_hit_counts_all": dict(sorted(leak_rule_counts.items())),
        "AB_combined": _build_item5_scope("AB_combined", ab_recs),
        "prefilter": _build_item5_scope("prefilter", pre_recs),
        "all": _build_item5_scope("all", old_he),
    }
    if miss_recs:
        item5["missing_label"] = _build_item5_scope("missing_label", miss_recs)

    result = {
        "schema": "j013_near_analysis_v1",
        "group_name": group_name,
        "status": "ok",
        "run_dir_name": bundle["dir_name"],
        "is_paper_group": bool(is_paper_group),
        "bootstrap_samples": int(bootstrap_samples),
        "seed": int(seed),
        "calls": 0,
        "failures": 0,
        "item1_by_label": item1,
        "item2_by_ex16_tier": item2,
        "item3_same_problem_near_vs_other": item3,
        "item4_spread_and_half_split": item4,
        "item5_leak_screen": item5,
    }

    # Anti-leak check against any raw text present in inputs
    forbidden_samples: List[str] = []
    for r in old_he:
        for k in ("homework_problem", "homework_answer"):
            if r.get(k):
                forbidden_samples.append(str(r[k]))
    for r in ref_by_sid.values():
        for k in ("example_problem", "ref_solution_visible"):
            if r.get(k):
                forbidden_samples.append(str(r[k]))
    for c in tc_rows:
        for k in ("diagnosis", "explanation"):
            if c.get(k):
                forbidden_samples.append(str(c[k]))
    _assert_no_text_leak(result, forbidden_samples)
    return result


def analyze_j013_suite(
    groups_cfg: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Run analyze_j013_group across multiple named groups without conflating missing with zero."""
    out_groups: Dict[str, Any] = {}
    ok_n = 0
    miss_n = 0
    for cfg in groups_cfg:
        name = str(cfg["group_name"])
        res = analyze_j013_group(
            group_name=name,
            run_dir=Path(cfg["run_dir"]),
            manifest_jsonl=Path(cfg["manifest_jsonl"]) if cfg.get("manifest_jsonl") else None,
            judge_ledger_jsonl=Path(cfg["judge_ledger_jsonl"]) if cfg.get("judge_ledger_jsonl") else None,
            calib_summary_json=Path(cfg["calib_summary_json"]) if cfg.get("calib_summary_json") else None,
            far_run_dir=Path(cfg["far_run_dir"]) if cfg.get("far_run_dir") else None,
            cross_hw_dirs=[Path(p) for p in (cfg.get("cross_hw_dirs") or ())],
            is_paper_group=bool(cfg.get("is_paper_group", False)),
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        out_groups[name] = res
        if res["status"] == "ok":
            ok_n += 1
        else:
            miss_n += 1
    return {
        "schema": "j013_near_analysis_suite_v1",
        "status": "ok" if miss_n == 0 else "partial_missing_groups",
        "groups_total": len(groups_cfg),
        "groups_ok": ok_n,
        "groups_missing": miss_n,
        "calls": 0,
        "failures": 0,
        "bootstrap_samples": int(bootstrap_samples),
        "seed": int(seed),
        "groups": out_groups,
    }
