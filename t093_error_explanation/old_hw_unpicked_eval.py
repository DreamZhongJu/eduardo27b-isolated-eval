"""Item 42/51/60: Old-homework Near/Far unpicked evaluation (all 8 explanations, NO picking).

Exam semantics (item 60, per plan v2 "学生的错误" and "不合格的讲解"):
  - 16/16 all-correct examples: do NOT generate teacher explanations; evaluate ONLY the fixed
    standard solution 8x on each homework, set mean8_acc = base_acc (delta = 0.0), and KEEP
    them in the expected & paired denominator while also reporting all_correct_16_problems.
  - Real invalid teacher explanations (blank, too long, missing/bad tags; technical_failure=False):
    in EXAM mode, fall back to the same-batch fixed standard solution 8x mean (`base_acc`) and
    report fallback count & rate. (Zero-scoring applies ONLY to picking/selection, NEVER exam.)
  - Real technical failures (incl. tokenizer error), unjudged, missing choice, or short return:
    NEVER fall back; mark homework incomplete (metrics None, rc=4, OLD_HW_UNPICKED_INCOMPLETE).

Also enforces:
  - Train & dev strictly separated; zero test-set paths.
  - author_paper (forced dev 89) -> near_author_paper; prefilter_dropped -> near_self_prefilter;
    judge A/B -> near_self_built; judge C/D -> far; judge E/unjudged -> excluded and counted.
  - Strict cache reuse: same split, verified ref required, exact unique teacher slots 0..K-1.
  - Synchronous pre-registration before bounded asyncio.Semaphore(concurrency) per-problem loop.
  - Persists per-attempt verdicts in old_hw_attempts.jsonl (0600, server-only).
  - Problem-level equal weighting + 95% paired bootstrap CI strictly by source_id.
  - `proceed_to_step4` is ALWAYS False.
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .constants import (
    BASELINE_ARM, DEFAULT_BOOTSTRAP_SAMPLES, DEFAULT_SEED,
    EXAMPLE_ATTEMPTS_PER_PROBLEM, HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    REF_SOLVE_ENABLE_THINKING, REF_SOLVE_MAX_ATTEMPTS,
    REF_SOLVE_REQUESTED_MAX_TOKENS, REF_SOLVE_SYSTEM_PROMPT,
    REF_SOLVE_TEMPERATURE, REF_SOLVE_TOP_P,
    STUDENT_MAX_TOKENS, STUDENT_TEMPERATURE, STUDENT_TOP_P,
    TEACHER_ENABLE_THINKING, TEACHER_MAX_TOKENS, TEACHER_SLOTS_TRAIN,
    TEACHER_TEMPERATURE, TEACHER_TOP_P,
)
from .grading import HybridMathGrader
from .isolation import (
    assert_not_test_set_path, assert_student_isolation, assert_teacher_isolation,
    build_student_example_messages, build_student_homework_messages,
    build_teacher_messages, explanation_token_cap_for_mode, explanation_word_hint,
    strip_thinking, validate_teacher_candidate,
)
from .selection import paired_bootstrap_ci_pp, select_wrong_attempts

LOW_FAR_N_NOTE = "题数少，只看方向"
NEAR_LABELS = frozenset({"A", "B"})
FAR_LABELS = frozenset({"C", "D"})
PREFILTER_LABELS = frozenset({"PREFILTER_DROPPED", "PREFILTER_AB", "PREFILTER", "RULE_AB"})
CELL_SPECS: tuple[tuple[str, str], ...] = (
    ("far", "远组（C/D，主看）"),
    ("near_self_built", "近组-自建-裁判实判（A/B，对照）"),
    ("near_self_prefilter", "近组-自建-规则预筛（单列，不算实判A/B）"),
    ("near_author_paper", "近组-原论文（对照）"),
)



def _align_choices_by_index(
    choices: Sequence[Mapping[str, Any]],
    expected_n: int,
) -> tuple[Optional[list[dict[str, Any]]], bool, str]:
    """Verify & reorder OpenAI choice dicts strictly by API `choice_index`.

    Returns (aligned_list_or_None, ok, index_source_or_error).
    - If ALL choices omit `choice_index` (synthetic stubs): accepts positionally with
      source='position_no_api_index' when len == expected_n.
    - If SOME (not all) carry `choice_index`: fails closed ('mixed_choice_index_presence').
    - If ALL carry `choice_index`: requires strict ints (no bool), unique, exact 0..expected_n-1,
      and reorders strictly by `choice_index` (never trusting list order).
    """
    n = int(expected_n)
    if len(choices) != n:
        return None, False, f"choice_count_mismatch:{len(choices)}!={n}"
    has_key = [("choice_index" in c) for c in choices]
    if not any(has_key):
        return [dict(c) for c in choices], True, "position_no_api_index"
    if not all(has_key):
        return None, False, "mixed_choice_index_presence"
    by_idx: dict[int, dict[str, Any]] = {}
    for c in choices:
        ri = c.get("choice_index")
        if not isinstance(ri, int) or isinstance(ri, bool):
            return None, False, f"invalid_choice_index:{ri!r}"
        if ri < 0 or ri >= n:
            return None, False, f"out_of_range_choice_index:{ri}"
        if ri in by_idx:
            return None, False, f"duplicate_choice_index:{ri}"
        by_idx[ri] = dict(c)
    if len(by_idx) != n:
        return None, False, "incomplete_choice_index_set"
    return [by_idx[i] for i in range(n)], True, "api_choice_index"


def classify_old_hw_cell(hw: Mapping[str, Any]) -> tuple[str, str]:
    lbl = str(hw.get("grade_label") or "").strip().upper()
    st = str(hw.get("source_type") or "").strip().lower()
    orig = str(hw.get("origin") or "").strip().lower()
    is_paper = any(t in st for t in ("author", "paper", "original")) or any(t in orig for t in ("author", "paper", "original"))
    if is_paper and hw.get("force_near_author_paper", False) is True:
        return "near", "near_author_paper"
    if hw.get("prefilter_hit") is True or lbl in PREFILTER_LABELS:
        return "near_prefilter", "near_self_prefilter"
    if lbl in NEAR_LABELS:
        return "near", "near_author_paper" if is_paper else "near_self_built"
    if lbl in FAR_LABELS:
        return "far", "far"
    if lbl == "E":
        return "irrelevant", "irrelevant_E"
    return "unjudged", "unjudged"


def _write_json_excl_0600(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _write_jsonl_excl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    assert_not_test_set_path(path)
    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _load_reuse_cache(
    cache_dir: Path,
    expected_split: str,
    *,
    expected_cap_mode: str = "default",
    expected_length_hint: bool = False,
) -> dict[str, Any]:
    assert_not_test_set_path(cache_dir)
    sum_p = cache_dir / "summary.json"
    if not sum_p.is_file():
        raise FileNotFoundError(f"REUSE_CACHE_MISSING_SUMMARY: {sum_p}")
    c_meta = json.loads(sum_p.read_text(encoding="utf-8"))
    c_sp = str(c_meta.get("split") or "").strip().lower()
    if c_sp != expected_split:
        raise ValueError(f"REUSE_CACHE_SPLIT_MISMATCH: cache={c_sp!r} != expected={expected_split!r}")
    if "cap_mode" not in c_meta or not str(c_meta.get("cap_mode") or "").strip():
        raise ValueError("REUSE_CACHE_MISSING_CAP_MODE")
    if str(c_meta.get("cap_mode")).strip().lower() != expected_cap_mode:
        raise ValueError(f"REUSE_CACHE_CAP_MODE_MISMATCH: cache={c_meta.get('cap_mode')!r} != expected={expected_cap_mode!r}")
    if "length_hint_enabled" not in c_meta or not isinstance(c_meta.get("length_hint_enabled"), bool):
        raise ValueError("REUSE_CACHE_MISSING_LENGTH_HINT_FLAG")
    if bool(c_meta.get("length_hint_enabled")) != bool(expected_length_hint):
        raise ValueError(f"REUSE_CACHE_LENGTH_HINT_MISMATCH: cache={c_meta.get('length_hint_enabled')!r} != expected={expected_length_hint!r}")
    ref_map = {str(r["source_id"]): r for r in _read_jsonl(cache_dir / "ref_solutions.jsonl")} if (cache_dir / "ref_solutions.jsonl").is_file() else {}
    ex_map = {str(r["source_id"]): r for r in _read_jsonl(cache_dir / "example_attempts.jsonl")} if (cache_dir / "example_attempts.jsonl").is_file() else {}
    t_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if (cache_dir / "teacher_candidates.jsonl").is_file():
        for r in _read_jsonl(cache_dir / "teacher_candidates.jsonl"):
            t_map[str(r["source_id"])].append(r)
        for sid in t_map:
            t_map[sid].sort(key=lambda x: int(x["slot_idx"]))
    return {"refs": ref_map, "examples": ex_map, "teachers": dict(t_map)}


def aggregate_old_hw_cells(
    *,
    hw_records: Sequence[Mapping[str, Any]],
    split_name: str,
    expected_by_cell: Optional[Mapping[str, Mapping[str, set[Any]]]] = None,
    problem_status_by_sid: Optional[Mapping[str, str]] = None,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    cell_probs: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    cell_hw_eval_cnt: dict[str, int] = defaultdict(int)
    cell_inc_hw: dict[str, int] = defaultdict(int)
    cell_tn: dict[str, int] = defaultdict(int)
    cell_td: dict[str, int] = defaultdict(int)
    cell_fb: dict[str, int] = defaultdict(int)
    cell_ts: dict[str, int] = defaultdict(int)
    cell_over_len: dict[str, int] = defaultdict(int)
    cell_judgeable_ts: dict[str, int] = defaultdict(int)
    cell_valid_only_probs: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    cell_valid_only_slots: dict[str, int] = defaultdict(int)
    cell_valid_only_hws: dict[str, int] = defaultdict(int)
    cell_fb_reasons: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    cell_bounds: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    cell_b_null: dict[str, int] = defaultdict(int)
    cell_b_att: dict[str, int] = defaultdict(int)
    cell_e_null: dict[str, int] = defaultdict(int)
    cell_e_att: dict[str, int] = defaultdict(int)
    excluded = {"irrelevant_E": 0, "unjudged": 0}
    trunc_num = trunc_den = 0
    for rec in hw_records:
        grp, cell = str(rec["transfer_group"]), str(rec["cell_key"])
        if grp in ("irrelevant", "unjudged"):
            excluded[cell] = excluded.get(cell, 0) + 1
            continue
        cell_hw_eval_cnt[cell] += 1
        tn, td = int(rec.get("truncated_attempts", 0) or 0), int(rec.get("planned_attempts", 0) or 0)
        trunc_num += tn; trunc_den += td; cell_tn[cell] += tn; cell_td[cell] += td
        cell_fb[cell] += int(rec.get("invalid_fallback_slots", 0) or 0)
        cell_ts[cell] += int(rec.get("total_teacher_slots", 0) or 0)
        cell_over_len[cell] += int(rec.get("over_length_slots", 0) or 0)
        cell_judgeable_ts[cell] += int(rec.get("returned_judgeable_slots", 0) or 0)
        for rk, rv in (rec.get("invalid_fallback_reason_counts") or {}).items():
            cell_fb_reasons[cell][str(rk)] += int(rv)
        if not rec.get("complete", False) or rec.get("base_acc") is None or rec.get("mean8_acc") is None:
            cell_inc_hw[cell] += 1
            continue
        sid_r = str(rec["source_id"])
        cell_probs[cell][sid_r].append((float(rec["base_acc"]), float(rec["mean8_acc"])))
        _def_d = (float(rec["mean8_acc"]) - float(rec["base_acc"])) * 100.0
        _d_lo = float(rec["delta_low_pp"]) if rec.get("delta_low_pp") is not None else _def_d
        _d_hi = float(rec["delta_high_pp"]) if rec.get("delta_high_pp") is not None else _def_d
        cell_bounds[cell][sid_r].append((_d_lo, _d_hi))
        cell_b_null[cell] += int(rec.get("base_null_count", 0) or 0)
        cell_b_att[cell] += int(rec.get("base_actual_attempts", 0) or 0)
        cell_e_null[cell] += int(rec.get("expl_null_count", 0) or 0)
        cell_e_att[cell] += int(rec.get("expl_actual_attempts", 0) or 0)
        # Item 71 supplementary valid-only row (non-all16 homeworks with >=1 valid evaluated slot)
        if not rec.get("all_correct_16_fallback", False):
            s_scores = list(rec.get("slot_scores") or ())
            s_modes = list(rec.get("slot_modes") or ())
            valid_vals = [float(sc) for sc, md in zip(s_scores, s_modes) if md == "valid_evaluated" and sc is not None]
            if valid_vals:
                cell_valid_only_probs[cell][sid_r].append((float(rec["base_acc"]), sum(valid_vals) / len(valid_vals)))
                cell_valid_only_slots[cell] += len(valid_vals)
                cell_valid_only_hws[cell] += 1

    rows: list[dict[str, Any]] = []
    any_cell_incomplete = False
    for cell_key, label_zh in CELL_SPECS:
        by_sid = cell_probs.get(cell_key) or {}
        exp_info = (expected_by_cell or {}).get(cell_key) or {}
        exp_sids: set[str] = set(exp_info.get("sids") or set())
        exp_hws: set[Any] = set(exp_info.get("hws") or set())
        n_exp_p = len(exp_sids) if expected_by_cell is not None else len(by_sid)
        n_exp_h = len(exp_hws) if expected_by_cell is not None else int(cell_hw_eval_cnt.get(cell_key, 0))
        n_all16 = n_nowrong = n_reffail = n_exinc = 0
        if problem_status_by_sid and exp_sids:
            for sid in exp_sids:
                pst = problem_status_by_sid.get(sid, "")
                if pst in ("all_correct_16", "evaluated_all_correct_16"): n_all16 += 1
                elif pst == "no_usable_wrong": n_nowrong += 1
                elif pst == "ref_failed_4x": n_reffail += 1
                elif pst == "example_incomplete": n_exinc += 1
        n_inc = int(cell_inc_hw.get(cell_key, 0))
        # Item 60: all_correct_16 IS evaluated (in by_sid), so only truly skipped sids are subtracted from gap!
        gap = max(0, n_exp_p - (len(by_sid) + n_nowrong + n_reffail + n_exinc)) if expected_by_cell is not None else 0
        skipped_hws = sum(
            1 for (hs, _) in exp_hws
            if problem_status_by_sid and problem_status_by_sid.get(hs, "") in ("no_usable_wrong", "ref_failed_4x", "example_incomplete")
        )
        hw_gap = max(0, (n_exp_h - skipped_hws) - int(cell_hw_eval_cnt.get(cell_key, 0))) if expected_by_cell is not None else 0
        cell_ok = (n_inc == 0 and n_reffail == 0 and n_exinc == 0 and gap == 0 and hw_gap == 0)
        if not cell_ok and n_exp_p > 0:
            any_cell_incomplete = True
        c_trunc = (cell_tn[cell_key] / cell_td[cell_key]) if cell_td[cell_key] > 0 else None
        fb_n, ts_n = int(cell_fb.get(cell_key, 0)), int(cell_ts.get(cell_key, 0))
        fb_rate = (fb_n / ts_n) if ts_n > 0 else None
        base_fields = {
            "split": split_name, "cell": cell_key, "label": label_zh,
            "expected_problems": n_exp_p, "expected_homeworks": n_exp_h,
            "n_problems": len(by_sid), "n_homeworks": int(cell_hw_eval_cnt.get(cell_key, 0)),
            "all_correct_16_problems": n_all16, "no_usable_wrong_problems": n_nowrong,
            "ref_failed_4x_problems": n_reffail, "example_incomplete_problems": n_exinc,
            "incomplete_homeworks": n_inc, "missing_problem_gap": gap, "missing_homework_gap": hw_gap,
            "truncation_rate": c_trunc,
            "invalid_fallback_slots": fb_n, "total_teacher_slots": ts_n, "invalid_fallback_rate": fb_rate,
            "base_null_count": int(cell_b_null[cell_key]),
            "base_actual_attempts": int(cell_b_att[cell_key]),
            "base_null_rate": (cell_b_null[cell_key] / cell_b_att[cell_key]) if cell_b_att[cell_key] > 0 else None,
            "expl_null_count": int(cell_e_null[cell_key]),
            "expl_actual_attempts": int(cell_e_att[cell_key]),
            "expl_null_rate": (cell_e_null[cell_key] / cell_e_att[cell_key]) if cell_e_att[cell_key] > 0 else None,
            "null_rate_warning": bool(
                (cell_b_att[cell_key] > 0 and cell_b_null[cell_key] * 50 > cell_b_att[cell_key])
                or (cell_e_att[cell_key] > 0 and cell_e_null[cell_key] * 50 > cell_e_att[cell_key])
            ),
            "over_length_slots": int(cell_over_len.get(cell_key, 0)),
            "returned_judgeable_slots": int(cell_judgeable_ts.get(cell_key, 0)),
            "over_length_rate": (
                cell_over_len[cell_key] / cell_judgeable_ts[cell_key]
                if cell_judgeable_ts[cell_key] > 0 else None
            ),
            "invalid_fallback_reason_counts": dict(sorted(cell_fb_reasons[cell_key].items())),
            "valid_only_supplementary": (
                {
                    "n_problems": len(cell_valid_only_probs[cell_key]),
                    "n_homeworks": int(cell_valid_only_hws[cell_key]),
                    "n_valid_slots": int(cell_valid_only_slots[cell_key]),
                    "base_acc": (
                        _vo_b := sum(sum(x[0] for x in vs) / len(vs) for vs in cell_valid_only_probs[cell_key].values()) / len(cell_valid_only_probs[cell_key])
                    ),
                    "valid_only_acc": (
                        _vo_e := sum(sum(x[1] for x in vs) / len(vs) for vs in cell_valid_only_probs[cell_key].values()) / len(cell_valid_only_probs[cell_key])
                    ),
                    "delta_pp": (_vo_e - _vo_b) * 100.0,
                    "note": "仅参考：只算合格讲解（剔除退回槽，存在样本选择局限），不替代主表",
                }
                if cell_ok and cell_valid_only_probs[cell_key]
                else {
                    "n_problems": 0, "n_homeworks": 0, "n_valid_slots": 0,
                    "base_acc": None, "valid_only_acc": None, "delta_pp": None,
                    "note": "无合格讲解或存在缺测",
                }
            ),
        }
        if not by_sid or not cell_ok:
            rows.append({
                **base_fields, "complete": bool(cell_ok and n_exp_p > 0),
                "base_acc": None, "expl_mean8_acc": None, "delta_pp": None,
                "delta_low_pp": None, "delta_high_pp": None,
                "ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None},
                "note": "存在缺测/失败，不出全体差" if (n_exp_p > 0 and not cell_ok) else ("无可用错" if n_exp_p > 0 else "无样本"),
            })
            continue
        pb = [sum(x[0] for x in vs) / len(vs) for vs in by_sid.values()]
        pe = [sum(x[1] for x in vs) / len(vs) for vs in by_sid.values()]
        pd = [(e - b) * 100.0 for b, e in zip(pb, pe)]
        ci = paired_bootstrap_ci_pp(pd, n_resamples=int(bootstrap_samples), seed=int(seed))
        b_list = list(cell_bounds[cell_key].values())
        d_lo_mean = sum(sum(x[0] for x in vs) / len(vs) for vs in b_list) / len(b_list) if b_list else None
        d_hi_mean = sum(sum(x[1] for x in vs) / len(vs) for vs in b_list) / len(b_list) if b_list else None
        note_parts = []
        if cell_key == "far" and len(by_sid) < 30:
            note_parts.append(LOW_FAR_N_NOTE)
        elif len(by_sid) < 20:
            note_parts.append("题数少，只看方向")
        if base_fields["null_rate_warning"]:
            note_parts.append("未判偏多，只看范围")
        rows.append({
            **base_fields, "complete": True,
            "base_acc": sum(pb) / len(pb), "expl_mean8_acc": sum(pe) / len(pe),
            "delta_pp": sum(pd) / len(pd),
            "delta_low_pp": d_lo_mean, "delta_high_pp": d_hi_mean,
            "ci95_pp": ci, "note": "；".join(note_parts),
        })
    return {
        "split": split_name, "rows": rows, "excluded_homeworks": excluded,
        "any_cell_incomplete": any_cell_incomplete,
        "truncation_rate": (trunc_num / trunc_den) if trunc_den > 0 else None,
        "invalid_fallback_slots_total": sum(cell_fb.values()),
        "total_teacher_slots_total": sum(cell_ts.values()),
        "proceed_to_step4": False,
        "training_decision": "NEVER_FROM_NEAR_OR_UNPICKED_USE_CROSS_HOMEWORK_ONLY",
    }


async def run_old_hw_unpicked_eval(
    *,
    problem_rows: Sequence[Mapping[str, Any]],
    split_name: str,
    run_dir: Path,
    teacher_backend: Any,
    student_backend: Any,
    grader: HybridMathGrader,
    count_tokens_fn: Callable[[str], int],
    reuse_example_teacher_dir: Optional[Path] = None,
    concurrency: int = 1,
    deadline_epoch: Optional[int] = None,
    cap_mode: str = "default",
    enable_length_hint: bool = False,
    example_attempts: int = EXAMPLE_ATTEMPTS_PER_PROBLEM,
    teacher_slots: int = TEACHER_SLOTS_TRAIN,
    hw_attempts: int = HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    sp = str(split_name).strip().lower()
    if sp not in ("train", "dev"):
        raise ValueError(f"unsupported split_name={split_name!r}; test split is strictly forbidden")
    assert_not_test_set_path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"run_dir must be a fresh exclusive directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)

    cap_mode_norm = str(cap_mode or "default").strip().lower()
    if cap_mode_norm not in ("default", "fallback_1x"):
        raise ValueError(f"unsupported cap_mode={cap_mode!r}")
    cache = _load_reuse_cache(reuse_example_teacher_dir, sp, expected_cap_mode=cap_mode_norm, expected_length_hint=bool(enable_length_hint)) if reuse_example_teacher_dir is not None else None
    t0 = time.monotonic()

    # Synchronous pre-registration BEFORE any async gather (prevents O(N^2) and shrinking denominators on deadline_hit)
    expected_by_cell: dict[str, dict[str, set[Any]]] = {k: {"sids": set(), "hws": set()} for k, _ in CELL_SPECS}
    expected_excluded: dict[str, int] = {"irrelevant_E": 0, "unjudged": 0}
    seen_sids: set[str] = set()
    for row in problem_rows:
        sid = str(row["source_id"]).strip()
        if not sid:
            raise ValueError("missing source_id in problem_rows")
        if sid in seen_sids:
            raise ValueError(f"duplicate source_id in problem_rows: {sid}")
        seen_sids.add(sid)
        for hw in (row.get("homeworks") or ()):
            grp, cell = classify_old_hw_cell(hw)
            hid = str(hw.get("homework_id") or "").strip()
            if grp in ("irrelevant", "unjudged"):
                expected_excluded[cell] = expected_excluded.get(cell, 0) + 1
            else:
                expected_by_cell[cell]["sids"].add(sid)
                expected_by_cell[cell]["hws"].add((sid, hid))

    total_calls = total_failures = reused_problems = 0
    ref_failed_4x = example_incomplete = all_correct_16 = no_usable_wrong = 0
    deadline_hit = False
    problem_status_by_sid: dict[str, str] = {}
    ref_disk: list[dict[str, Any]] = []
    ex_disk: list[dict[str, Any]] = []
    t_disk: list[dict[str, Any]] = []
    hw_eval_disk: list[dict[str, Any]] = []
    hw_att_disk: list[dict[str, Any]] = []
    hw_summary_recs: list[dict[str, Any]] = []

    sem = asyncio.Semaphore(max(1, min(32, int(concurrency))))

    async def _process_one(row: Mapping[str, Any]) -> None:
        nonlocal total_calls, total_failures, reused_problems, ref_failed_4x
        nonlocal example_incomplete, all_correct_16, no_usable_wrong, deadline_hit
        async with sem:
            if deadline_epoch is not None and time.time() >= float(deadline_epoch) - 180.0:
                deadline_hit = True
                return
            sid = str(row["source_id"]).strip()
            ex_prob, ex_ans = str(row["source_problem"]), str(row["source_answer"])
            hws_all = list(row.get("homeworks") or ())

            # 1) Fixed verified reference solution
            ref_vis = None; ref_src = "missing"
            cached_ref = cache["refs"].get(sid) if cache else None
            if cache and sid in cache["examples"] and not (
                cached_ref and cached_ref.get("verified") is True and str(cached_ref.get("ref_solution_visible") or "").strip()
            ):
                raise ValueError(f"REUSE_CACHE_MISSING_VERIFIED_REF:{sid}")
            if cached_ref and cached_ref.get("verified") is True and str(cached_ref.get("ref_solution_visible") or "").strip():
                ref_vis = str(cached_ref["ref_solution_visible"]).strip()
                ref_src = f"cache:{cached_ref.get('source', 'reused')}"
            elif row.get("ref_solution_verified") is True and str(row.get("ref_solution") or "").strip():
                v0, _, u0 = strip_thinking(str(row["ref_solution"]))
                if not u0 and v0.strip():
                    ref_vis = v0.strip(); ref_src = str(row.get("ref_solution_source") or "j001_attached_verified")
            if ref_vis is None:
                for att_i in range(REF_SOLVE_MAX_ATTEMPTS):
                    total_calls += 1
                    try:
                        ch = await teacher_backend.chat_n(
                            messages=[{"role": "system", "content": REF_SOLVE_SYSTEM_PROMPT}, {"role": "user", "content": ex_prob}],
                            n=1, temperature=REF_SOLVE_TEMPERATURE, top_p=REF_SOLVE_TOP_P,
                            max_tokens=REF_SOLVE_REQUESTED_MAX_TOKENS, enable_thinking=REF_SOLVE_ENABLE_THINKING, seed=seed + att_i,
                        )
                        raw_c = str(ch[0].get("content") or "") if ch else ""
                    except Exception:
                        total_failures += 1; continue
                    v1, _, u1 = strip_thinking(raw_c)
                    if u1 or not v1.strip(): continue
                    gr = await grader.grade(question=ex_prob, gold_answer=ex_ans, response_text=v1)
                    if gr["status"] == "ok" and gr["is_correct"] is True:
                        ref_vis = v1.strip(); ref_src = f"generated_attempt_{att_i+1}"; break
            if ref_vis is None:
                ref_failed_4x += 1; problem_status_by_sid[sid] = "ref_failed_4x"
                ref_disk.append({"source_id": sid, "example_problem": ex_prob, "verified": False, "source": "failed_4x", "ref_solution_visible": None}); return
            ref_tok = int(count_tokens_fn(ref_vis))
            ref_disk.append({"source_id": sid, "example_problem": ex_prob, "verified": True, "source": ref_src, "ref_solution_visible": ref_vis, "ref_visible_tokens": ref_tok})

            # 2) Student 16 example attempts + teacher 8 candidates (reuse strictly from same-split cache if present)
            cached_ex = cache["examples"].get(sid) if cache else None
            cached_ts = cache["teachers"].get(sid) if cache else None
            is_all16_exam = False
            cands: list[dict[str, Any]] = []

            if cached_ex:
                _sel_c = dict(cached_ex.get("selection") or {})
                _sel_c["selected_attempts"] = list(cached_ex.get("selected_attempts") or ())
                _att_c = list(cached_ex.get("attempts") or ())
                _ex_rec_c = {"source_id": sid, "selection": {k: v for k, v in _sel_c.items() if k != "selected_attempts"}, "selected_attempts": _sel_c["selected_attempts"], "attempts": _att_c, "reused_from_cache": True}
                if _sel_c.get("incomplete_or_failed") is True:
                    reused_problems += 1; ex_disk.append(_ex_rec_c)
                    example_incomplete += 1; problem_status_by_sid[sid] = "example_incomplete"; return
                if _sel_c.get("all_correct") is True:
                    reused_problems += 1; ex_disk.append(_ex_rec_c)
                    all_correct_16 += 1; is_all16_exam = True
                elif not _sel_c.get("has_usable_wrong", False):
                    reused_problems += 1; ex_disk.append(_ex_rec_c)
                    no_usable_wrong += 1; problem_status_by_sid[sid] = "no_usable_wrong"; return
                else:
                    if not cached_ts:
                        raise ValueError(f"REUSE_CACHE_MISSING_TEACHER_SLOTS:{sid}")
                    slot_idxs = [int(x.get("slot_idx", -1)) for x in cached_ts]
                    if sorted(slot_idxs) != list(range(int(teacher_slots))):
                        raise ValueError(f"REUSE_CACHE_INVALID_TEACHER_SLOTS:{sid}:{slot_idxs}")
                    reused_problems += 1; ex_disk.append(_ex_rec_c)
                    cands = sorted(list(cached_ts), key=lambda x: int(x["slot_idx"]))
                    t_disk.extend(cands)
            else:
                total_calls += int(example_attempts)
                try:
                    ex_ch = await student_backend.chat_n(
                        messages=build_student_example_messages(ex_prob), n=int(example_attempts),
                        temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P,
                        max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed,
                    )
                except Exception:
                    total_failures += int(example_attempts)
                    ex_ch = [{"content": "", "_gen_failed": True, "_gen_reason": "student_request_exception"} for _ in range(int(example_attempts))]
                _ex_aligned, _ex_idx_ok, _ex_idx_src = _align_choices_by_index(ex_ch, int(example_attempts))
                if not _ex_idx_ok or _ex_aligned is None:
                    total_failures += int(example_attempts)
                    _ex_aligned = [{"content": "", "_gen_failed": True, "_gen_reason": f"choice_align_failed:{_ex_idx_src}", "request_id": (ex_ch[0].get("request_id") if ex_ch else None)} for _ in range(int(example_attempts))]
                graded_ex = []
                for ai in range(int(example_attempts)):
                    c = _ex_aligned[ai]
                    gr = await grader.grade(question=ex_prob, gold_answer=ex_ans, response_text=str(c.get("content") or ""), finish_reason=c.get("finish_reason"), generation_failed=bool(c.get("_gen_failed", False)))
                    if c.get("_gen_failed") and c.get("_gen_reason"):
                        gr = {**gr, "reason": str(c["_gen_reason"])}
                    if gr["status"] == "technical_failure" and not c.get("_gen_failed"):
                        total_failures += 1
                    graded_ex.append({
                        "attempt_idx": ai,
                        "choice_index": c.get("choice_index"),
                        "request_id": c.get("request_id"),
                        "index_source": _ex_idx_src,
                        **gr,
                        "text": str(c.get("content") or ""),
                    })
                sel = select_wrong_attempts(graded_ex, expected_total=int(example_attempts))
                _sel_idx_set = set(sel.get("selected_indices") or ())
                _attempts_16_meta = [
                    {
                        "attempt_idx": int(ga["attempt_idx"]),
                        "choice_index": ga.get("choice_index"),
                        "request_id": ga.get("request_id"),
                        "index_source": ga.get("index_source"),
                        "status": ga.get("status"),
                        "is_correct": ga.get("is_correct"),
                        "reason": ga.get("reason"),
                        "method": ga.get("method"),
                        "truncated": bool(ga.get("truncated")),
                        "extracted_answer": ga.get("extracted_answer"),
                        "judge_calls": int(ga.get("judge_calls", 0) or 0),
                        "judge_parse_errors": int(ga.get("judge_parse_errors", 0) or 0),
                        "judge_retries": int(ga.get("judge_retries", 0) or 0),
                        "judge_attempt_reasons": list(ga.get("judge_attempt_reasons") or ()),
                        "response_text": str(ga.get("text") or ""),
                        "selected": int(ga["attempt_idx"]) in _sel_idx_set,
                    }
                    for ga in graded_ex
                ]
                ex_disk.append({"source_id": sid, "selection": {k: v for k, v in sel.items() if k != "selected_attempts"}, "selected_attempts": sel["selected_attempts"], "attempts": _attempts_16_meta})
                if sel.get("incomplete_or_failed") is True:
                    example_incomplete += 1; problem_status_by_sid[sid] = "example_incomplete"; return
                if sel["all_correct"]:
                    # Item 60: keep in exam! Do NOT skip, do NOT generate teacher explanations.
                    all_correct_16 += 1; is_all16_exam = True
                elif not sel["has_usable_wrong"]:
                    # Item 74: genuine wrong attempts with empty text MUST stay incomplete (rc=4), NEVER dropped!
                    if int(sel.get("wrong_count", 0)) > 0:
                        example_incomplete += 1; problem_status_by_sid[sid] = "example_incomplete"; return
                    no_usable_wrong += 1; problem_status_by_sid[sid] = "no_usable_wrong"; return
                else:
                    t_cap = explanation_token_cap_for_mode(ref_tok, cap_mode=cap_mode_norm)
                    t_hint_w = explanation_word_hint(t_cap) if enable_length_hint else None
                    t_msgs = build_teacher_messages(
                        example_problem=ex_prob, ref_solution_visible=ref_vis,
                        wrong_attempts=sel["selected_attempts"], length_hint_words=t_hint_w,
                    )
                    assert_teacher_isolation(
                        t_msgs, expected_example=ex_prob, expected_ref_solution=ref_vis,
                        expected_wrong_attempts=sel["selected_attempts"],
                        forbidden_homework_texts=[str(h.get("problem") or "") for h in hws_all] + [str(h.get("solution") or "") for h in hws_all],
                        forbidden_homework_answers=[str(h.get("answer") or "") for h in hws_all],
                        length_hint_words=t_hint_w,
                    )
                    total_calls += int(teacher_slots)
                    t_req_failed = False
                    try:
                        t_ch = await teacher_backend.chat_n(
                            messages=t_msgs, n=int(teacher_slots),
                            temperature=TEACHER_TEMPERATURE, top_p=TEACHER_TOP_P,
                            max_tokens=TEACHER_MAX_TOKENS, enable_thinking=TEACHER_ENABLE_THINKING, seed=seed,
                        )
                    except Exception:
                        t_req_failed = True
                        total_failures += int(teacher_slots); t_ch = []
                    _t_aligned, _t_idx_ok, _t_idx_src = _align_choices_by_index(t_ch, int(teacher_slots)) if (not t_req_failed and t_ch) else (None, False, "teacher_request_exception" if t_req_failed else "teacher_empty_choices")
                    if not _t_idx_ok or _t_aligned is None:
                        if not t_req_failed:
                            total_failures += int(teacher_slots)
                        _req_id_t = t_ch[0].get("request_id") if t_ch else None
                        for si in range(int(teacher_slots)):
                            rec = {"source_id": sid, "slot_idx": si, "choice_index": None, "request_id": _req_id_t, "index_source": _t_idx_src, "valid": False, "technical_failure": True, "reasons": [f"choice_align_failed:{_t_idx_src}"], "explanation": "", "diagnosis": "", "cap_mode": cap_mode_norm, "token_cap": t_cap, "word_hint": t_hint_w}
                            cands.append(rec); t_disk.append(rec)
                    else:
                        for si in range(int(teacher_slots)):
                            t_item = _t_aligned[si]
                            v = validate_teacher_candidate(
                                raw_content=str(t_item.get("content") or ""),
                                reasoning_content=str(t_item.get("reasoning_content") or ""),
                                ref_visible_tokens=ref_tok, count_tokens_fn=count_tokens_fn,
                                technical_failure=False, token_cap_override=t_cap,
                            )
                            rec = {"source_id": sid, "slot_idx": si, "choice_index": t_item.get("choice_index"), "request_id": t_item.get("request_id"), "index_source": _t_idx_src, "cap_mode": cap_mode_norm, "word_hint": t_hint_w, **v}
                            cands.append(rec); t_disk.append(rec)

            # 3) Homework evaluation (unpicked, all 8 slots; item 60 exam fallback rules)
            problem_status_by_sid[sid] = "evaluated_all_correct_16" if is_all16_exam else "evaluated"
            for hw in hws_all:
                grp, cell = classify_old_hw_cell(hw)
                hid = str(hw.get("homework_id") or "")
                if grp in ("irrelevant", "unjudged"):
                    hw_summary_recs.append({"source_id": sid, "homework_id": hid, "transfer_group": grp, "cell_key": cell, "complete": False})
                    continue
                hp, ha, hsol = str(hw["problem"]), str(hw["answer"]), str(hw.get("solution") or "")

                async def _eval_arm(arm_name: str, expl_text: Optional[str], diag_txt: str = "", raw_think: str = "") -> dict[str, Any]:
                    nonlocal total_calls, total_failures
                    msgs = build_student_homework_messages(example_problem=ex_prob, ref_solution_visible=ref_vis, homework_problem=hp, explanation=expl_text)
                    assert_student_isolation(msgs, arm=arm_name, example_problem=ex_prob, ref_solution_visible=ref_vis, homework_problem=hp, explanation=expl_text, forbidden_diagnosis=diag_txt, forbidden_thinking=raw_think, forbidden_homework_solution=hsol, forbidden_homework_answer=ha)
                    m_att = int(hw_attempts)
                    total_calls += m_att
                    fail_res = {"acc": None, "low": None, "high": None, "null_n": 0, "actual_n": 0, "ok_n": 0, "tr_n": 0, "planned_n": m_att, "ok": False}
                    try:
                        ch = await student_backend.chat_n(messages=msgs, n=m_att, temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P, max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed)
                    except Exception:
                        total_failures += m_att
                        for ai_hw in range(m_att):
                            hw_att_disk.append({"source_id": sid, "homework_id": hid, "arm": arm_name, "attempt_idx": ai_hw, "choice_index": None, "request_id": None, "index_source": "student_request_exception", "status": "technical_failure", "is_correct": None, "reason": "student_request_exception", "truncated": False, "grade_method": "none", "extracted_answer": "", "judge_calls": 0, "judge_parse_errors": 0, "judge_retries": 0, "judge_attempt_reasons": [], "response_text": ""})
                        return fail_res
                    _hw_aligned, _hw_idx_ok, _hw_idx_src = _align_choices_by_index(ch, m_att)
                    if not _hw_idx_ok or _hw_aligned is None:
                        total_failures += m_att
                        _req_id_h = ch[0].get("request_id") if ch else None
                        for ai_hw in range(m_att):
                            hw_att_disk.append({"source_id": sid, "homework_id": hid, "arm": arm_name, "attempt_idx": ai_hw, "choice_index": None, "request_id": _req_id_h, "index_source": _hw_idx_src, "status": "technical_failure", "is_correct": None, "reason": f"choice_align_failed:{_hw_idx_src}", "truncated": False, "grade_method": "none", "extracted_answer": "", "judge_calls": 0, "judge_parse_errors": 0, "judge_retries": 0, "judge_attempt_reasons": [], "response_text": ""})
                        return fail_res
                    corr = ok_n = null_n = bad_n = tr_n = 0
                    for ai_hw, ci in enumerate(_hw_aligned):
                        gr = await grader.grade(question=hp, gold_answer=ha, response_text=str(ci.get("content") or ""), finish_reason=ci.get("finish_reason"))
                        hw_att_disk.append({"source_id": sid, "homework_id": hid, "arm": arm_name, "attempt_idx": ai_hw, "choice_index": ci.get("choice_index"), "request_id": ci.get("request_id"), "index_source": _hw_idx_src, "status": gr["status"], "is_correct": gr["is_correct"], "reason": gr.get("reason"), "truncated": gr["truncated"], "grade_method": gr.get("method"), "extracted_answer": gr.get("extracted_answer"), "judge_calls": int(gr.get("judge_calls", 0) or 0), "judge_parse_errors": int(gr.get("judge_parse_errors", 0) or 0), "judge_retries": int(gr.get("judge_retries", 0) or 0), "judge_attempt_reasons": list(gr.get("judge_attempt_reasons") or ()), "response_text": str(ci.get("content") or "")})
                        if gr["truncated"]: tr_n += 1
                        if gr["status"] == "ok" and isinstance(gr.get("is_correct"), bool):
                            ok_n += 1
                            if gr["is_correct"]: corr += 1
                        elif gr["status"] == "unknown" and gr.get("is_correct") is None and gr.get("reason") == "judge_returned_null":
                            # Item 77: ONLY legitimate judge_returned_null may be excluded from cell denominator.
                            null_n += 1
                        else:
                            bad_n += 1
                            if gr["status"] == "technical_failure":
                                total_failures += 1
                    # Require zero bad/fault attempts, exact ok_n+null_n == m_att, and at least 1 decided (8/8 null = incomplete!)
                    if bad_n > 0 or (ok_n + null_n) != m_att or ok_n == 0:
                        return {"acc": None, "low": None, "high": None, "null_n": null_n, "actual_n": m_att, "ok_n": ok_n, "tr_n": tr_n, "planned_n": m_att, "ok": False}
                    return {
                        "acc": corr / float(ok_n),
                        "low": corr / float(m_att),
                        "high": (corr + null_n) / float(m_att),
                        "null_n": null_n, "actual_n": m_att, "ok_n": ok_n,
                        "tr_n": tr_n, "planned_n": m_att, "ok": True,
                    }

                b_res = await _eval_arm(BASELINE_ARM, None)
                base_acc, b_lo, b_hi, b_tr, b_pl, b_ok = b_res["acc"], b_res["low"], b_res["high"], b_res["tr_n"], b_res["planned_n"], b_res["ok"]
                if is_all16_exam:
                    # Item 60 + 77: 16/16 all-correct reuses baseline -> delta & bounds are identically 0.0; do NOT inflate expl attempts!
                    complete_hw = bool(b_ok and base_acc is not None)
                    rec_out = {
                        "source_id": sid, "homework_id": hid, "homework_problem": hp, "homework_answer": ha, "transfer_group": grp, "cell_key": cell,
                        "all_correct_16_fallback": True,
                        "complete": complete_hw, "base_acc": base_acc if complete_hw else None,
                        "mean8_acc": base_acc if complete_hw else None,
                        "delta_low_pp": 0.0 if complete_hw else None,
                        "delta_high_pp": 0.0 if complete_hw else None,
                        "base_null_count": b_res["null_n"], "base_actual_attempts": b_res["actual_n"],
                        "expl_null_count": 0, "expl_actual_attempts": 0,
                        "slot_scores": [base_acc] * int(teacher_slots) if complete_hw else [],
                        "slot_modes": ["all16_baseline_fallback"] * int(teacher_slots),
                        "invalid_fallback_slots": 0, "total_teacher_slots": 0, **({"judge_votes": hw["judge_votes"]} if "judge_votes" in hw else {}),
                        "truncated_attempts": b_tr, "planned_attempts": b_pl,
                    }
                    hw_summary_recs.append(rec_out); hw_eval_disk.append(rec_out)
                    continue

                slot_scores: list[Optional[float]] = []
                slot_modes: list[str] = []
                slot_d_lows: list[float] = []
                slot_d_highs: list[float] = []
                inv_fb_cnt = over_len_cnt = judgeable_cnt = e_null_sum = e_att_sum = 0
                fb_reason_cnt: dict[str, int] = defaultdict(int)
                tr_sum, pl_sum, slots_ok = b_tr, b_pl, b_ok
                for c in cands:
                    if c.get("technical_failure") is True:
                        slot_scores.append(None); slot_modes.append("technical_failure"); slots_ok = False; continue
                    judgeable_cnt += 1
                    c_reasons = list(c.get("reasons") or ())
                    if "explanation_too_long" in c_reasons:
                        over_len_cnt += 1
                    if c.get("valid") is not True:
                        # Item 60 + 77: fallback reuses same-batch fixed baseline -> delta contribution IDENTICALLY 0.0; zero expl attempts added!
                        inv_fb_cnt += 1
                        primary_r = str(c_reasons[0]) if c_reasons else "unknown_invalid"
                        fb_reason_cnt[primary_r] += 1
                        slot_modes.append("invalid_baseline_fallback")
                        if not b_ok or base_acc is None:
                            slot_scores.append(None); slots_ok = False
                        else:
                            slot_scores.append(base_acc)
                            slot_d_lows.append(0.0); slot_d_highs.append(0.0)
                        continue
                    s_res = await _eval_arm(f"slot_{c['slot_idx']}", str(c["explanation"]), str(c.get("diagnosis") or ""), str(c.get("raw_reasoning_content") or ""))
                    tr_sum += s_res["tr_n"]; pl_sum += s_res["planned_n"]
                    e_null_sum += s_res["null_n"]; e_att_sum += s_res["actual_n"]
                    sc, st_ok = s_res["acc"], s_res["ok"]
                    slot_modes.append("valid_evaluated" if (st_ok and sc is not None) else "student_or_grade_incomplete")
                    if not st_ok or sc is None or not b_ok or b_lo is None or b_hi is None:
                        slots_ok = False
                    else:
                        # Item 77 correlated worst/best bounds: expl null wrong & base null right = lower; opposite = upper.
                        slot_d_lows.append(float(s_res["low"]) - float(b_hi))
                        slot_d_highs.append(float(s_res["high"]) - float(b_lo))
                    slot_scores.append(sc)
                mean8 = (sum(float(x) for x in slot_scores) / len(slot_scores)) if (slots_ok and len(slot_scores) == int(teacher_slots)) else None
                d_lo_hw = (sum(slot_d_lows) / len(slot_d_lows) * 100.0) if (slots_ok and len(slot_d_lows) == int(teacher_slots)) else None
                d_hi_hw = (sum(slot_d_highs) / len(slot_d_highs) * 100.0) if (slots_ok and len(slot_d_highs) == int(teacher_slots)) else None
                rec_out = {
                    "source_id": sid, "homework_id": hid, "homework_problem": hp, "homework_answer": ha, "transfer_group": grp, "cell_key": cell,
                    "all_correct_16_fallback": False,
                    "complete": bool(slots_ok and base_acc is not None and mean8 is not None),
                    "base_acc": base_acc, "mean8_acc": mean8,
                    "delta_low_pp": d_lo_hw, "delta_high_pp": d_hi_hw,
                    "base_null_count": b_res["null_n"], "base_actual_attempts": b_res["actual_n"],
                    "expl_null_count": e_null_sum, "expl_actual_attempts": e_att_sum,
                    "slot_scores": slot_scores, "slot_modes": slot_modes,
                    "invalid_fallback_slots": inv_fb_cnt, "total_teacher_slots": int(teacher_slots), **({"judge_votes": hw["judge_votes"]} if "judge_votes" in hw else {}), "over_length_slots": over_len_cnt, "returned_judgeable_slots": judgeable_cnt, "invalid_fallback_reason_counts": dict(fb_reason_cnt),
                    "truncated_attempts": tr_sum, "planned_attempts": pl_sum,
                }
                hw_summary_recs.append(rec_out); hw_eval_disk.append(rec_out)

    await asyncio.gather(*(_process_one(r) for r in problem_rows))

    agg = aggregate_old_hw_cells(
        hw_records=hw_summary_recs, split_name=sp,
        expected_by_cell=expected_by_cell, problem_status_by_sid=problem_status_by_sid,
        bootstrap_samples=bootstrap_samples, seed=seed,
    )
    agg["excluded_homeworks"] = expected_excluded
    # Compute teacher-slot-level length stats strictly over t_disk (never double-counted across homeworks)
    _t_judgeable = [r for r in t_disk if r.get("technical_failure") is not True]
    _t_tech_fail = sum(1 for r in t_disk if r.get("technical_failure") is True)
    _t_over_len = sum(1 for r in _t_judgeable if "explanation_too_long" in (r.get("reasons") or ()))
    _t_toks = [int(r["explanation_tokens"]) for r in _t_judgeable if r.get("explanation_tokens") is not None]
    _t_reasons: dict[str, int] = defaultdict(int)
    for r in _t_judgeable:
        if r.get("valid") is not True:
            rs_list = list(r.get("reasons") or ())
            _t_reasons[str(rs_list[0]) if rs_list else "unknown_invalid"] += 1
    _t_median = float(statistics.median(_t_toks)) if _t_toks else None
    _t_over_rate = (_t_over_len / len(_t_judgeable)) if _t_judgeable else None
    _trigger_fb = bool(_t_judgeable and (_t_over_len * 4 > len(_t_judgeable)))
    _n_formula = "max(250, floor(ref_visible_tokens/2))" if cap_mode_norm == "default" else "max(400, ref_visible_tokens)"

    is_complete = (not deadline_hit and ref_failed_4x == 0 and example_incomplete == 0 and not agg["any_cell_incomplete"])
    summary = {
        "status": "OLD_HW_UNPICKED_DONE" if is_complete else "OLD_HW_UNPICKED_INCOMPLETE",
        "rc": 0 if is_complete else 4,
        "split": sp, "elapsed_s": round(time.monotonic() - t0, 3),
        "total_calls": total_calls, "total_failures": total_failures,
        "problems_total": len(problem_rows), "problems_reused_from_cache": reused_problems,
        "problems_ref_failed_4x": ref_failed_4x, "problems_example_incomplete": example_incomplete,
        "problems_all_correct_16": all_correct_16, "problems_no_usable_wrong": no_usable_wrong,
        "deadline_hit": deadline_hit,
        "cap_mode": cap_mode_norm,
        "length_hint_enabled": bool(enable_length_hint),
        "hint_sentence_location": "before_explanation_close" if enable_length_hint else "none",
        "n_formula": _n_formula,
        "w_formula": "floor(0.6*N)=3*N//5" if enable_length_hint else "none",
        "teacher_slots_returned_judgeable": len(_t_judgeable),
        "teacher_slots_tech_fail": _t_tech_fail,
        "teacher_slots_over_length": _t_over_len,
        "teacher_over_length_rate": _t_over_rate,
        "trigger_fallback_1x": _trigger_fb,
        "explanation_token_median": _t_median,
        "countable_explanation_slots": len(_t_toks),
        "teacher_invalid_reason_counts": dict(sorted(_t_reasons.items())),
        **agg,
    }
    _write_jsonl_excl_0600(run_dir / "ref_solutions.jsonl", ref_disk)
    _write_jsonl_excl_0600(run_dir / "example_attempts.jsonl", ex_disk)
    _write_jsonl_excl_0600(run_dir / "teacher_candidates.jsonl", t_disk)
    _write_jsonl_excl_0600(run_dir / "old_hw_eval.jsonl", hw_eval_disk)
    _write_jsonl_excl_0600(run_dir / "old_hw_attempts.jsonl", hw_att_disk)
    _write_json_excl_0600(run_dir / "summary.json", summary)
    return summary
