"""Item 42/51: Old-homework Near/Far unpicked evaluation (all 8 explanations, NO picking).

Enforces:
  - Train & dev strictly separated; zero test-set paths.
  - Cell grouping:
      * author_paper (forced dev 89 export) -> near_author_paper (never truncated to 86)
      * prefilter_hit / rule prefilter (train 10, dev 3) -> near_self_prefilter (separate from judged A/B!)
      * judge A / B -> near_self_built / near_author_paper
      * judge C / D -> far (primary result)
      * judge E / unjudged -> excluded from both groups, counted separately
  - Strict denominator reconciliation BEFORE Phase A/B skip; per-cell truncation, missing, all16.
  - Any missing/failed expected problem or homework marks the cell incomplete (metrics None)
    and returns rc=4 (status=OLD_HW_UNPICKED_INCOMPLETE), NEVER DONE / rc=0.
  - Optional `reuse_example_teacher_dir`: reuses exact locked ref_solutions, example_attempts,
    and teacher_candidates for the same split (never regenerates across old-hw files).
  - Problem-level equal weighting + 95% paired bootstrap CI strictly by source_id.
  - Far group < 30 problems -> note "题数少，只看方向". `proceed_to_step4` is ALWAYS False.
"""
from __future__ import annotations

import json
import os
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
    build_teacher_messages, strip_thinking, validate_teacher_candidate,
)
from .selection import paired_bootstrap_ci_pp, select_wrong_attempts

LOW_FAR_N_NOTE = "题数少，只看方向"
NEAR_LABELS = frozenset({"A", "B"})
FAR_LABELS = frozenset({"C", "D"})
PREFILTER_LABELS = frozenset({"PREFILTER_AB", "PREFILTER", "RULE_AB"})
CELL_SPECS: tuple[tuple[str, str], ...] = (
    ("far", "远组（C/D，主看）"),
    ("near_self_built", "近组-自建-裁判实判（A/B，对照）"),
    ("near_self_prefilter", "近组-自建-规则预筛（单列，不算实判A/B）"),
    ("near_author_paper", "近组-原论文（对照）"),
)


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


def _load_reuse_cache(cache_dir: Path, expected_split: str) -> dict[str, Any]:
    assert_not_test_set_path(cache_dir)
    sum_p = cache_dir / "summary.json"
    if not sum_p.is_file():
        raise FileNotFoundError(f"REUSE_CACHE_MISSING_SUMMARY: {sum_p}")
    c_sp = str(json.loads(sum_p.read_text(encoding="utf-8")).get("split") or "").strip().lower()
    if c_sp != expected_split:
        raise ValueError(f"REUSE_CACHE_SPLIT_MISMATCH: cache={c_sp!r} != expected={expected_split!r}")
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
        if not rec.get("complete", False) or rec.get("base_acc") is None or rec.get("mean8_acc") is None:
            cell_inc_hw[cell] += 1
            continue
        cell_probs[cell][str(rec["source_id"])].append((float(rec["base_acc"]), float(rec["mean8_acc"])))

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
                if pst == "all_correct_16": n_all16 += 1
                elif pst == "no_usable_wrong": n_nowrong += 1
                elif pst == "ref_failed_4x": n_reffail += 1
                elif pst == "example_incomplete": n_exinc += 1
        n_inc = int(cell_inc_hw.get(cell_key, 0))
        gap = max(0, n_exp_p - (len(by_sid) + n_all16 + n_nowrong + n_reffail + n_exinc)) if expected_by_cell is not None else 0
        hw_gap = max(0, n_exp_h - (int(cell_hw_eval_cnt.get(cell_key, 0)))) if (expected_by_cell is not None and n_all16 == 0 and n_nowrong == 0 and n_reffail == 0 and n_exinc == 0) else 0
        cell_ok = (n_inc == 0 and n_reffail == 0 and n_exinc == 0 and gap == 0 and hw_gap == 0)
        if not cell_ok and n_exp_p > 0:
            any_cell_incomplete = True
        c_trunc = (cell_tn[cell_key] / cell_td[cell_key]) if cell_td[cell_key] > 0 else None
        base_fields = {
            "split": split_name, "cell": cell_key, "label": label_zh,
            "expected_problems": n_exp_p, "expected_homeworks": n_exp_h,
            "n_problems": len(by_sid), "n_homeworks": int(cell_hw_eval_cnt.get(cell_key, 0)),
            "all_correct_16_problems": n_all16, "no_usable_wrong_problems": n_nowrong,
            "ref_failed_4x_problems": n_reffail, "example_incomplete_problems": n_exinc,
            "incomplete_homeworks": n_inc, "missing_problem_gap": gap, "truncation_rate": c_trunc,
        }
        if not by_sid or not cell_ok:
            rows.append({
                **base_fields, "complete": bool(cell_ok and n_exp_p > 0),
                "base_acc": None, "expl_mean8_acc": None, "delta_pp": None,
                "ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None},
                "note": "存在缺测/失败，不出全体差" if (n_exp_p > 0 and not cell_ok) else ("全对或无可用错" if n_exp_p > 0 else "无样本"),
            })
            continue
        pb = [sum(x[0] for x in vs) / len(vs) for vs in by_sid.values()]
        pe = [sum(x[1] for x in vs) / len(vs) for vs in by_sid.values()]
        pd = [(e - b) * 100.0 for b, e in zip(pb, pe)]
        ci = paired_bootstrap_ci_pp(pd, n_resamples=int(bootstrap_samples), seed=int(seed))
        note = LOW_FAR_N_NOTE if (cell_key == "far" and len(by_sid) < 30) else ("题数少，只看方向" if len(by_sid) < 20 else "")
        rows.append({
            **base_fields, "complete": True,
            "base_acc": sum(pb) / len(pb), "expl_mean8_acc": sum(pe) / len(pe),
            "delta_pp": sum(pd) / len(pd), "ci95_pp": ci, "note": note,
        })
    return {
        "split": split_name, "rows": rows, "excluded_homeworks": excluded,
        "any_cell_incomplete": any_cell_incomplete,
        "truncation_rate": (trunc_num / trunc_den) if trunc_den > 0 else None,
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

    cache = _load_reuse_cache(reuse_example_teacher_dir, sp) if reuse_example_teacher_dir is not None else None
    t0 = time.monotonic()
    total_calls = total_failures = 0
    all_correct_16 = no_usable_wrong = example_incomplete = ref_failed_4x = reused_problems = 0
    ref_disk: list[dict[str, Any]] = []
    ex_disk: list[dict[str, Any]] = []
    t_disk: list[dict[str, Any]] = []
    hw_eval_disk: list[dict[str, Any]] = []
    hw_summary_recs: list[dict[str, Any]] = []
    problem_status_by_sid: dict[str, str] = {}

    expected_by_cell: dict[str, dict[str, set[Any]]] = defaultdict(lambda: {"sids": set(), "hws": set()})
    expected_excluded = {"irrelevant_E": 0, "unjudged": 0}
    seen_sids: set[str] = set()
    for row in problem_rows:
        sid = str(row["source_id"]).strip()
        assert_not_test_set_path(sid)
        if sid in seen_sids:
            raise ValueError(f"duplicate source_id {sid!r}")
        seen_sids.add(sid)
        if str(row.get("split") or "").strip().lower() != sp:
            raise ValueError(f"{sid}: row split != expected {sp!r}")
        for hw in (row.get("homeworks") or ()):
            grp, cell = classify_old_hw_cell(hw)
            hid = str(hw.get("homework_id") or "").strip()
            if grp in ("irrelevant", "unjudged"):
                expected_excluded[cell] = expected_excluded.get(cell, 0) + 1
            else:
                expected_by_cell[cell]["sids"].add(sid)
                expected_by_cell[cell]["hws"].add((sid, hid))

    for row in problem_rows:
        sid = str(row["source_id"]).strip()
        ex_prob, ex_ans = str(row["source_problem"]), str(row["source_answer"])
        hws_all = list(row.get("homeworks") or ())

        ref_vis = None; ref_src = "missing"
        cached_ref = cache["refs"].get(sid) if cache else None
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
            ref_disk.append({"source_id": sid, "verified": False, "source": "failed_4x", "ref_solution_visible": None}); continue
        ref_tok = int(count_tokens_fn(ref_vis))
        ref_disk.append({"source_id": sid, "verified": True, "source": ref_src, "ref_solution_visible": ref_vis, "ref_visible_tokens": ref_tok})

        cached_ex = cache["examples"].get(sid) if cache else None
        cached_ts = cache["teachers"].get(sid) if cache else None
        _used_cached_skip = False
        if cached_ex:
            _sel_c = dict(cached_ex.get("selection") or {})
            _sel_c["selected_attempts"] = list(cached_ex.get("selected_attempts") or ())
            if _sel_c.get("incomplete_or_failed") is True:
                reused_problems += 1; ex_disk.append({"source_id": sid, "selection": {k: v for k, v in _sel_c.items() if k != "selected_attempts"}, "selected_attempts": _sel_c["selected_attempts"], "reused_from_cache": True})
                example_incomplete += 1; problem_status_by_sid[sid] = "example_incomplete"; continue
            if _sel_c.get("all_correct") is True:
                reused_problems += 1; ex_disk.append({"source_id": sid, "selection": {k: v for k, v in _sel_c.items() if k != "selected_attempts"}, "selected_attempts": _sel_c["selected_attempts"], "reused_from_cache": True})
                all_correct_16 += 1; problem_status_by_sid[sid] = "all_correct_16"; continue
            if not _sel_c.get("has_usable_wrong", False):
                reused_problems += 1; ex_disk.append({"source_id": sid, "selection": {k: v for k, v in _sel_c.items() if k != "selected_attempts"}, "selected_attempts": _sel_c["selected_attempts"], "reused_from_cache": True})
                no_usable_wrong += 1; problem_status_by_sid[sid] = "no_usable_wrong"; continue
        if cached_ex and cached_ts and len(cached_ts) == int(teacher_slots):
            reused_problems += 1
            sel = dict(cached_ex.get("selection") or {})
            sel["selected_attempts"] = list(cached_ex.get("selected_attempts") or ())
            ex_disk.append({"source_id": sid, "selection": {k: v for k, v in sel.items() if k != "selected_attempts"}, "selected_attempts": sel["selected_attempts"], "reused_from_cache": True})
            cands = list(cached_ts); t_disk.extend(cands)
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
                ex_ch = [{"content": "", "_gen_failed": True} for _ in range(int(example_attempts))]
            graded_ex = []
            for ai in range(int(example_attempts)):
                c = ex_ch[ai] if ai < len(ex_ch) else {"content": "", "_gen_failed": True}
                gr = await grader.grade(question=ex_prob, gold_answer=ex_ans, response_text=str(c.get("content") or ""), finish_reason=c.get("finish_reason"), generation_failed=bool(c.get("_gen_failed", False)))
                if gr["status"] == "technical_failure" and not c.get("_gen_failed"): total_failures += 1
                graded_ex.append({"attempt_idx": ai, **gr, "text": str(c.get("content") or "")})
            sel = select_wrong_attempts(graded_ex, expected_total=int(example_attempts))
            ex_disk.append({"source_id": sid, "selection": {k: v for k, v in sel.items() if k != "selected_attempts"}, "selected_attempts": sel["selected_attempts"]})
            if sel.get("incomplete_or_failed") is True:
                example_incomplete += 1; problem_status_by_sid[sid] = "example_incomplete"; continue
            if sel["all_correct"]:
                all_correct_16 += 1; problem_status_by_sid[sid] = "all_correct_16"; continue
            if not sel["has_usable_wrong"]:
                no_usable_wrong += 1; problem_status_by_sid[sid] = "no_usable_wrong"; continue

            t_msgs = build_teacher_messages(example_problem=ex_prob, ref_solution_visible=ref_vis, wrong_attempts=sel["selected_attempts"])
            assert_teacher_isolation(
                t_msgs, expected_example=ex_prob, expected_ref_solution=ref_vis,
                expected_wrong_attempts=sel["selected_attempts"],
                forbidden_homework_texts=[str(h.get("problem") or "") for h in hws_all] + [str(h.get("solution") or "") for h in hws_all],
                forbidden_homework_answers=[str(h.get("answer") or "") for h in hws_all],
            )
            total_calls += int(teacher_slots)
            try:
                t_ch = await teacher_backend.chat_n(
                    messages=t_msgs, n=int(teacher_slots),
                    temperature=TEACHER_TEMPERATURE, top_p=TEACHER_TOP_P,
                    max_tokens=TEACHER_MAX_TOKENS, enable_thinking=TEACHER_ENABLE_THINKING, seed=seed,
                )
            except Exception:
                total_failures += int(teacher_slots); t_ch = []
            cands = []
            for si in range(int(teacher_slots)):
                if si >= len(t_ch):
                    rec = {"source_id": sid, "slot_idx": si, "valid": False, "technical_failure": True, "explanation": "", "diagnosis": ""}
                else:
                    v = validate_teacher_candidate(raw_content=str(t_ch[si].get("content") or ""), reasoning_content=str(t_ch[si].get("reasoning_content") or ""), ref_visible_tokens=ref_tok, count_tokens_fn=count_tokens_fn, technical_failure=False)
                    rec = {"source_id": sid, "slot_idx": si, "technical_failure": False, **v}
                cands.append(rec); t_disk.append(rec)

        problem_status_by_sid[sid] = "evaluated"
        for hw in hws_all:
            grp, cell = classify_old_hw_cell(hw)
            hid = str(hw.get("homework_id") or "")
            if grp in ("irrelevant", "unjudged"):
                hw_summary_recs.append({"source_id": sid, "homework_id": hid, "transfer_group": grp, "cell_key": cell, "complete": False})
                continue
            hp, ha, hsol = str(hw["problem"]), str(hw["answer"]), str(hw.get("solution") or "")

            async def _eval_arm(arm_name: str, expl_text: Optional[str], diag_txt: str = "", raw_think: str = "") -> tuple[Optional[float], int, int, bool]:
                nonlocal total_calls, total_failures
                msgs = build_student_homework_messages(example_problem=ex_prob, ref_solution_visible=ref_vis, homework_problem=hp, explanation=expl_text)
                assert_student_isolation(msgs, arm=arm_name, example_problem=ex_prob, ref_solution_visible=ref_vis, homework_problem=hp, explanation=expl_text, forbidden_diagnosis=diag_txt, forbidden_thinking=raw_think, forbidden_homework_solution=hsol, forbidden_homework_answer=ha)
                total_calls += int(hw_attempts)
                try:
                    ch = await student_backend.chat_n(messages=msgs, n=int(hw_attempts), temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P, max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed)
                except Exception:
                    total_failures += int(hw_attempts); return None, 0, int(hw_attempts), False
                if len(ch) != int(hw_attempts):
                    total_failures += max(0, int(hw_attempts) - len(ch)); return None, 0, int(hw_attempts), False
                corr = ok_n = tr_n = 0
                for ci in ch:
                    gr = await grader.grade(question=hp, gold_answer=ha, response_text=str(ci.get("content") or ""), finish_reason=ci.get("finish_reason"))
                    if gr["truncated"]: tr_n += 1
                    if gr["status"] == "ok":
                        ok_n += 1
                        if gr["is_correct"]: corr += 1
                    elif gr["status"] == "technical_failure": total_failures += 1
                if ok_n != int(hw_attempts): return None, tr_n, int(hw_attempts), False
                return corr / float(hw_attempts), tr_n, int(hw_attempts), True

            base_acc, b_tr, b_pl, b_ok = await _eval_arm(BASELINE_ARM, None)
            slot_scores: list[Optional[float]] = []
            tr_sum, pl_sum, slots_ok = b_tr, b_pl, b_ok
            for c in cands:
                if c.get("technical_failure") is True: slot_scores.append(None); slots_ok = False; continue
                if c.get("valid") is not True: slot_scores.append(0.0); continue
                sc, st_tr, st_pl, st_ok = await _eval_arm(f"slot_{c['slot_idx']}", str(c["explanation"]), str(c.get("diagnosis") or ""), str(c.get("raw_reasoning_content") or ""))
                tr_sum += st_tr; pl_sum += st_pl
                if not st_ok or sc is None: slots_ok = False
                slot_scores.append(sc)
            mean8 = (sum(float(x) for x in slot_scores) / len(slot_scores)) if (slots_ok and len(slot_scores) == int(teacher_slots)) else None
            rec_out = {"source_id": sid, "homework_id": hid, "transfer_group": grp, "cell_key": cell, "complete": bool(slots_ok and base_acc is not None and mean8 is not None), "base_acc": base_acc, "mean8_acc": mean8, "slot_scores": slot_scores, "truncated_attempts": tr_sum, "planned_attempts": pl_sum}
            hw_summary_recs.append(rec_out); hw_eval_disk.append(rec_out)

    agg = aggregate_old_hw_cells(hw_records=hw_summary_recs, split_name=sp, expected_by_cell=expected_by_cell, problem_status_by_sid=problem_status_by_sid, bootstrap_samples=bootstrap_samples, seed=seed)
    agg["excluded_homeworks"] = expected_excluded
    is_complete = (ref_failed_4x == 0 and example_incomplete == 0 and not agg["any_cell_incomplete"])
    summary = {
        "status": "OLD_HW_UNPICKED_DONE" if is_complete else "OLD_HW_UNPICKED_INCOMPLETE",
        "rc": 0 if is_complete else 4,
        "split": sp, "elapsed_s": round(time.monotonic() - t0, 3),
        "total_calls": total_calls, "total_failures": total_failures,
        "problems_total": len(problem_rows), "problems_reused_from_cache": reused_problems,
        "problems_ref_failed_4x": ref_failed_4x, "problems_example_incomplete": example_incomplete,
        "problems_all_correct_16": all_correct_16, "problems_no_usable_wrong": no_usable_wrong,
        **agg,
    }
    _write_jsonl_excl_0600(run_dir / "ref_solutions.jsonl", ref_disk)
    _write_jsonl_excl_0600(run_dir / "example_attempts.jsonl", ex_disk)
    _write_jsonl_excl_0600(run_dir / "teacher_candidates.jsonl", t_disk)
    _write_jsonl_excl_0600(run_dir / "old_hw_eval.jsonl", hw_eval_disk)
    _write_json_excl_0600(run_dir / "summary.json", summary)
    return summary
