"""J-002 Step 5 decoupled 3-round tier-measurement & scheduler bridging J-001 `t092_skill_v2`.

Items 35–36 contract (supersedes items 29/34 wait-for-positive, 6-attempt cap, 50-problem floor):
  - Reuses J-001's frozen pure-code module `t092_homework_screen.t092_skill_v2` read-only
    (never edits upstream; never duplicates upstream drafting/validation/Table-1 logic).
  - Step 3 first score NEVER waits for 3-tier completion; hw1/hw2 remain locked.
  - Runs whenever idle GPUs exist (never squeezes Step 2-3 or Step 4 SFT).
  - Priority: primary training problems (100-150) first, then remainder of 288.
  - Exact `standard_solution` 8-attempt baseline: 6-8 easy, 3-5 medium, 0-2 hard.
    Measured tier wins over target difficulty. Each homework_id is measured AT MOST ONCE.
  - 2 candidates per missing tier per round, max 3 rounds. Note: J-001's planner checks
    `tier < 1`, while J-002's GRPO mixed branch requires >=2 DISTINCT medium homeworks;
    `missing_step5_tiers()` explicitly covers that 2nd medium requirement on J-002's side.
  - NO 50-problem floor: after tiering (or max 3 rounds), GRPO launches on all executable
    problems (>=1 easy, >=2 DISTINCT medium, >=1 hard) once Step 3 > 0 and Step 4 done.
"""
from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from .constants import (
    BASELINE_ARM,
    STUDENT_MAX_TOKENS,
    STUDENT_TEMPERATURE,
    STUDENT_TOP_P,
    parse_allowed_grade_labels,
)
from .isolation import (
    assert_not_test_set_path,
    assert_student_isolation,
    build_student_homework_messages,
)

SKILL_NAME_KEY_STEP_V1 = "math-transfer-key-step-v1"
MAX_SUPPLEMENT_ROUNDS = 3
CANDIDATES_PER_MISSING_TIER = 2
_WS_RE = re.compile(r"\s+")


def _norm_text(s: str) -> str:
    return _WS_RE.sub(" ", str(s or "").strip()).lower()


def load_j001_skill_v2(t092_repo_root: Optional[Path] = None) -> Any:
    """Import J-001's read-only `t092_homework_screen.t092_skill_v2` without copying it."""
    if t092_repo_root is not None:
        rp = str(Path(t092_repo_root).resolve())
        if rp not in sys.path:
            sys.path.insert(0, rp)
    else:
        sib = Path(__file__).resolve().parents[2] / "t092_homework_screen"
        if sib.is_dir() and str(sib) not in sys.path:
            sys.path.insert(0, str(sib))
    return importlib.import_module("t092_homework_screen.t092_skill_v2")


def missing_step5_tiers(tier_counts: Mapping[str, int]) -> list[str]:
    """Missing tier names for J-002 Step 5 (requires >=1 easy, >=2 DISTINCT medium, >=1 hard)."""
    miss: list[str] = []
    if int(tier_counts.get("easy", 0)) < 1:
        miss.append("easy")
    if int(tier_counts.get("medium", 0)) < 2:
        miss.append("medium")
    if int(tier_counts.get("hard", 0)) < 1:
        miss.append("hard")
    return miss


def plan_j002_missing_tier_jobs(
    *,
    skill_v2: Any,
    problem_tier_counts: Mapping[str, Mapping[str, int]],
    round_idx: int,
    priority_sids: Sequence[str],
    candidates_per_missing_tier: int = CANDIDATES_PER_MISSING_TIER,
) -> list[dict[str, Any]]:
    """Combine J-001 planner (`<1`) with J-002's 2nd-distinct-medium requirement."""
    # J-001 validates round_idx in [1, 3] and emits `<1` jobs in priority order
    base_jobs = list(
        skill_v2.plan_next_missing_tier_jobs(
            problem_tier_counts=problem_tier_counts,
            round_idx=round_idx,
            priority_sids=priority_sids,
            candidates_per_missing_tier=candidates_per_missing_tier,
        )
    )
    covered = {(str(j["source_id"]), str(j["target_difficulty"])) for j in base_jobs}
    extra: list[dict[str, Any]] = []
    for sid in priority_sids:
        cnt = problem_tier_counts.get(sid) or {}
        if int(cnt.get("medium", 0)) == 1 and (str(sid), "medium") not in covered:
            for c_idx in range(max(1, int(candidates_per_missing_tier))):
                extra.append({
                    "source_id": str(sid),
                    "round_idx": int(round_idx),
                    "target_difficulty": "medium",
                    "candidate_idx": c_idx,
                    "for_second_distinct_medium": True,
                })
    return base_jobs + extra


def summarize_step5_tier_readiness(
    per_problem_tiered_items: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    allowed_grade_labels: Any = None,
    min_complete_problems: int = 1,
) -> dict[str, Any]:
    """Exact Step 5 branch coverage & missing tiers (NO 50-problem floor per items 35-36)."""
    allowed_lbls = parse_allowed_grade_labels(allowed_grade_labels)
    all_3_sids: list[str] = []
    exec_sids: list[str] = []
    incomplete_details: dict[str, list[str]] = {}
    b_easy = b_hard = b_mixed = 0
    for sid, items in sorted(per_problem_tiered_items.items()):
        seen_ids: set[str] = set()
        seen_txt: set[str] = set()
        cnt = {"easy": 0, "medium": 0, "hard": 0}
        for it in items:
            lbl = str(it.get("grade_label") or "").strip().upper()
            tier = str(it.get("tier") or "").strip().lower()
            hid = str(it.get("homework_id") or "").strip()
            ntxt = _norm_text(str(it.get("problem") or ""))
            if lbl not in allowed_lbls or tier not in cnt or not hid:
                continue
            if hid in seen_ids or (ntxt and ntxt in seen_txt):
                continue
            seen_ids.add(hid)
            if ntxt:
                seen_txt.add(ntxt)
            cnt[tier] += 1
        if cnt["easy"] >= 1:
            b_easy += 1
        if cnt["hard"] >= 1:
            b_hard += 1
        if cnt["medium"] >= 2:
            b_mixed += 1
        if cnt["easy"] >= 1 and cnt["medium"] >= 1 and cnt["hard"] >= 1:
            all_3_sids.append(sid)
        miss = missing_step5_tiers(cnt)
        if not miss:
            exec_sids.append(sid)
        else:
            incomplete_details[sid] = miss
    can_launch = len(exec_sids) >= int(min_complete_problems)
    return {
        "status": "STEP5_TIER_READY" if can_launch else "STOP_NO_EXECUTABLE_TIERED_PROBLEMS",
        "can_launch_grpo": can_launch,
        "pilot_floor_removed": True,
        "allowed_grade_labels": sorted(allowed_lbls),
        "all_3_tiers_complete_count": len(all_3_sids),
        "step5_executable_count": len(exec_sids),
        "step5_executable_sids": exec_sids,
        "incomplete_count": len(incomplete_details),
        "incomplete_missing_tiers": incomplete_details,
        "branch_support": {
            "easy_branch_problems": b_easy,
            "hard_branch_problems": b_hard,
            "medium_mixed_distinct2_problems": b_mixed,
        },
    }


def check_supplement_resource_gate(*, busy_gpus_full: bool, available_idle_gpus: int) -> tuple[bool, str]:
    if busy_gpus_full or int(available_idle_gpus) <= 0:
        return False, "DEFERRED_WAIT_FOR_IDLE_GPUS"
    return True, "IDLE_GPUS_AVAILABLE"


async def run_three_round_tier_supplement(
    *,
    primary_training_rows: Sequence[Mapping[str, Any]],
    other_pool_rows: Sequence[Mapping[str, Any]] = (),
    ref_solutions_by_sid: Mapping[str, Mapping[str, Any]],
    existing_tiered_by_sid: Mapping[str, Sequence[Mapping[str, Any]]],
    dev_source_ids: Iterable[str],
    dev_homework_ids: Iterable[str],
    dev_homework_texts: Iterable[str],
    draft_and_solve_fn: Callable[[dict[str, Any], str, str], tuple[str, str, str]],
    verify_fn: Callable[[str, str], bool],
    frozen_judge_fn: Callable[[Mapping[str, str]], Mapping[str, Any]],
    student_backend: Any,
    grader: Any,
    skill_v2_module: Any = None,
    t092_repo_root: Optional[Path] = None,
    allowed_grade_labels: Any = None,
    max_rounds: int = MAX_SUPPLEMENT_ROUNDS,
    busy_gpus_full: bool = False,
    available_idle_gpus: int = 1,
    require_math_verify: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Orchestrate up to 3 rounds of J-001 drafting + blinded verify/judge + J-002 8x tiering.

    `draft_and_solve_fn(job, skill_v2_prompt, independent_solve_prompt_template_hint)` returns
    `(homework_id, raw_draft_json_text, independent_solver_solution_text)`. In production, the
    caller invokes drafting and independent solving in separate blinded requests (solver gets
    ONLY `skill_v2.build_independent_solve_prompt(problem)`).
    """
    if int(max_rounds) < 1 or int(max_rounds) > MAX_SUPPLEMENT_ROUNDS:
        raise ValueError(f"max_rounds must be in [1, {MAX_SUPPLEMENT_ROUNDS}]")
    skill_v2 = skill_v2_module if skill_v2_module is not None else load_j001_skill_v2(t092_repo_root)

    res_ok, res_reason = check_supplement_resource_gate(
        busy_gpus_full=busy_gpus_full, available_idle_gpus=available_idle_gpus
    )
    if not res_ok:
        p_map = {str(r["source_id"]): existing_tiered_by_sid.get(str(r["source_id"]), ()) for r in primary_training_rows}
        return {
            "status": res_reason,
            "deferred": True,
            "skill_name": str(skill_v2.SKILL_NAME),
            "calls": 0,
            "primary_readiness": summarize_step5_tier_readiness(p_map, allowed_grade_labels=allowed_grade_labels),
        }

    allowed_lbls = parse_allowed_grade_labels(allowed_grade_labels)
    exclude_sids = {str(x).strip() for x in dev_source_ids if str(x).strip()}
    forb_dev_ids = {str(x).strip() for x in dev_homework_ids if str(x).strip()}
    forb_dev_texts = [str(x).strip() for x in dev_homework_texts if str(x).strip()]

    merged: dict[str, list[dict[str, Any]]] = {str(k): [dict(it) for it in v] for k, v in existing_tiered_by_sid.items()}
    # Normalize legacy baseline_tiering schema and validate required fields loudly.
    for _sid, _its in merged.items():
        for _it in _its:
            if "tier" not in _it and "tier_from_baseline_8" in _it:
                _it["tier"] = _it["tier_from_baseline_8"]
            if _it.get("tier") in ("easy", "medium", "hard") and not str(_it.get("grade_label") or "").strip():
                raise ValueError(f"{_sid}: existing tiered item {_it.get('homework_id')!r} missing required grade_label")
    tested_hw_ids: set[str] = {
        str(it["homework_id"]).strip()
        for its in merged.values() for it in its
        if it.get("homework_id") and it.get("baseline_correct") is not None
    }
    row_by_sid: dict[str, Mapping[str, Any]] = {}
    forb_texts_by_sid: dict[str, list[str]] = {}
    seen_ids_by_sid: dict[str, set[str]] = {}
    prev_by_sid: dict[str, list[dict[str, Any]]] = {}
    reasons_by_sid: dict[str, dict[str, int]] = {}

    for grp in (primary_training_rows, other_pool_rows):
        for r in grp:
            sid = str(r["source_id"])
            assert_not_test_set_path(sid)
            raw_sp = r.get("split")
            if not isinstance(raw_sp, str) or not raw_sp.strip() or raw_sp.strip().lower() != "train":
                raise ValueError(f"{sid}: non-train row passed to tier supplement")
            if sid in exclude_sids:
                raise ValueError(f"{sid}: dev source_id passed to tier supplement")
            row_by_sid[sid] = r
            merged.setdefault(sid, [])
            ft = forb_texts_by_sid.setdefault(sid, list(forb_dev_texts))
            si = seen_ids_by_sid.setdefault(sid, set(forb_dev_ids))
            pr = prev_by_sid.setdefault(sid, [])
            reasons_by_sid.setdefault(sid, {})
            for hw in (r.get("homeworks") or ()):
                hid0 = str(hw.get("homework_id") or "").strip()
                pt0 = str(hw.get("problem") or "").strip()
                if hid0:
                    si.add(hid0)
                if pt0:
                    ft.append(pt0)
            for it in merged[sid]:
                hid0 = str(it.get("homework_id") or "").strip()
                pt0 = str(it.get("problem") or "").strip()
                if hid0:
                    si.add(hid0)
                if pt0:
                    ft.append(pt0)
                pr.append({"problem": pt0, "status": "kept", "reject_reason": "", "n_correct_8": it.get("baseline_correct")})

    t1_records: list[dict[str, Any]] = []
    by_round: list[dict[str, Any]] = []
    group_order: list[str] = []
    extra_calls = extra_fails = retest_blocked = 0

    def _rec_reason(sid: str, k: str) -> None:
        d = reasons_by_sid.setdefault(sid, {})
        d[k] = d.get(k, 0) + 1

    async def _run_group(gname: str, rows: Sequence[Mapping[str, Any]]) -> None:
        nonlocal extra_calls, extra_fails, retest_blocked
        if not rows:
            return
        group_order.append(gname)
        sids = [str(r["source_id"]) for r in rows]
        for rnd in range(1, int(max_rounds) + 1):
            tcounts: dict[str, dict[str, int]] = {}
            for sid in sids:
                c = {"easy": 0, "medium": 0, "hard": 0}
                _seen_hid: set[str] = set()
                _seen_txt: set[str] = set()
                for it in merged[sid]:
                    tt = str(it.get("tier") or it.get("tier_from_baseline_8") or "").lower()
                    ll = str(it.get("grade_label") or "").upper()
                    hid_k = str(it.get("homework_id") or "").strip()
                    nt_k = _norm_text(str(it.get("problem") or ""))
                    if tt not in c or ll not in allowed_lbls or not hid_k:
                        continue
                    if hid_k in _seen_hid or (nt_k and nt_k in _seen_txt):
                        continue
                    _seen_hid.add(hid_k)
                    if nt_k:
                        _seen_txt.add(nt_k)
                    c[tt] += 1
                tcounts[sid] = c
            jobs = plan_j002_missing_tier_jobs(
                skill_v2=skill_v2, problem_tier_counts=tcounts, round_idx=rnd, priority_sids=sids
            )
            if not jobs:
                break
            r_gen = r_acc = 0
            for j in jobs:
                sid = str(j["source_id"])
                tgt = str(j["target_difficulty"])
                ref_rec = ref_solutions_by_sid.get(sid)
                if not ref_rec or ref_rec.get("verified") is not True:
                    continue
                ref_vis = str(ref_rec.get("ref_solution_visible") or "").strip()
                if not ref_vis:
                    continue
                ex_prob = str(row_by_sid[sid]["source_problem"])
                draft_prompt = skill_v2.build_skill_v2_prompt(
                    example=ex_prob, example_solution=ref_vis,
                    target_difficulty=tgt, previous_items=prev_by_sid[sid],
                )
                hw_id, raw_draft, solver_sol = draft_and_solve_fn(j, draft_prompt, tgt)
                r_gen += 1
                vr = skill_v2.validate_and_verify_skill_v2_draft(
                    source_id=sid, target_difficulty=tgt, round_idx=rnd,
                    raw_draft=raw_draft, example_problem=ex_prob, example_solution=ref_vis,
                    independent_solver_solution=solver_sol, exclude_sids=exclude_sids,
                    forbidden_hw_texts=forb_texts_by_sid[sid],
                    verify_fn=verify_fn, require_math_verify=require_math_verify,
                )
                st = str(vr.get("status") or "")
                if st != "verified_ready_for_judge":
                    ans_chk = st.startswith("verify_")
                    t1_records.append({"status": st, "answer_checked": ans_chk, "answer_verified": False, "target_difficulty": tgt})
                    _rec_reason(sid, st)
                    continue
                if hw_id in seen_ids_by_sid[sid]:
                    t1_records.append({"status": "rejected_duplicate_hw_id", "answer_checked": True, "answer_verified": True, "target_difficulty": tgt})
                    _rec_reason(sid, "duplicate_hw_id")
                    continue

                j_res = frozen_judge_fn(vr["judge_input_blinded"])
                j_lbl = str(j_res.get("grade_label") or "").strip().upper()
                cprob = str(vr["homework"])
                cans = str(vr["homework_answer"])
                csol = str(vr["homework_solution"])
                if j_lbl not in allowed_lbls:
                    t1_records.append({"status": f"judge_reject_{j_lbl}", "answer_checked": True, "answer_verified": True, "judge_label": j_lbl, "target_difficulty": tgt})
                    prev_by_sid[sid].append({"problem": cprob, "status": "rejected", "reject_reason": f"judge_{j_lbl}", "n_correct_8": None})
                    _rec_reason(sid, f"judge_{j_lbl}")
                    continue

                seen_ids_by_sid[sid].add(hw_id)
                forb_texts_by_sid[sid].append(cprob)
                if hw_id in tested_hw_ids:
                    retest_blocked += 1
                    continue
                tested_hw_ids.add(hw_id)

                msgs = build_student_homework_messages(
                    example_problem=ex_prob, ref_solution_visible=ref_vis,
                    homework_problem=cprob, explanation=None,
                )
                assert_student_isolation(
                    msgs, arm=BASELINE_ARM, example_problem=ex_prob, ref_solution_visible=ref_vis,
                    homework_problem=cprob, explanation=None,
                    forbidden_homework_solution=csol, forbidden_homework_answer=cans,
                )
                extra_calls += 8
                try:
                    choices = await student_backend.chat_n(
                        messages=msgs, n=8, temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P,
                        max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed + rnd * 100 + int(j["candidate_idx"]),
                    )
                except Exception:
                    choices = []
                    extra_fails += 8
                if len(choices) != 8:
                    extra_fails += max(0, 8 - len(choices))
                    _rec_reason(sid, "incomplete_baseline")
                    t1_records.append({"status": "incomplete_baseline", "answer_checked": True, "answer_verified": True, "judge_label": j_lbl, "target_difficulty": tgt})
                    continue
                corr = ok_n = 0
                for ch in choices:
                    gr = await grader.grade(
                        question=cprob, gold_answer=cans,
                        response_text=str(ch.get("content") or ""),
                        finish_reason=ch.get("finish_reason"),
                    )
                    if gr["status"] == "ok":
                        ok_n += 1
                        if gr["is_correct"]:
                            corr += 1
                    elif gr["status"] == "technical_failure":
                        extra_fails += 1
                if ok_n != 8:
                    _rec_reason(sid, "incomplete_baseline")
                    t1_records.append({"status": "incomplete_baseline", "answer_checked": True, "answer_verified": True, "judge_label": j_lbl, "target_difficulty": tgt})
                    continue

                tier = skill_v2.bucket_from_8_tries(corr)
                t1_records.append({"status": "kept", "answer_checked": True, "answer_verified": True, "judge_label": j_lbl, "target_difficulty": tgt, "measured_difficulty": tier})
                if tier != tgt:
                    _rec_reason(sid, f"target_{tgt}_got_{tier}")
                r_acc += 1
                merged[sid].append({
                    "homework_id": hw_id, "problem": cprob, "answer": cans, "solution": csol,
                    "grade_label": j_lbl, "source_type": "self_built", "origin": str(skill_v2.SKILL_NAME),
                    "target_difficulty": tgt, "difficulty": tier, "tier": tier, "round": rnd,
                    "baseline_correct": corr, "baseline_attempts": 8,
                    "baseline_source": "supplemented_standard_solution_8",
                })
                prev_by_sid[sid].append({"problem": cprob, "status": "kept", "reject_reason": "", "n_correct_8": corr})
            by_round.append({"group": gname, "round": rnd, "jobs_run": r_gen, "accepted": r_acc})

    await _run_group("primary_train", primary_training_rows)
    primary_map = {str(r["source_id"]): merged.get(str(r["source_id"]), []) for r in primary_training_rows}
    primary_ready = summarize_step5_tier_readiness(primary_map, allowed_grade_labels=allowed_lbls)
    await _run_group("other_pool", other_pool_rows)
    all_ready = summarize_step5_tier_readiness(merged, allowed_grade_labels=allowed_lbls)
    t1_summary = dict(skill_v2.summarize_table1_skill_v2_metrics(t1_records))
    t1_summary["by_round"] = by_round
    t1_summary["retest_blocked"] = retest_blocked

    return {
        "status": primary_ready["status"],
        "deferred": False,
        "skill_name": str(skill_v2.SKILL_NAME),
        "group_order": group_order,
        "calls": extra_calls,
        "failures": extra_fails,
        "primary_readiness": primary_ready,
        "all_readiness": all_ready,
        "missing_reasons_by_sid": {k: v for k, v in reasons_by_sid.items() if k in primary_ready["incomplete_missing_tiers"] or k in all_ready["incomplete_missing_tiers"]},
        "table1_skill_v2_metrics": t1_summary,
        "per_problem_tiered_items": merged,
    }
