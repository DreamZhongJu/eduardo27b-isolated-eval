"""J-002 30-problem A/B pilot scheduler bridging J-001 `t092_skill_v2` & `t092_skill_chain_v2`.

Items 37–38 contract:
  - Reuses J-001's read-only `t092_skill_v2` and `t092_skill_chain_v2` (ZERO upstream edits).
  - Never touches running 864 job or locked hw1/hw2 main-exam homeworks.
  - Only runs on idle GPUs (defers with DEFERRED_WAIT_FOR_IDLE_GPUS if busy).
  - Fixed-seed sample of 30 training problems; 1 round each, 6 drafts per version per problem
    (v1: easy/medium/hard x 2; v2: new_task chain x 3 + reverse_or_represent chain x 3).
  - Strict blinding: version, chain_id, depth, target_difficulty NEVER sent to student,
    independent solver, or frozen judge.
  - Test-once invariant: each (version, homework_id) measured at most once via exact
    standard_solution 8-attempt baseline (6-8 easy, 3-5 medium, 0-2 hard).
  - Both versions' qualified items retained in `reusable_qualified_inventory` (never replacing hw1/hw2).
  - Winner via J-001 `select_pilot_winner_and_render_table`; both < 10/30 -> STOP expansion.
  - Exports ONLY sanitized counts/markdown table back to J-001 (NO per-problem IDs or chain_ids!).
  - `pick_second_homework_prefer_other_chain` prefers another chain_id for GRPO 2nd homework.
"""
from __future__ import annotations

import importlib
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
from .tier_supplement import check_supplement_resource_gate, load_j001_skill_v2




CHAIN_LENGTH_BLOCK = (
    "LENGTH for this chain: {length}\n"
    "- short: problems 1, 2, 3 need 1, 2, 3 reasoning steps.\n"
    "- long: problems 1, 2, 3 need 2, 3, 4 reasoning steps, and problem 3 includes a\n"
    "  case decision or a condition that must be checked.\n\n"
)


def resolve_example_difficulty_bucket(
    *,
    local_correct_16: Optional[int] = None,
    local_complete: bool = False,
    paper_correct_16: Optional[int] = None,
    conflicting: bool = False,
) -> dict[str, Any]:
    """Classify example difficulty from 16-try score for chain length & v1 priority (item 39).

    Boundaries: 0-4 hard (short, short), 5-11 medium (short, long), 12-16 easy (long, long).
    Priority: complete local 16-try -> published paper 16-try -> fallback medium (missing/conflict).
    """
    score: Optional[int] = None
    source = "fallback_missing"
    used_fallback = True
    if conflicting:
        source = "fallback_conflict"
    elif local_complete and local_correct_16 is not None and 0 <= int(local_correct_16) <= 16:
        score = int(local_correct_16)
        source = "local_16"
        used_fallback = False
    elif paper_correct_16 is not None and 0 <= int(paper_correct_16) <= 16:
        score = int(paper_correct_16)
        source = "paper_16"
        used_fallback = False
    elif local_correct_16 is not None and not local_complete:
        source = "fallback_incomplete_local"

    if score is None or 5 <= score <= 11:
        bucket = "5-11"
        chain_lengths = ("short", "long")
        v1_priority = ("medium", "easy", "hard")
    elif score <= 4:
        bucket = "0-4"
        chain_lengths = ("short", "short")
        v1_priority = ("easy", "medium", "hard")
    else:
        bucket = "12-16"
        chain_lengths = ("long", "long")
        v1_priority = ("medium", "hard", "easy")
    return {
        "bucket": bucket,
        "score_16": score,
        "source": source,
        "used_fallback": used_fallback,
        "chain_lengths": chain_lengths,
        "v1_priority_order": v1_priority,
    }


def apply_chain_length_prompt(prompt: str, length: str) -> str:
    """Ensure updated Section 5 `{length}` block (`short`|`long`) is present (item 39)."""
    ln = str(length).strip().lower()
    if ln not in ("short", "long"):
        raise ValueError(f"unsupported chain length={length!r}")
    if "{length}" in prompt:
        return prompt.replace("{length}", ln)
    if f"LENGTH for this chain: {ln}" in prompt:
        return prompt
    marker = "ROUTE for this chain:"
    if marker in prompt:
        return prompt.replace(marker, CHAIN_LENGTH_BLOCK.format(length=ln) + marker, 1)
    return CHAIN_LENGTH_BLOCK.format(length=ln) + prompt


def summarize_pilot_by_example_bucket(
    *,
    pilot_sids: Sequence[str],
    bucket_by_sid: Mapping[str, Mapping[str, Any]],
    v1_items: Sequence[Mapping[str, Any]],
    v2_items: Sequence[Mapping[str, Any]],
    allowed_grade_labels: frozenset[str],
) -> dict[str, Any]:
    """Emit counts-only 3-row breakdown (0-4 / 5-11 / 12-16) for both versions (item 39)."""
    def _complete_sids(items: Sequence[Mapping[str, Any]]) -> set[str]:
        by_s: dict[str, set[str]] = {}
        for it in items:
            lbl = str(it.get("judge_label") or "").strip().upper()
            n8 = it.get("n_correct_8")
            if lbl not in allowed_grade_labels or n8 is None:
                continue
            tier = "easy" if int(n8) >= 6 else ("medium" if int(n8) >= 3 else "hard")
            by_s.setdefault(str(it.get("source_id") or ""), set()).add(tier)
        return {sid for sid, ts in by_s.items() if ts == {"easy", "medium", "hard"}}

    v1_ok = _complete_sids(v1_items)
    v2_ok = _complete_sids(v2_items)
    rows = []
    fb_cnt: dict[str, int] = {}
    for bkt in ("0-4", "5-11", "12-16"):
        bsids = [s for s in pilot_sids if (bucket_by_sid.get(s) or {}).get("bucket", "5-11") == bkt]
        for s in bsids:
            src = str((bucket_by_sid.get(s) or {}).get("source") or "fallback_missing")
            fb_cnt[src] = fb_cnt.get(src, 0) + 1
        rows.append({
            "example_bucket": bkt,
            "n_problems": len(bsids),
            "v1_complete_3tiers": sum(1 for s in bsids if s in v1_ok),
            "v2_complete_3tiers": sum(1 for s in bsids if s in v2_ok),
        })
    return {"rows": rows, "source_counts": fb_cnt}


def load_j001_skill_chain_v2(t092_repo_root: Optional[Path] = None) -> Any:
    """Import J-001's read-only `t092_homework_screen.t092_skill_chain_v2`."""
    if t092_repo_root is not None:
        rp = str(Path(t092_repo_root).resolve())
        if rp not in sys.path:
            sys.path.insert(0, rp)
    else:
        sib = Path(__file__).resolve().parents[2] / "t092_homework_screen"
        if sib.is_dir() and str(sib) not in sys.path:
            sys.path.insert(0, str(sib))
    return importlib.import_module("t092_homework_screen.t092_skill_chain_v2")


def pick_second_homework_prefer_other_chain(
    first_hw: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
) -> Optional[Mapping[str, Any]]:
    """Select GRPO 2nd homework preferring a different chain_id (item 38)."""
    first_id = str(first_hw.get("homework_id") or "").strip()
    first_chain = str(first_hw.get("chain_id") or "").strip()
    eligible = [c for c in candidates if str(c.get("homework_id") or "").strip() != first_id]
    if not eligible:
        return None
    if first_chain:
        diff_chain = [c for c in eligible if str(c.get("chain_id") or "").strip() != first_chain]
        if diff_chain:
            return diff_chain[0]
    return eligible[0]


async def _measure_baseline_8_once(
    *,
    version: str,
    hw_id: str,
    tested_keys: set[tuple[str, str]],
    example_problem: str,
    ref_vis: str,
    hw_prob: str,
    hw_ans: str,
    hw_sol: str,
    student_backend: Any,
    grader: Any,
    seed: int,
) -> tuple[Optional[int], int, int, bool]:
    key = (version, hw_id)
    if key in tested_keys:
        return None, 0, 0, True
    tested_keys.add(key)

    msgs = build_student_homework_messages(
        example_problem=example_problem, ref_solution_visible=ref_vis,
        homework_problem=hw_prob, explanation=None,
    )
    assert_student_isolation(
        msgs, arm=BASELINE_ARM, example_problem=example_problem, ref_solution_visible=ref_vis,
        homework_problem=hw_prob, explanation=None,
        forbidden_homework_solution=hw_sol, forbidden_homework_answer=hw_ans,
    )
    fails = 0
    try:
        choices = await student_backend.chat_n(
            messages=msgs, n=8, temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P,
            max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed,
        )
    except Exception:
        return None, 8, 8, False
    if len(choices) != 8:
        return None, 8, max(0, 8 - len(choices)), False
    corr = ok_n = 0
    for ch in choices:
        gr = await grader.grade(
            question=hw_prob, gold_answer=hw_ans,
            response_text=str(ch.get("content") or ""), finish_reason=ch.get("finish_reason"),
        )
        if gr["status"] == "ok":
            ok_n += 1
            if gr["is_correct"]:
                corr += 1
        elif gr["status"] == "technical_failure":
            fails += 1
    if ok_n != 8:
        return None, 8, fails, False
    return corr, 8, fails, False


async def run_pilot_ab_30(
    *,
    training_rows: Sequence[Mapping[str, Any]],
    ref_solutions_by_sid: Mapping[str, Mapping[str, Any]],
    dev_source_ids: Iterable[str],
    dev_homework_texts: Iterable[str],
    draft_v1_fn: Callable[[Mapping[str, Any], str], tuple[str, str, str]],
    draft_v2_chain_fn: Callable[[Mapping[str, Any], str], list[dict[str, Any]]],
    verify_fn: Callable[[str, str], bool],
    frozen_judge_fn: Callable[[Mapping[str, str]], Mapping[str, Any]],
    student_backend: Any,
    grader: Any,
    skill_v1_module: Any = None,
    skill_chain_v2_module: Any = None,
    t092_repo_root: Optional[Path] = None,
    allowed_grade_labels: Any = None,
    sample_k: int = 30,
    seed: int = 42,
    busy_gpus_full: bool = False,
    available_idle_gpus: int = 1,
    example_scores_by_sid: Optional[Mapping[str, Mapping[str, Any]]] = None,
    require_math_verify: bool = True,
) -> dict[str, Any]:
    """Run the 30-problem one-round A/B pilot between v1 (key-step) and v2 (progressive chain)."""
    res_ok, res_reason = check_supplement_resource_gate(
        busy_gpus_full=busy_gpus_full, available_idle_gpus=available_idle_gpus
    )
    if not res_ok:
        return {"status": res_reason, "deferred": True, "calls": 0, "failures": 0}

    s_v1 = skill_v1_module if skill_v1_module is not None else load_j001_skill_v2(t092_repo_root)
    s_v2 = skill_chain_v2_module if skill_chain_v2_module is not None else load_j001_skill_chain_v2(t092_repo_root)
    allowed_lbls = parse_allowed_grade_labels(allowed_grade_labels)
    exclude_sids = {str(x).strip() for x in dev_source_ids if str(x).strip()}
    forb_dev_txt = [str(x).strip() for x in dev_homework_texts if str(x).strip()]

    row_by_sid: dict[str, Mapping[str, Any]] = {}
    for r in training_rows:
        sid = str(r["source_id"])
        assert_not_test_set_path(sid)
        raw_sp = r.get("split")
        if not isinstance(raw_sp, str) or raw_sp.strip().lower() != "train":
            raise ValueError(f"{sid}: non-train or missing split in pilot_ab_30")
        if sid in exclude_sids:
            raise ValueError(f"{sid}: dev source_id passed to pilot_ab_30")
        row_by_sid[sid] = r

    pilot_sids = s_v2.sample_pilot_30_sids(
        list(row_by_sid.keys()), exclude_sids=exclude_sids, k=int(sample_k), seed=int(seed)
    )
    slots = s_v2.build_pilot_slots_for_30(pilot_sids)
    tested_keys: set[tuple[str, str]] = set()
    v1_items: list[dict[str, Any]] = []
    v2_items: list[dict[str, Any]] = []
    reusable_qualified: list[dict[str, Any]] = []
    calls = fails = retest_blocked = 0

    # Build locked/dev forbidden texts per sid
    def _base_forb(sid: str) -> list[str]:
        return list(forb_dev_txt) + [str(h.get("problem") or "") for h in (row_by_sid[sid].get("homeworks") or ()) if h.get("problem")]

    # --- Version 1 (6 drafts/problem: easy/med/hard x 2, 1 round) ---
    v1_forb_by_sid: dict[str, list[str]] = {sid: _base_forb(sid) for sid in pilot_sids}
    for sl in slots["v1_slots"]:
        sid = str(sl["source_id"])
        tgt = str(sl["target_difficulty"])
        ref_rec = ref_solutions_by_sid.get(sid) or {}
        if ref_rec.get("verified") is not True or not str(ref_rec.get("ref_solution_visible") or "").strip():
            v1_items.append({"source_id": sid, "generated": False, "answer_verified": False, "sent_to_judge": False})
            continue
        ex_p = str(row_by_sid[sid]["source_problem"])
        ref_v = str(ref_rec["ref_solution_visible"]).strip()
        pr = s_v1.build_skill_v2_prompt(example=ex_p, example_solution=ref_v, target_difficulty=tgt, previous_items=())
        hw_id, raw_d, solv_s = draft_v1_fn(sl, pr)
        vr = s_v1.validate_and_verify_skill_v2_draft(
            source_id=sid, target_difficulty=tgt, round_idx=1,
            raw_draft=raw_d, example_problem=ex_p, example_solution=ref_v,
            independent_solver_solution=solv_s, exclude_sids=exclude_sids,
            forbidden_hw_texts=v1_forb_by_sid[sid], verify_fn=verify_fn,
            require_math_verify=require_math_verify,
        )
        if vr.get("status") != "verified_ready_for_judge":
            v1_items.append({"source_id": sid, "generated": True, "answer_verified": False, "sent_to_judge": False, "target_difficulty": tgt})
            continue
        jr = frozen_judge_fn(vr["judge_input_blinded"])
        lbl = str(jr.get("grade_label") or "").strip().upper()
        cprob, cans, csol = str(vr["homework"]), str(vr["homework_answer"]), str(vr["homework_solution"])
        v1_forb_by_sid[sid].append(cprob)
        n8 = None
        if lbl in allowed_lbls:
            n8, cc, ff, blk = await _measure_baseline_8_once(
                version="v1", hw_id=hw_id, tested_keys=tested_keys,
                example_problem=ex_p, ref_vis=ref_v, hw_prob=cprob, hw_ans=cans, hw_sol=csol,
                student_backend=student_backend, grader=grader, seed=seed,
            )
            calls += cc; fails += ff; retest_blocked += int(blk)
            if n8 is not None:
                reusable_qualified.append({
                    "source_id": sid, "homework_id": hw_id, "problem": cprob, "answer": cans, "solution": csol,
                    "grade_label": lbl, "origin": str(s_v1.SKILL_NAME), "chain_id": "", "depth": None,
                    "baseline_correct": n8, "tier": s_v1.bucket_from_8_tries(n8),
                })
        v1_items.append({
            "source_id": sid, "generated": True, "answer_verified": True,
            "sent_to_judge": True, "judge_label": lbl, "target_difficulty": tgt,
            "n_correct_8": n8,
        })

    # --- Version 2 (2 chains/problem: new_task & reverse_or_represent, depth 1-3) ---
    v2_existing_by_sid: dict[str, list[dict[str, Any]]] = {
        sid: [{"chain_id": "__locked_or_dev__", "problem": t} for t in _base_forb(sid)]
        for sid in pilot_sids
    }
    bucket_by_sid: dict[str, dict[str, Any]] = {}
    for sid in pilot_sids:
        es = (example_scores_by_sid or {}).get(sid) or {}
        bucket_by_sid[sid] = resolve_example_difficulty_bucket(
            local_correct_16=es.get("local_correct_16"),
            local_complete=bool(es.get("local_complete", False)),
            paper_correct_16=es.get("paper_correct_16"),
            conflicting=bool(es.get("conflicting", False)),
        )
    route_to_len_idx = {"new_task": 0, "reverse_or_represent": 1}
    chains_seen: set[tuple[str, str]] = set()
    for sl in slots["v2_slots"]:
        sid = str(sl["source_id"])
        route = str(sl["route"])
        chain_id = f"{sid}_{route}"
        if (sid, chain_id) in chains_seen:
            continue
        chains_seen.add((sid, chain_id))
        ref_rec = ref_solutions_by_sid.get(sid) or {}
        if ref_rec.get("verified") is not True or not str(ref_rec.get("ref_solution_visible") or "").strip():
            for d in (1, 2, 3):
                v2_items.append({"source_id": sid, "chain_id": chain_id, "depth": d, "generated": False, "answer_verified": False, "sent_to_judge": False})
            continue
        ex_p = str(row_by_sid[sid]["source_problem"])
        ref_v = str(ref_rec["ref_solution_visible"]).strip()
        ch_len = bucket_by_sid[sid]["chain_lengths"][route_to_len_idx.get(route, 0)]
        import inspect as _insp
        _kwargs = {"example": ex_p, "example_solution": ref_v, "route": route}
        if "length" in _insp.signature(s_v2.build_chain_v2_prompt).parameters:
            _kwargs["length"] = ch_len
        pr = apply_chain_length_prompt(s_v2.build_chain_v2_prompt(**_kwargs), ch_len)
        chain_drafts = draft_v2_chain_fn({"source_id": sid, "route": route, "chain_id": chain_id, "length": ch_len}, pr)
        for ch in chain_drafts[:3]:
            d = int(ch["depth"])
            hw_id = str(ch["homework_id"])
            vr = s_v2.validate_and_verify_chain_v2_item(
                source_id=sid, chain_id=chain_id, route=route, depth=d, round_idx=1,
                problem=str(ch.get("problem") or ""), answer=str(ch.get("answer") or ""),
                where_copying_fails=str(ch.get("where_copying_fails") or ""),
                example_problem=ex_p, example_solution=ref_v,
                independent_solver_solution=str(ch.get("independent_solver_solution") or ""),
                exclude_sids=exclude_sids,
                existing_items=v2_existing_by_sid[sid],
                verify_fn=verify_fn, require_math_verify=require_math_verify,
            )
            if vr.get("status") != "verified_ready_for_judge":
                v2_items.append({"source_id": sid, "chain_id": chain_id, "depth": d, "generated": True, "answer_verified": False, "sent_to_judge": False})
                continue
            jr = frozen_judge_fn(vr["judge_input_blinded"])
            lbl = str(jr.get("grade_label") or "").strip().upper()
            cprob, cans, csol = str(vr["homework"]), str(vr["homework_answer"]), str(vr["homework_solution"])
            # Same-chain items share chain_id so they don't dedup each other!
            v2_existing_by_sid[sid].append({"chain_id": chain_id, "problem": cprob})
            n8 = None
            if lbl in allowed_lbls:
                n8, cc, ff, blk = await _measure_baseline_8_once(
                    version="v2", hw_id=hw_id, tested_keys=tested_keys,
                    example_problem=ex_p, ref_vis=ref_v, hw_prob=cprob, hw_ans=cans, hw_sol=csol,
                    student_backend=student_backend, grader=grader, seed=seed + d,
                )
                calls += cc; fails += ff; retest_blocked += int(blk)
                if n8 is not None:
                    reusable_qualified.append({
                        "source_id": sid, "homework_id": hw_id, "problem": cprob, "answer": cans, "solution": csol,
                        "grade_label": lbl, "origin": str(s_v2.SKILL_CHAIN_V2_NAME), "chain_id": chain_id, "depth": d,
                        "baseline_correct": n8, "tier": s_v1.bucket_from_8_tries(n8),
                    })
            v2_items.append({
                "source_id": sid, "chain_id": chain_id, "depth": d, "generated": True,
                "answer_verified": True, "sent_to_judge": True, "judge_label": lbl, "n_correct_8": n8,
            })

    cmp_res = s_v2.select_pilot_winner_and_render_table(pilot_sids=pilot_sids, v1_items=v1_items, v2_items=v2_items)
    # Strictly sanitized handoff back to J-001 (NO per-problem IDs or chain_ids!)
    by_bucket = summarize_pilot_by_example_bucket(
        pilot_sids=pilot_sids, bucket_by_sid=bucket_by_sid,
        v1_items=v1_items, v2_items=v2_items, allowed_grade_labels=allowed_lbls,
    )
    sanitized_summary = dict(cmp_res["summary"])
    sanitized_summary["by_example_bucket"] = by_bucket
    return {
        "status": "PILOT_STOP_BOTH_BELOW_10" if sanitized_summary.get("winner") == "stop_both_below_10" else "PILOT_AB_30_DONE",
        "deferred": False,
        "calls": calls,
        "failures": fails,
        "retest_blocked": retest_blocked,
        "sanitized_summary_for_j001": sanitized_summary,
        "comparison_markdown": cmp_res["markdown"],
        "reusable_qualified_inventory": reusable_qualified,
    }
