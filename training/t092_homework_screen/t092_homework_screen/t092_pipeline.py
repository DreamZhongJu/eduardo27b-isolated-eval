"""Ordered T-092 pipeline: calibration -> train/dev screening -> T-093 manifest -> frozen test-tag gate."""

from __future__ import annotations

import json
import random
import threading
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from t092_homework_screen.t092_client import JudgeRunner, supplement_solve_one
from t092_homework_screen.t092_core import (
    CALIB_DENOM,
    CALIB_MIN_PASS,
    DEV_MIN_PROBLEMS,
    JUDGE_PROMPT_V0,
    KEEP_LABELS,
    LABELS,
    MAX_PROMPT_REVISIONS,
    SPOTCHECK_LABELS,
    SPOTCHECK_MAX_PER_LABEL,
    TRAIN_MIN_PROBLEMS,
    TRAIN_TARGET_PROBLEMS,
    SecurityBoundaryError,
    append_jsonl_0600,
    assert_no_text_leak_in_summary,
    assert_not_test_path,
    assert_resource_limits,
    build_judge_prompt,
    check_author_overlap_3way,
    check_prefilter_similar,
    classify_origin,
    difficulty_bucket,
    is_answer_only_solution,
    normalize_t023_text,
    read_jsonl,
    validate_prompt_template,
    write_json_0600,
    write_jsonl_0600,
)


def build_mismatch_pairs(
    items: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Construct deranged (example, homework) pairs guaranteed to have zero self-pairs."""
    n = len(items)
    if n < 2:
        raise ValueError("need_at_least_2_items_for_derangement")
    rng = random.Random(seed)
    indices = list(range(n))
    for _ in range(200):
        perm = indices[:]
        rng.shuffle(perm)
        if all(perm[i] != i and str(items[perm[i]]["source_id"]) != str(items[i]["source_id"]) for i in range(n)):
            out: List[Dict[str, Any]] = []
            for i in range(n):
                ex = items[i]
                hw = items[perm[i]]
                out.append(
                    {
                        "pair_id": f"mismatch_{i:03d}",
                        "example_sid": str(ex["source_id"]),
                        "homework_sid": str(hw["source_id"]),
                        "example": str(ex["example"]),
                        "example_solution": str(ex["example_solution"]),
                        "example_answer": ex.get("example_answer"),
                        "homework": str(hw["homework"]),
                        "homework_solution": str(hw["homework_solution"]),
                        "homework_answer": hw.get("homework_answer"),
                    }
                )
            return out
    # Deterministic cyclic shift fallback checking source_id distinctness
    shift = 1
    while shift < n:
        if all(str(items[(i + shift) % n]["source_id"]) != str(items[i]["source_id"]) for i in range(n)):
            return [
                {
                    "pair_id": f"mismatch_{i:03d}",
                    "example_sid": str(items[i]["source_id"]),
                    "homework_sid": str(items[(i + shift) % n]["source_id"]),
                    "example": str(items[i]["example"]),
                    "example_solution": str(items[i]["example_solution"]),
                    "example_answer": items[i].get("example_answer"),
                    "homework": str(items[(i + shift) % n]["homework"]),
                    "homework_solution": str(items[(i + shift) % n]["homework_solution"]),
                    "homework_answer": items[(i + shift) % n].get("homework_answer"),
                }
                for i in range(n)
            ]
        shift += 1
    raise ValueError("cannot_construct_derangement_with_unique_source_ids")


def _resolve_solution(
    sol_text: str,
    problem_text: str,
    known_answer: Optional[str],
    solver_fn: Optional[Callable[[str], str]],
    verify_fn: Optional[Callable[[str, str], bool]],
) -> Tuple[str, str, int, int]:
    """Return (status, usable_solution, solver_calls, solver_tech_failures)."""
    s = str(sol_text or "").strip()
    if s:
        if is_answer_only_solution(s, known_answer):
            return "answer_only_dropped", "", 0, 0
        return "ok", s, 0, 0
    if solver_fn is None:
        return "missing_sol_dropped", "", 0, 0
    res = supplement_solve_one(
        problem_text=problem_text,
        known_answer=known_answer,
        solver_fn=solver_fn,
        verify_fn=verify_fn,
    )
    st = res["status"]
    if st == "verified":
        return "ok", str(res["solution"]), int(res["calls"]), int(res["tech_failures"])
    if st == "answer_only":
        return "answer_only_dropped", "", int(res["calls"]), int(res["tech_failures"])
    return "missing_sol_dropped", "", int(res["calls"]), int(res["tech_failures"])


def run_calibration(
    *,
    author_pairs: Sequence[Mapping[str, Any]],
    mismatch_pairs: Sequence[Mapping[str, Any]],
    judge: JudgeRunner,
    run_dir: Path,
    prompt_template: str = JUDGE_PROMPT_V0,
    prompt_version: str = "v0",
    prompt_revision: int = 0,
    expected_denom: int = CALIB_DENOM,
    min_pass: int = CALIB_MIN_PASS,
    old_changed_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
    solver_fn: Optional[Callable[[str], str]] = None,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    concurrency: int = 1,
    num_gpus: int = 0,
    max_wall_seconds: int = 3600,
    smoke: bool = False,
    is_mock: bool = False,
    allow_mock_calib: bool = False,
    allow_supplement_origin: bool = False,
    allow_c_only_fallback: bool = False,
    allow_relaxed_mismatch_70: bool = False,
    history_file: Optional[Path] = None,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """Run calibration on author (A/B) and deranged mismatch (E) pairs.

    Rules enforced:
    - Fixed denominator (94 by default). Missing/failed/no_majority count as NOT passing.
    - Programmatic 5-gram prefilter NEVER runs on calibration pairs.
    - Prompt revision capped at 1 (0 initial, 1 revised; >=2 refused).
    - Old 22 CHANGED labels are descriptive only, never affect pass/fail gate.
    - A-D spot-check pairs (<=5 each) saved server-local 0600 only, never printed.
    """
    assert_not_test_path(run_dir)
    assert_resource_limits(num_gpus=num_gpus, max_wall_seconds=max_wall_seconds, smoke=smoke)
    validate_prompt_template(prompt_template)
    if solver_fn is not None and int(concurrency) > 1 and not is_mock:
        raise SecurityBoundaryError("threaded_inline_solver_forbidden_use_batch_solve")

    if prompt_revision < 0 or prompt_revision > MAX_PROMPT_REVISIONS:
        raise SecurityBoundaryError(f"prompt_revision_limit_exceeded:{prompt_revision}>{MAX_PROMPT_REVISIONS}")

    # Track prompt revision history (supports external history_file across fresh rev0/rev1 RUN_DIRs!)
    hist_path = Path(history_file) if history_file is not None else (run_dir / "calib_history.json")
    assert_not_test_path(hist_path)
    hist: List[Dict[str, Any]] = []
    if hist_path.exists():
        try:
            hist = list(json.loads(hist_path.read_text(encoding="utf-8")))
        except Exception:
            hist = []
    used_revs = {int(h.get("prompt_revision", -1)) for h in hist}
    if prompt_revision in used_revs and not allow_overwrite:
        raise SecurityBoundaryError(f"calibration_revision_already_used:{prompt_revision}")
    if prompt_revision == 1 and 0 not in used_revs and not allow_overwrite:
        raise SecurityBoundaryError("calibration_rev1_requires_prior_rev0_failure")
    if prompt_revision == 1 and any(h.get("prompt_revision") == 0 and h.get("passed") is True for h in hist):
        raise SecurityBoundaryError("calibration_rev0_already_passed")

    # Formal non-smoke calibration MUST have 94 unique IDs and 1-to-1 deranged mismatch bijection.
    if not smoke and expected_denom == CALIB_DENOM:
        auth_sids = [str(p.get("source_id") or p.get("example_sid") or "") for p in author_pairs]
        if len(auth_sids) != CALIB_DENOM or len(set(auth_sids)) != CALIB_DENOM or "" in set(auth_sids):
            raise SecurityBoundaryError("author_calibration_must_have_94_unique_source_ids")
        mm_ex = [str(p.get("example_sid") or "") for p in mismatch_pairs]
        mm_hw = [str(p.get("homework_sid") or "") for p in mismatch_pairs]
        if len(mm_ex) != CALIB_DENOM or len(set(mm_ex)) != CALIB_DENOM or len(set(mm_hw)) != CALIB_DENOM or set(mm_ex) != set(mm_hw):
            raise SecurityBoundaryError("mismatch_calibration_must_be_94_bijection_derangement")
    for mp in mismatch_pairs:
        if str(mp.get("example_sid")) == str(mp.get("homework_sid")):
            raise SecurityBoundaryError("self_pair_detected_in_mismatch_calibration")

    t_start = time.monotonic()
    total_calls = 0
    total_failures = 0
    parse_failures = 0
    retries = 0
    spotcheck: Dict[str, List[Dict[str, Any]]] = {lb: [] for lb in SPOTCHECK_LABELS}

    def _eval_one(idx: int, pair: Mapping[str, Any], group_name: str) -> Dict[str, Any]:
        if (time.monotonic() - t_start) > max_wall_seconds:
            return {"outcome": "missing_budget", "pair_id": str(pair.get("pair_id") or f"{group_name}_{idx}"), "group": group_name, "calls": 0, "failures": 0, "parse_failures": 0, "retries": 0, "decided": False, "unanimous": False, "spot": None}
        ex_sol_st, ex_sol, sc1, sf1 = _resolve_solution(
            str(pair.get("example_solution") or ""),
            str(pair.get("example") or ""),
            pair.get("example_answer"),
            solver_fn,
            verify_fn,
        )
        if ex_sol_st != "ok":
            return {"outcome": ex_sol_st, "pair_id": str(pair.get("pair_id") or f"{group_name}_{idx}"), "group": group_name, "calls": sc1, "failures": sf1, "parse_failures": 0, "retries": 0, "decided": False, "unanimous": False, "spot": None}
        hw_sol_st, hw_sol, sc2, sf2 = _resolve_solution(
            str(pair.get("homework_solution") or ""),
            str(pair.get("homework") or ""),
            pair.get("homework_answer"),
            solver_fn,
            verify_fn,
        )
        if hw_sol_st != "ok":
            return {"outcome": hw_sol_st, "pair_id": str(pair.get("pair_id") or f"{group_name}_{idx}"), "group": group_name, "calls": sc1 + sc2, "failures": sf1 + sf2, "parse_failures": 0, "retries": 0, "decided": False, "unanimous": False, "spot": None}

        prompt = build_judge_prompt(
            example=str(pair["example"]),
            example_solution=ex_sol,
            homework=str(pair["homework"]),
            homework_solution=hw_sol,
            prompt_template=prompt_template,
        )
        res = judge.judge_pair(prompt, base_seed=42 + idx * 31)
        label = res.get("final_label")
        spot = None
        if label in LABELS:
            outcome = label
            decided = True
            unanimous = bool(res.get("unanimous"))
            if label in spotcheck:
                spot = {
                    "group": group_name,
                    "pair_id": str(pair.get("pair_id") or f"{group_name}_{idx}"),
                    "label": label,
                    "example_sid": str(pair.get("example_sid") or ""),
                    "homework_sid": str(pair.get("homework_sid") or ""),
                    "example": str(pair["example"]),
                    "example_solution": ex_sol,
                    "homework": str(pair["homework"]),
                    "homework_solution": hw_sol,
                    "vote_labels": res["vote_labels"],
                }
        else:
            outcome = str(res.get("status") or "no_majority")
            decided = False
            unanimous = False
        return {
            "outcome": outcome,
            "pair_id": str(pair.get("pair_id") or f"{group_name}_{idx}"),
            "group": group_name,
            "calls": sc1 + sc2 + int(res["calls"]),
            "failures": sf1 + sf2 + int(res["tech_failures"]),
            "parse_failures": int(res["parse_failures"]),
            "retries": int(res["retries"]),
            "decided": decided,
            "unanimous": unanimous,
            "vote_labels": res["vote_labels"],
            "spot": spot,
        }

    def _eval_group(pairs: Sequence[Mapping[str, Any]], group_name: str) -> Dict[str, Any]:
        nonlocal total_calls, total_failures, parse_failures, retries
        dist: Counter = Counter()
        unanimous_n = 0
        decided_n = 0
        rows_out: List[Dict[str, Any]] = []
        workers = max(1, int(concurrency))
        if workers > 1 and len(pairs) > 1:
            results: List[Optional[Dict[str, Any]]] = [None] * len(pairs)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {ex.submit(_eval_one, idx, pair, group_name): idx for idx, pair in enumerate(pairs)}
                for fut in as_completed(fut_map):
                    results[fut_map[fut]] = fut.result()
            ordered = [r for r in results if r is not None]
        else:
            ordered = [_eval_one(idx, pair, group_name) for idx, pair in enumerate(pairs)]
        for r in ordered:
            total_calls += int(r["calls"])
            total_failures += int(r["failures"])
            parse_failures += int(r["parse_failures"])
            retries += int(r["retries"])
            out = str(r["outcome"])
            dist[out] += 1
            if r["decided"]:
                decided_n += 1
                if r["unanimous"]:
                    unanimous_n += 1
            spot = r.get("spot")
            if spot is not None and spot["label"] in spotcheck and len(spotcheck[spot["label"]]) < SPOTCHECK_MAX_PER_LABEL:
                spotcheck[spot["label"]].append(spot)
            rows_out.append({
                "pair_id": r["pair_id"],
                "group": r["group"],
                "outcome": out,
                "unanimous": bool(r["unanimous"]),
                "vote_labels": r.get("vote_labels", []),
            })
        return {
            "submitted": len(pairs),
            "denom": expected_denom,
            "dist": {k: int(v) for k, v in sorted(dist.items())},
            "decided": decided_n,
            "unanimous": unanimous_n,
            "unanimous_rate": round(unanimous_n / decided_n, 6) if decided_n else 0.0,
            "rows": rows_out,
        }

    author_res = _eval_group(author_pairs, "author")
    mismatch_res = _eval_group(mismatch_pairs, "mismatch")

    old_desc: Optional[Dict[str, Any]] = None
    if old_changed_pairs is not None:
        oc_res = _eval_group(old_changed_pairs, "old_changed_desc")
        old_desc = {
            "count": oc_res["submitted"],
            "dist": oc_res["dist"],
            "cd_count": oc_res["dist"].get("C", 0) + oc_res["dist"].get("D", 0),
            "descriptive_only": True,
        }

    author_ab = author_res["dist"].get("A", 0) + author_res["dist"].get("B", 0)
    mismatch_e = mismatch_res["dist"].get("E", 0)

    author_denom_ok = (len(author_pairs) == expected_denom)
    mismatch_denom_ok = (len(mismatch_pairs) == expected_denom)
    mismatch_c = int(mismatch_res["dist"].get("C", 0))
    author_passed = author_denom_ok and (author_ab >= min_pass)
    mismatch_passed = mismatch_denom_ok and (mismatch_e >= min_pass)
    passed = author_passed and mismatch_passed
    # Inbox #30 pre-registered fallback branch (only evaluated when dual-line does NOT pass; max 1 revision):
    c_only_eligible = (author_denom_ok and mismatch_denom_ok and author_passed and (not mismatch_passed) and (mismatch_c <= 5))
    if passed:
        fallback_decision = "dual_pass"
        allowed_keep_labels = ["C", "D"]
    elif c_only_eligible:
        fallback_decision = "c_only_fallback"
        allowed_keep_labels = ["C"]
    else:
        fallback_decision = "stop"
        allowed_keep_labels = []

    if passed:
        status = "T092_CALIB_PASS"
        rc = 0
    elif prompt_revision >= MAX_PROMPT_REVISIONS:
        status = "T092_CALIB_STOP_FAILED"
        rc = 1
    else:
        status = "T092_CALIB_FAIL_CAN_REVISE_ONCE"
        rc = 1

    # Write server-local spotcheck file (0600, never printed).
    spot_rows = [row for lb in SPOTCHECK_LABELS for row in spotcheck[lb]]
    spot_path = run_dir / "calib_spotcheck_server_only.jsonl"
    write_jsonl_0600(spot_path, spot_rows, allow_overwrite=allow_overwrite)

    # Save frozen calibration prompt snapshot (0600, server-local) so screening verifies identical prompt.
    from t092_homework_screen.t092_core import _atomic_write_bytes_0600

    prompt_snap_path = run_dir / "calib_prompt_frozen.txt"
    _atomic_write_bytes_0600(prompt_snap_path, prompt_template.encode("utf-8"), allow_overwrite=allow_overwrite)

    # Write calibration lock file (0600).
    lock_obj = {
        "passed": passed,
        "status": status,
        "is_mock": bool(is_mock),
        "is_smoke": bool(smoke),
        "prompt_version": prompt_version,
        "prompt_revision": prompt_revision,
        "prompt_snapshot_file": prompt_snap_path.name,
        "expected_denom": expected_denom,
        "min_pass": min_pass,
        "author_ab": author_ab,
        "author_passed": author_passed,
        "mismatch_e": mismatch_e,
        "mismatch_c": mismatch_c,
        "mismatch_passed": mismatch_passed,
        "fallback_decision": fallback_decision,
        "allowed_keep_labels": allowed_keep_labels,
        "prefilter_used": False,
    }
    write_json_0600(run_dir / "calib_lock.json", lock_obj, allow_overwrite=allow_overwrite)
    hist.append({"prompt_revision": prompt_revision, "prompt_version": prompt_version, "passed": passed, "status": status})
    write_json_0600(hist_path, hist, allow_overwrite=True)

    summary = {
        "status": status,
        "rc": rc,
        "calls": total_calls,
        "failures": total_failures,
        "parse_failures": parse_failures,
        "retries": retries,
        "prompt_version": prompt_version,
        "prompt_revision": prompt_revision,
        "calib_denom": expected_denom,
        "calib_min_pass": min_pass,
        "author_ab": author_ab,
        "author_dist": author_res["dist"],
        "author_unanimous_rate": author_res["unanimous_rate"],
        "author_passed": author_passed,
        "mismatch_e": mismatch_e,
        "mismatch_c": mismatch_c,
        "mismatch_dist": mismatch_res["dist"],
        "mismatch_unanimous_rate": mismatch_res["unanimous_rate"],
        "mismatch_passed": mismatch_passed,
        "calib_passed": passed,
        "fallback_decision": fallback_decision,
        "allowed_keep_labels": allowed_keep_labels,
        "spotcheck_counts": {lb: len(spotcheck[lb]) for lb in SPOTCHECK_LABELS},
        "old_changed_descriptive": old_desc,
    }
    assert_no_text_leak_in_summary(summary)
    write_json_0600(run_dir / "calib_summary.json", summary, allow_overwrite=allow_overwrite)
    return summary


def run_screening(
    *,
    split: str,
    records: Sequence[Mapping[str, Any]],
    judge: JudgeRunner,
    run_dir: Path,
    calib_lock_path: Path,
    prompt_template: str = JUDGE_PROMPT_V0,
    prompt_version: str = "v0",
    author_transfer_by_sid: Optional[Mapping[str, str]] = None,
    origin_map: Optional[Mapping[Tuple[str, str], str]] = None,
    exclude_sids: Optional[Set[str]] = None,
    t065_ref_sids: Optional[Set[str]] = None,
    solver_fn: Optional[Callable[[str], str]] = None,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    resume: bool = False,
    concurrency: int = 1,
    num_gpus: int = 0,
    max_wall_seconds: int = 3600,
    smoke: bool = False,
    is_mock: bool = False,
    allow_mock_calib: bool = False,
    allow_supplement_origin: bool = False,
    allow_c_only_fallback: bool = False,
    allow_relaxed_mismatch_70: bool = False,
    history_file: Optional[Path] = None,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """Screen train or dev self-built homework items against their worked example."""
    split_norm = str(split or "").strip().lower()
    if split_norm not in ("train", "dev"):
        raise SecurityBoundaryError(f"forbidden_or_invalid_split:{split_norm}")
    assert_not_test_path(run_dir)
    assert_not_test_path(calib_lock_path)
    assert_resource_limits(num_gpus=num_gpus, max_wall_seconds=max_wall_seconds, smoke=smoke)
    validate_prompt_template(prompt_template)
    if solver_fn is not None and int(concurrency) > 1 and not is_mock:
        raise SecurityBoundaryError("threaded_inline_solver_forbidden_use_batch_solve")

    if not calib_lock_path.exists():
        raise SecurityBoundaryError("calibration_lock_missing")
    calib_lock = json.loads(calib_lock_path.read_text(encoding="utf-8"))
    calib_dual_passed = bool(calib_lock.get("passed"))
    c_only_policy_active = False
    if calib_dual_passed:
        active_keep_labels: FrozenSet[str] = KEEP_LABELS
        keep_labels_policy = "CD_dual_pass"
    elif allow_relaxed_mismatch_70:
        # Inbox #31 (owner decision 2026-12-30): author MUST stay >= 85/94; mismatch relaxed 85 -> 70 (C+D if >=70, C-only if <70).
        _auth_ab = int(calib_lock.get("author_ab", -1))
        _min_p = int(calib_lock.get("min_pass", CALIB_MIN_PASS))
        _mis_e = int(calib_lock.get("mismatch_e", -1))
        if _auth_ab < _min_p:
            raise SecurityBoundaryError(f"relaxed_policy_author_below_85:auth_ab={_auth_ab},min_pass={_min_p}")
        if _mis_e >= 70:
            active_keep_labels = KEEP_LABELS
            keep_labels_policy = "CD_relaxed_mismatch_70"
        else:
            active_keep_labels = frozenset(("C",))
            keep_labels_policy = "C_only_mismatch_below_70"
            c_only_policy_active = True
    elif allow_c_only_fallback:
        # Inbox #30: verify STRICTLY from recorded numbers (never fake dual-line pass!)
        _auth_ab = int(calib_lock.get("author_ab", -1))
        _min_p = int(calib_lock.get("min_pass", CALIB_MIN_PASS))
        _mis_c = int(calib_lock.get("mismatch_c", 999))
        _fb = str(calib_lock.get("fallback_decision") or "")
        if _fb != "c_only_fallback" or _auth_ab < _min_p or _mis_c > 5:
            raise SecurityBoundaryError(f"c_only_fallback_not_authorized:fb={_fb},auth_ab={_auth_ab},mis_c={_mis_c}")
        active_keep_labels = frozenset(("C",))
        keep_labels_policy = "C_only_fallback"
        c_only_policy_active = True
    else:
        raise SecurityBoundaryError("calibration_not_passed")
    if not is_mock and not allow_mock_calib:
        if calib_lock.get("is_mock"):
            raise SecurityBoundaryError("calibration_mock_lock_refused")
        if calib_lock.get("is_smoke"):
            raise SecurityBoundaryError("calibration_smoke_lock_refused")
        if int(calib_lock.get("expected_denom", 0)) != CALIB_DENOM or int(calib_lock.get("min_pass", 0)) != CALIB_MIN_PASS:
            raise SecurityBoundaryError("calibration_formal_threshold_mismatch")
    if str(calib_lock.get("prompt_version")) != str(prompt_version):
        raise SecurityBoundaryError("calibration_prompt_version_mismatch")
    snap_name = calib_lock.get("prompt_snapshot_file")
    if snap_name:
        snap_path = calib_lock_path.parent / str(snap_name)
        if not snap_path.exists():
            raise SecurityBoundaryError("calibration_prompt_snapshot_missing")
        if snap_path.read_text(encoding="utf-8") != prompt_template:
            raise SecurityBoundaryError("calibration_prompt_text_mismatch")

    ckpt_path = run_dir / f"screen_{split_norm}_checkpoint.jsonl"
    meta_path = run_dir / f"screen_{split_norm}_meta.json"
    spot_path = run_dir / f"screen_{split_norm}_spotcheck_server_only.jsonl"
    done_by_key: Dict[str, Dict[str, Any]] = {}
    spotcheck: Dict[str, List[Dict[str, Any]]] = {lb: [] for lb in SPOTCHECK_LABELS}
    seen_spot_keys: Set[Tuple[str, str, str]] = set()
    run_batch_id = uuid.uuid4().hex[:16]
    run_meta = {
        "run_batch_id": run_batch_id,
        "split": split_norm,
        "prompt_version": str(prompt_version),
        "calib_passed": calib_dual_passed,
        "keep_labels_policy": keep_labels_policy,
        "allowed_keep_labels": sorted(active_keep_labels),
        "calib_denom": int(calib_lock.get("expected_denom", 0)),
        "calib_is_mock": bool(calib_lock.get("is_mock", False)),
        "is_mock": bool(is_mock),
    }
    if ckpt_path.exists():
        if not resume:
            raise FileExistsError(f"checkpoint_exists_without_resume:{ckpt_path}")
        if not meta_path.exists():
            raise SecurityBoundaryError("resume_meta_missing")
        old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for mk in ("split", "prompt_version", "keep_labels_policy", "calib_denom", "calib_is_mock", "is_mock"):
            if old_meta.get(mk) != run_meta.get(mk):
                raise SecurityBoundaryError(f"resume_meta_mismatch:{mk}")
        if old_meta.get("run_batch_id"):
            run_batch_id = str(old_meta["run_batch_id"])
            run_meta["run_batch_id"] = run_batch_id
        for row in read_jsonl(ckpt_path):
            key = str(row.get("item_key") or "")
            if key:
                done_by_key[key] = row
        # Preserve previously collected spot-check samples across resume!
        if spot_path.exists():
            for srow in read_jsonl(spot_path):
                lb = str(srow.get("label") or "")
                skey = (str(srow.get("split") or split_norm), str(srow.get("source_id") or ""), str(srow.get("variant_id") or ""))
                if lb in spotcheck and skey not in seen_spot_keys and len(spotcheck[lb]) < SPOTCHECK_MAX_PER_LABEL:
                    spotcheck[lb].append(srow)
                    seen_spot_keys.add(skey)
    else:
        write_json_0600(meta_path, run_meta, allow_overwrite=allow_overwrite)

    excl = set(exclude_sids or ())
    auth_map = author_transfer_by_sid or {}
    t_start = time.monotonic()

    total_calls = 0
    total_failures = 0
    parse_failures = 0
    retries = 0
    partial_budget = False

    outcome_counts: Counter = Counter()
    by_origin: Dict[str, Counter] = defaultdict(Counter)
    by_difficulty: Dict[str, Counter] = defaultdict(Counter)
    decided_count = 0
    unanimous_count = 0
    kept_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    kept_diff_by_sid: Dict[str, Set[str]] = defaultdict(set)
    eligible_sids: Set[str] = set()
    all_decisions: List[Dict[str, Any]] = []
    pending: List[Tuple[int, Mapping[str, Any], str]] = []

    for idx, rec in enumerate(records):
        sid = str(rec.get("source_id") or "").strip()
        vid = str(rec.get("variant_id") or "").strip()
        if not sid or not vid:
            raise SecurityBoundaryError(f"missing_source_or_variant_id_at_row:{idx}")
        item_key = f"{split_norm}|{sid}|{vid}"

        if item_key in done_by_key:
            d = dict(done_by_key[item_key])
            # Inbox #17: ALWAYS re-check current exclude_sids even when reusing checkpoint!
            if sid in excl:
                d["outcome"] = "excluded_overlap_sids"
                d["unanimous"] = False
            all_decisions.append(d)
            out = str(d["outcome"])
            orig = str(d["origin"])
            diff = str(d["difficulty"])
            outcome_counts[out] += 1
            by_origin[orig][out] += 1
            by_difficulty[diff][out] += 1
            total_calls += int(d.get("calls") or 0)
            total_failures += int(d.get("tech_failures") or 0)
            parse_failures += int(d.get("parse_failures") or 0)
            retries += int(d.get("retries") or 0)
            if out not in ("excluded_overlap_sids", "excluded_paper_transfer", "excluded_unverified_origin"):
                eligible_sids.add(sid)
            if out in LABELS:
                decided_count += 1
                if d.get("unanimous"):
                    unanimous_count += 1
            if out in KEEP_LABELS:
                kept_by_sid[sid].append({"variant_id": vid, "label": out, "difficulty": diff, "origin": orig})
                kept_diff_by_sid[sid].add(diff)
            continue
        pending.append((idx, rec, item_key))

    ckpt_lock = threading.Lock()

    def _process_pending(item: Tuple[int, Mapping[str, Any], str]) -> Dict[str, Any]:
        idx, rec, item_key = item
        sid = str(rec.get("source_id") or "")
        vid = str(rec.get("variant_id") or f"v{idx}")
        orig = classify_origin(rec, sid=sid, origin_map=origin_map)
        diff = difficulty_bucket(rec)
        hw_text = str(rec.get("homework") or "")
        ex_text = str(rec.get("example") or "")

        def _make_row(
            out: str,
            *,
            unanimous: bool = False,
            pre_hit: bool = False,
            vote_labels: Optional[List[Any]] = None,
            calls: int = 0,
            tech_failures: int = 0,
            p_fail: int = 0,
            n_retry: int = 0,
            spot: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            row = {
                "item_key": item_key,
                "split": split_norm,
                "source_id": sid,
                "variant_id": vid,
                "origin": orig,
                "difficulty": diff,
                "outcome": out,
                "unanimous": unanimous,
                "prefilter_hit": pre_hit,
                "vote_labels": vote_labels or [],
                "calls": calls,
                "tech_failures": tech_failures,
                "parse_failures": p_fail,
                "retries": n_retry,
            }
            with ckpt_lock:
                append_jsonl_0600(ckpt_path, row)
            return {"row": row, "spot": spot}

        # 1) Cross-split / Dev-500 exclusion
        if sid in excl:
            return _make_row("excluded_overlap_sids")

        # 2) Source isolation: strictly ONLY verified self_generated (or supplement_self_generated when explicitly enabled)
        allowed_orig = ("self_generated", "supplement_self_generated") if allow_supplement_origin else ("self_generated",)
        auth_text = auth_map.get(sid, "")
        if orig == "paper_transfer":
            return _make_row("excluded_paper_transfer")
        if orig not in allowed_orig:
            return _make_row("excluded_unverified_origin")
        if auth_text and check_author_overlap_3way(hw_text, auth_text)["any"]:
            return _make_row("excluded_paper_transfer")

        # 3) Digit-placeholder 5-gram Jaccard >= 0.8 prefilter
        pre = check_prefilter_similar(ex_text, hw_text)
        if pre["prefilter_hit"]:
            return _make_row("prefilter_dropped", pre_hit=True)

        # 4) Solution completeness check (supplement solve if missing; short-circuit on example)
        ex_st, ex_sol, sc1, sf1 = _resolve_solution(
            str(rec.get("example_solution") or ""),
            ex_text,
            rec.get("example_answer"),
            solver_fn,
            verify_fn,
        )
        if ex_st != "ok":
            return _make_row(ex_st, calls=sc1, tech_failures=sf1)
        hw_st, hw_sol, sc2, sf2 = _resolve_solution(
            str(rec.get("homework_solution") or ""),
            hw_text,
            rec.get("homework_answer"),
            solver_fn,
            verify_fn,
        )
        if hw_st != "ok":
            return _make_row(hw_st, calls=sc1 + sc2, tech_failures=sf1 + sf2)

        # 5) Blinded 3-vote Qwen4 judge
        prompt = build_judge_prompt(
            example=ex_text,
            example_solution=ex_sol,
            homework=hw_text,
            homework_solution=hw_sol,
            prompt_template=prompt_template,
        )
        res = judge.judge_pair(prompt, base_seed=100 + idx * 17)
        c_tot = sc1 + sc2 + int(res["calls"])
        f_tot = sf1 + sf2 + int(res["tech_failures"])
        pf_tot = int(res["parse_failures"])
        rt_tot = int(res["retries"])

        label = res.get("final_label")
        if label in LABELS:
            spot = None
            if label in spotcheck:
                spot = {
                    "split": split_norm,
                    "source_id": sid,
                    "variant_id": vid,
                    "label": label,
                    "example": ex_text,
                    "example_solution": ex_sol,
                    "homework": hw_text,
                    "homework_solution": hw_sol,
                    "vote_labels": res["vote_labels"],
                }
            return _make_row(
                label,
                unanimous=bool(res.get("unanimous")),
                vote_labels=res["vote_labels"],
                calls=c_tot,
                tech_failures=f_tot,
                p_fail=pf_tot,
                n_retry=rt_tot,
                spot=spot,
            )
        st = str(res.get("status") or "no_majority")
        out_bucket = "failed" if st == "failed" else "no_majority"
        return _make_row(
            out_bucket,
            vote_labels=res["vote_labels"],
            calls=c_tot,
            tech_failures=f_tot,
            p_fail=pf_tot,
            n_retry=rt_tot,
        )

    def _consume_result(res_obj: Dict[str, Any]) -> None:
        nonlocal total_calls, total_failures, parse_failures, retries, decided_count, unanimous_count
        d = res_obj["row"]
        all_decisions.append(d)
        out = str(d["outcome"])
        orig = str(d["origin"])
        diff = str(d["difficulty"])
        sid = str(d["source_id"])
        vid = str(d["variant_id"])
        outcome_counts[out] += 1
        by_origin[orig][out] += 1
        by_difficulty[diff][out] += 1
        total_calls += int(d["calls"])
        total_failures += int(d["tech_failures"])
        parse_failures += int(d["parse_failures"])
        retries += int(d["retries"])
        if out not in ("excluded_overlap_sids", "excluded_paper_transfer", "excluded_unverified_origin"):
            eligible_sids.add(sid)
        if out in LABELS:
            decided_count += 1
            if d.get("unanimous"):
                unanimous_count += 1
        if out in KEEP_LABELS:
            kept_by_sid[sid].append({"variant_id": vid, "label": out, "difficulty": diff, "origin": orig})
            kept_diff_by_sid[sid].add(diff)
        spot = res_obj.get("spot")
        if spot is not None:
            lb = str(spot["label"])
            skey = (str(spot["split"]), str(spot["source_id"]), str(spot["variant_id"]))
            if lb in spotcheck and skey not in seen_spot_keys and len(spotcheck[lb]) < SPOTCHECK_MAX_PER_LABEL:
                spotcheck[lb].append(spot)
                seen_spot_keys.add(skey)

    workers = max(1, int(concurrency))
    if workers > 1 and len(pending) > 1:
        # Submit in bounded waves so wall-clock timeout stops cleanly with checkpoints.
        wave_size = workers * 2
        for start in range(0, len(pending), wave_size):
            if (time.monotonic() - t_start) > max_wall_seconds:
                partial_budget = True
                break
            wave = pending[start : start + wave_size]
            wave_results: List[Optional[Dict[str, Any]]] = [None] * len(wave)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {ex.submit(_process_pending, item): wi for wi, item in enumerate(wave)}
                for fut in as_completed(fut_map):
                    wave_results[fut_map[fut]] = fut.result()
            for ro in wave_results:
                if ro is not None:
                    _consume_result(ro)
    else:
        for item in pending:
            if (time.monotonic() - t_start) > max_wall_seconds:
                partial_budget = True
                break
            _consume_result(_process_pending(item))

    # Reconciliation invariant
    reconcile_keys = (
        "prefilter_dropped",
        "missing_sol_dropped",
        "answer_only_dropped",
        "A",
        "B",
        "C",
        "D",
        "E",
        "no_majority",
        "failed",
        "excluded_paper_transfer",
        "excluded_unverified_origin",
        "excluded_overlap_sids",
        "duplicate_homework_dropped",
    )
    reconciled_sum = sum(int(outcome_counts.get(k, 0)) for k in reconcile_keys)
    processed_count = len(all_decisions)
    if reconciled_sum != processed_count:
        raise RuntimeError(f"reconcile_mismatch:{reconciled_sum}!={processed_count}")

    # Per-problem remaining C/D histogram deduplicated by row index (so 1st kept, 2nd dropped!)
    hw_text_by_key: Dict[Tuple[str, str], str] = {}
    for rec in records:
        rsid = str(rec.get("source_id") or "").strip()
        rvid = str(rec.get("variant_id") or "").strip()
        if rsid and rvid and (rsid, rvid) not in hw_text_by_key:
            hw_text_by_key[(rsid, rvid)] = normalize_t023_text(str(rec.get("homework") or ""))

    dedup_kept_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    dedup_diff_by_sid: Dict[str, Set[str]] = defaultdict(set)
    dedup_info_by_row: Dict[int, Dict[str, str]] = {}
    seen_vids_by_sid: Dict[str, Set[str]] = defaultdict(set)
    seen_norms_by_sid: Dict[str, Dict[str, str]] = defaultdict(dict)
    dedup_dup_count = 0
    kept_c_dedup = 0
    kept_d_dedup = 0

    for row_i, d in enumerate(all_decisions):
        out = str(d.get("outcome") or "")
        if out == "D" and c_only_policy_active:
            dedup_info_by_row[row_i] = {"dedup_status": "excluded_d_c_only_policy", "duplicate_reason": "c_only_fallback_policy", "duplicate_of": ""}
            continue
        if out not in active_keep_labels:
            continue
        sid = str(d.get("source_id") or "").strip()
        vid = str(d.get("variant_id") or "").strip()
        orig = str(d.get("origin") or "")
        diff = str(d.get("difficulty") or "")
        norm_hw = hw_text_by_key.get((sid, vid), "")
        if vid in seen_vids_by_sid[sid]:
            dedup_dup_count += 1
            dedup_info_by_row[row_i] = {"dedup_status": "duplicate_dropped", "duplicate_reason": "duplicate_variant_id", "duplicate_of": vid}
            continue
        if norm_hw and norm_hw in seen_norms_by_sid[sid]:
            dedup_dup_count += 1
            dedup_info_by_row[row_i] = {"dedup_status": "duplicate_dropped", "duplicate_reason": "duplicate_normalized_text", "duplicate_of": seen_norms_by_sid[sid][norm_hw]}
            continue
        seen_vids_by_sid[sid].add(vid)
        if norm_hw:
            seen_norms_by_sid[sid][norm_hw] = vid
        dedup_info_by_row[row_i] = {"dedup_status": "kept", "duplicate_reason": "", "duplicate_of": ""}
        dedup_kept_by_sid[sid].append({"variant_id": vid, "label": out, "difficulty": diff, "origin": orig})
        dedup_diff_by_sid[sid].add(diff)
        if out == "C":
            kept_c_dedup += 1
        elif out == "D":
            kept_d_dedup += 1
    kept_by_sid = dedup_kept_by_sid
    kept_diff_by_sid = dedup_diff_by_sid

    rem_hist: Counter = Counter()
    for sid in eligible_sids:
        rem_hist[len(kept_by_sid.get(sid, []))] += 1

    # Allocation & GRPO tier completeness
    t065_set = set(t065_ref_sids or ())
    if split_norm == "train":
        ge2_sids = sorted(sid for sid, items in kept_by_sid.items() if len(items) >= 2)
        ge2_t065_inter = sorted(sid for sid in ge2_sids if sid in t065_set)
        grpo_all3 = sum(
            1 for sid in eligible_sids if {"easy", "medium", "hard"}.issubset(kept_diff_by_sid.get(sid, set()))
        )
        allocation = {
            "qualified_ge2_problems": len(ge2_sids),
            "qualified_ge2_t065_intersection": len(ge2_t065_inter),
            "target_problems": TRAIN_TARGET_PROBLEMS,
            "min_problems": TRAIN_MIN_PROBLEMS,
            "need_supplement_gen": len(ge2_sids) < TRAIN_MIN_PROBLEMS,
            "grpo_all_3_tiers_problems": grpo_all3,
        }
    else:
        ge1_sids = sorted(sid for sid, items in kept_by_sid.items() if len(items) >= 1)
        allocation = {
            "qualified_ge1_problems": len(ge1_sids),
            "min_problems": DEV_MIN_PROBLEMS,
            "need_dev500_supplement": len(ge1_sids) < DEV_MIN_PROBLEMS,
        }

    # Save server-local per-item ledger (Inbox #15 & #18: same run_batch_id, row-indexed dedup status)
    ledger_rows: List[Dict[str, Any]] = []
    for row_i, d in enumerate(all_decisions):
        lsid = str(d.get("source_id") or "")
        lvid = str(d.get("variant_id") or "")
        lout = str(d.get("outcome") or "")
        dinfo = dedup_info_by_row.get(row_i, {"dedup_status": "na", "duplicate_reason": "", "duplicate_of": ""})
        excl_reason = lout if lout in ("excluded_paper_transfer", "excluded_unverified_origin", "excluded_overlap_sids") else ""
        ledger_rows.append(
            {
                "run_batch_id": run_batch_id,
                "split": split_norm,
                "source_id": lsid,
                "variant_id": lvid,
                "origin": str(d.get("origin") or ""),
                "difficulty": str(d.get("difficulty") or ""),
                "outcome": lout,
                "unanimous": bool(d.get("unanimous", False)),
                "prefilter_hit": bool(d.get("prefilter_hit", False)),
                "vote_labels": list(d.get("vote_labels") or []),
                "dedup_status": dinfo["dedup_status"],
                "duplicate_reason": dinfo["duplicate_reason"],
                "duplicate_of": dinfo["duplicate_of"],
                "exclusion_reason": excl_reason,
            }
        )
    write_jsonl_0600(
        run_dir / f"screen_{split_norm}_per_item_ledger.jsonl",
        ledger_rows,
        allow_overwrite=True if resume else allow_overwrite,
    )

    # Save server-local manifest (IDs + labels + difficulty + origin + run_batch_id; no raw text) and spotcheck (0600)
    manifest_rows = [
        {"run_batch_id": run_batch_id, "split": split_norm, "source_id": sid, "qualified": kept_by_sid[sid]}
        for sid in sorted(kept_by_sid)
    ]
    write_jsonl_0600(
        run_dir / f"screen_{split_norm}_manifest.jsonl",
        manifest_rows,
        allow_overwrite=True if resume else allow_overwrite,
    )
    spot_rows = [row for lb in SPOTCHECK_LABELS for row in spotcheck[lb]]
    write_jsonl_0600(
        run_dir / f"screen_{split_norm}_spotcheck_server_only.jsonl",
        spot_rows,
        allow_overwrite=True if resume else allow_overwrite,
    )

    status = f"T092_SCREEN_{split_norm.upper()}_PARTIAL_BUDGET" if partial_budget else f"T092_SCREEN_{split_norm.upper()}_DONE"
    rc = 2 if partial_budget else 0

    summary = {
        "status": status,
        "rc": rc,
        "calls": total_calls,
        "failures": total_failures,
        "parse_failures": parse_failures,
        "retries": retries,
        "calib_dual_passed": calib_dual_passed,
        "keep_labels_policy": keep_labels_policy,
        "allowed_keep_labels": sorted(active_keep_labels),
        "run_batch_id": run_batch_id,
        "split": split_norm,
        "partial": partial_budget,
        "total_records": len(records),
        "processed_records": processed_count,
        "reconciled_sum": reconciled_sum,
        "reconcile_ok": (reconciled_sum == processed_count),
        "duplicate_kept_deduped": dedup_dup_count,
        "outcomes": {k: int(outcome_counts.get(k, 0)) for k in reconcile_keys},
        "kept_c": int(outcome_counts.get("C", 0)),
        "kept_d": int(outcome_counts.get("D", 0)),
        "kept_total_cd": int(outcome_counts.get("C", 0) + outcome_counts.get("D", 0)),
        "kept_c_dedup": kept_c_dedup,
        "kept_d_dedup": kept_d_dedup,
        "kept_total_cd_dedup": kept_c_dedup + kept_d_dedup,
        "unanimous_rate": round(unanimous_count / decided_count, 6) if decided_count else 0.0,
        "by_origin": {k: {ok: int(ov) for ok, ov in sorted(v.items())} for k, v in sorted(by_origin.items())},
        "by_difficulty": {k: {ok: int(ov) for ok, ov in sorted(v.items())} for k, v in sorted(by_difficulty.items())},
        "remaining_per_problem_hist": {str(k): int(v) for k, v in sorted(rem_hist.items())},
        "allocation": allocation,
        "spotcheck_counts": {lb: len(spotcheck[lb]) for lb in SPOTCHECK_LABELS},
    }
    assert_no_text_leak_in_summary(summary)
    write_json_0600(
        run_dir / f"screen_{split_norm}_summary.json",
        summary,
        allow_overwrite=True if resume else allow_overwrite,
    )
    return summary


def assert_test_tag_gate(
    *,
    freeze_manifest_path: Optional[Path],
    dual_review_approved: bool,
    owner_approved_test_tag: bool,
) -> Dict[str, Any]:
    """Hard gate: test-set similarity tagging is blocked until freeze + dual review + owner approval."""
    if not freeze_manifest_path or not freeze_manifest_path.exists():
        raise SecurityBoundaryError("T092_TEST_ACCESS_BLOCKED:missing_freeze_manifest")
    if not dual_review_approved:
        raise SecurityBoundaryError("T092_TEST_ACCESS_BLOCKED:dual_review_not_approved")
    if not owner_approved_test_tag:
        raise SecurityBoundaryError("T092_TEST_ACCESS_BLOCKED:owner_approval_missing")
    freeze = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    if not freeze.get("frozen") or not freeze.get("calib_passed"):
        raise SecurityBoundaryError("T092_TEST_ACCESS_BLOCKED:rules_not_frozen")
    return {"gate": "open", "prompt_version": str(freeze.get("prompt_version") or "")}


def export_j002_manifest(
    *,
    split: str,
    screen_manifest_path: Path,
    screen_summary_path: Optional[Path] = None,
    screen_ledger_path: Optional[Path] = None,
    records: Sequence[Mapping[str, Any]],
    out_jsonl_path: Path,
    t065_ref_map: Optional[Mapping[str, str]] = None,
    origin_map: Optional[Mapping[Tuple[str, str], str]] = None,
    exclude_sids: Optional[Set[str]] = None,
    enforce_min_threshold: bool = True,
    allow_supplement_origin: bool = False,
    max_problems: Optional[int] = None,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """Export server-local 0600 JSONL matching J-002 (t093_error_explanation) exact contract.

    Strictly validates (Inbox #18 & #23):
    - Full reconciled screen summary (`partial is False`, `reconcile_ok is True`,
      `processed_records == total_records`, `failures == 0`, non-empty `run_batch_id`).
    - Non-empty matching `run_batch_id` on EVERY manifest row (and ledger row if provided).
    - First-row canonical indexing on `(source_id, variant_id)` matching `run_screening`,
      raising `SecurityBoundaryError` on conflicting text/answer/origin for the same key.
    - Explicit verified origin & zero overlap with `exclude_sids`.
    - Non-empty homework `answer` (matching J-002 `manifest.py:45-56`).
    - Distinct homework IDs AND distinct normalized homework texts before counting >=2 / >=1.
    - Train >= 100 / Dev >= 50 minimum problem gate when `enforce_min_threshold=True`.
    """
    split_norm = str(split or "").strip().lower()
    if split_norm not in ("train", "dev"):
        raise SecurityBoundaryError(f"forbidden_or_invalid_j002_split:{split_norm}")
    assert_not_test_path(screen_manifest_path)
    assert_not_test_path(out_jsonl_path)

    if screen_summary_path is None:
        raise SecurityBoundaryError("j002_export_requires_screen_summary")
    assert_not_test_path(screen_summary_path)
    if not screen_summary_path.exists():
        raise FileNotFoundError(f"screen_summary_missing:{screen_summary_path}")
    scr_sum = json.loads(screen_summary_path.read_text(encoding="utf-8"))
    if str(scr_sum.get("split") or "").lower() != split_norm:
        raise SecurityBoundaryError("j002_summary_split_mismatch")
    if scr_sum.get("partial") is not False:
        raise SecurityBoundaryError("j002_export_refuses_partial_screening")
    if scr_sum.get("reconcile_ok") is not True:
        raise SecurityBoundaryError("j002_export_refuses_unreconciled_screening")
    if int(scr_sum.get("processed_records", -1)) != int(scr_sum.get("total_records", -2)):
        raise SecurityBoundaryError("j002_export_refuses_incomplete_screening")
    if int(scr_sum.get("failures", 1)) != 0:
        raise SecurityBoundaryError("j002_export_refuses_failed_screening")

    expected_batch_id = str(scr_sum.get("run_batch_id") or "").strip()
    if not expected_batch_id:
        raise SecurityBoundaryError("j002_missing_summary_run_batch_id")
    exp_policy = str(scr_sum.get("keep_labels_policy") or "CD_dual_pass")
    if exp_policy in ("C_only_fallback", "C_only_mismatch_below_70") or list(scr_sum.get("allowed_keep_labels") or []) == ["C"]:
        export_keep_labels: FrozenSet[str] = frozenset(("C",))
    else:
        export_keep_labels = KEEP_LABELS

    ledger_kept_origin: Optional[Dict[Tuple[str, str], Tuple[str, str]]] = None
    if screen_ledger_path is not None:
        assert_not_test_path(screen_ledger_path)
        if not screen_ledger_path.exists():
            raise FileNotFoundError(f"screen_ledger_missing:{screen_ledger_path}")
        ledger_kept_origin = {}
        for lrow in read_jsonl(screen_ledger_path):
            lbid = str(lrow.get("run_batch_id") or "").strip()
            if not lbid or lbid != expected_batch_id:
                raise SecurityBoundaryError(f"j002_ledger_batch_id_mismatch:{lbid}!={expected_batch_id}")
            if str(lrow.get("outcome") or "") in KEEP_LABELS and str(lrow.get("dedup_status") or "") == "kept":
                lout_chk = str(lrow.get("outcome") or "")
                if lout_chk not in export_keep_labels:
                    raise SecurityBoundaryError(f"j002_c_only_policy_forbids_label_{lout_chk}")
                lsid = str(lrow.get("source_id") or "").strip()
                lvid = str(lrow.get("variant_id") or "").strip()
                if (lsid, lvid) in ledger_kept_origin:
                    raise SecurityBoundaryError(f"j002_ledger_duplicate_kept_key:{lsid}|{lvid}")
                ledger_kept_origin[(lsid, lvid)] = (lout_chk, str(lrow.get("origin") or ""))

    excl = set(exclude_sids or ())
    min_hw = 2 if split_norm == "train" else 1
    by_key: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    for rec in records:
        sid = str(rec.get("source_id") or "").strip()
        vid = str(rec.get("variant_id") or "").strip()
        if not sid or not vid:
            continue
        key = (sid, vid)
        if key not in by_key:
            by_key[key] = rec
        else:
            prev = by_key[key]
            prev_norm = normalize_t023_text(str(prev.get("homework") or ""))
            curr_norm = normalize_t023_text(str(rec.get("homework") or ""))
            prev_ans = "" if prev.get("homework_answer") is None else str(prev.get("homework_answer")).strip()
            curr_ans = "" if rec.get("homework_answer") is None else str(rec.get("homework_answer")).strip()
            prev_orig = classify_origin(prev, sid=sid, origin_map=origin_map)
            curr_orig = classify_origin(rec, sid=sid, origin_map=origin_map)
            if prev_norm != curr_norm or prev_ans != curr_ans or prev_orig != curr_orig:
                raise SecurityBoundaryError(f"j002_conflicting_duplicate_key_record:{sid}|{vid}")

    ref_map = t065_ref_map or {}
    exported: List[Dict[str, Any]] = []
    skipped_insufficient_hw = 0
    skipped_missing_source = 0
    skipped_empty_hw_answer = 0
    skipped_unverified_origin = 0
    skipped_excluded_sid = 0
    seen_export_sids: Set[str] = set()
    seen_manifest_kept_keys: Set[Tuple[str, str]] = set()
    excluded_ledger_sids: Set[str] = set()
    export_audit_rows: List[Dict[str, Any]] = []

    for entry in read_jsonl(screen_manifest_path):
        sid = str(entry.get("source_id") or "").strip()
        if not sid:
            continue
        entry_bid = str(entry.get("run_batch_id") or "").strip()
        if not entry_bid or entry_bid != expected_batch_id:
            raise SecurityBoundaryError(f"j002_batch_id_mismatch:{entry_bid}!={expected_batch_id}")
        if sid in seen_export_sids:
            raise SecurityBoundaryError(f"j002_duplicate_source_id_row:{sid}")
        seen_export_sids.add(sid)
        if sid in excl:
            skipped_excluded_sid += 1
            excluded_ledger_sids.add(sid)
            export_audit_rows.append({"split": split_norm, "source_id": sid, "variant_id": "", "action": "skipped_excluded_sid"})
            continue
        entry_split = str(entry.get("split") or "").strip().lower()
        if entry_split and entry_split != split_norm:
            raise SecurityBoundaryError(f"j002_manifest_split_mismatch:{entry_split}!={split_norm}")
        assert_not_test_path(sid)
        qualified = list(entry.get("qualified") or [])
        homeworks: List[Dict[str, Any]] = []
        seen_hw_ids: Set[str] = set()
        seen_hw_texts: Dict[str, str] = {}
        source_problem = ""
        source_answer = ""
        for q in qualified:
            vid = str(q.get("variant_id") or "").strip()
            label = str(q.get("label") or "").strip().upper()
            if label in KEEP_LABELS and label not in export_keep_labels:
                raise SecurityBoundaryError(f"j002_c_only_policy_forbids_manifest_label_{label}")
            if label not in export_keep_labels or not vid or vid in seen_hw_ids:
                continue
            rec = by_key.get((sid, vid))
            if rec is None:
                continue
            allowed_orig = ("self_generated", "supplement_self_generated") if allow_supplement_origin else ("self_generated",)
            rec_orig = classify_origin(rec, sid=sid, origin_map=origin_map)
            if ledger_kept_origin is not None:
                l_info = ledger_kept_origin.get((sid, vid))
                if l_info is None:
                    raise SecurityBoundaryError(f"j002_manifest_key_not_kept_in_ledger:{sid}|{vid}")
                if l_info[0] != label or l_info[1] != rec_orig:
                    raise SecurityBoundaryError(f"j002_manifest_ledger_mismatch:{sid}|{vid}")
                seen_manifest_kept_keys.add((sid, vid))
            if rec_orig not in allowed_orig:
                skipped_unverified_origin += 1
                export_audit_rows.append({"split": split_norm, "source_id": sid, "variant_id": vid, "action": "skipped_unverified_origin"})
                continue
            hw_text = str(rec.get("homework") or "").strip()
            hw_norm = normalize_t023_text(hw_text)
            if not hw_norm:
                export_audit_rows.append({"split": split_norm, "source_id": sid, "variant_id": vid, "action": "empty_hw_text"})
                continue
            if hw_norm in seen_hw_texts:
                export_audit_rows.append({"split": split_norm, "source_id": sid, "variant_id": vid, "action": "duplicate_normalized_text", "duplicate_of": seen_hw_texts[hw_norm]})
                continue
            hw_ans = "" if rec.get("homework_answer") is None else str(rec.get("homework_answer")).strip()
            if not hw_ans:
                skipped_empty_hw_answer += 1
                export_audit_rows.append({"split": split_norm, "source_id": sid, "variant_id": vid, "action": "skipped_empty_hw_answer"})
                continue
            if not source_problem:
                source_problem = str(rec.get("example") or "").strip()
            if not source_answer and rec.get("example_answer") is not None:
                source_answer = str(rec.get("example_answer")).strip()
            hw_item: Dict[str, Any] = {
                "homework_id": vid,
                "problem": hw_text,
                "answer": hw_ans,
                "grade_label": label,
                "source_type": "self_built",
                "origin": rec_orig,
            }
            hw_sol = str(rec.get("homework_solution") or "").strip()
            if hw_sol:
                hw_item["solution"] = hw_sol
            diff = str(q.get("difficulty") or difficulty_bucket(rec))
            if diff in ("easy", "medium", "hard"):
                hw_item["difficulty"] = diff
            homeworks.append(hw_item)
            seen_hw_ids.add(vid)
            seen_hw_texts[hw_norm] = vid

        if len(homeworks) < min_hw:
            skipped_insufficient_hw += 1
            continue
        if not source_problem or not source_answer:
            skipped_missing_source += 1
            continue

        row: Dict[str, Any] = {
            "source_id": sid,
            "split": split_norm,
            "source_problem": source_problem,
            "source_answer": source_answer,
            "homeworks": homeworks,
        }
        ref_val = str(ref_map.get(sid) or "").strip()
        if ref_val and not is_answer_only_solution(ref_val, source_answer):
            row["ref_solution"] = ref_val
            row["ref_solution_verified"] = True
            row["ref_solution_source"] = "t065_reused"
        exported.append(row)

    # Inbox #27: Reverse-check ALL kept ledger keys (excluding explicitly excluded sids) appeared in manifest before cap!
    if ledger_kept_origin is not None:
        expected_kept = {k for k in ledger_kept_origin if k[0] not in excl}
        missing_in_manifest = expected_kept - seen_manifest_kept_keys
        if missing_in_manifest:
            raise SecurityBoundaryError(f"j002_ledger_kept_missing_in_manifest:{len(missing_in_manifest)}")

    total_qualified_before_cap = len(exported)
    capped_out = 0
    if max_problems is not None and int(max_problems) > 0 and len(exported) > int(max_problems):
        # Deterministic cap (prioritize problems that already have reused t065 verified reference solutions first!)
        exported.sort(key=lambda r: (0 if r.get("ref_solution_source") == "t065_reused" else 1, str(r.get("source_id") or "")))
        capped_out = len(exported) - int(max_problems)
        exported = exported[: int(max_problems)]

    min_problems = TRAIN_MIN_PROBLEMS if split_norm == "train" else DEV_MIN_PROBLEMS
    below_min = len(exported) < min_problems
    extra_counts = {
        "total_qualified_before_cap": total_qualified_before_cap,
        "capped_out_over_max": capped_out,
        "skipped_insufficient_hw": skipped_insufficient_hw,
        "skipped_missing_source": skipped_missing_source,
        "skipped_empty_hw_answer": skipped_empty_hw_answer,
        "skipped_unverified_origin": skipped_unverified_origin,
        "skipped_excluded_sid": skipped_excluded_sid,
    }
    audit_path = out_jsonl_path.parent / f"j002_{split_norm}_export_audit_server_only.jsonl"
    write_jsonl_0600(audit_path, export_audit_rows, allow_overwrite=True)

    if below_min and enforce_min_threshold:
        summary = {
            "status": "T092_EXPORT_J002_BELOW_MIN_NEED_SUPPLEMENT",
            "rc": 2,
            "calls": 0,
            "failures": 0,
            "split": split_norm,
            "exported_problems": len(exported),
            "min_required_problems": min_problems,
            "exported_with_t065_ref": sum(1 for r in exported if r.get("ref_solution_source") == "t065_reused"),
            **extra_counts,
            "manifest_written": False,
        }
        assert_no_text_leak_in_summary(summary)
        return summary

    written = write_jsonl_0600(out_jsonl_path, exported, allow_overwrite=allow_overwrite)
    summary = {
        "status": "T092_EXPORT_J002_OK",
        "rc": 0,
        "calls": 0,
        "failures": 0,
        "split": split_norm,
        "exported_problems": written,
        "min_required_problems": min_problems,
        "exported_with_t065_ref": sum(1 for r in exported if r.get("ref_solution_source") == "t065_reused"),
        **extra_counts,
        "manifest_written": True,
    }
    assert_no_text_leak_in_summary(summary)
    return summary
