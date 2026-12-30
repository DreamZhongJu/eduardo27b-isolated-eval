"""Standalone backup filler v3 for J-001 (Inbox #74 / Review line 209; does NOT modify b8cddd3 v2!).

Upgrades over `t092_fill_single84_v2.py` (`b8cddd3`):
1. Pre-request full-round closure check for `clean_done`: verifies ALL draft keys, ALL candidate keys,
   ALL 3 vote slots (exact seed), frozen slot-2 locks, and hard-asserts zero pending drafts/solves/votes
   BEFORE any request is sent.
2. Pre-judge replay conflict guard: ANY replay status change, solution change, or ticket-on-nonverified
   conflict against `prior_ver_ledger` raises `SecurityBoundaryError` BEFORE any `judge_fn` call.
3. Round-2 provenance preservation: persists `round_2_provenance.json` (`0600`) and snapshots Round-2
   evidence files even when a batch stops early while replaying Round 1; missing `round_2` dir when
   prior evidence says Round 2 ever started fails closed (NEVER assumes "not started").
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from t092_homework_screen.t092_core import (
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    KEEP_LABELS,
    LABELS,
    MAX_PARSE_RETRIES_PER_VOTE,
    MAX_TOKENS,
    VOTES_PER_PAIR,
    SecurityBoundaryError,
    aggregate_votes,
    append_jsonl_0600,
    assert_no_score_keys_in_judge_payload,
    assert_no_text_leak_in_summary,
    assert_not_test_path,
    build_judge_prompt,
    check_prefilter_similar,
    format_machine_summary,
    normalize_t023_text,
    parse_judge_vote,
    read_jsonl,
    write_json_0600,
    write_jsonl_0600,
)
from t092_homework_screen.t092_fill_single84 import (
    EXPECTED_EXISTING_TWO_COUNT,
    EXPECTED_SINGLE_COUNT,
    EXPECTED_SOURCE_BATCH_ID,
    HARD_MAX_TOTAL_PAIRED,
    MAX_FILL_ROUNDS,
    TARGET_TOTAL_PAIRED,
    VLLM27BChatClient,
    _plan_round_drafts,
    _render_round_markdown,
)
from t092_homework_screen.t092_screen_new235 import (
    FatalEndpointError,
    QWEN4_STOP_TOKENS,
    VLLMCompletionsClient,
    _discover_served_model,
    _load_id_union,
    _verify_and_load_locked_prompt,
)
from t092_homework_screen.t092_skill_chain_v2 import (
    SKILL_CHAIN_V2_NAME,
    assert_main_exam_distinct_chains,
    parse_chain_v2_output,
    validate_and_verify_chain_v2_item,
)
from t092_homework_screen.t092_skill_v2 import (
    SKILL_NAME as SKILL_V1_NAME,
    build_independent_solve_prompt,
    parse_skill_v2_output,
    validate_and_verify_skill_v2_draft,
)

HARD_MAX_BATCH_WALL_S = 10800
DEFAULT_BATCH_WALL_S = 9000
DEFAULT_SAFETY_RESERVE_S = 900
MAX_GEN_CONCURRENCY = 32
_TECH_REASON_PREFIXES = ("fatal_endpoint:", "tech_failure:")

_DETERMINISTIC_DRAFT_TERMINALS = frozenset((
    "not_generated",
    "draft_unparsed",
    "not_constructible",
    "draft_bad_status",
    "draft_missing_prob_or_ans",
    "draft_missing_where_copying_fails",
))
_DETERMINISTIC_FIXED_REJECT_TERMINALS = frozenset((
    "rejected_empty_problem",
    "rejected_exact_copy_example",
    "rejected_prefilter_copy_example",
    "rejected_duplicate_main_exam_or_dev_or_existing",
    "rejected_near_copy_main_exam_or_dev_or_existing",
))
_CROSS_ITEM_REJECT_TERMINALS = frozenset((
    "rejected_duplicate_existing_or_dev_or_main_exam",
    "rejected_near_copy_existing_or_dev_or_main_exam",
    "rejected_duplicate_cross_chain_or_existing",
    "rejected_near_copy_cross_chain_or_existing",
))
_LEGIT_SOLVER_TERMINALS_NO_BODY = frozenset((
    "verify_unverified",
    "verify_parse_empty",
    "verify_answer_only",
    "verify_missing_known_answer",
))
_TECH_FAIL_STATUSES = frozenset((
    "draft_tech_failed",
    "solver_failed",
    "verify_verifier_error",
))
_KNOWN_VERIFY_STATUSES = (
    frozenset(("verified_ready_for_judge", "solver_pending_budget"))
    | _DETERMINISTIC_DRAFT_TERMINALS
    | _DETERMINISTIC_FIXED_REJECT_TERMINALS
    | _CROSS_ITEM_REJECT_TERMINALS
    | _LEGIT_SOLVER_TERMINALS_NO_BODY
    | _TECH_FAIL_STATUSES
)

_PROGRESS_RE = re.compile(
    r"^PROGRESS_(?:STAGE|V2)\s+round=(\d+)\s+stage=(draft|verify_http|solve|verify|judge|judge_wave)\s+(?:done|end)=(\d+)/(\d+)"
)


def _is_tech_ticket(t: Mapping[str, Any]) -> bool:
    rsn = str(t.get("reason") or "")
    return any(rsn.startswith(p) for p in _TECH_REASON_PREFIXES)


def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _parse_prior_round_proof(
    *,
    prior_run_dir: Path,
    prior_log_path: Optional[Path],
    round_idx: int,
    expected_batch_id: str,
    require_r2_if_started: bool = False,
) -> Dict[str, Any]:
    """Verify positive 4-way proof; fail closed if Round 2 evidence vanished after ever starting."""
    rdir = prior_run_dir / f"round_{round_idx}"
    diag_p = rdir / f"fill_r{round_idx}_diag_summary.json"
    done_p = rdir / f"fill_r{round_idx}_summary.json"

    if not rdir.exists():
        if round_idx > 1 and not require_r2_if_started:
            return {"proof_kind": "not_started", "last_stage": "", "last_done": 0, "last_total": 0, "stage_last_done": {}, "summary": {}}
        if round_idx > 1 and require_r2_if_started:
            raise SecurityBoundaryError("indeterminate_prior_round:round_2_evidence_missing_cannot_assume_not_started")
        raise SecurityBoundaryError(f"indeterminate_prior_round:missing_round_dir:{rdir}")

    if done_p.exists():
        summ = json.loads(done_p.read_text(encoding="utf-8"))
        if int(summ.get("round_idx") or -1) != round_idx:
            raise SecurityBoundaryError(f"indeterminate_prior_round:summary_round_mismatch:{round_idx}")
        if expected_batch_id and str(summ.get("source_batch_id") or "") != expected_batch_id:
            raise SecurityBoundaryError("indeterminate_prior_round:summary_batch_mismatch")
        if int(summ.get("rc", -1)) != 0 or not bool(summ.get("formal_handoff_written")):
            raise SecurityBoundaryError(f"indeterminate_prior_round:formal_summary_not_clean_done:{round_idx}")
        return {"proof_kind": "clean_done", "last_stage": "done", "last_done": 0, "last_total": 0, "stage_last_done": {}, "summary": summ}

    if not diag_p.exists():
        raise SecurityBoundaryError(f"indeterminate_prior_round:missing_diag_summary:{diag_p}")
    summ = json.loads(diag_p.read_text(encoding="utf-8"))
    if int(summ.get("round_idx") or -1) != round_idx:
        raise SecurityBoundaryError(f"indeterminate_prior_round:diag_round_mismatch:{round_idx}")
    if expected_batch_id and str(summ.get("source_batch_id") or "") != expected_batch_id:
        raise SecurityBoundaryError("indeterminate_prior_round:diag_batch_mismatch")
    st = str(summ.get("status") or "")
    rc = int(summ.get("rc", -1))
    is_v2_budget = st == f"T092_FILL_V2_R{round_idx}_PARTIAL_BUDGET" and rc == 2
    is_legacy_budget = st == f"T092_FILL_R{round_idx}_PARTIAL_BUDGET" and rc == 2
    if not (is_v2_budget or is_legacy_budget):
        raise SecurityBoundaryError(f"indeterminate_prior_round:non_clean_budget_status:{st}:rc={rc}")

    prov_p = prior_run_dir / f"round_{round_idx}_provenance.json"
    log_text = ""
    if prior_log_path is not None and prior_log_path.exists():
        log_text = prior_log_path.read_text(encoding="utf-8", errors="replace")
    if f"status: {st}" not in log_text and prov_p.is_file():
        prov_obj = json.loads(prov_p.read_text(encoding="utf-8"))
        pres_lines = prov_obj.get("preserved_r2_log_lines") or []
        if pres_lines:
            log_text = "\n".join(str(x) for x in pres_lines)
    if not log_text:
        raise SecurityBoundaryError(f"indeterminate_prior_round:missing_prior_log:{prior_log_path}")
    if f"status: {st}" not in log_text:
        raise SecurityBoundaryError(f"indeterminate_prior_round:log_missing_clean_exit_marker:{st}")
    if not re.search(r"(?m)^rc_shell:\s*2\s*$", log_text):
        raise SecurityBoundaryError(f"indeterminate_prior_round:log_missing_rc_shell_2:{st}")
    if is_legacy_budget:
        if "draft_calls" not in summ or "solve_calls" not in summ:
            raise SecurityBoundaryError("indeterminate_prior_round:diag_missing_call_counters")

    stage_last_done: Dict[str, Tuple[int, int]] = {}
    last_stage, last_done, last_total = "", 0, 0
    for ln in log_text.splitlines():
        m = _PROGRESS_RE.match(ln.strip())
        if not m or int(m.group(1)) != round_idx:
            continue
        sg, dn, tot = m.group(2), int(m.group(3)), int(m.group(4))
        stage_last_done[sg] = (dn, tot)
        last_stage, last_done, last_total = sg, dn, tot

    # Require explicit rc_shell: 2 or clean exit marker when running legacy partial budget
    if is_legacy_budget and not stage_last_done:
        # Only permissible if round stopped cleanly before the very first wave (draft done=0).
        if int(summ.get("draft_calls", -1)) != 0:
            raise SecurityBoundaryError("indeterminate_prior_round:legacy_calls_nonzero_without_wave_log")

    ov_p = prior_run_dir / "fill_overall_summary.json"
    if ov_p.exists():
        ov = json.loads(ov_p.read_text(encoding="utf-8"))
        if round_idx == 1 and int(ov.get("rounds_executed") or 0) == 1:
            if int(ov.get("rc", -1)) != 2 or str(ov.get("status") or "") != st:
                raise SecurityBoundaryError("indeterminate_prior_round:overall_summary_mismatch")
            if "calls" in ov and "calls" in summ and int(ov["calls"]) != int(summ["calls"]):
                raise SecurityBoundaryError(f"indeterminate_prior_round:overall_calls_mismatch:{ov['calls']}!={summ['calls']}")

    return {
        "proof_kind": "v2_clean_budget" if is_v2_budget else "legacy_clean_budget",
        "last_stage": last_stage,
        "last_done": last_done,
        "last_total": last_total,
        "stage_last_done": stage_last_done,
        "summary": summ,
    }


def _assert_clean_done_round_artifacts(
    *,
    prior_rdir: Path,
    round_idx: int,
    proof: Mapping[str, Any],
    draft_jobs: Optional[Sequence[Mapping[str, Any]]] = None,
    done_drafts: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> None:
    """Hard-require ALL formal manifests + drafts + verified + judged + 3-vote slots before ANY request (Inbox #74)."""
    if str(proof.get("proof_kind") or "") != "clean_done":
        return
    req_files = (
        f"drafts_r{round_idx}.jsonl",
        f"j002_train_new_paired_r{round_idx}.jsonl",
        f"j002_train_merged_paired_r{round_idx}.jsonl",
        f"j002_train_still_single_r{round_idx}.jsonl",
        f"fill_r{round_idx}_summary.json",
        f"verified_r{round_idx}.jsonl",
        f"judged_r{round_idx}.jsonl",
    )
    for fn in req_files:
        fp = prior_rdir / fn
        if not fp.is_file():
            raise SecurityBoundaryError(f"indeterminate_prior_round:missing_clean_done_artifact:{fn}")
    new_paired = read_jsonl(prior_rdir / f"j002_train_new_paired_r{round_idx}.jsonl")
    still_single = read_jsonl(prior_rdir / f"j002_train_still_single_r{round_idx}.jsonl")
    merged_paired = read_jsonl(prior_rdir / f"j002_train_merged_paired_r{round_idx}.jsonl")
    if len(merged_paired) < len(new_paired):
        raise SecurityBoundaryError(f"indeterminate_prior_round:clean_done_merged_lt_new:r{round_idx}")
    np_sids = {str(r.get("source_id") or "") for r in new_paired}
    ss_sids = {str(r.get("source_id") or "") for r in still_single}
    if "" in np_sids or "" in ss_sids or (np_sids & ss_sids):
        raise SecurityBoundaryError(f"indeterminate_prior_round:clean_done_sid_overlap_or_empty:r{round_idx}")
    for nr in new_paired:
        m1, m2, mo = str(nr.get("main_exam_1_id") or ""), str(nr.get("main_exam_2_id") or ""), list(nr.get("main_exam_order") or [])
        if not m1 or not m2 or m1 == m2 or mo != [m1, m2]:
            raise SecurityBoundaryError(f"indeterminate_prior_round:clean_done_bad_frozen_lock:r{round_idx}")
    summ = proof.get("summary") or {}
    if "target_problems" in summ and (len(new_paired) + len(still_single)) != int(summ["target_problems"]):
        raise SecurityBoundaryError(f"indeterminate_prior_round:clean_done_target_count_mismatch:r{round_idx}")
    if draft_jobs is not None and done_drafts is not None:
        exp_dk = {str(j["draft_key"]) for j in draft_jobs}
        if set(done_drafts.keys()) != exp_dk:
            raise SecurityBoundaryError(f"clean_done_round_incomplete_drafts:r{round_idx}:{len(done_drafts)}!={len(exp_dk)}")
        cands = _expand_candidates_fixed_pos(draft_jobs, done_drafts, round_idx)
        exp_ck = {c["cand_key"]: c for c in cands}
        ver_rows = {str(r.get("cand_key") or ""): r for r in read_jsonl(prior_rdir / f"verified_r{round_idx}.jsonl")}
        jdg_rows = {str(r.get("cand_key") or ""): r for r in read_jsonl(prior_rdir / f"judged_r{round_idx}.jsonl")}
        if set(ver_rows.keys()) != set(exp_ck.keys()):
            raise SecurityBoundaryError(f"clean_done_round_verified_key_mismatch:r{round_idx}")
        if set(jdg_rows.keys()) != set(exp_ck.keys()):
            raise SecurityBoundaryError(f"clean_done_round_judged_key_mismatch:r{round_idx}")
        for ck, c in exp_ck.items():
            vr, jr = ver_rows[ck], jdg_rows[ck]
            if str(vr.get("status") or "") == "verified_ready_for_judge" and not bool(jr.get("prefilter_hit")):
                tks = list(jr.get("vote_tickets") or [])
                by_v: Dict[int, Dict[int, Mapping[str, Any]]] = defaultdict(dict)
                for tk in tks:
                    by_v[int(tk["v_idx"])][int(tk["attempt"])] = tk
                base_seed = 100 + int(c["pos_idx"]) * 17
                for vi in range(VOTES_PER_PAIR):
                    amap = by_v.get(vi, {})
                    if not _slot_is_complete(amap, MAX_PARSE_RETRIES_PER_VOTE):
                        raise SecurityBoundaryError(f"clean_done_round_missing_vote_slot:{ck}|v{vi}")
                    for att, tk in amap.items():
                        exp_seed = base_seed + vi * 1009 + int(att) * 9176
                        if tk.get("seed") is None or int(tk["seed"]) != exp_seed:
                            raise SecurityBoundaryError(f"judge_ticket_seed_mismatch:{ck}|v{vi}|a{att}:got={tk.get('seed')},exp={exp_seed}")


def _load_clean_drafts_strict(paths: Sequence[Path]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int]]:
    """Load clean drafts (INCLUDING successful HTTP 200 empty `raw_draft == ""`!); fail on tech fail/conflict."""
    clean: Dict[str, Dict[str, Any]] = {}
    stats = {"rows_seen": 0, "clean_kept": 0, "empty_ok_kept": 0}
    for p in paths:
        if not p.exists():
            continue
        for r in read_jsonl(p):
            stats["rows_seen"] += 1
            dk = str(r.get("draft_key") or "").strip()
            if not dk:
                raise SecurityBoundaryError("draft_row_missing_key")
            raw_obj = r.get("raw_draft")
            if raw_obj is None:
                raise SecurityBoundaryError(f"draft_row_missing_raw_field:{dk}")
            raw = str(raw_obj)
            is_bad = (
                bool(r.get("fatal_error"))
                or int(r.get("tech_failures") or 0) > 0
                or str(r.get("status") or "") == "draft_tech_failed"
            )
            if is_bad:
                raise SecurityBoundaryError(f"prior_draft_tech_failure_blocks_auto_retry:{dk}")
            if dk in clean and str(clean[dk].get("raw_draft")) != raw:
                raise SecurityBoundaryError(f"draft_contradiction:{dk}")
            clean[dk] = dict(r)
    stats["clean_kept"] = len(clean)
    stats["empty_ok_kept"] = sum(1 for v in clean.values() if str(v.get("raw_draft")) == "")
    return clean, stats


def _load_prior_verify_state_strict(
    *,
    raw_solve_paths: Sequence[Path],
    legacy_verified_paths: Sequence[Path],
    legacy_terminals_paths: Sequence[Path] = (),
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, int]]:
    """Load write-ahead raw solves, persisted legacy terminals, AND legacy verified ledger."""
    clean_raw: Dict[str, Dict[str, Any]] = {}
    ver_ledger: Dict[str, Dict[str, Any]] = {}
    stats = {
        "v2_raw_seen": 0,
        "v2_raw_kept": 0,
        "v2_legacy_terminals_rows": 0,
        "legacy_ver_rows": 0,
        "legacy_verified_recovered": 0,
        "legacy_locked_no_body_terminals": 0,
        "legacy_cross_rejects_locked": 0,
    }

    for p in raw_solve_paths:
        if not p.exists():
            continue
        for r in read_jsonl(p):
            stats["v2_raw_seen"] += 1
            ck = str(r.get("cand_key") or "").strip()
            if not ck:
                raise SecurityBoundaryError("raw_solve_missing_cand_key")
            st = str(r.get("status") or "")
            if st != "ok" or int(r.get("tech_failures") or 0) > 0 or bool(r.get("fatal_error")):
                raise SecurityBoundaryError(f"prior_raw_solve_tech_failure_blocks_auto_retry:{ck}:{st}")
            if "raw_solution" not in r or r.get("raw_solution") is None:
                raise SecurityBoundaryError(f"raw_solve_missing_body:{ck}")
            sol = str(r.get("raw_solution"))
            if ck in clean_raw and str(clean_raw[ck]["raw_solution"]).strip() != sol.strip():
                raise SecurityBoundaryError(f"raw_solve_contradiction:{ck}")
            clean_raw[ck] = {"cand_key": ck, "raw_solution": sol, "calls": int(r.get("calls") or 1), "source": "v2_raw_solves"}
            stats["v2_raw_kept"] += 1

    def _ingest_ver_row(r: Mapping[str, Any], raw_src: str) -> None:
        ck = str(r.get("cand_key") or "").strip()
        if not ck:
            raise SecurityBoundaryError("verified_row_missing_cand_key")
        st = str(r.get("status") or "")
        if st not in _KNOWN_VERIFY_STATUSES:
            raise SecurityBoundaryError(f"unknown_prior_verify_status:{ck}:{st}")
        if st in _TECH_FAIL_STATUSES or int(r.get("tech_failures") or 0) > 0 or bool(r.get("fatal_error")):
            raise SecurityBoundaryError(f"prior_verify_tech_failure_blocks_auto_retry:{ck}:{st}")
        if st == "solver_pending_budget":
            return
        prev = ver_ledger.get(ck)
        if prev is not None:
            if str(prev.get("status")) != st or str(prev.get("homework_solution") or "") != str(r.get("homework_solution") or ""):
                raise SecurityBoundaryError(f"verified_row_contradiction:{ck}")
        else:
            row_cp = dict(r)
            row_cp["_raw_source"] = str(r.get("raw_source") or r.get("imported_from") or raw_src)
            ver_ledger[ck] = row_cp
            if st == "verified_ready_for_judge":
                sol = str(r.get("homework_solution") or "")
                if not sol.strip():
                    raise SecurityBoundaryError(f"verified_missing_homework_solution:{ck}")
                if ck in clean_raw and str(clean_raw[ck]["raw_solution"]).strip() != sol.strip():
                    raise SecurityBoundaryError(f"raw_solve_contradiction_legacy:{ck}")
                if ck not in clean_raw:
                    clean_raw[ck] = {"cand_key": ck, "raw_solution": sol, "calls": int(r.get("solve_calls") or 1), "source": raw_src}
                    stats["legacy_verified_recovered"] += 1
            elif st in _LEGIT_SOLVER_TERMINALS_NO_BODY or st in _DETERMINISTIC_DRAFT_TERMINALS or st in _DETERMINISTIC_FIXED_REJECT_TERMINALS:
                stats["legacy_locked_no_body_terminals"] += 1
            elif st in _CROSS_ITEM_REJECT_TERMINALS:
                stats["legacy_cross_rejects_locked"] += 1

    for p in legacy_terminals_paths:
        if not p.exists():
            continue
        for r in read_jsonl(p):
            stats["v2_legacy_terminals_rows"] += 1
            _ingest_ver_row(r, "v2_legacy_terminals")

    for p in legacy_verified_paths:
        if not p.exists():
            continue
        for r in read_jsonl(p):
            stats["legacy_ver_rows"] += 1
            _ingest_ver_row(r, "legacy_verified")

    return clean_raw, ver_ledger, stats


def _load_clean_judge_tickets_strict(
    *,
    v2_ticket_paths: Sequence[Path],
    legacy_judged_paths: Sequence[Path],
    prior_ver_ledger: Mapping[str, Mapping[str, Any]],
) -> Tuple[Dict[Tuple[str, int], Dict[int, Dict[str, Any]]], Dict[str, int], Dict[str, Dict[str, Any]]]:
    """Load clean tickets with strict binding to prior `verified_ready_for_judge` + metadata!"""
    by_slot: Dict[Tuple[str, int], Dict[int, Dict[str, Any]]] = defaultdict(dict)
    legacy_judged_rows: Dict[str, Dict[str, Any]] = {}
    stats = {"v2_tickets_seen": 0, "legacy_tickets_seen": 0, "clean_tickets_kept": 0, "legacy_prefilter_rows": 0, "legacy_judged_rows": 0}

    def _ingest(ck: str, t: Mapping[str, Any], meta: Optional[Mapping[str, Any]] = None) -> None:
        if not ck or not isinstance(t, Mapping):
            raise SecurityBoundaryError("ticket_missing_cand_key")
        if _is_tech_ticket(t):
            raise SecurityBoundaryError(f"prior_judge_tech_failure_blocks_auto_retry:{ck}")
        pv_rec = prior_ver_ledger.get(ck)
        if pv_rec is None or str(pv_rec.get("status") or "") != "verified_ready_for_judge" or not str(pv_rec.get("homework_solution") or "").strip():
            raise SecurityBoundaryError(f"stale_or_unbound_ticket_on_nonverified_item:{ck}")
        if meta is not None:
            for fk in ("source_id", "homework_id", "pos_idx"):
                if fk in meta and fk in pv_rec and str(meta[fk]) != str(pv_rec[fk]):
                    raise SecurityBoundaryError(f"ticket_meta_mismatch:{ck}:{fk}:{meta[fk]}!={pv_rec[fk]}")
        v_idx = t.get("v_idx")
        attempt = t.get("attempt")
        if type(v_idx) is not int or type(attempt) is not int:
            raise SecurityBoundaryError(f"ticket_bad_indices:{ck}")
        if v_idx < 0 or v_idx >= VOTES_PER_PAIR:
            raise SecurityBoundaryError(f"ticket_v_idx_out_of_range:{ck}:v{v_idx}")
        if attempt < 0 or attempt > MAX_PARSE_RETRIES_PER_VOTE:
            raise SecurityBoundaryError(f"ticket_attempt_out_of_range:{ck}:v{v_idx}|a{attempt}")
        if "response_text" not in t or t.get("response_text") is None:
            raise SecurityBoundaryError(f"ticket_missing_response_text:{ck}|v{v_idx}|a{attempt}")
        raw = str(t.get("response_text"))
        reparsed = parse_judge_vote(raw)
        if "parse_ok" in t and bool(t.get("parse_ok")) != bool(reparsed.parse_ok):
            raise SecurityBoundaryError(f"ticket_parse_ok_mismatch:{ck}|v{v_idx}|a{attempt}")
        if "valid" in t and bool(t.get("valid")) != bool(reparsed.valid):
            raise SecurityBoundaryError(f"ticket_valid_mismatch:{ck}|v{v_idx}|a{attempt}")
        if "label" in t and t.get("label") != reparsed.label:
            raise SecurityBoundaryError(f"ticket_label_mismatch:{ck}|v{v_idx}|a{attempt}")
        if "copy_works" in t and t.get("copy_works") != reparsed.copy_works:
            raise SecurityBoundaryError(f"ticket_copy_works_mismatch:{ck}|v{v_idx}|a{attempt}")
        if "failing_step" in t and str(t.get("failing_step") or "") != str(reparsed.failing_step or ""):
            raise SecurityBoundaryError(f"ticket_failing_step_mismatch:{ck}|v{v_idx}|a{attempt}")
        if bool(t.get("parse_ok")) and not raw.strip():
            raise SecurityBoundaryError(f"ticket_parse_ok_with_empty_text:{ck}|v{v_idx}|a{attempt}")
        bound_sol = str(t.get("bound_solution") or "")
        if bound_sol and bound_sol.strip() != str(pv_rec.get("homework_solution") or "").strip():
            raise SecurityBoundaryError(f"ticket_bound_solution_mismatch:{ck}|v{v_idx}|a{attempt}")
        key = (ck, v_idx)
        prev = by_slot[key].get(attempt)
        if prev is not None and str(prev.get("response_text")) != raw:
            raise SecurityBoundaryError(f"judge_ticket_contradiction:{ck}|v{v_idx}|a{attempt}")
        rec = dict(t)
        if not bound_sol:
            rec["bound_solution"] = str(pv_rec.get("homework_solution") or "")
        if "source_id" not in rec:
            rec["source_id"] = str(pv_rec.get("source_id") or "")
        if "homework_id" not in rec:
            rec["homework_id"] = str(pv_rec.get("homework_id") or "")
        if "pos_idx" not in rec and pv_rec.get("pos_idx") is not None:
            rec["pos_idx"] = int(pv_rec["pos_idx"])
        by_slot[key][attempt] = rec

    for p in v2_ticket_paths:
        if not p.exists():
            continue
        for r in read_jsonl(p):
            stats["v2_tickets_seen"] += 1
            _ingest(str(r.get("cand_key") or "").strip(), r, meta=r)

    for p in legacy_judged_paths:
        if not p.exists():
            continue
        for r in read_jsonl(p):
            ck = str(r.get("cand_key") or "").strip()
            if not ck:
                raise SecurityBoundaryError("legacy_judged_missing_cand_key")
            if int(r.get("tech_failures") or 0) > 0 or bool(r.get("fatal_error")) or str(r.get("outcome") or "") == "failed":
                raise SecurityBoundaryError(f"prior_judge_tech_failure_blocks_auto_retry:{ck}")
            if ck in legacy_judged_rows:
                raise SecurityBoundaryError(f"legacy_judged_duplicate_cand_key:{ck}")
            legacy_judged_rows[ck] = dict(r)
            stats["legacy_judged_rows"] += 1
            if r.get("prefilter_hit"):
                stats["legacy_prefilter_rows"] += 1
                continue
            for t in r.get("vote_tickets") or []:
                stats["legacy_tickets_seen"] += 1
                _ingest(ck, t, meta=r)

    # Enforce contiguous attempt numbering (no jumped a0->a1, no illegal retry after parse_ok=True!)
    for (ck, vi), amap in by_slot.items():
        if 1 in amap and 0 not in amap:
            raise SecurityBoundaryError(f"ticket_attempt_gap:{ck}|v{vi}:missing_a0")
        if 0 in amap and 1 in amap and bool(amap[0].get("parse_ok")):
            raise SecurityBoundaryError(f"ticket_illegal_retry_after_parse_ok:{ck}|v{vi}")
    stats["clean_tickets_kept"] = sum(len(v) for v in by_slot.values())
    return dict(by_slot), stats, legacy_judged_rows


def _slot_is_complete(att_map: Mapping[int, Mapping[str, Any]], max_parse_retries: int) -> bool:
    if not att_map:
        return False
    for a in range(max_parse_retries + 1):
        t = att_map.get(a)
        if t is None:
            return False
        if bool(t.get("parse_ok")):
            return True
    return True


def _slot_final_vote(att_map: Mapping[int, Mapping[str, Any]], max_parse_retries: int):
    last_pv = None
    ordered: List[Dict[str, Any]] = []
    for a in sorted(att_map):
        if a > max_parse_retries:
            break
        t = att_map[a]
        ordered.append(dict(t))
        last_pv = parse_judge_vote(str(t.get("response_text") or ""))
        if last_pv.parse_ok:
            break
    return last_pv, ordered


def _load_prior_snapshot_readonly(prior_run_dir: Path, expected_batch_id: str, single_sids: Set[str]) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
    snap_path = prior_run_dir / "band_snapshot_frozen.json"
    if not snap_path.exists():
        raise FileNotFoundError(f"prior_band_snapshot_missing:{snap_path}")
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    if str(snap.get("source_batch_id") or "") != str(expected_batch_id or ""):
        raise SecurityBoundaryError(f"prior_snapshot_batch_mismatch:{snap.get('source_batch_id')}!={expected_batch_id}")
    band_raw = snap.get("band_by_sid") or {}
    for sid in sorted(single_sids):
        if sid not in band_raw:
            raise SecurityBoundaryError(f"prior_snapshot_missing_sid:{sid}")
    prior_elapsed = float(snap.get("prior_batch_elapsed_s") or 0.0)
    bs_epoch = snap.get("batch_started_epoch")
    end_hint = snap.get("batch_finished_epoch")
    basis = "none"
    if isinstance(bs_epoch, (int, float)) and bs_epoch > 0:
        if isinstance(end_hint, (int, float)) and end_hint >= bs_epoch:
            prior_elapsed += float(end_hint - bs_epoch)
            basis = "actual_start_finish"
        else:
            mtimes = [p.stat().st_mtime for p in prior_run_dir.rglob("*") if p.is_file()]
            latest = max(mtimes) if mtimes else float(bs_epoch)
            prior_elapsed += max(0.0, float(latest - bs_epoch))
            basis = "mtime_estimate"
    tmeta = {
        "prior_started_epoch": bs_epoch if isinstance(bs_epoch, (int, float)) else None,
        "prior_finished_epoch": end_hint if isinstance(end_hint, (int, float)) else None,
        "prior_elapsed_basis": basis,
    }
    return snap, round(max(0.0, prior_elapsed), 3), tmeta


def _expand_candidates_fixed_pos(draft_jobs: Sequence[Mapping[str, Any]], done_drafts: Mapping[str, Mapping[str, Any]], round_idx: int) -> List[Dict[str, Any]]:
    """Expand draft jobs into candidates with FIXED `pos_idx` independent of missing drafts!"""
    candidates: List[Dict[str, Any]] = []
    pos_idx = 0
    for jb in draft_jobs:
        drec = done_drafts.get(jb["draft_key"])
        sid = jb["source_id"]
        if jb["version"] == SKILL_V1_NAME:
            if drec is not None:
                raw = str(drec.get("raw_draft") or "")
                parsed = parse_skill_v2_output(raw) if raw else None
                generated = bool(parsed and str(parsed.get("status") or "").strip().lower() == "ok" and str(parsed.get("problem") or "").strip())
                candidates.append({
                    "cand_key": f"r{round_idx}|v1|{sid}|{jb['target_difficulty']}|{jb['slot_idx']}",
                    "pos_idx": pos_idx, "round_idx": round_idx, "version": SKILL_V1_NAME, "version_order": 0,
                    "order_idx": int(jb["order_idx"]), "depth": 0, "slot_idx": int(jb["slot_idx"]), "source_id": sid,
                    "example_band": jb["example_band"], "example_band_source": jb["example_band_source"],
                    "target_difficulty": jb["target_difficulty"], "route": "", "length": "", "chain_id": "",
                    "raw_draft": raw, "draft_tech_error": str(drec.get("error_detail") or ""),
                    "generated": generated,
                    "problem": str((parsed or {}).get("problem") or "").strip() if generated else "",
                    "answer": str((parsed or {}).get("answer") or "").strip() if generated else "",
                    "where_copying_fails": str((parsed or {}).get("where_copying_fails") or "").strip() if generated else "",
                    "example_problem": jb["example_problem"], "example_solution": jb["example_solution"],
                    "homework_id": f"fill_r{round_idx}_v1_{sid}_{jb['target_difficulty']}_{jb['slot_idx']}",
                })
            pos_idx += 1
        else:
            if drec is not None:
                raw = str(drec.get("raw_draft") or "")
                parsed = parse_chain_v2_output(raw) if raw else None
                ok_chain = bool(parsed and str(parsed.get("status") or "").strip().lower() == "ok" and isinstance(parsed.get("chain"), list))
                chain_map: Dict[int, Mapping[str, Any]] = {}
                wcf_chain = str((parsed or {}).get("where_copying_fails") or "").strip()
                if ok_chain:
                    for it in parsed["chain"]:
                        if isinstance(it, Mapping) and it.get("depth") in (1, 2, 3):
                            chain_map[int(it["depth"])] = it
                for depth in (1, 2, 3):
                    it = chain_map.get(depth)
                    prob = str((it or {}).get("problem") or "").strip()
                    ans = str((it or {}).get("answer") or "").strip()
                    candidates.append({
                        "cand_key": f"r{round_idx}|v2|{sid}|{jb['route']}|d{depth}",
                        "pos_idx": pos_idx, "round_idx": round_idx, "version": SKILL_CHAIN_V2_NAME, "version_order": 1,
                        "order_idx": int(jb["order_idx"]), "depth": depth, "slot_idx": int(jb["slot_idx"]), "source_id": sid,
                        "example_band": jb["example_band"], "example_band_source": jb["example_band_source"],
                        "target_difficulty": "", "route": jb["route"], "length": jb["length"], "chain_id": jb["chain_id"],
                        "raw_draft": raw, "draft_tech_error": str(drec.get("error_detail") or ""),
                        "generated": bool(ok_chain and prob),
                        "problem": prob if ok_chain else "",
                        "answer": ans if ok_chain else "",
                        "where_copying_fails": wcf_chain if ok_chain else "",
                        "example_problem": jb["example_problem"], "example_solution": jb["example_solution"],
                        "homework_id": f"fill_r{round_idx}_v2_{sid}_{jb['route']}_d{depth}",
                    })
                    pos_idx += 1
            else:
                pos_idx += 3
    return candidates


def audit_prior_run(
    *,
    prior_run_dir: Path,
    prior_log_path: Optional[Path] = None,
    expected_batch_id: str = EXPECTED_SOURCE_BATCH_ID,
    single_hw_path: Path,
    round_idx: int = 1,
    max_parse_retries: int = MAX_PARSE_RETRIES_PER_VOTE,
) -> Dict[str, Any]:
    """Strict read-only audit with 4-way positive proof and zero re-draw classification."""
    assert_not_test_path(prior_run_dir)
    single_rows = read_jsonl(single_hw_path)
    sids = {str(r["source_id"]) for r in single_rows}
    snap, prior_elapsed_s, prior_tmeta = _load_prior_snapshot_readonly(prior_run_dir, expected_batch_id, sids)
    proof = _parse_prior_round_proof(
        prior_run_dir=prior_run_dir, prior_log_path=prior_log_path,
        round_idx=round_idx, expected_batch_id=expected_batch_id,
    )
    rdir = prior_run_dir / f"round_{round_idx}"
    _assert_clean_done_round_artifacts(prior_rdir=rdir, round_idx=round_idx, proof=proof)
    drafts, d_stats = _load_clean_drafts_strict([rdir / f"drafts_r{round_idx}.jsonl"])
    clean_raw, ver_ledger, s_stats = _load_prior_verify_state_strict(
        raw_solve_paths=[rdir / f"raw_solves_r{round_idx}.jsonl"],
        legacy_verified_paths=[rdir / f"verified_r{round_idx}.jsonl"],
        legacy_terminals_paths=[rdir / f"legacy_terminals_r{round_idx}.jsonl"],
    )
    tickets, t_stats, legacy_judged_rows = _load_clean_judge_tickets_strict(
        v2_ticket_paths=[rdir / f"vote_tickets_r{round_idx}.jsonl"],
        legacy_judged_paths=[rdir / f"judged_r{round_idx}.jsonl"],
        prior_ver_ledger=ver_ledger,
    )
    # Also enforce Inbox #68 + #70 prefix closure & legacy judge-group check inside read-only audit!
    dummy_band = snap.get("band_by_sid") or {}
    d_jobs_aud = _plan_round_drafts(
        single_rows, round_idx=round_idx, band_by_sid=dummy_band,
        previous_by_sid={str(r["source_id"]): [{"problem": str(h.get("problem") or ""), "status": "locked_slot1_cd"} for h in r.get("homeworks") or []] for r in single_rows},
    )
    _check_prefix_closure(proof, d_jobs_aud, drafts, ver_ledger, clean_raw, tickets, round_idx, legacy_judged_rows=legacy_judged_rows)
    planned_drafts = len(d_jobs_aud)
    complete_slots = sum(1 for am in tickets.values() if _slot_is_complete(am, max_parse_retries))
    return {
        "status": "PRIOR_AUDIT_OK",
        "rc": 0,
        "round_idx": round_idx,
        "proof_kind": proof["proof_kind"],
        "last_logged_stage": proof["last_stage"],
        "last_logged_done": proof["last_done"],
        "last_logged_total": proof["last_total"],
        "prior_batch_elapsed_s": prior_elapsed_s,
        "prior_timing_meta": prior_tmeta,
        "planned_drafts": planned_drafts,
        "recoverable_drafts": len(drafts),
        "missing_drafts": max(0, planned_drafts - len(drafts)),
        "draft_stats": d_stats,
        "recoverable_raw_solves": len(clean_raw),
        "verify_ledger_rows": len(ver_ledger),
        "solve_stats": s_stats,
        "judge_complete_ticket_slots": complete_slots,
        "judge_partial_ticket_slots": len(tickets) - complete_slots,
        "judge_ticket_stats": t_stats,
        "round_2_exists": (prior_run_dir / "round_2").exists(),
        "snapshot_band_count": len(snap.get("band_by_sid") or {}),
    }


def _check_budget(
    *,
    new_started_epoch: float,
    max_batch_wall_seconds: int,
    hard_deadline_epoch: Optional[float],
    safety_reserve_seconds: int,
) -> Tuple[bool, str, float]:
    now = time.time()
    new_elapsed = max(0.0, now - new_started_epoch)
    if new_elapsed >= float(max_batch_wall_seconds):
        return True, "max_batch_wall_seconds_reached", new_elapsed
    if hard_deadline_epoch is not None and now >= (float(hard_deadline_epoch) - float(safety_reserve_seconds)):
        return True, "hard_deadline_reserve_reached", new_elapsed
    return False, "", new_elapsed


def _check_prefix_closure(
    proof: Mapping[str, Any],
    draft_jobs: Sequence[Mapping[str, Any]],
    done_drafts: Mapping[str, Any],
    ver_ledger: Mapping[str, Any],
    clean_raw: Mapping[str, Any],
    ticket_store: Mapping[Any, Any],
    round_idx: int,
    legacy_judged_rows: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> None:
    """Enforce contiguous 0..K-1 prefix closure, no out-of-range items, exact call counts, and legacy judge groups (Inbox #68/#70)."""
    pk = str(proof.get("proof_kind") or "")
    if pk in ("not_started", "clean_done"):
        return
    leg_j = dict(legacy_judged_rows or {})
    sld = proof.get("stage_last_done") or {}
    summ = proof.get("summary") or {}
    cands_cached: Optional[List[Dict[str, Any]]] = None
    def _get_cands() -> List[Dict[str, Any]]:
        nonlocal cands_cached
        if cands_cached is None:
            cands_cached = _expand_candidates_fixed_pos(draft_jobs, done_drafts, round_idx)
        return cands_cached

    if "draft" in sld:
        k_d, tot_d = sld["draft"]
        if tot_d != len(draft_jobs):
            raise SecurityBoundaryError(f"indeterminate_prior_round:draft_total_mismatch:{tot_d}!={len(draft_jobs)}")
        if len(done_drafts) < k_d:
            raise SecurityBoundaryError(f"indeterminate_prior_round:draft_count_lt_logged:{len(done_drafts)}<{k_d}")
        for i in range(k_d):
            dk = str(draft_jobs[i]["draft_key"])
            if dk not in done_drafts:
                raise SecurityBoundaryError(f"indeterminate_prior_round:draft_prefix_gap:{dk}")
        is_draft_only_stop = (
            pk == "legacy_clean_budget"
            and "verify_http" not in sld
            and "judge" not in sld
            and ("verify" not in sld or int(sld["verify"][0]) == 0)
        )
        if is_draft_only_stop:
            if len(done_drafts) != k_d:
                raise SecurityBoundaryError(f"indeterminate_prior_round:draft_out_of_range_items:{len(done_drafts)}!={k_d}")
            if "draft_calls" in summ:
                d_calls = sum(int(d.get("calls") or 0) for d in done_drafts.values())
                if d_calls != int(summ["draft_calls"]):
                    raise SecurityBoundaryError(f"indeterminate_prior_round:draft_calls_mismatch:{d_calls}!={summ['draft_calls']}")
            if int(summ.get("solve_calls", 0)) != 0 or ver_ledger or clean_raw or ticket_store or leg_j:
                raise SecurityBoundaryError("indeterminate_prior_round:unexpected_stage2_or_3_data_after_draft_stop")

    if pk == "legacy_clean_budget" and ("verify_http" in sld or "verify" in sld):
        if "verify_http" in sld and "verify" in sld:
            if sld["verify_http"] != sld["verify"]:
                raise SecurityBoundaryError(f"indeterminate_prior_round:verify_http_vs_verify_mismatch:{sld['verify_http']}!={sld['verify']}")
        dn, tot = sld["verify_http"] if "verify_http" in sld else sld["verify"]
        cands = _get_cands()
        if tot != len(cands):
            raise SecurityBoundaryError(f"indeterminate_prior_round:verify_total_mismatch:{tot}!={len(cands)}")
        if dn < 0 or dn > len(cands):
            raise SecurityBoundaryError(f"indeterminate_prior_round:verify_done_out_of_range:{dn}/{len(cands)}")
        if dn > 0 and not ver_ledger and not clean_raw:
            raise SecurityBoundaryError(f"indeterminate_prior_round:verify_http_buffered_in_memory_unflushed:done={dn}")
        prefix_keys: Set[str] = set()
        for i in range(dn):
            ck = cands[i]["cand_key"]
            prefix_keys.add(ck)
            if ck not in ver_ledger and ck not in clean_raw:
                raise SecurityBoundaryError(f"indeterminate_prior_round:verify_prefix_gap:{ck}")
        actual_keys = set(ver_ledger.keys()) | set(clean_raw.keys())
        extra_keys = actual_keys - prefix_keys
        if extra_keys:
            raise SecurityBoundaryError(f"indeterminate_prior_round:verify_out_of_range_items:{sorted(extra_keys)[:3]}")
        if "solve_calls" in summ:
            act_sc = sum(int(ver_ledger[k].get("solve_calls") or 0) if k in ver_ledger else int(clean_raw[k].get("calls") or 0) for k in prefix_keys)
            if act_sc != int(summ["solve_calls"]):
                raise SecurityBoundaryError(f"indeterminate_prior_round:solve_calls_mismatch:{act_sc}!={summ['solve_calls']}")
        for (tck, _vi) in ticket_store:
            if tck not in prefix_keys:
                raise SecurityBoundaryError(f"indeterminate_prior_round:ticket_outside_verify_prefix:{tck}")

    if pk == "legacy_clean_budget":
        va = summ.get("vote_accounting") if isinstance(summ.get("vote_accounting"), Mapping) else {}
        if "judge" not in sld:
            if leg_j or ticket_store or int(va.get("calls") or 0) != 0:
                raise SecurityBoundaryError("indeterminate_prior_round:unexpected_judge_data_without_judge_stage_log")
        else:
            if "verify_http" not in sld and "verify" not in sld:
                raise SecurityBoundaryError("indeterminate_prior_round:judge_stage_without_verify_log")
            cands = _get_cands()
            if len(done_drafts) != len(draft_jobs):
                raise SecurityBoundaryError(f"indeterminate_prior_round:judge_stage_with_incomplete_drafts:{len(done_drafts)}!={len(draft_jobs)}")
            dn_v, tot_v = sld["verify_http"] if "verify_http" in sld else sld["verify"]
            if dn_v != len(cands) or tot_v != len(cands):
                raise SecurityBoundaryError(f"indeterminate_prior_round:judge_stage_with_incomplete_verify:{dn_v}/{tot_v}!={len(cands)}")
            kj, tot_j = sld["judge"]
            if tot_j != len(cands):
                raise SecurityBoundaryError(f"indeterminate_prior_round:judge_total_mismatch:{tot_j}!={len(cands)}")
            if kj < 0 or kj > len(cands):
                raise SecurityBoundaryError(f"indeterminate_prior_round:judge_done_out_of_range:{kj}/{len(cands)}")
            j_prefix_keys: Set[str] = set()
            j_calls_sum, j_retries_sum = 0, 0
            for i in range(kj):
                cand = cands[i]
                ck = cand["cand_key"]
                j_prefix_keys.add(ck)
                jr = leg_j.get(ck)
                if jr is None:
                    raise SecurityBoundaryError(f"indeterminate_prior_round:judge_prefix_gap:{ck}")
                pv = ver_ledger.get(ck)
                if pv is not None and str(pv.get("status") or "") == "verified_ready_for_judge" and not bool(jr.get("prefilter_hit")):
                    row_tk_cnt = 0
                    for vi in range(VOTES_PER_PAIR):
                        amap = ticket_store.get((ck, vi), {})
                        if not _slot_is_complete(amap, MAX_PARSE_RETRIES_PER_VOTE):
                            raise SecurityBoundaryError(f"indeterminate_prior_round:legacy_judge_incomplete_vote_slot:{ck}|v{vi}")
                        base_seed = 100 + int(cand["pos_idx"]) * 17
                        for att, tk in amap.items():
                            exp_seed = base_seed + vi * 1009 + int(att) * 9176
                            if tk.get("seed") is None or int(tk["seed"]) != exp_seed:
                                raise SecurityBoundaryError(f"judge_ticket_seed_mismatch:{ck}|v{vi}|a{att}:got={tk.get('seed')},exp={exp_seed}")
                            row_tk_cnt += 1
                            if int(att) > 0:
                                j_retries_sum += 1
                    if "calls" in jr and int(jr["calls"]) != row_tk_cnt:
                        raise SecurityBoundaryError(f"indeterminate_prior_round:legacy_judge_row_calls_mismatch:{ck}:{jr['calls']}!={row_tk_cnt}")
                    j_calls_sum += row_tk_cnt
                elif int(jr.get("calls") or 0) != 0 or bool(jr.get("vote_tickets")):
                    raise SecurityBoundaryError(f"indeterminate_prior_round:legacy_judge_unexpected_calls_nonverified:{ck}")
            extra_j = set(leg_j.keys()) - j_prefix_keys
            if extra_j:
                raise SecurityBoundaryError(f"indeterminate_prior_round:judge_out_of_range_items:{sorted(extra_j)[:3]}")
            if "calls" in va and int(va["calls"]) != j_calls_sum:
                raise SecurityBoundaryError(f"indeterminate_prior_round:legacy_judge_calls_mismatch:{j_calls_sum}!={va['calls']}")
            if "retries" in va and int(va["retries"]) != j_retries_sum:
                raise SecurityBoundaryError(f"indeterminate_prior_round:legacy_judge_retries_mismatch:{j_retries_sum}!={va['retries']}")

    # Verify exact seed formula for ALL loaded tickets (including v2) during read-only audit as well!
    if ticket_store:
        pos_by_ck = {c["cand_key"]: int(c["pos_idx"]) for c in _get_cands()}
        for (tck, vi), amap in ticket_store.items():
            if tck not in pos_by_ck:
                raise SecurityBoundaryError(f"ticket_orphan_cand_key:{tck}")
            base_seed = 100 + pos_by_ck[tck] * 17
            for att, tk in amap.items():
                exp_seed = base_seed + vi * 1009 + int(att) * 9176
                if tk.get("seed") is None or int(tk["seed"]) != exp_seed:
                    raise SecurityBoundaryError(f"judge_ticket_seed_mismatch:{tck}|v{vi}|a{att}:got={tk.get('seed')},exp={exp_seed}")


def _run_one_fill_round_v2(
    *,
    round_idx: int,
    target_rows: Sequence[Mapping[str, Any]],
    prior_paired_rows: Sequence[Mapping[str, Any]],
    all_forbidden_hw_texts_by_sid: Mapping[str, List[str]],
    global_forbidden_hw_texts: Sequence[str],
    shared_previous_by_sid: Mapping[str, List[Dict[str, Any]]],
    band_by_sid: Mapping[str, Mapping[str, Any]],
    our_16_stats: Mapping[str, int],
    exclude_sids: Set[str],
    prompt_tpl: str,
    prompt_version: str,
    run_dir: Path,
    prior_run_dir: Path,
    prior_log_path: Optional[Path],
    source_batch_id: str,
    draft_fn: Callable[..., str],
    solve_fn: Callable[..., str],
    judge_fn: Callable[[str, Optional[int]], str],
    verify_fn: Optional[Callable[[str, str], bool]],
    require_math_verify: bool,
    gen_concurrency: int,
    judge_concurrency: int,
    vote_concurrency: int,
    max_batch_wall_seconds: int,
    hard_deadline_epoch: Optional[float],
    safety_reserve_seconds: int,
    new_started_epoch: float,
    prior_batch_elapsed_s: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rdir = run_dir / f"round_{round_idx}"
    rdir.mkdir(parents=True, exist_ok=True)
    os.chmod(str(rdir), 0o700)

    draft_ckpt = rdir / f"drafts_r{round_idx}.jsonl"
    raw_solve_ckpt = rdir / f"raw_solves_r{round_idx}.jsonl"
    legacy_term_ckpt = rdir / f"legacy_terminals_r{round_idx}.jsonl"
    ver_ckpt = rdir / f"verified_r{round_idx}.jsonl"
    ticket_ckpt = rdir / f"vote_tickets_r{round_idx}.jsonl"
    judge_ckpt = rdir / f"judged_r{round_idx}.jsonl"
    ckpt_lock = threading.Lock()

    # 1) Positive 4-way proof + clean_done formal artifact check BEFORE trusting files or issuing ANY call!
    proof = _parse_prior_round_proof(
        prior_run_dir=prior_run_dir, prior_log_path=prior_log_path,
        round_idx=round_idx, expected_batch_id=source_batch_id,
    )
    prior_rdir = prior_run_dir / f"round_{round_idx}"
    _assert_clean_done_round_artifacts(prior_rdir=prior_rdir, round_idx=round_idx, proof=proof)

    done_drafts, import_d_stats = _load_clean_drafts_strict([prior_rdir / f"drafts_r{round_idx}.jsonl"])
    clean_raw_solves, prior_ver_ledger, import_s_stats = _load_prior_verify_state_strict(
        raw_solve_paths=[prior_rdir / f"raw_solves_r{round_idx}.jsonl"],
        legacy_verified_paths=[prior_rdir / f"verified_r{round_idx}.jsonl"],
        legacy_terminals_paths=[prior_rdir / f"legacy_terminals_r{round_idx}.jsonl"],
    )
    ticket_store, import_t_stats, legacy_judged_rows = _load_clean_judge_tickets_strict(
        v2_ticket_paths=[prior_rdir / f"vote_tickets_r{round_idx}.jsonl"],
        legacy_judged_paths=[prior_rdir / f"judged_r{round_idx}.jsonl"],
        prior_ver_ledger=prior_ver_ledger,
    )

    prev_by_sid = {str(r["source_id"]): [dict(x) for x in (shared_previous_by_sid.get(str(r["source_id"])) or [])] for r in target_rows}
    draft_jobs = _plan_round_drafts(target_rows, round_idx=round_idx, band_by_sid=band_by_sid, previous_by_sid=prev_by_sid)

    _check_prefix_closure(proof, draft_jobs, done_drafts, prior_ver_ledger, clean_raw_solves, ticket_store, round_idx, legacy_judged_rows=legacy_judged_rows)

    # Persist imported clean records + ALL prior terminal records (with raw_source) into fresh self-contained v2 checkpoints!
    if done_drafts:
        write_jsonl_0600(draft_ckpt, [done_drafts[k] for k in sorted(done_drafts)], allow_overwrite=False)
    if clean_raw_solves:
        write_jsonl_0600(
            raw_solve_ckpt,
            [{"cand_key": k, "raw_solution": clean_raw_solves[k]["raw_solution"], "status": "ok", "calls": clean_raw_solves[k]["calls"], "tech_failures": 0, "fatal_error": "", "imported_from": clean_raw_solves[k]["source"]} for k in sorted(clean_raw_solves)],
            allow_overwrite=False,
        )
    if prior_ver_ledger:
        lt_rows = []
        for k in sorted(prior_ver_ledger):
            r0 = dict(prior_ver_ledger[k])
            raw_src = str(r0.pop("_raw_source", "legacy_verified"))
            r0["imported_from"] = str(r0.get("imported_from") or raw_src)
            r0["raw_source"] = str(r0.get("raw_source") or raw_src)
            lt_rows.append(r0)
        write_jsonl_0600(legacy_term_ckpt, lt_rows, allow_overwrite=False)
    imported_ticket_rows = [{"cand_key": ck, **amap[a], "imported": True} for (ck, _vi), amap in sorted(ticket_store.items()) for a in sorted(amap)]
    if imported_ticket_rows:
        write_jsonl_0600(ticket_ckpt, imported_ticket_rows, allow_overwrite=False)

    fatal_stop_error = ""
    partial = False
    budget_stop_reason = ""
    draft_calls_new = 0
    draft_failures_new = 0
    solve_calls_new = 0
    solve_failures_new = 0
    judge_calls_new = 0
    judge_tech_new = 0

    def _stop_if_budget() -> bool:
        nonlocal partial, budget_stop_reason
        hit, rsn, _ = _check_budget(
            new_started_epoch=new_started_epoch,
            max_batch_wall_seconds=max_batch_wall_seconds,
            hard_deadline_epoch=hard_deadline_epoch,
            safety_reserve_seconds=safety_reserve_seconds,
        )
        if hit:
            partial = True
            if not budget_stop_reason:
                budget_stop_reason = rsn
        return hit

    # Stage 1: Draft strictly missing keys ONLY (successful empty raw_draft="" is already in done_drafts!)
    pending_drafts = [j for j in draft_jobs if j["draft_key"] not in done_drafts]
    # Inbox #74: For a `clean_done` round, ZERO drafts/solves/votes may be pending BEFORE any call!
    if str(proof.get("proof_kind") or "") == "clean_done":
        _assert_clean_done_round_artifacts(prior_rdir=prior_rdir, round_idx=round_idx, proof=proof, draft_jobs=draft_jobs, done_drafts=done_drafts)
        if pending_drafts:
            raise SecurityBoundaryError(f"clean_done_round_has_pending_drafts:r{round_idx}:{len(pending_drafts)}")
        cands_pre = _expand_candidates_fixed_pos(draft_jobs, done_drafts, round_idx)
        for cp in cands_pre:
            if not cp["generated"]:
                continue
            cck = cp["cand_key"]
            pv_pre = prior_ver_ledger.get(cck)
            if cck not in clean_raw_solves and (pv_pre is None or str(pv_pre.get("status") or "") not in (_LEGIT_SOLVER_TERMINALS_NO_BODY | _DETERMINISTIC_DRAFT_TERMINALS | _DETERMINISTIC_FIXED_REJECT_TERMINALS | _CROSS_ITEM_REJECT_TERMINALS)):
                raise SecurityBoundaryError(f"clean_done_round_has_pending_solves:{cck}")
            if pv_pre is not None and str(pv_pre.get("status") or "") == "verified_ready_for_judge" and not check_prefilter_similar(cp["example_problem"], cp["problem"])["prefilter_hit"]:
                for vi in range(VOTES_PER_PAIR):
                    if not _slot_is_complete(ticket_store.get((cck, vi), {}), MAX_PARSE_RETRIES_PER_VOTE):
                        raise SecurityBoundaryError(f"clean_done_round_has_pending_votes:{cck}|v{vi}")
    gw = max(1, min(MAX_GEN_CONCURRENCY, int(gen_concurrency)))

    def _run_draft(job: Dict[str, Any]) -> Dict[str, Any]:
        seed = 50000 + round_idx * 10000 + int(job["global_draft_idx"]) * 31
        try:
            raw = str(draft_fn(job["prompt"], seed=seed))
            rec = {
                "draft_key": job["draft_key"], "round_idx": round_idx, "version": job["version"],
                "version_order": job["version_order"], "order_idx": job["order_idx"], "source_id": job["source_id"],
                "example_band": job["example_band"], "example_band_source": job["example_band_source"],
                "target_difficulty": job["target_difficulty"], "route": job["route"], "length": job["length"],
                "chain_id": job["chain_id"], "slot_idx": job["slot_idx"], "raw_draft": raw,
                "calls": 1, "tech_failures": 0, "fatal_error": "", "error_detail": "",
            }
        except FatalEndpointError as exc:
            rec = {
                "draft_key": job["draft_key"], "round_idx": round_idx, "version": job["version"],
                "version_order": job["version_order"], "order_idx": job["order_idx"], "source_id": job["source_id"],
                "example_band": job["example_band"], "example_band_source": job["example_band_source"],
                "target_difficulty": job["target_difficulty"], "route": job["route"], "length": job["length"],
                "chain_id": job["chain_id"], "slot_idx": job["slot_idx"], "raw_draft": "",
                "status": "draft_tech_failed", "calls": 1, "tech_failures": 1, "fatal_error": str(exc)[:160], "error_detail": str(exc)[:160],
            }
        except Exception as exc:
            rec = {
                "draft_key": job["draft_key"], "round_idx": round_idx, "version": job["version"],
                "version_order": job["version_order"], "order_idx": job["order_idx"], "source_id": job["source_id"],
                "example_band": job["example_band"], "example_band_source": job["example_band_source"],
                "target_difficulty": job["target_difficulty"], "route": job["route"], "length": job["length"],
                "chain_id": job["chain_id"], "slot_idx": job["slot_idx"], "raw_draft": "",
                "status": "draft_tech_failed", "calls": 1, "tech_failures": 1, "fatal_error": "", "error_detail": f"{type(exc).__name__}:{str(exc)[:120]}",
            }
        with ckpt_lock:
            append_jsonl_0600(draft_ckpt, rec)
        return rec

    _stop_if_budget()
    for start in range(0, len(pending_drafts), gw):
        if fatal_stop_error or _stop_if_budget():
            break
        batch = pending_drafts[start : start + gw]
        if gw == 1:
            for jb in batch:
                rec = _run_draft(jb)
                done_drafts[rec["draft_key"]] = rec
                draft_calls_new += int(rec["calls"])
                draft_failures_new += int(rec["tech_failures"])
                if rec["fatal_error"]:
                    fatal_stop_error = rec["fatal_error"]
                    partial = True
                    break
        else:
            with ThreadPoolExecutor(max_workers=gw) as ex:
                for f in as_completed([ex.submit(_run_draft, jb) for jb in batch]):
                    rec = f.result()
                    done_drafts[rec["draft_key"]] = rec
                    draft_calls_new += int(rec["calls"])
                    draft_failures_new += int(rec["tech_failures"])
                    if rec["fatal_error"] and not fatal_stop_error:
                        fatal_stop_error = rec["fatal_error"]
                        partial = True
        print(f"PROGRESS_V2 round={round_idx} stage=draft done={len(done_drafts)}/{len(draft_jobs)} new_elapsed_s={int(time.time()-new_started_epoch)}", flush=True)
        if _stop_if_budget():
            break

    candidates = _expand_candidates_fixed_pos(draft_jobs, done_drafts, round_idx)

    # Stage 2A: Independent solve ONLY for genuinely never-issued candidates!
    # NEVER re-solve legitimate legacy terminals (`verify_unverified`, `verify_parse_empty`,
    # `verify_answer_only`, `verify_missing_known_answer`, deterministic `draft_*`/`rejected_*`)!
    pending_solve_cands: List[Dict[str, Any]] = []
    for c in candidates:
        if not c["generated"]:
            continue
        ck = c["cand_key"]
        if ck in clean_raw_solves:
            continue
        pv_rec = prior_ver_ledger.get(ck)
        if pv_rec is not None:
            pst = str(pv_rec.get("status") or "")
            if (
                pst in _LEGIT_SOLVER_TERMINALS_NO_BODY
                or pst in _DETERMINISTIC_DRAFT_TERMINALS
                or pst in _DETERMINISTIC_FIXED_REJECT_TERMINALS
                or pst in _CROSS_ITEM_REJECT_TERMINALS
            ):
                continue
        pending_solve_cands.append(c)

    def _run_solve_and_persist(cand: Dict[str, Any]) -> Dict[str, Any]:
        sp = build_independent_solve_prompt(cand["problem"])
        try:
            sol = str(solve_fn(sp, seed=80000 + int(cand["pos_idx"]) * 13))
            rec = {"cand_key": cand["cand_key"], "pos_idx": int(cand["pos_idx"]), "raw_solution": sol, "status": "ok", "calls": 1, "tech_failures": 0, "fatal_error": "", "error_detail": ""}
        except FatalEndpointError as exc:
            rec = {"cand_key": cand["cand_key"], "pos_idx": int(cand["pos_idx"]), "raw_solution": "", "status": "solver_failed", "calls": 1, "tech_failures": 1, "fatal_error": str(exc)[:160], "error_detail": str(exc)[:160]}
        except Exception as exc:
            rec = {"cand_key": cand["cand_key"], "pos_idx": int(cand["pos_idx"]), "raw_solution": "", "status": "solver_failed", "calls": 1, "tech_failures": 1, "fatal_error": "", "error_detail": f"{type(exc).__name__}:{str(exc)[:120]}"}
        with ckpt_lock:
            append_jsonl_0600(raw_solve_ckpt, rec)
        return rec

    _stop_if_budget()
    solve_failed_map: Dict[str, Dict[str, Any]] = {}
    for start in range(0, len(pending_solve_cands), gw):
        if fatal_stop_error or _stop_if_budget():
            break
        batch = pending_solve_cands[start : start + gw]
        if gw == 1:
            for c in batch:
                sr = _run_solve_and_persist(c)
                solve_calls_new += int(sr["calls"])
                solve_failures_new += int(sr["tech_failures"])
                if sr["status"] == "ok":
                    clean_raw_solves[sr["cand_key"]] = {"cand_key": sr["cand_key"], "raw_solution": sr["raw_solution"], "calls": int(sr["calls"]), "source": "new_batch"}
                else:
                    solve_failed_map[sr["cand_key"]] = sr
                if sr["fatal_error"]:
                    fatal_stop_error = sr["fatal_error"]
                    partial = True
                    break
        else:
            with ThreadPoolExecutor(max_workers=gw) as ex:
                for f in as_completed([ex.submit(_run_solve_and_persist, c) for c in batch]):
                    sr = f.result()
                    solve_calls_new += int(sr["calls"])
                    solve_failures_new += int(sr["tech_failures"])
                    if sr["status"] == "ok":
                        clean_raw_solves[sr["cand_key"]] = {"cand_key": sr["cand_key"], "raw_solution": sr["raw_solution"], "calls": int(sr["calls"]), "source": "new_batch"}
                    else:
                        solve_failed_map[sr["cand_key"]] = sr
                    if sr["fatal_error"] and not fatal_stop_error:
                        fatal_stop_error = sr["fatal_error"]
                        partial = True
        print(f"PROGRESS_V2 round={round_idx} stage=solve done={len(clean_raw_solves)}/{sum(1 for c in candidates if c['generated'])} new_elapsed_s={int(time.time()-new_started_epoch)}", flush=True)
        if _stop_if_budget():
            break

    # Stage 2B: Replay dedup + MAIN-THREAD math-verify strictly in original pos_idx order (0..N-1)!
    accepted_v1_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    accepted_v2_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ordered_ver: List[Dict[str, Any]] = []
    verifier_tech_failures = 0
    deferred_replay_items = 0
    for c in candidates:
        ck = c["cand_key"]
        sid = c["source_id"]
        pv_rec = prior_ver_ledger.get(ck)
        if _stop_if_budget():
            deferred_replay_items += 1
            if pv_rec is not None:
                # Inbox #70: NEVER overwrite a known prior terminal/verified record with solver_pending_budget!
                pst_keep = str(pv_rec.get("status") or "")
                keep_row = {**c, **{kk: vv for kk, vv in pv_rec.items() if kk != "_raw_source" and vv is not None}}
                keep_row["status"] = pst_keep
                keep_row["answer_verified"] = (pst_keep == "verified_ready_for_judge")
                keep_row["replay_deferred_budget"] = True
                ordered_ver.append(keep_row)
            else:
                ordered_ver.append({**c, "status": "solver_pending_budget", "answer_verified": False, "homework_solution": "", "solve_calls": 0, "tech_failures": 0, "replay_deferred_budget": True})
            continue
        if not c["generated"]:
            st = "draft_tech_failed" if c["draft_tech_error"] else "not_generated"
            vrec = {**c, "status": st, "answer_verified": False, "homework_solution": "", "solve_calls": 0, "tech_failures": 1 if st == "draft_tech_failed" else 0}
        elif ck in clean_raw_solves:
            sol_entry = clean_raw_solves[ck]
            forb_texts = list(all_forbidden_hw_texts_by_sid.get(sid) or []) + list(global_forbidden_hw_texts)
            if c["version"] == SKILL_V1_NAME:
                v1_forb = forb_texts + [x["homework"] for x in accepted_v1_by_sid.get(sid, [])]
                vr = validate_and_verify_skill_v2_draft(
                    source_id=sid, target_difficulty=c["target_difficulty"], round_idx=round_idx,
                    raw_draft=c["raw_draft"], example_problem=c["example_problem"], example_solution=c["example_solution"],
                    independent_solver_solution=sol_entry["raw_solution"], exclude_sids=exclude_sids,
                    forbidden_hw_texts=v1_forb, verify_fn=verify_fn, require_math_verify=require_math_verify,
                )
            else:
                vr = validate_and_verify_chain_v2_item(
                    source_id=sid, chain_id=c["chain_id"], route=c["route"], depth=c["depth"], round_idx=round_idx,
                    problem=c["problem"], answer=c["answer"], where_copying_fails=c["where_copying_fails"],
                    example_problem=c["example_problem"], example_solution=c["example_solution"],
                    independent_solver_solution=sol_entry["raw_solution"], exclude_sids=exclude_sids,
                    existing_items=accepted_v2_by_sid.get(sid, []), forbidden_texts=forb_texts,
                    verify_fn=verify_fn, require_math_verify=require_math_verify,
                )
            is_ver = vr["status"] == "verified_ready_for_judge"
            tf = int(vr.get("tech_failures") or 0)
            verifier_tech_failures += tf
            vrec = {
                **c, "status": str(vr["status"]), "answer_verified": bool(is_ver),
                "homework_solution": str(vr.get("homework_solution") or ""),
                "solve_calls": int(sol_entry["calls"]), "tech_failures": tf,
            }
            if is_ver:
                entry = {"chain_id": c["chain_id"], "homework": c["problem"]}
                (accepted_v1_by_sid if c["version"] == SKILL_V1_NAME else accepted_v2_by_sid)[sid].append(entry)
        elif pv_rec is not None:
            pst = str(pv_rec.get("status") or "")
            if pst in _CROSS_ITEM_REJECT_TERMINALS:
                # Re-check deterministic rejection under current pos_idx replay!
                if not str(c.get("problem") or "").strip():
                    raise SecurityBoundaryError(f"legacy_body_lost_after_prior_change:{ck}:missing_problem")
                forb_texts = list(all_forbidden_hw_texts_by_sid.get(sid) or []) + list(global_forbidden_hw_texts)
                if c["version"] == SKILL_V1_NAME:
                    from t092_homework_screen.t092_skill_v2 import check_skill_v2_candidate_duplicate
                    dup_now = check_skill_v2_candidate_duplicate(
                        new_problem=c["problem"], example_problem=c["example_problem"],
                        forbidden_texts=forb_texts + [x["homework"] for x in accepted_v1_by_sid.get(sid, [])],
                    )
                else:
                    from t092_homework_screen.t092_skill_chain_v2 import check_chain_v2_duplicate
                    dup_now = check_chain_v2_duplicate(
                        new_problem=c["problem"], new_chain_id=c["chain_id"],
                        example_problem=c["example_problem"], existing_items=accepted_v2_by_sid.get(sid, []),
                        forbidden_texts=forb_texts,
                    )
                if dup_now is None:
                    # Earlier eligibility changed, and legacy discarded this item's body -> STOP & REPORT!
                    raise SecurityBoundaryError(f"legacy_body_lost_after_prior_change:{ck}:prior_status={pst}")
                vrec = {**c, "status": f"rejected_{dup_now}", "answer_verified": False, "homework_solution": "", "solve_calls": int(pv_rec.get("solve_calls") or 0), "tech_failures": 0, "locked_legacy_terminal": True}
            elif pst in _LEGIT_SOLVER_TERMINALS_NO_BODY or pst in _DETERMINISTIC_DRAFT_TERMINALS or pst in _DETERMINISTIC_FIXED_REJECT_TERMINALS:
                vrec = {**c, "status": pst, "answer_verified": False, "homework_solution": "", "solve_calls": int(pv_rec.get("solve_calls") or 0), "tech_failures": 0, "locked_legacy_terminal": True}
            else:
                raise SecurityBoundaryError(f"unexpected_legacy_state_without_body:{ck}:{pst}")
        else:
            sf = solve_failed_map.get(ck)
            if sf is not None:
                vrec = {**c, "status": "solver_failed", "answer_verified": False, "homework_solution": "", "solve_calls": int(sf["calls"]), "tech_failures": 1, "error_detail": str(sf.get("error_detail") or "")}
            else:
                vrec = {**c, "status": "solver_pending_budget", "answer_verified": False, "homework_solution": "", "solve_calls": 0, "tech_failures": 0}
        ordered_ver.append(vrec)
    write_jsonl_0600(ver_ckpt, ordered_ver, allow_overwrite=True)

    # Stage 3 (Inbox #74): Fail closed BEFORE voting on ANY replay status/solution/ticket-binding conflict!
    ver_by_key = {v["cand_key"]: v for v in ordered_ver}
    for ck, pv_rec in prior_ver_ledger.items():
        cur_v = ver_by_key.get(ck)
        if cur_v is None:
            raise SecurityBoundaryError(f"replay_missing_prior_key_before_judge:{ck}")
        if cur_v.get("replay_deferred_budget"):
            continue
        if str(cur_v.get("status") or "") != str(pv_rec.get("status") or ""):
            raise SecurityBoundaryError(f"replay_status_conflict_before_judge:{ck}:{pv_rec.get('status')}!={cur_v.get('status')}")
        if str(pv_rec.get("status") or "") == "verified_ready_for_judge":
            if str(cur_v.get("homework_solution") or "").strip() != str(pv_rec.get("homework_solution") or "").strip():
                raise SecurityBoundaryError(f"replay_solution_conflict_before_judge:{ck}")
    for (ck, vi), amap in ticket_store.items():
        cur_v = ver_by_key.get(ck)
        if cur_v is None:
            raise SecurityBoundaryError(f"ticket_orphan_cand_key:{ck}")
        if not bool(cur_v.get("answer_verified")):
            raise SecurityBoundaryError(f"ticket_item_no_longer_verified:{ck}")
        base_seed = 100 + int(cur_v["pos_idx"]) * 17
        for att, tk in amap.items():
            exp_seed = base_seed + vi * 1009 + int(att) * 9176
            if tk.get("seed") is None or int(tk["seed"]) != exp_seed:
                raise SecurityBoundaryError(f"judge_ticket_seed_mismatch:{ck}|v{vi}|a{att}:got={tk.get('seed')},exp={exp_seed}")
            if str(tk.get("bound_solution") or "").strip() != str(cur_v.get("homework_solution") or "").strip():
                raise SecurityBoundaryError(f"ticket_solution_changed:{ck}|v{vi}|a{att}")

    jw = max(1, int(judge_concurrency))
    ordered_judged: List[Dict[str, Any]] = []
    to_judge_vrec: List[Dict[str, Any]] = []
    for vrec in ordered_ver:
        if not vrec["answer_verified"]:
            continue
        if check_prefilter_similar(vrec["example_problem"], vrec["problem"])["prefilter_hit"]:
            continue
        ck = vrec["cand_key"]
        if any(not _slot_is_complete(ticket_store.get((ck, vi), {}), MAX_PARSE_RETRIES_PER_VOTE) for vi in range(VOTES_PER_PAIR)):
            to_judge_vrec.append(vrec)

    def _fill_missing_tickets(vrec: Dict[str, Any]) -> Dict[str, Any]:
        ck = vrec["cand_key"]
        base_seed = 100 + int(vrec["pos_idx"]) * 17
        cur_sol = str(vrec["homework_solution"])
        prompt = build_judge_prompt(
            example=vrec["example_problem"], example_solution=vrec["example_solution"],
            homework=vrec["problem"], homework_solution=cur_sol, prompt_template=prompt_tpl,
        )
        assert_no_score_keys_in_judge_payload({"prompt": prompt})
        calls_loc, tech_loc, fatal_loc = 0, 0, ""
        item_prefix = f"fill_r{round_idx}|{vrec['homework_id']}"

        def _one_slot(v_idx: int) -> Tuple[int, int, str]:
            att_map = dict(ticket_store.get((ck, v_idx), {}))
            if _slot_is_complete(att_map, MAX_PARSE_RETRIES_PER_VOTE):
                return 0, 0, ""
            c_l, t_l, f_l = 0, 0, ""
            for attempt in range(MAX_PARSE_RETRIES_PER_VOTE + 1):
                if attempt in att_map:
                    if bool(att_map[attempt].get("parse_ok")):
                        break
                    continue
                if attempt > 0 and _stop_if_budget():
                    break
                c_l += 1
                seed = base_seed + v_idx * 1009 + attempt * 9176
                tid = f"{item_prefix}|v{v_idx}|a{attempt}"
                try:
                    raw = str(judge_fn(prompt, seed=seed))
                except FatalEndpointError as exc:
                    t_l += 1
                    f_l = str(exc)[:160]
                    tk = {"cand_key": ck, "source_id": vrec["source_id"], "homework_id": vrec["homework_id"], "pos_idx": int(vrec["pos_idx"]), "bound_solution": cur_sol, "ticket_id": tid, "v_idx": v_idx, "attempt": attempt, "seed": seed, "parse_ok": False, "valid": False, "label": None, "copy_works": None, "failing_step": "", "reason": f"fatal_endpoint:{f_l}", "response_text": ""}
                    with ckpt_lock:
                        append_jsonl_0600(ticket_ckpt, tk)
                    break
                except Exception as exc:
                    t_l += 1
                    tk = {"cand_key": ck, "source_id": vrec["source_id"], "homework_id": vrec["homework_id"], "pos_idx": int(vrec["pos_idx"]), "bound_solution": cur_sol, "ticket_id": tid, "v_idx": v_idx, "attempt": attempt, "seed": seed, "parse_ok": False, "valid": False, "label": None, "copy_works": None, "failing_step": "", "reason": f"tech_failure:{type(exc).__name__}", "response_text": ""}
                    with ckpt_lock:
                        append_jsonl_0600(ticket_ckpt, tk)
                    break
                pv = parse_judge_vote(raw)
                tk = {"cand_key": ck, "source_id": vrec["source_id"], "homework_id": vrec["homework_id"], "pos_idx": int(vrec["pos_idx"]), "bound_solution": cur_sol, "ticket_id": tid, "v_idx": v_idx, "attempt": attempt, "seed": seed, "parse_ok": bool(pv.parse_ok), "valid": bool(pv.valid), "label": pv.label, "copy_works": pv.copy_works, "failing_step": pv.failing_step, "reason": pv.reason, "response_text": raw}
                att_map[attempt] = tk
                with ckpt_lock:
                    append_jsonl_0600(ticket_ckpt, tk)
                    ticket_store.setdefault((ck, v_idx), {})[attempt] = dict(tk)
                if pv.parse_ok:
                    break
            return c_l, t_l, f_l

        vw = max(1, min(int(vote_concurrency), VOTES_PER_PAIR))
        if vw > 1:
            with ThreadPoolExecutor(max_workers=vw) as ex:
                slot_res = list(ex.map(_one_slot, range(VOTES_PER_PAIR)))
        else:
            slot_res = []
            for vi in range(VOTES_PER_PAIR):
                sr = _one_slot(vi)
                slot_res.append(sr)
                if sr[2]:
                    break
        for cl, tl, fl in slot_res:
            calls_loc += cl
            tech_loc += tl
            if fl and not fatal_loc:
                fatal_loc = fl
        return {"cand_key": ck, "calls": calls_loc, "tech_failures": tech_loc, "fatal_error": fatal_loc}

    _stop_if_budget()
    j_tech_by_ck: Dict[str, int] = defaultdict(int)
    j_fatal_by_ck: Dict[str, str] = {}
    for start in range(0, len(to_judge_vrec), jw):
        if fatal_stop_error or _stop_if_budget():
            break
        batch = to_judge_vrec[start : start + jw]
        if jw == 1:
            for vr in batch:
                jr = _fill_missing_tickets(vr)
                judge_calls_new += int(jr["calls"])
                judge_tech_new += int(jr["tech_failures"])
                j_tech_by_ck[jr["cand_key"]] += int(jr["tech_failures"])
                if jr["fatal_error"]:
                    j_fatal_by_ck[jr["cand_key"]] = jr["fatal_error"]
                    fatal_stop_error = jr["fatal_error"]
                    partial = True
                    break
        else:
            with ThreadPoolExecutor(max_workers=jw) as ex:
                for f in as_completed([ex.submit(_fill_missing_tickets, vr) for vr in batch]):
                    jr = f.result()
                    judge_calls_new += int(jr["calls"])
                    judge_tech_new += int(jr["tech_failures"])
                    j_tech_by_ck[jr["cand_key"]] += int(jr["tech_failures"])
                    if jr["fatal_error"]:
                        j_fatal_by_ck[jr["cand_key"]] = jr["fatal_error"]
                        if not fatal_stop_error:
                            fatal_stop_error = jr["fatal_error"]
                            partial = True
        print(f"PROGRESS_V2 round={round_idx} stage=judge_wave end={min(len(to_judge_vrec), start+jw)}/{len(to_judge_vrec)} new_elapsed_s={int(time.time()-new_started_epoch)}", flush=True)
        if _stop_if_budget():
            break

    # Assemble judged rows deterministically from clean per-ticket store
    for vrec in ordered_ver:
        ck = vrec["cand_key"]
        base = {
            "cand_key": ck, "pos_idx": int(vrec["pos_idx"]), "round_idx": round_idx,
            "version": vrec["version"], "version_order": int(vrec["version_order"]),
            "order_idx": int(vrec["order_idx"]), "depth": int(vrec["depth"]), "slot_idx": int(vrec["slot_idx"]),
            "source_id": vrec["source_id"], "homework_id": vrec["homework_id"],
            "example_band": vrec["example_band"], "example_band_source": vrec["example_band_source"],
            "target_difficulty": vrec["target_difficulty"], "route": vrec["route"], "length": vrec["length"], "chain_id": vrec["chain_id"],
            "generated": bool(vrec["generated"]), "answer_verified": bool(vrec["answer_verified"]), "verify_status": str(vrec["status"]),
            "sent_to_judge": False, "prefilter_hit": False, "outcome": str(vrec["status"]),
            "vote_tickets": [], "vote_counts": {}, "valid_vote_count": 0, "invalid_cd_votes": 0,
            "parse_failed_votes": 0, "calls": 0, "retries": 0, "parse_failures": 0, "tech_failures": 0, "fatal_error": "",
        }
        if not vrec["answer_verified"]:
            ordered_judged.append(base)
            continue
        if check_prefilter_similar(vrec["example_problem"], vrec["problem"])["prefilter_hit"]:
            ordered_judged.append({**base, "prefilter_hit": True, "outcome": "prefilter_dropped"})
            continue
        all_tks: List[Dict[str, Any]] = []
        final_pvs = []
        incomplete_slots, retries, parse_failures = 0, 0, 0
        for vi in range(VOTES_PER_PAIR):
            amap = ticket_store.get((ck, vi), {})
            if not _slot_is_complete(amap, MAX_PARSE_RETRIES_PER_VOTE):
                incomplete_slots += 1
            pv, tlist = _slot_final_vote(amap, MAX_PARSE_RETRIES_PER_VOTE)
            all_tks.extend(tlist)
            for t in tlist:
                if int(t["attempt"]) > 0:
                    retries += 1
                if not bool(t.get("parse_ok")):
                    parse_failures += 1
            if pv is not None:
                final_pvs.append(pv)
        agg = aggregate_votes(final_pvs)
        tf_item = int(j_tech_by_ck.get(ck, 0))
        fe_item = str(j_fatal_by_ck.get(ck, ""))
        if fe_item or tf_item > 0:
            outcome = "failed" if agg.get("final_label") is None else str(agg["final_label"])
        elif incomplete_slots > 0:
            outcome = "judge_pending_budget"
        elif agg.get("final_label") in LABELS:
            outcome = str(agg["final_label"])
        else:
            outcome = "no_majority"
        ordered_judged.append({
            **base, "sent_to_judge": bool(all_tks), "outcome": outcome,
            "vote_tickets": all_tks, "vote_counts": agg["vote_counts"],
            "valid_vote_count": int(agg["valid_vote_count"]), "invalid_cd_votes": int(agg["invalid_cd_votes"]),
            "parse_failed_votes": int(agg["parse_failed_votes"]),
            "calls": len(all_tks), "retries": retries, "parse_failures": parse_failures,
            "tech_failures": tf_item, "fatal_error": fe_item, "incomplete_slots": incomplete_slots,
        })
    write_jsonl_0600(judge_ckpt, ordered_judged, allow_overwrite=True)

    # Stage 4: Deterministic slot-2 lock & global exact-text dedup
    new_cd_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for jr in ordered_judged:
        if jr["answer_verified"] and jr["outcome"] in KEEP_LABELS:
            vrec = ver_by_key[jr["cand_key"]]
            new_cd_by_sid[jr["source_id"]].append({
                "homework_id": jr["homework_id"], "problem": vrec["problem"], "solution": vrec["homework_solution"], "answer": vrec["answer"],
                "grade_label": jr["outcome"], "source_type": "self_built",
                "origin": "supplement_skill_v2" if jr["version"] == SKILL_V1_NAME else "supplement_chain_v2",
                "is_old_reused": False, "version": jr["version"], "version_order": jr["version_order"],
                "order_idx": jr["order_idx"], "depth": jr["depth"], "slot_idx": jr["slot_idx"],
                "chain_id": jr["chain_id"], "route": jr["route"], "length": jr["length"], "target_difficulty": jr["target_difficulty"],
                "difficulty": "unmeasured", "difficulty_source": "pending_8_try_full_solution",
                "example_band": jr["example_band"], "example_band_source": jr["example_band_source"], "round_idx": round_idx,
            })

    global_handoff_norms: Set[str] = set()
    for pr in prior_paired_rows:
        for ph in pr.get("homeworks") or []:
            pn = normalize_t023_text(ph.get("problem") or "")
            if pn:
                global_handoff_norms.add(pn)
    for tr in target_rows:
        if tr.get("homeworks"):
            sn = normalize_t023_text(tr["homeworks"][0].get("problem") or "")
            if sn:
                global_handoff_norms.add(sn)

    newly_paired_rows: List[Dict[str, Any]] = []
    still_single_rows: List[Dict[str, Any]] = []
    full_inv_rows: List[Dict[str, Any]] = []
    slot2_from_v1, slot2_from_v2 = 0, 0
    locked_slot2_by_version: Counter = Counter()

    for row in sorted(target_rows, key=lambda r: str(r["source_id"])):
        sid = str(row["source_id"])
        slot1 = dict(row["homeworks"][0])
        slot1["slot_role"] = "main_exam_1"
        cands_cd = sorted(new_cd_by_sid.get(sid, []), key=lambda x: (int(x["version_order"]), int(x["order_idx"]), int(x["depth"]), int(x["slot_idx"])))
        slot1_cid = str(slot1.get("chain_id") or "").strip()
        slot1_norm = normalize_t023_text(slot1.get("problem") or "")
        slot2: Optional[Dict[str, Any]] = None
        extras: List[Dict[str, Any]] = []
        kept_for_cross_dedup = [{"chain_id": slot1_cid, "homework": str(slot1.get("problem") or "")}]
        seen_hw_ids = {str(slot1.get("homework_id") or "")}
        seen_norms = {slot1_norm} if slot1_norm else set()
        for cand in cands_cd:
            cid = str(cand.get("chain_id") or "").strip()
            hid = str(cand.get("homework_id") or "")
            prob = str(cand.get("problem") or "")
            pnorm = normalize_t023_text(prob)
            if not pnorm or hid in seen_hw_ids or pnorm in seen_norms or pnorm in global_handoff_norms:
                continue
            if slot2 is None:
                if slot1_cid and cid and cid == slot1_cid:
                    extras.append({**cand, "slot_role": "extra_qualified_inventory"})
                else:
                    slot2 = {**cand, "slot_role": "main_exam_2"}
                kept_for_cross_dedup.append({"chain_id": cid, "homework": prob})
                seen_hw_ids.add(hid); seen_norms.add(pnorm); global_handoff_norms.add(pnorm)
            else:
                is_dup = False
                for pk in kept_for_cross_dedup:
                    pcid = str(pk.get("chain_id") or "").strip()
                    if cid and pcid and cid == pcid:
                        continue
                    if check_prefilter_similar(str(pk.get("homework") or ""), prob)["prefilter_hit"]:
                        is_dup = True
                        break
                if not is_dup:
                    extras.append({**cand, "slot_role": "extra_qualified_inventory"})
                    kept_for_cross_dedup.append({"chain_id": cid, "homework": prob})
                    seen_hw_ids.add(hid); seen_norms.add(pnorm); global_handoff_norms.add(pnorm)
        if slot2 is not None:
            assert_main_exam_distinct_chains([slot1, slot2])
            if slot2["version"] == SKILL_V1_NAME:
                slot2_from_v1 += 1
            else:
                slot2_from_v2 += 1
            locked_slot2_by_version[slot2["version"]] += 1
            all_hws = [slot1, slot2] + extras
            newly_paired_rows.append({
                **row, "batch_origin": f"fill_v2_r{round_idx}", "homeworks": all_hws,
                "main_exam_1_id": slot1["homework_id"], "main_exam_2_id": slot2["homework_id"],
                "main_exam_order": [slot1["homework_id"], slot2["homework_id"]],
                "main_exam_origins": [slot1.get("origin"), slot2.get("origin")],
                "slot2_version": slot2["version"], "slot2_chain_id": slot2.get("chain_id", ""),
                "example_band": band_by_sid[sid]["band"], "example_band_source": band_by_sid[sid]["source"],
            })
            for h in all_hws:
                full_inv_rows.append({"source_id": sid, "split": "train", "batch_origin": f"fill_v2_r{round_idx}", **h})
        else:
            still_single_rows.append(dict(row))
            full_inv_rows.append({"source_id": sid, "split": "train", "batch_origin": "single_slot1_retained", **slot1})

    by_version: Dict[str, Dict[str, Any]] = {}
    for vname in (SKILL_V1_NAME, SKILL_CHAIN_V2_NAME):
        vc = [c for c in candidates if c["version"] == vname]
        vj = [j for j in ordered_judged if j["version"] == vname]
        sent = sum(1 for j in vj if j["sent_to_judge"])
        oc = Counter(str(j["outcome"]) for j in vj if j["sent_to_judge"])
        cd = int(oc.get("C", 0)) + int(oc.get("D", 0))
        by_version[vname] = {
            "planned_positions": len(target_rows) * 6, "generated": sum(1 for c in vc if c["generated"]),
            "ans_verified": sum(1 for j in vj if j["answer_verified"]),
            "prefilter_dropped": sum(1 for j in vj if j["prefilter_hit"]),
            "dedup_or_rule_rejected": sum(1 for j in vj if str(j["verify_status"]).startswith("rejected_")),
            "sent_to_judge": sent, "A": int(oc.get("A", 0)), "B": int(oc.get("B", 0)),
            "C": int(oc.get("C", 0)), "D": int(oc.get("D", 0)), "E": int(oc.get("E", 0)),
            "no_majority": int(oc.get("no_majority", 0)), "failed": int(oc.get("failed", 0)),
            "cd_count": cd, "cd_rate": f"{round(100.0 * cd / sent, 1)}%" if sent else "NA",
            "problems_with_cd": len({j["source_id"] for j in vj if j["answer_verified"] and j["outcome"] in KEEP_LABELS}),
            "locked_as_slot2": int(locked_slot2_by_version.get(vname, 0)),
        }

    overlap = len({str(r["source_id"]) for r in list(prior_paired_rows) + newly_paired_rows + still_single_rows} & exclude_sids)
    if overlap != 0:
        raise SecurityBoundaryError(f"train_dev_overlap_detected:{overlap}")

    v1_pairable: Set[str] = set()
    v2_pairable: Set[str] = set()
    for row in target_rows:
        sid = str(row["source_id"])
        s1 = row["homeworks"][0]
        s1_id, s1_cid, s1_norm = str(s1.get("homework_id") or ""), str(s1.get("chain_id") or "").strip(), normalize_t023_text(s1.get("problem") or "")
        for cand in new_cd_by_sid.get(sid, []):
            if cand["homework_id"] == s1_id or normalize_t023_text(cand["problem"]) == s1_norm:
                continue
            if s1_cid and cand.get("chain_id") and cand["chain_id"] == s1_cid:
                continue
            (v1_pairable if cand["version"] == SKILL_V1_NAME else v2_pairable).add(sid)

    unresolved_draft_tech = sum(1 for d in done_drafts.values() if int(d.get("tech_failures") or 0) > 0 or str(d.get("status") or "") == "draft_tech_failed" or bool(d.get("fatal_error")))
    unresolved_ver_tech = sum(1 for v in ordered_ver if int(v.get("tech_failures") or 0) > 0 or str(v.get("status") or "") in _TECH_FAIL_STATUSES)
    unresolved_judge_tech = sum(1 for j in ordered_judged if int(j.get("tech_failures") or 0) > 0 or str(j.get("outcome") or "") == "failed" or bool(j.get("fatal_error")))
    incomplete_judge_items = sum(1 for j in ordered_judged if int(j.get("incomplete_slots") or 0) > 0)
    pending_solve_items = sum(1 for v in ordered_ver if str(v.get("status") or "") == "solver_pending_budget")

    hit_final, rsn_final, _ = _check_budget(
        new_started_epoch=new_started_epoch, max_batch_wall_seconds=max_batch_wall_seconds,
        hard_deadline_epoch=hard_deadline_epoch, safety_reserve_seconds=safety_reserve_seconds,
    )
    if hit_final:
        partial = True
        if not budget_stop_reason:
            budget_stop_reason = rsn_final

    any_unresolved_tech = bool(unresolved_draft_tech > 0 or unresolved_ver_tech > 0 or unresolved_judge_tech > 0 or draft_failures_new > 0 or solve_failures_new > 0 or verifier_tech_failures > 0 or judge_tech_new > 0)
    j_calls = sum(int(j["calls"]) for j in ordered_judged)
    j_retries = sum(int(j["retries"]) for j in ordered_judged)
    sent_total = sum(1 for j in ordered_judged if j["sent_to_judge"])
    vote_slots = sent_total * VOTES_PER_PAIR
    total_paired_after = len(prior_paired_rows) + len(newly_paired_rows)

    reconcile_ok = (
        len(done_drafts) == len(draft_jobs)
        and len(ordered_judged) == len(candidates)
        and pending_solve_items == 0
        and deferred_replay_items == 0
        and incomplete_judge_items == 0
        and (j_calls - j_retries == vote_slots)
        and not any_unresolved_tech
        and not partial
    )
    if fatal_stop_error:
        status, rc = f"T092_FILL_V2_R{round_idx}_ABORTED_FATAL_ENDPOINT", 1
    elif partial:
        status, rc = f"T092_FILL_V2_R{round_idx}_PARTIAL_BUDGET", 2
    elif any_unresolved_tech or not reconcile_ok:
        status, rc = f"T092_FILL_V2_R{round_idx}_DONE_WITH_TECH_FAILURES", 1
    else:
        status, rc = f"T092_FILL_V2_R{round_idx}_DONE", 0

    formal_ok = bool(rc == 0 and reconcile_ok and not any_unresolved_tech and not partial and not fatal_stop_error and overlap == 0 and total_paired_after <= HARD_MAX_TOTAL_PAIRED)
    new_elapsed_s = round(max(0.0, time.time() - new_started_epoch), 3)

    summary: Dict[str, Any] = {
        "status": status, "rc": rc, "calls": draft_calls_new + solve_calls_new + j_calls,
        "failures": draft_failures_new + solve_failures_new + verifier_tech_failures + judge_tech_new,
        "round_idx": round_idx, "source_batch_id": source_batch_id, "prompt_version": prompt_version,
        "proof_kind": proof["proof_kind"],
        "target_problems": len(target_rows), "planned_positions_total": len(target_rows) * 12,
        "newly_paired_this_round": len(newly_paired_rows),
        "v1_alone_pairable": len(v1_pairable), "v2_alone_pairable": len(v2_pairable),
        "both_pairable": len(v1_pairable & v2_pairable),
        "v1_only_pairable": len(v1_pairable - v2_pairable), "v2_only_pairable": len(v2_pairable - v1_pairable),
        "slot2_from_v1": slot2_from_v1, "slot2_from_v2": slot2_from_v2,
        "verify_status_counts": dict(sorted(Counter(str(j["verify_status"]) for j in ordered_judged).items())),
        "total_paired_after_round": total_paired_after, "still_single_after_round": len(still_single_rows),
        "formal_handoff_written": formal_ok, "reconcile_ok": reconcile_ok, "train_dev_overlap": overlap,
        "band_distribution": dict(sorted(Counter(str(band_by_sid[str(r["source_id"])]["band"]) for r in target_rows).items())),
        "band_source_distribution": dict(sorted(Counter(str(band_by_sid[str(r["source_id"])]["source"]) for r in target_rows).items())),
        "band_conflict_fallback_count": sum(1 for r in target_rows if band_by_sid[str(r["source_id"])].get("conflict")),
        "our_16_skipped_incomplete": int(our_16_stats.get("skipped_incomplete", 0)),
        "by_version": by_version,
        "vote_accounting": {
            "vote_slots": vote_slots, "calls": j_calls, "retries": j_retries,
            "valid_votes": sum(int(j["valid_vote_count"]) for j in ordered_judged),
            "invalid_cd_votes": sum(int(j["invalid_cd_votes"]) for j in ordered_judged),
            "final_unparsed_votes": sum(int(j["parse_failed_votes"]) for j in ordered_judged),
            "attempt_parse_failures": sum(int(j["parse_failures"]) for j in ordered_judged),
            "tech_failures": judge_tech_new,
        },
        "new_batch_calls": {"draft": draft_calls_new, "solve": solve_calls_new, "judge": judge_calls_new},
        "concurrency_config": {"gen": gw, "judge": jw, "vote": max(1, min(int(vote_concurrency), VOTES_PER_PAIR))},
        "import_stats": {"drafts": import_d_stats, "verify_ledger": import_s_stats, "tickets": import_t_stats},
        "prior_batch_elapsed_s": prior_batch_elapsed_s,
        "new_batch_elapsed_s": new_elapsed_s,
        "total_elapsed_s": round(prior_batch_elapsed_s + new_elapsed_s, 3),
        "budget_stop_reason": budget_stop_reason,
        "pending_solve_items": pending_solve_items,
        "deferred_replay_items": deferred_replay_items,
        "incomplete_judge_items": incomplete_judge_items,
        "unresolved_draft_tech": unresolved_draft_tech,
        "unresolved_ver_tech": unresolved_ver_tech,
        "unresolved_judge_tech": unresolved_judge_tech,
    }
    assert_no_text_leak_in_summary(summary)

    if not formal_ok:
        write_json_0600(rdir / f"fill_r{round_idx}_diag_summary.json", summary, allow_overwrite=True)
        return summary, [], list(target_rows)

    # Inbox #67/#70: if prior round was clean_done, formal frozen manifest MUST exist and locks NEVER change!
    if proof["proof_kind"] == "clean_done":
        prior_formal_p = prior_rdir / f"j002_train_new_paired_r{round_idx}.jsonl"
        if not prior_formal_p.is_file():
            raise SecurityBoundaryError(f"indeterminate_prior_round:missing_clean_done_manifest:r{round_idx}")
        old_locks = {str(r["source_id"]): (str(r.get("main_exam_1_id") or ""), str(r.get("main_exam_2_id") or ""), list(r.get("main_exam_order") or [])) for r in read_jsonl(prior_formal_p)}
        new_locks = {str(r["source_id"]): (str(r.get("main_exam_1_id") or ""), str(r.get("main_exam_2_id") or ""), list(r.get("main_exam_order") or [])) for r in newly_paired_rows}
        if old_locks != new_locks:
            raise SecurityBoundaryError(f"round_frozen_pair_changed:r{round_idx}")

    merged_paired = [dict(r, batch_origin=r.get("batch_origin") or "orig_28") for r in prior_paired_rows] + newly_paired_rows
    write_jsonl_0600(rdir / f"j002_train_new_paired_r{round_idx}.jsonl", newly_paired_rows, allow_overwrite=False)
    write_jsonl_0600(rdir / f"j002_train_merged_paired_r{round_idx}.jsonl", merged_paired, allow_overwrite=False)
    write_jsonl_0600(rdir / f"j002_train_still_single_r{round_idx}.jsonl", still_single_rows, allow_overwrite=False)
    write_jsonl_0600(rdir / f"full_qualified_inventory_r{round_idx}.jsonl", full_inv_rows, allow_overwrite=False)
    write_json_0600(rdir / f"fill_r{round_idx}_summary.json", summary, allow_overwrite=False)
    t_path = rdir / f"fill_r{round_idx}_table_zh.md"
    t_path.write_text(_render_round_markdown(summary), encoding="utf-8")
    os.chmod(str(t_path), 0o600)
    return summary, newly_paired_rows, still_single_rows


def run_fill_single84_v2(
    *,
    single_hw_path: Path,
    existing_two_hw_path: Path,
    calib_lock_path: Path,
    prompt_file_path: Optional[Path],
    exclude_sids: Set[str],
    run_dir: Path,
    prior_run_dir: Path,
    prior_log_path: Optional[Path] = None,
    confirm_prior_stopped: bool = False,
    draft_fn: Callable[..., str],
    solve_fn: Callable[..., str],
    judge_fn: Callable[[str, Optional[int]], str],
    global_forbidden_hw_paths: Sequence[Path] = (),
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    require_math_verify: bool = True,
    expected_batch_id: str = EXPECTED_SOURCE_BATCH_ID,
    expected_single_count: Optional[int] = EXPECTED_SINGLE_COUNT,
    expected_existing_two_count: Optional[int] = EXPECTED_EXISTING_TWO_COUNT,
    target_total_paired: int = TARGET_TOTAL_PAIRED,
    max_rounds: int = MAX_FILL_ROUNDS,
    gen_concurrency: int = 8,
    judge_concurrency: int = 4,
    vote_concurrency: int = 3,
    max_batch_wall_seconds: int = DEFAULT_BATCH_WALL_S,
    hard_deadline_epoch: Optional[float] = None,
    safety_reserve_seconds: int = DEFAULT_SAFETY_RESERVE_S,
    allow_mock_calib: bool = False,
) -> Dict[str, Any]:
    for p in (single_hw_path, existing_two_hw_path, run_dir, prior_run_dir):
        assert_not_test_path(p)
    if not exclude_sids:
        raise SecurityBoundaryError("exclude_sids_required")
    if int(max_batch_wall_seconds) <= 0 or int(max_batch_wall_seconds) > HARD_MAX_BATCH_WALL_S:
        raise ValueError(f"max_batch_wall_seconds_out_of_range:{max_batch_wall_seconds}")
    if not confirm_prior_stopped:
        raise SecurityBoundaryError("confirm_prior_stopped_required_for_import")
    if run_dir.resolve() == prior_run_dir.resolve() or _is_subpath(run_dir, prior_run_dir) or _is_subpath(prior_run_dir, run_dir):
        raise SecurityBoundaryError("run_dir_must_be_disjoint_from_prior_run_dir")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"v2_run_dir_must_be_fresh:{run_dir}")

    prompt_tpl, _ = _verify_and_load_locked_prompt(calib_lock_path, prompt_file_path, expected_prompt_version="v1", allow_mock_calib=allow_mock_calib)
    single_rows = read_jsonl(single_hw_path)
    existing_two = read_jsonl(existing_two_hw_path)
    if expected_single_count is not None and len(single_rows) != int(expected_single_count):
        raise SecurityBoundaryError(f"single_count_mismatch:{len(single_rows)}!={expected_single_count}")
    if expected_existing_two_count is not None and len(existing_two) != int(expected_existing_two_count):
        raise SecurityBoundaryError(f"existing_two_count_mismatch:{len(existing_two)}!={expected_existing_two_count}")

    two_sids: Set[str] = set()
    for r in existing_two:
        sid = str(r.get("source_id") or "").strip()
        if not sid or sid in two_sids or sid in exclude_sids or (expected_batch_id and str(r.get("run_batch_id") or "") != str(expected_batch_id)):
            raise SecurityBoundaryError(f"invalid_existing_two:{sid}")
        two_sids.add(sid)

    single_sids: Set[str] = set()
    forb_hw_by_sid: Dict[str, List[str]] = {}
    for r in single_rows:
        sid = str(r.get("source_id") or "").strip()
        hws = r.get("homeworks") or []
        if not sid or sid in single_sids or sid in two_sids or sid in exclude_sids or (expected_batch_id and str(r.get("run_batch_id") or "") != str(expected_batch_id)):
            raise SecurityBoundaryError(f"invalid_single_row:{sid}")
        if len(hws) != 1 or str(hws[0].get("grade_label") or "").upper() not in KEEP_LABELS:
            raise SecurityBoundaryError(f"single_invalid_slot1:{sid}")
        single_sids.add(sid)
        forb_hw_by_sid[sid] = [str(hws[0].get("problem") or "")]

    snap_prior, prior_batch_elapsed_s, prior_tmeta = _load_prior_snapshot_readonly(prior_run_dir, str(expected_batch_id or ""), single_sids)
    band_by_sid = {str(k): dict(v, lengths=tuple(v["lengths"])) for k, v in snap_prior["band_by_sid"].items()}
    our_16_stats = dict(snap_prior.get("our_16_stats") or {})

    # Inbox #74: Detect Round-2 provenance BEFORE creating fresh run_dir; NEVER treat missing Round 2 as not_started!
    prior_ov_p = prior_run_dir / "fill_overall_summary.json"
    prior_ov_rounds = int(json.loads(prior_ov_p.read_text(encoding="utf-8")).get("rounds_executed") or 0) if prior_ov_p.is_file() else 0
    prior_r2_prov_p = prior_run_dir / "round_2_provenance.json"
    prior_r2_prov = json.loads(prior_r2_prov_p.read_text(encoding="utf-8")) if prior_r2_prov_p.is_file() else {}
    prior_r2_dir = prior_run_dir / "round_2"
    r2_ever_started = bool(prior_r2_dir.exists() or prior_ov_rounds >= 2 or bool(prior_r2_prov.get("round_2_ever_started")) or bool(snap_prior.get("round_2_ever_started")))
    if r2_ever_started and not prior_r2_dir.is_dir():
        raise SecurityBoundaryError("indeterminate_prior_round:round_2_evidence_missing_cannot_assume_not_started")

    # Validate Round 1 proof + clean_done formal artifacts BEFORE creating fresh run_dir so indeterminate runs leave zero debris!
    r1_proof_pre = _parse_prior_round_proof(
        prior_run_dir=prior_run_dir, prior_log_path=prior_log_path,
        round_idx=1, expected_batch_id=str(expected_batch_id or ""),
    )
    _assert_clean_done_round_artifacts(prior_rdir=prior_run_dir / "round_1", round_idx=1, proof=r1_proof_pre)

    run_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(str(run_dir), 0o700)
    new_started_epoch = float(time.time())
    write_json_0600(run_dir / "band_snapshot_frozen.json", {
        "source_batch_id": str(expected_batch_id or ""),
        "prior_run_dir_name": prior_run_dir.name,
        "prior_batch_elapsed_s": prior_batch_elapsed_s,
        "prior_timing_meta": prior_tmeta,
        "batch_started_epoch": new_started_epoch,
        "our_16_stats": our_16_stats,
        "round_2_ever_started": r2_ever_started,
        "band_by_sid": {k: {**v, "lengths": list(v["lengths"])} for k, v in sorted(band_by_sid.items())},
    }, allow_overwrite=False)

    def _preserve_r2_provenance(reason: str) -> None:
        if not r2_ever_started:
            return
        dst_r2 = run_dir / "round_2"
        dst_r2.mkdir(parents=True, exist_ok=True)
        os.chmod(str(dst_r2), 0o700)
        copied: List[str] = []
        for fn in (
            "drafts_r2.jsonl", "raw_solves_r2.jsonl", "legacy_terminals_r2.jsonl",
            "verified_r2.jsonl", "vote_tickets_r2.jsonl", "judged_r2.jsonl",
            "fill_r2_diag_summary.json", "fill_r2_summary.json",
            "j002_train_new_paired_r2.jsonl", "j002_train_merged_paired_r2.jsonl",
            "j002_train_still_single_r2.jsonl", "full_qualified_inventory_r2.jsonl",
        ):
            src_fp = prior_r2_dir / fn
            dst_fp = dst_r2 / fn
            if src_fp.is_file() and not dst_fp.exists():
                dst_fp.write_text(src_fp.read_text(encoding="utf-8"), encoding="utf-8")
                os.chmod(str(dst_fp), 0o600)
                copied.append(fn)
        pres_lines: List[str] = list(prior_r2_prov.get("preserved_r2_log_lines") or [])
        if prior_log_path is not None and prior_log_path.is_file():
            for ln in prior_log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                ls = ln.strip()
                if ls.startswith(("PROGRESS_V2 round=2 ", "PROGRESS_STAGE round=2 ", "status: T092_FILL_V2_R2_", "status: T092_FILL_R2_", "rc_shell:")):
                    pres_lines.append(ls)
        write_json_0600(run_dir / "round_2_provenance.json", {
            "round_2_ever_started": True,
            "preserved_reason": reason,
            "prior_r2_source_dir": str(prior_r2_dir),
            "preserved_files": copied,
            "preserved_r2_log_lines": pres_lines,
        }, allow_overwrite=True)

    global_forb_texts: List[str] = []
    seen_gf: Set[str] = set()
    def _add_gf(t: Any) -> None:
        s = str(t or "").strip()
        if s:
            nt = normalize_t023_text(s)
            if nt and nt not in seen_gf:
                seen_gf.add(nt); global_forb_texts.append(s)
    for r in existing_two:
        for h in r.get("homeworks") or []:
            _add_gf(h.get("problem"))
    for gp in global_forbidden_hw_paths:
        assert_not_test_path(gp)
        if not gp.exists():
            raise FileNotFoundError(f"global_forbidden_hw_missing:{gp}")
        for r in read_jsonl(gp):
            _add_gf(r.get("homework")); _add_gf(r.get("problem"))
            for h in r.get("homeworks") or []:
                if isinstance(h, Mapping):
                    _add_gf(h.get("problem"))

    shared_prev_by_sid = {str(r["source_id"]): [{"problem": str(h.get("problem") or ""), "status": "locked_slot1_cd"} for h in r.get("homeworks") or []] for r in single_rows}
    prior_paired = list(existing_two)
    current_targets = list(single_rows)
    round_summaries: List[Dict[str, Any]] = []

    for r_idx in range(1, min(MAX_FILL_ROUNDS, max(1, int(max_rounds))) + 1):
        if r_idx > 1 and (len(prior_paired) >= int(target_total_paired) or not current_targets):
            break
        if r_idx == 2:
            r2_ever_started = True
            _parse_prior_round_proof(
                prior_run_dir=prior_run_dir, prior_log_path=prior_log_path,
                round_idx=2, expected_batch_id=str(expected_batch_id or ""),
                require_r2_if_started=bool(prior_r2_dir.exists() or prior_ov_rounds >= 2 or bool(prior_r2_prov.get("round_2_ever_started"))),
            )
            write_json_0600(run_dir / "round_2_provenance.json", {
                "round_2_ever_started": True,
                "preserved_reason": "round_2_executed",
                "prior_r2_source_dir": str(prior_r2_dir) if prior_r2_dir.exists() else "",
                "preserved_files": [],
                "preserved_r2_log_lines": list(prior_r2_prov.get("preserved_r2_log_lines") or []),
            }, allow_overwrite=True)
        rs, newly_paired, still_single = _run_one_fill_round_v2(
            round_idx=r_idx, target_rows=current_targets, prior_paired_rows=prior_paired,
            all_forbidden_hw_texts_by_sid=forb_hw_by_sid, global_forbidden_hw_texts=global_forb_texts,
            shared_previous_by_sid=shared_prev_by_sid, band_by_sid=band_by_sid, our_16_stats=our_16_stats,
            exclude_sids=exclude_sids, prompt_tpl=prompt_tpl, prompt_version="v1",
            run_dir=run_dir, prior_run_dir=prior_run_dir, prior_log_path=prior_log_path,
            source_batch_id=str(expected_batch_id or ""),
            draft_fn=draft_fn, solve_fn=solve_fn, judge_fn=judge_fn, verify_fn=verify_fn,
            require_math_verify=require_math_verify, gen_concurrency=gen_concurrency,
            judge_concurrency=judge_concurrency, vote_concurrency=vote_concurrency,
            max_batch_wall_seconds=max_batch_wall_seconds, hard_deadline_epoch=hard_deadline_epoch,
            safety_reserve_seconds=safety_reserve_seconds, new_started_epoch=new_started_epoch,
            prior_batch_elapsed_s=prior_batch_elapsed_s,
        )
        round_summaries.append(rs)
        if not rs.get("formal_handoff_written"):
            if r_idx == 1 and r2_ever_started:
                _preserve_r2_provenance("round_1_stopped_before_round_2_replay")
            break
        r_ver_p = run_dir / f"round_{r_idx}" / f"verified_r{r_idx}.jsonl"
        r_jdg_p = run_dir / f"round_{r_idx}" / f"judged_r{r_idx}.jsonl"
        if not r_ver_p.is_file() or not r_jdg_p.is_file():
            raise SecurityBoundaryError(f"round_feedback_artifacts_missing:r{r_idx}")
        vm = {str(r["cand_key"]): r for r in read_jsonl(r_ver_p)}
        jm = sorted(read_jsonl(r_jdg_p), key=lambda x: int(x.get("pos_idx", 0)))
        for jx in jm:
            vx = vm.get(str(jx["cand_key"])) or {}
            pt = str(vx.get("problem") or "").strip()
            if pt:
                _add_gf(pt); forb_hw_by_sid[str(jx["source_id"])].append(pt)
                vs = str(jx.get("verify_status") or "")
                shared_prev_by_sid[str(jx["source_id"])].append({"problem": pt, "status": str(jx.get("outcome") or ""), "reject_reason": "" if vs == "verified_ready_for_judge" else vs})
        prior_paired = prior_paired + newly_paired
        current_targets = still_single

    last = round_summaries[-1]
    new_finished_epoch = float(time.time())
    new_elapsed_s = round(max(0.0, new_finished_epoch - new_started_epoch), 3)
    snap_cur = json.loads((run_dir / "band_snapshot_frozen.json").read_text(encoding="utf-8"))
    snap_cur["batch_finished_epoch"] = new_finished_epoch
    snap_cur["round_2_ever_started"] = r2_ever_started
    write_json_0600(run_dir / "band_snapshot_frozen.json", snap_cur, allow_overwrite=True)

    out_summary = {
        "status": last["status"], "rc": int(last["rc"]),
        "calls": sum(int(x["calls"]) for x in round_summaries),
        "failures": sum(int(x["failures"]) for x in round_summaries),
        "rounds_executed": len(round_summaries), "orig_two_hw": len(existing_two),
        "total_paired_final": len(prior_paired), "still_single_final": len(current_targets),
        "target_reached_100": len(prior_paired) >= int(target_total_paired),
        "formal_handoff_written": bool(all(x.get("formal_handoff_written") for x in round_summaries)),
        "train_dev_overlap": 0,
        "prior_batch_elapsed_s": prior_batch_elapsed_s,
        "prior_timing_meta": prior_tmeta,
        "new_started_epoch": new_started_epoch,
        "new_finished_epoch": new_finished_epoch,
        "new_batch_elapsed_s": new_elapsed_s,
        "total_elapsed_s": round(prior_batch_elapsed_s + new_elapsed_s, 3),
        "all_rounds_complete": bool(all(x.get("formal_handoff_written") for x in round_summaries)),
        "concurrency_config": {"gen": max(1, min(MAX_GEN_CONCURRENCY, int(gen_concurrency))), "judge": max(1, int(judge_concurrency)), "vote": max(1, min(int(vote_concurrency), VOTES_PER_PAIR))},
        "budget_stop_reason": last.get("budget_stop_reason", ""),
        "last_round_newly_paired": last["newly_paired_this_round"],
        "last_round_v1_alone_pairable": last["v1_alone_pairable"],
        "last_round_v2_alone_pairable": last["v2_alone_pairable"],
        "last_round_both_pairable": last["both_pairable"],
        "last_round_slot2_v1": last["slot2_from_v1"],
        "last_round_slot2_v2": last["slot2_from_v2"],
    }
    assert_no_text_leak_in_summary(out_summary)
    write_json_0600(run_dir / "fill_overall_summary.json", out_summary, allow_overwrite=True)
    return out_summary


def run_fill_single84_v3(**kwargs):
    return run_fill_single84_v2(**kwargs)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="t092_fill_single84_v3", description="Standalone backup v3 filler (Inbox #74 / Review line 209)")
    ap.add_argument("--single-hw-jsonl", required=True)
    ap.add_argument("--existing-two-hw-jsonl", default="")
    ap.add_argument("--prior-run-dir", required=True)
    ap.add_argument("--prior-log-path", default=None)
    ap.add_argument("--audit-prior-only", action="store_true")
    ap.add_argument("--audit-round-idx", type=int, default=1)
    ap.add_argument("--confirm-prior-stopped", action="store_true")
    ap.add_argument("--global-forbidden-hw", default=None)
    ap.add_argument("--calib-lock", default="")
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--exclude-sids", default="")
    ap.add_argument("--run-dir", default="")
    ap.add_argument("--drafter-url", default="http://127.0.0.1:19101")
    ap.add_argument("--drafter-model", default="Qwen3.6-27B")
    ap.add_argument("--judge-url", default="http://127.0.0.1:19110")
    ap.add_argument("--judge-model", default="Qwen4-35B-A3B")
    ap.add_argument("--expected-batch-id", default=EXPECTED_SOURCE_BATCH_ID)
    ap.add_argument("--expected-single-count", type=int, default=EXPECTED_SINGLE_COUNT)
    ap.add_argument("--expected-existing-two-count", type=int, default=EXPECTED_EXISTING_TWO_COUNT)
    ap.add_argument("--target-total-paired", type=int, default=TARGET_TOTAL_PAIRED)
    ap.add_argument("--max-rounds", type=int, default=MAX_FILL_ROUNDS)
    ap.add_argument("--gen-concurrency", type=int, default=8)
    ap.add_argument("--judge-concurrency", type=int, default=4)
    ap.add_argument("--vote-concurrency", type=int, default=3)
    ap.add_argument("--max-batch-wall-seconds", type=int, default=DEFAULT_BATCH_WALL_S)
    ap.add_argument("--hard-deadline-epoch", type=float, default=None)
    ap.add_argument("--safety-reserve-seconds", type=int, default=DEFAULT_SAFETY_RESERVE_S)
    ap.add_argument("--allow-mock-calib", action="store_true")
    ap.add_argument("--skip-require-math-verify", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.audit_prior_only:
            res = audit_prior_run(
                prior_run_dir=Path(args.prior_run_dir),
                prior_log_path=Path(args.prior_log_path) if args.prior_log_path else None,
                expected_batch_id=str(args.expected_batch_id),
                single_hw_path=Path(args.single_hw_jsonl),
                round_idx=int(args.audit_round_idx),
            )
            print(format_machine_summary(res))
            return 0
        if not args.run_dir or not args.existing_two_hw_jsonl or not args.calib_lock or not args.exclude_sids:
            raise ValueError("missing_required_run_args")
        excl = _load_id_union(args.exclude_sids, required=True)
        gf_paths = [Path(p.strip()) for p in str(args.global_forbidden_hw or "").split(",") if p.strip()]
        d_model = _discover_served_model(args.drafter_url, requested_model=str(args.drafter_model or "").strip())
        j_model = _discover_served_model(args.judge_url, requested_model=str(args.judge_model or "").strip())
        d_client = VLLM27BChatClient(args.drafter_url, model=d_model, temperature=0.7, top_p=0.95, max_tokens=4096, enable_thinking=False)
        j_client = VLLMCompletionsClient(args.judge_url, model=j_model, temperature=DEFAULT_TEMPERATURE, top_p=DEFAULT_TOP_P, max_tokens=MAX_TOKENS, enable_thinking=False, stop=QWEN4_STOP_TOKENS)
        res = run_fill_single84_v2(
            single_hw_path=Path(args.single_hw_jsonl),
            existing_two_hw_path=Path(args.existing_two_hw_jsonl),
            calib_lock_path=Path(args.calib_lock),
            prompt_file_path=Path(args.prompt_file) if args.prompt_file else None,
            exclude_sids=excl,
            run_dir=Path(args.run_dir),
            prior_run_dir=Path(args.prior_run_dir),
            prior_log_path=Path(args.prior_log_path) if args.prior_log_path else None,
            confirm_prior_stopped=bool(args.confirm_prior_stopped),
            draft_fn=d_client.complete,
            solve_fn=lambda p, seed=None: d_client.complete(p, seed=seed, temperature=0.0, max_tokens=4096),
            judge_fn=j_client.complete,
            global_forbidden_hw_paths=gf_paths,
            require_math_verify=not bool(args.skip_require_math_verify),
            expected_batch_id=str(args.expected_batch_id),
            expected_single_count=int(args.expected_single_count),
            expected_existing_two_count=int(args.expected_existing_two_count),
            target_total_paired=int(args.target_total_paired),
            max_rounds=int(args.max_rounds),
            gen_concurrency=int(args.gen_concurrency),
            judge_concurrency=int(args.judge_concurrency),
            vote_concurrency=int(args.vote_concurrency),
            max_batch_wall_seconds=int(args.max_batch_wall_seconds),
            hard_deadline_epoch=args.hard_deadline_epoch,
            safety_reserve_seconds=int(args.safety_reserve_seconds),
            allow_mock_calib=bool(args.allow_mock_calib),
        )
        print(format_machine_summary(res))
        return int(res["rc"])
    except FatalEndpointError as exc:
        print(format_machine_summary({"status": "T092_FILL_V2_FATAL_ENDPOINT", "rc": 1, "calls": 0, "failures": 1, "reason": str(exc)[:180]}))
        return 1
    except SecurityBoundaryError as exc:
        print(format_machine_summary({"status": "T092_FILL_V2_SECURITY_BLOCKED", "rc": 4, "calls": 0, "failures": 1, "reason": str(exc)}))
        return 4
    except Exception as exc:
        print(format_machine_summary({"status": "T092_FILL_V2_ERROR", "rc": 5, "calls": 0, "failures": 1, "error_type": type(exc).__name__, "reason": str(exc)[:160]}))
        return 5


if __name__ == "__main__":
    sys.exit(main())
