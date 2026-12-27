"""Separate read-only coverage inventory and deterministic prefix selection + immutable manifest.

Implements Spec Section 2:
  - Inventory and selection are strictly separated.
  - Selection ONLY reads whitelisted prefix-safe fields (`project_prefix_safe_record`),
    NEVER touches posttest scores, dialogue outcomes, or post-fork turns.
  - Deterministic start turn in {2, 4, 6} via SHA-256('T083-v1|42|' + problem_key)[:8] % 3.
  - Rollout ordering via SHA-256('T083-v1|42|' + problem_key + '|' + rollout_idx) ascending.
  - Priority: turn first (from start_turn forward, no backward fallback), then rollout rank.
  - At most 1 locked prefix per problem (<= 100 formal prefixes on Dev-100).
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
)
from training.t070_csbsp_supplement.arm_configs import sha256_canonical_json
from training.t078_state_prompt.arm_configs import T078ArmSpec
from training.t078_state_prompt.memory_and_rollout import (
    create_empty_t078_memory,
    inspect_memory_for_turn,
    update_t078_memory_turn,
)

from .config import (
    FIXED_BRANCH_DIAG,
    MAX_FORMAL_PREFIXES,
    SELECTION_PREFIX,
    SELECTION_SEED,
    START_TURN_POOL,
    T083_BASELINE_T078_ARM_ID,
    T083_BASELINE_T078_COMMIT,
    T083_RUN_VERSION,
    T083_V2_RUN_VERSION,
    V2_BRANCH_SPECS,
    V2_BRANCHES,
    V2_DRAWS_PER_BRANCH,
    V2_MIN_LOCKED_PREFIXES,
    compute_anon_prefix_id,
    compute_frozen_sampling_seed,
    compute_rollout_rank_key,
    compute_start_turn,
    T083GuardError,
    assert_nonempty_problem_text,
    compute_v2_draw_seeds,
    project_prefix_safe_record,
    project_record_up_to_turn,
)
from .replay_and_diag import (
    _extract_transcript_from_record,
    parse_strict_state_diag,
    replay_b2m_prefix_at_turn,
    verify_full_dialogue_replay_against_t078,
)


def inventory_b2m_coverage(
    *,
    raw_records: Sequence[Mapping[str, Any]],
    problem_text_by_id: Mapping[str, str],
    spec: T078ArmSpec,
    tokenizer: Any,
    expected_t078_run_version: Optional[str] = None,
) -> dict[str, Any]:
    """Read-only full-coverage inventory across all problems, rollouts, and teacher turns.

    Returns strictly aggregate / anonymous counts (zero problem text, zero dialogue text).
    Separately audits replay consistency against T-078's logged `memory_telemetry`.
    """
    # Filter to B2M records and detect duplicate (problem_id, rollout_idx) keys
    b2m_records: list[Mapping[str, Any]] = []
    non_b2m_count = 0
    seen_slots: set[tuple[str, int]] = set()
    duplicate_slots: list[str] = []

    for rec in raw_records:
        if str(rec.get("arm_id") or "") != T083_BASELINE_T078_ARM_ID:
            non_b2m_count += 1
            continue
        pid = str(rec.get("problem_id") or rec.get("source_id") or "")
        ridx = int(rec.get("rollout_idx", 0))
        slot = (pid, ridx)
        if slot in seen_slots:
            duplicate_slots.append(f"{pid}::r{ridx}")
            continue
        seen_slots.add(slot)
        b2m_records.append(rec)

    # Sort deterministically for reproducible counters
    b2m_records.sort(
        key=lambda r: (
            str(r.get("problem_id") or r.get("source_id") or ""),
            int(r.get("rollout_idx", 0)),
        )
    )

    problems_seen: set[str] = set()
    rollouts_per_problem: Counter = Counter()

    # Audit counters (replay consistency vs T-078 memory_telemetry)
    replay_audit_ok = 0
    replay_audit_fail = 0
    replay_issue_counts: Counter = Counter()

    # Turn-level mutually exclusive classification (before generating each teacher turn t)
    total_teacher_turns = 0
    turn1_count = 0
    turn2plus_total = 0
    turn2plus_injectable = 0
    turn2plus_missing_memory = 0
    turn2plus_state_diag_status: Counter = Counter()
    turn2plus_valid_diag_dist: Counter = Counter()
    turn2plus_record_age_dist: Counter = Counter()
    turn2plus_eligible_count = 0
    turn2plus_ineligible_reasons: Counter = Counter()
    turn2plus_s_applicable = 0

    # Per-teacher-output tag breakdown (comparable structure to T-077 Table 3.1, clearly labeled B2M)
    output_no_tag_turns = 0
    output_partial_tag_turns = 0
    output_all4_tag_turns = 0

    problems_with_any_eligible_turn: set[str] = set()
    rollouts_with_any_eligible_turn: set[tuple[str, int]] = set()

    for rec in b2m_records:
        pid = str(rec.get("problem_id") or rec.get("source_id") or "")
        ridx = int(rec.get("rollout_idx", 0))
        problems_seen.add(pid)
        rollouts_per_problem[pid] += 1

        audit = verify_full_dialogue_replay_against_t078(raw_record=rec, spec=spec)
        if audit["ok"]:
            replay_audit_ok += 1
        else:
            replay_audit_fail += 1
            for iss in audit["issues"]:
                replay_issue_counts[iss] += 1

        transcript = _extract_transcript_from_record(rec)
        assume_thinking = bool(rec.get("assume_thinking", spec.assume_thinking))
        memory = create_empty_t078_memory()

        # Count teacher output tag completeness + pre-turn state status
        t_idx = 0
        for msg in transcript:
            if msg["role"] != "assistant":
                continue
            t_num = t_idx + 1
            total_teacher_turns += 1
            if t_num == 1:
                turn1_count += 1
            else:
                turn2plus_total += 1
                ms = inspect_memory_for_turn(memory, turn_idx=t_idx, inject_enabled=True)
                if ms["actual_injected"]:
                    turn2plus_injectable += 1
                else:
                    turn2plus_missing_memory += 1
                st_info = parse_strict_state_diag(memory.get("state"))
                turn2plus_state_diag_status[st_info["status"]] += 1

                # Check full prefix eligibility at turn t_num using strictly projected record
                safe_rec = project_prefix_safe_record(rec)
                ptext = problem_text_by_id.get(pid, "")
                rep = replay_b2m_prefix_at_turn(
                    prefix_safe_record=safe_rec,
                    problem_text=ptext,
                    target_teacher_turn=t_num,
                    spec=spec,
                    tokenizer=tokenizer,
                    expected_t078_run_version=expected_t078_run_version,
                )
                if rep["eligible"]:
                    turn2plus_eligible_count += 1
                    problems_with_any_eligible_turn.add(pid)
                    rollouts_with_any_eligible_turn.add((pid, ridx))
                    turn2plus_valid_diag_dist[str(rep["current_diag"])] += 1
                    turn2plus_record_age_dist[str(rep["record_age"])] += 1
                    if rep["s_applicable"]:
                        turn2plus_s_applicable += 1
                else:
                    turn2plus_ineligible_reasons[str(rep["reason"])] += 1

            # Update memory with this teacher turn's thinking for subsequent turns
            sp = split_teacher_thinking_and_visible(
                msg["content"],
                assume_thinking=assume_thinking,
                strip_controls_fn=strip_teacher_controls_local,
            )
            memory, parse_info = update_t078_memory_turn(
                memory, str(sp["thinking"]), turn_number=t_num
            )
            if parse_info["all_4_parsed"]:
                output_all4_tag_turns += 1
            elif parse_info["any_parsed"]:
                output_partial_tag_turns += 1
            else:
                output_no_tag_turns += 1
            t_idx += 1

    return {
        "inventory_version": T083_RUN_VERSION,
        "baseline_t078_commit": T083_BASELINE_T078_COMMIT,
        "non_b2m_records_ignored": int(non_b2m_count),
        "duplicate_slots_detected": duplicate_slots,
        "denominators": {
            "problems_scanned": len(problems_seen),
            "dialogues_scanned": len(b2m_records),
            "total_teacher_turns": int(total_teacher_turns),
            "turn1_turns": int(turn1_count),
            "turn2plus_turns": int(turn2plus_total),
            "turn2plus_injectable_turns": int(turn2plus_injectable),
            "turn2plus_missing_memory_turns": int(turn2plus_missing_memory),
            "turn2plus_eligible_prefixes": int(turn2plus_eligible_count),
            "rollouts_with_any_eligible_prefix": len(rollouts_with_any_eligible_turn),
            "problems_with_any_eligible_prefix": len(problems_with_any_eligible_turn),
            "turn2plus_s_applicable_prefixes": int(turn2plus_s_applicable),
        },
        "teacher_output_tag_partition": {
            "total_teacher_turns": int(total_teacher_turns),
            "no_tag_turns": int(output_no_tag_turns),
            "partial_tag_turns": int(output_partial_tag_turns),
            "all4_tag_turns": int(output_all4_tag_turns),
            "partition_closed": (
                output_no_tag_turns + output_partial_tag_turns + output_all4_tag_turns
                == total_teacher_turns
            ),
        },
        "turn2plus_pre_turn_state_diag_status": dict(sorted(turn2plus_state_diag_status.items())),
        "turn2plus_ineligible_reasons": dict(sorted(turn2plus_ineligible_reasons.items())),
        "turn2plus_valid_non_terminal_diag_dist": dict(sorted(turn2plus_valid_diag_dist.items())),
        "turn2plus_record_age_dist": dict(sorted(turn2plus_record_age_dist.items())),
        "replay_consistency_audit": {
            "dialogues_ok": int(replay_audit_ok),
            "dialogues_failed": int(replay_audit_fail),
            "issue_counts": dict(sorted(replay_issue_counts.items())),
            "raw_request_hash_available": False,
            "provenance_note": (
                f"Reconstructed by version {T083_BASELINE_T078_COMMIT} (T-078 v6 capture_prompt_trace "
                "defaults to False; cannot claim byte-level online request identity without trace)."
            ),
        },
    }


def select_locked_prefixes(
    *,
    raw_records: Sequence[Mapping[str, Any]],
    problem_text_by_id: Mapping[str, str],
    spec: T078ArmSpec,
    tokenizer: Any,
    expected_t078_run_version: Optional[str] = None,
    expected_weight_sha256: Optional[str] = None,
    expected_template_sha256: Optional[str] = None,
    max_prefixes: int = MAX_FORMAL_PREFIXES,
) -> dict[str, Any]:
    """Deterministically select at most 1 fork prefix per problem and build an immutable manifest.

    STRICT ISOLATION:
      - Immediately projects every raw record via `project_prefix_safe_record` BEFORE any
        selection logic runs, guaranteeing zero access to posttest or future outcome fields.
      - Input order invariant: canonically groups and sorts by problem_id and hash rank.
      - Priority: turn first (t = start_turn, start_turn + 1, ..., max_teacher_turns),
        rollout hash ascending second. Never falls back to earlier turns (< start_turn).
    """
    max_teacher_turns = int(spec.max_user_turns) + 1

    # 1. Project all B2M records immediately (hard barrier against posttest/outcome leakage)
    by_problem: dict[str, dict[int, dict[str, Any]]] = {}
    duplicate_slots: list[str] = []
    for raw in raw_records:
        safe = project_prefix_safe_record(raw)
        if str(safe.get("arm_id") or "") != T083_BASELINE_T078_ARM_ID:
            continue
        pid = str(safe.get("problem_id") or safe.get("source_id") or "")
        ridx = int(safe.get("rollout_idx", 0))
        p_map = by_problem.setdefault(pid, {})
        if ridx in p_map:
            duplicate_slots.append(f"{pid}::r{ridx}")
            continue
        p_map[ridx] = safe

    sorted_pids = sorted(by_problem.keys())
    if len(sorted_pids) > int(max_prefixes):
        # Respect max_prefixes cap deterministically if ever given > 100 problems
        sorted_pids = sorted_pids[: int(max_prefixes)]

    selected_entries: list[dict[str, Any]] = []
    unselected_entries: list[dict[str, Any]] = []
    # Keep full internal prefix payloads (for server-side stage 2 execution, NOT for export)
    selected_payloads: dict[str, dict[str, Any]] = {}

    by_start_turn_stats: dict[str, dict[str, int]] = {
        str(st): {"assigned": 0, "selected": 0, "dropped": 0}
        for st in START_TURN_POOL
    }
    drop_reason_counts: Counter = Counter()
    selected_diag_dist: Counter = Counter()
    selected_record_age_dist: Counter = Counter()
    branch_counts = {
        "O_total": 0,
        "M_total": 0,
        "S_applicable": 0,
        "S_not_applicable": 0,
        "C_total": 0,
        "C_same_as_O": 0,
        "C_effective_change": 0,
        "G_total": 0,
        "G_same_as_O": 0,
        "G_effective_change": 0,
    }

    for pid in sorted_pids:
        start_turn = compute_start_turn(pid)
        by_start_turn_stats[str(start_turn)]["assigned"] += 1

        rollout_map = by_problem[pid]
        ranked_rollouts = sorted(
            rollout_map.keys(),
            key=lambda ridx: (compute_rollout_rank_key(pid, ridx), ridx),
        )
        candidate_order = [
            {"rollout_idx": int(ridx), "rank_hash": compute_rollout_rank_key(pid, ridx)}
            for ridx in ranked_rollouts
        ]
        ptext = problem_text_by_id.get(pid, "")

        chosen_rep: Optional[dict[str, Any]] = None
        chosen_ridx: Optional[int] = None
        scan_rejection_reasons: Counter = Counter()

        # Scan turn-first (start_turn .. max_teacher_turns), then rollout rank ascending
        for t in range(start_turn, max_teacher_turns + 1):
            for ridx in ranked_rollouts:
                rep = replay_b2m_prefix_at_turn(
                    prefix_safe_record=rollout_map[ridx],
                    problem_text=ptext,
                    target_teacher_turn=t,
                    spec=spec,
                    tokenizer=tokenizer,
                    expected_t078_run_version=expected_t078_run_version,
                    expected_weight_sha256=expected_weight_sha256,
                    expected_template_sha256=expected_template_sha256,
                )
                if rep["eligible"]:
                    chosen_rep = rep
                    chosen_ridx = ridx
                    break
                scan_rejection_reasons[str(rep["reason"])] += 1
            if chosen_rep is not None:
                break

        if chosen_rep is None or chosen_ridx is None:
            by_start_turn_stats[str(start_turn)]["dropped"] += 1
            # Primary drop reason: most informative non-trivial reason if any, else next_turn_not_reached
            non_len_reasons = {
                k: v for k, v in scan_rejection_reasons.items() if k != "next_turn_not_reached"
            }
            if non_len_reasons:
                primary_reason = sorted(non_len_reasons.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            elif scan_rejection_reasons:
                primary_reason = sorted(scan_rejection_reasons.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            else:
                primary_reason = "no_rollouts"
            drop_reason_counts[primary_reason] += 1
            unselected_entries.append(
                {
                    "problem_id": pid,
                    "start_turn": int(start_turn),
                    "candidate_order": candidate_order,
                    "selected": False,
                    "primary_drop_reason": primary_reason,
                    "scan_rejection_counts": dict(sorted(scan_rejection_reasons.items())),
                }
            )
            continue

        fork_turn = int(chosen_rep["fork_turn"])
        anon_id = compute_anon_prefix_id(pid, chosen_ridx, fork_turn)
        sampling_seed = compute_frozen_sampling_seed(pid, chosen_ridx, fork_turn)
        cur_diag = str(chosen_rep["current_diag"])
        s_app = bool(chosen_rep["s_applicable"])

        c_same = cur_diag == FIXED_BRANCH_DIAG["C"]
        g_same = cur_diag == FIXED_BRANCH_DIAG["G"]

        branch_mask = {
            "O": {"applicable": True, "target_diag": cur_diag, "alias_of": None},
            "M": {"applicable": True, "target_diag": "?", "alias_of": None},
            "S": {
                "applicable": s_app,
                "target_diag": chosen_rep["prior_distinct_diag"],
                "alias_of": None,
                "na_reason": chosen_rep["s_na_reason"],
            },
            "C": {
                "applicable": True,
                "target_diag": FIXED_BRANCH_DIAG["C"],
                "alias_of": "O" if c_same else None,
            },
            "G": {
                "applicable": True,
                "target_diag": FIXED_BRANCH_DIAG["G"],
                "alias_of": "O" if g_same else None,
            },
        }

        distinct_inference_branches = [
            b
            for b in ("O", "M", "S", "C", "G")
            if branch_mask[b]["applicable"] and branch_mask[b]["alias_of"] is None
        ]

        entry = {
            "anon_prefix_id": anon_id,
            "problem_id": pid,
            "rollout_idx": int(chosen_ridx),
            "start_turn": int(start_turn),
            "fork_turn": fork_turn,
            "candidate_order": candidate_order,
            "selected": True,
            "selection_reason": "first_eligible_turn_first_rollout_hash_asc",
            "current_diag": cur_diag,
            "last_diag_provided_turn": int(chosen_rep["last_diag_provided_turn"]),
            "last_diag_changed_turn": chosen_rep["last_diag_changed_turn"],
            "memory_last_updated_turn": chosen_rep["memory_last_updated_turn"],
            "record_age": int(chosen_rep["record_age"]),
            "diag_change_age": chosen_rep["diag_change_age"],
            "same_value_rewrite_count": int(chosen_rep["same_value_rewrite_count"]),
            "diag_value_change_count": int(chosen_rep["diag_value_change_count"]),
            "prior_distinct_diag": chosen_rep["prior_distinct_diag"],
            "prior_distinct_diag_turn": chosen_rep["prior_distinct_diag_turn"],
            "branch_mask": branch_mask,
            "distinct_inference_branches": distinct_inference_branches,
            "distinct_inference_count": len(distinct_inference_branches),
            "remaining_teacher_turns": int(chosen_rep["remaining_teacher_turns"]),
            "prefix_conv_tokens": int(chosen_rep["prefix_conv_tokens"]),
            "remaining_token_budget": int(chosen_rep["remaining_token_budget"]),
            "prompt_tokens_O": int(chosen_rep["prompt_tokens_O"]),
            "sampling_seed": int(sampling_seed),
            "prefix_history_sha256": str(chosen_rep["prefix_history_sha256"]),
            "rendered_prompt_O_sha256": str(chosen_rep["rendered_prompt_O_sha256"]),
            "reconstruction_provenance": str(chosen_rep["reconstruction_provenance"]),
        }
        selected_entries.append(entry)
        selected_payloads[anon_id] = chosen_rep

        by_start_turn_stats[str(start_turn)]["selected"] += 1
        selected_diag_dist[cur_diag] += 1
        selected_record_age_dist[str(chosen_rep["record_age"])] += 1
        branch_counts["O_total"] += 1
        branch_counts["M_total"] += 1
        if s_app:
            branch_counts["S_applicable"] += 1
        else:
            branch_counts["S_not_applicable"] += 1
        branch_counts["C_total"] += 1
        if c_same:
            branch_counts["C_same_as_O"] += 1
        else:
            branch_counts["C_effective_change"] += 1
        branch_counts["G_total"] += 1
        if g_same:
            branch_counts["G_same_as_O"] += 1
        else:
            branch_counts["G_effective_change"] += 1

    manifest_body = {
        "manifest_version": T083_RUN_VERSION,
        "selection_prefix": SELECTION_PREFIX,
        "selection_seed": SELECTION_SEED,
        "baseline_t078_commit": T083_BASELINE_T078_COMMIT,
        "baseline_arm_id": T083_BASELINE_T078_ARM_ID,
        "duplicate_slots_detected": duplicate_slots,
        "summary": {
            "problems_considered": len(sorted_pids),
            "prefixes_selected": len(selected_entries),
            "problems_dropped": len(unselected_entries),
            "by_start_turn": by_start_turn_stats,
            "drop_reason_counts": dict(sorted(drop_reason_counts.items())),
            "selected_diag_dist": dict(sorted(selected_diag_dist.items())),
            "selected_record_age_dist": dict(sorted(selected_record_age_dist.items())),
            "branch_counts": branch_counts,
            "total_logical_next_turn_slots": len(selected_entries) * 5,
            "total_applicable_logical_slots": (
                branch_counts["O_total"]
                + branch_counts["M_total"]
                + branch_counts["S_applicable"]
                + branch_counts["C_total"]
                + branch_counts["G_total"]
            ),
            "total_distinct_next_turn_calls": sum(
                int(e["distinct_inference_count"]) for e in selected_entries
            ),
        },
        "selected_prefixes": selected_entries,
        "unselected_problems": unselected_entries,
    }
    manifest_sha256 = sha256_canonical_json(manifest_body)
    manifest = {
        **manifest_body,
        "manifest_sha256": manifest_sha256,
    }
    return {
        "manifest": manifest,
        "selected_payloads": selected_payloads,
    }


# ===========================================================================
# T-083 v2 Read-Only Inventory & Deterministic Prefix Selection
# ===========================================================================


def inventory_b2m_coverage_v2(
    *,
    raw_records: Sequence[Mapping[str, Any]],
    problem_text_by_id: Mapping[str, str],
    spec: T078ArmSpec,
    tokenizer: Any,
    expected_t078_run_version: Optional[str] = None,
) -> dict[str, Any]:
    """Read-only v2 full-coverage inventory (enforces unique history source [State] line).

    Strictly returns aggregate/anonymous counts (zero problem/dialogue/thinking text).
    """
    b2m_records: list[Mapping[str, Any]] = []
    non_b2m_count = 0
    seen_slots: set[tuple[str, int]] = set()
    duplicate_slots: list[str] = []

    for rec in raw_records:
        if str(rec.get("arm_id") or "") != T083_BASELINE_T078_ARM_ID:
            non_b2m_count += 1
            continue
        pid = str(rec.get("problem_id") or rec.get("source_id") or "")
        ridx = int(rec.get("rollout_idx", 0))
        slot = (pid, ridx)
        if slot in seen_slots:
            duplicate_slots.append(f"{pid}::r{ridx}")
            continue
        seen_slots.add(slot)
        b2m_records.append(rec)

    b2m_records.sort(
        key=lambda r: (
            str(r.get("problem_id") or r.get("source_id") or ""),
            int(r.get("rollout_idx", 0)),
        )
    )

    problems_seen: set[str] = set()
    replay_audit_ok = 0
    replay_audit_fail = 0
    replay_issue_counts: Counter = Counter()

    total_teacher_turns = 0
    turn1_count = 0
    turn2plus_total = 0
    turn2plus_injectable = 0
    turn2plus_missing_memory = 0
    turn2plus_state_diag_status: Counter = Counter()
    turn2plus_v1_eligible_count = 0
    turn2plus_v2_eligible_count = 0
    turn2plus_v2_ineligible_reasons: Counter = Counter()
    turn2plus_valid_diag_dist: Counter = Counter()
    turn2plus_record_age_dist: Counter = Counter()

    output_no_tag_turns = 0
    output_partial_tag_turns = 0
    output_all4_tag_turns = 0

    problems_with_any_v2_eligible: set[str] = set()
    rollouts_with_any_v2_eligible: set[tuple[str, int]] = set()

    for rec in b2m_records:
        pid = str(rec.get("problem_id") or rec.get("source_id") or "")
        ridx = int(rec.get("rollout_idx", 0))
        problems_seen.add(pid)

        audit = verify_full_dialogue_replay_against_t078(raw_record=rec, spec=spec)
        if audit["ok"]:
            replay_audit_ok += 1
        else:
            replay_audit_fail += 1
            for iss in audit["issues"]:
                replay_issue_counts[iss] += 1

        transcript = _extract_transcript_from_record(rec)
        assume_thinking = bool(rec.get("assume_thinking", spec.assume_thinking))
        memory = create_empty_t078_memory()
        ptext = str(problem_text_by_id.get(pid, "") or "").strip()

        t_idx = 0
        for msg in transcript:
            if msg["role"] != "assistant":
                continue
            t_num = t_idx + 1
            total_teacher_turns += 1
            if t_num == 1:
                turn1_count += 1
            else:
                turn2plus_total += 1
                ms = inspect_memory_for_turn(memory, turn_idx=t_idx, inject_enabled=True)
                if ms["actual_injected"]:
                    turn2plus_injectable += 1
                else:
                    turn2plus_missing_memory += 1
                st_info = parse_strict_state_diag(memory.get("state"))
                turn2plus_state_diag_status[st_info["status"]] += 1

                trunc_rec = project_record_up_to_turn(rec, target_teacher_turn=t_num)
                rep = replay_b2m_prefix_at_turn(
                    prefix_safe_record=trunc_rec,
                    problem_text=ptext,
                    target_teacher_turn=t_num,
                    spec=spec,
                    tokenizer=tokenizer,
                    expected_t078_run_version=expected_t078_run_version,
                    require_unique_history_source=True,
                    is_selection_channel=True,
                )
                if rep["eligible"]:
                    turn2plus_v1_eligible_count += 1
                    turn2plus_v2_eligible_count += 1
                    problems_with_any_v2_eligible.add(pid)
                    rollouts_with_any_v2_eligible.add((pid, ridx))
                    turn2plus_valid_diag_dist[str(rep["current_diag"])] += 1
                    turn2plus_record_age_dist[str(rep["record_age"])] += 1
                else:
                    reason = str(rep["reason"])
                    if reason.startswith("history_source_"):
                        turn2plus_v1_eligible_count += 1
                    turn2plus_v2_ineligible_reasons[reason] += 1

            sp = split_teacher_thinking_and_visible(
                msg["content"],
                assume_thinking=assume_thinking,
                strip_controls_fn=strip_teacher_controls_local,
            )
            memory, parse_info = update_t078_memory_turn(
                memory, str(sp["thinking"]), turn_number=t_num
            )
            if parse_info["all_4_parsed"]:
                output_all4_tag_turns += 1
            elif parse_info["any_parsed"]:
                output_partial_tag_turns += 1
            else:
                output_no_tag_turns += 1
            t_idx += 1

    missing_problem_text_ids = sorted(
        pid for pid in problems_seen if not str(problem_text_by_id.get(pid, "") or "").strip()
    )

    return {
        "inventory_version": T083_V2_RUN_VERSION,
        "baseline_t078_commit": T083_BASELINE_T078_COMMIT,
        "non_b2m_records_ignored": int(non_b2m_count),
        "duplicate_slots_detected": duplicate_slots,
        "missing_problem_text_ids": missing_problem_text_ids,
        "denominators": {
            "problems_scanned": len(problems_seen),
            "dialogues_scanned": len(b2m_records),
            "total_teacher_turns": int(total_teacher_turns),
            "turn1_turns": int(turn1_count),
            "turn2plus_turns": int(turn2plus_total),
            "turn2plus_injectable_turns": int(turn2plus_injectable),
            "turn2plus_missing_memory_turns": int(turn2plus_missing_memory),
            "turn2plus_v1_eligible_prefixes": int(turn2plus_v1_eligible_count),
            "turn2plus_eligible_prefixes": int(turn2plus_v2_eligible_count),
            "rollouts_with_any_eligible_prefix": len(rollouts_with_any_v2_eligible),
            "problems_with_any_eligible_prefix": len(problems_with_any_v2_eligible),
        },
        "teacher_output_tag_partition": {
            "total_teacher_turns": int(total_teacher_turns),
            "no_tag_turns": int(output_no_tag_turns),
            "partial_tag_turns": int(output_partial_tag_turns),
            "all4_tag_turns": int(output_all4_tag_turns),
            "partition_closed": (
                output_no_tag_turns + output_partial_tag_turns + output_all4_tag_turns
                == total_teacher_turns
            ),
        },
        "turn2plus_pre_turn_state_diag_status": dict(sorted(turn2plus_state_diag_status.items())),
        "turn2plus_ineligible_reasons": dict(sorted(turn2plus_v2_ineligible_reasons.items())),
        "turn2plus_valid_non_terminal_diag_dist": dict(sorted(turn2plus_valid_diag_dist.items())),
        "turn2plus_record_age_dist": dict(sorted(turn2plus_record_age_dist.items())),
        "replay_consistency_audit": {
            "dialogues_ok": int(replay_audit_ok),
            "dialogues_failed": int(replay_audit_fail),
            "issue_counts": dict(sorted(replay_issue_counts.items())),
            "raw_request_hash_available": False,
            "provenance_note": (
                f"Reconstructed by version {T083_BASELINE_T078_COMMIT} (T-078 v6 capture_prompt_trace "
                "defaults to False; no file hashes recomputed on disk)."
            ),
        },
    }


def select_locked_prefixes_v2(
    *,
    raw_records: Sequence[Mapping[str, Any]],
    problem_text_by_id: Mapping[str, str],
    spec: T078ArmSpec,
    tokenizer: Any,
    expected_t078_run_version: Optional[str] = None,
    expected_weight_sha256: Optional[str] = None,
    expected_template_sha256: Optional[str] = None,
    max_prefixes: int = MAX_FORMAL_PREFIXES,
    min_prefixes: int = V2_MIN_LOCKED_PREFIXES,
    draws_per_branch: int = V2_DRAWS_PER_BRANCH,
) -> dict[str, Any]:
    """Deterministically select at most 1 fork prefix per problem for T-083 v2.

    Inherits exact v1 start-turn hash, rollout rank hash, turn-first scan, and zero-posttest
    projection barrier, PLUS requires a unique history source `[State]` line (Inbox #5 items 2-3).
    Flags `min_prefixes_gate_passed = (prefixes_selected >= min_prefixes)` (default 60).
    """
    max_teacher_turns = int(spec.max_user_turns) + 1

    by_problem: dict[str, dict[int, Mapping[str, Any]]] = {}
    duplicate_slots: list[str] = []
    for raw in raw_records:
        if str(raw.get("arm_id") or "") != T083_BASELINE_T078_ARM_ID:
            continue
        pid = str(raw.get("problem_id") or raw.get("source_id") or "")
        ridx = int(raw.get("rollout_idx", 0))
        p_map = by_problem.setdefault(pid, {})
        if ridx in p_map:
            duplicate_slots.append(f"{pid}::r{ridx}")
            continue
        p_map[ridx] = raw

    sorted_pids = sorted(by_problem.keys())
    if len(sorted_pids) > int(max_prefixes):
        sorted_pids = sorted_pids[: int(max_prefixes)]

    selected_entries: list[dict[str, Any]] = []
    unselected_entries: list[dict[str, Any]] = []
    selected_payloads: dict[str, dict[str, Any]] = {}

    by_start_turn_stats: dict[str, dict[str, int]] = {
        str(st): {"assigned": 0, "selected": 0, "dropped": 0}
        for st in START_TURN_POOL
    }
    drop_reason_counts: Counter = Counter()
    selected_diag_dist: Counter = Counter()
    selected_record_age_dist: Counter = Counter()
    untouched_summary = {
        "prefixes_with_any_untouched_old_diag": 0,
        "prefixes_with_earlier_state_old_diag": 0,
        "prefixes_with_free_text_old_diag": 0,
        "prefixes_with_plan_old_diag": 0,
        "prefixes_with_visible_old_diag": 0,
        "total_earlier_state_old_diag_count": 0,
        "total_free_text_old_diag_turns": 0,
        "total_plan_old_diag_count": 0,
        "total_visible_old_diag_turns": 0,
    }
    branch_merge_summary = {
        "mem_calc_aliased_to_orig": 0,
        "both_calc_aliased_to_orig": 0,
        "mem_concept_aliased_to_orig": 0,
        "both_concept_aliased_to_orig": 0,
    }

    for pid in sorted_pids:
        start_turn = compute_start_turn(pid)
        by_start_turn_stats[str(start_turn)]["assigned"] += 1

        rollout_map = by_problem[pid]
        ranked_rollouts = sorted(
            rollout_map.keys(),
            key=lambda ridx: (compute_rollout_rank_key(pid, ridx), ridx),
        )
        candidate_order = [
            {"rollout_idx": int(ridx), "rank_hash": compute_rollout_rank_key(pid, ridx)}
            for ridx in ranked_rollouts
        ]
        # Inbox #6 item 4: hard stop if problem text is missing or empty!
        ptext = assert_nonempty_problem_text(pid, problem_text_by_id)

        chosen_rep: Optional[dict[str, Any]] = None
        chosen_ridx: Optional[int] = None
        scan_rejection_reasons: Counter = Counter()

        for t in range(start_turn, max_teacher_turns + 1):
            for ridx in ranked_rollouts:
                # Inbox #6 item 6: truncate-first up to current student message,
                # NEVER reading post-fork turns or whole-dialogue template_fallback_count.
                trunc_rec = project_record_up_to_turn(rollout_map[ridx], target_teacher_turn=t)
                rep = replay_b2m_prefix_at_turn(
                    prefix_safe_record=trunc_rec,
                    problem_text=ptext,
                    target_teacher_turn=t,
                    spec=spec,
                    tokenizer=tokenizer,
                    expected_t078_run_version=expected_t078_run_version,
                    expected_weight_sha256=expected_weight_sha256,
                    expected_template_sha256=expected_template_sha256,
                    require_unique_history_source=True,
                    is_selection_channel=True,
                )
                if rep["eligible"]:
                    chosen_rep = rep
                    chosen_ridx = ridx
                    break
                scan_rejection_reasons[str(rep["reason"])] += 1
            if chosen_rep is not None:
                break

        if chosen_rep is None or chosen_ridx is None:
            by_start_turn_stats[str(start_turn)]["dropped"] += 1
            non_len_reasons = {
                k: v for k, v in scan_rejection_reasons.items() if k != "next_turn_not_reached"
            }
            if non_len_reasons:
                primary_reason = sorted(non_len_reasons.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            elif scan_rejection_reasons:
                primary_reason = sorted(scan_rejection_reasons.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            else:
                primary_reason = "no_rollouts"
            drop_reason_counts[primary_reason] += 1
            unselected_entries.append(
                {
                    "problem_id": pid,
                    "start_turn": int(start_turn),
                    "candidate_order": candidate_order,
                    "selected": False,
                    "primary_drop_reason": primary_reason,
                    "scan_rejection_counts": dict(sorted(scan_rejection_reasons.items())),
                }
            )
            continue

        fork_turn = int(chosen_rep["fork_turn"])
        anon_id = compute_anon_prefix_id(pid, chosen_ridx, fork_turn)
        draw_seeds = compute_v2_draw_seeds(pid, chosen_ridx, fork_turn, n_draws=draws_per_branch)
        cur_diag = str(chosen_rep["current_diag"])
        hist_src = chosen_rep["history_source_state"]
        untouched = chosen_rep["untouched_old_diag_counts"]

        # Determine exact identical-input aliases across the 5 v2 branches
        branch_mask: dict[str, dict[str, Any]] = {}
        distinct_branches: list[str] = []
        for b in V2_BRANCHES:
            bs = V2_BRANCH_SPECS[b]
            target = cur_diag if b == "orig" else str(bs["target_diag"])
            alias_of = None
            if b != "orig" and target == cur_diag:
                alias_of = "orig"
                branch_merge_summary[f"{b}_aliased_to_orig"] += 1
            else:
                distinct_branches.append(b)
            branch_mask[b] = {
                "applicable": True,
                "label_zh": bs["label_zh"],
                "edit_memory": bool(bs["edit_memory"]),
                "edit_history": bool(bs["edit_history"]),
                "target_diag": target,
                "alias_of": alias_of,
            }

        n_draws = int(draws_per_branch)
        logical_slots = len(V2_BRANCHES) * n_draws
        distinct_calls = len(distinct_branches) * n_draws

        entry = {
            "anon_prefix_id": anon_id,
            "problem_id": pid,
            "rollout_idx": int(chosen_ridx),
            "start_turn": int(start_turn),
            "fork_turn": fork_turn,
            "candidate_order": candidate_order,
            "selected": True,
            "selection_reason": "v2_first_eligible_with_unique_history_source_state",
            "current_diag": cur_diag,
            "last_diag_provided_turn": int(chosen_rep["last_diag_provided_turn"]),
            "history_source_turn": int(hist_src["source_turn"]),
            "history_source_message_index": int(hist_src["message_index"]),
            "last_diag_changed_turn": chosen_rep["last_diag_changed_turn"],
            "memory_last_updated_turn": chosen_rep["memory_last_updated_turn"],
            "record_age": int(chosen_rep["record_age"]),
            "diag_change_age": chosen_rep["diag_change_age"],
            "same_value_rewrite_count": int(chosen_rep["same_value_rewrite_count"]),
            "diag_value_change_count": int(chosen_rep["diag_value_change_count"]),
            "untouched_old_diag_counts": untouched,
            "branch_mask": branch_mask,
            "distinct_inference_branches": distinct_branches,
            "distinct_branch_count": len(distinct_branches),
            "draws_per_branch": n_draws,
            "draw_seeds": draw_seeds,
            "logical_slots": logical_slots,
            "distinct_teacher_calls": distinct_calls,
            "merged_calls_saved": logical_slots - distinct_calls,
            "remaining_teacher_turns": int(chosen_rep["remaining_teacher_turns"]),
            "prefix_conv_tokens": int(chosen_rep["prefix_conv_tokens"]),
            "remaining_token_budget": int(chosen_rep["remaining_token_budget"]),
            "prompt_tokens_O": int(chosen_rep["prompt_tokens_O"]),
            "prefix_history_sha256": str(chosen_rep["prefix_history_sha256"]),
            "rendered_prompt_O_sha256": str(chosen_rep["rendered_prompt_O_sha256"]),
            "reconstruction_provenance": str(chosen_rep["reconstruction_provenance"]),
        }
        if ptext not in str(chosen_rep.get("teacher_sys_O") or ""):
            raise T083GuardError(
                f"HARD STOP: Stored teacher_sys_O does not contain problem_text for problem_id={pid!r}"
            )
        selected_entries.append(entry)
        selected_payloads[anon_id] = chosen_rep

        by_start_turn_stats[str(start_turn)]["selected"] += 1
        selected_diag_dist[cur_diag] += 1
        selected_record_age_dist[str(chosen_rep["record_age"])] += 1

        if untouched["has_any_untouched_old_diag"]:
            untouched_summary["prefixes_with_any_untouched_old_diag"] += 1
        if untouched["has_earlier_state_old_diag"]:
            untouched_summary["prefixes_with_earlier_state_old_diag"] += 1
        if untouched["has_free_text_old_diag"]:
            untouched_summary["prefixes_with_free_text_old_diag"] += 1
        if untouched["has_plan_old_diag"]:
            untouched_summary["prefixes_with_plan_old_diag"] += 1
        if untouched["has_visible_old_diag"]:
            untouched_summary["prefixes_with_visible_old_diag"] += 1
        untouched_summary["total_earlier_state_old_diag_count"] += int(
            untouched["earlier_state_old_diag_count"]
        )
        untouched_summary["total_free_text_old_diag_turns"] += int(
            untouched["thinking_free_text_old_diag_turns"]
        )
        untouched_summary["total_plan_old_diag_count"] += int(
            untouched["plan_history_old_diag_count"] + untouched["plan_memory_old_diag_count"]
        )
        untouched_summary["total_visible_old_diag_turns"] += int(
            untouched["visible_teacher_old_diag_turns"] + untouched["student_old_diag_turns"]
        )

    total_logical = sum(int(e["logical_slots"]) for e in selected_entries)
    total_distinct = sum(int(e["distinct_teacher_calls"]) for e in selected_entries)
    min_gate_passed = len(selected_entries) >= int(min_prefixes)

    manifest_body = {
        "manifest_version": T083_V2_RUN_VERSION,
        "protocol_version": "v2",
        "selection_prefix": SELECTION_PREFIX,
        "selection_seed": SELECTION_SEED,
        "baseline_t078_commit": T083_BASELINE_T078_COMMIT,
        "baseline_arm_id": T083_BASELINE_T078_ARM_ID,
        "duplicate_slots_detected": duplicate_slots,
        "summary": {
            "problems_considered": len(sorted_pids),
            "prefixes_selected": len(selected_entries),
            "problems_dropped": len(unselected_entries),
            "min_prefixes_required": int(min_prefixes),
            "min_prefixes_gate_passed": bool(min_gate_passed),
            "draws_per_branch": int(draws_per_branch),
            "branches": list(V2_BRANCHES),
            "by_start_turn": by_start_turn_stats,
            "drop_reason_counts": dict(sorted(drop_reason_counts.items())),
            "selected_diag_dist": dict(sorted(selected_diag_dist.items())),
            "selected_record_age_dist": dict(sorted(selected_record_age_dist.items())),
            "branch_merge_summary": branch_merge_summary,
            "untouched_old_diag_summary": untouched_summary,
            "total_logical_slots": int(total_logical),
            "total_distinct_teacher_calls": int(total_distinct),
            "total_merged_calls_saved": int(total_logical - total_distinct),
        },
        "selected_prefixes": selected_entries,
        "unselected_problems": unselected_entries,
    }
    manifest_sha256 = sha256_canonical_json(manifest_body)
    manifest = {
        **manifest_body,
        "manifest_sha256": manifest_sha256,
    }
    return {
        "manifest": manifest,
        "selected_payloads": selected_payloads,
    }
