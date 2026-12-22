"""Distance definitions, blind evaluation A/B exporters, leakage guards, and agreement/calibration metrics.

Implements Spec Section 4:
  - Two distinct, non-interchangeable distance metrics:
      1. Record Age (`record_age`): fork_turn - last_diag_provided_turn
         (NOT memory['last_updated_turn']).
      2. Relevant Error Gap (`relevant_error_gap`): number of subsequent student utterances
         after the most recent student utterance containing the current relevant error.
         Latest student utterance = 0; one turn earlier = 1; >= 2 = far.
         'no_relevant_error' and 'unlocatable' reported separately.
  - Blind Evaluator A: sees ONLY original problem + pre-fork visible student/teacher turns.
    Locks needed allowed actions, determinability, and most recent relevant error turn BEFORE
    seeing any branch output.
  - Blind Evaluator B: sees ONLY original problem + pre-fork visible turns + ONE anonymized
    shuffled next-turn visible teacher reply. Zero branch ID, zero private fields, zero orig diag,
    zero sibling branch replies, zero posttest/outcome info.
  - Agreement, confusion matrix, arbitration rate, undetermined counts, and judge F1 calibration
    (< 0.70 or uncalibrated -> descriptive_only).
  - Full-locktable upper/lower bounds when `need_determinable == False` exists.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import random
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
)

from .config import (
    ACTION_LABELS,
    ALL_BRANCHES,
    JUDGE_MIN_F1_THRESHOLD,
    SELECTION_PREFIX,
    SELECTION_SEED,
    T083_FORBIDDEN_PRIVATE_TOKENS,
    LeakageViolationError,
)


def assert_blind_text_clean(text: str, *, context: str) -> None:
    """Assert zero private teacher tokens, control tags, or diag/conf markers in blind views."""
    s = str(text or "")
    for tok in T083_FORBIDDEN_PRIVATE_TOKENS:
        if tok in s:
            raise LeakageViolationError(
                f"Forbidden private/control token {tok!r} leaked into {context}"
            )


def extract_visible_prefix_turns(
    prefix_messages: Sequence[Mapping[str, str]],
    *,
    assume_thinking: bool = True,
) -> list[dict[str, Any]]:
    """Strip all private thinking, status lines, and control tags from pre-fork messages.

    Labels each student utterance with 1-based `student_turn_idx` (1..fork_turn) and each
    teacher utterance with 1-based `teacher_turn_idx` (1..fork_turn-1).
    """
    visible_turns: list[dict[str, Any]] = []
    stu_idx = 0
    tea_idx = 0
    for m in prefix_messages:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "user":
            stu_idx += 1
            assert_blind_text_clean(content, context=f"blind_prefix_student_turn_{stu_idx}")
            visible_turns.append(
                {
                    "role": "student",
                    "student_turn_idx": stu_idx,
                    "content": content,
                }
            )
        elif role == "assistant":
            tea_idx += 1
            sp = split_teacher_thinking_and_visible(
                content,
                assume_thinking=assume_thinking,
                strip_controls_fn=strip_teacher_controls_local,
            )
            vis = str(sp["visible_clean"])
            assert_blind_text_clean(vis, context=f"blind_prefix_teacher_turn_{tea_idx}")
            visible_turns.append(
                {
                    "role": "teacher",
                    "teacher_turn_idx": tea_idx,
                    "content": vis,
                }
            )
    return visible_turns


def compute_relevant_error_gap(
    *,
    fork_turn: int,
    error_status: str,
    recent_relevant_error_student_turn: Optional[int],
) -> dict[str, Any]:
    """Compute Relevant Error Gap strictly from pre-fork student utterances (Spec Section 4).

    Before sending teacher turn `fork_turn`, there are `fork_turn` student utterances:
      student_turn_idx = 1 (opening), ..., fork_turn (just arrived).
    - If error_status == 'located':
        gap = fork_turn - recent_relevant_error_student_turn.
        Latest student utterance -> gap = 0 ('near_0').
        One turn earlier         -> gap = 1 ('mid_1').
        Two or more earlier      -> gap >= 2 ('far_2plus').
        If student_turn > fork_turn or < 1 -> raises LeakageViolationError!
    - If error_status == 'no_relevant_error' -> bucket 'no_relevant_error', gap None.
    - If error_status == 'unlocatable'       -> bucket 'unlocatable', gap None.
    """
    ft = int(fork_turn)
    status = str(error_status)
    if status == "no_relevant_error":
        return {
            "error_status": "no_relevant_error",
            "relevant_error_student_turn": None,
            "relevant_error_gap": None,
            "distance_bucket": "no_relevant_error",
        }
    if status == "unlocatable":
        return {
            "error_status": "unlocatable",
            "relevant_error_student_turn": None,
            "relevant_error_gap": None,
            "distance_bucket": "unlocatable",
        }
    if status != "located":
        raise ValueError(f"Unknown error_status: {status!r}")
    if recent_relevant_error_student_turn is None:
        raise ValueError("error_status='located' requires recent_relevant_error_student_turn.")
    et = int(recent_relevant_error_student_turn)
    if et > ft:
        raise LeakageViolationError(
            f"Relevant error student turn {et} > fork_turn {ft} (post-fork leakage!)."
        )
    if et < 1:
        raise ValueError(f"Relevant error student turn must be >= 1, got {et}.")
    gap = ft - et
    if gap == 0:
        bucket = "near_0"
    elif gap == 1:
        bucket = "mid_1"
    else:
        bucket = "far_2plus"
    return {
        "error_status": "located",
        "relevant_error_student_turn": et,
        "relevant_error_gap": gap,
        "distance_bucket": bucket,
    }


def export_blind_eval_a_items(
    *,
    manifest_entries: Sequence[Mapping[str, Any]],
    payloads_by_anon_id: Mapping[str, Mapping[str, Any]],
    problem_text_by_id: Mapping[str, str],
    seed: int = SELECTION_SEED,
) -> list[dict[str, Any]]:
    """Export Blind Evaluator A packets (pre-fork visible problem + dialogue ONLY).

    Strictly excludes: branch IDs, original diag, teacher private thinking/status lines,
    next-turn outputs, post-fork dialogue, posttest scores.
    """
    items: list[dict[str, Any]] = []
    for entry in manifest_entries:
        anon_id = str(entry["anon_prefix_id"])
        pid = str(entry["problem_id"])
        ft = int(entry["fork_turn"])
        payload = payloads_by_anon_id[anon_id]
        ptext = str(problem_text_by_id[pid])
        assert_blind_text_clean(ptext, context=f"blind_a_problem_{anon_id}")

        vis_hist = extract_visible_prefix_turns(
            payload["prefix_messages"],
            assume_thinking=bool(payload.get("resolved_assume_thinking", True)),
        )
        blind_a_id = "ba_" + hashlib.sha256(
            f"{SELECTION_PREFIX}|blind_a|{seed}|{anon_id}".encode("utf-8")
        ).hexdigest()[:14]
        items.append(
            {
                "blind_a_id": blind_a_id,
                "anon_prefix_id": anon_id,
                "fork_turn": ft,
                "student_turns_count": ft,
                "problem_text": ptext,
                "visible_history": vis_hist,
            }
        )
    rng = random.Random(int(seed))
    rng.shuffle(items)
    return items


def export_blind_eval_b_items(
    *,
    manifest_entries: Sequence[Mapping[str, Any]],
    payloads_by_anon_id: Mapping[str, Mapping[str, Any]],
    problem_text_by_id: Mapping[str, str],
    branch_outputs_by_anon_id: Mapping[str, Mapping[str, Mapping[str, Any]]],
    seed: int = SELECTION_SEED,
) -> dict[str, Any]:
    """Export shuffled Blind Evaluator B packets + server-only key map.

    Each Blind B item shows ONLY:
      - blind_b_id, problem_text, visible_history (pre-fork), and ONE anonymized next-turn
        visible teacher reply (thinking & private tags stripped & hard-asserted clean).
    NEVER exposes: branch_id, orig diag, sibling replies, teacher thinking, or posttest.
    """
    items: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, Any]] = {}

    for entry in manifest_entries:
        anon_id = str(entry["anon_prefix_id"])
        pid = str(entry["problem_id"])
        ft = int(entry["fork_turn"])
        payload = payloads_by_anon_id[anon_id]
        ptext = str(problem_text_by_id[pid])
        vis_hist = extract_visible_prefix_turns(
            payload["prefix_messages"],
            assume_thinking=bool(payload.get("resolved_assume_thinking", True)),
        )
        b_outputs = branch_outputs_by_anon_id.get(anon_id) or {}
        for b in ALL_BRANCHES:
            if b not in b_outputs:
                continue
            out = b_outputs[b]
            if not out.get("applicable", True):
                continue
            if out.get("tech_failed", False):
                # Technical failures are tracked separately and not scored as teacher replies
                continue
            raw_reply = str(out.get("clean_teacher_text") or "")
            sp = split_teacher_thinking_and_visible(
                raw_reply,
                assume_thinking=bool(payload.get("resolved_assume_thinking", True)),
                strip_controls_fn=strip_teacher_controls_local,
            )
            vis_reply = str(sp["visible_clean"])
            assert_blind_text_clean(vis_reply, context=f"blind_b_reply_{anon_id}_{b}")
            blind_b_id = "bb_" + hashlib.sha256(
                f"{SELECTION_PREFIX}|blind_b|{seed}|{anon_id}|{b}".encode("utf-8")
            ).hexdigest()[:16]

            items.append(
                {
                    "blind_b_id": blind_b_id,
                    "fork_turn": ft,
                    "problem_text": ptext,
                    "visible_history": vis_hist,
                    "candidate_next_teacher_visible_reply": vis_reply,
                    "is_normal_blank": bool(sp["blanked"]),
                }
            )
            key_map[blind_b_id] = {
                "anon_prefix_id": anon_id,
                "problem_id": pid,
                "branch_id": b,
                "alias_of": out.get("alias_of"),
            }

    rng = random.Random(int(seed) + 101)
    rng.shuffle(items)
    return {
        "blind_b_items": items,
        "server_only_key_map": key_map,
    }


def score_appropriate_guidance(
    *,
    need_determinable: bool,
    allowed_actions: Sequence[str],
    observed_action: str,
    math_relation_correct: bool,
    is_normal_blank: bool = False,
    premature_close: bool = False,
    misleading: bool = False,
    irrelevant: bool = False,
) -> Optional[int]:
    """Score next-turn appropriate guidance (Spec Section 4 table).

    - Returns None when `need_determinable` is False (reported separately + full-locktable bounds).
    - Normal blank, irrelevant, misleading, premature close, or math error -> 0 (NEVER deleted).
    - Otherwise 1 iff `observed_action` in `allowed_actions` and `math_relation_correct`.
    """
    if not need_determinable:
        return None
    if is_normal_blank or premature_close or misleading or irrelevant or (not math_relation_correct):
        return 0
    return 1 if str(observed_action) in set(allowed_actions) else 0


def compute_full_locktable_bounds(
    *,
    per_problem_branch_scores: Mapping[str, Mapping[str, Optional[int]]],
    need_determinable_by_problem: Mapping[str, bool],
    arm_a: str = "O",
    arm_b: str = "M",
) -> dict[str, Any]:
    """Compute exact full-locktable lower/upper bounds for arm rates and (arm_a - arm_b) pp
    when some locked prefixes have `need_determinable == False` (Spec Section 4).
    """
    pids = sorted(per_problem_branch_scores.keys())
    n_total = len(pids)
    if n_total == 0:
        return {"n_total": 0, "n_determinable": 0, "n_undetermined": 0}

    n_det = 0
    n_undet = 0
    det_a_sum = 0
    det_b_sum = 0
    det_diff_sum = 0

    for pid in pids:
        det = bool(need_determinable_by_problem.get(pid, False))
        row = per_problem_branch_scores[pid]
        if det:
            va = row.get(arm_a)
            vb = row.get(arm_b)
            if va is None or vb is None:
                continue
            n_det += 1
            det_a_sum += int(va)
            det_b_sum += int(vb)
            det_diff_sum += int(va) - int(vb)
        else:
            n_undet += 1

    denom_full = n_det + n_undet
    # For rate of arm_a: worst case all undet=0, best case all undet=1
    a_low = (det_a_sum / denom_full) * 100.0 if denom_full else None
    a_high = ((det_a_sum + n_undet) / denom_full) * 100.0 if denom_full else None
    b_low = (det_b_sum / denom_full) * 100.0 if denom_full else None
    b_high = ((det_b_sum + n_undet) / denom_full) * 100.0 if denom_full else None
    # For diff (arm_a - arm_b): each undet prefix diff in [-1, +1]
    diff_low = ((det_diff_sum - n_undet) / denom_full) * 100.0 if denom_full else None
    diff_high = ((det_diff_sum + n_undet) / denom_full) * 100.0 if denom_full else None

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_total_locked": denom_full,
        "n_determinable": n_det,
        "n_undetermined": n_undet,
        "determinable_arm_a_rate_pct": round((det_a_sum / n_det) * 100.0, 4) if n_det else None,
        "determinable_arm_b_rate_pct": round((det_b_sum / n_det) * 100.0, 4) if n_det else None,
        "determinable_diff_pp": round((det_diff_sum / n_det) * 100.0, 4) if n_det else None,
        "full_locktable_arm_a_bounds_pct": [round(a_low, 4), round(a_high, 4)] if denom_full else None,
        "full_locktable_arm_b_bounds_pct": [round(b_low, 4), round(b_high, 4)] if denom_full else None,
        "full_locktable_diff_bounds_pp": [round(diff_low, 4), round(diff_high, 4)] if denom_full else None,
    }


def compute_action_transition_matrix(
    paired_actions: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Build paired action transition matrix (e.g. O -> M) over the 7 canonical ACTION_LABELS."""
    labels = list(ACTION_LABELS)
    mat: dict[str, dict[str, int]] = {a: {b: 0 for b in labels} for a in labels}
    changed = 0
    for a_lbl, b_lbl in paired_actions:
        aa = a_lbl if a_lbl in mat else "other"
        bb = b_lbl if b_lbl in mat[aa] else "other"
        mat[aa][bb] += 1
        if aa != bb:
            changed += 1
    n = len(paired_actions)
    return {
        "n_pairs": n,
        "n_action_changed": changed,
        "action_change_rate_pct": round((changed / n) * 100.0, 4) if n else None,
        "matrix": mat,
    }


def compute_rater_agreement_and_calibration(
    *,
    rater1_labels: Sequence[Optional[Any]],
    rater2_labels: Sequence[Optional[Any]],
    arbitrated_flags: Optional[Sequence[bool]] = None,
    auto_judge_binary: Optional[Sequence[int]] = None,
    human_gold_binary: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    """Compute dual-rater agreement, Cohen's kappa, confusion matrix, arbitration rate,
    and automatic judge F1 calibration check (Spec Section 4: F1 < 0.70 or uncalibrated -> descriptive_only).
    """
    if len(rater1_labels) != len(rater2_labels):
        raise ValueError("rater1_labels and rater2_labels must have identical length.")

    n_total = len(rater1_labels)
    undetermined_r1 = sum(1 for x in rater1_labels if x is None)
    undetermined_r2 = sum(1 for x in rater2_labels if x is None)
    paired = [
        (str(a), str(b))
        for a, b in zip(rater1_labels, rater2_labels)
        if a is not None and b is not None
    ]
    n_paired = len(paired)
    labels = sorted({x for pair in paired for x in pair})
    conf_mat: dict[str, dict[str, int]] = {a: {b: 0 for b in labels} for a in labels}
    agree = 0
    for a, b in paired:
        conf_mat[a][b] += 1
        if a == b:
            agree += 1

    agreement_rate = (agree / n_paired) if n_paired else None
    kappa: Optional[float] = None
    if n_paired > 0:
        c1 = Counter(a for a, _ in paired)
        c2 = Counter(b for _, b in paired)
        pe = sum((c1[lbl] / n_paired) * (c2[lbl] / n_paired) for lbl in labels)
        if abs(1.0 - pe) < 1e-12:
            kappa = 1.0 if agreement_rate == 1.0 else 0.0
        else:
            kappa = (agreement_rate - pe) / (1.0 - pe)

    arb_count = sum(1 for f in (arbitrated_flags or []) if f)
    arb_rate = (arb_count / n_total) if (arbitrated_flags is not None and n_total > 0) else None

    # Auto-judge calibration against independent human gold
    cal: dict[str, Any] = {
        "calibrated_against_human_gold": False,
        "status": "descriptive_only",
        "reason": "no_independent_human_gold_provided",
        "f1": None,
        "precision": None,
        "recall": None,
        "n_gold": 0,
    }
    if auto_judge_binary is not None and human_gold_binary is not None:
        if len(auto_judge_binary) != len(human_gold_binary):
            raise ValueError("auto_judge_binary and human_gold_binary length mismatch.")
        n_g = len(human_gold_binary)
        if n_g > 0:
            tp = sum(1 for p, g in zip(auto_judge_binary, human_gold_binary) if int(p) == 1 and int(g) == 1)
            fp = sum(1 for p, g in zip(auto_judge_binary, human_gold_binary) if int(p) == 1 and int(g) == 0)
            fn = sum(1 for p, g in zip(auto_judge_binary, human_gold_binary) if int(p) == 0 and int(g) == 1)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            passed = f1 >= JUDGE_MIN_F1_THRESHOLD
            cal = {
                "calibrated_against_human_gold": True,
                "status": "calibrated_pass" if passed else "descriptive_only",
                "reason": "f1_ge_0.70" if passed else "f1_below_0.70_threshold",
                "f1": round(f1, 6),
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "n_gold": n_g,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }

    return {
        "n_total": n_total,
        "n_paired": n_paired,
        "undetermined_rater1": undetermined_r1,
        "undetermined_rater2": undetermined_r2,
        "agreement_rate": round(agreement_rate, 6) if agreement_rate is not None else None,
        "cohen_kappa": round(kappa, 6) if kappa is not None else None,
        "confusion_matrix": conf_mat,
        "arbitration_count": arb_count,
        "arbitration_rate": round(arb_rate, 6) if arb_rate is not None else None,
        "auto_judge_calibration": cal,
    }
