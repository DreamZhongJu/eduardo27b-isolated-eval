"""T-085 Statistics & Three-Criteria Evaluator (Card v1 Section 2 & Section 4).

Key rules:
  - Per-problem averaging first, then joint paired cluster bootstrap over problems
    (10,000 draws, seed=42, 95% linear-interpolation percentile CI).
  - Self-built G/W (``wnorm_g_over_w``) and Author G (``author_transfer_g``) computed separately.
  - Primary quantity: Student Net Value-Add = N - max(mean(T), 0).
    In EVERY bootstrap draw, first compute that arm's bootstrap mean T gain;
    if < 0, clamp to 0; then subtract from that arm's bootstrap mean N gain.
  - Also report untruncated N - T (descriptive) and auxiliary B - T (directional check, not gated).
  - Criteria 1, 2, 3 evaluated strictly on RAW unrounded float values (NO rounding before comparison):
      1. Ruler validity:
         - Self-built: CI_low(A7_net - Echo_net) > 0 AND CI_high(Echo_net) < 0.05 (+5pp)
         - Author:     point(A7_net - Echo_net) > 0 AND point(Echo_net) < 0.05 (+5pp)
      2. A7 genuine student contribution:
         - Self-built: CI_low(A7_net) > 0
         - Author:     point(A7_net) > 0
      3. A7 vs Eduardo net difference:
         - CI_low > 0 -> "student_contributed"
         - CI_high < 0 -> "inferior_student_contribution"
         - else -> "inconclusive"
"""
from __future__ import annotations

from collections import defaultdict
import math
import random
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.stats import _percentile, classify_ci
from training.t085_attribution.config import (
    BOOTSTRAP_ALPHA,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    ECHO_NET_UPPER_THRESHOLD,
    T085_ALL_MODES,
    T085_ARMS_ORDER,
)

TRACK_FIELD_MAP: dict[str, tuple[str, str]] = {
    "selfbuilt_gw": ("wnorm_g_over_w", "wnorm_valid"),
    "author_g": ("author_transfer_g", "author_transfer_valid"),
}


class AttributionDataValidationError(ValueError):
    """Raised in strict mode when input records have missing/duplicate/mismatched/failed slots."""

    def __init__(self, message: str, diagnostics: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.diagnostics = dict(diagnostics)


def _extract_mode_score_and_flags(
    rec: Mapping[str, Any],
    *,
    score_field: str,
    valid_field: str,
) -> tuple[Optional[float], bool, int, int]:
    """Extract (score, tech_failed, calls, failures) from flat or nested posttest records."""
    tech_failed = bool(rec.get("tech_failed", False))
    calls = int(rec.get("calls", 0) or 0)
    failures = int(rec.get("failures", 0) or 0)
    if failures > 0:
        tech_failed = True

    val = rec.get(score_field)
    valid_flag = rec.get(valid_field, True)
    if valid_flag is False:
        tech_failed = True

    if val is None:
        return None, True, calls, failures
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None, True, calls, failures
    if not math.isfinite(fval):
        return None, True, calls, failures
    return fval, tech_failed, calls, failures


def validate_and_align_records(
    records_by_arm_mode: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    *,
    track: str,
    arms: Sequence[str] = T085_ARMS_ORDER,
    modes: Sequence[str] = T085_ALL_MODES,
    expected_source_ids: Optional[Sequence[str]] = None,
    expected_dialogues_per_problem: Optional[int] = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Validate keys, duplicates, missing items, problem pairing, and technical failures.

    Returns per-problem mean table ``problem_means[(arm, mode)][source_id]`` plus full diagnostics.
    Raises ``AttributionDataValidationError`` if ``strict=True`` and any issue is found.
    """
    if track not in TRACK_FIELD_MAP:
        raise ValueError(f"Unknown track: {track!r}")
    score_field, valid_field = TRACK_FIELD_MAP[track]

    expected_sid_set = {str(s) for s in expected_source_ids} if expected_source_ids is not None else None
    duplicate_keys: dict[str, list[tuple[str, int]]] = {}
    tech_failed_keys: dict[str, list[tuple[str, int]]] = {}
    missing_slots: dict[str, list[tuple[str, int]]] = {}
    unexpected_source_ids: dict[str, list[str]] = {}
    problem_sets: dict[tuple[str, str], set[str]] = {}
    problem_means: dict[tuple[str, str], dict[str, float]] = {}
    slot_counts: dict[str, int] = {}
    call_failure_totals: dict[str, dict[str, int]] = {}

    for arm in arms:
        for mode in modes:
            tag = f"{arm}:{mode}"
            recs = list(records_by_arm_mode.get((arm, mode)) or [])
            seen: set[tuple[str, int]] = set()
            dups: list[tuple[str, int]] = []
            failed: list[tuple[str, int]] = []
            unexp: set[str] = set()
            by_prob_vals: dict[str, list[float]] = defaultdict(list)
            by_prob_all_didx: dict[str, set[int]] = defaultdict(set)
            c_sum = 0
            f_sum = 0

            for r in recs:
                sid = str(r.get("source_id", "")).strip()
                if not sid or r.get("dialogue_idx") is None:
                    failed.append((sid, -1))
                    continue
                didx = int(r["dialogue_idx"])
                key = (sid, didx)
                if key in seen:
                    dups.append(key)
                    continue
                seen.add(key)
                by_prob_all_didx[sid].add(didx)
                if expected_sid_set is not None and sid not in expected_sid_set:
                    unexp.add(sid)

                score, tfail, c_i, f_i = _extract_mode_score_and_flags(
                    r, score_field=score_field, valid_field=valid_field
                )
                c_sum += c_i
                f_sum += f_i
                if tfail or score is None:
                    failed.append(key)
                    continue
                by_prob_vals[sid].append(score)

            slot_counts[tag] = len(seen)
            call_failure_totals[tag] = {
                "calls": c_sum,
                "failures": f_sum,
                "tech_failed_slots": len(failed),
                "total_unique_slots": len(seen),
            }
            if dups:
                duplicate_keys[tag] = sorted(dups)
            if failed:
                tech_failed_keys[tag] = sorted(failed)
            if unexp:
                unexpected_source_ids[tag] = sorted(unexp)

            miss: list[tuple[str, int]] = []
            if expected_sid_set is not None and expected_dialogues_per_problem is not None:
                for sid in sorted(expected_sid_set):
                    for d in range(int(expected_dialogues_per_problem)):
                        if (sid, d) not in seen:
                            miss.append((sid, d))
            elif expected_sid_set is not None:
                for sid in sorted(expected_sid_set):
                    if sid not in by_prob_all_didx:
                        miss.append((sid, -1))
            elif expected_dialogues_per_problem is not None:
                for sid, didxs in sorted(by_prob_all_didx.items()):
                    for d in range(int(expected_dialogues_per_problem)):
                        if d not in didxs:
                            miss.append((sid, d))
            if miss:
                missing_slots[tag] = miss

            p_means = {
                sid: (sum(vals) / len(vals))
                for sid, vals in by_prob_vals.items()
                if vals
            }
            problem_means[(arm, mode)] = p_means
            problem_sets[(arm, mode)] = set(p_means.keys())

    all_sets = [problem_sets[(a, m)] for a in arms for m in modes]
    common_problems = sorted(set.intersection(*all_sets)) if all_sets else []
    union_problems = sorted(set.union(*all_sets)) if all_sets else []
    mismatched_problems = sorted(set(union_problems) - set(common_problems))

    mismatched_by_tag: dict[str, list[str]] = {}
    if mismatched_problems:
        for arm in arms:
            for mode in modes:
                diff = sorted(set(union_problems) - problem_sets[(arm, mode)])
                if diff:
                    mismatched_by_tag[f"{arm}:{mode}"] = diff

    issues: list[str] = []
    if duplicate_keys:
        issues.append(f"duplicate_keys={sum(len(v) for v in duplicate_keys.values())}")
    if missing_slots:
        issues.append(f"missing_slots={sum(len(v) for v in missing_slots.values())}")
    if unexpected_source_ids:
        issues.append(f"unexpected_source_ids={sum(len(v) for v in unexpected_source_ids.values())}")
    if mismatched_problems:
        issues.append(f"mismatched_problems={len(mismatched_problems)}")
    if tech_failed_keys:
        issues.append(f"tech_failed_slots={sum(len(v) for v in tech_failed_keys.values())}")
    if not common_problems:
        issues.append("zero_common_problems")

    diagnostics = {
        "track": track,
        "valid": len(issues) == 0,
        "issues": issues,
        "n_common_problems": len(common_problems),
        "n_union_problems": len(union_problems),
        "slot_counts": slot_counts,
        "call_failure_totals": call_failure_totals,
        "duplicate_keys": {k: len(v) for k, v in duplicate_keys.items()},
        "missing_slots": {k: len(v) for k, v in missing_slots.items()},
        "unexpected_source_ids": {k: len(v) for k, v in unexpected_source_ids.items()},
        "mismatched_problems_count": len(mismatched_problems),
        "mismatched_by_tag": {k: len(v) for k, v in mismatched_by_tag.items()},
        "tech_failed_slots": {k: len(v) for k, v in tech_failed_keys.items()},
    }

    if strict and issues:
        raise AttributionDataValidationError(
            f"T-085 validation failed on track {track!r}: {', '.join(issues)}",
            diagnostics=diagnostics,
        )

    return {
        "common_problems": common_problems,
        "problem_means": problem_means,
        "diagnostics": diagnostics,
    }


def _summarize_boot_samples(
    obs_val: float,
    boot_vals: list[float],
    *,
    alpha: float,
    n_problems: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    s = sorted(boot_vals)
    ci_low = _percentile(s, alpha / 2.0)
    ci_high = _percentile(s, 1.0 - alpha / 2.0)
    return {
        "n_problems": n_problems,
        "mean": float(obs_val),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "mean_pp": float(obs_val * 100.0),
        "ci_low_pp": float(ci_low * 100.0),
        "ci_high_pp": float(ci_high * 100.0),
        "verdict": classify_ci(ci_low, ci_high),
        "alpha": float(alpha),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def compute_track_attribution(
    records_by_arm_mode: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    *,
    track: str,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = BOOTSTRAP_ALPHA,
    expected_source_ids: Optional[Sequence[str]] = None,
    expected_dialogues_per_problem: Optional[int] = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Compute paired cluster bootstrap for one track (``selfbuilt_gw`` or ``author_g``)."""
    aligned = validate_and_align_records(
        records_by_arm_mode,
        track=track,
        expected_source_ids=expected_source_ids,
        expected_dialogues_per_problem=expected_dialogues_per_problem,
        strict=strict,
    )
    pids = aligned["common_problems"]
    pmeans = aligned["problem_means"]
    n = len(pids)
    if n == 0:
        return {
            "track": track,
            "n_problems": 0,
            "diagnostics": aligned["diagnostics"],
            "valid": False,
        }

    arr: dict[tuple[str, str], list[float]] = {
        (arm, mode): [float(pmeans[(arm, mode)][pid]) for pid in pids]
        for arm in T085_ARMS_ORDER
        for mode in T085_ALL_MODES
    }

    obs_mode: dict[str, dict[str, float]] = {a: {} for a in T085_ARMS_ORDER}
    obs_t_trunc: dict[str, float] = {}
    obs_net_trunc: dict[str, float] = {}
    obs_net_untrunc: dict[str, float] = {}
    obs_aux_b_minus_t: dict[str, float] = {}
    for arm in T085_ARMS_ORDER:
        for mode in T085_ALL_MODES:
            obs_mode[arm][mode] = sum(arr[(arm, mode)]) / n
        obs_t_trunc[arm] = max(obs_mode[arm]["T"], 0.0)
        obs_net_trunc[arm] = obs_mode[arm]["N"] - obs_t_trunc[arm]
        obs_net_untrunc[arm] = obs_mode[arm]["N"] - obs_mode[arm]["T"]
        obs_aux_b_minus_t[arm] = obs_mode[arm]["B"] - obs_mode[arm]["T"]

    obs_diff_a7_echo_trunc = obs_net_trunc["A7"] - obs_net_trunc["Echo"]
    obs_diff_a7_edu_trunc = obs_net_trunc["A7"] - obs_net_trunc["Eduardo"]
    obs_diff_a7_echo_untrunc = obs_net_untrunc["A7"] - obs_net_untrunc["Echo"]
    obs_diff_a7_edu_untrunc = obs_net_untrunc["A7"] - obs_net_untrunc["Eduardo"]
    obs_diff_a7_echo_aux = obs_aux_b_minus_t["A7"] - obs_aux_b_minus_t["Echo"]
    obs_diff_a7_edu_aux = obs_aux_b_minus_t["A7"] - obs_aux_b_minus_t["Eduardo"]

    rng = random.Random(seed)
    boot_mode: dict[tuple[str, str], list[float]] = {
        (a, m): [] for a in T085_ARMS_ORDER for m in T085_ALL_MODES
    }
    boot_net_trunc: dict[str, list[float]] = {a: [] for a in T085_ARMS_ORDER}
    boot_net_untrunc: dict[str, list[float]] = {a: [] for a in T085_ARMS_ORDER}
    boot_aux_b_minus_t: dict[str, list[float]] = {a: [] for a in T085_ARMS_ORDER}
    boot_t_truncated_count: dict[str, int] = {a: 0 for a in T085_ARMS_ORDER}

    boot_diff_a7_echo_trunc: list[float] = []
    boot_diff_a7_edu_trunc: list[float] = []
    boot_diff_a7_echo_untrunc: list[float] = []
    boot_diff_a7_edu_untrunc: list[float] = []
    boot_diff_a7_echo_aux: list[float] = []
    boot_diff_a7_edu_aux: list[float] = []

    inv_n = 1.0 / n
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        cur_net_trunc: dict[str, float] = {}
        cur_net_untrunc: dict[str, float] = {}
        cur_aux: dict[str, float] = {}
        for arm in T085_ARMS_ORDER:
            a_n = arr[(arm, "N")]
            a_t = arr[(arm, "T")]
            a_b = arr[(arm, "B")]
            m_n = sum(a_n[i] for i in idxs) * inv_n
            m_t = sum(a_t[i] for i in idxs) * inv_n
            m_b = sum(a_b[i] for i in idxs) * inv_n
            boot_mode[(arm, "N")].append(m_n)
            boot_mode[(arm, "T")].append(m_t)
            boot_mode[(arm, "B")].append(m_b)

            if m_t < 0.0:
                m_t_trunc = 0.0
                boot_t_truncated_count[arm] += 1
            else:
                m_t_trunc = m_t

            nt = m_n - m_t_trunc
            nu = m_n - m_t
            ax = m_b - m_t
            cur_net_trunc[arm] = nt
            cur_net_untrunc[arm] = nu
            cur_aux[arm] = ax
            boot_net_trunc[arm].append(nt)
            boot_net_untrunc[arm].append(nu)
            boot_aux_b_minus_t[arm].append(ax)

        boot_diff_a7_echo_trunc.append(cur_net_trunc["A7"] - cur_net_trunc["Echo"])
        boot_diff_a7_edu_trunc.append(cur_net_trunc["A7"] - cur_net_trunc["Eduardo"])
        boot_diff_a7_echo_untrunc.append(cur_net_untrunc["A7"] - cur_net_untrunc["Echo"])
        boot_diff_a7_edu_untrunc.append(cur_net_untrunc["A7"] - cur_net_untrunc["Eduardo"])
        boot_diff_a7_echo_aux.append(cur_aux["A7"] - cur_aux["Echo"])
        boot_diff_a7_edu_aux.append(cur_aux["A7"] - cur_aux["Eduardo"])

    def _sum(obs: float, samples: list[float]) -> dict[str, Any]:
        return _summarize_boot_samples(
            obs, samples, alpha=alpha, n_problems=n, n_boot=n_boot, seed=seed
        )

    modes_summary: dict[str, dict[str, Any]] = {}
    net_trunc_summary: dict[str, Any] = {}
    net_untrunc_summary: dict[str, Any] = {}
    aux_summary: dict[str, Any] = {}
    truncation_info: dict[str, Any] = {}
    for arm in T085_ARMS_ORDER:
        modes_summary[arm] = {
            m: _sum(obs_mode[arm][m], boot_mode[(arm, m)]) for m in T085_ALL_MODES
        }
        net_trunc_summary[arm] = _sum(obs_net_trunc[arm], boot_net_trunc[arm])
        net_untrunc_summary[arm] = _sum(obs_net_untrunc[arm], boot_net_untrunc[arm])
        aux_summary[arm] = _sum(obs_aux_b_minus_t[arm], boot_aux_b_minus_t[arm])
        truncation_info[arm] = {
            "observed_mean_T": float(obs_mode[arm]["T"]),
            "observed_T_clamped_to_zero": bool(obs_mode[arm]["T"] < 0.0),
            "boot_T_clamped_count": int(boot_t_truncated_count[arm]),
            "boot_T_clamped_frac": float(boot_t_truncated_count[arm] / n_boot) if n_boot else 0.0,
        }

    return {
        "track": track,
        "valid": True,
        "n_problems": n,
        "diagnostics": aligned["diagnostics"],
        "arms_modes": modes_summary,
        "net_truncated": net_trunc_summary,
        "net_untruncated": net_untrunc_summary,
        "aux_b_minus_t": aux_summary,
        "truncation_info": truncation_info,
        "contrasts": {
            "a7_minus_echo_net_truncated": _sum(obs_diff_a7_echo_trunc, boot_diff_a7_echo_trunc),
            "a7_minus_eduardo_net_truncated": _sum(obs_diff_a7_edu_trunc, boot_diff_a7_edu_trunc),
            "a7_minus_echo_net_untruncated": _sum(obs_diff_a7_echo_untrunc, boot_diff_a7_echo_untrunc),
            "a7_minus_eduardo_net_untruncated": _sum(obs_diff_a7_edu_untrunc, boot_diff_a7_edu_untrunc),
            "a7_minus_echo_aux_b_minus_t": _sum(obs_diff_a7_echo_aux, boot_diff_a7_echo_aux),
            "a7_minus_eduardo_aux_b_minus_t": _sum(obs_diff_a7_edu_aux, boot_diff_a7_edu_aux),
        },
    }


def evaluate_three_criteria(
    selfbuilt_track: Mapping[str, Any],
    author_track: Mapping[str, Any],
    *,
    echo_net_upper_threshold: float = ECHO_NET_UPPER_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate T-085 Card v1 Section 4 criteria strictly WITHOUT rounding before comparison."""
    if not selfbuilt_track.get("valid") or not author_track.get("valid"):
        return {
            "evaluable": False,
            "overall_verdict": "NOT_EVALUABLE",
            "criterion_1": {"passed": False},
            "criterion_2": {"passed": False, "gated_by_criterion_1": True},
            "criterion_3": {"verdict": "not_evaluable", "gated_by_criterion_1": True},
        }

    sb_a7_echo_lo = float(selfbuilt_track["contrasts"]["a7_minus_echo_net_truncated"]["ci_low"])
    sb_echo_hi = float(selfbuilt_track["net_truncated"]["Echo"]["ci_high"])
    auth_a7_echo_pt = float(author_track["contrasts"]["a7_minus_echo_net_truncated"]["mean"])
    auth_echo_pt = float(author_track["net_truncated"]["Echo"]["mean"])

    c1_sb_diff_ok = sb_a7_echo_lo > 0.0
    c1_sb_echo_ok = sb_echo_hi < float(echo_net_upper_threshold)
    c1_auth_diff_ok = auth_a7_echo_pt > 0.0
    c1_auth_echo_ok = auth_echo_pt < float(echo_net_upper_threshold)
    c1_passed = bool(c1_sb_diff_ok and c1_sb_echo_ok and c1_auth_diff_ok and c1_auth_echo_ok)

    sb_a7_lo = float(selfbuilt_track["net_truncated"]["A7"]["ci_low"])
    auth_a7_pt = float(author_track["net_truncated"]["A7"]["mean"])
    c2_sb_ok = sb_a7_lo > 0.0
    c2_auth_ok = auth_a7_pt > 0.0
    c2_passed = bool(c2_sb_ok and c2_auth_ok)

    sb_a7_edu = selfbuilt_track["contrasts"]["a7_minus_eduardo_net_truncated"]
    sb_a7_edu_lo = float(sb_a7_edu["ci_low"])
    sb_a7_edu_hi = float(sb_a7_edu["ci_high"])
    if sb_a7_edu_lo > 0.0:
        c3_verdict = "student_contributed"
    elif sb_a7_edu_hi < 0.0:
        c3_verdict = "inferior_student_contribution"
    else:
        c3_verdict = "inconclusive"

    auth_a7_edu = author_track["contrasts"]["a7_minus_eduardo_net_truncated"]
    auth_a7_edu_lo = float(auth_a7_edu["ci_low"])
    auth_a7_edu_hi = float(auth_a7_edu["ci_high"])
    if auth_a7_edu_lo > 0.0:
        c3_author_verdict = "student_contributed"
    elif auth_a7_edu_hi < 0.0:
        c3_author_verdict = "inferior_student_contribution"
    else:
        c3_author_verdict = "inconclusive"

    if not c1_passed:
        overall = "STOP_RULER_FAILED"
    elif not c2_passed:
        overall = "RULER_OK_A7_STUDENT_CONTRIBUTION_NOT_ESTABLISHED"
    else:
        overall = f"RULER_OK_A7_STUDENT_CONTRIBUTES_C3_{c3_verdict.upper()}"

    return {
        "evaluable": True,
        "overall_verdict": overall,
        "echo_net_upper_threshold": float(echo_net_upper_threshold),
        "criterion_1": {
            "passed": c1_passed,
            "selfbuilt_a7_minus_echo_ci_low": sb_a7_echo_lo,
            "selfbuilt_a7_minus_echo_ci_low_gt_0": c1_sb_diff_ok,
            "selfbuilt_echo_net_ci_high": sb_echo_hi,
            "selfbuilt_echo_net_ci_high_lt_threshold": c1_sb_echo_ok,
            "author_a7_minus_echo_point": auth_a7_echo_pt,
            "author_a7_minus_echo_point_gt_0": c1_auth_diff_ok,
            "author_echo_net_point": auth_echo_pt,
            "author_echo_net_point_lt_threshold": c1_auth_echo_ok,
        },
        "criterion_2": {
            "passed": c2_passed,
            "gated_by_criterion_1": not c1_passed,
            "selfbuilt_a7_net_ci_low": sb_a7_lo,
            "selfbuilt_a7_net_ci_low_gt_0": c2_sb_ok,
            "author_a7_net_point": auth_a7_pt,
            "author_a7_net_point_gt_0": c2_auth_ok,
        },
        "criterion_3": {
            "verdict": c3_verdict,
            "author_verdict": c3_author_verdict,
            "gated_by_criterion_1": not c1_passed,
            "selfbuilt_a7_minus_eduardo_mean": float(sb_a7_edu["mean"]),
            "selfbuilt_a7_minus_eduardo_ci_low": sb_a7_edu_lo,
            "selfbuilt_a7_minus_eduardo_ci_high": sb_a7_edu_hi,
            "author_a7_minus_eduardo_mean": float(auth_a7_edu["mean"]),
            "author_a7_minus_eduardo_ci_low": auth_a7_edu_lo,
            "author_a7_minus_eduardo_ci_high": auth_a7_edu_hi,
        },
    }


def summarize_visible_token_and_failure_stats(
    records_by_arm_mode: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    *,
    arms: Sequence[str] = T085_ARMS_ORDER,
    modes: Sequence[str] = T085_ALL_MODES,
) -> dict[str, Any]:
    """Aggregate auxiliary descriptive stats (teacher/student visible tokens and failure counts)."""
    tok_by_arm: dict[str, Any] = {}
    fail_by_arm_mode: dict[str, Any] = {}
    for arm in arms:
        tok_recs = list(
            records_by_arm_mode.get((arm, "T"))
            or records_by_arm_mode.get((arm, "B"))
            or records_by_arm_mode.get((arm, "N"))
            or []
        )
        t_tot = 0
        s_tot = 0
        t_turns = 0
        s_turns = 0
        n_with_tok = 0
        method = "unknown"
        for r in tok_recs:
            ts = r.get("token_stats")
            if isinstance(ts, Mapping):
                n_with_tok += 1
                t_tot += int(ts.get("teacher_visible_tokens", 0))
                s_tot += int(ts.get("student_visible_tokens", 0))
                t_turns += int(ts.get("teacher_turns", 0))
                s_turns += int(ts.get("student_turns", 0))
                method = str(ts.get("token_count_method", method))
        tok_by_arm[arm] = {
            "n_dialogues_counted": n_with_tok,
            "teacher_visible_tokens_total": t_tot,
            "student_visible_tokens_total": s_tot,
            "teacher_visible_tokens_mean_per_dialogue": (t_tot / n_with_tok) if n_with_tok else 0.0,
            "student_visible_tokens_mean_per_dialogue": (s_tot / n_with_tok) if n_with_tok else 0.0,
            "teacher_visible_tokens_per_turn": (t_tot / t_turns) if t_turns else 0.0,
            "student_visible_tokens_per_turn": (s_tot / s_turns) if s_turns else 0.0,
            "token_count_method": method,
        }
        for mode in modes:
            recs = list(records_by_arm_mode.get((arm, mode)) or [])
            c = sum(int(r.get("calls", 0) or 0) for r in recs)
            f = sum(int(r.get("failures", 0) or 0) for r in recs)
            tf = sum(1 for r in recs if bool(r.get("tech_failed", False)))
            fail_by_arm_mode[f"{arm}:{mode}"] = {
                "n_records": len(recs),
                "calls": c,
                "failures": f,
                "tech_failed_slots": tf,
            }
    return {
        "visible_tokens_by_arm": tok_by_arm,
        "failures_by_arm_mode": fail_by_arm_mode,
    }


def compute_t085_attribution_stats(
    records_by_arm_mode: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = BOOTSTRAP_ALPHA,
    echo_net_upper_threshold: float = ECHO_NET_UPPER_THRESHOLD,
    expected_source_ids: Optional[Sequence[str]] = None,
    expected_dialogues_per_problem: Optional[int] = None,
    strict: bool = True,
) -> dict[str, Any]:
    """End-to-end T-085 statistics + three criteria + descriptive token/failure summary."""
    sb = compute_track_attribution(
        records_by_arm_mode,
        track="selfbuilt_gw",
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
        expected_source_ids=expected_source_ids,
        expected_dialogues_per_problem=expected_dialogues_per_problem,
        strict=strict,
    )
    auth = compute_track_attribution(
        records_by_arm_mode,
        track="author_g",
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
        expected_source_ids=expected_source_ids,
        expected_dialogues_per_problem=expected_dialogues_per_problem,
        strict=strict,
    )
    criteria = evaluate_three_criteria(
        sb, auth, echo_net_upper_threshold=echo_net_upper_threshold
    )
    aux_meta = summarize_visible_token_and_failure_stats(records_by_arm_mode)
    return {
        "tracks": {
            "selfbuilt_gw": sb,
            "author_g": auth,
        },
        "criteria": criteria,
        **aux_meta,
    }
