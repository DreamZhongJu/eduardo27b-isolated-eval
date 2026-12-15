"""T-069 statistics: same-batch cross-line picking, main judge Delta_clean,
independent T-065 selection-gain gate, and all card v2 descriptives.

Pure stdlib at import time. Reuses:
- T-063 ``score_rows_from_record`` (W-normalised G/W on self-built, p_post - p_pre on author)
- T-063 ``pick_arm`` (highest score on the OTHER line; ties -> lowest index)
- T-063 ``bootstrap_mean`` (problem-level paired bootstrap, 10,000 draws, seed=42)
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

from training.t069_clean_explain import t069_core as core
from training.t069_clean_explain import t069_posttest as posttest

# Reference levels from T-064 stage-1 receipt (结果/T-064_阶段1.md) for
# descriptive cross-batch drift only; never enter the main judge.
T064_STAGE1_REFERENCE = {
    core.PA3_ARM: {"self_built": 0.5173, "author": 0.4588},
    core.PA0_ARM: {"self_built": 0.0697, "author": 0.0239},
    core.SFT_ARM: {"self_built": 0.3205, "author": 0.3030},
}
T064_STAGE1_DELTA_SFT = 0.10542795858046271


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    return (sum(vals) / len(vals)) if vals else None


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("empty sample")
    idx = min(n - 1, max(0, int(round(q * (n - 1)))))
    return float(sorted_vals[idx])


def token_length_distribution(values: Sequence[Optional[int]]) -> dict:
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return {"n": 0, "mean": None, "median": None, "p25": None, "p75": None}
    return {
        "n": len(vals),
        "mean": _mean(vals),
        "median": _percentile(vals, 0.5),
        "p25": _percentile(vals, 0.25),
        "p75": _percentile(vals, 0.75),
    }


def _bootstrap(values: Mapping[str, float], *, seed: int, draws: int) -> dict:
    from training.t063_example_homework.t063_stats import bootstrap_mean

    return bootstrap_mean(values, seed=seed, draws=draws)


def _paired_diff_bootstrap(
    left: Mapping[str, Optional[float]],
    right: Mapping[str, Optional[float]],
    sids: Sequence[str],
    *,
    seed: int,
    draws: int,
) -> dict:
    vals: dict = {}
    for sid in sids:
        a = left.get(sid)
        b = right.get(sid)
        if a is not None and b is not None:
            vals[str(sid)] = float(a) - float(b)
    return _bootstrap(vals, seed=seed, draws=draws)


def _two_line_paired_diff(
    left_self: Mapping[str, Optional[float]],
    right_self: Mapping[str, Optional[float]],
    left_author: Mapping[str, Optional[float]],
    right_author: Mapping[str, Optional[float]],
    sids: Sequence[str],
    *,
    seed: int,
    draws: int,
) -> dict:
    """Compute per-line diffs and per-problem two-line average diff with bootstrap."""
    d_self = _paired_diff_bootstrap(left_self, right_self, sids, seed=seed, draws=draws)
    d_auth = _paired_diff_bootstrap(left_author, right_author, sids, seed=seed, draws=draws)
    avg_vals: dict = {}
    for sid in sids:
        a1, b1 = left_self.get(sid), right_self.get(sid)
        a2, b2 = left_author.get(sid), right_author.get(sid)
        if None not in (a1, b1, a2, b2):
            avg_vals[str(sid)] = 0.5 * ((float(a1) - float(b1)) + (float(a2) - float(b2)))
    d_avg = _bootstrap(avg_vals, seed=seed, draws=draws)
    return {
        "per_line": {"self_built": d_self, "author": d_auth},
        "two_line_mean": d_avg,
    }


# ── record-level verification ────────────────────────────────────────────────


def verify_recorded_seeds(records: Sequence[Mapping[str, Any]]) -> dict:
    """Verify recorded seeds in ``records`` have zero duplicates and strict
    two-line disjointness (if seed fields are present).
    """
    self_seeds: list = []
    author_seeds: list = []
    for rec in records:
        for var_seeds in rec.get("self_seeds") or []:
            self_seeds.extend(int(s) for s in var_seeds)
        auth = rec.get("author") or {}
        if auth.get("seeds"):
            author_seeds.extend(int(s) for s in auth["seeds"])
    self_set = set(self_seeds)
    author_set = set(author_seeds)
    self_dups = len(self_seeds) - len(self_set)
    author_dups = len(author_seeds) - len(author_set)
    overlap = len(self_set & author_set)
    if self_dups > 0 or author_dups > 0 or overlap > 0:
        raise core.SeedCollisionError(
            f"recorded seed collision: self_dups={self_dups} author_dups={author_dups} overlap={overlap}"
        )
    return {
        "self_seeds_total": len(self_seeds),
        "author_seeds_total": len(author_seeds),
        "seed_duplicates": 0,
        "two_line_seed_overlap": 0,
    }


def verify_recorded_budgets(
    records: Sequence[Mapping[str, Any]],
    *,
    allocator: Optional[Callable[..., Sequence[int]]] = None,
    total_attempts: int = core.TOTAL_ATTEMPTS,
) -> dict:
    """Verify every context record has 16 attempts per line and per-variant
    counts match T-064's ``allocate_simple_attempts`` (when variants present).
    """
    checked = 0
    for rec in records:
        self_vars = rec.get("self_variants") or []
        self_outcomes = rec.get("self_outcomes") or []
        if len(self_outcomes) != len(self_vars):
            raise core.BudgetMismatchError(
                f"self_outcomes len {len(self_outcomes)} != self_variants len {len(self_vars)}"
            )
        got_self = [len(o) for o in self_outcomes]
        if sum(got_self) != int(total_attempts):
            raise core.BudgetMismatchError(
                f"self_built total attempts {sum(got_self)} != {int(total_attempts)}"
            )
        if allocator is not None and self_vars:
            from types import SimpleNamespace

            duck = [SimpleNamespace(**v) for v in self_vars]
            want_self = posttest.allocate_attempts_verified(
                duck, total_attempts=int(total_attempts), allocator=allocator
            )
            if got_self != want_self:
                raise core.BudgetMismatchError(
                    f"self_built per-variant counts {got_self} != allocator {want_self}"
                )
        elif rec.get("self_alloc") and got_self != [int(x) for x in rec["self_alloc"]]:
            raise core.BudgetMismatchError(
                f"self_built per-variant counts {got_self} != recorded self_alloc {rec['self_alloc']}"
            )
        auth = rec.get("author")
        if auth is not None:
            auth_outcomes = auth.get("outcomes") or []
            if len(auth_outcomes) != int(total_attempts):
                raise core.BudgetMismatchError(
                    f"author total attempts {len(auth_outcomes)} != {int(total_attempts)}"
                )
        checked += 1
    return {"records_checked": checked, "budget_ok": True}


# ── scoring & same-batch cross-line picking ──────────────────────────────────


def score_records(
    records: Sequence[Mapping[str, Any]],
    *,
    score_fn: Any = None,
    wnorm_fn: Any = None,
) -> list:
    """Convert raw posttest records into per-(record, line) score rows via T-063."""
    if score_fn is None:
        from training.t063_example_homework.t063_posttest import score_rows_from_record

        score_fn = score_rows_from_record
    rows: list = []
    for rec in records:
        parsed = core.parse_explanation_arm(str(rec.get("arm") or ""))
        slot = rec.get("slot")
        if slot is None and parsed is not None:
            slot = parsed[1]
        for row in score_fn(rec, wnorm_fn=wnorm_fn):
            row = dict(row)
            row["slot"] = (int(slot) if slot is not None else None)
            row["dialogue_idx"] = int(rec.get("dialogue_idx") or 0)
            row["visible_tokens"] = rec.get("visible_tokens")
            rows.append(row)
    return rows


def index_scores(
    rows: Sequence[Mapping[str, Any]],
    *,
    included_sids: Optional[Sequence[str]] = None,
    paired_slot_ids_per_problem: Optional[Mapping[str, Sequence[int]]] = None,
) -> dict:
    """Organize per-context scores into CLEAN[sid][slot], RAW[sid][slot],
    SFT[sid][dialogue_idx], PA0[sid], PA3[sid] restricted strictly to the
    unified problem set and paired slots.
    """
    keep_sids = (
        set(str(s) for s in included_sids) if included_sids is not None else None
    )
    clean_map: dict = {}
    raw_map: dict = {}
    sft_map: dict = {}
    pa0_map: dict = {}
    pa3_map: dict = {}
    tokens_by_key: dict = {}

    for row in rows:
        sid = str(row["sid"])
        if keep_sids is not None and sid not in keep_sids:
            continue
        arm = str(row["arm"])
        line = str(row["line"])
        val = row.get("full")
        if line not in core.LINES:
            continue

        parsed = core.parse_explanation_arm(arm)
        if parsed is not None:
            kind, slot = parsed
            target = clean_map if kind == "CLEAN" else raw_map
            target.setdefault(sid, {}).setdefault(slot, {})[line] = (
                float(val) if val is not None else None
            )
            tokens_by_key.setdefault((sid, arm, 0), row.get("visible_tokens"))
        elif arm == core.SFT_ARM:
            d_idx = int(row.get("dialogue_idx") or 0)
            sft_map.setdefault(sid, {}).setdefault(d_idx, {})[line] = (
                float(val) if val is not None else None
            )
            tokens_by_key.setdefault((sid, arm, d_idx), row.get("visible_tokens"))
        elif arm == core.PA0_ARM:
            pa0_map.setdefault(sid, {})[line] = float(val) if val is not None else None
        elif arm == core.PA3_ARM:
            pa3_map.setdefault(sid, {})[line] = float(val) if val is not None else None

    if included_sids is not None:
        ordered_sids = [str(s) for s in included_sids]
    else:
        all_sids = set(clean_map) | set(raw_map) | set(sft_map) | set(pa0_map) | set(pa3_map)
        ordered_sids = sorted(all_sids)

    # Determine strict paired slots per problem (intersection of CLEAN and RAW,
    # also intersected with paired_slot_ids_per_problem when provided).
    paired_slots: dict = {}
    for sid in ordered_sids:
        c_slots = set((clean_map.get(sid) or {}).keys())
        r_slots = set((raw_map.get(sid) or {}).keys())
        both = c_slots & r_slots
        if paired_slot_ids_per_problem is not None:
            both = both & set(int(x) for x in (paired_slot_ids_per_problem.get(sid) or ()))
        paired_slots[sid] = sorted(both)

    return {
        "sids": ordered_sids,
        "paired_slots": paired_slots,
        "clean": clean_map,
        "raw": raw_map,
        "sft": sft_map,
        "pa0": pa0_map,
        "pa3": pa3_map,
        "tokens_by_key": tokens_by_key,
    }


def compute_problem_metrics(indexed: Mapping[str, Any]) -> dict:
    """Compute per-problem EX-pickA, EX-pickS, EX-mean, EX-1 for CLEAN & RAW,
    SFT-mean / SFT-pickA / SFT-pickS, PA-0, PA-3, and same-slot RAW - CLEAN.

    Cross-line picking strictly reuses ``t063_sft_compare.pick_arm`` (ties go to
    the lowest slot/dialogue index; picking ONLY looks at the other line).
    """
    from training.t063_example_homework.t063_sft_compare import pick_arm

    sids = list(indexed["sids"])
    paired_slots = indexed["paired_slots"]
    clean_map = indexed["clean"]
    raw_map = indexed["raw"]
    sft_map = indexed["sft"]
    pa0_map = indexed["pa0"]
    pa3_map = indexed["pa3"]

    metrics: dict = {
        "clean_pickA_self": {},
        "clean_pickS_author": {},
        "clean_mean_self": {},
        "clean_mean_author": {},
        "clean_ex1_self": {},
        "clean_ex1_author": {},
        "raw_pickA_self": {},
        "raw_pickS_author": {},
        "raw_mean_self": {},
        "raw_mean_author": {},
        "raw_ex1_self": {},
        "raw_ex1_author": {},
        "sft_mean_self": {},
        "sft_mean_author": {},
        "sft_pickA_self": {},
        "sft_pickS_author": {},
        "pa0_self": {},
        "pa0_author": {},
        "pa3_self": {},
        "pa3_author": {},
        "same_slot_raw_minus_clean_self": {},
        "same_slot_raw_minus_clean_author": {},
        "picks": {},
    }

    for sid in sids:
        slots = list(paired_slots.get(sid) or [])
        slot_labels = [core.ex_arm_name(j) for j in slots]

        # ── CLEAN ────────────────────────────────────────────────────────────
        c_per = clean_map.get(sid) or {}
        c_auth_scores = {
            core.ex_arm_name(j): (c_per.get(j) or {}).get("author") for j in slots
        }
        c_self_scores = {
            core.ex_arm_name(j): (c_per.get(j) or {}).get("self_built") for j in slots
        }
        c_pick_a = pick_arm(c_auth_scores, slot_labels)  # pick on author -> eval on self
        c_pick_s = pick_arm(c_self_scores, slot_labels)  # pick on self -> eval on author
        metrics["clean_pickA_self"][sid] = c_self_scores.get(c_pick_a) if c_pick_a else None
        metrics["clean_pickS_author"][sid] = c_auth_scores.get(c_pick_s) if c_pick_s else None
        metrics["clean_mean_self"][sid] = _mean([c_self_scores[lbl] for lbl in slot_labels])
        metrics["clean_mean_author"][sid] = _mean([c_auth_scores[lbl] for lbl in slot_labels])
        if 1 in slots:
            metrics["clean_ex1_self"][sid] = c_self_scores.get("EX-1")
            metrics["clean_ex1_author"][sid] = c_auth_scores.get("EX-1")

        # ── RAW ──────────────────────────────────────────────────────────────
        r_per = raw_map.get(sid) or {}
        r_auth_scores = {
            core.ex_arm_name(j): (r_per.get(j) or {}).get("author") for j in slots
        }
        r_self_scores = {
            core.ex_arm_name(j): (r_per.get(j) or {}).get("self_built") for j in slots
        }
        r_pick_a = pick_arm(r_auth_scores, slot_labels)
        r_pick_s = pick_arm(r_self_scores, slot_labels)
        metrics["raw_pickA_self"][sid] = r_self_scores.get(r_pick_a) if r_pick_a else None
        metrics["raw_pickS_author"][sid] = r_auth_scores.get(r_pick_s) if r_pick_s else None
        metrics["raw_mean_self"][sid] = _mean([r_self_scores[lbl] for lbl in slot_labels])
        metrics["raw_mean_author"][sid] = _mean([r_auth_scores[lbl] for lbl in slot_labels])
        if 1 in slots:
            metrics["raw_ex1_self"][sid] = r_self_scores.get("EX-1")
            metrics["raw_ex1_author"][sid] = r_auth_scores.get("EX-1")

        # ── Same-slot RAW - CLEAN (within-problem average over paired slots) ─
        ss_self = [
            float(r_self_scores[lbl]) - float(c_self_scores[lbl])
            for lbl in slot_labels
            if r_self_scores.get(lbl) is not None and c_self_scores.get(lbl) is not None
        ]
        ss_auth = [
            float(r_auth_scores[lbl]) - float(c_auth_scores[lbl])
            for lbl in slot_labels
            if r_auth_scores.get(lbl) is not None and c_auth_scores.get(lbl) is not None
        ]
        metrics["same_slot_raw_minus_clean_self"][sid] = _mean(ss_self)
        metrics["same_slot_raw_minus_clean_author"][sid] = _mean(ss_auth)

        # ── SFT (4 dialogues: D-0..D-3) ──────────────────────────────────────
        s_per = sft_map.get(sid) or {}
        d_indices = sorted(s_per.keys())
        d_labels = [f"D-{d}" for d in d_indices]
        s_auth_scores = {f"D-{d}": (s_per.get(d) or {}).get("author") for d in d_indices}
        s_self_scores = {f"D-{d}": (s_per.get(d) or {}).get("self_built") for d in d_indices}
        s_pick_a = pick_arm(s_auth_scores, d_labels)
        s_pick_s = pick_arm(s_self_scores, d_labels)
        metrics["sft_mean_self"][sid] = _mean([s_self_scores[lbl] for lbl in d_labels])
        metrics["sft_mean_author"][sid] = _mean([s_auth_scores[lbl] for lbl in d_labels])
        metrics["sft_pickA_self"][sid] = s_self_scores.get(s_pick_a) if s_pick_a else None
        metrics["sft_pickS_author"][sid] = s_auth_scores.get(s_pick_s) if s_pick_s else None

        # ── PA-0 & PA-3 ──────────────────────────────────────────────────────
        metrics["pa0_self"][sid] = (pa0_map.get(sid) or {}).get("self_built")
        metrics["pa0_author"][sid] = (pa0_map.get(sid) or {}).get("author")
        metrics["pa3_self"][sid] = (pa3_map.get(sid) or {}).get("self_built")
        metrics["pa3_author"][sid] = (pa3_map.get(sid) or {}).get("author")

        metrics["picks"][sid] = {
            "clean_author_pick": c_pick_a,
            "clean_self_pick": c_pick_s,
            "raw_author_pick": r_pick_a,
            "raw_self_pick": r_pick_s,
            "sft_author_pick": s_pick_a,
            "sft_self_pick": s_pick_s,
        }

    return metrics


def _pick_hist(picks: Mapping[str, Mapping[str, Optional[str]]], key: str) -> dict:
    hist: dict = {}
    for per in picks.values():
        val = per.get(key)
        if val is not None:
            hist[str(val)] = hist.get(str(val), 0) + 1
    return dict(sorted(hist.items()))


def positive_control(
    metrics: Mapping[str, Any],
    sids: Sequence[str],
    *,
    threshold: float = core.POSITIVE_CONTROL_THRESHOLD,
    seed: int = core.DEFAULT_SEED,
    draws: int = core.DEFAULT_DRAWS,
) -> dict:
    """PA-3 - PA-0 >= +0.20 on BOTH lines; otherwise neither main judge nor T-065 gate is read."""
    res_self = _paired_diff_bootstrap(
        metrics["pa3_self"], metrics["pa0_self"], sids, seed=seed, draws=draws
    )
    res_auth = _paired_diff_bootstrap(
        metrics["pa3_author"], metrics["pa0_author"], sids, seed=seed, draws=draws
    )
    passed = bool(
        res_self.get("mean") is not None
        and res_auth.get("mean") is not None
        and float(res_self["mean"]) >= float(threshold)
        and float(res_auth["mean"]) >= float(threshold)
    )
    return {
        "threshold": float(threshold),
        "per_line": {"self_built": res_self, "author": res_auth},
        "passed": passed,
    }


def context_length_report(
    indexed: Mapping[str, Any],
    picks: Mapping[str, Mapping[str, Optional[str]]],
) -> dict:
    tokens_by_key = indexed["tokens_by_key"]
    paired_slots = indexed["paired_slots"]
    sids = indexed["sids"]

    clean_all: list = []
    raw_all: list = []
    sft_all: list = []
    clean_picked: list = []
    raw_picked: list = []

    for sid in sids:
        for j in paired_slots.get(sid) or []:
            c_tok = tokens_by_key.get((sid, core.clean_arm_name(j), 0))
            r_tok = tokens_by_key.get((sid, core.raw_arm_name(j), 0))
            if c_tok is not None:
                clean_all.append(c_tok)
            if r_tok is not None:
                raw_all.append(r_tok)
        for d in range(core.DIALOGUES_PER_PROBLEM):
            s_tok = tokens_by_key.get((sid, core.SFT_ARM, d))
            if s_tok is not None:
                sft_all.append(s_tok)
        p = picks.get(sid) or {}
        for k in ("clean_author_pick", "clean_self_pick"):
            arm_lbl = p.get(k)
            if arm_lbl and arm_lbl.startswith("EX-"):
                tok = tokens_by_key.get((sid, f"CLEAN-{arm_lbl}", 0))
                if tok is not None:
                    clean_picked.append(tok)
        for k in ("raw_author_pick", "raw_self_pick"):
            arm_lbl = p.get(k)
            if arm_lbl and arm_lbl.startswith("EX-"):
                tok = tokens_by_key.get((sid, f"RAW-{arm_lbl}", 0))
                if tok is not None:
                    raw_picked.append(tok)

    return {
        "clean_explanations": token_length_distribution(clean_all),
        "raw_explanations": token_length_distribution(raw_all),
        "sft_dialogues": token_length_distribution(sft_all),
        "clean_picked_explanations": token_length_distribution(clean_picked),
        "raw_picked_explanations": token_length_distribution(raw_picked),
    }


def build_summary(
    *,
    records: Sequence[Mapping[str, Any]],
    included_sids: Sequence[str],
    paired_slot_ids_per_problem: Optional[Mapping[str, Sequence[int]]] = None,
    clean_audit: Optional[Mapping[str, Any]] = None,
    input_sha256: Mapping[str, str] = (),
    stop_line_triggered: bool = False,
    seed: int = core.DEFAULT_SEED,
    draws: int = core.DEFAULT_DRAWS,
    score_fn: Any = None,
    wnorm_fn: Any = None,
    allocator: Optional[Callable[..., Sequence[int]]] = None,
) -> dict:
    """Build the complete card v2 statistics summary (IDs, counts, floats only)."""
    shared_ppre = core.assert_shared_author_p_pre(records)
    seed_check = verify_recorded_seeds(records)
    budget_check = verify_recorded_budgets(records, allocator=allocator)
    tech = posttest.posttest_tech_failure_summary(records)

    rows = score_records(records, score_fn=score_fn, wnorm_fn=wnorm_fn)
    indexed = index_scores(
        rows,
        included_sids=included_sids,
        paired_slot_ids_per_problem=paired_slot_ids_per_problem,
    )
    sids = indexed["sids"]
    metrics = compute_problem_metrics(indexed)

    control = positive_control(metrics, sids, seed=seed, draws=draws)

    # ── Main Judge: Delta_clean = CLEAN EX-pick - SFT-mean ───────────────────
    delta_clean_full = _two_line_paired_diff(
        metrics["clean_pickA_self"],
        metrics["sft_mean_self"],
        metrics["clean_pickS_author"],
        metrics["sft_mean_author"],
        sids,
        seed=seed,
        draws=draws,
    )
    delta_clean = delta_clean_full["two_line_mean"]

    # ── Independent T-065 Gate: CLEAN (EX-pick - EX-mean) ────────────────────
    clean_selection_gain = _two_line_paired_diff(
        metrics["clean_pickA_self"],
        metrics["clean_mean_self"],
        metrics["clean_pickS_author"],
        metrics["clean_mean_author"],
        sids,
        seed=seed,
        draws=draws,
    )

    any_stop = bool(stop_line_triggered or tech["stop_tech_failure"])
    control_ok = bool(control["passed"])
    main_verdict = core.read_delta_clean(
        delta_clean,
        positive_control_passed=control_ok,
        stop_line_triggered=any_stop,
    )
    t065_gate = core.read_t065_gate(
        clean_selection_gain,
        positive_control_passed=control_ok,
        stop_line_triggered=any_stop,
    )

    # ── Descriptives (never change verdicts) ─────────────────────────────────
    # 1. Thinking effect: same-slot RAW - CLEAN (within-problem avg -> equal-weight across problems)
    ss_self_vals = {
        sid: float(v)
        for sid, v in metrics["same_slot_raw_minus_clean_self"].items()
        if v is not None
    }
    ss_auth_vals = {
        sid: float(v)
        for sid, v in metrics["same_slot_raw_minus_clean_author"].items()
        if v is not None
    }
    ss_avg_vals = {
        sid: 0.5 * (ss_self_vals[sid] + ss_auth_vals[sid])
        for sid in sids
        if sid in ss_self_vals and sid in ss_auth_vals
    }
    thinking_effect_same_slot = {
        "per_line": {
            "self_built": _bootstrap(ss_self_vals, seed=seed, draws=draws),
            "author": _bootstrap(ss_auth_vals, seed=seed, draws=draws),
        },
        "two_line_mean": _bootstrap(ss_avg_vals, seed=seed, draws=draws),
    }

    # 2. RAW EX-pick - CLEAN EX-pick (problem-paired; includes re-picking effect)
    raw_pick_minus_clean_pick = _two_line_paired_diff(
        metrics["raw_pickA_self"],
        metrics["clean_pickA_self"],
        metrics["raw_pickS_author"],
        metrics["clean_pickS_author"],
        sids,
        seed=seed,
        draws=draws,
    )

    # 3. Comparison with T-064: RAW EX-pick - SFT-mean
    raw_pick_minus_sft_mean = _two_line_paired_diff(
        metrics["raw_pickA_self"],
        metrics["sft_mean_self"],
        metrics["raw_pickS_author"],
        metrics["sft_mean_author"],
        sids,
        seed=seed,
        draws=draws,
    )

    # 4. Same picking rule across modalities: CLEAN EX-pick - SFT-pick
    clean_pick_minus_sft_pick = _two_line_paired_diff(
        metrics["clean_pickA_self"],
        metrics["sft_pickA_self"],
        metrics["clean_pickS_author"],
        metrics["sft_pickS_author"],
        sids,
        seed=seed,
        draws=draws,
    )

    # 5. Unpicked means vs SFT-mean, and RAW selection gain
    clean_mean_minus_sft_mean = _two_line_paired_diff(
        metrics["clean_mean_self"],
        metrics["sft_mean_self"],
        metrics["clean_mean_author"],
        metrics["sft_mean_author"],
        sids,
        seed=seed,
        draws=draws,
    )
    raw_mean_minus_sft_mean = _two_line_paired_diff(
        metrics["raw_mean_self"],
        metrics["sft_mean_self"],
        metrics["raw_mean_author"],
        metrics["sft_mean_author"],
        sids,
        seed=seed,
        draws=draws,
    )
    raw_selection_gain = _two_line_paired_diff(
        metrics["raw_pickA_self"],
        metrics["raw_mean_self"],
        metrics["raw_pickS_author"],
        metrics["raw_mean_author"],
        sids,
        seed=seed,
        draws=draws,
    )

    # 6. Old baseline EX-1 (subset of included problems where slot 1 is paired)
    ex1_sids = [sid for sid in sids if 1 in (indexed["paired_slots"].get(sid) or [])]
    old_baseline_ex1 = {
        "n_ex1_valid": len(ex1_sids),
        "clean_ex1_minus_sft_mean": _two_line_paired_diff(
            metrics["clean_ex1_self"],
            metrics["sft_mean_self"],
            metrics["clean_ex1_author"],
            metrics["sft_mean_author"],
            ex1_sids,
            seed=seed,
            draws=draws,
        ),
        "clean_pick_minus_clean_ex1": _two_line_paired_diff(
            metrics["clean_pickA_self"],
            metrics["clean_ex1_self"],
            metrics["clean_pickS_author"],
            metrics["clean_ex1_author"],
            ex1_sids,
            seed=seed,
            draws=draws,
        ),
        "raw_ex1_minus_sft_mean": _two_line_paired_diff(
            metrics["raw_ex1_self"],
            metrics["sft_mean_self"],
            metrics["raw_ex1_author"],
            metrics["sft_mean_author"],
            ex1_sids,
            seed=seed,
            draws=draws,
        ),
        "raw_ex1_minus_clean_ex1": _two_line_paired_diff(
            metrics["raw_ex1_self"],
            metrics["clean_ex1_self"],
            metrics["raw_ex1_author"],
            metrics["clean_ex1_author"],
            ex1_sids,
            seed=seed,
            draws=draws,
        ),
    }

    # 7. Arm levels on both lines
    levels = {
        "self_built": {
            "PA-0": _mean([metrics["pa0_self"].get(s) for s in sids]),
            "PA-3": _mean([metrics["pa3_self"].get(s) for s in sids]),
            "CLEAN_EX_pickA": _mean([metrics["clean_pickA_self"].get(s) for s in sids]),
            "CLEAN_EX_mean": _mean([metrics["clean_mean_self"].get(s) for s in sids]),
            "CLEAN_EX_1": _mean([metrics["clean_ex1_self"].get(s) for s in ex1_sids]),
            "RAW_EX_pickA": _mean([metrics["raw_pickA_self"].get(s) for s in sids]),
            "RAW_EX_mean": _mean([metrics["raw_mean_self"].get(s) for s in sids]),
            "RAW_EX_1": _mean([metrics["raw_ex1_self"].get(s) for s in ex1_sids]),
            "SFT_mean": _mean([metrics["sft_mean_self"].get(s) for s in sids]),
            "SFT_pickA": _mean([metrics["sft_pickA_self"].get(s) for s in sids]),
        },
        "author": {
            "PA-0": _mean([metrics["pa0_author"].get(s) for s in sids]),
            "PA-3": _mean([metrics["pa3_author"].get(s) for s in sids]),
            "CLEAN_EX_pickS": _mean([metrics["clean_pickS_author"].get(s) for s in sids]),
            "CLEAN_EX_mean": _mean([metrics["clean_mean_author"].get(s) for s in sids]),
            "CLEAN_EX_1": _mean([metrics["clean_ex1_author"].get(s) for s in ex1_sids]),
            "RAW_EX_pickS": _mean([metrics["raw_pickS_author"].get(s) for s in sids]),
            "RAW_EX_mean": _mean([metrics["raw_mean_author"].get(s) for s in sids]),
            "RAW_EX_1": _mean([metrics["raw_ex1_author"].get(s) for s in ex1_sids]),
            "SFT_mean": _mean([metrics["sft_mean_author"].get(s) for s in sids]),
            "SFT_pickS": _mean([metrics["sft_pickS_author"].get(s) for s in sids]),
        },
    }

    # 8. Cross-batch drift vs T-064
    drift_vs_t064: dict = {}
    arm_level_key = {
        core.PA3_ARM: "PA-3",
        core.PA0_ARM: "PA-0",
        core.SFT_ARM: "SFT_mean",
    }
    for arm, ref in T064_STAGE1_REFERENCE.items():
        lk = arm_level_key[arm]
        drift_vs_t064[arm] = {}
        for line in core.LINES:
            ours = levels[line].get(lk)
            drift_vs_t064[arm][line] = (
                (float(ours) - float(ref[line])) if ours is not None else None
            )
    raw_delta_mean = (raw_pick_minus_sft_mean.get("two_line_mean") or {}).get("mean")
    drift_vs_t064["raw_pick_minus_sft_vs_t064_delta_sft"] = (
        (float(raw_delta_mean) - float(T064_STAGE1_DELTA_SFT))
        if raw_delta_mean is not None
        else None
    )

    # 9. Pick diagnostics
    picks = metrics["picks"]
    pick_diagnostics = {
        "clean_same_pick_problems": sum(
            1
            for p in picks.values()
            if p["clean_author_pick"] is not None
            and p["clean_author_pick"] == p["clean_self_pick"]
        ),
        "raw_same_pick_problems": sum(
            1
            for p in picks.values()
            if p["raw_author_pick"] is not None
            and p["raw_author_pick"] == p["raw_self_pick"]
        ),
        "sft_same_pick_problems": sum(
            1
            for p in picks.values()
            if p["sft_author_pick"] is not None
            and p["sft_author_pick"] == p["sft_self_pick"]
        ),
        "raw_vs_clean_same_pick_author_line": sum(
            1
            for p in picks.values()
            if p["clean_author_pick"] is not None
            and p["clean_author_pick"] == p["raw_author_pick"]
        ),
        "raw_vs_clean_same_pick_self_line": sum(
            1
            for p in picks.values()
            if p["clean_self_pick"] is not None
            and p["clean_self_pick"] == p["raw_self_pick"]
        ),
        "clean_author_pick_hist": _pick_hist(picks, "clean_author_pick"),
        "clean_self_pick_hist": _pick_hist(picks, "clean_self_pick"),
        "raw_author_pick_hist": _pick_hist(picks, "raw_author_pick"),
        "raw_self_pick_hist": _pick_hist(picks, "raw_self_pick"),
    }

    paired_counts = {sid: len(indexed["paired_slots"].get(sid) or []) for sid in sids}

    summary = {
        "n_problems_included": len(sids),
        "paired_slots_total_scored": sum(paired_counts.values()),
        "paired_slots_per_problem": dict(sorted(paired_counts.items())),
        "shared_author_p_pre_problems": shared_ppre,
        "seed_verification": seed_check,
        "budget_verification": budget_check,
        "positive_control": control,
        "delta_clean": delta_clean,
        "delta_clean_per_line": delta_clean_full["per_line"],
        "verdict": main_verdict,
        "t065_selection_gain": clean_selection_gain,
        "t065_gate": t065_gate,
        "descriptives": {
            "thinking_effect_same_slot_raw_minus_clean": thinking_effect_same_slot,
            "raw_pick_minus_clean_pick": raw_pick_minus_clean_pick,
            "raw_pick_minus_sft_mean": raw_pick_minus_sft_mean,
            "raw_selection_gain": raw_selection_gain,
            "clean_pick_minus_sft_pick": clean_pick_minus_sft_pick,
            "clean_mean_minus_sft_mean": clean_mean_minus_sft_mean,
            "raw_mean_minus_sft_mean": raw_mean_minus_sft_mean,
            "old_baseline_ex1": old_baseline_ex1,
            "levels": levels,
            "pick_diagnostics": pick_diagnostics,
            "cross_batch_drift_vs_t064": drift_vs_t064,
        },
        "context_lengths": context_length_report(indexed, picks),
        "posttest_tech": tech,
        "clean_audit": (dict(clean_audit) if clean_audit is not None else None),
        "input_sha256": dict(input_sha256),
    }
    core.assert_no_text_leak(summary)
    return summary
