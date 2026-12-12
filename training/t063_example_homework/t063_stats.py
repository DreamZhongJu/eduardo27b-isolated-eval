"""T-063 statistics: main judge (cross-line selection) and descriptive quantities.

Pure stdlib. The per-problem bootstrap loop mirrors kit-v19
``cluster_bootstrap_paired_diff``: ``random.Random(seed)``, resample problem ids
with replacement, sort the draws, linear-interpolated 2.5 / 97.5 percentiles.

Every quantity works on the explanations that actually exist for a problem: a
problem with 6 or 7 valid explanations stays in, and the missing ``EX-j`` arms
are simply not part of its argmax / mean.
"""
from __future__ import annotations

import math
import random
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from training.t063_example_homework.t063_core import EX_ARMS, LINES

DEFAULT_SEED = 42
DEFAULT_DRAWS = 10000


def percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def argmax_lowest_index(values: Sequence[float]) -> int:
    best_i = 0
    best_v = values[0]
    for i in range(1, len(values)):
        if values[i] > best_v:
            best_i, best_v = i, values[i]
    return best_i


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def sample_variance(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return sum((v - m) ** 2 for v in values) / (len(values) - 1)


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = mean(rx), mean(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    return sxy / math.sqrt(sxx * syy)


def bootstrap_mean(
    values: Mapping[str, float],
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    ids = sorted(values)
    if not ids:
        return {
            "mean": None,
            "ci_lo": None,
            "ci_hi": None,
            "half_width": None,
            "n_problems": 0,
            "draws": draws,
            "valid_draws": 0,
        }
    k = len(ids)
    rng = random.Random(seed)
    draws_vals: list[float] = []
    for _ in range(draws):
        sampled = rng.choices(ids, k=k)
        draws_vals.append(sum(values[i] for i in sampled) / k)
    draws_vals.sort()
    lo = percentile(draws_vals, 0.025)
    hi = percentile(draws_vals, 0.975)
    return {
        "mean": float(sum(values[i] for i in ids) / k),
        "ci_lo": lo,
        "ci_hi": hi,
        "half_width": (hi - lo) / 2.0,
        "n_problems": k,
        "draws": draws,
        "valid_draws": len(draws_vals),
    }


class ScoreTable:
    """Per-problem scores for (line, arm) plus split halves and note lengths."""

    def __init__(
        self,
        *,
        full: Mapping[tuple[str, str, str], float],
        halves: Optional[Mapping[tuple[str, str, str], tuple[Optional[float], Optional[float]]]] = None,
        visible_tokens: Optional[Mapping[tuple[str, str], int]] = None,
    ) -> None:
        self.full = {tuple(k): float(v) for k, v in dict(full).items()}
        self.halves = {tuple(k): tuple(v) for k, v in dict(halves or {}).items()}
        self.visible_tokens = {tuple(k): int(v) for k, v in dict(visible_tokens or {}).items()}

    def get(self, line: str, arm: str, sid: str) -> Optional[float]:
        return self.full.get((line, arm, sid))

    def half(self, line: str, arm: str, sid: str, which: int) -> Optional[float]:
        h = self.halves.get((line, arm, sid))
        if h is None:
            return None
        return h[which]

    def tokens(self, arm: str, sid: str) -> Optional[int]:
        return self.visible_tokens.get((arm, sid))

    def arms_present(self, line: str, sid: str, arms: Sequence[str]) -> list[str]:
        return [a for a in arms if self.full.get((line, a, sid)) is not None]

    def problems_with_any(self, line: str, arms: Sequence[str]) -> list[str]:
        sids = {k[2] for k in self.full if k[0] == line and k[1] in arms}
        return sorted(sid for sid in sids if self.arms_present(line, sid, arms))

    def problems(self, line: str, arms: Sequence[str]) -> list[str]:
        sids = {k[2] for k in self.full if k[0] == line and k[1] in arms}
        return sorted(
            sid
            for sid in sids
            if all(self.full.get((line, a, sid)) is not None for a in arms)
        )

    def both_line_problems(self, arms: Sequence[str]) -> list[str]:
        per_line = [set(self.problems(line, arms)) for line in LINES]
        return sorted(set.intersection(*per_line)) if per_line else []

    def subset(self, sids: Iterable[str]) -> "ScoreTable":
        keep = set(sids)
        return ScoreTable(
            full={k: v for k, v in self.full.items() if k[2] in keep},
            halves={k: v for k, v in self.halves.items() if k[2] in keep},
            visible_tokens={
                k: v for k, v in self.visible_tokens.items() if k[1] in keep
            },
        )


def build_score_table(rows: Sequence[Mapping[str, Any]]) -> ScoreTable:
    """Build a ScoreTable from stage-1 score rows.

    Each row carries ``line``, ``arm``, ``sid``, ``full`` and optionally ``odd`` /
    ``even`` halves and ``visible_tokens``. Rows without a full score are skipped so
    the problem simply lacks that arm.
    """
    full: dict[tuple[str, str, str], float] = {}
    halves: dict[tuple[str, str, str], tuple[Optional[float], Optional[float]]] = {}
    tokens: dict[tuple[str, str], int] = {}
    for r in rows:
        if r.get("full") is None:
            continue
        key = (str(r["line"]), str(r["arm"]), str(r["sid"]))
        full[key] = float(r["full"])
        if r.get("odd") is not None and r.get("even") is not None:
            halves[key] = (float(r["odd"]), float(r["even"]))
        if r.get("visible_tokens") is not None:
            tokens[(str(r["arm"]), str(r["sid"]))] = int(r["visible_tokens"])
    return ScoreTable(full=full, halves=halves, visible_tokens=tokens)


def kept_indices_without_answer_overlap(
    variants: Sequence[Mapping[str, Any]],
    source_answer: str,
    *,
    equiv_fn: Callable[[str, str], bool],
) -> tuple[list[int], int]:
    """Indices of variants whose answer differs from the example answer (D9).

    ``equiv_fn`` is kit-v19's ``validate_g2_math_equivalence`` wrapper in production.
    """
    kept: list[int] = []
    dropped = 0
    for idx, v in enumerate(variants):
        if equiv_fn(str(v.get("answer") or ""), str(source_answer or "")):
            dropped += 1
        else:
            kept.append(idx)
    return kept, dropped


def _cross_line_problem_values(
    table: ScoreTable,
    *,
    arms: Sequence[str] = EX_ARMS,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """Per-problem cross-line selection values.

    Returns (delta_cross, author_pick_self_eval, self_pick_author_eval, d1_like)
    where d1_like is the same quantity with the explanation mean instead of the
    cross-line pick, i.e. what delta_cross collapses to when nothing transfers.
    """
    delta: dict[str, float] = {}
    dir_auth: dict[str, float] = {}
    dir_self: dict[str, float] = {}
    d1_like: dict[str, float] = {}
    for sid in table.both_line_problems(("PA-3",)):
        pa3_auth = table.get("author", "PA-3", sid)
        pa3_self = table.get("self_built", "PA-3", sid)
        if pa3_auth is None or pa3_self is None:
            continue
        usable = [
            a
            for a in arms
            if table.get("author", a, sid) is not None
            and table.get("self_built", a, sid) is not None
        ]
        if not usable:
            continue
        a_vals = [float(table.get("author", a, sid)) for a in usable]
        s_vals = [float(table.get("self_built", a, sid)) for a in usable]
        j_auth = argmax_lowest_index(a_vals)
        j_self = argmax_lowest_index(s_vals)
        d_auth_pick = s_vals[j_auth] - float(pa3_self)
        d_self_pick = a_vals[j_self] - float(pa3_auth)
        dir_auth[sid] = d_auth_pick
        dir_self[sid] = d_self_pick
        delta[sid] = 0.5 * (d_auth_pick + d_self_pick)
        d1_like[sid] = 0.5 * (
            (mean(s_vals) - float(pa3_self)) + (mean(a_vals) - float(pa3_auth))
        )
    return delta, dir_auth, dir_self, d1_like


def delta_cross(
    table: ScoreTable,
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
    arms: Sequence[str] = EX_ARMS,
) -> dict[str, Any]:
    """Main judge: pick the best explanation on one line, score it on the other."""
    delta, dir_auth, dir_self, d1_like = _cross_line_problem_values(table, arms=arms)
    main = bootstrap_mean(delta, seed=seed, draws=draws)
    return {
        "delta_cross": main,
        "direction_author_pick_self_eval": bootstrap_mean(dir_auth, seed=seed, draws=draws),
        "direction_self_pick_author_eval": bootstrap_mean(dir_self, seed=seed, draws=draws),
        "d1_like_no_transfer": bootstrap_mean(d1_like, seed=seed, draws=draws),
        "n_problems": main["n_problems"],
    }


def read_main_judge(res: Mapping[str, Any]) -> str:
    """Card reading rule; only the main judge decides."""
    main = res["delta_cross"]
    if main["mean"] is None:
        return "无法判读（没有有效题）"
    if main["ci_lo"] is not None and main["ci_lo"] > 0.0:
        return "Go"
    if main["mean"] > 0.0:
        return "有条件"
    return "No-Go"


def d1_explanation_mean_minus_pa3(
    table: ScoreTable,
    line: str,
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    vals: dict[str, float] = {}
    for sid in table.problems_with_any(line, tuple(EX_ARMS) + ("PA-3",)):
        pa3 = table.get(line, "PA-3", sid)
        ex = [table.get(line, a, sid) for a in table.arms_present(line, sid, EX_ARMS)]
        if pa3 is None or not ex:
            continue
        vals[sid] = mean([float(v) for v in ex]) - float(pa3)
    return bootstrap_mean(vals, seed=seed, draws=draws)


def _half_arms(table: ScoreTable, line: str, sid: str) -> list[str]:
    return [
        a
        for a in EX_ARMS
        if table.half(line, a, sid, 0) is not None and table.half(line, a, sid, 1) is not None
    ]


def d2_split_half(
    table: ScoreTable,
    line: str,
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Pick on the odd half, score on the even half, minus the explanation mean."""
    vals: dict[str, float] = {}
    for sid in table.problems_with_any(line, EX_ARMS):
        arms = _half_arms(table, line, sid)
        if not arms:
            continue
        o = [float(table.half(line, a, sid, 0)) for a in arms]
        e = [float(table.half(line, a, sid, 1)) for a in arms]
        j = argmax_lowest_index(o)
        vals[sid] = e[j] - mean(e)
    return bootstrap_mean(vals, seed=seed, draws=draws)


def d2prime_split_half_vs_pa3(
    table: ScoreTable,
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Same pick as D2, but the even half is compared with the same-half PA-3."""
    per_line: dict[str, dict[str, float]] = {}
    for line in LINES:
        vals: dict[str, float] = {}
        for sid in table.problems_with_any(line, tuple(EX_ARMS) + ("PA-3",)):
            pa3_even = table.half(line, "PA-3", sid, 1)
            arms = _half_arms(table, line, sid)
            if pa3_even is None or not arms:
                continue
            o = [float(table.half(line, a, sid, 0)) for a in arms]
            e = [float(table.half(line, a, sid, 1)) for a in arms]
            j = argmax_lowest_index(o)
            vals[sid] = e[j] - float(pa3_even)
        per_line[line] = vals
    shared = sorted(set(per_line[LINES[0]]) & set(per_line[LINES[1]]))
    avg = {
        sid: 0.5 * (per_line[LINES[0]][sid] + per_line[LINES[1]][sid]) for sid in shared
    }
    return {
        "two_line_mean": bootstrap_mean(avg, seed=seed, draws=draws),
        "per_line": {
            line: bootstrap_mean(per_line[line], seed=seed, draws=draws) for line in LINES
        },
    }


def d10_cross_line_spearman(
    table: ScoreTable,
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    vals: dict[str, float] = {}
    n_constant = 0
    for sid in table.both_line_problems(("PA-3",)):
        arms = [
            a
            for a in EX_ARMS
            if table.get("author", a, sid) is not None
            and table.get("self_built", a, sid) is not None
        ]
        if not arms:
            continue
        a_vals = [float(table.get("author", a, sid)) for a in arms]
        s_vals = [float(table.get("self_built", a, sid)) for a in arms]
        rho = spearman(a_vals, s_vals)
        if rho is None:
            n_constant += 1
            continue
        vals[sid] = float(rho)
    res = bootstrap_mean(vals, seed=seed, draws=draws)
    res["n_problems_constant"] = n_constant
    return res


def d3_variance_components(table: ScoreTable, line: str) -> dict[str, Any]:
    """Between-explanation variance vs answer-sampling variance."""
    between: list[float] = []
    sampling: list[float] = []
    for sid in table.problems_with_any(line, EX_ARMS):
        full = [table.get(line, a, sid) for a in table.arms_present(line, sid, EX_ARMS)]
        if any(v is None for v in full):
            continue
        between.append(sample_variance([float(v) for v in full]))
        diffs = []
        for a in _half_arms(table, line, sid):
            odd = table.half(line, a, sid, 0)
            even = table.half(line, a, sid, 1)
            if odd is None or even is None:
                continue
            diffs.append((float(odd) - float(even)) ** 2)
        if diffs:
            # half scores use 8 answers, full scores 16: Var(full) = Var(half) / 2
            # and E[(odd - even)^2] = 2 * Var(half).
            sampling.append(mean(diffs) / 4.0)
    b = mean(between) if between else None
    s = mean(sampling) if sampling else None
    return {
        "between_explanation_variance": b,
        "sampling_variance": s,
        "ratio": (b / s) if (b is not None and s not in (None, 0.0)) else None,
        "n_problems": len(between),
        "n_problems_with_halves": len(sampling),
    }


def d4_insample_best_minus_pa3(
    table: ScoreTable,
    line: str,
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Winner's-curse upper bound: best explanation in-sample minus PA-3."""
    vals: dict[str, float] = {}
    for sid in table.problems_with_any(line, tuple(EX_ARMS) + ("PA-3",)):
        pa3 = table.get(line, "PA-3", sid)
        ex = [table.get(line, a, sid) for a in table.arms_present(line, sid, EX_ARMS)]
        if pa3 is None or not ex:
            continue
        vals[sid] = max(float(v) for v in ex) - float(pa3)
    return bootstrap_mean(vals, seed=seed, draws=draws)


def d5_floor(
    table: ScoreTable,
    line: str,
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    pa3_minus_pa0: dict[str, float] = {}
    ex_minus_pa0: dict[str, float] = {}
    for sid in table.problems_with_any(line, tuple(EX_ARMS) + ("PA-3", "PA-0")):
        pa0 = table.get(line, "PA-0", sid)
        pa3 = table.get(line, "PA-3", sid)
        ex = [table.get(line, a, sid) for a in table.arms_present(line, sid, EX_ARMS)]
        if pa0 is None or pa3 is None or not ex:
            continue
        pa3_minus_pa0[sid] = float(pa3) - float(pa0)
        ex_minus_pa0[sid] = mean([float(v) for v in ex]) - float(pa0)
    return {
        "pa3_minus_pa0": bootstrap_mean(pa3_minus_pa0, seed=seed, draws=draws),
        "ex_mean_minus_pa0": bootstrap_mean(ex_minus_pa0, seed=seed, draws=draws),
    }


def d6_length_spearman(
    table: ScoreTable,
    line: str,
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    vals: dict[str, float] = {}
    n_constant = 0
    for sid in table.problems_with_any(line, EX_ARMS):
        arms = [
            a
            for a in table.arms_present(line, sid, EX_ARMS)
            if table.tokens(a, sid) is not None
        ]
        if not arms:
            continue
        lens = [float(table.tokens(a, sid)) for a in arms]
        scores = [float(table.get(line, a, sid)) for a in arms]
        rho = spearman(lens, scores)
        if rho is None:
            n_constant += 1
            continue
        vals[sid] = float(rho)
    res = bootstrap_mean(vals, seed=seed, draws=draws)
    res["n_problems_constant"] = n_constant
    return res


def d6prime_length_matched(
    table: ScoreTable,
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
    lo: float = 0.5,
    hi: float = 2.0,
) -> dict[str, Any]:
    """Recompute the main judge using only explanations whose visible length is
    within [lo, hi] of that problem's PA-3 note length."""
    ratios: list[float] = []
    keep_full: dict[tuple[str, str, str], float] = {}
    keep_halves: dict[tuple[str, str, str], tuple[Optional[float], Optional[float]]] = {}
    n_dropped = 0
    for sid in table.both_line_problems(("PA-3",)):
        pa3_len = table.tokens("PA-3", sid)
        if pa3_len is None or pa3_len <= 0:
            n_dropped += 1
            continue
        usable = []
        for a in EX_ARMS:
            ln = table.tokens(a, sid)
            if ln is None:
                continue
            ratio = float(ln) / float(pa3_len)
            ratios.append(ratio)
            if lo <= ratio <= hi:
                usable.append(a)
        if not usable:
            n_dropped += 1
            continue
        for line in LINES:
            for a in usable:
                key = (line, a, sid)
                if key in table.full:
                    keep_full[key] = table.full[key]
                if key in table.halves:
                    keep_halves[key] = table.halves[key]
            pa3_key = (line, "PA-3", sid)
            if pa3_key in table.full:
                keep_full[pa3_key] = table.full[pa3_key]
            if pa3_key in table.halves:
                keep_halves[pa3_key] = table.halves[pa3_key]
    sub = ScoreTable(full=keep_full, halves=keep_halves)
    res = delta_cross(sub, seed=seed, draws=draws)
    sorted_ratios = sorted(ratios)
    median_ratio = percentile(sorted_ratios, 0.5) if sorted_ratios else None
    return {
        "delta_cross_length_matched": res["delta_cross"],
        "n_problems": res["n_problems"],
        "n_problems_dropped": n_dropped,
        "median_length_ratio_ex_over_pa3": median_ratio,
        "length_effect_flag": bool(median_ratio is not None and median_ratio > hi),
        "ratio_window": [lo, hi],
    }


def d7_rlt_spearman(
    table: ScoreTable,
    rlt_scores: Mapping[tuple[str, str], float],
    line: str,
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """RLT-style same-problem reward vs homework score, within problem."""
    if not rlt_scores:
        return {"status": "not_computed", "reason": "no rlt scores provided"}
    vals: dict[str, float] = {}
    n_constant = 0
    for sid in table.problems_with_any(line, EX_ARMS):
        arms = [
            a
            for a in table.arms_present(line, sid, EX_ARMS)
            if rlt_scores.get((sid, a)) is not None
        ]
        if not arms:
            continue
        rewards = [float(rlt_scores[(sid, a)]) for a in arms]
        scores = [float(table.get(line, a, sid)) for a in arms]
        rho = spearman(rewards, scores)
        if rho is None:
            n_constant += 1
            continue
        vals[sid] = float(rho)
    res = bootstrap_mean(vals, seed=seed, draws=draws)
    res["n_problems_constant"] = n_constant
    return res


def d8_label_split(
    table: ScoreTable,
    problem_labels: Mapping[str, Mapping[str, str]],
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Split the main judge and D1 by the T-042 SAME / CHANGED labels.

    ``problem_labels[sid][line]`` is "SAME" (no CHANGED variant in that line),
    "CHANGED" (all variants CHANGED) or "MIXED".
    """
    pure_same: list[str] = []
    with_changed: list[str] = []
    for sid in table.both_line_problems(("PA-3",)):
        labs = problem_labels.get(sid) or {}
        vals = {labs.get(line) for line in LINES}
        if vals == {"SAME"}:
            pure_same.append(sid)
        elif vals & {"CHANGED", "MIXED"}:
            with_changed.append(sid)
    out: dict[str, Any] = {
        "n_pure_same": len(pure_same),
        "n_with_changed": len(with_changed),
    }
    for name, sids in (("pure_same", pure_same), ("with_changed", with_changed)):
        sub = table.subset(sids)
        out[f"delta_cross_{name}"] = delta_cross(sub, seed=seed, draws=draws)["delta_cross"]
        out[f"d1_{name}"] = {
            line: d1_explanation_mean_minus_pa3(sub, line, seed=seed, draws=draws)
            for line in LINES
        }
    return out


def positive_control(
    table: ScoreTable,
    *,
    threshold: float = 0.20,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """PA-3 - PA-0 on both lines; the main judge is not read unless both pass."""
    out: dict[str, Any] = {"threshold": threshold, "per_line": {}}
    ok = True
    for line in LINES:
        res = d5_floor(table, line, seed=seed, draws=draws)["pa3_minus_pa0"]
        out["per_line"][line] = res
        if res["mean"] is None or res["mean"] < threshold:
            ok = False
    out["passed"] = ok
    return out
