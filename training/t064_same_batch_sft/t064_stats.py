"""T-064 statistics: the pre-registered two-line main judge and descriptives.

Pure stdlib.  Per-context scores come from T-063's ``score_rows_from_record``
(W-normalised G/W on the self-built line, ``p_post - p_pre`` on the author
line), averaged over the four dialogues for the dialogue arms.  The bootstrap
mirrors kit-v19: ``random.Random(seed)`` over problem ids with replacement.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from training.t064_same_batch_sft.t064_core import (
    ARMS,
    C3_ARM,
    DIALOGUE_ARMS,
    EX_1_ARM,
    LINES,
    PA0_ARM,
    PA3_ARM,
    PICK_A_ARM,
    PICK_S_ARM,
    SFT_ARM,
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    POSITIVE_CONTROL_THRESHOLD,
)

# Cross-batch reference levels from T-063's SFT-contrast receipt (94-problem
# intersection): self-built / author-line values for SFT and C3, and T-063's
# own PA-3.  Used only to report drift; they never enter the main judge.
T063_COMPARE_REFERENCE = {
    SFT_ARM: {"self_built": 0.2794, "author": 0.2849},
    C3_ARM: {"self_built": 0.2024, "author": 0.1878},
    PA3_ARM: {"self_built": 0.491, "author": 0.467},
}


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    return (sum(vals) / len(vals)) if vals else None


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("empty sample")
    idx = min(n - 1, max(0, int(round(q * (n - 1)))))
    return float(sorted_vals[idx])


def context_scores(
    records: Sequence[Mapping[str, Any]],
    *,
    score_fn: Any = None,
    wnorm_fn: Any = None,
) -> list:
    """One score row per (record, line) from T-063's scorer."""
    if score_fn is None:
        from training.t063_example_homework.t063_posttest import score_rows_from_record

        score_fn = score_rows_from_record
    rows: list = []
    for rec in records:
        for row in score_fn(rec, wnorm_fn=wnorm_fn):
            row = dict(row)
            row["dialogue_idx"] = int(rec.get("dialogue_idx") or 0)
            row["visible_tokens"] = rec.get("visible_tokens")
            rows.append(row)
    return rows


def aggregate_arm_scores(rows: Sequence[Mapping[str, Any]]) -> dict:
    """Per problem -> arm -> mean full score over contexts (1 or 4)."""
    acc: dict = {}
    for row in rows:
        sid = str(row["sid"])
        arm = str(row["arm"])
        line = str(row["line"])
        val = row.get("full")
        slot = acc.setdefault(sid, {}).setdefault(
            arm, {"self_built": [], "author": []}
        )
        if line in slot and val is not None:
            slot[line].append(float(val))
    out: dict = {}
    for sid, per_arm in acc.items():
        out[sid] = {}
        for arm, per_line in per_arm.items():
            out[sid][arm] = {
                "self_built": _mean(per_line["self_built"]),
                "author": _mean(per_line["author"]),
                "contexts": max(len(per_line["self_built"]), len(per_line["author"])),
            }
    return out


def _bootstrap(
    values: Mapping[str, float], *, seed: int, draws: int
) -> dict:
    from training.t063_example_homework.t063_stats import bootstrap_mean

    return bootstrap_mean(values, seed=seed, draws=draws)


def _line_diff(
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    line: str,
    left: str,
    right: str,
    seed: int,
    draws: int,
) -> dict:
    vals: dict = {}
    for sid, per_arm in scores.items():
        a = (per_arm.get(left) or {}).get(line)
        b = (per_arm.get(right) or {}).get(line)
        if a is not None and b is not None:
            vals[str(sid)] = float(a) - float(b)
    return _bootstrap(vals, seed=seed, draws=draws)


def delta_sft(
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict:
    """Main judge: mean over the two lines of (cross-line pick - SFT), per problem."""
    vals: dict = {}
    for sid, per_arm in scores.items():
        pick_a = (per_arm.get(PICK_A_ARM) or {}).get("self_built")
        pick_s = (per_arm.get(PICK_S_ARM) or {}).get("author")
        sft_self = (per_arm.get(SFT_ARM) or {}).get("self_built")
        sft_author = (per_arm.get(SFT_ARM) or {}).get("author")
        if None in (pick_a, pick_s, sft_self, sft_author):
            continue
        vals[str(sid)] = 0.5 * (
            (float(pick_a) - float(sft_self)) + (float(pick_s) - float(sft_author))
        )
    return _bootstrap(vals, seed=seed, draws=draws)


def positive_control(
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    threshold: float = POSITIVE_CONTROL_THRESHOLD,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict:
    """PA-3 - PA-0 on both lines; the main judge is not read unless both pass."""
    out: dict = {"threshold": threshold, "per_line": {}}
    ok = True
    for line in LINES:
        vals: dict = {}
        for sid, per_arm in scores.items():
            pa3 = (per_arm.get(PA3_ARM) or {}).get(line)
            pa0 = (per_arm.get(PA0_ARM) or {}).get(line)
            if pa3 is not None and pa0 is not None:
                vals[str(sid)] = float(pa3) - float(pa0)
        res = _bootstrap(vals, seed=seed, draws=draws)
        out["per_line"][line] = res
        if res["mean"] is None or float(res["mean"]) < float(threshold):
            ok = False
    out["passed"] = ok
    return out


def descriptives(
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict:
    """Everything the card lists as must-report; never changes the verdict."""
    out: dict = {"per_line": {}, "levels": {}}
    for line in LINES:
        pick = PICK_A_ARM if line == "self_built" else PICK_S_ARM
        out["per_line"][line] = {
            "pick_minus_sft": _line_diff(
                scores, line=line, left=pick, right=SFT_ARM, seed=seed, draws=draws
            ),
            "ex1_minus_sft": _line_diff(
                scores, line=line, left=EX_1_ARM, right=SFT_ARM, seed=seed, draws=draws
            ),
            "pick_minus_c3": _line_diff(
                scores, line=line, left=pick, right=C3_ARM, seed=seed, draws=draws
            ),
            "sft_minus_c3": _line_diff(
                scores, line=line, left=SFT_ARM, right=C3_ARM, seed=seed, draws=draws
            ),
        }
        out["levels"][line] = {
            arm: _mean([(per_arm.get(arm) or {}).get(line) for per_arm in scores.values()])
            for arm in ARMS
        }
    drift: dict = {}
    for arm, ref in T063_COMPARE_REFERENCE.items():
        drift[arm] = {}
        for line in LINES:
            ours = out["levels"][line].get(arm)
            base = ref[line]
            drift[arm][line] = (float(ours) - float(base)) if ours is not None else None
    out["cross_batch_drift_vs_t063"] = drift
    return out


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


def context_length_report(rows: Sequence[Mapping[str, Any]]) -> dict:
    """Student-context token lengths: picked explanations vs SFT dialogues."""
    seen: dict = {}
    for r in rows:
        key = (str(r.get("sid")), str(r.get("arm")), int(r.get("dialogue_idx") or 0))
        seen.setdefault(key, r.get("visible_tokens"))
    picked = [
        tok for (sid, arm, _), tok in seen.items() if arm in (PICK_A_ARM, PICK_S_ARM)
    ]
    sft = [tok for (sid, arm, _), tok in seen.items() if arm == SFT_ARM]
    return {
        "picked_explanations": token_length_distribution(picked),
        "sft_dialogues": token_length_distribution(sft),
    }


def record_counts_by_arm(
    records: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = ARMS,
    dialogues_per_problem: int = 4,
) -> dict:
    """Per arm: problems, context rows and the per-problem row-count spread."""
    out: dict = {}
    for arm in arms:
        per_sid: dict = {}
        for rec in records:
            if str(rec.get("arm")) != arm:
                continue
            per_sid.setdefault(str(rec.get("sid")), 0)
            per_sid[str(rec.get("sid"))] += 1
        sizes = list(per_sid.values())
        want = dialogues_per_problem if arm in DIALOGUE_ARMS else 1
        out[arm] = {
            "problems": len(per_sid),
            "rows": int(sum(sizes)),
            "rows_expected_per_problem": want,
            "problems_with_other_row_count": sum(1 for s in sizes if s != want),
        }
    return out


def build_summary(
    *,
    records: Sequence[Mapping[str, Any]],
    n_problems_expected: int,
    input_sha256: Mapping[str, str],
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
    score_fn: Any = None,
    wnorm_fn: Any = None,
) -> dict:
    """Statistics phase payload; ids, labels, counts and floats only."""
    rows = context_scores(records, score_fn=score_fn, wnorm_fn=wnorm_fn)
    scores = aggregate_arm_scores(rows)
    control = positive_control(scores, seed=seed, draws=draws)
    main = delta_sft(scores, seed=seed, draws=draws)
    desc = descriptives(scores, seed=seed, draws=draws)
    tech = {
        "student_calls": sum(int((r.get("tech") or {}).get("student_calls") or 0) for r in records),
        "failures": sum(
            int((r.get("tech") or {}).get("student_failed") or 0)
            + int((r.get("tech") or {}).get("grader_tech_failed") or 0)
            for r in records
        ),
    }
    rate = (tech["failures"] / tech["student_calls"]) if tech["student_calls"] else None
    same_pick = 0
    picks_seen = {}
    for rec in records:
        if str(rec.get("arm")) in (PICK_A_ARM, PICK_S_ARM):
            picks_seen.setdefault(str(rec.get("sid")), {})[str(rec.get("arm"))] = rec.get(
                "picked_arm"
            )
    for per in picks_seen.values():
        if per.get(PICK_A_ARM) is not None and per.get(PICK_A_ARM) == per.get(PICK_S_ARM):
            same_pick += 1
    return {
        "n_problems_expected": int(n_problems_expected),
        "n_problems_scored": len(scores),
        "delta_sft": main,
        "positive_control": control,
        "descriptives": desc,
        "context_lengths": context_length_report(rows),
        "record_counts": record_counts_by_arm(records),
        "same_pick_problems": same_pick,
        "posttest_tech": {
            "student_calls": tech["student_calls"],
            "failures": tech["failures"],
            "tech_fail_rate": rate,
        },
        "input_sha256": dict(input_sha256),
    }
