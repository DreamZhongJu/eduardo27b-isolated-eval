"""T-074 offline diagnostics on already graded lessons. No model, file or network I/O."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import isclose, isfinite
from random import Random
from statistics import fmean, mean, stdev


# (total per variant, first-half count per variant), in allocation order
SPLITS = {1: ((16,), (8,)), 2: ((8, 8), (4, 4)), 3: ((6, 5, 5), (3, 3, 2))}
FAILURES = ("student_failed", "grader_failed")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _read_lesson(row):
    ids = tuple(row["variant_ids"])
    trials = row["posttest_trials"]
    _require(len(ids) in SPLITS and len(ids) == len(trials), "invalid variant count")
    _require(all(isinstance(v, str) and v.strip() for v in ids)
             and len(set(ids)) == len(ids), "missing or duplicate variant ID")
    totals, cuts = SPLITS[len(ids)]
    _require(tuple(map(len, trials)) == totals, "unexpected attempt allocation")
    _require(all((type(x) is int and x in (0, 1)) or x in FAILURES
                 for vs in trials for x in vs), "invalid verdict")
    teaching, no_leak = row["teaching_ok"], row["no_leak_ok"]
    if row.get("reject_category") == "student_unclosed_tag":
        _require(teaching is None and no_leak is None,
                 "student_unclosed_tag must not record judge verdicts")
        gate_passed = False
    else:
        _require(type(teaching) is bool and type(no_leak) is bool, "missing gate verdict")
        gate_passed = bool(teaching and no_leak)
    failed = Counter(x for vs in trials for x in vs if x in FAILURES)
    if failed:
        return ids, failed, None

    def score(parts):
        return mean(Fraction(sum(vs), len(vs)) for vs in parts)

    # Use all 16 original attempts for the actual reward. Do not average the halves.
    raw = score(trials)
    train = raw if gate_passed else Fraction(0)
    for field, target in (("raw_score", raw), ("train_score", train)):
        value = row[field]
        _require(type(value) in (int, float) and isfinite(value)
                 and isclose(value, float(target), rel_tol=0, abs_tol=1e-6),
                 "logged " + field + " disagrees with attempts or gates")
    a = score(vs[:cut] for vs, cut in zip(trials, cuts))
    b = score(vs[cut:] for vs, cut in zip(trials, cuts))
    return ids, failed, (raw, train, a, b)


def _lift(select, evaluate):
    top = max(select)
    return mean(y for x, y in zip(select, evaluate) if x == top) - mean(evaluate)


def _advantages(values):
    center = mean(values)
    denom = stdev(values) + 1e-6
    return [float(v - center) / denom for v in values]


def _ranks(values):
    return [1 + sum(y > x for y in values) for x in values]


def audit_group(rows):
    """One complete question, four slots. Return no identifying fields or text."""
    _require(len(rows) == 4 and len({(r["step"], r["source_id"]) for r in rows}) == 1,
             "incomplete or mixed group")
    _require(all(type(r["lesson_slot"]) is int for r in rows)
             and {r["lesson_slot"] for r in rows} == set(range(4)), "invalid slots")
    parsed = [_read_lesson(r) for r in sorted(rows, key=lambda r: r["lesson_slot"])]
    _require(len({item[0] for item in parsed}) == 1, "inconsistent variant IDs or order")
    failures = sum((item[1] for item in parsed), Counter())
    if failures:
        return {"available": False, "failures": dict(failures)}
    raw, train, a, b = zip(*(item[2] for item in parsed))
    ab, ba = _lift(a, b), _lift(b, a)
    before, after = _advantages(raw), _advantages(train)
    change = [y - x for x, y in zip(before, after)]
    raw_gap, train_gap = len(set(raw)) > 1, len(set(train)) > 1
    if not raw_gap:
        kind = "gate_only" if train_gap else "both_flat"
    elif not train_gap:
        kind = "flattened"
    else:
        kind = "raw_unchanged" if raw == train else "both_changed"
    return {
        "available": True, "lift_ab": float(ab), "lift_ba": float(ba),
        "lift": float((ab + ba) / 2), "kind": kind,
        "rank_changed": _ranks(raw) != _ranks(train),
        "raw_adv": before, "train_adv": after, "gate_delta": change,
        "positive": sum(y > 0 for y in after),
        "new_positive": sum(x <= 0 < y for x, y in zip(before, after)),
        "lost_positive": sum(x > 0 >= y for x, y in zip(before, after)),
    }


def _interval(values):
    if len(values) < 2:
        return None
    rng = Random(42)
    draws = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(10_000))
    return [draws[249], draws[9749]]


def summarize(rows, *, steps):
    """One run and one stage at a time. Only return aggregate diagnostic statistics."""
    _require(steps in (3, 16), "expected 3 or 16 steps")
    groups = defaultdict(list)
    for row in rows:
        step, q = row["step"], row["source_id"]
        _require(type(step) is int and 1 <= step <= steps
                 and isinstance(q, str) and q.strip(), "invalid step or source ID")
        groups[step, q].append(row)
    _require(Counter(step for step, _ in groups) == {i: 8 for i in range(1, steps + 1)}
             and len({q for _, q in groups}) == steps * 8, "unexpected roster")
    results = [audit_group(groups[k]) for k in sorted(groups)]
    valid = [d for d in results if d["available"]]
    lifts = [d["lift"] for d in valid]
    failures = sum((Counter(d["failures"]) for d in results if not d["available"]), Counter())
    return {
        "groups": len(groups), "usable_groups": len(valid),
        "unusable_groups": len(groups) - len(valid),
        "trials": 64 * len(groups), "failures": {key: failures[key] for key in FAILURES},
        "lift_ab": fmean(d["lift_ab"] for d in valid) if valid else None,
        "lift_ba": fmean(d["lift_ba"] for d in valid) if valid else None,
        "lift": fmean(lifts) if valid else None, "lift_ci95": _interval(lifts),
        "lift_signs": [sum(x > 0 for x in lifts), sum(x == 0 for x in lifts),
                       sum(x < 0 for x in lifts)],
        "kinds": dict(Counter(d["kind"] for d in valid)),
        "rank_changed_groups": sum(d["rank_changed"] for d in valid),
        "positive": sum(d["positive"] for d in valid),
        "new_positive": sum(d["new_positive"] for d in valid),
        "lost_positive": sum(d["lost_positive"] for d in valid),
        "mean_abs_gate_delta": (fmean(abs(x) for d in valid for x in d["gate_delta"])
                                if valid else None),
    }
