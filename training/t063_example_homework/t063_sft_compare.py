"""T-063 explanations vs the T-053 SFT dialogue teacher (CPU only).

Both sides share the same author final-attempt renderer, the same Llama-3.1-8B
student (16 attempts, temperature 0.6, max 800 tokens), the same local Qwen4
hybrid grader, the same W-normalised G/W and the same author line
(``p_post - p_pre``).  Only the student context differs: one explanation turn
here versus a dialogue with the teacher turns removed there.

Everything printed or written is a count, a number or an id-like token.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

SFT_ARM = "CS-BSP-27B-SFT"
C3_ARM = "C3_think"
LINES = ("self_built", "author")


def _mean(values: Sequence[float]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    return (sum(vals) / len(vals)) if vals else None


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    n = len(sorted_values)
    if n == 0:
        raise ValueError("empty sample")
    idx = min(n - 1, max(0, int(round(q * (n - 1)))))
    return float(sorted_values[idx])


def paired_bootstrap(
    diffs: Sequence[float], *, draws: int = 10000, seed: int = 42
) -> dict[str, Any]:
    """Problem-level paired bootstrap; 2.5 / 97.5 percentiles."""
    vals = [float(d) for d in diffs]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None}
    rng = random.Random(int(seed))
    obs = sum(vals) / n
    samples = []
    for _ in range(int(draws)):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        samples.append(s / n)
    samples.sort()
    return {
        "n": n,
        "mean": obs,
        "ci_lo": _percentile(samples, 0.025),
        "ci_hi": _percentile(samples, 0.975),
    }


def pick_arm(scores: Mapping[str, Optional[float]], arms: Sequence[str]) -> Optional[str]:
    """Highest score on the pick line; ties go to the lowest arm index."""
    best_arm, best_val = None, None
    for arm in arms:
        val = scores.get(arm)
        if val is None:
            continue
        if best_val is None or float(val) > float(best_val):
            best_arm, best_val = arm, float(val)
    return best_arm


def cross_pick(
    pick_scores: Mapping[str, Mapping[str, Optional[float]]],
    eval_scores: Mapping[str, Mapping[str, Optional[float]]],
    arms: Sequence[str],
) -> dict[str, Optional[float]]:
    """Per problem: the arg-max arm on one line, scored on the other line."""
    out: dict[str, Optional[float]] = {}
    for sid, per_arm in pick_scores.items():
        arm = pick_arm(per_arm, arms)
        out[sid] = (eval_scores.get(sid) or {}).get(arm) if arm is not None else None
    return out


def load_t063_scores(
    records: Sequence[Mapping[str, Any]],
    *,
    score_fn: Optional[Callable[..., list]] = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per problem -> arm -> {self, author, p_pre, n_variants}."""
    if score_fn is None:
        from training.t063_example_homework.t063_posttest import score_rows_from_record

        score_fn = score_rows_from_record
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in records:
        sid = str(rec.get("sid"))
        arm = str(rec.get("arm"))
        rows = score_fn(rec)
        per = {str(r["line"]): r.get("full") for r in rows}
        author = rec.get("author") or {}
        entry = out.setdefault(sid, {})
        entry[arm] = {
            "self": per.get("self_built"),
            "author": per.get("author"),
            "p_pre": author.get("p_pre"),
            "n_variants": len(rec.get("self_variants") or []),
        }
    return out


def load_t053_scores(
    rows: Sequence[Mapping[str, Any]], *, arms: Sequence[str]
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per arm -> problem -> averaged scores over the 4 dialogues + first p_pre."""
    acc: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in arms}
    for rec in rows:
        arm = str(rec.get("arm_id"))
        if arm not in acc:
            continue
        sid = str(rec.get("source_id"))
        slot = acc[arm].setdefault(sid, {"self": [], "author": [], "p_pre": None, "n": 0})
        slot["n"] += 1
        if bool(rec.get("wnorm_valid")) and rec.get("wnorm_g_over_w") is not None:
            slot["self"].append(float(rec["wnorm_g_over_w"]))
        if bool(rec.get("author_transfer_valid")) and rec.get("author_transfer_g") is not None:
            slot["author"].append(float(rec["author_transfer_g"]))
        if slot["p_pre"] is None and rec.get("author_transfer_p_pre") is not None:
            slot["p_pre"] = float(rec["author_transfer_p_pre"])
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for arm, per_sid in acc.items():
        out[arm] = {
            sid: {
                "self": _mean(slot["self"]),
                "author": _mean(slot["author"]),
                "p_pre": slot["p_pre"],
                "n": int(slot["n"]),
            }
            for sid, slot in per_sid.items()
        }
    return out


def _line_values(
    t063: Mapping[str, Mapping[str, Mapping[str, Any]]],
    sids: Sequence[str],
    line: str,
    arms: Sequence[str],
) -> dict[str, dict[str, Optional[float]]]:
    key = "self" if line == "self_built" else "author"
    out: dict[str, dict[str, Optional[float]]] = {}
    for sid in sids:
        per = t063.get(sid) or {}
        out[sid] = {arm: (per.get(arm) or {}).get(key) for arm in arms}
    return out


def compare(
    t063: Mapping[str, Mapping[str, Mapping[str, Any]]],
    t053: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    ex_arms: Sequence[str],
    sft_arm: str = SFT_ARM,
    c3_arm: str = C3_ARM,
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """All paired comparisons on the intersection of problems."""
    sids = sorted(
        sid
        for sid in t063
        if sid in t053.get(sft_arm, {}) and sid in t053.get(c3_arm, {})
    )
    sft = t053.get(sft_arm) or {}
    c3 = t053.get(c3_arm) or {}
    p_pre_mismatch = 0
    for sid in sids:
        t063_pp = None
        for arm in ex_arms:
            cand = (t063.get(sid) or {}).get(arm) or {}
            if cand.get("p_pre") is not None:
                t063_pp = float(cand["p_pre"])
                break
        t053_pp = (sft.get(sid) or {}).get("p_pre")
        if t063_pp is not None and t053_pp is not None and abs(t063_pp - float(t053_pp)) > 1e-9:
            p_pre_mismatch += 1

    out: dict[str, Any] = {
        "n_intersection": len(sids),
        "p_pre_mismatch": p_pre_mismatch,
        "sft_n_problems": len(sft),
        "c3_n_problems": len(c3),
        "sft_self_valid": sum(1 for v in sft.values() if v.get("self") is not None),
        "sft_author_valid": sum(1 for v in sft.values() if v.get("author") is not None),
        "c3_self_valid": sum(1 for v in c3.values() if v.get("self") is not None),
        "c3_author_valid": sum(1 for v in c3.values() if v.get("author") is not None),
        "sft_self_mean": _mean([(sft.get(s) or {}).get("self") for s in sids]),
        "sft_author_mean": _mean([(sft.get(s) or {}).get("author") for s in sids]),
        "c3_self_mean": _mean([(c3.get(s) or {}).get("self") for s in sids]),
        "c3_author_mean": _mean([(c3.get(s) or {}).get("author") for s in sids]),
        "lines": {},
    }
    self_scores = _line_values(t063, sids, "self_built", ex_arms)
    author_scores = _line_values(t063, sids, "author", ex_arms)
    if not sids:
        return out
    out["ex_mean_self"] = _mean(
        [v for sid in sids for v in self_scores[sid].values() if v is not None]
    )
    out["ex_mean_author"] = _mean(
        [v for sid in sids for v in author_scores[sid].values() if v is not None]
    )
    for line in LINES:
        own = self_scores if line == "self_built" else author_scores
        other = author_scores if line == "self_built" else self_scores
        key = "self" if line == "self_built" else "author"
        picked = cross_pick(other, own, ex_arms)
        own_mean_by_sid = {
            sid: _mean([v for v in own[sid].values() if v is not None]) for sid in sids
        }
        ref_sft = {sid: (sft.get(sid) or {}).get(key) for sid in sids}
        ref_c3 = {sid: (c3.get(sid) or {}).get(key) for sid in sids}
        line_out: dict[str, Any] = {}
        for label, series, ref in (
            ("cross_minus_sft", picked, ref_sft),
            ("mean_minus_sft", own_mean_by_sid, ref_sft),
            ("cross_minus_c3", picked, ref_c3),
            ("mean_minus_c3", own_mean_by_sid, ref_c3),
        ):
            diffs = [
                float(series[s]) - float(ref[s])
                for s in sids
                if series.get(s) is not None and ref.get(s) is not None
            ]
            line_out[label] = paired_bootstrap(diffs, draws=draws, seed=seed)
        line_out["cross_mean"] = _mean([picked.get(s) for s in sids])
        line_out["mean_own_mean"] = _mean([own_mean_by_sid.get(s) for s in sids])
        out["lines"][line] = line_out
    return out


def _print_receipt(result: Mapping[str, Any]) -> None:
    print("status: T063_SFT_COMPARE_OK", flush=True)
    for key in (
        "n_intersection",
        "p_pre_mismatch",
        "sft_n_problems",
        "c3_n_problems",
        "sft_self_valid",
        "sft_author_valid",
        "c3_self_valid",
        "c3_author_valid",
        "sft_self_mean",
        "sft_author_mean",
        "c3_self_mean",
        "c3_author_mean",
        "ex_mean_self",
        "ex_mean_author",
    ):
        print(f"{key}: {result.get(key)}", flush=True)
    for line in LINES:
        block = (result.get("lines") or {}).get(line) or {}
        for name in (
            "cross_minus_sft",
            "mean_minus_sft",
            "cross_minus_c3",
            "mean_minus_c3",
        ):
            stat = block.get(name) or {}
            print(f"{line}_{name}_n: {stat.get('n')}", flush=True)
            print(f"{line}_{name}_mean: {stat.get('mean')}", flush=True)
            print(f"{line}_{name}_ci_lo: {stat.get('ci_lo')}", flush=True)
            print(f"{line}_{name}_ci_hi: {stat.get('ci_hi')}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--t063-run-dir", type=Path, required=True)
    ap.add_argument(
        "--t053-transcripts",
        type=Path,
        nargs="+",
        required=True,
        help="stage-3 transcripts (SFT / C7) and stage-1 transcripts (C3) are merged",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    from training.t063_example_homework.t063_core import assert_no_text_leak

    seed = int(args.seed)
    draws = int(args.draws)

    run_dir = Path(args.t063_run_dir)
    post_path = run_dir / "posttest" / "records.jsonl"
    expl_path = run_dir / "explanations" / "rejudge.jsonl"
    if not expl_path.is_file():
        expl_path = run_dir / "explanations" / "explanations.jsonl"

    def _read(path: Path) -> list:
        rows = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if raw:
                    rows.append(json.loads(raw))
        return rows

    t063_records = _read(post_path)
    ex_records = {str(r.get("source_id")): r for r in _read(expl_path)}
    ex_arms = sorted(
        {
            str(arm)
            for rec in ex_records.values()
            for arm in (rec.get("explanations") or {})
            if str(arm).startswith("EX-")
        },
        key=lambda a: int(a.split("-")[1]),
    )
    t063 = load_t063_scores(t063_records)
    t053_rows = [row for path in args.t053_transcripts for row in _read(Path(path))]
    t053 = load_t053_scores(t053_rows, arms=(SFT_ARM, C3_ARM))

    result = compare(t063, t053, ex_arms=ex_arms, draws=draws, seed=seed)
    result["ex_arms"] = ex_arms
    result["explanation_source"] = expl_path.name
    assert_no_text_leak(result)
    _print_receipt(result)
    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        os.chmod(out_path, 0o600)
        print(f"summary_written: {out_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
