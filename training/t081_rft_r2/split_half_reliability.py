"""T-081 Stage 0 Criterion 1: Split-half reliability test for within-problem Delta_transfer differences.

Strictly read-only CPU script. NEVER prints problem text, answers, or dialogue content.

Criterion 1 (T-081 task card):
  1. Split each dialogue's posttest attempts into two non-overlapping halves
     (preferring the two independent n=8 requests).
  2. For each problem with 2 dialogues (seg_0, seg_1), compute:
       d_A = Delta_transfer_halfA(seg_0) - Delta_transfer_halfA(seg_1)
       d_B = Delta_transfer_halfB(seg_0) - Delta_transfer_halfB(seg_1)
  3. Compute Pearson correlation corr(d_A, d_B) across valid problems.
  4. Problem-level bootstrap (10,000 resamples, seed=42) for 95% CI.
  5. If landed data lack per-attempt posttest records, report ``CANNOT_COMPUTE``
     with schema diagnostics and minimal re-scoring plan (never auto-run GPU).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

# Candidate field names that could hold per-attempt binary posttest outcomes
PER_ATTEMPT_KEYS: tuple[str, ...] = (
    "per_variant_outcomes",
    "posttest_outcomes",
    "variant_outcomes",
    "posttest_chunks",
    "posttest_variants",
    "variants",
    "post_attempts",
)


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    dx2 = 0.0
    dy2 = 0.0
    for x, y in zip(xs, ys):
        a = x - mx
        b = y - my
        num += a * b
        dx2 += a * a
        dy2 += b * b
    if dx2 <= 0.0 or dy2 <= 0.0:
        return None
    return num / math.sqrt(dx2 * dy2)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _coerce_binary_list(raw: Any) -> Optional[list[int]]:
    if not isinstance(raw, list) or len(raw) < 2:
        return None
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            out.append(1 if item else 0)
        elif isinstance(item, int) and item in (0, 1):
            out.append(item)
        elif isinstance(item, float) and item in (0.0, 1.0):
            out.append(int(item))
        else:
            return None
    return out


def extract_variant_halves(rec: Mapping[str, Any]) -> tuple[Optional[dict[str, tuple[float, float, Optional[float]]]], str]:
    """Extract per-variant (half_A_post_rate, half_B_post_rate, p_pre) from a transcript record.

    Prefers explicit chunk_a / chunk_b (two independent n=8 requests) if present;
    otherwise splits per-variant outcome lists of even length (e.g. 16 -> first 8 vs last 8).
    Returns (mapping_or_None, mode_or_reason).
    """
    # Mode 1: explicit posttest_chunks: {vid: {"chunk_a": [...], "chunk_b": [...], "p_pre": ...}}
    chunks = rec.get("posttest_chunks")
    if isinstance(chunks, Mapping) and chunks:
        out: dict[str, tuple[float, float, Optional[float]]] = {}
        for vid, obj in chunks.items():
            if not isinstance(obj, Mapping):
                return None, "malformed_posttest_chunks"
            ca = _coerce_binary_list(obj.get("chunk_a"))
            cb = _coerce_binary_list(obj.get("chunk_b"))
            if ca is None or cb is None:
                return None, "missing_chunk_a_or_b"
            p_pre = obj.get("p_pre")
            out[str(vid)] = (
                sum(ca) / len(ca),
                sum(cb) / len(cb),
                float(p_pre) if p_pre is not None else None,
            )
        return out, "explicit_n8_chunks"

    # Mode 2: per_variant_outcomes: {vid: [0,1,...]} (length 16 = chunk0[0:8] + chunk1[8:16])
    pvo = rec.get("per_variant_outcomes")
    if isinstance(pvo, Mapping) and pvo:
        pre_map = rec.get("per_variant_pre") if isinstance(rec.get("per_variant_pre"), Mapping) else {}
        out = {}
        for vid, arr in pvo.items():
            bits = _coerce_binary_list(arr)
            if bits is None or len(bits) < 2:
                return None, "invalid_per_variant_outcomes"
            mid = len(bits) // 2
            a_bits = bits[:mid]
            b_bits = bits[mid : 2 * mid]
            if not a_bits or not b_bits:
                return None, "insufficient_attempts_per_half"
            p_pre = pre_map.get(vid)
            out[str(vid)] = (
                sum(a_bits) / len(a_bits),
                sum(b_bits) / len(b_bits),
                float(p_pre) if p_pre is not None else None,
            )
        return out, "split_per_variant_outcomes_first_vs_second_half"

    # Mode 3: variants list of dicts with outcomes or chunk_a/chunk_b
    vlist = rec.get("variants")
    if isinstance(vlist, list) and vlist:
        out = {}
        for i, v in enumerate(vlist):
            if not isinstance(v, Mapping):
                return None, "malformed_variants_list"
            vid = str(v.get("variant_id", f"v{i}"))
            p_pre = v.get("p_pre")
            ca = _coerce_binary_list(v.get("chunk_a"))
            cb = _coerce_binary_list(v.get("chunk_b"))
            if ca is not None and cb is not None:
                out[vid] = (
                    sum(ca) / len(ca),
                    sum(cb) / len(cb),
                    float(p_pre) if p_pre is not None else None,
                )
                continue
            bits = _coerce_binary_list(v.get("outcomes"))
            if bits is not None and len(bits) >= 2:
                mid = len(bits) // 2
                out[vid] = (
                    sum(bits[:mid]) / mid,
                    sum(bits[mid : 2 * mid]) / mid,
                    float(p_pre) if p_pre is not None else None,
                )
                continue
            return None, "variants_lack_per_attempt_outcomes"
        return out, "variants_list_outcomes"

    return None, "no_per_attempt_posttest_records"


def compute_split_half_reliability(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Criterion 1 split-half reliability across problems from transcript rows."""
    key_counts: Counter[str] = Counter()
    for r in rows:
        for k in r.keys():
            key_counts[str(k)] += 1

    by_problem: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        sid = str(r.get("source_id", "")).strip()
        if sid:
            by_problem[sid].append(r)

    n_total_rows = len(rows)
    n_total_problems = len(by_problem)
    n_problems_with_2_segs = sum(1 for segs in by_problem.values() if len(segs) == 2)

    exclusions: Counter[str] = Counter()
    split_modes: Counter[str] = Counter()
    d_a_list: list[float] = []
    d_b_list: list[float] = []
    valid_problem_count = 0

    for sid in sorted(by_problem.keys()):
        segs = sorted(
            by_problem[sid],
            key=lambda x: int(x.get("dialogue_idx", 0)),
        )
        if len(segs) < 2:
            exclusions["fewer_than_2_dialogues"] += 1
            continue
        if len(segs) > 2:
            exclusions["more_than_2_dialogues"] += 1
            continue

        h0, m0 = extract_variant_halves(segs[0])
        h1, m1 = extract_variant_halves(segs[1])
        if h0 is None or h1 is None:
            reason = m0 if h0 is None else m1
            exclusions[reason] += 1
            continue

        common_vids = sorted(set(h0.keys()) & set(h1.keys()))
        if not common_vids:
            exclusions["no_common_variants_between_pair"] += 1
            continue

        # Delta_transfer(seg, half) = mean_v (post_half(seg, v) - p_pre(v))
        # Note: for same problem & same common variants, p_pre(v) cancels in
        # d = Delta(seg0) - Delta(seg1) = mean_v (post_half(seg0, v) - post_half(seg1, v)).
        # We still compute Delta_0 - Delta_1 explicitly when p_pre is present.
        diffs_a: list[float] = []
        diffs_b: list[float] = []
        for vid in common_vids:
            a0, b0, pre0 = h0[vid]
            a1, b1, pre1 = h1[vid]
            if pre0 is not None and pre1 is not None:
                diffs_a.append((a0 - pre0) - (a1 - pre1))
                diffs_b.append((b0 - pre0) - (b1 - pre1))
            else:
                diffs_a.append(a0 - a1)
                diffs_b.append(b0 - b1)

        d_a = sum(diffs_a) / len(diffs_a)
        d_b = sum(diffs_b) / len(diffs_b)
        d_a_list.append(d_a)
        d_b_list.append(d_b)
        split_modes[m0 if m0 == m1 else f"{m0}+{m1}"] += 1
        valid_problem_count += 1

    present_per_attempt_keys = [k for k in PER_ATTEMPT_KEYS if key_counts.get(k, 0) > 0]

    if valid_problem_count < 2:
        return {
            "computable": False,
            "status": "CANNOT_COMPUTE",
            "verdict": "cannot_compute_no_per_attempt_posttest",
            "n_total_rows": n_total_rows,
            "n_total_problems": n_total_problems,
            "n_problems_with_2_dialogues": n_problems_with_2_segs,
            "n_valid_problems": valid_problem_count,
            "exclusions": dict(exclusions),
            "present_keys": sorted(key_counts.keys()),
            "key_counts": dict(sorted(key_counts.items())),
            "present_per_attempt_keys": present_per_attempt_keys,
            "split_half_r": None,
            "ci_low": None,
            "ci_high": None,
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
            "minimal_rescore_plan": {
                "description": (
                    "Re-run student posttest ONLY (0 tutor calls, 0 gate calls) on landed "
                    "train_synth_b1.jsonl dialogues using Llama-3.1-8B-Instruct (bf16, k=16 as "
                    "two independent n=8 requests) + Qwen4 hybrid grader, saving chunk_a (8) "
                    "and chunk_b (8) per-attempt outcomes."
                ),
                "pilot_subset_problems": 300,
                "pilot_subset_dialogues": 600,
                "full_problems": n_problems_with_2_segs,
                "full_dialogues": n_problems_with_2_segs * 2,
                "posttest_k_per_variant": 16,
                "chunk_n": 8,
            },
        }

    r_point = _pearson_r(d_a_list, d_b_list)
    rng = random.Random(int(seed))
    boot_rs: list[float] = []
    n_degenerate = 0
    for _ in range(int(n_bootstrap)):
        idxs = [rng.randrange(valid_problem_count) for _ in range(valid_problem_count)]
        bx = [d_a_list[i] for i in idxs]
        by = [d_b_list[i] for i in idxs]
        rb = _pearson_r(bx, by)
        if rb is None:
            n_degenerate += 1
        else:
            boot_rs.append(rb)
    boot_rs.sort()
    ci_low = _percentile(boot_rs, 2.5) if boot_rs else None
    ci_high = _percentile(boot_rs, 97.5) if boot_rs else None

    if r_point is None or ci_low is None or ci_high is None:
        status = "CANNOT_COMPUTE"
        verdict = "degenerate_zero_variance"
    elif ci_low > 0.0:
        status = "SPLIT_HALF_PASS"
        verdict = "ci_low_gt_0_signal_repeatable"
    else:
        status = "SPLIT_HALF_FAIL"
        verdict = "ci_contains_zero_selection_noise"

    return {
        "computable": True,
        "status": status,
        "verdict": verdict,
        "n_total_rows": n_total_rows,
        "n_total_problems": n_total_problems,
        "n_problems_with_2_dialogues": n_problems_with_2_segs,
        "n_valid_problems": valid_problem_count,
        "exclusions": dict(exclusions),
        "split_modes": dict(split_modes),
        "present_keys": sorted(key_counts.keys()),
        "present_per_attempt_keys": present_per_attempt_keys,
        "split_half_r": round(r_point, 6) if r_point is not None else None,
        "ci_low": round(ci_low, 6) if ci_low is not None else None,
        "ci_high": round(ci_high, 6) if ci_high is not None else None,
        "n_bootstrap": int(n_bootstrap),
        "n_bootstrap_valid": len(boot_rs),
        "n_bootstrap_degenerate": n_degenerate,
        "seed": int(seed),
        "d_a_mean": round(sum(d_a_list) / len(d_a_list), 6),
        "d_b_mean": round(sum(d_b_list) / len(d_b_list), 6),
    }


def inspect_t052_run_dir(run_dir: Path) -> dict[str, Any]:
    """Read-only inventory of files under T-052 run dir (names and sizes only, zero plaintext)."""
    if not run_dir.is_dir():
        return {"exists": False, "files": []}
    files = []
    for p in sorted(run_dir.rglob("*")):
        if p.is_file():
            files.append(
                {
                    "relpath": str(p.relative_to(run_dir)).replace("\\", "/"),
                    "bytes": p.stat().st_size,
                }
            )
    return {"exists": True, "n_files": len(files), "files": files}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="T-081 Stage 0 Criterion 1: Read-only CPU split-half reliability audit"
    )
    ap.add_argument("--synth-jsonl", required=True, help="Path to train_synth_b1.jsonl")
    ap.add_argument("--t052-run-dir", default="", help="Optional T-052 run dir for file inventory")
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="", help="Optional path to write summary JSON")
    args = ap.parse_args(argv)

    p = Path(args.synth_jsonl)
    if not p.is_file():
        print("status: MISSING_INPUT")
        print("rc: 2")
        print("calls: 0")
        print("failures: 1")
        print(f"missing_path: {p}")
        return 2

    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    res = compute_split_half_reliability(
        rows,
        n_bootstrap=int(args.n_bootstrap),
        seed=int(args.seed),
    )
    if args.t052_run_dir:
        res["t052_run_dir_inventory"] = inspect_t052_run_dir(Path(args.t052_run_dir))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")

    # Print structured JSON summary (zero plaintext) + machine-readable footer
    print(json.dumps(res, indent=2, sort_keys=True))
    print(f"status: {res['status']}")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"n_total_rows: {res['n_total_rows']}")
    print(f"n_valid_problems: {res['n_valid_problems']}")
    print(f"split_half_r: {res['split_half_r']}")
    print(f"split_half_ci_low: {res['ci_low']}")
    print(f"split_half_ci_high: {res['ci_high']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
