"""T-065 Stage 0 items 1 & 2 (CPU-only): SFT-pick control and student k=8 vs k=16.

Reuses T-063 / T-064 functions without reimplementing scoring, picking, or
bootstrap logic:
- ``training.t063_example_homework.t063_sft_compare.pick_arm``
- ``training.t063_example_homework.t063_stats.bootstrap_mean``
- ``training.t063_example_homework.t063_posttest.score_rows_from_record``
- ``training.t064_same_batch_sft.t064_core.read_jsonl``, guards
- ``training.t064_same_batch_sft.t064_stats.context_scores``,
  ``token_length_distribution``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t063_example_homework.t063_posttest import score_rows_from_record
from training.t063_example_homework.t063_sft_compare import pick_arm
from training.t063_example_homework.t063_stats import bootstrap_mean
from training.t064_same_batch_sft.t064_core import (
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    DIALOGUES_PER_PROBLEM,
    EX_1_ARM,
    EX_ARMS,
    PICK_A_ARM,
    PICK_S_ARM,
    SFT_ARM,
    assert_no_text_leak,
    assert_paths_safe,
    read_jsonl,
)
from training.t064_same_batch_sft.t064_stats import (
    context_scores,
    token_length_distribution,
)

DIALOGUE_INDICES = tuple(str(i) for i in range(DIALOGUES_PER_PROBLEM))
K_RATIO_THRESHOLD = 0.80


def load_t053_sft_dialogue_scores(
    rows: Sequence[Mapping[str, Any]],
    *,
    arm: str = SFT_ARM,
) -> dict[str, dict[str, dict[str, Optional[float]]]]:
    """Per problem -> line ('self_built' / 'author') -> dialogue_idx str -> score."""
    out: dict[str, dict[str, dict[str, Optional[float]]]] = {}
    for rec in rows:
        if str(rec.get("arm_id")) != arm:
            continue
        sid = str(rec.get("source_id"))
        d_key = str(int(rec.get("dialogue_idx")))
        slot = out.setdefault(sid, {"self_built": {}, "author": {}})
        s_val = (
            float(rec["wnorm_g_over_w"])
            if bool(rec.get("wnorm_valid")) and rec.get("wnorm_g_over_w") is not None
            else None
        )
        a_val = (
            float(rec["author_transfer_g"])
            if bool(rec.get("author_transfer_valid"))
            and rec.get("author_transfer_g") is not None
            else None
        )
        slot["self_built"][d_key] = s_val
        slot["author"][d_key] = a_val
    return out


def compute_sft_picks(
    old_scores: Mapping[str, Mapping[str, Mapping[str, Optional[float]]]],
    *,
    dialogue_indices: Sequence[str] = DIALOGUE_INDICES,
) -> dict[str, dict[str, Optional[str]]]:
    """Cross-line pick among the 4 SFT dialogues using T-063's pick_arm."""
    out: dict[str, dict[str, Optional[str]]] = {}
    for sid, per_line in old_scores.items():
        out[str(sid)] = {
            "author_pick": pick_arm(per_line.get("author") or {}, dialogue_indices),
            "self_pick": pick_arm(per_line.get("self_built") or {}, dialogue_indices),
        }
    return out


def _index_t064_scores(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str, int, str], Optional[float]]:
    out: dict[tuple[str, str, int, str], Optional[float]] = {}
    for row in rows:
        key = (
            str(row["sid"]),
            str(row["arm"]),
            int(row.get("dialogue_idx") or 0),
            str(row["line"]),
        )
        val = row.get("full")
        out[key] = float(val) if val is not None else None
    return out


def evaluate_sft_pick_control(
    t053_rows: Sequence[Mapping[str, Any]],
    t064_records: Sequence[Mapping[str, Any]],
    *,
    score_fn: Any = None,
    wnorm_fn: Any = None,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Stage 0 item 1: EX-pick minus SFT-pick (same-batch T-064 scores)."""
    old_scores = load_t053_sft_dialogue_scores(t053_rows)
    sft_picks = compute_sft_picks(old_scores)

    scored_rows = context_scores(
        t064_records,
        score_fn=score_fn or score_rows_from_record,
        wnorm_fn=wnorm_fn,
    )
    by_key = _index_t064_scores(scored_rows)
    sids = sorted({str(r["sid"]) for r in t064_records})

    diff_mean: dict[str, float] = {}
    diff_self: dict[str, float] = {}
    diff_author: dict[str, float] = {}
    ex_self_vals: dict[str, float] = {}
    ex_auth_vals: dict[str, float] = {}
    sft_self_vals: dict[str, float] = {}
    sft_auth_vals: dict[str, float] = {}

    pick_a_counts = {d: 0 for d in DIALOGUE_INDICES}
    pick_s_counts = {d: 0 for d in DIALOGUE_INDICES}
    same_pick = 0
    missing_sids: list[str] = []

    for sid in sids:
        picks = sft_picks.get(sid) or {}
        pa = picks.get("author_pick")
        ps = picks.get("self_pick")
        if pa is None or ps is None:
            missing_sids.append(sid)
            continue
        pick_a_counts[pa] = pick_a_counts.get(pa, 0) + 1
        pick_s_counts[ps] = pick_s_counts.get(ps, 0) + 1
        if pa == ps:
            same_pick += 1

        ex_a = by_key.get((sid, PICK_A_ARM, 0, "self_built"))
        ex_s = by_key.get((sid, PICK_S_ARM, 0, "author"))
        sft_a = by_key.get((sid, SFT_ARM, int(pa), "self_built"))
        sft_s = by_key.get((sid, SFT_ARM, int(ps), "author"))
        if None in (ex_a, ex_s, sft_a, sft_s):
            missing_sids.append(sid)
            continue

        ex_self_vals[sid] = float(ex_a)
        ex_auth_vals[sid] = float(ex_s)
        sft_self_vals[sid] = float(sft_a)
        sft_auth_vals[sid] = float(sft_s)
        diff_self[sid] = float(ex_a) - float(sft_a)
        diff_author[sid] = float(ex_s) - float(sft_s)
        diff_mean[sid] = 0.5 * (diff_self[sid] + diff_author[sid])

    main_res = bootstrap_mean(diff_mean, seed=seed, draws=draws)
    mean_val = main_res.get("mean")
    ci_lo = main_res.get("ci_lo")
    go = bool(
        mean_val is not None
        and ci_lo is not None
        and float(mean_val) > 0.0
        and float(ci_lo) > 0.0
    )

    ex1_tokens = [
        r.get("visible_tokens")
        for r in t064_records
        if str(r.get("arm")) == EX_1_ARM
    ]

    return {
        "n_dev_problems": len(sids),
        "n_paired": len(diff_mean),
        "missing_problems": len(missing_sids),
        "sft_pick_same_dialogue_problems": same_pick,
        "sft_pickA_dialogue_counts": pick_a_counts,
        "sft_pickS_dialogue_counts": pick_s_counts,
        "ex_pick_minus_sft_pick": main_res,
        "self_built_ex_pickA_minus_sft_pickA": bootstrap_mean(
            diff_self, seed=seed, draws=draws
        ),
        "author_ex_pickS_minus_sft_pickS": bootstrap_mean(
            diff_author, seed=seed, draws=draws
        ),
        "arm_means": {
            "EX_pickA_self": bootstrap_mean(ex_self_vals, seed=seed, draws=draws),
            "EX_pickS_author": bootstrap_mean(ex_auth_vals, seed=seed, draws=draws),
            "SFT_pickA_self": bootstrap_mean(sft_self_vals, seed=seed, draws=draws),
            "SFT_pickS_author": bootstrap_mean(sft_auth_vals, seed=seed, draws=draws),
        },
        "ex1_visible_tokens": token_length_distribution(ex1_tokens),
        "verdict": "go" if go else "stop",
    }


def _truncate_record_attempts(rec: Mapping[str, Any], k: int) -> dict[str, Any]:
    out = dict(rec)
    out["self_outcomes"] = [list(o)[:k] for o in (rec.get("self_outcomes") or [])]
    auth = rec.get("author")
    if isinstance(auth, Mapping):
        auth_copy = dict(auth)
        auth_copy["outcomes"] = list(auth.get("outcomes") or [])[:k]
        out["author"] = auth_copy
    return out


def _has_per_attempt_outcomes(records: Sequence[Mapping[str, Any]], min_k: int = 16) -> bool:
    """True iff EVERY record and EVERY variant has >= min_k attempts."""
    if not records:
        return False
    for rec in records:
        self_outs = rec.get("self_outcomes")
        if not self_outs or any(len(o) < min_k for o in self_outs):
            return False
        auth = rec.get("author")
        if auth is not None and len(auth.get("outcomes") or []) < min_k:
            return False
    return True


def _score_table_from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    k: Optional[int],
    score_fn: Any,
    wnorm_fn: Any,
) -> dict[str, dict[str, dict[str, Optional[float]]]]:
    out: dict[str, dict[str, dict[str, Optional[float]]]] = {}
    for rec in records:
        use_rec = _truncate_record_attempts(rec, k) if k is not None else rec
        for row in score_fn(use_rec, wnorm_fn=wnorm_fn):
            sid = str(row["sid"])
            arm = str(row["arm"])
            line = str(row["line"])
            val = row.get("full")
            out.setdefault(sid, {}).setdefault(arm, {})[line] = (
                float(val) if val is not None else None
            )
    return out


def _ex_pick_minus_ex1_gains(
    pick_table: Mapping[str, Mapping[str, Mapping[str, Optional[float]]]],
    eval_table: Mapping[str, Mapping[str, Mapping[str, Optional[float]]]],
    *,
    ex_arms: Sequence[str] = EX_ARMS,
) -> dict[str, float]:
    gains: dict[str, float] = {}
    for sid in sorted(eval_table):
        p_per = pick_table.get(sid) or {}
        e_per = eval_table.get(sid) or {}
        ex1_self = (e_per.get(EX_1_ARM) or {}).get("self_built")
        ex1_auth = (e_per.get(EX_1_ARM) or {}).get("author")
        if ex1_self is None or ex1_auth is None:
            continue
        author_pick_scores = {
            a: (p_per.get(a) or {}).get("author") for a in ex_arms
        }
        self_pick_scores = {
            a: (p_per.get(a) or {}).get("self_built") for a in ex_arms
        }
        pick_a = pick_arm(author_pick_scores, ex_arms)
        pick_s = pick_arm(self_pick_scores, ex_arms)
        if pick_a is None or pick_s is None:
            continue
        eval_a = (e_per.get(pick_a) or {}).get("self_built")
        eval_s = (e_per.get(pick_s) or {}).get("author")
        if eval_a is None or eval_s is None:
            continue
        gains[sid] = 0.5 * (
            (float(eval_a) - float(ex1_self)) + (float(eval_s) - float(ex1_auth))
        )
    return gains


def evaluate_student_k_choice(
    t063_records: Sequence[Mapping[str, Any]],
    *,
    score_fn: Any = None,
    wnorm_fn: Any = None,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Stage 0 item 2: check per-variant k=16 availability before comparing 8 vs 16."""
    if not _has_per_attempt_outcomes(t063_records, min_k=16):
        return {
            "has_per_attempt_outcomes": False,
            "can_estimate_per_variant_8_vs_16": False,
            "status_detail": "cannot_estimate_per_variant_8_vs_16_insufficient_attempts",
            "recommended_k": 8,
            "reason": "card_v2_cost_choice_old_records_lack_per_variant_k16",
        }

    fn = score_fn or score_rows_from_record
    table_16 = _score_table_from_records(
        t063_records, k=None, score_fn=fn, wnorm_fn=wnorm_fn
    )
    table_8 = _score_table_from_records(
        t063_records, k=8, score_fn=fn, wnorm_fn=wnorm_fn
    )

    gains_16 = _ex_pick_minus_ex1_gains(table_16, table_16)
    gains_8_eval16 = _ex_pick_minus_ex1_gains(table_8, table_16)
    gains_8_eval8 = _ex_pick_minus_ex1_gains(table_8, table_8)

    boot_16 = bootstrap_mean(gains_16, seed=seed, draws=draws)
    boot_8_eval16 = bootstrap_mean(gains_8_eval16, seed=seed, draws=draws)
    boot_8_eval8 = bootstrap_mean(gains_8_eval8, seed=seed, draws=draws)

    m16 = boot_16.get("mean")
    m8_16 = boot_8_eval16.get("mean")
    m8_8 = boot_8_eval8.get("mean")
    ratio_eval16 = (float(m8_16) / float(m16)) if (m16 and m8_16 is not None) else None
    ratio_eval8 = (float(m8_8) / float(m16)) if (m16 and m8_8 is not None) else None

    recommended_k = (
        8
        if (ratio_eval16 is not None and ratio_eval16 >= K_RATIO_THRESHOLD)
        else 16
    )
    return {
        "has_per_attempt_outcomes": True,
        "can_estimate_per_variant_8_vs_16": True,
        "k16_pick_eval16": boot_16,
        "k8_pick_eval16": boot_8_eval16,
        "k8_pick_eval8": boot_8_eval8,
        "ratio_eval16": ratio_eval16,
        "ratio_eval8": ratio_eval8,
        "threshold": K_RATIO_THRESHOLD,
        "recommended_k": recommended_k,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="T-065 Stage 0 CPU checks: SFT-pick control and student k choice"
    )
    ap.add_argument("--t053-sft", required=True)
    ap.add_argument("--t064-posttest", required=True)
    ap.add_argument("--t063-posttest", required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    args = ap.parse_args(argv)

    paths = [Path(args.t053_sft), Path(args.t064_posttest), Path(args.t063_posttest)]
    assert_paths_safe(paths)

    t053_rows = read_jsonl(paths[0])
    t064_records = read_jsonl(paths[1])
    t063_records = read_jsonl(paths[2])

    item1 = evaluate_sft_pick_control(
        t053_rows, t064_records, seed=int(args.seed), draws=int(args.draws)
    )
    item2 = evaluate_student_k_choice(
        t063_records, seed=int(args.seed), draws=int(args.draws)
    )

    out = {
        "status": "T065_STAGE0_SFT_PICK_DONE",
        "rc": 0,
        "calls": 0,
        "failures": 0,
        "item1_sft_pick": item1,
        "item2_student_k": item2,
    }
    assert_no_text_leak(out)

    main_diff = item1["ex_pick_minus_sft_pick"]
    print(f"status: {out['status']}")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"sft_pick_verdict: {item1['verdict']}")
    print(f"sft_pick_n_paired: {item1['n_paired']}")
    print(f"delta_sft_pick_mean: {main_diff['mean']}")
    print(f"delta_sft_pick_ci_lo: {main_diff['ci_lo']}")
    print(f"delta_sft_pick_ci_hi: {main_diff['ci_hi']}")
    print(f"recommended_k: {item2['recommended_k']}")
    print(f"k_ratio_eval16: {item2.get('ratio_eval16')}")
    print(f"k_ratio_eval8: {item2.get('ratio_eval8')}")
    print(json.dumps(out, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
