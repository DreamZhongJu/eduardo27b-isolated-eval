"""T-053 CPU-only inventory of train_synth_b1.jsonl. Prints aggregate numbers only."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from training.cs_bsp_t053.lossless_state_tail import (  # noqa: E402
    DEFAULT_MISSING_TAIL_POLICY, MISSING_TAIL_POLICIES, PHASES, build_sft_turn,
)
from training.cs_bsp_t053.pairs_inventory import (  # noqa: E402
    build_same_problem_pairs, is_positive, load_jsonl, sft_eligibility,
)

_STATUS_RE = re.compile(r"(?im)^[ \t]*\[(?:Spine|State|Phase|Plan)\][^\n]*(?:\n|$)")


def split_turn(content: str):
    c = content or ""
    if "</think>" not in c:
        return None, None
    think, vis = c.split("</think>", 1)
    think = think.replace("<think>", "").strip()
    vis = _STATUS_RE.sub("", vis).strip()
    return think, vis


def make_turn_ok_fn(stats: Counter, missing_tail_policy: str = DEFAULT_MISSING_TAIL_POLICY):
    def fn(rec):
        asst = [m for m in rec.get("messages", []) if m.get("role") == "assistant"]
        n = len(asst)
        if n == 0:
            return False, {"reason": "no_assistant"}
        for i, m in enumerate(asst):
            stats["turns_seen"] += 1
            think, vis = split_turn(str(m.get("content") or ""))
            if think is None:
                stats["turns_without_think"] += 1
                return False, {"reason": "no_think_in_messages"}
            phase = PHASES[2] if i == n - 1 else (PHASES[0] if i == 0 else PHASES[1])
            out = build_sft_turn(
                think_body=think,
                visible_clean=vis,
                turn_num=i + 1,
                phase=phase,
                missing_tail_policy=missing_tail_policy,
            )
            if not out["ok"]:
                stats["turns_rejected_" + out["reason"]] += 1
                return False, {"reason": "turn_" + out["reason"]}
            stats["turns_ok"] += 1
            stats["turns_tail_" + out["tail_action"]] += 1
            stats["turns_missing_%d_lines" % len(out.get("missing_tags") or [])] += 1
        return True, {}
    return fn


def dpo_marginal_counts(pairs: Mapping[str, Any]) -> dict[str, Any]:
    """Marginal negative-type counts, so a pair with several types is not hidden by its primary."""
    marginal: Counter = Counter()
    n_keep_det = 0
    n_blanked = 0
    for pr in pairs.get("pairs") or []:
        types = list(pr.get("neg_types") or [])
        for t in types:
            marginal[t] += 1
        if {"blanked", "no_boxed_or_hit10"} & set(types):
            n_keep_det += 1
        if "blanked" in types:
            n_blanked += 1
    return {
        "neg_type_marginal_counts": dict(marginal),
        "n_pairs_with_blanked_or_no_boxed": n_keep_det,
        "n_pairs_with_blanked": n_blanked,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument(
        "--missing-tail-policy",
        choices=list(MISSING_TAIL_POLICIES),
        default=DEFAULT_MISSING_TAIL_POLICY,
        help="skip = turns without all four status lines are trained verbatim (audit recommendation)",
    )
    a = ap.parse_args()
    rows = load_jsonl(Path(a.train_jsonl))
    stats: Counter = Counter()
    sft = sft_eligibility(rows, turn_ok_fn=make_turn_ok_fn(stats, a.missing_tail_policy))
    pairs = build_same_problem_pairs(rows)
    pairs_slim = {k: v for k, v in pairs.items() if k != "pairs"}
    dpo_marginal = dpo_marginal_counts(pairs)
    n_keep_det = int(dpo_marginal["n_pairs_with_blanked_or_no_boxed"])
    n_blanked = int(dpo_marginal["n_pairs_with_blanked"])
    marginal = dpo_marginal["neg_type_marginal_counts"]
    n_pos = sum(1 for r in rows if is_positive(r))
    bk = Counter(str(r.get("difficulty_bucket", "")) for r in rows)
    summary = {
        "n_segments": len(rows),
        "n_problems": len({r["source_id"] for r in rows}),
        "n_positive_segments": n_pos,
        "bucket_segment_counts": dict(bk),
        "missing_tail_policy": a.missing_tail_policy,
        "sft": sft,
        "turn_stats": dict(stats),
        "dpo": pairs_slim,
        "dpo_marginal": dpo_marginal,
    }
    out = Path(a.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    ok_sft = sft["n_problems_covered"] >= 500 and sft["mid_hard_share"] >= 0.5
    ok_dpo = pairs["n_pairs"] >= 250
    print(json.dumps(summary, indent=1, sort_keys=True))
    print("status: DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"tail_policy: {a.missing_tail_policy}")
    print(f"sft_problems_covered: {sft['n_problems_covered']}")
    print(f"sft_mid_hard_share: {sft['mid_hard_share']:.4f}")
    print(f"dpo_pairs: {pairs['n_pairs']}")
    print(f"turns_tail_moved: {int(stats.get('turns_tail_moved', 0))}")
    print(f"turns_tail_verbatim: {int(stats.get('turns_tail_verbatim', 0))}")
    print(f"turns_tail_added: {int(stats.get('turns_tail_added', 0))}")
    for n in range(5):
        print(f"turns_missing_{n}_lines: {int(stats.get('turns_missing_%d_lines' % n, 0))}")
    print(f"dpo_pairs_with_blanked_or_no_boxed: {n_keep_det}")
    print(f"dpo_pairs_with_blanked: {n_blanked}")
    print(f"dpo_neg_type_marginal: {json.dumps(dict(marginal), sort_keys=True)}")
    print(f"line2_sft_pass: {ok_sft}")
    print(f"line2_dpo_pass: {ok_dpo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
