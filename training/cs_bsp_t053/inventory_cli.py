"""T-053 CPU-only inventory of train_synth_b1.jsonl. Prints aggregate numbers only."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from training.cs_bsp_t053.lossless_state_tail import PHASES, build_sft_turn  # noqa: E402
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


def make_turn_ok_fn(stats: Counter):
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
            out = build_sft_turn(think_body=think, visible_clean=vis, turn_num=i + 1, phase=phase)
            if not out["ok"]:
                stats["turns_rejected_" + out["reason"]] += 1
                return False, {"reason": "turn_" + out["reason"]}
            stats["turns_ok"] += 1
            stats["turns_tail_complete" if out["tail_complete_originally"] else "turns_tail_added"] += 1
        return True, {}
    return fn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()
    rows = load_jsonl(Path(a.train_jsonl))
    stats: Counter = Counter()
    sft = sft_eligibility(rows, turn_ok_fn=make_turn_ok_fn(stats))
    pairs = build_same_problem_pairs(rows)
    pairs_slim = {k: v for k, v in pairs.items() if k != "pairs"}
    n_pos = sum(1 for r in rows if is_positive(r))
    bk = Counter(str(r.get("difficulty_bucket", "")) for r in rows)
    summary = {
        "n_segments": len(rows),
        "n_problems": len({r["source_id"] for r in rows}),
        "n_positive_segments": n_pos,
        "bucket_segment_counts": dict(bk),
        "sft": sft,
        "turn_stats": dict(stats),
        "dpo": pairs_slim,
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
    print(f"calls: 0")
    print("failures: 0")
    print(f"sft_problems_covered: {sft['n_problems_covered']}")
    print(f"sft_mid_hard_share: {sft['mid_hard_share']:.4f}")
    print(f"dpo_pairs: {pairs['n_pairs']}")
    print(f"line2_sft_pass: {ok_sft}")
    print(f"line2_dpo_pass: {ok_dpo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
