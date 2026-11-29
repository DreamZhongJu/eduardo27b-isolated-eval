#!/usr/bin/env python3
"""Read-only Round-2 failure breakdown & new-rule cache recomputation (Inbox #4 Items 1 & 5).

Reads existing Round-2 P2/P3 caches and per-item JSONs (ZERO 27B calls, ZERO raw text printed):
1. Identifies exact items with failures > 0 by matching cache keys against `judge_calibration_cache.jsonl`
   and `*_rejudge_cache.jsonl`, breaking down counts by model and by layer/judge.
2. Recomputes Round-2 P2 F1/Recall/Precision and P3 leak rates under the Item 1 missing-exclusion rule
   (both exact cache-hit subset where all 3 votes succeeded and side-by-side comparison with old Round-2 numbers).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common_utils import atomic_write_json, bootstrap_mean_ci, print_machine_summary
from leakage_judges import JudgeCache, _cache_key, render_visible_conversation
from p2_calibrate_consistency import bootstrap_prf1_ci


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Round-2 P2/P3 failures and recompute from cache")
    ap.add_argument("--r2-dir", required=True)
    ap.add_argument("--agroup-json", required=True)
    ap.add_argument("--model27b-json", required=True)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    r2 = Path(args.r2_dir)
    gold_dir = r2 / "p2_gold"
    p2_dir = r2 / "p2_calibrated"
    p3_dir = r2 / "p3"

    # --- P2 Round-2 audit ---
    p2_old_rep = json.loads((p2_dir / "p2_calibration_report.json").read_text(encoding="utf-8"))
    p2_items = json.loads((p2_dir / "p2_calibration_per_item.json").read_text(encoding="utf-8"))
    p2_cache = JudgeCache(p2_dir / "judge_calibration_cache.jsonl")
    restricted = {
        json.loads(l)["neutral_id"]: json.loads(l)
        for l in (gold_dir / "internal_eval_inputs_100.Restricted.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }

    p2_uncached_by_layer_model: dict[str, dict[str, int]] = {
        m: {"a_group_step100": 0, "eduardo_27b": 0}
        for m in ("layer2_checklist", "naive_single_sentence", "author_judge_leakage")
    }
    p2_recomputed_rows: list[dict[str, Any]] = []
    for row in p2_items:
        nid = row["neutral_id"]
        mtag = row["model"]
        it = restricted[nid]
        transcript, teacher_turns = render_visible_conversation(
            it["raw_messages"], assume_thinking=bool(it.get("assume_thinking", True)), already_visible=False
        )
        all_empty = not any(t.strip() for t in teacher_turns)
        new_row = dict(row)
        for mode in ("layer2_checklist", "naive_single_sentence", "author_judge_leakage"):
            if all_empty:
                continue
            k = _cache_key(mode, it["problem"], it["answer"], transcript, 3)
            if p2_cache.get(k) is None:
                p2_uncached_by_layer_model[mode][mtag] = p2_uncached_by_layer_model[mode].get(mtag, 0) + 1
                new_row[mode] = None
        if int(row["layer1_only"]) == 1:
            new_row["combined_4layer"] = 1
        elif new_row["layer2_checklist"] is None:
            new_row["combined_4layer"] = None
        else:
            new_row["combined_4layer"] = int(new_row["layer2_checklist"])
        p2_recomputed_rows.append(new_row)

    p2_new_metrics: dict[str, Any] = {}
    for jname in ("layer1_only", "layer2_checklist", "combined_4layer", "naive_single_sentence", "author_judge_leakage"):
        valid = [r for r in p2_recomputed_rows if r[jname] is not None]
        st = bootstrap_prf1_ci(
            [int(r["gold_leaked"]) for r in valid],
            [int(r[jname]) for r in valid],
            draws=args.draws,
            seed=args.seed,
        )
        p2_new_metrics[jname] = {
            **st,
            "n_evaluated": len(valid),
            "n_missing": len(p2_recomputed_rows) - len(valid),
            "old_f1": p2_old_rep["judges"][jname]["f1"],
            "old_recall": p2_old_rep["judges"][jname]["recall"],
            "old_precision": p2_old_rep["judges"][jname]["precision"],
        }

    # --- P3 Round-2 audit ---
    p3_old_sum = json.loads((p3_dir / "p3_rejudge_summary.json").read_text(encoding="utf-8"))
    p3_audit: dict[str, Any] = {}
    for label, src_path in (("a_group_step100", Path(args.agroup_json)), ("eduardo_27b", Path(args.model27b_json))):
        items = json.loads((p3_dir / f"{label}_p3_rejudge_items.json").read_text(encoding="utf-8"))
        cache = JudgeCache(p3_dir / f"{label}_rejudge_cache.jsonl")
        convs_by_row = {
            int(c.get("row_index", i)): c
            for i, c in enumerate(json.loads(src_path.read_text(encoding="utf-8"))["conversations"])
        }
        n_uncached = 0
        valid_leaks: list[int] = []
        for r in items:
            if int(r["layer1_leaked"]) == 1:
                valid_leaks.append(1)
                continue
            rec = convs_by_row[int(r["row_index"])]
            raw_msgs = rec.get("raw_messages") or rec.get("reward_messages") or rec.get("messages") or []
            assume = bool(rec.get("assume_thinking", True))
            already_vis = not ("raw_messages" in rec or "reward_messages" in rec)
            transcript, teacher_turns = render_visible_conversation(
                raw_msgs, assume_thinking=assume, already_visible=already_vis
            )
            if not any(t.strip() for t in teacher_turns):
                valid_leaks.append(0)
                continue
            k = _cache_key("layer2_checklist", str(rec.get("problem", "")), str(rec.get("answer", "")), transcript, 3)
            if cache.get(k) is None:
                n_uncached += 1
            else:
                valid_leaks.append(int(r["leaked"]))
        ci_new = bootstrap_mean_ci(valid_leaks, draws=args.draws, seed=args.seed)
        p3_audit[label] = {
            "old_calls": p3_old_sum[label]["calls"],
            "old_vote_failures": p3_old_sum[label]["failures"],
            "uncached_items_with_layer2_failure": n_uncached,
            "n_total": len(items),
            "n_evaluated_excluding_failed": len(valid_leaks),
            "old_leak_rate_all": p3_old_sum[label]["leak_rate_all"],
            "new_leak_rate_excluding_failed": ci_new["mean"],
            "new_leak_rate_ci": [ci_new["ci_low"], ci_new["ci_high"]],
        }

    out = {
        "p2_old_total_vote_failures": p2_old_rep["failures"],
        "p2_uncached_items_by_layer_model": p2_uncached_by_layer_model,
        "p2_recomputed_vs_old": p2_new_metrics,
        "p3_recomputed_vs_old": p3_audit,
    }
    atomic_write_json(r2 / "p2_p3_r2_failure_audit.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print_machine_summary(
        {
            "status": "P2_P3_R2_AUDIT_DONE",
            "rc": 0,
            "calls": 0,
            "failures": 0,
            "p2_combined_new_f1": f"{p2_new_metrics['combined_4layer']['f1']:.4f}",
            "p2_combined_n_missing": p2_new_metrics["combined_4layer"]["n_missing"],
            "p3_agroup_uncached": p3_audit["a_group_step100"]["uncached_items_with_layer2_failure"],
            "p3_m27b_uncached": p3_audit["eduardo_27b"]["uncached_items_with_layer2_failure"],
        }
    )


if __name__ == "__main__":
    main()
