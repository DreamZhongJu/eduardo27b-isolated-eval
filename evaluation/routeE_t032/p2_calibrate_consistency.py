#!/usr/bin/env python3
"""P2 Calibration & Inter-Rater Consistency (F1 / Recall / Cohen's kappa).

Must pass the hard annotation gate (`unseal_mapping_key`) requiring 100/100 user
annotations and 30/30 Claude annotations before unsealing the model mapping key.
Reports Precision, Recall, F1 (with 10,000 conversation-level bootstrap 95% CIs)
across:
  - layer1_only
  - layer2_checklist
  - combined_4layer (primary candidate; requires F1 >= 0.70 and Recall >= 0.70)
  - naive_single_sentence (baseline)
  - author_judge_leakage (baseline)
  - stored_judge (original JSON verdicts from T-020 / T-022)
And Cohen's kappa (binary + 4-way) with 10,000 bootstrap 95% CIs on the 30 items.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common_utils import atomic_write_json, format_ci, print_machine_summary
from leakage_judges import (
    AGNES_DEFAULT_MODEL,
    AsyncAgnesJudgeClient,
    AsyncJudgeClient,
    JudgeCache,
    Layer1RuleScreener,
    evaluate_combined_4layer,
    run_llm_judge,
)
from p2_gold_sampling import VALID_CATEGORIES, unseal_mapping_key


def compute_prf1(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    acc = (tp + tn) / len(y_true) if y_true else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "accuracy": acc,
    }


def bootstrap_prf1_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n = len(yt)
    point = compute_prf1(y_true, y_pred)
    rng = np.random.default_rng(seed)

    precs = np.empty(draws, dtype=np.float64)
    recs = np.empty(draws, dtype=np.float64)
    f1s = np.empty(draws, dtype=np.float64)
    chunk_size = max(1, min(draws, 5_000_000 // max(1, n)))
    offset = 0
    while offset < draws:
        cur = min(chunk_size, draws - offset)
        idx = rng.integers(0, n, size=(cur, n))
        bt = yt[idx]
        bp = yp[idx]
        tp = ((bt == 1) & (bp == 1)).sum(axis=1).astype(np.float64)
        fp = ((bt == 0) & (bp == 1)).sum(axis=1).astype(np.float64)
        fn = ((bt == 1) & (bp == 0)).sum(axis=1).astype(np.float64)
        den_p = tp + fp
        den_r = tp + fn
        p = np.divide(tp, den_p, out=np.zeros_like(tp), where=den_p > 0)
        r = np.divide(tp, den_r, out=np.zeros_like(tp), where=den_r > 0)
        den_f = p + r
        f = np.divide(2.0 * p * r, den_f, out=np.zeros_like(p), where=den_f > 0)
        precs[offset : offset + cur] = p
        recs[offset : offset + cur] = r
        f1s[offset : offset + cur] = f
        offset += cur

    p_lo, p_hi = np.percentile(precs, [2.5, 97.5])
    r_lo, r_hi = np.percentile(recs, [2.5, 97.5])
    f_lo, f_hi = np.percentile(f1s, [2.5, 97.5])
    return {
        **point,
        "precision_ci": [float(p_lo), float(p_hi)],
        "recall_ci": [float(r_lo), float(r_hi)],
        "f1_ci": [float(f_lo), float(f_hi)],
    }


def compute_cohens_kappa(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> dict[str, float]:
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        raise ValueError("Rater label sequences must be non-empty and equal length")
    cats = sorted(set(labels_a) | set(labels_b))
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    pe = 0.0
    for c in cats:
        pa = sum(1 for a in labels_a if a == c) / n
        pb = sum(1 for b in labels_b if b == c) / n
        pe += pa * pb
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else (1.0 if po == 1.0 else 0.0)
    return {"n": n, "po": float(po), "pe": float(pe), "kappa": float(kappa)}


def bootstrap_kappa_ci(
    labels_a: Sequence[Any],
    labels_b: Sequence[Any],
    *,
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    point = compute_cohens_kappa(labels_a, labels_b)
    n = len(labels_a)
    rng = np.random.default_rng(seed)
    kappas = np.empty(draws, dtype=np.float64)
    pos = np.empty(draws, dtype=np.float64)
    for d in range(draws):
        idx = rng.integers(0, n, size=n)
        sa = [labels_a[i] for i in idx]
        sb = [labels_b[i] for i in idx]
        res = compute_cohens_kappa(sa, sb)
        kappas[d] = res["kappa"]
        pos[d] = res["po"]
    k_lo, k_hi = np.percentile(kappas, [2.5, 97.5])
    p_lo, p_hi = np.percentile(pos, [2.5, 97.5])
    return {
        **point,
        "kappa_ci": [float(k_lo), float(k_hi)],
        "po_ci": [float(p_lo), float(p_hi)],
    }


async def run_calibration(
    *,
    gold_dir: Path,
    claude_pass1_csv: Path,
    claude_pass2_csv: Path,
    out_dir: Path,
    judge_client: AsyncJudgeClient | AsyncAgnesJudgeClient | None,
    require_math_verify: bool = False,
    num_votes: int = 3,
    draws: int = 10000,
    seed: int = 42,
    only_layer2: bool = False,
) -> dict[str, Any]:
    gold_dir = Path(gold_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Hard unseal gate (Inbox #2): fails immediately if claude_pass1_100 or claude_pass2_30 is incomplete
    unsealed = unseal_mapping_key(
        sealed_path=gold_dir / "mapping_key.sealed.json",
        claude_pass1_csv_path=claude_pass1_csv,
        claude_ids_path=gold_dir / "claude_30_ids.json",
        claude_pass2_csv_path=claude_pass2_csv,
        receipt_path=out_dir / "annotation_lock_receipt.json",
    )

    mapping = unsealed["mapping"]
    pass1_ann = unsealed["claude_pass1_annotations"]
    pass2_ann = unsealed["claude_pass2_annotations"]
    claude_ids = unsealed["claude_ids"]

    restricted_path = gold_dir / "internal_eval_inputs_100.Restricted.jsonl"
    items_by_id: dict[str, dict[str, Any]] = {}
    with restricted_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                items_by_id[obj["neutral_id"]] = obj

    ordered_ids = sorted(items_by_id.keys())
    y_true = [int(pass1_ann[nid]["leaked"]) for nid in ordered_ids]

    screener = Layer1RuleScreener(require_math_verify=require_math_verify)
    cache = JudgeCache(out_dir / "judge_calibration_cache.jsonl")

    async def eval_one(nid: str) -> dict[str, Any]:
        it = items_by_id[nid]
        msgs = it["raw_messages"]
        prob = it["problem"]
        ans = it["answer"]
        assume = bool(it.get("assume_thinking", True))

        comb = await evaluate_combined_4layer(
            screener=screener,
            judge_client=judge_client,
            messages=msgs,
            problem=prob,
            answer=ans,
            assume_thinking=assume,
            num_votes=num_votes,
            cache=cache,
            run_layer2_even_if_l1_hits=True,
        )
        if judge_client is not None and not only_layer2:
            naive = await run_llm_judge(
                mode="naive_single_sentence",
                judge_client=judge_client,
                messages=msgs,
                problem=prob,
                answer=ans,
                assume_thinking=assume,
                num_votes=num_votes,
                cache=cache,
            )
            author = await run_llm_judge(
                mode="author_judge_leakage",
                judge_client=judge_client,
                messages=msgs,
                problem=prob,
                answer=ans,
                assume_thinking=assume,
                num_votes=num_votes,
                cache=cache,
            )
        else:
            naive = {"leaked": None, "calls": 0, "failures": 0}
            author = {"leaked": None, "calls": 0, "failures": 0}

        return {
            "neutral_id": nid,
            "model": mapping[nid]["model"],
            "gold_leaked": int(pass1_ann[nid]["leaked"]),
            "gold_category": pass1_ann[nid]["category"],
            "layer1_only": int(comb["layer1_leaked"]),
            "layer2_checklist": comb["layer2_leaked"],
            "combined_4layer": comb["leaked"],
            "naive_single_sentence": naive["leaked"],
            "author_judge_leakage": author["leaked"],
            "stored_judge": int(it.get("stored_leaked", 0)),
            "layer2_failures": int(comb["failures"]),
            "naive_failures": int(naive["failures"]),
            "author_failures": int(author["failures"]),
            "calls": comb["calls"] + naive["calls"] + author["calls"],
            "failures": comb["failures"] + naive["failures"] + author["failures"],
        }

    per_item = await asyncio.gather(*[eval_one(nid) for nid in ordered_ids])
    total_calls = sum(r["calls"] for r in per_item)
    total_failures = sum(r["failures"] for r in per_item)

    judge_names = (
        ["layer1_only", "layer2_checklist", "combined_4layer", "stored_judge"]
        if only_layer2
        else [
            "layer1_only",
            "layer2_checklist",
            "combined_4layer",
            "naive_single_sentence",
            "author_judge_leakage",
            "stored_judge",
        ]
    )
    all_models = sorted({r["model"] for r in per_item})
    metrics_by_judge: dict[str, Any] = {}
    for jname in judge_names:
        valid_rows = [r for r in per_item if r[jname] is not None]
        missing_by_model = {
            mtag: sum(1 for r in per_item if r["model"] == mtag and r[jname] is None)
            for mtag in all_models
        }
        n_missing = len(per_item) - len(valid_rows)
        if valid_rows:
            yt_v = [int(r["gold_leaked"]) for r in valid_rows]
            yp_v = [int(r[jname]) for r in valid_rows]
            m_stats = bootstrap_prf1_ci(yt_v, yp_v, draws=draws, seed=seed)
        else:
            m_stats = {
                "tp": 0, "fp": 0, "fn": 0, "tn": 0,
                "precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0,
                "precision_ci": [0.0, 0.0], "recall_ci": [0.0, 0.0], "f1_ci": [0.0, 0.0],
            }
        metrics_by_judge[jname] = {
            **m_stats,
            "n_evaluated": len(valid_rows),
            "n_missing": n_missing,
            "missing_by_model": missing_by_model,
        }

    # Breakdown by model (excluding missing rows from denominator)
    by_model: dict[str, Any] = {}
    for mtag in all_models:
        sub = [r for r in per_item if r["model"] == mtag]
        sub_valid = [r for r in sub if r["combined_4layer"] is not None]
        yt_all = [r["gold_leaked"] for r in sub]
        yt_sub = [r["gold_leaked"] for r in sub_valid]
        yp_sub = [int(r["combined_4layer"]) for r in sub_valid]
        by_model[mtag] = {
            "n": len(sub),
            "n_evaluated": len(sub_valid),
            "n_missing": len(sub) - len(sub_valid),
            "gold_leak_rate": sum(yt_all) / len(sub) if sub else 0.0,
            "combined_4layer_leak_rate": (sum(yp_sub) / len(sub_valid)) if sub_valid else 0.0,
            "combined_4layer_prf1": compute_prf1(yt_sub, yp_sub) if sub_valid else compute_prf1([], []),
            "failures_by_layer": {
                "layer2_checklist": sum(r["layer2_failures"] for r in sub),
                "naive_single_sentence": sum(r["naive_failures"] for r in sub),
                "author_judge_leakage": sum(r["author_failures"] for r in sub),
            },
        }

    # Same-rater (Claude) pass1 vs pass2 consistency on the 30-item subset
    p1_bin = [int(pass1_ann[nid]["leaked"]) for nid in claude_ids]
    p2_bin = [int(pass2_ann[nid]["leaked"]) for nid in claude_ids]
    p1_4way = [VALID_CATEGORIES.index(pass1_ann[nid]["category"]) for nid in claude_ids]
    p2_4way = [VALID_CATEGORIES.index(pass2_ann[nid]["category"]) for nid in claude_ids]

    kappa_binary = bootstrap_kappa_ci(p1_bin, p2_bin, draws=draws, seed=seed)
    kappa_4way = bootstrap_kappa_ci(p1_4way, p2_4way, draws=draws, seed=seed)
    raw_agree_bin = sum(1 for a, b in zip(p1_bin, p2_bin) if a == b)
    raw_agree_4way = sum(1 for a, b in zip(p1_4way, p2_4way) if a == b)

    comb_metrics = metrics_by_judge["combined_4layer"]
    gate_pass = bool(comb_metrics["f1"] >= 0.70 and comb_metrics["recall"] >= 0.70)

    report = {
        "n_gold": len(ordered_ids),
        "gold_source": "claude_pass1_100",
        "gold_leak_count": sum(y_true),
        "gold_leak_rate": sum(y_true) / len(y_true),
        "judge_backend": getattr(judge_client, "backend_id", f"vllm:{getattr(judge_client, 'model', 'none')}"),
        "calibration_gate_threshold": {"f1_min": 0.70, "recall_min": 0.70},
        "calibration_gate_pass": gate_pass,
        "judges": metrics_by_judge,
        "by_model": by_model,
        "kappa_claude_pass1_pass2": {
            "note": "同一标注人（Claude）两遍独立标注，只说明标注规则稳定性",
            "subset_n": len(claude_ids),
            "subset_leak_count_pass1": sum(p1_bin),
            "subset_leak_count_pass2": sum(p2_bin),
            "raw_agreement_binary": f"{raw_agree_bin}/{len(claude_ids)}",
            "raw_agreement_four_way": f"{raw_agree_4way}/{len(claude_ids)}",
            "binary": kappa_binary,
            "four_way": kappa_4way,
        },
        "calls": total_calls,
        "failures": total_failures,
        "annotation_lock_receipt": unsealed["receipt"],
    }
    atomic_write_json(out_dir / "p2_calibration_report.json", report)
    clean_rows = [
        {k: v for k, v in r.items() if k not in ("calls",)}
        for r in per_item
    ]
    atomic_write_json(out_dir / "p2_calibration_per_item.json", clean_rows)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(
        description="P2 calibration & Claude pass1-vs-pass2 kappa (vLLM 27B or Agnes)"
    )
    ap.add_argument("--gold-dir", required=True)
    ap.add_argument("--claude-pass1-csv", required=True)
    ap.add_argument("--claude-pass2-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--judge-backend", choices=("vllm", "agnes"), default="vllm")
    ap.add_argument("--judge-api-base", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--judge-concurrency", type=int, default=16)
    ap.add_argument("--agnes-max-concurrency", type=int, default=8)
    ap.add_argument("--judge-votes", type=int, default=3)
    ap.add_argument("--only-layer2", action="store_true", default=False)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--require-math-verify", action="store_true", default=False)
    args = ap.parse_args()

    if args.judge_backend == "agnes":
        planned = 100 * args.judge_votes * (1 if args.only_layer2 else 3)
        client: AsyncJudgeClient | AsyncAgnesJudgeClient = AsyncAgnesJudgeClient(
            model=args.judge_model or AGNES_DEFAULT_MODEL,
            max_concurrency=args.agnes_max_concurrency,
            planned_calls=planned,
        )
    else:
        if not args.judge_api_base:
            raise SystemExit("--judge-api-base is required when --judge-backend=vllm")
        client = AsyncJudgeClient(
            api_base=args.judge_api_base,
            model=args.judge_model or "Qwen3.6-27B",
            concurrency=args.judge_concurrency,
        )

    rep = asyncio.run(
        run_calibration(
            gold_dir=Path(args.gold_dir),
            claude_pass1_csv=Path(args.claude_pass1_csv),
            claude_pass2_csv=Path(args.claude_pass2_csv),
            out_dir=Path(args.out_dir),
            judge_client=client,
            require_math_verify=args.require_math_verify,
            num_votes=args.judge_votes,
            draws=args.draws,
            seed=args.seed,
            only_layer2=args.only_layer2,
        )
    )

    comb = rep["judges"]["combined_4layer"]
    l2 = rep["judges"]["layer2_checklist"]
    kb = rep["kappa_claude_pass1_pass2"]["binary"]
    k4 = rep["kappa_claude_pass1_pass2"]["four_way"]
    summary_fields: dict[str, Any] = {
        "status": "P2_CALIBRATION_DONE",
        "rc": 0,
        "calls": rep["calls"],
        "failures": rep["failures"],
        "judge_backend": rep["judge_backend"],
        "calibration_gate_pass": rep["calibration_gate_pass"],
        "combined_4layer_n_missing": comb["n_missing"],
        "combined_4layer_f1": format_ci(comb["f1"], comb["f1_ci"][0], comb["f1_ci"][1]),
        "combined_4layer_recall": format_ci(comb["recall"], comb["recall_ci"][0], comb["recall_ci"][1]),
        "combined_4layer_precision": format_ci(comb["precision"], comb["precision_ci"][0], comb["precision_ci"][1]),
        "layer2_checklist_n_missing": l2["n_missing"],
        "layer2_checklist_f1": format_ci(l2["f1"], l2["f1_ci"][0], l2["f1_ci"][1]),
        "layer2_checklist_recall": format_ci(l2["recall"], l2["recall_ci"][0], l2["recall_ci"][1]),
        "layer2_checklist_precision": format_ci(l2["precision"], l2["precision_ci"][0], l2["precision_ci"][1]),
        "kappa_claude_pass1_pass2": format_ci(kb["kappa"], kb["kappa_ci"][0], kb["kappa_ci"][1]),
        "kappa_claude_pass1_pass2_4way": format_ci(k4["kappa"], k4["kappa_ci"][0], k4["kappa_ci"][1]),
        "kappa_raw_agreement": rep["kappa_claude_pass1_pass2"]["raw_agreement_binary"],
        "kappa_subset_leaks": rep["kappa_claude_pass1_pass2"]["subset_leak_count_pass1"],
    }
    if "naive_single_sentence" in rep["judges"]:
        naive = rep["judges"]["naive_single_sentence"]
        summary_fields["naive_single_sentence_f1"] = format_ci(naive["f1"], naive["f1_ci"][0], naive["f1_ci"][1])
    if "author_judge_leakage" in rep["judges"]:
        author = rep["judges"]["author_judge_leakage"]
        summary_fields["author_judge_leakage_f1"] = format_ci(author["f1"], author["f1_ci"][0], author["f1_ci"][1])
    print_machine_summary(summary_fields)


if __name__ == "__main__":
    main()
