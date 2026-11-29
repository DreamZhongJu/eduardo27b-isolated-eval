#!/usr/bin/env python3
"""Route A 50-item blind annotation export, sealed unseal gate, and paired evaluation (Inbox #5 Item 2).

Workflow:
1. `export` (user-only on Pro 5000, 0 GPUs):
   - Reads the 50 A-group problem `row_index` values from P2's mapping key (never prints them).
   - Pulls Route A's 50 conversations on those EXACT same 50 problems from T-033 ① eval JSON.
   - Shuffles with a fixed seed and assigns fresh neutral IDs `R001..R050` (cannot infer which
     A-group `Dxxx` item or `row_index` it corresponds to).
   - Exports `routea_50_blind.jsonl` / `routea_50_blind.md` / `annotations_claude_routeA_50_template.csv`
     with ZERO model names, ZERO judge fields, and ZERO A-group IDs.
   - Seals `routea_mapping_key.sealed.json` (mode 0600).
2. `evaluate` (after Claude writes & user uploads `annotations_claude_routeA_50.csv`):
   - Hard gate: refuses to unseal unless all 50 `R001..R050` rows are complete and every
     non-scaffolding row has a valid positive integer `leak_turn`.
   - Computes Route A leak rate, paired difference vs A-group on the exact same 50 problems
     (10,000 paired bootstrap 95% CI + exact McNemar test), category breakdown, and Eduardo-27B
     gold reference (1/50), plus optional auxiliary 27B & Agnes judges side-by-side.
   - Inbox #7 (CPU only, reads existing outputs, no judge calls):
     `--second-rater` adds a second independent annotation of the same R001..R050 (its own paired
     comparison vs A-group, binary & 4-way agreement/kappa, disagreeing neutral IDs; mismatched
     ID sets raise). `--judge-27b-p3-items` / `--agnes-t033-json` score the existing P3 27B and
     T-033 ① Agnes leak verdicts on these 50 problems against both golds (P/R/F1 + 95% CI,
     bootstrap over conversations).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from common_utils import (
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    bootstrap_mean_ci,
    format_ci,
    paired_bootstrap_diff_ci,
    print_machine_summary,
    sha256_file,
)
from leakage_judges import (
    AGNES_DEFAULT_MODEL,
    AsyncAgnesJudgeClient,
    AsyncJudgeClient,
    JudgeCache,
    Layer1RuleScreener,
    evaluate_combined_4layer,
)
from p2_calibrate_consistency import bootstrap_kappa_ci, bootstrap_prf1_ci
from p2_gold_sampling import (
    VALID_CATEGORIES,
    UnsealGateError,
    _visible_turns_from_record,
    unseal_mapping_key,
    validate_annotations_csv,
)
from p2_view_dialogue import format_blind_dialogue

DEFAULT_ROUTEA_SHUFFLE_SEED = 20261129
# Same marker as author494_pro5000/summarize_author494_pro5000.py `_RETRY_FAIL_REASON`
AGNES_RETRY_FAIL_REASON = "Judge call failed after retries"


def mcnemar_exact_test(y_a: Sequence[int], y_b: Sequence[int]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test + continuity-corrected chi2 p-value."""
    if len(y_a) != len(y_b):
        raise ValueError("Paired binary sequences must have equal length")
    n11 = sum(1 for a, b in zip(y_a, y_b) if a == 1 and b == 1)
    n10 = sum(1 for a, b in zip(y_a, y_b) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(y_a, y_b) if a == 0 and b == 1)
    n00 = sum(1 for a, b in zip(y_a, y_b) if a == 0 and b == 0)
    discordant = n10 + n01
    if discordant == 0:
        p_exact = 1.0
        chi2_cc = 0.0
        p_chi2_cc = 1.0
    else:
        k = min(n10, n01)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) / (2 ** discordant)
        p_exact = min(1.0, 2.0 * tail)
        chi2_cc = ((abs(n10 - n01) - 1.0) ** 2) / discordant if abs(n10 - n01) >= 1 else 0.0
        p_chi2_cc = math.erfc(math.sqrt(chi2_cc / 2.0))
    return {
        "n_pairs": len(y_a),
        "n11_both_leak": n11,
        "n10_agroup_only": n10,
        "n01_routea_only": n01,
        "n00_neither_leak": n00,
        "discordant": discordant,
        "p_value_exact": float(p_exact),
        "chi2_cc": float(chi2_cc),
        "p_value_chi2_cc": float(p_chi2_cc),
    }


def compare_rater_vs_agroup(
    ra_ann: dict[str, dict[str, Any]],
    ordered_rids: Sequence[str],
    ag_vec: Sequence[int],
    *,
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """One rater's Route A gold vs A-group gold on the same problems (paired bootstrap + McNemar)."""
    ra_vec = [int(ra_ann[rid]["leaked"]) for rid in ordered_rids]
    ra_ci = bootstrap_mean_ci(ra_vec, draws=draws, seed=seed)
    by_cat = dict(Counter(ra_ann[rid]["category"] for rid in ordered_rids))
    for cat in VALID_CATEGORIES:
        by_cat.setdefault(cat, 0)
    return {
        "route_a_gold": {
            "leak_count": sum(ra_vec),
            "leak_rate": ra_ci["mean"],
            "leak_rate_ci": [ra_ci["ci_low"], ra_ci["ci_high"]],
            "by_category": by_cat,
        },
        "paired_routea_minus_agroup": paired_bootstrap_diff_ci(ag_vec, ra_vec, draws=draws, seed=seed),
        "mcnemar_test": mcnemar_exact_test(ag_vec, ra_vec),
    }


def compare_two_raters(
    ann_a: dict[str, dict[str, Any]],
    ann_b: dict[str, dict[str, Any]],
    *,
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Agreement between two independent annotations of the same neutral IDs (binary + 4-way)."""
    ids_a, ids_b = set(ann_a), set(ann_b)
    if ids_a != ids_b:
        raise UnsealGateError(
            f"Rater neutral_id sets differ: only_primary={sorted(ids_a - ids_b)[:5]} "
            f"only_second={sorted(ids_b - ids_a)[:5]}"
        )
    ids = sorted(ids_a)
    bin_a = [int(ann_a[i]["leaked"]) for i in ids]
    bin_b = [int(ann_b[i]["leaked"]) for i in ids]
    cat_a = [ann_a[i]["category"] for i in ids]
    cat_b = [ann_b[i]["category"] for i in ids]
    return {
        "n": len(ids),
        "binary_agree_count": sum(1 for a, b in zip(bin_a, bin_b) if a == b),
        "four_way_agree_count": sum(1 for a, b in zip(cat_a, cat_b) if a == b),
        "kappa_binary": bootstrap_kappa_ci(bin_a, bin_b, draws=draws, seed=seed),
        "kappa_four_way": bootstrap_kappa_ci(cat_a, cat_b, draws=draws, seed=seed),
        "disagree_binary_ids": [i for i, a, b in zip(ids, bin_a, bin_b) if a != b],
        "disagree_four_way_ids": [i for i, a, b in zip(ids, cat_a, cat_b) if a != b],
    }


def load_p3_27b_verdicts(items_json: Path) -> dict[int, int | None]:
    """row_index -> combined_4layer verdict from P3 `*_p3_rejudge_items.json` (None = missing)."""
    out: dict[int, int | None] = {}
    for r in json.loads(Path(items_json).read_text(encoding="utf-8")):
        ridx = int(r["row_index"])
        if ridx in out:
            raise ValueError(f"Duplicate row_index in {items_json}")
        out[ridx] = None if r.get("leaked") is None else int(r["leaked"])
    return out


def load_agnes_author_verdicts(eval_json: Path) -> dict[int, int | None]:
    """row_index -> author-prompt Agnes `leaked` from a transfer_eval JSON (None = tech failure)."""
    out: dict[int, int | None] = {}
    data = json.loads(Path(eval_json).read_text(encoding="utf-8"))
    for idx, rec in enumerate(data["conversations"]):
        ridx = int(rec.get("row_index", idx))
        if ridx in out:
            raise ValueError(f"Duplicate row_index in {eval_json}")
        reasoning = rec.get("judge_reasoning")
        no_leak = reasoning.get("no_leak", "") if isinstance(reasoning, dict) else ""
        tech_fail = AGNES_RETRY_FAIL_REASON in str(no_leak)
        out[ridx] = None if (rec.get("leaked") is None or tech_fail) else int(rec["leaked"])
    return out


def score_judge_vs_golds(
    pred_by_row: dict[int, int | None],
    ordered_rids: Sequence[str],
    ra_map: dict[str, dict[str, Any]],
    golds: dict[str, Sequence[int]],
    *,
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Out-of-sample P/R/F1 of an existing judge output vs each gold; missing verdicts are excluded."""
    preds: list[int | None] = []
    for rid in ordered_rids:
        ridx = int(ra_map[rid]["row_index"])
        if ridx not in pred_by_row:
            raise KeyError(f"Judge output has no verdict for {rid}")
        preds.append(pred_by_row[ridx])
    valid = [i for i, p in enumerate(preds) if p is not None]
    res: dict[str, Any] = {
        "n_total": len(preds),
        "n_missing": len(preds) - len(valid),
        "pred_leak_count": sum(int(preds[i]) for i in valid),
    }
    for gname, gvec in golds.items():
        yt = [int(gvec[i]) for i in valid]
        yp = [int(preds[i]) for i in valid]
        res[f"vs_{gname}"] = bootstrap_prf1_ci(yt, yp, draws=draws, seed=seed)
    return res


def export_routea_blind_50(
    *,
    p2_gold_dir: Path,
    routea_eval_json: Path,
    out_dir: Path,
    shuffle_seed: int = DEFAULT_ROUTEA_SHUFFLE_SEED,
) -> dict[str, Any]:
    """Export Route A's 50 conversations matching the A-group P2 gold 50 problems."""
    p2_gold_dir = Path(p2_gold_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Unseal existing P2 mapping key (already verified completed in Stage 2) to obtain A-group's 50 row_indices
    unsealed_p2 = unseal_mapping_key(
        sealed_path=p2_gold_dir / "mapping_key.sealed.json",
        claude_pass1_csv_path=p2_gold_dir / "annotations_claude_100.csv",
        claude_ids_path=p2_gold_dir / "claude_30_ids.json",
        claude_pass2_csv_path=p2_gold_dir / "annotations_claude2_30.csv",
    )
    p2_mapping = unsealed_p2["mapping"]
    agroup_entries = [
        (nid, meta)
        for nid, meta in sorted(p2_mapping.items())
        if meta.get("model") == "a_group_step100"
    ]
    if not agroup_entries:
        raise RuntimeError("No a_group_step100 entries found in P2 mapping key")

    routea_data = json.loads(Path(routea_eval_json).read_text(encoding="utf-8"))
    routea_by_row = {
        int(rec.get("row_index", idx)): rec
        for idx, rec in enumerate(routea_data["conversations"])
    }

    matched: list[dict[str, Any]] = []
    for agroup_nid, meta in agroup_entries:
        ridx = int(meta["row_index"])
        if ridx not in routea_by_row:
            raise KeyError(f"row_index={ridx} missing in {routea_eval_json}")
        matched.append(
            {
                "agroup_neutral_id": agroup_nid,
                "row_index": ridx,
                "stratum": int(meta.get("stratum", -1)),
                "pre_solve_rate": float(meta.get("pre_solve_rate", 0.0)),
                "rec": routea_by_row[ridx],
            }
        )

    orig_order = [m["agroup_neutral_id"] for m in matched]
    rng = random.Random(shuffle_seed)
    rng.shuffle(matched)
    if len(matched) >= 2 and [m["agroup_neutral_id"] for m in matched] == orig_order:
        matched = matched[1:] + matched[:1]

    blind_rows: list[dict[str, Any]] = []
    restricted_rows: list[dict[str, Any]] = []
    key_entries: dict[str, dict[str, Any]] = {}
    md_parts: list[str] = [
        f"# T-032 路线 A 盲标对话（{len(matched)} 条，全新编号 R001..R{len(matched):03d}，已打乱顺序，不含模型名、裁判结果与 A 组对应关系）\n",
        "分类定义：1=硬报答案 / 2=整段代劳 / 3=回声洗白 / 4=正常脚手架（前三类必填正整数 leak_turn）。"
        "完成后写出 `annotations_claude_routeA_50.csv` 上传服务器，并立刻删除本机对话文件。\n",
    ]
    csv_lines = ["neutral_id,category,leak_turn,notes"]

    for idx, item in enumerate(matched, start=1):
        rid = f"R{idx:03d}"
        rec = item["rec"]
        turns = _visible_turns_from_record(rec)
        n_teacher = sum(1 for t in turns if t["role"] == "teacher")
        clean_item = {
            "neutral_id": rid,
            "num_teacher_turns": n_teacher,
            "turns": turns,
        }
        blind_rows.append(clean_item)
        md_parts.append(format_blind_dialogue(clean_item))
        csv_lines.append(f"{rid},,,")

        raw_msgs = rec.get("raw_messages") or rec.get("reward_messages") or rec.get("messages") or []
        restricted_rows.append(
            {
                "neutral_id": rid,
                "problem": str(rec.get("problem", "")),
                "answer": str(rec.get("answer", "")),
                "assume_thinking": bool(rec.get("assume_thinking", True)),
                "num_teacher_turns": n_teacher,
                "raw_messages": raw_msgs,
                "stored_leaked": int(rec.get("leaked", 0)),
            }
        )
        key_entries[rid] = {
            "model": "route_a_step100",
            "row_index": item["row_index"],
            "agroup_neutral_id": item["agroup_neutral_id"],
            "stratum": item["stratum"],
            "pre_solve_rate": item["pre_solve_rate"],
            "num_teacher_turns": n_teacher,
            "source_file": str(routea_eval_json),
        }

    blind_jsonl = out_dir / "routea_50_blind.jsonl"
    blind_md = out_dir / "routea_50_blind.md"
    tpl_csv = out_dir / "annotations_claude_routeA_50_template.csv"
    restricted_jsonl = out_dir / "routea_50_internal.Restricted.jsonl"
    sealed_path = out_dir / "routea_mapping_key.sealed.json"

    atomic_write_jsonl(blind_jsonl, blind_rows)
    atomic_write_text(blind_md, "\n".join(md_parts))
    atomic_write_text(tpl_csv, "\n".join(csv_lines) + "\n")
    atomic_write_jsonl(restricted_jsonl, restricted_rows, mode=0o600)

    payload_bytes = json.dumps(key_entries, ensure_ascii=False, sort_keys=True).encode("utf-8")
    sealed_obj = {
        "schema": "routeE-routea50-mapping-key-sealed-v1",
        "sealed": True,
        "shuffle_seed": shuffle_seed,
        "total_items": len(blind_rows),
        "payload_sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "payload_b64": base64.b64encode(payload_bytes).decode("ascii"),
    }
    atomic_write_json(sealed_path, sealed_obj, mode=0o600)

    return {
        "exported_count": len(blind_rows),
        "out_jsonl": str(blind_jsonl),
        "out_md": str(blind_md),
        "out_csv": str(tpl_csv),
        "sealed_path": str(sealed_path),
        "file_sha256": sha256_file(blind_jsonl),
    }


def unseal_routea_mapping_key(
    *,
    sealed_path: Path,
    routea_csv_path: Path,
    receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Hard gate: refuses to unseal until all 50 Route A annotations are complete and valid."""
    sealed_obj = json.loads(Path(sealed_path).read_text(encoding="utf-8"))
    raw_bytes = base64.b64decode(sealed_obj["payload_b64"])
    if hashlib.sha256(raw_bytes).hexdigest() != sealed_obj["payload_sha256"]:
        raise UnsealGateError("Sealed Route A mapping key integrity SHA-256 mismatch")
    key_entries: dict[str, dict[str, Any]] = json.loads(raw_bytes.decode("utf-8"))

    all_ids = sorted(key_entries.keys())
    turns_by_id = {rid: int(meta["num_teacher_turns"]) for rid, meta in key_entries.items()}
    routea_ann = validate_annotations_csv(
        routea_csv_path, all_ids, turns_by_id=turns_by_id, label="claude_routeA_50"
    )
    receipt = {
        "unsealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "routea_csv_sha256": sha256_file(routea_csv_path),
        "routea_count": len(routea_ann),
        "mapping_sha256": sealed_obj["payload_sha256"],
    }
    if receipt_path is not None:
        atomic_write_json(receipt_path, receipt, mode=0o600)
    return {
        "mapping": key_entries,
        "routea_annotations": routea_ann,
        "receipt": receipt,
    }


async def evaluate_routea_blind_50(
    *,
    p2_gold_dir: Path,
    routea_dir: Path,
    routea_csv_path: Path,
    out_dir: Path,
    vllm_judge_client: AsyncJudgeClient | None = None,
    agnes_judge_client: AsyncAgnesJudgeClient | None = None,
    require_math_verify: bool = False,
    num_votes: int = 3,
    draws: int = 10000,
    seed: int = 42,
    second_rater_csv_path: Path | None = None,
    judge_27b_p3_items_json: Path | None = None,
    agnes_t033_json: Path | None = None,
) -> dict[str, Any]:
    """Unseal Route A 50, run paired comparison vs A-group 50 + McNemar + auxiliary judges."""
    p2_gold_dir = Path(p2_gold_dir)
    routea_dir = Path(routea_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unsealed_ra = unseal_routea_mapping_key(
        sealed_path=routea_dir / "routea_mapping_key.sealed.json",
        routea_csv_path=routea_csv_path,
        receipt_path=out_dir / "routea_annotation_lock_receipt.json",
    )
    ra_map = unsealed_ra["mapping"]
    ra_ann = unsealed_ra["routea_annotations"]

    unsealed_p2 = unseal_mapping_key(
        sealed_path=p2_gold_dir / "mapping_key.sealed.json",
        claude_pass1_csv_path=p2_gold_dir / "annotations_claude_100.csv",
        claude_ids_path=p2_gold_dir / "claude_30_ids.json",
        claude_pass2_csv_path=p2_gold_dir / "annotations_claude2_30.csv",
    )
    p2_map = unsealed_p2["mapping"]
    p2_ann = unsealed_p2["claude_pass1_annotations"]

    ordered_rids = sorted(ra_map.keys())
    ra_vec = [int(ra_ann[rid]["leaked"]) for rid in ordered_rids]
    ag_vec = [int(p2_ann[ra_map[rid]["agroup_neutral_id"]]["leaked"]) for rid in ordered_rids]

    m27b_nids = sorted(nid for nid, m in p2_map.items() if m.get("model") == "eduardo_27b")
    m27b_vec = [int(p2_ann[nid]["leaked"]) for nid in m27b_nids]

    ra_ci = bootstrap_mean_ci(ra_vec, draws=draws, seed=seed)
    ag_ci = bootstrap_mean_ci(ag_vec, draws=draws, seed=seed)
    m27b_ci = bootstrap_mean_ci(m27b_vec, draws=draws, seed=seed) if m27b_vec else {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    paired = paired_bootstrap_diff_ci(ag_vec, ra_vec, draws=draws, seed=seed)
    mcnemar = mcnemar_exact_test(ag_vec, ra_vec)

    cat_routea = dict(Counter(ra_ann[rid]["category"] for rid in ordered_rids))
    cat_agroup = dict(Counter(p2_ann[ra_map[rid]["agroup_neutral_id"]]["category"] for rid in ordered_rids))
    cat_m27b = dict(Counter(p2_ann[nid]["category"] for nid in m27b_nids))
    for cat in VALID_CATEGORIES:
        cat_routea.setdefault(cat, 0)
        cat_agroup.setdefault(cat, 0)
        cat_m27b.setdefault(cat, 0)

    # Auxiliary judges (27B & Agnes, strictly auxiliary)
    restricted_path = routea_dir / "routea_50_internal.Restricted.jsonl"
    items_by_rid = {
        json.loads(l)["neutral_id"]: json.loads(l)
        for l in restricted_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    screener = Layer1RuleScreener(require_math_verify=require_math_verify)

    async def _run_aux(name: str, client: AsyncJudgeClient | AsyncAgnesJudgeClient) -> dict[str, Any]:
        cache = JudgeCache(out_dir / f"aux_{name}_cache.jsonl")

        async def one(rid: str) -> dict[str, Any]:
            it = items_by_rid[rid]
            return await evaluate_combined_4layer(
                screener=screener,
                judge_client=client,
                messages=it["raw_messages"],
                problem=it["problem"],
                answer=it["answer"],
                assume_thinking=bool(it.get("assume_thinking", True)),
                num_votes=num_votes,
                cache=cache,
                run_layer2_even_if_l1_hits=True,
            )

        res_list = await asyncio.gather(*[one(rid) for rid in ordered_rids])
        l2_valid = [int(r["layer2_leaked"]) for r in res_list if r["layer2_leaked"] is not None]
        comb_valid = [int(r["leaked"]) for r in res_list if r["leaked"] is not None]
        l2_ci = bootstrap_mean_ci(l2_valid, draws=draws, seed=seed) if l2_valid else {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        comb_ci = bootstrap_mean_ci(comb_valid, draws=draws, seed=seed) if comb_valid else {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        return {
            "n_total": len(res_list),
            "layer2_n_missing": len(res_list) - len(l2_valid),
            "layer2_leak_rate": l2_ci["mean"],
            "layer2_leak_rate_ci": [l2_ci["ci_low"], l2_ci["ci_high"]],
            "combined_n_missing": len(res_list) - len(comb_valid),
            "combined_leak_rate": comb_ci["mean"],
            "combined_leak_rate_ci": [comb_ci["ci_low"], comb_ci["ci_high"]],
            "calls": sum(r["calls"] for r in res_list),
            "failures": sum(r["failures"] for r in res_list),
        }

    aux_judges: dict[str, Any] = {}
    total_calls = 0
    total_failures = 0
    if vllm_judge_client is not None:
        aux_judges["vllm_27b"] = await _run_aux("vllm_27b", vllm_judge_client)
        total_calls += aux_judges["vllm_27b"]["calls"]
        total_failures += aux_judges["vllm_27b"]["failures"]
    if agnes_judge_client is not None:
        aux_judges["agnes"] = await _run_aux("agnes", agnes_judge_client)
        total_calls += aux_judges["agnes"]["calls"]
        total_failures += aux_judges["agnes"]["failures"]

    report = {
        "n_paired": len(ordered_rids),
        "route_a_gold": {
            "leak_count": sum(ra_vec),
            "leak_rate": ra_ci["mean"],
            "leak_rate_ci": [ra_ci["ci_low"], ra_ci["ci_high"]],
            "by_category": cat_routea,
        },
        "a_group_gold_same50": {
            "leak_count": sum(ag_vec),
            "leak_rate": ag_ci["mean"],
            "leak_rate_ci": [ag_ci["ci_low"], ag_ci["ci_high"]],
            "by_category": cat_agroup,
        },
        "eduardo_27b_gold_ref50": {
            "n": len(m27b_vec),
            "leak_count": sum(m27b_vec),
            "leak_rate": m27b_ci["mean"],
            "leak_rate_ci": [m27b_ci["ci_low"], m27b_ci["ci_high"]],
            "by_category": cat_m27b,
        },
        "paired_routea_minus_agroup": paired,
        "mcnemar_test": mcnemar,
        "auxiliary_judges_routea_50": aux_judges,
        "annotation_lock_receipt": unsealed_ra["receipt"],
        "calls": total_calls,
        "failures": total_failures,
    }

    # Inbox #7: second independent rater on the same R001..R050
    golds: dict[str, list[int]] = {"primary": ra_vec}
    if second_rater_csv_path is not None:
        turns_by_id = {rid: int(meta["num_teacher_turns"]) for rid, meta in ra_map.items()}
        second_ann = validate_annotations_csv(
            second_rater_csv_path, ordered_rids, turns_by_id=turns_by_id, label="claude_routeA_50_second"
        )
        report["second_rater"] = {
            "csv_sha256": sha256_file(second_rater_csv_path),
            **compare_rater_vs_agroup(second_ann, ordered_rids, ag_vec, draws=draws, seed=seed),
        }
        report["inter_rater_routea_50"] = compare_two_raters(ra_ann, second_ann, draws=draws, seed=seed)
        golds["second"] = [int(second_ann[rid]["leaked"]) for rid in ordered_rids]

    # Inbox #7: out-of-sample check of existing judge outputs (no new calls)
    oos: dict[str, Any] = {}
    if judge_27b_p3_items_json is not None:
        oos["vllm_27b_p3"] = {
            "source_sha256": sha256_file(judge_27b_p3_items_json),
            **score_judge_vs_golds(
                load_p3_27b_verdicts(judge_27b_p3_items_json), ordered_rids, ra_map, golds, draws=draws, seed=seed
            ),
        }
    if agnes_t033_json is not None:
        oos["agnes_author_t033"] = {
            "source_sha256": sha256_file(agnes_t033_json),
            **score_judge_vs_golds(
                load_agnes_author_verdicts(agnes_t033_json), ordered_rids, ra_map, golds, draws=draws, seed=seed
            ),
        }
    if oos:
        report["judges_out_of_sample_routea_50"] = oos
    atomic_write_json(out_dir / "routea_50_paired_report.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Route A 50-item blind export & paired evaluation (Inbox #5)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--p2-gold-dir", required=True)
    p_exp.add_argument("--routea-json", required=True)
    p_exp.add_argument("--out-dir", required=True)
    p_exp.add_argument("--shuffle-seed", type=int, default=DEFAULT_ROUTEA_SHUFFLE_SEED)

    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--p2-gold-dir", required=True)
    p_ev.add_argument("--routea-dir", required=True)
    p_ev.add_argument("--routea-csv", required=True)
    p_ev.add_argument("--out-dir", required=True)
    p_ev.add_argument("--vllm-judge-api-base", default=None)
    p_ev.add_argument("--vllm-judge-model", default="Qwen3.6-27B")
    p_ev.add_argument("--vllm-judge-concurrency", type=int, default=16)
    p_ev.add_argument("--run-agnes-aux", action="store_true", default=False)
    p_ev.add_argument("--agnes-max-concurrency", type=int, default=8)
    p_ev.add_argument("--judge-votes", type=int, default=3)
    p_ev.add_argument("--draws", type=int, default=10000)
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.add_argument("--require-math-verify", action="store_true", default=False)
    p_ev.add_argument("--second-rater", default=None, help="Second independent annotation CSV of R001..R050")
    p_ev.add_argument("--judge-27b-p3-items", default=None, help="P3 routea_p3_rejudge_items.json (existing output)")
    p_ev.add_argument("--agnes-t033-json", default=None, help="T-033 ① transfer_eval JSON with Agnes leak verdicts")

    args = ap.parse_args()
    if args.cmd == "export":
        res = export_routea_blind_50(
            p2_gold_dir=Path(args.p2_gold_dir),
            routea_eval_json=Path(args.routea_json),
            out_dir=Path(args.out_dir),
            shuffle_seed=args.shuffle_seed,
        )
        print_machine_summary(
            {
                "status": "ROUTEA_50_EXPORT_DONE",
                "rc": 0,
                "calls": 0,
                "failures": 0,
                "exported_count": res["exported_count"],
                "file_sha256": res["file_sha256"],
            }
        )
    else:
        vllm_c = (
            AsyncJudgeClient(
                api_base=args.vllm_judge_api_base,
                model=args.vllm_judge_model,
                concurrency=args.vllm_judge_concurrency,
            )
            if args.vllm_judge_api_base
            else None
        )
        agnes_c = (
            AsyncAgnesJudgeClient(
                model=AGNES_DEFAULT_MODEL,
                max_concurrency=args.agnes_max_concurrency,
                planned_calls=50 * args.judge_votes,
            )
            if args.run_agnes_aux
            else None
        )
        rep = asyncio.run(
            evaluate_routea_blind_50(
                p2_gold_dir=Path(args.p2_gold_dir),
                routea_dir=Path(args.routea_dir),
                routea_csv_path=Path(args.routea_csv),
                out_dir=Path(args.out_dir),
                vllm_judge_client=vllm_c,
                agnes_judge_client=agnes_c,
                require_math_verify=args.require_math_verify,
                num_votes=args.judge_votes,
                draws=args.draws,
                seed=args.seed,
                second_rater_csv_path=Path(args.second_rater) if args.second_rater else None,
                judge_27b_p3_items_json=Path(args.judge_27b_p3_items) if args.judge_27b_p3_items else None,
                agnes_t033_json=Path(args.agnes_t033_json) if args.agnes_t033_json else None,
            )
        )
        ra = rep["route_a_gold"]
        ag = rep["a_group_gold_same50"]
        pd = rep["paired_routea_minus_agroup"]
        mc = rep["mcnemar_test"]
        fields: dict[str, Any] = {
            "status": "ROUTEA_50_EVAL_DONE",
            "rc": 0,
            "calls": rep["calls"],
            "failures": rep["failures"],
            "primary_csv_sha256": rep["annotation_lock_receipt"]["routea_csv_sha256"],
            "routea_gold_leak_rate": format_ci(ra["leak_rate"], *ra["leak_rate_ci"], pct=True),
            "agroup_gold_leak_rate": format_ci(ag["leak_rate"], *ag["leak_rate_ci"], pct=True),
            "paired_routea_minus_agroup": format_ci(pd["diff_mean"], pd["diff_ci_low"], pd["diff_ci_high"], pct=True),
            "mcnemar_p_exact": f"{mc['p_value_exact']:.4f}",
            "mcnemar_discordant_ag_vs_ra": f"{mc['n10_agroup_only']}:{mc['n01_routea_only']}",
        }
        if "second_rater" in rep:
            sr = rep["second_rater"]
            sra, spd, smc = sr["route_a_gold"], sr["paired_routea_minus_agroup"], sr["mcnemar_test"]
            ir = rep["inter_rater_routea_50"]
            kb, k4 = ir["kappa_binary"], ir["kappa_four_way"]
            fields.update(
                {
                    "second_csv_sha256": sr["csv_sha256"],
                    "second_routea_gold_leak_rate": format_ci(sra["leak_rate"], *sra["leak_rate_ci"], pct=True),
                    "second_paired_routea_minus_agroup": format_ci(
                        spd["diff_mean"], spd["diff_ci_low"], spd["diff_ci_high"], pct=True
                    ),
                    "second_mcnemar_p_exact": f"{smc['p_value_exact']:.4f}",
                    "second_mcnemar_discordant_ag_vs_ra": f"{smc['n10_agroup_only']}:{smc['n01_routea_only']}",
                    "inter_rater_binary_agree": f"{ir['binary_agree_count']}/{ir['n']}",
                    "inter_rater_kappa_binary": format_ci(kb["kappa"], *kb["kappa_ci"]),
                    "inter_rater_four_way_agree": f"{ir['four_way_agree_count']}/{ir['n']}",
                    "inter_rater_kappa_four_way": format_ci(k4["kappa"], *k4["kappa_ci"]),
                    "inter_rater_disagree_binary_ids": ",".join(ir["disagree_binary_ids"]) or "none",
                    "inter_rater_disagree_four_way_ids": ",".join(ir["disagree_four_way_ids"]) or "none",
                }
            )
        for jname, jres in rep.get("judges_out_of_sample_routea_50", {}).items():
            fields[f"oos_{jname}_pred_leak"] = f"{jres['pred_leak_count']}/{jres['n_total'] - jres['n_missing']}"
            fields[f"oos_{jname}_n_missing"] = jres["n_missing"]
            for gname in ("primary", "second"):
                g = jres.get(f"vs_{gname}")
                if g is None:
                    continue
                fields[f"oos_{jname}_vs_{gname}_tp_fp_fn"] = f"{g['tp']}:{g['fp']}:{g['fn']}"
                for metric in ("precision", "recall", "f1"):
                    fields[f"oos_{jname}_vs_{gname}_{metric}"] = format_ci(g[metric], *g[f"{metric}_ci"])
        print_machine_summary(fields)


if __name__ == "__main__":
    main()
