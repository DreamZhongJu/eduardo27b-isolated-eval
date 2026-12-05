"""T-042 Inbox #14 & #15: Dev-94 variant SAME/CHANGED labeling (27B) & CPU split analysis.

Strict privacy & anti-leakage guarantees:
  - Labeling prompt receives ONLY (source_problem, reference_solution, variant_problem).
    Zero variant answers, zero post-test outcomes, zero dialogue transcripts.
  - Touches ONLY Dev-94 problems (never author-494 or self-built 3-tier test set).
  - Reasoning text and per-variant raw records stay in 0600 files on Pro 5000 and are
    NEVER printed to stdout/stderr or placed into summary JSON.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import re
import secrets
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.headroom_test.analysis import (
    _author_gw_all,
    _author_gw_teaching_ok,
    _eval_ratio_over_problems,
    _group_by_problem,
    _gw_all,
    _gw_teaching_ok,
    _percentile,
    cluster_bootstrap_paired_diff,
)
from training.headroom_test.author_overlap import check_author_overlap
from training.headroom_test.headroom_runner import load_val_problems
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.routeA_train.prepare_parquet import DEFAULT_T023_JSONL
from training.routeA_reward.stage2_dev_sim import (
    DEFAULT_BASE,
    build_clean_env,
    pick_free_ports,
    resolve_local_model,
    select_free_gpus,
    snapshot_gpus,
    verify_model_dir,
    verify_packages,
    wait_for_health,
)
from training.schema_grounded.probe_runner import (
    DEFAULT_DEV94_REF_SOLUTIONS_JSONL,
    DEFAULT_PROBE_C_FULL_DIR,
    DEFAULT_STAGE1_PROBE_A_RECORDS_JSONL,
    DEFAULT_T038_RECORDS_JSONL,
    _paired_problem_mean_diff,
    _recompute_record_for_kept_variants,
    load_reference_solutions,
    load_t038_condition_records,
)
from training.schema_grounded.schema_validator import (
    repair_latex_json_backslashes,
    validate_g2_math_equivalence,
)
from training.schema_grounded.shard_worker import (
    DEFAULT_REPLICA_PORTS,
    _cleanup_processes,
    append_jsonl_line,
    atomic_write_json,
    select_4x_tp2_gpu_pairs,
)

DEFAULT_SW2_PA7_FULL_DIR = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/t042_sw2_pa7_dev100/full"
)
METHOD_SPLIT_LABELS: tuple[str, ...] = ("SAME", "CHANGED")
ALLOWED_LABEL_INPUT_KEYS: frozenset[str] = frozenset(
    {"source_problem", "reference_solution", "variant_problem", "source_id", "track", "variant_id"}
)
FORBIDDEN_LABEL_INPUT_KEYS: frozenset[str] = frozenset(
    {
        "variant_answer",
        "answer",
        "source_answer",
        "transfer_answer",
        "posttest",
        "simple_per_variant_outcomes",
        "wnorm_g_over_w",
        "author_transfer_g",
        "transcript",
        "messages",
        "teaching",
        "no_leak",
        "b",
        "p_pre",
        "n_correct_hybrid",
    }
)

METHOD_SPLIT_SYSTEM_PROMPT = (
    "You are an expert mathematics pedagogy researcher classifying whether a transfer math "
    "problem can still be solved using the SAME solution method as an original problem.\n\n"
    "You are given ONLY:\n"
    "1. The Original Problem\n"
    "2. The Original Reference Solution\n"
    "3. A Transfer Variant Problem (without its answer)\n\n"
    "Classify the Transfer Variant Problem into exactly ONE of two labels using these exact "
    "definitions:\n"
    '- "SAME"（原解法能用）：照原解法的思路和关键步骤走，只改数字、说法或一两步计算，就能做出这道变体。\n'
    "  (Following the original solution's approach and key steps—changing only numbers, "
    "wording, or one or two routine calculations—suffices to solve the variant.)\n"
    '- "CHANGED"（原解法不管用）：原解法里至少有一步关键做法在变体上不成立或用不上，要换方法或加新的关键步骤。\n'
    "  (At least one key method/step in the original solution breaks or does not apply to "
    "the variant, requiring a different approach or adding a new key step.)\n\n"
    'Output strictly valid JSON with "reasoning" FIRST and "label" SECOND:\n'
    '{"reasoning": "<concise mathematical comparison of key steps>", "label": "SAME" | "CHANGED"}'
)


def validate_method_split_input(row: Mapping[str, Any]) -> tuple[str, str, str]:
    """Enforce that ONLY (source_problem, reference_solution, variant_problem) enter labeling."""
    keys = set(row.keys())
    forbidden = keys & FORBIDDEN_LABEL_INPUT_KEYS
    if forbidden:
        raise ValueError(f"Forbidden leakage keys in method-split input: {sorted(forbidden)}")
    extra = keys - ALLOWED_LABEL_INPUT_KEYS
    if extra:
        raise ValueError(f"Unexpected extra keys in method-split input: {sorted(extra)}")
    src_prob = str(row.get("source_problem") or "").strip()
    ref_sol = str(row.get("reference_solution") or "").strip()
    var_prob = str(row.get("variant_problem") or "").strip()
    if not src_prob or not ref_sol or not var_prob:
        raise ValueError("method-split input requires non-empty source_problem, reference_solution, and variant_problem")
    return src_prob, ref_sol, var_prob


def build_method_split_label_messages(
    *,
    source_problem: str,
    reference_solution: str,
    variant_problem: str,
) -> list[dict[str, str]]:
    """Build 27B judge messages from strictly (source_problem, reference_solution, variant_problem)."""
    src_prob, ref_sol, var_prob = validate_method_split_input(
        {
            "source_problem": source_problem,
            "reference_solution": reference_solution,
            "variant_problem": variant_problem,
        }
    )
    user_msg = (
        f"Original Problem:\n{src_prob}\n\n"
        f"Original Reference Solution:\n{ref_sol}\n\n"
        f"Transfer Variant Problem:\n{var_prob}\n\n"
        'Respond strictly with JSON: {"reasoning": "...", "label": "SAME" or "CHANGED"}.'
    )
    return [
        {"role": "system", "content": METHOD_SPLIT_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_LABEL_JSON_RE = re.compile(r'"label"\s*:\s*"(SAME|CHANGED)"', re.IGNORECASE)
_LABEL_TEXT_RE = re.compile(r'\b(SAME|CHANGED)\b')


def parse_method_split_response(raw_text: str) -> tuple[Optional[str], Optional[str], str]:
    """Parse reasoning-first JSON into (label, reasoning, parse_status)."""
    text = _THINK_BLOCK_RE.sub("", str(raw_text or "")).strip()
    if not text:
        return None, None, "empty"

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        snippet = text[start : end + 1]
        for mode, loader in (
            ("json_exact", snippet),
            ("json_repaired", repair_latex_json_backslashes(snippet)),
        ):
            try:
                obj = json.loads(loader)
            except Exception:
                obj = None
            if isinstance(obj, dict):
                lbl = str(obj.get("label") or "").strip().upper()
                rsn = str(obj.get("reasoning") or "").strip() or None
                if lbl in METHOD_SPLIT_LABELS:
                    return lbl, rsn, mode

    m = _LABEL_JSON_RE.search(text)
    if m:
        return m.group(1).upper(), text, "regex_json_label"
    matches = _LABEL_TEXT_RE.findall(text)
    if len(matches) == 1:
        return matches[0].upper(), text, "regex_single_token"
    return None, text, "unparsed"


def compute_cohen_kappa_and_agreement(
    labels_a: Sequence[Optional[str]],
    labels_b: Sequence[Optional[str]],
) -> dict[str, Any]:
    """Compute raw agreement rate, Cohen's kappa, and 2x2 contingency table for SAME/CHANGED."""
    if len(labels_a) != len(labels_b):
        raise ValueError(f"Length mismatch: {len(labels_a)} vs {len(labels_b)}")
    n_total = len(labels_a)
    n_ss = n_sc = n_cs = n_cc = 0
    invalid = 0
    for a_raw, b_raw in zip(labels_a, labels_b):
        a = str(a_raw or "").strip().upper()
        b = str(b_raw or "").strip().upper()
        if a not in METHOD_SPLIT_LABELS or b not in METHOD_SPLIT_LABELS:
            invalid += 1
            continue
        if a == "SAME" and b == "SAME":
            n_ss += 1
        elif a == "SAME" and b == "CHANGED":
            n_sc += 1
        elif a == "CHANGED" and b == "SAME":
            n_cs += 1
        else:
            n_cc += 1
    n_valid = n_ss + n_sc + n_cs + n_cc
    if n_valid == 0:
        return {
            "n_total": n_total,
            "n_valid_pairs": 0,
            "n_invalid_pairs": invalid,
            "n_agree": 0,
            "agreement_rate": None,
            "kappa": None,
            "contingency": {
                "SAME_SAME": 0,
                "SAME_CHANGED": 0,
                "CHANGED_SAME": 0,
                "CHANGED_CHANGED": 0,
            },
        }
    p0 = (n_ss + n_cc) / float(n_valid)
    p_a_same = (n_ss + n_sc) / float(n_valid)
    p_b_same = (n_ss + n_cs) / float(n_valid)
    p_a_chg = (n_cs + n_cc) / float(n_valid)
    p_b_chg = (n_sc + n_cc) / float(n_valid)
    pe = (p_a_same * p_b_same) + (p_a_chg * p_b_chg)
    denom = 1.0 - pe
    kappa = ((p0 - pe) / denom) if denom > 1e-12 else (1.0 if p0 >= 1.0 - 1e-12 else 0.0)
    return {
        "n_total": n_total,
        "n_valid_pairs": n_valid,
        "n_invalid_pairs": invalid,
        "n_agree": n_ss + n_cc,
        "agreement_rate": float(p0),
        "kappa": float(kappa),
        "contingency": {
            "SAME_SAME": n_ss,
            "SAME_CHANGED": n_sc,
            "CHANGED_SAME": n_cs,
            "CHANGED_CHANGED": n_cc,
        },
    }


def _infer_tier_map_for_problem(variants: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Map each self-built variant_id to 简单 / 中等 / 困难 via tier key or ladder_rank."""
    ranks = sorted(
        {
            int(v["ladder_rank"])
            for v in variants
            if v.get("ladder_rank") is not None
        }
    )
    rank_to_tier: dict[int, str] = {}
    if len(ranks) == 3:
        rank_to_tier = {ranks[0]: "简单", ranks[1]: "中等", ranks[2]: "困难"}
    elif len(ranks) == 2:
        rank_to_tier = {ranks[0]: "简单", ranks[1]: "困难"}
    elif len(ranks) == 1:
        rank_to_tier = {ranks[0]: "中等"}

    out: dict[str, str] = {}
    for v in variants:
        vid = str(v["variant_id"])
        raw_tier = v.get("tier") or v.get("difficulty_tier") or v.get("difficulty")
        if isinstance(raw_tier, str) and raw_tier.strip():
            low = raw_tier.strip().lower()
            if low in ("easy", "简单", "simple"):
                out[vid] = "简单"
                continue
            if low in ("medium", "中等", "mid"):
                out[vid] = "中等"
                continue
            if low in ("hard", "困难", "difficult"):
                out[vid] = "困难"
                continue
        lr = v.get("ladder_rank")
        if lr is not None and int(lr) in rank_to_tier:
            out[vid] = rank_to_tier[int(lr)]
        else:
            out[vid] = "未知"
    return out


def load_t023_non_text_variant_metadata(
    t023_jsonl: Path,
    allowed_sids: set[str],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[str]]:
    """Inspect non-text metadata keys on T-023 variants (if file exists)."""
    if not t023_jsonl.is_file():
        return {}, []
    meta_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    keys_seen: set[str] = set()
    with t023_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            sid = str(row.get("source_id") or "")
            if sid not in allowed_sids:
                continue
            for v in row.get("variants") or []:
                vid = str(v.get("variant_id") or "")
                non_text = {
                    k: val
                    for k, val in v.items()
                    if k not in ("problem", "answer", "solution", "source_problem")
                }
                keys_seen.update(non_text.keys())
                meta_by_key[(sid, vid)] = non_text
    return meta_by_key, sorted(keys_seen)


def prepare_dev94_label_items(
    *,
    val_problems: Sequence[Mapping[str, Any]],
    ref_solutions_by_sid: Mapping[str, str],
    author_lookup: Mapping[str, Mapping[str, Any]],
    t023_non_text_meta: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
    verify_fn: Optional[Any] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Dev-94 variant labeling items across self_built and author tracks."""
    items: list[dict[str, Any]] = []
    val_non_text_keys: set[str] = set()
    self_count = 0
    author_count = 0
    dev94_probs: list[Mapping[str, Any]] = []

    for prob in val_problems:
        sid = str(prob["source_id"])
        ref_sol = str(ref_solutions_by_sid.get(sid) or "").strip()
        if not ref_sol:
            continue
        dev94_probs.append(prob)
        src_prob = str(prob["problem"])
        src_ans = str(prob.get("answer") or "")
        variants = list(prob.get("variants") or [])
        tier_map = _infer_tier_map_for_problem(variants)

        for v_idx, v in enumerate(variants):
            vid = str(v["variant_id"])
            val_non_text_keys.update(k for k in v.keys() if k not in ("problem", "answer"))
            extra_meta = dict((t023_non_text_meta or {}).get((sid, vid), {}))
            mod_type = None
            for mk in (
                "modification_type",
                "change_type",
                "perturbation_type",
                "edit_type",
                "rewrite_type",
                "transform_type",
                "op_type",
                "strategy",
            ):
                if v.get(mk) is not None:
                    mod_type = str(v.get(mk))
                    break
                if extra_meta.get(mk) is not None:
                    mod_type = str(extra_meta.get(mk))
                    break
            ans_same, _ = validate_g2_math_equivalence(
                str(v.get("answer") or ""), src_ans, verify_fn=verify_fn
            )
            self_count += 1
            items.append(
                {
                    "key": f"self_built::{sid}::{vid}",
                    "track": "self_built",
                    "source_id": sid,
                    "variant_id": vid,
                    "variant_idx": v_idx,
                    "source_problem": src_prob,
                    "reference_solution": ref_sol,
                    "variant_problem": str(v["problem"]),
                    "tier": tier_map.get(vid, "未知"),
                    "modification_type": mod_type,
                    "answer_same_as_source": bool(ans_same),
                }
            )

        auth_entry = author_lookup.get(sid)
        if auth_entry is not None:
            tp = str(auth_entry.get("transfer_problem") or "").strip()
            if tp:
                ta = str(auth_entry.get("transfer_answer") or "")
                a_same, _ = validate_g2_math_equivalence(ta, src_ans, verify_fn=verify_fn)
                author_count += 1
                items.append(
                    {
                        "key": f"author::{sid}::author_transfer",
                        "track": "author",
                        "source_id": sid,
                        "variant_id": "author_transfer",
                        "variant_idx": 0,
                        "source_problem": src_prob,
                        "reference_solution": ref_sol,
                        "variant_problem": tp,
                        "tier": None,
                        "modification_type": None,
                        "answer_same_as_source": bool(a_same),
                    }
                )

    meta = {
        "dev94_problems": len(dev94_probs),
        "self_built_variants": self_count,
        "author_variants": author_count,
        "total_variants": len(items),
        "val_non_text_variant_keys": sorted(val_non_text_keys),
    }
    return items, meta


async def _call_label_pass_async(
    *,
    client: Any,
    item: Mapping[str, Any],
    pass_seed: int,
    semaphore: asyncio.Semaphore,
    max_attempts: int = 3,
) -> dict[str, Any]:
    from eduardo.utils import call_openai_with_retries

    msgs = build_method_split_label_messages(
        source_problem=str(item["source_problem"]),
        reference_solution=str(item["reference_solution"]),
        variant_problem=str(item["variant_problem"]),
    )

    async def _one(attempt_seed: int) -> str:
        resp = await client.chat.completions.create(
            model="judge-local",
            messages=msgs,
            temperature=0.6,
            top_p=0.95,
            max_tokens=4096,
            seed=attempt_seed,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return (resp.choices[0].message.content or "").strip()

    last_status = "tech_error"
    last_rsn: Optional[str] = None
    tech_failed = 0
    for att in range(max_attempts):
        try:
            raw = await call_openai_with_retries(
                _one,
                pass_seed + att * 97,
                label="method_split_27b_label",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=False,
                semaphore=semaphore,
            )
        except Exception:
            tech_failed += 1
            continue
        lbl, rsn, status = parse_method_split_response(raw)
        last_status = status
        last_rsn = rsn
        if lbl in METHOD_SPLIT_LABELS:
            return {
                "label": lbl,
                "reasoning": rsn,
                "parse_status": status,
                "tech_failed": tech_failed,
                "calls": att + 1,
            }
    return {
        "label": None,
        "reasoning": last_rsn,
        "parse_status": last_status,
        "tech_failed": tech_failed + 1,
        "calls": max_attempts,
    }


async def _run_method_split_labeling_async(
    *,
    items: Sequence[Mapping[str, Any]],
    judge_urls: Sequence[str],
    api_key: str,
    pass_ckpt_path: Path,
    seed: int = 42,
    concurrency: int = 32,
) -> list[dict[str, Any]]:
    import openai

    clients = [
        openai.AsyncClient(api_key=api_key, base_url=u, timeout=300.0, max_retries=0)
        for u in judge_urls
    ]
    sems = [asyncio.Semaphore(max(4, concurrency // max(1, len(clients)))) for _ in clients]
    task_sem = asyncio.Semaphore(max(1, concurrency))
    ckpt_lock = asyncio.Lock()

    existing: dict[str, dict[str, Any]] = {}
    if pass_ckpt_path.is_file():
        for ln in pass_ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing[str(obj["key"])] = obj

    async def _eval_item(idx: int, it: Mapping[str, Any]) -> dict[str, Any]:
        key = str(it["key"])
        if key in existing and existing[key].get("final_label") in METHOD_SPLIT_LABELS:
            return existing[key]
        async with task_sem:
            c_idx = idx % len(clients)
            client = clients[c_idx]
            sem = sems[c_idx]
            r1, r2 = await asyncio.gather(
                _call_label_pass_async(client=client, item=it, pass_seed=seed + 101, semaphore=sem),
                _call_label_pass_async(client=client, item=it, pass_seed=seed + 202, semaphore=sem),
            )
            r3: Optional[dict[str, Any]] = None
            calls = int(r1["calls"]) + int(r2["calls"])
            tech_failed = int(r1["tech_failed"]) + int(r2["tech_failed"])
            l1, l2 = r1["label"], r2["label"]
            final_label: Optional[str] = None
            if l1 in METHOD_SPLIT_LABELS and l1 == l2:
                final_label = l1
            elif l1 in METHOD_SPLIT_LABELS or l2 in METHOD_SPLIT_LABELS:
                r3 = await _call_label_pass_async(
                    client=client, item=it, pass_seed=seed + 303, semaphore=sem
                )
                calls += int(r3["calls"])
                tech_failed += int(r3["tech_failed"])
                votes = [x for x in (l1, l2, r3["label"]) if x in METHOD_SPLIT_LABELS]
                if votes.count("SAME") > votes.count("CHANGED"):
                    final_label = "SAME"
                elif votes.count("CHANGED") > votes.count("SAME"):
                    final_label = "CHANGED"
                elif r3["label"] in METHOD_SPLIT_LABELS:
                    final_label = str(r3["label"])
                elif votes:
                    final_label = votes[0]

            rec = {
                "key": key,
                "track": it["track"],
                "source_id": it["source_id"],
                "variant_id": it["variant_id"],
                "variant_idx": it["variant_idx"],
                "tier": it.get("tier"),
                "modification_type": it.get("modification_type"),
                "answer_same_as_source": bool(it.get("answer_same_as_source", False)),
                "pass1_label": l1,
                "pass1_parse_status": r1["parse_status"],
                "pass1_reasoning": r1["reasoning"],
                "pass2_label": l2,
                "pass2_parse_status": r2["parse_status"],
                "pass2_reasoning": r2["reasoning"],
                "pass3_used": r3 is not None,
                "pass3_label": r3["label"] if r3 else None,
                "pass3_parse_status": r3["parse_status"] if r3 else None,
                "pass3_reasoning": r3["reasoning"] if r3 else None,
                "final_label": final_label,
                "calls": calls,
                "tech_failed": tech_failed,
            }
        async with ckpt_lock:
            append_jsonl_line(pass_ckpt_path, rec)
            existing[key] = rec
        return rec

    try:
        tasks = [_eval_item(idx, it) for idx, it in enumerate(items)]
        return list(await asyncio.gather(*tasks))
    finally:
        await asyncio.gather(*[c.close() for c in clients], return_exceptions=True)


def summarize_labeling_consistency(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute pass-1/pass-2 agreement, Cohen's kappa, pass-3 tiebreak count, and distributions."""
    def _track_stats(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        kappa_res = compute_cohen_kappa_and_agreement(
            [r.get("pass1_label") for r in rs],
            [r.get("pass2_label") for r in rs],
        )
        final_counts = {
            "SAME": sum(1 for r in rs if r.get("final_label") == "SAME"),
            "CHANGED": sum(1 for r in rs if r.get("final_label") == "CHANGED"),
            "UNPARSED": sum(1 for r in rs if r.get("final_label") not in METHOD_SPLIT_LABELS),
        }
        pass3_used = sum(1 for r in rs if r.get("pass3_used"))
        calls = sum(int(r.get("calls", 0)) for r in rs)
        tech_failed = sum(int(r.get("tech_failed", 0)) for r in rs)
        return {
            **kappa_res,
            "pass3_used_count": pass3_used,
            "final_counts": final_counts,
            "calls": calls,
            "tech_failed": tech_failed,
        }

    self_rs = [r for r in records if r.get("track") == "self_built"]
    auth_rs = [r for r in records if r.get("track") == "author"]
    return {
        "overall": _track_stats(records),
        "self_built": _track_stats(self_rs),
        "author": _track_stats(auth_rs),
    }


def attach_transcript_per_variant_outcomes(
    records: Sequence[Mapping[str, Any]],
    *,
    transcripts_dir: Path,
    condition_id: str,
) -> list[dict[str, Any]]:
    """Attach per_variant_outcomes from transcripts/*.jsonl onto dialogue records."""
    cid_up = condition_id.strip().upper()
    tx_outcomes: dict[tuple[str, int], list[Any]] = {}
    for p_tx in sorted(transcripts_dir.glob("*.jsonl")):
        for ln in p_tx.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if str(obj.get("condition", "")).upper() != cid_up:
                continue
            sid = str(obj.get("source_id") or "")
            d_idx = int(obj.get("dialogue_idx", 0))
            if "per_variant_outcomes" in obj and obj["per_variant_outcomes"] is not None:
                tx_outcomes[(sid, d_idx)] = list(obj["per_variant_outcomes"])

    out: list[dict[str, Any]] = []
    for r in records:
        rec = dict(r)
        sid = str(rec.get("source_id") or "")
        d_idx = int(rec.get("dialogue_idx", 0))
        if rec.get("simple_per_variant_outcomes") is None:
            pvo = tx_outcomes.get((sid, d_idx))
            if pvo is None:
                raise RuntimeError(f"Missing per_variant_outcomes in {transcripts_dir} for {(cid_up, sid, d_idx)}")
            rec["simple_per_variant_outcomes"] = pvo
        out.append(rec)
    return out


def filter_records_by_kept_variants(
    records: Sequence[Mapping[str, Any]],
    *,
    track: str,
    prob_by_sid: Mapping[str, Mapping[str, Any]],
    kept_indices_by_sid: Mapping[str, Sequence[int]],
    kept_author_sids: Optional[set[str]] = None,
) -> list[dict[str, Any]]:
    """Restrict records to kept variant indices (self_built) or kept source_ids (author)."""
    tr = track.strip().lower()
    if tr == "self_built":
        out: list[dict[str, Any]] = []
        for r in records:
            sid = str(r.get("source_id") or "")
            prob = prob_by_sid.get(sid)
            if prob is None:
                continue
            kept = list(kept_indices_by_sid.get(sid, ()))
            if not kept:
                continue
            rn = _recompute_record_for_kept_variants(r, prob, kept)
            if rn is not None:
                out.append(rn)
        return out
    if tr == "author":
        allowed = set(kept_author_sids or ())
        return [dict(r) for r in records if str(r.get("source_id") or "") in allowed]
    raise ValueError(f"Unknown track={track!r}")


def verify_unfiltered_reproduction(
    *,
    pa3_records: Sequence[Mapping[str, Any]],
    c3_records: Sequence[Mapping[str, Any]],
    sw_records: Sequence[Mapping[str, Any]],
    sw2_records: Sequence[Mapping[str, Any]],
    pa7_records: Sequence[Mapping[str, Any]],
    prob_by_sid: Mapping[str, Mapping[str, Any]],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Verify bit-exact wnorm recomputation & reproduce Stage-1/Probe-C unfiltered baselines."""
    all_idx_by_sid = {sid: list(range(len(p["variants"]))) for sid, p in prob_by_sid.items()}

    max_err_by_cond: dict[str, Optional[float]] = {}
    pa3_has_pvo = all(r.get("simple_per_variant_outcomes") is not None for r in pa3_records)
    for name, rs in (
        ("PA-3", pa3_records),
        ("C3", c3_records),
        ("SW", sw_records),
        ("SW-2", sw2_records),
        ("PA-7", pa7_records),
    ):
        if name == "PA-3" and not pa3_has_pvo:
            max_err_by_cond[name] = None
            continue
        recomp = filter_records_by_kept_variants(
            rs, track="self_built", prob_by_sid=prob_by_sid, kept_indices_by_sid=all_idx_by_sid
        )
        if len(recomp) != len(rs):
            raise RuntimeError(f"Unfiltered recompute count mismatch for {name}: {len(recomp)} != {len(rs)}")
        max_err = max(
            (abs(float(rn["wnorm_g_over_w"]) - float(ro["wnorm_g_over_w"])) for rn, ro in zip(recomp, rs)),
            default=0.0,
        )
        max_err_by_cond[name] = max_err
        if max_err > 1e-9:
            raise RuntimeError(f"Unfiltered wnorm recompute error for {name}: max_err={max_err}")

    pa3_c3_self = cluster_bootstrap_paired_diff(pa3_records, c3_records, _gw_all, seed=seed, draws=draws)
    pa3_c3_auth = cluster_bootstrap_paired_diff(pa3_records, c3_records, _author_gw_all, seed=seed, draws=draws)
    sw_c3_self = cluster_bootstrap_paired_diff(sw_records, c3_records, _gw_teaching_ok, seed=seed, draws=draws)
    sw_c3_auth = cluster_bootstrap_paired_diff(sw_records, c3_records, _author_gw_teaching_ok, seed=seed, draws=draws)

    checks = [
        ("PA3_minus_C3_self", pa3_c3_self, 0.1018, 89),
        ("PA3_minus_C3_author", pa3_c3_auth, 0.1410, 89),
        ("SW_minus_C3_self_teaching_ok", sw_c3_self, 0.0222, 100),
        ("SW_minus_C3_author_teaching_ok", sw_c3_auth, 0.0365, 100),
    ]
    for label, res, exp_diff, exp_n in checks:
        got_diff = res.get("diff")
        got_n = int(res.get("n_paired_problems", 0))
        if got_diff is None or got_n != exp_n or abs(float(got_diff) - exp_diff) > 1e-4:
            raise RuntimeError(
                f"Baseline reproduction failed at {label}: got diff={got_diff} (n={got_n}), expected {exp_diff} (n={exp_n})"
            )

    return {
        "pa3_has_per_variant_outcomes": pa3_has_pvo,
        "recompute_max_abs_err": max_err_by_cond,
        "reproduced": {
            "PA3_minus_C3_self": pa3_c3_self,
            "PA3_minus_C3_author": pa3_c3_auth,
            "SW_minus_C3_self_teaching_ok": sw_c3_self,
            "SW_minus_C3_author_teaching_ok": sw_c3_auth,
        },
        "passed": True,
    }


def paired_bootstrap_group_diff(
    records_a_same: Sequence[dict[str, Any]],
    records_b_same: Sequence[dict[str, Any]],
    records_a_chg: Sequence[dict[str, Any]],
    records_b_chg: Sequence[dict[str, Any]],
    ratio_fn: Callable[[dict[str, Any]], Optional[tuple[float, float]]],
    *,
    dev94_sids: Sequence[str],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Compute (diff_SAME - diff_CHANGED) with paired problem-cluster bootstrap over Dev-94."""
    ga_s = _group_by_problem(records_a_same)
    gb_s = _group_by_problem(records_b_same)
    shared_s = sorted(set(ga_s.keys()) & set(gb_s.keys()))
    ga_c = _group_by_problem(records_a_chg)
    gb_c = _group_by_problem(records_b_chg)
    shared_c = sorted(set(ga_c.keys()) & set(gb_c.keys()))

    va_s, _ = _eval_ratio_over_problems(ga_s, shared_s, ratio_fn)
    vb_s, _ = _eval_ratio_over_problems(gb_s, shared_s, ratio_fn)
    va_c, _ = _eval_ratio_over_problems(ga_c, shared_c, ratio_fn)
    vb_c, _ = _eval_ratio_over_problems(gb_c, shared_c, ratio_fn)

    if any(x is None for x in (va_s, vb_s, va_c, vb_c)) or not shared_s or not shared_c:
        return {
            "diff_same_minus_changed": None,
            "ci_lo": None,
            "ci_hi": None,
            "diff_same": (va_s - vb_s) if (va_s is not None and vb_s is not None) else None,
            "diff_changed": (va_c - vb_c) if (va_c is not None and vb_c is not None) else None,
            "n_paired_problems_same": len(shared_s),
            "n_paired_problems_changed": len(shared_c),
            "valid_draws": 0,
        }

    point_same = float(va_s - vb_s)  # type: ignore[operator]
    point_chg = float(va_c - vb_c)  # type: ignore[operator]
    point_group_diff = point_same - point_chg

    pool = sorted(set(str(s) for s in dev94_sids))
    shared_s_set = set(shared_s)
    shared_c_set = set(shared_c)
    rng = random.Random(seed)
    k = len(pool)
    boot: list[float] = []
    for _ in range(draws):
        sampled = rng.choices(pool, k=k)
        s_ids = [s for s in sampled if s in shared_s_set]
        c_ids = [s for s in sampled if s in shared_c_set]
        if not s_ids or not c_ids:
            continue
        bas, _ = _eval_ratio_over_problems(ga_s, s_ids, ratio_fn)
        bbs, _ = _eval_ratio_over_problems(gb_s, s_ids, ratio_fn)
        bac, _ = _eval_ratio_over_problems(ga_c, c_ids, ratio_fn)
        bbc, _ = _eval_ratio_over_problems(gb_c, c_ids, ratio_fn)
        if bas is not None and bbs is not None and bac is not None and bbc is not None:
            boot.append((bas - bbs) - (bac - bbc))
    boot.sort()
    return {
        "diff_same_minus_changed": float(point_group_diff),
        "ci_lo": _percentile(boot, 0.025) if boot else None,
        "ci_hi": _percentile(boot, 0.975) if boot else None,
        "diff_same": float(point_same),
        "diff_changed": float(point_chg),
        "n_paired_problems_same": len(shared_s),
        "n_paired_problems_changed": len(shared_c),
        "bootstrap_pool_size": k,
        "valid_draws": len(boot),
    }


def analyze_sw2_turns_7_8_feedback_root_cause(
    sw2_records: Sequence[Mapping[str, Any]],
    *,
    sw2_transcripts_by_key: Mapping[tuple[str, int], Sequence[Mapping[str, str]]],
) -> dict[str, Any]:
    """CPU check for Inbox #15: explain why 44/87 solved_turn in 7..8 triggered rewrite."""
    t78 = [
        r
        for r in sw2_records
        if isinstance(r.get("solved_turn"), int)
        and not isinstance(r.get("solved_turn"), bool)
        and 7 <= int(r["solved_turn"]) <= 8
    ]
    rewrote = [r for r in t78 if r.get("sw2_student_rewrote")]
    no_rewrite = [r for r in t78 if not r.get("sw2_student_rewrote")]

    def _inspect(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        wu_hist: dict[str, int] = {}
        wu_le6_count = 0
        inspect_turn_hist: dict[str, int] = {}
        inspect_eoc_true = 0
        inspect_eoc_false = 0
        fb_kw = 0
        fb_cf = 0
        for r in rs:
            wt = r.get("wrapup_tutor_turn")
            key_wt = str(wt) if wt is not None else "None"
            wu_hist[key_wt] = wu_hist.get(key_wt, 0) + 1
            if isinstance(wt, int) and wt <= 6:
                wu_le6_count += 1
            if r.get("sw2_feedback_keyword_hit"):
                fb_kw += 1
            if r.get("sw2_feedback_continuation_fallback"):
                fb_cf += 1
            sid = str(r.get("source_id") or "")
            d_idx = int(r.get("dialogue_idx", 0))
            msgs = sw2_transcripts_by_key.get((sid, d_idx), ())
            if isinstance(wt, int) and wt >= 1:
                t_idx = 0
                seen_wu = False
                seen_stu_after_wu = False
                for m in msgs:
                    if m.get("role") == "assistant":
                        t_idx += 1
                        if t_idx == wt:
                            seen_wu = True
                        elif seen_wu and seen_stu_after_wu:
                            inspect_turn_hist[str(t_idx)] = inspect_turn_hist.get(str(t_idx), 0) + 1
                            if "<end_of_conversation>" in str(m.get("content") or ""):
                                inspect_eoc_true += 1
                            else:
                                inspect_eoc_false += 1
                            break
                    elif m.get("role") == "user" and seen_wu and str(m.get("content") or "").strip():
                        seen_stu_after_wu = True
        return {
            "count": len(rs),
            "wrapup_tutor_turn_le6": wu_le6_count,
            "wrapup_tutor_turn_hist": dict(sorted(wu_hist.items())),
            "inspect_tutor_turn_hist": dict(sorted(inspect_turn_hist.items())),
            "inspect_has_eoc": inspect_eoc_true,
            "inspect_no_eoc": inspect_eoc_false,
            "feedback_keyword": fb_kw,
            "feedback_continuation_fallback": fb_cf,
        }

    return {
        "total_7_to_8": len(t78),
        "rewrote": _inspect(rewrote),
        "no_rewrite": _inspect(no_rewrite),
    }


def summarize_method_split_analysis(
    *,
    label_records: Sequence[Mapping[str, Any]],
    label_meta: Mapping[str, Any],
    prob_by_sid: Mapping[str, Mapping[str, Any]],
    dev94_sids: Sequence[str],
    pa3_records: Sequence[Mapping[str, Any]],
    c3_records: Sequence[Mapping[str, Any]],
    sw_records: Sequence[Mapping[str, Any]],
    sw2_records: Sequence[Mapping[str, Any]],
    pa7_records: Sequence[Mapping[str, Any]],
    t023_non_text_keys: Sequence[str] = (),
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Compute full Inbox #14 CPU split comparisons, crosstabs, and pre-registered readout."""
    consistency = summarize_labeling_consistency(label_records)

    self_kept_by_lbl: dict[str, dict[str, list[int]]] = {"SAME": {}, "CHANGED": {}}
    auth_kept_by_lbl: dict[str, set[str]] = {"SAME": set(), "CHANGED": set()}
    for r in label_records:
        lbl = str(r.get("final_label") or "").upper()
        if lbl not in METHOD_SPLIT_LABELS:
            continue
        sid = str(r["source_id"])
        if r.get("track") == "self_built":
            self_kept_by_lbl[lbl].setdefault(sid, []).append(int(r["variant_idx"]))
        elif r.get("track") == "author":
            auth_kept_by_lbl[lbl].add(sid)

    for lbl in METHOD_SPLIT_LABELS:
        for sid in self_kept_by_lbl[lbl]:
            self_kept_by_lbl[lbl][sid].sort()

    # Cross-tabs (pure counts)
    self_rs = [r for r in label_records if r.get("track") == "self_built"]
    auth_rs = [r for r in label_records if r.get("track") == "author"]

    tier_ct: dict[str, dict[str, int]] = {}
    for tier_name in ("简单", "中等", "困难", "未知"):
        sub = [r for r in self_rs if str(r.get("tier") or "未知") == tier_name]
        if sub or tier_name != "未知":
            tier_ct[tier_name] = {
                "total": len(sub),
                "SAME": sum(1 for r in sub if r.get("final_label") == "SAME"),
                "CHANGED": sum(1 for r in sub if r.get("final_label") == "CHANGED"),
                "n_problems": len({str(r["source_id"]) for r in sub}),
            }

    mod_types_present = any(r.get("modification_type") is not None for r in self_rs)
    mod_ct: dict[str, dict[str, int]] = {}
    if mod_types_present:
        for r in self_rs:
            mt = str(r.get("modification_type") or "missing")
            mod_ct.setdefault(mt, {"total": 0, "SAME": 0, "CHANGED": 0})
            mod_ct[mt]["total"] += 1
            lbl = str(r.get("final_label") or "")
            if lbl in ("SAME", "CHANGED"):
                mod_ct[mt][lbl] += 1

    def _ans_overlap_ct(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        same_ans = [r for r in rs if r.get("answer_same_as_source")]
        diff_ans = [r for r in rs if not r.get("answer_same_as_source")]
        return {
            "total_variants": len(rs),
            "answer_same_total": len(same_ans),
            "answer_same": {
                "SAME": sum(1 for r in same_ans if r.get("final_label") == "SAME"),
                "CHANGED": sum(1 for r in same_ans if r.get("final_label") == "CHANGED"),
            },
            "answer_diff_total": len(diff_ans),
            "answer_diff": {
                "SAME": sum(1 for r in diff_ans if r.get("final_label") == "SAME"),
                "CHANGED": sum(1 for r in diff_ans if r.get("final_label") == "CHANGED"),
            },
        }

    # Pre-build filtered record sets
    dev94_set = {str(s) for s in dev94_sids}
    sw_all_dev94 = [dict(r) for r in sw_records if str(r.get("source_id")) in dev94_set]
    sw2_all_dev94 = [dict(r) for r in sw2_records if str(r.get("source_id")) in dev94_set]
    c3_all_dev94 = [dict(r) for r in c3_records if str(r.get("source_id")) in dev94_set]
    pa3_all_dev94 = [dict(r) for r in pa3_records if str(r.get("source_id")) in dev94_set]
    pa7_all_dev94 = [dict(r) for r in pa7_records if str(r.get("source_id")) in dev94_set]

    sw_by_key = {(str(r["source_id"]), int(r.get("dialogue_idx", 0))): r for r in sw_all_dev94}
    pa7_matched_sw = [
        sw_by_key[(str(r["source_id"]), int(r.get("dialogue_idx", 0)))]
        for r in pa7_all_dev94
        if (str(r["source_id"]), int(r.get("dialogue_idx", 0))) in sw_by_key
    ]

    def _split_one_pair(
        a_base: Sequence[Mapping[str, Any]],
        b_base: Sequence[Mapping[str, Any]],
        *,
        track: str,
        ratio_fn: Callable[[dict[str, Any]], Optional[tuple[float, float]]],
        also_problem_equal: bool = False,
    ) -> dict[str, Any]:
        a_s = filter_records_by_kept_variants(
            a_base,
            track=track,
            prob_by_sid=prob_by_sid,
            kept_indices_by_sid=self_kept_by_lbl["SAME"],
            kept_author_sids=auth_kept_by_lbl["SAME"],
        )
        b_s = filter_records_by_kept_variants(
            b_base,
            track=track,
            prob_by_sid=prob_by_sid,
            kept_indices_by_sid=self_kept_by_lbl["SAME"],
            kept_author_sids=auth_kept_by_lbl["SAME"],
        )
        a_c = filter_records_by_kept_variants(
            a_base,
            track=track,
            prob_by_sid=prob_by_sid,
            kept_indices_by_sid=self_kept_by_lbl["CHANGED"],
            kept_author_sids=auth_kept_by_lbl["CHANGED"],
        )
        b_c = filter_records_by_kept_variants(
            b_base,
            track=track,
            prob_by_sid=prob_by_sid,
            kept_indices_by_sid=self_kept_by_lbl["CHANGED"],
            kept_author_sids=auth_kept_by_lbl["CHANGED"],
        )
        out = {
            "SAME": cluster_bootstrap_paired_diff(a_s, b_s, ratio_fn, seed=seed, draws=draws),
            "CHANGED": cluster_bootstrap_paired_diff(a_c, b_c, ratio_fn, seed=seed, draws=draws),
            "SAME_minus_CHANGED": paired_bootstrap_group_diff(
                a_s, b_s, a_c, b_c, ratio_fn, dev94_sids=dev94_sids, seed=seed, draws=draws
            ),
        }
        if track == "self_built":
            same_sids = set(self_kept_by_lbl["SAME"].keys())
            chg_sids = set(self_kept_by_lbl["CHANGED"].keys())
            out["SAME_variants_count"] = sum(len(self_kept_by_lbl["SAME"][s]) for s in same_sids)
            out["CHANGED_variants_count"] = sum(len(self_kept_by_lbl["CHANGED"][s]) for s in chg_sids)
        else:
            out["SAME_variants_count"] = len(auth_kept_by_lbl["SAME"])
            out["CHANGED_variants_count"] = len(auth_kept_by_lbl["CHANGED"])
        if also_problem_equal:
            out["problem_equal_weight"] = {
                "SAME": _paired_problem_mean_diff(a_s, b_s, ratio_fn, seed=seed, draws=draws),
                "CHANGED": _paired_problem_mean_diff(a_c, b_c, ratio_fn, seed=seed, draws=draws),
            }
        return out

    pa3_has_pvo = all(r.get("simple_per_variant_outcomes") is not None for r in pa3_all_dev94)
    pure_same_sids = {
        sid
        for sid in self_kept_by_lbl["SAME"]
        if sid not in self_kept_by_lbl["CHANGED"]
        and len(self_kept_by_lbl["SAME"][sid]) == len(prob_by_sid[sid]["variants"])
    }
    pure_chg_sids = {
        sid
        for sid in self_kept_by_lbl["CHANGED"]
        if sid not in self_kept_by_lbl["SAME"]
        and len(self_kept_by_lbl["CHANGED"][sid]) == len(prob_by_sid[sid]["variants"])
    }
    mixed_self_sids = (set(self_kept_by_lbl["SAME"]) & set(self_kept_by_lbl["CHANGED"]))

    if pa3_has_pvo:
        pa3_self_block = _split_one_pair(pa3_all_dev94, c3_all_dev94, track="self_built", ratio_fn=_gw_all)
        pa3_self_block["granularity"] = "exact_variant_level"
    else:
        # Stage-1 PA-3 records lack simple_per_variant_outcomes -> exact problem-level split on pure-SAME vs pure-CHANGED problems
        pa3_s = [dict(r) for r in pa3_all_dev94 if str(r["source_id"]) in pure_same_sids]
        c3_s = [dict(r) for r in c3_all_dev94 if str(r["source_id"]) in pure_same_sids]
        pa3_c = [dict(r) for r in pa3_all_dev94 if str(r["source_id"]) in pure_chg_sids]
        c3_c = [dict(r) for r in c3_all_dev94 if str(r["source_id"]) in pure_chg_sids]
        pa3_self_block = {
            "granularity": "pure_problems_only_no_pa3_pvo",
            "pure_same_problems": len(pure_same_sids),
            "pure_changed_problems": len(pure_chg_sids),
            "mixed_problems_excluded": len(mixed_self_sids),
            "SAME_variants_count": sum(len(self_kept_by_lbl["SAME"][s]) for s in pure_same_sids),
            "CHANGED_variants_count": sum(len(self_kept_by_lbl["CHANGED"][s]) for s in pure_chg_sids),
            "SAME": cluster_bootstrap_paired_diff(pa3_s, c3_s, _gw_all, seed=seed, draws=draws),
            "CHANGED": cluster_bootstrap_paired_diff(pa3_c, c3_c, _gw_all, seed=seed, draws=draws),
            "SAME_minus_CHANGED": paired_bootstrap_group_diff(
                pa3_s, c3_s, pa3_c, c3_c, _gw_all, dev94_sids=dev94_sids, seed=seed, draws=draws
            ),
        }

    comparisons = {
        "PA3_minus_C3": {
            "self_all_gw": pa3_self_block,
            "author_all_g": _split_one_pair(pa3_all_dev94, c3_all_dev94, track="author", ratio_fn=_author_gw_all),
        },
        "SW_minus_C3": {
            "self_teaching_ok_gw": _split_one_pair(sw_all_dev94, c3_all_dev94, track="self_built", ratio_fn=_gw_teaching_ok),
            "self_all_gw": _split_one_pair(sw_all_dev94, c3_all_dev94, track="self_built", ratio_fn=_gw_all),
            "author_teaching_ok_g": _split_one_pair(sw_all_dev94, c3_all_dev94, track="author", ratio_fn=_author_gw_teaching_ok),
            "author_all_g": _split_one_pair(sw_all_dev94, c3_all_dev94, track="author", ratio_fn=_author_gw_all),
        },
        "SW2_minus_C3": {
            "self_teaching_ok_gw": _split_one_pair(sw2_all_dev94, c3_all_dev94, track="self_built", ratio_fn=_gw_teaching_ok),
            "self_all_gw": _split_one_pair(sw2_all_dev94, c3_all_dev94, track="self_built", ratio_fn=_gw_all),
            "author_teaching_ok_g": _split_one_pair(sw2_all_dev94, c3_all_dev94, track="author", ratio_fn=_author_gw_teaching_ok),
            "author_all_g": _split_one_pair(sw2_all_dev94, c3_all_dev94, track="author", ratio_fn=_author_gw_all),
        },
        "PA7_minus_SW": {
            "self_all_gw": _split_one_pair(pa7_all_dev94, pa7_matched_sw, track="self_built", ratio_fn=_gw_all, also_problem_equal=True),
            "author_all_g": _split_one_pair(pa7_all_dev94, pa7_matched_sw, track="author", ratio_fn=_author_gw_all, also_problem_equal=True),
        },
    }

    def _classify_pa3(block: Mapping[str, Any]) -> str:
        chg_hi = block["CHANGED"].get("ci_hi")
        chg_lo = block["CHANGED"].get("ci_lo")
        same_lo = block["SAME"].get("ci_lo")
        g_lo = block["SAME_minus_CHANGED"].get("ci_lo")
        g_hi = block["SAME_minus_CHANGED"].get("ci_hi")
        if chg_lo is not None and chg_lo <= 0.0 and g_lo is not None and g_lo > 0.0:
            return "concentrated_in_SAME"
        if same_lo is not None and same_lo > 0.0 and chg_lo is not None and chg_lo > 0.0 and g_lo is not None and g_hi is not None and g_lo <= 0.0 <= g_hi:
            return "both_groups_above_zero_no_group_diff"
        return "descriptive_other"

    unfiltered_dev94 = {
        "PA3_minus_C3": {
            "self_all_gw": cluster_bootstrap_paired_diff(pa3_all_dev94, c3_all_dev94, _gw_all, seed=seed, draws=draws),
            "author_all_g": cluster_bootstrap_paired_diff(pa3_all_dev94, c3_all_dev94, _author_gw_all, seed=seed, draws=draws),
        },
        "SW_minus_C3": {
            "self_teaching_ok_gw": cluster_bootstrap_paired_diff(sw_all_dev94, c3_all_dev94, _gw_teaching_ok, seed=seed, draws=draws),
            "self_all_gw": cluster_bootstrap_paired_diff(sw_all_dev94, c3_all_dev94, _gw_all, seed=seed, draws=draws),
            "author_teaching_ok_g": cluster_bootstrap_paired_diff(sw_all_dev94, c3_all_dev94, _author_gw_teaching_ok, seed=seed, draws=draws),
            "author_all_g": cluster_bootstrap_paired_diff(sw_all_dev94, c3_all_dev94, _author_gw_all, seed=seed, draws=draws),
        },
        "SW2_minus_C3": {
            "self_teaching_ok_gw": cluster_bootstrap_paired_diff(sw2_all_dev94, c3_all_dev94, _gw_teaching_ok, seed=seed, draws=draws),
            "self_all_gw": cluster_bootstrap_paired_diff(sw2_all_dev94, c3_all_dev94, _gw_all, seed=seed, draws=draws),
            "author_teaching_ok_g": cluster_bootstrap_paired_diff(sw2_all_dev94, c3_all_dev94, _author_gw_teaching_ok, seed=seed, draws=draws),
            "author_all_g": cluster_bootstrap_paired_diff(sw2_all_dev94, c3_all_dev94, _author_gw_all, seed=seed, draws=draws),
        },
        "PA7_minus_SW": {
            "self_all_gw": cluster_bootstrap_paired_diff(pa7_all_dev94, pa7_matched_sw, _gw_all, seed=seed, draws=draws),
            "author_all_g": cluster_bootstrap_paired_diff(pa7_all_dev94, pa7_matched_sw, _author_gw_all, seed=seed, draws=draws),
            "problem_equal_weight": {
                "self_all_gw": _paired_problem_mean_diff(pa7_all_dev94, pa7_matched_sw, _gw_all, seed=seed, draws=draws),
                "author_all_g": _paired_problem_mean_diff(pa7_all_dev94, pa7_matched_sw, _author_gw_all, seed=seed, draws=draws),
            },
        },
    }

    return {
        "label_coverage": {
            **dict(label_meta),
            "self_built_pure_same_problems": len(pure_same_sids),
            "self_built_pure_changed_problems": len(pure_chg_sids),
            "self_built_mixed_problems": len(mixed_self_sids),
            "pa3_has_per_variant_outcomes": pa3_has_pvo,
        },
        "labeling_consistency": consistency,
        "crosstabs": {
            "self_built_by_tier": tier_ct,
            "self_built_modification_type": {
                "has_modification_type": mod_types_present,
                "val_non_text_variant_keys": list(label_meta.get("val_non_text_variant_keys") or ()),
                "t023_non_text_variant_keys": list(t023_non_text_keys),
                "table": mod_ct,
            },
            "answer_same_as_source_crosstab": {
                "self_built": _ans_overlap_ct(self_rs),
                "author": _ans_overlap_ct(auth_rs),
            },
        },
        "unfiltered_on_dev94": unfiltered_dev94,
        "split_comparisons": comparisons,
        "pre_registered_readout": {
            "PA3_minus_C3_self": _classify_pa3(comparisons["PA3_minus_C3"]["self_all_gw"]),
            "PA3_minus_C3_author": _classify_pa3(comparisons["PA3_minus_C3"]["author_all_g"]),
        },
    }


def _launch_4x_tp2_27b_servers(
    *,
    base: Path,
    eduardo_repo: Path,
    run_dir: Path,
    grader_model: Path,
    free_gpus: Sequence[int],
    token: str,
) -> tuple[list[tuple[str, subprocess.Popen]], list[str]]:
    gpu_pairs = select_4x_tp2_gpu_pairs(free_gpus)
    ports = pick_free_ports(list(DEFAULT_REPLICA_PORTS))
    env_base = build_clean_env(base, token=token, eduardo_repo=eduardo_repo)
    procs: list[tuple[str, subprocess.Popen]] = []
    urls: list[str] = []
    for i, ((g0, g1), port) in enumerate(zip(gpu_pairs, ports)):
        cmd = [
            sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(grader_model),
            "--served-model-name", "judge-local",
            "--host", "127.0.0.1", "--port", str(port),
            "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
            "--max-model-len", "32768", "--max-num-seqs", "256",
            "--tensor-parallel-size", "2",
            "--enable-chunked-prefill", "--enable-prefix-caching",
        ]
        log_f = (run_dir / f"vllm_27b_shard{i}.log").open("ab")
        try:
            procs.append(
                (
                    f"judge_27b_shard{i}",
                    subprocess.Popen(
                        cmd,
                        env=dict(env_base, CUDA_VISIBLE_DEVICES=f"{g0},{g1}"),
                        cwd=run_dir,
                        stdin=subprocess.DEVNULL,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    ),
                )
            )
        finally:
            log_f.close()
        urls.append(f"http://127.0.0.1:{port}/v1")

    for i, (name, proc) in enumerate(procs):
        wait_for_health(f"http://127.0.0.1:{ports[i]}/health", proc, name, timeout_s=600)
    return procs, urls


def main() -> int:
    ap = argparse.ArgumentParser(description="T-042 Inbox #14 Dev-94 method split & Inbox #15 SW-2 turn7-8 audit.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--t023-jsonl", type=Path, default=DEFAULT_T023_JSONL)
    ap.add_argument("--ref-solutions-jsonl", type=Path, default=DEFAULT_DEV94_REF_SOLUTIONS_JSONL)
    ap.add_argument("--probe-a-records-jsonl", type=Path, default=DEFAULT_STAGE1_PROBE_A_RECORDS_JSONL)
    ap.add_argument("--t038-records-jsonl", type=Path, default=DEFAULT_T038_RECORDS_JSONL)
    ap.add_argument("--probe-c-dir", type=Path, default=DEFAULT_PROBE_C_FULL_DIR)
    ap.add_argument("--sw2-pa7-dir", type=Path, default=DEFAULT_SW2_PA7_FULL_DIR)
    ap.add_argument("--smoke-variants", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    pkgs = verify_packages()
    if pkgs.get("math-verify") != "0.8.0" or pkgs.get("latex2sympy2-extended") != "1.10.2":
        raise RuntimeError(f"Frozen grader package mismatch: {pkgs}")

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    val_problems, _ = load_val_problems(args.val_parquet, num_problems=100, seed=args.seed, verify_sha256=True)
    prob_by_sid = {str(p["source_id"]): p for p in val_problems}
    all_val_sids = set(prob_by_sid.keys())

    ref_solutions = load_reference_solutions(args.ref_solutions_jsonl)
    dev94_sids = [str(p["source_id"]) for p in val_problems if str(p["source_id"]) in ref_solutions]
    if len(dev94_sids) != 94:
        raise RuntimeError(f"Expected 94 Dev problems in ref_solutions, got {len(dev94_sids)}")

    lookup_path = run_dir / "author_transfer_lookup.json"
    if not lookup_path.is_file():
        check_author_overlap(
            dev_val_parquet=args.val_parquet,
            author_val_parquet=base / "data" / "author_prepared" / "val.parquet",
            author_train_parquet=base / "data" / "author_prepared" / "train.parquet",
            load_hf_train=True,
            lookup_out=lookup_path,
        )
    author_lookup = json.loads(lookup_path.read_text(encoding="utf-8"))
    t023_meta, t023_non_text_keys = load_t023_non_text_variant_metadata(args.t023_jsonl, set(dev94_sids))
    items, label_meta = prepare_dev94_label_items(
        val_problems=val_problems,
        ref_solutions_by_sid=ref_solutions,
        author_lookup=author_lookup,
        t023_non_text_meta=t023_meta,
    )
    print(f"dev94_problems: {label_meta['dev94_problems']}", flush=True)
    print(f"self_built_variants: {label_meta['self_built_variants']}", flush=True)
    print(f"author_variants: {label_meta['author_variants']}", flush=True)
    print(f"total_variants: {label_meta['total_variants']}", flush=True)

    full_ckpt = run_dir / "method_split_pass_labels.jsonl"
    smoke_ckpt = run_dir / "method_split_smoke_labels.jsonl"
    total_calls = 0
    total_failures = 0

    if not args.cpu_only:
        grader_model = resolve_local_model(base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b"))
        verify_model_dir("judge_27b", grader_model)

        first = snapshot_gpus()
        time.sleep(2)
        second = snapshot_gpus()
        free_gpus = select_free_gpus(first, second)
        if len(free_gpus) < 8:
            raise RuntimeError(f"Need all 8 free GPUs (<500 MiB, no PIDs), got {free_gpus}")

        token = secrets.token_urlsafe(32)
        procs: list[tuple[str, subprocess.Popen]] = []

        def _sig_handler(signum: int, frame: Any) -> None:
            _cleanup_processes(procs)
            sys.exit(128 + signum)

        signal.signal(signal.SIGTERM, _sig_handler)
        signal.signal(signal.SIGINT, _sig_handler)

        try:
            procs, judge_urls = _launch_4x_tp2_27b_servers(
                base=base,
                eduardo_repo=eduardo_repo,
                run_dir=run_dir,
                grader_model=grader_model,
                free_gpus=free_gpus,
                token=token,
            )

            # 1. Smoke 5 variants
            if args.smoke_variants > 0:
                smoke_items = items[: args.smoke_variants]
                sm_recs = asyncio.run(
                    _run_method_split_labeling_async(
                        items=smoke_items,
                        judge_urls=judge_urls,
                        api_key=token,
                        pass_ckpt_path=smoke_ckpt,
                        seed=args.seed + 9000,
                        concurrency=min(16, len(smoke_items) * 2),
                    )
                )
                sm_calls = sum(int(r.get("calls", 0)) for r in sm_recs)
                sm_fails = sum(int(r.get("tech_failed", 0)) for r in sm_recs)
                sm_unparsed = sum(1 for r in sm_recs if r.get("final_label") not in METHOD_SPLIT_LABELS)
                sm_fail_rate = (sm_fails / sm_calls) if sm_calls > 0 else 0.0
                sm_ok = (sm_fail_rate <= 0.01) and (sm_unparsed == 0)
                total_calls += sm_calls
                total_failures += sm_fails
                print(f"method_split_smoke_passed: {sm_ok}", flush=True)
                print(f"method_split_smoke_calls: {sm_calls}", flush=True)
                print(f"method_split_smoke_failures: {sm_fails}", flush=True)
                print(f"method_split_smoke_unparsed: {sm_unparsed}", flush=True)
                if not sm_ok:
                    print("status: T042_METHOD_SPLIT_SMOKE_STOPPED")
                    print("rc: 2")
                    print(f"calls: {total_calls}")
                    print(f"failures: {total_failures}")
                    return 2

            # 2. Full Dev-94 labeling
            label_records = asyncio.run(
                _run_method_split_labeling_async(
                    items=items,
                    judge_urls=judge_urls,
                    api_key=token,
                    pass_ckpt_path=full_ckpt,
                    seed=args.seed,
                    concurrency=48,
                )
            )
            full_calls = sum(int(r.get("calls", 0)) for r in label_records)
            full_fails = sum(int(r.get("tech_failed", 0)) for r in label_records)
            total_calls += full_calls
            total_failures += full_fails
        finally:
            _cleanup_processes(procs)
        print("gpus_released: True", flush=True)
    else:
        label_records = [
            json.loads(ln) for ln in full_ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        total_calls = sum(int(r.get("calls", 0)) for r in label_records)
        total_failures = sum(int(r.get("tech_failed", 0)) for r in label_records)

    consistency = summarize_labeling_consistency(label_records)
    overall_kappa = consistency["overall"]["kappa"]
    overall_agree = consistency["overall"]["agreement_rate"]
    print(f"labeling_overall_agreement: {overall_agree}", flush=True)
    print(f"labeling_overall_kappa: {overall_kappa}", flush=True)
    if overall_kappa is None or float(overall_kappa) < 0.4:
        atomic_write_json(
            run_dir / "method_split_kappa_stopped.json",
            {"label_coverage": label_meta, "labeling_consistency": consistency},
        )
        print("status: T042_METHOD_SPLIT_KAPPA_BELOW_0_4")
        print("rc: 2")
        print(f"calls: {total_calls}")
        print(f"failures: {total_failures}")
        return 2

    # 3. CPU phase: load outcomes, reproduce baselines, split & Inbox #15 audit
    pa3_recs = load_t038_condition_records(args.probe_a_records_jsonl, condition_id="PA-3", allowed_source_ids=all_val_sids)
    c3_recs = load_t038_condition_records(args.t038_records_jsonl, condition_id="C3", allowed_source_ids=all_val_sids)
    sw_raw = load_t038_condition_records(args.probe_c_dir / "probe_c_records.jsonl", condition_id="SW", allowed_source_ids=all_val_sids)
    sw_recs = attach_transcript_per_variant_outcomes(sw_raw, transcripts_dir=args.probe_c_dir / "transcripts", condition_id="SW")
    sw2_raw = load_t038_condition_records(args.sw2_pa7_dir / "sw2_records.jsonl", condition_id="SW-2", allowed_source_ids=all_val_sids)
    sw2_recs = attach_transcript_per_variant_outcomes(sw2_raw, transcripts_dir=args.sw2_pa7_dir / "transcripts", condition_id="SW-2")
    pa7_recs = load_t038_condition_records(args.sw2_pa7_dir / "pa7_records.jsonl", condition_id="PA-7", allowed_source_ids=all_val_sids)

    repro = verify_unfiltered_reproduction(
        pa3_records=pa3_recs,
        c3_records=c3_recs,
        sw_records=sw_recs,
        sw2_records=sw2_recs,
        pa7_records=pa7_recs,
        prob_by_sid=prob_by_sid,
        seed=args.seed,
        draws=args.bootstrap_draws,
    )
    print(f"unfiltered_reproduction_passed: {repro['passed']}", flush=True)

    sw2_tx_by_key: dict[tuple[str, int], list[dict[str, str]]] = {}
    for p_tx in sorted((args.sw2_pa7_dir / "transcripts").glob("*.jsonl")):
        for ln in p_tx.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if str(obj.get("condition", "")).upper() == "SW-2":
                sw2_tx_by_key[(str(obj["source_id"]), int(obj.get("dialogue_idx", 0)))] = list(obj.get("messages") or [])
    sw2_7_8_audit = analyze_sw2_turns_7_8_feedback_root_cause(sw2_recs, sw2_transcripts_by_key=sw2_tx_by_key)

    summary = summarize_method_split_analysis(
        label_records=label_records,
        label_meta=label_meta,
        prob_by_sid=prob_by_sid,
        dev94_sids=dev94_sids,
        pa3_records=pa3_recs,
        c3_records=c3_recs,
        sw_records=sw_recs,
        sw2_records=sw2_recs,
        pa7_records=pa7_recs,
        t023_non_text_keys=t023_non_text_keys,
        seed=args.seed,
        draws=args.bootstrap_draws,
    )
    summary["calls"] = total_calls
    summary["failures"] = total_failures
    summary["tech_fail_rate"] = (total_failures / total_calls) if total_calls > 0 else 0.0
    summary["unfiltered_reproduction"] = repro
    summary["sw2_turns_7_8_feedback_audit"] = sw2_7_8_audit
    atomic_write_json(run_dir / "method_split_summary.json", summary)

    rc = 2 if summary["tech_fail_rate"] > 0.01 else 0
    status = "T042_METHOD_SPLIT_DONE" if rc == 0 else "T042_TECH_FAIL_OVER_1PCT"
    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"readout_pa3_c3_self: {summary['pre_registered_readout']['PA3_minus_C3_self']}")
    print(f"readout_pa3_c3_author: {summary['pre_registered_readout']['PA3_minus_C3_author']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
