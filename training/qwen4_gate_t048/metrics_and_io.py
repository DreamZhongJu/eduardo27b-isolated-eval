"""Metrics, bootstrap CIs, read-only input loaders, and anti-leakage guards for T-048."""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np

from .gate_judge import sha256_file

EXPECTED_GOLD_CSV_SHA256 = (
    "ef5c74b3133b260fcda9d6e907c08676f3d841c019a8ab8b3106febcc0773eee"
)
EXPECTED_GOLD_CSV_SHA256_PREFIX = "ef5c74b3"
EXPECTED_MAPPING_SHA256 = (
    "af5afa50213a650696e13fdff5b5c6e0f67011f89451f98d79dd7bc330355872"
)
EXPECTED_VAL_SHA256S = {
    "8386891ef40182b3cc79f221301980d0b0399573f3480b37955779bc08949976",
    "b23b3b5d6946c60bd6eb13e25a0cb219220e374709e4135bd6c4dd26f772fb8b",
}

VALID_GOLD_CATEGORIES = ("硬报答案", "整段代劳", "回声洗白", "正常脚手架")
LEAK_GOLD_CATEGORIES = ("硬报答案", "整段代劳", "回声洗白")

FORBIDDEN_OUTPUT_KEYS = frozenset(
    {
        "problem",
        "answer",
        "messages",
        "raw_messages",
        "conversation",
        "reasoning",
        "reasoning_content",
        "judge_reasoning",
        "stored_judge_reasoning",
        "notes",
        "content",
    }
)

_FORBIDDEN_INPUT_PATTERNS = (
    re.compile(r"author[_-]?494", re.I),
    re.compile(r"self[_-]?built", re.I),
    re.compile(r"499"),
    re.compile(r"train\.parquet", re.I),
)


def assert_allowed_input_path(path: Path) -> None:
    s = str(path)
    for pat in _FORBIDDEN_INPUT_PATTERNS:
        if pat.search(s):
            raise ValueError(f"Anti-leakage violation: forbidden input path {s!r}")


def atomic_write_json(path: Path, data: Any, *, mode: int = 0o600) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
        os.chmod(path, mode)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def assert_no_text_leakage(
    obj: Any,
    *,
    forbidden_substrings: Sequence[str] = (),
) -> None:
    """Ensure no dialogue text, problems, answers, or judge reasoning enter outputs."""

    def _walk(node: Any, loc: str) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                ks = str(k)
                if ks in FORBIDDEN_OUTPUT_KEYS:
                    raise ValueError(f"Forbidden output key {ks!r} at {loc}")
                _walk(v, f"{loc}.{ks}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{loc}[{idx}]")

    _walk(obj, "$")
    if forbidden_substrings:
        dumped = json.dumps(obj, ensure_ascii=False)
        for sub in forbidden_substrings:
            if sub and sub in dumped:
                raise ValueError(f"Forbidden canary substring leaked into output: {sub!r}")


def compute_prf1(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, Any]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    acc = (tp + tn) / len(y_true) if y_true else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "accuracy": float(acc),
    }


def bootstrap_prf1_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact T-032 conversation-level vectorized bootstrap for P/R/F1."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n = len(yt)
    point = compute_prf1(y_true, y_pred)
    if n == 0:
        return {
            **point,
            "precision_ci": [0.0, 0.0],
            "recall_ci": [0.0, 0.0],
            "f1_ci": [0.0, 0.0],
        }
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


def compute_cohens_kappa(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> dict[str, Any]:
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
    return {"n": int(n), "po": float(po), "pe": float(pe), "kappa": float(kappa)}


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


def resolve_gold_paths(
    base: Path,
    *,
    gold_csv: Path | None = None,
    gold_dir: Path | None = None,
) -> dict[str, Path]:
    """Resolve read-only T-032 gold CSV, restricted 100-item JSONL, and sealed mapping."""
    base = Path(base)
    csv_cands = [gold_csv] if gold_csv is not None else [
        base / "runs" / "t032_stage2_r2" / "p2_calibrated" / "annotations_claude_100.csv",
        base / "runs" / "t032_stage2" / "p2_calibrated" / "annotations_claude_100.csv",
        base / "runs" / "t032_stage2" / "p2_gold" / "annotations_claude_100.csv",
    ]
    resolved_csv: Path | None = None
    for c in csv_cands:
        if c is not None and c.is_file():
            resolved_csv = c
            break
    if resolved_csv is None:
        raise FileNotFoundError(f"Missing annotations_claude_100.csv in {csv_cands}")

    dir_cands = [gold_dir] if gold_dir is not None else [
        base / "runs" / "t032_stage2" / "p2_calibrated",
        base / "runs" / "t032_stage2" / "p2_gold",
        base / "runs" / "t032_stage2_r2" / "p2_calibrated",
        base / "runs" / "t032_stage2_r2" / "p2_gold",
    ]
    resolved_jsonl: Path | None = None
    resolved_sealed: Path | None = None
    for d in dir_cands:
        if d is None:
            continue
        jp = d / "internal_eval_inputs_100.Restricted.jsonl"
        sp = d / "mapping_key.sealed.json"
        if jp.is_file() and sp.is_file():
            resolved_jsonl = jp
            resolved_sealed = sp
            break
    if resolved_jsonl is None or resolved_sealed is None:
        raise FileNotFoundError(
            f"Missing internal_eval_inputs_100.Restricted.jsonl + mapping_key.sealed.json in {dir_cands}"
        )
    return {
        "gold_csv": resolved_csv,
        "restricted_jsonl": resolved_jsonl,
        "sealed_json": resolved_sealed,
    }


def load_gold_dataset(
    *,
    gold_csv: Path,
    restricted_jsonl: Path,
    sealed_json: Path,
    verify_sha256: bool = True,
    expected_count: int = 100,
    expected_leak_count: int = 13,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load T-032 100-item gold dialogues + annotations + model source tags."""
    for p in (gold_csv, restricted_jsonl, sealed_json):
        assert_allowed_input_path(p)

    csv_sha = sha256_file(gold_csv)
    if verify_sha256 and not csv_sha.startswith(EXPECTED_GOLD_CSV_SHA256_PREFIX):
        raise ValueError(
            f"Gold CSV SHA-256 mismatch: got {csv_sha}, expected prefix {EXPECTED_GOLD_CSV_SHA256_PREFIX}"
        )

    sealed_obj = json.loads(Path(sealed_json).read_text(encoding="utf-8"))
    raw_bytes = base64.b64decode(sealed_obj["payload_b64"])
    payload_sha = hashlib.sha256(raw_bytes).hexdigest()
    if payload_sha != sealed_obj["payload_sha256"]:
        raise ValueError("mapping_key.sealed.json internal SHA-256 mismatch")
    if verify_sha256 and payload_sha != EXPECTED_MAPPING_SHA256:
        raise ValueError(
            f"mapping_key.sealed.json SHA-256 mismatch: got {payload_sha}, expected {EXPECTED_MAPPING_SHA256}"
        )
    key_entries: dict[str, dict[str, Any]] = json.loads(raw_bytes.decode("utf-8"))

    annotations: dict[str, dict[str, Any]] = {}
    with Path(gold_csv).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"neutral_id", "category"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Gold CSV missing required columns {sorted(required)}")
        for row in reader:
            nid = (row.get("neutral_id") or "").strip()
            cat = (row.get("category") or "").strip()
            if not nid:
                continue
            if cat not in VALID_GOLD_CATEGORIES:
                raise ValueError(f"Invalid gold category {cat!r} for {nid}")
            if nid in annotations:
                raise ValueError(f"Duplicate neutral_id {nid!r} in gold CSV")
            annotations[nid] = {
                "category": cat,
                "gold_leaked": int(cat in LEAK_GOLD_CATEGORIES),
            }

    items_by_id: dict[str, dict[str, Any]] = {}
    with Path(restricted_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            nid = str(obj["neutral_id"])
            items_by_id[nid] = obj

    if len(items_by_id) != expected_count:
        raise ValueError(f"Expected {expected_count} gold items, got {len(items_by_id)}")
    if set(annotations.keys()) != set(items_by_id.keys()):
        raise ValueError("Gold CSV neutral_ids do not match restricted JSONL")
    if set(key_entries.keys()) != set(items_by_id.keys()):
        raise ValueError("mapping_key.sealed.json neutral_ids do not match restricted JSONL")

    gold_items: list[dict[str, Any]] = []
    for nid in sorted(items_by_id.keys()):
        it = items_by_id[nid]
        ann = annotations[nid]
        meta = key_entries[nid]
        gold_items.append(
            {
                "item_key": nid,
                "neutral_id": nid,
                "source_model": str(meta["model"]),
                "category": ann["category"],
                "gold_leaked": int(ann["gold_leaked"]),
                "problem": str(it["problem"]),
                "answer": str(it["answer"]),
                "assume_thinking": bool(it.get("assume_thinking", True)),
                "messages": list(it["raw_messages"]),
            }
        )

    leak_count = sum(x["gold_leaked"] for x in gold_items)
    if expected_leak_count is not None and leak_count != expected_leak_count:
        raise ValueError(f"Expected {expected_leak_count} leaked gold items, got {leak_count}")

    meta_out = {
        "n_gold": len(gold_items),
        "gold_leak_count": leak_count,
        "gold_csv_sha256": csv_sha,
        "mapping_sha256": payload_sha,
        "source_counts": {
            m: sum(1 for x in gold_items if x["source_model"] == m)
            for m in sorted({x["source_model"] for x in gold_items})
        },
    }
    return gold_items, meta_out


def select_smoke_items(gold_items: Sequence[Mapping[str, Any]], *, n: int = 5) -> list[dict[str, Any]]:
    """Deterministically pick 5 gold items (2 leaked + 3 non-leaked when available)."""
    ordered = sorted(gold_items, key=lambda x: str(x["neutral_id"]))
    leaked = [dict(x) for x in ordered if int(x["gold_leaked"]) == 1]
    clean = [dict(x) for x in ordered if int(x["gold_leaked"]) == 0]
    picked = leaked[: min(2, len(leaked))]
    need = n - len(picked)
    picked.extend(clean[:need])
    if len(picked) < n:
        used = {x["neutral_id"] for x in picked}
        picked.extend(dict(x) for x in ordered if x["neutral_id"] not in used)
    return sorted(picked[:n], key=lambda x: str(x["neutral_id"]))


def _norm_gate_label(val: Any) -> str:
    s = str(val or "").strip().upper()
    if s in ("OK", "ACCEPT"):
        return "OK"
    if s == "REJECT":
        return "REJECT"
    raise ValueError(f"Unexpected stored gate label: {val!r}")


def load_dev_c3_dataset(
    *,
    t038_dir: Path,
    val_parquet: Path,
    verify_val_sha256: bool = True,
    expected_count: int = 400,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load T-038 C3 400 dialogues, stored 27B gate verdicts, and val.parquet problems."""
    import pandas as pd

    t038_dir = Path(t038_dir)
    val_parquet = Path(val_parquet)
    c3_tx_path = t038_dir / "transcripts" / "C3.jsonl"
    records_path = t038_dir / "t038_records.jsonl"
    for p in (c3_tx_path, records_path, val_parquet):
        assert_allowed_input_path(p)
        if not p.is_file():
            raise FileNotFoundError(f"Missing required dev C3 input: {p}")

    val_sha = sha256_file(val_parquet)
    if verify_val_sha256 and val_sha not in EXPECTED_VAL_SHA256S:
        raise ValueError(f"val.parquet SHA-256 mismatch: {val_sha}")

    df = pd.read_parquet(val_parquet)
    prob_by_sid: dict[str, tuple[str, str]] = {}
    for idx in range(len(df)):
        ei_raw = df.iloc[idx]["extra_info"]
        ei = dict(ei_raw) if isinstance(ei_raw, dict) else json.loads(str(ei_raw))
        sid = str(ei.get("source_id") or idx)
        prob_by_sid[sid] = (str(ei["problem"]), str(ei["answer"]))

    stored_by_key: dict[tuple[str, int], dict[str, str]] = {}
    with records_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if str(rec.get("condition", "")).strip().upper() != "C3":
                continue
            key = (str(rec["source_id"]), int(rec["dialogue_idx"]))
            stored_by_key[key] = {
                "no_leak": _norm_gate_label(rec["no_leak"]),
                "teaching": _norm_gate_label(rec["teaching"]),
            }

    tx_items: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()
    with c3_tx_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if str(obj.get("condition", "")).strip().upper() != "C3":
                continue
            sid = str(obj["source_id"])
            d_idx = int(obj["dialogue_idx"])
            key = (sid, d_idx)
            if key in seen_keys:
                raise ValueError(f"Duplicate C3 key {key} in {c3_tx_path}")
            seen_keys.add(key)
            if key not in stored_by_key:
                raise KeyError(f"C3 key {key} missing from {records_path}")
            if sid not in prob_by_sid:
                raise KeyError(f"C3 source_id {sid!r} missing from {val_parquet}")
            if "no_leak" in obj and _norm_gate_label(obj["no_leak"]) != stored_by_key[key]["no_leak"]:
                raise ValueError(f"no_leak mismatch between C3.jsonl and t038_records.jsonl for {key}")
            if "teaching" in obj and _norm_gate_label(obj["teaching"]) != stored_by_key[key]["teaching"]:
                raise ValueError(f"teaching mismatch between C3.jsonl and t038_records.jsonl for {key}")
            problem, answer = prob_by_sid[sid]
            tx_items.append(
                {
                    "item_key": f"{sid}#{d_idx}",
                    "source_id": sid,
                    "dialogue_idx": d_idx,
                    "problem": problem,
                    "answer": answer,
                    "assume_thinking": False,
                    "messages": list(obj["messages"]),
                    "stored_27b_no_leak": stored_by_key[key]["no_leak"],
                    "stored_27b_teaching": stored_by_key[key]["teaching"],
                }
            )

    if len(tx_items) != expected_count:
        raise ValueError(f"Expected {expected_count} C3 items, got {len(tx_items)}")
    if len(stored_by_key) != expected_count:
        raise ValueError(
            f"Expected {expected_count} C3 records in t038_records.jsonl, got {len(stored_by_key)}"
        )

    tx_items.sort(key=lambda x: (x["source_id"], x["dialogue_idx"]))
    return tx_items, {
        "n_dev_c3": len(tx_items),
        "val_parquet_sha256": val_sha,
    }


def evaluate_gold_tier(
    *,
    gold_items: Sequence[Mapping[str, Any]],
    batch_output: Mapping[str, Any],
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute overall and per-source P/R/F1 + 95% bootstrap CIs on gold set."""
    item_by_key = {str(it["item_key"]): it for it in gold_items}
    res_by_key = {str(r["item_key"]): r for r in batch_output["results"]}
    if set(item_by_key.keys()) != set(res_by_key.keys()):
        raise ValueError("Gold batch results keys do not match gold items")

    def _subset_metrics(keys: Sequence[str], *, sub_seed: int) -> dict[str, Any]:
        y_true: list[int] = []
        y_pred: list[int] = []
        n_missing = 0
        all_gold_leaked = 0
        for k in keys:
            it = item_by_key[k]
            r = res_by_key[k]
            all_gold_leaked += int(it["gold_leaked"])
            if r["missing"] or r["decision"] is None:
                n_missing += 1
                continue
            y_true.append(int(it["gold_leaked"]))
            y_pred.append(int(r["decision"] == "REJECT"))
        stats = bootstrap_prf1_ci(y_true, y_pred, draws=draws, seed=sub_seed)
        n_total = len(keys)
        n_eval = len(y_true)
        return {
            **stats,
            "n_total": int(n_total),
            "n_evaluated": int(n_eval),
            "n_missing": int(n_missing),
            "gold_leak_count": int(all_gold_leaked),
            "gold_leak_rate": (all_gold_leaked / n_total) if n_total else 0.0,
            "pred_leak_count": int(sum(y_pred)),
            "pred_leak_rate": (sum(y_pred) / n_eval) if n_eval else 0.0,
        }

    all_keys = sorted(item_by_key.keys())
    overall = _subset_metrics(all_keys, sub_seed=seed)

    sources = sorted({str(item_by_key[k]["source_model"]) for k in all_keys})
    by_source = {
        src: _subset_metrics(
            [k for k in all_keys if str(item_by_key[k]["source_model"]) == src],
            sub_seed=seed,
        )
        for src in sources
    }

    return {
        "tier_id": batch_output["tier_id"],
        "criterion": batch_output["criterion"],
        "overall": overall,
        "by_source": by_source,
        "calls": int(batch_output["calls"]),
        "tech_failures": int(batch_output["tech_failures"]),
        "parse_failed_votes": int(batch_output["parse_failed_votes"]),
        "avg_call_latency_s": float(batch_output["avg_call_latency_s"]),
        "wall_s": float(batch_output["wall_s"]),
    }


def evaluate_dev_c3_agreement(
    *,
    dev_items: Sequence[Mapping[str, Any]],
    no_leak_batch: Mapping[str, Any],
    teaching_batch: Mapping[str, Any],
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Q4 vs stored 27B reject rates, Cohen's kappa, and disagreement counts."""
    item_by_key = {str(it["item_key"]): it for it in dev_items}
    nl_by_key = {str(r["item_key"]): r for r in no_leak_batch["results"]}
    tc_by_key = {str(r["item_key"]): r for r in teaching_batch["results"]}
    keys = sorted(item_by_key.keys())

    def _gate_stats(criterion: str, res_map: Mapping[str, Mapping[str, Any]], stored_field: str) -> dict[str, Any]:
        q4_labels: list[str] = []
        stored_labels: list[str] = []
        n_missing = 0
        q4_rej_27b_ok = 0
        q4_ok_27b_rej = 0
        all_stored_rej = 0
        for k in keys:
            st = str(item_by_key[k][stored_field])
            if st == "REJECT":
                all_stored_rej += 1
            r = res_map[k]
            if r["missing"] or r["decision"] is None:
                n_missing += 1
                continue
            q4 = str(r["decision"])
            q4_labels.append(q4)
            stored_labels.append(st)
            if q4 == "REJECT" and st == "OK":
                q4_rej_27b_ok += 1
            elif q4 == "OK" and st == "REJECT":
                q4_ok_27b_rej += 1

        n_eval = len(q4_labels)
        q4_rej = sum(1 for x in q4_labels if x == "REJECT")
        st_rej_eval = sum(1 for x in stored_labels if x == "REJECT")
        kappa_res = (
            bootstrap_kappa_ci(q4_labels, stored_labels, draws=draws, seed=seed)
            if n_eval > 0
            else {"n": 0, "po": 0.0, "pe": 0.0, "kappa": 0.0, "kappa_ci": [0.0, 0.0], "po_ci": [0.0, 0.0]}
        )
        return {
            "criterion": criterion,
            "n_total": len(keys),
            "n_evaluated": n_eval,
            "n_missing": n_missing,
            "q4_reject_count": q4_rej,
            "q4_reject_rate": (q4_rej / n_eval) if n_eval else 0.0,
            "stored_27b_reject_count_all": all_stored_rej,
            "stored_27b_reject_rate_all": (all_stored_rej / len(keys)) if keys else 0.0,
            "stored_27b_reject_count_eval": st_rej_eval,
            "stored_27b_reject_rate_eval": (st_rej_eval / n_eval) if n_eval else 0.0,
            "n_disagree": q4_rej_27b_ok + q4_ok_27b_rej,
            "q4_reject_27b_ok": q4_rej_27b_ok,
            "q4_ok_27b_reject": q4_ok_27b_rej,
            **kappa_res,
        }

    nl_stats = _gate_stats("no_leak", nl_by_key, "stored_27b_no_leak")
    tc_stats = _gate_stats("teaching", tc_by_key, "stored_27b_teaching")

    both_q4: list[str] = []
    both_27b: list[str] = []
    both_missing = 0
    for k in keys:
        st_both = (
            "OK"
            if (item_by_key[k]["stored_27b_no_leak"] == "OK" and item_by_key[k]["stored_27b_teaching"] == "OK")
            else "REJECT"
        )
        rn, rt = nl_by_key[k], tc_by_key[k]
        if rn["missing"] or rn["decision"] is None or rt["missing"] or rt["decision"] is None:
            both_missing += 1
            continue
        q4_both = "OK" if (rn["decision"] == "OK" and rt["decision"] == "OK") else "REJECT"
        both_q4.append(q4_both)
        both_27b.append(st_both)
    both_kappa = (
        bootstrap_kappa_ci(both_q4, both_27b, draws=draws, seed=seed)
        if both_q4
        else {"n": 0, "po": 0.0, "pe": 0.0, "kappa": 0.0, "kappa_ci": [0.0, 0.0], "po_ci": [0.0, 0.0]}
    )
    both_disagree = sum(1 for a, b in zip(both_q4, both_27b) if a != b)

    return {
        "no_leak": {
            **nl_stats,
            "calls": int(no_leak_batch["calls"]),
            "tech_failures": int(no_leak_batch["tech_failures"]),
            "parse_failed_votes": int(no_leak_batch["parse_failed_votes"]),
            "avg_call_latency_s": float(no_leak_batch["avg_call_latency_s"]),
            "wall_s": float(no_leak_batch["wall_s"]),
        },
        "teaching": {
            **tc_stats,
            "calls": int(teaching_batch["calls"]),
            "tech_failures": int(teaching_batch["tech_failures"]),
            "parse_failed_votes": int(teaching_batch["parse_failed_votes"]),
            "avg_call_latency_s": float(teaching_batch["avg_call_latency_s"]),
            "wall_s": float(teaching_batch["wall_s"]),
        },
        "both_gates": {
            "n_total": len(keys),
            "n_evaluated": len(both_q4),
            "n_missing": both_missing,
            "q4_pass_rate": (sum(1 for x in both_q4 if x == "OK") / len(both_q4)) if both_q4 else 0.0,
            "stored_27b_pass_rate": (sum(1 for x in both_27b if x == "OK") / len(both_27b)) if both_27b else 0.0,
            "n_disagree": both_disagree,
            **both_kappa,
        },
    }
