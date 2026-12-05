"""CPU-only checks per Inbox #10 & #11:
1. Cross-tab of calibration's rule_true_qwen4_false (19 items) vs T-023 stored 27B & Agnes verdicts.
2. Tail 2,000-token repetition ratio (50-gram & 20-gram) on the 2 truncated generate outputs.

Privacy guarantee: ONLY emits numeric counts, hashes/IDs, and repetition ratios. Never prints problem or output text.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tools.qwen4_datagen.calibrate_grader import classify_answer_form, load_t023_dev_items


def _tokenize_for_rep(text: str, tokenizer: Any = None) -> Tuple[List[int], str]:
    if tokenizer is not None:
        return list(tokenizer.encode(text, add_special_tokens=False)), "qwen4_transformers"
    # Deterministic fallback token IDs via word/punct chunks (only used in offline unit tests without model dir).
    chunks = re.findall(r"\w+|[^\w\s]", text)
    ids = [hash(c) & 0x7FFFFFFF for c in chunks]
    return ids, "fallback_regex"


def compute_tail_repetition_stats(token_ids: Sequence[int], *, tail_n: int = 2000) -> Dict[str, Any]:
    tail = list(token_ids[-tail_n:]) if tail_n > 0 else list(token_ids)
    n = len(tail)
    stats: Dict[str, Any] = {
        "total_tokens": len(token_ids),
        "tail_tokens": n,
    }
    for g in (50, 20):
        if n < g:
            stats[f"ngram_{g}_total"] = 0
            stats[f"ngram_{g}_unique"] = 0
            stats[f"ngram_{g}_dup_occurrence_ratio"] = 0.0
            stats[f"ngram_{g}_repeated_token_coverage_ratio"] = 0.0
            stats[f"ngram_{g}_max_freq"] = 0
            continue
        grams = [tuple(tail[i : i + g]) for i in range(n - g + 1)]
        freq = Counter(grams)
        covered = [False] * n
        for i, gr in enumerate(grams):
            if freq[gr] >= 2:
                for j in range(i, i + g):
                    covered[j] = True
        total_g = len(grams)
        uniq_g = len(freq)
        dup_occ = (total_g - uniq_g) / total_g if total_g else 0.0
        cov_ratio = sum(1 for c in covered if c) / n if n else 0.0
        stats[f"ngram_{g}_total"] = total_g
        stats[f"ngram_{g}_unique"] = uniq_g
        stats[f"ngram_{g}_dup_occurrence_ratio"] = round(dup_occ, 6)
        stats[f"ngram_{g}_repeated_token_coverage_ratio"] = round(cov_ratio, 6)
        stats[f"ngram_{g}_max_freq"] = int(max(freq.values()))
    stats["is_looping"] = (
        stats["ngram_50_repeated_token_coverage_ratio"] >= 0.20
        or stats["ngram_50_max_freq"] >= 3
    )
    return stats


def cross_tab_rule_true_qwen4_false(
    *,
    items: Sequence[Dict[str, Any]],
    receipts_path: Path,
) -> Dict[str, Any]:
    by_key: Dict[str, Dict[str, Any]] = {}
    with receipts_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_key[str(r["item_key"])] = r

    cross_counts: Counter = Counter()
    by_form: Dict[str, Counter] = {}
    both_false = 0
    both_true = 0
    matched_count = 0

    for it in items:
        rec = by_key.get(it["item_key"]) or {}
        q_raw = rec.get("decision") or "unknown"
        q_bool = q_raw == "correct"
        rule_bool = bool(it["rule_verdict"])
        hy_bool = bool(it["hybrid_verdict"])
        if rule_bool and hy_bool and (not q_bool):
            matched_count += 1
            v27 = it.get("judge_27b_verdict")
            vag = it.get("agnes_verdict")
            key = f"27b={v27}|agnes={vag}"
            cross_counts[key] += 1
            form = classify_answer_form(it.get("answer", ""))
            by_form.setdefault(form, Counter())[key] += 1
            if v27 is False and vag is False:
                both_false += 1
            elif v27 is True and vag is True:
                both_true += 1

    return {
        "rule_true_qwen4_false_count": matched_count,
        "both_27b_and_agnes_false": both_false,
        "both_27b_and_agnes_true": both_true,
        "cross_27b_x_agnes": dict(sorted(cross_counts.items())),
        "by_answer_form": {
            k: dict(sorted(v.items())) for k, v in sorted(by_form.items())
        },
    }


def analyze_truncated_generate_repetition(
    *,
    trial_dir: Path,
    tokenizer_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    tokenizer = None
    if tokenizer_dir is not None and tokenizer_dir.is_dir():
        try:
            from transformers import AutoTokenizer  # type: ignore

            tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
        except Exception:
            tokenizer = None

    records: List[Dict[str, Any]] = []
    tokenizer_mode = "none"
    for band in ("easier", "mixed", "harder"):
        db_path = trial_dir / band / "queue.sqlite"
        if not db_path.is_file():
            continue
        conn = sqlite3.connect(str(db_path))
        try:
            rows = conn.execute(
                "SELECT id, payload, result FROM jobs WHERE kind = 'generate' AND state = 'unknown'"
            ).fetchall()
        finally:
            conn.close()
        for jid, payload_s, result_s in rows:
            res = json.loads(result_s) if result_s else {}
            if res.get("reason") != "incomplete_response":
                continue
            payload = json.loads(payload_s)
            sid = str((payload.get("source") or {}).get("source_id") or "")
            proposal = payload.get("proposal")
            raw = ((res.get("receipt") or {}).get("raw_response") or {})
            choices = raw.get("choices") or []
            msg = (choices[0].get("message") or {}) if choices else {}
            finish_reason = choices[0].get("finish_reason") if choices else None
            reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            content = msg.get("content") or ""
            combined = "\n".join(part for part in (reasoning, content) if part)
            toks, tokenizer_mode = _tokenize_for_rep(combined, tokenizer=tokenizer)
            usage_ct = ((raw.get("usage") or {}).get("completion_tokens"))
            rep_stats = compute_tail_repetition_stats(toks, tail_n=2000)
            records.append(
                {
                    "job_id": jid,
                    "source_id": sid,
                    "direction_band": band,
                    "proposal": proposal,
                    "finish_reason": finish_reason,
                    "usage_completion_tokens": usage_ct,
                    "has_reasoning": bool(reasoning),
                    "has_content": bool(content),
                    "tokenizer_mode": tokenizer_mode,
                    **rep_stats,
                }
            )

    return {
        "truncated_count": len(records),
        "tokenizer_mode": tokenizer_mode,
        "records": records,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_base = Path(os.environ.get("PRO5000_BASE", str(Path.home() / "bzhang" / "a_group_pro5000")))
    default_run = default_base / "runs" / "t046_qwen4_datagen"
    ap = argparse.ArgumentParser(description="T-046 CPU-only post Stage 1 checks (Inbox #10).")
    ap.add_argument("--base", type=Path, default=default_base)
    ap.add_argument("--t023-dir", type=Path, default=None)
    ap.add_argument("--receipts", type=Path, default=default_run / "calibration" / "calibration_receipts.jsonl")
    ap.add_argument("--trial-dir", type=Path, default=default_run / "trial")
    ap.add_argument("--tokenizer-dir", type=Path, default=Path("/dev/shm/zhujie_a_group/Qwen4-35B-A3B"))
    ap.add_argument("--out-dir", type=Path, default=default_run / "stage1_post_checks")
    args = ap.parse_args(argv)

    os.umask(0o077)
    args.out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    t023_dir = args.t023_dir or (args.base / "runs" / "t023_stage2_20261125_163319")
    items = load_t023_dev_items(t023_dir)

    cross = cross_tab_rule_true_qwen4_false(items=items, receipts_path=args.receipts)
    trunc = analyze_truncated_generate_repetition(trial_dir=args.trial_dir, tokenizer_dir=args.tokenizer_dir)
    summary = {
        "rule_true_qwen4_false_cross": cross,
        "truncated_generate_repetition": trunc,
    }
    out_path = args.out_dir / "post_checks_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(out_path, 0o600)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
