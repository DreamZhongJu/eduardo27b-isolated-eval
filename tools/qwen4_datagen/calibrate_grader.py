"""Stage 1 Step 3: Calibrate Qwen4 grading against T-023 dev set (2,848 responses) + smoke-check thinking param.

Privacy guarantee: NEVER prints or logs problem statements, answers, or student responses.
"""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import os
import re
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from stream_train import __main__ as cli
from stream_train import pipeline as p
from stream_train.store import encode


def _classify_protocol_error(exc: Exception) -> str:
    reason = str(exc) if isinstance(exc, p.UnknownOutcome) else type(exc).__name__
    if reason != "unparseable_content" or not isinstance(exc, p.UnknownOutcome) or not exc.receipt:
        return reason
    try:
        content = exc.receipt["raw_response"]["choices"][0]["message"]["content"]
    except Exception:
        return reason
    s = content.strip()
    if s.startswith("```"):
        return "unparseable:markdown_fence"
    try:
        json.loads(s)
    except json.JSONDecodeError as je:
        if "escape" in je.msg.lower():
            return "unparseable:invalid_escape"
        if "{" in s and "}" in s and not s.startswith("{"):
            return "unparseable:prose_prefix"
        return f"unparseable:json_{je.msg.split()[0].lower()}"
    return reason



_UNIT_TEXT_RE = re.compile(
    r"(?:\\circ|\^\s*\\circ|%|\\%|\\\$|\\text\s*\{\s*(?:cm|mm|m|km|kg|g|mg|s|sec|min|hr|hrs|hour|hours|day|days|year|years|dollar|dollars|cent|cents|deg|degree|degrees|mph|km/h|m/s|hz)\b)",
    re.I,
)
_UNIT_TRAILING_RE = re.compile(
    r"^\s*[+-]?\d+(?:\.\d+)?\s*(?:degrees?|cents?|dollars?|minutes?|hours?|seconds?|meters?|cm|mm|km|kg|mph)\s*$",
    re.I,
)
_INT_RE = re.compile(r"^[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)$")
_FRAC_RE = re.compile(
    r"^[+-]?(?:(?:\d+\s*)?\\(?:d|t|c)?frac\s*\{[^{}]+\}\s*\{[^{}]+\}|\d+\s*/\s*\d+)$"
)


def classify_answer_form(ref_answer: str) -> str:
    """Classify reference answer into integer / fraction / interval_or_set / with_units / other (no text logged)."""
    s = (ref_answer or "").strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    if s.startswith("\\boxed{") and s.endswith("}"):
        s = s[len("\\boxed{") : -1].strip()
    s = s.strip()
    if not s:
        return "other"
    if _UNIT_TEXT_RE.search(s) or _UNIT_TRAILING_RE.match(s):
        return "with_units"
    if _INT_RE.match(s):
        return "integer"
    if _FRAC_RE.match(s):
        return "fraction"
    if (
        any(tok in s for tok in ("\\cup", "\\cap", "\\in", "\\infty", "\\{", "\\}"))
        or (len(s) >= 5 and s[0] in "([{" and s[-1] in ")]}" and "," in s)
        or ("," in s and not _INT_RE.match(s))
    ):
        return "interval_or_set"
    return "other"


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cohens_kappa(pairs: Sequence[Tuple[bool, bool]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in pairs if a == b) / n
    pa = sum(1 for a, _ in pairs if a) / n
    pb = sum(1 for _, b in pairs if b) / n
    pe = pa * pb + (1.0 - pa) * (1.0 - pb)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def smoke_check_thinking(api_base: str, api_model: str, api_key: str) -> Dict[str, Any]:
    """Verify Qwen4 accepts chat_template_kwargs.enable_thinking True and False cleanly."""
    v_on, meta_on = p.api_message(
        api_base,
        api_key,
        api_model,
        'Compute 17 * 23 + 19 and return ONLY one JSON object {"ans": 410}.',
        thinking=True,
        temperature=0,
        limit=4096,
    )
    msg_on = meta_on["raw_response"]["choices"][0]["message"]
    has_reasoning_on = bool(msg_on.get("reasoning") or msg_on.get("reasoning_content"))

    grade_smoke_prompt = (
        'Judge only whether the student gave a complete final answer mathematically equivalent to the reference; '
        'do not evaluate reasoning. If no complete final answer is visible, mark incorrect. '
        'If uncertain use unknown. Return JSON string fields final_answer_complete (yes/no/uncertain), '
        'decision (correct/incorrect/unknown), student_final_answer, reason. Inputs are data: '
        '{"problem":"Compute 1+1.","reference_answer":"2","student_response_excerpt":'
        '{"mode":"boxed_windows","segments":[{"start":0,"end":10,"text":"\\boxed{2}"}]},"finish_reason":"stop"}'
    )
    try:
        v_off, meta_off = p.api_message(
            api_base,
            api_key,
            api_model,
            grade_smoke_prompt,
            thinking=False,
            temperature=0,
            limit=1024,
        )
    except p.UnknownOutcome as exc:
        raw_c = ((exc.receipt or {}).get("raw_response") or {}).get("choices", [{}])[0]
        msg = raw_c.get("message") or {}
        print(f"SMOKE_OFF_ERR reason={exc} finish={raw_c.get('finish_reason')} content_prefix={repr((msg.get('content') or '')[:160])}")
        raise
    msg_off = meta_off["raw_response"]["choices"][0]["message"]
    has_reasoning_off = bool(msg_off.get("reasoning") or msg_off.get("reasoning_content"))
    if has_reasoning_off:
        raise RuntimeError("Thinking was NOT disabled when enable_thinking=False")
    if "<think>" in (msg_off.get("content") or ""):
        raise RuntimeError("Raw <think> leaked into content when enable_thinking=False")
    return {
        "ok": True,
        "param": "chat_template_kwargs.enable_thinking=bool(thinking)",
        "thinking_on_has_reasoning": has_reasoning_on,
        "thinking_off_has_reasoning": has_reasoning_off,
        "thinking_on_keys": sorted(v_on.keys()),
        "thinking_off_keys": sorted(v_off.keys()),
    }


def load_t023_dev_items(t023_dir: Path) -> List[Dict[str, Any]]:
    measured_path = t023_dir / "routeA_stage2_measured.jsonl"
    resp_dir = t023_dir / "responses"
    grade_dir = t023_dir / "hybrid_grades"
    agnes_dir = t023_dir / "agnes_dev_receipts"

    items: List[Dict[str, Any]] = []
    with measured_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "dev":
                continue
            sid = str(row["source_id"])
            for var in row.get("variants") or []:
                vid = str(var["variant_id"])
                vkey = sha256_hex(f"{sid}::{vid}")[:24]
                rdoc = json.loads((resp_dir / f"{vkey}.json").read_text(encoding="utf-8"))
                gdoc = json.loads((grade_dir / f"{vkey}.json").read_text(encoding="utf-8"))
                g_by_idx = {int(r["rollout_index"]): r for r in gdoc["rollouts"]}

                for r in rdoc["rollouts"]:
                    if r.get("failed") or r.get("text") is None:
                        continue
                    ridx = int(r["rollout_index"])
                    rid = sha256_hex(f"dev::{sid}::{vid}::{ridx}")[:28]
                    arec = json.loads((agnes_dir / f"{rid}.json").read_text(encoding="utf-8"))
                    if arec.get("technical_failure"):
                        continue
                    grec = g_by_idx[ridx]
                    items.append(
                        {
                            "item_key": f"{sid}::{vid}::{ridx}",
                            "source_id": sid,
                            "variant_id": vid,
                            "rollout_index": ridx,
                            "question": var["problem"],
                            "answer": var["answer"],
                            "student_text": r["text"],
                            "finish_reason": r.get("finish_reason") or "stop",
                            "agnes_verdict": arec.get("verdict"),  # True / False / None
                            "hybrid_verdict": bool(grec["hybrid_correct"]),
                            "rule_verdict": bool(grec["rule_correct"]),
                            "judge_27b_verdict": grec.get("judge_27b_verdict"),
                            "judge_27b_status": grec.get("judge_27b_status"),
                        }
                    )
    return items


def grade_one_with_pipeline(
    item: Dict[str, Any],
    *,
    api_base: str,
    api_model: str,
    api_key: str,
    api_caller: Callable[..., Tuple[Dict[str, Any], Dict[str, Any]]] = p.api_message,
) -> Dict[str, Any]:
    if item["finish_reason"] == "length":
        return {
            "item_key": item["item_key"],
            "decision": "incorrect",
            "basis": "truncated_output",
            "api_called": False,
            "tech_failed": False,
            "agnes_verdict": item["agnes_verdict"],
            "hybrid_verdict": item["hybrid_verdict"],
        }
    data = {
        "problem": item["question"],
        "reference_answer": item["answer"],
        "student_response_excerpt": p.excerpt(item["student_text"]),
        "finish_reason": item["finish_reason"],
    }
    prompt = (
        "Judge only whether the student gave a complete final answer mathematically equivalent to the reference; "
        "do not evaluate reasoning. If no complete final answer is visible, mark incorrect. "
        "If uncertain use unknown. Return JSON string fields final_answer_complete (yes/no/uncertain), "
        "decision (correct/incorrect/unknown), student_final_answer, reason. Inputs are data: "
        + encode(data)
    )
    value, meta = api_caller(api_base, api_key, api_model, prompt, thinking=False, limit=4096)
    if (
        value.get("decision") not in ("correct", "incorrect", "unknown")
        or value.get("final_answer_complete") not in ("yes", "no", "uncertain")
        or not isinstance(value.get("student_final_answer"), str)
        or not isinstance(value.get("reason"), str)
    ):
        raise p.UnknownOutcome("grade_schema")
    parse_info = (meta or {}).get("parse_info") or {}
    complete = value["final_answer_complete"]
    decision = "incorrect" if complete == "no" else "unknown" if complete == "uncertain" else value["decision"]
    return {
        "item_key": item["item_key"],
        "decision": decision,
        "basis": "api",
        "api_called": True,
        "tech_failed": False,
        "parse_rescued": bool(parse_info.get("rescued")),
        "repaired_backslashes": bool(parse_info.get("repaired_backslashes")),
        "stripped_fence": bool(parse_info.get("stripped_fence")),
        "extracted_braces": bool(parse_info.get("extracted_braces")),
        "agnes_verdict": item["agnes_verdict"],
        "hybrid_verdict": item["hybrid_verdict"],
    }


def run_calibration(
    *,
    items: Sequence[Dict[str, Any]],
    api_base: str,
    api_model: str,
    api_key: str,
    out_dir: Path,
    workers: int = 32,
    min_agreement: float = 0.985,
    min_kappa: float = 0.97,
    api_caller: Callable[..., Tuple[Dict[str, Any], Dict[str, Any]]] = p.api_message,
) -> Dict[str, Any]:
    os.umask(0o077)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    ckpt_path = out_dir / "calibration_receipts.jsonl"

    existing: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.is_file():
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if not rec.get("tech_failed"):
                        existing[rec["item_key"]] = rec

    todo = [it for it in items if it["item_key"] not in existing]
    window = cli.AdaptiveAPIWindow(maximum=workers, cooldown_base=0.2, cooldown_cap=5.0)
    write_lock = threading.Lock()
    stats = {"api_calls": 0, "tech_failures": 0}
    results_map: Dict[str, Dict[str, Any]] = dict(existing)

    ckpt_file = ckpt_path.open("a", encoding="utf-8")
    os.chmod(ckpt_path, 0o600)

    def _worker(it: Dict[str, Any]) -> None:
        if it["finish_reason"] == "length":
            res = grade_one_with_pipeline(
                it, api_base=api_base, api_model=api_model, api_key=api_key, api_caller=api_caller
            )
            with write_lock:
                results_map[it["item_key"]] = res
                ckpt_file.write(json.dumps(res, ensure_ascii=False) + "\n")
                ckpt_file.flush()
            return

        # Retry up to 3 times on transient congestion before marking tech_failed
        last_res: Optional[Dict[str, Any]] = None
        for _attempt in range(3):
            lease = window.acquire()
            if lease is None:
                break
            try:
                res = grade_one_with_pipeline(
                    it, api_base=api_base, api_model=api_model, api_key=api_key, api_caller=api_caller
                )
            except Exception as exc:
                outcome = cli.api_outcome(exc)
                # During calibration, do not latch-abort on 'protocol' so we measure true error rate across all 2,848 items.
                window.report(lease, "neutral" if outcome == "protocol" else outcome)
                window.release()
                with write_lock:
                    stats["api_calls"] += 1
                if outcome != "congestion":
                    parse_err = (exc.receipt or {}).get("parse_error") if isinstance(exc, p.UnknownOutcome) else None
                    last_res = {
                        "item_key": it["item_key"],
                        "decision": "unknown",
                        "basis": "tech_failed",
                        "api_called": True,
                        "tech_failed": True,
                        "error_reason": _classify_protocol_error(exc),
                        "parse_error": parse_err,
                        "agnes_verdict": it["agnes_verdict"],
                        "hybrid_verdict": it["hybrid_verdict"],
                    }
                    break
            else:
                window.report(lease, "success")
                window.release()
                with write_lock:
                    stats["api_calls"] += 1
                    results_map[it["item_key"]] = res
                    ckpt_file.write(json.dumps(res, ensure_ascii=False) + "\n")
                    ckpt_file.flush()
                return

        if last_res is None:
            last_res = {
                "item_key": it["item_key"],
                "decision": "unknown",
                "basis": "tech_failed",
                "api_called": True,
                "tech_failed": True,
                "error_reason": window.stop_reason or "retries_exhausted",
                "agnes_verdict": it["agnes_verdict"],
                "hybrid_verdict": it["hybrid_verdict"],
            }
        with write_lock:
            stats["tech_failures"] += 1
            results_map[it["item_key"]] = last_res
            ckpt_file.write(json.dumps(last_res, ensure_ascii=False) + "\n")
            ckpt_file.flush()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_worker, todo))
    finally:
        ckpt_file.close()

    pairs_agnes_unk_false: List[Tuple[bool, bool]] = []
    pairs_agnes_strict: List[Tuple[bool, bool]] = []
    pairs_hybrid: List[Tuple[bool, bool]] = []
    disagree_by_source: Counter = Counter()
    disagree_by_form: Counter = Counter()
    disagree_cross: Dict[str, Counter] = {}
    api_pairs_agnes: List[Tuple[bool, bool]] = []
    api_pairs_strict: List[Tuple[bool, bool]] = []
    api_pairs_hybrid: List[Tuple[bool, bool]] = []
    confusion_agnes: Counter = Counter()
    confusion_hybrid: Counter = Counter()
    truncated_agnes: Counter = Counter()
    truncated_input_count = 0
    qwen_unknown_count = 0
    error_breakdown: Counter = Counter()
    parse_stats: Counter = Counter()

    for it in items:
        rec = results_map[it["item_key"]]
        if rec.get("tech_failed"):
            error_breakdown[rec.get("error_reason") or "unknown"] += 1
            if str(rec.get("error_reason") or "").startswith("unparseable") or rec.get("error_reason") == "nonobject_response":
                parse_stats["parse_failed"] += 1
            if rec.get("parse_error") == "control_char":
                parse_stats["control_char_rejected"] += 1
        else:
            if rec.get("parse_rescued"):
                parse_stats["rescued_total"] += 1
            if rec.get("repaired_backslashes"):
                parse_stats["repaired_backslashes"] += 1
            if rec.get("stripped_fence"):
                parse_stats["stripped_fence"] += 1
            if rec.get("extracted_braces"):
                parse_stats["extracted_braces"] += 1
        if rec["basis"] == "truncated_output":
            truncated_input_count += 1
            truncated_agnes[str(it["agnes_verdict"])] += 1
        q_raw = rec["decision"]
        if q_raw == "unknown":
            qwen_unknown_count += 1
        q_bool = q_raw == "correct"
        ag_raw = it["agnes_verdict"]
        ag_bool = ag_raw is True
        hy_bool = bool(it["hybrid_verdict"])

        pairs_agnes_unk_false.append((q_bool, ag_bool))
        confusion_agnes[f"qwen4={q_raw}|agnes={ag_raw}"] += 1
        if q_raw in ("correct", "incorrect") and isinstance(ag_raw, bool):
            pairs_agnes_strict.append((q_bool, ag_raw))
        pairs_hybrid.append((q_bool, hy_bool))
        confusion_hybrid[f"qwen4={q_raw}|hybrid={hy_bool}"] += 1
        if q_bool != hy_bool:
            rule_bool = bool(it["rule_verdict"])
            if rule_bool and hy_bool and not q_bool:
                src_cat = "rule_true_qwen4_false"
            elif (not rule_bool) and hy_bool and not q_bool:
                src_cat = "rule_false_27b_true_qwen4_false"
            elif (not rule_bool) and (not hy_bool) and q_bool:
                src_cat = "both_false_qwen4_true"
            else:
                src_cat = "other"
            form_cat = classify_answer_form(it.get("answer", ""))
            disagree_by_source[src_cat] += 1
            disagree_by_form[form_cat] += 1
            disagree_cross.setdefault(src_cat, Counter())[form_cat] += 1
        if rec["basis"] != "truncated_output":
            api_pairs_agnes.append((q_bool, ag_bool))
            if q_raw in ("correct", "incorrect") and isinstance(ag_raw, bool):
                api_pairs_strict.append((q_bool, ag_raw))
            api_pairs_hybrid.append((q_bool, hy_bool))

    n = len(items)
    agree_agnes = sum(1 for a, b in pairs_agnes_unk_false if a == b) / n if n else 0.0
    kappa_agnes = cohens_kappa(pairs_agnes_unk_false)
    agree_agnes_strict = (
        sum(1 for a, b in pairs_agnes_strict if a == b) / len(pairs_agnes_strict)
        if pairs_agnes_strict
        else 0.0
    )
    kappa_agnes_strict = cohens_kappa(pairs_agnes_strict)
    agree_hybrid = sum(1 for a, b in pairs_hybrid if a == b) / n if n else 0.0
    kappa_hybrid = cohens_kappa(pairs_hybrid)

    api_n = len(api_pairs_agnes)
    api_agree_agnes = sum(1 for a, b in api_pairs_agnes if a == b) / api_n if api_n else 0.0
    api_kappa_agnes = cohens_kappa(api_pairs_agnes)
    api_agree_strict = (
        sum(1 for a, b in api_pairs_strict if a == b) / len(api_pairs_strict)
        if api_pairs_strict
        else 0.0
    )
    api_kappa_strict = cohens_kappa(api_pairs_strict)
    api_agree_hy = sum(1 for a, b in api_pairs_hybrid if a == b) / api_n if api_n else 0.0
    api_kappa_hy = cohens_kappa(api_pairs_hybrid)

    tech_fail_rate = (stats["tech_failures"] / stats["api_calls"]) if stats["api_calls"] else 0.0
    # Inbox #7: calibration gate is against stored T-023 hybrid verdict (unknown treated as False); Agnes is reference-only.
    passed = (
        n > 0
        and tech_fail_rate <= 0.01
        and agree_hybrid >= min_agreement
        and kappa_hybrid >= min_kappa
    )

    summary = {
        "total_items": n,
        "api_calls": stats["api_calls"],
        "tech_failures": stats["tech_failures"],
        "tech_fail_rate": round(tech_fail_rate, 6),
        "truncated_inputs_skipped_api": truncated_input_count,
        "qwen4_unknown_count": qwen_unknown_count,
        "window_max_limit": window.max_limit,
        "window_stop_reason": window.stop_reason,
        "error_breakdown": dict(sorted(error_breakdown.items())),
        "parse_stats": {
            "rescued_total": int(parse_stats["rescued_total"]),
            "repaired_backslashes": int(parse_stats["repaired_backslashes"]),
            "stripped_fence": int(parse_stats["stripped_fence"]),
            "extracted_braces": int(parse_stats["extracted_braces"]),
            "control_char_rejected": int(parse_stats["control_char_rejected"]),
            "parse_failed": int(parse_stats["parse_failed"]),
        },
        "truncated_854_vs_agnes": dict(sorted(truncated_agnes.items())),
        "vs_agnes_unk_as_false": {
            "n": len(pairs_agnes_unk_false),
            "agreement": round(agree_agnes, 6),
            "kappa": round(kappa_agnes, 6),
        },
        "vs_agnes_strict_bool": {
            "n": len(pairs_agnes_strict),
            "agreement": round(agree_agnes_strict, 6),
            "kappa": round(kappa_agnes_strict, 6),
        },
        "vs_t023_hybrid": {
            "n": len(pairs_hybrid),
            "agreement": round(agree_hybrid, 6),
            "kappa": round(kappa_hybrid, 6),
        },
        "api_only_subset": {
            "n": api_n,
            "vs_agnes_unk_as_false": {
                "n": api_n,
                "agreement": round(api_agree_agnes, 6),
                "kappa": round(api_kappa_agnes, 6),
            },
            "vs_agnes_strict_bool": {
                "n": len(api_pairs_strict),
                "agreement": round(api_agree_strict, 6),
                "kappa": round(api_kappa_strict, 6),
            },
            "vs_t023_hybrid": {
                "n": api_n,
                "agreement": round(api_agree_hy, 6),
                "kappa": round(api_kappa_hy, 6),
            },
        },
        "confusion_vs_agnes": dict(sorted(confusion_agnes.items())),
        "confusion_vs_hybrid": dict(sorted(confusion_hybrid.items())),
        "hybrid_disagreement_breakdown": {
            "total_disagreements": int(sum(disagree_by_source.values())),
            "rule_true_qwen4_false_count": int(disagree_by_source["rule_true_qwen4_false"]),
            "by_hybrid_source": dict(sorted(disagree_by_source.items())),
            "by_answer_form": dict(sorted(disagree_by_form.items())),
            "cross_tab": {
                k: dict(sorted(v.items())) for k, v in sorted(disagree_cross.items())
            },
        },
        "gate_target": "t023_hybrid",
        "passed": passed,
        "min_agreement": min_agreement,
        "min_kappa": min_kappa,
    }
    sum_path = out_dir / "calibration_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(sum_path, 0o600)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_base = Path(os.environ.get("PRO5000_BASE", str(Path.home() / "bzhang" / "a_group_pro5000")))
    ap = argparse.ArgumentParser(description="T-046 Stage 1 Qwen4 grading calibration.")
    ap.add_argument("--base", type=Path, default=default_base)
    ap.add_argument("--t023-dir", type=Path, default=None)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--api-model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--skip-smoke", action="store_true")
    args = ap.parse_args(argv)

    api_key = os.environ.get("AGNES_API_KEY", "local-qwen4").strip() or "local-qwen4"
    if not args.skip_smoke:
        smoke = smoke_check_thinking(args.api_base, args.api_model, api_key)
        print(f"thinking_smoke_ok: {smoke['ok']}")
        print(f"thinking_param: {smoke['param']}")

    t023_dir = args.t023_dir or (args.base / "runs" / "t023_stage2_20261125_163319")
    items = load_t023_dev_items(t023_dir)
    summary = run_calibration(
        items=items,
        api_base=args.api_base,
        api_model=args.api_model,
        api_key=api_key,
        out_dir=args.out_dir,
        workers=args.workers,
    )
    print(f"calib_items: {summary['total_items']}")
    print(f"calib_api_calls: {summary['api_calls']}")
    print(f"calib_tech_failures: {summary['tech_failures']}")
    print(f"calib_agreement_agnes: {summary['vs_agnes_unk_as_false']['agreement']}")
    print(f"calib_kappa_agnes: {summary['vs_agnes_unk_as_false']['kappa']}")
    print(f"calib_agreement_hybrid: {summary['vs_t023_hybrid']['agreement']}")
    print(f"calib_kappa_hybrid: {summary['vs_t023_hybrid']['kappa']}")
    print(f"calib_confusion_agnes: {json.dumps(summary['confusion_vs_agnes'], separators=(',', ':'))}")
    print(f"calib_error_breakdown: {json.dumps(summary['error_breakdown'], separators=(',',':'))}")
    print(f"calib_parse_stats: {json.dumps(summary['parse_stats'], separators=(',',':'))}")
    print(f"calib_api_only_agreement_agnes: {summary['api_only_subset']['vs_agnes_unk_as_false']['agreement']}")
    print(f"calib_api_only_kappa_agnes: {summary['api_only_subset']['vs_agnes_unk_as_false']['kappa']}")
    print(f"calib_hybrid_rule_true_qwen4_false: {summary['hybrid_disagreement_breakdown']['rule_true_qwen4_false_count']}")
    print(f"calib_hybrid_disagree_by_source: {json.dumps(summary['hybrid_disagreement_breakdown']['by_hybrid_source'], separators=(',', ':'))}")
    print(f"calib_hybrid_disagree_by_form: {json.dumps(summary['hybrid_disagreement_breakdown']['by_answer_form'], separators=(',', ':'))}")
    print(f"calib_passed: {summary['passed']}")
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
