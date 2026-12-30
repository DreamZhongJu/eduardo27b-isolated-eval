"""LIVE local Qwen4 (thinking OFF) classifier for J-002 Section 6 Tables 7 & 8.

Reads directly from Step 2-3's persisted run_dir JSONLs (NO pre-baked records required!),
calls local Qwen4 OpenAI endpoint (or --synthetic-backend for cu04 end-to-end tests),
writes machine-local 0600 O_EXCL ID-only JSONLs, then immediately builds Tables 2-10.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from t093_error_explanation.clients import OpenAIChatBackend
from t093_error_explanation.isolation import assert_not_test_set_path
from .build_tables import _write_json_excl_0600, _write_text_excl_0600, build_all_tables
from .qwen4_classify_hook import (
    build_table7_prompt,
    build_table8_prompt,
    normalize_backfire_reason,
    normalize_error_category,
    write_id_only_jsonl_excl_0600,
)

_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}")


def _read_json(path: Path) -> dict[str, Any]:
    assert_not_test_set_path(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    assert_not_test_set_path(path)
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _extract_json_obj(raw: str) -> Optional[dict[str, Any]]:
    text = str(raw or "").strip()
    if not text:
        return None
    for m in reversed(list(_JSON_OBJ_RE.finditer(text))):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _extract_example_and_ref_from_teacher_msg(t_msgs: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    """Extract [EXAMPLE] and [COMPLETE SOLUTION] sections from persisted teacher_messages."""
    if not t_msgs:
        return "", ""
    txt = str(t_msgs[0].get("content") or "")
    ex = ref = ""
    if "[EXAMPLE]" in txt and "[COMPLETE SOLUTION]" in txt:
        after_ex = txt.split("[EXAMPLE]", 1)[1]
        ex, after_sol = after_ex.split("[COMPLETE SOLUTION]", 1)
        if "[STUDENT'S WRONG ATTEMPTS]" in after_sol:
            ref = after_sol.split("[STUDENT'S WRONG ATTEMPTS]", 1)[0]
        else:
            ref = after_sol
    return ex.strip(), ref.strip()


class _SyntheticQwen4Backend:
    async def chat_n(self, *, messages: Sequence[Mapping[str, str]], **kwargs: Any) -> list[dict[str, Any]]:
        body = str(messages[0].get("content") or "")
        if "error_category" in body:
            return [{"content": '{"error_category": "CALC_ERROR", "addressed_error": true}', "finish_reason": "stop"}]
        return [{"content": '{"reason": "TOO_VERBOSE"}', "finish_reason": "stop"}]

    async def close(self) -> None:
        return None


async def run_live_classification(
    *,
    run_dir: Path,
    out_dir: Path,
    backend: Any,
    bootstrap_samples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    assert_not_test_set_path(run_dir)
    assert_not_test_set_path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"out_dir must be fresh/empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cross_eval = _read_json(run_dir / "cross_homework_eval.json")
    ex_rows = _read_jsonl(run_dir / "example_attempts.jsonl")
    t_rows = _read_jsonl(run_dir / "teacher_candidates.jsonl")

    ex_by_sid = {str(r["source_id"]): r for r in ex_rows}
    valid_cand_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    first_valid_by_sid: dict[str, dict[str, Any]] = {}
    for r in t_rows:
        sid = str(r["source_id"])
        si = int(r["slot_idx"])
        if r.get("valid") is True:
            valid_cand_by_key[(sid, si)] = r
            first_valid_by_sid.setdefault(sid, r)

    per_prob = {str(p["source_id"]): p for p in (cross_eval.get("per_problem") or ())}
    delta_by_sid = {
        sid: float(p["avg_delta_pp"])
        for sid, p in per_prob.items()
        if "avg_delta_pp" in p and p["avg_delta_pp"] is not None
    }
    worst20_ids = [sid for sid, _ in sorted(delta_by_sid.items(), key=lambda kv: (kv[1], kv[0]))[:20]]

    calls = 0
    failures = 0
    t7_out: list[dict[str, Any]] = []
    t8_out: list[dict[str, Any]] = []

    for sid in sorted(delta_by_sid):
        p = per_prob[sid]
        pick1 = p.get("pick_from_hw1")
        cand = valid_cand_by_key.get((sid, int(pick1))) if pick1 is not None else None
        if cand is None:
            cand = first_valid_by_sid.get(sid)
        if cand is None:
            t7_out.append({"source_id": sid, "error_category": None, "addressed_error": None, "parse_ok": False})
            continue
        ex_prob, ref_sol = _extract_example_and_ref_from_teacher_msg(cand.get("teacher_messages") or ())
        wrongs = [str(a.get("text") or "") for a in ((ex_by_sid.get(sid) or {}).get("selected_attempts") or ())]
        msgs = build_table7_prompt(
            example_problem=ex_prob,
            ref_solution=ref_sol,
            wrong_attempts=wrongs,
            explanation=str(cand.get("explanation") or ""),
        )
        calls += 1
        try:
            res = await backend.chat_n(messages=msgs, n=1, temperature=0.0, top_p=1.0, max_tokens=256, enable_thinking=False)
            obj = _extract_json_obj(str(res[0].get("content") or ""))
        except Exception:
            failures += 1
            obj = None
        valid_cats = {"CALC_ERROR", "MISSED_CONDITION", "CONCEPT_ERROR", "METHOD_ERROR", "OTHER", "算错", "漏条件", "概念错", "方法错", "其他"}
        raw_cat = obj.get("error_category") if isinstance(obj, dict) else None
        raw_addr = obj.get("addressed_error") if isinstance(obj, dict) else None
        if (
            obj is None
            or not isinstance(raw_cat, str)
            or (raw_cat.strip() not in valid_cats and raw_cat.strip().upper() not in valid_cats)
            or not isinstance(raw_addr, bool)
        ):
            t7_out.append({"source_id": sid, "error_category": None, "addressed_error": None, "parse_ok": False})
        else:
            t7_out.append({
                "source_id": sid,
                "error_category": normalize_error_category(raw_cat),
                "addressed_error": raw_addr,
                "parse_ok": True,
            })

    for sid in worst20_ids:
        p = per_prob[sid]
        pick1 = p.get("pick_from_hw1")
        cand = valid_cand_by_key.get((sid, int(pick1))) if pick1 is not None else None
        if cand is None:
            cand = first_valid_by_sid.get(sid)
        if cand is None:
            t8_out.append({"source_id": sid, "reason": None, "parse_ok": False})
            continue
        ex_prob, ref_sol = _extract_example_and_ref_from_teacher_msg(cand.get("teacher_messages") or ())
        wrongs = [str(a.get("text") or "") for a in ((ex_by_sid.get(sid) or {}).get("selected_attempts") or ())]
        msgs = build_table8_prompt(
            example_problem=ex_prob,
            ref_solution=ref_sol,
            wrong_attempts=wrongs,
            explanation=str(cand.get("explanation") or ""),
        )
        calls += 1
        try:
            res = await backend.chat_n(messages=msgs, n=1, temperature=0.0, top_p=1.0, max_tokens=256, enable_thinking=False)
            obj = _extract_json_obj(str(res[0].get("content") or ""))
        except Exception:
            failures += 1
            obj = None
        valid_rs = {"MISSED_ERROR", "WRONG_EXPLANATION", "TOO_VERBOSE", "STUDENT_IGNORED", "OTHER", "没讲到错点", "讲解本身有错", "讲太多", "学生没理会", "其他"}
        raw_rs = obj.get("reason") if isinstance(obj, dict) else None
        if (
            obj is None
            or not isinstance(raw_rs, str)
            or (raw_rs.strip() not in valid_rs and raw_rs.strip().upper() not in valid_rs)
        ):
            t8_out.append({"source_id": sid, "reason": None, "parse_ok": False})
        else:
            t8_out.append({"source_id": sid, "reason": normalize_backfire_reason(raw_rs), "parse_ok": True})

    t7_path = out_dir / "qwen4_table7.jsonl"
    t8_path = out_dir / "qwen4_table8.jsonl"
    write_id_only_jsonl_excl_0600(t7_path, t7_out, frozenset({"source_id", "error_category", "addressed_error", "parse_ok"}))
    write_id_only_jsonl_excl_0600(t8_path, t8_out, frozenset({"source_id", "reason", "parse_ok"}))

    bundle, md = build_all_tables(
        run_dir,
        qwen4_table7_jsonl=t7_path,
        qwen4_table8_jsonl=t8_path,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    _write_json_excl_0600(out_dir / "tables_2_to_10.json", bundle)
    _write_text_excl_0600(out_dir / "tables_2_to_10.md", md)
    return {
        "status": "QWEN4_CLASSIFY_AND_TABLES_OK",
        "rc": 0,
        "calls": calls,
        "failures": failures,
        "table7_classified": len(t7_out),
        "table8_classified": len(t8_out),
        "comparison_complete": bundle["table2"]["comparison_complete"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Live local Qwen4 classifier for J-002 Tables 7 & 8 + full Tables 2-10 build")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--judge-url", type=str, default=None)
    ap.add_argument("--judge-model", type=str, default="Qwen4-35B-A3B")
    ap.add_argument("--synthetic-backend", action="store_true")
    ap.add_argument("--bootstrap-samples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if args.synthetic_backend:
        backend: Any = _SyntheticQwen4Backend()
    else:
        if not args.judge_url:
            raise ValueError("Live mode requires --judge-url")
        backend = OpenAIChatBackend(base_url=args.judge_url, model=args.judge_model)

    async def _run() -> dict[str, Any]:
        try:
            return await run_live_classification(
                run_dir=args.run_dir,
                out_dir=args.out_dir,
                backend=backend,
                bootstrap_samples=args.bootstrap_samples,
                seed=args.seed,
            )
        finally:
            if hasattr(backend, "close"):
                try:
                    await backend.close()
                except Exception:
                    pass

    res = asyncio.run(_run())
    print("\n".join(f"{k}: {v}" for k, v in res.items()))
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
