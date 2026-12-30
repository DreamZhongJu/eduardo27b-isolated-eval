"""Conditional Table 10 4-row ablation runner (item 24, Section 6 lines 138-147).

Strictly gated: ONLY executes on a formal (non-smoke), rc=0, ref_failed_4x==0,
reconciled, outcome_check-approved batch with rebuilt cross_delta_pp > 0.0.
Each explanation arm averages 8 unpicked explanations (no picking!) across hw1 & hw2
with unified max_tokens=2048 and strict student/teacher isolation.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from t093_error_explanation.cli import _SyntheticStudentBackend, _SyntheticTeacherBackend, _synthetic_rule_verify
from t093_error_explanation.clients import OpenAIChatBackend, make_hf_token_counter, simple_whitespace_token_counter
from t093_error_explanation.constants import (
    STUDENT_MAX_TOKENS,
    STUDENT_TEMPERATURE,
    STUDENT_TOP_P,
    TEACHER_ENABLE_THINKING,
    TEACHER_MAX_TOKENS,
    TEACHER_NOTE_HEADER,
    TEACHER_SLOTS_TRAIN,
    TEACHER_TEMPERATURE,
    TEACHER_TOP_P,
)
from t093_error_explanation.grading import HybridMathGrader
from t093_error_explanation.isolation import (
    assert_not_test_set_path,
    assert_student_isolation,
    assert_teacher_isolation,
    build_student_homework_messages,
    build_teacher_messages,
    strip_thinking,
    validate_teacher_candidate,
)
from t093_error_explanation.manifest import load_manifest
from .build_tables import _build_table2_to_6, _write_json_excl_0600, build_table10_gate


def _read_json(path: Path) -> dict[str, Any]:
    assert_not_test_set_path(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    assert_not_test_set_path(path)
    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _build_blind_teacher_msgs(example_problem: str, ref_solution_visible: str) -> list[dict[str, str]]:
    """Teacher prompt WITHOUT any student wrong attempts (Table 10 row 2)."""
    body = (
        "You are a math teacher. The student already has the EXAMPLE and its COMPLETE SOLUTION. "
        "You are NOT shown any student mistakes.\n"
        "Write exactly two parts:\n"
        "<diagnosis>Brief note on the single hardest step/concept in this example.</diagnosis>\n"
        "<explanation>Speak to the student. Teach that key knowledge point clearly so they can solve "
        "a different problem alone. Do not rewrite the solution or write another problem.</explanation>\n\n"
        f"[EXAMPLE] {example_problem.strip()}\n"
        f"[COMPLETE SOLUTION] {ref_solution_visible.strip()}"
    )
    return [{"role": "user", "content": body}]


def _build_student_bare_hw_msgs(hw_problem: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"Solve the following problem carefully. Show your work and put your final answer in \\boxed{{}}.\n\nNew Homework Problem:\n{hw_problem.strip()}"}]


def _build_student_expl_only_msgs(example_problem: str, explanation: str, hw_problem: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": (
        f"Example Problem:\n{example_problem.strip()}\n\n"
        f"{TEACHER_NOTE_HEADER}\n{explanation.strip()}\n\n"
        f"New Homework Problem:\n{hw_problem.strip()}\n\n"
        "Put your final answer in \\boxed{}."
    )}]


async def _eval_student_8(student_backend: Any, grader: Any, msgs: Sequence[Mapping[str, str]], hw_prob: str, hw_ans: str, n: int = 8, seed: int = 42) -> tuple[Optional[float], int, int]:
    calls = n
    fails = 0
    try:
        choices = await student_backend.chat_n(messages=msgs, n=n, temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P, max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed)
        failed_all = False
    except Exception:
        return None, calls, n
    ok = corr = 0
    for i in range(n):
        if i >= len(choices):
            fails += 1
            continue
        ch = choices[i]
        gr = await grader.grade(question=hw_prob, gold_answer=hw_ans, response_text=str(ch.get("content") or ""), finish_reason=ch.get("finish_reason"))
        if gr["status"] == "ok":
            ok += 1
            if gr["is_correct"]:
                corr += 1
        elif gr["status"] == "technical_failure":
            fails += 1
    if ok != n:
        return None, calls, fails
    return corr / float(n), calls, fails


async def run_table10_ablation(
    *,
    step3_run_dir: Path,
    train_manifest: Path,
    out_dir: Path,
    teacher_backend: Any,
    student_backend: Any,
    grader: Any,
    count_tokens_fn: Callable[[str], int],
    n_slots: int = TEACHER_SLOTS_TRAIN,
    hw_attempts: int = 8,
    seed: int = 42,
    allow_missing_verdict_test: bool = False,
) -> dict[str, Any]:
    assert_not_test_set_path(step3_run_dir)
    assert_not_test_set_path(train_manifest)
    assert_not_test_set_path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"out_dir must be fresh/empty: {out_dir}")

    summary = _read_json(step3_run_dir / "summary.json")
    tables, _, _ = _build_table2_to_6(step3_run_dir, bootstrap_samples=200, seed=seed)
    oc = None
    for cand_oc in (step3_run_dir / "outcome_check.json", step3_run_dir.parent / "outcome_check" / "outcome_check.json"):
        if cand_oc.is_file():
            oc = _read_json(cand_oc)
            break
    fv = None
    for cand_v in (step3_run_dir / "final_run_verdict.json", step3_run_dir.parent / "final_run_verdict.json"):
        if cand_v.is_file():
            fv = _read_json(cand_v)
            break
    if not allow_missing_verdict_test and (oc is None or fv is None):
        return {"status": "TABLE10_MISSING_FINAL_VERDICT", "rc": 2, "enabled": False, "calls": 0, "failures": 0}
    gate = build_table10_gate(summary, tables["table2"], outcome_check=oc, final_run_verdict=fv)
    if not gate["enabled"]:
        return {"status": f"TABLE10_REFUSED_{gate['reason']}", "rc": 2, "enabled": False, "calls": 0, "failures": 0}

    ref_by_sid = {str(r["source_id"]): r for r in _read_jsonl(step3_run_dir / "ref_solutions.jsonl") if r.get("verified") is True}
    hw_meta_by_sid = {str(r["source_id"]): (r.get("homework_meta") or {}) for r in _read_jsonl(step3_run_dir / "homework_eval.jsonl")}
    ex_by_sid = {str(r["source_id"]): r for r in _read_jsonl(step3_run_dir / "example_attempts.jsonl")}
    t_rows = _read_jsonl(step3_run_dir / "teacher_candidates.jsonl")
    t_by_sid: dict[str, list[dict[str, Any]]] = {}
    for tr in t_rows:
        t_by_sid.setdefault(str(tr["source_id"]), []).append(tr)

    expected_eval_sids = set(t_by_sid.keys()) & set(ref_by_sid.keys())
    manifest_rows = [r for r in load_manifest(train_manifest, expected_split="train") if str(r["source_id"]) in expected_eval_sids]
    if {str(r["source_id"]) for r in manifest_rows} != expected_eval_sids:
        return {"status": "TABLE10_MANIFEST_COVERAGE_MISMATCH", "rc": 2, "enabled": False, "calls": 0, "failures": 0}
    if len(manifest_rows) < 2:
        raise ValueError("Table 10 wrong_problem_explanation requires >= 2 problems for deterministic derangement")

    arms: dict[str, list[Optional[float]]] = {
        "bare_homework": [],
        "blind_explanation": [],
        "wrong_problem_explanation": [],
        "explanation_only": [],
    }
    total_calls = 0
    total_fails = 0
    n_probs = len(manifest_rows)

    for idx, row in enumerate(manifest_rows):
        sid = str(row["source_id"])
        ex_prob = str(row["source_problem"])
        ref_rec = ref_by_sid[sid]
        ref_vis, _, unterm = strip_thinking(str(ref_rec["ref_solution_visible"]))
        if unterm or not ref_vis.strip():
            raise ValueError(f"{sid}: invalid ref_solution_visible")
        ref_tok = int(ref_rec["ref_visible_tokens"])
        hw1, hw2 = row["homeworks"][0], row["homeworks"][1]
        _hm = hw_meta_by_sid.get(sid) or {}
        _exp_h1 = str((_hm.get("hw1") or {}).get("homework_id") or "")
        _exp_h2 = str((_hm.get("hw2") or {}).get("homework_id") or "")
        if not _exp_h1 or not _exp_h2 or str(hw1.get("homework_id") or "") != _exp_h1 or str(hw2.get("homework_id") or "") != _exp_h2:
            return {"status": "TABLE10_HOMEWORK_PAIR_MISMATCH", "rc": 2, "enabled": False, "calls": total_calls, "failures": total_fails}
        hws = [(hw1["problem"], hw1["answer"], hw1.get("solution", "")), (hw2["problem"], hw2["answer"], hw2.get("solution", ""))]

        # 1. bare_homework (no example, no solution, no explanation)
        b_scores = []
        for h_i, (hp, ha, _) in enumerate(hws):
            sc, c, f = await _eval_student_8(student_backend, grader, _build_student_bare_hw_msgs(hp), hp, ha, n=hw_attempts, seed=seed + h_i)
            total_calls += c; total_fails += f
            b_scores.append(sc)
        arms["bare_homework"].append(None if any(x is None for x in b_scores) else sum(b_scores) / 2.0)

        # 2. blind_explanation (8 unpicked, NO wrong attempts)
        blind_msgs = _build_blind_teacher_msgs(ex_prob, ref_vis)
        b_txt = blind_msgs[0]["content"]
        if "[STUDENT'S WRONG ATTEMPTS]" in b_txt:
            raise RuntimeError("ISOLATION_VIOLATION: blind_explanation must not contain student wrong attempts")
        for forb in (hw1["problem"], hw2["problem"], hw1.get("solution", ""), hw2.get("solution", "")):
            if forb and str(forb).strip() in b_txt:
                raise RuntimeError("ISOLATION_VIOLATION: homework leaked into blind_explanation teacher prompt")
        total_calls += n_slots
        try:
            bl_ch = await teacher_backend.chat_n(messages=blind_msgs, n=n_slots, temperature=TEACHER_TEMPERATURE, top_p=TEACHER_TOP_P, max_tokens=TEACHER_MAX_TOKENS, enable_thinking=TEACHER_ENABLE_THINKING, seed=seed)
        except Exception:
            total_fails += n_slots; bl_ch = []
        bl_slot_avgs = []
        for si in range(n_slots):
            raw_c = str(bl_ch[si].get("content") or "") if si < len(bl_ch) else ""
            rc_raw = str(bl_ch[si].get("reasoning_content") or "") if si < len(bl_ch) else ""
            if si >= len(bl_ch):
                bl_slot_avgs.append(None); continue
            v = validate_teacher_candidate(raw_content=raw_c, reasoning_content=rc_raw, ref_visible_tokens=ref_tok, count_tokens_fn=count_tokens_fn, technical_failure=False)
            if not v["valid"]:
                bl_slot_avgs.append(0.0); continue
            hs = []
            for h_i, (hp, ha, hsol) in enumerate(hws):
                sm = build_student_homework_messages(example_problem=ex_prob, ref_solution_visible=ref_vis, homework_problem=hp, explanation=v["explanation"])
                assert_student_isolation(sm, arm=f"blind_{si}", example_problem=ex_prob, ref_solution_visible=ref_vis, homework_problem=hp, explanation=v["explanation"], forbidden_diagnosis=v["diagnosis"], forbidden_thinking=rc_raw, forbidden_homework_solution=hsol, forbidden_homework_answer=ha)
                sc, c, f = await _eval_student_8(student_backend, grader, sm, hp, ha, n=hw_attempts, seed=seed + si * 10 + h_i)
                total_calls += c; total_fails += f
                hs.append(sc)
            bl_slot_avgs.append(None if any(x is None for x in hs) else sum(hs) / 2.0)
        arms["blind_explanation"].append(None if any(x is None for x in bl_slot_avgs) else sum(bl_slot_avgs) / len(bl_slot_avgs))

        # 3. wrong_problem_explanation (derangement donor_idx = (idx+1) % N, NEVER self!)
        donor_sid = ""
        donor_wrongs = []
        for off in range(1, n_probs):
            cand_sid = str(manifest_rows[(idx + off) % n_probs]["source_id"])
            if cand_sid == sid:
                continue
            cand_w = list(((ex_by_sid.get(cand_sid) or {}).get("selected_attempts") or ()))
            if cand_w:
                donor_sid = cand_sid
                donor_wrongs = cand_w
                break
        if not donor_wrongs:
            raise ValueError(f"NO_NONEMPTY_DONOR_WRONG_ATTEMPTS_FOR_{sid}")
        wp_msgs = build_teacher_messages(example_problem=ex_prob, ref_solution_visible=ref_vis, wrong_attempts=donor_wrongs)
        assert_teacher_isolation(
            wp_msgs, expected_example=ex_prob, expected_ref_solution=ref_vis, expected_wrong_attempts=donor_wrongs,
            forbidden_homework_texts=(hw1["problem"], hw2["problem"], hw1.get("solution", ""), hw2.get("solution", "")),
            forbidden_homework_answers=(hw1["answer"], hw2["answer"]),
        )
        total_calls += n_slots
        try:
            wp_ch = await teacher_backend.chat_n(messages=wp_msgs, n=n_slots, temperature=TEACHER_TEMPERATURE, top_p=TEACHER_TOP_P, max_tokens=TEACHER_MAX_TOKENS, enable_thinking=TEACHER_ENABLE_THINKING, seed=seed + 100)
        except Exception:
            total_fails += n_slots; wp_ch = []
        wp_slot_avgs = []
        for si in range(n_slots):
            raw_c = str(wp_ch[si].get("content") or "") if si < len(wp_ch) else ""
            rc_raw = str(wp_ch[si].get("reasoning_content") or "") if si < len(wp_ch) else ""
            if si >= len(wp_ch):
                wp_slot_avgs.append(None); continue
            v = validate_teacher_candidate(raw_content=raw_c, reasoning_content=rc_raw, ref_visible_tokens=ref_tok, count_tokens_fn=count_tokens_fn, technical_failure=False)
            if not v["valid"]:
                wp_slot_avgs.append(0.0); continue
            hs = []
            for h_i, (hp, ha, hsol) in enumerate(hws):
                sm = build_student_homework_messages(example_problem=ex_prob, ref_solution_visible=ref_vis, homework_problem=hp, explanation=v["explanation"])
                assert_student_isolation(sm, arm=f"wp_{si}", example_problem=ex_prob, ref_solution_visible=ref_vis, homework_problem=hp, explanation=v["explanation"], forbidden_diagnosis=v["diagnosis"], forbidden_thinking=rc_raw, forbidden_homework_solution=hsol, forbidden_homework_answer=ha)
                sc, c, f = await _eval_student_8(student_backend, grader, sm, hp, ha, n=hw_attempts, seed=seed + si * 10 + h_i)
                total_calls += c; total_fails += f
                hs.append(sc)
            wp_slot_avgs.append(None if any(x is None for x in hs) else sum(hs) / 2.0)
        arms["wrong_problem_explanation"].append(None if any(x is None for x in wp_slot_avgs) else sum(wp_slot_avgs) / len(wp_slot_avgs))

        # 4. explanation_only (uses same 8 teacher explanations from Step 2-3, WITHOUT complete solution!)
        orig_slots = sorted(t_by_sid[sid], key=lambda x: int(x["slot_idx"]))[:n_slots]
        eo_slot_avgs = []
        for tr in orig_slots:
            if tr.get("technical_failure") is True or tr.get("skipped_tech_fail") is True:
                eo_slot_avgs.append(None); continue
            if tr.get("valid") is not True:
                eo_slot_avgs.append(0.0); continue
            expl = str(tr.get("explanation") or "")
            diag = str(tr.get("diagnosis") or "")
            hs = []
            for h_i, (hp, ha, hsol) in enumerate(hws):
                sm = _build_student_expl_only_msgs(ex_prob, expl, hp)
                low_s = sm[0]["content"].lower()
                if diag and diag in sm[0]["content"]:
                    raise RuntimeError("ISOLATION_VIOLATION: diagnosis leaked into explanation_only")
                if "<think>" in low_s or "</think>" in low_s:
                    raise RuntimeError("ISOLATION_VIOLATION: thinking tag leaked into explanation_only")
                sc, c, f = await _eval_student_8(student_backend, grader, sm, hp, ha, n=hw_attempts, seed=seed + int(tr["slot_idx"]) * 10 + h_i)
                total_calls += c; total_fails += f
                hs.append(sc)
            eo_slot_avgs.append(None if any(x is None for x in hs) else sum(hs) / 2.0)
        arms["explanation_only"].append(None if (len(eo_slot_avgs) != n_slots or any(x is None for x in eo_slot_avgs)) else sum(eo_slot_avgs) / len(eo_slot_avgs))

    out_summary: dict[str, Any] = {}
    for arm_name, vals in arms.items():
        comp = (len(vals) == n_probs and all(v is not None for v in vals))
        out_summary[arm_name] = {
            "n": n_probs,
            "comparison_complete": comp,
            "mean_acc": (sum(vals) / n_probs) if comp else None,
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json_excl_0600(out_dir / "table10_ablation_summary.json", out_summary)
    return {"status": "TABLE10_DONE", "rc": 0, "enabled": True, "calls": total_calls, "failures": total_fails, "summary": out_summary}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="J-002 conditional Table 10 4-row ablation runner")
    ap.add_argument("--step3-run-dir", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--teacher-url", type=str, default=None)
    ap.add_argument("--student-url", type=str, default=None)
    ap.add_argument("--judge-url", type=str, default=None)
    ap.add_argument("--teacher-model", type=str, default="Qwen3.6-27B")
    ap.add_argument("--student-model", type=str, default="Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--judge-model", type=str, default="Qwen4-35B-A3B")
    ap.add_argument("--tokenizer-path", type=Path, default=None)
    ap.add_argument("--synthetic-backend", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if args.synthetic_backend:
        t_b: Any = _SyntheticTeacherBackend(make_first_slot_invalid=True)
        s_b: Any = _SyntheticStudentBackend()
        j_b: Any = None
        grader = HybridMathGrader(rule_verify_fn=_synthetic_rule_verify)
        tok_cnt = simple_whitespace_token_counter
    else:
        if not (args.teacher_url and args.student_url and args.judge_url and args.tokenizer_path):
            raise ValueError("Live mode requires --teacher-url, --student-url, --judge-url, and --tokenizer-path")
        from transformers import AutoTokenizer
        tok_cnt = make_hf_token_counter(AutoTokenizer.from_pretrained(str(args.tokenizer_path), trust_remote_code=False))
        t_b = OpenAIChatBackend(base_url=args.teacher_url, model=args.teacher_model)
        s_b = OpenAIChatBackend(base_url=args.student_url, model=args.student_model)
        j_b = OpenAIChatBackend(base_url=args.judge_url, model=args.judge_model)
        async def _llm_j(msgs: list[dict[str, str]]) -> str:
            r = await j_b.chat_n(messages=msgs, n=1, temperature=0.0, top_p=1.0, max_tokens=256, enable_thinking=False)
            return str(r[0]["content"])
        grader = HybridMathGrader(llm_judge_fn=_llm_j)

    async def _go() -> dict[str, Any]:
        try:
            return await run_table10_ablation(
                step3_run_dir=args.step3_run_dir, train_manifest=args.train_manifest, out_dir=args.out_dir,
                teacher_backend=t_b, student_backend=s_b, grader=grader, count_tokens_fn=tok_cnt, seed=args.seed,
            )
        finally:
            for b in (t_b, s_b, j_b):
                if b is not None and hasattr(b, "close"):
                    try:
                        await b.close()
                    except Exception:
                        pass

    res = asyncio.run(_go())
    print("\n".join(f"{k}: {v}" for k, v in res.items() if k != "summary"))
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
