"""Batch CLI entrypoint for J-002 (orig. T-093) v2 Step 4 (items 18 & 19):
  - Exclusive O_EXCL 0600 writes (refuses existing files or non-empty dirs).
  - prepare: binds same-run formal Step 3 summary.json + sft_selected.jsonl,
    reads live disk free space via df/statvfs (no hardcoded fallback), enforces
    shared 10,800s deadline_epoch, renders T-053 prompt_text/completion_text JSONLs.
  - eval-dev: requires explicit --expected-dev-manifest, reconciles missing/duplicate/
    extra problems & missing slots, reports real calls/failures only (or 'unknown').
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from t093_error_explanation.cli import _SyntheticStudentBackend, _SyntheticTeacherBackend, _synthetic_rule_verify
from t093_error_explanation.clients import OpenAIChatBackend, make_hf_token_counter, simple_whitespace_token_counter
from t093_error_explanation.grading import HybridMathGrader
from t093_error_explanation.manifest import load_manifest
from .dev_runner import generate_dev_eval_records
from t093_error_explanation.isolation import assert_not_test_set_path
from .step4_pipeline import (
    EST_STEP4_SHM_PEAK_GIB,
    build_step4_sft_datasets,
    build_t053_lora_cmd,
    check_step4_storage_guard,
    evaluate_dev_unpicked,
    render_t053_sft_record,
)

MAX_WALL_SECONDS = 10800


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


def _write_json_excl_0600(path: Path, obj: Any) -> None:
    p = Path(path)
    assert_not_test_set_path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _write_jsonl_excl_0600(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    p = Path(path)
    assert_not_test_set_path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def _nearest_existing_parent(path: Path) -> Path:
    cur = path
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def _measure_free_gib(path: Path) -> float:
    probe = _nearest_existing_parent(path)
    usage = shutil.disk_usage(str(probe))
    return round(usage.free / (1024.0 ** 3), 2)


class _SyntheticTokenizer:
    def apply_chat_template(self, msgs: Any, **kwargs: Any) -> str:
        assert kwargs.get("enable_thinking") is False, "Step 4 must disable thinking"
        assert kwargs.get("add_generation_prompt") is True
        return "<|im_start|>user\n" + str(msgs[0]["content"]) + "<|im_end|>\n<|im_start|>assistant\n"


def _cmd_prepare(args: argparse.Namespace) -> int:
    s3_dir = Path(args.step3_run_dir)
    assert_not_test_set_path(s3_dir)
    summary_p = s3_dir / "summary.json"
    selected_p = s3_dir / "sft_selected.jsonl"
    if not summary_p.is_file() or not selected_p.is_file():
        print("status: STEP4_MISSING_STEP3_ARTIFACTS\nrc: 2\ncalls: 0\nfailures: 0")
        return 2

    s3_summary = _read_json(summary_p)
    sft_rows = _read_jsonl(selected_p)
    oc_obj = None
    for cand_oc in (s3_dir / "outcome_check.json", s3_dir.parent / "outcome_check" / "outcome_check.json"):
        if cand_oc.is_file():
            oc_obj = _read_json(cand_oc)
            break
    if oc_obj is None and not args.allow_missing_outcome_test:
        print("status: STEP4_MISSING_OUTCOME_CHECK\nrc: 2\ncalls: 0\nfailures: 0")
        return 2
    verdict_obj = None
    for cand_v in (s3_dir / "final_run_verdict.json", s3_dir.parent / "final_run_verdict.json"):
        if cand_v.is_file():
            verdict_obj = _read_json(cand_v)
            break
    if verdict_obj is None and not args.allow_missing_outcome_test:
        print("status: STEP4_MISSING_FINAL_RUN_VERDICT\nrc: 2\ncalls: 0\nfailures: 0")
        return 2
    if verdict_obj is not None and (
        verdict_obj.get("launcher_rc") != 0
        or verdict_obj.get("gpu_release_ok") is not True
        or verdict_obj.get("on_time_release") is not True
        or int(verdict_obj.get("residual_pid", 0) or 0) != 0
    ):
        print("status: STEP4_BLOCKED_BY_FINAL_RUN_VERDICT\nrc: 2\ncalls: 0\nfailures: 0")
        return 2
    t2_obj = None
    for cand_t in (s3_dir / "tables_2_to_10.json", s3_dir.parent / "tables" / "tables_2_to_10.json"):
        if cand_t.is_file():
            t2_obj = _read_json(cand_t).get("table2")
            break
    if t2_obj is None and not args.allow_missing_outcome_test:
        print("status: STEP4_MISSING_TABLE2_RECONCILIATION\nrc: 2\ncalls: 0\nfailures: 0")
        return 2
    if t2_obj is not None and t2_obj.get("comparison_complete") is not True:
        print("status: STEP4_BLOCKED_BY_TABLE2_RECONCILIATION\nrc: 2\ncalls: 0\nfailures: 0")
        return 2

    # Check shared deadline_epoch <= now + 10800s
    now = int(time.time())
    deadline_epoch = int(args.deadline_epoch) if args.deadline_epoch is not None else (now + MAX_WALL_SECONDS)
    if deadline_epoch > now + MAX_WALL_SECONDS:
        print("status: DEADLINE_EXCEEDS_10800S_CAP\nrc: 2\ncalls: 0\nfailures: 0")
        return 2
    if deadline_epoch <= now + 120:
        print("status: DEADLINE_EXHAUSTED\nrc: 124\ncalls: 0\nfailures: 0")
        return 124

    # Live disk readout by default (never silently trust hardcoded values)
    if args.shm_free_gib is not None or args.quota_free_gib is not None:
        if not args.allow_explicit_disk_args:
            raise ValueError("Explicit --shm-free-gib/--quota-free-gib requires --allow-explicit-disk-args (synthetic tests only)")
        shm_free = float(args.shm_free_gib) if args.shm_free_gib is not None else _measure_free_gib(args.shm_work_dir)
        quota_free = float(args.quota_free_gib) if args.quota_free_gib is not None else _measure_free_gib(args.quota_summary_dir)
        disk_source = "explicit_test_override"
    else:
        shm_free = _measure_free_gib(args.shm_work_dir)
        quota_free = _measure_free_gib(args.quota_summary_dir)
        disk_source = "live_statvfs_fs_free_not_personal_quota"

    sg = check_step4_storage_guard(
        shm_work_dir=args.shm_work_dir,
        quota_summary_dir=args.quota_summary_dir,
        shm_free_gib=shm_free,
        quota_free_gib=quota_free,
        required_shm_gib=EST_STEP4_SHM_PEAK_GIB,
    )
    sg["disk_source"] = disk_source
    if not sg["ok"]:
        print(
            f"status: {sg['reason']}\nrc: 2\ncalls: 0\nfailures: 0\n"
            f"shm_free_gib: {sg['shm_free_gib']}\nrequired_shm_gib: {sg['required_shm_gib']}\ndisk_source: {disk_source}"
        )
        return 2

    tr_raw, va_raw, meta = build_step4_sft_datasets(
        sft_selected_rows=sft_rows,
        step3_summary=s3_summary,
        outcome_check=oc_obj,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    if args.synthetic_tokenizer:
        tok: Any = _SyntheticTokenizer()
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(args.tokenizer_path), trust_remote_code=False)

    tr_ren = [render_t053_sft_record(tok, r) for r in tr_raw]
    va_ren = [render_t053_sft_record(tok, r) for r in va_raw]
    train_out = Path(args.shm_work_dir) / "sft_train_rendered.jsonl"
    val_out = Path(args.shm_work_dir) / "sft_val_rendered.jsonl"
    best_adapter_dir = str(Path(args.shm_work_dir) / "best_adapter")
    history_json = str(Path(args.quota_summary_dir) / "sft_history.json")
    lora_cmd = build_t053_lora_cmd(
        python_exe=args.python_exe,
        sft_train_script=args.sft_train_script,
        base_model=args.base_model,
        train_jsonl=str(train_out),
        val_jsonl=str(val_out),
        shm_best_adapter_dir=best_adapter_dir,
        history_json=history_json,
    )
    _write_jsonl_excl_0600(train_out, tr_ren)
    _write_jsonl_excl_0600(val_out, va_ren)
    plan = {
        "status": "STEP4_PREPARE_OK",
        "step3_run_dir": str(s3_dir),
        "step3_summary_status": str(s3_summary.get("status") or ""),
        "step3_sft_selected_count": len(sft_rows),
        "deadline_epoch": deadline_epoch,
        "storage_guard": sg,
        "dataset_meta": meta,
        "train_jsonl": str(train_out),
        "val_jsonl": str(val_out),
        "train_source_ids": sorted({r["source_id"] for r in tr_ren + va_ren}),
        "lora_cmd": lora_cmd,
    }
    _write_json_excl_0600(Path(args.quota_summary_dir) / "step4_plan.json", plan)
    print(
        "\n".join(
            [
                "status: STEP4_PREPARE_OK",
                "rc: 0",
                "calls: 0",
                "failures: 0",
                f"train_examples: {len(tr_ren)}",
                f"val_examples: {len(va_ren)}",
                f"required_shm_gib: {sg['required_shm_gib']}",
                f"shm_free_gib: {sg['shm_free_gib']}",
                f"quota_free_gib: {sg['quota_free_gib']}",
                f"disk_source: {disk_source}",
                f"deadline_epoch: {deadline_epoch}",
            ]
        )
    )
    return 0


def _cmd_eval_dev(args: argparse.Namespace) -> int:
    plan = _read_json(args.step4_plan_json)
    exp_manifest_rows = _read_jsonl(args.expected_dev_manifest)
    expected_dev_ids: list[str] = []
    for row in exp_manifest_rows:
        sid = str(row.get("source_id") or "").strip()
        if not sid:
            raise ValueError("expected-dev-manifest row missing source_id")
        sp = str(row.get("split") or "").strip().lower()
        if sp != "dev":
            raise ValueError(f"expected-dev-manifest row {sid!r} has split={sp!r} != 'dev'")
        expected_dev_ids.append(sid)

    dev_recs = _read_jsonl(args.dev_eval_jsonl)
    if args.synthetic_tokenizer:
        tok_cnt = simple_whitespace_token_counter
    else:
        from transformers import AutoTokenizer

        tok_cnt = make_hf_token_counter(AutoTokenizer.from_pretrained(str(args.tokenizer_path), trust_remote_code=False))

    res = evaluate_dev_unpicked(
        dev_records=dev_recs,
        expected_dev_ids=expected_dev_ids,
        train_source_ids=plan["train_source_ids"],
        count_tokens_fn=tok_cnt,
    )
    _write_json_excl_0600(args.out_json, res)
    st = "STEP4_DEV_EVAL_DONE" if res["comparison_complete"] else "STEP4_DEV_INCOMPLETE"
    delta_s = f"{res['delta_vs_standard_pp']:.6f}" if res["delta_vs_standard_pp"] is not None else "NA"
    calls_s = str(res["actual_calls"]) if res["actual_calls"] is not None else "unknown"
    fails_s = str(res["actual_failures"]) if res["actual_failures"] is not None else "unknown"
    print(
        "\n".join(
            [
                f"status: {st}",
                "rc: 0",
                f"calls: {calls_s}",
                f"failures: {fails_s}",
                f"delta_vs_standard_pp: {delta_s}",
                f"comparison_complete: {res['comparison_complete']}",
                f"expected_problems: {res['expected_problems']}",
                f"missing_problems: {res['missing_problems']}",
                f"duplicate_problems: {res['duplicate_problems']}",
                f"extra_problems: {res['extra_problems']}",
                f"missing_slots: {res['missing_slots']}",
                f"fallback_all_correct_rate: {res['fallback_all_correct_rate']:.6f}",
                f"fallback_invalid_slot_rate: {res['fallback_invalid_slot_rate']:.6f}",
            ]
        )
    )
    return 0



def _cmd_run_dev(args: argparse.Namespace) -> int:
    plan = _read_json(args.step4_plan_json)
    plan_dl = plan.get("deadline_epoch")
    now = int(time.time())
    if args.deadline_epoch is not None and plan_dl is not None and int(args.deadline_epoch) > int(plan_dl):
        print("status: CANNOT_EXTEND_STEP4_DEADLINE_EPOCH\nrc: 2\ncalls: 0\nfailures: 0")
        return 2
    eff_dl = int(plan_dl) if plan_dl is not None else (int(args.deadline_epoch) if args.deadline_epoch is not None else None)
    if eff_dl is not None and eff_dl <= now + 120:
        print("status: DEADLINE_EXHAUSTED\nrc: 124\ncalls: 0\nfailures: 0")
        return 124
    dev_rows = load_manifest(args.dev_manifest, expected_split="dev", forbidden_source_ids=plan["train_source_ids"])
    expected_dev_ids = [str(r["source_id"]) for r in dev_rows]
    judge_stats = {"calls": 0, "failures": 0}
    if args.synthetic_backend:
        t_b: Any = _SyntheticTeacherBackend(make_first_slot_invalid=False)
        s_b: Any = _SyntheticStudentBackend()
        j_b: Any = None
        grader = HybridMathGrader(rule_verify_fn=_synthetic_rule_verify)
        tok_cnt = simple_whitespace_token_counter
    else:
        if not (args.teacher_url and args.student_url and args.judge_url and args.tokenizer_path):
            raise ValueError("Live run-dev requires --teacher-url, --student-url, --judge-url, and --tokenizer-path")
        from transformers import AutoTokenizer
        tok_cnt = make_hf_token_counter(AutoTokenizer.from_pretrained(str(args.tokenizer_path), trust_remote_code=False))
        t_b = OpenAIChatBackend(base_url=args.teacher_url, model=args.teacher_model)
        s_b = OpenAIChatBackend(base_url=args.student_url, model=args.student_model)
        j_b = OpenAIChatBackend(base_url=args.judge_url, model=args.judge_model)
        async def _llm_j(msgs: list[dict[str, str]]) -> str:
            judge_stats["calls"] += 1
            try:
                r = await j_b.chat_n(messages=msgs, n=1, temperature=0.0, top_p=1.0, max_tokens=256, enable_thinking=False)
                return str(r[0]["content"])
            except Exception:
                judge_stats["failures"] += 1
                raise
        grader = HybridMathGrader(llm_judge_fn=_llm_j)

    async def _go() -> list[dict[str, Any]]:
        try:
            return await generate_dev_eval_records(
                dev_manifest_rows=dev_rows, teacher_backend=t_b, student_backend=s_b,
                grader=grader, count_tokens_fn=tok_cnt, seed=args.seed,
            )
        finally:
            for b in (t_b, s_b, j_b):
                if b is not None and hasattr(b, "close"):
                    try:
                        await b.close()
                    except Exception:
                        pass

    recs = asyncio.run(_go())
    _write_jsonl_excl_0600(args.out_eval_jsonl, recs)
    res = evaluate_dev_unpicked(
        dev_records=recs, expected_dev_ids=expected_dev_ids,
        train_source_ids=plan["train_source_ids"], count_tokens_fn=tok_cnt,
    )
    res["deadline_epoch"] = eff_dl
    res["judge_calls"] = judge_stats["calls"] if not args.synthetic_backend else 0
    res["judge_failures"] = judge_stats["failures"] if not args.synthetic_backend else 0
    res["requested_samples_total"] = sum(int(r.get("requested_samples", 0)) for r in recs) if all("requested_samples" in r for r in recs) else None
    res["actual_http_requests"] = "unknown_backend_no_http_counter"
    _write_json_excl_0600(args.out_json, res)
    st = "STEP4_DEV_EVAL_DONE" if res["comparison_complete"] else "STEP4_DEV_INCOMPLETE"
    delta_s = f"{res['delta_vs_standard_pp']:.6f}" if res["delta_vs_standard_pp"] is not None else "NA"
    print("\n".join([
        f"status: {st}", "rc: 0",
        f"calls: {res['actual_calls'] if res['actual_calls'] is not None else 'unknown'}",
        f"failures: {res['actual_failures'] if res['actual_failures'] is not None else 'unknown'}",
        f"delta_vs_standard_pp: {delta_s}",
        f"comparison_complete: {res['comparison_complete']}",
    ]))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="J-002 Step 4 offline/live batch CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare")
    p1.add_argument("--step3-run-dir", type=Path, required=True)
    p1.add_argument("--shm-work-dir", type=Path, required=True)
    p1.add_argument("--quota-summary-dir", type=Path, required=True)
    p1.add_argument("--shm-free-gib", type=float, default=None)
    p1.add_argument("--quota-free-gib", type=float, default=None)
    p1.add_argument("--allow-explicit-disk-args", action="store_true")
    p1.add_argument("--allow-missing-outcome-test", action="store_true")
    p1.add_argument("--deadline-epoch", type=int, default=None)
    p1.add_argument("--base-model", type=str, required=True)
    p1.add_argument("--sft-train-script", type=str, required=True)
    p1.add_argument("--python-exe", type=str, default="python3")
    p1.add_argument("--tokenizer-path", type=Path, default=None)
    p1.add_argument("--synthetic-tokenizer", action="store_true")
    p1.add_argument("--val-ratio", type=float, default=0.05)
    p1.add_argument("--seed", type=int, default=42)

    p2 = sub.add_parser("eval-dev")
    p2.add_argument("--step4-plan-json", type=Path, required=True)
    p2.add_argument("--expected-dev-manifest", type=Path, required=True)
    p2.add_argument("--dev-eval-jsonl", type=Path, required=True)
    p2.add_argument("--out-json", type=Path, required=True)
    p2.add_argument("--tokenizer-path", type=Path, default=None)
    p2.add_argument("--synthetic-tokenizer", action="store_true")

    p3 = sub.add_parser("run-dev")
    p3.add_argument("--step4-plan-json", type=Path, required=True)
    p3.add_argument("--dev-manifest", type=Path, required=True)
    p3.add_argument("--out-eval-jsonl", type=Path, required=True)
    p3.add_argument("--out-json", type=Path, required=True)
    p3.add_argument("--teacher-url", type=str, default=None)
    p3.add_argument("--student-url", type=str, default=None)
    p3.add_argument("--judge-url", type=str, default=None)
    p3.add_argument("--teacher-model", type=str, default="Qwen3.6-27B")
    p3.add_argument("--student-model", type=str, default="Meta-Llama-3.1-8B-Instruct")
    p3.add_argument("--judge-model", type=str, default="Qwen4-35B-A3B")
    p3.add_argument("--tokenizer-path", type=Path, default=None)
    p3.add_argument("--synthetic-backend", action="store_true")
    p3.add_argument("--seed", type=int, default=42)
    p3.add_argument("--deadline-epoch", type=int, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "run-dev":
        return _cmd_run_dev(args)
    if args.cmd == "prepare":
        if not args.synthetic_tokenizer and args.tokenizer_path is None:
            raise ValueError("prepare requires --tokenizer-path or --synthetic-tokenizer")
        return _cmd_prepare(args)
    if not args.synthetic_tokenizer and args.tokenizer_path is None:
        raise ValueError("eval-dev requires --tokenizer-path or --synthetic-tokenizer")
    return _cmd_eval_dev(args)


if __name__ == "__main__":
    raise SystemExit(main())
