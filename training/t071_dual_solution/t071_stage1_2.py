"""T-071 driver: Stage 0 CPU checks, Stage 1 smoke (12 draws), Stage 2 formal (4,608 draws).

Stage 0 uses CUDA_VISIBLE_DEVICES="" and zero model calls.  Stage 1 and Stage 2
must each be explicitly invoked; nothing runs automatically across stages.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t071_dual_solution import t071_core as core
from training.t071_dual_solution import t071_eval as eval_mod
from training.t071_dual_solution import t071_stats as stats


class StageStop(RuntimeError):
    def __init__(self, status: str, rc: int = 2, **extra: Any) -> None:
        super().__init__(status)
        self.status = status
        self.rc = int(rc)
        self.extra = dict(extra)


def receipt(status: str, rc: int, *, calls: int, failures: int, **lines: Any) -> None:
    print(f"status: {status}", flush=True)
    print(f"rc: {int(rc)}", flush=True)
    print(f"calls: {int(calls)}", flush=True)
    print(f"failures: {int(failures)}", flush=True)
    for k, v in lines.items():
        print(f"{k}: {v}", flush=True)


def append_jsonl_0600(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, (line + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def _split_urls(val: Optional[str]) -> list[str]:
    if not val:
        return []
    return [u.strip() for u in str(val).split(",") if u.strip()]


def _client(url: str, api_key: str, timeout: float = 600.0) -> Any:
    import openai

    return openai.AsyncClient(base_url=url, api_key=api_key, timeout=timeout, max_retries=0)


def _load_formal_inputs(args: argparse.Namespace) -> dict[str, Any]:
    data_dir = Path(args.data_dir)
    paths = {
        "student_inputs": data_dir / "student_inputs.jsonl",
        "private_key": data_dir / "private_key.jsonl",
        "candidates": (data_dir / "candidates.jsonl") if (data_dir / "candidates.jsonl").is_file() else None,
    }
    core.assert_paths_safe([*paths.values(), args.run_dir])
    hashes = core.verify_input_hashes(paths)
    student_inputs = core.read_jsonl(paths["student_inputs"])
    private_key = core.read_jsonl(paths["private_key"])
    info = core.validate_inputs_and_keys(student_inputs, private_key)
    return {
        "hashes": hashes,
        "student_inputs": student_inputs,
        "private_key": private_key,
        "info": info,
    }


def _phase_preflight(args: argparse.Namespace) -> int:
    ctx = _load_formal_inputs(args)
    pkg_vers: dict[str, str] = {}
    if not args.skip_pkg_check:
        pkg_vers = core.assert_grader_packages()
    formal_sched = core.build_draw_schedule(
        ctx["student_inputs"],
        attempts_per_row=core.ATTEMPTS_PER_ROW,
        namespace=core.FORMAL_SEED_NAMESPACE,
    )
    smoke_in, _ = core.build_smoke_fixtures()
    smoke_sched = core.build_draw_schedule(
        smoke_in,
        attempts_per_row=1,
        namespace=core.SMOKE_SEED_NAMESPACE,
    )
    core.assert_seed_sets_disjoint(
        (x["seed"] for x in formal_sched),
        (x["seed"] for x in smoke_sched),
    )
    out = {
        "families": ctx["info"]["families"],
        "rows": ctx["info"]["rows"],
        "formal_draws": len(formal_sched),
        "smoke_draws": len(smoke_sched),
        "gpu_budget_cards": core.GPU_BUDGET_CARDS,
        "sha_student_inputs": ctx["hashes"].get("student_inputs"),
        "sha_private_key": ctx["hashes"].get("private_key"),
        "sha_candidates": ctx["hashes"].get("candidates"),
        **{f"pkg_{k}": v for k, v in pkg_vers.items()},
    }
    core.assert_no_text_leak(out)
    receipt("T071_PREFLIGHT_OK", 0, calls=0, failures=0, **out)
    return 0


def _smoke_candidates() -> list[dict[str, Any]]:
    return [
        {
            "id": "S01",
            "markers": {
                "A": "Factor 16 as 4 times 4 and regroup with 25",
                "B": "Split the second factor into tens and ones via distributivity",
            },
        },
        {
            "id": "S02",
            "markers": {
                "A": "Take square root of area to find side length then multiply by 4",
                "B": "Square the perimeter relation directly via 16 times s squared",
            },
        },
    ]


def _verify_smoke_templates(
    smoke_in: Sequence[Mapping[str, Any]],
    smoke_key: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    student_model_dir: Optional[str],
) -> dict[str, Any]:
    key_by_id = {str(k["row_id"]): k for k in smoke_key}
    baseline_clean = True
    examples_once = True
    cpu_tok_counts: dict[str, int] = {}

    for row in smoke_in:
        rid = str(row["row_id"])
        les = str(key_by_id[rid]["lesson"])
        msgs = core.render_student_messages(row)
        expected_txt = core.render_student_prompt_text(
            material=str(row["material"]),
            question=str(row["question"]),
        )
        if len(msgs) != 1 or msgs[0]["content"] != expected_txt:
            raise StageStop("T071_STAGE1_STOP_TEMPLATE_MISMATCH")
        if les == "0":
            if "Worked Example" in expected_txt or not expected_txt.startswith(core.UNIFIED_SOLVE_TAIL):
                baseline_clean = False
        else:
            ex_line = str(row["material"]).splitlines()[0]
            if expected_txt.count(ex_line) != 1:
                examples_once = False

    if student_model_dir:
        from collections.abc import Mapping as _Mapping
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(student_model_dir), local_files_only=True)
        for row in smoke_in:
            msgs = core.render_student_messages(row)
            enc = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            ids = enc["input_ids"] if isinstance(enc, _Mapping) else enc
            cpu_tok_counts[str(row["row_id"])] = int(len(ids))

    tok_exact = 0
    tok_checked = 0
    max_tok_delta = 0
    for rec in records:
        rid = str(rec["row_id"])
        ptok = rec.get("prompt_tokens")
        if rid in cpu_tok_counts and ptok is not None:
            tok_checked += 1
            delta = abs(int(ptok) - int(cpu_tok_counts[rid]))
            max_tok_delta = max(max_tok_delta, delta)
            if delta == 0:
                tok_exact += 1

    if not baseline_clean or not examples_once:
        raise StageStop("T071_STAGE1_STOP_TEMPLATE_INVARIANT")

    return {
        "baseline_no_material": baseline_clean,
        "example_rendered_once": examples_once,
        "prompt_tok_checked": tok_checked,
        "prompt_tok_exact_matches": tok_exact,
        "prompt_tok_max_delta": max_tok_delta,
    }


async def _close_clients(student_clients: Sequence[Any], grader: Any = None, extra: Sequence[Any] = ()) -> None:
    targets: list[Any] = list(student_clients) + list(extra)
    g_client = getattr(grader, "_client", None) if grader is not None else None
    if g_client is not None:
        targets.append(g_client)
    for c in targets:
        close_fn = getattr(c, "close", None)
        if callable(close_fn):
            try:
                res = close_fn()
                if asyncio.iscoroutine(res):
                    await res
            except Exception:  # noqa: BLE001
                pass


def _phase_smoke(args: argparse.Namespace) -> int:
    student_urls = _split_urls(args.student_urls)
    if not student_urls or not args.judge_url:
        raise StageStop("T071_STOP_NO_ENDPOINTS")
    core.assert_grader_packages()
    run_dir = Path(args.run_dir)
    core.assert_paths_safe([run_dir])

    smoke_in, smoke_key = core.build_smoke_fixtures()
    out_path = run_dir / "smoke" / "responses.jsonl"
    if out_path.exists():
        out_path.unlink()

    async def _run_smoke_batch(
        *, existing_records: Sequence[Mapping[str, Any]], max_new_draws: Optional[int] = None
    ) -> list[dict[str, Any]]:
        clients = [_client(u, args.api_key) for u in student_urls]
        sems = [asyncio.Semaphore(max(1, int(args.concurrency))) for _ in student_urls]
        grader = eval_mod.build_grader(
            judge_api_base=args.judge_url,
            api_key=args.api_key,
            judge_model=args.judge_model_name,
            max_window=int(args.grader_window),
        )
        try:
            return await eval_mod.run_calibration_draws(
                student_inputs=smoke_in,
                private_key=smoke_key,
                student_clients=clients,
                student_model=args.student_model_name,
                grader=grader,
                namespace=core.SMOKE_SEED_NAMESPACE,
                attempts_per_row=1,
                existing_records=existing_records,
                max_new_draws=max_new_draws,
                student_semaphores=sems,
                on_record=lambda rec: append_jsonl_0600(out_path, rec),
            )
        finally:
            await _close_clients(clients, grader)

    async def _smoke_all() -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        float,
        list[dict[str, Any]],
        list[dict[str, Any]],
        float,
        list[dict[str, Any]],
    ]:
        t0 = time.monotonic()
        # Live resume verification: run 10 first, resume remaining 2, then verify 0 extra on rerun.
        # Create fresh AsyncClients inside each async batch on the active event loop.
        first_batch = await _run_smoke_batch(existing_records=(), max_new_draws=10)
        existing_10 = core.read_jsonl(out_path)
        resumed_batch = await _run_smoke_batch(existing_records=existing_10)
        existing_12 = core.read_jsonl(out_path)
        idempotent_batch = await _run_smoke_batch(existing_records=existing_12)
        infer_sec = time.monotonic() - t0

        all_records = core.read_jsonl(out_path)
        if len(first_batch) != 10 or len(resumed_batch) != 2 or len(idempotent_batch) != 0 or len(all_records) != 12:
            raise StageStop(
                "T071_STAGE1_STOP_RESUME_COUNT",
                first=len(first_batch),
                resumed=len(resumed_batch),
                idempotent=len(idempotent_batch),
                total=len(all_records),
            )

        packets, unblind = eval_mod.build_blind_method_packets(
            records=all_records,
            student_inputs=smoke_in,
            private_key=smoke_key,
            candidates=_smoke_candidates(),
            attempt_idx=0,
        )
        judge_client = _client(args.judge_url, args.api_key)
        t_q0 = time.monotonic()
        try:
            anns = await eval_mod.annotate_method_usage_qwen4(
                packets=packets,
                unblind_key=unblind,
                judge_client=judge_client,
                judge_model=args.judge_model_name,
                concurrency=12,
            )
        finally:
            await _close_clients((), extra=[judge_client])
        qwen4_method_sec = time.monotonic() - t_q0
        return first_batch, resumed_batch, idempotent_batch, infer_sec, all_records, anns, qwen4_method_sec, unblind

    (
        first_batch,
        resumed_batch,
        idempotent_batch,
        infer_sec,
        all_records,
        anns,
        qwen4_method_sec,
        _,
    ) = asyncio.run(_smoke_all())

    file_mode = oct(os.stat(out_path).st_mode & 0o777)
    unique_seeds = len({int(r["seed"]) for r in all_records})
    max_comp_tokens = max(int(r.get("completion_tokens") or 0) for r in all_records)
    has_retry_field = all("internal_retry_count" in r for r in all_records)
    has_raw_text = all(bool(str(r.get("raw_response") or "").strip()) for r in all_records)
    rule_graded = sum(1 for r in all_records if r.get("grading_path") == "rule")
    qwen4_graded = sum(1 for r in all_records if r.get("grading_path") == "qwen4_fallback")
    tech = eval_mod.tech_failure_metrics(all_records)

    tpl_info = _verify_smoke_templates(
        smoke_in, smoke_key, all_records, args.student_model_dir or None
    )

    method_cells = stats.summarize_blind_method_usage(anns, smoke_key)
    method_total = sum(sum(v.values()) for v in method_cells.values())
    qwen4_method_errors = sum(1 for a in anns if bool(a.get("method_api_error")))

    # Extrapolate Stage 2 pure inference+grading time from smoke rate (with 1.5x-2.5x safety margin)
    per_draw_sec = infer_sec / 12.0
    stage2_infer_min_lo = round((4608.0 * per_draw_sec * 0.5) / 60.0, 2)
    stage2_infer_min_hi = round((4608.0 * per_draw_sec * 1.5) / 60.0, 2)

    eng_summary = {
        "status": "T071_STAGE1_SMOKE_DONE",
        "smoke_records": len(all_records),
        "resume_first_batch": len(first_batch),
        "resume_second_batch": len(resumed_batch),
        "resume_idempotent_extra": len(idempotent_batch),
        "unique_seeds": unique_seeds,
        "responses_mode": file_mode,
        "has_internal_retry_field": has_retry_field,
        "has_full_raw_responses": has_raw_text,
        "max_completion_tokens": max_comp_tokens,
        "rule_graded": rule_graded,
        "qwen4_fallback_graded": qwen4_graded,
        "qwen4_method_calls": len(anns),
        "qwen4_method_mapped_total": method_total,
        "qwen4_method_errors": qwen4_method_errors,
        "smoke_infer_sec": round(infer_sec, 2),
        "qwen4_method_sec": round(qwen4_method_sec, 2),
        "stage2_infer_est_min_lo": stage2_infer_min_lo,
        "stage2_infer_est_min_hi": stage2_infer_min_hi,
        **tpl_info,
        **{f"tech_{k}": v for k, v in tech.items()},
    }
    core.assert_no_text_leak(eng_summary)
    sum_path = run_dir / "smoke" / "smoke_engineering_summary.json"
    sum_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(eng_summary, ensure_ascii=False, indent=1), encoding="utf-8")
    os.chmod(sum_path, 0o600)

    if tech["failures"] > 0 or unique_seeds != 12 or not has_retry_field or not has_raw_text or method_total != 12 or qwen4_method_errors > 0:
        receipt(
            "T071_STAGE1_STOP_TECH",
            2,
            calls=tech["student_calls"],
            failures=tech["failures"],
            **{k: v for k, v in eng_summary.items() if k != "status"},
        )
        return 2
    receipt(
        "T071_STAGE1_SMOKE_DONE",
        0,
        calls=tech["student_calls"],
        failures=tech["failures"],
        **{k: v for k, v in eng_summary.items() if k != "status"},
    )
    return 0


def _phase_formal(args: argparse.Namespace) -> int:
    if not args.confirm_formal:
        raise StageStop("T071_STOP_FORMAL_NOT_AUTHORIZED")
    student_urls = _split_urls(args.student_urls)
    if not student_urls or not args.judge_url:
        raise StageStop("T071_STOP_NO_ENDPOINTS")
    core.assert_grader_packages()
    run_dir = Path(args.run_dir)
    core.assert_paths_safe([run_dir])

    ctx = _load_formal_inputs(args)
    out_path = run_dir / "formal" / "responses.jsonl"
    existing = core.read_jsonl(out_path) if out_path.is_file() else []
    async def _formal_async() -> None:
        clients = [_client(u, args.api_key) for u in student_urls]
        sems = [asyncio.Semaphore(max(1, int(args.concurrency))) for _ in student_urls]
        grader = eval_mod.build_grader(
            judge_api_base=args.judge_url,
            api_key=args.api_key,
            judge_model=args.judge_model_name,
            max_window=int(args.grader_window),
        )
        try:
            await eval_mod.run_calibration_draws(
                student_inputs=ctx["student_inputs"],
                private_key=ctx["private_key"],
                student_clients=clients,
                student_model=args.student_model_name,
                grader=grader,
                namespace=core.FORMAL_SEED_NAMESPACE,
                attempts_per_row=core.ATTEMPTS_PER_ROW,
                existing_records=existing,
                student_semaphores=sems,
                on_record=lambda rec: append_jsonl_0600(out_path, rec),
            )
        finally:
            await _close_clients(clients, grader)

    asyncio.run(_formal_async())
    all_records = core.read_jsonl(out_path) if out_path.is_file() else []
    tech = eval_mod.tech_failure_metrics(all_records)
    lines = {
        "draws_total": tech["draws_total"],
        "student_calls": tech["student_calls"],
        "student_failed": tech["student_failed"],
        "grader_calls": tech["grader_calls"],
        "grader_tech_failed": tech["grader_tech_failed"],
    }
    core.assert_no_text_leak(lines)
    if tech["stop_tech_failure"]:
        receipt(
            "T071_STAGE2_STOP_TECH",
            2,
            calls=tech["student_calls"],
            failures=tech["failures"],
            **lines,
        )
        return 2
    receipt(
        "T071_STAGE2_DRAWS_OK",
        0,
        calls=tech["student_calls"],
        failures=tech["failures"],
        **lines,
    )
    return 0


def _phase_stats(args: argparse.Namespace) -> int:
    ctx = _load_formal_inputs(args)
    run_dir = Path(args.run_dir)
    resp_path = run_dir / "formal" / "responses.jsonl"
    records = core.read_jsonl(resp_path)
    tech = eval_mod.tech_failure_metrics(records)
    summary = stats.compute_summary(
        records,
        ctx["private_key"],
        expected_attempts_per_row=core.ATTEMPTS_PER_ROW,
        allow_incomplete=bool(args.allow_incomplete),
        seed=int(args.seed),
        draws=int(args.bootstrap_draws),
    )
    summary["input_sha256"] = ctx["hashes"]
    summary["tech"] = tech
    core.assert_no_text_leak(summary)
    out_path = run_dir / "summary.json"
    out_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    os.chmod(out_path, 0o600)
    m = summary["metrics"]["M"]
    gp = summary["metrics"]["G_plus"]
    gm = summary["metrics"]["G_minus"]
    da = summary["metrics"]["d_A"]
    db = summary["metrics"]["d_B"]
    lines = {
        "n_families": summary["n_families"],
        "M_mean": m["mean"],
        "M_ci_lo": m["ci_lo"],
        "M_ci_hi": m["ci_hi"],
        "d_A_mean": da["mean"],
        "d_B_mean": db["mean"],
        "G_plus_mean": gp["mean"],
        "G_minus_mean": gm["mean"],
        "cf_subset_n": summary["ceiling_floor_subset"]["n_families"],
        "pattern": summary["classification"]["pattern"],
        "verdict": summary["registered_verdict"]["verdict"],
    }
    core.assert_no_text_leak(lines)
    receipt(
        "T071_STAGE2_STATS_OK",
        0,
        calls=tech["student_calls"],
        failures=tech["failures"],
        **lines,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-071 dual-solution static calibration driver")
    ap.add_argument("--phase", required=True, choices=("preflight", "smoke", "formal", "stats"))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--student-urls", default="")
    ap.add_argument("--judge-url", default="")
    ap.add_argument("--student-model-dir", default="")
    ap.add_argument("--student-model-name", default="student-local")
    ap.add_argument("--judge-model-name", default="judge-local")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--grader-window", type=int, default=64)
    ap.add_argument("--seed", type=int, default=core.DEFAULT_SEED)
    ap.add_argument("--bootstrap-draws", type=int, default=core.DEFAULT_DRAWS)
    ap.add_argument("--skip-pkg-check", action="store_true")
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--confirm-formal", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.phase == "preflight":
            return _phase_preflight(args)
        if args.phase == "smoke":
            return _phase_smoke(args)
        if args.phase == "formal":
            return _phase_formal(args)
        if args.phase == "stats":
            return _phase_stats(args)
    except StageStop as exc:
        receipt(exc.status, exc.rc, calls=0, failures=0, **exc.extra)
        return exc.rc
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
