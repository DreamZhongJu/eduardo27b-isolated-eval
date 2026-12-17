"""T-071 driver: Stage 0 CPU checks, Stage 1 smoke (12 draws), Stage 2 formal (1,152 draws).

Stage 0 uses CUDA_VISIBLE_DEVICES="" and zero model calls.  Stage 1 and Stage 2
must each be explicitly invoked; nothing runs automatically across stages.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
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
    smoke_in, smoke_key = core.build_smoke_fixtures()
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


def _phase_run(args: argparse.Namespace, *, smoke: bool) -> int:
    student_urls = _split_urls(args.student_urls)
    if not student_urls or not args.judge_url:
        raise StageStop("T071_STOP_NO_ENDPOINTS")
    core.assert_grader_packages()
    run_dir = Path(args.run_dir)
    core.assert_paths_safe([run_dir])

    if smoke:
        student_inputs, private_key = core.build_smoke_fixtures()
        namespace = core.SMOKE_SEED_NAMESPACE
        attempts = 1
        out_path = run_dir / "smoke" / "responses.jsonl"
    else:
        ctx = _load_formal_inputs(args)
        student_inputs = ctx["student_inputs"]
        private_key = ctx["private_key"]
        namespace = core.FORMAL_SEED_NAMESPACE
        attempts = core.ATTEMPTS_PER_ROW
        out_path = run_dir / "formal" / "responses.jsonl"

    existing = core.read_jsonl(out_path) if out_path.is_file() else []
    clients = [_client(u, args.api_key) for u in student_urls]
    sems = [asyncio.Semaphore(max(1, int(args.concurrency))) for _ in student_urls]
    grader = eval_mod.build_grader(
        judge_api_base=args.judge_url,
        api_key=args.api_key,
        judge_model=args.judge_model_name,
        max_window=int(args.grader_window),
    )

    asyncio.run(
        eval_mod.run_calibration_draws(
            student_inputs=student_inputs,
            private_key=private_key,
            student_clients=clients,
            student_model=args.student_model_name,
            grader=grader,
            namespace=namespace,
            attempts_per_row=attempts,
            existing_records=existing,
            student_semaphores=sems,
            on_record=lambda rec: append_jsonl_0600(out_path, rec),
        )
    )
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
    if tech["stop_tech_failure"] or (smoke and tech["failures"] > 0):
        receipt(
            "T071_STAGE1_STOP_TECH" if smoke else "T071_STAGE2_STOP_TECH",
            2,
            calls=tech["student_calls"],
            failures=tech["failures"],
            **lines,
        )
        return 2
    receipt(
        "T071_STAGE1_SMOKE_OK" if smoke else "T071_STAGE2_DRAWS_OK",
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
    ap.add_argument("--student-model-name", default="student-local")
    ap.add_argument("--judge-model-name", default="judge-local")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--grader-window", type=int, default=64)
    ap.add_argument("--seed", type=int, default=core.DEFAULT_SEED)
    ap.add_argument("--bootstrap-draws", type=int, default=core.DEFAULT_DRAWS)
    ap.add_argument("--skip-pkg-check", action="store_true")
    ap.add_argument("--allow-incomplete", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.phase == "preflight":
            return _phase_preflight(args)
        if args.phase == "smoke":
            return _phase_run(args, smoke=True)
        if args.phase == "formal":
            return _phase_run(args, smoke=False)
        if args.phase == "stats":
            return _phase_stats(args)
    except StageStop as exc:
        receipt(exc.status, exc.rc, calls=0, failures=0, **exc.extra)
        return exc.rc
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
