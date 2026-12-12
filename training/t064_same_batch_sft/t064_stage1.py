"""T-064 stage-1 driver: input check, smoke, full post-test and statistics.

``run_t064_stage1.sh`` owns the waiting, the vLLM servers and the GPU
bookkeeping; this module only talks to the base URLs it is handed.  Every
phase is resumable: finished contexts are appended to a ``0600`` JSONL under
the run directory and skipped on a re-run.  Nothing printed here carries
problem, answer, explanation or dialogue text.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

from training.t064_same_batch_sft import t064_checks as checks
from training.t064_same_batch_sft import t064_core as core
from training.t064_same_batch_sft import t064_dialogue as dialogue_mod
from training.t064_same_batch_sft import t064_posttest as posttest
from training.t064_same_batch_sft import t064_stats as stats

SMOKE_PROBLEMS = 3
REQUIRED_FREE_GPUS = 8


class StageStop(RuntimeError):
    def __init__(self, status: str, rc: int = 2, *, calls: int = 0, failures: int = 0, **extra: Any) -> None:
        super().__init__(status)
        self.status = status
        self.rc = int(rc)
        self.calls = int(calls)
        self.failures = int(failures)
        self.extra = dict(extra)


def receipt(status: str, rc: int, *, calls: int, failures: int, **lines: Any) -> None:
    print(f"status: {status}", flush=True)
    print(f"rc: {int(rc)}", flush=True)
    print(f"calls: {int(calls)}", flush=True)
    print(f"failures: {int(failures)}", flush=True)
    for key, value in lines.items():
        print(f"{key}: {value}", flush=True)


def phase_paths(run_dir: Path, *, smoke_tag: str = "") -> dict:
    if smoke_tag and ("/" in smoke_tag or "\\" in smoke_tag or ".." in smoke_tag):
        raise ValueError("unsafe smoke tag")
    smoke_dir = run_dir / "smoke" / smoke_tag if smoke_tag else run_dir / "smoke"
    return {
        "smoke_posttest": smoke_dir / "posttest_records.jsonl",
        "posttest": run_dir / "posttest" / "records.jsonl",
        "summary": run_dir / "summary.json",
        "wait": run_dir / "wait.log",
    }


def append_jsonl(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, (line + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def done_keys(path: Path, fields: Sequence[str]) -> set:
    if not path.is_file():
        return set()
    out = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                rec = json.loads(raw)
                out.add(tuple(str(rec.get(f)) for f in fields))
    return out


def select_smoke_sids(sids: Sequence[str], n: int = SMOKE_PROBLEMS) -> list:
    return sorted(str(s) for s in sids)[: int(n)]


# ── inputs ──────────────────────────────────────────────────────────────────


def input_paths(args: argparse.Namespace) -> dict:
    t063_run = Path(args.t063_run_dir)
    return {
        "val_parquet": Path(args.val_parquet),
        "ref_solutions": Path(args.ref_solutions_jsonl),
        "author_lookup": Path(args.author_lookup_json),
        "t063_rejudge": t063_run / "explanations" / "rejudge.jsonl",
        "t063_posttest": t063_run / "posttest" / "records.jsonl",
        "t053_sft": Path(args.t053_sft_transcript),
        "t053_c3": Path(args.t053_c3_transcript),
    }


def load_inputs(args: argparse.Namespace) -> dict:
    paths = input_paths(args)
    core.assert_paths_safe([*paths.values(), args.run_dir])
    from training.t063_example_homework.t063_stage1 import _load_inputs as t063_load_inputs

    # t063's loader feeds these straight into kit-v19, which wants Path objects.
    ns = SimpleNamespace(
        val_parquet=Path(paths["val_parquet"]),
        ref_solutions_jsonl=Path(paths["ref_solutions"]),
        author_lookup_json=Path(paths["author_lookup"]),
        method_split_labels_jsonl=None,
        run_dir=Path(args.run_dir),
        num_problems=int(args.num_problems),
        seed=int(args.seed),
        expect_problems=int(args.expect_problems),
    )
    ctx = t063_load_inputs(ns)
    ctx["rejudge"] = core.read_jsonl(paths["t063_rejudge"])
    ctx["t063_posttest_records"] = core.read_jsonl(paths["t063_posttest"])
    t053_rows = core.read_jsonl(paths["t053_sft"]) + core.read_jsonl(paths["t053_c3"])
    ctx["t053_rows"] = t053_rows
    ctx["dialogues"] = core.load_t053_dialogues(t053_rows)
    ctx["input_sha256"] = core.verify_input_hashes(paths)
    ctx["paths"] = paths
    return ctx


def explanation_index(ctx: Mapping[str, Any]) -> dict:
    return {str(r.get("source_id")): (r.get("explanations") or {}) for r in ctx["rejudge"]}


def build_picks(ctx: Mapping[str, Any], *, score_fn: Any = None) -> dict:
    t063_scores = core.load_t063_line_scores(ctx["t063_posttest_records"], score_fn=score_fn)
    picks = core.compute_picks(t063_scores)
    missing = [sid for sid in ctx["sids"] if sid not in picks]
    if missing:
        raise StageStop("T064_STOP_PICK_MISSING", n=len(missing))
    return picks


def build_context_plan(
    ctx: Mapping[str, Any],
    *,
    smoke: bool = False,
    score_fn: Any = None,
) -> dict:
    """Per problem: the list of student contexts this arm matrix needs."""
    picks = build_picks(ctx, score_fn=score_fn)
    ex_by_sid = explanation_index(ctx)
    plan: dict = {}
    for sid in ctx["sids"]:
        exp = ex_by_sid.get(sid) or {}
        pa3 = str(ctx["ref_solutions"][sid])
        per_pick = picks.get(sid) or {}
        pick_a = per_pick.get("author_pick")
        pick_s = per_pick.get("self_pick")
        for label, arm_id in (("EX-pickA", pick_a), ("EX-pickS", pick_s)):
            if arm_id is None:
                continue
            if not str(exp.get(arm_id) or "").strip():
                raise StageStop("T064_STOP_PICK_EXPLANATION_MISSING")
        contexts: list = [
            {"arm": core.PA0_ARM, "dialogue_idx": 0, "kind": "note", "note": None, "picked_arm": None},
            {"arm": core.PA3_ARM, "dialogue_idx": 0, "kind": "note", "note": pa3, "picked_arm": None},
        ]
        if str(exp.get(core.EX_1_ARM) or "").strip():
            contexts.append(
                {"arm": core.EX_1_ARM, "dialogue_idx": 0, "kind": "note",
                 "note": str(exp[core.EX_1_ARM]), "picked_arm": None}
            )
        if pick_a is not None:
            contexts.append(
                {"arm": core.PICK_A_ARM, "dialogue_idx": 0, "kind": "note",
                 "note": str(exp[pick_a]), "picked_arm": pick_a}
            )
        if pick_s is not None:
            contexts.append(
                {"arm": core.PICK_S_ARM, "dialogue_idx": 0, "kind": "note",
                 "note": str(exp[pick_s]), "picked_arm": pick_s}
            )
        for arm in core.DIALOGUE_ARMS:
            per = (ctx["dialogues"].get(arm) or {}).get(sid)
            if not per:
                raise StageStop("T064_STOP_DIALOGUE_MISSING")
            for entry in per:
                if smoke and int(entry["dialogue_idx"]) != 0:
                    continue
                contexts.append(
                    {"arm": arm, "dialogue_idx": int(entry["dialogue_idx"]),
                     "kind": "dialogue", "messages": entry["messages"],
                     "picked_arm": None}
                )
        plan[sid] = contexts
    return plan


# ── phases ─────────────────────────────────────────────────────────────────


def _input_receipt(ctx: Mapping[str, Any], *, score_fn: Any = None) -> dict:
    counts = core.dialogue_counts(ctx["dialogues"])
    picks = build_picks(ctx, score_fn=score_fn)
    lines = {
        "problems": len(ctx["sids"]),
        "same_pick_problems": core.same_pick_problems(picks),
        "t063_posttest_records": len(ctx["t063_posttest_records"]),
        "t063_explanation_records": len(ctx["rejudge"]),
    }
    for arm in core.DIALOGUE_ARMS:
        c = counts.get(arm) or {}
        lines[f"{arm}_problems"] = c.get("problems")
        lines[f"{arm}_dialogues_total"] = c.get("dialogues_total")
        lines[f"{arm}_problems_not_4"] = c.get("problems_not_4")
    for key, sha in sorted((ctx.get("input_sha256") or {}).items()):
        lines[f"sha_{key}"] = str(sha)
    return lines


def _phase_inputs(args: argparse.Namespace) -> int:
    ctx = load_inputs(args)
    lines = _input_receipt(ctx)
    core.assert_no_text_leak(lines)
    receipt("T064_INPUTS_OK", 0, calls=0, failures=0, **lines)
    return 0


def _phase_checks(args: argparse.Namespace) -> int:
    """Pre-release CPU checks: dialogue fallback template and old-batch receipt."""
    ctx = load_inputs(args)
    scan = checks.scan_dialogue_fallback(
        problems=ctx["problems"],
        sids=ctx["sids"],
        dialogues=ctx["dialogues"],
        author_lookup=ctx.get("author_lookup") or {},
    )
    old = checks.recompute_old_batch_from_inputs(
        t063_records=ctx["t063_posttest_records"],
        t053_rows=ctx["t053_rows"],
        seed=int(args.seed),
        draws=int(args.bootstrap_draws),
    )
    lines = {
        "dialogue_fallback_calls": scan["calls"],
        "dialogue_fallback_count": scan["dialogue_fallback_count"],
        "dialogue_fallback_rate": scan["dialogue_fallback_rate"],
        "dialogue_fallback_limit": scan["limit"],
        "old_batch_cross_minus_sft": old["old_batch_cross_minus_sft"],
        "old_batch_sft_self_mean": old["old_batch_sft_self_mean"],
        "old_batch_n": old["old_batch_n"],
    }
    core.assert_no_text_leak(lines)
    if scan["stop"]:
        receipt(
            "T064_STOP_DIALOGUE_FALLBACK",
            2,
            calls=scan["calls"],
            failures=scan["dialogue_fallback_count"],
            **lines,
        )
        return 2
    if not old["old_batch_ok"]:
        receipt(
            "T064_STOP_OLD_BATCH_MISMATCH",
            2,
            calls=scan["calls"],
            failures=scan["dialogue_fallback_count"],
            **lines,
        )
        return 2
    receipt(
        "T064_CHECKS_OK",
        0,
        calls=scan["calls"],
        failures=scan["dialogue_fallback_count"],
        **lines,
    )
    return 0


def _phase_preflight(args: argparse.Namespace) -> int:
    ctx = load_inputs(args)
    from training.t063_example_homework.t063_core import assert_grader_packages

    try:
        dialogue_mod.assert_t053_builder_locked(args.t053_code_root)
    except Exception as exc:  # noqa: BLE001
        raise StageStop("T064_STOP_T053_BUILDER_HASH") from exc
    try:
        packages = assert_grader_packages()
    except Exception as exc:  # noqa: BLE001
        raise StageStop("T064_STOP_GRADER_PACKAGES") from exc
    try:
        plan = build_context_plan(ctx)
    except StageStop:
        raise
    except Exception as exc:  # noqa: BLE001
        raise StageStop("T064_STOP_CONTEXT_PLAN") from exc
    n_contexts = sum(len(v) for v in plan.values())
    lines = _input_receipt(ctx)
    lines["contexts_total"] = n_contexts
    lines["grader_math_verify"] = packages.get("math-verify")
    lines["grader_latex2sympy2_extended"] = packages.get("latex2sympy2-extended")
    core.assert_no_text_leak(lines)
    receipt("T064_PREFLIGHT_OK", 0, calls=0, failures=0, **lines)
    return 0


def _client(url: str, api_key: str, timeout: float = 600.0) -> Any:
    import openai

    return openai.AsyncClient(base_url=url, api_key=api_key, timeout=timeout, max_retries=0)


def _split_urls(value: Optional[str]) -> list:
    if not value:
        return []
    return [u.strip() for u in str(value).split(",") if u.strip()]


def _tokenizer(model_dir: Path) -> tuple:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    def _count(text: str) -> int:
        return int(len(tok(str(text or ""), add_special_tokens=False)["input_ids"]))

    return tok, _count


async def _run_plan(
    *,
    args: argparse.Namespace,
    ctx: Mapping[str, Any],
    plan: Mapping[str, Any],
    sids: Sequence[str],
    student_urls: Sequence[str],
    judge_url: str,
    out_path: Path,
) -> None:
    from training.t063_example_homework.t063_posttest import (
        build_author_variant,
        build_grader,
        build_simple_variants,
    )

    _, count_tokens = _tokenizer(Path(args.teacher_model_dir))
    clients = [_client(u, args.api_key) for u in student_urls]
    sems = [asyncio.Semaphore(max(1, int(args.posttest_concurrency))) for _ in student_urls]
    grader = build_grader(
        judge_api_base=judge_url,
        api_key=args.api_key,
        judge_model=args.judge_model_name,
        max_window=int(args.grader_window),
    )
    done = done_keys(out_path, ["sid", "arm", "dialogue_idx"])
    author_lookup = ctx.get("author_lookup") or {}

    async def _one(idx: int, sid: str, ctx_spec: Mapping[str, Any]) -> dict:
        prob = ctx["problems"][sid]
        arm = str(ctx_spec["arm"])
        d_idx = int(ctx_spec["dialogue_idx"])
        if ctx_spec["kind"] == "dialogue":
            final_fn = posttest.final_messages_fn(
                arm,
                source_problem=str(prob["problem"]),
                note=None,
                dialogue_messages=ctx_spec["messages"],
            )
            visible_tokens = dialogue_mod.count_dialogue_visible_tokens(
                ctx_spec["messages"], count_tokens
            )
        else:
            note = ctx_spec.get("note")
            final_fn = posttest.final_messages_fn(
                arm, source_problem=str(prob["problem"]), note=note, dialogue_messages=None
            )
            visible_tokens = (int(count_tokens(note)) if note else 0)
        client = clients[idx % len(clients)]
        sem = sems[idx % len(sems)]
        simple_vars = build_simple_variants(prob)
        self_res = await posttest.run_context_seeded(
            final_messages=final_fn,
            variants=simple_vars,
            student_client=client,
            student_model=args.student_model_name,
            grader=grader,
            line="self_built",
            arm=arm,
            source_id=sid,
            dialogue_idx=d_idx,
            student_semaphore=sem,
        )
        auth_entry = author_lookup.get(sid)
        auth_res = None
        if auth_entry is not None and str(auth_entry.get("transfer_problem") or "").strip():
            auth_res = await posttest.run_context_seeded(
                final_messages=final_fn,
                variants=[build_author_variant(auth_entry)],
                student_client=client,
                student_model=args.student_model_name,
                grader=grader,
                line="author",
                arm=arm,
                source_id=sid,
                dialogue_idx=d_idx,
                student_semaphore=sem,
            )
        return posttest.make_record(
            sid=sid,
            arm=arm,
            dialogue_idx=d_idx,
            source_answer=str(prob["answer"]),
            picked_arm=ctx_spec.get("picked_arm"),
            visible_tokens=visible_tokens,
            self_variants=simple_vars,
            self_res=self_res,
            auth_entry=auth_entry,
            auth_res=auth_res,
        )

    jobs = []
    for sid in sids:
        for ctx_spec in plan.get(sid) or []:
            key = (sid, str(ctx_spec["arm"]), str(int(ctx_spec["dialogue_idx"])))
            if key not in done:
                jobs.append((sid, ctx_spec))
    tasks = [_one(i, sid, spec) for i, (sid, spec) in enumerate(jobs)]
    for fut in asyncio.as_completed(tasks):
        append_jsonl(out_path, await fut)


def _phase_pipeline(
    args: argparse.Namespace, paths: Mapping[str, Path], *, smoke: bool
) -> int:
    student_urls = _split_urls(args.student_urls)
    if not student_urls or not args.judge_url:
        raise StageStop("T064_STOP_NO_STUDENT_OR_JUDGE")
    ctx = load_inputs(args)
    plan = build_context_plan(ctx, smoke=smoke)
    sids = select_smoke_sids(ctx["sids"]) if smoke else list(ctx["sids"])
    out_path = paths["smoke_posttest"] if smoke else paths["posttest"]
    asyncio.run(
        _run_plan(
            args=args,
            ctx=ctx,
            plan=plan,
            sids=sids,
            student_urls=student_urls,
            judge_url=args.judge_url,
            out_path=out_path,
        )
    )
    records = []
    if out_path.is_file():
        records = [
            json.loads(line)
            for line in out_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    tech = posttest.posttest_tech_failure_summary(records)
    lines = {
        "posttest_records": len(records),
        "posttest_student_calls": tech["student_calls"],
        "posttest_failures": tech["failures"],
        "posttest_tech_fail_rate": tech["tech_fail_rate"],
    }
    core.assert_no_text_leak(lines)
    if tech["stop_tech_failure"] or (smoke and tech["failures"] > 0):
        receipt(
            "T064_STAGE1_STOP_SMOKE" if smoke else "T064_STAGE1_STOP_POSTTEST_TECH",
            2,
            calls=tech["student_calls"],
            failures=tech["failures"],
            **lines,
        )
        return 2
    receipt(
        "T064_STAGE1_SMOKE_OK" if smoke else "T064_STAGE1_POSTTEST_OK",
        0,
        calls=tech["student_calls"],
        failures=tech["failures"],
        **lines,
    )
    return 0


def _phase_smoke(args: argparse.Namespace, paths: Mapping[str, Path]) -> int:
    return _phase_pipeline(args, paths, smoke=True)


def _phase_posttest(args: argparse.Namespace, paths: Mapping[str, Path]) -> int:
    return _phase_pipeline(args, paths, smoke=False)


def _phase_stats(args: argparse.Namespace, paths: Mapping[str, Path]) -> int:
    ctx = load_inputs(args)
    records = []
    if paths["posttest"].is_file():
        records = [
            json.loads(line)
            for line in paths["posttest"].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if not records:
        raise StageStop("T064_STAGE1_STOP_NO_POSTTEST_RECORDS")
    shared_ppre = core.assert_shared_author_p_pre(records)
    summary = stats.build_summary(
        records=records,
        n_problems_expected=len(ctx["sids"]),
        input_sha256=ctx["input_sha256"],
        seed=int(args.seed),
        draws=int(args.bootstrap_draws),
    )
    summary["shared_author_p_pre_problems"] = shared_ppre
    control = summary["positive_control"]
    control_ok = bool(control.get("passed"))
    summary["read"] = core.read_delta_sft(summary["delta_sft"], positive_control_passed=control_ok)
    summary["verdict"] = (
        "not_read_positive_control_failed" if not control_ok else summary["read"]
    )
    core.assert_no_text_leak(summary)
    out = paths["summary"]
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    os.chmod(out, 0o600)
    main = summary["delta_sft"]
    lines = {
        "delta_sft_mean": main.get("mean"),
        "delta_sft_ci_lo": main.get("ci_lo"),
        "delta_sft_ci_hi": main.get("ci_hi"),
        "delta_sft_n": main.get("n_problems"),
        "positive_control_passed": control_ok,
        "same_pick_problems": summary["same_pick_problems"],
        "verdict": summary["verdict"],
        "summary_written": out.name,
    }
    core.assert_no_text_leak(lines)
    tech = summary["posttest_tech"]
    receipt(
        "T064_STAGE1_DONE" if control_ok else "T064_STAGE1_STOP_POSITIVE_CONTROL",
        0 if control_ok else 2,
        calls=tech["student_calls"],
        failures=tech["failures"],
        **lines,
    )
    return 0 if control_ok else 2


# ── CLI ─────────────────────────────────────────────────────────────────────


def _dispatch(args: argparse.Namespace) -> int:
    paths = phase_paths(Path(args.run_dir), smoke_tag=args.smoke_tag or "")
    if args.phase == "inputs":
        return _phase_inputs(args)
    if args.phase == "checks":
        return _phase_checks(args)
    if args.phase == "preflight":
        return _phase_preflight(args)
    if args.phase == "smoke":
        return _phase_smoke(args, paths)
    if args.phase == "posttest":
        return _phase_posttest(args, paths)
    if args.phase == "stats":
        return _phase_stats(args, paths)
    raise SystemExit(f"unknown phase {args.phase!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-064 stage-1 driver")
    ap.add_argument("--phase", required=True, choices=("inputs", "checks", "preflight", "smoke", "posttest", "stats"))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--t063-run-dir", required=True)
    ap.add_argument("--val-parquet", required=True)
    ap.add_argument("--ref-solutions-jsonl", required=True)
    ap.add_argument("--author-lookup-json", required=True)
    ap.add_argument("--t053-sft-transcript", required=True)
    ap.add_argument("--t053-c3-transcript", required=True)
    ap.add_argument("--t053-code-root", default="")
    ap.add_argument("--teacher-model-dir", default="")
    ap.add_argument("--student-model-dir", default="")
    ap.add_argument("--student-model-name", default="student-local")
    ap.add_argument("--judge-model-name", default="judge-local")
    ap.add_argument("--student-urls", default="")
    ap.add_argument("--judge-url", default="")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--num-problems", type=int, default=100)
    ap.add_argument("--expect-problems", type=int, default=94)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--posttest-concurrency", type=int, default=24)
    ap.add_argument("--grader-window", type=int, default=64)
    ap.add_argument("--smoke-tag", default="")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except StageStop as stop:
        receipt(stop.status, stop.rc, calls=stop.calls, failures=stop.failures, **stop.extra)
        return stop.rc
    except core.InputPinMissing:
        receipt("T064_STOP_INPUT_PIN_MISSING", 2, calls=0, failures=0)
        return 2
    except core.InputHashMismatch:
        receipt("T064_STOP_INPUT_HASH_MISMATCH", 2, calls=0, failures=0)
        return 2
    except core.DialogueLayoutError:
        receipt("T064_STOP_DIALOGUE_LAYOUT", 2, calls=0, failures=0)
        return 2
    except FileNotFoundError:
        receipt("T064_STOP_INPUT_MISSING", 2, calls=0, failures=0)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
