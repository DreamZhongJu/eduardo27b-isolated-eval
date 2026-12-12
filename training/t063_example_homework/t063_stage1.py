"""T-063 stage 1 driver: smoke, explanations, post-test, RLT forward pass, statistics.

``run_t063_stage1.sh`` owns the vLLM servers, the GPU-idle check and the GPU
release check; this module only talks to the base URLs it is handed.  Every phase
is resumable: finished records are appended to ``0600`` JSONL files under the run
directory and skipped on a re-run.  Nothing printed here carries problem,
reference-solution, explanation or answer text.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from training.t063_example_homework.t063_core import (
    ARMS,
    EX_ARMS,
    EXPLANATIONS_PER_PROBLEM,
    EXPECTED_EXPLAIN_PROMPT_SHA256,
    EXPECTED_GRADER_PACKAGES,
    EXPECTED_REF_SOLUTIONS_SHA256,
    EXPLAIN_PROMPT_PATH,
    LINES,
    MAX_RESAMPLES_PER_SLOT,
    MAX_VISIBLE_TOKENS,
    MIN_VALID_EXPLANATIONS,
    TOTAL_ATTEMPTS,
    assert_grader_packages,
    assert_no_text_leak,
    assert_paths_safe,
    build_student_context,
    file_sha256,
    load_explain_prompt,
    pa3_style_note_content,
)
from training.t063_example_homework.t063_explain import (
    explanation_attempt_sampler,
    explanation_run_summary,
    generate_explanations_for_problem,
    invalid_reason_counts,
    problem_record_from_slots,
    rejudge_problem_record,
    rejudge_slots,
)
from training.t063_example_homework.t063_posttest import (
    build_author_variant,
    build_grader,
    build_simple_variants,
    d9_answer_overlap_sensitivity,
    posttest_tech_failure_summary,
    run_posttest_seeded,
    score_rows_from_record,
)
from training.t063_example_homework.t063_stats import (
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    build_score_table,
    d1_explanation_mean_minus_pa3,
    d2_split_half,
    d2prime_split_half_vs_pa3,
    d3_variance_components,
    d4_insample_best_minus_pa3,
    d5_floor,
    d6_length_spearman,
    d6prime_length_matched,
    d7_rlt_spearman,
    d8_label_split,
    d10_cross_line_spearman,
    delta_cross,
    percentile,
    positive_control,
    read_main_judge,
)

SMOKE_PROBLEMS = 3
SMOKE_EXPLANATIONS = 2
REQUIRED_FREE_GPUS = 8
POSITIVE_CONTROL_THRESHOLD = 0.20
METHOD_SPLIT_LABELS = ("SAME", "CHANGED")


class StageStop(RuntimeError):
    """A card stop line fired; carries the machine-receipt fields."""

    def __init__(
        self,
        status: str,
        rc: int = 2,
        *,
        calls: int = 0,
        failures: int = 0,
        **extra: Any,
    ) -> None:
        super().__init__(status)
        self.status = status
        self.rc = int(rc)
        self.calls = int(calls)
        self.failures = int(failures)
        self.extra = dict(extra)


# ── pure helpers (unit-tested on cu04) ───────────────────────────────────────


def receipt(status: str, rc: int, *, calls: int, failures: int, **lines: Any) -> None:
    print(f"status: {status}", flush=True)
    print(f"rc: {int(rc)}", flush=True)
    print(f"calls: {int(calls)}", flush=True)
    print(f"failures: {int(failures)}", flush=True)
    for key, value in lines.items():
        print(f"{key}: {value}", flush=True)


def phase_paths(run_dir: Path, *, smoke_tag: str = "") -> dict[str, Path]:
    # Each invocation gets its own smoke directory, so a re-run smoke is fresh
    # (never silently reuses an earlier run's 3-problem smoke records).
    if smoke_tag and ("/" in smoke_tag or "\\" in smoke_tag or ".." in smoke_tag):
        raise ValueError("unsafe smoke tag")
    smoke_dir = run_dir / "smoke" / smoke_tag if smoke_tag else run_dir / "smoke"
    return {
        "smoke_explanations": smoke_dir / "explanations.jsonl",
        "smoke_posttest": smoke_dir / "posttest_records.jsonl",
        "explanations": run_dir / "explanations" / "explanations.jsonl",
        "rejudge": run_dir / "explanations" / "rejudge.jsonl",
        "posttest": run_dir / "posttest" / "records.jsonl",
        "rlt": run_dir / "rlt" / "rlt_scores.jsonl",
        "summary": run_dir / "summary.json",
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


def read_jsonl(path: Path) -> list:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if raw:
            out.append(json.loads(raw))
    return out


def done_keys(path: Path, fields: Sequence[str]) -> set:
    return {tuple(str(r.get(f)) for f in fields) for r in read_jsonl(path)}


def select_smoke_sids(sids: Iterable[str], n: int = SMOKE_PROBLEMS) -> list:
    return sorted(str(s) for s in sids)[: int(n)]


def arms_for_explanations(explanations: Optional[Mapping[str, Any]]) -> list:
    ex = [a for a in EX_ARMS if str((explanations or {}).get(a) or "").strip()]
    return ["PA-0", "PA-3"] + ex


def valid_explanation_histogram(records: Sequence[Mapping[str, Any]]) -> dict:
    hist = Counter(
        int((r.get("problem_summary") or {}).get("valid_explanations") or 0) for r in records
    )
    return {str(k): int(v) for k, v in sorted(hist.items())}


def clamp_summary(records: Sequence[Mapping[str, Any]]) -> dict:
    total = 0
    clamped = 0
    smallest: list = []
    for rec in records:
        for slot in rec.get("slots") or []:
            for att in slot.get("attempts") or []:
                if att.get("technical_failure"):
                    continue
                total += 1
                if att.get("max_tokens_clamped"):
                    clamped += 1
                    eff = att.get("effective_max_tokens")
                    if eff is not None:
                        smallest.append(int(eff))
    return {
        "requests_total": total,
        "requests_clamped": clamped,
        "clamped_share": (clamped / total) if total else None,
        "min_effective_max_tokens": (min(smallest) if smallest else None),
    }


def length_distribution(values: Sequence[Any]) -> dict:
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return {
            "n": 0,
            "mean": None,
            "p25": None,
            "median": None,
            "p75": None,
            "min": None,
            "max": None,
        }
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "p25": percentile(vals, 0.25),
        "median": percentile(vals, 0.5),
        "p75": percentile(vals, 0.75),
        "min": vals[0],
        "max": vals[-1],
    }


def rlt_reward(token_logprobs: Sequence[Any]) -> Optional[float]:
    """RLT-style reward: mean log prob plus 0.01 x the smallest log prob."""
    vals = [float(x) for x in token_logprobs if x is not None]
    if not vals:
        return None
    return (sum(vals) / len(vals)) + 0.01 * min(vals)


def rlt_messages(source_problem: str, note: str, system_template: str) -> list:
    """Student context for the D7 forward pass: problem + explanation, no homework turn."""
    return [
        {"role": "system", "content": system_template.format(problem=str(source_problem))},
        {"role": "assistant", "content": pa3_style_note_content(str(source_problem), str(note))},
    ]


def stop_reasons(
    *,
    explanation_summary: Mapping[str, Any],
    posttest_summary: Mapping[str, Any],
    control: Optional[Mapping[str, Any]] = None,
) -> list:
    reasons: list = []
    if explanation_summary.get("stop_tech_failure"):
        reasons.append("explanation_tech_failure")
    if explanation_summary.get("stop_excluded_problems"):
        reasons.append("excluded_problems")
    if posttest_summary.get("stop_tech_failure"):
        reasons.append("posttest_tech_failure")
    if control is not None and not bool(control.get("passed")):
        reasons.append("positive_control")
    return reasons


def preflight_gate(
    *,
    prompt_sha256: str,
    ref_solutions_sha256: str,
    packages: Mapping[str, Any],
    free_gpus: Sequence[Any],
    required_gpus: int = REQUIRED_FREE_GPUS,
) -> dict:
    """Card preflight: prompt hash, reference-solution hash, grader packages, idle GPUs."""
    if str(prompt_sha256) != EXPECTED_EXPLAIN_PROMPT_SHA256:
        raise StageStop("T063_STAGE1_STOP_PROMPT_HASH")
    if str(ref_solutions_sha256) != EXPECTED_REF_SOLUTIONS_SHA256:
        raise StageStop("T063_STAGE1_STOP_REF_HASH")
    for name, want in EXPECTED_GRADER_PACKAGES.items():
        if str((packages or {}).get(name) or "") != str(want):
            raise StageStop("T063_STAGE1_STOP_GRADER_PACKAGES")
    n_free = len(list(free_gpus))
    if n_free < int(required_gpus):
        raise StageStop("T063_STAGE1_STOP_GPU_NOT_FREE", free_gpus=n_free)
    return {
        "prompt_sha256": str(prompt_sha256),
        "ref_solutions_sha256": str(ref_solutions_sha256),
        "grader_packages": {str(k): str(v) for k, v in (packages or {}).items()},
        "free_gpus": n_free,
    }


def smoke_failures(
    explanation_summary: Mapping[str, Any], posttest_summary: Mapping[str, Any]
) -> int:
    """Smoke gate: any technical failure on either side stops the run."""
    return int(explanation_summary.get("technical_failures") or 0) + int(
        posttest_summary.get("failures") or 0
    )


def _posttest_summary(records: Sequence[Mapping[str, Any]]) -> dict:
    """Post-test gate; the counters of each record live under ``tech``."""
    return posttest_tech_failure_summary([r.get("tech") or {} for r in records])


def _forbidden_texts(ctx: Mapping[str, Any], sid: str) -> list:
    """Homework variant texts the teacher request must never contain."""
    prob = ctx["problems"][sid]
    forbidden = [str(v.get("problem") or "") for v in (prob.get("variants") or [])]
    auth = (ctx.get("author_lookup") or {}).get(sid) or {}
    if str(auth.get("transfer_problem") or "").strip():
        forbidden.append(str(auth["transfer_problem"]))
    return [t for t in forbidden if t.strip()]


def _explain_records_path(paths: Mapping[str, Path]) -> Path:
    """Rejudged records once they exist; they are the set the run reports on."""
    rejudged = paths.get("rejudge")
    if rejudged is not None and rejudged.is_file():
        return rejudged
    return paths["explanations"]


def build_notes(ctx: Mapping[str, Any], explanation_records: Sequence[Mapping[str, Any]]) -> dict:
    """Per problem: the note text each arm puts in the student context (PA-0 has none)."""
    ex_by_sid = {str(r.get("source_id")): r for r in explanation_records}
    notes: dict = {}
    for sid in ctx["sids"]:
        ex = (ex_by_sid.get(sid) or {}).get("explanations") or {}
        per_arm: dict = {"PA-0": None, "PA-3": str(ctx["ref_solutions"][sid])}
        for arm in arms_for_explanations(ex):
            if arm.startswith("EX-"):
                per_arm[arm] = str(ex.get(arm) or "")
        notes[sid] = per_arm
    return notes


def arm_absolute_values(table: Any) -> dict:
    """Table 2 of the report: PA-0, PA-3, explanation mean and in-sample best per line."""
    out: dict = {}
    for line in LINES:
        sids = table.problems_with_any(line, ARMS)

        def _mean(values: Sequence[float]) -> Optional[float]:
            vals = [float(v) for v in values if v is not None]
            return (sum(vals) / len(vals)) if vals else None

        pa0 = [table.get(line, "PA-0", sid) for sid in sids]
        pa3 = [table.get(line, "PA-3", sid) for sid in sids]
        ex_mean = []
        ex_best = []
        for sid in sids:
            arms = table.arms_present(line, sid, EX_ARMS)
            if not arms:
                continue
            vals = [float(table.get(line, a, sid)) for a in arms]
            ex_mean.append(sum(vals) / len(vals))
            ex_best.append(max(vals))
        out[line] = {
            "pa0": _mean(pa0),
            "pa3": _mean(pa3),
            "ex_mean": _mean(ex_mean),
            "ex_best_in_sample": _mean(ex_best),
            "n_problems": len(sids),
        }
    return out


def problem_labels_from_method_split(records: Sequence[Mapping[str, Any]]) -> dict:
    """T-042 SAME / CHANGED labels -> ``{sid: {line: SAME | CHANGED | MIXED}}``."""
    by_sid: dict = {}
    for rec in records:
        sid = str(rec.get("source_id") or "")
        track = str(rec.get("track") or "")
        label = str(rec.get("final_label") or "").strip().upper()
        if not sid or track not in LINES or label not in METHOD_SPLIT_LABELS:
            continue
        by_sid.setdefault(sid, {}).setdefault(track, []).append(label)
    out: dict = {}
    for sid, per_line in by_sid.items():
        labels: dict = {}
        for line, vals in per_line.items():
            if all(v == "SAME" for v in vals):
                labels[line] = "SAME"
            elif all(v == "CHANGED" for v in vals):
                labels[line] = "CHANGED"
            else:
                labels[line] = "MIXED"
        out[sid] = labels
    return out


def receipt_lines_from_summary(summary: Mapping[str, Any]) -> dict:
    """Counts and statistics only; every value is an id-like token or a number."""
    main = (summary.get("main_judge") or {}).get("delta_cross") or {}
    expl = summary.get("explanations") or {}
    clamp = expl.get("max_tokens") or {}
    post = summary.get("posttest") or {}
    control = summary.get("positive_control") or {}
    per_line = control.get("per_line") or {}
    lines = {
        "n_problems_in_card": summary.get("n_problems_in_card"),
        "explanation_source": summary.get("explanation_source"),
        "explanation_cap_tokens": summary.get("explanation_cap_tokens"),
        "delta_cross_mean": main.get("mean"),
        "delta_cross_ci_lo": main.get("ci_lo"),
        "delta_cross_ci_hi": main.get("ci_hi"),
        "delta_cross_half_width": main.get("half_width"),
        "delta_cross_n_problems": main.get("n_problems"),
        "direction_author_pick_self_eval_mean": (
            (summary.get("main_judge") or {}).get("direction_author_pick_self_eval") or {}
        ).get("mean"),
        "direction_self_pick_author_eval_mean": (
            (summary.get("main_judge") or {}).get("direction_self_pick_author_eval") or {}
        ).get("mean"),
        "positive_control_passed": control.get("passed"),
        "pa3_minus_pa0_self_built": (per_line.get("self_built") or {}).get("mean"),
        "pa3_minus_pa0_author": (per_line.get("author") or {}).get("mean"),
        "explanation_attempts_total": expl.get("attempts_total"),
        "explanation_technical_failures": expl.get("technical_failures"),
        "explanation_technical_failure_rate": expl.get("technical_failure_rate"),
        "explanation_resamples_used": expl.get("resamples_used"),
        "excluded_problems": expl.get("excluded_problems"),
        "valid_explanations_histogram": expl.get("valid_explanations_histogram"),
        "max_tokens_requests_total": clamp.get("requests_total"),
        "max_tokens_requests_clamped": clamp.get("requests_clamped"),
        "max_tokens_min_effective": clamp.get("min_effective_max_tokens"),
        "ex_visible_tokens_median": (expl.get("ex_visible_tokens") or {}).get("median"),
        "pa3_note_tokens_median": (expl.get("pa3_note_tokens") or {}).get("median"),
        "posttest_student_calls": post.get("student_calls"),
        "posttest_failures": post.get("failures"),
        "posttest_tech_fail_rate": post.get("tech_fail_rate"),
        "d7_status": summary.get("d7_status"),
    }
    assert_no_text_leak(lines)
    return lines


# ── inputs and preflight ─────────────────────────────────────────────────────


def _load_inputs(args: argparse.Namespace) -> dict:
    assert_paths_safe(
        [
            args.val_parquet,
            args.ref_solutions_jsonl,
            args.author_lookup_json,
            args.method_split_labels_jsonl,
            args.run_dir,
        ]
    )
    from training.headroom_test.headroom_runner import load_val_problems
    from training.schema_grounded.probe_runner import load_reference_solutions

    problems, meta = load_val_problems(
        args.val_parquet,
        num_problems=int(args.num_problems),
        seed=int(args.seed),
        verify_sha256=True,
    )
    ref_solutions = load_reference_solutions(args.ref_solutions_jsonl)
    ref_sha = file_sha256(args.ref_solutions_jsonl)
    by_sid = {str(p["source_id"]): p for p in problems}
    sids = sorted(sid for sid in by_sid if sid in ref_solutions)
    if int(args.expect_problems) > 0 and len(sids) != int(args.expect_problems):
        raise StageStop("T063_STAGE1_STOP_PROBLEM_COUNT", n_problems=len(sids))
    author_lookup: dict = {}
    if args.author_lookup_json is not None and Path(args.author_lookup_json).is_file():
        author_lookup = json.loads(Path(args.author_lookup_json).read_text(encoding="utf-8"))
    return {
        "problems": by_sid,
        "sids": sids,
        "ref_solutions": ref_solutions,
        "author_lookup": author_lookup,
        "val_parquet_sha256": str(meta.get("val_parquet_sha256") or ""),
        "ref_solutions_sha256": ref_sha,
    }


def _preflight(ctx: Mapping[str, Any], *, free_gpus: Optional[Sequence[Any]] = None) -> dict:
    try:
        load_explain_prompt()
        prompt_sha = file_sha256(EXPLAIN_PROMPT_PATH)
    except Exception as exc:  # noqa: BLE001 - any lock failure is a hash stop
        raise StageStop("T063_STAGE1_STOP_PROMPT_HASH") from exc
    try:
        packages = assert_grader_packages()
    except Exception as exc:  # noqa: BLE001
        raise StageStop("T063_STAGE1_STOP_GRADER_PACKAGES") from exc
    return preflight_gate(
        prompt_sha256=prompt_sha,
        ref_solutions_sha256=str(ctx["ref_solutions_sha256"]),
        packages=packages,
        free_gpus=list(free_gpus or []),
        required_gpus=REQUIRED_FREE_GPUS if free_gpus is not None else 0,
    )


def _client(url: str, api_key: str, timeout: float = 1800.0) -> Any:
    import openai

    return openai.AsyncClient(base_url=url, api_key=api_key, timeout=timeout, max_retries=0)


def _tokenizer(model_dir: Path) -> tuple:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    def _count(text: str) -> int:
        return int(len(tok(str(text or ""), add_special_tokens=False)["input_ids"]))

    return tok, _count


def _split_urls(value: Optional[str]) -> list:
    if not value:
        return []
    return [u.strip() for u in str(value).split(",") if u.strip()]


# ── phases ───────────────────────────────────────────────────────────────────


async def _explain_async(
    *,
    args: argparse.Namespace,
    ctx: Mapping[str, Any],
    urls: Sequence[str],
    out_path: Path,
    sids: Sequence[str],
    explanations_per_problem: int,
    min_valid: int,
) -> None:
    tok, count_tokens = _tokenizer(args.teacher_model_dir)
    clients = [_client(u, args.api_key) for u in urls]
    sems = [asyncio.Semaphore(max(1, int(args.explain_concurrency))) for _ in urls]
    done = done_keys(out_path, ["source_id"])

    async def _one(idx: int, sid: str) -> dict:
        prob = ctx["problems"][sid]
        return await generate_explanations_for_problem(
            client=clients[idx % len(clients)],
            model=args.teacher_model_name,
            source_id=sid,
            source_problem=str(prob["problem"]),
            ref_solution=str(ctx["ref_solutions"][sid]),
            source_answer=str(prob["answer"]),
            count_tokens=count_tokens,
            tokenizer=tok,
            max_model_len=int(args.teacher_max_model_len),
            forbidden_texts=_forbidden_texts(ctx, sid),
            explanations_per_problem=int(explanations_per_problem),
            min_valid=int(min_valid),
            semaphore=sems[idx % len(sems)],
        )

    tasks = [_one(i, sid) for i, sid in enumerate(sids) if (sid,) not in done]
    for fut in asyncio.as_completed(tasks):
        append_jsonl(out_path, await fut)


async def _posttest_async(
    *,
    args: argparse.Namespace,
    ctx: Mapping[str, Any],
    student_urls: Sequence[str],
    judge_url: str,
    out_path: Path,
    sids: Sequence[str],
    notes: Mapping[str, Mapping[str, Optional[str]]],
) -> None:
    _, count_tokens = _tokenizer(args.teacher_model_dir)
    clients = [_client(u, args.api_key, timeout=600.0) for u in student_urls]
    sems = [asyncio.Semaphore(max(1, int(args.posttest_concurrency))) for _ in student_urls]
    grader = build_grader(
        judge_api_base=judge_url,
        api_key=args.api_key,
        judge_model=args.judge_model_name,
        max_window=int(args.grader_window),
    )
    done = done_keys(out_path, ["sid", "arm"])

    async def _one(idx: int, sid: str, arm: str) -> dict:
        prob = ctx["problems"][sid]
        note = notes[sid].get(arm)
        sys_prob, transcript = build_student_context(
            arm, source_problem=str(prob["problem"]), note=note
        )
        client = clients[idx % len(clients)]
        sem = sems[idx % len(sems)]
        simple_vars = build_simple_variants(prob)
        self_res = await run_posttest_seeded(
            transcript=transcript,
            problem=sys_prob,
            variants=simple_vars,
            student_client=client,
            student_model=args.student_model_name,
            grader=grader,
            line="self_built",
            arm=arm,
            source_id=sid,
            total_attempts=TOTAL_ATTEMPTS,
            student_semaphore=sem,
        )
        auth_entry = (ctx.get("author_lookup") or {}).get(sid)
        auth_res: Optional[dict] = None
        if auth_entry is not None and str(auth_entry.get("transfer_problem") or "").strip():
            auth_res = await run_posttest_seeded(
                transcript=transcript,
                problem=sys_prob,
                variants=[build_author_variant(auth_entry)],
                student_client=client,
                student_model=args.student_model_name,
                grader=grader,
                line="author",
                arm=arm,
                source_id=sid,
                total_attempts=TOTAL_ATTEMPTS,
                student_semaphore=sem,
            )
        author_block = None
        if auth_res is not None:
            author_block = {
                "answer": str(auth_entry.get("transfer_answer") or ""),
                "p_pre": float(auth_entry["pre_solve_rate_transfer_problem"]),
                "outcomes": list((auth_res.get("per_variant_outcomes") or [[]])[0]),
            }
        tech = {
            "student_calls": int(self_res.get("student_calls") or 0)
            + int((auth_res or {}).get("student_calls") or 0),
            "student_failed": int(self_res.get("student_failed") or 0)
            + int((auth_res or {}).get("student_failed") or 0),
            "grader_tech_failed": int(self_res.get("grader_tech_failed") or 0)
            + int((auth_res or {}).get("grader_tech_failed") or 0),
        }
        return {
            "sid": sid,
            "arm": arm,
            "source_answer": str(prob["answer"]),
            "visible_tokens": (int(count_tokens(note)) if note else 0),
            "self_variants": [
                {
                    "variant_id": str(v.variant_id),
                    "problem": str(v.problem),
                    "answer": str(v.answer),
                    "p_pre": float(v.p_pre),
                    "n_correct_hybrid": int(v.n_correct_hybrid),
                    "b": float(v.b),
                }
                for v in simple_vars
            ],
            "self_outcomes": list(self_res.get("per_variant_outcomes") or []),
            "author": author_block,
            "tech": tech,
        }

    jobs = [
        (sid, arm)
        for sid in sids
        for arm in notes.get(sid, {})
        if (sid, arm) not in done
    ]
    tasks = [_one(i, sid, arm) for i, (sid, arm) in enumerate(jobs)]
    for fut in asyncio.as_completed(tasks):
        append_jsonl(out_path, await fut)


async def _rlt_async(
    *,
    args: argparse.Namespace,
    ctx: Mapping[str, Any],
    url: str,
    out_path: Path,
    notes: Mapping[str, Mapping[str, Optional[str]]],
) -> None:
    from eduardo.metrics import correctness as author_correctness

    tok, _ = _tokenizer(args.student_model_dir)
    client = _client(url, args.api_key, timeout=600.0)
    sem = asyncio.Semaphore(max(1, int(args.rlt_concurrency)))
    done = done_keys(out_path, ["sid", "arm"])
    system_template = author_correctness._STUDENT_SYSTEM_PROMPT

    async def _one(sid: str, arm: str) -> dict:
        note = notes[sid].get(arm)
        if not note:
            return {"sid": sid, "arm": arm, "reward": None, "n_tokens": 0, "status": "no_note"}
        messages = rlt_messages(str(ctx["problems"][sid]["problem"]), note, system_template)
        prompt_ids = list(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        sol_ids = list(tok.encode(str(ctx["ref_solutions"][sid]), add_special_tokens=False))
        if not sol_ids:
            return {"sid": sid, "arm": arm, "reward": None, "n_tokens": 0, "status": "empty_solution"}
        try:
            async with sem:
                resp = await client.completions.create(
                    model=args.student_model_name,
                    prompt=prompt_ids + sol_ids,
                    max_tokens=1,
                    echo=True,
                    logprobs=0,
                    temperature=0.0,
                )
            lp = list(getattr(resp.choices[0].logprobs, "token_logprobs", None) or [])
            scored = lp[len(prompt_ids): len(prompt_ids) + len(sol_ids)]
            return {
                "sid": sid,
                "arm": arm,
                "reward": rlt_reward(scored),
                "n_tokens": len(scored),
                "status": "ok",
            }
        except Exception as exc:  # noqa: BLE001 - counted, never printed with text
            return {
                "sid": sid,
                "arm": arm,
                "reward": None,
                "n_tokens": 0,
                "status": "technical_failure",
                "error_type": type(exc).__name__,
            }

    jobs = [
        (sid, arm)
        for sid in ctx["sids"]
        for arm in notes.get(sid, {})
        if str(arm).startswith("EX-") and (sid, arm) not in done
    ]
    tasks = [_one(sid, arm) for sid, arm in jobs]
    for fut in asyncio.as_completed(tasks):
        append_jsonl(out_path, await fut)


def _phase_smoke(args: argparse.Namespace, ctx: Mapping[str, Any], paths: Mapping[str, Path]) -> int:
    sids = select_smoke_sids(ctx["sids"])
    urls = _split_urls(args.teacher_urls)
    student_urls = _split_urls(args.student_urls)
    if not urls or not student_urls or not args.judge_url:
        raise StageStop("T063_STAGE1_STOP_SMOKE_NO_SERVER")
    asyncio.run(
        _explain_async(
            args=args,
            ctx=ctx,
            urls=urls,
            out_path=paths["smoke_explanations"],
            sids=sids,
            explanations_per_problem=SMOKE_EXPLANATIONS,
            min_valid=0,
        )
    )
    records = [
        rejudge_problem_record(
            r, explanations_per_problem=SMOKE_EXPLANATIONS, min_valid=0
        )
        for r in read_jsonl(paths["smoke_explanations"])
    ]
    notes = build_notes(ctx, records)
    asyncio.run(
        _posttest_async(
            args=args,
            ctx=ctx,
            student_urls=student_urls,
            judge_url=args.judge_url,
            out_path=paths["smoke_posttest"],
            sids=sids,
            notes=notes,
        )
    )
    expl = explanation_run_summary(records)
    post = _posttest_summary(read_jsonl(paths["smoke_posttest"]))
    failures = smoke_failures(expl, post)
    lines = {
        "smoke_problems": len(sids),
        "smoke_explanations_per_problem": SMOKE_EXPLANATIONS,
        "smoke_max_visible_tokens": int(MAX_VISIBLE_TOKENS),
        "smoke_arms": sorted({a for sid in sids for a in notes.get(sid, {})}),
        "smoke_explanation_attempts": expl["attempts_total"],
        "smoke_explanation_technical_failures": expl["technical_failures"],
        "smoke_valid_explanations": expl["valid_explanations"],
        "smoke_invalid_reason_counts": invalid_reason_counts(records),
        "smoke_student_calls": post["student_calls"],
        "smoke_posttest_failures": post["failures"],
    }
    assert_no_text_leak(lines)
    if failures > 0:
        receipt("T063_STAGE1_STOP_SMOKE", 2, calls=post["student_calls"], failures=failures, **lines)
        return 2
    receipt("T063_STAGE1_SMOKE_OK", 0, calls=post["student_calls"], failures=0, **lines)
    return 0


def _phase_explain(args: argparse.Namespace, ctx: Mapping[str, Any], paths: Mapping[str, Path]) -> int:
    urls = _split_urls(args.teacher_urls)
    if not urls:
        raise StageStop("T063_STAGE1_STOP_NO_TEACHER")
    asyncio.run(
        _explain_async(
            args=args,
            ctx=ctx,
            urls=urls,
            out_path=paths["explanations"],
            sids=ctx["sids"],
            explanations_per_problem=EXPLANATIONS_PER_PROBLEM,
            min_valid=MIN_VALID_EXPLANATIONS,
        )
    )
    records = read_jsonl(paths["explanations"])
    expl = explanation_run_summary(records)
    clamp = clamp_summary(records)
    lines = {
        "explanation_problems": expl["n_problems"],
        "explanation_attempts_total": expl["attempts_total"],
        "explanation_technical_failures": expl["technical_failures"],
        "explanation_technical_failure_rate": expl["technical_failure_rate"],
        "explanation_resamples_used": expl["resamples_used"],
        "excluded_problems": expl["excluded_problems"],
        "valid_explanations_histogram": valid_explanation_histogram(records),
        "max_tokens_requests_total": clamp["requests_total"],
        "max_tokens_requests_clamped": clamp["requests_clamped"],
        "max_tokens_min_effective": clamp["min_effective_max_tokens"],
    }
    assert_no_text_leak(lines)
    if expl["stop_tech_failure"] or expl["stop_excluded_problems"]:
        status = (
            "T063_STAGE1_STOP_EXPLANATION_TECH"
            if expl["stop_tech_failure"]
            else "T063_STAGE1_STOP_EXCLUDED_PROBLEMS"
        )
        receipt(status, 2, calls=expl["attempts_total"], failures=expl["technical_failures"], **lines)
        return 2
    receipt(
        "T063_STAGE1_EXPLAIN_OK",
        0,
        calls=expl["attempts_total"],
        failures=expl["technical_failures"],
        **lines,
    )
    return 0


async def _rejudge_async(
    *,
    args: argparse.Namespace,
    ctx: Mapping[str, Any],
    urls: Sequence[str],
    originals: Mapping[str, Mapping[str, Any]],
    out_path: Path,
    min_valid: int,
) -> None:
    tok, count_tokens = _tokenizer(args.teacher_model_dir)
    clients = [_client(u, args.api_key) for u in urls]
    sems = [asyncio.Semaphore(max(1, int(args.explain_concurrency))) for _ in urls]
    done = done_keys(out_path, ["source_id"])

    async def _one(idx: int, sid: str) -> dict:
        slots = rejudge_slots(originals[sid])
        short = [s for s in slots if not any(bool(a.get("valid")) for a in s["attempts"])]
        if short:
            prob = ctx["problems"][sid]
            sampler = explanation_attempt_sampler(
                client=clients[idx % len(clients)],
                model=args.teacher_model_name,
                source_problem=str(prob["problem"]),
                ref_solution=str(ctx["ref_solutions"][sid]),
                source_answer=str(prob["answer"]),
                count_tokens=count_tokens,
                tokenizer=tok,
                max_model_len=int(args.teacher_max_model_len),
                forbidden_texts=_forbidden_texts(ctx, sid),
                semaphore=sems[idx % len(sems)],
            )
            for slot in short:
                remaining = (MAX_RESAMPLES_PER_SLOT + 1) - len(slot["attempts"])
                for _ in range(max(0, remaining)):
                    attempt = await sampler()
                    slot["attempts"].append(attempt)
                    if attempt["valid"]:
                        break
        return problem_record_from_slots(
            sid,
            slots,
            explanations_per_problem=EXPLANATIONS_PER_PROBLEM,
            min_valid=int(min_valid),
        )

    tasks = [_one(i, sid) for i, sid in enumerate(ctx["sids"]) if (sid,) not in done]
    for fut in asyncio.as_completed(tasks):
        append_jsonl(out_path, await fut)


def _phase_rejudge(args: argparse.Namespace, ctx: Mapping[str, Any], paths: Mapping[str, Path]) -> int:
    """Rejudge existing explanations under the current cap; resample only short slots."""
    urls = _split_urls(args.teacher_urls)
    source = paths["explanations"]
    if not source.is_file():
        raise StageStop("T063_STAGE1_STOP_NO_EXPLANATIONS")
    if not urls:
        raise StageStop("T063_STAGE1_STOP_NO_TEACHER")
    originals = {str(r.get("source_id")): r for r in read_jsonl(source)}
    missing = [sid for sid in ctx["sids"] if sid not in originals]
    if missing:
        raise StageStop("T063_STAGE1_STOP_EXPLANATION_SET", n_missing=len(missing))
    asyncio.run(
        _rejudge_async(
            args=args,
            ctx=ctx,
            urls=urls,
            originals=originals,
            out_path=paths["rejudge"],
            min_valid=MIN_VALID_EXPLANATIONS,
        )
    )
    records = read_jsonl(paths["rejudge"])
    expl = explanation_run_summary(records)
    orig_slot_counts = {
        (sid, s["slot"]): len(s["attempts"])
        for sid, r in originals.items()
        for s in (r.get("slots") or [])
    }
    orig_totals = {
        sid: sum(len(s["attempts"]) for s in (r.get("slots") or []))
        for sid, r in originals.items()
    }
    resampled_slots = 0
    added = 0
    still_invalid = 0
    for rec in records:
        sid = str(rec.get("source_id"))
        added += max(
            0,
            sum(len(s["attempts"]) for s in (rec.get("slots") or []))
            - orig_totals.get(sid, 0),
        )
        for slot in rec.get("slots") or []:
            before = orig_slot_counts.get((sid, slot["slot"]), 0)
            if len(slot["attempts"]) > before:
                resampled_slots += 1
            if not bool((slot.get("summary") or {}).get("valid")):
                still_invalid += 1
    lines = {
        "rejudge_problems": len(records),
        "rejudge_max_visible_tokens": int(MAX_VISIBLE_TOKENS),
        "rejudge_attempts_total": expl["attempts_total"],
        "rejudge_valid_explanations": expl["valid_explanations"],
        "rejudge_excluded_problems": expl["excluded_problems"],
        "rejudge_resamples_used": expl["resamples_used"],
        "rejudge_slots_resampled": resampled_slots,
        "rejudge_resamples_added": added,
        "rejudge_slots_still_invalid": still_invalid,
        "rejudge_technical_failures": expl["technical_failures"],
        "rejudge_valid_explanations_histogram": valid_explanation_histogram(records),
        "rejudge_invalid_reason_counts": invalid_reason_counts(records),
    }
    assert_no_text_leak(lines)
    if expl["stop_tech_failure"] or expl["stop_excluded_problems"]:
        status = (
            "T063_STAGE1_STOP_EXPLANATION_TECH"
            if expl["stop_tech_failure"]
            else "T063_STAGE1_STOP_EXCLUDED_PROBLEMS"
        )
        receipt(status, 2, calls=expl["attempts_total"], failures=expl["technical_failures"], **lines)
        return 2
    receipt(
        "T063_STAGE1_REJUDGE_OK",
        0,
        calls=expl["attempts_total"],
        failures=expl["technical_failures"],
        **lines,
    )
    return 0


def _phase_posttest(args: argparse.Namespace, ctx: Mapping[str, Any], paths: Mapping[str, Path]) -> int:
    student_urls = _split_urls(args.student_urls)
    if not student_urls or not args.judge_url:
        raise StageStop("T063_STAGE1_STOP_NO_STUDENT_OR_JUDGE")
    missing = [sid for sid in ctx["sids"] if sid not in (ctx.get("author_lookup") or {})]
    if missing:
        raise StageStop("T063_STAGE1_STOP_AUTHOR_LOOKUP", missing=len(missing))
    records = read_jsonl(_explain_records_path(paths))
    notes = build_notes(ctx, records)
    asyncio.run(
        _posttest_async(
            args=args,
            ctx=ctx,
            student_urls=student_urls,
            judge_url=args.judge_url,
            out_path=paths["posttest"],
            sids=ctx["sids"],
            notes=notes,
        )
    )
    post_records = read_jsonl(paths["posttest"])
    post = _posttest_summary(post_records)
    lines = {
        "posttest_records": len(post_records),
        "posttest_student_calls": post["student_calls"],
        "posttest_failures": post["failures"],
        "posttest_tech_fail_rate": post["tech_fail_rate"],
    }
    assert_no_text_leak(lines)
    if post["stop_tech_failure"]:
        receipt(
            "T063_STAGE1_STOP_POSTTEST_TECH",
            2,
            calls=post["student_calls"],
            failures=post["failures"],
            **lines,
        )
        return 2
    receipt("T063_STAGE1_POSTTEST_OK", 0, calls=post["student_calls"], failures=post["failures"], **lines)
    return 0


def rlt_run_status(rc: int, ok: int) -> str:
    """D7 counts only when the forward pass ran cleanly and produced records."""
    return "computed" if int(rc) == 0 and int(ok) > 0 else "failed"


def _phase_rlt(args: argparse.Namespace, ctx: Mapping[str, Any], paths: Mapping[str, Path]) -> int:
    """D7 forward pass; it never stops the run, the statistics phase decides."""

    def _report(status: str, rc: int) -> int:
        records = read_jsonl(paths["rlt"])
        failed = sum(1 for r in records if str(r.get("status")) == "technical_failure")
        ok = sum(1 for r in records if str(r.get("status")) == "ok")
        lines = {
            "rlt_records": len(records),
            "rlt_ok": ok,
            "rlt_technical_failures": failed,
            "d7_status": rlt_run_status(rc, ok),
        }
        assert_no_text_leak(lines)
        receipt(status, rc, calls=len(records), failures=failed, **lines)
        return rc

    if not args.rlt_url:
        return _report("T063_STAGE1_RLT_FAILED", 3)
    notes = build_notes(ctx, read_jsonl(_explain_records_path(paths)))
    try:
        asyncio.run(
            _rlt_async(args=args, ctx=ctx, url=args.rlt_url, out_path=paths["rlt"], notes=notes)
        )
    except Exception:  # noqa: BLE001 - a broken D7 must not block the main judge
        return _report("T063_STAGE1_RLT_FAILED", 3)
    return _report("T063_STAGE1_RLT_DONE", 0)


def build_stats_summary(
    *,
    n_problems_in_card: int,
    val_parquet_sha256: str,
    ref_solutions_sha256: str,
    expl_records: Sequence[Mapping[str, Any]],
    post_records: Sequence[Mapping[str, Any]],
    rlt_records: Sequence[Mapping[str, Any]],
    equiv_fn: Callable[[str, str], bool],
    d7_status: str = "computed",
    labels: Optional[Mapping[str, Any]] = None,
    wnorm_fn: Optional[Callable[..., Mapping[str, Any]]] = None,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
    explanation_source: str = "original",
    explanation_cap_tokens: int = MAX_VISIBLE_TOKENS,
) -> dict:
    """Everything the statistics phase reports; no file I/O and no kit imports."""
    tokens_by_arm_sid = {
        (str(r["arm"]), str(r["sid"])): r.get("visible_tokens") for r in post_records
    }
    rows: list = []
    for rec in post_records:
        for row in score_rows_from_record(rec, wnorm_fn=wnorm_fn):
            row["visible_tokens"] = tokens_by_arm_sid.get((str(row["arm"]), str(row["sid"])))
            rows.append(row)
    table = build_score_table(rows)

    expl = explanation_run_summary(expl_records)
    clamp = clamp_summary(expl_records)
    post = posttest_tech_failure_summary([r.get("tech") or {} for r in post_records])
    control = positive_control(table, threshold=POSITIVE_CONTROL_THRESHOLD, seed=seed, draws=draws)
    reasons = stop_reasons(explanation_summary=expl, posttest_summary=post, control=control)

    ex_tokens = [
        v
        for r in expl_records
        for v in (r.get("visible_tokens") or {}).values()
        if v is not None
    ]
    pa3_tokens = [
        tokens_by_arm_sid.get(("PA-3", str(r.get("source_id")))) for r in expl_records
    ]

    summary: dict = {
        "n_problems_in_card": int(n_problems_in_card),
        "val_parquet_sha256": str(val_parquet_sha256),
        "ref_solutions_sha256": str(ref_solutions_sha256),
        "explanation_source": str(explanation_source),
        "explanation_cap_tokens": int(explanation_cap_tokens),
        "explanations": {
            **expl,
            "valid_explanations_histogram": valid_explanation_histogram(expl_records),
            "max_tokens": clamp,
            "ex_visible_tokens": length_distribution(ex_tokens),
            "pa3_note_tokens": length_distribution(pa3_tokens),
        },
        "posttest": post,
        "positive_control": control,
        "stop_reasons": reasons,
        "arm_absolute_values": arm_absolute_values(table),
        "calls": int(post["student_calls"]),
        "failures": int(post["failures"]),
    }
    if reasons:
        summary["verdict"] = "not_read"
        return summary

    main = delta_cross(table, seed=seed, draws=draws)
    summary["main_judge"] = main
    summary["verdict"] = read_main_judge(main)
    summary["descriptives"] = {
        "D1": {line: d1_explanation_mean_minus_pa3(table, line, seed=seed, draws=draws) for line in LINES},
        "D2": {line: d2_split_half(table, line, seed=seed, draws=draws) for line in LINES},
        "D2prime": d2prime_split_half_vs_pa3(table, seed=seed, draws=draws),
        "D3": {line: d3_variance_components(table, line) for line in LINES},
        "D4": {line: d4_insample_best_minus_pa3(table, line, seed=seed, draws=draws) for line in LINES},
        "D5": {line: d5_floor(table, line, seed=seed, draws=draws) for line in LINES},
        "D6": {line: d6_length_spearman(table, line, seed=seed, draws=draws) for line in LINES},
        "D6prime": d6prime_length_matched(table, seed=seed, draws=draws),
        "D10": d10_cross_line_spearman(table, seed=seed, draws=draws),
    }
    rlt_scores = {
        (str(r["sid"]), str(r["arm"])): r.get("reward")
        for r in rlt_records
        if r.get("reward") is not None
    }
    if str(d7_status) == "computed" and rlt_scores:
        summary["d7_status"] = "computed"
        summary["descriptives"]["D7"] = {
            line: d7_rlt_spearman(table, rlt_scores, line, seed=seed, draws=draws)
            for line in LINES
        }
    else:
        summary["d7_status"] = "failed" if str(d7_status) != "computed" else "no_records"
        summary["descriptives"]["D7"] = {
            "status": "not_computed",
            "reason": summary["d7_status"],
        }
    if labels:
        summary["descriptives"]["D8"] = d8_label_split(table, labels, seed=seed, draws=draws)
    else:
        summary["descriptives"]["D8"] = {"status": "not_computed", "reason": "labels_missing"}
    summary["descriptives"]["D9"] = d9_answer_overlap_sensitivity(
        post_records,
        equiv_fn=equiv_fn,
        wnorm_fn=wnorm_fn,
        seed=seed,
        draws=draws,
    )
    return summary


def final_status(summary: Mapping[str, Any]) -> tuple[str, int]:
    reasons = [str(r) for r in (summary.get("stop_reasons") or [])]
    if reasons:
        return "T063_STAGE1_STOP_" + "_".join(r.upper() for r in reasons), 2
    if str(summary.get("d7_status") or "") != "computed":
        return "T063_STAGE1_DONE_D7_MISSING", 0
    return "T063_STAGE1_DONE", 0


def _phase_stats(args: argparse.Namespace, ctx: Mapping[str, Any], paths: Mapping[str, Path]) -> int:
    from training.schema_grounded.schema_validator import validate_g2_math_equivalence

    expl_path = _explain_records_path(paths)
    expl_records = read_jsonl(expl_path)
    post_records = read_jsonl(paths["posttest"])
    rlt_records = read_jsonl(paths["rlt"])
    if not expl_records or not post_records:
        raise StageStop("T063_STAGE1_STOP_NO_RECORDS")

    labels_path = args.method_split_labels_jsonl
    labels = None
    if labels_path is not None and Path(labels_path).is_file():
        labels = problem_labels_from_method_split(read_jsonl(Path(labels_path)))

    summary = build_stats_summary(
        n_problems_in_card=len(ctx["sids"]),
        val_parquet_sha256=str(ctx["val_parquet_sha256"]),
        ref_solutions_sha256=str(ctx["ref_solutions_sha256"]),
        expl_records=expl_records,
        post_records=post_records,
        rlt_records=rlt_records,
        equiv_fn=lambda a, b: bool(validate_g2_math_equivalence(str(a), str(b))[0]),
        d7_status=str(args.d7_status),
        labels=labels,
        seed=int(args.seed),
        draws=int(args.bootstrap_draws),
        explanation_source=("rejudge" if expl_path == paths["rejudge"] else "original"),
    )
    status, rc = final_status(summary)
    paths["summary"].parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths["summary"].write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(paths["summary"], 0o600)

    lines = receipt_lines_from_summary(summary)
    receipt(status, rc, calls=int(summary["calls"]), failures=int(summary["failures"]), **lines)
    print(f"verdict: {summary['verdict']}", flush=True)
    return rc


def _phase_preflight(args: argparse.Namespace, ctx: Mapping[str, Any]) -> int:
    import time

    from training.routeA_reward.stage2_dev_sim import select_free_gpus, snapshot_gpus

    first = snapshot_gpus()
    time.sleep(2)
    second = snapshot_gpus()
    free = select_free_gpus(first, second)
    info = _preflight(ctx, free_gpus=free)
    lines = {
        "prompt_sha256": info["prompt_sha256"],
        "ref_solutions_sha256": info["ref_solutions_sha256"],
        "free_gpus": info["free_gpus"],
        "n_problems_in_card": len(ctx["sids"]),
        "val_parquet_sha256": ctx["val_parquet_sha256"],
    }
    assert_no_text_leak(lines)
    receipt("T063_STAGE1_PREFLIGHT_OK", 0, calls=0, failures=0, **lines)
    return 0


def _dispatch(args: argparse.Namespace) -> int:
    paths = phase_paths(Path(args.run_dir), smoke_tag=str(args.smoke_tag or ""))
    Path(args.run_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
    ctx = _load_inputs(args)
    if args.phase == "preflight":
        return _phase_preflight(args, ctx)
    _preflight(ctx)
    if args.phase == "smoke":
        return _phase_smoke(args, ctx, paths)
    if args.phase == "explain":
        return _phase_explain(args, ctx, paths)
    if args.phase == "rejudge":
        return _phase_rejudge(args, ctx, paths)
    if args.phase == "posttest":
        return _phase_posttest(args, ctx, paths)
    if args.phase == "rlt":
        return _phase_rlt(args, ctx, paths)
    return _phase_stats(args, ctx, paths)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-063 stage 1 driver (counts and statistics only)")
    ap.add_argument(
        "--phase",
        choices=("preflight", "smoke", "explain", "rejudge", "posttest", "rlt", "stats"),
        required=True,
    )
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--smoke-tag", default="")
    ap.add_argument("--val-parquet", type=Path, required=True)
    ap.add_argument("--ref-solutions-jsonl", type=Path, required=True)
    ap.add_argument("--author-lookup-json", type=Path, default=None)
    ap.add_argument("--method-split-labels-jsonl", type=Path, default=None)
    ap.add_argument("--num-problems", type=int, default=100)
    ap.add_argument("--expect-problems", type=int, default=94)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--bootstrap-draws", type=int, default=DEFAULT_DRAWS)
    ap.add_argument("--teacher-model-dir", type=Path, required=True)
    ap.add_argument("--teacher-model-name", default="t063-teacher")
    ap.add_argument("--teacher-max-model-len", type=int, default=32768)
    ap.add_argument("--student-model-dir", type=Path, required=True)
    ap.add_argument("--student-model-name", default="student-local")
    ap.add_argument("--judge-model-name", default="judge-local")
    ap.add_argument("--teacher-urls", default="")
    ap.add_argument("--student-urls", default="")
    ap.add_argument("--judge-url", default="")
    ap.add_argument("--rlt-url", default="")
    ap.add_argument("--d7-status", default="computed", choices=["computed", "failed"])
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--explain-concurrency", type=int, default=16)
    ap.add_argument("--posttest-concurrency", type=int, default=24)
    ap.add_argument("--rlt-concurrency", type=int, default=8)
    ap.add_argument("--grader-window", type=int, default=64)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except StageStop as stop:
        receipt(stop.status, stop.rc, calls=stop.calls, failures=stop.failures, **stop.extra)
        return stop.rc


if __name__ == "__main__":
    raise SystemExit(main())
