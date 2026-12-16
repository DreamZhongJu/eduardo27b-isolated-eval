"""T-069 stage-1 driver: inputs, clean-explanation audit, CPU checks, preflight,
3-problem smoke, full post-test, and statistics.

``run_t069_stage1.sh`` owns waiting, vLLM servers, and GPU bookkeeping; this
module only reads pinned inputs, runs CPU audits/checks, calls the given base
URLs, and writes resumable ``0600`` JSONL records + ``summary.json``.
Nothing printed here ever carries problem, explanation, or dialogue prose.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

from training.t069_clean_explain import t069_checks as checks
from training.t069_clean_explain import t069_clean as clean_mod
from training.t069_clean_explain import t069_core as core
from training.t069_clean_explain import t069_dialogue as dialogue_mod
from training.t069_clean_explain import t069_posttest as posttest
from training.t069_clean_explain import t069_stats as stats

SMOKE_PROBLEMS = 3
REQUIRED_FREE_GPUS = 8


class StageStop(RuntimeError):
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
        "clean_audit": run_dir / "clean_audit.json",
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


def write_json_0600(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.chmod(path, 0o600)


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
        "t053_sft": Path(args.t053_sft_transcript),
    }


def load_inputs(args: argparse.Namespace) -> dict:
    paths = input_paths(args)
    core.assert_paths_safe([*paths.values(), args.run_dir])
    from training.t063_example_homework.t063_stage1 import _load_inputs as t063_load_inputs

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
    t053_rows = core.read_jsonl(paths["t053_sft"])
    ctx["t053_rows"] = t053_rows
    ctx["dialogues"] = core.load_t053_sft_dialogues(t053_rows)
    ctx["input_sha256"] = core.verify_input_hashes(paths)
    ctx["paths"] = paths
    return ctx


def _tokenizer(model_dir: Path) -> tuple:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    def _count(text: str) -> int:
        return int(len(tok(str(text or ""), add_special_tokens=False)["input_ids"]))

    return tok, _count


def run_clean_pairing(
    ctx: Mapping[str, Any],
    *,
    count_tokens: Any,
    boxed_extract: Any = None,
    verify_fn: Any = None,
    answer_check: Any = None,
) -> dict:
    return clean_mod.rejudge_and_pair_explanations(
        rejudge_records=ctx["rejudge"],
        problems=ctx["problems"],
        sids=ctx["sids"],
        count_tokens=count_tokens,
        boxed_extract=boxed_extract,
        verify_fn=verify_fn,
        answer_check=answer_check,
    )


def _check_clean_stops(clean_res: Mapping[str, Any]) -> None:
    s = clean_res["summary"]
    stops = s["stops"]
    extra = {
        "slots_complete": s["slots_complete"],
        "raw_valid_slots": s["raw_valid_slots"],
        "raw_valid_missing_close_think": s["raw_valid_missing_close_think"],
        "clean_residual_think_tags": s["clean_residual_think_tags"],
        "excluded_problems": s["excluded_problems"],
    }
    if stops["slots_incomplete"]:
        raise StageStop("T069_STOP_SLOTS_INCOMPLETE", **extra)
    if stops["missing_close_think"]:
        raise StageStop("T069_STOP_MISSING_CLOSE_THINK", **extra)
    if stops["residual_think_tag"]:
        raise StageStop("T069_STOP_RESIDUAL_THINK_TAG", **extra)
    if stops["too_many_excluded"]:
        raise StageStop("T069_STOP_TOO_MANY_EXCLUDED", **extra)


def build_context_plan(
    ctx: Mapping[str, Any],
    clean_res: Mapping[str, Any],
    *,
    smoke: bool = False,
) -> dict:
    """Build per-problem student context list over the UNIFIED problem set."""
    _check_clean_stops(clean_res)
    included_sids = list(clean_res["included_sids"])
    paired_by_sid = clean_res["paired_by_sid"]
    sft_by_sid = (ctx["dialogues"] or {}).get(core.SFT_ARM) or {}
    plan: dict = {}

    for sid in included_sids:
        pa3 = str(ctx["ref_solutions"][sid])
        slots = sorted(paired_by_sid[sid].keys())
        if smoke:
            slots = slots[:1]
        contexts: list = [
            {
                "arm": core.PA0_ARM,
                "slot": None,
                "dialogue_idx": 0,
                "kind": "note",
                "note": None,
            },
            {
                "arm": core.PA3_ARM,
                "slot": None,
                "dialogue_idx": 0,
                "kind": "note",
                "note": pa3,
            },
        ]
        for slot_num in slots:
            entry = paired_by_sid[sid][slot_num]
            contexts.append(
                {
                    "arm": core.clean_arm_name(slot_num),
                    "slot": int(slot_num),
                    "dialogue_idx": 0,
                    "kind": "note",
                    "note": str(entry["clean_text"]),
                    "precomputed_tokens": int(entry["clean_tokens"]),
                }
            )
            contexts.append(
                {
                    "arm": core.raw_arm_name(slot_num),
                    "slot": int(slot_num),
                    "dialogue_idx": 0,
                    "kind": "note",
                    "note": str(entry["raw_text"]),
                    "precomputed_tokens": int(entry["raw_tokens"]),
                }
            )
        per_sft = sft_by_sid.get(sid)
        if not per_sft:
            raise StageStop("T069_STOP_DIALOGUE_MISSING")
        for entry in per_sft:
            if smoke and int(entry["dialogue_idx"]) != 0:
                continue
            contexts.append(
                {
                    "arm": core.SFT_ARM,
                    "slot": None,
                    "dialogue_idx": int(entry["dialogue_idx"]),
                    "kind": "dialogue",
                    "messages": entry["messages"],
                }
            )
        plan[sid] = contexts
    return plan


# ── phases ─────────────────────────────────────────────────────────────────


def _input_receipt(ctx: Mapping[str, Any]) -> dict:
    counts = core.dialogue_counts(ctx["dialogues"])
    sft_c = counts.get(core.SFT_ARM) or {}
    lines = {
        "problems": len(ctx["sids"]),
        "t063_rejudge_records": len(ctx["rejudge"]),
        "sft_problems": sft_c.get("problems"),
        "sft_dialogues_total": sft_c.get("dialogues_total"),
        "sft_problems_not_4": sft_c.get("problems_not_4"),
    }
    for key, sha in sorted((ctx.get("input_sha256") or {}).items()):
        lines[f"sha_{key}"] = str(sha)
    return lines


def _phase_inputs(args: argparse.Namespace) -> int:
    ctx = load_inputs(args)
    lines = _input_receipt(ctx)
    core.assert_no_text_leak(lines)
    receipt("T069_INPUTS_OK", 0, calls=0, failures=0, **lines)
    return 0


def _phase_clean_audit(args: argparse.Namespace, paths: Mapping[str, Path]) -> int:
    """Stage 0 item 1 pure-CPU audit on Pro 5000 (counts only, zero text)."""
    ctx = load_inputs(args)
    if not args.teacher_model_dir:
        raise StageStop("T069_STOP_NO_TEACHER_TOKENIZER")
    _, count_tokens = _tokenizer(Path(args.teacher_model_dir))
    clean_res = run_clean_pairing(ctx, count_tokens=count_tokens)
    s = clean_res["summary"]
    write_json_0600(paths["clean_audit"], s)

    tok_len = s["token_lengths"]
    lines = {
        "problems_input": s["problems_input"],
        "slots_expected": s["slots_expected"],
        "slots_total": s["slots_total"],
        "slots_complete": s["slots_complete"],
        "raw_valid_slots": s["raw_valid_slots"],
        "raw_valid_with_close_think": s["raw_valid_with_close_think"],
        "raw_valid_close_think_ratio": s["raw_valid_close_think_ratio"],
        "raw_valid_missing_close_think": s["raw_valid_missing_close_think"],
        "clean_residual_think_tags": s["clean_residual_think_tags"],
        "clean_valid_slots": s["clean_valid_slots"],
        "clean_invalid_slots": s["clean_invalid_slots"],
        "clean_texts_no_think_tags_checked": s["clean_texts_no_think_tags_checked"],
        "paired_slots_all_problems": s["paired_slots_all_problems"],
        "paired_slots_included": s["paired_slots_included"],
        "included_problems": s["included_problems"],
        "excluded_problems": s["excluded_problems"],
        "ex1_valid_included_problems": s["ex1_valid_included_problems"],
        "clean_visible_tokens_median": (tok_len.get("paired_clean") or {}).get("median"),
        "clean_visible_tokens_p25": (tok_len.get("paired_clean") or {}).get("p25"),
        "clean_visible_tokens_p75": (tok_len.get("paired_clean") or {}).get("p75"),
        "raw_visible_tokens_median": (tok_len.get("paired_raw") or {}).get("median"),
        "thinking_tokens_median": (tok_len.get("thinking_all") or {}).get("median"),
        "clean_audit_written": paths["clean_audit"].name,
    }
    for k, v in (s.get("paired_slots_per_problem_hist_all") or {}).items():
        lines[f"paired_hist_slots_{k}"] = v
    for k, v in (s.get("clean_invalid_reasons") or {}).items():
        lines[f"clean_invalid_reason_{k}"] = v
    core.assert_no_text_leak(lines)
    _check_clean_stops(clean_res)
    receipt("T069_CLEAN_AUDIT_OK", 0, calls=s["raw_valid_slots"], failures=0, **lines)
    return 0


def _phase_checks(args: argparse.Namespace, paths: Mapping[str, Path]) -> int:
    """CPU checks: RAW/CLEAN/SFT context consistency, fallback scan, variant
    non-overlap, seed uniqueness/disjointness, and attempt budget verification.
    """
    ctx = load_inputs(args)
    if not args.teacher_model_dir:
        raise StageStop("T069_STOP_NO_TEACHER_TOKENIZER")
    _, count_tokens = _tokenizer(Path(args.teacher_model_dir))
    clean_res = run_clean_pairing(ctx, count_tokens=count_tokens)
    _check_clean_stops(clean_res)
    included_sids = list(clean_res["included_sids"])

    var_chk = core.inspect_two_line_variants(
        ctx["problems"], ctx.get("author_lookup") or {}, included_sids
    )
    note_chk = checks.check_note_contexts_vs_t064(
        problems=ctx["problems"],
        sids=included_sids,
        paired_by_sid=clean_res["paired_by_sid"],
        ref_solutions=ctx["ref_solutions"],
        author_lookup=ctx.get("author_lookup") or {},
    )
    dlg_chk = checks.scan_dialogue_consistency_and_fallback(
        problems=ctx["problems"],
        sids=included_sids,
        dialogues=ctx["dialogues"],
        author_lookup=ctx.get("author_lookup") or {},
    )
    plan = build_context_plan(ctx, clean_res, smoke=False)
    seed_chk = checks.check_plan_seeds_and_budgets(
        problems=ctx["problems"],
        author_lookup=ctx.get("author_lookup") or {},
        plan=plan,
        sids=included_sids,
    )

    lines = {
        "included_problems": len(included_sids),
        "variants_checked_self": var_chk["self_variants_checked"],
        "variants_checked_author": var_chk["author_variants_checked"],
        "variant_empty_self_problems": var_chk["empty_self_variants_problems"],
        "variant_dup_id_problems": var_chk["duplicate_self_variant_id_problems"],
        "variant_auth_id_coll_problems": var_chk["author_id_collision_problems"],
        "variant_exact_overlap_problems": var_chk["exact_text_overlap_problems"],
        "variant_exact_overlap_variants": var_chk["exact_text_overlap_variants"],
        "variant_nfkc_overlap_problems": var_chk["nfkc_overlap_problems"],
        "variant_nfkc_overlap_variants": var_chk["nfkc_overlap_variants"],
        "variant_overlap_paper_transfer_id": var_chk["overlap_with_paper_transfer_id"],
        "variant_nonoverlap_self_total": var_chk["nonoverlap_self_variants_total"],
        "variant_problems_with_nonoverlap_self": var_chk["problems_with_nonoverlap_self_variant"],
        "variant_overlaps": var_chk["overlaps"],
        "raw_contexts_checked": note_chk["raw_checked"],
        "raw_contexts_mismatches": note_chk["raw_mismatches"],
        "clean_contexts_checked": note_chk["clean_checked"],
        "clean_contexts_mismatches": note_chk["clean_mismatches"],
        "pa_contexts_checked": note_chk["pa_checked"],
        "pa_contexts_mismatches": note_chk["pa_mismatches"],
        "dialogue_calls": dlg_chk["calls"],
        "dialogue_t053_mismatches": dlg_chk["dialogue_t053_mismatches"],
        "dialogue_fallback_count": dlg_chk["dialogue_fallback_count"],
        "dialogue_fallback_rate": dlg_chk["dialogue_fallback_rate"],
        "contexts_planned": seed_chk["contexts_checked"],
        "attempts_planned": seed_chk["total_attempts_planned"],
        "self_seeds_unique": seed_chk["self_seeds_unique"],
        "author_seeds_unique": seed_chk["author_seeds_unique"],
        "seed_duplicates": seed_chk["seed_duplicates"],
        "two_line_seed_overlap": seed_chk["two_line_seed_overlap"],
    }
    core.assert_no_text_leak(lines)
    if var_chk["has_overlap"]:
        receipt("T069_STOP_VARIANT_OVERLAP", 2, calls=dlg_chk["calls"], failures=var_chk["overlaps"], **lines)
        return 2
    if note_chk["stop_mismatch"]:
        receipt("T069_STOP_RAW_CONTEXT_MISMATCH", 2, calls=dlg_chk["calls"], failures=note_chk["raw_mismatches"], **lines)
        return 2
    if dlg_chk["stop_mismatch"]:
        receipt("T069_STOP_DIALOGUE_CONTEXT_MISMATCH", 2, calls=dlg_chk["calls"], failures=dlg_chk["dialogue_t053_mismatches"], **lines)
        return 2
    if dlg_chk["stop_fallback"]:
        receipt("T069_STOP_DIALOGUE_FALLBACK", 2, calls=dlg_chk["calls"], failures=dlg_chk["dialogue_fallback_count"], **lines)
        return 2
    receipt("T069_CHECKS_OK", 0, calls=dlg_chk["calls"], failures=dlg_chk["dialogue_fallback_count"], **lines)
    return 0


def _phase_preflight(args: argparse.Namespace, paths: Mapping[str, Path]) -> int:
    ctx = load_inputs(args)
    from training.t063_example_homework.t063_core import assert_grader_packages

    try:
        dialogue_mod.assert_t053_builder_locked(args.t053_code_root)
    except Exception as exc:  # noqa: BLE001
        raise StageStop("T069_STOP_T053_BUILDER_HASH") from exc
    try:
        packages = assert_grader_packages()
    except Exception as exc:  # noqa: BLE001
        raise StageStop("T069_STOP_GRADER_PACKAGES") from exc
    if not args.teacher_model_dir:
        raise StageStop("T069_STOP_NO_TEACHER_TOKENIZER")
    _, count_tokens = _tokenizer(Path(args.teacher_model_dir))
    clean_res = run_clean_pairing(ctx, count_tokens=count_tokens)
    plan = build_context_plan(ctx, clean_res, smoke=False)
    n_contexts = sum(len(v) for v in plan.values())
    lines = _input_receipt(ctx)
    lines["included_problems"] = len(clean_res["included_sids"])
    lines["excluded_problems"] = len(clean_res["excluded_sids"])
    lines["contexts_total"] = n_contexts
    lines["grader_math_verify"] = packages.get("math-verify")
    lines["grader_latex2sympy2_extended"] = packages.get("latex2sympy2-extended")
    core.assert_no_text_leak(lines)
    receipt("T069_PREFLIGHT_OK", 0, calls=0, failures=0, **lines)
    return 0


def _client(url: str, api_key: str, timeout: float = 600.0) -> Any:
    import openai

    return openai.AsyncClient(base_url=url, api_key=api_key, timeout=timeout, max_retries=0)


def _split_urls(value: Optional[str]) -> list:
    if not value:
        return []
    return [u.strip() for u in str(value).split(",") if u.strip()]


async def _run_plan(
    *,
    args: argparse.Namespace,
    ctx: Mapping[str, Any],
    plan: Mapping[str, Any],
    sids: Sequence[str],
    student_urls: Sequence[str],
    judge_url: str,
    out_path: Path,
    count_tokens: Any,
) -> None:
    from training.t063_example_homework.t063_posttest import (
        build_author_variant,
        build_grader,
        build_simple_variants,
    )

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
        slot = ctx_spec.get("slot")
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
                arm,
                source_problem=str(prob["problem"]),
                note=note,
                dialogue_messages=None,
            )
            if ctx_spec.get("precomputed_tokens") is not None:
                visible_tokens = int(ctx_spec["precomputed_tokens"])
            else:
                visible_tokens = int(count_tokens(note)) if note else 0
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
            slot=slot,
            dialogue_idx=d_idx,
            source_answer=str(prob["answer"]),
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
        raise StageStop("T069_STOP_NO_STUDENT_OR_JUDGE")
    ctx = load_inputs(args)
    _, count_tokens = _tokenizer(Path(args.teacher_model_dir))
    clean_res = run_clean_pairing(ctx, count_tokens=count_tokens)
    write_json_0600(paths["clean_audit"], clean_res["summary"])
    plan = build_context_plan(ctx, clean_res, smoke=smoke)
    sids = select_smoke_sids(clean_res["included_sids"]) if smoke else list(clean_res["included_sids"])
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
            count_tokens=count_tokens,
        )
    )
    records = []
    if out_path.is_file():
        records = [
            json.loads(line)
            for line in out_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    stats.verify_recorded_seeds(records)
    stats.verify_recorded_budgets(records)
    tech = posttest.posttest_tech_failure_summary(records)
    lines = {
        "posttest_records": len(records),
        "posttest_student_calls": tech["student_calls"],
        "posttest_student_failed": tech["student_failed"],
        "posttest_grader_calls": tech["grader_calls"],
        "posttest_grader_tech_failed": tech["grader_tech_failed"],
        "posttest_failures": tech["failures"],
        "posttest_tech_fail_rate": tech["tech_fail_rate"],
        "posttest_grader_fail_rate": tech["grader_fail_rate"],
    }
    core.assert_no_text_leak(lines)
    if tech["stop_tech_failure"] or (smoke and tech["failures"] > 0):
        receipt(
            "T069_STAGE1_STOP_SMOKE" if smoke else "T069_STAGE1_STOP_POSTTEST_TECH",
            2,
            calls=tech["student_calls"],
            failures=tech["failures"],
            **lines,
        )
        return 2
    receipt(
        "T069_STAGE1_SMOKE_OK" if smoke else "T069_STAGE1_POSTTEST_OK",
        0,
        calls=tech["student_calls"],
        failures=tech["failures"],
        **lines,
    )
    return 0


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
        raise StageStop("T069_STAGE1_STOP_NO_POSTTEST_RECORDS")

    if paths["clean_audit"].is_file():
        clean_audit = json.loads(paths["clean_audit"].read_text(encoding="utf-8"))
        paired_slot_ids = clean_audit.get("paired_slot_ids_per_problem") or {}
        included_sids = sorted(paired_slot_ids.keys())
    else:
        _, count_tokens = _tokenizer(Path(args.teacher_model_dir))
        clean_res = run_clean_pairing(ctx, count_tokens=count_tokens)
        _check_clean_stops(clean_res)
        clean_audit = clean_res["summary"]
        write_json_0600(paths["clean_audit"], clean_audit)
        paired_slot_ids = clean_audit["paired_slot_ids_per_problem"]
        included_sids = list(clean_res["included_sids"])

    clean_stop = bool((clean_audit.get("stops") or {}).get("any_stop"))
    summary = stats.build_summary(
        records=records,
        included_sids=included_sids,
        paired_slot_ids_per_problem=paired_slot_ids,
        clean_audit=clean_audit,
        input_sha256=ctx["input_sha256"],
        stop_line_triggered=clean_stop,
        seed=int(args.seed),
        draws=int(args.bootstrap_draws),
    )
    write_json_0600(paths["summary"], summary)

    control_ok = bool(summary["positive_control"]["passed"])
    tech = summary["posttest_tech"]
    tech_ok = not bool(tech["stop_tech_failure"])
    main = summary["delta_clean"]
    t065_gate = summary["t065_gate"]
    t065_sg = summary["t065_selection_gain"]
    think_eff = summary["descriptives"]["thinking_effect_same_slot_raw_minus_clean"]

    lines = {
        "n_problems_included": summary["n_problems_included"],
        "paired_slots_total_scored": summary["paired_slots_total_scored"],
        "delta_clean_mean": main.get("mean"),
        "delta_clean_ci_lo": main.get("ci_lo"),
        "delta_clean_ci_hi": main.get("ci_hi"),
        "delta_clean_n": main.get("n_problems"),
        "positive_control_passed": control_ok,
        "verdict": summary["verdict"],
        "t065_gate_verdict": t065_gate.get("verdict"),
        "t065_gate_passed": t065_gate.get("passed"),
        "t065_clean_sel_gain_self": (t065_sg["per_line"]["self_built"]).get("mean"),
        "t065_clean_sel_gain_author": (t065_sg["per_line"]["author"]).get("mean"),
        "t065_clean_sel_gain_avg": t065_sg["two_line_mean"].get("mean"),
        "thinking_same_slot_self": think_eff["per_line"]["self_built"].get("mean"),
        "thinking_same_slot_author": think_eff["per_line"]["author"].get("mean"),
        "summary_written": paths["summary"].name,
    }
    core.assert_no_text_leak(lines)

    if not tech_ok:
        status = "T069_STAGE1_STOP_POSTTEST_TECH"
        rc = 2
    elif clean_stop:
        status = "T069_STAGE1_STOP_CLEAN_AUDIT"
        rc = 2
    elif not control_ok:
        status = "T069_STAGE1_STOP_POSITIVE_CONTROL"
        rc = 2
    else:
        status = "T069_STAGE1_DONE"
        rc = 0
    receipt(status, rc, calls=tech["student_calls"], failures=tech["failures"], **lines)
    return rc


# ── CLI ─────────────────────────────────────────────────────────────────────


def _dispatch(args: argparse.Namespace) -> int:
    paths = phase_paths(Path(args.run_dir), smoke_tag=args.smoke_tag or "")
    if args.phase == "inputs":
        return _phase_inputs(args)
    if args.phase == "clean_audit":
        return _phase_clean_audit(args, paths)
    if args.phase == "checks":
        return _phase_checks(args, paths)
    if args.phase == "preflight":
        return _phase_preflight(args, paths)
    if args.phase == "smoke":
        return _phase_pipeline(args, paths, smoke=True)
    if args.phase == "posttest":
        return _phase_pipeline(args, paths, smoke=False)
    if args.phase == "stats":
        return _phase_stats(args, paths)
    raise SystemExit(f"unknown phase {args.phase!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-069 stage-1 driver")
    ap.add_argument(
        "--phase",
        required=True,
        choices=("inputs", "clean_audit", "checks", "preflight", "smoke", "posttest", "stats"),
    )
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--t063-run-dir", required=True)
    ap.add_argument("--val-parquet", required=True)
    ap.add_argument("--ref-solutions-jsonl", required=True)
    ap.add_argument("--author-lookup-json", required=True)
    ap.add_argument("--t053-sft-transcript", required=True)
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
        receipt("T069_STOP_INPUT_PIN_MISSING", 2, calls=0, failures=0)
        return 2
    except core.InputHashMismatch:
        receipt("T069_STOP_INPUT_HASH_MISMATCH", 2, calls=0, failures=0)
        return 2
    except core.DialogueLayoutError:
        receipt("T069_STOP_DIALOGUE_LAYOUT", 2, calls=0, failures=0)
        return 2
    except core.VariantOverlapError:
        receipt("T069_STOP_VARIANT_OVERLAP", 2, calls=0, failures=0)
        return 2
    except core.SeedCollisionError:
        receipt("T069_STOP_SEED_COLLISION", 2, calls=0, failures=0)
        return 2
    except core.BudgetMismatchError:
        receipt("T069_STOP_BUDGET_MISMATCH", 2, calls=0, failures=0)
        return 2
    except FileNotFoundError:
        receipt("T069_STOP_INPUT_MISSING", 2, calls=0, failures=0)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
