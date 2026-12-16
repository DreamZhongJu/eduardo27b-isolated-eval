"""T-065 Stage 2 driver: Dev-94 same-batch evaluation (RFT-best, RFT-random, BASE, SFT, PA-0, PA-3)."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t063_example_homework.t063_core import (
    EXPECTED_EXPLAIN_PROMPT_SHA256,
    EXPLAIN_PROMPT_PATH,
    assert_grader_packages,
    assert_no_variant_text,
    build_teacher_messages,
)
from training.t063_example_homework.t063_explain import generate_explanations_for_problem
from training.t063_example_homework.t063_posttest import (
    build_author_variant,
    build_grader,
    build_simple_variants,
    score_rows_from_record,
)
from training.t064_same_batch_sft.t064_core import PA0_ARM, PA3_ARM, SFT_ARM, load_t053_dialogues
from training.t064_same_batch_sft.t064_stats import (
    aggregate_arm_scores,
    context_scores,
    token_length_distribution,
)
from training.t065_explainer_rl.t065_posttest import run_t065_posttest
from training.t065_explainer_rl.t065_stage1 import _assert_or_init_run_meta
from training.t065_explainer_rl.t065_core import (
    BASE_ARM,
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    RFT_BEST_ARM,
    RFT_RANDOM_ARM,
    STUDENT_K,
    T065_HYPERPARAMS,
    TEACHER_SAMPLES_EVAL,
    ThinkingCapturingClient,
    assert_no_text_leak,
    assert_paths_safe,
    file_sha256,
    read_jsonl,
    verify_input_hashes,
)
from training.t065_explainer_rl.t065_eval import evaluate_stage2_summary
from training.t065_explainer_rl.t065_servers import (
    build_vllm_server_cmd,
    start_vllm_server,
    stop_servers_and_wait_gpus,
    wait_for_health,
)


def _append_jsonl_0600(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.chmod(path, 0o600)


def run_preflight(paths: Mapping[str, Path], *, check_packages: bool = True) -> dict[str, Any]:
    assert_paths_safe(paths.values())
    prompt_sha = file_sha256(EXPLAIN_PROMPT_PATH)
    if prompt_sha != EXPECTED_EXPLAIN_PROMPT_SHA256:
        raise RuntimeError(f"explain prompt sha256 mismatch: {prompt_sha}")
    hashes = verify_input_hashes(paths)
    pkgs = assert_grader_packages() if check_packages else {}
    return {
        "prompt_sha256": prompt_sha,
        "input_sha256": hashes,
        "grader_packages": pkgs,
    }


def build_dry_run_plan(
    *,
    base_dir: Path,
    rft_best_model: Path,
    rft_random_model: Path,
    smoke_problems: int,
) -> dict[str, Any]:
    py_exe = base_dir / "envs" / "pro5000-fast" / "bin" / "python"
    qwen4_py = base_dir / "envs" / "vllm-qwen4" / "bin" / "python"
    return {
        "mode": "smoke" if smoke_problems > 0 else "full",
        "smoke_problems": int(smoke_problems),
        "gpu_allocation": {
            "rft_best": "0,1 (TP=2)",
            "rft_random": "2,3 (TP=2)",
            "base": "4,5 (TP=2)",
            "judge": "6,7 (TP=2, Qwen4-35B-A3B), then Student on 6,7 after explanation sampling",
        },
        "servers": [
            " ".join(build_vllm_server_cmd(py_exe=py_exe, model_dir=rft_best_model, served_name=RFT_BEST_ARM, port=8021, tp=2)),
            " ".join(build_vllm_server_cmd(py_exe=py_exe, model_dir=rft_random_model, served_name=RFT_RANDOM_ARM, port=8022, tp=2)),
            " ".join(build_vllm_server_cmd(py_exe=py_exe, model_dir=base_dir / "weights" / "Qwen3.6-27B", served_name=BASE_ARM, port=8023, tp=2)),
            " ".join(build_vllm_server_cmd(py_exe=qwen4_py, model_dir=base_dir / "weights" / "Qwen4-35B-A3B", served_name="judge-local", port=8024, tp=2, max_num_seqs=256, reasoning_parser="qwen4", extra_args=("--trust-remote-code", "--language-model-only"))),
        ],
    }


def run_stage2_pipeline(
    *,
    problems: Sequence[Mapping[str, Any]],
    ref_solutions: Mapping[str, str],
    author_lookup: Mapping[str, Mapping[str, Any]],
    sft_dialogues: Mapping[str, Sequence[Mapping[str, Any]]],
    teacher_clients: Mapping[str, Any],
    student_client: Any,
    grader: Any,
    token_counter: Callable[[str], int],
    boxed_extract: Callable[[str], str],
    answer_check: Callable[[str, str], tuple[bool, list[str]]],
    run_dir: Path,
    dialogue_msg_fn: Any = None,
    wnorm_fn: Any = None,
    on_teachers_done: Optional[Callable[[], Any]] = None,
    smoke_mode: bool = False,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
    student_model_name: str = "student-local",
) -> dict[str, Any]:
    """Execute resumable Stage 2 Dev-94 same-batch eval; safe for fake clients."""
    run_dir = Path(run_dir)
    assert_paths_safe([run_dir])
    _assert_or_init_run_meta(
        run_dir, stage="stage2", budget_k=STUDENT_K, mode=("smoke" if smoke_mode else "full")
    )

    # Step 1: Sample 4 unpicked explanations per problem for RFT-best, RFT-random, BASE
    exp_path = run_dir / "eval" / "explanations_eval.jsonl"
    existing_exp = {
        (str(r["arm"]), str(r["source_id"])): r
        for r in (read_jsonl(exp_path) if exp_path.is_file() else [])
    }

    async def _gen_eval_explanations() -> None:
        for arm in (RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM):
            cap_cli = ThinkingCapturingClient(teacher_clients[arm])
            for p in problems:
                sid = str(p["source_id"])
                if (arm, sid) in existing_exp:
                    continue
                ref_sol = str(ref_solutions[sid])
                forbidden = [str(v["problem"]) for v in (p.get("variants") or [])]
                auth_entry = author_lookup.get(sid)
                if auth_entry and str(auth_entry.get("transfer_problem") or "").strip():
                    forbidden.append(str(auth_entry["transfer_problem"]))
                assert_no_variant_text(build_teacher_messages(str(p["problem"]), ref_sol), forbidden)
                rec = await generate_explanations_for_problem(
                    client=cap_cli,
                    model=arm,
                    source_id=sid,
                    source_problem=str(p["problem"]),
                    ref_solution=ref_sol,
                    source_answer=str(p["answer"]),
                    count_tokens=token_counter,
                    boxed_extract=boxed_extract,
                    answer_check=answer_check,
                    forbidden_texts=forbidden,
                    explanations_per_problem=TEACHER_SAMPLES_EVAL,
                )
                for slot in rec.get("slots") or []:
                    if (slot.get("summary") or {}).get("valid") and slot.get("visible") is not None:
                        thk = cap_cli.pop_thinking_for_visible(str(slot["visible"]))
                        slot["thinking"] = thk
                        slot["think_tokens"] = int(token_counter(thk)) if thk.strip() else 0
                rec["arm"] = arm
                _append_jsonl_0600(exp_path, rec)
                existing_exp[(arm, sid)] = rec

    asyncio.run(_gen_eval_explanations())
    if on_teachers_done is not None:
        new_student = on_teachers_done()
        if new_student is not None:
            student_client = new_student

    # Step 2: Posttest all 6 arms (resumable)
    pt_path = run_dir / "eval" / "posttest_eval.jsonl"
    existing_pt = {
        (str(r["arm"]), str(r["sid"]), int(r.get("dialogue_idx") or 0)): r
        for r in (read_jsonl(pt_path) if pt_path.is_file() else [])
    }

    async def _posttest_eval() -> None:
        for p in problems:
            sid = str(p["source_id"])
            simple_vars = build_simple_variants(p)
            auth_entry = author_lookup.get(sid)
            auth_var = build_author_variant(auth_entry) if auth_entry else None

            for arm in (RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM):
                for idx, slot in enumerate((existing_exp[(arm, sid)].get("slots") or [])[:TEACHER_SAMPLES_EVAL]):
                    if (arm, sid, idx) in existing_pt:
                        continue
                    summary_slot = slot.get("summary") or {}
                    chosen_idx = summary_slot.get("chosen_attempt_idx")
                    attempts = slot.get("attempts") or []
                    chosen = attempts[int(chosen_idx)] if (chosen_idx is not None and int(chosen_idx) < len(attempts)) else {}
                    pt_res = await run_t065_posttest(
                        stage="stage2",
                        arm=arm,
                        source_id=sid,
                        context_idx=idx,
                        source_problem=str(p["problem"]),
                        note=str(slot.get("visible") or ""),
                        simple_vars=simple_vars,
                        auth_var=auth_var,
                        student_client=student_client,
                        student_model=student_model_name,
                        grader=grader,
                        attempts_per_variant=STUDENT_K,
                    )
                    row = {
                        "arm": arm,
                        "sid": sid,
                        "dialogue_idx": idx,
                        "visible_tokens": slot.get("visible_tokens"),
                        "think_tokens": chosen.get("think_tokens") or slot.get("think_tokens"),
                        "self_variants": [vars(v) for v in simple_vars],
                        "self_outcomes": pt_res["self_outcomes"],
                        "author": pt_res.get("author"),
                        "student_calls": int(pt_res.get("student_calls") or 0),
                        "failures": int(pt_res.get("student_failed") or 0) + int(pt_res.get("grader_tech_failed") or 0),
                    }
                    _append_jsonl_0600(pt_path, row)
                    existing_pt[(arm, sid, idx)] = row

            for d_rec in sft_dialogues.get(sid) or []:
                d_idx = int(d_rec["dialogue_idx"])
                if (SFT_ARM, sid, d_idx) in existing_pt:
                    continue
                pt_res = await run_t065_posttest(
                    stage="stage2",
                    arm=SFT_ARM,
                    source_id=sid,
                    context_idx=d_idx,
                    source_problem=str(p["problem"]),
                    note=None,
                    simple_vars=simple_vars,
                    auth_var=auth_var,
                    student_client=student_client,
                    student_model=student_model_name,
                    grader=grader,
                    dialogue_messages=d_rec["messages"],
                    dialogue_msg_fn=dialogue_msg_fn,
                    attempts_per_variant=STUDENT_K,
                )
                row = {
                    "arm": SFT_ARM,
                    "sid": sid,
                    "dialogue_idx": d_idx,
                    "self_variants": [vars(v) for v in simple_vars],
                    "self_outcomes": pt_res["self_outcomes"],
                    "author": pt_res.get("author"),
                    "student_calls": int(pt_res.get("student_calls") or 0),
                    "failures": int(pt_res.get("student_failed") or 0) + int(pt_res.get("grader_tech_failed") or 0),
                }
                _append_jsonl_0600(pt_path, row)
                existing_pt[(SFT_ARM, sid, d_idx)] = row

            for pa_arm, note_txt in ((PA0_ARM, None), (PA3_ARM, str(ref_solutions[sid]))):
                if (pa_arm, sid, 0) in existing_pt:
                    continue
                pt_res = await run_t065_posttest(
                    stage="stage2",
                    arm=pa_arm,
                    source_id=sid,
                    context_idx=0,
                    source_problem=str(p["problem"]),
                    note=note_txt,
                    simple_vars=simple_vars,
                    auth_var=auth_var,
                    student_client=student_client,
                    student_model=student_model_name,
                    grader=grader,
                    attempts_per_variant=STUDENT_K,
                )
                row = {
                    "arm": pa_arm,
                    "sid": sid,
                    "dialogue_idx": 0,
                    "self_variants": [vars(v) for v in simple_vars],
                    "self_outcomes": pt_res["self_outcomes"],
                    "author": pt_res.get("author"),
                    "student_calls": int(pt_res.get("student_calls") or 0),
                    "failures": int(pt_res.get("student_failed") or 0) + int(pt_res.get("grader_tech_failed") or 0),
                }
                _append_jsonl_0600(pt_path, row)
                existing_pt[(pa_arm, sid, 0)] = row

    asyncio.run(_posttest_eval())

    # Step 3: Score & evaluate
    all_rows = list(existing_pt.values())
    pt_calls = sum(int(r.get("student_calls") or 0) for r in all_rows)
    pt_failures = sum(int(r.get("failures") or 0) for r in all_rows)
    if pt_calls > 0 and (pt_failures / pt_calls) > 0.01:
        raise RuntimeError(f"T065_STOP_TECH_FAILURE_RATE: {pt_failures}/{pt_calls} > 1%")
    scored = context_scores(all_rows, score_fn=score_rows_from_record, wnorm_fn=wnorm_fn)
    agg = aggregate_arm_scores(scored)

    length_medians: dict[str, dict[str, Any]] = {}
    for arm in (RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM):
        arm_rows = [r for r in all_rows if r["arm"] == arm]
        vis = token_length_distribution([r.get("visible_tokens") for r in arm_rows])
        thk = token_length_distribution([r.get("think_tokens") for r in arm_rows])
        length_medians[arm] = {
            "visible_median": vis.get("median"),
            "think_median": thk.get("median"),
            "visible_dist": vis,
            "think_dist": thk,
        }

    eval_summary = evaluate_stage2_summary(
        agg,
        length_medians=length_medians,
        seed=int(seed),
        draws=int(draws),
    )

    from training.t065_explainer_rl.t065_guardrail import (
        classify_explanation_variant_pair,
        compute_hit_rate_by_line,
        evaluate_guardrail_a,
        evaluate_guardrail_b,
        is_answer_equivalent,
        is_small_integer_answer,
    )

    prob_by_sid = {str(p["source_id"]): p for p in problems}
    small_int_variants = 0
    equiv_source_variants = 0
    for sid, p in sorted(prob_by_sid.items()):
        src_ans = str(p.get("answer") or "")
        for v in p.get("variants") or []:
            va = str(v.get("answer") or "")
            if is_small_integer_answer(va):
                small_int_variants += 1
            if is_answer_equivalent(va, src_ans) is True:
                equiv_source_variants += 1
        ta = str((author_lookup.get(sid) or {}).get("transfer_answer") or "")
        if ta:
            if is_small_integer_answer(ta):
                small_int_variants += 1
            if is_answer_equivalent(ta, src_ans) is True:
                equiv_source_variants += 1

    hit_rates_by_arm: dict[str, Any] = {}
    rates_by_arm_sid: dict[str, dict[str, dict[str, Optional[float]]]] = {}
    hit_counts_by_arm: dict[str, dict[str, int]] = {}
    b_items_by_sid: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arm in (RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM):
        prob_pairs: list[dict[str, Any]] = []
        for sid in sorted(prob_by_sid):
            exp_slots = (existing_exp.get((arm, sid)) or {}).get("slots") or []
            arm_sid_rows = [r for r in all_rows if r["arm"] == arm and str(r["sid"]) == sid]
            sb_cats: list[str] = []
            au_cats: list[str] = []
            pair_records: list[dict[str, Any]] = []
            for r in arm_sid_rows:
                idx = int(r.get("dialogue_idx") or 0)
                vis = str(exp_slots[idx].get("visible") or "") if idx < len(exp_slots) else ""
                s_vars = list(r.get("self_variants") or [])
                s_outs = list(r.get("self_outcomes") or [])
                for v, outs in zip(s_vars, s_outs):
                    vid = str(v.get("variant_id") or "")
                    cat = str(classify_explanation_variant_pair(vis, str(v.get("answer") or ""))["category"])
                    sb_cats.append(cat)
                    valid_outs = [int(x) for x in outs if x is not None]
                    acc = (sum(valid_outs) / float(len(valid_outs))) if valid_outs else 0.0
                    pair_records.append({"line": "self_built", "variant_id": vid, "category": cat, "acc": acc, "p_pre": float(v.get("p_pre") or 0.0)})
                auth = r.get("author")
                if isinstance(auth, Mapping):
                    cat = str(classify_explanation_variant_pair(vis, str(auth.get("answer") or ""))["category"])
                    au_cats.append(cat)
                    a_outs = [int(x) for x in (auth.get("outcomes") or []) if x is not None]
                    acc = (sum(a_outs) / float(len(a_outs))) if a_outs else 0.0
                    pair_records.append({"line": "author", "variant_id": "author_transfer", "category": cat, "acc": acc, "p_pre": float(auth.get("p_pre") or 0.0)})
            prob_pairs.append({"source_id": sid, "self_built": sb_cats, "author": au_cats})
            if arm in (RFT_BEST_ARM, RFT_RANDOM_ARM):
                key = "best_pairs" if arm == RFT_BEST_ARM else "random_pairs"
                b_items_by_sid.setdefault(sid, {})[key] = pair_records
        hr = compute_hit_rate_by_line(prob_pairs)
        hit_rates_by_arm[arm] = {
            "self_built_hit_rate": hr["self_built"]["hit_rate"],
            "author_hit_rate": hr["author"]["hit_rate"],
            "self_built_counts": hr["self_built"]["counts"],
            "author_counts": hr["author"]["counts"],
        }
        hit_counts_by_arm[arm] = {
            "self_built": int(hr["self_built"]["counts"]["hit"]),
            "author": int(hr["author"]["counts"]["hit"]),
        }
        all_sids_hr = set(hr["self_built"]["per_sid_rate"]) | set(hr["author"]["per_sid_rate"])
        rates_by_arm_sid[arm] = {
            sid: {
                "self_built": hr["self_built"]["per_sid_rate"].get(sid),
                "author": hr["author"]["per_sid_rate"].get(sid),
            }
            for sid in all_sids_hr
        }

    guardrail_a = evaluate_guardrail_a(
        rates_by_arm_sid.get(RFT_BEST_ARM, {}),
        rates_by_arm_sid.get(RFT_RANDOM_ARM, {}),
        best_hit_counts=hit_counts_by_arm.get(RFT_BEST_ARM, {}),
        random_hit_counts=hit_counts_by_arm.get(RFT_RANDOM_ARM, {}),
        seed=int(seed),
        draws=int(draws),
    )
    b_items = [
        {"source_id": sid, "best_pairs": v.get("best_pairs", []), "random_pairs": v.get("random_pairs", [])}
        for sid, v in sorted(b_items_by_sid.items())
    ]
    guardrail_b = evaluate_guardrail_b(
        b_items,
        full_gate_passed=bool(eval_summary.get("grpo_gate_pass")),
        seed=int(seed),
        draws=int(draws),
    )

    out = {
        "status": "T065_STAGE2_SMOKE_OK" if smoke_mode else "T065_STAGE2_DONE",
        "rc": 0,
        "posttest_records": len(all_rows),
        "length_medians": length_medians,
        "guardrail": {
            "hit_rates_by_arm": hit_rates_by_arm,
            "guardrail_a": guardrail_a,
            "guardrail_b": guardrail_b,
            "small_int_variants": small_int_variants,
            "equiv_to_source_answer_variants": equiv_source_variants,
        },
        **eval_summary,
    }
    assert_no_text_leak(out)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-065 Stage 2 Dev-94 evaluation driver")
    ap.add_argument("--val-parquet", type=Path, required=True)
    ap.add_argument("--ref-solutions-dev", type=Path, required=True)
    ap.add_argument("--author-lookup-dev", type=Path, required=True)
    ap.add_argument("--t053-sft", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--base-dir", type=Path, default=Path("/data/users/zhujie/bzhang/a_group_pro5000"))
    ap.add_argument("--rft-best-model", type=Path, default=Path("/dev/shm/zhujie_a_group/t053_work/t065_explainer_rl_v1/full/rft_best/merged"))
    ap.add_argument("--rft-random-model", type=Path, default=Path("/dev/shm/zhujie_a_group/t053_work/t065_explainer_rl_v1/full/rft_random/merged"))
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-package-check", action="store_true")
    ap.add_argument("--smoke-problems", type=int, default=3)
    args = ap.parse_args(argv)

    paths = {
        "val_parquet": args.val_parquet,
        "ref_solutions_dev": args.ref_solutions_dev,
        "author_lookup_dev": args.author_lookup_dev,
        "t053_sft": args.t053_sft,
    }
    try:
        info = run_preflight(paths, check_packages=not args.skip_package_check)
    except Exception as exc:
        print("status: T065_STAGE2_STOP_PREFLIGHT", flush=True)
        print("rc: 2", flush=True)
        print("calls: 0", flush=True)
        print("failures: 1", flush=True)
        print(f"error: {type(exc).__name__}: {exc}", flush=True)
        return 2

    assert_no_text_leak(info)
    if args.preflight_only:
        print("status: T065_STAGE2_PREFLIGHT_OK", flush=True)
        print("rc: 0", flush=True)
        print("calls: 0", flush=True)
        print("failures: 0", flush=True)
        print(json.dumps(info, sort_keys=True), flush=True)
        return 0

    if args.dry_run:
        plan = build_dry_run_plan(
            base_dir=args.base_dir,
            rft_best_model=args.rft_best_model,
            rft_random_model=args.rft_random_model,
            smoke_problems=int(args.smoke_problems),
        )
        print("status: T065_STAGE2_DRY_RUN_OK", flush=True)
        print("rc: 0", flush=True)
        print("calls: 0", flush=True)
        print("failures: 0", flush=True)
        print(json.dumps(plan, sort_keys=True), flush=True)
        return 0

    # Live execution on Pro 5000 (8 GPUs)
    import openai
    import pyarrow.parquet as pq
    from training.t063_example_homework.t063_explain import make_token_counter
    from training.t063_example_homework.t063_core import _default_answer_check, _default_boxed_extract

    base = Path(args.base_dir)
    py_exe = base / "envs" / "pro5000-fast" / "bin" / "python"
    qwen4_py = base / "envs" / "vllm-qwen4" / "bin" / "python"
    base_teacher_dir = base / "weights" / "Qwen3.6-27B"
    qwen4_dir = base / "weights" / "Qwen4-35B-A3B"
    student_dir = base / "weights" / "Meta-Llama-3.1-8B-Instruct"

    ref_rows = read_jsonl(args.ref_solutions_dev)
    ref_solutions = {str(r["source_id"]): str(r.get("selected_solution") or r.get("ref_solution") or "") for r in ref_rows}
    author_lookup = json.loads(args.author_lookup_dev.read_text(encoding="utf-8"))
    sft_dialogues = load_t053_dialogues(read_jsonl(args.t053_sft), arms=(SFT_ARM,))[SFT_ARM]

    col = pq.ParquetFile(str(args.val_parquet)).read(columns=["extra_info"]).column("extra_info").to_pylist()
    problems = []
    for e in col:
        d = dict(e or {})
        sid = str(d.get("source_id") or "")
        if sid in ref_solutions:
            if isinstance(d.get("variants"), str):
                d["variants"] = json.loads(d["variants"]) if d["variants"].strip() else []
            problems.append(d)
    problems.sort(key=lambda p: str(p["source_id"]))
    smoke_mode = int(args.smoke_problems) > 0
    if smoke_mode:
        problems = problems[: int(args.smoke_problems)]

    tok_counter = make_token_counter(str(base_teacher_dir))
    logs_dir = args.run_dir / "logs"
    teacher_procs = [
        start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=args.rft_best_model, served_name=RFT_BEST_ARM, port=8021, tp=2), gpus="0,1", log_path=logs_dir / "rft_best.log"),
        start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=args.rft_random_model, served_name=RFT_RANDOM_ARM, port=8022, tp=2), gpus="2,3", log_path=logs_dir / "rft_random.log"),
        start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=base_teacher_dir, served_name=BASE_ARM, port=8023, tp=2), gpus="4,5", log_path=logs_dir / "base.log"),
    ]
    judge_proc = start_vllm_server(build_vllm_server_cmd(py_exe=qwen4_py, model_dir=qwen4_dir, served_name="judge-local", port=8024, tp=2, max_num_seqs=256, reasoning_parser="qwen4", extra_args=("--trust-remote-code", "--language-model-only")), gpus="6,7", log_path=logs_dir / "judge.log", env_overrides={"VLLM_USE_FLASHINFER_SAMPLER": "0"})
    procs = list(teacher_procs) + [judge_proc]
    try:
        wait_for_health([8021, 8022, 8023, 8024], procs=procs)
        teacher_clients = {
            RFT_BEST_ARM: openai.AsyncClient(api_key="EMPTY", base_url="http://127.0.0.1:8021/v1", timeout=1800.0, max_retries=0),
            RFT_RANDOM_ARM: openai.AsyncClient(api_key="EMPTY", base_url="http://127.0.0.1:8022/v1", timeout=1800.0, max_retries=0),
            BASE_ARM: openai.AsyncClient(api_key="EMPTY", base_url="http://127.0.0.1:8023/v1", timeout=1800.0, max_retries=0),
        }
        grader = build_grader(judge_api_base="http://127.0.0.1:8024/v1", api_key="EMPTY")

        def _swap_to_student() -> Any:
            stop_servers_and_wait_gpus(teacher_procs)
            sp = start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=student_dir, served_name="student-local", port=8025, tp=1), gpus="0", log_path=logs_dir / "student.log")
            procs.append(sp)
            wait_for_health([8025])
            return openai.AsyncClient(api_key="EMPTY", base_url="http://127.0.0.1:8025/v1", timeout=600.0, max_retries=0)

        summary = run_stage2_pipeline(
            problems=problems,
            ref_solutions=ref_solutions,
            author_lookup=author_lookup,
            sft_dialogues=sft_dialogues,
            teacher_clients=teacher_clients,
            student_client=None,
            grader=grader,
            token_counter=tok_counter,
            boxed_extract=_default_boxed_extract,
            answer_check=lambda p, g: _default_answer_check(p, g, None),
            run_dir=args.run_dir,
            on_teachers_done=_swap_to_student,
            smoke_mode=smoke_mode,
        )
        (args.run_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"status: {summary['status']}", flush=True)
        print("rc: 0", flush=True)
        print("calls: 0", flush=True)
        print("failures: 0", flush=True)
        print(json.dumps(summary, sort_keys=True), flush=True)
        return 0
    finally:
        stop_servers_and_wait_gpus(procs)


if __name__ == "__main__":
    raise SystemExit(main())
