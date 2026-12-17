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
    STAGE1_JUDGE_MAX_NUM_SEQS,
    STAGE2_JUDGE_SPEC,
    STAGE2_POSTTEST_STUDENT_SPECS,
    STAGE2_TEACHER_SPECS,
    STUDENT_MAX_NUM_SEQS,
    RoundRobinChatClient,
    build_vllm_server_cmd,
    make_async_openai_client,
    stage2_gpu_allocation,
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
    teacher_models = {
        RFT_BEST_ARM: rft_best_model,
        RFT_RANDOM_ARM: rft_random_model,
        BASE_ARM: base_dir / "weights" / "Qwen3.6-27B",
    }
    servers = [
        " ".join(build_vllm_server_cmd(py_exe=py_exe, model_dir=teacher_models[arm], served_name=arm, port=port, tp=2))
        for arm, (_, port, _) in zip((RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM), STAGE2_TEACHER_SPECS)
    ] + [
        " ".join(build_vllm_server_cmd(py_exe=qwen4_py, model_dir=base_dir / "weights" / "Qwen4-35B-A3B", served_name="judge-local", port=STAGE2_JUDGE_SPEC[1], tp=2, max_num_seqs=STAGE1_JUDGE_MAX_NUM_SEQS, reasoning_parser="qwen4", extra_args=("--trust-remote-code", "--language-model-only"))),
    ] + [
        " ".join(build_vllm_server_cmd(py_exe=py_exe, model_dir=base_dir / "weights" / "Meta-Llama-3.1-8B-Instruct", served_name="student-local", port=port, tp=1, max_num_seqs=STUDENT_MAX_NUM_SEQS))
        for _, port, _ in STAGE2_POSTTEST_STUDENT_SPECS
    ]
    return {
        "mode": "smoke" if smoke_problems > 0 else "full",
        "smoke_problems": int(smoke_problems),
        "gpu_allocation": stage2_gpu_allocation(),
        "servers": servers,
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
    explain_concurrency_per_arm: int = 4,
    posttest_concurrency: int = 24,
    student_concurrency: int = 384,
) -> dict[str, Any]:
    """Execute resumable Stage 2 Dev-94 same-batch eval (concurrent across arms & contexts)."""
    run_dir = Path(run_dir)
    assert_paths_safe([run_dir])
    _assert_or_init_run_meta(
        run_dir,
        stage="stage2",
        budget_k=STUDENT_K,
        mode=("smoke" if smoke_mode else "full"),
        gpu_allocation=stage2_gpu_allocation(),
    )

    # Step 1: Sample 4 unpicked explanations per problem across 3 teacher arms in parallel
    exp_path = run_dir / "eval" / "explanations_eval.jsonl"
    existing_exp = {
        (str(r["arm"]), str(r["source_id"])): r
        for r in (read_jsonl(exp_path) if exp_path.is_file() else [])
    }

    async def _gen_eval_explanations() -> None:
        exp_write_lock = asyncio.Lock()

        async def _run_arm(arm: str) -> None:
            pending_ps = [p for p in problems if (arm, str(p["source_id"])) not in existing_exp]
            if not pending_ps:
                return
            cap_cli = ThinkingCapturingClient(teacher_clients[arm])
            arm_sem = asyncio.Semaphore(max(1, int(explain_concurrency_per_arm)))

            async def _one_prob(p: Mapping[str, Any]) -> None:
                sid = str(p["source_id"])
                ref_sol = str(ref_solutions[sid])
                forbidden = [str(v["problem"]) for v in (p.get("variants") or [])]
                auth_entry = author_lookup.get(sid)
                if auth_entry and str(auth_entry.get("transfer_problem") or "").strip():
                    forbidden.append(str(auth_entry["transfer_problem"]))
                assert_no_variant_text(build_teacher_messages(str(p["problem"]), ref_sol), forbidden)
                async with arm_sem:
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
                        thk, clean_vis = cap_cli.pop_thinking_and_visible(str(slot["visible"]))
                        slot["thinking"] = thk
                        slot["visible"] = clean_vis
                        slot["think_tokens"] = int(token_counter(thk)) if thk.strip() else 0
                rec["arm"] = arm
                async with exp_write_lock:
                    _append_jsonl_0600(exp_path, rec)
                    existing_exp[(arm, sid)] = rec

            await asyncio.gather(*[_one_prob(p) for p in pending_ps])

        await asyncio.gather(*[_run_arm(arm) for arm in (RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM)])

    asyncio.run(_gen_eval_explanations())
    if on_teachers_done is not None:
        new_student = on_teachers_done()
        if new_student is not None:
            student_client = new_student

    # Step 2: Posttest all 6 arms concurrently (resumable, keyed by (arm, sid, dialogue_idx))
    pt_path = run_dir / "eval" / "posttest_eval.jsonl"
    existing_pt = {
        (str(r["arm"]), str(r["sid"]), int(r.get("dialogue_idx") or 0)): r
        for r in (read_jsonl(pt_path) if pt_path.is_file() else [])
    }

    async def _posttest_eval() -> None:
        ctx_sem = asyncio.Semaphore(max(1, int(posttest_concurrency)))
        student_sem = asyncio.Semaphore(max(1, int(student_concurrency)))
        write_lock = asyncio.Lock()
        tasks: list[dict[str, Any]] = []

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
                    tasks.append({
                        "arm": arm,
                        "sid": sid,
                        "idx": idx,
                        "source_problem": str(p["problem"]),
                        "note": str(slot.get("visible") or ""),
                        "dialogue_messages": None,
                        "simple_vars": simple_vars,
                        "auth_var": auth_var,
                        "extra": {
                            "visible_tokens": slot.get("visible_tokens"),
                            "think_tokens": chosen.get("think_tokens") or slot.get("think_tokens"),
                        },
                    })

            for d_rec in sft_dialogues.get(sid) or []:
                d_idx = int(d_rec["dialogue_idx"])
                if (SFT_ARM, sid, d_idx) in existing_pt:
                    continue
                tasks.append({
                    "arm": SFT_ARM,
                    "sid": sid,
                    "idx": d_idx,
                    "source_problem": str(p["problem"]),
                    "note": None,
                    "dialogue_messages": d_rec["messages"],
                    "simple_vars": simple_vars,
                    "auth_var": auth_var,
                    "extra": {},
                })

            for pa_arm, note_txt in ((PA0_ARM, None), (PA3_ARM, str(ref_solutions[sid]))):
                if (pa_arm, sid, 0) in existing_pt:
                    continue
                tasks.append({
                    "arm": pa_arm,
                    "sid": sid,
                    "idx": 0,
                    "source_problem": str(p["problem"]),
                    "note": note_txt,
                    "dialogue_messages": None,
                    "simple_vars": simple_vars,
                    "auth_var": auth_var,
                    "extra": {},
                })

        async def _run_ctx(t: Mapping[str, Any]) -> None:
            async with ctx_sem:
                pt_res = await run_t065_posttest(
                    stage="stage2",
                    arm=t["arm"],
                    source_id=t["sid"],
                    context_idx=t["idx"],
                    source_problem=t["source_problem"],
                    note=t["note"],
                    simple_vars=t["simple_vars"],
                    auth_var=t["auth_var"],
                    student_client=student_client,
                    student_model=student_model_name,
                    grader=grader,
                    dialogue_messages=t["dialogue_messages"],
                    dialogue_msg_fn=dialogue_msg_fn,
                    attempts_per_variant=STUDENT_K,
                    student_semaphore=student_sem,
                )
            row = {
                "arm": t["arm"],
                "sid": t["sid"],
                "dialogue_idx": t["idx"],
                **t["extra"],
                "self_variants": [vars(v) for v in t["simple_vars"]],
                "self_outcomes": pt_res["self_outcomes"],
                "author": pt_res.get("author"),
                "student_calls": int(pt_res.get("student_calls") or 0),
                "failures": int(pt_res.get("student_failed") or 0) + int(pt_res.get("grader_tech_failed") or 0),
            }
            async with write_lock:
                _append_jsonl_0600(pt_path, row)
                existing_pt[(t["arm"], t["sid"], t["idx"])] = row

        if tasks:
            await asyncio.gather(*[_run_ctx(t) for t in tasks])

    asyncio.run(_posttest_eval())

    # Step 3: Score & evaluate (sorted deterministically so write order does not matter)
    all_rows = sorted(
        existing_pt.values(),
        key=lambda r: (str(r["arm"]), str(r["sid"]), int(r.get("dialogue_idx") or 0)),
    )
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

    from training.t065_explainer_rl.t065_guardrail import evaluate_stage2_guardrails

    guardrail_res = evaluate_stage2_guardrails(
        problems,
        author_lookup,
        all_rows,
        existing_exp,
        full_gate_passed=bool(eval_summary.get("grpo_gate_pass")),
        arms=(RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM),
        rft_best_arm=RFT_BEST_ARM,
        rft_random_arm=RFT_RANDOM_ARM,
        seed=int(seed),
        draws=int(draws),
    )

    out = {
        "status": "T065_STAGE2_SMOKE_OK" if smoke_mode else "T065_STAGE2_DONE",
        "rc": 0,
        "posttest_records": len(all_rows),
        "length_medians": length_medians,
        "guardrail": guardrail_res,
        "guardrail_pause_for_review": bool(guardrail_res["pause_for_review"]),
        "guardrail_version_disagreement": bool(guardrail_res["version_disagreement"]),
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
    ap.add_argument("--explain-concurrency-per-arm", type=int, default=4)
    ap.add_argument("--posttest-concurrency", type=int, default=24)
    ap.add_argument("--student-concurrency", type=int, default=384)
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

    # Skip launching teacher servers if explanations_eval.jsonl already covers all arms x problems
    exp_path = args.run_dir / "eval" / "explanations_eval.jsonl"
    existing_exp_keys = {
        (str(r["arm"]), str(r["source_id"]))
        for r in (read_jsonl(exp_path) if exp_path.is_file() else [])
    }
    needed_exp_keys = {
        (arm, str(p["source_id"]))
        for arm in (RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM)
        for p in problems
    }
    teachers_needed = not needed_exp_keys.issubset(existing_exp_keys)

    def _build_student_pool(specs: Sequence[tuple[str, int, str]]) -> RoundRobinChatClient:
        clis = [make_async_openai_client(f"http://127.0.0.1:{port}/v1", timeout=600.0, max_connections=128) for _, port, _ in specs]
        return RoundRobinChatClient(clis)

    jgpus, jport, jlog = STAGE2_JUDGE_SPEC
    judge_proc = start_vllm_server(build_vllm_server_cmd(py_exe=qwen4_py, model_dir=qwen4_dir, served_name="judge-local", port=jport, tp=2, max_num_seqs=STAGE1_JUDGE_MAX_NUM_SEQS, reasoning_parser="qwen4", extra_args=("--trust-remote-code", "--language-model-only")), gpus=jgpus, log_path=logs_dir / jlog, env_overrides={"VLLM_USE_FLASHINFER_SAMPLER": "0"})
    teacher_model_dirs = (args.rft_best_model, args.rft_random_model, base_teacher_dir)
    if teachers_needed:
        teacher_procs = [
            start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=mdir, served_name=arm, port=port, tp=2), gpus=gpus, log_path=logs_dir / log_name)
            for arm, mdir, (gpus, port, log_name) in zip((RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM), teacher_model_dirs, STAGE2_TEACHER_SPECS)
        ]
        student_procs_init: list[Any] = []
        procs = list(teacher_procs) + [judge_proc]
        wait_ports = [port for _, port, _ in STAGE2_TEACHER_SPECS] + [jport]
    else:
        teacher_procs = []
        student_procs_init = [
            start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=student_dir, served_name="student-local", port=port, tp=1, max_num_seqs=STUDENT_MAX_NUM_SEQS), gpus=gpus, log_path=logs_dir / log_name)
            for gpus, port, log_name in STAGE2_POSTTEST_STUDENT_SPECS
        ]
        procs = [judge_proc, *student_procs_init]
        wait_ports = [jport, *[port for _, port, _ in STAGE2_POSTTEST_STUDENT_SPECS]]
    try:
        wait_for_health(wait_ports, procs=procs)
        teacher_clients = {
            arm: make_async_openai_client(f"http://127.0.0.1:{port}/v1", timeout=1800.0, max_connections=64)
            for arm, (_, port, _) in zip((RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM), STAGE2_TEACHER_SPECS)
        } if teachers_needed else {}
        student_cli_init: Any = None if teachers_needed else _build_student_pool(STAGE2_POSTTEST_STUDENT_SPECS)
        grader = build_grader(judge_api_base=f"http://127.0.0.1:{jport}/v1", api_key="EMPTY", max_window=256)

        def _swap_to_student() -> Any:
            if not teachers_needed:
                return None
            stop_servers_and_wait_gpus(teacher_procs)
            stu_specs = list(STAGE2_POSTTEST_STUDENT_SPECS)
            sps = [
                start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=student_dir, served_name="student-local", port=port, tp=1, max_num_seqs=STUDENT_MAX_NUM_SEQS), gpus=gpus, log_path=logs_dir / log_name)
                for gpus, port, log_name in stu_specs
            ]
            procs.extend(sps)
            wait_for_health([port for _, port, _ in stu_specs], procs=sps)
            return _build_student_pool(stu_specs)

        summary = run_stage2_pipeline(
            problems=problems,
            ref_solutions=ref_solutions,
            author_lookup=author_lookup,
            sft_dialogues=sft_dialogues,
            teacher_clients=teacher_clients,
            student_client=student_cli_init,
            grader=grader,
            token_counter=tok_counter,
            boxed_extract=_default_boxed_extract,
            answer_check=lambda p, g: _default_answer_check(p, g, None),
            run_dir=args.run_dir,
            on_teachers_done=(_swap_to_student if teachers_needed else None),
            smoke_mode=smoke_mode,
            explain_concurrency_per_arm=int(args.explain_concurrency_per_arm),
            posttest_concurrency=int(args.posttest_concurrency),
            student_concurrency=int(args.student_concurrency),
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
