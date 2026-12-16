"""T-065 Stage 1 driver: T-042 self-solve -> 8x explain -> k=8 posttest -> RFT-best & RFT-random LoRAs."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t063_example_homework.t063_core import (
    EXPECTED_EXPLAIN_PROMPT_SHA256,
    EXPLAIN_PROMPT_PATH,
    assert_grader_packages,
    load_explain_prompt,
)
from training.t063_example_homework.t063_explain import generate_explanations_for_problem
from training.t063_example_homework.t063_posttest import (
    build_author_variant,
    build_grader,
    build_simple_variants,
)
from training.t065_explainer_rl.t065_posttest import run_t065_posttest
from training.t065_explainer_rl.t065_core import (
    DEFAULT_SEED,
    MIN_VERIFIED_REF_SOLUTIONS,
    RFT_300_IDS_SHA256,
    STUDENT_K,
    T065_HYPERPARAMS,
    TEACHER_SAMPLES_RFT,
    ThinkingCapturingClient,
    assert_no_text_leak,
    assert_paths_safe,
    file_sha256,
    format_thinking_assistant_output,
    has_closed_thinking_block,
    read_jsonl,
    render_t053_sft_example,
    verify_input_hashes,
)
from training.t065_explainer_rl.t065_pool import (
    build_clean_pool_and_split,
    load_dev500_ids,
    load_t041_excluded,
)
from training.t065_explainer_rl.t065_reward import (
    compute_explanation_reward,
    select_rft_datasets,
)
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


def _write_jsonl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.chmod(path, 0o600)


def run_preflight(paths: Mapping[str, Path], *, check_packages: bool = True) -> dict[str, Any]:
    assert_paths_safe(paths.values())
    prompt_text = load_explain_prompt(EXPLAIN_PROMPT_PATH)
    prompt_sha = file_sha256(EXPLAIN_PROMPT_PATH)
    if prompt_sha != EXPECTED_EXPLAIN_PROMPT_SHA256:
        raise RuntimeError(f"explain prompt sha256 mismatch: {prompt_sha}")
    hashes = verify_input_hashes(paths)
    pkgs = assert_grader_packages() if check_packages else {}
    return {
        "prompt_len": len(prompt_text),
        "prompt_sha256": prompt_sha,
        "input_sha256": hashes,
        "grader_packages": pkgs,
        "hyperparams": {
            "lora_r": T065_HYPERPARAMS["lora_r"],
            "lora_alpha": T065_HYPERPARAMS["lora_alpha"],
            "lr": T065_HYPERPARAMS["lr"],
            "epochs": T065_HYPERPARAMS["epochs"],
            "student_k": T065_HYPERPARAMS["student_k"],
        },
    }


def build_dry_run_plan(
    *,
    base_dir: Path,
    run_dir: Path,
    smoke_problems: int,
) -> dict[str, Any]:
    """Return GPU allocation, servers, and T-053 training commands without starting anything."""
    py_exe = base_dir / "envs" / "pro5000-fast" / "bin" / "python"
    qwen4_py = base_dir / "envs" / "vllm-qwen4" / "bin" / "python"
    t053_train = base_dir / "code" / "t053_code_v5" / "training" / "cs_bsp_t053" / "sft_train_27b.py"
    work_dir = Path("/dev/shm/zhujie_a_group/t053_work/t065_explainer_rl_v1")
    return {
        "mode": "smoke" if smoke_problems > 0 else "full",
        "smoke_problems": int(smoke_problems),
        "gpu_allocation": {
            "sampling_phase": {
                "teacher_0": "0,1 (TP=2, Qwen3.6-27B)",
                "judge": "2,3 (TP=2, Qwen4-35B-A3B)" if smoke_problems > 0 else "4,5 (TP=2, Qwen4-35B-A3B)",
                "student_0": "4 (Llama-3.1-8B-Instruct)" if smoke_problems > 0 else "6 (Llama-3.1-8B-Instruct)",
                "student_1": "5 (Llama-3.1-8B-Instruct)" if smoke_problems > 0 else "7 (Llama-3.1-8B-Instruct)",
            },
            "training_phase": "0,1,2,3,4,5,6,7 (8-GPU FSDP after stopping all vLLM servers)",
        },
        "servers": [
            " ".join(build_vllm_server_cmd(py_exe=py_exe, model_dir=base_dir / "weights" / "Qwen3.6-27B", served_name="t065-teacher", port=8001, tp=2)),
            " ".join(build_vllm_server_cmd(py_exe=qwen4_py, model_dir=base_dir / "weights" / "Qwen4-35B-A3B", served_name="judge-local", port=8002, tp=2, max_num_seqs=256, reasoning_parser="qwen4", extra_args=("--trust-remote-code", "--language-model-only"))),
            " ".join(build_vllm_server_cmd(py_exe=py_exe, model_dir=base_dir / "weights" / "Meta-Llama-3.1-8B-Instruct", served_name="student-local", port=8003, tp=1)),
        ],
        "train_commands": [
            f"{py_exe} -B -m torch.distributed.run --nproc_per_node=8 {t053_train} --base-model {base_dir / 'weights' / 'Qwen3.6-27B'} --train-jsonl {run_dir / 'sft_data' / 'rft_best_t053.jsonl'} --val-jsonl {run_dir / 'sft_data' / 'rft_best_t053_val.jsonl'} --best-adapter-dir {work_dir / 'rft_best_adapter'} --epochs {T065_HYPERPARAMS['epochs']} --lr {T065_HYPERPARAMS['lr']} --lora-r {T065_HYPERPARAMS['lora_r']} --lora-alpha {T065_HYPERPARAMS['lora_alpha']}",
            f"{py_exe} -B -m torch.distributed.run --nproc_per_node=8 {t053_train} --base-model {base_dir / 'weights' / 'Qwen3.6-27B'} --train-jsonl {run_dir / 'sft_data' / 'rft_random_t053.jsonl'} --val-jsonl {run_dir / 'sft_data' / 'rft_random_t053_val.jsonl'} --best-adapter-dir {work_dir / 'rft_random_adapter'} --epochs {T065_HYPERPARAMS['epochs']} --lr {T065_HYPERPARAMS['lr']} --lora-r {T065_HYPERPARAMS['lora_r']} --lora-alpha {T065_HYPERPARAMS['lora_alpha']}",
        ],
    }


def _assert_or_init_run_meta(run_dir: Path, *, stage: str, budget_k: int, mode: str) -> None:
    meta_path = run_dir / "run_meta.json"
    expected = {
        "schema_version": "t065_v2_per_variant_k8",
        "stage": stage,
        "budget_k": int(budget_k),
        "mode": mode,
    }
    if meta_path.is_file():
        got = json.loads(meta_path.read_text(encoding="utf-8"))
        for k, v in expected.items():
            if got.get(k) != v:
                raise RuntimeError(
                    f"incompatible checkpoint cache in {run_dir}: {k}={got.get(k)!r} != {v!r}"
                )
        return
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_stage1_pipeline(
    *,
    problems: Sequence[Mapping[str, Any]],
    run_dir: Path,
    selfsolve_fn: Callable[[Sequence[Mapping[str, Any]], Path], Sequence[Mapping[str, Any]]],
    teacher_client: Any,
    student_client: Any,
    grader: Any,
    token_counter: Callable[[str], int],
    boxed_extract: Callable[[str], str],
    answer_check: Callable[[str, str], tuple[bool, list[str]]],
    train_fn: Callable[[str, Path, Path, Mapping[str, Any]], Mapping[str, Any]],
    smoke_mode: bool = False,
    min_verified: int = MIN_VERIFIED_REF_SOLUTIONS,
    seed: int = DEFAULT_SEED,
    teacher_model_name: str = T065_HYPERPARAMS["teacher_model"],
    student_model_name: str = "student-local",
    teacher_clients: Optional[Sequence[Any]] = None,
    explain_concurrency: int = 16,
    explain_time_gate_hours: float = 12.0,
    server_startup_sec: float = 0.0,
    on_explain_done: Optional[Callable[[], Optional[tuple[Any, Any]]]] = None,
) -> dict[str, Any]:
    """Execute resumable Stage 1 RFT pipeline; safe for fake clients in unit tests."""
    run_dir = Path(run_dir)
    assert_paths_safe([run_dir])
    _assert_or_init_run_meta(
        run_dir, stage="stage1", budget_k=STUDENT_K, mode=("smoke" if smoke_mode else "full")
    )
    timings: dict[str, float] = {"server_startup_sec": round(float(server_startup_sec), 3)}

    # Step 1: T-042 self-solve reference solutions
    t0 = time.time()
    ss_path = run_dir / "selfsolve" / "ref_solutions_300.jsonl"
    ss_rows = list(selfsolve_fn(problems, ss_path))
    verified = [r for r in ss_rows if bool(r.get("verified")) and str(r.get("ref_solution") or "").strip()]
    timings["selfsolve_sec"] = round(time.time() - t0, 3)
    if not smoke_mode and len(verified) < int(min_verified):
        raise RuntimeError(f"T065_STAGE1_STOP_REF_SOLVE_TOO_FEW: {len(verified)} < {min_verified}")
    prob_by_sid = {str(p["source_id"]): p for p in problems}

    # Step 2: 8x explanations per verified problem (multi-problem concurrent + resumable)
    t0 = time.time()
    exp_path = run_dir / "explanations" / "explanations_300.jsonl"
    existing_exp = {str(r["source_id"]): r for r in read_jsonl(exp_path)} if exp_path.is_file() else {}
    raw_teachers = list(teacher_clients) if teacher_clients else [teacher_client]
    cap_teachers = [ThinkingCapturingClient(c) for c in raw_teachers]
    pending_items = [vr for vr in verified if str(vr["source_id"]) not in existing_exp]

    async def _gen_all() -> None:
        if not pending_items:
            return
        sem = asyncio.Semaphore(max(1, int(explain_concurrency)))
        write_lock = asyncio.Lock()
        progress: dict[str, Any] = {"done": 0, "gate_checked": False}
        gen_t0 = time.monotonic()

        async def _gen_one(idx: int, vr: Mapping[str, Any]) -> None:
            sid = str(vr["source_id"])
            p = prob_by_sid[sid]
            forbidden = [str(v["problem"]) for v in (p.get("variants") or [])]
            if str(p.get("transfer_problem") or "").strip():
                forbidden.append(str(p["transfer_problem"]))
            cap_t = cap_teachers[idx % len(cap_teachers)]
            async with sem:
                rec = await generate_explanations_for_problem(
                    client=cap_t,
                    model=teacher_model_name,
                    source_id=sid,
                    source_problem=str(p["problem"]),
                    ref_solution=str(vr["ref_solution"]),
                    source_answer=str(p["answer"]),
                    count_tokens=token_counter,
                    boxed_extract=boxed_extract,
                    answer_check=answer_check,
                    forbidden_texts=forbidden,
                    explanations_per_problem=TEACHER_SAMPLES_RFT,
                )
            for slot in rec.get("slots") or []:
                if (slot.get("summary") or {}).get("valid") and slot.get("visible") is not None:
                    thk, clean_vis = cap_t.pop_thinking_and_visible(str(slot["visible"]))
                    slot["thinking"] = thk
                    slot["visible"] = clean_vis
                    slot["think_tokens"] = int(token_counter(thk)) if thk.strip() else 0
            rec["problem"] = str(p["problem"])
            rec["ref_solution"] = str(vr["ref_solution"])
            async with write_lock:
                _append_jsonl_0600(exp_path, rec)
                existing_exp[sid] = rec
                progress["done"] += 1
                if (
                    not smoke_mode
                    and not progress["gate_checked"]
                    and progress["done"] >= 24
                    and float(explain_time_gate_hours) > 0
                ):
                    progress["gate_checked"] = True
                    elapsed = time.monotonic() - gen_t0
                    projected_sec = elapsed * (len(pending_items) / float(progress["done"]))
                    limit_sec = float(explain_time_gate_hours) * 3600.0
                    if projected_sec > limit_sec:
                        receipt = {
                            "status": "T065_STAGE1_STOP_EXPLAIN_TIME_GATE",
                            "done_problems": progress["done"],
                            "pending_problems": len(pending_items),
                            "elapsed_sec": round(elapsed, 3),
                            "projected_sec": round(projected_sec, 3),
                            "limit_sec": round(limit_sec, 3),
                        }
                        (run_dir / "explain_time_gate_stop.json").write_text(
                            json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8",
                        )
                        raise RuntimeError(
                            f"T065_STAGE1_STOP_EXPLAIN_TIME_GATE: projected {projected_sec:.1f}s > {limit_sec:.1f}s"
                        )

        await asyncio.gather(*[_gen_one(i, vr) for i, vr in enumerate(pending_items)])

    asyncio.run(_gen_all())
    timings["explain_sec"] = round(time.time() - t0, 3)

    if on_explain_done is not None:
        t_swap = time.time()
        swapped = on_explain_done()
        timings["posttest_startup_sec"] = round(time.time() - t_swap, 3)
        if swapped is not None:
            student_client, grader = swapped

    # Step 3: k=8 posttest for each valid explanation & compute reward r (resumable)
    t0 = time.time()
    pt_path = run_dir / "posttest" / "posttest_300.jsonl"
    existing_pt = {
        (str(r["source_id"]), int(r["slot_idx"])): r
        for r in (read_jsonl(pt_path) if pt_path.is_file() else [])
    }

    async def _posttest_all() -> None:
        for vr in verified:
            sid = str(vr["source_id"])
            p = prob_by_sid[sid]
            exp_rec = existing_exp[sid]
            simple_vars = build_simple_variants(p)
            auth_entry = (
                {
                    "transfer_problem": p["transfer_problem"],
                    "transfer_answer": p["transfer_answer"],
                    "pre_solve_rate_transfer_problem": float(p.get("pre_solve_rate_transfer_problem") or 0.0),
                }
                if str(p.get("transfer_problem") or "").strip()
                else None
            )
            auth_var = build_author_variant(auth_entry) if auth_entry else None
            for idx, slot in enumerate(exp_rec.get("slots") or []):
                s_idx = int(slot.get("slot_idx", slot.get("slot", idx)))
                if (sid, s_idx) in existing_pt:
                    continue
                summary_slot = slot.get("summary") or {}
                is_valid = bool(summary_slot.get("valid", slot.get("valid")))
                if not is_valid:
                    row = {
                        "source_id": sid,
                        "slot_idx": s_idx,
                        "is_valid": False,
                        "reward": 0.0,
                        "student_calls": 0,
                        "failures": 0,
                    }
                else:
                    pt_res = await run_t065_posttest(
                        stage="stage1",
                        arm=f"RFT-slot-{s_idx}",
                        source_id=sid,
                        context_idx=s_idx,
                        source_problem=str(p["problem"]),
                        note=str(slot.get("visible") or ""),
                        simple_vars=simple_vars,
                        auth_var=auth_var,
                        student_client=student_client,
                        student_model=student_model_name,
                        grader=grader,
                        attempts_per_variant=STUDENT_K,
                    )
                    r_val = compute_explanation_reward(
                        is_valid=True,
                        self_outcomes=pt_res["self_outcomes"],
                        author_outcomes=(pt_res["author"]["outcomes"] if pt_res.get("author") else None),
                    )
                    row = {
                        "source_id": sid,
                        "slot_idx": s_idx,
                        "is_valid": True,
                        "reward": r_val,
                        "self_valid_counts": pt_res["self_valid_counts"],
                        "self_correct_counts": pt_res["self_correct_counts"],
                        "author_valid_count": (pt_res["author"]["valid_count"] if pt_res.get("author") else None),
                        "author_correct_count": (pt_res["author"]["correct_count"] if pt_res.get("author") else None),
                        "student_calls": int(pt_res.get("student_calls") or 0),
                        "failures": int(pt_res.get("student_failed") or 0) + int(pt_res.get("grader_tech_failed") or 0),
                    }
                _append_jsonl_0600(pt_path, row)
                existing_pt[(sid, s_idx)] = row

    asyncio.run(_posttest_all())
    timings["posttest_sec"] = round(time.time() - t0, 3)

    # Step 4: Build RFT-best and RFT-random datasets WITH thinking + visible
    rft_inputs: list[dict[str, Any]] = []
    valid_slots_total = 0
    total_slots = 0
    for vr in verified:
        sid = str(vr["source_id"])
        exp_rec = existing_exp[sid]
        slots_with_r = []
        for idx, slot in enumerate(exp_rec.get("slots") or []):
            total_slots += 1
            s_idx = int(slot.get("slot_idx", slot.get("slot", idx)))
            pt_row = existing_pt[(sid, s_idx)]
            if pt_row["is_valid"]:
                valid_slots_total += 1
            summary_slot = slot.get("summary") or {}
            chosen_idx = summary_slot.get("chosen_attempt_idx")
            attempts = slot.get("attempts") or []
            chosen = attempts[int(chosen_idx)] if (chosen_idx is not None and int(chosen_idx) < len(attempts)) else {}
            thinking = str(chosen.get("thinking") or slot.get("thinking") or "")
            visible = str(slot.get("visible") or chosen.get("visible") or "")
            full_output = format_thinking_assistant_output(thinking, visible)
            thk_tok = chosen.get("think_tokens")
            if not thk_tok and thinking.strip():
                thk_tok = int(token_counter(thinking))
            slots_with_r.append({
                "slot_idx": s_idx,
                "is_valid": bool(pt_row["is_valid"]),
                "reward": pt_row["reward"],
                "full_output": full_output,
                "thinking": thinking,
                "visible": visible,
                "visible_tokens": int(slot.get("visible_tokens") or chosen.get("visible_tokens") or 0),
                "think_tokens": int(thk_tok or 0),
            })
        rft_inputs.append({
            "source_id": sid,
            "problem": str(exp_rec["problem"]),
            "ref_solution": str(exp_rec["ref_solution"]),
            "slots": slots_with_r,
        })

    sel = select_rft_datasets(rft_inputs, seed=int(seed))
    sft_dir = run_dir / "sft_data"
    best_jsonl = sft_dir / "rft_best.jsonl"
    rand_jsonl = sft_dir / "rft_random.jsonl"

    from training.t063_example_homework.t063_core import build_teacher_messages

    def _to_sft_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            msgs = build_teacher_messages(str(r["problem"]), str(r["ref_solution"]))
            out.append({
                "source_id": str(r["source_id"]),
                "messages": msgs + [{"role": "assistant", "content": str(r["full_output"])}],
                "thinking": str(r.get("thinking") or ""),
                "visible": str(r.get("visible") or ""),
                "think_tokens": int(r.get("think_tokens") or 0),
                "visible_tokens": int(r.get("visible_tokens") or 0),
                "reward": float(r["reward"]),
            })
        return out

    best_sft = _to_sft_rows(sel["best_rows"])
    rand_sft = _to_sft_rows(sel["random_rows"])
    _write_jsonl_0600(best_jsonl, best_sft)
    _write_jsonl_0600(rand_jsonl, rand_sft)

    all_sft = best_sft + rand_sft
    closed_count = sum(1 for r in all_sft if has_closed_thinking_block(r["messages"][-1]["content"]))
    closed_ratio = (closed_count / len(all_sft)) if all_sft else 0.0
    think_toks = [int(r["think_tokens"]) for r in all_sft if int(r["think_tokens"]) > 0]
    think_med = float(statistics.median(think_toks)) if think_toks else 0.0

    # Step 5: Train both LoRA arms with identical hyperparams
    t0 = time.time()
    best_train = dict(train_fn("RFT-best", best_jsonl, run_dir / "lora_rft_best", T065_HYPERPARAMS))
    rand_train = dict(train_fn("RFT-random", rand_jsonl, run_dir / "lora_rft_random", T065_HYPERPARAMS))
    timings["train_sec"] = round(time.time() - t0, 3)

    pt_calls = sum(int(r.get("student_calls") or 0) for r in existing_pt.values())
    pt_failures = sum(int(r.get("failures") or 0) for r in existing_pt.values())
    if pt_calls > 0 and (pt_failures / pt_calls) > 0.01:
        raise RuntimeError(
            f"T065_STOP_TECH_FAILURE_RATE: {pt_failures}/{pt_calls} > 1%"
        )

    from training.t065_explainer_rl.t065_guardrail import (
        classify_explanation_variant_pair,
        compute_hit_rate_by_line,
        evaluate_stage1_warning,
        is_answer_equivalent,
        is_small_integer_answer,
    )

    best_slot_by_sid = {str(r["source_id"]): int(r["slot_idx"]) for r in sel["best_rows"]}
    best_pairs: list[dict[str, Any]] = []
    all_pairs: list[dict[str, Any]] = []
    small_int_variants = 0
    equiv_source_variants = 0
    for inp in rft_inputs:
        sid = str(inp["source_id"])
        if sid not in best_slot_by_sid:
            continue
        p = prob_by_sid[sid]
        src_ans = str(p.get("answer") or "")
        sb_answers = [str(v.get("answer") or "") for v in (p.get("variants") or [])]
        au_ans = str(p.get("transfer_answer") or "").strip()
        for va in sb_answers + ([au_ans] if au_ans else []):
            if is_small_integer_answer(va):
                small_int_variants += 1
            if is_answer_equivalent(va, src_ans) is True:
                equiv_source_variants += 1
        b_slot = best_slot_by_sid[sid]
        b_sb: list[str] = []
        b_au: list[str] = []
        a_sb: list[str] = []
        a_au: list[str] = []
        for sl in inp["slots"]:
            if not sl.get("is_valid"):
                continue
            vis = str(sl.get("visible") or "")
            is_best = int(sl["slot_idx"]) == b_slot
            for va in sb_answers:
                cat = str(classify_explanation_variant_pair(vis, va)["category"])
                a_sb.append(cat)
                if is_best:
                    b_sb.append(cat)
            if au_ans:
                cat = str(classify_explanation_variant_pair(vis, au_ans)["category"])
                a_au.append(cat)
                if is_best:
                    b_au.append(cat)
        best_pairs.append({"source_id": sid, "self_built": b_sb, "author": b_au})
        all_pairs.append({"source_id": sid, "self_built": a_sb, "author": a_au})
    best_rates = compute_hit_rate_by_line(best_pairs)
    all_rates = compute_hit_rate_by_line(all_pairs)
    stage1_warning = {
        **evaluate_stage1_warning(
            {"self_built": best_rates["self_built"]["hit_rate"], "author": best_rates["author"]["hit_rate"]},
            {"self_built": all_rates["self_built"]["hit_rate"], "author": all_rates["author"]["hit_rate"]},
        ),
        "best_counts": {"self_built": best_rates["self_built"]["counts"], "author": best_rates["author"]["counts"]},
        "all_valid_counts": {"self_built": all_rates["self_built"]["counts"], "author": all_rates["author"]["counts"]},
        "small_int_variants": small_int_variants,
        "equiv_to_source_answer_variants": equiv_source_variants,
    }

    summary = {
        "status": "T065_STAGE1_SMOKE_OK" if smoke_mode else "T065_STAGE1_DONE",
        "rc": 0,
        "verified_ref_solutions": len(verified),
        "input_problems": len(problems),
        "valid_slots": valid_slots_total,
        "total_slots": total_slots,
        "valid_rate": (valid_slots_total / total_slots) if total_slots else 0.0,
        "posttest_calls": pt_calls,
        "posttest_failures": pt_failures,
        "closed_think_count": closed_count,
        "closed_think_total": len(all_sft),
        "closed_think_ratio": closed_ratio,
        "think_tokens_median": think_med,
        "rft_selection": sel["counts"],
        "guardrail_stage1_warning": stage1_warning,
        "rft_best_train": best_train,
        "rft_random_train": rand_train,
        "timings_sec": timings,
    }
    assert_no_text_leak(summary)
    return summary


def _load_rft_300_problems(train_parquet: Path, val_parquet: Path, t041_matched: Path, dev500_ids_path: Path, *, limit: int = 0) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    def _read_ei(p: Path) -> list[dict[str, Any]]:
        col = pq.ParquetFile(str(p)).read(columns=["extra_info"]).column("extra_info").to_pylist()
        out = []
        for e in col:
            d = dict(e or {})
            if isinstance(d.get("variants"), str):
                d["variants"] = json.loads(d["variants"]) if d["variants"].strip() else []
            out.append(d)
        return out

    train_rows = _read_ei(train_parquet)
    val_rows = _read_ei(val_parquet)
    split = build_clean_pool_and_split(
        train_rows=train_rows,
        val_rows=val_rows,
        t041_ids=load_t041_excluded(t041_matched),
        dev500_ids=load_dev500_ids(dev500_ids_path),
        seed=DEFAULT_SEED,
    )
    if split["hashes"]["rft_300_ids_sha256"] != RFT_300_IDS_SHA256:
        raise RuntimeError("RFT 300 IDs sha256 mismatch")

    import hashlib, random
    pool_ids = sorted({str(r["source_id"]) for r in train_rows} - load_t041_excluded(t041_matched) - load_dev500_ids(dev500_ids_path))
    # Use exact split order via build_clean_pool_and_split? Re-run rng on clean pool:
    by_sid = {str(r["source_id"]): r for r in train_rows}
    from training.t065_explainer_rl.t065_pool import find_val_ngram_overlaps
    after_t041 = [(sid, str(by_sid[sid].get("problem") or "")) for sid in sorted(set(by_sid) - load_t041_excluded(t041_matched))]
    val_probs = [(str(r["source_id"]), str(r.get("problem") or "")) for r in val_rows]
    ngram = find_val_ngram_overlaps(after_t041, val_probs)
    clean_pool = sorted((set(by_sid) - load_t041_excluded(t041_matched) - ngram) - load_dev500_ids(dev500_ids_path))
    rng = random.Random(DEFAULT_SEED)
    rng.shuffle(clean_pool)
    rft_ids = sorted(clean_pool[:300])
    assert hashlib.sha256(("\n".join(rft_ids) + "\n").encode()).hexdigest() == RFT_300_IDS_SHA256
    probs = [by_sid[sid] for sid in rft_ids]
    return probs[:limit] if limit > 0 else probs


def build_selfsolve_bucket(
    problems: Sequence[Mapping[str, Any]],
    *,
    split: str = "rft_300",
) -> list[dict[str, str]]:
    """Build input items matching training.schema_grounded.self_solve_worker."""
    return [
        {
            "problem_id": str(p["source_id"]),
            "split": str(split),
            "source_problem": str(p["problem"]),
            "source_answer": str(p["answer"]),
        }
        for p in problems
    ]


def parse_selfsolve_shard_rows(shard_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert self_solve_worker shard records into T-065 ref_solutions rows (latest per problem_id)."""
    latest: dict[str, Mapping[str, Any]] = {}
    for r in shard_rows:
        pid = str(r.get("problem_id") or r.get("source_id") or "")
        if pid:
            latest[pid] = r
    out_rows: list[dict[str, Any]] = []
    for pid, r in latest.items():
        payload = r.get("_solution_payload") or {}
        ref_sol = str(payload.get("ground_truth_solution") or r.get("selected_solution") or r.get("solution") or "")
        out_rows.append(
            {
                "source_id": pid,
                "verified": bool(r.get("verified")),
                "ref_solution": ref_sol,
            }
        )
    return out_rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-065 Stage 1 RFT driver")
    ap.add_argument("--train-parquet", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, required=True)
    ap.add_argument("--t041-matched", type=Path, required=True)
    ap.add_argument("--dev500-ids", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--base-dir", type=Path, default=Path("/data/users/zhujie/bzhang/a_group_pro5000"))
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-package-check", action="store_true")
    ap.add_argument("--smoke-problems", type=int, default=3)
    args = ap.parse_args(argv)

    paths = {
        "train_parquet": args.train_parquet,
        "val_parquet": args.val_parquet,
        "t041_matched": args.t041_matched,
        "dev500_ids": args.dev500_ids,
    }
    try:
        info = run_preflight(paths, check_packages=not args.skip_package_check)
    except Exception as exc:
        print("status: T065_STAGE1_STOP_PREFLIGHT", flush=True)
        print("rc: 2", flush=True)
        print("calls: 0", flush=True)
        print("failures: 1", flush=True)
        print(f"error: {type(exc).__name__}: {exc}", flush=True)
        return 2

    assert_no_text_leak(info)
    if args.preflight_only:
        print("status: T065_STAGE1_PREFLIGHT_OK", flush=True)
        print("rc: 0", flush=True)
        print("calls: 0", flush=True)
        print("failures: 0", flush=True)
        print(json.dumps(info, sort_keys=True), flush=True)
        return 0

    if args.dry_run:
        plan = build_dry_run_plan(
            base_dir=args.base_dir,
            run_dir=args.run_dir,
            smoke_problems=int(args.smoke_problems),
        )
        print("status: T065_STAGE1_DRY_RUN_OK", flush=True)
        print("rc: 0", flush=True)
        print("calls: 0", flush=True)
        print("failures: 0", flush=True)
        print(json.dumps(plan, sort_keys=True), flush=True)
        return 0

    # Live execution on Pro 5000 (8 GPUs)
    import openai
    from transformers import AutoTokenizer
    from training.schema_grounded.self_solve_worker import run_4x_selfsolve_async
    from training.t063_example_homework.t063_explain import make_token_counter
    from training.t063_example_homework.t063_core import _default_answer_check, _default_boxed_extract

    base = Path(args.base_dir)
    py_exe = base / "envs" / "pro5000-fast" / "bin" / "python"
    qwen4_py = base / "envs" / "vllm-qwen4" / "bin" / "python"
    teacher_dir = base / "weights" / "Qwen3.6-27B"
    qwen4_dir = base / "weights" / "Qwen4-35B-A3B"
    student_dir = base / "weights" / "Meta-Llama-3.1-8B-Instruct"

    problems = _load_rft_300_problems(
        args.train_parquet, args.val_parquet, args.t041_matched, args.dev500_ids,
        limit=int(args.smoke_problems),
    )
    tok = AutoTokenizer.from_pretrained(str(teacher_dir), trust_remote_code=True)
    tok_counter = make_token_counter(str(teacher_dir))

    smoke_mode = int(args.smoke_problems) > 0
    logs_dir = args.run_dir / "logs"
    startup_t0 = time.time()
    if smoke_mode:
        teacher_specs = [("0,1", 8001, "teacher_0.log")]
        teacher_procs = [
            start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=teacher_dir, served_name="t065-teacher", port=port, tp=2), gpus=gpus, log_path=logs_dir / log_name)
            for gpus, port, log_name in teacher_specs
        ]
        posttest_procs = [
            start_vllm_server(build_vllm_server_cmd(py_exe=qwen4_py, model_dir=qwen4_dir, served_name="judge-local", port=8002, tp=2, max_num_seqs=256, reasoning_parser="qwen4", extra_args=("--trust-remote-code", "--language-model-only")), gpus="2,3", log_path=logs_dir / "judge.log", env_overrides={"VLLM_USE_FLASHINFER_SAMPLER": "0"}),
            start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=student_dir, served_name="student-local", port=8003, tp=1), gpus="4", log_path=logs_dir / "student_0.log"),
        ]
        procs = teacher_procs + posttest_procs
    else:
        teacher_specs = [("0,1", 8001, "teacher_0.log"), ("2,3", 8002, "teacher_1.log"), ("4,5", 8003, "teacher_2.log"), ("6,7", 8004, "teacher_3.log")]
        teacher_procs = [
            start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=teacher_dir, served_name="t065-teacher", port=port, tp=2), gpus=gpus, log_path=logs_dir / log_name)
            for gpus, port, log_name in teacher_specs
        ]
        posttest_procs = []
        procs = list(teacher_procs)
    try:
        wait_for_health([p for _, p, _ in teacher_specs] + ([8002, 8003] if smoke_mode else []), procs=procs)
        server_startup_sec = time.time() - startup_t0
        teacher_clis = [
            openai.AsyncClient(api_key="EMPTY", base_url=f"http://127.0.0.1:{port}/v1", timeout=1800.0, max_retries=0)
            for _, port, _ in teacher_specs
        ]
        student_cli = openai.AsyncClient(api_key="EMPTY", base_url="http://127.0.0.1:8003/v1", timeout=600.0, max_retries=0) if smoke_mode else None
        grader = build_grader(judge_api_base="http://127.0.0.1:8002/v1", api_key="EMPTY") if smoke_mode else None

        def _swap_to_posttest() -> Optional[tuple[Any, Any]]:
            if smoke_mode:
                return None
            stop_servers_and_wait_gpus(teacher_procs)
            jp = start_vllm_server(build_vllm_server_cmd(py_exe=qwen4_py, model_dir=qwen4_dir, served_name="judge-local", port=8012, tp=2, max_num_seqs=256, reasoning_parser="qwen4", extra_args=("--trust-remote-code", "--language-model-only")), gpus="4,5", log_path=logs_dir / "judge.log", env_overrides={"VLLM_USE_FLASHINFER_SAMPLER": "0"})
            sp = start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=student_dir, served_name="student-local", port=8013, tp=1), gpus="6", log_path=logs_dir / "student_0.log")
            posttest_procs.extend([jp, sp])
            procs.extend([jp, sp])
            wait_for_health([8012, 8013], procs=posttest_procs)
            return (
                openai.AsyncClient(api_key="EMPTY", base_url="http://127.0.0.1:8013/v1", timeout=600.0, max_retries=0),
                build_grader(judge_api_base="http://127.0.0.1:8012/v1", api_key="EMPTY"),
            )

        def _selfsolve(ps: Sequence[Mapping[str, Any]], out_path: Path) -> list[dict[str, Any]]:
            if out_path.is_file():
                return read_jsonl(out_path)
            ss_dir = out_path.parent
            ss_dir.mkdir(parents=True, exist_ok=True)
            bucket = build_selfsolve_bucket(ps, split="rft_300")
            n_ports = len(teacher_specs)
            buckets = [bucket[i::n_ports] for i in range(n_ports) if bucket[i::n_ports]]
            ports = [port for _, port, _ in teacher_specs][: len(buckets)]
            asyncio.run(run_4x_selfsolve_async(buckets=buckets, shard_dir=ss_dir / "shards", ports=ports, api_key="EMPTY", model_name="t065-teacher", tokenizer=tok))
            shard_rows = []
            for idx in range(len(buckets)):
                shard_rows.extend(read_jsonl(ss_dir / "shards" / f"selfsolve_shard_{idx}.jsonl"))
            out_rows = parse_selfsolve_shard_rows(shard_rows)
            _write_jsonl_0600(out_path, out_rows)
            return out_rows

        def _train_arm(arm_name: str, data_jsonl: Path, _out_dir: Path, hp: Mapping[str, Any]) -> dict[str, Any]:
            # Stop all vLLM servers and verify 8 GPUs released before first training arm
            stop_servers_and_wait_gpus(procs)
            rows = read_jsonl(data_jsonl)
            rendered = []
            for r in rows:
                pt, ct = render_t053_sft_example(tok, r["messages"][:-1], r["thinking"], r["visible"])
                rendered.append({"source_id": r["source_id"], "prompt_text": pt, "completion_text": ct})
            train_rendered = list(rendered)
            if smoke_mode and train_rendered:
                while len(train_rendered) < 8:
                    train_rendered.extend(rendered)
                train_rendered = train_rendered[: max(8, len(rendered))]
            t053_train_jsonl = data_jsonl.with_name(f"{data_jsonl.stem}_t053.jsonl")
            t053_val_jsonl = data_jsonl.with_name(f"{data_jsonl.stem}_t053_val.jsonl")
            _write_jsonl_0600(t053_train_jsonl, train_rendered)
            _write_jsonl_0600(t053_val_jsonl, train_rendered[:8] if smoke_mode else train_rendered[:1])
            work_tag = "smoke" if smoke_mode else "full"
            arm_slug = arm_name.lower().replace("-", "_")
            work_sub = Path(f"/dev/shm/zhujie_a_group/t053_work/t065_explainer_rl_v1/{work_tag}/{arm_slug}")
            adapter_dir = work_sub / "adapter"
            merged_dir = work_sub / "merged"
            history_path = args.run_dir / f"{arm_slug}_history.json"
            if (merged_dir / "config.json").is_file() and history_path.is_file():
                return {"arm": arm_name, "merged_ready": True, "train_rows": len(rendered)}
            adapter_dir.mkdir(parents=True, exist_ok=True)
            t053_train_py = base / "code" / "t053_code_v5" / "training" / "cs_bsp_t053" / "sft_train_27b.py"
            t053_smoke_py = base / "code" / "t053_code_v5" / "training" / "cs_bsp_t053" / "sft_smoke_27b.py"
            gbs = min(len(train_rendered), int(hp["global_batch_size"]))
            subprocess.run([
                str(py_exe), "-B", "-m", "torch.distributed.run", "--nproc_per_node=8",
                str(t053_train_py), "--base-model", str(teacher_dir),
                "--train-jsonl", str(t053_train_jsonl), "--val-jsonl", str(t053_val_jsonl),
                "--best-adapter-dir", str(adapter_dir),
                "--history-json", str(history_path),
                "--epochs", str(hp["epochs"]), "--lr", str(hp["lr"]), "--warmup-ratio", str(hp["warmup_ratio"]),
                "--global-batch-size", str(gbs),
                "--max-tokens-per-micro", str(hp["max_tokens_per_micro"]), "--max-micro-bs", str(hp["max_micro_bs"]),
                "--max-seq-len", str(hp["max_seq_len"]), "--lora-r", str(hp["lora_r"]), "--lora-alpha", str(hp["lora_alpha"]),
                "--seed", str(hp["seed"]),
            ], check=True)
            subprocess.run([
                str(py_exe), "-B", str(t053_smoke_py), "merge",
                "--base-model", str(teacher_dir), "--adapter-dir", str(adapter_dir), "--out-dir", str(merged_dir),
            ], check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            return {"arm": arm_name, "merged_ready": (merged_dir / "config.json").is_file(), "train_rows": len(rendered)}

        summary = run_stage1_pipeline(
            problems=problems,
            run_dir=args.run_dir,
            selfsolve_fn=_selfsolve,
            teacher_client=teacher_clis[0],
            teacher_clients=teacher_clis,
            student_client=student_cli,
            grader=grader,
            token_counter=tok_counter,
            boxed_extract=_default_boxed_extract,
            answer_check=lambda p, g: _default_answer_check(p, g, None),
            train_fn=_train_arm,
            smoke_mode=smoke_mode,
            teacher_model_name="t065-teacher",
            explain_concurrency=(3 if smoke_mode else 16),
            server_startup_sec=server_startup_sec,
            on_explain_done=(None if smoke_mode else _swap_to_posttest),
        )
        # Smoke: verify each merged LoRA can serve on vLLM and sample 1 explanation
        if smoke_mode and problems:
            ss_rows_all = read_jsonl(args.run_dir / "selfsolve" / "ref_solutions_300.jsonl")
            ss_verified = {str(r["source_id"]): str(r["ref_solution"]) for r in ss_rows_all if r.get("verified") and str(r.get("ref_solution") or "").strip()}
            p0 = next((p for p in problems if str(p["source_id"]) in ss_verified), problems[0])
            p0_ref = ss_verified.get(str(p0["source_id"]), str(ss_rows_all[0]["ref_solution"]) if ss_rows_all else "")
            lora_checks = {}
            for key, arm_slug, port in (("rft_best_train", "rft_best", 8011), ("rft_random_train", "rft_random", 8012)):
                m_dir = Path(f"/dev/shm/zhujie_a_group/t053_work/t065_explainer_rl_v1/smoke/{arm_slug}/merged")
                lp = [start_vllm_server(build_vllm_server_cmd(py_exe=py_exe, model_dir=m_dir, served_name=key, port=port, tp=2), gpus="0,1", log_path=logs_dir / f"{key}_vllm.log")]
                try:
                    wait_for_health([port], procs=lp)
                    cli = openai.AsyncClient(api_key="EMPTY", base_url=f"http://127.0.0.1:{port}/v1", timeout=600.0, max_retries=0)
                    cap_cli = ThinkingCapturingClient(cli)
                    rec = asyncio.run(generate_explanations_for_problem(
                        client=cap_cli, model=key, source_id=str(p0["source_id"]),
                        source_problem=str(p0["problem"]), ref_solution=p0_ref,
                        source_answer=str(p0["answer"]), count_tokens=tok_counter,
                        boxed_extract=_default_boxed_extract, answer_check=lambda p, g: _default_answer_check(p, g, None),
                        explanations_per_problem=1,
                    ))
                    sl = (rec.get("slots") or [{}])[0]
                    vis = str(sl.get("visible") or "")
                    thk, clean_vis = cap_cli.pop_thinking_and_visible(vis)
                    lora_checks[key] = {
                        "valid": bool((sl.get("summary") or {}).get("valid")),
                        "thinking_closed": bool(thk.strip() and clean_vis.strip()),
                    }
                finally:
                    stop_servers_and_wait_gpus(lp)
            summary["smoke_lora_samples"] = lora_checks
        (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"status: {summary['status']}", flush=True)
        print("rc: 0", flush=True)
        print(f"calls: {summary['posttest_calls']}", flush=True)
        print(f"failures: {summary['posttest_failures']}", flush=True)
        print(json.dumps(summary, sort_keys=True), flush=True)
        return 0
    finally:
        stop_servers_and_wait_gpus(procs)


if __name__ == "__main__":
    raise SystemExit(main())
