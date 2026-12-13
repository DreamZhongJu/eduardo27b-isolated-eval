"""T-065 Stage 1 driver: T-042 self-solve -> 8x explain -> k=8 posttest -> RFT-best & RFT-random LoRAs.

Every phase is resumable via 0600 JSONL checkpoints under ``run_dir``.
Model/vLLM/trainer backends are injectable so unit tests run with fake clients
without starting any model server.
"""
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
    load_explain_prompt,
)
from training.t063_example_homework.t063_explain import (
    generate_explanations_for_problem,
)
from training.t063_example_homework.t063_posttest import (
    build_author_variant,
    build_simple_variants,
    run_posttest_seeded,
)
from training.t065_explainer_rl.t065_core import (
    DEFAULT_SEED,
    MIN_VERIFIED_REF_SOLUTIONS,
    STUDENT_K,
    T065_HYPERPARAMS,
    TEACHER_SAMPLES_RFT,
    assert_no_text_leak,
    assert_paths_safe,
    file_sha256,
    read_jsonl,
    verify_input_hashes,
)
from training.t065_explainer_rl.t065_reward import (
    compute_explanation_reward,
    select_rft_datasets,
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
) -> dict[str, Any]:
    """Execute resumable Stage 1 RFT pipeline; safe for fake clients in unit tests."""
    run_dir = Path(run_dir)
    assert_paths_safe([run_dir])

    # Step 1: T-042 self-solve reference solutions
    ss_path = run_dir / "selfsolve" / "ref_solutions_300.jsonl"
    ss_rows = list(selfsolve_fn(problems, ss_path))
    verified = [r for r in ss_rows if bool(r.get("verified")) and str(r.get("ref_solution") or "").strip()]
    if not smoke_mode and len(verified) < int(min_verified):
        raise RuntimeError(f"T065_STAGE1_STOP_REF_SOLVE_TOO_FEW: {len(verified)} < {min_verified}")
    prob_by_sid = {str(p["source_id"]): p for p in problems}

    # Step 2: 8x explanations per verified problem (resumable)
    exp_path = run_dir / "explanations" / "explanations_300.jsonl"
    existing_exp = {str(r["source_id"]): r for r in read_jsonl(exp_path)} if exp_path.is_file() else {}

    async def _gen_all() -> None:
        for vr in verified:
            sid = str(vr["source_id"])
            if sid in existing_exp:
                continue
            p = prob_by_sid[sid]
            forbidden = [str(v["problem"]) for v in (p.get("variants") or [])]
            if str(p.get("transfer_problem") or "").strip():
                forbidden.append(str(p["transfer_problem"]))
            rec = await generate_explanations_for_problem(
                client=teacher_client,
                model=T065_HYPERPARAMS["teacher_model"],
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
            rec["problem"] = str(p["problem"])
            rec["ref_solution"] = str(vr["ref_solution"])
            _append_jsonl_0600(exp_path, rec)
            existing_exp[sid] = rec

    asyncio.run(_gen_all())

    # Step 3: k=8 posttest for each valid explanation & compute reward r (resumable)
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
                    pt_res = await run_posttest_seeded(
                        student_client=student_client,
                        grader=grader,
                        source_problem=str(p["problem"]),
                        note=str(slot.get("visible") or ""),
                        simple_vars=simple_vars,
                        auth_var=auth_var,
                        total_attempts=STUDENT_K,
                        arm=f"RFT-slot-{s_idx}",
                        sid=sid,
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
                        "student_calls": int(pt_res.get("student_calls") or 0),
                        "failures": int(pt_res.get("student_failed") or 0) + int(pt_res.get("grader_tech_failed") or 0),
                    }
                _append_jsonl_0600(pt_path, row)
                existing_pt[(sid, s_idx)] = row

    asyncio.run(_posttest_all())

    # Step 4: Build RFT-best and RFT-random datasets
    rft_inputs: list[dict[str, Any]] = []
    for vr in verified:
        sid = str(vr["source_id"])
        exp_rec = existing_exp[sid]
        slots_with_r = []
        for idx, slot in enumerate(exp_rec.get("slots") or []):
            s_idx = int(slot.get("slot_idx", slot.get("slot", idx)))
            pt_row = existing_pt[(sid, s_idx)]
            summary_slot = slot.get("summary") or {}
            chosen_idx = summary_slot.get("chosen_attempt_idx")
            attempts = slot.get("attempts") or []
            chosen = attempts[int(chosen_idx)] if (chosen_idx is not None and int(chosen_idx) < len(attempts)) else {}
            slots_with_r.append({
                "slot_idx": s_idx,
                "is_valid": bool(pt_row["is_valid"]),
                "reward": pt_row["reward"],
                "full_output": str(chosen.get("raw_text") or slot.get("raw_text") or slot.get("visible") or ""),
                "visible_tokens": int(slot.get("visible_tokens") or chosen.get("visible_tokens") or 0),
                "think_tokens": int(chosen.get("think_tokens") or slot.get("think_tokens") or 0),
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

    def _to_sft_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            msgs = build_teacher_messages(str(r["problem"]), str(r["ref_solution"]))
            out.append({
                "source_id": str(r["source_id"]),
                "messages": msgs + [{"role": "assistant", "content": str(r["full_output"])}],
                "reward": float(r["reward"]),
            })
        return out

    _write_jsonl_0600(best_jsonl, _to_sft_rows(sel["best_rows"]))
    _write_jsonl_0600(rand_jsonl, _to_sft_rows(sel["random_rows"]))

    # Step 5: Train both LoRA arms with identical hyperparams
    best_train = dict(train_fn("RFT-best", best_jsonl, run_dir / "lora_rft_best", T065_HYPERPARAMS))
    rand_train = dict(train_fn("RFT-random", rand_jsonl, run_dir / "lora_rft_random", T065_HYPERPARAMS))

    summary = {
        "status": "T065_STAGE1_SMOKE_OK" if smoke_mode else "T065_STAGE1_DONE",
        "rc": 0,
        "verified_ref_solutions": len(verified),
        "rft_selection": sel["counts"],
        "rft_best_train": best_train,
        "rft_random_train": rand_train,
    }
    assert_no_text_leak(summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-065 Stage 1 RFT driver")
    ap.add_argument("--train-parquet", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, required=True)
    ap.add_argument("--t041-matched", type=Path, required=True)
    ap.add_argument("--dev500-ids", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--preflight-only", action="store_true")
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

    print("status: T065_STAGE1_READY_FOR_STAGE1_LAUNCH", flush=True)
    print("rc: 0", flush=True)
    print("calls: 0", flush=True)
    print("failures: 0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
