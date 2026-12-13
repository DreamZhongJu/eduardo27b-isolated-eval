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
from training.t063_example_homework.t063_explain import (
    generate_explanations_for_problem,
)
from training.t063_example_homework.t063_posttest import (
    build_author_variant,
    build_simple_variants,
    run_posttest_seeded,
    score_rows_from_record,
)
from training.t064_same_batch_sft.t064_core import PA0_ARM, PA3_ARM, SFT_ARM
from training.t064_same_batch_sft.t064_dialogue import build_dialogue_messages
from training.t064_same_batch_sft.t064_stats import (
    aggregate_arm_scores,
    context_scores,
    token_length_distribution,
)
from training.t065_explainer_rl.t065_core import (
    BASE_ARM,
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    RFT_BEST_ARM,
    RFT_RANDOM_ARM,
    STUDENT_K,
    T065_HYPERPARAMS,
    TEACHER_SAMPLES_EVAL,
    assert_no_text_leak,
    assert_paths_safe,
    file_sha256,
    read_jsonl,
    verify_input_hashes,
)
from training.t065_explainer_rl.t065_eval import evaluate_stage2_summary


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
    smoke_mode: bool = False,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Execute resumable Stage 2 Dev-94 same-batch eval; safe for fake clients."""
    run_dir = Path(run_dir)
    assert_paths_safe([run_dir])
    dlg_fn = dialogue_msg_fn or build_dialogue_messages

    # Step 1: Sample 4 unpicked explanations per problem for RFT-best, RFT-random, BASE
    exp_path = run_dir / "eval" / "explanations_eval.jsonl"
    existing_exp = {
        (str(r["arm"]), str(r["source_id"])): r
        for r in (read_jsonl(exp_path) if exp_path.is_file() else [])
    }

    async def _gen_eval_explanations() -> None:
        for arm in (RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM):
            for p in problems:
                sid = str(p["source_id"])
                if (arm, sid) in existing_exp:
                    continue
                ref_sol = str(ref_solutions[sid])
                forbidden = [str(v["problem"]) for v in (p.get("variants") or [])]
                auth_entry = author_lookup.get(sid)
                if auth_entry and str(auth_entry.get("transfer_problem") or "").strip():
                    forbidden.append(str(auth_entry["transfer_problem"]))
                rec = await generate_explanations_for_problem(
                    client=teacher_clients[arm],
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
                rec["arm"] = arm
                _append_jsonl_0600(exp_path, rec)
                existing_exp[(arm, sid)] = rec

    asyncio.run(_gen_eval_explanations())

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

            # 3 teacher arms x 4 unpicked explanations
            for arm in (RFT_BEST_ARM, RFT_RANDOM_ARM, BASE_ARM):
                for idx, slot in enumerate((existing_exp[(arm, sid)].get("slots") or [])[:TEACHER_SAMPLES_EVAL]):
                    if (arm, sid, idx) in existing_pt:
                        continue
                    pt_res = await run_posttest_seeded(
                        student_client=student_client,
                        grader=grader,
                        source_problem=str(p["problem"]),
                        note=str(slot.get("visible") or ""),
                        simple_vars=simple_vars,
                        auth_var=auth_var,
                        total_attempts=STUDENT_K,
                        arm=arm,
                        sid=sid,
                    )
                    row = {
                        "arm": arm,
                        "sid": sid,
                        "dialogue_idx": idx,
                        "visible_tokens": slot.get("visible_tokens"),
                        "think_tokens": slot.get("think_tokens"),
                        "self_variants": [vars(v) for v in simple_vars],
                        "self_outcomes": pt_res["self_outcomes"],
                        "author": pt_res.get("author"),
                    }
                    _append_jsonl_0600(pt_path, row)
                    existing_pt[(arm, sid, idx)] = row

            # SFT dialogue arm (4 dialogues via T-064 / T-053)
            for d_rec in sft_dialogues.get(sid) or []:
                d_idx = int(d_rec["dialogue_idx"])
                if (SFT_ARM, sid, d_idx) in existing_pt:
                    continue
                pt_res = await run_posttest_seeded(
                    student_client=student_client,
                    grader=grader,
                    source_problem=str(p["problem"]),
                    note="",
                    simple_vars=simple_vars,
                    auth_var=auth_var,
                    total_attempts=STUDENT_K,
                    arm=SFT_ARM,
                    sid=sid,
                    final_messages_fn=lambda tp, _m=d_rec["messages"]: dlg_fn(_m, tp),
                )
                row = {
                    "arm": SFT_ARM,
                    "sid": sid,
                    "dialogue_idx": d_idx,
                    "self_variants": [vars(v) for v in simple_vars],
                    "self_outcomes": pt_res["self_outcomes"],
                    "author": pt_res.get("author"),
                }
                _append_jsonl_0600(pt_path, row)
                existing_pt[(SFT_ARM, sid, d_idx)] = row

            # PA-0 and PA-3 positive controls
            for pa_arm, note_txt in ((PA0_ARM, None), (PA3_ARM, str(ref_solutions[sid]))):
                if (pa_arm, sid, 0) in existing_pt:
                    continue
                pt_res = await run_posttest_seeded(
                    student_client=student_client,
                    grader=grader,
                    source_problem=str(p["problem"]),
                    note=note_txt,
                    simple_vars=simple_vars,
                    auth_var=auth_var,
                    total_attempts=STUDENT_K,
                    arm=pa_arm,
                    sid=sid,
                )
                row = {
                    "arm": pa_arm,
                    "sid": sid,
                    "dialogue_idx": 0,
                    "self_variants": [vars(v) for v in simple_vars],
                    "self_outcomes": pt_res["self_outcomes"],
                    "author": pt_res.get("author"),
                }
                _append_jsonl_0600(pt_path, row)
                existing_pt[(pa_arm, sid, 0)] = row

    asyncio.run(_posttest_eval())

    # Step 3: Score & evaluate
    all_rows = list(existing_pt.values())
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
    out = {
        "status": "T065_STAGE2_SMOKE_OK" if smoke_mode else "T065_STAGE2_DONE",
        "rc": 0,
        "posttest_records": len(all_rows),
        "length_medians": length_medians,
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
    ap.add_argument("--preflight-only", action="store_true")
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

    print("status: T065_STAGE2_READY_FOR_STAGE2_LAUNCH", flush=True)
    print("rc: 0", flush=True)
    print("calls: 0", flush=True)
    print("failures: 0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
