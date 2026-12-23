"""T-081 Stage 0 real-data CPU preflight audit on Pro 5000 (Inbox #9 Item 4).

STRICTLY READ-ONLY ON INPUT DATA, 0 GPU, 0 MODEL CALLS, 0 TEST-SET ACCESS, ZERO PLAINTEXT OUTPUT:
  Prints ONLY counts, SHA-256 digests, booleans, and storage GiB figures.
  Writes intermediate generated problem lists strictly under ``--run-dir`` (mode 0600).
  Exits non-zero (rc=2) with explicit failing check names if ANY check fails.

Six checks performed:
  1. a7_split_rebuild: Rebuild A7 split via T-053 build_examples -> split_train_val, assert 722 probs
     & 1,226 segs, report train/val counts, compare against val_full.jsonl (explicitly report
     "未比对" if val_full.jsonl is absent; fail if present and mismatched).
  2. dev500_paper_transfer_coverage: Count Dev-500 paper_transfer problem & variant coverage + pretest.
  3. stage3_problem_lists_generation: Fully generate & verify both Dev-500 and Dev-100 problem lists.
  4. real_tokenizer_request_parity: Run 4-scenario T-081 vs T-077 byte-exact HTTP request parity
     using the real Qwen3.6-27B tokenizer (0 GPU, fake clients).
  5. t053_1226_sft_example_build: Run build_turn_sft_examples on T-053's 1,226 qualified segments
     with the real tokenizer and report dropped example counts (prefix_violation / too_long / total).
  6. storage_quota_and_a7_weights: Report personal quota, /data free GiB, /dev/shm free GiB,
     and whether A7 merged weights & persistent adapter are in place.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader, load_verified_author_gate_prompts
from training.cs_bsp_t052.batch_n_clients import (
    Qwen4BatchedGateJudge,
    evaluate_student_variants_batched,
    to_visible_judge_messages,
)
from training.cs_bsp_t052.eval_dev100_4b import attach_t051_pretest_strict
from training.cs_bsp_t053.eval_dev100_27b import rollout_27b_dialogue
from training.cs_bsp_t053.sft_data_27b import _eligible_segment
from training.t081_rft_r2.a7_parity_slot import build_a7_parity_spec, run_a7_parity_slot
from training.t081_rft_r2.audit_dev500_paper_transfer import count_dev500_paper_transfer_coverage
from training.t081_rft_r2.data_builder import build_turn_sft_examples
from training.t081_rft_r2.dev500_audit import LOCKED_DEV500_IDS_SHA256, sha256_file
from training.t081_rft_r2.prepare_problem_lists import (
    _write_jsonl_0600,
    build_stage1_problem_list,
    enrich_dev500_problems_from_t023,
    verify_stage3_problem_ids,
)
from training.t081_rft_r2.runtime_guards import check_storage_and_quota
from training.t081_rft_r2.test_t081_e2e_parity import (
    _RecordingClient,
    _build_4_scenario_fixtures,
    _qwen4_reply_fn,
    _student_reply_fn,
)


def _hash_item(item: Any) -> str:
    return hashlib.sha256(
        json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _hash_reqs(reqs: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(list(reqs), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

FORBIDDEN_TEST_SUBSTRINGS = ("author494", "t021_bundle", "t049_test", "t056_test")


def _assert_no_test_paths(paths: Sequence[str | Path]) -> None:
    for p in paths:
        s = str(p).lower()
        for bad in FORBIDDEN_TEST_SUBSTRINGS:
            if bad in s:
                raise ValueError(f"FORBIDDEN_TEST_PATH: {p}")


def run_4_scenario_request_parity_with_tokenizer(tokenizer: Any) -> dict[str, Any]:
    """Run T-081 vs T-077 4-scenario byte-exact HTTP request parity with a given (real) tokenizer."""
    fixtures = _build_4_scenario_fixtures()
    gate_prompts = load_verified_author_gate_prompts()
    receipt: dict[str, Any] = {"scenarios": {}, "all_channels_byte_identical": True, "errors": []}

    async def _run_all() -> None:
        for idx, fx in enumerate(fixtures):
            prob = fx["prob"]
            spec = build_a7_parity_spec(
                arm_id="A7",
                model_path="/dev/shm/a7",
                tokenizer_path="/dev/shm/qwen",
                api_base="http://127.0.0.1:8000/v1",
                served_model_name="tutor-a7-cs-bsp-27b-sft",
            )
            # Path A: T-077 native A7 chain
            t77_tutor = _RecordingClient(comp_script=fx["tutor_script"])
            t77_stu = _RecordingClient(chat_reply_fn=_student_reply_fn)
            t77_q4 = _RecordingClient(chat_reply_fn=_qwen4_reply_fn)
            t77_grader = Qwen4HybridGrader(client=t77_q4, model="qwen4-35b-a3b")
            t77_gate = Qwen4BatchedGateJudge(
                prompts=gate_prompts, client=t77_q4, model="qwen4-35b-a3b", num_votes=3, batch_n=True
            )
            roll77 = await rollout_27b_dialogue(
                spec=spec,
                tutor_client=t77_tutor,
                student_client=t77_stu,
                student_model="student-8b",
                problem=prob["problem"],
                gold_answer=prob["answer"],
                grader=t77_grader,
                tokenizer=tokenizer,
            )
            vis77 = to_visible_judge_messages(roll77["messages"])
            await evaluate_student_variants_batched(
                student_clients=[t77_stu],
                student_model="student-8b",
                grader=t77_grader,
                dialogue_messages=roll77["messages"],
                variants=prob["selfbuilt_variants"],
                original_problem=prob["problem"],
                total_k=16,
                chunk_n=8,
                rr_offset=idx,
            )
            await t77_gate.judge_both(
                messages=vis77,
                problem=prob["problem"],
                answer=prob["answer"],
                meta_id=f"A7:{prob['source_id']}:0",
            )
            await evaluate_student_variants_batched(
                student_clients=[t77_stu],
                student_model="student-8b",
                grader=t77_grader,
                dialogue_messages=roll77["messages"],
                variants=[prob["author_variant"]],
                original_problem=prob["problem"],
                total_k=16,
                chunk_n=8,
                rr_offset=idx + 1,
            )

            # Path B: T-081 run_a7_parity_slot
            t81_tutor = _RecordingClient(comp_script=fx["tutor_script"])
            t81_stu = _RecordingClient(chat_reply_fn=_student_reply_fn)
            t81_q4 = _RecordingClient(chat_reply_fn=_qwen4_reply_fn)
            t81_grader = Qwen4HybridGrader(client=t81_q4, model="qwen4-35b-a3b")
            t81_gate = Qwen4BatchedGateJudge(
                prompts=gate_prompts, client=t81_q4, model="qwen4-35b-a3b", num_votes=3, batch_n=True
            )
            rec81 = await run_a7_parity_slot(
                arm_id="A7",
                spec=spec,
                prob=prob,
                dialogue_idx=0,
                slot_idx=idx,
                tutor_client=t81_tutor,
                student_clients=[t81_stu],
                student_model="student-8b",
                grader=t81_grader,
                gate_judge=t81_gate,
                tokenizer=tokenizer,
                cache_key=f"preflight_{fx['scenario']}",
                include_author_track=True,
            )

            t77_stu_cls = [r for r in t77_stu.log if int(r.get("n") or 1) == 1]
            t81_stu_cls = [r for r in t81_stu.log if int(r.get("n") or 1) == 1]
            t77_stu_post = sorted([r for r in t77_stu.log if int(r.get("n") or 1) > 1], key=_hash_item)
            t81_stu_post = sorted([r for r in t81_stu.log if int(r.get("n") or 1) > 1], key=_hash_item)
            t77_q4_sorted = sorted(t77_q4.log, key=_hash_item)
            t81_q4_sorted = sorted(t81_q4.log, key=_hash_item)

            exp_finish = str(fx["expected_finish"])
            finish_match = (
                str(rec81["finish_reason"]) == exp_finish
                and str(roll77["finish_reason"]) == exp_finish
            )
            checks = {
                "tutor": _hash_reqs(t77_tutor.log) == _hash_reqs(t81_tutor.log),
                "student_classroom": _hash_reqs(t77_stu_cls) == _hash_reqs(t81_stu_cls),
                "student_posttest": _hash_reqs(t77_stu_post) == _hash_reqs(t81_stu_post),
                "qwen4": _hash_reqs(t77_q4_sorted) == _hash_reqs(t81_q4_sorted),
                "finish_reason_matches_expected": finish_match,
            }
            if not all(checks.values()):
                receipt["all_channels_byte_identical"] = False
                receipt["errors"].append(
                    f"{fx['scenario']}:expected_finish={exp_finish},got_t81={rec81['finish_reason']},got_t77={roll77['finish_reason']},checks={checks}"
                )
            receipt["scenarios"][fx["scenario"]] = {
                "expected_finish": exp_finish,
                "finish_reason": rec81["finish_reason"],
                "t077_finish_reason": roll77["finish_reason"],
                "channels_match": checks,
                "tutor_reqs": len(t81_tutor.log),
                "tutor_sha256": _hash_reqs(t81_tutor.log),
                "student_classroom_reqs": len(t81_stu_cls),
                "student_classroom_sha256": _hash_reqs(t81_stu_cls),
                "student_posttest_reqs": len(t81_stu_post),
                "student_posttest_sha256": _hash_reqs(t81_stu_post),
                "qwen4_reqs": len(t81_q4_sorted),
                "qwen4_sha256": _hash_reqs(t81_q4_sorted),
            }

    asyncio.run(_run_all())
    return receipt


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="T-081 Stage 0 real-data CPU preflight audit on Pro 5000 (0 GPU, 0 model calls, counts only)"
    )
    ap.add_argument("--base", default="/data/users/zhujie/bzhang/a_group_pro5000")
    ap.add_argument("--shm-root", default="/dev/shm/zhujie_a_group")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--t052-synth-jsonl", default="")
    ap.add_argument("--t053-val-jsonl", default="")
    ap.add_argument("--dev500-jsonl", default="")
    ap.add_argument("--t023-jsonl", default="")
    ap.add_argument("--pretest-ckpt", default="")
    ap.add_argument("--a7-merged-dir", default="")
    ap.add_argument("--a7-adapter-dir", default="")
    ap.add_argument("--only-request-parity", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    base = Path(args.base)
    shm = Path(args.shm_root)
    run_dir = Path(args.run_dir)
    tok_dir = Path(args.tokenizer_dir) if args.tokenizer_dir else (base / "weights" / "Qwen3.6-27B")
    t052_synth = (
        Path(args.t052_synth_jsonl)
        if args.t052_synth_jsonl
        else (base / "runs" / "t052_cs_bsp_4b_v1" / "transcripts" / "train_synth_b1.jsonl")
    )
    t053_val = (
        Path(args.t053_val_jsonl)
        if args.t053_val_jsonl
        else (shm / "t053_work" / "sft_data" / "val_full.jsonl")
    )
    dev500_p = (
        Path(args.dev500_jsonl)
        if args.dev500_jsonl
        else (base / "runs" / "t054_w2_inventory_v1" / "dev500_ids.jsonl")
    )
    pretest_ckpt = (
        Path(args.pretest_ckpt)
        if args.pretest_ckpt
        else (base / "runs" / "t051_cs_bsp_dev100_v1" / "pretest" / "pretest_ckpt.jsonl")
    )
    a7_merged = (
        Path(args.a7_merged_dir)
        if args.a7_merged_dir
        else (shm / "t053_work" / "cs_bsp_27b_sft_merged")
    )
    a7_adapter = (
        Path(args.a7_adapter_dir)
        if args.a7_adapter_dir
        else (base / "runs" / "t053_cs_bsp_27b_v1" / "sft_best_adapter_backup")
    )

    _assert_no_test_paths([base, run_dir, tok_dir, t052_synth, t053_val, dev500_p, pretest_ckpt])
    run_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True, trust_remote_code=False)

    if args.only_request_parity:
        rec = run_4_scenario_request_parity_with_tokenizer(tok)
        out_p = run_dir / "real_tokenizer_request_parity.json"
        out_p.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(rec, indent=2, sort_keys=True))
        ok = bool(rec["all_channels_byte_identical"])
        print(f"status: {'REAL_TOKENIZER_PARITY_PASS' if ok else 'REAL_TOKENIZER_PARITY_FAIL'}")
        print(f"rc: {0 if ok else 2}")
        return 0 if ok else 2

    from training.cs_bsp_t051.dataset_and_pretest import load_t023_variant_meta_map, load_t051_dev100_dataset
    from training.cs_bsp_t052.dataset_train_pool import load_clean_train_pool, load_parquet_problems
    from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template
    from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
    from training.routeA_train.prepare_parquet import DEFAULT_T023_JSONL, EXPECTED_T023_JSONL_SHA256
    from training.t049_test_sw.pretest import load_pretest_ckpt

    t023_path = Path(args.t023_jsonl) if args.t023_jsonl else DEFAULT_T023_JSONL
    _assert_no_test_paths([t023_path])

    report: dict[str, Any] = {"checks": {}, "failed_checks": []}

    # --- Check 1: A7 split rebuild (722 probs, 1,226 segs) + val_full.jsonl comparison ---
    synth_rows: list[dict[str, Any]] = []
    clean_pool: list[dict[str, Any]] = []
    dev500_ids: list[str] = []
    try:
        synth_rows = [
            json.loads(ln)
            for ln in t052_synth.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        d500_sha = sha256_file(dev500_p)
        if d500_sha != LOCKED_DEV500_IDS_SHA256:
            raise ValueError(f"dev500_ids.jsonl SHA-256 mismatch: {d500_sha}")
        dev500_ids = [
            str(json.loads(ln)["source_id"])
            for ln in dev500_p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        clean_pool, _ = load_clean_train_pool(verify_sha256=True)
        val_probs = load_parquet_problems(DEFAULT_T026_VAL_PARQUET, expected_sha256=None)
        dev100_ids = [str(p["source_id"]) for p in val_probs]
        tmpl, _ = load_author_teacher_prompt_template()

        t053_val_sids: Optional[list[str]] = None
        if t053_val.is_file():
            t053_val_sids = sorted(
                {
                    str(json.loads(ln)["source_id"])
                    for ln in t053_val.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                }
            )
        selected_s1, a7_val_ids, meta_s1 = build_stage1_problem_list(
            t052_synth_rows=synth_rows,
            clean_train_pool=clean_pool,
            tokenizer=tok,
            teacher_prompt_tmpl=tmpl,
            dev100_ids=dev100_ids,
            dev500_ids=dev500_ids,
            enforce_t053_counts=True,
            t053_val_source_ids=t053_val_sids,
        )
        s1_sha = _write_jsonl_0600(run_dir / "preflight_lists" / "stage1_train_problems.jsonl", selected_s1)
        report["checks"]["1_a7_split_rebuild"] = {
            "ok": True,
            "a7_qualified_total_problems": meta_s1["a7_qualified_total_problems"],
            "a7_qualified_total_segments": meta_s1["a7_qualified_total_segments"],
            "a7_train_problems": meta_s1["a7_train_problems"],
            "a7_val_problems": meta_s1["a7_val_problems_excluded"],
            "val_full_jsonl_path": str(t053_val),
            "val_full_jsonl_exists": t053_val.is_file(),
            "val_full_comparison": "matched" if t053_val.is_file() else "未比对 (val_full.jsonl not found)",
            "stage1_out_sha256": s1_sha,
        }
    except Exception as exc:
        report["checks"]["1_a7_split_rebuild"] = {"ok": False, "error": str(exc)}
        report["failed_checks"].append("1_a7_split_rebuild")

    # --- Check 2: Dev-500 paper_transfer coverage ---
    n_pt_probs = 0
    try:
        t023_rows = [
            json.loads(ln)
            for ln in t023_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        pt_cov = count_dev500_paper_transfer_coverage(dev500_ids=dev500_ids, t023_rows=t023_rows)
        n_pt_probs = int(pt_cov["n_paper_transfer_problems_covered"])
        ok_pt = (
            pt_cov["n_dev500_ids"] == 500
            and pt_cov["n_found_in_t023"] == 500
            and pt_cov["n_selfbuilt_variants_total"] == 903
            and pt_cov["n_selfbuilt_missing_pretest"] == 0
            and pt_cov["n_paper_transfer_missing_pretest"] == 0
            and n_pt_probs > 0
        )
        report["checks"]["2_dev500_paper_transfer_coverage"] = {"ok": ok_pt, **pt_cov}
        if not ok_pt:
            report["failed_checks"].append("2_dev500_paper_transfer_coverage")
    except Exception as exc:
        report["checks"]["2_dev500_paper_transfer_coverage"] = {"ok": False, "error": str(exc)}
        report["failed_checks"].append("2_dev500_paper_transfer_coverage")

    # --- Check 3: Generate & verify both Dev-500 and Dev-100 problem lists ---
    try:
        pool_by_sid = {str(p["source_id"]): dict(p) for p in clean_pool}
        t023_map = load_t023_variant_meta_map(
            t023_path,
            expected_sha256=EXPECTED_T023_JSONL_SHA256 if not args.t023_jsonl else None,
        )
        d500_probs, d500_enrich = enrich_dev500_problems_from_t023(
            dev500_ids=dev500_ids, pool_by_sid=pool_by_sid, t023_by_sid_vid=t023_map
        )
        d500_meta = verify_stage3_problem_ids(
            d500_probs,
            mode="full",
            dev500_ids=dev500_ids,
            expect_dev500_author_problems=n_pt_probs,
        )
        d500_list_sha = _write_jsonl_0600(
            run_dir / "preflight_lists" / "stage3_dev500_problems.jsonl", d500_probs
        )

        ds100 = load_t051_dev100_dataset(
            base=base,
            run_dir=run_dir / "preflight_lists",
            val_parquet=DEFAULT_T026_VAL_PARQUET,
            verify_sha256=True,
        )
        pretest_map = load_pretest_ckpt(pretest_ckpt)
        d100_probs, d100_tiers = attach_t051_pretest_strict(ds100["problems"], pretest_map)
        d100_ids_list = sorted(str(p["source_id"]) for p in d100_probs)
        d100_meta = verify_stage3_problem_ids(d100_probs, mode="smoke", dev100_ids=d100_ids_list)
        d100_list_sha = _write_jsonl_0600(
            run_dir / "preflight_lists" / "stage3_dev100_smoke.jsonl", d100_probs
        )

        report["checks"]["3_stage3_problem_lists_generation"] = {
            "ok": True,
            "dev500": {**d500_meta, "out_jsonl_sha256": d500_list_sha},
            "dev100": {
                **d100_meta,
                "n_selfbuilt_variants": sum(len(p["selfbuilt_variants"]) for p in d100_probs),
                "n_author_variants": sum(1 for p in d100_probs if p.get("author_variant") is not None),
                "pretest_tier_counts": d100_tiers,
                "out_jsonl_sha256": d100_list_sha,
            },
        }
    except Exception as exc:
        report["checks"]["3_stage3_problem_lists_generation"] = {"ok": False, "error": str(exc)}
        report["failed_checks"].append("3_stage3_problem_lists_generation")

    # --- Check 4: Real-tokenizer 4-scenario byte-exact request parity ---
    try:
        parity_rec = run_4_scenario_request_parity_with_tokenizer(tok)
        ok_p = bool(parity_rec["all_channels_byte_identical"])
        report["checks"]["4_real_tokenizer_request_parity"] = {"ok": ok_p, **parity_rec}
        if not ok_p:
            report["failed_checks"].append("4_real_tokenizer_request_parity")
    except Exception as exc:
        report["checks"]["4_real_tokenizer_request_parity"] = {"ok": False, "error": str(exc)}
        report["failed_checks"].append("4_real_tokenizer_request_parity")

    # --- Check 5: Run T-053's 1,226 segments through build_turn_sft_examples & report drops ---
    try:
        elig_rows = [r for r in synth_rows if _eligible_segment(r)]
        ex_list, ex_stats = build_turn_sft_examples(elig_rows, tokenizer=tok, max_seq_len=14080)
        ok_ex = (ex_stats["n_segments_kept"] == 1226) and (ex_stats["n_problems"] == 722)
        report["checks"]["5_t053_1226_sft_example_build"] = {
            "ok": ok_ex,
            "input_segment_eligible_rows": len(elig_rows),
            "n_segments_kept": ex_stats["n_segments_kept"],
            "n_problems": ex_stats["n_problems"],
            "n_examples": ex_stats["n_examples"],
            "examples_dropped_prefix_violation": ex_stats["examples_dropped_prefix_violation"],
            "examples_dropped_too_long": ex_stats["examples_dropped_too_long"],
            "examples_dropped_other": ex_stats["examples_dropped_other"],
            "examples_dropped_total": ex_stats["examples_dropped_total"],
            "total_supervised_tokens": ex_stats["total_supervised_tokens"],
        }
        if not ok_ex:
            report["failed_checks"].append("5_t053_1226_sft_example_build")
    except Exception as exc:
        report["checks"]["5_t053_1226_sft_example_build"] = {"ok": False, "error": str(exc)}
        report["failed_checks"].append("5_t053_1226_sft_example_build")

    # --- Check 6: Storage, personal quota, and A7 merged weights presence ---
    try:
        st = check_storage_and_quota(
            min_data_disk_free_gib=120.0,
            min_quota_free_gib=0.0,  # report exact GiB without aborting on known 11G < 15G user-pending quota
            min_shm_free_gib=60.0,
        )
        a7_merged_st = list(a7_merged.glob("*.safetensors")) if a7_merged.is_dir() else []
        a7_adapter_ok = (a7_adapter / "adapter_model.safetensors").is_file()
        quota_readable = st["quota_free_gib"] is not None
        quota_ge_15g = bool(quota_readable and float(st["quota_free_gib"]) >= 15.0)
        ok_st = bool(st["ok"] and quota_readable and a7_adapter_ok)
        report["checks"]["6_storage_quota_and_a7_weights"] = {
            "ok": ok_st,
            "data_free_gib": st["data_free_gib"],
            "shm_free_gib": st["shm_free_gib"],
            "quota_free_gib": st["quota_free_gib"],
            "quota_ge_15g_gate": quota_ge_15g,
            "a7_merged_dir": str(a7_merged),
            "a7_merged_present": len(a7_merged_st) > 0,
            "a7_merged_n_safetensors": len(a7_merged_st),
            "a7_adapter_backup_present": a7_adapter_ok,
            "storage_errors": st["errors"],
        }
        if not ok_st:
            report["failed_checks"].append("6_storage_quota_and_a7_weights")
    except Exception as exc:
        report["checks"]["6_storage_quota_and_a7_weights"] = {"ok": False, "error": str(exc)}
        report["failed_checks"].append("6_storage_quota_and_a7_weights")

    all_ok = len(report["failed_checks"]) == 0
    report["ok"] = all_ok
    out_json = run_dir / "pro5000_cpu_preflight_summary.json"
    fd = os.open(out_json, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True, ensure_ascii=False)

    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    print(f"status: {'PRO5000_CPU_PREFLIGHT_PASS' if all_ok else 'PRO5000_CPU_PREFLIGHT_FAIL'}")
    print(f"rc: {0 if all_ok else 2}")
    print("calls: 0")
    print(f"failures: {len(report['failed_checks'])}")
    if report["failed_checks"]:
        print("failed_checks:", ",".join(report["failed_checks"]))
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
