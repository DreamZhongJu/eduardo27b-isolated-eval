"""T-075 Stage 2 frozen-transcript full posttest + stripped-<think> Qwen4 gate re-evaluation (Inbox #8).

Does NOT re-run any classroom dialogue:
  - Reads the 1,200 frozen Stage 2 dialogues per student (A7, A4, A1) and verifies exact
    `transcript_sha256` and student/teacher/config hashes.
  - Re-runs hidden-teacher posttest (`omit_teacher_turns=True`, k=16, chunk_n=8) for ALL 3 teachers
    in ONE SINGLE SAME BATCH per student (4x Student 7B + 2x Qwen4 Judge on 8 GPUs).
  - Stores per-variant `n_correct_hybrid` and `n_scored` (expected 17,792 attempts/teacher =
    53,376/student = 106,752 total across both students).
  - Re-computes `selfbuilt_gw` and `author_norm_g` strictly via
    `training.routeA_reward.simple_reward.compute_weighted_norm_reward`.
  - Strips `<think>...</think>` via `strip_teacher_controls` and re-judges both Qwen4 gates
    (`teaching`, `no_leak`, 3 votes each) in the same run.
  - Resumable by `(teacher_id, source_id, slot_idx)` with zero double-counting.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Optional

from training.t070_csbsp_supplement.arm_configs import (
    assert_no_forbidden_stage01_path,
    load_author_student_prompt_template,
    sha256_canonical_json,
)
from training.t075_student_family.cache_isolation import (
    CacheIsolationError,
    LessonCacheKey,
    PosttestCacheKey,
    PretestCacheKey,
    validate_pretest_table_completeness,
    validate_record_join,
)
from training.t075_student_family.download_and_verify_students import verify_student_weight_dir
from training.t075_student_family.specs import (
    DATASET_VERSION_DEV100,
    LLAMA_REFERENCE_MAX_MODEL_LEN,
    POSTTEST_CHUNK_N,
    POSTTEST_K_SAMPLES,
    PRO5000_BASE,
    STAGE2_DEV_SLOTS_PER_PROBLEM,
    STUDENT_MAX_MODEL_LEN,
    STUDENT_POSTTEST_MAX_TOKENS,
    STUDENT_POSTTEST_TEMP,
    build_student_family_specs,
    build_teacher_arm_specs,
)
from training.t075_student_family.stage1_runner import _verify_student_endpoint_and_tokenizer
from training.t075_student_family.stage2_runner import (
    build_stage2_student_summary,
    load_resumable_dialogue_map,
    load_resumable_pretest_map,
)
from training.t075_student_family.stats import (
    check_tech_failure_guardrail,
    compute_dialogue_line_metrics,
    is_grader_unparseable_answer,
    is_missing_boxed_format,
    record_posttest_overflow_failure,
)
from training.t075_student_family.templates import (
    build_raw_student_posttest_messages,
    get_template_config_hashes,
    normalize_messages_for_student,
    render_student_native_prompt,
)

EXPECTED_POSTTEST_ATTEMPTS_PER_TEACHER = 278 * 4 * 16  # 17,792
EXPECTED_POSTTEST_ATTEMPTS_PER_STUDENT = EXPECTED_POSTTEST_ATTEMPTS_PER_TEACHER * 3  # 53,376
EXPECTED_POSTTEST_ATTEMPTS_TOTAL = EXPECTED_POSTTEST_ATTEMPTS_PER_STUDENT * 2  # 106,752
REEVAL_BATCH_TAG = "reeval_all3_same_batch"


async def _run_frozen_reeval_async(args: argparse.Namespace) -> dict[str, Any]:
    from openai import AsyncOpenAI
    from eduardo.metrics import correctness as author_correctness
    from eduardo.utils import strip_teacher_controls
    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t051.qwen4_judges import Qwen4GateJudge, Qwen4HybridGrader
    from training.cs_bsp_t052.eval_dev100_4b import _seed_t051_author_lookup_cache, load_verified_author_gate_prompts

    t0 = time.perf_counter()
    base = Path(args.base)
    src_dir = Path(args.src_stage2_dir)
    out_dir = Path(args.out_dir)
    assert_no_forbidden_stage01_path(base)
    assert_no_forbidden_stage01_path(src_dir)
    assert_no_forbidden_stage01_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    slug = args.student_slug
    spec = build_student_family_specs()[slug]
    tmpl_hash = get_template_config_hashes()[slug]
    samp_hash = spec.sampling_config_hash()
    teachers = build_teacher_arm_specs()
    t_hashes = {tid: sp.config_hash() for tid, sp in teachers.items()}

    wdir = Path(args.student_weight_dir or spec.local_weight_dir)
    verify_student_weight_dir(spec, wdir)
    student_bases = [x.strip() for x in args.student_api_bases.split(",") if x.strip()]
    student_tok = _verify_student_endpoint_and_tokenizer(
        student_slug=slug,
        student_api_bases=student_bases,
        expected_served_model=args.student_model_name,
        weight_dir=wdir,
    )

    _seed_t051_author_lookup_cache(base, out_dir)
    ds = load_t051_dev100_dataset(base=base, run_dir=out_dir)
    all_probs = {str(p["source_id"]): p for p in ds["problems"]}
    expected_keys = {
        (str(p["source_id"]), str(v["variant_id"])) for p in ds["problems"] for v in p["selfbuilt_variants"]
    } | {(str(p["source_id"]), "author_transfer") for p in ds["problems"]}

    # Load frozen pretest (read-only) & verify completeness
    pretest_map = load_resumable_pretest_map(
        src_dir / "pretest_ckpt.jsonl",
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
    )
    validate_pretest_table_completeness(
        list(pretest_map.values()),
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_dataset_version=DATASET_VERSION_DEV100,
        expected_keys=expected_keys,
    )

    # Load all 1,200 frozen classroom dialogues (read-only)
    frozen_files = sorted((src_dir / "transcripts").glob("dialogues_*.jsonl"))
    frozen_map = load_resumable_dialogue_map(
        frozen_files,
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_teacher_hashes=t_hashes,
    )
    if len(frozen_map) != 1200:
        raise ValueError(f"Expected 1,200 frozen dialogues for {slug}, got {len(frozen_map)}")

    # Resume map for re-eval output
    tr_dir = out_dir / "transcripts"
    tr_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(tr_dir, 0o700)
    out_jsonl = tr_dir / f"dialogues_{REEVAL_BATCH_TAG}.jsonl"
    done_map = load_resumable_dialogue_map(
        [out_jsonl],
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_teacher_hashes=t_hashes,
    )

    student_tmpl, _ = load_author_student_prompt_template()
    gate_prompts = load_verified_author_gate_prompts()
    qwen4_bases = [x.strip() for x in args.qwen4_api_bases.split(",") if x.strip()]
    student_clients = [AsyncOpenAI(api_key="EMPTY", base_url=b) for b in student_bases]
    graders = [
        Qwen4HybridGrader(client=AsyncOpenAI(api_key="EMPTY", base_url=qb), model=args.qwen4_model_name, semaphore=asyncio.Semaphore(24))
        for qb in qwen4_bases
    ]
    gate_judges = [
        Qwen4GateJudge(prompts=gate_prompts, client=AsyncOpenAI(api_key="EMPTY", base_url=qb), model=args.qwen4_model_name, num_votes=3, semaphore=asyncio.Semaphore(24))
        for qb in qwen4_bases
    ]

    # Interleave all 3 teachers (A7, A4, A1) in ONE same batch by slot -> problem -> teacher
    ordered_keys = [
        (tid, sid, slot)
        for slot in range(STAGE2_DEV_SLOTS_PER_PROBLEM)
        for sid in sorted(all_probs.keys())
        for tid in ("A7", "A4", "A1")
    ]
    sem = asyncio.Semaphore(int(args.concurrency))
    student_sem = asyncio.Semaphore(int(args.concurrency) * 2)
    write_lock = asyncio.Lock()

    async def _reeval_one(idx: int, key: tuple[str, str, int]) -> None:
        if key in done_map:
            return
        tid, sid, slot_idx = key
        src_rec = frozen_map[key]
        transcript = src_rec["transcript"]
        actual_sha = sha256_canonical_json({"transcript": transcript})
        if actual_sha != src_rec.get("transcript_sha256"):
            raise CacheIsolationError(f"Frozen transcript SHA mismatch on {key}")

        async with sem:
            prob = all_probs[sid]
            orig_problem = str(prob["problem"])
            orig_answer = str(prob.get("answer", ""))
            student_sys = student_tmpl.format(problem=orig_problem)
            s_cli = student_clients[idx % len(student_clients)]
            gr = graders[idx % len(graders)]
            gj = gate_judges[idx % len(gate_judges)]

            # 1. Strip <think> and re-judge both Qwen4 gates on visible conversation
            visible_msgs = [
                {
                    "role": m["role"],
                    "content": (
                        strip_teacher_controls(m["content"], assume_thinking=True)
                        if m["role"] == "assistant"
                        else m["content"]
                    ),
                }
                for m in transcript
            ]
            gate_res = await gj.judge_both(
                messages=visible_msgs,
                problem=orig_problem,
                answer=orig_answer,
                meta_id=f"{slug}:{tid}:{sid}:{slot_idx}",
            )

            calls = int(gate_res.get("gate_total_votes", 0))
            failures = int(gate_res.get("gate_tech_failed_votes", 0))
            max_ptok = int(src_rec.get("max_prompt_tokens", 0))
            o12 = int(src_rec.get("over_12288_count", 0))
            o16 = int(src_rec.get("over_16384_count", 0))
            ovf_map: dict[str, int] = {tid: 0}

            les_key = LessonCacheKey(
                student_id=spec.hf_repo_id,
                student_revision=spec.hf_revision,
                template_config_hash=tmpl_hash,
                sampling_config_hash=samp_hash,
                dataset_version=DATASET_VERSION_DEV100,
                teacher_id=tid,
                teacher_config_hash=t_hashes[tid],
                source_id=sid,
                slot_idx=slot_idx,
            )

            # 2. Re-run hidden-teacher posttest across all variants & save per-variant counts
            sb_post_acc: dict[str, float] = {}
            au_post_acc: Optional[float] = None
            per_variant_posttest: dict[str, dict[str, Any]] = {}
            pt_total_att = 0
            pt_unp_att = 0
            pt_nob_att = 0

            all_vars = list(prob["selfbuilt_variants"]) + [prob["author_variant"]]
            for v in all_vars:
                vid = str(v["variant_id"])
                v_prob = str(v["problem"])
                v_ans = str(v["answer"])
                final_prompt = author_correctness._render_final_prompt(v_prob)
                raw_pt = build_raw_student_posttest_messages(student_sys, transcript, final_prompt, omit_teacher_turns=True)
                norm_pt = normalize_messages_for_student(slug, raw_pt)
                ren_pt = render_student_native_prompt(slug, norm_pt, verify_jinja2_parity=True)
                if "<think>" in ren_pt or "</think>" in ren_pt or "(hidden)" not in ren_pt:
                    raise RuntimeError(f"Posttest anti-leakage failed on {key}/{vid}")

                pt_key = PosttestCacheKey(
                    lesson_key=les_key, variant_id=vid, transcript_sha256=actual_sha, posttest_sampling_hash=samp_hash
                )
                pre_k = PretestCacheKey(
                    student_id=spec.hf_repo_id,
                    student_revision=spec.hf_revision,
                    template_config_hash=tmpl_hash,
                    sampling_config_hash=samp_hash,
                    dataset_version=DATASET_VERSION_DEV100,
                    source_id=sid,
                    variant_id=vid,
                )
                validate_record_join(
                    expected_pretest_key=pre_k,
                    actual_pretest_key=pre_k,
                    expected_lesson_key=les_key,
                    actual_lesson_key=les_key,
                    actual_posttest_key=pt_key,
                    expected_transcript_sha256=actual_sha,
                    expected_posttest_sampling_hash=samp_hash,
                )

                nt = len(student_tok.encode(ren_pt, add_special_tokens=False))
                if nt > max_ptok:
                    max_ptok = nt
                if nt > LLAMA_REFERENCE_MAX_MODEL_LEN:
                    o12 += 1
                if (nt + STUDENT_POSTTEST_MAX_TOKENS) > STUDENT_MAX_MODEL_LEN:
                    o16 += 1
                    ac, af = record_posttest_overflow_failure(
                        teacher_id=tid, k_attempts=POSTTEST_K_SAMPLES, overflow_failures_by_teacher=ovf_map
                    )
                    calls += ac
                    failures += af
                    acc_val = 0.0
                    per_variant_posttest[vid] = {
                        "n_correct_hybrid": 0,
                        "n_scored": 0,
                        "p_post": 0.0,
                        "n_grader_unparseable": 0,
                        "n_missing_boxed": 0,
                        "n_tech_failed": POSTTEST_K_SAMPLES,
                        "overflow_failed": True,
                    }
                else:
                    async def _chunk(m=norm_pt) -> list[str]:
                        async with student_sem:
                            resp = await s_cli.chat.completions.create(
                                model=args.student_model_name,
                                messages=m,
                                temperature=STUDENT_POSTTEST_TEMP,
                                max_tokens=STUDENT_POSTTEST_MAX_TOKENS,
                                n=POSTTEST_CHUNK_N,
                            )
                            return [ch.message.content or "" for ch in resp.choices]

                    c1, c2 = await asyncio.gather(_chunk(), _chunk())
                    pt_texts = c1 + c2
                    calls += POSTTEST_K_SAMPLES
                    n_miss = max(0, POSTTEST_K_SAMPLES - len(pt_texts))
                    failures += n_miss
                    pt_graded = await asyncio.gather(*[gr.grade(v_prob, v_ans, t) for t in pt_texts])
                    n_corr_v = sum(1 for g in pt_graded if g.correct)
                    n_unp_v = sum(
                        1 for g in pt_graded if is_grader_unparseable_answer(
                            math_verify_incorrect_format=g.incorrect_format,
                            qwen4_is_unknown=g.is_unknown,
                            technical_failure=g.technical_failure,
                        )
                    )
                    n_nob_v = sum(1 for t in pt_texts if is_missing_boxed_format(t))
                    n_tf_v = n_miss + sum(1 for g in pt_graded if g.technical_failure)
                    pt_total_att += len(pt_texts)
                    pt_unp_att += n_unp_v
                    pt_nob_att += n_nob_v
                    failures += sum(1 for g in pt_graded if g.technical_failure)
                    acc_val = n_corr_v / float(max(1, len(pt_texts)))
                    per_variant_posttest[vid] = {
                        "n_correct_hybrid": n_corr_v,
                        "n_scored": len(pt_texts),
                        "p_post": acc_val,
                        "n_grader_unparseable": n_unp_v,
                        "n_missing_boxed": n_nob_v,
                        "n_tech_failed": n_tf_v,
                        "overflow_failed": False,
                    }

                if vid == "author_transfer":
                    au_post_acc = acc_val
                else:
                    sb_post_acc[vid] = acc_val

            line_m = compute_dialogue_line_metrics(
                student_pretest_by_key=pretest_map,
                source_id=sid,
                selfbuilt_post_acc=sb_post_acc,
                author_post_acc=au_post_acc,
            )

            out_rec = {
                **{k: src_rec[k] for k in (
                    "student_id", "student_revision", "template_config_hash", "sampling_config_hash",
                    "dataset_version", "student_slug", "teacher_id", "teacher_config_hash",
                    "source_id", "slot_idx", "teacher_turns", "student_turns", "blanked_turns",
                    "eoc_used", "orig_solved", "finish_reason", "transcript_sha256", "transcript",
                )},
                "classroom_batch_tag": src_rec.get("batch_tag", ""),
                "batch_tag": REEVAL_BATCH_TAG,
                "teaching_gate": gate_res.get("teaching", "UNKNOWN"),
                "no_leak_gate": gate_res.get("no_leak", "UNKNOWN"),
                "gate_stripped_think": True,
                "posttest_total_attempts": pt_total_att,
                "posttest_grader_unparseable_attempts": pt_unp_att,
                "posttest_missing_boxed_attempts": pt_nob_att,
                "posttest_overflow_failures": ovf_map[tid],
                "per_variant_posttest": per_variant_posttest,
                "calls": calls,
                "failures": failures,
                "max_prompt_tokens": max_ptok,
                "over_12288_count": o12,
                "over_16384_count": o16,
                **line_m,
            }
            async with write_lock:
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                os.chmod(out_jsonl, 0o600)
                done_map[key] = out_rec

    await asyncio.gather(*[_reeval_one(i, k) for i, k in enumerate(ordered_keys)])

    # Verify exact posttest attempt counts & build Card v2 summary
    total_pt_att = sum(int(r["posttest_total_attempts"]) for r in done_map.values())
    if total_pt_att != EXPECTED_POSTTEST_ATTEMPTS_PER_STUDENT:
        raise ValueError(
            f"Expected {EXPECTED_POSTTEST_ATTEMPTS_PER_STUDENT} posttest attempts for {slug}, got {total_pt_att}"
        )

    summary = build_stage2_student_summary(
        student_slug=slug,
        pretest_records=list(pretest_map.values()),
        dialogue_records=list(done_map.values()),
    )
    summary["classroom_batch_note"] = (
        "Posttest & stripped-think Qwen4 gates re-evaluated in ONE same batch for A7/A4/A1; "
        "original frozen classroom was A7+A4 same_batch and A1 cross_batch."
    )
    summary["posttest_attempts_per_teacher"] = {
        tid: sum(int(r["posttest_total_attempts"]) for r in done_map.values() if r["teacher_id"] == tid)
        for tid in ("A7", "A4", "A1")
    }
    summary["reeval_wall_seconds"] = round(time.perf_counter() - t0, 2)
    sum_p = out_dir / f"stage2_reeval_summary_{slug}.json"
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(sum_p, 0o600)

    p = summary["paired_contrasts"]["A7_minus_A4_primary"]
    print("status: T075_STAGE2_REEVAL_STUDENT_OK")
    print("rc: 0")
    print(f"student_slug: {slug}")
    print(f"posttest_total_attempts: {total_pt_att}")
    print(f"primary_reading: {summary['primary_reading_card_v2']}")
    print(f"A7_minus_A4_selfbuilt_gw: {p['selfbuilt_gw']['diff']:.6f} [{p['selfbuilt_gw']['ci_low']:.6f}, {p['selfbuilt_gw']['ci_high']:.6f}]")
    print(f"A7_minus_A4_author_g: {p['author_g']['diff']:.6f} [{p['author_g']['ci_low']:.6f}, {p['author_g']['ci_high']:.6f}]")
    print(f"tech_fail_rate: {summary['telemetry']['tech_fail_rate']}")
    print(f"wall_seconds: {summary['reeval_wall_seconds']}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="T-075 frozen-transcript Stage 2 posttest + gate re-evaluation")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--src-stage2-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--student-slug", required=True, choices=["mistral_7b_v03", "qwen25_7b"])
    parser.add_argument("--student-weight-dir", default="")
    parser.add_argument("--student-api-bases", required=True)
    parser.add_argument("--student-model-name", required=True)
    parser.add_argument("--qwen4-api-bases", required=True)
    parser.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()
    asyncio.run(_run_frozen_reeval_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
