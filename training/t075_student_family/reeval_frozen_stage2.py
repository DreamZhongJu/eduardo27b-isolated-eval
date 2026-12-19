"""T-075 Stage 2 frozen-transcript full posttest + stripped-<think> Qwen4 gate re-evaluation (kit-v11, Inbox #9).

Does NOT re-run any classroom dialogue:
  - Reads the 1,200 frozen Stage 2 dialogues per student (A7, A4, A1) and verifies exact
    `transcript_sha256` and student/teacher/config hashes.
  - Re-runs hidden-teacher posttest (`omit_teacher_turns=True`, k=16, chunk_n=8) for ALL 3 teachers
    in ONE SINGLE SAME BATCH per student (4x Student 7B + 2x Qwen4 Judge on 8 GPUs).
  - Fix 1 (Inbox #9): Grading technical failure is NEVER counted as wrong. Failed attempts are
    re-graded on the EXACT original student response until a valid grade is obtained; if still
    failed after retries, hard-aborts and never reports completion. Normal wrong answers and
    grader-unparseable (`is_unknown=True, technical_failure=False`) are counted normally.
    Strictly asserts 16 valid graded attempts per variant, 17,792 per teacher, 53,376 per student
    (106,752 total across both students).
  - Fix 2 (Inbox #9): Resume strictly validates `transcript_sha256` == frozen classroom,
    `reeval_schema_version == "v11"`, `gate_stripped_think is True`, and complete valid
    `per_variant_posttest` (rejecting old caches or mismatched digests). Summary ALWAYS recomputes
    `selfbuilt_gw`, `author_norm_g`, `author_g`, and `selfbuilt_raw_gain` from `per_variant_posttest`.
    Contrast batch labels use `classroom_batch_tag` (A7/A4 same_batch, A1 cross_batch), while
    `posttest_batch_tag` / `posttest_batch_relation` is reported in a separate column.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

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
    compute_dialogue_line_metrics,
    is_grader_unparseable_answer,
    is_missing_boxed_format,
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
REEVAL_SCHEMA_VERSION = "t075_reeval_v11"


async def grade_posttest_attempts_strict(
    *,
    grader: Any,
    problem: str,
    answer: str,
    responses: Sequence[str],
    expected_k: int = POSTTEST_K_SAMPLES,
    max_regrade_rounds: int = 5,
    retry_delay_sec: float = 1.0,
) -> dict[str, Any]:
    """Grade all `expected_k` responses; NEVER count a grading technical failure as wrong.

    Re-grades any `technical_failure=True` item on the EXACT same original response up to
    `max_regrade_rounds` rounds. If any attempt still fails to obtain a valid grade, raises
    RuntimeError (hard abort, never reports completion). Normal wrong answers and unparseable
    answers (`is_unknown=True, technical_failure=False`) are valid grades and counted normally.
    """
    if len(responses) != int(expected_k):
        raise RuntimeError(
            f"Incomplete student posttest responses: got {len(responses)}, expected {expected_k}"
        )

    results: list[Any] = list(
        await asyncio.gather(*[grader.grade(problem, answer, t) for t in responses])
    )
    regrade_attempts = 0

    for round_idx in range(int(max_regrade_rounds)):
        failed_indices = [i for i, g in enumerate(results) if bool(getattr(g, "technical_failure", False))]
        if not failed_indices:
            break
        if retry_delay_sec > 0:
            await asyncio.sleep(min(8.0, float(retry_delay_sec) * (2 ** round_idx)))
        retried = await asyncio.gather(*[grader.grade(problem, answer, responses[i]) for i in failed_indices])
        regrade_attempts += len(failed_indices)
        for i, new_g in zip(failed_indices, retried):
            results[i] = new_g

    still_failed = [i for i, g in enumerate(results) if bool(getattr(g, "technical_failure", False))]
    if still_failed:
        raise RuntimeError(
            f"Grading technical failure persisted after {max_regrade_rounds} regrade rounds "
            f"on {len(still_failed)}/{expected_k} attempts (indices={still_failed}); "
            "refusing to count tech failure as wrong or report completion."
        )

    n_corr = sum(1 for g in results if bool(g.correct))
    n_unp = sum(
        1
        for g in results
        if is_grader_unparseable_answer(
            math_verify_incorrect_format=g.incorrect_format,
            qwen4_is_unknown=g.is_unknown,
            technical_failure=False,
        )
    )
    n_nob = sum(1 for t in responses if is_missing_boxed_format(t))
    return {
        "n_correct_hybrid": n_corr,
        "n_scored": int(expected_k),
        "p_post": float(n_corr) / float(expected_k),
        "n_grader_unparseable": n_unp,
        "n_missing_boxed": n_nob,
        "n_tech_failed": 0,
        "regrade_attempts": regrade_attempts,
        "overflow_failed": False,
    }


def recompute_record_metrics_from_per_variant(
    *,
    rec: Mapping[str, Any],
    pretest_map: Mapping[tuple[str, str], Mapping[str, Any]],
    expected_variant_ids: set[str],
    expected_k: int = POSTTEST_K_SAMPLES,
) -> dict[str, Any]:
    """Validate `per_variant_posttest` completeness (16 valid attempts/variant) and recompute
    all line metrics strictly from per-variant counts via `simple_reward.compute_weighted_norm_reward`.
    """
    pvp = rec.get("per_variant_posttest")
    if not isinstance(pvp, Mapping) or not pvp:
        raise CacheIsolationError(
            f"Missing or invalid per_variant_posttest on ({rec.get('teacher_id')}, {rec.get('source_id')}, {rec.get('slot_idx')})"
        )
    actual_vids = set(str(k) for k in pvp.keys())
    if actual_vids != expected_variant_ids:
        raise CacheIsolationError(
            f"per_variant_posttest variant keys mismatch on {rec.get('source_id')}: "
            f"missing={sorted(expected_variant_ids - actual_vids)}, extra={sorted(actual_vids - expected_variant_ids)}"
        )

    sb_post_acc: dict[str, float] = {}
    au_post_acc: Optional[float] = None
    pt_tot = 0
    pt_unp = 0
    pt_nob = 0

    for vid in sorted(expected_variant_ids):
        vm = pvp[vid]
        n_scored = int(vm.get("n_scored", 0))
        n_corr = int(vm.get("n_correct_hybrid", -1))
        n_tf = int(vm.get("n_tech_failed", 0))
        if n_scored != int(expected_k) or n_tf != 0 or bool(vm.get("overflow_failed", False)):
            raise CacheIsolationError(
                f"Invalid per-variant posttest counts for ({rec.get('source_id')}, {vid}): "
                f"n_scored={n_scored} (expected {expected_k}), n_tech_failed={n_tf}, overflow={vm.get('overflow_failed')}"
            )
        if not (0 <= n_corr <= n_scored):
            raise CacheIsolationError(f"Out-of-range n_correct_hybrid={n_corr} for ({rec.get('source_id')}, {vid})")
        p_post = float(n_corr) / float(n_scored)
        if vid == "author_transfer":
            au_post_acc = p_post
        else:
            sb_post_acc[vid] = p_post
        pt_tot += n_scored
        pt_unp += int(vm.get("n_grader_unparseable", 0))
        pt_nob += int(vm.get("n_missing_boxed", 0))

    recomputed = compute_dialogue_line_metrics(
        student_pretest_by_key=pretest_map,
        source_id=str(rec["source_id"]),
        selfbuilt_post_acc=sb_post_acc,
        author_post_acc=au_post_acc,
    )
    out = dict(rec)
    out.update(recomputed)
    out["posttest_total_attempts"] = pt_tot
    out["posttest_grader_unparseable_attempts"] = pt_unp
    out["posttest_missing_boxed_attempts"] = pt_nob
    out["posttest_overflow_failures"] = 0
    return out


def validate_and_load_reeval_resume_map(
    *,
    out_jsonl: Path,
    frozen_map: Mapping[tuple[str, str, int], Mapping[str, Any]],
    pretest_map: Mapping[tuple[str, str], Mapping[str, Any]],
    expected_variants_by_problem: Mapping[str, set[str]],
    expected_student_id: str,
    expected_revision: str,
    expected_template_hash: str,
    expected_sampling_hash: str,
    expected_teacher_hashes: Mapping[str, str],
    expected_k: int = POSTTEST_K_SAMPLES,
) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Load resumable re-eval records with strict frozen-transcript, schema, and per-variant checks.

    Rejects:
      - Any old cache lacking `reeval_schema_version == REEVAL_SCHEMA_VERSION` or `per_variant_posttest`
      - Any record whose `transcript_sha256` disagrees with the frozen Stage 2 classroom record
      - Any record with incomplete per-variant counts (`n_scored != 16` or `n_tech_failed != 0`)
      - Any record whose `classroom_batch_tag` disagrees with the frozen classroom record
    Recomputes line metrics from `per_variant_posttest` on every resumed record.
    """
    raw_map = load_resumable_dialogue_map(
        [out_jsonl],
        expected_student_id=expected_student_id,
        expected_revision=expected_revision,
        expected_template_hash=expected_template_hash,
        expected_sampling_hash=expected_sampling_hash,
        expected_teacher_hashes=expected_teacher_hashes,
    )
    validated: dict[tuple[str, str, int], dict[str, Any]] = {}
    for key, rec in raw_map.items():
        if key not in frozen_map:
            raise CacheIsolationError(f"Resumed key {key} not found in frozen Stage 2 classroom map")
        src_rec = frozen_map[key]
        if rec.get("reeval_schema_version") != REEVAL_SCHEMA_VERSION:
            raise CacheIsolationError(
                f"Old/incompatible reeval cache on {key}: schema={rec.get('reeval_schema_version')!r} != {REEVAL_SCHEMA_VERSION!r}"
            )
        if rec.get("gate_stripped_think") is not True:
            raise CacheIsolationError(f"Resumed record {key} missing gate_stripped_think=True")
        if rec.get("transcript_sha256") != src_rec.get("transcript_sha256"):
            raise CacheIsolationError(
                f"Resumed record {key} transcript_sha256={rec.get('transcript_sha256')!r} "
                f"!= frozen classroom {src_rec.get('transcript_sha256')!r}"
            )
        expected_cls_btag = str(src_rec.get("batch_tag", ""))
        if expected_cls_btag and rec.get("classroom_batch_tag") != expected_cls_btag:
            raise CacheIsolationError(
                f"Resumed record {key} classroom_batch_tag={rec.get('classroom_batch_tag')!r} != frozen {expected_cls_btag!r}"
            )
        sid = key[1]
        validated[key] = recompute_record_metrics_from_per_variant(
            rec=rec,
            pretest_map=pretest_map,
            expected_variant_ids=expected_variants_by_problem[sid],
            expected_k=expected_k,
        )
    return validated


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
    expected_variants_by_problem: dict[str, set[str]] = {
        str(p["source_id"]): {str(v["variant_id"]) for v in p["selfbuilt_variants"]} | {"author_transfer"}
        for p in ds["problems"]
    }
    expected_keys = {
        (sid, vid) for sid, vids in expected_variants_by_problem.items() for vid in vids
    }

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

    # Strict validated resume map for re-eval output
    tr_dir = out_dir / "transcripts"
    tr_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(tr_dir, 0o700)
    out_jsonl = tr_dir / f"dialogues_{REEVAL_BATCH_TAG}.jsonl"
    done_map = validate_and_load_reeval_resume_map(
        out_jsonl=out_jsonl,
        frozen_map=frozen_map,
        pretest_map=pretest_map,
        expected_variants_by_problem=expected_variants_by_problem,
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

    # Interleave all 3 teachers (A7, A4, A1) in ONE same posttest batch by slot -> problem -> teacher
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

            # 2. Re-run hidden-teacher posttest across all variants with strict 16-valid-grades rule
            per_variant_posttest: dict[str, dict[str, Any]] = {}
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
                    raise RuntimeError(
                        f"Posttest context overflow on {key}/{vid}: {nt}+{STUDENT_POSTTEST_MAX_TOKENS}>{STUDENT_MAX_MODEL_LEN}"
                    )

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
                # Strict grading: re-grades technical failures on original responses; aborts if unresolved
                v_res = await grade_posttest_attempts_strict(
                    grader=gr,
                    problem=v_prob,
                    answer=v_ans,
                    responses=pt_texts,
                    expected_k=POSTTEST_K_SAMPLES,
                )
                calls += int(v_res.get("regrade_attempts", 0))
                per_variant_posttest[vid] = v_res

            base_rec = {
                **{k: src_rec[k] for k in (
                    "student_id", "student_revision", "template_config_hash", "sampling_config_hash",
                    "dataset_version", "student_slug", "teacher_id", "teacher_config_hash",
                    "source_id", "slot_idx", "teacher_turns", "student_turns", "blanked_turns",
                    "eoc_used", "orig_solved", "finish_reason", "transcript_sha256", "transcript",
                )},
                "reeval_schema_version": REEVAL_SCHEMA_VERSION,
                "classroom_batch_tag": str(src_rec.get("batch_tag", "")),
                "posttest_batch_tag": REEVAL_BATCH_TAG,
                "batch_tag": str(src_rec.get("batch_tag", "")),
                "teaching_gate": gate_res.get("teaching", "UNKNOWN"),
                "no_leak_gate": gate_res.get("no_leak", "UNKNOWN"),
                "gate_stripped_think": True,
                "per_variant_posttest": per_variant_posttest,
                "calls": calls,
                "failures": failures,
                "max_prompt_tokens": max_ptok,
                "over_12288_count": o12,
                "over_16384_count": o16,
            }
            out_rec = recompute_record_metrics_from_per_variant(
                rec=base_rec,
                pretest_map=pretest_map,
                expected_variant_ids=expected_variants_by_problem[sid],
            )
            async with write_lock:
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                os.chmod(out_jsonl, 0o600)
                done_map[key] = out_rec

    await asyncio.gather(*[_reeval_one(i, k) for i, k in enumerate(ordered_keys)])

    # Re-validate every record from per_variant_posttest & assert exact per-teacher (17,792) and per-student (53,376) counts
    recomputed_records = [
        recompute_record_metrics_from_per_variant(
            rec=rec,
            pretest_map=pretest_map,
            expected_variant_ids=expected_variants_by_problem[key[1]],
        )
        for key, rec in sorted(done_map.items())
    ]
    pt_by_teacher = {
        tid: sum(int(r["posttest_total_attempts"]) for r in recomputed_records if r["teacher_id"] == tid)
        for tid in ("A7", "A4", "A1")
    }
    for tid, cnt in pt_by_teacher.items():
        if cnt != EXPECTED_POSTTEST_ATTEMPTS_PER_TEACHER:
            raise ValueError(
                f"Expected {EXPECTED_POSTTEST_ATTEMPTS_PER_TEACHER} valid posttest attempts for {slug}/{tid}, got {cnt}"
            )
    total_pt_att = sum(pt_by_teacher.values())
    if total_pt_att != EXPECTED_POSTTEST_ATTEMPTS_PER_STUDENT:
        raise ValueError(
            f"Expected {EXPECTED_POSTTEST_ATTEMPTS_PER_STUDENT} posttest attempts for {slug}, got {total_pt_att}"
        )

    summary = build_stage2_student_summary(
        student_slug=slug,
        pretest_records=list(pretest_map.values()),
        dialogue_records=recomputed_records,
    )
    summary["reeval_schema_version"] = REEVAL_SCHEMA_VERSION
    summary["classroom_batch_note"] = (
        "Classroom batching preserved from frozen Stage 2 (A7+A4 same_batch, A1 cross_batch); "
        "posttest & stripped-think Qwen4 gates re-evaluated in ONE same batch for A7/A4/A1."
    )
    summary["posttest_attempts_per_teacher"] = pt_by_teacher
    summary["reeval_wall_seconds"] = round(time.perf_counter() - t0, 2)
    sum_p = out_dir / f"stage2_reeval_summary_{slug}.json"
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(sum_p, 0o600)

    p = summary["paired_contrasts"]["A7_minus_A4_primary"]
    print("status: T075_STAGE2_REEVAL_STUDENT_OK")
    print("rc: 0")
    print(f"student_slug: {slug}")
    print(f"posttest_attempts_per_teacher: {json.dumps(pt_by_teacher, sort_keys=True)}")
    print(f"posttest_total_attempts: {total_pt_att}")
    print(f"primary_reading: {summary['primary_reading_card_v2']}")
    print(f"A7_minus_A4_selfbuilt_gw: {p['selfbuilt_gw']['diff']:.6f} [{p['selfbuilt_gw']['ci_low']:.6f}, {p['selfbuilt_gw']['ci_high']:.6f}]")
    print(f"A7_minus_A4_author_g: {p['author_g']['diff']:.6f} [{p['author_g']['ci_low']:.6f}, {p['author_g']['ci_high']:.6f}]")
    print(f"tech_fail_rate: {summary['telemetry']['tech_fail_rate']}")
    print(f"wall_seconds: {summary['reeval_wall_seconds']}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="T-075 frozen-transcript Stage 2 posttest + gate re-evaluation (v11)")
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
