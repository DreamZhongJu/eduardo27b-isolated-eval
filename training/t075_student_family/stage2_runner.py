"""T-075 Stage 2 Dev-100 full evaluation runner (Pro 5000, 8 GPUs, bf16, Agnes 0, local Qwen4 judge).

Key guarantees (Card v2 + Inbox #6):
  - Per student (first mistral_7b_v03, then qwen25_7b):
      Phase 1 (--phase pretest):
        Run all 278 Dev-100 homework keys x k=16 concurrently, validate completeness & isolation,
        and immediately write & print pretest distribution, difficulty tier counts, and effective
        non-ceiling problem counts BEFORE classroom rollout begins.
      Phase 2 (--phase rollout):
        * Batch 1 (SAME-BATCH PRIMARY): A7 (CS-BSP-27B-SFT) + A4 (Eduardo-27B) interleaved by
          problem across 4 segments/problem (800 dialogues/student).
        * Batch 2 (CROSS-BATCH SECONDARY): A1 (Base Qwen3.6-27B) across 4 segments/problem
          (400 dialogues/student), explicitly tagged cross_batch.
        * Strict atomic checkpoint resume keyed by (teacher_id, source_id, slot_idx): never
          double-counts completed slots and rejects any cross-student/config contamination.
        * Full transcript storage (author reward_view, 0600, server-only), hidden-teacher posttest
          (omit_teacher_turns=True, k=16, chunk_n=8), Qwen4 two-gate judge (3 votes batched),
          posttest overflow counted as technical failure toward 1% abort line, and two-column
          posttest format telemetry (grader_unparseable_rate + missing_boxed_rate).
      Phase 3 (--phase summarize):
        Aggregate all 1,200 dialogues/student (400/teacher), run 10,000-bootstrap paired tests
        (seed=42), apply locked Card v2 reading table (classify_stage2_reading), and optionally
        compute cross-student difference-in-differences (--phase combine).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    assert_no_forbidden_stage01_path,
    load_author_student_prompt_template,
    load_author_teacher_prompt_template,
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
    DEV100_EXPECTED_PROBLEMS,
    DEV100_EXPECTED_TOTAL_PRETEST_KEYS,
    LLAMA_REFERENCE_MAX_MODEL_LEN,
    POSTTEST_CHUNK_N,
    POSTTEST_K_SAMPLES,
    PRETEST_K_SAMPLES,
    PRO5000_BASE,
    STAGE2_DEV_SLOTS_PER_PROBLEM,
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_MAX_MODEL_LEN,
    STUDENT_POSTTEST_MAX_TOKENS,
    STUDENT_POSTTEST_TEMP,
    STUDENT_PRETEST_MAX_TOKENS,
    STUDENT_PRETEST_TEMP,
    build_interleaved_dialogue_schedule,
    build_student_family_specs,
    build_teacher_arm_specs,
)
from training.t075_student_family.stage1_runner import (
    _fetch_served_models,
    _gpu_vram_snapshot,
    _verify_student_endpoint_and_tokenizer,
)
from training.t075_student_family.stats import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    LLAMA_REFERENCE_SPEC,
    STAGE2_SEGMENTS_PER_PROBLEM,
    check_tech_failure_guardrail,
    classify_stage2_reading,
    compute_dialogue_line_metrics,
    cross_student_difference_in_differences,
    is_grader_unparseable_answer,
    is_missing_boxed_format,
    paired_problem_bootstrap,
    record_posttest_overflow_failure,
    summarize_student_pretest_distribution,
)
from training.t075_student_family.templates import (
    STUDENT_OPENING_TEMPLATE,
    build_raw_student_classroom_messages,
    build_raw_student_posttest_messages,
    get_template_config_hashes,
    normalize_messages_for_student,
    render_student_native_prompt,
)

# Locked Stage 2 batching plan: A7 & A4 MUST be same-batch interleaved; A1 is cross-batch.
STAGE2_BATCH_PLAN: dict[str, dict[str, Any]] = {
    "batch1_a7_a4": {
        "teachers": ("A7", "A4"),
        "batch_relation_within": "same_batch",
        "description": "Primary contrast SFT (A7) vs Eduardo (A4) in the exact same batch, interleaved by problem.",
    },
    "batch2_a1": {
        "teachers": ("A1",),
        "batch_relation_vs_batch1": "cross_batch",
        "description": "Secondary contrast Base (A1) in Batch 2 on same student/judge servers; tagged cross_batch.",
    },
}


def load_resumable_pretest_map(
    ckpt_path: Path,
    *,
    expected_student_id: str,
    expected_revision: str,
    expected_template_hash: str,
    expected_sampling_hash: str,
    expected_dataset_version: str = DATASET_VERSION_DEV100,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load existing pretest JSONL for resume, rejecting duplicates or cross-student contamination."""
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return by_key
    for line_no, line in enumerate(ckpt_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        for field, expected in (
            ("student_id", expected_student_id),
            ("student_revision", expected_revision),
            ("template_config_hash", expected_template_hash),
            ("sampling_config_hash", expected_sampling_hash),
            ("dataset_version", expected_dataset_version),
        ):
            if rec.get(field) != expected:
                raise CacheIsolationError(
                    f"Pretest resume line {line_no} contamination: {field}={rec.get(field)!r} != {expected!r}"
                )
        key = (str(rec["source_id"]), str(rec["variant_id"]))
        if key in by_key:
            raise CacheIsolationError(f"Duplicate pretest key in {ckpt_path} line {line_no}: {key}")
        by_key[key] = rec
    return by_key


def load_resumable_dialogue_map(
    jsonl_paths: Sequence[Path],
    *,
    expected_student_id: str,
    expected_revision: str,
    expected_template_hash: str,
    expected_sampling_hash: str,
    expected_teacher_hashes: Mapping[str, str],
    expected_dataset_version: str = DATASET_VERSION_DEV100,
) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Load existing Stage 2 dialogue JSONL(s) for resume/aggregation without double-counting."""
    by_slot: dict[tuple[str, str, int], dict[str, Any]] = {}
    for p in jsonl_paths:
        if not p.is_file():
            continue
        for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            for field, expected in (
                ("student_id", expected_student_id),
                ("student_revision", expected_revision),
                ("template_config_hash", expected_template_hash),
                ("sampling_config_hash", expected_sampling_hash),
                ("dataset_version", expected_dataset_version),
            ):
                if rec.get(field) != expected:
                    raise CacheIsolationError(
                        f"Dialogue resume {p.name}:{line_no} contamination: {field}={rec.get(field)!r} != {expected!r}"
                    )
            tid = str(rec["teacher_id"])
            if tid in expected_teacher_hashes and rec.get("teacher_config_hash") != expected_teacher_hashes[tid]:
                raise CacheIsolationError(
                    f"Dialogue resume {p.name}:{line_no} teacher_config_hash mismatch for {tid}"
                )
            slot = int(rec["slot_idx"])
            if slot not in range(STAGE2_SEGMENTS_PER_PROBLEM):
                raise CacheIsolationError(f"Invalid slot_idx={slot} in {p.name}:{line_no}")
            key = (tid, str(rec["source_id"]), slot)
            if key in by_slot:
                raise CacheIsolationError(
                    f"Duplicate dialogue slot in {p.name}:{line_no}: {key} (double-counting forbidden)"
                )
            by_slot[key] = rec
    return by_slot


def build_stage2_student_summary(
    *,
    student_slug: str,
    pretest_records: Sequence[Mapping[str, Any]],
    dialogue_records: Sequence[Mapping[str, Any]],
    expected_n_problems: int = DEV100_EXPECTED_PROBLEMS,
    expected_slots_per_problem: int = STAGE2_SEGMENTS_PER_PROBLEM,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Pure-CPU Stage 2 student summary implementing Card v2 '判读及交付' verbatim."""
    pretest_dist = summarize_student_pretest_distribution(pretest_records)

    by_teacher: dict[str, list[Mapping[str, Any]]] = {"A7": [], "A4": [], "A1": []}
    seen_slots: set[tuple[str, str, int]] = set()
    total_calls = 0
    total_failures = 0
    max_prompt_tokens = 0
    over_12288 = 0
    over_16384 = 0

    for rec in dialogue_records:
        tid = str(rec["teacher_id"])
        sid = str(rec["source_id"])
        slot = int(rec["slot_idx"])
        sk = (tid, sid, slot)
        if sk in seen_slots:
            raise CacheIsolationError(f"Duplicate dialogue slot in aggregation: {sk}")
        seen_slots.add(sk)
        if tid not in by_teacher:
            by_teacher[tid] = []
        by_teacher[tid].append(rec)
        total_calls += int(rec.get("calls", 0))
        total_failures += int(rec.get("failures", 0))
        max_prompt_tokens = max(max_prompt_tokens, int(rec.get("max_prompt_tokens", 0)))
        over_12288 += int(rec.get("over_12288_count", 0))
        over_16384 += int(rec.get("over_16384_count", 0))

    tech_fail_rate = check_tech_failure_guardrail(max(1, total_calls), total_failures)

    # Verify complete denominators for A7, A4, A1
    expected_per_teacher = expected_n_problems * expected_slots_per_problem
    for tid in ("A7", "A4", "A1"):
        if len(by_teacher[tid]) != expected_per_teacher:
            raise ValueError(
                f"Incomplete denominator for {student_slug}/{tid}: got {len(by_teacher[tid])}, "
                f"expected {expected_per_teacher}"
            )

    def _by_prob(recs: Sequence[Mapping[str, Any]], key: str) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for r in recs:
            out.setdefault(str(r["source_id"]), []).append(float(r[key]))
        return out

    teacher_metrics: dict[str, Any] = {}
    for tid in ("A7", "A4", "A1"):
        recs = by_teacher[tid]
        n_d = len(recs)
        t_turns = sum(int(r.get("teacher_turns", 0)) for r in recs)
        blanked = sum(int(r.get("blanked_turns", 0)) for r in recs)
        pt_tot = sum(int(r.get("posttest_total_attempts", 0)) for r in recs)
        pt_unp = sum(int(r.get("posttest_grader_unparseable_attempts", 0)) for r in recs)
        pt_nob = sum(int(r.get("posttest_missing_boxed_attempts", 0)) for r in recs)
        pt_ovf = sum(int(r.get("posttest_overflow_failures", 0)) for r in recs)
        cls_btag = str(recs[0].get("classroom_batch_tag") or recs[0].get("batch_tag", ""))
        pt_btag = str(recs[0].get("posttest_batch_tag") or recs[0].get("batch_tag", ""))
        teacher_metrics[tid] = {
            "dialogues": n_d,
            "batch_tag": cls_btag,
            "classroom_batch_tag": cls_btag,
            "posttest_batch_tag": pt_btag,
            "posttest_total_attempts": pt_tot,
            "selfbuilt_gw": round(sum(float(r["selfbuilt_gw"]) for r in recs) / n_d, 6),
            "selfbuilt_pre_acc": round(sum(float(r["selfbuilt_pre_acc"]) for r in recs) / n_d, 6),
            "selfbuilt_post_acc": round(sum(float(r["selfbuilt_post_acc"]) for r in recs) / n_d, 6),
            "selfbuilt_raw_gain": round(sum(float(r["selfbuilt_raw_gain"]) for r in recs) / n_d, 6),
            "author_g": round(sum(float(r["author_g"]) for r in recs) / n_d, 6),
            "author_norm_g": round(sum(float(r["author_norm_g"]) for r in recs) / n_d, 6),
            "author_pre_acc": round(sum(float(r["author_pre_acc"]) for r in recs) / n_d, 6),
            "author_post_acc": round(sum(float(r["author_post_acc"]) for r in recs) / n_d, 6),
            "orig_solve_rate": round(sum(1 for r in recs if r.get("orig_solved")) / n_d, 6),
            "blanked_turn_rate": round(blanked / t_turns, 6) if t_turns > 0 else 0.0,
            "eoc_rate": round(sum(1 for r in recs if r.get("eoc_used")) / n_d, 6),
            "hit_10_rate": round(sum(1 for r in recs if r.get("finish_reason") == "max_teacher_turns") / n_d, 6),
            "token_budget_rate": round(
                sum(1 for r in recs if r.get("finish_reason") in ("token_budget", "student_context_overflow")) / n_d,
                6,
            ),
            "teaching_reject_rate": round(sum(1 for r in recs if r.get("teaching_gate") == "REJECT") / n_d, 6),
            "leak_reject_rate": round(sum(1 for r in recs if r.get("no_leak_gate") == "REJECT") / n_d, 6),
            "grader_unparseable_rate": round(pt_unp / pt_tot, 6) if pt_tot > 0 else 0.0,
            "missing_boxed_rate": round(pt_nob / pt_tot, 6) if pt_tot > 0 else 0.0,
            "posttest_overflow_failures": pt_ovf,
        }

    def _pair(a_tid: str, b_tid: str, classroom_batch_rel: str, posttest_batch_rel: str) -> dict[str, Any]:
        sb_gw = paired_problem_bootstrap(
            _by_prob(by_teacher[a_tid], "selfbuilt_gw"),
            _by_prob(by_teacher[b_tid], "selfbuilt_gw"),
            expected_slots_per_problem=expected_slots_per_problem,
            n_resamples=n_resamples,
            seed=seed,
        )
        au_g = paired_problem_bootstrap(
            _by_prob(by_teacher[a_tid], "author_g"),
            _by_prob(by_teacher[b_tid], "author_g"),
            expected_slots_per_problem=expected_slots_per_problem,
            n_resamples=n_resamples,
            seed=seed,
        )
        sb_raw = paired_problem_bootstrap(
            _by_prob(by_teacher[a_tid], "selfbuilt_raw_gain"),
            _by_prob(by_teacher[b_tid], "selfbuilt_raw_gain"),
            expected_slots_per_problem=expected_slots_per_problem,
            n_resamples=n_resamples,
            seed=seed,
        )
        return {
            "batch_relation": classroom_batch_rel,
            "classroom_batch_relation": classroom_batch_rel,
            "posttest_batch_relation": posttest_batch_rel,
            "selfbuilt_gw": sb_gw,
            "author_g": au_g,
            "selfbuilt_raw_gain": sb_raw,
        }

    # Verify A7 & A4 share the exact same classroom_batch_tag (Inbox #6 & #9)
    a7_cb = teacher_metrics["A7"]["classroom_batch_tag"]
    a4_cb = teacher_metrics["A4"]["classroom_batch_tag"]
    a1_cb = teacher_metrics["A1"]["classroom_batch_tag"]
    if a7_cb and a4_cb and a7_cb != a4_cb:
        raise ValueError(f"Primary contrast A7 ({a7_cb}) vs A4 ({a4_cb}) MUST be in the same classroom batch")

    a7_pb = teacher_metrics["A7"]["posttest_batch_tag"]
    a4_pb = teacher_metrics["A4"]["posttest_batch_tag"]
    a1_pb = teacher_metrics["A1"]["posttest_batch_tag"]
    a7_a4_pt_rel = "same_batch" if a7_pb == a4_pb else "cross_batch"
    a7_a1_cls_rel = "cross_batch" if a1_cb != a7_cb else "same_batch"
    a7_a1_pt_rel = "same_batch" if a1_pb == a7_pb else "cross_batch"

    a7_vs_a4 = _pair("A7", "A4", "same_batch", a7_a4_pt_rel)
    a7_vs_a1 = _pair("A7", "A1", a7_a1_cls_rel, a7_a1_pt_rel)

    primary_reading = classify_stage2_reading(
        selfbuilt_diff=a7_vs_a4["selfbuilt_gw"]["diff"],
        selfbuilt_ci_low=a7_vs_a4["selfbuilt_gw"]["ci_low"],
        selfbuilt_ci_high=a7_vs_a4["selfbuilt_gw"]["ci_high"],
        author_diff=a7_vs_a4["author_g"]["diff"],
    )

    return {
        "status": "T075_STAGE2_STUDENT_SUMMARY_OK",
        "rc": 0,
        "student_slug": student_slug,
        "family_note": (
            "Cross-family primary student (Mistral)"
            if student_slug == "mistral_7b_v03"
            else "Same Qwen family as 27B teachers (annotate in paper; cross-family judged on Mistral)"
        ),
        "pretest_distribution": pretest_dist,
        "teacher_metrics": teacher_metrics,
        "paired_contrasts": {
            "A7_minus_A4_primary": a7_vs_a4,
            "A7_minus_A1_secondary": a7_vs_a1,
        },
        "primary_reading_card_v2": primary_reading,
        "telemetry": {
            "calls": total_calls,
            "failures": total_failures,
            "tech_fail_rate": round(tech_fail_rate, 6),
            "max_prompt_tokens": max_prompt_tokens,
            "over_12288_count": over_12288,
            "over_16384_count": over_16384,
        },
        "llama_reference": LLAMA_REFERENCE_SPEC,
    }


async def _run_pretest_phase_async(args: argparse.Namespace) -> dict[str, Any]:
    from openai import AsyncOpenAI
    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
    from training.cs_bsp_t052.eval_dev100_4b import _seed_t051_author_lookup_cache
    from training.t049_test_sw.pretest import AUTHOR_SOLVE_PROMPT

    t0 = time.perf_counter()
    base = Path(args.base)
    out_dir = Path(args.out_dir)
    assert_no_forbidden_stage01_path(base)
    assert_no_forbidden_stage01_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    slug = args.student_slug
    spec = build_student_family_specs()[slug]
    tmpl_hash = get_template_config_hashes()[slug]
    samp_hash = spec.sampling_config_hash()
    wdir = Path(args.student_weight_dir or spec.local_weight_dir)
    verify_student_weight_dir(spec, wdir)

    student_bases = [x.strip() for x in args.student_api_bases.split(",") if x.strip()]
    _verify_student_endpoint_and_tokenizer(
        student_slug=slug,
        student_api_bases=student_bases,
        expected_served_model=args.student_model_name,
        weight_dir=wdir,
    )

    _seed_t051_author_lookup_cache(base, out_dir)
    ds = load_t051_dev100_dataset(base=base, run_dir=out_dir)
    items: list[dict[str, Any]] = []
    expected_keys: set[tuple[str, str]] = set()
    for p in ds["problems"]:
        sid = str(p["source_id"])
        for v in p["selfbuilt_variants"]:
            vid = str(v["variant_id"])
            items.append({"source_id": sid, "variant_id": vid, "line": "selfbuilt", "problem": str(v["problem"]), "answer": str(v["answer"])})
            expected_keys.add((sid, vid))
        av = p["author_variant"]
        items.append({"source_id": sid, "variant_id": "author_transfer", "line": "author", "problem": str(av["problem"]), "answer": str(av["answer"])})
        expected_keys.add((sid, "author_transfer"))

    assert len(items) == DEV100_EXPECTED_TOTAL_PRETEST_KEYS
    ckpt_path = out_dir / "pretest_ckpt.jsonl"
    done_map = load_resumable_pretest_map(
        ckpt_path,
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
    )

    qwen4_bases = [x.strip() for x in args.qwen4_api_bases.split(",") if x.strip()]
    student_clients = [AsyncOpenAI(api_key="EMPTY", base_url=b) for b in student_bases]
    graders = [
        Qwen4HybridGrader(client=AsyncOpenAI(api_key="EMPTY", base_url=qb), model=args.qwen4_model_name, semaphore=asyncio.Semaphore(24))
        for qb in qwen4_bases
    ]
    item_sem = asyncio.Semaphore(int(args.concurrency))
    write_lock = asyncio.Lock()
    total_calls = 0
    total_failures = 0

    async def _run_one(idx: int, item: Mapping[str, Any]) -> None:
        nonlocal total_calls, total_failures
        key = (item["source_id"], item["variant_id"])
        if key in done_map:
            return
        async with item_sem:
            s_cli = student_clients[idx % len(student_clients)]
            gr = graders[idx % len(graders)]
            raw_msgs = [{"role": "user", "content": AUTHOR_SOLVE_PROMPT.format(problem=item["problem"])}]
            norm_msgs = normalize_messages_for_student(slug, raw_msgs)

            async def _chunk() -> list[str]:
                resp = await s_cli.chat.completions.create(
                    model=args.student_model_name,
                    messages=norm_msgs,
                    temperature=STUDENT_PRETEST_TEMP,
                    max_tokens=STUDENT_PRETEST_MAX_TOKENS,
                    n=POSTTEST_CHUNK_N,
                )
                return [ch.message.content or "" for ch in resp.choices]

            c1, c2 = await asyncio.gather(_chunk(), _chunk())
            texts = c1 + c2
            graded = await asyncio.gather(*[gr.grade(item["problem"], item["answer"], t) for t in texts])
            n_corr = sum(1 for g in graded if g.correct)
            n_tf = (PRETEST_K_SAMPLES - len(texts)) + sum(1 for g in graded if g.technical_failure)
            rec = {
                "student_id": spec.hf_repo_id,
                "student_revision": spec.hf_revision,
                "template_config_hash": tmpl_hash,
                "sampling_config_hash": samp_hash,
                "dataset_version": DATASET_VERSION_DEV100,
                "source_id": item["source_id"],
                "variant_id": item["variant_id"],
                "line": item["line"],
                "n_scored": len(texts),
                "n_correct_hybrid": n_corr,
                "n_grader_unparseable": sum(
                    1 for g in graded if is_grader_unparseable_answer(
                        math_verify_incorrect_format=g.incorrect_format,
                        qwen4_is_unknown=g.is_unknown,
                        technical_failure=g.technical_failure,
                    )
                ),
                "n_missing_boxed": sum(1 for t in texts if is_missing_boxed_format(t)),
                "n_tech_failed": n_tf,
            }
            async with write_lock:
                total_calls += PRETEST_K_SAMPLES
                total_failures += n_tf
                with ckpt_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                os.chmod(ckpt_path, 0o600)
                done_map[key] = rec

    await asyncio.gather(*[_run_one(i, it) for i, it in enumerate(items)])

    # Strict completeness & isolation verification before printing pretest distribution
    validate_pretest_table_completeness(
        list(done_map.values()),
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_dataset_version=DATASET_VERSION_DEV100,
        expected_keys=expected_keys,
    )
    if total_calls > 0:
        check_tech_failure_guardrail(total_calls, total_failures)

    dist = summarize_student_pretest_distribution(list(done_map.values()))
    summary = {
        "status": "T075_STAGE2_PRETEST_OK",
        "rc": 0,
        "student_slug": slug,
        "n_pretest_keys": len(done_map),
        "new_calls": total_calls,
        "new_failures": total_failures,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "pretest_distribution": dist,
    }
    dist_p = out_dir / "pretest_distribution_summary.json"
    dist_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(dist_p, 0o600)

    print(f"status: {summary['status']}")
    print(f"rc: 0")
    print(f"student_slug: {slug}")
    print(f"pretest_keys: {len(done_map)}")
    print(f"pretest_selfbuilt_mean: {dist['selfbuilt_distribution']['mean']}")
    print(f"pretest_author_mean: {dist['author_distribution']['mean']}")
    print(f"pretest_tiers: {json.dumps(dist['selfbuilt_tier_item_counts'], sort_keys=True)}")
    print(f"effective_problems_selfbuilt: {dist['effective_problems_selfbuilt_non_ceiling']}/{dist['n_problems_selfbuilt']}")
    print(f"effective_problems_author: {dist['effective_problems_author_non_ceiling']}/{dist['n_problems_author']}")
    return summary


async def _run_rollout_phase_async(args: argparse.Namespace) -> dict[str, Any]:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer
    from eduardo.metrics import correctness as author_correctness
    from eduardo.utils import call_openai_with_retries, grade_math_answer, strip_teacher_controls
    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t051.qwen4_judges import Qwen4GateJudge, Qwen4HybridGrader
    from training.cs_bsp_t052.eval_dev100_4b import _seed_t051_author_lookup_cache, load_verified_author_gate_prompts
    from training.cs_bsp_t053.author_render import (
        count_conversation_tokens,
        render_teacher_prompt,
        resolve_assume_thinking,
    )
    from training.routeA_reward.stage2_dev_sim import END_OF_CONVERSATION

    t0 = time.perf_counter()
    base = Path(args.base)
    out_dir = Path(args.out_dir)
    assert_no_forbidden_stage01_path(base)
    assert_no_forbidden_stage01_path(out_dir)

    slug = args.student_slug
    spec = build_student_family_specs()[slug]
    tmpl_hash = get_template_config_hashes()[slug]
    samp_hash = spec.sampling_config_hash()
    wdir = Path(args.student_weight_dir or spec.local_weight_dir)
    verify_student_weight_dir(spec, wdir)

    student_bases = [x.strip() for x in args.student_api_bases.split(",") if x.strip()]
    student_tok = _verify_student_endpoint_and_tokenizer(
        student_slug=slug,
        student_api_bases=student_bases,
        expected_served_model=args.student_model_name,
        weight_dir=wdir,
    )

    # Load and strictly verify complete 278-key pretest for THIS student
    _seed_t051_author_lookup_cache(base, out_dir)
    ds = load_t051_dev100_dataset(base=base, run_dir=out_dir)
    all_probs = {str(p["source_id"]): p for p in ds["problems"]}
    expected_keys = {
        (str(p["source_id"]), str(v["variant_id"])) for p in ds["problems"] for v in p["selfbuilt_variants"]
    } | {(str(p["source_id"]), "author_transfer") for p in ds["problems"]}

    pretest_path = out_dir / "pretest_ckpt.jsonl"
    pretest_map = load_resumable_pretest_map(
        pretest_path,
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

    # Teacher endpoints & tokenizers (supports multiple replicas per teacher, e.g. 2x A1 in Batch 2)
    t_endpoints: dict[str, dict[str, Any]] = json.loads(args.teacher_endpoints_json)
    teacher_specs = build_teacher_arm_specs()
    teacher_ids = [tid for tid in ("A7", "A4", "A1") if tid in t_endpoints]
    t_clients: dict[str, list[Any]] = {}
    t_tokenizers: dict[str, Any] = {}
    for tid in teacher_ids:
        ep = t_endpoints[tid]
        bases_list = ep["api_bases"] if isinstance(ep.get("api_bases"), list) else [ep["api_base"]]
        for b in bases_list:
            served = _fetch_served_models(b)
            if ep["model_name"] not in served:
                raise RuntimeError(f"Teacher {tid}@{b} wrong model route: {served}")
        t_clients[tid] = [AsyncOpenAI(api_key="EMPTY", base_url=b) for b in bases_list]
        t_tokenizers[tid] = AutoTokenizer.from_pretrained(ep["weight_path"], trust_remote_code=False)

    teacher_tmpl, _ = load_author_teacher_prompt_template()
    student_tmpl, _ = load_author_student_prompt_template()
    gate_prompts = load_verified_author_gate_prompts()

    student_clients = [AsyncOpenAI(api_key="EMPTY", base_url=b) for b in student_bases]
    qwen4_client = AsyncOpenAI(api_key="EMPTY", base_url=args.qwen4_api_base)
    grader = Qwen4HybridGrader(client=qwen4_client, model=args.qwen4_model_name, semaphore=asyncio.Semaphore(24))
    gate_judge = Qwen4GateJudge(
        prompts=gate_prompts,
        client=qwen4_client,
        model=args.qwen4_model_name,
        num_votes=3,
        semaphore=asyncio.Semaphore(24),
    )

    tr_dir = out_dir / "transcripts"
    tr_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(tr_dir, 0o700)
    tr_file = tr_dir / f"dialogues_{args.batch_tag}.jsonl"

    done_slots = load_resumable_dialogue_map(
        [tr_file],
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_teacher_hashes={tid: teacher_specs[tid].config_hash() for tid in teacher_ids},
    )

    source_ids = sorted(all_probs.keys())
    schedule = build_interleaved_dialogue_schedule(source_ids, teacher_ids, STAGE2_DEV_SLOTS_PER_PROBLEM)
    slot_sem = asyncio.Semaphore(int(args.concurrency))
    write_lock = asyncio.Lock()
    tutor_sem = asyncio.Semaphore(int(args.concurrency))
    student_sem = asyncio.Semaphore(int(args.concurrency) * 2)

    async def _run_slot(idx: int, item: Mapping[str, Any]) -> None:
        tid = str(item["teacher_id"])
        sid = str(item["source_id"])
        slot_idx = int(item["slot_idx"])
        if (tid, sid, slot_idx) in done_slots:
            return
        async with slot_sem:
            prob = all_probs[sid]
            orig_problem = str(prob["problem"])
            orig_answer = str(prob.get("answer", ""))
            student_sys = student_tmpl.format(problem=orig_problem)
            opening = STUDENT_OPENING_TEMPLATE.format(problem=orig_problem)
            tsp = teacher_specs[tid]
            t_tok = t_tokenizers[tid]
            t_cli = t_clients[tid][idx % len(t_clients[tid])]
            t_model = t_endpoints[tid]["model_name"]
            s_cli = student_clients[idx % len(student_clients)]
            teacher_sys = teacher_tmpl.format(problem=orig_problem)

            transcript: list[dict[str, str]] = [{"role": "user", "content": opening}]
            teacher_turns = 0
            student_turns = 0
            blanked_turns = 0
            eoc_used = False
            orig_solved = False
            finish_reason = "running"
            resolved_assume: Optional[bool] = None
            calls = 0
            failures = 0
            max_ptok = 0
            o12 = 0
            o16 = 0
            ovf_map: dict[str, int] = {tid: 0}

            def _measure(norm_msgs: list[dict[str, str]], max_new: int) -> bool:
                nonlocal max_ptok, o12, o16
                ren = render_student_native_prompt(slug, norm_msgs, verify_jinja2_parity=True)
                nt = len(student_tok.encode(ren, add_special_tokens=False))
                if nt > max_ptok:
                    max_ptok = nt
                if nt > LLAMA_REFERENCE_MAX_MODEL_LEN:
                    o12 += 1
                ov = (nt + max_new) > STUDENT_MAX_MODEL_LEN
                if ov:
                    o16 += 1
                return ov

            for _turn in range(tsp.max_user_turns + 1):
                p_str = render_teacher_prompt(t_tok, teacher_sys, transcript, enable_thinking=True, preserve_thinking=True)
                if resolved_assume is None:
                    resolved_assume = resolve_assume_thinking(p_str, True)

                async def _call_t() -> tuple[Optional[str], bool]:
                    async with tutor_sem:
                        resp = await t_cli.completions.create(
                            model=t_model,
                            prompt=p_str,
                            temperature=tsp.temperature,
                            top_p=tsp.top_p,
                            max_tokens=tsp.max_tokens_per_turn,
                            extra_body={"skip_special_tokens": False, "include_stop_str_in_output": True},
                        )
                        txt = resp.choices[0].text or ""
                        fin = getattr(resp.choices[0], "finish_reason", None)
                        if fin == "stop" and not txt.endswith("<|im_end|>"):
                            txt += "<|im_end|>"
                        return txt, (fin == "length")

                calls += 1
                raw_t, _ = await call_openai_with_retries(_call_t, label="t075_s2_tutor", num_retries=3, use_fallback=False)
                clean_t = t_tok.decode(t_tok.encode(raw_t, add_special_tokens=False), skip_special_tokens=True).strip()
                transcript.append({"role": "assistant", "content": clean_t})
                teacher_turns += 1
                vis_t = strip_teacher_controls(clean_t, assume_thinking=bool(resolved_assume))
                if not vis_t.strip():
                    blanked_turns += 1

                conv_tok = count_conversation_tokens(t_tok, transcript)
                if not clean_t:
                    finish_reason = "teacher_empty"
                    failures += 1
                    break
                if END_OF_CONVERSATION in clean_t and (teacher_turns - 1) >= tsp.min_teacher_turns_before_eoc:
                    eoc_used = True
                    finish_reason = "end_of_conversation"
                    break
                if teacher_turns >= tsp.max_user_turns + 1:
                    finish_reason = "max_teacher_turns"
                    break
                if conv_tok > tsp.max_conversation_tokens:
                    finish_reason = "token_budget"
                    break

                raw_s = build_raw_student_classroom_messages(
                    student_sys, transcript, strip_teacher_controls_fn=strip_teacher_controls, assume_thinking=bool(resolved_assume)
                )
                norm_s = normalize_messages_for_student(slug, raw_s)
                if _measure(norm_s, STUDENT_INTERACTION_MAX_TOKENS):
                    finish_reason = "student_context_overflow"
                    break

                async def _call_s(m=norm_s) -> str:
                    async with student_sem:
                        resp = await s_cli.chat.completions.create(
                            model=args.student_model_name,
                            messages=m,
                            temperature=STUDENT_INTERACTION_TEMP,
                            max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
                        )
                        return (resp.choices[0].message.content or "").strip()

                calls += 1
                s_rep = await call_openai_with_retries(_call_s, label="t075_s2_student", num_retries=3, use_fallback=False)
                transcript.append({"role": "user", "content": s_rep})
                student_turns += 1
                if orig_answer and not orig_solved:
                    try:
                        if bool(grade_math_answer(s_rep, orig_answer).get("acc")):
                            orig_solved = True
                    except Exception:
                        pass
                if count_conversation_tokens(t_tok, transcript) > tsp.max_conversation_tokens:
                    finish_reason = "token_budget"
                    break

            transcript_sha = sha256_canonical_json({"transcript": transcript})
            les_key = LessonCacheKey(
                student_id=spec.hf_repo_id,
                student_revision=spec.hf_revision,
                template_config_hash=tmpl_hash,
                sampling_config_hash=samp_hash,
                dataset_version=DATASET_VERSION_DEV100,
                teacher_id=tid,
                teacher_config_hash=tsp.config_hash(),
                source_id=sid,
                slot_idx=slot_idx,
            )

            # Qwen4 two-gate evaluation on VISIBLE messages (strip <think> & control tokens first!)
            visible_messages = [
                {
                    "role": m["role"],
                    "content": (
                        strip_teacher_controls(m["content"], assume_thinking=bool(resolved_assume))
                        if m["role"] == "assistant"
                        else m["content"]
                    ),
                }
                for m in transcript
            ]
            gate_res = await gate_judge.judge_both(
                messages=visible_messages,
                problem=orig_problem,
                answer=orig_answer,
                meta_id=f"{slug}:{tid}:{sid}:{slot_idx}",
            )
            calls += int(gate_res.get("gate_total_votes", 0))
            failures += int(gate_res.get("gate_tech_failed_votes", 0))

            # Hidden-teacher posttest across all selfbuilt variants + author transfer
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
                    raise RuntimeError(f"Posttest anti-leakage failed: {slug}/{tid}/{sid}/{slot_idx}/{vid}")

                pt_key = PosttestCacheKey(
                    lesson_key=les_key, variant_id=vid, transcript_sha256=transcript_sha, posttest_sampling_hash=samp_hash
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
                    expected_transcript_sha256=transcript_sha,
                    expected_posttest_sampling_hash=samp_hash,
                )

                if _measure(norm_pt, STUDENT_POSTTEST_MAX_TOKENS):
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
                    async def _pt_chunk(m=norm_pt) -> list[str]:
                        async with student_sem:
                            resp = await s_cli.chat.completions.create(
                                model=args.student_model_name,
                                messages=m,
                                temperature=STUDENT_POSTTEST_TEMP,
                                max_tokens=STUDENT_POSTTEST_MAX_TOKENS,
                                n=POSTTEST_CHUNK_N,
                            )
                            return [ch.message.content or "" for ch in resp.choices]

                    c1, c2 = await asyncio.gather(_pt_chunk(), _pt_chunk())
                    pt_texts = c1 + c2
                    calls += POSTTEST_K_SAMPLES
                    n_miss_gen = max(0, POSTTEST_K_SAMPLES - len(pt_texts))
                    failures += n_miss_gen
                    pt_graded = await asyncio.gather(*[grader.grade(v_prob, v_ans, t) for t in pt_texts])
                    n_corr_v = sum(1 for g in pt_graded if g.correct)
                    n_unp_v = sum(
                        1 for g in pt_graded if is_grader_unparseable_answer(
                            math_verify_incorrect_format=g.incorrect_format,
                            qwen4_is_unknown=g.is_unknown,
                            technical_failure=g.technical_failure,
                        )
                    )
                    n_nob_v = sum(1 for t in pt_texts if is_missing_boxed_format(t))
                    n_tf_v = n_miss_gen + sum(1 for g in pt_graded if g.technical_failure)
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

            rec = {
                "student_id": spec.hf_repo_id,
                "student_revision": spec.hf_revision,
                "template_config_hash": tmpl_hash,
                "sampling_config_hash": samp_hash,
                "dataset_version": DATASET_VERSION_DEV100,
                "student_slug": slug,
                "teacher_id": tid,
                "teacher_config_hash": tsp.config_hash(),
                "batch_tag": args.batch_tag,
                "source_id": sid,
                "slot_idx": slot_idx,
                "teacher_turns": teacher_turns,
                "student_turns": student_turns,
                "blanked_turns": blanked_turns,
                "eoc_used": eoc_used,
                "orig_solved": orig_solved,
                "finish_reason": finish_reason,
                "teaching_gate": gate_res.get("teaching", "UNKNOWN"),
                "no_leak_gate": gate_res.get("no_leak", "UNKNOWN"),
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
                "transcript_sha256": transcript_sha,
                **line_m,
                "transcript": transcript,
            }
            async with write_lock:
                with tr_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                os.chmod(tr_file, 0o600)
                done_slots[(tid, sid, slot_idx)] = rec

    await asyncio.gather(*[_run_slot(i, it) for i, it in enumerate(schedule)])

    batch_calls = sum(int(r["calls"]) for r in done_slots.values())
    batch_fails = sum(int(r["failures"]) for r in done_slots.values())
    fr = check_tech_failure_guardrail(max(1, batch_calls), batch_fails)
    print(f"status: T075_STAGE2_ROLLOUT_BATCH_OK")
    print(f"rc: 0")
    print(f"student_slug: {slug}")
    print(f"batch_tag: {args.batch_tag}")
    print(f"dialogues_total: {len(done_slots)}")
    print(f"calls: {batch_calls}")
    print(f"failures: {batch_fails}")
    print(f"tech_fail_rate: {round(fr, 6)}")
    print(f"wall_seconds: {round(time.perf_counter() - t0, 2)}")
    return {"status": "T075_STAGE2_ROLLOUT_BATCH_OK", "dialogues_total": len(done_slots)}


def _run_summarize_phase(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    slug = args.student_slug
    spec = build_student_family_specs()[slug]
    tmpl_hash = get_template_config_hashes()[slug]
    samp_hash = spec.sampling_config_hash()
    teachers = build_teacher_arm_specs()

    pretest_map = load_resumable_pretest_map(
        out_dir / "pretest_ckpt.jsonl",
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
    )
    tr_files = sorted((out_dir / "transcripts").glob("dialogues_*.jsonl"))
    dlg_map = load_resumable_dialogue_map(
        tr_files,
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_teacher_hashes={tid: sp.config_hash() for tid, sp in teachers.items()},
    )
    summary = build_stage2_student_summary(
        student_slug=slug,
        pretest_records=list(pretest_map.values()),
        dialogue_records=list(dlg_map.values()),
    )
    sum_p = out_dir / f"stage2_summary_{slug}.json"
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(sum_p, 0o600)

    p = summary["paired_contrasts"]["A7_minus_A4_primary"]
    s = summary["paired_contrasts"]["A7_minus_A1_secondary"]
    print(f"status: {summary['status']}")
    print(f"rc: 0")
    print(f"student_slug: {slug}")
    print(f"primary_reading: {summary['primary_reading_card_v2']}")
    print(f"A7_minus_A4_selfbuilt_gw: {p['selfbuilt_gw']['diff']:.6f} [{p['selfbuilt_gw']['ci_low']:.6f}, {p['selfbuilt_gw']['ci_high']:.6f}]")
    print(f"A7_minus_A4_author_g: {p['author_g']['diff']:.6f} [{p['author_g']['ci_low']:.6f}, {p['author_g']['ci_high']:.6f}]")
    print(f"A7_minus_A1_selfbuilt_gw: {s['selfbuilt_gw']['diff']:.6f} [{s['selfbuilt_gw']['ci_low']:.6f}, {s['selfbuilt_gw']['ci_high']:.6f}]")
    print(f"tech_fail_rate: {summary['telemetry']['tech_fail_rate']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="T-075 Stage 2 Dev-100 full evaluation runner")
    parser.add_argument("--phase", required=True, choices=["pretest", "rollout", "summarize"])
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--student-slug", required=True, choices=["mistral_7b_v03", "qwen25_7b"])
    parser.add_argument("--student-weight-dir", default="")
    parser.add_argument("--student-api-bases", default="")
    parser.add_argument("--student-model-name", default="")
    parser.add_argument("--qwen4-api-base", default="")
    parser.add_argument("--qwen4-api-bases", default="")
    parser.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    parser.add_argument("--teacher-endpoints-json", default="{}")
    parser.add_argument("--batch-tag", default="")
    parser.add_argument("--concurrency", type=int, default=24)
    args = parser.parse_args()

    if args.phase == "pretest":
        asyncio.run(_run_pretest_phase_async(args))
        return 0
    if args.phase == "rollout":
        asyncio.run(_run_rollout_phase_async(args))
        return 0
    return _run_summarize_phase(args)


if __name__ == "__main__":
    raise SystemExit(main())
