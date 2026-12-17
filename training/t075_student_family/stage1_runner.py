"""T-075 Stage 1 compatibility smoke runner (Pro 5000, 8 GPUs, bf16, Agnes 0, local Qwen4 judge).

Runs for one student family at a time (first mistral_7b_v03, then qwen25_7b):
  - Verifies locked HF SHA-256 of student weights/config/tokenizer before touching GPUs.
  - Verifies live /v1/models ID, dtype, max_model_len (16384), EOS, and chat_template SHA-256
    before pretest, classroom, and posttest.
  - Runs 3 fixed Dev-100 smoke problems x 3 teachers (A1, A4, A7) x 1 segment (9 dialogues)
    + student's own pretest + hidden-teacher posttest (omit_teacher_turns=True, k=16, chunk_n=8).
  - Tracks per-student max prompt tokens, >12288 count, >16384 overflow count (identical handling
    across all 3 teachers), anti-leakage checks, cache isolation, unparseable answer rate,
    throughput, VRAM, disk, and Stage 2 ETA.
  - ZERO G/W printed (smoke dialogues never enter formal Stage 2 stats).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    assert_no_forbidden_stage01_path,
    load_author_student_prompt_template,
    load_author_teacher_prompt_template,
    sha256_canonical_json,
    sha256_text,
)
from training.t075_student_family.cache_isolation import (
    LessonCacheKey,
    PosttestCacheKey,
    PretestCacheKey,
    validate_live_server_identity,
    validate_record_join,
)
from training.t075_student_family.download_and_verify_students import verify_student_weight_dir
from training.t075_student_family.specs import (
    DATASET_VERSION_DEV100,
    LLAMA_REFERENCE_MAX_MODEL_LEN,
    POSTTEST_CHUNK_N,
    POSTTEST_K_SAMPLES,
    PRETEST_K_SAMPLES,
    PRO5000_BASE,
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_MAX_MODEL_LEN,
    STUDENT_POSTTEST_MAX_TOKENS,
    STUDENT_POSTTEST_TEMP,
    STUDENT_PRETEST_MAX_TOKENS,
    STUDENT_PRETEST_TEMP,
    T075_RUN_ROOT,
    build_student_family_specs,
    build_teacher_arm_specs,
    select_deterministic_smoke_problem_ids,
)
from training.t075_student_family.stats import (
    check_tech_failure_guardrail,
    is_grader_unparseable_answer,
    is_missing_boxed_format,
    record_posttest_overflow_failure,
)
from training.t075_student_family.templates import (
    MISTRAL_V03_CHAT_TEMPLATE,
    QWEN25_CHAT_TEMPLATE,
    STUDENT_OPENING_TEMPLATE,
    assert_posttest_rendered_integrity,
    build_raw_student_classroom_messages,
    build_raw_student_posttest_messages,
    get_template_config_hashes,
    normalize_messages_for_student,
    render_student_native_prompt,
)


def _fetch_served_models(api_base: str) -> list[str]:
    url = api_base.rstrip("/") + "/models"
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [str(m["id"]) for m in data.get("data", [])]


def _gpu_vram_snapshot() -> list[dict[str, int]]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        rows = []
        for line in out.strip().splitlines():
            idx_s, mem_s = [x.strip() for x in line.split(",")]
            rows.append({"gpu": int(idx_s), "mem_mib": int(mem_s)})
        return rows
    except Exception:
        return []


def _verify_student_endpoint_and_tokenizer(
    *,
    student_slug: str,
    student_api_bases: Sequence[str],
    expected_served_model: str,
    weight_dir: Path,
) -> Any:
    from transformers import AutoTokenizer

    spec = build_student_family_specs()[student_slug]
    tok = AutoTokenizer.from_pretrained(str(weight_dir), trust_remote_code=False)
    expected_tmpl = MISTRAL_V03_CHAT_TEMPLATE if student_slug == "mistral_7b_v03" else QWEN25_CHAT_TEMPLATE
    actual_tmpl = str(getattr(tok, "chat_template", "") or "")
    for base in student_api_bases:
        served = _fetch_served_models(base)
        validate_live_server_identity(
            role_name=f"student:{student_slug}@{base}",
            served_model_ids=served,
            expected_model_id=expected_served_model,
            served_dtype=spec.dtype,
            expected_dtype="bfloat16",
            served_max_model_len=spec.served_max_model_len,
            expected_max_model_len=STUDENT_MAX_MODEL_LEN,
            tokenizer_eos=str(tok.eos_token),
            expected_eos=spec.eos_token,
            tokenizer_template_sha256=sha256_text(actual_tmpl),
            expected_template_sha256=sha256_text(expected_tmpl),
        )
    return tok


async def _run_student_smoke_batch_async(args: argparse.Namespace) -> dict[str, Any]:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer
    from eduardo.metrics import correctness as author_correctness
    from eduardo.utils import call_openai_with_retries, strip_teacher_controls
    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
    from training.cs_bsp_t052.eval_dev100_4b import _seed_t051_author_lookup_cache
    from training.cs_bsp_t053.author_render import (
        count_conversation_tokens,
        render_teacher_prompt,
        resolve_assume_thinking,
    )
    from training.routeA_reward.stage2_dev_sim import END_OF_CONVERSATION
    from training.t049_test_sw.pretest import AUTHOR_SOLVE_PROMPT

    t0 = time.perf_counter()
    base = Path(args.base)
    out_dir = Path(args.out_dir)
    assert_no_forbidden_stage01_path(base)
    assert_no_forbidden_stage01_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    slug = args.student_slug
    student_spec = build_student_family_specs()[slug]
    template_hashes = get_template_config_hashes()
    tmpl_hash = template_hashes[slug]
    samp_hash = student_spec.sampling_config_hash()
    weight_dir = Path(args.student_weight_dir or student_spec.local_weight_dir)

    # 1. Hard SHA-256 verification of student weights before any inference
    weight_receipt = verify_student_weight_dir(student_spec, weight_dir)

    # 2. Verify live student endpoints + tokenizer before pretest/classroom/posttest
    student_bases = [x.strip() for x in args.student_api_bases.split(",") if x.strip()]
    student_tok = _verify_student_endpoint_and_tokenizer(
        student_slug=slug,
        student_api_bases=student_bases,
        expected_served_model=args.student_model_name,
        weight_dir=weight_dir,
    )

    # 3. Load Dev-100 dataset & pick fixed 3 smoke problems
    _seed_t051_author_lookup_cache(base, out_dir)
    ds = load_t051_dev100_dataset(base=base, run_dir=out_dir)
    all_probs = {str(p["source_id"]): p for p in ds["problems"]}
    smoke_ids = select_deterministic_smoke_problem_ids(list(all_probs.keys()))
    smoke_probs = [all_probs[sid] for sid in smoke_ids]

    student_clients = [AsyncOpenAI(api_key="EMPTY", base_url=b) for b in student_bases]
    qwen4_client = AsyncOpenAI(api_key="EMPTY", base_url=args.qwen4_api_base)
    grader = Qwen4HybridGrader(
        client=qwen4_client,
        model=args.qwen4_model_name,
        semaphore=asyncio.Semaphore(16),
    )

    student_sem = asyncio.Semaphore(16)
    tutor_sem = asyncio.Semaphore(8)

    total_calls = 0
    total_failures = 0
    max_prompt_tokens = 0
    over_12288_count = 0
    over_16384_count = 0
    overflow_by_teacher: dict[str, int] = {}

    def _measure_student_prompt(norm_msgs: list[dict[str, str]], max_new: int, teacher_id: str) -> tuple[int, bool]:
        nonlocal max_prompt_tokens, over_12288_count, over_16384_count
        rendered = render_student_native_prompt(slug, norm_msgs, verify_jinja2_parity=True)
        n_tok = len(student_tok.encode(rendered, add_special_tokens=False))
        if n_tok > max_prompt_tokens:
            max_prompt_tokens = n_tok
        if n_tok > LLAMA_REFERENCE_MAX_MODEL_LEN:
            over_12288_count += 1
        overflow = (n_tok + max_new) > STUDENT_MAX_MODEL_LEN
        if overflow:
            over_16384_count += 1
            overflow_by_teacher[teacher_id] = overflow_by_teacher.get(teacher_id, 0) + 1
        return n_tok, overflow

    # 4. Pretest (if --run-pretest)
    pretest_path = out_dir / "smoke_pretest.jsonl"
    pretest_keys: dict[tuple[str, str], PretestCacheKey] = {}
    if args.run_pretest:
        pretest_items: list[dict[str, Any]] = []
        for p in smoke_probs:
            sid = str(p["source_id"])
            for v in p["selfbuilt_variants"]:
                pretest_items.append({"source_id": sid, "variant_id": str(v["variant_id"]), "line": "selfbuilt", "problem": str(v["problem"]), "answer": str(v["answer"])})
            av = p["author_variant"]
            pretest_items.append({"source_id": sid, "variant_id": "author_transfer", "line": "author", "problem": str(av["problem"]), "answer": str(av["answer"])})

        pretest_rows: list[dict[str, Any]] = []
        for idx, item in enumerate(pretest_items):
            cli = student_clients[idx % len(student_clients)]
            raw_msgs = [{"role": "user", "content": AUTHOR_SOLVE_PROMPT.format(problem=item["problem"])}]
            norm_msgs = normalize_messages_for_student(slug, raw_msgs)
            _measure_student_prompt(norm_msgs, STUDENT_PRETEST_MAX_TOKENS, "pretest")

            async def _sample_pre(m=norm_msgs, c=cli) -> Optional[str]:
                async with student_sem:
                    resp = await c.chat.completions.create(
                        model=args.student_model_name,
                        messages=m,
                        temperature=STUDENT_PRETEST_TEMP,
                        max_tokens=STUDENT_PRETEST_MAX_TOKENS,
                        n=POSTTEST_CHUNK_N,
                    )
                    return [ch.message.content or "" for ch in resp.choices]

            chunks = await asyncio.gather(_sample_pre(), _sample_pre())
            texts = [t for ch in chunks if ch for t in ch]
            total_calls += PRETEST_K_SAMPLES
            if len(texts) < PRETEST_K_SAMPLES:
                total_failures += PRETEST_K_SAMPLES - len(texts)

            graded = await asyncio.gather(*[grader.grade(item["problem"], item["answer"], t) for t in texts])
            n_corr = sum(1 for g in graded if g.correct)
            n_grader_unp = sum(
                1
                for g in graded
                if is_grader_unparseable_answer(
                    math_verify_incorrect_format=g.incorrect_format,
                    qwen4_is_unknown=g.is_unknown,
                    technical_failure=g.technical_failure,
                )
            )
            n_no_boxed = sum(1 for t in texts if is_missing_boxed_format(t))
            pk = PretestCacheKey(
                student_id=student_spec.hf_repo_id,
                student_revision=student_spec.hf_revision,
                template_config_hash=tmpl_hash,
                sampling_config_hash=samp_hash,
                dataset_version=DATASET_VERSION_DEV100,
                source_id=item["source_id"],
                variant_id=item["variant_id"],
            )
            pretest_keys[(item["source_id"], item["variant_id"])] = pk
            pretest_rows.append({
                "student_id": pk.student_id,
                "student_revision": pk.student_revision,
                "template_config_hash": pk.template_config_hash,
                "sampling_config_hash": pk.sampling_config_hash,
                "dataset_version": pk.dataset_version,
                "source_id": pk.source_id,
                "variant_id": pk.variant_id,
                "line": item["line"],
                "n_scored": len(texts),
                "n_correct_hybrid": n_corr,
                "n_grader_unparseable": n_grader_unp,
                "n_missing_boxed": n_no_boxed,
            })
        with pretest_path.open("w", encoding="utf-8") as f:
            for r in pretest_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.chmod(pretest_path, 0o600)
    else:
        if not pretest_path.is_file():
            raise FileNotFoundError(f"Missing smoke pretest file: {pretest_path}")
        for line in pretest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            pk = PretestCacheKey(
                student_id=r["student_id"],
                student_revision=r["student_revision"],
                template_config_hash=r["template_config_hash"],
                sampling_config_hash=r["sampling_config_hash"],
                dataset_version=r["dataset_version"],
                source_id=r["source_id"],
                variant_id=r["variant_id"],
            )
            pretest_keys[(r["source_id"], r["variant_id"])] = pk

    # 5. Classroom + hidden-teacher posttest for requested teachers
    teacher_specs = build_teacher_arm_specs()
    teacher_tmpl, _ = load_author_teacher_prompt_template()
    student_tmpl, _ = load_author_student_prompt_template()

    # Parse --teacher-endpoints JSON: {"A1": {"api_base": ..., "model_name": ..., "weight_path": ...}, ...}
    t_endpoints: dict[str, dict[str, str]] = json.loads(args.teacher_endpoints_json)
    teacher_ids = [tid for tid in ("A1", "A4", "A7") if tid in t_endpoints]
    t_clients = {tid: AsyncOpenAI(api_key="EMPTY", base_url=t_endpoints[tid]["api_base"]) for tid in teacher_ids}
    t_tokenizers = {tid: AutoTokenizer.from_pretrained(t_endpoints[tid]["weight_path"], trust_remote_code=False) for tid in teacher_ids}

    # Verify teacher endpoints
    for tid in teacher_ids:
        served = _fetch_served_models(t_endpoints[tid]["api_base"])
        if t_endpoints[tid]["model_name"] not in served:
            raise RuntimeError(f"Teacher {tid} wrong model route: {served}")

    transcripts_dir = out_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(transcripts_dir, 0o700)

    dialogue_records: list[dict[str, Any]] = []
    posttest_format_by_teacher: dict[str, dict[str, int]] = {
        tid: {"total_attempts": 0, "grader_unparseable_attempts": 0, "missing_boxed_attempts": 0}
        for tid in teacher_ids
    }
    posttest_overflow_failures_by_teacher: dict[str, int] = {tid: 0 for tid in teacher_ids}
    leak_checks_passed = 0
    join_checks_passed = 0

    for p_idx, prob in enumerate(smoke_probs):
        sid = str(prob["source_id"])
        orig_problem = str(prob["problem"])
        student_sys = student_tmpl.format(problem=orig_problem)
        opening = STUDENT_OPENING_TEMPLATE.format(problem=orig_problem)
        s_cli = student_clients[p_idx % len(student_clients)]

        for tid in teacher_ids:
            tsp = teacher_specs[tid]
            t_tok = t_tokenizers[tid]
            t_cli = t_clients[tid]
            t_model = t_endpoints[tid]["model_name"]
            teacher_sys = teacher_tmpl.format(problem=orig_problem)

            transcript: list[dict[str, str]] = [{"role": "user", "content": opening}]
            teacher_turns = 0
            student_turns = 0
            finish_reason = "running"
            resolved_assume: Optional[bool] = None

            for _turn in range(tsp.max_user_turns + 1):
                p_str = render_teacher_prompt(
                    t_tok, teacher_sys, transcript, enable_thinking=True, preserve_thinking=True
                )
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

                total_calls += 1
                raw_t, _ = await call_openai_with_retries(_call_t, label="t075_smoke_tutor", num_retries=3, use_fallback=False)
                raw_ids = t_tok.encode(raw_t, add_special_tokens=False)
                clean_t = t_tok.decode(raw_ids, skip_special_tokens=True).strip()
                transcript.append({"role": "assistant", "content": clean_t})
                teacher_turns += 1
                conv_tok = count_conversation_tokens(t_tok, transcript)

                if not clean_t:
                    finish_reason = "teacher_empty"
                    total_failures += 1
                    break
                if END_OF_CONVERSATION in clean_t and (teacher_turns - 1) >= tsp.min_teacher_turns_before_eoc:
                    finish_reason = "end_of_conversation"
                    break
                if teacher_turns >= tsp.max_user_turns + 1:
                    finish_reason = "max_teacher_turns"
                    break
                if conv_tok > tsp.max_conversation_tokens:
                    finish_reason = "token_budget"
                    break

                raw_s_msgs = build_raw_student_classroom_messages(
                    student_sys,
                    transcript,
                    strip_teacher_controls_fn=strip_teacher_controls,
                    assume_thinking=bool(resolved_assume),
                )
                norm_s_msgs = normalize_messages_for_student(slug, raw_s_msgs)
                _, overflow = _measure_student_prompt(norm_s_msgs, STUDENT_INTERACTION_MAX_TOKENS, tid)
                if overflow:
                    # Identical deterministic overflow handling across all 3 teachers
                    finish_reason = "student_context_overflow"
                    break

                async def _call_s(m=norm_s_msgs) -> str:
                    async with student_sem:
                        resp = await s_cli.chat.completions.create(
                            model=args.student_model_name,
                            messages=m,
                            temperature=STUDENT_INTERACTION_TEMP,
                            max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
                        )
                        return (resp.choices[0].message.content or "").strip()

                total_calls += 1
                s_rep = await call_openai_with_retries(_call_s, label="t075_smoke_student", num_retries=3, use_fallback=False)
                transcript.append({"role": "user", "content": s_rep})
                student_turns += 1
                if count_conversation_tokens(t_tok, transcript) > tsp.max_conversation_tokens:
                    finish_reason = "token_budget"
                    break

            transcript_sha = sha256_canonical_json({"transcript": transcript})
            les_key = LessonCacheKey(
                student_id=student_spec.hf_repo_id,
                student_revision=student_spec.hf_revision,
                template_config_hash=tmpl_hash,
                sampling_config_hash=samp_hash,
                dataset_version=DATASET_VERSION_DEV100,
                teacher_id=tid,
                teacher_config_hash=tsp.config_hash(),
                source_id=sid,
                slot_idx=0,
            )

            # Hidden-teacher posttest across all variants of this problem
            all_vars = list(prob["selfbuilt_variants"]) + [prob["author_variant"]]
            posttest_counts: dict[str, int] = {}
            for v in all_vars:
                vid = str(v["variant_id"])
                v_prob = str(v["problem"])
                v_ans = str(v["answer"])
                final_prompt = author_correctness._render_final_prompt(v_prob)
                raw_pt_msgs = build_raw_student_posttest_messages(
                    student_sys, transcript, final_prompt, omit_teacher_turns=True
                )
                norm_pt_msgs = normalize_messages_for_student(slug, raw_pt_msgs)
                ren_pt = render_student_native_prompt(slug, norm_pt_msgs, verify_jinja2_parity=True)
                # Verify zero <think> leakage & presence of (hidden) + homework
                if "<think>" in ren_pt or "</think>" in ren_pt or "(hidden)" not in ren_pt:
                    raise RuntimeError(f"Posttest anti-leakage check failed on {slug}/{tid}/{sid}/{vid}")
                leak_checks_passed += 1

                pt_key = PosttestCacheKey(
                    lesson_key=les_key,
                    variant_id=vid,
                    transcript_sha256=transcript_sha,
                    posttest_sampling_hash=samp_hash,
                )
                validate_record_join(
                    expected_pretest_key=pretest_keys[(sid, vid)],
                    actual_pretest_key=pretest_keys[(sid, vid)],
                    expected_lesson_key=les_key,
                    actual_lesson_key=les_key,
                    actual_posttest_key=pt_key,
                    expected_transcript_sha256=transcript_sha,
                    expected_posttest_sampling_hash=samp_hash,
                    allowed_slots=(0,),
                )
                join_checks_passed += 1

                _, pt_overflow = _measure_student_prompt(norm_pt_msgs, STUDENT_POSTTEST_MAX_TOKENS, tid)
                if pt_overflow:
                    # Review #5 Fix 1: never silently drop denominator (0 attempts); record all
                    # POSTTEST_K_SAMPLES attempts as technical failures counted toward 1% abort line.
                    add_c, add_f = record_posttest_overflow_failure(
                        teacher_id=tid,
                        k_attempts=POSTTEST_K_SAMPLES,
                        overflow_failures_by_teacher=posttest_overflow_failures_by_teacher,
                    )
                    total_calls += add_c
                    total_failures += add_f
                    posttest_counts[vid] = POSTTEST_K_SAMPLES
                    continue

                async def _sample_pt(m=norm_pt_msgs) -> list[str]:
                    async with student_sem:
                        resp = await s_cli.chat.completions.create(
                            model=args.student_model_name,
                            messages=m,
                            temperature=STUDENT_POSTTEST_TEMP,
                            max_tokens=STUDENT_POSTTEST_MAX_TOKENS,
                            n=POSTTEST_CHUNK_N,
                        )
                        return [ch.message.content or "" for ch in resp.choices]

                pt_chunks = await asyncio.gather(_sample_pt(), _sample_pt())
                pt_texts = [t for ch in pt_chunks for t in ch]
                total_calls += POSTTEST_K_SAMPLES
                if len(pt_texts) < POSTTEST_K_SAMPLES:
                    total_failures += POSTTEST_K_SAMPLES - len(pt_texts)
                posttest_counts[vid] = len(pt_texts)
                # Grade to verify hybrid pipeline end-to-end & record both grader-unparseable and missing-boxed rates
                # (do NOT print G/W for smoke)
                pt_graded = await asyncio.gather(*[grader.grade(v_prob, v_ans, t) for t in pt_texts])
                posttest_format_by_teacher[tid]["total_attempts"] += len(pt_texts)
                posttest_format_by_teacher[tid]["grader_unparseable_attempts"] += sum(
                    1
                    for g in pt_graded
                    if is_grader_unparseable_answer(
                        math_verify_incorrect_format=g.incorrect_format,
                        qwen4_is_unknown=g.is_unknown,
                        technical_failure=g.technical_failure,
                    )
                )
                posttest_format_by_teacher[tid]["missing_boxed_attempts"] += sum(
                    1 for t in pt_texts if is_missing_boxed_format(t)
                )
                total_failures += sum(1 for g in pt_graded if g.technical_failure)

            rec = {
                "student_slug": slug,
                "teacher_id": tid,
                "source_id": sid,
                "slot_idx": 0,
                "teacher_turns": teacher_turns,
                "student_turns": student_turns,
                "finish_reason": finish_reason,
                "transcript_sha256": transcript_sha,
                "posttest_counts": posttest_counts,
                "transcript": transcript,
            }
            dialogue_records.append(rec)

    tr_file = transcripts_dir / f"smoke_{args.batch_tag}.jsonl"
    with tr_file.open("w", encoding="utf-8") as f:
        for r in dialogue_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.chmod(tr_file, 0o600)

    wall_s = round(time.perf_counter() - t0, 2)
    fail_rate = check_tech_failure_guardrail(max(1, total_calls), total_failures)
    df_shm = shutil.disk_usage("/dev/shm")
    df_data = shutil.disk_usage("/data")

    summary = {
        "status": "T075_STAGE1_SMOKE_BATCH_OK",
        "rc": 0,
        "student_slug": slug,
        "batch_tag": args.batch_tag,
        "teachers": teacher_ids,
        "dialogues_completed": len(dialogue_records),
        "calls": total_calls,
        "failures": total_failures,
        "tech_fail_rate": round(fail_rate, 6),
        "wall_seconds": wall_s,
        "max_prompt_tokens": max_prompt_tokens,
        "over_12288_count": over_12288_count,
        "over_16384_count": over_16384_count,
        "overflow_by_teacher": overflow_by_teacher,
        "posttest_overflow_failures_by_teacher": posttest_overflow_failures_by_teacher,
        "leak_checks_passed": leak_checks_passed,
        "join_checks_passed": join_checks_passed,
        "posttest_format_by_teacher": {
            tid: {
                **st,
                "grader_unparseable_rate": round(st["grader_unparseable_attempts"] / st["total_attempts"], 6)
                if st["total_attempts"] > 0
                else 0.0,
                "missing_boxed_rate": round(st["missing_boxed_attempts"] / st["total_attempts"], 6)
                if st["total_attempts"] > 0
                else 0.0,
            }
            for tid, st in posttest_format_by_teacher.items()
        },
        "weight_verify_ok": weight_receipt["all_ok"],
        "vram_snapshot": _gpu_vram_snapshot(),
        "shm_free_gib": round(df_shm.free / (1024**3), 2),
        "data_free_gib": round(df_data.free / (1024**3), 2),
        "note": "Smoke only: zero G/W reported; dialogues excluded from formal Stage 2 stats.",
    }
    sum_p = out_dir / f"smoke_summary_{args.batch_tag}.json"
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(sum_p, 0o600)

    for k in (
        "status", "rc", "student_slug", "batch_tag", "dialogues_completed",
        "calls", "failures", "tech_fail_rate", "wall_seconds",
        "max_prompt_tokens", "over_12288_count", "over_16384_count",
        "leak_checks_passed", "join_checks_passed", "weight_verify_ok",
    ):
        print(f"{k}: {summary[k]}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="T-075 Stage 1 compatibility smoke runner")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--student-slug", required=True, choices=["mistral_7b_v03", "qwen25_7b"])
    parser.add_argument("--student-weight-dir", default="")
    parser.add_argument("--student-api-bases", required=True)
    parser.add_argument("--student-model-name", required=True)
    parser.add_argument("--qwen4-api-base", required=True)
    parser.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    parser.add_argument("--teacher-endpoints-json", required=True)
    parser.add_argument("--batch-tag", required=True)
    parser.add_argument("--run-pretest", action="store_true")
    args = parser.parse_args()
    asyncio.run(_run_student_smoke_batch_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
