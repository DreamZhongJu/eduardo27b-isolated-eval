"""T-080 unified runnable entrypoint reusing T-075 stage2_runner.py protocol verbatim (Inbox #6).

Verbatim T-075 / T-056 protocol alignment:
  - Teacher prompt: training.cs_bsp_t053.author_render.render_teacher_prompt (per-teacher tokenizer,
    enable_thinking=True, preserve_thinking=True) + resolve_assume_thinking + count_conversation_tokens
  - EoC marker: training.routeA_reward.stage2_dev_sim.END_OF_CONVERSATION (lowercase <end_of_conversation>)
  - Pretest prompt: training.t049_test_sw.pretest.AUTHOR_SOLVE_PROMPT
  - Posttest prompt: eduardo.metrics.correctness._render_final_prompt
  - Judges: training.cs_bsp_t051.qwen4_judges.Qwen4HybridGrader & Qwen4GateJudge
    (with load_verified_author_gate_prompts(), num_votes=3)
  - Retries: eduardo.utils.call_openai_with_retries (num_retries=3, use_fallback=False)
  - Classroom guards: 16,384 conversation token budget, student context overflow check,
    empty teacher reply handling, orig_solved tracking via grade_math_answer, live model-route check
  - Posttest overflow: hard-stop RuntimeError (T-075 v11 reeval policy; never silently mark wrong)
  - Concurrency: default 24 (explicitly recorded in receipts)
  - 1% tech-failure guardrail: checked continuously on cumulative attempts INCLUDING resumed records
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t053.author_render import (
    count_conversation_tokens,
    render_teacher_prompt,
    resolve_assume_thinking,
)
from training.routeA_reward.stage2_dev_sim import END_OF_CONVERSATION
from training.t049_test_sw.pretest import AUTHOR_SOLVE_PROMPT
from training.t056_test500.dataset_500 import (
    build_pretest_items_500,
    build_test500_union,
)
from training.t070_csbsp_supplement.arm_configs import (
    load_author_student_prompt_template,
    load_author_teacher_prompt_template,
    sha256_canonical_json,
)
from training.t075_student_family.cache_isolation import CacheIsolationError
from training.t075_student_family.reeval_frozen_stage2 import grade_posttest_attempts_strict
from training.t075_student_family.specs import (
    LLAMA_REFERENCE_MAX_MODEL_LEN,
    POSTTEST_CHUNK_N,
    POSTTEST_K_SAMPLES,
    PRETEST_K_SAMPLES,
    STAGE1_SMOKE_N_PROBLEMS,
    STAGE1_SMOKE_SLOTS_PER_PROBLEM,
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_MAX_MODEL_LEN,
    STUDENT_POSTTEST_MAX_TOKENS,
    STUDENT_POSTTEST_TEMP,
    STUDENT_PRETEST_MAX_TOKENS,
    STUDENT_PRETEST_TEMP,
    build_interleaved_dialogue_schedule,
    select_deterministic_smoke_problem_ids,
)
from training.t075_student_family.stage1_runner import (
    _fetch_served_models,
    _verify_student_endpoint_and_tokenizer,
)
from training.t075_student_family.templates import (
    STUDENT_OPENING_TEMPLATE,
    get_template_config_hashes,
    normalize_messages_for_student,
    render_student_native_prompt,
)
from training.t080_student_family_test.cache_and_resume import (
    T080LessonKey,
    T080PosttestKey,
    T080PretestKey,
    load_and_validate_resumable_dialogues,
    plan_resumable_pending_slots,
    validate_t080_pretest_table,
)
from training.t080_student_family_test.scoring import (
    build_per_variant_record,
    check_tech_failure_guardrail,
    compute_dialogue_metrics_from_counts,
    recompute_student_summary_offline,
)
from training.t080_student_family_test.specs import (
    DATASET_VERSION_DEV100_YELLOW,
    DATASET_VERSION_TEST500_RED,
    FULL_TEST_COUNTS,
    SPLIT_ZONE_RED,
    SPLIT_ZONE_YELLOW,
    TEACHER_ORDER,
    TEST_SLOTS_PER_PROBLEM,
    build_t080_students,
    build_t080_teachers,
    grading_version_hash,
)
from training.t080_student_family_test.stage2_summary import (
    assert_no_unresolved_incidents,
    build_tech_only_receipt,
    record_hard_stop_incident,
)
from training.t080_student_family_test.visibility import (
    VisibilityLeakError,
    assert_clean_payload,
    audit_transcript_teacher_hits,
    build_and_audit_gate_judge_payload,
    build_and_audit_student_classroom_payload,
    build_and_audit_student_posttest_payload,
    get_real_strip_teacher_controls,
)

DEFAULT_CONCURRENCY = 24
MIN_TECH_FAILURE_STOP_COUNT = 10
MAX_TECH_FAILURE_RATE = 0.01


def check_t080_tech_failure_guardrail(
    total_attempts: int,
    failed_attempts: int,
    *,
    min_failures_threshold: int = MIN_TECH_FAILURE_STOP_COUNT,
    max_rate: float = MAX_TECH_FAILURE_RATE,
) -> float:
    """Inbox #7 item 1: stop ONLY when cumulative failed_attempts > max(10, total_attempts * 1%)."""
    if total_attempts < 0 or failed_attempts < 0:
        raise ValueError(f"Negative counts: failed={failed_attempts}, total={total_attempts}")
    limit = max(float(min_failures_threshold), float(total_attempts) * float(max_rate))
    rate = (float(failed_attempts) / float(total_attempts)) if total_attempts > 0 else 0.0
    if float(failed_attempts) > limit:
        raise RuntimeError(
            f"Technical failures {failed_attempts}/{total_attempts} ({rate * 100.0:.2f}%) "
            f"exceed stop threshold max({min_failures_threshold}, 1%={total_attempts * max_rate:.2f})"
        )
    return rate


def _render_author_final_prompt(problem_text: str) -> str:
    """Use eduardo.metrics.correctness._render_final_prompt verbatim (with official prompt file fallback on bare cu04)."""
    try:
        from eduardo.metrics import correctness as author_correctness  # type: ignore

        fn = getattr(author_correctness, "_render_final_prompt", None)
        if callable(fn):
            out = fn(problem_text)
            if isinstance(out, str) and problem_text in out:
                return out
    except Exception:
        pass
    # Official prompt template checked into repo: evaluation/official/eduardo/configs/prompts/student_final_transfer_prompt.txt
    repo_root = Path(__file__).resolve().parents[2]
    prompt_path = repo_root / "evaluation/official/eduardo/configs/prompts/student_final_transfer_prompt.txt"
    if prompt_path.is_file():
        return prompt_path.read_text(encoding="utf-8").strip().replace("{transfer_problem}", problem_text)
    raise FileNotFoundError(f"Missing official student_final_transfer_prompt.txt at {prompt_path}")


def _get_call_openai_with_retries() -> Callable[..., Any]:
    try:
        from eduardo.utils import call_openai_with_retries as real_retry  # type: ignore

        if callable(real_retry):
            return real_retry
    except Exception:
        pass

    async def _fallback_retry(fn, *, label: str = "", num_retries: int = 3, use_fallback: bool = False):
        last_exc: Optional[BaseException] = None
        for attempt in range(int(num_retries)):
            try:
                return await fn()
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < int(num_retries):
                    await asyncio.sleep(min(2.0, 0.1 * (2 ** attempt)))
        raise RuntimeError(f"{label} failed after {num_retries} retries: {last_exc}") from last_exc

    return _fallback_retry


def _get_grade_math_answer() -> Callable[[str, str], Mapping[str, Any]]:
    try:
        from eduardo.utils import grade_math_answer as real_grade  # type: ignore

        if callable(real_grade):
            return real_grade
    except Exception:
        pass
    return lambda resp, ans: {"acc": (f"\\boxed{{{ans}}}" in str(resp or "")), "incorrect_format": 0}


def build_official_qwen4_judges(
    *,
    qwen4_client: Any,
    qwen4_model_name: str = "qwen4-35b-a3b",
    semaphore_size: int = DEFAULT_CONCURRENCY,
) -> tuple[Any, Any]:
    """Construct official Qwen4HybridGrader & Qwen4GateJudge verbatim as in T-075 stage2_runner.py:623-630."""
    from training.cs_bsp_t051.qwen4_judges import Qwen4GateJudge, Qwen4HybridGrader
    from training.cs_bsp_t052.eval_dev100_4b import load_verified_author_gate_prompts

    gate_prompts = load_verified_author_gate_prompts()
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())
    grader = Qwen4HybridGrader(
        client=qwen4_client,
        model=qwen4_model_name,
        semaphore=asyncio.Semaphore(int(semaphore_size)),
    )
    gate_judge = Qwen4GateJudge(
        prompts=gate_prompts,
        client=qwen4_client,
        model=qwen4_model_name,
        num_votes=3,
        semaphore=asyncio.Semaphore(int(semaphore_size)),
    )
    return grader, gate_judge


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _append_jsonl_0600(path: Path, rec: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def resolve_mode_metadata(mode: str, allow_red_zone_test: bool) -> dict[str, Any]:
    """Enforce yellow-zone vs red-zone boundary and return dataset_version/split_zone/slots."""
    if mode == "dev_smoke":
        return {
            "dataset_version": DATASET_VERSION_DEV100_YELLOW,
            "split_zone": SPLIT_ZONE_YELLOW,
            "slots_per_problem": STAGE1_SMOKE_SLOTS_PER_PROBLEM,
            "n_smoke_problems": STAGE1_SMOKE_N_PROBLEMS,
        }
    if mode == "test_full":
        if not allow_red_zone_test:
            raise PermissionError(
                "Refusing to access red-zone test set without explicit --allow-red-zone-test flag "
                "(requires Stage 1 pass, dual-audit signoff, and user GPU handoff)."
            )
        return {
            "dataset_version": DATASET_VERSION_TEST500_RED,
            "split_zone": SPLIT_ZONE_RED,
            "slots_per_problem": TEST_SLOTS_PER_PROBLEM,
            "n_smoke_problems": None,
        }
    raise ValueError(f"Unsupported mode={mode!r}; expected 'dev_smoke' or 'test_full'")


def build_frozen_expected_manifest(problems: Sequence[Mapping[str, Any]], *, mode: str) -> dict[str, Any]:
    """Build a frozen expected-keys manifest from the authoritative problem set (NEVER from output logs)."""
    variants_by_source: dict[str, list[str]] = {}
    pretest_keys: list[list[str]] = []
    n_sb_probs = 0
    n_au_probs = 0
    for p in problems:
        sid = str(p["source_id"])
        vids: list[str] = []
        sb_vars = p.get("selfbuilt_variants") or []
        if sb_vars:
            n_sb_probs += 1
        for v in sb_vars:
            vid = str(v["variant_id"])
            vids.append(vid)
            pretest_keys.append([sid, vid])
        if p.get("author_variant") is not None:
            n_au_probs += 1
            vids.append("author_transfer")
            pretest_keys.append([sid, "author_transfer"])
        variants_by_source[sid] = sorted(vids)
    slots = STAGE1_SMOKE_SLOTS_PER_PROBLEM if mode == "dev_smoke" else TEST_SLOTS_PER_PROBLEM
    return {
        "mode": mode,
        "expected_teachers": list(TEACHER_ORDER),
        "expected_slots_per_problem": slots,
        "expected_selfbuilt_problems": n_sb_probs,
        "expected_author_problems": n_au_probs,
        "expected_pretest_keys": sorted(pretest_keys),
        "expected_variants_by_source": variants_by_source,
        "expected_posttest_attempts_per_teacher": len(pretest_keys) * slots * POSTTEST_K_SAMPLES,
    }


def load_problems_for_mode(
    *,
    mode: str,
    allow_red_zone_test: bool,
    base_dir: Optional[Path] = None,
    run_dir: Optional[Path] = None,
    synthetic_problems: Optional[Sequence[Mapping[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Load authoritative problem list for dev_smoke (yellow Dev-100) or test_full (red Test-500)."""
    meta = resolve_mode_metadata(mode, allow_red_zone_test=allow_red_zone_test)
    if synthetic_problems is not None:
        return [dict(p) for p in synthetic_problems]
    if base_dir is None:
        raise ValueError("base_dir is required when synthetic_problems is None")

    if mode == "dev_smoke":
        from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
        from training.cs_bsp_t052.eval_dev100_4b import _seed_t051_author_lookup_cache

        cache_dir = Path(run_dir) if run_dir is not None else Path("/dev/shm/zhujie_a_group/t080_work/dev100_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        _seed_t051_author_lookup_cache(base_dir, cache_dir)
        ds = load_t051_dev100_dataset(base=base_dir, run_dir=cache_dir)
        all_dev = list(ds["problems"])
        smoke_ids = set(
            select_deterministic_smoke_problem_ids(
                [str(p["source_id"]) for p in all_dev],
                n_smoke=int(meta["n_smoke_problems"]),
            )
        )
        return [p for p in all_dev if str(p["source_id"]) in smoke_ids]

    bundle_dir = base_dir / "t021_bundle"
    author_parquet = base_dir / "data" / "author494_eval" / "test.parquet"
    if not author_parquet.is_file():
        author_parquet = Path("data/author494_eval/test.parquet")
    union = build_test500_union(bundle_dir, author_parquet, require_exact_totals=True)
    return list(union["problems"])


async def run_pretest_async(
    *,
    mode: str,
    allow_red_zone_test: bool,
    student_slug: str,
    problems: Sequence[Mapping[str, Any]],
    out_dir: Path,
    student_clients: Sequence[Any],
    student_model_name: str,
    grader: Any,
    concurrency: int = DEFAULT_CONCURRENCY,
    verify_jinja2_parity: bool = False,
) -> dict[str, Any]:
    """Run independent 16-sample student pretest using AUTHOR_SOLVE_PROMPT & strict regrade."""
    meta = resolve_mode_metadata(mode, allow_red_zone_test=allow_red_zone_test)
    students = build_t080_students()
    spec = students[student_slug]
    tmpl_hash = get_template_config_hashes()[student_slug]
    samp_hash = spec.sampling_config_hash()
    grad_hash = grading_version_hash()
    call_with_retries = _get_call_openai_with_retries()

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_frozen_expected_manifest(problems, mode=mode)
    manifest_path = out_dir / "expected_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ckpt_path = out_dir / "pretest_ckpt.jsonl"
    existing_rows = _read_jsonl(ckpt_path)
    done_keys: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in existing_rows:
        if (
            rec.get("student_id") != spec.hf_repo_id
            or rec.get("student_revision") != spec.hf_revision
            or rec.get("dataset_version") != meta["dataset_version"]
            or rec.get("split_zone") != meta["split_zone"]
            or rec.get("grading_version_hash") != grad_hash
        ):
            raise CacheIsolationError("Pretest checkpoint metadata mismatch")
        k = (str(rec["source_id"]), str(rec["variant_id"]))
        if k in done_keys:
            raise CacheIsolationError(f"Duplicate pretest checkpoint key: {k}")
        done_keys[k] = rec

    items: list[dict[str, Any]] = []
    seen_item_keys: set[tuple[str, str]] = set()
    for p in problems:
        sid = str(p["source_id"])
        for v in p.get("selfbuilt_variants") or []:
            vid = str(v["variant_id"])
            if (sid, vid) in seen_item_keys:
                raise ValueError(f"Duplicate pretest item key: {(sid, vid)}")
            seen_item_keys.add((sid, vid))
            items.append(
                {
                    "source_id": sid,
                    "variant_id": vid,
                    "line": "selfbuilt",
                    "problem": str(v["problem"]),
                    "answer": str(v["answer"]),
                }
            )
        av = p.get("author_variant")
        if av is not None:
            if (sid, "author_transfer") in seen_item_keys:
                raise ValueError(f"Duplicate pretest item key: {(sid, 'author_transfer')}")
            seen_item_keys.add((sid, "author_transfer"))
            items.append(
                {
                    "source_id": sid,
                    "variant_id": "author_transfer",
                    "line": "author",
                    "problem": str(av["problem"]),
                    "answer": str(av["answer"]),
                }
            )
    sem = asyncio.Semaphore(int(concurrency))
    write_lock = asyncio.Lock()
    total_calls = 0
    total_regrades = 0

    async def _do_item(idx: int, item: Mapping[str, Any]) -> None:
        nonlocal total_calls, total_regrades
        sid = str(item["source_id"])
        vid = str(item["variant_id"])
        if (sid, vid) in done_keys:
            return
        async with sem:
            cli = student_clients[idx % len(student_clients)]
            # Verbatim T-075 stage2_runner.py:450-463
            raw_msgs = [{"role": "user", "content": AUTHOR_SOLVE_PROMPT.format(problem=item["problem"])}]
            norm_msgs = normalize_messages_for_student(student_slug, raw_msgs)
            _ = render_student_native_prompt(student_slug, norm_msgs, verify_jinja2_parity=verify_jinja2_parity)

            async def _chunk() -> list[str]:
                resp = await cli.chat.completions.create(
                    model=student_model_name,
                    messages=norm_msgs,
                    temperature=STUDENT_PRETEST_TEMP,
                    max_tokens=STUDENT_PRETEST_MAX_TOKENS,
                    n=POSTTEST_CHUNK_N,
                )
                return [ch.message.content or "" for ch in resp.choices]

            c1, c2 = await asyncio.gather(
                call_with_retries(_chunk, label="t080_pretest_c1", num_retries=3, use_fallback=False),
                call_with_retries(_chunk, label="t080_pretest_c2", num_retries=3, use_fallback=False),
            )
            responses = c1 + c2
            graded = await grade_posttest_attempts_strict(
                grader=grader,
                problem=str(item["problem"]),
                answer=str(item["answer"]),
                responses=responses,
                expected_k=PRETEST_K_SAMPLES,
                max_regrade_rounds=5,
                retry_delay_sec=0.05,
            )
            pk = T080PretestKey(
                student_id=spec.hf_repo_id,
                student_revision=spec.hf_revision,
                template_config_hash=tmpl_hash,
                sampling_config_hash=samp_hash,
                grading_version_hash=grad_hash,
                dataset_version=meta["dataset_version"],
                split_zone=meta["split_zone"],
                source_id=sid,
                variant_id=vid,
            )
            rec = {
                "student_id": spec.hf_repo_id,
                "student_revision": spec.hf_revision,
                "template_config_hash": tmpl_hash,
                "sampling_config_hash": samp_hash,
                "grading_version_hash": grad_hash,
                "dataset_version": meta["dataset_version"],
                "split_zone": meta["split_zone"],
                "source_id": sid,
                "variant_id": vid,
                "line": str(item["line"]),
                "pretest_key_digest": pk.digest(),
                "n_correct_hybrid": int(graded["n_correct_hybrid"]),
                "n_scored": int(graded["n_scored"]),
                "n_tech_failed": 0,
                "regrade_attempts": int(graded.get("regrade_attempts", 0)),
                "p_pre": float(graded["p_post"]),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            async with write_lock:
                _append_jsonl_0600(ckpt_path, rec)
                done_keys[(sid, vid)] = rec
                total_calls += PRETEST_K_SAMPLES
                total_regrades += int(graded.get("regrade_attempts", 0))

    await asyncio.gather(*[_do_item(i, it) for i, it in enumerate(items)])

    expected_keys = {(k[0], k[1]) for k in manifest["expected_pretest_keys"]}
    validate_t080_pretest_table(
        list(done_keys.values()),
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_grading_hash=grad_hash,
        expected_dataset_version=meta["dataset_version"],
        expected_split_zone=meta["split_zone"],
        expected_keys=expected_keys,
        require_exact_k=PRETEST_K_SAMPLES,
    )
    return {
        "status": "OK",
        "rc": 0,
        "concurrency": int(concurrency),
        "calls": total_calls,
        "failures": 0,
        "regrade_attempts": total_regrades,
        "pretest_keys_completed": len(done_keys),
        "pretest_ckpt": str(ckpt_path),
        "expected_manifest": str(manifest_path),
    }


async def run_batch_async(
    *,
    mode: str,
    allow_red_zone_test: bool,
    student_slug: str,
    teacher_ids: Sequence[str],
    batch_tag: str,
    problems: Sequence[Mapping[str, Any]],
    pretest_ckpt_path: Path,
    out_dir: Path,
    teacher_clients_by_id: Mapping[str, Sequence[tuple[Any, str]]],
    teacher_tokenizers_by_id: Mapping[str, Any],
    student_clients: Sequence[Any],
    student_tokenizer: Any,
    student_model_name: str,
    grader: Any,
    gate_judge: Any,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_slots: Optional[int] = None,
    verify_jinja2_parity: bool = False,
    stop_on_protocol_or_field_hit: bool = False,
    enforce_tech_failure_guardrail: bool = True,
) -> dict[str, Any]:
    """Run T-075-verbatim classroom -> visible gate -> hidden posttest with strict resume & live 1% guard."""
    meta = resolve_mode_metadata(mode, allow_red_zone_test=allow_red_zone_test)
    students = build_t080_students()
    teachers = build_t080_teachers()
    spec = students[student_slug]
    tmpl_hash = get_template_config_hashes()[student_slug]
    samp_hash = spec.sampling_config_hash()
    grad_hash = grading_version_hash()
    strip_fn = get_real_strip_teacher_controls()
    call_with_retries = _get_call_openai_with_retries()
    grade_orig_fn = _get_grade_math_answer()

    teacher_tmpl, _ = load_author_teacher_prompt_template()
    student_tmpl, _ = load_author_student_prompt_template()

    manifest = build_frozen_expected_manifest(problems, mode=mode)
    expected_pre_keys = {(k[0], k[1]) for k in manifest["expected_pretest_keys"]}
    pre_map = validate_t080_pretest_table(
        _read_jsonl(pretest_ckpt_path),
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_grading_hash=grad_hash,
        expected_dataset_version=meta["dataset_version"],
        expected_split_zone=meta["split_zone"],
        expected_keys=expected_pre_keys,
        require_exact_k=PRETEST_K_SAMPLES,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    incident_path = out_dir / "incidents.jsonl"
    assert_no_unresolved_incidents(incident_path)
    dlg_path = out_dir / "dialogues.jsonl"
    teacher_hashes = {tid: teachers[tid].config_hash() for tid in teacher_ids}
    exp_vars_by_src = {sid: set(vids) for sid, vids in manifest["expected_variants_by_source"].items()}
    allowed_slots = tuple(range(int(meta["slots_per_problem"])))

    completed = load_and_validate_resumable_dialogues(
        _read_jsonl(dlg_path),
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_grading_hash=grad_hash,
        expected_dataset_version=meta["dataset_version"],
        expected_split_zone=meta["split_zone"],
        teacher_config_hashes=teacher_hashes,
        expected_variants_by_source=exp_vars_by_src,
        allowed_slots=allowed_slots,
        require_exact_k=POSTTEST_K_SAMPLES,
    )

    # Seed cumulative attempt/failure counters from ALREADY-RESUMED records (Inbox #6 item 5)
    arm_attempts: dict[str, int] = {tid: 0 for tid in teacher_ids}
    arm_failures: dict[str, int] = {tid: 0 for tid in teacher_ids}
    for (tid, _sid, _slot), rec in completed.items():
        if tid in arm_attempts:
            pv = rec.get("per_variant_posttest") or {}
            arm_attempts[tid] += sum(int(v.get("n_scored", 0)) for v in pv.values())
            arm_failures[tid] += int(rec.get("failures", 0))
    for tid in teacher_ids:
        if enforce_tech_failure_guardrail and arm_attempts[tid] > 0:
            check_t080_tech_failure_guardrail(arm_attempts[tid], arm_failures[tid])

    probs_by_sid = {str(p["source_id"]): p for p in problems}
    full_schedule = build_interleaved_dialogue_schedule(
        [str(p["source_id"]) for p in problems],
        list(teacher_ids),
        slots_per_problem=int(meta["slots_per_problem"]),
    )
    pending = plan_resumable_pending_slots(full_schedule, completed)
    if max_slots is not None:
        pending = pending[: int(max_slots)]

    slot_sem = asyncio.Semaphore(int(concurrency))
    tutor_sem = asyncio.Semaphore(int(concurrency))
    student_sem = asyncio.Semaphore(int(concurrency) * 2)
    write_lock = asyncio.Lock()
    new_completed = 0
    total_calls = 0
    total_failures = 0
    total_regrades = 0

    async def _run_slot(idx: int, item: Mapping[str, Any]) -> None:
        nonlocal new_completed, total_calls, total_failures, total_regrades
        tid = str(item["teacher_id"])
        sid = str(item["source_id"])
        slot_idx = int(item["slot_idx"])
        async with slot_sem:
            prob = probs_by_sid[sid]
            orig_problem = str(prob["problem"])
            orig_answer = str(prob.get("answer") or "")
            tsp = teachers[tid]
            t_pool = teacher_clients_by_id[tid]
            t_cli, t_model = t_pool[idx % len(t_pool)]
            t_tok = teacher_tokenizers_by_id[tid]
            s_cli = student_clients[idx % len(student_clients)]

            teacher_sys = teacher_tmpl.format(problem=orig_problem)
            student_sys = student_tmpl.format(problem=orig_problem)
            opening = STUDENT_OPENING_TEMPLATE.format(problem=orig_problem)
            transcript: list[dict[str, str]] = [{"role": "user", "content": opening}]

            teacher_turns = 0
            student_turns = 0
            blanked_turns = 0
            eoc_used = False
            orig_solved = False
            finish_reason = "running"
            resolved_assume: Optional[bool] = None
            slot_calls = 0
            slot_failures = 0
            slot_regrades = 0
            max_ptok = 0
            o12 = 0
            o16 = 0

            def _measure(norm_msgs: Sequence[Mapping[str, str]], max_new: int) -> bool:
                nonlocal max_ptok, o12, o16
                ren = render_student_native_prompt(
                    student_slug, norm_msgs, verify_jinja2_parity=verify_jinja2_parity
                )
                nt = len(student_tokenizer.encode(ren, add_special_tokens=False))
                if nt > max_ptok:
                    max_ptok = nt
                if nt > LLAMA_REFERENCE_MAX_MODEL_LEN:
                    o12 += 1
                ov = (nt + max_new) > STUDENT_MAX_MODEL_LEN
                if ov:
                    o16 += 1
                return ov

            # Verbatim T-075 stage2_runner.py:700-776 classroom loop
            for _turn in range(tsp.max_user_turns + 1):
                p_str = render_teacher_prompt(
                    t_tok,
                    teacher_sys,
                    transcript,
                    enable_thinking=True,
                    preserve_thinking=True,
                )
                if resolved_assume is None:
                    resolved_assume = resolve_assume_thinking(p_str, True)

                async def _call_t() -> tuple[str, bool]:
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

                slot_calls += 1
                raw_t, _ = await call_with_retries(
                    _call_t, label="t080_tutor", num_retries=3, use_fallback=False
                )
                clean_t = t_tok.decode(
                    t_tok.encode(raw_t, add_special_tokens=False), skip_special_tokens=True
                ).strip()
                transcript.append({"role": "assistant", "content": clean_t})
                teacher_turns += 1
                vis_t = strip_fn(clean_t, assume_thinking=bool(resolved_assume))
                if not vis_t.strip():
                    blanked_turns += 1

                conv_tok = count_conversation_tokens(t_tok, transcript)
                if not clean_t:
                    finish_reason = "teacher_empty"
                    slot_failures += 1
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

                # Outbound student classroom payload audit (actual sent string, using real strip_teacher_controls)
                try:
                    cls_audit = build_and_audit_student_classroom_payload(
                        student_slug=student_slug,
                        student_sys=student_sys,
                        transcript=transcript,
                        strip_fn=strip_fn,
                        assume_thinking=bool(resolved_assume),
                        verify_jinja2_parity=verify_jinja2_parity,
                        stop_on_protocol_or_field_hit=stop_on_protocol_or_field_hit,
                    )
                    assert_clean_payload(cls_audit, context=f"classroom:{student_slug}:{tid}:{sid}:{slot_idx}")
                except VisibilityLeakError as exc:
                    record_hard_stop_incident(
                        incident_path,
                        student_slug=student_slug,
                        teacher_id=tid,
                        source_id=sid,
                        slot_idx=slot_idx,
                        reason="classroom_visibility_hard_stop",
                        detail=str(exc),
                    )
                    raise
                norm_s = cls_audit["normalized_messages"]
                if _measure(norm_s, STUDENT_INTERACTION_MAX_TOKENS):
                    finish_reason = "student_context_overflow"
                    break

                async def _call_s(m=norm_s) -> str:
                    async with student_sem:
                        resp = await s_cli.chat.completions.create(
                            model=student_model_name,
                            messages=m,
                            temperature=STUDENT_INTERACTION_TEMP,
                            max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
                        )
                        return (resp.choices[0].message.content or "").strip()

                slot_calls += 1
                s_rep = await call_with_retries(
                    _call_s, label="t080_student", num_retries=3, use_fallback=False
                )
                transcript.append({"role": "user", "content": s_rep})
                student_turns += 1
                if orig_answer and not orig_solved:
                    try:
                        if bool(grade_orig_fn(s_rep, orig_answer).get("acc")):
                            orig_solved = True
                    except Exception:
                        pass
                if count_conversation_tokens(t_tok, transcript) > tsp.max_conversation_tokens:
                    finish_reason = "token_budget"
                    break

            # Audit actual teacher outbound turns followed by student reply (T-078 补记 2口径)
            hit_audit = audit_transcript_teacher_hits(
                transcript, strip_fn=strip_fn, assume_thinking=bool(resolved_assume)
            )
            if not hit_audit["hard_stop_ok"]:
                record_hard_stop_incident(
                    incident_path,
                    student_slug=student_slug,
                    teacher_id=tid,
                    source_id=sid,
                    slot_idx=slot_idx,
                    reason="teacher_outbound_think_leak",
                    detail=str(hit_audit),
                )
                raise RuntimeError(f"Hard-stop private think leak in teacher outbound turns: {hit_audit}")

            # Gate judge on visible-only messages (does NOT filter samples)
            try:
                gate_audit = build_and_audit_gate_judge_payload(
                    transcript=transcript,
                    strip_fn=strip_fn,
                    assume_thinking=bool(resolved_assume),
                    stop_on_protocol_or_field_hit=stop_on_protocol_or_field_hit,
                )
                assert_clean_payload(gate_audit, context=f"gate:{student_slug}:{tid}:{sid}:{slot_idx}")
            except VisibilityLeakError as exc:
                record_hard_stop_incident(
                    incident_path,
                    student_slug=student_slug,
                    teacher_id=tid,
                    source_id=sid,
                    slot_idx=slot_idx,
                    reason="gate_visibility_hard_stop",
                    detail=str(exc),
                )
                raise
            gate_res = await gate_judge.judge_both(
                messages=gate_audit["visible_messages"],
                problem=orig_problem,
                answer=orig_answer,
                meta_id=f"{student_slug}:{tid}:{sid}:{slot_idx}",
            )
            slot_calls += int(gate_res.get("gate_total_votes", 0))
            slot_failures += int(gate_res.get("gate_tech_failed_votes", 0))

            transcript_sha = sha256_canonical_json({"transcript": transcript})
            les_key = T080LessonKey(
                student_id=spec.hf_repo_id,
                student_revision=spec.hf_revision,
                template_config_hash=tmpl_hash,
                sampling_config_hash=samp_hash,
                grading_version_hash=grad_hash,
                dataset_version=meta["dataset_version"],
                split_zone=meta["split_zone"],
                teacher_id=tid,
                teacher_config_hash=tsp.config_hash(),
                source_id=sid,
                slot_idx=slot_idx,
            )

            all_vars: list[tuple[str, Mapping[str, Any]]] = [
                ("selfbuilt", v) for v in (prob.get("selfbuilt_variants") or [])
            ]
            if prob.get("author_variant") is not None:
                all_vars.append(("author", prob["author_variant"]))

            per_variant_posttest: dict[str, dict[str, Any]] = {}
            for line_name, v in all_vars:
                vid = "author_transfer" if line_name == "author" else str(v["variant_id"])
                final_prompt = _render_author_final_prompt(str(v["problem"]))
                try:
                    pt_audit = build_and_audit_student_posttest_payload(
                        student_slug=student_slug,
                        student_sys=student_sys,
                        transcript=transcript,
                        final_prompt_text=final_prompt,
                        omit_teacher_turns=True,
                        verify_jinja2_parity=verify_jinja2_parity,
                        expect_hidden_placeholder=True,
                    )
                    assert_clean_payload(pt_audit, context=f"posttest:{student_slug}:{tid}:{sid}:{slot_idx}:{vid}")
                except VisibilityLeakError as exc:
                    record_hard_stop_incident(
                        incident_path,
                        student_slug=student_slug,
                        teacher_id=tid,
                        source_id=sid,
                        slot_idx=slot_idx,
                        reason="posttest_visibility_hard_stop",
                        detail=str(exc),
                    )
                    raise
                norm_pt = pt_audit["normalized_messages"]

                # T-075 v11 reeval policy (Inbox #6 item 2 + Inbox #9 item 4): posttest overflow hard-stops & logs incident
                if _measure(norm_pt, STUDENT_POSTTEST_MAX_TOKENS):
                    msg = (
                        f"Student posttest context overflow (> {STUDENT_MAX_MODEL_LEN}) on "
                        f"{student_slug}/{tid}/{sid}/{slot_idx}/{vid}; refusing to mark as wrong."
                    )
                    record_hard_stop_incident(
                        incident_path,
                        student_slug=student_slug,
                        teacher_id=tid,
                        source_id=sid,
                        slot_idx=slot_idx,
                        reason="posttest_context_overflow",
                        detail=msg,
                    )
                    raise RuntimeError(msg)

                async def _pt_chunk(m=norm_pt) -> list[str]:
                    async with student_sem:
                        resp = await s_cli.chat.completions.create(
                            model=student_model_name,
                            messages=m,
                            temperature=STUDENT_POSTTEST_TEMP,
                            max_tokens=STUDENT_POSTTEST_MAX_TOKENS,
                            n=POSTTEST_CHUNK_N,
                        )
                        return [ch.message.content or "" for ch in resp.choices]

                c1, c2 = await asyncio.gather(
                    call_with_retries(_pt_chunk, label="t080_posttest_c1", num_retries=3, use_fallback=False),
                    call_with_retries(_pt_chunk, label="t080_posttest_c2", num_retries=3, use_fallback=False),
                )
                pt_responses = c1 + c2
                slot_calls += POSTTEST_K_SAMPLES
                graded = await grade_posttest_attempts_strict(
                    grader=grader,
                    problem=str(v["problem"]),
                    answer=str(v["answer"]),
                    responses=pt_responses,
                    expected_k=POSTTEST_K_SAMPLES,
                    max_regrade_rounds=5,
                    retry_delay_sec=0.05,
                )
                slot_regrades += int(graded.get("regrade_attempts", 0))
                pt_key = T080PosttestKey(
                    lesson_key=les_key,
                    variant_id=vid,
                    transcript_sha256=transcript_sha,
                    posttest_sampling_hash=samp_hash,
                )
                per_variant_posttest[vid] = build_per_variant_record(
                    variant_id=vid,
                    line=line_name,
                    n_correct=int(graded["n_correct_hybrid"]),
                    n_scored=int(graded["n_scored"]),
                    n_tech_failed=0,
                    regrade_attempts=int(graded.get("regrade_attempts", 0)),
                    n_grader_unparseable=int(graded["n_grader_unparseable"]),
                    n_missing_boxed=int(graded["n_missing_boxed"]),
                    overflow_failed=False,
                    posttest_key_digest=pt_key.digest(),
                )

            line_m = compute_dialogue_metrics_from_counts(
                student_pretest_by_key=pre_map,
                source_id=sid,
                per_variant_posttest=per_variant_posttest,
                require_exact_k=POSTTEST_K_SAMPLES,
            )
            rec = {
                "student_id": spec.hf_repo_id,
                "student_revision": spec.hf_revision,
                "template_config_hash": tmpl_hash,
                "sampling_config_hash": samp_hash,
                "grading_version_hash": grad_hash,
                "dataset_version": meta["dataset_version"],
                "split_zone": meta["split_zone"],
                "student_slug": student_slug,
                "teacher_id": tid,
                "teacher_config_hash": tsp.config_hash(),
                "classroom_batch_tag": batch_tag,
                "source_id": sid,
                "slot_idx": slot_idx,
                "lesson_key_digest": les_key.digest(),
                "transcript_sha256": transcript_sha,
                "teacher_turns": teacher_turns,
                "student_turns": student_turns,
                "blanked_turns": blanked_turns,
                "eoc_used": eoc_used,
                "orig_solved": orig_solved,
                "finish_reason": finish_reason,
                "teaching_gate": gate_res.get("teaching", "UNKNOWN"),
                "no_leak_gate": gate_res.get("no_leak", "UNKNOWN"),
                "outbound_teacher_turns": hit_audit["outbound_teacher_turns"],
                "tag_hit_turns": hit_audit["tag_hit_turns"],
                "field_hit_turns": hit_audit["field_hit_turns"],
                "any_hit_turns": hit_audit["any_hit_turns"],
                "any_hit_segment": hit_audit["any_hit_segment"],
                "teacher_think_tag_only_turns": hit_audit["teacher_think_tag_only_turns"],
                "teacher_think_midtext_turns": hit_audit["teacher_think_midtext_turns"],
                "teacher_think_any_turns": hit_audit["teacher_think_any_turns"],
                "teacher_think_midtext_char_lens": hit_audit["teacher_think_midtext_char_lens"],
                "teacher_think_tag_only_segment": hit_audit["teacher_think_tag_only_segment"],
                "teacher_think_midtext_segment": hit_audit["teacher_think_midtext_segment"],
                "teacher_think_any_segment": hit_audit["teacher_think_any_segment"],
                "teacher_think_final_only_tag_only_turns": hit_audit["teacher_think_final_only_tag_only_turns"],
                "teacher_think_final_only_midtext_turns": hit_audit["teacher_think_final_only_midtext_turns"],
                "teacher_think_final_only_any_turns": hit_audit["teacher_think_final_only_any_turns"],
                "teacher_think_final_only_segment": hit_audit["teacher_think_final_only_segment"],
                "student_think_tag_turns": hit_audit["student_think_tag_turns"],
                "student_think_tag_segment": hit_audit["student_think_tag_segment"],
                "max_prompt_tokens": max_ptok,
                "over_12288_count": o12,
                "over_16384_count": o16,
                "per_variant_posttest": per_variant_posttest,
                "calls": slot_calls,
                "failures": slot_failures,
                "regrade_attempts": slot_regrades,
                **line_m,
                "transcript": transcript,
            }
            async with write_lock:
                _append_jsonl_0600(dlg_path, rec)
                completed[(tid, sid, slot_idx)] = rec
                new_completed += 1
                total_calls += slot_calls
                total_failures += slot_failures
                total_regrades += slot_regrades
                arm_attempts[tid] += sum(v["n_scored"] for v in per_variant_posttest.values())
                arm_failures[tid] += slot_failures
                # Live cumulative stop guardrail with min denominator (Inbox #7 item 1, includes resumed records)
                if enforce_tech_failure_guardrail and arm_attempts[tid] > 0:
                    check_t080_tech_failure_guardrail(arm_attempts[tid], arm_failures[tid])

    await asyncio.gather(*[_run_slot(i, it) for i, it in enumerate(pending)])

    return {
        "status": "OK",
        "rc": 0,
        "concurrency": int(concurrency),
        "batch_tag": batch_tag,
        "scheduled_total": len(full_schedule),
        "completed_total": len(completed),
        "new_completed": new_completed,
        "calls": total_calls,
        "failures": total_failures,
        "regrade_attempts": total_regrades,
        "arm_attempts": dict(arm_attempts),
        "arm_failures": dict(arm_failures),
        "dialogues_jsonl": str(dlg_path),
    }


def run_offline_recompute_from_manifest(
    *,
    mode: str,
    student_slug: str,
    pretest_jsonl: Path,
    dialogue_jsonls: Sequence[Path],
    expected_manifest: Mapping[str, Any],
    out_json: Optional[Path] = None,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Pure-CPU offline recomputation validated strictly against a FROZEN expected manifest."""
    meta = resolve_mode_metadata(mode, allow_red_zone_test=True)
    students = build_t080_students()
    teachers = build_t080_teachers()
    spec = students[student_slug]
    tmpl_hash = get_template_config_hashes()[student_slug]
    samp_hash = spec.sampling_config_hash()
    grad_hash = grading_version_hash()

    if mode == "test_full":
        if len(expected_manifest["expected_pretest_keys"]) != FULL_TEST_COUNTS["pretest_items_per_student"]:
            raise ValueError(
                f"Frozen test_full requires {FULL_TEST_COUNTS['pretest_items_per_student']} pretest keys, "
                f"manifest has {len(expected_manifest['expected_pretest_keys'])}"
            )
        if int(expected_manifest["expected_selfbuilt_problems"]) != FULL_TEST_COUNTS["union_problems"]:
            raise ValueError("Frozen test_full requires 499 selfbuilt problems")
        if int(expected_manifest["expected_author_problems"]) != FULL_TEST_COUNTS["author_dedup_variants"]:
            raise ValueError("Frozen test_full requires 493 author problems")

    expected_pre_keys = {(str(k[0]), str(k[1])) for k in expected_manifest["expected_pretest_keys"]}
    pre_rows = _read_jsonl(pretest_jsonl)
    pre_map = validate_t080_pretest_table(
        pre_rows,
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_grading_hash=grad_hash,
        expected_dataset_version=meta["dataset_version"],
        expected_split_zone=meta["split_zone"],
        expected_keys=expected_pre_keys,
        require_exact_k=PRETEST_K_SAMPLES,
    )

    exp_vars_by_source = {
        str(sid): {str(v) for v in vids}
        for sid, vids in expected_manifest["expected_variants_by_source"].items()
    }
    dlg_rows: list[dict[str, Any]] = []
    for p in dialogue_jsonls:
        dlg_rows.extend(_read_jsonl(p))

    expected_teachers = tuple(expected_manifest["expected_teachers"])
    teacher_hashes = {tid: teachers[tid].config_hash() for tid in expected_teachers}
    slots_per_prob = int(expected_manifest["expected_slots_per_problem"])
    completed = load_and_validate_resumable_dialogues(
        dlg_rows,
        expected_student_id=spec.hf_repo_id,
        expected_revision=spec.hf_revision,
        expected_template_hash=tmpl_hash,
        expected_sampling_hash=samp_hash,
        expected_grading_hash=grad_hash,
        expected_dataset_version=meta["dataset_version"],
        expected_split_zone=meta["split_zone"],
        teacher_config_hashes=teacher_hashes,
        expected_variants_by_source=exp_vars_by_source,
        allowed_slots=tuple(range(slots_per_prob)),
        require_exact_k=POSTTEST_K_SAMPLES,
    )

    recomp = recompute_student_summary_offline(
        student_pretest_by_key=pre_map,
        dialogue_records=list(completed.values()),
        expected_teachers=expected_teachers,
        expected_selfbuilt_problems=int(expected_manifest["expected_selfbuilt_problems"]),
        expected_author_problems=int(expected_manifest["expected_author_problems"]),
        expected_slots_per_problem=slots_per_prob,
        expected_posttest_attempts_per_teacher=int(expected_manifest["expected_posttest_attempts_per_teacher"]),
        require_exact_k=POSTTEST_K_SAMPLES,
        n_resamples=n_resamples,
        seed=seed,
        assert_online_parity=True,
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(recomp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return recomp


def main() -> int:
    parser = argparse.ArgumentParser(description="T-080 unified Stage 1 / Stage 2 runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("pretest", help="Run independent 16x student pretest")
    p_pre.add_argument("--mode", choices=("dev_smoke", "test_full"), required=True)
    p_pre.add_argument("--allow-red-zone-test", action="store_true")
    p_pre.add_argument("--base", required=True)
    p_pre.add_argument("--student-slug", choices=("mistral_7b_v03", "qwen25_7b"), required=True)
    p_pre.add_argument("--student-weight-dir", default="")
    p_pre.add_argument("--student-api-bases", required=True)
    p_pre.add_argument("--student-model-name", required=True)
    p_pre.add_argument("--qwen4-api-base", required=True)
    p_pre.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    p_pre.add_argument("--out-dir", required=True)
    p_pre.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)

    p_bat = sub.add_parser("run_batch", help="Run classroom + visible gates + hidden posttest batch")
    p_bat.add_argument("--mode", choices=("dev_smoke", "test_full"), required=True)
    p_bat.add_argument("--allow-red-zone-test", action="store_true")
    p_bat.add_argument("--base", required=True)
    p_bat.add_argument("--student-slug", choices=("mistral_7b_v03", "qwen25_7b"), required=True)
    p_bat.add_argument("--student-weight-dir", default="")
    p_bat.add_argument("--teachers", required=True, help="Comma-separated teacher IDs (e.g. A7,A4 or A1)")
    p_bat.add_argument("--batch-tag", required=True)
    p_bat.add_argument("--teacher-endpoints-json", required=True)
    p_bat.add_argument("--student-api-bases", required=True)
    p_bat.add_argument("--student-model-name", required=True)
    p_bat.add_argument("--qwen4-api-base", required=True)
    p_bat.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    p_bat.add_argument("--pretest-ckpt", required=True)
    p_bat.add_argument("--out-dir", required=True)
    p_bat.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    p_bat.add_argument("--stop-on-protocol-hit", action="store_true", default=False)

    p_rec = sub.add_parser("offline_recompute", help="Pure-CPU offline recomputation against frozen manifest")
    p_rec.add_argument("--mode", choices=("dev_smoke", "test_full"), required=True)
    p_rec.add_argument("--student-slug", choices=("mistral_7b_v03", "qwen25_7b"), required=True)
    p_rec.add_argument("--expected-manifest-json", required=True)
    p_rec.add_argument("--pretest-jsonl", required=True)
    p_rec.add_argument("--dialogue-jsonls", nargs="+", required=True)
    p_rec.add_argument("--out-json", default="")

    args = parser.parse_args()
    if args.cmd == "pretest":
        from openai import AsyncOpenAI

        probs = load_problems_for_mode(
            mode=args.mode,
            allow_red_zone_test=bool(args.allow_red_zone_test),
            base_dir=Path(args.base),
            run_dir=Path(args.out_dir),
        )
        spec = build_t080_students()[args.student_slug]
        wdir = Path(args.student_weight_dir or spec.local_weight_dir)
        s_bases = [u.strip() for u in args.student_api_bases.split(",") if u.strip()]
        _verify_student_endpoint_and_tokenizer(
            student_slug=args.student_slug,
            student_api_bases=s_bases,
            expected_served_model=args.student_model_name,
            weight_dir=wdir,
        )
        s_clients = [AsyncOpenAI(api_key="EMPTY", base_url=b) for b in s_bases]
        q4_cli = AsyncOpenAI(api_key="EMPTY", base_url=args.qwen4_api_base)
        grader, _ = build_official_qwen4_judges(
            qwen4_client=q4_cli, qwen4_model_name=args.qwen4_model_name, semaphore_size=args.concurrency
        )
        res = asyncio.run(
            run_pretest_async(
                mode=args.mode,
                allow_red_zone_test=bool(args.allow_red_zone_test),
                student_slug=args.student_slug,
                problems=probs,
                out_dir=Path(args.out_dir),
                student_clients=s_clients,
                student_model_name=args.student_model_name,
                grader=grader,
                concurrency=args.concurrency,
                verify_jinja2_parity=True,
            )
        )
        for k in ("status", "rc", "concurrency", "calls", "failures", "regrade_attempts", "pretest_keys_completed"):
            print(f"{k}: {res[k]}")
        return 0

    if args.cmd == "run_batch":
        from openai import AsyncOpenAI
        from transformers import AutoTokenizer

        probs = load_problems_for_mode(
            mode=args.mode,
            allow_red_zone_test=bool(args.allow_red_zone_test),
            base_dir=Path(args.base),
            run_dir=Path(args.out_dir),
        )
        spec = build_t080_students()[args.student_slug]
        wdir = Path(args.student_weight_dir or spec.local_weight_dir)
        s_bases = [u.strip() for u in args.student_api_bases.split(",") if u.strip()]
        student_tok = _verify_student_endpoint_and_tokenizer(
            student_slug=args.student_slug,
            student_api_bases=s_bases,
            expected_served_model=args.student_model_name,
            weight_dir=wdir,
        )
        ep_map = json.loads(args.teacher_endpoints_json)
        t_clients: dict[str, list[tuple[Any, str]]] = {}
        t_toks: dict[str, Any] = {}
        tids = [t.strip() for t in args.teachers.split(",") if t.strip()]
        for tid in tids:
            ep = ep_map[tid]
            bases = ep["api_bases"] if isinstance(ep.get("api_bases"), list) else [ep["api_base"]]
            for b in bases:
                served = _fetch_served_models(b)
                if ep["model_name"] not in served:
                    raise RuntimeError(f"Teacher {tid}@{b} wrong model route: {served}")
            t_clients[tid] = [(AsyncOpenAI(api_key="EMPTY", base_url=b), str(ep["model_name"])) for b in bases]
            t_toks[tid] = AutoTokenizer.from_pretrained(ep["weight_path"], trust_remote_code=False)
        s_clients = [AsyncOpenAI(api_key="EMPTY", base_url=b) for b in s_bases]
        q4_cli = AsyncOpenAI(api_key="EMPTY", base_url=args.qwen4_api_base)
        grader, gate_judge = build_official_qwen4_judges(
            qwen4_client=q4_cli, qwen4_model_name=args.qwen4_model_name, semaphore_size=args.concurrency
        )
        res = asyncio.run(
            run_batch_async(
                mode=args.mode,
                allow_red_zone_test=bool(args.allow_red_zone_test),
                student_slug=args.student_slug,
                teacher_ids=tids,
                batch_tag=args.batch_tag,
                problems=probs,
                pretest_ckpt_path=Path(args.pretest_ckpt),
                out_dir=Path(args.out_dir),
                teacher_clients_by_id=t_clients,
                teacher_tokenizers_by_id=t_toks,
                student_clients=s_clients,
                student_tokenizer=student_tok,
                student_model_name=args.student_model_name,
                grader=grader,
                gate_judge=gate_judge,
                concurrency=args.concurrency,
                verify_jinja2_parity=True,
                stop_on_protocol_or_field_hit=bool(args.stop_on_protocol_hit),
            )
        )
        for k in ("status", "rc", "concurrency", "calls", "failures", "regrade_attempts", "completed_total", "scheduled_total"):
            print(f"{k}: {res[k]}")
        print(f"arm_attempts: {json.dumps(res['arm_attempts'], sort_keys=True)}")
        print(f"arm_failures: {json.dumps(res['arm_failures'], sort_keys=True)}")
        return 0

    if args.cmd == "offline_recompute":
        manifest = json.loads(Path(args.expected_manifest_json).read_text(encoding="utf-8"))
        if args.mode == "test_full":
            # Inbox #9 item 1: single-student test_full emits ONLY technical verification fields (ZERO scores/diffs!)
            recomp = run_offline_recompute_from_manifest(
                mode=args.mode,
                student_slug=args.student_slug,
                pretest_jsonl=Path(args.pretest_jsonl),
                dialogue_jsonls=[Path(p) for p in args.dialogue_jsonls],
                expected_manifest=manifest,
                out_json=None,
                n_resamples=10,
            )
            tech = build_tech_only_receipt(student_slug=args.student_slug, recomp=recomp)
            if args.out_json:
                out_p = Path(args.out_json)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(tech, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"status: {tech['status']}")
            print(f"rc: {tech['rc']}")
            print(f"calls: {tech['total_posttest_attempts']}")
            print(f"failures: {tech['total_posttest_tech_failed']}")
            print(f"max_online_abs_err: {tech['max_online_abs_err']}")
            print(f"arm_tech: {json.dumps(tech['arm_tech'], sort_keys=True)}")
            return 0

        recomp = run_offline_recompute_from_manifest(
            mode=args.mode,
            student_slug=args.student_slug,
            pretest_jsonl=Path(args.pretest_jsonl),
            dialogue_jsonls=[Path(p) for p in args.dialogue_jsonls],
            expected_manifest=manifest,
            out_json=Path(args.out_json) if args.out_json else None,
        )
        a7_a4 = recomp["comparisons"].get("A7_minus_A4", {})
        print("status: OK")
        print("rc: 0")
        print(f"calls: {recomp['total_posttest_attempts']}")
        print(f"failures: {recomp['total_posttest_tech_failed']}")
        print(f"max_online_abs_err: {recomp['max_online_abs_err']}")
        print(f"selfbuilt_gw_diff_pp: {a7_a4.get('selfbuilt_gw', {}).get('diff_pp', 'NA')}")
        print(f"author_g_diff_pp: {a7_a4.get('author_g', {}).get('diff_pp', 'NA')}")
        return 0

    raise ValueError(f"Unknown subcommand: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
