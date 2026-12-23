"""T-080 unified runnable entrypoint for Stage 1 (Dev-100 yellow smoke) and Stage 2 (Test-500 red test).

Single code path for dev_smoke and test_full (only dataset & slot count differ):
  - pretest: 16x independent student pretest with strict regrade & resumable checkpointing
  - run_batch: full classroom rollout (A7+A4 interleaved same batch; A1 separate batch) ->
               real strip_teacher_controls outbound visibility audit (hard-stop on think/posttest/template;
               count-only on protocol/field hits per Inbox #5) -> Qwen4 visible two-gate ->
               hidden-teacher posttest (16x/variant, strict regrade) -> per-variant persistence ->
               1% tech-failure stop guardrail
  - offline_recompute: pure-CPU independent recomputation against FROZEN expected manifest
                       (NEVER derives expected keys from input files!)
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Optional, Sequence
import urllib.request

from training.t056_test500.dataset_500 import (
    build_pretest_items_500,
    build_test500_union,
)
from training.t070_csbsp_supplement.arm_configs import (
    load_author_student_prompt_template,
    load_author_teacher_prompt_template,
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
    summarize_student_pretest_distribution,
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
from training.t080_student_family_test.visibility import (
    assert_clean_payload,
    audit_transcript_teacher_hits,
    build_and_audit_gate_judge_payload,
    build_and_audit_student_classroom_payload,
    build_and_audit_student_posttest_payload,
    get_real_strip_teacher_controls,
)

END_OF_CONVERSATION = "<END_OF_CONVERSATION>"
FINAL_POSTTEST_TEMPLATE = (
    "Now solve the following related problem on your own. "
    "Show your reasoning and put your final answer in \\boxed{{}}.\n\n{problem}"
)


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
    synthetic_problems: Optional[Sequence[Mapping[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Load authoritative problem list for dev_smoke (yellow Dev-100) or test_full (red Test-500)."""
    meta = resolve_mode_metadata(mode, allow_red_zone_test=allow_red_zone_test)
    if synthetic_problems is not None:
        return [dict(p) for p in synthetic_problems]
    if base_dir is None:
        raise ValueError("base_dir is required when synthetic_problems is None")

    if mode == "dev_smoke":
        from training.t075_student_family.stage1_runner import load_dev100_problems_for_t075

        all_dev = load_dev100_problems_for_t075(base_dir)
        smoke_ids = set(
            select_deterministic_smoke_problem_ids(
                [str(p["source_id"]) for p in all_dev],
                n_smoke=int(meta["n_smoke_problems"]),
            )
        )
        return [p for p in all_dev if str(p["source_id"]) in smoke_ids]

    # mode == "test_full" (already gated by allow_red_zone_test=True)
    bundle_dir = base_dir / "t021_bundle"
    author_parquet = base_dir / "data" / "author494_eval" / "test.parquet"
    if not author_parquet.is_file():
        author_parquet = Path("data/author494_eval/test.parquet")
    union = build_test500_union(bundle_dir, author_parquet, require_exact_totals=True)
    return list(union["problems"])


def _http_post_json(url: str, payload: Mapping[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class SimpleOpenAIClient:
    """Lightweight stdlib async OpenAI-compatible client (works on Pro 5000 vLLM AND bare cu04 fake server)."""

    def __init__(self, api_base: str) -> None:
        self.api_base = api_base.rstrip("/")

    async def chat_completions(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        temperature: float,
        max_tokens: int,
        n: int = 1,
    ) -> list[str]:
        payload = {
            "model": model,
            "messages": list(messages),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "n": int(n),
        }
        res = await asyncio.get_running_loop().run_in_executor(
            None, _http_post_json, f"{self.api_base}/chat/completions", payload
        )
        return [str((ch.get("message") or {}).get("content") or "") for ch in (res.get("choices") or [])]

    async def text_completions(
        self,
        *,
        model: str,
        prompt: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> tuple[str, str]:
        payload = {
            "model": model,
            "prompt": prompt,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
            "skip_special_tokens": False,
            "include_stop_str_in_output": True,
        }
        res = await asyncio.get_running_loop().run_in_executor(
            None, _http_post_json, f"{self.api_base}/completions", payload
        )
        ch = (res.get("choices") or [{}])[0]
        return str(ch.get("text") or ""), str(ch.get("finish_reason") or "stop")


def _default_teacher_prompt_render(teacher_sys: str, transcript: Sequence[Mapping[str, str]]) -> str:
    parts = [f"<|im_start|>system\n{teacher_sys}<|im_end|>"]
    for m in transcript:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
    parts.append("<|im_start|>assistant\n<think>\n")
    return "\n".join(parts)


async def run_pretest_async(
    *,
    mode: str,
    allow_red_zone_test: bool,
    student_slug: str,
    problems: Sequence[Mapping[str, Any]],
    out_dir: Path,
    student_clients: Sequence[SimpleOpenAIClient],
    student_model_name: str,
    grader: Any,
    concurrency: int = 8,
    verify_jinja2_parity: bool = False,
) -> dict[str, Any]:
    """Run independent 16-sample student pretest with strict regrade and resumable checkpointing."""
    meta = resolve_mode_metadata(mode, allow_red_zone_test=allow_red_zone_test)
    students = build_t080_students()
    spec = students[student_slug]
    tmpl_hash = get_template_config_hashes()[student_slug]
    samp_hash = spec.sampling_config_hash()
    grad_hash = grading_version_hash()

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

    items = build_pretest_items_500(problems)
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
            raw_msgs = [{"role": "user", "content": FINAL_POSTTEST_TEMPLATE.format(problem=item["problem"])}]
            norm_msgs = normalize_messages_for_student(student_slug, raw_msgs)
            _ = render_student_native_prompt(student_slug, norm_msgs, verify_jinja2_parity=verify_jinja2_parity)
            c1, c2 = await asyncio.gather(
                cli.chat_completions(
                    model=student_model_name,
                    messages=norm_msgs,
                    temperature=STUDENT_PRETEST_TEMP,
                    max_tokens=STUDENT_PRETEST_MAX_TOKENS,
                    n=POSTTEST_CHUNK_N,
                ),
                cli.chat_completions(
                    model=student_model_name,
                    messages=norm_msgs,
                    temperature=STUDENT_PRETEST_TEMP,
                    max_tokens=STUDENT_PRETEST_MAX_TOKENS,
                    n=POSTTEST_CHUNK_N,
                ),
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

    # Final completeness validation against frozen manifest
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
    teacher_clients_by_id: Mapping[str, Sequence[tuple[SimpleOpenAIClient, str]]],
    student_clients: Sequence[SimpleOpenAIClient],
    student_model_name: str,
    grader: Any,
    gate_judge: Any,
    concurrency: int = 4,
    max_slots: Optional[int] = None,
    verify_jinja2_parity: bool = False,
    stop_on_protocol_or_field_hit: bool = False,
) -> dict[str, Any]:
    """Run classroom -> visible gate -> hidden posttest for a teacher batch with strict resume."""
    meta = resolve_mode_metadata(mode, allow_red_zone_test=allow_red_zone_test)
    students = build_t080_students()
    teachers = build_t080_teachers()
    spec = students[student_slug]
    tmpl_hash = get_template_config_hashes()[student_slug]
    samp_hash = spec.sampling_config_hash()
    grad_hash = grading_version_hash()
    strip_fn = get_real_strip_teacher_controls()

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

    probs_by_sid = {str(p["source_id"]): p for p in problems}
    full_schedule = build_interleaved_dialogue_schedule(
        [str(p["source_id"]) for p in problems],
        list(teacher_ids),
        slots_per_problem=int(meta["slots_per_problem"]),
    )
    pending = plan_resumable_pending_slots(full_schedule, completed)
    if max_slots is not None:
        pending = pending[: int(max_slots)]

    sem = asyncio.Semaphore(int(concurrency))
    write_lock = asyncio.Lock()
    new_completed = 0
    total_calls = 0
    total_failures = 0
    total_regrades = 0
    arm_attempts: dict[str, int] = {tid: 0 for tid in teacher_ids}
    arm_failures: dict[str, int] = {tid: 0 for tid in teacher_ids}

    async def _run_slot(idx: int, item: Mapping[str, Any]) -> None:
        nonlocal new_completed, total_calls, total_failures, total_regrades
        tid = str(item["teacher_id"])
        sid = str(item["source_id"])
        slot_idx = int(item["slot_idx"])
        async with sem:
            prob = probs_by_sid[sid]
            orig_problem = str(prob["problem"])
            orig_answer = str(prob.get("answer") or "")
            tsp = teachers[tid]
            t_pool = teacher_clients_by_id[tid]
            t_cli, t_model = t_pool[idx % len(t_pool)]
            s_cli = student_clients[idx % len(student_clients)]

            teacher_sys = teacher_tmpl.format(problem=orig_problem)
            student_sys = student_tmpl.format(problem=orig_problem)
            opening = STUDENT_OPENING_TEMPLATE.format(problem=orig_problem)
            transcript: list[dict[str, str]] = [{"role": "user", "content": opening}]

            teacher_turns = 0
            student_turns = 0
            blanked_turns = 0
            eoc_used = False
            finish_reason = "running"
            slot_calls = 0
            slot_failures = 0
            slot_regrades = 0

            for _turn in range(tsp.max_user_turns + 1):
                prompt_str = _default_teacher_prompt_render(teacher_sys, transcript)
                raw_t, _ = await t_cli.text_completions(
                    model=t_model,
                    prompt=prompt_str,
                    temperature=tsp.temperature,
                    top_p=tsp.top_p,
                    max_tokens=tsp.max_tokens_per_turn,
                )
                slot_calls += 1
                clean_t = raw_t.replace("<|im_end|>", "").strip()
                transcript.append({"role": "assistant", "content": clean_t})
                teacher_turns += 1

                vis_t = strip_fn(clean_t, assume_thinking=bool(tsp.assume_thinking))
                if not vis_t.strip():
                    blanked_turns += 1

                if END_OF_CONVERSATION in clean_t and (teacher_turns - 1) >= tsp.min_teacher_turns_before_eoc:
                    eoc_used = True
                    finish_reason = "end_of_conversation"
                    break
                if teacher_turns >= tsp.max_user_turns + 1:
                    finish_reason = "max_teacher_turns"
                    break

                # Outbound student classroom payload audit (actual sent string!)
                cls_audit = build_and_audit_student_classroom_payload(
                    student_slug=student_slug,
                    student_sys=student_sys,
                    transcript=transcript,
                    strip_fn=strip_fn,
                    assume_thinking=bool(tsp.assume_thinking),
                    verify_jinja2_parity=verify_jinja2_parity,
                    stop_on_protocol_or_field_hit=stop_on_protocol_or_field_hit,
                )
                assert_clean_payload(cls_audit, context=f"classroom:{student_slug}:{tid}:{sid}:{slot_idx}")

                stu_replies = await s_cli.chat_completions(
                    model=student_model_name,
                    messages=cls_audit["normalized_messages"],
                    temperature=STUDENT_INTERACTION_TEMP,
                    max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
                    n=1,
                )
                slot_calls += 1
                stu_txt = stu_replies[0] if stu_replies else ""
                transcript.append({"role": "user", "content": stu_txt})
                student_turns += 1

            # Audit actual teacher outbound turns followed by student reply (T-078 补记 2口径)
            hit_audit = audit_transcript_teacher_hits(
                transcript, strip_fn=strip_fn, assume_thinking=bool(tsp.assume_thinking)
            )
            if not hit_audit["hard_stop_ok"]:
                raise RuntimeError(f"Hard-stop private think leak in teacher outbound turns: {hit_audit}")

            # Gate judge on visible-only messages (does NOT filter samples)
            gate_audit = build_and_audit_gate_judge_payload(
                transcript=transcript,
                strip_fn=strip_fn,
                assume_thinking=bool(tsp.assume_thinking),
                stop_on_protocol_or_field_hit=stop_on_protocol_or_field_hit,
            )
            assert_clean_payload(gate_audit, context=f"gate:{student_slug}:{tid}:{sid}:{slot_idx}")
            gate_res = await gate_judge.judge_both(
                messages=gate_audit["visible_messages"],
                problem=orig_problem,
                answer=orig_answer,
                meta_id=f"{student_slug}:{tid}:{sid}:{slot_idx}",
            )
            slot_calls += int(gate_res.get("gate_total_votes", 0))
            slot_failures += int(gate_res.get("gate_tech_failed_votes", 0))

            transcript_sha = hashlib.sha256(
                json.dumps(transcript, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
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

            # Hidden-teacher posttest across all selfbuilt variants (+ author_variant if present)
            all_vars: list[tuple[str, Mapping[str, Any]]] = [
                ("selfbuilt", v) for v in (prob.get("selfbuilt_variants") or [])
            ]
            if prob.get("author_variant") is not None:
                all_vars.append(("author", prob["author_variant"]))

            per_variant_posttest: dict[str, dict[str, Any]] = {}
            for line_name, v in all_vars:
                vid = "author_transfer" if line_name == "author" else str(v["variant_id"])
                final_prompt = FINAL_POSTTEST_TEMPLATE.format(problem=v["problem"])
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

                c1, c2 = await asyncio.gather(
                    s_cli.chat_completions(
                        model=student_model_name,
                        messages=pt_audit["normalized_messages"],
                        temperature=STUDENT_POSTTEST_TEMP,
                        max_tokens=STUDENT_POSTTEST_MAX_TOKENS,
                        n=POSTTEST_CHUNK_N,
                    ),
                    s_cli.chat_completions(
                        model=student_model_name,
                        messages=pt_audit["normalized_messages"],
                        temperature=STUDENT_POSTTEST_TEMP,
                        max_tokens=STUDENT_POSTTEST_MAX_TOKENS,
                        n=POSTTEST_CHUNK_N,
                    ),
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
                "finish_reason": finish_reason,
                "teaching_gate": gate_res.get("teaching", "UNKNOWN"),
                "no_leak_gate": gate_res.get("no_leak", "UNKNOWN"),
                "outbound_teacher_turns": hit_audit["outbound_teacher_turns"],
                "tag_hit_turns": hit_audit["tag_hit_turns"],
                "field_hit_turns": hit_audit["field_hit_turns"],
                "any_hit_turns": hit_audit["any_hit_turns"],
                "any_hit_segment": hit_audit["any_hit_segment"],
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

    await asyncio.gather(*[_run_slot(i, it) for i, it in enumerate(pending)])

    # Enforce 1% technical failure guardrail per arm
    for tid in teacher_ids:
        if arm_attempts[tid] > 0:
            check_tech_failure_guardrail(arm_attempts[tid], arm_failures[tid])

    return {
        "status": "OK",
        "rc": 0,
        "batch_tag": batch_tag,
        "scheduled_total": len(full_schedule),
        "completed_total": len(completed),
        "new_completed": new_completed,
        "calls": total_calls,
        "failures": total_failures,
        "regrade_attempts": total_regrades,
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

    # For test_full, cross-check manifest against frozen card counts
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


def _build_live_grader_and_gate_judge(qwen4_api_base: str) -> tuple[Any, Any]:
    from training.routeA_reward.hybrid_grader import HybridMathGrader
    from training.t048_qwen4_gate.qwen4_gate_judge import Qwen4GateJudge

    grader = HybridMathGrader(
        qwen4_api_base=qwen4_api_base,
        qwen4_model_name="qwen4-35b-a3b",
    )
    gate_judge = Qwen4GateJudge(
        api_base=qwen4_api_base,
        model_name="qwen4-35b-a3b",
    )
    return grader, gate_judge


def main() -> int:
    parser = argparse.ArgumentParser(description="T-080 unified Stage 1 / Stage 2 runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("pretest", help="Run independent 16x student pretest")
    p_pre.add_argument("--mode", choices=("dev_smoke", "test_full"), required=True)
    p_pre.add_argument("--allow-red-zone-test", action="store_true")
    p_pre.add_argument("--base", required=True)
    p_pre.add_argument("--student-slug", choices=("mistral_7b_v03", "qwen25_7b"), required=True)
    p_pre.add_argument("--student-api-bases", required=True)
    p_pre.add_argument("--student-model-name", required=True)
    p_pre.add_argument("--qwen4-api-base", required=True)
    p_pre.add_argument("--out-dir", required=True)
    p_pre.add_argument("--concurrency", type=int, default=8)

    p_bat = sub.add_parser("run_batch", help="Run classroom + visible gates + hidden posttest batch")
    p_bat.add_argument("--mode", choices=("dev_smoke", "test_full"), required=True)
    p_bat.add_argument("--allow-red-zone-test", action="store_true")
    p_bat.add_argument("--base", required=True)
    p_bat.add_argument("--student-slug", choices=("mistral_7b_v03", "qwen25_7b"), required=True)
    p_bat.add_argument("--teachers", required=True, help="Comma-separated teacher IDs (e.g. A7,A4 or A1)")
    p_bat.add_argument("--batch-tag", required=True)
    p_bat.add_argument("--teacher-endpoints-json", required=True)
    p_bat.add_argument("--student-api-bases", required=True)
    p_bat.add_argument("--student-model-name", required=True)
    p_bat.add_argument("--qwen4-api-base", required=True)
    p_bat.add_argument("--pretest-ckpt", required=True)
    p_bat.add_argument("--out-dir", required=True)
    p_bat.add_argument("--concurrency", type=int, default=4)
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
        probs = load_problems_for_mode(
            mode=args.mode,
            allow_red_zone_test=bool(args.allow_red_zone_test),
            base_dir=Path(args.base),
        )
        s_clients = [SimpleOpenAIClient(u.strip()) for u in args.student_api_bases.split(",") if u.strip()]
        grader, _ = _build_live_grader_and_gate_judge(args.qwen4_api_base)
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
        for k in ("status", "rc", "calls", "failures", "regrade_attempts", "pretest_keys_completed"):
            print(f"{k}: {res[k]}")
        return 0

    if args.cmd == "run_batch":
        probs = load_problems_for_mode(
            mode=args.mode,
            allow_red_zone_test=bool(args.allow_red_zone_test),
            base_dir=Path(args.base),
        )
        ep_map = json.loads(args.teacher_endpoints_json)
        t_clients: dict[str, list[tuple[SimpleOpenAIClient, str]]] = {}
        tids = [t.strip() for t in args.teachers.split(",") if t.strip()]
        for tid in tids:
            ep = ep_map[tid]
            bases = ep["api_bases"] if "api_bases" in ep else [ep["api_base"]]
            t_clients[tid] = [(SimpleOpenAIClient(b), str(ep["model_name"])) for b in bases]
        s_clients = [SimpleOpenAIClient(u.strip()) for u in args.student_api_bases.split(",") if u.strip()]
        grader, gate_judge = _build_live_grader_and_gate_judge(args.qwen4_api_base)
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
                student_clients=s_clients,
                student_model_name=args.student_model_name,
                grader=grader,
                gate_judge=gate_judge,
                concurrency=args.concurrency,
                verify_jinja2_parity=True,
                stop_on_protocol_or_field_hit=bool(args.stop_on_protocol_hit),
            )
        )
        for k in ("status", "rc", "calls", "failures", "regrade_attempts", "completed_total", "scheduled_total"):
            print(f"{k}: {res[k]}")
        return 0

    if args.cmd == "offline_recompute":
        manifest = json.loads(Path(args.expected_manifest_json).read_text(encoding="utf-8"))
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
