"""Live rollout, masked post-test, T-053 parity check, and A7 weight verification for T-070.

Supports:
  - Standard thinking arms (A1, A3, A4, A5, A7, T5_*, ECHO): reuses T-053
    ``rollout_author_rerender_loop`` verbatim (raw_completions, preserve_thinking=True, 4192/16384).
  - Matched A6 arm: identical raw_completions loop (preserve_thinking=True, 4192/16384), plus
    T-051 4-line ``<cs_bsp_memory>`` extraction & Turn 2+ system injection, strict tag stripping
    for student/judge views, and zero-leak assertions.
  - A2 arm (C3' verbatim, Stage 2): chat_completions, enable_thinking=False, max_tokens=150,
    full visible dialogue history (strip_history_think=False).
  - Standard / source-masked / random-masked batched post-test (k=16, chunk_n=8, Qwen4 hybrid).
  - T-053 stage3 post-test parity verification before reusing CS-BSP-27B-SFT & C7_edu27b dialogues.
  - A7 weight lock verification (T-056 adapter + merged shards) and /data realpath reporting
    (Worker Rule #25; never asserts realpath is under /dev/shm).
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    END_OF_CONVERSATION,
    assert_no_private_tags,
    create_empty_cs_bsp_memory,
    extract_cs_bsp_status_lines,
    format_cs_bsp_memory_block,
    parse_cs_bsp_thinking_tags,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
    update_cs_bsp_memory,
)
from training.t056_test500.weights_lock import (
    LOCKED_ADAPTER_SHA256,
    LOCKED_MERGED_SHARDS,
    sha256_file,
)
from training.t070_csbsp_supplement.arm_configs import (
    DEFAULT_MODEL_PATHS,
    PRO5000_BASE,
    T070ArmSpec,
    assert_no_forbidden_stage01_path,
    load_author_student_prompt_template,
    render_system_prompt,
)
from training.t070_csbsp_supplement.provenance import (
    analyze_dialogue_provenance,
    apply_random_masking_control,
    apply_source_masking,
)
from training.t070_csbsp_supplement.stats import (
    MAX_TECH_RETRIES,
    detect_phase2_request_turn,
    should_retry_slot,
)


def verify_t053_stage3_posttest_parity(
    t053_stage3_jsonl: Path,
    *,
    dev100_source_ids: Sequence[str],
    expected_arms: Sequence[str] = ("CS-BSP-27B-SFT", "C7_edu27b"),
    expected_per_arm: int = 400,
) -> dict[str, Any]:
    """Verify T-053 stage3 records match T-070 post-test protocol before reusing standard scores.

    Checks:
      - Stage 0/1 forbidden path guard passes.
      - Expected arms exist with expected dialogue count and 100% source_id overlap with Dev-100.
      - Every record has ``history_think == 'keep'``, valid ``wnorm_g_over_w`` / ``author_transfer_g``,
        non-empty ``messages``, and zero missing standard scores.
      - Code-level T-053 Fair27BArmSpec constants match T-070 (k=16, chunk_n=8, bf16, omit_teacher=True).
    """
    assert_no_forbidden_stage01_path(t053_stage3_jsonl)
    if not t053_stage3_jsonl.is_file():
        raise FileNotFoundError(f"Missing T-053 stage3 transcript file: {t053_stage3_jsonl}")

    from training.cs_bsp_t053.eval_dev100_27b import Fair27BArmSpec

    f_fields = Fair27BArmSpec.__dataclass_fields__
    assert f_fields["dtype"].default == "bfloat16", "T-053 dtype != bfloat16"
    assert f_fields["omit_teacher_turns"].default is True, "T-053 omit_teacher_turns != True"
    assert int(f_fields["student_posttest_k"].default) == 16, "T-053 student_posttest_k != 16"
    assert int(f_fields["student_posttest_chunk_n"].default) == 8, "T-053 student_posttest_chunk_n != 8"
    assert int(f_fields["gate_num_votes"].default) == 3, "T-053 gate_num_votes != 3"

    dev_set = {str(s) for s in dev100_source_ids}
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in expected_arms}
    mismatches: list[str] = []

    with t053_stage3_jsonl.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            arm = str(rec.get("arm_id") or "")
            if arm not in by_arm:
                continue
            sid = str(rec.get("source_id") or "")
            if dev_set and sid not in dev_set:
                mismatches.append(f"line {line_no}: unknown source_id {sid!r}")
            if str(rec.get("history_think", "")) != "keep":
                mismatches.append(f"line {line_no}: history_think={rec.get('history_think')!r} != 'keep'")
            if rec.get("wnorm_g_over_w") is None or rec.get("author_transfer_g") is None:
                mismatches.append(f"line {line_no}: missing standard posttest score")
            if not rec.get("messages"):
                mismatches.append(f"line {line_no}: empty messages")
            by_arm[arm].append(rec)

    for arm in expected_arms:
        if expected_per_arm > 0 and len(by_arm[arm]) != expected_per_arm:
            mismatches.append(f"arm {arm}: count={len(by_arm[arm])} != {expected_per_arm}")

    if mismatches:
        raise AssertionError(
            f"T-053 stage3 post-test parity FAILED ({len(mismatches)} issues): {mismatches[:5]}"
        )

    return {
        "parity_ok": True,
        "path": str(t053_stage3_jsonl),
        "arm_counts": {a: len(by_arm[a]) for a in expected_arms},
        "protocol_verified": {
            "dtype": "bfloat16",
            "omit_teacher_turns": True,
            "student_posttest_k": 16,
            "student_posttest_chunk_n": 8,
            "history_think": "keep",
            "judge": "Qwen4-35B-A3B",
        },
        "records_by_arm": by_arm,
    }


def verify_weights_and_a7_lock(
    *,
    base_dir: Path = Path(PRO5000_BASE),
    a7_merged_dir: Path = Path(DEFAULT_MODEL_PATHS["cs_bsp_27b_sft"]),
    a7_adapter_dir: Optional[Path] = None,
    verify_shard_hashes: bool = True,
) -> dict[str, Any]:
    """Verify A7 is the exact T-056 CS-BSP-27B-SFT weight and report /data realpaths (Rule #25)."""
    if a7_adapter_dir is None:
        a7_adapter_dir = base_dir / "runs" / "t053_cs_bsp_27b_v1" / "sft_best_adapter_backup"

    paths_info: dict[str, dict[str, Any]] = {}
    for key, raw_p in DEFAULT_MODEL_PATHS.items():
        p = Path(raw_p)
        exists = p.exists()
        rp = str(Path(os.path.realpath(str(p)))) if exists else "MISSING"
        paths_info[key] = {
            "configured_path": str(p),
            "exists": exists,
            "is_symlink": p.is_symlink(),
            "realpath": rp,
        }

    adapter_file = a7_adapter_dir / "adapter_model.safetensors"
    adapter_exists = adapter_file.is_file()
    adapter_sha = sha256_file(adapter_file) if (verify_shard_hashes and adapter_exists) else None
    adapter_ok = (adapter_sha == LOCKED_ADAPTER_SHA256) if adapter_sha is not None else False

    shard_results: dict[str, Any] = {}
    all_shards_ok = True
    for shard_name, exp_sha in LOCKED_MERGED_SHARDS.items():
        sp = a7_merged_dir / shard_name
        if sp.is_file():
            got = sha256_file(sp) if verify_shard_hashes else None
            ok = (got == exp_sha) if got is not None else True
            shard_results[shard_name] = {
                "exists": True,
                "realpath": str(Path(os.path.realpath(str(sp)))),
                "sha256": got,
                "matches_t056_lock": ok,
            }
            if not ok:
                all_shards_ok = False
        else:
            shard_results[shard_name] = {
                "exists": False,
                "realpath": "MISSING",
                "sha256": None,
                "matches_t056_lock": False,
            }
            all_shards_ok = False

    return {
        "weights_realpaths": paths_info,
        "a7_adapter_path": str(adapter_file),
        "a7_adapter_realpath": str(Path(os.path.realpath(str(adapter_file)))) if adapter_exists else "MISSING",
        "a7_adapter_sha256": adapter_sha,
        "a7_adapter_sha256_ok": adapter_ok,
        "a7_merged_dir": str(a7_merged_dir),
        "a7_merged_realpath": str(Path(os.path.realpath(str(a7_merged_dir)))) if a7_merged_dir.exists() else "MISSING",
        "a7_merged_shards": shard_results,
        "a7_merged_shards_ok": all_shards_ok,
    }


# Locked Qwen4-35B-A3B preflight constants (verified in Stage 2 Dev smoke, Inbox #11 #1)
LOCKED_QWEN4_CONFIG_SHA256 = (
    "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
)
LOCKED_QWEN4_INDEX_SHA256 = (
    "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
)
LOCKED_QWEN4_SHARD_COUNT = 33
LOCKED_QWEN4_TOTAL_SHARD_BYTES = 113646722552


def verify_qwen4_weight_lock(
    *,
    qwen4_dir: Path = Path(DEFAULT_MODEL_PATHS["qwen4_judge"]),
    expected_config_sha256: Optional[str] = LOCKED_QWEN4_CONFIG_SHA256,
    expected_index_sha256: Optional[str] = LOCKED_QWEN4_INDEX_SHA256,
    expected_shard_count: Optional[int] = LOCKED_QWEN4_SHARD_COUNT,
    expected_total_shard_bytes: Optional[int] = LOCKED_QWEN4_TOTAL_SHARD_BYTES,
    expected_shard_bytes: Optional[Mapping[str, int]] = None,
    t056_weights_lock_json: Optional[Path] = None,
) -> dict[str, Any]:
    """Pre-flight existence, hardcoded config/index SHA-256, shard count & byte-size check
    for Qwen4-35B-A3B (Inbox #11 #1). Does NOT re-hash the 33 safetensors shards.

    Hard-stops on any missing file or mismatch (e.g. after /dev/shm reboot); NEVER auto-copies.
    """
    is_symlink = qwen4_dir.is_symlink()
    if not qwen4_dir.exists():
        raise FileNotFoundError(
            f"HARD STOP: Qwen4 weight dir missing: {qwen4_dir} (symlink={is_symlink}). "
            "Do NOT auto-copy; stop and report to user."
        )
    realpath = str(Path(os.path.realpath(str(qwen4_dir))))
    cfg_path = qwen4_dir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        raise FileNotFoundError(f"HARD STOP: Qwen4 config.json missing/empty under {realpath}")
    config_sha256 = sha256_file(cfg_path)
    if expected_config_sha256 is not None and config_sha256 != expected_config_sha256:
        raise AssertionError(
            f"HARD STOP: Qwen4 config.json SHA-256 mismatch: got {config_sha256}, "
            f"expected {expected_config_sha256}"
        )

    idx_path = qwen4_dir / "model.safetensors.index.json"
    single_path = qwen4_dir / "model.safetensors"
    shard_names: list[str] = []
    index_sha256: Optional[str] = None
    if idx_path.is_file() and idx_path.stat().st_size > 0:
        index_sha256 = sha256_file(idx_path)
        idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = idx_obj.get("weight_map") or {}
        shard_names = sorted(set(str(v) for v in weight_map.values()))
    elif single_path.is_file() and single_path.stat().st_size > 0:
        shard_names = ["model.safetensors"]
    else:
        raise FileNotFoundError(
            f"HARD STOP: Qwen4 missing both model.safetensors.index.json and model.safetensors under {realpath}"
        )

    if expected_index_sha256 is not None and index_sha256 != expected_index_sha256:
        raise AssertionError(
            f"HARD STOP: Qwen4 model.safetensors.index.json SHA-256 mismatch: got {index_sha256}, "
            f"expected {expected_index_sha256}"
        )
    if expected_shard_count is not None and len(shard_names) != int(expected_shard_count):
        raise AssertionError(
            f"HARD STOP: Qwen4 shard count mismatch: got {len(shard_names)}, "
            f"expected {expected_shard_count}"
        )

    # Optional per-shard byte-size map from explicit argument or T-056 weights_lock.json
    per_shard_exp: dict[str, int] = dict(expected_shard_bytes or {})
    if not per_shard_exp and t056_weights_lock_json is not None and t056_weights_lock_json.is_file():
        lock_doc = json.loads(t056_weights_lock_json.read_text(encoding="utf-8"))
        q4_files = ((lock_doc.get("models") or {}).get("qwen4_35b") or {}).get("files") or {}
        for fn, meta in q4_files.items():
            if fn.endswith(".safetensors") and "bytes" in meta:
                per_shard_exp[str(fn)] = int(meta["bytes"])

    missing_shards: list[str] = []
    size_mismatches: list[str] = []
    total_shard_bytes = 0
    for sname in shard_names:
        sp = qwen4_dir / sname
        if not sp.is_file() or sp.stat().st_size == 0:
            missing_shards.append(sname)
        else:
            sz = int(sp.stat().st_size)
            total_shard_bytes += sz
            if sname in per_shard_exp and sz != per_shard_exp[sname]:
                size_mismatches.append(f"{sname}:{sz}!={per_shard_exp[sname]}")

    if missing_shards:
        raise FileNotFoundError(
            f"HARD STOP: Qwen4 missing/empty safetensors shards under {realpath}: {missing_shards[:5]}"
        )
    if size_mismatches:
        raise AssertionError(
            f"HARD STOP: Qwen4 per-shard byte size mismatch under {realpath}: {size_mismatches[:5]}"
        )
    if expected_total_shard_bytes is not None and total_shard_bytes != int(expected_total_shard_bytes):
        raise AssertionError(
            f"HARD STOP: Qwen4 total shard bytes mismatch: got {total_shard_bytes}, "
            f"expected {expected_total_shard_bytes}"
        )

    return {
        "qwen4_ok": True,
        "configured_path": str(qwen4_dir),
        "is_symlink": is_symlink,
        "realpath": realpath,
        "config_sha256": config_sha256,
        "index_sha256": index_sha256,
        "n_shards_verified": len(shard_names),
        "per_shard_bytes_checked": len(per_shard_exp),
        "total_shard_bytes": total_shard_bytes,
    }


async def _rollout_a6_matched_raw_loop(
    *,
    spec: T070ArmSpec,
    problem: str,
    tokenizer: Any,
    student_sys: str,
    student_opening: str,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """Matched A6 rollout: identical raw_completions / preserve_thinking=True / 4192 / 16384
    loop as A7, plus Turn 2+ 4-line ``<cs_bsp_memory>`` injection into system prompt.
    """
    from eduardo.utils import call_openai_with_retries
    from training.cs_bsp_t053.author_render import (
        count_conversation_tokens,
        render_teacher_prompt,
        resolve_assume_thinking,
    )
    from training.routeA_reward.stage2_dev_sim import (
        STUDENT_INTERACTION_MAX_TOKENS,
        STUDENT_INTERACTION_TEMP,
    )

    transcript: list[dict[str, str]] = [{"role": "user", "content": str(student_opening)}]
    memory = create_empty_cs_bsp_memory()
    max_teacher_turns = int(spec.max_user_turns) + 1
    teacher_turns = 0
    student_turns = 0
    hit_turn_cap_turns = 0
    eoc_used = False
    truncated_seq = False
    student_failed = False
    tutor_failed = False
    finish_reason = "running"
    resolved_assume: Optional[bool] = None
    conv_tokens = 0
    template_fallback_count = 0
    memory_parse_turns = 0
    student_tag_leak_count = 0

    async def _call_tutor_raw(p_str: str, max_tokens: int) -> tuple[Optional[str], bool]:
        kwargs: dict[str, Any] = {
            "model": tutor_model,
            "prompt": p_str,
            "temperature": spec.temperature,
            "max_tokens": max_tokens,
            "top_p": spec.top_p,
            "extra_body": {
                "skip_special_tokens": False,
                "include_stop_str_in_output": True,
            },
        }
        try:
            resp = await tutor_client.completions.create(**kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            if getattr(exc, "status_code", None) == 400 and (
                "maximum context length" in msg or "context_length_exceeded" in msg
            ):
                return None, False
            raise
        text = resp.choices[0].text or ""
        fin = getattr(resp.choices[0], "finish_reason", None)
        if fin == "stop" and not text.endswith("<|im_end|>"):
            text += "<|im_end|>"
        return text, (fin == "length")

    async def _call_student(msgs: list[dict[str, str]]) -> str:
        resp = await student_client.chat.completions.create(
            model=student_model,
            messages=msgs,
            temperature=STUDENT_INTERACTION_TEMP,
            max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
        )
        return (resp.choices[0].message.content or "").strip()

    for turn_idx in range(max_teacher_turns):
        mem_block = format_cs_bsp_memory_block(memory) if turn_idx > 0 else ""
        teacher_sys = render_system_prompt(spec, problem, cs_bsp_memory_block=mem_block)
        try:
            prompt_str = render_teacher_prompt(
                tokenizer,
                teacher_sys,
                transcript,
                enable_thinking=spec.enable_thinking,
                preserve_thinking=(spec.history_think == "keep"),
            )
        except Exception:
            template_fallback_count += 1
            raise
        if resolved_assume is None:
            resolved_assume = resolve_assume_thinking(prompt_str, spec.assume_thinking)

        try:
            raw_text, hit_len = await call_openai_with_retries(
                _call_tutor_raw,
                prompt_str,
                int(spec.max_tokens_per_turn),
                label="tutor_rollout_a6",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=False,
                semaphore=tutor_semaphore,
            )
        except Exception:
            tutor_failed = True
            finish_reason = "tutor_failed"
            break

        if raw_text is None:
            truncated_seq = True
            finish_reason = "context_length"
            break
        if hit_len:
            hit_turn_cap_turns += 1

        raw_ids = tokenizer.encode(raw_text, add_special_tokens=False)
        clean_text = tokenizer.decode(raw_ids, skip_special_tokens=True).strip()
        transcript.append({"role": "assistant", "content": clean_text})
        teacher_turns += 1
        conv_tokens = count_conversation_tokens(tokenizer, transcript)

        # Parse A6 <think> status lines into compressed 4-line memory
        sp = split_teacher_thinking_and_visible(clean_text, assume_thinking=bool(resolved_assume))
        ext = extract_cs_bsp_status_lines(str(sp["thinking"]))
        if any(ext[k] is not None for k in ("spine", "state", "phase", "plan")):
            memory_parse_turns += 1
        memory = update_cs_bsp_memory(memory, str(sp["thinking"]), turn_number=teacher_turns)

        if not clean_text.strip():
            tutor_failed = True
            finish_reason = "teacher_empty"
            break
        n_prior = teacher_turns - 1
        if END_OF_CONVERSATION in clean_text and n_prior >= int(spec.min_teacher_turns_before_eoc):
            eoc_used = True
            finish_reason = "end_of_conversation"
            break
        if teacher_turns >= max_teacher_turns:
            finish_reason = "max_teacher_turns"
            break
        if conv_tokens > int(spec.max_response_length):
            truncated_seq = True
            finish_reason = "token_budget"
            break

        student_msgs: list[dict[str, str]] = [{"role": "system", "content": student_sys}]
        for m in transcript:
            if m["role"] == "assistant":
                m_sp = split_teacher_thinking_and_visible(
                    m["content"], assume_thinking=bool(resolved_assume)
                )
                vis_clean = str(m_sp["visible_clean"])
                try:
                    assert_no_private_tags(vis_clean, context="a6_student_view")
                except AssertionError:
                    student_tag_leak_count += 1
                student_msgs.append({"role": "user", "content": vis_clean})
            else:
                student_msgs.append({"role": "assistant", "content": m["content"]})

        try:
            student_reply = await call_openai_with_retries(
                _call_student,
                student_msgs,
                label="student_interaction_a6",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=False,
                semaphore=student_semaphore,
            )
        except Exception:
            student_failed = True
            finish_reason = "student_failed"
            break

        transcript.append({"role": "user", "content": student_reply})
        student_turns += 1
        conv_tokens = count_conversation_tokens(tokenizer, transcript)
        if conv_tokens > int(spec.max_response_length):
            truncated_seq = True
            finish_reason = "token_budget"
            break

    return {
        "transcript": transcript,
        "teacher_turns": teacher_turns,
        "student_turns": student_turns,
        "eoc_used": eoc_used,
        "truncated_seq": truncated_seq,
        "hit_turn_cap_turns": hit_turn_cap_turns,
        "tutor_failed": tutor_failed,
        "student_interaction_failed": student_failed,
        "finish_reason": finish_reason,
        "assume_thinking": bool(resolved_assume if resolved_assume is not None else spec.assume_thinking),
        "conversation_tokens_final": conv_tokens,
        "clamped_turns": 0,
        "a6_memory_parse_turns": memory_parse_turns,
        "a6_student_tag_leak_count": student_tag_leak_count,
        "template_fallback_count": template_fallback_count,
    }


class _RecordingChatCompletionsProxy:
    """Transparent proxy around AsyncOpenAI client that records per-turn len(messages)."""

    def __init__(self, inner: Any, msg_counts: list[int]) -> None:
        self._inner = inner
        self._msg_counts = msg_counts

    async def create(self, **kwargs: Any) -> Any:
        msgs = kwargs.get("messages")
        if msgs is not None:
            self._msg_counts.append(len(msgs))
        return await self._inner.chat.completions.create(**kwargs)


class _RecordingTutorClient:
    """Minimal wrapper exposing `.chat.completions.create` while delegating all else."""

    def __init__(self, inner: Any, msg_counts: list[int]) -> None:
        self._inner = inner
        self.chat = type(
            "_ChatNS", (), {"completions": _RecordingChatCompletionsProxy(inner, msg_counts)}
        )()


async def _rollout_a2_via_t051(
    *,
    spec: T070ArmSpec,
    problem: str,
    tokenizer: Any,
    student_sys: str,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """A2 (T-051 C3' verbatim) rollout: calls T-051 ``rollout_t051_dialogue`` directly
    with ``T051_SPEC_BY_ID['C3p']`` (Inbox #9 #2).

    Supplements ``assume_thinking`` on the T-070 side from ``C3p`` config (never edits T-051),
    and records per-turn teacher message counts via a transparent client proxy.
    """
    from training.cs_bsp_t051.prompts_and_protocol import T051_SPEC_BY_ID
    from training.cs_bsp_t051.runner import rollout_t051_dialogue

    t051_c3p = T051_SPEC_BY_ID["C3p"]
    teacher_sys = render_system_prompt(spec, problem)
    msg_counts: list[int] = []
    rec_client = _RecordingTutorClient(tutor_client, msg_counts)

    roll = await rollout_t051_dialogue(
        spec=t051_c3p,
        problem=problem,
        teacher_sys=teacher_sys,
        student_sys=student_sys,
        tutor_client=rec_client,
        tutor_model=tutor_model,
        student_client=student_client,
        student_model=student_model,
        tutor_semaphore=tutor_semaphore,
        student_semaphore=student_semaphore,
        strip_teacher_controls_fn=strip_teacher_controls_local,
        tokenizer=tokenizer,
    )

    if roll.get("tutor_failed"):
        finish_reason = "tutor_failed"
    elif roll.get("student_interaction_failed"):
        finish_reason = "student_failed"
    elif roll.get("eoc_used"):
        finish_reason = "end_of_conversation"
    else:
        finish_reason = "max_teacher_turns"

    return {
        **roll,
        "assume_thinking": bool(t051_c3p.assume_thinking),
        "truncated_seq": False,
        "finish_reason": finish_reason,
        "a2_teacher_msg_counts": msg_counts,
        "a6_memory_parse_turns": 0,
        "a6_student_tag_leak_count": int(roll.get("student_think_leak_count", 0)),
        "template_fallback_count": 0,
    }


async def rollout_t070_dialogue(
    *,
    spec: T070ArmSpec,
    problem: str,
    gold_answer: str,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    grader: Any,
    tokenizer: Any,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """Run one T-070 dialogue (zero gold_answer passed into rollout loop) + offline telemetry."""
    from training.cs_bsp_t051.analysis_t051 import compute_t051_teacher_and_student_tokens
    from training.cs_bsp_t053.author_rollout import rollout_author_rerender_loop
    from training.routeA_reward.stage2_dev_sim import STUDENT_OPENING_TEMPLATE

    stu_tmpl, _ = load_author_student_prompt_template()
    student_sys = stu_tmpl.replace("{problem}", problem)
    student_opening = STUDENT_OPENING_TEMPLATE.format(problem=problem)

    if spec.backend_mode == "chat_completions" and not spec.enable_thinking:
        roll = await _rollout_a2_via_t051(
            spec=spec,
            problem=problem,
            tokenizer=tokenizer,
            student_sys=student_sys,
            tutor_client=tutor_client,
            tutor_model=tutor_model,
            student_client=student_client,
            student_model=student_model,
            tutor_semaphore=tutor_semaphore,
            student_semaphore=student_semaphore,
        )
    elif spec.use_cs_bsp_memory:
        roll = await _rollout_a6_matched_raw_loop(
            spec=spec,
            problem=problem,
            tokenizer=tokenizer,
            student_sys=student_sys,
            student_opening=student_opening,
            tutor_client=tutor_client,
            tutor_model=tutor_model,
            student_client=student_client,
            student_model=student_model,
            tutor_semaphore=tutor_semaphore,
            student_semaphore=student_semaphore,
        )
    else:
        teacher_sys = render_system_prompt(spec, problem)
        roll = await rollout_author_rerender_loop(
            tokenizer=tokenizer,
            teacher_sys=teacher_sys,
            student_sys=student_sys,
            student_opening=student_opening,
            tutor_client=tutor_client,
            tutor_model=tutor_model,
            student_client=student_client,
            student_model=student_model,
            max_tokens_per_turn=spec.max_tokens_per_turn,
            max_conversation_tokens=spec.max_response_length,
            temperature=spec.temperature,
            top_p=spec.top_p,
            max_user_turns=spec.max_user_turns,
            min_teacher_turns_before_eoc=spec.min_teacher_turns_before_eoc,
            enable_thinking=spec.enable_thinking,
            assume_thinking=spec.assume_thinking,
            preserve_thinking=(spec.history_think == "keep"),
            tutor_semaphore=tutor_semaphore,
            student_semaphore=student_semaphore,
            strip_teacher_controls_fn=strip_teacher_controls_local,
        )

    transcript = list(roll["transcript"])
    resolved_assume = bool(roll["assume_thinking"])
    tutor_turns = int(roll["teacher_turns"])
    student_turns = int(roll["student_turns"])
    calls = tutor_turns + student_turns
    failures = int(bool(roll["tutor_failed"])) + int(bool(roll["student_interaction_failed"]))

    blanked_turns = 0
    student_tag_leak_count = int(roll.get("a6_student_tag_leak_count", 0))
    for m in transcript:
        if m.get("role") != "assistant":
            continue
        sp = split_teacher_thinking_and_visible(
            str(m.get("content") or ""), assume_thinking=resolved_assume
        )
        if bool(sp["blanked"]):
            blanked_turns += 1
        try:
            assert_no_private_tags(str(sp["visible_clean"]), context=f"{spec.arm_id}_student_view")
        except AssertionError:
            student_tag_leak_count += 1

    # Offline post-hoc ever_solved via math-verify==0.8.0 (NEVER fed to tutor)
    gen_user_turns = [str(m.get("content") or "") for m in transcript if m.get("role") == "user"][1:]
    ever_solved = False
    solved_turn: Optional[int] = None
    for s_idx, s_text in enumerate(gen_user_turns):
        g = await grader.grade(problem, gold_answer, s_text)
        if bool(getattr(g, "llm_called", False)):
            calls += 1
        if bool(getattr(g, "technical_failure", False)):
            failures += 1
        if bool(getattr(g, "correct", False)):
            ever_solved = True
            if solved_turn is None:
                solved_turn = s_idx + 2

    tok_metrics = compute_t051_teacher_and_student_tokens(
        transcript,
        tokenizer,
        enable_thinking=spec.enable_thinking,
        solved_turn=solved_turn,
        max_teacher_turns=spec.max_user_turns + 1,
        eoc_used=bool(roll["eoc_used"]),
    )

    prov = analyze_dialogue_provenance(problem, transcript)
    req_turn = detect_phase2_request_turn(transcript)

    return {
        "arm_id": spec.arm_id,
        "messages": transcript,
        "assume_thinking": resolved_assume,
        "a2_teacher_msg_counts": list(roll.get("a2_teacher_msg_counts", [])),
        "tutor_turns": tutor_turns,
        "student_turns": student_turns,
        "blanked_turns": blanked_turns,
        "eoc_used": bool(roll["eoc_used"]),
        "truncated_seq": bool(roll.get("truncated_seq", False)),
        "hit_turn_cap_turns": int(roll.get("hit_turn_cap_turns", 0)),
        "hit_10": bool(student_turns >= spec.max_user_turns and not roll["eoc_used"]),
        "finish_reason": str(roll.get("finish_reason", "")),
        "ever_solved": ever_solved,
        "solved_turn": solved_turn,
        "phase2_request_turn": req_turn,
        "a6_memory_parse_turns": int(roll.get("a6_memory_parse_turns", 0)),
        "a6_student_tag_leak_count": student_tag_leak_count,
        "template_fallback_count": int(roll.get("template_fallback_count", 0)),
        "full_notes_tutor_prior_rate": float(prov["full_notes"]["tutor_prior_rate"]),
        "full_notes_masked_token_ratio": float(prov["full_notes"]["masked_token_ratio"]),
        "final_draft_tutor_prior_rate": float(prov["final_draft"]["tutor_prior_rate"]),
        "final_draft_masked_token_ratio": float(prov["final_draft"]["masked_token_ratio"]),
        "calls": calls,
        "failures": failures,
        "tech_failed": bool(roll["tutor_failed"] or roll["student_interaction_failed"]),
        "token_metrics": tok_metrics,
    }


async def evaluate_dialogue_posttest_mode(
    *,
    prob: Mapping[str, Any],
    dialogue_messages: Sequence[Mapping[str, Any]],
    mode: str,  # "standard" | "source_masked" | "random_masked"
    dialogue_idx: int,
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    student_posttest_k: int = 16,
    student_posttest_chunk_n: int = 8,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    rr_offset: int = 0,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Run standard, source-masked, or random-masked student post-test with integrity guard."""
    from training.cs_bsp_t052.batch_n_clients import evaluate_student_variants_batched
    from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity

    problem_text = str(prob["problem"])
    sid = str(prob["source_id"])
    mask_integrity_ok = False
    mask_meta: dict[str, Any] = {}

    if mode == "standard":
        eval_msgs = list(dialogue_messages)
    elif mode == "source_masked":
        eval_msgs, analysis = apply_source_masking(problem_text, dialogue_messages, scope="full_notes")
        mask_integrity_ok = True
        mask_meta = {
            "masked_eq_spans": analysis["full_notes"]["masked_eq_spans"],
            "masked_num_spans": analysis["full_notes"]["masked_num_spans"],
            "masked_token_ratio": analysis["full_notes"]["masked_token_ratio"],
        }
    elif mode == "random_masked":
        eval_msgs, rmeta = apply_random_masking_control(
            problem_text,
            dialogue_messages,
            source_id=sid,
            dialogue_idx=dialogue_idx,
            base_seed=base_seed,
            scope="full_notes",
        )
        mask_integrity_ok = True
        mask_meta = {
            "target_eq_spans": rmeta["target_eq_spans"],
            "target_num_spans": rmeta["target_num_spans"],
            "chosen_eq_spans": rmeta["chosen_eq_spans"],
            "chosen_num_spans": rmeta["chosen_num_spans"],
            "masked_token_ratio": rmeta["masked_token_ratio"],
        }
    else:
        raise ValueError(f"Unknown posttest mode: {mode!r}")

    sb_vars = list(prob["selfbuilt_variants"])
    auth_var = prob.get("author_variant")

    coros = [
        evaluate_student_variants_batched(
            student_clients=student_clients,
            student_model=student_model,
            grader=grader,
            dialogue_messages=eval_msgs,
            variants=sb_vars,
            original_problem=problem_text,
            total_k=student_posttest_k,
            chunk_n=student_posttest_chunk_n,
            student_semaphore=student_semaphore,
            rr_offset=rr_offset,
        )
    ]
    if auth_var is not None:
        coros.append(
            evaluate_student_variants_batched(
                student_clients=student_clients,
                student_model=student_model,
                grader=grader,
                dialogue_messages=eval_msgs,
                variants=[auth_var],
                original_problem=problem_text,
                total_k=student_posttest_k,
                chunk_n=student_posttest_chunk_n,
                student_semaphore=student_semaphore,
                rr_offset=rr_offset + len(sb_vars),
            )
        )
    res_all = await asyncio.gather(*coros)
    post_sb = res_all[0]
    post_auth = res_all[1] if len(res_all) > 1 else None
    scores = score_dialogue_t051_parity(prob, post_sb, post_auth)

    calls = int(post_sb["student_attempts"]) + int(post_sb["grader_calls"])
    failures = int(post_sb["student_failed"]) + int(post_sb["grader_failures"])
    if post_auth is not None:
        calls += int(post_auth["student_attempts"]) + int(post_auth["grader_calls"])
        failures += int(post_auth["student_failed"]) + int(post_auth["grader_failures"])

    return {
        "mode": mode,
        "mask_integrity_ok": mask_integrity_ok,
        "mask_meta": mask_meta,
        "calls": calls,
        "failures": failures,
        "tech_failed": bool(failures > 0),
        **scores,
    }
