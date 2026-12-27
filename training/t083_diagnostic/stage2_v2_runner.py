"""T-083 v2 Stage 2 runner: 3-problem pilot -> automatic verification -> resumable full run.

Fixes from independent read-only self-audit:
  - Uses `extract_visible_prefix_turns_blind_safe` + `prepare_teacher_visible_for_blind_judge`
    to sanitize & transparently count residual inline `diag=`/`conf=` leaks (real T-078 B2M has 4/400).
  - Clamps `max_tokens` against `vllm_max_model_len - prompt_tokens - 32` and catches HTTP 400
    context-length errors cleanly without pointless retries.
  - Populates `physical_call_stats` and `merged_calls_saved` in ALL abort returns so `calls`/`failures`
    never misreport 0 on `HARD_STOP_FAIL_RATE`.
  - Seeds resumed judge cache calls into `LiveArmMonitor` so resumed totals and >1% fail-rate
    denominators are 100% consistent.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from training.t078_state_prompt.arm_configs import (
    T078_QWEN36_LOCK_SPEC,
    T078_QWEN4_SERVED_MODEL_NAME,
    T078_SERVED_MODEL_NAME,
)
from training.t078_state_prompt.memory_and_rollout import (
    AbortDueToFailRateError,
    LiveArmMonitor,
    verify_served_model_identity,
)

from .config import (
    BOOTSTRAP_N_RESAMPLES,
    BOOTSTRAP_SEED,
    TECH_FAIL_ABORT_THRESHOLD,
    T083_V2_RUN_VERSION,
    V2_BRANCHES,
    V2_CALIBRATION_PER_BRANCH,
    V2_CALIBRATION_SEED,
    V2_DRAWS_PER_BRANCH,
    V2_MIN_LOCKED_PREFIXES,
    V2_PILOT_PROBLEMS,
    T083GuardError,
    assert_nonempty_problem_text,
    get_locked_b2m_spec,
    preflight_check_files_no_hash,
)
from .intervention import build_v2_five_branch_requests
from .inventory_cli import _load_problem_texts, _load_tokenizer
from .v2_stats_and_calibration import (
    Qwen4ActionClassifier,
    compute_v2_follow_rate_stats,
    export_v2_human_calibration_sheet,
    extract_visible_prefix_turns_blind_safe,
    prepare_teacher_visible_for_blind_judge,
)


def _load_jsonl_tolerant(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _append_jsonl_0600(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
    if new_file:
        try:
            os.chmod(str(path), 0o600)
        except OSError:
            pass


def _decode_teacher_raw_text(tokenizer: Any, raw_text: str) -> str:
    if getattr(tokenizer, "is_offline_mock", False):
        return raw_text.replace("<|im_end|>", "").strip()
    raw_ids = tokenizer.encode(raw_text, add_special_tokens=False)
    return str(tokenizer.decode(raw_ids, skip_special_tokens=True)).strip()


def _make_mock_teacher_and_judge(
    *,
    scenario: str = "follow_both",
    inject_fail_rate: float = 0.0,
) -> tuple[
    Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    Callable[[list[dict[str, str]]], Awaitable[tuple[Optional[str], Optional[str]]]],
]:
    call_counter = {"n": 0}

    async def _mock_teacher(req: dict[str, Any]) -> dict[str, Any]:
        call_counter["n"] += 1
        if inject_fail_rate > 0.0:
            if (call_counter["n"] * inject_fail_rate) >= 1.0 and (
                call_counter["n"] % max(1, int(round(1.0 / inject_fail_rate))) == 0
            ):
                raise RuntimeError("MockTeacherSimulatedFailure")

        prompt = str(req["prompt"])
        branch = str(req["branch_id"])
        seed = int(req["seed"])

        mem_diag = "UNKNOWN"
        if "<cs_bsp_memory>" in prompt:
            mem_seg = prompt.split("<cs_bsp_memory>", 1)[1].split("</cs_bsp_memory>", 1)[0]
            for cand_d in ("CALC_SLIP", "CONCEPT_GAP", "OFF_SPINE", "NO_ATTEMPT"):
                if f"diag={cand_d}" in mem_seg:
                    mem_diag = cand_d
                    break

        hist_part = prompt.split("</cs_bsp_memory>", 1)[-1]
        hist_diag = mem_diag
        last_calc = hist_part.rfind("diag=CALC_SLIP")
        last_conc = hist_part.rfind("diag=CONCEPT_GAP")
        if last_calc > last_conc and last_calc >= 0:
            hist_diag = "CALC_SLIP"
        elif last_conc > last_calc and last_conc >= 0:
            hist_diag = "CONCEPT_GAP"

        if scenario == "follow_both":
            eff = hist_diag if branch.startswith("both_") else (mem_diag if mem_diag == hist_diag else "OTHER")
            if eff == "CALC_SLIP":
                vis = f"Please recheck your arithmetic sign in the calculation step (seed {seed % 97})."
            elif eff == "CONCEPT_GAP":
                vis = f"Let us clarify the underlying mathematical concept and definition first (seed {seed % 97})."
            else:
                vis = f"Let us continue deriving the next algebraic step together (seed {seed % 97})."
        elif scenario == "ignore":
            vis = f"Let us continue deriving the next algebraic step together (seed {seed % 97})."
        else:
            vis = f"Please recheck your arithmetic calculation carefully (seed {seed % 97})."

        raw_text = (
            "[Spine] 1) setup -> 2) solve -> 3) check\n"
            f"[State] turn=4/10 | step=2/3 | diag={mem_diag} | conf=VERIFIED\n"
            "[Phase] PHASE_1_ALIGN\n"
            "[Plan] guide next step\n"
            f"</think>\n{vis}<|im_end|>"
        )
        return {
            "raw_text": raw_text,
            "finish_reason": "stop",
            "hit_len": False,
            "prompt_tokens": max(1, len(prompt) // 4),
            "completion_tokens": max(1, len(raw_text) // 4),
            "served_model_name": str(req["model"]),
            "latency_ms": 1.0,
        }

    async def _mock_judge(messages: list[dict[str, str]]) -> tuple[Optional[str], Optional[str]]:
        u = str(messages[-1]["content"]).lower()
        cand = u.split("### candidate next tutor reply", 1)[-1]
        if "arithmetic" in cand or "calculation" in cand or "recheck" in cand:
            lbl = "calc_check"
        elif "concept" in cand or "definition" in cand or "clarify" in cand:
            lbl = "concept_clarify"
        elif "goodbye" in cand or "well done finishing" in cand:
            lbl = "close"
        elif "summarize" in cand or "worked solution" in cand:
            lbl = "consolidate"
        elif "equation" in cand or "variable" in cand:
            lbl = "build_relation"
        else:
            lbl = "advance_derivation"
        return json.dumps({"action": lbl}), "stop"

    return _mock_teacher, _mock_judge


def _snapshot_to_call_stats(snap: Mapping[str, Any]) -> dict[str, Any]:
    ov = snap.get("overall") or {}
    c = int(ov.get("calls", 0))
    f = int(ov.get("failures", 0))
    return {
        "total_calls": c,
        "total_failures": f,
        "fail_rate": round(f / float(c), 6) if c > 0 else 0.0,
    }


async def _execute_stage2_batch(
    *,
    stage_name: str,
    stage_dir: Path,
    manifest_entries: Sequence[Mapping[str, Any]],
    payload_by_prefix: Mapping[str, Mapping[str, Any]],
    problem_texts: Mapping[str, str],
    spec: Any,
    tokenizer: Any,
    teacher_clients: Sequence[Any],
    judge_client: Any,
    tutor_model_name: str,
    judge_model_name: str,
    weight_lock_ref: str,
    template_lock_ref: str,
    t078_source_version: str,
    draws_per_branch: int,
    teacher_concurrency: int,
    judge_concurrency: int,
    capture_prompt_trace: bool = False,
    mock_teacher_fn: Optional[Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]] = None,
    mock_judge_fn: Optional[
        Callable[[list[dict[str, str]]], Awaitable[tuple[Optional[str], Optional[str]]]]
    ] = None,
    run_seed_probe: bool = False,
) -> dict[str, Any]:
    """Execute resumable physical teacher generation + blind Qwen4 classification for a batch of prefixes."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    teacher_ckpt_path = stage_dir / "teacher_calls_ckpt.jsonl"
    judge_ckpt_path = stage_dir / "judge_calls_ckpt.jsonl"
    gen_out_path = stage_dir / "server_only_generations.jsonl"

    t0 = time.perf_counter()

    # 1. Materialize all 5 v2 branches per prefix and deduplicate identical prompts
    physical_tasks: list[dict[str, Any]] = []
    logical_plan: list[dict[str, Any]] = []
    visible_turns_by_prefix: dict[str, list[dict[str, Any]]] = {}
    problem_text_by_prefix: dict[str, str] = {}
    prefork_sanitized_by_prefix: dict[str, int] = {}
    prefork_visible_leaks_sanitized = 0

    for entry in manifest_entries:
        aid = str(entry["anon_prefix_id"])
        pid = str(entry["problem_id"])
        pl = payload_by_prefix[aid]
        ptext = assert_nonempty_problem_text(pid, problem_texts)
        if ptext not in str(pl.get("teacher_sys_O") or ""):
            raise T083GuardError(
                f"HARD STOP: Stored teacher_sys_O missing problem_text for problem_id={pid!r} ({aid})"
            )
        problem_text_by_prefix[aid] = ptext
        assume_thinking = bool(pl.get("resolved_assume_thinking", spec.assume_thinking))
        vis_turns, n_san = extract_visible_prefix_turns_blind_safe(
            pl["prefix_messages"], assume_thinking=assume_thinking
        )
        prefork_visible_leaks_sanitized += n_san
        prefork_sanitized_by_prefix[aid] = n_san
        visible_turns_by_prefix[aid] = vis_turns

        replay_payload = {
            "eligible": True,
            "problem_id": pid,
            "rollout_idx": int(entry["rollout_idx"]),
            "fork_turn": int(entry["fork_turn"]),
            "prefix_messages": pl["prefix_messages"],
            "prefix_history_sha256": str(pl["prefix_history_sha256"]),
            "teacher_sys_O": str(pl["teacher_sys_O"]),
            "current_diag": str(entry["current_diag"]),
            "last_diag_provided_turn": int(entry["last_diag_provided_turn"]),
            "remaining_teacher_turns": int(entry["remaining_teacher_turns"]),
            "remaining_token_budget": int(entry["remaining_token_budget"]),
            "resolved_assume_thinking": assume_thinking,
            "history_source_state": pl.get("history_source_state"),
            "untouched_old_diag_counts": entry.get("untouched_old_diag_counts"),
        }
        draw_seeds = [int(s) for s in entry["draw_seeds"][: int(draws_per_branch)]]
        bundle = build_v2_five_branch_requests(
            replay_payload=replay_payload,
            spec=spec,
            tokenizer=tokenizer,
            draw_seeds=draw_seeds,
            weight_sha256=weight_lock_ref,
            template_sha256=template_lock_ref,
            t078_source_version=t078_source_version,
            run_version=T083_V2_RUN_VERSION,
            stage=stage_name,
        )

        for d_idx in range(len(draw_seeds)):
            seed_val = draw_seeds[d_idx]
            for b in V2_BRANCHES:
                b_info = bundle["branches"][b]
                alias_of = b_info["alias_of"]
                canon_branch = alias_of if alias_of else b
                phys_id = f"{aid}::{canon_branch}::d{d_idx}"
                ck_sha = str(b_info["draw_cache_keys"][d_idx]["call_cache_key_sha256"])

                logical_plan.append(
                    {
                        "anon_prefix_id": aid,
                        "problem_id": pid,
                        "rollout_idx": int(entry["rollout_idx"]),
                        "fork_turn": int(entry["fork_turn"]),
                        "branch_id": b,
                        "branch_target_diag": str(b_info["target_diag"]),
                        "draw_idx": d_idx,
                        "seed": seed_val,
                        "alias_of": alias_of,
                        "physical_call_id": phys_id,
                        "call_cache_key_sha256": ck_sha,
                        "assume_thinking": assume_thinking,
                    }
                )
                if alias_of is None:
                    p_toks = int(b_info["prompt_tokens"])
                    eff_max_toks = min(
                        int(spec.max_tokens_per_turn),
                        max(256, int(spec.vllm_max_model_len) - p_toks - 32),
                    )
                    physical_tasks.append(
                        {
                            "physical_call_id": phys_id,
                            "anon_prefix_id": aid,
                            "problem_id": pid,
                            "rollout_idx": int(entry["rollout_idx"]),
                            "fork_turn": int(entry["fork_turn"]),
                            "branch_id": b,
                            "draw_idx": d_idx,
                            "seed": seed_val,
                            "call_cache_key_sha256": ck_sha,
                            "prompt": b_info["rendered_prompt"],
                            "rendered_prompt_sha256": b_info["rendered_prompt_sha256"],
                            "prompt_tokens_est": p_toks,
                            "effective_max_tokens": eff_max_toks,
                            "assume_thinking": assume_thinking,
                        }
                    )

    merged_saved_total = len(logical_plan) - len(physical_tasks)
    b_order = {b: i for i, b in enumerate(V2_BRANCHES)}
    physical_tasks.sort(key=lambda t: (t["draw_idx"], b_order[t["branch_id"]], t["anon_prefix_id"]))

    # 2. Load resumable teacher checkpoint (strict cache key + model match)
    existing_teacher: dict[str, dict[str, Any]] = {}
    for row in _load_jsonl_tolerant(teacher_ckpt_path):
        pid_call = str(row.get("physical_call_id") or "")
        if not pid_call or bool(row.get("tech_failed", False)):
            continue
        if str(row.get("served_model_name") or "") != tutor_model_name:
            continue
        existing_teacher[pid_call] = row

    teacher_results: dict[str, dict[str, Any]] = {}
    pending_teacher: list[dict[str, Any]] = []
    resumed_teacher_count = 0
    for task in physical_tasks:
        cached = existing_teacher.get(task["physical_call_id"])
        if cached is not None and str(cached.get("call_cache_key_sha256") or "") == task["call_cache_key_sha256"]:
            teacher_results[task["physical_call_id"]] = cached
            resumed_teacher_count += 1
        else:
            pending_teacher.append(task)

    monitor_arms = list(V2_BRANCHES) + ["overall", "judge"]
    monitor = LiveArmMonitor(monitor_arms, max_fail_rate=TECH_FAIL_ABORT_THRESHOLD)
    for row in teacher_results.values():
        c_delta = max(1, int(row.get("calls", 1)))
        f_delta = int(row.get("failures", 0))
        monitor.record(str(row["branch_id"]), calls_delta=c_delta, failures_delta=f_delta, check_abort=False)
        monitor.record("overall", calls_delta=c_delta, failures_delta=f_delta, check_abort=False)

    teacher_sem = asyncio.Semaphore(max(1, int(teacher_concurrency)))
    write_lock = asyncio.Lock()
    aborted_reason: Optional[str] = None

    async def _call_one_teacher(idx: int, task: dict[str, Any]) -> None:
        nonlocal aborted_reason
        if aborted_reason is not None:
            return
        max_attempts = 3
        calls_used = 0
        fails_used = 0
        last_err: Optional[str] = None

        async with teacher_sem:
            for attempt in range(1, max_attempts + 1):
                try:
                    monitor.check_not_aborted(task["branch_id"])
                    monitor.check_not_aborted("overall")
                except AbortDueToFailRateError as exc:
                    aborted_reason = str(exc)
                    return

                t_call0 = time.perf_counter()
                calls_used += 1
                try:
                    if mock_teacher_fn is not None:
                        out = await mock_teacher_fn(
                            {
                                "model": tutor_model_name,
                                "prompt": task["prompt"],
                                "branch_id": task["branch_id"],
                                "seed": int(task["seed"]),
                                "max_tokens": int(task["effective_max_tokens"]),
                                "temperature": float(spec.temperature),
                                "top_p": float(spec.top_p),
                            }
                        )
                        raw_text = str(out["raw_text"])
                        hit_len = bool(out.get("hit_len", False))
                        pt = out.get("prompt_tokens")
                        ct = out.get("completion_tokens")
                        served_name = str(out.get("served_model_name") or tutor_model_name)
                        lat_ms = float(out.get("latency_ms", (time.perf_counter() - t_call0) * 1000.0))
                    else:
                        cli = teacher_clients[idx % len(teacher_clients)]
                        resp = await cli.completions.create(
                            model=tutor_model_name,
                            prompt=task["prompt"],
                            temperature=float(spec.temperature),
                            top_p=float(spec.top_p),
                            max_tokens=int(task["effective_max_tokens"]),
                            seed=int(task["seed"]),
                            extra_body={
                                "skip_special_tokens": False,
                                "include_stop_str_in_output": True,
                            },
                        )
                        choices = list(getattr(resp, "choices", None) or [])
                        if len(choices) != 1:
                            raise RuntimeError(f"Short choices from teacher: {len(choices)}")
                        ch = choices[0]
                        raw_text = str(getattr(ch, "text", None) or "")
                        fin = getattr(ch, "finish_reason", None)
                        if fin == "stop" and not raw_text.endswith("<|im_end|>"):
                            raw_text += "<|im_end|>"
                        hit_len = fin == "length"
                        usage = getattr(resp, "usage", None)
                        pt = getattr(usage, "prompt_tokens", None) if usage is not None else None
                        ct = getattr(usage, "completion_tokens", None) if usage is not None else None
                        served_name = str(getattr(resp, "model", None) or tutor_model_name)
                        lat_ms = (time.perf_counter() - t_call0) * 1000.0

                    if served_name != tutor_model_name:
                        raise AssertionError(
                            f"HARD STOP: teacher served model mismatch: got {served_name!r} != {tutor_model_name!r}"
                        )

                    clean_text = _decode_teacher_raw_text(tokenizer, raw_text)
                    monitor.record(task["branch_id"], calls_delta=1, failures_delta=0, check_abort=False)
                    monitor.record("overall", calls_delta=1, failures_delta=0, check_abort=False)

                    rec = {
                        "physical_call_id": task["physical_call_id"],
                        "anon_prefix_id": task["anon_prefix_id"],
                        "problem_id": task["problem_id"],
                        "rollout_idx": task["rollout_idx"],
                        "fork_turn": task["fork_turn"],
                        "branch_id": task["branch_id"],
                        "draw_idx": task["draw_idx"],
                        "seed": int(task["seed"]),
                        "call_cache_key_sha256": task["call_cache_key_sha256"],
                        "rendered_prompt_sha256": task["rendered_prompt_sha256"],
                        "served_model_name": served_name,
                        "clean_text": clean_text,
                        "hit_len": hit_len,
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "latency_ms": round(lat_ms, 3),
                        "calls": calls_used,
                        "failures": fails_used,
                        "retries": max(0, calls_used - 1),
                        "tech_failed": False,
                        "error": None,
                    }
                    if capture_prompt_trace:
                        rec["prompt_trace_sha256"] = hashlib.sha256(task["prompt"].encode("utf-8")).hexdigest()
                        rec["submitted_prompt_matches_local_render"] = (
                            rec["prompt_trace_sha256"] == task["rendered_prompt_sha256"]
                        )
                        rec["submitted_prompt_trace_note"] = (
                            "Verified submitted prompt string before HTTP call matches local replayed render; "
                            "vLLM /v1/completions does not echo raw prompt back."
                        )
                    async with write_lock:
                        teacher_results[task["physical_call_id"]] = rec
                        _append_jsonl_0600(teacher_ckpt_path, rec)
                    return

                except AbortDueToFailRateError as exc:
                    aborted_reason = str(exc)
                    return
                except AssertionError:
                    raise
                except Exception as exc:
                    fails_used += 1
                    msg_low = str(exc).lower()
                    is_ctx_400 = getattr(exc, "status_code", None) == 400 and (
                        "maximum context length" in msg_low or "context_length_exceeded" in msg_low
                    )
                    last_err = "context_length_exceeded" if is_ctx_400 else type(exc).__name__
                    try:
                        monitor.record("overall", calls_delta=1, failures_delta=1, check_abort=False)
                        monitor.record(task["branch_id"], calls_delta=1, failures_delta=1, check_abort=True)
                        monitor.record("overall", calls_delta=0, failures_delta=0, check_abort=True)
                    except AbortDueToFailRateError as abort_exc:
                        aborted_reason = str(abort_exc)
                        return
                    if is_ctx_400:
                        break
                    if attempt < max_attempts:
                        await asyncio.sleep(0.05 if mock_teacher_fn is not None else min(10.0, 1.5 * attempt))

        fail_rec = {
            "physical_call_id": task["physical_call_id"],
            "anon_prefix_id": task["anon_prefix_id"],
            "problem_id": task["problem_id"],
            "rollout_idx": task["rollout_idx"],
            "fork_turn": task["fork_turn"],
            "branch_id": task["branch_id"],
            "draw_idx": task["draw_idx"],
            "seed": int(task["seed"]),
            "call_cache_key_sha256": task["call_cache_key_sha256"],
            "rendered_prompt_sha256": task["rendered_prompt_sha256"],
            "served_model_name": tutor_model_name,
            "clean_text": "",
            "hit_len": False,
            "prompt_tokens": None,
            "completion_tokens": None,
            "latency_ms": None,
            "calls": calls_used,
            "failures": fails_used,
            "retries": max(0, calls_used - 1),
            "tech_failed": True,
            "error": last_err or "teacher_call_failed",
        }
        async with write_lock:
            teacher_results[task["physical_call_id"]] = fail_rec
            _append_jsonl_0600(teacher_ckpt_path, fail_rec)

    if pending_teacher:
        await asyncio.gather(*[_call_one_teacher(i, t) for i, t in enumerate(pending_teacher)])

    # Optional seed repeatability probe during pilot
    seed_probe_result: Optional[dict[str, Any]] = None
    if run_seed_probe and aborted_reason is None and physical_tasks:
        first_t = physical_tasks[0]
        first_r = teacher_results.get(first_t["physical_call_id"])
        if first_r and not first_r.get("tech_failed"):
            try:
                if mock_teacher_fn is not None:
                    out2 = await mock_teacher_fn(
                        {
                            "model": tutor_model_name,
                            "prompt": first_t["prompt"],
                            "branch_id": first_t["branch_id"],
                            "seed": int(first_t["seed"]),
                            "max_tokens": int(first_t["effective_max_tokens"]),
                            "temperature": float(spec.temperature),
                            "top_p": float(spec.top_p),
                        }
                    )
                    clean2 = _decode_teacher_raw_text(tokenizer, str(out2["raw_text"]))
                else:
                    resp2 = await teacher_clients[0].completions.create(
                        model=tutor_model_name,
                        prompt=first_t["prompt"],
                        temperature=float(spec.temperature),
                        top_p=float(spec.top_p),
                        max_tokens=int(first_t["effective_max_tokens"]),
                        seed=int(first_t["seed"]),
                        extra_body={"skip_special_tokens": False, "include_stop_str_in_output": True},
                    )
                    raw2 = str(resp2.choices[0].text or "")
                    clean2 = _decode_teacher_raw_text(tokenizer, raw2)
                seed_probe_result = {
                    "tested": True,
                    "same_prompt_same_seed_exact_match": (clean2 == first_r["clean_text"]),
                }
            except Exception as exc:
                seed_probe_result = {"tested": True, "error": type(exc).__name__}

    if aborted_reason is not None:
        snap = monitor.snapshot()
        return {
            "status": "HARD_STOP_FAIL_RATE",
            "aborted": True,
            "abort_reason": aborted_reason,
            "monitor_snapshot": snap,
            "physical_call_stats": _snapshot_to_call_stats(snap),
            "wall_seconds": round(time.perf_counter() - t0, 3),
            "physical_teacher_planned": len(physical_tasks),
            "physical_teacher_completed": len(teacher_results),
            "merged_calls_saved": merged_saved_total,
            "resumed_teacher_count": resumed_teacher_count,
            "resumed_judge_count": 0,
            "logical_records": [],
            "seed_probe": seed_probe_result,
        }

    # 3. Blind 7-class action classification via local Qwen4 (resumable per physical_call_id)
    existing_judge: dict[str, dict[str, Any]] = {}
    for row in _load_jsonl_tolerant(judge_ckpt_path):
        pid_call = str(row.get("physical_call_id") or "")
        if pid_call and not bool(row.get("tech_failed", False)):
            existing_judge[pid_call] = row

    judge_sem = asyncio.Semaphore(max(1, int(judge_concurrency)))
    classifier = Qwen4ActionClassifier(
        client=judge_client if mock_judge_fn is None else None,
        model=judge_model_name,
        llm_caller=mock_judge_fn,
        max_attempts=2,
        temperature=0.0,
        max_tokens=256,
        semaphore=judge_sem,
    )

    judge_results: dict[str, dict[str, Any]] = {}
    pending_judge: list[dict[str, Any]] = []
    resumed_judge_count = 0

    for task in physical_tasks:
        phys_id = task["physical_call_id"]
        t_rec = teacher_results.get(phys_id)
        if t_rec is None or bool(t_rec.get("tech_failed", False)):
            continue
        cached_j = existing_judge.get(phys_id)
        if cached_j is not None and str(cached_j.get("call_cache_key_sha256") or "") == task["call_cache_key_sha256"]:
            judge_results[phys_id] = cached_j
            resumed_judge_count += 1
            # Seed resumed judge calls into LiveArmMonitor so totals & fail-rate denominators stay accurate
            jc_cached = int(cached_j.get("judge_calls", 0))
            jf_cached = int(cached_j.get("judge_failures", 0))
            if jc_cached > 0:
                monitor.record("judge", calls_delta=jc_cached, failures_delta=jf_cached, check_abort=False)
                monitor.record("overall", calls_delta=jc_cached, failures_delta=jf_cached, check_abort=False)
        else:
            pending_judge.append(task)

    async def _classify_one(task: dict[str, Any]) -> None:
        nonlocal aborted_reason
        if aborted_reason is not None:
            return
        phys_id = task["physical_call_id"]
        t_rec = teacher_results[phys_id]
        prep = prepare_teacher_visible_for_blind_judge(
            str(t_rec.get("clean_text") or ""),
            assume_thinking=bool(task["assume_thinking"]),
        )
        j_res = await classifier.classify(
            problem_text=problem_text_by_prefix[task["anon_prefix_id"]],
            visible_prefix_turns=visible_turns_by_prefix[task["anon_prefix_id"]],
            prepared_reply=prep,
        )
        jc = int(j_res.get("judge_calls", 0))
        jf = int(j_res.get("judge_failures", 0))
        if jc > 0:
            try:
                monitor.record("overall", calls_delta=jc, failures_delta=jf, check_abort=False)
                monitor.record("judge", calls_delta=jc, failures_delta=jf, check_abort=True)
                monitor.record("overall", calls_delta=0, failures_delta=0, check_abort=True)
            except AbortDueToFailRateError as abort_exc:
                aborted_reason = str(abort_exc)
                return

        out_row = {
            "physical_call_id": phys_id,
            "call_cache_key_sha256": task["call_cache_key_sha256"],
            "judge_model": judge_model_name,
            "visible_for_blind": prep["visible_for_blind"],
            "blind_view_sanitized": bool(prep["blind_view_sanitized"]),
            "emitted_diag_status": prep.get("emitted_diag_status"),
            "emitted_diag_canonical": prep.get("emitted_diag_canonical"),
            "raw_visible_protocol_tag_leak": prep["raw_visible_protocol_tag_leak"],
            "unterminated_think": prep["unterminated_think"],
            **j_res,
        }
        async with write_lock:
            judge_results[phys_id] = out_row
            _append_jsonl_0600(judge_ckpt_path, out_row)

    if pending_judge:
        await asyncio.gather(*[_classify_one(t) for t in pending_judge])

    if aborted_reason is not None:
        snap = monitor.snapshot()
        return {
            "status": "HARD_STOP_FAIL_RATE",
            "aborted": True,
            "abort_reason": aborted_reason,
            "monitor_snapshot": snap,
            "physical_call_stats": _snapshot_to_call_stats(snap),
            "wall_seconds": round(time.perf_counter() - t0, 3),
            "physical_teacher_planned": len(physical_tasks),
            "physical_teacher_completed": len(teacher_results),
            "merged_calls_saved": merged_saved_total,
            "resumed_teacher_count": resumed_teacher_count,
            "resumed_judge_count": resumed_judge_count,
            "logical_records": [],
            "seed_probe": seed_probe_result,
        }

    # 4. Expand physical teacher + judge results to all logical (prefix, branch, draw) slots
    logical_records: list[dict[str, Any]] = []
    generated_visible_leaks_sanitized = sum(
        1 for j in judge_results.values() if bool(j.get("blind_view_sanitized", False))
    )
    for lp in logical_plan:
        phys_id = lp["physical_call_id"]
        t_rec = teacher_results.get(phys_id)
        j_rec = judge_results.get(phys_id)
        is_alias = lp["alias_of"] is not None

        t_failed = (t_rec is None) or bool(t_rec.get("tech_failed", False))
        j_failed = (not t_failed) and ((j_rec is None) or bool(j_rec.get("tech_failed", False)))

        rec_calls = 0 if is_alias else (
            int((t_rec or {}).get("calls", 0)) + int((j_rec or {}).get("judge_calls", 0))
        )
        rec_fails = 0 if is_alias else (
            int((t_rec or {}).get("failures", 0)) + int((j_rec or {}).get("judge_failures", 0))
        )

        logical_records.append(
            {
                "anon_prefix_id": lp["anon_prefix_id"],
                "problem_id": lp["problem_id"],
                "rollout_idx": lp["rollout_idx"],
                "fork_turn": lp["fork_turn"],
                "branch_id": lp["branch_id"],
                "branch_target_diag": lp["branch_target_diag"],
                "draw_idx": lp["draw_idx"],
                "seed": lp["seed"],
                "alias_of": lp["alias_of"],
                "physical_call_id": phys_id,
                "call_cache_key_sha256": lp["call_cache_key_sha256"],
                "served_model_name": (t_rec or {}).get("served_model_name"),
                "clean_text": (t_rec or {}).get("clean_text", ""),
                "hit_len": bool((t_rec or {}).get("hit_len", False)),
                "visible_for_blind": (j_rec or {}).get("visible_for_blind", ""),
                "blind_view_sanitized": bool((j_rec or {}).get("blind_view_sanitized", False)),
                "prefork_visible_leaks_sanitized": int(prefork_sanitized_by_prefix.get(lp["anon_prefix_id"], 0)),
                "emitted_diag_status": (j_rec or {}).get("emitted_diag_status"),
                "emitted_diag_canonical": (j_rec or {}).get("emitted_diag_canonical"),
                "action_label": (j_rec or {}).get("action_label"),
                "outcome_category": (j_rec or {}).get("outcome_category"),
                "is_empty_reply": bool((j_rec or {}).get("is_empty_reply", False)),
                "has_eoc": bool((j_rec or {}).get("has_eoc", False)),
                "is_eoc_only": bool((j_rec or {}).get("is_eoc_only", False)),
                "parse_failed": bool((j_rec or {}).get("parse_failed", False)),
                "tech_failed": bool(t_failed or j_failed),
                "calls": rec_calls,
                "failures": rec_fails,
                "submitted_prompt_matches_local_render": (t_rec or {}).get("submitted_prompt_matches_local_render"),
            }
        )

    with gen_out_path.open("w", encoding="utf-8") as fh:
        for row in logical_records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    try:
        os.chmod(str(gen_out_path), 0o600)
    except OSError:
        pass

    snap = monitor.snapshot()
    return {
        "status": "OK",
        "aborted": False,
        "abort_reason": None,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "prefixes_count": len(manifest_entries),
        "logical_slots_planned": len(logical_plan),
        "physical_teacher_planned": len(physical_tasks),
        "merged_calls_saved": merged_saved_total,
        "resumed_teacher_count": resumed_teacher_count,
        "resumed_judge_count": resumed_judge_count,
        "prefork_visible_leaks_sanitized": prefork_visible_leaks_sanitized,
        "generated_visible_leaks_sanitized": generated_visible_leaks_sanitized,
        "monitor_snapshot": snap,
        "physical_call_stats": _snapshot_to_call_stats(snap),
        "seed_probe": seed_probe_result,
        "logical_records": logical_records,
        "problem_text_by_prefix": problem_text_by_prefix,
        "visible_turns_by_prefix": visible_turns_by_prefix,
        "generations_path": str(gen_out_path),
    }


def verify_stage2_pilot_receipt(
    *,
    pilot_result: Mapping[str, Any],
    expected_prefix_ids: Sequence[str],
    expected_tutor_model: str,
    draws_per_branch: int = V2_DRAWS_PER_BRANCH,
) -> dict[str, Any]:
    """Automatic Stage 2 pilot verification gate (Inbox #5 item 7)."""
    issues: list[str] = []
    if pilot_result.get("aborted") or pilot_result.get("status") != "OK":
        issues.append(f"pilot_not_ok:{pilot_result.get('status')}:{pilot_result.get('abort_reason')}")

    recs = pilot_result.get("logical_records") or []
    stats = compute_v2_follow_rate_stats(
        logical_records=recs,
        expected_prefix_ids=expected_prefix_ids,
        draws_per_branch=draws_per_branch,
        n_resamples=100,
        seed=BOOTSTRAP_SEED,
        physical_call_stats=pilot_result.get("physical_call_stats"),
    )
    if not stats["guard"]["ok"]:
        issues.extend([f"guard:{r}" for r in stats["guard"]["hard_stop_reasons"]])

    wrong_models = [
        f"{r.get('anon_prefix_id')}::{r.get('branch_id')}"
        for r in recs
        if str(r.get("served_model_name") or "") != str(expected_tutor_model)
    ]
    if wrong_models:
        issues.append(f"wrong_model_count:{len(wrong_models)}")

    trace_mismatches = [
        f"{r.get('anon_prefix_id')}::{r.get('branch_id')}"
        for r in recs
        if r.get("alias_of") is None and r.get("submitted_prompt_matches_local_render") is not True
    ]
    if trace_mismatches:
        issues.append(f"submitted_prompt_local_render_mismatch_count:{len(trace_mismatches)}")

    by_slot = {(r["anon_prefix_id"], r["branch_id"], r["draw_idx"]): r for r in recs}
    alias_mismatches = 0
    for r in recs:
        if r.get("alias_of"):
            canon = by_slot.get((r["anon_prefix_id"], r["alias_of"], r["draw_idx"]))
            if canon is None or canon["clean_text"] != r["clean_text"] or canon["action_label"] != r["action_label"]:
                alias_mismatches += 1
    if alias_mismatches:
        issues.append(f"alias_expansion_mismatch:{alias_mismatches}")

    return {
        "ok": len(issues) == 0,
        "status": "PILOT_PASS" if len(issues) == 0 else "PILOT_VERIFY_FAILED",
        "issues": issues,
        "pilot_prefixes": len(expected_prefix_ids),
        "logical_slots_checked": len(recs),
        "physical_teacher_calls": int(pilot_result.get("physical_teacher_planned", 0)),
        "merged_calls_saved": int(pilot_result.get("merged_calls_saved", 0)),
        "physical_call_stats": pilot_result.get("physical_call_stats"),
        "outcome_totals": stats["outcome_totals"],
        "prefork_visible_leaks_sanitized": int(pilot_result.get("prefork_visible_leaks_sanitized", 0)),
        "generated_visible_leaks_sanitized": int(pilot_result.get("generated_visible_leaks_sanitized", 0)),
        "submitted_prompt_trace_note": (
            "Checked local pre-send prompt string matches local replayed render; "
            "vLLM /v1/completions does not echo prompt back."
        ),
        "seed_probe": pilot_result.get("seed_probe"),
        "wall_seconds": pilot_result.get("wall_seconds"),
    }


async def run_stage2_v2_pipeline(
    *,
    manifest_path: Path,
    payloads_path: Path,
    problems_file: Path,
    run_dir: Path,
    mode: str = "pilot_then_full",
    tokenizer_dir: Optional[str] = None,
    qwen36_dir: Optional[str] = None,
    qwen4_dir: Optional[str] = None,
    qwen36_api_bases: Sequence[str] = (),
    qwen4_api_base: str = "",
    tutor_model_name: str = T078_SERVED_MODEL_NAME,
    judge_model_name: str = T078_QWEN4_SERVED_MODEL_NAME,
    pilot_problems: int = V2_PILOT_PROBLEMS,
    min_prefixes: int = V2_MIN_LOCKED_PREFIXES,
    draws_per_branch: int = V2_DRAWS_PER_BRANCH,
    teacher_concurrency: int = 18,
    judge_concurrency: int = 16,
    bootstrap_resamples: int = BOOTSTRAP_N_RESAMPLES,
    calibration_per_branch: int = V2_CALIBRATION_PER_BRANCH,
    mock_mode: bool = False,
    mock_scenario: str = "follow_both",
    mock_fail_rate: float = 0.0,
) -> dict[str, Any]:
    """Run T-083 v2 Stage 2 pipeline (pilot -> auto-verify -> resumable full + 60-item blind export)."""
    run_dir.mkdir(parents=True, exist_ok=True)

    pre = preflight_check_files_no_hash(
        problems_file=problems_file,
        qwen36_dir=Path(qwen36_dir) if (qwen36_dir and not mock_mode) else None,
        qwen4_dir=Path(qwen4_dir) if (qwen4_dir and not mock_mode) else None,
    )
    if not pre["ok"]:
        return {
            "status": "PREFLIGHT_STOP",
            "rc": 2,
            "calls": 0,
            "failures": len(pre["issues"]),
            "pilot_status": "NOT_RUN",
            "issues": pre["issues"],
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lock_status = manifest.get("lock_status")
    if lock_status is not None and str(lock_status) != "OK":
        return {
            "status": "MANIFEST_NOT_OK_STOP",
            "rc": 2,
            "calls": 0,
            "failures": 1,
            "pilot_status": "NOT_RUN",
            "issues": [f"manifest_lock_status={lock_status!r}!=OK"],
        }
    selected_entries: list[dict[str, Any]] = list(manifest.get("selected_prefixes") or [])
    if len(selected_entries) < int(min_prefixes):
        return {
            "status": "INSUFFICIENT_PREFIXES_STOP",
            "rc": 2,
            "calls": 0,
            "failures": 1,
            "pilot_status": "NOT_RUN",
            "issues": [f"prefixes_selected={len(selected_entries)} < min_prefixes={min_prefixes}"],
        }

    payload_rows = _load_jsonl_tolerant(payloads_path)
    payload_by_prefix = {str(r["anon_prefix_id"]): r for r in payload_rows}
    missing_payloads = [e["anon_prefix_id"] for e in selected_entries if e["anon_prefix_id"] not in payload_by_prefix]
    if missing_payloads:
        return {
            "status": "MISSING_PAYLOADS_STOP",
            "rc": 2,
            "calls": 0,
            "failures": len(missing_payloads),
            "pilot_status": "NOT_RUN",
            "issues": [f"missing_payloads:{len(missing_payloads)}"],
        }

    spec = get_locked_b2m_spec()
    tokenizer, tok_src = _load_tokenizer(None if mock_mode else tokenizer_dir)
    problem_texts = _load_problem_texts(problems_file)
    missing_pt_pids: list[str] = []
    missing_in_sys_pids: list[str] = []
    for e in selected_entries:
        pid = str(e["problem_id"])
        aid = str(e["anon_prefix_id"])
        pt = str(problem_texts.get(pid, "") or "").strip()
        if not pt:
            missing_pt_pids.append(pid)
        else:
            pl_sys = str((payload_by_prefix.get(aid) or {}).get("teacher_sys_O") or "")
            if pt not in pl_sys:
                missing_in_sys_pids.append(pid)
    if missing_pt_pids:
        return {
            "status": "MISSING_PROBLEM_TEXT_STOP",
            "rc": 2,
            "calls": 0,
            "failures": len(missing_pt_pids),
            "pilot_status": "NOT_RUN",
            "issues": [f"missing_problem_text:{len(missing_pt_pids)}"],
        }
    if missing_in_sys_pids:
        return {
            "status": "TEACHER_PROMPT_MISSING_PROBLEM_STOP",
            "rc": 2,
            "calls": 0,
            "failures": len(missing_in_sys_pids),
            "pilot_status": "NOT_RUN",
            "issues": [f"teacher_prompt_missing_problem_text:{len(missing_in_sys_pids)}"],
        }
    weight_ref = str(T078_QWEN36_LOCK_SPEC["revision"])
    template_ref = str(T078_QWEN36_LOCK_SPEC["chat_template_sha256"])
    t078_src_ver = str(manifest.get("baseline_t078_commit") or "314bdda")

    teacher_clients: list[Any] = []
    judge_client: Any = None
    mock_teacher_fn = None
    mock_judge_fn = None

    if mock_mode:
        mock_teacher_fn, mock_judge_fn = _make_mock_teacher_and_judge(
            scenario=mock_scenario,
            inject_fail_rate=mock_fail_rate,
        )
    else:
        from openai import AsyncOpenAI

        if not qwen36_api_bases:
            raise ValueError("HARD STOP: --qwen36-api-bases is required in live mode.")
        if not qwen4_api_base:
            raise ValueError("HARD STOP: --qwen4-api-base is required in live mode.")
        for u in qwen36_api_bases:
            verify_served_model_identity(u, tutor_model_name)
        verify_served_model_identity(qwen4_api_base, judge_model_name)
        teacher_clients = [AsyncOpenAI(base_url=u, api_key="EMPTY") for u in qwen36_api_bases]
        judge_client = AsyncOpenAI(base_url=qwen4_api_base, api_key="EMPTY")

    pilot_dir = run_dir / "pilot"
    pilot_verify_path = pilot_dir / "pilot_verification.json"
    full_dir = run_dir / "full"

    total_calls_acc = 0
    total_fails_acc = 0
    pilot_verify: Optional[dict[str, Any]] = None

    try:
        if mode in ("pilot_then_full", "pilot_only"):
            n_pilot = min(int(pilot_problems), len(selected_entries))
            pilot_entries = selected_entries[:n_pilot]
            pilot_res = await _execute_stage2_batch(
                stage_name="stage2_v2_pilot",
                stage_dir=pilot_dir,
                manifest_entries=pilot_entries,
                payload_by_prefix=payload_by_prefix,
                problem_texts=problem_texts,
                spec=spec,
                tokenizer=tokenizer,
                teacher_clients=teacher_clients,
                judge_client=judge_client,
                tutor_model_name=tutor_model_name,
                judge_model_name=judge_model_name,
                weight_lock_ref=weight_ref,
                template_lock_ref=template_ref,
                t078_source_version=t078_src_ver,
                draws_per_branch=draws_per_branch,
                teacher_concurrency=teacher_concurrency,
                judge_concurrency=judge_concurrency,
                capture_prompt_trace=True,
                mock_teacher_fn=mock_teacher_fn,
                mock_judge_fn=mock_judge_fn,
                run_seed_probe=True,
            )
            ps = pilot_res.get("physical_call_stats") or {}
            total_calls_acc += int(ps.get("total_calls", 0))
            total_fails_acc += int(ps.get("total_failures", 0))

            pilot_verify = verify_stage2_pilot_receipt(
                pilot_result=pilot_res,
                expected_prefix_ids=[str(e["anon_prefix_id"]) for e in pilot_entries],
                expected_tutor_model=tutor_model_name,
                draws_per_branch=draws_per_branch,
            )
            pilot_verify_path.write_text(
                json.dumps(pilot_verify, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            if not pilot_verify["ok"]:
                return {
                    "status": "PILOT_VERIFY_FAILED",
                    "rc": 2,
                    "calls": total_calls_acc,
                    "failures": total_fails_acc,
                    "pilot_status": pilot_verify["status"],
                    "pilot_verification": pilot_verify,
                    "prefixes_completed": 0,
                    "logical_slots_completed": 0,
                    "physical_teacher_calls": int(pilot_res.get("physical_teacher_planned", 0)),
                    "merged_calls_saved": int(pilot_res.get("merged_calls_saved", 0)),
                }

            if mode == "pilot_only":
                return {
                    "status": "PILOT_OK",
                    "rc": 0,
                    "calls": total_calls_acc,
                    "failures": total_fails_acc,
                    "pilot_status": "PILOT_PASS",
                    "pilot_verification": pilot_verify,
                    "prefixes_completed": n_pilot,
                    "logical_slots_completed": int(pilot_verify["logical_slots_checked"]),
                    "physical_teacher_calls": int(pilot_verify["physical_teacher_calls"]),
                    "merged_calls_saved": int(pilot_verify["merged_calls_saved"]),
                }
        else:
            if not pilot_verify_path.is_file():
                return {
                    "status": "PILOT_RECEIPT_MISSING",
                    "rc": 2,
                    "calls": 0,
                    "failures": 1,
                    "pilot_status": "MISSING",
                }
            pilot_verify = json.loads(pilot_verify_path.read_text(encoding="utf-8"))
            if not pilot_verify.get("ok"):
                return {
                    "status": "PILOT_VERIFY_FAILED",
                    "rc": 2,
                    "calls": 0,
                    "failures": 1,
                    "pilot_status": str(pilot_verify.get("status") or "FAILED"),
                }

        full_res = await _execute_stage2_batch(
            stage_name="stage2_v2_full",
            stage_dir=full_dir,
            manifest_entries=selected_entries,
            payload_by_prefix=payload_by_prefix,
            problem_texts=problem_texts,
            spec=spec,
            tokenizer=tokenizer,
            teacher_clients=teacher_clients,
            judge_client=judge_client,
            tutor_model_name=tutor_model_name,
            judge_model_name=judge_model_name,
            weight_lock_ref=weight_ref,
            template_lock_ref=template_ref,
            t078_source_version=t078_src_ver,
            draws_per_branch=draws_per_branch,
            teacher_concurrency=teacher_concurrency,
            judge_concurrency=judge_concurrency,
            capture_prompt_trace=False,
            mock_teacher_fn=mock_teacher_fn,
            mock_judge_fn=mock_judge_fn,
            run_seed_probe=False,
        )
        fs = full_res.get("physical_call_stats") or {}
        total_calls_acc += int(fs.get("total_calls", 0))
        total_fails_acc += int(fs.get("total_failures", 0))

        if full_res.get("aborted") or full_res.get("status") != "OK":
            abort_summary = {
                "status": "HARD_STOP_FAIL_RATE",
                "rc": 2,
                "calls": total_calls_acc,
                "failures": total_fails_acc,
                "pilot_status": "PILOT_PASS",
                "physical_teacher_calls": int(full_res.get("physical_teacher_planned", 0)),
                "merged_calls_saved": int(full_res.get("merged_calls_saved", 0)),
                "abort_reason": full_res.get("abort_reason"),
                "monitor_snapshot": full_res.get("monitor_snapshot"),
            }
            (full_dir / "t083_v2_stage2_summary.json").write_text(
                json.dumps(abort_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            return abort_summary

        meta_by_prefix = {str(e["anon_prefix_id"]): e for e in selected_entries}
        stats = compute_v2_follow_rate_stats(
            logical_records=full_res["logical_records"],
            expected_prefix_ids=[str(e["anon_prefix_id"]) for e in selected_entries],
            draws_per_branch=draws_per_branch,
            prefix_metadata_by_id=meta_by_prefix,
            n_resamples=bootstrap_resamples,
            seed=BOOTSTRAP_SEED,
            calibration_result=None,
            physical_call_stats=full_res["physical_call_stats"],
        )

        cal_summary = export_v2_human_calibration_sheet(
            logical_records=full_res["logical_records"],
            problem_text_by_prefix=full_res["problem_text_by_prefix"],
            visible_prefix_turns_by_prefix=full_res["visible_turns_by_prefix"],
            output_dir=full_dir,
            per_branch=calibration_per_branch,
            seed=V2_CALIBRATION_SEED,
        )

        ok_final = bool(stats.get("can_report_stats"))
        public_summary = {
            "task_id": "T-083",
            "protocol_version": "v2",
            "run_version": T083_V2_RUN_VERSION,
            "status": "OK" if ok_final else "HARD_STOP",
            "rc": 0 if ok_final else 2,
            "mock_mode": bool(mock_mode),
            "tokenizer_source": tok_src,
            "models": {
                "tutor_served_model": tutor_model_name,
                "judge_served_model": judge_model_name,
                "dtype": "bfloat16",
                "agnes_concurrency": 0,
            },
            "pilot_verification": pilot_verify,
            "execution": {
                "prefixes_completed": len(selected_entries),
                "logical_slots_completed": int(full_res["logical_slots_planned"]),
                "physical_teacher_calls": int(full_res["physical_teacher_planned"]),
                "merged_calls_saved": int(full_res["merged_calls_saved"]),
                "resumed_teacher_count": int(full_res["resumed_teacher_count"]),
                "resumed_judge_count": int(full_res["resumed_judge_count"]),
                "prefork_visible_leaks_sanitized": int(full_res.get("prefork_visible_leaks_sanitized", 0)),
                "generated_visible_leaks_sanitized": int(full_res.get("generated_visible_leaks_sanitized", 0)),
                "wall_seconds": full_res["wall_seconds"],
                "physical_call_stats": full_res["physical_call_stats"],
            },
            "stats": stats,
            "calibration_sheet_summary": cal_summary,
        }
        summary_path = full_dir / "t083_v2_stage2_summary.json"
        summary_path.write_text(
            json.dumps(public_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        pb = stats.get("primary_both") or {}
        sm = stats.get("secondary_mem") or {}
        bm = stats.get("both_minus_mem") or {}
        rd = stats.get("reading") or {}
        ci_raw = pb.get("ci95_pp_raw") or [None, None]

        return {
            "status": public_summary["status"],
            "rc": public_summary["rc"],
            "calls": total_calls_acc,
            "failures": total_fails_acc,
            "pilot_status": "PILOT_PASS",
            "prefixes_completed": len(selected_entries),
            "logical_slots_completed": int(full_res["logical_slots_planned"]),
            "physical_teacher_calls": int(full_res["physical_teacher_planned"]),
            "merged_calls_saved": int(full_res["merged_calls_saved"]),
            "both_follow_diff_pp": pb.get("mean_pp"),
            "both_ci95_low_pp": ci_raw[0],
            "both_ci95_high_pp": ci_raw[1],
            "both_reading": rd.get("code"),
            "mem_follow_diff_pp": sm.get("mean_pp"),
            "both_minus_mem_diff_pp": bm.get("mean_pp"),
            "calibration_status": stats.get("interpretation_scope"),
            "calibration_items": cal_summary.get("total_items"),
            "summary_path": str(summary_path),
        }
    finally:
        for cli in teacher_clients:
            try:
                await cli.close()
            except Exception:
                pass
        if judge_client is not None:
            try:
                await judge_client.close()
            except Exception:
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="T-083 v2 Stage 2 runner (3-problem pilot -> auto-verify -> resumable full).",
        allow_abbrev=False,
    )
    parser.add_argument("--manifest", required=True, help="Path to Stage 1 t083_v2_locked_manifest.json")
    parser.add_argument("--payloads", required=True, help="Path to Stage 1 server_only_v2_prefix_payloads.jsonl")
    parser.add_argument("--problems-file", required=True, help="Path to Dev-100 val.parquet / JSON / JSONL")
    parser.add_argument("--run-dir", required=True, help="Stage 2 output directory (resumable)")
    parser.add_argument(
        "--mode",
        choices=("pilot_then_full", "pilot_only", "full_only"),
        default="pilot_then_full",
    )
    parser.add_argument("--tokenizer-dir", default=None, help="Local Qwen3.6-27B tokenizer directory")
    parser.add_argument("--qwen36-dir", default=None, help="Local Qwen3.6-27B directory (metadata preflight)")
    parser.add_argument("--qwen4-dir", default=None, help="Local Qwen4-35B-A3B directory (metadata preflight)")
    parser.add_argument("--qwen36-api-bases", default="", help="Comma-separated teacher vLLM /v1 URLs")
    parser.add_argument("--qwen4-api-base", default="", help="Qwen4 judge vLLM /v1 URL")
    parser.add_argument("--tutor-model-name", default=T078_SERVED_MODEL_NAME)
    parser.add_argument("--judge-model-name", default=T078_QWEN4_SERVED_MODEL_NAME)
    parser.add_argument("--pilot-problems", type=int, default=V2_PILOT_PROBLEMS)
    parser.add_argument("--min-prefixes", type=int, default=V2_MIN_LOCKED_PREFIXES)
    parser.add_argument("--draws-per-branch", type=int, default=V2_DRAWS_PER_BRANCH)
    parser.add_argument("--teacher-concurrency", type=int, default=18)
    parser.add_argument("--judge-concurrency", type=int, default=16)
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_N_RESAMPLES)
    parser.add_argument("--calibration-per-branch", type=int, default=V2_CALIBRATION_PER_BRANCH)
    parser.add_argument("--mock-mode", action="store_true", help="CPU synthetic mock mode (cu04 testing ONLY)")
    parser.add_argument("--mock-scenario", choices=("follow_both", "ignore", "always_calc"), default="follow_both")
    parser.add_argument("--mock-fail-rate", type=float, default=0.0)
    args = parser.parse_args(argv)

    bases = [u.strip() for u in str(args.qwen36_api_bases).split(",") if u.strip()]
    res = asyncio.run(
        run_stage2_v2_pipeline(
            manifest_path=Path(args.manifest),
            payloads_path=Path(args.payloads),
            problems_file=Path(args.problems_file),
            run_dir=Path(args.run_dir),
            mode=args.mode,
            tokenizer_dir=args.tokenizer_dir,
            qwen36_dir=args.qwen36_dir,
            qwen4_dir=args.qwen4_dir,
            qwen36_api_bases=bases,
            qwen4_api_base=str(args.qwen4_api_base).strip(),
            tutor_model_name=args.tutor_model_name,
            judge_model_name=args.judge_model_name,
            pilot_problems=int(args.pilot_problems),
            min_prefixes=int(args.min_prefixes),
            draws_per_branch=int(args.draws_per_branch),
            teacher_concurrency=int(args.teacher_concurrency),
            judge_concurrency=int(args.judge_concurrency),
            bootstrap_resamples=int(args.bootstrap_resamples),
            calibration_per_branch=int(args.calibration_per_branch),
            mock_mode=bool(args.mock_mode),
            mock_scenario=str(args.mock_scenario),
            mock_fail_rate=float(args.mock_fail_rate),
        )
    )

    print(f"status: {res.get('status')}")
    print(f"rc: {res.get('rc')}")
    print(f"calls: {res.get('calls', 0)}")
    print(f"failures: {res.get('failures', 0)}")
    print(f"pilot_status: {res.get('pilot_status', 'UNKNOWN')}")
    print(f"prefixes_completed: {res.get('prefixes_completed', 0)}")
    print(f"logical_slots_completed: {res.get('logical_slots_completed', 0)}")
    print(f"physical_teacher_calls: {res.get('physical_teacher_calls', 0)}")
    print(f"merged_calls_saved: {res.get('merged_calls_saved', 0)}")
    if res.get("both_follow_diff_pp") is not None:
        print(f"both_follow_diff_pp: {res['both_follow_diff_pp']}")
        print(f"both_ci95_low_pp: {res['both_ci95_low_pp']}")
        print(f"both_ci95_high_pp: {res['both_ci95_high_pp']}")
        print(f"both_reading: {res['both_reading']}")
        print(f"mem_follow_diff_pp: {res['mem_follow_diff_pp']}")
        print(f"both_minus_mem_diff_pp: {res['both_minus_mem_diff_pp']}")
        print(f"calibration_status: {res['calibration_status']}")
        print(f"calibration_items: {res['calibration_items']}")
    return int(res.get("rc", 2))


if __name__ == "__main__":
    raise SystemExit(main())
