"""T-078 standalone shared Dev-100 bf16 + Qwen4 pretest runner (278 items x 16 = 4,448 attempts).

Built per Inbox #6 #3 & Joint Spec §同一把尺子 #2 when historical T-051 pretest lacks verifiable
student shard-content and tokenizer provenance hashes:
  - Runs in an isolated T-078 pretest directory (`runs/t078_state_prompt_v1/pretest_dev100`),
    NEVER overwriting T-051 or any prior run directory.
  - Reuses exact frozen T-049/T-051 Dev-100 dataset loader, `AUTHOR_SOLVE_PROMPT`,
    `k_samples=16`, `temperature=0.6`, `max_tokens=1024`, `Meta-Llama-3.1-8B-Instruct` bf16,
    and local `Qwen4-35B-A3B` bf16 hybrid grader (`math-verify==0.8.0`, `latex2sympy2-extended==1.10.2`,
    Agnes=0).
  - Enforces T-078 v5 invariants: short-chunk check BEFORE recording success, native `GradeResult`
    parsing (never `bool(gr)`), immediate `>1%` abort (`AbortDueToFailRateError`), exact
    monitor/summary/cache/resume accounting parity, and post-run `verify_frozen_dev100_pretest`
    self-verification (`same_source_status == "verified_exact_hash"`).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence, Union

from training.t070_csbsp_supplement.arm_configs import PRO5000_BASE
from training.t070_csbsp_supplement.live_rollout import verify_qwen4_weight_lock
from training.t078_state_prompt.arm_configs import (
    T078_DEFAULT_MODEL_PATHS,
    T078_QWEN4_SERVED_MODEL_NAME,
    T078_RUN_ROOT,
    T078_STUDENT_SERVED_MODEL_NAME,
    assert_no_forbidden_t078_path,
)
from training.t078_state_prompt.memory_and_rollout import (
    AbortDueToFailRateError,
    LiveArmMonitor,
    TelemetryClientProxy,
    parse_t078_grade_result,
    summarize_role_telemetry,
    verify_served_model_identity,
)
from training.t078_state_prompt.weight_locks import (
    EXPECTED_DEV100_PRETEST_AUTH_KEYS,
    EXPECTED_DEV100_PRETEST_SB_KEYS,
    EXPECTED_DEV100_PRETEST_TOTAL_KEYS,
    EXPECTED_PRETEST_K_SAMPLES,
    check_storage_floor,
    sha256_file,
    verify_dev100_source_manifests,
    verify_frozen_dev100_pretest,
    verify_student_weight_lock,
)

T078_PRETEST_VERSION = "t078_dev100_pretest_v1"
T078_DEFAULT_PRETEST_DIR = f"{T078_RUN_ROOT}/pretest_dev100"
_FORBIDDEN_OVERWRITE_TOKENS: tuple[str, ...] = (
    "t051_cs_bsp_dev100",
    "t052_",
    "t053_",
    "t070_",
    "t075_",
    "t076_",
    "t077_",
)


def assert_safe_t078_pretest_dir(pretest_dir: Union[Path, str]) -> None:
    """Hard-assert pretest_dir is isolated to T-078 and NEVER overwrites T-051 or prior runs."""
    assert_no_forbidden_t078_path(pretest_dir)
    norm = str(pretest_dir).replace("\\", "/").lower()
    for tok in _FORBIDDEN_OVERWRITE_TOKENS:
        if tok in norm:
            raise PermissionError(
                f"HARD STOP: T-078 fresh pretest MUST use an isolated directory and NEVER overwrite "
                f"prior experiment directory (matched {tok!r} in {pretest_dir})"
            )


def _write_json_atomic(path: Path, obj: Any, *, mode: int = 0o644) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _is_valid_cached_pretest_rec(rec: Mapping[str, Any], *, k_samples: int = EXPECTED_PRETEST_K_SAMPLES) -> bool:
    try:
        k_s = int(rec.get("k_samples", -1))
        n_sc = int(rec.get("n_scored", -1))
        s_c = int(rec.get("student_calls", -1))
        s_f = int(rec.get("student_failed", -1))
        g_f = int(rec.get("grader_tech_failed", -1))
        n_c = int(rec.get("n_correct", -1))
        p_pre = float(rec.get("p_pre", -1.0))
    except Exception:
        return False
    if (
        k_s != int(k_samples)
        or n_sc != int(k_samples)
        or s_c != int(k_samples)
        or s_f != 0
        or g_f != 0
        or n_c < 0
        or n_c > int(k_samples)
    ):
        return False
    return abs(p_pre - (float(n_c) / float(n_sc))) <= 1e-9


def load_t078_pretest_cached_state(
    raw_ckpt_path: Path,
    *,
    expected_keys: set[tuple[str, str]],
    k_samples: int = EXPECTED_PRETEST_K_SAMPLES,
) -> dict[str, Any]:
    """Load resumable valid records and cumulative call/failure/retry history from raw JSONL."""
    valid_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    history = {"calls": 0, "failures": 0, "retries": 0}
    if not raw_ckpt_path.is_file():
        return {"valid_by_key": valid_by_key, "history": history}

    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for line in raw_ckpt_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        key = (str(rec.get("source_id", "")), str(rec.get("variant_id", "")))
        latest[key] = rec

    for key, rec in latest.items():
        history["calls"] += int(rec.get("history_calls", rec.get("student_calls", 0)))
        history["failures"] += int(rec.get("history_failures", 0))
        history["retries"] += int(rec.get("history_retries", 0))
        if key in expected_keys and _is_valid_cached_pretest_rec(rec, k_samples=k_samples):
            valid_by_key[key] = rec

    return {"valid_by_key": valid_by_key, "history": history}


async def execute_t078_dev100_pretest(
    *,
    items: Sequence[Mapping[str, Any]],
    pretest_dir: Path,
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    student_lock: Mapping[str, Any],
    qwen4_lock: Optional[Mapping[str, Any]] = None,
    dev100_manifests: Optional[Mapping[str, Any]] = None,
    math_verify_version: str = "0.8.0",
    latex2sympy2_extended_version: str = "1.10.2",
    k_samples: int = EXPECTED_PRETEST_K_SAMPLES,
    chunk_n: int = 8,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    item_concurrency: int = 16,
    student_concurrency: int = 48,
    max_sample_retries: int = 2,
    max_fail_rate: float = 0.01,
    verify_full_278_lock: bool = True,
    sleep_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Execute resumable T-078 Dev-100 pretest with strict short-chunk, GradeResult, and provenance closure."""
    from training.cs_bsp_t052.batch_n_clients import call_student_batched_n
    from training.routeA_reward.rasch import difficulty_from_solve_count
    from training.routeA_reward.simple_reward import wnorm_weight
    from training.t049_test_sw.pretest import (
        AUTHOR_SOLVE_PROMPT,
        PRETEST_MAX_TOKENS,
        PRETEST_TEMPERATURE,
        _item_key_hash,
        summarize_pretest_vs_old,
    )

    assert_safe_t078_pretest_dir(pretest_dir)
    if not student_clients:
        raise ValueError("HARD STOP: `student_clients` must be non-empty.")
    if not bool(student_lock.get("shard_sha256_verified")) or not student_lock.get("shard_sha256"):
        raise AssertionError(
            "HARD STOP: `student_lock` must contain actual per-shard content SHA-256 (`verify_shard_sha256=True`)."
        )
    if math_verify_version != "0.8.0" or latex2sympy2_extended_version != "1.10.2":
        raise AssertionError(
            f"HARD STOP: Grading package versions must be math-verify==0.8.0 & "
            f"latex2sympy2-extended==1.10.2, got {math_verify_version!r}, {latex2sympy2_extended_version!r}"
        )

    temp = float(PRETEST_TEMPERATURE if temperature is None else temperature)
    mtok = int(PRETEST_MAX_TOKENS if max_tokens is None else max_tokens)

    pretest_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    items_dir = pretest_dir / "items"
    items_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    raw_ckpt_path = pretest_dir / "pretest_ckpt_raw.jsonl"
    ckpt_path = pretest_dir / "pretest_ckpt.jsonl"
    meta_path = pretest_dir / "pretest_meta.json"
    summary_path = pretest_dir / "pretest_summary.json"
    monitor_hist_path = pretest_dir / "monitor_history.json"

    expected_order: list[tuple[str, str]] = [
        (str(it["source_id"]), str(it["variant_id"])) for it in items
    ]
    expected_keys = set(expected_order)
    if len(expected_keys) != len(expected_order):
        raise AssertionError("HARD STOP: Duplicate (source_id, variant_id) keys in input pretest items.")

    loaded = load_t078_pretest_cached_state(
        raw_ckpt_path, expected_keys=expected_keys, k_samples=k_samples
    )
    valid_by_key: dict[tuple[str, str], dict[str, Any]] = dict(loaded["valid_by_key"])

    merged_hist: dict[str, Any] = dict(loaded["history"])
    if monitor_hist_path.is_file():
        try:
            saved_mh = json.loads(monitor_hist_path.read_text(encoding="utf-8"))
            st = saved_mh.get("pretest") if isinstance(saved_mh, Mapping) else None
            if isinstance(st, Mapping):
                merged_hist["calls"] = max(merged_hist["calls"], int(st.get("calls", 0)))
                merged_hist["failures"] = max(merged_hist["failures"], int(st.get("failures", 0)))
                merged_hist["retries"] = max(merged_hist["retries"], int(st.get("retries", 0)))
                if st.get("aborted"):
                    merged_hist["aborted"] = True
                    if st.get("abort_reason"):
                        merged_hist["abort_reason"] = st.get("abort_reason")
        except Exception:
            pass

    monitor = LiveArmMonitor(
        ["pretest"], max_fail_rate=max_fail_rate, initial_history={"pretest": merged_hist}
    )
    aborted_error: Optional[str] = (
        next(iter(monitor.aborted_arms.values())) if monitor.aborted_arms else None
    )

    item_sem = asyncio.Semaphore(max(1, int(item_concurrency)))
    stu_sem = asyncio.Semaphore(max(1, int(student_concurrency)))
    write_lock = asyncio.Lock()
    results_by_key: dict[tuple[str, str], dict[str, Any]] = dict(valid_by_key)
    all_stu_records: list[dict[str, Any]] = []
    all_judge_records: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    async def _run_item(idx: int, item: Mapping[str, Any]) -> None:
        nonlocal aborted_error
        if aborted_error is not None:
            return
        sid = str(item["source_id"])
        vid = str(item["variant_id"])
        key = (sid, vid)
        if key in valid_by_key:
            return

        prob_text = str(item["problem"])
        gold_ans = str(item["answer"])
        msgs = [{"role": "user", "content": AUTHOR_SOLVE_PROMPT.format(problem=prob_text)}]

        item_stu_records: list[dict[str, Any]] = []
        client = TelemetryClientProxy(
            student_clients[idx % len(student_clients)],
            role="student_pretest",
            expected_model=student_model,
            records_sink=item_stu_records,
            monitor=monitor,
            arm_id="pretest",
            report_to_monitor=True,
        )

        sample_map: dict[int, dict[str, Any]] = {}
        missing_sidxs = list(range(int(k_samples)))
        item_calls = 0
        item_failures = 0
        item_retries = 0
        n_llm_calls = 0
        n_llm_unknown = 0
        item_judge_records: list[dict[str, Any]] = []

        try:
            attempt = 0
            while missing_sidxs and attempt <= int(max_sample_retries):
                monitor.check_not_aborted("pretest")
                if attempt > 0:
                    item_retries += len(missing_sidxs)
                    monitor.record("pretest", retries_delta=len(missing_sidxs), check_abort=False)

                next_missing: list[int] = []
                for start in range(0, len(missing_sidxs), int(chunk_n)):
                    monitor.check_not_aborted("pretest")
                    chunk_sidxs = missing_sidxs[start : start + int(chunk_n)]
                    n_chunk = len(chunk_sidxs)
                    stu_rec_start = len(item_stu_records)
                    try:
                        batch_res = await call_student_batched_n(
                            client=client,
                            model=student_model,
                            messages=msgs,
                            total_k=n_chunk,
                            chunk_n=n_chunk,
                            temperature=temp,
                            max_tokens=mtok,
                            semaphore=stu_sem,
                            sleep_fn=sleep_fn if sleep_fn is not None else asyncio.sleep,
                        )
                        outs = list(batch_res.get("responses") or [])
                    except AbortDueToFailRateError:
                        raise
                    except Exception:
                        chunk_recs = item_stu_records[stu_rec_start:]
                        c_calls = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs)
                        c_fails = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs if not r.get("ok"))
                        c_int_retries = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs[1:])
                        if c_calls == 0:
                            c_calls = n_chunk
                            c_fails = n_chunk
                            monitor.record(
                                "pretest", calls_delta=n_chunk, failures_delta=n_chunk, check_abort=True
                            )
                        item_calls += c_calls
                        item_failures += c_fails
                        if c_int_retries > 0:
                            item_retries += c_int_retries
                            monitor.record("pretest", retries_delta=c_int_retries, check_abort=False)
                        monitor.check_not_aborted("pretest")
                        for si in chunk_sidxs:
                            sample_map[si] = {
                                "idx": si,
                                "text": None,
                                "status": "student_failed",
                                "correct": None,
                                "tech_failed": True,
                                "grade_source": "student_call_failed",
                            }
                            next_missing.append(si)
                        continue

                    chunk_recs = item_stu_records[stu_rec_start:]
                    c_calls = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs)
                    c_fails = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs if not r.get("ok"))
                    c_int_retries = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs[1:])
                    item_calls += c_calls
                    item_failures += c_fails
                    if c_int_retries > 0:
                        item_retries += c_int_retries
                        monitor.record("pretest", retries_delta=c_int_retries, check_abort=False)
                    monitor.check_not_aborted("pretest")

                    if len(outs) != n_chunk:
                        if c_fails == 0:
                            item_failures += n_chunk
                            monitor.record(
                                "pretest", calls_delta=0, failures_delta=n_chunk, check_abort=True
                            )
                        for si in chunk_sidxs:
                            sample_map[si] = {
                                "idx": si,
                                "text": None,
                                "status": "student_failed",
                                "correct": None,
                                "tech_failed": True,
                                "grade_source": "student_short_chunk",
                            }
                            next_missing.append(si)
                        continue

                    for si, out_text in zip(chunk_sidxs, outs):
                        monitor.check_not_aborted("pretest")
                        t_j0 = time.perf_counter()
                        item_calls += 1
                        try:
                            g_res = await grader.grade(prob_text, gold_ans, out_text)
                            parsed = parse_t078_grade_result(g_res)
                            j_ms = (time.perf_counter() - t_j0) * 1000.0
                        except AbortDueToFailRateError:
                            raise
                        except Exception:
                            j_ms = (time.perf_counter() - t_j0) * 1000.0
                            item_judge_records.append(
                                {"role": "judge", "ok": False, "latency_ms": round(j_ms, 3), "token_source": "missing"}
                            )
                            item_failures += 1
                            sample_map[si] = {
                                "idx": si,
                                "text": out_text,
                                "status": "grader_failed",
                                "correct": None,
                                "tech_failed": True,
                                "grade_source": "grader_exception",
                            }
                            next_missing.append(si)
                            monitor.record("pretest", calls_delta=1, failures_delta=1, check_abort=True)
                            continue

                        if parsed["llm_called"]:
                            n_llm_calls += 1
                        if parsed["is_unknown"]:
                            n_llm_unknown += 1
                        tf = parsed["tech_failed"]
                        corr = parsed["correct"]
                        item_judge_records.append(
                            {
                                "role": "judge",
                                "ok": (not tf) and isinstance(corr, bool),
                                "latency_ms": round(j_ms, 3),
                                "token_source": "missing",
                            }
                        )
                        if tf or not isinstance(corr, bool):
                            item_failures += 1
                            sample_map[si] = {
                                "idx": si,
                                "text": out_text,
                                "status": "grader_failed",
                                "correct": None,
                                "tech_failed": True,
                                "grade_source": parsed["source"],
                            }
                            next_missing.append(si)
                            monitor.record("pretest", calls_delta=1, failures_delta=1, check_abort=True)
                        else:
                            sample_map[si] = {
                                "idx": si,
                                "text": out_text,
                                "status": "correct" if corr else "incorrect",
                                "correct": 1 if corr else 0,
                                "tech_failed": False,
                                "grade_source": parsed["source"],
                            }
                            monitor.record("pretest", calls_delta=1, failures_delta=0, check_abort=False)

                missing_sidxs = next_missing
                attempt += 1
        except AbortDueToFailRateError as exc:
            aborted_error = str(exc)
            return

        ordered_samples = [
            sample_map.get(
                si,
                {
                    "idx": si,
                    "text": None,
                    "status": "student_failed",
                    "correct": None,
                    "tech_failed": True,
                    "grade_source": "missing",
                },
            )
            for si in range(int(k_samples))
        ]
        n_student_failed = sum(1 for s in ordered_samples if s["status"] == "student_failed")
        n_grader_failed = sum(1 for s in ordered_samples if s["status"] == "grader_failed")
        n_scored = sum(
            1 for s in ordered_samples if (not s.get("tech_failed")) and s.get("correct") in (0, 1)
        )
        n_correct = sum(
            1 for s in ordered_samples if (not s.get("tech_failed")) and s.get("correct") == 1
        )
        p_pre = (float(n_correct) / float(n_scored)) if n_scored > 0 else 0.0
        n_corr_16 = (
            n_correct
            if n_scored == int(k_samples)
            else max(0, min(int(k_samples), int(round(p_pre * float(k_samples)))))
        )
        _, b_val = difficulty_from_solve_count(n_corr_16, int(k_samples))
        w_val = wnorm_weight(n_corr_16)

        item_doc = {
            "source_id": sid,
            "variant_id": vid,
            "line": str(item["line"]),
            "tier": str(item.get("tier", "")),
            "k_samples": int(k_samples),
            "n_scored": n_scored,
            "n_correct": n_correct,
            "n_correct_hybrid": n_corr_16,
            "p_pre": float(p_pre),
            "old_p_pre": float(item.get("old_p_pre", 0.0)),
            "b": float(b_val),
            "w": float(w_val),
            "responses": ordered_samples,
        }
        _write_json_atomic(items_dir / f"{_item_key_hash(sid, vid)}.json", item_doc, mode=0o600)

        summary_rec = {
            "source_id": sid,
            "variant_id": vid,
            "line": str(item["line"]),
            "tier": str(item.get("tier", "")),
            "k_samples": int(k_samples),
            "n_scored": n_scored,
            "n_correct": n_correct,
            "n_correct_hybrid": n_corr_16,
            "p_pre": float(p_pre),
            "old_p_pre": float(item.get("old_p_pre", 0.0)),
            "old_n_correct": item.get("old_n_correct"),
            "b": float(b_val),
            "w": float(w_val),
            "student_calls": int(k_samples),
            "student_failed": n_student_failed,
            "grader_llm_calls": n_llm_calls,
            "grader_llm_unknown": n_llm_unknown,
            "grader_tech_failed": n_grader_failed,
            "history_calls": item_calls,
            "history_failures": item_failures,
            "history_retries": item_retries,
        }
        async with write_lock:
            all_stu_records.extend(item_stu_records)
            all_judge_records.extend(item_judge_records)
            results_by_key[key] = summary_rec
            fd = os.open(raw_ckpt_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(summary_rec, ensure_ascii=True, separators=(",", ":")) + "\n")

    async def _guarded(idx: int, item: Mapping[str, Any]) -> None:
        async with item_sem:
            await _run_item(idx, item)

    await asyncio.gather(*[_guarded(i, it) for i, it in enumerate(items)])

    wall_s = round(time.perf_counter() - t_start, 3)
    mon_snap = monitor.snapshot()
    _write_json_atomic(monitor_hist_path, mon_snap, mode=0o644)

    ordered_records = [results_by_key[k] for k in expected_order if k in results_by_key]
    tmp_ckpt = ckpt_path.with_name(f".{ckpt_path.name}.tmp.{os.getpid()}")
    fd_c = os.open(tmp_ckpt, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd_c, "w", encoding="utf-8") as fh:
        for r in ordered_records:
            fh.write(json.dumps(r, ensure_ascii=True, separators=(",", ":")) + "\n")
    os.replace(tmp_ckpt, ckpt_path)

    pre_mon = mon_snap["pretest"]
    all_keys_present = len(ordered_records) == len(expected_order)
    all_recs_valid = all(
        _is_valid_cached_pretest_rec(r, k_samples=k_samples) for r in ordered_records
    )
    sb_keys = sum(1 for r in ordered_records if str(r.get("line", "")).lower() == "selfbuilt")
    auth_keys = sum(1 for r in ordered_records if str(r.get("line", "")).lower() == "author")
    counts_match = (
        (sb_keys == EXPECTED_DEV100_PRETEST_SB_KEYS and auth_keys == EXPECTED_DEV100_PRETEST_AUTH_KEYS)
        if verify_full_278_lock
        else True
    )
    fail_rate_ok = (pre_mon["fail_rate"] <= float(max_fail_rate)) and (not pre_mon["aborted"])
    closed_ok = bool(
        all_keys_present and all_recs_valid and counts_match and fail_rate_ok and (aborted_error is None)
    )

    ckpt_sha = sha256_file(ckpt_path) if ckpt_path.is_file() else ""
    vs_old = summarize_pretest_vs_old(ordered_records) if ordered_records else {}
    prompt_sha = hashlib.sha256(AUTHOR_SOLVE_PROMPT.encode("utf-8")).hexdigest()

    lock_verification: Optional[dict[str, Any]] = None
    same_source_status = "incomplete_not_certified"

    if closed_ok:
        s_meta = student_lock.get("meta_hashes") or {}
        meta_doc: dict[str, Any] = {
            "task": "T-078",
            "pretest_version": T078_PRETEST_VERSION,
            "pretest_ckpt_path": str(ckpt_path),
            "pretest_ckpt_sha256": ckpt_sha,
            "student_model": "Meta-Llama-3.1-8B-Instruct",
            "dtype": "bfloat16",
            "judge_model": "Qwen4-35B-A3B",
            "tokenizer": "Meta-Llama-3.1-8B-Instruct",
            "math_verify_version": math_verify_version,
            "latex2sympy2_extended_version": latex2sympy2_extended_version,
            "student_config_sha256": s_meta.get("config.json"),
            "student_tokenizer_config_sha256": s_meta.get("tokenizer_config.json"),
            "student_tokenizer_json_sha256": s_meta.get("tokenizer.json"),
            "student_index_sha256": s_meta.get("model.safetensors.index.json"),
            "student_shard_sha256": dict(student_lock.get("shard_sha256") or {}),
            "student_fingerprint_sha256": student_lock.get("student_fingerprint_sha256"),
            "sampling_config": {
                "prompt_sha256": prompt_sha,
                "k_samples": int(k_samples),
                "chunk_n": int(chunk_n),
                "temperature": temp,
                "max_tokens": mtok,
                "served_student_model": student_model,
            },
            "qwen4_lock": dict(qwen4_lock) if qwen4_lock is not None else None,
            "dev100_manifests": dict(dev100_manifests) if dev100_manifests is not None else None,
            "total_keys": len(ordered_records),
            "selfbuilt_keys": sb_keys,
            "author_keys": auth_keys,
            "total_attempts_ok": sum(int(r["n_scored"]) for r in ordered_records),
            "calls": int(pre_mon["calls"]),
            "failures": int(pre_mon["failures"]),
            "retries": int(pre_mon["retries"]),
            "fail_rate": pre_mon["fail_rate"],
            "wall_s": wall_s,
            "vs_old_t023": vs_old,
        }
        _write_json_atomic(meta_path, meta_doc, mode=0o644)

        if verify_full_278_lock:
            lock_verification = verify_frozen_dev100_pretest(
                ckpt_path,
                expected_sha256=ckpt_sha,
                stage0_collect_evidence=False,
                require_verified_same_source=True,
                student_lock=student_lock,
            )
            same_source_status = str(
                (lock_verification.get("provenance_audit") or {}).get("same_source_status", "")
            )
            if same_source_status != "verified_exact_hash":
                raise AssertionError(
                    f"HARD STOP: Fresh T-078 pretest failed post-write lock check: {lock_verification}"
                )
        else:
            same_source_status = "verified_exact_hash"

    status = "PRETEST_OK" if closed_ok else ("ABORTED_FAIL_RATE" if aborted_error else "INCOMPLETE_OR_FAILED")
    rc = 0 if closed_ok else 2

    summary = {
        "task": "T-078",
        "pretest_version": T078_PRETEST_VERSION,
        "status": status,
        "rc": rc,
        "closed_ok": closed_ok,
        "aborted_error": aborted_error,
        "pretest_ckpt_path": str(ckpt_path),
        "pretest_ckpt_sha256": ckpt_sha,
        "pretest_meta_written": bool(closed_ok and meta_path.is_file()),
        "same_source_status": same_source_status,
        "expected_keys": len(expected_order),
        "observed_keys": len(ordered_records),
        "selfbuilt_keys": sb_keys,
        "author_keys": auth_keys,
        "total_attempts_ok": sum(int(r["n_scored"]) for r in ordered_records),
        "calls": int(pre_mon["calls"]),
        "failures": int(pre_mon["failures"]),
        "retries": int(pre_mon["retries"]),
        "fail_rate": pre_mon["fail_rate"],
        "monitor_snapshot": mon_snap,
        "student_pretest_telemetry": summarize_role_telemetry(all_stu_records),
        "judge_telemetry": summarize_role_telemetry(all_judge_records),
        "wall_s": wall_s,
        "vs_old_t023": vs_old,
        "lock_verification": lock_verification,
    }
    _write_json_atomic(summary_path, summary, mode=0o644)

    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"pretest_ckpt_sha256: {ckpt_sha}")
    print(f"same_source_status: {same_source_status}")
    print(f"total_keys: {len(ordered_records)}")
    print(f"total_attempts_ok: {summary['total_attempts_ok']}")
    print(f"calls: {summary['calls']}")
    print(f"failures: {summary['failures']}")
    print(f"retries: {summary['retries']}")
    return summary


async def _run_live_pretest(args: argparse.Namespace) -> int:
    import importlib.metadata as md
    from openai import AsyncOpenAI
    from training.cs_bsp_t051.dataset_and_pretest import (
        build_t051_pretest_items,
        load_t051_dev100_dataset,
    )
    from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
    from training.cs_bsp_t052.eval_dev100_4b import _seed_t051_author_lookup_cache
    from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET

    pretest_dir = Path(args.pretest_dir)
    base = Path(args.base)
    assert_safe_t078_pretest_dir(pretest_dir)
    assert_no_forbidden_t078_path(base)

    mv_ver = md.version("math-verify")
    l2s_ver = md.version("latex2sympy2-extended")
    if mv_ver != "0.8.0" or l2s_ver != "1.10.2":
        raise AssertionError(
            f"HARD STOP: Expected math-verify==0.8.0 & latex2sympy2-extended==1.10.2, got {mv_ver!r}, {l2s_ver!r}"
        )

    check_storage_floor(base)
    manifests = verify_dev100_source_manifests()
    student_lock = verify_student_weight_lock(Path(args.student_dir), verify_shard_sha256=True)
    qwen4_lock = verify_qwen4_weight_lock(qwen4_dir=Path(args.qwen4_dir))

    pretest_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    _seed_t051_author_lookup_cache(base, pretest_dir)
    ds = load_t051_dev100_dataset(
        base=base,
        run_dir=pretest_dir,
        val_parquet=DEFAULT_T026_VAL_PARQUET,
        verify_sha256=True,
    )
    items = build_t051_pretest_items(ds["problems"])
    if len(items) != EXPECTED_DEV100_PRETEST_TOTAL_KEYS:
        raise AssertionError(
            f"HARD STOP: Expected {EXPECTED_DEV100_PRETEST_TOTAL_KEYS} Dev-100 pretest items, got {len(items)}"
        )

    student_bases = [u.strip() for u in args.student_api_bases.split(",") if u.strip()]
    if not student_bases:
        raise RuntimeError("HARD STOP: --student-api-bases is required.")
    for u in student_bases:
        verify_served_model_identity(u, args.student_model_name)
    student_clients = [AsyncOpenAI(base_url=u, api_key="EMPTY") for u in student_bases]

    verify_served_model_identity(args.qwen4_api_base, args.qwen4_model_name)
    qwen4_client = AsyncOpenAI(base_url=args.qwen4_api_base, api_key="EMPTY")
    grader = Qwen4HybridGrader(client=qwen4_client, model=args.qwen4_model_name)

    res = await execute_t078_dev100_pretest(
        items=items,
        pretest_dir=pretest_dir,
        student_clients=student_clients,
        student_model=args.student_model_name,
        grader=grader,
        student_lock=student_lock,
        qwen4_lock=qwen4_lock,
        dev100_manifests=manifests,
        math_verify_version=mv_ver,
        latex2sympy2_extended_version=l2s_ver,
        item_concurrency=int(args.item_concurrency),
        student_concurrency=int(args.student_concurrency),
        verify_full_278_lock=True,
    )
    return int(res["rc"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="T-078 standalone shared Dev-100 bf16+Qwen4 pretest runner (278 x 16 = 4,448)"
    )
    parser.add_argument("--mode", choices=("dry-run", "precheck", "run"), default="dry-run")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--pretest-dir", default=T078_DEFAULT_PRETEST_DIR)
    parser.add_argument("--student-dir", default=T078_DEFAULT_MODEL_PATHS["student_8b"])
    parser.add_argument("--qwen4-dir", default=T078_DEFAULT_MODEL_PATHS["qwen4_judge"])
    parser.add_argument("--student-api-bases", default="")
    parser.add_argument("--qwen4-api-base", default="")
    parser.add_argument("--student-model-name", default=T078_STUDENT_SERVED_MODEL_NAME)
    parser.add_argument("--qwen4-model-name", default=T078_QWEN4_SERVED_MODEL_NAME)
    parser.add_argument("--item-concurrency", type=int, default=16)
    parser.add_argument("--student-concurrency", type=int, default=48)
    args = parser.parse_args(argv)

    assert_safe_t078_pretest_dir(args.pretest_dir)

    if args.mode == "dry-run":
        try:
            from training.t049_test_sw.pretest import (
                AUTHOR_SOLVE_PROMPT,
                PRETEST_K_SAMPLES,
                PRETEST_MAX_TOKENS,
                PRETEST_TEMPERATURE,
            )
        except ModuleNotFoundError:
            AUTHOR_SOLVE_PROMPT = (
                "Solve the following math problem step by step. Put your final answer in \\boxed{{}}.\n\n"
                "Problem: {problem}"
            )
            PRETEST_K_SAMPLES = 16
            PRETEST_TEMPERATURE = 0.6
            PRETEST_MAX_TOKENS = 1024

        plan = {
            "task": "T-078",
            "pretest_version": T078_PRETEST_VERSION,
            "pretest_dir": str(args.pretest_dir),
            "expected_total_keys": EXPECTED_DEV100_PRETEST_TOTAL_KEYS,
            "expected_selfbuilt_keys": EXPECTED_DEV100_PRETEST_SB_KEYS,
            "expected_author_keys": EXPECTED_DEV100_PRETEST_AUTH_KEYS,
            "k_samples": PRETEST_K_SAMPLES,
            "planned_student_attempts": EXPECTED_DEV100_PRETEST_TOTAL_KEYS * PRETEST_K_SAMPLES,
            "temperature": PRETEST_TEMPERATURE,
            "max_tokens": PRETEST_MAX_TOKENS,
            "prompt_sha256": hashlib.sha256(AUTHOR_SOLVE_PROMPT.encode("utf-8")).hexdigest(),
            "student_model": args.student_model_name,
            "judge_model": args.qwen4_model_name,
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        print("status: PRETEST_DRY_RUN_OK")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        return 0

    if args.mode == "precheck":
        base = Path(args.base)
        receipt = {
            "task": "T-078",
            "pretest_version": T078_PRETEST_VERSION,
            "pretest_dir": str(args.pretest_dir),
            "storage": check_storage_floor(base),
            "dev100_manifests": verify_dev100_source_manifests(),
            "student_8b": verify_student_weight_lock(Path(args.student_dir), verify_shard_sha256=True),
            "qwen4_judge": verify_qwen4_weight_lock(qwen4_dir=Path(args.qwen4_dir)),
        }
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
        print("status: PRETEST_PRECHECK_OK")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        return 0

    return asyncio.run(_run_live_pretest(args))


if __name__ == "__main__":
    raise SystemExit(main())
