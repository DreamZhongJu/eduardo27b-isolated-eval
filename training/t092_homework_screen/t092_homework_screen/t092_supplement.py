"""Batched supplement solving, clean record assembly, and Table 1 markdown renderer for J-001 (v5).

Strictly follows:
- Read-only on source datasets; strips ALL student scores (reads `extra_info` only from parquet).
- Explicit T-042 dev ref schema loader (`ground_truth_solution`/`problem_id`/`ground_truth_answer`).
- Local Qwen3.6-27B concurrent supplement solver with `math-verify==0.8.0` verification,
  rejecting answer-only strings, resumable 0600 JSONL checkpoints, counts-only summaries.
- Zero raw text or problem IDs in Table 1 output (plain Chinese words, `< 20` marked `题少，只看方向`).
- Zero file hashing or byte-by-byte comparisons.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from t092_homework_screen.t092_client import (
    VLLMChatClient,
    default_answer_equiv,
    verify_solution_on_main_thread,
)
from t092_homework_screen.t092_core import (
    append_jsonl_0600,
    assert_no_text_leak_in_summary,
    assert_not_test_path,
    classify_origin,
    difficulty_bucket,
    is_answer_only_solution,
    parse_variants_field,
    read_jsonl,
    write_json_0600,
    write_jsonl_0600,
)


def _read_extra_info_only(path: Path) -> List[Dict[str, Any]]:
    assert_not_test_path(path)
    suf = path.suffix.lower()
    if suf == ".parquet":
        import pyarrow.parquet as pq

        schema_names = pq.read_schema(str(path)).names
        if "extra_info" not in schema_names:
            raise ValueError("missing_extra_info_column_in_parquet")
        tbl = pq.read_table(str(path), columns=["extra_info"])
        out: List[Dict[str, Any]] = []
        for item in tbl.to_pylist():
            ei = item.get("extra_info") if isinstance(item, Mapping) else None
            if isinstance(ei, str):
                ei = json.loads(ei)
            if not isinstance(ei, Mapping):
                raise ValueError("extra_info_row_not_mapping")
            out.append(dict(ei))
        return out
    if suf in (".jsonl", ".ndjson"):
        return read_jsonl(path)
    raise ValueError(f"unsupported_format:{suf}")


def load_t042_dev_ref_map(path: Path) -> Dict[str, str]:
    """Explicit loader for T-042 `smoke_run2/selfsolve/ref_solutions.jsonl` schema.

    Schema verified on Pro 5000 (94 rows):
    ['ground_truth_answer', 'ground_truth_solution', 'problem_id', 'source',
     'source_problem', 'split', 'verified_attempt', 'visible_tokens']
    Requires non-empty `ground_truth_solution` (not answer-only) and non-null `verified_attempt`.
    """
    assert_not_test_path(path)
    out: Dict[str, str] = {}
    for r in read_jsonl(path):
        pid = str(r.get("problem_id") or r.get("source_id") or "").strip()
        if not pid:
            continue
        if r.get("verified_attempt") is None:
            continue
        sol = str(r.get("ground_truth_solution") or "").strip()
        ans = r.get("ground_truth_answer")
        if sol and not is_answer_only_solution(sol, ans):
            out[pid] = sol
    return out


def build_solve_queue_and_base_records(
    *,
    val_path: Path,
    dev_ref_path: Path,
    author_lookup_path: Path,
    train_path: Path,
    t065_ref_path: Path,
    t023_measured_path: Path,
    dev500_ids_path: Path,
    out_dir: Path,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """Assemble clean, score-stripped calibration/dev/train base records and a deduplicated solve queue."""
    for p in (val_path, dev_ref_path, author_lookup_path, train_path, t065_ref_path, t023_measured_path, dev500_ids_path, out_dir):
        assert_not_test_path(p)

    # Origins lookup (source_id, variant_id) -> origin
    origin_map: Dict[Tuple[str, str], str] = {}
    for r in read_jsonl(t023_measured_path):
        sid = str(r.get("source_id") or "").strip()
        for v in parse_variants_field(r.get("variants")):
            vid = str(v.get("variant_id") or "").strip()
            orig = str(v.get("origin") or "").strip()
            if sid and vid and orig:
                origin_map[(sid, vid)] = orig

    dev_ref_map = load_t042_dev_ref_map(dev_ref_path)
    t065_ref_map: Dict[str, str] = {}
    for r in read_jsonl(t065_ref_path):
        sid = str(r.get("source_id") or r.get("problem_id") or "").strip()
        if not sid or r.get("verified") is not True:
            continue
        payload = r.get("_solution_payload") if isinstance(r.get("_solution_payload"), Mapping) else {}
        sol = str(r.get("ref_solution") or payload.get("ground_truth_solution") or r.get("selected_solution") or r.get("solution") or "").strip()
        ans = r.get("source_answer") or r.get("answer")
        if sol and not is_answer_only_solution(sol, ans):
            t065_ref_map[sid] = sol

    dev500_ids: Set[str] = {
        str(r.get("source_id") or r.get("problem_id") or "").strip()
        for r in read_jsonl(dev500_ids_path)
    }
    dev500_ids.discard("")

    author_lookup = json.loads(author_lookup_path.read_text(encoding="utf-8"))
    if not isinstance(author_lookup, Mapping):
        raise ValueError("author_lookup_must_be_mapping")

    # 1) Dev author calibration pairs (94 problems present in dev_ref_map) + Dev self_generated records
    val_rows = _read_extra_info_only(val_path)
    author_pairs: List[Dict[str, Any]] = []
    dev_records: List[Dict[str, Any]] = []
    dev94_ids: Set[str] = set()
    solve_tasks: Dict[str, Dict[str, Any]] = {}

    def _enqueue(task_key: str, problem: str, answer: str, kind: str) -> None:
        if task_key not in solve_tasks and problem.strip() and answer.strip():
            solve_tasks[task_key] = {"task_key": task_key, "kind": kind, "problem": problem.strip(), "answer": answer.strip()}

    for r in val_rows:
        sid = str(r.get("source_id") or "").strip()
        if not sid or sid not in dev_ref_map:
            continue
        ex_prob = str(r.get("problem") or "").strip()
        ex_ans = str(r.get("answer") if r.get("answer") is not None else "").strip()
        ex_sol = dev_ref_map[sid]
        auth = author_lookup.get(sid)
        if not isinstance(auth, Mapping):
            continue
        hw_prob = str(auth.get("transfer_problem") or "").strip()
        hw_ans = str(auth.get("transfer_answer") if auth.get("transfer_answer") is not None else "").strip()
        if not ex_prob or not ex_ans or not hw_prob or not hw_ans:
            continue
        dev94_ids.add(sid)
        auth_tk = f"auth_hw|{sid}"
        _enqueue(auth_tk, hw_prob, hw_ans, "dev_author_hw")
        author_pairs.append({
            "pair_id": f"auth_{sid}",
            "source_id": sid,
            "example_sid": sid,
            "homework_sid": sid,
            "example": ex_prob,
            "example_solution": ex_sol,
            "example_answer": ex_ans,
            "homework": hw_prob,
            "homework_solution": "",
            "homework_solution_key": auth_tk,
            "homework_answer": hw_ans,
        })
        for v in parse_variants_field(r.get("variants")):
            vid = str(v.get("variant_id") or "").strip()
            orig = classify_origin(v, sid=sid, origin_map=origin_map)
            v_prob = str(v.get("problem") or "").strip()
            v_ans = str(v.get("answer") if v.get("answer") is not None else "").strip()
            if orig == "self_generated" and v_prob and v_ans:
                tk = f"dev_hw|{sid}|{vid}"
                _enqueue(tk, v_prob, v_ans, "dev_self_hw")
                dev_records.append({
                    "source_id": sid,
                    "variant_id": vid,
                    "origin": "self_generated",
                    "difficulty": difficulty_bucket(v),
                    "ladder_rank": v.get("ladder_rank"),
                    "example": ex_prob,
                    "example_solution": ex_sol,
                    "example_answer": ex_ans,
                    "homework": v_prob,
                    "homework_solution": "",
                    "homework_solution_key": tk,
                    "homework_answer": v_ans,
                })
            elif v_prob and v_ans:
                # Keep non-self records for transparent exclusion/accounting in screen summary
                dev_records.append({
                    "source_id": sid,
                    "variant_id": vid,
                    "origin": orig,
                    "difficulty": difficulty_bucket(v),
                    "ladder_rank": v.get("ladder_rank"),
                    "example": ex_prob,
                    "example_solution": ex_sol,
                    "example_answer": ex_ans,
                    "homework": v_prob,
                    "homework_solution": "",
                    "homework_answer": v_ans,
                })

    # 2) Train 1,389 pool records (strictly excluding dev500 and dev94)
    train_rows = _read_extra_info_only(train_path)
    train_records: List[Dict[str, Any]] = []
    train_orig_counts: Counter = Counter()
    for r in train_rows:
        sid = str(r.get("source_id") or "").strip()
        if not sid:
            continue
        ex_prob = str(r.get("problem") or "").strip()
        ex_ans = str(r.get("answer") if r.get("answer") is not None else "").strip()
        ex_sol = t065_ref_map.get(sid, "")
        ex_tk = ""
        is_excl = (sid in dev500_ids or sid in dev94_ids)
        if not ex_sol and not is_excl and ex_prob and ex_ans:
            ex_tk = f"train_ex|{sid}"
            _enqueue(ex_tk, ex_prob, ex_ans, "train_ex")
        for v in parse_variants_field(r.get("variants")):
            vid = str(v.get("variant_id") or "").strip()
            orig = classify_origin(v, sid=sid, origin_map=origin_map)
            train_orig_counts[orig] += 1
            v_prob = str(v.get("problem") or "").strip()
            v_ans = str(v.get("answer") if v.get("answer") is not None else "").strip()
            hw_tk = ""
            if orig == "self_generated" and not is_excl and v_prob and v_ans:
                hw_tk = f"train_hw|{sid}|{vid}"
                _enqueue(hw_tk, v_prob, v_ans, "train_self_hw")
            train_records.append({
                "source_id": sid,
                "variant_id": vid,
                "origin": orig,
                "difficulty": difficulty_bucket(v),
                "ladder_rank": v.get("ladder_rank"),
                "example": ex_prob,
                "example_solution": ex_sol,
                "example_solution_key": ex_tk,
                "example_answer": ex_ans,
                "homework": v_prob,
                "homework_solution": "",
                "homework_solution_key": hw_tk,
                "homework_answer": v_ans,
            })

    author_pairs.sort(key=lambda x: x["source_id"])
    write_jsonl_0600(out_dir / "dev_author_94_base.jsonl", author_pairs, allow_overwrite=allow_overwrite)
    write_jsonl_0600(out_dir / "dev_author_smoke_base.jsonl", author_pairs[:4], allow_overwrite=allow_overwrite)
    write_jsonl_0600(out_dir / "dev_records_base.jsonl", dev_records, allow_overwrite=allow_overwrite)
    write_jsonl_0600(out_dir / "train_records_base.jsonl", train_records, allow_overwrite=allow_overwrite)
    write_jsonl_0600(out_dir / "dev94_ids.jsonl", [{"source_id": s} for s in sorted(dev94_ids)], allow_overwrite=allow_overwrite)
    write_jsonl_0600(out_dir / "solve_queue.jsonl", [solve_tasks[k] for k in sorted(solve_tasks)], allow_overwrite=allow_overwrite)

    kind_counts = Counter(t["kind"] for t in solve_tasks.values())
    summary = {
        "status": "T092_PREPARE_ALL_OK",
        "rc": 0,
        "calls": 0,
        "failures": 0,
        "dev_author_pairs": len(author_pairs),
        "dev_records_total": len(dev_records),
        "dev_self_records": sum(1 for r in dev_records if r["origin"] == "self_generated"),
        "train_records_total": len(train_records),
        "train_origin_counts": {k: int(v) for k, v in sorted(train_orig_counts.items())},
        "train_t065_ref_reused": len(t065_ref_map),
        "solve_queue_total": len(solve_tasks),
        "solve_queue_by_kind": {k: int(v) for k, v in sorted(kind_counts.items())},
        "dev500_ids_count": len(dev500_ids),
        "dev94_ids_count": len(dev94_ids),
    }
    assert_no_text_leak_in_summary(summary)
    write_json_0600(out_dir / "prepare_all_summary.json", summary, allow_overwrite=allow_overwrite)
    return summary


_TERMINAL_SOLVE_STATUSES = frozenset({"verified", "unverified", "parse_empty", "answer_only", "missing_known_answer"})


def run_batch_solve(
    *,
    queue_path: Path,
    out_path: Path,
    summary_path: Path,
    solver_fn: Callable[[str], str],
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    require_math_verify: bool = True,
    concurrency: int = 32,
    max_wall_seconds: int = 10800,
    resume: bool = False,
) -> Dict[str, Any]:
    """Solve queued problems concurrently (HTTP only in threads), verify STRICTLY on main thread.

    Inbox #20: `math-verify==0.8.0` uses signal.alarm internally and MUST run on the main thread;
    library/timeout exceptions are recorded as `verifier_error` (`tech_failures=1`), never `unverified`.
    Inbox #21: On `--resume`, ONLY reuse rows whose `task_key` is in the current queue AND whose
    status is a terminal non-error outcome; retry `solver_failed`/`verifier_error` and never count
    out-of-queue keys as processed.
    """
    assert_not_test_path(queue_path)
    assert_not_test_path(out_path)
    assert_not_test_path(summary_path)
    checker = verify_fn

    queue = read_jsonl(queue_path)
    queue_keys: Set[str] = {str(t.get("task_key") or "").strip() for t in queue if str(t.get("task_key") or "").strip()}
    if len(queue_keys) != len(queue):
        raise ValueError("solve_queue_has_empty_or_duplicate_task_keys")

    batch_id = uuid.uuid4().hex[:16]
    done: Dict[str, Dict[str, Any]] = {}
    skipped_out_of_queue = 0
    retried_error_keys: Set[str] = set()
    if out_path.exists():
        if not resume:
            raise FileExistsError(f"solve_out_exists_without_resume:{out_path}")
        if summary_path.exists():
            try:
                old_sum = json.loads(summary_path.read_text(encoding="utf-8"))
                if old_sum.get("solve_batch_id"):
                    batch_id = str(old_sum["solve_batch_id"])
            except Exception:
                pass
        for r in read_jsonl(out_path):
            tk = str(r.get("task_key") or "").strip()
            if not tk:
                continue
            if tk not in queue_keys:
                skipped_out_of_queue += 1
                continue
            st = str(r.get("status") or "")
            if st in _TERMINAL_SOLVE_STATUSES:
                done[tk] = r
                retried_error_keys.discard(tk)
            else:
                retried_error_keys.add(tk)

    pending = [t for t in queue if str(t.get("task_key") or "").strip() not in done]
    t_start = time.monotonic()
    partial = False

    def _http_solve_only(task: Mapping[str, Any]) -> Dict[str, Any]:
        """Thread-only step: call local vLLM solver HTTP endpoint. NO math-verify here!"""
        tk = str(task["task_key"]).strip()
        ans = task.get("answer")
        if ans is None or str(ans).strip() == "":
            return {"task": task, "skip_status": "missing_known_answer", "sol": "", "calls": 0, "solver_error": ""}
        prompt = (
            "Solve the following math problem step by step. Show every key step clearly, "
            "and put the final answer in \\boxed{...}.\n\n"
            f"[PROBLEM]\n{str(task['problem']).strip()}"
        )
        try:
            sol = str(solver_fn(prompt) or "").strip()
            return {"task": task, "skip_status": "", "sol": sol, "calls": 1, "solver_error": ""}
        except Exception as exc:
            return {
                "task": task,
                "skip_status": "",
                "sol": "",
                "calls": 1,
                "solver_error": f"{type(exc).__name__}:{str(exc)[:80]}",
            }

    workers = max(1, int(concurrency))
    wave_size = workers * 2
    latest_by_key: Dict[str, Dict[str, Any]] = dict(done)
    for start in range(0, len(pending), wave_size):
        if (time.monotonic() - t_start) > max_wall_seconds:
            partial = True
            break
        wave = pending[start : start + wave_size]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_http_solve_only, t) for t in wave]
            for f in as_completed(futs):
                # STRICTLY MAIN THREAD: verify solution against known answer with math-verify==0.8.0
                res = f.result()
                task = res["task"]
                tk = str(task["task_key"]).strip()
                kd = str(task.get("kind") or "")
                if res["skip_status"]:
                    row = {
                        "solve_batch_id": batch_id,
                        "task_key": tk,
                        "kind": kd,
                        "status": res["skip_status"],
                        "verified": False,
                        "solution": "",
                        "calls": int(res["calls"]),
                        "tech_failures": 0,
                        "error_detail": "",
                    }
                elif res["solver_error"]:
                    row = {
                        "solve_batch_id": batch_id,
                        "task_key": tk,
                        "kind": kd,
                        "status": "solver_failed",
                        "verified": False,
                        "solution": "",
                        "calls": int(res["calls"]),
                        "tech_failures": 1,
                        "error_detail": str(res["solver_error"])[:100],
                    }
                else:
                    vr = verify_solution_on_main_thread(
                        solution=str(res["sol"]),
                        known_answer=task.get("answer"),
                        verify_fn=checker,
                        require_math_verify=require_math_verify,
                    )
                    row = {
                        "solve_batch_id": batch_id,
                        "task_key": tk,
                        "kind": kd,
                        "status": str(vr["status"]),
                        "verified": bool(vr["status"] == "verified"),
                        "solution": str(vr.get("solution") or ""),
                        "calls": int(res["calls"]),
                        "tech_failures": int(vr["tech_failures"]),
                        "error_detail": str(vr.get("error_detail") or "")[:100],
                    }
                append_jsonl_0600(out_path, row)
                latest_by_key[tk] = row

    all_rows = [latest_by_key[k] for k in sorted(latest_by_key)]
    by_status = Counter(str(r.get("status") or "") for r in all_rows)
    by_kind_ver: Counter = Counter()
    by_kind_tot: Counter = Counter()
    for r in all_rows:
        kd = str(r.get("kind") or "")
        by_kind_tot[kd] += 1
        if r.get("verified") is True:
            by_kind_ver[kd] += 1
    missing_unprocessed = len(queue_keys - set(latest_by_key))
    solver_failed_n = int(by_status.get("solver_failed", 0))
    verifier_error_n = int(by_status.get("verifier_error", 0))
    total_calls = sum(int(r.get("calls") or 0) for r in all_rows)
    total_failures = sum(int(r.get("tech_failures") or 0) for r in all_rows)

    complete_no_missing = (missing_unprocessed == 0 and not partial)
    if not complete_no_missing:
        status = "T092_BATCH_SOLVE_PARTIAL"
        rc = 2
    elif verifier_error_n > 0 or solver_failed_n > 0:
        status = "T092_BATCH_SOLVE_DONE_WITH_TECH_ERRORS"
        rc = 0
    else:
        status = "T092_BATCH_SOLVE_OK"
        rc = 0

    summary = {
        "status": status,
        "rc": rc,
        "calls": total_calls,
        "failures": total_failures,
        "solve_batch_id": batch_id,
        "queue_total": len(queue_keys),
        "processed_in_queue": len(all_rows),
        "missing_unprocessed": missing_unprocessed,
        "skipped_out_of_queue_old_keys": skipped_out_of_queue,
        "retried_error_keys_count": len(retried_error_keys),
        "verified_total": int(by_status.get("verified", 0)),
        "unverified_math_mismatch": int(by_status.get("unverified", 0)),
        "parse_empty_count": int(by_status.get("parse_empty", 0)),
        "answer_only_count": int(by_status.get("answer_only", 0)),
        "solver_failed_count": solver_failed_n,
        "verifier_error_count": verifier_error_n,
        "by_status": {k: int(v) for k, v in sorted(by_status.items())},
        "verified_by_kind": {k: f"{by_kind_ver[k]}/{by_kind_tot[k]}" for k in sorted(by_kind_tot)},
        "complete_reconciled": complete_no_missing and (len(all_rows) == len(queue_keys)),
        "verify_thread": "main_thread",
    }
    assert_no_text_leak_in_summary(summary)
    write_json_0600(summary_path, summary, allow_overwrite=True if resume else False)
    return summary


def attach_solved_solutions(
    *,
    in_jsonl: Path,
    solved_jsonl: Path,
    out_jsonl: Path,
    queue_path: Optional[Path] = None,
    solve_summary_path: Optional[Path] = None,
    require_complete_queue: bool = False,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """Attach verified solutions from `solved_jsonl` into base pairs/records JSONL.

    Inbox #21: Optionally reconciles `solved_jsonl` against `queue_path` and `solve_summary_path`
    (blocking formal assembly if queue keys are missing), and distinguishes unique example keys
    attached from variant-row counts.
    """
    assert_not_test_path(in_jsonl)
    assert_not_test_path(solved_jsonl)
    assert_not_test_path(out_jsonl)

    expected_batch_id = ""
    if require_complete_queue:
        if queue_path is None or solve_summary_path is None:
            raise RuntimeError("require_complete_queue_needs_both_queue_and_summary")
    if solve_summary_path is not None:
        assert_not_test_path(solve_summary_path)
        s_obj = json.loads(solve_summary_path.read_text(encoding="utf-8"))
        expected_batch_id = str(s_obj.get("solve_batch_id") or "").strip()
        if require_complete_queue and not expected_batch_id:
            raise RuntimeError("solve_summary_missing_solve_batch_id")
        if require_complete_queue and s_obj.get("complete_reconciled") is not True:
            raise RuntimeError("solve_summary_not_complete_reconciled")

    q_keys: Optional[Set[str]] = None
    if queue_path is not None:
        assert_not_test_path(queue_path)
        q_keys = {str(t.get("task_key") or "").strip() for t in read_jsonl(queue_path) if str(t.get("task_key") or "").strip()}

    latest_by_key: Dict[str, Dict[str, Any]] = {}
    ignored_out_of_queue_rows = 0
    for r in read_jsonl(solved_jsonl):
        tk = str(r.get("task_key") or "").strip()
        if not tk:
            continue
        if q_keys is not None and tk not in q_keys:
            ignored_out_of_queue_rows += 1
            continue
        latest_by_key[tk] = r

    # Validate batch_id and status<->verified consistency strictly on FINAL (latest) row per key (Inbox #24 & #27!)
    if expected_batch_id:
        for tk, r in latest_by_key.items():
            row_bid = str(r.get("solve_batch_id") or "").strip()
            if require_complete_queue and not row_bid:
                raise RuntimeError(f"solved_row_missing_batch_id:{tk}")
            if row_bid and row_bid != expected_batch_id:
                raise RuntimeError(f"solved_batch_id_mismatch:{row_bid}!={expected_batch_id}")
    for tk, r in latest_by_key.items():
        if (r.get("verified") is True) != (str(r.get("status") or "") == "verified"):
            raise RuntimeError(f"solved_verified_status_mismatch:{tk}")

    missing_queue_keys = 0
    if q_keys is not None:
        missing_queue_keys = len(q_keys - set(latest_by_key))
        if require_complete_queue and missing_queue_keys > 0:
            raise RuntimeError(f"solved_missing_queue_keys:{missing_queue_keys}")

    tech_err_in_latest = sum(1 for r in latest_by_key.values() if str(r.get("status") or "") in ("solver_failed", "verifier_error"))
    parse_empty_in_latest = sum(1 for r in latest_by_key.values() if str(r.get("status") or "") == "parse_empty")

    sol_map: Dict[str, str] = {}
    for tk, r in latest_by_key.items():
        sol = str(r.get("solution") or "").strip()
        if r.get("verified") is True and sol:
            sol_map[tk] = sol

    rows = read_jsonl(in_jsonl)
    attached_ex_rows = 0
    attached_hw_rows = 0
    unique_ex_keys_attached: Set[str] = set()
    unique_hw_keys_attached: Set[str] = set()
    missing_ex_keys_in_base: Set[str] = set()
    missing_hw_keys_in_base: Set[str] = set()
    for r in rows:
        ek = str(r.get("example_solution_key") or "").strip()
        if not str(r.get("example_solution") or "").strip() and ek:
            if ek in sol_map:
                r["example_solution"] = sol_map[ek]
                attached_ex_rows += 1
                unique_ex_keys_attached.add(ek)
            elif ek not in latest_by_key:
                missing_ex_keys_in_base.add(ek)
        hk = str(r.get("homework_solution_key") or "").strip()
        if not str(r.get("homework_solution") or "").strip() and hk:
            if hk in sol_map:
                r["homework_solution"] = sol_map[hk]
                attached_hw_rows += 1
                unique_hw_keys_attached.add(hk)
            elif hk not in latest_by_key:
                missing_hw_keys_in_base.add(hk)

    if require_complete_queue and (missing_ex_keys_in_base or missing_hw_keys_in_base):
        raise RuntimeError(f"base_keys_missing_from_solved:ex={len(missing_ex_keys_in_base)},hw={len(missing_hw_keys_in_base)}")

    written = write_jsonl_0600(out_jsonl, rows, allow_overwrite=allow_overwrite)
    summary = {
        "status": "T092_ATTACH_SOL_OK",
        "rc": 0,
        "calls": 0,
        "failures": 0,
        "rows_written": written,
        "attached_example_sol_rows": attached_ex_rows,
        "attached_example_sol_unique_keys": len(unique_ex_keys_attached),
        "attached_homework_sol_rows": attached_hw_rows,
        "attached_homework_sol_unique_keys": len(unique_hw_keys_attached),
        "missing_queue_keys": missing_queue_keys,
        "ignored_out_of_queue_rows": ignored_out_of_queue_rows,
        "tech_errors_in_latest": tech_err_in_latest,
        "parse_empty_in_latest": parse_empty_in_latest,
        "missing_ex_keys_unseen": len(missing_ex_keys_in_base),
        "missing_hw_keys_unseen": len(missing_hw_keys_in_base),
        "ready_both_sol": sum(1 for r in rows if str(r.get("example_solution") or "").strip() and str(r.get("homework_solution") or "").strip()),
    }
    assert_no_text_leak_in_summary(summary)
    return summary


def render_table1_from_ledgers(
    *,
    calib_summary: Mapping[str, Any],
    dev_ledger_path: Path,
    train_ledger_path: Path,
    supp_train_ledger_path: Optional[Path] = None,
    t065_ref_sids: Optional[Set[str]] = None,
    train_records_paths: Optional[Sequence[Path]] = None,
    dev_records_paths: Optional[Sequence[Path]] = None,
    calib_rev0_summary: Optional[Mapping[str, Any]] = None,
    c_only_policy: bool = False,
    relaxed_mismatch_70: bool = False,
) -> str:
    """Recompute Section 6 Table 1 directly from per-item deduplicated ledgers (Inbox #15, #18, #19, #23).

    Plain Chinese only: no old experiment codenames, no problem IDs, no raw text.
    - Rejects C/D rows with missing/'na' dedup_status (ONLY 'kept' counts toward qualified!).
    - Refuses double-counting if two ledger files share the same run_batch_id (or overlapping (sid, vid)).
    - Optionally accepts `train_records_paths` / `dev_records_paths` to cross-dedup identical
      normalized homework text under different variant_ids.
    - If a single combined train ledger already contains both `self_generated` and
      `supplement_self_generated`, slices by origin without summing twice.
    """
    from t092_homework_screen.t092_core import normalize_t023_text

    def _fmt_cell(n: int) -> str:
        return f"{n}（题少，只看方向）" if 0 < n < 20 else str(n)

    def _load_norm_text_map(rec_paths: Optional[Sequence[Path]]) -> Dict[Tuple[str, str], str]:
        out: Dict[Tuple[str, str], str] = {}
        if not rec_paths:
            return out
        for rp in rec_paths:
            assert_not_test_path(rp)
            for rec in _read_extra_info_only(rp):
                if "variants" in rec and "homework" not in rec:
                    sid = str(rec.get("source_id") or "").strip()
                    for v in parse_variants_field(rec.get("variants")):
                        vid = str(v.get("variant_id") or "").strip()
                        if sid and vid and (sid, vid) not in out:
                            out[(sid, vid)] = normalize_t023_text(str(v.get("problem") or ""))
                else:
                    sid = str(rec.get("source_id") or "").strip()
                    vid = str(rec.get("variant_id") or "").strip()
                    if sid and vid and (sid, vid) not in out:
                        out[(sid, vid)] = normalize_t023_text(str(rec.get("homework") or ""))
        return out

    def _load_unique_ledger_rows(paths: Sequence[Path]) -> Tuple[List[Dict[str, Any]], int]:
        """Load ledger rows, refusing duplicate run_batch_id across distinct files and deduping (sid, vid)."""
        rows_out: List[Dict[str, Any]] = []
        seen_batches_by_file: Dict[str, Set[str]] = {}
        for lp in paths:
            assert_not_test_path(lp)
            resolved = str(lp.resolve())
            if resolved in seen_batches_by_file:
                raise ValueError(f"duplicate_ledger_path_passed:{lp}")
            b_ids: Set[str] = set()
            for row in read_jsonl(lp):
                bid = str(row.get("run_batch_id") or "").strip()
                if not bid:
                    raise ValueError(f"ledger_row_missing_run_batch_id:{lp}")
                b_ids.add(bid)
                rows_out.append(dict(row))
            if len(b_ids) > 1:
                raise ValueError(f"mixed_batch_ids_in_single_ledger:{lp}:{sorted(b_ids)}")
            for other_p, other_bids in seen_batches_by_file.items():
                if b_ids & other_bids:
                    raise ValueError(f"overlapping_ledger_run_batch_id:{lp}<->{other_p}")
            seen_batches_by_file[resolved] = b_ids
        return rows_out, len(paths)

    def _agg_rows(
        rows_in: Sequence[Mapping[str, Any]],
        *,
        is_train: bool,
        origin_filter: Optional[str] = None,
        norm_text_map: Optional[Mapping[Tuple[str, str], str]] = None,
    ) -> Dict[str, Any]:
        c: Counter = Counter()
        dup_dropped = 0
        kept_by_sid: Dict[str, int] = {}
        seen_cd_vid: Set[Tuple[str, str]] = set()
        seen_cd_norm: Dict[str, Set[str]] = {}
        seen_non_cd_vid: Set[Tuple[str, str]] = set()
        nt_map = norm_text_map or {}
        for row in rows_in:
            if origin_filter is not None and str(row.get("origin") or "") != origin_filter:
                continue
            sid = str(row.get("source_id") or "").strip()
            vid = str(row.get("variant_id") or "").strip()
            out = str(row.get("outcome") or "")
            ds = str(row.get("dedup_status") or "").strip()
            if ds == "duplicate_dropped":
                dup_dropped += 1
                continue
            if out == "D" and c_only_policy:
                if ds not in ("excluded_d_c_only_policy", "duplicate_dropped"):
                    raise ValueError(f"table1_c_only_unexpected_d_dedup_status:{sid}|{vid}|{ds}")
                c[out] += 1
                continue
            if out in ("C", "D"):
                if ds != "kept":
                    raise ValueError(f"table1_cd_row_requires_kept_dedup_status:{sid}|{vid}|{ds}")
                if not sid or not vid:
                    raise ValueError("table1_cd_row_missing_id")
                if (sid, vid) in seen_cd_vid:
                    dup_dropped += 1
                    continue
                norm_hw = nt_map.get((sid, vid), "")
                if norm_hw:
                    bucket = seen_cd_norm.setdefault(sid, set())
                    if norm_hw in bucket:
                        dup_dropped += 1
                        continue
                    bucket.add(norm_hw)
                seen_cd_vid.add((sid, vid))
                c[out] += 1
                kept_by_sid[sid] = kept_by_sid.get(sid, 0) + 1
            else:
                if sid and vid and (sid, vid) in seen_non_cd_vid:
                    dup_dropped += 1
                    continue
                if sid and vid:
                    seen_non_cd_vid.add((sid, vid))
                c[out] += 1
        min_k = 2 if is_train else 1
        qual = [sid for sid, cnt in kept_by_sid.items() if cnt >= min_k]
        t065_inter = sum(1 for sid in qual if sid in t065_ref_sids) if (is_train and t065_ref_sids is not None) else None
        return {"counts": c, "dup_dropped": dup_dropped, "qual": len(qual), "t065_inter": t065_inter, "kept_by_sid": kept_by_sid}

    def _fmt_row(name: str, agg: Mapping[str, Any], *, is_train: bool) -> str:
        c = agg["counts"]
        pre = int(c.get("prefilter_dropped", 0))
        a_tot = int(c.get("A", 0)) + pre
        b = int(c.get("B", 0))
        cc = int(c.get("C", 0))
        d = int(c.get("D", 0))
        e = int(c.get("E", 0))
        other = (
            int(c.get("missing_sol_dropped", 0))
            + int(c.get("answer_only_dropped", 0))
            + int(c.get("no_majority", 0))
            + int(c.get("failed", 0))
        )
        excl = (
            int(c.get("excluded_paper_transfer", 0))
            + int(c.get("excluded_unverified_origin", 0))
            + int(c.get("excluded_overlap_sids", 0))
        )
        rem = int(agg["qual"])
        if is_train:
            extra = f"（和已有解答重合：{agg['t065_inter']} 题）" if agg["t065_inter"] is not None else ""
            rem_label = f"够两道：{rem} 题{extra}"
        else:
            rem_label = f"够一道：{rem} 题"
        if rem < 20:
            rem_label += "（题少，只看方向）"
        return (
            f"| {name} | {_fmt_cell(a_tot)}（其中规则直接筛掉 {pre}） "
            f"| {_fmt_cell(b)} | {_fmt_cell(cc)} | {_fmt_cell(d)} | {_fmt_cell(e)} "
            f"| {other} | {excl} | {int(agg['dup_dropped'])} | {rem_label} |"
        )

    dev_nt = _load_norm_text_map(dev_records_paths)
    tr_nt = _load_norm_text_map(train_records_paths)
    dev_rows, _ = _load_unique_ledger_rows([dev_ledger_path])
    train_paths = [train_ledger_path]
    if supp_train_ledger_path is not None and supp_train_ledger_path.exists():
        train_paths.append(supp_train_ledger_path)
    all_tr_rows, _ = _load_unique_ledger_rows(train_paths)

    dev_agg = _agg_rows(dev_rows, is_train=False, norm_text_map=dev_nt)
    tr_orig_agg = _agg_rows(all_tr_rows, is_train=True, origin_filter="self_generated", norm_text_map=tr_nt)
    rows = [
        _fmt_row("开发集自建作业（原池，进入筛查 94 道）", dev_agg, is_train=False),
        _fmt_row("训练集自建作业（原池）", tr_orig_agg, is_train=True),
    ]
    has_supp = any(str(r.get("origin") or "") == "supplement_self_generated" for r in all_tr_rows)
    if has_supp:
        tr_supp_agg = _agg_rows(all_tr_rows, is_train=True, origin_filter="supplement_self_generated", norm_text_map=tr_nt)
        tr_comb_agg = _agg_rows(all_tr_rows, is_train=True, norm_text_map=tr_nt)
        rows.append(_fmt_row("训练集补出新作业", tr_supp_agg, is_train=True))
        rows.append(_fmt_row("训练集去重后合计", tr_comb_agg, is_train=True))

    denom = int(calib_summary.get("calib_denom", 94))
    auth_ab = int(calib_summary.get("author_ab", 0))
    mis_e = int(calib_summary.get("mismatch_e", 0))
    mis_c = int(calib_summary.get("mismatch_c", (calib_summary.get("mismatch_dist") or {}).get("C", 0)))
    cal_pass = "通过" if calib_summary.get("calib_passed") else "未通过"
    branch_note = (
        f"- 判决分支：**只收“步骤变”（C），全部淘汰“换方法”（D）**（原论文组 {auth_ab}/{denom} ≥ 85，错配未达线，因此只收关键步骤变的作业；原双 85 结果仍记未通过）。"
        if c_only_policy
        else (
            f"- 判决分支：**错配线原定 85，首轮出数后由主人放松到 70**（原论文组 {auth_ab}/{denom} ≥ 85，错配 {mis_e}/{denom} ≥ 70；原双 85 结果仍记未通过；按原方案保留“步骤变”C 与“换方法”D，两者分列）。"
            if relaxed_mismatch_70
            else f"- 判决分支：**原双线通过，保留“步骤变”（C）与“换方法”（D）**。"
        )
    )
    rev0_line = ""
    if calib_rev0_summary is not None:
        r0_ab = int(calib_rev0_summary.get("author_ab", 0))
        r0_e = int(calib_rev0_summary.get("mismatch_e", 0))
        r0_ad = json.dumps(calib_rev0_summary.get("author_dist") or {}, ensure_ascii=False, sort_keys=True)
        r0_md = json.dumps(calib_rev0_summary.get("mismatch_dist") or {}, ensure_ascii=False, sort_keys=True)
        rev0_line = f"- 首轮校准（`v0`，原提示词）：原论文 **{r0_ab} / {denom}**（{r0_ad}）；错配 **{r0_e} / {denom}**（{r0_md}）。"

    lines = [
        "### 表 1　筛作业（裁判准不准，作业够不够）",
        "",
        *([rev0_line] if rev0_line else []),
        f"- 裁判校准（当前轮，双线结果：**{cal_pass}**）：原论文作业（应判“换数字”或“小改”）判对 **{auth_ab} / {denom}** 对；错配题（应判“不相关”）判对 **{mis_e} / {denom}** 对；达标线各 85 / 94 对。",
        branch_note,
        "",
        "| 范围 | 换数字（道） | 小改（道） | 步骤变（道） | 换方法（道） | 不相关（道） | 缺解/无多数/失败（道） | 原论文或排除（道） | 去重丢掉（道） | 最后合格剩几题 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *rows,
        "",
        "> 说明：每格均由逐条去重台账直接重算（跨表按题号、作业号与规范化正文去重，拒绝空或 na 去重状态及重复批号）；数量小于 20 的标“题少，只看方向”。开发集此前粗口径剩余 96 道含 94 道自建作业与 2 道原论文作业，本表严格按 94 道自建作业入筛。首批仅筛已有核对解答的 288 道训练题；其余 1,101 道正式训练题单列为后备未筛。补出新作业未重新测难度（单标 unmeasured，原题旧难度仅作来源留档）。明细与台账仅留服务器本机。",
    ]
    return "\n".join(lines) + "\n"


def build_priority_slice_288(
    *,
    prep_dir: Path,
    t065_ref_path: Path,
    out_dir: Path,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """Slice ready base records & solve queue to the Inbox #22 priority subset:
    94 dev author pairs + 94 dev self hw + ONLY the 288 verified train problems (0 train_ex solves!).
    Also writes `supp_hw_targets_288.jsonl` for Qwen3.6-27B new C/D homework generation.
    """
    for p in (prep_dir, t065_ref_path, out_dir):
        assert_not_test_path(p)
    verified_sids: Set[str] = set()
    for r in read_jsonl(t065_ref_path):
        sid = str(r.get("source_id") or r.get("problem_id") or "").strip()
        if not sid or r.get("verified") is not True:
            continue
        payload = r.get("_solution_payload") if isinstance(r.get("_solution_payload"), Mapping) else {}
        sol = str(r.get("ref_solution") or payload.get("ground_truth_solution") or r.get("selected_solution") or r.get("solution") or "").strip()
        ans = r.get("source_answer") or r.get("answer")
        if sol and not is_answer_only_solution(sol, ans):
            verified_sids.add(sid)

    dev94_ids: Set[str] = {str(r.get("source_id") or "").strip() for r in read_jsonl(prep_dir / "dev94_ids.jsonl")}
    dev94_ids.discard("")

    train_base = read_jsonl(prep_dir / "train_records_base.jsonl")
    train_288 = [r for r in train_base if str(r.get("source_id") or "").strip() in verified_sids]

    needed_keys: Set[str] = set()
    for r in read_jsonl(prep_dir / "dev_author_94_base.jsonl"):
        for kf in ("homework_solution_key", "example_solution_key"):
            kv = str(r.get(kf) or "").strip()
            if kv:
                needed_keys.add(kv)
    for r in read_jsonl(prep_dir / "dev_records_base.jsonl"):
        for kf in ("homework_solution_key", "example_solution_key"):
            kv = str(r.get(kf) or "").strip()
            if kv:
                needed_keys.add(kv)
    for r in train_288:
        for kf in ("homework_solution_key", "example_solution_key"):
            kv = str(r.get(kf) or "").strip()
            if kv:
                needed_keys.add(kv)

    full_queue = read_jsonl(prep_dir / "solve_queue.jsonl")
    prio_queue = [t for t in full_queue if str(t.get("task_key") or "").strip() in needed_keys]
    # Order: dev_author_hw first -> dev_self_hw -> train_self_hw (Inbox #22!)
    _order = {"dev_author_hw": 0, "dev_self_hw": 1, "train_self_hw": 2, "train_ex": 3}
    prio_queue.sort(key=lambda t: (_order.get(str(t.get("kind") or ""), 9), str(t.get("task_key") or "")))

    # Build supplement homework generation targets for the verified train problems (self_generated only, excluding dev94)
    targets_by_sid: Dict[str, Dict[str, Any]] = {}
    for r in train_288:
        sid = str(r.get("source_id") or "").strip()
        if not sid or sid in dev94_ids:
            continue
        if str(r.get("origin") or "") != "self_generated":
            continue
        if sid not in targets_by_sid and str(r.get("example") or "").strip() and str(r.get("example_solution") or "").strip() and str(r.get("example_answer") or "").strip():
            targets_by_sid[sid] = {
                "source_id": sid,
                "example": str(r["example"]),
                "example_solution": str(r["example_solution"]),
                "example_answer": str(r["example_answer"]),
                "existing_homework": str(r.get("homework") or ""),
                "difficulty": str(r.get("difficulty") or "unknown"),
            }
    targets_288 = [targets_by_sid[s] for s in sorted(targets_by_sid)]

    write_jsonl_0600(out_dir / "train_records_288_base.jsonl", train_288, allow_overwrite=allow_overwrite)
    write_jsonl_0600(out_dir / "solve_queue_prio288.jsonl", prio_queue, allow_overwrite=allow_overwrite)
    write_jsonl_0600(out_dir / "supp_hw_targets_288.jsonl", targets_288, allow_overwrite=allow_overwrite)

    by_kind = Counter(str(t.get("kind") or "") for t in prio_queue)
    summary = {
        "status": "T092_PRIO288_OK",
        "rc": 0,
        "calls": 0,
        "failures": 0,
        "verified_t065_sids": len(verified_sids),
        "train_288_records": len(train_288),
        "train_288_self_records": len(targets_288),
        "prio_queue_total": len(prio_queue),
        "prio_queue_by_kind": {k: int(v) for k, v in sorted(by_kind.items())},
        "supp_hw_targets_288": len(targets_288),
    }
    assert_no_text_leak_in_summary(summary)
    write_json_0600(out_dir / "prio288_summary.json", summary, allow_overwrite=allow_overwrite)
    return summary


def render_table1_markdown(
    *,
    calib_summary: Mapping[str, Any],
    dev_summary: Mapping[str, Any],
    train_summary: Mapping[str, Any],
    calib_rev0_summary: Optional[Mapping[str, Any]] = None,
    c_only_policy: bool = False,
    relaxed_mismatch_70: bool = False,
) -> str:
    """Render Section 6 Table 1 in plain Chinese (no old codenames, no problem IDs, `<20` flagged)."""
    def _fmt_cell(n: int) -> str:
        return f"{n}（题少，只看方向）" if 0 < n < 20 else str(n)

    def _split_row(name: str, s: Mapping[str, Any]) -> str:
        o = s.get("outcomes") or {}
        a_tot = int(o.get("A", 0)) + int(o.get("prefilter_dropped", 0))
        b = int(o.get("B", 0))
        c = int(o.get("C", 0))
        d = int(o.get("D", 0))
        e = int(o.get("E", 0))
        drop_other = (
            int(o.get("missing_sol_dropped", 0))
            + int(o.get("answer_only_dropped", 0))
            + int(o.get("no_majority", 0))
            + int(o.get("failed", 0))
        )
        excl = (
            int(o.get("excluded_paper_transfer", 0))
            + int(o.get("excluded_unverified_origin", 0))
            + int(o.get("excluded_overlap_sids", 0))
        )
        alloc = s.get("allocation") or {}
        if "qualified_ge2_problems" in alloc:
            rem = int(alloc.get("qualified_ge2_problems", 0))
            rem_label = f"够两道：{rem} 题（和已有解答重合：{int(alloc.get('qualified_ge2_t065_intersection', 0))} 题）"
        else:
            rem = int(alloc.get("qualified_ge1_problems", 0))
            rem_label = f"够一道：{rem} 题"
        if rem < 20:
            rem_label += "（题少，只看方向）"
        return (
            f"| {name} | {_fmt_cell(a_tot)}（其中规则直接筛掉 {int(o.get('prefilter_dropped', 0))}） "
            f"| {_fmt_cell(b)} | {_fmt_cell(c)} | {_fmt_cell(d)} | {_fmt_cell(e)} "
            f"| {drop_other} | {excl} | {int(s.get('duplicate_kept_deduped', 0))} | {rem_label} |"
        )

    denom = int(calib_summary.get("calib_denom", 94))
    auth_ab = int(calib_summary.get("author_ab", 0))
    mis_e = int(calib_summary.get("mismatch_e", 0))
    mis_c = int(calib_summary.get("mismatch_c", (calib_summary.get("mismatch_dist") or {}).get("C", 0)))
    cal_pass = "通过" if calib_summary.get("calib_passed") else "未通过"
    branch_note = (
        f"- 判决分支：**只收“步骤变”（C），全部淘汰“换方法”（D）**（原论文组 {auth_ab}/{denom} ≥ 85，错配未达线，因此只收关键步骤变的作业；原双 85 结果仍记未通过）。"
        if c_only_policy
        else (
            f"- 判决分支：**错配线原定 85，首轮出数后由主人放松到 70**（原论文组 {auth_ab}/{denom} ≥ 85，错配 {mis_e}/{denom} ≥ 70；原双 85 结果仍记未通过；按原方案保留“步骤变”C 与“换方法”D，两者分列）。"
            if relaxed_mismatch_70
            else f"- 判决分支：**原双线通过，保留“步骤变”（C）与“换方法”（D）**。"
        )
    )
    rev0_line = ""
    if calib_rev0_summary is not None:
        r0_ab = int(calib_rev0_summary.get("author_ab", 0))
        r0_e = int(calib_rev0_summary.get("mismatch_e", 0))
        r0_ad = json.dumps(calib_rev0_summary.get("author_dist") or {}, ensure_ascii=False, sort_keys=True)
        r0_md = json.dumps(calib_rev0_summary.get("mismatch_dist") or {}, ensure_ascii=False, sort_keys=True)
        rev0_line = f"- 首轮校准（`v0`，原提示词）：原论文 **{r0_ab} / {denom}**（{r0_ad}）；错配 **{r0_e} / {denom}**（{r0_md}）。"

    lines = [
        "### 表 1　筛作业（裁判准不准，作业够不够）",
        "",
        *([rev0_line] if rev0_line else []),
        f"- 裁判校准（当前轮，双线结果：**{cal_pass}**）：原论文作业（应判“换数字”或“小改”）判对 **{auth_ab} / {denom}** 对；错配题（应判“不相关”）判对 **{mis_e} / {denom}** 对；达标线各 85 / 94 对。",
        branch_note,
        "",
        "| 范围 | 换数字（道） | 小改（道） | 步骤变（道） | 换方法（道） | 不相关（道） | 缺解/无多数/失败（道） | 原论文或排除（道） | 去重丢掉（道） | 最后合格剩几题 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        _split_row("开发集自建作业", dev_summary),
        _split_row("训练集自建作业", train_summary),
        "",
        "> 说明：每格写数量，小于 20 的标“题少，只看方向”。明细与逐条去重台账仅留在服务器本机。",
    ]
    return "\n".join(lines) + "\n"
