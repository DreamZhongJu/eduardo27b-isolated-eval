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
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from t092_homework_screen.t092_client import VLLMChatClient, default_answer_equiv, supplement_solve_one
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


def run_batch_solve(
    *,
    queue_path: Path,
    out_path: Path,
    summary_path: Path,
    solver_fn: Callable[[str], str],
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    concurrency: int = 32,
    max_wall_seconds: int = 10800,
    resume: bool = False,
) -> Dict[str, Any]:
    """Solve queued problems concurrently, verify against known answer, reject answer-only."""
    assert_not_test_path(queue_path)
    assert_not_test_path(out_path)
    assert_not_test_path(summary_path)
    checker = verify_fn or (lambda s, g: default_answer_equiv(s, g, require_math_verify=True))

    queue = read_jsonl(queue_path)
    done: Dict[str, Dict[str, Any]] = {}
    if out_path.exists():
        if not resume:
            raise FileExistsError(f"solve_out_exists_without_resume:{out_path}")
        for r in read_jsonl(out_path):
            tk = str(r.get("task_key") or "")
            if tk:
                done[tk] = r

    pending = [t for t in queue if str(t.get("task_key") or "") not in done]
    t_start = time.monotonic()
    lock = threading.Lock()
    partial = False

    def _one(task: Mapping[str, Any]) -> Dict[str, Any]:
        sr = supplement_solve_one(
            problem_text=str(task["problem"]),
            known_answer=str(task["answer"]),
            solver_fn=solver_fn,
            verify_fn=checker,
        )
        row = {
            "task_key": str(task["task_key"]),
            "kind": str(task.get("kind") or ""),
            "status": str(sr["status"]),
            "verified": bool(sr["status"] == "verified"),
            "solution": str(sr.get("solution") or ""),
            "calls": int(sr["calls"]),
            "tech_failures": int(sr["tech_failures"]),
        }
        with lock:
            append_jsonl_0600(out_path, row)
        return row

    workers = max(1, int(concurrency))
    wave_size = workers * 2
    all_rows = list(done.values())
    for start in range(0, len(pending), wave_size):
        if (time.monotonic() - t_start) > max_wall_seconds:
            partial = True
            break
        wave = pending[start : start + wave_size]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_one, t) for t in wave]
            for f in as_completed(futs):
                all_rows.append(f.result())

    by_status = Counter(str(r.get("status") or "") for r in all_rows)
    by_kind_ver: Counter = Counter()
    by_kind_tot: Counter = Counter()
    for r in all_rows:
        kd = str(r.get("kind") or "")
        by_kind_tot[kd] += 1
        if r.get("verified") is True:
            by_kind_ver[kd] += 1
    total_calls = sum(int(r.get("calls") or 0) for r in all_rows)
    total_failures = sum(int(r.get("tech_failures") or 0) for r in all_rows)

    summary = {
        "status": "T092_BATCH_SOLVE_PARTIAL" if partial else "T092_BATCH_SOLVE_OK",
        "rc": 2 if partial else 0,
        "calls": total_calls,
        "failures": total_failures,
        "queue_total": len(queue),
        "processed": len(all_rows),
        "verified_total": int(by_status.get("verified", 0)),
        "by_status": {k: int(v) for k, v in sorted(by_status.items())},
        "verified_by_kind": {k: f"{by_kind_ver[k]}/{by_kind_tot[k]}" for k in sorted(by_kind_tot)},
    }
    assert_no_text_leak_in_summary(summary)
    write_json_0600(summary_path, summary, allow_overwrite=True if resume else False)
    return summary


def attach_solved_solutions(
    *,
    in_jsonl: Path,
    solved_jsonl: Path,
    out_jsonl: Path,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """Attach verified solutions from `solved_jsonl` into base pairs/records JSONL."""
    assert_not_test_path(in_jsonl)
    assert_not_test_path(solved_jsonl)
    assert_not_test_path(out_jsonl)

    sol_map: Dict[str, str] = {}
    for r in read_jsonl(solved_jsonl):
        tk = str(r.get("task_key") or "").strip()
        sol = str(r.get("solution") or "").strip()
        if tk and r.get("verified") is True and sol:
            sol_map[tk] = sol

    rows = read_jsonl(in_jsonl)
    attached_ex = 0
    attached_hw = 0
    for r in rows:
        ek = str(r.get("example_solution_key") or "").strip()
        if not str(r.get("example_solution") or "").strip() and ek and ek in sol_map:
            r["example_solution"] = sol_map[ek]
            attached_ex += 1
        hk = str(r.get("homework_solution_key") or "").strip()
        if not str(r.get("homework_solution") or "").strip() and hk and hk in sol_map:
            r["homework_solution"] = sol_map[hk]
            attached_hw += 1

    written = write_jsonl_0600(out_jsonl, rows, allow_overwrite=allow_overwrite)
    summary = {
        "status": "T092_ATTACH_SOL_OK",
        "rc": 0,
        "calls": 0,
        "failures": 0,
        "rows_written": written,
        "attached_example_sol": attached_ex,
        "attached_homework_sol": attached_hw,
        "ready_both_sol": sum(1 for r in rows if str(r.get("example_solution") or "").strip() and str(r.get("homework_solution") or "").strip()),
    }
    assert_no_text_leak_in_summary(summary)
    return summary


def render_table1_markdown(
    *,
    calib_summary: Mapping[str, Any],
    dev_summary: Mapping[str, Any],
    train_summary: Mapping[str, Any],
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
    cal_pass = "通过" if calib_summary.get("calib_passed") else "未通过"

    lines = [
        "### 表 1　筛作业（裁判准不准，作业够不够）",
        "",
        f"- 裁判校准（结果：**{cal_pass}**）：原论文作业（应判“换数字”或“小改”）判对 **{auth_ab} / {denom}** 对；错配题（应判“不相关”）判对 **{mis_e} / {denom}** 对；达标线各 85 / 94 对。",
        "",
        "| 范围 | 换数字（道） | 小改（道） | 步骤变（道） | 换方法（道） | 不相关（道） | 缺解/无多数/失败（道） | 原论文或排除（道） | 去重丢掉（道） | 最后合格剩几题 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        _split_row("开发集自建作业", dev_summary),
        _split_row("训练集自建作业", train_summary),
        "",
        "> 说明：每格写数量，小于 20 的标“题少，只看方向”。明细与逐条去重台账仅留在服务器本机。",
    ]
    return "\n".join(lines) + "\n"
