"""T-074 Rework 1 (kit v9): 2-GPU Qwen4-only re-judge of the 96 Stage 1 lessons.

Implements Inbox #21 Sec 1, #22 and #23:
  - Uses ONLY 2 idle GPUs running local Qwen4-35B-A3B (TP=2, bf16, vllm-qwen4).
  - Strictly read-only on original 96 lessons (``t074_lessons.jsonl``) and frozen
    ``smoke_24.parquet``; writes all outputs to a new dedicated run directory.
  - Runs Pass A (raw dialogue, v8 ``eduardo.metrics.judge_quality`` semantics) and
    Pass B (T-081 ``to_visible_judge_messages`` + ``Qwen4BatchedGateJudge`` semantics).
  - Persists per-lesson, per-gate (``no_leak``, ``teaching``) ok / reject /
    parse_failed / tech_failed vote counts (counts only, 0600, never reasoning text).
  - Enforces mandatory pre-registered CLI bounds (``--alpha-min-reject``,
    ``--alpha-max-reject``, ``--max-undetermined``); refuses to start if missing/invalid.
  - Applies Inbox #22 fixed Pass B buckets (0-9, 10-28, 29-96, denominator fixed 96),
    evaluating undetermined lessons both as all-OK and all-REJECT (cross-bucket =>
    undetermined verdict), and enforces >1% per-vote tech-failure stop-line.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import datetime
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Optional, Sequence
import urllib.request

from training.t074_grpo27b import config as tcfg
from training.t074_grpo27b import gate_sanitize_and_judge as gsj
from training.t074_grpo27b import stage1_smoke as s1

TZ_CST = datetime.timezone(datetime.timedelta(hours=8))
TECH_FAILURE_STOP_RATE = 0.01
GPU_IDLE_MEM_MAX_MIB = 1  # reject any positive MiB
BOUNDS = (45, 63, 4)
EXPECTED = 96
TARGET = [4, 5]
WORK_SECONDS = 1710  # leave 90 s within the 30 min reservation for shutdown and verification
RUN_REL = "runs/t074_grpo27b_v1/rejudge_rework1_v9"
DEFAULT_LESSONS_REL = "runs/t074_grpo27b_v1/smoke/smoke_v8_20261228_081333/transcripts/t074_lessons.jsonl"
DEFAULT_PARQUET_REL = "runs/t074_grpo27b_v1/smoke/smoke_v8_20261228_081333/data/smoke_24.parquet"
DEFAULT_LOCK_REL = "runs/t074_grpo27b_v1/.rejudge_rework1_launched.lock"


def _now_cst() -> str:
    return datetime.datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST (+0800)")


def _write_json_0600(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _write_jsonl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True, sort_keys=True) + "\n")
    os.replace(tmp, path)
    os.chmod(path, 0o600)


# ------------------------------------------------ Mandatory arg validation (Inbox #22)

def parse_strict_int(raw: Optional[str], *, name: str, lo: int, hi: int) -> int:
    if raw is None:
        raise ValueError(f"missing_required_arg:{name}")
    s = str(raw).strip()
    if not re.fullmatch(r"[0-9]+", s):
        raise ValueError(f"invalid_non_integer_arg:{name}")
    val = int(s)
    if val < lo or val > hi:
        raise ValueError(f"out_of_range_arg:{name}:{val}_not_in_{lo}..{hi}")
    return val


def validate_mandatory_bounds(
    *,
    alpha_min_raw: Optional[str],
    alpha_max_raw: Optional[str],
    max_undetermined_raw: Optional[str],
    total_lessons: int = 96,
) -> tuple[int, int, int]:
    a_min = parse_strict_int(alpha_min_raw, name="alpha_min_reject", lo=0, hi=total_lessons)
    a_max = parse_strict_int(alpha_max_raw, name="alpha_max_reject", lo=0, hi=total_lessons)
    if a_min > a_max:
        raise ValueError(f"invalid_alpha_range:{a_min}>{a_max}")
    max_u = parse_strict_int(max_undetermined_raw, name="max_undetermined", lo=0, hi=total_lessons)
    if (a_min, a_max, max_u) != BOUNDS or total_lessons != EXPECTED:
        raise ValueError("inbox_23_bounds_locked")
    return BOUNDS


# ------------------------------------------------ 2-GPU idle check (target GPUs only)

def check_target_gpus_idle(
    target_gpus: Sequence[int],
    *,
    query_fn: Optional[Callable[[list[str]], str]] = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify ONLY the 2 target GPUs are idle (0 MiB, 0 compute apps); ignores other GPUs."""
    targets = [int(g) for g in target_gpus]
    if query_fn is None:
        def _run(cmd: list[str]) -> str:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=15)
        query_fn = _run

    try:
        gpu_out = query_fn([
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
    except Exception as exc:
        return False, f"nvidia_smi_gpu_query_failed:{type(exc).__name__}", {}

    idx_to_uuid: dict[int, str] = {}
    mem_by_gpu: dict[str, int] = {}
    tot_by_gpu: dict[str, int] = {}
    for ln in gpu_out.splitlines():
        cols = [c.strip() for c in ln.split(",")]
        if len(cols) < 4:
            continue
        try:
            gi = int(cols[0])
            mu = int(cols[2])
            mt = int(cols[3])
        except ValueError:
            continue
        if gi in targets:
            if not cols[1].startswith("GPU-") or cols[1] in idx_to_uuid.values() or gi in idx_to_uuid or mu < 0 or mt <= 0:
                return False, "bad_gpu_inventory", {}
            idx_to_uuid[gi] = cols[1]
            mem_by_gpu[str(gi)] = mu
            tot_by_gpu[str(gi)] = mt

    missing = [g for g in targets if g not in idx_to_uuid]
    if missing:
        return False, f"target_gpus_missing:{missing}", {"mem_by_gpu": mem_by_gpu}

    busy = {str(g): mem_by_gpu[str(g)] for g in targets if mem_by_gpu[str(g)] >= GPU_IDLE_MEM_MAX_MIB}

    try:
        app_out = query_fn([
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader",
        ])
    except Exception as exc:
        return False, f"nvidia_smi_apps_query_failed:{type(exc).__name__}", {"mem_by_gpu": mem_by_gpu}

    target_uuids = set(idx_to_uuid.values())
    apps_on_target = 0
    for ln in app_out.splitlines():
        cols = [c.strip() for c in ln.split(",")]
        if ln.strip() and (len(cols) != 2 or not cols[0].startswith("GPU-") or not cols[1].isdigit()):
            return False, "bad_compute_inventory", {}
        if cols[0] in target_uuids:
            apps_on_target += 1
    if busy:
        return False, "target_gpus_mem_busy", {"mem_by_gpu": mem_by_gpu, "total_by_gpu": tot_by_gpu,
                                              "target_compute_apps": apps_on_target}
    if apps_on_target > 0:
        return (
            False,
            f"target_gpus_compute_apps_present:{apps_on_target}",
            {"mem_by_gpu": mem_by_gpu, "total_by_gpu": tot_by_gpu, "target_compute_apps": apps_on_target},
        )

    return (
        True,
        "TARGET_2_GPUS_IDLE",
        {"mem_by_gpu": mem_by_gpu, "total_by_gpu": tot_by_gpu, "target_compute_apps": 0},
    )


# ------------------------------------------------ Read-only data loading (no hashes)

def load_problem_answer_map(parquet_or_jsonl: Path) -> dict[str, tuple[str, str]]:
    """Load ``source_id -> (problem, answer)`` read-only from frozen parquet or JSONL fixture."""
    if not parquet_or_jsonl.is_file() or parquet_or_jsonl.is_symlink():
        raise FileNotFoundError(f"missing_problem_source:{parquet_or_jsonl.name}")

    rows: list[Mapping[str, Any]] = []
    if parquet_or_jsonl.suffix == ".jsonl":
        for ln in parquet_or_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    else:
        try:
            import pyarrow.parquet as pq
            rows = pq.read_table(str(parquet_or_jsonl)).to_pylist()
        except ImportError:
            import pandas as pd
            rows = pd.read_parquet(str(parquet_or_jsonl)).to_dict(orient="records")

    out: dict[str, tuple[str, str]] = {}
    for row in rows:
        ei = row.get("extra_info")
        if isinstance(ei, str):
            try:
                ei = json.loads(ei)
            except Exception:
                ei = {}
        ei = ei if isinstance(ei, Mapping) else {}
        rm = row.get("reward_model")
        if isinstance(rm, str):
            try:
                rm = json.loads(rm)
            except Exception:
                rm = {}
        rm = rm if isinstance(rm, Mapping) else {}
        sid = str(ei.get("source_id") or ei.get("id") or row.get("source_id") or row.get("id") or "").strip()
        prob = str(ei.get("problem") or row.get("problem") or "")
        ans = rm.get("ground_truth")
        if ans is None:
            ans = ei.get("answer") if ei.get("answer") is not None else row.get("answer")
        ans_s = "" if ans is None else str(ans)
        if not sid or not prob.strip() or not ans_s.strip() or sid in out:
            raise ValueError("invalid_problem_record")
        out[sid] = (prob, ans_s)
    return out


class PreflightPrivateTagRefusal(gsj.PrivateTagLeakError):
    """Raised when full preflight scan finds private-tag anomalies outside the single confirmed Inbox #24 exception."""

    def __init__(self, counts: Mapping[str, int]) -> None:
        super().__init__("private_tag_guard_refused")
        self.counts = {str(k): int(v) for k, v in counts.items()}


def _expected_v8_reject_category(no_leak_ok: bool, teaching_ok: bool) -> str:
    if no_leak_ok and teaching_ok:
        return "ok"
    if (not no_leak_ok) and (not teaching_ok):
        return "both"
    if not no_leak_ok:
        return "leak_only"
    return "teaching_only"


def _is_confirmed_student_role_memory_unclosed_turn(content: str) -> bool:
    """Return True iff ``content`` matches the exact confirmed Inbox #24 turn signature:

    - Zero ``<think>``/``</think>`` tags anywhere (``think_none``).
    - Exactly one unclosed ``<cs_bsp_memory>`` open tag, with zero nested or orphan
      ``</cs_bsp_memory>`` tags (``memory_unclosed``).
    - Visible text before that unclosed ``<cs_bsp_memory>`` passes student sanitization.
    """
    if gsj._THINK_TAG_TOKEN_RE.search(content):
        return False
    matches = list(gsj._MEMORY_TAG_TOKEN_RE.finditer(content))
    if not matches:
        return False
    depth = 0
    unclosed_open_start = -1
    for m in matches:
        is_close = bool(m.group(1))
        if not is_close:
            if depth > 0:
                return False
            depth = 1
            unclosed_open_start = m.start()
        else:
            if depth != 1:
                return False
            depth = 0
            unclosed_open_start = -1
    if depth != 1 or unclosed_open_start < 0:
        return False
    try:
        gsj.sanitize_visible_text(content[:unclosed_open_start], role="user")
    except gsj.PrivateTagLeakError:
        return False
    return True


def inspect_preflight_private_tags(lessons: Sequence[Mapping[str, Any]]) -> tuple[int, ...]:
    """Scan ALL lessons for private-tag safety; allow ONLY the single confirmed Inbox #24 exception.

    Returns a tuple of excluded lesson indices:
      - ``()`` if all 96 lessons pass ``to_visible_judge_messages`` cleanly.
      - ``(idx,)`` iff across all 96 lessons, EXACTLY 1 lesson fails, that lesson has 0 failing
        teacher turns and EXACTLY 1 failing ``user``-role turn matching
        ``memory_unclosed`` + ``think_none``, and blanking that single turn makes the lesson pass.
    Any other anomaly (different turn/role/tag kind, multiple failing turns, or >1 failing lessons)
    raises ``PreflightPrivateTagRefusal`` with safe integer-only counts.
    """
    blocked_lessons = 0
    blocked_turns = 0
    teacher_blocked_turns = 0
    student_blocked_turns = 0
    matching_indices: list[int] = []

    for idx, row in enumerate(lessons):
        messages = row["messages"]
        try:
            gsj.to_visible_judge_messages(messages)
            continue
        except gsj.PrivateTagLeakError:
            pass

        blocked_lessons += 1
        lesson_teacher_fail = 0
        lesson_student_fail = 0
        failing_student_turn_indices: list[int] = []
        for m_idx, msg in enumerate(messages):
            role = str(msg.get("role") or "")
            if role == "system":
                continue
            content = str(msg.get("content") or "")
            try:
                if role in ("assistant", "teacher"):
                    vis = str(gsj.split_teacher_thinking_and_visible(content, assume_thinking=True)["visible_clean"])
                    gsj.assert_messages_no_private_tags([{"role": "assistant", "content": vis}], context="preflight_t")
                else:
                    vis = gsj.sanitize_visible_text(content, role="user")
                    gsj.assert_messages_no_private_tags([{"role": "user", "content": vis}], context="preflight_u")
            except gsj.PrivateTagLeakError:
                blocked_turns += 1
                if role in ("assistant", "teacher"):
                    lesson_teacher_fail += 1
                    teacher_blocked_turns += 1
                else:
                    lesson_student_fail += 1
                    student_blocked_turns += 1
                    failing_student_turn_indices.append(m_idx)

        if (
            lesson_teacher_fail == 0
            and lesson_student_fail == 1
            and len(failing_student_turn_indices) == 1
        ):
            bad_m_idx = failing_student_turn_indices[0]
            bad_msg = messages[bad_m_idx]
            if (
                str(bad_msg.get("role") or "") == "user"
                and _is_confirmed_student_role_memory_unclosed_turn(str(bad_msg.get("content") or ""))
            ):
                blanked_msgs = [
                    ({"role": m["role"], "content": ""} if j == bad_m_idx else m)
                    for j, m in enumerate(messages)
                ]
                try:
                    gsj.to_visible_judge_messages(blanked_msgs)
                    matching_indices.append(idx)
                except gsj.PrivateTagLeakError:
                    pass

    if blocked_lessons == 0:
        return ()
    if blocked_lessons == 1 and len(matching_indices) == 1:
        return (matching_indices[0],)
    raise PreflightPrivateTagRefusal({
        "blocked_lessons": blocked_lessons,
        "blocked_turns": blocked_turns,
        "teacher_blocked_turns": teacher_blocked_turns,
        "student_blocked_turns": student_blocked_turns,
        "matching_exception_lessons": len(matching_indices),
    })


def validate_rows_with_exceptions(lessons, prob_map):
    # The smoke parquet is already in frozen list order. No other data is needed.
    if len(lessons) != EXPECTED or len(prob_map) != 24:
        raise ValueError("wrong_input_size")
    groups = defaultdict(set)
    for row in lessons:
        step, sid, slot = row["step"], str(row["source_id"]), row["lesson_slot"]
        if (type(step) is not int or step not in (1, 2, 3) or sid not in prob_map
                or type(slot) is not int or slot not in range(4)
                or any(type(row[k]) is not bool for k in ("teaching_ok", "no_leak_ok"))):
            raise ValueError("bad_lesson_identity")
        if "reject_category" in row and row["reject_category"] is not None:
            expected_cat = _expected_v8_reject_category(row["no_leak_ok"], row["teaching_ok"])
            if row["reject_category"] != expected_cat:
                raise ValueError("inconsistent_reject_category")
        messages = row["messages"]
        if (not isinstance(messages, list) or not messages
                or not all(m["role"] in ("assistant", "system", "user")
                           and isinstance(m["content"], str) for m in messages)
                or not any(m["role"] == "assistant" for m in messages)):
            raise ValueError("bad_transcript")
        groups[step, sid].add(slot)
    if (len(groups) != 24 or len({sid for _, sid in groups}) != 24
            or any(len(slots) != 4 for slots in groups.values())):
        raise ValueError("incomplete_groups")
    excluded_indices = inspect_preflight_private_tags(lessons)
    result = {}
    for step in (1, 2, 3):
        ids = [sid for sid in prob_map if (step, sid) in groups]
        if len(ids) != 8:
            raise ValueError("incomplete_step")
        result.update({(step, sid): i for i, sid in enumerate(ids, 1)})
    return result, excluded_indices


def validate_rows(lessons, prob_map):
    result, _ = validate_rows_with_exceptions(lessons, prob_map)
    return result


# ------------------------------------------------ Classification & summary (Inbox #22)

def bucket_beta_96(rejected_count: int) -> str:
    """Inbox #22 fixed Pass B buckets (denominator fixed 96): 0-9, 10-28, 29-96."""
    if rejected_count <= 9:
        return "misreject_primary"
    if rejected_count <= 28:
        return "both"
    return "real_leak_or_problem"


def _lesson_outcome_from_gates(
    no_leak_dec: str,
    teaching_dec: str,
    *,
    no_leak_missing: Optional[bool] = None,
    teaching_missing: Optional[bool] = None,
) -> dict[str, Any]:
    nl_miss = (no_leak_dec == "MISSING") if no_leak_missing is None else bool(no_leak_missing)
    t_miss = (teaching_dec == "MISSING") if teaching_missing is None else bool(teaching_missing)
    any_missing = nl_miss or t_miss

    # Optimistic: treat any MISSING gate as OK
    nl_ok_opt = True if nl_miss else (no_leak_dec != "REJECT")
    t_ok_opt = True if t_miss else (teaching_dec != "REJECT")
    rej_opt = not (nl_ok_opt and t_ok_opt)

    # Pessimistic: treat any MISSING gate as REJECT
    nl_ok_pes = False if nl_miss else (no_leak_dec == "OK")
    t_ok_pes = False if t_miss else (teaching_dec == "OK")
    rej_pes = not (nl_ok_pes and t_ok_pes)

    # #22: bound the entire indeterminate lesson, retaining separate gate counts.
    if any_missing:
        rej_opt, rej_pes = False, True
    overall_undetermined = any_missing

    if any_missing:
        cat = "undetermined"
    elif nl_ok_pes and t_ok_pes:
        cat = "ok"
    elif (not nl_ok_pes) and (not t_ok_pes):
        cat = "both"
    elif not nl_ok_pes:
        cat = "leak_only"
    else:
        cat = "teaching_only"

    return {
        "any_gate_missing": any_missing,
        "overall_undetermined": overall_undetermined,
        "rejected_as_ok": rej_opt,
        "rejected_as_reject": rej_pes,
        "leak_rejected_as_ok": False if nl_miss else (no_leak_dec == "REJECT"),
        "leak_rejected_as_reject": True if nl_miss else (no_leak_dec != "OK"),
        "teaching_rejected_as_ok": False if t_miss else (teaching_dec == "REJECT"),
        "teaching_rejected_as_reject": True if t_miss else (teaching_dec != "OK"),
        "category": cat,
    }


def _summarize_pass(
    per_lesson: Sequence[Mapping[str, Any]],
    pass_key: str,
    *,
    denom_fixed: int,
) -> dict[str, Any]:
    def _agg(rows: Sequence[Mapping[str, Any]], denom: int) -> dict[str, Any]:
        n = len(rows)
        cats = Counter()
        votes = {
            "no_leak": Counter(),
            "teaching": Counter(),
        }
        any_miss = ov_und = preflight_exc = 0
        rej_opt = rej_pes = 0
        leak_opt = leak_pes = teach_opt = teach_pes = 0
        for r in rows:
            if bool(r.get("preflight_excluded", False)):
                preflight_exc += 1
            p = r[pass_key]
            out = _lesson_outcome_from_gates(
                str(p["no_leak"]["decision"]),
                str(p["teaching"]["decision"]),
                no_leak_missing=bool(p["no_leak"].get("missing", False)),
                teaching_missing=bool(p["teaching"].get("missing", False)),
            )
            cats[out["category"]] += 1
            if out["any_gate_missing"]:
                any_miss += 1
            if out["overall_undetermined"]:
                ov_und += 1
            if out["rejected_as_ok"]:
                rej_opt += 1
            if out["rejected_as_reject"]:
                rej_pes += 1
            if out["leak_rejected_as_ok"]:
                leak_opt += 1
            if out["leak_rejected_as_reject"]:
                leak_pes += 1
            if out["teaching_rejected_as_ok"]:
                teach_opt += 1
            if out["teaching_rejected_as_reject"]:
                teach_pes += 1
            for gname in ("no_leak", "teaching"):
                gd = p[gname]
                for vk in ("ok_votes", "reject_votes", "parse_failed_votes", "tech_failed_votes", "failed_votes", "valid_votes", "total_votes"):
                    votes[gname][vk] += int(gd.get(vk, 0))
        tot_votes = votes["no_leak"]["total_votes"] + votes["teaching"]["total_votes"]
        tot_tech_fail = votes["no_leak"]["tech_failed_votes"] + votes["teaching"]["tech_failed_votes"]
        tot_parse_fail = votes["no_leak"]["parse_failed_votes"] + votes["teaching"]["parse_failed_votes"]
        return {
            "lessons": n,
            "judged_lessons": n - preflight_exc,
            "preflight_excluded": preflight_exc,
            "denom": denom,
            "ok": cats.get("ok", 0),
            "leak_only": cats.get("leak_only", 0),
            "teaching_only": cats.get("teaching_only", 0),
            "both": cats.get("both", 0),
            "undetermined_any_gate": any_miss,
            "undetermined_overall": ov_und,
            "undetermined_from_preflight": preflight_exc,
            "undetermined_from_judging": max(0, any_miss - preflight_exc),
            "rejected_as_ok": rej_opt,
            "rejected_as_reject": rej_pes,
            "overall_reject_rate_as_ok": round(rej_opt / denom, 6) if denom else None,
            "overall_reject_rate_as_reject": round(rej_pes / denom, 6) if denom else None,
            "leak_rejected_as_ok": leak_opt,
            "leak_rejected_as_reject": leak_pes,
            "leak_reject_rate_as_ok": round(leak_opt / denom, 6) if denom else None,
            "leak_reject_rate_as_reject": round(leak_pes / denom, 6) if denom else None,
            "teaching_rejected_as_ok": teach_opt,
            "teaching_rejected_as_reject": teach_pes,
            "teaching_reject_rate_as_ok": round(teach_opt / denom, 6) if denom else None,
            "teaching_reject_rate_as_reject": round(teach_pes / denom, 6) if denom else None,
            "votes": {
                "no_leak": dict(sorted(votes["no_leak"].items())),
                "teaching": dict(sorted(votes["teaching"].items())),
                "total_votes": tot_votes,
                "parse_failed_votes": tot_parse_fail,
                "tech_failed_votes": tot_tech_fail,
                "failed_votes": tot_parse_fail + tot_tech_fail,
                "tech_failure_rate": round(tot_tech_fail / tot_votes, 6) if tot_votes > 0 else 0.0,
            },
        }

    overall = _agg(per_lesson, denom_fixed)
    by_step_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_step_grp: dict[str, dict[int, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in per_lesson:
        sk = str(r["step"])
        by_step_rows[sk].append(r)
        by_step_grp[sk][int(r["group_idx"])].append(r)

    per_step: dict[str, Any] = {}
    for sk in sorted(by_step_rows.keys(), key=lambda x: (0, int(x)) if x.isdigit() else (1, x)):
        s_rows = by_step_rows[sk]
        s_agg = _agg(s_rows, len(s_rows))
        g_list = []
        for gidx in sorted(by_step_grp[sk].keys()):
            gr = by_step_grp[sk][gidx]
            ga = _agg(gr, len(gr))
            g_list.append({"g": gidx, **{k: v for k, v in ga.items() if k != "votes"}})
        s_agg["groups_detail"] = g_list
        per_step[sk] = s_agg

    return {"overall": overall, "per_step": per_step}


def _compute_transitions(
    per_lesson: Sequence[Mapping[str, Any]],
    from_key: str,
    to_key: str,
) -> dict[str, Any]:
    def _status_overall(node: Mapping[str, Any]) -> str:
        if "no_leak" in node and isinstance(node["no_leak"], Mapping):
            nl = str(node["no_leak"]["decision"])
            te = str(node["teaching"]["decision"])
            if bool(node["no_leak"].get("missing", False)) or bool(node["teaching"].get("missing", False)) or nl == "MISSING" or te == "MISSING":
                return "UNDETERMINED"
            return "OK" if (nl == "OK" and te == "OK") else "REJECT"
        return "OK" if (bool(node.get("no_leak_ok")) and bool(node.get("teaching_ok"))) else "REJECT"

    def _status_gate(node: Mapping[str, Any], gate: str) -> str:
        if gate in node and isinstance(node[gate], Mapping):
            if bool(node[gate].get("missing", False)):
                return "UNDETERMINED"
            d = str(node[gate]["decision"])
            return d if d in ("OK", "REJECT") else "UNDETERMINED"
        key = "no_leak_ok" if gate == "no_leak" else "teaching_ok"
        return "OK" if bool(node.get(key)) else "REJECT"

    def _count_pair(fn: Callable[[Mapping[str, Any]], tuple[str, str]]) -> dict[str, int]:
        c = Counter()
        for r in per_lesson:
            a, b = fn(r)
            if a == "UNDETERMINED" or b == "UNDETERMINED":
                c["involving_undetermined"] += 1
            elif a == "REJECT" and b == "OK":
                c["reject_to_ok"] += 1
            elif a == "OK" and b == "REJECT":
                c["ok_to_reject"] += 1
            elif a == "REJECT" and b == "REJECT":
                c["stay_reject"] += 1
            else:
                c["stay_ok"] += 1
        return {
            "reject_to_ok": c["reject_to_ok"],
            "ok_to_reject": c["ok_to_reject"],
            "stay_reject": c["stay_reject"],
            "stay_ok": c["stay_ok"],
            "involving_undetermined": c["involving_undetermined"],
        }

    return {
        "overall": _count_pair(lambda r: (_status_overall(r[from_key]), _status_overall(r[to_key]))),
        "no_leak": _count_pair(lambda r: (_status_gate(r[from_key], "no_leak"), _status_gate(r[to_key], "no_leak"))),
        "teaching": _count_pair(lambda r: (_status_gate(r[from_key], "teaching"), _status_gate(r[to_key], "teaching"))),
    }


def classify_rejudge_verdict(
    *,
    pass_a_summary: Mapping[str, Any],
    pass_b_summary: Mapping[str, Any],
    alpha_min_reject: int,
    alpha_max_reject: int,
    max_undetermined: int,
) -> dict[str, Any]:
    """Apply Inbox #21 + #22 pre-registered decision rules strictly."""
    if (alpha_min_reject, alpha_max_reject, max_undetermined) != BOUNDS:
        raise ValueError("inbox_23_bounds_locked")
    oa = pass_a_summary["overall"]
    ob = pass_b_summary["overall"]
    va = oa["votes"]
    vb = ob["votes"]

    va_tot = int(va["total_votes"])
    vb_tot = int(vb["total_votes"])
    va_tech = int(va["tech_failed_votes"])
    vb_tech = int(vb["tech_failed_votes"])
    tot_votes = va_tot + vb_tot
    tot_tech_fail = va_tech + vb_tech
    combined_tech_fail_rate = (tot_tech_fail / tot_votes) if tot_votes > 0 else 0.0
    tech_stop = (
        (va_tot > 0 and va_tech * 100 > va_tot)
        or (vb_tot > 0 and vb_tech * 100 > vb_tot)
        or (tot_votes > 0 and tot_tech_fail * 100 > tot_votes)
    )

    a_und = int(oa["undetermined_any_gate"])
    b_und = int(ob["undetermined_any_gate"])
    a_rej_opt = int(oa["rejected_as_ok"])
    a_rej_pes = int(oa["rejected_as_reject"])
    b_rej_opt = int(ob["rejected_as_ok"])
    b_rej_pes = int(ob["rejected_as_reject"])

    # Inbox #24: evaluate BOTH endpoints (undetermined all-OK vs all-REJECT) for Pass A & Pass B.
    # Pass A interval crossing [45, 63] (e.g. 44..45 or 63..64 with u=1) is undetermined (cross-boundary),
    # distinct from completely outside [45, 63] (not reproduced); neither interprets Pass B.
    alpha_reproduced_as_ok = (alpha_min_reject <= a_rej_opt <= alpha_max_reject)
    alpha_reproduced_as_reject = (alpha_min_reject <= a_rej_pes <= alpha_max_reject)
    alpha_reproduced = (alpha_reproduced_as_ok and alpha_reproduced_as_reject)
    alpha_completely_outside = (not alpha_reproduced_as_ok and not alpha_reproduced_as_reject)
    alpha_cross_boundary = (not alpha_reproduced and not alpha_completely_outside)

    beta_bucket_as_ok = bucket_beta_96(b_rej_opt)
    beta_bucket_as_reject = bucket_beta_96(b_rej_pes)
    beta_cross_bucket = (beta_bucket_as_ok != beta_bucket_as_reject)

    if tech_stop:
        verdict = "tech_failure_stop"
    elif a_und > max_undetermined or b_und > max_undetermined:
        verdict = "undetermined_exceeded_limit"
    elif alpha_completely_outside:
        verdict = "alpha_not_reproduced_check_judge_service"
    elif alpha_cross_boundary:
        verdict = "alpha_cross_boundary_undetermined"
    elif beta_cross_bucket:
        verdict = "beta_cross_bucket_undetermined"
    else:
        verdict = beta_bucket_as_ok

    if tech_stop or a_und > max_undetermined or b_und > max_undetermined or not alpha_reproduced:
        beta_bucket_as_ok = beta_bucket_as_reject = beta_cross_bucket = None
    return {
        "alpha_bounds": [alpha_min_reject, alpha_max_reject],
        "max_undetermined": max_undetermined,
        "alpha_rejected_as_ok": a_rej_opt,
        "alpha_rejected_as_reject": a_rej_pes,
        "alpha_undetermined_any_gate": a_und,
        "alpha_reproduced_as_ok": alpha_reproduced_as_ok,
        "alpha_reproduced_as_reject": alpha_reproduced_as_reject,
        "alpha_reproduced": alpha_reproduced,
        "alpha_cross_boundary": alpha_cross_boundary,
        "beta_rejected_as_ok": b_rej_opt,
        "beta_rejected_as_reject": b_rej_pes,
        "beta_undetermined_any_gate": b_und,
        "beta_bucket_as_ok": beta_bucket_as_ok,
        "beta_bucket_as_reject": beta_bucket_as_reject,
        "beta_cross_bucket": beta_cross_bucket,
        "combined_tech_failure_rate": round(combined_tech_fail_rate, 6),
        "tech_failure_stop_triggered": tech_stop,
        "verdict": verdict,
    }


# ------------------------------------------------ Qwen4 process management

def _pick_free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def _wait_qwen4_health(proc: subprocess.Popen[Any], port: int, timeout_s: float) -> tuple[bool, str]:
    deadline = time.monotonic() + float(timeout_s)
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            return False, f"qwen4_exited_early:rc={rc}"
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if 200 <= resp.status < 300:
                    return True, "ok"
        except Exception:
            pass
        time.sleep(2.0)
    return False, f"qwen4_health_timeout:{timeout_s}s"


class StopRun(BaseException):
    """Do not let an API retry handler swallow a timeout or a termination request."""


class TechStop(Exception):
    pass


def _stop_proc_group(proc):
    if proc is None:
        return
    # start_new_session makes the child PID its PGID. Its workers can outlive it.
    for sig, seconds in ((signal.SIGTERM, 18), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            proc.poll()
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.25)
    proc.wait(timeout=3)


def _preflight_skipped_gate_counts() -> dict[str, Any]:
    return {
        "decision": "MISSING",
        "missing": True,
        "preflight_excluded": True,
        "total_votes": 0,
        "valid_votes": 0,
        "ok_votes": 0,
        "reject_votes": 0,
        "parse_failed_votes": 0,
        "tech_failed_votes": 0,
        "failed_votes": 0,
    }


def _counts(rows):
    keys = ("ok_votes", "reject_votes", "parse_failed_votes", "tech_failed_votes",
            "failed_votes", "valid_votes", "total_votes")
    for row in rows:
        item = {k: row[k] for k in ("lesson_index", "step", "group_idx", "lesson_slot")}
        item["preflight_excluded"] = bool(row.get("preflight_excluded", False))
        for phase in ("pass_a", "pass_b"):
            if phase in row:
                item[phase] = {gate: {k: row[phase][gate][k] for k in keys}
                               for gate in ("no_leak", "teaching")}
        yield item


# ------------------------------------------------ Async execution of Pass A & Pass B

async def run_two_passes(
    *,
    lessons: Sequence[Mapping[str, Any]],
    prob_map: Mapping[str, tuple[str, str]],
    group_index_map: Mapping[tuple[int, str], int],
    judge_api_base: str,
    judge_model: str,
    judge_api_key: str,
    concurrency: int,
    progress_path: Path,
    prompts: Mapping[str, str],
    ledger: dict,
    excluded_indices: Sequence[int] = (),
) -> list[dict[str, Any]]:
    import openai
    # No replacement votes, retries or extra passes in this one-off comparison.
    retry_kwargs = {"num_retries": 0}
    client = openai.AsyncOpenAI(base_url=judge_api_base, api_key=judge_api_key, max_retries=0, timeout=180)
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    excluded_set = frozenset(int(i) for i in excluded_indices)
    n_total = len(lessons)
    n_excluded = len(excluded_set)
    n_target_judged = n_total - n_excluded

    for k in ("calls", "calls_completed", "calls_in_flight", "requests_completed",
              "requests_in_flight", "lessons_in_flight", "pass_a_done", "pass_b_done",
              "failures", "parse_failed"):
        ledger.setdefault(k, 0)
    ledger["preflight_excluded_lessons"] = n_excluded
    ledger["target_judged_lessons"] = n_target_judged

    clean_judge = gsj.T074GateJudge(
        prompts=prompts,
        client=client,
        model=judge_model,
        num_votes=3,
        batch_n=True,
        temperature=0.6,
        max_tokens=4096,
        semaphore=sem,
        retry_kwargs=retry_kwargs,
        call_tracker=ledger,
    )

    state = {
        "phase": "pass_a_v8_raw",
        "pass_a_done": 0,
        "pass_b_done": 0,
        "total_lessons": n_total,
        "target_judged_lessons": n_target_judged,
        "preflight_excluded_lessons": n_excluded,
        "lessons_in_flight": 0,
        "calls": 0,
        "calls_completed": 0,
        "calls_in_flight": 0,
        "requests_completed": 0,
        "requests_in_flight": 0,
        "updated_at": _now_cst(),
    }
    _write_json_0600(progress_path, state)

    rows = [
        {"lesson_index": i, "step": r["step"], "lesson_slot": r["lesson_slot"],
         "group_idx": group_index_map[r["step"], str(r["source_id"])],
         "preflight_excluded": (i in excluded_set),
         "v8_orig": {k: r[k] for k in ("teaching_ok", "no_leak_ok")}}
        for i, r in enumerate(lessons)
    ]
    counts_path = progress_path.parent / "rejudge_per_lesson_counts.jsonl"

    async def one(index, phase):
        r = lessons[index]
        prob, ans = prob_map[str(r["source_id"])]
        ledger["lessons_in_flight"] += 1
        if phase == "pass_a":
            res = await gsj.judge_v8_raw_with_counts(
                prompts=prompts, messages=r["messages"], problem=prob, answer=ans,
                client=client, model=judge_model, num_votes=3, temperature=0.6,
                max_tokens=4096, semaphore=sem, retry_kwargs=retry_kwargs,
                call_tracker=ledger)
        else:
            res = await clean_judge.judge_both(
                messages=gsj.to_visible_judge_messages(r["messages"]), problem=prob, answer=ans)
        rows[index][phase] = {
            gate: {**res[gate + "_counts"], "decision": res[gate]}
            for gate in ("no_leak", "teaching")
        }
        ledger["lessons_in_flight"] -= 1
        ledger[phase + "_done"] += 1
        state[phase + "_done"] = ledger[phase + "_done"]
        state["lessons_in_flight"] = ledger["lessons_in_flight"]
        state["calls"] = ledger["calls"]
        state["calls_completed"] = ledger["calls_completed"]
        state["calls_in_flight"] = ledger["calls_in_flight"]
        state["requests_completed"] = ledger["requests_completed"]
        state["requests_in_flight"] = ledger["requests_in_flight"]

    try:
        for phase in ("pass_a", "pass_b"):
            state["phase"] = "pass_a_v8_raw" if phase == "pass_a" else "pass_b_t081_clean"
            initial = ledger.copy()
            for first in range(0, n_total, 8):
                batch_ids = list(range(first, min(first + 8, n_total)))
                active = []
                for idx in batch_ids:
                    if idx in excluded_set:
                        rows[idx][phase] = {
                            "no_leak": _preflight_skipped_gate_counts(),
                            "teaching": _preflight_skipped_gate_counts(),
                        }
                    else:
                        active.append(idx)
                if active:
                    await asyncio.gather(*(one(i, phase) for i in active))
                state["updated_at"] = _now_cst()
                _write_json_0600(progress_path, state)
                phase_calls = ledger["calls_completed"] - initial["calls_completed"]
                phase_fails = ledger["failures"] - initial["failures"]
                if phase_calls > 0 and phase_fails * 100 > phase_calls:
                    raise TechStop()
            if phase == "pass_a":
                _write_jsonl_0600(counts_path, list(_counts(rows)))
        return rows
    finally:
        _write_jsonl_0600(counts_path, list(_counts([r for r in rows if "pass_a" in r])))
        await client.close()


# ------------------------------------------------ Progress mode (strictly read-only)

STATUSES = ("T074_REJUDGE_DONE", "T074_REJUDGE_TECH_FAIL_STOP", "T074_REJUDGE_TIMEOUT",
            "T074_REJUDGE_INTERRUPTED", "T074_REJUDGE_FAILED", "T074_REJUDGE_GPU_RELEASE_FAILED")
PHASES = ("starting_qwen4", "pass_a_v8_raw", "pass_b_t081_clean", "done", "stopped")
VERDICTS = (
    "misreject_primary",
    "both",
    "real_leak_or_problem",
    "beta_cross_bucket_undetermined",
    "alpha_cross_boundary_undetermined",
    "undetermined_exceeded_limit",
    "alpha_not_reproduced_check_judge_service",
    "tech_failure_stop",
)
BETA_BUCKETS = ("misreject_primary", "both", "real_leak_or_problem")
ORIG_VERDICTS = ("ok", "reject")
ORIG_CATEGORIES = ("ok", "leak_only", "teaching_only", "both")
EXCEPTION_POLICIES = ("inbox_24_single_student_role_unclosed_memory_turn",)
EXCEPTION_REASONS = ("student_role_turn_memory_unclosed_think_none",)
SKIP_STATUSES = ("undetermined_preflight_not_called",)


def _read_object(path):
    if path.is_file() and not path.is_symlink() and path.stat().st_size < 500000:
        obj = json.loads(path.read_text(encoding="utf8"))
        if isinstance(obj, dict):
            return obj
    return {}


def _numeric(obj, keys):
    return {k: obj[k] for k in keys if type(obj.get(k)) in (int, float) and 0 <= obj[k] < 1000000}


def _booleans(obj, keys):
    return {k: obj[k] for k in keys if type(obj.get(k)) is bool}


def _public_exception_summary(exc_obj):
    if not isinstance(exc_obj, dict):
        return None
    policy = exc_obj.get("policy")
    out = {
        "policy": policy if policy in EXCEPTION_POLICIES else "unknown",
        **_booleans(exc_obj, ("applied", "pass_a_exception_vs_inbox21_raw")),
        **_numeric(exc_obj, (
            "pass_a_fewer_lessons_sent_than_v8",
            "pass_a_judged_lessons",
            "pass_b_judged_lessons",
            "preflight_excluded_lessons",
            "remaining_undetermined_allowance_per_pass",
            "expected_votes_per_pass",
            "expected_total_votes",
            "expected_pass_a_http_requests",
            "expected_pass_b_http_requests",
            "expected_total_http_requests",
        )),
    }
    raw_items = exc_obj.get("excluded_lessons")
    clean_items = []
    if isinstance(raw_items, list):
        for item in raw_items[:4]:
            if not isinstance(item, dict):
                continue
            ov = item.get("orig_v8_verdict")
            oc = item.get("orig_v8_reject_category")
            rs = item.get("reason")
            pa_st = item.get("pass_a_status")
            pb_st = item.get("pass_b_status")
            clean_items.append({
                **_numeric(item, ("lesson_index", "step", "group_idx", "lesson_slot", "pass_a_votes", "pass_b_votes")),
                **_booleans(item, (
                    "pass_a_called", "pass_b_called",
                    "orig_v8_rejected", "orig_v8_no_leak_ok", "orig_v8_teaching_ok",
                    "orig_v8_reject_category_field_present", "orig_v8_reject_category_consistent",
                )),
                "reason": rs if rs in EXCEPTION_REASONS else "unknown",
                "pass_a_status": pa_st if pa_st in SKIP_STATUSES else "unknown",
                "pass_b_status": pb_st if pb_st in SKIP_STATUSES else "unknown",
                "orig_v8_verdict": ov if ov in ORIG_VERDICTS else "unknown",
                "orig_v8_reject_category": oc if oc in ORIG_CATEGORIES else "unknown",
            })
    out["excluded_lessons"] = clean_items
    return out


def _public_verdict_detail(vd, rc_ok: bool):
    if not isinstance(vd, dict):
        return None
    v = vd.get("verdict")
    b_ok = vd.get("beta_bucket_as_ok")
    b_rej = vd.get("beta_bucket_as_reject")
    ab = vd.get("alpha_bounds")
    bounds = (
        [ab[0], ab[1]]
        if isinstance(ab, list) and len(ab) == 2 and all(type(x) is int and 0 <= x <= 96 for x in ab)
        else None
    )
    return {
        "alpha_bounds": bounds,
        **_numeric(vd, (
            "max_undetermined", "alpha_rejected_as_ok", "alpha_rejected_as_reject",
            "alpha_undetermined_any_gate", "beta_rejected_as_ok", "beta_rejected_as_reject",
            "beta_undetermined_any_gate", "combined_tech_failure_rate",
        )),
        **_booleans(vd, (
            "alpha_reproduced_as_ok", "alpha_reproduced_as_reject",
            "alpha_reproduced", "alpha_cross_boundary",
            "beta_cross_bucket", "tech_failure_stop_triggered",
        )),
        "beta_bucket_as_ok": b_ok if b_ok in BETA_BUCKETS else None,
        "beta_bucket_as_reject": b_rej if b_rej in BETA_BUCKETS else None,
        "verdict": v if v in VERDICTS and rc_ok else None,
    }


def _public_summary(sm):
    # Only known numeric fields, fixed enum values and anonymous group numbers.
    out = {"denom_fixed": EXPECTED}
    known = set(_summarize_pass([], "pass_a", denom_fixed=96)["overall"]) - {"votes"}
    for phase in ("pass_a_v8_raw", "pass_b_t081_clean"):
        def agg(node):
            vote_keys = ("total_votes", "tech_failed_votes", "parse_failed_votes", "tech_failure_rate")
            return {**_numeric(node, known), "votes": _numeric(node["votes"], vote_keys)}
        src = sm[phase]
        dst = {"overall": agg(src["overall"]), "per_step": {}}
        for step in ("1", "2", "3"):
            node = src["per_step"][step]
            dst["per_step"][step] = {**agg(node), "groups_detail": [
                _numeric(g, known | {"g"}) for g in node["groups_detail"][:8]]}
        out[phase] = dst
    fields = ("reject_to_ok", "ok_to_reject", "stay_reject", "stay_ok", "involving_undetermined")
    out["transitions"] = {pair: {k: _numeric(sm["transitions"][pair][k], fields)
                                for k in ("overall", "no_leak", "teaching")}
                          for pair in ("pass_a_to_pass_b", "orig_v8_to_pass_a", "orig_v8_to_pass_b")}
    rc_ok = (sm.get("rc") == 0)
    v = sm["verdict"]["verdict"]
    out["verdict"] = v if v in VERDICTS and rc_ok else None
    out["verdict_detail"] = _public_verdict_detail(sm.get("verdict"), rc_ok)
    if "inbox24_exception" in sm:
        out["inbox24_exception"] = _public_exception_summary(sm.get("inbox24_exception"))
    return out


def emit_progress_readonly(run_dir, lock_file, output, summary=False):
    if run_dir.is_symlink() or lock_file.is_symlink():
        raise ValueError("unsafe_path")
    progress = _read_object(run_dir / "rejudge_progress.json")
    result = _read_object(run_dir / "rejudge_result.json")
    payload = {"readonly": True, "locked": lock_file.is_file(), "target_gpus": TARGET}
    phase = progress.get("phase")
    payload["phase"] = phase if phase in PHASES else "unknown"
    payload.update(_numeric(progress, (
        "pass_a_done", "pass_b_done", "total_lessons", "target_judged_lessons",
        "preflight_excluded_lessons", "lessons_in_flight",
        "calls", "calls_completed", "calls_in_flight", "requests_completed", "requests_in_flight",
    )))
    if result:
        status = result.get("status")
        payload["status"] = status if status in STATUSES else "unknown"
        payload.update(_numeric(result, (
            "rc", "calls", "calls_completed", "calls_in_flight",
            "requests_completed", "requests_in_flight", "lessons_in_flight",
            "pass_a_done", "pass_b_done", "target_judged_lessons", "preflight_excluded_lessons",
            "failures", "parse_failed", "wall_s",
        )))
        payload["gpus_after_ok"] = result.get("gpus_after_ok") is True
        gpu = result.get("gpu_after", {})
        payload["mem_by_gpu"] = _numeric(gpu.get("mem_by_gpu", {}), ("4", "5"))
        payload.update(_numeric(gpu, ("target_compute_apps",)))
    if summary:
        if not result or result.get("rc") != 0 or result.get("gpus_after_ok") is not True:
            return _emit_refused(output, "summary_unavailable")
        payload["summary"] = _public_summary(_read_object(run_dir / "rejudge_summary.json"))
    output.write(json.dumps(payload, sort_keys=True, ensure_ascii=True) + "\n")
    output.flush()
    return 0


def _emit_refused(output, stage, rc=1, *, extra_counts=None):
    output.write(f"status: T074_REJUDGE_REFUSED\nrc: {rc}\nstage: {stage}\ncalls: 0\nfailures: 0\n")
    if isinstance(extra_counts, Mapping):
        for k in ("blocked_lessons", "blocked_turns", "teacher_blocked_turns",
                  "student_blocked_turns", "matching_exception_lessons"):
            if k in extra_counts and type(extra_counts[k]) is int and extra_counts[k] >= 0:
                output.write(f"{k}: {extra_counts[k]}\n")
    output.flush()
    return rc


def _claim(lock, run_dir):
    # Persistent one-shot lock, deliberately retained even on timeout or failure.
    with os.fdopen(os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        file.write(f"PID={os.getpid()}\nSTART={_now_cst()}\nGPUS=4,5\n")
    run_dir.mkdir(mode=0o700)


def _release(proc):
    stopped = True
    try:
        _stop_proc_group(proc)
    except Exception:
        stopped = False
    deadline = time.monotonic() + 23
    while True:
        ok, _, gpu = check_target_gpus_idle(TARGET)
        if ok or time.monotonic() >= deadline:
            return ok and stopped, gpu
        time.sleep(1)


def _interrupt(signum, frame):
    raise StopRun(signum)


def _build_inbox24_exception_record(
    lessons: Sequence[Mapping[str, Any]],
    groups: Mapping[tuple[int, str], int],
    excluded_indices: Sequence[int],
) -> dict[str, Any]:
    exc_ids = tuple(int(i) for i in excluded_indices)
    n_exc = len(exc_ids)
    n_judged = EXPECTED - n_exc
    excluded_items = []
    for idx in exc_ids:
        row = lessons[idx]
        nl_ok = bool(row["no_leak_ok"])
        t_ok = bool(row["teaching_ok"])
        orig_cat = _expected_v8_reject_category(nl_ok, t_ok)
        orig_rej = not (nl_ok and t_ok)
        cat_present = ("reject_category" in row and row["reject_category"] is not None)
        excluded_items.append({
            "lesson_index": idx,
            "step": int(row["step"]),
            "group_idx": int(groups[row["step"], str(row["source_id"])]),
            "lesson_slot": int(row["lesson_slot"]),
            "reason": "student_role_turn_memory_unclosed_think_none",
            "pass_a_called": False,
            "pass_b_called": False,
            "pass_a_votes": 0,
            "pass_b_votes": 0,
            "pass_a_status": "undetermined_preflight_not_called",
            "pass_b_status": "undetermined_preflight_not_called",
            "orig_v8_verdict": "reject" if orig_rej else "ok",
            "orig_v8_rejected": orig_rej,
            "orig_v8_no_leak_ok": nl_ok,
            "orig_v8_teaching_ok": t_ok,
            "orig_v8_reject_category": orig_cat,
            "orig_v8_reject_category_field_present": cat_present,
            "orig_v8_reject_category_consistent": (not cat_present) or (row["reject_category"] == orig_cat),
        })
    return {
        "policy": "inbox_24_single_student_role_unclosed_memory_turn",
        "applied": n_exc > 0,
        "pass_a_fewer_lessons_sent_than_v8": n_exc,
        "pass_a_exception_vs_inbox21_raw": n_exc > 0,
        "pass_a_judged_lessons": n_judged,
        "pass_b_judged_lessons": n_judged,
        "preflight_excluded_lessons": n_exc,
        "remaining_undetermined_allowance_per_pass": max(0, BOUNDS[2] - n_exc),
        "expected_votes_per_pass": n_judged * 6,
        "expected_total_votes": n_judged * 12,
        "expected_pass_a_http_requests": n_judged * 6,
        "expected_pass_b_http_requests": n_judged * 2,
        "expected_total_http_requests": n_judged * 8,
        "excluded_lessons": excluded_items,
    }


def _execute(run_dir, lessons, problems, groups, prompts, before, cmd, env, port, output,
             *, test_endpoint=None, excluded_indices=()):
    start = time.monotonic()
    started = _now_cst()
    progress = run_dir / "rejudge_progress.json"
    exc_tuple = tuple(int(i) for i in excluded_indices)
    n_exc = len(exc_tuple)
    expected_judged = len(lessons) - n_exc
    ledger = {
        "calls": 0,
        "calls_completed": 0,
        "calls_in_flight": 0,
        "requests_completed": 0,
        "requests_in_flight": 0,
        "lessons_in_flight": 0,
        "pass_a_done": 0,
        "pass_b_done": 0,
        "preflight_excluded_lessons": n_exc,
        "target_judged_lessons": expected_judged,
        "failures": 0,
        "parse_failed": 0,
    }
    proc = summary = None
    status = "T074_REJUDGE_FAILED"
    stage = "launch"
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGALRM)
    prev = {sig: signal.signal(sig, _interrupt) for sig in signals}
    try:
        signal.alarm(WORK_SECONDS)
        _write_json_0600(progress, {
            "phase": "starting_qwen4",
            "total_lessons": len(lessons),
            "target_judged_lessons": expected_judged,
            "preflight_excluded_lessons": n_exc,
            "pass_a_done": 0,
            "pass_b_done": 0,
            "lessons_in_flight": 0,
        })
        if test_endpoint is None:
            # Never inherit a remote model endpoint or log request/response bodies.
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
            stage = "health"
            if not _wait_qwen4_health(proc, port, 420)[0]:
                raise RuntimeError("health")
        stage = "judging"
        rows = asyncio.run(run_two_passes(
            lessons=lessons, prob_map=problems, group_index_map=groups,
            judge_api_base=test_endpoint or f"http://127.0.0.1:{port}/v1",
            judge_model=tcfg.QWEN4_SERVED_NAME, judge_api_key="EMPTY",
            concurrency=16, progress_path=progress, prompts=prompts, ledger=ledger,
            excluded_indices=exc_tuple))
        stage = "summary"
        expected_votes = expected_judged * 12
        expected_requests = expected_judged * 8
        if (
            len(rows) != EXPECTED
            or ledger["pass_a_done"] != expected_judged
            or ledger["pass_b_done"] != expected_judged
            or ledger["calls_completed"] != expected_votes
            or ledger["requests_completed"] != expected_requests
            or ledger["calls_in_flight"] != 0
            or ledger["requests_in_flight"] != 0
            or ledger["lessons_in_flight"] != 0
            or (proc and proc.poll() is not None)
        ):
            raise RuntimeError("incomplete")
        a, b = (_summarize_pass(rows, phase, denom_fixed=EXPECTED) for phase in ("pass_a", "pass_b"))
        verdict = classify_rejudge_verdict(pass_a_summary=a, pass_b_summary=b,
                                            alpha_min_reject=45, alpha_max_reject=63, max_undetermined=4)
        inbox24_exc = _build_inbox24_exception_record(lessons, groups, exc_tuple)
        summary = {
            "denom_fixed": EXPECTED,
            "lessons_count": len(rows),
            "pass_a_v8_raw": a,
            "pass_b_t081_clean": b,
            "verdict": verdict,
            "inbox24_exception": inbox24_exc,
            "transitions": {src + "_to_" + dst if src != "v8_orig" else "orig_v8_to_" + dst:
                            _compute_transitions(rows, src, dst) for src, dst in
                            (("pass_a", "pass_b"), ("v8_orig", "pass_b"), ("v8_orig", "pass_a"))}}
        status = "T074_REJUDGE_DONE"
        stage = "done"
    except TechStop:
        status = "T074_REJUDGE_TECH_FAIL_STOP"
    except StopRun as exc:
        status = "T074_REJUDGE_TIMEOUT" if exc.args[0] == signal.SIGALRM else "T074_REJUDGE_INTERRUPTED"
    except Exception:
        status = "T074_REJUDGE_FAILED"
    finally:
        signal.alarm(0)
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        try:
            released, after = _release(proc) if test_endpoint is None else (True, {"skipped": True})
        except Exception:
            released, after = False, {}
        for sig in signals:
            signal.signal(sig, prev[sig])
    if not released and status == "T074_REJUDGE_DONE":
        status = "T074_REJUDGE_GPU_RELEASE_FAILED"
    rc = int(status != "T074_REJUDGE_DONE")
    result = {**ledger, "status": status, "rc": rc, "stage": stage,
              "start_time": started, "end_time": _now_cst(), "wall_s": round(time.monotonic()-start, 2),
              "gpu_before": before, "gpu_after": after, "target_gpus": TARGET, "gpus_after_ok": released}
    if summary is not None and rc == 0:
        _write_json_0600(run_dir / "rejudge_summary.json", {**summary, **result})
    _write_json_0600(run_dir / "rejudge_result.json", result)
    _write_json_0600(progress, {
        "phase": "done" if not rc else "stopped",
        "pass_a_done": ledger["pass_a_done"],
        "pass_b_done": ledger["pass_b_done"],
        "total_lessons": len(lessons),
        "target_judged_lessons": ledger["target_judged_lessons"],
        "preflight_excluded_lessons": ledger["preflight_excluded_lessons"],
        "lessons_in_flight": ledger["lessons_in_flight"],
        "calls": ledger["calls"],
        "calls_completed": ledger["calls_completed"],
        "calls_in_flight": ledger["calls_in_flight"],
        "requests_completed": ledger["requests_completed"],
        "requests_in_flight": ledger["requests_in_flight"],
        "updated_at": _now_cst(),
    })
    for key in ("status", "rc", "calls", "calls_completed", "calls_in_flight",
                "requests_completed", "requests_in_flight", "lessons_in_flight",
                "preflight_excluded_lessons",
                "failures", "parse_failed", "stage", "gpus_after_ok"):
        output.write(f"{key}: {result[key]}\n")
    output.flush()
    return rc


def main(argv=None, *, output=None, _test_endpoint=None):
    out = sys.stdout if output is None else output
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--base", default=str(tcfg.BASE))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--progress", action="store_true")
    mode.add_argument("--summary", action="store_true")
    ap.add_argument("--alpha-min-reject")
    ap.add_argument("--alpha-max-reject")
    ap.add_argument("--max-undetermined")
    args = ap.parse_args(argv)
    base = Path(args.base)
    lock = base / DEFAULT_LOCK_REL
    run_dir = base / RUN_REL
    if args.progress or args.summary:
        try:
            return emit_progress_readonly(run_dir, lock, out, args.summary)
        except Exception:
            return _emit_refused(out, "unreadable_receipt")
    try:
        validate_mandatory_bounds(alpha_min_raw=args.alpha_min_reject, alpha_max_raw=args.alpha_max_reject,
                                  max_undetermined_raw=args.max_undetermined)
    except ValueError:
        return _emit_refused(out, "required_args", 2)

    if _test_endpoint and (base == tcfg.BASE or not re.fullmatch(r"http://127[.]0[.]0[.]1:[0-9]+/v1", _test_endpoint)):
        return _emit_refused(out, "test_endpoint_forbidden")
    stage = "existing_rejudge_artifacts_or_lock"
    try:
        if lock.is_symlink() or lock.exists() or run_dir.exists() or run_dir.is_symlink():
            return _emit_refused(out, stage)
        stage = "inputs"
        lp, pp = base / DEFAULT_LESSONS_REL, base / DEFAULT_PARQUET_REL
        if lp.is_symlink() or not lp.is_file() or lp.stat().st_mode & 0o077:
            return _emit_refused(out, stage)
        lessons = [json.loads(line) for line in lp.read_text(encoding="utf8").splitlines() if line.strip()]
        problems = load_problem_answer_map(pp)
        groups, excluded_indices = validate_rows_with_exceptions(lessons, problems)
        stage = "imports"
        from eduardo.metrics import judge_quality
        prompts = dict(judge_quality._JUDGE_PROMPTS)
        for name in ("no_leak", "teaching"):
            prompts[name].format(problem="p", answer="a", conversation="c")
        cmd = env = port = None
        before = {"skipped": True}
        if _test_endpoint is None:
            stage = "gpu_guard"
            if not check_target_gpus_idle(TARGET)[0]:
                return _emit_refused(out, stage)
            stage = "qwen4_preflight"
            py = base / "envs/vllm-qwen4/bin/python"
            weights = base / "weights/Qwen4-35B-A3B"
            if not os.access(py, os.X_OK) or not (weights / "config.json").is_file():
                return _emit_refused(out, stage)
            shard_map = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]
            if not shard_map or not all(Path(x).name == x and (weights / x).stat().st_size > 0
                                        for x in set(shard_map.values())):
                return _emit_refused(out, stage)
            help_text = s1.probe_qwen4_help(py, timeout_s=90)
            port = _pick_free_port(19981)
            cmd = s1.build_qwen4_vllm_cmd(py, port=port, model_dir=weights,
                                          served_name=tcfg.QWEN4_SERVED_NAME, help_text=help_text)
            env = s1.build_qwen4_vllm_env(os.environ, py, cuda_visible_devices="4,5")
            stage = "gpu_guard"
            idle, _, before = check_target_gpus_idle(TARGET)
            if not idle:
                return _emit_refused(out, stage)
        stage = "one_shot_lock"
        _claim(lock, run_dir)
        return _execute(run_dir, lessons, problems, groups, prompts, before, cmd, env, port, out,
                        test_endpoint=_test_endpoint, excluded_indices=excluded_indices)
    except PreflightPrivateTagRefusal as exc:
        return _emit_refused(out, "private_tag_guard", extra_counts=exc.counts)
    except gsj.PrivateTagLeakError:
        return _emit_refused(out, "private_tag_guard")
    except Exception:
        return _emit_refused(out, stage)


if __name__ == "__main__":
    raise SystemExit(main())
