"""T-074 Rework 1 (kit v9): 2-GPU Qwen4-only re-judge of the 96 Stage 1 lessons.

Implements Inbox #21 Sec 1 & Inbox #22:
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
GPU_IDLE_MEM_MAX_MIB = 500
DEFAULT_LESSONS_REL = "runs/t074_grpo27b_v1/smoke/smoke_v8_20261228_081333/transcripts/t074_lessons.jsonl"
DEFAULT_PARQUET_REL = "runs/t074_grpo27b_v1/smoke/smoke_v8_20261228_081333/data/smoke_24.parquet"
DEFAULT_MANIFEST_REL = "runs/t074_grpo27b_v1/manifests/smoke_24_ids.jsonl"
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
    return a_min, a_max, max_u


def parse_target_gpus(gpus_csv: str) -> list[int]:
    parts = [p.strip() for p in str(gpus_csv or "").split(",") if p.strip()]
    if len(parts) != 2 or not all(re.fullmatch(r"[0-7]", p) for p in parts):
        raise ValueError(f"invalid_target_gpus:expected_2_distinct_gpu_ids_0_to_7")
    ids = [int(p) for p in parts]
    if len(set(ids)) != 2:
        raise ValueError("invalid_target_gpus:duplicate_gpu_ids")
    return ids


# ------------------------------------------------ 2-GPU idle check (target GPUs only)

def check_target_gpus_idle(
    target_gpus: Sequence[int],
    *,
    mem_threshold_mib: int = GPU_IDLE_MEM_MAX_MIB,
    query_fn: Optional[Callable[[list[str]], str]] = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify ONLY the 2 target GPUs are idle (<500 MiB, 0 compute apps); ignores other GPUs."""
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
            mu = int(float(cols[2]))
            mt = int(float(cols[3]))
        except ValueError:
            continue
        if gi in targets:
            idx_to_uuid[gi] = cols[1]
            mem_by_gpu[str(gi)] = mu
            tot_by_gpu[str(gi)] = mt

    missing = [g for g in targets if g not in idx_to_uuid]
    if missing:
        return False, f"target_gpus_missing:{missing}", {"mem_by_gpu": mem_by_gpu}

    busy = {str(g): mem_by_gpu[str(g)] for g in targets if mem_by_gpu[str(g)] >= mem_threshold_mib}
    if busy:
        return False, f"target_gpus_mem_busy:{busy}", {"mem_by_gpu": mem_by_gpu, "total_by_gpu": tot_by_gpu}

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
        if len(cols) >= 2 and cols[0] in target_uuids:
            apps_on_target += 1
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
        prob = str(ei.get("problem") or row.get("problem") or "").strip()
        ans = rm.get("ground_truth")
        if ans is None:
            ans = ei.get("answer") if ei.get("answer") is not None else row.get("answer")
        ans_s = "" if ans is None else str(ans).strip()
        if sid and prob:
            out[sid] = (prob, ans_s)
    return out


def load_manifest_order(manifest_path: Optional[Path]) -> dict[str, int]:
    order: dict[str, int] = {}
    if manifest_path is None or not manifest_path.is_file() or manifest_path.is_symlink():
        return order
    for idx, ln in enumerate(manifest_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            sid = str(obj.get("source_id") or obj.get("id") or "").strip() if isinstance(obj, dict) else str(obj).strip()
        except Exception:
            sid = ln.strip()
        if sid and sid not in order:
            order[sid] = idx
    return order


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

    overall_undetermined = (rej_opt != rej_pes)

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
        any_miss = ov_und = 0
        rej_opt = rej_pes = 0
        leak_opt = leak_pes = teach_opt = teach_pes = 0
        for r in rows:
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
            "denom": denom,
            "ok": cats.get("ok", 0),
            "leak_only": cats.get("leak_only", 0),
            "teaching_only": cats.get("teaching_only", 0),
            "both": cats.get("both", 0),
            "undetermined_any_gate": any_miss,
            "undetermined_overall": ov_und,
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
            g_list.append({
                "g": gidx,
                "lessons": ga["lessons"],
                "ok": ga["ok"],
                "leak_only": ga["leak_only"],
                "teaching_only": ga["teaching_only"],
                "both": ga["both"],
                "undetermined_any_gate": ga["undetermined_any_gate"],
                "rejected_as_ok": ga["rejected_as_ok"],
                "rejected_as_reject": ga["rejected_as_reject"],
                "leak_rejected_as_ok": ga["leak_rejected_as_ok"],
                "teaching_rejected_as_ok": ga["teaching_rejected_as_ok"],
            })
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
    oa = pass_a_summary["overall"]
    ob = pass_b_summary["overall"]
    va = oa["votes"]
    vb = ob["votes"]

    tot_votes = int(va["total_votes"]) + int(vb["total_votes"])
    tot_tech_fail = int(va["tech_failed_votes"]) + int(vb["tech_failed_votes"])
    combined_tech_fail_rate = (tot_tech_fail / tot_votes) if tot_votes > 0 else 0.0
    tech_stop = (
        float(va["tech_failure_rate"]) > TECH_FAILURE_STOP_RATE
        or float(vb["tech_failure_rate"]) > TECH_FAILURE_STOP_RATE
        or combined_tech_fail_rate > TECH_FAILURE_STOP_RATE
    )

    a_und = int(oa["undetermined_any_gate"])
    b_und = int(ob["undetermined_any_gate"])
    a_rej_opt = int(oa["rejected_as_ok"])
    a_rej_pes = int(oa["rejected_as_reject"])
    b_rej_opt = int(ob["rejected_as_ok"])
    b_rej_pes = int(ob["rejected_as_reject"])

    # In Pass A (v8 semantics), parse/tech fails default to REJECT, so v8_decision has no MISSING;
    # still check range against [alpha_min_reject, alpha_max_reject].
    alpha_reproduced = (alpha_min_reject <= a_rej_opt and a_rej_pes <= alpha_max_reject)
    beta_bucket_as_ok = bucket_beta_96(b_rej_opt)
    beta_bucket_as_reject = bucket_beta_96(b_rej_pes)
    beta_cross_bucket = (beta_bucket_as_ok != beta_bucket_as_reject)

    if tech_stop:
        verdict = "tech_failure_stop"
    elif a_und > max_undetermined or b_und > max_undetermined:
        verdict = "undetermined_exceeded_limit"
    elif not alpha_reproduced:
        verdict = "alpha_not_reproduced_check_judge_service"
    elif beta_cross_bucket:
        verdict = "beta_cross_bucket_undetermined"
    else:
        verdict = beta_bucket_as_ok

    return {
        "alpha_bounds": [alpha_min_reject, alpha_max_reject],
        "max_undetermined": max_undetermined,
        "alpha_rejected_as_ok": a_rej_opt,
        "alpha_rejected_as_reject": a_rej_pes,
        "alpha_undetermined_any_gate": a_und,
        "alpha_reproduced": alpha_reproduced,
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


def _stop_proc_group(proc: Optional[subprocess.Popen[Any]]) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.5)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=10.0)
    except Exception:
        pass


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
    retry_kwargs: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    import openai

    client = openai.AsyncOpenAI(base_url=judge_api_base, api_key=judge_api_key)
    sem = asyncio.Semaphore(max(1, int(concurrency)))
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
    )

    n_total = len(lessons)
    state = {"phase": "pass_a_v8_raw", "pass_a_done": 0, "pass_b_done": 0, "total_lessons": n_total, "updated_at": _now_cst()}
    _write_json_0600(progress_path, state)

    async def _run_pass_a(idx: int, row: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        sid = str(row["source_id"])
        prob, ans = prob_map[sid]
        res = await gsj.judge_v8_raw_with_counts(
            prompts=prompts,
            messages=list(row["messages"]),
            problem=prob,
            answer=ans,
            client=client,
            model=judge_model,
            num_votes=3,
            temperature=0.6,
            max_tokens=4096,
            semaphore=sem,
            retry_kwargs=retry_kwargs,
        )
        state["pass_a_done"] += 1
        if state["pass_a_done"] % 8 == 0 or state["pass_a_done"] == n_total:
            state["updated_at"] = _now_cst()
            _write_json_0600(progress_path, state)
        return idx, res

    async def _run_pass_b(idx: int, row: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        sid = str(row["source_id"])
        prob, ans = prob_map[sid]
        visible_msgs = gsj.to_visible_judge_messages(list(row["messages"]))
        res = await clean_judge.judge_both(messages=visible_msgs, problem=prob, answer=ans)
        state["pass_b_done"] += 1
        if state["pass_b_done"] % 8 == 0 or state["pass_b_done"] == n_total:
            state["updated_at"] = _now_cst()
            _write_json_0600(progress_path, state)
        return idx, res

    try:
        res_a_pairs = await asyncio.gather(*[_run_pass_a(i, r) for i, r in enumerate(lessons)])
        state["phase"] = "pass_b_t081_clean"
        state["updated_at"] = _now_cst()
        _write_json_0600(progress_path, state)
        res_b_pairs = await asyncio.gather(*[_run_pass_b(i, r) for i, r in enumerate(lessons)])
    finally:
        await client.close()

    res_a = dict(res_a_pairs)
    res_b = dict(res_b_pairs)

    def _pack_gate(gdict: Mapping[str, Any], *, decision_override: Optional[str] = None) -> dict[str, Any]:
        return {
            "decision": str(decision_override if decision_override is not None else gdict["decision"]),
            "missing": bool(gdict["missing"]),
            "total_votes": int(gdict["total_votes"]),
            "valid_votes": int(gdict["valid_votes"]),
            "ok_votes": int(gdict["ok_votes"]),
            "reject_votes": int(gdict["reject_votes"]),
            "parse_failed_votes": int(gdict["parse_failed_votes"]),
            "tech_failed_votes": int(gdict["tech_failed_votes"]),
            "failed_votes": int(gdict["failed_votes"]),
        }

    per_lesson_out: list[dict[str, Any]] = []
    for i, row in enumerate(lessons):
        step = int(row["step"])
        slot = int(row["lesson_slot"])
        sid = str(row["source_id"])
        gidx = int(group_index_map[(step, sid)])
        ra = res_a[i]
        rb = res_b[i]
        # Pass A stores v8 effective decision (parse/tech fail -> REJECT) AND exact raw counts.
        pa_nl = _pack_gate(ra["no_leak_counts"], decision_override=ra["no_leak"])
        pa_te = _pack_gate(ra["teaching_counts"], decision_override=ra["teaching"])
        pa_nl["valid_only_decision"] = str(ra["no_leak_valid_only"])
        pa_te["valid_only_decision"] = str(ra["teaching_valid_only"])
        pb_nl = _pack_gate(rb["no_leak_counts"])
        pb_te = _pack_gate(rb["teaching_counts"])
        per_lesson_out.append({
            "lesson_index": i,
            "step": step,
            "group_idx": gidx,
            "lesson_slot": slot,
            "v8_orig": {
                "no_leak_ok": bool(row.get("no_leak_ok")),
                "teaching_ok": bool(row.get("teaching_ok")),
                "reject_category": str(row.get("reject_category") or ""),
            },
            "pass_a": {
                "no_leak": pa_nl,
                "teaching": pa_te,
                "overall_category": _lesson_outcome_from_gates(
                    pa_nl["decision"],
                    pa_te["decision"],
                    no_leak_missing=pa_nl["missing"],
                    teaching_missing=pa_te["missing"],
                )["category"],
            },
            "pass_b": {
                "no_leak": pb_nl,
                "teaching": pb_te,
                "overall_category": _lesson_outcome_from_gates(
                    pb_nl["decision"],
                    pb_te["decision"],
                    no_leak_missing=pb_nl["missing"],
                    teaching_missing=pb_te["missing"],
                )["category"],
            },
        })
    return per_lesson_out


# ------------------------------------------------ Progress mode (strictly read-only)

def emit_progress_readonly(
    *,
    run_dir: Optional[Path],
    lock_file: Optional[Path],
    output: Any,
) -> int:
    resolved_dir = run_dir
    lock_info: dict[str, Any] = {"present": False}
    if lock_file is not None:
        if lock_file.is_symlink():
            lock_info = {"present": False, "error": "invalid_symlink"}
        elif lock_file.is_file() and lock_file.stat().st_size <= 4096:
            kv: dict[str, str] = {}
            for ln in lock_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    if k in ("PID", "START", "RUN_DIR", "GPUS"):
                        kv[k] = v.strip()
            pid = kv.get("PID", "")
            alive = False
            if re.fullmatch(r"[0-9]+", pid):
                try:
                    os.kill(int(pid), 0)
                    alive = True
                except OSError:
                    alive = False
            lock_info = {
                "present": True,
                "start_time": kv.get("START"),
                "pid": pid,
                "launcher_alive": alive,
                "gpus": kv.get("GPUS"),
                "run_dir_name": Path(kv["RUN_DIR"]).name if kv.get("RUN_DIR") else None,
            }
            if resolved_dir is None and kv.get("RUN_DIR"):
                resolved_dir = Path(kv["RUN_DIR"])

    payload: dict[str, Any] = {
        "now_time": _now_cst(),
        "readonly": True,
        "lock": lock_info,
        "run_dir_name": resolved_dir.name if resolved_dir is not None else None,
        "progress": None,
        "result": None,
        "summary": None,
    }
    if resolved_dir is not None and resolved_dir.is_dir() and not resolved_dir.is_symlink():
        for key, fname in (
            ("progress", "rejudge_progress.json"),
            ("result", "rejudge_result.json"),
            ("summary", "rejudge_summary.json"),
        ):
            fp = resolved_dir / fname
            if fp.is_file() and not fp.is_symlink():
                try:
                    payload[key] = json.loads(fp.read_text(encoding="utf-8"))
                except Exception as exc:
                    payload[key] = {"error": type(exc).__name__}

    output.write("=== T074_REJUDGE_PROGRESS ===\n")
    output.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")
    output.flush()
    return 0


# ------------------------------------------------ CLI entrypoint

def _emit_refused(output: Any, stage: str, reason: str, rc: int = 2) -> int:
    output.write(
        f"status: T074_REJUDGE_REFUSED\nrc: {rc}\nstage: {stage}\nreason: {reason}\ncalls: 0\nfailures: 0\n"
    )
    output.flush()
    return rc


def main(argv: Optional[Sequence[str]] = None, *, output: Any = None) -> int:
    out = sys.stdout if output is None else output
    ap = argparse.ArgumentParser(description="T-074 Rework 1: 2-GPU Qwen4 re-judge (Pass A raw vs Pass B T-081 clean)")
    ap.add_argument("--base", default=str(tcfg.BASE))
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--lock-file", default=None)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--gpus", default="4,5")
    ap.add_argument("--judge-port", type=int, default=19981)
    ap.add_argument("--judge-concurrency", type=int, default=16)
    ap.add_argument("--health-timeout-s", type=float, default=420.0)
    ap.add_argument("--lessons-jsonl", default=None)
    ap.add_argument("--smoke-parquet", default=None)
    ap.add_argument("--manifest-ids", default=None)
    ap.add_argument("--expected-lessons", type=int, default=96)
    ap.add_argument("--alpha-min-reject", default=None, help="REQUIRED (Inbox #22): Pass A min rejected count (0..96)")
    ap.add_argument("--alpha-max-reject", default=None, help="REQUIRED (Inbox #22): Pass A max rejected count (0..96)")
    ap.add_argument("--max-undetermined", default=None, help="REQUIRED (Inbox #22): max undetermined lessons allowed")
    ap.add_argument("--judge-api-base", default=None, help="Optional pre-running OpenAI endpoint (CPU unit tests only)")
    ap.add_argument("--skip-gpu-guard", action="store_true", help="Allowed ONLY with --judge-api-base for CPU tests")
    args = ap.parse_args(argv)

    base = Path(args.base)
    lock_file = Path(args.lock_file) if args.lock_file else (base / DEFAULT_LOCK_REL)
    run_dir = Path(args.run_dir) if args.run_dir else None

    if args.progress:
        return emit_progress_readonly(run_dir=run_dir, lock_file=lock_file, output=out)

    # 1. HARD REFUSAL BEFORE ANYTHING ELSE if mandatory bounds are missing or invalid (Inbox #22)
    try:
        alpha_min, alpha_max, max_und = validate_mandatory_bounds(
            alpha_min_raw=args.alpha_min_reject,
            alpha_max_raw=args.alpha_max_reject,
            max_undetermined_raw=args.max_undetermined,
            total_lessons=int(args.expected_lessons),
        )
    except ValueError as exc:
        return _emit_refused(out, "required_args", str(exc), rc=2)

    try:
        target_gpus = parse_target_gpus(args.gpus)
    except ValueError as exc:
        return _emit_refused(out, "required_args", str(exc), rc=2)

    if args.skip_gpu_guard and not args.judge_api_base:
        return _emit_refused(out, "gpu_guard", "skip_gpu_guard_requires_judge_api_base", rc=2)

    if run_dir is None:
        return _emit_refused(out, "required_args", "missing_required_arg:run_dir", rc=2)
    if run_dir.is_symlink():
        return _emit_refused(out, "run_dir", "run_dir_is_symlink", rc=1)
    if run_dir.exists() and any(
        (run_dir / fn).exists()
        for fn in ("rejudge_summary.json", "rejudge_result.json", "rejudge_per_lesson_counts.jsonl")
    ):
        return _emit_refused(out, "run_dir", "existing_rejudge_artifacts_in_run_dir", rc=1)

    lessons_path = Path(args.lessons_jsonl) if args.lessons_jsonl else (base / DEFAULT_LESSONS_REL)
    parquet_path = Path(args.smoke_parquet) if args.smoke_parquet else (base / DEFAULT_PARQUET_REL)
    manifest_path = Path(args.manifest_ids) if args.manifest_ids else (base / DEFAULT_MANIFEST_REL)

    if lessons_path.is_symlink() or not lessons_path.is_file():
        return _emit_refused(out, "inputs", "lessons_jsonl_missing_or_symlink", rc=1)
    if parquet_path.is_symlink() or not parquet_path.is_file():
        return _emit_refused(out, "inputs", "smoke_parquet_missing_or_symlink", rc=1)

    # 2. Load read-only inputs and verify completeness
    try:
        lessons = [json.loads(ln) for ln in lessons_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except Exception as exc:
        return _emit_refused(out, "inputs", f"lessons_jsonl_parse_error:{type(exc).__name__}", rc=1)
    if len(lessons) != int(args.expected_lessons):
        return _emit_refused(out, "inputs", f"lessons_count_mismatch:{len(lessons)}!={args.expected_lessons}", rc=1)

    try:
        prob_map = load_problem_answer_map(parquet_path)
    except Exception as exc:
        return _emit_refused(out, "inputs", f"problem_source_load_error:{type(exc).__name__}", rc=1)
    missing_probs = sum(1 for r in lessons if str(r.get("source_id", "")) not in prob_map)
    if missing_probs > 0:
        return _emit_refused(out, "inputs", f"missing_problem_answer_for_lessons:{missing_probs}", rc=1)

    # Assign anonymous group_idx (1..8 per step) without printing source_id
    manifest_order = load_manifest_order(manifest_path)
    step_sids: dict[int, set[str]] = defaultdict(set)
    for r in lessons:
        step_sids[int(r["step"])].add(str(r["source_id"]))
    group_index_map: dict[tuple[int, str], int] = {}
    for st, sids in step_sids.items():
        ordered = sorted(sids, key=lambda s: (0, manifest_order[s]) if s in manifest_order else (1, s))
        for gidx, sid in enumerate(ordered, start=1):
            group_index_map[(st, sid)] = gidx

    # 3. Check 2 target GPUs idle before starting Qwen4
    gpu_before: dict[str, Any] = {"skipped": True}
    if not args.skip_gpu_guard:
        idle_ok, idle_reason, gpu_before = check_target_gpus_idle(target_gpus)
        if not idle_ok:
            return _emit_refused(out, "gpu_guard", idle_reason, rc=1)

    # Load exact author gate prompts (judge_leakage, judge_quality)
    try:
        from eduardo.metrics import judge_quality as author_judge
        prompts = dict(author_judge._JUDGE_PROMPTS)
    except Exception as exc:
        return _emit_refused(out, "imports", f"author_judge_prompts_import_error:{type(exc).__name__}", rc=1)

    run_dir.mkdir(parents=True, exist_ok=True)
    progress_path = run_dir / "rejudge_progress.json"
    t0 = time.monotonic()
    start_cst = _now_cst()

    qwen4_proc: Optional[subprocess.Popen[Any]] = None
    qwen4_log_fh: Any = None
    judge_api_base = args.judge_api_base
    judge_model = tcfg.QWEN4_SERVED_NAME
    rc = 1
    status = "T074_REJUDGE_FAILED"
    summary: Optional[dict[str, Any]] = None
    failure_reason: Optional[str] = None
    gpus_after_ok = True
    gpus_after_reason = "SKIPPED_CPU_TEST"
    gpu_after: dict[str, Any] = {"skipped": True}

    try:
        if not judge_api_base:
            qwen4_py = base / "envs/vllm-qwen4/bin/python"
            qwen4_dir = base / "weights/Qwen4-35B-A3B"
            if not qwen4_py.is_file():
                raise RuntimeError("vllm_qwen4_python_missing")
            if not qwen4_dir.exists():
                raise RuntimeError("qwen4_weights_missing")
            gpus_csv = ",".join(str(g) for g in target_gpus)
            help_text = s1.probe_qwen4_help(qwen4_py)
            port = _pick_free_port(int(args.judge_port))
            q_cmd = s1.build_qwen4_vllm_cmd(
                qwen4_py,
                port=port,
                model_dir=qwen4_dir,
                served_name=judge_model,
                gpu_mem_util=0.90,
                help_text=help_text,
            )
            q_env = s1.build_qwen4_vllm_env(os.environ, qwen4_py, cuda_visible_devices=gpus_csv)
            q_log = run_dir / "qwen4_rejudge.log"
            qwen4_log_fh = open(q_log, "w", encoding="utf-8")
            _write_json_0600(progress_path, {"phase": "starting_qwen4", "gpus": target_gpus, "port": port, "updated_at": _now_cst()})
            qwen4_proc = subprocess.Popen(
                q_cmd,
                env=q_env,
                stdout=qwen4_log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            h_ok, h_reason = _wait_qwen4_health(qwen4_proc, port, float(args.health_timeout_s))
            if not h_ok:
                raise RuntimeError(h_reason)
            judge_api_base = f"http://127.0.0.1:{port}/v1"

        per_lesson = asyncio.run(
            run_two_passes(
                lessons=lessons,
                prob_map=prob_map,
                group_index_map=group_index_map,
                judge_api_base=str(judge_api_base),
                judge_model=judge_model,
                judge_api_key=os.environ.get("SERVING_API_KEY", "EMPTY"),
                concurrency=int(args.judge_concurrency),
                progress_path=progress_path,
                prompts=prompts,
            )
        )

        # Persist per-lesson per-gate vote counts (0600, counts only, zero reasoning/source_id)
        _write_jsonl_0600(run_dir / "rejudge_per_lesson_counts.jsonl", per_lesson)

        denom = int(args.expected_lessons)
        pass_a_sum = _summarize_pass(per_lesson, "pass_a", denom_fixed=denom)
        pass_b_sum = _summarize_pass(per_lesson, "pass_b", denom_fixed=denom)
        verdict_obj = classify_rejudge_verdict(
            pass_a_summary=pass_a_sum,
            pass_b_summary=pass_b_sum,
            alpha_min_reject=alpha_min,
            alpha_max_reject=alpha_max,
            max_undetermined=max_und,
        )
        transitions = {
            "pass_a_to_pass_b": _compute_transitions(per_lesson, "pass_a", "pass_b"),
            "orig_v8_to_pass_b": _compute_transitions(per_lesson, "v8_orig", "pass_b"),
            "orig_v8_to_pass_a": _compute_transitions(per_lesson, "v8_orig", "pass_a"),
        }

        if verdict_obj["tech_failure_stop_triggered"]:
            status = "T074_REJUDGE_TECH_FAIL_STOP"
            rc = 1
        else:
            status = "T074_REJUDGE_DONE"
            rc = 0

        summary = {
            "status": status,
            "rc": rc,
            "start_time": start_cst,
            "end_time": _now_cst(),
            "wall_s": round(time.monotonic() - t0, 2),
            "target_gpus": target_gpus,
            "denom_fixed": denom,
            "lessons_count": len(per_lesson),
            "per_lesson_counts_file": "rejudge_per_lesson_counts.jsonl",
            "per_lesson_counts_mode": "0o600",
            "gpu_before": gpu_before,
            "pass_a_v8_raw": pass_a_sum,
            "pass_b_t081_clean": pass_b_sum,
            "transitions": transitions,
            "verdict": verdict_obj,
        }
    except Exception as exc:
        failure_reason = f"{type(exc).__name__}:{str(exc)[:160]}"
        status = "T074_REJUDGE_FAILED"
        rc = 1
    finally:
        _stop_proc_group(qwen4_proc)
        if qwen4_log_fh is not None:
            try:
                qwen4_log_fh.close()
            except Exception:
                pass
        if not args.skip_gpu_guard:
            time.sleep(2.0)
            gpus_after_ok, gpus_after_reason, gpu_after = check_target_gpus_idle(target_gpus)
            if not gpus_after_ok and rc == 0:
                rc = 1
                status = "T074_REJUDGE_GPU_RELEASE_FAILED"

    if summary is not None:
        summary["status"] = status
        summary["rc"] = rc
        summary["gpus_after_ok"] = gpus_after_ok
        summary["gpus_after_reason"] = gpus_after_reason
        summary["gpu_after"] = gpu_after
        _write_json_0600(run_dir / "rejudge_summary.json", summary)

    total_calls = 0
    total_failures = 0
    if summary is not None:
        va = summary["pass_a_v8_raw"]["overall"]["votes"]
        vb = summary["pass_b_t081_clean"]["overall"]["votes"]
        total_calls = int(va["total_votes"]) + int(vb["total_votes"])
        total_failures = int(va["tech_failed_votes"]) + int(vb["tech_failed_votes"])

    result_obj = {
        "status": status,
        "rc": rc,
        "calls": total_calls,
        "failures": total_failures,
        "start_time": start_cst,
        "end_time": _now_cst(),
        "wall_s": round(time.monotonic() - t0, 2),
        "target_gpus": target_gpus,
        "gpus_after_ok": gpus_after_ok,
        "gpus_after_reason": gpus_after_reason,
        "verdict": summary["verdict"]["verdict"] if summary is not None else None,
        "failure_reason": failure_reason,
    }
    _write_json_0600(run_dir / "rejudge_result.json", result_obj)
    _write_json_0600(
        progress_path,
        {
            "phase": "done" if rc == 0 else "stopped",
            "status": status,
            "rc": rc,
            "updated_at": _now_cst(),
        },
    )

    out.write(
        f"status: {status}\n"
        f"rc: {rc}\n"
        f"calls: {total_calls}\n"
        f"failures: {total_failures}\n"
        f"gpus_after_ok: {gpus_after_ok}\n"
        f"gpus_after_reason: {gpus_after_reason}\n"
    )
    if summary is not None:
        v = summary["verdict"]
        out.write(
            f"alpha_rejected_as_ok: {v['alpha_rejected_as_ok']}\n"
            f"alpha_rejected_as_reject: {v['alpha_rejected_as_reject']}\n"
            f"beta_rejected_as_ok: {v['beta_rejected_as_ok']}\n"
            f"beta_rejected_as_reject: {v['beta_rejected_as_reject']}\n"
            f"verdict: {v['verdict']}\n"
        )
    elif failure_reason:
        out.write(f"failure_reason: {failure_reason}\n")
    out.flush()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
