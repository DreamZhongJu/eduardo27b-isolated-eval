"""Stage 1 Trial & Stage 2 Full runner for T-046 3-direction Qwen4 datagen.

Executes stream_train (api_workers=32, AdaptiveAPIWindow max=32 cooldown=0.2..5.0s,
student_workers=64, idle_wait=0.5s) across the 3 direction SQLite queues, monitors
stop lines (>1% tech failure, >5% truncation), samples nvidia-smi GPU telemetry,
exports all 3 DBs, and emits numeric-only statistics.

Privacy guarantee: NEVER prints or logs problem statements, answers, or rollouts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import fcntl
import json
import os
import statistics
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from stream_train import __main__ as cli
from stream_train.store import Store

from tools.qwen4_datagen.gap_and_inputs import (
    BANDS,
    classify_delta_b,
    compute_smoothed_p_and_b,
)
from tools.qwen4_datagen.serving_proxy import summarize_proxy_window


def _write_private_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{path.name}-{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _gpu_poll_loop(stop_event: threading.Event, samples: List[Dict[int, Tuple[int, int]]], interval_s: float = 5.0) -> None:
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            )
            snap: Dict[int, Tuple[int, int]] = {}
            for line in out.strip().splitlines():
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                snap[int(parts[0])] = (int(parts[1]), int(parts[2]))
            if snap:
                samples.append(snap)
        except Exception:
            pass
        stop_event.wait(interval_s)


def _summarize_gpu_samples(samples: Sequence[Dict[int, Tuple[int, int]]]) -> Dict[str, Any]:
    by_gpu: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for snap in samples:
        for idx, val in snap.items():
            by_gpu[idx].append(val)
    out: Dict[str, Any] = {"sample_count": len(samples), "gpus": {}}
    for idx in sorted(by_gpu.keys()):
        vals = by_gpu[idx]
        utils = [v[0] for v in vals]
        mems = [v[1] for v in vals]
        out["gpus"][str(idx)] = {
            "util_mean": round(sum(utils) / len(utils), 2),
            "util_max": max(utils),
            "mem_used_mean_mib": round(sum(mems) / len(mems), 1),
            "mem_used_max_mib": max(mems),
        }
    return out


def _percentile(values: List[int], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 2)


def _token_dist_stats(values: List[int]) -> Dict[str, Any]:
    if not values:
        return {
            "completion_tokens_count": 0,
            "completion_tokens_median": None,
            "completion_tokens_p90": None,
            "completion_tokens_max": None,
            "completion_tokens_gt_8192": 0,
        }
    return {
        "completion_tokens_count": len(values),
        "completion_tokens_median": round(float(statistics.median(values)), 2),
        "completion_tokens_p90": _percentile(values, 0.90),
        "completion_tokens_max": int(max(values)),
        "completion_tokens_gt_8192": int(sum(1 for v in values if v > 8192)),
    }


def _db_active_count(store: Store) -> int:
    with store.connect() as db:
        row = db.execute(
            "SELECT COUNT(*) FROM jobs WHERE state IN ('pending', 'started')"
        ).fetchone()
    return int(row[0])


def _is_truncated_unknown(res: Dict[str, Any]) -> bool:
    if res.get("reason") != "incomplete_response":
        return False
    receipt = res.get("receipt") or {}
    raw = receipt.get("raw_response") or {}
    choices = raw.get("choices") or []
    if choices and isinstance(choices[0], dict):
        return choices[0].get("finish_reason") == "length"
    return False


def collect_db_stats(
    band: str,
    store: Store,
    export_path: Path,
    b_orig_by_sid: Dict[str, float],
) -> Dict[str, Any]:
    stage_stats: Dict[str, Dict[str, int]] = {
        k: {
            "calls": 0,
            "done": 0,
            "rejected": 0,
            "tech_failures": 0,
            "semantic_unknown": 0,
            "truncated": 0,
            "parse_failed": 0,
            "parse_rescued": 0,
            "repaired_backslashes": 0,
            "stripped_fence": 0,
            "extracted_braces": 0,
            "control_char_rejected": 0,
        }
        for k in ("generate", "review", "equivalence", "student", "grade")
    }
    sources_with_generate: set = set()
    token_samples: Dict[str, List[int]] = {
        k: [] for k in ("generate", "review", "equivalence", "student", "grade")
    }
    with store.connect() as db:
        rows = db.execute("SELECT kind, payload, state, result FROM jobs").fetchall()
    for kind, payload_s, state, result_s in rows:
        if state in ("pending", "started"):
            continue
        st = stage_stats.get(kind)
        if st is None:
            continue
        payload = json.loads(payload_s)
        res = json.loads(result_s) if result_s else {}
        if kind == "generate":
            sources_with_generate.add(str(payload["source"]["source_id"]))
        # Truncated student responses are graded locally without calling Qwen4.
        local_trunc_grade = (
            kind == "grade"
            and payload.get("student", {}).get("finish_reason") == "length"
            and res.get("basis") == "truncated_output"
        )
        if not local_trunc_grade:
            st["calls"] += 1
            if isinstance(res, dict):
                usage = None
                if kind == "student":
                    usage = res.get("usage")
                elif "error_type" in res:
                    usage = ((res.get("receipt") or {}).get("raw_response") or {}).get("usage")
                else:
                    usage = (res.get("meta") or {}).get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), (int, float)):
                    token_samples[kind].append(int(usage["completion_tokens"]))
        if not local_trunc_grade:
            pinfo = ((res.get("meta") or {}).get("parse_info") or {}) if isinstance(res, dict) else {}
            if pinfo.get("rescued"):
                st["parse_rescued"] += 1
            if pinfo.get("repaired_backslashes"):
                st["repaired_backslashes"] += 1
            if pinfo.get("stripped_fence"):
                st["stripped_fence"] += 1
            if pinfo.get("extracted_braces"):
                st["extracted_braces"] += 1
        if state == "done":
            st["done"] += 1
        elif state == "rejected":
            st["rejected"] += 1
        elif state == "unknown":
            if "error_type" in res:
                if _is_truncated_unknown(res):
                    st["truncated"] += 1
                else:
                    st["tech_failures"] += 1
                    reason = res.get("reason")
                    receipt = res.get("receipt") or {}
                    if reason in ("unparseable_content", "nonobject_response"):
                        st["parse_failed"] += 1
                    if receipt.get("parse_error") == "control_char":
                        st["control_char_rejected"] += 1
            else:
                st["semantic_unknown"] += 1

    # Export stats
    completed_corrects: List[int] = []
    measured_band_hist: Counter = Counter()
    approved_total = 0
    complete_total = 0
    if export_path.is_file():
        with export_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                approved_total += 1
                if row.get("complete"):
                    complete_total += 1
                    n_corr = int(row["correct"])
                    n_kn = int(row["known_n"])
                    completed_corrects.append(n_corr)
                    sid = str(row["source"]["source_id"])
                    if sid in b_orig_by_sid:
                        _, b_cand = compute_smoothed_p_and_b(n_corr, n_kn)
                        measured_band_hist[classify_delta_b(b_cand - b_orig_by_sid[sid])] += 1

    for k in ("generate", "review", "equivalence"):
        c = stage_stats[k]["calls"]
        stage_stats[k]["truncation_rate"] = round(stage_stats[k]["truncated"] / c, 6) if c else 0.0
    for k in stage_stats:
        stage_stats[k].update(_token_dist_stats(token_samples[k]))

    n_src = len(sources_with_generate)
    return {
        "band": band,
        "sources_count": n_src,
        "avg_proposals_per_source": round(stage_stats["generate"]["calls"] / n_src, 4) if n_src else 0.0,
        "stages": stage_stats,
        "review_reject_rate": round(stage_stats["review"]["rejected"] / stage_stats["review"]["calls"], 6)
        if stage_stats["review"]["calls"]
        else 0.0,
        "equivalence_nonequiv_rate": round(
            stage_stats["equivalence"]["rejected"] / stage_stats["equivalence"]["calls"], 6
        )
        if stage_stats["equivalence"]["calls"]
        else 0.0,
        "approved_candidates": approved_total,
        "complete_candidates": complete_total,
        "avg_correct_out_of_16": round(sum(completed_corrects) / len(completed_corrects), 4)
        if completed_corrects
        else None,
        "measured_band_counts": {b: measured_band_hist[b] for b in BANDS},
        "direction_hit_rate": round(measured_band_hist[band] / complete_total, 6)
        if complete_total
        else None,
        "_raw_token_samples": token_samples,
    }


def run_queues(
    *,
    band_inputs: Dict[str, Path],
    run_dir: Path,
    api_base: str,
    api_model: str,
    student_base: str,
    student_model: str,
    api_key: str,
    t031_pretest_path: Optional[Path] = None,
    gaps_summary_path: Optional[Path] = None,
    qwen4_proxy_log: Optional[Path] = None,
    student_proxy_log: Optional[Path] = None,
    qwen4_replicas: int = 2,
    student_replicas: int = 4,
    api_workers: int = 32,
    student_workers: int = 64,
    max_tech_fail_rate: float = 0.01,
    max_trunc_rate: float = 0.05,
    enforce_trunc_stop: bool = True,
    sample_gpu_telemetry: bool = True,
    lock_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], int]:
    os.umask(0o077)
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    active_bands: List[str] = []
    stores: Dict[str, Store] = {}
    cfgs: Dict[str, Dict[str, Any]] = {}
    export_paths: Dict[str, Path] = {}

    for band in BANDS:
        inp = band_inputs.get(band)
        if inp is None or not inp.is_file() or inp.stat().st_size == 0:
            continue
        bdir = run_dir / band
        bdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        cfg_path = bdir / "config.json"
        cfg_raw = {
            "namespace": f"t046-qwen4-{run_dir.name}-{band}",
            "api_base": api_base,
            "api_model": api_model,
            "student_base": student_base,
            "student_model": student_model,
            "samples_per_candidate": 16,
            "api_workers": api_workers,
        }
        cfg_path.write_text(json.dumps(cfg_raw, indent=2) + "\n", encoding="utf-8")
        os.chmod(cfg_path, 0o600)
        cfg = cli.config(cfg_path)
        db_path = bdir / "queue.sqlite"
        is_new_db = not db_path.is_file()
        store = Store(db_path)
        store.bind("protocol", cfg)
        if is_new_db:
            args_init = argparse.Namespace(sources=str(inp), hold_source_ids=None, fresh_only=True)
            cli.initialize(args_init, store, cfg)
        active_bands.append(band)
        stores[band] = store
        cfgs[band] = cfg
        export_paths[band] = bdir / f"export_{band}.jsonl"

    if not active_bands:
        raise ValueError("No non-empty band input files provided")

    lock_path = lock_path or (Path.home() / ".cache" / "math-transfer-stream" / "api.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    api_window = cli.AdaptiveAPIWindow(maximum=api_workers, cooldown_base=0.2, cooldown_cap=5.0)
    stop_event = threading.Event()
    rr_lock = threading.Lock()
    rr_cursor = {"api": 0, "student": 0}
    gpu_samples: List[Dict[int, Tuple[int, int]]] = []
    gpu_thread: Optional[threading.Thread] = None

    def _next_band(role: str) -> List[str]:
        with rr_lock:
            idx = rr_cursor[role] % len(active_bands)
            rr_cursor[role] = (idx + 1) % len(active_bands)
        return active_bands[idx:] + active_bands[:idx]

    def _api_worker() -> None:
        while not stop_event.is_set():
            lease = api_window.acquire()
            if lease is None:
                stop_event.set()
                return
            found = False
            try:
                for band in _next_band("api"):
                    if stop_event.is_set():
                        break
                    if cli.run_one(
                        stores[band],
                        cfgs[band],
                        api_key,
                        ["generate", "review", "equivalence", "grade"],
                        observer=lambda outcome: api_window.report(lease, outcome),
                    ):
                        found = True
                        break
            finally:
                api_window.release()
            if not found and not stop_event.is_set():
                stop_event.wait(0.5)

    def _student_worker() -> None:
        while not stop_event.is_set():
            found = False
            for band in _next_band("student"):
                if stop_event.is_set():
                    break
                if cli.run_one(stores[band], cfgs[band], None, ["student"]):
                    found = True
                    break
            if not found and not stop_event.is_set():
                stop_event.wait(0.5)

    def _monitor() -> None:
        drained_streak = 0
        while not stop_event.is_set():
            if api_window.stop_reason is not None:
                stop_event.set()
                return
            active = sum(_db_active_count(stores[b]) for b in active_bands)
            if active == 0:
                drained_streak += 1
                if drained_streak >= 2:
                    stop_event.set()
                    with api_window.condition:
                        api_window.condition.notify_all()
                    return
            else:
                drained_streak = 0
            stop_event.wait(1.0)

    with lock_path.open("a") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sample_gpu_telemetry:
            gpu_thread = threading.Thread(
                target=_gpu_poll_loop, args=(stop_event, gpu_samples, 5.0), daemon=True
            )
            gpu_thread.start()
        mon_thread = threading.Thread(target=_monitor, daemon=True)
        mon_thread.start()

        with concurrent.futures.ThreadPoolExecutor(max_workers=api_workers) as api_pool, \
             concurrent.futures.ThreadPoolExecutor(max_workers=student_workers) as stu_pool:
            api_futs = [api_pool.submit(_api_worker) for _ in range(api_workers)]
            stu_futs = [stu_pool.submit(_student_worker) for _ in range(student_workers)]
            mon_thread.join()
            for fut in api_futs:
                fut.result()
            for fut in stu_futs:
                fut.result()

        if gpu_thread is not None:
            gpu_thread.join(timeout=2.0)

    t_end = time.time()
    elapsed_s = max(0.001, t_end - t_start)

    b_orig_by_sid: Dict[str, float] = {}
    if t031_pretest_path is not None and t031_pretest_path.is_file():
        with t031_pretest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    _, b_o = compute_smoothed_p_and_b(int(r["n_correct_hybrid"]), int(r["n_scored"]))
                    b_orig_by_sid[str(r["source_id"])] = b_o

    by_band_stats: Dict[str, Any] = {}
    agg_stages: Dict[str, Dict[str, int]] = {
        k: {
            "calls": 0,
            "done": 0,
            "rejected": 0,
            "tech_failures": 0,
            "semantic_unknown": 0,
            "truncated": 0,
            "parse_failed": 0,
            "parse_rescued": 0,
            "repaired_backslashes": 0,
            "stripped_fence": 0,
            "extracted_braces": 0,
            "control_char_rejected": 0,
        }
        for k in ("generate", "review", "equivalence", "student", "grade")
    }

    agg_token_samples: Dict[str, List[int]] = {
        k: [] for k in ("generate", "review", "equivalence", "student", "grade")
    }
    for band in active_bands:
        epath = export_paths[band]
        if epath.exists():
            epath.unlink()
        cli.export(stores[band], epath)
        os.chmod(epath, 0o600)
        bs = collect_db_stats(band, stores[band], epath, b_orig_by_sid)
        raw_toks = bs.pop("_raw_token_samples", {})
        for k, vals in raw_toks.items():
            agg_token_samples[k].extend(vals)
        by_band_stats[band] = bs
        for k in agg_stages:
            for fld in agg_stages[k]:
                agg_stages[k][fld] += bs["stages"][k][fld]

    for k in ("generate", "review", "equivalence"):
        c = agg_stages[k]["calls"]
        agg_stages[k]["truncation_rate"] = round(agg_stages[k]["truncated"] / c, 6) if c else 0.0
    for k in agg_stages:
        agg_stages[k].update(_token_dist_stats(agg_token_samples[k]))

    total_calls = sum(agg_stages[k]["calls"] for k in agg_stages)
    total_tech_failures = sum(agg_stages[k]["tech_failures"] for k in agg_stages)
    tech_fail_rate = round(total_tech_failures / total_calls, 6) if total_calls else 0.0

    trunc_breached = [
        k for k in ("generate", "review", "equivalence")
        if agg_stages[k]["calls"] > 0 and agg_stages[k]["truncation_rate"] > max_trunc_rate
    ]

    total_trial_sources = sum(by_band_stats[b]["sources_count"] for b in active_bands)
    est_full_hours: Optional[float] = None
    total_gaps: Optional[int] = None
    if gaps_summary_path is not None and gaps_summary_path.is_file():
        gs = json.loads(gaps_summary_path.read_text(encoding="utf-8"))
        total_gaps = int(gs.get("total_gaps", 0))
        if total_trial_sources > 0 and total_gaps > 0:
            est_full_hours = round((elapsed_s / 3600.0) * (total_gaps / total_trial_sources), 2)

    proxy_stats: Dict[str, Any] = {}
    if qwen4_proxy_log is not None:
        proxy_stats["qwen4"] = summarize_proxy_window(qwen4_proxy_log, [(t_start, t_end)], qwen4_replicas)
    if student_proxy_log is not None:
        proxy_stats["student"] = summarize_proxy_window(student_proxy_log, [(t_start, t_end)], student_replicas)

    stop_reasons: List[str] = []
    if api_window.stop_reason is not None:
        stop_reasons.append(f"api_circuit:{api_window.stop_reason}")
    if tech_fail_rate > max_tech_fail_rate:
        stop_reasons.append(f"tech_fail_rate>{max_tech_fail_rate}")
    if enforce_trunc_stop and trunc_breached:
        stop_reasons.append(f"truncation>{max_trunc_rate}:{','.join(trunc_breached)}")

    rc = 2 if stop_reasons else 0
    summary = {
        "rc": rc,
        "stop_reasons": stop_reasons,
        "elapsed_seconds": round(elapsed_s, 2),
        "total_calls": total_calls,
        "total_tech_failures": total_tech_failures,
        "tech_fail_rate": tech_fail_rate,
        "api_window_max_limit": api_window.max_limit,
        "api_window_stop_reason": api_window.stop_reason,
        "aggregate_stages": agg_stages,
        "by_band": by_band_stats,
        "total_trial_sources": total_trial_sources,
        "total_gaps": total_gaps,
        "estimated_full_hours": est_full_hours,
        "gpu_telemetry": _summarize_gpu_samples(gpu_samples),
        "proxy_telemetry": proxy_stats,
        "export_paths": {b: str(export_paths[b]) for b in active_bands},
    }
    _write_private_json(run_dir / "runner_summary.json", summary)
    return summary, rc


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_base = Path(os.environ.get("PRO5000_BASE", str(Path.home() / "bzhang" / "a_group_pro5000")))
    ap = argparse.ArgumentParser(description="Run T-046 3-direction Qwen4 datagen.")
    ap.add_argument("--base", type=Path, default=default_base)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--easier-input", type=Path, required=True)
    ap.add_argument("--mixed-input", type=Path, required=True)
    ap.add_argument("--harder-input", type=Path, required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--api-model", required=True)
    ap.add_argument("--student-base", required=True)
    ap.add_argument("--student-model", required=True)
    ap.add_argument("--t031-pretest", type=Path, default=None)
    ap.add_argument("--gaps-summary", type=Path, default=None)
    ap.add_argument("--qwen4-proxy-log", type=Path, default=None)
    ap.add_argument("--student-proxy-log", type=Path, default=None)
    ap.add_argument("--no-gpu-poll", action="store_true")
    args = ap.parse_args(argv)

    api_key = os.environ.get("AGNES_API_KEY", "local-qwen4").strip() or "local-qwen4"
    summary, rc = run_queues(
        band_inputs={
            "easier": args.easier_input,
            "mixed": args.mixed_input,
            "harder": args.harder_input,
        },
        run_dir=args.run_dir,
        api_base=args.api_base,
        api_model=args.api_model,
        student_base=args.student_base,
        student_model=args.student_model,
        api_key=api_key,
        t031_pretest_path=args.t031_pretest or (args.base / "runs" / "t031_stage2_20261128_095549" / "source_pretest_measured.jsonl"),
        gaps_summary_path=args.gaps_summary,
        qwen4_proxy_log=args.qwen4_proxy_log,
        student_proxy_log=args.student_proxy_log,
        sample_gpu_telemetry=not args.no_gpu_poll,
    )
    print(f"runner_rc: {rc}")
    print(f"runner_elapsed_s: {summary['elapsed_seconds']}")
    print(f"runner_calls: {summary['total_calls']}")
    print(f"runner_tech_failures: {summary['total_tech_failures']}")
    print(f"runner_window_max: {summary['api_window_max_limit']}")
    print(f"runner_est_full_hours: {summary['estimated_full_hours']}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
