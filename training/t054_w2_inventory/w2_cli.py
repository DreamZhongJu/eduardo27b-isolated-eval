"""T-054 W2 CLI: 0-GPU inventory over landed artifacts (tasks 4a / 5 / 6 / 7).

Emits only ids, counts, ratios and statistics. Machine receipt lines are printed as
``key: value`` so they can be grepped from the log.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from training.t054_w2_inventory.w2_common import (
    StopLine,
    assert_zero_gpu_env,
    file_inventory,
    verify_grader_packages,
    write_private_json,
)
from training.t054_w2_inventory.w2_task45 import load_val_pool, run_task4a, run_task5
from training.t054_w2_inventory.w2_task6 import (
    DEFAULT_T051_RUN_DIR,
    DEFAULT_T052_RUN_DIR,
    run_task6,
)
from training.t054_w2_inventory.w2_task7 import DEFAULT_T053_TRAIN_JSONL, run_task7

DEFAULT_T042_RUN_DIR = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/t042_method_split_dev94"
)
DEFAULT_OUT_DIR = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/t054_w2_inventory_v1"
)
TASK_ORDER: tuple[str, ...] = ("5", "6", "7", "4a")


def _input_inventory(paths: dict[str, Path]) -> dict[str, Any]:
    return {name: file_inventory(p) for name, p in paths.items()}


def _print_receipt(lines: list[tuple[str, Any]]) -> None:
    for k, v in lines:
        print(f"{k}: {v}", flush=True)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--t042-run-dir", default=str(DEFAULT_T042_RUN_DIR))
    ap.add_argument("--t051-run-dir", default=str(DEFAULT_T051_RUN_DIR))
    ap.add_argument("--t052-run-dir", default=str(DEFAULT_T052_RUN_DIR))
    ap.add_argument("--t053-train-jsonl", default=str(DEFAULT_T053_TRAIN_JSONL))
    ap.add_argument("--tasks", default=",".join(TASK_ORDER))
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)

    t0 = time.time()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    jobs = max(1, min(4, int(a.jobs)))

    try:
        assert_zero_gpu_env()
        versions = verify_grader_packages()
    except StopLine as exc:
        write_private_json(
            out_dir / "w2_summary.json",
            {
                "card": "T-054 W2",
                "status": "STOP",
                "stop_line": str(exc),
                "detail": getattr(exc, "detail", {}),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            },
        )
        _print_receipt(
            [
                ("status", "STOP"),
                ("rc", 2),
                ("calls", 0),
                ("failures", 1),
                ("gpu_processes", 0),
                ("cuda_visible_devices", os.environ.get("CUDA_VISIBLE_DEVICES", "")),
                ("stop_line", str(exc)),
            ]
        )
        return 2

    t042_run_dir = Path(a.t042_run_dir)
    t051_run_dir = Path(a.t051_run_dir)
    t052_run_dir = Path(a.t052_run_dir)
    t053_train = Path(a.t053_train_jsonl)

    inventory = _input_inventory(
        {
            "t042_label_jsonl": t042_run_dir / "method_split_pass_labels.jsonl",
            "t042_summary_json": t042_run_dir / "method_split_summary.json",
            "t051_b1_transcripts": t051_run_dir / "full" / "transcripts" / "B1.jsonl",
            "t052_4b_eval_jsonl": t052_run_dir
            / "stage3_v2_optc"
            / "transcripts"
            / "dev100_4b_eval.jsonl",
            "t053_train_jsonl": t053_train,
        }
    )

    ctx: dict[str, Any] = {
        "out_dir": out_dir,
        "t042_run_dir": t042_run_dir,
        "t051_run_dir": t051_run_dir,
        "t052_run_dir": t052_run_dir,
        "t053_train_jsonl": t053_train,
        "jobs": jobs,
    }
    cache: dict[str, Any] = {}

    def _val_ctx() -> dict[str, Any]:
        if "val" not in cache:
            cache["val"] = load_val_pool()
        ctx["prob_by_sid"] = cache["val"]["prob_by_sid"]
        ctx["val_meta"] = cache["val"]["meta"]
        return ctx

    runners: dict[str, Callable[[], dict[str, Any]]] = {
        "4a": lambda: run_task4a(_val_ctx()),
        "5": lambda: run_task5(_val_ctx()),
        "6": lambda: run_task6(ctx),
        "7": lambda: run_task7(ctx),
    }

    tasks = [t.strip() for t in str(a.tasks).split(",") if t.strip()]
    unknown = [t for t in tasks if t not in runners]
    if unknown:
        raise SystemExit(f"unknown tasks: {unknown}")

    results: dict[str, Any] = {}
    stop_lines: list[str] = []
    for t in TASK_ORDER:
        if t not in tasks:
            continue
        ts = time.time()
        try:
            res = runners[t]()
            res["elapsed_seconds"] = round(time.time() - ts, 2)
            results[f"task_{t}"] = res
        except StopLine as exc:
            stop_lines.append(f"task_{t}: {exc}")
            results[f"task_{t}"] = {
                "status": "STOP",
                "stop_line": str(exc),
                "detail": getattr(exc, "detail", {}),
                "elapsed_seconds": round(time.time() - ts, 2),
            }

    summary = {
        "card": "T-054 W2",
        "branch": "feature/t054-w2-inventory-20261208",
        "out_dir": str(out_dir),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "jobs": jobs,
        "grader_versions": versions,
        "input_inventory": inventory,
        "results": results,
        "stop_lines": stop_lines,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    write_private_json(out_dir / "w2_summary.json", summary)

    t4a = results.get("task_4a") or {}
    t5 = results.get("task_5") or {}
    t6 = results.get("task_6") or {}
    t7 = results.get("task_7") or {}
    receipt: list[tuple[str, Any]] = [
        ("status", "STOP" if stop_lines else "DONE"),
        ("rc", 1 if stop_lines else 0),
        ("calls", 0),
        ("failures", len(stop_lines)),
        ("gpu_processes", 0),
        ("cuda_visible_devices", os.environ.get("CUDA_VISIBLE_DEVICES", "")),
        ("jobs", jobs),
        ("out_dir", str(out_dir)),
        ("elapsed_seconds", summary["elapsed_seconds"]),
        ("math_verify", versions.get("math-verify")),
        ("latex2sympy2_extended", versions.get("latex2sympy2-extended")),
        ("task4a_status", t4a.get("status")),
        ("task4a_self_built_variants", ((t4a.get("distribution") or {}).get("self_built") or {}).get("variants")),
        ("task4a_same_ratio", ((t4a.get("distribution") or {}).get("overall") or {}).get("same_ratio")),
        ("task5_status", t5.get("status")),
        ("task5_readout", (t5.get("readout") or {}).get("readout")),
        ("task5_pa3_changed_level", (t5.get("readout") or {}).get("pa3_changed_level")),
        ("task6_status", t6.get("status")),
        ("task6_turn2plus_nonblank_p50", (t6.get("readout") or {}).get("27b_turn2plus_nonblank_p50")),
        ("task6_criterion_met", (t6.get("readout") or {}).get("criterion_met")),
        ("task7_status", t7.get("status")),
        ("task7_selected", (t7.get("coverage") or {}).get("n_selected")),
        ("task7_t031_coverage_ratio", (t7.get("coverage") or {}).get("t031_source_coverage_ratio")),
        ("task7_variant_coverage_ratio", (t7.get("coverage") or {}).get("variant_coverage_ratio")),
        ("task7_coverage_below_threshold", t7.get("coverage_below_threshold")),
    ]
    _print_receipt(receipt)
    for s in stop_lines:
        print(f"stop_line: {s}", flush=True)
    return 1 if stop_lines else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
