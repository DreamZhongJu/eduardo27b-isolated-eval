"""Stage 2 CPU-only feasibility runner for T-037 Route F.

Reads available data sources on Pro 5000 (Stage 4 rollouts if present, Stage 2
dev simulation if transcripts are present, and T-020 / T-022 Author-494 runs),
computes T-037 items 1-6, evaluates the 3 pre-set decision thresholds, writes a
strictly numeric/aggregate JSON report, and prints the fixed-format summary.

NEVER prints or writes problem text, answers, conversation transcripts, or
student expressions. Uses at most 4 worker processes (`ProcessPoolExecutor`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.routeA_reward.simple_reward import (  # noqa: E402
    extract_simple_variants,
    wnorm_normalized_gain,
    wnorm_weight,
)
from training.routeF_feasibility.extract_and_graph import (  # noqa: E402
    DialogueRecord,
    analyze_grouped_dialogues,
    analyze_single_dialogue_stats,
)
from training.routeF_feasibility.inventory_stage1 import (  # noqa: E402
    DEFAULT_SRC1_REL,
    DEFAULT_SRC2_REL,
    DEFAULT_SRC3_T020_REL,
    DEFAULT_SRC3_T022_REL,
    DEFAULT_VAL_PARQUET_REL,
    _compute_gw_from_stage2_record,
    _extract_msg_list,
    _extract_step_from_rec,
    _has_student_replies,
    verify_grader_packages,
)

MAX_WORKERS = 4


def _load_src1_dialogues(src1_dir: Path) -> List[DialogueRecord]:
    """Load T-035 Stage 4 step 81-100 dialogues if conversation JSONLs exist."""
    if not src1_dir.is_dir():
        return []
    ec_dir = src1_dir / "eduardo_conversations"
    files = sorted(ec_dir.glob("*.jsonl")) if ec_dir.is_dir() else []
    if not files:
        files = sorted(
            p
            for p in src1_dir.rglob("*.jsonl")
            if not any(part in ("routeA-metrics", "queue-metrics", "val-statistics", "steps") for part in p.parts)
        )
    out: List[DialogueRecord] = []
    for path in files:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if not isinstance(rec, dict):
                    continue
                step = _extract_step_from_rec(rec, path.name)
                if step is not None and not (81 <= step <= 100):
                    continue
                msgs = _extract_msg_list(rec)
                if not _has_student_replies(msgs):
                    continue
                sid = str(rec.get("source_id") or rec.get("problem_id") or rec.get("row_index") or "")
                if not sid:
                    continue
                gw: Optional[float] = None
                if "g_over_w" in rec and rec["g_over_w"] is not None:
                    gw = float(rec["g_over_w"])
                elif "g" in rec and "w" in rec and float(rec["w"]) > 0:
                    gw = float(rec["g"]) / float(rec["w"])
                ans = str(rec.get("answer") or rec.get("ground_truth") or "") or None
                out.append(DialogueRecord(group_id=sid, gw=gw, messages=msgs or [], orig_answer=ans))
    return out


def _load_src2_dialogues(
    rec_path: Path,
    val_parquet: Path,
) -> Dict[str, List[DialogueRecord]]:
    """Load Stage 2 dialogues split by model ('base', 'routeA_step100') if transcripts exist."""
    if not rec_path.is_file():
        return {}
    import pandas as pd  # noqa: E402

    val_df = pd.read_parquet(val_parquet)
    val_ns_map: Dict[str, List[int]] = {}
    val_ans_map: Dict[str, str] = {}
    for i in range(len(val_df)):
        ei = val_df.iloc[i]["extra_info"]
        ei_dict = dict(ei) if isinstance(ei, dict) else json.loads(str(ei))
        sid = str(ei_dict["source_id"])
        variants = extract_simple_variants(ei_dict)
        val_ns_map[sid] = [int(v.n_correct_hybrid) for v in variants]
        gt = val_df.iloc[i].get("reward_model")
        if isinstance(gt, dict) and gt.get("ground_truth"):
            val_ans_map[sid] = str(gt["ground_truth"])
        elif ei_dict.get("ground_truth"):
            val_ans_map[sid] = str(ei_dict["ground_truth"])

    by_model: Dict[str, List[DialogueRecord]] = {}
    with rec_path.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            rec = json.loads(s)
            msgs = _extract_msg_list(rec)
            if not _has_student_replies(msgs):
                continue
            model = str(rec.get("model", "unknown"))
            sid = str(rec.get("source_id", ""))
            gw, ok = _compute_gw_from_stage2_record(rec, val_ns_map)
            if not ok:
                gw = None
            by_model.setdefault(model, []).append(
                DialogueRecord(
                    group_id=sid,
                    gw=gw,
                    messages=msgs or [],
                    orig_answer=val_ans_map.get(sid),
                )
            )
    return by_model


def _load_author494_eval_records(run_dir: Path) -> List[Dict[str, Any]]:
    if not run_dir.is_dir():
        return []
    eval_files = sorted(run_dir.rglob("transfer_eval_*.json"))
    for p in eval_files:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("conversations"), list) and doc["conversations"]:
            return list(doc["conversations"])
    return []


def _evaluate_thresholds(res: Dict[str, Any]) -> Dict[str, Any]:
    """Check T-037 pre-set thresholds against one grouped analysis result."""
    cov = float(res["extraction"]["utterance_coverage"])
    pass_cov = cov >= 0.50

    out: Dict[str, Any] = {
        "utterance_coverage": cov,
        "pass_coverage_ge_50pct": pass_cov,
    }
    for mode in ("S1", "S2"):
        m = res[mode]
        shared_rate = float(m["groups_with_shared_nonroot_rate"])
        flip_rate = float(m["strict_sign_flip_rate"])
        flip_incl_zero = float(m["sign_diff_incl_zero_rate"])
        pass_shared = shared_rate > 0.50
        pass_flip = flip_rate >= 0.10
        out[mode] = {
            "groups_with_shared_nonroot_rate": shared_rate,
            "pass_shared_gt_50pct": pass_shared,
            "strict_sign_flip_rate": flip_rate,
            "sign_diff_incl_zero_rate": flip_incl_zero,
            "pass_strict_flip_ge_10pct": pass_flip,
            "all_three_pass": bool(pass_cov and pass_shared and pass_flip),
        }
    return out


def _run_grouped_task(args: Tuple[str, List[DialogueRecord]]) -> Tuple[str, Dict[str, Any]]:
    label, dlgs = args
    res = analyze_grouped_dialogues(dlgs)
    res["thresholds"] = _evaluate_thresholds(res)
    return label, res


def _run_single_task(args: Tuple[str, List[Dict[str, Any]]]) -> Tuple[str, Dict[str, Any]]:
    label, recs = args
    return label, analyze_single_dialogue_stats(recs)


def run_feasibility(
    *,
    base: Path,
    out_dir: Path,
    src1_dir: Optional[Path] = None,
    src2_records: Optional[Path] = None,
    val_parquet: Optional[Path] = None,
    src3_t020_dir: Optional[Path] = None,
    src3_t022_dir: Optional[Path] = None,
    workers: int = MAX_WORKERS,
    skip_pkg_check: bool = False,
) -> Dict[str, Any]:
    """Run CPU-only Route F feasibility across available datasets."""
    if workers < 1 or workers > MAX_WORKERS:
        raise ValueError(f"workers must be in [1, {MAX_WORKERS}], got {workers}")
    t0 = time.monotonic()
    pkgs = (
        {"math-verify": "skipped", "latex2sympy2-extended": "skipped"}
        if skip_pkg_check
        else verify_grader_packages()
    )

    s1_dlgs = _load_src1_dialogues(src1_dir or (base / DEFAULT_SRC1_REL))
    s2_by_model = _load_src2_dialogues(
        src2_records or (base / DEFAULT_SRC2_REL),
        val_parquet or (base / DEFAULT_VAL_PARQUET_REL),
    )
    t020_recs = _load_author494_eval_records(src3_t020_dir or (base / DEFAULT_SRC3_T020_REL))
    t022_recs = _load_author494_eval_records(src3_t022_dir or (base / DEFAULT_SRC3_T022_REL))

    grouped_tasks: List[Tuple[str, List[DialogueRecord]]] = []
    if s1_dlgs:
        grouped_tasks.append(("src1_t035_stage4", s1_dlgs))
    for model_name, dlgs in sorted(s2_by_model.items()):
        if dlgs:
            grouped_tasks.append((f"src2_{model_name}", dlgs))

    single_tasks: List[Tuple[str, List[Dict[str, Any]]]] = []
    if t020_recs:
        single_tasks.append(("src3_t020", t020_recs))
    if t022_recs:
        single_tasks.append(("src3_t022", t022_recs))

    grouped_results: Dict[str, Any] = {}
    single_results: Dict[str, Any] = {}

    if workers == 1 or (len(grouped_tasks) + len(single_tasks)) <= 1:
        for task in grouped_tasks:
            k, v = _run_grouped_task(task)
            grouped_results[k] = v
        for task in single_tasks:
            k, v = _run_single_task(task)
            single_results[k] = v
    else:
        with ProcessPoolExecutor(max_workers=min(workers, MAX_WORKERS)) as pool:
            g_futs = [pool.submit(_run_grouped_task, t) for t in grouped_tasks]
            s_futs = [pool.submit(_run_single_task, t) for t in single_tasks]
            for fut in g_futs:
                k, v = fut.result()
                grouped_results[k] = v
            for fut in s_futs:
                k, v = fut.result()
                single_results[k] = v

    summary: Dict[str, Any] = {
        "packages": pkgs,
        "workers_used": min(workers, MAX_WORKERS),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "grouped": grouped_results,
        "single_dialogue_src3": single_results,
        "note_leak_edges": "leak_edges_not_dropped_in_v1_no_turn_level_leak_labels",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "feasibility_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="T-037 Stage 2 CPU-only feasibility runner.")
    ap.add_argument("--base", type=Path, default=Path(os.environ.get("PRO5000_BASE", ".")))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--src1-dir", type=Path, default=None)
    ap.add_argument("--src2-records", type=Path, default=None)
    ap.add_argument("--val-parquet", type=Path, default=None)
    ap.add_argument("--src3-t020-dir", type=Path, default=None)
    ap.add_argument("--src3-t022-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = ap.parse_args()

    res = run_feasibility(
        base=args.base.resolve(),
        out_dir=args.out_dir.resolve(),
        src1_dir=args.src1_dir,
        src2_records=args.src2_records,
        val_parquet=args.val_parquet,
        src3_t020_dir=args.src3_t020_dir,
        src3_t022_dir=args.src3_t022_dir,
        workers=args.workers,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("status: ROUTEF_FEASIBILITY_DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"grouped_sources: {len(res['grouped'])}")
    print(f"single_sources: {len(res['single_dialogue_src3'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
