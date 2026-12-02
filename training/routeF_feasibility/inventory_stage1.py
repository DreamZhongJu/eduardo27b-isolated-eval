"""Stage 1 read-only CPU inventory for T-037 Route F feasibility.

Inspects Pro 5000 run directories for:
  1) T-035 Stage 4: runs/t035_stage4_formal_20261130_164515
  2) T-035 Stage 2: runs/t035_stage2_devsim_20261129_233813/stage2_records.jsonl
  3) T-020 & T-022: runs/eval_author494_agroup_full_20261123_134421 and
                    runs/t022_27b_pro5000_20261125_102341

NEVER prints problem statements, answers, conversation transcripts, or student
mathematical expressions. Prints only filenames, counts, key names, step ranges,
and alignment status.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata as importlib_metadata
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.routeA_reward.simple_reward import (  # noqa: E402
    extract_simple_variants,
    wnorm_normalized_gain,
    wnorm_weight,
)

EXPECTED_MATH_VERIFY = "0.8.0"
EXPECTED_LATEX2SYMPY2_EXT = "1.10.2"

DEFAULT_SRC1_REL = "runs/t035_stage4_formal_20261130_164515"
DEFAULT_SRC2_REL = "runs/t035_stage2_devsim_20261129_233813/stage2_records.jsonl"
DEFAULT_VAL_PARQUET_REL = "data/routeA2_t035/val.parquet"
DEFAULT_SRC3_T020_REL = "runs/eval_author494_agroup_full_20261123_134421"
DEFAULT_SRC3_T022_REL = "runs/t022_27b_pro5000_20261125_102341"

_TEACHER_ROLES = {"assistant", "teacher"}
_STUDENT_ROLES = {"user", "student"}
_MSG_KEYS = ("messages", "reward_messages", "judge_messages", "transcript", "conversation")


def verify_grader_packages() -> Dict[str, Optional[str]]:
    """Verify math-verify==0.8.0 and latex2sympy2_extended==1.10.2."""
    versions: Dict[str, Optional[str]] = {}
    for pkg in ("math-verify", "latex2sympy2-extended", "latex2sympy2"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = None
    if versions["math-verify"] != EXPECTED_MATH_VERIFY:
        raise RuntimeError(
            f"math-verify version mismatch: got {versions['math-verify']!r}, "
            f"expected {EXPECTED_MATH_VERIFY!r}"
        )
    if versions["latex2sympy2-extended"] != EXPECTED_LATEX2SYMPY2_EXT:
        raise RuntimeError(
            f"latex2sympy2-extended version mismatch: got {versions['latex2sympy2-extended']!r}, "
            f"expected {EXPECTED_LATEX2SYMPY2_EXT!r}"
        )
    return versions


def _extract_msg_list(rec: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    for key in _MSG_KEYS:
        val = rec.get(key)
        if isinstance(val, list) and val and isinstance(val[0], dict):
            return val
    return None


def _has_student_replies(msgs: Optional[Sequence[Dict[str, Any]]]) -> bool:
    """Return True if at least one non-empty student turn occurs after a teacher turn."""
    if not msgs:
        return False
    seen_teacher = False
    for m in msgs:
        role = str(m.get("role") or "").strip().lower()
        content = str(m.get("content") or "").strip()
        if role in _TEACHER_ROLES:
            seen_teacher = True
        elif seen_teacher and role in _STUDENT_ROLES and content:
            return True
    return False


def _extract_step_from_rec(rec: Dict[str, Any], filename: str) -> Optional[int]:
    for k in ("global_step", "step", "training_step"):
        v = rec.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            return v
        if isinstance(v, float) and v.is_integer():
            return int(v)
    return None


def inventory_src1_stage4(run_dir: Path) -> Dict[str, Any]:
    """Inventory T-035 Stage 4 directory for conversation transcripts or rollout dumps."""
    out: Dict[str, Any] = {
        "exists": run_dir.is_dir(),
        "top_entries": [],
        "eduardo_conv_files": 0,
        "eduardo_conv_lines": 0,
        "rollout_candidate_files": [],
        "conv_records_total": 0,
        "records_with_student_replies": 0,
        "steps_covered": [],
        "steps_81_100_records": 0,
        "records_with_gw_and_source": 0,
        "has_student_text": False,
        "routea_metric_files": 0,
        "routea_metric_lines": 0,
        "val_stat_files": 0,
    }
    if not run_dir.is_dir():
        return out

    out["top_entries"] = sorted(p.name for p in run_dir.iterdir())
    rm_dir = run_dir / "routeA-metrics"
    if rm_dir.is_dir():
        rm_files = sorted(rm_dir.glob("*.jsonl"))
        out["routea_metric_files"] = len(rm_files)
        total_rm_lines = 0
        for f in rm_files:
            with f.open("r", encoding="utf-8", errors="replace") as fh:
                total_rm_lines += sum(1 for ln in fh if ln.strip())
        out["routea_metric_lines"] = total_rm_lines
    vs_dir = run_dir / "val-statistics"
    if vs_dir.is_dir():
        out["val_stat_files"] = len(list(vs_dir.glob("*.json")))

    ec_dir = run_dir / "eduardo_conversations"
    if ec_dir.is_dir():
        ec_files = sorted(ec_dir.glob("*.jsonl"))
        out["eduardo_conv_files"] = len(ec_files)

    steps_seen: set[int] = set()
    candidate_paths: List[Path] = []
    skip_dirs = {"routeA-metrics", "queue-metrics", "val-statistics", "steps"}
    for root, dirs, files in os.walk(run_dir):
        rel_root = Path(root).relative_to(run_dir)
        if rel_root.parts and rel_root.parts[0] in skip_dirs:
            dirs[:] = []
            continue
        for fname in sorted(files):
            low = fname.lower()
            if low.endswith(".jsonl") or low.endswith(".parquet") or (
                low.endswith(".json") and ("conv" in low or "rollout" in low or "traj" in low)
            ):
                candidate_paths.append(Path(root) / fname)

    for path in candidate_paths:
        rel = str(path.relative_to(run_dir))
        if path.suffix == ".jsonl":
            lines = 0
            with_student = 0
            with_gw_src = 0
            key_union: set[str] = set()
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for raw in f:
                    s = raw.strip()
                    if not s:
                        continue
                    lines += 1
                    try:
                        rec = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    key_union.update(str(k) for k in rec.keys())
                    msgs = _extract_msg_list(rec)
                    has_stu = _has_student_replies(msgs)
                    if has_stu:
                        with_student += 1
                    st = _extract_step_from_rec(rec, path.name)
                    if st is not None:
                        steps_seen.add(st)
                        if 81 <= st <= 100 and has_stu:
                            out["steps_81_100_records"] += 1
                    has_src = any(k in rec for k in ("source_id", "problem_id", "row_index"))
                    has_gw = ("g_over_w" in rec) or ("g" in rec and "w" in rec) or ("score" in rec)
                    if has_src and has_gw:
                        with_gw_src += 1
            if "eduardo_conversations" in path.parts:
                out["eduardo_conv_lines"] += lines
            out["conv_records_total"] += lines
            out["records_with_student_replies"] += with_student
            out["records_with_gw_and_source"] += with_gw_src
            out["rollout_candidate_files"].append(
                {
                    "rel_path": rel,
                    "lines": lines,
                    "with_student_replies": with_student,
                    "with_gw_and_source": with_gw_src,
                    "keys": sorted(key_union),
                }
            )
        elif path.suffix == ".parquet":
            try:
                import pandas as pd  # noqa: WPS433

                df = pd.read_parquet(path)
                cols = sorted(str(c) for c in df.columns)
                n_rows = int(len(df))
                has_stu_col = any(c in _MSG_KEYS or "response" in c for c in cols)
                out["rollout_candidate_files"].append(
                    {
                        "rel_path": rel,
                        "rows": n_rows,
                        "columns": cols,
                        "has_msg_like_col": has_stu_col,
                    }
                )
            except Exception as exc:
                out["rollout_candidate_files"].append(
                    {"rel_path": rel, "error": type(exc).__name__}
                )

    out["steps_covered"] = sorted(steps_seen)
    out["has_student_text"] = out["records_with_student_replies"] > 0
    return out


def _compute_gw_from_stage2_record(
    rec: Dict[str, Any],
    val_ns_map: Dict[str, List[int]],
) -> Tuple[Optional[float], bool]:
    """Compute G/W using simple_reward.wnorm_weight/wnorm_normalized_gain.

    Returns (g_over_w_or_none, alignment_ok).
    """
    sid = str(rec.get("source_id", ""))
    ns = val_ns_map.get(sid)
    outs = rec.get("simple_per_variant_outcomes")
    p_pres = rec.get("variant_p_pres")
    if ns is None or not isinstance(outs, list) or not isinstance(p_pres, list):
        return None, False
    if len(ns) != len(outs) or len(ns) != len(p_pres):
        return None, False
    if any(abs(float(p) - (n / 16.0)) > 1e-12 for p, n in zip(p_pres, ns)):
        return None, False

    g = 0.0
    w_tot = 0.0
    used = 0
    for var_outcomes, n in zip(outs, ns):
        scores = [x for x in var_outcomes if x is not None]
        if not scores:
            continue
        p_post = sum(float(x) for x in scores) / len(scores)
        w = wnorm_weight(n)
        g += w * wnorm_normalized_gain(p_post, n / 16.0)
        w_tot += w
        used += 1
    if used == 0 or w_tot <= 0.0:
        return None, True
    return g / w_tot, True


def inventory_src2_stage2(rec_path: Path, val_parquet: Path) -> Dict[str, Any]:
    """Inventory T-035 Stage 2 stage2_records.jsonl."""
    run_dir = rec_path.parent
    dir_files = (
        sorted((p.name, int(p.stat().st_size)) for p in run_dir.iterdir() if p.is_file())
        if run_dir.is_dir()
        else []
    )
    out: Dict[str, Any] = {
        "exists": rec_path.is_file(),
        "run_dir_files": [{"name": n, "bytes": b} for n, b in dir_files],
        "lines": 0,
        "keys": [],
        "model_counts": {},
        "groups_by_model": {},
        "records_with_student_replies": 0,
        "has_student_text": False,
        "val_parquet_exists": val_parquet.is_file(),
        "valid_gw_count": 0,
        "align_mismatch_count": 0,
    }
    if not rec_path.is_file():
        return out

    val_ns_map: Dict[str, List[int]] = {}
    if val_parquet.is_file():
        import pandas as pd  # noqa: WPS433

        df = pd.read_parquet(val_parquet)
        for i in range(len(df)):
            ei = df.iloc[i]["extra_info"]
            ei_dict = dict(ei) if isinstance(ei, dict) else json.loads(str(ei))
            variants = extract_simple_variants(ei_dict)
            val_ns_map[str(ei_dict["source_id"])] = [int(v.n_correct_hybrid) for v in variants]

    keys_union: set[str] = set()
    model_counts: Counter[str] = Counter()
    groups_by_model: Dict[str, set[str]] = {}
    with rec_path.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            out["lines"] += 1
            rec = json.loads(s)
            keys_union.update(str(k) for k in rec.keys())
            model = str(rec.get("model", "unknown"))
            model_counts[model] += 1
            groups_by_model.setdefault(model, set()).add(str(rec.get("source_id", "")))
            if _has_student_replies(_extract_msg_list(rec)):
                out["records_with_student_replies"] += 1
            if val_ns_map:
                gw, ok = _compute_gw_from_stage2_record(rec, val_ns_map)
                if not ok:
                    out["align_mismatch_count"] += 1
                elif gw is not None:
                    out["valid_gw_count"] += 1

    out["keys"] = sorted(keys_union)
    out["model_counts"] = dict(sorted(model_counts.items()))
    out["groups_by_model"] = {k: len(v) for k, v in sorted(groups_by_model.items())}
    out["has_student_text"] = out["records_with_student_replies"] > 0
    return out


def _inspect_eval_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    with_student = 0
    with_transfer_post = 0
    with_answer = 0
    row_indices: set[int] = set()
    msg_keys_found: set[str] = set()
    for rec in records:
        if not isinstance(rec, dict):
            continue
        for k in _MSG_KEYS:
            if isinstance(rec.get(k), list):
                msg_keys_found.add(k)
        msgs = _extract_msg_list(rec)
        if _has_student_replies(msgs):
            with_student += 1
        ri = rec.get("row_index")
        if isinstance(ri, int) and not isinstance(ri, bool):
            row_indices.add(ri)
        pst = rec.get("post_solve_transfer")
        if isinstance(pst, (int, float)) and not isinstance(pst, bool):
            with_transfer_post += 1
        ans = rec.get("answer")
        if isinstance(ans, str) and ans.strip():
            with_answer += 1
    return {
        "records": n,
        "unique_row_indices": len(row_indices),
        "msg_keys": sorted(msg_keys_found),
        "with_student_replies": with_student,
        "with_post_solve_transfer": with_transfer_post,
        "with_answer": with_answer,
    }


def inventory_src3_author494(run_dir: Path) -> Dict[str, Any]:
    """Inventory T-020 / T-022 Author 494 evaluation directory."""
    out: Dict[str, Any] = {
        "exists": run_dir.is_dir(),
        "eval_jsons": [],
        "conv_jsonls": [],
        "has_student_text": False,
        "can_match_transfer_posttest": False,
    }
    if not run_dir.is_dir():
        return out

    for p in sorted(run_dir.rglob("transfer_eval_*.json")):
        rel = str(p.relative_to(run_dir))
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            out["eval_jsons"].append({"rel_path": rel, "error": type(exc).__name__})
            continue
        recs = doc.get("conversations") if isinstance(doc, dict) else None
        if not isinstance(recs, list):
            out["eval_jsons"].append({"rel_path": rel, "records": 0, "has_conversations_key": False})
            continue
        stats = _inspect_eval_records(recs)
        stats["rel_path"] = rel
        out["eval_jsons"].append(stats)
        if stats["with_student_replies"] > 0:
            out["has_student_text"] = True
        if stats["with_student_replies"] > 0 and stats["with_post_solve_transfer"] == stats["records"]:
            out["can_match_transfer_posttest"] = True

    for p in sorted(run_dir.rglob("transfer_conversations_*.jsonl")):
        rel = str(p.relative_to(run_dir))
        recs: List[Dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for raw in f:
                s = raw.strip()
                if s:
                    recs.append(json.loads(s))
        stats = _inspect_eval_records(recs)
        stats["rel_path"] = rel
        out["conv_jsonls"].append(stats)
        if stats["with_student_replies"] > 0:
            out["has_student_text"] = True

    return out


def run_inventory(
    *,
    base: Path,
    src1_dir: Optional[Path] = None,
    src2_records: Optional[Path] = None,
    val_parquet: Optional[Path] = None,
    src3_t020_dir: Optional[Path] = None,
    src3_t022_dir: Optional[Path] = None,
    skip_pkg_check: bool = False,
) -> Dict[str, Any]:
    """Run read-only aggregate inventory over sources 1, 2, 3."""
    pkgs = (
        {"math-verify": "skipped", "latex2sympy2-extended": "skipped"}
        if skip_pkg_check
        else verify_grader_packages()
    )
    s1 = inventory_src1_stage4(src1_dir or (base / DEFAULT_SRC1_REL))
    s2 = inventory_src2_stage2(
        src2_records or (base / DEFAULT_SRC2_REL),
        val_parquet or (base / DEFAULT_VAL_PARQUET_REL),
    )
    s3_t020 = inventory_src3_author494(src3_t020_dir or (base / DEFAULT_SRC3_T020_REL))
    s3_t022 = inventory_src3_author494(src3_t022_dir or (base / DEFAULT_SRC3_T022_REL))
    return {
        "packages": pkgs,
        "src1_t035_stage4": s1,
        "src2_t035_stage2": s2,
        "src3_t020": s3_t020,
        "src3_t022": s3_t022,
        "has_student_text_1_or_2": bool(s1["has_student_text"] or s2["has_student_text"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="T-037 Stage 1 read-only inventory (CPU-only).")
    ap.add_argument("--base", type=Path, default=Path(os.environ.get("PRO5000_BASE", ".")))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--src1-dir", type=Path, default=None)
    ap.add_argument("--src2-records", type=Path, default=None)
    ap.add_argument("--val-parquet", type=Path, default=None)
    ap.add_argument("--src3-t020-dir", type=Path, default=None)
    ap.add_argument("--src3-t022-dir", type=Path, default=None)
    args = ap.parse_args()

    res = run_inventory(
        base=args.base.resolve(),
        src1_dir=args.src1_dir,
        src2_records=args.src2_records,
        val_parquet=args.val_parquet,
        src3_t020_dir=args.src3_t020_dir,
        src3_t022_dir=args.src3_t022_dir,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    s1 = res["src1_t035_stage4"]
    s2 = res["src2_t035_stage2"]
    s3a = res["src3_t020"]
    s3b = res["src3_t022"]
    print(f"[inventory] packages={res['packages']}")
    print(
        f"[inventory:src1] exists={s1['exists']} top_entries={s1['top_entries']} "
        f"eduardo_conv_files={s1['eduardo_conv_files']} conv_lines={s1['conv_records_total']} "
        f"with_student={s1['records_with_student_replies']} steps={s1['steps_covered']} "
        f"routea_metric_files={s1['routea_metric_files']} routea_metric_lines={s1['routea_metric_lines']} "
        f"val_stat_files={s1['val_stat_files']}"
    )
    print(
        f"[inventory:src2] exists={s2['exists']} lines={s2['lines']} models={s2['model_counts']} "
        f"groups={s2['groups_by_model']} with_student={s2['records_with_student_replies']} "
        f"valid_gw={s2['valid_gw_count']} align_mismatch={s2['align_mismatch_count']} keys={s2['keys']}"
    )
    print(f"[inventory:src2_files] {s2['run_dir_files']}")
    print(
        f"[inventory:src3_t020] exists={s3a['exists']} eval_jsons={s3a['eval_jsons']} "
        f"conv_jsonls={s3a['conv_jsonls']}"
    )
    print(
        f"[inventory:src3_t022] exists={s3b['exists']} eval_jsons={s3b['eval_jsons']} "
        f"conv_jsonls={s3b['conv_jsonls']}"
    )
    print("status: ROUTEF_INVENTORY_DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"src1_has_student_text: {s1['has_student_text']}")
    print(f"src2_has_student_text: {s2['has_student_text']}")
    print(f"src3_t020_has_student_text: {s3a['has_student_text']}")
    print(f"src3_t022_has_student_text: {s3b['has_student_text']}")
    print(f"has_student_text_1_or_2: {res['has_student_text_1_or_2']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
