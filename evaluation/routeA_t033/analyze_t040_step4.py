#!/usr/bin/env python3
"""T-040 Step 4: read-only CPU summary for Route A-2 Step-100 vs Route A, Repro-A, and Base.

No GPU, no Agnes, no network. Reads finished T-040 / T-033 / T-021 / T-020 / T-019 / T-018
outputs on Pro 5000 and writes aggregate numbers only: no problem text, answers, dialogue,
judge reasoning, or source/row ids are printed or written.

Self-checks (rc 2 if any fails):
- Self-built: Repro-A - base R1 per tier reproduces T-021; Route A - Repro-A raw trans 3-tier
  reproduces T-033.
- Author 494: Repro-A - base reproduces T-020 (R1 + R2/R3); Route A - Repro-A reproduces T-033.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "paired_gain"))

import analyze_author494_split_t033 as sp  # noqa: E402
import analyze_t033_stage3 as s3  # noqa: E402
import paired_gain as pg  # noqa: E402

DRAWS = 10000
SEED = 42
TIERS = s3.TIERS
TOL_PUB = s3.TOL_PUB
EPS = 1e-12

T033_SB_RAW_TRANS = (-0.0166, -0.0273, -0.0059)
T033_A494_DIFF = {
    "author494_transfer": (-0.0246, -0.0648, +0.0147),
    "author494_same": (-0.0129, -0.0548, +0.0286),
}
T020_R2R3_AGROUP = {
    "r2_t": (+0.2582, +0.2168, +0.2985),
    "r2_s": (+0.3986, +0.3549, +0.4429),
    "r3_t": (+0.5810, +0.4886, +0.6752),
    "r3_s": (+0.8624, +0.7586, +0.9724),
}

SELFBUILT_COMPS = (
    ("a2", "route_a"),
    ("a2", "a_group"),
    ("a2", "base"),
    ("route_a", "a_group"),
    ("route_a", "base"),
    ("a_group", "base"),
)
AUTHOR494_COMPS = SELFBUILT_COMPS
M = s3.M


# ---------------------------------------------------------------- statistical helpers
def _percentile(sorted_xs: list[float], q: float) -> float:
    if len(sorted_xs) == 1:
        return sorted_xs[0]
    pos = q * (len(sorted_xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_xs[lo]
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def compute_hake_g(pres: list[float], posts: list[float]) -> float | None:
    """Author/T-020 Hake g: (mean_post - mean_pre) / (1 - mean_pre)."""
    if not pres or len(pres) != len(posts):
        return None
    mean_pre = statistics.fmean(pres)
    mean_post = statistics.fmean(posts)
    denom = 1.0 - mean_pre
    if abs(denom) <= EPS:
        return None
    return (mean_post - mean_pre) / denom


def compute_cohens_d(pres: list[float], posts: list[float]) -> float | None:
    """Author/T-020 Cohen d using pooled SD across pre and post."""
    if len(pres) < 2 or len(pres) != len(posts):
        return None
    mean_pre = statistics.fmean(pres)
    mean_post = statistics.fmean(posts)
    s_pre = statistics.stdev(pres)
    s_post = statistics.stdev(posts)
    s_pooled = math.sqrt((s_pre * s_pre + s_post * s_post) / 2.0)
    if s_pooled <= EPS:
        return 0.0 if abs(mean_post - mean_pre) <= EPS else None
    return (mean_post - mean_pre) / s_pooled


def bootstrap_paired_stat(
    pairs: list[tuple[float, float]],
    stat_fn: Any,
    *,
    seed: int = SEED,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Match T-020 summarize_author494_pro5000.bootstrap_paired_stat exactly."""
    if not pairs:
        return {"mean": None, "ci": None, "n": 0, "valid_draws": 0}
    point = stat_fn([p[0] for p in pairs], [p[1] for p in pairs])
    if point is None:
        return {"mean": None, "ci": None, "n": len(pairs), "valid_draws": 0}
    n = len(pairs)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(draws):
        sampled = rng.choices(pairs, k=n)
        val = stat_fn([p[0] for p in sampled], [p[1] for p in sampled])
        if val is not None and math.isfinite(val):
            samples.append(float(val))
    ci = None
    if samples:
        samples.sort()
        ci = [_percentile(samples, 0.025), _percentile(samples, 0.975)]
    return {"mean": float(point), "ci": ci, "n": n, "valid_draws": len(samples)}


def np_seed(*parts: Any) -> int:
    return pg.derive_seed(SEED, "t040_step4", *parts)


def boot_mean(vals: list[float], seed: int) -> dict[str, Any]:
    return s3.boot_mean(vals, seed)


def _match_triplet(got: tuple[float, float, float], want: tuple[float, float, float]) -> bool:
    return all(abs(a - b) <= TOL_PUB for a, b in zip(got, want))


# ---------------------------------------------------------------- auto-discovery
def _dir_mentions_t035(d: Path) -> bool:
    for name in ("teacher_server.log", "run.log", "preflight.json", "manifest.json"):
        p = d / name
        if p.is_file():
            try:
                if "t035_stage4_formal_20261130_164515" in p.read_text(encoding="utf-8", errors="ignore"):
                    return True
            except OSError:
                pass
    for p in sorted(d.glob("*.log"))[:4]:
        try:
            if "t035_stage4_formal_20261130_164515" in p.read_text(encoding="utf-8", errors="ignore")[:8192]:
                return True
        except OSError:
            pass
    return False


def find_a2_author494_dir(base: Path) -> Path:
    runs = base / "runs"
    cands: list[Path] = []
    t035_hits: list[Path] = []
    for p in sorted(runs.iterdir(), key=lambda x: x.stat().st_mtime):
        if not p.is_dir():
            continue
        if p.name.startswith("t033_") or p.name.startswith("eval_author494_agroup"):
            continue
        sp_json = p / "author494_summary.json"
        if not sp_json.is_file():
            continue
        doc = json.loads(sp_json.read_text(encoding="utf-8"))
        if doc.get("status") != "AUTHOR494_DONE" or int(doc.get("num_problems") or 0) != 494:
            continue
        cands.append(p)
        res_name = doc.get("result_json")
        res_p = p / str(res_name) if res_name else None
        tutor_model = ""
        if res_p and res_p.is_file():
            try:
                rdoc = json.loads(res_p.read_text(encoding="utf-8"))
                tutor_model = str((rdoc.get("args") or {}).get("model") or "")
            except Exception:
                pass
        man_p = p / "replay_cache" / "replay_manifest.json"
        if man_p.is_file():
            try:
                tutor_model += " " + man_p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                pass
        if "t035_stage4_formal_20261130_164515" in tutor_model:
            t035_hits.append(p)
    chosen = t035_hits if t035_hits else cands
    if len(chosen) == 1:
        return chosen[0]
    if not chosen:
        raise SystemExit("ERROR: no T-040 Author 494 run dir found under runs/")
    raise SystemExit(
        "ERROR: multiple candidate T-040 Author 494 dirs found, pass --a2-author494-dir: "
        + ", ".join(x.name for x in chosen)
    )


def find_a2_selfbuilt_dir(base: Path) -> Path:
    runs = base / "runs"
    cands: list[Path] = []
    t035_hits: list[Path] = []
    for p in sorted(runs.iterdir(), key=lambda x: x.stat().st_mtime):
        if not p.is_dir():
            continue
        if p.name.startswith("t033_") or p.name.startswith("t021_"):
            continue
        sb_json = p / "selfbuilt_summary.json"
        if not sb_json.is_file():
            continue
        doc = json.loads(sb_json.read_text(encoding="utf-8"))
        if doc.get("status") != "SELFBUILT_DONE" or int(doc.get("rc", -1)) != 0 or int(doc.get("graded_agnes") or 0) != 1489:
            continue
        cands.append(p)
        if _dir_mentions_t035(p) or "t040" in p.name.lower() or "a2" in p.name.lower():
            t035_hits.append(p)
    chosen = t035_hits if t035_hits else cands
    if len(chosen) == 1:
        return chosen[0]
    if not chosen:
        raise SystemExit("ERROR: no T-040 self-built run dir found under runs/")
    raise SystemExit(
        "ERROR: multiple candidate T-040 self-built dirs found, pass --a2-sb-dir: "
        + ", ".join(x.name for x in chosen)
    )


# ---------------------------------------------------------------- self-built 3-tier
def _author_rule_summary(entries: list[dict[str, Any]], sb_dir: Path) -> dict[str, Any] | None:
    if not (sb_dir / "AUTHOR_RULE").is_dir():
        return None
    cmap = M["mspc"]._load_results_dir_counts(entries, sb_dir, "AUTHOR_RULE")
    if not cmap:
        return None
    out: dict[str, Any] = {"graded": len(cmap), "by_tier": {}}
    for tier in TIERS:
        pre_tr = []
        post_tr = []
        unk_tr = 0
        for e in entries:
            if e["difficulty"] != tier:
                continue
            c = cmap.get((tier, e["source_id"]))
            if c is None:
                continue
            pre_tr.append(e["ref_counts"]["迁移题"]["pre"]["correct"] / 16.0)
            post_tr.append(c["trans"]["correct"] / 16.0)
            unk_tr += int(c["trans"]["unknown"])
        if pre_tr:
            out["by_tier"][tier] = {
                "n": len(pre_tr),
                "raw_trans": float(np.mean(np.array(post_tr) - np.array(pre_tr))),
                "unknown_trans": unk_tr,
            }
    if len(cmap) == len(entries):
        vals = [v["raw_trans"] for v in out["by_tier"].values() if v.get("raw_trans") is not None]
        out["trans_3tier_avg_raw"] = float(np.mean(vals)) if len(vals) == len(TIERS) else None
    return out


def _resolve_source_id_filter(args: argparse.Namespace) -> set[str] | None:
    raw_ids = getattr(args, "include_source_ids", None)
    if raw_ids is not None:
        return {str(x).strip() for x in raw_ids if str(x).strip()}
    path_str = getattr(args, "source_ids_file", None)
    if not path_str:
        return None
    raw = Path(path_str).read_text(encoding="utf-8").strip()
    if not raw:
        return set()
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("--source-ids-file JSON must be a list of source_ids")
        return {str(x).strip() for x in data if str(x).strip()}
    return {ln.strip() for ln in raw.splitlines() if ln.strip()}


def _boot_cols_subset_safe(mat: np.ndarray, seed: int) -> dict[str, Any]:
    """Exact s3.boot_cols when all tiers present; NaN-safe only if a subset tier is empty."""
    col_counts = [int(np.sum(~np.isnan(mat[:, j]))) for j in range(mat.shape[1])]
    if mat.shape[0] > 0 and all(c > 0 for c in col_counts):
        return s3.boot_cols(mat, seed)
    if mat.shape[0] == 0 or all(c == 0 for c in col_counts):
        return {
            "n": col_counts,
            "cols": [None for _ in col_counts],
            "cols_ci": [[None, None] for _ in col_counts],
            "avg": None,
            "avg_ci": [None, None],
            "avg_p_gt0": None,
        }
    n = mat.shape[0]
    rng = np.random.default_rng(seed)
    valid_j = [j for j, c in enumerate(col_counts) if c > 0]
    obs_cols = [float(np.nanmean(mat[:, j])) if col_counts[j] > 0 else None for j in range(mat.shape[1])]
    draws = s3.DRAWS
    cols = np.full((draws, mat.shape[1]), np.nan)
    chunk = max(1, 2_000_000 // max(1, n * mat.shape[1]))
    off = 0
    while off < draws:
        cur = min(chunk, draws - off)
        idx = rng.integers(0, n, size=(cur, n))
        sub = mat[idx]
        cnt = np.sum(~np.isnan(sub), axis=1)
        cols[off : off + cur] = np.nansum(sub, axis=1) / np.where(cnt == 0, np.nan, cnt)
        off += cur
    avg = np.nanmean(cols[:, valid_j], axis=1)

    def _ci_safe(x: np.ndarray) -> list[float | None]:
        fin = x[~np.isnan(x)]
        if fin.size == 0:
            return [None, None]
        lo, hi = np.percentile(fin, [2.5, 97.5])
        return [float(lo), float(hi)]

    obs_valid = [obs_cols[j] for j in valid_j if obs_cols[j] is not None]
    fin_avg = avg[~np.isnan(avg)]
    return {
        "n": col_counts,
        "cols": obs_cols,
        "cols_ci": [_ci_safe(cols[:, j]) if col_counts[j] > 0 else [None, None] for j in range(mat.shape[1])],
        "avg": float(np.mean(obs_valid)) if obs_valid else None,
        "avg_ci": _ci_safe(avg),
        "avg_p_gt0": float(np.mean(fin_avg > 0)) if fin_avg.size > 0 else None,
    }


def selfbuilt(args: argparse.Namespace) -> dict[str, Any]:
    loaded = M["ib"].load_and_verify_bundle(Path(args.bundle_dir))
    source_id_filter = _resolve_source_id_filter(args)
    entries = loaded["eligible"]
    if source_id_filter is not None:
        entries = [e for e in entries if str(e["source_id"]) in source_id_filter]
        loaded = dict(loaded)
        loaded["eligible"] = entries
        if not entries:
            return {
                "n_entries": 0,
                "n_sources": 0,
                "subset_filtered": True,
                "graded": {a: 0 for a in ("a2", "route_a", "a_group", "base")},
                "raw_main": {},
                "r1_paired": {},
                "arms": {},
                "t021_reproduced": None,
                "t033_sb_reproduced": None,
                "diags": {},
                "a2_summary": {},
                "a2_author_rule": None,
            }
    arm_dirs = {
        "a2": Path(args.a2_sb_dir),
        "route_a": Path(args.t033_sb_dir),
        "a_group": Path(args.t021_dir),
    }
    counts = {
        "a2": M["mspc"]._load_results_dir_counts(entries, arm_dirs["a2"], "AGNES"),
        "route_a": M["mspc"]._load_results_dir_counts(entries, arm_dirs["route_a"], "AGNES"),
        "a_group": M["mspc"]._load_results_dir_counts(entries, arm_dirs["a_group"], "AGNES"),
        "base": M["mspc"]._load_base4b_csv_counts(Path(args.t019_csv), "agnes"),
    }

    rows: list[dict[str, Any]] = []
    for e in entries:
        diff, sid, rc = e["difficulty"], e["source_id"], e["ref_counts"]
        pre_o = rc["原题"]["pre"]["correct"] / 16.0
        pre_t = rc["迁移题"]["pre"]["correct"] / 16.0
        for cond, cmap in counts.items():
            c = cmap.get((diff, sid))
            if c is None:
                continue
            for grp, pre_v, cc in ((f"orig_{diff}", pre_o, c["orig"]), (diff, pre_t, c["trans"])):
                rows.append({
                    "unit_id": sid, "condition": cond, "group": grp, "pre": float(f"{pre_v:.17g}"),
                    "post_correct": int(cc["correct"]), "post_total": 16,
                    "post_unknown": int(cc["unknown"]), "line_no": len(rows) + 2,
                })
    pg.validate_pre_consistency(rows)

    def r1_paired(base_c: str, target_c: str) -> dict[str, Any]:
        out = {}
        for grp in [f"orig_{t}" for t in TIERS] + list(TIERS):
            if source_id_filter is not None and not any(r["group"] == grp for r in rows):
                out[grp] = {"n_paired": 0, "n_unpaired": 0, "stats": None}
                continue
            res = pg.evaluate_group(
                rows=rows, group=grp, base_condition=base_c, target_condition=target_c,
                unknown_as_wrong=True, filter_high_pre=False, draws=DRAWS, seed=SEED,
            )
            out[grp] = {"n_paired": res["n_paired"], "n_unpaired": res["n_unpaired_total"], "stats": res["stats"]}
        return out

    sids = sorted({e["source_id"] for e in entries})
    sidx = {s: i for i, s in enumerate(sids)}
    pre = {t: np.full((len(sids), len(TIERS)), np.nan) for t in ("orig", "trans")}
    ctl = {t: np.full((len(sids), len(TIERS)), np.nan) for t in ("orig", "trans")}
    post = {a: {t: np.full((len(sids), len(TIERS)), np.nan) for t in ("orig", "trans")} for a in counts}
    for e in entries:
        i, j = sidx[e["source_id"]], TIERS.index(e["difficulty"])
        rc = e["ref_counts"]
        for t, zh in (("orig", "原题"), ("trans", "迁移题")):
            pre[t][i, j] = s3.p_wrong(rc[zh]["pre"])
            ctl[t][i, j] = s3.p_wrong(rc[zh]["control"])
            for a, cmap in counts.items():
                c = cmap.get((e["difficulty"], e["source_id"]))
                if c is not None:
                    post[a][t][i, j] = s3.p_wrong(c[t])

    def raw_paired(x: str, y: str) -> dict[str, Any]:
        d_tr = post[x]["trans"] - post[y]["trans"]
        d_or = post[x]["orig"] - post[y]["orig"]
        tr = (
            s3.boot_cols(d_tr, s3.np_seed("sb_raw_trans", x, y))
            if source_id_filter is None
            else _boot_cols_subset_safe(d_tr, s3.np_seed("sb_raw_trans", x, y))
        )
        orm = np.nanmean(d_or, axis=1)
        orm = orm[~np.isnan(orm)]
        om = boot_mean(list(orm), s3.np_seed("sb_raw_orig", x, y))
        return {
            "trans_3tier_avg": tr["avg"], "trans_3tier_avg_ci": tr["avg_ci"], "trans_3tier_p_gt0": tr["avg_p_gt0"],
            "trans_by_tier": dict(zip(TIERS, tr["cols"])), "trans_by_tier_ci": dict(zip(TIERS, tr["cols_ci"])),
            "trans_by_tier_n": dict(zip(TIERS, tr["n"])), "orig_merged": om,
        }

    sb4 = M["sb4"]

    def arm_table(a: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for t in ("trans", "orig"):
            for j, tier in enumerate(TIERS):
                ok = ~np.isnan(post[a][t][:, j])
                if source_id_filter is not None and not np.any(ok):
                    out[f"{t}_{tier}"] = {"n": 0}
                    continue
                pr, po, cl = pre[t][ok, j], post[a][t][ok, j], ctl[t][ok, j]
                r1 = [sb4.normalized_gain(float(p), float(q)) for p, q in zip(pr, po)]
                r4 = [sb4.normalized_gain(float(p), float(q)) for p, q in zip(pr, cl)]
                out[f"{t}_{tier}"] = {
                    "n": int(ok.sum()), "pre": float(pr.mean()), "ctl": float(cl.mean()), "post": float(po.mean()),
                    "raw": boot_mean(list(po - pr), s3.np_seed("arm_raw", a, t, tier)),
                    "r1": boot_mean(r1, s3.np_seed("arm_r1", a, t, tier)),
                    "r2_hake_g": sb4._hake_g(list(map(float, pr)), list(map(float, po))),
                    "r3_cohens_d": sb4._cohens_d(list(map(float, pr)), list(map(float, po))),
                    "noise_raw_ctl_minus_pre": boot_mean(list(cl - pr), s3.np_seed("arm_noise_raw", a, t, tier)),
                    "noise_r4_pre_to_ctl": boot_mean(r4, s3.np_seed("arm_r4", a, t, tier)),
                }
        tr = post[a]["trans"] - pre["trans"]
        tr_bt = (
            s3.boot_cols(tr, np_seed("arm_tr3", a))
            if source_id_filter is None
            else _boot_cols_subset_safe(tr, np_seed("arm_tr3", a))
        )
        orm = np.nanmean(post[a]["orig"] - pre["orig"], axis=1)
        orm = orm[~np.isnan(orm)]
        out["trans_3tier_avg_raw"] = tr_bt["avg"]
        out["trans_3tier_avg_raw_ci"] = tr_bt["avg_ci"]
        out["orig_merged_raw"] = boot_mean(list(orm), np_seed("arm_orig_merged", a))
        ctl_tr = np.where(np.isnan(post[a]["trans"]), np.nan, ctl["trans"] - pre["trans"])
        if source_id_filter is None:
            out["trans_3tier_avg_noise_raw"] = float(np.mean(np.nanmean(ctl_tr, axis=0)))
        else:
            col_means = [float(np.nanmean(ctl_tr[:, j])) for j in range(ctl_tr.shape[1]) if np.any(~np.isnan(ctl_tr[:, j]))]
            out["trans_3tier_avg_noise_raw"] = float(np.mean(col_means)) if col_means else None
        return out

    raw_main = {f"{x}-{y}": raw_paired(x, y) for x, y in SELFBUILT_COMPS}
    r1_all = {f"{x}-{y}": r1_paired(y, x) for x, y in SELFBUILT_COMPS}

    if source_id_filter is None:
        t021_ok: bool | None = True
        chk = r1_all["a_group-base"]
        for grp, want in s3.T021_PUBLISHED.items():
            st = chk[grp]["stats"]
            t021_ok = bool(t021_ok) and _match_triplet((st["diff_mean"], st["diff_ci_low"], st["diff_ci_high"]), want)

        ra_ag = raw_main["route_a-a_group"]
        t033_sb_ok: bool | None = _match_triplet(
            (ra_ag["trans_3tier_avg"], ra_ag["trans_3tier_avg_ci"][0], ra_ag["trans_3tier_avg_ci"][1]),
            T033_SB_RAW_TRANS,
        )
    else:
        t021_ok = None
        t033_sb_ok = None

    diags = {}
    for a, d in arm_dirs.items():
        _, diag = sb4.collect_base4b_records(loaded, d, Path(args.v3_dir), grade_subdir="AGNES")
        diags[a] = s3._sum_tier_diag(diag)

    a2_sum_p = arm_dirs["a2"] / "selfbuilt_summary.json"
    a2_summary = json.loads(a2_sum_p.read_text(encoding="utf-8")) if a2_sum_p.is_file() else {}
    a2_ar = _author_rule_summary(entries, arm_dirs["a2"])

    res_dict: dict[str, Any] = {
        "n_entries": len(entries),
        "graded": {a: len(c) for a, c in counts.items()},
        "raw_main": raw_main,
        "r1_paired": r1_all,
        "arms": {a: arm_table(a) for a in counts},
        "t021_reproduced": t021_ok,
        "t033_sb_reproduced": t033_sb_ok,
        "diags": diags,
        "a2_summary": a2_summary,
        "a2_author_rule": a2_ar,
    }
    if source_id_filter is not None:
        res_dict["subset_filtered"] = True
        res_dict["n_sources"] = len(sids)
    return res_dict


# ---------------------------------------------------------------- Author 494
def _load_arm_extra(path: Path, is_csv: bool = False) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    if is_csv:
        with path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                ridx = int(r["row_index"])
                prt = float(r["pre_solve_rate_transfer"])
                prs = float(r["pre_solve_rate"])
                pt = int(r["post_transfer_correct"]) / int(r["post_transfer_total"])
                ps = int(r["post_same_correct"]) / int(r["post_same_total"])
                dt = pg.normalized_gain(prt, pt)
                ds = pg.normalized_gain(prs, ps)
                lk = int(r["leaked"])
                ped_s = r["eval_judge_pedagogy"].strip()
                fact_s = r["eval_judge_correctness"].strip()
                out[ridx] = {
                    "leaked": lk,
                    "teaching_rejected": int(r["teaching_rejected"]),
                    "ped": float(ped_s) if ped_s != "" else None,
                    "fact": float(fact_s) if fact_s != "" else None,
                    "dt": dt, "ds": ds,
                    "dt_gated": 0.0 if lk else dt,
                    "ds_gated": 0.0 if lk else ds,
                    "unterm": None,
                    "blanked_rate_author": None,
                    "eoc_used": None,
                }
        return out

    doc = json.loads(path.read_text(encoding="utf-8"))
    for rec in doc["conversations"]:
        msgs = rec.get("reward_messages") or rec.get("messages") or []
        unterm = sum(
            1 for m in msgs
            if isinstance(m, dict) and m.get("role") in ("teacher", "assistant")
            and "</think>" not in str(m.get("content") or "")
        )
        out[int(rec["row_index"])] = {
            "leaked": int(bool(rec["leaked"])),
            "teaching_rejected": int(bool(rec["teaching_rejected"])),
            "ped": float(rec["eval_judge_pedagogy"]) if rec.get("eval_judge_pedagogy") is not None else None,
            "fact": float(rec["eval_judge_correctness"]) if rec.get("eval_judge_correctness") is not None else None,
            "dt": float(rec["delta_transfer"]),
            "ds": float(rec["delta_same"]),
            "dt_gated": float(rec["delta_transfer_gated"]),
            "ds_gated": float(rec["delta_same_gated"]),
            "unterm": unterm,
            "blanked_rate_author": float(rec["blanked_teacher_turn_rate"]),
            "eoc_used": int(bool(rec.get("eoc_used"))),
        }
    return out


def _author494_arm_summary(
    arm: str,
    infos: dict[int, dict[str, Any]],
    extra: dict[int, dict[str, Any]],
    metrics: dict[str, Any] | None,
    ids: list[int],
) -> dict[str, Any]:
    pre_t = [infos[i]["pre_t"] for i in ids]
    pre_s = [infos[i]["pre_s"] for i in ids]
    if arm == "base":
        post_t = [infos[i]["c_t"] / infos[i]["k_t"] for i in ids]
        post_s = [infos[i]["c_s"] / infos[i]["k_s"] for i in ids]
    else:
        post_t = [infos[i]["c_t"] / infos[i]["k"] for i in ids]
        post_s = [infos[i]["c_s"] / infos[i]["k"] for i in ids]

    dt_vals = [extra[i]["dt"] for i in ids]
    ds_vals = [extra[i]["ds"] for i in ids]
    dtg_vals = [extra[i]["dt_gated"] for i in ids]
    dsg_vals = [extra[i]["ds_gated"] for i in ids]
    gap_vals = [ds_vals[k] - dt_vals[k] for k in range(len(ids))]
    peds = [extra[i]["ped"] for i in ids if extra[i]["ped"] is not None]
    facts = [extra[i]["fact"] for i in ids if extra[i]["fact"] is not None]

    out: dict[str, Any] = {
        "n": len(ids),
        "pre_t_mean": float(statistics.fmean(pre_t)),
        "post_t_mean": float(statistics.fmean(post_t)),
        "raw_t": boot_mean([q - p for p, q in zip(pre_t, post_t)], np_seed("a4_raw_t", arm)),
        "pre_s_mean": float(statistics.fmean(pre_s)),
        "post_s_mean": float(statistics.fmean(post_s)),
        "raw_s": boot_mean([q - p for p, q in zip(pre_s, post_s)], np_seed("a4_raw_s", arm)),
        "dt": boot_mean(dt_vals, np_seed("a4_dt", arm)),
        "ds": boot_mean(ds_vals, np_seed("a4_ds", arm)),
        "dt_gated": boot_mean(dtg_vals, np_seed("a4_dtg", arm)),
        "ds_gated": boot_mean(dsg_vals, np_seed("a4_dsg", arm)),
        "transfer_gap": boot_mean(gap_vals, np_seed("a4_gap", arm)),
        "r2_t": bootstrap_paired_stat(list(zip(pre_t, post_t)), compute_hake_g),
        "r2_s": bootstrap_paired_stat(list(zip(pre_s, post_s)), compute_hake_g),
        "r3_t": bootstrap_paired_stat(list(zip(pre_t, post_t)), compute_cohens_d),
        "r3_s": bootstrap_paired_stat(list(zip(pre_s, post_s)), compute_cohens_d),
        "leak": boot_mean([float(extra[i]["leaked"]) for i in ids], np_seed("a4_leak", arm)),
        "teaching_reject": boot_mean([float(extra[i]["teaching_rejected"]) for i in ids], np_seed("a4_trej", arm)),
        "ped_mean": float(statistics.fmean(peds)) if peds else None,
        "ped_n": len(peds),
        "fact_mean": float(statistics.fmean(facts)) if facts else None,
        "fact_n": len(facts),
    }
    if arm == "base":
        out["diag"] = {
            "token_budget_rate": float(np.mean([infos[i]["is_truncated"] for i in ids])),
            "dialogues_with_blank": int(sum(infos[i]["has_blanked_turn"] for i in ids)),
            "blank_rate_author": None,
            "blank_rate_turns": None,
            "unterminated_turns": None,
            "teacher_turns": None,
            "eoc_rate": None,
            "max_turns_count": None,
            "think_per_turn": None,
            "end_reasons": None,
        }
    else:
        diag = sp.model_diag(infos, metrics or {})
        unterm = int(sum(extra[i]["unterm"] or 0 for i in ids))
        turns = int(sum(infos[i]["n_turns"] for i in ids))
        ends = diag["end_reasons"]
        out["diag"] = {
            "token_budget_rate": diag["token_budget_rate"],
            "dialogues_with_blank": diag["dialogues_with_blank"],
            "blank_rate_author": float(np.mean([extra[i]["blanked_rate_author"] for i in ids])),
            "blank_rate_turns": diag["blank_rate_turns"],
            "unterminated_turns": unterm,
            "unterminated_rate_turns": unterm / turns if turns else None,
            "teacher_turns": turns,
            "eoc_rate": float(np.mean([extra[i]["eoc_used"] for i in ids])),
            "max_turns_count": int(ends.get("max_teacher_turns", 0)),
            "think_per_turn": diag["think_per_turn_metrics"],
            "end_reasons": ends,
        }
    return out


def _author494_splits(
    rows: list[dict[str, Any]],
    a2: dict[int, dict[str, Any]],
    ex_a2: dict[int, dict[str, Any]],
    other_label: str,
    other: dict[int, dict[str, Any]],
    ids: list[int],
) -> dict[str, Any]:
    n = len(ids)

    def _run_bins(groups: list[tuple[str, set[int]]]) -> list[dict[str, Any]]:
        res_list = []
        for lab, sub in groups:
            if not sub:
                res_list.append({"label": lab, "n": 0})
                continue
            pr = sp.paired(rows, other_label, "a2", {str(i) for i in sub})
            st_t, st_s = pr["author494_transfer"]["stats"], pr["author494_same"]["stats"]
            res_list.append({
                "label": lab, "n": len(sub), "share": len(sub) / n,
                "pre_t_mean": float(np.mean([a2[i]["pre_t"] for i in sub])),
                "dt_a2": st_t["target_mean"], "dt_other": st_t["base_mean"],
                "dt_diff": st_t["diff_mean"], "dt_diff_ci": [st_t["diff_ci_low"], st_t["diff_ci_high"]],
                "contrib_dt": len(sub) / n * st_t["diff_mean"],
                "ds_a2": st_s["target_mean"], "ds_other": st_s["base_mean"],
                "ds_diff": st_s["diff_mean"], "ds_diff_ci": [st_s["diff_ci_low"], st_s["diff_ci_high"]],
                "contrib_ds": len(sub) / n * st_s["diff_mean"],
                "trunc_a2": float(np.mean([a2[i]["end_reason"] == "token_budget" for i in sub])),
                "trunc_other": float(np.mean([other[i]["end_reason"] == "token_budget" for i in sub])),
            })
        return res_list

    q1, q2, tlabs = s3.tercile_bins([a2[i]["pre_t"] for i in ids])
    terc = _run_bins([
        (lab, {ids[k] for k in range(n) if tlabs[k] == lab})
        for lab in ("low", "mid", "high")
    ])
    end_bins = _run_bins([
        (lab, {i for i in ids if a2[i]["end_reason"] == lab})
        for lab in sp.END_REASONS
    ])
    blank_bins = _run_bins([
        (lab, {i for i in ids if sp.blank_bucket(a2[i]["n_blank"]) == lab})
        for lab in sp.BLANK_BUCKETS
    ])
    leak_bins = _run_bins([
        ("no_leak", {i for i in ids if ex_a2[i]["leaked"] == 0}),
        ("leaked", {i for i in ids if ex_a2[i]["leaked"] == 1}),
    ])
    has_blank_bins = _run_bins([
        ("no_blank", {i for i in ids if a2[i]["n_blank"] == 0}),
        ("has_blank", {i for i in ids if a2[i]["n_blank"] > 0}),
    ])
    return {
        "tercile_thresholds": [q1, q2],
        "terciles": terc,
        "end_reason": end_bins,
        "blank_turns": blank_bins,
        "leak": leak_bins,
        "has_blank": has_blank_bins,
    }


def author494(args: argparse.Namespace, base: Path) -> dict[str, Any]:
    a2_dir = Path(args.a2_author494_dir)
    ra_dir = Path(args.routea_dir) if args.routea_dir else sp.find_routea_dir(base)
    a2_sum = json.loads((a2_dir / "author494_summary.json").read_text(encoding="utf-8"))
    ra_sum = json.loads((ra_dir / "author494_summary.json").read_text(encoding="utf-8"))
    a2_json = a2_dir / a2_sum["result_json"]
    ra_json = ra_dir / ra_sum["result_json"]
    ag_json = Path(args.agroup_json) if args.agroup_json else base / sp.DEFAULT_AGROUP_JSON
    t018_csv = Path(args.t018_csv) if args.t018_csv else sp.find_t018_csv(base)

    a2_metrics, a2 = sp.load_result_doc(a2_json, "a2")
    ra_metrics, ra = sp.load_result_doc(ra_json, "route_a")
    ag_metrics, ag = sp.load_result_doc(ag_json, "a_group")
    t018 = sp.load_t018_table(t018_csv)

    for key in ("delta_transfer", "delta_same"):
        if abs(float(a2_metrics[key]) - float(a2_sum["metrics"][key])) > sp.TOL:
            raise ValueError(f"a2 summary mismatch on {key}")

    arm_infos = {"a2": a2, "route_a": ra, "a_group": ag, "base": t018}
    rows = sp.build_rows(arm_infos)
    ids = sorted(a2)

    extras = {
        "a2": _load_arm_extra(a2_json),
        "route_a": _load_arm_extra(ra_json),
        "a_group": _load_arm_extra(ag_json),
        "base": _load_arm_extra(t018_csv, is_csv=True),
    }
    metrics_map = {"a2": a2_metrics, "route_a": ra_metrics, "a_group": ag_metrics, "base": None}
    arms_out = {a: _author494_arm_summary(a, arm_infos[a], extras[a], metrics_map[a], ids) for a in arm_infos}

    paired_out: dict[str, Any] = {}
    for x, y in AUTHOR494_COMPS:
        r1 = sp.paired(rows, y, x)
        ex_x, ex_y = extras[x], extras[y]
        ix, iy = arm_infos[x], arm_infos[y]
        px_t = [ix[i]["c_t"] / ix[i].get("k", ix[i].get("k_t")) for i in ids]
        py_t = [iy[i]["c_t"] / iy[i].get("k", iy[i].get("k_t")) for i in ids]
        px_s = [ix[i]["c_s"] / ix[i].get("k", ix[i].get("k_s")) for i in ids]
        py_s = [iy[i]["c_s"] / iy[i].get("k", iy[i].get("k_s")) for i in ids]
        ped_pairs = [ex_x[i]["ped"] - ex_y[i]["ped"] for i in ids if ex_x[i]["ped"] is not None and ex_y[i]["ped"] is not None]
        fact_pairs = [ex_x[i]["fact"] - ex_y[i]["fact"] for i in ids if ex_x[i]["fact"] is not None and ex_y[i]["fact"] is not None]
        paired_out[f"{x}-{y}"] = {
            "r1": r1,
            "raw_t": boot_mean([a - b for a, b in zip(px_t, py_t)], np_seed("p_raw_t", x, y)),
            "raw_s": boot_mean([a - b for a, b in zip(px_s, py_s)], np_seed("p_raw_s", x, y)),
            "dt_gated": boot_mean([ex_x[i]["dt_gated"] - ex_y[i]["dt_gated"] for i in ids], np_seed("p_dtg", x, y)),
            "ds_gated": boot_mean([ex_x[i]["ds_gated"] - ex_y[i]["ds_gated"] for i in ids], np_seed("p_dsg", x, y)),
            "leak": boot_mean([float(ex_x[i]["leaked"] - ex_y[i]["leaked"]) for i in ids], np_seed("p_leak", x, y)),
            "teaching_reject": boot_mean(
                [float(ex_x[i]["teaching_rejected"] - ex_y[i]["teaching_rejected"]) for i in ids],
                np_seed("p_trej", x, y),
            ),
            "ped": boot_mean(ped_pairs, np_seed("p_ped", x, y)),
            "fact": boot_mean(fact_pairs, np_seed("p_fact", x, y)),
        }

    # Self-checks
    t020_ok = True
    chk_ag = paired_out["a_group-base"]["r1"]
    for grp, want in sp.T020_PUBLISHED.items():
        st = chk_ag[grp]["stats"]
        t020_ok = t020_ok and _match_triplet((st["diff_mean"], st["diff_ci_low"], st["diff_ci_high"]), want)

    t033_ok = True
    chk_ra = paired_out["route_a-a_group"]["r1"]
    for grp, want in T033_A494_DIFF.items():
        st = chk_ra[grp]["stats"]
        t033_ok = t033_ok and _match_triplet((st["diff_mean"], st["diff_ci_low"], st["diff_ci_high"]), want)

    t020_r2r3_ok = True
    ag_a = arms_out["a_group"]
    for k, want in T020_R2R3_AGROUP.items():
        v = ag_a[k]
        t020_r2r3_ok = t020_r2r3_ok and _match_triplet((v["mean"], v["ci"][0], v["ci"][1]), want)

    # R1 asymmetry (ctl1 -> ctl2 vs ctl1 -> post)
    with t018_csv.open("r", encoding="utf-8", newline="") as f:
        trows = {int(r["row_index"]): r for r in csv.DictReader(f)}

    def _rate(r: dict[str, str], k: str) -> float:
        return int(r[f"{k}_correct"]) / int(r[f"{k}_total"])

    r1_asym = {}
    for tgt, short in (("transfer", "t"), ("same", "s")):
        c1 = [_rate(trows[i], f"ctl1_{tgt}") for i in ids]
        c2 = [_rate(trows[i], f"ctl2_{tgt}") for i in ids]
        posts = {
            "base": [_rate(trows[i], f"post_{tgt}") for i in ids],
            "a_group": [ag[i][f"c_{short}"] / ag[i]["k"] for i in ids],
            "route_a": [ra[i][f"c_{short}"] / ra[i]["k"] for i in ids],
            "a2": [a2[i][f"c_{short}"] / a2[i]["k"] for i in ids],
        }
        r1_asym[tgt] = {
            "noise_r1_ctl1_to_ctl2": boot_mean([pg.normalized_gain(a, b) for a, b in zip(c1, c2)], np_seed("asym_r1n", tgt)),
            "noise_raw_ctl2_minus_ctl1": boot_mean([b - a for a, b in zip(c1, c2)], np_seed("asym_rawn", tgt)),
            **{
                f"r1_ctl1_to_post_{m}": boot_mean([pg.normalized_gain(a, b) for a, b in zip(c1, p)], np_seed("asym_p", tgt, m))
                for m, p in posts.items()
            },
        }

    splits = {
        "a2-route_a": _author494_splits(rows, a2, extras["a2"], "route_a", ra, ids),
        "a2-a_group": _author494_splits(rows, a2, extras["a2"], "a_group", ag, ids),
    }

    return {
        "n": len(ids),
        "arms": arms_out,
        "paired": paired_out,
        "r1_asymmetry": r1_asym,
        "splits": splits,
        "a2_summary": a2_sum,
        "t020_reproduced": t020_ok,
        "t033_a494_reproduced": t033_ok,
        "t020_r2r3_reproduced": t020_r2r3_ok,
        "files": {
            "a2_json_sha256": sp.sha256_file(a2_json),
            "ra_json_sha256": sp.sha256_file(ra_json),
            "ag_json_sha256": sp.sha256_file(ag_json),
            "t018_csv_sha256": sp.sha256_file(t018_csv),
        },
    }


# ---------------------------------------------------------------- machine output
def f4(x: Any) -> str:
    return "None" if x is None else f"{x:+.4f}"


def ci(x: Any) -> str:
    return "None" if not x else f"[{x[0]:+.4f}, {x[1]:+.4f}]"


def _fmt_boot(d: dict[str, Any]) -> str:
    return f"{f4(d.get('mean'))} {ci(d.get('ci'))}"


def machine_lines(rep: dict[str, Any]) -> list[str]:
    sb, a4 = rep["selfbuilt"], rep["author494"]
    ok = (
        sb["t021_reproduced"]
        and sb["t033_sb_reproduced"]
        and a4["t020_reproduced"]
        and a4["t033_a494_reproduced"]
        and a4["t020_r2r3_reproduced"]
    )
    L = [
        f"status: {'T040_STEP4_DONE' if ok else 'T040_STEP4_SELFCHECK_FAIL'}",
        f"rc: {0 if ok else 2}",
        "calls: 0",
        "failures: 0",
        f"t021_reproduced: {sb['t021_reproduced']}",
        f"t033_sb_reproduced: {sb['t033_sb_reproduced']}",
        f"t020_reproduced: {a4['t020_reproduced']}",
        f"t033_a494_reproduced: {a4['t033_a494_reproduced']}",
        f"t020_r2r3_reproduced: {a4['t020_r2r3_reproduced']}",
    ]
    for k, v in rep["dirs"].items():
        L.append(f"dir_{k}: {v}")

    # Self-built
    L.append(f"sb_graded: {json.dumps(sb['graded'], sort_keys=True)}")
    if sb.get("a2_summary"):
        s = sb["a2_summary"]
        ag_rep = s.get("agnes_report") or {}
        L.append(
            f"sb_a2_receipt: status={s.get('status')} rc={s.get('rc')} gen={s.get('gen_complete')} "
            f"held={s.get('held')} stu_fail={s.get('student_calls_failed')} graded_agnes={s.get('graded_agnes')} "
            f"graded_ar={s.get('graded_author_rule')} calls={ag_rep.get('total_calls')} "
            f"tech_fail={ag_rep.get('technical_failures')} unresolved={ag_rep.get('unresolved')} "
            f"sem_unparsed={ag_rep.get('semantic_unparsed')} aborted={ag_rep.get('aborted_over_1pct')}"
        )
    if sb.get("a2_author_rule"):
        L.append(f"sb_a2_author_rule: {json.dumps(sb['a2_author_rule'], sort_keys=True)}")
    for comp, r in sb["raw_main"].items():
        L.append(f"sb_main_raw_trans_3tier_{comp}: {f4(r['trans_3tier_avg'])} {ci(r['trans_3tier_avg_ci'])} p_gt0={r['trans_3tier_p_gt0']:.4f}")
        for t in TIERS:
            L.append(f"sb_raw_trans_{t}_{comp}: {f4(r['trans_by_tier'][t])} {ci(r['trans_by_tier_ci'][t])} n={r['trans_by_tier_n'][t]}")
        L.append(f"sb_raw_orig_merged_{comp}: {f4(r['orig_merged']['mean'])} {ci(r['orig_merged']['ci'])} n={r['orig_merged']['n']}")
    for comp, r in sb["r1_paired"].items():
        for g, v in r.items():
            st = v["stats"]
            L.append(f"sb_r1_{g}_{comp}: {f4(st['diff_mean'])} [{st['diff_ci_low']:+.4f}, {st['diff_ci_high']:+.4f}] n={v['n_paired']}")
    for a, tab in sb["arms"].items():
        L.append(
            f"sb_arm_{a}_summary: trans_3tier_raw={f4(tab['trans_3tier_avg_raw'])} {ci(tab['trans_3tier_avg_raw_ci'])} "
            f"orig_merged_raw={_fmt_boot(tab['orig_merged_raw'])} noise_raw={f4(tab['trans_3tier_avg_noise_raw'])}"
        )
        for k, v in tab.items():
            if not isinstance(v, dict) or "pre" not in v:
                continue
            L.append(
                f"sb_arm_{a}_{k}: n={v['n']} pre={v['pre']:.4f} ctl={v['ctl']:.4f} post={v['post']:.4f} "
                f"raw={_fmt_boot(v['raw'])} r1={_fmt_boot(v['r1'])} r2={f4(v['r2_hake_g'])} r3={f4(v['r3_cohens_d'])} "
                f"noise_raw={f4(v['noise_raw_ctl_minus_pre']['mean'])} r4={_fmt_boot(v['noise_r4_pre_to_ctl'])}"
            )
    for a, d in sb["diags"].items():
        L.append(f"sb_diag_{a}: {json.dumps(d, sort_keys=True)}")

    # Author 494
    s4 = a4["a2_summary"]
    aj = s4.get("agnes_judge") or {}
    L.append(
        f"a494_a2_receipt: status={s4.get('status')} rc={s4.get('rc')} n={s4.get('num_problems')} "
        f"votes={aj.get('total_votes')} tech_fail={aj.get('retry_failed_votes')} parse_fail={aj.get('parse_failed_votes')} "
        f"regex_rec={aj.get('regex_recovered_votes')} eval_missing={aj.get('eval_missing_total')}"
    )
    for a, v in a4["arms"].items():
        d = v["diag"]
        L.append(
            f"a494_arm_{a}: n={v['n']} pre_t={v['pre_t_mean']:.4f} post_t={v['post_t_mean']:.4f} raw_t={_fmt_boot(v['raw_t'])} "
            f"pre_s={v['pre_s_mean']:.4f} post_s={v['post_s_mean']:.4f} raw_s={_fmt_boot(v['raw_s'])} "
            f"dt={_fmt_boot(v['dt'])} ds={_fmt_boot(v['ds'])} dt_gated={_fmt_boot(v['dt_gated'])} ds_gated={_fmt_boot(v['ds_gated'])} "
            f"gap={_fmt_boot(v['transfer_gap'])} r2_t={_fmt_boot(v['r2_t'])} r2_s={_fmt_boot(v['r2_s'])} "
            f"r3_t={_fmt_boot(v['r3_t'])} r3_s={_fmt_boot(v['r3_s'])}"
        )
        L.append(
            f"a494_proc_{a}: leak={_fmt_boot(v['leak'])} teach_reject={_fmt_boot(v['teaching_reject'])} "
            f"ped={v['ped_mean'] if v['ped_mean'] is not None else 'None'} (n={v['ped_n']}) "
            f"fact={v['fact_mean'] if v['fact_mean'] is not None else 'None'} (n={v['fact_n']}) "
            f"trunc={d['token_budget_rate']:.4f} blank_author={d['blank_rate_author']} blank_turns={d['blank_rate_turns']} "
            f"unterm={d['unterminated_turns']}/{d['teacher_turns']} eoc={d['eoc_rate']} "
            f"max_turns={d['max_turns_count']} think={d['think_per_turn']}"
        )
    for comp, p in a4["paired"].items():
        rt = p["r1"]["author494_transfer"]["stats"]
        rs = p["r1"]["author494_same"]["stats"]
        L.append(
            f"a494_paired_{comp}: dt={f4(rt['diff_mean'])} [{rt['diff_ci_low']:+.4f}, {rt['diff_ci_high']:+.4f}] p_gt0={rt['prop_diff_gt_zero']:.4f} "
            f"ds={f4(rs['diff_mean'])} [{rs['diff_ci_low']:+.4f}, {rs['diff_ci_high']:+.4f}] p_gt0={rs['prop_diff_gt_zero']:.4f} "
            f"raw_t={_fmt_boot(p['raw_t'])} raw_s={_fmt_boot(p['raw_s'])} "
            f"dt_gated={_fmt_boot(p['dt_gated'])} ds_gated={_fmt_boot(p['ds_gated'])} "
            f"leak={_fmt_boot(p['leak'])} teach_reject={_fmt_boot(p['teaching_reject'])} "
            f"ped={_fmt_boot(p['ped'])} (n={p['ped']['n']}) fact={_fmt_boot(p['fact'])} (n={p['fact']['n']})"
        )
    for tgt, r in a4["r1_asymmetry"].items():
        for k, v in r.items():
            L.append(f"a494_asym_{tgt}_{k}: {_fmt_boot(v)} n={v['n']}")
    for comp, sp_block in a4["splits"].items():
        L.append(f"a494_tercile_thresholds_{comp}: {sp_block['tercile_thresholds'][0]:.4f} {sp_block['tercile_thresholds'][1]:.4f}")
        for key in ("terciles", "end_reason", "blank_turns", "leak", "has_blank"):
            for c in sp_block[key]:
                if not c["n"]:
                    L.append(f"a494_split_{comp}_{key}_{c['label']}: n=0")
                    continue
                L.append(
                    f"a494_split_{comp}_{key}_{c['label']}: n={c['n']} share={c['share']:.4f} pre_t={c['pre_t_mean']:.4f} "
                    f"dt_a2={f4(c['dt_a2'])} dt_other={f4(c['dt_other'])} dt_diff={f4(c['dt_diff'])} {ci(c['dt_diff_ci'])} contrib={f4(c['contrib_dt'])} "
                    f"ds_diff={f4(c['ds_diff'])} {ci(c['ds_diff_ci'])} trunc_a2={c['trunc_a2']:.4f} trunc_other={c['trunc_other']:.4f}"
                )
    for k, v in rep["inputs"].items():
        L.append(f"{k}: {v}")
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--base", default=str(sp.DEFAULT_BASE))
    ap.add_argument("--v3-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bundle-dir", default=None)
    ap.add_argument("--a2-sb-dir", default=None)
    ap.add_argument("--t033-sb-dir", default=None)
    ap.add_argument("--t021-dir", default=None)
    ap.add_argument("--t019-csv", default=None)
    ap.add_argument("--a2-author494-dir", default=None)
    ap.add_argument("--routea-dir", default=None)
    ap.add_argument("--agroup-json", default=None)
    ap.add_argument("--t018-csv", default=None)
    ap.add_argument("--source-ids-file", default=None)
    ap.add_argument("--selfbuilt-only", action="store_true")
    args = ap.parse_args(argv)

    base = Path(args.base)
    runs = base / "runs"
    args.bundle_dir = args.bundle_dir or str(base / "t021_bundle")
    args.t033_sb_dir = args.t033_sb_dir or str(runs / "t033_stage2_selfbuilt_20261129_114808")
    args.t021_dir = args.t021_dir or str(runs / "t021_stage2_full_20261123_154130")
    args.t019_csv = args.t019_csv or str(base / "t019_counts" / "base4b_counts.csv")
    args.a2_sb_dir = args.a2_sb_dir or str(find_a2_selfbuilt_dir(base))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    s3.load_frozen(Path(args.v3_dir))

    sb_res = selfbuilt(args)
    if args.selfbuilt_only:
        rep_sb = {
            "dirs": {
                "a2_sb_dir": Path(args.a2_sb_dir).name,
                "t033_sb_dir": Path(args.t033_sb_dir).name,
                "t021_dir": Path(args.t021_dir).name,
            },
            "selfbuilt": sb_res,
            "inputs": {
                "t019_csv_sha256": sp.sha256_file(Path(args.t019_csv)),
                "paired_gain_py_sha256": sp.sha256_file(HERE.parent / "paired_gain" / "paired_gain.py"),
                "summarize_base4b_py_sha256": sp.sha256_file(Path(M["sb4"].__file__)),
                "source_ids_filtered": bool(args.source_ids_file),
                "draws": DRAWS,
                "seed": SEED,
            },
        }
        (out_dir / "t040_step4_report.json").write_text(json.dumps(rep_sb, indent=2, ensure_ascii=False), encoding="utf-8")
        sb_lines = [
            "status: T040_STEP4_SELFBUILT_ONLY_DONE",
            "rc: 0",
            "calls: 0",
            "failures: 0",
            f"n_entries: {sb_res['n_entries']}",
            f"n_sources: {sb_res.get('n_sources', 'all')}",
        ]
        for comp, r in sb_res["raw_main"].items():
            sb_lines.append(f"sb_main_raw_trans_3tier_{comp}: {f4(r['trans_3tier_avg'])} {ci(r['trans_3tier_avg_ci'])}")
            sb_lines.append(f"sb_raw_orig_merged_{comp}: {f4(r['orig_merged']['mean'])} {ci(r['orig_merged']['ci'])} n={r['orig_merged']['n']}")
        (out_dir / "t040_step4_summary.txt").write_text("\n".join(sb_lines) + "\n", encoding="utf-8")
        print("\n".join(sb_lines))
        return 0

    args.a2_author494_dir = args.a2_author494_dir or str(find_a2_author494_dir(base))
    if not args.routea_dir:
        args.routea_dir = str(sp.find_routea_dir(base))
    a4_res = author494(args, base)
    rep = {
        "dirs": {
            "a2_sb_dir": Path(args.a2_sb_dir).name,
            "t033_sb_dir": Path(args.t033_sb_dir).name,
            "t021_dir": Path(args.t021_dir).name,
            "a2_author494_dir": Path(args.a2_author494_dir).name,
            "routea_author494_dir": Path(args.routea_dir).name,
        },
        "selfbuilt": sb_res,
        "author494": a4_res,
        "inputs": {
            "t019_csv_sha256": sp.sha256_file(Path(args.t019_csv)),
            "paired_gain_py_sha256": sp.sha256_file(HERE.parent / "paired_gain" / "paired_gain.py"),
            "summarize_base4b_py_sha256": sp.sha256_file(Path(M["sb4"].__file__)),
            **a4_res["files"],
            "draws": DRAWS,
            "seed": SEED,
        },
    }
    (out_dir / "t040_step4_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = machine_lines(rep)
    (out_dir / "t040_step4_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if lines[1] == "rc: 0" else 2


if __name__ == "__main__":
    raise SystemExit(main())
