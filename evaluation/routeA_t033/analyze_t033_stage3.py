#!/usr/bin/env python3
"""T-033 stage 3: read-only CPU summary (self-built 3-tier, Author 494 extras, dev-set theta_hat).

No GPU, no Agnes. Reads finished outputs on Pro 5000 and writes aggregate numbers only:
no problem text, answers, dialogue, judge reasoning or source / row ids are printed or written.

Frozen helpers come from the kit-v3 code dir (``--v3-dir``) unchanged: ``paired_gain``,
``summarize_base4b``, ``import_bundle``, ``make_selfbuilt_paired_csv`` and
``training.routeA_reward.stage2_analysis`` (the last needs EduardoRL on PYTHONPATH).

Self-checks (rc 2 if any fails):
- self-built: A-group - base R1 per tier reproduces T-021 (paired_gain, same seed derivation);
- Author 494: A-group - base reproduces T-020 (done by the split module);
- dev set: T-024 base / A-group theta_hat means and paired diff reproduce T-024.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "paired_gain"))

import analyze_author494_split_t033 as sp  # noqa: E402
import paired_gain as pg  # noqa: E402

DRAWS = 10000
SEED = 42
TIERS = ("easy", "medium", "hard")
TOL_PUB = 5e-5
# T-021 结果 A 组 − base（R1，未决按错，paired_gain），发表到 4 位（百分数 2 位）。
T021_PUBLISHED = {
    "orig_easy": (0.3848, 0.3357, 0.4339),
    "orig_medium": (0.3645, 0.3140, 0.4148),
    "orig_hard": (0.3500, 0.3035, 0.3964),
    "easy": (0.0354, 0.0005, 0.0708),
    "medium": (0.0735, 0.0396, 0.1079),
    "hard": (0.0678, 0.0434, 0.0934),
}
# T-024 base / A 组（theta_full，全部对话）和配对差。
T024_PUBLISHED = {"base_mean": -0.182455, "a_group_mean": 0.394916, "diff": (0.577370, 0.3929, 0.7657)}

M: dict[str, Any] = {}


def load_frozen(v3: Path) -> None:
    for p in (v3, v3 / "evaluation" / "base4b_selfbuilt", v3 / "evaluation" / "agroup_selfbuilt_pro5000"):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    import import_bundle  # noqa: E402
    import make_selfbuilt_paired_csv  # noqa: E402
    import summarize_base4b  # noqa: E402

    M["ib"], M["mspc"], M["sb4"] = import_bundle, make_selfbuilt_paired_csv, summarize_base4b


def load_dev_modules() -> None:
    from training.routeA_reward import stage2_analysis, stage2_dev_sim  # noqa: E402

    M["s2a"], M["sds"] = stage2_analysis, stage2_dev_sim


def sha256_file(path: Path) -> str:
    return sp.sha256_file(path)


# ---------------------------------------------------------------- bootstrap helpers
def np_seed(*parts: Any) -> int:
    return pg.derive_seed(SEED, "t033_stage3", *parts)


def boot_cols(mat: np.ndarray, seed: int) -> dict[str, Any]:
    """Resample rows (sources); per column nan-mean; also the mean of the column means.

    ``mat`` is (n_units, n_cols) with NaN where a unit has no value in that column.
    """
    n = mat.shape[0]
    rng = np.random.default_rng(seed)
    obs_cols = np.nanmean(mat, axis=0)
    cols = np.empty((DRAWS, mat.shape[1]))
    chunk = max(1, 2_000_000 // max(1, n * mat.shape[1]))
    off = 0
    while off < DRAWS:
        cur = min(chunk, DRAWS - off)
        idx = rng.integers(0, n, size=(cur, n))
        sub = mat[idx]
        cnt = np.sum(~np.isnan(sub), axis=1)
        cols[off : off + cur] = np.nansum(sub, axis=1) / np.where(cnt == 0, np.nan, cnt)
        off += cur
    avg = cols.mean(axis=1)

    def _ci(x: np.ndarray) -> list[float]:
        lo, hi = np.nanpercentile(x, [2.5, 97.5])
        return [float(lo), float(hi)]

    return {
        "n": [int(np.sum(~np.isnan(mat[:, j]))) for j in range(mat.shape[1])],
        "cols": [float(v) for v in obs_cols],
        "cols_ci": [_ci(cols[:, j]) for j in range(mat.shape[1])],
        "avg": float(np.mean(obs_cols)),
        "avg_ci": _ci(avg),
        "avg_p_gt0": float(np.mean(avg > 0)),
    }


def boot_mean(vals: list[float], seed: int) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "ci": None}
    r = boot_cols(np.array(vals, dtype=float).reshape(-1, 1), seed)
    return {"n": r["n"][0], "mean": r["cols"][0], "ci": r["cols_ci"][0], "p_gt0": r["avg_p_gt0"]}


# ---------------------------------------------------------------- self-built 3-tier
def p_wrong(c: dict[str, int]) -> float:
    return int(c["correct"]) / 16.0


def selfbuilt(args: argparse.Namespace) -> dict[str, Any]:
    loaded = M["ib"].load_and_verify_bundle(Path(args.bundle_dir))
    entries = loaded["eligible"]
    counts = {
        "route_a": M["mspc"]._load_results_dir_counts(entries, Path(args.sb_dir), "AGNES"),
        "a_group": M["mspc"]._load_results_dir_counts(entries, Path(args.t021_dir), "AGNES"),
        "base": M["mspc"]._load_base4b_csv_counts(Path(args.t019_csv), "agnes"),
    }
    # paired_gain rows, built like make_selfbuilt_paired_csv.py (unit_id = source_id).
    rows: list[dict[str, Any]] = []
    for e in entries:
        diff, sid, rc = e["difficulty"], e["source_id"], e["ref_counts"]
        pre_o = rc["原题"]["pre"]["correct"] / 16.0
        pre_t = rc["迁移题"]["pre"]["correct"] / 16.0
        for cond, cmap in counts.items():
            c = cmap.get((diff, sid))
            if c is None:
                continue
            for grp, pre, cc in ((f"orig_{diff}", pre_o, c["orig"]), (diff, pre_t, c["trans"])):
                rows.append({
                    "unit_id": sid, "condition": cond, "group": grp, "pre": float(f"{pre:.17g}"),
                    "post_correct": int(cc["correct"]), "post_total": 16,
                    "post_unknown": int(cc["unknown"]), "line_no": len(rows) + 2,
                })
    pg.validate_pre_consistency(rows)

    def r1_paired(base: str, target: str) -> dict[str, Any]:
        out = {}
        for grp in [f"orig_{t}" for t in TIERS] + list(TIERS):
            res = pg.evaluate_group(rows=rows, group=grp, base_condition=base, target_condition=target,
                                    unknown_as_wrong=True, filter_high_pre=False, draws=DRAWS, seed=SEED)
            out[grp] = {"n_paired": res["n_paired"], "n_unpaired": res["n_unpaired_total"], "stats": res["stats"]}
        return out

    # per (source, tier) values for the raw main metric and per-arm tables
    sids = sorted({e["source_id"] for e in entries})
    sidx = {s: i for i, s in enumerate(sids)}
    pre = {t: np.full((len(sids), len(TIERS)), np.nan) for t in ("orig", "trans")}
    ctl = {t: np.full((len(sids), len(TIERS)), np.nan) for t in ("orig", "trans")}
    post = {a: {t: np.full((len(sids), len(TIERS)), np.nan) for t in ("orig", "trans")} for a in counts}
    for e in entries:
        i, j = sidx[e["source_id"]], TIERS.index(e["difficulty"])
        rc = e["ref_counts"]
        for t, zh in (("orig", "原题"), ("trans", "迁移题")):
            pre[t][i, j] = p_wrong(rc[zh]["pre"])
            ctl[t][i, j] = p_wrong(rc[zh]["control"])
            for a, cmap in counts.items():
                c = cmap.get((e["difficulty"], e["source_id"]))
                if c is not None:
                    post[a][t][i, j] = p_wrong(c[t])

    def raw_paired(x: str, y: str) -> dict[str, Any]:
        d_tr = post[x]["trans"] - post[y]["trans"]  # (post_x - pre) - (post_y - pre)
        d_or = post[x]["orig"] - post[y]["orig"]
        tr = boot_cols(d_tr, np_seed("sb_raw_trans", x, y))
        orm = np.nanmean(d_or, axis=1)  # per-source mean over the tiers it has
        orm = orm[~np.isnan(orm)]
        om = boot_mean(list(orm), np_seed("sb_raw_orig", x, y))
        return {"trans_3tier_avg": tr["avg"], "trans_3tier_avg_ci": tr["avg_ci"], "trans_3tier_p_gt0": tr["avg_p_gt0"],
                "trans_by_tier": dict(zip(TIERS, tr["cols"])), "trans_by_tier_ci": dict(zip(TIERS, tr["cols_ci"])),
                "trans_by_tier_n": dict(zip(TIERS, tr["n"])), "orig_merged": om}

    sb4 = M["sb4"]

    def arm_table(a: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for t in ("trans", "orig"):
            for j, tier in enumerate(TIERS):
                ok = ~np.isnan(post[a][t][:, j])
                pr, po, cl = pre[t][ok, j], post[a][t][ok, j], ctl[t][ok, j]
                r1 = [sb4.normalized_gain(float(p), float(q)) for p, q in zip(pr, po)]
                r4 = [sb4.normalized_gain(float(p), float(q)) for p, q in zip(pr, cl)]
                out[f"{t}_{tier}"] = {
                    "n": int(ok.sum()), "pre": float(pr.mean()), "ctl": float(cl.mean()), "post": float(po.mean()),
                    "raw": boot_mean(list(po - pr), np_seed("arm_raw", a, t, tier)),
                    "r1": boot_mean(r1, np_seed("arm_r1", a, t, tier)),
                    "r2_hake_g": sb4._hake_g(list(map(float, pr)), list(map(float, po))),
                    "r3_cohens_d": sb4._cohens_d(list(map(float, pr)), list(map(float, po))),
                    "noise_raw_ctl_minus_pre": boot_mean(list(cl - pr), np_seed("arm_noise_raw", a, t, tier)),
                    "noise_r4_pre_to_ctl": boot_mean(r4, np_seed("arm_r4", a, t, tier)),
                }
        tr = post[a]["trans"] - pre["trans"]
        out["trans_3tier_avg_raw"] = float(np.mean(np.nanmean(tr, axis=0)))
        out["trans_3tier_avg_noise_raw"] = float(np.mean(np.nanmean(np.where(np.isnan(post[a]["trans"]), np.nan, ctl["trans"] - pre["trans"]), axis=0)))
        return out

    comps = (("route_a", "a_group"), ("route_a", "base"), ("a_group", "base"))
    res = {
        "n_entries": len(entries),
        "graded": {a: len(c) for a, c in counts.items()},
        "raw_main": {f"{x}-{y}": raw_paired(x, y) for x, y in comps},
        "r1_paired": {f"{x}-{y}": r1_paired(y, x) for x, y in comps},
        "arms": {a: arm_table(a) for a in counts},
    }
    ok = True
    chk = res["r1_paired"]["a_group-base"]
    for grp, (m, lo, hi) in T021_PUBLISHED.items():
        st = chk[grp]["stats"]
        ok = ok and abs(st["diff_mean"] - m) <= TOL_PUB and abs(st["diff_ci_low"] - lo) <= TOL_PUB and abs(st["diff_ci_high"] - hi) <= TOL_PUB
    res["t021_reproduced"] = ok
    # A-group dialogue diagnostics from its own run dir (frozen collector, counts only)
    _, diag = sb4.collect_base4b_records(loaded, Path(args.t021_dir), Path(args.v3_dir), grade_subdir="AGNES")
    res["a_group_diag"] = _sum_tier_diag(diag)
    return res


def _sum_tier_diag(diag: dict[str, Any]) -> dict[str, Any]:
    tot: dict[str, int] = {}
    for d in (diag.get("per_tier") or {}).values():
        for k, v in d.items():
            tot[k] = tot.get(k, 0) + int(v)
    turns = tot.get("teacher_turns", 0)
    gen = tot.get("gen_complete", 0)
    ends = diag.get("end_reasons") or {}
    return {
        "gen_complete": gen, "teacher_turns": turns,
        "blank_rate_turns": tot.get("blanked_turns", 0) / turns if turns else None,
        "unterminated_rate_turns": tot.get("unterminated_think_turns", 0) / turns if turns else None,
        "token_budget_rate": ends.get("token_budget", 0) / gen if gen else None,
        "eoc_rate": tot.get("eoc_used", 0) / gen if gen else None,
        "think_per_turn": tot.get("thinking_tokens_sum", 0) / tot["thinking_tokens_count"] if tot.get("thinking_tokens_count") else None,
        "end_reasons": dict(sorted(ends.items())),
    }


# ---------------------------------------------------------------- Author 494 extras
def _extra_fields(path: Path) -> dict[int, dict[str, Any]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for rec in doc["conversations"]:
        msgs = rec.get("reward_messages") or rec.get("messages") or []
        unterm = sum(1 for m in msgs if isinstance(m, dict) and m.get("role") in ("teacher", "assistant")
                     and "</think>" not in str(m.get("content") or ""))
        out[int(rec["row_index"])] = {
            "leaked": int(bool(rec["leaked"])), "teaching_rejected": int(bool(rec["teaching_rejected"])),
            "ped": rec.get("eval_judge_pedagogy"), "fact": rec.get("eval_judge_correctness"),
            "dt_gated": float(rec["delta_transfer_gated"]), "ds_gated": float(rec["delta_same_gated"]),
            "unterm": unterm,
        }
    return out


def tercile_bins(vals: list[float]) -> tuple[float, float, list[str]]:
    q1, q2 = (float(x) for x in np.quantile(np.array(vals), [1 / 3, 2 / 3]))
    labels = ["low" if v <= q1 else ("mid" if v <= q2 else "high") for v in vals]
    return q1, q2, labels


def author494(args: argparse.Namespace, base: Path) -> dict[str, Any]:
    ra_dir = Path(args.routea_dir) if args.routea_dir else sp.find_routea_dir(base)
    ra_sum = json.loads((ra_dir / "author494_summary.json").read_text(encoding="utf-8"))
    ra_json = ra_dir / ra_sum["result_json"]
    ag_json = Path(args.agroup_json) if args.agroup_json else base / sp.DEFAULT_AGROUP_JSON
    t018_csv = Path(args.t018_csv) if args.t018_csv else sp.find_t018_csv(base)
    _, ra = sp.load_result_doc(ra_json, "route_a")
    _, ag = sp.load_result_doc(ag_json, "a_group")
    t018 = sp.load_t018_table(t018_csv)
    rows = sp.build_rows({"route_a": ra, "a_group": ag, "base": t018})
    ids = sorted(ra)
    n = len(ids)

    # (1) terciles of pre (transfer), a pre-treatment variable
    q1, q2, labels = tercile_bins([ra[i]["pre_t"] for i in ids])
    terc = []
    for lab in ("low", "mid", "high"):
        sub = {ids[k] for k in range(n) if labels[k] == lab}
        pr = sp.paired(rows, "a_group", "route_a", {str(i) for i in sub})
        st_t, st_s = pr["author494_transfer"]["stats"], pr["author494_same"]["stats"]
        terc.append({
            "label": lab, "n": len(sub),
            "dt_route_a": st_t["target_mean"], "dt_a_group": st_t["base_mean"],
            "dt_diff": st_t["diff_mean"], "dt_diff_ci": [st_t["diff_ci_low"], st_t["diff_ci_high"]],
            "ds_diff": st_s["diff_mean"], "ds_diff_ci": [st_s["diff_ci_low"], st_s["diff_ci_high"]],
            "contrib_dt": len(sub) / n * st_t["diff_mean"],
            "trunc_route_a": float(np.mean([ra[i]["end_reason"] == "token_budget" for i in sub])),
            "trunc_a_group": float(np.mean([ag[i]["end_reason"] == "token_budget" for i in sub])),
            "pre_t_mean": float(np.mean([ra[i]["pre_t"] for i in sub])),
        })

    # (2) R1 asymmetry: base ctl1 -> ctl2 (pure noise) vs ctl1 -> post for the three models
    with t018_csv.open("r", encoding="utf-8", newline="") as f:
        trows = {int(r["row_index"]): r for r in csv.DictReader(f)}

    def _rate(r: dict[str, str], k: str) -> float:
        return int(r[f"{k}_correct"]) / int(r[f"{k}_total"])

    r1 = {}
    for tgt, short in (("transfer", "t"), ("same", "s")):
        c1 = [_rate(trows[i], f"ctl1_{tgt}") for i in ids]
        c2 = [_rate(trows[i], f"ctl2_{tgt}") for i in ids]
        posts = {
            "base": [_rate(trows[i], f"post_{tgt}") for i in ids],
            "a_group": [ag[i][f"c_{short}"] / ag[i]["k"] for i in ids],
            "route_a": [ra[i][f"c_{short}"] / ra[i]["k"] for i in ids],
        }
        r1[tgt] = {
            "noise_r1_ctl1_to_ctl2": boot_mean([pg.normalized_gain(a, b) for a, b in zip(c1, c2)], np_seed("r1noise", tgt)),
            "noise_raw_ctl2_minus_ctl1": boot_mean([b - a for a, b in zip(c1, c2)], np_seed("rawnoise", tgt)),
            **{f"r1_ctl1_to_post_{m}": boot_mean([pg.normalized_gain(a, b) for a, b in zip(c1, p)], np_seed("r1post", tgt, m))
               for m, p in posts.items()},
        }

    # (3) leak / process, route A vs A-group (Agnes author judge; compare only on the same ruler)
    ex = {"route_a": _extra_fields(ra_json), "a_group": _extra_fields(ag_json)}
    proc: dict[str, Any] = {}
    for m in ex:
        e = ex[m]
        peds = [e[i]["ped"] for i in ids if e[i]["ped"] is not None]
        facts = [e[i]["fact"] for i in ids if e[i]["fact"] is not None]
        proc[m] = {
            "leak": boot_mean([e[i]["leaked"] for i in ids], np_seed("leak", m)),
            "teaching_reject_rate": float(np.mean([e[i]["teaching_rejected"] for i in ids])),
            "ped_mean": float(np.mean(peds)) if peds else None, "fact_mean": float(np.mean(facts)) if facts else None,
            "dt_gated_mean": float(np.mean([e[i]["dt_gated"] for i in ids])),
            "ds_gated_mean": float(np.mean([e[i]["ds_gated"] for i in ids])),
            "unterminated_turns": int(sum(e[i]["unterm"] for i in ids)),
            "teacher_turns": int(sum((ra if m == "route_a" else ag)[i]["n_turns"] for i in ids)),
        }
    proc["route_a-a_group"] = {
        "leak_diff": boot_mean([ex["route_a"][i]["leaked"] - ex["a_group"][i]["leaked"] for i in ids], np_seed("leakdiff")),
        "dt_gated_diff": boot_mean([ex["route_a"][i]["dt_gated"] - ex["a_group"][i]["dt_gated"] for i in ids], np_seed("dtgdiff")),
    }
    return {"n": n, "tercile_thresholds": [q1, q2], "terciles": terc, "r1_asymmetry": r1, "process": proc,
            "base_trunc_rate": float(np.mean([t018[i]["is_truncated"] for i in ids]))}


# ---------------------------------------------------------------- dev-set theta_hat
def _per_source(vals: dict[str, list[float]]) -> dict[str, float]:
    return {s: float(np.mean(v)) for s, v in vals.items() if v}


def cond_unterminated(priv_dir: Path) -> dict[str, Any]:
    """Counts of (previous turn, this turn) unterminated-thinking pairs inside each dialogue."""
    cnt = {"UU": 0, "UT": 0, "TU": 0, "TT": 0, "first_U": 0, "first_T": 0, "dialogues": 0}
    for p in sorted(priv_dir.glob("*.json")):
        msgs = json.loads(p.read_text(encoding="utf-8")).get("messages") or []
        flags = ["U" if "</think>" not in str(m.get("content") or "") else "T" for m in msgs if m.get("role") == "assistant"]
        if not flags:
            continue
        cnt["dialogues"] += 1
        cnt[f"first_{flags[0]}"] += 1
        for a, b in zip(flags, flags[1:]):
            cnt[a + b] += 1
    u_prev = cnt["UU"] + cnt["UT"]
    t_prev = cnt["TU"] + cnt["TT"]
    cnt["p_U_given_prev_U"] = cnt["UU"] / u_prev if u_prev else None
    cnt["p_U_given_prev_T"] = cnt["TU"] / t_prev if t_prev else None
    first = cnt["first_U"] + cnt["first_T"]
    cnt["p_U_first_turn"] = cnt["first_U"] / first if first else None
    return cnt


def dev(args: argparse.Namespace, base: Path) -> dict[str, Any]:
    s2a, sds = M["s2a"], M["sds"]
    t023 = Path(args.t023_jsonl) if args.t023_jsonl else base / "runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl"
    if sha256_file(t023) != sds.EXPECTED_T023_JSONL_SHA256:
        raise ValueError("T-023 jsonl sha256 mismatch")
    variants = {r["source_id"]: r["variants"] for r in sds.load_dev_problems(t023)}
    t024 = Path(args.t024_dir) if args.t024_dir else base / "runs/t024_stage2_20261125_232159"

    t024_vals: dict[str, dict[str, list[float]]] = {"base": {}, "a_group": {}}
    for lbl in t024_vals:
        for p in sorted((t024 / "checkpoints" / lbl).glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            sid = str(rec["source_id"])
            th = s2a.score_dialogue_from_climbs(rec["climbs"], variants[sid])["theta_full"]
            t024_vals[lbl].setdefault(sid, [])
            if th is not None:
                t024_vals[lbl][sid].append(float(th))
    t024_src = {k: _per_source(v) for k, v in t024_vals.items()}

    def paired_src(x: dict[str, float], y: dict[str, float]) -> dict[str, Any]:
        common = sorted(set(x) & set(y))
        b = s2a.paired_bootstrap([x[s] - y[s] for s in common], draws=DRAWS, seed=SEED)
        return {"n": b["n"], "mean": b["mean"], "ci": [b["ci95_low"], b["ci95_high"]], "p_gt_0": b["p_gt_0"], "cohen_dz": b["cohen_dz"]}

    t024_chk = paired_src(t024_src["a_group"], t024_src["base"])
    both = sorted(set(t024_src["base"]) & set(t024_src["a_group"]))  # T-024 means are over paired sources
    base_mean = float(np.mean([t024_src["base"][s] for s in both]))
    ag_mean = float(np.mean([t024_src["a_group"][s] for s in both]))
    t024_ok = (abs(base_mean - T024_PUBLISHED["base_mean"]) <= 1e-6 and abs(ag_mean - T024_PUBLISHED["a_group_mean"]) <= 1e-6
               and abs(t024_chk["mean"] - T024_PUBLISHED["diff"][0]) <= 1e-6
               and abs(t024_chk["ci"][0] - T024_PUBLISHED["diff"][1]) <= TOL_PUB
               and abs(t024_chk["ci"][1] - T024_PUBLISHED["diff"][2]) <= TOL_PUB)

    t035 = Path(args.t035_dir) if args.t035_dir else base / "runs/t035_stage2_devsim_20261129_233813"
    t035_ids = {str(s) for s in json.loads((t035 / "sample_meta.json").read_text(encoding="utf-8"))["sampled_source_ids"]}
    t035_recs = [json.loads(line) for line in (t035 / "stage2_records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    out: dict[str, Any] = {"t024_reproduced": t024_ok, "t024_check": {"base_mean": base_mean, "a_group_mean": ag_mean, "a_group-base": t024_chk}}
    runs = {"3a": Path(args.dev3a_dir), "3b": Path(args.dev3b_dir)}
    for tag, d in runs.items():
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((d / "checkpoints" / "routeA_step100").glob("*.json"))]
        vals: dict[str, list[float]] = {}
        for r in recs:
            vals.setdefault(str(r["source_id"]), [])
            th = r["metrics"]["k16"]["theta_hat"]
            if th is not None:
                vals[str(r["source_id"])].append(float(th))
        src = _per_source(vals)
        dev_ids = {str(r["source_id"]) for r in recs}
        block: dict[str, Any] = {
            "n_dialogues": len(recs), "n_sources_valid_theta": len(src),
            "theta_k16_source_mean_skip_invalid": float(np.mean(list(src.values()))) if src else None,
            "conditional_unterminated": cond_unterminated(d / "private_dialogues" / "routeA_step100"),
        }
        if tag == "3a":  # only the main run is paired with T-024 (inbox #5)
            block["route_a-base"] = paired_src(src, t024_src["base"])
            block["route_a-a_group"] = paired_src(src, t024_src["a_group"])
        ov = dev_ids & t035_ids
        sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()  # noqa: E731
        block["t035_overlap"] = {
            "n_dev_ids": len(dev_ids), "n_t035_ids": len(t035_ids), "n_overlap": len(ov),
            "n_overlap_by_sha256": len({sha(s) for s in dev_ids} & {sha(s) for s in t035_ids}),
        }
        if ov:
            mine = [r for r in recs if str(r["source_id"]) in ov]
            mt = sum(r["metrics"]["teacher_turns"] for r in mine)
            block["t035_overlap"]["t033"] = {
                "dialogues": len(mine),
                "gate_fail": float(np.mean([r["metrics"]["gated"] for r in mine])),
                "teaching_reject": float(np.mean([r["metrics"]["teaching_rejected"] for r in mine])),
                "unterminated_turns": sum(r["metrics"]["unterminated_think_turns"] for r in mine) / mt if mt else None,
            }
            for lbl in sorted({str(r["model"]) for r in t035_recs}):
                theirs = [r for r in t035_recs if r["model"] == lbl and str(r["source_id"]) in ov]
                tt = sum(int(r["num_turns"]) for r in theirs)
                block["t035_overlap"][f"t035_{lbl}"] = {
                    "dialogues": len(theirs),
                    "gate_fail": float(np.mean([r["no_leak"] == "REJECT" or r["teaching"] == "REJECT" for r in theirs])) if theirs else None,
                    "teaching_reject": float(np.mean([r["teaching"] == "REJECT" for r in theirs])) if theirs else None,
                    "unterminated_turns": sum(int(r["unterminated_think_turns"]) for r in theirs) / tt if tt else None,
                }
        out[tag] = block
    return out


# ---------------------------------------------------------------- output
def f4(x: Any) -> str:
    return "None" if x is None else f"{x:+.4f}"


def ci(x: Any) -> str:
    return "None" if not x else f"[{x[0]:+.4f}, {x[1]:+.4f}]"


def machine_lines(rep: dict[str, Any]) -> list[str]:
    sb, a4, dv = rep["selfbuilt"], rep["author494"], rep["dev"]
    ok = sb["t021_reproduced"] and dv["t024_reproduced"]
    L = [f"status: {'T033_STAGE3_DONE' if ok else 'T033_STAGE3_SELFCHECK_FAIL'}", f"rc: {0 if ok else 2}", "calls: 0", "failures: 0",
         f"t021_reproduced: {sb['t021_reproduced']}", f"t024_reproduced: {dv['t024_reproduced']}",
         f"sb_graded: {json.dumps(sb['graded'], sort_keys=True)}"]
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
        L.append(f"sb_arm_{a}_trans_3tier_raw: {f4(tab['trans_3tier_avg_raw'])} noise_raw={f4(tab['trans_3tier_avg_noise_raw'])}")
        for k, v in tab.items():
            if not isinstance(v, dict):
                continue
            L.append(f"sb_arm_{a}_{k}: n={v['n']} pre={v['pre']:.4f} ctl={v['ctl']:.4f} post={v['post']:.4f} "
                     f"raw={f4(v['raw']['mean'])} {ci(v['raw']['ci'])} r1={f4(v['r1']['mean'])} {ci(v['r1']['ci'])} "
                     f"r2={f4(v['r2_hake_g'])} r3={f4(v['r3_cohens_d'])} noise_raw={f4(v['noise_raw_ctl_minus_pre']['mean'])} "
                     f"r4={f4(v['noise_r4_pre_to_ctl']['mean'])} {ci(v['noise_r4_pre_to_ctl']['ci'])}")
    L.append(f"sb_agroup_diag: {json.dumps(sb['a_group_diag'], sort_keys=True)}")
    L.append(f"a494_tercile_thresholds: {a4['tercile_thresholds'][0]:.4f} {a4['tercile_thresholds'][1]:.4f}")
    for c in a4["terciles"]:
        L.append(f"a494_tercile_{c['label']}: n={c['n']} pre_t={c['pre_t_mean']:.4f} dt_routeA={f4(c['dt_route_a'])} dt_agroup={f4(c['dt_a_group'])} "
                 f"dt_diff={f4(c['dt_diff'])} {ci(c['dt_diff_ci'])} dt_contrib={f4(c['contrib_dt'])} ds_diff={f4(c['ds_diff'])} {ci(c['ds_diff_ci'])} "
                 f"trunc_routeA={c['trunc_route_a']:.4f} trunc_agroup={c['trunc_a_group']:.4f}")
    for tgt, r in a4["r1_asymmetry"].items():
        for k, v in r.items():
            L.append(f"a494_{tgt}_{k}: {f4(v['mean'])} {ci(v['ci'])} n={v['n']}")
    pr = a4["process"]
    for m in ("route_a", "a_group"):
        v = pr[m]
        L.append(f"a494_proc_{m}: leak={v['leak']['mean']:.4f} {ci(v['leak']['ci'])} teach_reject={v['teaching_reject_rate']:.4f} "
                 f"ped={v['ped_mean']:.3f} fact={v['fact_mean']:.3f} dt_gated={f4(v['dt_gated_mean'])} ds_gated={f4(v['ds_gated_mean'])} "
                 f"unterminated_turns={v['unterminated_turns']}/{v['teacher_turns']}")
    d = pr["route_a-a_group"]
    L.append(f"a494_proc_diff_leak: {f4(d['leak_diff']['mean'])} {ci(d['leak_diff']['ci'])}")
    L.append(f"a494_proc_diff_dt_gated: {f4(d['dt_gated_diff']['mean'])} {ci(d['dt_gated_diff']['ci'])}")
    L.append(f"a494_base_trunc_rate: {a4['base_trunc_rate']:.4f}")
    c = dv["t024_check"]
    L.append(f"dev_t024_check: base={c['base_mean']:+.6f} a_group={c['a_group_mean']:+.6f} diff={c['a_group-base']['mean']:+.6f} {ci(c['a_group-base']['ci'])}")
    for tag in ("3a", "3b"):
        b = dv[tag]
        L.append(f"dev_{tag}: dialogues={b['n_dialogues']} sources_valid={b['n_sources_valid_theta']} theta_k16_skip_invalid={f4(b['theta_k16_source_mean_skip_invalid'])}")
        for k in ("route_a-base", "route_a-a_group"):
            if k in b:
                v = b[k]
                L.append(f"dev_{tag}_{k}: {f4(v['mean'])} {ci(v['ci'])} n={v['n']} p_gt0={v['p_gt_0']:.4f} dz={f4(v['cohen_dz'])}")
        cu = b["conditional_unterminated"]
        L.append(f"dev_{tag}_cond_unterm: UU={cu['UU']} UT={cu['UT']} TU={cu['TU']} TT={cu['TT']} "
                 f"p_U|prevU={f4(cu['p_U_given_prev_U'])} p_U|prevT={f4(cu['p_U_given_prev_T'])} p_U_first={f4(cu['p_U_first_turn'])} dialogues={cu['dialogues']}")
        L.append(f"dev_{tag}_t035_overlap: {json.dumps(b['t035_overlap'], sort_keys=True)}")
    for k, v in rep["inputs"].items():
        L.append(f"{k}: {v}")
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--base", default=str(sp.DEFAULT_BASE))
    ap.add_argument("--v3-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bundle-dir", default=None)
    ap.add_argument("--sb-dir", default=None)
    ap.add_argument("--t021-dir", default=None)
    ap.add_argument("--t019-csv", default=None)
    ap.add_argument("--routea-dir", default=None)
    ap.add_argument("--agroup-json", default=None)
    ap.add_argument("--t018-csv", default=None)
    ap.add_argument("--dev3a-dir", default=None)
    ap.add_argument("--dev3b-dir", default=None)
    ap.add_argument("--t023-jsonl", default=None)
    ap.add_argument("--t024-dir", default=None)
    ap.add_argument("--t035-dir", default=None)
    args = ap.parse_args(argv)
    base = Path(args.base)
    runs = base / "runs"
    args.bundle_dir = args.bundle_dir or str(base / "t021_bundle")
    args.sb_dir = args.sb_dir or str(runs / "t033_stage2_selfbuilt_20261129_114808")
    args.t021_dir = args.t021_dir or str(runs / "t021_stage2_full_20261123_154130")
    args.t019_csv = args.t019_csv or str(base / "t019_counts" / "base4b_counts.csv")
    args.dev3a_dir = args.dev3a_dir or str(runs / "t033_stage2_dev3a_t115_20261130_103437")
    args.dev3b_dir = args.dev3b_dir or str(runs / "t033_stage2_dev3b_t060_20261130_103437")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    load_frozen(Path(args.v3_dir))
    load_dev_modules()
    rep = {
        "selfbuilt": selfbuilt(args),
        "author494": author494(args, base),
        "dev": dev(args, base),
        "inputs": {
            "t019_csv_sha256": sha256_file(Path(args.t019_csv)),
            "paired_gain_py_sha256": sha256_file(HERE.parent / "paired_gain" / "paired_gain.py"),
            "summarize_base4b_py_sha256": sha256_file(Path(M["sb4"].__file__)),
            "stage2_analysis_py_sha256": sha256_file(Path(M["s2a"].__file__)),
            "draws": DRAWS, "seed": SEED,
        },
    }
    (out_dir / "stage3_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = machine_lines(rep)
    (out_dir / "stage3_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if lines[1] == "rc: 0" else 2


if __name__ == "__main__":
    raise SystemExit(main())
