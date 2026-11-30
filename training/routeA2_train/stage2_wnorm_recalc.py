"""T-035 inbox #9 step 1: CPU recalc of the difficulty-weighted normalized gain on Stage 2 records.

Per variant v: p_pre = n/16, p~ = (n + 0.5)/17, b = ln((1 - p~)/p~), w = 1 + max(0, b),
p_post = correct / valid attempts, Delta = (p_post - p_pre)/(1 - p_pre) if p_post > p_pre else
p_post - p_pre (author eq. 4). G = sum_v w*Delta, W = sum_v w (variants with no valid attempt are
left out of both; a dialogue with none is a technical failure).
R: normal G - lam_len*u*W; leak G - (lam_leak + lam_len*u)*W;
teaching-gate reject G_min - (lam_leak + lam_len)*W with G_min = -sum_v w*p_pre.

usage: python stage2_wnorm_recalc.py KIT_ROOT EDUARDO_SRC RECORDS_JSONL VAL_PARQUET [TRAIN_PARQUET]
Prints aggregate numbers only (source ids and variant ids are never printed).
"""
from __future__ import annotations

import json
import math
import random
import sys

kit, edu, rec_path, val_path = sys.argv[1:5]
train_path = sys.argv[5] if len(sys.argv) > 5 else None
sys.path[:0] = [kit, edu]
import pandas as pd  # noqa: E402

from training.routeA2_train.stage2_analysis import (  # noqa: E402
    _demean_by_group,
    _mean,
    _pearson_r,
    _percentile,
    _spearman_brown,
)

LAM_LEAK = 0.05
LAM_LEN = 0.3
SPLIT_SEED = 42


def weight(n: int) -> float:
    pt = (n + 0.5) / 17.0
    return 1.0 + max(0.0, math.log((1.0 - pt) / pt))


def norm_gain(p_post: float, p_pre: float) -> float:
    if p_post > p_pre:
        return (p_post - p_pre) / (1.0 - p_pre)
    return p_post - p_pre


def g_of(outcomes_per_var, ns):
    g = w_tot = 0.0
    used = 0
    for outs, n in zip(outcomes_per_var, ns):
        sc = [x for x in outs if x is not None]
        if not sc:
            continue
        w = weight(n)
        g += w * norm_gain(sum(sc) / len(sc), n / 16.0)
        w_tot += w
        used += 1
    return (g, w_tot) if used else (None, None)


def variants_of(extra_info) -> list:
    ei = dict(extra_info) if isinstance(extra_info, dict) else json.loads(str(extra_info))
    raw = ei.get("variants")
    vs = json.loads(raw) if isinstance(raw, str) else list(raw)
    return str(ei.get("source_id")), [int(v["n_correct_hybrid"]) for v in vs]


val = pd.read_parquet(val_path)
val_ns = dict(variants_of(val.iloc[i]["extra_info"]) for i in range(len(val)))
recs = [json.loads(l) for l in open(rec_path, encoding="utf-8") if l.strip()]
print(f"records: {len(recs)} val_rows: {len(val_ns)}")

rng = random.Random(SPLIT_SEED)
align_bad = old_g_bad = 0
for tag, model in (("base", "base"), ("routeA", "routeA_step100")):
    rs = [r for r in recs if r["model"] == model]
    rows, tech_fail = [], 0
    for r in rs:
        ns = val_ns[str(r["source_id"])]
        outs = r["simple_per_variant_outcomes"]
        if len(ns) != len(outs) or any(abs(p - n / 16.0) > 1e-12 for p, n in zip(r["variant_p_pres"], ns)):
            align_bad += 1
            continue
        diffs = [sum(x for x in o if x is not None) / len([x for x in o if x is not None]) - n / 16.0
                 for o, n in zip(outs, ns) if any(x is not None for x in o)]
        if diffs and abs(sum(diffs) / len(diffs) - float(r["simple_g"])) > 1e-9:
            old_g_bad += 1
        g, w_tot = g_of(outs, ns)
        if g is None:
            tech_fail += 1
            continue
        u = float(r["u"])
        leak = r.get("no_leak") == "REJECT"
        teach_ok = r.get("teaching") != "REJECT"
        if not teach_ok:
            g_min = -sum(weight(n) * (n / 16.0) for n, o in zip(ns, outs) if any(x is not None for x in o))
            R = g_min - (LAM_LEAK + LAM_LEN) * w_tot
        elif leak:
            R = g - (LAM_LEAK + LAM_LEN * u) * w_tot
        else:
            R = g - LAM_LEN * u * w_tot
        # split-half: each variant's attempts shuffled (seed 42) and halved
        ha, hb = [], []
        for o in outs:
            idx = list(range(len(o)))
            rng.shuffle(idx)
            k = (len(idx) + 1) // 2 if rng.random() < 0.5 else len(idx) // 2
            ha.append([o[i] for i in idx[:k]])
            hb.append([o[i] for i in idx[k:]])
        ga, _ = g_of(ha, ns)
        gb, _ = g_of(hb, ns)
        rows.append({
            "source_id": r["source_id"], "G": g, "W": w_tot, "R": R, "u": u, "uW": u * w_tot,
            "leakW": (w_tot if leak else 0.0), "teach_ok": teach_ok, "nv": len(ns),
            "floor": bool(r.get("is_floor_group")), "narrow": bool(r.get("is_narrow_span_group")),
            "GA": ga, "GB": gb,
        })
    ok = [x for x in rows if x["teach_ok"]]
    dR_g, dG, ng = _demean_by_group(ok, "R", "G")
    dR_u, dU, _ = _demean_by_group(ok, "R", "uW")
    dR_l, dL, _ = _demean_by_group(ok, "R", "leakW")
    r2g, r2u, r2l = _pearson_r(dR_g, dG) ** 2, _pearson_r(dR_u, dU) ** 2, _pearson_r(dR_l, dL) ** 2
    print(f"{tag}_n: dialogues={len(rs)} valid={len(rows)} tech_fail={tech_fail} teach_ok={len(ok)} groups={ng}")
    print(f"{tag}_r2: R2(R,G)={r2g:.4f} R2(R,u*W)={r2u:.4f} R2(R,leak*W)={r2l:.4f} stop_line_ok={r2g >= 0.5}")
    grp = {}
    for x in ok:
        grp.setdefault(x["source_id"], []).append(x)
    def wvar(xs):
        m = _mean([x["G"] for x in xs])
        return sum((x["G"] - m) ** 2 for x in xs) / len(xs)
    for name, sel in (("all", lambda xs: True), ("floor", lambda xs: xs[0]["floor"]),
                      ("narrow", lambda xs: xs[0]["narrow"]),
                      ("other", lambda xs: not xs[0]["floor"] and not xs[0]["narrow"])):
        vs = [wvar(xs) for xs in grp.values() if len(xs) >= 2 and sel(xs)]
        if vs:
            print(f"{tag}_G_within_var_{name}: groups={len(vs)} mean={_mean(vs):.5f} median={_percentile(vs, 0.5):.5f}")
    gw = sorted(x["G"] / x["W"] for x in ok)
    if gw:
        print(f"{tag}_G_over_W: n={len(gw)} mean={_mean(gw):.4f} q1={_percentile(gw, 0.25):.4f} "
              f"median={_percentile(gw, 0.5):.4f} q3={_percentile(gw, 0.75):.4f} min={gw[0]:.4f} max={gw[-1]:.4f}")
        print(f"{tag}_G: mean={_mean([x['G'] for x in ok]):.4f} W_mean={_mean([x['W'] for x in ok]):.4f} "
              f"R_mean_teach_ok={_mean([x['R'] for x in ok]):.4f} R_mean_all={_mean([x['R'] for x in rows]):.4f}")
    for name, pool in (("all", rows), ("teach_ok", ok)):
        pr = [x for x in pool if x["GA"] is not None and x["GB"] is not None]
        da, db, ngr = _demean_by_group(pr, "GA", "GB")
        rh = _pearson_r(da, db)
        print(f"{tag}_split_half_{name}: n={len(pr)} groups={ngr} r_half={rh:.4f} spearman_brown={_spearman_brown(rh):.4f}")

print(f"alignment_mismatch: {align_bad}  old_simple_g_mismatch: {old_g_bad}")

# variant counts and weights: the 40 sampled problems, val.parquet and (optionally) train.parquet
sampled = {str(r["source_id"]) for r in recs}
pools = [("sampled40", [val_ns[s] for s in sampled]), ("val", list(val_ns.values()))]
if train_path:
    tr = pd.read_parquet(train_path)
    pools.append(("train", [variants_of(tr.iloc[i]["extra_info"])[1] for i in range(len(tr))]))
for name, lst in pools:
    cnt = {k: sum(1 for ns in lst if len(ns) == k) for k in (1, 2, 3)}
    ws = sorted(weight(n) for ns in lst for n in ns)
    print(f"variants_{name}: problems={len(lst)} nv1={cnt[1]} nv2={cnt[2]} nv3={cnt[3]} "
          f"w_eq1={sum(1 for w in ws if w <= 1.0 + 1e-12) / len(ws):.3f} w_q1={_percentile(ws, 0.25):.3f} "
          f"w_median={_percentile(ws, 0.5):.3f} w_q3={_percentile(ws, 0.75):.3f} w_max={ws[-1]:.3f} "
          f"W_mean={_mean([sum(weight(n) for n in ns) for ns in lst]):.3f}")
print("status: " + ("T035_WNORM_RECALC_DONE" if align_bad == 0 and old_g_bad == 0 else "T035_WNORM_RECALC_CHECK_FAILED"))
