"""T-035 inbox #3 CPU recalc on Stage 2 per-dialogue numeric records (no re-simulation).

argv: KIT_ROOT  EDUARDO_SRC  RECORDS_JSONL
Prints only aggregate numbers.
"""
import json
import sys

kit, edu, rec_path = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path[:0] = [kit, edu]
from training.routeA2_train.stage2_analysis import (  # noqa: E402
    _demean_by_group,
    _mean,
    _pearson_r,
    compute_within_group_variance_shares,
)

recs = [json.loads(line) for line in open(rec_path, encoding="utf-8") if line.strip()]
print(f"records: {len(recs)}")
for model, tag in (("base", "base"), ("routeA_step100", "routeA")):
    rs = [r for r in recs if r["model"] == model]
    print(f"{tag}_dialogues: {len(rs)}")
    for lam in (0.1, 0.2, 0.3, 0.5):
        v = compute_within_group_variance_shares(rs, lambda_leak=0.05, lambda_len=lam)
        print(
            f"{tag}_lam{lam}: n={v['n_dialogues']} groups={v['n_groups']} "
            f"r2_rg={v['r2_rg']:.4f} r2_rleak={v['r2_r_leak']:.4f} r2_ru={v['r2_r_u']:.4f}"
        )
    ok = [r for r in rs if r.get("teaching") != "REJECT" and r.get("simple_valid", False)]
    rows = [{"source_id": r["source_id"], "G": float(r["simple_g"]), "u": float(r["u"])} for r in ok]
    dg, du, ng = _demean_by_group(rows, "G", "u")
    raw_r = _pearson_r([x["G"] for x in rows], [x["u"] for x in rows])
    print(f"{tag}_corr_G_u_within: r={_pearson_r(dg, du):.4f} n={len(dg)} groups={ng} (raw r={raw_r:.4f})")

    if tag != "routeA":
        continue
    # u bins: G mean (raw and group-demeaned) per bin
    grp = {}
    for r in rows:
        grp.setdefault(r["source_id"], []).append(r["G"])
    gmean = {k: _mean(v) for k, v in grp.items()}
    us = sorted(r["u"] for r in rows)
    q1 = us[len(us) // 3]
    q2 = us[(2 * len(us)) // 3]
    schemes = {
        "fixed": [("u=0", lambda u: u == 0.0), ("0<u<=0.34", lambda u: 0.0 < u <= 0.34), ("u>0.34", lambda u: u > 0.34)],
        "tertile": [
            (f"u<={q1:.4f}", lambda u: u <= q1),
            (f"{q1:.4f}<u<={q2:.4f}", lambda u: q1 < u <= q2),
            (f"u>{q2:.4f}", lambda u: u > q2),
        ],
    }
    for sname, bins in schemes.items():
        for label, f in bins:
            sel = [r for r in rows if f(r["u"])]
            if sel:
                g_raw = _mean([r["G"] for r in sel])
                g_dm = _mean([r["G"] - gmean[r["source_id"]] for r in sel])
                print(f"routeA_ubin_{sname} [{label}]: n={len(sel)} G_mean={g_raw:.4f} G_demeaned_mean={g_dm:+.4f}")
            else:
                print(f"routeA_ubin_{sname} [{label}]: n=0")
    # same fixed bins over all valid dialogues (incl. teaching-gate rejects), raw G only
    allv = [r for r in rs if r.get("simple_valid", False)]
    for label, f in schemes["fixed"]:
        sel = [r for r in allv if f(float(r["u"]))]
        gm = f"{_mean([float(r['simple_g']) for r in sel]):.4f}" if sel else "NA"
        print(f"routeA_ubin_fixed_allgates [{label}]: n={len(sel)} G_mean={gm}")
print("status: T035_LAM_RECALC_DONE")
