import json
import os
from collections import Counter
from pathlib import Path

B = Path("/data/users/zhujie/bzhang/a_group_pro5000")
A = B / "runs/j001_attach_v8_1"
P = B / "runs/j001_prep_v5_1"
RD = B / "runs/j001_screen_dev_old_v9"
RT = B / "runs/j001_screen_train_old_v9"
OUT = B / "runs/j001_inbox40_export_v9"
OUT.mkdir(parents=True, exist_ok=True)
os.chmod(OUT, 0o700)

NEAR = {"A", "B", "prefilter_dropped"}
FAR = {"C", "D"}

def read_jl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

def write_jl_0600(p, rows):
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    os.chmod(p, 0o600)

def index_recs(path):
    m = {}
    for r in read_jl(path):
        k = (str(r.get("source_id") or "").strip(), str(r.get("variant_id") or "").strip())
        if k[0] and k[1] and k not in m:
            m[k] = r
    return m

def split_group(split, led_path, rec_path):
    rmap = index_recs(rec_path)
    led = read_jl(led_path)
    near_rows, far_rows = [], []
    dist = Counter()
    for row in led:
        if str(row.get("origin") or "") != "self_generated":
            continue
        out = str(row.get("outcome") or "")
        dist[out] += 1
        sid = str(row.get("source_id") or "").strip()
        vid = str(row.get("variant_id") or "").strip()
        rec = rmap.get((sid, vid))
        if rec is None or not rec.get("example_solution") or not rec.get("homework_solution"):
            continue
        item = {
            "source_id": sid,
            "variant_id": vid,
            "split": split,
            "origin": "self_generated",
            "judge_label": out,
            "difficulty": str(row.get("difficulty") or "unknown"),
            "example": rec["example"],
            "example_solution": rec["example_solution"],
            "example_answer": rec.get("example_answer"),
            "homework": rec["homework"],
            "homework_solution": rec["homework_solution"],
            "homework_answer": rec.get("homework_answer"),
        }
        if out in NEAR:
            item["transfer_group"] = "near"
            near_rows.append(item)
        elif out in FAR:
            item["transfer_group"] = "far"
            far_rows.append(item)
    return dist, near_rows, far_rows

dev_dist, dev_near, dev_far = split_group("dev", RD / "screen_dev_per_item_ledger.jsonl", A / "dev_records.jsonl")
tr_dist, tr_near, tr_far = split_group("train", RT / "screen_train_per_item_ledger.jsonl", A / "train_records_288.jsonl")

# Dev author 89 solved pairs -> near (strictly separate origin!)
auth_rows = []
for r in read_jl(A / "dev_author_94.jsonl"):
    if r.get("example_solution") and r.get("homework_solution"):
        auth_rows.append({
            "source_id": str(r["source_id"]),
            "variant_id": f"author_{r['source_id']}",
            "split": "dev",
            "origin": "paper_transfer_author",
            "transfer_group": "near",
            "example": r["example"],
            "example_solution": r["example_solution"],
            "example_answer": r.get("example_answer"),
            "homework": r["homework"],
            "homework_solution": r["homework_solution"],
            "homework_answer": r.get("homework_answer"),
        })

# Strict train ∩ dev == 0 check (including dev500 + dev94!)
dev_excl = {str(r.get("source_id") or "") for r in read_jl(B / "runs/t054_w2_inventory_v1/dev500_ids.jsonl")}
dev_excl |= {str(r.get("source_id") or "") for r in read_jl(P / "dev94_ids.jsonl")}
dev_excl |= {r["source_id"] for r in dev_near + dev_far + auth_rows}
tr_sids = {r["source_id"] for r in tr_near + tr_far}
overlap = len(tr_sids & dev_excl)
if overlap != 0:
    raise RuntimeError(f"TRAIN_DEV_OVERLAP:{overlap}")

write_jl_0600(OUT / "j002_dev_old_near_self.jsonl", dev_near)
write_jl_0600(OUT / "j002_dev_old_far_self.jsonl", dev_far)
write_jl_0600(OUT / "j002_dev_old_near_author89.jsonl", auth_rows)
write_jl_0600(OUT / "j002_train_old_near_self.jsonl", tr_near)
write_jl_0600(OUT / "j002_train_old_far_self.jsonl", tr_far)

summary = {
    "status": "INBOX40_EXPORT_OK",
    "train_dev_overlap": overlap,
    "dev_self_dist": dict(sorted(dev_dist.items())),
    "dev_near_self": {"examples": len({r["source_id"] for r in dev_near}), "homeworks": len(dev_near)},
    "dev_far_self": {"examples": len({r["source_id"] for r in dev_far}), "homeworks": len(dev_far)},
    "dev_near_author89": {"examples": len({r["source_id"] for r in auth_rows}), "homeworks": len(auth_rows)},
    "train_self_dist": dict(sorted(tr_dist.items())),
    "train_near_self": {"examples": len({r["source_id"] for r in tr_near}), "homeworks": len(tr_near)},
    "train_far_self": {"examples": len({r["source_id"] for r in tr_far}), "homeworks": len(tr_far)},
}
(OUT / "inbox40_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.chmod(OUT / "inbox40_summary.json", 0o600)
print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
