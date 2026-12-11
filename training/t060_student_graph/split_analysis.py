"""T-060 post-hoc split (CPU, no model call): does A^G carry signal beyond "wrote a complete solution"?

Rebuilds the Stage 1 segments from the private run files (spines / labels / turn grades, all 0600),
first checks they reproduce the logged primary result exactly, then splits the primary concordance by
whether the two segments of a problem agree on reaching CONSOLIDATED (secondary: on reaching SOLVED).

Reading (fixed before the split is computed; descriptive only, the Stage 1 verdict does not change):
  * SAME_CONS (both reached + neither reached) C_all 95% CI lower bound <= 0.5
      -> the graph adds nothing measurable beyond the binary "complete write-up" event
  * lower bound > 0.5 -> path details carry signal beyond the binary event

Screen and the split summary carry counts and statistics only (summary 0600).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t059_graph_probe import graph_probe as gp
from training.t060_student_graph import qwen4_calls as qc
from training.t060_student_graph import student_graph as sg

CLASSES = ("diff", "same", "same_both", "same_none")


def _receipt(status: str, rc: int, extra: Sequence[tuple[str, Any]] = ()) -> int:
    print("==== T060 SPLIT RECEIPT ====")
    print(f"status: {status}")
    print(f"rc: {rc}")
    print("model_calls: 0")
    for k, v in extra:
        print(f"{k}: {v}")
    return rc


def rebuild_segments(split: str, rows, spines, labels, grades) -> list[dict[str, Any]]:
    """Same construction as ``stage1._amain`` step 3."""
    segs = []
    for r in rows:
        sid = str(r["source_id"])
        didx = int(r.get("dialogue_idx", -1))
        turns = sg.student_turns(r.get("messages") or [])
        solved = grades[f"{split}|{sid}|{didx}"]
        if len(solved) != len(turns):
            raise ValueError("turn grade count does not match the dialogue")
        sp = (spines.get(sid) or {}).get("spine")
        labs = None
        if sp is not None:
            labs = []
            for t in range(1, len(turns) + 1):
                rec = labels.get(qc.label_key(split, sid, didx, t))
                lab = None if rec is None else rec["label"]
                labs.append(None if lab is None else (int(lab[0]), bool(lab[1])))
        if split == "train":
            dt, metrics = r.get("mean_delta_transfer"), None
        else:
            dt, metrics = None, {m: r.get(m) for m in sg.DEV_METRICS}
        segs.append(sg.build_segment(r, spine=sp, labels=labs, solved=solved,
                                     tutor_before=[n for n, _ in turns], delta=dt, metrics=metrics))
    return segs


def _cls_ok(segs, key: str, cls: str) -> Callable[[int, int], bool]:
    def ok(i: int, j: int) -> bool:
        a, b = segs[i][key], segs[j][key]
        if cls == "diff":
            return a != b
        if cls == "same":
            return a == b
        if cls == "same_both":
            return a and b
        return (not a) and (not b)
    return ok


def train_split(segs, scores, key: str) -> dict[str, Any]:
    """Primary concordance restricted to problems whose pair falls in each class of ``key``."""
    pairs = {sid: ix for sid, ix in gp._pairs(segs).items() if len(ix) == 2}
    out: dict[str, Any] = {}
    for cls in CLASSES:
        ok = _cls_ok(segs, key, cls)
        keep = {k for ix in pairs.values() if ok(*ix) for k in ix}
        fn = lambda i: scores[i] if i in keep else None  # noqa: E731
        neg = sg._neg_turns(segs)
        out[cls] = {
            "all": gp._strip(gp.concordance(segs, fn)),
            "gate_ok": gp._strip(gp.concordance(segs, fn, require_gate_ok=True)),
            "fewer_student_turns_to_solve": gp._strip(
                gp.concordance(segs, lambda i: neg(i) if i in keep else None)),
        }
    # in the "diff" class: does the higher-A^G segment tend to be the one that reached?
    agree = n = 0
    for ix in pairs.values():
        i, j = ix
        if scores[i] is None or scores[j] is None or segs[i][key] == segs[j][key]:
            continue
        if abs(scores[i] - scores[j]) <= sg.EPS:
            continue
        n += 1
        hi = i if scores[i] > scores[j] else j
        agree += int(bool(segs[hi][key]))
    out["diff_graph_picks_reached"] = {"n": n, "share": agree / n if n else None}
    return out


def dev_split(segs, scores, key: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in sg.DEV_METRICS:
        out[m] = {cls: sg.problem_pair_concordance(segs, scores.__getitem__, m, _cls_ok(segs, key, cls))
                  for cls in ("diff", "same")}
    return out


def _line(prefix: str, c: Mapping[str, Any]) -> str:
    return (f"{prefix}: n_eff={c['n_eff']} C={gp._f(c['C'])} "
            f"ci=[{gp._f(c['ci_lo'])}, {gp._f(c['ci_hi'])}]")


def _dline(prefix: str, c: Mapping[str, Any]) -> str:
    return (f"{prefix}: problems={c['n_problems']} pairs={c['n_pairs']} C={gp._f(c['C'])} "
            f"ci=[{gp._f(c['ci_lo'])}, {gp._f(c['ci_hi'])}]")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-060 post-hoc split of the Stage 1 primary concordance")
    ap.add_argument("--train-synth", required=True)
    ap.add_argument("--dev100", required=True)
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args(argv)
    gp.guard_paths([a.train_synth, a.dev100, a.run_dir])
    os.umask(0o077)
    run = Path(a.run_dir)

    prompts = sg.assert_prompts_intact()
    psha = {n: sg.sha256_bytes(t.encode("utf-8")) for n, t in prompts.items()}
    in_sha = {"train_synth": gp.sha256_file(Path(a.train_synth)), "dev100": gp.sha256_file(Path(a.dev100))}
    gfile = json.loads((run / "student_turn_grades.json").read_text(encoding="utf-8"))
    summ = json.loads((run / "t060_stage1_summary.json").read_text(encoding="utf-8"))
    key_sha = gfile["key"]["input_sha256"]
    sp_recs = qc.read_jsonl(run / "spines.jsonl")
    lab_recs = qc.read_jsonl(run / "labels.jsonl")
    bad = []
    if any(key_sha.get(k) != v for k, v in in_sha.items()):
        bad.append("INPUT_SHA_VS_GRADE_CACHE")
    if any(r.get("spine_prompt_sha256") != psha["spine_prompt.txt"] for r in sp_recs):
        bad.append("SPINE_PROMPT_SHA")
    if any(r.get("label_prompt_sha256") != psha["label_prompt.txt"] for r in lab_recs):
        bad.append("LABEL_PROMPT_SHA")
    print(f"input_sha256: {in_sha} / spines: {len(sp_recs)} / labels: {len(lab_recs)} / "
          f"stage1_summary_sha256: {gp.sha256_file(run / 't060_stage1_summary.json')}")
    if bad:
        return _receipt("T060_SPLIT_STOP_INPUT", 2, [("stop_reasons", ",".join(bad))])

    spines = {str(r["source_id"]): r for r in sp_recs}
    labels = {r["key"]: r for r in lab_recs}
    grades = gfile["grades"]
    train_rows = gp.load_jsonl(Path(a.train_synth))
    dev_rows = [r for r in gp.load_jsonl(Path(a.dev100)) if str(r.get("arm_id")) == sg.SFT_ARM]
    tr = rebuild_segments("train", train_rows, spines, labels, grades)
    dv = rebuild_segments("dev", dev_rows, spines, labels, grades)
    _, sc_t = sg.advantages_and_scores(tr)
    _, sc_d = sg.advantages_and_scores(dv)

    # reproduction check against the logged Stage 1 summary (exact)
    c_all = gp.concordance(tr, sc_t.__getitem__)
    c_gate = gp.concordance(tr, sc_t.__getitem__, require_gate_ok=True)
    d_graph = sg.problem_pair_concordance(dv, sc_d.__getitem__, sg.DEV_METRICS[0])
    want = summ["train"]["primary"]
    repro = (c_all["n_eff"] == want["all"]["n_eff"] and c_all["C"] == want["all"]["C"]
             and c_gate["n_eff"] == want["gate_ok"]["n_eff"] and c_gate["C"] == want["gate_ok"]["C"]
             and d_graph["C"] == summ["dev"]["descriptive"][sg.DEV_METRICS[0]]["graph"]["C"])
    print(_line("repro_primary_all", c_all))
    print(_line("repro_primary_gate_ok", c_gate))
    print(f"repro_matches_stage1_summary: {repro}")
    if not repro:
        return _receipt("T060_SPLIT_STOP_REPRO_MISMATCH", 2)

    res: dict[str, Any] = {"input_sha256": in_sha, "repro": True, "train": {}, "dev": {}}
    for key, tag in (("reached_consolidated", "cons"), ("reached_solved", "solved")):
        t = train_split(tr, sc_t, key)
        d = dev_split(dv, sc_d, key)
        res["train"][tag], res["dev"][tag] = t, d
        for cls in CLASSES:
            for sub in ("all", "gate_ok", "fewer_student_turns_to_solve"):
                print(_line(f"train_{tag}_{cls}_{sub}", t[cls][sub]))
        g = t["diff_graph_picks_reached"]
        print(f"train_{tag}_diff_graph_picks_reached: n={g['n']} share={gp._f(g['share'])}")
        for m, block in d.items():
            for cls, c in block.items():
                print(_dline(f"dev_{tag}_{m}_{cls}", c))

    same = res["train"]["cons"]["same"]["all"]
    if same["n_eff"] == 0 or same["ci_lo"] is None:
        reading = "SAME_CONS_EMPTY"
    elif same["ci_lo"] > 0.5:
        reading = "PATH_SIGNAL_BEYOND_BINARY"
    else:
        reading = "NO_SIGNAL_BEYOND_BINARY"
    res["reading"] = reading
    out = run / "t060_split_summary.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.chmod(out, 0o600)
    print(f"split_summary_json: {out} / sha256: {gp.sha256_file(out)}")
    return _receipt("T060_SPLIT_DONE", 0, [
        ("same_cons_n_eff", same["n_eff"]), ("same_cons_C", gp._f(same["C"])),
        ("same_cons_ci", f"[{gp._f(same['ci_lo'])}, {gp._f(same['ci_hi'])}]"), ("reading", reading)])


if __name__ == "__main__":
    raise SystemExit(main())
