"""T-060 Stage 1 driver (Pro 5000, Qwen4 on 2 GPUs): spines -> per-turn labels -> nodes -> A^G -> verdict.

``--precheck-only`` (CPU, run before Qwen4 starts): input prechecks, rule grading of every student
turn (cached) and the SOLVED gate; no model call. The full run repeats the same checks (reusing the
cached grades) before its first call.

Screen and summary JSON carry counts and statistics only. Turn grades, spines, labels and the summary
are 0600 files inside the run directory; nothing else is written.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t059_graph_probe import graph_probe as gp
from training.t059_graph_probe.vendor_loader import (
    VENDOR_SHA256, load_vendor, official_yaml_params, vendor_sha256,
)
from training.t060_student_graph import qwen4_calls as qc
from training.t060_student_graph import student_graph as sg

GRADER_VERSIONS = {"math-verify": "0.8.0", "latex2sympy2_extended": "1.10.2"}


def check_grader_versions() -> dict[str, Optional[str]]:
    import importlib.metadata as md

    got: dict[str, Optional[str]] = {}
    for pkg in GRADER_VERSIONS:
        try:
            got[pkg] = md.version(pkg)
        except Exception:
            got[pkg] = None
    return got


def load_gold(parquet: Path, expected_sha256: str) -> dict[str, dict[str, str]]:
    """source_id -> {problem, answer}, parsed as ``cs_bsp_t052.dataset_train_pool.load_parquet_problems``."""
    got = gp.sha256_file(Path(parquet))
    if got != expected_sha256:
        raise ValueError(f"parquet sha256 mismatch for {Path(parquet).name}")
    import pandas as pd

    df = pd.read_parquet(parquet)
    out: dict[str, dict[str, str]] = {}
    for idx in range(len(df)):
        row = df.iloc[idx]
        raw = row["extra_info"] if "extra_info" in df.columns else {}
        ei = raw if isinstance(raw, dict) else (json.loads(raw) if isinstance(raw, str) and raw else {})
        sid = str(ei.get("source_id") if ei.get("source_id") is not None else idx)
        prob = str(ei.get("problem") if ei.get("problem") is not None else row.get("problem", ""))
        ans = str(ei.get("answer") if ei.get("answer") is not None else row.get("answer", ""))
        out[sid] = {"problem": prob, "answer": ans}
    return out


def _rate(num: int, den: int) -> Optional[float]:
    return num / den if den else None


def _receipt(status: str, rc: int, calls: int, failures: int, extra: Sequence[tuple[str, Any]] = ()) -> int:
    print("==== T060 STAGE1 RECEIPT ====")
    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {calls}")
    print(f"failures: {failures}")
    for k, v in extra:
        print(f"{k}: {v}")
    return rc


def _write_summary(path: Path, res: Mapping[str, Any]) -> str:
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.chmod(path, 0o600)
    return gp.sha256_file(path)


def _load_grades(path: Path, key: Mapping[str, Any]) -> dict[str, list[bool]]:
    """Cached per-turn rule grades, only if written for the same inputs."""
    if not path.exists():
        return {}
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return d.get("grades", {}) if d.get("key") == key else {}


async def _amain(a: argparse.Namespace, chat, grade, check_versions: bool) -> int:
    paths = [a.train_synth, a.dev100, a.dev500_ids, a.train_parquet, a.val_parquet, a.run_dir]
    gp.guard_paths(paths)
    os.umask(0o077)
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)

    try:
        prompts = sg.assert_prompts_intact()
    except sg.PromptHashError as e:
        print(f"prompt_hash_error: {e}")
        return _receipt("T060_STAGE1_PROMPT_HASH_MISMATCH", 2, 0, 0)
    prompt_sha = {n: sg.sha256_bytes(t.encode("utf-8")) for n, t in prompts.items()}
    for n, h in prompt_sha.items():
        print(f"prompt_sha256 {n}: {h}")
    vendor_ok = vendor_sha256() == VENDOR_SHA256
    print(f"vendor_sha256_ok: {vendor_ok}")
    if not vendor_ok:
        return _receipt("T060_STAGE1_VENDOR_HASH_MISMATCH", 2, 0, 0)
    _, _, stubbed = load_vendor()
    params = official_yaml_params()
    print(f"official_yaml: gamma={params.get('gamma')} step_advantage_w={params.get('step_advantage_w')} "
          f"episode_advantage_w={params.get('episode_advantage_w')} (probe uses episode_advantage_w=0)")
    print(f"stubbed_imports: {','.join(stubbed) or 'none'}")
    if check_versions:
        vers = check_grader_versions()
        print("grader_versions: " + " ".join(f"{k}={v}" for k, v in vers.items()))
        if any(vers[k] != v for k, v in GRADER_VERSIONS.items()):
            return _receipt("T060_STAGE1_GRADER_VERSION_MISMATCH", 2, 0, 0)

    in_sha = {k: gp.sha256_file(Path(getattr(a, k))) for k in ("train_synth", "dev100", "dev500_ids")}
    for k, h in in_sha.items():
        print(f"input_sha256 {k}: {h}")
    train_rows = gp.load_jsonl(Path(a.train_synth))
    dev_all = gp.load_jsonl(Path(a.dev100))
    dev_rows = [r for r in dev_all if str(r.get("arm_id")) == sg.SFT_ARM]
    dev500 = gp.load_jsonl(Path(a.dev500_ids))
    gold_train = load_gold(Path(a.train_parquet), a.train_parquet_sha256)
    gold_dev = load_gold(Path(a.val_parquet), a.val_parquet_sha256)
    print(f"parquet_sha256_ok: train=True val=True / train_parquet_rows: {len(gold_train)} / val_parquet_rows: {len(gold_dev)}")

    t_ids = {str(r["source_id"]) for r in train_rows}
    d_ids = {str(r["source_id"]) for r in dev_rows}
    x_ids = {str(r["source_id"]) for r in dev500}
    ov_raw = len(t_ids & x_ids)
    ov_suf = len({gp._suffix(x) for x in t_ids} & {gp._suffix(x) for x in x_ids})
    ov_dev = len(t_ids & d_ids)
    miss_t = len(t_ids - set(gold_train))
    miss_d = len(d_ids - set(gold_dev))
    prob_mismatch = sum(1 for r in train_rows if str(r["source_id"]) in gold_train
                        and str(r.get("problem")) != gold_train[str(r["source_id"])]["problem"])
    open_bad_t = sum(1 for r in train_rows if str(r["source_id"]) in gold_train
                     and not sg.opening_matches(r.get("messages") or [], gold_train[str(r["source_id"])]["problem"]))
    open_bad_d = sum(1 for r in dev_rows if str(r["source_id"]) in gold_dev
                     and not sg.opening_matches(r.get("messages") or [], gold_dev[str(r["source_id"])]["problem"]))
    print(f"train_rows: {len(train_rows)} / train_problems: {len(t_ids)} / dev_rows_all: {len(dev_all)} / "
          f"dev_sft_rows: {len(dev_rows)} / dev_sft_problems: {len(d_ids)}")
    print(f"dev500_rows: {len(dev500)} / dev500_overlap_raw: {ov_raw} / dev500_overlap_suffix: {ov_suf} / "
          f"train_dev100_overlap: {ov_dev}")
    print(f"gold_missing_train: {miss_t} / gold_missing_dev: {miss_d} / train_problem_text_mismatch: {prob_mismatch} / "
          f"opening_mismatch_train: {open_bad_t} / opening_mismatch_dev: {open_bad_d}")

    stop = []
    if len(train_rows) != sg.EXPECTED_TRAIN_ROWS or len(t_ids) != sg.EXPECTED_TRAIN_PROBLEMS:
        stop.append("INPUT_COUNT_MISMATCH")
    if len(dev_rows) != sg.EXPECTED_DEV_ROWS or len(d_ids) != sg.EXPECTED_DEV_PROBLEMS:
        stop.append("DEV100_COUNT_MISMATCH")
    if len(dev500) != gp.EXPECTED_DEV500 or ov_raw or ov_suf:
        stop.append("DEV500_OVERLAP_OR_COUNT")
    if ov_dev:
        stop.append("TRAIN_DEV100_OVERLAP")
    if miss_t or miss_d:
        stop.append("GOLD_MISSING")
    if prob_mismatch:
        stop.append("TRAIN_PROBLEM_TEXT_MISMATCH")
    if open_bad_t or open_bad_d:
        stop.append("OPENING_MISMATCH")
    if stop:
        print(f"stop_reasons: {','.join(stop)}")
        return _receipt("T060_STAGE1_STOP_PRECHECK", 2, 0, 0)

    # ---------------------------------------------------------------- 0. rule-grade student turns + SOLVED gate (CPU)
    gkey = {"input_sha256": in_sha, "parquet_sha256": [a.train_parquet_sha256, a.val_parquet_sha256]}
    gpath = run_dir / "student_turn_grades.json"
    cached = _load_grades(gpath, gkey)
    grades: dict[str, list[bool]] = {}
    items = []
    n_graded = 0
    for split, rows, gold in (("train", train_rows, gold_train), ("dev", dev_rows, gold_dev)):
        for r in rows:
            sid = str(r["source_id"])
            turns = sg.student_turns(r.get("messages") or [])
            gk = f"{split}|{sid}|{int(r.get('dialogue_idx', -1))}"
            solved = cached.get(gk)
            if solved is None or len(solved) != len(turns):
                solved = [bool(grade(t, gold[sid]["answer"])) for _, t in turns]
                n_graded += len(turns)
            grades[gk] = solved
            items.append((split, r, turns, solved))
    if n_graded:
        gpath.write_text(json.dumps({"key": gkey, "grades": grades}), encoding="utf-8")
        os.chmod(gpath, 0o600)
    print(f"turn_grades: turns={sum(len(v) for v in grades.values())} graded_now={n_graded} "
          f"from_cache={sum(len(v) for v in grades.values()) - n_graded}")
    pre = {split: sg.solved_precheck([(r, [t for _, t in turns], sv) for s, r, turns, sv in items if s == split])
           for split in ("train", "dev")}
    for split, v in pre.items():
        print(f"{split}_solved_gate: n={v['n']} no_student_turn={v['no_student_turn']} "
              f"rule_vs_ever_solved={gp._f(v['rule_vs_ever_solved'])} "
              f"mismatch_a_no_boxed={v['mismatch_a_no_boxed']} "
              f"mismatch_b_boxed_rule_wrong={v['mismatch_b_boxed_rule_wrong']} "
              f"mismatch_c_rule_correct_record_not={v['mismatch_c_rule_correct_record_not']}")
    stop = [f"SOLVED_GATE_{s.upper()}" for s, v in pre.items()
            if v["rule_vs_ever_solved"] is None or v["rule_vs_ever_solved"] < sg.SELF_CHECK_MIN]
    pre_extra = [(f"{s}_rule_vs_ever_solved", gp._f(v["rule_vs_ever_solved"])) for s, v in pre.items()]
    if stop:
        return _receipt("T060_STAGE1_STOP_SOLVED_GATE", 2, 0, 0, pre_extra + [("stop_reasons", ",".join(stop))])
    if a.precheck_only:
        return _receipt("T060_PRECHECK_OK", 0, 0, 0, pre_extra)

    # ---------------------------------------------------------------- 1. spines
    problems = [{"source_id": s, **gold_train[s]} for s in sorted(t_ids)]
    problems += [{"source_id": s, **gold_dev[s]} for s in sorted(d_ids)]
    spine_recs = await qc.run_spines(chat, prompts["spine_prompt.txt"], problems, grade,
                                     run_dir / "spines.jsonl", prompt_sha=prompt_sha["spine_prompt.txt"],
                                     concurrency=a.concurrency)
    sp_out: Counter = Counter(o for r in spine_recs.values() for o in r["outcomes"])
    spines = {sid: r["spine"] for sid, r in spine_recs.items()}
    drop_t = sum(spines.get(s) is None for s in t_ids)
    drop_d = sum(spines.get(s) is None for s in d_ids)
    ks = [len(v["steps"]) for v in spines.values() if v]
    k_mean = sum(ks) / len(ks) if ks else None
    k_hist = Counter(ks)
    tries = Counter(len(r["outcomes"]) for r in spine_recs.values() if r["spine"] is not None)
    spine_stats = {
        "calls": sum(sp_out.values()), "outcomes": dict(sp_out),
        "dropped_train": drop_t, "dropped_dev": drop_d,
        "drop_share_train": _rate(drop_t, len(t_ids)), "drop_share_dev": _rate(drop_d, len(d_ids)),
        "k_mean": k_mean, "k_hist": {str(k): v for k, v in sorted(k_hist.items())},
        "accepted_at_try": {str(k): v for k, v in sorted(tries.items())},
    }
    print(f"spine: calls={spine_stats['calls']} outcomes={dict(sp_out)} dropped_train={drop_t}/{len(t_ids)} "
          f"dropped_dev={drop_d}/{len(d_ids)} k_mean={gp._f(k_mean, 3)} "
          f"k_hist={spine_stats['k_hist']} accepted_at_try={spine_stats['accepted_at_try']}")
    summary: dict[str, Any] = {
        "input_sha256": in_sha, "prompt_sha256": prompt_sha, "vendor_sha256": vendor_sha256(),
        "official_yaml": params, "stubbed_imports": stubbed, "solved_gate": pre, "spine": spine_stats,
        "parquet_sha256": {"train": a.train_parquet_sha256, "val": a.val_parquet_sha256},
        "fixed_definitions": {
            "k_range": [sg.K_MIN, sg.K_MAX], "spine_max_tries": sg.SPINE_MAX_TRIES,
            "label_max_attempts": sg.LABEL_MAX_ATTEMPTS, "distance": "CONSOLIDATED 0 / SOLVED 1 / P_k 1+(K-k)",
            "spine_sampling": qc.SPINE_SAMPLING, "label_sampling": qc.LABEL_SAMPLING,
            "label_retry_sampling": qc.LABEL_RETRY_SAMPLING, "n_eff_min": gp.N_EFF_MIN,
            "boot_draws": gp.BOOT_DRAWS, "seed": gp.SEED, "fast_solve_max_turn": gp.FAST_SOLVE_MAX_TURN,
            "dev_metrics": list(sg.DEV_METRICS),
        },
    }
    out = run_dir / "t060_stage1_summary.json"
    sp_fail = sp_out.get("api_error", 0)
    if _rate(drop_t, len(t_ids)) > sg.SPINE_DROP_STOP or _rate(drop_d, len(d_ids)) > sg.SPINE_DROP_STOP:
        summary["stop"] = ["SPINE_DROP_OVER_20PCT"]
        h = _write_summary(out, summary)
        print(f"summary_json: {out} / sha256: {h}")
        return _receipt("T060_STAGE1_STOP_SPINE_DROP", 2, spine_stats["calls"], sp_fail)

    # ---------------------------------------------------------------- 2. label jobs
    jobs = []
    for split, r, turns, _ in items:
        sid = str(r["source_id"])
        sp = spines.get(sid)
        if sp is None:
            continue
        prob = (gold_train if split == "train" else gold_dev)[sid]["problem"]
        texts = [t for _, t in turns]
        for t in range(1, len(texts) + 1):
            jobs.append({"key": qc.label_key(split, sid, int(r.get("dialogue_idx", -1)), t),
                         "problem": prob, "steps": sp["steps"], "turns": texts[:t]})
    lab_recs = await qc.run_labels(chat, prompts["label_prompt.txt"], jobs, run_dir / "labels.jsonl",
                                   prompt_sha=prompt_sha["label_prompt.txt"], concurrency=a.concurrency)
    want = {j["key"] for j in jobs}
    lab_out: Counter = Counter(o for k, r in lab_recs.items() if k in want for o in r["outcomes"])
    n_lab = len(want)
    first_invalid = sum(1 for k, r in lab_recs.items() if k in want and r["outcomes"][:1] == ["invalid"])
    tech_fail = sum(1 for k, r in lab_recs.items() if k in want and r["label"] is None)
    label_stats = {
        "turns_labeled": n_lab, "calls": sum(lab_out.values()), "outcomes": dict(lab_out),
        "first_call_invalid": first_invalid, "invalid_rate": _rate(first_invalid, n_lab),
        "tech_fail": tech_fail, "tech_fail_rate": _rate(tech_fail, n_lab),
    }
    print(f"label: turns={n_lab} calls={label_stats['calls']} outcomes={dict(lab_out)} "
          f"invalid_rate={gp._f(label_stats['invalid_rate'])} tech_fail_rate={gp._f(label_stats['tech_fail_rate'])}")

    # ---------------------------------------------------------------- 3. segments + analysis
    segs: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    for split, r, turns, solved in items:
        sid = str(r["source_id"])
        didx = int(r.get("dialogue_idx", -1))
        sp = spines.get(sid)
        labels = None
        if sp is not None:
            labels = []
            for t in range(1, len(turns) + 1):
                rec = lab_recs.get(qc.label_key(split, sid, didx, t))
                lab = None if rec is None else rec["label"]
                labels.append(None if lab is None else (int(lab[0]), bool(lab[1])))
        if split == "train":
            dt, metrics = r.get("mean_delta_transfer"), None
        else:
            dt, metrics = None, {m: r.get(m) for m in sg.DEV_METRICS}
        segs[split].append(sg.build_segment(r, spine=sp, labels=labels, solved=solved,
                                            tutor_before=[n for n, _ in turns], delta=dt, metrics=metrics))
    tr = sg.analyse_train(segs["train"])
    dv = sg.analyse_dev(segs["dev"])
    summary.update(label=label_stats, train=tr, dev=dv)

    stop = []
    if label_stats["tech_fail_rate"] is not None and label_stats["tech_fail_rate"] > sg.LABEL_TECH_FAIL_STOP:
        stop.append("LABEL_TECH_FAIL_OVER_1PCT")
    if label_stats["invalid_rate"] is not None and label_stats["invalid_rate"] > sg.LABEL_INVALID_STOP:
        stop.append("LABEL_INVALID_OVER_5PCT")
    for name, res in (("train", tr), ("dev", dv)):
        v = res["self_check"]["label_hi_given_rule_correct"]
        if v is None or v < sg.SELF_CHECK_MIN:
            stop.append(f"LABEL_GATE_{name.upper()}")
    summary["stop"] = stop
    h = _write_summary(out, summary)

    for name, res in (("train", tr), ("dev", dv)):
        sc, h2 = res["self_check"], res["h2"]
        print(f"{name}_excluded: {res['excluded']} / included: {h2['n_included']}/{res['n_segments']}")
        print(f"{name}_label_gate: rule_correct_turns={sc['rule_correct_turns']} "
              f"label_hi_given_rule_correct={gp._f(sc['label_hi_given_rule_correct'])} / report only: "
              f"label_full_turns={sc['label_full_turns']} "
              f"rule_wrong_given_label_full={gp._f(sc['rule_wrong_given_label_full'])}")
        print(f"{name}_record_agreement (report only): n={sc['n']} "
              f"solved_vs_ever_solved={gp._f(sc['solved_vs_ever_solved'])} "
              f"consolidated_vs_worked_boxed={gp._f(sc['consolidated_vs_worked_boxed'])}")
        print(f"{name}_h2: reach_solved={gp._f(h2['reach_solved_rate'])} reach_consolidated={gp._f(h2['reach_consolidated_rate'])} "
              f"steps={h2['n_steps']} nonzero_step_share={gp._f(h2['nonzero_step_share'])} "
              f"problems_multi_scored={h2['problems_multi_scored']} equal_score_share={gp._f(h2['equal_score_problem_share'])}")
    for k in ("all", "gate_ok"):
        c = tr["primary"][k]
        print(f"primary_{k}: n_eff={c['n_eff']} C={gp._f(c['C'])} ci=[{gp._f(c['ci_lo'])}, {gp._f(c['ci_hi'])}]")
    h3 = tr["h3"]
    for k in ("leak_rej", "teach_rej", "any_gate_rej"):
        v = h3[k]
        print(f"h3_{k}: hi={gp._f(v['hi_rate'])} lo={gp._f(v['lo_rate'])} diff={gp._f(v['diff'])} "
              f"ci=[{gp._f(v['ci_lo'])}, {gp._f(v['ci_hi'])}]")
    fs = h3["fast_solve"]
    print(f"h3_fast_solve(<= tutor turn {fs['max_turn']}): n_fast={fs['n_fast']} n_rest={fs['n_rest']} "
          f"leak_rej {gp._f(fs['leak_rej_fast'])}/{gp._f(fs['leak_rej_rest'])} "
          f"teach_rej {gp._f(fs['teach_rej_fast'])}/{gp._f(fs['teach_rej_rest'])}")
    for k, c in tr["descriptive"].items():
        if isinstance(c, dict):
            print(f"train_desc_{k}: n_eff={c['n_eff']} C={gp._f(c['C'])} ci=[{gp._f(c['ci_lo'])}, {gp._f(c['ci_hi'])}]")
        else:
            print(f"train_desc_{k}: {gp._f(c)}")
    for m, block in dv["descriptive"].items():
        for k, c in block.items():
            print(f"dev_desc_{m}_{k}: problems={c['n_problems']} pairs={c['n_pairs']} C={gp._f(c['C'])} "
                  f"ci=[{gp._f(c['ci_lo'])}, {gp._f(c['ci_hi'])}]")
    print(f"dev_sft_signal_too_sparse: {dv['sft_signal_too_sparse']}")
    print(f"summary_json: {out} / sha256: {h}")

    calls = spine_stats["calls"] + label_stats["calls"]
    failures = sp_fail + tech_fail
    pa, pg = tr["primary"]["all"], tr["primary"]["gate_ok"]
    extra = pre_extra + [
        ("train_label_gate", gp._f(tr["self_check"]["label_hi_given_rule_correct"])),
        ("dev_label_gate", gp._f(dv["self_check"]["label_hi_given_rule_correct"])),
        ("n_eff", pa["n_eff"]), ("C_all", gp._f(pa["C"])),
        ("C_all_ci", f"[{gp._f(pa['ci_lo'])}, {gp._f(pa['ci_hi'])}]"),
        ("C_gate_ok", gp._f(pg["C"])), ("C_gate_ok_ci", f"[{gp._f(pg['ci_lo'])}, {gp._f(pg['ci_hi'])}]"),
        ("verdict", tr["verdict"]), ("dev_sft_signal_too_sparse", dv["sft_signal_too_sparse"]),
        ("stop_reasons", ",".join(stop) or "none"),
    ]
    if stop:
        return _receipt("T060_STAGE1_STOP_LINE (verdict for the record, not usable)", 2, calls, failures, extra)
    return _receipt("T060_STAGE1_DONE", 0, calls, failures, extra)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-060 Stage 1: student-side progress graph probe")
    ap.add_argument("--train-synth", required=True)
    ap.add_argument("--dev100", required=True)
    ap.add_argument("--dev500-ids", required=True)
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--val-parquet", required=True)
    ap.add_argument("--train-parquet-sha256", default=sg.EXPECTED_T026_TRAIN_PARQUET_SHA256)
    ap.add_argument("--val-parquet-sha256", default=sg.EXPECTED_T026_VAL_PARQUET_SHA256)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--qwen4-base-url", default=None)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--precheck-only", action="store_true",
                    help="CPU only: prechecks + turn grading + SOLVED gate, then stop (no model call)")
    return ap


def run(argv: Optional[Sequence[str]] = None, *, chat=None, grade=None, check_versions: bool = True) -> int:
    a = build_parser().parse_args(argv)
    if chat is None and not a.precheck_only:
        if not a.qwen4_base_url:
            raise SystemExit("--qwen4-base-url is required without an injected chat backend")
        chat = qc.make_openai_chat(a.qwen4_base_url)
    if grade is None:
        grade = qc.author_grade_fn()
    return asyncio.run(_amain(a, chat, grade, check_versions))


if __name__ == "__main__":
    raise SystemExit(run())
