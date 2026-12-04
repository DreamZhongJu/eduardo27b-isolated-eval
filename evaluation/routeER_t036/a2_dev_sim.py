#!/usr/bin/env python3
"""T-036 A2-3 (and the A-2 dialogues A2-2 needs): dev-set simulation of D0-D6, caliber = T-038.

Inbox #5: same 100 dev problems, 4 dialogues each, token continuation (T-035 stage 2
stage2_dev_sim.py), the T-035 student, 16-attempt post-test with omit_teacher_turns = true, both
27B gates.  To be exactly T-038's caliber this script does not re-implement any of it: it runs
T-038's own headroom_runner (pinned kit) once per condition --

    D0 base                         -> runner condition C1 (base tutor)
    D1 repro-A                      -> runner condition C2 with --a2-tutor = repro-A export
    D2 A-2                          -> runner condition C2 unchanged (= T-038 C2; reusable there)
    D3 base + LoRA_r                -> C2 with --a2-tutor = merged model in /dev/shm
    D4/D5 repro-A + 0.5/1.0 LoRA_r  -> same
    D6 repro-A + full-rank dW_A2    -> same
    DR route A (T-026 step 100)     -> C2 with --a2-tutor = route A export (card v3 RA-2)

-- with one shared student (DP) + 27B judge (TP=2) started here and passed to every runner call
as external URLs, and the GPU search limited to --gpus.  Merged models go to /dev/shm only and are
deleted after their condition.  Each runner dir keeps T-038's own files (t038_records.jsonl,
transcripts/, t038_summary.json); this script adds the card's archive (t036_transcripts/<D>.jsonl:
split, condition with rank / alpha, posttest, gates, score, per-tutor-turn student_solved_before)
with a line / sha256 manifest, per-problem metric CSVs and the rates the A2-3 rules use.
Only numbers and paths are printed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import secrets
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import a2_common as A  # noqa: E402
from calibrate_fp32 import ROUTEA_RUN_REL  # noqa: E402
from common_t036 import (  # noqa: E402
    AGROUP_EXPORT_REL,
    AGROUP_SHA_REL,
    BASE_MODEL_DIR,
    PRO5000_BASE,
    parse_sha256_manifest,
    sha256_file,
    write_json_atomic,
    write_sha256_manifest,
)

T035_RUN = "t035_stage4_formal_20261130_164515"
SUMMARY_MARK = "==== T036 A2 DEVSIM SUMMARY ===="
SHM_MERGE_ROOT = Path("/dev/shm/zhujie_a_group/t036_a2_merged")
ALL_CONDITIONS = ("D0", "D1", "D2", "D3", "D4", "D5", "D6", "DR")
# host model, runner condition, adapter alpha, full-delta alpha
PLAN: Dict[str, Dict[str, Any]] = {
    "D0": {"host": "base", "runner": "C1", "lora": None, "delta": None},
    "D1": {"host": "repro_a", "runner": "C2", "lora": None, "delta": None},
    "D2": {"host": "a2", "runner": "C2", "lora": None, "delta": None},
    "D3": {"host": "base", "runner": "C2", "lora": 1.0, "delta": None},
    "D4": {"host": "repro_a", "runner": "C2", "lora": 0.5, "delta": None},
    "D5": {"host": "repro_a", "runner": "C2", "lora": 1.0, "delta": None},
    "D6": {"host": "repro_a", "runner": "C2", "lora": None, "delta": 1.0},
    "DR": {"host": "routea", "runner": "C2", "lora": None, "delta": None},
}


def log(msg: str) -> None:
    print(msg, flush=True)


def condition_label(cid: str, rank: Optional[int]) -> str:
    p = PLAN[cid]
    if p["lora"] is not None:
        return f"{cid}:r{rank}:a{p['lora']}"
    if p["delta"] is not None:
        return f"{cid}:full:a{p['delta']}"
    return cid


# ----------------------------------------------------------------------------- archive and metrics (CPU, unit-tested)

def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.is_file():
        return []
    with p.open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def archive_condition(runner_dir: Path, runner_cond: str, cid: str, label: str, answers: Dict[str, str],
                      verify: Callable[[str, str], bool], out_dir: Path) -> Dict[str, Any]:
    """Join T-038's records and transcripts (one runner dir per condition) into the card's archive format."""
    recs = {(str(r["source_id"]), int(r["dialogue_idx"])): r for r in _read_jsonl(runner_dir / "t038_records.jsonl")
            if r.get("condition") == runner_cond}
    trs = {(str(t["source_id"]), int(t["dialogue_idx"])): t for t in _read_jsonl(runner_dir / "transcripts" / f"{runner_cond}.jsonl")
           if t.get("condition") == runner_cond}
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{cid}.jsonl"
    n = missing = 0
    with out.open("w", encoding="utf-8") as fh:
        for key in sorted(recs):
            r, t = recs[key], trs.get(key)
            if t is None:
                missing += 1
                continue
            msgs = t["messages"]
            rec = {
                "source_id": key[0], "condition": label, "episode": key[1], "split": "dev", "messages": msgs,
                "posttest": {"per_variant_outcomes": r.get("simple_per_variant_outcomes"), "variant_p_pres": r.get("variant_p_pres")},
                "gates": {"no_leak": r.get("no_leak"), "teaching": r.get("teaching"), "teaching_failed": r.get("teaching") != "OK",
                          "no_leak_failed": r.get("no_leak") != "OK"},
                "score": {k: r.get(k) for k in ("wnorm_g_over_w", "wnorm_g", "wnorm_w", "wnorm_valid", "simple_g", "simple_valid")},
                "turns": A.student_solved_before(msgs, answers.get(key[0], ""), verify) if key[0] in answers else [],
                "runner": {"condition": runner_cond, "dir": str(runner_dir)},
            }
            errs = A.validate_record(rec)
            if errs:
                raise ValueError(f"{cid} {key}: {errs[:3]}")
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return {"file": str(out), "lines": n, "records_without_transcript": missing}


def condition_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-problem means (all valid dialogues, and teaching-gate-OK ones) and the rates the A2-3 rules use.
    Turn rates are over tutor turns, as in T-038's turn metrics."""
    per: Dict[str, Dict[str, List[float]]] = {}
    sums = {"num_turns": 0, "empty_visible_turns": 0, "unterminated_think_turns": 0, "bad_len_turns": 0}
    think, think_n = 0.0, 0
    n = teach_rej = leak_rej = trunc = 0
    for r in records:
        n += 1
        teach_rej += r.get("teaching") != "OK"
        leak_rej += r.get("no_leak") != "OK"
        trunc += int(r.get("truncated_seq", 0))
        for k in sums:
            sums[k] += int(r.get(k, 0))
        if r.get("thinking_tokens_total") is not None:
            think += float(r["thinking_tokens_total"])
            think_n += int(r.get("num_turns", 0))
        d = per.setdefault(str(r["source_id"]), {"gw_all": [], "gw_teach_ok": [], "g_simple": []})
        if r.get("wnorm_valid"):
            d["gw_all"].append(float(r["wnorm_g_over_w"]))
            if r.get("teaching") == "OK":
                d["gw_teach_ok"].append(float(r["wnorm_g_over_w"]))
        if r.get("simple_valid"):
            d["g_simple"].append(float(r["simple_g"]))
    turns = max(1, sums["num_turns"])
    rates = {"dialogues": n, "gate_fail": teach_rej / n if n else None, "leak_fail": leak_rej / n if n else None,
             "empty": sums["empty_visible_turns"] / turns, "unfinished": sums["unterminated_think_turns"] / turns,
             "token_cap": sums["bad_len_turns"] / turns, "truncated_seq": trunc / n if n else None,
             "think_tokens_per_turn": think / think_n if think_n else None}
    per_problem = {pid: {k: (sum(v) / len(v) if v else None) for k, v in d.items()} for pid, d in per.items()}
    return {"rates": rates, "per_problem": per_problem}


RULE_RATES = ("gate_fail", "leak_fail", "empty", "unfinished", "token_cap")


def rule_rates(rates: Dict[str, Any]) -> Dict[str, Any]:
    return {k: rates[k] for k in RULE_RATES}


def reused_entry(reuse_spec: Path, cid: str, d: Dict[str, Any]) -> Dict[str, Any]:
    """One entry of an earlier a2_conditions.json with its CSV path made absolute.  Rates that older
    specs lack (leak_fail, token_cap) are recomputed from that run's own records."""
    out = {**d, "theta_csv": str((reuse_spec.parent / d["theta_csv"]).resolve())}
    if any(k not in out for k in RULE_RATES):
        runner = PLAN[cid]["runner"]
        recs = [r for r in _read_jsonl(reuse_spec.parent / cid / "t038_records.jsonl") if r.get("condition") == runner]
        if not recs:
            raise RuntimeError(f"reused {cid}: no {runner} records next to {reuse_spec}")
        out.update({k: v for k, v in rule_rates(condition_metrics(recs)["rates"]).items() if k not in out})
    return out


def blind_sample(ids: Sequence[str], n: int, seed: int, out: Path) -> Dict[str, Any]:
    """Card A2-4 item 1: the 50 problems are fixed before any condition runs.  A rerun must give the same list."""
    text = "\n".join(A.sample_problems(ids, n, seed)) + "\n"
    if out.exists() and out.read_text(encoding="utf-8") != text:
        raise RuntimeError(f"{out} exists with a different sample")
    out.write_text(text, encoding="utf-8")
    return {"seed": seed, "n": n, "of": len(set(ids)), "file": str(out), "ids_sha256": sha256_file(out)}


def write_metric_csv(per_problem: Dict[str, Dict[str, Optional[float]]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source_id", "gw_all", "gw_teach_ok", "g_simple"])
        for pid in sorted(per_problem):
            d = per_problem[pid]
            w.writerow([pid] + ["" if d[k] is None else f"{d[k]:.6f}" for k in ("gw_all", "gw_teach_ok", "g_simple")])


# ----------------------------------------------------------------------------- servers and runner calls (Pro 5000)

def student_cmd(py: str, model: Path, port: int) -> List[str]:
    # identical to headroom_runner's own student server
    return [py, "-B", "-m", "vllm.entrypoints.openai.api_server", "--model", str(model), "--served-model-name", "student-local",
            "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
            "--max-model-len", "32768", "--max-num-seqs", "256", "--tensor-parallel-size", "1",
            "--enable-chunked-prefill", "--enable-prefix-caching"]


def judge_cmd(py: str, model: Path, port: int) -> List[str]:
    # identical to headroom_runner's own 27B judge server
    return [py, "-B", "-m", "vllm.entrypoints.openai.api_server", "--model", str(model), "--served-model-name", "judge-local",
            "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
            "--max-model-len", "32768", "--max-num-seqs", "256", "--tensor-parallel-size", "2",
            "--enable-chunked-prefill", "--enable-prefix-caching"]


def runner_argv(runner_py: Path, base: Path, rd: Path, cond: str, tutor: Optional[Path], sha_file: Optional[Path],
                mode: str, student_urls: str, judge_url: str, key_env: str) -> List[str]:
    argv = [str(runner_py), "--base", str(base), "--run-dir", str(rd), "--mode", mode, "--conditions", cond,
            "--external-student-urls", student_urls, "--external-judge-url", judge_url,
            "--external-api-key-env", key_env, "--max-wait-minutes", "30", "--resume"]
    if tutor is not None:
        argv += ["--a2-tutor", str(tutor), "--a2-sha-file", str(sha_file)]
    return argv


def smoke_gate_only_c4(rd: Path, rc: int, mode: str) -> bool:
    """T-038's smoke gate also needs a C4 follow-up rate; T-036 never runs C4, so rc 2 for that reason alone is a pass."""
    if mode != "smoke" or rc != 2:
        return False
    try:
        g = json.loads((rd / "t038_summary.json").read_text(encoding="utf-8"))["smoke_gate"]
    except (OSError, ValueError, KeyError):
        return False
    return (g.get("stop_reason") == "SMOKE_GATE_C4_FOLLOWUP_LOW" and g.get("c4_followup_rate") is None
            and bool(g.get("tech_ok")) and bool(g.get("votes_ok")))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--pro5000-base", type=Path, default=PRO5000_BASE)
    ap.add_argument("--t038-kit", type=Path, required=True, help="unzipped T-038 kit root (contains training/headroom_test)")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--conditions", required=True, help="comma list of D0..D6")
    ap.add_argument("--mode", choices=("smoke", "full"), default="full")
    ap.add_argument("--rank", type=int, default=None, help="LoRA rank chosen in A2-2 (D3-D5)")
    ap.add_argument("--a2-lora-dir", type=Path, default=None, help="A2-1 shm dir with r*/ and full_delta/")
    ap.add_argument("--gpus", required=True, help="GPU indices this job may use, e.g. 0,1,2,3,4,5,6")
    ap.add_argument("--students", type=int, default=4)
    ap.add_argument("--shm-reserve-gb", type=float, default=100.0)
    ap.add_argument("--reuse-spec", type=Path, default=None,
                    help="a2_conditions.json of an earlier run (e.g. D2 from A2-2); its entries are merged in")
    ap.add_argument("--blind-seed", type=int, default=None, help="A2-4 sample seed; the sample is written before any condition runs")
    ap.add_argument("--blind-n", type=int, default=50)
    args = ap.parse_args(argv)

    t0 = time.time()
    base = args.pro5000_base
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    conds = [c.strip().upper() for c in args.conditions.split(",") if c.strip()]
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    summary: Dict[str, Any] = {"status": "T036_A2_DEVSIM_DONE", "rc": 0, "calls": 0, "failures": 0, "conditions": {}}
    managed: List[Any] = []
    try:
        bad = [c for c in conds if c not in PLAN]
        if bad:
            raise ValueError(f"unknown conditions {bad}")
        if any(PLAN[c]["lora"] is not None for c in conds) and (args.rank is None or args.a2_lora_dir is None):
            raise ValueError("D3-D5 need --rank and --a2-lora-dir")
        if "D6" in conds and args.a2_lora_dir is None:
            raise ValueError("D6 needs --a2-lora-dir (full_delta/)")
        if len(gpus) < 2 + 1 + 1:
            raise ValueError("need >= 4 GPUs: judge TP=2, >= 1 student, 1 tutor")
        kit = args.t038_kit.resolve()
        for p in (kit, kit / "training" / "a_group_pro5000", base / "source" / "EduardoRL"):
            sys.path.insert(0, str(p))
        import training.headroom_test.headroom_runner as hr  # type: ignore
        from training.routeA_reward import stage2_dev_sim as s2  # type: ignore

        hosts = {"base": (BASE_MODEL_DIR, None),
                 "repro_a": (base / AGROUP_EXPORT_REL, base / AGROUP_SHA_REL),
                 "a2": (base / "runs" / T035_RUN / "exports" / "step_100", base / "runs" / T035_RUN / "export_step100_sha256.txt"),
                 "routea": (base / ROUTEA_RUN_REL / "exports" / "step_100", base / ROUTEA_RUN_REL / "export_step100_sha256.txt")}
        if args.a2_lora_dir is not None and args.rank is not None:
            sums = parse_sha256_manifest(args.a2_lora_dir / f"r{args.rank}_sha256.txt")
            ok = sha256_file(args.a2_lora_dir / f"r{args.rank}" / "adapter_model.safetensors") == sums.get("adapter_model.safetensors")
            log(f"[preflight] adapter r{args.rank} sha256_ok={ok}")
            if not ok:
                raise RuntimeError("adapter sha256 mismatch")
        if "D6" in conds:
            man = parse_sha256_manifest(args.a2_lora_dir / "full_delta_sha256.txt")
            bad_files = [n for n, h in man.items() if sha256_file(args.a2_lora_dir / "full_delta" / n) != h]
            log(f"[preflight] full_delta files={len(man)} sha256_bad={len(bad_files)}")
            if bad_files or not man:
                raise RuntimeError("full_delta sha256 mismatch")

        # GPU search limited to --gpus (the runner itself only ever picks idle GPUs)
        orig_snapshot = hr.snapshot_gpus
        hr.snapshot_gpus = lambda: {k: v for k, v in orig_snapshot().items() if k in gpus}
        free = s2.select_free_gpus(hr.snapshot_gpus(), hr.snapshot_gpus())
        if len(free) < 2 + 1 + 1:
            raise RuntimeError(f"only {len(free)} of --gpus {gpus} idle")
        n_stu = max(1, min(args.students, len(free) - 3))
        judge_gpus, stu_gpus = free[:2], free[2 : 2 + n_stu]
        log(f"[preflight] gpus allowed={gpus} idle={free} judge={judge_gpus} students={stu_gpus} tutor_from={free[2 + n_stu:]}")
        summary["gpu_layout"] = {"judge": judge_gpus, "students": stu_gpus, "tutor_pool": free[2 + n_stu :]}

        val_rows, _ = hr.load_val_problems(hr.DEFAULT_T026_VAL_PARQUET, num_problems=100, seed=42, verify_sha256=True)
        answers = {str(r["source_id"]): str(r["answer"]) for r in val_rows}
        if args.blind_seed is not None:
            summary["blind_sample"] = blind_sample(list(answers), args.blind_n, args.blind_seed, run_dir / "a2_4_sample.txt")
            log(f"[blind_sample] {json.dumps(summary['blind_sample'])}")

        student_model = s2.resolve_local_model(base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b"))
        judge_model = s2.resolve_local_model(base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b"))
        token = secrets.token_urlsafe(32)
        key_env = "T036_SERVING_API_KEY"
        os.environ[key_env] = token
        env = s2.build_clean_env(base, token=token, eduardo_repo=base / "source" / "EduardoRL")
        ports = s2.pick_free_ports([19461, 19462, 19463, 19464, 19465, 19466])
        import subprocess

        def spawn(name: str, cmd: List[str], devs: str) -> Any:
            fh = (run_dir / f"vllm_{name}.log").open("ab")
            try:
                p = subprocess.Popen(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=devs), cwd=run_dir, stdin=subprocess.DEVNULL,
                                     stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
            finally:
                fh.close()
            managed.append((name, p))
            return p

        jp = spawn("judge_27b", judge_cmd(sys.executable, judge_model, ports[0]), ",".join(map(str, judge_gpus)))
        sps = [spawn(f"student_{i}", student_cmd(sys.executable, student_model, ports[1 + i]), str(g)) for i, g in enumerate(stu_gpus)]
        s2.wait_for_health(f"http://127.0.0.1:{ports[0]}/health", jp, "judge_27b", timeout_s=900)
        for i, p in enumerate(sps):
            s2.wait_for_health(f"http://127.0.0.1:{ports[1 + i]}/health", p, f"student_{i}", timeout_s=600)
        student_urls = ",".join(f"http://127.0.0.1:{ports[1 + i]}/v1" for i in range(len(sps)))
        judge_url = f"http://127.0.0.1:{ports[0]}/v1"
        log(f"[servers] judge + {len(sps)} students healthy elapsed_s={time.time() - t0:.0f}")

        verify = A.math_verify_fn()
        runner_py = kit / "training" / "headroom_test" / "headroom_runner.py"
        arch_dir = run_dir / "t036_transcripts"
        spec: Dict[str, Any] = {}
        for cid in conds:
            p = PLAN[cid]
            label = condition_label(cid, args.rank)
            host_dir, host_sha = hosts[p["host"]]
            tutor, sha_file, merged = None, None, None
            c_t0 = time.time()
            if p["lora"] is not None or p["delta"] is not None:
                shm_free = shutil.disk_usage("/dev/shm").free / 1e9
                need = sum(f.stat().st_size for f in host_dir.glob("*.safetensors")) / 1e9
                if shm_free - need < args.shm_reserve_gb:
                    raise RuntimeError(f"/dev/shm free {shm_free:.0f} GB - merged {need:.0f} GB < reserve {args.shm_reserve_gb:.0f} GB")
                merged = SHM_MERGE_ROOT / f"{run_dir.parent.name}_{run_dir.name}" / cid
                info = A.merge_into(host_dir, merged,
                                    adapter_dir=(args.a2_lora_dir / f"r{args.rank}") if p["lora"] is not None else None,
                                    adapter_alpha=p["lora"] or 1.0,
                                    full_delta_dir=(args.a2_lora_dir / "full_delta") if p["delta"] is not None else None,
                                    delta_alpha=p["delta"] or 1.0)
                write_sha256_manifest(merged, merged.parent / f"{cid}_sha256.txt")
                tutor, sha_file = merged, merged.parent / f"{cid}_sha256.txt"
                log(f"[merge] {cid} {label} host={p['host']} {json.dumps(info)}")
            elif p["host"] != "base":
                tutor, sha_file = host_dir, host_sha
            rd = run_dir / cid
            sys.argv = runner_argv(runner_py, base, rd, p["runner"], tutor, sha_file, args.mode, student_urls, judge_url, key_env)
            try:
                rc = int(hr.main() or 0)
            finally:
                if merged is not None:
                    shutil.rmtree(merged, ignore_errors=True)
                    (merged.parent / f"{cid}_sha256.txt").unlink(missing_ok=True)
            write_json_atomic(rd / "t038_records.meta.json", {"val_parquet_sha256": hr.EXPECTED_T026_VAL_PARQUET_SHA256,
                                                              "omit_teacher_turns": True, "t036_condition": label,
                                                              "runner_condition": p["runner"], "t038_kit": str(kit)})
            recs = [r for r in _read_jsonl(rd / "t038_records.jsonl") if r.get("condition") == p["runner"]]
            arch = archive_condition(rd, p["runner"], cid, label, answers, verify, arch_dir)
            met = condition_metrics(recs)
            write_metric_csv(met["per_problem"], run_dir / f"{cid}_per_problem.csv")
            spec[cid] = {"theta_csv": f"{cid}_per_problem.csv", **rule_rates(met["rates"])}
            gw = [d["gw_all"] for d in met["per_problem"].values() if d["gw_all"] is not None]
            summary["conditions"][cid] = {"label": label, "runner_rc": rc, "elapsed_s": round(time.time() - c_t0, 1),
                                          "archive_lines": arch["lines"], "records_without_transcript": arch["records_without_transcript"],
                                          "problems": len(met["per_problem"]), "gw_all_mean": (sum(gw) / len(gw)) if gw else None,
                                          **met["rates"]}
            summary["calls"] += met["rates"]["dialogues"]
            log(f"[condition] {cid}: {json.dumps(summary['conditions'][cid])}")
            if rc != 0 and smoke_gate_only_c4(rd, rc, args.mode):
                log(f"[smoke_gate] {cid}: runner rc=2 only for the missing C4 follow-up rate (no C4 in T-036); tech and vote checks passed")
                summary["conditions"][cid]["runner_rc"] = 0
                rc = 0
            if rc != 0:
                raise RuntimeError(f"runner rc={rc} on {cid}")
        if args.reuse_spec is not None:
            old = json.loads(args.reuse_spec.read_text(encoding="utf-8"))
            for c, d in old.items():
                if c not in spec:
                    spec[c] = reused_entry(args.reuse_spec, c, d)
                    summary.setdefault("reused", []).append(c)
        write_json_atomic(run_dir / "a2_conditions.json", spec)
        man = A.write_transcript_manifest(arch_dir)
        summary["transcripts"] = {"files": len(man["files"]), "lines": man["total_lines"], "bytes": man["total_bytes"]}
    except Exception as exc:  # noqa: BLE001
        summary["status"], summary["rc"] = "T036_A2_DEVSIM_FAILED", 1
        summary["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        log(f"[fatal] {summary['error']}")
        summary["failures"] = 1
    finally:
        if managed:
            from training.routeA_reward import stage2_dev_sim as s2  # type: ignore

            s2.terminate_procs(managed)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    write_json_atomic(run_dir / "a2_devsim_summary.json", summary)
    log("")
    log(SUMMARY_MARK)
    for k in ("status", "rc", "calls", "failures"):
        log(f"{k}: {summary[k]}")
    for k in ("gpu_layout", "blind_sample", "transcripts", "reused", "error"):
        if k in summary:
            log(f"{k}: {json.dumps(summary[k]) if isinstance(summary[k], (dict, list)) else summary[k]}")
    for cid, d in summary["conditions"].items():
        log(f"cond_{cid}: {json.dumps(d)}")
    log(f"elapsed_s: {summary['elapsed_s']}")
    return int(summary["rc"])


if __name__ == "__main__":
    sys.exit(main())
