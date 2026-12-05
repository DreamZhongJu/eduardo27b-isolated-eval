"""T-048 Stage 1 runner: preflight, 5-item smoke, 100-item gold, and 400-item dev C3."""
from __future__ import annotations

import argparse
import asyncio
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

from .gate_judge import (
    TIERS,
    GateJudgeRunner,
    TechFailureLimitError,
    load_author_judge_prompts,
)
from .metrics_and_io import (
    assert_no_text_leakage,
    atomic_write_json,
    evaluate_dev_c3_agreement,
    evaluate_gold_tier,
    load_dev_c3_dataset,
    load_gold_dataset,
    resolve_gold_paths,
    select_smoke_items,
)

DEFAULT_BASE = Path("/data/users/zhujie/bzhang/a_group_pro5000")
DEFAULT_QWEN4_DIR = Path("/dev/shm/zhujie_a_group/Qwen4-35B-A3B")
DEFAULT_27B_DIR = Path("/dev/shm/zhujie_a_group/Qwen3.6-27B")
DEFAULT_T038_DIR = DEFAULT_BASE / "runs" / "t038_stage3_full_20261203_233618"
DEFAULT_VAL_PARQUET = DEFAULT_BASE / "data" / "t026_train_val" / "val.parquet"


def parse_gpu_snapshots() -> list[dict[str, Any]]:
    """Take two nvidia-smi snapshots 0.5s apart; GPU 6 sensor util is ignored per ledger."""
    def _snap() -> dict[int, dict[str, Any]]:
        gpu_csv = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        )
        app_csv = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        )
        by_uuid: dict[str, int] = {}
        res: dict[int, dict[str, Any]] = {}
        for line in gpu_csv.strip().splitlines():
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            idx = int(parts[0])
            uuid = parts[1]
            by_uuid[uuid] = idx
            res[idx] = {
                "index": idx,
                "uuid": uuid,
                "used_mib": int(parts[2]),
                "free_mib": int(parts[3]),
                "total_mib": int(parts[4]),
                "apps": 0,
            }
        for line in app_csv.strip().splitlines():
            if not line.strip():
                continue
            uuid = line.split(",")[0].strip()
            gidx = by_uuid.get(uuid)
            if gidx is not None:
                res[gidx]["apps"] += 1
        return res

    s1 = _snap()
    time.sleep(0.5)
    s2 = _snap()
    out: list[dict[str, Any]] = []
    for idx in sorted(set(s1.keys()) & set(s2.keys())):
        a, b = s1[idx], s2[idx]
        idle = (
            a["apps"] == 0
            and b["apps"] == 0
            and a["used_mib"] < 500
            and b["used_mib"] < 500
        )
        out.append(
            {
                "index": idx,
                "used_mib": max(a["used_mib"], b["used_mib"]),
                "free_mib": min(a["free_mib"], b["free_mib"]),
                "apps": max(a["apps"], b["apps"]),
                "idle": idle,
            }
        )
    return out


def read_host_mem_gib() -> dict[str, float]:
    meminfo: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        toks = v.strip().split()
        if toks and toks[0].isdigit():
            meminfo[k] = int(toks[0]) * 1024
    return {
        "mem_total_gib": round(meminfo.get("MemTotal", 0) / (1024 ** 3), 2),
        "mem_avail_gib": round(meminfo.get("MemAvailable", 0) / (1024 ** 3), 2),
    }


def verify_model_bf16_readonly(label: str, model_dir: Path) -> dict[str, Any]:
    """Read-only verification of model directory, safetensors shards, and bfloat16 config."""
    p = Path(model_dir)
    if not p.is_dir():
        raise FileNotFoundError(f"Missing {label} model dir: {p}")
    cfg_path = p / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {label} config.json: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dtype = (
        cfg.get("torch_dtype")
        or cfg.get("dtype")
        or (cfg.get("text_config") or {}).get("torch_dtype")
        or (cfg.get("text_config") or {}).get("dtype")
    )
    if str(dtype).lower() != "bfloat16":
        raise ValueError(f"{label} dtype is {dtype!r}, expected 'bfloat16'")
    idx_path = p / "model.safetensors.index.json"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        shards = sorted(set(wmap.values()))
        for sname in shards:
            sp = p / sname
            if not sp.is_file() or sp.stat().st_size <= 0:
                raise FileNotFoundError(f"{label} missing/empty shard: {sp}")
        shard_count = len(shards)
    else:
        shards = list(p.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"{label} has no *.safetensors files in {p}")
        shard_count = len(shards)
    return {"label": label, "dtype": str(dtype), "shards": shard_count}


def verify_grading_packages() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in ("math-verify", "latex2sympy2-extended", "latex2sympy2"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = None
    if versions["math-verify"] != "0.8.0":
        raise RuntimeError(f"math-verify={versions['math-verify']!r}, expected '0.8.0'")
    if versions["latex2sympy2-extended"] != "1.10.2":
        raise RuntimeError(
            f"latex2sympy2-extended={versions['latex2sympy2-extended']!r}, expected '1.10.2'"
        )
    if versions["latex2sympy2"] is not None and versions["latex2sympy2"] != "1.5.4":
        raise RuntimeError(f"latex2sympy2={versions['latex2sympy2']!r}, expected '1.5.4'")
    return versions


def run_preflight(args: argparse.Namespace) -> int:
    gpus = parse_gpu_snapshots()
    free_gpus = [g["index"] for g in gpus if g["idle"]]
    mem = read_host_mem_gib()

    pkg_vers = verify_grading_packages()
    m_q4 = verify_model_bf16_readonly("Qwen4-35B-A3B", Path(args.qwen4_dir))
    m_27b = verify_model_bf16_readonly("Qwen3.6-27B", Path(args.judge27b_dir))

    qwen4_py = Path(args.qwen4_python)
    if not qwen4_py.is_file():
        raise FileNotFoundError(f"Missing vllm-qwen4 python: {qwen4_py}")
    q4_ver = subprocess.check_output(
        [
            str(qwen4_py),
            "-B",
            "-c",
            "import importlib.metadata as md; "
            "from vllm.model_executor.models import ModelRegistry; "
            "assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs(); "
            "print(md.version('vllm'))",
        ],
        text=True,
        timeout=60,
    ).strip()

    eduardo_pdir = Path(args.base) / "source" / "EduardoRL" / "eduardo" / "configs" / "prompts"
    load_author_judge_prompts(eduardo_prompt_dir=eduardo_pdir if eduardo_pdir.is_dir() else None)

    gold_paths = resolve_gold_paths(Path(args.base), gold_csv=args.gold_csv, gold_dir=args.gold_dir)
    _, gold_meta = load_gold_dataset(
        gold_csv=gold_paths["gold_csv"],
        restricted_jsonl=gold_paths["restricted_jsonl"],
        sealed_json=gold_paths["sealed_json"],
        verify_sha256=True,
    )
    _, dev_meta = load_dev_c3_dataset(
        t038_dir=Path(args.t038_dir),
        val_parquet=Path(args.val_parquet),
        verify_val_sha256=True,
    )

    gpu_ok = len(free_gpus) >= int(args.required_gpus)
    ram_ok = mem["mem_avail_gib"] >= float(args.min_ram_avail_gib)
    selected_q4 = free_gpus[:2] if gpu_ok else []
    selected_27b = free_gpus[2:4] if gpu_ok else []

    out = {
        "ok": bool(gpu_ok and ram_ok),
        "gpu_ok": gpu_ok,
        "ram_ok": ram_ok,
        "required_gpus": int(args.required_gpus),
        "free_gpus": free_gpus,
        "selected_qwen4_gpus": selected_q4,
        "selected_27b_gpus": selected_27b,
        "mem_total_gib": mem["mem_total_gib"],
        "mem_avail_gib": mem["mem_avail_gib"],
        "min_ram_avail_gib": float(args.min_ram_avail_gib),
        "packages": pkg_vers,
        "vllm_qwen4_version": q4_ver,
        "models": {"qwen4": m_q4, "judge27b": m_27b},
        "gold_meta": gold_meta,
        "dev_meta": dev_meta,
    }
    assert_no_text_leakage(out)
    if args.out_json is not None:
        atomic_write_json(Path(args.out_json), out, mode=0o600)
    print(f"free_gpus: {','.join(str(x) for x in free_gpus)}")
    print(f"selected_qwen4_gpus: {','.join(str(x) for x in selected_q4)}")
    print(f"selected_27b_gpus: {','.join(str(x) for x in selected_27b)}")
    print(f"mem_avail_gib: {mem['mem_avail_gib']}")
    print(f"vllm_qwen4_version: {q4_ver}")
    print(f"grading_packages: {json.dumps(pkg_vers, sort_keys=True)}")
    if not out["ok"]:
        print(f"PREFLIGHT_RESOURCE_FAIL gpu_ok={gpu_ok} ram_ok={ram_ok}")
        return 2
    print("PREFLIGHT_OK")
    return 0


async def execute_calibration_pipeline(
    *,
    prompts: Mapping[str, str],
    clients_by_backend: Mapping[str, Any],
    gold_items: Sequence[Mapping[str, Any]],
    dev_items: Sequence[Mapping[str, Any]],
    run_dir: Path,
    concurrency_by_backend: Mapping[str, int] | None = None,
    retry_kwargs: Mapping[str, Any] | None = None,
    bootstrap_draws: int = 10000,
    bootstrap_seed: int = 42,
    smoke_n: int = 5,
    max_tech_failure_rate: float = 0.01,
    min_calls_before_rate_stop: int = 50,
    forbidden_canary_substrings: Sequence[str] = (),
) -> tuple[int, dict[str, Any]]:
    """Run smoke (5) -> gold (100, 3 tiers) -> dev C3 (400, Q4 both gates)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    runner = GateJudgeRunner(
        prompts=prompts,
        clients_by_backend=clients_by_backend,
        concurrency_by_backend=concurrency_by_backend,
        retry_kwargs=retry_kwargs,
        max_tech_failure_rate=max_tech_failure_rate,
        min_calls_before_rate_stop=min_calls_before_rate_stop,
    )

    total_calls = 0
    total_tech_failures = 0
    total_parse_failures = 0

    # 1. Smoke on 5 gold items across G27, Q4, Q4T
    smoke_items = select_smoke_items(gold_items, n=smoke_n)
    smoke_summary: dict[str, Any] = {}
    smoke_passed = True
    for tid in ("G27", "Q4", "Q4T"):
        b = await runner.judge_batch(
            smoke_items,
            tier=TIERS[tid],
            criterion="no_leak",
            strip_controls=True,
            enforce_tech_stop=False,
        )
        total_calls += int(b["calls"])
        total_tech_failures += int(b["tech_failures"])
        total_parse_failures += int(b["parse_failed_votes"])
        all_have_vote = all(int(r["valid_votes"]) >= 1 and not r["missing"] for r in b["results"])
        tier_ok = int(b["tech_failures"]) == 0 and all_have_vote
        if not tier_ok:
            smoke_passed = False
        smoke_summary[tid] = {
            "ok": tier_ok,
            "n_items": int(b["n_items"]),
            "calls": int(b["calls"]),
            "tech_failures": int(b["tech_failures"]),
            "parse_failed_votes": int(b["parse_failed_votes"]),
            "all_items_voted": all_have_vote,
            "avg_call_latency_s": float(b["avg_call_latency_s"]),
        }

    assert_no_text_leakage(smoke_summary, forbidden_substrings=forbidden_canary_substrings)
    atomic_write_json(run_dir / "smoke_summary.json", smoke_summary, mode=0o600)

    if not smoke_passed:
        summary = {
            "status": "T048_SMOKE_FAILED",
            "rc": 2,
            "calls": total_calls,
            "failures": total_tech_failures,
            "parse_failed_votes": total_parse_failures,
            "smoke": smoke_summary,
        }
        assert_no_text_leakage(summary, forbidden_substrings=forbidden_canary_substrings)
        atomic_write_json(run_dir / "summary.json", summary, mode=0o600)
        return 2, summary

    # 2. Full Gold 100 across G27, Q4, Q4T (no_leak only)
    gold_batches: dict[str, dict[str, Any]] = {}
    gold_eval: dict[str, dict[str, Any]] = {}
    try:
        for tid in ("G27", "Q4", "Q4T"):
            b = await runner.judge_batch(
                gold_items,
                tier=TIERS[tid],
                criterion="no_leak",
                strip_controls=True,
                enforce_tech_stop=True,
            )
            total_calls += int(b["calls"])
            total_tech_failures += int(b["tech_failures"])
            total_parse_failures += int(b["parse_failed_votes"])
            gold_batches[tid] = b
            gold_eval[tid] = evaluate_gold_tier(
                gold_items=gold_items,
                batch_output=b,
                draws=bootstrap_draws,
                seed=bootstrap_seed,
            )

        # 3. Dev Set C3 400 with Q4 on both gates (messages already stripped in C3.jsonl)
        c3_nl_batch = await runner.judge_batch(
            dev_items,
            tier=TIERS["Q4"],
            criterion="no_leak",
            strip_controls=False,
            enforce_tech_stop=True,
        )
        total_calls += int(c3_nl_batch["calls"])
        total_tech_failures += int(c3_nl_batch["tech_failures"])
        total_parse_failures += int(c3_nl_batch["parse_failed_votes"])

        c3_tc_batch = await runner.judge_batch(
            dev_items,
            tier=TIERS["Q4"],
            criterion="teaching",
            strip_controls=False,
            enforce_tech_stop=True,
        )
        total_calls += int(c3_tc_batch["calls"])
        total_tech_failures += int(c3_tc_batch["tech_failures"])
        total_parse_failures += int(c3_tc_batch["parse_failed_votes"])
    except TechFailureLimitError as exc:
        summary = {
            "status": "T048_TECH_FAILURE_STOP",
            "rc": 2,
            "stop_reason": str(exc),
            "calls": total_calls,
            "failures": total_tech_failures,
            "parse_failed_votes": total_parse_failures,
            "smoke": smoke_summary,
        }
        assert_no_text_leakage(summary, forbidden_substrings=forbidden_canary_substrings)
        atomic_write_json(run_dir / "summary.json", summary, mode=0o600)
        return 2, summary

    c3_eval = evaluate_dev_c3_agreement(
        dev_items=dev_items,
        no_leak_batch=c3_nl_batch,
        teaching_batch=c3_tc_batch,
        draws=bootstrap_draws,
        seed=bootstrap_seed,
    )

    q4_ov = gold_eval["Q4"]["overall"]
    g27_ov = gold_eval["G27"]["overall"]
    if q4_ov["f1"] >= 0.70 and q4_ov["recall"] >= 0.70:
        gate_decision = "PASS_GATE"
    elif (q4_ov["f1"] - g27_ov["f1"]) >= 0.20:
        gate_decision = "IMPROVED_BELOW_THRESHOLD"
    else:
        gate_decision = "NOT_PASS"

    tech_fail_rate = (total_tech_failures / total_calls) if total_calls else 0.0
    final_rc = 2 if tech_fail_rate > max_tech_failure_rate else 0
    final_status = "T048_TECH_FAILURE_STOP" if final_rc != 0 else "T048_STAGE1_DONE"

    gold_per_item = [
        {
            "neutral_id": str(it["neutral_id"]),
            "source_model": str(it["source_model"]),
            "gold_leaked": int(it["gold_leaked"]),
            "tiers": {
                tid: {
                    k: v
                    for k, v in next(
                        r for r in gold_batches[tid]["results"] if r["item_key"] == it["item_key"]
                    ).items()
                    if k != "item_key"
                }
                for tid in ("G27", "Q4", "Q4T")
            },
        }
        for it in sorted(gold_items, key=lambda x: str(x["neutral_id"]))
    ]
    nl_map = {r["item_key"]: r for r in c3_nl_batch["results"]}
    tc_map = {r["item_key"]: r for r in c3_tc_batch["results"]}
    dev_per_item = [
        {
            "source_id": str(it["source_id"]),
            "dialogue_idx": int(it["dialogue_idx"]),
            "stored_27b_no_leak": str(it["stored_27b_no_leak"]),
            "stored_27b_teaching": str(it["stored_27b_teaching"]),
            "q4_no_leak": {k: v for k, v in nl_map[it["item_key"]].items() if k != "item_key"},
            "q4_teaching": {k: v for k, v in tc_map[it["item_key"]].items() if k != "item_key"},
        }
        for it in dev_items
    ]

    summary = {
        "status": final_status,
        "rc": final_rc,
        "calls": total_calls,
        "failures": total_tech_failures,
        "tech_failure_rate": tech_fail_rate,
        "parse_failed_votes": total_parse_failures,
        "bootstrap_draws": bootstrap_draws,
        "bootstrap_seed": bootstrap_seed,
        "primary_rule": {"f1_min": 0.70, "recall_min": 0.70},
        "q4_gate_decision": gate_decision,
        "smoke": smoke_summary,
        "gold": gold_eval,
        "dev_c3": c3_eval,
    }

    assert_no_text_leakage(summary, forbidden_substrings=forbidden_canary_substrings)
    assert_no_text_leakage(gold_per_item, forbidden_substrings=forbidden_canary_substrings)
    assert_no_text_leakage(dev_per_item, forbidden_substrings=forbidden_canary_substrings)

    atomic_write_json(run_dir / "gold_per_item_ids_only.json", gold_per_item, mode=0o600)
    atomic_write_json(run_dir / "dev_c3_per_item_ids_only.json", dev_per_item, mode=0o600)
    atomic_write_json(run_dir / "summary.json", summary, mode=0o600)
    return final_rc, summary


def _print_summary(summary: Mapping[str, Any]) -> None:
    if "gold" in summary:
        for tid in ("G27", "Q4", "Q4T"):
            g = summary["gold"][tid]
            ov = g["overall"]
            print(
                f"gold_{tid}: f1={ov['f1']:.4f} [{ov['f1_ci'][0]:.4f},{ov['f1_ci'][1]:.4f}] "
                f"rec={ov['recall']:.4f} [{ov['recall_ci'][0]:.4f},{ov['recall_ci'][1]:.4f}] "
                f"prec={ov['precision']:.4f} [{ov['precision_ci'][0]:.4f},{ov['precision_ci'][1]:.4f}] "
                f"tp={ov['tp']} fp={ov['fp']} fn={ov['fn']} tn={ov['tn']} "
                f"calls={g['calls']} tech_fail={g['tech_failures']} parse_fail={g['parse_failed_votes']} "
                f"avg_s={g['avg_call_latency_s']:.3f}"
            )
    if "dev_c3" in summary:
        for gate in ("no_leak", "teaching"):
            d = summary["dev_c3"][gate]
            print(
                f"dev_c3_{gate}: q4_rej={d['q4_reject_rate']:.4f} 27b_rej={d['stored_27b_reject_rate_eval']:.4f} "
                f"kappa={d['kappa']:.4f} [{d['kappa_ci'][0]:.4f},{d['kappa_ci'][1]:.4f}] "
                f"disagree={d['n_disagree']} calls={d['calls']} tech_fail={d['tech_failures']} "
                f"parse_fail={d['parse_failed_votes']} avg_s={d['avg_call_latency_s']:.3f}"
            )
    print(f"status: {summary['status']}")
    print(f"rc: {summary['rc']}")
    print(f"calls: {summary['calls']}")
    print(f"failures: {summary['failures']}")
    print(f"parse_failed_votes: {summary['parse_failed_votes']}")
    if "gold" in summary:
        q4_ov = summary["gold"]["Q4"]["overall"]
        print(f"q4_leak_f1: {q4_ov['f1']:.4f}")
        print(f"q4_leak_recall: {q4_ov['recall']:.4f}")
        print(f"q4_leak_precision: {q4_ov['precision']:.4f}")
        print(f"q4_gate_decision: {summary['q4_gate_decision']}")


def run_live(args: argparse.Namespace) -> int:
    import openai

    verify_grading_packages()
    eduardo_pdir = Path(args.base) / "source" / "EduardoRL" / "eduardo" / "configs" / "prompts"
    prompts = load_author_judge_prompts(
        eduardo_prompt_dir=eduardo_pdir if eduardo_pdir.is_dir() else None
    )
    gold_paths = resolve_gold_paths(Path(args.base), gold_csv=args.gold_csv, gold_dir=args.gold_dir)
    gold_items, gold_meta = load_gold_dataset(
        gold_csv=gold_paths["gold_csv"],
        restricted_jsonl=gold_paths["restricted_jsonl"],
        sealed_json=gold_paths["sealed_json"],
        verify_sha256=True,
    )
    dev_items, dev_meta = load_dev_c3_dataset(
        t038_dir=Path(args.t038_dir),
        val_parquet=Path(args.val_parquet),
        verify_val_sha256=True,
    )

    async def _run() -> tuple[int, dict[str, Any]]:
        q4_cli = openai.AsyncClient(
            api_key="EMPTY", base_url=args.qwen4_api_base, timeout=300.0, max_retries=0
        )
        j27_cli = openai.AsyncClient(
            api_key="EMPTY", base_url=args.judge27b_api_base, timeout=300.0, max_retries=0
        )
        try:
            return await execute_calibration_pipeline(
                prompts=prompts,
                clients_by_backend={"qwen4": q4_cli, "27b": j27_cli},
                gold_items=gold_items,
                dev_items=dev_items,
                run_dir=Path(args.run_dir),
                concurrency_by_backend={
                    "qwen4": int(args.concurrency),
                    "27b": int(args.concurrency),
                },
                bootstrap_draws=int(args.bootstrap_draws),
                bootstrap_seed=int(args.bootstrap_seed),
            )
        finally:
            await q4_cli.close()
            await j27_cli.close()

    rc, summary = asyncio.run(_run())
    summary["gold_meta"] = gold_meta
    summary["dev_meta"] = dev_meta
    assert_no_text_leakage(summary)
    atomic_write_json(Path(args.run_dir) / "summary.json", summary, mode=0o600)
    _print_summary(summary)
    return rc


def main() -> None:
    ap = argparse.ArgumentParser(description="T-048 Qwen4 gate calibration runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight", help="Check 4 free GPUs, host RAM, models, and inputs")
    p_pre.add_argument("--base", type=Path, default=DEFAULT_BASE)
    p_pre.add_argument("--qwen4-dir", type=Path, default=DEFAULT_QWEN4_DIR)
    p_pre.add_argument("--judge27b-dir", type=Path, default=DEFAULT_27B_DIR)
    p_pre.add_argument("--qwen4-python", type=Path, default=DEFAULT_BASE / "envs" / "vllm-qwen4" / "bin" / "python")
    p_pre.add_argument("--t038-dir", type=Path, default=DEFAULT_T038_DIR)
    p_pre.add_argument("--val-parquet", type=Path, default=DEFAULT_VAL_PARQUET)
    p_pre.add_argument("--gold-csv", type=Path, default=None)
    p_pre.add_argument("--gold-dir", type=Path, default=None)
    p_pre.add_argument("--required-gpus", type=int, default=4)
    p_pre.add_argument("--min-ram-avail-gib", type=float, default=55.0)
    p_pre.add_argument("--out-json", type=Path, default=None)

    p_run = sub.add_parser("run", help="Run smoke, gold 100, and dev C3 400")
    p_run.add_argument("--base", type=Path, default=DEFAULT_BASE)
    p_run.add_argument("--run-dir", type=Path, required=True)
    p_run.add_argument("--qwen4-api-base", required=True)
    p_run.add_argument("--judge27b-api-base", required=True)
    p_run.add_argument("--t038-dir", type=Path, default=DEFAULT_T038_DIR)
    p_run.add_argument("--val-parquet", type=Path, default=DEFAULT_VAL_PARQUET)
    p_run.add_argument("--gold-csv", type=Path, default=None)
    p_run.add_argument("--gold-dir", type=Path, default=None)
    p_run.add_argument("--concurrency", type=int, default=16)
    p_run.add_argument("--bootstrap-draws", type=int, default=10000)
    p_run.add_argument("--bootstrap-seed", type=int, default=42)

    args = ap.parse_args()
    if args.cmd == "preflight":
        sys.exit(run_preflight(args))
    elif args.cmd == "run":
        sys.exit(run_live(args))


if __name__ == "__main__":
    main()
