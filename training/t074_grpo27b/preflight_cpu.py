"""T-074 Stage 0 read-only CPU preflight for Pro 5000 (0 GPU, 0 model calls, 0 Agnes).

Verifies:
1. Disk free space on ``/data`` and ``/dev/shm`` (read-only).
2. T-053 SFT merged weights (shard sha256, config, ``chat_template.jinja``
   ``preserve_thinking`` support) + ``/data`` adapter backup & base weights.
3. T-061 pre-spine ``pool_ids.jsonl`` (1,389 IDs), disjoint from Dev-100 and
   Dev-500, and deterministic ``seed=42`` sampling of ``train_128`` + ``smoke_24``.
4. Grader versions (``math-verify==0.8.0``, ``latex2sympy2-extended==1.10.2``,
   ``latex2sympy2==1.5.4``), ``verl`` ``vanilla`` policy loss resolution,
   ``vllm`` LoRA support, and student/Qwen4 weight paths.
5. Synthetic reward/group check & Hydra ``--check-only`` config verification.

Prints ONLY counts, hashes, versions, and status flags — never prints problem
text, answers, or transcripts.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as importlib_meta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Optional, Sequence

from training.t074_grpo27b import config as tcfg
from training.t074_grpo27b import pool_sampler as ps
from training.t074_grpo27b import reward_t074 as rw


def _sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _free_gib(path: str) -> float:
    st = shutil.disk_usage(path)
    return st.free / (1024.0 ** 3)


def check_grader_versions() -> dict[str, Any]:
    found: dict[str, Optional[str]] = {}
    mismatches: dict[str, Any] = {}
    for pkg, expected in tcfg.EXPECTED_GRADER_VERSIONS.items():
        try:
            ver = importlib_meta.version(pkg)
        except importlib_meta.PackageNotFoundError:
            ver = None
        found[pkg] = ver
        if ver != expected:
            mismatches[pkg] = {"expected": expected, "found": ver}
    return {"ok": len(mismatches) == 0, "found": found, "mismatches": mismatches}


def check_sft_weights(
    *,
    merged_dir: Path = tcfg.SFT_MERGED_DIR,
    adapter_dir: Path = tcfg.SFT_ADAPTER_BACKUP_DIR,
    base_dir: Path = tcfg.SFT_BASE_DIR,
    skip_large_hash: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "merged_dir": str(merged_dir),
        "merged_exists": merged_dir.is_dir(),
        "adapter_dir": str(adapter_dir),
        "adapter_exists": adapter_dir.is_dir(),
        "base_dir": str(base_dir),
        "base_exists": base_dir.is_dir(),
        "shards_ok": False,
        "adapter_ok": False,
        "preserve_thinking_in_template": False,
        "config_arch": None,
    }
    if merged_dir.is_dir():
        cfg_path = merged_dir / "config.json"
        if cfg_path.is_file():
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            out["config_arch"] = cfg_data.get("architectures")
        tpl_path = merged_dir / "chat_template.jinja"
        if tpl_path.is_file():
            tpl = tpl_path.read_text(encoding="utf-8")
            out["preserve_thinking_in_template"] = "preserve_thinking" in tpl
            out["chat_template_sha256"] = _sha256_file(tpl_path)

        shard_checks: dict[str, Any] = {}
        all_ok = True
        for name, expected in tcfg.EXPECTED_SFT_SHARD_SHA256.items():
            sp = merged_dir / name
            if not sp.is_file():
                shard_checks[name] = {"exists": False, "matched": False}
                all_ok = False
            elif skip_large_hash:
                shard_checks[name] = {"exists": True, "bytes": sp.stat().st_size, "matched": "skipped"}
            else:
                got = _sha256_file(sp)
                matched = got == expected
                shard_checks[name] = {"exists": True, "bytes": sp.stat().st_size, "sha256": got, "matched": matched}
                if not matched:
                    all_ok = False
        out["shard_checks"] = shard_checks
        out["shards_ok"] = all_ok

    if adapter_dir.is_dir():
        ad_ok = True
        ad_checks: dict[str, Any] = {}
        for name, expected in tcfg.EXPECTED_SFT_ADAPTER_SHA256.items():
            ap = adapter_dir / name
            if not ap.is_file():
                ad_checks[name] = {"exists": False, "matched": False}
                ad_ok = False
            else:
                got = _sha256_file(ap)
                matched = got == expected
                ad_checks[name] = {"exists": True, "bytes": ap.stat().st_size, "sha256": got, "matched": matched}
                if not matched:
                    ad_ok = False
        out["adapter_checks"] = ad_checks
        out["adapter_ok"] = ad_ok

    return out


def check_verl_and_vllm() -> dict[str, Any]:
    res: dict[str, Any] = {
        "verl_version": None,
        "vllm_version": None,
        "peft_version": None,
        "torch_version": None,
        "vanilla_loss_ok": False,
        "vanilla_loss_fn": None,
        "lora_vllm_ok": False,
    }
    for key, pkg in (
        ("verl_version", "verl"),
        ("vllm_version", "vllm"),
        ("peft_version", "peft"),
        ("torch_version", "torch"),
    ):
        try:
            res[key] = importlib_meta.version(pkg)
        except importlib_meta.PackageNotFoundError:
            res[key] = None

    try:
        from verl.trainer.ppo.core_algos import (
            compute_policy_loss_dppo_tv,
            compute_policy_loss_vanilla,
            get_policy_loss_fn,
        )
        fn = get_policy_loss_fn("vanilla")
        res["vanilla_loss_fn"] = getattr(fn, "__name__", str(fn))
        res["vanilla_loss_ok"] = (fn is compute_policy_loss_vanilla) and (fn is not compute_policy_loss_dppo_tv)
    except Exception as exc:
        res["vanilla_loss_error"] = repr(exc)

    try:
        from verl.workers.config.model import HFModelConfig
        from verl.workers.rollout.vllm_rollout.utils import get_vllm_max_lora_rank
        max_r = get_vllm_max_lora_rank(int(tcfg.T074_HYPERPARAMS["lora_rank"]))
        res["vllm_max_lora_rank"] = int(max_r)
        res["hf_model_has_lora_rank"] = hasattr(HFModelConfig, "__dataclass_fields__") and (
            "lora_rank" in HFModelConfig.__dataclass_fields__
        )
        res["lora_vllm_ok"] = bool(res["hf_model_has_lora_rank"] and int(max_r) >= int(tcfg.T074_HYPERPARAMS["lora_rank"]))
    except Exception as exc:
        res["lora_vllm_error"] = repr(exc)

    return res


def check_pool_and_sample(
    *,
    pool_ids_path: Path = tcfg.T061_POOL_IDS_JSONL,
    dev500_ids_path: Path = tcfg.DEV500_IDS_JSONL,
    dev100_parquet: Path = tcfg.DEV100_VAL_PARQUET,
    out_dir: Optional[Path] = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "pool_ids_exists": pool_ids_path.is_file(),
        "pool_1389_ok": False,
    }
    if not pool_ids_path.is_file():
        return out

    pool_ids = ps.load_jsonl_ids(pool_ids_path)
    forbidden: set[str] = set()
    if dev500_ids_path.is_file():
        forbidden.update(ps.load_jsonl_ids(dev500_ids_path))
    if dev100_parquet.is_file():
        try:
            import pyarrow.parquet as pq
            tbl = pq.read_table(dev100_parquet, columns=["extra_info"])
            for row in tbl.to_pylist():
                ei = row.get("extra_info") or {}
                sid = ei.get("source_id")
                if sid:
                    forbidden.add(str(sid))
        except Exception as exc:
            out["dev100_read_warn"] = repr(exc)

    split = ps.sample_train_and_smoke(
        pool_ids,
        train_size=int(tcfg.T074_HYPERPARAMS["train_pool_size"]),
        smoke_size=int(tcfg.T074_HYPERPARAMS["smoke_pool_size"]),
        seed=int(tcfg.T074_HYPERPARAMS["pool_sample_seed"]),
        expected_pool_size=int(tcfg.T074_HYPERPARAMS["pool_expected_count"]),
        forbidden_ids=forbidden,
    )
    out.update({k: v for k, v in split.items() if k not in ("train_ids", "smoke_ids")})
    out["pool_1389_ok"] = (
        split["pool_size"] == 1389
        and split["train_size"] == 128
        and split["smoke_size"] == 24
        and split["train_smoke_overlap"] == 0
        and split["forbidden_overlap"] == 0
    )
    if out_dir is not None:
        paths = ps.write_manifest_summary_0600(out_dir, split)
        out["manifest_summary_path"] = str(paths["summary"])
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-074 Stage 0 read-only CPU preflight on Pro 5000")
    ap.add_argument("--base", type=Path, default=tcfg.BASE)
    ap.add_argument("--run-dir", type=Path, default=tcfg.RUN_DIR)
    ap.add_argument("--eduardo-config-dir", type=Path, default=None)
    ap.add_argument("--skip-large-hash", action="store_true")
    ap.add_argument("--write-manifests", action="store_true")
    args = ap.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    data_free = _free_gib("/data") if Path("/data").exists() else -1.0
    shm_free = _free_gib("/dev/shm") if Path("/dev/shm").exists() else -1.0

    graders = check_grader_versions()
    sft = check_sft_weights(skip_large_hash=args.skip_large_hash)
    verl_vllm = check_verl_and_vllm()
    manifest_dir = (args.run_dir / "manifests") if args.write_manifests else None
    pool = check_pool_and_sample(out_dir=manifest_dir)

    student_ok = tcfg.STUDENT_MODEL_DIR.is_dir()
    qwen4_ok = tcfg.QWEN4_JUDGE_DIR.is_dir()

    # Optional Hydra check-only if eduardo_config_dir provided
    hydra_check: dict[str, Any] = {"skipped": True}
    cfg_dir = args.eduardo_config_dir or (args.base / "source" / "EduardoRL" / "eduardo" / "configs")
    if cfg_dir.is_dir() and verl_vllm.get("vanilla_loss_ok"):
        try:
            from training.t074_grpo27b import trainer_entry as te
            tmp_work = args.run_dir / "preflight"
            tmp_work.mkdir(parents=True, exist_ok=True)
            for k, v in (
                ("USER", os.environ.get("USER", "preflight")),
                ("SERVING_API_KEY", "EMPTY"),
                ("WORK_DIR", str(tmp_work)),
                ("EDUARDO_RECIPE_DIR", str(cfg_dir.parent)),
                ("EXPERIMENT", "t074_preflight_dryrun"),
                ("JUDGE_API_BASE", "http://127.0.0.1:1/v1"),
                ("STUDENT_API_BASE", "http://127.0.0.1:2/v1"),
            ):
                os.environ.setdefault(k, v)
            res = te.run_trainer(
                eduardo_config_dir=cfg_dir,
                work_dir=tmp_work,
                ckpt_dir=Path("/dev/shm/zhujie_a_group/t074_ckpt_dryrun"),
                raytmp=tmp_work / "raytmp",
                train_parquet=tcfg.T061_POOL_TRAIN_PARQUET,
                val_parquet=tcfg.DEV100_VAL_PARQUET,
                total_steps=2,
                check_only=True,
            )
            hydra_check = {"skipped": False, "ok": res["rc"] == 0, "verified": res["verified"]}
        except Exception as exc:
            hydra_check = {"skipped": False, "ok": False, "error": repr(exc)}

    # Synthetic reward check (mirrors design_check.py)
    rec = rw.score_lesson([(6, 6), (0, 5), (0, 5)], teaching_ok=True, no_leak_ok=True)
    assert abs(rec.raw_score - (1.0 / 3.0)) < 1e-12 and rec.train_score == rec.raw_score
    rec0 = rw.score_lesson([(6, 6), (0, 5), (0, 5)], teaching_ok=False, no_leak_ok=True)
    assert rec0.train_score == 0.0 and rec0.reject_category == "teaching_only"

    report = {
        "data_free_gib": round(data_free, 2),
        "shm_free_gib": round(shm_free, 2),
        "graders": graders,
        "sft": sft,
        "verl_vllm": verl_vllm,
        "pool": pool,
        "student_model_exists": student_ok,
        "qwen4_model_exists": qwen4_ok,
        "hydra_check": hydra_check,
        "layout": tcfg.LAYOUT_27B_DEDICATED,
    }
    report_path = args.run_dir / "preflight" / "preflight_cpu_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    all_ok = (
        graders["ok"]
        and sft["merged_exists"]
        and sft["shards_ok"]
        and sft["adapter_ok"]
        and sft["preserve_thinking_in_template"]
        and verl_vllm["vanilla_loss_ok"]
        and verl_vllm["lora_vllm_ok"]
        and pool["pool_1389_ok"]
        and student_ok
        and qwen4_ok
        and (hydra_check.get("ok", True) if not hydra_check.get("skipped") else True)
    )

    print(f"report_json: {report_path}")
    print(f"status: {'PREFLIGHT_OK' if all_ok else 'PREFLIGHT_NEEDS_ATTENTION'}")
    print(f"rc: {0 if all_ok else 1}")
    print("calls: 0")
    print("failures: 0")
    print(f"data_free_gib: {data_free:.2f}")
    print(f"shm_free_gib: {shm_free:.2f}")
    print(f"graders_ok: {graders['ok']}")
    print(f"sft_merged_ok: {sft['merged_exists'] and sft['shards_ok']}")
    print(f"sft_adapter_ok: {sft['adapter_ok']}")
    print(f"preserve_thinking_in_template: {sft['preserve_thinking_in_template']}")
    print(f"vanilla_loss_ok: {verl_vllm['vanilla_loss_ok']}")
    print(f"vanilla_loss_fn: {verl_vllm['vanilla_loss_fn']}")
    print(f"lora_vllm_ok: {verl_vllm['lora_vllm_ok']}")
    print(f"pool_1389_ok: {pool['pool_1389_ok']}")
    print(f"train_order_sha256: {pool.get('train_order_sha256', 'N/A')}")
    print(f"smoke_order_sha256: {pool.get('smoke_order_sha256', 'N/A')}")
    print(f"student_model_exists: {student_ok}")
    print(f"qwen4_model_exists: {qwen4_ok}")
    print(f"hydra_check_ok: {hydra_check.get('ok', 'skipped')}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
