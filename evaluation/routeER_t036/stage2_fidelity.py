#!/usr/bin/env python3
"""T-036 stage 2: LoRA fidelity (1 GPU) plus the vLLM LoRA engineering check.

1. Per LoRA-target matrix (attn q/k/v/o, linear_attn projections, MLP): exact fp32 SVD of
   delta = W_A - W_base on the GPU; B = U_r S^1/2, A = S^1/2 V_r^T; PEFT adapters for every
   rank in --ranks (bf16).  Norms, conv1d, A_log, dt_bias, embedding stay base.
2. Fidelity on A-group dev-set dialogues (private transcripts written by the T-024/T-033 dev
   sim; never printed): per tutor token KL(A || M) for M = base and base + B_r A_r (merged in
   memory from the bf16 adapter factors), fidelity = 1 - KL(A||LoRA_r)/KL(A||base), top-1
   agreement with A.  Dialogue bootstrap interval on fidelity.
3. vLLM check (rank 32): base + adapter (not merged) vs merged model, prompt log-probs on
   fixed self-written prompts; once with all target modules and once with only the
   linear-attention projections.  Merged models are written one at a time and deleted.
Only numbers are written to stdout and the summary.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from common_t036 import (  # noqa: E402
    AGROUP_EXPORT_REL,
    AGROUP_SHA_REL,
    BASE_MODEL_DIR,
    LINEAR_ATTN_LEAVES,
    PRO5000_BASE,
    TensorReader,
    canonical_name,
    energy_profile,
    fidelity,
    is_lora_target,
    kl_top1_chunk,
    lora_factors_from_svd,
    materialize_merged_model,
    module_path_of,
    module_type,
    safetensors_key_map,
    save_peft_adapter,
    stage2_select,
    teacher_turn_tokens,
    write_json_atomic,
)
from stage1_spectrum import verify_inputs  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


def pick_free_gpu() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    ).stdout
    busy_uuid = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], capture_output=True, text=True
    ).stdout.split()
    uuids = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True
    ).stdout
    busy = {int(l.split(",")[0]) for l in uuids.strip().splitlines() if l.split(",")[1].strip() in busy_uuid}
    for line in out.strip().splitlines():
        idx, mem = (int(x.strip()) for x in line.split(","))
        if mem < 500 and idx not in busy:
            return idx
    raise RuntimeError("no free GPU (memory.used < 500 MiB and no process)")


def discover_dialogue_dir(base: Path) -> Path:
    cands = []
    for d in sorted((base / "runs").glob("*/private_dialogues/*")):
        if d.is_dir() and re.search(r"agroup|a_group", d.name, re.I) and not re.search(r"route", d.name, re.I):
            cands.append((d, len(list(d.glob("*.json")))))
    for d, n in cands:
        log(f"[dialogues] candidate {d} files={n}")
    if len(cands) != 1:
        raise RuntimeError(f"{len(cands)} A-group dialogue dirs found; pass --dialogue-dir")
    return cands[0][0]


def load_model(path: Path, device: str):
    import transformers

    kw = dict(dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True)
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(str(path), **kw)
    except (ValueError, KeyError):
        model = transformers.AutoModelForImageTextToText.from_pretrained(str(path), **kw)
    return model.to(device).eval()


@torch.no_grad()
def hidden_at(model, ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    out = model.model(input_ids=ids[None], use_cache=False)
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return h[0, positions]


@torch.no_grad()
def apply_factors_in_memory(model, factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]], rank: int) -> int:
    by_canon = {canonical_name(p + ".weight"): bf for p, bf in factors.items()}
    n = 0
    for name, param in model.named_parameters():
        c = canonical_name(name)
        if c in by_canon:
            b, a = by_canon[c]
            b = b[:, :rank].to(torch.bfloat16).to(param.device, torch.float32)
            a = a[:rank].to(torch.bfloat16).to(param.device, torch.float32)
            param.data.copy_((param.data.float() + b @ a).to(param.dtype))
            n += 1
    if n != len(by_canon):
        raise RuntimeError(f"in-memory merge matched {n}/{len(by_canon)} modules")
    return n


def bootstrap_fidelity(per_dlg: Dict[str, List[Tuple[float, int]]], variant: str, n_boot: int = 2000, seed: int = 20261129):
    base, var = per_dlg["base"], per_dlg[variant]
    n = len(base)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        kb = sum(base[i][0] for i in idx) / max(1, sum(base[i][1] for i in idx))
        kv = sum(var[i][0] for i in idx) / max(1, sum(var[i][1] for i in idx))
        if kb > 0:
            vals.append(1.0 - kv / kb)
    vals.sort()
    return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]) if vals else (None, None)


def run_vllm(run_dir: Path, tag: str, model: Path, gpu: int, lora: Optional[Path], rank: int) -> Dict[str, Any]:
    out = run_dir / f"vllm_{tag}.json"
    cmd = [sys.executable, "-B", str(HERE / "stage2_vllm_check.py"), "--model", str(model), "--out", str(out),
           "--max-lora-rank", str(rank)]
    if lora is not None:
        cmd += ["--lora-dir", str(lora)]
    with (run_dir / f"vllm_{tag}.log").open("w") as lf:
        rc = subprocess.run(cmd, env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                            stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not out.is_file():
        tail = (run_dir / f"vllm_{tag}.log").read_text(errors="replace").strip().splitlines()[-1:] or [""]
        return {"ok": False, "rc": rc, "error": tail[0][:200]}
    return {"ok": True, **json.loads(out.read_text())}


def compare_logprobs(x: Dict[str, Any], y: Dict[str, Any]) -> Dict[str, float]:
    diffs, agree, n = [], 0, 0
    for px, py in zip(x["prompts"], y["prompts"]):
        for a, b in zip(px["actual"], py["actual"]):
            if a is None or b is None:
                continue
            diffs.append(abs(a - b))
        for a, b in zip(px["top1"], py["top1"]):
            if a is None or b is None:
                continue
            n += 1
            agree += int(a == b)
    return {"max_abs": max(diffs) if diffs else None, "mean_abs": sum(diffs) / len(diffs) if diffs else None,
            "top1_agree": agree / n if n else None, "positions": len(diffs)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--pro5000-base", type=Path, default=PRO5000_BASE)
    ap.add_argument("--base-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--agroup-dir", type=Path, default=None)
    ap.add_argument("--agroup-sha-file", type=Path, default=None)
    ap.add_argument("--dialogue-dir", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--ranks", default="32,128,512")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--max-dialogues", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--models-per-pass", type=int, default=4)
    ap.add_argument("--skip-vllm", action="store_true")
    ap.add_argument("--keep-merged", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    ranks = sorted(int(x) for x in args.ranks.split(","))
    rmax = ranks[-1]
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    a_dir = (args.agroup_dir or args.pro5000_base / AGROUP_EXPORT_REL).resolve()
    sha_file = (args.agroup_sha_file or args.pro5000_base / AGROUP_SHA_REL).resolve()
    summary: Dict[str, Any] = {"status": "T036_STAGE2_DONE", "rc": 0, "calls": 0, "failures": 0, "ranks": ranks}
    try:
        verify_inputs(args.base_dir, a_dir, sha_file, skip_sha=False)
        gpu = args.gpu if args.gpu is not None else pick_free_gpu()
        dev = f"cuda:{gpu}"
        torch.cuda.set_device(gpu)
        log(f"[preflight] gpu={gpu} torch={torch.__version__}")
        dlg_dir = (args.dialogue_dir or discover_dialogue_dir(args.pro5000_base)).resolve()
        dlg_files = sorted(dlg_dir.glob("*.json"))
        if args.max_dialogues:
            dlg_files = dlg_files[: args.max_dialogues]
        log(f"[preflight] dialogue_dir={dlg_dir} dialogues={len(dlg_files)}")

        # 1. factors
        bmap, amap = safetensors_key_map(args.base_dir), safetensors_key_map(a_dir)
        ac = {canonical_name(k): k for k in amap}
        br, ar = TensorReader(bmap), TensorReader(amap)
        factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        energy_check: Dict[str, List[float]] = {f"r{r}": [] for r in ranks}
        for k in sorted(bmap):
            c = canonical_name(k)
            if not k.endswith(".weight") or c not in ac:
                continue
            shape = br.shape_of(k)
            if not is_lora_target(module_type(c, len(shape))):
                continue
            d = ar.get(ac[c]).to(dev, torch.float32) - br.get(k).to(dev, torch.float32)
            u, s, vh = torch.linalg.svd(d, full_matrices=False)
            prof = energy_profile((s.double() ** 2).cpu(), ranks)
            for r in ranks:
                if prof[f"energy_r{r}"] is not None:
                    energy_check[f"r{r}"].append(prof[f"energy_r{r}"])
            b, a = lora_factors_from_svd(u, s, vh, rmax)
            factors[module_path_of(k)] = (b.cpu(), a.cpu())
            del d, u, s, vh
        log(f"[factors] modules={len(factors)} elapsed_s={time.time() - t0:.0f}")
        adapters = {}
        for r in ranks:
            sub = {p: (b[:, :r], a[:r]) for p, (b, a) in factors.items()}
            adapters[r] = save_peft_adapter(run_dir / "adapters" / f"r{r}", sub, r, base_model_path=str(args.base_dir))
        log(f"[factors] adapters_saved={[str(p) for p in adapters.values()]}")

        # 2. fidelity
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(a_dir), trust_remote_code=True, local_files_only=True)
        turns: List[Tuple[str, List[int], List[int]]] = []
        fallbacks = skipped = 0
        for f in dlg_files:
            msgs = json.loads(f.read_text(encoding="utf-8"))["messages"]
            tt, fb = teacher_turn_tokens(tok, msgs)
            fallbacks += fb
            for p, t in tt:
                if len(p) + len(t) > args.max_len:
                    skipped += 1
                    continue
                turns.append((f.stem, p, t))
        n_tok_total = sum(len(t) for _, _, t in turns)
        log(f"[fidelity] turns={len(turns)} teacher_tokens={n_tok_total} template_fallbacks={fallbacks} skipped_long={skipped}")

        variants = ["base"] + [f"r{r}" for r in ranks]
        model_a = load_model(a_dir, dev)
        stats = {v: [0.0, 0, 0] for v in variants}
        per_dlg: Dict[str, Dict[str, List[float]]] = {v: {} for v in variants}
        for start in range(0, len(variants), args.models_per_pass):
            group = variants[start : start + args.models_per_pass]
            models = {}
            for v in group:
                m = load_model(args.base_dir, dev)
                if v != "base":
                    apply_factors_in_memory(m, factors, int(v[1:]))
                models[v] = m
            for i, (dlg, p, t) in enumerate(turns):
                ids = torch.tensor(p + t, device=dev)
                pos = torch.arange(len(p) - 1, len(p) + len(t) - 1, device=dev)
                ha = hidden_at(model_a, ids, pos)
                for v, m in models.items():
                    hm = hidden_at(m, ids, pos)
                    kl_s = n_s = ag_s = 0
                    for c in range(0, len(pos), args.chunk):
                        la = model_a.get_output_embeddings()(ha[c : c + args.chunk])
                        lm = m.get_output_embeddings()(hm[c : c + args.chunk])
                        kl, n, ag = kl_top1_chunk(la, lm)
                        kl_s += kl
                        n_s += n
                        ag_s += ag
                    stats[v][0] += kl_s
                    stats[v][1] += n_s
                    stats[v][2] += ag_s
                    acc = per_dlg[v].setdefault(dlg, [0.0, 0])
                    acc[0] += kl_s
                    acc[1] += n_s
                summary["calls"] += 1
                if (i + 1) % 200 == 0:
                    log(f"[fidelity] pass={group} turns={i + 1}/{len(turns)} elapsed_s={time.time() - t0:.0f}")
            del models
            torch.cuda.empty_cache()
        del model_a
        torch.cuda.empty_cache()

        kl = {v: stats[v][0] / max(1, stats[v][1]) for v in variants}
        top1 = {v: stats[v][2] / max(1, stats[v][1]) for v in variants}
        dl_ids = sorted(per_dlg["base"])
        per_list = {v: [tuple(per_dlg[v][d]) for d in dl_ids] for v in variants}
        fid = {}
        for r in ranks:
            f_r = fidelity(kl[f"r{r}"], kl["base"])
            lo, hi = bootstrap_fidelity(per_list, f"r{r}")
            fid[r] = f_r
            summary[f"fidelity_r{r}"] = f_r
            summary[f"fidelity_r{r}_ci"] = [lo, hi]
        for v in variants:
            summary[f"kl_{v}"] = kl[v]
            summary[f"top1_agree_{v}"] = top1[v]
        for r in ranks:
            vals = energy_check[f"r{r}"]
            summary[f"energy_r{r}_median_target_gpu"] = sorted(vals)[len(vals) // 2] if vals else None
        summary.update({"dialogues": len(dl_ids), "turns": len(turns), "teacher_tokens": n_tok_total,
                        "template_fallbacks": fallbacks, "skipped_long": skipped})
        summary["selected_ranks"] = stage2_select(fid)
        summary["failures"] = skipped

        # 3. vLLM LoRA check at rank 32
        if not args.skip_vllm:
            rv = 32
            summary["vllm"] = {}
            base_run = run_vllm(run_dir, "base", args.base_dir, gpu, None, rv)
            summary["vllm"]["base_ok"] = base_run.get("ok")
            for tag, leaves in (("full", None), ("linattn", LINEAR_ATTN_LEAVES)):
                sub = {p: (b[:, :rv], a[:rv]) for p, (b, a) in factors.items() if leaves is None or p.rsplit(".", 1)[-1] in leaves}
                adir = save_peft_adapter(run_dir / "adapters" / f"r{rv}_{tag}", sub, rv, base_model_path=str(args.base_dir))
                mdir = run_dir / f"merged_r{rv}_{tag}"
                bf_sub = {p: (b.to(torch.bfloat16).float(), a.to(torch.bfloat16).float()) for p, (b, a) in sub.items()}
                materialize_merged_model(args.base_dir, bf_sub, mdir)
                lora_run = run_vllm(run_dir, f"lora_{tag}", args.base_dir, gpu, adir, rv)
                merged_run = run_vllm(run_dir, f"merged_{tag}", mdir, gpu, None, rv)
                res: Dict[str, Any] = {"lora_ok": lora_run.get("ok"), "merged_ok": merged_run.get("ok")}
                if not lora_run.get("ok"):
                    res["lora_error"] = lora_run.get("error")
                if lora_run.get("ok") and merged_run.get("ok"):
                    res["lora_vs_merged"] = compare_logprobs(lora_run, merged_run)
                    if base_run.get("ok"):
                        lb = compare_logprobs(lora_run, base_run)
                        mb = compare_logprobs(merged_run, base_run)
                        res["lora_vs_base_mean_abs"] = lb["mean_abs"]
                        res["merged_vs_base_mean_abs"] = mb["mean_abs"]
                        res["applied_ratio"] = (lb["mean_abs"] / mb["mean_abs"]) if mb["mean_abs"] else None
                summary["vllm"][tag] = res
                if not args.keep_merged:
                    shutil.rmtree(mdir)
                log(f"[vllm] {tag}: {json.dumps(res)}")
    except Exception as exc:  # noqa: BLE001
        summary["status"], summary["rc"] = "T036_STAGE2_FAILED", 1
        summary["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        log(f"[fatal] {summary['error']}")

    summary["elapsed_s"] = round(time.time() - t0, 1)
    write_json_atomic(run_dir / "stage2_summary.json", summary)
    log("")
    for k, v in summary.items():
        if k == "vllm":
            for tag, res in v.items():
                log(f"vllm_{tag}: {json.dumps(res)}")
        else:
            log(f"{k}: {json.dumps(v) if isinstance(v, (list, dict)) else v}")
    return int(summary["rc"])


if __name__ == "__main__":
    sys.exit(main())
