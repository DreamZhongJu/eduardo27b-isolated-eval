#!/usr/bin/env python3
"""T-036 A2-2b (inbox #11 item 2): is vLLM's plugged LoRA computing the right thing?  1 GPU, no student/judge.

Same fixed self-written prompts and positions as the A2-2 mount check, rank-32 adapter, alpha 1.0, two
hosts (base, repro-A).  Prompt log-probs of each actual token for

    R   HF transformers fp32: host W (bf16 -> fp32) + scaling * B A, all in fp32 (the reference)
    M   vLLM, host + B A merged in fp32 then cast to bf16 (written to /dev/shm, deleted after)
    M2  M again (run-to-run noise of one model)
    H   HF bf16 on the same merged files as M (vLLM vs rounding)
    P   vLLM, host + the adapter plugged in (not merged)
    Z   vLLM, host + an adapter whose B is all zeros (what the LoRA kernels add on their own)
    B   vLLM, host alone

M, M2, H, P, Z, B are each compared with R (max / mean abs diff, top-1 agreement), plus P vs B, P vs M,
H vs M, M vs M2.  For P and Z the vLLM worker lists every LoRA-wrapped module with the norms of what
was loaded into it; that is matched module by module against the adapter's own targets.  vLLM log
lines about LoRA that warn, skip or ignore something are copied verbatim.  vLLM itself is not changed.
Only numbers, module names and vLLM log lines are printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import a2_common as A  # noqa: E402
from common_t036 import (  # noqa: E402
    AGROUP_EXPORT_REL,
    BASE_MODEL_DIR,
    PRO5000_BASE,
    canonical_name,
    load_peft_adapter,
    parse_sha256_manifest,
    peft_scaling,
    save_peft_adapter,
    sha256_file,
    write_json_atomic,
)
from stage2_fidelity import compare_logprobs  # noqa: E402

SUMMARY_MARK = "==== T036 A2 MOUNT DIAG SUMMARY ===="
LINEAR_ATTN_LEAVES = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
_LAYER_RE = re.compile(r"layers\.(\d+)\.")
_LORA_RE = re.compile(r"(?i)(lora|adapter|punica)")
_WARN_RE = re.compile(r"(?i)(warn|ignor|not support|unsupported|skip|fallback|not found|missing)")


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- CPU helpers (unit-tested)

def module_key(name: str) -> tuple:
    """(scope, layer, leaf) so HF adapter paths and vLLM module names line up whatever their prefixes."""
    scope = "mtp" if ".mtp." in f".{name}." else "visual" if "visual" in name else "lm"
    m = _LAYER_RE.search(name + ".")
    return scope, (int(m.group(1)) if m else None), name.rsplit(".", 1)[-1]


def mount_table(adapter_paths: Sequence[str], inventory: Dict[str, Any]) -> Dict[str, Any]:
    """Per adapter leaf: how many adapter modules, how many vLLM wrapped, how many got non-zero A / B.
    A packed vLLM module (e.g. in_proj_qkvz) is split back into its HF leaves by packed_modules_mapping."""
    packed = inventory.get("packed_modules_mapping") or {}
    wrapped, a_ok, b_ok = set(), set(), set()
    for m in inventory.get("modules", []):
        scope, layer, leaf = module_key(m["name"])
        subs = packed.get(leaf, [leaf])
        for i, sub in enumerate(subs):
            an = m["a_norm"][i] if i < len(m["a_norm"]) else (m["a_norm"][0] if len(m["a_norm"]) == 1 else 0.0)
            bn = m["b_norm"][i] if i < len(m["b_norm"]) else (m["b_norm"][0] if len(m["b_norm"]) == 1 else 0.0)
            k = (scope, layer, sub)
            wrapped.add(k)
            if an > 0:
                a_ok.add(k)
            if bn > 0:
                b_ok.add(k)
    per_leaf: Dict[str, Dict[str, int]] = {}
    keys = [module_key(p) for p in adapter_paths]
    for k in keys:
        d = per_leaf.setdefault(f"{k[0]}:{k[2]}", {"adapter": 0, "wrapped": 0, "a_loaded": 0, "b_loaded": 0})
        d["adapter"] += 1
        d["wrapped"] += k in wrapped
        d["a_loaded"] += k in a_ok
        d["b_loaded"] += k in b_ok
    extra = sorted({f"{s}:{leaf}" for s, _, leaf in wrapped} - {f"{s}:{leaf}" for s, _, leaf in keys})
    missing = sorted(f"{k[0]}:{k[1]}:{k[2]}" for k in keys if k not in wrapped)
    return {"per_leaf": per_leaf, "n_vllm_wrapped_modules": len(inventory.get("modules", [])),
            "packed_modules_mapping": packed, "vllm_wrapped_leaves_not_in_adapter": extra,
            "adapter_modules_not_wrapped": len(missing), "adapter_modules_not_wrapped_first": missing[:10]}


def lora_log_lines(text: str, limit: int = 30) -> List[str]:
    out: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if _LORA_RE.search(line) and _WARN_RE.search(line) and line[:300] not in out:
            out.append(line[:300])
            if len(out) >= limit:
                break
    return out


def zero_b_adapter(src: Path, dst: Path) -> Path:
    config, factors = load_peft_adapter(src)
    zeros = {p: (torch.zeros_like(b), a) for p, (b, a) in factors.items()}
    return save_peft_adapter(dst, zeros, int(config["r"]), base_model_path=config.get("base_model_name_or_path", ""),
                             dtype=next(iter(factors.values()))[0].dtype)


# ----------------------------------------------------------------------------- GPU parts (Pro 5000)

def pick_gpu(allowed: List[int]) -> int:
    used = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                          check=True, capture_output=True, text=True).stdout
    for line in used.strip().splitlines():
        idx, mem = (int(x.strip()) for x in line.split(","))
        if idx in allowed and mem < 500:
            return idx
    raise RuntimeError(f"no idle GPU among {allowed}")


def run_vllm(run_dir: Path, tag: str, model: Path, gpu: int, lora: Optional[Path], rank: int) -> Dict[str, Any]:
    out, lf_path = run_dir / f"vllm_{tag}.json", run_dir / f"vllm_{tag}.log"
    cmd = [sys.executable, "-B", str(HERE / "stage2_vllm_check.py"), "--model", str(model), "--out", str(out),
           "--max-lora-rank", str(rank)]
    if lora is not None:
        cmd += ["--lora-dir", str(lora), "--inventory"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}
    with lf_path.open("w") as lf:
        rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    text = lf_path.read_text(errors="replace")
    res: Dict[str, Any] = {"ok": rc == 0 and out.is_file(), "rc": rc, "lora_log": lora_log_lines(text) if lora else []}
    if not res["ok"]:
        res["error"] = (text.strip().splitlines()[-1:] or [""])[0][:200]
        return res
    return {**res, **json.loads(out.read_text())}


def load_hf(path: Path, device: str, dtype: torch.dtype):
    import transformers

    kw = dict(dtype=dtype, trust_remote_code=True, local_files_only=True)
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(str(path), **kw)
    except (ValueError, KeyError):
        model = transformers.AutoModelForImageTextToText.from_pretrained(str(path), **kw)
    if dtype == torch.float32:
        # from_pretrained(dtype=float32) leaves some Qwen3.5 sub-modules in bf16; the reference R must be all fp32
        n = sum(p.dtype != torch.float32 for p in model.parameters())
        model = model.float()
        print(f"[diag] fp32 reference: cast {n} non-fp32 parameter tensors to fp32", flush=True)
    return model.to(device).eval()


@torch.no_grad()
def add_lora_fp32(model, adapter_dir: Path, alpha: float = 1.0) -> int:
    config, factors = load_peft_adapter(adapter_dir)
    scale = alpha * peft_scaling(config)
    by_canon = {canonical_name(p + ".weight"): bf for p, bf in factors.items()}
    n = 0
    for name, param in model.named_parameters():
        c = canonical_name(name)
        if c in by_canon:
            if param.dtype != torch.float32:
                raise RuntimeError(f"reference must be fp32, {name} is {param.dtype}")
            b, a = by_canon[c]
            param.data.add_(scale * (b.to(param.device, torch.float32) @ a.to(param.device, torch.float32)))
            n += 1
    if n != len(by_canon):
        raise RuntimeError(f"fp32 reference matched {n}/{len(by_canon)} adapter modules")
    return n


@torch.no_grad()
def hf_logprobs(model, prompt_ids: Sequence[Sequence[int]], device: str) -> Dict[str, Any]:
    """Same layout as stage2_vllm_check: position 0 has no log-prob; position t is scored from t-1."""
    res: Dict[str, Any] = {"prompts": []}
    for ids in prompt_ids:
        x = torch.tensor(list(ids), device=device)[None]
        lp = torch.log_softmax(model(input_ids=x, use_cache=False).logits[0].float(), dim=-1)
        actual = [None] + [float(lp[t - 1, ids[t]]) for t in range(1, len(ids))]
        top1 = [None] + [int(lp[t - 1].argmax()) for t in range(1, len(ids))]
        res["prompts"].append({"n_tokens": len(ids), "ids": list(ids), "actual": actual, "top1": top1})
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--pro5000-base", type=Path, default=PRO5000_BASE)
    ap.add_argument("--base-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--repro-a-dir", type=Path, default=None)
    ap.add_argument("--adapters", type=Path, required=True, help="A2-1 shm dir holding r32/")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--shm-merge-root", type=Path, default=Path("/dev/shm/zhujie_a_group/t036_a2_merged"))
    ap.add_argument("--gpus", required=True, help="allowed GPU indices; the first idle one is used")
    args = ap.parse_args(argv)

    t0 = time.time()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = (args.repro_a_dir or args.pro5000_base / AGROUP_EXPORT_REL).resolve()
    work = args.shm_merge_root / f"{run_dir.parent.name}_{run_dir.name}"
    summary: Dict[str, Any] = {"status": "T036_A2_MOUNT_DIAG_DONE", "rc": 0, "calls": 0, "failures": 0, "rank": args.rank, "hosts": {}}
    created = False
    try:
        adapter = args.adapters / f"r{args.rank}"
        sums = parse_sha256_manifest(args.adapters / f"r{args.rank}_sha256.txt")
        ok = sha256_file(adapter / "adapter_model.safetensors") == sums.get("adapter_model.safetensors")
        log(f"[preflight] adapter r{args.rank} sha256_ok={ok}")
        if not ok:
            raise RuntimeError("adapter sha256 mismatch")
        config, factors = load_peft_adapter(adapter)
        summary["adapter"] = {"modules": len(factors), "target_modules": config.get("target_modules"),
                              "scaling": peft_scaling(config), "dtype": str(next(iter(factors.values()))[0].dtype)}
        gpu = pick_gpu([int(x) for x in args.gpus.split(",") if x.strip()])
        dev = f"cuda:{gpu}"
        torch.cuda.set_device(gpu)
        log(f"[preflight] gpu={gpu} adapter_modules={len(factors)} scaling={summary['adapter']['scaling']}")
        if work.exists():
            raise RuntimeError(f"refusing to overwrite {work}")
        created = True
        zero = zero_b_adapter(adapter, work / "zero_b")
        for host_tag, host in (("base", args.base_dir), ("repro_a", rep_dir)):
            h: Dict[str, Any] = {}
            mdir = work / f"{host_tag}_merged"
            runs: Dict[str, Dict[str, Any]] = {}
            try:
                runs["B"] = run_vllm(run_dir, f"{host_tag}_B", host, gpu, None, args.rank)
                runs["Z"] = run_vllm(run_dir, f"{host_tag}_Z", host, gpu, zero, args.rank)
                runs["P"] = run_vllm(run_dir, f"{host_tag}_P", host, gpu, adapter, args.rank)
                A.merge_into(host, mdir, adapter_dir=adapter, adapter_alpha=1.0)
                runs["M"] = run_vllm(run_dir, f"{host_tag}_M", mdir, gpu, None, args.rank)
                runs["M2"] = run_vllm(run_dir, f"{host_tag}_M2", mdir, gpu, None, args.rank)
                summary["calls"] += 5
                h["vllm_ok"] = {k: v["ok"] for k, v in runs.items()}
                h["vllm_errors"] = {k: v["error"] for k, v in runs.items() if not v["ok"]}
                if not runs["B"]["ok"]:
                    raise RuntimeError(f"{host_tag}: vLLM base run failed: {runs['B'].get('error')}")
                ids = [p["ids"] for p in runs["B"]["prompts"]]
                h["ids_match"] = {k: [p["ids"] for p in v["prompts"]] == ids for k, v in runs.items() if v["ok"]}
                h["vllm_version"] = runs["B"].get("vllm_version")
                for k in ("Z", "P"):
                    v = runs[k]
                    h[f"{k}_lora_log"] = v.get("lora_log", [])
                    if v.get("inventory"):
                        h[f"{k}_mount"] = mount_table(list(factors), v["inventory"])
                    elif v["ok"]:
                        h[f"{k}_mount_error"] = v.get("inventory_error", "no inventory")
                m = load_hf(host, dev, torch.float32)
                h["R_modules"] = add_lora_fp32(m, adapter)
                runs["R"] = {"ok": True, **hf_logprobs(m, ids, dev)}
                del m
                torch.cuda.empty_cache()
                m = load_hf(mdir, dev, torch.bfloat16)
                runs["H"] = {"ok": True, **hf_logprobs(m, ids, dev)}
                del m
                torch.cuda.empty_cache()
                summary["calls"] += 2
            finally:
                shutil.rmtree(mdir, ignore_errors=True)
            cmp: Dict[str, Any] = {}
            for k in ("M", "M2", "H", "P", "Z", "B"):
                if runs.get(k, {}).get("ok"):
                    cmp[f"{k}_vs_R"] = compare_logprobs(runs[k], runs["R"])
            for x, y in (("P", "B"), ("P", "M"), ("H", "M"), ("M", "M2"), ("Z", "B")):
                if runs.get(x, {}).get("ok") and runs.get(y, {}).get("ok"):
                    cmp[f"{x}_vs_{y}"] = compare_logprobs(runs[x], runs[y])
            h["compare"] = cmp
            summary["hosts"][host_tag] = h
            for k, v in cmp.items():
                log(f"[diag] {host_tag} {k}: {json.dumps(v)}")
            for k in ("Z", "P"):
                if f"{k}_mount" in h:
                    log(f"[mount] {host_tag} {k}: {json.dumps(h[f'{k}_mount']['per_leaf'])}")
    except Exception as exc:  # noqa: BLE001
        summary["status"], summary["rc"] = "T036_A2_MOUNT_DIAG_FAILED", 1
        summary["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        summary["failures"] = 1
        log(f"[fatal] {summary['error']}")
    finally:
        if created:
            shutil.rmtree(work, ignore_errors=True)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    write_json_atomic(run_dir / "a2_mount_diag_summary.json", summary)
    log("")
    log(SUMMARY_MARK)
    for k in ("status", "rc", "calls", "failures", "elapsed_s", "error"):
        if k in summary:
            log(f"{k}: {summary[k]}")
    return int(summary["rc"])


if __name__ == "__main__":
    sys.exit(main())
