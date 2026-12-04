#!/usr/bin/env python3
"""T-036 A2-2: fidelity of the A-2 LoRA (1 GPU, idle slot) plus the vLLM mount check.

1. Fidelity on A-2's own dev dialogues (transcripts of the A-2 formal evaluation, worker rule 20;
   never printed): per tutor token KL(A-2 || M), M = base and base + B_r A_r for each A2-1
   adapter (merged in memory), fidelity = 1 - KL(A-2||LoRA_r)/KL(A-2||base), top-1 agreement,
   dialogue bootstrap.  Pass = fidelity >= 0.8; smallest passing rank goes to A2-3, at most two
   kept; none passing -> rank 512, A2-3 tagged "explore".
2. vLLM 0.19.1 mount check for that rank: the adapter is plugged (not merged) into base and into
   repro-A, at alpha = 1.0 and alpha = 0.5 (B scaled copy); each is compared with the same thing
   merged in fp32 then cast to bf16 (written to /dev/shm, deleted after).  Max abs log-prob diff on
   fixed self-written prompts.  An unsupported mount is reported as such.

Card v3 RA-2 uses the same code with route A (T-026) as the reference (--a2-dir / --ref-sha-file) and
one extra variant, read only (inbox #14): base + LoRA_r32 + the embedding rows of the full-rank
delta (--emb-variant-rank 32), added in fp32 then cast to bf16 like the rest.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import a2_common as A  # noqa: E402
from common_t036 import (  # noqa: E402
    AGROUP_EXPORT_REL,
    BASE_MODEL_DIR,
    PRO5000_BASE,
    canonical_name,
    fidelity,
    kl_top1_chunk,
    load_peft_adapter,
    parse_sha256_manifest,
    sha256_file,
    stage2_select,
    teacher_turn_tokens,
    write_json_atomic,
)
from stage2_fidelity import (  # noqa: E402
    apply_factors_in_memory,
    bootstrap_fidelity,
    compare_logprobs,
    hidden_at,
    load_model,
    pick_free_gpu,
    run_vllm,
)

T035_RUN = "t035_stage4_formal_20261130_164515"


def log(msg: str) -> None:
    print(msg, flush=True)


def pick_allowed_gpu(allowed: List[int]) -> int:
    if not allowed:
        return pick_free_gpu()
    import subprocess

    used = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                          check=True, capture_output=True, text=True).stdout
    for line in used.strip().splitlines():
        idx, mem = (int(x.strip()) for x in line.split(","))
        if idx in allowed and mem < 500:
            return idx
    raise RuntimeError(f"no idle GPU among {allowed}")


def pick_rank(fid: Dict[int, Optional[float]]) -> Tuple[int, bool]:
    """(rank for A2-3, exploratory?) per card A2-2 item 4."""
    sel = stage2_select(fid)
    return (sel[0], False) if sel else (max(fid), True)


def embedding_delta(full_delta_dir: Path) -> Dict[str, Tuple[Path, str]]:
    """{canonical name: (file, key)} of the embed_tokens entries of the full-rank delta, files sha256-checked."""
    delta = {c: fk for c, fk in A.load_full_delta(full_delta_dir).items() if c.endswith("embed_tokens.weight")}
    if not delta:
        raise RuntimeError(f"no embed_tokens delta in {full_delta_dir}")
    man = parse_sha256_manifest(full_delta_dir.parent / "full_delta_sha256.txt")
    for f in {Path(f).name for f, _ in delta.values()}:
        if sha256_file(full_delta_dir / f) != man.get(f):
            raise RuntimeError(f"full_delta {f} does not match its sha256")
    return delta


def add_delta_in_memory(model, delta: Dict[str, Tuple[Path, str]]) -> int:
    from safetensors import safe_open

    n = 0
    for name, param in model.named_parameters():
        c = canonical_name(name)
        if c in delta:
            f, k = delta[c]
            with safe_open(str(f), "pt") as fh:
                d = fh.get_tensor(k).to(param.device, torch.float32)
            if list(d.shape) != list(param.shape):
                raise RuntimeError(f"delta shape {list(d.shape)} != {list(param.shape)} for {name}")
            param.data.copy_((param.data.float() + d).to(param.dtype))
            n += 1
    if n != len(delta):
        raise RuntimeError(f"in-memory delta matched {n}/{len(delta)} tensors")
    return n


def read_dialogues(paths: List[Path], field: str, split: str) -> List[Tuple[str, List[Dict[str, Any]]]]:
    out = []
    for p in paths:
        with p.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh):
                rec = json.loads(line)
                if rec.get("split", split) != split:
                    continue
                out.append((f"{rec.get('source_id', p.stem)}#{rec.get('episode', n)}", rec[field]))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--pro5000-base", type=Path, default=PRO5000_BASE)
    ap.add_argument("--base-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--a2-dir", type=Path, default=None, help="reference model: T-035 step-100 bf16 export (RA-2: route A's)")
    ap.add_argument("--ref-sha-file", type=Path, default=None, help="its export_step100_sha256.txt (default: two levels up)")
    ap.add_argument("--emb-variant-rank", type=int, default=0, help="also score base + LoRA_r + embedding delta (RA-2, read only)")
    ap.add_argument("--full-delta-dir", type=Path, default=None, help="default <adapters>/full_delta")
    ap.add_argument("--repro-a-dir", type=Path, default=None)
    ap.add_argument("--adapters", type=Path, required=True, help="A2-1 shm dir holding r32/ r128/ r512/")
    ap.add_argument("--transcripts", type=Path, action="append", required=True)
    ap.add_argument("--messages-field", default="messages")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--shm-merge-root", type=Path, default=Path("/dev/shm/zhujie_a_group/t036_a2_merged"))
    ap.add_argument("--ranks", default="32,128,512")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--gpus", default="", help="allowed GPU indices; the first idle one is used")
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--models-per-pass", type=int, default=4)
    ap.add_argument("--skip-vllm", action="store_true")
    ap.add_argument("--max-dialogues", type=int, default=0, help="smoke runs only")
    args = ap.parse_args(argv)

    t0 = time.time()
    ranks = sorted(int(x) for x in args.ranks.split(","))
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    a2_arg = args.a2_dir or args.pro5000_base / "runs" / T035_RUN / "exports" / "step_100"
    ref_sha = args.ref_sha_file or a2_arg.parent.parent / "export_step100_sha256.txt"  # before resolving a symlinked export
    a2_dir = a2_arg.resolve()
    rep_dir = (args.repro_a_dir or args.pro5000_base / AGROUP_EXPORT_REL).resolve()
    summary: Dict[str, Any] = {"status": "T036_A2_FIDELITY_DONE", "rc": 0, "calls": 0, "failures": 0, "ranks": ranks}
    try:
        man = parse_sha256_manifest(ref_sha)
        shards = sorted(a2_dir.glob("*.safetensors"))
        if not man or not shards:
            raise RuntimeError(f"reference export or manifest missing: {a2_dir} {ref_sha}")
        for p in shards:
            if sha256_file(p) != man.get(p.name):
                raise RuntimeError(f"reference export sha256 mismatch: {p.name}")
        adapters = {r: args.adapters / f"r{r}" for r in ranks}
        for r, d in adapters.items():
            sums = parse_sha256_manifest(args.adapters / f"r{r}_sha256.txt")
            if sha256_file(d / "adapter_model.safetensors") != sums.get("adapter_model.safetensors"):
                raise RuntimeError(f"adapter r{r} does not match its A2-1 sha256")
        gpu = args.gpu if args.gpu is not None else pick_allowed_gpu([int(x) for x in args.gpus.split(",") if x.strip()])
        dev = f"cuda:{gpu}"
        torch.cuda.set_device(gpu)
        dialogues = read_dialogues(args.transcripts, args.messages_field, args.split)
        if args.max_dialogues:
            dialogues = dialogues[: args.max_dialogues]
        log(f"[preflight] gpu={gpu} a2={a2_dir} dialogues={len(dialogues)} split={args.split}")

        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(a2_dir), trust_remote_code=True, local_files_only=True)
        turns, fallbacks, skipped = [], 0, 0
        for did, msgs in dialogues:
            tt, fb = teacher_turn_tokens(tok, msgs)
            fallbacks += fb
            for p, t in tt:
                if len(p) + len(t) > args.max_len:
                    skipped += 1
                    continue
                turns.append((did, p, t))
        n_tok = sum(len(t) for _, _, t in turns)
        log(f"[fidelity] turns={len(turns)} teacher_tokens={n_tok} template_fallbacks={fallbacks} skipped_long={skipped}")

        factors = {r: load_peft_adapter(d)[1] for r, d in adapters.items()}
        variants = ["base"] + [f"r{r}" for r in ranks]
        emb = None
        if args.emb_variant_rank:
            if args.emb_variant_rank not in factors:
                raise RuntimeError(f"--emb-variant-rank {args.emb_variant_rank} not among --ranks")
            emb = embedding_delta(args.full_delta_dir or args.adapters / "full_delta")
            variants.append(f"r{args.emb_variant_rank}_emb")
            log(f"[fidelity] embedding variant r{args.emb_variant_rank}_emb tensors={len(emb)} (sha256 ok)")
        model_ref = load_model(a2_dir, dev)
        stats = {v: [0.0, 0, 0] for v in variants}
        per_dlg: Dict[str, Dict[str, List[float]]] = {v: {} for v in variants}
        for start in range(0, len(variants), args.models_per_pass):
            group = variants[start : start + args.models_per_pass]
            models = {}
            for v in group:
                m = load_model(args.base_dir, dev)
                if v != "base":
                    r = int(v[1:].split("_")[0])
                    apply_factors_in_memory(m, factors[r], r)
                if v.endswith("_emb"):
                    add_delta_in_memory(m, emb)
                models[v] = m
            for i, (did, p, t) in enumerate(turns):
                ids = torch.tensor(p + t, device=dev)
                pos = torch.arange(len(p) - 1, len(p) + len(t) - 1, device=dev)
                href = hidden_at(model_ref, ids, pos)
                for v, m in models.items():
                    hm = hidden_at(m, ids, pos)
                    kl_s = n_s = ag_s = 0
                    for c in range(0, len(pos), args.chunk):
                        kl, n, ag = kl_top1_chunk(model_ref.get_output_embeddings()(href[c : c + args.chunk]),
                                                  m.get_output_embeddings()(hm[c : c + args.chunk]))
                        kl_s, n_s, ag_s = kl_s + kl, n_s + n, ag_s + ag
                    stats[v][0] += kl_s
                    stats[v][1] += n_s
                    stats[v][2] += ag_s
                    acc = per_dlg[v].setdefault(did, [0.0, 0])
                    acc[0] += kl_s
                    acc[1] += n_s
                summary["calls"] += 1
                if (i + 1) % 200 == 0:
                    log(f"[fidelity] pass={group} turns={i + 1}/{len(turns)} elapsed_s={time.time() - t0:.0f}")
            del models
            torch.cuda.empty_cache()
        del model_ref
        torch.cuda.empty_cache()

        kl = {v: stats[v][0] / max(1, stats[v][1]) for v in variants}
        dl_ids = sorted(per_dlg["base"])
        per_list = {v: [tuple(per_dlg[v][d]) for d in dl_ids] for v in variants}
        fid: Dict[int, Optional[float]] = {}
        for r in ranks:
            fid[r] = fidelity(kl[f"r{r}"], kl["base"])
            summary[f"fidelity_r{r}"] = fid[r]
            summary[f"fidelity_r{r}_ci"] = list(bootstrap_fidelity(per_list, f"r{r}"))
        if emb is not None:
            v = f"r{args.emb_variant_rank}_emb"
            summary[f"fidelity_{v}"] = fidelity(kl[v], kl["base"])
            summary[f"fidelity_{v}_ci"] = list(bootstrap_fidelity(per_list, v))
        for v in variants:
            summary[f"kl_{v}"] = kl[v]
            summary[f"top1_agree_{v}"] = stats[v][2] / max(1, stats[v][1])
        summary.update({"dialogues": len(dl_ids), "turns": len(turns), "teacher_tokens": n_tok,
                        "template_fallbacks": fallbacks, "skipped_long": skipped, "selected_ranks": stage2_select(fid)})
        rank, explore = pick_rank(fid)
        summary["a2_3_rank"], summary["a2_3_exploratory"] = rank, explore

        if not args.skip_vllm:
            summary["vllm"] = {}
            for alpha in (1.0, 0.5):
                adir = adapters[rank] if alpha == 1.0 else Path(A.scale_adapter(adapters[rank], run_dir / "adapters" / f"r{rank}_a{alpha}", alpha)["dir"])
                for host_tag, host in (("base", args.base_dir), ("repro_a", rep_dir)):
                    tag = f"{host_tag}_r{rank}_a{alpha}"
                    mdir = args.shm_merge_root / f"{run_dir.parent.name}_{run_dir.name}" / tag
                    A.merge_into(host, mdir, adapter_dir=adapters[rank], adapter_alpha=alpha)
                    try:
                        lora_run = run_vllm(run_dir, f"lora_{tag}", host, gpu, adir, rank)
                        merged_run = run_vllm(run_dir, f"merged_{tag}", mdir, gpu, None, rank)
                    finally:
                        shutil.rmtree(mdir, ignore_errors=True)
                    res: Dict[str, Any] = {"lora_ok": lora_run.get("ok"), "merged_ok": merged_run.get("ok")}
                    if not lora_run.get("ok"):
                        res["lora_error"] = lora_run.get("error")
                    if lora_run.get("ok") and merged_run.get("ok"):
                        res["lora_vs_merged"] = compare_logprobs(lora_run, merged_run)
                    summary["vllm"][tag] = res
                    log(f"[vllm] {tag}: {json.dumps(res)}")
    except Exception as exc:  # noqa: BLE001
        summary["status"], summary["rc"] = "T036_A2_FIDELITY_FAILED", 1
        summary["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        log(f"[fatal] {summary['error']}")

    summary["elapsed_s"] = round(time.time() - t0, 1)
    write_json_atomic(run_dir / "a2_fidelity_summary.json", summary)
    log("")
    log("==== T036 A2 FIDELITY SUMMARY ====")
    for k, v in summary.items():
        if k == "vllm":
            for tag, res in v.items():
                log(f"vllm_{tag}: {json.dumps(res)}")
        else:
            log(f"{k}: {json.dumps(v) if isinstance(v, (list, dict)) else v}")
    return int(summary["rc"])


if __name__ == "__main__":
    sys.exit(main())
