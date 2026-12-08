"""T-053 stage-1 27B LoRA SFT smoke: 2 training steps -> merge_and_unload -> vLLM TP=2 load.

Card settings: full-linear high-rank fp32-master LoRA (r=64, alpha=128, q/k/v/o/gate/up/down_proj,
bf16 activations + fp32 LoRA master weights), merged and exported as a standalone bf16 HF model.

Subcommands (all paths must stay inside ``/dev/shm/zhujie_a_group/t053_work/``):
  train       2-step 8-GPU LoRA SFT (launch with ``torchrun --nproc_per_node=8``)
  merge       merge_and_unload the adapter into a standalone bf16 model
  vllm-smoke  load the merged model with vLLM TP=2 and generate 2 replies with closed </think>
  cleanup     delete the smoke scratch directory

Every subcommand prints the fixed receipt block (status / rc / calls / failures + task metrics).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

WORK_ROOT = Path("/dev/shm/zhujie_a_group/t053_work")
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
SENTINEL_PROBLEM = "__T053_SENTINEL_PROBLEM__"


def build_input_and_labels(
    tokenizer: Any,
    prompt_text: str,
    completion_text: str,
) -> tuple[list[int], list[int]]:
    """Tokenize prompt+completion once; mask every prompt token with -100.

    Raises AssertionError when the concatenated tokenization is not a prefix extension of the
    prompt tokenization (that would silently misalign the loss mask).
    """
    p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    f_ids = tokenizer.encode(prompt_text + completion_text, add_special_tokens=False)
    if f_ids[: len(p_ids)] != p_ids:
        raise AssertionError("prompt tokenization is not a prefix of prompt+completion tokenization")
    labels = [-100] * len(p_ids) + list(f_ids[len(p_ids):])
    return list(f_ids), labels


def _assert_inside_work(path: Path) -> None:
    rp = Path(path).resolve()
    root = WORK_ROOT.resolve() if WORK_ROOT.exists() else WORK_ROOT
    if not str(rp).startswith(str(root)):
        raise ValueError(f"refusing to touch {rp}: outside {root}")


def _load_examples(path: Path, limit: Optional[int] = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rows.append(json.loads(raw))
            if limit is not None and len(rows) >= int(limit):
                break
    if not rows:
        raise ValueError(f"no SFT examples in {path}")
    return rows


def _decoder_layer_cls(model: Any) -> type:
    """Find the transformer decoder-layer class without assuming a fixed HF attribute path."""
    for m in model.modules():
        if type(m).__name__.endswith("DecoderLayer"):
            return type(m)
    raise RuntimeError("could not locate a DecoderLayer class for the FSDP auto-wrap policy")


def _cmd_train(a: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)

    tok = AutoTokenizer.from_pretrained(a.base_model, local_files_only=True, trust_remote_code=False)
    rows = _load_examples(Path(a.train_jsonl))
    mine = rows[rank :: world]
    steps = int(a.steps)
    if len(mine) < steps:
        raise ValueError(f"rank {rank} has {len(mine)} examples, need {steps} steps")

    dtype = torch.bfloat16
    if a.backend == "fsdp":
        model = AutoModelForCausalLM.from_pretrained(
            a.base_model, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            a.base_model,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            device_map={"": local_rank},
            trust_remote_code=False,
        )
    model.config.use_cache = False
    lcfg = LoraConfig(
        r=int(a.lora_r),
        lora_alpha=int(a.lora_alpha),
        lora_dropout=float(a.lora_dropout),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(LORA_TARGET_MODULES),
    )
    model = get_peft_model(model, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    if a.backend == "fsdp":
        import functools

        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

        layer_cls = _decoder_layer_cls(model)
        policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_cls})
        mp = MixedPrecision(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16
        )
        model = FSDP(
            model,
            auto_wrap_policy=policy,
            mixed_precision=mp,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            use_orig_params=True,
            device_id=local_rank,
        )
    else:
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(int(p.numel()) for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=float(a.lr), betas=(0.9, 0.95), weight_decay=0.0)

    model.train()
    step_times: list[float] = []
    losses: list[float] = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        ex = mine[step]
        ids, labels = build_input_and_labels(tok, ex["prompt_text"], ex["completion_text"])
        if len(ids) > int(a.max_seq_len):
            raise ValueError(f"example longer than --max-seq-len: {len(ids)} > {a.max_seq_len}")
        input_ids = torch.tensor([ids], dtype=torch.long, device=f"cuda:{local_rank}")
        lab = torch.tensor([labels], dtype=torch.long, device=f"cuda:{local_rank}")
        attn = torch.ones_like(input_ids)
        t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attn, labels=lab, use_cache=False)
        loss = out.loss
        loss.backward()
        if a.backend == "fsdp":
            model.clip_grad_norm_(1.0)
        else:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        torch.cuda.synchronize()
        step_times.append(round(time.monotonic() - t0, 3))
        losses.append(float(loss.detach().item()))
        if rank == 0:
            print(f"[t053_sft] step={step + 1}/{steps} loss={losses[-1]:.6f} "
                  f"tokens={len(ids)} step_s={step_times[-1]}", flush=True)

    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())
    stats = torch.tensor(
        [peak_alloc, peak_reserved, max(step_times), sum(losses)], dtype=torch.float64, device=f"cuda:{local_rank}"
    )
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    peak_alloc_max = int(stats[0].item())
    peak_reserved_max = int(stats[1].item())
    step_s_max = float(stats[2].item())

    if a.backend == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        Path(a.adapter_dir).mkdir(parents=True, exist_ok=True)
        with FSDP.summon_full_params(model, writeback=False, rank0_only=True):
            if rank == 0:
                model.module.save_pretrained(a.adapter_dir, safe_serialization=True)
    else:
        if rank == 0:
            Path(a.adapter_dir).mkdir(parents=True, exist_ok=True)
            model.module.save_pretrained(a.adapter_dir, safe_serialization=True)

    if rank == 0:
        print("status: DONE")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"trainable_params: {n_trainable}")
        print(f"steps: {steps}")
        print(f"loss_first: {losses[0]:.6f}")
        print(f"loss_last: {losses[-1]:.6f}")
        print(f"step_seconds_max: {step_s_max:.3f}")
        print(f"peak_alloc_bytes_max: {peak_alloc_max}")
        print(f"peak_reserved_bytes_max: {peak_reserved_max}")
        print(f"backend: {a.backend}")
        print(f"adapter_dir: {a.adapter_dir}")
    dist.barrier()
    dist.destroy_process_group()
    return 0


def _cmd_merge(a: argparse.Namespace) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(a.out_dir)
    _assert_inside_work(out_dir)
    t0 = time.monotonic()
    base = AutoModelForCausalLM.from_pretrained(
        a.base_model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=False
    )
    model = PeftModel.from_pretrained(base, a.adapter_dir, torch_dtype=torch.bfloat16)
    merged = model.merge_and_unload()
    merged = merged.to(torch.bfloat16)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(a.base_model, local_files_only=True, trust_remote_code=False)
    tok.save_pretrained(str(out_dir))
    for name in ("chat_template.jinja", "generation_config.json"):
        src = Path(a.base_model) / name
        if src.is_file() and not (out_dir / name).is_file():
            shutil.copy2(src, out_dir / name)
    n_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    print("status: DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"merged_bytes: {n_bytes}")
    print(f"merge_seconds: {time.monotonic() - t0:.2f}")
    print(f"merged_dir: {out_dir}")
    return 0


def _cmd_vllm_smoke(a: argparse.Namespace) -> int:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model_dir = Path(a.model_dir)
    _assert_inside_work(model_dir)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template

    tmpl, _ = load_author_teacher_prompt_template()
    teacher_sys = tmpl.format(problem=SENTINEL_PROBLEM)
    prompts = [
        str(
            tok.apply_chat_template(
                [
                    {"role": "system", "content": teacher_sys},
                    {"role": "user", "content": f"__T053_SENTINEL_OPENING_{i}__"},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
        for i in range(int(a.n_prompts))
    ]
    t0 = time.monotonic()
    llm = LLM(
        model=str(model_dir),
        tensor_parallel_size=int(a.tp),
        dtype="bfloat16",
        gpu_memory_utilization=float(a.gpu_memory_utilization),
        max_model_len=int(a.max_model_len),
        enforce_eager=False,
    )
    load_s = time.monotonic() - t0
    torch.cuda.reset_peak_memory_stats()
    t1 = time.monotonic()
    outs = llm.generate(
        prompts,
        SamplingParams(temperature=0.6, top_p=0.95, max_tokens=int(a.max_tokens)),
    )
    gen_s = time.monotonic() - t1
    texts = [o.outputs[0].text for o in outs]
    closed = sum(1 for t in texts if "</think>" in t)
    peak = int(torch.cuda.max_memory_allocated())
    print("status: DONE" if closed == len(texts) else "status: FAILED")
    print("rc: 0" if closed == len(texts) else "rc: 2")
    print("calls: 0")
    print(f"failures: {len(texts) - closed}")
    print(f"think_closed: {closed}/{len(texts)}")
    print(f"vllm_load_seconds: {load_s:.2f}")
    print(f"vllm_generate_seconds: {gen_s:.2f}")
    print(f"peak_alloc_bytes_main_proc: {peak}")
    del llm
    torch.cuda.empty_cache()
    return 0 if closed == len(texts) else 2


def _cmd_cleanup(a: argparse.Namespace) -> int:
    target = Path(a.dir)
    _assert_inside_work(target)
    if not target.exists():
        print("status: DONE")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"removed_bytes: 0")
        return 0
    n_bytes = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    shutil.rmtree(target)
    print("status: DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"removed_bytes: {n_bytes}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-053 27B LoRA SFT smoke (train / merge / vllm-smoke / cleanup)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--base-model", required=True)
    t.add_argument("--train-jsonl", required=True)
    t.add_argument("--adapter-dir", required=True)
    t.add_argument("--steps", type=int, default=2)
    t.add_argument("--backend", choices=("fsdp", "ddp"), default="fsdp")
    t.add_argument("--max-seq-len", type=int, default=16384)
    t.add_argument("--lora-r", type=int, default=64)
    t.add_argument("--lora-alpha", type=int, default=128)
    t.add_argument("--lora-dropout", type=float, default=0.0)
    t.add_argument("--lr", type=float, default=1e-4)
    t.set_defaults(fn=_cmd_train)

    m = sub.add_parser("merge")
    m.add_argument("--base-model", required=True)
    m.add_argument("--adapter-dir", required=True)
    m.add_argument("--out-dir", required=True)
    m.set_defaults(fn=_cmd_merge)

    v = sub.add_parser("vllm-smoke")
    v.add_argument("--model-dir", required=True)
    v.add_argument("--tp", type=int, default=2)
    v.add_argument("--n-prompts", type=int, default=2)
    v.add_argument("--max-tokens", type=int, default=4192)
    v.add_argument("--max-model-len", type=int, default=20000)
    v.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    v.set_defaults(fn=_cmd_vllm_smoke)

    c = sub.add_parser("cleanup")
    c.add_argument("--dir", required=True)
    c.set_defaults(fn=_cmd_cleanup)

    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
