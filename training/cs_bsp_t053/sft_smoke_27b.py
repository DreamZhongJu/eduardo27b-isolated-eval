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
VISION_NAME_TOKENS = ("visual", "vision_tower", "vision_model", "merger", "multi_modal_projector")
SENTINEL_PROBLEM = "__T053_SENTINEL_PROBLEM__"


def build_input_and_labels(
    tokenizer: Any, prompt_text: str, completion_text: str
) -> tuple[list[int], list[int]]:
    """Tokenize ``prompt_text + completion_text`` and mask prompt positions with ``-100``."""
    p_ids = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    f_ids = list(tokenizer.encode(prompt_text + completion_text, add_special_tokens=False))
    if f_ids[: len(p_ids)] != p_ids:
        raise AssertionError(
            f"prompt token prefix changed after appending completion (p={len(p_ids)}, full={len(f_ids)})"
        )
    if len(f_ids) <= len(p_ids):
        raise ValueError("completion produced zero tokens")
    labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
    return f_ids, labels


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


def resolve_hf_model_class(model_dir: str | Path) -> tuple[str, Any]:
    """Resolve the HF model class for Qwen3.5/3.6 (VLM conditional-gen or CausalLM) without loading weights."""
    import transformers

    cfg_path = Path(model_dir) / "config.json"
    archs: list[str] = []
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw_archs = cfg.get("architectures") or []
        if isinstance(raw_archs, list):
            archs = [str(x) for x in raw_archs]
    for arch in archs:
        cls = getattr(transformers, arch, None)
        if cls is not None and hasattr(cls, "from_pretrained"):
            return arch, cls
    for fallback in (
        "Qwen3_5ForConditionalGeneration",
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
    ):
        cls = getattr(transformers, fallback, None)
        if cls is not None:
            return fallback, cls
    raise RuntimeError(f"no usable transformers model class found for {model_dir} (architectures={archs})")


def _load_27b_model(model_dir: str, dtype: Any, device_map: Any = None) -> Any:
    """Load Qwen3.6-27B (whether ConditionalGeneration or CausalLM) safely with local files only."""
    _name, cls = resolve_hf_model_class(model_dir)
    kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
        "dtype": dtype,
    }
    if device_map is not None:
        kwargs["device_map"] = device_map
    try:
        return cls.from_pretrained(model_dir, **kwargs)
    except TypeError:
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = dtype
        return cls.from_pretrained(model_dir, **kwargs)


def _is_vision_name(name: str) -> bool:
    parts = [p.lower() for p in name.split(".")]
    return any(tok in parts for tok in VISION_NAME_TOKENS)


def select_lm_lora_target_modules(
    model: Any,
    suffixes: Sequence[str] = LORA_TARGET_MODULES,
) -> list[str]:
    """Return exact Linear module names ending in ``suffixes`` while excluding any vision tower."""
    import torch.nn as nn

    allowed = set(suffixes)
    matched: list[str] = []
    for name, mod in model.named_modules():
        if not name or _is_vision_name(name):
            continue
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in allowed:
            matched.append(name)
    return matched


def _decoder_layer_classes(model: Any) -> set[type]:
    """Find ALL transformer/DeltaNet decoder-layer classes (hybrid models have >1)."""
    classes = {type(m) for m in model.modules() if type(m).__name__.endswith("DecoderLayer")}
    if not classes:
        raise RuntimeError("could not locate any *DecoderLayer class for FSDP auto-wrap policy")
    return classes


def _make_fsdp_lora_wrap_policy(decoder_classes: set[type]):
    """Wrap both decoder layers (bf16 frozen) AND fp32 LoRA leaf Linears into separate FSDP units.

    Keeping fp32 LoRA Linears in their own child FSDP units ensures every FSDP FlatParameter
    has a single uniform storage dtype (fp32 for LoRA master weights, bf16 for frozen base weights),
    preventing PyTorch FSDP's mixed-dtype ValueError while preserving fp32 master LoRA weights.
    """
    import torch
    import torch.nn as nn

    def _policy(module: nn.Module, recurse: bool, nonwrapped_numel: int) -> bool:
        if recurse:
            return True
        if isinstance(module, tuple(decoder_classes)):
            return True
        if isinstance(module, nn.Linear):
            w = getattr(module, "weight", None)
            if w is not None and w.requires_grad and w.dtype == torch.float32:
                return True
        return False

    return _policy


def _copy_non_weight_hf_files(src_dir: Path, dst_dir: Path) -> None:
    """Copy readable auxiliary HF config/template/processor files (skip dotfiles & weight shards)."""
    allowed_suffixes = (".json", ".jinja", ".txt", ".model", ".tiktoken")
    for fp in src_dir.iterdir():
        if not fp.is_file() or fp.name.startswith("."):
            continue
        if fp.name == "model.safetensors.index.json" or not fp.name.endswith(allowed_suffixes):
            continue
        if not os.access(fp, os.R_OK):
            continue
        target = dst_dir / fp.name
        if not target.exists():
            shutil.copy2(fp, target)


def _compute_fp32_lm_loss(model: Any, input_ids: Any, labels: Any, attention_mask: Any) -> Any:
    """Compute exact fp32 cross-entropy strictly over active target tokens (no full-seq vocab OOM).

    Forward runs inside ``torch.amp.autocast("cuda", dtype=torch.bfloat16)`` so PEFT's
    ``x.to(lora_A.weight.dtype)`` (which sees the sharded fp32 master param dtype before FSDP's
    pre-forward cast to bf16) matches the bf16 unsharded LoRA weights seamlessly.
    """
    import torch
    import torch.nn.functional as F

    device_type = input_ids.device.type
    if device_type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    else:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    shift_logits = out.logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    if not bool(valid_mask.any().item()):
        return out.logits.float().sum() * 0.0
    active_logits = shift_logits[valid_mask].float()
    active_labels = shift_labels[valid_mask]
    return F.cross_entropy(active_logits, active_labels)


def _cmd_train(a: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    _assert_inside_work(Path(a.adapter_dir))
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    tok = AutoTokenizer.from_pretrained(a.base_model, local_files_only=True, trust_remote_code=False)
    rows = _load_examples(Path(a.train_jsonl))
    mine = rows[rank :: world]
    steps = int(a.steps)
    if len(mine) < steps:
        raise ValueError(f"rank {rank} has {len(mine)} examples, need {steps} steps")

    dtype = torch.bfloat16
    if a.backend == "fsdp":
        model = _load_27b_model(a.base_model, dtype=dtype)
    else:
        model = _load_27b_model(a.base_model, dtype=dtype, device_map={"": local_rank})
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = False

    # Freeze everything first (including any vision tower) before attaching text-only LoRA
    for p in model.parameters():
        p.requires_grad = False
    target_names = select_lm_lora_target_modules(model, LORA_TARGET_MODULES)
    if not target_names:
        raise RuntimeError("select_lm_lora_target_modules matched 0 linear layers")
    lcfg = LoraConfig(
        r=int(a.lora_r),
        lora_alpha=int(a.lora_alpha),
        lora_dropout=float(a.lora_dropout),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_names,
    )
    model = get_peft_model(model, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    if a.backend == "fsdp":
        from torch.distributed.fsdp import (
            FullStateDictConfig,
            FullyShardedDataParallel as FSDP,
            MixedPrecision,
            ShardingStrategy,
            StateDictType,
        )

        dec_classes = _decoder_layer_classes(model)
        policy = _make_fsdp_lora_wrap_policy(dec_classes)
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
        loss = _compute_fp32_lm_loss(model, input_ids, lab, attn)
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
            print(
                f"[t053_sft] step={step + 1}/{steps} loss={losses[-1]:.6f} "
                f"tokens={len(ids)} step_s={step_times[-1]}",
                flush=True,
            )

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
        Path(a.adapter_dir).mkdir(parents=True, exist_ok=True)
        save_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_cfg):
            full_sd = model.state_dict()
        if rank == 0:
            # Pass raw state_dict (retaining .default. keys) because save_pretrained calls
            # get_peft_model_state_dict() internally; calling it twice would drop all LoRA weights.
            lora_raw_sd = {k: v for k, v in full_sd.items() if "lora_" in k}
            if not lora_raw_sd:
                raise RuntimeError("FSDP FULL_STATE_DICT contained 0 lora_ tensors")
            model.module.save_pretrained(a.adapter_dir, state_dict=lora_raw_sd, safe_serialization=True)
            adapter_file = Path(a.adapter_dir) / "adapter_model.safetensors"
            if not adapter_file.is_file() or adapter_file.stat().st_size < 1024:
                raise RuntimeError(f"Saved adapter file missing or empty: {adapter_file}")
            del full_sd, lora_raw_sd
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
        print(f"lora_target_layers: {len(target_names)}")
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
    from transformers import AutoTokenizer

    out_dir = Path(a.out_dir)
    _assert_inside_work(out_dir)
    t0 = time.monotonic()
    base = _load_27b_model(a.base_model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, a.adapter_dir)
    merged = model.merge_and_unload()
    merged = merged.to(torch.bfloat16)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(a.base_model, local_files_only=True, trust_remote_code=False)
    tok.save_pretrained(str(out_dir))
    _copy_non_weight_hf_files(Path(a.base_model), out_dir)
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
    smoke_pairs = [
        ("Solve 2x + 3 = 11 for x.", "I subtracted 3 from 11 and got 2x = 8, is x = 4?"),
        ("Solve 3y - 5 = 10 for y.", "I added 5 to 10 and got 3y = 15, so y = 5?"),
    ]
    prompts = [
        str(
            tok.apply_chat_template(
                [
                    {"role": "system", "content": tmpl.format(problem=smoke_pairs[i % len(smoke_pairs)][0])},
                    {"role": "user", "content": smoke_pairs[i % len(smoke_pairs)][1]},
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
        SamplingParams(
            temperature=0.6,
            top_p=0.95,
            max_tokens=int(a.max_tokens),
            skip_special_tokens=False,
        ),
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
        print("removed_bytes: 0")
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
    v.add_argument("--max-model-len", type=int, default=32768)
    v.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    v.set_defaults(fn=_cmd_vllm_smoke)

    c = sub.add_parser("cleanup")
    c.add_argument("--dir", required=True)
    c.set_defaults(fn=_cmd_cleanup)

    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
