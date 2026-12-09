"""T-053 Stage 2 formal 8-GPU 27B FSDP fp32-master LoRA SFT trainer (Inbox item 7).

Key contracts:
  - Base: /dev/shm/zhujie_a_group/Qwen3.6-27B (Qwen3_5ForConditionalGeneration, text-only LoRA).
  - LoRA: r=64, alpha=128 on all 256 language-model linear layers (q/k/v/o/gate/up/down_proj),
    excluding visual/vision_tower/merger; fp32 master LoRA weights + bf16 frozen base weights.
  - FSDP: FULL_SHARD with uniform-dtype wrap policy (DecoderLayers in bf16, LoRA Linears in fp32),
    torch.amp.autocast("cuda", dtype=torch.bfloat16) forward, and external fp32 cross-entropy
    strictly over active target tokens (labels != -100).
  - LR schedule: cosine decay with 10% linear warmup (default lr=2e-5), 3 epochs.
  - Fail-fast on first 2 optimizer steps: abort immediately on NaN/Inf or abnormal divergence.
  - Model selection strictly by 5% held-out training val_loss (zero Dev-100 contact).
  - Preserves best LoRA adapter at /dev/shm/zhujie_a_group/t053_work/sft_best_adapter/ (never /data).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t053.sft_smoke_27b import (
    LORA_TARGET_MODULES,
    _assert_inside_work,
    _decoder_layer_classes,
    _load_27b_model,
    _load_examples,
    _make_fsdp_lora_wrap_policy,
    build_input_and_labels,
    select_lm_lora_target_modules,
)


def compute_cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    """Linear warmup for ``warmup_steps`` then cosine decay to 0 (0-indexed ``step``)."""
    if total_steps <= 0:
        return float(base_lr)
    w = max(1, int(warmup_steps))
    if step < w:
        return float(base_lr) * float(step + 1) / float(w)
    if total_steps <= w:
        return float(base_lr)
    progress = float(step - w) / float(max(1, total_steps - w))
    progress = min(1.0, max(0.0, progress))
    return float(base_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def check_early_step_health(
    *,
    opt_step: int,
    loss: float,
    grad_norm: float,
    max_loss: float = 10.0,
    max_grad_norm: float = 100.0,
    check_steps: int = 2,
) -> None:
    """Fail-fast guard for the first ``check_steps`` optimizer steps (Inbox item 7.2)."""
    if not math.isfinite(loss):
        raise RuntimeError(f"Fail-fast abort at step {opt_step}: non-finite loss={loss}")
    if not math.isfinite(grad_norm):
        raise RuntimeError(f"Fail-fast abort at step {opt_step}: non-finite grad_norm={grad_norm}")
    if opt_step <= int(check_steps):
        if loss > float(max_loss):
            raise RuntimeError(
                f"Fail-fast abort at step {opt_step}: abnormal loss={loss:.4f} > {max_loss}"
            )
        if grad_norm > float(max_grad_norm):
            raise RuntimeError(
                f"Fail-fast abort at step {opt_step}: abnormal grad_norm={grad_norm:.4f} > {max_grad_norm}"
            )


def _micro_bs_for_length(length: int, max_tokens_per_micro: int, max_micro_bs: int) -> int:
    if length <= 0:
        return 1
    bs = max(1, int(max_tokens_per_micro) // int(length))
    return max(1, min(int(max_micro_bs), bs))


def build_epoch_step_plan(
    examples: Sequence[Mapping[str, Any]],
    *,
    world_size: int,
    global_batch_size: int = 32,
    max_tokens_per_micro: int = 9216,
    max_micro_bs: int = 4,
    seed: int = 42,
    epoch: int = 0,
) -> list[list[list[list[int]]]]:
    """Build synchronized 8-rank length-bucketed optimizer steps covering examples with zero stragglers.

    Returns ``steps``, where ``steps[s]`` is a list of micro-steps, ``micro[r]`` is the list of
    example indices for rank ``r``. Every rank executes the exact same number of micro-steps per
    optimizer step, and all 8 ranks in a micro-step have matched lengths and micro-batch size.
    """
    n = len(examples)
    if n < world_size:
        raise ValueError(f"need at least world_size={world_size} examples, got {n}")
    rng = random.Random(int(seed) + int(epoch) * 1009)
    order = list(range(n))
    rng.shuffle(order)

    # Sort within mega-batches to eliminate length-straggler idle time across 8 ranks
    mega = max(world_size * 32, int(global_batch_size) * 8)
    sorted_indices: list[int] = []
    for start in range(0, n, mega):
        chunk = order[start : start + mega]
        chunk.sort(key=lambda idx: int(examples[idx].get("n_total_tokens", 1)))
        sorted_indices.extend(chunk)

    # Slice into synchronized 8-rank micro-steps
    micro_steps: list[list[list[int]]] = []
    pos = 0
    while pos + world_size <= len(sorted_indices):
        # Peek worst length in a candidate group to pick safe micro_bs
        est_len = int(examples[sorted_indices[pos]].get("n_total_tokens", 1))
        mbs = _micro_bs_for_length(est_len, max_tokens_per_micro, max_micro_bs)
        while mbs > 1:
            end = pos + mbs * world_size
            if end <= len(sorted_indices):
                worst_len = max(
                    int(examples[idx].get("n_total_tokens", 1)) for idx in sorted_indices[pos:end]
                )
                if worst_len * mbs <= max_tokens_per_micro:
                    break
            mbs -= 1
        chunk = sorted_indices[pos : pos + mbs * world_size]
        pos += mbs * world_size
        per_rank = [chunk[r::world_size] for r in range(world_size)]
        micro_steps.append(per_rank)

    # Shuffle micro-steps so optimizer steps see diverse lengths across the epoch
    rng.shuffle(micro_steps)

    # Group micro-steps into optimizer steps of ~global_batch_size examples
    opt_steps: list[list[list[list[int]]]] = []
    cur: list[list[list[int]]] = []
    cur_ex = 0
    for ms in micro_steps:
        cur.append(ms)
        cur_ex += sum(len(rk) for rk in ms)
        if cur_ex >= int(global_batch_size):
            opt_steps.append(cur)
            cur = []
            cur_ex = 0
    if cur:
        opt_steps.append(cur)
    return opt_steps


def build_val_micro_plan(
    n_val: int,
    *,
    world_size: int,
    lengths: Sequence[int],
    max_tokens_per_micro: int = 9216,
    max_micro_bs: int = 4,
) -> list[list[list[tuple[int, bool]]]]:
    """Build synchronized 8-rank validation micro-steps covering all ``n_val`` items exactly once.

    Each entry is ``(idx, is_real)``; padded tail items have ``is_real=False`` so all 8 ranks
    execute identical forward counts (zero FSDP hang) while loss averages strictly over real items.
    """
    if n_val <= 0:
        return []
    order = sorted(range(n_val), key=lambda i: int(lengths[i]))
    padded: list[tuple[int, bool]] = [(i, True) for i in order]
    rem = len(padded) % world_size
    if rem:
        for _ in range(world_size - rem):
            padded.append((order[0], False))
    micro_steps: list[list[list[tuple[int, bool]]]] = []
    pos = 0
    while pos < len(padded):
        est_len = int(lengths[padded[pos][0]])
        mbs = _micro_bs_for_length(est_len, max_tokens_per_micro, max_micro_bs)
        while mbs > 1:
            end = pos + mbs * world_size
            if end <= len(padded):
                worst_len = max(int(lengths[idx]) for idx, _ in padded[pos:end])
                if worst_len * mbs <= max_tokens_per_micro:
                    break
            mbs -= 1
        chunk = padded[pos : pos + mbs * world_size]
        pos += mbs * world_size
        micro_steps.append([chunk[r::world_size] for r in range(world_size)])
    return micro_steps


def _collate_padded(
    tok_items: Sequence[tuple[list[int], list[int]]],
    *,
    pad_id: int,
    device: Any,
    max_seq_len: int,
) -> tuple[Any, Any, Any]:
    import torch

    max_len = max(len(ids) for ids, _ in tok_items)
    if max_len > int(max_seq_len):
        raise ValueError(f"sequence length {max_len} exceeds --max-seq-len {max_seq_len}")
    max_len = min(int(max_seq_len), ((max_len + 7) // 8) * 8)
    inp_list, lbl_list, mask_list = [], [], []
    for ids, lbl in tok_items:
        pad_n = max_len - len(ids)
        inp_list.append(list(ids) + [int(pad_id)] * pad_n)
        lbl_list.append(list(lbl) + [-100] * pad_n)
        mask_list.append([1] * len(ids) + [0] * pad_n)
    return (
        torch.tensor(inp_list, dtype=torch.long, device=device),
        torch.tensor(lbl_list, dtype=torch.long, device=device),
        torch.tensor(mask_list, dtype=torch.long, device=device),
    )


def _compute_batch_fp32_ce_sum_and_count(
    model: Any,
    input_ids: Any,
    labels: Any,
    attention_mask: Any,
    *,
    real_mask: Optional[Sequence[bool]] = None,
) -> tuple[Any, int]:
    """Compute exact fp32 CE sum and active token count strictly on real target tokens."""
    import torch
    import torch.nn.functional as F

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    shift_logits = out.logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    if real_mask is not None:
        shift_labels = shift_labels.clone()
        for bi, is_real in enumerate(real_mask):
            if not is_real:
                shift_labels[bi, :] = -100
    valid_mask = shift_labels != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return out.logits.float().sum() * 0.0, 0
    active_logits = shift_logits[valid_mask].float()
    active_labels = shift_labels[valid_mask]
    loss_sum = F.cross_entropy(active_logits, active_labels, reduction="sum")
    return loss_sum, n_valid


def _save_fsdp_lora_adapter(
    model: Any,
    *,
    adapter_dir: Path,
    rank: int,
) -> int:
    """Save PEFT LoRA adapter via CPU-offloaded FULL_STATE_DICT without double-filtering."""
    from torch.distributed.fsdp import (
        FullStateDictConfig,
        FullyShardedDataParallel as FSDP,
        StateDictType,
    )

    tmp_dir = adapter_dir.parent / (adapter_dir.name + ".saving_tmp")
    save_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_cfg):
        full_sd = model.state_dict()
    saved_bytes = 0
    if rank == 0:
        lora_raw_sd = {k: v for k, v in full_sd.items() if "lora_" in k}
        if not lora_raw_sd:
            raise RuntimeError("FSDP FULL_STATE_DICT contained 0 lora_ tensors")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        model.module.save_pretrained(str(tmp_dir), state_dict=lora_raw_sd, safe_serialization=True)
        af = tmp_dir / "adapter_model.safetensors"
        if not af.is_file() or af.stat().st_size < 1024:
            raise RuntimeError(f"Saved adapter missing or empty: {af}")
        saved_bytes = int(af.stat().st_size)
        if adapter_dir.exists():
            shutil.rmtree(adapter_dir)
        tmp_dir.rename(adapter_dir)
        del full_sd, lora_raw_sd
    return saved_bytes


def run_formal_sft(a: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
        MixedPrecision,
        ShardingStrategy,
    )
    from transformers import AutoTokenizer

    best_adapter_dir = Path(a.best_adapter_dir)
    _assert_inside_work(best_adapter_dir)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(local_rank)
    torch.manual_seed(int(a.seed) + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    t_start = time.monotonic()
    tok = AutoTokenizer.from_pretrained(a.base_model, local_files_only=True, trust_remote_code=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad_id is None:
        pad_id = 0

    train_rows = _load_examples(Path(a.train_jsonl))
    val_rows = _load_examples(Path(a.val_jsonl))

    # Pre-tokenize once on CPU so training loop has zero tokenization overhead
    train_tok = [build_input_and_labels(tok, r["prompt_text"], r["completion_text"]) for r in train_rows]
    val_tok = [build_input_and_labels(tok, r["prompt_text"], r["completion_text"]) for r in val_rows]
    val_lens = [len(ids) for ids, _ in val_tok]

    model = _load_27b_model(a.base_model, dtype=torch.bfloat16)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = False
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

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable_shard = sum(int(p.numel()) for p in trainable)
    opt = torch.optim.AdamW(
        trainable, lr=float(a.lr), betas=(0.9, 0.95), weight_decay=float(a.weight_decay)
    )

    epochs = int(a.epochs)
    epoch_plans = [
        build_epoch_step_plan(
            train_rows,
            world_size=world,
            global_batch_size=int(a.global_batch_size),
            max_tokens_per_micro=int(a.max_tokens_per_micro),
            max_micro_bs=int(a.max_micro_bs),
            seed=int(a.seed),
            epoch=ep,
        )
        for ep in range(epochs)
    ]
    total_opt_steps = sum(len(p) for p in epoch_plans)
    warmup_steps = max(1, int(round(total_opt_steps * float(a.warmup_ratio))))
    val_plan = build_val_micro_plan(
        len(val_rows),
        world_size=world,
        lengths=val_lens,
        max_tokens_per_micro=int(a.max_tokens_per_micro),
        max_micro_bs=int(a.max_micro_bs),
    )

    if rank == 0:
        print(
            f"[t053_sft_formal] train={len(train_rows)} val={len(val_rows)} epochs={epochs} "
            f"total_opt_steps={total_opt_steps} warmup_steps={warmup_steps} lr={a.lr} "
            f"global_bs={a.global_batch_size} lora_r={a.lora_r} lora_alpha={a.lora_alpha} "
            f"lora_target_layers={len(target_names)} shard_trainable={n_trainable_shard} "
            f"max_seq_len={a.max_seq_len}",
            flush=True,
        )

    @torch.no_grad()
    def _eval_val_loss() -> tuple[float, int]:
        model.eval()
        loss_sum_local = 0.0
        tok_cnt_local = 0
        for ms in val_plan:
            rank_entries = ms[rank]
            items = [val_tok[idx] for idx, _ in rank_entries]
            real_mask = [is_real for _, is_real in rank_entries]
            inp, lab, attn = _collate_padded(
                items, pad_id=pad_id, device=device, max_seq_len=int(a.max_seq_len)
            )
            lsum, ntok = _compute_batch_fp32_ce_sum_and_count(
                model, inp, lab, attn, real_mask=real_mask
            )
            loss_sum_local += float(lsum.item())
            tok_cnt_local += int(ntok)
        buf = torch.tensor([loss_sum_local, float(tok_cnt_local)], dtype=torch.float64, device=device)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        tot_loss = float(buf[0].item())
        tot_tok = int(buf[1].item())
        model.train()
        return (tot_loss / tot_tok) if tot_tok > 0 else float("nan"), tot_tok

    history: dict[str, Any] = {
        "config": {
            "base_model": str(a.base_model),
            "n_train": len(train_rows),
            "n_val": len(val_rows),
            "epochs": epochs,
            "total_opt_steps": total_opt_steps,
            "warmup_steps": warmup_steps,
            "lr": float(a.lr),
            "weight_decay": float(a.weight_decay),
            "global_batch_size": int(a.global_batch_size),
            "max_tokens_per_micro": int(a.max_tokens_per_micro),
            "max_micro_bs": int(a.max_micro_bs),
            "max_seq_len": int(a.max_seq_len),
            "lora_r": int(a.lora_r),
            "lora_alpha": int(a.lora_alpha),
            "lora_target_layers": len(target_names),
            "seed": int(a.seed),
        },
        "early_steps": [],
        "epochs": [],
    }

    torch.cuda.reset_peak_memory_stats()
    global_step = 0
    best_val_loss = float("inf")
    best_epoch = -1
    best_adapter_bytes = 0

    # Baseline val_loss at epoch 0 (before training) for reference
    val0, val_toks = _eval_val_loss()
    history["val_loss_epoch0"] = val0
    history["val_active_tokens"] = val_toks
    if rank == 0:
        print(f"[t053_sft_formal] epoch=0 val_loss={val0:.6f} val_tokens={val_toks}", flush=True)

    model.train()
    for ep in range(epochs):
        ep_t0 = time.monotonic()
        ep_loss_sum = 0.0
        ep_tok_cnt = 0
        plan = epoch_plans[ep]
        for s_idx, step_micros in enumerate(plan):
            step_t0 = time.monotonic()
            lr_now = compute_cosine_lr(global_step, total_opt_steps, warmup_steps, float(a.lr))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)

            # Precompute exact total active tokens across all ranks & micro-steps in this opt step
            # so gradient accumulation gives exact token-mean CE over the global batch.
            step_local_toks = 0
            for ms in step_micros:
                for idx in ms[rank]:
                    _ids, lbl = train_tok[idx]
                    step_local_toks += sum(1 for x in lbl[1:] if x != -100)
            tok_buf = torch.tensor([float(step_local_toks)], dtype=torch.float64, device=device)
            dist.all_reduce(tok_buf, op=dist.ReduceOp.SUM)
            step_global_toks = max(1.0, float(tok_buf.item()))

            step_loss_sum_local = 0.0
            for ms in step_micros:
                items = [train_tok[idx] for idx in ms[rank]]
                inp, lab, attn = _collate_padded(
                    items, pad_id=pad_id, device=device, max_seq_len=int(a.max_seq_len)
                )
                lsum, _ntok = _compute_batch_fp32_ce_sum_and_count(model, inp, lab, attn)
                # FSDP averages gradients across world_size, so multiply by world_size / step_global_toks
                scaled = lsum * (float(world) / step_global_toks)
                scaled.backward()
                step_loss_sum_local += float(lsum.detach().item())

            grad_norm_t = model.clip_grad_norm_(1.0)
            grad_norm = float(grad_norm_t.item()) if hasattr(grad_norm_t, "item") else float(grad_norm_t)

            lbuf = torch.tensor([step_loss_sum_local], dtype=torch.float64, device=device)
            dist.all_reduce(lbuf, op=dist.ReduceOp.SUM)
            step_loss = float(lbuf.item()) / step_global_toks

            global_step += 1
            check_early_step_health(
                opt_step=global_step,
                loss=step_loss,
                grad_norm=grad_norm,
                max_loss=float(a.failfast_max_loss),
                max_grad_norm=float(a.failfast_max_grad_norm),
                check_steps=2,
            )

            opt.step()
            ep_loss_sum += float(lbuf.item())
            ep_tok_cnt += int(step_global_toks)
            step_s = time.monotonic() - step_t0

            if global_step <= 2:
                rec_early = {
                    "step": global_step,
                    "loss": round(step_loss, 6),
                    "grad_norm": round(grad_norm, 6),
                    "lr": lr_now,
                    "step_seconds": round(step_s, 2),
                    "global_active_tokens": int(step_global_toks),
                }
                history["early_steps"].append(rec_early)
                if rank == 0:
                    print(
                        f"[t053_sft_formal] failfast_step={global_step}/2 loss={step_loss:.6f} "
                        f"grad_norm={grad_norm:.4f} lr={lr_now:.2e} step_s={step_s:.2f}",
                        flush=True,
                    )
            elif rank == 0 and (global_step % 25 == 0 or s_idx == len(plan) - 1):
                print(
                    f"[t053_sft_formal] epoch={ep + 1}/{epochs} step={global_step}/{total_opt_steps} "
                    f"loss={step_loss:.6f} grad_norm={grad_norm:.4f} lr={lr_now:.2e} step_s={step_s:.2f}",
                    flush=True,
                )

        ep_train_loss = ep_loss_sum / max(1, ep_tok_cnt)
        val_loss, _ = _eval_val_loss()
        ep_s = time.monotonic() - ep_t0
        is_best = bool(math.isfinite(val_loss) and val_loss < best_val_loss)
        if is_best:
            best_val_loss = val_loss
            best_epoch = ep + 1
            best_adapter_bytes = _save_fsdp_lora_adapter(
                model, adapter_dir=best_adapter_dir, rank=rank
            )
        dist.barrier()

        ep_rec = {
            "epoch": ep + 1,
            "train_loss": round(ep_train_loss, 6),
            "val_loss": round(val_loss, 6),
            "is_best": is_best,
            "epoch_seconds": round(ep_s, 2),
        }
        history["epochs"].append(ep_rec)
        if rank == 0:
            print(
                f"[t053_sft_formal] epoch_done={ep + 1}/{epochs} train_loss={ep_train_loss:.6f} "
                f"val_loss={val_loss:.6f} is_best={is_best} epoch_s={ep_s:.1f}",
                flush=True,
            )

    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())
    pbuf = torch.tensor([peak_alloc, peak_reserved], dtype=torch.float64, device=device)
    dist.all_reduce(pbuf, op=dist.ReduceOp.MAX)
    peak_alloc_max = int(pbuf[0].item())
    peak_reserved_max = int(pbuf[1].item())
    total_s = time.monotonic() - t_start

    history["best_epoch"] = best_epoch
    history["best_val_loss"] = round(best_val_loss, 6)
    history["best_adapter_dir"] = str(best_adapter_dir)
    history["best_adapter_bytes"] = int(best_adapter_bytes)
    history["peak_alloc_bytes_max"] = peak_alloc_max
    history["peak_reserved_bytes_max"] = peak_reserved_max
    history["total_seconds"] = round(total_s, 2)

    if rank == 0:
        hist_path = Path(a.history_json)
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(hist_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print("status: SFT_TRAIN_DONE")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"best_epoch: {best_epoch}")
        print(f"val_loss_epoch0: {val0:.6f}")
        print(f"best_val_loss: {best_val_loss:.6f}")
        print(f"best_adapter_dir: {best_adapter_dir}")
        print(f"best_adapter_bytes: {best_adapter_bytes}")
        print(f"total_opt_steps: {total_opt_steps}")
        print(f"train_seconds: {total_s:.2f}")
        print(f"peak_alloc_bytes_max: {peak_alloc_max}")
        print(f"peak_reserved_bytes_max: {peak_reserved_max}")
    dist.barrier()
    dist.destroy_process_group()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-053 Stage 2 formal 8-GPU 27B FSDP LoRA SFT")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--best-adapter-dir", required=True)
    ap.add_argument("--history-json", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.10)
    ap.add_argument("--global-batch-size", type=int, default=32)
    ap.add_argument("--max-tokens-per-micro", type=int, default=9216)
    ap.add_argument("--max-micro-bs", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=14080)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--failfast-max-loss", type=float, default=10.0)
    ap.add_argument("--failfast-max-grad-norm", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    return run_formal_sft(args)


if __name__ == "__main__":
    raise SystemExit(main())
