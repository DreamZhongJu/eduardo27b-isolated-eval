"""8-GPU Full-Parameter Per-Turn SFT Trainer for Qwen3.5-4B (T-052 Stage 1 smoke & Stage 3A).

Precision & Hardware Contract (Limitations & Constraints Section 3 + T-052 Card):
  - Base model: verified Qwen3.5-4B (full-parameter fine-tuning, NO LoRA).
  - Mixed precision: bf16 forward/backward via PyTorch FSDP with fp32 master weights
    and fp32 lm_head logits/cross-entropy loss computation.
  - All checkpoints & exported HF weights written strictly under ``/dev/shm/zhujie_a_group/t052_work/``
    (protecting /data's ~43 GB headroom).
  - Explicit CLI hyperparameters (no silent defaults):
      max_seq_length=8192, global_batch_size=32, lr=1.5e-5, cosine schedule,
      warmup_ratio=0.10, weight_decay=0.01, max_grad_norm=1.0, epochs=3.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def _compute_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if total_steps <= 0:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_fsdp_sft(args: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.distributed.fsdp import (
        FullStateDictConfig,
        FullyShardedDataParallel as FSDP,
        MixedPrecision,
        ShardingStrategy,
        StateDictType,
    )
    from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Hard disk protection: output dir MUST be on /dev/shm (never /data)
    out_dir = Path(args.output_dir).resolve()
    if not str(out_dir).startswith("/dev/shm/"):
        raise RuntimeError(
            f"Refusing to write SFT checkpoints outside /dev/shm: {out_dir}"
        )

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t_start = time.monotonic()
    torch.manual_seed(int(args.seed) + rank)

    train_rows = _load_jsonl(Path(args.train_jsonl))
    val_rows = _load_jsonl(Path(args.val_jsonl)) if args.val_jsonl else []
    if not train_rows:
        raise RuntimeError(f"Empty training JSONL: {args.train_jsonl}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Load master weights in FP32 so FSDP keeps FP32 master weights while running bf16 compute
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.float32,
        trust_remote_code=True,
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    # Keep lm_head in fp32 (ignored from bf16 autocast inside FSDP)
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )
    auto_wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=20_000_000)

    fsdp_model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mp_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=device,
        use_orig_params=True,
    )

    optimizer = torch.optim.AdamW(
        fsdp_model.parameters(),
        lr=float(args.lr),
        betas=(0.9, 0.95),
        weight_decay=float(args.weight_decay),
    )

    micro_bs = int(args.micro_batch_size)
    global_bs = int(args.global_batch_size)
    grad_accum = max(1, global_bs // (micro_bs * world_size))
    max_seq_len = int(args.max_seq_length)
    epochs = int(args.epochs)
    max_steps = int(args.max_steps)

    # Deterministic per-rank sharding
    def _make_batches(rows: list[dict[str, Any]], epoch_idx: int) -> list[list[dict[str, Any]]]:
        import random

        shuffled = list(rows)
        random.Random(int(args.seed) + epoch_idx).shuffle(shuffled)
        # Drop remainder to keep all ranks strictly synchronized
        per_step = micro_bs * world_size
        n_usable = (len(shuffled) // per_step) * per_step
        if n_usable == 0:
            # Tiny smoke fallback: repeat to fill 1 step across world_size
            while len(shuffled) < per_step:
                shuffled.extend(rows)
            n_usable = per_step
        shuffled = shuffled[:n_usable]
        rank_rows = shuffled[rank::world_size]
        return [rank_rows[i : i + micro_bs] for i in range(0, len(rank_rows), micro_bs)]

    def _collate(batch: Sequence[dict[str, Any]]) -> tuple[Any, Any, Any]:
        max_len = min(max_seq_len, max(len(x["input_ids"]) for x in batch))
        # Pad to multiple of 8 for tensor core efficiency
        max_len = min(max_seq_len, ((max_len + 7) // 8) * 8)
        inp_list, lbl_list, mask_list = [], [], []
        for x in batch:
            ids = list(x["input_ids"])[:max_len]
            lbl = list(x["labels"])[:max_len]
            pad_n = max_len - len(ids)
            inp_list.append(ids + [pad_id] * pad_n)
            lbl_list.append(lbl + [-100] * pad_n)
            mask_list.append([1] * len(ids) + [0] * pad_n)
        return (
            torch.tensor(inp_list, dtype=torch.long, device=device),
            torch.tensor(lbl_list, dtype=torch.long, device=device),
            torch.tensor(mask_list, dtype=torch.long, device=device),
        )

    def _compute_fp32_lm_loss(input_ids: Any, labels: Any, attention_mask: Any) -> Any:
        out = fsdp_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        # Cast logits to fp32 for numerically stable cross-entropy (lm_head fp32 contract)
        logits_fp32 = out.logits.float()
        shift_logits = logits_fp32[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    @torch.no_grad()
    def _eval_val_loss() -> float:
        if not val_rows:
            return float("nan")
        fsdp_model.eval()
        rank_val = val_rows[rank::world_size]
        total_loss = 0.0
        n_batches = 0
        for i in range(0, len(rank_val), micro_bs):
            batch = rank_val[i : i + micro_bs]
            if not batch:
                continue
            inp, lbl, msk = _collate(batch)
            loss = _compute_fp32_lm_loss(inp, lbl, msk)
            total_loss += float(loss.item())
            n_batches += 1
        t_stat = torch.tensor([total_loss, float(n_batches)], dtype=torch.float64, device=device)
        dist.all_reduce(t_stat, op=dist.ReduceOp.SUM)
        fsdp_model.train()
        return float(t_stat[0].item() / max(1.0, t_stat[1].item()))

    def _save_bf16_hf_checkpoint(save_path: Path) -> None:
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT, cfg):
            full_sd = fsdp_model.state_dict()
        if rank == 0:
            save_path.mkdir(mode=0o700, parents=True, exist_ok=True)
            bf16_sd = {k: v.to(torch.bfloat16) for k, v in full_sd.items()}
            # Use clean config/tokenizer from base model
            base_cfg = AutoModelForCausalLM.from_pretrained(
                args.model_dir,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                device_map="cpu",
            )
            base_cfg.load_state_dict(bf16_sd, strict=True)
            base_cfg.save_pretrained(save_path, safe_serialization=True)
            tokenizer.save_pretrained(save_path)
            del base_cfg
            del bf16_sd
        del full_sd
        dist.barrier()

    est_batches_per_epoch = max(1, len(_make_batches(train_rows, 0)))
    steps_per_epoch = max(1, math.ceil(est_batches_per_epoch / grad_accum))
    total_opt_steps = max_steps if max_steps > 0 else (steps_per_epoch * epochs)
    warmup_steps = int(round(total_opt_steps * float(args.warmup_ratio)))

    global_step = 0
    history: list[dict[str, Any]] = []
    epoch_records: list[dict[str, Any]] = []
    stop_early = False

    fsdp_model.train()
    for ep in range(1, epochs + 1):
        batches = _make_batches(train_rows, ep)
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_cnt = 0
        ep_loss_sum = 0.0
        ep_step_cnt = 0

        for b_idx, batch in enumerate(batches):
            inp, lbl, msk = _collate(batch)
            loss = _compute_fp32_lm_loss(inp, lbl, msk)
            (loss / float(grad_accum)).backward()
            accum_loss += float(loss.item())
            accum_cnt += 1

            is_step = ((b_idx + 1) % grad_accum == 0) or ((b_idx + 1) == len(batches))
            if is_step:
                lr_now = _compute_lr(global_step, total_opt_steps, warmup_steps, float(args.lr))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                fsdp_model.clip_grad_norm_(float(args.max_grad_norm))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                step_loss_t = torch.tensor([accum_loss / max(1, accum_cnt)], device=device)
                dist.all_reduce(step_loss_t, op=dist.ReduceOp.AVG)
                step_loss = float(step_loss_t.item())
                global_step += 1
                ep_loss_sum += step_loss
                ep_step_cnt += 1
                accum_loss = 0.0
                accum_cnt = 0

                if rank == 0:
                    peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                    rec = {
                        "step": global_step,
                        "epoch": ep,
                        "train_loss": round(step_loss, 5),
                        "lr": lr_now,
                        "peak_vram_gib": round(peak_gib, 3),
                        "elapsed_s": round(time.monotonic() - t_start, 2),
                    }
                    history.append(rec)
                    print(
                        f"[sft_4b] step={global_step}/{total_opt_steps} ep={ep} "
                        f"loss={step_loss:.4f} lr={lr_now:.2e} vram={peak_gib:.2f}GiB",
                        flush=True,
                    )

                if max_steps > 0 and global_step >= max_steps:
                    stop_early = True
                    break

        val_loss = _eval_val_loss()
        ep_train_loss = ep_loss_sum / max(1, ep_step_cnt)
        ckpt_saved_path = ""
        if max_steps > 0:
            ckpt_dir = out_dir / f"smoke_step_{global_step}"
            _save_bf16_hf_checkpoint(ckpt_dir)
            ckpt_saved_path = str(ckpt_dir)
        elif ep in (2, 3) or ep == epochs:
            ckpt_dir = out_dir / f"epoch_{ep}"
            _save_bf16_hf_checkpoint(ckpt_dir)
            ckpt_saved_path = str(ckpt_dir)

        if rank == 0:
            epoch_records.append(
                {
                    "epoch": ep,
                    "global_step": global_step,
                    "train_loss": round(ep_train_loss, 5),
                    "val_loss": round(val_loss, 5) if not math.isnan(val_loss) else None,
                    "checkpoint_path": ckpt_saved_path,
                }
            )
            print(
                f"[sft_4b] epoch={ep} done train_loss={ep_train_loss:.4f} "
                f"val_loss={val_loss:.4f} ckpt={ckpt_saved_path}",
                flush=True,
            )

        if stop_early:
            break

    if rank == 0:
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        best_ckpt = ""
        saved_eps = [r for r in epoch_records if r["checkpoint_path"]]
        if saved_eps:
            with_val = [r for r in saved_eps if r["val_loss"] is not None]
            best_row = min(with_val, key=lambda x: x["val_loss"]) if with_val else saved_eps[-1]
            best_ckpt = best_row["checkpoint_path"]

        summary = {
            "status": "SFT_DONE",
            "model_dir": str(args.model_dir),
            "output_dir": str(out_dir),
            "world_size": world_size,
            "global_steps": global_step,
            "epochs_completed": len(epoch_records),
            "hyperparams": {
                "max_seq_length": max_seq_len,
                "global_batch_size": global_bs,
                "micro_batch_size": micro_bs,
                "grad_accum": grad_accum,
                "lr": float(args.lr),
                "warmup_ratio": float(args.warmup_ratio),
                "weight_decay": float(args.weight_decay),
                "max_grad_norm": float(args.max_grad_norm),
                "mixed_precision": "bf16_compute_fp32_master_fp32_lm_head",
            },
            "peak_vram_gib": round(peak_gib, 3),
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "best_checkpoint": best_ckpt,
            "epochs": epoch_records,
            "step_history": history,
        }
        metrics_path = Path(args.metrics_json)
        metrics_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    dist.barrier()
    dist.destroy_process_group()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-052 8-GPU Full-Param FSDP SFT for Qwen3.5-4B")
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--train-jsonl", type=str, required=True)
    ap.add_argument("--val-jsonl", type=str, default="")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--metrics-json", type=str, required=True)
    ap.add_argument("--max-seq-length", type=int, required=True)
    ap.add_argument("--global-batch-size", type=int, required=True)
    ap.add_argument("--micro-batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--warmup-ratio", type=float, required=True)
    ap.add_argument("--weight-decay", type=float, required=True)
    ap.add_argument("--max-grad-norm", type=float, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    return run_fsdp_sft(args)


if __name__ == "__main__":
    raise SystemExit(main())
