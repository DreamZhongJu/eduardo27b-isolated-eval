"""T-081 Stage 2 standalone 8-GPU 27B FSDP LoRA trainer & paired per-epoch step planner.

Fixes (Inbox #7 Items 9, 11):
  - Lives strictly inside ``training/t081_rft_r2/`` (zero edits to any T-077 file).
  - NEVER borrows T-077's ``--max-opt-steps`` smoke flag!
  - Uses length key ``n_total_tokens`` (matching T-081 ``data_builder.py`` output).
  - Paired step alignment:
      1. Plans 3 epochs of batches for R2-sel and R2-rand independently using the same
         dynamic token-budget micro-batching (world_size=8, GBS=32, max_tokens_per_micro=9216,
         max_micro_bs=4, seed=42).
      2. Truncates EACH epoch ``ep`` to ``cap_ep = min(len(sel_plan[ep]), len(rand_plan[ep]))``.
      3. Schedules cosine LR + 10% warmup over the truncated ``total_opt_steps = sum(cap_ep)``.
      4. Runs in FORMAL mode (``is_smoke=False``) for all 3 epochs, evaluates validation loss
         after EVERY epoch, and selects ``best_epoch`` strictly by lowest validation loss.
  - CPU merge hard-asserts output path is NOT under ``/data`` (must be under ``/dev/shm``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Mapping, Optional, Sequence

from training.t081_rft_r2.config import T081_LORA_SFT_HYPERPARAMS
from training.t081_rft_r2.runtime_guards import assert_merged_weight_not_on_data


def build_epoch_step_plan_t081(
    rows: Sequence[Mapping[str, Any]],
    *,
    length_key: str = "n_total_tokens",
    world_size: int = 8,
    global_batch_size: int = 32,
    max_tokens_per_micro: int = 9216,
    max_micro_bs: int = 4,
    seed: int = 42,
    epoch: int = 0,
) -> list[list[list[int]]]:
    """Deterministic per-epoch optimizer step plan grouped by ``n_total_tokens``.

    Returns a list of optimizer steps; each step is a list of micro-batches across ranks.
    """
    n = len(rows)
    if n == 0:
        return []
    for i, r in enumerate(rows):
        if length_key not in r:
            raise KeyError(f"Row {i} missing required length_key={length_key!r}")

    idxs = list(range(n))
    rng = random.Random(int(seed) + 1009 * int(epoch))
    rng.shuffle(idxs)

    gbs = max(int(world_size), int(global_batch_size))
    steps: list[list[list[int]]] = []
    for start in range(0, n, gbs):
        chunk = idxs[start : start + gbs]
        if len(chunk) < int(world_size):
            # Pad small tail to world_size by wrapping deterministically so all ranks stay synced
            while len(chunk) < int(world_size):
                chunk.append(chunk[len(chunk) % len(chunk)])
        # Pack chunk into micro-batches respecting max_tokens_per_micro and max_micro_bs per rank
        per_rank_chunks = [chunk[r :: int(world_size)] for r in range(int(world_size))]
        max_len_rank = max(len(c) for c in per_rank_chunks)
        for c in per_rank_chunks:
            while len(c) < max_len_rank:
                c.append(c[-1])

        micros_per_rank: list[list[list[int]]] = []
        for r_items in per_rank_chunks:
            r_micros: list[list[int]] = []
            cur: list[int] = []
            cur_max_len = 0
            for idx in r_items:
                L = int(rows[idx][length_key])
                cand_max = max(cur_max_len, L)
                if cur and (len(cur) >= int(max_micro_bs) or cand_max * (len(cur) + 1) > int(max_tokens_per_micro)):
                    r_micros.append(cur)
                    cur = [idx]
                    cur_max_len = L
                else:
                    cur.append(idx)
                    cur_max_len = cand_max
            if cur:
                r_micros.append(cur)
            micros_per_rank.append(r_micros)

        n_micro = max(len(m) for m in micros_per_rank)
        for m in micros_per_rank:
            while len(m) < n_micro:
                m.append([m[-1][-1]])
        # Transpose to step[micro_idx][rank] = list[row_idx]
        step_micros = [[micros_per_rank[r][mi] for r in range(int(world_size))] for mi in range(n_micro)]
        steps.append(step_micros)
    return steps


def cosine_warmup_lr(
    step_1based: int,
    *,
    total_steps: int,
    base_lr: float,
    warmup_ratio: float = 0.10,
) -> float:
    """Cosine decay with linear warmup over truncated total_steps."""
    tot = max(1, int(total_steps))
    w = max(1, int(round(tot * float(warmup_ratio))))
    s = max(1, min(int(step_1based), tot))
    if s <= w:
        return float(base_lr) * (s / w)
    progress = (s - w) / max(1, tot - w)
    return float(base_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def plan_paired_three_epoch_steps(
    sel_rows: Sequence[Mapping[str, Any]],
    rand_rows: Sequence[Mapping[str, Any]],
    *,
    length_key: str = "n_total_tokens",
    world_size: int = 8,
    global_batch_size: int = 32,
    max_tokens_per_micro: int = 9216,
    max_micro_bs: int = 4,
    epochs: int = 3,
    seed: int = 42,
    lr: float = 2e-5,
    warmup_ratio: float = 0.10,
) -> dict[str, Any]:
    """Build 3-epoch plans for both arms and truncate EACH epoch to min(sel_steps, rand_steps).

    Guarantees:
      - ``is_smoke = False`` (formal mode, all 3 epochs with per-epoch val loss selection)
      - ``sel_steps[ep] == rand_steps[ep] == per_epoch_step_caps[ep]`` for every epoch
      - LR schedule computed strictly over truncated ``total_opt_steps = sum(per_epoch_step_caps)``
    """
    sel_raw = [
        build_epoch_step_plan_t081(
            sel_rows,
            length_key=length_key,
            world_size=world_size,
            global_batch_size=global_batch_size,
            max_tokens_per_micro=max_tokens_per_micro,
            max_micro_bs=max_micro_bs,
            seed=seed,
            epoch=ep,
        )
        for ep in range(int(epochs))
    ]
    rand_raw = [
        build_epoch_step_plan_t081(
            rand_rows,
            length_key=length_key,
            world_size=world_size,
            global_batch_size=global_batch_size,
            max_tokens_per_micro=max_tokens_per_micro,
            max_micro_bs=max_micro_bs,
            seed=seed,
            epoch=ep,
        )
        for ep in range(int(epochs))
    ]

    per_epoch_caps = [min(len(sel_raw[ep]), len(rand_raw[ep])) for ep in range(int(epochs))]
    sel_capped = [sel_raw[ep][: per_epoch_caps[ep]] for ep in range(int(epochs))]
    rand_capped = [rand_raw[ep][: per_epoch_caps[ep]] for ep in range(int(epochs))]
    total_opt_steps = sum(per_epoch_caps)
    warmup_steps = max(1, int(round(total_opt_steps * float(warmup_ratio)))) if total_opt_steps > 0 else 0

    lr_schedule = [
        cosine_warmup_lr(s, total_steps=total_opt_steps, base_lr=lr, warmup_ratio=warmup_ratio)
        for s in range(1, total_opt_steps + 1)
    ]

    return {
        "is_smoke": False,
        "epochs": int(epochs),
        "length_key": length_key,
        "sel_raw_steps_per_epoch": [len(p) for p in sel_raw],
        "rand_raw_steps_per_epoch": [len(p) for p in rand_raw],
        "per_epoch_step_caps": per_epoch_caps,
        "sel_capped_steps_per_epoch": [len(p) for p in sel_capped],
        "rand_capped_steps_per_epoch": [len(p) for p in rand_capped],
        "total_opt_steps": total_opt_steps,
        "warmup_steps": warmup_steps,
        "lr_first_step": lr_schedule[0] if lr_schedule else 0.0,
        "lr_last_step": lr_schedule[-1] if lr_schedule else 0.0,
        "val_selection_every_epoch": True,
        "sel_plans": sel_capped,
        "rand_plans": rand_capped,
    }


def select_best_epoch_from_val_losses(val_losses: Sequence[float]) -> dict[str, Any]:
    """Select best 1-based epoch strictly by lowest finite validation loss."""
    best_ep = 0
    best_val = float("inf")
    records = []
    for idx, vl in enumerate(val_losses):
        v = float(vl)
        is_best = bool(math.isfinite(v) and v < best_val)
        if is_best:
            best_val = v
            best_ep = idx + 1
        records.append({"epoch": idx + 1, "val_loss": round(v, 6), "is_best": is_best})
    if best_ep == 0:
        raise ValueError("No finite validation loss observed across epochs")
    return {"best_epoch": best_ep, "best_val_loss": round(best_val, 6), "epochs": records}


def run_formal_r2_sft(args: argparse.Namespace) -> int:
    """Standalone formal 8-GPU 27B FSDP LoRA training for R2-sel or R2-rand with per-epoch step cap.

    Runs strictly in formal mode (3 epochs, per-epoch val loss selection, cosine LR over
    truncated total_opt_steps, length_key='n_total_tokens').
    """
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from training.cs_bsp_t053.sft_train_27b import (
        _collate_padded,
        _compute_batch_fp32_ce_sum_and_count,
        _decoder_layer_classes,
        _find_lora_targets,
        _make_fsdp_lora_wrap_policy,
        _save_fsdp_lora_adapter,
        _tokenize_examples,
        build_val_micro_plan,
    )

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    train_rows = [json.loads(ln) for ln in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]

    caps = [int(x) for x in str(args.per_epoch_step_caps).split(",") if x.strip()]
    epochs = int(args.epochs)
    if len(caps) != epochs:
        raise ValueError(f"per_epoch_step_caps length {len(caps)} != epochs {epochs}")

    epoch_plans = [
        build_epoch_step_plan_t081(
            train_rows,
            length_key="n_total_tokens",
            world_size=world,
            global_batch_size=int(args.global_batch_size),
            max_tokens_per_micro=int(args.max_tokens_per_micro),
            max_micro_bs=int(args.max_micro_bs),
            seed=int(args.seed),
            epoch=ep,
        )[: caps[ep]]
        for ep in range(epochs)
    ]
    total_opt_steps = sum(len(pl) for pl in epoch_plans)

    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True, trust_remote_code=False)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    train_tok = _tokenize_examples(train_rows, tok, max_seq_len=int(args.max_seq_len))
    val_tok = _tokenize_examples(val_rows, tok, max_seq_len=int(args.max_seq_len))
    val_lens = [int(r["n_total_tokens"]) for r in val_rows]

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
    )
    target_names = _find_lora_targets(base)
    lora_cfg = LoraConfig(
        r=int(args.lora_r),
        lora_alpha=int(args.lora_alpha),
        lora_dropout=float(args.lora_dropout),
        target_modules=target_names,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    dec_classes = _decoder_layer_classes(model)
    wrap_policy = _make_fsdp_lora_wrap_policy(dec_classes)
    mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16)
    model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=wrap_policy,
        mixed_precision=mp,
        device_id=device,
        use_orig_params=True,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(args.lr), betas=(0.9, 0.95), eps=1e-8, weight_decay=float(args.weight_decay))

    val_plan = build_val_micro_plan(
        len(val_tok),
        world_size=world,
        lengths=val_lens,
        max_tokens_per_micro=int(args.max_tokens_per_micro),
        max_micro_bs=int(args.max_micro_bs),
    )

    def _eval_val_loss() -> float:
        model.eval()
        loss_sum, tok_cnt = 0.0, 0
        with torch.no_grad():
            for micro in val_plan:
                items = micro[rank]
                tok_batch = [val_tok[idx] for idx, _ in items]
                real_mask = [is_real for _, is_real in items]
                inp, lbl, msk = _collate_padded(tok_batch, pad_id=pad_id, device=device, max_seq_len=int(args.max_seq_len))
                ls, nv = _compute_batch_fp32_ce_sum_and_count(model, inp, lbl, msk, real_mask=real_mask)
                loss_sum += float(ls.item())
                tok_cnt += int(nv)
        buf = torch.tensor([loss_sum, float(tok_cnt)], dtype=torch.float64, device=device)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        model.train()
        return float(buf[0].item()) / max(1, int(buf[1].item()))

    t0 = time.monotonic()
    val0 = _eval_val_loss()
    best_val = float("inf")
    best_epoch = 0
    best_adapter_dir = Path(args.best_adapter_dir)
    global_step = 0
    epoch_records = []

    for ep in range(epochs):
        plan = epoch_plans[ep]
        ep_loss_sum, ep_tok_cnt = 0.0, 0
        for step_micros in plan:
            global_step += 1
            lr_now = cosine_warmup_lr(
                global_step,
                total_steps=total_opt_steps,
                base_lr=float(args.lr),
                warmup_ratio=float(args.warmup_ratio),
            )
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)

            # Count active supervised tokens across all micro-batches in this step
            step_toks_local = 0
            for micro in step_micros:
                for idx in micro[rank]:
                    step_toks_local += int(train_rows[idx]["n_supervised_tokens"])
            tbuf = torch.tensor([float(step_toks_local)], dtype=torch.float64, device=device)
            dist.all_reduce(tbuf, op=dist.ReduceOp.SUM)
            step_global_toks = max(1, int(tbuf.item()))

            step_loss_local = 0.0
            for micro in step_micros:
                tok_batch = [train_tok[idx] for idx in micro[rank]]
                real_mask = [True] * len(tok_batch)
                inp, lbl, msk = _collate_padded(tok_batch, pad_id=pad_id, device=device, max_seq_len=int(args.max_seq_len))
                ls, nv = _compute_batch_fp32_ce_sum_and_count(model, inp, lbl, msk, real_mask=real_mask)
                (ls / float(step_global_toks)).backward()
                step_loss_local += float(ls.item())
                ep_tok_cnt += int(nv)
            ep_loss_sum += step_loss_local
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

        val_loss = _eval_val_loss()
        is_best = bool(math.isfinite(val_loss) and val_loss < best_val)
        if is_best:
            best_val = val_loss
            best_epoch = ep + 1
            _save_fsdp_lora_adapter(model, adapter_dir=best_adapter_dir, rank=rank)
        dist.barrier()
        epoch_records.append(
            {
                "epoch": ep + 1,
                "steps": len(plan),
                "train_loss": round(ep_loss_sum / max(1, ep_tok_cnt), 6),
                "val_loss": round(val_loss, 6),
                "is_best": is_best,
            }
        )

    if rank == 0:
        hist = {
            "arm": str(args.arm),
            "is_smoke": False,
            "epochs": epochs,
            "per_epoch_step_caps": caps,
            "total_opt_steps": total_opt_steps,
            "val_loss_epoch0": round(val0, 6),
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val, 6),
            "epoch_records": epoch_records,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
        hp = Path(args.history_json)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(json.dumps(hist, indent=2, sort_keys=True), encoding="utf-8")
        print("status: T081_SFT_TRAIN_DONE")
        print("rc: 0")
        print(f"arm: {args.arm}")
        print(f"best_epoch: {best_epoch}")
        print(f"best_val_loss: {best_val:.6f}")
        print(f"total_opt_steps: {total_opt_steps}")

    dist.barrier()
    dist.destroy_process_group()
    return 0


def build_train_parser() -> argparse.ArgumentParser:
    hp = T081_LORA_SFT_HYPERPARAMS
    ap = argparse.ArgumentParser(description="T-081 Stage 2 paired formal 3-epoch LoRA trainer & planner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plan", help="Compute matched per-epoch step caps for R2-sel & R2-rand (CPU)")
    pl.add_argument("--r2-sel-train-jsonl", required=True)
    pl.add_argument("--r2-rand-train-jsonl", required=True)
    pl.add_argument("--out-plan-json", required=True)
    pl.add_argument("--world-size", type=int, default=8)
    pl.add_argument("--global-batch-size", type=int, default=hp["global_batch_size"])
    pl.add_argument("--max-tokens-per-micro", type=int, default=hp["max_tokens_per_micro"])
    pl.add_argument("--max-micro-bs", type=int, default=hp["max_micro_bs"])
    pl.add_argument("--epochs", type=int, default=hp["epochs"])
    pl.add_argument("--lr", type=float, default=hp["lr"])
    pl.add_argument("--warmup-ratio", type=float, default=hp["warmup_ratio"])
    pl.add_argument("--seed", type=int, default=hp["seed"])

    tr = sub.add_parser("train", help="Run formal 3-epoch 8-GPU FSDP LoRA training for one arm")
    tr.add_argument("--arm", choices=("R2-sel", "R2-rand"), required=True)
    tr.add_argument("--base-model", required=True)
    tr.add_argument("--train-jsonl", required=True)
    tr.add_argument("--val-jsonl", required=True)
    tr.add_argument("--best-adapter-dir", required=True)
    tr.add_argument("--history-json", required=True)
    tr.add_argument("--per-epoch-step-caps", required=True, help="Comma-separated caps e.g. 95,95,95")
    tr.add_argument("--epochs", type=int, default=hp["epochs"])
    tr.add_argument("--lr", type=float, default=hp["lr"])
    tr.add_argument("--weight-decay", type=float, default=hp["weight_decay"])
    tr.add_argument("--warmup-ratio", type=float, default=hp["warmup_ratio"])
    tr.add_argument("--global-batch-size", type=int, default=hp["global_batch_size"])
    tr.add_argument("--max-tokens-per-micro", type=int, default=hp["max_tokens_per_micro"])
    tr.add_argument("--max-micro-bs", type=int, default=hp["max_micro_bs"])
    tr.add_argument("--max-seq-len", type=int, default=hp["max_seq_len"])
    tr.add_argument("--lora-r", type=int, default=hp["lora_r"])
    tr.add_argument("--lora-alpha", type=int, default=hp["lora_alpha"])
    tr.add_argument("--lora-dropout", type=float, default=hp["lora_dropout"])
    tr.add_argument("--seed", type=int, default=hp["seed"])

    mg = sub.add_parser("merge", help="Merge LoRA adapter onto A7 base strictly into /dev/shm")
    mg.add_argument("--base-model", required=True)
    mg.add_argument("--adapter-dir", required=True)
    mg.add_argument("--merged-dir", required=True)
    mg.add_argument("--work-root", required=True)
    mg.add_argument("--out-json", default="")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_train_parser()
    args = ap.parse_args(argv)

    if args.cmd == "plan":
        sel_rows = [json.loads(ln) for ln in Path(args.r2_sel_train_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        rand_rows = [json.loads(ln) for ln in Path(args.r2_rand_train_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        plan = plan_paired_three_epoch_steps(
            sel_rows,
            rand_rows,
            length_key="n_total_tokens",
            world_size=int(args.world_size),
            global_batch_size=int(args.global_batch_size),
            max_tokens_per_micro=int(args.max_tokens_per_micro),
            max_micro_bs=int(args.max_micro_bs),
            epochs=int(args.epochs),
            seed=int(args.seed),
            lr=float(args.lr),
            warmup_ratio=float(args.warmup_ratio),
        )
        summary = {k: v for k, v in plan.items() if k not in ("sel_plans", "rand_plans")}
        out_p = Path(args.out_plan_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        print("status: STAGE2_PLAN_READY")
        print("rc: 0")
        print(f"per_epoch_step_caps: {','.join(str(x) for x in summary['per_epoch_step_caps'])}")
        print(f"total_opt_steps: {summary['total_opt_steps']}")
        return 0

    if args.cmd == "merge":
        assert_merged_weight_not_on_data(args.merged_dir)
        from training.t077_state_sft.train_b3_27b import run_b3_merge

        return int(run_b3_merge(args))

    return run_formal_r2_sft(args)


if __name__ == "__main__":
    raise SystemExit(main())
