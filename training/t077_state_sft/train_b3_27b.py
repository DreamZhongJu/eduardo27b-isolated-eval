"""T-077 Stage 1/2 8-GPU 27B FSDP fp32-master LoRA SFT trainer & CPU merger for B3.

Reuses T-053 ``sft_smoke_27b``, ``sft_train_27b``, and ``stage2_merge_gates`` read-only while
enforcing T-077's strict contracts:
  - Isolated scratch under ``/dev/shm/zhujie_a_group/t077_work`` (never touches ``t053_work``).
  - Never asserts ``realpath(base_model)`` is under ``/dev/shm`` (supports ``/data/weights/``).
  - Replays A7's exact 3-epoch length-bucketed batch & optimizer-step plan via
    ``--step-plan-length-key a7_n_total_tokens`` (530 steps, 53 warmup, seed 42, global BS 32).
  - Supports ``--max-opt-steps N`` for Stage 1 isolated smoke (finite loss, valid grad norm,
    current-turn-only supervision mask check, zero continuation into formal training).
  - Selects formal B3 checkpoint strictly by lowest held-out 5% ``val_loss`` within B3.
  - ``merge`` subcommand runs CPU ``merge_and_unload`` + Hard Gate A + SHA-256 manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from training.cs_bsp_t053.sft_smoke_27b import (
    LORA_TARGET_MODULES,
    _decoder_layer_classes,
    _load_27b_model,
    _load_examples,
    _make_fsdp_lora_wrap_policy,
    build_input_and_labels,
    select_lm_lora_target_modules,
)
from training.cs_bsp_t053.sft_train_27b import (
    _collate_padded,
    _compute_batch_fp32_ce_sum_and_count,
    _save_fsdp_lora_adapter,
    build_val_micro_plan,
    check_early_step_health,
    compute_cosine_lr,
)
from training.cs_bsp_t053.stage2_merge_gates import verify_merged_safetensors_static
from training.t077_state_sft.data_builder import build_epoch_step_plan_with_length_key

T077_WORK_ROOT = Path("/dev/shm/zhujie_a_group/t077_work")


def assert_inside_t077_work(path: Path, work_root: Path = T077_WORK_ROOT) -> None:
    rp = Path(path).resolve()
    root = work_root.resolve() if work_root.exists() else work_root
    if not str(rp).startswith(str(root)):
        raise ValueError(f"refusing to write {rp}: outside T-077 isolated work root {root}")


def sha256_dir_manifest(model_dir: Path) -> dict[str, Any]:
    """Compute sorted SHA-256 manifest for safetensors & config files in ``model_dir``."""
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    for p in sorted(Path(model_dir).iterdir()):
        if not p.is_file():
            continue
        if p.suffix in (".safetensors", ".json") or p.name.startswith("tokenizer"):
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            sz = int(p.stat().st_size)
            total_bytes += sz
            entries.append({"name": p.name, "bytes": sz, "sha256": h.hexdigest()})
    digest = hashlib.sha256(
        "\n".join(f"{e['sha256']}  {e['name']}" for e in entries).encode("utf-8")
    ).hexdigest()
    return {"total_bytes": total_bytes, "n_files": len(entries), "manifest_sha256": digest, "files": entries}


def verify_supervision_masks(
    tok_items: Sequence[tuple[list[int], list[int]]],
    rows: Sequence[dict[str, Any]],
) -> dict[str, int]:
    """Verify prompt positions are strictly masked (-100) and completion positions are supervised."""
    n_checked = 0
    n_prompt_leak = 0
    n_target_masked = 0
    total_supervised = 0
    for (f_ids, labels), row in zip(tok_items, rows):
        n_checked += 1
        n_p = int(row["n_prompt_tokens"])
        if any(x != -100 for x in labels[:n_p]):
            n_prompt_leak += 1
        if any(x == -100 for x in labels[n_p:]) or len(f_ids) <= n_p:
            n_target_masked += 1
        total_supervised += sum(1 for x in labels if x != -100)
    return {
        "n_checked": n_checked,
        "n_prompt_leak": n_prompt_leak,
        "n_target_masked": n_target_masked,
        "total_supervised_tokens": total_supervised,
    }


def run_b3_sft(a: argparse.Namespace) -> int:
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
    assert_inside_t077_work(best_adapter_dir, Path(a.work_root))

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

    train_tok = [build_input_and_labels(tok, r["prompt_text"], r["completion_text"]) for r in train_rows]
    val_tok = [build_input_and_labels(tok, r["prompt_text"], r["completion_text"]) for r in val_rows]
    val_lens = [len(ids) for ids, _ in val_tok]

    train_mask_audit = verify_supervision_masks(train_tok, train_rows)
    val_mask_audit = verify_supervision_masks(val_tok, val_rows)
    if train_mask_audit["n_prompt_leak"] > 0 or train_mask_audit["n_target_masked"] > 0:
        raise RuntimeError(f"train supervision mask violation: {train_mask_audit}")
    if val_mask_audit["n_prompt_leak"] > 0 or val_mask_audit["n_target_masked"] > 0:
        raise RuntimeError(f"val supervision mask violation: {val_mask_audit}")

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
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.to(torch.float32)
            p.requires_grad = True
        else:
            p.requires_grad = False

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    dec_classes = _decoder_layer_classes(model)
    wrap_policy = _make_fsdp_lora_wrap_policy(dec_classes)
    mp = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    )
    model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=wrap_policy,
        mixed_precision=mp,
        device_id=device,
        use_orig_params=True,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    opt = torch.optim.AdamW(
        trainable_params,
        lr=float(a.lr),
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=float(a.weight_decay),
    )

    epochs = int(a.epochs)
    length_key = str(a.step_plan_length_key)
    epoch_plans = [
        build_epoch_step_plan_with_length_key(
            train_rows,
            length_key=length_key,
            world_size=world,
            global_batch_size=int(a.global_batch_size),
            max_tokens_per_micro=int(a.max_tokens_per_micro),
            max_micro_bs=int(a.max_micro_bs),
            seed=int(a.seed),
            epoch=ep,
        )
        for ep in range(epochs)
    ]
    total_opt_steps = sum(len(pl) for pl in epoch_plans)
    warmup_steps = max(1, int(round(total_opt_steps * float(a.warmup_ratio))))
    max_opt_steps = int(a.max_opt_steps)
    is_smoke = max_opt_steps > 0

    val_plan = build_val_micro_plan(
        len(val_tok),
        world_size=world,
        lengths=val_lens,
        max_tokens_per_micro=int(a.max_tokens_per_micro),
        max_micro_bs=int(a.max_micro_bs),
    )

    def _eval_val_loss() -> tuple[float, int]:
        model.eval()
        loss_sum = 0.0
        tok_cnt = 0
        with torch.no_grad():
            for micro in val_plan:
                items = micro[rank]
                tok_batch = [val_tok[idx] for idx, _ in items]
                real_mask = [is_real for _, is_real in items]
                inp, lbl, msk = _collate_padded(
                    tok_batch, pad_id=pad_id, device=device, max_seq_len=int(a.max_seq_len)
                )
                ls, nv = _compute_batch_fp32_ce_sum_and_count(
                    model, inp, lbl, msk, real_mask=real_mask
                )
                loss_sum += float(ls.item())
                tok_cnt += int(nv)
        buf = torch.tensor([loss_sum, float(tok_cnt)], dtype=torch.float64, device=device)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        tot_loss = float(buf[0].item())
        tot_tok = int(buf[1].item())
        model.train()
        return (tot_loss / max(1, tot_tok)), tot_tok

    torch.cuda.reset_peak_memory_stats(device)
    val0, val_toks = (0.0, 0) if is_smoke else _eval_val_loss()

    history: dict[str, Any] = {
        "arm": "B3",
        "is_smoke": is_smoke,
        "max_opt_steps": max_opt_steps,
        "step_plan_length_key": length_key,
        "base_model": str(a.base_model),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "val_supervised_tokens": val_toks,
        "train_mask_audit": train_mask_audit,
        "val_mask_audit": val_mask_audit,
        "world_size": world,
        "lora_r": int(a.lora_r),
        "lora_alpha": int(a.lora_alpha),
        "lora_target_layers": len(target_names),
        "trainable_params_per_rank": trainable_count,
        "lr": float(a.lr),
        "warmup_ratio": float(a.warmup_ratio),
        "warmup_steps": warmup_steps,
        "total_opt_steps": total_opt_steps,
        "per_epoch_steps": [len(pl) for pl in epoch_plans],
        "global_batch_size": int(a.global_batch_size),
        "max_seq_len": int(a.max_seq_len),
        "seed": int(a.seed),
        "val_loss_epoch0": round(val0, 6),
        "epochs": [],
        "smoke_steps": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_adapter_bytes = 0
    global_step = 0
    stop_early = False

    if rank == 0:
        print(
            f"[t077_b3_sft] mode={'SMOKE' if is_smoke else 'FORMAL'} train={len(train_rows)} val={len(val_rows)} "
            f"total_opt_steps={total_opt_steps} warmup={warmup_steps} length_key={length_key} "
            f"per_epoch={[len(p) for p in epoch_plans]} val0={val0:.6f}",
            flush=True,
        )

    for ep in range(epochs):
        if stop_early:
            break
        ep_t0 = time.monotonic()
        ep_loss_sum = 0.0
        ep_tok_cnt = 0
        ep_steps_done = 0
        plan = epoch_plans[ep]
        model.train()

        for step_micros in plan:
            step_t0 = time.monotonic()
            lr_now = compute_cosine_lr(global_step, total_opt_steps, warmup_steps, float(a.lr))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)

            local_toks = 0
            for micro in step_micros:
                for idx in micro[rank]:
                    _, lbl = train_tok[idx]
                    local_toks += sum(1 for x in lbl[1:] if x != -100)
            tok_buf = torch.tensor([float(local_toks)], dtype=torch.float64, device=device)
            dist.all_reduce(tok_buf, op=dist.ReduceOp.SUM)
            step_tot_toks = max(1, int(tok_buf.item()))

            step_loss_sum = 0.0
            for micro in step_micros:
                tok_batch = [train_tok[idx] for idx in micro[rank]]
                inp, lbl, msk = _collate_padded(
                    tok_batch, pad_id=pad_id, device=device, max_seq_len=int(a.max_seq_len)
                )
                ls, _nv = _compute_batch_fp32_ce_sum_and_count(model, inp, lbl, msk)
                scaled = ls * (float(world) / float(step_tot_toks))
                scaled.backward()
                step_loss_sum += float(ls.item())

            grad_norm_t = model.clip_grad_norm_(1.0)
            grad_norm = float(grad_norm_t.item()) if hasattr(grad_norm_t, "item") else float(grad_norm_t)

            lbuf = torch.tensor([step_loss_sum], dtype=torch.float64, device=device)
            dist.all_reduce(lbuf, op=dist.ReduceOp.SUM)
            step_loss = float(lbuf.item()) / float(step_tot_toks)

            global_step += 1
            ep_steps_done += 1
            check_early_step_health(
                opt_step=global_step,
                loss=step_loss,
                grad_norm=grad_norm,
                max_loss=float(a.failfast_max_loss),
                max_grad_norm=float(a.failfast_max_grad_norm),
                check_steps=2,
            )
            if is_smoke and grad_norm <= 0.0:
                raise RuntimeError(f"Smoke abort at step {global_step}: zero grad_norm={grad_norm}")
            opt.step()

            ep_loss_sum += float(lbuf.item())
            ep_tok_cnt += step_tot_toks
            step_s = time.monotonic() - step_t0
            if is_smoke:
                history["smoke_steps"].append(
                    {
                        "step": global_step,
                        "loss": round(step_loss, 6),
                        "grad_norm": round(grad_norm, 6),
                        "lr": lr_now,
                        "supervised_tokens": step_tot_toks,
                        "step_seconds": round(step_s, 2),
                    }
                )
            if rank == 0 and (global_step <= 3 or global_step % 25 == 0 or global_step == total_opt_steps):
                print(
                    f"[t077_b3_sft] ep={ep + 1}/{epochs} step={global_step}/{total_opt_steps} "
                    f"loss={step_loss:.6f} grad_norm={grad_norm:.4f} lr={lr_now:.2e} "
                    f"sup_toks={step_tot_toks} step_s={step_s:.2f}",
                    flush=True,
                )
            if is_smoke and global_step >= max_opt_steps:
                stop_early = True
                break

        ep_train_loss = ep_loss_sum / max(1, ep_tok_cnt)
        if is_smoke:
            best_adapter_bytes = _save_fsdp_lora_adapter(
                model, adapter_dir=best_adapter_dir, rank=rank
            )
            best_epoch = 1
            dist.barrier()
            break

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
            "opt_steps": ep_steps_done,
            "supervised_tokens": ep_tok_cnt,
            "train_loss": round(ep_train_loss, 6),
            "val_loss": round(val_loss, 6),
            "is_best": is_best,
            "epoch_seconds": round(ep_s, 2),
        }
        history["epochs"].append(ep_rec)
        if rank == 0:
            print(
                f"[t077_b3_sft] epoch_done={ep + 1}/{epochs} steps={ep_steps_done} "
                f"sup_toks={ep_tok_cnt} train_loss={ep_train_loss:.6f} "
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
    history["best_val_loss"] = None if is_smoke else round(best_val_loss, 6)
    history["best_adapter_dir"] = str(best_adapter_dir)
    history["best_adapter_bytes"] = int(best_adapter_bytes)
    history["peak_alloc_bytes_max"] = peak_alloc_max
    history["peak_reserved_bytes_max"] = peak_reserved_max
    history["total_seconds"] = round(total_s, 2)
    history["steps_executed"] = global_step

    if rank == 0:
        hist_path = Path(a.history_json)
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(hist_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"status: {'T077_B3_SMOKE_DONE' if is_smoke else 'T077_B3_SFT_DONE'}")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"steps_executed: {global_step}")
        print(f"total_opt_steps_plan: {total_opt_steps}")
        print(f"warmup_steps: {warmup_steps}")
        print(f"best_epoch: {best_epoch}")
        print(f"val_loss_epoch0: {val0:.6f}")
        print(f"best_val_loss: {0.0 if is_smoke else best_val_loss:.6f}")
        print(f"best_adapter_bytes: {best_adapter_bytes}")
        print(f"train_seconds: {total_s:.2f}")
        print(f"peak_alloc_bytes_max: {peak_alloc_max}")
        print(f"peak_reserved_bytes_max: {peak_reserved_max}")
    dist.barrier()
    dist.destroy_process_group()
    return 0


def run_b3_merge(a: argparse.Namespace) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    out_dir = Path(a.merged_dir)
    assert_inside_t077_work(out_dir, Path(a.work_root))
    t0 = time.monotonic()

    base = _load_27b_model(a.base_model, dtype=torch.bfloat16)
    peft_m = PeftModel.from_pretrained(base, str(a.adapter_dir), is_trainable=False)
    merged = peft_m.merge_and_unload()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(a.base_model, local_files_only=True, trust_remote_code=False)
    tok.save_pretrained(str(out_dir))
    merge_s = time.monotonic() - t0
    del merged, peft_m, base

    gate_a = verify_merged_safetensors_static(
        base_dir=Path(a.base_model),
        merged_dir=out_dir,
        adapter_dir=Path(a.adapter_dir),
    )
    adapter_manifest = sha256_dir_manifest(Path(a.adapter_dir))
    merged_manifest = sha256_dir_manifest(out_dir)

    report = {
        "merge_seconds": round(merge_s, 2),
        "gate_a": gate_a,
        "adapter_manifest": adapter_manifest,
        "merged_manifest": merged_manifest,
    }
    if a.out_json:
        p = Path(a.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    ok = bool(gate_a.get("gate_a_pass"))
    rc = 0 if ok else 2
    print(f"status: {'T077_B3_MERGE_PASS' if ok else 'T077_B3_MERGE_FAIL'}")
    print(f"rc: {rc}")
    print("calls: 0")
    print(f"failures: {0 if ok else 1}")
    print(f"merge_seconds: {merge_s:.2f}")
    print(f"gate_a_pass: {ok}")
    print(f"merged_bytes: {merged_manifest['total_bytes']}")
    print(f"adapter_manifest_sha256: {adapter_manifest['manifest_sha256']}")
    print(f"merged_manifest_sha256: {merged_manifest['manifest_sha256']}")
    return rc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-077 B3 27B FSDP LoRA SFT trainer & CPU merger")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--base-model", required=True)
    tr.add_argument("--train-jsonl", required=True)
    tr.add_argument("--val-jsonl", required=True)
    tr.add_argument("--best-adapter-dir", required=True)
    tr.add_argument("--history-json", required=True)
    tr.add_argument("--work-root", default=str(T077_WORK_ROOT))
    tr.add_argument("--step-plan-length-key", default="a7_n_total_tokens")
    tr.add_argument("--max-opt-steps", type=int, default=0)
    tr.add_argument("--epochs", type=int, default=3)
    tr.add_argument("--lr", type=float, default=2e-5)
    tr.add_argument("--weight-decay", type=float, default=0.0)
    tr.add_argument("--warmup-ratio", type=float, default=0.10)
    tr.add_argument("--global-batch-size", type=int, default=32)
    tr.add_argument("--max-tokens-per-micro", type=int, default=9216)
    tr.add_argument("--max-micro-bs", type=int, default=4)
    tr.add_argument("--max-seq-len", type=int, default=14080)
    tr.add_argument("--lora-r", type=int, default=64)
    tr.add_argument("--lora-alpha", type=int, default=128)
    tr.add_argument("--lora-dropout", type=float, default=0.0)
    tr.add_argument("--failfast-max-loss", type=float, default=10.0)
    tr.add_argument("--failfast-max-grad-norm", type=float, default=100.0)
    tr.add_argument("--seed", type=int, default=42)

    mg = sub.add_parser("merge")
    mg.add_argument("--base-model", required=True)
    mg.add_argument("--adapter-dir", required=True)
    mg.add_argument("--merged-dir", required=True)
    mg.add_argument("--work-root", default=str(T077_WORK_ROOT))
    mg.add_argument("--out-json", default="")

    args = ap.parse_args(argv)
    if args.cmd == "train":
        return run_b3_sft(args)
    return run_b3_merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
