"""T-090 single-GPU bf16 LoRA student trainer (Meta-Llama-3.1-8B-Instruct).

Features:
  - Explicit hyperparams (epochs, batch_size=8 via grad_accum=8, lora_r=16, lora_alpha=32, lr=1e-4, seed=42).
  - Pre-flight loss-mask purity check on EVERY training dialogue before step 1.
  - Computes pre-training and post-training loss on the student's 200 training dialogues.
  - fp32 master LoRA weights + bf16 frozen base + autocast forward + external fp32 cross-entropy.
  - Writes adapter_manifest.json (zero file hashes; uses exact byte size + IDs + training metadata).
  - Supports --resume and --mode synthetic (for cu04 end-to-end tests without torch/GPU).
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
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_DROPOUT,
    DEFAULT_LORA_R,
    DEFAULT_LR,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_SEED,
    LORA_TARGET_MODULES,
    adapter_name,
    assert_not_forbidden_path,
)
from .data_prep import tokenize_student_example, verify_loss_mask_purity


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _compute_cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if total_steps <= 0:
        return float(base_lr)
    w = max(1, int(warmup_steps))
    if step < w:
        return float(base_lr) * float(step + 1) / float(w)
    if total_steps <= w:
        return float(base_lr)
    prog = min(1.0, max(0.0, float(step - w) / float(max(1, total_steps - w))))
    return float(base_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _load_examples_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rows.append(json.loads(raw))
    return rows


def check_existing_adapter_complete(
    out_dir: Path,
    *,
    expected_name: str,
    expected_half: str,
    expected_epochs: int,
    expected_lora_r: int,
    expected_seed: int,
) -> Optional[Dict[str, Any]]:
    manifest_p = out_dir / "adapter_manifest.json"
    weights_p = out_dir / "adapter_model.safetensors"
    cfg_p = out_dir / "adapter_config.json"
    if not (manifest_p.is_file() and weights_p.is_file() and cfg_p.is_file()):
        return None
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    if (
        m.get("adapter_name") == expected_name
        and m.get("half") == expected_half
        and int(m.get("epochs", -1)) == int(expected_epochs)
        and int(m.get("lora_r", -1)) == int(expected_lora_r)
        and int(m.get("seed", -1)) == int(expected_seed)
        and int(m.get("adapter_bytes", -1)) == weights_p.stat().st_size
        and weights_p.stat().st_size > 0
    ):
        return m
    raise ValueError(
        f"Existing adapter in {out_dir} does not match expected config "
        f"(name={expected_name}, half={expected_half}, epochs={expected_epochs}, r={expected_lora_r}, seed={expected_seed})"
    )


def _source_ids_head_tail(examples: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    sids = sorted({str(e["source_id"]) for e in examples})
    return {
        "count": len(sids),
        "first_3": sids[:3],
        "last_3": sids[-3:],
    }


def _train_synthetic(
    *,
    examples: Sequence[Mapping[str, Any]],
    out_dir: Path,
    name: str,
    half: str,
    epochs: int,
    lr: float,
    lora_r: int,
    lora_alpha: int,
    batch_size: int,
    seed: int,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_done = max(1, (len(examples) * int(epochs)) // max(1, int(batch_size)))
    rng = random.Random(seed + epochs * 100 + (0 if half == "A" else 1))
    pre_loss = 2.1 + rng.random() * 0.2
    # Deterministic decrease with epochs
    post_loss = max(0.05, pre_loss * (0.85 ** min(epochs, 16)))

    weights_p = out_dir / "adapter_model.safetensors"
    payload = f"SYNTH_ADAPTER:{name}:{half}:{epochs}:{lora_r}:{seed}".encode("utf-8")
    weights_p.write_bytes(payload)
    cfg = {
        "r": int(lora_r),
        "lora_alpha": int(lora_alpha),
        "lora_dropout": float(DEFAULT_LORA_DROPOUT),
        "target_modules": list(LORA_TARGET_MODULES),
        "task_type": "CAUSAL_LM",
        "bias": "none",
        "synthetic": True,
    }
    _write_json_atomic(out_dir / "adapter_config.json", cfg)
    manifest = {
        "adapter_name": name,
        "half": half,
        "epochs": int(epochs),
        "lr": float(lr),
        "lora_r": int(lora_r),
        "lora_alpha": int(lora_alpha),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "train_n_dialogues": len(examples),
        "train_source_ids": _source_ids_head_tail(examples),
        "adapter_bytes": weights_p.stat().st_size,
        "save_dtype": "bfloat16",
        "pre_train_loss": round(pre_loss, 6),
        "post_train_loss": round(post_loss, 6),
        "loss_decreased": post_loss < pre_loss,
        "steps_done": steps_done,
        "elapsed_seconds": 0.05,
        "synthetic": True,
        "hash_computed": False,
    }
    _write_json_atomic(out_dir / "adapter_manifest.json", manifest)
    _write_json_atomic(out_dir / "train_metrics.json", manifest)
    return manifest


def _train_live(
    *,
    examples: Sequence[Mapping[str, Any]],
    base_model_dir: Path,
    out_dir: Path,
    name: str,
    half: str,
    epochs: int,
    lr: float,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    batch_size: int,
    max_seq_len: int,
    seed: int,
    save_dtype: str,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert_not_forbidden_path(base_model_dir)
    assert_not_forbidden_path(out_dir)

    t0 = time.monotonic()
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tok = AutoTokenizer.from_pretrained(str(base_model_dir), local_files_only=True, trust_remote_code=False)

    # Tokenize & strictly verify loss-mask purity on EVERY training dialogue BEFORE step 1
    tokenized: List[Dict[str, Any]] = []
    n_truncated = 0
    total_sup = 0
    total_tok = 0
    for ex in examples:
        t = tokenize_student_example(ex, tok, max_seq_len=max_seq_len)
        verify_loss_mask_purity(ex, t, tok)
        if t["truncated"]:
            n_truncated += 1
        total_sup += t["n_supervised"]
        total_tok += t["n_tokens"]
        tokenized.append(t)

    if not tokenized:
        raise ValueError("No valid tokenized student training examples")

    # transformers 5.7.0 uses dtype=torch.bfloat16 (fallback guard not needed on locked 5.7.0)
    model = AutoModelForCausalLM.from_pretrained(
        str(base_model_dir),
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        device_map={"": 0},
    )
    model.config.use_cache = False

    lcfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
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

    device = torch.device("cuda:0")

    def _eval_mean_loss() -> float:
        model.eval()
        loss_sum = 0.0
        tok_sum = 0
        with torch.no_grad():
            for item in tokenized:
                ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
                labs = torch.tensor([item["labels"]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=ids).logits
                shift_logits = logits[:, :-1, :].contiguous().float()
                shift_labels = labs[:, 1:].contiguous()
                active = int((shift_labels != -100).sum().item())
                if active <= 0:
                    continue
                lval = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                loss_sum += float(lval.item())
                tok_sum += active
        return (loss_sum / tok_sum) if tok_sum > 0 else float("nan")

    pre_loss = _eval_mean_loss()
    if not math.isfinite(pre_loss):
        raise RuntimeError(f"Non-finite pre_train_loss={pre_loss} for {name}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.0)

    n_ex = len(tokenized)
    grad_accum = max(1, int(batch_size))
    total_micro = n_ex * int(epochs)
    total_steps = max(1, math.ceil(total_micro / grad_accum))
    warmup_steps = max(1, int(round(total_steps * 0.10)))

    rng = random.Random(seed)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    accum_count = 0
    accum_loss = 0.0
    loss_history: List[Dict[str, Any]] = []

    for ep_idx in range(int(epochs)):
        order = list(range(n_ex))
        rng.shuffle(order)
        for idx in order:
            item = tokenized[idx]
            ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
            labs = torch.tensor([item["labels"]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids).logits
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labs[:, 1:].contiguous()
            active = int((shift_labels != -100).sum().item())
            if active <= 0:
                continue
            # Note: training uses per-dialogue mean loss divided by grad_accum (equal dialogue weight),
            # whereas pre/post _eval_mean_loss reports token-weighted mean loss (sum / tok_sum).
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="mean",
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch={ep_idx+1} step={opt_step+1} for {name}")
            scaled = loss / float(grad_accum)
            scaled.backward()
            accum_loss += float(loss.item())
            accum_count += 1

            if accum_count >= grad_accum:
                cur_lr = _compute_cosine_lr(opt_step, total_steps, warmup_steps, lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                if not math.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite grad_norm at step={opt_step+1} for {name}")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step_loss = accum_loss / float(accum_count)
                opt_step += 1
                if opt_step <= 3 or opt_step % 25 == 0 or opt_step == total_steps:
                    loss_history.append({"step": opt_step, "epoch": ep_idx + 1, "loss": round(step_loss, 6), "lr": cur_lr, "grad_norm": round(grad_norm, 4)})
                accum_loss = 0.0
                accum_count = 0

    if accum_count > 0:
        cur_lr = _compute_cosine_lr(opt_step, total_steps, warmup_steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite final grad_norm at step={opt_step+1} for {name}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1
        loss_history.append({"step": opt_step, "epoch": int(epochs), "loss": round(accum_loss / float(accum_count), 6), "lr": cur_lr, "grad_norm": round(grad_norm, 4)})

    post_loss = _eval_mean_loss()
    if not math.isfinite(post_loss):
        raise RuntimeError(f"Non-finite post_train_loss={post_loss} for {name}")

    # Atomic save adapter in requested dtype (default bfloat16 -> ~80 MiB per r=16 adapter)
    tmp_dir = out_dir.parent / f".{out_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    target_dtype = torch.bfloat16 if save_dtype == "bfloat16" else torch.float32
    lora_sd = {
        k: v.detach().to(device="cpu", dtype=target_dtype)
        for k, v in model.state_dict().items()
        if "lora_" in k
    }
    if not lora_sd:
        raise RuntimeError("Saved LoRA state_dict was empty!")
    model.save_pretrained(str(tmp_dir), state_dict=lora_sd, safe_serialization=True)
    af = tmp_dir / "adapter_model.safetensors"
    if not af.is_file() or af.stat().st_size < 1024:
        raise RuntimeError(f"Saved adapter missing or too small: {af}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(tmp_dir, out_dir)
    elapsed = time.monotonic() - t0
    peak_mib = int(torch.cuda.max_memory_allocated() / (1024 ** 2))

    manifest = {
        "adapter_name": name,
        "half": half,
        "epochs": int(epochs),
        "lr": float(lr),
        "lora_r": int(lora_r),
        "lora_alpha": int(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "batch_size": int(batch_size),
        "max_seq_len": int(max_seq_len),
        "seed": int(seed),
        "train_n_dialogues": n_ex,
        "train_source_ids": _source_ids_head_tail(examples),
        "n_trainable_params": n_trainable,
        "n_total_tokens_per_epoch": total_tok,
        "n_supervised_tokens_per_epoch": total_sup,
        "n_truncated_dialogues": n_truncated,
        "adapter_bytes": (out_dir / "adapter_model.safetensors").stat().st_size,
        "save_dtype": save_dtype,
        "pre_train_loss": round(pre_loss, 6),
        "post_train_loss": round(post_loss, 6),
        "loss_decreased": post_loss < pre_loss,
        "steps_done": opt_step,
        "peak_gpu_mib": peak_mib,
        "elapsed_seconds": round(elapsed, 2),
        "loss_history": loss_history,
        "synthetic": False,
        "hash_computed": False,
    }
    _write_json_atomic(out_dir / "adapter_manifest.json", manifest)
    _write_json_atomic(out_dir / "train_metrics.json", manifest)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-090 single-GPU bf16 LoRA student trainer")
    ap.add_argument("--mode", choices=("live", "synthetic"), default="live")
    ap.add_argument("--examples-jsonl", required=True)
    ap.add_argument("--base-model-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--half", choices=("A", "B"), required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    ap.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    ap.add_argument("--lora-dropout", type=float, default=DEFAULT_LORA_DROPOUT)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--save-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    ex_p = Path(args.examples_jsonl)
    out_dir = Path(args.out_dir)
    assert_not_forbidden_path(ex_p)
    assert_not_forbidden_path(out_dir)
    name = adapter_name(args.epochs, args.half)

    if args.resume:
        existing = check_existing_adapter_complete(
            out_dir,
            expected_name=name,
            expected_half=args.half,
            expected_epochs=args.epochs,
            expected_lora_r=args.lora_r,
            expected_seed=args.seed,
        )
        if existing is not None:
            print(f"status: T090_TRAIN_RESUMED_SKIP")
            print(f"adapter_name: {name}")
            print(f"rc: 0")
            print(f"pre_train_loss: {existing.get('pre_train_loss')}")
            print(f"post_train_loss: {existing.get('post_train_loss')}")
            return 0

    examples = _load_examples_jsonl(ex_p)
    if args.mode == "synthetic":
        manifest = _train_synthetic(
            examples=examples,
            out_dir=out_dir,
            name=name,
            half=args.half,
            epochs=args.epochs,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    else:
        if not args.base_model_dir:
            raise ValueError("--base-model-dir is required in live mode")
        manifest = _train_live(
            examples=examples,
            base_model_dir=Path(args.base_model_dir),
            out_dir=out_dir,
            name=name,
            half=args.half,
            epochs=args.epochs,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            seed=args.seed,
            save_dtype=args.save_dtype,
        )

    print("status: T090_TRAIN_DONE")
    print("rc: 0")
    print(f"adapter_name: {manifest['adapter_name']}")
    print(f"steps_done: {manifest['steps_done']}")
    print(f"pre_train_loss: {manifest['pre_train_loss']}")
    print(f"post_train_loss: {manifest['post_train_loss']}")
    print(f"loss_decreased: {manifest['loss_decreased']}")
    print(f"adapter_bytes: {manifest['adapter_bytes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
