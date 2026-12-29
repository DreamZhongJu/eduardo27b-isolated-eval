"""T-090 single-GPU bf16 LoRA student trainer (Meta-Llama-3.1-8B-Instruct).

Round 1 rework (Audit T-090_阶段0.md Items 5, 6, 9):
  - Explicit hyperparams locked per Section 2 (r=16, alpha=32, dropout=0.0, lr=1e-4, batch_size=8,
    max_seq_len=4096, save_dtype=bfloat16, seed=42, warmup 10% + cosine, grad clip 1.0, AdamW wd=0).
  - Pre-flight tokenization + loss-mask purity check on EVERY dialogue with allow_truncation=False!
  - Full manifest binding (Item 9, NO file hashes): stores COMPLETE sorted ``source_ids`` list and
    ALL training hyperparams; ``--resume`` rejects ANY mismatch before touching GPU!
  - Training uses per-dialogue mean loss divided by grad_accum (equal dialogue weight);
    pre/post evaluation loss reports token-weighted mean loss (sum / tok_sum).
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


def _sorted_source_ids(examples: Sequence[Mapping[str, Any]]) -> List[str]:
    return sorted({str(e["source_id"]) for e in examples})


def _manifest_binding_fields(
    *,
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
    examples: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    sids = _sorted_source_ids(examples)
    return {
        "adapter_name": str(name),
        "half": str(half),
        "epochs": int(epochs),
        "lr": float(lr),
        "lora_r": int(lora_r),
        "lora_alpha": int(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "batch_size": int(batch_size),
        "max_seq_len": int(max_seq_len),
        "seed": int(seed),
        "save_dtype": str(save_dtype),
        "target_modules": list(LORA_TARGET_MODULES),
        "train_n_dialogues": len(examples),
        "source_ids": sids,
    }


def verify_manifest_matches_binding(
    manifest: Mapping[str, Any],
    *,
    expected_name: str,
    expected_half: str,
    expected_epochs: int,
    expected_lora_r: int,
    expected_seed: int,
    expected_lr: Optional[float] = None,
    expected_lora_alpha: Optional[int] = None,
    expected_lora_dropout: Optional[float] = None,
    expected_batch_size: Optional[int] = None,
    expected_max_seq_len: Optional[int] = None,
    expected_save_dtype: Optional[str] = None,
    expected_source_ids: Optional[Sequence[str]] = None,
    expected_n_dialogues: Optional[int] = None,
    weights_path: Optional[Path] = None,
) -> None:
    """Strict field-by-field binding check (NO file hashes!). Raises ValueError on ANY mismatch."""
    mismatches: List[str] = []

    def _cmp(field: str, got: Any, exp: Any) -> None:
        if got != exp:
            mismatches.append(f"{field}: got={got!r} != expected={exp!r}")

    _cmp("adapter_name", manifest.get("adapter_name"), str(expected_name))
    _cmp("half", manifest.get("half"), str(expected_half))
    _cmp("epochs", int(manifest.get("epochs", -1)), int(expected_epochs))
    _cmp("lora_r", int(manifest.get("lora_r", -1)), int(expected_lora_r))
    _cmp("seed", int(manifest.get("seed", -1)), int(expected_seed))

    if expected_lr is not None:
        got_lr = manifest.get("lr")
        if got_lr is None or abs(float(got_lr) - float(expected_lr)) > 1e-12:
            mismatches.append(f"lr: got={got_lr!r} != expected={expected_lr!r}")
    if expected_lora_alpha is not None:
        _cmp("lora_alpha", int(manifest.get("lora_alpha", -1)), int(expected_lora_alpha))
    if expected_lora_dropout is not None:
        got_do = manifest.get("lora_dropout")
        if got_do is None or abs(float(got_do) - float(expected_lora_dropout)) > 1e-12:
            mismatches.append(f"lora_dropout: got={got_do!r} != expected={expected_lora_dropout!r}")
    if expected_batch_size is not None:
        _cmp("batch_size", int(manifest.get("batch_size", -1)), int(expected_batch_size))
    if expected_max_seq_len is not None:
        _cmp("max_seq_len", int(manifest.get("max_seq_len", -1)), int(expected_max_seq_len))
    if expected_save_dtype is not None:
        _cmp("save_dtype", manifest.get("save_dtype"), str(expected_save_dtype))
    if expected_n_dialogues is not None:
        _cmp("train_n_dialogues", int(manifest.get("train_n_dialogues", -1)), int(expected_n_dialogues))
    if expected_source_ids is not None:
        got_sids = manifest.get("source_ids")
        exp_sids = sorted(str(x) for x in expected_source_ids)
        if not isinstance(got_sids, list) or sorted(str(x) for x in got_sids) != exp_sids:
            mismatches.append(
                f"source_ids: got_len={len(got_sids) if isinstance(got_sids, list) else 'missing'} vs exp_len={len(exp_sids)}"
            )
    if weights_path is not None:
        actual_bytes = weights_path.stat().st_size if weights_path.is_file() else 0
        if actual_bytes <= 0 or int(manifest.get("adapter_bytes", -1)) != actual_bytes:
            mismatches.append(
                f"adapter_bytes: manifest={manifest.get('adapter_bytes')} != actual={actual_bytes}"
            )
    if mismatches:
        raise ValueError("Adapter manifest binding mismatch: " + "; ".join(mismatches))


def check_existing_adapter_complete(
    out_dir: Path,
    *,
    expected_name: str,
    expected_half: str,
    expected_epochs: int,
    expected_lora_r: int,
    expected_seed: int,
    expected_lr: Optional[float] = None,
    expected_lora_alpha: Optional[int] = None,
    expected_lora_dropout: Optional[float] = None,
    expected_batch_size: Optional[int] = None,
    expected_max_seq_len: Optional[int] = None,
    expected_save_dtype: Optional[str] = None,
    expected_source_ids: Optional[Sequence[str]] = None,
    expected_n_dialogues: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    manifest_p = out_dir / "adapter_manifest.json"
    weights_p = out_dir / "adapter_model.safetensors"
    cfg_p = out_dir / "adapter_config.json"
    if not (manifest_p.is_file() and weights_p.is_file() and cfg_p.is_file()):
        return None
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    verify_manifest_matches_binding(
        m,
        expected_name=expected_name,
        expected_half=expected_half,
        expected_epochs=expected_epochs,
        expected_lora_r=expected_lora_r,
        expected_seed=expected_seed,
        expected_lr=expected_lr,
        expected_lora_alpha=expected_lora_alpha,
        expected_lora_dropout=expected_lora_dropout,
        expected_batch_size=expected_batch_size,
        expected_max_seq_len=expected_max_seq_len,
        expected_save_dtype=expected_save_dtype,
        expected_source_ids=expected_source_ids,
        expected_n_dialogues=expected_n_dialogues,
        weights_path=weights_p,
    )
    return m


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
    lora_dropout: float,
    batch_size: int,
    max_seq_len: int,
    seed: int,
    save_dtype: str,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_done = max(1, (len(examples) * int(epochs)) // max(1, int(batch_size)))
    rng = random.Random(seed + epochs * 100 + (0 if half == "A" else 1))
    pre_loss = 2.1 + rng.random() * 0.2
    post_loss = max(0.05, pre_loss * (0.85 ** min(epochs, 16)))

    weights_p = out_dir / "adapter_model.safetensors"
    payload = f"SYNTH_ADAPTER:{name}:{half}:{epochs}:{lora_r}:{seed}".encode("utf-8")
    weights_p.write_bytes(payload)
    cfg = {
        "r": int(lora_r),
        "lora_alpha": int(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "target_modules": list(LORA_TARGET_MODULES),
        "task_type": "CAUSAL_LM",
        "bias": "none",
        "synthetic": True,
    }
    _write_json_atomic(out_dir / "adapter_config.json", cfg)
    manifest = _manifest_binding_fields(
        name=name,
        half=half,
        epochs=epochs,
        lr=lr,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        seed=seed,
        save_dtype=save_dtype,
        examples=examples,
    )
    manifest.update(
        {
            "adapter_bytes": weights_p.stat().st_size,
            "pre_train_loss": round(pre_loss, 6),
            "post_train_loss": round(post_loss, 6),
            "loss_decreased": post_loss < pre_loss,
            "steps_done": steps_done,
            "elapsed_seconds": 0.05,
            "synthetic": True,
            "hash_computed": False,
        }
    )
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

    # Item 5: allow_truncation=False -> ANY > max_seq_len or zero-loss dialogue hard-stops BEFORE step 1
    tokenized: List[Dict[str, Any]] = []
    total_sup = 0
    total_tok = 0
    for ex in examples:
        t = tokenize_student_example(ex, tok, max_seq_len=max_seq_len, allow_truncation=False)
        verify_loss_mask_purity(ex, t, tok)
        total_sup += t["n_supervised"]
        total_tok += t["n_tokens"]
        tokenized.append(t)

    if not tokenized:
        raise ValueError("No valid tokenized student training examples")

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
        """Token-weighted mean NLL (sum / tok_sum) over all supervised student reply tokens."""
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
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="mean",
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch={ep_idx+1} step={opt_step+1} for {name}")
            (loss / float(grad_accum)).backward()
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
                opt_step += 1
                if opt_step <= 3 or opt_step % 25 == 0 or opt_step == total_steps:
                    loss_history.append(
                        {"step": opt_step, "epoch": ep_idx + 1, "loss": round(accum_loss / float(accum_count), 6), "lr": cur_lr, "grad_norm": round(grad_norm, 4)}
                    )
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
        loss_history.append(
            {"step": opt_step, "epoch": int(epochs), "loss": round(accum_loss / float(accum_count), 6), "lr": cur_lr, "grad_norm": round(grad_norm, 4)}
        )

    post_loss = _eval_mean_loss()
    if not math.isfinite(post_loss):
        raise RuntimeError(f"Non-finite post_train_loss={post_loss} for {name}")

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

    manifest = _manifest_binding_fields(
        name=name,
        half=half,
        epochs=epochs,
        lr=lr,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        seed=seed,
        save_dtype=save_dtype,
        examples=examples,
    )
    manifest.update(
        {
            "n_trainable_params": n_trainable,
            "n_total_tokens_per_epoch": total_tok,
            "n_supervised_tokens_per_epoch": total_sup,
            "n_truncated_dialogues": 0,
            "adapter_bytes": (out_dir / "adapter_model.safetensors").stat().st_size,
            "pre_train_loss": round(pre_loss, 6),
            "post_train_loss": round(post_loss, 6),
            "loss_decreased": post_loss < pre_loss,
            "loss_reduction_note": "train=per-dialogue mean / grad_accum; pre/post eval=token-weighted mean (sum/tok_sum)",
            "steps_done": opt_step,
            "peak_gpu_mib": peak_mib,
            "elapsed_seconds": round(elapsed, 2),
            "loss_history": loss_history,
            "synthetic": False,
            "hash_computed": False,
        }
    )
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
    examples = _load_examples_jsonl(ex_p)
    exp_sids = _sorted_source_ids(examples)

    if args.resume:
        existing = check_existing_adapter_complete(
            out_dir,
            expected_name=name,
            expected_half=args.half,
            expected_epochs=args.epochs,
            expected_lora_r=args.lora_r,
            expected_seed=args.seed,
            expected_lr=args.lr,
            expected_lora_alpha=args.lora_alpha,
            expected_lora_dropout=args.lora_dropout,
            expected_batch_size=args.batch_size,
            expected_max_seq_len=args.max_seq_len,
            expected_save_dtype=args.save_dtype,
            expected_source_ids=exp_sids,
            expected_n_dialogues=len(examples),
        )
        if existing is not None:
            print("status: T090_TRAIN_RESUMED_SKIP")
            print(f"adapter_name: {name}")
            print("rc: 0")
            print(f"pre_train_loss: {existing.get('pre_train_loss')}")
            print(f"post_train_loss: {existing.get('post_train_loss')}")
            return 0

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
            lora_dropout=args.lora_dropout,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            seed=args.seed,
            save_dtype=args.save_dtype,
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
