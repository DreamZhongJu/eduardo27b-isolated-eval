"""T-081 Stage 2 8-GPU 27B FSDP fp32-master LoRA SFT trainer & CPU merger for R2-sel / R2-rand.

Inbox #8 Items 1 & 2:
  - ``run_r2_sft`` is a verbatim port of ``training.t077_state_sft.train_b3_27b.run_b3_sft``
    with ONLY four targeted changes + isolated ``--smoke`` mode:
      1. Step-plan length key defaults to ``n_total_tokens`` (using T-077's
         ``build_epoch_step_plan_with_length_key`` directly — no rewritten batch packer).
      2. Optional ``--per-epoch-step-caps`` truncates each of the 3 epochs to ``min(sel, rand)``
         BEFORE computing ``total_opt_steps`` and ``warmup_steps`` (cosine LR over truncated total).
      3. Formal mode disables smoke (``is_smoke=False``); explicit ``--smoke`` runs 2 steps,
         saves 1 adapter into a strictly isolated smoke directory, marks ``smoke_only=True``,
         and is refused by formal merge/evaluation.
      4. Arm name (``R2-sel`` / ``R2-rand``), T-081 work root (``/dev/shm/zhujie_a_group/t081_work``),
         and output paths (LoRA adapters allowed in ``RUN_DIR``; merged weights strictly ``/dev/shm``).
  - Never modifies any T-077 or T-053 files.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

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
from training.t077_state_sft.train_b3_27b import sha256_dir_manifest, verify_supervision_masks
from training.t081_rft_r2.runtime_guards import assert_merged_weight_not_on_data

T081_WORK_ROOT = Path("/dev/shm/zhujie_a_group/t081_work")
SMOKE_MAX_OPT_STEPS = 2


def assert_inside_t081_work(path: Path, work_root: Path = T081_WORK_ROOT) -> None:
    assert_merged_weight_not_on_data(path)
    rp = Path(path).resolve()
    root = work_root.resolve() if work_root.exists() else work_root
    if not str(rp).startswith(str(root)):
        raise ValueError(f"refusing to write {rp}: outside T-081 isolated work root {root}")


def assert_smoke_output_isolated(
    best_adapter_dir: Path,
    history_json: Path,
    step_log_jsonl: Optional[Path] = None,
) -> None:
    """Ensure ``--smoke`` outputs live in an isolated smoke directory and cannot pollute formal outputs."""
    ad_str = str(best_adapter_dir).replace("\\", "/").lower()
    hi_str = str(history_json).replace("\\", "/").lower()
    if "smoke" not in ad_str:
        raise ValueError(
            f"SMOKE_ISOLATION_ERROR: --smoke best_adapter_dir must be in a smoke-isolated path, got {best_adapter_dir}"
        )
    if "smoke" not in hi_str:
        raise ValueError(
            f"SMOKE_ISOLATION_ERROR: --smoke history_json must be in a smoke-isolated path, got {history_json}"
        )
    if step_log_jsonl is not None:
        sl_str = str(step_log_jsonl).replace("\\", "/").lower()
        if "smoke" not in sl_str:
            raise ValueError(
                f"SMOKE_ISOLATION_ERROR: --smoke step_log_jsonl must be in a smoke-isolated path, got {step_log_jsonl}"
            )


def default_step_log_path(history_json: Path) -> Path:
    """Derive the sibling per-step JSONL log path from ``history_json``."""
    name = history_json.name
    if name.endswith("_history.json"):
        return history_json.with_name(name[: -len("_history.json")] + "_steps.jsonl")
    return history_json.with_name(history_json.stem + "_steps.jsonl")


def append_step_log_jsonl(step_log_path: Path, step_rec: Mapping[str, Any]) -> None:
    """Persist one optimizer step record as a single 0600 JSONL line (flushed immediately)."""
    step_log_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(step_log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(step_rec, sort_keys=True) + "\n")
        f.flush()


def adapter_saving_tmp_dir(adapter_dir: Path) -> Path:
    """Exact ``.saving_tmp`` path used by T-053 ``_save_fsdp_lora_adapter``."""
    return adapter_dir.parent / (adapter_dir.name + ".saving_tmp")


def stage2_protected_paths(
    mode: str,
    *,
    run_dir: Path,
    work_root: Path = T081_WORK_ROOT,
) -> list[Path]:
    """Return all pre-existing artifact paths checked before Stage 2 smoke or full starts.

    Note: ``stage2_sft_data/`` is intentionally excluded (shared across smoke/full and rebuilt).
    """
    if mode == "smoke":
        out_dir = run_dir / "stage2_smoke"
        paths: list[Path] = []
        for tag in ("r2_sel", "r2_rand"):
            ad = out_dir / f"{tag}_smoke_adapter"
            hist = out_dir / f"{tag}_smoke_history.json"
            paths.extend(
                [
                    ad,
                    adapter_saving_tmp_dir(ad),
                    hist,
                    default_step_log_path(hist),
                ]
            )
        return paths
    if mode == "full":
        out_dir = run_dir / "stage2_train"
        paths = []
        for tag in ("r2_sel", "r2_rand"):
            ad = out_dir / f"{tag}_best_adapter"
            hist = out_dir / f"{tag}_train_history.json"
            paths.extend(
                [
                    ad,
                    adapter_saving_tmp_dir(ad),
                    hist,
                    default_step_log_path(hist),
                ]
            )
        for tag in ("r2_sel", "r2_rand"):
            paths.append(work_root / f"{tag}_27b_merged")
        return paths
    raise ValueError(f"Unsupported Stage 2 mode: {mode!r} (expected 'smoke' or 'full')")


def find_existing_paths(paths: Sequence[Path]) -> list[Path]:
    """Return all paths that already exist on disk (including broken symlinks)."""
    return [Path(p) for p in paths if Path(p).exists() or Path(p).is_symlink()]


def assert_paths_do_not_exist(paths: Sequence[Path], *, context: str) -> None:
    """Refuse to delete or overwrite any pre-existing artifact path."""
    existing = find_existing_paths(paths)
    if existing:
        joined = ", ".join(str(p) for p in existing)
        raise FileExistsError(
            f"EXISTING_ARTIFACT_REFUSED_OVERWRITE ({context}): refusing to delete or overwrite "
            f"{len(existing)} existing path(s): {joined}"
        )


def assert_not_smoke_adapter(adapter_dir: Path) -> None:
    """Refuse to merge or promote an adapter produced by ``--smoke``."""
    ad_str = str(adapter_dir).replace("\\", "/").lower()
    if "smoke" in ad_str:
        raise ValueError(f"FORMAL_MERGE_REFUSED_SMOKE_ADAPTER: {adapter_dir}")
    marker = Path(adapter_dir) / "SMOKE_ONLY_DO_NOT_USE"
    if marker.exists():
        raise ValueError(f"FORMAL_MERGE_REFUSED_SMOKE_MARKER: {marker}")


def parse_per_epoch_step_caps(raw: str, epochs: int) -> Optional[list[int]]:
    s = str(raw or "").strip()
    if not s:
        return None
    caps = [int(x.strip()) for x in s.split(",") if x.strip()]
    if len(caps) != int(epochs):
        raise ValueError(f"per_epoch_step_caps length {len(caps)} != epochs {epochs}: {caps}")
    if any(c <= 0 for c in caps):
        raise ValueError(f"per_epoch_step_caps must be positive integers, got {caps}")
    return caps


def verify_epoch_plan_no_duplicate_examples(
    epoch_plan: Sequence[Sequence[Sequence[Sequence[int]]]],
) -> dict[str, int]:
    """Assert each example index is used AT MOST ONCE within an epoch plan."""
    seen: set[int] = set()
    n_dups = 0
    total_refs = 0
    for step_micros in epoch_plan:
        for micro in step_micros:
            for rank_indices in micro:
                for idx in rank_indices:
                    total_refs += 1
                    if idx in seen:
                        n_dups += 1
                    else:
                        seen.add(idx)
    if n_dups > 0:
        raise AssertionError(f"Duplicate example usage inside epoch plan: n_dups={n_dups}")
    return {"unique_examples_used": len(seen), "total_refs": total_refs, "n_dups": n_dups}


def plan_paired_three_epoch_steps(
    r2_sel_rows: Sequence[Mapping[str, Any]],
    r2_rand_rows: Sequence[Mapping[str, Any]],
    *,
    length_key: str = "n_total_tokens",
    epochs: int = 3,
    world_size: int = 8,
    global_batch_size: int = 32,
    max_tokens_per_micro: int = 9216,
    max_micro_bs: int = 4,
    warmup_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Build paired 3-epoch plans using T-077's ``build_epoch_step_plan_with_length_key``.

    Each epoch is truncated to ``min(len(sel_plan), len(rand_plan))`` so R2-sel and R2-rand
    execute the exact same number of optimizer steps per epoch and total, with every example
    used at most once per epoch.
    """
    sel_raw_plans = [
        build_epoch_step_plan_with_length_key(
            r2_sel_rows,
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
    rand_raw_plans = [
        build_epoch_step_plan_with_length_key(
            r2_rand_rows,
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
    per_epoch_caps = [min(len(sel_raw_plans[ep]), len(rand_raw_plans[ep])) for ep in range(int(epochs))]
    sel_trunc = [sel_raw_plans[ep][: per_epoch_caps[ep]] for ep in range(int(epochs))]
    rand_trunc = [rand_raw_plans[ep][: per_epoch_caps[ep]] for ep in range(int(epochs))]

    sel_usage = [verify_epoch_plan_no_duplicate_examples(pl) for pl in sel_trunc]
    rand_usage = [verify_epoch_plan_no_duplicate_examples(pl) for pl in rand_trunc]

    total_opt_steps = int(sum(per_epoch_caps))
    warmup_steps = max(1, int(round(total_opt_steps * float(warmup_ratio)))) if total_opt_steps > 0 else 0
    return {
        "length_key": length_key,
        "epochs": int(epochs),
        "world_size": int(world_size),
        "global_batch_size": int(global_batch_size),
        "seed": int(seed),
        "r2_sel_raw_per_epoch_steps": [len(p) for p in sel_raw_plans],
        "r2_rand_raw_per_epoch_steps": [len(p) for p in rand_raw_plans],
        "per_epoch_step_caps": per_epoch_caps,
        "total_opt_steps": total_opt_steps,
        "warmup_steps": warmup_steps,
        "r2_sel_epoch_usage": sel_usage,
        "r2_rand_epoch_usage": rand_usage,
        "r2_sel_plans_truncated": sel_trunc,
        "r2_rand_plans_truncated": rand_trunc,
    }


def run_r2_sft(a: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
        MixedPrecision,
        ShardingStrategy,
    )
    from transformers import AutoTokenizer

    arm = str(a.arm)
    arm_tag = arm.upper().replace("-", "_")
    is_smoke = bool(getattr(a, "smoke", False))
    max_opt_steps = SMOKE_MAX_OPT_STEPS if is_smoke else 0
    best_adapter_dir = Path(a.best_adapter_dir)
    hist_path = Path(a.history_json)
    raw_step_log = str(getattr(a, "step_log_jsonl", "") or "").strip()
    step_log_path = Path(raw_step_log) if raw_step_log else default_step_log_path(hist_path)
    if is_smoke:
        assert_smoke_output_isolated(best_adapter_dir, hist_path, step_log_path)
    assert_paths_do_not_exist(
        [
            best_adapter_dir,
            adapter_saving_tmp_dir(best_adapter_dir),
            hist_path,
            step_log_path,
        ],
        context=f"stage2_train:{arm}:{'smoke' if is_smoke else 'full'}",
    )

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
    step_caps = parse_per_epoch_step_caps(getattr(a, "per_epoch_step_caps", ""), epochs)
    if step_caps is not None:
        epoch_plans = [epoch_plans[ep][: step_caps[ep]] for ep in range(epochs)]
    for pl in epoch_plans:
        verify_epoch_plan_no_duplicate_examples(pl)

    total_opt_steps = sum(len(pl) for pl in epoch_plans)
    warmup_steps = max(1, int(round(total_opt_steps * float(a.warmup_ratio))))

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
        "arm": arm,
        "is_smoke": is_smoke,
        "smoke_only": is_smoke,
        "max_opt_steps": max_opt_steps,
        "per_epoch_step_caps": step_caps,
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
        "step_log_jsonl": str(step_log_path),
        "epochs": [],
        "step_losses": [],
        "smoke_steps": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_adapter_bytes = 0
    global_step = 0
    stop_early = False

    if rank == 0:
        print(
            f"[t081_r2_sft:{arm}] mode={'SMOKE' if is_smoke else 'FORMAL'} train={len(train_rows)} val={len(val_rows)} "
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
            step_rec = {
                "epoch": ep + 1,
                "epoch_step": ep_steps_done,
                "step": global_step,
                "total_opt_steps": total_opt_steps,
                "loss": round(step_loss, 6),
                "grad_norm": round(grad_norm, 6),
                "lr": lr_now,
                "supervised_tokens": step_tot_toks,
                "step_seconds": round(step_s, 2),
            }
            history["step_losses"].append(step_rec)
            if rank == 0:
                append_step_log_jsonl(step_log_path, step_rec)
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
                    f"[t081_r2_sft:{arm}] ep={ep + 1}/{epochs} step={global_step}/{total_opt_steps} "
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
            if rank == 0:
                (best_adapter_dir / "SMOKE_ONLY_DO_NOT_USE").write_text(
                    "smoke_only=true\n", encoding="utf-8"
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
                f"[t081_r2_sft:{arm}] epoch_done={ep + 1}/{epochs} steps={ep_steps_done} "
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
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(hist_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"status: {'T081_' + arm_tag + '_SMOKE_DONE' if is_smoke else 'T081_' + arm_tag + '_SFT_DONE'}")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"steps_executed: {global_step}")
        print(f"step_log_jsonl: {step_log_path}")
        print(f"step_log_rows: {len(history['step_losses'])}")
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


def run_r2_merge(a: argparse.Namespace) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    adapter_dir = Path(a.adapter_dir)
    assert_not_smoke_adapter(adapter_dir)
    out_dir = Path(a.merged_dir)
    assert_inside_t081_work(out_dir, Path(a.work_root))
    assert_paths_do_not_exist([out_dir], context="stage2_merge")
    t0 = time.monotonic()

    base = _load_27b_model(a.base_model, dtype=torch.bfloat16)
    peft_m = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    merged = peft_m.merge_and_unload()
    assert_paths_do_not_exist([out_dir], context="stage2_merge")
    out_dir.mkdir(parents=True, exist_ok=False)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(a.base_model, local_files_only=True, trust_remote_code=False)
    tok.save_pretrained(str(out_dir))
    merge_s = time.monotonic() - t0
    del merged, peft_m, base

    gate_a = verify_merged_safetensors_static(
        base_dir=Path(a.base_model),
        merged_dir=out_dir,
        adapter_dir=adapter_dir,
        expected_missing_mtp=int(getattr(a, "expected_missing_mtp", 0)),
    )
    adapter_manifest = sha256_dir_manifest(adapter_dir)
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
    print(f"status: {'T081_R2_MERGE_PASS' if ok else 'T081_R2_MERGE_FAIL'}")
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
    ap = argparse.ArgumentParser(description="T-081 R2-sel/R2-rand 27B FSDP LoRA SFT trainer & CPU merger")
    sub = ap.add_subparsers(dest="cmd", required=True)

    cc = sub.add_parser(
        "check-clean",
        help="Verify none of the protected Stage 2 outputs exist before starting either arm",
    )
    cc.add_argument("--mode", choices=("smoke", "full"), required=True)
    cc.add_argument("--run-dir", required=True)
    cc.add_argument("--work-root", default=str(T081_WORK_ROOT))

    pl = sub.add_parser("plan", help="Compute paired 3-epoch step caps on CPU")
    pl.add_argument("--r2-sel-train-jsonl", required=True)
    pl.add_argument("--r2-rand-train-jsonl", required=True)
    pl.add_argument("--out-plan-json", required=True)
    pl.add_argument("--length-key", default="n_total_tokens")
    pl.add_argument("--epochs", type=int, default=3)
    pl.add_argument("--world-size", type=int, default=8)
    pl.add_argument("--global-batch-size", type=int, default=32)
    pl.add_argument("--max-tokens-per-micro", type=int, default=9216)
    pl.add_argument("--max-micro-bs", type=int, default=4)
    pl.add_argument("--warmup-ratio", type=float, default=0.10)
    pl.add_argument("--seed", type=int, default=42)

    tr = sub.add_parser("train", help="Run formal 3-epoch or 2-step isolated --smoke 8-GPU FSDP LoRA SFT")
    tr.add_argument("--arm", choices=("R2-sel", "R2-rand"), required=True)
    tr.add_argument("--base-model", required=True)
    tr.add_argument("--train-jsonl", required=True)
    tr.add_argument("--val-jsonl", required=True)
    tr.add_argument("--best-adapter-dir", required=True)
    tr.add_argument("--history-json", required=True)
    tr.add_argument("--step-log-jsonl", default="")
    tr.add_argument("--work-root", default=str(T081_WORK_ROOT))
    tr.add_argument("--step-plan-length-key", default="n_total_tokens")
    tr.add_argument("--per-epoch-step-caps", default="")
    tr.add_argument("--smoke", action="store_true", help="Isolated 2-step smoke test (never promoted to formal)")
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

    mg = sub.add_parser("merge", help="CPU merge formal LoRA adapter onto /dev/shm ONLY")
    mg.add_argument("--base-model", required=True)
    mg.add_argument("--adapter-dir", required=True)
    mg.add_argument("--merged-dir", required=True)
    mg.add_argument("--work-root", default=str(T081_WORK_ROOT))
    mg.add_argument("--expected-missing-mtp", type=int, default=0)
    mg.add_argument("--out-json", default="")

    args = ap.parse_args(argv)
    if args.cmd == "check-clean":
        protected = stage2_protected_paths(
            str(args.mode),
            run_dir=Path(args.run_dir),
            work_root=Path(args.work_root),
        )
        existing = find_existing_paths(protected)
        if existing:
            print("status: T081_STAGE2_EXISTING_ARTIFACTS_BLOCKED")
            print("rc: 2")
            print(f"mode: {args.mode}")
            print(f"existing_count: {len(existing)}")
            for p in existing:
                print(f"existing_path: {p}")
            return 2
        print("status: T081_STAGE2_OUTPUT_PATHS_CLEAN")
        print("rc: 0")
        print(f"mode: {args.mode}")
        print(f"checked_count: {len(protected)}")
        return 0
    if args.cmd == "plan":
        sel_rows = _load_examples(Path(args.r2_sel_train_jsonl))
        rand_rows = _load_examples(Path(args.r2_rand_train_jsonl))
        plan = plan_paired_three_epoch_steps(
            sel_rows,
            rand_rows,
            length_key=str(args.length_key),
            epochs=int(args.epochs),
            world_size=int(args.world_size),
            global_batch_size=int(args.global_batch_size),
            max_tokens_per_micro=int(args.max_tokens_per_micro),
            max_micro_bs=int(args.max_micro_bs),
            warmup_ratio=float(args.warmup_ratio),
            seed=int(args.seed),
        )
        summary = {k: v for k, v in plan.items() if not k.endswith("_plans_truncated")}
        out_p = Path(args.out_plan_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        print("status: STAGE2_PLAN_READY")
        print("rc: 0")
        print("per_epoch_step_caps:", ",".join(str(x) for x in summary["per_epoch_step_caps"]))
        print("total_opt_steps:", summary["total_opt_steps"])
        return 0
    if args.cmd == "train":
        return run_r2_sft(args)
    return run_r2_merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
