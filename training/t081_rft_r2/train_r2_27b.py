"""T-081 Stage 2: Paired LoRA continuation training for R2-sel and R2-rand from A7 merged weights.

Design locks (T-081 v2):
  - Both arms start from verified A7 merged weights (re-merged on CPU into /dev/shm if needed).
  - Identical LoRA hyperparameters as T-053 (r=64, alpha=128, dropout=0.0, lr=2e-5, bf16, seed=42).
  - Identical optimizer step budget across R2-sel and R2-rand (``--max-opt-steps`` aligned).
  - Each arm selects best epoch strictly on its own validation split (never Dev-100 / Dev-500).
  - Storage quota protection: persist ONLY LoRA adapters (~1.2 GiB/arm) on ``/data``; merge into
    ``/dev/shm`` right before Stage 3 evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t081_rft_r2.config import T081_LORA_SFT_HYPERPARAMS


def compute_shared_opt_steps(
    *,
    n_train_examples_sel: int,
    n_train_examples_rand: int,
    global_batch_size: int = 32,
    epochs: int = 3,
) -> dict[str, int]:
    """Compute matched optimizer step count for both arms (min of both arms across epochs)."""
    gbs = max(1, int(global_batch_size))
    steps_per_ep_sel = max(1, (int(n_train_examples_sel) + gbs - 1) // gbs)
    steps_per_ep_rand = max(1, (int(n_train_examples_rand) + gbs - 1) // gbs)
    shared_per_ep = min(steps_per_ep_sel, steps_per_ep_rand)
    return {
        "steps_per_epoch_sel": steps_per_ep_sel,
        "steps_per_epoch_rand": steps_per_ep_rand,
        "shared_steps_per_epoch": shared_per_ep,
        "shared_total_opt_steps": shared_per_ep * int(epochs),
    }


def build_train_command_args(
    *,
    arm_id: str,
    a7_merged_dir: str,
    train_jsonl: str,
    val_jsonl: str,
    best_adapter_dir: str,
    history_json: str,
    work_root: str,
    max_opt_steps: int,
) -> list[str]:
    """Build deterministic CLI args delegating to read-only ``training.t077_state_sft.train_b3_27b``."""
    if arm_id not in ("R2-sel", "R2-rand"):
        raise ValueError(f"invalid training arm_id={arm_id!r}")
    hp = T081_LORA_SFT_HYPERPARAMS
    return [
        "train",
        "--base-model",
        str(a7_merged_dir),
        "--train-jsonl",
        str(train_jsonl),
        "--val-jsonl",
        str(val_jsonl),
        "--best-adapter-dir",
        str(best_adapter_dir),
        "--history-json",
        str(history_json),
        "--work-root",
        str(work_root),
        "--max-opt-steps",
        str(int(max_opt_steps)),
        "--epochs",
        str(hp["epochs"]),
        "--lr",
        str(hp["lr"]),
        "--warmup-ratio",
        str(hp["warmup_ratio"]),
        "--global-batch-size",
        str(hp["global_batch_size"]),
        "--max-tokens-per-micro",
        str(hp["max_tokens_per_micro"]),
        "--max-micro-bs",
        str(hp["max_micro_bs"]),
        "--max-seq-len",
        str(hp["max_seq_len"]),
        "--lora-r",
        str(hp["lora_r"]),
        "--lora-alpha",
        str(hp["lora_alpha"]),
        "--seed",
        str(hp["seed"]),
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-081 Stage 2 paired R2-sel / R2-rand LoRA training plan")
    ap.add_argument("--arm", choices=("R2-sel", "R2-rand"), required=True)
    ap.add_argument("--a7-merged-dir", required=True)
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--best-adapter-dir", required=True)
    ap.add_argument("--history-json", required=True)
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--max-opt-steps", type=int, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    cli = build_train_command_args(
        arm_id=args.arm,
        a7_merged_dir=args.a7_merged_dir,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        best_adapter_dir=args.best_adapter_dir,
        history_json=args.history_json,
        work_root=args.work_root,
        max_opt_steps=args.max_opt_steps,
    )
    if args.dry_run:
        print(json.dumps({"arm": args.arm, "delegate": "training.t077_state_sft.train_b3_27b", "args": cli}, indent=2))
        return 0

    from training.t077_state_sft.train_b3_27b import main as delegate_main

    return int(delegate_main(cli))


if __name__ == "__main__":
    raise SystemExit(main())
