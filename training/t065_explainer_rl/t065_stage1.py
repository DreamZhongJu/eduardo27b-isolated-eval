"""T-065 Stage 1 driver: preflight, 3-problem smoke, RFT sampling, reward, two LoRAs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t065_explainer_rl.t065_core import (
    EXPECTED_EXPLAIN_PROMPT_SHA256,
    EXPLAIN_PROMPT_PATH,
    T065_HYPERPARAMS,
    assert_grader_packages,
    assert_no_text_leak,
    assert_paths_safe,
    file_sha256,
    load_explain_prompt,
    verify_input_hashes,
)


def run_preflight(paths: Mapping[str, Path], *, check_packages: bool = True) -> dict[str, Any]:
    assert_paths_safe(paths.values())
    prompt_text = load_explain_prompt(EXPLAIN_PROMPT_PATH)
    prompt_sha = file_sha256(EXPLAIN_PROMPT_PATH)
    if prompt_sha != EXPECTED_EXPLAIN_PROMPT_SHA256:
        raise RuntimeError(f"explain prompt sha256 mismatch: {prompt_sha}")
    hashes = verify_input_hashes(paths)
    pkgs = assert_grader_packages() if check_packages else {}
    return {
        "prompt_len": len(prompt_text),
        "prompt_sha256": prompt_sha,
        "input_sha256": hashes,
        "grader_packages": pkgs,
        "hyperparams": {
            "lora_r": T065_HYPERPARAMS["lora_r"],
            "lora_alpha": T065_HYPERPARAMS["lora_alpha"],
            "lr": T065_HYPERPARAMS["lr"],
            "epochs": T065_HYPERPARAMS["epochs"],
            "student_k": T065_HYPERPARAMS["student_k"],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-065 Stage 1 RFT driver")
    ap.add_argument("--train-parquet", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, required=True)
    ap.add_argument("--t041-matched", type=Path, required=True)
    ap.add_argument("--dev500-ids", type=Path, required=True)
    ap.add_argument("--t061-spines", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--skip-package-check", action="store_true")
    ap.add_argument("--smoke-problems", type=int, default=3)
    args = ap.parse_args(argv)

    paths = {
        "train_parquet": args.train_parquet,
        "val_parquet": args.val_parquet,
        "t041_matched": args.t041_matched,
        "dev500_ids": args.dev500_ids,
        "t061_spines": args.t061_spines,
    }
    try:
        info = run_preflight(paths, check_packages=not args.skip_package_check)
    except Exception as exc:
        print("status: T065_STAGE1_STOP_PREFLIGHT", flush=True)
        print("rc: 2", flush=True)
        print("calls: 0", flush=True)
        print("failures: 1", flush=True)
        print(f"error: {type(exc).__name__}: {exc}", flush=True)
        return 2

    assert_no_text_leak(info)
    if args.preflight_only:
        print("status: T065_STAGE1_PREFLIGHT_OK", flush=True)
        print("rc: 0", flush=True)
        print("calls: 0", flush=True)
        print("failures: 0", flush=True)
        print(json.dumps(info, sort_keys=True), flush=True)
        return 0

    print("status: T065_STAGE1_NOT_LAUNCHED_IN_STAGE0", flush=True)
    print("rc: 0", flush=True)
    print("calls: 0", flush=True)
    print("failures: 0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
