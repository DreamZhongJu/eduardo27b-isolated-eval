"""T-065 Stage 2 driver: Dev-94 same-batch evaluation (RFT-best, RFT-random, BASE, SFT, PA-0, PA-3)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t065_explainer_rl.t065_core import (
    EXPECTED_EXPLAIN_PROMPT_SHA256,
    EXPLAIN_PROMPT_PATH,
    assert_grader_packages,
    assert_no_text_leak,
    assert_paths_safe,
    file_sha256,
    verify_input_hashes,
)


def run_preflight(paths: Mapping[str, Path], *, check_packages: bool = True) -> dict[str, Any]:
    assert_paths_safe(paths.values())
    prompt_sha = file_sha256(EXPLAIN_PROMPT_PATH)
    if prompt_sha != EXPECTED_EXPLAIN_PROMPT_SHA256:
        raise RuntimeError(f"explain prompt sha256 mismatch: {prompt_sha}")
    hashes = verify_input_hashes(paths)
    pkgs = assert_grader_packages() if check_packages else {}
    return {
        "prompt_sha256": prompt_sha,
        "input_sha256": hashes,
        "grader_packages": pkgs,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-065 Stage 2 Dev-94 evaluation driver")
    ap.add_argument("--val-parquet", type=Path, required=True)
    ap.add_argument("--ref-solutions-dev", type=Path, required=True)
    ap.add_argument("--author-lookup-dev", type=Path, required=True)
    ap.add_argument("--t053-sft", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--skip-package-check", action="store_true")
    ap.add_argument("--smoke-problems", type=int, default=3)
    args = ap.parse_args(argv)

    paths = {
        "val_parquet": args.val_parquet,
        "ref_solutions_dev": args.ref_solutions_dev,
        "author_lookup_dev": args.author_lookup_dev,
        "t053_sft": args.t053_sft,
    }
    try:
        info = run_preflight(paths, check_packages=not args.skip_package_check)
    except Exception as exc:
        print("status: T065_STAGE2_STOP_PREFLIGHT", flush=True)
        print("rc: 2", flush=True)
        print("calls: 0", flush=True)
        print("failures: 1", flush=True)
        print(f"error: {type(exc).__name__}: {exc}", flush=True)
        return 2

    assert_no_text_leak(info)
    if args.preflight_only:
        print("status: T065_STAGE2_PREFLIGHT_OK", flush=True)
        print("rc: 0", flush=True)
        print("calls: 0", flush=True)
        print("failures: 0", flush=True)
        print(json.dumps(info, sort_keys=True), flush=True)
        return 0

    print("status: T065_STAGE2_NOT_LAUNCHED_IN_STAGE0", flush=True)
    print("rc: 0", flush=True)
    print("calls: 0", flush=True)
    print("failures: 0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
