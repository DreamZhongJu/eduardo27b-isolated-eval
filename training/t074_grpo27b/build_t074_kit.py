"""Build the code-only T-074 Stage 0/1 release kit zip with size and file count (kit v10)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence
import zipfile

DEFAULT_KIT = "t074-stage0-kit-v10.zip"

FILES = (
    "training/t074_grpo27b/__init__.py",
    "training/t074_grpo27b/config.py",
    "training/t074_grpo27b/gate_sanitize_and_judge.py",
    "training/t074_grpo27b/rejudge_rework1.py",
    "training/t074_grpo27b/run_rejudge_rework1.sh",
    "training/t074_grpo27b/reward_t074.py",
    "training/t074_grpo27b/reward_audit.py",
    "training/t074_grpo27b/agent_loop_t074.py",
    "training/t074_grpo27b/pool_sampler.py",
    "training/t074_grpo27b/stats_bootstrap.py",
    "training/t074_grpo27b/trainer_entry.py",
    "training/t074_grpo27b/preflight_cpu.py",
    "training/t074_grpo27b/smoke_report.py",
    "training/t074_grpo27b/stage1_smoke.py",
    "training/t074_grpo27b/smoke_output.py",
    "training/t074_grpo27b/run_preflight.sh",
    "training/t074_grpo27b/run_stage1_smoke.sh",
    "training/t074_grpo27b/test_t074_grpo27b.py",
    "training/a_group_pro5000/serving_proxy.py",
    "training/routeA_reward/__init__.py",
    "training/routeA_reward/hybrid_grader.py",
    "training/routeA_reward/ladder.py",
    "training/routeA_reward/rasch.py",
    "training/routeA_reward/reward_function.py",
    "training/routeA_reward/simple_reward.py",
)


def _collect(root: Path) -> list[str]:
    rels: list[str] = []
    for rel in FILES:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing kit file: {p}")
        rels.append(rel)
    return sorted(set(rels))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build code-only T-074 release kit zip")
    ap.add_argument("--kit", default=DEFAULT_KIT)
    args = ap.parse_args(argv)

    here = Path(__file__).resolve().parent
    root = here.parents[1]
    rels = _collect(root)
    zp = here / str(args.kit)

    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in rels:
            zf.write(root / rel, rel)

    print(f"kit={zp}")
    print(f"files={len(rels)}")
    print(f"bytes={zp.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
