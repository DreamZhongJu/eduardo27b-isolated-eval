"""Build standalone code-only kit zip for T-074 Inbox #9 & #11 cross-homework validation.

Bundles:
  - ``training/t074_cross_hw_eval/{__init__,cross_hw_eval,test_cross_hw_eval}.py``
  - Verbatim unmodified T-081 ``training/t081_rft_r2/filter_and_select.py``
    (SHA-256 verified against T-081 Stage 1 report: 88586a91...) and its minimal
    transitive Python module dependencies from the read-only T-081 worktree, so
    Pro 5000 never reads ``t081_work`` and calls T-081's original function directly.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Optional, Sequence
import zipfile

DEFAULT_KIT = "t074-cross-hw-eval-kit-v1.zip"
DEFAULT_T081_WORKTREE = Path(
    "/home/m20265227048/项目/数学迁移/代码与工作树/t081-rft-r2-20261220"
)
EXPECTED_FILTER_AND_SELECT_SHA256 = (
    "88586a91fc83b81094b9ada15e75ff6110ee4999bb6b800f2ab02dd65eee72ba"
)

OWN_FILES: tuple[str, ...] = (
    "training/t074_cross_hw_eval/__init__.py",
    "training/t074_cross_hw_eval/cross_hw_eval.py",
    "training/t074_cross_hw_eval/test_cross_hw_eval.py",
)

T081_VERBATIM_DEPS: tuple[str, ...] = (
    "training/cs_bsp_t051/__init__.py",
    "training/cs_bsp_t051/prompts_and_protocol.py",
    "training/cs_bsp_t053/__init__.py",
    "training/cs_bsp_t053/inventory_cli.py",
    "training/cs_bsp_t053/lossless_state_tail.py",
    "training/cs_bsp_t053/pairs_inventory.py",
    "training/headroom_test/__init__.py",
    "training/headroom_test/prompts.py",
    "training/schema_grounded/__init__.py",
    "training/schema_grounded/schema_prompts.py",
    "training/t049_test_sw/__init__.py",
    "training/t049_test_sw/prompts_t049.py",
    "training/t070_csbsp_supplement/__init__.py",
    "training/t070_csbsp_supplement/provenance.py",
    "training/t081_rft_r2/__init__.py",
    "training/t081_rft_r2/anti_copy.py",
    "training/t081_rft_r2/filter_and_select.py",
    "training/t081_rft_r2/leakage_rules.py",
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build T-074 cross-homework eval kit zip")
    ap.add_argument("--kit", default=DEFAULT_KIT)
    ap.add_argument("--t081-worktree", type=Path, default=DEFAULT_T081_WORKTREE)
    args = ap.parse_args(argv)

    here = Path(__file__).resolve().parent
    own_root = here.parents[1]
    t81_root = Path(args.t081_worktree)

    fs_path = t81_root / "training/t081_rft_r2/filter_and_select.py"
    if not fs_path.is_file():
        raise FileNotFoundError(f"Missing T-081 filter_and_select.py: {fs_path}")
    fs_sha = hashlib.sha256(fs_path.read_bytes()).hexdigest()
    if fs_sha != EXPECTED_FILTER_AND_SELECT_SHA256:
        raise ValueError(
            f"T-081 filter_and_select.py sha256 mismatch: {fs_sha} != {EXPECTED_FILTER_AND_SELECT_SHA256}"
        )

    entries: list[tuple[Path, str]] = []
    for rel in OWN_FILES:
        p = own_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing own file: {p}")
        entries.append((p, rel))
    for rel in T081_VERBATIM_DEPS:
        p = t81_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing T-081 dep: {p}")
        entries.append((p, rel))
    entries.sort(key=lambda x: x[1])

    zp = here / str(args.kit)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in entries:
            zf.write(src, arc)

    digest = hashlib.sha256(zp.read_bytes()).hexdigest()
    (here / f"{args.kit}.sha256").write_text(f"{digest}  {args.kit}\n", encoding="utf-8")
    print(f"kit={zp}")
    print(f"files={len(entries)}")
    print(f"bytes={zp.stat().st_size}")
    print(f"sha256={digest}")
    print(f"t081_filter_and_select_sha256={fs_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
