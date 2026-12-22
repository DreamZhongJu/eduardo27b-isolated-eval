"""Build code-only T-083 release ZIP kit + .sha256 (zero data, zero logs, zero secrets)."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

CODE_DIRS: tuple[str, ...] = (
    "training/t083_diagnostic",
    "training/t078_state_prompt",
    "training/t070_csbsp_supplement",
    "training/t056_test500",
    "training/cs_bsp_t053",
    "training/cs_bsp_t051",
    "training/cs_bsp_t052",
    "training/headroom_test",
    "training/routeA_reward",
    "training/routeA2_train",
    "training/routeA_train",
    "training/t049_test_sw",
    "training/schema_grounded",
    "training/a_group_pro5000",
    "evaluation/agnes_eval_v3",
)
CODE_SUFFIXES: tuple[str, ...] = (".py", ".jinja")
PROMPT_DIR = "evaluation/official/eduardo/configs/prompts"
PROMPT_SUFFIXES: tuple[str, ...] = (".txt",)
EXTRA_FILES: tuple[str, ...] = (
    "training/t083_diagnostic/run_stage1_inventory_pro5000.sh",
)


def _collect(root: Path) -> list[str]:
    rels: list[str] = []
    for d in CODE_DIRS:
        base = root / d
        if not base.is_dir():
            raise FileNotFoundError(f"Missing code dir: {base}")
        for p in sorted(base.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix not in CODE_SUFFIXES:
                continue
            rels.append(str(p.relative_to(root)).replace("\\", "/"))
    pdir = root / PROMPT_DIR
    if not pdir.is_dir():
        raise FileNotFoundError(f"Missing author prompt dir: {pdir}")
    for p in sorted(pdir.rglob("*")):
        if p.is_file() and p.suffix in PROMPT_SUFFIXES:
            rels.append(str(p.relative_to(root)).replace("\\", "/"))
    for rel in EXTRA_FILES:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"Missing extra file: {root / rel}")
        rels.append(rel)
    return sorted(set(rels))


def main() -> int:
    parser = argparse.ArgumentParser(description="Build T-083 code-only release kit zip", allow_abbrev=False)
    parser.add_argument("--version", default="v1", help="Kit version suffix (e.g. v1)")
    args = parser.parse_args()

    rels = _collect(REPO_ROOT)
    out_zip = HERE / f"t083-diagnostic-kit-{args.version}.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in rels:
            # Normalize ZipInfo timestamps for reproducible SHA-256 across rebuilds
            zi = zipfile.ZipInfo(rel, date_time=(2026, 12, 22, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o755 << 16 if rel.endswith(".sh") else 0o644 << 16
            zf.writestr(zi, (REPO_ROOT / rel).read_bytes())

    digest = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    sha_file = out_zip.with_suffix(".zip.sha256")
    sha_file.write_text(f"{digest}  {out_zip.name}\n", encoding="utf-8")
    print(f"kit_zip: {out_zip.name}")
    print(f"kit_files: {len(rels)}")
    print(f"kit_bytes: {out_zip.stat().st_size}")
    print(f"kit_sha256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
