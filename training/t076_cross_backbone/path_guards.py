"""Stdlib-only launcher guards. Run with -I -S before exposing any grading package."""
from __future__ import annotations

import os
from pathlib import Path
import sys

LEGACY = "t076_cross_backbone_v1"
SITE = Path("runs", LEGACY, "deps_l2s154", "site")
ENV = Path("envs", "pro5000-fast")
CONDA = Path("/data/users/zhujie/miniconda3") / ENV


def is_legacy(path: Path) -> bool:
    return any(LEGACY in p.parts for p in (path, Path(os.path.abspath(path)), path.resolve()))


def grading_path_errors(base: Path, env: Path, site: Path) -> list[str]:
    """Anchor both spellings at BASE, never at the caller-supplied package roots."""
    def matches(path: Path, relative: Path) -> bool:
        expected = base / relative
        return (
            os.path.abspath(path) == os.path.abspath(expected)
            and path.is_dir()
            and not path.is_symlink()
            and path.resolve() == base.resolve() / relative
            and os.pathsep not in str(path)
        )

    errors = []
    if not (matches(env, ENV) or matches(env, CONDA)):
        errors.append("base_env_dir must be the designated pro5000-fast environment")
    if not matches(site, SITE):
        errors.append("isolated_site_dir must be the designated site under BASE")
    return errors


if __name__ == "__main__":
    base, env, site, run, receipt = map(Path, sys.argv[1:])
    try:
        logs = run / "logs"
        if any(is_legacy(p) for p in (run, logs, run / receipt)) or any(
            is_legacy(p) for p in logs.glob("vllm_*.log") if p.is_symlink()
        ):
            status = "T076_HARD_STOP_LEGACY_RUN_DIR"
        elif grading_path_errors(base, env, site):
            status = "T076_GRADING_PACKAGES_FAILED"
        else:
            raise SystemExit(0)
    except (OSError, RuntimeError, ValueError):
        status = "T076_HARD_STOP_INVALID_PATH"
    print(f"status: {status}", file=sys.stderr)
    raise SystemExit(2)
