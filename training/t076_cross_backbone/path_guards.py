"""Stdlib-only launcher guards. Run with -I -S before exposing any grading package."""
from __future__ import annotations

from contextlib import contextmanager
import os
import secrets
from pathlib import Path
import sys

LEGACY = "t076_cross_backbone_v1"
SITE = Path("runs", LEGACY, "deps_l2s154", "site")
ENV = Path("envs", "pro5000-fast")
CONDA = Path("/data/users/zhujie/miniconda3") / ENV


def is_legacy(path: Path) -> bool:
    return any(LEGACY in p.parts for p in (path, Path(os.path.abspath(path)), path.resolve()))


RUN_ROOT = Path("runs", "t076_cross_backbone_v9")


def output_error(base: Path, run: Path) -> str:
    """Validate directories and existing output names, including obsolete fixed .tmp names."""
    try:
        if is_legacy(run):
            return "T076_HARD_STOP_LEGACY_RUN_DIR"
        root = base.absolute() / RUN_ROOT
        path = run.absolute()
        if ".." in path.parts or ".." in root.parts or (path != root and root not in path.parents):
            return "T076_HARD_STOP_INVALID_PATH"
        if path.resolve() != path or any(p.is_symlink() for p in (path, *path.parents)):
            return "T076_HARD_STOP_INVALID_PATH"
        for directory in (path, path / "logs", path / "transcripts", path / "tmp"):
            if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
                return "T076_HARD_STOP_INVALID_PATH"
            if directory.exists():
                for entry in directory.iterdir():
                    if entry.is_symlink():
                        return "T076_HARD_STOP_LEGACY_RUN_DIR" if is_legacy(entry) else "T076_HARD_STOP_INVALID_PATH"
    except (OSError, RuntimeError, ValueError):
        return "T076_HARD_STOP_INVALID_PATH"
    return ""


@contextmanager
def atomic_text(path: Path):
    """Pin the parent and never open a pre-existing temporary file or output for truncation."""
    if path.is_symlink() or path.parent.resolve() != path.parent.absolute():
        raise ValueError("unsafe output path")
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    tmp = f".{path.name}.{secrets.token_hex(16)}.tmp"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                yield f
                f.flush()
                os.fsync(f.fileno())
            if path.is_symlink():
                raise ValueError("unsafe output path")
            os.replace(tmp, path.name, src_dir_fd=directory, dst_dir_fd=directory)
            os.fsync(directory)
        finally:
            try:
                os.unlink(tmp, dir_fd=directory)
            except FileNotFoundError:
                pass
    finally:
        os.close(directory)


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
    base, env, site, run = map(Path, sys.argv[1:])
    status = output_error(base, run)
    if not status:
        try:
            if not grading_path_errors(base, env, site):
                raise SystemExit(0)
            status = "T076_GRADING_PACKAGES_FAILED"
        except (OSError, RuntimeError, ValueError):
            status = "T076_HARD_STOP_INVALID_PATH"
    print(f"status: {status}", file=sys.stderr)
    raise SystemExit(2)
