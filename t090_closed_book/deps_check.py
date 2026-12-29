"""T-090 pinned 3-package grading dependency validator (Item 10, Worker Rule #10).

Verifies ALL three author-pinned packages:
  - math-verify == 0.8.0
  - latex2sympy2-extended == 1.10.2
  - latex2sympy2 == 1.5.4  (isolated site outside pro5000-fast and vllm-qwen4)

Checks for each package: exact version, clean import, non-empty module __file__ path,
and (for latex2sympy2 when expected_l2s_dir is supplied) import source resides strictly
inside the isolated site directory (no env pollution, no escaping symlinks).
"""
from __future__ import annotations

import importlib
import importlib.metadata as md
import os
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

PINNED_GRADING_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("math-verify", "math_verify", "0.8.0"),
    ("latex2sympy2-extended", "latex2sympy2_extended", "1.10.2"),
    ("latex2sympy2", "latex2sympy2", "1.5.4"),
)


def _is_within(child: Path, parent: Path) -> bool:
    try:
        c = os.path.realpath(str(child))
        p = os.path.realpath(str(parent))
        return c == p or c.startswith(p.rstrip(os.sep) + os.sep)
    except OSError:
        return False


def validate_isolated_site_dir(
    site_dir: Path,
    *,
    forbidden_env_roots: Tuple[str, ...] = (),
) -> Dict[str, Any]:
    """Validate isolated latex2sympy2 site dir is physical, colon-free, and outside env roots."""
    raw = str(site_dir)
    if not raw or ":" in raw:
        raise ValueError(f"Invalid isolated site path (empty or contains ':'): {raw!r}")
    if not site_dir.is_dir():
        raise FileNotFoundError(f"Isolated latex2sympy2 site dir missing: {site_dir}")
    resolved_site = Path(os.path.realpath(str(site_dir)))
    for env_root in forbidden_env_roots:
        if not env_root:
            continue
        er = Path(os.path.realpath(env_root))
        if _is_within(resolved_site, er) or _is_within(er, resolved_site):
            raise ValueError(
                f"Isolated site dir {resolved_site} overlaps forbidden env root {er}"
            )
    for rel in ("latex2sympy2.py", "latex2sympy2", "latex2sympy2/__init__.py"):
        cand = site_dir / rel
        if cand.exists() or cand.is_symlink():
            resolved_cand = Path(os.path.realpath(str(cand)))
            if not _is_within(resolved_cand, resolved_site):
                raise ValueError(
                    f"Entry {cand} resolves outside isolated site dir {resolved_site}: {resolved_cand}"
                )
    return {"ok": True, "site_dir": str(resolved_site)}


def check_pinned_grading_deps(
    *,
    expected_l2s_dir: Optional[str] = None,
    forbidden_env_roots: Tuple[str, ...] = (),
    version_fn: Optional[Callable[[str], str]] = None,
    import_fn: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Hard-validate version, importability, and source path for all 3 grading packages."""
    v_fn = version_fn or (lambda pkg: md.version(pkg))
    i_fn = import_fn or importlib.import_module

    site_resolved: Optional[Path] = None
    if expected_l2s_dir is not None and str(expected_l2s_dir).strip():
        site_info = validate_isolated_site_dir(
            Path(str(expected_l2s_dir).strip()),
            forbidden_env_roots=forbidden_env_roots,
        )
        site_resolved = Path(site_info["site_dir"])

    results: Dict[str, Dict[str, Any]] = {}
    errors = []

    for dist_name, mod_name, expected_ver in PINNED_GRADING_SPECS:
        entry: Dict[str, Any] = {
            "dist_name": dist_name,
            "module_name": mod_name,
            "expected_version": expected_ver,
            "actual_version": None,
            "version_ok": False,
            "import_ok": False,
            "import_file": "",
            "source_ok": True,
        }
        try:
            actual_ver = str(v_fn(dist_name))
            entry["actual_version"] = actual_ver
            entry["version_ok"] = actual_ver == expected_ver
            if not entry["version_ok"]:
                errors.append(f"{dist_name}: version {actual_ver!r} != {expected_ver!r}")
        except Exception as exc:
            errors.append(f"{dist_name}: version lookup failed ({type(exc).__name__}: {exc})")

        try:
            mod = i_fn(mod_name)
            mod_file = str(getattr(mod, "__file__", "") or "")
            entry["import_file"] = mod_file
            entry["import_ok"] = bool(mod_file)
            if not entry["import_ok"]:
                errors.append(f"{dist_name}: imported module {mod_name} has empty __file__")
            elif dist_name == "latex2sympy2" and site_resolved is not None:
                in_site = _is_within(Path(mod_file), site_resolved)
                entry["source_ok"] = in_site
                if not in_site:
                    errors.append(
                        f"latex2sympy2: imported from {mod_file!r}, outside isolated site {site_resolved}"
                    )
        except Exception as exc:
            errors.append(f"{dist_name}: import {mod_name} failed ({type(exc).__name__}: {exc})")

        results[dist_name] = entry

    all_ok = (
        not errors
        and all(
            e["version_ok"] and e["import_ok"] and e["source_ok"]
            for e in results.values()
        )
    )
    out = {
        "ok": all_ok,
        "expected_l2s_dir": str(site_resolved) if site_resolved else "",
        "packages": results,
        "errors": errors,
    }
    if not all_ok:
        raise RuntimeError("Pinned 3-package grading check failed: " + "; ".join(errors))
    return out
