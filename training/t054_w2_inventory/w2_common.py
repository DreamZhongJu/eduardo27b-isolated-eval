"""T-054 W2 shared helpers: 0-GPU guard, grader version gate, private IO, stats.

Privacy contract: nothing in this package ever prints or writes problem statements,
reference answers, student/tutor dialogue text, or judge rationales. Only ids, counts,
ratios and summary statistics leave this code.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REQUIRED_GRADER_PACKAGES: dict[str, str] = {
    "math-verify": "0.8.0",
    "latex2sympy2-extended": "1.10.2",
}


class StopLine(RuntimeError):
    """A card stop-line triggered: report it, do not work around it."""

    def __init__(self, message: str, detail: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(message)
        self.detail: dict[str, Any] = dict(detail or {})


def assert_zero_gpu_env() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise StopLine("CUDA_VISIBLE_DEVICES must be empty (0-GPU card)")


def verify_grader_packages(versions: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Hard gate: math-verify==0.8.0 and latex2sympy2-extended==1.10.2 (worker rule 10)."""
    if versions is None:
        from importlib import metadata

        got: dict[str, str] = {}
        for pkg in REQUIRED_GRADER_PACKAGES:
            try:
                got[pkg] = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                got[pkg] = "MISSING"
        versions = got
    bad = {
        pkg: {"got": versions.get(pkg), "want": want}
        for pkg, want in REQUIRED_GRADER_PACKAGES.items()
        if versions.get(pkg) != want
    }
    if bad:
        raise StopLine(f"grader_package_gate_failed: {bad}")
    return {pkg: versions[pkg] for pkg in REQUIRED_GRADER_PACKAGES}


def write_private_json(path: Path, data: Any) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, sort_keys=True)


def write_private_text(path: Path, text: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                out.append(json.loads(raw))
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_inventory(path: Path) -> dict[str, Any]:
    """Path / size / record count only. Never returns file content."""
    info: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return info
    info["is_file"] = path.is_file()
    if path.is_file():
        info["bytes"] = int(path.stat().st_size)
        if path.suffix == ".jsonl":
            n = 0
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        n += 1
            info["records"] = n
    return info


def key_names(records: Sequence[Mapping[str, Any]], limit: int = 60) -> list[str]:
    """Sorted union of schema key names (names only, never values)."""
    keys: set[str] = set()
    for r in records[:200]:
        keys.update(str(k) for k in r.keys())
    return sorted(keys)[:limit]


def percentile(sorted_vals: Sequence[float], q: float) -> Optional[float]:
    """Linear-interpolation percentile, identical to training.headroom_test.analysis._percentile."""
    if not sorted_vals:
        return None
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def summarize_numbers(vals: Sequence[float]) -> dict[str, Any]:
    v = sorted(float(x) for x in vals)
    if not v:
        return {"n": 0}
    n = len(v)
    mean = sum(v) / n
    var = sum((x - mean) ** 2 for x in v) / n
    return {
        "n": n,
        "mean": round(mean, 4),
        "sd": round(math.sqrt(var), 4),
        "min": round(v[0], 4),
        "p10": round(percentile(v, 0.10) or 0.0, 4),
        "p25": round(percentile(v, 0.25) or 0.0, 4),
        "p50": round(percentile(v, 0.50) or 0.0, 4),
        "p75": round(percentile(v, 0.75) or 0.0, 4),
        "p90": round(percentile(v, 0.90) or 0.0, 4),
        "max": round(v[-1], 4),
    }


def ratio(num: int, den: int) -> Optional[float]:
    return round(num / den, 6) if den > 0 else None


def fmt_stat(x: Optional[float]) -> str:
    return "NA" if x is None else f"{x:.4f}"
