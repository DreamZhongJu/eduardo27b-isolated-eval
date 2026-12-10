"""Load the verbatim GraphGPO / GiGPO files from ``vendor_graphgpo/`` without editing them.

The vendored files import ``verl``, ``networkx`` and ``matplotlib`` at module top. Only the
graph and normalization functions are used here, so a missing package is replaced by an inert
stub module; packages that are installed are imported normally. ``gigpo.core_gigpo`` is always
bound to the vendored copy, never to an installed verl-agent.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
import types
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parent / "vendor_graphgpo"

# langfengQ/verl-agent (GraphGPO recipe), local reference copy 路线F_参考代码/verl-agent-GraphGPO @ 20bd331b
VENDOR_SHA256 = {
    "core_graph.py": "1fa6214e4fb1a1cb246c44d615f4cebddde7012b6435dc202431ce2b26623fa7",
    "core_gigpo.py": "72fbab62010b6d90a4a59d82eb3082e32caed2b2c1e87c6f54a662d6d97df732",
    "graphgpo_trainer.yaml": "8d934f6f0b0d920fd344dd4ac01cf259e11b1e913b785294c5691051bbfafd89",
}

_STUBBABLE = (
    "verl",
    "networkx",
    "matplotlib",
    "matplotlib.pyplot",
    "matplotlib.patches",
    "matplotlib.cm",
    "matplotlib.colors",
)


class _Inert:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Inert()

    def __getattr__(self, name):
        return _Inert()


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Inert


def vendor_sha256() -> dict[str, str]:
    return {n: hashlib.sha256((VENDOR_DIR / n).read_bytes()).hexdigest() for n in VENDOR_SHA256}


def assert_vendor_intact() -> None:
    got = vendor_sha256()
    bad = {n: got[n] for n in VENDOR_SHA256 if got[n] != VENDOR_SHA256[n]}
    if bad:
        raise RuntimeError(f"vendored GraphGPO files differ from reference: {sorted(bad)}")


def _ensure_importable(name: str, stubbed: list[str]) -> None:
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
    except Exception:
        parent, _, child = name.rpartition(".")
        mod = _StubModule(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = mod
        if parent and parent in sys.modules:
            setattr(sys.modules[parent], child, mod)
        stubbed.append(name)


def _load_file(mod_name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


_CACHE: dict[str, object] = {}


def load_vendor() -> tuple[types.ModuleType, types.ModuleType, list[str]]:
    """Return (core_graph, core_gigpo, stubbed_package_names)."""
    if _CACHE:
        return _CACHE["core_graph"], _CACHE["core_gigpo"], _CACHE["stubbed"]  # type: ignore[return-value]
    assert_vendor_intact()
    stubbed: list[str] = []
    for n in _STUBBABLE:
        _ensure_importable(n, stubbed)
    saved = {k: sys.modules.get(k) for k in ("gigpo", "gigpo.core_gigpo")}
    pkg = types.ModuleType("gigpo")
    pkg.__path__ = [str(VENDOR_DIR)]  # type: ignore[attr-defined]
    sys.modules["gigpo"] = pkg
    try:
        gigpo = _load_file("gigpo.core_gigpo", VENDOR_DIR / "core_gigpo.py")
        pkg.core_gigpo = gigpo  # type: ignore[attr-defined]
        graph = _load_file("t059_vendor_core_graph", VENDOR_DIR / "core_graph.py")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    _CACHE.update(core_graph=graph, core_gigpo=gigpo, stubbed=stubbed)
    return graph, gigpo, stubbed


def official_yaml_params() -> dict[str, float]:
    """Read gamma and the two advantage weights from the vendored official yaml (no PyYAML needed)."""
    vals: dict[str, float] = {}
    for ln in (VENDOR_DIR / "graphgpo_trainer.yaml").read_text(encoding="utf-8").splitlines():
        s = ln.split("#", 1)[0].strip()
        for key in ("gamma", "step_advantage_w", "episode_advantage_w"):
            if s.startswith(key + ":") and key not in vals:
                vals[key] = float(s.split(":", 1)[1].strip())
    return vals
