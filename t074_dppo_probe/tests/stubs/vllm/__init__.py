"""Import-only stand-in for the third-party vLLM package, which is not installed on cu04.

It lets the REAL veRL 0.7.1 vLLM modules import. It proves nothing about vLLM itself: engine, weight loading and
TP workers are toy objects in ``toy_cluster.py``, and the report lists them as unverified until the Pro 5000 run.
"""
import importlib.abc
import importlib.machinery
import sys
import types

__version__ = "0.19.1"
__path__ = list(__path__)


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = type(name, (), {})
        setattr(self, name, value)
        return value


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Last on ``sys.meta_path``, so real files in this package win."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("vllm."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


if not any(type(f).__name__ == "_StubFinder" for f in sys.meta_path):
    sys.meta_path.append(_StubFinder())


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    value = type(name, (), {})
    globals()[name] = value
    return value
