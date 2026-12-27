"""Print the EARLIEST error in each server log (审核单第四节第 1 项), without prompts or dialogue.

The last lines of a vLLM log only show the outer stack; the cause is the first error above it.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Sequence

_START_RE = re.compile(
    r"Traceback \(most recent call last\)|\b(?:ERROR|CRITICAL|FATAL)\b|\b\w*(?:Error|Exception)\b\s*:|"
    r"error: |out of memory|Segmentation fault|\bKilled\b|cudaError",
)
_UNSAFE_RE = re.compile(r"prompt|messages|content|input_value|transfer_problem|chatcmpl", re.IGNORECASE)
_LONG_QUOTED_RE = re.compile(r"'[^']{80,}'|\"[^\"]{80,}\"")


def first_error_lines(text: str, *, max_lines: int = 25, max_chars: int = 220) -> list[str]:
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if _START_RE.search(ln)), None)
    if start is None:
        return []
    out: list[str] = []
    for ln in lines[start : start + max_lines]:
        if _UNSAFE_RE.search(ln):
            out.append("[line hidden: may quote a request]")
        else:
            out.append(_LONG_QUOTED_RE.sub("'[hidden]'", ln)[:max_chars])
    return out


def main(argv: Sequence[str]) -> int:
    for path in sorted(Path(argv[0]).glob("vllm_*.log")):
        found = first_error_lines(path.read_text(encoding="utf-8", errors="replace"))
        print(f"first_error[{path.name}]: {'none found' if not found else ''}".rstrip())
        for ln in found:
            print(f"  {ln}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
