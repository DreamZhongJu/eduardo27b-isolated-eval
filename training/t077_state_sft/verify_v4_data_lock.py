"""T-077 Stage 1/2 startup lock: enforce ``sft_data_v4`` only + full 4-file SHA-256 assertion.

Also computes the Inbox #6 item 2 word-suffix-spared line count (aggregate counts only, zero
plaintext) for A7 and B3 across train and val splits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

FROZEN_V4_DATA_DIR_NAME = "sft_data_v4"
FORBIDDEN_OLD_DIR_NAMES = ("sft_data", "sft_data_v1", "sft_data_v2", "sft_data_v3")

FROZEN_V4_FILE_SHA256: dict[str, str] = {
    "a7_train.jsonl": "3b1f6c17ca915e45bbb91721bb29fb2ea7ee6121742e344dca98bf01a483950b",
    "a7_val.jsonl": "ef1b2abf67bb84c5d37c1eed82acd65114ec0b3a5972309381d8dc348b8bb038",
    "b3_train.jsonl": "b130c5091551d5b2a5e4331e0af7a6dfaf203f11b3ab78fe0ca4e6f653f6e9b8",
    "b3_val.jsonl": "fdf14b9d7f985640307c146fd389cc7876289ef3957e48e1d9ad1362e8724a08",
}

_IM_MSG_RE = re.compile(r"<\|im_start\|>([^\n]+)\n(.*?)<\|im_end\|>\n", re.DOTALL)
_WORD_SUFFIX_SPARED_RE = re.compile(
    r"(?im)^[ \t]*\[(Spine|State|Phase|Plan)\](?:ment|ments|ning|ned|s|ed|ing|er|ers|al)\b"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v4_data_dir_and_hashes(
    data_dir: Path,
    *,
    expected_hashes: Mapping[str, str] = FROZEN_V4_FILE_SHA256,
    required_dir_name: str = FROZEN_V4_DATA_DIR_NAME,
) -> dict[str, Any]:
    """Hard-assert that ``data_dir`` is ``sft_data_v4`` (never old ``sft_data``) and all 4 hashes match."""
    raw_path = Path(data_dir)
    resolved = raw_path.resolve() if raw_path.exists() else raw_path

    if raw_path.name in FORBIDDEN_OLD_DIR_NAMES or resolved.name in FORBIDDEN_OLD_DIR_NAMES:
        raise ValueError(
            f"REFUSED: data_dir points to forbidden legacy directory ({raw_path} -> {resolved}); "
            f"only {required_dir_name} is allowed"
        )
    if resolved.name != required_dir_name:
        raise ValueError(
            f"REFUSED: data_dir basename must be {required_dir_name!r}, got {resolved.name!r} ({resolved})"
        )
    if not resolved.is_dir():
        raise FileNotFoundError(f"REFUSED: data_dir does not exist: {resolved}")

    actual_hashes: dict[str, str] = {}
    mismatches: list[str] = []
    for fname, exp_sha in expected_hashes.items():
        fpath = resolved / fname
        if not fpath.is_file():
            mismatches.append(f"{fname}: MISSING")
            continue
        got = sha256_file(fpath)
        actual_hashes[fname] = got
        if got != exp_sha:
            mismatches.append(f"{fname}: expected={exp_sha} actual={got}")

    if mismatches:
        raise ValueError("REFUSED: SHA-256 verification failed: " + "; ".join(mismatches))

    return {
        "ok": True,
        "data_dir": str(resolved),
        "verified_files": actual_hashes,
    }


def _extract_private_think_segments(rec: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Return ``(target_think, [history_asst_thinks...])`` from a rendered JSONL record."""
    comp = str(rec.get("completion_text") or "")
    target_think = ""
    if "</think>" in comp:
        before = comp.split("</think>", 1)[0]
        target_think = before.split("<think>")[-1]

    hist_thinks: list[str] = []
    prompt = str(rec.get("prompt_text") or "")
    for m in _IM_MSG_RE.finditer(prompt):
        if m.group(1) == "assistant":
            cnt = m.group(2)
            if "</think>" in cnt:
                hist_thinks.append(cnt.split("</think>", 1)[0].split("<think>")[-1])
    return target_think, hist_thinks


def count_word_suffix_spared_lines(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Count line-start tag lines spared by the English word-suffix rule inside private ``<think>``."""
    target_lines = 0
    target_examples = 0
    history_lines = 0
    history_turns = 0
    for rec in rows:
        t_th, h_ths = _extract_private_think_segments(rec)
        tm = len(_WORD_SUFFIX_SPARED_RE.findall(t_th))
        if tm > 0:
            target_lines += tm
            target_examples += 1
        for h_th in h_ths:
            hm = len(_WORD_SUFFIX_SPARED_RE.findall(h_th))
            if hm > 0:
                history_lines += hm
                history_turns += 1
    return {
        "n_examples": len(rows),
        "target_spared_lines": target_lines,
        "target_spared_examples": target_examples,
        "history_spared_lines": history_lines,
        "history_spared_turns": history_turns,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-077 sft_data_v4 lock & word-suffix-spared line counter")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--count-suffix-spared", action="store_true")
    ap.add_argument("--out-json", default="")
    a = ap.parse_args(argv)

    try:
        res = verify_v4_data_dir_and_hashes(Path(a.data_dir))
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        print("status: T077_V4_DATA_LOCK_FAIL")
        print("rc: 2")
        print("calls: 0")
        print("failures: 1")
        return 2

    if a.count_suffix_spared:
        d = Path(res["data_dir"])
        res["word_suffix_spared"] = {
            "a7_train": count_word_suffix_spared_lines(_load_jsonl(d / "a7_train.jsonl")),
            "a7_val": count_word_suffix_spared_lines(_load_jsonl(d / "a7_val.jsonl")),
            "b3_train": count_word_suffix_spared_lines(_load_jsonl(d / "b3_train.jsonl")),
            "b3_val": count_word_suffix_spared_lines(_load_jsonl(d / "b3_val.jsonl")),
        }

    if a.out_json:
        out = Path(a.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, sort_keys=True)

    print("status: T077_V4_DATA_LOCK_PASS")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"data_dir: {res['data_dir']}")
    if "word_suffix_spared" in res:
        ws = res["word_suffix_spared"]
        print(
            "word_suffix_spared_target_lines: "
            f"a7_train={ws['a7_train']['target_spared_lines']} a7_val={ws['a7_val']['target_spared_lines']} "
            f"b3_train={ws['b3_train']['target_spared_lines']} b3_val={ws['b3_val']['target_spared_lines']}"
        )
        print(
            "word_suffix_spared_history_lines: "
            f"a7_train={ws['a7_train']['history_spared_lines']} a7_val={ws['a7_val']['history_spared_lines']} "
            f"b3_train={ws['b3_train']['history_spared_lines']} b3_val={ws['b3_val']['history_spared_lines']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
