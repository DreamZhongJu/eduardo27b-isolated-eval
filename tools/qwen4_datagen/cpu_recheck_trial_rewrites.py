"""CPU-only audit of generate (19) & review (11) rewritten outputs under Inbox #8 rules.

Privacy guarantee: ONLY outputs counts, never problem/answer/solution text.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Optional, Sequence, Tuple

from stream_train import pipeline as p

_HEX4_RE = re.compile(r"u[0-9a-fA-F]{4}")
_LETTERS_RE = re.compile(r"[A-Za-z]+")


def _extract_candidate(raw_text: str) -> str:
    t = raw_text.strip()
    stripped, stripped_fence = p._strip_markdown_fence(t)
    obj_text, _ = p._extract_first_json_object(stripped)
    if obj_text is None and stripped_fence:
        obj_text, _ = p._extract_first_json_object(t)
    return obj_text if obj_text is not None else stripped


def _count_old_rewrite_events(candidate: str) -> Dict[str, int]:
    """Classify each backslash sequence in candidate that kit-v10 repair would escape vs kit-v11 whitelist."""
    counts = {
        "latex_or_invalid_escape": 0,
        "newline_word_corrupted": 0,
        "tab_or_cr_word_corrupted": 0,
    }
    n = len(candidate)
    i = 0
    while i < n:
        if candidate[i] != "\\":
            i += 1
            continue
        if i + 1 >= n:
            counts["latex_or_invalid_escape"] += 1
            i += 1
            continue
        nxt = candidate[i + 1]
        if nxt == "\\":
            i += 2
        elif _HEX4_RE.match(candidate, i + 1):
            i += 6
        elif nxt in ("b", "f"):
            if i + 2 < n and ("a" <= candidate[i + 2] <= "z" or "A" <= candidate[i + 2] <= "Z"):
                counts["latex_or_invalid_escape"] += 1
                i += 1
            else:
                i += 2
        elif nxt in ("n", "t", "r"):
            m = _LETTERS_RE.match(candidate, i + 1)
            word = m.group(0) if m else ""
            if len(word) >= 2:
                if word in p.LATEX_NTR_WHITELIST:
                    counts["latex_or_invalid_escape"] += 1
                elif nxt == "n":
                    counts["newline_word_corrupted"] += 1
                else:
                    counts["tab_or_cr_word_corrupted"] += 1
                i += 1
            else:
                i += 2
        elif nxt in ('"', "/"):
            i += 2
        else:
            counts["latex_or_invalid_escape"] += 1
            i += 1
    return counts


def audit_trial_rewrites(trial_dir: Path, out_dir: Path) -> Dict[str, Any]:
    os.umask(0o077)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    bands = ("easier", "mixed", "harder")

    per_stage: Dict[str, Dict[str, int]] = {}
    for kind in ("generate", "review"):
        per_stage[kind] = {
            "total_finished_jobs": 0,
            "old_repaired_records": 0,
            "records_strict_ok_no_repair": 0,
            "records_with_latex_command_repaired": 0,
            "records_with_newline_or_tab_word": 0,
            "records_only_latex_command": 0,
            "records_only_newline_or_tab_word": 0,
            "records_both_latex_and_newline_or_tab_word": 0,
            "records_failed_new_parser": 0,
            "occurrences_latex_or_invalid_escape": 0,
            "occurrences_newline_word_corrupted": 0,
            "occurrences_tab_or_cr_word_corrupted": 0,
        }

    for band in bands:
        db_path = trial_dir / band / "queue.sqlite"
        if not db_path.is_file():
            continue
        conn = sqlite3.connect(str(db_path))
        try:
            rows = conn.execute(
                "SELECT kind, state, result FROM jobs WHERE kind IN ('generate', 'review') AND state NOT IN ('pending', 'started')"
            ).fetchall()
        finally:
            conn.close()
        for kind, _state, result_s in rows:
            st = per_stage[kind]
            st["total_finished_jobs"] += 1
            if not result_s:
                continue
            res = json.loads(result_s)
            meta = res.get("meta") or {}
            pinfo = meta.get("parse_info") or {}
            if not pinfo.get("repaired_backslashes"):
                continue
            st["old_repaired_records"] += 1
            choices = ((meta.get("raw_response") or {}).get("choices") or [])
            content = (choices[0].get("message") or {}).get("content") if choices else None
            if not isinstance(content, str):
                continue
            cand = _extract_candidate(content)
            ev = _count_old_rewrite_events(cand)
            st["occurrences_latex_or_invalid_escape"] += ev["latex_or_invalid_escape"]
            st["occurrences_newline_word_corrupted"] += ev["newline_word_corrupted"]
            st["occurrences_tab_or_cr_word_corrupted"] += ev["tab_or_cr_word_corrupted"]

            _parsed, err_reason, _pe, new_info = p.parse_json_response(content)
            if err_reason is not None or new_info is None:
                st["records_failed_new_parser"] += 1
                continue
            if not new_info.get("used_repair"):
                st["records_strict_ok_no_repair"] += 1
            has_latex = bool(new_info.get("repaired_backslashes"))
            has_nl_tab = (ev["newline_word_corrupted"] + ev["tab_or_cr_word_corrupted"]) > 0
            if has_latex:
                st["records_with_latex_command_repaired"] += 1
            if has_nl_tab:
                st["records_with_newline_or_tab_word"] += 1
            if has_latex and has_nl_tab:
                st["records_both_latex_and_newline_or_tab_word"] += 1
            elif has_latex:
                st["records_only_latex_command"] += 1
            elif has_nl_tab:
                st["records_only_newline_or_tab_word"] += 1

    summary = {
        "trial_dir": str(trial_dir),
        "whitelist_size": len(p.LATEX_NTR_WHITELIST),
        "per_stage": per_stage,
    }
    out_path = out_dir / "rewrite_recheck_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(out_path, 0o600)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_run = Path(os.environ.get("PRO5000_BASE", str(Path.home() / "bzhang" / "a_group_pro5000"))) / "runs" / "t046_qwen4_datagen"
    ap = argparse.ArgumentParser(description="CPU-only recheck of prior trial rewritten outputs.")
    ap.add_argument("--trial-dir", type=Path, default=default_run / "trial")
    ap.add_argument("--out-dir", type=Path, default=default_run / "trial_rewrite_recheck")
    args = ap.parse_args(argv)
    summary = audit_trial_rewrites(args.trial_dir, args.out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
