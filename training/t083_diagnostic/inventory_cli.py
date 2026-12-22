"""Read-only server-side coverage inventory & prefix lock CLI for T-083 (Stage 1 entrypoint).

Stage 0 delivers and tests this CLI strictly on synthetic fixtures (CPU-only, 0 GPU).
Real execution on Pro 5000 is gated on T-078 formal acceptance + Gate 1 approval.

Hard safety guarantees:
  - Strictly read-only on T-078 inputs; writes only to `--output-dir`.
  - NEVER prints or exports raw problem text, answers, dialogue text, or teacher thinking.
  - Emits fixed-format machine-readable summary block at stdout tail (Worker Rule #13):
      status / rc / calls / failures / problems_scanned / dialogues_scanned / prefixes_selected / manifest_sha256
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .config import (
    T083_BASELINE_T078_ARM_ID,
    T083_RUN_VERSION,
    get_locked_b2m_spec,
)
from .replay_and_diag import OfflineCharTokenizer
from .selection_and_manifest import (
    inventory_b2m_coverage,
    select_locked_prefixes,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def _load_problem_texts(problems_path: Path) -> dict[str, str]:
    """Load problem_id -> problem_text from JSON or JSONL (server-side only, never printed)."""
    if problems_path.suffix.lower() == ".jsonl":
        items = _load_jsonl(problems_path)
    else:
        data = json.loads(problems_path.read_text(encoding="utf-8"))
        if isinstance(data, Mapping) and "problems" in data:
            items = list(data["problems"])
        elif isinstance(data, list):
            items = data
        else:
            raise ValueError(f"Unsupported problems file format: {problems_path}")
    out: dict[str, str] = {}
    for it in items:
        pid = str(it.get("problem_id") or it.get("source_id") or it.get("id") or "")
        if not pid:
            continue
        out[pid] = str(it.get("problem") or it.get("problem_text") or it.get("question") or "")
    return out


def _load_tokenizer(tokenizer_dir: Optional[str]) -> tuple[Any, str]:
    if not tokenizer_dir:
        return OfflineCharTokenizer(), "offline_char_mock"
    from transformers import AutoTokenizer  # local lazy import on Pro 5000 only

    tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=False, local_files_only=True)
    return tok, "native_tokenizer"


def run_readonly_inventory_and_lock(
    *,
    input_jsonl: Path,
    problems_file: Path,
    output_dir: Path,
    tokenizer_dir: Optional[str] = None,
    expected_t078_run_version: Optional[str] = None,
    expected_weight_sha256: Optional[str] = None,
    expected_template_sha256: Optional[str] = None,
    mode: str = "inventory_and_lock",
    allow_offline_tokenizer: bool = False,
) -> dict[str, Any]:
    """Execute read-only B2M inventory and (optionally) deterministic prefix lock."""
    if not tokenizer_dir and not allow_offline_tokenizer:
        raise ValueError(
            "Native Qwen3.6 tokenizer path (--tokenizer-dir) is required for real server runs; "
            "pass --allow-offline-tokenizer only for CPU synthetic verification."
        )

    spec = get_locked_b2m_spec()
    tokenizer, tok_source = _load_tokenizer(tokenizer_dir)
    raw_records = _load_jsonl(input_jsonl)
    problem_texts = _load_problem_texts(problems_file)

    inv = inventory_b2m_coverage(
        raw_records=raw_records,
        problem_text_by_id=problem_texts,
        spec=spec,
        tokenizer=tokenizer,
        expected_t078_run_version=expected_t078_run_version,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    inv_path = output_dir / "t083_inventory_summary.json"
    inv_path.write_text(json.dumps(inv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest_sha256 = ""
    prefixes_selected = 0
    hard_issues: list[str] = []

    if inv["replay_consistency_audit"]["dialogues_failed"] > 0:
        hard_issues.append(
            f"replay_audit_failed:{inv['replay_consistency_audit']['dialogues_failed']}"
        )
    if inv["duplicate_slots_detected"]:
        hard_issues.append(f"duplicate_slots:{len(inv['duplicate_slots_detected'])}")

    if mode == "inventory_and_lock":
        sel = select_locked_prefixes(
            raw_records=raw_records,
            problem_text_by_id=problem_texts,
            spec=spec,
            tokenizer=tokenizer,
            expected_t078_run_version=expected_t078_run_version,
            expected_weight_sha256=expected_weight_sha256,
            expected_template_sha256=expected_template_sha256,
        )
        manifest = sel["manifest"]
        manifest_sha256 = str(manifest["manifest_sha256"])
        prefixes_selected = int(manifest["summary"]["prefixes_selected"])

        # Public-safe aggregate/metadata manifest (zero raw problem/dialogue text)
        manifest_path = output_dir / "t083_locked_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Server-only private payload file (contains prefix messages for Stage 2; chmod 0600)
        private_payload_path = output_dir / "server_only_prefix_payloads.jsonl"
        with private_payload_path.open("w", encoding="utf-8") as fh:
            for entry in manifest["selected_prefixes"]:
                aid = entry["anon_prefix_id"]
                pl = sel["selected_payloads"][aid]
                fh.write(
                    json.dumps(
                        {
                            "anon_prefix_id": aid,
                            "problem_id": entry["problem_id"],
                            "rollout_idx": entry["rollout_idx"],
                            "fork_turn": entry["fork_turn"],
                            "prefix_messages": pl["prefix_messages"],
                            "real_memory_before_fork": pl["real_memory_before_fork"],
                            "teacher_sys_O": pl["teacher_sys_O"],
                            "prefix_history_sha256": pl["prefix_history_sha256"],
                            "rendered_prompt_O_sha256": pl["rendered_prompt_O_sha256"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        try:
            os.chmod(str(private_payload_path), 0o600)
        except OSError:
            pass

    status = "OK" if not hard_issues else "AUDIT_STOP"
    rc = 0 if not hard_issues else 2
    return {
        "status": status,
        "rc": rc,
        "calls": 0,
        "failures": len(hard_issues),
        "tokenizer_source": tok_source,
        "problems_scanned": int(inv["denominators"]["problems_scanned"]),
        "dialogues_scanned": int(inv["denominators"]["dialogues_scanned"]),
        "turn2plus_eligible_prefixes": int(inv["denominators"]["turn2plus_eligible_prefixes"]),
        "prefixes_selected": int(prefixes_selected),
        "manifest_sha256": manifest_sha256,
        "hard_issues": hard_issues,
        "inventory_summary_path": str(inv_path),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="T-083 read-only B2M coverage inventory and deterministic prefix lock (CPU-only).",
        allow_abbrev=False,
    )
    parser.add_argument("--input-jsonl", required=True, help="Path to T-078 transcripts JSONL (read-only)")
    parser.add_argument("--problems-file", required=True, help="Path to Dev-100 problems JSON/JSONL (read-only)")
    parser.add_argument("--output-dir", required=True, help="New T-083 output directory")
    parser.add_argument("--tokenizer-dir", default=None, help="Local Qwen3.6 tokenizer directory on Pro 5000")
    parser.add_argument("--expected-t078-run-version", default=None, help="Expected T-078 run_version string")
    parser.add_argument("--expected-weight-sha256", default=None, help="Expected Qwen3.6 weight sha256")
    parser.add_argument("--expected-template-sha256", default=None, help="Expected chat template sha256")
    parser.add_argument(
        "--mode",
        choices=("inventory_only", "inventory_and_lock"),
        default="inventory_and_lock",
    )
    parser.add_argument(
        "--allow-offline-tokenizer",
        action="store_true",
        help="Allow OfflineCharTokenizer (CPU synthetic test ONLY; forbidden on real Pro 5000 runs)",
    )
    args = parser.parse_args(argv)

    res = run_readonly_inventory_and_lock(
        input_jsonl=Path(args.input_jsonl),
        problems_file=Path(args.problems_file),
        output_dir=Path(args.output_dir),
        tokenizer_dir=args.tokenizer_dir,
        expected_t078_run_version=args.expected_t078_run_version,
        expected_weight_sha256=args.expected_weight_sha256,
        expected_template_sha256=args.expected_template_sha256,
        mode=args.mode,
        allow_offline_tokenizer=bool(args.allow_offline_tokenizer),
    )

    # Fixed-format machine-readable tail summary (Worker Rule #13)
    print(f"status: {res['status']}")
    print(f"rc: {res['rc']}")
    print(f"calls: {res['calls']}")
    print(f"failures: {res['failures']}")
    print(f"problems_scanned: {res['problems_scanned']}")
    print(f"dialogues_scanned: {res['dialogues_scanned']}")
    print(f"turn2plus_eligible_prefixes: {res['turn2plus_eligible_prefixes']}")
    print(f"prefixes_selected: {res['prefixes_selected']}")
    print(f"manifest_sha256: {res['manifest_sha256']}")
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
