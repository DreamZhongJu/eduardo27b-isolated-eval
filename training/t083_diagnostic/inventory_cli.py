"""Read-only server-side coverage inventory & prefix lock CLI for T-083 (Stage 1 entrypoint).

Supports both `--protocol v2` (current T-083 v2: unique history source [State] line, 5 v2 branches,
4 draws/branch, >= 60 locked prefixes gate, no file hash recomputation) and `--protocol v1`
(backward-compatible v1 fixtures).

Hard safety guarantees:
  - Strictly read-only on T-078 inputs; writes only to `--output-dir`.
  - Supports Dev-100 `val.parquet` (read via pandas without file hashing), `.json`, and `.jsonl`.
  - NEVER computes file md5/sha256 on disk (2026-12-26 rule).
  - NEVER prints or exports raw problem text, answers, dialogue text, or teacher thinking.
  - Emits fixed-format machine-readable summary block at stdout tail (Worker Rule #13).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .config import (
    V2_DRAWS_PER_BRANCH,
    V2_MIN_LOCKED_PREFIXES,
    get_locked_b2m_spec,
    preflight_check_files_no_hash,
)
from .replay_and_diag import OfflineCharTokenizer
from .selection_and_manifest import (
    inventory_b2m_coverage,
    inventory_b2m_coverage_v2,
    select_locked_prefixes,
    select_locked_prefixes_v2,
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
    """Load problem_id -> problem_text from `.parquet`, `.json`, or `.jsonl` (server-side only, no hashing)."""
    suf = problems_path.suffix.lower()
    if suf == ".parquet":
        import pandas as pd

        df = pd.read_parquet(problems_path)
        out: dict[str, str] = {}
        for idx in range(len(df)):
            ei_raw = df.iloc[idx]["extra_info"]
            ei = dict(ei_raw) if isinstance(ei_raw, Mapping) else json.loads(str(ei_raw))
            pid = str(ei.get("source_id") or ei.get("problem_id") or idx)
            out[pid] = str(ei.get("problem") or ei.get("problem_text") or "")
        return out
    if suf == ".jsonl":
        items = _load_jsonl(problems_path)
    else:
        data = json.loads(problems_path.read_text(encoding="utf-8"))
        if isinstance(data, Mapping) and "problems" in data:
            items = list(data["problems"])
        elif isinstance(data, list):
            items = data
        else:
            raise ValueError(f"Unsupported problems file format: {problems_path}")
    out = {}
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

    tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True, local_files_only=True)
    return tok, "native_tokenizer"


def run_readonly_inventory_and_lock(
    *,
    input_jsonl: Path,
    problems_file: Path,
    output_dir: Path,
    tokenizer_dir: Optional[str] = None,
    t078_run_dir: Optional[Path] = None,
    expected_t078_run_version: Optional[str] = None,
    expected_weight_sha256: Optional[str] = None,
    expected_template_sha256: Optional[str] = None,
    mode: str = "inventory_and_lock",
    protocol: str = "v1",
    min_prefixes: int = V2_MIN_LOCKED_PREFIXES,
    draws_per_branch: int = V2_DRAWS_PER_BRANCH,
    allow_offline_tokenizer: bool = False,
) -> dict[str, Any]:
    """Execute read-only B2M inventory and (optionally) deterministic prefix lock."""
    if not tokenizer_dir and not allow_offline_tokenizer:
        raise ValueError(
            "Native Qwen3.6 tokenizer path (--tokenizer-dir) is required for real server runs; "
            "pass --allow-offline-tokenizer only for CPU synthetic verification."
        )

    pre = preflight_check_files_no_hash(
        t078_jsonl=input_jsonl,
        problems_file=problems_file,
        t078_run_dir=t078_run_dir,
    )
    if not pre["ok"]:
        return {
            "status": "PREFLIGHT_STOP",
            "rc": 2,
            "calls": 0,
            "failures": len(pre["issues"]),
            "protocol": protocol,
            "problems_scanned": 0,
            "dialogues_scanned": 0,
            "turn2plus_eligible_prefixes": 0,
            "prefixes_selected": 0,
            "manifest_sha256": "",
            "hard_issues": pre["issues"],
            "preflight": pre,
        }

    spec = get_locked_b2m_spec()
    tokenizer, tok_source = _load_tokenizer(tokenizer_dir)
    raw_records = _load_jsonl(input_jsonl)
    problem_texts = _load_problem_texts(problems_file)

    output_dir.mkdir(parents=True, exist_ok=True)
    hard_issues: list[str] = []
    manifest_sha256 = ""
    prefixes_selected = 0

    if protocol == "v2":
        inv = inventory_b2m_coverage_v2(
            raw_records=raw_records,
            problem_text_by_id=problem_texts,
            spec=spec,
            tokenizer=tokenizer,
            expected_t078_run_version=expected_t078_run_version,
        )
        inv["preflight_no_hash"] = pre
        inv_path = output_dir / "t083_v2_inventory_summary.json"
        inv_path.write_text(json.dumps(inv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        if inv.get("missing_problem_text_ids"):
            hard_issues.append(
                f"missing_problem_text:{len(inv['missing_problem_text_ids'])}"
            )
            return {
                "status": "MISSING_PROBLEM_TEXT_STOP",
                "rc": 2,
                "calls": 0,
                "failures": len(inv["missing_problem_text_ids"]),
                "protocol": "v2",
                "tokenizer_source": tok_source,
                "problems_scanned": int(inv["denominators"]["problems_scanned"]),
                "dialogues_scanned": int(inv["denominators"]["dialogues_scanned"]),
                "turn2plus_eligible_prefixes": int(inv["denominators"]["turn2plus_eligible_prefixes"]),
                "prefixes_selected": 0,
                "v2_logical_slots": 0,
                "v2_distinct_teacher_calls": 0,
                "v2_merged_calls_saved": 0,
                "min_prefixes_gate": "FAIL",
                "manifest_sha256": "",
                "hard_issues": hard_issues,
                "missing_problem_text_ids": inv["missing_problem_text_ids"],
                "inventory_summary_path": str(inv_path),
            }
        if inv["replay_consistency_audit"]["dialogues_failed"] > 0:
            hard_issues.append(
                f"replay_audit_failed:{inv['replay_consistency_audit']['dialogues_failed']}"
            )
        if inv["duplicate_slots_detected"]:
            hard_issues.append(f"duplicate_slots:{len(inv['duplicate_slots_detected'])}")

        v2_logical_slots = 0
        v2_distinct_calls = 0
        v2_merged_saved = 0
        min_gate_passed = True

        if mode == "inventory_and_lock":
            sel = select_locked_prefixes_v2(
                raw_records=raw_records,
                problem_text_by_id=problem_texts,
                spec=spec,
                tokenizer=tokenizer,
                expected_t078_run_version=expected_t078_run_version,
                expected_weight_sha256=expected_weight_sha256,
                expected_template_sha256=expected_template_sha256,
                min_prefixes=int(min_prefixes),
                draws_per_branch=int(draws_per_branch),
            )
            manifest = sel["manifest"]
            manifest_sha256 = str(manifest["manifest_sha256"])
            prefixes_selected = int(manifest["summary"]["prefixes_selected"])
            v2_logical_slots = int(manifest["summary"]["total_logical_slots"])
            v2_distinct_calls = int(manifest["summary"]["total_distinct_teacher_calls"])
            v2_merged_saved = int(manifest["summary"]["total_merged_calls_saved"])
            min_gate_passed = bool(manifest["summary"]["min_prefixes_gate_passed"])

            if not min_gate_passed:
                hard_issues.append(
                    f"insufficient_locked_prefixes:{prefixes_selected}<{int(min_prefixes)}"
                )
            lock_status = (
                "OK"
                if not hard_issues
                else ("INSUFFICIENT_PREFIXES_STOP" if (not min_gate_passed and len(hard_issues) == 1) else "AUDIT_STOP")
            )
            manifest["lock_status"] = lock_status
            manifest_path = output_dir / "t083_v2_locked_manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            private_payload_path = output_dir / "server_only_v2_prefix_payloads.jsonl"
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
                                "resolved_assume_thinking": pl["resolved_assume_thinking"],
                                "history_source_state": pl["history_source_state"],
                                "untouched_old_diag_counts": pl["untouched_old_diag_counts"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            try:
                os.chmod(str(private_payload_path), 0o600)
            except OSError:
                pass



        if not hard_issues:
            status = "OK"
            rc = 0
        elif not min_gate_passed and len(hard_issues) == 1:
            status = "INSUFFICIENT_PREFIXES_STOP"
            rc = 2
        else:
            status = "AUDIT_STOP"
            rc = 2

        return {
            "status": status,
            "rc": rc,
            "calls": 0,
            "failures": len(hard_issues),
            "protocol": "v2",
            "tokenizer_source": tok_source,
            "problems_scanned": int(inv["denominators"]["problems_scanned"]),
            "dialogues_scanned": int(inv["denominators"]["dialogues_scanned"]),
            "turn2plus_eligible_prefixes": int(inv["denominators"]["turn2plus_eligible_prefixes"]),
            "prefixes_selected": int(prefixes_selected),
            "v2_logical_slots": int(v2_logical_slots),
            "v2_distinct_teacher_calls": int(v2_distinct_calls),
            "v2_merged_calls_saved": int(v2_merged_saved),
            "min_prefixes_gate": "PASS" if min_gate_passed else "FAIL",
            "manifest_sha256": manifest_sha256,
            "hard_issues": hard_issues,
            "inventory_summary_path": str(inv_path),
        }

    # Backward-compatible v1 path
    inv = inventory_b2m_coverage(
        raw_records=raw_records,
        problem_text_by_id=problem_texts,
        spec=spec,
        tokenizer=tokenizer,
        expected_t078_run_version=expected_t078_run_version,
    )
    inv_path = output_dir / "t083_inventory_summary.json"
    inv_path.write_text(json.dumps(inv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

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

        manifest_path = output_dir / "t083_locked_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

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
        "protocol": "v1",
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
    parser.add_argument("--t078-run-dir", default=None, help="Optional T-078 run dir for recorded lock metadata")
    parser.add_argument("--problems-file", required=True, help="Path to Dev-100 val.parquet / JSON / JSONL (read-only)")
    parser.add_argument("--output-dir", required=True, help="New T-083 output directory")
    parser.add_argument("--tokenizer-dir", default=None, help="Local Qwen3.6 tokenizer directory on Pro 5000")
    parser.add_argument("--expected-t078-run-version", default=None, help="Expected T-078 run_version string")
    parser.add_argument("--expected-weight-sha256", default=None, help="Expected Qwen3.6 weight sha256")
    parser.add_argument("--expected-template-sha256", default=None, help="Expected chat template sha256")
    parser.add_argument("--protocol", choices=("v1", "v2"), default="v1", help="Protocol version (v2 for Stage 1 v2)")
    parser.add_argument("--min-prefixes", type=int, default=V2_MIN_LOCKED_PREFIXES, help="Minimum locked prefixes gate (v2 default 60)")
    parser.add_argument("--draws-per-branch", type=int, default=V2_DRAWS_PER_BRANCH, help="Draws per branch (v2 default 4)")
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
        t078_run_dir=Path(args.t078_run_dir) if args.t078_run_dir else None,
        problems_file=Path(args.problems_file),
        output_dir=Path(args.output_dir),
        tokenizer_dir=args.tokenizer_dir,
        expected_t078_run_version=args.expected_t078_run_version,
        expected_weight_sha256=args.expected_weight_sha256,
        expected_template_sha256=args.expected_template_sha256,
        mode=args.mode,
        protocol=args.protocol,
        min_prefixes=int(args.min_prefixes),
        draws_per_branch=int(args.draws_per_branch),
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
    if args.protocol == "v2":
        print(f"v2_logical_slots: {res.get('v2_logical_slots', 0)}")
        print(f"v2_distinct_teacher_calls: {res.get('v2_distinct_teacher_calls', 0)}")
        print(f"v2_merged_calls_saved: {res.get('v2_merged_calls_saved', 0)}")
        print(f"min_prefixes_gate: {res.get('min_prefixes_gate', 'UNKNOWN')}")
    print(f"manifest_sha256: {res['manifest_sha256']}")
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
