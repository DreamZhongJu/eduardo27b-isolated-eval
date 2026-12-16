"""Pure-CPU (0 GPU) Dev-100 provenance statistics audit on existing T-053 dialogues.

Hard rules enforced:
  - Stage 0/1 path guard blocks any test set, train pool, or Dev-500 path.
  - NEVER prints or writes any problem statement, ground-truth answer, or dialogue text.
  - Outputs ONLY arm IDs, counts, denominators, tutor-prior hits, masked token ratios,
    word 5-gram sensitivity, and SHA-256 hashes of inputs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import assert_no_forbidden_stage01_path
from training.t070_csbsp_supplement.provenance import (
    analyze_dialogue_provenance,
    apply_random_masking_control,
    apply_source_masking,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_dev100_problem_map(problem_path: Optional[Path]) -> dict[str, str]:
    """Load {source_id: problem_text} from Dev-100 val.parquet / JSON / JSONL (never printed)."""
    if problem_path is None:
        return {}
    assert_no_forbidden_stage01_path(problem_path)
    pmap: dict[str, str] = {}
    p = Path(problem_path)
    if not p.is_file():
        raise FileNotFoundError(f"Dev-100 problem file not found: {p}")
    if p.suffix == ".parquet":
        import pandas as pd  # available on Pro 5000

        df = pd.read_parquet(p)
        for idx in range(len(df)):
            ei_raw = df.iloc[idx]["extra_info"]
            ei = dict(ei_raw) if isinstance(ei_raw, dict) else json.loads(str(ei_raw))
            sid = str(ei.get("source_id") or idx)
            prob = str(ei.get("problem") or "")
            if sid and prob:
                pmap[sid] = prob
    elif p.suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        items = obj if isinstance(obj, list) else obj.get("problems", obj.get("items", []))
        for row in items:
            sid = str(row.get("source_id") or row.get("problem_id") or row.get("id") or "")
            prob = str(row.get("problem") or row.get("source_problem") or "")
            if sid and prob:
                pmap[sid] = prob
    else:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sid = str(row.get("source_id") or row.get("problem_id") or row.get("id") or "")
                prob = str(row.get("problem") or row.get("source_problem") or "")
                if sid and prob:
                    pmap[sid] = prob
    return pmap


def _extract_problem_from_record(rec: Mapping[str, Any], problem_map: Mapping[str, str]) -> str:
    sid = str(rec.get("source_id") or rec.get("problem_id") or "")
    if sid in problem_map:
        return problem_map[sid]
    if rec.get("problem"):
        return str(rec["problem"])
    if rec.get("source_problem"):
        return str(rec["source_problem"])
    # Fallback: extract problem from system message if present
    for m in rec.get("messages", []):
        if str(m.get("role", "")).lower() == "system":
            content = str(m.get("content", ""))
            marker = "Problem:"
            if marker in content:
                return content.split(marker, 1)[1].strip()
    return ""


def aggregate_provenance_records(
    records: Sequence[Mapping[str, Any]],
    *,
    problem_map: Optional[Mapping[str, str]] = None,
    verify_random_control: bool = True,
) -> dict[str, Any]:
    """Compute per-arm aggregate provenance statistics (full_notes & final_draft + word 5-gram)."""
    pmap = problem_map or {}
    by_arm: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        arm = str(rec.get("arm_id") or rec.get("condition") or "unknown")
        by_arm[arm].append(rec)

    arm_summaries: dict[str, Any] = {}
    total_dialogues = 0
    total_integrity_checks = 0
    missing_problem_count = 0

    for arm in sorted(by_arm.keys()):
        arm_recs = by_arm[arm]
        n_dlg = len(arm_recs)
        total_dialogues += n_dlg
        unique_problems = len({str(r.get("source_id", "")) for r in arm_recs})

        def _init_acc() -> dict[str, Any]:
            return {
                "dialogues": 0,
                "denominator_eligible_units": 0,
                "eligible_numbers": 0,
                "eligible_equations": 0,
                "tutor_prior_hits": 0,
                "tutor_prior_numbers": 0,
                "tutor_prior_equations": 0,
                "masked_spans_total": 0,
                "masked_eq_spans": 0,
                "masked_num_spans": 0,
                "excluded_problem_given": 0,
                "excluded_ordinals": 0,
                "excluded_constants": 0,
                "total_display_tokens": 0,
                "masked_display_tokens": 0,
                "dialogues_with_any_hit": 0,
                "ngram5_denominator": 0,
                "ngram5_tutor_prior_hits": 0,
                "ngram5_total_words": 0,
                "ngram5_covered_words": 0,
                "random_control_masked_display_tokens": 0,
                "random_control_chosen_eq_spans": 0,
                "random_control_chosen_num_spans": 0,
            }

        acc_full = _init_acc()
        acc_final = _init_acc()

        for rec in arm_recs:
            sid = str(rec.get("source_id") or "")
            didx = int(rec.get("dialogue_idx", 0))
            msgs = rec.get("messages") or []
            prob_text = _extract_problem_from_record(rec, pmap)
            if not prob_text:
                missing_problem_count += 1

            analysis = analyze_dialogue_provenance(prob_text, msgs)
            # Integrity-verified source masking on full_notes
            _, _ = apply_source_masking(prob_text, msgs, scope="full_notes")
            total_integrity_checks += 1

            rand_full_meta: Optional[dict[str, Any]] = None
            rand_final_meta: Optional[dict[str, Any]] = None
            if verify_random_control:
                _, rand_full_meta = apply_random_masking_control(
                    prob_text, msgs, source_id=sid, dialogue_idx=didx, scope="full_notes"
                )
                _, rand_final_meta = apply_random_masking_control(
                    prob_text, msgs, source_id=sid, dialogue_idx=didx, scope="final_draft"
                )
                total_integrity_checks += 2

            for acc, sc_key, r_meta in (
                (acc_full, "full_notes", rand_full_meta),
                (acc_final, "final_draft", rand_final_meta),
            ):
                sc = analysis[sc_key]
                acc["dialogues"] += 1
                acc["denominator_eligible_units"] += int(sc["denominator_eligible_units"])
                acc["eligible_numbers"] += int(sc["eligible_numbers"])
                acc["eligible_equations"] += int(sc["eligible_equations"])
                acc["tutor_prior_hits"] += int(sc["tutor_prior_hits"])
                acc["tutor_prior_numbers"] += int(sc["tutor_prior_numbers"])
                acc["tutor_prior_equations"] += int(sc["tutor_prior_equations"])
                acc["masked_spans_total"] += int(sc["masked_spans_total"])
                acc["masked_eq_spans"] += int(sc["masked_eq_spans"])
                acc["masked_num_spans"] += int(sc["masked_num_spans"])
                acc["excluded_problem_given"] += int(sc["excluded_problem_given"])
                acc["excluded_ordinals"] += int(sc["excluded_ordinals"])
                acc["excluded_constants"] += int(sc["excluded_constants"])
                acc["total_display_tokens"] += int(sc["total_display_tokens"])
                acc["masked_display_tokens"] += int(sc["masked_display_tokens"])
                if int(sc["tutor_prior_hits"]) > 0:
                    acc["dialogues_with_any_hit"] += 1
                ng = sc["word_5gram"]
                acc["ngram5_denominator"] += int(ng["denominator"])
                acc["ngram5_tutor_prior_hits"] += int(ng["tutor_prior_hits"])
                acc["ngram5_total_words"] += int(ng["total_words"])
                acc["ngram5_covered_words"] += int(ng["covered_words"])
                if r_meta is not None:
                    acc["random_control_masked_display_tokens"] += int(r_meta["masked_display_tokens"])
                    acc["random_control_chosen_eq_spans"] += int(r_meta["chosen_eq_spans"])
                    acc["random_control_chosen_num_spans"] += int(r_meta["chosen_num_spans"])

        def _finalize(acc: dict[str, Any]) -> dict[str, Any]:
            denom = acc["denominator_eligible_units"]
            hits = acc["tutor_prior_hits"]
            tok_tot = acc["total_display_tokens"]
            tok_mask = acc["masked_display_tokens"]
            ng_d = acc["ngram5_denominator"]
            ng_h = acc["ngram5_tutor_prior_hits"]
            ng_w = acc["ngram5_total_words"]
            ng_c = acc["ngram5_covered_words"]
            out = dict(acc)
            out["tutor_prior_rate"] = round(hits / denom, 6) if denom > 0 else 0.0
            out["masked_token_ratio"] = round(tok_mask / tok_tot, 6) if tok_tot > 0 else 0.0
            out["dialogue_any_hit_rate"] = round(acc["dialogues_with_any_hit"] / acc["dialogues"], 6) if acc["dialogues"] > 0 else 0.0
            out["ngram5_tutor_prior_rate"] = round(ng_h / ng_d, 6) if ng_d > 0 else 0.0
            out["ngram5_masked_word_ratio"] = round(ng_c / ng_w, 6) if ng_w > 0 else 0.0
            out["random_control_masked_token_ratio"] = (
                round(acc["random_control_masked_display_tokens"] / tok_tot, 6) if tok_tot > 0 else 0.0
            )
            return out

        arm_summaries[arm] = {
            "n_dialogues": n_dlg,
            "n_unique_problems": unique_problems,
            "full_notes": _finalize(acc_full),
            "final_draft": _finalize(acc_final),
        }

    return {
        "total_dialogues": total_dialogues,
        "integrity_checks_passed": total_integrity_checks,
        "missing_problem_text_count": missing_problem_count,
        "arms": arm_summaries,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-070 Stage 0 Dev-100 provenance audit (0 GPU)")
    parser.add_argument(
        "--transcript-jsonl",
        action="append",
        required=True,
        help="Path(s) to T-053 Dev-100 transcript JSONL files (guarded against test/train/dev500)",
    )
    parser.add_argument(
        "--dev100-problems",
        default=None,
        help="Dev-100 problem file (val.parquet / JSON / JSONL) for exact problem_text matching",
    )
    parser.add_argument(
        "--require-problem-text",
        action="store_true",
        help="Fail with rc=2 if any dialogue is missing problem_text",
    )
    parser.add_argument(
        "--out-json",
        required=True,
        help="Output JSON path for aggregate statistics (no text leaked)",
    )
    args = parser.parse_args(argv)

    problem_map = _load_dev100_problem_map(Path(args.dev100_problems) if args.dev100_problems else None)

    records: list[dict[str, Any]] = []
    input_manifests: list[dict[str, Any]] = []
    multi_inputs = len(args.transcript_jsonl) > 1
    for raw_p in args.transcript_jsonl:
        p = Path(raw_p)
        assert_no_forbidden_stage01_path(p)
        if not p.is_file():
            raise FileNotFoundError(f"Transcript file not found: {p}")
        # Derive a clean batch tag (e.g., stage1_eval / stage3_eval) when reading multiple files
        batch_tag = p.parents[1].name if len(p.parents) >= 2 else p.stem
        n_lines = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if multi_inputs:
                    orig_arm = str(row.get("arm_id") or row.get("condition") or "unknown")
                    row["arm_id"] = f"{batch_tag}:{orig_arm}"
                records.append(row)
                n_lines += 1
        input_manifests.append(
            {
                "path": str(p),
                "batch_tag": batch_tag,
                "bytes": int(p.stat().st_size),
                "lines": n_lines,
                "sha256": _sha256_file(p),
            }
        )

    summary = aggregate_provenance_records(records, problem_map=problem_map)
    summary["inputs"] = input_manifests
    if args.dev100_problems:
        summary["dev100_problems_sha256"] = _sha256_file(Path(args.dev100_problems))
        summary["dev100_problems_loaded"] = len(problem_map)

    if args.require_problem_text and summary["missing_problem_text_count"] > 0:
        print("status: T070_STAGE0_MISSING_PROBLEM_TEXT")
        print("rc: 2")
        print(f"missing_problem_text_count: {summary['missing_problem_text_count']}")
        return 2

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Machine-readable receipt (Worker Rule #13)
    print("status: T070_STAGE0_DEV100_PROVENANCE_DONE")
    print("rc: 0")
    print(f"calls: {summary['total_dialogues']}")
    print("failures: 0")
    print(f"integrity_checks_passed: {summary['integrity_checks_passed']}")
    print(f"missing_problem_text_count: {summary['missing_problem_text_count']}")
    if args.dev100_problems:
        print(f"dev100_problems_loaded: {summary['dev100_problems_loaded']}")
        print(f"dev100_problems_sha256: {summary['dev100_problems_sha256']}")
    for arm, info in sorted(summary["arms"].items()):
        fn = info["full_notes"]
        fd = info["final_draft"]
        print(
            f"arm_{arm}_full: n={info['n_dialogues']} denom={fn['denominator_eligible_units']} "
            f"hits={fn['tutor_prior_hits']} rate={fn['tutor_prior_rate']:.4f} "
            f"mask_tok_ratio={fn['masked_token_ratio']:.4f} "
            f"excl_prob={fn['excluded_problem_given']} excl_ord={fn['excluded_ordinals']} excl_const={fn['excluded_constants']} "
            f"ng5_denom={fn['ngram5_denominator']} ng5_hits={fn['ngram5_tutor_prior_hits']} "
            f"ng5_word_ratio={fn['ngram5_masked_word_ratio']:.4f}"
        )
        print(
            f"arm_{arm}_final: n={info['n_dialogues']} denom={fd['denominator_eligible_units']} "
            f"hits={fd['tutor_prior_hits']} rate={fd['tutor_prior_rate']:.4f} "
            f"mask_tok_ratio={fd['masked_token_ratio']:.4f} "
            f"excl_prob={fd['excluded_problem_given']} excl_ord={fd['excluded_ordinals']} excl_const={fd['excluded_constants']} "
            f"ng5_denom={fd['ngram5_denominator']} ng5_hits={fd['ngram5_tutor_prior_hits']} "
            f"ng5_word_ratio={fd['ngram5_masked_word_ratio']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
