"""T-081 problem list generator & strict source_id validator (Inbox #7 Item 2 + Inbox #8 Items 3, 4, 6).

Generates and verifies problem lists strictly by ``source_id`` set membership (NEVER by filename):
  1. ``stage1``: Rebuilds A7's exact T-053 split via ``build_examples`` -> ``split_train_val``
     (asserting 722 qualified problems & 1,226 qualified segments, reporting train/val counts,
     and verifying exact ``source_id`` match against T-053 ``val_full.jsonl`` if present),
     with zero overlap against A7 val, Dev-100, and Dev-500.
  2. ``stage3-dev500``: Dev-500 problems locked to ``2e670a0d...`` SHA-256 (500 unique IDs,
     903 self-built variants), strictly attaching T-023 bf16 pretest fields (``p_pre``, ``b``,
     ``n_correct_hybrid``, ``n_scored``, ``w``) to every variant (aborting on any missing variant),
     and building the true author track EXCLUSIVELY from ``paper_transfer`` variants.
  3. ``stage3-dev100-smoke``: Dev-100 problems with T-051 bf16+Qwen4 pretest attached strictly via
     ``attach_t051_pretest_strict`` (zero fallback).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t052.eval_dev100_4b import attach_t051_pretest_strict
from training.cs_bsp_t053.lossless_state_tail import DEFAULT_MISSING_TAIL_POLICY
from training.cs_bsp_t053.sft_data_27b import (
    DEFAULT_HISTORY_THINK,
    build_examples,
    split_train_val,
)
from training.routeA_reward.rasch import difficulty_from_solve_count
from training.routeA_reward.simple_reward import wnorm_weight
from training.t081_rft_r2.dev500_audit import LOCKED_DEV500_IDS_SHA256, sha256_file

EXPECTED_T053_QUALIFIED_PROBLEMS = 722
EXPECTED_T053_QUALIFIED_SEGMENTS = 1226
LOCKED_DEV500_AUTHOR_PROBLEMS = 394


def _write_jsonl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_paper_transfer_variant(v: Mapping[str, Any]) -> bool:
    """True iff the variant is marked ``paper_transfer`` in ``origin`` or ``generation_tier``."""
    origin = str(v.get("origin") or "").strip().lower()
    gen_tier = str(v.get("generation_tier") or "").strip().lower()
    return origin == "paper_transfer" or gen_tier == "paper_transfer"


def enrich_dev500_problems_from_t023(
    *,
    dev500_ids: Sequence[str],
    pool_by_sid: Mapping[str, Mapping[str, Any]],
    t023_by_sid_vid: Mapping[tuple[str, str], Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach T-023 bf16 pretest fields (``p_pre``, ``b``, ``n_correct_hybrid``, ``w``) to all Dev-500
    self-built variants and build the true author track ONLY from ``paper_transfer`` variants.

    Aborts immediately if ANY Dev-500 problem or variant is missing from T-023 or has ``n_scored <= 0``.
    """
    out_probs: list[dict[str, Any]] = []
    n_sb_total = 0
    n_paper_transfer_problems = 0
    n_paper_transfer_variants = 0
    missing_problems: list[str] = []
    missing_variants: list[tuple[str, str]] = []
    invalid_pretest: list[tuple[str, str, Any]] = []

    for sid in sorted(str(x).strip() for x in dev500_ids if str(x).strip()):
        raw_p = pool_by_sid.get(sid)
        if raw_p is None:
            missing_problems.append(sid)
            continue
        raw_vars = list(raw_p.get("selfbuilt_variants") or raw_p.get("variants") or [])
        if not raw_vars:
            missing_variants.append((sid, "<no_variants>"))
            continue

        enriched_sb: list[dict[str, Any]] = []
        paper_transfer_candidates: list[dict[str, Any]] = []
        for v in raw_vars:
            vid = str(v["variant_id"])
            trec = t023_by_sid_vid.get((sid, vid))
            if trec is None:
                missing_variants.append((sid, vid))
                continue
            n_scored = int(trec.get("n_scored", 0))
            if n_scored <= 0 or trec.get("n_correct_hybrid") is None:
                invalid_pretest.append((sid, vid, n_scored))
                continue
            n_corr = int(trec["n_correct_hybrid"])
            p_pre = float(n_corr) / float(n_scored)
            n_corr_16 = n_corr if n_scored == 16 else max(0, min(16, int(round(p_pre * 16.0))))
            _, b_val = difficulty_from_solve_count(n_corr_16, 16)
            w_val = wnorm_weight(n_corr_16)
            origin = str(trec.get("origin") or v.get("origin") or "")
            gen_tier = str(trec.get("generation_tier") or v.get("generation_tier") or "")

            ev = {
                **dict(v),
                "variant_id": vid,
                "problem": str(v.get("problem") or trec.get("problem") or ""),
                "answer": str(v.get("answer") or trec.get("answer") or ""),
                "n_scored_pretest": n_scored,
                "n_scored": n_scored,
                "n_correct_hybrid": n_corr_16,
                "p_pre": float(p_pre),
                "b": float(b_val),
                "w": float(w_val),
                "origin": origin,
                "generation_tier": gen_tier,
            }
            enriched_sb.append(ev)
            if is_paper_transfer_variant(ev):
                paper_transfer_candidates.append(ev)

        n_sb_total += len(enriched_sb)
        author_var: Optional[dict[str, Any]] = None
        if paper_transfer_candidates:
            paper_transfer_candidates.sort(key=lambda x: str(x["variant_id"]))
            chosen = paper_transfer_candidates[0]
            author_var = {
                **dict(chosen),
                "source_variant_id": str(chosen["variant_id"]),
                "variant_id": "author_transfer",
                "tier": "paper_transfer",
            }
            n_paper_transfer_problems += 1
            n_paper_transfer_variants += len(paper_transfer_candidates)

        out_probs.append(
            {
                **dict(raw_p),
                "source_id": sid,
                "selfbuilt_variants": enriched_sb,
                "author_variant": author_var,
            }
        )

    if missing_problems:
        raise KeyError(f"DEV500_MISSING_PROBLEMS: {len(missing_problems)} missing, e.g. {missing_problems[:5]}")
    if missing_variants:
        raise KeyError(f"DEV500_T023_MISSING_VARIANTS: {len(missing_variants)} missing, e.g. {missing_variants[:5]}")
    if invalid_pretest:
        raise ValueError(f"DEV500_T023_INVALID_PRETEST: {len(invalid_pretest)} invalid, e.g. {invalid_pretest[:5]}")

    stats = {
        "n_problems": len(out_probs),
        "n_selfbuilt_variants": n_sb_total,
        "n_paper_transfer_problems": n_paper_transfer_problems,
        "n_paper_transfer_variants_total": n_paper_transfer_variants,
    }
    return out_probs, stats


def verify_stage1_problem_ids(
    problem_ids: Sequence[str],
    *,
    a7_val_ids: Sequence[str],
    dev100_ids: Sequence[str],
    dev500_ids: Sequence[str],
    expected_count: Optional[int] = None,
) -> dict[str, Any]:
    """Hard-assert Stage 1 problem IDs have zero overlap with A7 val, Dev-100, and Dev-500."""
    p_set = {str(x).strip() for x in problem_ids if str(x).strip()}
    v_set = {str(x).strip() for x in a7_val_ids if str(x).strip()}
    d100 = {str(x).strip() for x in dev100_ids if str(x).strip()}
    d500 = {str(x).strip() for x in dev500_ids if str(x).strip()}

    errors: list[str] = []
    if len(p_set) != len(problem_ids):
        errors.append(f"duplicate_problem_ids: {len(problem_ids) - len(p_set)}")
    if expected_count is not None and len(p_set) != int(expected_count):
        errors.append(f"problem_count_mismatch: got {len(p_set)}, expected {expected_count}")
    if p_set & v_set:
        errors.append(f"overlap_with_a7_val: {len(p_set & v_set)}")
    if p_set & d100:
        errors.append(f"overlap_with_dev100: {len(p_set & d100)}")
    if p_set & d500:
        errors.append(f"overlap_with_dev500: {len(p_set & d500)}")
    if errors:
        raise ValueError("STAGE1_PROBLEM_LIST_INVALID: " + "; ".join(errors))
    return {
        "ok": True,
        "n_problems": len(p_set),
        "overlap_a7_val": 0,
        "overlap_dev100": 0,
        "overlap_dev500": 0,
    }


def verify_stage3_problem_ids(
    problems: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    dev100_ids: Optional[Sequence[str]] = None,
    dev500_ids: Optional[Sequence[str]] = None,
    expect_dev500_sb_variants: int = 903,
    expect_dev500_author_problems: Optional[int] = None,
) -> dict[str, Any]:
    """Verify Stage 3 problem list strictly by ``source_id`` set membership and required scoring fields."""
    sids = [str(p.get("source_id", "")).strip() for p in problems]
    sid_set = {x for x in sids if x}
    if len(sid_set) != len(problems):
        raise ValueError("duplicate_or_empty_source_id in Stage 3 problem list")

    # Verify required scoring fields (p_pre, b, n_correct_hybrid) on every self-built variant
    for p in problems:
        sid = str(p["source_id"])
        sb = p.get("selfbuilt_variants") or []
        if not sb:
            raise ValueError(f"Problem {sid} has 0 selfbuilt_variants")
        for v in sb:
            for req_k in ("variant_id", "problem", "answer", "p_pre", "b", "n_correct_hybrid"):
                if req_k not in v or v[req_k] is None:
                    raise KeyError(f"Missing required scoring field {req_k!r} on ({sid}, {v.get('variant_id')})")
        av = p.get("author_variant")
        if av is not None:
            for req_k in ("problem", "answer", "p_pre"):
                if req_k not in av or av[req_k] is None:
                    raise KeyError(f"Missing required author scoring field {req_k!r} on {sid}")

    d100 = {str(x).strip() for x in (dev100_ids or []) if str(x).strip()}
    d500 = {str(x).strip() for x in (dev500_ids or []) if str(x).strip()}

    if mode == "smoke":
        if not d100:
            raise ValueError("Stage 3 smoke requires allowed Dev-100 source_id set for ID verification")
        not_in_d100 = sid_set - d100
        if not_in_d100:
            raise ValueError(f"STAGE3_SMOKE_FORBIDDEN_IDS: {len(not_in_d100)} problem(s) not in Dev-100")
        if d500 and (sid_set & d500):
            raise ValueError(f"STAGE3_SMOKE_DEV500_COLLISION: {len(sid_set & d500)} problem(s) in Dev-500")
        return {
            "ok": True,
            "mode": "smoke",
            "n_problems": len(sid_set),
            "all_in_dev100": True,
            "overlap_dev500": 0,
        }

    # Formal full mode: strictly Dev-500 (500 IDs, 903 self-built variants, locked paper_transfer count)
    errors: list[str] = []
    if len(sid_set) != 500:
        errors.append(f"dev500_count_mismatch: got {len(sid_set)}, expected 500")
    if d500 and sid_set != d500:
        errors.append(
            f"dev500_id_set_mismatch: missing={len(d500 - sid_set)}, extra={len(sid_set - d500)}"
        )
    if d100 and (sid_set & d100):
        errors.append(f"dev500_dev100_overlap: {len(sid_set & d100)}")

    n_sb = sum(len(p.get("selfbuilt_variants") or []) for p in problems)
    n_au = sum(1 for p in problems if p.get("author_variant") is not None)
    if n_sb != int(expect_dev500_sb_variants):
        errors.append(f"selfbuilt_variant_count_mismatch: got {n_sb}, expected {expect_dev500_sb_variants}")
    if expect_dev500_author_problems is None or int(expect_dev500_author_problems) <= 0:
        errors.append(
            "author_paper_transfer_coverage_not_locked: run audit_dev500_paper_transfer on Pro 5000 and lock count first"
        )
    elif n_au != int(expect_dev500_author_problems):
        errors.append(f"author_problem_count_mismatch: got {n_au}, expected {expect_dev500_author_problems}")

    if errors:
        raise ValueError("STAGE3_DEV500_INVALID: " + "; ".join(errors))
    return {
        "ok": True,
        "mode": "full",
        "n_problems": len(sid_set),
        "n_selfbuilt_variants": n_sb,
        "n_author_problems": n_au,
    }


def build_stage1_problem_list(
    *,
    t052_synth_rows: Sequence[Mapping[str, Any]],
    clean_train_pool: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    teacher_prompt_tmpl: str,
    dev100_ids: Sequence[str],
    dev500_ids: Sequence[str],
    val_share: float = 0.05,
    seed: int = 42,
    max_seq_len: int = 16384,
    enforce_t053_counts: bool = True,
    expected_qualified_problems: int = EXPECTED_T053_QUALIFIED_PROBLEMS,
    expected_qualified_segments: int = EXPECTED_T053_QUALIFIED_SEGMENTS,
    t053_val_source_ids: Optional[Sequence[str]] = None,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Rebuild A7's exact T-053 split via ``build_examples`` -> ``split_train_val`` (Inbox #8 Item 4)."""
    examples, build_stats = build_examples(
        t052_synth_rows,
        tokenizer=tokenizer,
        teacher_prompt_tmpl=teacher_prompt_tmpl,
        missing_tail_policy=DEFAULT_MISSING_TAIL_POLICY,
        history_think=DEFAULT_HISTORY_THINK,
        max_seq_len=int(max_seq_len),
    )
    n_qual_probs = int(build_stats.get("problems_covered", 0))
    n_qual_segs = int(build_stats.get("segments_with_examples", 0))

    if enforce_t053_counts:
        if n_qual_probs != int(expected_qualified_problems):
            raise AssertionError(
                f"T053_QUALIFIED_PROBLEMS_MISMATCH: got {n_qual_probs}, expected {expected_qualified_problems}"
            )
        if n_qual_segs != int(expected_qualified_segments):
            raise AssertionError(
                f"T053_QUALIFIED_SEGMENTS_MISMATCH: got {n_qual_segs}, expected {expected_qualified_segments}"
            )

    train_ex, val_ex = split_train_val(examples, val_share=val_share, seed=seed)
    a7_train_sids = sorted({str(r["source_id"]) for r in train_ex})
    a7_val_sids = sorted({str(r["source_id"]) for r in val_ex})

    t053_val_matched: Optional[bool] = None
    t053_val_status = "uncompared_not_provided"
    if t053_val_source_ids is not None:
        ref_val_set = {str(x).strip() for x in t053_val_source_ids if str(x).strip()}
        if set(a7_val_sids) != ref_val_set:
            raise AssertionError(
                f"T053_VAL_SPLIT_MISMATCH: rebuilt={len(a7_val_sids)} ref={len(ref_val_set)} "
                f"missing={len(ref_val_set - set(a7_val_sids))} extra={len(set(a7_val_sids) - ref_val_set)}"
            )
        t053_val_matched = True
        t053_val_status = "matched"

    pool_by_sid = {str(p["source_id"]): dict(p) for p in clean_train_pool}
    missing = [s for s in a7_train_sids if s not in pool_by_sid]
    if missing:
        raise ValueError(f"Missing {len(missing)} A7 train source_ids in clean_train_pool")

    selected = [pool_by_sid[s] for s in a7_train_sids]
    check = verify_stage1_problem_ids(
        a7_train_sids,
        a7_val_ids=a7_val_sids,
        dev100_ids=dev100_ids,
        dev500_ids=dev500_ids,
    )
    meta = {
        **check,
        "a7_qualified_total_problems": n_qual_probs,
        "a7_qualified_total_segments": n_qual_segs,
        "a7_train_problems": len(a7_train_sids),
        "a7_val_problems_excluded": len(a7_val_sids),
        "t053_val_full_matched": t053_val_matched,
        "t053_val_full_status": t053_val_status,
        "n_t053_examples_built": len(examples),
    }
    return selected, a7_val_sids, meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-081 problem list generator & ID verifier (CPU only)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1", help="Rebuild T-053 A7 train split via build_examples -> split_train_val")
    p1.add_argument("--t052-synth-jsonl", required=True)
    p1.add_argument("--tokenizer-dir", required=True)
    p1.add_argument("--dev500-jsonl", required=True)
    p1.add_argument("--t053-val-jsonl", default="")
    p1.add_argument("--out-jsonl", required=True)
    p1.add_argument("--out-ids-json", required=True)

    p3 = sub.add_parser("stage3-dev500", help="Generate Stage 3 Dev-500 problem list (T-023 bf16 + paper_transfer)")
    p3.add_argument("--dev500-jsonl", required=True)
    p3.add_argument("--t023-jsonl", default="")
    p3.add_argument("--expected-author-problems", type=int, default=LOCKED_DEV500_AUTHOR_PROBLEMS)
    p3.add_argument("--out-jsonl", required=True)
    p3.add_argument("--out-ids-json", required=True)

    p3s = sub.add_parser("stage3-dev100-smoke", help="Generate Stage 3 Dev-100 smoke problem list with T-051 pretest")
    p3s.add_argument("--base", required=True)
    p3s.add_argument("--pretest-ckpt", default="")
    p3s.add_argument("--out-jsonl", required=True)
    p3s.add_argument("--out-ids-json", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "stage1":
        from transformers import AutoTokenizer
        from training.cs_bsp_t052.dataset_train_pool import load_clean_train_pool, load_parquet_problems
        from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template
        from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET

        synth_rows = [
            json.loads(ln)
            for ln in Path(args.t052_synth_jsonl).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        dev500_rows = [
            json.loads(ln)
            for ln in Path(args.dev500_jsonl).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        dev500_ids = [str(r["source_id"]) for r in dev500_rows]
        clean_pool, _ = load_clean_train_pool(verify_sha256=True)
        val_probs = load_parquet_problems(DEFAULT_T026_VAL_PARQUET, expected_sha256=None)
        dev100_ids = [str(p["source_id"]) for p in val_probs]
        tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True, trust_remote_code=False)
        tmpl, _ = load_author_teacher_prompt_template()

        t053_val_sids: Optional[list[str]] = None
        if args.t053_val_jsonl and Path(args.t053_val_jsonl).is_file():
            t053_val_sids = sorted(
                {
                    str(json.loads(ln)["source_id"])
                    for ln in Path(args.t053_val_jsonl).read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                }
            )

        selected, a7_val_ids, meta = build_stage1_problem_list(
            t052_synth_rows=synth_rows,
            clean_train_pool=clean_pool,
            tokenizer=tok,
            teacher_prompt_tmpl=tmpl,
            dev100_ids=dev100_ids,
            dev500_ids=dev500_ids,
            enforce_t053_counts=True,
            t053_val_source_ids=t053_val_sids,
        )
        sha = _write_jsonl_0600(Path(args.out_jsonl), selected)
        Path(args.out_ids_json).write_text(
            json.dumps(
                {
                    "problem_ids": [str(p["source_id"]) for p in selected],
                    "a7_val_ids": a7_val_ids,
                    "dev100_ids": dev100_ids,
                    "dev500_ids": dev500_ids,
                    "meta": meta,
                    "out_jsonl_sha256": sha,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        print("status: STAGE1_PROBLEMS_READY")
        print("rc: 0")
        print(f"a7_qualified_total_problems: {meta['a7_qualified_total_problems']}")
        print(f"a7_qualified_total_segments: {meta['a7_qualified_total_segments']}")
        print(f"a7_train_problems: {meta['a7_train_problems']}")
        print(f"a7_val_problems_excluded: {meta['a7_val_problems_excluded']}")
        print(f"t053_val_full_matched: {meta['t053_val_full_matched']}")
        print(f"t053_val_full_status: {meta['t053_val_full_status']}")
        print(f"out_jsonl_sha256: {sha}")
        return 0

    if args.cmd == "stage3-dev500":
        from training.cs_bsp_t051.dataset_and_pretest import load_t023_variant_meta_map
        from training.cs_bsp_t052.dataset_train_pool import load_clean_train_pool
        from training.routeA_train.prepare_parquet import DEFAULT_T023_JSONL, EXPECTED_T023_JSONL_SHA256

        d500_p = Path(args.dev500_jsonl)
        d500_sha = sha256_file(d500_p)
        if d500_sha != LOCKED_DEV500_IDS_SHA256:
            raise ValueError(f"dev500_ids.jsonl SHA-256 mismatch: {d500_sha} != {LOCKED_DEV500_IDS_SHA256}")
        d500_ids = [
            str(json.loads(ln)["source_id"])
            for ln in d500_p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        clean_pool, _ = load_clean_train_pool(verify_sha256=True)
        pool_by_sid = {str(p["source_id"]): dict(p) for p in clean_pool}
        t023_path = Path(args.t023_jsonl) if args.t023_jsonl else DEFAULT_T023_JSONL
        t023_map = load_t023_variant_meta_map(
            t023_path,
            expected_sha256=EXPECTED_T023_JSONL_SHA256 if not args.t023_jsonl else None,
        )

        out_probs, enrich_stats = enrich_dev500_problems_from_t023(
            dev500_ids=d500_ids,
            pool_by_sid=pool_by_sid,
            t023_by_sid_vid=t023_map,
        )
        exp_au = int(args.expected_author_problems) if int(args.expected_author_problems) > 0 else None
        meta = verify_stage3_problem_ids(
            out_probs,
            mode="full",
            dev500_ids=d500_ids,
            expect_dev500_author_problems=exp_au,
        )
        sha = _write_jsonl_0600(Path(args.out_jsonl), out_probs)
        Path(args.out_ids_json).write_text(
            json.dumps(
                {
                    "dev500_ids": sorted(d500_ids),
                    "dev500_ids_sha256": d500_sha,
                    "enrich_stats": enrich_stats,
                    "meta": meta,
                    "out_jsonl_sha256": sha,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        print("status: STAGE3_DEV500_PROBLEMS_READY")
        print("rc: 0")
        print(f"n_problems: {meta['n_problems']}")
        print(f"n_selfbuilt_variants: {meta['n_selfbuilt_variants']}")
        print(f"n_author_problems: {meta['n_author_problems']}")
        print(f"out_jsonl_sha256: {sha}")
        return 0

    if args.cmd == "stage3-dev100-smoke":
        from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
        from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
        from training.t049_test_sw.pretest import load_pretest_ckpt

        base_p = Path(args.base)
        pretest_p = (
            Path(args.pretest_ckpt)
            if args.pretest_ckpt
            else base_p / "runs" / "t051_cs_bsp_dev100_v1" / "pretest" / "pretest_ckpt.jsonl"
        )
        ds = load_t051_dev100_dataset(
            base=base_p,
            run_dir=Path(args.out_jsonl).parent,
            val_parquet=DEFAULT_T026_VAL_PARQUET,
            verify_sha256=True,
        )
        pretest_map = load_pretest_ckpt(pretest_p)
        probs, tier_counts = attach_t051_pretest_strict(ds["problems"], pretest_map)
        d100_ids = sorted(str(p["source_id"]) for p in probs)
        verify_stage3_problem_ids(probs, mode="smoke", dev100_ids=d100_ids)
        sha = _write_jsonl_0600(Path(args.out_jsonl), probs)
        Path(args.out_ids_json).write_text(
            json.dumps(
                {
                    "dev100_ids": d100_ids,
                    "pretest_ckpt": str(pretest_p),
                    "pretest_tier_counts": tier_counts,
                    "out_jsonl_sha256": sha,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        print("status: STAGE3_DEV100_SMOKE_READY")
        print("rc: 0")
        print(f"n_problems: {len(probs)}")
        print(f"out_jsonl_sha256: {sha}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
