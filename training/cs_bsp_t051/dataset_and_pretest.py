"""Dev-100 dataset loading, dev_hard46 classification, and bf16 + Qwen4 pretest for T-051.

Strict anti-leakage:
  - Reads ONLY Dev-100 (``val.parquet`` SHA ``9a6808ea...``), T-023 variant metadata,
    T-031 source pretest (for fixed ``dev_hard46`` IDs at tau=0.4, m=1.0), and
    author transfer lookup for those 100 dev problems.
  - Explicitly rejects any forbidden test-set paths.
  - All local files holding problem/response text are written mode ``0600``.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import assert_no_forbidden_test_paths
from training.headroom_test.author_overlap import check_author_overlap
from training.headroom_test.headroom_runner import load_val_problems
from training.routeA_reward.rasch import difficulty_from_solve_count
from training.routeA_reward.simple_reward import wnorm_weight
from training.routeA_train.prepare_parquet import (
    DEFAULT_T023_JSONL,
    EXPECTED_T023_JSONL_SHA256,
)
from training.routeA2_train.prepare_parquet import (
    DEFAULT_T026_VAL_PARQUET,
    EXPECTED_T026_VAL_PARQUET_SHA256,
)
from training.t049_test_sw.pretest import (
    AUTHOR_SOLVE_PROMPT,
    PRETEST_K_SAMPLES,
    PRETEST_MAX_TOKENS,
    PRETEST_TEMPERATURE,
    load_pretest_ckpt,
    run_bf16_pretest_async,
    summarize_pretest_vs_old,
)

DEFAULT_SOURCE_PRETEST_JSONL = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/"
    "t031_stage2_20261128_095549/source_pretest_measured.jsonl"
)
EXPECTED_SOURCE_PRETEST_SHA256 = (
    "a031276fe89069854a59f2782def149964ca5d52626b67f7648bce7f7f1e3702"
)

PRETEST_TIER_ORDER: tuple[str, ...] = ("easy", "moderate", "hard")
GEN_TIER_ORDER: tuple[str, ...] = ("easier", "nearby", "paper_transfer", "harder")


def classify_pretest_tier(p_pre: float) -> str:
    """Bucket variant difficulty by bf16+Qwen4 pretest solve rate (Easy/Moderate/Hard)."""
    if p_pre >= 0.625:
        return "easy"
    if p_pre >= 0.25:
        return "moderate"
    return "hard"


def map_gen_tier_to_3band(gen_tier: str) -> str:
    """Map T-023 generation_tier to 3 difficulty bands (easy/moderate/hard)."""
    t = (gen_tier or "").strip().lower()
    if t == "easier":
        return "easy"
    if t == "harder":
        return "hard"
    return "moderate"


def compute_smoothed_p_and_b(n_correct: int, n_scored: int = 16) -> tuple[float, float]:
    p = (float(n_correct) + 0.5) / (float(n_scored) + 1.0)
    b = math.log((1.0 - p) / p)
    return p, b


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source_pretest_map(
    path: Path = DEFAULT_SOURCE_PRETEST_JSONL,
    *,
    expected_sha256: Optional[str] = EXPECTED_SOURCE_PRETEST_SHA256,
) -> dict[str, dict[str, Any]]:
    assert_no_forbidden_test_paths([path])
    if expected_sha256:
        actual = _sha256_file(path)
        if actual != expected_sha256.strip().lower():
            raise ValueError(f"source_pretest_measured.jsonl SHA-256 mismatch: {actual}")
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            r = json.loads(raw)
            sid = str(r["source_id"])
            n_scored = int(r["n_scored"])
            n_correct = int(r["n_correct_hybrid"])
            p_orig, b_orig = compute_smoothed_p_and_b(n_correct, n_scored)
            out[sid] = {
                "source_id": sid,
                "n_correct": n_correct,
                "n_scored": n_scored,
                "p_orig": p_orig,
                "b_orig": b_orig,
            }
    return out


def load_t023_variant_meta_map(
    path: Path = DEFAULT_T023_JSONL,
    *,
    expected_sha256: Optional[str] = EXPECTED_T023_JSONL_SHA256,
) -> dict[tuple[str, str], dict[str, Any]]:
    assert_no_forbidden_test_paths([path])
    if expected_sha256:
        actual = _sha256_file(path)
        if actual != expected_sha256.strip().lower():
            raise ValueError(f"T-023 routeA_stage2_measured.jsonl SHA-256 mismatch: {actual}")
    out: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            sid = str(row["source_id"])
            for v in row.get("variants") or []:
                vid = str(v["variant_id"])
                n_hyb = int(v["n_correct_hybrid"])
                n_scored = int(v.get("n_scored", 16))
                p_var, b_var = compute_smoothed_p_and_b(n_hyb, n_scored)
                out[(sid, vid)] = {
                    "source_id": sid,
                    "variant_id": vid,
                    "origin": str(v.get("origin", "")),
                    "generation_tier": str(v.get("generation_tier", "")),
                    "n_correct_hybrid": n_hyb,
                    "n_scored": n_scored,
                    "p_var": p_var,
                    "b_var": b_var,
                }
    return out


def classify_dev_hard46(
    val_problems: Sequence[Mapping[str, Any]],
    source_pretest_map: Mapping[str, Mapping[str, Any]],
    t023_meta_map: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
    *,
    tau: float = 0.4,
    margin: float = 1.0,
    enforce_46: bool = True,
) -> dict[str, Any]:
    """Identify the exact T-031/T-045 46 hard dev problems (tau=0.4, margin=1.0)."""
    hard_ids: list[str] = []
    easy_ids: list[str] = []
    fallback_ids: list[str] = []

    for prob in val_problems:
        sid = str(prob["source_id"])
        if sid not in source_pretest_map:
            raise ValueError(f"source_id {sid} missing from source_pretest_map")
        sp = source_pretest_map[sid]
        p_orig = float(sp["p_orig"])
        b_orig = float(sp["b_orig"])

        delta_bs: list[float] = []
        for v in prob["variants"]:
            vid = str(v["variant_id"])
            n_hyb = int(v["n_correct_hybrid"])
            n_scored = 16
            if t023_meta_map is not None and (sid, vid) in t023_meta_map:
                n_scored = int(t023_meta_map[(sid, vid)]["n_scored"])
            _, b_var = compute_smoothed_p_and_b(n_hyb, n_scored)
            delta_bs.append(b_var - b_orig)

        if p_orig >= tau:
            if any(db >= margin for db in delta_bs):
                easy_ids.append(sid)
            else:
                fallback_ids.append(sid)
        else:
            if any(db <= -margin for db in delta_bs):
                hard_ids.append(sid)
            else:
                fallback_ids.append(sid)

    if enforce_46 and len(hard_ids) != 46:
        raise ValueError(
            f"Expected exactly 46 dev_hard46 problems at tau={tau}, margin={margin}, got {len(hard_ids)}"
        )
    return {
        "hard_ids": hard_ids,
        "easy_ids": easy_ids,
        "fallback_ids": fallback_ids,
        "counts": {
            "hard": len(hard_ids),
            "easy": len(easy_ids),
            "fallback": len(fallback_ids),
            "total": len(val_problems),
        },
    }


def resolve_author_transfer_lookup(
    *,
    base: Path,
    val_parquet: Path,
    run_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Resolve Dev-100 author transfer lookup (read-only cache fallback or check_author_overlap)."""
    assert_no_forbidden_test_paths([base, val_parquet, run_dir])
    local_lookup = run_dir / "author_transfer_lookup.json"
    if local_lookup.is_file():
        return json.loads(local_lookup.read_text(encoding="utf-8"))

    # Check read-only existing Dev-100 lookups from prior dev runs (T-045 / T-038 / T-042)
    ro_candidates = [
        base / "runs" / "t045_ladder_dev46" / "author_transfer_lookup.json",
        base / "runs" / "t038_stage3_full_20261203_233618" / "author_transfer_lookup.json",
        base / "runs" / "t042_probe_c_dev100" / "author_transfer_lookup.json",
    ]
    for cand in ro_candidates:
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict) and len(data) >= 95:
                # Copy privately (0600) into our run_dir for self-containment
                run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                fd = os.open(local_lookup, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
                return data

    # Build from local author_prepared parquet (and HF train cache if needed)
    check_author_overlap(
        dev_val_parquet=val_parquet,
        author_val_parquet=base / "data" / "author_prepared" / "val.parquet",
        author_train_parquet=base / "data" / "author_prepared" / "train.parquet",
        load_hf_train=True,
        lookup_out=local_lookup,
    )
    os.chmod(local_lookup, 0o600)
    return json.loads(local_lookup.read_text(encoding="utf-8"))


def load_t051_dev100_dataset(
    *,
    base: Path,
    run_dir: Path,
    val_parquet: Path = DEFAULT_T026_VAL_PARQUET,
    t023_jsonl: Path = DEFAULT_T023_JSONL,
    source_pretest_jsonl: Path = DEFAULT_SOURCE_PRETEST_JSONL,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Load Dev-100 problems + self-built variants + author transfer + dev_hard46 IDs."""
    assert_no_forbidden_test_paths([base, run_dir, val_parquet, t023_jsonl, source_pretest_jsonl])

    val_rows, val_meta = load_val_problems(
        val_parquet, num_problems=100, seed=42, verify_sha256=verify_sha256
    )
    source_pretest_map = load_source_pretest_map(
        source_pretest_jsonl,
        expected_sha256=EXPECTED_SOURCE_PRETEST_SHA256 if verify_sha256 else None,
    )
    t023_meta_map = load_t023_variant_meta_map(
        t023_jsonl,
        expected_sha256=EXPECTED_T023_JSONL_SHA256 if verify_sha256 else None,
    )
    hard46_info = classify_dev_hard46(
        val_rows,
        source_pretest_map,
        t023_meta_map,
        tau=0.4,
        margin=1.0,
        enforce_46=True,
    )
    hard46_set = set(hard46_info["hard_ids"])
    author_lookup = resolve_author_transfer_lookup(
        base=base, val_parquet=val_parquet, run_dir=run_dir
    )

    problems: list[dict[str, Any]] = []
    n_self_vars = 0
    n_author_vars = 0
    gen_tier_counts: dict[str, int] = {}

    for row in val_rows:
        sid = str(row["source_id"])
        sb_vars: list[dict[str, Any]] = []
        for v in row["variants"]:
            vid = str(v["variant_id"])
            tm = t023_meta_map.get((sid, vid), {})
            g_tier = str(tm.get("generation_tier") or v.get("generation_tier") or "nearby")
            origin = str(tm.get("origin") or v.get("origin") or "")
            gen_tier_counts[g_tier] = gen_tier_counts.get(g_tier, 0) + 1
            n_hyb_old = int(v["n_correct_hybrid"])
            p_pre_old = float(v["p_pre"])
            sb_vars.append(
                {
                    "variant_id": vid,
                    "problem": str(v["problem"]),
                    "answer": str(v["answer"]),
                    "old_n_correct": n_hyb_old,
                    "old_p_pre": p_pre_old,
                    "generation_tier": g_tier,
                    "gen_tier_3band": map_gen_tier_to_3band(g_tier),
                    "origin": origin,
                    "tier": g_tier,
                }
            )
        n_self_vars += len(sb_vars)

        auth_entry = author_lookup.get(sid)
        author_var: Optional[dict[str, Any]] = None
        if auth_entry is not None and str(auth_entry.get("transfer_problem") or "").strip():
            old_ap = float(auth_entry["pre_solve_rate_transfer_problem"])
            author_var = {
                "variant_id": "author_transfer",
                "tier": "author",
                "problem": str(auth_entry["transfer_problem"]),
                "answer": str(auth_entry["transfer_answer"]),
                "old_p_pre": old_ap,
                "old_n_correct": max(0, min(16, int(round(old_ap * 16.0)))),
            }
            n_author_vars += 1

        problems.append(
            {
                "row_idx": int(row["row_idx"]),
                "source_id": sid,
                "is_hard46": sid in hard46_set,
                "problem": str(row["problem"]),
                "answer": str(row["answer"]),
                "selfbuilt_variants": sb_vars,
                "author_variant": author_var,
            }
        )

    return {
        "problems": problems,
        "hard46_ids": list(hard46_info["hard_ids"]),
        "hard46_counts": hard46_info["counts"],
        "val_meta": val_meta,
        "stats": {
            "num_problems": len(problems),
            "num_hard46": len(hard46_info["hard_ids"]),
            "num_selfbuilt_variants": n_self_vars,
            "num_author_variants": n_author_vars,
            "total_pretest_items": n_self_vars + n_author_vars,
            "generation_tier_counts": dict(sorted(gen_tier_counts.items())),
        },
    }


def build_t051_pretest_items(problems: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build deterministic pretest item list (all self-built variants + author transfer)."""
    items: list[dict[str, Any]] = []
    for prob in problems:
        sid = str(prob["source_id"])
        for v in prob["selfbuilt_variants"]:
            items.append(
                {
                    "source_id": sid,
                    "variant_id": str(v["variant_id"]),
                    "line": "selfbuilt",
                    "tier": str(v.get("generation_tier") or v.get("tier") or "unknown"),
                    "problem": str(v["problem"]),
                    "answer": str(v["answer"]),
                    "old_p_pre": float(v["old_p_pre"]),
                    "old_n_correct": int(v["old_n_correct"]),
                }
            )
        av = prob.get("author_variant")
        if av is not None:
            items.append(
                {
                    "source_id": sid,
                    "variant_id": "author_transfer",
                    "line": "author",
                    "tier": "author",
                    "problem": str(av["problem"]),
                    "answer": str(av["answer"]),
                    "old_p_pre": float(av["old_p_pre"]),
                    "old_n_correct": int(av.get("old_n_correct", round(float(av["old_p_pre"]) * 16))),
                }
            )
    return items


def apply_t051_pretest_weights(
    problems: Sequence[Mapping[str, Any]],
    pretest_records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Attach new bf16+Qwen4 pretest p_pre, n_correct_hybrid, b, w, and pretest_tier."""
    by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for rec in pretest_records:
        key = (str(rec["source_id"]), str(rec["variant_id"]))
        if key in by_key:
            raise ValueError(f"Duplicate pretest record for {key}")
        by_key[key] = rec

    pretest_tier_counts: dict[str, int] = {t: 0 for t in PRETEST_TIER_ORDER}
    enriched: list[dict[str, Any]] = []

    for prob in problems:
        sid = str(prob["source_id"])
        new_sb: list[dict[str, Any]] = []
        for v in prob["selfbuilt_variants"]:
            vid = str(v["variant_id"])
            pt = by_key.get((sid, vid))
            if pt is None:
                raise ValueError(f"Missing bf16+Qwen4 pretest record for ({sid}, {vid})")
            n_scored = int(pt["n_scored"])
            if n_scored <= 0:
                raise ValueError(f"Invalid pretest n_scored={n_scored} for ({sid}, {vid})")
            n_corr = int(pt["n_correct"])
            p_pre = float(n_corr) / float(n_scored)
            n_corr_16 = (
                n_corr if n_scored == 16 else max(0, min(16, int(round(p_pre * 16.0))))
            )
            _, b_val = difficulty_from_solve_count(n_corr_16, 16)
            w_val = wnorm_weight(n_corr_16)
            pt_tier = classify_pretest_tier(p_pre)
            pretest_tier_counts[pt_tier] += 1
            new_sb.append(
                {
                    **dict(v),
                    "n_scored_pretest": n_scored,
                    "n_correct_hybrid": n_corr_16,
                    "p_pre": float(p_pre),
                    "b": float(b_val),
                    "w": float(w_val),
                    "pretest_tier": pt_tier,
                }
            )

        av = prob.get("author_variant")
        new_av: Optional[dict[str, Any]] = None
        if av is not None:
            pt_a = by_key.get((sid, "author_transfer"))
            if pt_a is None:
                raise ValueError(f"Missing bf16+Qwen4 pretest record for author ({sid})")
            n_scored_a = int(pt_a["n_scored"])
            if n_scored_a <= 0:
                raise ValueError(f"Invalid author pretest n_scored={n_scored_a} for {sid}")
            n_corr_a = int(pt_a["n_correct"])
            p_pre_a = float(n_corr_a) / float(n_scored_a)
            n_corr_a16 = (
                n_corr_a
                if n_scored_a == 16
                else max(0, min(16, int(round(p_pre_a * 16.0))))
            )
            new_av = {
                **dict(av),
                "n_scored_pretest": n_scored_a,
                "n_correct_hybrid": n_corr_a16,
                "p_pre": float(p_pre_a),
            }

        enriched.append(
            {
                **dict(prob),
                "selfbuilt_variants": new_sb,
                "author_variant": new_av,
            }
        )

    return enriched, pretest_tier_counts
