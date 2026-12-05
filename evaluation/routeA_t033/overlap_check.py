#!/usr/bin/env python3
"""T-041: CPU-only overlap check between test sets and training datasets + conditional T-040 split recompute.

Data zone: YELLOW.
Privacy guarantee:
  - NEVER prints or writes problem statements, answers, or dialogue text anywhere.
  - Summary JSON/TXT and stdout contain ONLY counts, rates, bootstrap statistics, file names, and SHA-256 digests.
  - Individual matched IDs / source_id lists are stored ONLY inside out_dir with 0600 permissions (no problem text).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import types
import unicodedata
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "paired_gain"))

import analyze_t040_step4 as t40  # noqa: E402
import analyze_t033_stage3 as s3  # noqa: E402
import analyze_author494_split_t033 as sp  # noqa: E402

# Exact T-023 / T-038 (author_overlap.py) normalization
LATEX_SPACE_RE = re.compile(
    r"\\(?:qquad|quad|enspace|thinspace|medspace|thickspace|,|;|:|!|[ \t])"
    r"|\\hspace\*?\{[^}]*\}"
    r"|~"
)
WHITESPACE_RE = re.compile(r"\s+")

NGRAM_N = 5
JACCARD_NUM = 4
JACCARD_DEN = 5  # 4 / 5 == 0.8 exact
SEEN_5PCT_MIN_COUNT = 25  # 24/499 = 4.81% (<5%), 25/499 = 5.01% (>=5%)

EXPECTED_SHA256_PREFIX = {
    "A_t017_train": "f31edcf7",
    "B_t017_val": "56c89d32",
}

RECOMPUTE_COMPS = (
    "a2-a_group",
    "route_a-a_group",
    "a2-route_a",
    "a_group-base",
)


def normalize_problem_text(text: str) -> str:
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = LATEX_SPACE_RE.sub("", normalized)
    normalized = WHITESPACE_RE.sub("", normalized)
    return normalized


def problem_text_hash(text: str) -> str:
    return hashlib.sha256(normalize_problem_text(text).encode("utf-8")).hexdigest()


def char_ngrams(norm_text: str, n: int = NGRAM_N) -> frozenset[str]:
    if not norm_text:
        return frozenset()
    if len(norm_text) < n:
        return frozenset((norm_text,))
    return frozenset(norm_text[i : i + n] for i in range(len(norm_text) - n + 1))


def jaccard_score(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    union = len(a) + len(b) - inter
    return inter / union


def jaccard_ge(
    a: frozenset[str],
    b: frozenset[str],
    num: int = JACCARD_NUM,
    den: int = JACCARD_DEN,
) -> bool:
    """Exact comparison |a ∩ b| / |a ∪ b| >= num / den without floating-point rounding error."""
    if not a or not b:
        return False
    la, lb = len(a), len(b)
    if la * den < lb * num or lb * den < la * num:
        return False
    inter = len(a & b)
    union = la + lb - inter
    return inter * den >= union * num


def _prefix_len(size: int, num: int = JACCARD_NUM, den: int = JACCARD_DEN) -> int:
    """Exact prefix length p = L - ceil(L * num / den) + 1 for symmetric prefix filtering."""
    if size <= 0:
        return 0
    min_inter = (size * num + den - 1) // den
    return size - min_inter + 1


def _parse_extra_info(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        return json.loads(raw)
    return {}


def _as_nonempty_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and val != val:  # NaN
        return ""
    return str(val).strip()


class RightDatasetIndex:
    """Exact hash + exact symmetric-prefix-filtered 5-gram Jaccard >= 0.8 index over a right-side corpus."""

    def __init__(
        self,
        name: str,
        records: Iterable[tuple[str, str, str]],
        *,
        num: int = JACCARD_NUM,
        den: int = JACCARD_DEN,
    ) -> None:
        """``records`` yields ``(row_id, role, raw_text)`` where ``role`` in {'orig', 'variant'}."""
        self.name = name
        self.num = num
        self.den = den

        norm_to_uid: dict[str, int] = {}
        self.hashes: list[str] = []
        self.ngrams: list[frozenset[str]] = []
        self.has_orig: list[bool] = []
        self.has_variant: list[bool] = []
        self.row_refs: list[list[tuple[str, str]]] = []
        self.hash_to_uid: dict[str, int] = {}

        n_orig_entries = 0
        n_variant_entries = 0
        for row_id, role, raw_text in records:
            if role not in ("orig", "variant"):
                raise ValueError(f"Invalid role: {role}")
            norm = normalize_problem_text(raw_text)
            if not norm:
                continue
            if role == "orig":
                n_orig_entries += 1
            else:
                n_variant_entries += 1
            uid = norm_to_uid.get(norm)
            if uid is None:
                uid = len(self.hashes)
                h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
                norm_to_uid[norm] = uid
                self.hashes.append(h)
                self.ngrams.append(char_ngrams(norm))
                self.has_orig.append(role == "orig")
                self.has_variant.append(role == "variant")
                self.row_refs.append([(row_id, role)])
                self.hash_to_uid[h] = uid
            else:
                if role == "orig":
                    self.has_orig[uid] = True
                else:
                    self.has_variant[uid] = True
                if len(self.row_refs[uid]) < 16:
                    self.row_refs[uid].append((row_id, role))

        self.n_orig_entries = n_orig_entries
        self.n_variant_entries = n_variant_entries
        self.n_unique_texts = len(self.hashes)

        # Global rarest-first token order for exact symmetric prefix filtering
        df_counter: Counter[str] = Counter()
        for gset in self.ngrams:
            df_counter.update(gset)
        ordered_tokens = sorted(df_counter.keys(), key=lambda g: (df_counter[g], g))
        self.token_rank: dict[str, int] = {g: rank for rank, g in enumerate(ordered_tokens)}

        self.inverted: dict[str, list[int]] = defaultdict(list)
        for uid, gset in enumerate(self.ngrams):
            if not gset:
                continue
            ranked = sorted(gset, key=self.token_rank.__getitem__)
            plen = _prefix_len(len(ranked), self.num, self.den)
            for tok in ranked[:plen]:
                self.inverted[tok].append(uid)

    def query(self, raw_text: str) -> dict[str, Any]:
        norm = normalize_problem_text(raw_text)
        if not norm:
            return {
                "exact_hit": False,
                "exact_right_orig": False,
                "exact_right_variant": False,
                "approx_hit": False,
                "approx_right_orig": False,
                "approx_right_variant": False,
                "max_jaccard": 0.0,
                "matched_uids": set(),
                "matched_refs": [],
            }
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        exact_uid = self.hash_to_uid.get(h)
        exact_hit = exact_uid is not None
        exact_orig = self.has_orig[exact_uid] if exact_uid is not None else False
        exact_var = self.has_variant[exact_uid] if exact_uid is not None else False

        qset = char_ngrams(norm)
        lq = len(qset)
        ranked_q = sorted(qset, key=lambda g: self.token_rank.get(g, -1))
        plen_q = _prefix_len(lq, self.num, self.den)

        cand_uids: set[int] = set()
        for tok in ranked_q[:plen_q]:
            postings = self.inverted.get(tok)
            if postings:
                cand_uids.update(postings)

        approx_orig = False
        approx_var = False
        approx_hit = False
        max_j = 0.0
        matched_uids: set[int] = set()
        matched_refs: list[dict[str, Any]] = []

        for uid in sorted(cand_uids):
            rset = self.ngrams[uid]
            if jaccard_ge(qset, rset, self.num, self.den):
                j = jaccard_score(qset, rset)
                approx_hit = True
                matched_uids.add(uid)
                if self.has_orig[uid]:
                    approx_orig = True
                if self.has_variant[uid]:
                    approx_var = True
                if j > max_j:
                    max_j = j
                if len(matched_refs) < 16:
                    matched_refs.append(
                        {
                            "right_hash_prefix": self.hashes[uid][:12],
                            "is_exact": (uid == exact_uid),
                            "jaccard": round(j, 6),
                            "right_orig": self.has_orig[uid],
                            "right_variant": self.has_variant[uid],
                            "row_refs": self.row_refs[uid][:5],
                        }
                    )

        return {
            "exact_hit": exact_hit,
            "exact_right_orig": exact_orig,
            "exact_right_variant": exact_var,
            "approx_hit": approx_hit,
            "approx_right_orig": approx_orig,
            "approx_right_variant": approx_var,
            "max_jaccard": round(max_j, 6),
            "matched_uids": matched_uids,
            "matched_refs": matched_refs,
        }


def brute_force_approx_hashes(
    query_text: str,
    right_texts: list[str],
    num: int = JACCARD_NUM,
    den: int = JACCARD_DEN,
) -> set[str]:
    """Reference brute-force O(N) matcher used in unit tests to verify exact prefix-index equivalence."""
    qnorm = normalize_problem_text(query_text)
    if not qnorm:
        return set()
    qset = char_ngrams(qnorm)
    hits: set[str] = set()
    for rtext in right_texts:
        rnorm = normalize_problem_text(rtext)
        if not rnorm:
            continue
        if jaccard_ge(qset, char_ngrams(rnorm), num, den):
            hits.add(hashlib.sha256(rnorm.encode("utf-8")).hexdigest())
    return hits


def load_selfbuilt_left(bundle_dir: Path, *, require_exact_totals: bool = True) -> dict[str, Any]:
    loaded = s3.M["ib"].load_and_verify_bundle(bundle_dir, require_exact_totals=require_exact_totals)
    orig_by_sid: dict[str, str] = {}
    inconsistent_sids: set[str] = set()
    variant_items: list[dict[str, Any]] = []

    for entry in loaded["eligible"]:
        sid = str(entry["source_id"]).strip()
        diff = str(entry["difficulty"])
        row = entry["row"]
        p_orig = _as_nonempty_str(row.get("problem"))
        p_trans = _as_nonempty_str(row.get("transfer_problem"))
        if sid not in orig_by_sid:
            orig_by_sid[sid] = p_orig
        elif normalize_problem_text(orig_by_sid[sid]) != normalize_problem_text(p_orig):
            inconsistent_sids.add(sid)
        variant_items.append(
            {
                "item_id": f"{diff}:{sid}",
                "source_id": sid,
                "difficulty": diff,
                "text": p_trans,
            }
        )

    orig_items = [
        {"item_id": sid, "source_id": sid, "difficulty": None, "text": orig_by_sid[sid]}
        for sid in sorted(orig_by_sid.keys())
    ]
    return {
        "name": "selfbuilt",
        "n_orig": len(orig_items),
        "n_variants": len(variant_items),
        "n_orig_inconsistent_sources": len(inconsistent_sids),
        "orig_items": orig_items,
        "variant_items": variant_items,
    }


def load_author494_left(parquet_path: Path) -> dict[str, Any]:
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    orig_items: list[dict[str, Any]] = []
    variant_items: list[dict[str, Any]] = []
    has_ei = "extra_info" in df.columns
    for idx in range(len(df)):
        row = df.iloc[idx]
        ei = _parse_extra_info(row["extra_info"]) if has_ei else {}
        p_orig = _as_nonempty_str(ei.get("problem") if ei.get("problem") is not None else row.get("problem"))
        p_trans = _as_nonempty_str(
            ei.get("transfer_problem") if ei.get("transfer_problem") is not None else row.get("transfer_problem")
        )
        rid = str(ei.get("source_id") if ei.get("source_id") is not None else idx)
        orig_items.append({"item_id": f"row_{idx}", "source_id": rid, "difficulty": None, "text": p_orig})
        variant_items.append({"item_id": f"row_{idx}", "source_id": rid, "difficulty": None, "text": p_trans})

    return {
        "name": "author494",
        "sha256": sp.sha256_file(parquet_path),
        "n_orig": len(orig_items),
        "n_variants": len(variant_items),
        "orig_items": orig_items,
        "variant_items": variant_items,
    }


def extract_right_parquet_records(parquet_path: Path) -> tuple[list[tuple[str, str, str]], dict[str, Any]]:
    """Extract (row_id, role, text) for every row's orig problem and ALL variants."""
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    has_ei = "extra_info" in df.columns
    records: list[tuple[str, str, str]] = []
    n_orig_rows = 0
    n_variant_texts = 0

    for idx in range(len(df)):
        row = df.iloc[idx]
        ei = _parse_extra_info(row["extra_info"]) if has_ei else {}
        row_id = str(ei.get("source_id") if ei.get("source_id") is not None else idx)

        p_orig = _as_nonempty_str(ei.get("problem") if ei.get("problem") is not None else row.get("problem"))
        if p_orig:
            n_orig_rows += 1
            records.append((row_id, "orig", p_orig))

        seen_var_norms: set[str] = set()
        raw_tp = ei.get("transfer_problem") if ei.get("transfer_problem") is not None else row.get("transfer_problem")
        tp = _as_nonempty_str(raw_tp)
        if tp:
            nv = normalize_problem_text(tp)
            if nv and nv not in seen_var_norms:
                seen_var_norms.add(nv)
                n_variant_texts += 1
                records.append((row_id, "variant", tp))

        raw_vars = ei.get("variants")
        if raw_vars is None and "variants" in df.columns:
            raw_vars = row.get("variants")
        if isinstance(raw_vars, str) and raw_vars.strip():
            raw_vars = json.loads(raw_vars)
        if isinstance(raw_vars, list):
            for v in raw_vars:
                if isinstance(v, dict):
                    vp = _as_nonempty_str(v.get("problem"))
                    if vp:
                        nv = normalize_problem_text(vp)
                        if nv and nv not in seen_var_norms:
                            seen_var_norms.add(nv)
                            n_variant_texts += 1
                            records.append((row_id, "variant", vp))

    meta = {
        "file": parquet_path.name,
        "sha256": sp.sha256_file(parquet_path),
        "rows": int(len(df)),
        "orig_texts": n_orig_rows,
        "variant_texts": n_variant_texts,
    }
    return records, meta


def _summarize_bucket(items: list[dict[str, Any]], rindex: RightDatasetIndex) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    def _empty_stat() -> dict[str, int]:
        return {
            "left_total": len(items),
            "matched_left": 0,
            "matched_right_orig": 0,
            "matched_right_variant": 0,
            "matched_right_both": 0,
            "matched_right_orig_only": 0,
            "matched_right_variant_only": 0,
        }

    st_exact = _empty_stat()
    st_approx = _empty_stat()
    st_any = _empty_stat()
    hit_records: list[dict[str, Any]] = []

    for it in items:
        q = rindex.query(it["text"])
        for st, hit_k, o_k, v_k in (
            (st_exact, "exact_hit", "exact_right_orig", "exact_right_variant"),
            (st_approx, "approx_hit", "approx_right_orig", "approx_right_variant"),
        ):
            if q[hit_k]:
                st["matched_left"] += 1
                ro, rv = bool(q[o_k]), bool(q[v_k])
                if ro:
                    st["matched_right_orig"] += 1
                if rv:
                    st["matched_right_variant"] += 1
                if ro and rv:
                    st["matched_right_both"] += 1
                elif ro:
                    st["matched_right_orig_only"] += 1
                elif rv:
                    st["matched_right_variant_only"] += 1

        any_hit = bool(q["exact_hit"] or q["approx_hit"])
        if any_hit:
            ro = bool(q["exact_right_orig"] or q["approx_right_orig"])
            rv = bool(q["exact_right_variant"] or q["approx_right_variant"])
            st_any["matched_left"] += 1
            if ro:
                st_any["matched_right_orig"] += 1
            if rv:
                st_any["matched_right_variant"] += 1
            if ro and rv:
                st_any["matched_right_both"] += 1
            elif ro:
                st_any["matched_right_orig_only"] += 1
            elif rv:
                st_any["matched_right_variant_only"] += 1
            hit_records.append(
                {
                    "item_id": it["item_id"],
                    "source_id": it["source_id"],
                    "difficulty": it["difficulty"],
                    "exact_hit": q["exact_hit"],
                    "approx_hit": q["approx_hit"],
                    "right_orig": ro,
                    "right_variant": rv,
                    "max_jaccard": q["max_jaccard"],
                    "matched_refs": q["matched_refs"],
                }
            )

    return {"exact": st_exact, "approx": st_approx, "any": st_any}, hit_records


def evaluate_left_vs_right(left: dict[str, Any], rindex: RightDatasetIndex) -> tuple[dict[str, Any], dict[str, Any]]:
    counts: dict[str, Any] = {}
    private_hits: dict[str, Any] = {}

    c_orig, h_orig = _summarize_bucket(left["orig_items"], rindex)
    counts["orig"] = c_orig
    private_hits["orig"] = h_orig

    c_var, h_var = _summarize_bucket(left["variant_items"], rindex)
    counts["variant_all"] = c_var
    private_hits["variant_all"] = h_var

    if left["name"] == "selfbuilt":
        for tier in t40.TIERS:
            tier_items = [it for it in left["variant_items"] if it["difficulty"] == tier]
            ct, _ = _summarize_bucket(tier_items, rindex)
            counts[f"variant_{tier}"] = ct

    return counts, private_hits


def _resolve_default_official_train(base: Path) -> Path:
    candidates = [
        base / "data" / "official_5d7529f0" / "data" / "train-00000-of-00001.parquet",
        base / "official_5d7529f0" / "data" / "train-00000-of-00001.parquet",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def _write_private_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.chmod(path, 0o600)


def _extract_recompute_block(sb_res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_entries": sb_res["n_entries"],
        "n_sources": sb_res.get("n_sources"),
        "graded": sb_res["graded"],
        "raw_main": {},
    }
    for comp in RECOMPUTE_COMPS:
        if comp in sb_res["raw_main"]:
            out["raw_main"][comp] = sb_res["raw_main"][comp]
    return out


def run_overlap_pipeline(
    *,
    base: Path,
    out_dir: Path,
    bundle_dir: Path,
    author494_parquet: Path,
    t017_train_parquet: Path,
    t017_val_parquet: Path,
    official_train_parquet: Path,
    our_train_parquet: Path,
    our_val_parquet: Path,
    v3_dir: Path | None = None,
    a2_sb_dir: Path | None = None,
    t033_sb_dir: Path | None = None,
    t021_dir: Path | None = None,
    t019_csv: Path | None = None,
    require_exact_bundle_totals: bool = True,
    assert_t040_repro: bool = True,
    seen_5pct_min_count: int = SEEN_5PCT_MIN_COUNT,
) -> tuple[dict[str, Any], list[str], int]:
    out_dir.mkdir(parents=True, exist_ok=False)
    if v3_dir is not None:
        s3.load_frozen(v3_dir)

    sb_left = load_selfbuilt_left(bundle_dir, require_exact_totals=require_exact_bundle_totals)
    a4_left = load_author494_left(author494_parquet)

    right_specs = [
        ("A_t017_train", t017_train_parquet),
        ("B_t017_val", t017_val_parquet),
        ("C_official_train", official_train_parquet),
        ("D_our_train", our_train_parquet),
        ("D_our_val", our_val_parquet),
    ]

    right_records: dict[str, list[tuple[str, str, str]]] = {}
    right_meta: dict[str, dict[str, Any]] = {}
    right_indices: dict[str, RightDatasetIndex] = {}

    for rname, rpath in right_specs:
        if not rpath.is_file():
            raise FileNotFoundError(f"Missing right-side dataset {rname}: {rpath}")
        recs, meta = extract_right_parquet_records(rpath)
        exp_pref = EXPECTED_SHA256_PREFIX.get(rname)
        if exp_pref is not None:
            meta["expected_sha256_prefix"] = exp_pref
            meta["sha256_prefix_ok"] = meta["sha256"].startswith(exp_pref)
        right_records[rname] = recs
        right_meta[rname] = meta
        right_indices[rname] = RightDatasetIndex(rname, recs)

    ab_recs = [(f"A:{rid}", role, txt) for rid, role, txt in right_records["A_t017_train"]] + [
        (f"B:{rid}", role, txt) for rid, role, txt in right_records["B_t017_val"]
    ]
    d_all_recs = [(f"Dtr:{rid}", role, txt) for rid, role, txt in right_records["D_our_train"]] + [
        (f"Dva:{rid}", role, txt) for rid, role, txt in right_records["D_our_val"]
    ]
    right_indices["AB_t017_combined"] = RightDatasetIndex("AB_t017_combined", ab_recs)
    right_indices["D_our_all"] = RightDatasetIndex("D_our_all", d_all_recs)

    right_order = [
        "A_t017_train",
        "B_t017_val",
        "AB_t017_combined",
        "C_official_train",
        "D_our_train",
        "D_our_val",
        "D_our_all",
    ]

    matrix: dict[str, dict[str, Any]] = {"selfbuilt": {}, "author494": {}}
    private_hits: dict[str, dict[str, Any]] = {"selfbuilt": {}, "author494": {}}

    for left_obj in (sb_left, a4_left):
        lname = left_obj["name"]
        for rname in right_order:
            cnt, ph = evaluate_left_vs_right(left_obj, right_indices[rname])
            matrix[lname][rname] = cnt
            private_hits[lname][rname] = ph

    author494_unexpected = 0
    for rname in ("A_t017_train", "B_t017_val", "C_official_train", "D_our_train", "D_our_val"):
        author494_unexpected += matrix["author494"][rname]["orig"]["any"]["matched_left"]
        author494_unexpected += matrix["author494"][rname]["variant_all"]["any"]["matched_left"]

    our_d_unexpected = 0
    for lname in ("selfbuilt", "author494"):
        for rname in ("D_our_train", "D_our_val"):
            our_d_unexpected += matrix[lname][rname]["orig"]["any"]["matched_left"]
            our_d_unexpected += matrix[lname][rname]["variant_all"]["any"]["matched_left"]

    unexpected_stop = (author494_unexpected > 0) or (our_d_unexpected > 0)

    ab_orig_hits = private_hits["selfbuilt"]["AB_t017_combined"]["orig"]
    seen_sids = sorted({h["source_id"] for h in ab_orig_hits})
    seen_sids_exact = sorted({h["source_id"] for h in ab_orig_hits if h["exact_hit"]})
    seen_sids_approx_only = sorted({h["source_id"] for h in ab_orig_hits if (h["approx_hit"] and not h["exact_hit"])})
    all_sb_sids = sorted({it["source_id"] for it in sb_left["orig_items"]})
    seen_set = set(seen_sids)
    unseen_sids = [s for s in all_sb_sids if s not in seen_set]

    _write_private_json(out_dir / "matched_ids_private.json", private_hits)
    _write_private_json(out_dir / "seen_source_ids.json", seen_sids)
    _write_private_json(out_dir / "unseen_source_ids.json", unseen_sids)

    n_sb_orig = sb_left["n_orig"]
    seen_count = len(seen_sids)
    unseen_count = len(unseen_sids)
    seen_rate = (seen_count / n_sb_orig) if n_sb_orig else 0.0
    threshold_5pct_reached = seen_count >= seen_5pct_min_count

    recompute_ran = False
    unfiltered_repro_ok: bool | None = None
    unfiltered_check_vals: dict[str, Any] = {}
    recompute_groups: dict[str, Any] = {}
    readout = "stop_unexpected_overlap" if unexpected_stop else "zero_overlap_with_reproA"
    status = "T041_STOP_UNEXPECTED_OVERLAP" if unexpected_stop else "T041_DONE"
    rc = 2 if unexpected_stop else 0

    if not unexpected_stop and v3_dir is not None:
        runs = base / "runs"
        sb_ns_base = dict(
            v3_dir=str(v3_dir),
            bundle_dir=str(bundle_dir),
            a2_sb_dir=str(a2_sb_dir or t40.find_a2_selfbuilt_dir(base)),
            t033_sb_dir=str(t033_sb_dir or (runs / "t033_stage2_selfbuilt_20261129_114808")),
            t021_dir=str(t021_dir or (runs / "t021_stage2_full_20261123_154130")),
            t019_csv=str(t019_csv or (base / "t019_counts" / "base4b_counts.csv")),
            source_ids_file=None,
            include_source_ids=None,
        )

        unfiltered_sb = t40.selfbuilt(types.SimpleNamespace(**sb_ns_base))
        v_a2_ra = float(unfiltered_sb["raw_main"]["a2-route_a"]["trans_3tier_avg"])
        v_a2_ag = float(unfiltered_sb["raw_main"]["a2-a_group"]["trans_3tier_avg"])
        unfiltered_check_vals = {
            "a2-route_a_trans_3tier_avg": v_a2_ra,
            "a2-a_group_trans_3tier_avg": v_a2_ag,
            "t021_reproduced": bool(unfiltered_sb["t021_reproduced"]),
            "t033_sb_reproduced": bool(unfiltered_sb["t033_sb_reproduced"]),
        }
        if assert_t040_repro:
            unfiltered_repro_ok = (
                abs(v_a2_ra - 0.0015) <= 1e-4
                and abs(v_a2_ag - (-0.0151)) <= 1e-4
                and bool(unfiltered_sb["t021_reproduced"])
                and bool(unfiltered_sb["t033_sb_reproduced"])
            )
            if not unfiltered_repro_ok:
                status = "T041_REPRO_CHECK_FAIL"
                readout = "unfiltered_reproduction_failed"
                rc = 2
        else:
            unfiltered_repro_ok = True

        if rc == 0 and seen_count > 0:
            recompute_ran = True
            seen_ns = types.SimpleNamespace(**{**sb_ns_base, "include_source_ids": seen_sids})
            unseen_ns = types.SimpleNamespace(**{**sb_ns_base, "include_source_ids": unseen_sids})
            unfiltered_block = _extract_recompute_block(unfiltered_sb)
            unfiltered_block["n_sources"] = n_sb_orig
            recompute_groups["unfiltered"] = unfiltered_block
            recompute_groups["seen_by_reproA"] = _extract_recompute_block(t40.selfbuilt(seen_ns))
            recompute_groups["unseen_by_reproA"] = _extract_recompute_block(t40.selfbuilt(unseen_ns))

            if not threshold_5pct_reached:
                readout = "under_5pct_negligible_both_groups_computed"
            else:
                unseen_rm = recompute_groups["unseen_by_reproA"]["raw_main"]
                a2_ag_ci = unseen_rm.get("a2-a_group", {}).get("trans_3tier_avg_ci", [None, None])
                ra_ag_ci = unseen_rm.get("route_a-a_group", {}).get("trans_3tier_avg_ci", [None, None])
                holds = (
                    a2_ag_ci[1] is not None
                    and ra_ag_ci[1] is not None
                    and float(a2_ag_ci[1]) < 0.0
                    and float(ra_ag_ci[1]) < 0.0
                )
                readout = "ge_5pct_reproA_lead_holds_on_unseen" if holds else "ge_5pct_reproA_lead_weakened_on_unseen"

    report = {
        "status": status,
        "rc": rc,
        "readout": readout,
        "unexpected_overlap_stop": unexpected_stop,
        "author494_unexpected_count": author494_unexpected,
        "our_d_unexpected_count": our_d_unexpected,
        "left_counts": {
            "selfbuilt_orig": sb_left["n_orig"],
            "selfbuilt_variants": sb_left["n_variants"],
            "selfbuilt_orig_inconsistent_sources": sb_left["n_orig_inconsistent_sources"],
            "author494_orig": a4_left["n_orig"],
            "author494_variants": a4_left["n_variants"],
            "author494_sha256": a4_left["sha256"],
        },
        "right_meta": right_meta,
        "overlap_matrix": matrix,
        "reproA_selfbuilt_orig_split": {
            "seen_count": seen_count,
            "unseen_count": unseen_count,
            "total_sources": n_sb_orig,
            "seen_rate": seen_rate,
            "seen_exact_count": len(seen_sids_exact),
            "seen_approx_only_count": len(seen_sids_approx_only),
            "threshold_5pct_min_count": seen_5pct_min_count,
            "threshold_5pct_reached": threshold_5pct_reached,
        },
        "recompute": {
            "ran": recompute_ran,
            "unfiltered_repro_ok": unfiltered_repro_ok,
            "unfiltered_check_vals": unfiltered_check_vals,
            "draws": t40.DRAWS,
            "seed": t40.SEED,
            "groups": recompute_groups,
        },
    }

    lines = build_machine_lines(report)
    (out_dir / "t041_overlap_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "t041_overlap_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report, lines, rc


def _fmt_ci(vals: list[float | None]) -> str:
    if not vals or vals[0] is None or vals[1] is None:
        return "[None, None]"
    return f"[{vals[0]:+.4f}, {vals[1]:+.4f}]"


def _fmt4(v: float | None) -> str:
    return "None" if v is None else f"{v:+.4f}"


def build_machine_lines(report: dict[str, Any]) -> list[str]:
    sp_info = report["reproA_selfbuilt_orig_split"]
    rec = report["recompute"]
    L = [
        f"status: {report['status']}",
        f"rc: {report['rc']}",
        "calls: 0",
        "failures: 0",
        f"readout: {report['readout']}",
        f"unexpected_overlap_stop: {report['unexpected_overlap_stop']}",
        f"author494_unexpected_count: {report['author494_unexpected_count']}",
        f"our_d_unexpected_count: {report['our_d_unexpected_count']}",
        f"selfbuilt_orig_seen_by_reproA: {sp_info['seen_count']}/{sp_info['total_sources']} ({sp_info['seen_rate']*100:.2f}%)",
        f"selfbuilt_orig_seen_exact: {sp_info['seen_exact_count']}",
        f"selfbuilt_orig_seen_approx_only: {sp_info['seen_approx_only_count']}",
        f"threshold_5pct_reached: {sp_info['threshold_5pct_reached']}",
        f"recompute_ran: {rec['ran']}",
        f"unfiltered_repro_ok: {rec['unfiltered_repro_ok']}",
    ]
    if rec.get("unfiltered_check_vals"):
        uc = rec["unfiltered_check_vals"]
        L.append(
            f"unfiltered_check: a2-route_a={uc['a2-route_a_trans_3tier_avg']:+.4f} "
            f"a2-a_group={uc['a2-a_group_trans_3tier_avg']:+.4f} "
            f"t021={uc['t021_reproduced']} t033={uc['t033_sb_reproduced']}"
        )

    for rname, meta in report["right_meta"].items():
        pref_str = f" prefix_ok={meta['sha256_prefix_ok']}" if "sha256_prefix_ok" in meta else ""
        L.append(
            f"right_meta_{rname}: rows={meta['rows']} orig={meta['orig_texts']} var={meta['variant_texts']} "
            f"sha256={meta['sha256'][:12]}{pref_str}"
        )

    for lname in ("selfbuilt", "author494"):
        buckets = ["orig", "variant_all"] + ([f"variant_{t}" for t in t40.TIERS] if lname == "selfbuilt" else [])
        for rname, rblock in report["overlap_matrix"][lname].items():
            for b in buckets:
                ex = rblock[b]["exact"]
                ap = rblock[b]["approx"]
                L.append(
                    f"ov_{lname}__{rname}__{b}: total={ex['left_total']} "
                    f"exact={ex['matched_left']}(ro={ex['matched_right_orig']},rv={ex['matched_right_variant']},both={ex['matched_right_both']}) "
                    f"approx={ap['matched_left']}(ro={ap['matched_right_orig']},rv={ap['matched_right_variant']},both={ap['matched_right_both']})"
                )

    for gname, gblock in rec.get("groups", {}).items():
        L.append(f"recompute_{gname}_meta: n_sources={gblock['n_sources']} n_entries={gblock['n_entries']}")
        for comp in RECOMPUTE_COMPS:
            rm = gblock["raw_main"].get(comp)
            if not rm:
                continue
            tier_parts = " ".join(
                f"{t}={_fmt4(rm['trans_by_tier'][t])}(n={rm['trans_by_tier_n'][t]})"
                for t in t40.TIERS
            )
            om = rm["orig_merged"]
            L.append(
                f"recompute_{gname}_{comp}: trans3={_fmt4(rm['trans_3tier_avg'])} {_fmt_ci(rm['trans_3tier_avg_ci'])} "
                f"orig={_fmt4(om['mean'])} {_fmt_ci(om['ci'])}(n={om['n']}) | {tier_parts}"
            )
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-041 CPU-only overlap check and conditional T-040 recompute.")
    ap.add_argument("--base", type=Path, default=Path(sp.DEFAULT_BASE))
    ap.add_argument("--v3-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument("--author494-parquet", type=Path, default=None)
    ap.add_argument("--t017-train-parquet", type=Path, default=None)
    ap.add_argument("--t017-val-parquet", type=Path, default=None)
    ap.add_argument("--official-train-parquet", type=Path, default=None)
    ap.add_argument("--our-train-parquet", type=Path, default=None)
    ap.add_argument("--our-val-parquet", type=Path, default=None)
    ap.add_argument("--a2-sb-dir", type=Path, default=None)
    ap.add_argument("--t033-sb-dir", type=Path, default=None)
    ap.add_argument("--t021-dir", type=Path, default=None)
    ap.add_argument("--t019-csv", type=Path, default=None)
    args = ap.parse_args(argv)

    base = args.base.resolve()
    _, lines, rc = run_overlap_pipeline(
        base=base,
        out_dir=args.out_dir,
        bundle_dir=args.bundle_dir or (base / "t021_bundle"),
        author494_parquet=args.author494_parquet or (base / "data" / "author494_eval" / "test.parquet"),
        t017_train_parquet=args.t017_train_parquet or (base / "data" / "author_prepared" / "train.parquet"),
        t017_val_parquet=args.t017_val_parquet or (base / "data" / "author_prepared" / "val.parquet"),
        official_train_parquet=args.official_train_parquet or _resolve_default_official_train(base),
        our_train_parquet=args.our_train_parquet or (base / "data" / "routeA2_t035" / "train.parquet"),
        our_val_parquet=args.our_val_parquet or (base / "data" / "routeA2_t035" / "val.parquet"),
        v3_dir=args.v3_dir,
        a2_sb_dir=args.a2_sb_dir,
        t033_sb_dir=args.t033_sb_dir,
        t021_dir=args.t021_dir,
        t019_csv=args.t019_csv,
    )
    print("\n".join(lines), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
