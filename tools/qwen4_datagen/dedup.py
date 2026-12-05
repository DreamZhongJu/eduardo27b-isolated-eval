"""Normalization, 5-gram Jaccard >= 0.8 overlap index, and T-041 exclusion helpers.

Privacy guarantee: NEVER logs, prints, or writes problem text, answers, or rollouts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

# Exact T-023 / T-038 / T-041 normalization
LATEX_SPACE_RE = re.compile(
    r"\\(?:qquad|quad|enspace|thinspace|medspace|thickspace|,|;|:|!|[ \t])"
    r"|\\hspace\*?\{[^}]*\}"
    r"|~"
)
WHITESPACE_RE = re.compile(r"\s+")

NGRAM_N = 5
JACCARD_NUM = 4
JACCARD_DEN = 5  # 4 / 5 == 0.8 exact


def normalize_problem_text(text: str) -> str:
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = LATEX_SPACE_RE.sub("", normalized)
    normalized = WHITESPACE_RE.sub("", normalized)
    return normalized


def problem_text_hash(text: str) -> str:
    return hashlib.sha256(normalize_problem_text(text).encode("utf-8")).hexdigest()


def char_ngrams(norm_text: str, n: int = NGRAM_N) -> frozenset:
    if not norm_text:
        return frozenset()
    if len(norm_text) < n:
        return frozenset((norm_text,))
    return frozenset(norm_text[i : i + n] for i in range(len(norm_text) - n + 1))


def jaccard_ge(
    a: frozenset,
    b: frozenset,
    num: int = JACCARD_NUM,
    den: int = JACCARD_DEN,
) -> bool:
    """Exact comparison |a & b| / |a | b| >= num / den without float rounding."""
    if not a or not b:
        return False
    la, lb = len(a), len(b)
    if la * den < lb * num or lb * den < la * num:
        return False
    inter = len(a & b)
    union = la + lb - inter
    return inter * den >= union * num


def _prefix_len(size: int, num: int = JACCARD_NUM, den: int = JACCARD_DEN) -> int:
    if size <= 0:
        return 0
    min_inter = (size * num + den - 1) // den
    return size - min_inter + 1


class TextOverlapIndex:
    """Exact hash + symmetric-prefix-filtered 5-gram Jaccard >= 0.8 index."""

    def __init__(
        self,
        records: Iterable[Tuple[str, str, str]],
        *,
        num: int = JACCARD_NUM,
        den: int = JACCARD_DEN,
    ) -> None:
        self.num = num
        self.den = den
        norm_to_uid: Dict[str, int] = {}
        self.hashes: List[str] = []
        self.ngrams: List[frozenset] = []
        self.hash_to_uid: Dict[str, int] = {}

        for _rid, _role, raw_text in records:
            norm = normalize_problem_text(raw_text)
            if not norm:
                continue
            if norm not in norm_to_uid:
                uid = len(self.hashes)
                h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
                norm_to_uid[norm] = uid
                self.hashes.append(h)
                self.ngrams.append(char_ngrams(norm))
                self.hash_to_uid[h] = uid

        df_counter: Counter = Counter()
        for gset in self.ngrams:
            df_counter.update(gset)
        ordered = sorted(df_counter.keys(), key=lambda g: (df_counter[g], g))
        self.token_rank: Dict[str, int] = {g: rank for rank, g in enumerate(ordered)}
        self.inverted: Dict[str, List[int]] = defaultdict(list)
        for uid, gset in enumerate(self.ngrams):
            if not gset:
                continue
            ranked = sorted(gset, key=self.token_rank.__getitem__)
            plen = _prefix_len(len(ranked), self.num, self.den)
            for tok in ranked[:plen]:
                self.inverted[tok].append(uid)

    def add_text(self, raw_text: str) -> None:
        """Incrementally add one text to this index (e.g. accepted new variant)."""
        norm = normalize_problem_text(raw_text)
        if not norm:
            return
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in self.hash_to_uid:
            return
        uid = len(self.hashes)
        gset = char_ngrams(norm)
        self.hashes.append(h)
        self.ngrams.append(gset)
        self.hash_to_uid[h] = uid
        # Keep rank mapping complete for new tokens; newly indexed items can assign
        # unseen tokens rank = len(token_rank) + ... or fallback cleanly.
        for tok in gset:
            if tok not in self.token_rank:
                self.token_rank[tok] = len(self.token_rank)
        if gset:
            ranked = sorted(gset, key=self.token_rank.__getitem__)
            plen = _prefix_len(len(ranked), self.num, self.den)
            for tok in ranked[:plen]:
                self.inverted[tok].append(uid)

    def is_overlap(self, raw_text: str) -> Tuple[bool, str]:
        """Return (overlaps, kind) where kind in {'none', 'exact', 'approx'}."""
        norm = normalize_problem_text(raw_text)
        if not norm:
            return False, "none"
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in self.hash_to_uid:
            return True, "exact"

        qset = char_ngrams(norm)
        ranked_q = sorted(qset, key=lambda g: self.token_rank.get(g, -1))
        # Note: tokens with rank == -1 (unseen in right index) can never appear
        # in self.inverted, and putting them first in prefix only helps if
        # there are fewer than plen unseen tokens. Using -1 preserves exactness
        # for static index, AND for incremental add_text we always assign a rank
        # >= 0 so tokens added later remain consistent with static rank order.
        plen_q = _prefix_len(len(ranked_q), self.num, self.den)
        cand_uids: Set[int] = set()
        for tok in ranked_q[:plen_q]:
            postings = self.inverted.get(tok)
            if postings:
                cand_uids.update(postings)
        for uid in cand_uids:
            if jaccard_ge(qset, self.ngrams[uid], self.num, self.den):
                return True, "approx"
        return False, "none"


def is_pair_overlap(text_a: str, text_b: str) -> bool:
    na = normalize_problem_text(text_a)
    nb = normalize_problem_text(text_b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    return jaccard_ge(char_ngrams(na), char_ngrams(nb))


def extract_t041_excluded_train_ids(matched_ids_path: Path) -> Tuple[Set[str], Dict[str, Any]]:
    """Extract D_our_train source_ids flagged by T-041 in matched_ids_private.json."""
    if not matched_ids_path.is_file():
        raise FileNotFoundError(f"T-041 matched_ids_private.json not found: {matched_ids_path}")
    data = json.loads(matched_ids_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("matched_ids_private.json top-level must be a JSON object")

    excluded: Set[str] = set()
    by_left_counts: Dict[str, int] = {}
    left_hit_rows: Dict[str, int] = {}

    for left_name in ("selfbuilt", "author494"):
        left_obj = data.get(left_name)
        if not isinstance(left_obj, Mapping):
            continue
        left_ids: Set[str] = set()
        hit_count = 0

        right_key = "D_our_train" if isinstance(left_obj.get("D_our_train"), Mapping) else "D_our_all"
        right_obj = left_obj.get(right_key)
        if not isinstance(right_obj, Mapping):
            by_left_counts[left_name] = 0
            left_hit_rows[left_name] = 0
            continue

        for bucket_name in ("orig", "variant_all"):
            hits = right_obj.get(bucket_name)
            if not isinstance(hits, list):
                continue
            for hit in hits:
                if not isinstance(hit, Mapping):
                    continue
                hit_count += 1
                for ref in hit.get("matched_refs") or []:
                    if not isinstance(ref, Mapping):
                        continue
                    for row_ref in ref.get("row_refs") or []:
                        raw_id: Optional[str] = None
                        if isinstance(row_ref, (list, tuple)) and len(row_ref) >= 1:
                            raw_id = str(row_ref[0])
                        elif isinstance(row_ref, Mapping) and row_ref.get("source_id") is not None:
                            raw_id = str(row_ref["source_id"])
                        elif isinstance(row_ref, str):
                            raw_id = row_ref
                        if raw_id is None:
                            continue
                        if right_key == "D_our_all":
                            if raw_id.startswith("Dtr:"):
                                raw_id = raw_id[len("Dtr:") :]
                            elif raw_id.startswith("Dva:"):
                                continue
                        left_ids.add(raw_id)

        excluded.update(left_ids)
        by_left_counts[left_name] = len(left_ids)
        left_hit_rows[left_name] = hit_count

    meta = {
        "matched_ids_path": str(matched_ids_path),
        "excluded_train_ids_count": len(excluded),
        "by_left_unique_ids": by_left_counts,
        "by_left_hit_rows": left_hit_rows,
    }
    return excluded, meta


def _parse_extra_info(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        return json.loads(raw)
    return {}


def _as_nonempty_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and val != val:
        return ""
    return str(val).strip()


def load_parquet_or_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    """Load rows from .parquet (via pandas) or .jsonl (stdlib fallback for tests)."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    if path.suffix.lower() in (".jsonl", ".json"):
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    import pandas as pd  # type: ignore

    df = pd.read_parquet(path)
    out: List[Dict[str, Any]] = []
    for idx in range(len(df)):
        row = df.iloc[idx].to_dict()
        out.append(row)
    return out


def extract_corpus_records(path: Path) -> List[Tuple[str, str, str]]:
    """Extract (row_id, role, text) for all orig problems and variants in a dataset file."""
    rows = load_parquet_or_jsonl_rows(path)
    records: List[Tuple[str, str, str]] = []
    for idx, row in enumerate(rows):
        ei = _parse_extra_info(row.get("extra_info"))
        rid = str(
            ei.get("source_id")
            if ei.get("source_id") is not None
            else row.get("source_id", idx)
        )
        p_orig = _as_nonempty_str(
            ei.get("problem")
            if ei.get("problem") is not None
            else (row.get("source_problem") if row.get("source_problem") is not None else row.get("problem"))
        )
        if p_orig:
            records.append((rid, "orig", p_orig))

        raw_tp = (
            ei.get("transfer_problem")
            if ei.get("transfer_problem") is not None
            else row.get("transfer_problem")
        )
        tp = _as_nonempty_str(raw_tp)
        if tp:
            records.append((rid, "variant", tp))

        raw_vars = ei.get("variants") if ei.get("variants") is not None else row.get("variants")
        if isinstance(raw_vars, str) and raw_vars.strip():
            raw_vars = json.loads(raw_vars)
        if isinstance(raw_vars, list):
            for v in raw_vars:
                if isinstance(v, dict):
                    vp = _as_nonempty_str(v.get("problem") or v.get("question"))
                    if vp:
                        records.append((rid, "variant", vp))
    return records


def load_selfbuilt_bundle_records(bundle_dir: Path) -> List[Tuple[str, str, str]]:
    """Extract orig + variant texts from t021_bundle (or JSONL test fixture)."""
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Missing bundle directory: {bundle_dir}")
    inputs_path = bundle_dir / "selfbuilt_eval_inputs_1489.jsonl"
    if not inputs_path.is_file():
        cands = sorted(bundle_dir.glob("*.jsonl"))
        if not cands:
            raise FileNotFoundError(f"Missing JSONL in bundle directory: {bundle_dir}")
        inputs_path = cands[0]
    records: List[Tuple[str, str, str]] = []
    with inputs_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            sid = str(row.get("source_id", idx))
            p_orig = _as_nonempty_str(row.get("problem"))
            p_trans = _as_nonempty_str(row.get("transfer_problem"))
            if p_orig:
                records.append((sid, "orig", p_orig))
            if p_trans:
                records.append((sid, "variant", p_trans))
    return records
