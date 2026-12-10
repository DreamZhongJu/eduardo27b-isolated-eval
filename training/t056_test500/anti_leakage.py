"""T-056 Step 0 train-test anti-leakage guard reusing T-038/T-041 normalization & 5-gram Jaccard.

Provenance (T-056 card v2, Redline #1):
  * Normalization & SHA-256 hash are directly imported from
    ``training.headroom_test.author_overlap`` (``normalize_problem_text``, ``problem_text_hash``).
  * Character 5-gram Jaccard >= 0.8 (exact rational 4/5 with symmetric prefix filtering) uses the
    exact verbatim algorithm from T-041 ``evaluation/routeA_t033/overlap_check.py@fefcf35b``.

Policy (pre-registered):
  * ``sft_722_actual`` (T-053 actual SFT-trained problems) vs 500 test original problems and all
    1,982 test variants: ANY non-zero collision (exact OR 5-gram Jaccard >= 0.8) immediately
    returns ``rc = 2`` (``status = "STOP_TRAIN_TEST_OVERLAP"``) for dual review.
  * ``synth_pool_900`` (T-052 synthesis pool): collision counts are reported only and never block.
  * Privacy: NEVER prints or writes problem statements, answers, or variant text anywhere.
    Private matched test IDs are written strictly with ``0600`` permissions.
"""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from training.headroom_test.author_overlap import (
    normalize_problem_text,
    problem_text_hash,
)

NGRAM_N = 5
JACCARD_NUM = 4
JACCARD_DEN = 5  # 4 / 5 == 0.8 exact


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


class RightDatasetIndex:
    """Exact hash + exact symmetric-prefix-filtered 5-gram Jaccard >= 0.8 index (T-041 verbatim)."""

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

        for row_id, role, raw_text in records:
            if role not in ("orig", "variant"):
                raise ValueError(f"Invalid role: {role}")
            norm = normalize_problem_text(raw_text)
            if not norm:
                continue
            uid = norm_to_uid.get(norm)
            if uid is None:
                uid = len(self.hashes)
                norm_to_uid[norm] = uid
                h = problem_text_hash(raw_text)
                self.hashes.append(h)
                self.hash_to_uid[h] = uid
                self.ngrams.append(char_ngrams(norm, NGRAM_N))
                self.has_orig.append(role == "orig")
                self.has_variant.append(role == "variant")
                self.row_refs.append([(row_id, role)])
            else:
                if role == "orig":
                    self.has_orig[uid] = True
                else:
                    self.has_variant[uid] = True
                self.row_refs[uid].append((row_id, role))

        self.inv_index: dict[str, list[int]] = defaultdict(list)
        for uid, ngs in enumerate(self.ngrams):
            if not ngs:
                continue
            ordered = sorted(ngs)
            plen = _prefix_len(len(ordered), self.num, self.den)
            for tok in ordered[:plen]:
                self.inv_index[tok].append(uid)

    def query(self, raw_text: str) -> dict[str, Any]:
        norm = normalize_problem_text(raw_text)
        if not norm:
            return {"exact": False, "approx": False, "exact_uids": [], "approx_uids": [], "max_jaccard": 0.0}
        h = problem_text_hash(raw_text)
        exact_uid = self.hash_to_uid.get(h)
        exact_uids = [exact_uid] if exact_uid is not None else []

        q_ng = char_ngrams(norm, NGRAM_N)
        ordered = sorted(q_ng)
        plen = _prefix_len(len(ordered), self.num, self.den)
        cands: set[int] = set(exact_uids)
        for tok in ordered[:plen]:
            cands.update(self.inv_index.get(tok, ()))

        approx_uids: list[int] = []
        max_j = 1.0 if exact_uids else 0.0
        for uid in sorted(cands):
            if uid == exact_uid:
                approx_uids.append(uid)
                continue
            if jaccard_ge(q_ng, self.ngrams[uid], self.num, self.den):
                approx_uids.append(uid)
                sc = jaccard_score(q_ng, self.ngrams[uid])
                if sc > max_j:
                    max_j = sc

        return {
            "exact": bool(exact_uids),
            "approx": bool(approx_uids),
            "exact_uids": exact_uids,
            "approx_uids": approx_uids,
            "max_jaccard": round(float(max_j), 6),
        }


def extract_t053_train_sets(
    train_synth_jsonl: Path,
    *,
    sft_train_jsonl: Optional[Path] = None,
    sft_val_jsonl: Optional[Path] = None,
    val_ids_json: Optional[Path] = None,
    expect_sft_count: int = 722,
    expect_pool_count: int = 900,
) -> dict[str, Any]:
    """Load T-052 900-problem synthesis pool and T-053 exact 722 actual SFT problems."""
    if not train_synth_jsonl.is_file():
        raise FileNotFoundError(f"Missing T-052 synthesis JSONL: {train_synth_jsonl}")

    pool_900_map: dict[str, str] = {}
    raw_rows: list[dict[str, Any]] = []
    with train_synth_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            raw_rows.append(rec)
            sid = str(rec["source_id"])
            prob = str(rec.get("problem") or "")
            if sid not in pool_900_map and prob.strip():
                pool_900_map[sid] = prob

    # Identify exact 722 actual SFT problem IDs
    sft_source = "unknown"
    sft_sids: set[str] = set()
    if (
        sft_train_jsonl is not None
        and sft_train_jsonl.is_file()
        and sft_val_jsonl is not None
        and sft_val_jsonl.is_file()
    ):
        sft_source = "sft_data_train_plus_val_jsonl"
        for p in (sft_train_jsonl, sft_val_jsonl):
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    sft_sids.add(str(json.loads(s)["source_id"]))
    else:
        # Deterministic reconstruction from train_synth_b1.jsonl using T-053's exact segment filter
        from training.cs_bsp_t053.inventory_cli import split_turn
        from training.cs_bsp_t053.sft_data_27b import _eligible_segment

        sft_source = "reconstructed_from_train_synth_eligible_filter"
        for rec in raw_rows:
            if not _eligible_segment(rec):
                continue
            msgs = list(rec.get("messages") or [])
            asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
            if not asst_msgs:
                continue
            ok_turns = True
            for m in asst_msgs:
                th, _vis = split_turn(str(m.get("content") or ""))
                if th is None:
                    ok_turns = False
                    break
            if ok_turns:
                sft_sids.add(str(rec["source_id"]))

    # Cross-check against persisted val_347_ids.json if present
    val_ids_checked = False
    val_ids_subset_ok = True
    if val_ids_json is not None and val_ids_json.is_file():
        vdoc = json.loads(val_ids_json.read_text(encoding="utf-8"))
        val_entries = vdoc.get("examples") if isinstance(vdoc, dict) else vdoc
        if isinstance(val_entries, list):
            val_sids = {str(x["source_id"]) for x in val_entries if isinstance(x, dict) and "source_id" in x}
            val_ids_checked = True
            val_ids_subset_ok = val_sids.issubset(sft_sids)
            if not val_ids_subset_ok:
                raise ValueError("val_347_ids.json source_ids are not a subset of sft_actual_sids")

    missing_in_pool = sorted(sft_sids - set(pool_900_map.keys()))
    if missing_in_pool:
        raise ValueError(f"{len(missing_in_pool)} SFT source_ids missing from synthesis pool")

    sft_actual_map = {sid: pool_900_map[sid] for sid in sorted(sft_sids)}

    if expect_pool_count > 0 and len(pool_900_map) != expect_pool_count:
        raise ValueError(
            f"Expected synth_pool_900 count={expect_pool_count}, got {len(pool_900_map)}"
        )
    if expect_sft_count > 0 and len(sft_actual_map) != expect_sft_count:
        raise ValueError(
            f"Expected sft_722_actual count={expect_sft_count}, got {len(sft_actual_map)} "
            f"(source={sft_source})"
        )

    return {
        "sft_actual_map": sft_actual_map,
        "pool_900_map": pool_900_map,
        "meta": {
            "sft_source": sft_source,
            "sft_actual_count": len(sft_actual_map),
            "pool_900_count": len(pool_900_map),
            "val_ids_checked": val_ids_checked,
            "val_ids_subset_ok": val_ids_subset_ok,
        },
    }


def _scan_against_index(
    test_problems: Sequence[Mapping[str, Any]],
    index: RightDatasetIndex,
) -> dict[str, Any]:
    orig_exact_sids: set[str] = set()
    orig_approx_sids: set[str] = set()
    sb_var_exact_keys: list[tuple[str, str]] = []
    sb_var_approx_keys: list[tuple[str, str]] = []
    au_var_exact_sids: set[str] = set()
    au_var_approx_sids: set[str] = set()
    collided_test_sids: set[str] = set()
    max_jaccard_seen = 0.0

    n_orig = 0
    n_sb_var = 0
    n_au_var = 0

    for p in test_problems:
        sid = str(p["source_id"])
        n_orig += 1
        q_o = index.query(str(p["problem"]))
        if q_o["max_jaccard"] > max_jaccard_seen:
            max_jaccard_seen = q_o["max_jaccard"]
        if q_o["exact"]:
            orig_exact_sids.add(sid)
            collided_test_sids.add(sid)
        if q_o["approx"]:
            orig_approx_sids.add(sid)
            collided_test_sids.add(sid)

        for v in p.get("selfbuilt_variants") or []:
            n_sb_var += 1
            vid = str(v["variant_id"])
            q_v = index.query(str(v["problem"]))
            if q_v["max_jaccard"] > max_jaccard_seen:
                max_jaccard_seen = q_v["max_jaccard"]
            if q_v["exact"]:
                sb_var_exact_keys.append((sid, vid))
                collided_test_sids.add(sid)
            if q_v["approx"]:
                sb_var_approx_keys.append((sid, vid))
                collided_test_sids.add(sid)

        au = p.get("author_variant")
        if au is not None:
            n_au_var += 1
            q_a = index.query(str(au["problem"]))
            if q_a["max_jaccard"] > max_jaccard_seen:
                max_jaccard_seen = q_a["max_jaccard"]
            if q_a["exact"]:
                au_var_exact_sids.add(sid)
                collided_test_sids.add(sid)
            if q_a["approx"]:
                au_var_approx_sids.add(sid)
                collided_test_sids.add(sid)

    return {
        "n_test_orig": n_orig,
        "n_test_selfbuilt_variants": n_sb_var,
        "n_test_author_variants": n_au_var,
        "n_test_total_variants": n_sb_var + n_au_var,
        "orig_exact_count": len(orig_exact_sids),
        "orig_approx_count": len(orig_approx_sids),
        "selfbuilt_variant_exact_count": len(sb_var_exact_keys),
        "selfbuilt_variant_approx_count": len(sb_var_approx_keys),
        "author_variant_exact_count": len(au_var_exact_sids),
        "author_variant_approx_count": len(au_var_approx_sids),
        "total_variant_exact_count": len(sb_var_exact_keys) + len(au_var_exact_sids),
        "total_variant_approx_count": len(sb_var_approx_keys) + len(au_var_approx_sids),
        "total_collided_test_problems": len(collided_test_sids),
        "max_jaccard_seen": round(float(max_jaccard_seen), 6),
        "collided_test_source_ids": sorted(collided_test_sids),
    }


def load_t041_upstream_overlap_ids(
    t041_private_json: Optional[Path],
    test_problems: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Read T-041 known upstream author train/test overlap IDs (read-only, no text)."""
    if t041_private_json is None or not t041_private_json.is_file():
        return {"present": False, "c_official_exact_ids": [], "c_official_approx_ids": [], "a_t017_approx_ids": []}
    raw = json.loads(t041_private_json.read_text(encoding="utf-8"))
    valid_sids = {str(p["source_id"]) for p in test_problems}
    au_row_to_sid: dict[int, str] = {}
    for p in test_problems:
        for r_idx in p.get("author_row_indices") or []:
            au_row_to_sid[int(r_idx)] = str(p["source_id"])

    def _collect_from_keys(keys: Sequence[str]) -> list[str]:
        found: set[str] = set()
        for k in keys:
            node = raw.get(k)
            if isinstance(node, list):
                for item in node:
                    s = str(item)
                    if s in valid_sids:
                        found.add(s)
                    elif s.isdigit() and int(s) in au_row_to_sid:
                        found.add(au_row_to_sid[int(s)])
            elif isinstance(node, dict):
                for sub_k, sub_v in node.items():
                    if isinstance(sub_v, list):
                        for item in sub_v:
                            s = str(item)
                            if s in valid_sids:
                                found.add(s)
                            elif s.isdigit() and int(s) in au_row_to_sid:
                                found.add(au_row_to_sid[int(s)])
                    elif str(sub_k) in valid_sids:
                        found.add(str(sub_k))
        return sorted(found)

    # Support T-041 matched_ids_private.json structure flexibly
    c_exact: set[str] = set()
    c_approx: set[str] = set()
    a_approx: set[str] = set()

    def _walk(obj: Any, path_str: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                nxt = f"{path_str}.{k}" if path_str else str(k)
                _walk(v, nxt)
        elif isinstance(obj, list):
            p_low = path_str.lower()
            is_c = "c_official" in p_low
            is_a = "a_t017" in p_low or "ab_t017" in p_low
            is_exact = "exact" in p_low
            is_approx = "approx" in p_low
            for item in obj:
                sid = ""
                if isinstance(item, str):
                    if item in valid_sids:
                        sid = item
                    elif item.startswith("row_") and item[4:].isdigit():
                        sid = au_row_to_sid.get(int(item[4:]), "")
                    elif item.isdigit():
                        sid = au_row_to_sid.get(int(item), "")
                elif isinstance(item, int):
                    sid = au_row_to_sid.get(item, "")
                elif isinstance(item, dict):
                    cand = str(item.get("source_id") or "")
                    if cand in valid_sids:
                        sid = cand
                    elif item.get("row_index") is not None:
                        sid = au_row_to_sid.get(int(item["row_index"]), "")
                if not sid:
                    continue
                if is_c and is_exact:
                    c_exact.add(sid)
                if is_c and (is_approx or is_exact):
                    c_approx.add(sid)
                if is_a and (is_approx or is_exact):
                    a_approx.add(sid)

    _walk(raw)
    return {
        "present": True,
        "path": str(t041_private_json),
        "c_official_exact_count": len(c_exact),
        "c_official_approx_count": len(c_approx),
        "a_t017_approx_count": len(a_approx),
        "c_official_exact_ids": sorted(c_exact),
        "c_official_approx_ids": sorted(c_approx),
        "a_t017_approx_ids": sorted(a_approx),
    }


def run_anti_leakage_check(
    *,
    test_problems: Sequence[Mapping[str, Any]],
    sft_actual_map: Mapping[str, str],
    pool_900_map: Mapping[str, str],
    t041_private_json: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run Step 0 anti-leakage check; returns rc=2 if sft_actual_map has ANY collision."""
    idx_sft = RightDatasetIndex(
        "sft_722_actual",
        [(sid, "orig", txt) for sid, txt in sorted(sft_actual_map.items())],
    )
    idx_pool = RightDatasetIndex(
        "synth_pool_900",
        [(sid, "orig", txt) for sid, txt in sorted(pool_900_map.items())],
    )

    sft_res = _scan_against_index(test_problems, idx_sft)
    pool_res = _scan_against_index(test_problems, idx_pool)
    t041_ref = load_t041_upstream_overlap_ids(t041_private_json, test_problems)

    blocked = int(sft_res["total_collided_test_problems"]) > 0
    rc = 2 if blocked else 0
    status = "STOP_TRAIN_TEST_OVERLAP" if blocked else "ANTI_LEAKAGE_PASS"

    report = {
        "status": status,
        "rc": rc,
        "blocked": blocked,
        "ngram_n": NGRAM_N,
        "jaccard_threshold": f"{JACCARD_NUM}/{JACCARD_DEN} (0.8)",
        "sft_actual_count": len(sft_actual_map),
        "pool_900_count": len(pool_900_map),
        "sft_722_actual": sft_res,
        "synth_pool_900": pool_res,
        "t041_upstream_overlap": t041_ref,
        "default_collision_policy": (
            "On rc=2, stop for dual review; if approved, drop collided test problem(s) "
            "from all 3 arms for primary readout and report full set as sensitivity."
        ),
    }

    if out_dir is not None:
        out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        out_path = out_dir / "anti_leakage_report.json"
        fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
        report["report_path"] = str(out_path)

    return report
