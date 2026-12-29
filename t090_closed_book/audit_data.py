#!/usr/bin/env python3
"""T-090 Stage 0 read-only CPU audit for Pro 5000.

Guarantees:
  - Strictly read-only: NEVER writes files or creates directories.
  - CPU only (does not touch GPUs or import torch/vllm).
  - Zero plaintext leak: prints ONLY paths, versions, booleans, and aggregate counts.
  - Never reads dev or test sets (filters T-023 JSONL strictly to split == 'train').
  - Never computes md5 or sha256 hashes (12-26 No-Hash Rule).
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import random
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

DEFAULT_BASE = "/data/users/zhujie/bzhang/a_group_pro5000"
DEFAULT_SHM = "/dev/shm/zhujie_a_group"

FORBIDDEN_PATH_TOKENS = (
    "t021_bundle",
    "author494",
    "t049_test",
    "self_built_499",
    "test.parquet",
    "val.parquet",
    "dev100",
    "dev500",
)

# Exact T-069 dedup regexes and constants (from training/t069_clean_explain/t069_core.py)
_LATEX_SPACE_RE = re.compile(
    r"\\(?:qquad|quad|enspace|thinspace|medspace|thickspace|,|;|:|!|[ \t])"
    r"|\\hspace\*?\{[^}]*\}"
    r"|~"
)
_WS_RE = re.compile(r"\s+")
NGRAM_N = 5
JACCARD_NUM = 4
JACCARD_DEN = 5

_HW_HINT_RE = re.compile(
    r"(?:final\s+attempt|here\s+is\s+a\s+(?:new|similar|follow[- ]?up|transfer|homework|practice)\s+problem|"
    r"solve\s+this\s+(?:new|similar|follow[- ]?up)\s+problem|now\s+try\s+(?:this|the\s+following)\s+problem|"
    r"without\s+the\s+tutor|apply\s+what\s+you\s+learned)",
    re.IGNORECASE,
)

PACKAGES_TO_CHECK = (
    "torch",
    "transformers",
    "peft",
    "accelerate",
    "datasets",
    "bitsandbytes",
    "safetensors",
    "vllm",
    "openai",
    "pandas",
    "pyarrow",
    "math-verify",
    "latex2sympy2-extended",
    "latex2sympy2",
    "numpy",
    "scipy",
)

TAG_MARKERS = (
    "</think>",
    "<think>",
    "<cs_bsp_memory>",
    "<cs_bsp_protocol>",
    "<end_of_conversation>",
)


def assert_not_forbidden_path(path: Path) -> None:
    low = str(path).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise ValueError(f"Refusing forbidden dev/test path token {tok!r}: {path}")


def norm_exact(text: Any) -> str:
    return " ".join(str(text or "").split()).strip()


def norm_nfkc(text: Any) -> str:
    s = str(text or "")
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = _LATEX_SPACE_RE.sub("", s)
    return _WS_RE.sub("", s)


def char_ngrams(norm_text: str, n: int = NGRAM_N) -> FrozenSet[str]:
    s = str(norm_text or "")
    if not s:
        return frozenset()
    if len(s) < n:
        return frozenset((s,))
    return frozenset(s[i : i + n] for i in range(len(s) - n + 1))


def jaccard_5gram_ge(
    a_grams: FrozenSet[str],
    b_grams: FrozenSet[str],
    num: int = JACCARD_NUM,
    den: int = JACCARD_DEN,
) -> bool:
    if not a_grams or not b_grams:
        return False
    la, lb = len(a_grams), len(b_grams)
    if la * den < lb * num or lb * den < la * num:
        return False
    inter = len(a_grams & b_grams)
    union = la + lb - inter
    return inter * den >= union * num


def _prep_key(text: Any) -> Tuple[str, str, FrozenSet[str]]:
    ex = norm_exact(text)
    nf = norm_nfkc(text)
    gr = char_ngrams(nf)
    return ex, nf, gr


def overlap_reason(
    a: Tuple[str, str, FrozenSet[str]],
    b: Tuple[str, str, FrozenSet[str]],
) -> Optional[str]:
    if a[0] and b[0] and a[0] == b[0]:
        return "exact"
    if a[1] and b[1] and a[1] == b[1]:
        return "nfkc"
    if a[2] and b[2] and jaccard_5gram_ge(a[2], b[2]):
        return "jaccard5"
    return None


def eligible_t053_segment(rec: Mapping[str, Any]) -> bool:
    return (
        str(rec.get("no_leak")) == "OK"
        and str(rec.get("teaching")) == "OK"
        and int(rec.get("blanked_turns", 1)) == 0
        and int(rec.get("tutor_turns", 0)) >= 3
        and bool(rec.get("ever_solved"))
        and bool(rec.get("worked_boxed_correct"))
    )


def load_t041_excluded_ids(path: Path) -> Tuple[bool, set]:
    if not path.is_file():
        return False, set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        out = set()
        def _collect_hits(hits: Any, req_dtr: bool = False) -> None:
            if not isinstance(hits, list):
                return
            for h in hits:
                if not isinstance(h, Mapping):
                    continue
                for ref in h.get("matched_refs") or []:
                    if not isinstance(ref, Mapping):
                        continue
                    for rr in ref.get("row_refs") or []:
                        rid = str(rr[0]) if isinstance(rr, (list, tuple)) and rr else (str(rr) if isinstance(rr, str) else "")
                        if not rid:
                            continue
                        if rid.startswith("Dtr:"):
                            out.add(rid[4:])
                        elif not req_dtr:
                            out.add(rid)
        if isinstance(data, Mapping):
            for left_val in data.values():
                if not isinstance(left_val, Mapping):
                    continue
                dtr = left_val.get("D_our_train")
                if isinstance(dtr, Mapping):
                    for bucket_hits in dtr.values():
                        _collect_hits(bucket_hits, False)
                dall = left_val.get("D_our_all")
                if isinstance(dall, Mapping):
                    for bucket_hits in dall.values():
                        _collect_hits(bucket_hits, True)
            if not out:
                for k in ("d_our_train_matched_ids", "matched_ids", "excluded_train_ids"):
                    vals = data.get(k)
                    if isinstance(vals, list):
                        for v in vals:
                            out.add(str(v))
        return True, out
    except Exception:
        return True, set()


def check_dir_metadata(path: Path) -> Dict[str, Any]:
    exists = path.exists()
    is_link = path.is_symlink()
    info: Dict[str, Any] = {
        "path": str(path),
        "exists": exists,
        "is_symlink": is_link,
        "realpath": os.path.realpath(path) if exists else "",
        "file_count": 0,
        "total_bytes": 0,
        "safetensors_shards": 0,
        "has_config_json": False,
        "has_tokenizer_json": False,
        "has_tokenizer_config_json": False,
    }
    if not exists or not path.is_dir():
        return info
    try:
        entries = list(path.iterdir())
        for ent in entries:
            if ent.is_file():
                info["file_count"] += 1
                try:
                    info["total_bytes"] += ent.stat().st_size
                except OSError:
                    pass
                name = ent.name
                if name.endswith(".safetensors"):
                    info["safetensors_shards"] += 1
                elif name == "config.json":
                    info["has_config_json"] = True
                elif name == "tokenizer.json":
                    info["has_tokenizer_json"] = True
                elif name == "tokenizer_config.json":
                    info["has_tokenizer_config_json"] = True
    except OSError:
        pass
    return info


def get_disk_info(mount: str) -> Dict[str, Any]:
    if not os.path.exists(mount):
        return {"mount": mount, "exists": False}
    try:
        usage = shutil.disk_usage(mount)
        gib = 1024 ** 3
        return {
            "mount": mount,
            "exists": True,
            "total_gib": round(usage.total / gib, 2),
            "used_gib": round(usage.used / gib, 2),
            "free_gib": round(usage.free / gib, 2),
        }
    except OSError as exc:
        return {"mount": mount, "exists": True, "error": type(exc).__name__}


def get_quota_summary() -> str:
    try:
        res = subprocess.run(
            ["quota", "-s"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        if not lines:
            return f"rc={res.returncode} empty"
        return " | ".join(lines[-3:])
    except FileNotFoundError:
        return "quota_cmd_missing"
    except Exception as exc:
        return f"quota_err={type(exc).__name__}"


def get_package_versions() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for pkg in PACKAGES_TO_CHECK:
        try:
            out[pkg] = md.version(pkg)
        except Exception:
            out[pkg] = "MISSING"
    return out


def dedup_problem_variants(
    variants: Sequence[Mapping[str, Any]],
    orig_key: Tuple[str, str, FrozenSet[str]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Counter]:
    """Apply T-069 3-rule dedup within one problem.

    Returns (kept_self_generated, kept_paper_transfer, stats_counter).
    """
    st: Counter = Counter()
    author_raw: List[Dict[str, Any]] = []
    self_raw: List[Dict[str, Any]] = []
    for v in variants:
        origin = str(v.get("origin", "")).strip()
        prob_text = v.get("problem", "")
        key = _prep_key(prob_text)
        n_scored = int(v.get("n_scored", 16) or 0)
        n_hyb = v.get("n_correct_hybrid")
        p_pre = None
        if n_hyb is not None and n_scored > 0:
            p_pre = float(n_hyb) / float(n_scored)
        item = {
            "variant_id": str(v.get("variant_id", "")),
            "origin": origin,
            "generation_tier": str(v.get("generation_tier", "")),
            "key": key,
            "p_pre": p_pre,
            "n_scored": n_scored,
            "n_correct_hybrid": int(n_hyb) if n_hyb is not None else None,
        }
        st[f"before_origin_{origin or 'empty'}"] += 1
        if origin == "paper_transfer":
            author_raw.append(item)
        elif origin == "self_generated":
            self_raw.append(item)
        else:
            st["before_other_origin"] += 1

    # Deduplicate duplicates inside paper_transfer
    author_kept: List[Dict[str, Any]] = []
    for item in author_raw:
        if overlap_reason(item["key"], orig_key) is not None:
            st["author_matches_own_orig"] += 1
        dup = None
        for prev in author_kept:
            dup = overlap_reason(item["key"], prev["key"])
            if dup is not None:
                break
        if dup is not None:
            st[f"author_internal_dup_{dup}"] += 1
            continue
        author_kept.append(item)

    # Deduplicate self_generated against paper_transfer (T-069 rule) AND inside self_generated
    self_kept: List[Dict[str, Any]] = []
    for item in self_raw:
        if overlap_reason(item["key"], orig_key) is not None:
            st["self_matches_own_orig"] += 1
        cross_reason = None
        for auth in author_kept:
            cross_reason = overlap_reason(item["key"], auth["key"])
            if cross_reason is not None:
                break
        if cross_reason is not None:
            st[f"dropped_cross_origin_{cross_reason}"] += 1
            continue
        dup = None
        for prev in self_kept:
            dup = overlap_reason(item["key"], prev["key"])
            if dup is not None:
                break
        if dup is not None:
            st[f"self_internal_dup_{dup}"] += 1
            continue
        self_kept.append(item)

    return self_kept, author_kept, st


def run_audit(
    *,
    base: Path,
    shm: Path,
    synth_jsonl: Optional[Path] = None,
    t023_jsonl: Optional[Path] = None,
    source_pretest_jsonl: Optional[Path] = None,
    t041_json: Optional[Path] = None,
    train_parquet: Optional[Path] = None,
    student_dir: Optional[Path] = None,
    seed: int = 42,
    sample_n: int = 200,
    check_env: bool = True,
) -> Dict[str, Any]:
    synth_p = synth_jsonl or (base / "runs" / "t052_cs_bsp_4b_v1" / "transcripts" / "train_synth_b1.jsonl")
    t023_p = t023_jsonl or (base / "runs" / "t023_stage2_20261125_163319" / "routeA_stage2_measured.jsonl")
    pre_p = source_pretest_jsonl or (base / "runs" / "t031_stage2_20261128_095549" / "source_pretest_measured.jsonl")
    t041_p = t041_json or (base / "runs" / "t041_overlap_20261205_v1" / "matched_ids_private.json")
    tpq_p = train_parquet or (base / "data" / "routeA_t026" / "train.parquet")
    stu_p = student_dir or (base / "weights" / "Meta-Llama-3.1-8B-Instruct")

    for p in (synth_p, t023_p, pre_p, t041_p, tpq_p, stu_p):
        assert_not_forbidden_path(p)

    report: Dict[str, Any] = {
        "hash_computed": False,
        "writes_performed": False,
        "dev_or_test_read": False,
        "seed": seed,
        "sample_n": sample_n,
    }

    # 1. T-053 old lessons check
    t053_info: Dict[str, Any] = {
        "path": str(synth_p),
        "exists": synth_p.is_file(),
        "bytes": synth_p.stat().st_size if synth_p.is_file() else 0,
    }
    shm_t053 = shm / "t053_work"
    t053_info["shm_t053_work_exists"] = shm_t053.exists()
    t053_info["shm_sft_data_exists"] = (shm_t053 / "sft_data").exists()

    if not synth_p.is_file():
        report["t053_synth"] = t053_info
        if check_env:
            report["student_8b"] = check_dir_metadata(stu_p)
            report["packages"] = get_package_versions()
            report["python_executable"] = sys.executable
            report["python_version"] = sys.version.split()[0]
            report["disk_data"] = get_disk_info("/data")
            report["disk_shm"] = get_disk_info("/dev/shm")
            report["quota_s"] = get_quota_summary()
            envs_dir = base / "envs"
            report["envs_present"] = sorted(p.name for p in envs_dir.iterdir() if p.is_dir()) if envs_dir.is_dir() else []
        report["status"] = "T090_STOP_MISSING_T053_SYNTH"
        report["rc"] = 2
        report["calls"] = 0
        report["failures"] = 0
        return report

    by_sid_elig: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    all_sids = set()
    lines_total = 0
    elig_total = 0
    sample_keys: List[str] = []
    with synth_p.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            lines_total += 1
            rec = json.loads(raw)
            if not sample_keys:
                sample_keys = sorted(str(k) for k in rec.keys())
            sid = str(rec.get("source_id", ""))
            all_sids.add(sid)
            if eligible_t053_segment(rec):
                elig_total += 1
                by_sid_elig[sid].append(
                    {
                        "source_id": sid,
                        "dialogue_idx": int(rec.get("dialogue_idx", -1)),
                        "difficulty_bucket": str(rec.get("difficulty_bucket", "")),
                        "messages": rec.get("messages") or [],
                        "problem": str(rec.get("problem", "")),
                        "pre_same": rec.get("pre_same"),
                    }
                )

    seg_hist = Counter(len(by_sid_elig.get(s, [])) for s in all_sids)
    exact_2_sids = sorted(s for s, segs in by_sid_elig.items() if len(segs) == 2)
    ge_2_sids = sorted(s for s, segs in by_sid_elig.items() if len(segs) >= 2)

    role_hist: Counter = Counter()
    first_role_hist: Counter = Counter()
    last_role_hist: Counter = Counter()
    tag_hist: Counter = Counter()
    student_empty_turns = 0
    student_turns_total = 0
    teacher_turns_total = 0
    last_user_hw_hint = 0
    max_msg_chars = 0
    for s in ge_2_sids:
        for seg in by_sid_elig[s][:2]:
            msgs = seg["messages"]
            non_sys = [m for m in msgs if str(m.get("role", "")) != "system"]
            if non_sys:
                first_role_hist[str(non_sys[0].get("role", ""))] += 1
                last_role_hist[str(non_sys[-1].get("role", ""))] += 1
                last_user = next(
                    (m for m in reversed(non_sys) if str(m.get("role", "")) in ("user", "student")),
                    None,
                )
                if last_user is not None and _HW_HINT_RE.search(str(last_user.get("content", ""))):
                    last_user_hw_hint += 1
            seg_chars = 0
            for m in msgs:
                role = str(m.get("role", ""))
                content = str(m.get("content", ""))
                seg_chars += len(content)
                role_hist[role] += 1
                if role in ("assistant", "teacher"):
                    teacher_turns_total += 1
                    for tag in TAG_MARKERS:
                        if tag in content:
                            tag_hist[tag] += 1
                elif role in ("user", "student"):
                    student_turns_total += 1
                    if not content.strip():
                        student_empty_turns += 1
            if seg_chars > max_msg_chars:
                max_msg_chars = seg_chars

    t041_exists, t041_ids = load_t041_excluded_ids(t041_p)
    t041_overlap_ge2 = sum(1 for s in ge_2_sids if s in t041_ids)

    t053_info.update(
        {
            "lines_total": lines_total,
            "unique_source_ids": len(all_sids),
            "eligible_segments_total": elig_total,
            "eligible_problems_total": len(by_sid_elig),
            "eligible_seg_count_hist": {str(k): int(v) for k, v in sorted(seg_hist.items())},
            "exact_2_eligible_problems": len(exact_2_sids),
            "ge_2_eligible_problems": len(ge_2_sids),
            "record_keys": sample_keys,
            "role_hist_in_ge2_first2": dict(sorted(role_hist.items())),
            "first_non_sys_role_hist": dict(sorted(first_role_hist.items())),
            "last_non_sys_role_hist": dict(sorted(last_role_hist.items())),
            "teacher_turns_total": teacher_turns_total,
            "student_turns_total": student_turns_total,
            "student_empty_turns": student_empty_turns,
            "last_user_matches_hw_hint": last_user_hw_hint,
            "teacher_tag_hits": dict(sorted(tag_hist.items())),
            "max_dialogue_chars": max_msg_chars,
            "t041_exists": t041_exists,
            "t041_loaded_ids": len(t041_ids),
            "t041_overlap_in_ge2": t041_overlap_ge2,
        }
    )
    report["t053_synth"] = t053_info
    report["train_parquet"] = {
        "path": str(tpq_p),
        "exists": tpq_p.is_file(),
        "bytes": tpq_p.stat().st_size if tpq_p.is_file() else 0,
    }

    # 2. T-023 train split ONLY + T-069 3-rule dedup
    t023_info: Dict[str, Any] = {
        "path": str(t023_p),
        "exists": t023_p.is_file(),
        "bytes": t023_p.stat().st_size if t023_p.is_file() else 0,
    }
    if not t023_p.is_file():
        report["t023_train"] = t023_info
        if check_env:
            report["student_8b"] = check_dir_metadata(stu_p)
            report["packages"] = get_package_versions()
            report["python_executable"] = sys.executable
            report["python_version"] = sys.version.split()[0]
            report["disk_data"] = get_disk_info("/data")
            report["disk_shm"] = get_disk_info("/dev/shm")
            report["quota_s"] = get_quota_summary()
            envs_dir = base / "envs"
            report["envs_present"] = sorted(p.name for p in envs_dir.iterdir() if p.is_dir()) if envs_dir.is_dir() else []
        report["status"] = "T090_STOP_MISSING_T023_TRAIN"
        report["rc"] = 2
        report["calls"] = 0
        report["failures"] = 0
        return report

    ge2_set = set(ge_2_sids)
    train_rows_read = 0
    non_train_rows_skipped = 0
    t023_by_sid: Dict[str, Dict[str, Any]] = {}
    with t023_p.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if str(row.get("split", "")) != "train":
                non_train_rows_skipped += 1
                continue
            train_rows_read += 1
            sid = str(row.get("source_id", ""))
            if sid in ge2_set:
                orig_prob = str(row.get("source_problem") or row.get("problem") or "")
                t023_by_sid[sid] = {
                    "source_id": sid,
                    "orig_key": _prep_key(orig_prob),
                    "has_orig_problem": bool(orig_prob.strip()),
                    "has_orig_answer": bool(str(row.get("source_answer") or row.get("answer") or "").strip()),
                    "variants": row.get("variants") or [],
                }

    # 3. Source pretest (original problem pretest)
    pre_info: Dict[str, Any] = {
        "path": str(pre_p),
        "exists": pre_p.is_file(),
        "bytes": pre_p.stat().st_size if pre_p.is_file() else 0,
    }
    source_pre_map: Dict[str, float] = {}
    if pre_p.is_file():
        with pre_p.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                sid = str(row.get("source_id", ""))
                if sid not in ge2_set:
                    continue
                ns = int(row.get("n_scored", 0) or 0)
                nc = row.get("n_correct")
                if nc is None:
                    nc = row.get("n_correct_hybrid")
                if nc is not None and ns > 0:
                    source_pre_map[sid] = float(nc) / float(ns)
    pre_info["matched_in_ge2"] = len(source_pre_map)
    pre_info["missing_in_ge2"] = len(ge_2_sids) - len(source_pre_map)
    pre_info["orig_pretest_ge90_in_ge2"] = sum(1 for v in source_pre_map.values() if v >= 0.90)
    report["source_pretest"] = pre_info

    # Dedup all ge2 problems
    dedup_totals: Counter = Counter()
    pool_with_hw: List[Dict[str, Any]] = []
    probs_with_self = 0
    probs_with_author = 0
    probs_with_both = 0
    probs_zero_hw = 0
    probs_missing_in_t023 = 0
    orig_missing_prob = 0
    orig_missing_ans = 0
    self_kept_total = 0
    author_kept_total = 0
    pool_hw_ge90_self = 0
    pool_hw_ge90_author = 0
    pool_hw_missing_pre_self = 0
    pool_hw_missing_pre_author = 0

    for sid in ge_2_sids:
        rec = t023_by_sid.get(sid)
        if rec is None:
            probs_missing_in_t023 += 1
            continue
        if not rec["has_orig_problem"]:
            orig_missing_prob += 1
        if not rec["has_orig_answer"]:
            orig_missing_ans += 1
        self_kept, author_kept, st = dedup_problem_variants(rec["variants"], rec["orig_key"])
        dedup_totals.update(st)
        if self_kept:
            probs_with_self += 1
        if author_kept:
            probs_with_author += 1
        if self_kept and author_kept:
            probs_with_both += 1
        if not self_kept and not author_kept:
            probs_zero_hw += 1
            continue
        self_kept_total += len(self_kept)
        author_kept_total += len(author_kept)
        for v in self_kept:
            if v["p_pre"] is None:
                pool_hw_missing_pre_self += 1
            elif v["p_pre"] >= 0.90:
                pool_hw_ge90_self += 1
        for v in author_kept:
            if v["p_pre"] is None:
                pool_hw_missing_pre_author += 1
            elif v["p_pre"] >= 0.90:
                pool_hw_ge90_author += 1
        all_hw = self_kept + author_kept
        p_vals = [v["p_pre"] for v in all_hw if v["p_pre"] is not None]
        mean_hw_pre = sum(p_vals) / len(p_vals) if p_vals else -1.0
        pool_with_hw.append(
            {
                "source_id": sid,
                "orig_key": rec["orig_key"],
                "self_hw": self_kept,
                "author_hw": author_kept,
                "mean_hw_pre": mean_hw_pre,
                "orig_pre": source_pre_map.get(sid),
            }
        )

    n_hw_probs = len(pool_with_hw)
    t023_info.update(
        {
            "train_rows_read": train_rows_read,
            "non_train_rows_skipped": non_train_rows_skipped,
            "matched_in_ge2": len(t023_by_sid),
            "missing_in_ge2": probs_missing_in_t023,
            "orig_missing_problem": orig_missing_prob,
            "orig_missing_answer": orig_missing_ans,
            "dedup_stats": dict(sorted(dedup_totals.items())),
            "problems_with_any_hw_after_dedup": n_hw_probs,
            "problems_with_self_hw": probs_with_self,
            "problems_with_author_hw": probs_with_author,
            "problems_with_both_hw": probs_with_both,
            "problems_zero_hw_after_dedup": probs_zero_hw,
            "enough_for_200": n_hw_probs >= sample_n,
            "hw_self_after_dedup_total": self_kept_total,
            "hw_author_after_dedup_total": author_kept_total,
            "hw_total_after_dedup": self_kept_total + author_kept_total,
            "hw_per_problem_mean": round((self_kept_total + author_kept_total) / n_hw_probs, 4) if n_hw_probs else 0.0,
            "hw_self_per_problem_mean": round(self_kept_total / n_hw_probs, 4) if n_hw_probs else 0.0,
            "hw_author_per_problem_mean": round(author_kept_total / n_hw_probs, 4) if n_hw_probs else 0.0,
            "pool_hw_ge90_self": pool_hw_ge90_self,
            "pool_hw_ge90_author": pool_hw_ge90_author,
            "pool_hw_ge90_total": pool_hw_ge90_self + pool_hw_ge90_author,
            "pool_hw_missing_pre_self": pool_hw_missing_pre_self,
            "pool_hw_missing_pre_author": pool_hw_missing_pre_author,
        }
    )
    report["t023_train"] = t023_info

    # 4. Simulate seed=42 draw 200 + stratified split half + cross-half collision check
    if n_hw_probs >= sample_n:
        rng = random.Random(seed)
        sorted_pool = list(sorted(pool_with_hw, key=lambda x: x["source_id"]))
        rng.shuffle(sorted_pool)
        chosen = sorted_pool[:sample_n]
        chosen.sort(key=lambda x: (x["mean_hw_pre"], x["source_id"]))
        half_a: List[Dict[str, Any]] = []
        half_b: List[Dict[str, Any]] = []
        for i in range(0, sample_n, 2):
            p0, p1 = chosen[i], chosen[i + 1]
            if rng.random() < 0.5:
                half_a.append(p0)
                half_b.append(p1)
            else:
                half_a.append(p1)
                half_b.append(p0)

        a_orig_keys = [p["orig_key"] for p in half_a]
        b_orig_keys = [p["orig_key"] for p in half_b]
        a_hw_keys = [v["key"] for p in half_a for v in (p["self_hw"] + p["author_hw"])]
        b_hw_keys = [v["key"] for p in half_b for v in (p["self_hw"] + p["author_hw"])]

        col_stats: Counter = Counter()
        sample_hw_self = 0
        sample_hw_author = 0
        sample_hw_ge90_self = 0
        sample_hw_ge90_author = 0
        sample_hw_missing_pre = 0
        sample_orig_ge90 = 0
        sample_orig_missing_pre = 0
        lost_all_self = 0
        lost_all_author = 0
        lost_all_any = 0
        kept_hw_self = 0
        kept_hw_author = 0

        for label, mine, other_orig, other_hw in (
            ("A", half_a, b_orig_keys, b_hw_keys),
            ("B", half_b, a_orig_keys, a_hw_keys),
        ):
            for p in mine:
                if p["orig_pre"] is None:
                    sample_orig_missing_pre += 1
                elif p["orig_pre"] >= 0.90:
                    sample_orig_ge90 += 1
                s_rem = 0
                a_rem = 0
                for origin_key, hw_list in (("self", p["self_hw"]), ("author", p["author_hw"])):
                    for v in hw_list:
                        if origin_key == "self":
                            sample_hw_self += 1
                            if v["p_pre"] is not None and v["p_pre"] >= 0.90:
                                sample_hw_ge90_self += 1
                        else:
                            sample_hw_author += 1
                            if v["p_pre"] is not None and v["p_pre"] >= 0.90:
                                sample_hw_ge90_author += 1
                        if v["p_pre"] is None:
                            sample_hw_missing_pre += 1
                        hit = None
                        for ok in other_orig:
                            hit = overlap_reason(v["key"], ok)
                            if hit is not None:
                                break
                        if hit is not None:
                            col_stats[f"hw_vs_other_orig_{origin_key}_{hit}"] += 1
                            col_stats[f"hw_vs_other_orig_{origin_key}_total"] += 1
                            col_stats["hw_vs_other_orig_all_total"] += 1
                        else:
                            if origin_key == "self":
                                s_rem += 1
                                kept_hw_self += 1
                            else:
                                a_rem += 1
                                kept_hw_author += 1
                        hw_hit = None
                        for oh in other_hw:
                            hw_hit = overlap_reason(v["key"], oh)
                            if hw_hit is not None:
                                break
                        if hw_hit is not None:
                            col_stats[f"diag_hw_vs_other_hw_{origin_key}_{hw_hit}"] += 1
                            col_stats["diag_hw_vs_other_hw_all_total"] += 1
                if p["self_hw"] and s_rem == 0:
                    lost_all_self += 1
                if p["author_hw"] and a_rem == 0:
                    lost_all_author += 1
                if s_rem == 0 and a_rem == 0:
                    lost_all_any += 1

        orig_orig_hits = 0
        for ok_a in a_orig_keys:
            if any(overlap_reason(ok_a, ok_b) is not None for ok_b in b_orig_keys):
                orig_orig_hits += 1

        a_pre = [p["mean_hw_pre"] for p in half_a if p["mean_hw_pre"] >= 0]
        b_pre = [p["mean_hw_pre"] for p in half_b if p["mean_hw_pre"] >= 0]
        post_hw_total = kept_hw_self + kept_hw_author
        report["sample_200_seed42"] = {
            "sample_problems": sample_n,
            "sample_dialogues": sample_n * 2,
            "half_a_problems": len(half_a),
            "half_b_problems": len(half_b),
            "half_a_mean_hw_pre": round(sum(a_pre) / len(a_pre), 6) if a_pre else None,
            "half_b_mean_hw_pre": round(sum(b_pre) / len(b_pre), 6) if b_pre else None,
            "sample_orig_pretest_ge90": sample_orig_ge90,
            "sample_orig_pretest_missing": sample_orig_missing_pre,
            "sample_hw_self_before_cross_drop": sample_hw_self,
            "sample_hw_author_before_cross_drop": sample_hw_author,
            "sample_hw_total_before_cross_drop": sample_hw_self + sample_hw_author,
            "sample_hw_ge90_self": sample_hw_ge90_self,
            "sample_hw_ge90_author": sample_hw_ge90_author,
            "sample_hw_ge90_total": sample_hw_ge90_self + sample_hw_ge90_author,
            "sample_hw_missing_pretest": sample_hw_missing_pre,
            "collisions": dict(sorted(col_stats.items())),
            "diag_cross_half_orig_vs_orig": orig_orig_hits,
            "problems_losing_all_self_hw": lost_all_self,
            "problems_losing_all_author_hw": lost_all_author,
            "problems_losing_all_any_hw": lost_all_any,
            "post_cross_drop_hw_self": kept_hw_self,
            "post_cross_drop_hw_author": kept_hw_author,
            "post_cross_drop_hw_total": post_hw_total,
            "est_exam_attempts_7models_k16": 7 * (post_hw_total + sample_n) * 16,
        }
    else:
        report["sample_200_seed42"] = {"skipped": True, "reason": f"only_{n_hw_probs}_lt_{sample_n}"}

    # 5. Environment, weights, disk & quota
    if check_env:
        report["student_8b"] = check_dir_metadata(stu_p)
        report["packages"] = get_package_versions()
        report["python_executable"] = sys.executable
        report["python_version"] = sys.version.split()[0]
        report["disk_data"] = get_disk_info("/data")
        report["disk_shm"] = get_disk_info("/dev/shm")
        report["quota_s"] = get_quota_summary()
        envs_dir = base / "envs"
        if envs_dir.is_dir():
            report["envs_present"] = sorted(p.name for p in envs_dir.iterdir() if p.is_dir())
        else:
            report["envs_present"] = []

    if n_hw_probs < sample_n:
        report["status"] = "T090_STOP_INSUFFICIENT_PROBLEMS"
        report["rc"] = 2
    else:
        report["status"] = "T090_STAGE0_AUDIT_OK"
        report["rc"] = 0
    report["calls"] = 0
    report["failures"] = 0
    return report


def format_machine_summary(rep: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"status: {rep.get('status')}")
    lines.append(f"rc: {rep.get('rc')}")
    lines.append(f"calls: {rep.get('calls', 0)}")
    lines.append(f"failures: {rep.get('failures', 0)}")
    lines.append(f"hash_computed: {rep.get('hash_computed')}")
    lines.append(f"writes_performed: {rep.get('writes_performed')}")
    lines.append(f"dev_or_test_read: {rep.get('dev_or_test_read')}")
    t53 = rep.get("t053_synth") or {}
    if t53:
        lines.append(f"t053_exists: {t53.get('exists')} bytes={t53.get('bytes')} lines={t53.get('lines_total')}")
        lines.append(
            f"t053_eligible: segs={t53.get('eligible_segments_total')} probs={t53.get('eligible_problems_total')} "
            f"exact_2={t53.get('exact_2_eligible_problems')} ge_2={t53.get('ge_2_eligible_problems')}"
        )
    t23 = rep.get("t023_train") or {}
    if t23:
        lines.append(
            f"enough_for_200: {t23.get('enough_for_200')} probs_with_any_hw={t23.get('problems_with_any_hw_after_dedup')} "
            f"self_hw_probs={t23.get('problems_with_self_hw')} author_hw_probs={t23.get('problems_with_author_hw')} "
            f"both={t23.get('problems_with_both_hw')}"
        )
        lines.append(
            f"hw_after_dedup: self={t23.get('hw_self_after_dedup_total')} author={t23.get('hw_author_after_dedup_total')} "
            f"total={t23.get('hw_total_after_dedup')} mean_per_prob={t23.get('hw_per_problem_mean')}"
        )
    stu = rep.get("student_8b") or {}
    if stu:
        lines.append(
            f"student_8b_ok: {stu.get('exists') and stu.get('safetensors_shards', 0) > 0 and stu.get('has_config_json')} "
            f"shards={stu.get('safetensors_shards')} bytes={stu.get('total_bytes')} is_link={stu.get('is_symlink')}"
        )
    lines.append("---JSON---")
    lines.append(json.dumps(rep, ensure_ascii=False, sort_keys=True))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-090 Stage 0 read-only CPU audit")
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--shm", default=DEFAULT_SHM)
    ap.add_argument("--synth-jsonl", default="")
    ap.add_argument("--t023-jsonl", default="")
    ap.add_argument("--source-pretest-jsonl", default="")
    ap.add_argument("--t041-json", default="")
    ap.add_argument("--train-parquet", default="")
    ap.add_argument("--student-dir", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample-n", type=int, default=200)
    ap.add_argument("--skip-env", action="store_true")
    args = ap.parse_args(argv)

    rep = run_audit(
        base=Path(args.base),
        shm=Path(args.shm),
        synth_jsonl=Path(args.synth_jsonl) if args.synth_jsonl else None,
        t023_jsonl=Path(args.t023_jsonl) if args.t023_jsonl else None,
        source_pretest_jsonl=Path(args.source_pretest_jsonl) if args.source_pretest_jsonl else None,
        t041_json=Path(args.t041_json) if args.t041_json else None,
        train_parquet=Path(args.train_parquet) if args.train_parquet else None,
        student_dir=Path(args.student_dir) if args.student_dir else None,
        seed=int(args.seed),
        sample_n=int(args.sample_n),
        check_env=not bool(args.skip_env),
    )
    print(format_machine_summary(rep))
    return int(rep.get("rc", 0))


if __name__ == "__main__":
    raise SystemExit(main())
