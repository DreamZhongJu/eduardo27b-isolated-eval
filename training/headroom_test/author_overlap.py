"""CPU-only overlap check between T-038 100 dev problems and author datasets (T-038 Inbox #4/#6).

Uses T-023 exact problem normalization (NFKC + strip LaTeX spacing + strip whitespace).
Privacy guarantee: NEVER prints or writes problem/answer/variant text to stdout/stderr/summaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.routeA_reward.stage2_dev_sim import DEFAULT_BASE, file_sha256

AUTHOR_DATASET_ID = "dmacjam/eduardoRL-transfer-dataset"
AUTHOR_DATASET_REV = "5d7529f06359f31b692c92634f5cc11c8b7953af"

# Exact T-023 normalization (routeA_data/normalize.py)
LATEX_SPACE_RE = re.compile(
    r"\\(?:qquad|quad|enspace|thinspace|medspace|thickspace|,|;|:|!|[ \t])"
    r"|\\hspace\*?\{[^}]*\}"
    r"|~"
)
WHITESPACE_RE = re.compile(r"\s+")


def normalize_problem_text(text: str) -> str:
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = LATEX_SPACE_RE.sub("", normalized)
    normalized = WHITESPACE_RE.sub("", normalized)
    return normalized


def problem_text_hash(text: str) -> str:
    return hashlib.sha256(normalize_problem_text(text).encode("utf-8")).hexdigest()


def _extract_parquet_records(parquet_path: Path) -> list[dict[str, Any]]:
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    out: list[dict[str, Any]] = []
    for idx in range(len(df)):
        ei_raw = df.iloc[idx]["extra_info"]
        ei = dict(ei_raw) if isinstance(ei_raw, dict) else json.loads(str(ei_raw))
        prob = str(ei.get("problem") or "")
        out.append(
            {
                "source_id": str(ei.get("source_id") or idx),
                "hash": problem_text_hash(prob),
                "has_transfer_problem": bool(str(ei.get("transfer_problem") or "").strip()),
                "has_pre_solve_rate_transfer": ei.get("pre_solve_rate_transfer_problem") is not None,
                "transfer_problem": ei.get("transfer_problem"),
                "transfer_answer": ei.get("transfer_answer"),
                "pre_solve_rate_transfer_problem": ei.get("pre_solve_rate_transfer_problem"),
            }
        )
    return out


def _index_by_hash(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for r in rows:
        h = r["hash"]
        if h not in idx:
            idx[h] = r
        elif (r["has_transfer_problem"] and r["has_pre_solve_rate_transfer"]) and not (
            idx[h]["has_transfer_problem"] and idx[h]["has_pre_solve_rate_transfer"]
        ):
            idx[h] = r
    return idx


def _find_local_raw_author_train(search_roots: list[Path]) -> Optional[Path]:
    """Locate cached/raw 10,000-row eduardoRL train parquet locally without touching test splits."""
    for root in search_roots:
        if not root or not root.is_dir():
            continue
        for cand in sorted(root.rglob("*.parquet")):
            lname = cand.name.lower()
            if "test" in lname or "val" in lname or "all_test" in lname:
                continue
            if not any(k in lname for k in ("train", "eduardo")):
                continue
            try:
                sha = file_sha256(cand)
                if sha.startswith("5171c989"):
                    return cand
                # Also accept train_<rev12>.parquet cached previously from hf-mirror
                if cand.name.startswith(f"train_{AUTHOR_DATASET_REV[:12]}") and cand.stat().st_size > 1_000_000:
                    return cand
            except Exception:
                continue
    return None


def _df_to_author_rows(df: Any) -> list[dict[str, Any]]:
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for i in range(len(df)):
        item = df.iloc[i]
        prob = str(item.get("problem") or "")
        tp = item.get("transfer_problem")
        ta = item.get("transfer_answer")
        pre_tr = item.get("pre_solve_rate_transfer_problem")
        if pd.isna(pre_tr):
            pre_tr = None
        rows.append(
            {
                "source_id": str(i),
                "hash": problem_text_hash(prob),
                "has_transfer_problem": bool(str("" if pd.isna(tp) else tp).strip()),
                "has_pre_solve_rate_transfer": pre_tr is not None,
                "transfer_problem": None if pd.isna(tp) else str(tp),
                "transfer_answer": None if pd.isna(ta) else str(ta),
                "pre_solve_rate_transfer_problem": None if pre_tr is None else float(pre_tr),
            }
        )
    return rows


def _load_hf_author_train(
    revision: str = AUTHOR_DATASET_REV,
    mirror_endpoint: str = "https://hf-mirror.com",
    cache_dir: Optional[Path] = None,
    local_search_roots: Optional[list[Path]] = None,
) -> tuple[list[dict[str, Any]], str]:
    """Load train split of dmacjam/eduardoRL-transfer-dataset via local raw file, cache, or hf-mirror."""
    import pandas as pd

    local_raw = _find_local_raw_author_train(local_search_roots or [])
    if local_raw is not None:
        return _df_to_author_rows(pd.read_parquet(local_raw)), f"local_raw:{local_raw}"

    for k in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN",
              "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
              "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(k, None)
    # Must be set BEFORE importing datasets / huggingface_hub (they bind ENDPOINT at import time).
    os.environ["HF_ENDPOINT"] = mirror_endpoint
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    rows: list[dict[str, Any]] = []
    # 1) Offline HF datasets cache first (0 network)
    try:
        import datasets

        dl_cfg = datasets.DownloadConfig(local_files_only=True)
        ds = datasets.load_dataset(
            AUTHOR_DATASET_ID, split="train", revision=revision, download_config=dl_cfg
        )
        for i, item in enumerate(ds):
            prob = str(item.get("problem") or "")
            tp = item.get("transfer_problem")
            ta = item.get("transfer_answer")
            pre_tr = item.get("pre_solve_rate_transfer_problem")
            rows.append(
                {
                    "source_id": str(i),
                    "hash": problem_text_hash(prob),
                    "has_transfer_problem": bool(str(tp or "").strip()),
                    "has_pre_solve_rate_transfer": pre_tr is not None,
                    "transfer_problem": tp,
                    "transfer_answer": ta,
                    "pre_solve_rate_transfer_problem": pre_tr,
                }
            )
        return rows, "offline_cache"
    except Exception:
        pass

    # 2) Direct parquet download from hf-mirror.com via /usr/bin/curl (avoid conda curl:4) or urllib
    import subprocess
    import urllib.request

    target_dir = cache_dir or Path(os.environ.get("HF_HOME", "/tmp")) / "author_transfer_mirror"
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    pq_path = target_dir / f"train_{revision[:12]}.parquet"
    url = (
        f"{mirror_endpoint.rstrip('/')}/datasets/{AUTHOR_DATASET_ID}"
        f"/resolve/{revision}/data/train-00000-of-00001.parquet"
    )
    if not pq_path.is_file() or pq_path.stat().st_size == 0:
        tmp_pq = pq_path.with_suffix(".parquet.tmp")
        sys_curl = "/usr/bin/curl" if os.path.exists("/usr/bin/curl") else "curl"
        downloaded = False
        for cmd in (
            [sys_curl, "--noproxy", "*", "-fsSL", "--connect-timeout", "20", "--max-time", "120", url, "-o", str(tmp_pq)],
            [sys_curl, "-fsSL", "--connect-timeout", "20", "--max-time", "120", url, "-o", str(tmp_pq)],
        ):
            try:
                subprocess.run(cmd, check=True)
                if tmp_pq.is_file() and tmp_pq.stat().st_size > 0:
                    os.replace(tmp_pq, pq_path)
                    downloaded = True
                    break
            except Exception:
                continue
        if not downloaded:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with opener.open(req, timeout=90) as resp, tmp_pq.open("wb") as out:
                out.write(resp.read())
            os.replace(tmp_pq, pq_path)

    return _df_to_author_rows(pd.read_parquet(pq_path)), f"direct_mirror:{mirror_endpoint}"


def compute_overlap_stats(
    dev_rows: list[dict[str, Any]],
    ref_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    matched = 0
    matched_with_tp = 0
    matched_with_pre = 0
    matched_with_both = 0
    for d in dev_rows:
        hit = ref_index.get(d["hash"])
        if hit is None:
            continue
        matched += 1
        if hit["has_transfer_problem"]:
            matched_with_tp += 1
        if hit["has_pre_solve_rate_transfer"]:
            matched_with_pre += 1
        if hit["has_transfer_problem"] and hit["has_pre_solve_rate_transfer"]:
            matched_with_both += 1
    return {
        "dev_total": len(dev_rows),
        "matched": matched,
        "matched_with_transfer_problem": matched_with_tp,
        "matched_with_pre_solve_rate_transfer": matched_with_pre,
        "matched_with_both": matched_with_both,
    }


def check_author_overlap(
    *,
    dev_val_parquet: Path,
    author_val_parquet: Path,
    author_train_parquet: Optional[Path] = None,
    load_hf_train: bool = True,
    hf_rows_override: Optional[list[dict[str, Any]]] = None,
    lookup_out: Optional[Path] = None,
) -> dict[str, Any]:
    """Compare 100 dev problems against T-017 val/train parquets and HF dataset train split."""
    dev_rows = _extract_parquet_records(dev_val_parquet)

    t017_val_info: dict[str, Any] = {
        "path": str(author_val_parquet),
        "exists": author_val_parquet.is_file(),
    }
    t017_val_rows: list[dict[str, Any]] = []
    if author_val_parquet.is_file():
        t017_val_rows = _extract_parquet_records(author_val_parquet)
        t017_val_info.update(
            {
                "rows": len(t017_val_rows),
                "sha256": file_sha256(author_val_parquet),
                **compute_overlap_stats(dev_rows, _index_by_hash(t017_val_rows)),
            }
        )

    t017_train_info: dict[str, Any] = {
        "path": str(author_train_parquet) if author_train_parquet else None,
        "exists": bool(author_train_parquet and author_train_parquet.is_file()),
    }
    t017_train_rows: list[dict[str, Any]] = []
    if author_train_parquet is not None and author_train_parquet.is_file():
        t017_train_rows = _extract_parquet_records(author_train_parquet)
        t017_train_info.update(
            {
                "rows": len(t017_train_rows),
                "sha256": file_sha256(author_train_parquet),
                **compute_overlap_stats(dev_rows, _index_by_hash(t017_train_rows)),
            }
        )

    hf_info: dict[str, Any] = {"dataset": f"{AUTHOR_DATASET_ID}@{AUTHOR_DATASET_REV[:7]}", "checked": False}
    hf_rows: list[dict[str, Any]] = []
    if hf_rows_override is not None:
        hf_rows = hf_rows_override
        hf_info.update(
            {
                "checked": True,
                "source": "override",
                "rows": len(hf_rows),
                **compute_overlap_stats(dev_rows, _index_by_hash(hf_rows)),
            }
        )
    elif load_hf_train:
        try:
            search_roots = [
                author_val_parquet.parent.parent,
                Path(os.environ.get("HF_HOME", "/tmp")),
            ]
            hf_rows, src = _load_hf_author_train(local_search_roots=search_roots)
            hf_info.update(
                {
                    "checked": True,
                    "source": src,
                    "rows": len(hf_rows),
                    **compute_overlap_stats(dev_rows, _index_by_hash(hf_rows)),
                }
            )
        except Exception as exc:
            hf_info["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"

    # Combined train+val pool (excluding test split!)
    t017_train_idx = _index_by_hash(t017_train_rows)
    t017_train_source_ids = sorted(
        d["source_id"] for d in dev_rows if d["hash"] in t017_train_idx
    )
    t017_train_set = set(t017_train_source_ids)
    combined_idx = _index_by_hash(t017_val_rows + t017_train_rows + hf_rows)
    combined_stats = compute_overlap_stats(dev_rows, combined_idx)
    author_line_mode = (
        "SAME_DIALOGUES_EXTRA_POSTTEST"
        if combined_stats["matched_with_both"] >= 80
        else "SEPARATE_T017_VAL_100"
    )

    if lookup_out is not None and combined_stats["matched_with_both"] >= 80:
        lookup = {}
        for d in dev_rows:
            hit = combined_idx.get(d["hash"])
            if hit and hit["has_transfer_problem"] and hit["has_pre_solve_rate_transfer"]:
                lookup[d["source_id"]] = {
                    "transfer_problem": str(hit["transfer_problem"]),
                    "transfer_answer": str(hit["transfer_answer"]),
                    "pre_solve_rate_transfer_problem": float(hit["pre_solve_rate_transfer_problem"]),
                    "in_t017_train": d["source_id"] in t017_train_set,
                }
        lookup_out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lookup_out.write_text(json.dumps(lookup, ensure_ascii=False), encoding="utf-8")
        os.chmod(lookup_out, 0o600)

    return {
        "dev_val_parquet": str(dev_val_parquet),
        "dev_rows": len(dev_rows),
        "t017_val": t017_val_info,
        "t017_train": t017_train_info,
        "t017_train_source_ids": t017_train_source_ids,
        "hf_author_train": hf_info,
        "combined_train_val": combined_stats,
        "author_line_mode": author_line_mode,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU-only overlap check vs author dataset.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--dev-val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--author-val-parquet", type=Path, default=None)
    ap.add_argument("--author-train-parquet", type=Path, default=None)
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--lookup-out", type=Path, default=None)
    args = ap.parse_args()

    base = args.base.resolve()
    auth_val = args.author_val_parquet or (base / "data" / "author_prepared" / "val.parquet")
    auth_train = args.author_train_parquet or (base / "data" / "author_prepared" / "train.parquet")
    res = check_author_overlap(
        dev_val_parquet=args.dev_val_parquet,
        author_val_parquet=auth_val,
        author_train_parquet=auth_train,
        load_hf_train=not args.skip_hf,
        lookup_out=args.lookup_out,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"author_overlap_matched: {res['combined_train_val']['matched']}/{res['dev_rows']}")
    print(f"author_overlap_with_transfer: {res['combined_train_val']['matched_with_both']}/{res['dev_rows']}")
    print(f"author_line_mode: {res['author_line_mode']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
