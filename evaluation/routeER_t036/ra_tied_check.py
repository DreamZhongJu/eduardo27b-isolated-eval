#!/usr/bin/env python3
"""T-036 RA-2, extra item (inbox #14, read only, not part of the gate): the one tensor route A's fp32
checkpoint has and base lacks -- is it lm_head.weight, and is it bit-identical to embed_tokens?
Same question for route A's bf16 export, plus tie_word_embeddings from the config files.
CPU only, read-only; prints names, shapes and booleans, never weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from common_t036 import (  # noqa: E402
    BASE_MODEL_DIR,
    FSDPShardReader,
    TensorReader,
    canonical_name,
    safetensors_key_map,
    write_json_atomic,
)


def log(msg: str) -> None:
    print(msg, flush=True)


def tie_flags(model_dir: Path) -> Dict[str, Any]:
    """tie_word_embeddings at the top level and in text_config, as written in config.json."""
    p = Path(model_dir) / "config.json"
    if not p.is_file():
        return {"config": None}
    cfg = json.loads(p.read_text(encoding="utf-8"))
    return {"top": cfg.get("tie_word_embeddings"), "text_config": (cfg.get("text_config") or {}).get("tie_word_embeddings")}


def compare_extra(get, keys: List[str], base_canon: set) -> Dict[str, Any]:
    """Keys absent from base, each compared with the source's own embed_tokens."""
    canon = {canonical_name(k): k for k in keys}
    emb = [k for c, k in canon.items() if c.endswith("embed_tokens.weight") and "visual" not in c]
    out: Dict[str, Any] = {"embed_key": emb[0] if emb else None, "extra": []}
    e = get(emb[0]) if emb else None
    for c in sorted(set(canon) - base_canon):
        t = get(canon[c])
        row = {"name": canon[c], "canonical": c, "shape": list(t.shape), "dtype": str(t.dtype),
               "is_lm_head": c.endswith("lm_head.weight")}
        if e is not None:
            row["same_shape_as_embed"] = list(t.shape) == list(e.shape)
            row["bit_identical_to_embed"] = bool(row["same_shape_as_embed"] and t.dtype == e.dtype and torch.equal(t, e))
            if row["same_shape_as_embed"] and not row["bit_identical_to_embed"]:
                row["max_abs_diff_to_embed"] = float((t.float() - e.float()).abs().max())
        out["extra"].append(row)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--base-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--ckpt-step", type=Path, required=True, help="route A global_step_100 (fp32 FSDP)")
    ap.add_argument("--export-dir", type=Path, required=True, help="route A exports/step_100 (bf16)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)

    res: Dict[str, Any] = {"status": "T036_RA_TIED_CHECK_DONE", "rc": 0}
    try:
        bmap = safetensors_key_map(args.base_dir)
        base_canon = {canonical_name(k) for k in bmap}
        res["tie_word_embeddings"] = {"base": tie_flags(args.base_dir), "routea_export": tie_flags(args.export_dir),
                                      "routea_ckpt_hf": tie_flags(args.ckpt_step / "actor" / "huggingface")}
        cr = FSDPShardReader(args.ckpt_step / "actor")
        res["ckpt"] = compare_extra(cr.get, cr.keys(), base_canon)
        del cr
        emap = safetensors_key_map(args.export_dir)
        er = TensorReader(emap)
        res["export"] = compare_extra(er.get, list(emap), base_canon)
    except Exception as exc:  # noqa: BLE001 -- reported, never blocks RA-2
        res.update(status="T036_RA_TIED_CHECK_FAILED", rc=1, error=f"{type(exc).__name__}: {str(exc)[:300]}")
    write_json_atomic(args.out, res)
    for k, v in res.items():
        log(f"[tied] {k}: {json.dumps(v)}")
    return int(res["rc"])


if __name__ == "__main__":
    sys.exit(main())
