"""T-077 Stage 1/2 startup lock (Inbox #6 & #7):
  1. Enforces ``sft_data_v4`` only (refuses legacy ``sft_data``) + full 4-file SHA-256 assertion.
  2. Verifies Qwen3.6-27B base model directory via ``sha256_dir_manifest`` over all shards/configs:
     - Prints actual path & resolved realpath (no silent fallback).
     - Compares against T-053 base hash records if present (mismatch -> rc=2; absent -> "未核实").
     - Enforces Stage 1 <-> Stage 2 identical baseline manifest lock (mismatch -> rc=2).
  3. Verifies A7 adapter backup ``adapter_model.safetensors`` full SHA-256 (``23b4df39...``).
  4. Optionally reports word-suffix-spared line counts across A7/B3 train & val (zero plaintext).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.t077_state_sft.train_b3_27b import sha256_dir_manifest

FROZEN_V4_DATA_DIR_NAME = "sft_data_v4"
FORBIDDEN_OLD_DIR_NAMES = ("sft_data", "sft_data_v1", "sft_data_v2", "sft_data_v3")

FROZEN_V4_FILE_SHA256: dict[str, str] = {
    "a7_train.jsonl": "3b1f6c17ca915e45bbb91721bb29fb2ea7ee6121742e344dca98bf01a483950b",
    "a7_val.jsonl": "ef1b2abf67bb84c5d37c1eed82acd65114ec0b3a5972309381d8dc348b8bb038",
    "b3_train.jsonl": "b130c5091551d5b2a5e4331e0af7a6dfaf203f11b3ab78fe0ca4e6f653f6e9b8",
    "b3_val.jsonl": "fdf14b9d7f985640307c146fd389cc7876289ef3957e48e1d9ad1362e8724a08",
}

FROZEN_A7_ADAPTER_SHA256 = "23b4df394d853ccc914288cf04f53c30c4de9c9ab9a1cf43b4bbbe292e850693"

_IM_MSG_RE = re.compile(r"<\|im_start\|>([^\n]+)\n(.*?)<\|im_end\|>\n", re.DOTALL)
_WORD_SUFFIX_SPARED_RE = re.compile(
    r"(?im)^[ \t]*\[(Spine|State|Phase|Plan)\](?:ment|ments|ning|ned|s|ed|ing|er|ers|al)\b"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v4_data_dir_and_hashes(
    data_dir: Path,
    *,
    expected_hashes: Mapping[str, str] = FROZEN_V4_FILE_SHA256,
    required_dir_name: str = FROZEN_V4_DATA_DIR_NAME,
) -> dict[str, Any]:
    raw_path = Path(data_dir)
    resolved = raw_path.resolve() if raw_path.exists() else raw_path

    if raw_path.name in FORBIDDEN_OLD_DIR_NAMES or resolved.name in FORBIDDEN_OLD_DIR_NAMES:
        raise ValueError(
            f"REFUSED: data_dir points to forbidden legacy directory ({raw_path} -> {resolved}); "
            f"only {required_dir_name} is allowed"
        )
    if resolved.name != required_dir_name:
        raise ValueError(
            f"REFUSED: data_dir basename must be {required_dir_name!r}, got {resolved.name!r} ({resolved})"
        )
    if not resolved.is_dir():
        raise FileNotFoundError(f"REFUSED: data_dir does not exist: {resolved}")

    actual_hashes: dict[str, str] = {}
    mismatches: list[str] = []
    for fname, exp_sha in expected_hashes.items():
        fpath = resolved / fname
        if not fpath.is_file():
            mismatches.append(f"{fname}: MISSING")
            continue
        got = sha256_file(fpath)
        actual_hashes[fname] = got
        if got != exp_sha:
            mismatches.append(f"{fname}: expected={exp_sha} actual={got}")

    if mismatches:
        raise ValueError("REFUSED: SHA-256 verification failed: " + "; ".join(mismatches))

    return {
        "ok": True,
        "data_dir": str(resolved),
        "verified_files": actual_hashes,
    }


def _load_t053_base_reference_hashes(ref_paths: Sequence[Path]) -> tuple[dict[str, str], list[str]]:
    """Parse T-053 base Qwen3.6-27B hash records (sha256_27B.txt and/or weights_templates.json)."""
    ref: dict[str, str] = {}
    sources: list[str] = []
    for p in ref_paths:
        if not p.is_file():
            continue
        if p.suffix == ".txt":
            found_any = False
            for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = ln.strip().split()
                if len(parts) >= 2 and len(parts[0]) == 64:
                    fname = Path(parts[-1].lstrip("*")).name
                    ref[fname] = parts[0].lower()
                    found_any = True
            if found_any:
                sources.append(str(p))
        elif p.suffix == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            qfiles = ((data.get("qwen27b") or {}).get("files")) or {}
            found_any = False
            for fname, meta in qfiles.items():
                if isinstance(meta, dict) and meta.get("sha256"):
                    ref[Path(str(fname)).name] = str(meta["sha256"]).lower()
                    found_any = True
            if found_any:
                sources.append(str(p))
    return ref, sources


def verify_base_model_and_lock(
    base_model_dir: Path,
    *,
    manifest_lock_path: Optional[Path] = None,
    t053_ref_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    """Compute ``sha256_dir_manifest`` on ``base_model_dir``, check T-053 ref, and enforce Stage 1/2 lock."""
    raw = Path(base_model_dir)
    if not raw.exists() or not raw.is_dir():
        raise FileNotFoundError(f"REFUSED: base_model_dir missing: {raw}")
    resolved = raw.resolve()

    manifest = sha256_dir_manifest(resolved)
    if manifest["n_files"] == 0:
        raise ValueError(f"REFUSED: base_model_dir contains 0 manifest files: {resolved}")
    by_name = {e["name"]: e["sha256"] for e in manifest["files"]}

    # 1. Compare against T-053 reference records if available
    t053_ref, ref_sources = _load_t053_base_reference_hashes(t053_ref_paths)
    if t053_ref:
        ref_mismatches: list[str] = []
        matched = 0
        for fname, exp_sha in sorted(t053_ref.items()):
            got = by_name.get(fname)
            if got is None:
                # Some non-safetensors/json files may not be in sha256_dir_manifest; hash directly if present
                fp = resolved / fname
                if fp.is_file():
                    got = sha256_file(fp)
            if got is None:
                ref_mismatches.append(f"{fname}: MISSING")
            elif got != exp_sha:
                ref_mismatches.append(f"{fname}: expected={exp_sha} actual={got}")
            else:
                matched += 1
        if ref_mismatches:
            raise ValueError("REFUSED: base model mismatches T-053 record: " + "; ".join(ref_mismatches[:5]))
        t053_status = f"MATCHED ({matched}/{len(t053_ref)} files)"
    else:
        t053_status = "未核实"

    # 2. Enforce Stage 1 <-> Stage 2 baseline manifest lock
    lock_status = "NO_LOCK_PATH"
    if manifest_lock_path is not None:
        lp = Path(manifest_lock_path)
        if lp.is_file():
            locked = json.loads(lp.read_text(encoding="utf-8"))
            if locked.get("manifest_sha256") != manifest["manifest_sha256"]:
                raise ValueError(
                    f"REFUSED: base model manifest_sha256={manifest['manifest_sha256']} != "
                    f"locked baseline {locked.get('manifest_sha256')} ({lp})"
                )
            if locked.get("files") != manifest["files"]:
                raise ValueError(f"REFUSED: base model per-file manifest differs from locked baseline ({lp})")
            lock_status = "MATCHED_LOCK"
        else:
            lp.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "base_model_path": str(raw),
                "base_model_realpath": str(resolved),
                "t053_base_record_status": t053_status,
                "t053_ref_sources": ref_sources,
                **manifest,
            }
            fd = os.open(lp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, sort_keys=True)
            lock_status = "CREATED_BASELINE"

    return {
        "ok": True,
        "base_model_path": str(raw),
        "base_model_realpath": str(resolved),
        "n_files": manifest["n_files"],
        "total_bytes": manifest["total_bytes"],
        "manifest_sha256": manifest["manifest_sha256"],
        "t053_base_record_status": t053_status,
        "t053_ref_sources": ref_sources,
        "base_manifest_lock_status": lock_status,
        "base_manifest_lock_path": str(manifest_lock_path) if manifest_lock_path is not None else "",
    }


def verify_a7_adapter_backup(
    a7_adapter_dir: Path,
    *,
    expected_sha256: str = FROZEN_A7_ADAPTER_SHA256,
) -> dict[str, Any]:
    """Verify A7 adapter backup ``adapter_model.safetensors`` matches T-053 locked SHA-256."""
    raw = Path(a7_adapter_dir)
    fpath = raw / "adapter_model.safetensors"
    if not fpath.is_file():
        raise FileNotFoundError(f"REFUSED: A7 adapter file missing: {fpath}")
    got = sha256_file(fpath)
    if got != expected_sha256:
        raise ValueError(
            f"REFUSED: A7 adapter_model.safetensors SHA-256 mismatch: expected={expected_sha256} actual={got}"
        )
    return {
        "ok": True,
        "a7_adapter_dir": str(raw),
        "a7_adapter_realpath": str(fpath.resolve()),
        "adapter_model_safetensors_sha256": got,
    }


def _extract_private_think_segments(rec: Mapping[str, Any]) -> tuple[str, list[str]]:
    comp = str(rec.get("completion_text") or "")
    target_think = ""
    if "</think>" in comp:
        before = comp.split("</think>", 1)[0]
        target_think = before.split("<think>")[-1]

    hist_thinks: list[str] = []
    prompt = str(rec.get("prompt_text") or "")
    for m in _IM_MSG_RE.finditer(prompt):
        if m.group(1) == "assistant":
            cnt = m.group(2)
            if "</think>" in cnt:
                hist_thinks.append(cnt.split("</think>", 1)[0].split("<think>")[-1])
    return target_think, hist_thinks


def count_word_suffix_spared_lines(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    target_lines = 0
    target_examples = 0
    history_lines = 0
    history_turns = 0
    for rec in rows:
        t_th, h_ths = _extract_private_think_segments(rec)
        tm = len(_WORD_SUFFIX_SPARED_RE.findall(t_th))
        if tm > 0:
            target_lines += tm
            target_examples += 1
        for h_th in h_ths:
            hm = len(_WORD_SUFFIX_SPARED_RE.findall(h_th))
            if hm > 0:
                history_lines += hm
                history_turns += 1
    return {
        "n_examples": len(rows),
        "target_spared_lines": target_lines,
        "target_spared_examples": target_examples,
        "history_spared_lines": history_lines,
        "history_spared_turns": history_turns,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-077 Stage 1/2 sft_data_v4 + base + A7 lock")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--base-model", default="")
    ap.add_argument("--base-manifest-lock", default="")
    ap.add_argument("--t053-ref", action="append", default=[])
    ap.add_argument("--a7-adapter-dir", default="")
    ap.add_argument("--count-suffix-spared", action="store_true")
    ap.add_argument("--out-json", default="")
    a = ap.parse_args(argv)

    try:
        res = verify_v4_data_dir_and_hashes(Path(a.data_dir))
        if a.base_model:
            res["base_model_lock"] = verify_base_model_and_lock(
                Path(a.base_model),
                manifest_lock_path=Path(a.base_manifest_lock) if a.base_manifest_lock else None,
                t053_ref_paths=[Path(x) for x in a.t053_ref if x],
            )
        if a.a7_adapter_dir:
            res["a7_adapter_lock"] = verify_a7_adapter_backup(Path(a.a7_adapter_dir))
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        print("status: T077_V4_DATA_LOCK_FAIL")
        print("rc: 2")
        print("calls: 0")
        print("failures: 1")
        return 2

    if a.count_suffix_spared:
        d = Path(res["data_dir"])
        res["word_suffix_spared"] = {
            "a7_train": count_word_suffix_spared_lines(_load_jsonl(d / "a7_train.jsonl")),
            "a7_val": count_word_suffix_spared_lines(_load_jsonl(d / "a7_val.jsonl")),
            "b3_train": count_word_suffix_spared_lines(_load_jsonl(d / "b3_train.jsonl")),
            "b3_val": count_word_suffix_spared_lines(_load_jsonl(d / "b3_val.jsonl")),
        }

    if a.out_json:
        out = Path(a.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, sort_keys=True)

    print("status: T077_V4_DATA_LOCK_PASS")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"data_dir: {res['data_dir']}")
    for fn, digest in sorted(res["verified_files"].items()):
        print(f"data_sha256_{fn}: {digest}")
    if "base_model_lock" in res:
        bm = res["base_model_lock"]
        print(f"base_model_path: {bm['base_model_path']}")
        print(f"base_model_realpath: {bm['base_model_realpath']}")
        print(f"base_manifest_sha256: {bm['manifest_sha256']}")
        print(f"base_manifest_files_bytes: {bm['n_files']} files / {bm['total_bytes']} bytes")
        print(f"t053_base_record_status: {bm['t053_base_record_status']}")
        print(f"base_manifest_lock_status: {bm['base_manifest_lock_status']}")
    if "a7_adapter_lock" in res:
        al = res["a7_adapter_lock"]
        print(f"a7_adapter_realpath: {al['a7_adapter_realpath']}")
        print(f"a7_adapter_sha256: {al['adapter_model_safetensors_sha256']}")
    if "word_suffix_spared" in res:
        ws = res["word_suffix_spared"]
        print(
            "word_suffix_spared_target_lines: "
            f"a7_train={ws['a7_train']['target_spared_lines']} a7_val={ws['a7_val']['target_spared_lines']} "
            f"b3_train={ws['b3_train']['target_spared_lines']} b3_val={ws['b3_val']['target_spared_lines']}"
        )
        print(
            "word_suffix_spared_history_lines: "
            f"a7_train={ws['a7_train']['history_spared_lines']} a7_val={ws['a7_val']['history_spared_lines']} "
            f"b3_train={ws['b3_train']['history_spared_lines']} b3_val={ws['b3_val']['history_spared_lines']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
