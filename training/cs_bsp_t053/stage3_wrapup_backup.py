"""T-053 Stage 3 wrapup (Inbox item 8B): pure CPU, 0 GPU, zero text output.

Steps executed in order:
  1. Locate and hash-verify the persistent /data copy of Qwen3.6-27B (never copies 54G; stops if
     missing, not under /data/, or any SHA-256 mismatches).
  2. Copy /dev/shm/.../t053_work/sft_best_adapter -> runs/t053_cs_bsp_27b_v1/sft_best_adapter_backup/
     with pre/post per-file SHA-256 verification and SHA256SUMS manifest; also persist held-out
     val-347 ID-only list and training config metadata under runs/t053_cs_bsp_27b_v1/stage2_sft/.
  3. Re-merge on CPU from the /data adapter backup + /data base into
     /dev/shm/zhujie_a_group/t053_work/remerge_check/ and compare every safetensors shard SHA-256
     against existing /dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged/:
       * If all shards match: delete remerge_check/ (keep cs_bsp_27b_sft_merged/).
       * If any shard mismatches: keep BOTH and exit rc=2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t053.sft_smoke_27b import _assert_inside_work


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256_manifest(path: Path) -> dict[str, str]:
    """Parse standard ``<64-hex>  <filename>`` lines (ignoring blank/comment lines)."""
    out: dict[str, str] = {}
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 1)
        if len(parts) != 2:
            continue
        digest, fname = parts[0].lower(), parts[1].strip()
        if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            fname = fname.lstrip("*").lstrip("./")
            out[fname] = digest
    return out


def verify_persistent_base_copy(
    *,
    base_candidates: Sequence[Path],
    sha256_txt: Optional[Path] = None,
    stage1_weights_json: Optional[Path] = None,
    require_prefix: str = "/data/",
) -> dict[str, Any]:
    """Step 1: verify persistent Qwen3.6-27B copy exists under ``require_prefix`` and passes hashes."""
    resolved_dir: Optional[Path] = None
    checked_candidates: list[dict[str, Any]] = []
    for cand in base_candidates:
        exists = cand.exists()
        real = str(Path(os.path.realpath(str(cand)))) if exists else ""
        is_dir = cand.is_dir() and (cand / "config.json").is_file()
        under_prefix = real.startswith(require_prefix) if require_prefix else True
        checked_candidates.append(
            {"candidate": str(cand), "exists": exists, "realpath": real, "is_model_dir": is_dir, "under_prefix": under_prefix}
        )
        if is_dir and under_prefix and resolved_dir is None:
            resolved_dir = Path(real)

    if resolved_dir is None:
        return {
            "ok": False,
            "reason": "PERSISTENT_BASE_NOT_FOUND_UNDER_DATA",
            "resolved_dir": None,
            "checked_candidates": checked_candidates,
        }

    # Build expected hash table from sha256_27B.txt and/or Stage 1 weights_templates.json
    expected: dict[str, str] = {}
    sources_used: list[str] = []
    if sha256_txt is not None and sha256_txt.is_file():
        m = parse_sha256_manifest(sha256_txt)
        for k, v in m.items():
            expected[Path(k).name] = v
        if m:
            sources_used.append(str(sha256_txt))

    stage1_expected: dict[str, str] = {}
    if stage1_weights_json is not None and stage1_weights_json.is_file():
        data = json.loads(stage1_weights_json.read_text(encoding="utf-8"))
        qfiles = ((data.get("qwen27b") or {}).get("files")) or {}
        for fname, meta in qfiles.items():
            if isinstance(meta, dict) and meta.get("sha256"):
                stage1_expected[str(fname)] = str(meta["sha256"]).lower()
        if stage1_expected:
            sources_used.append(str(stage1_weights_json))

    # Merge expectations (flag if the two reference manifests themselves disagree)
    manifest_conflicts: list[str] = []
    for fname, sha in stage1_expected.items():
        if fname in expected and expected[fname] != sha:
            manifest_conflicts.append(fname)
        expected.setdefault(fname, sha)

    if not expected:
        return {
            "ok": False,
            "reason": "NO_HASH_MANIFEST_AVAILABLE",
            "resolved_dir": str(resolved_dir),
            "checked_candidates": checked_candidates,
            "sources_used": sources_used,
        }

    t0 = time.monotonic()
    verified: dict[str, str] = {}
    issues: list[str] = []
    total_bytes = 0
    for fname, exp_sha in sorted(expected.items()):
        fp = resolved_dir / fname
        if not fp.is_file():
            issues.append(f"{fname}:MISSING")
            continue
        got_sha = sha256_file(fp)
        total_bytes += int(fp.stat().st_size)
        if got_sha != exp_sha:
            issues.append(f"{fname}:SHA_MISMATCH({got_sha[:12]}!={exp_sha[:12]})")
            continue
        verified[fname] = got_sha

    ok = (not issues) and (not manifest_conflicts) and (len(verified) == len(expected))
    return {
        "ok": bool(ok),
        "reason": "VERIFIED" if ok else "HASH_OR_FILE_MISMATCH",
        "resolved_dir": str(resolved_dir),
        "sources_used": sources_used,
        "n_expected": len(expected),
        "n_verified": len(verified),
        "total_bytes_verified": total_bytes,
        "manifest_conflicts": manifest_conflicts,
        "issues": issues,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "checked_candidates": checked_candidates,
    }


def backup_adapter_with_sha256(
    *,
    src_adapter_dir: Path,
    dst_backup_dir: Path,
) -> dict[str, Any]:
    """Step 2a: copy adapter dir to /data with pre/post per-file SHA-256 verification and SHA256SUMS."""
    if not src_adapter_dir.is_dir():
        raise FileNotFoundError(f"missing source adapter dir: {src_adapter_dir}")
    src_files = sorted(p for p in src_adapter_dir.rglob("*") if p.is_file())
    if not src_files:
        raise RuntimeError(f"source adapter dir is empty: {src_adapter_dir}")

    t0 = time.monotonic()
    dst_backup_dir.mkdir(parents=True, exist_ok=True)
    file_records: list[dict[str, Any]] = []
    mismatches: list[str] = []
    sum_lines: list[str] = []
    total_bytes = 0

    for sp in src_files:
        rel = str(sp.relative_to(src_adapter_dir)).replace("\\", "/")
        if rel == "SHA256SUMS":
            continue
        dp = dst_backup_dir / rel
        dp.parent.mkdir(parents=True, exist_ok=True)
        src_size = int(sp.stat().st_size)
        src_sha = sha256_file(sp)
        shutil.copy2(sp, dp)
        with dp.open("rb") as f:
            os.fsync(f.fileno())
        dst_size = int(dp.stat().st_size)
        dst_sha = sha256_file(dp)
        os.chmod(dp, 0o600)
        matched = (src_size == dst_size) and (src_sha == dst_sha)
        if not matched:
            mismatches.append(rel)
        total_bytes += dst_size
        file_records.append(
            {"file": rel, "bytes": dst_size, "sha256": dst_sha, "matched": matched}
        )
        sum_lines.append(f"{dst_sha}  {rel}\n")

    sums_path = dst_backup_dir / "SHA256SUMS"
    fd = os.open(sums_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.writelines(sum_lines)

    return {
        "ok": len(mismatches) == 0 and len(file_records) > 0,
        "src_dir": str(src_adapter_dir),
        "dst_dir": str(dst_backup_dir),
        "sha256sums_path": str(sums_path),
        "n_files": len(file_records),
        "total_bytes": total_bytes,
        "mismatches": mismatches,
        "files": file_records,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def persist_repro_metadata(
    *,
    val_jsonl: Optional[Path],
    history_json: Path,
    adapter_backup_dir: Path,
    stage2_sft_dir: Path,
) -> dict[str, Any]:
    """Step 2b: ensure val-347 ID-only list, training config, and history SHA-256 live on /data."""
    stage2_sft_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}

    if history_json.is_file():
        out["sft_train_history_json"] = {
            "path": str(history_json),
            "bytes": int(history_json.stat().st_size),
            "sha256": sha256_file(history_json),
        }
        hist = json.loads(history_json.read_text(encoding="utf-8"))
        cfg_payload: dict[str, Any] = {
            "train_config": hist.get("config") or {},
            "best_epoch": hist.get("best_epoch"),
            "best_val_loss": hist.get("best_val_loss"),
            "val_loss_epoch0": hist.get("val_loss_epoch0"),
        }
        ad_cfg = adapter_backup_dir / "adapter_config.json"
        if ad_cfg.is_file():
            cfg_payload["adapter_config"] = json.loads(ad_cfg.read_text(encoding="utf-8"))
        cfg_out = stage2_sft_dir / "sft_train_config_snapshot.json"
        fd = os.open(cfg_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cfg_payload, f, indent=2, sort_keys=True)
        out["sft_train_config_snapshot"] = {
            "path": str(cfg_out),
            "bytes": int(cfg_out.stat().st_size),
            "sha256": sha256_file(cfg_out),
        }
    else:
        out["sft_train_history_json"] = {"missing": True, "path": str(history_json)}

    val_ids_out = stage2_sft_dir / "val_347_ids.json"
    if val_jsonl is not None and val_jsonl.is_file():
        id_rows: list[dict[str, Any]] = []
        with val_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                raw = ln.strip()
                if not raw:
                    continue
                r = json.loads(raw)
                # Strictly IDs & token counts ONLY — NEVER store prompt or completion text
                id_rows.append(
                    {
                        "source_id": str(r["source_id"]),
                        "dialogue_idx": int(r.get("dialogue_idx", -1)),
                        "turn_num": int(r.get("turn_num", -1)),
                        "n_prompt_tokens": int(r.get("n_prompt_tokens", 0)),
                        "n_total_tokens": int(r.get("n_total_tokens", 0)),
                        "tail_action": str(r.get("tail_action", "")),
                    }
                )
        payload = {
            "n_examples": len(id_rows),
            "n_problems": len({x["source_id"] for x in id_rows}),
            "rows": id_rows,
        }
        fd = os.open(val_ids_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
        out["val_347_ids"] = {
            "path": str(val_ids_out),
            "n_examples": len(id_rows),
            "n_problems": payload["n_problems"],
            "bytes": int(val_ids_out.stat().st_size),
            "sha256": sha256_file(val_ids_out),
        }
    else:
        out["val_347_ids"] = {"missing_source": True, "path": str(val_jsonl)}

    return out


def compare_merged_shards_sha256(
    *,
    existing_merged_dir: Path,
    remerged_dir: Path,
) -> dict[str, Any]:
    """Step 3b: compare every safetensors shard SHA-256 (plus index/config) between two merged dirs."""
    t0 = time.monotonic()
    ex_shards = sorted(p.name for p in existing_merged_dir.glob("*.safetensors") if p.is_file())
    re_shards = sorted(p.name for p in remerged_dir.glob("*.safetensors") if p.is_file())
    if not ex_shards or not re_shards:
        return {
            "all_shards_match": False,
            "reason": "MISSING_SAFETENSORS_SHARDS",
            "existing_shards": ex_shards,
            "remerged_shards": re_shards,
        }

    shard_set_match = ex_shards == re_shards
    shard_rows: list[dict[str, Any]] = []
    mismatched_shards: list[str] = []
    for name in sorted(set(ex_shards) | set(re_shards)):
        ep = existing_merged_dir / name
        rp = remerged_dir / name
        if not ep.is_file() or not rp.is_file():
            mismatched_shards.append(name)
            shard_rows.append({"shard": name, "matched": False, "reason": "MISSING_ONE_SIDE"})
            continue
        es, rs = int(ep.stat().st_size), int(rp.stat().st_size)
        eh, rh = sha256_file(ep), sha256_file(rp)
        ok = (es == rs) and (eh == rh)
        if not ok:
            mismatched_shards.append(name)
        shard_rows.append(
            {
                "shard": name,
                "existing_bytes": es,
                "remerged_bytes": rs,
                "existing_sha256": eh,
                "remerged_sha256": rh,
                "matched": ok,
            }
        )

    # Also compare key JSON/template metadata files (informational + index check)
    aux_files = (
        "model.safetensors.index.json",
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    )
    aux_rows: list[dict[str, Any]] = []
    for name in aux_files:
        ep = existing_merged_dir / name
        rp = remerged_dir / name
        if ep.is_file() and rp.is_file():
            eh, rh = sha256_file(ep), sha256_file(rp)
            aux_rows.append({"file": name, "existing_sha256": eh, "remerged_sha256": rh, "matched": eh == rh})

    all_match = shard_set_match and len(mismatched_shards) == 0
    return {
        "all_shards_match": bool(all_match),
        "shard_set_match": bool(shard_set_match),
        "n_shards": len(ex_shards),
        "mismatched_shards": mismatched_shards,
        "shards": shard_rows,
        "aux_files": aux_rows,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def _run_cpu_merge(*, base_dir: Path, adapter_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Run exact same CPU merge_and_unload path used in Stage 2 (0 GPU)."""
    from training.cs_bsp_t053.sft_smoke_27b import _cmd_merge

    _assert_inside_work(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    t0 = time.monotonic()
    ns = argparse.Namespace(
        base_model=str(base_dir),
        adapter_dir=str(adapter_dir),
        out_dir=str(out_dir),
    )
    rc = _cmd_merge(ns)
    if rc != 0:
        raise RuntimeError(f"re-merge failed rc={rc}")
    return {"rc": rc, "elapsed_seconds": round(time.monotonic() - t0, 2), "out_dir": str(out_dir)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-053 Stage 3 wrapup: base check, adapter backup, re-merge verify (0 GPU)")
    ap.add_argument("--base-root", default="/data/users/zhujie/bzhang/a_group_pro5000")
    ap.add_argument("--run-dir", default="/data/users/zhujie/bzhang/a_group_pro5000/runs/t053_cs_bsp_27b_v1")
    ap.add_argument("--shm-work-dir", default="/dev/shm/zhujie_a_group/t053_work")
    ap.add_argument("--persistent-base-dir", default="")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args(argv)

    base_root = Path(a.base_root)
    run_dir = Path(a.run_dir)
    shm_work = Path(a.shm_work_dir)

    candidates = [
        Path(a.persistent_base_dir) if a.persistent_base_dir else base_root / "weights" / "Qwen3.6-27B",
        base_root / "models" / "Qwen3.6-27B",
    ]
    step1 = verify_persistent_base_copy(
        base_candidates=candidates,
        sha256_txt=base_root / "models" / "sha256_27B.txt",
        stage1_weights_json=run_dir / "precheck" / "weights_templates.json",
        require_prefix="/data/",
    )

    report: dict[str, Any] = {
        "step1_persistent_base": step1,
        "step2_adapter_backup": None,
        "step2_repro_metadata": None,
        "step3_remerge_check": None,
        "remerge_dir_deleted": False,
        "existing_merged_kept": (shm_work / "cs_bsp_27b_sft_merged").is_dir(),
    }

    def _write_report(status: str, rc: int) -> int:
        report["status"] = status
        report["rc"] = rc
        out_p = Path(a.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(out_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
        print("---- wrapup_receipt ----")
        print(f"status: {status}")
        print(f"rc: {rc}")
        print("calls: 0")
        print(f"failures: {0 if rc == 0 else 1}")
        print(f"persistent_base_ok: {step1['ok']}")
        print(f"persistent_base_dir: {step1.get('resolved_dir')}")
        print(f"persistent_base_verified: {step1.get('n_verified', 0)}/{step1.get('n_expected', 0)}")
        if report["step2_adapter_backup"]:
            b = report["step2_adapter_backup"]
            print(f"adapter_backup_ok: {b['ok']}")
            print(f"adapter_backup_files: {b['n_files']}")
            print(f"adapter_backup_bytes: {b['total_bytes']}")
            print(f"adapter_backup_dir: {b['dst_dir']}")
        if report["step2_repro_metadata"]:
            rm = report["step2_repro_metadata"]
            v = rm.get("val_347_ids") or {}
            print(f"val_347_ids_count: {v.get('n_examples', 0)}")
            print(f"val_347_ids_sha256: {v.get('sha256', '')}")
        if report["step3_remerge_check"]:
            c = report["step3_remerge_check"]
            print(f"remerge_all_shards_match: {c['all_shards_match']}")
            for sh in c.get("shards") or []:
                print(
                    f"shard_{sh['shard']}: matched={sh['matched']} "
                    f"existing={sh.get('existing_sha256', '')} remerged={sh.get('remerged_sha256', '')}"
                )
        print(f"remerge_dir_deleted: {report['remerge_dir_deleted']}")
        print(f"existing_merged_kept: {report['existing_merged_kept']}")
        print(f"report_json: {out_p}")
        return rc

    if not step1["ok"]:
        return _write_report("BASE_COPY_MISSING_OR_MISMATCH", 2)

    src_adapter = shm_work / "sft_best_adapter"
    dst_adapter = run_dir / "sft_best_adapter_backup"
    step2 = backup_adapter_with_sha256(src_adapter_dir=src_adapter, dst_backup_dir=dst_adapter)
    report["step2_adapter_backup"] = step2
    if not step2["ok"]:
        return _write_report("ADAPTER_BACKUP_MISMATCH", 2)

    step2_meta = persist_repro_metadata(
        val_jsonl=shm_work / "sft_data" / "val_full.jsonl",
        history_json=run_dir / "stage2_sft" / "sft_train_history.json",
        adapter_backup_dir=dst_adapter,
        stage2_sft_dir=run_dir / "stage2_sft",
    )
    report["step2_repro_metadata"] = step2_meta

    remerge_dir = shm_work / "remerge_check"
    existing_merged = shm_work / "cs_bsp_27b_sft_merged"
    _run_cpu_merge(
        base_dir=Path(str(step1["resolved_dir"])),
        adapter_dir=dst_adapter,
        out_dir=remerge_dir,
    )
    step3 = compare_merged_shards_sha256(
        existing_merged_dir=existing_merged,
        remerged_dir=remerge_dir,
    )
    report["step3_remerge_check"] = step3

    if step3["all_shards_match"]:
        _assert_inside_work(remerge_dir)
        shutil.rmtree(remerge_dir)
        report["remerge_dir_deleted"] = not remerge_dir.exists()
        report["existing_merged_kept"] = existing_merged.is_dir()
        return _write_report("WRAPUP_DONE", 0)

    # Mismatch: keep BOTH remerge_check/ and cs_bsp_27b_sft_merged/ untouched and stop!
    report["remerge_dir_deleted"] = False
    report["existing_merged_kept"] = existing_merged.is_dir()
    return _write_report("REMERGE_SHARD_MISMATCH", 2)


if __name__ == "__main__":
    raise SystemExit(main())
