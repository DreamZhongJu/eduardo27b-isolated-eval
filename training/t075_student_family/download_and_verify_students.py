"""Download Mistral-7B-Instruct-v0.3 & Qwen2.5-7B-Instruct directly via HTTP (ModelScope -> hf-mirror)
and strictly verify every locked HF SHA-256.

Zero `modelscope` Python SDK dependency: downloads only the exact locked shards + config/tokenizer files
(automatically skipping `consolidated.safetensors` for Mistral to save 13.50 GiB).
Uses `env -u LD_LIBRARY_PATH curl -fSL -C -` (avoiding conda libcurl conflicts) with Python urllib fallback.
Aborts immediately on any missing file or SHA-256 mismatch.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request
from typing import Any, Mapping

from training.t075_student_family.specs import (
    StudentFamilySpec,
    T075_RUN_ROOT,
    build_student_family_specs,
)

# Optional auxiliary tokenizer files (not hashed in locked_file_sha256, helpful for slow tokenizers)
AUX_TOKENIZER_FILES: dict[str, tuple[str, ...]] = {
    "mistral_7b_v03": ("special_tokens_map.json",),
    "qwen25_7b": ("vocab.json", "merges.txt"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_student_weight_dir(
    spec: StudentFamilySpec,
    weight_dir: Path,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    """Verify every locked safetensors shard, config, and tokenizer file against HF SHA-256."""
    locked: Mapping[str, str] = spec.locked_file_sha256
    if not weight_dir.is_dir():
        raise FileNotFoundError(f"Missing student weight dir for {spec.student_slug}: {weight_dir}")

    for ig in spec.ignore_download_patterns:
        ig_p = weight_dir / ig
        if ig_p.exists():
            raise RuntimeError(
                f"Unexpected ignored file present in {weight_dir}: {ig} "
                f"(should be skipped to save disk/shm)"
            )

    def _check_one(item: tuple[str, str]) -> tuple[str, dict[str, Any]]:
        fn, expected = item
        p = weight_dir / fn
        if not p.is_file():
            return fn, {"exists": False, "expected": expected, "actual": "", "ok": False}
        actual = sha256_file(p)
        return fn, {
            "exists": True,
            "size_bytes": p.stat().st_size,
            "expected": expected,
            "actual": actual,
            "ok": actual == expected,
        }

    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for fn, res in ex.map(_check_one, sorted(locked.items())):
            results[fn] = res

    mismatches = [fn for fn, r in results.items() if not r["ok"]]
    summary = {
        "student_slug": spec.student_slug,
        "hf_repo_id": spec.hf_repo_id,
        "hf_revision": spec.hf_revision,
        "modelscope_repo_id": spec.modelscope_repo_id,
        "weight_dir": str(weight_dir),
        "n_files_checked": len(results),
        "n_files_ok": len(results) - len(mismatches),
        "mismatches": mismatches,
        "all_ok": len(mismatches) == 0,
        "files": results,
    }
    if mismatches:
        raise RuntimeError(
            f"SHA-256 verification FAILED for {spec.student_slug}: mismatched/missing={mismatches}"
        )
    return summary


def _download_single_file(urls: list[str], dest: Path, expected_sha256: str | None = None) -> None:
    """Download one file with resume; skip if dest already matches expected_sha256."""
    if dest.is_file() and expected_sha256:
        if sha256_file(dest) == expected_sha256:
            print(f"[t075_weights] skip verified {dest.name}", flush=True)
            return
        dest.unlink()

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    clean_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    curl_bin = shutil.which("curl")

    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"[t075_weights] downloading {dest.name} from {url}", flush=True)
            if curl_bin:
                subprocess.run(
                    [
                        curl_bin, "-fSL", "-C", "-", "--retry", "5", "--retry-delay", "2",
                        "--connect-timeout", "20", "-o", str(tmp), url,
                    ],
                    env=clean_env,
                    check=True,
                )
            else:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
                    shutil.copyfileobj(r, f, length=8 * 1024 * 1024)
            if expected_sha256:
                actual = sha256_file(tmp)
                if actual != expected_sha256:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"SHA-256 mismatch on {dest.name} from {url}: got {actual}, expected {expected_sha256}"
                    )
            tmp.replace(dest)
            return
        except Exception as exc:
            last_err = exc
            if tmp.exists() and (expected_sha256 is None or tmp.stat().st_size < 1024 * 1024):
                tmp.unlink(missing_ok=True)
            print(f"[t075_weights] mirror attempt failed for {dest.name}: {exc}", flush=True)
    raise RuntimeError(f"All mirrors failed for {dest.name}: {last_err}")


def download_student_from_modelscope(spec: StudentFamilySpec, weight_dir: Path) -> None:
    """Download locked student files from ModelScope (fallback: hf-mirror), skipping ignored files."""
    weight_dir.mkdir(parents=True, exist_ok=True)
    try:
        verify_student_weight_dir(spec, weight_dir)
        print(f"[t075_weights] {spec.student_slug}: already verified in {weight_dir}, skipping download", flush=True)
        return
    except Exception:
        pass

    tasks: list[tuple[str, str | None]] = [(fn, sha) for fn, sha in sorted(spec.locked_file_sha256.items())]
    for aux_fn in AUX_TOKENIZER_FILES.get(spec.student_slug, ()):
        if aux_fn not in spec.locked_file_sha256:
            tasks.append((aux_fn, None))

    def _run_one(item: tuple[str, str | None]) -> None:
        fn, exp_sha = item
        urls = [
            f"https://www.modelscope.cn/models/{spec.modelscope_repo_id}/resolve/master/{fn}",
            f"https://hf-mirror.com/{spec.hf_repo_id}/resolve/{spec.hf_revision}/{fn}",
        ]
        _download_single_file(urls, weight_dir / fn, expected_sha256=exp_sha)

    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(_run_one, tasks))

    for ig in spec.ignore_download_patterns:
        ig_p = weight_dir / ig
        if ig_p.exists():
            ig_p.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & SHA-256 verify T-075 student weights")
    parser.add_argument("--students", default="mistral_7b_v03,qwen25_7b")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--out-json", default=f"{T075_RUN_ROOT}/stage1/weights_verification_receipt.json")
    args = parser.parse_args()

    all_specs = build_student_family_specs()
    slugs = [s.strip() for s in args.students.split(",") if s.strip()]
    receipts: dict[str, Any] = {}
    for slug in slugs:
        if slug not in all_specs:
            raise ValueError(f"Unknown student slug: {slug!r}")
        spec = all_specs[slug]
        wdir = Path(spec.local_weight_dir)
        if not args.verify_only:
            download_student_from_modelscope(spec, wdir)
        receipts[slug] = verify_student_weight_dir(spec, wdir)
        print(
            f"weight_verify_{slug}: OK ({receipts[slug]['n_files_ok']}/{receipts[slug]['n_files_checked']} files)",
            flush=True,
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(out_p, 0o600)
    print("status: T075_WEIGHTS_VERIFIED_OK")
    print("rc: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
