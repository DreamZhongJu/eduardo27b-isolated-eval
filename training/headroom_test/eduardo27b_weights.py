"""Verify or mirror-download eth-nlped/Eduardo-27b (commit 3bbf17e) on Pro 5000.

Pinned to the exact 9 files, byte sizes, and SHA-256 digests from T-022
(``download_27b_pro5000.py``). Uses ``https://hf-mirror.com`` with NO HF token.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any

REPO_ID = "eth-nlped/Eduardo-27b"
REVISION = "3bbf17e44287eadbfda1fa09bb73a1bade407ff2"
DEFAULT_MIRROR_BASE = "https://hf-mirror.com"
DEFAULT_DEST = Path("/dev/shm/zhujie_a_group/Eduardo-27b-3bbf17e")

MODEL_FILES: dict[str, tuple[int, str]] = {
    "chat_template.jinja": (9460, "2fbf099c2eb9284b19cc6188139e6f8aa840a93f4f9fcc937b3b89ae9b4fa837"),
    "config.json": (3763, "ddeb906bee82e415882d04790e045a961503ac86ec08e107010dffc18cd8c83b"),
    "generation_config.json": (213, "5264f0a3e636da545410862c0076c51e2efbb3ebe18a1d129d738d7c68f7c6a6"),
    "model-00001-of-00002.safetensors": (49972377736, "626abc50901718cd92703c081963ff16f42dff5ec45133d76f201999ec7ac4b4"),
    "model-00002-of-00002.safetensors": (4741230952, "7be58da8a22afb664ebdfdc9226c2ae30790ccd2a74ff076f8cfff92174d6cbf"),
    "model.safetensors.index.json": (111110, "0cc3f04468ef7cbee9fae18b0080428b6aa1f5da0d8cf3b104327e6824ca198f"),
    "processor_config.json": (1191, "d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1"),
    "tokenizer.json": (19989325, "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"),
    "tokenizer_config.json": (1165, "792fa3f0cb88b111e54ef3134c873531008c4df471d108da17903426e308aa7b"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_eduardo27b_dir(dest: Path) -> dict[str, Any]:
    """Verify all 9 Eduardo-27b files against T-022 sizes and SHA-256 digests."""
    if not dest.is_dir():
        return {"status": "MISSING", "dest": str(dest), "verified_count": 0, "issues": ["DIR_MISSING"]}
    issues: list[str] = []
    verified: dict[str, str] = {}
    for fname, (exp_size, exp_sha) in sorted(MODEL_FILES.items()):
        fpath = dest / fname
        if not fpath.is_file():
            issues.append(f"{fname}:MISSING")
            continue
        got_size = fpath.stat().st_size
        if got_size != exp_size:
            issues.append(f"{fname}:SIZE_MISMATCH({got_size}!={exp_size})")
            continue
        got_sha = sha256_file(fpath)
        if got_sha != exp_sha:
            issues.append(f"{fname}:SHA_MISMATCH({got_sha[:12]}!={exp_sha[:12]})")
            continue
        verified[fname] = got_sha
    status = "PRESENT_VERIFIED" if not issues else "INCOMPLETE_OR_MISMATCH"
    return {
        "status": status,
        "dest": str(dest),
        "verified_count": len(verified),
        "total_expected": len(MODEL_FILES),
        "issues": issues,
    }


def _clean_curl_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("LD_LIBRARY_PATH", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN",
              "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)
    return env


def _download_file(url: str, part_path: Path, expected_size: int) -> None:
    curl_bin = "/usr/bin/curl" if os.path.isfile("/usr/bin/curl") else shutil.which("curl")
    if curl_bin:
        cmd = [
            curl_bin, "--noproxy", "*", "-fL", "--retry", "5", "--retry-delay", "5",
            "--connect-timeout", "20", "-C", "-", "-o", str(part_path), url,
        ]
        res = subprocess.run(cmd, env=_clean_curl_env(), check=False)
        if res.returncode == 0:
            return
        if res.returncode != 4:
            raise RuntimeError(f"curl failed rc={res.returncode} for {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "t038-eduardo27b-dl/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, part_path.open("wb") as out:
        shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
    if part_path.stat().st_size != expected_size:
        raise RuntimeError(f"Downloaded size mismatch for {url}")


def download_eduardo27b_from_mirror(
    dest: Path = DEFAULT_DEST,
    mirror_base: str = DEFAULT_MIRROR_BASE,
) -> dict[str, Any]:
    """Download missing/invalid files from hf-mirror.com without any HF token."""
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    base_url = f"{mirror_base.rstrip('/')}/{REPO_ID}/resolve/{REVISION}"
    t0 = time.monotonic()
    for fname, (exp_size, exp_sha) in sorted(MODEL_FILES.items()):
        fpath = dest / fname
        if fpath.is_file() and fpath.stat().st_size == exp_size and sha256_file(fpath) == exp_sha:
            continue
        part = dest / f".{fname}.part"
        url = f"{base_url}/{fname}"
        print(f"[eduardo27b] downloading {fname} ({exp_size} bytes) from {mirror_base}", flush=True)
        _download_file(url, part, exp_size)
        if part.stat().st_size != exp_size:
            raise RuntimeError(f"{fname} size mismatch after download")
        got_sha = sha256_file(part)
        if got_sha != exp_sha:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{fname} SHA-256 mismatch: {got_sha} != {exp_sha}")
        os.chmod(part, 0o600)
        os.replace(part, fpath)
    res = verify_eduardo27b_dir(dest)
    res["elapsed_s"] = round(time.monotonic() - t0, 2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify or download Eduardo-27b (3bbf17e) without HF token.")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--mirror", default=DEFAULT_MIRROR_BASE)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.download:
        res = download_eduardo27b_from_mirror(args.dest, args.mirror)
    else:
        res = verify_eduardo27b_dir(args.dest)
    print(
        f"eduardo27b_status={res['status']} verified={res['verified_count']}/{res['total_expected']} "
        f"dest={res['dest']}",
        flush=True,
    )
    return 0 if res["status"] == "PRESENT_VERIFIED" else 1


if __name__ == "__main__":
    sys.exit(main())
