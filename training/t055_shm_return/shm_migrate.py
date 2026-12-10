#!/usr/bin/env python3
"""T-055 Stage 1: Safely copy and SHA-256 verify hardcoded /dev/shm items back to /data.

Stage 1 ONLY (`copy` subcommand; NO `switch`, NO `cleanup`):
- Hardcoded absolute paths for the 9 approved items (Qwen3.6-27B first per Inbox #2,
  followed by original items 1-6, 8-9). Excludes data_offload, t053_work, t036_a2_merged.
- Pre-checks per item:
  1. Source is strictly under /dev/shm/zhujie_a_group/, owned by current user, real dir (not symlink).
  2. `<dst>.partial` does not exist (if present, stop immediately; never auto-delete).
  3. `<dst>` does not exist (unless rerun with a matching VERIFIED manifest in run_dir -> skip).
  4. `/data` available bytes - item bytes >= 120 GiB floor (stop at this item if insufficient).
- Copy & verify per regular file (up to 4 worker processes):
  - Stream read source (O_NOFOLLOW) while hashing SHA-256 and writing to `<dst>.partial`.
  - `os.fsync(dst_fd)` -> `os.posix_fadvise(dst_fd, 0, 0, POSIX_FADV_DONTNEED)` -> close.
  - Re-open destination (O_NOFOLLOW), re-read from disk, compute destination SHA-256, drop cache.
  - Verify exact byte size and SHA-256 match.
- Symlinks inside a source tree are NEVER followed (recreated verbatim inside `<dst>.partial`
  and verified by count + exact readlink target).
- Tree-level verification checks file count, total bytes, directory count, symlink count,
  symlink targets, and per-file SHA-256 equality before atomically renaming `<dst>.partial` -> `<dst>`.
- Reference hash verification:
  - Qwen3.6-27B vs /data/users/zhujie/bzhang/a_group_pro5000/models/sha256_27B.txt
  - Meta-Llama-3.1-8B-Instruct vs /data/users/zhujie/bzhang/a_group_pro5000/models/sha256_8B.txt
  - Qwen4-35B-A3B vs T-046 locked 55-file SHA-256 table (35 LFS + 20 non-LFS)
  - Eduardo-27b-3bbf17e vs T-022 locked 9-file SHA-256 table (commit 3bbf17e)
  - Other 5 items: two-sided verification only ("未核实，只比两边").
- Zero delete operations, zero source renames, zero modifications to existing symlinks.
- Never prints or exposes any file contents; manifests are written with mode 0600.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB
MAX_WORKERS = 4
MIN_FREE_DATA_BYTES = 120 * 1024 * 1024 * 1024  # 120 GiB
DEFAULT_RUN_DIR = "/data/users/zhujie/bzhang/a_group_pro5000/runs/t055_shm_return_v1"
DEFAULT_SRC_PREFIX = "/dev/shm/zhujie_a_group"
DEFAULT_DATA_MOUNT = "/data"
DEFAULT_SHM_MOUNT = "/dev/shm"

HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class MigrationItem:
    order: int
    orig_index: int
    name: str
    src: str
    dst: str
    ref_kind: str  # "file", "embedded_qwen4", "embedded_eduardo", "none"
    ref_path: Optional[str]
    ref_label: str


# Hardcoded absolute paths (NO wildcards, NO variable interpolation).
# Order per T-055 Inbox #2: original item #7 (Qwen3.6-27B) moved to #1; remaining order preserved.
# Excluded (never touched): data_offload, t053_work, t036_a2_merged.
MIGRATION_ITEMS: Tuple[MigrationItem, ...] = (
    MigrationItem(
        order=1,
        orig_index=7,
        name="Qwen3.6-27B",
        src="/dev/shm/zhujie_a_group/Qwen3.6-27B",
        dst="/data/users/zhujie/bzhang/a_group_pro5000/weights/Qwen3.6-27B",
        ref_kind="file",
        ref_path="/data/users/zhujie/bzhang/a_group_pro5000/models/sha256_27B.txt",
        ref_label="sha256_27B.txt",
    ),
    MigrationItem(
        order=2,
        orig_index=1,
        name="t026_archive",
        src="/dev/shm/zhujie_a_group/t026_archive",
        dst="/data/users/zhujie/bzhang/a_group_pro5000/shm_archive/t026_archive",
        ref_kind="none",
        ref_path=None,
        ref_label="none",
    ),
    MigrationItem(
        order=3,
        orig_index=2,
        name="t035_ckpt",
        src="/dev/shm/zhujie_a_group/t035_ckpt",
        dst="/data/users/zhujie/bzhang/a_group_pro5000/shm_archive/t035_ckpt",
        ref_kind="none",
        ref_path=None,
        ref_label="none",
    ),
    MigrationItem(
        order=4,
        orig_index=3,
        name="t036_a2_lora",
        src="/dev/shm/zhujie_a_group/t036_a2_lora",
        dst="/data/users/zhujie/bzhang/a_group_pro5000/shm_archive/t036_a2_lora",
        ref_kind="none",
        ref_path=None,
        ref_label="none",
    ),
    MigrationItem(
        order=5,
        orig_index=4,
        name="t036_ra_lora",
        src="/dev/shm/zhujie_a_group/t036_ra_lora",
        dst="/data/users/zhujie/bzhang/a_group_pro5000/shm_archive/t036_ra_lora",
        ref_kind="none",
        ref_path=None,
        ref_label="none",
    ),
    MigrationItem(
        order=6,
        orig_index=5,
        name="t052_work",
        src="/dev/shm/zhujie_a_group/t052_work",
        dst="/data/users/zhujie/bzhang/a_group_pro5000/shm_archive/t052_work",
        ref_kind="none",
        ref_path=None,
        ref_label="none",
    ),
    MigrationItem(
        order=7,
        orig_index=6,
        name="Qwen4-35B-A3B",
        src="/dev/shm/zhujie_a_group/Qwen4-35B-A3B",
        dst="/data/users/zhujie/bzhang/a_group_pro5000/weights/Qwen4-35B-A3B",
        ref_kind="embedded_qwen4",
        ref_path=None,
        ref_label="T-046_阶段1重跑.md (55 files, 35 LFS)",
    ),
    MigrationItem(
        order=8,
        orig_index=8,
        name="Eduardo-27b-3bbf17e",
        src="/dev/shm/zhujie_a_group/Eduardo-27b-3bbf17e",
        dst="/data/users/zhujie/bzhang/a_group_pro5000/weights/Eduardo-27b-3bbf17e",
        ref_kind="embedded_eduardo",
        ref_path=None,
        ref_label="T-022 download_27b_pro5000.py (9 files, 3bbf17e)",
    ),
    MigrationItem(
        order=9,
        orig_index=9,
        name="Meta-Llama-3.1-8B-Instruct",
        src="/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct",
        dst="/data/users/zhujie/bzhang/a_group_pro5000/weights/Meta-Llama-3.1-8B-Instruct",
        ref_kind="file",
        ref_path="/data/users/zhujie/bzhang/a_group_pro5000/models/sha256_8B.txt",
        ref_label="sha256_8B.txt",
    ),
)


# Embedded reference SHA-256 table for Qwen4-35B-A3B from T-046_阶段1重跑.md (55 files, 113,675,734,287 bytes).
# Tuple: (expected_size_bytes, expected_sha256, is_official_lfs_oid)
QWEN4_REF_SHA256: Dict[str, Tuple[int, str, bool]] = {
    ".gitattributes": (2348, "5d76896964ae0c772979e2b81e46f0b3721c7a1c34339b0d96f2a933bac2279c", False),
    "LICENSE": (11544, "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a", False),
    "README-tokenizer.md": (7431, "2470b1f6cfb53ba6315270c97cf290e8cd5458a491cc5cd5a47c64709428df75", False),
    "README.md": (16298, "7703ae6c7d083ae929fdc70e014905f8b97b6417ca750bbeed2a71eca670a47e", False),
    "config.json": (3831, "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba", False),
    "configuration.json": (29, "8fa209ef18ac53dea0c47cf8d6f4e92c907565a4971bee413c1772e314a251fa", False),
    "encoding_qwen4.py": (32745, "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7", False),
    "generation_config.json": (201, "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc", False),
    "model-00001-of-00033.safetensors": (3840087952, "8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980", True),
    "model-00002-of-00033.safetensors": (3840087968, "d2a8ff40a2b7c3b35748dea244a2ccd6e39a8cb7a9fffa27d5bf7e1afd40fefb", True),
    "model-00003-of-00033.safetensors": (3840087968, "cfd22a6460b68b546f030d45ec2b3aadb8533ec7bf892ec7465f5fb17eaebe71", True),
    "model-00004-of-00033.safetensors": (3840087968, "04315039a4bf4e8db8015ea58252997982064e70ff1c05de0f8b012d99e3b1be", True),
    "model-00005-of-00033.safetensors": (3840087968, "41d12065433d708ff932f6afab0023fdf7a11cb739ed48cafd683614f583a044", True),
    "model-00006-of-00033.safetensors": (3840087968, "d1ed925b6c04a25805199b398ddc6b36c13a65fe533a1d5760b98c3e6918fdce", True),
    "model-00007-of-00033.safetensors": (3840087968, "0bd48269eebf069e28e7ae44f1b63313e10a69c2bcfa1319d2240d3a2d892751", True),
    "model-00008-of-00033.safetensors": (3840087968, "c1db7c60efe11de5d13915f2fb76cbaff5377fc10ec1888aaf800c36cb893779", True),
    "model-00009-of-00033.safetensors": (3840087976, "e46d2f21ee3bacce976e531a09bc08b37609e9ed4c4929cf9b973592b9efe640", True),
    "model-00010-of-00033.safetensors": (3840087976, "5351b09ce9de1f430a3c50b90a1b6b6c17eef3b3299d8468ffc378b0908a5017", True),
    "model-00011-of-00033.safetensors": (3657863056, "fffcdb3f48d07ba205a2c268e33de09fdbe8e6f84134a84f61c2f24bba984e81", True),
    "model-00012-of-00033.safetensors": (3758097088, "40d540e2978e05d088f83514012da5d0af293fc93bfb6805922915eddc41bbfd", True),
    "model-00013-of-00033.safetensors": (3221226048, "9f0e53b093e383e5094d78776288912ddd6f22cb455ae11911167e207d6f6561", True),
    "model-00014-of-00033.safetensors": (3221226048, "b90ae5dfa42b65d406537bf7325bf66e2458e535271c8988b259ee7705d56cb0", True),
    "model-00015-of-00033.safetensors": (3221226048, "c7981bd332476b6f129b9b06a082b5200792eaa23c78a8f66c45c78b601c93e0", True),
    "model-00016-of-00033.safetensors": (3221226048, "d16bc0f0645b20b3e69b62c9b0ad70464cf4507158da52af3d4a41dbcea16eb6", True),
    "model-00017-of-00033.safetensors": (3221291720, "29ff0d4b9865f8f3eb8f9b880838d694784f2d30e073ce9778db59d221be74bb", True),
    "model-00018-of-00033.safetensors": (3221226048, "a09b09057cdb1621da2715158b94b9f90ba69aec5ca7e2e854fdd0ef7e3bab2a", True),
    "model-00019-of-00033.safetensors": (3238003400, "3aef173e0c7d7d9d57cad34ca7fd8ddf25cd388d954b66584351a1cbe1477ee8", True),
    "model-00020-of-00033.safetensors": (3223389032, "5fe2bf09c2b79565ba1e7ca0b9073696b2c7f640c4fbae14ea764b7e1cfaee29", True),
    "model-00021-of-00033.safetensors": (3225420512, "3ce355340220964cec43e80402abdead97509ced363795275813aa17111f0607", True),
    "model-00022-of-00033.safetensors": (3221226048, "f3c4b078e4cbe7922797294fbabe4a2c9d53c86dce2f1248a7efbbe6e1120e84", True),
    "model-00023-of-00033.safetensors": (3221242576, "87a0ffac7540780cd412f98ffffd4036b1f944699bd59c8fea445e3f24eac4a4", True),
    "model-00024-of-00033.safetensors": (3221226048, "47f2123ba0debbacf836e9eba9c14b41455f1ffb9a290e55938900f8436a4285", True),
    "model-00025-of-00033.safetensors": (3222274752, "6431fbd1cc52602fb46e742c2a216522212ed3ba4cebc157a107b0251bcb86be", True),
    "model-00026-of-00033.safetensors": (3221226048, "8c23f517390f25e7c0055f106d3e62617f36a8e8155c4b11564d1ff1713baba8", True),
    "model-00027-of-00033.safetensors": (3292529656, "eaa49b3fea36f5f95493041e681e93bb87b593a5e96d64a852cc7200bb0c2f3a", True),
    "model-00028-of-00033.safetensors": (3223323344, "bc0b4441e9367b0bac72c40d5dc34ae289237c9bb9890f1c7d5e74f87f655990", True),
    "model-00029-of-00033.safetensors": (3221291736, "52b574aedde474bc0628d10f5ba200cc7940ae6827ca9925ec438ef0fc058e4c", True),
    "model-00030-of-00033.safetensors": (3221242576, "e740b7b0c20952d7b1469da82fe041473f8e5527b93f71781b4c894050ffc865", True),
    "model-00031-of-00033.safetensors": (3990681344, "9e8e75e76c5ab79ead919ca3cf76d81490caa8f1efef5fe6e6ecf4f0794b5b2c", True),
    "model-00032-of-00033.safetensors": (3983571640, "8b1e94aea5e9092801b0fa849c2d49bf81392c9afc783a76ba04667f459cd2ca", True),
    "model-00033-of-00033.safetensors": (1775812056, "f0a4425c3f49eeae2ef8c75f4f9b9be314281f179d9f09af378951cb9c7f8089", True),
    "model.safetensors.index.json": (150088, "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947", False),
    "preprocessor_config.json": (476, "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b", False),
    "processing_qwen4.py": (31336, "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8", False),
    "processor_config.json": (132, "7d9a7834fe6f1b1510142f99002d51cef1654761976925642f08997b4dc276af", False),
    "qwen4_detector.py": (7781, "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05", False),
    "tiktoken.model": (4827458, "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315", True),
    "tokenization_qwen4.py": (14766, "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18", False),
    "tokenizer-compat/chat_template.jinja": (11897, "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0", False),
    "tokenizer-compat/merges.txt": (3600846, "c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd", False),
    "tokenizer-compat/tokenizer.json": (13305274, "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e", True),
    "tokenizer-compat/tokenizer_config.json": (8645, "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9", False),
    "tokenizer-compat/vocab.json": (6970804, "af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42", False),
    "tokenizer_config.json": (7334, "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15", False),
    "video_preprocessor_config.json": (471, "c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a", False),
}

# Embedded reference SHA-256 table for eth-nlped/Eduardo-27b@3bbf17e44287eadbfda1fa09bb73a1bade407ff2
# from T-022 download_27b_pro5000.py (9 files, 54,734,824,815 bytes).
EDUARDO_27B_REF_SHA256: Dict[str, Tuple[int, str]] = {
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


@dataclass
class DirEntryInfo:
    relpath: str
    mode: int


@dataclass
class FileEntryInfo:
    relpath: str
    size: int
    mode: int
    atime_ns: int
    mtime_ns: int


@dataclass
class SymlinkEntryInfo:
    relpath: str
    target: str


@dataclass
class TreeScan:
    dirs: List[DirEntryInfo]
    files: List[FileEntryInfo]
    symlinks: List[SymlinkEntryInfo]
    total_bytes: int


@dataclass
class FileCopyResult:
    relpath: str
    size: int
    src_sha256: str
    dst_sha256: str
    matched: bool
    fadvise_ok: bool
    error: Optional[str] = None


def _gib(num_bytes: int) -> float:
    return round(num_bytes / float(1024 ** 3), 2)


def _ensure_dir(path: str, mode: int = 0o700) -> None:
    os.makedirs(path, mode=mode, exist_ok=True)
    os.chmod(path, mode)


def _write_json_0600(path: str, payload: dict) -> None:
    parent = os.path.dirname(path)
    if parent:
        _ensure_dir(parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        data = (json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            n = os.write(fd, view[sent:])
            sent += n
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, 0o600)


def _write_text_0600(path: str, text: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        _ensure_dir(parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        data = text.encode("utf-8")
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            n = os.write(fd, view[sent:])
            sent += n
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, 0o600)


def _fsync_dir(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def get_avail_bytes(mount_path: str) -> int:
    st = os.statvfs(mount_path)
    return int(st.f_bavail) * int(st.f_frsize)


def run_df_snapshot(paths: Sequence[str]) -> str:
    existing = [p for p in paths if os.path.exists(p)]
    if not existing:
        return ""
    try:
        proc = subprocess.run(
            ["df", "-h", *existing],
            capture_output=True,
            text=True,
            check=False,
        )
        return (proc.stdout or proc.stderr or "").strip()
    except OSError as exc:
        return f"df_error: {exc}"


def _is_under_prefix(path: str, prefix: str) -> bool:
    norm_path = os.path.normpath(path)
    norm_prefix = os.path.normpath(prefix)
    if norm_prefix == "/":
        return norm_path.startswith("/") and norm_path != "/"
    return norm_path.startswith(norm_prefix + os.sep)


def validate_source_root(src: str, src_prefix: str, expected_uid: int) -> Tuple[bool, str]:
    if not _is_under_prefix(src, src_prefix):
        return False, f"SRC_OUTSIDE_PREFIX:{src}"
    if not os.path.lexists(src):
        return False, f"SRC_MISSING:{src}"
    if os.path.islink(src):
        return False, f"SRC_IS_SYMLINK:{src}"
    st = os.lstat(src)
    if not stat.S_ISDIR(st.st_mode):
        return False, f"SRC_NOT_DIR:{src}"
    if st.st_uid != expected_uid:
        return False, f"SRC_UID_MISMATCH:got={st.st_uid},expected={expected_uid}"
    real_prefix = os.path.realpath(src_prefix)
    real_src = os.path.realpath(src)
    if not _is_under_prefix(real_src, real_prefix):
        return False, f"SRC_REALPATH_ESCAPED:{real_src}"
    return True, "OK"


def scan_tree_nofollow(root: str, expected_uid: Optional[int]) -> TreeScan:
    """Walk directory tree without following any symlinks; reject non-owned or special entries."""
    dirs: List[DirEntryInfo] = []
    files: List[FileEntryInfo] = []
    symlinks: List[SymlinkEntryInfo] = []
    total_bytes = 0

    def _walk(abs_dir: str, rel_dir: str) -> None:
        nonlocal total_bytes
        entries = sorted(os.scandir(abs_dir), key=lambda e: e.name)
        for entry in entries:
            rel = entry.name if not rel_dir else f"{rel_dir}/{entry.name}"
            lst = os.lstat(entry.path)
            if expected_uid is not None and lst.st_uid != expected_uid:
                raise PermissionError(
                    f"ENTRY_UID_MISMATCH:{rel}:got={lst.st_uid},expected={expected_uid}"
                )
            mode = lst.st_mode
            if stat.S_ISLNK(mode):
                symlinks.append(SymlinkEntryInfo(relpath=rel, target=os.readlink(entry.path)))
            elif stat.S_ISDIR(mode):
                dirs.append(DirEntryInfo(relpath=rel, mode=stat.S_IMODE(mode)))
                _walk(entry.path, rel)
            elif stat.S_ISREG(mode):
                size = int(lst.st_size)
                files.append(
                    FileEntryInfo(
                        relpath=rel,
                        size=size,
                        mode=stat.S_IMODE(mode),
                        atime_ns=int(lst.st_atime_ns),
                        mtime_ns=int(lst.st_mtime_ns),
                    )
                )
                total_bytes += size
            else:
                raise ValueError(f"UNSUPPORTED_FILE_TYPE:{rel}:mode={oct(mode)}")

    _walk(root, "")
    return TreeScan(dirs=dirs, files=files, symlinks=symlinks, total_bytes=total_bytes)


def _posix_fadvise_dontneed(fd: int) -> bool:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            return True
        except OSError:
            return False
    return False


def _copy_and_verify_one_file(
    args: Tuple[str, str, str, int, int, int, int, Optional[int]],
) -> FileCopyResult:
    """Copy one regular file while computing src sha256, fsync + DONTNEED, then reread dst sha256."""
    src_root, dst_partial_root, relpath, expected_size, mode, atime_ns, mtime_ns, expected_uid = args
    src_path = os.path.join(src_root, relpath)
    dst_path = os.path.join(dst_partial_root, relpath)
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    fadvise_ok = False

    try:
        src_fd = os.open(src_path, os.O_RDONLY | o_nofollow)
        try:
            src_st = os.fstat(src_fd)
            if not stat.S_ISREG(src_st.st_mode):
                return FileCopyResult(relpath, expected_size, "", "", False, False, "SRC_NOT_REG")
            if expected_uid is not None and src_st.st_uid != expected_uid:
                return FileCopyResult(relpath, expected_size, "", "", False, False, "SRC_UID_CHANGED")

            dst_fd = os.open(dst_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | o_nofollow, 0o600)
            src_hasher = hashlib.sha256()
            written = 0
            try:
                while True:
                    chunk = os.read(src_fd, CHUNK_SIZE)
                    if not chunk:
                        break
                    src_hasher.update(chunk)
                    view = memoryview(chunk)
                    off = 0
                    while off < len(chunk):
                        n = os.write(dst_fd, view[off:])
                        off += n
                    written += len(chunk)
                os.fsync(dst_fd)
                fadvise_ok = _posix_fadvise_dontneed(dst_fd)
            finally:
                os.close(dst_fd)
        finally:
            os.close(src_fd)

        src_digest = src_hasher.hexdigest()
        if written != expected_size:
            return FileCopyResult(
                relpath, written, src_digest, "", False, fadvise_ok,
                f"WRITE_SIZE_MISMATCH:got={written},expected={expected_size}",
            )

        # Re-open destination from disk (cache dropped via DONTNEED) and hash again.
        dst_hasher = hashlib.sha256()
        reread = 0
        r_fd = os.open(dst_path, os.O_RDONLY | o_nofollow)
        try:
            while True:
                chunk = os.read(r_fd, CHUNK_SIZE)
                if not chunk:
                    break
                dst_hasher.update(chunk)
                reread += len(chunk)
            _posix_fadvise_dontneed(r_fd)
        finally:
            os.close(r_fd)

        # Preserve permissions and timestamps on destination after reread verification.
        os.chmod(dst_path, mode)
        os.utime(dst_path, ns=(atime_ns, mtime_ns))

        dst_digest = dst_hasher.hexdigest()
        if reread != expected_size:
            return FileCopyResult(
                relpath, reread, src_digest, dst_digest, False, fadvise_ok,
                f"REREAD_SIZE_MISMATCH:got={reread},expected={expected_size}",
            )
        if dst_digest != src_digest:
            return FileCopyResult(
                relpath, reread, src_digest, dst_digest, False, fadvise_ok, "SHA256_MISMATCH"
            )
        return FileCopyResult(relpath, reread, src_digest, dst_digest, True, fadvise_ok, None)
    except Exception as exc:  # pragma: no cover - defensive error capture
        return FileCopyResult(relpath, expected_size, "", "", False, fadvise_ok, f"EXCEPTION:{exc}")


def _reread_verify_one_file(dst_path: str) -> Tuple[int, str, bool]:
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    h = hashlib.sha256()
    total = 0
    fd = os.open(dst_path, os.O_RDONLY | o_nofollow)
    try:
        while True:
            chunk = os.read(fd, CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
        fadv = _posix_fadvise_dontneed(fd)
    finally:
        os.close(fd)
    return total, h.hexdigest(), fadv


def parse_sha256_file(path: str, item_name: str) -> Dict[str, str]:
    """Parse sha256sum-style manifest file (only reads filenames and hex digests)."""
    parsed: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ValueError(f"INVALID_SHA256_LINE:{path}:{line_no}")
            digest, raw_name = parts[0].strip().lower(), parts[1].strip()
            if not HEX64_RE.match(digest):
                raise ValueError(f"INVALID_SHA256_HEX:{path}:{line_no}")
            if raw_name.startswith("*"):
                raw_name = raw_name[1:]
            raw_name = raw_name.replace("\\", "/")
            if raw_name.startswith("./"):
                raw_name = raw_name[2:]
            marker = f"/{item_name}/"
            if marker in raw_name:
                raw_name = raw_name.split(marker, 1)[1]
            elif raw_name.startswith(f"{item_name}/"):
                raw_name = raw_name[len(item_name) + 1 :]
            parsed[raw_name] = digest
    return parsed


def verify_reference_hashes(
    item: MigrationItem,
    dst_files: Dict[str, Tuple[int, str]],
) -> dict:
    """Compare verified destination file hashes against reference manifest (if available)."""
    if item.ref_kind == "none":
        return {
            "ref_ok": True,
            "ref_status": "UNVERIFIED_TWO_SIDES_ONLY",
            "ref_label": "未核实，只比两边",
            "ref_total": 0,
            "ref_matched": 0,
            "ref_missing": 0,
            "ref_mismatched": 0,
            "extra_in_dst": len(dst_files),
            "mismatches": [],
            "missing": [],
        }

    expected_map: Dict[str, Tuple[Optional[int], str, Optional[bool]]] = {}
    if item.ref_kind == "file":
        if not item.ref_path or not os.path.isfile(item.ref_path):
            return {
                "ref_ok": False,
                "ref_status": "REF_FILE_MISSING",
                "ref_label": item.ref_label,
                "ref_total": 0,
                "ref_matched": 0,
                "ref_missing": 0,
                "ref_mismatched": 0,
                "extra_in_dst": len(dst_files),
                "mismatches": [],
                "missing": [item.ref_path or ""],
            }
        raw_map = parse_sha256_file(item.ref_path, item.name)
        if not raw_map:
            return {
                "ref_ok": False,
                "ref_status": "REF_FILE_EMPTY",
                "ref_label": item.ref_label,
                "ref_total": 0,
                "ref_matched": 0,
                "ref_missing": 0,
                "ref_mismatched": 0,
                "extra_in_dst": len(dst_files),
                "mismatches": [],
                "missing": [],
            }
        for rel, digest in raw_map.items():
            expected_map[rel] = (None, digest, None)
    elif item.ref_kind == "embedded_qwen4":
        for rel, (sz, digest, is_lfs) in QWEN4_REF_SHA256.items():
            expected_map[rel] = (sz, digest.lower(), is_lfs)
    elif item.ref_kind == "embedded_eduardo":
        for rel, (sz, digest) in EDUARDO_27B_REF_SHA256.items():
            expected_map[rel] = (sz, digest.lower(), None)
    else:
        raise ValueError(f"UNKNOWN_REF_KIND:{item.ref_kind}")

    # Build basename index for safe unambiguous fallback (for flat sha256sum files).
    basename_to_rels: Dict[str, List[str]] = {}
    for rel in dst_files:
        bn = os.path.basename(rel)
        basename_to_rels.setdefault(bn, []).append(rel)

    matched = 0
    lfs_total = 0
    lfs_matched = 0
    missing: List[str] = []
    mismatches: List[str] = []
    matched_dst_rels: set = set()

    for ref_rel, (exp_size, exp_sha, is_lfs) in sorted(expected_map.items()):
        if is_lfs:
            lfs_total += 1
        actual_rel: Optional[str] = None
        if ref_rel in dst_files:
            actual_rel = ref_rel
        elif "/" not in ref_rel and len(basename_to_rels.get(ref_rel, [])) == 1:
            actual_rel = basename_to_rels[ref_rel][0]

        if actual_rel is None:
            missing.append(ref_rel)
            continue

        matched_dst_rels.add(actual_rel)
        got_size, got_sha = dst_files[actual_rel]
        size_ok = exp_size is None or got_size == exp_size
        if size_ok and got_sha.lower() == exp_sha.lower():
            matched += 1
            if is_lfs:
                lfs_matched += 1
        else:
            mismatches.append(ref_rel)

    extra_in_dst = len(set(dst_files.keys()) - matched_dst_rels)
    ref_ok = len(missing) == 0 and len(mismatches) == 0 and matched == len(expected_map)
    if ref_ok:
        if lfs_total > 0:
            ref_status = f"MATCH({matched}/{len(expected_map)},lfs={lfs_matched}/{lfs_total})"
        else:
            ref_status = f"MATCH({matched}/{len(expected_map)})"
    else:
        ref_status = (
            f"MISMATCH(matched={matched}/{len(expected_map)},"
            f"missing={len(missing)},mismatched={len(mismatches)})"
        )

    return {
        "ref_ok": ref_ok,
        "ref_status": ref_status,
        "ref_label": item.ref_label,
        "ref_total": len(expected_map),
        "ref_matched": matched,
        "ref_missing": len(missing),
        "ref_mismatched": len(mismatches),
        "extra_in_dst": extra_in_dst,
        "mismatches": mismatches[:20],
        "missing": missing[:20],
    }


def _check_verified_manifest_for_skip(manifest_path: str, item: MigrationItem) -> Optional[dict]:
    if not os.path.isfile(manifest_path):
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if (
        data.get("status") == "VERIFIED"
        and data.get("name") == item.name
        and data.get("src") == item.src
        and data.get("dst") == item.dst
        and data.get("two_sides_ok") is True
        and data.get("ref_ok") is True
        and os.path.isdir(item.dst)
        and not os.path.islink(item.dst)
    ):
        return data
    return None


def _finalize_partial_dir(dst_partial: str, dst: str) -> None:
    """The ONLY rename allowed in Stage 1 copy: `<dst>.partial` -> `<dst>` after full verify."""
    expected_partial = f"{dst}.partial"
    if dst_partial != expected_partial:
        raise ValueError(f"REFUSE_NON_PARTIAL_RENAME:{dst_partial}->{dst}")
    if os.path.lexists(dst):
        raise FileExistsError(f"DEST_ALREADY_EXISTS_AT_FINALIZE:{dst}")
    os.rename(dst_partial, dst)
    _fsync_dir(os.path.dirname(dst))


def copy_one_item(
    item: MigrationItem,
    run_dir: str,
    src_prefix: str,
    data_mount: str,
    min_free_bytes: int,
    workers: int,
    expected_uid: int,
    post_copy_hook: Optional[Callable[[str, str], None]] = None,
) -> dict:
    """Execute Stage 1 copy & verify for a single hardcoded item."""
    t0 = time.monotonic()
    manifests_dir = os.path.join(run_dir, "manifests")
    manifest_path = os.path.join(manifests_dir, f"{item.name}.json")
    sha256_out_path = os.path.join(manifests_dir, f"{item.name}.sha256")
    dst_partial = f"{item.dst}.partial"

    base_record = {
        "order": item.order,
        "orig_index": item.orig_index,
        "name": item.name,
        "src": item.src,
        "dst": item.dst,
        "status": "PENDING",
        "reason": "",
        "file_count": 0,
        "dir_count": 0,
        "symlink_count": 0,
        "total_bytes": 0,
        "two_sides_ok": False,
        "ref_ok": False,
        "ref_status": "",
        "ref_label": item.ref_label,
        "fadvise_ok_files": 0,
        "elapsed_seconds": 0.0,
        "manifest_path": manifest_path,
    }

    # 1. Stop immediately if .partial exists (never auto-delete).
    if os.path.lexists(dst_partial):
        base_record["status"] = "STOPPED_PARTIAL_EXISTS"
        base_record["reason"] = f"PARTIAL_EXISTS:{dst_partial}"
        base_record["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        return base_record

    # 2. Check existing destination: skip only on rerun with verified manifest; otherwise stop.
    if os.path.lexists(item.dst):
        prev = _check_verified_manifest_for_skip(manifest_path, item)
        if prev is not None:
            base_record.update(
                {
                    "status": "SKIPPED_ALREADY_VERIFIED",
                    "reason": "DEST_AND_VERIFIED_MANIFEST_EXIST",
                    "file_count": int(prev.get("file_count", 0)),
                    "dir_count": int(prev.get("dir_count", 0)),
                    "symlink_count": int(prev.get("symlink_count", 0)),
                    "total_bytes": int(prev.get("total_bytes", 0)),
                    "two_sides_ok": True,
                    "ref_ok": True,
                    "ref_status": str(prev.get("ref_status", "")),
                    "fadvise_ok_files": int(prev.get("fadvise_ok_files", 0)),
                    "elapsed_seconds": round(time.monotonic() - t0, 2),
                }
            )
            return base_record
        base_record["status"] = "STOPPED_DEST_EXISTS"
        base_record["reason"] = f"DEST_EXISTS_WITHOUT_VERIFIED_MANIFEST:{item.dst}"
        base_record["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        return base_record

    # 3. Validate source root (under /dev/shm/zhujie_a_group/, owned by self, not symlink).
    ok_src, src_reason = validate_source_root(item.src, src_prefix, expected_uid)
    if not ok_src:
        base_record["status"] = "FAILED_SRC_CHECK"
        base_record["reason"] = src_reason
        base_record["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        return base_record

    # 4. Scan source tree without following symlinks and verify ownership of all entries.
    try:
        src_scan = scan_tree_nofollow(item.src, expected_uid)
    except Exception as exc:
        base_record["status"] = "FAILED_SRC_SCAN"
        base_record["reason"] = str(exc)
        base_record["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        return base_record

    base_record["file_count"] = len(src_scan.files)
    base_record["dir_count"] = len(src_scan.dirs)
    base_record["symlink_count"] = len(src_scan.symlinks)
    base_record["total_bytes"] = src_scan.total_bytes

    # 5. Check /data free space floor BEFORE creating anything.
    avail_before = get_avail_bytes(data_mount)
    projected_avail = avail_before - src_scan.total_bytes
    base_record["data_avail_before_bytes"] = avail_before
    base_record["projected_avail_after_bytes"] = projected_avail
    if projected_avail < min_free_bytes:
        base_record["status"] = "STOPPED_DATA_FLOOR"
        base_record["reason"] = (
            f"DATA_FLOOR_BREACHED:avail_gib={_gib(avail_before)},"
            f"item_gib={_gib(src_scan.total_bytes)},"
            f"projected_gib={_gib(projected_avail)},"
            f"floor_gib={_gib(min_free_bytes)}"
        )
        base_record["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        return base_record

    # 6. Prepare parent dir and <dst>.partial directory skeleton (0700 while writing).
    dst_parent = os.path.dirname(item.dst)
    if not os.path.isdir(dst_parent):
        _ensure_dir(dst_parent, 0o700)
    os.mkdir(dst_partial, 0o700)
    for dinfo in src_scan.dirs:
        os.mkdir(os.path.join(dst_partial, dinfo.relpath), 0o700)

    # 7. Recreate internal symlinks strictly inside <dst>.partial without following targets.
    partial_prefix = dst_partial + os.sep
    for sinfo in src_scan.symlinks:
        dst_link = os.path.join(dst_partial, sinfo.relpath)
        if not dst_link.startswith(partial_prefix) or os.path.lexists(dst_link):
            base_record["status"] = "FAILED_SYMLINK_CREATE"
            base_record["reason"] = f"INVALID_SYMLINK_PATH:{dst_link}"
            base_record["elapsed_seconds"] = round(time.monotonic() - t0, 2)
            return base_record
        os.symlink(sinfo.target, dst_link)

    # 8. Copy & verify all regular files (stream src sha256 -> fsync -> DONTNEED -> reread dst sha256).
    file_results: List[FileCopyResult] = []
    if post_copy_hook is not None:
        # Deterministic in-process path for unit-test tamper simulation (re-verifies after hook).
        for finfo in src_scan.files:
            res = _copy_and_verify_one_file(
                (
                    item.src,
                    dst_partial,
                    finfo.relpath,
                    finfo.size,
                    finfo.mode,
                    finfo.atime_ns,
                    finfo.mtime_ns,
                    expected_uid,
                )
            )
            dst_file_path = os.path.join(dst_partial, finfo.relpath)
            post_copy_hook(finfo.relpath, dst_file_path)
            reread_size, reread_sha, fadv2 = _reread_verify_one_file(dst_file_path)
            matched = (
                res.error is None
                and reread_size == finfo.size
                and reread_sha == res.src_sha256
            )
            err = res.error
            if err is None and not matched:
                err = "SHA256_MISMATCH_AFTER_REREAD"
            file_results.append(
                FileCopyResult(
                    relpath=finfo.relpath,
                    size=reread_size,
                    src_sha256=res.src_sha256,
                    dst_sha256=reread_sha,
                    matched=matched,
                    fadvise_ok=res.fadvise_ok or fadv2,
                    error=err,
                )
            )
    else:
        tasks = [
            (
                item.src,
                dst_partial,
                finfo.relpath,
                finfo.size,
                finfo.mode,
                finfo.atime_ns,
                finfo.mtime_ns,
                expected_uid,
            )
            for finfo in src_scan.files
        ]
        if workers <= 1 or len(tasks) <= 1:
            for task in tasks:
                file_results.append(_copy_and_verify_one_file(task))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_copy_and_verify_one_file, t) for t in tasks]
                for fut in as_completed(futs):
                    file_results.append(fut.result())

    file_results.sort(key=lambda r: r.relpath)
    failed_files = [r for r in file_results if not r.matched]
    base_record["fadvise_ok_files"] = sum(1 for r in file_results if r.fadvise_ok)

    if failed_files:
        first_fail = failed_files[0]
        base_record["status"] = "FAILED_HASH_VERIFY"
        base_record["reason"] = (
            f"FILE_VERIFY_FAILED:count={len(failed_files)},"
            f"first={first_fail.relpath},err={first_fail.error}"
        )
        base_record["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        return base_record

    # 9. Apply source directory modes bottom-up on <dst>.partial.
    for dinfo in sorted(src_scan.dirs, key=lambda d: d.relpath.count("/"), reverse=True):
        os.chmod(os.path.join(dst_partial, dinfo.relpath), dinfo.mode)
    os.chmod(dst_partial, stat.S_IMODE(os.lstat(item.src).st_mode))

    # 10. Independent tree-level walk of <dst>.partial: file count, bytes, dir count, symlink count & targets.
    dst_scan = scan_tree_nofollow(dst_partial, expected_uid)
    src_file_set = [(f.relpath, f.size) for f in src_scan.files]
    dst_file_set = [(f.relpath, f.size) for f in dst_scan.files]
    src_dir_set = [d.relpath for d in src_scan.dirs]
    dst_dir_set = [d.relpath for d in dst_scan.dirs]
    src_sym_set = [(s.relpath, s.target) for s in src_scan.symlinks]
    dst_sym_set = [(s.relpath, s.target) for s in dst_scan.symlinks]

    if (
        len(dst_scan.files) != len(src_scan.files)
        or dst_scan.total_bytes != src_scan.total_bytes
        or len(dst_scan.dirs) != len(src_scan.dirs)
        or len(dst_scan.symlinks) != len(src_scan.symlinks)
        or dst_file_set != src_file_set
        or dst_dir_set != src_dir_set
        or dst_sym_set != src_sym_set
    ):
        base_record["status"] = "FAILED_TREE_MISMATCH"
        base_record["reason"] = (
            f"TREE_MISMATCH:files={len(src_scan.files)}/{len(dst_scan.files)},"
            f"bytes={src_scan.total_bytes}/{dst_scan.total_bytes},"
            f"symlinks={len(src_scan.symlinks)}/{len(dst_scan.symlinks)}"
        )
        base_record["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        return base_record

    base_record["two_sides_ok"] = True

    # 11. Verify against reference hashes (27B, 8B, Qwen4, Eduardo) before finalizing.
    dst_hash_map: Dict[str, Tuple[int, str]] = {
        r.relpath: (r.size, r.dst_sha256) for r in file_results
    }
    ref_result = verify_reference_hashes(item, dst_hash_map)
    base_record["ref_ok"] = bool(ref_result["ref_ok"])
    base_record["ref_status"] = str(ref_result["ref_status"])
    base_record["ref_detail"] = ref_result

    if not ref_result["ref_ok"]:
        base_record["status"] = "FAILED_REF_HASH"
        base_record["reason"] = f"REF_HASH_FAILED:{ref_result['ref_status']}"
        base_record["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        return base_record

    # 12. Atomically rename <dst>.partial -> <dst> (ONLY rename in Stage 1) and write 0600 manifest.
    _finalize_partial_dir(dst_partial, item.dst)

    elapsed = round(time.monotonic() - t0, 2)
    base_record["status"] = "VERIFIED"
    base_record["reason"] = "OK"
    base_record["elapsed_seconds"] = elapsed
    base_record["data_avail_after_bytes"] = get_avail_bytes(data_mount)

    manifest_payload = dict(base_record)
    manifest_payload["files"] = [
        {
            "relpath": r.relpath,
            "size": r.size,
            "src_sha256": r.src_sha256,
            "dst_sha256": r.dst_sha256,
        }
        for r in file_results
    ]
    manifest_payload["symlinks"] = [asdict(s) for s in src_scan.symlinks]
    _write_json_0600(manifest_path, manifest_payload)

    sha_lines = [f"{r.dst_sha256}  {r.relpath}" for r in file_results]
    _write_text_0600(sha256_out_path, ("\n".join(sha_lines) + "\n") if sha_lines else "")

    return base_record


def run_copy(
    items: Sequence[MigrationItem] = MIGRATION_ITEMS,
    run_dir: str = DEFAULT_RUN_DIR,
    src_prefix: str = DEFAULT_SRC_PREFIX,
    data_mount: str = DEFAULT_DATA_MOUNT,
    shm_mount: str = DEFAULT_SHM_MOUNT,
    min_free_bytes: int = MIN_FREE_DATA_BYTES,
    workers: int = MAX_WORKERS,
    expected_uid: Optional[int] = None,
    post_copy_hook: Optional[Callable[[str, str], None]] = None,
) -> Tuple[int, dict]:
    """Run Stage 1 copy across all hardcoded items in order, stopping on first error or floor hit."""
    if workers < 1 or workers > MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}, got {workers}")

    os.umask(0o077)
    _ensure_dir(run_dir, 0o700)
    _ensure_dir(os.path.join(run_dir, "manifests"), 0o700)

    uid = os.getuid() if expected_uid is None else expected_uid
    t_start = time.monotonic()

    df_before = run_df_snapshot([data_mount, shm_mount])
    avail_before = get_avail_bytes(data_mount)

    print("=== df BEFORE ===", flush=True)
    if df_before:
        print(df_before, flush=True)

    results: List[dict] = []
    overall_status = "STAGE1_COPY_VERIFIED"
    rc = 0
    failures = 0

    for idx, item in enumerate(items, start=1):
        rec = copy_one_item(
            item=item,
            run_dir=run_dir,
            src_prefix=src_prefix,
            data_mount=data_mount,
            min_free_bytes=min_free_bytes,
            workers=workers,
            expected_uid=uid,
            post_copy_hook=post_copy_hook,
        )
        results.append(rec)
        avail_now = get_avail_bytes(data_mount)
        print(
            f"[{idx}/{len(items)}] {item.name} (orig#{item.orig_index}): "
            f"status={rec['status']} files={rec['file_count']} "
            f"bytes={rec['total_bytes']} symlinks={rec['symlink_count']} "
            f"two_sides={rec['two_sides_ok']} ref={rec['ref_status'] or rec['ref_label']} "
            f"elapsed={rec['elapsed_seconds']}s data_avail={_gib(avail_now)}GiB"
            + (f" reason={rec['reason']}" if rec["status"] not in ("VERIFIED", "SKIPPED_ALREADY_VERIFIED") else ""),
            flush=True,
        )
        if rec["status"] not in ("VERIFIED", "SKIPPED_ALREADY_VERIFIED"):
            overall_status = rec["status"]
            failures += 1
            rc = 3 if rec["status"] == "STOPPED_DATA_FLOOR" else 2
            break

    df_after = run_df_snapshot([data_mount, shm_mount])
    avail_after = get_avail_bytes(data_mount)
    print("=== df AFTER ===", flush=True)
    if df_after:
        print(df_after, flush=True)

    q27 = next((r for r in results if r["name"] == "Qwen3.6-27B"), None)
    items_verified = sum(1 for r in results if r["status"] == "VERIFIED")
    items_skipped = sum(1 for r in results if r["status"] == "SKIPPED_ALREADY_VERIFIED")
    items_failed = sum(1 for r in results if r["status"] not in ("VERIFIED", "SKIPPED_ALREADY_VERIFIED"))
    total_files = sum(int(r["file_count"]) for r in results if r["status"] in ("VERIFIED", "SKIPPED_ALREADY_VERIFIED"))
    total_bytes = sum(int(r["total_bytes"]) for r in results if r["status"] in ("VERIFIED", "SKIPPED_ALREADY_VERIFIED"))
    total_symlinks = sum(int(r["symlink_count"]) for r in results if r["status"] in ("VERIFIED", "SKIPPED_ALREADY_VERIFIED"))

    summary_path = os.path.join(run_dir, "stage1_summary.json")
    summary = {
        "status": overall_status,
        "rc": rc,
        "calls": 0,
        "failures": failures,
        "items_total": len(items),
        "items_processed": len(results),
        "items_verified": items_verified,
        "items_skipped": items_skipped,
        "items_failed": items_failed,
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_symlinks": total_symlinks,
        "workers": workers,
        "min_free_data_gib": _gib(min_free_bytes),
        "data_avail_before_bytes": avail_before,
        "data_avail_after_bytes": avail_after,
        "data_avail_before_gib": _gib(avail_before),
        "data_avail_after_gib": _gib(avail_after),
        "fadvise_supported": bool(hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")),
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "df_before": df_before,
        "df_after": df_after,
        "qwen27b": {
            "status": q27["status"] if q27 else "NOT_RUN",
            "dst": q27["dst"] if q27 else "",
            "file_count": q27["file_count"] if q27 else 0,
            "total_bytes": q27["total_bytes"] if q27 else 0,
            "two_sides_ok": q27["two_sides_ok"] if q27 else False,
            "ref_ok": q27["ref_ok"] if q27 else False,
            "ref_status": q27["ref_status"] if q27 else "",
        },
        "items": results,
        "summary_json": summary_path,
    }
    _write_json_0600(summary_path, summary)

    print("---- stage1_receipt ----", flush=True)
    print(f"status: {summary['status']}", flush=True)
    print(f"rc: {summary['rc']}", flush=True)
    print(f"calls: {summary['calls']}", flush=True)
    print(f"failures: {summary['failures']}", flush=True)
    print(f"items_total: {summary['items_total']}", flush=True)
    print(f"items_verified: {summary['items_verified']}", flush=True)
    print(f"items_skipped: {summary['items_skipped']}", flush=True)
    print(f"items_failed: {summary['items_failed']}", flush=True)
    print(f"qwen27b_status: {summary['qwen27b']['status']}", flush=True)
    print(f"qwen27b_dst: {summary['qwen27b']['dst']}", flush=True)
    print(f"qwen27b_files: {summary['qwen27b']['file_count']}", flush=True)
    print(f"qwen27b_bytes: {summary['qwen27b']['total_bytes']}", flush=True)
    print(f"qwen27b_two_sides_ok: {summary['qwen27b']['two_sides_ok']}", flush=True)
    print(f"qwen27b_ref_status: {summary['qwen27b']['ref_status']}", flush=True)
    print(f"total_files: {summary['total_files']}", flush=True)
    print(f"total_bytes: {summary['total_bytes']}", flush=True)
    print(f"total_symlinks: {summary['total_symlinks']}", flush=True)
    print(f"fadvise_supported: {summary['fadvise_supported']}", flush=True)
    print(f"data_avail_before_gib: {summary['data_avail_before_gib']}", flush=True)
    print(f"data_avail_after_gib: {summary['data_avail_after_gib']}", flush=True)
    print(f"elapsed_seconds: {summary['elapsed_seconds']}", flush=True)
    print(f"summary_json: {summary_path}", flush=True)

    return rc, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shm_migrate.py",
        description="T-055 Stage 1: Copy and SHA-256 verify hardcoded /dev/shm items back to /data.",
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_copy = sub.add_parser(
        "copy",
        help="Stage 1 only: copy hardcoded items to /data with SHA-256 verification (no delete/switch).",
        allow_abbrev=False,
    )
    p_copy.add_argument(
        "--run-dir",
        default=DEFAULT_RUN_DIR,
        help=f"Directory for 0600 manifests and stage1_summary.json (default: {DEFAULT_RUN_DIR}).",
    )
    p_copy.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Max parallel hash/copy worker processes (1..{MAX_WORKERS}, default: {MAX_WORKERS}).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "copy":
        rc, _ = run_copy(run_dir=args.run_dir, workers=args.workers)
        return rc
    raise SystemExit(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
