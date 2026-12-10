#!/usr/bin/env python3
"""T-055 Stages 1 & 2: Copy/verify (`copy`) and atomic symlink switch + CPU smoke (`switch`).

NO `cleanup` subcommand and NO directory deletion (`rmtree`/`rmdir`):
- Stage 1 (`copy`): copy hardcoded 9 items from /dev/shm to /data with double SHA-256 + DONTNEED.
- Stage 2 (`switch`):
  1. Hard pre-checks: 8 GPUs idle (<500 MiB, 0 compute apps), Stage 1 VERIFIED manifests for all
     9 items, zero current-user open files/mappings under /proc/*/maps & /proc/*/fd for the 9
     items + data_offload + 6 cache paths, and clean pre-state validation.
  2. Atomic same-fs rename `/dev/shm/zhujie_a_group/<X>` -> `.old_<X>` + symlink `<X> -> /data/...`
     for the 9 items (idempotent rerun supported).
  3. Atomic repoint of `$BASE/models/Qwen3.6-27B` & `Meta-Llama-3.1-8B-Instruct` symlinks -> `/data`.
  4. Replace the 6 T-043 cache symlinks with real empty `0700` dirs on `/data` and rename
     `/dev/shm/zhujie_a_group/data_offload` -> `.old_data_offload` (never deletes contents).
  5. Protected untouched paths: `t053_work`, `t036_a2_merged` are never modified.
  6. Pure-CPU smoke test via switched `/dev/shm/...` symlinks (config, tokenizer, safetensors
     headers only, checkpoint metadata/index readability; 0 GPU, no vLLM).
  7. Install idempotent `restore_shm_links.sh` into `$BASE/runs/t055_shm_return_v1/`.
- Never prints or exposes any file contents; manifests/summaries are written with mode 0600.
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
import struct
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB
MAX_WORKERS = 4
MIN_FREE_DATA_BYTES = 120 * 1024 * 1024 * 1024  # 120 GiB
GPU_MEM_THRESHOLD_MIB = 500
MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap
DEFAULT_RUN_DIR = "/data/users/zhujie/bzhang/a_group_pro5000/runs/t055_shm_return_v1"
DEFAULT_SRC_PREFIX = "/dev/shm/zhujie_a_group"
DEFAULT_DATA_MOUNT = "/data"
DEFAULT_SHM_MOUNT = "/dev/shm"

HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Hardcoded $BASE/models/ symlinks to repoint from /dev/shm -> /data/weights (Stage 2).
# Tuple: (link_path, expected_old_target, new_data_target)
MODELS_SYMLINKS: Tuple[Tuple[str, str, str], ...] = (
    (
        "/data/users/zhujie/bzhang/a_group_pro5000/models/Qwen3.6-27B",
        "/dev/shm/zhujie_a_group/Qwen3.6-27B",
        "/data/users/zhujie/bzhang/a_group_pro5000/weights/Qwen3.6-27B",
    ),
    (
        "/data/users/zhujie/bzhang/a_group_pro5000/models/Meta-Llama-3.1-8B-Instruct",
        "/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct",
        "/data/users/zhujie/bzhang/a_group_pro5000/weights/Meta-Llama-3.1-8B-Instruct",
    ),
)

# Exact 6 cache paths offloaded by T-043: replace symlink -> real empty 0700 dir on /data.
CACHE_OFFLOAD_PAIRS: Tuple[Tuple[str, str], ...] = (
    (
        "/data/users/zhujie/bzhang/a_group_pro5000/cache/vllm",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/bzhang/a_group_pro5000/cache/vllm",
    ),
    (
        "/data/users/zhujie/bzhang/a_group_pro5000/cache/triton",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/bzhang/a_group_pro5000/cache/triton",
    ),
    (
        "/data/users/zhujie/bzhang/a_group_pro5000/cache/inductor",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/bzhang/a_group_pro5000/cache/inductor",
    ),
    (
        "/data/users/zhujie/.cache/vllm",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/.cache/vllm",
    ),
    (
        "/data/users/zhujie/.triton/cache",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/.triton/cache",
    ),
    (
        "/data/users/zhujie/bzhang/a_group_pro5000/cache/pip",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/bzhang/a_group_pro5000/cache/pip",
    ),
)

DATA_OFFLOAD_SRC = "/dev/shm/zhujie_a_group/data_offload"
DATA_OFFLOAD_OLD = "/dev/shm/zhujie_a_group/.old_data_offload"

# Explicitly protected paths that Stage 2 & Stage 3 MUST NEVER touch.
PROTECTED_UNTOUCHED_PATHS: Tuple[str, ...] = (
    "/dev/shm/zhujie_a_group/t053_work",
    "/dev/shm/zhujie_a_group/t036_a2_merged",
)

# Hardcoded Stage 3 cleanup whitelist (EXACTLY 10 literal absolute paths; NO wildcards).
CLEANUP_OLD_TARGETS: Tuple[str, ...] = (
    "/dev/shm/zhujie_a_group/.old_Qwen3.6-27B",
    "/dev/shm/zhujie_a_group/.old_t026_archive",
    "/dev/shm/zhujie_a_group/.old_t035_ckpt",
    "/dev/shm/zhujie_a_group/.old_t036_a2_lora",
    "/dev/shm/zhujie_a_group/.old_t036_ra_lora",
    "/dev/shm/zhujie_a_group/.old_t052_work",
    "/dev/shm/zhujie_a_group/.old_Qwen4-35B-A3B",
    "/dev/shm/zhujie_a_group/.old_Eduardo-27b-3bbf17e",
    "/dev/shm/zhujie_a_group/.old_Meta-Llama-3.1-8B-Instruct",
    "/dev/shm/zhujie_a_group/.old_data_offload",
)

WEIGHT_ITEM_NAMES = frozenset(
    {
        "Qwen3.6-27B",
        "Qwen4-35B-A3B",
        "Eduardo-27b-3bbf17e",
        "Meta-Llama-3.1-8B-Instruct",
    }
)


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


# =============================================================================
# Stage 2: Atomic symlink switch + pure-CPU smoke + restore script installation
# (NO directory deletion, NO cleanup subcommand, NEVER touches t053_work)
# =============================================================================


def _old_path_for_shm_item(src: str) -> str:
    parent = os.path.dirname(src)
    base = os.path.basename(src)
    return os.path.join(parent, f".old_{base}")


def _rename_shm_dir_to_old(src: str, old_dst: str, src_prefix: str) -> None:
    """Same-fs atomic rename `<prefix>/<X>` -> `<prefix>/.old_<X>` (never deletes)."""
    if not _is_under_prefix(src, src_prefix) or not _is_under_prefix(old_dst, src_prefix):
        raise ValueError(f"REFUSE_OUTSIDE_PREFIX_RENAME:{src}->{old_dst}")
    if os.path.dirname(src) != os.path.dirname(old_dst):
        raise ValueError(f"REFUSE_CROSS_DIR_RENAME:{src}->{old_dst}")
    if os.path.basename(old_dst) != f".old_{os.path.basename(src)}":
        raise ValueError(f"REFUSE_NON_OLD_RENAME:{src}->{old_dst}")
    if os.path.islink(src) or not os.path.isdir(src):
        raise ValueError(f"REFUSE_NON_REAL_DIR_RENAME:{src}")
    if os.path.lexists(old_dst):
        raise FileExistsError(f"OLD_TARGET_ALREADY_EXISTS:{old_dst}")
    os.rename(src, old_dst)
    _fsync_dir(os.path.dirname(src))


def _atomic_repoint_symlink(link_path: str, new_target: str) -> None:
    """Atomically repoint an existing verified symlink without touching real directories."""
    if not os.path.islink(link_path):
        raise ValueError(f"REFUSE_REPOINT_NON_SYMLINK:{link_path}")
    tmp_link = f"{link_path}.t055_tmp_{os.getpid()}"
    if os.path.lexists(tmp_link):
        raise FileExistsError(f"TEMP_LINK_EXISTS:{tmp_link}")
    os.symlink(new_target, tmp_link)
    os.replace(tmp_link, link_path)
    _fsync_dir(os.path.dirname(link_path))


def _unlink_verified_symlink(link_path: str, expected_target: str) -> None:
    """Unlink ONLY a single verified symlink (NEVER a regular file or real directory)."""
    lst = os.lstat(link_path)
    if not stat.S_ISLNK(lst.st_mode):
        raise ValueError(f"REFUSE_UNLINK_NON_SYMLINK:{link_path}")
    actual = os.readlink(link_path).rstrip("/")
    if actual != expected_target.rstrip("/"):
        raise ValueError(
            f"REFUSE_UNLINK_TARGET_MISMATCH:{link_path}:got={actual},expected={expected_target}"
        )
    os.unlink(link_path)


def check_gpus_idle(mem_threshold_mib: int = GPU_MEM_THRESHOLD_MIB) -> dict:
    """Verify all GPUs are idle (<500 MiB memory used, 0 compute apps). Ignores GPU util sensor."""
    try:
        gpu_proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
        apps_proc = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return {"ok": False, "reason": f"NVIDIA_SMI_ERROR:{exc}", "gpus": [], "compute_apps": []}

    if gpu_proc.returncode != 0 or apps_proc.returncode != 0:
        return {
            "ok": False,
            "reason": f"NVIDIA_SMI_RC:{gpu_proc.returncode}/{apps_proc.returncode}",
            "gpus": [],
            "compute_apps": [],
        }

    gpus: List[dict] = []
    busy_gpus: List[dict] = []
    for raw in (gpu_proc.stdout or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            return {"ok": False, "reason": f"NVIDIA_SMI_PARSE_ERROR:{line}", "gpus": [], "compute_apps": []}
        idx = int(parts[0])
        mem_mib = int(float(parts[1]))
        entry = {"index": idx, "memory_used_mib": mem_mib}
        gpus.append(entry)
        if mem_mib >= mem_threshold_mib:
            busy_gpus.append(entry)

    compute_apps: List[dict] = []
    for raw in (apps_proc.stdout or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        compute_apps.append({"pid": parts[0], "used_memory": parts[1] if len(parts) > 1 else ""})

    if not gpus:
        return {"ok": False, "reason": "NO_GPUS_DETECTED", "gpus": [], "compute_apps": compute_apps}
    if busy_gpus or compute_apps:
        return {
            "ok": False,
            "reason": f"GPUS_BUSY:busy_gpus={len(busy_gpus)},compute_apps={len(compute_apps)}",
            "gpus": gpus,
            "compute_apps": compute_apps,
        }
    return {"ok": True, "reason": "OK", "gpu_count": len(gpus), "gpus": gpus, "compute_apps": []}


def scan_proc_open_paths(
    watched_paths: Sequence[str],
    expected_uid: int,
    proc_root: str = "/proc",
    ignore_pid: Optional[int] = None,
) -> List[dict]:
    """Scan /proc/<pid>/fd and /proc/<pid>/maps for current-user processes holding watched paths."""
    norm_watched = [os.path.normpath(p).rstrip("/") for p in watched_paths]
    self_pid = os.getpid() if ignore_pid is None else ignore_pid
    hits: List[dict] = []

    def _match_watched(raw_path: str) -> Optional[str]:
        cleaned = raw_path.strip()
        if cleaned.endswith(" (deleted)"):
            cleaned = cleaned[: -len(" (deleted)")]
        if not cleaned.startswith("/"):
            return None
        cleaned = os.path.normpath(cleaned)
        for wp in norm_watched:
            if cleaned == wp or cleaned.startswith(wp + "/"):
                return wp
        return None

    try:
        proc_entries = sorted(os.listdir(proc_root))
    except OSError:
        return hits

    for name in proc_entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == self_pid:
            continue
        pdir = os.path.join(proc_root, name)
        try:
            pst = os.lstat(pdir)
        except OSError:
            continue
        if pst.st_uid != expected_uid:
            continue

        matched_targets: set = set()
        # Check /proc/<pid>/fd/*
        fd_dir = os.path.join(pdir, "fd")
        try:
            for fd_name in os.listdir(fd_dir):
                try:
                    target = os.readlink(os.path.join(fd_dir, fd_name))
                except OSError:
                    continue
                wp = _match_watched(target)
                if wp is not None:
                    matched_targets.add(("fd", wp))
        except OSError:
            pass

        # Check /proc/<pid>/maps
        maps_path = os.path.join(pdir, "maps")
        try:
            with open(maps_path, "r", encoding="utf-8", errors="ignore") as mf:
                for line in mf:
                    parts = line.strip().split(None, 5)
                    if len(parts) < 6:
                        continue
                    wp = _match_watched(parts[5])
                    if wp is not None:
                        matched_targets.add(("maps", wp))
        except OSError:
            pass

        if matched_targets:
            comm = ""
            try:
                with open(os.path.join(pdir, "comm"), "r", encoding="utf-8", errors="ignore") as cf:
                    comm = cf.read().strip()
            except OSError:
                pass
            hits.append(
                {
                    "pid": pid,
                    "comm": comm,
                    "matches": sorted([f"{kind}:{wp}" for kind, wp in matched_targets]),
                }
            )
    return hits


def _snapshot_protected_paths(paths: Sequence[str]) -> Dict[str, dict]:
    snap: Dict[str, dict] = {}
    for p in paths:
        if not os.path.lexists(p):
            snap[p] = {"exists": False}
            continue
        lst = os.lstat(p)
        snap[p] = {
            "exists": True,
            "islink": stat.S_ISLNK(lst.st_mode),
            "isdir": stat.S_ISDIR(lst.st_mode),
            "ino": int(lst.st_ino),
            "mtime_ns": int(lst.st_mtime_ns),
        }
    return snap


def _verify_stage1_completed(
    items: Sequence[MigrationItem],
    run_dir: str,
    expected_uid: int,
) -> Tuple[bool, str, Dict[str, dict]]:
    summary_path = os.path.join(run_dir, "stage1_summary.json")
    if not os.path.isfile(summary_path):
        return False, f"STAGE1_SUMMARY_MISSING:{summary_path}", {}
    try:
        with open(summary_path, "r", encoding="utf-8") as fh:
            s1 = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"STAGE1_SUMMARY_UNREADABLE:{exc}", {}

    if s1.get("status") != "STAGE1_COPY_VERIFIED" or int(s1.get("rc", -1)) != 0 or int(s1.get("failures", -1)) != 0:
        return (
            False,
            f"STAGE1_NOT_VERIFIED:status={s1.get('status')},rc={s1.get('rc')},failures={s1.get('failures')}",
            {},
        )

    manifests: Dict[str, dict] = {}
    for item in items:
        mpath = os.path.join(run_dir, "manifests", f"{item.name}.json")
        mdata = _check_verified_manifest_for_skip(mpath, item)
        if mdata is None:
            return False, f"STAGE1_ITEM_MANIFEST_INVALID:{item.name}", {}
        if os.path.lexists(f"{item.dst}.partial"):
            return False, f"STAGE1_PARTIAL_PRESENT:{item.dst}.partial", {}
        dst_st = os.lstat(item.dst)
        if dst_st.st_uid != expected_uid:
            return False, f"DST_UID_MISMATCH:{item.dst}", {}
        manifests[item.name] = mdata
    return True, "OK", manifests


def _verify_safetensors_header(path: str) -> Tuple[bool, int, str]:
    """Read ONLY the 8-byte header length + JSON header of a .safetensors file (no tensor load)."""
    try:
        st = os.stat(path)
        file_size = int(st.st_size)
        if file_size < 10:
            return False, 0, f"SAFETENSORS_TOO_SMALL:{file_size}"
        with open(path, "rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return False, 0, "SAFETENSORS_SHORT_LEN"
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or (8 + header_len) > file_size:
                return False, 0, f"SAFETENSORS_BAD_HEADER_LEN:{header_len}/{file_size}"
            header_bytes = fh.read(header_len)
            if len(header_bytes) != header_len:
                return False, 0, "SAFETENSORS_SHORT_HEADER"
        hdr = json.loads(header_bytes.decode("utf-8"))
        if not isinstance(hdr, dict):
            return False, 0, "SAFETENSORS_HEADER_NOT_DICT"
        tensor_count = 0
        data_region_len = file_size - (8 + header_len)
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if not isinstance(v, dict) or "dtype" not in v or "shape" not in v or "data_offsets" not in v:
                return False, tensor_count, f"SAFETENSORS_BAD_TENSOR_ENTRY:{k}"
            offsets = v["data_offsets"]
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not isinstance(offsets[0], int)
                or not isinstance(offsets[1], int)
                or offsets[0] < 0
                or offsets[1] < offsets[0]
                or offsets[1] > data_region_len
            ):
                return False, tensor_count, f"SAFETENSORS_BAD_OFFSETS:{k}"
            tensor_count += 1
        return True, tensor_count, "OK"
    except Exception as exc:
        return False, 0, f"SAFETENSORS_ERROR:{exc}"


def smoke_test_weight_item_cpu(item: MigrationItem) -> dict:
    """Pure-CPU smoke test for one weight dir accessed via its switched /dev/shm symlink."""
    result = {
        "name": item.name,
        "via_path": item.src,
        "resolved_path": "",
        "ok": False,
        "reason": "",
        "model_type": "",
        "config_ok": False,
        "tokenizer_config_ok": False,
        "tokenizer_files_ok": 0,
        "index_json_present": False,
        "index_shards_ok": 0,
        "safetensors_files": 0,
        "safetensors_headers_ok": 0,
        "tensors_total": 0,
    }
    if not os.path.islink(item.src):
        result["reason"] = f"NOT_SYMLINK:{item.src}"
        return result
    resolved = os.path.realpath(item.src)
    result["resolved_path"] = resolved
    if resolved != os.path.realpath(item.dst):
        result["reason"] = f"SYMLINK_TARGET_MISMATCH:{resolved}!={os.path.realpath(item.dst)}"
        return result

    # 1. config.json
    cfg_path = os.path.join(item.src, "config.json")
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        if not isinstance(cfg, dict):
            result["reason"] = "CONFIG_NOT_DICT"
            return result
        result["config_ok"] = True
        result["model_type"] = str(cfg.get("model_type") or (cfg.get("architectures") or [""])[0])
    except Exception as exc:
        result["reason"] = f"CONFIG_ERROR:{exc}"
        return result

    # 2. tokenizer_config.json
    tok_cfg_path = os.path.join(item.src, "tokenizer_config.json")
    try:
        with open(tok_cfg_path, "r", encoding="utf-8") as fh:
            tcfg = json.load(fh)
        if not isinstance(tcfg, dict):
            result["reason"] = "TOKENIZER_CONFIG_NOT_DICT"
            return result
        result["tokenizer_config_ok"] = True
    except Exception as exc:
        result["reason"] = f"TOKENIZER_CONFIG_ERROR:{exc}"
        return result

    # 3. Tokenizer payload files (verify readable without printing contents)
    tok_candidates = (
        "tokenizer.json",
        "tokenizer-compat/tokenizer.json",
        "tiktoken.model",
        "tokenizer.model",
        "tokenizer-compat/vocab.json",
        "tokenizer-compat/merges.txt",
        "vocab.json",
        "merges.txt",
    )
    tok_ok = 0
    for rel in tok_candidates:
        tpath = os.path.join(item.src, rel)
        if not os.path.isfile(tpath):
            continue
        try:
            if os.stat(tpath).st_size <= 0:
                result["reason"] = f"EMPTY_TOKENIZER_FILE:{rel}"
                return result
            if rel.endswith(".json"):
                with open(tpath, "r", encoding="utf-8") as fh:
                    obj = json.load(fh)
                if not isinstance(obj, dict):
                    result["reason"] = f"BAD_TOKENIZER_JSON:{rel}"
                    return result
            else:
                with open(tpath, "rb") as fh:
                    chunk = fh.read(64)
                if not chunk:
                    result["reason"] = f"UNREADABLE_TOKENIZER_FILE:{rel}"
                    return result
            tok_ok += 1
        except Exception as exc:
            result["reason"] = f"TOKENIZER_FILE_ERROR:{rel}:{exc}"
            return result
    result["tokenizer_files_ok"] = tok_ok
    if tok_ok == 0:
        result["reason"] = "NO_TOKENIZER_FILES_FOUND"
        return result

    # 4. Safetensors index (if present) and ALL *.safetensors headers
    st_files = sorted(
        fn for fn in os.listdir(item.src)
        if fn.endswith(".safetensors") and os.path.isfile(os.path.join(item.src, fn))
    )
    result["safetensors_files"] = len(st_files)
    if not st_files:
        result["reason"] = "NO_SAFETENSORS_FILES"
        return result

    idx_path = os.path.join(item.src, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        result["index_json_present"] = True
        try:
            with open(idx_path, "r", encoding="utf-8") as fh:
                idx_obj = json.load(fh)
            wmap = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
            if not isinstance(wmap, dict) or not wmap:
                result["reason"] = "INVALID_SAFETENSORS_INDEX"
                return result
            expected_shards = sorted(set(str(v) for v in wmap.values()))
            for shard_name in expected_shards:
                if shard_name not in st_files:
                    result["reason"] = f"INDEX_SHARD_MISSING:{shard_name}"
                    return result
            result["index_shards_ok"] = len(expected_shards)
        except Exception as exc:
            result["reason"] = f"INDEX_JSON_ERROR:{exc}"
            return result

    headers_ok = 0
    tensors_total = 0
    for fn in st_files:
        ok_h, n_tensors, h_reason = _verify_safetensors_header(os.path.join(item.src, fn))
        if not ok_h:
            result["reason"] = f"{fn}:{h_reason}"
            return result
        headers_ok += 1
        tensors_total += n_tensors

    result["safetensors_headers_ok"] = headers_ok
    result["tensors_total"] = tensors_total
    result["ok"] = True
    result["reason"] = "OK"
    return result


def smoke_test_checkpoint_item_cpu(item: MigrationItem, stage1_manifest: dict) -> dict:
    """Pure-CPU smoke test for one checkpoint/archive dir accessed via switched /dev/shm symlink."""
    result = {
        "name": item.name,
        "via_path": item.src,
        "resolved_path": "",
        "ok": False,
        "reason": "",
        "file_count": 0,
        "total_bytes": 0,
        "json_ok": 0,
        "safetensors_headers_ok": 0,
        "tensors_total": 0,
        "other_readable_ok": 0,
    }
    if not os.path.islink(item.src):
        result["reason"] = f"NOT_SYMLINK:{item.src}"
        return result
    resolved = os.path.realpath(item.src)
    result["resolved_path"] = resolved
    if resolved != os.path.realpath(item.dst):
        result["reason"] = f"SYMLINK_TARGET_MISMATCH:{resolved}!={os.path.realpath(item.dst)}"
        return result

    scan = scan_tree_nofollow(item.src, expected_uid=None)
    result["file_count"] = len(scan.files)
    result["total_bytes"] = scan.total_bytes

    exp_files = int(stage1_manifest.get("file_count", -1))
    exp_bytes = int(stage1_manifest.get("total_bytes", -1))
    if len(scan.files) != exp_files or scan.total_bytes != exp_bytes:
        result["reason"] = (
            f"COUNT_MISMATCH:files={len(scan.files)}/{exp_files},bytes={scan.total_bytes}/{exp_bytes}"
        )
        return result

    json_ok = 0
    st_ok = 0
    tensors_total = 0
    other_ok = 0
    for finfo in scan.files:
        fpath = os.path.join(item.src, finfo.relpath)
        lower = finfo.relpath.lower()
        try:
            if lower.endswith(".json"):
                with open(fpath, "r", encoding="utf-8") as fh:
                    json.load(fh)
                json_ok += 1
            elif lower.endswith(".safetensors"):
                ok_h, n_t, h_reason = _verify_safetensors_header(fpath)
                if not ok_h:
                    result["reason"] = f"{finfo.relpath}:{h_reason}"
                    return result
                st_ok += 1
                tensors_total += n_t
            else:
                with open(fpath, "rb") as fh:
                    _ = fh.read(64)
                other_ok += 1
        except Exception as exc:
            result["reason"] = f"READ_ERROR:{finfo.relpath}:{exc}"
            return result

    result["json_ok"] = json_ok
    result["safetensors_headers_ok"] = st_ok
    result["tensors_total"] = tensors_total
    result["other_readable_ok"] = other_ok
    result["ok"] = True
    result["reason"] = "OK"
    return result


def _install_restore_script(run_dir: str, restore_script_src: Optional[str] = None) -> Tuple[str, str]:
    src = restore_script_src or os.path.join(os.path.dirname(os.path.abspath(__file__)), "restore_shm_links.sh")
    if not os.path.isfile(src):
        raise FileNotFoundError(f"RESTORE_SCRIPT_MISSING:{src}")
    with open(src, "rb") as fh:
        raw = fh.read()
    digest = hashlib.sha256(raw).hexdigest()
    dst = os.path.join(run_dir, "restore_shm_links.sh")
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700)
    try:
        view = memoryview(raw)
        sent = 0
        while sent < len(raw):
            n = os.write(fd, view[sent:])
            sent += n
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(dst, 0o700)
    return dst, digest


def run_switch(
    items: Sequence[MigrationItem] = MIGRATION_ITEMS,
    models_symlinks: Sequence[Tuple[str, str, str]] = MODELS_SYMLINKS,
    cache_pairs: Sequence[Tuple[str, str]] = CACHE_OFFLOAD_PAIRS,
    data_offload_src: str = DATA_OFFLOAD_SRC,
    data_offload_old: str = DATA_OFFLOAD_OLD,
    protected_paths: Sequence[str] = PROTECTED_UNTOUCHED_PATHS,
    run_dir: str = DEFAULT_RUN_DIR,
    src_prefix: str = DEFAULT_SRC_PREFIX,
    data_mount: str = DEFAULT_DATA_MOUNT,
    shm_mount: str = DEFAULT_SHM_MOUNT,
    expected_uid: Optional[int] = None,
    proc_root: str = "/proc",
    gpu_check_fn: Optional[Callable[[], dict]] = None,
    weight_item_names: Sequence[str] = tuple(sorted(WEIGHT_ITEM_NAMES)),
    restore_script_src: Optional[str] = None,
) -> Tuple[int, dict]:
    """Execute T-055 Stage 2: hard pre-checks, atomic symlink switch, CPU smoke, install restore script."""
    os.umask(0o077)
    _ensure_dir(run_dir, 0o700)
    uid = os.getuid() if expected_uid is None else expected_uid
    t_start = time.monotonic()
    weight_set = set(weight_item_names)

    df_before = run_df_snapshot([data_mount, shm_mount])
    print("=== Stage 2 df BEFORE ===", flush=True)
    if df_before:
        print(df_before, flush=True)

    protected_before = _snapshot_protected_paths(protected_paths)
    summary_path = os.path.join(run_dir, "stage2_summary.json")

    def _finish(status: str, rc: int, failures: int, extra: dict) -> Tuple[int, dict]:
        df_after = run_df_snapshot([data_mount, shm_mount])
        print("=== Stage 2 df AFTER ===", flush=True)
        if df_after:
            print(df_after, flush=True)
        protected_after = _snapshot_protected_paths(protected_paths)
        protected_ok = protected_before == protected_after
        if not protected_ok and rc == 0:
            status = "FAILED_PROTECTED_PATH_CHANGED"
            rc = 2
            failures += 1

        payload = {
            "status": status,
            "rc": rc,
            "calls": 0,
            "failures": failures,
            "elapsed_seconds": round(time.monotonic() - t_start, 2),
            "df_before": df_before,
            "df_after": df_after,
            "protected_untouched_ok": protected_ok,
            "protected_before": protected_before,
            "protected_after": protected_after,
            "summary_json": summary_path,
        }
        payload.update(extra)
        _write_json_0600(summary_path, payload)

        print("---- stage2_receipt ----", flush=True)
        print(f"status: {payload['status']}", flush=True)
        print(f"rc: {payload['rc']}", flush=True)
        print(f"calls: {payload['calls']}", flush=True)
        print(f"failures: {payload['failures']}", flush=True)
        print(f"gpus_idle_ok: {payload.get('gpus_idle_ok', False)}", flush=True)
        print(f"open_procs_count: {payload.get('open_procs_count', -1)}", flush=True)
        print(f"items_switched: {payload.get('items_switched', 0)}", flush=True)
        print(f"items_skipped: {payload.get('items_skipped', 0)}", flush=True)
        print(f"models_links_updated: {payload.get('models_links_updated', 0)}", flush=True)
        print(f"models_links_skipped: {payload.get('models_links_skipped', 0)}", flush=True)
        print(f"cache_dirs_restored: {payload.get('cache_dirs_restored', 0)}", flush=True)
        print(f"cache_dirs_skipped: {payload.get('cache_dirs_skipped', 0)}", flush=True)
        print(f"data_offload_status: {payload.get('data_offload_status', 'NOT_RUN')}", flush=True)
        print(f"protected_untouched_ok: {payload['protected_untouched_ok']}", flush=True)
        print(f"smoke_weights_ok: {payload.get('smoke_weights_ok', '0/0')}", flush=True)
        print(f"smoke_ckpts_ok: {payload.get('smoke_ckpts_ok', '0/0')}", flush=True)
        print(f"restore_script_installed: {payload.get('restore_script_installed', '')}", flush=True)
        print(f"restore_script_sha256: {payload.get('restore_script_sha256', '')}", flush=True)
        print(f"elapsed_seconds: {payload['elapsed_seconds']}", flush=True)
        print(f"summary_json: {summary_path}", flush=True)
        return rc, payload

    # Pre-check 1: GPUs idle (<500 MiB, 0 compute apps)
    gpu_info = gpu_check_fn() if gpu_check_fn is not None else check_gpus_idle()
    if not gpu_info.get("ok"):
        print(f"[precheck] FAIL GPUs not idle: {gpu_info.get('reason')}", flush=True)
        return _finish(
            "STOPPED_GPUS_NOT_IDLE",
            2,
            1,
            {"gpus_idle_ok": False, "gpu_check": gpu_info, "open_procs_count": -1},
        )
    print(f"[precheck] GPUs idle OK (count={gpu_info.get('gpu_count', len(gpu_info.get('gpus', [])))})", flush=True)

    # Pre-check 2: Stage 1 verified manifests & destinations exist
    s1_ok, s1_reason, s1_manifests = _verify_stage1_completed(items, run_dir, uid)
    if not s1_ok:
        print(f"[precheck] FAIL Stage 1 check: {s1_reason}", flush=True)
        return _finish(
            "STOPPED_STAGE1_NOT_VERIFIED",
            2,
            1,
            {"gpus_idle_ok": True, "gpu_check": gpu_info, "stage1_check_reason": s1_reason, "open_procs_count": -1},
        )
    print(f"[precheck] Stage 1 manifests verified OK ({len(s1_manifests)}/{len(items)})", flush=True)

    # Pre-check 3: /proc/*/maps & /proc/*/fd open-file scan
    watched: List[str] = [it.src for it in items]
    if data_offload_src:
        watched.append(data_offload_src)
    watched.extend([orig for orig, _ in cache_pairs])
    open_hits = scan_proc_open_paths(watched, expected_uid=uid, proc_root=proc_root)
    if open_hits:
        print(f"[precheck] FAIL open processes detected: count={len(open_hits)}", flush=True)
        return _finish(
            "STOPPED_OPEN_PROCESSES",
            2,
            1,
            {
                "gpus_idle_ok": True,
                "gpu_check": gpu_info,
                "open_procs_count": len(open_hits),
                "open_procs": open_hits,
            },
        )
    print("[precheck] /proc/*/maps & /proc/*/fd open check OK (0 hits)", flush=True)

    # Pre-check 4: All-or-nothing pre-validation of every path before mutating anything
    item_plan: List[Tuple[MigrationItem, str, str]] = []  # (item, action: switch|skip, old_path)
    for item in items:
        if not _is_under_prefix(item.src, src_prefix):
            return _finish(
                "STOPPED_PRECHECK_ITEM_STATE",
                2,
                1,
                {"gpus_idle_ok": True, "open_procs_count": 0, "reason": f"SRC_OUTSIDE_PREFIX:{item.src}"},
            )
        old_path = _old_path_for_shm_item(item.src)
        if os.path.islink(item.src):
            actual_target = os.readlink(item.src).rstrip("/")
            if (
                actual_target == item.dst.rstrip("/")
                and os.path.isdir(old_path)
                and not os.path.islink(old_path)
                and os.lstat(old_path).st_uid == uid
            ):
                item_plan.append((item, "skip", old_path))
                continue
            return _finish(
                "STOPPED_PRECHECK_ITEM_STATE",
                2,
                1,
                {
                    "gpus_idle_ok": True,
                    "open_procs_count": 0,
                    "reason": f"UNEXPECTED_SYMLINK_STATE:{item.src}->{actual_target},old_exists={os.path.lexists(old_path)}",
                },
            )
        ok_src, src_reason = validate_source_root(item.src, src_prefix, uid)
        if not ok_src:
            return _finish(
                "STOPPED_PRECHECK_ITEM_STATE",
                2,
                1,
                {"gpus_idle_ok": True, "open_procs_count": 0, "reason": src_reason},
            )
        if os.path.lexists(old_path):
            return _finish(
                "STOPPED_PRECHECK_ITEM_STATE",
                2,
                1,
                {"gpus_idle_ok": True, "open_procs_count": 0, "reason": f"OLD_PATH_EXISTS:{old_path}"},
            )
        item_plan.append((item, "switch", old_path))

    models_plan: List[Tuple[str, str, str, str]] = []  # (link_path, old_tgt, new_tgt, action)
    for link_path, old_tgt, new_tgt in models_symlinks:
        if not os.path.islink(link_path):
            return _finish(
                "STOPPED_PRECHECK_MODELS_LINK",
                2,
                1,
                {
                    "gpus_idle_ok": True,
                    "open_procs_count": 0,
                    "reason": f"MODELS_PATH_NOT_SYMLINK:{link_path}",
                },
            )
        lst = os.lstat(link_path)
        if lst.st_uid != uid:
            return _finish(
                "STOPPED_PRECHECK_MODELS_LINK",
                2,
                1,
                {"gpus_idle_ok": True, "open_procs_count": 0, "reason": f"MODELS_LINK_UID:{link_path}"},
            )
        cur = os.readlink(link_path).rstrip("/")
        if cur == new_tgt.rstrip("/"):
            models_plan.append((link_path, old_tgt, new_tgt, "skip"))
        elif cur == old_tgt.rstrip("/"):
            models_plan.append((link_path, old_tgt, new_tgt, "update"))
        else:
            return _finish(
                "STOPPED_PRECHECK_MODELS_LINK",
                2,
                1,
                {
                    "gpus_idle_ok": True,
                    "open_procs_count": 0,
                    "reason": f"MODELS_LINK_UNEXPECTED_TARGET:{link_path}->{cur}",
                },
            )

    cache_plan: List[Tuple[str, str, str]] = []  # (orig_path, offload_target, action)
    for orig_path, offload_target in cache_pairs:
        if os.path.islink(orig_path):
            if os.lstat(orig_path).st_uid != uid:
                return _finish(
                    "STOPPED_PRECHECK_CACHE_STATE",
                    2,
                    1,
                    {"gpus_idle_ok": True, "open_procs_count": 0, "reason": f"CACHE_LINK_UID:{orig_path}"},
                )
            cur = os.readlink(orig_path).rstrip("/")
            if cur != offload_target.rstrip("/"):
                return _finish(
                    "STOPPED_PRECHECK_CACHE_STATE",
                    2,
                    1,
                    {
                        "gpus_idle_ok": True,
                        "open_procs_count": 0,
                        "reason": f"CACHE_LINK_UNEXPECTED_TARGET:{orig_path}->{cur}",
                    },
                )
            cache_plan.append((orig_path, offload_target, "restore"))
        elif os.path.isdir(orig_path) and os.lstat(orig_path).st_uid == uid:
            cache_plan.append((orig_path, offload_target, "skip"))
        else:
            return _finish(
                "STOPPED_PRECHECK_CACHE_STATE",
                2,
                1,
                {"gpus_idle_ok": True, "open_procs_count": 0, "reason": f"CACHE_PATH_INVALID:{orig_path}"},
            )

    data_offload_action = "none"
    if data_offload_src:
        if os.path.lexists(data_offload_src):
            ok_do, do_reason = validate_source_root(data_offload_src, src_prefix, uid)
            if not ok_do:
                return _finish(
                    "STOPPED_PRECHECK_DATA_OFFLOAD",
                    2,
                    1,
                    {"gpus_idle_ok": True, "open_procs_count": 0, "reason": do_reason},
                )
            if os.path.lexists(data_offload_old):
                return _finish(
                    "STOPPED_PRECHECK_DATA_OFFLOAD",
                    2,
                    1,
                    {"gpus_idle_ok": True, "open_procs_count": 0, "reason": f"OLD_OFFLOAD_EXISTS:{data_offload_old}"},
                )
            data_offload_action = "rename"
        elif os.path.isdir(data_offload_old) and not os.path.islink(data_offload_old) and os.lstat(data_offload_old).st_uid == uid:
            data_offload_action = "skip"
        else:
            return _finish(
                "STOPPED_PRECHECK_DATA_OFFLOAD",
                2,
                1,
                {"gpus_idle_ok": True, "open_procs_count": 0, "reason": f"DATA_OFFLOAD_MISSING:{data_offload_src}"},
            )

    # All pre-checks passed -> execute atomic switches
    item_records: List[dict] = []
    items_switched = 0
    items_skipped = 0
    for item, action, old_path in item_plan:
        if action == "switch":
            _rename_shm_dir_to_old(item.src, old_path, src_prefix)
            os.symlink(item.dst, item.src)
            _fsync_dir(os.path.dirname(item.src))
            items_switched += 1
            st_label = "SWITCHED"
        else:
            items_skipped += 1
            st_label = "SKIPPED_ALREADY_SWITCHED"
        print(f"[switch] {item.name}: {st_label} {item.src} -> {item.dst} (old={old_path})", flush=True)
        item_records.append(
            {
                "name": item.name,
                "src": item.src,
                "dst": item.dst,
                "old_path": old_path,
                "status": st_label,
            }
        )

    models_updated = 0
    models_skipped = 0
    models_records: List[dict] = []
    for link_path, old_tgt, new_tgt, action in models_plan:
        if action == "update":
            _atomic_repoint_symlink(link_path, new_tgt)
            models_updated += 1
            st_label = "UPDATED"
        else:
            models_skipped += 1
            st_label = "SKIPPED_ALREADY_UPDATED"
        print(f"[models_link] {link_path}: {st_label} -> {new_tgt}", flush=True)
        models_records.append({"link": link_path, "target": new_tgt, "status": st_label})

    cache_restored = 0
    cache_skipped = 0
    cache_records: List[dict] = []
    for orig_path, offload_target, action in cache_plan:
        if action == "restore":
            _unlink_verified_symlink(orig_path, offload_target)
            os.mkdir(orig_path, 0o700)
            os.chmod(orig_path, 0o700)
            cache_restored += 1
            st_label = "RESTORED_EMPTY_DIR"
        else:
            cache_skipped += 1
            st_label = "SKIPPED_ALREADY_DIR"
        print(f"[cache] {orig_path}: {st_label}", flush=True)
        cache_records.append({"path": orig_path, "status": st_label})

    data_offload_status = "NOT_APPLICABLE"
    if data_offload_action == "rename":
        _rename_shm_dir_to_old(data_offload_src, data_offload_old, src_prefix)
        data_offload_status = "RENAMED_TO_OLD"
        print(f"[data_offload] RENAMED {data_offload_src} -> {data_offload_old}", flush=True)
    elif data_offload_action == "skip":
        data_offload_status = "SKIPPED_ALREADY_OLD"
        print(f"[data_offload] SKIPPED (already {data_offload_old})", flush=True)

    # Pure-CPU post-switch smoke tests via switched /dev/shm/... symlinks
    weight_smoke_results: List[dict] = []
    ckpt_smoke_results: List[dict] = []
    smoke_failures = 0

    for item in items:
        if item.name in weight_set:
            sres = smoke_test_weight_item_cpu(item)
            weight_smoke_results.append(sres)
            print(
                f"[smoke:weight] {item.name}: ok={sres['ok']} model_type={sres['model_type']} "
                f"st_headers={sres['safetensors_headers_ok']}/{sres['safetensors_files']} "
                f"tensors={sres['tensors_total']} tok_files={sres['tokenizer_files_ok']}"
                + (f" reason={sres['reason']}" if not sres["ok"] else ""),
                flush=True,
            )
            if not sres["ok"]:
                smoke_failures += 1
        else:
            sres = smoke_test_checkpoint_item_cpu(item, s1_manifests[item.name])
            ckpt_smoke_results.append(sres)
            print(
                f"[smoke:ckpt] {item.name}: ok={sres['ok']} files={sres['file_count']} "
                f"json={sres['json_ok']} st_headers={sres['safetensors_headers_ok']} "
                f"other={sres['other_readable_ok']}"
                + (f" reason={sres['reason']}" if not sres["ok"] else ""),
                flush=True,
            )
            if not sres["ok"]:
                smoke_failures += 1

    # Verify $BASE/models/ symlinks also resolve cleanly to /data/weights
    models_link_smoke_ok = True
    for link_path, _, new_tgt in models_symlinks:
        if not os.path.islink(link_path) or os.path.realpath(link_path) != os.path.realpath(new_tgt):
            models_link_smoke_ok = False
            smoke_failures += 1
        elif not os.path.isfile(os.path.join(link_path, "config.json")):
            models_link_smoke_ok = False
            smoke_failures += 1

    # Install restore_shm_links.sh into run_dir
    restore_installed, restore_sha = _install_restore_script(run_dir, restore_script_src=restore_script_src)
    print(f"[restore_script] installed={restore_installed} sha256={restore_sha}", flush=True)

    w_ok = sum(1 for r in weight_smoke_results if r["ok"])
    c_ok = sum(1 for r in ckpt_smoke_results if r["ok"])
    status = "STAGE2_SWITCH_AND_SMOKE_OK" if smoke_failures == 0 else "FAILED_POST_SWITCH_SMOKE"
    rc = 0 if smoke_failures == 0 else 2

    return _finish(
        status,
        rc,
        smoke_failures,
        {
            "gpus_idle_ok": True,
            "gpu_check": gpu_info,
            "open_procs_count": 0,
            "items_switched": items_switched,
            "items_skipped": items_skipped,
            "items": item_records,
            "models_links_updated": models_updated,
            "models_links_skipped": models_skipped,
            "models_links": models_records,
            "models_link_smoke_ok": models_link_smoke_ok,
            "cache_dirs_restored": cache_restored,
            "cache_dirs_skipped": cache_skipped,
            "cache_dirs": cache_records,
            "data_offload_status": data_offload_status,
            "smoke_weights_ok": f"{w_ok}/{len(weight_smoke_results)}",
            "smoke_ckpts_ok": f"{c_ok}/{len(ckpt_smoke_results)}",
            "smoke_weights": weight_smoke_results,
            "smoke_ckpts": ckpt_smoke_results,
            "restore_script_installed": restore_installed,
            "restore_script_sha256": restore_sha,
        },
    )


# =============================================================================
# Stage 3: Safe whitelist-only cleanup of the 10 hardcoded .old_* directories
# (NO shutil.rmtree, NO following symlinks, NEVER touches t053_work/t036_a2_merged)
# =============================================================================


def run_free_snapshot() -> str:
    try:
        proc = subprocess.run(["free", "-g"], capture_output=True, text=True, check=False)
        return (proc.stdout or proc.stderr or "").strip()
    except OSError as exc:
        return f"free_error: {exc}"


def _safe_delete_tree_nofollow(
    root_dir: str,
    expected_uid: int,
    allowed_prefix: str,
    allowed_whitelist: Sequence[str],
) -> dict:
    """Safely delete a whitelisted .old_* directory tree bottom-up WITHOUT following any symlink."""
    norm_root = os.path.normpath(root_dir)
    whitelist_set = {os.path.normpath(p) for p in allowed_whitelist}
    if norm_root not in whitelist_set:
        raise ValueError(f"REFUSE_DELETE_NOT_IN_WHITELIST:{norm_root}")
    if not _is_under_prefix(norm_root, allowed_prefix):
        raise ValueError(f"REFUSE_DELETE_OUTSIDE_PREFIX:{norm_root}")
    if not os.path.basename(norm_root).startswith(".old_"):
        raise ValueError(f"REFUSE_DELETE_NON_OLD_NAME:{norm_root}")
    root_lst = os.lstat(norm_root)
    if stat.S_ISLNK(root_lst.st_mode) or not stat.S_ISDIR(root_lst.st_mode):
        raise ValueError(f"REFUSE_DELETE_NOT_REAL_DIR:{norm_root}")
    if root_lst.st_uid != expected_uid:
        raise PermissionError(f"REFUSE_DELETE_UID_MISMATCH:{norm_root}:got={root_lst.st_uid}")

    files_deleted = 0
    symlinks_deleted = 0
    dirs_deleted = 0
    bytes_freed = 0

    def _delete_dir_recursive(cur_dir: str) -> None:
        nonlocal files_deleted, symlinks_deleted, dirs_deleted, bytes_freed
        # Ensure directory is readable/writable/searchable by owner so children can be removed
        cur_lst = os.lstat(cur_dir)
        if stat.S_ISLNK(cur_lst.st_mode) or not stat.S_ISDIR(cur_lst.st_mode):
            raise ValueError(f"UNEXPECTED_NON_DIR:{cur_dir}")
        if cur_lst.st_uid != expected_uid:
            raise PermissionError(f"CHILD_UID_MISMATCH:{cur_dir}")
        if (stat.S_IMODE(cur_lst.st_mode) & 0o700) != 0o700:
            os.chmod(cur_dir, stat.S_IMODE(cur_lst.st_mode) | 0o700)

        entries = list(os.scandir(cur_dir))
        for entry in entries:
            elst = os.lstat(entry.path)
            if elst.st_uid != expected_uid:
                raise PermissionError(f"ENTRY_UID_MISMATCH:{entry.path}:got={elst.st_uid}")
            if stat.S_ISLNK(elst.st_mode):
                # Unlink ONLY the symlink itself; NEVER follow or touch target
                os.unlink(entry.path)
                symlinks_deleted += 1
            elif stat.S_ISDIR(elst.st_mode):
                _delete_dir_recursive(entry.path)
            else:
                bytes_freed += int(elst.st_size)
                os.unlink(entry.path)
                files_deleted += 1
        os.rmdir(cur_dir)
        dirs_deleted += 1

    _delete_dir_recursive(norm_root)
    return {
        "files_deleted": files_deleted,
        "symlinks_deleted": symlinks_deleted,
        "dirs_deleted": dirs_deleted,
        "bytes_freed": bytes_freed,
    }


def _check_all_entries_owned_nofollow(root_dir: str, expected_uid: int) -> Tuple[bool, str]:
    """Pre-verify every entry inside a .old_* dir is owned by expected_uid without following symlinks."""
    try:
        stack = [root_dir]
        while stack:
            cur = stack.pop()
            clst = os.lstat(cur)
            if clst.st_uid != expected_uid:
                return False, f"CHILD_UID_MISMATCH:{cur}:got={clst.st_uid}"
            if stat.S_ISLNK(clst.st_mode) or not stat.S_ISDIR(clst.st_mode):
                continue
            for entry in os.scandir(cur):
                elst = os.lstat(entry.path)
                if elst.st_uid != expected_uid:
                    return False, f"ENTRY_UID_MISMATCH:{entry.path}:got={elst.st_uid}"
                if stat.S_ISDIR(elst.st_mode) and not stat.S_ISLNK(elst.st_mode):
                    stack.append(entry.path)
        return True, "OK"
    except OSError as exc:
        return False, f"SCAN_ERROR:{root_dir}:{exc}"


def run_cleanup(
    items: Sequence[MigrationItem] = MIGRATION_ITEMS,
    cleanup_whitelist: Sequence[str] = CLEANUP_OLD_TARGETS,
    cache_pairs: Sequence[Tuple[str, str]] = CACHE_OFFLOAD_PAIRS,
    data_offload_old: str = DATA_OFFLOAD_OLD,
    protected_paths: Sequence[str] = PROTECTED_UNTOUCHED_PATHS,
    run_dir: str = DEFAULT_RUN_DIR,
    src_prefix: str = DEFAULT_SRC_PREFIX,
    data_mount: str = DEFAULT_DATA_MOUNT,
    shm_mount: str = DEFAULT_SHM_MOUNT,
    expected_uid: Optional[int] = None,
    proc_root: str = "/proc",
    extra_targets: Sequence[str] = (),
) -> Tuple[int, dict]:
    """Execute T-055 Stage 3: strict all-or-nothing pre-check, then delete ONLY the 10 .old_* dirs."""
    os.umask(0o077)
    _ensure_dir(run_dir, 0o700)
    uid = os.getuid() if expected_uid is None else expected_uid
    t_start = time.monotonic()

    df_before = run_df_snapshot([shm_mount, data_mount])
    free_before = run_free_snapshot()
    print("=== Stage 3 df BEFORE ===", flush=True)
    if df_before:
        print(df_before, flush=True)
    print("=== Stage 3 free -g BEFORE ===", flush=True)
    if free_before:
        print(free_before, flush=True)

    protected_before = _snapshot_protected_paths(protected_paths)
    summary_path = os.path.join(run_dir, "stage3_cleanup_summary.json")

    def _finish(status: str, rc: int, failures: int, extra: dict) -> Tuple[int, dict]:
        df_after = run_df_snapshot([shm_mount, data_mount])
        free_after = run_free_snapshot()
        print("=== Stage 3 df AFTER ===", flush=True)
        if df_after:
            print(df_after, flush=True)
        print("=== Stage 3 free -g AFTER ===", flush=True)
        if free_after:
            print(free_after, flush=True)

        protected_after = _snapshot_protected_paths(protected_paths)
        protected_ok = protected_before == protected_after
        if not protected_ok and rc == 0:
            status = "FAILED_PROTECTED_PATH_CHANGED"
            rc = 2
            failures += 1

        payload = {
            "status": status,
            "rc": rc,
            "calls": 0,
            "failures": failures,
            "elapsed_seconds": round(time.monotonic() - t_start, 2),
            "df_before": df_before,
            "df_after": df_after,
            "free_before": free_before,
            "free_after": free_after,
            "protected_untouched_ok": protected_ok,
            "protected_before": protected_before,
            "protected_after": protected_after,
            "summary_json": summary_path,
        }
        payload.update(extra)
        _write_json_0600(summary_path, payload)

        print("---- stage3_receipt ----", flush=True)
        print(f"status: {payload['status']}", flush=True)
        print(f"rc: {payload['rc']}", flush=True)
        print(f"calls: {payload['calls']}", flush=True)
        print(f"failures: {payload['failures']}", flush=True)
        print(f"open_procs_count: {payload.get('open_procs_count', -1)}", flush=True)
        print(f"targets_total: {payload.get('targets_total', 0)}", flush=True)
        print(f"targets_deleted: {payload.get('targets_deleted', 0)}", flush=True)
        print(f"targets_skipped_gone: {payload.get('targets_skipped_gone', 0)}", flush=True)
        print(f"files_deleted: {payload.get('files_deleted', 0)}", flush=True)
        print(f"symlinks_deleted: {payload.get('symlinks_deleted', 0)}", flush=True)
        print(f"dirs_deleted: {payload.get('dirs_deleted', 0)}", flush=True)
        print(f"bytes_freed: {payload.get('bytes_freed', 0)}", flush=True)
        print(f"gib_freed: {_gib(int(payload.get('bytes_freed', 0)))}", flush=True)
        print(f"protected_untouched_ok: {payload['protected_untouched_ok']}", flush=True)
        print(f"elapsed_seconds: {payload['elapsed_seconds']}", flush=True)
        print(f"summary_json: {summary_path}", flush=True)
        return rc, payload

    whitelist_set = {os.path.normpath(p) for p in cleanup_whitelist}

    # Pre-check 0: Refuse any extra/non-whitelisted targets immediately
    for cand in extra_targets:
        if os.path.normpath(cand) not in whitelist_set:
            print(f"[precheck] FAIL non-whitelisted target rejected: {cand}", flush=True)
            return _finish(
                "STOPPED_NOT_IN_WHITELIST",
                2,
                1,
                {"reason": f"NOT_IN_WHITELIST:{cand}", "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
            )

    # Pre-check 1: Stage 1 verified manifests & /data persistent destinations exist
    s1_ok, s1_reason, _ = _verify_stage1_completed(items, run_dir, uid)
    if not s1_ok:
        print(f"[precheck] FAIL Stage 1 check: {s1_reason}", flush=True)
        return _finish(
            "STOPPED_STAGE1_NOT_VERIFIED",
            2,
            1,
            {"reason": s1_reason, "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
        )

    # Pre-check 2: Validate all 9 migrated items (symlink -> /data + .old_<X> state & whitelist)
    plan: List[Tuple[str, str, str]] = []  # (label, old_path, action: delete|skip_gone)
    for item in items:
        old_path = os.path.normpath(_old_path_for_shm_item(item.src))
        if old_path not in whitelist_set:
            return _finish(
                "STOPPED_NOT_IN_WHITELIST",
                2,
                1,
                {"reason": f"ITEM_OLD_NOT_IN_WHITELIST:{old_path}", "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
            )
        if not os.path.islink(item.src):
            return _finish(
                "STOPPED_SYMLINK_MISMATCH",
                2,
                1,
                {"reason": f"ACTIVE_PATH_NOT_SYMLINK:{item.src}", "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
            )
        link_lst = os.lstat(item.src)
        if link_lst.st_uid != uid:
            return _finish(
                "STOPPED_SYMLINK_MISMATCH",
                2,
                1,
                {"reason": f"ACTIVE_SYMLINK_UID:{item.src}", "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
            )
        actual_link = os.readlink(item.src).rstrip("/")
        if actual_link != item.dst.rstrip("/") or os.path.realpath(item.src) != os.path.realpath(item.dst):
            return _finish(
                "STOPPED_SYMLINK_MISMATCH",
                2,
                1,
                {
                    "reason": f"ACTIVE_SYMLINK_TARGET_MISMATCH:{item.src}->{actual_link},expected={item.dst}",
                    "open_procs_count": -1,
                    "targets_total": len(cleanup_whitelist),
                },
            )
        if not os.path.lexists(old_path):
            plan.append((f".old_{item.name}", old_path, "skip_gone"))
            continue
        ok_old, old_reason = validate_source_root(old_path, src_prefix, uid)
        if not ok_old:
            return _finish(
                "STOPPED_OLD_TARGET_INVALID",
                2,
                1,
                {"reason": old_reason, "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
            )
        own_ok, own_reason = _check_all_entries_owned_nofollow(old_path, uid)
        if not own_ok:
            return _finish(
                "STOPPED_OLD_TARGET_INVALID",
                2,
                1,
                {"reason": own_reason, "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
            )
        plan.append((f".old_{item.name}", old_path, "delete"))

    # Pre-check 3: Validate 6 T-043 cache paths are real /data dirs & .old_data_offload state
    for orig_path, _ in cache_pairs:
        if os.path.islink(orig_path) or not os.path.isdir(orig_path):
            return _finish(
                "STOPPED_CACHE_NOT_RESTORED",
                2,
                1,
                {"reason": f"CACHE_NOT_REAL_DIR:{orig_path}", "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
            )
        if os.lstat(orig_path).st_uid != uid:
            return _finish(
                "STOPPED_CACHE_NOT_RESTORED",
                2,
                1,
                {"reason": f"CACHE_UID_MISMATCH:{orig_path}", "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
            )

    if data_offload_old:
        norm_off_old = os.path.normpath(data_offload_old)
        if norm_off_old not in whitelist_set:
            return _finish(
                "STOPPED_NOT_IN_WHITELIST",
                2,
                1,
                {"reason": f"OFFLOAD_OLD_NOT_IN_WHITELIST:{norm_off_old}", "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
            )
        if not os.path.lexists(norm_off_old):
            plan.append((".old_data_offload", norm_off_old, "skip_gone"))
        else:
            ok_do, do_reason = validate_source_root(norm_off_old, src_prefix, uid)
            if not ok_do:
                return _finish(
                    "STOPPED_OLD_TARGET_INVALID",
                    2,
                    1,
                    {"reason": do_reason, "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
                )
            own_ok, own_reason = _check_all_entries_owned_nofollow(norm_off_old, uid)
            if not own_ok:
                return _finish(
                    "STOPPED_OLD_TARGET_INVALID",
                    2,
                    1,
                    {"reason": own_reason, "open_procs_count": -1, "targets_total": len(cleanup_whitelist)},
                )
            plan.append((".old_data_offload", norm_off_old, "delete"))

    # Pre-check 4: /proc/*/maps & /proc/*/fd open-file check on ALL planned .old_* targets
    watched_old = [p for _, p, _ in plan]
    open_hits = scan_proc_open_paths(watched_old, expected_uid=uid, proc_root=proc_root)
    if open_hits:
        print(f"[precheck] FAIL open processes holding .old_* detected: count={len(open_hits)}", flush=True)
        return _finish(
            "STOPPED_OPEN_PROCESSES",
            2,
            1,
            {
                "open_procs_count": len(open_hits),
                "open_procs": open_hits,
                "targets_total": len(plan),
            },
        )
    print(f"[precheck] ALL Stage 3 checks OK (plan={len(plan)} targets, open_procs=0)", flush=True)

    # Execute safe bottom-up no-follow deletion on each planned target
    records: List[dict] = []
    targets_deleted = 0
    targets_skipped_gone = 0
    total_files_del = 0
    total_syms_del = 0
    total_dirs_del = 0
    total_bytes_freed = 0

    for label, old_path, action in plan:
        t0 = time.monotonic()
        if action == "skip_gone":
            targets_skipped_gone += 1
            rec = {
                "label": label,
                "path": old_path,
                "status": "SKIPPED_ALREADY_DELETED",
                "files_deleted": 0,
                "symlinks_deleted": 0,
                "dirs_deleted": 0,
                "bytes_freed": 0,
                "elapsed_seconds": 0.0,
            }
            print(f"[cleanup] {label}: SKIPPED_ALREADY_DELETED ({old_path})", flush=True)
            records.append(rec)
            continue

        stats = _safe_delete_tree_nofollow(
            root_dir=old_path,
            expected_uid=uid,
            allowed_prefix=src_prefix,
            allowed_whitelist=cleanup_whitelist,
        )
        targets_deleted += 1
        total_files_del += stats["files_deleted"]
        total_syms_del += stats["symlinks_deleted"]
        total_dirs_del += stats["dirs_deleted"]
        total_bytes_freed += stats["bytes_freed"]
        el = round(time.monotonic() - t0, 2)
        rec = {
            "label": label,
            "path": old_path,
            "status": "DELETED",
            "files_deleted": stats["files_deleted"],
            "symlinks_deleted": stats["symlinks_deleted"],
            "dirs_deleted": stats["dirs_deleted"],
            "bytes_freed": stats["bytes_freed"],
            "elapsed_seconds": el,
        }
        print(
            f"[cleanup] {label}: DELETED files={stats['files_deleted']} "
            f"symlinks={stats['symlinks_deleted']} dirs={stats['dirs_deleted']} "
            f"bytes={stats['bytes_freed']} ({_gib(stats['bytes_freed'])}GiB) elapsed={el}s",
            flush=True,
        )
        records.append(rec)

    return _finish(
        "STAGE3_CLEANUP_OK",
        0,
        0,
        {
            "open_procs_count": 0,
            "targets_total": len(plan),
            "targets_deleted": targets_deleted,
            "targets_skipped_gone": targets_skipped_gone,
            "files_deleted": total_files_del,
            "symlinks_deleted": total_syms_del,
            "dirs_deleted": total_dirs_del,
            "bytes_freed": total_bytes_freed,
            "targets": records,
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shm_migrate.py",
        description="T-055 Stages 1-3: copy/verify (`copy`), atomic switch + smoke (`switch`), whitelist cleanup (`cleanup`).",
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_copy = sub.add_parser(
        "copy",
        help="Stage 1: copy hardcoded items to /data with SHA-256 verification (no delete/switch).",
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

    p_switch = sub.add_parser(
        "switch",
        help="Stage 2: atomic symlink switch + CPU smoke + install restore_shm_links.sh (never deletes .old_*).",
        allow_abbrev=False,
    )
    p_switch.add_argument(
        "--run-dir",
        default=DEFAULT_RUN_DIR,
        help=f"Stage 1/2 run directory containing stage1_summary.json and manifests/ (default: {DEFAULT_RUN_DIR}).",
    )

    p_cleanup = sub.add_parser(
        "cleanup",
        help="Stage 3: strictly verify and safely delete ONLY the 10 hardcoded .old_* directories.",
        allow_abbrev=False,
    )
    p_cleanup.add_argument(
        "--run-dir",
        default=DEFAULT_RUN_DIR,
        help=f"Run directory containing stage1_summary.json and manifests/ (default: {DEFAULT_RUN_DIR}).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "copy":
        rc, _ = run_copy(run_dir=args.run_dir, workers=args.workers)
        return rc
    if args.command == "switch":
        rc, _ = run_switch(run_dir=args.run_dir)
        return rc
    if args.command == "cleanup":
        rc, _ = run_cleanup(run_dir=args.run_dir)
        return rc
    raise SystemExit(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
