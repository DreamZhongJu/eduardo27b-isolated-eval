#!/usr/bin/env python3
"""Read-only Pro 5000 disk inventory script for T-043 (Stage 1).

Strictly read-only:
- Uses only Python standard library.
- Never opens or reads the contents of any scanned file.
- Contains zero file/directory deletion calls.
- Filters strictly to entries owned by the current user (uid).
- Does not follow symlinks when computing sizes (reports symlink target only).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
import pwd
import re
import stat
import subprocess
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Task status table from 组织/看板.md (12-04).
CLOSED_TASKS: Set[str] = {
    "T-017",
    "T-018",
    "T-019",
    "T-020",
    "T-021",
    "T-022",
    "T-023",
    "T-024",
    "T-025",
    "T-026",
    "T-031",
    "T-032",
    "T-033",
    "T-035",
    "T-038",
    "T-039",
    "T-040",
}

TASK_STATUS_MAP: Dict[str, str] = {
    **{t: "已结项" for t in CLOSED_TASKS},
    "T-034": "暂缓",
    "T-036": "搁置",
    "T-037": "搁置",
    "T-041": "搁置",
    "T-042": "进行中",
    "T-043": "进行中（本卡）",
}

# Hardlist #1: model weight identifiers (case-insensitive normalized).
HARDLIST_MODELS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Qwen3.6-27B", ("qwen3.6-27b", "qwen3_6_27b", "qwen3.6_27b")),
    ("Llama-3.1-8B-Instruct", ("llama-3.1-8b-instruct", "llama3.1-8b-instruct", "llama-3_1-8b-instruct")),
    ("Qwen3.5-4B", ("qwen3.5-4b", "qwen3_5_4b", "qwen3.5_4b")),
    ("Eduardo-27B", ("eduardo-27b", "eduardo27b", "eduardo_27b", "eduardorl-27b")),
)

# Hardlist #4: protected datasets & reference solutions.
HARDLIST_DATA_NAMES: Tuple[str, ...] = (
    "train.parquet",
    "val.parquet",
    "official_5d7529f0",
    "author_prepared",
    "author494_eval",
    "t021_bundle",
    "ref_solutions.jsonl",
)

# Hardlist #5: records, transcripts, summaries, logs.
RECORD_DIR_NAMES: Set[str] = {
    "transcripts",
    "eduardo_conversations",
    "conversations",
    "logs",
    "records",
    "selfsolve",
}
RECORD_FILE_EXTS: Tuple[str, ...] = (".jsonl", ".json", ".log", ".csv", ".tsv")

# Cache names eligible for "建议删" (or model-cache check).
REBUILDABLE_CACHE_NAMES: Set[str] = {
    "vllm",
    "torch",
    "torch_extensions",
    "triton",
    ".triton",
    "pip",
    "uv",
    "__pycache__",
    "flashinfer",
    "inductor",
}

# Directories whose children we expand to reach global_step_* / exports / models--* level.
CONTAINER_DIR_NAMES: Set[str] = {
    "runs",
    "checkpoints",
    "checkpoint",
    "models",
    "data",
    "datasets",
    "cache",
    "hf",
    "hub",
    "kits",
    "tmp",
    "archive",
    "archives",
}

INTERMEDIATE_CKPT_PREFIXES: Tuple[str, ...] = (
    "global_step_",
    "step_",
    "checkpoint-",
    "ckpt_",
)
INTERMEDIATE_CKPT_NAMES: Set[str] = {
    "actor",
    "critic",
    "optim",
    "optimizer",
    "optimizers",
    "fsdp",
    "sharded_state",
}


@dataclass
class InventoryEntry:
    path: str
    rel_path: str
    root_label: str
    root_kind: str
    depth: int
    kind: str  # "dir" | "file" | "symlink"
    size_bytes: int
    apparent_bytes: int
    size_human: str
    mtime_iso: str
    mtime_epoch: float
    owner: str
    is_symlink: bool
    symlink_target: Optional[str]
    category: str  # "留" | "建议删" | "要用户定"
    task_id: str
    task_status: str
    reason: str
    recoverable: str
    timed_out: bool = False
    is_leaf: bool = True
    hardlist_tag: Optional[str] = None
    canonical_model: Optional[str] = None


def format_bytes(num_bytes: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    val = float(max(0, num_bytes))
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def format_mtime(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def get_owner_name(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def _norm(text: str) -> str:
    return text.lower()


def match_hardlist_model(name_or_path: str) -> Optional[str]:
    normed = _norm(name_or_path)
    # Normalize HF cache naming "models--org--Name" to check model tokens cleanly.
    for canonical, aliases in HARDLIST_MODELS:
        for alias in aliases:
            if alias in normed:
                return canonical
    return None


def infer_task_id(path: str) -> str:
    normed = _norm(path)
    # Explicit T-xxx or t0xx pattern (e.g. t017, t-017, T042).
    matches = re.findall(r"(?:^|[^a-z0-9])t[-_]?0*(\d{2,3})(?:[^a-z0-9]|$)", normed)
    if matches:
        # Take the most specific (last) match in path.
        num = int(matches[-1])
        return f"T-{num:03d}"

    # Known project naming aliases (check routea2 before routea).
    alias_rules: Tuple[Tuple[str, str], ...] = (
        ("stage3_formal_20261121_144311", "T-017"),
        ("routea2", "T-035"),
        ("route_a2", "T-035"),
        ("a2_train", "T-035"),
        ("a2_eval", "T-040"),
        ("a2spec", "T-036"),
        ("raspec", "T-036"),
        ("routeer", "T-036"),
        ("route_a_eval", "T-033"),
        ("routea_eval", "T-033"),
        ("routea_reward", "T-024"),
        ("routea_data", "T-023"),
        ("routea", "T-026"),
        ("route_a", "T-026"),
        ("routec_data", "T-031"),
        ("routec_train", "T-034"),
        ("routee", "T-032"),
        ("routef", "T-037"),
        ("headroom", "T-038"),
        ("speedup", "T-039"),
        ("schema_grounded", "T-042"),
        ("a_group_train", "T-017"),
        ("agroup_train", "T-017"),
    )
    for token, task_id in alias_rules:
        if token in normed:
            return task_id
    return "未知"


def get_task_status(task_id: str) -> str:
    return TASK_STATUS_MAP.get(task_id, "未知")


def _path_parts_lower(path: str) -> List[str]:
    return [p.lower() for p in path.replace("\\", "/").split("/") if p]


def is_inside_cache(rel_path: str, root_kind: str = "") -> bool:
    if root_kind == "cache":
        return True
    parts = _path_parts_lower(rel_path)
    return any(p in {".cache", "cache", ".triton"} or p.endswith("_cache") for p in parts)


def is_inside_shm(path: str, shm_root: str) -> bool:
    norm_p = os.path.normpath(path)
    norm_s = os.path.normpath(shm_root)
    return norm_p == norm_s or norm_p.startswith(norm_s + os.sep)


def measure_subtree(
    target_path: str,
    current_uid: int,
    timeout_sec: float = 30.0,
) -> Tuple[int, int, bool]:
    """Measure allocated and apparent bytes under target_path without following symlinks.

    Skips any entry whose st_uid != current_uid.
    Deduplicates hardlinks by (st_dev, st_ino) when st_nlink > 1.
    Never opens any file.
    """
    try:
        root_st = os.lstat(target_path)
    except OSError:
        return 0, 0, False

    if root_st.st_uid != current_uid:
        return 0, 0, False

    if stat.S_ISLNK(root_st.st_mode):
        return 0, 0, False

    if not stat.S_ISDIR(root_st.st_mode):
        blocks = getattr(root_st, "st_blocks", None)
        alloc = blocks * 512 if blocks is not None else root_st.st_size
        return alloc, root_st.st_size, False

    deadline = time.monotonic() + max(0.1, timeout_sec)
    total_alloc = 0
    total_apparent = 0
    seen_inodes: Set[Tuple[int, int]] = set()
    stack: List[str] = [target_path]
    timed_out = False

    while stack:
        if time.monotonic() >= deadline:
            timed_out = True
            break
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if time.monotonic() >= deadline:
                        timed_out = True
                        break
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if st.st_uid != current_uid:
                        continue
                    if stat.S_ISLNK(st.st_mode):
                        continue
                    if stat.S_ISDIR(st.st_mode):
                        stack.append(entry.path)
                        continue
                    if st.st_nlink > 1:
                        key = (st.st_dev, st.st_ino)
                        if key in seen_inodes:
                            continue
                        seen_inodes.add(key)
                    blocks = getattr(st, "st_blocks", None)
                    alloc = blocks * 512 if blocks is not None else st.st_size
                    total_alloc += alloc
                    total_apparent += st.st_size
        except OSError:
            continue
        if timed_out:
            break

    return total_alloc, total_apparent, timed_out


def check_hardlist(
    path: str,
    is_symlink: bool,
    symlink_target: Optional[str],
    shm_root: str,
    own_run_dir: Optional[str] = None,
    rel_path: Optional[str] = None,
    root_kind: str = "",
) -> Optional[Tuple[str, str]]:
    """Return (hardlist_tag, reason) if path is protected by T-043 hardlist, else None."""
    base = os.path.basename(path)
    base_l = base.lower()
    norm_p = os.path.normpath(path)
    rel_p = norm_p if rel_path is None else rel_path
    parts_l = _path_parts_lower(rel_p)
    path_l = rel_p.lower()
    in_cache = is_inside_cache(rel_p, root_kind)

    if own_run_dir and norm_p == os.path.normpath(own_run_dir):
        return ("own_run_dir", "硬名单/本卡边界：T-043 本卡新建运行目录")

    # Symlink pointing to t026_archive (#3).
    if is_symlink and symlink_target and "t026_archive" in symlink_target.lower():
        return ("hardlist_3_t026_symlink", f"硬名单 #3：指向 t026_archive 的软链（-> {symlink_target}）")

    # #3: t026_archive itself.
    if "t026_archive" in parts_l or base_l == "t026_archive":
        return ("hardlist_3_t026_archive", "硬名单 #3：T-026 第 100 步 fp32 检查点（t026_archive）")

    # #6: Whole directories for T-038, T-042, and T-017 (stage3_formal_20261121_144311).
    task_id = infer_task_id(rel_p)
    if "stage3_formal_20261121_144311" in parts_l or base_l == "stage3_formal_20261121_144311":
        return ("hardlist_6_t017", "硬名单（12-04 增补）：复现-A（T-017）运行目录与 exports/step_100")
    if task_id == "T-038" and not in_cache:
        return ("hardlist_6_t038", "硬名单 #6：T-038 运行目录整目录保留")
    if task_id == "T-042" and not in_cache:
        return ("hardlist_6_t042", "硬名单 #6：T-042 运行目录整目录保留（PA-4 要用）")

    # Active environment pro5000-fast (12-04 hardlist addition).
    if "envs" in parts_l and base_l == "pro5000-fast":
        return ("hardlist_env_pro5000_fast", "硬名单（12-04 增补）：在用环境 envs/pro5000-fast")

    # #4: Data & reference solutions (including all subdirs under $BASE/data/).
    if root_kind == "base" and len(parts_l) >= 2 and parts_l[0] == "data":
        return ("hardlist_4_data", f"硬名单 #4（12-04 增补）：$BASE/data 下受保护数据目录（{base}）")
    for data_tok in HARDLIST_DATA_NAMES:
        if base_l == data_tok or data_tok in parts_l:
            return ("hardlist_4_data", f"硬名单 #4：受保护数据/参考解（{data_tok}）")
    if (
        "t042_smoke_run2" in path_l
        or ("selfsolve" in parts_l and base_l == "ref_solutions.jsonl")
    ):
        return ("hardlist_4_ref_solutions", "硬名单 #4：T-042 参考解（ref_solutions.jsonl）")

    # #2: Exports (T-017, T-026, T-035).
    if task_id in {"T-017", "T-026", "T-035"} and ("exports" in parts_l or "5d7f39b4" in path_l):
        return ("hardlist_2_exports", f"硬名单 #2：{task_id} 导出产物（exports）")

    # #3: T-035 /dev/shm steps 30, 35, 100.
    if is_inside_shm(path, shm_root) and task_id == "T-035":
        if any(s in parts_l for s in ("global_step_30", "global_step_35", "global_step_100")):
            return ("hardlist_3_t035_shm", "硬名单 #3：T-035 在 /dev/shm 的第 30/35/100 步检查点")

    # #3: T-036 artifacts (RA-1 three-rank LoRA, full-rank ΔW_RA).
    if task_id == "T-036" and not in_cache:
        if any(tok in path_l for tok in ("lora", "delta_w", "deltaw", "ra_1", "ra-1", "ra1", "adapter", "exports", "artifacts", "outputs", "weights")):
            return ("hardlist_3_t036", "硬名单 #3：T-036 产物（搁置中，照旧保护）")

    # #1: Model weights (non-cache).
    if not in_cache:
        model_name = match_hardlist_model(base)
        if model_name is not None and not is_symlink:
            return ("hardlist_1_model", f"硬名单 #1：模型权重 {model_name}")

    # #5: Records, transcripts, logs, summary JSONs.
    if base_l in RECORD_DIR_NAMES or any(base_l.endswith(ext) for ext in RECORD_FILE_EXTS):
        if not base_l.endswith(".tmp"):
            return ("hardlist_5_record", "硬名单 #5：运行目录对话存档/逐条记录/汇总 JSON/日志")

    return None


def is_intermediate_ckpt_name(name: str) -> bool:
    nl = name.lower()
    return nl.startswith(INTERMEDIATE_CKPT_PREFIXES) or nl in INTERMEDIATE_CKPT_NAMES


def should_expand_dir(
    path: str,
    rel_path: str,
    depth_in_root: int,
    root_kind: str,
    size_bytes: int,
    hardlist_hit: Optional[Tuple[str, str]],
    expand_threshold_bytes: int,
) -> bool:
    """Decide whether to expand a directory into its children for finer classification."""
    if depth_in_root >= 4:
        return False

    base_l = os.path.basename(path).lower()

    # Never split atomic hardlist directories (#1 models, #2 exports, #3 t026_archive/t035 steps/t036 artifacts, #4 data, #5 record dirs, #6 t038/t042).
    if hardlist_hit is not None:
        tag = hardlist_hit[0]
        if tag in {
            "own_run_dir",
            "hardlist_1_model",
            "hardlist_2_exports",
            "hardlist_3_t026_archive",
            "hardlist_3_t035_shm",
            "hardlist_3_t036",
            "hardlist_4_data",
            "hardlist_4_ref_solutions",
            "hardlist_5_record",
            "hardlist_6_t017",
            "hardlist_6_t038",
            "hardlist_6_t042",
            "hardlist_env_pro5000_fast",
        }:
            return False

    # Do not expand inside envs/*, source/*, global_step_* / step_* / models--* directories.
    parts_l = _path_parts_lower(rel_path)
    if depth_in_root >= 2 and any(p in {"envs", "source"} for p in parts_l[:-1]):
        return False
    if is_intermediate_ckpt_name(base_l) or base_l.startswith("models--"):
        return False

    # Always expand top-level/container directories up to depth 2.
    if depth_in_root < 2:
        if base_l in REBUILDABLE_CACHE_NAMES:
            return False
        return True

    # At depth 2 or 3: expand containers (checkpoints, hub) or large closed-task / shm / cache dirs.
    if base_l in CONTAINER_DIR_NAMES:
        return True

    task_id = infer_task_id(rel_path)
    if size_bytes >= expand_threshold_bytes and (
        task_id in CLOSED_TASKS
        or task_id in {"T-035", "T-036"}
        or root_kind in {"shm", "cache"}
    ):
        return True

    return False


def classify_leaf(
    path: str,
    rel_path: str,
    kind: str,
    size_bytes: int,
    mtime_epoch: float,
    is_symlink: bool,
    symlink_target: Optional[str],
    shm_root: str,
    non_cache_models_present: Set[str],
    now_epoch: float,
    own_run_dir: Optional[str] = None,
    root_kind: str = "",
) -> Tuple[str, str, str, str, str, str]:
    """Return (category, task_id, task_status, reason, recoverable, hardlist_tag)."""
    task_id = infer_task_id(rel_path)
    task_status = get_task_status(task_id)
    base_l = os.path.basename(path).lower()
    parts_l = _path_parts_lower(rel_path)

    # 1. Check hardlist first (always protected).
    hl = check_hardlist(
        path,
        is_symlink,
        symlink_target,
        shm_root,
        own_run_dir=own_run_dir,
        rel_path=rel_path,
        root_kind=root_kind,
    )
    if hl is not None:
        tag, reason = hl
        return ("留", task_id, task_status, reason, "受保护，不删", tag)

    # 2. Symlinks not on hardlist -> uncertain, let user decide.
    if is_symlink:
        return (
            "要用户定",
            task_id,
            task_status,
            f"软链（-> {symlink_target or '?'}），按规矩不跟进去算大小，请用户确认",
            "视软链目标而定",
            "",
        )

    # 3. Caches.
    if is_inside_cache(rel_path, root_kind):
        # HF hub model cache.
        model_name = match_hardlist_model(base_l)
        if model_name is not None:
            if model_name in non_cache_models_present:
                return (
                    "建议删",
                    task_id,
                    task_status,
                    f"与硬名单权重 {model_name} 重复的下载缓存（本地已有非缓存副本）",
                    "可从镜像重新下载",
                    "",
                )
            return (
                "要用户定",
                task_id,
                task_status,
                f"硬名单模型 {model_name} 的缓存，未在其他目录检测到非缓存副本，请用户确认",
                "可从镜像重新下载",
                "",
            )
        if base_l in REBUILDABLE_CACHE_NAMES or any(c in parts_l for c in ("vllm", "torch", "triton", ".triton", "pip", "uv", "__pycache__")) or ".triton" in path.lower():
            return (
                "建议删",
                task_id,
                task_status,
                f"可重建工具缓存（{os.path.basename(path)}）",
                "可重新下载或编译生成",
                "",
            )
        return (
            "要用户定",
            task_id,
            task_status,
            "缓存目录下其他内容（非硬名单重复且未确认为纯编译/pip缓存），请用户确认",
            "视具体缓存内容而定",
            "",
        )

    # 4. __pycache__ anywhere.
    if base_l == "__pycache__":
        return ("建议删", task_id, task_status, "Python 字节码缓存 __pycache__", "可自动重新生成", "")

    # 5. Temp files.
    if "tmp" in parts_l or base_l.endswith(".tmp"):
        age_hours = (now_epoch - mtime_epoch) / 3600.0
        if age_hours >= 24.0:
            return (
                "建议删",
                task_id,
                task_status,
                f"临时文件/目录（距今约 {age_hours:.1f} 小时未修改）",
                "临时产物，可重新生成",
                "",
            )
        return (
            "要用户定",
            task_id,
            task_status,
            f"近期修改的临时文件/目录（约 {age_hours:.1f} 小时前，可能与在跑任务有关）",
            "临时产物",
            "",
        )

    # 6. Old unpacked kit dirs or archives for closed tasks.
    if ("kits" in parts_l or "kit" in base_l) and task_id in CLOSED_TASKS:
        return (
            "建议删",
            task_id,
            task_status,
            f"已结项任务 {task_id} 解压出来的旧 kit 包目录/压缩包",
            "可从 GitHub 仓库重新下载解压",
            "",
        )

    # 7. Intermediate checkpoints / optimizer / shard files of CLOSED tasks.
    if task_id in CLOSED_TASKS:
        if is_intermediate_ckpt_name(base_l) or base_l.endswith((".pt", ".pth", ".safetensors")):
            return (
                "建议删",
                task_id,
                task_status,
                f"已结项任务 {task_id} 的非导出中间检查点/优化器分片（不在硬名单内）",
                "不可直接恢复（对应任务已结项且最终导出/保护检查点已留存）",
                "",
            )

    # 8. Everything else -> 要用户定 (never guess into 建议删).
    return (
        "要用户定",
        task_id,
        task_status,
        "不在硬名单且不属于明确可删缓存/已结项中间检查点，交用户定夺",
        "未核实",
        "",
    )


def run_df_h(paths: Sequence[str]) -> str:
    existing = [p for p in paths if os.path.exists(p)]
    if not existing:
        existing = ["/"]
    try:
        proc = subprocess.run(
            ["df", "-h", *existing],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = proc.stdout.strip()
        if proc.stderr.strip():
            out = (out + "\n" + proc.stderr.strip()).strip()
        return out
    except Exception as exc:
        return f"df -h failed: {exc}"


def _make_entry(
    path: str,
    rel_path: str,
    root_label: str,
    root_kind: str,
    depth: int,
    st: os.stat_result,
    size_bytes: int,
    apparent_bytes: int,
    symlink_target: Optional[str],
    timed_out: bool,
    is_leaf: bool,
) -> InventoryEntry:
    is_sym = stat.S_ISLNK(st.st_mode)
    kind = "symlink" if is_sym else ("dir" if stat.S_ISDIR(st.st_mode) else "file")
    tid = infer_task_id(rel_path)
    return InventoryEntry(
        path=path,
        rel_path=rel_path,
        root_label=root_label,
        root_kind=root_kind,
        depth=depth,
        kind=kind,
        size_bytes=size_bytes,
        apparent_bytes=apparent_bytes,
        size_human=format_bytes(size_bytes),
        mtime_iso=format_mtime(st.st_mtime),
        mtime_epoch=st.st_mtime,
        owner=get_owner_name(st.st_uid),
        is_symlink=is_sym,
        symlink_target=symlink_target,
        category="要用户定",
        task_id=tid,
        task_status=get_task_status(tid),
        reason="",
        recoverable="",
        timed_out=timed_out,
        is_leaf=is_leaf,
    )


def scan_inventory(
    bzhang_root: str,
    base_dir: str,
    shm_root: str,
    cache_roots: Sequence[str],
    current_uid: Optional[int] = None,
    timeout_per_dir: float = 30.0,
    expand_threshold_bytes: int = 100 * 1024 * 1024,
    own_run_dir: Optional[str] = None,
    now_epoch: Optional[float] = None,
) -> Dict[str, object]:
    """Scan Pro 5000 scoped directories read-only and classify into 留 / 建议删 / 要用户定."""
    uid = os.getuid() if current_uid is None else current_uid
    owner_user = get_owner_name(uid)
    now_ts = time.time() if now_epoch is None else now_epoch

    overview_entries: List[InventoryEntry] = []
    leaf_entries: List[InventoryEntry] = []
    skipped_roots: List[Dict[str, str]] = []

    norm_base = os.path.normpath(base_dir)
    norm_bzhang = os.path.normpath(bzhang_root)

    # Build scan targets: (root_path, root_label, root_kind, exclude_paths)
    scan_targets: List[Tuple[str, str, str, Set[str]]] = [
        (norm_base, "$BASE", "base", set()),
        (norm_bzhang, "/data/users/zhujie/bzhang (其他)", "bzhang_other", {norm_base}),
        (os.path.normpath(shm_root), "/dev/shm/zhujie_a_group", "shm", set()),
    ]
    for cr in cache_roots:
        expanded = os.path.normpath(os.path.expanduser(cr))
        scan_targets.append((expanded, f"cache:{os.path.basename(expanded) or expanded}", "cache", set()))

    def walk_node(
        path: str,
        root_path: str,
        root_label: str,
        root_kind: str,
        depth: int,
        exclude_paths: Set[str],
    ) -> Tuple[int, int, bool]:
        """Traverse up to expansion boundary, appending overview (depth 1..2) & disjoint leaf entries."""
        try:
            st = os.lstat(path)
        except OSError:
            return 0, 0, False

        if st.st_uid != uid:
            return 0, 0, False

        rel_path = "" if depth == 0 else os.path.relpath(path, root_path)

        is_sym = stat.S_ISLNK(st.st_mode)
        sym_target: Optional[str] = None
        if is_sym:
            try:
                sym_target = os.readlink(path)
            except OSError:
                sym_target = "?"
            entry = _make_entry(path, rel_path, root_label, root_kind, depth, st, 0, 0, sym_target, False, True)
            if depth in (1, 2):
                overview_entries.append(entry)
            leaf_entries.append(entry)
            return 0, 0, False

        if not stat.S_ISDIR(st.st_mode):
            blocks = getattr(st, "st_blocks", None)
            alloc = blocks * 512 if blocks is not None else st.st_size
            entry = _make_entry(path, rel_path, root_label, root_kind, depth, st, alloc, st.st_size, None, False, True)
            if depth in (1, 2):
                overview_entries.append(entry)
            leaf_entries.append(entry)
            return alloc, st.st_size, False

        # Directory: first measure quick size or decide whether to expand.
        # If depth == 0 (root itself), always list its children (skipping exclude_paths).
        if depth == 0:
            try:
                children = sorted(os.scandir(path), key=lambda e: e.name)
            except OSError:
                return 0, 0, False
            tot_alloc = 0
            tot_app = 0
            any_to = False
            for child in children:
                if os.path.normpath(child.path) in exclude_paths:
                    continue
                ca, capp, cto = walk_node(child.path, root_path, root_label, root_kind, 1, exclude_paths)
                tot_alloc += ca
                tot_app += capp
                any_to = any_to or cto
            return tot_alloc, tot_app, any_to

        hl = check_hardlist(
            path,
            False,
            None,
            shm_root,
            own_run_dir=own_run_dir,
            rel_path=rel_path,
            root_kind=root_kind,
        )

        # At depth == 1, expand containers before measuring huge trees twice if always expanded.
        base_l = os.path.basename(path).lower()
        pre_expand = depth < 2 and (
            hl is None
            or hl[0] not in {
                "own_run_dir",
                "hardlist_1_model",
                "hardlist_2_exports",
                "hardlist_3_t026_archive",
                "hardlist_3_t035_shm",
                "hardlist_3_t036",
                "hardlist_4_data",
                "hardlist_4_ref_solutions",
                "hardlist_5_record",
                "hardlist_6_t017",
                "hardlist_6_t038",
                "hardlist_6_t042",
                "hardlist_env_pro5000_fast",
            }
        ) and base_l not in REBUILDABLE_CACHE_NAMES and not is_intermediate_ckpt_name(base_l)

        if pre_expand:
            try:
                children = sorted(os.scandir(path), key=lambda e: e.name)
            except OSError:
                children = []
            if children:
                tot_alloc = 0
                tot_app = 0
                any_to = False
                for child in children:
                    if os.path.normpath(child.path) in exclude_paths:
                        continue
                    ca, capp, cto = walk_node(child.path, root_path, root_label, root_kind, depth + 1, exclude_paths)
                    tot_alloc += ca
                    tot_app += capp
                    any_to = any_to or cto
                if depth in (1, 2):
                    ov = _make_entry(path, rel_path, root_label, root_kind, depth, st, tot_alloc, tot_app, None, any_to, False)
                    ov.reason = "展开目录（明细见下表）"
                    overview_entries.append(ov)
                return tot_alloc, tot_app, any_to

        # Measure subtree directly now.
        alloc, app, timed_out = measure_subtree(path, uid, timeout_sec=timeout_per_dir)

        if should_expand_dir(path, rel_path, depth, root_kind, alloc, hl, expand_threshold_bytes):
            try:
                children = sorted(os.scandir(path), key=lambda e: e.name)
            except OSError:
                children = []
            if children:
                tot_alloc = 0
                tot_app = 0
                any_to = False
                for child in children:
                    if os.path.normpath(child.path) in exclude_paths:
                        continue
                    ca, capp, cto = walk_node(child.path, root_path, root_label, root_kind, depth + 1, exclude_paths)
                    tot_alloc += ca
                    tot_app += capp
                    any_to = any_to or cto
                if depth in (1, 2):
                    ov = _make_entry(path, rel_path, root_label, root_kind, depth, st, tot_alloc, tot_app, None, any_to, False)
                    ov.reason = "展开目录（明细见下表）"
                    overview_entries.append(ov)
                return tot_alloc, tot_app, any_to

        entry = _make_entry(path, rel_path, root_label, root_kind, depth, st, alloc, app, None, timed_out, True)
        if depth in (1, 2):
            overview_entries.append(entry)
        leaf_entries.append(entry)
        return alloc, app, timed_out

    for root_path, root_label, root_kind, excludes in scan_targets:
        if not os.path.exists(root_path):
            skipped_roots.append({"path": root_path, "reason": "目录不存在"})
            continue
        try:
            rst = os.lstat(root_path)
        except OSError as exc:
            skipped_roots.append({"path": root_path, "reason": f"无法访问: {exc}"})
            continue
        if rst.st_uid != uid and root_kind != "bzhang_other":
            skipped_roots.append({"path": root_path, "reason": f"属主非当前用户（跳过，uid={rst.st_uid}）"})
            continue
        walk_node(root_path, root_path, root_label, root_kind, 0, excludes)

    # First pass: detect all non-cache hardlist model weight copies to spot duplicates & cache overlaps.
    model_copies: Dict[str, List[InventoryEntry]] = {}
    for entry in leaf_entries:
        if entry.is_symlink:
            continue
        if not is_inside_cache(entry.rel_path, entry.root_kind):
            m = match_hardlist_model(os.path.basename(entry.path))
            if m is not None:
                entry.canonical_model = m
                model_copies.setdefault(m, []).append(entry)

    non_cache_models_present = set(model_copies.keys())

    # Second pass: classify every leaf entry.
    for entry in leaf_entries:
        cat, tid, tstat, reason, recov, hl_tag = classify_leaf(
            path=entry.path,
            rel_path=entry.rel_path,
            kind=entry.kind,
            size_bytes=entry.size_bytes,
            mtime_epoch=entry.mtime_epoch,
            is_symlink=entry.is_symlink,
            symlink_target=entry.symlink_target,
            shm_root=shm_root,
            non_cache_models_present=non_cache_models_present,
            now_epoch=now_ts,
            own_run_dir=own_run_dir,
            root_kind=entry.root_kind,
        )
        entry.category = cat
        entry.task_id = tid
        entry.task_status = tstat
        entry.reason = reason
        entry.recoverable = recov
        entry.hardlist_tag = hl_tag or None

        # Hardlist #1 duplicate copy rule: if >= 2 non-cache copies of the same hardlist model exist,
        # list every copy as "重复副本，要用户定" (never "建议删").
        if entry.canonical_model and len(model_copies.get(entry.canonical_model, [])) > 1:
            n_copies = len(model_copies[entry.canonical_model])
            entry.category = "要用户定"
            entry.reason = f"硬名单 #1 模型权重 {entry.canonical_model} 重复副本（共 {n_copies} 份），要用户定，不归建议删"
            entry.recoverable = "请核对是否与另一份完全重复后再决定"

        if entry.timed_out and entry.category == "建议删":
            entry.category = "要用户定"
            entry.reason = f"{entry.reason}（注意：统计大小时超时，降级为要用户定）"

    # Update overview entries whose is_leaf=True with final classification.
    leaf_by_path = {e.path: e for e in leaf_entries}
    for ov in overview_entries:
        if ov.path in leaf_by_path:
            lf = leaf_by_path[ov.path]
            ov.category = lf.category
            ov.reason = lf.reason
            ov.task_id = lf.task_id
            ov.task_status = lf.task_status

    totals = {
        "留": sum(e.size_bytes for e in leaf_entries if e.category == "留"),
        "建议删": sum(e.size_bytes for e in leaf_entries if e.category == "建议删"),
        "要用户定": sum(e.size_bytes for e in leaf_entries if e.category == "要用户定"),
    }
    totals["self_total"] = totals["留"] + totals["建议删"] + totals["要用户定"]
    totals_by_root = {
        "data_self_bytes": sum(
            e.size_bytes
            for e in leaf_entries
            if e.root_label in {"$BASE", "/data/users/zhujie/bzhang (其他)"}
        ),
        "shm_self_bytes": sum(e.size_bytes for e in leaf_entries if e.root_label == "/dev/shm/zhujie_a_group"),
        "cache_self_bytes": sum(
            e.size_bytes
            for e in leaf_entries
            if e.root_label not in {"$BASE", "/data/users/zhujie/bzhang (其他)", "/dev/shm/zhujie_a_group"}
        ),
    }

    df_output = run_df_h(["/data", "/dev/shm", os.path.expanduser("~")])

    return {
        "generated_at": datetime.now(tz=timezone.utc).astimezone().isoformat(),
        "owner": owner_user,
        "uid": uid,
        "df_h": df_output,
        "skipped_roots": skipped_roots,
        "totals_bytes": totals,
        "totals_human": {k: format_bytes(v) for k, v in totals.items()},
        "totals_by_root_bytes": totals_by_root,
        "totals_by_root_human": {k: format_bytes(v) for k, v in totals_by_root.items()},
        "overview": [asdict(e) for e in overview_entries],
        "items": [asdict(e) for e in leaf_entries],
    }


def render_markdown_report(result: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append(f"# T-043 Pro 5000 清盘清单（只读，未删除任何文件）")
    lines.append("")
    lines.append(f"- 属主：`{result['owner']}` (uid={result['uid']})")
    lines.append(f"- 生成时间：`{result['generated_at']}`")
    totals_h = result["totals_human"]  # type: ignore[index]
    by_root_h = result["totals_by_root_human"]  # type: ignore[index]
    lines.append(
        f"- 自己占用合计：**{totals_h['self_total']}**（`/data` 名下 {by_root_h['data_self_bytes']}，`/dev/shm` {by_root_h['shm_self_bytes']}，家目录缓存 {by_root_h['cache_self_bytes']}）"
    )
    lines.append(f"- **建议删合计可腾出：{totals_h['建议删']}**")
    lines.append(f"- 硬名单留：{totals_h['留']}；要用户定：{totals_h['要用户定']}")
    lines.append("")
    lines.append("## df -h 原样输出")
    lines.append("")
    lines.append("```text")
    lines.append(str(result["df_h"]))
    lines.append("```")
    lines.append("")

    skipped = result.get("skipped_roots") or []
    if skipped:
        lines.append("## 未扫描或跳过的根目录")
        for s in skipped:  # type: ignore[union-attr]
            lines.append(f"- `{s['path']}`：{s['reason']}")
        lines.append("")

    items: List[Dict[str, object]] = list(result["items"])  # type: ignore[arg-type]

    for cat in ("建议删", "要用户定", "留"):
        cat_items = sorted(
            (x for x in items if x["category"] == cat),
            key=lambda x: int(x["size_bytes"]),  # type: ignore[arg-type]
            reverse=True,
        )
        lines.append(f"## 分类表：{cat}（共 {len(cat_items)} 项，合计 {totals_h[cat]}）")
        lines.append("")
        if not cat_items:
            lines.append("（无）")
            lines.append("")
            continue
        lines.append("| 路径 | 大小 | 修改时间 | 属主 | 所属卡（状态） | 理由 / 软链指向 / 可否找回 |")
        lines.append("|---|---:|---|---|---|---|")
        for it in cat_items:
            p = str(it["path"])
            sz = str(it["size_human"])
            if it.get("timed_out"):
                sz += " (超时部分值)"
            mt = str(it["mtime_iso"])
            ow = str(it["owner"])
            task_str = f"{it['task_id']}（{it['task_status']}）"
            extra = str(it["reason"])
            if it.get("is_symlink"):
                extra = f"[软链 -> `{it.get('symlink_target')}`] {extra}"
            if cat == "建议删" and it.get("recoverable"):
                extra += f"；找回：{it['recoverable']}"
            lines.append(f"| `{p}` | {sz} | {mt} | {ow} | {task_str} | {extra} |")
        lines.append("")

    overview: List[Dict[str, object]] = list(result["overview"])  # type: ignore[arg-type]
    lines.append("## 第一、二层目录总览")
    lines.append("")
    lines.append("| 层级 | 路径 | 大小 | 修改时间 | 属主 | 说明 |")
    lines.append("|---:|---|---:|---|---|---|")
    for ov in overview:
        sz = str(ov["size_human"]) + (" (超时部分值)" if ov.get("timed_out") else "")
        note = f"[软链 -> `{ov['symlink_target']}`]" if ov.get("is_symlink") else str(ov.get("reason") or ov.get("category"))
        lines.append(f"| {ov['depth']} | `{ov['path']}` | {sz} | {ov['mtime_iso']} | {ov['owner']} | {note} |")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only Pro 5000 disk inventory for T-043.")
    parser.add_argument(
        "--bzhang-root",
        default="/data/users/zhujie/bzhang",
        help="Parent directory containing $BASE and other self-created dirs.",
    )
    parser.add_argument(
        "--base",
        default="/data/users/zhujie/bzhang/a_group_pro5000",
        help="$BASE directory path.",
    )
    parser.add_argument(
        "--shm-root",
        default="/dev/shm/zhujie_a_group",
        help="/dev/shm scoped directory.",
    )
    parser.add_argument(
        "--cache-root",
        action="append",
        dest="cache_roots",
        default=None,
        help="Home cache roots to inspect (repeatable; defaults to ~/.cache and ~/.triton).",
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Output run directory on Pro 5000 for inventory.json and inventory_summary.md.",
    )
    parser.add_argument(
        "--timeout-per-dir",
        type=float,
        default=30.0,
        help="Per-directory size calculation timeout in seconds.",
    )
    parser.add_argument(
        "--expand-threshold-mib",
        type=float,
        default=100.0,
        help="Expand directories >= this threshold (MiB) down to global_step_* level.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cache_roots = args.cache_roots if args.cache_roots is not None else ["~/.cache", "~/.triton"]
    os.makedirs(args.run_dir, exist_ok=True)

    result = scan_inventory(
        bzhang_root=args.bzhang_root,
        base_dir=args.base,
        shm_root=args.shm_root,
        cache_roots=cache_roots,
        timeout_per_dir=args.timeout_per_dir,
        expand_threshold_bytes=int(args.expand_threshold_mib * 1024 * 1024),
        own_run_dir=args.run_dir,
    )

    json_path = os.path.join(args.run_dir, "inventory.json")
    md_path = os.path.join(args.run_dir, "inventory_summary.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    md_text = render_markdown_report(result)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(md_text)
    totals_b = result["totals_bytes"]  # type: ignore[index]
    by_root_b = result["totals_by_root_bytes"]  # type: ignore[index]
    print("---")
    print("status: INVENTORY_DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"self_total_bytes: {totals_b['self_total']}")
    print(f"data_self_bytes: {by_root_b['data_self_bytes']}")
    print(f"shm_self_bytes: {by_root_b['shm_self_bytes']}")
    print(f"cache_self_bytes: {by_root_b['cache_self_bytes']}")
    print(f"reclaimable_bytes: {totals_b['建议删']}")
    print(f"keep_bytes: {totals_b['留']}")
    print(f"decide_bytes: {totals_b['要用户定']}")
    print(f"inventory_json: {json_path}")
    print(f"inventory_md: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
