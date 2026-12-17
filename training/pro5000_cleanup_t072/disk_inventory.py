#!/usr/bin/env python3
"""Read-only Pro 5000 disk inventory script for T-072 (Stage 1).

Strictly read-only:
- Uses only Python standard library.
- Never opens or reads the contents of any scanned file (only reads the bundled
  --git-index manifest if provided, and writes output inside --run-dir).
- Contains zero file/directory deletion calls.
- Filters strictly to entries owned by the current user (uid).
- Never follows symlinks when computing sizes (reports symlink target only).
- Protects active tasks (T-065, T-070, T-071, T-072), all recently-written
  (< 7 days) directories, and the T-072 hardlist.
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Task status map from 组织/看板.md (2026-12-17)
# ---------------------------------------------------------------------------
ACTIVE_TASKS: Set[str] = {"T-065", "T-070", "T-071", "T-072"}

PAPER_PROTECTED_RUN_TASKS: Set[str] = {
    "T-051",
    "T-053",
    "T-056",
    "T-063",
    "T-064",
    "T-069",
}

CLOSED_TASKS: Set[str] = {
    "T-001", "T-002", "T-003", "T-004", "T-005", "T-006", "T-007", "T-008",
    "T-009", "T-010", "T-012", "T-013", "T-014", "T-015", "T-016", "T-017",
    "T-018", "T-019", "T-020", "T-021", "T-022", "T-023", "T-024", "T-025",
    "T-026", "T-028", "T-031", "T-032", "T-033", "T-035", "T-038", "T-039",
    "T-040", "T-041", "T-042", "T-043", "T-044", "T-045", "T-047", "T-048",
    "T-049", "T-050", "T-051", "T-052", "T-053", "T-054", "T-055", "T-056",
    "T-059", "T-060", "T-061", "T-062", "T-067",
}

TASK_STATUS_MAP: Dict[str, str] = {
    **{t: "已结项" for t in CLOSED_TASKS},
    "T-011": "搁置",
    "T-027": "搁置",
    "T-029": "搁置",
    "T-030": "搁置",
    "T-034": "暂缓",
    "T-036": "搁置",
    "T-037": "搁置",
    "T-046": "搁置",
    "T-063": "待审（论文保留）",
    "T-064": "待审（论文保留）",
    "T-065": "进行中（在跑）",
    "T-066": "待发",
    "T-068": "待发",
    "T-069": "待审（论文保留）",
    "T-070": "进行中（P0）",
    "T-071": "进行中（阶段1冒烟）",
    "T-072": "进行中（本卡）",
}

# ---------------------------------------------------------------------------
# Hardlist constants (T-072 card, 2026-12-17)
# ---------------------------------------------------------------------------
# #1 Model weights
HARDLIST_MODELS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Qwen3.6-27B", ("qwen3.6-27b", "qwen3_6_27b", "qwen3.6_27b")),
    ("Eduardo-27B", ("eduardo-27b", "eduardo27b", "eduardo_27b", "eduardorl-27b", "3bbf17e")),
    ("Qwen4-35B-A3B", ("qwen4-35b-a3b", "qwen4_35b_a3b", "qwen4-35b", "qwen4_35b")),
    (
        "Meta-Llama-3.1-8B-Instruct",
        ("meta-llama-3.1-8b-instruct", "llama-3.1-8b-instruct", "llama3.1-8b-instruct", "llama-3_1-8b-instruct"),
    ),
    ("Qwen3.5-4B", ("qwen3.5-4b", "qwen3_5_4b", "qwen3.5_4b")),
)

# #2 Protected export & checkpoint directory names / markers
HARDLIST_EXPORT_EXACT: Set[str] = {
    "stage3_formal_20261121_144311",  # T-017 复现-A 正式运行与 exports/step_100
    "t026_archive",
    "t035_ckpt",
    "t036_a2_lora",
    "t036_ra_lora",
    "t052_work",
    "t053_work",
    "sft_best_adapter_backup",
    "t061_ckpt",
}

# #3 Protected data names
HARDLIST_DATA_NAMES: Tuple[str, ...] = (
    "train.parquet",
    "val.parquet",
    "official_5d7529f0",
    "author_prepared",
    "author494_eval",
    "t021_bundle",
    "ref_solutions.jsonl",
)

# #4 Protected record dir names & file extensions
RECORD_DIR_NAMES: Set[str] = {
    "transcripts",
    "eduardo_conversations",
    "conversations",
    "logs",
    "records",
    "selfsolve",
}
RECORD_FILE_EXTS: Tuple[str, ...] = (".jsonl", ".json", ".log", ".csv", ".tsv")

# #5 Protected active conda environments
HARDLIST_ENV_NAMES: Set[str] = {
    "pro5000-fast",
    "vllm-qwen4",
}

# Rebuildable cache directory names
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
    "matplotlib",
    "numba",
}

# Structural container directories that are expanded rather than reported as a single leaf
STRUCTURAL_CONTAINERS: Set[str] = {
    "bzhang",
    "a_group_pro5000",
    "runs",
    "kits",
    "code",
    "cache",
    ".cache",
    "hf",
    "huggingface",
    "hub",
    "envs",
    "weights",
    "shm_archive",
    "models",
    "tmp",
    "checkpoints",
    "checkpoint",
    "miniconda3",
}

EMBEDDED_ENV_NAMES: Set[str] = {
    "venv",
    ".venv",
    "conda",
    "env",
    "envs",
    "site-packages",
    "node_modules",
    "wheels",
}

INTERMEDIATE_CKPT_PREFIXES: Tuple[str, ...] = (
    "global_step_",
    "checkpoint-",
    "step_",
    "epoch_",
)

TASK_RE = re.compile(r"(?:^|[^a-z0-9])t[-_]?0*(\d{2,3})(?:[^a-z0-9]|$)", re.IGNORECASE)
HEX_TOKEN_RE = re.compile(r"(?<![0-9a-f])([0-9a-f]{7,40})(?![0-9a-f])", re.IGNORECASE)
DATE_LIKE_RE = re.compile(r"^(?:19|20)\d{6}(?:\d{4,6})?$")


@dataclass
class InventoryItem:
    path: str
    scope: str  # "data" or "shm"
    category: str  # "留", "建议删", "要用户定"
    size_bytes: int
    mtime: float
    mtime_str: str
    owner: str
    is_dir: bool
    is_symlink: bool
    symlink_target: Optional[str]
    task_id: str
    task_status: str
    reason: str
    recovery: str
    timed_out: bool = False
    is_kit: bool = False
    kit_kind: str = ""  # "zip", "unpacked_dir", "run_code_copy", ""
    commit_sha: str = ""
    git_branch: str = ""
    rebuildable_from_git: bool = False
    has_embedded_env: bool = False
    matched_model: str = ""
    is_model_cache: bool = False


def fmt_bytes(num: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    val = float(num)
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{int(val)} B" if unit == "B" else f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{num} B"


def fmt_mtime(ts: float) -> str:
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return "unknown"


def uid_to_name(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def infer_task_id(path: str) -> str:
    low = path.lower()
    if "stage3_formal_20261121_144311" in low:
        return "T-017"
    if "eval_author494_agroup" in low:
        return "T-020"
    if "pro5000-speedup-v2" in low or "v2_speedup" in low:
        return "T-039"
    if "routea_eval" in low and "t033" not in low:
        return "T-033"
    if "routef_feasibility" in low:
        return "T-037"
    if "headroom_test" in low:
        return "T-038"
    if "schema_grounded" in low:
        return "T-042"
    matches = TASK_RE.findall(low)
    if matches:
        num = int(matches[-1])
        return f"T-{num:03d}"
    return "公共/未归属"


def get_task_status(task_id: str) -> str:
    if task_id in TASK_STATUS_MAP:
        return TASK_STATUS_MAP[task_id]
    if task_id.startswith("T-"):
        return "未知状态"
    return "公共"


def match_hardlist_model(name: str) -> str:
    low = name.lower()
    for canonical, aliases in HARDLIST_MODELS:
        for alias in aliases:
            if alias in low:
                return canonical
    return ""


def run_cmd_capture(cmd: Sequence[str], timeout_sec: int = 30) -> Dict[str, Any]:
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
        )
        return {
            "cmd": " ".join(cmd),
            "rc": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except FileNotFoundError:
        return {
            "cmd": " ".join(cmd),
            "rc": -1,
            "stdout": "",
            "stderr": "command not found",
        }
    except subprocess.TimeoutExpired:
        return {
            "cmd": " ".join(cmd),
            "rc": -2,
            "stdout": "",
            "stderr": f"timeout after {timeout_sec}s",
        }
    except Exception as exc:
        return {
            "cmd": " ".join(cmd),
            "rc": -3,
            "stdout": "",
            "stderr": str(exc),
        }


def load_git_index(path: Optional[str]) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {"commits": [], "kit_zips": {}, "branch_tips": {}}
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    commits = [c.lower() for c in data.get("commits", [])]
    kit_zips = {k.lower(): v for k, v in data.get("kit_zips", {}).items()}
    return {
        "commits": commits,
        "kit_zips": kit_zips,
        "branch_tips": data.get("branch_tips", {}),
    }


def match_git_commit(path: str, git_index: Dict[str, Any]) -> Tuple[str, str, bool]:
    """Match a kit path/name against cu04 git index (filename/dirname only)."""
    base = os.path.basename(path)
    low_base = base.lower()
    kit_zips: Dict[str, Dict[str, str]] = git_index.get("kit_zips", {})
    commits: List[str] = git_index.get("commits", [])

    # 1. Exact zip or stem match in tracked kit_zips
    candidates = [low_base]
    for suffix in (".zip.sha256", ".sha256", ".zip", ".tar.gz", ".tgz"):
        if low_base.endswith(suffix):
            candidates.append(low_base[: -len(suffix)])
    for cand in candidates:
        if cand in kit_zips:
            info = kit_zips[cand]
            return info.get("commit", ""), info.get("branch", ""), True
        # Also try hyphen/underscore normalized match
        alt1 = cand.replace("_", "-")
        alt2 = cand.replace("-", "_")
        if alt1 in kit_zips:
            info = kit_zips[alt1]
            return info.get("commit", ""), info.get("branch", ""), True
        if alt2 in kit_zips:
            info = kit_zips[alt2]
            return info.get("commit", ""), info.get("branch", ""), True

    # 2. Hex commit SHA prefix inside basename
    for tok in HEX_TOKEN_RE.findall(low_base):
        if DATE_LIKE_RE.match(tok):
            continue
        if tok.isdigit():
            continue
        for full_sha in commits:
            if full_sha.startswith(tok):
                return full_sha, "", True

    return "", "", False


def calc_entry_stats(
    path: str,
    self_uid: int,
    timeout_sec: float = 30.0,
) -> Tuple[int, float, bool, bool]:
    """Calculate total disk usage (bytes) and max mtime without following symlinks.

    Returns (total_bytes, max_mtime, timed_out, has_embedded_env).
    Skips any child entry not owned by self_uid.
    """
    try:
        st = os.lstat(path)
    except OSError:
        return 0, 0.0, False, False

    if st.st_uid != self_uid:
        return 0, 0.0, False, False

    if stat.S_ISLNK(st.st_mode):
        return 0, float(st.st_mtime), False, False

    if not stat.S_ISDIR(st.st_mode):
        # Use st_blocks * 512 if available for real disk usage, fallback to st_size
        blocks = getattr(st, "st_blocks", None)
        size = int(blocks) * 512 if blocks is not None and blocks > 0 else int(st.st_size)
        return size, float(st.st_mtime), False, False

    deadline = time.monotonic() + timeout_sec
    total = 0
    max_mtime = float(st.st_mtime)
    timed_out = False
    has_embedded_env = False
    stack: List[str] = [path]

    while stack:
        if time.monotonic() > deadline:
            timed_out = True
            break
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if time.monotonic() > deadline:
                        timed_out = True
                        break
                    try:
                        est = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if est.st_uid != self_uid:
                        continue
                    if est.st_mtime > max_mtime:
                        max_mtime = float(est.st_mtime)
                    if stat.S_ISLNK(est.st_mode):
                        continue
                    if stat.S_ISDIR(est.st_mode):
                        if entry.name.lower() in EMBEDDED_ENV_NAMES:
                            has_embedded_env = True
                        stack.append(entry.path)
                    else:
                        blocks = getattr(est, "st_blocks", None)
                        if blocks is not None and blocks > 0:
                            total += int(blocks) * 512
                        else:
                            total += int(est.st_size)
        except OSError:
            continue

    return total, max_mtime, timed_out, has_embedded_env


def dir_contains_records_or_weights(path: str, self_uid: int, max_entries: int = 2000) -> bool:
    """Shallow name-only check whether a directory contains transcripts/data/weights."""
    stack = [path]
    seen = 0
    while stack and seen < max_entries:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    seen += 1
                    if seen > max_entries:
                        return True  # conservatively assume yes if huge
                    try:
                        est = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if est.st_uid != self_uid or stat.S_ISLNK(est.st_mode):
                        continue
                    low = entry.name.lower()
                    if stat.S_ISDIR(est.st_mode):
                        if low in RECORD_DIR_NAMES or low == "data" or low == "exports":
                            return True
                        if match_hardlist_model(low) or low in HARDLIST_EXPORT_EXACT:
                            return True
                        stack.append(entry.path)
                    else:
                        if low.endswith((".jsonl", ".parquet", ".safetensors", ".pt", ".bin")):
                            return True
                        if low in ("restore_shm_links.sh", "ref_solutions.jsonl"):
                            return True
        except OSError:
            continue
    return False


def is_kit_candidate(path: str, base_root: str) -> Tuple[bool, str]:
    """Return (is_kit, kit_kind) based solely on path and filename."""
    norm = os.path.normpath(path)
    base_norm = os.path.normpath(base_root)
    parent = os.path.dirname(norm)
    parent_name = os.path.basename(parent).lower()
    name = os.path.basename(norm)
    low = name.lower()

    if low.endswith((".zip", ".zip.sha256", ".tar.gz", ".tgz")):
        if "kit" in low or parent_name in ("kits", "tmp", "code") or TASK_RE.search(low):
            return True, "zip"

    if parent == os.path.join(base_norm, "kits") or parent_name == "kits":
        return True, "zip" if low.endswith((".zip", ".sha256")) else "unpacked_dir"

    if parent == os.path.join(base_norm, "code") or parent_name == "code":
        return True, "unpacked_dir"

    # Code copy inside a run directory
    runs_dir = os.path.join(base_norm, "runs")
    if norm.startswith(runs_dir + os.sep):
        rel_parts = os.path.relpath(norm, runs_dir).split(os.sep)
        if len(rel_parts) >= 2:
            if low in ("code", "kit", "kits", "src") or "kit" in low:
                return True, "run_code_copy"

    # Top-level unpacked kit dirs under bzhang/ or $BASE (e.g. routeA_eval_t033_stage1_v1)
    if "kit" in low or low.startswith("routea_eval_") or low.startswith("routef_"):
        return True, "unpacked_dir"

    return False, ""


def classify_item(
    path: str,
    scope: str,
    st: os.stat_result,
    size_bytes: int,
    max_mtime: float,
    has_embedded_env: bool,
    now_ts: float,
    recent_days: float,
    self_uid: int,
    home_root: str,
    base_root: str,
    run_dir: str,
    git_index: Dict[str, Any],
) -> InventoryItem:
    norm = os.path.normpath(path)
    base_norm = os.path.normpath(base_root)
    home_norm = os.path.normpath(home_root)
    run_norm = os.path.normpath(run_dir)
    name = os.path.basename(norm)
    low = name.lower()
    norm_low = norm.lower()
    parent_name = os.path.basename(os.path.dirname(norm)).lower()
    is_lnk = stat.S_ISLNK(st.st_mode)
    is_dir = False if is_lnk else stat.S_ISDIR(st.st_mode)
    target = os.readlink(norm) if is_lnk else None
    owner = uid_to_name(st.st_uid)
    eff_mtime = max(float(st.st_mtime), max_mtime)
    is_recent = (now_ts - eff_mtime) < (recent_days * 86400.0)

    task_id = infer_task_id(norm)
    task_status = get_task_status(task_id)

    is_kit, kit_kind = is_kit_candidate(norm, base_norm)
    commit_sha, git_branch, rebuildable_from_git = ("", "", False)
    if is_kit:
        commit_sha, git_branch, rebuildable_from_git = match_git_commit(norm, git_index)

    matched_model = match_hardlist_model(name)
    # Check cache path segments ONLY relative to home_root / base_root (never ancestor dirs)
    rel_for_cache = norm
    if norm.startswith(home_norm + os.sep):
        rel_for_cache = os.path.relpath(norm, home_norm)
    elif scope == "shm":
        rel_for_cache = name
    is_in_cache = any(
        seg in ("cache", ".cache", "hub", "huggingface")
        for seg in rel_for_cache.lower().split(os.sep)
    )

    def make(category: str, reason: str, recovery: str = "不适用", is_model_cache: bool = False) -> InventoryItem:
        return InventoryItem(
            path=norm,
            scope=scope,
            category=category,
            size_bytes=size_bytes,
            mtime=eff_mtime,
            mtime_str=fmt_mtime(eff_mtime),
            owner=owner,
            is_dir=is_dir,
            is_symlink=is_lnk,
            symlink_target=target,
            task_id=task_id,
            task_status=task_status,
            reason=reason,
            recovery=recovery,
            is_kit=is_kit,
            kit_kind=kit_kind,
            commit_sha=commit_sha,
            git_branch=git_branch,
            rebuildable_from_git=rebuildable_from_git,
            has_embedded_env=has_embedded_env,
            matched_model=matched_model,
            is_model_cache=is_model_cache,
        )

    # 0. Current T-072 run directory
    if norm == run_norm or norm.startswith(run_norm + os.sep):
        return make("留", "本卡 T-072 清单输出目录")

    # 1. Symlinks: never delete automatically, record target
    if is_lnk:
        if scope == "shm":
            return make("留", f"硬名单/兼容软链（/dev/shm 不在本卡清）-> {target}")
        if matched_model or low in HARDLIST_EXPORT_EXACT or "t026" in norm_low or "t055" in norm_low:
            return make("留", f"硬名单相关软链 -> {target}")
        return make("要用户定", f"软链（不跟算大小）-> {target}")

    # 2. Active tasks (T-065, T-070, T-071, T-072) & explicit t065_explainer_rl_v1
    if task_id in ACTIVE_TASKS or "t065_explainer_rl_v1" in norm_low:
        return make("留", f"在跑/活跃任务（{task_id}），一律留，不往下拆")

    # 3. Hardlist #6: T-055 restore_shm_links.sh & its run dir
    if low == "restore_shm_links.sh" or (task_id == "T-055" and os.path.join(base_norm, "runs") in norm):
        return make("留", "硬名单 #6：T-055 restore_shm_links.sh 及其运行目录")

    # 4. Hardlist #4: Paper-protected whole run directories (T-051, T-053, T-056, T-063, T-064, T-069)
    runs_prefix = os.path.join(base_norm, "runs") + os.sep
    if norm.startswith(runs_prefix) and task_id in PAPER_PROTECTED_RUN_TASKS:
        return make("留", f"硬名单 #4：论文用到的 {task_id} 运行目录整个保留")

    # 5. Hardlist #2: Exports & checkpoints
    if low in HARDLIST_EXPORT_EXACT:
        return make("留", f"硬名单 #2：受保护导出/检查点（{name}）")
    if "sft_best_adapter_backup" in norm_low:
        return make("留", "硬名单 #2：T-053 CS-BSP-27B 论文主模型适配器备份")
    if task_id in ("T-017", "T-035", "T-061") and (
        "exports" in norm_low or "hf_export" in norm_low or "step_100" in low or "step_40" in low or "merged" in low
    ):
        return make("留", f"硬名单 #2：{task_id} 导出产物")
    if task_id == "T-036" and ("lora" in low or "adapter" in low):
        return make("留", "硬名单 #2：T-036 LoRA/适配器产物")

    # 6. Hardlist #1: Model weights (non-cache vs cache)
    if matched_model:
        if is_in_cache:
            if is_recent:
                return make("留", f"7天内有写入的模型缓存（{matched_model}），在跑不碰", is_model_cache=True)
            return make(
                "建议删",
                f"与硬名单权重 {matched_model} 重复的下载缓存",
                recovery="可从 ModelScope / HF 镜像重新下载",
                is_model_cache=True,
            )
        return make("留", f"硬名单 #1：模型权重 {matched_model}")

    # 7. Hardlist #3: Data
    if low == "data" or low in HARDLIST_DATA_NAMES or any(d in norm_low for d in HARDLIST_DATA_NAMES):
        return make("留", "硬名单 #3：受保护数据集/参考解/输入数据")
    if task_id == "T-042" and ("selfsolve" in norm_low or "ref_solution" in norm_low):
        return make("留", "硬名单 #3：T-042 参考解")
    if task_id == "T-066" and ("solution" in norm_low or "runs" in norm_low):
        return make("留", "硬名单 #3：T-066 详解数据")

    # 8. Hardlist #5: Environments
    if parent_name == "envs" and low in HARDLIST_ENV_NAMES:
        return make("留", f"硬名单 #5：当前在用的 conda 环境（{name}）")
    if norm == os.path.join(home_norm, "miniconda3"):
        return make("留", "硬名单 #5：/data/users/zhujie/miniconda3")
    if os.path.dirname(norm) == os.path.join(home_norm, "miniconda3"):
        if low == "pkgs":
            return make("要用户定", "miniconda3/pkgs 包缓存（多半可 conda clean，请用户确认）", recovery="conda 安装时自动重新下载")
        return make("留", f"硬名单 #5：miniconda3 核心目录（{name}）")
    if parent_name == "envs":
        return make("要用户定", f"多份环境（{name}），归要用户定")

    # 9. Recent-write protection (< 7 days)
    if is_recent:
        return make("留", f"7天内有写入（最近修改 {fmt_mtime(eff_mtime)}），一律留")

    # 10. Hardlist #4: Records, transcripts, summaries, logs
    if low in RECORD_DIR_NAMES:
        return make("留", f"硬名单 #4：对话/记录/日志目录（{name}）")
    if not is_dir and norm.startswith(runs_prefix) and low.endswith(RECORD_FILE_EXTS):
        return make("留", "硬名单 #4：运行目录记录/汇总/日志")

    # 11. /dev/shm scope (list only, never suggest deleting in T-072)
    if scope == "shm":
        return make("要用户定", "/dev/shm 仅列清单，不在本卡清理")

    # 12. Rebuildable caches
    if low in REBUILDABLE_CACHE_NAMES or (is_in_cache and parent_name in REBUILDABLE_CACHE_NAMES):
        return make(
            "建议删",
            f"可重建编译/工具缓存（{name}）",
            recovery="运行时自动重建或重新下载",
        )

    # 13. Kit code copies (primary cleanup target)
    if is_kit:
        if task_id in CLOSED_TASKS and rebuildable_from_git:
            if is_dir and dir_contains_records_or_weights(norm, self_uid):
                return make(
                    "要用户定",
                    f"旧 kit 目录（{task_id} 已结项，提交 {commit_sha[:8]} 可重建），但疑似含数据/记录文件，请用户定",
                    recovery=f"可从 git 提交 {commit_sha[:8]} 重建",
                )
            extra = "（含自带环境/依赖目录）" if has_embedded_env else ""
            return make(
                "建议删",
                f"已结项任务 {task_id} 的旧 kit 代码副本（{kit_kind}，提交 {commit_sha[:8]} 已核对存在）{extra}",
                recovery=f"从 cu04 / GitHub 提交 {commit_sha[:8]} 重新打包下载",
            )
        if task_id in CLOSED_TASKS and not rebuildable_from_git:
            return make(
                "要用户定",
                f"已结项任务 {task_id} 的旧 kit 副本，但文件名未匹配到 cu04 git 提交号，请用户定",
                recovery="需人工核对对应分支/提交",
            )
        return make(
            "要用户定",
            f"kit 副本（{task_id} 状态：{task_status}，提交：{commit_sha[:8] if commit_sha else '未匹配'}），请用户定",
            recovery=f"提交 {commit_sha[:8]} 可重建" if rebuildable_from_git else "未核实",
        )

    # 14. Intermediate checkpoints of closed tasks (not in hardlist)
    if task_id in CLOSED_TASKS and (
        any(low.startswith(p) for p in INTERMEDIATE_CKPT_PREFIXES)
        or "optimizer" in low
        or "optim_" in low
        or low.endswith(".pt")
    ):
        return make(
            "建议删",
            f"已结项任务 {task_id} 的中间检查点/优化器状态（不在硬名单）",
            recovery="训练中间产物，需重训才能重建；正式导出已保留",
        )

    # 15. Old tmp/ files (> 7 days)
    tmp_dir = os.path.join(base_norm, "tmp")
    if norm.startswith(tmp_dir + os.sep):
        return make(
            "建议删",
            f"超过 {int(recent_days)} 天未修改的临时文件/目录（tmp/）",
            recovery="临时文件，重新运行对应脚本可重建",
        )

    # 16. Default conservative bucket: 要用户定
    return make("要用户定", f"未命中硬名单且未满足自动建议删条件（{task_id} / {task_status}），请用户定")


def should_expand_dir(
    path: str,
    depth: int,
    scope: str,
    home_root: str,
    base_root: str,
    run_dir: str,
    self_uid: int,
    now_ts: float,
    recent_days: float,
    expand_run_threshold_bytes: int,
    size_timeout: float,
) -> Tuple[bool, Optional[Tuple[int, float, bool, bool]]]:
    """Decide whether to expand a directory into disjoint children.

    Returns (expand, cached_stats_if_computed).
    """
    norm = os.path.normpath(path)
    home_norm = os.path.normpath(home_root)
    base_norm = os.path.normpath(base_root)
    run_norm = os.path.normpath(run_dir)
    name = os.path.basename(norm)
    low = name.lower()

    if norm == run_norm:
        return False, None

    # Always expand roots
    if norm in (home_norm, base_norm):
        return True, None

    # Never expand /dev/shm children deeper than level 1 (list only)
    if scope == "shm":
        return depth == 0, None

    # Structural containers at shallow depth
    if low in STRUCTURAL_CONTAINERS and depth <= 4:
        # Don't expand weights/ or shm_archive/ children (their children are level-1 items)
        if os.path.dirname(norm) in (
            os.path.join(base_norm, "weights"),
            os.path.join(base_norm, "shm_archive"),
        ):
            return False, None
        return True, None

    # Inside runs/: expand large closed-task run directories (never active / <7d / paper-protected)
    runs_dir = os.path.join(base_norm, "runs")
    if os.path.dirname(norm) == runs_dir:
        task_id = infer_task_id(norm)
        if task_id in ACTIVE_TASKS or task_id in PAPER_PROTECTED_RUN_TASKS or task_id == "T-055":
            return False, None
        if low in HARDLIST_EXPORT_EXACT:
            return False, None
        stats = calc_entry_stats(norm, self_uid, timeout_sec=size_timeout)
        size_bytes, max_mtime, _, _ = stats
        if (now_ts - max_mtime) < (recent_days * 86400.0):
            return False, stats
        if task_id in CLOSED_TASKS and size_bytes >= expand_run_threshold_bytes:
            return True, stats
        return False, stats

    # Inside a closed-task run directory: expand checkpoints/ down to global_step_*
    if norm.startswith(runs_dir + os.sep) and low in ("checkpoints", "checkpoint") and depth <= 5:
        return True, None

    return False, None


def scan_tree(
    root: str,
    scope: str,
    self_uid: int,
    now_ts: float,
    recent_days: float,
    home_root: str,
    base_root: str,
    run_dir: str,
    git_index: Dict[str, Any],
    expand_run_threshold_bytes: int,
    size_timeout: float,
) -> Tuple[List[InventoryItem], Dict[str, int]]:
    items: List[InventoryItem] = []
    level1_sizes: Dict[str, int] = {}

    if not os.path.exists(root):
        return items, level1_sizes

    def _walk(cur: str, depth: int) -> int:
        total_here = 0
        try:
            with os.scandir(cur) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            return 0

        for entry in entries:
            epath = os.path.normpath(entry.path)
            try:
                est = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if est.st_uid != self_uid:
                continue

            if stat.S_ISLNK(est.st_mode):
                item = classify_item(
                    path=epath,
                    scope=scope,
                    st=est,
                    size_bytes=0,
                    max_mtime=float(est.st_mtime),
                    has_embedded_env=False,
                    now_ts=now_ts,
                    recent_days=recent_days,
                    self_uid=self_uid,
                    home_root=home_root,
                    base_root=base_root,
                    run_dir=run_dir,
                    git_index=git_index,
                )
                items.append(item)
                if depth == 0:
                    level1_sizes[epath] = 0
                continue

            if stat.S_ISDIR(est.st_mode):
                expand, cached_stats = should_expand_dir(
                    path=epath,
                    depth=depth + 1,
                    scope=scope,
                    home_root=home_root,
                    base_root=base_root,
                    run_dir=run_dir,
                    self_uid=self_uid,
                    now_ts=now_ts,
                    recent_days=recent_days,
                    expand_run_threshold_bytes=expand_run_threshold_bytes,
                    size_timeout=size_timeout,
                )
                if expand:
                    sub_total = _walk(epath, depth + 1)
                    total_here += sub_total
                    if depth == 0:
                        level1_sizes[epath] = sub_total
                    continue

                if cached_stats is not None:
                    size_bytes, max_mtime, timed_out, has_env = cached_stats
                else:
                    size_bytes, max_mtime, timed_out, has_env = calc_entry_stats(
                        epath, self_uid, timeout_sec=size_timeout
                    )
                item = classify_item(
                    path=epath,
                    scope=scope,
                    st=est,
                    size_bytes=size_bytes,
                    max_mtime=max_mtime,
                    has_embedded_env=has_env,
                    now_ts=now_ts,
                    recent_days=recent_days,
                    self_uid=self_uid,
                    home_root=home_root,
                    base_root=base_root,
                    run_dir=run_dir,
                    git_index=git_index,
                )
                item.timed_out = timed_out
                items.append(item)
                total_here += size_bytes
                if depth == 0:
                    level1_sizes[epath] = size_bytes
            else:
                blocks = getattr(est, "st_blocks", None)
                size_bytes = int(blocks) * 512 if blocks is not None and blocks > 0 else int(est.st_size)
                item = classify_item(
                    path=epath,
                    scope=scope,
                    st=est,
                    size_bytes=size_bytes,
                    max_mtime=float(est.st_mtime),
                    has_embedded_env=False,
                    now_ts=now_ts,
                    recent_days=recent_days,
                    self_uid=self_uid,
                    home_root=home_root,
                    base_root=base_root,
                    run_dir=run_dir,
                    git_index=git_index,
                )
                items.append(item)
                total_here += size_bytes
                if depth == 0:
                    level1_sizes[epath] = size_bytes

        return total_here

    _walk(os.path.normpath(root), 0)
    return items, level1_sizes


def apply_duplicate_model_rule(items: List[InventoryItem]) -> None:
    """Hardlist #1 duplicate rule: if same non-cache, non-symlink model appears >1 times,
    mark every copy as '要用户定' ('重复副本，要用户定')."""
    by_model: Dict[str, List[InventoryItem]] = {}
    for item in items:
        if item.matched_model and not item.is_symlink and not item.is_model_cache:
            by_model.setdefault(item.matched_model, []).append(item)
    for model_name, copies in by_model.items():
        if len(copies) > 1:
            for item in copies:
                item.category = "要用户定"
                item.reason = f"重复副本，要用户定（模型 {model_name} 共发现 {len(copies)} 份）"


def summarize_kits_by_task(items: List[InventoryItem]) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for it in items:
        if not it.is_kit:
            continue
        g = grouped.setdefault(
            it.task_id,
            {
                "task_id": it.task_id,
                "task_status": it.task_status,
                "count": 0,
                "total_bytes": 0,
                "reclaimable_count": 0,
                "reclaimable_bytes": 0,
                "rebuildable_count": 0,
                "rebuildable_bytes": 0,
                "embedded_env_count": 0,
                "commits": set(),
                "categories": {"留": 0, "建议删": 0, "要用户定": 0},
            },
        )
        g["count"] += 1
        g["total_bytes"] += it.size_bytes
        g["categories"][it.category] = g["categories"].get(it.category, 0) + 1
        if it.category == "建议删":
            g["reclaimable_count"] += 1
            g["reclaimable_bytes"] += it.size_bytes
        if it.rebuildable_from_git:
            g["rebuildable_count"] += 1
            g["rebuildable_bytes"] += it.size_bytes
        if it.has_embedded_env:
            g["embedded_env_count"] += 1
        if it.commit_sha:
            g["commits"].add(it.commit_sha[:8])

    rows: List[Dict[str, Any]] = []
    for g in grouped.values():
        g["commits"] = sorted(g["commits"])
        rows.append(g)
    rows.sort(key=lambda r: (-r["total_bytes"], r["task_id"]))
    return rows


def render_summary_text(
    quota_res: Dict[str, Any],
    df_res: Dict[str, Any],
    du_home_res: Dict[str, Any],
    level1_home: Dict[str, int],
    items: List[InventoryItem],
    kit_by_task: List[Dict[str, Any]],
    totals: Dict[str, int],
    top_n: int = 40,
) -> str:
    lines: List[str] = []
    lines.append("=== T-072 STAGE 1 READ-ONLY INVENTORY SUMMARY ===")
    lines.append("")
    lines.append("--- quota -s ---")
    if quota_res["rc"] == 0 and quota_res["stdout"]:
        lines.append(quota_res["stdout"])
    else:
        lines.append(f"无 (rc={quota_res['rc']}, stderr={quota_res['stderr']})")
    lines.append("")
    lines.append("--- df -h (/data, /dev/shm, $HOME) ---")
    lines.append(df_res["stdout"] or df_res["stderr"])
    lines.append("")
    lines.append("--- du -sh home_root ---")
    lines.append(du_home_res["stdout"] or du_home_res["stderr"])
    lines.append("")
    lines.append("--- /data/users/zhujie Top-Level Breakdown (by size desc) ---")
    for p, sz in sorted(level1_home.items(), key=lambda kv: -kv[1])[:25]:
        lines.append(f"  {fmt_bytes(sz):>12}  {p}")
    lines.append("")

    lines.append("--- KIT 专表（按任务汇总，按大小降序） ---")
    lines.append(
        f"{'任务':<10} {'状态':<12} {'份数':>4} {'总大小':>12} {'可重建':>8} {'建议删大小':>12} {'提交号'}"
    )
    for r in kit_by_task:
        commits_str = ",".join(r["commits"][:5]) if r["commits"] else "未匹配"
        lines.append(
            f"{r['task_id']:<10} {r['task_status']:<12} {r['count']:>4} "
            f"{fmt_bytes(r['total_bytes']):>12} {r['rebuildable_count']:>3}/{r['count']:<4} "
            f"{fmt_bytes(r['reclaimable_bytes']):>12} {commits_str}"
        )
    lines.append("")

    lines.append("--- /data 配额达标分析（软限 300 GiB，目标 250–270 GiB） ---")
    data_gib = totals["data_self_bytes"] / (1024.0 ** 3)
    reclaim_data_bytes = sum(i.size_bytes for i in items if i.scope == "data" and i.category == "建议删")
    decide_data_bytes = sum(i.size_bytes for i in items if i.scope == "data" and i.category == "要用户定")
    keep_data_bytes = sum(i.size_bytes for i in items if i.scope == "data" and i.category == "留")
    reclaim_gib = reclaim_data_bytes / (1024.0 ** 3)
    decide_gib = decide_data_bytes / (1024.0 ** 3)
    keep_gib = keep_data_bytes / (1024.0 ** 3)
    lines.append(f"  /data 当前扫描合计: {data_gib:.2f} GiB (留 {keep_gib:.2f} GiB | 建议删 {reclaim_gib:.2f} GiB | 要用户定 {decide_gib:.2f} GiB)")
    lines.append(f"  降到 300 GiB 以下至少需腾出: {max(0.0, data_gib - 300.0):.2f} GiB")
    lines.append(f"  降到 270 GiB 需腾出:         {max(0.0, data_gib - 270.0):.2f} GiB")
    lines.append(f"  降到 250 GiB 需腾出:         {max(0.0, data_gib - 250.0):.2f} GiB")
    lines.append(f"  仅删全部「建议删」后预计剩余: {max(0.0, data_gib - reclaim_gib):.2f} GiB")
    lines.append(f"  删全部「建议删」+「要用户定」后预计剩余: {max(0.0, data_gib - reclaim_gib - decide_gib):.2f} GiB")
    lines.append("")

    for cat in ("建议删", "要用户定", "留"):
        cat_items = sorted(
            [i for i in items if i.category == cat],
            key=lambda x: (-x.size_bytes, x.path),
        )
        cat_bytes = sum(i.size_bytes for i in cat_items)
        lines.append(f"--- 分类：{cat}（共 {len(cat_items)} 项，合计 {fmt_bytes(cat_bytes)}，按大小降序展示前 {top_n} 项） ---")
        cum = 0
        for it in cat_items[:top_n]:
            cum += it.size_bytes
            lnk_tag = f" [SYMLINK -> {it.symlink_target}]" if it.is_symlink else ""
            to_tag = " [TIMEOUT]" if it.timed_out else ""
            scope_tag = f"[{it.scope}]"
            lines.append(
                f"  {fmt_bytes(it.size_bytes):>12} (累计 {fmt_bytes(cum):>10}) | {scope_tag:<6} | {it.mtime_str} | {it.task_id:<10} | {it.path}{lnk_tag}{to_tag} | {it.reason}"
            )
        lines.append("")

    lines.append("--- MACHINE SUMMARY ---")
    lines.append("status: INVENTORY_DONE")
    lines.append("rc: 0")
    lines.append("calls: 0")
    lines.append("failures: 0")
    for k, v in totals.items():
        lines.append(f"{k}: {v}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-072 read-only Pro 5000 disk inventory.")
    parser.add_argument("--home-root", default="/data/users/zhujie", help="User home root on /data")
    parser.add_argument("--base", default="/data/users/zhujie/bzhang/a_group_pro5000", help="$BASE path")
    parser.add_argument("--shm-root", default="/dev/shm/zhujie_a_group", help="/dev/shm root (list only)")
    parser.add_argument("--run-dir", required=True, help="Output directory for this inventory run")
    parser.add_argument("--git-index", default="", help="Path to bundled cu04_git_index.json")
    parser.add_argument("--recent-days", type=float, default=7.0, help="Protect dirs modified within N days")
    parser.add_argument("--expand-run-threshold-mb", type=float, default=20.0, help="Expand closed runs >= N MiB")
    parser.add_argument("--size-timeout", type=float, default=30.0, help="Per-entry size walk timeout (s)")
    parser.add_argument("--du-timeout", type=int, default=120, help="Timeout for du -sh home_root (s)")
    parser.add_argument("--skip-system-cmds", action="store_true", help="Skip quota/df/du (for unit tests)")
    parser.add_argument("--now-ts", type=float, default=0.0, help="Override current timestamp (for unit tests)")
    args = parser.parse_args(argv)

    os.makedirs(args.run_dir, exist_ok=True)
    self_uid = os.getuid()
    self_user = uid_to_name(self_uid)
    now_ts = args.now_ts if args.now_ts > 0 else time.time()
    git_index = load_git_index(args.git_index)

    if args.skip_system_cmds:
        quota_res = {"cmd": "quota -s", "rc": -1, "stdout": "", "stderr": "skipped"}
        df_res = {"cmd": "df -h", "rc": 0, "stdout": "skipped", "stderr": ""}
        du_home_res = {"cmd": "du -sh", "rc": 0, "stdout": "skipped", "stderr": ""}
    else:
        quota_res = run_cmd_capture(["quota", "-s"], timeout_sec=15)
        home_env = os.environ.get("HOME", args.home_root)
        df_targets = []
        for p in ("/data", "/dev/shm", home_env):
            if os.path.exists(p) and p not in df_targets:
                df_targets.append(p)
        df_res = run_cmd_capture(["df", "-h", *df_targets], timeout_sec=15)
        du_home_res = run_cmd_capture(["du", "-sh", args.home_root], timeout_sec=args.du_timeout)

    expand_bytes = int(args.expand_run_threshold_mb * 1024 * 1024)

    data_items, level1_home = scan_tree(
        root=args.home_root,
        scope="data",
        self_uid=self_uid,
        now_ts=now_ts,
        recent_days=args.recent_days,
        home_root=args.home_root,
        base_root=args.base,
        run_dir=args.run_dir,
        git_index=git_index,
        expand_run_threshold_bytes=expand_bytes,
        size_timeout=args.size_timeout,
    )
    shm_items, _ = scan_tree(
        root=args.shm_root,
        scope="shm",
        self_uid=self_uid,
        now_ts=now_ts,
        recent_days=args.recent_days,
        home_root=args.home_root,
        base_root=args.base,
        run_dir=args.run_dir,
        git_index=git_index,
        expand_run_threshold_bytes=expand_bytes,
        size_timeout=args.size_timeout,
    )

    all_items = data_items + shm_items
    apply_duplicate_model_rule(all_items)
    all_items.sort(key=lambda x: (-x.size_bytes, x.path))
    kit_by_task = summarize_kits_by_task(all_items)

    data_self_bytes = sum(i.size_bytes for i in all_items if i.scope == "data")
    shm_self_bytes = sum(i.size_bytes for i in all_items if i.scope == "shm")
    reclaimable_bytes = sum(i.size_bytes for i in all_items if i.category == "建议删")
    keep_bytes = sum(i.size_bytes for i in all_items if i.category == "留")
    decide_bytes = sum(i.size_bytes for i in all_items if i.category == "要用户定")
    kit_items = [i for i in all_items if i.is_kit]
    kit_total_bytes = sum(i.size_bytes for i in kit_items)
    kit_reclaimable_bytes = sum(i.size_bytes for i in kit_items if i.category == "建议删")
    timed_out_count = sum(1 for i in all_items if i.timed_out)

    totals = {
        "self_total_bytes": data_self_bytes + shm_self_bytes,
        "data_self_bytes": data_self_bytes,
        "shm_self_bytes": shm_self_bytes,
        "reclaimable_bytes": reclaimable_bytes,
        "keep_bytes": keep_bytes,
        "decide_bytes": decide_bytes,
        "kit_count": len(kit_items),
        "kit_total_bytes": kit_total_bytes,
        "kit_reclaimable_bytes": kit_reclaimable_bytes,
        "timed_out_count": timed_out_count,
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "user": self_user,
        "uid": self_uid,
        "home_root": args.home_root,
        "base_root": args.base,
        "shm_root": args.shm_root,
        "recent_days": args.recent_days,
        "quota": quota_res,
        "df": df_res,
        "du_home": du_home_res,
        "level1_home": level1_home,
        "totals": totals,
        "kit_by_task": kit_by_task,
        "items": [asdict(i) for i in all_items],
    }

    json_path = os.path.join(args.run_dir, "inventory.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    summary_text = render_summary_text(
        quota_res=quota_res,
        df_res=df_res,
        du_home_res=du_home_res,
        level1_home=level1_home,
        items=all_items,
        kit_by_task=kit_by_task,
        totals=totals,
    )
    summary_path = os.path.join(args.run_dir, "inventory_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(summary_text)

    sys.stdout.write(summary_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
