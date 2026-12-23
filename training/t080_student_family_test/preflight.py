"""T-080 hard-stop pre-GPU preflight gates (Inbox #4 item 2 & Inbox #6 items 5-6).

Every gate fails with a non-zero exit code (PreflightGateError -> rc=1), never merely printing:
  1. Grading packages: math-verify==0.8.0 and latex2sympy2-extended==1.10.2
  2. /data BOTH whole-filesystem free >= 15 GiB AND personal quota (quota -s) remaining >= 15 GiB
     (unreadable quota ALSO fails!)
  3. All 8 GPUs idle: memory.used < 500 MiB AND 0 running compute processes
  4. Weight locks: A7 merged shards (with auto-remerge from /data backup if missing),
     Qwen4-35B-A3B, A4/A1 config locks, and Mistral-7B-v0.3 / Qwen2.5-7B-Instruct per-shard SHA-256
  5. Pre-GPU constructor & tokenizer smoke: imports & constructs official Qwen4HybridGrader,
     Qwen4GateJudge (with verified gate prompts), and AutoTokenizer for A7, A4, A1.
"""
from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t075_student_family.specs import build_student_family_specs
from training.t075_student_family.weight_locks import (
    ensure_a7_merged_ready_t075,
    sha256_file,
    verify_a4_and_a1_config_lock,
    verify_qwen4_weight_lock,
)
from training.t080_student_family_test.specs import PRO5000_BASE, build_t080_teachers


class PreflightGateError(RuntimeError):
    """Raised when a pre-GPU hard-stop gate fails."""


def check_grading_packages(
    *,
    version_fn: Callable[[str], str] = importlib_metadata.version,
) -> dict[str, str]:
    required = {
        "math-verify": "0.8.0",
        "latex2sympy2-extended": "1.10.2",
    }
    actual: dict[str, str] = {}
    for pkg, expected in required.items():
        try:
            ver = str(version_fn(pkg))
        except Exception as exc:
            raise PreflightGateError(f"Missing required grading package {pkg!r}: {exc}") from exc
        actual[pkg] = ver
        if ver != expected:
            raise PreflightGateError(
                f"Grading package version mismatch: {pkg}=={ver} != {expected}"
            )
    return actual


def _parse_size_to_gib(token: str) -> float:
    s = token.strip().rstrip("*")
    m = re.match(r"^(\d+(?:\.\d+)?)([KMGT]?)$", s, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"Unparseable quota size token: {token!r}")
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit == "T":
        return val * 1024.0
    if unit == "G":
        return val
    if unit == "M":
        return val / 1024.0
    if unit == "K" or unit == "":
        return val / (1024.0 * 1024.0)
    raise ValueError(f"Unknown unit {unit!r} in {token!r}")


def parse_quota_s_free_gib(quota_stdout: str) -> float:
    """Parse `quota -s` output and return personal quota remaining in GiB (soft_limit - used)."""
    lines = [ln.strip() for ln in (quota_stdout or "").splitlines() if ln.strip()]
    best_remaining: Optional[float] = None
    size_pat = re.compile(r"^\d+(?:\.\d+)?[KMGT]?\*?$", flags=re.IGNORECASE)

    for ln in lines:
        low = ln.lower()
        if low.startswith("disk quotas") or low.startswith("filesystem"):
            continue
        toks = ln.split()
        # Either "[fs] used quota limit ..." or "used quota limit ..."
        if len(toks) >= 4 and size_pat.match(toks[1]) and size_pat.match(toks[2]):
            used_tok, soft_tok = toks[1], toks[2]
        elif len(toks) >= 3 and size_pat.match(toks[0]) and size_pat.match(toks[1]):
            used_tok, soft_tok = toks[0], toks[1]
        else:
            continue
        used_gib = _parse_size_to_gib(used_tok)
        soft_gib = _parse_size_to_gib(soft_tok)
        if soft_gib <= 0:
            continue
        rem = soft_gib - used_gib
        if best_remaining is None or rem < best_remaining:
            best_remaining = rem

    if best_remaining is None:
        raise PreflightGateError(
            "Unable to parse personal quota limit/usage from `quota -s` output; refusing to proceed."
        )
    return round(best_remaining, 3)


def _default_quota_s_fn() -> str:
    res = subprocess.run(["quota", "-s"], text=True, capture_output=True, check=False)
    if res.returncode != 0 and not res.stdout.strip():
        raise PreflightGateError(f"`quota -s` failed (rc={res.returncode}): {res.stderr.strip()}")
    return res.stdout


def check_shm_free_gib(
    shm_path: Path = Path("/dev/shm"),
    *,
    min_free_gib: float = 20.0,
    a7_merged_dir: Optional[Path] = Path("/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged"),
    a7_extra_gib: float = 51.0,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> dict[str, Any]:
    """Inbox #8 item 2: /dev/shm free >= 20 GiB (+ 51 GiB if A7 merged weights are missing and need remerge)."""
    usage = disk_usage_fn(shm_path)
    shm_free_gib = float(usage.free) / float(1024 ** 3)
    needs_a7_remerge = (a7_merged_dir is not None and not a7_merged_dir.is_dir())
    required_gib = float(min_free_gib) + (float(a7_extra_gib) if needs_a7_remerge else 0.0)
    if shm_free_gib < required_gib:
        raise PreflightGateError(
            f"Insufficient /dev/shm free space: {shm_free_gib:.2f} < {required_gib:.2f} GiB "
            f"(base={min_free_gib:.1f}G, needs_a7_remerge={needs_a7_remerge})"
        )
    return {
        "shm_free_gib": round(shm_free_gib, 3),
        "required_gib": round(required_gib, 3),
        "needs_a7_remerge": needs_a7_remerge,
    }


def check_disk_free_gib(
    target_path: Path,
    *,
    min_fs_free_gib: float = 15.0,
    min_quota_free_gib: float = 2.0,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
    quota_s_fn: Optional[Callable[[], str]] = _default_quota_s_fn,
) -> dict[str, float]:
    """Inbox #8 item 2: /data whole-filesystem free >= 15 GiB AND personal quota readable & >= 2 GiB."""
    usage = disk_usage_fn(target_path)
    fs_free_gib = float(usage.free) / float(1024 ** 3)
    if fs_free_gib < float(min_fs_free_gib):
        raise PreflightGateError(
            f"Insufficient /data filesystem free space: {fs_free_gib:.2f} < {min_fs_free_gib:.2f} GiB"
        )

    if quota_s_fn is None:
        raise PreflightGateError("Personal quota check function missing; refusing to skip quota check.")
    try:
        q_out = quota_s_fn()
    except PreflightGateError:
        raise
    except Exception as exc:
        raise PreflightGateError(f"Failed to read personal quota via `quota -s`: {exc}") from exc

    quota_free_gib = parse_quota_s_free_gib(q_out)
    if quota_free_gib < float(min_quota_free_gib):
        raise PreflightGateError(
            f"Insufficient personal /data quota remaining: {quota_free_gib:.2f} < {min_quota_free_gib:.2f} GiB"
        )

    return {
        "fs_free_gib": round(fs_free_gib, 3),
        "quota_free_gib": round(quota_free_gib, 3),
        "min_fs_free_gib": float(min_fs_free_gib),
        "min_quota_free_gib": float(min_quota_free_gib),
    }


def _default_nvidia_smi_query(query_args: Sequence[str]) -> str:
    res = subprocess.run(
        ["nvidia-smi", *query_args],
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        raise PreflightGateError(f"nvidia-smi failed (rc={res.returncode}): {res.stderr.strip()}")
    return res.stdout


def check_gpus_idle(
    *,
    expected_gpu_count: int = 8,
    max_mem_mib: int = 500,
    smi_query_fn: Callable[[Sequence[str]], str] = _default_nvidia_smi_query,
) -> dict[str, Any]:
    mem_out = smi_query_fn(("--query-gpu=index,memory.used", "--format=csv,noheader,nounits"))
    gpu_mem: list[tuple[int, int]] = []
    for line in mem_out.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 2:
            raise PreflightGateError(f"Unparseable nvidia-smi GPU memory line: {s!r}")
        gpu_mem.append((int(parts[0]), int(float(parts[1]))))

    if len(gpu_mem) < int(expected_gpu_count):
        raise PreflightGateError(
            f"Detected {len(gpu_mem)} GPUs, expected at least {expected_gpu_count}"
        )
    busy_mem = [(idx, mem) for idx, mem in gpu_mem if mem >= int(max_mem_mib)]
    if busy_mem:
        raise PreflightGateError(
            f"GPUs not idle (memory.used >= {max_mem_mib} MiB): {busy_mem}"
        )

    proc_out = smi_query_fn(("--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"))
    active_procs = [line.strip() for line in proc_out.splitlines() if line.strip()]
    if active_procs:
        raise PreflightGateError(
            f"Active GPU compute processes detected ({len(active_procs)}): {active_procs[:5]}"
        )
    return {
        "gpu_count": len(gpu_mem),
        "max_used_mib": max(m for _, m in gpu_mem),
        "active_compute_procs": 0,
    }


def check_student_weight_hashes(
    student_slugs: Sequence[str] = ("mistral_7b_v03", "qwen25_7b"),
    *,
    specs_override: Optional[Mapping[str, Any]] = None,
    hash_fn: Callable[[Path], str] = sha256_file,
) -> dict[str, Any]:
    specs = specs_override if specs_override is not None else build_student_family_specs()
    receipts: dict[str, Any] = {}
    for slug in student_slugs:
        sp = specs[slug]
        wdir = Path(sp.local_weight_dir)
        if not wdir.is_dir():
            raise PreflightGateError(f"Missing student weight directory for {slug}: {wdir}")
        checked = 0
        for fname, exp_sha in sorted(sp.locked_file_sha256.items()):
            fpath = wdir / fname
            if not fpath.is_file():
                raise PreflightGateError(f"Missing locked student weight file: {fpath}")
            got_sha = hash_fn(fpath)
            if got_sha != exp_sha:
                raise PreflightGateError(
                    f"Student weight SHA-256 mismatch on {slug}/{fname}: got {got_sha}, expected {exp_sha}"
                )
            checked += 1
        receipts[slug] = {"weight_dir": str(wdir), "files_verified": checked, "ok": True}
    return receipts


def check_official_constructors_and_tokenizers(
    *,
    base_dir: Optional[Path] = None,
    tokenizer_loader: Optional[Callable[[str], Any]] = None,
    dummy_client: Any = None,
) -> dict[str, Any]:
    """Inbox #6 item 6: construct official Qwen4HybridGrader, Qwen4GateJudge, and A7/A4/A1 tokenizers BEFORE GPU."""
    from training.t080_student_family_test.runner import build_official_qwen4_judges

    try:
        client = dummy_client
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key="EMPTY", base_url="http://127.0.0.1:1/v1")
        grader, gate_judge = build_official_qwen4_judges(
            qwen4_client=client, qwen4_model_name="qwen4-35b-a3b", semaphore_size=24
        )
    except Exception as exc:
        raise PreflightGateError(f"Official Qwen4 judge constructor check failed: {exc}") from exc

    teachers = build_t080_teachers()
    if tokenizer_loader is None:
        try:
            from transformers import AutoTokenizer

            def _load(path: str) -> Any:
                return AutoTokenizer.from_pretrained(path, trust_remote_code=False)

            tokenizer_loader = _load
        except Exception as exc:
            raise PreflightGateError(f"Failed to import AutoTokenizer: {exc}") from exc

    tok_ok: dict[str, str] = {}
    for tid, tsp in teachers.items():
        wpath = str(tsp.weight_path)
        if base_dir is not None and wpath.startswith(PRO5000_BASE):
            wpath = str(base_dir) + wpath[len(PRO5000_BASE) :]
        try:
            tok = tokenizer_loader(wpath)
            if not hasattr(tok, "apply_chat_template") or not hasattr(tok, "encode"):
                raise PreflightGateError(f"Tokenizer for {tid} missing apply_chat_template/encode")
            tok_ok[tid] = type(tok).__name__
        except Exception as exc:
            raise PreflightGateError(f"Failed to load tokenizer for teacher {tid} ({wpath}): {exc}") from exc

    return {
        "grader_class": type(grader).__name__,
        "gate_judge_class": type(gate_judge).__name__,
        "teacher_tokenizers": tok_ok,
        "ok": True,
    }


def run_all_pre_gpu_gates(
    *,
    base_dir: Path,
    out_json: Optional[Path] = None,
    min_shm_free_gib: float = 20.0,
    min_data_fs_free_gib: float = 15.0,
    min_data_quota_free_gib: float = 2.0,
    expected_gpu_count: int = 8,
    max_mem_mib: int = 500,
    check_weights: bool = True,
) -> dict[str, Any]:
    pkgs = check_grading_packages()
    shm = check_shm_free_gib(min_free_gib=min_shm_free_gib)
    disk = check_disk_free_gib(
        base_dir,
        min_fs_free_gib=min_data_fs_free_gib,
        min_quota_free_gib=min_data_quota_free_gib,
    )
    gpus = check_gpus_idle(expected_gpu_count=expected_gpu_count, max_mem_mib=max_mem_mib)
    weights: dict[str, Any] = {}
    if check_weights:
        weights["students"] = check_student_weight_hashes()
        weights["a7"] = ensure_a7_merged_ready_t075(base_dir=base_dir, allow_cpu_remerge=True)
        weights["qwen4"] = verify_qwen4_weight_lock(qwen4_dir=base_dir / "weights" / "Qwen4-35B-A3B")
        weights["a4_a1"] = verify_a4_and_a1_config_lock(
            a4_dir=base_dir / "weights" / "Eduardo-27b-3bbf17e",
            a1_dir=base_dir / "weights" / "Qwen3.6-27B",
        )
    constructors = check_official_constructors_and_tokenizers(base_dir=base_dir)

    receipt = {
        "status": "OK",
        "rc": 0,
        "grading_packages": pkgs,
        "shm": shm,
        "disk": disk,
        "gpus": gpus,
        "weights": weights,
        "constructors": constructors,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="T-080 hard-stop pre-GPU preflight gate")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--out-json", default="")
    parser.add_argument("--min-shm-free-gib", type=float, default=20.0)
    parser.add_argument("--min-data-fs-free-gib", type=float, default=15.0)
    parser.add_argument("--min-data-quota-free-gib", type=float, default=2.0)
    parser.add_argument("--expected-gpus", type=int, default=8)
    parser.add_argument("--max-gpu-mem-mib", type=int, default=500)
    args = parser.parse_args()

    try:
        receipt = run_all_pre_gpu_gates(
            base_dir=Path(args.base),
            out_json=Path(args.out_json) if args.out_json else None,
            min_shm_free_gib=args.min_shm_free_gib,
            min_data_fs_free_gib=args.min_data_fs_free_gib,
            min_data_quota_free_gib=args.min_data_quota_free_gib,
            expected_gpu_count=args.expected_gpus,
            max_mem_mib=args.max_gpu_mem_mib,
            check_weights=True,
        )
    except Exception as exc:
        print("status: PREFLIGHT_FAILED")
        print("rc: 1")
        print(f"error: {exc}")
        return 1

    print("status: PREFLIGHT_OK")
    print("rc: 0")
    print(f"shm_free_gib: {receipt['shm']['shm_free_gib']}")
    print(f"fs_free_gib: {receipt['disk']['fs_free_gib']}")
    print(f"quota_free_gib: {receipt['disk']['quota_free_gib']}")
    print(f"gpus_idle: {receipt['gpus']['gpu_count']} (max_mib={receipt['gpus']['max_used_mib']})")
    print(f"constructors_ok: {receipt['constructors']['ok']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
