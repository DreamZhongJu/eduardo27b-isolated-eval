"""T-084 Stage 1 read-only CPU preflight for Pro 5000 (Inbox #18 Item 6).

Extends v4_preflight.run_v4_preflight with:
1. Real teacher tokenizer turn-1 & turn-2 template check (enable_thinking=True vs False,
   EOS / <|im_end|> token ID, thinking-history retention; ZERO raw dataset text printed).
2. Real veRL v0.7.1 + EduardoAgentLoop import & signature check (no CPU stub fallback).
3. vllm-qwen4 environment check (read-only version probe).
4. Training pool 1,080 author-single groups + deterministic 32-group manifest SHA-256.
5. /dev/shm & /data disk/quota headroom + read-only nvidia-smi idle GPUs snapshot.
"""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from .v4_config import (
    DEFAULT_BASE_DIR,
    DEFAULT_JUDGE_WEIGHT_DIR,
    DEFAULT_QWEN4_VLLM_ENV,
    DEFAULT_STUDENT_WEIGHT_DIR,
    DEFAULT_TEACHER_WEIGHT_DIR,
)
from .v4_preflight import run_v4_preflight
from .v4_stage1_pool_and_clients import (
    POOL_SHUFFLE_SEED,
    load_author_single_pool,
    slice_pool_groups,
)


def inspect_teacher_tokenizer_readonly(
    teacher_dir: Path,
    *,
    tokenizer_obj: Any | None = None,
) -> dict[str, Any]:
    """Load real teacher tokenizer on CPU (zero GPU) and verify turn-1/turn-2 template & EOS."""
    try:
        if tokenizer_obj is None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(
                str(teacher_dir),
                trust_remote_code=True,
                local_files_only=True,
            )
        else:
            tok = tokenizer_obj

        turn1_msgs = [
            {"role": "system", "content": "You are a tutor."},
            {"role": "user", "content": "Help me solve x + 2 = 5."},
        ]
        turn2_msgs = turn1_msgs + [
            {"role": "assistant", "content": "<think>Step one plan.</think>What isolates x?"},
            {"role": "user", "content": "Subtract 2."},
        ]

        t1_think_str = tok.apply_chat_template(
            turn1_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        t1_nothink_str = tok.apply_chat_template(
            turn1_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        t2_think_str = tok.apply_chat_template(
            turn2_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        t1_ids = tok.apply_chat_template(
            turn1_msgs, tokenize=True, add_generation_prompt=True, enable_thinking=True
        )
        t2_ids = tok.apply_chat_template(
            turn2_msgs, tokenize=True, add_generation_prompt=True, enable_thinking=True
        )
        if isinstance(t1_ids, dict):
            t1_ids = t1_ids["input_ids"]
        if isinstance(t2_ids, dict):
            t2_ids = t2_ids["input_ids"]
        if isinstance(t1_ids, list) and t1_ids and isinstance(t1_ids[0], list):
            t1_ids = t1_ids[0]
        if isinstance(t2_ids, list) and t2_ids and isinstance(t2_ids[0], list):
            t2_ids = t2_ids[0]

        vocab_fn = getattr(tok, "convert_tokens_to_ids", None)
        im_end_id = vocab_fn("<|im_end|>") if callable(vocab_fn) else None
        eos_tok = getattr(tok, "eos_token", None)
        eos_id = getattr(tok, "eos_token_id", None)
        think_probe_ids = tok.encode("<think>plan</think>hi", add_special_tokens=False)
        think_probe_decoded = tok.decode(think_probe_ids, skip_special_tokens=True)

        return {
            "ok": True,
            "tokenizer_class": type(tok).__name__,
            "eos_token": eos_tok,
            "eos_token_id": eos_id,
            "im_end_token_id": im_end_id,
            "turn1_token_len": len(t1_ids),
            "turn2_token_len": len(t2_ids),
            "turn1_has_think_marker": "<think>" in str(t1_think_str),
            "enable_thinking_changes_render": str(t1_think_str) != str(t1_nothink_str),
            "turn2_retains_prior_think_in_template": "Step one plan." in str(t2_think_str),
            "think_tags_survive_skip_special_tokens": ("<think>" in str(think_probe_decoded) and "</think>" in str(think_probe_decoded)),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def inspect_real_verl_loop_readonly() -> dict[str, Any]:
    """Verify real installed veRL v0.7.1 and unmodified EduardoAgentLoop (zero stub fallback)."""
    try:
        verl_ver = importlib_metadata.version("verl")
    except importlib_metadata.PackageNotFoundError:
        verl_ver = None

    try:
        import verl
        from verl.experimental.agent_loop.agent_loop import AgentLoopBase, DictConfigWrap
        from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
        from verl.interactions.utils.interaction_registry import initialize_interactions_from_config
        from eduardo.eduardo_agent_loop import EduardoAgentLoop

        is_real_file = bool(getattr(verl, "__file__", None))
        base_params = list(inspect.signature(AgentLoopBase.__init__).parameters.keys())
        req_params = ("trainer_config", "server_manager", "tokenizer", "processor", "dataset_cls", "data_config")
        sig_ok = all(p in base_params for p in req_params)
        mro_ok = issubclass(EduardoAgentLoop, ToolAgentLoop) and issubclass(ToolAgentLoop, AgentLoopBase)
        ok = is_real_file and sig_ok and mro_ok and (verl_ver == "0.7.1")
        return {
            "ok": ok,
            "verl_version": verl_ver,
            "verl_file_present": is_real_file,
            "agent_loop_base_sig_ok": sig_ok,
            "eduardo_agent_loop_mro_ok": mro_ok,
            "dict_config_wrap_ok": DictConfigWrap is not None,
            "interaction_registry_ok": callable(initialize_interactions_from_config),
        }
    except Exception as exc:
        return {
            "ok": False,
            "verl_version": verl_ver,
            "error": f"{type(exc).__name__}: {exc}",
        }


def inspect_vllm_qwen4_env_readonly(qwen4_env_dir: Path) -> dict[str, Any]:
    py = Path(qwen4_env_dir) / "bin" / "python"
    if not py.is_file():
        return {"ok": False, "python": str(py), "error": "missing_vllm_qwen4_python"}
    try:
        out = subprocess.check_output(
            [str(py), "-B", "-c", "import importlib.metadata as m; print(m.version('vllm'))"],
            text=True,
            timeout=20,
        ).strip()
        return {"ok": True, "python": str(py), "vllm_version": out}
    except Exception as exc:
        return {"ok": False, "python": str(py), "error": f"{type(exc).__name__}: {exc}"}


def inspect_idle_gpus_readonly() -> dict[str, Any]:
    """Two-snapshot read-only nvidia-smi idle check (mirrors T-048)."""
    try:
        def _snap() -> dict[int, dict[str, int]]:
            gpu_csv = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=15,
            )
            app_csv = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=15,
            )
            by_uuid: dict[str, int] = {}
            res: dict[int, dict[str, int]] = {}
            for ln in gpu_csv.strip().splitlines():
                if not ln.strip():
                    continue
                idx_s, uuid, used_s, tot_s = [p.strip() for p in ln.split(",")]
                idx = int(idx_s)
                by_uuid[uuid] = idx
                res[idx] = {"used_mib": int(used_s), "total_mib": int(tot_s), "apps": 0}
            for ln in app_csv.strip().splitlines():
                if not ln.strip():
                    continue
                u = ln.split(",")[0].strip()
                if u in by_uuid:
                    res[by_uuid[u]]["apps"] += 1
            return res

        s1 = _snap()
        time.sleep(0.5)
        s2 = _snap()
        gpus: list[dict[str, Any]] = []
        idle_ids: list[int] = []
        for idx in sorted(set(s1) & set(s2)):
            a, b = s1[idx], s2[idx]
            idle = a["apps"] == 0 and b["apps"] == 0 and a["used_mib"] < 500 and b["used_mib"] < 500
            if idle:
                idle_ids.append(idx)
            gpus.append(
                {
                    "index": idx,
                    "used_mib": max(a["used_mib"], b["used_mib"]),
                    "total_mib": min(a["total_mib"], b["total_mib"]),
                    "apps": max(a["apps"], b["apps"]),
                    "idle": idle,
                }
            )
        return {
            "available": True,
            "gpu_count": len(gpus),
            "idle_gpus": idle_ids,
            "idle_gpu_count": len(idle_ids),
            "gpus": gpus,
        }
    except Exception as exc:
        return {"available": False, "idle_gpus": [], "idle_gpu_count": 0, "error": f"{type(exc).__name__}: {exc}"}


def run_stage1_preflight(
    base_dir: Path,
    *,
    teacher_model_dir: Path | None = None,
    judge_model_dir: Path | None = None,
    student_model_dir: Path | None = None,
    qwen4_env_dir: Path | None = None,
    pool_ids_path: Path | None = None,
    t023_path: Path | None = None,
    expected_author_single: int | None = 1080,
    first_n: int = 32,
    tokenizer_obj: Any | None = None,
    check_gpu: bool = True,
) -> dict[str, Any]:
    t_dir = Path(teacher_model_dir or DEFAULT_TEACHER_WEIGHT_DIR)
    j_dir = Path(judge_model_dir or (Path(base_dir) / "weights" / "Qwen4-35B-A3B"))
    s_dir = Path(student_model_dir or (Path(base_dir) / "weights" / "Meta-Llama-3.1-8B-Instruct"))
    q4_env = Path(qwen4_env_dir or (Path(base_dir) / "envs" / "vllm-qwen4"))

    base_res = run_v4_preflight(
        Path(base_dir),
        teacher_model_dir=t_dir,
        judge_model_dir=j_dir,
        student_model_dir=s_dir,
    )
    tok_res = inspect_teacher_tokenizer_readonly(t_dir, tokenizer_obj=tokenizer_obj)
    verl_res = inspect_real_verl_loop_readonly()
    q4_env_res = inspect_vllm_qwen4_env_readonly(q4_env)

    try:
        ordered, pool_manifest = load_author_single_pool(
            Path(base_dir),
            pool_ids_path=pool_ids_path,
            t023_path=t023_path,
            seed=POOL_SHUFFLE_SEED,
            expected_author_single=expected_author_single,
        )
        _, first_manifest = slice_pool_groups(ordered, count=min(first_n, len(ordered)), offset=0)
        pool_res = {
            "ok": True,
            "seed": POOL_SHUFFLE_SEED,
            "whitelist_count": pool_manifest["whitelist_count"],
            "matched_whitelist": pool_manifest["matched_whitelist"],
            "total_author_single": pool_manifest["total_author_single"],
            "pool_manifest_sha256": pool_manifest["pool_manifest_sha256"],
            "first_n": first_manifest["count"],
            "first_n_manifest_sha256": first_manifest["slice_manifest_sha256"],
            "first_n_source_ids": [e["source_id"] for e in first_manifest["entries"]],
        }
    except Exception as exc:
        pool_res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    gpu_res = inspect_idle_gpus_readonly() if check_gpu else {"available": False, "idle_gpus": [], "idle_gpu_count": 0}

    all_ok = (
        base_res["env_status"] == "OK"
        and base_res["weights_status"] == "OK"
        and tok_res.get("ok", False)
        and verl_res.get("ok", False)
        and q4_env_res.get("ok", False)
        and pool_res.get("ok", False)
    )
    return {
        "overall_status": "STAGE1_PREFLIGHT_OK" if all_ok else "STAGE1_PREFLIGHT_CHECK_NEEDS_REVIEW",
        "rc": 0 if all_ok else 2,
        "base_preflight": base_res,
        "teacher_tokenizer": tok_res,
        "verl_real_loop": verl_res,
        "vllm_qwen4_env": q4_env_res,
        "pool_sampling": pool_res,
        "gpu_snapshot": gpu_res,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-084 Stage 1 Pro 5000 read-only CPU preflight")
    parser.add_argument("--base", default=DEFAULT_BASE_DIR)
    parser.add_argument("--teacher-model-dir", default=DEFAULT_TEACHER_WEIGHT_DIR)
    parser.add_argument("--judge-model-dir", default=DEFAULT_JUDGE_WEIGHT_DIR)
    parser.add_argument("--student-model-dir", default=DEFAULT_STUDENT_WEIGHT_DIR)
    parser.add_argument("--qwen4-env-dir", default=DEFAULT_QWEN4_VLLM_ENV)
    parser.add_argument("--first-n", type=int, default=32)
    args = parser.parse_args(argv)

    res = run_stage1_preflight(
        Path(args.base),
        teacher_model_dir=Path(args.teacher_model_dir),
        judge_model_dir=Path(args.judge_model_dir),
        student_model_dir=Path(args.student_model_dir),
        qwen4_env_dir=Path(args.qwen4_env_dir),
        first_n=args.first_n,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"status: {res['overall_status']}")
    print(f"rc: {res['rc']}")
    print("calls: 0")
    print("failures: 0")
    print(f"env_status: {res['base_preflight']['env_status']}")
    print(f"weights_status: {res['base_preflight']['weights_status']}")
    print(f"teacher_tokenizer_ok: {res['teacher_tokenizer'].get('ok')}")
    print(f"verl_real_ok: {res['verl_real_loop'].get('ok')}")
    print(f"vllm_qwen4_ok: {res['vllm_qwen4_env'].get('ok')}")
    print(f"pool_1080_ok: {res['pool_sampling'].get('ok')}")
    print(f"first32_sha256: {res['pool_sampling'].get('first_n_manifest_sha256')}")
    print(f"idle_gpu_count: {res['gpu_snapshot'].get('idle_gpu_count')}")
    return int(res["rc"])


if __name__ == "__main__":
    sys.exit(main())
