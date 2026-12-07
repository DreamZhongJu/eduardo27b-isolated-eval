"""Verify 3 4B model weights (Qwen3.5-4B base, Repro-A step_100, Route A-2 step_100) and vLLM smoke."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional, Sequence
import urllib.request

from training.cs_bsp_t051.prompts_and_protocol import split_teacher_thinking_and_visible

EXPECTED_REPRO_A_PREFIX = "35435951"
EXPECTED_ROUTE_A2_SHA256 = (
    "5d7f39b440719a784fd4807cc06fe42e82b9df5c8df43670af75be2889d4cfa2"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_size_bytes(d: Path) -> int:
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())


def verify_or_download_base_4b(
    *,
    candidates: Sequence[Path],
    download_target: Path,
) -> dict[str, Any]:
    """Locate Qwen3.5-4B base weights or download from hf-mirror to /dev/shm."""
    found: Optional[Path] = None
    for c in candidates:
        if c.is_dir() and (c / "config.json").is_file() and list(c.glob("*.safetensors")):
            found = c
            break

    downloaded = False
    if found is None:
        download_target.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["HF_ENDPOINT"] = "https://hf-mirror.com"
        env["HF_HUB_DISABLE_XET"] = "1"
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="Qwen/Qwen3.5-4B",
            local_dir=str(download_target),
            endpoint="https://hf-mirror.com",
        )
        found = download_target
        downloaded = True

    shards = sorted(found.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"No safetensors shards found in Qwen3.5-4B dir: {found}")
    shard_hashes = {s.name: sha256_file(s) for s in shards}
    return {
        "path": str(found),
        "downloaded": downloaded,
        "size_bytes": _dir_size_bytes(found),
        "shard_sha256": shard_hashes,
    }


def verify_exported_4b(
    model_dir: Path,
    *,
    expected_prefix: Optional[str] = None,
    expected_full: Optional[str] = None,
) -> dict[str, Any]:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Missing exported 4B dir: {model_dir}")
    st = model_dir / "model.safetensors"
    if not st.is_file():
        raise FileNotFoundError(f"Missing model.safetensors in {model_dir}")
    digest = sha256_file(st)
    if expected_full and digest != expected_full.lower():
        raise ValueError(
            f"SHA-256 mismatch for {st}: got {digest}, expected {expected_full}"
        )
    if expected_prefix and not digest.startswith(expected_prefix.lower()):
        raise ValueError(
            f"SHA-256 prefix mismatch for {st}: got {digest}, expected prefix {expected_prefix}"
        )
    # Also cross-check export_step100_sha256.txt if present
    sha_txt = model_dir / "export_step100_sha256.txt"
    sha_txt_ok: Optional[bool] = None
    if sha_txt.is_file():
        recorded = None
        for ln in sha_txt.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2 and parts[1].endswith("model.safetensors"):
                recorded = parts[0].lower()
                break
        if recorded is not None:
            sha_txt_ok = recorded == digest
            if not sha_txt_ok:
                raise ValueError(
                    f"model.safetensors digest {digest} != export_step100_sha256.txt {recorded}"
                )
    return {
        "path": str(model_dir),
        "size_bytes": _dir_size_bytes(model_dir),
        "model_safetensors_sha256": digest,
        "sha_txt_ok": sha_txt_ok,
    }


def evaluate_vllm_smoke_reply(content: str, reasoning_content: str = "") -> tuple[bool, bool]:
    """Verify Qwen3.5 thinking closure (with or without opening <think>) and non-empty visible reply."""
    raw = str(content or "")
    reasoning = str(reasoning_content or "").strip()
    if reasoning:
        vis = raw.strip()
        return True, bool(vis)
    sp = split_teacher_thinking_and_visible(raw, assume_thinking=True)
    has_closed_think = (not bool(sp["unterminated_think"])) and bool(str(sp["thinking"]).strip())
    has_nonempty_vis = bool(str(sp["visible_clean"]).strip())
    return has_closed_think, has_nonempty_vis


def run_vllm_smoke_check(api_base: str, model_name: str) -> dict[str, Any]:
    """Verify the 2-step SFT smoke checkpoint serves via vLLM and emits closed thinking + reply."""
    url = f"{api_base.rstrip('/')}/chat/completions"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    prompts = [
        "A student says: I have 3x + 5 = 20 and I am not sure what to do first.",
        "A student says: I got x = 5, so 3(5) + 5 = 20. Is that right?",
    ]
    n_ok = 0
    n_has_think = 0
    n_nonempty_vis = 0
    for p in prompts:
        payload = json.dumps(
            {
                "model": model_name,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a math tutor. Guide the student step by step.",
                    },
                    {"role": "user", "content": p},
                ],
                "temperature": 0.6,
                "max_tokens": 1024,
                "chat_template_kwargs": {"enable_thinking": True},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        )
        with opener.open(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or "")
        n_ok += 1
        has_think, has_vis = evaluate_vllm_smoke_reply(content, reasoning)
        if has_think:
            n_has_think += 1
        if has_vis:
            n_nonempty_vis += 1
    return {
        "n_prompts": len(prompts),
        "n_ok": n_ok,
        "n_has_think": n_has_think,
        "n_nonempty_vis": n_nonempty_vis,
        "vllm_smoke_ok": (
            n_ok == len(prompts)
            and n_has_think == len(prompts)
            and n_nonempty_vis == len(prompts)
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-052 weight verifier & vLLM smoke check")
    ap.add_argument("--mode", choices=("verify-weights", "vllm-smoke"), required=True)
    ap.add_argument("--base", type=str, default="/data/users/zhujie/bzhang/a_group_pro5000")
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--api-base", type=str, default="")
    ap.add_argument("--model-name", type=str, default="cs-bsp-4b-smoke")
    args = ap.parse_args(argv)

    if args.mode == "verify-weights":
        base = Path(args.base)
        base_4b = verify_or_download_base_4b(
            candidates=[
                Path("/data/models/Qwen3.5-4B"),
                base / "models" / "Qwen3.5-4B",
                Path("/dev/shm/zhujie_a_group/Qwen3.5-4B"),
            ],
            download_target=Path("/dev/shm/zhujie_a_group/Qwen3.5-4B"),
        )
        repro_a = verify_exported_4b(
            base / "runs" / "stage3_formal_20261121_144311" / "exports" / "step_100",
            expected_prefix=EXPECTED_REPRO_A_PREFIX,
        )
        route_a2 = verify_exported_4b(
            base / "runs" / "t035_stage4_formal_20261130_164515" / "exports" / "step_100",
            expected_full=EXPECTED_ROUTE_A2_SHA256,
        )
        res = {
            "base_4b": base_4b,
            "repro_a": repro_a,
            "route_a2": route_a2,
            "weights_ok": True,
        }
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"base_4b_path: {base_4b['path']}")
        print(f"repro_a_sha256: {repro_a['model_safetensors_sha256']}")
        print(f"route_a2_sha256: {route_a2['model_safetensors_sha256']}")
        print("weights_verified: True")
        return 0

    smoke = run_vllm_smoke_check(args.api_base, args.model_name)
    Path(args.out_json).write_text(json.dumps(smoke, indent=2), encoding="utf-8")
    print(f"vllm_smoke_ok: {smoke['vllm_smoke_ok']}")
    return 0 if smoke["vllm_smoke_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
