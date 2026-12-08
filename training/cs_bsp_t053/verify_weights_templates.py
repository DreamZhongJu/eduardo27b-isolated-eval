"""T-053 stage-1 preflight: weight SHA-256 + chat-template isomorphism (CPU, aggregate output only).

Checks, in this order:
  1. Eduardo-27B directory against the T-022 pinned 9-file size + SHA-256 table.
  2. Qwen3.6-27B directory file sizes + SHA-256 (compared with a pinned manifest when given,
     otherwise a manifest is written so the next run can pin it).
  3. chat-template isomorphism: the same probe conversation is rendered by both tokenizers with
     ``enable_thinking=True`` / ``False``; only hashes, lengths and boolean flags are reported,
     never the rendered text.

No problem text, answer or dialogue is read or printed: the probe uses sentinel strings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SENTINEL_PROBLEM = "__T053_SENTINEL_PROBLEM__"
SENTINEL_OPENING = "__T053_SENTINEL_OPENING__"
SENTINEL_REPLY = "__T053_SENTINEL_STUDENT_REPLY__"
USER_MARKER = "<|im_start|>user"
THINK_OPEN = "<think>"
HASHED_SUFFIXES = (".safetensors", ".json", ".jinja", ".txt", ".model")


def _guard(paths: Sequence[Any]) -> None:
    from training.cs_bsp_t051.prompts_and_protocol import assert_no_forbidden_test_paths

    assert_no_forbidden_test_paths(list(paths))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _text_digest(s: str) -> dict[str, Any]:
    return {
        "sha256": hashlib.sha256(s.encode("utf-8")).hexdigest(),
        "chars": len(s),
    }


def verify_model_dir(
    path: Path,
    *,
    pinned: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Hash every model file of ``path``; compare against ``pinned`` when provided."""
    if not path.is_dir():
        return {"status": "MISSING", "dir": str(path), "n_files": 0, "issues": ["DIR_MISSING"]}
    entries: dict[str, dict[str, Any]] = {}
    issues: list[str] = []
    t0 = time.monotonic()
    for f in sorted(p for p in path.iterdir() if p.is_file()):
        if not f.name.endswith(HASHED_SUFFIXES):
            continue
        entries[f.name] = {"size": f.stat().st_size, "sha256": sha256_file(f)}
    elapsed = round(time.monotonic() - t0, 2)

    if pinned is None:
        status = "UNPINNED_MANIFEST_WRITTEN"
    else:
        for name, exp in sorted(pinned.items()):
            got = entries.get(name)
            if got is None:
                issues.append(f"{name}:MISSING")
            elif int(got["size"]) != int(exp["size"]):
                issues.append(f"{name}:SIZE_MISMATCH")
            elif str(got["sha256"]) != str(exp["sha256"]):
                issues.append(f"{name}:SHA_MISMATCH")
        extra = sorted(set(entries) - set(pinned))
        status = "PINNED_VERIFIED" if not issues else "PINNED_MISMATCH"
        if extra:
            issues.extend(f"{n}:UNEXPECTED" for n in extra)
            status = "PINNED_MISMATCH"
    return {
        "status": status,
        "dir": str(path),
        "n_files": len(entries),
        "total_bytes": sum(int(e["size"]) for e in entries.values()),
        "hash_elapsed_s": elapsed,
        "issues": issues,
        "files": entries,
    }


def render_user_turn_delta(tokenizer: Any, teacher_sys: str, student_reply: str) -> str:
    """Local copy of the eval-loop delta renderer (system-prefix slicing, generation prompt on)."""
    probe = str(
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": teacher_sys},
                {"role": "user", "content": SENTINEL_OPENING},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )
    )
    if USER_MARKER not in probe:
        raise RuntimeError("unexpected chat template: missing <|im_start|>user")
    sys_prefix = probe.split(USER_MARKER, 1)[0]
    full = str(
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": teacher_sys},
                {"role": "user", "content": student_reply},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    )
    if not full.startswith(sys_prefix):
        raise RuntimeError("unexpected chat template system prefix mismatch")
    delta = full[len(sys_prefix):]
    if not delta.startswith(USER_MARKER):
        raise RuntimeError("unexpected user turn delta prefix")
    return delta


def probe_render(tokenizer: Any, teacher_sys: str) -> dict[str, Any]:
    """Render the probe conversation; return hashes/lengths/flags only (never the text)."""
    msgs = [
        {"role": "system", "content": teacher_sys},
        {"role": "user", "content": SENTINEL_OPENING},
    ]
    initial = str(
        tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
    )
    initial_nothink = str(
        tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    )
    delta = render_user_turn_delta(tokenizer, teacher_sys, SENTINEL_REPLY)
    gen_prefix = initial[len(str(
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    )):]
    return {
        "initial": _text_digest(initial),
        "initial_nothink": _text_digest(initial_nothink),
        "delta": _text_digest(delta),
        "initial_tokens": len(tokenizer.encode(initial, add_special_tokens=False)),
        "delta_tokens": len(tokenizer.encode(delta, add_special_tokens=False)),
        "enable_thinking_changes_initial": initial != initial_nothink,
        "gen_prefix_has_think_open": THINK_OPEN in gen_prefix,
        "delta_ends_with_think_open": delta.rstrip().endswith(THINK_OPEN),
        "initial_contains_system_sentinel": SENTINEL_PROBLEM in initial,
        "initial_contains_opening_sentinel": SENTINEL_OPENING in initial,
        "delta_contains_reply_sentinel": SENTINEL_REPLY in delta,
    }


def compare_probes(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "initial_identical": a["initial"]["sha256"] == b["initial"]["sha256"],
        "delta_identical": a["delta"]["sha256"] == b["delta"]["sha256"],
        "initial_tokens_equal": a["initial_tokens"] == b["initial_tokens"],
        "delta_tokens_equal": a["delta_tokens"] == b["delta_tokens"],
        "enable_thinking_honored_a": bool(a["enable_thinking_changes_initial"]),
        "enable_thinking_honored_b": bool(b["enable_thinking_changes_initial"]),
        "think_open_in_gen_prefix_a": bool(a["gen_prefix_has_think_open"]),
        "think_open_in_gen_prefix_b": bool(b["gen_prefix_has_think_open"]),
        "sentinel_leak_a": bool(a["initial_contains_system_sentinel"]) and bool(a["initial_contains_opening_sentinel"]),
        "sentinel_leak_b": bool(b["initial_contains_system_sentinel"]) and bool(b["initial_contains_opening_sentinel"]),
    }


def check_eval_loop_delta_parity(tokenizer: Any, teacher_sys: str, local_delta: str) -> str:
    """Compare our local delta renderer with the one the eval loop actually calls."""
    try:
        from training.headroom_test.headroom_runner import render_user_turn_delta_for_system
    except Exception as exc:  # pragma: no cover - import environment dependent
        return f"SKIPPED_IMPORT({type(exc).__name__})"
    try:
        real = render_user_turn_delta_for_system(
            tokenizer, teacher_sys, SENTINEL_REPLY, enable_thinking=True
        )
    except Exception as exc:
        return f"ERROR({type(exc).__name__})"
    return "MATCH" if real == local_delta else "MISMATCH"


def load_teacher_sys(prompt_file: Optional[str]) -> str:
    if prompt_file:
        raw = Path(prompt_file).read_text(encoding="utf-8")
        if "{problem}" not in raw:
            raise ValueError("teacher prompt file lacks {problem}")
        return raw.format(problem=SENTINEL_PROBLEM)
    return "\n".join([f"line {i} {{problem}}" if i == 0 else f"line {i}" for i in range(21)]).format(
        problem=SENTINEL_PROBLEM
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="T-053 weight SHA-256 + chat-template isomorphism preflight")
    ap.add_argument("--qwen-dir", required=True)
    ap.add_argument("--eduardo-dir", default="/dev/shm/zhujie_a_group/Eduardo-27b-3bbf17e")
    ap.add_argument("--qwen-manifest", default="")
    ap.add_argument("--teacher-prompt-file", default="")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    qwen_dir = Path(a.qwen_dir)
    edu_dir = Path(a.eduardo_dir)
    out_json = Path(a.out_json)
    _guard([qwen_dir, edu_dir, out_json, a.qwen_manifest or None, a.teacher_prompt_file or None])

    from training.headroom_test.eduardo27b_weights import verify_eduardo27b_dir

    edu = verify_eduardo27b_dir(edu_dir)
    pinned = None
    if a.qwen_manifest:
        pinned = json.loads(Path(a.qwen_manifest).read_text(encoding="utf-8")).get("files")
    qwen = verify_model_dir(qwen_dir, pinned=pinned)

    from transformers import AutoTokenizer

    teacher_sys = load_teacher_sys(a.teacher_prompt_file or None)
    tok_qwen = AutoTokenizer.from_pretrained(str(qwen_dir), local_files_only=True, trust_remote_code=False)
    tok_edu = AutoTokenizer.from_pretrained(str(edu_dir), local_files_only=True, trust_remote_code=False)
    probe_qwen = probe_render(tok_qwen, teacher_sys)
    probe_edu = probe_render(tok_edu, teacher_sys)
    cmp = compare_probes(probe_qwen, probe_edu)
    delta_parity = check_eval_loop_delta_parity(tok_qwen, teacher_sys, render_user_turn_delta(tok_qwen, teacher_sys, SENTINEL_REPLY))
    delta_parity_edu = check_eval_loop_delta_parity(tok_edu, teacher_sys, render_user_turn_delta(tok_edu, teacher_sys, SENTINEL_REPLY))

    ok = (
        edu["status"] == "PRESENT_VERIFIED"
        and qwen["status"] in ("PINNED_VERIFIED", "UNPINNED_MANIFEST_WRITTEN")
        and delta_parity == "MATCH"
        and delta_parity_edu == "MATCH"
        and cmp["sentinel_leak_a"]
        and cmp["sentinel_leak_b"]
    )
    summary = {
        "eduardo27b": {k: v for k, v in edu.items() if k != "verified"},
        "qwen27b": qwen,
        "probe_qwen": probe_qwen,
        "probe_eduardo": probe_edu,
        "template_compare": cmp,
        "eval_loop_delta_parity_qwen": delta_parity,
        "eval_loop_delta_parity_eduardo": delta_parity_edu,
        "preflight_ok": bool(ok),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out_json, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, sort_keys=True)

    print("status: DONE" if ok else "status: FAILED")
    print("rc: 0" if ok else "rc: 2")
    print("calls: 0")
    print("failures: 0")
    print(f"eduardo27b_status: {edu['status']}")
    print(f"eduardo27b_verified: {edu['verified_count']}/{edu['total_expected']}")
    print(f"qwen27b_status: {qwen['status']}")
    print(f"qwen27b_files: {qwen['n_files']}")
    print(f"qwen27b_total_bytes: {qwen['total_bytes']}")
    print(f"template_initial_identical: {cmp['initial_identical']}")
    print(f"template_delta_identical: {cmp['delta_identical']}")
    print(f"enable_thinking_honored_qwen: {cmp['enable_thinking_honored_a']}")
    print(f"enable_thinking_honored_eduardo: {cmp['enable_thinking_honored_b']}")
    print(f"think_open_in_gen_prefix_qwen: {cmp['think_open_in_gen_prefix_a']}")
    print(f"think_open_in_gen_prefix_eduardo: {cmp['think_open_in_gen_prefix_b']}")
    print(f"eval_loop_delta_parity_qwen: {delta_parity}")
    print(f"eval_loop_delta_parity_eduardo: {delta_parity_edu}")
    print(f"preflight_ok: {bool(ok)}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
