"""T-053 Stage 2 post-merge, pre-Dev-100 Hard Gates A & B (Inbox item 7.3).

Subcommands:
  gate-a       CPU static safetensors audit of merged model vs base Qwen3.6-27B:
                 * merged keys == base keys minus exactly 15 mtp.* keys (0 extra, 0 non-mtp missing)
                 * all 333 model.visual.* keys present
                 * every non-LoRA tensor byte-for-byte identical to base
                 * every merged tensor zero NaN / zero Inf
                 * LoRA target weights actually updated
  gate-b-gen   Run vLLM TP=2 on 16 deterministic held-out val prompts (0 Dev-100 contact)
               and record aggregate think_closed & nonempty_visible counts only (zero text logged).
  gate-b-judge Compare merged vs base Gate B counts against the exact Inbox item 7.3 stop rule.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


def _collect_safetensors_key_map(model_dir: Path) -> dict[str, Path]:
    """Map every tensor key in ``model_dir`` to its safetensors shard path."""
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = data.get("weight_map") or {}
        if not wmap:
            raise ValueError(f"empty weight_map in {idx_path}")
        return {str(k): model_dir / str(v) for k, v in wmap.items()}
    single = model_dir / "model.safetensors"
    if single.is_file():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {str(k): single for k in f.keys()}
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no safetensors files found in {model_dir}")
    from safetensors import safe_open

    out: dict[str, Path] = {}
    for sp in shards:
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[str(k)] = sp
    return out


def resolve_lora_weight_keys(
    adapter_dir: Path,
    merged_keys: set[str],
) -> set[str]:
    """Resolve the exact weight tensor keys modified by the PEFT LoRA adapter."""
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing adapter_config.json at {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    targets = cfg.get("target_modules") or []
    if isinstance(targets, str):
        targets = [targets]
    out: set[str] = set()
    for t in targets:
        cand = f"{t}.weight"
        if cand in merged_keys:
            out.add(cand)
        else:
            # Handle suffix-style target_modules (e.g. "q_proj") excluding visual layers
            for k in merged_keys:
                if k.endswith(f".{t}.weight") and ".visual." not in k and not k.startswith("model.visual."):
                    out.add(k)
    return out


def verify_merged_safetensors_static(
    *,
    base_dir: Path,
    merged_dir: Path,
    adapter_dir: Path,
    expected_missing_mtp: int = 15,
    expected_visual_keys: int = 333,
) -> dict[str, Any]:
    """Hard Gate A: pure-CPU static key, visual, byte-exact non-LoRA, and zero-NaN/Inf audit."""
    import torch
    from safetensors import safe_open

    t0 = time.monotonic()
    base_map = _collect_safetensors_key_map(base_dir)
    merged_map = _collect_safetensors_key_map(merged_dir)

    base_keys = set(base_map.keys())
    merged_keys = set(merged_map.keys())
    missing_keys = sorted(base_keys - merged_keys)
    extra_keys = sorted(merged_keys - base_keys)
    missing_mtp = [k for k in missing_keys if k.startswith("mtp.")]
    missing_non_mtp = [k for k in missing_keys if not k.startswith("mtp.")]
    visual_keys_base = sorted(
        k for k in base_keys if k.startswith("model.visual.") or ".visual." in k
    )
    visual_keys_merged = sorted(
        k for k in merged_keys if k.startswith("model.visual.") or ".visual." in k
    )

    lora_weight_keys = resolve_lora_weight_keys(adapter_dir, merged_keys)

    # Group merged keys by (merged_shard, base_shard) so each shard handle is reused cleanly
    by_shard_pair: dict[tuple[Path, Path], list[str]] = defaultdict(list)
    for k in sorted(merged_keys):
        if k in base_map:
            by_shard_pair[(merged_map[k], base_map[k])].append(k)

    n_nan_inf = 0
    nan_inf_keys: list[str] = []
    n_non_lora_checked = 0
    n_non_lora_mismatch = 0
    non_lora_mismatch_sample: list[str] = []
    n_lora_checked = 0
    n_lora_changed = 0
    lora_max_abs = 0.0
    lora_rms_vals: list[float] = []

    for (m_shard, b_shard), keys in sorted(by_shard_pair.items()):
        with safe_open(str(m_shard), framework="pt", device="cpu") as fm:
            with safe_open(str(b_shard), framework="pt", device="cpu") as fb:
                for k in keys:
                    tm = fm.get_tensor(k)
                    if tm.is_floating_point():
                        if bool(torch.isnan(tm).any().item()) or bool(torch.isinf(tm).any().item()):
                            n_nan_inf += 1
                            if len(nan_inf_keys) < 10:
                                nan_inf_keys.append(k)
                    tb = fb.get_tensor(k)
                    if k in lora_weight_keys:
                        n_lora_checked += 1
                        if tm.shape != tb.shape or tm.dtype != tb.dtype:
                            n_non_lora_mismatch += 1
                            if len(non_lora_mismatch_sample) < 10:
                                non_lora_mismatch_sample.append(f"{k}:shape_or_dtype")
                            continue
                        if not torch.equal(tm.contiguous().view(torch.uint8), tb.contiguous().view(torch.uint8)):
                            n_lora_changed += 1
                            diff = (tm.float() - tb.float()).abs()
                            mx = float(diff.max().item())
                            rms = float(torch.sqrt((diff * diff).mean()).item())
                            if mx > lora_max_abs:
                                lora_max_abs = mx
                            lora_rms_vals.append(rms)
                    else:
                        n_non_lora_checked += 1
                        same = (
                            tm.shape == tb.shape
                            and tm.dtype == tb.dtype
                            and bool(
                                torch.equal(
                                    tm.contiguous().view(torch.uint8),
                                    tb.contiguous().view(torch.uint8),
                                )
                            )
                        )
                        if not same:
                            n_non_lora_mismatch += 1
                            if len(non_lora_mismatch_sample) < 10:
                                non_lora_mismatch_sample.append(k)

    # Also check any extra keys for NaN/Inf just in case
    for k in extra_keys:
        with safe_open(str(merged_map[k]), framework="pt", device="cpu") as fm:
            tm = fm.get_tensor(k)
            if tm.is_floating_point() and (
                bool(torch.isnan(tm).any().item()) or bool(torch.isinf(tm).any().item())
            ):
                n_nan_inf += 1
                if len(nan_inf_keys) < 10:
                    nan_inf_keys.append(k)

    checks = {
        "missing_only_expected_mtp": (
            len(missing_non_mtp) == 0 and len(missing_mtp) == int(expected_missing_mtp)
        ),
        "no_extra_keys": len(extra_keys) == 0,
        "all_visual_keys_present": (
            len(visual_keys_merged) == int(expected_visual_keys)
            and visual_keys_merged == visual_keys_base
        ),
        "non_lora_byte_identical": n_non_lora_mismatch == 0,
        "zero_nan_inf": n_nan_inf == 0,
        "lora_weights_merged": n_lora_checked > 0 and n_lora_changed > 0,
    }
    gate_pass = all(checks.values())
    return {
        "gate_a_pass": bool(gate_pass),
        "checks": checks,
        "n_base_keys": len(base_keys),
        "n_merged_keys": len(merged_keys),
        "n_missing_mtp_keys": len(missing_mtp),
        "n_missing_non_mtp_keys": len(missing_non_mtp),
        "missing_non_mtp_sample": missing_non_mtp[:10],
        "n_extra_keys": len(extra_keys),
        "extra_keys_sample": extra_keys[:10],
        "n_visual_keys_base": len(visual_keys_base),
        "n_visual_keys_merged": len(visual_keys_merged),
        "n_non_lora_checked": n_non_lora_checked,
        "n_non_lora_byte_mismatches": n_non_lora_mismatch,
        "non_lora_mismatch_sample": non_lora_mismatch_sample,
        "n_lora_checked": n_lora_checked,
        "n_lora_changed": n_lora_changed,
        "lora_max_abs_diff": round(lora_max_abs, 6),
        "lora_mean_rms_diff": round(sum(lora_rms_vals) / len(lora_rms_vals), 6) if lora_rms_vals else 0.0,
        "n_nan_inf_tensors": n_nan_inf,
        "nan_inf_keys_sample": nan_inf_keys,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def select_val16_prompts(
    val_rows: Sequence[Mapping[str, Any]],
    *,
    n_prompts: int = 16,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample ``n_prompts`` prompts from held-out val set (distinct problems first)."""
    if len(val_rows) < int(n_prompts):
        raise ValueError(f"val set has {len(val_rows)} rows, need at least {n_prompts}")
    rng = random.Random(int(seed))
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in val_rows:
        by_src[str(r["source_id"])].append(dict(r))
    sids = sorted(by_src.keys())
    rng.shuffle(sids)
    picked: list[dict[str, Any]] = []
    # First pass: 1 random turn per distinct problem (prioritizing turn 1/2/3 variety)
    for sid in sids:
        if len(picked) >= int(n_prompts):
            break
        choices = sorted(by_src[sid], key=lambda x: (int(x.get("dialogue_idx", 0)), int(x.get("turn_num", 0))))
        picked.append(rng.choice(choices))
    if len(picked) < int(n_prompts):
        used = {(str(r["source_id"]), int(r.get("dialogue_idx", 0)), int(r.get("turn_num", 0))) for r in picked}
        rest = [
            dict(r)
            for r in val_rows
            if (str(r["source_id"]), int(r.get("dialogue_idx", 0)), int(r.get("turn_num", 0))) not in used
        ]
        rng.shuffle(rest)
        picked.extend(rest[: int(n_prompts) - len(picked)])
    return picked[: int(n_prompts)]


def evaluate_gate_b_ratio(
    *,
    merged_stats: Mapping[str, Any],
    base_stats: Mapping[str, Any],
    max_unclosed_rate: float = 0.25,
    max_relative_mult: float = 2.0,
    min_abs_extra_unclosed: int = 2,
) -> dict[str, Any]:
    """Hard Gate B stop rule (Inbox item 7.3): compare merged vs base on the exact same 16 prompts.

    Fails if:
      * ``merged_unclosed_rate > 0.25`` (more than 4/16 unclosed), OR
      * ``merged_unclosed_rate > 2.0 * base_unclosed_rate`` AND ``merged_unclosed - base_unclosed >= 2``, OR
      * ``merged_nonempty_visible == 0``.
    """
    n_m = int(merged_stats["n_prompts"])
    n_b = int(base_stats["n_prompts"])
    if n_m <= 0 or n_m != n_b:
        raise ValueError(f"Gate B prompt count mismatch: merged={n_m}, base={n_b}")
    m_closed = int(merged_stats["think_closed_count"])
    b_closed = int(base_stats["think_closed_count"])
    m_vis = int(merged_stats["nonempty_visible_count"])
    b_vis = int(base_stats["nonempty_visible_count"])

    m_unclosed = n_m - m_closed
    b_unclosed = n_b - b_closed
    m_unclosed_rate = m_unclosed / float(n_m)
    b_unclosed_rate = b_unclosed / float(n_b)

    fail_abs = m_unclosed_rate > float(max_unclosed_rate)
    fail_rel = (
        m_unclosed_rate > float(max_relative_mult) * b_unclosed_rate
        and (m_unclosed - b_unclosed) >= int(min_abs_extra_unclosed)
    )
    fail_vis = m_vis == 0
    gate_pass = not (fail_abs or fail_rel or fail_vis)
    reasons: list[str] = []
    if fail_abs:
        reasons.append(f"merged_unclosed_rate={m_unclosed_rate:.4f}>{max_unclosed_rate}")
    if fail_rel:
        reasons.append(
            f"merged_unclosed={m_unclosed}({m_unclosed_rate:.4f})>2x_base={b_unclosed}({b_unclosed_rate:.4f})"
        )
    if fail_vis:
        reasons.append("merged_nonempty_visible==0")

    return {
        "gate_b_pass": bool(gate_pass),
        "n_prompts": n_m,
        "merged_think_closed": m_closed,
        "merged_think_closed_rate": round(m_closed / float(n_m), 4),
        "merged_unclosed": m_unclosed,
        "merged_unclosed_rate": round(m_unclosed_rate, 4),
        "merged_nonempty_visible": m_vis,
        "merged_nonempty_visible_rate": round(m_vis / float(n_m), 4),
        "base_think_closed": b_closed,
        "base_think_closed_rate": round(b_closed / float(n_b), 4),
        "base_unclosed": b_unclosed,
        "base_unclosed_rate": round(b_unclosed_rate, 4),
        "base_nonempty_visible": b_vis,
        "base_nonempty_visible_rate": round(b_vis / float(n_b), 4),
        "fail_abs": bool(fail_abs),
        "fail_rel": bool(fail_rel),
        "fail_vis": bool(fail_vis),
        "reasons": reasons,
    }


def _cmd_gate_a(a: argparse.Namespace) -> int:
    res = verify_merged_safetensors_static(
        base_dir=Path(a.base_model),
        merged_dir=Path(a.merged_model),
        adapter_dir=Path(a.adapter_dir),
        expected_missing_mtp=int(a.expected_missing_mtp),
        expected_visual_keys=int(a.expected_visual_keys),
    )
    out_p = Path(a.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, sort_keys=True)

    ok = bool(res["gate_a_pass"])
    print("status: GATE_A_PASS" if ok else "status: GATE_A_FAIL")
    print("rc: 0" if ok else "rc: 2")
    print("calls: 0")
    print("failures: 0" if ok else "failures: 1")
    print(f"gate_a_pass: {ok}")
    print(f"n_base_keys: {res['n_base_keys']}")
    print(f"n_merged_keys: {res['n_merged_keys']}")
    print(f"n_missing_mtp_keys: {res['n_missing_mtp_keys']}")
    print(f"n_missing_non_mtp_keys: {res['n_missing_non_mtp_keys']}")
    print(f"n_extra_keys: {res['n_extra_keys']}")
    print(f"n_visual_keys_merged: {res['n_visual_keys_merged']}")
    print(f"n_non_lora_checked: {res['n_non_lora_checked']}")
    print(f"n_non_lora_byte_mismatches: {res['n_non_lora_byte_mismatches']}")
    print(f"n_lora_checked: {res['n_lora_checked']}")
    print(f"n_lora_changed: {res['n_lora_changed']}")
    print(f"lora_max_abs_diff: {res['lora_max_abs_diff']}")
    print(f"n_nan_inf_tensors: {res['n_nan_inf_tensors']}")
    print(f"gate_a_seconds: {res['elapsed_seconds']}")
    return 0 if ok else 2


def _cmd_gate_b_gen(a: argparse.Namespace) -> int:
    from vllm import LLM, SamplingParams

    from training.cs_bsp_t051.prompts_and_protocol import (
        assert_no_forbidden_test_paths,
        strip_teacher_controls_local,
    )
    from training.cs_bsp_t053.sft_smoke_27b import _load_examples

    assert_no_forbidden_test_paths([a.val_jsonl, a.model_dir, a.out_json])
    val_rows = _load_examples(Path(a.val_jsonl))
    picked = select_val16_prompts(val_rows, n_prompts=int(a.n_prompts), seed=int(a.seed))
    prompts = [str(r["prompt_text"]) for r in picked]
    prompt_ids = [
        {"source_id": str(r["source_id"]), "dialogue_idx": int(r.get("dialogue_idx", 0)), "turn_num": int(r.get("turn_num", 0))}
        for r in picked
    ]

    t0 = time.monotonic()
    llm = LLM(
        model=str(a.model_dir),
        tensor_parallel_size=int(a.tp),
        dtype="bfloat16",
        gpu_memory_utilization=float(a.gpu_memory_utilization),
        max_model_len=int(a.max_model_len),
        enforce_eager=False,
    )
    load_s = time.monotonic() - t0
    t1 = time.monotonic()
    outs = llm.generate(
        prompts,
        SamplingParams(
            temperature=0.6,
            top_p=0.95,
            max_tokens=int(a.max_tokens),
            skip_special_tokens=False,
            seed=int(a.seed),
        ),
    )
    gen_s = time.monotonic() - t1

    think_closed = 0
    nonempty_visible = 0
    finish_reasons: dict[str, int] = {}
    out_token_lens: list[int] = []
    for o in outs:
        text = o.outputs[0].text or ""
        fin = str(getattr(o.outputs[0], "finish_reason", "") or "")
        finish_reasons[fin] = finish_reasons.get(fin, 0) + 1
        out_token_lens.append(len(getattr(o.outputs[0], "token_ids", []) or []))
        if "</think>" in text:
            think_closed += 1
        vis = strip_teacher_controls_local(text, assume_thinking=True)
        if vis.strip():
            nonempty_visible += 1

    del llm
    res = {
        "label": str(a.label),
        "model_dir": str(a.model_dir),
        "n_prompts": len(prompts),
        "prompt_ids": prompt_ids,
        "think_closed_count": think_closed,
        "think_closed_rate": round(think_closed / float(len(prompts)), 4),
        "nonempty_visible_count": nonempty_visible,
        "nonempty_visible_rate": round(nonempty_visible / float(len(prompts)), 4),
        "finish_reasons": finish_reasons,
        "out_tokens_mean": round(sum(out_token_lens) / float(len(out_token_lens)), 1) if out_token_lens else 0.0,
        "out_tokens_max": max(out_token_lens) if out_token_lens else 0,
        "vllm_load_seconds": round(load_s, 2),
        "vllm_generate_seconds": round(gen_s, 2),
    }
    out_p = Path(a.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, sort_keys=True)

    print("status: GATE_B_GEN_DONE")
    print("rc: 0")
    print(f"calls: {len(prompts)}")
    print("failures: 0")
    print(f"gate_b_{a.label}_think_closed: {think_closed}/{len(prompts)}")
    print(f"gate_b_{a.label}_nonempty_visible: {nonempty_visible}/{len(prompts)}")
    print(f"gate_b_{a.label}_out_tokens_mean: {res['out_tokens_mean']}")
    return 0


def _cmd_gate_b_judge(a: argparse.Namespace) -> int:
    m = json.loads(Path(a.merged_json).read_text(encoding="utf-8"))
    b = json.loads(Path(a.base_json).read_text(encoding="utf-8"))
    if m.get("prompt_ids") != b.get("prompt_ids"):
        raise AssertionError("Gate B merged and base did not run on identical held-out prompt IDs")
    res = evaluate_gate_b_ratio(merged_stats=m, base_stats=b)
    res["merged_detail"] = {k: v for k, v in m.items() if k != "prompt_ids"}
    res["base_detail"] = {k: v for k, v in b.items() if k != "prompt_ids"}
    out_p = Path(a.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, sort_keys=True)

    ok = bool(res["gate_b_pass"])
    print("status: GATE_B_PASS" if ok else "status: GATE_B_FAIL")
    print("rc: 0" if ok else "rc: 2")
    print("calls: 0")
    print("failures: 0" if ok else "failures: 1")
    print(f"gate_b_pass: {ok}")
    print(f"gate_b_merged_think_closed: {res['merged_think_closed']}/{res['n_prompts']}")
    print(f"gate_b_merged_nonempty_visible: {res['merged_nonempty_visible']}/{res['n_prompts']}")
    print(f"gate_b_base_think_closed: {res['base_think_closed']}/{res['n_prompts']}")
    print(f"gate_b_base_nonempty_visible: {res['base_nonempty_visible']}/{res['n_prompts']}")
    print(f"gate_b_reasons: {json.dumps(res['reasons'])}")
    return 0 if ok else 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-053 Stage 2 post-merge Hard Gates A & B")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ga = sub.add_parser("gate-a")
    ga.add_argument("--base-model", required=True)
    ga.add_argument("--merged-model", required=True)
    ga.add_argument("--adapter-dir", required=True)
    ga.add_argument("--expected-missing-mtp", type=int, default=15)
    ga.add_argument("--expected-visual-keys", type=int, default=333)
    ga.add_argument("--out-json", required=True)
    ga.set_defaults(fn=_cmd_gate_a)

    gb = sub.add_parser("gate-b-gen")
    gb.add_argument("--label", required=True)
    gb.add_argument("--model-dir", required=True)
    gb.add_argument("--val-jsonl", required=True)
    gb.add_argument("--out-json", required=True)
    gb.add_argument("--n-prompts", type=int, default=16)
    gb.add_argument("--tp", type=int, default=2)
    gb.add_argument("--max-tokens", type=int, default=4192)
    gb.add_argument("--max-model-len", type=int, default=32768)
    gb.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    gb.add_argument("--seed", type=int, default=42)
    gb.set_defaults(fn=_cmd_gate_b_gen)

    gj = sub.add_parser("gate-b-judge")
    gj.add_argument("--merged-json", required=True)
    gj.add_argument("--base-json", required=True)
    gj.add_argument("--out-json", required=True)
    gj.set_defaults(fn=_cmd_gate_b_judge)

    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
