#!/usr/bin/env python3
"""T-036 stage 2 helper: prompt log-probs from vLLM for one model (optionally + one LoRA).

Run once per configuration in its own process (one GPU via CUDA_VISIBLE_DEVICES).  The
prompts are fixed, self-written and contain no dataset text.  Output: per prompt, the
log-prob of each actual prompt token and the top-1 token id at each position.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROMPTS = [
    "Explain step by step why the sum of two even numbers is always even.",
    "A rectangle has a perimeter of 30 and a width of 6. Guide me to find its area without telling me the answer.",
    "What is the derivative of x^3 + 2x? Ask me a question first to check what I know.",
    "I think 0.5 is bigger than 0.45 because it has fewer digits. Is my reasoning right?",
    "How many ways can three different books be arranged on a shelf?",
    "Help me understand what a prime number is, using a short example.",
]
SYSTEM = "You are a patient math tutor."


def lora_inventory(model):
    """Runs inside the vLLM worker (LLM.apply_model): every LoRA-wrapped module with the norms of
    slot 0 of its stacked A / B buffers (one entry per packed slice).  Zero norms = nothing loaded."""

    def norms(x):
        xs = x if isinstance(x, (list, tuple)) else [x]
        return [float(t[0].float().norm()) if t is not None and t.numel() else 0.0 for t in xs]

    mods = []
    for name, m in model.named_modules():
        a, b = getattr(m, "lora_a_stacked", None), getattr(m, "lora_b_stacked", None)
        if a is None or b is None:
            continue
        mods.append({"name": name, "cls": type(m).__name__, "a_norm": norms(a), "b_norm": norms(b)})
    packed = {}
    for m in model.modules():
        pm = getattr(type(m), "packed_modules_mapping", None)
        if isinstance(pm, dict) and pm:
            packed = {k: list(v) for k, v in pm.items()}
            break
    return {"model_cls": type(model).__name__, "packed_modules_mapping": packed, "modules": mods}


def main() -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora-dir", default=None)
    ap.add_argument("--max-lora-rank", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--inventory", action="store_true", help="also list the LoRA-wrapped modules (needs VLLM_ALLOW_INSECURE_SERIALIZATION=1)")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    texts = [
        tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=True)
        + "Let us think about this together."
        for p in PROMPTS
    ]
    kw = dict(model=args.model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=args.gpu_memory_utilization,
              enforce_eager=True, seed=0, trust_remote_code=True)
    lora_req = None
    if args.lora_dir:
        from vllm.lora.request import LoRARequest

        kw.update(enable_lora=True, max_lora_rank=args.max_lora_rank, max_loras=1)
        lora_req = LoRARequest("t036", 1, args.lora_dir)
    llm = LLM(**kw)
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)
    outs = llm.generate(texts, sp, lora_request=lora_req) if lora_req else llm.generate(texts, sp)
    import vllm

    res = {"model": Path(args.model).name, "lora": bool(args.lora_dir), "vllm_version": vllm.__version__, "prompts": []}
    for o in outs:
        ids = list(o.prompt_token_ids)
        actual, top1 = [], []
        for t, d in zip(ids, o.prompt_logprobs or []):
            if not d:
                actual.append(None)
                top1.append(None)
                continue
            actual.append(float(d[t].logprob) if t in d else None)
            top1.append(next((int(tid) for tid, lp in d.items() if getattr(lp, "rank", None) == 1), None))
        res["prompts"].append({"n_tokens": len(ids), "ids": ids, "actual": actual, "top1": top1})
    if args.inventory:
        try:
            res["inventory"] = llm.apply_model(lora_inventory)[0]
        except Exception as exc:  # noqa: BLE001 -- reported, never fatal
            res["inventory_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    Path(args.out).write_text(json.dumps(res), encoding="utf-8")
    print(f"VLLM_CHECK_OK prompts={len(res['prompts'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
