"""T-090 Stage 1 orchestrator (prep-only -> smoke-verify -> eval-only / synthetic).

Round 1 rework (Audit T-090_阶段0.md Items 4, 5, 6, 7, 8, 9, 10 & Decision A):
  - ``prep-only``: runs 3-package hard check (live), T-053 turn-level 504 filter with real
    Qwen3.6-27B tokenizer (or explicit qualified IDs list), Decision A full-candidate anti-collision
    + frozen rng.sample backfill, real Llama-3.1-8B-Instruct tokenizer check on ALL 400 dialogues
    (no silent truncation, no silent skip, exact 200/200), writes ``run_binding.json`` (no hashes!).
  - ``smoke-verify``: formal ``max_tokens=800``, 100% non-empty replies, verifies exact half
    ``source_ids`` ownership + all locked hyperparams in manifests, and verifies aggregate mean NLL
    via vLLM ``/v1/completions`` (``echo=True, max_tokens=0, logprobs=1``) on the SAME training batch
    is strictly lower than ``student-base`` (no gain peeking, no per-dialogue hard gate!).
  - ``eval-only``: verifies 3 packages, ``run_binding.json``, all 6 adapter full manifests,
    ``/v1/models``, concurrent exam with raw ``0600`` logging, equal-weight stats + 95%/98.33% CIs +
    7-model telemetry.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .closed_book_eval import (
    _canonical_item_keys,
    build_closed_book_messages,
    check_response_model_identity,
    make_rule_grader,
    run_closed_book_exam,
    verify_adapter_manifest_for_eval,
    verify_server_models,
)
from .config import (
    BASE_MODEL_NAME,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BOOTSTRAP_ALPHA,
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_EXAM_CHUNK_N,
    DEFAULT_EXAM_K,
    DEFAULT_EXAM_MAX_TOKENS,
    DEFAULT_EXAM_TEMP,
    DEFAULT_EXPECTED_CANDIDATE_PROBLEMS,
    DEFAULT_L2S154_SITE_DIR,
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_DROPOUT,
    DEFAULT_LORA_R,
    DEFAULT_LR,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_SAMPLE_PROBLEMS,
    DEFAULT_SEED,
    DEFAULT_SOURCE_PRETEST_JSONL,
    DEFAULT_STUDENT_DIR,
    DEFAULT_SYNTH_JSONL,
    DEFAULT_T023_JSONL,
    LOCKED_STUDENT_SHARD_COUNT,
    LOCKED_STUDENT_TOTAL_BYTES,
    PRO5000_BASE,
    VerdictConfig,
    adapter_name,
    all_model_names,
    assert_not_forbidden_path,
)
from .data_prep import (
    FALLBACK_STUDENT_SYSTEM_PROMPT,
    build_training_examples_for_half,
    select_and_split_dataset,
    tokenize_student_example,
)
from .deps_check import check_pinned_grading_deps
from .stats import compute_full_stats
from .train_student_lora import main as train_main

DEFAULT_T053_TOKENIZER_DIR = f"{PRO5000_BASE}/weights/Qwen3.6-27B"
FORBIDDEN_ENV_ROOTS = (
    f"{PRO5000_BASE}/envs/pro5000-fast",
    f"{PRO5000_BASE}/envs/vllm-qwen4",
)


def _write_json_0600(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _write_jsonl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _load_student_system_prompt(eduardo_repo: str) -> str:
    if eduardo_repo:
        p = Path(eduardo_repo) / "eduardo" / "configs" / "prompts" / "student_prompt.txt"
        if p.is_file():
            return p.read_text(encoding="utf-8")
    return FALLBACK_STUDENT_SYSTEM_PROMPT


def _verify_student_dir_no_hash(student_dir: Path) -> Dict[str, Any]:
    assert_not_forbidden_path(student_dir)
    if not student_dir.is_dir():
        raise FileNotFoundError(f"Student base model dir missing: {student_dir}")
    shards = [p for p in student_dir.iterdir() if p.is_file() and p.name.endswith(".safetensors")]
    total_bytes = sum(p.stat().st_size for p in student_dir.iterdir() if p.is_file())
    if len(shards) != LOCKED_STUDENT_SHARD_COUNT:
        raise ValueError(
            f"Student shard count mismatch in {student_dir}: got {len(shards)} != {LOCKED_STUDENT_SHARD_COUNT}"
        )
    if total_bytes != LOCKED_STUDENT_TOTAL_BYTES:
        raise ValueError(
            f"Student total bytes mismatch in {student_dir}: got {total_bytes} != {LOCKED_STUDENT_TOTAL_BYTES}"
        )
    for req in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (student_dir / req).is_file():
            raise FileNotFoundError(f"Student dir missing {req}: {student_dir}")
    return {"ok": True, "shards": len(shards), "total_bytes": total_bytes, "hash_computed": False}


def _load_local_tokenizer_strict(model_dir: Path, *, label: str) -> Any:
    """Load local HF tokenizer strictly (Item 5: NEVER silently fall back to None!)."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"{label} tokenizer dir missing: {model_dir}")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)


def _load_qualified_segment_ids(path: Path) -> Set[Tuple[str, int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Set[Tuple[str, int]] = set()
    rows = data.get("qualified_segments") if isinstance(data, Mapping) else data
    if not isinstance(rows, list):
        raise ValueError(f"Invalid qualified segment IDs JSON schema in {path}")
    for item in rows:
        if isinstance(item, Mapping):
            out.add((str(item["source_id"]), int(item["dialogue_idx"])))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            out.add((str(item[0]), int(item[1])))
    return out


def _build_run_binding(
    *,
    half_a_sids: Sequence[str],
    half_b_sids: Sequence[str],
    exam_items: Sequence[Mapping[str, Any]],
    tiers: Sequence[int],
    sample_n: int,
    seed: int,
    lr: float,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    batch_size: int,
    max_seq_len: int,
    save_dtype: str,
    k_attempts: int,
    chunk_n: int,
    temperature: float,
    max_tokens: int,
) -> Dict[str, Any]:
    return {
        "decision_mode": "A_all_candidate_originals_pre_draw",
        "half_A_source_ids": sorted(str(x) for x in half_a_sids),
        "half_B_source_ids": sorted(str(x) for x in half_b_sids),
        "exam_item_keys": _canonical_item_keys(exam_items),
        "train_params": {
            "tiers": [int(t) for t in tiers],
            "sample_n": int(sample_n),
            "seed": int(seed),
            "lr": float(lr),
            "lora_r": int(lora_r),
            "lora_alpha": int(lora_alpha),
            "lora_dropout": float(lora_dropout),
            "batch_size": int(batch_size),
            "max_seq_len": int(max_seq_len),
            "save_dtype": str(save_dtype),
        },
        "exam_params": {
            "k_attempts": int(k_attempts),
            "chunk_n": int(chunk_n),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "base_seed": int(seed),
            "model_names": sorted(all_model_names(tuple(tiers))),
        },
        "hash_computed": False,
    }


def _verify_run_binding_matches(path: Path, expected: Mapping[str, Any]) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing run_binding.json: {path}")
    actual = json.loads(path.read_text(encoding="utf-8"))
    for k in ("decision_mode", "half_A_source_ids", "half_B_source_ids", "exam_item_keys", "train_params", "exam_params"):
        if actual.get(k) != expected.get(k):
            raise ValueError(f"run_binding.json mismatch on field {k!r}")


def prepare_dataset_and_examples(
    *,
    run_dir: Path,
    synth_jsonl: Path,
    t023_jsonl: Path,
    source_pretest_jsonl: Optional[Path],
    sample_n: int,
    seed: int,
    student_system_prompt_tmpl: str,
    t053_token_count_fn: Optional[Any] = None,
    t053_qualified_segment_ids: Optional[Set[Tuple[str, int]]] = None,
    expected_candidate_problems: Optional[int] = DEFAULT_EXPECTED_CANDIDATE_PROBLEMS,
    student_tokenizer: Any = None,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    binding_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    ds = select_and_split_dataset(
        synth_jsonl=synth_jsonl,
        t023_jsonl=t023_jsonl,
        source_pretest_jsonl=source_pretest_jsonl,
        seed=seed,
        sample_n=sample_n,
        t053_token_count_fn=t053_token_count_fn,
        t053_qualified_segment_ids=t053_qualified_segment_ids,
        expected_candidate_problems=expected_candidate_problems,
    )
    data_dir = run_dir / "prepared"
    data_dir.mkdir(parents=True, exist_ok=True)
    # Item 5: expect exact sample_n dialogues per half (e.g. 200 for A and 200 for B)!
    ex_a, meta_a = build_training_examples_for_half(
        ds["half_A"],
        student_system_prompt_tmpl=student_system_prompt_tmpl,
        expected_examples=sample_n,
        tokenizer=student_tokenizer,
        max_seq_len=max_seq_len,
    )
    ex_b, meta_b = build_training_examples_for_half(
        ds["half_B"],
        student_system_prompt_tmpl=student_system_prompt_tmpl,
        expected_examples=sample_n,
        tokenizer=student_tokenizer,
        max_seq_len=max_seq_len,
    )
    _write_jsonl_0600(data_dir / "train_examples_half_A.jsonl", ex_a)
    _write_jsonl_0600(data_dir / "train_examples_half_B.jsonl", ex_b)
    _write_jsonl_0600(data_dir / "exam_items.jsonl", ds["exam_items"])

    half_a_sids = sorted(str(p["source_id"]) for p in ds["half_A"])
    half_b_sids = sorted(str(p["source_id"]) for p in ds["half_B"])
    bm = binding_meta or {}
    binding = _build_run_binding(
        half_a_sids=half_a_sids,
        half_b_sids=half_b_sids,
        exam_items=ds["exam_items"],
        tiers=bm.get("tiers", (1, 4, 16)),
        sample_n=sample_n,
        seed=seed,
        lr=bm.get("lr", DEFAULT_LR),
        lora_r=bm.get("lora_r", DEFAULT_LORA_R),
        lora_alpha=bm.get("lora_alpha", DEFAULT_LORA_ALPHA),
        lora_dropout=bm.get("lora_dropout", DEFAULT_LORA_DROPOUT),
        batch_size=bm.get("batch_size", DEFAULT_BATCH_SIZE),
        max_seq_len=max_seq_len,
        save_dtype=bm.get("save_dtype", "bfloat16"),
        k_attempts=bm.get("k_attempts", DEFAULT_EXAM_K),
        chunk_n=bm.get("chunk_n", DEFAULT_EXAM_CHUNK_N),
        temperature=bm.get("temperature", DEFAULT_EXAM_TEMP),
        max_tokens=bm.get("max_tokens", DEFAULT_EXAM_MAX_TOKENS),
    )
    _write_json_0600(data_dir / "run_binding.json", binding)

    prep_summary = {
        "selection": ds["summary"],
        "train_half_A": meta_a,
        "train_half_B": meta_b,
        "binding_path": str(data_dir / "run_binding.json"),
    }
    _write_json_0600(data_dir / "prep_summary.json", prep_summary)
    return {
        "data_dir": data_dir,
        "exam_items": ds["exam_items"],
        "prep_summary": prep_summary,
        "binding": binding,
    }


def _make_synthetic_inputs(work_dir: Path, n_problems: int = 20) -> Dict[str, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    synth_p = work_dir / "train_synth_b1.jsonl"
    t023_p = work_dir / "routeA_stage2_measured.jsonl"
    pre_p = work_dir / "source_pretest_measured.jsonl"
    synth_lines, t023_lines, pre_lines = [], [], []
    for i in range(n_problems):
        sid = f"syn_{i:03d}"
        orig = f"Find x if {i+2}*x + 3 = {2*(i+2)+3}."
        for d in range(2):
            synth_lines.append(
                json.dumps(
                    {
                        "source_id": sid,
                        "dialogue_idx": d,
                        "no_leak": "OK",
                        "teaching": "OK",
                        "blanked_turns": 0,
                        "tutor_turns": 3,
                        "ever_solved": True,
                        "worked_boxed_correct": True,
                        "difficulty_bucket": "hard_mid",
                        "problem": orig,
                        "messages": [
                            {"role": "user", "content": f"This is the problem I am trying to understand: {orig}"},
                            {"role": "assistant", "content": "think1</think><cs_bsp_memory>m</cs_bsp_memory>Subtract 3 from both sides."},
                            {"role": "user", "content": f"Then {i+2}*x = {2*(i+2)}."},
                            {"role": "assistant", "content": "think2</think>Divide by the coefficient. <end_of_conversation>"},
                            {"role": "user", "content": "So x = 2!"},
                        ],
                    }
                )
            )
        variants = [
            {
                "variant_id": "v_self",
                "origin": "self_generated",
                "generation_tier": "nearby",
                "problem": f"Compute y if {i+3}*y + 5 = {3*(i+3)+5}.",
                "answer": "3",
                "n_correct_hybrid": 15 if i == 0 else 4,
                "n_scored": 16,
            },
            {
                "variant_id": "v_auth",
                "origin": "paper_transfer",
                "generation_tier": "paper_transfer",
                "problem": orig if i == 1 else f"Solve z if {i+4}*z - 2 = {4*(i+4)-2}.",
                "answer": "2" if i == 1 else "4",
                "n_correct_hybrid": 6,
                "n_scored": 16,
            },
        ]
        t023_lines.append(
            json.dumps(
                {
                    "source_id": sid,
                    "split": "train",
                    "source_problem": orig,
                    "source_answer": "2",
                    "variants": variants,
                }
            )
        )
        pre_lines.append(json.dumps({"source_id": sid, "n_correct": 6, "n_scored": 16}))
    synth_p.write_text("\n".join(synth_lines) + "\n", encoding="utf-8")
    t023_p.write_text("\n".join(t023_lines) + "\n", encoding="utf-8")
    pre_p.write_text("\n".join(pre_lines) + "\n", encoding="utf-8")
    return {"synth": synth_p, "t023": t023_p, "pre": pre_p}


def _make_synthetic_generator(inject_effect: float = 0.25):
    def _gen(*, api_base: str, model_name: str, messages, n: int, temperature: float, max_tokens: int, seed: int):
        rng = random.Random(seed)
        text = str(messages[0]["content"])
        ans = "3" if "Compute y" in text else ("4" if "Solve z" in text else "2")
        p = 0.35
        if "-A" in model_name:
            p = 0.35 + (inject_effect if "Find x" in text else 0.15)
        elif "-B" in model_name:
            p = 0.30
        out = []
        for _ in range(int(n)):
            if rng.random() < p:
                out.append((f"Step by step...\nFinal answer: \\boxed{{{ans}}}", "stop"))
            else:
                out.append(("Step by step...\nFinal answer: \\boxed{999}", "stop"))
        return out, 0

    return _gen


def _parse_tiers(raw: str) -> Tuple[int, ...]:
    vals = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid --tiers: {raw!r}")
    return tuple(sorted(set(vals)))


def _print_machine_summary(
    *,
    status: str,
    rc: int,
    calls: int,
    failures: int,
    stats_out: Optional[Mapping[str, Any]] = None,
    prep_summary: Optional[Mapping[str, Any]] = None,
) -> None:
    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: {calls}")
    print(f"failures: {failures}")
    if prep_summary:
        sel = prep_summary["selection"]
        col = sel.get("candidate_orig_collision_stats", {})
        print(f"decision_mode: {sel.get('decision_mode')}")
        print(f"t053_seg_ge2_problems: {sel.get('t053_seg_ge2_problems')}")
        print(f"t053_turn_clean_candidate_problems: {sel.get('t053_turn_clean_candidate_problems')}")
        print(f"t053_turn_reject_reasons: {json.dumps(sel.get('t053_turn_reject_reasons', {}), sort_keys=True)}")
        print(f"hit_own_all_total: {col.get('hit_own_all_total', 0)}")
        print(f"hit_other_all_total: {col.get('hit_other_all_total', 0)}")
        print(f"hit_both_all_total: {col.get('hit_both_all_total', 0)}")
        print(f"dropped_union_all_total: {col.get('dropped_union_all_total', 0)}")
        print(f"problems_emptied_by_collision_drop: {sel.get('problems_emptied_by_collision_drop', 0)}")
        print(f"backfilled_vs_old_sample_count: {sel.get('backfilled_vs_old_sample_count', 0)}")
        print(f"exam_items_total: {sel.get('exam_items_total')}")
        print(f"official_exam_calls_7models_k16: {sel.get('official_exam_calls_7models_k16')}")
    if stats_out:
        v = stats_out["verdict"]
        mde = stats_out.get("reference_mde_100v100") or {}
        print(f"verdict: {v['verdict']}")
        print(f"best_tier: {v['best_tier']}")
        print(f"mde_100v100_80pct: {mde.get('mde_80pct_alpha05_indep')}")
        for tk, tv in stats_out["tiers"].items():
            sb = tv["lines"]["self_built"]
            print(
                f"tier_ep{tk}_self_built: gain={sb['gain']:.6f} "
                f"ci95=[{sb['ci_low']:.6f},{sb['ci_high']:.6f}] "
                f"ci9833=[{sb['ci_9833_low']:.6f},{sb['ci_9833_high']:.6f}] "
                f"base={sb['untrained_mean']:.6f} untaught={sb['untaught_mean']:.6f} taught={sb['taught_mean']:.6f}"
            )


def _compute_batch_nll_via_vllm(
    *,
    api_base: str,
    model_name: str,
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
    nll_call_fn: Optional[Any] = None,
) -> float:
    """Compute aggregate token-weighted mean NLL over supervised student tokens via vLLM /v1/completions."""
    def _default_nll_call(base: str, m_name: str, input_ids: List[int]) -> Tuple[List[Optional[float]], Optional[str]]:
        import openai

        cli = openai.OpenAI(base_url=base, api_key="EMPTY", timeout=120.0, max_retries=1)
        resp = cli.completions.create(
            model=m_name,
            prompt=input_ids,
            max_tokens=0,
            echo=True,
            logprobs=1,
            temperature=0.0,
        )
        ch = resp.choices[0]
        lp_obj = getattr(ch, "logprobs", None)
        tok_lps = getattr(lp_obj, "token_logprobs", None) if lp_obj is not None else None
        if not tok_lps:
            raise RuntimeError(f"vLLM /v1/completions returned empty token_logprobs for model={m_name}")
        return list(tok_lps), getattr(resp, "model", None)

    caller = nll_call_fn or _default_nll_call
    nll_sum = 0.0
    tok_count = 0
    for ex in examples:
        tk = tokenize_student_example(ex, tokenizer, max_seq_len=max_seq_len, allow_truncation=False)
        token_lps, ret_model = caller(api_base, model_name, tk["input_ids"])
        check_response_model_identity(model_name, ret_model)
        if len(token_lps) != len(tk["input_ids"]):
            raise RuntimeError(
                f"token_logprobs length mismatch for {model_name}: {len(token_lps)} != {len(tk['input_ids'])}"
            )
        for pos, lab in enumerate(tk["labels"]):
            if pos == 0 or lab == -100:
                continue
            lp = token_lps[pos]
            if lp is None:
                raise RuntimeError(f"Missing logprob at supervised position {pos} for {model_name}")
            nll_sum += -float(lp)
            tok_count += 1
    if tok_count <= 0:
        raise RuntimeError(f"Zero supervised tokens scored during smoke NLL check for {model_name}")
    return nll_sum / float(tok_count)


def run_smoke_verify(
    *,
    run_dir: Path,
    api_bases: Sequence[str],
    min_tier: int,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    lr: float,
    batch_size: int,
    max_seq_len: int,
    save_dtype: str,
    seed: int,
    max_tokens: int = DEFAULT_EXAM_MAX_TOKENS,
    n_items: int = 2,
    n_nll_examples: int = 8,
    tokenizer: Any = None,
    smoke_call_fn: Optional[Any] = None,
    nll_call_fn: Optional[Any] = None,
    fetch_models_fn: Optional[Any] = None,
    grader_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Audit Section 1 Item 6 strict smoke gate + Round 2 grader smoke check (NO gain/accuracy peeking!).

    Checks:
      1. Adapter manifests match ALL locked hyperparams AND exact half ``source_ids`` (no wrong half!).
      2. ``loss_decreased == True`` in manifest.
      3. Server exposes exact model IDs (``base`` + ``ep{min_tier}-A/B``).
      4. With formal ``max_tokens=800``, 100% of smoke replies are non-empty and match requested model.
      5. Real grading function runs cleanly on every smoke reply (no silent fallback; missing ``'acc'``
         raises); reports ONLY ``grader_ok``, ``grader_calls``, ``missing_boxed``, ``truncated``
         — NEVER accuracy, correctness, or gain!
      6. Server-side aggregate mean NLL on the SAME batch of training text is strictly lower for
         each trained adapter than ``student-base`` (proves adapter truly took effect in vLLM!).
    """
    m_a = adapter_name(min_tier, "A")
    m_b = adapter_name(min_tier, "B")
    smoke_models = [BASE_MODEL_NAME, m_a, m_b]

    # Load exact half examples for ownership & NLL checks
    ex_by_half: Dict[str, List[Dict[str, Any]]] = {}
    sids_by_half: Dict[str, List[str]] = {}
    for h in ("A", "B"):
        ex_p = run_dir / "prepared" / f"train_examples_half_{h}.jsonl"
        rows = [json.loads(ln) for ln in ex_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ex_by_half[h] = rows
        sids_by_half[h] = sorted({str(r["source_id"]) for r in rows})
    if set(sids_by_half["A"]) & set(sids_by_half["B"]):
        raise RuntimeError("SMOKE FAIL: Half A and Half B share source_ids!")

    for h, name in (("A", m_a), ("B", m_b)):
        ad_dir = run_dir / "adapters" / name
        m = verify_adapter_manifest_for_eval(
            ad_dir,
            expected_name=name,
            expected_half=h,
            expected_epochs=min_tier,
            expected_lora_r=lora_r,
            expected_seed=seed,
            expected_lr=lr,
            expected_lora_alpha=lora_alpha,
            expected_lora_dropout=lora_dropout,
            expected_batch_size=batch_size,
            expected_max_seq_len=max_seq_len,
            expected_save_dtype=save_dtype,
            expected_source_ids=sids_by_half[h],
            expected_n_dialogues=len(ex_by_half[h]),
        )
        if not m.get("loss_decreased"):
            raise RuntimeError(f"SMOKE FAIL: loss did not decrease for {name}")

    verify_server_models(api_bases, smoke_models, fetch_fn=fetch_models_fn)

    exam_items_p = run_dir / "prepared" / "exam_items.jsonl"
    items = [json.loads(ln) for ln in exam_items_p.read_text(encoding="utf-8").splitlines() if ln.strip()][:n_items]
    if not items:
        raise ValueError("No prepared exam items available for smoke-verify")

    def _default_smoke_call(api_base: str, model_name: str, messages: list, s: int) -> Tuple[str, Optional[str], str]:
        import openai

        cli = openai.OpenAI(base_url=api_base, api_key="EMPTY", timeout=180.0, max_retries=1)
        resp = cli.chat.completions.create(
            model=model_name,
            messages=messages,
            n=1,
            temperature=0.6,
            max_tokens=int(max_tokens),
            seed=s,
        )
        ch = resp.choices[0] if resp.choices else None
        txt = str((ch.message.content if ch and ch.message else "") or "")
        fr = str(getattr(ch, "finish_reason", "") or "")
        return txt, getattr(resp, "model", None), fr

    caller = smoke_call_fn or _default_smoke_call
    grader = grader_fn or make_rule_grader(allow_simple_fallback=False)
    counts: Dict[str, Dict[str, Any]] = {}
    total_calls = 0
    total_grader_calls = 0
    total_missing_boxed = 0
    total_truncated = 0
    for idx, m_name in enumerate(smoke_models):
        non_empty = 0
        min_len = None
        m_grader_calls = 0
        m_missing_boxed = 0
        m_truncated = 0
        for j, it in enumerate(items):
            msgs = build_closed_book_messages(str(it["problem"]))
            api_base = api_bases[(idx + j) % len(api_bases)]
            raw_ret = caller(api_base, m_name, msgs, seed + idx * 13 + j)
            txt, ret_model = raw_ret[0], raw_ret[1]
            fr = str(raw_ret[2]) if len(raw_ret) >= 3 else ""
            check_response_model_identity(m_name, ret_model)
            total_calls += 1
            ln_txt = len(str(txt).strip())
            if ln_txt > 0:
                non_empty += 1
            min_len = ln_txt if min_len is None else min(min_len, ln_txt)
            is_trunc = fr.lower() == "length"
            if is_trunc:
                m_truncated += 1
                total_truncated += 1
            # Round 2 Item 1: invoke real grader to catch broken grading before training 6 students.
            # NEVER store, aggregate, print, or return accuracy / correctness / gain!
            g_res = grader(str(txt), str(it["answer"]))
            if not isinstance(g_res, Mapping) or "acc" not in g_res:
                raise RuntimeError(
                    f"SMOKE FAIL: grader result missing required 'acc' key for model={m_name}"
                )
            m_grader_calls += 1
            total_grader_calls += 1
            is_missing_box = (
                bool(int(g_res["incorrect_format"]))
                if "incorrect_format" in g_res
                else ("\\boxed" not in str(txt))
            )
            if is_missing_box:
                m_missing_boxed += 1
                total_missing_boxed += 1
        # Item 6: ALL replies must be non-empty (100%!)
        if non_empty != len(items):
            raise RuntimeError(
                f"SMOKE FAIL: model {m_name} produced empty reply ({non_empty}/{len(items)} non-empty)!"
            )
        counts[m_name] = {
            "calls": len(items),
            "non_empty": non_empty,
            "min_chars": int(min_len or 0),
            "grader_ok": True,
            "grader_calls": m_grader_calls,
            "missing_boxed": m_missing_boxed,
            "truncated": m_truncated,
        }

    # Item 6: server-side aggregate mean NLL check on SAME training text batch
    if tokenizer is None:
        raise ValueError("tokenizer is required for smoke-verify server-side NLL check")
    nll_checks: Dict[str, Dict[str, float]] = {}
    for idx_h, (h, ad_name) in enumerate((("A", m_a), ("B", m_b))):
        batch_ex = ex_by_half[h][: max(1, min(int(n_nll_examples), len(ex_by_half[h])))]
        api_base = api_bases[idx_h % len(api_bases)]
        base_nll = _compute_batch_nll_via_vllm(
            api_base=api_base,
            model_name=BASE_MODEL_NAME,
            examples=batch_ex,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            nll_call_fn=nll_call_fn,
        )
        ad_nll = _compute_batch_nll_via_vllm(
            api_base=api_base,
            model_name=ad_name,
            examples=batch_ex,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            nll_call_fn=nll_call_fn,
        )
        total_calls += 2 * len(batch_ex)
        if not (ad_nll < base_nll):
            raise RuntimeError(
                f"SMOKE FAIL: adapter {ad_name} did not lower batch NLL vs base on vLLM "
                f"(ad_nll={ad_nll:.6f} >= base_nll={base_nll:.6f}) — adapter may not be active!"
            )
        nll_checks[ad_name] = {
            "base_mean_nll": round(base_nll, 6),
            "adapter_mean_nll": round(ad_nll, 6),
            "n_examples": len(batch_ex),
        }

    return {
        "ok": True,
        "max_tokens_used": int(max_tokens),
        "calls": total_calls,
        "models": counts,
        "grader_ok": True,
        "grader_calls": total_grader_calls,
        "missing_boxed_total": total_missing_boxed,
        "truncated_total": total_truncated,
        "nll_checks": nll_checks,
        "gain_peeked": False,
        "accuracy_reported": False,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-090 Stage 1 orchestrator")
    ap.add_argument("--mode", choices=("prep-only", "smoke-verify", "eval-only", "synthetic"), required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--synth-jsonl", default=DEFAULT_SYNTH_JSONL)
    ap.add_argument("--t023-jsonl", default=DEFAULT_T023_JSONL)
    ap.add_argument("--source-pretest-jsonl", default=DEFAULT_SOURCE_PRETEST_JSONL)
    ap.add_argument("--student-dir", default=DEFAULT_STUDENT_DIR)
    ap.add_argument("--t053-tokenizer-dir", default=DEFAULT_T053_TOKENIZER_DIR)
    ap.add_argument("--t053-qualified-ids-json", default="")
    ap.add_argument("--expected-candidate-problems", type=int, default=DEFAULT_EXPECTED_CANDIDATE_PROBLEMS)
    ap.add_argument("--latex2sympy2-dir", default=DEFAULT_L2S154_SITE_DIR)
    ap.add_argument("--eduardo-repo", default="")
    ap.add_argument("--api-bases", default="")
    ap.add_argument("--tiers", default="1,4,16")
    ap.add_argument("--sample-n", type=int, default=DEFAULT_SAMPLE_PROBLEMS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    ap.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    ap.add_argument("--lora-dropout", type=float, default=DEFAULT_LORA_DROPOUT)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    ap.add_argument("--save-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--k-attempts", type=int, default=DEFAULT_EXAM_K)
    ap.add_argument("--chunk-n", type=int, default=DEFAULT_EXAM_CHUNK_N)
    ap.add_argument("--concurrency-per-gpu", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=DEFAULT_EXAM_TEMP)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_EXAM_MAX_TOKENS)
    ap.add_argument("--n-boot", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    ap.add_argument("--skip-student-dir-check", action="store_true")
    ap.add_argument("--skip-deps-check", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--confirm-stage1-approved", action="store_true")
    ap.add_argument("--verdict-mode", default="any_tier_ci_low_gt_0", choices=("any_tier_ci_low_gt_0", "bonferroni_alpha", "min_passing_tiers", "specific_tier_only"))
    ap.add_argument("--verdict-alpha", type=float, default=DEFAULT_BOOTSTRAP_ALPHA)
    ap.add_argument("--verdict-min-gain", type=float, default=0.0)
    ap.add_argument("--verdict-min-passing-tiers", type=int, default=1)
    ap.add_argument("--verdict-specific-tier", type=int, default=0)
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    assert_not_forbidden_path(run_dir)
    tiers = _parse_tiers(args.tiers)
    verdict_cfg = VerdictConfig(
        mode=args.verdict_mode,
        alpha=args.verdict_alpha,
        min_gain_threshold=args.verdict_min_gain,
        min_passing_tiers=args.verdict_min_passing_tiers,
        specific_tier=args.verdict_specific_tier,
        tiers=tiers,
    )

    if args.mode in ("smoke-verify", "eval-only") and not args.confirm_stage1_approved:
        print("ERROR: Stage 1 GPU execution is locked; pass --confirm-stage1-approved only after dual review approval.")
        return 3

    binding_meta = {
        "tiers": tiers,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "batch_size": args.batch_size,
        "max_seq_len": args.max_seq_len,
        "save_dtype": args.save_dtype,
        "k_attempts": args.k_attempts,
        "chunk_n": args.chunk_n,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }

    if args.mode == "synthetic":
        syn_in = _make_synthetic_inputs(run_dir / "synth_inputs", n_problems=20)
        prep = prepare_dataset_and_examples(
            run_dir=run_dir,
            synth_jsonl=syn_in["synth"],
            t023_jsonl=syn_in["t023"],
            source_pretest_jsonl=syn_in["pre"],
            sample_n=16,
            seed=args.seed,
            student_system_prompt_tmpl=FALLBACK_STUDENT_SYSTEM_PROMPT,
            expected_candidate_problems=20,
            binding_meta=binding_meta,
        )
        adapters_dir = run_dir / "adapters"
        train_metrics: Dict[str, Dict[str, Any]] = {}
        min_tier = min(tiers)
        ordered_jobs = [(min_tier, "A"), (min_tier, "B")] + [
            (ep, h) for ep in tiers if ep != min_tier for h in ("A", "B")
        ]
        for ep, h in ordered_jobs:
            name = adapter_name(ep, h)
            ad_dir = adapters_dir / name
            ex_file = prep["data_dir"] / f"train_examples_half_{h}.jsonl"
            rc = train_main(
                [
                    "--mode", "synthetic",
                    "--examples-jsonl", str(ex_file),
                    "--out-dir", str(ad_dir),
                    "--half", h,
                    "--epochs", str(ep),
                    "--lr", str(args.lr),
                    "--lora-r", str(args.lora_r),
                    "--lora-alpha", str(args.lora_alpha),
                    "--lora-dropout", str(args.lora_dropout),
                    "--batch-size", str(args.batch_size),
                    "--max-seq-len", str(args.max_seq_len),
                    "--save-dtype", str(args.save_dtype),
                    "--seed", str(args.seed),
                    "--resume",
                ]
            )
            if rc != 0:
                raise RuntimeError(f"Synthetic training failed for {name}")
            exp_sids = prep["binding"][f"half_{h}_source_ids"]
            m = verify_adapter_manifest_for_eval(
                ad_dir,
                expected_name=name,
                expected_half=h,
                expected_epochs=ep,
                expected_lora_r=args.lora_r,
                expected_seed=args.seed,
                expected_lr=args.lr,
                expected_lora_alpha=args.lora_alpha,
                expected_lora_dropout=args.lora_dropout,
                expected_batch_size=args.batch_size,
                expected_max_seq_len=args.max_seq_len,
                expected_save_dtype=args.save_dtype,
                expected_source_ids=exp_sids,
                expected_n_dialogues=16,
            )
            if not m["loss_decreased"]:
                raise RuntimeError(f"Smoke failed: loss did not decrease for {name}")
            train_metrics[name] = m

        m_names = list(all_model_names(tiers))
        verify_server_models(["http://synthetic/v1"], m_names, fetch_fn=lambda _: m_names)
        exam_res = run_closed_book_exam(
            exam_items=prep["exam_items"],
            model_names=m_names,
            records_jsonl=run_dir / "exam" / "exam_records.jsonl",
            generate_chunk_fn=_make_synthetic_generator(),
            k_attempts=args.k_attempts,
            chunk_n=args.chunk_n,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            base_seed=args.seed,
            resume=True,
            progress_every=0,
        )
        stats_out = compute_full_stats(
            records=exam_res["records"],
            expected_items=prep["exam_items"],
            train_metrics=train_metrics,
            verdict_cfg=verdict_cfg,
            n_boot=min(args.n_boot, 1000),
            seed=args.seed,
            expected_k=args.k_attempts,
            validate=True,
        )
        _write_json_0600(run_dir / "summary" / "t090_stage1_summary.json", stats_out)
        _print_machine_summary(
            status="T090_STAGE1_SYNTHETIC_DONE",
            rc=0,
            calls=exam_res["summary"]["calls"],
            failures=exam_res["summary"]["failures"],
            stats_out=stats_out,
            prep_summary=prep["prep_summary"],
        )
        return 0

    # Live sub-modes
    if not args.skip_deps_check:
        check_pinned_grading_deps(
            expected_l2s_dir=args.latex2sympy2_dir,
            forbidden_env_roots=FORBIDDEN_ENV_ROOTS,
        )

    stu_prompt = _load_student_system_prompt(args.eduardo_repo)
    if args.mode == "prep-only":
        stu_dir = Path(args.student_dir)
        stu_tok = None
        t053_tok_fn = None
        qual_ids = None
        if not args.skip_student_dir_check:
            _verify_student_dir_no_hash(stu_dir)
            # Item 5: strict tokenizer load (fail loudly if missing/broken!)
            stu_tok = _load_local_tokenizer_strict(stu_dir, label="student_8b")
        if args.t053_qualified_ids_json:
            qual_ids = _load_qualified_segment_ids(Path(args.t053_qualified_ids_json))
        elif not args.skip_student_dir_check:
            t053_tok = _load_local_tokenizer_strict(Path(args.t053_tokenizer_dir), label="t053_qwen36")
            t053_tok_fn = lambda s: len(t053_tok.encode(str(s or ""), add_special_tokens=False))
        prep = prepare_dataset_and_examples(
            run_dir=run_dir,
            synth_jsonl=Path(args.synth_jsonl),
            t023_jsonl=Path(args.t023_jsonl),
            source_pretest_jsonl=Path(args.source_pretest_jsonl) if args.source_pretest_jsonl else None,
            sample_n=args.sample_n,
            seed=args.seed,
            student_system_prompt_tmpl=stu_prompt,
            t053_token_count_fn=t053_tok_fn,
            t053_qualified_segment_ids=qual_ids,
            expected_candidate_problems=args.expected_candidate_problems,
            student_tokenizer=stu_tok,
            max_seq_len=args.max_seq_len,
            binding_meta=binding_meta,
        )
        _print_machine_summary(status="T090_PREP_DONE", rc=0, calls=0, failures=0, prep_summary=prep["prep_summary"])
        return 0

    if args.mode == "smoke-verify":
        api_bases = [x.strip() for x in args.api_bases.split(",") if x.strip()]
        if not api_bases:
            raise ValueError("--api-bases required for smoke-verify")
        stu_dir = Path(args.student_dir)
        if not args.skip_student_dir_check:
            _verify_student_dir_no_hash(stu_dir)
        stu_tok = _load_local_tokenizer_strict(stu_dir, label="student_8b")
        res = run_smoke_verify(
            run_dir=run_dir,
            api_bases=api_bases,
            min_tier=min(tiers),
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lr=args.lr,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            save_dtype=args.save_dtype,
            seed=args.seed,
            max_tokens=args.max_tokens,
            tokenizer=stu_tok,
        )
        print("status: T090_SMOKE_VERIFY_OK")
        print("rc: 0")
        print(f"calls: {res['calls']}")
        print("failures: 0")
        print(f"gain_peeked: {res['gain_peeked']}")
        print(f"accuracy_reported: {res['accuracy_reported']}")
        print(f"smoke_grader_ok: {res['grader_ok']}")
        print(f"smoke_grader_calls: {res['grader_calls']}")
        print(f"smoke_missing_boxed_total: {res['missing_boxed_total']}")
        print(f"smoke_truncated_total: {res['truncated_total']}")
        print(f"max_tokens_used: {res['max_tokens_used']}")
        print(f"smoke_models: {json.dumps(res['models'], sort_keys=True)}")
        print(f"smoke_nll_checks: {json.dumps(res['nll_checks'], sort_keys=True)}")
        return 0

    if args.mode == "eval-only":
        if not args.skip_student_dir_check:
            _verify_student_dir_no_hash(Path(args.student_dir))
        exam_items_p = run_dir / "prepared" / "exam_items.jsonl"
        if not exam_items_p.is_file():
            raise FileNotFoundError(f"Prepared exam_items.jsonl missing: {exam_items_p}")
        exam_items = [json.loads(ln) for ln in exam_items_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        prep_summary = json.loads((run_dir / "prepared" / "prep_summary.json").read_text(encoding="utf-8"))
        binding_p = run_dir / "prepared" / "run_binding.json"
        binding = json.loads(binding_p.read_text(encoding="utf-8"))
        expected_binding = _build_run_binding(
            half_a_sids=binding["half_A_source_ids"],
            half_b_sids=binding["half_B_source_ids"],
            exam_items=exam_items,
            tiers=tiers,
            sample_n=args.sample_n,
            seed=args.seed,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            save_dtype=args.save_dtype,
            k_attempts=args.k_attempts,
            chunk_n=args.chunk_n,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        _verify_run_binding_matches(binding_p, expected_binding)

        m_names = list(all_model_names(tiers))
        train_metrics = {}
        for ep in tiers:
            for h in ("A", "B"):
                name = adapter_name(ep, h)
                ad_dir = run_dir / "adapters" / name
                train_metrics[name] = verify_adapter_manifest_for_eval(
                    ad_dir,
                    expected_name=name,
                    expected_half=h,
                    expected_epochs=ep,
                    expected_lora_r=args.lora_r,
                    expected_seed=args.seed,
                    expected_lr=args.lr,
                    expected_lora_alpha=args.lora_alpha,
                    expected_lora_dropout=args.lora_dropout,
                    expected_batch_size=args.batch_size,
                    expected_max_seq_len=args.max_seq_len,
                    expected_save_dtype=args.save_dtype,
                    expected_source_ids=binding[f"half_{h}_source_ids"],
                    expected_n_dialogues=args.sample_n,
                )
        api_bases = [x.strip() for x in args.api_bases.split(",") if x.strip()]
        if not api_bases:
            raise ValueError("--api-bases required for eval-only")
        verify_server_models(api_bases, m_names)
        exam_res = run_closed_book_exam(
            exam_items=exam_items,
            model_names=m_names,
            records_jsonl=run_dir / "exam" / "exam_records.jsonl",
            api_bases=api_bases,
            k_attempts=args.k_attempts,
            chunk_n=args.chunk_n,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            base_seed=args.seed,
            resume=args.resume,
            concurrency_per_gpu=args.concurrency_per_gpu,
        )
        stats_out = compute_full_stats(
            records=exam_res["records"],
            expected_items=exam_items,
            train_metrics=train_metrics,
            verdict_cfg=verdict_cfg,
            n_boot=args.n_boot,
            seed=args.seed,
            expected_k=args.k_attempts,
            validate=True,
        )
        _write_json_0600(run_dir / "summary" / "t090_stage1_summary.json", stats_out)
        _print_machine_summary(
            status="T090_STAGE1_DONE",
            rc=0,
            calls=exam_res["summary"]["calls"],
            failures=exam_res["summary"]["failures"],
            stats_out=stats_out,
            prep_summary=prep_summary,
        )
        return 0

    raise ValueError(f"Unsupported mode dispatch: {args.mode!r}")


if __name__ == "__main__":
    raise SystemExit(main())
