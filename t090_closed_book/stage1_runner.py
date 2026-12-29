"""T-090 Stage 1 orchestrator (smoke -> full train -> closed-book exam -> stats).

Enforces:
  - Hard approval lock (``--confirm-stage1-approved``) in live mode.
  - Smoke phase trains ONLY the smallest tier (ep1_A, ep1_B), checks loss-mask purity,
    loss decrease, adapter manifest integrity, and vLLM serving identity (NO gain peeking!).
  - Full phase trains remaining tiers (ep4, ep16), runs closed-book exam across all 7 models,
    validates zero missing items / duplicate keys / <=1% failure rate, and writes fixed summary.
  - Supports ``--mode synthetic`` for end-to-end cu04 testing with zero GPU/torch/vLLM.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .closed_book_eval import (
    build_closed_book_messages,
    check_response_model_identity,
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
    DEFAULT_EPOCHS_TIERS,
    DEFAULT_EXAM_CHUNK_N,
    DEFAULT_EXAM_K,
    DEFAULT_EXAM_MAX_TOKENS,
    DEFAULT_EXAM_TEMP,
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_R,
    DEFAULT_LR,
    DEFAULT_SAMPLE_PROBLEMS,
    DEFAULT_SEED,
    DEFAULT_SOURCE_PRETEST_JSONL,
    DEFAULT_STUDENT_DIR,
    DEFAULT_SYNTH_JSONL,
    DEFAULT_T023_JSONL,
    LOCKED_STUDENT_SHARD_COUNT,
    LOCKED_STUDENT_TOTAL_BYTES,
    VerdictConfig,
    adapter_name,
    all_model_names,
    assert_not_forbidden_path,
)
from .data_prep import (
    FALLBACK_STUDENT_SYSTEM_PROMPT,
    build_training_examples_for_half,
    select_and_split_dataset,
)
from .stats import compute_full_stats
from .train_student_lora import main as train_main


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


def _try_make_token_counter(student_dir: Path) -> Optional[Any]:
    if not student_dir.is_dir():
        return None
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(student_dir), local_files_only=True, trust_remote_code=False)
        return lambda s: len(tok.encode(str(s or ""), add_special_tokens=False))
    except Exception:
        return None


def prepare_dataset_and_examples(
    *,
    run_dir: Path,
    synth_jsonl: Path,
    t023_jsonl: Path,
    source_pretest_jsonl: Optional[Path],
    sample_n: int,
    seed: int,
    student_system_prompt_tmpl: str,
    token_count_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    ds = select_and_split_dataset(
        synth_jsonl=synth_jsonl,
        t023_jsonl=t023_jsonl,
        source_pretest_jsonl=source_pretest_jsonl,
        seed=seed,
        sample_n=sample_n,
        token_count_fn=token_count_fn,
    )
    data_dir = run_dir / "prepared"
    data_dir.mkdir(parents=True, exist_ok=True)
    ex_a, meta_a = build_training_examples_for_half(
        ds["half_A"], student_system_prompt_tmpl=student_system_prompt_tmpl
    )
    ex_b, meta_b = build_training_examples_for_half(
        ds["half_B"], student_system_prompt_tmpl=student_system_prompt_tmpl
    )
    _write_jsonl_0600(data_dir / "train_examples_half_A.jsonl", ex_a)
    _write_jsonl_0600(data_dir / "train_examples_half_B.jsonl", ex_b)
    _write_jsonl_0600(data_dir / "exam_items.jsonl", ds["exam_items"])
    prep_summary = {
        "selection": ds["summary"],
        "train_half_A": meta_a,
        "train_half_B": meta_b,
    }
    _write_json_0600(data_dir / "prep_summary.json", prep_summary)
    return {
        "data_dir": data_dir,
        "exam_items": ds["exam_items"],
        "prep_summary": prep_summary,
    }


def _make_synthetic_inputs(work_dir: Path, n_problems: int = 24) -> Dict[str, Path]:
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


def _make_synthetic_generator(half_by_sid: Mapping[str, str], *, inject_effect: float = 0.25):
    def _gen(*, api_base: str, model_name: str, messages, n: int, temperature: float, max_tokens: int, seed: int):
        rng = random.Random(seed)
        text = str(messages[0]["content"])
        # Extract expected answer heuristically from synthetic problem wording
        ans = "3" if "Compute y" in text else ("4" if "Solve z" in text else "2")
        p = 0.35
        if "-A" in model_name:
            p = 0.35 + (inject_effect if "Find x" in text else 0.15)
        elif "-B" in model_name:
            p = 0.30
        out = []
        for _ in range(int(n)):
            if rng.random() < p:
                out.append(f"Step by step...\nFinal answer: \\boxed{{{ans}}}")
            else:
                out.append("Step by step...\nFinal answer: \\boxed{999}")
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
        print(f"t053_seg_ge2_problems: {sel.get('t053_seg_ge2_problems')}")
        print(f"t053_turn_clean_ge2_problems: {sel.get('t053_turn_clean_ge2_problems')}")
        print(f"t053_turn_reject_in_ge2: {json.dumps(sel.get('t053_turn_reject_in_ge2', {}), sort_keys=True)}")
        print(f"own_orig_dropped: {sel['dedup_stats'].get('dropped_own_orig_total', 0)}")
        print(f"initial_200_backfilled: {sel['initial_200_backfilled_count']}")
        print(f"exam_items_total: {sel['exam_items_total']}")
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
                f"ci=[{sb['ci_low']:.6f},{sb['ci_high']:.6f}] "
                f"base={sb['untrained_mean']:.6f} untaught={sb['untaught_mean']:.6f} taught={sb['taught_mean']:.6f}"
            )


def run_smoke_verify(
    *,
    run_dir: Path,
    api_bases: Sequence[str],
    min_tier: int,
    lora_r: int,
    seed: int,
    n_items: int = 2,
    max_tokens: int = 128,
    smoke_call_fn: Optional[Any] = None,
    fetch_models_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Verify ep1_A & ep1_B loss decreased, manifests match, servers expose exact IDs,
    and each model produces non-empty replies without errors. Explicitly does NOT compute gain/accuracy.
    """
    m_a = adapter_name(min_tier, "A")
    m_b = adapter_name(min_tier, "B")
    smoke_models = [BASE_MODEL_NAME, m_a, m_b]
    for h, name in (("A", m_a), ("B", m_b)):
        ad_dir = run_dir / "adapters" / name
        m = verify_adapter_manifest_for_eval(
            ad_dir,
            expected_name=name,
            expected_half=h,
            expected_epochs=min_tier,
            expected_lora_r=lora_r,
            expected_seed=seed,
        )
        if not m.get("loss_decreased"):
            raise RuntimeError(f"SMOKE FAIL: loss did not decrease for {name}")
    verify_server_models(api_bases, smoke_models, fetch_fn=fetch_models_fn)

    exam_items_p = run_dir / "prepared" / "exam_items.jsonl"
    items = [json.loads(ln) for ln in exam_items_p.read_text(encoding="utf-8").splitlines() if ln.strip()][:n_items]
    if not items:
        raise ValueError("No prepared exam items available for smoke-verify")

    def _default_smoke_call(api_base: str, model_name: str, messages: list, s: int) -> Tuple[str, Optional[str]]:
        import openai

        cli = openai.OpenAI(base_url=api_base, api_key="EMPTY", timeout=120.0, max_retries=1)
        resp = cli.chat.completions.create(
            model=model_name,
            messages=messages,
            n=1,
            temperature=0.6,
            max_tokens=max_tokens,
            seed=s,
        )
        txt = str((resp.choices[0].message.content if resp.choices and resp.choices[0].message else "") or "")
        return txt, getattr(resp, "model", None)

    caller = smoke_call_fn or _default_smoke_call
    counts: Dict[str, Dict[str, int]] = {}
    total_calls = 0
    for idx, m_name in enumerate(smoke_models):
        non_empty = 0
        min_len = None
        for j, it in enumerate(items):
            msgs = build_closed_book_messages(str(it["problem"]))
            api_base = api_bases[(idx + j) % len(api_bases)]
            txt, ret_model = caller(api_base, m_name, msgs, seed + idx * 13 + j)
            check_response_model_identity(m_name, ret_model)
            total_calls += 1
            ln_txt = len(txt.strip())
            if ln_txt > 0:
                non_empty += 1
            min_len = ln_txt if min_len is None else min(min_len, ln_txt)
        if non_empty <= 0:
            raise RuntimeError(f"SMOKE FAIL: model {m_name} produced 0 non-empty replies!")
        counts[m_name] = {"calls": len(items), "non_empty": non_empty, "min_chars": int(min_len or 0)}
    return {"ok": True, "calls": total_calls, "models": counts, "gain_peeked": False}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-090 Stage 1 orchestrator")
    ap.add_argument("--mode", choices=("prep-only", "smoke-verify", "eval-only", "synthetic"), required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--synth-jsonl", default=DEFAULT_SYNTH_JSONL)
    ap.add_argument("--t023-jsonl", default=DEFAULT_T023_JSONL)
    ap.add_argument("--source-pretest-jsonl", default=DEFAULT_SOURCE_PRETEST_JSONL)
    ap.add_argument("--student-dir", default=DEFAULT_STUDENT_DIR)
    ap.add_argument("--eduardo-repo", default="")
    ap.add_argument("--api-bases", default="")
    ap.add_argument("--tiers", default="1,4,16")
    ap.add_argument("--sample-n", type=int, default=DEFAULT_SAMPLE_PROBLEMS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    ap.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--k-attempts", type=int, default=DEFAULT_EXAM_K)
    ap.add_argument("--chunk-n", type=int, default=DEFAULT_EXAM_CHUNK_N)
    ap.add_argument("--concurrency-per-gpu", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=DEFAULT_EXAM_TEMP)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_EXAM_MAX_TOKENS)
    ap.add_argument("--n-boot", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    ap.add_argument("--skip-student-dir-check", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--confirm-stage1-approved", action="store_true")
    # Configurable verdict rule (Inbox #2 item 2; default literally matches Card v1)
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
        )
        adapters_dir = run_dir / "adapters"
        train_metrics: Dict[str, Dict[str, Any]] = {}
        # Train smallest tier first (smoke direction & loss decrease check, NO gain peeking!)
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
                    "--batch-size", str(args.batch_size),
                    "--seed", str(args.seed),
                    "--resume",
                ]
            )
            if rc != 0:
                raise RuntimeError(f"Synthetic training failed for {name}")
            m = verify_adapter_manifest_for_eval(
                ad_dir,
                expected_name=name,
                expected_half=h,
                expected_epochs=ep,
                expected_lora_r=args.lora_r,
                expected_seed=args.seed,
            )
            if not m["loss_decreased"]:
                raise RuntimeError(f"Smoke failed: loss did not decrease for {name}")
            train_metrics[name] = m

        m_names = list(all_model_names(tiers))
        verify_server_models(["http://synthetic/v1"], m_names, fetch_fn=lambda _: m_names)
        half_by_sid = {it["source_id"]: it["half"] for it in prep["exam_items"]}
        exam_res = run_closed_book_exam(
            exam_items=prep["exam_items"],
            model_names=m_names,
            records_jsonl=run_dir / "exam" / "exam_records.jsonl",
            generate_chunk_fn=_make_synthetic_generator(half_by_sid),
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

    # Live sub-modes (called by scripts/run_stage1.sh after GPU allocation)
    stu_prompt = _load_student_system_prompt(args.eduardo_repo)
    if args.mode == "prep-only":
        stu_dir = Path(args.student_dir)
        if not args.skip_student_dir_check:
            _verify_student_dir_no_hash(stu_dir)
        tok_counter = _try_make_token_counter(stu_dir) if not args.skip_student_dir_check else None
        prep = prepare_dataset_and_examples(
            run_dir=run_dir,
            synth_jsonl=Path(args.synth_jsonl),
            t023_jsonl=Path(args.t023_jsonl),
            source_pretest_jsonl=Path(args.source_pretest_jsonl) if args.source_pretest_jsonl else None,
            sample_n=args.sample_n,
            seed=args.seed,
            student_system_prompt_tmpl=stu_prompt,
            token_count_fn=tok_counter,
        )
        _print_machine_summary(status="T090_PREP_DONE", rc=0, calls=0, failures=0, prep_summary=prep["prep_summary"])
        return 0

    if args.mode == "smoke-verify":
        api_bases = [x.strip() for x in args.api_bases.split(",") if x.strip()]
        if not api_bases:
            raise ValueError("--api-bases required for smoke-verify")
        if not args.skip_student_dir_check:
            _verify_student_dir_no_hash(Path(args.student_dir))
        res = run_smoke_verify(
            run_dir=run_dir,
            api_bases=api_bases,
            min_tier=min(tiers),
            lora_r=args.lora_r,
            seed=args.seed,
        )
        print("status: T090_SMOKE_VERIFY_OK")
        print("rc: 0")
        print(f"calls: {res['calls']}")
        print("failures: 0")
        print(f"gain_peeked: {res['gain_peeked']}")
        print(f"smoke_models: {json.dumps(res['models'], sort_keys=True)}")
        return 0

    if args.mode == "eval-only":
        if not args.skip_student_dir_check:
            _verify_student_dir_no_hash(Path(args.student_dir))
        exam_items_p = run_dir / "prepared" / "exam_items.jsonl"
        if not exam_items_p.is_file():
            raise FileNotFoundError(f"Prepared exam_items.jsonl missing: {exam_items_p}")
        exam_items = [json.loads(ln) for ln in exam_items_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        prep_summary = json.loads((run_dir / "prepared" / "prep_summary.json").read_text(encoding="utf-8"))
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
