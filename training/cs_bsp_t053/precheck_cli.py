"""T-053 pure-CPU precheck (收件箱 T-053 第 3 条 D).

Three steps, 0 GPU, no vLLM, no network, aggregate output only (counts / booleans / hashes; probe
text is sentinel-only):
  1. import every ``training.cs_bsp_t053`` module plus its ``cs_bsp_t051`` / ``cs_bsp_t052`` /
     ``eduardo`` dependencies and run every T-053 unit test (including the torch DPO gradient test);
  2. template probe: render a synthetic 3-turn ``teacher_view`` with ``Qwen3.6-27B`` and
     ``Eduardo-27B`` tokenizers and report whether old ``<think>`` survives, whether the generation
     prefix opens ``<think>``, whether a default system prompt is injected, whether both templates
     behave the same, and whether training-side and eval-side prompts are token-identical;
  3. inventory re-run with ``--missing-tail-policy skip`` and the real 27B tokenizer, plus the
     full-context token length distribution (p50/p90/max) for the ``template`` and ``strip``
     history modes.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import io
import json
import os
import pkgutil
import unittest
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

IMPORT_PACKAGES = (
    "training.cs_bsp_t053",
    "training.cs_bsp_t051",
    "training.cs_bsp_t052",
    "eduardo",
)
TEST_MODULES = (
    "training.cs_bsp_t053.test_cs_bsp_t053",
    "training.cs_bsp_t053.test_cs_bsp_t053_stage0",
)
DPO_GRADIENT_TEST = "test_dpo_nll_margin_rises"
HISTORY_MODES = ("template", "strip", "keep")
MAX_SEQ_LEN_REPORT = 16384


def _pct(sorted_vals: Sequence[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = int(round((len(sorted_vals) - 1) * (q / 100.0)))
    return int(sorted_vals[max(0, min(idx, len(sorted_vals) - 1))])


def step_imports() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pkg_name in IMPORT_PACKAGES:
        try:
            pkg = importlib.import_module(pkg_name)
        except Exception as exc:  # noqa: BLE001 - class name only, never the message
            out[pkg_name] = {"imported": False, "error": type(exc).__name__}
            continue
        names = [pkg_name]
        try:
            names += [
                m.name
                for m in pkgutil.walk_packages(
                    pkg.__path__, pkg.__name__ + ".", onerror=lambda _n: None
                )
            ]
        except Exception as exc:  # noqa: BLE001
            out[pkg_name] = {"imported": True, "walk_error": type(exc).__name__, "failed": {}}
            continue
        failed: dict[str, str] = {}
        n_ok = 0
        for name in names:
            try:
                importlib.import_module(name)
                n_ok += 1
            except Exception as exc:  # noqa: BLE001
                failed[name] = type(exc).__name__
        out[pkg_name] = {
            "imported": True,
            "n_modules": len(names),
            "n_ok": n_ok,
            "n_failed": len(failed),
            "failed": failed,
        }
    return out


def step_tests() -> dict[str, Any]:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite([loader.loadTestsFromName(m) for m in TEST_MODULES])
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    skipped = [t.id() for t, _reason in result.skipped]
    return {
        "tests_run": int(result.testsRun),
        "n_failures": len(result.failures),
        "n_errors": len(result.errors),
        "n_skipped": len(result.skipped),
        "n_passed": int(result.testsRun) - len(result.failures) - len(result.errors) - len(result.skipped),
        "failed_tests": [t.id() for t, _ in list(result.failures) + list(result.errors)],
        "skipped_tests": skipped,
        "dpo_gradient_test_skipped": any(DPO_GRADIENT_TEST in s for s in skipped),
    }


def synthetic_record() -> dict[str, Any]:
    msgs: list[dict[str, str]] = [{"role": "user", "content": "__T053_SENTINEL_OPENING__"}]
    for i in range(1, 4):
        msgs.append(
            {
                "role": "assistant",
                "content": (
                    f"<think>__T053_SENTINEL_THINK_{i}__</think>\n\n"
                    f"__T053_SENTINEL_VISIBLE_{i}__"
                ),
            }
        )
        msgs.append({"role": "user", "content": f"__T053_SENTINEL_REPLY_{i}__"})
    return {
        "source_id": "__T053_SENTINEL_SOURCE__",
        "dialogue_idx": 0,
        "difficulty_bucket": "hard_mid",
        "no_leak": "OK",
        "teaching": "OK",
        "blanked_turns": 0,
        "tutor_turns": 3,
        "ever_solved": True,
        "worked_boxed_correct": True,
        "problem": "__T053_SENTINEL_PROBLEM__",
        "messages": msgs,
    }


def step_train_eval_parity(tokenizer: Any, teacher_prompt_tmpl: str) -> dict[str, Any]:
    from training.cs_bsp_t053.author_render import render_teacher_prompt
    from training.cs_bsp_t053.sft_data_27b import build_examples

    rec = synthetic_record()
    msgs = rec["messages"]
    asst_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    examples, _stats = build_examples(
        [rec],
        tokenizer=tokenizer,
        teacher_prompt_tmpl=teacher_prompt_tmpl,
        history_think="keep",
        missing_tail_policy="skip",
        max_seq_len=10**9,
    )
    teacher_sys = teacher_prompt_tmpl.format(problem=rec["problem"])
    eos = str(getattr(tokenizer, "eos_token", "") or "")
    decoded_by_turn: dict[int, str] = {}
    for ex in examples:
        c = str(ex["completion_text"])
        if eos and c.endswith(eos):
            c = c[: -len(eos)]
        if c.startswith("<think>\n"):
            c = c[len("<think>\n"):]
        decoded_by_turn[int(ex["turn_num"])] = c.strip()
    per_turn: list[dict[str, Any]] = []
    for ex in examples:
        mi = asst_idx[int(ex["turn_num"]) - 1]
        history: list[dict[str, str]] = []
        for hi, m in enumerate(msgs[:mi]):
            content = m["content"]
            if m["role"] == "assistant":
                content = decoded_by_turn.get(asst_idx.index(hi) + 1, content)
            history.append({"role": m["role"], "content": content})
        eval_prompt = render_teacher_prompt(
            tokenizer, teacher_sys, history, enable_thinking=True, preserve_thinking=True
        )
        eval_ids = tokenizer.encode(eval_prompt, add_special_tokens=False)
        train_ids = tokenizer.encode(ex["prompt_text"], add_special_tokens=False)
        per_turn.append(
            {
                "turn_num": int(ex["turn_num"]),
                "n_prompt_tokens": len(train_ids),
                "tokens_identical": bool(train_ids == eval_ids),
            }
        )
    return {
        "n_turns": len(per_turn),
        "all_tokens_identical": bool(per_turn and all(p["tokens_identical"] for p in per_turn)),
        "per_turn": per_turn,
    }


def step_close_only_gate(qwen_dir: Path, eduardo_dir: Path) -> dict[str, Any]:
    """Close-only history form, ``</think>`` token facts, Eduardo parity (inbox T-053 item 5, C6/C7/C9).

    Booleans and counts only; the transcript holds sentinels, never data.
    """
    from transformers import AutoTokenizer

    from training.cs_bsp_t053.author_render import (
        SENTINEL_SYSTEM,
        SENTINEL_THINK,
        render_teacher_prompt,
        synthetic_probe_transcript,
        teacher_view,
    )

    tr = synthetic_probe_transcript(3, close_only=True)
    out: dict[str, Any] = {}

    def _kept(rendered: str) -> bool:
        return all(SENTINEL_THINK.format(i=i) in rendered for i in (1, 2, 3))

    for key, path in (("qwen", qwen_dir), ("eduardo", eduardo_dir)):
        tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        keep = render_teacher_prompt(tok, SENTINEL_SYSTEM, tr, enable_thinking=True, preserve_thinking=True)
        dflt = render_teacher_prompt(tok, SENTINEL_SYSTEM, tr, enable_thinking=True, preserve_thinking=False)
        no_sys = str(
            tok.apply_chat_template(
                [m for m in teacher_view(SENTINEL_SYSTEM, tr) if m["role"] != "system"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
                preserve_thinking=True,
            )
        )
        n_keep = len(tok.encode(keep, add_special_tokens=False))
        n_nosys = len(tok.encode(no_sys, add_special_tokens=False))
        sys_only = len(tok.encode(SENTINEL_SYSTEM, add_special_tokens=False))
        close_id = tok.convert_tokens_to_ids("</think>")
        unk = getattr(tok, "unk_token_id", None)
        added = getattr(tok, "added_tokens_decoder", {}) or {}
        is_special = bool(
            (close_id in set(getattr(tok, "all_special_ids", []) or []))
            or bool(getattr(added.get(close_id), "special", False))
        )
        ids = tok.encode("a</think>b", add_special_tokens=False)
        decoded = tok.decode(ids, skip_special_tokens=True)
        out[key] = {
            "close_only_keep_sentinels_kept_all": bool(_kept(keep)),
            "close_only_default_sentinels_kept_all": bool(_kept(dflt)),
            "preserve_thinking_changes_render": bool(keep != dflt),
            "think_close_is_known_token": bool(close_id is not None and close_id != unk),
            "think_close_is_special_token": bool(is_special),
            "skip_special_decode_eats_close": bool("</think>" not in decoded),
            "with_system_extra_tokens": int(n_keep - n_nosys),
            "system_text_tokens": int(sys_only),
        }
    out["eduardo_preserve_render_identical"] = bool(
        out["eduardo"]["preserve_thinking_changes_render"] is False
    )
    out["gate_pass"] = bool(
        out["qwen"]["close_only_keep_sentinels_kept_all"] and out["eduardo_preserve_render_identical"]
    )
    return out


def step_sft_runtime_check(qwen_dir: Path) -> dict[str, Any]:
    """Verify peft is installed and Qwen3.6-27B HF model class resolves (0 GPU, no weight load)."""
    out: dict[str, Any] = {"peft_available": False, "model_class_resolved": False}
    try:
        import peft

        out["peft_available"] = True
        out["peft_version"] = str(getattr(peft, "__version__", "unknown"))
    except Exception as exc:  # noqa: BLE001
        out["peft_error"] = type(exc).__name__
    try:
        from training.cs_bsp_t053.sft_smoke_27b import resolve_hf_model_class

        cls_name, _cls = resolve_hf_model_class(qwen_dir)
        out["model_class_resolved"] = True
        out["qwen_model_class"] = cls_name
    except Exception as exc:  # noqa: BLE001
        out["model_class_error"] = type(exc).__name__
    out["gate_pass"] = bool(out["peft_available"] and out["model_class_resolved"])
    return out


def step_probe(qwen_dir: Path, eduardo_dir: Path) -> dict[str, Any]:
    from transformers import AutoTokenizer

    from training.cs_bsp_t053.author_render import (
        compare_template_probes,
        probe_three_turn_template,
    )
    from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template

    out: dict[str, Any] = {"qwen_dir_exists": qwen_dir.is_dir(), "eduardo_dir_exists": eduardo_dir.is_dir()}
    probes: dict[str, Any] = {}
    for key, path in (("qwen36_27b", qwen_dir), ("eduardo_27b", eduardo_dir)):
        if not path.is_dir():
            probes[key] = {"status": "TOKENIZER_DIR_MISSING"}
            continue
        try:
            tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
            probes[key] = probe_three_turn_template(tok)
            probes[key]["status"] = "OK"
        except Exception as exc:  # noqa: BLE001
            probes[key] = {"status": "PROBE_FAILED", "error": type(exc).__name__}
    out["probes"] = probes
    if probes.get("qwen36_27b", {}).get("status") == "OK" and probes.get("eduardo_27b", {}).get("status") == "OK":
        out["comparison"] = compare_template_probes(probes["qwen36_27b"], probes["eduardo_27b"])
        try:
            tmpl, sha = load_author_teacher_prompt_template()
            tok = AutoTokenizer.from_pretrained(str(qwen_dir), local_files_only=True, trust_remote_code=False)
            out["train_eval_parity"] = step_train_eval_parity(tok, tmpl)
            out["teacher_prompt_sha256"] = sha
        except Exception as exc:  # noqa: BLE001
            out["train_eval_parity"] = {"status": "FAILED", "error": type(exc).__name__}
    return out


def step_inventory(train_jsonl: Path, tokenizer: Any) -> dict[str, Any]:
    from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template
    from training.cs_bsp_t053.inventory_cli import run_inventory
    from training.cs_bsp_t053.pairs_inventory import load_jsonl
    from training.cs_bsp_t053.sft_data_27b import build_examples

    summary = run_inventory(train_jsonl=train_jsonl, missing_tail_policy="skip", tokenizer=tokenizer)
    stats = summary["turn_stats"]
    sft = summary["sft"]
    dm = summary["dpo_marginal"]
    out: dict[str, Any] = {
        "n_segments": summary["n_segments"],
        "n_problems": summary["n_problems"],
        "n_positive_segments": summary["n_positive_segments"],
        "bucket_segment_counts": summary["bucket_segment_counts"],
        "tokenizer_used": summary["tokenizer_used"],
        "sft_n_segments_eligible": int(sft.get("n_segments_eligible", 0)),
        "sft_n_problems_covered": int(sft.get("n_problems_covered", 0)),
        "sft_n_problems_mid_hard": int(sft.get("n_problems_covered_mid_hard", 0)),
        "sft_mid_hard_share": float(sft.get("mid_hard_share", 0.0)),
        "turns_seen": int(stats.get("turns_seen", 0)),
        "turns_ok": int(stats.get("turns_ok", 0)),
        "turns_tail_moved": int(stats.get("turns_tail_moved", 0)),
        "turns_tail_verbatim": int(stats.get("turns_tail_verbatim", 0)),
        "turns_tail_added": int(stats.get("turns_tail_added", 0)),
        "turns_missing_lines": {
            str(n): int(stats.get("turns_missing_%d_lines" % n, 0)) for n in range(5)
        },
        "turns_rejected": {
            k: int(v) for k, v in sorted(stats.items()) if k.startswith("turns_rejected_")
        },
        "dpo_n_pairs": int(summary["dpo"].get("n_pairs", 0)),
        "dpo_neg_type_marginal_counts": dm["neg_type_marginal_counts"],
        "dpo_pairs_a1_keep_rule": int(dm["n_pairs_with_blanked_or_no_boxed"]),
        "dpo_pairs_with_blanked": int(dm["n_pairs_with_blanked"]),
    }

    rows = load_jsonl(train_jsonl)
    tmpl, _sha = load_author_teacher_prompt_template()
    lengths: dict[str, Any] = {}
    for mode in HISTORY_MODES:
        examples, ex_stats = build_examples(
            rows,
            tokenizer=tokenizer,
            teacher_prompt_tmpl=tmpl,
            missing_tail_policy="skip",
            history_think=mode,
            max_seq_len=10**9,
        )
        lens = sorted(int(e["n_total_tokens"]) for e in examples)
        lengths[mode] = {
            "n_examples": len(lens),
            "p50_tokens": _pct(lens, 50.0),
            "p90_tokens": _pct(lens, 90.0),
            "max_tokens": int(lens[-1]) if lens else 0,
            "n_over_max_seq_len": int(sum(1 for x in lens if x > MAX_SEQ_LEN_REPORT)),
            "segments_with_examples": int(ex_stats.get("segments_with_examples", 0)),
            "problems_covered": int(ex_stats.get("problems_covered", 0)),
            "mid_hard_share": float(ex_stats.get("mid_hard_share", 0.0)),
            "turns_tail_moved": int(ex_stats.get("turns_tail_moved", 0)),
            "turns_tail_verbatim": int(ex_stats.get("turns_tail_verbatim", 0)),
            "examples_think_open_added": int(ex_stats.get("examples_think_open_added", 0)),
            "history_anchor_turns": int(ex_stats.get("history_anchor_turns", 0)),
            "history_anchor_turns_stripped": int(ex_stats.get("history_anchor_turns_stripped", 0)),
            "examples_rejected_prefix_violation": int(
                ex_stats.get("examples_rejected_prefix_violation", 0)
            ),
        }
        del examples
        gc.collect()
    out["context_token_lengths"] = lengths
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-053 pure-CPU precheck (0 GPU)")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--qwen-dir", default="/dev/shm/zhujie_a_group/Qwen3.6-27B")
    ap.add_argument("--eduardo-dir", default="/dev/shm/zhujie_a_group/Eduardo-27b-3bbf17e")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--skip-inventory", action="store_true")
    ap.add_argument("--skip-close-only", action="store_true")
    a = ap.parse_args(argv)

    report: dict[str, Any] = {"steps": {}, "failed_steps": []}

    def _run(name: str, fn) -> None:
        try:
            report["steps"][name] = fn()
        except Exception as exc:  # noqa: BLE001
            report["steps"][name] = {"status": "STEP_FAILED", "error": type(exc).__name__}
            report["failed_steps"].append(name)

    if not a.skip_tests:
        _run("imports", step_imports)
        _run("tests", step_tests)
    if not a.skip_probe:
        _run("probe", lambda: step_probe(Path(a.qwen_dir), Path(a.eduardo_dir)))
    if not a.skip_close_only:
        _run("close_only", lambda: step_close_only_gate(Path(a.qwen_dir), Path(a.eduardo_dir)))
        _run("sft_runtime", lambda: step_sft_runtime_check(Path(a.qwen_dir)))
    if not a.skip_inventory:
        def _inv() -> dict[str, Any]:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(a.qwen_dir, local_files_only=True, trust_remote_code=False)
            return step_inventory(Path(a.train_jsonl), tok)

        _run("inventory", _inv)

    failed = list(report["failed_steps"])
    tests = report["steps"].get("tests") or {}
    if tests and (tests.get("n_failures") or tests.get("n_errors")):
        failed.append("tests")
    imports = report["steps"].get("imports") or {}
    if imports and any(
        (not v.get("imported", False)) or int(v.get("n_failed", 0)) > 0 for v in imports.values()
    ):
        failed.append("imports")
    probe = report["steps"].get("probe") or {}
    probes = probe.get("probes") or {}
    if probe and any(p.get("status") != "OK" for p in probes.values()):
        failed.append("probe")
    if probe and probe.get("train_eval_parity") is not None and not probe["train_eval_parity"].get("all_tokens_identical"):
        failed.append("train_eval_parity")
    co = report["steps"].get("close_only") or {}
    if co and co.get("status") != "STEP_FAILED" and not co.get("gate_pass"):
        failed.append("close_only_gate")
    rt = report["steps"].get("sft_runtime") or {}
    if rt and rt.get("status") != "STEP_FAILED" and not rt.get("gate_pass"):
        failed.append("sft_runtime")
    report["status"] = "DONE" if not failed else "FAILED"
    report["failed_steps"] = sorted(set(failed))

    out = Path(a.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, sort_keys=True)

    print(f"status: {report['status']}")
    print(f"rc: {0 if report['status'] == 'DONE' else 2}")
    print("calls: 0")
    print(f"failures: {len(report['failed_steps'])}")
    print(f"failed_steps: {json.dumps(report['failed_steps'])}")
    for pkg_name, info in sorted(imports.items()):
        if info.get("imported"):
            print(f"import_{pkg_name.replace('.', '_')}: {info.get('n_ok', 0)}/{info.get('n_modules', 0)}")
        else:
            print(f"import_{pkg_name.replace('.', '_')}: FAILED {info.get('error', '')}")
    if tests:
        print(f"tests_run: {tests.get('tests_run', 0)}")
        print(f"tests_passed: {tests.get('n_passed', 0)}")
        print(f"tests_skipped: {tests.get('n_skipped', 0)}")
        print(f"tests_failed: {int(tests.get('n_failures', 0)) + int(tests.get('n_errors', 0))}")
        print(f"dpo_gradient_test_skipped: {bool(tests.get('dpo_gradient_test_skipped'))}")
    if probe:
        cmp_ = probe.get("comparison") or {}
        tep = probe.get("train_eval_parity") or {}
        print(f"probe_qwen_history_think_kept: {bool((probes.get('qwen36_27b') or {}).get('history_think_kept_all'))}")
        print(f"probe_eduardo_history_think_kept: {bool((probes.get('eduardo_27b') or {}).get('history_think_kept_all'))}")
        print(f"probe_qwen_gen_prefix_think_open: {bool((probes.get('qwen36_27b') or {}).get('gen_prefix_has_think_open'))}")
        print(f"probe_eduardo_gen_prefix_think_open: {bool((probes.get('eduardo_27b') or {}).get('gen_prefix_has_think_open'))}")
        print(f"probe_qwen_default_system_injected: {bool((probes.get('qwen36_27b') or {}).get('default_system_injected_when_absent'))}")
        print(f"probe_eduardo_default_system_injected: {bool((probes.get('eduardo_27b') or {}).get('default_system_injected_when_absent'))}")
        print(f"probe_templates_behave_the_same: {bool(cmp_.get('templates_behave_the_same'))}")
        print(f"probe_train_eval_tokens_identical: {bool(tep.get('all_tokens_identical'))}")
    inv = report["steps"].get("inventory") or {}
    if co and co.get("status") != "STEP_FAILED":
        print(f"gate_close_only_keep_kept_qwen: {co['qwen']['close_only_keep_sentinels_kept_all']}")
        print(f"gate_eduardo_preserve_render_identical: {co['eduardo_preserve_render_identical']}")
        print(f"gate_close_only_default_kept_qwen: {co['qwen']['close_only_default_sentinels_kept_all']}")
        print(f"info_think_close_special_qwen: {co['qwen']['think_close_is_special_token']}")
        print(f"info_skip_special_eats_close_qwen: {co['qwen']['skip_special_decode_eats_close']}")
        print(f"info_eduardo_system_extra_tokens: {co['eduardo']['with_system_extra_tokens']}")
        print(f"info_eduardo_system_text_tokens: {co['eduardo']['system_text_tokens']}")
        print(f"info_qwen_system_extra_tokens: {co['qwen']['with_system_extra_tokens']}")
        print(f"gate_close_only_pass: {co['gate_pass']}")
    if rt and rt.get("status") != "STEP_FAILED":
        print(f"gate_peft_available: {rt.get('peft_available')}")
        print(f"info_peft_version: {rt.get('peft_version', 'missing')}")
        print(f"info_qwen_model_class: {rt.get('qwen_model_class', 'unresolved')}")
        print(f"gate_sft_runtime_pass: {rt.get('gate_pass')}")
    if inv and inv.get("status") != "STEP_FAILED":
        print(f"inv_sft_segments_eligible: {inv.get('sft_n_segments_eligible', 0)}")
        print(f"inv_sft_problems_covered: {inv.get('sft_n_problems_covered', 0)}")
        print(f"inv_sft_mid_hard_share: {float(inv.get('sft_mid_hard_share', 0.0)):.4f}")
        print(f"inv_turns_missing_lines: {json.dumps(inv.get('turns_missing_lines', {}), sort_keys=True)}")
        print(f"inv_dpo_pairs: {inv.get('dpo_n_pairs', 0)}")
        print(f"inv_dpo_pairs_a1_keep_rule: {inv.get('dpo_pairs_a1_keep_rule', 0)}")
        print(f"inv_dpo_neg_type_marginal: {json.dumps(inv.get('dpo_neg_type_marginal_counts', {}), sort_keys=True)}")
        for mode, node in sorted((inv.get("context_token_lengths") or {}).items()):
            print(
                f"inv_ctx_tokens_{mode}: n={node.get('n_examples', 0)} "
                f"p50={node.get('p50_tokens', 0)} p90={node.get('p90_tokens', 0)} "
                f"max={node.get('max_tokens', 0)} over16384={node.get('n_over_max_seq_len', 0)} "
                f"history_anchor_stripped={node.get('history_anchor_turns_stripped', 0)}/{node.get('history_anchor_turns', 0)}"
            )
    print(f"report: {out}")
    return 0 if report["status"] == "DONE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
