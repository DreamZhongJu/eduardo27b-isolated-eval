"""Comprehensive unit tests for T-090 Stage 0 (Card v1 + Inbox #1-#4)."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from t090_closed_book.closed_book_eval import (
    FailureLedger,
    ModelMismatchError,
    StopLineExceededError,
    assert_closed_book_no_notes,
    build_closed_book_messages,
    check_response_model_identity,
    run_closed_book_exam,
    verify_adapter_manifest_for_eval,
    verify_server_models,
)
from t090_closed_book.config import (
    BASE_MODEL_NAME,
    VerdictConfig,
    adapter_name,
    estimate_stage1_budget,
)
from t090_closed_book.data_prep import (
    convert_dialogue_to_student_view,
    select_and_split_dataset,
    tokenize_student_example,
    verify_loss_mask_purity,
)
from t090_closed_book.stage1_runner import main as stage1_main
from t090_closed_book.stats import (
    compute_full_stats,
    estimate_method_comparison_mde,
    evaluate_verdict,
    stratified_split_half_gain,
    validate_exam_records,
)


class _WordTokenizer:
    """Minimal deterministic tokenizer for loss-mask unit tests."""

    def __init__(self) -> None:
        self._w2i = {"<pad>": 0}
        self._i2w = {0: "<pad>"}

    def encode(self, text: str, add_special_tokens: bool = False) -> list:
        ids = []
        for tok in str(text).split():
            if tok not in self._w2i:
                idx = len(self._w2i)
                self._w2i[tok] = idx
                self._i2w[idx] = tok
            ids.append(self._w2i[tok])
        return ids or [0]

    def decode(self, ids: list, skip_special_tokens: bool = False) -> str:
        return " ".join(self._i2w.get(int(i), "") for i in ids)


class _ChatTemplateTokenizer(_WordTokenizer):
    """Simulates transformers 5.x + Meta-Llama-3.1-8B-Instruct apply_chat_template."""

    def apply_chat_template(self, messages: list, tokenize: bool = True, add_generation_prompt: bool = False):
        ids = []
        for m in messages:
            ids.extend(self.encode(f"<|start_header_id|>{m['role']}<|end_header_id|>"))
            ids.extend(self.encode(m["content"]))
            ids.extend(self.encode("<|eot_id|>"))
        if add_generation_prompt:
            ids.extend(self.encode("<|start_header_id|>assistant<|end_header_id|>"))
        return {"input_ids": ids}


class TestT090Stage0(unittest.TestCase):
    def test_student_view_and_loss_mask_only_student_replies(self) -> None:
        raw_msgs = [
            {"role": "user", "content": "This is the problem I am trying to understand: Solve 2x=6."},
            {
                "role": "assistant",
                "content": "secret_teacher_thought</think><cs_bsp_memory>mem</cs_bsp_memory><cs_bsp_protocol>p</cs_bsp_protocol>TEACHER_HINT_ALPHA divide both sides by two.",
            },
            {"role": "user", "content": "STUDENT_REPLY_ONE I divide both sides by 2 and get 3."},
            {"role": "assistant", "content": "t2</think>TEACHER_HINT_BETA great job! <end_of_conversation>"},
            {"role": "user", "content": "STUDENT_REPLY_TWO so x equals 3."},
            {"role": "assistant", "content": "t3</think>TRAILING_TEACHER_UNSEEN final summary."},
            {"role": "user", "content": "The conversation with the teacher has ended. Here is a new problem: 9x=9."},
        ]
        sv = convert_dialogue_to_student_view(raw_msgs, original_problem="Solve 2x=6.", include_opening_loss=False)
        self.assertEqual(sv["stats"]["dropped_trailing_hw_req"], 1)
        self.assertEqual(sv["stats"]["dropped_trailing_teacher"], 1)
        self.assertEqual(sv["stats"]["student_loss_turns"], 2)

        for t in sv["turns"]:
            if t["source_role"] == "teacher":
                self.assertEqual(t["role"], "user")
                self.assertFalse(t["compute_loss"])
            if t["source_role"] == "student_opening":
                self.assertEqual(t["role"], "assistant")
                self.assertFalse(t["compute_loss"])

        # Test both fallback tokenizer and transformers-5.x-like chat-template tokenizer
        for tok in (_WordTokenizer(), _ChatTemplateTokenizer()):
            tk = tokenize_student_example(sv, tok, max_seq_len=512)
            pur = verify_loss_mask_purity(sv, tk, tok)
            self.assertTrue(pur["ok"])
            sup_text = tok.decode([i for i, l in zip(tk["input_ids"], tk["labels"]) if l != -100])
            self.assertIn("STUDENT_REPLY_ONE", sup_text)
            self.assertIn("STUDENT_REPLY_TWO", sup_text)
            self.assertNotIn("TEACHER_HINT_ALPHA", sup_text)
            self.assertNotIn("TEACHER_HINT_BETA", sup_text)
            self.assertNotIn("TRAILING_TEACHER_UNSEEN", sup_text)
            self.assertNotIn("secret_teacher_thought", sup_text)
            self.assertNotIn("This is the problem", sup_text)

    def test_swap_a_b_flips_sign_and_global_offset_cancels(self) -> None:
        items = []
        for i in range(10):
            half = "A" if i < 5 else "B"
            items.append(
                {
                    "item_type": "homework",
                    "line": "self_built",
                    "source_id": f"p{i}",
                    "variant_id": "v1",
                    "half": half,
                    "problem": f"P{i}",
                    "answer": "1",
                    "p_pre": 0.3,
                    "pre_ge90": False,
                }
            )
            items.append(
                {
                    "item_type": "original",
                    "line": "original",
                    "source_id": f"p{i}",
                    "variant_id": "__orig__",
                    "half": half,
                    "problem": f"O{i}",
                    "answer": "1",
                    "p_pre": 0.3,
                    "pre_ge90": False,
                }
            )

        def _make_recs(a_boost_on_a: float, b_boost_on_b: float, a_global: float, b_global: float):
            recs = []
            for it in items:
                is_a = it["half"] == "A"
                for m, acc in (
                    (BASE_MODEL_NAME, 0.25),
                    (adapter_name(1, "A"), 0.25 + a_global + (a_boost_on_a if is_a else 0.0)),
                    (adapter_name(1, "B"), 0.25 + b_global + (b_boost_on_b if not is_a else 0.0)),
                ):
                    recs.append(
                        {
                            "model_name": m,
                            "item_type": it["item_type"],
                            "line": it["line"],
                            "source_id": it["source_id"],
                            "variant_id": it["variant_id"],
                            "half": it["half"],
                            "n_attempts": 16,
                            "n_scored": 16,
                            "n_failed": 0,
                            "accuracy": acc,
                        }
                    )
            return recs

        vcfg = VerdictConfig(tiers=(1,))
        # 1) Global offset (student A is +0.30 better everywhere, zero learning) -> gain == 0.0 exact!
        res_null = compute_full_stats(
            records=_make_recs(0.0, 0.0, 0.30, 0.0),
            expected_items=items,
            verdict_cfg=vcfg,
            n_boot=200,
            seed=42,
        )
        self.assertAlmostEqual(res_null["tiers"]["1"]["lines"]["self_built"]["gain"], 0.0, places=9)

        # 2) Swap A and B models -> gain flips sign exact!
        recs_pos = _make_recs(0.20, 0.10, 0.15, 0.0)
        recs_swap = []
        for r in recs_pos:
            rc = dict(r)
            if rc["model_name"] == adapter_name(1, "A"):
                rc["model_name"] = adapter_name(1, "B")
            elif rc["model_name"] == adapter_name(1, "B"):
                rc["model_name"] = adapter_name(1, "A")
            recs_swap.append(rc)

        r1 = compute_full_stats(records=recs_pos, expected_items=items, verdict_cfg=vcfg, n_boot=300, seed=42)
        r2 = compute_full_stats(records=recs_swap, expected_items=items, verdict_cfg=vcfg, n_boot=300, seed=42)
        g1 = r1["tiers"]["1"]["lines"]["self_built"]
        g2 = r2["tiers"]["1"]["lines"]["self_built"]
        self.assertAlmostEqual(g1["gain"], 0.15, places=9)
        self.assertAlmostEqual(g2["gain"], -0.15, places=9)
        self.assertAlmostEqual(g1["ci_low"], -g2["ci_high"], places=9)

    def test_mandatory_own_orig_drop_backfill_and_cross_half_drop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            synth_p = root / "synth.jsonl"
            t023_p = root / "t023.jsonl"
            pre_p = root / "pre.jsonl"
            synth_lines, t023_lines, pre_lines = [], [], []
            for i in range(10):
                sid = f"p{i:02d}"
                orig = f"UNIQUE_ORIG_{i}: Calculate the exact sum of {i+10} and {i+20} carefully."
                for d in range(2):
                    # Make p09 have 1 empty visible turn to test 505 vs 504 telemetry!
                    t_msg = "t</think>   " if (i == 9 and d == 1) else "t</think>Helpful hint."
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
                                "messages": [
                                    {"role": "user", "content": f"This is the problem I am trying to understand: {orig}"},
                                    {"role": "assistant", "content": t_msg},
                                    {"role": "user", "content": "OK got it."},
                                ],
                            }
                        )
                    )
                if i in (0, 1):
                    # ONLY homework matches its OWN original problem -> must be dropped & backfilled!
                    variants = [
                        {
                            "variant_id": "v_auth_own",
                            "origin": "paper_transfer",
                            "problem": orig,
                            "answer": "1",
                            "n_correct_hybrid": 5,
                            "n_scored": 16,
                        }
                    ]
                elif i == 2:
                    # One homework collides with p03's original problem (cross-half test)
                    variants = [
                        {
                            "variant_id": "v_self_dup_p3",
                            "origin": "self_generated",
                            "problem": "UNIQUE_ORIG_3: Calculate the exact sum of 13 and 23 carefully.",
                            "answer": "36",
                            "n_correct_hybrid": 4,
                            "n_scored": 16,
                        },
                        {
                            "variant_id": "v_self_ok",
                            "origin": "self_generated",
                            "problem": f"ALT_SELF_{i}: Find y if 3y = 12.",
                            "answer": "4",
                            "n_correct_hybrid": 4,
                            "n_scored": 16,
                        },
                    ]
                else:
                    variants = [
                        {
                            "variant_id": "v_self",
                            "origin": "self_generated",
                            "problem": f"ALT_SELF_{i}: Find y if {i+2}y = {2*(i+2)}.",
                            "answer": "2",
                            "n_correct_hybrid": 4,
                            "n_scored": 16,
                        },
                        {
                            "variant_id": "v_auth",
                            "origin": "paper_transfer",
                            "problem": f"ALT_SELF_{i}: Find y if {i+2}y\\,=\\,{2*(i+2)}.",  # NFKC dup -> dropped!
                            "answer": "2",
                            "n_correct_hybrid": 4,
                            "n_scored": 16,
                        },
                    ]
                t023_lines.append(
                    json.dumps(
                        {
                            "source_id": sid,
                            "split": "train",
                            "source_problem": orig,
                            "source_answer": "1",
                            "variants": variants,
                        }
                    )
                )
                pre_lines.append(json.dumps({"source_id": sid, "n_correct": 4, "n_scored": 16}))

            synth_p.write_text("\n".join(synth_lines) + "\n", encoding="utf-8")
            t023_p.write_text("\n".join(t023_lines) + "\n", encoding="utf-8")
            pre_p.write_text("\n".join(pre_lines) + "\n", encoding="utf-8")

            ds = select_and_split_dataset(
                synth_jsonl=synth_p,
                t023_jsonl=t023_p,
                source_pretest_jsonl=pre_p,
                seed=42,
                sample_n=6,
                expected_candidate_problems=9,
            )
            s = ds["summary"]
            self.assertEqual(s["t053_seg_ge2_problems"], 10)
            self.assertEqual(s["t053_turn_clean_candidate_problems"], 9)
            self.assertEqual(s["t053_turn_reject_reasons"]["empty_visible"], 1)
            self.assertEqual(s["problems_emptied_by_collision_drop"], 2)
            self.assertEqual(s["candidate_orig_collision_stats"]["hit_own_author_exact"], 2)
            self.assertEqual(s["half_a_problems"], 3)
            self.assertEqual(s["half_b_problems"], 3)
            self.assertEqual(s["decision_mode"], "A_all_candidate_originals_pre_draw")
            chosen_ids = {p["source_id"] for p in (ds["half_A"] + ds["half_B"])}
            self.assertNotIn("p00", chosen_ids)
            self.assertNotIn("p01", chosen_ids)
            self.assertNotIn("p09", chosen_ids)

    def test_closed_book_no_notes_and_wrong_student_detection(self) -> None:
        msgs = build_closed_book_messages("What is 2 + 2?")
        assert_closed_book_no_notes(msgs, forbidden_lesson_snippets=["subtract seven from both sides"])
        with self.assertRaises(AssertionError):
            assert_closed_book_no_notes([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}])
        with self.assertRaises(AssertionError):
            assert_closed_book_no_notes([{"role": "user", "content": "Try (hidden) here."}])
        with self.assertRaises(AssertionError):
            assert_closed_book_no_notes(
                [{"role": "user", "content": "Solve using subtract seven from both sides."}],
                forbidden_lesson_snippets=["subtract seven from both sides"],
            )

        with tempfile.TemporaryDirectory() as td:
            ad_dir = Path(td) / "ep1A"
            ad_dir.mkdir()
            (ad_dir / "adapter_model.safetensors").write_bytes(b"12345")
            (ad_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (ad_dir / "adapter_manifest.json").write_text(
                json.dumps(
                    {
                        "adapter_name": "student-ep1-A",
                        "half": "A",
                        "epochs": 1,
                        "lora_r": 16,
                        "seed": 42,
                        "adapter_bytes": 5,
                    }
                ),
                encoding="utf-8",
            )
            # Right adapter passes
            verify_adapter_manifest_for_eval(
                ad_dir, expected_name="student-ep1-A", expected_half="A", expected_epochs=1, expected_lora_r=16, expected_seed=42
            )
            # Wrong half raises
            with self.assertRaises(ModelMismatchError):
                verify_adapter_manifest_for_eval(
                    ad_dir, expected_name="student-ep1-B", expected_half="B", expected_epochs=1, expected_lora_r=16, expected_seed=42
                )
        with self.assertRaises(ModelMismatchError):
            verify_server_models(["http://s0/v1"], ["student-base", "student-ep1-A"], fetch_fn=lambda _: ["student-base"])
        with self.assertRaises(ModelMismatchError):
            check_response_model_identity("student-ep1-A", "student-ep1-B")

    def test_missing_duplicate_and_stop_line(self) -> None:
        items = [{"item_type": "homework", "source_id": "p0", "variant_id": "v0"}]
        models = [BASE_MODEL_NAME]
        good = {"model_name": BASE_MODEL_NAME, "item_type": "homework", "source_id": "p0", "variant_id": "v0", "n_attempts": 16, "n_scored": 16, "n_failed": 0, "accuracy": 0.5}
        validate_exam_records([good], expected_items=items, expected_models=models, expected_k=16)
        with self.assertRaises(ValueError):
            validate_exam_records([], expected_items=items, expected_models=models, expected_k=16)
        with self.assertRaises(ValueError):
            validate_exam_records([good, good], expected_items=items, expected_models=models, expected_k=16)

        led = FailureLedger(max_rate=0.01)
        led.record(n_attempts=100, n_failed=1)  # == max(1, 100*0.01) -> allowed
        with self.assertRaises(StopLineExceededError):
            led.record(n_attempts=10, n_failed=1)  # 2 > max(1, 110*0.01)=1.1 -> abort!

    def test_resume_retried_slot_no_duplicate_and_mde_verdict_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rec_p = Path(td) / "exam_records.jsonl"
            items = [
                {"item_type": "homework", "line": "self_built", "source_id": f"p{i}", "variant_id": "v0", "half": "A", "problem": "1+1=?", "answer": "2"}
                for i in range(8)
            ]
            # First run: 1 failed attempt out of 128 attempts (0.78% <= 1%)
            calls_seen = {"n": 0}
            def _gen_first(**kw):
                calls_seen["n"] += 1
                if calls_seen["n"] == 1:
                    return ["\\boxed{2}"] * 7, 1
                return ["\\boxed{2}"] * kw["n"], 0
            run_closed_book_exam(exam_items=items, model_names=[BASE_MODEL_NAME], records_jsonl=rec_p, generate_chunk_fn=_gen_first, k_attempts=16, chunk_n=8, resume=True, progress_every=0)
            # Second run retries ONLY the 1 failed slot cleanly without duplicate-key crash!
            def _gen_retry(**kw):
                return ["\\boxed{2}"] * kw["n"], 0
            res2 = run_closed_book_exam(exam_items=items, model_names=[BASE_MODEL_NAME], records_jsonl=rec_p, generate_chunk_fn=_gen_retry, k_attempts=16, chunk_n=8, resume=True, progress_every=0)
            self.assertEqual(res2["summary"]["calls"], 144)
            self.assertEqual(res2["summary"]["failures"], 1)
            self.assertTrue(res2["summary"]["retried_existing_slot"])
            lines = [ln for ln in rec_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 8)

            # Strict end-of-run 1% check: 1 failure in 32 attempts (3.125% > 1%) MUST raise!
            strict_led = FailureLedger(max_rate=0.01)
            strict_led.record(n_attempts=32, n_failed=1)  # allowed mid-run (1 <= max(1, 0.32))
            with self.assertRaises(StopLineExceededError):
                strict_led.assert_final_ok()

        # Inbox #2 item 1: MDE formula check
        mde = estimate_method_comparison_mde(ci_width=0.10, se_boot=0.10 / (2 * 1.959963984540054), n_total=200, n_per_method=100)
        self.assertAlmostEqual(mde["scale_factor_indep_100v100"], 2.0, places=5)
        self.assertAlmostEqual(mde["mde_80pct_alpha05_indep"], 0.142942, places=4)

        # Inbox #2 item 2: configurable verdict rules
        fake_tiers = {
            1: {"lines": {"self_built": {"available": True, "gain": 0.08, "ci_low": 0.01, "taught_mean": 0.20, "untrained_mean": 0.30}, "original": {"available": True, "gain": 0.02, "ci_low": -0.01}}},
            4: {"lines": {"self_built": {"available": True, "gain": 0.02, "ci_low": -0.02, "taught_mean": 0.32, "untrained_mean": 0.30}, "original": {"available": True, "gain": 0.10, "ci_low": 0.03}}},
            16: {"lines": {"self_built": {"available": True, "gain": 0.01, "ci_low": -0.03, "taught_mean": 0.31, "untrained_mean": 0.30}, "original": {"available": True, "gain": 0.12, "ci_low": 0.05}}},
        }
        v_def = evaluate_verdict(fake_tiers, VerdictConfig(mode="any_tier_ci_low_gt_0"))
        self.assertEqual(v_def["verdict"], "LEARNED_DETECTED_TAUGHT_WORSE_THAN_BASE")
        v_min2 = evaluate_verdict(fake_tiers, VerdictConfig(mode="min_passing_tiers", min_passing_tiers=2))
        self.assertEqual(v_min2["verdict"], "MEMORIZED_ORIGINALS_ONLY")
        v_ep16 = evaluate_verdict(fake_tiers, VerdictConfig(mode="specific_tier_only", specific_tier=16))
        self.assertEqual(v_ep16["verdict"], "MEMORIZED_ORIGINALS_ONLY")

    def test_stage1_runner_synthetic_e2e_and_approval_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / "s1"
            # Locked without --confirm-stage1-approved
            rc_lock = stage1_main(["--mode", "eval-only", "--run-dir", str(rd)])
            self.assertEqual(rc_lock, 3)
            # Full synthetic pipeline end-to-end
            rc_syn = stage1_main(["--mode", "synthetic", "--run-dir", str(rd), "--tiers", "1,4,16", "--k-attempts", "16", "--chunk-n", "8"])
            self.assertEqual(rc_syn, 0)
            summary = json.loads((rd / "summary" / "t090_stage1_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["validation"]["ok"])
            self.assertIsNotNone(summary["reference_mde_100v100"]["mde_80pct_alpha05_indep"])

    def test_concurrent_multi_gpu_exam_and_smoke_verify(self) -> None:
        from t090_closed_book.stage1_runner import run_smoke_verify

        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            # Concurrent exam across 3 simulated API bases
            items = [
                {"item_type": "homework", "line": "self_built", "source_id": f"p{i}", "variant_id": "v0", "half": "A", "problem": "2+2=?", "answer": "4"}
                for i in range(6)
            ]
            seen_bases = set()
            def _gen_multi(**kw):
                seen_bases.add(kw["api_base"])
                return ["\\boxed{4}"] * kw["n"], 0
            res = run_closed_book_exam(
                exam_items=items,
                model_names=[BASE_MODEL_NAME],
                records_jsonl=rd / "exam.jsonl",
                api_bases=["http://g0/v1", "http://g1/v1", "http://g2/v1"],
                generate_chunk_fn=_gen_multi,
                k_attempts=16,
                chunk_n=8,
                concurrency_per_gpu=2,
                resume=False,
                progress_every=0,
            )
            self.assertEqual(res["summary"]["calls"], 96)
            self.assertEqual(res["summary"]["failures"], 0)
            self.assertEqual(len(seen_bases), 3)

            # smoke-verify checks loss_decreased, identity, and non-empty replies without gain peeking
            (rd / "prepared").mkdir(parents=True)
            (rd / "prepared" / "exam_items.jsonl").write_text(
                "\n".join(json.dumps(it) for it in items[:2]) + "\n", encoding="utf-8"
            )
            for h in ("A", "B"):
                sids_h = [f"s_{h}0", f"s_{h}1"]
                ex_rows = [
                    {
                        "source_id": sid,
                        "dialogue_idx": 0,
                        "turns": [
                            {"role": "system", "source_role": "system", "content": "you are a student", "compute_loss": False},
                            {"role": "user", "source_role": "teacher", "content": f"prob {sid} step", "compute_loss": False},
                            {"role": "assistant", "source_role": "student", "content": f"reply {sid} answer", "compute_loss": True},
                        ],
                    }
                    for sid in sids_h
                ]
                (rd / "prepared" / f"train_examples_half_{h}.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in ex_rows) + "\n", encoding="utf-8"
                )
                ad_dir = rd / "adapters" / f"student-ep1-{h}"
                ad_dir.mkdir(parents=True)
                (ad_dir / "adapter_model.safetensors").write_bytes(b"1234")
                (ad_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
                (ad_dir / "adapter_manifest.json").write_text(
                    json.dumps(
                        {
                            "adapter_name": f"student-ep1-{h}",
                            "half": h,
                            "epochs": 1,
                            "lora_r": 16,
                            "lora_alpha": 32,
                            "lora_dropout": 0.0,
                            "lr": 1e-4,
                            "batch_size": 8,
                            "max_seq_len": 4096,
                            "save_dtype": "bfloat16",
                            "seed": 42,
                            "source_ids": sorted(sids_h),
                            "train_n_dialogues": len(ex_rows),
                            "adapter_bytes": 4,
                            "loss_decreased": True,
                        }
                    ),
                    encoding="utf-8",
                )
            sv = run_smoke_verify(
                run_dir=rd,
                api_bases=["http://g0/v1", "http://g1/v1"],
                min_tier=1,
                lora_r=16,
                lora_alpha=32,
                lora_dropout=0.0,
                lr=1e-4,
                batch_size=8,
                max_seq_len=4096,
                save_dtype="bfloat16",
                seed=42,
                max_tokens=800,
                tokenizer=_ChatTemplateTokenizer(),
                fetch_models_fn=lambda _: ["student-base", "student-ep1-A", "student-ep1-B"],
                smoke_call_fn=lambda base, model, msgs, s: ("reasoning...", model, "stop"),
                nll_call_fn=lambda base, model, ids: ([None] + ([-1.5] if model == "student-base" else [-0.5]) * (len(ids) - 1), model),
                grader_fn=lambda sol, gold: {"acc": 0.0, "incorrect_format": 0 if "\\boxed" in sol else 1},
            )
            self.assertTrue(sv["ok"])
            self.assertFalse(sv["gain_peeked"])
            # Empty reply must fail smoke-verify!
            with self.assertRaises(RuntimeError):
                run_smoke_verify(
                    run_dir=rd,
                    api_bases=["http://g0/v1", "http://g1/v1"],
                    min_tier=1,
                    lora_r=16,
                    lora_alpha=32,
                    lora_dropout=0.0,
                    lr=1e-4,
                    batch_size=8,
                    max_seq_len=4096,
                    save_dtype="bfloat16",
                    seed=42,
                    max_tokens=800,
                    tokenizer=_ChatTemplateTokenizer(),
                    fetch_models_fn=lambda _: ["student-base", "student-ep1-A", "student-ep1-B"],
                    smoke_call_fn=lambda base, model, msgs, s: ("   ", model, "stop"),
                    nll_call_fn=lambda base, model, ids: ([None] + ([-1.5] if model == "student-base" else [-0.5]) * (len(ids) - 1), model),
                    grader_fn=lambda sol, gold: {"acc": 0.0, "incorrect_format": 1},
                )

    def test_budget_estimator(self) -> None:
        b = estimate_stage1_budget(n_problems=200, n_hw_items=371, n_orig_items=200, k_attempts=16, tiers=(1, 4, 16), n_gpus=6)
        self.assertEqual(b["total_exam_attempts"], 63952)
        self.assertLess(b["est_total_disk_gib"], 1.5)


if __name__ == "__main__":
    unittest.main()
