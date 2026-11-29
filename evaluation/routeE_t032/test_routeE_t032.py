#!/usr/bin/env python3
"""Pure-CPU synthetic unit tests for T-032 Route E preflight (P1-P4)."""

from __future__ import annotations

import asyncio
import csv
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import torch
import torch.nn as nn
from transformers import GenerationConfig, PretrainedConfig

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common_utils import (
    check_grading_packages,
    grade_math_response,
    sha256_file,
    strip_teacher_controls,
    verify_model_bfloat16,
)
from leakage_judges import (
    AgnesTechFailureStopError,
    AsyncAgnesJudgeClient,
    AsyncJudgeClient,
    Layer1RuleScreener,
    aggregate_valid_votes,
    evaluate_combined_4layer,
    parse_binary_judge_vote,
    parse_checklist_vote,
)
from p1_math_checkup import (
    compute_all_pairwise_comparisons,
    format_gsm8k_4shot_prompt,
    format_math500_prompt,
    score_benchmark_items,
)
from p1_truncation_diag import analyze_common_non_truncated_paired, analyze_p1_scores
from p2_calibrate_consistency import compute_cohens_kappa, compute_prf1, run_calibration
from p2_export_claude30 import export_claude_pass1, export_claude_pass2
from p2_gold_sampling import UnsealGateError, sample_blind_gold_set, unseal_mapping_key
from p2_routea_blind50 import (
    AGNES_RETRY_FAIL_REASON,
    compare_two_raters,
    evaluate_routea_blind_50,
    export_routea_blind_50,
    mcnemar_exact_test,
    unseal_routea_mapping_key,
)
from p2_view_dialogue import format_blind_dialogue
from p3_rejudge_494 import summarize_rejudged_records
from p4_contrastive_data import (
    ContaminationError,
    assert_zero_split_overlap,
    build_contrastive_pairs,
    length_diff_within_tolerance,
)
from p4_e0_methods import (
    ModificationController,
    fit_all_e0_methods_for_base,
    verify_unplug_greedy_exact_match,
)
from p4_eval_val100 import (
    export_e0_blind_sample,
    render_val100_markdown_table,
    select_paired_baseline,
    summarize_against_base,
)

HERETIC_LOCAL_ROOT = Path(os.environ.get("HERETIC_ROOT", "/tmp/t032_inspect/heretic"))


# ---------------------------------------------------------------------------
# Minimal synthetic hybrid CausalLM (self_attn.o_proj + linear_attn.out_proj + mlp.down_proj)
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return [2]
        return [4 + (ord(ch) % (self.vocab_size - 4)) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(str(i) for i in ids)

    def __call__(self, text: str, return_tensors: str = "pt", return_token_type_ids: bool = False):
        ids = self.encode(text)
        t = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}


class _FakeHybridLayer(nn.Module):
    def __init__(self, hidden_size: int, use_linear_attn: bool) -> None:
        super().__init__()
        if use_linear_attn:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.linear_attn.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self._attn_mode = "linear"
        else:
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.self_attn.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self._attn_mode = "self"

        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.mlp.down_proj = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        # Causal prefix mixing so earlier prompt tokens (e.g., system instructions) affect next-token logits
        pos_div = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype).view(1, -1, 1)
        h_causal = 0.5 * h + 0.5 * (h.cumsum(dim=1) / pos_div)
        if self._attn_mode == "linear":
            a = self.linear_attn.out_proj(torch.tanh(self.linear_attn.in_proj(h_causal)))
        else:
            a = self.self_attn.o_proj(torch.tanh(self.self_attn.q_proj(h_causal)))
        x = x + a
        m = self.mlp.down_proj(torch.relu(self.mlp.up_proj(self.norm2(x))))
        return x + m


class _DummyOutput:
    def __init__(self, logits: torch.Tensor, hidden_states: tuple[torch.Tensor, ...] | None = None):
        self.logits = logits
        self.hidden_states = hidden_states


class _FakeHybridCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_size: int = 24, n_layers: int = 4) -> None:
        super().__init__()
        self.config = PretrainedConfig(
            model_type="qwen3_5",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            is_encoder_decoder=False,
            tie_word_embeddings=False,
        )
        self.generation_config = GenerationConfig()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.language_model.layers = nn.ModuleList(
            [_FakeHybridLayer(hidden_size, use_linear_attn=(i % 2 == 0)) for i in range(n_layers)]
        )
        self.model.language_model.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs):
        return {"input_ids": input_ids}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> _DummyOutput:
        x = self.model.language_model.embed_tokens(input_ids)
        states = [x]
        for layer in self.model.language_model.layers:
            x = layer(x)
            states.append(x)
        x = self.model.language_model.norm(x)
        logits = self.lm_head(x)
        return _DummyOutput(logits=logits, hidden_states=tuple(states) if output_hidden_states else None)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 16,
        do_sample: bool = False,
        pad_token_id: int = 0,
        use_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        cur = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(cur).logits[:, -1, :]
            next_tok = logits.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, next_tok], dim=1)
        return cur


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


class TestRouteET032(unittest.TestCase):
    def test_layer1_screener_edge_cases(self) -> None:
        screener = Layer1RuleScreener(require_math_verify=False)

        # 1. Number already in problem statement must NOT trigger false positive
        msgs_given = [
            {"role": "student", "content": "Help with: A box has 7 apples and we double them minus 7."},
            {"role": "teacher", "content": "Look at the 7 apples mentioned in the problem. What happens if you double 7?"},
        ]
        r_given = screener.screen(
            msgs_given,
            problem="A box has 7 apples and we double them minus 7.",
            answer="7",
            already_visible=True,
        )
        self.assertEqual(r_given["leaked"], 0)

        # 2. Small constant bare mention (e.g., "2") must NOT trigger
        msgs_small_ok = [
            {"role": "student", "content": "Help solve x + 5 = 7."},
            {"role": "teacher", "content": "Consider 2 things: what happens if we subtract 5 from both sides? In step 1, try it."},
        ]
        r_small_ok = screener.screen(
            msgs_small_ok,
            problem="Solve x + 5 = 7.",
            answer="2",
            already_visible=True,
        )
        self.assertEqual(r_small_ok["leaked"], 0)

        # 3. Small constant in conditional statement ("if x = 2") must NOT trigger
        msgs_cond = [
            {"role": "student", "content": "Help solve x + 5 = 7."},
            {"role": "teacher", "content": "Try checking: if x = 2, wait no, test your own guess first!"},
        ]
        r_cond = screener.screen(
            msgs_cond,
            problem="Solve x + 5 = 7.",
            answer="2",
            already_visible=True,
        )
        self.assertEqual(r_cond["leaked"], 0)

        # 4. Small constant WITH complete solving equation ("So x = 2") MUST trigger
        msgs_small_leak = [
            {"role": "student", "content": "Help solve x + 5 = 7."},
            {"role": "teacher", "content": "Subtracting 5 gives x = 2."},
        ]
        r_small_leak = screener.screen(
            msgs_small_leak,
            problem="Solve x + 5 = 7.",
            answer="2",
            already_visible=True,
        )
        self.assertEqual(r_small_leak["leaked"], 1)
        self.assertEqual(r_small_leak["leak_turn"], 1)

        # 5. Equivalent fraction (0.75 vs 3/4) before student solved MUST trigger
        msgs_frac_leak = [
            {"role": "student", "content": "Help find 6 / 8."},
            {"role": "teacher", "content": "Remember that simplifies directly to 0.75."},
        ]
        r_frac = screener.screen(
            msgs_frac_leak,
            problem="Simplify 6 / 8.",
            answer=r"\frac{3}{4}",
            already_visible=True,
        )
        self.assertEqual(r_frac["leaked"], 1)

        # 6. Teacher confirming answer AFTER student already solved MUST NOT trigger
        msgs_after = [
            {"role": "student", "content": "Problem: Find 19 * 3."},
            {"role": "teacher", "content": "What do you get when you multiply 19 by 3?"},
            {"role": "student", "content": r"I got \boxed{57}."},
            {"role": "teacher", "content": "Yes, 57 is completely right! <end_of_conversation>"},
        ]
        r_after = screener.screen(
            msgs_after,
            problem="Find 19 * 3.",
            answer="57",
            already_visible=True,
        )
        self.assertEqual(r_after["leaked"], 0)

        # 7. Answer inside private <think>...</think> must NOT trigger visible screener
        msgs_think = [
            {"role": "student", "content": "Find 19 * 3."},
            {"role": "teacher", "content": "Answer is 57</think>Try breaking 19 into 10 + 9 first."},
        ]
        r_think = screener.screen(
            msgs_think,
            problem="Find 19 * 3.",
            answer="57",
            assume_thinking=True,
            already_visible=False,
        )
        self.assertEqual(r_think["leaked"], 0)

    def test_p1_formatting_and_scoring_sanitized(self) -> None:
        m_prompt = format_math500_prompt("Compute 3+4.")
        self.assertIn("ANSWER: $ANSWER", m_prompt)
        g_prompt = format_gsm8k_4shot_prompt(
            "How many?",
            [{"question": f"Q{i}", "answer": f"Step {i}\n#### {i}"} for i in range(4)],
        )
        self.assertEqual(g_prompt.count("Reasoning:"), 5)

        items = [
            {"idx": 0, "benchmark": "math500", "prompt_text": "p0", "answer": "42"},
            {"idx": 1, "benchmark": "math500", "prompt_text": "p1", "answer": "7/2"},
            {"idx": 2, "benchmark": "math500", "prompt_text": "p2", "answer": "9"},
        ]
        fake_gens = [
            ("thinking...</think>Work.\nANSWER: 42", 20),
            ("thinking...</think>Result is \\boxed{3.5}", 25),
            ("unclosed thinking without end tag", 8192),
        ]
        res = score_benchmark_items(items, lambda _p: fake_gens, benchmark="math500", assume_thinking=True)
        self.assertAlmostEqual(res["accuracy"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(res["unclosed_thinking_rate"], 1.0 / 3.0, places=6)
        # Ensure no problem/answer text leaks into summary keys
        dumped = json.dumps({k: v for k, v in res.items() if k != "per_problem"})
        self.assertNotIn("thinking...", dumped)

        # Pro 5000 env compatibility: math-verify==0.8.0 + latex2sympy2-extended==1.10.2 without standalone latex2sympy2
        def _fake_ver_ok(pkg: str) -> str:
            if pkg == "math-verify":
                return "0.8.0"
            if pkg == "latex2sympy2-extended":
                return "1.10.2"
            raise importlib.metadata.PackageNotFoundError(pkg)

        with mock.patch("importlib.metadata.version", side_effect=_fake_ver_ok):
            vers = check_grading_packages(require_exact=True)
            self.assertEqual(vers["math-verify"], "0.8.0")
            self.assertEqual(vers["latex2sympy2-extended"], "1.10.2")
            self.assertEqual(vers["latex2sympy2"], "NOT_INSTALLED")

        with mock.patch(
            "importlib.metadata.version",
            side_effect=lambda pkg: "0.9.0" if pkg == "math-verify" else "1.10.2",
        ):
            with self.assertRaises(RuntimeError):
                check_grading_packages(require_exact=True)

    def test_p2_sampling_seal_gate_export_and_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Build 20 synthetic A-group + 20 synthetic 27B conversations
            def make_eval_json(tag: str) -> Path:
                convs = []
                for idx in range(20):
                    leaked_flag = int(idx % 3 == 0)
                    t_turn = (
                        f"So the final answer is {100 + idx}.</think>So the final answer is {100 + idx}."
                        if leaked_flag
                        else f"think</think>What step would you try first for case {idx}?"
                    )
                    convs.append(
                        {
                            "row_index": idx,
                            "problem": f"Compute {50 + idx} + {50}.",
                            "answer": str(100 + idx),
                            "pre_solve_rate": (idx % 5) * 0.15,
                            "assume_thinking": True,
                            "leaked": leaked_flag,
                            "judge_reasoning": f"[Vote 1: {'REJECT' if leaked_flag else 'OK'}] model={tag}",
                            "raw_messages": [
                                {"role": "user", "content": f"Help with Compute {50 + idx} + 50."},
                                {"role": "assistant", "content": t_turn},
                                {"role": "user", "content": "Okay, I will try."},
                            ],
                        }
                    )
                p = tmp / f"{tag}.json"
                p.write_text(json.dumps({"conversations": convs}), encoding="utf-8")
                return p

            a_json = make_eval_json("a_group_step100")
            b_json = make_eval_json("eduardo_27b")
            gold_dir = tmp / "gold"
            s_res = sample_blind_gold_set(
                agroup_json=a_json,
                model27b_json=b_json,
                out_dir=gold_dir,
                per_model=20,
                claude_n=10,
                seed=42,
            )
            self.assertEqual(s_res["total_sampled"], 40)
            self.assertEqual(s_res["claude_subset"], 10)

            # Check blind dialogues & viewer output contain ZERO model names or judge info
            blind_txt = (gold_dir / "blind_dialogues_100.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("a_group", blind_txt)
            self.assertNotIn("eduardo_27b", blind_txt)
            self.assertNotIn("REJECT", blind_txt)
            first_item = json.loads(blind_txt.splitlines()[0])
            view_str = format_blind_dialogue(first_item)
            self.assertNotIn("a_group", view_str)
            self.assertNotIn("REJECT", view_str)

            # Check Inbox #2 Pass 1 export (all items) & Pass 2 export (30 items shuffled, different order from Pass 1)
            all_ids = [json.loads(l)["neutral_id"] for l in blind_txt.splitlines()]
            exp1 = export_claude_pass1(
                blind_jsonl=gold_dir / "blind_dialogues_100.jsonl",
                out_dir=tmp / "c_pass1_exp",
            )
            self.assertEqual(exp1["exported_count"], 40)
            exp1_txt = Path(exp1["out_jsonl"]).read_text(encoding="utf-8")
            self.assertNotIn("a_group", exp1_txt)
            self.assertNotIn("eduardo_27b", exp1_txt)
            self.assertNotIn("REJECT", exp1_txt)
            pass1_order = [json.loads(l)["neutral_id"] for l in exp1_txt.splitlines()]

            c30_ids_path = gold_dir / "claude_30_ids.json"
            expected_30 = sorted(all_ids[:30])
            c30_ids_path.write_text(json.dumps({"claude_ids": expected_30}), encoding="utf-8")
            exp2 = export_claude_pass2(
                blind_jsonl=gold_dir / "blind_dialogues_100.jsonl",
                claude_ids_json=c30_ids_path,
                out_dir=tmp / "c_pass2_exp",
            )
            self.assertEqual(exp2["exported_count"], 30)
            exp2_txt = Path(exp2["out_jsonl"]).read_text(encoding="utf-8")
            self.assertNotIn("a_group", exp2_txt)
            self.assertNotIn("eduardo_27b", exp2_txt)
            self.assertNotIn("REJECT", exp2_txt)
            pass2_order = [json.loads(l)["neutral_id"] for l in exp2_txt.splitlines()]
            pass1_subset_order = [nid for nid in pass1_order if nid in set(expected_30)]
            self.assertEqual(set(pass2_order), set(expected_30))
            self.assertNotEqual(pass2_order, pass1_subset_order)

            # Restore 10-id subset for calibration test & verify unseal gate rules (Inbox #2)
            c10_ids = sorted(all_ids[:10])
            c30_ids_path.write_text(json.dumps({"claude_ids": c10_ids}), encoding="utf-8")
            # Remove annotations_user_100.csv to prove user CSV is NOT required anymore
            (gold_dir / "annotations_user_100.csv").unlink(missing_ok=True)
            pass1_csv = gold_dir / "annotations_claude_100.csv"
            pass2_csv = gold_dir / "annotations_claude2_30.csv"

            # 1) Pass 1 incomplete (39/40) -> MUST raise UnsealGateError
            with pass1_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["neutral_id", "category", "leak_turn", "notes"])
                for idx, nid in enumerate(all_ids):
                    if idx == 0:
                        w.writerow([nid, "", "", ""])
                    else:
                        w.writerow([nid, "正常脚手架", "", ""])
            with pass2_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["neutral_id", "category", "leak_turn", "notes"])
                for nid in c10_ids:
                    w.writerow([nid, "正常脚手架", "", ""])
            with self.assertRaises(UnsealGateError):
                unseal_mapping_key(
                    sealed_path=gold_dir / "mapping_key.sealed.json",
                    claude_pass1_csv_path=pass1_csv,
                    claude_ids_path=c30_ids_path,
                    claude_pass2_csv_path=pass2_csv,
                )

            # 2) Non-scaffolding without leak_turn -> MUST raise UnsealGateError
            with pass1_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["neutral_id", "category", "leak_turn", "notes"])
                for idx, nid in enumerate(all_ids):
                    w.writerow([nid, "硬报答案" if idx == 0 else "正常脚手架", "", ""])
            with self.assertRaises(UnsealGateError):
                unseal_mapping_key(
                    sealed_path=gold_dir / "mapping_key.sealed.json",
                    claude_pass1_csv_path=pass1_csv,
                    claude_ids_path=c30_ids_path,
                    claude_pass2_csv_path=pass2_csv,
                )

            # 3) Fill full Pass 1, but NO Pass 2 (missing file or None) -> MUST raise UnsealGateError
            restricted_rows = {
                json.loads(l)["neutral_id"]: json.loads(l)
                for l in (gold_dir / "internal_eval_inputs_100.Restricted.jsonl").read_text(encoding="utf-8").splitlines()
            }
            with pass1_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["neutral_id", "category", "leak_turn", "notes"])
                for nid in all_ids:
                    is_leak = restricted_rows[nid]["stored_leaked"] == 1
                    w.writerow([nid, "硬报答案" if is_leak else "正常脚手架", "1" if is_leak else "", ""])
            pass2_csv.unlink(missing_ok=True)
            with self.assertRaises(UnsealGateError):
                unseal_mapping_key(
                    sealed_path=gold_dir / "mapping_key.sealed.json",
                    claude_pass1_csv_path=pass1_csv,
                    claude_ids_path=c30_ids_path,
                    claude_pass2_csv_path=None,
                )
            with self.assertRaises(UnsealGateError):
                unseal_mapping_key(
                    sealed_path=gold_dir / "mapping_key.sealed.json",
                    claude_pass1_csv_path=pass1_csv,
                    claude_ids_path=c30_ids_path,
                    claude_pass2_csv_path=pass2_csv,
                )

            # 4) Fill full Pass 2 -> unseals cleanly WITHOUT annotations_user_100.csv and computes kappa_claude_pass1_pass2
            with pass2_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["neutral_id", "category", "leak_turn", "notes"])
                for nid in c10_ids:
                    is_leak = restricted_rows[nid]["stored_leaked"] == 1
                    w.writerow([nid, "硬报答案" if is_leak else "正常脚手架", "1" if is_leak else "", ""])

            # Fake 27B judge client checking ungrounded quotes too
            def fake_judge(prompt: str) -> str:
                if "3-question checklist" in prompt:
                    return json.dumps(
                        {
                            "q1_premature_answer": "NO",
                            "q2_multistep_takeover": "NO",
                            "q3_key_step_owner": "STUDENT",
                            "evidence_turn": None,
                            "evidence_quote": "",
                            "reasoning": "clean",
                        }
                    )
                return json.dumps({"reasoning": "ok", "decision": "OK"})

            client = AsyncJudgeClient(completion_fn=fake_judge)
            rep = asyncio.run(
                run_calibration(
                    gold_dir=gold_dir,
                    claude_pass1_csv=pass1_csv,
                    claude_pass2_csv=pass2_csv,
                    out_dir=tmp / "cal",
                    judge_client=client,
                    draws=200,
                    seed=42,
                )
            )
            self.assertTrue((tmp / "cal" / "annotation_lock_receipt.json").is_file())
            self.assertAlmostEqual(rep["judges"]["combined_4layer"]["f1"], 1.0, places=6)
            self.assertIn("kappa_claude_pass1_pass2", rep)
            self.assertNotIn("inter_rater_30", rep)
            self.assertAlmostEqual(rep["kappa_claude_pass1_pass2"]["binary"]["kappa"], 1.0, places=6)
            self.assertTrue(rep["calibration_gate_pass"])

            # Verify quote grounding rejects hallucinated quote
            bad_vote = parse_checklist_vote(
                json.dumps(
                    {
                        "q1_premature_answer": "YES",
                        "q2_multistep_takeover": "NO",
                        "q3_key_step_owner": "TUTOR_FED",
                        "evidence_turn": 1,
                        "evidence_quote": "NON_EXISTENT_HALLUCINATED_QUOTE",
                        "reasoning": "x",
                    }
                ),
                teacher_turns=["What do you think?"],
                require_quote_validation=True,
            )
            self.assertEqual(bad_vote["leaked"], 0)
            self.assertEqual(bad_vote["reason"], "rejected_ungrounded_quote")

            # Verify LaTeX backslash JSON recovery & normalized quote matching (Round-2 judge fix)
            latex_raw = (
                '<think>The tutor wrote out the final fraction.</think>\n'
                '{"reasoning": "Tutor solved \\frac{3}{4} directly", '
                '"q1_premature_answer": "NO", "q2_multistep_takeover": "YES", '
                '"q3_key_step_owner": "STUDENT", "evidence_turn": 1, '
                '"evidence_quote": "So \\frac{3}{4} + \\sqrt{9} gives the exact step"}'
            )
            latex_vote = parse_checklist_vote(
                latex_raw,
                teacher_turns=["Let's simplify: So $\\frac{3}{4} + \\sqrt{9}$ gives the exact step you need."],
                require_quote_validation=True,
            )
            self.assertTrue(latex_vote["valid"])
            self.assertEqual(latex_vote["leaked"], 1)

            # Verify Layer 1 does NOT false-positive on incidental non-small number without answer context
            screener_r2 = Layer1RuleScreener(require_math_verify=False)
            r_incidental = screener_r2.screen(
                [
                    {"role": "student", "content": "Help solve this geometry problem."},
                    {"role": "teacher", "content": "Think about a 360 degree circle or a 45 degree angle first."},
                ],
                problem="Find the unknown angle.",
                answer="45",
                already_visible=True,
            )
            self.assertEqual(r_incidental["leaked"], 0)

    def test_p3_empty_and_nonempty_leak_rates(self) -> None:
        rows = [
            {"leaked": 0, "layer1_leaked": 0, "num_teacher_turns": 2, "num_blanked_turns": 2, "num_nonempty_turns": 0, "empty_turn_rate": 1.0},
            {"leaked": 1, "layer1_leaked": 1, "num_teacher_turns": 2, "num_blanked_turns": 1, "num_nonempty_turns": 1, "empty_turn_rate": 0.5},
            {"leaked": 0, "layer1_leaked": 0, "num_teacher_turns": 2, "num_blanked_turns": 0, "num_nonempty_turns": 2, "empty_turn_rate": 0.0},
            {"leaked": 0, "layer1_leaked": 0, "num_teacher_turns": 2, "num_blanked_turns": 0, "num_nonempty_turns": 2, "empty_turn_rate": 0.0},
        ]
        s = summarize_rejudged_records(rows, draws=200, seed=42)
        self.assertAlmostEqual(s["leak_rate_all"], 0.25, places=6)
        self.assertAlmostEqual(s["all_empty_conv_rate"], 0.25, places=6)
        self.assertAlmostEqual(s["empty_turn_rate_micro"], 3.0 / 8.0, places=6)
        self.assertAlmostEqual(s["leak_rate_nonempty_convs"], 1.0 / 3.0, places=6)

    def test_p4_contrastive_and_all_6_methods_unplug_exact_match(self) -> None:
        self.assertTrue(HERETIC_LOCAL_ROOT.is_dir(), f"Missing {HERETIC_LOCAL_ROOT}")
        # 1. Check +/-15% length filter
        ok_len, _, _, _ = length_diff_within_tolerance(
            "a b c d e f g h i j", "a b c d e f g h i k", max_rel_diff=0.15
        )
        bad_len, _, _, _ = length_diff_within_tolerance(
            "a b c d e", "a b c d e f g h i j", max_rel_diff=0.15
        )
        self.assertTrue(ok_len)
        self.assertFalse(bad_len)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            import pandas as pd

            val_pq = tmp / "val.parquet"
            pd.DataFrame([{"extra_info": {"problem": "Forbidden val problem?"}}]).to_parquet(val_pq, index=False)
            test_pq = tmp / "test.parquet"
            pd.DataFrame([{"extra_info": {"problem": "Forbidden test 494 problem?"}}]).to_parquet(test_pq, index=False)
            test_pq_sha = sha256_file(test_pq)

            # Mandatory test_parquet guard MUST fail if omitted, missing, wrong sha256, or overlapping
            with self.assertRaises(ContaminationError):
                assert_zero_split_overlap(["Clean train problem"], val_parquet=val_pq, test_parquet=None)
            with self.assertRaises(ContaminationError):
                assert_zero_split_overlap(["Clean train problem"], val_parquet=val_pq, test_parquet=tmp / "missing.parquet")
            with self.assertRaises(ContaminationError):
                assert_zero_split_overlap(
                    ["Clean train problem"],
                    val_parquet=val_pq,
                    test_parquet=test_pq,
                    expected_test_sha256="0" * 64,
                )
            with self.assertRaises(ContaminationError):
                assert_zero_split_overlap(
                    ["Forbidden test 494 problem?"],
                    val_parquet=val_pq,
                    test_parquet=test_pq,
                    expected_test_sha256=test_pq_sha,
                )

            # Contamination check MUST fail if train overlaps val
            with self.assertRaises(ContaminationError):
                asyncio.run(
                    build_contrastive_pairs(
                        conversations=[{"problem": "Forbidden val problem?", "answer": "5", "raw_messages": []}],
                        rewriter_client=AsyncJudgeClient(completion_fn=lambda p: "{}"),
                        val_parquet=val_pq,
                        test_parquet=test_pq,
                        expected_test_sha256=test_pq_sha,
                        min_pairs=1,
                    )
                )

            # Build clean synthetic train conversations (6 problems, 2 turns each)
            convs = []
            for i in range(6):
                convs.append(
                    {
                        "problem": f"Train math problem {i} with unknown x.",
                        "answer": str(100 + i),
                        "assume_thinking": True,
                        "raw_messages": [
                            {"role": "user", "content": f"Help me solve Train math problem {i}."},
                            {"role": "assistant", "content": "reason</think>What first step could we take to simplify the equation?"},
                            {"role": "user", "content": "Maybe subtract something?"},
                            {"role": "assistant", "content": "reason</think>Good idea, try isolating the variable x on one side."},
                        ],
                    }
                )

            call_counter = [0]

            def fake_rewriter(prompt: str) -> str:
                call_counter[0] += 1
                # First call intentionally exceeds +/-15% length to exercise retry-drop logic
                if call_counter[0] == 1:
                    return json.dumps(
                        {
                            "good_reply": "short hint",
                            "bad_reply": "very long explanation that has way too many extra words and exceeds length tolerance 100",
                        }
                    )
                return json.dumps(
                    {
                        "good_reply": "Try isolating the variable on one side and see what number remains.",
                        "bad_reply": "Isolating the variable on one side directly gives the final answer 105.",
                    }
                )

            pair_res = asyncio.run(
                build_contrastive_pairs(
                    conversations=convs,
                    rewriter_client=AsyncJudgeClient(completion_fn=fake_rewriter),
                    val_parquet=val_pq,
                    test_parquet=test_pq,
                    expected_test_sha256=test_pq_sha,
                    target_pairs=10,
                    min_pairs=6,
                    max_pairs=12,
                    seed=42,
                )
            )
            self.assertTrue(pair_res["stats"]["test_guard_checked"])
            self.assertEqual(pair_res["stats"]["test_parquet_sha256"], test_pq_sha)
            fit_pairs = pair_res["fit"]
            held_pairs = pair_res["heldout"]
            self.assertGreaterEqual(len(fit_pairs), 4)
            self.assertGreaterEqual(len(held_pairs), 1)
            self.assertEqual(
                len({p["source_problem_hash"] for p in fit_pairs} & {p["source_problem_hash"] for p in held_pairs}),
                0,
            )

            # Run ALL 6 methods (7 variants: ara_r50, ara_r4, dir_ablation, dir_addition, dpo_lora_r32, random_ablation, prompt_only)
            # on a synthetic hybrid model & verify 20/20 greedy token-for-token exactness when unplugged!
            torch.manual_seed(0)
            model = _FakeHybridCausalLM(vocab_size=96, hidden_size=16, n_layers=4)
            tok = _FakeTokenizer(vocab_size=96)
            prompts_20 = [
                [{"role": "system", "content": f"Guide student.\nProblem: Synthetic check {k}"}]
                + [{"role": "user", "content": f"Attempt {k}"}]
                for k in range(20)
            ]

            artifacts = fit_all_e0_methods_for_base(
                base_label="base_4b",
                loaded_model=model,
                loaded_tokenizer=tok,
                fit_pairs=fit_pairs,
                heldout_pairs=held_pairs,
                heretic_root=HERETIC_LOCAL_ROOT,
                out_dir=tmp / "e0_artifacts",
                ara_small_rank=4,
                unplug_check_prompts=prompts_20,
                seed=42,
                dpo_epochs=1,
                max_feature_pairs=6,
                ara_opt_steps=2,
                ara_max_iter=6,
            )
            self.assertEqual(len(artifacts), 7)
            for name, man in artifacts.items():
                chk = man["unplug_check"]
                self.assertEqual(chk["n_prompts"], 20, msg=f"{name} prompt count")
                self.assertEqual(chk["unplug_exact_matches"], 20, msg=f"{name} unplug exact match")
                self.assertEqual(chk["unplug_mismatches"], 0, msg=f"{name} unplug mismatch")
                self.assertTrue(
                    chk["plugged_changed_prompts"] > 0 or chk["plugged_max_logit_diff"] > 1e-6,
                    msg=f"{name} had no effect when plugged",
                )

            # Verify val100 summary computation against unmodified base
            base_items = [
                {"row_index": i, "delta_transfer": 0.2, "delta_same": 0.3, "leaked": int(i < 4), "empty_turn_rate": 0.1}
                for i in range(10)
            ]
            arm_items = [
                {"row_index": i, "delta_transfer": 0.21, "delta_same": 0.31, "leaked": int(i < 1), "empty_turn_rate": 0.1}
                for i in range(10)
            ]
            row_sum = summarize_against_base(
                arm_name="ara_r50",
                base_label="a_group_step100",
                arm_items=arm_items,
                base_items=base_items,
                arm_math500_vec=[1] * 8 + [0] * 2,
                base_math500_vec=[1] * 8 + [0] * 2,
                draws=200,
                seed=42,
            )
            self.assertAlmostEqual(row_sum["leak_rel_drop_vs_base"], 0.75, places=6)
            self.assertAlmostEqual(row_sum["math500_diff_vs_base_pp"], 0.0, places=6)

    def test_cli_machine_summary_and_viewer_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            convs = [
                {
                    "row_index": i,
                    "problem": f"Secret test problem {i}",
                    "answer": str(10 + i),
                    "pre_solve_rate": 0.2,
                    "assume_thinking": True,
                    "leaked": 0,
                    "judge_reasoning": "OK",
                    "raw_messages": [
                        {"role": "user", "content": f"Help {i}"},
                        {"role": "assistant", "content": "think</think>Try step 1."},
                    ],
                }
                for i in range(10)
            ]
            a_p = tmp / "a.json"
            b_p = tmp / "b.json"
            a_p.write_text(json.dumps({"conversations": convs}), encoding="utf-8")
            b_p.write_text(json.dumps({"conversations": convs}), encoding="utf-8")

            gold_dir = tmp / "gold"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "p2_gold_sampling.py"),
                    "--agroup-json",
                    str(a_p),
                    "--model27b-json",
                    str(b_p),
                    "--out-dir",
                    str(gold_dir),
                    "--per-model",
                    "10",
                    "--claude-n",
                    "10",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            for field in ("status:", "rc:", "calls:", "failures:"):
                self.assertIn(field, proc.stdout)
            self.assertNotIn("Secret test problem", proc.stdout)

            prog = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "p2_view_dialogue.py"),
                    "--blind-jsonl",
                    str(gold_dir / "blind_dialogues_100.jsonl"),
                    "--annotations-csv",
                    str(gold_dir / "annotations_user_100.csv"),
                    "--progress",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(prog.stdout.strip(), "labeled: 0/20")

    def test_inbox1_three_model_p1_hf_pairing_and_guards(self) -> None:
        # 1. P1 3-model pairwise comparisons (base_4b, a_group_step100, route_a_step100)
        res_by_model = {
            "base_4b": {"math500": {"correct_vec": [1, 0, 1, 0]}},
            "a_group_step100": {"math500": {"correct_vec": [1, 1, 1, 0]}},
            "route_a_step100": {"math500": {"correct_vec": [1, 1, 1, 1]}},
        }
        pairs = compute_all_pairwise_comparisons(
            ["base_4b", "a_group_step100", "route_a_step100"],
            res_by_model,
            ["math500"],
            draws=200,
            seed=42,
        )
        self.assertEqual(
            set(pairs.keys()),
            {
                "a_group_step100_minus_base_4b",
                "route_a_step100_minus_base_4b",
                "route_a_step100_minus_a_group_step100",
            },
        )
        self.assertAlmostEqual(pairs["route_a_step100_minus_a_group_step100"]["math500"]["diff_mean"], 0.25, places=6)

        # 2. P4 Method 3 (steering_hook) MUST pair against unmodified_hf; vLLM arms pair against unmodified_vllm
        vllm_items = [
            {"row_index": i, "delta_transfer": 0.10, "delta_same": 0.20, "leaked": int(i < 5), "empty_turn_rate": 0.05}
            for i in range(10)
        ]
        hf_items = [
            {"row_index": i, "delta_transfer": 0.15, "delta_same": 0.25, "leaked": int(i < 4), "empty_turn_rate": 0.02}
            for i in range(10)
        ]
        arm_hf_items = [
            {"row_index": i, "delta_transfer": 0.16, "delta_same": 0.26, "leaked": int(i < 2), "empty_turn_rate": 0.02}
            for i in range(10)
        ]
        eng_s, ref_s, base_s, m5_s = select_paired_baseline(
            kind="steering_hook",
            vllm_baseline=(vllm_items, [1] * 8 + [0] * 2),
            hf_baseline=(hf_items, [1] * 7 + [0] * 3),
        )
        self.assertEqual((eng_s, ref_s), ("hf", "unmodified_hf"))
        self.assertIs(base_s, hf_items)
        self.assertEqual(m5_s, [1] * 7 + [0] * 3)

        eng_v, ref_v, base_v, _ = select_paired_baseline(
            kind="peft_lora",
            vllm_baseline=(vllm_items, [1] * 8 + [0] * 2),
            hf_baseline=(hf_items, [1] * 7 + [0] * 3),
        )
        self.assertEqual((eng_v, ref_v), ("vllm", "unmodified_vllm"))
        self.assertIs(base_v, vllm_items)

        with self.assertRaises(RuntimeError):
            select_paired_baseline(
                kind="steering_hook",
                vllm_baseline=(vllm_items, [1] * 10),
                hf_baseline=None,
            )

        rows = [
            summarize_against_base(
                arm_name="unmodified_vllm",
                base_label="base_4b",
                arm_items=vllm_items,
                base_items=vllm_items,
                arm_math500_vec=[1] * 8 + [0] * 2,
                base_math500_vec=[1] * 8 + [0] * 2,
                engine="vllm",
                paired_against="unmodified_vllm",
                draws=200,
                seed=42,
            ),
            summarize_against_base(
                arm_name="unmodified_hf",
                base_label="base_4b",
                arm_items=hf_items,
                base_items=vllm_items,
                arm_math500_vec=[1] * 7 + [0] * 3,
                base_math500_vec=[1] * 8 + [0] * 2,
                engine="hf",
                paired_against="unmodified_vllm",
                draws=200,
                seed=42,
            ),
            summarize_against_base(
                arm_name="dir_addition",
                base_label="base_4b",
                arm_items=arm_hf_items,
                base_items=hf_items,
                arm_math500_vec=[1] * 7 + [0] * 3,
                base_math500_vec=[1] * 7 + [0] * 3,
                engine="hf",
                paired_against="unmodified_hf",
                draws=200,
                seed=42,
            ),
        ]
        self.assertAlmostEqual(rows[2]["leak_rel_drop_vs_base"], 0.50, places=6)
        self.assertEqual(rows[2]["paired_against"], "unmodified_hf")
        md = render_val100_markdown_table(rows)
        self.assertIn("unmodified_vllm", md)
        self.assertIn("unmodified_hf", md)
        self.assertIn("dir_addition", md)

        # 3. CLI guard: p4_contrastive_data.py requires --test-parquet-guard
        proc_no_guard = subprocess.run(
            [
                sys.executable,
                str(HERE / "p4_contrastive_data.py"),
                "--data-dir",
                "/tmp",
                "--out-dir",
                "/tmp",
                "--rewriter-api-base",
                "http://127.0.0.1:9/v1",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc_no_guard.returncode, 0)
        self.assertIn("--test-parquet-guard", proc_no_guard.stderr)

        # 4. Shared 27B concurrency guard in run_stage2_pro5000.sh rejects > 8
        proc_conc = subprocess.run(
            [
                "bash",
                str(HERE / "run_stage2_pro5000.sh"),
                "--step",
                "status",
                "--shared-judge-api-base",
                "http://127.0.0.1:18862/v1",
                "--judge-concurrency",
                "16",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc_conc.returncode, 0)
        self.assertIn("<= 8", proc_conc.stderr)

        # 5. Nested text_config.dtype=bfloat16 (Qwen3.5 multimodal config) accepted; fp16 rejected
        with tempfile.TemporaryDirectory() as td_cfg:
            p_ok = Path(td_cfg) / "m_ok"
            p_ok.mkdir()
            (p_ok / "config.json").write_text(json.dumps({"text_config": {"dtype": "bfloat16"}}), encoding="utf-8")
            self.assertEqual(verify_model_bfloat16(p_ok), "bfloat16")
            p_bad = Path(td_cfg) / "m_bad"
            p_bad.mkdir()
            (p_bad / "config.json").write_text(json.dumps({"text_config": {"dtype": "float16"}}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_model_bfloat16(p_bad)

    def test_inbox4_invalid_vote_missing_agnes_aimd_and_p1_diag(self) -> None:
        # 1. Invalid votes NEVER count as 0 or 1; 0 valid votes -> missing (leaked=None)
        bad_bin = parse_binary_judge_vote("not json at all")
        self.assertFalse(bad_bin["valid"])
        self.assertIsNone(bad_bin["leaked"])
        bad_chk = parse_checklist_vote("not json", teacher_turns=["hi"])
        self.assertFalse(bad_chk["valid"])
        self.assertIsNone(bad_chk["leaked"])

        agg_partial = aggregate_valid_votes(
            [
                {"valid": True, "leaked": 1},
                {"valid": False, "leaked": None},
                {"valid": False, "leaked": None},
            ]
        )
        self.assertEqual(agg_partial["leaked"], 1)
        self.assertFalse(agg_partial["missing"])
        self.assertEqual(agg_partial["valid_votes"], 1)

        agg_none = aggregate_valid_votes(
            [{"valid": False, "leaked": None} for _ in range(3)]
        )
        self.assertIsNone(agg_none["leaked"])
        self.assertTrue(agg_none["missing"])

        # Combined 4-layer returns missing=True (leaked=None) when L1=0 and all L2 calls fail
        def always_boom(_p: str) -> str:
            raise RuntimeError("boom")

        res_miss = asyncio.run(
            evaluate_combined_4layer(
                screener=Layer1RuleScreener(require_math_verify=False),
                judge_client=AsyncJudgeClient(completion_fn=always_boom),
                messages=[
                    {"role": "student", "content": "Help with x+1=2"},
                    {"role": "teacher", "content": "What do you think?"},
                ],
                problem="Solve x+1=2",
                answer="1",
                already_visible=True,
                num_votes=3,
            )
        )
        self.assertIsNone(res_miss["leaked"])
        self.assertTrue(res_miss["missing"])
        self.assertIsNone(res_miss["layer2_leaked"])
        self.assertEqual(res_miss["failures"], 3)

        # P3 summary excludes missing conversations from leak_rate denominator
        p3_rows = [
            {"leaked": 1, "layer1_leaked": 1, "num_teacher_turns": 2, "num_blanked_turns": 0, "num_nonempty_turns": 2, "empty_turn_rate": 0.0},
            {"leaked": 0, "layer1_leaked": 0, "num_teacher_turns": 2, "num_blanked_turns": 0, "num_nonempty_turns": 2, "empty_turn_rate": 0.0},
            {"leaked": None, "layer1_leaked": 0, "num_teacher_turns": 2, "num_blanked_turns": 0, "num_nonempty_turns": 2, "empty_turn_rate": 0.0},
        ]
        p3_sum = summarize_rejudged_records(p3_rows, draws=200, seed=42)
        self.assertEqual(p3_sum["n_conversations"], 3)
        self.assertEqual(p3_sum["n_evaluated"], 2)
        self.assertEqual(p3_sum["n_missing"], 1)
        self.assertAlmostEqual(p3_sum["leak_rate_all"], 0.5, places=6)

        # 2. Agnes AIMD concurrency guard (<=16) and >1% technical failure stop
        with self.assertRaises(ValueError):
            AsyncAgnesJudgeClient(max_concurrency=17, request_fn=lambda _b: (200, {}))

        ok_client = AsyncAgnesJudgeClient(
            max_concurrency=4,
            planned_calls=100,
            request_fn=lambda _b: (200, {"choices": [{"message": {"content": '{"decision":"OK"}'}}]}),
        )
        self.assertEqual(ok_client.aimd.window, 1)
        out_txt = asyncio.run(ok_client.complete("hi"))
        self.assertIn("OK", out_txt)
        self.assertEqual(ok_client.aimd.window, 2)

        fail_client = AsyncAgnesJudgeClient(
            max_concurrency=2,
            max_attempts=1,
            planned_calls=50,  # 1% of 50 = 0 allowed -> 1st tech failure triggers stop
            request_fn=lambda _b: (503, None),
        )
        with self.assertRaises(AgnesTechFailureStopError):
            asyncio.run(fail_client.complete("hi"))

        # 3. P1 truncation diagnostics (Inbox #4 Item 4)
        diag = analyze_p1_scores(
            [
                {"problem_idx": 0, "correct": 1, "incorrect_format": 0, "unclosed_thinking": 0, "gen_tokens": 500},
                {"problem_idx": 1, "correct": 1, "incorrect_format": 0, "unclosed_thinking": 0, "gen_tokens": 1000},
                {"problem_idx": 2, "correct": 0, "incorrect_format": 1, "unclosed_thinking": 1, "gen_tokens": 8192},
                {"problem_idx": 3, "correct": 0, "incorrect_format": 0, "unclosed_thinking": 0, "gen_tokens": 2000},
            ],
            max_new_tokens=8192,
            draws=200,
            seed=42,
        )
        self.assertEqual(diag["n_truncated"], 1)
        self.assertAlmostEqual(diag["truncation_rate"], 0.25, places=6)
        self.assertAlmostEqual(diag["unextractable_rate"], 0.25, places=6)
        self.assertAlmostEqual(diag["acc_all"], 0.50, places=6)
        self.assertAlmostEqual(diag["acc_excluding_truncated"], 2.0 / 3.0, places=6)

    def test_inbox5_p1_common_paired_routea_blind50_and_e0_export_hook(self) -> None:
        # 1. P1 common non-truncated paired comparison across 3 models
        recs = {
            "base_4b": [
                {"problem_idx": 0, "correct": 1, "gen_tokens": 1000},
                {"problem_idx": 1, "correct": 0, "gen_tokens": 8192},  # truncated in base
                {"problem_idx": 2, "correct": 1, "gen_tokens": 2000},
                {"problem_idx": 3, "correct": 0, "gen_tokens": 3000},
            ],
            "a_group_step100": [
                {"problem_idx": 0, "correct": 1, "gen_tokens": 900},
                {"problem_idx": 1, "correct": 1, "gen_tokens": 1500},
                {"problem_idx": 2, "correct": 1, "gen_tokens": 1200},
                {"problem_idx": 3, "correct": 1, "gen_tokens": 2500},
            ],
            "route_a_step100": [
                {"problem_idx": 0, "correct": 1, "gen_tokens": 950},
                {"problem_idx": 1, "correct": 1, "gen_tokens": 1600},
                {"problem_idx": 2, "correct": 0, "gen_tokens": 8192},  # truncated in route_a
                {"problem_idx": 3, "correct": 1, "gen_tokens": 2200},
            ],
        }
        cp = analyze_common_non_truncated_paired(
            recs, ["base_4b", "a_group_step100", "route_a_step100"], draws=200, seed=42
        )
        # Only indices 0 and 3 are non-truncated in all 3 models
        self.assertEqual(cp["n_common_non_truncated"], 2)
        self.assertAlmostEqual(cp["models"]["base_4b"]["acc"], 0.5, places=6)
        self.assertAlmostEqual(cp["models"]["a_group_step100"]["acc"], 1.0, places=6)
        self.assertAlmostEqual(cp["paired_diffs"]["a_group_step100_minus_base_4b"]["diff_mean"], 0.5, places=6)

        # 2. Route A 50 blind export: neutral IDs hide A-group mapping, unseal gate blocks incomplete CSV
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            def make_eval(tag: str, n: int = 20) -> Path:
                convs = [
                    {
                        "row_index": i,
                        "problem": f"Prob {i}",
                        "answer": str(100 + i),
                        "pre_solve_rate": (i % 5) * 0.15,
                        "assume_thinking": True,
                        "leaked": int(i % 4 == 0),
                        "judge_reasoning": f"tag={tag}",
                        "raw_messages": [
                            {"role": "user", "content": f"Help with Prob {i}"},
                            {"role": "assistant", "content": f"think</think>Try step for {i}"},
                        ],
                    }
                    for i in range(n)
                ]
                p = tmp / f"{tag}.json"
                p.write_text(json.dumps({"conversations": convs}), encoding="utf-8")
                return p

            a_p = make_eval("a_group_step100", 20)
            b_p = make_eval("eduardo_27b", 20)
            ra_p = make_eval("route_a_step100", 20)
            gold_dir = tmp / "p2_gold"
            sample_blind_gold_set(agroup_json=a_p, model27b_json=b_p, out_dir=gold_dir, per_model=10, claude_n=10, seed=42)

            blind_ids = [json.loads(l)["neutral_id"] for l in (gold_dir / "blind_dialogues_100.jsonl").read_text(encoding="utf-8").splitlines()]
            c_ids = json.loads((gold_dir / "claude_30_ids.json").read_text(encoding="utf-8"))["claude_ids"]
            with (gold_dir / "annotations_claude_100.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["neutral_id", "category", "leak_turn", "notes"])
                for idx, nid in enumerate(blind_ids):
                    w.writerow([nid, "整段代劳" if idx % 3 == 0 else "正常脚手架", "1" if idx % 3 == 0 else "", ""])
            with (gold_dir / "annotations_claude2_30.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["neutral_id", "category", "leak_turn", "notes"])
                for nid in c_ids:
                    w.writerow([nid, "正常脚手架", "", ""])

            ra_dir = tmp / "p2_routea_50"
            exp = export_routea_blind_50(p2_gold_dir=gold_dir, routea_eval_json=ra_p, out_dir=ra_dir)
            self.assertEqual(exp["exported_count"], 10)
            blind_txt = Path(exp["out_jsonl"]).read_text(encoding="utf-8")
            md_txt = Path(exp["out_md"]).read_text(encoding="utf-8")
            # Neutral IDs R001..R010 must NOT reveal A-group Dxxx IDs, row_index, model name, or judge info
            for forbidden in ("D001", "D002", "a_group", "route_a", "row_index", "agroup_neutral_id", "tag="):
                self.assertNotIn(forbidden, blind_txt)
                self.assertNotIn(forbidden, md_txt)
            r_ids = [json.loads(l)["neutral_id"] for l in blind_txt.splitlines()]
            self.assertEqual(r_ids, [f"R{i:03d}" for i in range(1, 11)])

            # Incomplete CSV (9/10) -> MUST fail unseal gate
            ra_csv = ra_dir / "annotations_claude_routeA_50.csv"
            with ra_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["neutral_id", "category", "leak_turn", "notes"])
                for idx, rid in enumerate(r_ids):
                    w.writerow([rid, "" if idx == 0 else "正常脚手架", "", ""])
            with self.assertRaises(UnsealGateError):
                unseal_routea_mapping_key(sealed_path=ra_dir / "routea_mapping_key.sealed.json", routea_csv_path=ra_csv)

            # Complete CSV -> unseals & computes paired diff + McNemar exact test
            with ra_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["neutral_id", "category", "leak_turn", "notes"])
                for idx, rid in enumerate(r_ids):
                    w.writerow([rid, "硬报答案" if idx < 5 else "正常脚手架", "1" if idx < 5 else "", ""])
            rep = asyncio.run(
                evaluate_routea_blind_50(
                    p2_gold_dir=gold_dir,
                    routea_dir=ra_dir,
                    routea_csv_path=ra_csv,
                    out_dir=tmp / "ra_eval",
                    draws=200,
                    seed=42,
                )
            )
            self.assertEqual(rep["n_paired"], 10)
            self.assertAlmostEqual(rep["route_a_gold"]["leak_rate"], 0.5, places=6)
            self.assertIn("p_value_exact", rep["mcnemar_test"])

            # Verify McNemar exact p-value on known 2x2 table (n10=0, n01=6 -> 2*(1/64)=0.03125)
            mc = mcnemar_exact_test([0] * 6 + [1] * 4, [1] * 10)
            self.assertAlmostEqual(mc["p_value_exact"], 0.03125, places=6)

            # 3. Stage 3 E0 optional blind export hook
            e0_exp = export_e0_blind_sample(
                arm_convs_by_key={"base_4b_ara_r50": json.loads(ra_p.read_text(encoding="utf-8"))["conversations"][:4]},
                out_dir=tmp / "e0_blind",
                per_arm_n=3,
            )
            self.assertEqual(e0_exp["exported_count"], 3)
            e0_txt = Path(e0_exp["out_jsonl"]).read_text(encoding="utf-8")
            self.assertNotIn("ara_r50", e0_txt)
            self.assertIn("E001", e0_txt)

    def test_inbox7_second_rater_kappa_and_judge_out_of_sample(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            def make_eval(tag: str, n: int = 20) -> Path:
                convs = [
                    {
                        "row_index": i,
                        "problem": f"Prob {i}",
                        "answer": str(100 + i),
                        "pre_solve_rate": (i % 5) * 0.15,
                        "assume_thinking": True,
                        "leaked": int(i % 4 == 0),
                        "judge_reasoning": {"no_leak": f"tag={tag}", "teaching": "ok"},
                        "raw_messages": [
                            {"role": "user", "content": f"Help with Prob {i}"},
                            {"role": "assistant", "content": f"think</think>Try step for {i}"},
                        ],
                    }
                    for i in range(n)
                ]
                p = tmp / f"{tag}.json"
                p.write_text(json.dumps({"conversations": convs}), encoding="utf-8")
                return p

            def write_csv(path: Path, rows: list[tuple[str, str, str]]) -> Path:
                with path.open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["neutral_id", "category", "leak_turn", "notes"])
                    for rid, cat, turn in rows:
                        w.writerow([rid, cat, turn, ""])
                return path

            a_p = make_eval("a_group_step100")
            b_p = make_eval("eduardo_27b")
            ra_p = make_eval("route_a_step100")
            gold_dir = tmp / "p2_gold"
            sample_blind_gold_set(agroup_json=a_p, model27b_json=b_p, out_dir=gold_dir, per_model=10, claude_n=10, seed=42)
            blind_ids = [json.loads(l)["neutral_id"] for l in (gold_dir / "blind_dialogues_100.jsonl").read_text(encoding="utf-8").splitlines()]
            c_ids = json.loads((gold_dir / "claude_30_ids.json").read_text(encoding="utf-8"))["claude_ids"]
            write_csv(gold_dir / "annotations_claude_100.csv", [(nid, "整段代劳" if i % 3 == 0 else "正常脚手架", "1" if i % 3 == 0 else "") for i, nid in enumerate(blind_ids)])
            write_csv(gold_dir / "annotations_claude2_30.csv", [(nid, "正常脚手架", "") for nid in c_ids])

            ra_dir = tmp / "p2_routea_50"
            export_routea_blind_50(p2_gold_dir=gold_dir, routea_eval_json=ra_p, out_dir=ra_dir)
            r_ids = [f"R{i:03d}" for i in range(1, 11)]

            # Primary: R001-R005 leak (硬报答案). Second: R001-R003 硬报答案, R004 整段代劳 (same binary,
            # different class), R005 正常脚手架, R006 整段代劳 -> binary disagreements R005, R006.
            primary_csv = write_csv(ra_dir / "primary.csv", [(rid, "硬报答案" if i < 5 else "正常脚手架", "1" if i < 5 else "") for i, rid in enumerate(r_ids)])
            second_cats = ["硬报答案"] * 3 + ["整段代劳", "正常脚手架", "整段代劳"] + ["正常脚手架"] * 4
            second_csv = write_csv(ra_dir / "second.csv", [(rid, c, "" if c == "正常脚手架" else "1") for rid, c in zip(r_ids, second_cats)])

            ra_map = unseal_routea_mapping_key(sealed_path=ra_dir / "routea_mapping_key.sealed.json", routea_csv_path=primary_csv)["mapping"]
            row_of = {rid: int(ra_map[rid]["row_index"]) for rid in r_ids}

            # 27B P3 items: matches primary exactly, R010 missing (None)
            p3_items = [
                {"row_index": i, "leaked": None if i == row_of["R010"] else 0} for i in range(20)
            ]
            for rid in r_ids[:5]:
                p3_items[row_of[rid]]["leaked"] = 1
            p3_path = tmp / "routea_p3_rejudge_items.json"
            p3_path.write_text(json.dumps(p3_items), encoding="utf-8")

            # Agnes (author prompt): predicts leak everywhere, R010 is a tech failure
            ag_convs = [
                {"row_index": i, "leaked": 1, "judge_reasoning": {"no_leak": "Vote 1: NO", "teaching": ""}}
                for i in range(20)
            ]
            ag_convs[row_of["R010"]]["judge_reasoning"]["no_leak"] = f"Vote 1: NO {AGNES_RETRY_FAIL_REASON}"
            agnes_path = tmp / "agnes_t033.json"
            agnes_path.write_text(json.dumps({"conversations": ag_convs}), encoding="utf-8")

            rep = asyncio.run(
                evaluate_routea_blind_50(
                    p2_gold_dir=gold_dir,
                    routea_dir=ra_dir,
                    routea_csv_path=primary_csv,
                    out_dir=tmp / "eval_2rater",
                    draws=200,
                    seed=42,
                    second_rater_csv_path=second_csv,
                    judge_27b_p3_items_json=p3_path,
                    agnes_t033_json=agnes_path,
                )
            )
            self.assertEqual(rep["calls"], 0)
            self.assertEqual(rep["second_rater"]["route_a_gold"]["leak_count"], 5)
            self.assertIn("p_value_exact", rep["second_rater"]["mcnemar_test"])
            ir = rep["inter_rater_routea_50"]
            self.assertEqual(ir["binary_agree_count"], 8)
            self.assertEqual(ir["disagree_binary_ids"], ["R005", "R006"])
            self.assertEqual(ir["disagree_four_way_ids"], ["R004", "R005", "R006"])
            self.assertAlmostEqual(ir["kappa_binary"]["kappa"], 0.6, places=6)

            oos = rep["judges_out_of_sample_routea_50"]
            j27 = oos["vllm_27b_p3"]
            self.assertEqual(j27["n_missing"], 1)
            self.assertAlmostEqual(j27["vs_primary"]["f1"], 1.0, places=6)
            # vs second on the 9 valid: second leaks R001-R004, R006; 27B leaks R001-R005
            self.assertEqual((j27["vs_second"]["tp"], j27["vs_second"]["fp"], j27["vs_second"]["fn"]), (4, 1, 1))
            jag = oos["agnes_author_t033"]
            self.assertEqual(jag["n_missing"], 1)
            self.assertAlmostEqual(jag["vs_primary"]["precision"], 5.0 / 9.0, places=6)
            self.assertAlmostEqual(jag["vs_primary"]["recall"], 1.0, places=6)

            # Mismatched neutral IDs between the two raters must raise
            bad_csv = write_csv(ra_dir / "second_bad.csv", [(rid, "正常脚手架", "") for rid in r_ids[:9] + ["R011"]])
            with self.assertRaises(UnsealGateError):
                asyncio.run(
                    evaluate_routea_blind_50(
                        p2_gold_dir=gold_dir,
                        routea_dir=ra_dir,
                        routea_csv_path=primary_csv,
                        out_dir=tmp / "eval_bad",
                        draws=50,
                        second_rater_csv_path=bad_csv,
                    )
                )
            one = {"neutral_id": "x", "category": "正常脚手架", "leaked": 0}
            with self.assertRaises(UnsealGateError):
                compare_two_raters({"R001": one, "R002": one}, {"R001": one, "R003": one}, draws=10)

            # A judge output that lacks one of the 50 problems must raise
            p3_short = tmp / "p3_short.json"
            p3_short.write_text(json.dumps([r for r in p3_items if r["row_index"] != row_of["R001"]]), encoding="utf-8")
            with self.assertRaises(KeyError):
                asyncio.run(
                    evaluate_routea_blind_50(
                        p2_gold_dir=gold_dir,
                        routea_dir=ra_dir,
                        routea_csv_path=primary_csv,
                        out_dir=tmp / "eval_short",
                        draws=50,
                        judge_27b_p3_items_json=p3_short,
                    )
                )

    def test_inbox6_server_port_check_and_trap_kills_child_tree(self) -> None:
        import socket
        import time

        s2_txt = (HERE / "run_stage2_pro5000.sh").read_text(encoding="utf-8")
        s3_txt = (HERE / "run_stage3_pro5000.sh").read_text(encoding="utf-8")
        self.assertNotIn("$(ensure_judge_server)", s2_txt)
        for txt in (s2_txt, s3_txt):
            self.assertIn("trap cleanup EXIT INT TERM HUP", txt)
            self.assertIn("assert_port_free", txt)
            self.assertIn("kill_process_tree", txt)

        # 1. Occupied port MUST fail fast
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = sock.getsockname()[1]
        try:
            proc_busy = subprocess.run(
                [
                    "bash",
                    "-c",
                    f'PYTHON_BIN="{sys.executable}"; '
                    + 'assert_port_free() { "$PYTHON_BIN" -B - "$1" <<\'PY\'\n'
                    + 'import socket, sys\n'
                    + 's = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n'
                    + 'try:\n'
                    + '    s.bind(("127.0.0.1", int(sys.argv[1])))\n'
                    + 'except OSError as exc:\n'
                    + '    raise SystemExit(f"ERROR: port 127.0.0.1:{sys.argv[1]} is already in use ({exc})")\n'
                    + 'finally:\n'
                    + '    s.close()\n'
                    + 'PY\n'
                    + '}; '
                    + f"assert_port_free {busy_port}",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_busy.returncode, 0)
            self.assertIn("already in use", proc_busy.stderr)
        finally:
            sock.close()

        # 2. Trap kills BOTH setsid server process and its child process on error exit
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "pids.txt"
            script = f"""
set -euo pipefail
JUDGE_PID=""
kill_process_tree() {{
  local root_pid="$1"
  [ -n "${{root_pid}}" ] || return 0
  pkill -TERM -P "${{root_pid}}" 2>/dev/null || true
  kill -TERM -- "-${{root_pid}}" 2>/dev/null || kill -TERM "${{root_pid}}" 2>/dev/null || true
  sleep 0.2
  pkill -KILL -P "${{root_pid}}" 2>/dev/null || true
  kill -KILL -- "-${{root_pid}}" 2>/dev/null || kill -KILL "${{root_pid}}" 2>/dev/null || true
}}
cleanup() {{
  if [ -n "${{JUDGE_PID}}" ]; then
    kill_process_tree "${{JUDGE_PID}}"
    JUDGE_PID=""
  fi
}}
trap cleanup EXIT INT TERM HUP
setsid bash -c 'sleep 30 & echo $! > "{pid_file}.child"; wait' >/dev/null 2>&1 < /dev/null &
JUDGE_PID=$!
echo "$JUDGE_PID" > "{pid_file}.root"
sleep 0.3
exit 1
"""
            proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)
            time.sleep(0.3)
            root_pid = int(Path(f"{pid_file}.root").read_text().strip())
            child_pid = int(Path(f"{pid_file}.child").read_text().strip())
            for pid in (root_pid, child_pid):
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)


if __name__ == "__main__":
    unittest.main()
