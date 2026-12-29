"""Regression tests for T-090 Stage 0 Round 2 Rework (Inbox #7 Section 2).

Covers strictly:
  1. smoke-verify invokes the real grading function, reports ONLY grader_ok / grader_calls /
     missing_boxed / truncated (NEVER accuracy / correctness / gain), and fails loudly on
     broken grader or missing 'acc' key or missing eduardo grader.
  2. Four mutation-catching assertions identified in Claude's Round 1 review:
     - Mutation A: switching frozen draw order from rng.sample to rng.shuffle changes chosen 200.
     - Mutation B: building frozen draw order on 504 turn-clean pool instead of 505 seg_ge2 pool
       changes chosen 200.
     - Mutation C: prepare_dataset_and_examples MUST pass expected_examples=sample_n for BOTH
       Half A and Half B, and build_training_examples_for_half rejects wrong counts.
     - Mutation D: run_smoke_verify MUST reject swapped A/B source_ids AND a single substituted
       source_id even when length, half label, train_n_dialogues, and all hyperparams match.
"""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from t090_closed_book.closed_book_eval import ModelMismatchError
from t090_closed_book.config import BASE_MODEL_NAME
from t090_closed_book.data_prep import (
    FALLBACK_STUDENT_SYSTEM_PROMPT,
    build_training_examples_for_half,
    select_and_split_dataset,
)
from t090_closed_book import stage1_runner as sr
from t090_closed_book.stage1_runner import (
    prepare_dataset_and_examples,
    run_smoke_verify,
)


class _FakeTok:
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

    def apply_chat_template(self, messages: list, tokenize: bool = True, add_generation_prompt: bool = False):
        ids = []
        for m in messages:
            ids.extend(self.encode(f"<|start_header_id|>{m['role']}<|end_header_id|>"))
            ids.extend(self.encode(m["content"]))
            ids.extend(self.encode("<|eot_id|>"))
        if add_generation_prompt:
            ids.extend(self.encode("<|start_header_id|>assistant<|end_header_id|>"))
        return {"input_ids": ids}


def _setup_smoke_fixture(rd: Path, *, sids_a: list, sids_b: list, manifest_sids_a: list, manifest_sids_b: list) -> None:
    (rd / "prepared").mkdir(parents=True, exist_ok=True)
    items = [
        {
            "item_type": "homework",
            "line": "self_built",
            "source_id": f"exam_{i}",
            "variant_id": "v0",
            "half": "A" if i == 0 else "B",
            "problem": f"Compute {i}+3.",
            "answer": str(i + 3),
        }
        for i in range(2)
    ]
    (rd / "prepared" / "exam_items.jsonl").write_text(
        "\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8"
    )
    for h, ex_sids, man_sids in (("A", sids_a, manifest_sids_a), ("B", sids_b, manifest_sids_b)):
        ex_rows = [
            {
                "source_id": sid,
                "dialogue_idx": 0,
                "half": h,
                "turns": [
                    {"role": "system", "content": "sys", "compute_loss": False, "source_role": "system"},
                    {"role": "user", "content": "hint", "compute_loss": False, "source_role": "teacher"},
                    {"role": "assistant", "content": "reply one two", "compute_loss": True, "source_role": "student_reply"},
                ],
            }
            for sid in ex_sids
        ]
        (rd / "prepared" / f"train_examples_half_{h}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in ex_rows) + "\n", encoding="utf-8"
        )
        ad_dir = rd / "adapters" / f"student-ep1-{h}"
        ad_dir.mkdir(parents=True, exist_ok=True)
        (ad_dir / "adapter_model.safetensors").write_bytes(b"1234")
        (ad_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        (ad_dir / "adapter_manifest.json").write_text(
            json.dumps(
                {
                    "adapter_name": f"student-ep1-{h}",
                    "half": h,
                    "epochs": 1,
                    "lr": 1e-4,
                    "lora_r": 16,
                    "lora_alpha": 32,
                    "lora_dropout": 0.0,
                    "batch_size": 8,
                    "max_seq_len": 4096,
                    "save_dtype": "bfloat16",
                    "seed": 42,
                    "train_n_dialogues": len(ex_sids),
                    "source_ids": sorted(man_sids),
                    "adapter_bytes": 4,
                    "loss_decreased": True,
                }
            ),
            encoding="utf-8",
        )


def _write_505_pool(root: Path) -> dict:
    synth_p = root / "synth.jsonl"
    t023_p = root / "t023.jsonl"
    pre_p = root / "pre.jsonl"
    sl, tl, pl = [], [], []
    # Problem p504 fails T-053 turn filter (empty visible reply after </think>), so 505 -> 504!
    for i in range(505):
        sid = f"p{i:03d}"
        orig = f"ORIG_POOL_{i}: Solve {i + 2}*x + 9 = {3 * i + 17}."
        for d in range(2):
            t_msg = "think</think>   " if (i == 504 and d == 1) else "think</think>Useful step."
            sl.append(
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
                            {"role": "user", "content": "Understood."},
                        ],
                    }
                )
            )
        vs = [
            {
                "variant_id": "v0",
                "origin": "self_generated",
                "problem": f"HW_POOL_{i}: Evaluate {i + 11}*y - 5 = 39.",
                "answer": "4",
                "n_correct_hybrid": 5,
                "n_scored": 16,
            }
        ]
        tl.append(json.dumps({"source_id": sid, "split": "train", "source_problem": orig, "source_answer": "2", "variants": vs}))
        pl.append(json.dumps({"source_id": sid, "n_correct": 4, "n_scored": 16}))
    synth_p.write_text("\n".join(sl) + "\n", encoding="utf-8")
    t023_p.write_text("\n".join(tl) + "\n", encoding="utf-8")
    pre_p.write_text("\n".join(pl) + "\n", encoding="utf-8")
    return {"synth": synth_p, "t023": t023_p, "pre": pre_p}


class TestT090Rework2(unittest.TestCase):
    # ── Round 2 Item 1: smoke-verify runs real grader, reports only format/truncation, NO accuracy/gain ──
    def test_r2_item1_smoke_grader_runs_without_accuracy_and_catches_broken_grader(self) -> None:
        tok = _FakeTok()
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            _setup_smoke_fixture(
                rd,
                sids_a=["s_A1", "s_A2"],
                sids_b=["s_B1", "s_B2"],
                manifest_sids_a=["s_A1", "s_A2"],
                manifest_sids_b=["s_B1", "s_B2"],
            )
            # Item 0 returns boxed + stop; item 1 returns no-box + length (truncated)
            def _call(base, model, msgs, s):
                if "Compute 0+3." in msgs[0]["content"]:
                    return "Steps... \\boxed{3}", model, "stop"
                return "Cut off before box...", model, "length"

            def _nll(base, model, ids):
                lp = -1.5 if model == BASE_MODEL_NAME else -0.6
                return [None] + [lp] * (len(ids) - 1), model

            grader_seen = []
            def _grader(sol, gold):
                grader_seen.append((sol, gold))
                return {"acc": 1.0 if "\\boxed" in sol else 0.0, "incorrect_format": 0 if "\\boxed" in sol else 1}

            res = run_smoke_verify(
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
                tokenizer=tok,
                fetch_models_fn=lambda _: [BASE_MODEL_NAME, "student-ep1-A", "student-ep1-B"],
                smoke_call_fn=_call,
                nll_call_fn=_nll,
                grader_fn=_grader,
            )
            # 3 models x 2 items = 6 grader invocations
            self.assertEqual(len(grader_seen), 6)
            self.assertTrue(res["ok"])
            self.assertTrue(res["grader_ok"])
            self.assertEqual(res["grader_calls"], 6)
            self.assertEqual(res["missing_boxed_total"], 3)
            self.assertEqual(res["truncated_total"], 3)
            self.assertFalse(res["gain_peeked"])
            self.assertFalse(res["accuracy_reported"])
            # Ensure NO accuracy / correctness / gain keys leak into return payload
            flat_keys = set(res.keys())
            for mv in res["models"].values():
                flat_keys.update(mv.keys())
                self.assertEqual(mv["grader_calls"], 2)
                self.assertEqual(mv["missing_boxed"], 1)
                self.assertEqual(mv["truncated"], 1)
            for forbidden in ("acc", "accuracy", "n_correct", "correct", "pass_rate", "gain", "score"):
                self.assertNotIn(forbidden, flat_keys)

            # Broken grader (raises) MUST fail smoke-verify loudly
            def _boom(sol, gold):
                raise RuntimeError("grader exploded")
            with self.assertRaises(RuntimeError):
                run_smoke_verify(
                    run_dir=rd, api_bases=["http://g0/v1"], min_tier=1, lora_r=16, lora_alpha=32,
                    lora_dropout=0.0, lr=1e-4, batch_size=8, max_seq_len=4096, save_dtype="bfloat16",
                    seed=42, max_tokens=800, tokenizer=tok,
                    fetch_models_fn=lambda _: [BASE_MODEL_NAME, "student-ep1-A", "student-ep1-B"],
                    smoke_call_fn=_call, nll_call_fn=_nll, grader_fn=_boom,
                )

            # Grader missing 'acc' key MUST fail smoke-verify loudly
            with self.assertRaises(RuntimeError):
                run_smoke_verify(
                    run_dir=rd, api_bases=["http://g0/v1"], min_tier=1, lora_r=16, lora_alpha=32,
                    lora_dropout=0.0, lr=1e-4, batch_size=8, max_seq_len=4096, save_dtype="bfloat16",
                    seed=42, max_tokens=800, tokenizer=tok,
                    fetch_models_fn=lambda _: [BASE_MODEL_NAME, "student-ep1-A", "student-ep1-B"],
                    smoke_call_fn=_call, nll_call_fn=_nll,
                    grader_fn=lambda sol, gold: {"incorrect_format": 0},
                )

    # ── Round 2 Item 2 (Mutations A & B): catch shuffle vs sample AND 504-pool vs 505-pool ──
    def test_r2_item2_catches_shuffle_and_504_pool_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inp = _write_505_pool(Path(td))
            ds = select_and_split_dataset(
                synth_jsonl=inp["synth"],
                t023_jsonl=inp["t023"],
                source_pretest_jsonl=inp["pre"],
                seed=42,
                sample_n=200,
                expected_candidate_problems=504,
            )
            self.assertEqual(ds["summary"]["t053_seg_ge2_problems"], 505)
            self.assertEqual(ds["summary"]["t053_turn_clean_candidate_problems"], 504)
            chosen_set = {p["source_id"] for p in ds["half_A"] + ds["half_B"]}

            pool_505 = [f"p{i:03d}" for i in range(505)]
            pool_504 = [f"p{i:03d}" for i in range(504)]
            # Expected: frozen rng.sample on 505 seg_ge2 pool, skipping p504
            exp_sample_505 = {sid for sid in random.Random(42).sample(pool_505, 505) if sid != "p504"}
            exp_200 = set([sid for sid in random.Random(42).sample(pool_505, 505) if sid != "p504"][:200])
            self.assertEqual(chosen_set, exp_200)
            self.assertEqual(len(exp_sample_505), 504)

            # Mutation A: shuffle on 505 pool MUST yield a DIFFERENT set!
            shuf_505 = list(pool_505)
            random.Random(42).shuffle(shuf_505)
            mut_shuffle_200 = set([sid for sid in shuf_505 if sid != "p504"][:200])
            self.assertNotEqual(chosen_set, mut_shuffle_200)
            self.assertGreater(len(chosen_set ^ mut_shuffle_200), 0)

            # Mutation B: rng.sample on 504 turn-clean pool MUST yield a DIFFERENT set!
            mut_pool504_200 = set(random.Random(42).sample(pool_504, 504)[:200])
            self.assertNotEqual(chosen_set, mut_pool504_200)
            self.assertGreater(len(chosen_set ^ mut_pool504_200), 0)

    # ── Round 2 Item 2 (Mutation C): catch dropping expected_examples=sample_n (200 dialogues/half) ──
    def test_r2_item2_catches_missing_200_dialogue_check_per_half(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = _write_505_pool(root)
            captured_expected = []
            real_builder = build_training_examples_for_half

            def _spy_builder(half_problems, **kwargs):
                captured_expected.append(kwargs.get("expected_examples"))
                return real_builder(half_problems, **kwargs)

            with mock.patch.object(sr, "build_training_examples_for_half", side_effect=_spy_builder):
                prepare_dataset_and_examples(
                    run_dir=root / "run",
                    synth_jsonl=inp["synth"],
                    t023_jsonl=inp["t023"],
                    source_pretest_jsonl=inp["pre"],
                    sample_n=200,
                    seed=42,
                    student_system_prompt_tmpl=FALLBACK_STUDENT_SYSTEM_PROMPT,
                    expected_candidate_problems=504,
                    student_tokenizer=None,
                    max_seq_len=4096,
                )
            self.assertEqual(captured_expected, [200, 200])

            # Direct check: 199 dialogues vs expected_examples=200 MUST raise ValueError
            one_prob = [
                {
                    "source_id": "p0",
                    "half": "A",
                    "orig_problem": "Solve x=1.",
                    "dialogues": [
                        {
                            "dialogue_idx": 0,
                            "messages": [
                                {"role": "user", "content": "This is the problem I am trying to understand: Solve x=1."},
                                {"role": "assistant", "content": "t</think>Hint."},
                                {"role": "user", "content": "ok"},
                            ],
                        }
                    ],
                }
            ]
            with self.assertRaises(ValueError):
                build_training_examples_for_half(one_prob, expected_examples=2)

    # ── Round 2 Item 2 (Mutation D): catch dropping exact source_id check in smoke-verify ──
    def test_r2_item2_catches_swapped_and_substituted_source_ids_in_smoke(self) -> None:
        tok = _FakeTok()
        _ok_call = lambda base, model, msgs, s: ("ok \\boxed{1}", model, "stop")
        _ok_nll = lambda base, model, ids: ([None] + ([-1.5] if model == BASE_MODEL_NAME else [-0.5]) * (len(ids) - 1), model)
        _ok_grader = lambda sol, gold: {"acc": 1.0, "incorrect_format": 0}

        # Case 1: Half A and Half B source_ids SWAPPED in adapter manifests (same len, same hyperparams!)
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            _setup_smoke_fixture(
                rd,
                sids_a=["s_A1", "s_A2"],
                sids_b=["s_B1", "s_B2"],
                manifest_sids_a=["s_B1", "s_B2"],
                manifest_sids_b=["s_A1", "s_A2"],
            )
            with self.assertRaises(ModelMismatchError):
                run_smoke_verify(
                    run_dir=rd, api_bases=["http://g0/v1"], min_tier=1, lora_r=16, lora_alpha=32,
                    lora_dropout=0.0, lr=1e-4, batch_size=8, max_seq_len=4096, save_dtype="bfloat16",
                    seed=42, max_tokens=800, tokenizer=tok,
                    fetch_models_fn=lambda _: [BASE_MODEL_NAME, "student-ep1-A", "student-ep1-B"],
                    smoke_call_fn=_ok_call, nll_call_fn=_ok_nll, grader_fn=_ok_grader,
                )

        # Case 2: ONE single source_id substituted in Half A manifest (same count=2!)
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            _setup_smoke_fixture(
                rd,
                sids_a=["s_A1", "s_A2"],
                sids_b=["s_B1", "s_B2"],
                manifest_sids_a=["s_A1", "s_A_WRONG"],
                manifest_sids_b=["s_B1", "s_B2"],
            )
            with self.assertRaises(ModelMismatchError):
                run_smoke_verify(
                    run_dir=rd, api_bases=["http://g0/v1"], min_tier=1, lora_r=16, lora_alpha=32,
                    lora_dropout=0.0, lr=1e-4, batch_size=8, max_seq_len=4096, save_dtype="bfloat16",
                    seed=42, max_tokens=800, tokenizer=tok,
                    fetch_models_fn=lambda _: [BASE_MODEL_NAME, "student-ep1-A", "student-ep1-B"],
                    smoke_call_fn=_ok_call, nll_call_fn=_ok_nll, grader_fn=_ok_grader,
                )


if __name__ == "__main__":
    unittest.main()
