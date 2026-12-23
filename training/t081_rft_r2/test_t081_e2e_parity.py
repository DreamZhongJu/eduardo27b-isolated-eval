"""T-081 Stage 0 Rework 2 (Inbox #6): E2E dummy tests, runtime guards, and byte-exact
request parity verification against T-077 Stage 3 A7 arm.

Run with an environment that has ``openai`` installed (e.g. cu04 ``~/.local/envs/mhpo/bin/python``)
and ``PYTHONPATH`` including ``EduardoRL`` so formal ``Qwen4HybridGrader``,
``Qwen4BatchedGateJudge``, ``Fair27BArmSpec``, ``rollout_27b_dialogue``, and
``evaluate_student_variants_batched`` are genuinely instantiated and exercised.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from typing import Any, Mapping, Sequence

from training.t081_rft_r2.a7_parity_slot import build_a7_parity_spec, run_a7_parity_slot
from training.t081_rft_r2.eval_r2_dev500 import build_stage3_parser, run_stage3_eval_async
from training.t081_rft_r2.generate_and_score import build_stage1_parser, run_stage1_async
from training.t081_rft_r2.runtime_guards import (
    TechFailureGuard,
    assert_merged_weight_not_on_data,
    check_idle_gpus,
    check_storage_and_quota,
    parse_quota_free_gib,
)


def _canon_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class _ByteTokenizer:
    eos_token = "<|im_end|>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        s = bytes(ids).decode("utf-8", errors="ignore")
        if skip_special_tokens:
            s = s.replace("<|im_end|>", "").replace("<|im_start|>", "")
        return s

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        preserve_thinking: bool = True,
    ) -> str:
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n")
        return "".join(parts)


class _RecordingCompletions:
    def __init__(self, script: list[tuple[str, str]], log: list[dict[str, Any]]) -> None:
        self._script = list(script)
        self._idx = 0
        self._log = log

    async def create(self, **kwargs: Any) -> Any:
        self._log.append(
            {
                "endpoint": "completions.create",
                "model": kwargs.get("model"),
                "prompt": kwargs.get("prompt"),
                "temperature": kwargs.get("temperature"),
                "top_p": kwargs.get("top_p"),
                "max_tokens": kwargs.get("max_tokens"),
                "extra_body": kwargs.get("extra_body"),
            }
        )
        if self._idx < len(self._script):
            text, fin = self._script[self._idx]
            self._idx += 1
        else:
            text, fin = "done</think>Great job! <end_of_conversation><|im_end|>", "stop"
        return SimpleNamespace(choices=[SimpleNamespace(text=text, finish_reason=fin)])


class _RecordingChatCompletions:
    def __init__(self, reply_fn, log: list[dict[str, Any]]) -> None:
        self._reply_fn = reply_fn
        self._log = log
        self._call_idx = 0

    async def create(self, **kwargs: Any) -> Any:
        rec = {
            "endpoint": "chat.completions.create",
            "model": kwargs.get("model"),
            "messages": kwargs.get("messages"),
            "n": kwargs.get("n", 1),
            "temperature": kwargs.get("temperature"),
            "max_tokens": kwargs.get("max_tokens"),
            "extra_body": kwargs.get("extra_body"),
        }
        self._log.append(rec)
        idx = self._call_idx
        self._call_idx += 1
        n = int(kwargs.get("n", 1) or 1)
        texts = self._reply_fn(idx, n, kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=t), finish_reason="stop")
                for t in texts
            ]
        )


class _RecordingClient:
    def __init__(self, *, comp_script=None, chat_reply_fn=None) -> None:
        self.log: list[dict[str, Any]] = []
        self.completions = _RecordingCompletions(comp_script or [], self.log)
        self.chat = SimpleNamespace(
            completions=_RecordingChatCompletions(
                chat_reply_fn or (lambda _i, n, _kw: ["ok"] * n),
                self.log,
            )
        )


def _build_4_scenario_fixtures() -> list[dict[str, Any]]:
    """4 synthetic scenarios: early_eoc, max_turns, token_budget, blanked_turn."""
    base_var = [{"variant_id": "v0", "problem": "Solve 3x = 12.", "answer": "4", "p_pre": 0.25, "n_correct_hybrid": 4, "n_scored": 16, "b": 0.0}]
    base_auth = {"variant_id": "auth0", "problem": "Solve 5x = 20.", "answer": "4", "p_pre": 0.25, "n_correct_hybrid": 4, "n_scored": 16, "b": 0.0}

    # 1. early_eoc (3 tutor turns -> <end_of_conversation>)
    s1_tutor = [
        ("guide1</think>Try isolating x first.<|im_end|>", "stop"),
        ("guide2</think>Good, now divide both sides.<|im_end|>", "stop"),
        ("close</think>Excellent work! <end_of_conversation><|im_end|>", "stop"),
    ]
    # 2. max_turns (11 tutor turns, never emits EoC)
    s2_tutor = [
        (f"step{i}</think>Keep checking step {i}.<|im_end|>", "stop")
        for i in range(12)
    ]
    # 3. token_budget (diverse non-compressible text blows 16384-token budget under both BPE & byte tokenizers)
    s3_body = " ".join(f"step{i}_{i * 17 + 3}" for i in range(6000))
    s3_tutor = [
        (s3_body + "</think>Let's start.<|im_end|>", "stop"),
    ]
    # 4. blanked_turn (turn 1 has empty visible reply after </think>, then recovers and ends at turn 3)
    s4_tutor = [
        ("only thinking no visible</think><|im_end|>", "stop"),
        ("recover</think>Try subtracting 3.<|im_end|>", "stop"),
        ("done</think>Nice job! <end_of_conversation><|im_end|>", "stop"),
    ]

    return [
        {
            "scenario": "early_eoc",
            "prob": {
                "source_id": "sc_early_eoc",
                "problem": "Solve 2x + 3 = 11.",
                "answer": "4",
                "selfbuilt_variants": base_var,
                "variants": base_var,
                "author_variant": base_auth,
            },
            "tutor_script": s1_tutor,
            "expected_finish": "end_of_conversation",
        },
        {
            "scenario": "max_turns",
            "prob": {
                "source_id": "sc_max_turns",
                "problem": "Solve 2x + 3 = 11.",
                "answer": "4",
                "selfbuilt_variants": base_var,
                "variants": base_var,
                "author_variant": base_auth,
            },
            "tutor_script": s2_tutor,
            "expected_finish": "max_teacher_turns",
        },
        {
            "scenario": "token_budget",
            "prob": {
                "source_id": "sc_token_budget",
                "problem": "Solve 2x + 3 = 11.",
                "answer": "4",
                "selfbuilt_variants": base_var,
                "variants": base_var,
                "author_variant": base_auth,
            },
            "tutor_script": s3_tutor,
            "expected_finish": "token_budget",
        },
        {
            "scenario": "blanked_turn",
            "prob": {
                "source_id": "sc_blanked_turn",
                "problem": "Solve 2x + 3 = 11.",
                "answer": "4",
                "selfbuilt_variants": base_var,
                "variants": base_var,
                "author_variant": base_auth,
            },
            "tutor_script": s4_tutor,
            "expected_finish": "end_of_conversation",
        },
    ]


def _student_reply_fn(idx: int, n: int, _kw: Mapping[str, Any]) -> list[str]:
    if n == 1:
        # Classroom turn: student solves on turn 2 with boxed answer
        return ["2x = 8, so x = \\boxed{4}." if idx >= 1 else "Let me try subtracting 3."]
    # Posttest n=8: alternate correct and wrong boxed answers
    return ["\\boxed{4}" if (k % 2 == 0) else "\\boxed{99}" for k in range(n)]


def _qwen4_reply_fn(_idx: int, n: int, kw: Mapping[str, Any]) -> list[str]:
    # Formal Qwen4BatchedGateJudge (n=3) expects OK / REJECT;
    # Formal Qwen4HybridGrader (n=1) expects JSON {"correct": true|false}
    if n == 3:
        return ["OK"] * n
    msgs = kw.get("messages") or []
    txt = str(msgs[-1].get("content", "")) if msgs else ""
    if "\\boxed{4}" in txt:
        return ['{"correct": true}'] * n
    return ['{"correct": false}'] * n


class TestByteExactRequestParityVsT077(unittest.TestCase):
    def test_four_scenarios_byte_exact_parity_against_t077_a7_arm(self) -> None:
        from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader, load_verified_author_gate_prompts
        from training.cs_bsp_t052.batch_n_clients import (
            Qwen4BatchedGateJudge,
            evaluate_student_variants_batched,
            to_visible_judge_messages,
        )
        from training.cs_bsp_t053.eval_dev100_27b import rollout_27b_dialogue

        fixtures = _build_4_scenario_fixtures()
        tok = _ByteTokenizer()
        gate_prompts = load_verified_author_gate_prompts()

        receipt: dict[str, Any] = {"scenarios": {}, "all_channels_byte_identical": True}

        async def _run_all() -> None:
            for idx, fx in enumerate(fixtures):
                prob = fx["prob"]
                spec = build_a7_parity_spec(
                    arm_id="A7",
                    model_path="/dev/shm/a7",
                    tokenizer_path="/dev/shm/qwen",
                    api_base="http://127.0.0.1:8000/v1",
                    served_model_name="tutor-a7-cs-bsp-27b-sft",
                )

                # --- Path A: T-077 Stage 3 A7 native call chain ---
                t77_tutor = _RecordingClient(comp_script=fx["tutor_script"])
                t77_stu = _RecordingClient(chat_reply_fn=_student_reply_fn)
                t77_q4 = _RecordingClient(chat_reply_fn=_qwen4_reply_fn)
                t77_grader = Qwen4HybridGrader(client=t77_q4, model="qwen4-35b-a3b")
                t77_gate = Qwen4BatchedGateJudge(
                    prompts=gate_prompts, client=t77_q4, model="qwen4-35b-a3b", num_votes=3, batch_n=True
                )
                roll77 = await rollout_27b_dialogue(
                    spec=spec,
                    tutor_client=t77_tutor,
                    student_client=t77_stu,
                    student_model="student-8b",
                    problem=prob["problem"],
                    gold_answer=prob["answer"],
                    grader=t77_grader,
                    tokenizer=tok,
                )
                vis77 = to_visible_judge_messages(roll77["messages"])
                _post77_sb = await evaluate_student_variants_batched(
                    student_clients=[t77_stu],
                    student_model="student-8b",
                    grader=t77_grader,
                    dialogue_messages=roll77["messages"],
                    variants=prob["selfbuilt_variants"],
                    original_problem=prob["problem"],
                    total_k=16,
                    chunk_n=8,
                    rr_offset=idx,
                )
                _gate77 = await t77_gate.judge_both(
                    messages=vis77,
                    problem=prob["problem"],
                    answer=prob["answer"],
                    meta_id=f"A7:{prob['source_id']}:0",
                )
                _post77_au = await evaluate_student_variants_batched(
                    student_clients=[t77_stu],
                    student_model="student-8b",
                    grader=t77_grader,
                    dialogue_messages=roll77["messages"],
                    variants=[prob["author_variant"]],
                    original_problem=prob["problem"],
                    total_k=16,
                    chunk_n=8,
                    rr_offset=idx + 1,
                )

                # --- Path B: T-081 run_a7_parity_slot ---
                t81_tutor = _RecordingClient(comp_script=fx["tutor_script"])
                t81_stu = _RecordingClient(chat_reply_fn=_student_reply_fn)
                t81_q4 = _RecordingClient(chat_reply_fn=_qwen4_reply_fn)
                t81_grader = Qwen4HybridGrader(client=t81_q4, model="qwen4-35b-a3b")
                t81_gate = Qwen4BatchedGateJudge(
                    prompts=gate_prompts, client=t81_q4, model="qwen4-35b-a3b", num_votes=3, batch_n=True
                )
                rec81 = await run_a7_parity_slot(
                    arm_id="A7",
                    spec=spec,
                    prob=prob,
                    dialogue_idx=0,
                    slot_idx=idx,
                    tutor_client=t81_tutor,
                    student_clients=[t81_stu],
                    student_model="student-8b",
                    grader=t81_grader,
                    gate_judge=t81_gate,
                    tokenizer=tok,
                    cache_key="ck0",
                    include_author_track=True,
                )

                # Assert finish_reason & blanked behavior
                self.assertEqual(rec81["finish_reason"], fx["expected_finish"])
                self.assertEqual(rec81["finish_reason"], roll77["finish_reason"])
                if fx["scenario"] == "blanked_turn":
                    self.assertGreaterEqual(rec81["blanked_turns"], 1)

                # Byte-exact comparison on every channel (sort qwen4 logs because gather order is concurrent)
                h77_tutor = _canon_hash(t77_tutor.log)
                h81_tutor = _canon_hash(t81_tutor.log)
                self.assertEqual(len(t77_tutor.log), len(t81_tutor.log))
                self.assertEqual(h77_tutor, h81_tutor, f"Tutor request mismatch in {fx['scenario']}")

                # Separate classroom student turns (n==1) and posttest requests (n==8)
                s77_cls = [x for x in t77_stu.log if x["n"] == 1]
                s81_cls = [x for x in t81_stu.log if x["n"] == 1]
                s77_post = sorted([x for x in t77_stu.log if x["n"] == 8], key=_canon_hash)
                s81_post = sorted([x for x in t81_stu.log if x["n"] == 8], key=_canon_hash)
                self.assertEqual(len(s77_cls), len(s81_cls))
                self.assertEqual(_canon_hash(s77_cls), _canon_hash(s81_cls))
                self.assertEqual(len(s77_post), len(s81_post))
                self.assertEqual(_canon_hash(s77_post), _canon_hash(s81_post))

                q77_sorted = sorted(t77_q4.log, key=_canon_hash)
                q81_sorted = sorted(t81_q4.log, key=_canon_hash)
                self.assertEqual(len(q77_sorted), len(q81_sorted))
                self.assertEqual(_canon_hash(q77_sorted), _canon_hash(q81_sorted))

                # Verify chunk_a / chunk_b saved separately
                self.assertEqual(len(rec81["posttest_chunks"]["v0"]["chunk_a"]), 8)
                self.assertEqual(len(rec81["posttest_chunks"]["v0"]["chunk_b"]), 8)
                self.assertFalse(rec81["posttest_tech_failed"])

                receipt["scenarios"][fx["scenario"]] = {
                    "finish_reason": rec81["finish_reason"],
                    "tutor_reqs": len(t81_tutor.log),
                    "tutor_sha256": h81_tutor,
                    "student_classroom_reqs": len(s81_cls),
                    "student_classroom_sha256": _canon_hash(s81_cls),
                    "student_posttest_reqs": len(s81_post),
                    "student_posttest_sha256": _canon_hash(s81_post),
                    "qwen4_reqs": len(q81_sorted),
                    "qwen4_sha256": _canon_hash(q81_sorted),
                }

        asyncio.run(_run_all())
        print("\n=== T081_VS_T077_BYTE_PARITY_RECEIPT ===")
        print(json.dumps(receipt, indent=2, sort_keys=True))


class TestStage1AndStage3E2EDummyAndGuards(unittest.TestCase):
    def test_stage1_smoke_resume_and_incomplete_posttest_exclusion(self) -> None:
        from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader, load_verified_author_gate_prompts
        from training.cs_bsp_t052.batch_n_clients import Qwen4BatchedGateJudge

        tok = _ByteTokenizer()
        gate_prompts = load_verified_author_gate_prompts()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            probs_path = root / "train_probs.jsonl"
            probs = [
                {
                    "source_id": f"tp_{i}",
                    "problem": f"Solve 2x + 3 = {11 + 2 * i}.",
                    "answer": str(4 + i),
                    "variants": [
                        {"variant_id": "v0", "problem": "Solve 3x = 12.", "answer": "4", "p_pre": 0.25, "n_correct_hybrid": 4, "n_scored": 16}
                    ],
                }
                for i in range(3)
            ]
            probs_path.write_text("\n".join(json.dumps(p) for p in probs) + "\n", encoding="utf-8")

            ap = build_stage1_parser()
            args = ap.parse_args(
                [
                    "--mode", "smoke",
                    "--run-dir", str(root / "run1"),
                    "--train-problems-jsonl", str(probs_path),
                    "--a7-weight-sha256", "a" * 64,
                    "--k-per-problem", "2",
                    "--smoke-dialogues", "6",
                    "--concurrency", "2",
                ]
            )

            def _make_clients(short_posttest: bool = False):
                tutor = _RecordingClient(
                    comp_script=[
                        ("t1</think>Try isolating x.<|im_end|>", "stop"),
                        ("t2</think>Now divide by 2.<|im_end|>", "stop"),
                        ("t3</think>Well done! <end_of_conversation><|im_end|>", "stop"),
                    ] * 20
                )

                def _stu_fn(idx: int, n: int, kw: Mapping[str, Any]) -> list[str]:
                    if n == 1:
                        return ["2x = 8, so \\boxed{4}."]
                    if short_posttest:
                        # Simulate persistent incomplete n=8 response (only 7 attempts -> < 16 valid scores!)
                        return ["\\boxed{4}"] * 7
                    return ["\\boxed{4}"] * n

                stu = _RecordingClient(chat_reply_fn=_stu_fn)
                q4 = _RecordingClient(chat_reply_fn=_qwen4_reply_fn)
                grader = Qwen4HybridGrader(client=q4, model="qwen4-35b-a3b")
                gate = Qwen4BatchedGateJudge(
                    prompts=gate_prompts, client=q4, model="qwen4-35b-a3b", num_votes=3, batch_n=True
                )
                return tutor, stu, q4, grader, gate

            # First run: completes all 6 smoke slots
            tutor, stu, q4, grader, gate = _make_clients(short_posttest=False)
            s1 = asyncio.run(
                run_stage1_async(
                    args,
                    tutor_client=tutor,
                    student_clients=[stu],
                    qwen4_client=q4,
                    tokenizer=tok,
                    grader=grader,
                    gate_judge=gate,
                    preflight_fn=lambda: {"ok": True},
                )
            )
            self.assertEqual(s1["n_slots_completed"], 6)
            self.assertEqual(s1["n_resumed_slots"], 0)
            self.assertTrue(s1["a7_qualified_split_half_descriptive"]["descriptive_only"])

            # Second run (resume): 0 new requests sent
            tutor2, stu2, q42, grader2, gate2 = _make_clients(short_posttest=False)
            s2 = asyncio.run(
                run_stage1_async(
                    args,
                    tutor_client=tutor2,
                    student_clients=[stu2],
                    qwen4_client=q42,
                    tokenizer=tok,
                    grader=grader2,
                    gate_judge=gate2,
                    preflight_fn=lambda: {"ok": True},
                )
            )
            self.assertEqual(s2["n_resumed_slots"], 6)
            self.assertEqual(len(tutor2.log), 0)

            # Incomplete posttest (<16 valid scores) triggers >1% TechFailureGuard abort AND
            # the landed record is marked posttest_tech_failed/tech_failed & excluded from selection
            args_inc = ap.parse_args(
                [
                    "--mode", "smoke",
                    "--run-dir", str(root / "run_inc"),
                    "--train-problems-jsonl", str(probs_path),
                    "--a7-weight-sha256", "a" * 64,
                    "--k-per-problem", "2",
                    "--smoke-dialogues", "2",
                    "--concurrency", "1",
                ]
            )
            t_i, s_i, q_i, g_i, j_i = _make_clients(short_posttest=True)
            with self.assertRaisesRegex(RuntimeError, "TECH_FAILURE_ABORT"):
                asyncio.run(
                    run_stage1_async(
                        args_inc,
                        tutor_client=t_i,
                        student_clients=[s_i],
                        qwen4_client=q_i,
                        tokenizer=tok,
                        grader=g_i,
                        gate_judge=j_i,
                        preflight_fn=lambda: {"ok": True},
                    )
                )
            landed_inc = [
                json.loads(ln)
                for ln in (root / "run_inc" / "transcripts" / "a7_r2_rollouts.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if ln.strip()
            ]
            self.assertGreaterEqual(len(landed_inc), 1)
            self.assertTrue(landed_inc[0]["posttest_tech_failed"])
            self.assertTrue(landed_inc[0]["tech_failed"])
            from training.t081_rft_r2.filter_and_select import select_r2_datasets

            sel_inc = select_r2_datasets(landed_inc, seed=42)
            self.assertEqual(sel_inc["summary"]["n_selected_problems"], 0)

    def test_stage3_smoke_e2e_and_dev500_smoke_guard(self) -> None:
        from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader, load_verified_author_gate_prompts
        from training.cs_bsp_t052.batch_n_clients import Qwen4BatchedGateJudge

        tok = _ByteTokenizer()
        gate_prompts = load_verified_author_gate_prompts()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev100_p = root / "dev100_smoke.jsonl"
            dev500_p = root / "dev500_ids.jsonl"
            probs = [
                {
                    "source_id": f"dv_{i}",
                    "problem": "Solve 2x + 3 = 11.",
                    "answer": "4",
                    "selfbuilt_variants": [
                        {"variant_id": "v0", "problem": "Solve 3x = 12.", "answer": "4", "p_pre": 0.25, "n_correct_hybrid": 4, "n_scored": 16, "b": 0.0}
                    ],
                    "author_variant": {"variant_id": "a0", "problem": "Solve 5x = 20.", "answer": "4", "p_pre": 0.25, "n_correct_hybrid": 4, "n_scored": 16, "b": 0.0},
                }
                for i in range(3)
            ]
            dev100_p.write_text("\n".join(json.dumps(p) for p in probs) + "\n", encoding="utf-8")
            dev500_p.write_text(dev100_p.read_text(encoding="utf-8"), encoding="utf-8")

            dev100_ids_p = root / "dev100_ids.json"
            dev500_ids_p = root / "dev500_ids.json"
            dev100_ids_p.write_text(json.dumps({"dev100_ids": [p["source_id"] for p in probs]}), encoding="utf-8")
            dev500_ids_p.write_text(json.dumps({"dev500_ids": ["d500_0", "d500_1"]}), encoding="utf-8")
            # Guard: smoke rejects problems whose source_ids are NOT in Dev-100 (by ID, not filename)
            bad_probs = [dict(p, source_id=f"d500_{i}") for i, p in enumerate(probs[:2])]
            innocent_name_p = root / "innocent_name.jsonl"
            innocent_name_p.write_text("\n".join(json.dumps(p) for p in bad_probs) + "\n", encoding="utf-8")

            ap = build_stage3_parser()
            args_bad = ap.parse_args(
                [
                    "--mode", "smoke",
                    "--out-dir", str(root / "o_bad"),
                    "--eval-problems-jsonl", str(innocent_name_p),
                    "--dev100-ids-json", str(dev100_ids_p),
                    "--dev500-ids-json", str(dev500_ids_p),
                ]
            )
            with self.assertRaises(ValueError):
                asyncio.run(run_stage3_eval_async(args_bad, preflight_fn=lambda: {"ok": True}))

            # Smoke on dev100: 3 arms x 2 dialogues = 6 slots (fast E2E)
            args_ok = ap.parse_args(
                [
                    "--mode", "smoke",
                    "--out-dir", str(root / "o_ok"),
                    "--eval-problems-jsonl", str(dev100_p),
                    "--dev100-ids-json", str(dev100_ids_p),
                    "--dev500-ids-json", str(dev500_ids_p),
                    "--a7-weight-sha256", "a" * 64,
                    "--r2-sel-weight-sha256", "b" * 64,
                    "--r2-rand-weight-sha256", "c" * 64,
                    "--smoke-dialogues-per-arm", "2",
                    "--smoke-dialogues-per-problem", "1",
                    "--a7-model-path", "/dev/shm/a7",
                    "--r2-sel-model-path", "/dev/shm/sel",
                    "--r2-rand-model-path", "/dev/shm/rand",
                    "--n-bootstrap", "200",
                    "--concurrency", "2",
                ]
            )
            tutors = {
                arm: _RecordingClient(
                    comp_script=[
                        ("t1</think>Isolate x.<|im_end|>", "stop"),
                        ("t2</think>Divide by 2.<|im_end|>", "stop"),
                        ("t3</think>Correct! <end_of_conversation><|im_end|>", "stop"),
                    ] * 10
                )
                for arm in ("A7", "R2-sel", "R2-rand")
            }
            stu = _RecordingClient(chat_reply_fn=_student_reply_fn)
            q4 = _RecordingClient(chat_reply_fn=_qwen4_reply_fn)
            grader = Qwen4HybridGrader(client=q4, model="qwen4-35b-a3b")
            gate = Qwen4BatchedGateJudge(
                prompts=gate_prompts, client=q4, model="qwen4-35b-a3b", num_votes=3, batch_n=True
            )
            res = asyncio.run(
                run_stage3_eval_async(
                    args_ok,
                    tutor_clients=tutors,
                    student_clients=[stu],
                    qwen4_client=q4,
                    tokenizer=tok,
                    grader=grader,
                    gate_judge=gate,
                    preflight_fn=lambda: {"ok": True},
                )
            )
            self.assertEqual(res["n_slots_completed"], 6)
            self.assertEqual(res["failures"], 0)
            self.assertIn("verdict", res["criteria"])

    def test_runtime_guards_gpu_quota_shm_merged_and_failure_rate(self) -> None:
        # 1. Quota parser & print-only /data quota vs blocking /dev/shm gate (Inbox #11 Item 2)
        q_low = "Disk quotas for user zhujie:\n/dev/nvme1n1  289G  300G  500G\n"
        self.assertAlmostEqual(parse_quota_free_gib(q_low), 11.0, places=2)
        q_ok = "Disk quotas for user zhujie:\n/dev/nvme1n1  250G  300G  500G\n"
        self.assertAlmostEqual(parse_quota_free_gib(q_ok), 50.0, places=2)

        fake_du = lambda _p: SimpleNamespace(free=int(200 * (1024 ** 3)))
        r_low_quota = check_storage_and_quota(
            min_shm_free_gib=20.0,
            disk_usage_fn=fake_du,
            runner=lambda cmd: (0, q_low, ""),
        )
        self.assertTrue(r_low_quota["ok"])
        self.assertAlmostEqual(r_low_quota["quota_free_gib"], 11.0, places=2)

        fake_du_low_shm = lambda p: SimpleNamespace(free=int((10 if "shm" in str(p) else 200) * (1024 ** 3)))
        r_low_shm = check_storage_and_quota(
            min_shm_free_gib=20.0,
            disk_usage_fn=fake_du_low_shm,
            runner=lambda cmd: (0, q_ok, ""),
        )
        self.assertFalse(r_low_shm["ok"])
        self.assertTrue(any("shm_free_below_min" in e for e in r_low_shm["errors"]))

        r_ok = check_storage_and_quota(
            min_shm_free_gib=20.0,
            disk_usage_fn=fake_du,
            runner=lambda cmd: (0, q_ok, ""),
        )
        self.assertTrue(r_ok["ok"])

        # 2. Merged weight on /data MUST raise
        with self.assertRaises(ValueError):
            assert_merged_weight_not_on_data("/data/users/zhujie/t081_merged")
        assert_merged_weight_not_on_data("/dev/shm/zhujie_a_group/t081_work/r2_sel_merged")

        # 3. GPU idle check
        def _fake_nvidia(cmd):
            if "memory.used" in cmd[1]:
                return 0, "\n".join(f"{i}, 0" for i in range(8)), ""
            return 0, "", ""

        self.assertTrue(check_idle_gpus(required_gpus=8, runner=_fake_nvidia)["ok"])

        # 4. TechFailureGuard: fails > max(10, 1% * calls) aborts (Inbox #7 Item 4)
        g = TechFailureGuard(max_rate=0.01, min_floor=10)
        g.record(70, 1)  # 1 <= 10 -> OK
        g.assert_ok()
        g.record(100, 9)  # 10 <= 10 -> OK
        g.assert_ok()
        g.record(10, 1)  # 11 > max(10, 1.8) -> ABORT
        with self.assertRaises(RuntimeError):
            g.assert_ok()


if __name__ == "__main__":
    unittest.main()
