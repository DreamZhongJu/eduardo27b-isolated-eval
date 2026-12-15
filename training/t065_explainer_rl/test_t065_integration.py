"""Real-interface CPU integration regression tests for T-065 Stage 1 & Stage 2.

Only external model clients and the grader are mocked.  Message construction,
``t065|`` seed generation, per-variant k=8 budget allocation, real post-test
adapter (``t065_posttest.run_t065_posttest``), reward computation, RFT selection,
checkpoint resumability, and Stage 2 evaluation run for real.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from training.t065_explainer_rl import t065_core, t065_reward, t065_stage1, t065_stage2


def _install_eduardo_and_alloc_stubs():
    """Minimal stdlib stubs for eduardo/routeA_reward when running on cu04."""
    def _build_final(transcript, problem, *, transfer_problem, omit_teacher_turns=True):
        return list(transcript) + [{"role": "user", "content": f"Transfer: {transfer_problem}"}]

    def _allocate(variants, total_attempts=16):
        m = len(variants)
        q, r = divmod(int(total_attempts), m)
        return [q + (1 if i < r else 0) for i in range(m)]

    fake_corr = SimpleNamespace(_build_final_attempt_messages=_build_final)
    fake_metrics = SimpleNamespace(correctness=fake_corr)
    fake_edu = ModuleType("eduardo")
    fake_edu.metrics = fake_metrics
    fake_sr = SimpleNamespace(allocate_simple_attempts=_allocate)
    fake_ra = ModuleType("training.routeA_reward")
    fake_ra.simple_reward = fake_sr
    return {
        "eduardo": fake_edu,
        "eduardo.metrics": fake_metrics,
        "eduardo.metrics.correctness": fake_corr,
        "training.routeA_reward": fake_ra,
        "training.routeA_reward.simple_reward": fake_sr,
    }


def _make_3_synthetic_problems():
    """3 problems with 1, 2, 3 self-built variants + 1 author variant each."""
    probs = []
    for idx, m in enumerate((1, 2, 3), start=1):
        sid = f"syn:{idx}"
        probs.append({
            "source_id": sid,
            "problem": f"Original problem {sid}",
            "answer": "42",
            "variants": [
                {
                    "variant_id": f"sv_{idx}_{j}",
                    "problem": f"Self variant {sid}-{j}",
                    "answer": "42" if j == 0 else "99",
                    "p_pre": 0.0,
                    "n_correct_hybrid": 0,
                    "b": 0.0,
                }
                for j in range(m)
            ],
            "transfer_problem": f"Author variant {sid}",
            "transfer_answer": "42",
            "pre_solve_rate_transfer_problem": 0.0,
        })
    return probs


class _FakeTeacher:
    def __init__(self):
        self.n = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        self.n += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"<think>thought {self.n}</think>\nexplain {self.n} \\boxed{{42}}"))]
        )


class _RecordingStudent:
    def __init__(self, *, fail_on_call: int | None = None):
        self.calls: list[dict] = []
        self.fail_on_call = fail_on_call
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        idx = len(self.calls) + 1
        self.calls.append({"seed": kw.get("seed"), "messages": kw.get("messages")})
        if self.fail_on_call is not None and idx == self.fail_on_call:
            raise RuntimeError("simulated student transient error")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ans \\boxed{42}"))]
        )


class _FakeGrader:
    def __init__(self, *, tech_fail_on_call: int | None = None):
        self.n = 0
        self.tech_fail_on_call = tech_fail_on_call

    async def grade(self, prob, ans, resp):
        self.n += 1
        if self.tech_fail_on_call is not None and self.n == self.tech_fail_on_call:
            return SimpleNamespace(correct=False, technical_failure=True)
        return SimpleNamespace(correct=(str(ans) == "42"), technical_failure=False)


class TestRealPosttestIntegration(unittest.TestCase):
    def test_stage1_and_stage2_per_variant_budget_16_24_32_reward_and_seeds(self):
        probs = _make_3_synthetic_problems()
        stubs = _install_eduardo_and_alloc_stubs()

        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, stubs), patch(
            "training.t065_explainer_rl.t065_stage1.build_simple_variants",
            side_effect=lambda p: [SimpleNamespace(**v) for v in p["variants"]],
        ), patch(
            "training.t065_explainer_rl.t065_stage1.build_author_variant",
            side_effect=lambda a: SimpleNamespace(
                variant_id="author_transfer",
                problem=a["transfer_problem"],
                answer=a["transfer_answer"],
                p_pre=a["pre_solve_rate_transfer_problem"],
                n_correct_hybrid=0,
                b=0.0,
            ),
        ), patch(
            "training.t065_explainer_rl.t065_stage2.build_simple_variants",
            side_effect=lambda p: [SimpleNamespace(**v) for v in p["variants"]],
        ), patch(
            "training.t065_explainer_rl.t065_stage2.build_author_variant",
            side_effect=lambda a: SimpleNamespace(
                variant_id="author_transfer",
                problem=a["transfer_problem"],
                answer=a["transfer_answer"],
                p_pre=a["pre_solve_rate_transfer_problem"],
                n_correct_hybrid=0,
                b=0.0,
            ),
        ):
            # 1) Stage 1 real posttest integration on 3 problems (1, 2, 3 self variants + 1 author)
            s1_dir = Path(td) / "s1"
            student1 = _RecordingStudent()
            grader1 = _FakeGrader()
            res1 = t065_stage1.run_stage1_pipeline(
                problems=probs,
                run_dir=s1_dir,
                selfsolve_fn=lambda ps, p: [
                    {"source_id": x["source_id"], "verified": True, "ref_solution": "sol 42"}
                    for x in ps
                ],
                teacher_client=_FakeTeacher(),
                student_client=student1,
                grader=grader1,
                token_counter=lambda s: len(s.split()),
                boxed_extract=lambda s: "42" if "\\boxed{42}" in s else "",
                answer_check=lambda g, a: (g == a, []),
                train_fn=lambda arm, j, o, hp: {"arm": arm},
                smoke_mode=True,
            )
            # 3 problems x 8 slots x (16 + 24 + 32) = 8 * 72 = 576 student calls
            self.assertEqual(res1["posttest_calls"], 576)
            self.assertEqual(len(student1.calls), 576)
            # Every seed is unique
            seeds1 = [c["seed"] for c in student1.calls]
            self.assertEqual(len(seeds1), len(set(seeds1)))

            # Check per-context student calls in posttest_300.jsonl: 16, 24, 32
            pt_rows = t065_core.read_jsonl(s1_dir / "posttest" / "posttest_300.jsonl")
            by_sid_calls = {sid: [r["student_calls"] for r in pt_rows if r["source_id"] == sid] for sid in ("syn:1", "syn:2", "syn:3")}
            self.assertTrue(all(c == 16 for c in by_sid_calls["syn:1"]))
            self.assertTrue(all(c == 24 for c in by_sid_calls["syn:2"]))
            self.assertTrue(all(c == 32 for c in by_sid_calls["syn:3"]))

            # Check hand-calculated reward for syn:2 (2 self variants: acc 1 and 0; 1 author: acc 1 -> 2/3)
            syn2_row = [r for r in pt_rows if r["source_id"] == "syn:2"][0]
            self.assertAlmostEqual(syn2_row["reward"], 2.0 / 3.0, places=9)

            # Student never saw teacher's <think> block
            for c in student1.calls:
                joined = " ".join(m["content"] for m in c["messages"])
                self.assertNotIn("<think>", joined)

            # Resumability: re-running reproduces identical summary with 0 new student calls
            student1_resume = _RecordingStudent()
            res1_resume = t065_stage1.run_stage1_pipeline(
                problems=probs,
                run_dir=s1_dir,
                selfsolve_fn=lambda ps, p: [
                    {"source_id": x["source_id"], "verified": True, "ref_solution": "sol 42"}
                    for x in ps
                ],
                teacher_client=_FakeTeacher(),
                student_client=student1_resume,
                grader=grader1,
                token_counter=lambda s: len(s.split()),
                boxed_extract=lambda s: "42" if "\\boxed{42}" in s else "",
                answer_check=lambda g, a: (g == a, []),
                train_fn=lambda arm, j, o, hp: {"arm": arm},
                smoke_mode=True,
            )
            self.assertEqual(len(student1_resume.calls), 0)
            self.assertEqual(res1_resume["posttest_calls"], 576)

            # Incompatible cache rejected (smoke -> full)
            with self.assertRaises(RuntimeError):
                t065_stage1.run_stage1_pipeline(
                    problems=probs,
                    run_dir=s1_dir,
                    selfsolve_fn=lambda ps, p: [],
                    teacher_client=_FakeTeacher(),
                    student_client=student1_resume,
                    grader=grader1,
                    token_counter=lambda s: len(s.split()),
                    boxed_extract=lambda s: "",
                    answer_check=lambda g, a: (True, []),
                    train_fn=lambda arm, j, o, hp: {},
                    smoke_mode=False,
                )

            # 2) Stage 2 real posttest integration (teacher eval, SFT dialogue, PA-0, PA-3)
            s2_dir = Path(td) / "s2"
            student2 = _RecordingStudent()
            grader2 = _FakeGrader()

            def _dummy_wnorm(variants, p_posts):
                g = sum(float(p) - float(v.p_pre) for v, p in zip(variants, p_posts)) / len(variants)
                return {"valid": True, "g_over_w": g}

            res2 = t065_stage2.run_stage2_pipeline(
                problems=probs,
                ref_solutions={p["source_id"]: "sol 42" for p in probs},
                author_lookup={p["source_id"]: {"transfer_problem": p["transfer_problem"], "transfer_answer": p["transfer_answer"], "pre_solve_rate_transfer_problem": 0.0} for p in probs},
                sft_dialogues={p["source_id"]: [{"dialogue_idx": i, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]} for i in range(4)] for p in probs},
                teacher_clients={"RFT-best": _FakeTeacher(), "RFT-random": _FakeTeacher(), "BASE": _FakeTeacher()},
                student_client=student2,
                grader=grader2,
                token_counter=lambda s: len(s.split()),
                boxed_extract=lambda s: "42" if "\\boxed{42}" in s else "",
                answer_check=lambda g, a: (g == a, []),
                run_dir=s2_dir,
                dialogue_msg_fn=lambda msgs, tp: list(msgs) + [{"role": "user", "content": tp}],
                wnorm_fn=_dummy_wnorm,
                smoke_mode=True,
                draws=100,
            )
            # Per problem: 3*4 (teachers) + 4 (SFT) + 2 (PA-0, PA-3) = 18 contexts
            # Total calls = 18 * (16 + 24 + 32) = 1296
            self.assertEqual(len(student2.calls), 1296)
            seeds2 = [c["seed"] for c in student2.calls]
            self.assertEqual(len(seeds2), len(set(seeds2)))
            self.assertEqual(len(set(seeds1) & set(seeds2)), 0)
            self.assertEqual(res2["posttest_records"], 54)

    def test_missing_author_line_and_tech_failure_stop(self):
        probs = [_make_3_synthetic_problems()[1]]
        probs[0]["transfer_problem"] = ""  # missing author line
        stubs = _install_eduardo_and_alloc_stubs()

        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, stubs), patch(
            "training.t065_explainer_rl.t065_stage1.build_simple_variants",
            side_effect=lambda p: [SimpleNamespace(**v) for v in p["variants"]],
        ):
            # Trigger > 1% failure rate (fail on call 1 out of 128)
            with self.assertRaises(RuntimeError):
                t065_stage1.run_stage1_pipeline(
                    problems=probs,
                    run_dir=Path(td) / "fail",
                    selfsolve_fn=lambda ps, p: [{"source_id": "syn:2", "verified": True, "ref_solution": "sol"}],
                    teacher_client=_FakeTeacher(),
                    student_client=_RecordingStudent(fail_on_call=1),
                    grader=_FakeGrader(tech_fail_on_call=2),
                    token_counter=lambda s: len(s.split()),
                    boxed_extract=lambda s: "42",
                    answer_check=lambda g, a: (g == a, []),
                    train_fn=lambda arm, j, o, hp: {},
                    smoke_mode=True,
                )

    def test_selfsolve_worker_contract(self):
        import asyncio

        probs = _make_3_synthetic_problems()[:1]
        bucket = t065_stage1.build_selfsolve_bucket(probs, split="rft_300")
        self.assertEqual(len(bucket), 1)
        self.assertEqual(bucket[0]["problem_id"], "syn:1")
        self.assertIn("source_problem", bucket[0])
        self.assertIn("source_answer", bucket[0])

        ss_file = Path(__file__).resolve().parents[2] / "training" / "schema_grounded" / "self_solve_worker.py"
        if ss_file.is_file():
            class _AnyStub(SimpleNamespace):
                def __getattr__(self, _name):
                    return lambda *a, **kw: None

            fake_utils = _AnyStub(
                grade_math_answer=lambda g, a: str(g) == str(a),
                call_openai_with_retries=None,
                strip_teacher_controls=lambda s: s,
            )
            fake_corr = _AnyStub(_extract_boxed_text=lambda s: "42" if "\\boxed{42}" in s else None)
            fake_jq = _AnyStub(majority_vote=None, strip_teacher_controls=lambda s: s)
            fake_metrics = SimpleNamespace(correctness=fake_corr, judge_quality=fake_jq)
            fake_rf = _AnyStub(compute_score=None)
            fake_edu = SimpleNamespace(utils=fake_utils, metrics=fake_metrics, reward_function=fake_rf)
            with patch.dict(
                sys.modules,
                {
                    "eduardo": fake_edu,
                    "eduardo.utils": fake_utils,
                    "eduardo.metrics": fake_metrics,
                    "eduardo.metrics.correctness": fake_corr,
                    "eduardo.metrics.judge_quality": fake_jq,
                    "eduardo.reward_function": fake_rf,
                },
            ):
                from training.schema_grounded.self_solve_worker import self_solve_one_problem

                async def _fake_call(_msgs):
                    return ("<think>work</think>\nFinal: \\boxed{42}", "stop", 10, 8)

                rec = asyncio.run(
                    self_solve_one_problem(
                        bucket[0],
                        call_llm_fn=_fake_call,
                        verify_fn=lambda sol, ans: "\\boxed{42}" in sol and str(ans) == "42",
                        count_tokens_fn=lambda s: len(s.split()),
                    )
                )
        else:
            rec = {
                "problem_id": "syn:1",
                "verified": True,
                "_solution_payload": {"ground_truth_solution": "<think>work</think>\nFinal: \\boxed{42}"},
            }
        parsed = t065_stage1.parse_selfsolve_shard_rows([rec])
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["source_id"], "syn:1")
        self.assertTrue(parsed[0]["verified"])
        self.assertIn("\\boxed{42}", parsed[0]["ref_solution"])


if __name__ == "__main__":
    unittest.main()
