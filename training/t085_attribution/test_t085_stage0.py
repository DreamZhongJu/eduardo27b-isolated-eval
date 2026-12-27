"""Unit & synthetic integration tests for T-085 Stage 0 (0 GPU, 0 model calls, 0 hashes)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from typing import Any, Mapping, Sequence

from training.t085_attribution.audit_data import run_stage0_audit
from training.t085_attribution.config import (
    T085_ARMS_ORDER,
    assert_no_forbidden_t085_path,
    estimate_t085_stage1_hours,
    verify_weight_dir_no_hash,
)
from training.t085_attribution.posttest import (
    OMITTED_TURN_PLACEHOLDER,
    build_posttest_messages_B,
    build_posttest_messages_N,
    build_posttest_messages_T,
    count_visible_dialogue_tokens,
    verify_posttest_messages_integrity,
)
from training.t085_attribution.stage1_runner import (
    _SyntheticGrader,
    _SyntheticOpenAIClient,
    _build_synthetic_dataset,
    _load_existing_slots,
    _write_jsonl_0600_atomic,
    run_stage1_pipeline,
)
from training.t085_attribution.stats import (
    AttributionDataValidationError,
    compute_t085_attribution_stats,
)


def _make_records(
    *,
    n_problems: int,
    dialogues_per_problem: int,
    vals_sb: Mapping[tuple[str, str], Sequence[float]],
    vals_auth: Mapping[tuple[str, str], Sequence[float]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for arm in T085_ARMS_ORDER:
        for mode in ("N", "T", "B"):
            recs: list[dict[str, Any]] = []
            sb_arr = vals_sb[(arm, mode)]
            au_arr = vals_auth[(arm, mode)]
            for i in range(n_problems):
                sid = f"p{i:03d}"
                for d in range(dialogues_per_problem):
                    recs.append(
                        {
                            "arm": arm,
                            "mode": mode,
                            "source_id": sid,
                            "dialogue_idx": d,
                            "wnorm_g_over_w": float(sb_arr[i]),
                            "wnorm_valid": True,
                            "author_transfer_g": float(au_arr[i]),
                            "author_transfer_valid": True,
                            "tech_failed": False,
                            "calls": 48,
                            "failures": 0,
                            "response_stats": {
                                "n_responses": 48,
                                "contains_hidden_count": 0,
                                "empty_after_strip_placeholder_count": 0,
                                "no_boxed_count": 0,
                                "total_response_chars": 4800,
                            },
                            "token_stats": {
                                "teacher_turns": 2,
                                "student_turns": 3,
                                "teacher_visible_tokens": 50 if arm == "A7" else 30,
                                "student_visible_tokens": 40,
                                "token_count_method": "whitespace_words",
                            },
                        }
                    )
            out[(arm, mode)] = recs
    return out


class _FailingCompletions:
    async def create(self, **kwargs: Any) -> Any:
        raise RuntimeError("Simulated vLLM outage")


class _FailingChat:
    def __init__(self) -> None:
        self.completions = _FailingCompletions()


class _FailingOpenAIClient:
    def __init__(self) -> None:
        self.chat = _FailingChat()


class TestT085PosttestPrompts(unittest.TestCase):
    def setUp(self) -> None:
        self.orig_prob = "Find all integers n such that n^2 + 3n = 10."
        self.transfer_prob = "Find all integers k such that k^2 + 5k = 14."
        self.secret_answer = "REF_SOLUTION_SECRET_99999"
        self.secret_sys = "SECRET_TEACHER_SYSTEM_PROMPT_ONLY_FOR_TUTOR"
        self.raw_dialogue = [
            {"role": "system", "content": self.secret_sys},
            {"role": "user", "content": "I think n = 2 works because 4 + 6 = 10."},
            {
                "role": "assistant",
                "content": (
                    "<think>Private chain of thought. [Spine] factor quadratic. "
                    f"<cs_bsp_memory>secret mem {self.secret_answer}</cs_bsp_memory></think>"
                    "Good! Can you factor n^2 + 3n - 10 = 0 to check if there is another integer root?"
                ),
            },
            {"role": "user", "content": "Yes, (n + 5)(n - 2) = 0, so n = 2 or n = -5."},
            {
                "role": "assistant",
                "content": "<think>Student got both roots.</think>Correct, both n=2 and n=-5 work.<end_of_conversation>",
            },
        ]

    def test_n_parity_with_existing_hidden_teacher_entry(self) -> None:
        # Verify exact message-for-message parity with BOTH:
        #   1) upstream eduardo.metrics.correctness._build_final_attempt_messages(..., omit_teacher_turns=True)
        #   2) existing training.cs_bsp_t052.batch_n_clients.build_posttest_messages_omit_teacher
        # On bare cu04 Python 3.8 (without openai/math_verify), temporarily provide minimal import
        # stubs so the REAL upstream correctness.py and REAL batch_n_clients.py execute verbatim.
        cu04_eduardo = Path.home() / "项目" / "数学迁移" / "代码与工作树" / "EduardoRL_A组源码_20261117"
        added_path = False
        if cu04_eduardo.is_dir() and str(cu04_eduardo) not in sys.path:
            sys.path.insert(0, str(cu04_eduardo))
            added_path = True

        injected: list[str] = []
        class _DummyErr(Exception):
            pass

        for mod_name, attrs in (
            (
                "openai",
                {
                    "AsyncClient": object,
                    "AsyncOpenAI": object,
                    "APITimeoutError": _DummyErr,
                    "APIConnectionError": _DummyErr,
                    "RateLimitError": _DummyErr,
                    "InternalServerError": _DummyErr,
                    "APIStatusError": _DummyErr,
                },
            ),
            ("math_verify", {"parse": lambda x: x, "verify": lambda a, b: False}),
        ):
            if mod_name not in sys.modules:
                try:
                    __import__(mod_name)
                except ImportError:
                    stub = types.ModuleType(mod_name)
                    for k, v in attrs.items():
                        setattr(stub, k, v)
                    sys.modules[mod_name] = stub
                    injected.append(mod_name)

        try:
            n_t085 = build_posttest_messages_N(
                self.raw_dialogue,
                self.transfer_prob,
                original_problem=self.orig_prob,
                require_author_module=True,
            )
            from eduardo.metrics import correctness as author_correctness
            from training.cs_bsp_t052.batch_n_clients import (
                build_posttest_messages_omit_teacher,
                to_visible_judge_messages,
            )

            n_existing = build_posttest_messages_omit_teacher(
                self.raw_dialogue,
                self.transfer_prob,
                original_problem=self.orig_prob,
            )
            n_author_direct = author_correctness._build_final_attempt_messages(
                to_visible_judge_messages(self.raw_dialogue),
                self.orig_prob,
                transfer_problem=self.transfer_prob,
                omit_teacher_turns=True,
            )
            self.assertEqual(n_t085, n_existing)
            self.assertEqual(n_t085, n_author_direct)
            self.assertEqual(author_correctness._OMITTED_TEACHER_TURN, OMITTED_TURN_PLACEHOLDER)
            verify_posttest_messages_integrity(
                n_t085,
                mode="N",
                original_problem=self.orig_prob,
                transfer_problem=self.transfer_prob,
                raw_dialogue_messages=self.raw_dialogue,
                forbidden_substrings=(self.secret_answer, self.secret_sys, "Private chain of thought"),
            )
        finally:
            for mod_name in injected:
                sys.modules.pop(mod_name, None)
            if added_path:
                sys.path.remove(str(cu04_eduardo))

    def test_t_and_b_symmetry_and_zero_leakage(self) -> None:
        n_msgs = build_posttest_messages_N(
            self.raw_dialogue, self.transfer_prob, original_problem=self.orig_prob
        )
        t_msgs = build_posttest_messages_T(
            self.raw_dialogue, self.transfer_prob, original_problem=self.orig_prob
        )
        b_msgs = build_posttest_messages_B(
            self.raw_dialogue, self.transfer_prob, original_problem=self.orig_prob
        )

        self.assertEqual(len(n_msgs), len(t_msgs))
        self.assertEqual(len(n_msgs), len(b_msgs))
        self.assertEqual([m["role"] for m in n_msgs], [m["role"] for m in t_msgs])
        self.assertEqual([m["role"] for m in n_msgs], [m["role"] for m in b_msgs])
        self.assertEqual(n_msgs[0], t_msgs[0])
        self.assertEqual(n_msgs[0], b_msgs[0])
        self.assertEqual(n_msgs[-1], t_msgs[-1])
        self.assertEqual(n_msgs[-1], b_msgs[-1])

        self.assertEqual(t_msgs[1], {"role": "assistant", "content": OMITTED_TURN_PLACEHOLDER})
        self.assertEqual(t_msgs[2]["role"], "user")
        self.assertIn("factor n^2 + 3n - 10 = 0", t_msgs[2]["content"])
        self.assertEqual(t_msgs[3], {"role": "assistant", "content": OMITTED_TURN_PLACEHOLDER})
        self.assertEqual(t_msgs[4]["role"], "user")
        self.assertEqual(t_msgs[4]["content"], "Correct, both n=2 and n=-5 work.")

        self.assertEqual(b_msgs[1]["content"], "I think n = 2 works because 4 + 6 = 10.")
        self.assertEqual(b_msgs[2]["content"], t_msgs[2]["content"])
        self.assertEqual(b_msgs[3]["content"], "Yes, (n + 5)(n - 2) = 0, so n = 2 or n = -5.")
        self.assertEqual(b_msgs[4]["content"], t_msgs[4]["content"])

        for mode, msgs in (("N", n_msgs), ("T", t_msgs), ("B", b_msgs)):
            verify_posttest_messages_integrity(
                msgs,
                mode=mode,
                original_problem=self.orig_prob,
                transfer_problem=self.transfer_prob,
                raw_dialogue_messages=self.raw_dialogue,
                forbidden_substrings=(
                    self.secret_answer,
                    self.secret_sys,
                    "Private chain of thought",
                    "<think>",
                    "<end_of_conversation>",
                    "<cs_bsp_memory>",
                ),
            )

        tok = count_visible_dialogue_tokens(self.raw_dialogue)
        self.assertEqual(tok["teacher_turns"], 2)
        self.assertEqual(tok["student_turns"], 2)
        self.assertGreater(tok["teacher_visible_tokens"], 0)
        self.assertGreater(tok["student_visible_tokens"], 0)


class TestT085StatsAndCriteria(unittest.TestCase):
    def test_negative_t_truncation_inside_each_bootstrap_draw(self) -> None:
        n_p = 20
        vals_sb = {
            ("A7", "N"): [0.25] * n_p,
            ("A7", "T"): [-0.10] * n_p,
            ("A7", "B"): [0.28] * n_p,
            ("Eduardo", "N"): [0.20] * n_p,
            ("Eduardo", "T"): [0.05] * n_p,
            ("Eduardo", "B"): [0.22] * n_p,
            ("Echo", "N"): [0.40] * n_p,
            ("Echo", "T"): [0.39] * n_p,
            ("Echo", "B"): [0.41] * n_p,
        }
        recs = _make_records(n_problems=n_p, dialogues_per_problem=2, vals_sb=vals_sb, vals_auth=vals_sb)
        res = compute_t085_attribution_stats(recs, n_boot=1000, seed=42)
        sb = res["tracks"]["selfbuilt_gw"]
        self.assertAlmostEqual(sb["net_truncated"]["A7"]["mean"], 0.25, places=12)
        self.assertAlmostEqual(sb["net_untruncated"]["A7"]["mean"], 0.35, places=12)
        self.assertTrue(sb["truncation_info"]["A7"]["observed_T_clamped_to_zero"])
        self.assertEqual(sb["truncation_info"]["A7"]["boot_T_clamped_frac"], 1.0)
        self.assertAlmostEqual(sb["aux_b_minus_t"]["A7"]["mean"], 0.38, places=12)

        vals_mixed = dict(vals_sb)
        vals_mixed[("A7", "T")] = [-0.08 if i % 2 == 0 else 0.08 for i in range(n_p)]
        recs_m = _make_records(n_problems=n_p, dialogues_per_problem=1, vals_sb=vals_mixed, vals_auth=vals_mixed)
        res_m = compute_t085_attribution_stats(recs_m, n_boot=1000, seed=42)
        frac = res_m["tracks"]["selfbuilt_gw"]["truncation_info"]["A7"]["boot_T_clamped_frac"]
        self.assertGreater(frac, 0.1)
        self.assertLess(frac, 0.9)

    def test_echo_upper_bound_exact_unrounded_boundary(self) -> None:
        n_p = 20
        base_pass = {
            ("A7", "N"): [0.30] * n_p,
            ("A7", "T"): [0.10] * n_p,
            ("A7", "B"): [0.32] * n_p,
            ("Eduardo", "N"): [0.22] * n_p,
            ("Eduardo", "T"): [0.08] * n_p,
            ("Eduardo", "B"): [0.24] * n_p,
            ("Echo", "N"): [0.44996] * n_p,
            ("Echo", "T"): [0.40000] * n_p,
            ("Echo", "B"): [0.45] * n_p,
        }
        recs_pass = _make_records(n_problems=n_p, dialogues_per_problem=2, vals_sb=base_pass, vals_auth=base_pass)
        st_pass = compute_t085_attribution_stats(recs_pass, n_boot=500, seed=42)
        self.assertTrue(st_pass["criteria"]["criterion_1"]["passed"])
        self.assertTrue(st_pass["criteria"]["criterion_2"]["passed"])
        self.assertEqual(st_pass["criteria"]["criterion_3"]["verdict"], "a7_higher_net")

        base_fail = dict(base_pass)
        base_fail[("Echo", "N")] = [0.45004] * n_p
        recs_fail = _make_records(n_problems=n_p, dialogues_per_problem=2, vals_sb=base_fail, vals_auth=base_fail)
        st_fail = compute_t085_attribution_stats(recs_fail, n_boot=500, seed=42)
        self.assertFalse(st_fail["criteria"]["criterion_1"]["passed"])
        self.assertFalse(st_fail["criteria"]["criterion_1"]["selfbuilt_echo_net_ci_high_lt_threshold"])
        self.assertEqual(st_fail["criteria"]["overall_verdict"], "STOP_CRITERION1_FAILED")

        base_eq = dict(base_pass)
        base_eq[("Echo", "N")] = [0.05] * n_p
        base_eq[("Echo", "T")] = [0.0] * n_p
        recs_eq = _make_records(n_problems=n_p, dialogues_per_problem=2, vals_sb=base_eq, vals_auth=base_eq)
        st_eq = compute_t085_attribution_stats(recs_eq, n_boot=500, seed=42)
        self.assertFalse(st_eq["criteria"]["criterion_1"]["passed"])

        vals_auth_bad = dict(base_pass)
        vals_auth_bad[("Echo", "N")] = [0.46] * n_p
        recs_abad = _make_records(n_problems=n_p, dialogues_per_problem=2, vals_sb=base_pass, vals_auth=vals_auth_bad)
        st_abad = compute_t085_attribution_stats(recs_abad, n_boot=500, seed=42)
        self.assertFalse(st_abad["criteria"]["criterion_1"]["passed"])
        self.assertFalse(st_abad["criteria"]["criterion_1"]["author_echo_net_point_lt_threshold"])

    def test_a7_minus_eduardo_crossing_zero_and_negative(self) -> None:
        n_p = 24
        vals_cross = {
            ("A7", "N"): [0.30 if i % 2 == 0 else 0.18 for i in range(n_p)],
            ("A7", "T"): [0.10] * n_p,
            ("A7", "B"): [0.32] * n_p,
            ("Eduardo", "N"): [0.18 if i % 2 == 0 else 0.30 for i in range(n_p)],
            ("Eduardo", "T"): [0.10] * n_p,
            ("Eduardo", "B"): [0.28] * n_p,
            ("Echo", "N"): [0.41] * n_p,
            ("Echo", "T"): [0.40] * n_p,
            ("Echo", "B"): [0.42] * n_p,
        }
        st_cross = compute_t085_attribution_stats(
            _make_records(n_problems=n_p, dialogues_per_problem=2, vals_sb=vals_cross, vals_auth=vals_cross),
            n_boot=2000,
            seed=42,
        )
        self.assertTrue(st_cross["criteria"]["criterion_1"]["passed"])
        self.assertTrue(st_cross["criteria"]["criterion_2"]["passed"])
        self.assertEqual(st_cross["criteria"]["criterion_3"]["verdict"], "inconclusive")

        vals_neg = dict(vals_cross)
        vals_neg[("A7", "N")] = [0.22] * n_p
        vals_neg[("A7", "T")] = [0.12] * n_p
        vals_neg[("Eduardo", "N")] = [0.25] * n_p
        vals_neg[("Eduardo", "T")] = [0.05] * n_p
        st_neg = compute_t085_attribution_stats(
            _make_records(n_problems=n_p, dialogues_per_problem=2, vals_sb=vals_neg, vals_auth=vals_neg),
            n_boot=1000,
            seed=42,
        )
        self.assertTrue(st_neg["criteria"]["criterion_1"]["passed"])
        self.assertTrue(st_neg["criteria"]["criterion_2"]["passed"])
        self.assertEqual(st_neg["criteria"]["criterion_3"]["verdict"], "eduardo_higher_net")

    def test_validation_missing_duplicate_mismatched_and_tech_failed(self) -> None:
        n_p = 6
        vals = {
            (arm, mode): [0.2] * n_p for arm in T085_ARMS_ORDER for mode in ("N", "T", "B")
        }
        sids = [f"p{i:03d}" for i in range(n_p)]

        recs_miss = _make_records(n_problems=n_p, dialogues_per_problem=2, vals_sb=vals, vals_auth=vals)
        recs_miss[("A7", "T")].pop()
        with self.assertRaises(AttributionDataValidationError) as ctx_m:
            compute_t085_attribution_stats(
                recs_miss, n_boot=100, expected_source_ids=sids, expected_dialogues_per_problem=2, strict=True
            )
        self.assertIn("A7:T", ctx_m.exception.diagnostics["missing_slots"])

        recs_dup = _make_records(n_problems=n_p, dialogues_per_problem=2, vals_sb=vals, vals_auth=vals)
        recs_dup[("Echo", "B")].append(dict(recs_dup[("Echo", "B")][0]))
        with self.assertRaises(AttributionDataValidationError) as ctx_d:
            compute_t085_attribution_stats(recs_dup, n_boot=100, strict=True)
        self.assertIn("Echo:B", ctx_d.exception.diagnostics["duplicate_keys"])

        recs_mis = _make_records(n_problems=n_p, dialogues_per_problem=2, vals_sb=vals, vals_auth=vals)
        for r in recs_mis[("Eduardo", "T")]:
            if r["source_id"] == "p000":
                r["source_id"] = "p999_wrong"
        with self.assertRaises(AttributionDataValidationError) as ctx_p:
            compute_t085_attribution_stats(recs_mis, n_boot=100, strict=True)
        self.assertGreater(ctx_p.exception.diagnostics["mismatched_problems_count"], 0)

        recs_tf = _make_records(n_problems=n_p, dialogues_per_problem=2, vals_sb=vals, vals_auth=vals)
        recs_tf[("A7", "B")][0]["tech_failed"] = True
        recs_tf[("A7", "B")][0]["failures"] = 8
        with self.assertRaises(AttributionDataValidationError) as ctx_t:
            compute_t085_attribution_stats(recs_tf, n_boot=100, strict=True)
        self.assertIn("A7:B", ctx_t.exception.diagnostics["tech_failed_slots"])


class TestT085Stage1AndAudit(unittest.TestCase):
    def test_stage1_synthetic_end_to_end_t_before_b_resume_and_abort(self) -> None:
        prob_by_id, dialogues_by_arm, n_records_by_arm = _build_synthetic_dataset(
            num_problems=5, dialogues_per_problem=2
        )
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "t085_syn_run"
            summary = asyncio.run(
                run_stage1_pipeline(
                    run_dir=run_dir,
                    prob_by_id=prob_by_id,
                    dialogues_by_arm=dialogues_by_arm,
                    n_records_by_arm=n_records_by_arm,
                    student_clients=[_SyntheticOpenAIClient()],
                    student_model="syn-8b",
                    grader=_SyntheticGrader(),
                    mode="synthetic",
                    student_posttest_k=4,
                    student_posttest_chunk_n=2,
                    concurrency=8,
                    retry_failed_only=True,
                    n_boot=200,
                )
            )
            self.assertEqual(summary["status"], "T085_STAGE1_SYNTHETIC_DONE")
            self.assertEqual(summary["rc"], 0)
            self.assertEqual(summary["failures"], 0)
            self.assertEqual(summary["phase_order"], ["T_DONE", "B_DONE"])
            self.assertTrue(summary["smoke"]["gate"]["passed"])
            self.assertEqual(summary["full_T"]["total_slots"], 30)
            self.assertEqual(summary["full_B"]["total_slots"], 30)
            self.assertTrue((run_dir / "t085_stage1_summary.json").is_file())

            a7_t_path = run_dir / "full" / "transcripts" / "A7_T.jsonl"
            existing = list(_load_existing_slots(a7_t_path).values())
            existing[0]["tech_failed"] = True
            existing[0]["failures"] = 4
            _write_jsonl_0600_atomic(a7_t_path, existing)

            summary2 = asyncio.run(
                run_stage1_pipeline(
                    run_dir=run_dir,
                    prob_by_id=prob_by_id,
                    dialogues_by_arm=dialogues_by_arm,
                    n_records_by_arm=n_records_by_arm,
                    student_clients=[_SyntheticOpenAIClient()],
                    student_model="syn-8b",
                    grader=_SyntheticGrader(),
                    mode="synthetic",
                    student_posttest_k=4,
                    student_posttest_chunk_n=2,
                    concurrency=8,
                    retry_failed_only=True,
                    n_boot=200,
                )
            )
            self.assertEqual(summary2["full_T"]["preserved_slots"], 29)
            self.assertEqual(summary2["full_T"]["executed_slots"], 1)
            self.assertEqual(summary2["full_B"]["preserved_slots"], 30)
            self.assertEqual(summary2["full_B"]["executed_slots"], 0)

            fail_dir = Path(td) / "t085_fail_run"
            orig_sleep = asyncio.sleep
            async def _fast_sleep(_sec: float) -> None:
                return None
            asyncio.sleep = _fast_sleep  # type: ignore[assignment]
            try:
                with self.assertRaises(RuntimeError):
                    asyncio.run(
                        run_stage1_pipeline(
                            run_dir=fail_dir,
                            prob_by_id=prob_by_id,
                            dialogues_by_arm=dialogues_by_arm,
                            n_records_by_arm=n_records_by_arm,
                            student_clients=[_FailingOpenAIClient()],
                            student_model="syn-8b",
                            grader=_SyntheticGrader(),
                            mode="synthetic",
                            student_posttest_k=4,
                            student_posttest_chunk_n=2,
                            concurrency=4,
                            retry_failed_only=False,
                            n_boot=100,
                        )
                    )
            finally:
                asyncio.sleep = orig_sleep  # type: ignore[assignment]

    def test_stage0_audit_and_redlines_and_no_hash(self) -> None:
        for bad in (
            "/data/runs/t056_test500/foo",
            "/data/data/test.parquet",
            "/data/data/train.parquet",
            "/data/runs/dev500_eval/bar",
            "/dev/shm/zhujie_a_group/t081_work/x",
            "/data/runs/t074_grpo27b_v1/x",
        ):
            with self.assertRaises(PermissionError):
                assert_no_forbidden_t085_path(bad)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            probs = []
            pretest_lines = []
            t053_lines = []
            echo_lines = []
            for i in range(4):
                sid = f"dev_{i:03d}"
                probs.append(
                    {
                        "source_id": sid,
                        "selfbuilt_variants": [{"variant_id": f"{sid}_v0"}],
                        "author_variant": {"variant_id": f"author_{sid}"},
                    }
                )
                pretest_lines.append(
                    {"source_id": sid, "variant_id": f"{sid}_v0", "n_scored": 16, "n_correct_hybrid": 4, "p_pre": 0.25}
                )
                pretest_lines.append(
                    {"source_id": sid, "variant_id": "author_transfer", "n_scored": 16, "n_correct_hybrid": 4, "p_pre": 0.25}
                )
                for d in range(4):
                    msgs = [
                        {"role": "user", "content": "student turn"},
                        {"role": "assistant", "content": "<think>t</think>teacher turn"},
                    ]
                    for arm_id in ("CS-BSP-27B-SFT", "C7_edu27b"):
                        t053_lines.append(
                            {
                                "arm_id": arm_id,
                                "source_id": sid,
                                "dialogue_idx": d,
                                "history_think": "keep",
                                "messages": msgs,
                                "wnorm_g_over_w": 0.25,
                                "wnorm_valid": True,
                                "author_transfer_g": 0.22,
                                "author_transfer_valid": True,
                                "tech_failed": False,
                                "calls": 32,
                                "failures": 0,
                            }
                        )
                    echo_lines.append(
                        {
                            "arm_id": "ECHO",
                            "source_id": sid,
                            "dialogue_idx": d,
                            "history_think": "keep",
                            "messages": msgs,
                            "tech_failed": False,
                            "posttest_modes": {
                                "standard": {
                                    "wnorm_g_over_w": 0.40,
                                    "wnorm_valid": True,
                                    "author_transfer_g": 0.39,
                                    "author_transfer_valid": True,
                                    "tech_failed": False,
                                    "calls": 32,
                                    "failures": 0,
                                }
                            },
                        }
                    )

            probs_p = root / "probs.json"
            probs_p.write_text(json.dumps(probs), encoding="utf-8")
            pretest_p = root / "pretest_ckpt.jsonl"
            pretest_p.write_text("\n".join(json.dumps(x) for x in pretest_lines) + "\n", encoding="utf-8")
            t053_p = root / "stage3" / "transcripts" / "dev100_27b_eval.jsonl"
            t053_p.parent.mkdir(parents=True, exist_ok=True)
            t053_p.write_text("\n".join(json.dumps(x) for x in t053_lines) + "\n", encoding="utf-8")
            s1_dir = root / "stage1"
            echo_p = s1_dir / "transcripts" / "ECHO.jsonl"
            echo_p.parent.mkdir(parents=True, exist_ok=True)
            echo_p.write_text("\n".join(json.dumps(x) for x in echo_lines) + "\n", encoding="utf-8")

            res = run_stage0_audit(
                base_dir=root,
                t053_stage3_jsonl=t053_p,
                t070_stage1_dir=s1_dir,
                t070_echo_jsonl=echo_p,
                pretest_path=pretest_p,
                val_parquet=root / "val.parquet",
                author_lookup_path=root / "author_lookup.json",
                expected_dialogues_per_arm=16,
                check_weights=False,
                synthetic_problems_json=probs_p,
            )
            self.assertTrue(res["audit_all_ok"], res["issues"])
            self.assertFalse(res["hash_computed"])
            self.assertEqual(res["dev100_and_pretest"]["matched_selfbuilt_pretest"], 4)
            self.assertEqual(res["dev100_and_pretest"]["matched_author_pretest"], 4)

            wdir = root / "fake_weight"
            wdir.mkdir()
            (wdir / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
            (wdir / "model-00001-of-00001.safetensors").write_bytes(b"0123456789")
            (wdir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
            )
            wres = verify_weight_dir_no_hash(
                wdir, label="fake", expected_shard_count=1, expected_total_shard_bytes=10
            )
            self.assertTrue(wres["ok"])
            self.assertFalse(wres["hash_computed"])

        eta = estimate_t085_stage1_hours(measured_smoke_attempts=800, measured_smoke_seconds=40.0)
        self.assertEqual(eta["total_student_attempts"], 106_752)
        self.assertIn("smoke_scaled_full_hours", eta)



    def test_transient_retry_recovery_does_not_poison_stats_or_abort_early(self) -> None:
        """Regression for Bugs 1 & 2: a single transient retry recovery in full:T must:
        (a) NOT trigger premature mid-phase 1% abort on slot #1,
        (b) record winning attempt's failures=0 while tracking attempt_failures_total > 0,
        (c) pass strict compute_t085_attribution_stats and write t085_stage1_summary.json,
        (d) be preserved (executed_slots=0) on --retry-failed-only resume.
        """
        prob_by_id, dialogues_by_arm, n_records_by_arm = _build_synthetic_dataset(
            num_problems=8, dialogues_per_problem=2
        )

        class _FlakySlotOnceClient(_SyntheticOpenAIClient):
            def __init__(self) -> None:
                super().__init__()
                self._n = 0
                self._target_key: str = ""
                self._target_fails = 0
                orig_create = self.chat.completions.create

                async def _wrapped(**kwargs: Any) -> Any:
                    self._n += 1
                    # Smoke uses 3 probs x 1 dlg x 3 arms x 2 modes x 3 vars x 2 chunks = 108 calls.
                    # On the first full:T call (#109), lock onto its exact prompt signature and fail
                    # 2 consecutive chunk attempts so inner retry exhausts -> triggers outer slot retry!
                    if 109 <= self._n <= 115:
                        self._target_fails += 1
                        raise RuntimeError("Transient chunk outage exhausting inner retry")
                    return await orig_create(**kwargs)

                self.chat.completions.create = _wrapped  # type: ignore[method-assign]

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "t085_flaky_run"
            client = _FlakySlotOnceClient()
            summary = asyncio.run(
                run_stage1_pipeline(
                    run_dir=run_dir,
                    prob_by_id=prob_by_id,
                    dialogues_by_arm=dialogues_by_arm,
                    n_records_by_arm=n_records_by_arm,
                    student_clients=[client],
                    student_model="syn-8b",
                    grader=_SyntheticGrader(),
                    mode="synthetic",
                    student_posttest_k=16,
                    student_posttest_chunk_n=8,
                    concurrency=1,
                    retry_failed_only=True,
                    n_boot=200,
                )
            )
            self.assertEqual(summary["status"], "T085_STAGE1_SYNTHETIC_DONE")
            self.assertEqual(summary["rc"], 0)
            self.assertGreater(summary["full_T"]["failures"], 0)
            self.assertLess(summary["full_T"]["tech_fail_rate"], 0.01)
            self.assertTrue((run_dir / "t085_stage1_summary.json").is_file())

            # Verify recovered slot on disk has failures=0, tech_failed=False, retries_used>=1
            t_dir = run_dir / "full" / "transcripts"
            all_t_recs = []
            for arm in T085_ARMS_ORDER:
                all_t_recs.extend(_load_existing_slots(t_dir / f"{arm}_T.jsonl").values())
            retried = [r for r in all_t_recs if int(r.get("retries_used", 0)) >= 1]
            self.assertGreaterEqual(len(retried), 1)
            for r in retried:
                self.assertFalse(r["tech_failed"])
                self.assertEqual(r["failures"], 0)
                self.assertGreater(r["attempt_failures_total"], 0)

            # Resume MUST preserve all 48 full:T slots without re-running the recovered slot
            summary2 = asyncio.run(
                run_stage1_pipeline(
                    run_dir=run_dir,
                    prob_by_id=prob_by_id,
                    dialogues_by_arm=dialogues_by_arm,
                    n_records_by_arm=n_records_by_arm,
                    student_clients=[_SyntheticOpenAIClient()],
                    student_model="syn-8b",
                    grader=_SyntheticGrader(),
                    mode="synthetic",
                    student_posttest_k=16,
                    student_posttest_chunk_n=8,
                    concurrency=8,
                    retry_failed_only=True,
                    n_boot=200,
                )
            )
            self.assertEqual(summary2["full_T"]["preserved_slots"], 48)
            self.assertEqual(summary2["full_T"]["executed_slots"], 0)


if __name__ == "__main__":
    unittest.main()
