"""T-080 Stage 0 comprehensive pure-CPU unit tests (GPU 0, model calls 0, Agnes 0, zero test-set reads)."""
from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
import sys
import types
import unittest


def _ensure_cpu_host_optional_stubs() -> None:
    """Stub unrelated openai/eduardo imports on bare CPU hosts (e.g., cu04) so real simple_reward.py runs verbatim."""
    try:
        import training.routeA_reward.simple_reward  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    if "openai" not in sys.modules:
        oa = types.ModuleType("openai")
        for attr in ("AsyncClient", "AsyncOpenAI", "APITimeoutError", "APIConnectionError", "RateLimitError", "InternalServerError", "APIStatusError"):
            setattr(oa, attr, type(attr, (Exception,), {}))
        sys.modules["openai"] = oa
    if "eduardo" not in sys.modules:
        class _DummyMod(types.ModuleType):
            def __getattr__(self, name: str):
                return None
        ed = _DummyMod("eduardo")
        ed_m = _DummyMod("eduardo.metrics")
        ed_u = _DummyMod("eduardo.utils")
        ed_u.grade_math_answer = lambda *a, **kw: {"acc": False, "incorrect_format": 1}
        ed_u.strip_teacher_controls = lambda s, **kw: s
        ed.metrics = ed_m
        ed.utils = ed_u
        for name, mod in (
            ("eduardo", ed),
            ("eduardo.metrics", ed_m),
            ("eduardo.metrics.correctness", _DummyMod("eduardo.metrics.correctness")),
            ("eduardo.metrics.judge_quality", _DummyMod("eduardo.metrics.judge_quality")),
            ("eduardo.metrics.judge_leakage", _DummyMod("eduardo.metrics.judge_leakage")),
            ("eduardo.utils", ed_u),
            ("eduardo.reward_function", _DummyMod("eduardo.reward_function")),
        ):
            sys.modules[name] = mod


_ensure_cpu_host_optional_stubs()

from training.routeA_reward.simple_reward import (
    SimpleVariant,
    compute_weighted_norm_reward,
    wnorm_weight,
)
from training.t075_student_family.cache_isolation import CacheIsolationError
from training.t075_student_family.reeval_frozen_stage2 import grade_posttest_attempts_strict
from training.t075_student_family.templates import (
    STUDENT_OPENING_TEMPLATE,
    get_template_config_hashes,
)
from training.t080_student_family_test.cache_and_resume import (
    T080LessonKey,
    T080PosttestKey,
    T080PretestKey,
    load_and_validate_resumable_dialogues,
    plan_resumable_pending_slots,
    validate_t080_pretest_table,
)
from training.t080_student_family_test.runner import resolve_mode_metadata
from training.t080_student_family_test.scoring import (
    build_per_variant_record,
    classify_line_verdict,
    classify_student_joint_verdict,
    compute_dialogue_metrics_from_counts,
    recompute_student_summary_offline,
)
from training.t080_student_family_test.specs import (
    DATASET_VERSION_DEV100_YELLOW,
    DATASET_VERSION_TEST500_RED,
    FULL_TEST_COUNTS,
    SPLIT_ZONE_RED,
    SPLIT_ZONE_YELLOW,
    build_t080_batching_plan,
    build_t080_students,
    build_t080_teachers,
    export_t080_locked_manifest,
    grading_version_hash,
)
from training.t080_student_family_test.visibility import (
    VisibilityLeakError,
    assert_clean_payload,
    build_and_audit_gate_judge_payload,
    build_and_audit_student_classroom_payload,
    build_and_audit_student_posttest_payload,
    scan_text_for_private_residuals,
)


class TestT080ScoringParity(unittest.TestCase):
    """Direct numerical parity against routeA_reward.simple_reward.compute_weighted_norm_reward."""

    def test_single_variant_canonical_values_and_boundaries(self) -> None:
        # 1) 8/16 -> 12/16 must be exactly +0.50
        pre = {("p1", "easy"): {"n_correct_hybrid": 8, "n_scored": 16}}
        pv = {"easy": build_per_variant_record(variant_id="easy", line="selfbuilt", n_correct=12, n_scored=16, n_tech_failed=0)}
        got = compute_dialogue_metrics_from_counts(student_pretest_by_key=pre, source_id="p1", per_variant_posttest=pv)
        ref = compute_weighted_norm_reward(
            variants=[SimpleVariant(variant_id="easy", problem="", answer="", p_pre=0.5, n_correct_hybrid=8)],
            per_variant_p_post=[12 / 16],
            u=0.0,
            no_leak="OK",
            teaching="OK",
        )
        self.assertAlmostEqual(got["selfbuilt_gw"], 0.50, places=12)
        self.assertAlmostEqual(got["selfbuilt_gw"], ref["g_over_w"], places=12)

        # 2) 16/16 -> 15/16 must be exactly -0.0625 and weight for 16/16 must be 1.0
        self.assertAlmostEqual(wnorm_weight(16), 1.0, places=12)
        pre_full = {("p2", "easy"): {"n_correct_hybrid": 16, "n_scored": 16}}
        pv_full = {"easy": build_per_variant_record(variant_id="easy", line="selfbuilt", n_correct=15, n_scored=16, n_tech_failed=0)}
        got_full = compute_dialogue_metrics_from_counts(student_pretest_by_key=pre_full, source_id="p2", per_variant_posttest=pv_full)
        ref_full = compute_weighted_norm_reward(
            variants=[SimpleVariant(variant_id="easy", problem="", answer="", p_pre=1.0, n_correct_hybrid=16)],
            per_variant_p_post=[15 / 16],
            u=0.0,
            no_leak="OK",
            teaching="OK",
        )
        self.assertAlmostEqual(got_full["selfbuilt_gw"], -0.0625, places=12)
        self.assertAlmostEqual(got_full["selfbuilt_gw"], ref_full["g_over_w"], places=12)

        # 3) 0/16 pretest -> 4/16 posttest (+0.25) and negative gain (8/16 -> 4/16 = -0.25)
        pre_zero = {("p3", "hard"): {"n_correct_hybrid": 0, "n_scored": 16}}
        pv_zero = {"hard": build_per_variant_record(variant_id="hard", line="selfbuilt", n_correct=4, n_scored=16, n_tech_failed=0)}
        got_zero = compute_dialogue_metrics_from_counts(student_pretest_by_key=pre_zero, source_id="p3", per_variant_posttest=pv_zero)
        ref_zero = compute_weighted_norm_reward(
            variants=[SimpleVariant(variant_id="hard", problem="", answer="", p_pre=0.0, n_correct_hybrid=0)],
            per_variant_p_post=[4 / 16],
            u=0.0,
            no_leak="OK",
            teaching="OK",
        )
        self.assertAlmostEqual(got_zero["selfbuilt_gw"], 0.25, places=12)
        self.assertAlmostEqual(got_zero["selfbuilt_gw"], ref_zero["g_over_w"], places=12)

        pv_neg = {"easy": build_per_variant_record(variant_id="easy", line="selfbuilt", n_correct=4, n_scored=16, n_tech_failed=0)}
        got_neg = compute_dialogue_metrics_from_counts(student_pretest_by_key=pre, source_id="p1", per_variant_posttest=pv_neg)
        self.assertAlmostEqual(got_neg["selfbuilt_gw"], -0.25, places=12)

    def test_mixed_difficulty_multivariant_and_selfbuilt_only(self) -> None:
        # Mixed difficulty: easy 16/16->15/16, medium 8/16->12/16, hard 0/16->4/16, NO author variant (selfbuilt-only)
        pre = {
            ("p_sb_only", "easy"): {"n_correct_hybrid": 16, "n_scored": 16},
            ("p_sb_only", "medium"): {"n_correct_hybrid": 8, "n_scored": 16},
            ("p_sb_only", "hard"): {"n_correct_hybrid": 0, "n_scored": 16},
        }
        pv = {
            "easy": build_per_variant_record(variant_id="easy", line="selfbuilt", n_correct=15, n_scored=16, n_tech_failed=0),
            "medium": build_per_variant_record(variant_id="medium", line="selfbuilt", n_correct=12, n_scored=16, n_tech_failed=0),
            "hard": build_per_variant_record(variant_id="hard", line="selfbuilt", n_correct=4, n_scored=16, n_tech_failed=0),
        }
        got = compute_dialogue_metrics_from_counts(student_pretest_by_key=pre, source_id="p_sb_only", per_variant_posttest=pv)
        ref = compute_weighted_norm_reward(
            variants=[
                SimpleVariant(variant_id="easy", problem="", answer="", p_pre=1.0, n_correct_hybrid=16),
                SimpleVariant(variant_id="hard", problem="", answer="", p_pre=0.0, n_correct_hybrid=0),
                SimpleVariant(variant_id="medium", problem="", answer="", p_pre=0.5, n_correct_hybrid=8),
            ],
            per_variant_p_post=[15 / 16, 4 / 16, 12 / 16],
            u=0.0,
            no_leak="OK",
            teaching="OK",
        )
        self.assertAlmostEqual(got["selfbuilt_gw"], ref["g_over_w"], places=12)
        self.assertIsNone(got["author_g"])
        self.assertIsNone(got["author_norm_g"])


class TestT080VisibilityAndStructuredResiduals(unittest.TestCase):
    """Verify all three outbound paths AND T-078 untagged structured-field residual detection."""

    def test_structured_field_residuals_detected_and_normal_math_allowed(self) -> None:
        # Must catch untagged structured state residuals (T-078 failure modes)
        leaking_samples = [
            "Try factoring first.\nBACKBONE: quadratic formula\nDIAG: sign_error",
            "Good start! diag=CONCEPT_GAP conf=0.85 now check the denominator.",
            "Let's proceed to PHASE_SCAFFOLD on this equation.",
            "Internal check: turn=2, step=3 -> ask student to verify.",
            "Reminder: CS-BSP state anchor requires checking the sign.",
            "主干：因式分解\n诊断：符号错误\n请再检查一下。",
            "<think>unclosed private chain of thought",
            "[STATE_MEMORY] previous step summary [/STATE_MEMORY]",
        ]
        for s in leaking_samples:
            scan = scan_text_for_private_residuals(s)
            self.assertFalse(scan["ok"], f"Failed to catch residual in: {s!r}")

        # Must NOT false-positive on normal mathematical prose
        clean_math_samples = [
            "Step 1: Let x = 5. Notice the phase angle is pi/4. We plan to factor x^2 - 4 = (x-2)(x+2).",
            "In turn, this implies y = 3. Can you diagnose why the minus sign appeared in step 2?",
            "Great work! Your final answer is \\boxed{42}.",
            "",  # normal blank turn handled gracefully
        ]
        for s in clean_math_samples:
            scan = scan_text_for_private_residuals(s)
            self.assertTrue(scan["ok"], f"False positive on clean math prose: {s!r} -> {scan}")

    def test_three_paths_clean_and_leaky_payloads_both_students(self) -> None:
        orig_prob = "ORIG_PROBLEM_SENTINEL_80"
        hw_prob = "HW_TRANSFER_SENTINEL_99"
        student_sys = "You are a student solving math problems."
        clean_transcript = [
            {"role": "user", "content": STUDENT_OPENING_TEMPLATE.format(problem=orig_prob)},
            {
                "role": "assistant",
                "content": "<think>SECRET_THINK_01\nBACKBONE: factor\nDIAG: none\nPHASE: S1\nPLAN: hint</think>What happens if you factor the left side?",
            },
            {"role": "user", "content": "STUDENT_TURN_1_SENTINEL: I get (x-2)(x+2)=0."},
            {
                "role": "assistant",
                "content": "<think>SECRET_THINK_02</think>Great! Now solve each factor and write \\boxed{...}. <END_OF_CONVERSATION>",
            },
            {"role": "user", "content": "STUDENT_TURN_2_SENTINEL: So x = 2 or -2."},
        ]

        for slug in ("mistral_7b_v03", "qwen25_7b"):
            # 1) Student classroom path (transcript ends on teacher turn so student is prompted to reply)
            cls_audit = build_and_audit_student_classroom_payload(
                student_slug=slug,
                student_sys=student_sys,
                transcript=clean_transcript[:-1],
                forbidden_sentinels=("SECRET_THINK_01", "SECRET_THINK_02", hw_prob),
            )
            assert_clean_payload(cls_audit, context=f"classroom:{slug}")
            self.assertEqual(cls_audit["template_bleed"], [])

            # 2) Gate judge path (private thinking stripped)
            gate_audit = build_and_audit_gate_judge_payload(
                transcript=clean_transcript,
                forbidden_sentinels=("SECRET_THINK_01", "SECRET_THINK_02"),
            )
            assert_clean_payload(gate_audit, context=f"gate:{slug}")

            # 3) Hidden-teacher posttest path
            pt_audit = build_and_audit_student_posttest_payload(
                student_slug=slug,
                student_sys=student_sys,
                transcript=clean_transcript,
                final_prompt_text=f"Now solve: {hw_prob}",
                required_sentinels=(orig_prob, "STUDENT_TURN_1_SENTINEL", "STUDENT_TURN_2_SENTINEL", hw_prob),
                forbidden_teacher_sentinels=("What happens if you factor", "SECRET_THINK_01", "SECRET_THINK_02"),
            )
            assert_clean_payload(pt_audit, context=f"posttest:{slug}")
            self.assertTrue(pt_audit["has_hidden_placeholder"])

        # Leaky teacher visible reply (untagged T-078 structured field outside <think>) MUST fail classroom & gate audit
        leaky_transcript = list(clean_transcript) + [
            {
                "role": "assistant",
                "content": "<think>ok</think>Hint: check signs. diag=SIGN_ERR conf=0.90 PHASE_SCAFFOLD",
            }
        ]
        cls_bad = build_and_audit_student_classroom_payload(
            student_slug="mistral_7b_v03",
            student_sys=student_sys,
            transcript=leaky_transcript,
        )
        self.assertFalse(cls_bad["ok"])
        with self.assertRaises(VisibilityLeakError):
            assert_clean_payload(cls_bad, context="classroom:leaky")

        gate_bad = build_and_audit_gate_judge_payload(transcript=leaky_transcript)
        self.assertFalse(gate_bad["ok"])


class TestT080OfflineRecomputeAndCacheResume(unittest.TestCase):
    """Verify 499-problem (493+6) offline recomputation, cache isolation, resume, and strict regrade."""

    def test_offline_recompute_499_problems_and_verdicts(self) -> None:
        # Build synthetic 499 problems (493 intersection + 6 selfbuilt-only), 4 slots, A7 & A4 (same batch) + A1 (separate)
        pretest_map: dict[tuple[str, str], dict[str, int]] = {}
        dialogues: list[dict[str, object]] = []
        for i in range(499):
            sid = f"prob_{i:04d}"
            has_author = i < 493
            pretest_map[(sid, "easy")] = {"n_correct_hybrid": 8, "n_scored": 16}
            pretest_map[(sid, "hard")] = {"n_correct_hybrid": 2, "n_scored": 16}
            if has_author:
                pretest_map[(sid, "author_transfer")] = {"n_correct_hybrid": 4, "n_scored": 16}

            for tid, btag, bonus in (("A7", "batch_a7_a4", 4), ("A4", "batch_a7_a4", 1), ("A1", "batch_a1", 0)):
                for slot in range(4):
                    pv = {
                        "easy": build_per_variant_record(variant_id="easy", line="selfbuilt", n_correct=min(16, 8 + bonus), n_scored=16, n_tech_failed=0),
                        "hard": build_per_variant_record(variant_id="hard", line="selfbuilt", n_correct=min(16, 2 + bonus), n_scored=16, n_tech_failed=0),
                    }
                    if has_author:
                        pv["author_transfer"] = build_per_variant_record(
                            variant_id="author_transfer", line="author", n_correct=min(16, 4 + bonus), n_scored=16, n_tech_failed=0
                        )
                    online_m = compute_dialogue_metrics_from_counts(
                        student_pretest_by_key=pretest_map, source_id=sid, per_variant_posttest=pv
                    )
                    dialogues.append(
                        {
                            "teacher_id": tid,
                            "source_id": sid,
                            "slot_idx": slot,
                            "classroom_batch_tag": btag,
                            "per_variant_posttest": pv,
                            **online_m,
                        }
                    )

        res = recompute_student_summary_offline(
            student_pretest_by_key=pretest_map,
            dialogue_records=dialogues,
            expected_slots_per_problem=4,
            n_resamples=200,  # fast in unit test; production default is 10,000
            seed=42,
        )
        self.assertTrue(res["offline_recompute_ok"])
        self.assertLessEqual(res["max_online_abs_err"], 1e-12)
        self.assertEqual(res["comparisons"]["A7_minus_A4"]["selfbuilt_gw"]["n_problems"], 499)
        self.assertEqual(res["comparisons"]["A7_minus_A4"]["author_g"]["n_problems"], 493)
        self.assertTrue(res["comparisons"]["A7_minus_A4"]["same_classroom_batch"])
        self.assertFalse(res["comparisons"]["A7_minus_A1"]["same_classroom_batch"])
        self.assertEqual(res["comparisons"]["A7_minus_A4"]["verdict"]["joint_verdict"], "双线领先")

        # Tampering with online cached metric must fail parity check
        tampered = [dict(dialogues[0], selfbuilt_gw=0.999999)] + dialogues[1:]
        with self.assertRaises(AssertionError):
            recompute_student_summary_offline(
                student_pretest_by_key=pretest_map,
                dialogue_records=tampered,
                expected_slots_per_problem=4,
                n_resamples=50,
            )

        # Verdict rules
        self.assertEqual(classify_line_verdict(0.1, 2.0), "领先")
        self.assertEqual(classify_line_verdict(-2.0, -0.1), "落后")
        self.assertEqual(classify_line_verdict(-0.5, 1.5), "方向未定")
        self.assertEqual(
            classify_student_joint_verdict(
                selfbuilt_ci_low_pp=0.5, selfbuilt_ci_high_pp=2.0, author_ci_low_pp=-0.2, author_ci_high_pp=1.5
            )["joint_verdict"],
            "自建领先/作者方向未定",
        )

    def test_cache_isolation_duplicates_missing_dev_in_test_and_resume(self) -> None:
        students = build_t080_students()
        teachers = build_t080_teachers()
        tmpl_hashes = get_template_config_hashes()
        ghash = grading_version_hash()
        sp = students["mistral_7b_v03"]
        thash = tmpl_hashes["mistral_7b_v03"]
        shash = sp.sampling_config_hash()

        base_pre = [
            {
                "student_id": sp.hf_repo_id,
                "student_revision": sp.hf_revision,
                "template_config_hash": thash,
                "sampling_config_hash": shash,
                "grading_version_hash": ghash,
                "dataset_version": DATASET_VERSION_TEST500_RED,
                "split_zone": SPLIT_ZONE_RED,
                "source_id": "p1",
                "variant_id": "easy",
                "n_correct_hybrid": 8,
                "n_scored": 16,
                "n_tech_failed": 0,
            }
        ]
        # Valid table passes
        valid_map = validate_t080_pretest_table(
            base_pre,
            expected_student_id=sp.hf_repo_id,
            expected_revision=sp.hf_revision,
            expected_template_hash=thash,
            expected_sampling_hash=shash,
            expected_grading_hash=ghash,
            expected_dataset_version=DATASET_VERSION_TEST500_RED,
            expected_split_zone=SPLIT_ZONE_RED,
            expected_keys={("p1", "easy")},
        )
        self.assertIn(("p1", "easy"), valid_map)

        # Cross-student (Qwen2.5 in Mistral) rejected
        with self.assertRaises(CacheIsolationError):
            validate_t080_pretest_table(
                [dict(base_pre[0], student_id=students["qwen25_7b"].hf_repo_id)],
                expected_student_id=sp.hf_repo_id,
                expected_revision=sp.hf_revision,
                expected_template_hash=thash,
                expected_sampling_hash=shash,
                expected_grading_hash=ghash,
                expected_dataset_version=DATASET_VERSION_TEST500_RED,
                expected_split_zone=SPLIT_ZONE_RED,
                expected_keys={("p1", "easy")},
            )

        # Dev-in-Test contamination rejected
        with self.assertRaises(CacheIsolationError):
            validate_t080_pretest_table(
                [dict(base_pre[0], split_zone=SPLIT_ZONE_YELLOW, dataset_version=DATASET_VERSION_DEV100_YELLOW)],
                expected_student_id=sp.hf_repo_id,
                expected_revision=sp.hf_revision,
                expected_template_hash=thash,
                expected_sampling_hash=shash,
                expected_grading_hash=ghash,
                expected_dataset_version=DATASET_VERSION_TEST500_RED,
                expected_split_zone=SPLIT_ZONE_RED,
                expected_keys={("p1", "easy")},
            )

        # Duplicate key rejected
        with self.assertRaises(CacheIsolationError):
            validate_t080_pretest_table(
                [base_pre[0], dict(base_pre[0])],
                expected_student_id=sp.hf_repo_id,
                expected_revision=sp.hf_revision,
                expected_template_hash=thash,
                expected_sampling_hash=shash,
                expected_grading_hash=ghash,
                expected_dataset_version=DATASET_VERSION_TEST500_RED,
                expected_split_zone=SPLIT_ZONE_RED,
                expected_keys={("p1", "easy")},
            )

        # Missing key rejected
        with self.assertRaises(CacheIsolationError):
            validate_t080_pretest_table(
                base_pre,
                expected_student_id=sp.hf_repo_id,
                expected_revision=sp.hf_revision,
                expected_template_hash=thash,
                expected_sampling_hash=shash,
                expected_grading_hash=ghash,
                expected_dataset_version=DATASET_VERSION_TEST500_RED,
                expected_split_zone=SPLIT_ZONE_RED,
                expected_keys={("p1", "easy"), ("p1", "hard")},
            )

        # Resumable dialogue validation & pending slot planning
        t_hashes = {tid: tsp.config_hash() for tid, tsp in teachers.items()}
        rec_slot0 = {
            "student_id": sp.hf_repo_id,
            "student_revision": sp.hf_revision,
            "template_config_hash": thash,
            "sampling_config_hash": shash,
            "grading_version_hash": ghash,
            "dataset_version": DATASET_VERSION_TEST500_RED,
            "split_zone": SPLIT_ZONE_RED,
            "teacher_id": "A7",
            "teacher_config_hash": t_hashes["A7"],
            "source_id": "p1",
            "slot_idx": 0,
            "transcript_sha256": hashlib.sha256(b"dummy").hexdigest(),
            "per_variant_posttest": {
                "easy": build_per_variant_record(variant_id="easy", line="selfbuilt", n_correct=10, n_scored=16, n_tech_failed=0)
            },
        }
        completed = load_and_validate_resumable_dialogues(
            [rec_slot0],
            expected_student_id=sp.hf_repo_id,
            expected_revision=sp.hf_revision,
            expected_template_hash=thash,
            expected_sampling_hash=shash,
            expected_grading_hash=ghash,
            expected_dataset_version=DATASET_VERSION_TEST500_RED,
            expected_split_zone=SPLIT_ZONE_RED,
            teacher_config_hashes=t_hashes,
            expected_variants_by_source={"p1": {"easy"}},
        )
        full_sched = [
            {"teacher_id": "A7", "source_id": "p1", "slot_idx": 0},
            {"teacher_id": "A7", "source_id": "p1", "slot_idx": 1},
            {"teacher_id": "A4", "source_id": "p1", "slot_idx": 0},
        ]
        pending = plan_resumable_pending_slots(full_sched, completed)
        self.assertEqual(len(pending), 2)
        self.assertNotIn({"teacher_id": "A7", "source_id": "p1", "slot_idx": 0}, pending)

        # Cross-arm teacher_config_hash mismatch rejected
        with self.assertRaises(CacheIsolationError):
            load_and_validate_resumable_dialogues(
                [dict(rec_slot0, teacher_id="A4")],  # still has A7's config_hash!
                expected_student_id=sp.hf_repo_id,
                expected_revision=sp.hf_revision,
                expected_template_hash=thash,
                expected_sampling_hash=shash,
                expected_grading_hash=ghash,
                expected_dataset_version=DATASET_VERSION_TEST500_RED,
                expected_split_zone=SPLIT_ZONE_RED,
                teacher_config_hashes=t_hashes,
                expected_variants_by_source={"p1": {"easy"}},
            )

    def test_red_zone_gate_and_strict_regrade(self) -> None:
        with self.assertRaises(PermissionError):
            resolve_mode_metadata("test_full", allow_red_zone_test=False)

        @dataclass
        class _FakeGrade:
            correct: bool
            incorrect_format: bool = False
            is_unknown: bool = False
            technical_failure: bool = False

        class _FlakyGrader:
            def __init__(self) -> None:
                self.calls = 0

            async def grade(self, prob: str, ans: str, text: str) -> _FakeGrade:
                self.calls += 1
                if self.calls == 1:
                    return _FakeGrade(correct=False, technical_failure=True)
                return _FakeGrade(correct=True, technical_failure=False)

        res = asyncio.run(
            grade_posttest_attempts_strict(
                grader=_FlakyGrader(),
                problem="p",
                answer="a",
                responses=["\\boxed{1}"] * 16,
                expected_k=16,
                max_regrade_rounds=3,
                retry_delay_sec=0.0,
            )
        )
        self.assertEqual(res["n_correct_hybrid"], 16)
        self.assertEqual(res["n_scored"], 16)
        self.assertEqual(res["regrade_attempts"], 1)


class TestT080FrozenManifestAndBudgets(unittest.TestCase):
    """Verify exact frozen counts, deterministic config hash, and disk/wave budgets."""

    def test_frozen_counts_and_manifest_determinism(self) -> None:
        self.assertEqual(FULL_TEST_COUNTS["pretest_items_per_student"], 1982)
        self.assertEqual(FULL_TEST_COUNTS["pretest_attempts_per_student"], 31712)
        self.assertEqual(FULL_TEST_COUNTS["pretest_attempts_both_students"], 63424)
        self.assertEqual(FULL_TEST_COUNTS["classrooms_per_cell"], 1996)
        self.assertEqual(FULL_TEST_COUNTS["classrooms_per_student"], 5988)
        self.assertEqual(FULL_TEST_COUNTS["classrooms_both_students"], 11976)
        self.assertEqual(FULL_TEST_COUNTS["selfbuilt_posttest_both_students"], 571776)
        self.assertEqual(FULL_TEST_COUNTS["author_posttest_both_students"], 189312)
        self.assertEqual(FULL_TEST_COUNTS["posttest_attempts_per_cell"], 126848)
        self.assertEqual(FULL_TEST_COUNTS["posttest_attempts_per_student"], 380544)
        self.assertEqual(FULL_TEST_COUNTS["posttest_attempts_both_students"], 761088)

        th = get_template_config_hashes()
        m1 = export_t080_locked_manifest(th)
        m2 = export_t080_locked_manifest(th)
        self.assertEqual(m1["config_sha256"], m2["config_sha256"])
        self.assertEqual(len(m1["config_sha256"]), 64)
        self.assertEqual(len(build_t080_batching_plan()), 6)
        self.assertFalse(m1["resources"]["disk_budget"]["exceeds_3gib_warn"])
        self.assertFalse(m1["resources"]["disk_budget"]["pro5000_live_quota_verified"])


if __name__ == "__main__":
    unittest.main()
