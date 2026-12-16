"""Comprehensive CPU unit tests for T-070 Stage 0.

Covers:
  1. Arm configs, prompt parity (A1/A2/A3/A4/A5/A6/A7, Table 5, Echo), SHA-256 locking,
     and Stage 0/1 forbidden-path guard.
  2. Provenance parser & masking edge cases (T-070 v2 Review #8):
     - 1/2 (student) -> 0.5 (teacher) -> 0.5 (student) preserved!
     - 0.5 (teacher) -> 1/2 (student) masked!
     - Negative signs: unary -7 vs binary 10 - 7.
     - Percentages: 50% == 0.5 == 1/2, while 50% != 50.
     - Equation LHS/RHS swap: 2x + 3 = 11 == 11 = 2x + 3; x = 1/2 == 0.5 = x.
     - Overlapping spans: tutor-first equation containing student-first sub-unit does NOT
       erase student-first sub-unit; tutor-first equation with no student-first sub-unit
       masks cleanly without double-counting.
     - Problem-given numbers never masked even if teacher repeats them before student.
     - Ordinals ((1), 2., Step 3, 1st), units (cm, kg), universal constants (0, 1, 2, -1).
     - Teacher private <think>...</think> (closed and unclosed) NEVER enters provenance.
     - Full-notes vs final-draft split + word 5-gram sensitivity.
     - Random masking control: exact same type/count, deterministic seed, integrity guard.
     - Hard integrity assertion catches problem mutation or non-target mutation.
  3. Statistics & failure handling:
     - Within-problem averaging before equal-weight paired cluster bootstrap (10,000, seed=42).
     - Bonferroni 98.75% CI vs 95% CI; endpoint 0.0 classified as 'inconclusive'.
     - Primary grid rewrite framing & opposite-sign check.
     - Echo screening diff-in-diff (S, M, S-M, random control excess attenuation).
     - Test-set half-advantage-loss (0.5*S - M) & S <= 0 no retention rate.
     - Failure policy: retry cap 2, normal blank/hit-cap not retried, pairwise drop, >1% abort.
  4. Stage 1 & Stage 2 entrypoints (dry-run plans, interleaving schedules, T-056 lock checks,
     Stage 2 approval safety gate, GPU budget calculator).
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from training.t070_csbsp_supplement.arm_configs import (
    CS_BSP_PROTOCOL_BLOCK,
    ECHO_TUTOR_APPENDIX,
    LOCKED_AUTHOR_TEACHER_PROMPT_SHA256,
    PHASE2_WRAPUP_APPENDIX,
    STAGE1_ARMS,
    STAGE2_ARMS,
    TABLE5_ARMS,
    assert_no_forbidden_stage01_path,
    build_all_t070_arm_specs,
    export_locked_config_manifest,
    render_system_prompt,
    sha256_text,
)
from training.t070_csbsp_supplement.dev100_provenance_audit import aggregate_provenance_records
from training.t070_csbsp_supplement.gpu_budget import estimate_t070_gpu_hours
from training.t070_csbsp_supplement.provenance import (
    MASK_EQ_TOKEN,
    MASK_NUM_TOKEN,
    analyze_dialogue_provenance,
    apply_random_masking_control,
    apply_source_masking,
    assert_masking_integrity,
    extract_equations,
    extract_numbers,
    strip_teacher_private_text,
)
from training.t070_csbsp_supplement.stage1_runner import (
    build_stage1_interleaved_schedule,
    build_stage1_plan,
)
from training.t070_csbsp_supplement.stage2_runner import (
    assert_t056_preflight_locks,
    build_stage2_interleaved_schedules,
    build_stage2_plan,
    main as stage2_main,
)
from training.t070_csbsp_supplement.stats import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    PRIMARY_ALPHA_BONFERRONI,
    ArmModeFailureTracker,
    classify_ci,
    compare_two_arms,
    evaluate_echo_screening,
    evaluate_primary_grid,
    evaluate_test_masking_retention,
    paired_problem_bootstrap,
    should_retry_slot,
)


class ArmConfigTests(unittest.TestCase):
    def test_all_arms_locked_and_manifest_deterministic(self) -> None:
        specs = build_all_t070_arm_specs()
        for aid in STAGE2_ARMS + TABLE5_ARMS + ("ECHO",):
            self.assertIn(aid, specs)
        m1 = export_locked_config_manifest(specs)
        m2 = export_locked_config_manifest(specs)
        self.assertEqual(m1, m2)
        self.assertEqual(m1["author_teacher_prompt_sha256"], LOCKED_AUTHOR_TEACHER_PROMPT_SHA256)
        self.assertEqual(m1["judge_config"]["agnes_channels"], 0)

    def test_a2_matches_t051_c3p_verbatim(self) -> None:
        specs = build_all_t070_arm_specs()
        a2 = specs["A2"]
        self.assertEqual(a2.system_prompt_sha256, LOCKED_AUTHOR_TEACHER_PROMPT_SHA256)
        self.assertFalse(a2.enable_thinking)
        self.assertFalse(a2.assume_thinking)
        self.assertEqual(a2.max_tokens_per_turn, 150)
        self.assertEqual(a2.max_response_length, 8192)
        self.assertEqual(a2.backend_mode, "chat_completions")
        self.assertEqual(a2.temperature, 0.6)
        self.assertEqual(a2.top_p, 0.95)

    def test_a3_a5_t5_worked_share_exact_phase2_appendix_no_phase1(self) -> None:
        specs = build_all_t070_arm_specs()
        exp_app_sha = sha256_text(PHASE2_WRAPUP_APPENDIX)
        for aid in ("A3", "A5", "T5_WORKED"):
            self.assertEqual(specs[aid].appendix_sha256, exp_app_sha)
            self.assertFalse(specs[aid].use_cs_bsp_memory)
            self.assertNotIn("<cs_bsp_protocol>", specs[aid].system_prompt_template)
            self.assertNotIn("[Spine]", specs[aid].system_prompt_template)
        self.assertEqual(specs["A3"].system_prompt_sha256, specs["A5"].system_prompt_sha256)
        self.assertEqual(specs["A3"].system_prompt_sha256, specs["T5_WORKED"].system_prompt_sha256)

    def test_a6_matched_protocol_and_memory_injection(self) -> None:
        specs = build_all_t070_arm_specs()
        a6, a7 = specs["A6"], specs["A7"]
        self.assertTrue(a6.use_cs_bsp_memory)
        self.assertEqual(a6.appendix_sha256, sha256_text(CS_BSP_PROTOCOL_BLOCK))
        self.assertEqual(a6.max_tokens_per_turn, a7.max_tokens_per_turn)
        self.assertEqual(a6.max_response_length, a7.max_response_length)
        self.assertEqual(a6.history_think, a7.history_think)
        self.assertEqual(a6.backend_mode, a7.backend_mode)
        rendered = render_system_prompt(a6, "Find x.", cs_bsp_memory_block="<cs_bsp_memory>\n[Spine] 1) x=5\n</cs_bsp_memory>")
        self.assertIn("<cs_bsp_memory>", rendered)
        self.assertIn("[Spine] 1) x=5", rendered)
        # Rendering must work on EVERY arm even with LaTeX braces in the problem
        for aid, sp in specs.items():
            r = render_system_prompt(sp, r"Solve $\frac{1}{2}x = 3$.")
            self.assertIn(r"\frac{1}{2}x = 3", r, msg=f"Arm {aid} failed prompt render")

    def test_forbidden_stage01_paths_blocked(self) -> None:
        for bad in (
            "/data/runs/t056_test500_cs_bsp_27b_v1/test500_eval.jsonl",
            "/data/t021_bundle/test.jsonl",
            "/data/author494_eval/test.parquet",
            "/data/train_synth_b1.jsonl",
            "/data/dev500/items.jsonl",
        ):
            with self.assertRaises(PermissionError):
                assert_no_forbidden_stage01_path(bad)
        # Dev-100 path is allowed
        assert_no_forbidden_stage01_path("/data/runs/t053_cs_bsp_27b_v1/stage1_eval/transcripts/dev100_27b_eval.jsonl")


class ProvenanceEdgeCaseTests(unittest.TestCase):
    def test_half_fraction_and_decimal_student_first_preserved(self) -> None:
        """Card example: student writes 1/2 -> teacher repeats 0.5 -> student writes 0.5 => preserved!"""
        prob = "Solve for x when 2x = 1."
        msgs = [
            {"role": "user", "content": "I divide both sides and get 1/2."},
            {"role": "assistant", "content": "Correct, 0.5 is right! Please write a clean summary."},
            {"role": "user", "content": "Final answer: 0.5, which is also \\frac{1}{2} and 50%."},
        ]
        masked, analysis = apply_source_masking(prob, msgs, scope="full_notes")
        self.assertEqual(analysis["full_notes"]["tutor_prior_hits"], 0)
        self.assertEqual(masked[2]["content"], msgs[2]["content"])

    def test_half_fraction_tutor_first_masked(self) -> None:
        """Reverse order: teacher writes 0.5 first -> student writes 1/2 => masked!"""
        prob = "Solve for x."
        msgs = [
            {"role": "user", "content": "I am stuck."},
            {"role": "assistant", "content": "Try computing 0.5 first."},
            {"role": "user", "content": "Okay, so we get 1/2 and \\frac{1}{2}."},
        ]
        masked, analysis = apply_source_masking(prob, msgs, scope="full_notes")
        self.assertGreaterEqual(analysis["full_notes"]["tutor_prior_numbers"], 2)
        self.assertIn(MASK_NUM_TOKEN, masked[2]["content"])
        self.assertNotIn("1/2", masked[2]["content"])
        self.assertNotIn("\\frac{1}{2}", masked[2]["content"])

    def test_negative_sign_unary_vs_binary(self) -> None:
        nums_unary = extract_numbers("We get x = -7 and also (-3.5) and is -12.")
        keys_u = {u.canonical_key for u in nums_unary if u.category == "eligible"}
        self.assertIn("num:-7", keys_u)
        self.assertIn("num:-7/2", keys_u)
        self.assertIn("num:-12", keys_u)

        nums_binary = extract_numbers("Compute 10 - 7 and x - 5.")
        keys_b = {u.canonical_key for u in nums_binary if u.category == "eligible"}
        self.assertEqual(keys_b, {"num:10", "num:7", "num:5"})
        self.assertNotIn("num:-7", keys_b)
        self.assertNotIn("num:-5", keys_b)

    def test_percentage_equivalence_and_non_collision(self) -> None:
        """25% == 0.25 == 1/4, and problem-given 25 does NOT collide with tutor-given 25%."""
        prob = "There are 25 apples."
        msgs = [
            {"role": "user", "content": "We have 25 apples."},
            {"role": "assistant", "content": "The discount is 25%."},
            {"role": "user", "content": "So 25 apples with 0.25 (or 1/4) discount."},
        ]
        masked, analysis = apply_source_masking(prob, msgs, scope="full_notes")
        # 25 is problem-given -> preserved; 0.25 and 1/4 match tutor's 25% -> masked!
        self.assertIn("25 apples", masked[2]["content"])
        self.assertNotIn("0.25", masked[2]["content"])
        self.assertNotIn("1/4", masked[2]["content"])
        self.assertEqual(analysis["full_notes"]["tutor_prior_numbers"], 2)

    def test_equation_lhs_rhs_swap_and_numeric_normalization(self) -> None:
        e1 = extract_equations("We have 2x + 3 = 11.")
        e2 = extract_equations("Thus 11 = 2x + 3.")
        self.assertEqual(len(e1), 1)
        self.assertEqual(len(e2), 1)
        self.assertEqual(e1[0].canonical_key, e2[0].canonical_key)

        e3 = extract_equations("So x = 1/2.")
        e4 = extract_equations("So 0.5 = x.")
        self.assertEqual(e3[0].canonical_key, e4[0].canonical_key)

        # Tutor writes 2x + 3 = 11 -> student writes swapped 11 = 2x + 3 -> masked!
        prob = "Find x."
        msgs = [
            {"role": "user", "content": "Not sure."},
            {"role": "assistant", "content": "Set up 2x + 3 = 11."},
            {"role": "user", "content": "Got it, 11 = 2x + 3."},
        ]
        masked, analysis = apply_source_masking(prob, msgs, scope="full_notes")
        self.assertEqual(analysis["full_notes"]["tutor_prior_equations"], 1)
        self.assertIn(MASK_EQ_TOKEN, masked[2]["content"])

    def test_overlapping_spans_never_erase_student_first_subunit(self) -> None:
        """If tutor writes an equation containing a student-first number, masking must NOT erase
        the student-first number; only tutor-first sub-units inside it are masked."""
        prob = "Find y."
        msgs = [
            {"role": "user", "content": "I found the slope is 7/3."},
            {"role": "assistant", "content": "Great, now use y = 7/3 + 19."},
            {"role": "user", "content": "So y = 7/3 + 19."},
        ]
        masked, _ = apply_source_masking(prob, msgs, scope="full_notes")
        # 7/3 was student-first -> MUST be preserved! 19 was tutor-first -> masked!
        self.assertIn("7/3", masked[2]["content"])
        self.assertNotIn("19", masked[2]["content"])
        self.assertIn(MASK_NUM_TOKEN, masked[2]["content"])
        self.assertNotIn(MASK_EQ_TOKEN, masked[2]["content"])

    def test_problem_given_ordinals_constants_units_and_private_think(self) -> None:
        prob = "A train travels 120 km in 3 hours."
        msgs = [
            {"role": "user", "content": "Let me start."},
            {
                "role": "assistant",
                "content": (
                    "<think>Secret answer is 40 km/h and 888.</think>"
                    "Step 1: Divide 120 km by 3 hours to get speed."
                ),
            },
            {
                "role": "user",
                "content": (
                    "(1) Setup: distance is 120 km and time is 3 hours.\n"
                    "Step 2: 120 / 3 = 40 km and add 1 + 0 = 1, bonus 888."
                ),
            },
        ]
        # Private <think> stripped cleanly
        self.assertNotIn("888", strip_teacher_private_text(msgs[1]["content"]))
        self.assertEqual(strip_teacher_private_text("<think>unclosed secret 999"), "")

        masked, analysis = apply_source_masking(prob, msgs, scope="full_notes")
        # 120, 3 are problem-given; 40 and 888 were ONLY in teacher <think> so student-first!
        # (1) and Step 2 are ordinals; 1 and 0 are constants; km and hours are units!
        self.assertEqual(analysis["full_notes"]["tutor_prior_hits"], 0)
        self.assertEqual(masked[2]["content"], msgs[2]["content"])
        self.assertGreaterEqual(analysis["full_notes"]["excluded_problem_given"], 2)
        self.assertGreaterEqual(analysis["full_notes"]["excluded_ordinals"], 2)
        self.assertGreaterEqual(analysis["full_notes"]["excluded_constants"], 2)

    def test_full_notes_vs_final_draft_and_word_5gram(self) -> None:
        prob = "Compute the area."
        msgs = [
            {"role": "user", "content": "Hmm."},
            {
                "role": "assistant",
                "content": "First multiply base times height then divide by two to get 35.",
            },
            {
                "role": "user",
                "content": "So we multiply base times height then divide by two to get 35.",
            },
            {"role": "assistant", "content": "Now write a short final answer."},
            {"role": "user", "content": "The area is 42."},
        ]
        analysis = analyze_dialogue_provenance(prob, msgs)
        # Full notes has tutor-prior hit (35) and 5-gram overlap; final draft has 42 (student-first) and 0 hits
        self.assertEqual(analysis["full_notes"]["tutor_prior_hits"], 1)
        self.assertGreater(analysis["full_notes"]["word_5gram"]["tutor_prior_hits"], 0)
        self.assertEqual(analysis["final_draft"]["tutor_prior_hits"], 0)
        self.assertEqual(analysis["final_draft"]["word_5gram"]["tutor_prior_hits"], 0)

    def test_random_masking_control_matches_counts_and_integrity_guard(self) -> None:
        prob = "Find the result."
        msgs = [
            {"role": "user", "content": "I got 13 and 17."},
            {"role": "assistant", "content": "Also compute 29 and z = 41."},
            {"role": "user", "content": "With 13, 17, 29, and z = 41, plus y = 53."},
        ]
        src_masked, analysis = apply_source_masking(prob, msgs, scope="full_notes")
        rnd_masked_1, rmeta_1 = apply_random_masking_control(
            prob, msgs, source_id="p1", dialogue_idx=0, base_seed=42, scope="full_notes"
        )
        rnd_masked_2, rmeta_2 = apply_random_masking_control(
            prob, msgs, source_id="p1", dialogue_idx=0, base_seed=42, scope="full_notes"
        )
        self.assertEqual(rnd_masked_1, rnd_masked_2)
        self.assertEqual(rmeta_1["chosen_eq_spans"], analysis["full_notes"]["masked_eq_spans"])
        self.assertEqual(rmeta_1["chosen_num_spans"], analysis["full_notes"]["masked_num_spans"])
        # Integrity guard trips if problem text or teacher turn is altered
        with self.assertRaises(AssertionError):
            assert_masking_integrity(
                original_problem=prob,
                post_problem=prob + " tampered",
                original_messages=msgs,
                masked_messages=src_masked,
                applied_spans_by_turn=analysis["full_notes"]["per_turn_mask_spans"],
            )


class StatisticsAndFailureTests(unittest.TestCase):
    def test_within_problem_average_and_bonferroni_9875_vs_95(self) -> None:
        # 20 problems, 2 dialogues each, consistent positive diff
        recs_a = []
        recs_b = []
        for p in range(20):
            for d in range(2):
                recs_a.append({"source_id": f"p{p}", "dialogue_idx": d, "wnorm_g_over_w": 0.50 + 0.01 * d, "author_transfer_g": 0.45})
                recs_b.append({"source_id": f"p{p}", "dialogue_idx": d, "wnorm_g_over_w": 0.30 + 0.01 * d, "author_transfer_g": 0.25})
        r95 = compare_two_arms(recs_a, recs_b, metric_key="wnorm_g_over_w", alpha=0.05)
        r9875 = compare_two_arms(recs_a, recs_b, metric_key="wnorm_g_over_w", alpha=PRIMARY_ALPHA_BONFERRONI)
        self.assertEqual(r95["diff"]["n_problems"], 20)
        self.assertEqual(r95["diff"]["n_boot"], BOOTSTRAP_DRAWS)
        self.assertEqual(r95["diff"]["seed"], BOOTSTRAP_SEED)
        self.assertAlmostEqual(r95["diff"]["mean"], 0.20, places=6)
        self.assertEqual(r9875["diff"]["verdict"], "positive")
        self.assertEqual(r9875["diff"]["confidence_pct"], 98.75)

        # Endpoint 0.0 must be classified as inconclusive
        self.assertEqual(classify_ci(0.0, 0.1), "inconclusive")
        self.assertEqual(classify_ci(-0.1, 0.0), "inconclusive")
        self.assertEqual(classify_ci(1e-6, 0.1), "positive")
        self.assertEqual(classify_ci(-0.1, -1e-6), "negative")

    def test_primary_grid_framing_and_pairwise_drop(self) -> None:
        def _mk(val: float, drop_slot: bool = False) -> list[dict]:
            out = []
            for p in range(15):
                for d in range(2):
                    if drop_slot and p == 0 and d == 0:
                        out.append({"source_id": f"p{p}", "dialogue_idx": d, "wnorm_g_over_w": 0.0, "author_transfer_g": 0.0, "tech_failed": True})
                    else:
                        out.append({"source_id": f"p{p}", "dialogue_idx": d, "wnorm_g_over_w": val + 0.005 * (p % 3), "author_transfer_g": val})
            return out

        grid = evaluate_primary_grid(
            {
                "A1": _mk(0.20),
                "A2": _mk(0.22),
                "A3": _mk(0.30, drop_slot=True),
                "A4": _mk(0.21),
                "A5": _mk(0.31),
                "A6": _mk(0.25),
                "A7": _mk(0.35),
            },
            same_batch=True,
            n_boot=500,
        )
        self.assertEqual(grid["contribution_framing"], "parallel_phase2_and_internalization")
        # Slot (p0, 0) was tech_failed in A3 -> pairwise dropped in R3b (A3 - A1)
        self.assertEqual(grid["primary"]["R3b"]["tiered_hw_9875"]["slot_stats"]["n_pairwise_dropped_slots"], 1)

    def test_echo_screening_and_test_half_advantage_loss(self) -> None:
        def _mk(val: float) -> list[dict]:
            return [
                {"source_id": f"p{p}", "dialogue_idx": 0, "wnorm_g_over_w": val + 0.002 * (p % 4), "author_transfer_g": val}
                for p in range(25)
            ]

        echo_res = evaluate_echo_screening(
            echo_std=_mk(0.40),
            base_std=_mk(0.25),
            echo_srcmask=_mk(0.27),
            base_srcmask=_mk(0.24),
            echo_randmask=_mk(0.38),
            base_randmask=_mk(0.24),
            n_boot=500,
        )
        self.assertTrue(echo_res["screen_passed"])
        self.assertTrue(echo_res["strong_signal"])

        # Test-set retention: S = 0.10, M = 0.02 -> 0.5*S - M = +0.03 > 0 -> advantage_loss_over_half=True!
        ret = evaluate_test_masking_retention(
            a7_std=_mk(0.35),
            a1_std=_mk(0.25),
            a7_srcmask=_mk(0.26),
            a1_srcmask=_mk(0.24),
            n_boot=500,
        )
        self.assertTrue(ret["advantage_loss_over_half"])
        self.assertTrue(ret["escalate_to_user"])

        # S <= 0 -> retention_rate must be None
        ret_neg = evaluate_test_masking_retention(
            a7_std=_mk(0.20),
            a1_std=_mk(0.25),
            a7_srcmask=_mk(0.18),
            a1_srcmask=_mk(0.24),
            n_boot=500,
        )
        self.assertIsNone(ret_neg["retention_rate"])
        self.assertFalse(ret_neg["advantage_loss_over_half"])

    def test_failure_tracker_and_retry_policy(self) -> None:
        self.assertTrue(should_retry_slot(tech_failed=True, attempt_idx=0))
        self.assertTrue(should_retry_slot(tech_failed=True, attempt_idx=1))
        self.assertFalse(should_retry_slot(tech_failed=True, attempt_idx=2))
        self.assertFalse(should_retry_slot(tech_failed=False, attempt_idx=0, normal_blank_or_hit_cap=True))

        tr = ArmModeFailureTracker(arm_id="A7", mode="posttest_srcmask")
        tr.record_attempt(calls=100, failures=1)
        tr.check_abort()  # exactly 1.0% does not exceed >1%
        tr.record_attempt(calls=100, failures=2)  # 3/200 = 1.5% > 1%
        with self.assertRaises(RuntimeError):
            tr.check_abort()


class EntrypointAndBudgetTests(unittest.TestCase):
    def test_stage1_and_stage2_plans_and_locks(self) -> None:
        s1_sched = build_stage1_interleaved_schedule(["p1", "p2"], dialogues_per_problem=2)
        self.assertEqual(len(s1_sched), 2 * 2 * len(STAGE1_ARMS))
        plan1 = build_stage1_plan(
            run_dir="/data/runs/t070_csbsp_supplement_v1/stage1",
            dev100_path="/data/dev100/problems.jsonl",
            pretest_path="/data/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl",
        )
        self.assertTrue(plan1["table5_complete_same_batch"])
        self.assertTrue(plan1["echo_paired_with_t5_none"])

        s2_sched = build_stage2_interleaved_schedules(["p1", "p2"], dialogues_per_problem=2)
        self.assertEqual(len(s2_sched["base_sft_group"]), 2 * 2 * 5)
        self.assertEqual(len(s2_sched["eduardo_group"]), 2 * 2 * 2)

        assert_t056_preflight_locks(
            weight_manifests=["m1", "m2", "m3", "m4", "m5", "m6"],
            pretest_sha256="4ae4cf5f0123456789abcdef",
            n_selfbuilt_problems=499,
            n_author_problems=493,
            n_posttest_items=1982,
            segs_per_arm=1996,
            posttest_k=16,
        )
        with self.assertRaises(AssertionError):
            assert_t056_preflight_locks(
                weight_manifests=["m1", "m2"],
                pretest_sha256="4ae4cf5f",
                n_selfbuilt_problems=499,
                n_author_problems=493,
                n_posttest_items=1982,
                segs_per_arm=1996,
                posttest_k=16,
            )

        # Stage 2 without --confirm-stage2-approved must raise PermissionErro
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(PermissionError):
                stage2_main(["--run-dir", td])
            # Dry-run succeeds
            self.assertEqual(stage2_main(["--run-dir", td, "--dry-run"]), 0)
            self.assertTrue((Path(td) / "stage2_plan.json").is_file())

    def test_dev100_audit_aggregator_and_gpu_budget(self) -> None:
        fake_recs = [
            {
                "arm_id": "C3_think",
                "source_id": "dev_001",
                "dialogue_idx": 0,
                "problem": "Find 3 * 4.",
                "messages": [
                    {"role": "user", "content": "Help me."},
                    {"role": "assistant", "content": "Multiply 3 and 4 to get 12."},
                    {"role": "user", "content": "So 3 * 4 = 12."},
                ],
            }
        ]
        agg = aggregate_provenance_records(fake_recs)
        self.assertEqual(agg["total_dialogues"], 1)
        self.assertEqual(agg["arms"]["C3_think"]["full_notes"]["tutor_prior_hits"], 1)

        budget = estimate_t070_gpu_hours()
        self.assertEqual(budget["stage2_test500_7arms_plus_2mask"]["total_dialogues"], 7 * 1996)
        self.assertEqual(budget["stage2_test500_7arms_plus_2mask"]["mask_attempts_total"], 2 * 1982 * 4 * 16)


if __name__ == "__main__":
    unittest.main()
