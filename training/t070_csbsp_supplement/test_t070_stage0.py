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

from training.cs_bsp_t051.prompts_and_protocol import T051_SPEC_BY_ID
from training.headroom_test.prompts import CONDITION_BY_ID
from training.t070_csbsp_supplement.arm_configs import (
    CLOSING_WRAPPER_PREFIX,
    CLOSING_WRAPPER_SUFFIX,
    CS_BSP_PROTOCOL_BLOCK,
    ECHO_TUTOR_APPENDIX,
    LOCKED_AUTHOR_TEACHER_PROMPT_SHA256,
    PHASE2_REQUEST_BODY,
    PHASE2_WRAPUP_APPENDIX,
    STAGE1_ARMS,
    STAGE2_ARMS,
    T5_METHOD_CARD_APPENDIX,
    T5_METHOD_CARD_REQUEST_BODY,
    T5_SUMMARY_APPENDIX,
    T5_SUMMARY_REQUEST_BODY,
    TABLE5_ARMS,
    assert_locked_manifest_unchanged,
    assert_no_forbidden_stage01_path,
    build_all_t070_arm_specs,
    export_locked_config_manifest,
    render_system_prompt,
    sha256_canonical_json,
    sha256_text,
)
from training.t070_csbsp_supplement.dev100_provenance_audit import aggregate_provenance_records
from training.t070_csbsp_supplement.gpu_budget import estimate_t070_gpu_hours
from training.t070_csbsp_supplement.live_rollout import verify_t053_stage3_posttest_parity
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
    STAGE1_BOTH_MASK_ARMS,
    STAGE1_STD_ONLY_ARMS,
    STAGE1_T053_REUSE_SRCMASK_ARMS,
    build_stage1_interleaved_schedule,
    build_stage1_plan,
)
from training.t070_csbsp_supplement.rq3b_stage1_supplement import compute_rq3b_supplement
from training.t070_csbsp_supplement.stage2_runner import (
    assert_t056_preflight_locks,
    build_stage2_interleaved_schedules,
    build_stage2_plan,
    load_completed_slots_jsonl,
    main as stage2_main,
)
from training.t070_csbsp_supplement.stats import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    PRIMARY_ALPHA_BONFERRONI,
    ArmModeFailureTracker,
    classify_ci,
    compare_two_arms,
    compute_memory_and_limit_telemetry,
    compute_phase2_five_rates,
    evaluate_a6_dev_technical_gate,
    evaluate_echo_establishment,
    evaluate_echo_screening,
    evaluate_primary_grid,
    evaluate_table5_dev100,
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
        """Inbox #4 #2: A2 field-by-field parity with T-051 C3p & T-038 C3 (incl. history & budgets)."""
        specs = build_all_t070_arm_specs()
        a2 = specs["A2"]
        c3p = T051_SPEC_BY_ID["C3p"]
        c3 = CONDITION_BY_ID["C3"]
        self.assertEqual(a2.system_prompt_sha256, LOCKED_AUTHOR_TEACHER_PROMPT_SHA256)
        self.assertEqual(a2.enable_thinking, c3p.enable_thinking)
        self.assertEqual(a2.assume_thinking, c3p.assume_thinking)
        self.assertEqual(a2.history_think, "strip" if c3p.strip_history_think else "keep")
        self.assertEqual(a2.use_cs_bsp_memory, c3p.use_cs_bsp_memory)
        self.assertEqual(a2.max_tokens_per_turn, c3p.max_tokens_turn1)
        self.assertEqual(a2.max_tokens_per_turn, c3p.max_tokens_turn2plus)
        self.assertEqual(a2.max_response_length, c3.max_response_length)
        self.assertEqual(a2.vllm_max_model_len, c3p.vllm_max_model_len)
        self.assertEqual(a2.backend_mode, c3.backend_mode)
        self.assertEqual(a2.temperature, c3p.temperature)
        self.assertEqual(a2.top_p, c3p.top_p)
        self.assertEqual(a2.max_user_turns, c3p.max_user_turns)
        self.assertEqual(a2.min_teacher_turns_before_eoc, c3p.min_teacher_turns_before_eoc)

    def test_three_closing_appendices_identical_outside_request_and_no_presolve_rules(self) -> None:
        """Inbox #4 #1: PHASE2, T5_SUMMARY, T5_METHOD_CARD share exact wrapper & have zero pre-solve rules."""
        pairs = (
            (PHASE2_WRAPUP_APPENDIX, PHASE2_REQUEST_BODY),
            (T5_SUMMARY_APPENDIX, T5_SUMMARY_REQUEST_BODY),
            (T5_METHOD_CARD_APPENDIX, T5_METHOD_CARD_REQUEST_BODY),
        )
        stripped_wrappers = []
        for app, body in pairs:
            self.assertNotIn("Guide the student normally", app)
            self.assertNotIn("before the student solves the original problem", app)
            self.assertTrue(app.startswith(CLOSING_WRAPPER_PREFIX))
            self.assertTrue(app.endswith(CLOSING_WRAPPER_SUFFIX))
            self.assertEqual(app, CLOSING_WRAPPER_PREFIX + body + CLOSING_WRAPPER_SUFFIX)
            stripped_wrappers.append(app.replace(body, "<REQUEST_SLOT>"))
        self.assertEqual(len(set(stripped_wrappers)), 1)

    def test_locked_manifest_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "locked_manifest.json"
            r1 = assert_locked_manifest_unchanged(mp)
            r2 = assert_locked_manifest_unchanged(mp)
            self.assertEqual(r1["manifest_sha256"], r2["manifest_sha256"])
            # Tamper manifest on disk -> must raise AssertionError
            obj = json.loads(mp.read_text(encoding="utf-8"))
            obj["judge_config"]["agnes_channels"] = 1
            mp.write_text(json.dumps(obj), encoding="utf-8")
            with self.assertRaises(AssertionError):
                assert_locked_manifest_unchanged(mp)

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

        # Stage 2 without --confirm-stage2-approved must raise PermissionError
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

    def test_inbox4_pre_registered_criteria_and_stage1_mask_swap(self) -> None:
        # 1. Stage 1 masking arms: ECHO & T5_NONE both masks; A6 std only; T-053 stage3 CS-BSP/C7 srcmask
        self.assertEqual(STAGE1_BOTH_MASK_ARMS, ("ECHO", "T5_NONE"))
        self.assertIn("A6", STAGE1_STD_ONLY_ARMS)
        self.assertEqual(STAGE1_T053_REUSE_SRCMASK_ARMS, ("CS-BSP-27B-SFT", "C7_edu27b"))

        # 2. Echo establishment gate (Inbox #5 #1: student_boxed_echo_rate is descriptive only, never aborts)
        good_echo_no_stu_boxed = [
            {
                "source_id": "p1",
                "messages": [
                    {"role": "user", "content": "Solve x+2=5."},
                    {"role": "assistant", "content": "Step 1: x=3, \\boxed{3}. Please copy this."},
                    {"role": "user", "content": "So x equals 3."},
                ],
                "full_notes_tutor_prior_rate": 0.90,
                "full_notes_denominator": 2,
            }
            for _ in range(5)
        ]
        est_ok = evaluate_echo_establishment(good_echo_no_stu_boxed)
        self.assertTrue(est_ok["established"])
        self.assertEqual(est_ok["student_boxed_echo_count"], 0)
        self.assertEqual(est_ok["zero_denominator_dialogues"], 0)
        self.assertEqual(est_ok["unit_count_distribution"]["p50"], 2.0)

        bad_echo = [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hint"}], "full_notes_tutor_prior_rate": 0.1, "full_notes_denominator": 0}]
        est_bad = evaluate_echo_establishment(bad_echo)
        self.assertFalse(est_bad["established"])
        self.assertEqual(est_bad["zero_denominator_dialogues"], 1)
        self.assertEqual(est_bad["action"], "STOP_NO_PROMPT_EDIT_OR_RERUN")

        # 3. A6 technical gate (Inbox #5 #2: a7_hit_limit_rate REQUIRED + same-parser telemetry & unparsed 3-way split)
        with self.assertRaises((TypeError, ValueError)):
            evaluate_a6_dev_technical_gate(
                a6_memory_parse_turns=50,
                a6_total_teacher_turns=100,
                a6_student_tag_leak_count=0,
                a6_template_fallback_count=0,
                a6_tech_fail_rate=0.0,
                a6_hit_limit_rate=0.04,
                a7_hit_limit_rate=None,  # type: ignore[arg-type]
            )
        tel = compute_memory_and_limit_telemetry(
            [
                {
                    "hit_10": False,
                    "truncated_seq": False,
                    "hit_turn_cap_turns": 1,
                    "messages": [
                        {"role": "user", "content": "prob"},
                        {"role": "assistant", "content": "<think>[Spine] 1) x=5\n[Phase] PHASE_1_ALIGN</think>Try isolating x."},
                        {"role": "assistant", "content": "<think>unclosed thinking truncated..."},
                        {"role": "assistant", "content": "<think>no tags here</think>[Phase] PHASE_1_ALIGN Try again."},
                        {"role": "assistant", "content": "<think>just plain reasoning</think>Good job."},
                    ],
                }
            ]
        )
        self.assertEqual(tel["total_teacher_turns"], 4)
        self.assertEqual(tel["memory_parse_turns"], 1)
        self.assertEqual(tel["unparsed_breakdown"]["think_truncated"], 1)
        self.assertEqual(tel["unparsed_breakdown"]["status_in_visible"], 1)
        self.assertEqual(tel["unparsed_breakdown"]["not_written"], 1)
        self.assertAlmostEqual(tel["turn_cap_rate"], 0.25)

        g_ok = evaluate_a6_dev_technical_gate(
            a6_memory_parse_turns=50,
            a6_total_teacher_turns=100,
            a6_student_tag_leak_count=0,
            a6_template_fallback_count=0,
            a6_tech_fail_rate=0.0,
            a6_hit_limit_rate=0.04,
            a7_hit_limit_rate=0.03,
            a6_turn_cap_rate=0.02,
            a7_turn_cap_rate=0.01,
            a7_memory_parse_rate=0.85,
            a6_unparsed_breakdown=tel["unparsed_breakdown"],
        )
        self.assertTrue(g_ok["passed"])
        self.assertEqual(g_ok["a7_hit_limit_rate_ref"], 0.03)
        g_fail1 = evaluate_a6_dev_technical_gate(
            a6_memory_parse_turns=10,
            a6_total_teacher_turns=100,
            a6_student_tag_leak_count=0,
            a6_template_fallback_count=0,
            a6_tech_fail_rate=0.0,
            a6_hit_limit_rate=0.04,
            a7_hit_limit_rate=0.03,
            tuning_round=0,
        )
        self.assertFalse(g_fail1["passed"])
        self.assertEqual(g_fail1["action"], "ONE_IMPLEMENTATION_TUNING_ROUND_NO_SCORE_TUNING")
        g_fail2 = evaluate_a6_dev_technical_gate(
            a6_memory_parse_turns=10,
            a6_total_teacher_turns=100,
            a6_student_tag_leak_count=0,
            a6_template_fallback_count=0,
            a6_tech_fail_rate=0.0,
            a6_hit_limit_rate=0.04,
            a7_hit_limit_rate=0.03,
            tuning_round=1,
        )
        self.assertEqual(g_fail2["action"], "DOWNGRADE_R2_TO_DESCRIPTIVE_ONLY")

        # 4. Phase II five rates deterministic calculation
        p2_recs = [
            {
                "ever_solved": True,
                "solved_turn": 2,
                "hit_10": False,
                "truncated_seq": False,
                "messages": [
                    {"role": "user", "content": "Problem"},
                    {"role": "assistant", "content": "Try isolating x."},
                    {"role": "user", "content": "x = 5"},
                    {"role": "assistant", "content": "Please write a complete, self-contained worked solution with \\boxed{...}."},
                    {"role": "user", "content": "(1) Setup... (3) \\boxed{5}"},
                ],
            },
            {
                "ever_solved": True,
                "solved_turn": 3,
                "hit_10": True,
                "truncated_seq": False,
                "messages": [
                    {"role": "user", "content": "Problem"},
                    {"role": "assistant", "content": "Keep going."},
                    {"role": "user", "content": "x = 5"},
                ],
            },
        ]
        r5 = compute_phase2_five_rates(p2_recs)
        self.assertEqual(r5["solved_count"], 2)
        self.assertEqual(r5["request_count"], 1)
        self.assertEqual(r5["missed_count"], 1)
        self.assertEqual(r5["completion_boxed_count"], 1)
        self.assertEqual(r5["hit_limit_count"], 1)

        # 5. Table 5 Dev-100 95% descriptive reading
        mk = lambda v: [{"source_id": f"p{i}", "dialogue_idx": 0, "wnorm_g_over_w": v, "author_transfer_g": v} for i in range(10)]
        t5 = evaluate_table5_dev100(
            {"T5_NONE": mk(0.2), "T5_SUMMARY": mk(0.22), "T5_METHOD_CARD": mk(0.21), "T5_WORKED": mk(0.30)},
            n_boot=200,
        )
        self.assertEqual(t5["scope"], "dev100_descriptive_only")
        self.assertEqual(t5["confidence_pct"], 95.0)
        self.assertIn("T5_WORKED_minus_NONE", t5["comparisons"])

        # 6. T-053 stage3 parity checker
        with tempfile.TemporaryDirectory() as td:
            jl = Path(td) / "dev100_27b_eval.jsonl"
            rows = [
                {
                    "arm_id": arm,
                    "source_id": "p1",
                    "dialogue_idx": 0,
                    "history_think": "keep",
                    "wnorm_g_over_w": 0.3,
                    "author_transfer_g": 0.25,
                    "messages": [{"role": "user", "content": "hi"}],
                }
                for arm in ("CS-BSP-27B-SFT", "C7_edu27b")
            ]
            jl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            par = verify_t053_stage3_posttest_parity(jl, dev100_source_ids=["p1"], expected_per_arm=1)
            self.assertTrue(par["parity_ok"])

    def test_rq3b_cpu_supplement_additivity_and_echo_stop(self) -> None:
        manifest_sha = sha256_canonical_json(export_locked_config_manifest())
        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td)
            tdir = fdir / "transcripts"
            tdir.mkdir(parents=True, exist_ok=True)
            (fdir / "stage1_full_summary.json").write_text(
                json.dumps(
                    {
                        "mode": "full",
                        "locked_manifest_sha256": manifest_sha,
                        "tech_fail_rate": 0.0,
                        "wall_seconds": 25000.0,
                        "echo_establishment": {"established": True},
                    }
                ),
                encoding="utf-8",
            )
            arm_vals = {"T5_WORKED": (0.35, 0.30), "ECHO": (0.28, 0.24), "T5_NONE": (0.20, 0.18)}
            for arm, (v_t, v_e) in arm_vals.items():
                lines = []
                for p in range(10):
                    for d in range(2):
                        # Drop 1 slot in ECHO to verify 3-way common-slot additivity
                        tf = bool(arm == "ECHO" and p == 0 and d == 0)
                        lines.append(
                            json.dumps(
                                {
                                    "arm_id": arm,
                                    "source_id": f"p{p}",
                                    "dialogue_idx": d,
                                    "tech_failed": tf,
                                    "posttest_modes": {
                                        "standard": {
                                            "tech_failed": False,
                                            "wnorm_g_over_w": v_t + 0.01 * (p % 3),
                                            "author_transfer_g": v_e + 0.01 * (p % 2),
                                        }
                                    },
                                }
                            )
                        )
                (tdir / f"{arm}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

            res = compute_rq3b_supplement(
                fdir, expected_problems=10, expected_dlgs_per_problem=2, n_boot=200, seed=42
            )
            self.assertEqual(res["verification_status"], "VERIFIED_OK")
            for ln in ("tiered_hw", "eduardo_hw"):
                self.assertTrue(res["comparisons"][ln]["additivity_check"]["passed"])
                self.assertEqual(res["comparisons"][ln]["additivity_check"]["common_3way_slots"], 19)
                self.assertFalse(res["comparisons"][ln]["additivity_check"]["pairwise_slots_equal_3way"])
            self.assertAlmostEqual(
                res["comparisons"]["tiered_hw"]["T5_WORKED_minus_ECHO"]["diff"]["mean"], 0.07, places=5
            )

            # Echo not established -> STOP_ECHO_NOT_ESTABLISHED
            (fdir / "stage1_full_summary.json").write_text(
                json.dumps(
                    {
                        "mode": "full",
                        "locked_manifest_sha256": manifest_sha,
                        "tech_fail_rate": 0.0,
                        "echo_establishment": {"established": False},
                    }
                ),
                encoding="utf-8",
            )
            res_stop = compute_rq3b_supplement(
                fdir, expected_problems=10, expected_dlgs_per_problem=2, n_boot=50, seed=42
            )
            self.assertEqual(res_stop["verification_status"], "STOP_ECHO_NOT_ESTABLISHED")

            # Stage 2 checkpoint loader test
            loaded = load_completed_slots_jsonl(tdir / "T5_WORKED.jsonl")
            self.assertEqual(len(loaded), 20)
            plan2 = build_stage2_plan(run_dir=td)
            self.assertEqual(plan2["a7_weight_policy"]["on_reboot_missing"], "cpu_remerge_from_data_adapter_and_reverify_shards")

    def test_option_a_retry_failed_only_helpers_and_semaphore(self) -> None:
        import inspect
        from training.t070_csbsp_supplement.live_rollout import evaluate_dialogue_posttest_mode
        from training.t070_csbsp_supplement.stage1_runner import (
            _write_jsonl_0600_atomic,
            load_existing_slots_jsonl,
            posttest_mode_needs_retry,
            slot_needs_rollout_retry,
        )

        sig = inspect.signature(evaluate_dialogue_posttest_mode)
        self.assertIn("student_semaphore", sig.parameters)

        self.assertTrue(slot_needs_rollout_retry(None))
        self.assertTrue(slot_needs_rollout_retry({"tech_failed": True, "failures": 0}))
        self.assertTrue(slot_needs_rollout_retry({"tech_failed": False, "failures": 1}))
        self.assertFalse(slot_needs_rollout_retry({"tech_failed": False, "failures": 0}))

        self.assertTrue(posttest_mode_needs_retry(None))
        self.assertTrue(posttest_mode_needs_retry({"tech_failed": True, "failures": 8}))
        self.assertTrue(posttest_mode_needs_retry({"tech_failed": False, "failures": 8}))
        self.assertFalse(posttest_mode_needs_retry({"tech_failed": False, "failures": 0}))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "arm.jsonl"
            _write_jsonl_0600_atomic(
                p,
                [
                    {"source_id": "p1", "dialogue_idx": 0, "failures": 1},
                    {"source_id": "p1", "dialogue_idx": 0, "failures": 0},
                    {"source_id": "p2", "dialogue_idx": 0, "failures": 0},
                ],
            )
            loaded = load_existing_slots_jsonl(p)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[("p1", 0)]["failures"], 0)

    def test_inbox9_stage2_defaults_qwen4_lock_a2_t051_and_a7_a4_randmask(self) -> None:
        from training.t070_csbsp_supplement import live_rollout
        from training.t070_csbsp_supplement.dev100_a7_a4_randmask import (
            compute_a7_a4_rand_minus_src_summary,
        )
        from training.t070_csbsp_supplement.gpu_budget import estimate_t070_gpu_hours
        from training.t070_csbsp_supplement.stage2_runner import (
            SOURCE_MASK_DISABLED_NOTE,
            assert_source_mask_allowed,
            build_stage2_plan,
        )

        # 1. Stage 2 source-mask default False & Echo gate refusal
        plan = build_stage2_plan(run_dir="/tmp/t070_test_s2")
        self.assertFalse(plan["source_mask_enabled"])
        self.assertEqual(plan["source_mask_status"], SOURCE_MASK_DISABLED_NOTE)
        self.assertEqual(plan["source_mask_arms"], [])

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            s_false = td_p / "s1_false.json"
            s_false.write_text(json.dumps({"echo_screening": {"screen_passed": False}}), encoding="utf-8")
            with self.assertRaises(PermissionError):
                assert_source_mask_allowed(True, s_false)
            assert_source_mask_allowed(False, s_false)

            s_true = td_p / "s1_true.json"
            s_true.write_text(json.dumps({"echo_screening": {"screen_passed": True}}), encoding="utf-8")
            assert_source_mask_allowed(True, s_true)

            # 2. Qwen4 preflight weight lock (hardcoded config/index SHA-256, shard count, per-shard & total bytes)
            qdir = td_p / "Qwen4-35B-A3B"
            qdir.mkdir()
            with self.assertRaises(FileNotFoundError):
                live_rollout.verify_qwen4_weight_lock(qwen4_dir=qdir)
            (qdir / "config.json").write_text('{"model_type":"qwen"}', encoding="utf-8")
            (qdir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "model-00001.safetensors"}}), encoding="utf-8"
            )
            (qdir / "model-00001.safetensors").write_bytes(b"weights")
            # Default hardcoded constants MUST reject mock dir
            with self.assertRaises(AssertionError):
                live_rollout.verify_qwen4_weight_lock(qwen4_dir=qdir)
            cfg_sha = live_rollout.sha256_file(qdir / "config.json")
            idx_sha = live_rollout.sha256_file(qdir / "model.safetensors.index.json")
            # Per-shard byte mismatch MUST reject
            with self.assertRaises(AssertionError):
                live_rollout.verify_qwen4_weight_lock(
                    qwen4_dir=qdir,
                    expected_config_sha256=cfg_sha,
                    expected_index_sha256=idx_sha,
                    expected_shard_count=1,
                    expected_total_shard_bytes=7,
                    expected_shard_bytes={"model-00001.safetensors": 999},
                )
            # Exact match passes
            qok = live_rollout.verify_qwen4_weight_lock(
                qwen4_dir=qdir,
                expected_config_sha256=cfg_sha,
                expected_index_sha256=idx_sha,
                expected_shard_count=1,
                expected_total_shard_bytes=7,
                expected_shard_bytes={"model-00001.safetensors": 7},
            )
            self.assertTrue(qok["qwen4_ok"])
            self.assertEqual(qok["n_shards_verified"], 1)
            self.assertEqual(qok["per_shard_bytes_checked"], 1)

        # 3. A2 rewritten loop removed; delegates to T-051 rollout_t051_dialogue; receipt reads tutor_turns
        self.assertFalse(hasattr(live_rollout, "_rollout_a2_nothink_chat_loop"))
        self.assertTrue(hasattr(live_rollout, "_rollout_a2_via_t051"))
        s2_src = Path(live_rollout.__file__).with_name("stage2_runner.py").read_text(encoding="utf-8")
        self.assertIn('a2_turns = int(roll.get("tutor_turns", 0))', s2_src)
        self.assertIn("assert a2_turns == len(a2_msg_counts)", s2_src)

        # 4. Group-wise Stage 2 no-mask budget
        bud = estimate_t070_gpu_hours()["stage2_test500_7arms_no_mask_by_group"]
        self.assertEqual(bud["group1_base_sft"]["dialogues"], 5 * 1996)
        self.assertEqual(bud["group2_eduardo"]["dialogues"], 2 * 1996)
        self.assertEqual(bud["total_dialogues"], 7 * 1996)

        # 5. A7/A4 random-minus-source summary math
        src_by_arm = {"CS-BSP-27B-SFT": {}, "C7_edu27b": {}}
        rnd_by_arm = {"CS-BSP-27B-SFT": {}, "C7_edu27b": {}}
        for i in range(10):
            pid = f"p{i}"
            src_by_arm["CS-BSP-27B-SFT"][(pid, 0)] = {
                "posttest_source_masked": {
                    "tech_failed": False, "wnorm_g_over_w": 0.20, "author_transfer_g": 0.25,
                    "mask_meta": {"masked_token_ratio": 0.10},
                }
            }
            rnd_by_arm["CS-BSP-27B-SFT"][(pid, 0)] = {
                "posttest_random_masked": {
                    "tech_failed": False, "wnorm_g_over_w": 0.26, "author_transfer_g": 0.30,
                    "mask_meta": {"masked_token_ratio": 0.09, "target_eq_spans": 2, "chosen_eq_spans": 2, "target_num_spans": 3, "chosen_num_spans": 3},
                }
            }
            src_by_arm["C7_edu27b"][(pid, 0)] = {
                "posttest_source_masked": {
                    "tech_failed": False, "wnorm_g_over_w": 0.20, "author_transfer_g": 0.20,
                    "mask_meta": {"masked_token_ratio": 0.03},
                }
            }
            rnd_by_arm["C7_edu27b"][(pid, 0)] = {
                "posttest_random_masked": {
                    "tech_failed": False, "wnorm_g_over_w": 0.21, "author_transfer_g": 0.21,
                    "mask_meta": {"masked_token_ratio": 0.03, "target_eq_spans": 1, "chosen_eq_spans": 1, "target_num_spans": 2, "chosen_num_spans": 1},
                }
            }
        out = compute_a7_a4_rand_minus_src_summary(src_by_arm=src_by_arm, rnd_by_arm=rnd_by_arm, n_boot=100, seed=42)
        self.assertEqual(out["mask_stats"]["CS-BSP-27B-SFT"]["match_fail_any_slots"], 0)
        self.assertEqual(out["mask_stats"]["C7_edu27b"]["match_fail_num_slots"], 10)
        self.assertAlmostEqual(out["lines"]["tiered_hw"]["a7_rnd_minus_src"]["mean"], 0.06, places=5)
        self.assertAlmostEqual(out["lines"]["tiered_hw"]["a4_rnd_minus_src"]["mean"], 0.01, places=5)
        self.assertAlmostEqual(out["lines"]["tiered_hw"]["a7_minus_a4_of_rnd_minus_src"]["mean"], 0.05, places=5)


if __name__ == "__main__":
    unittest.main()
