"""Comprehensive CPU unit tests for T-075 Stage 0 (0 GPU, 0 model calls, 0 private data)."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction as F
import re
from statistics import mean
import unittest

from training.t075_student_family.cache_isolation import (
    CacheIsolationError,
    LessonCacheKey,
    PosttestCacheKey,
    PretestCacheKey,
    validate_live_server_identity,
    validate_pretest_table_completeness,
    validate_record_join,
)
from training.t075_student_family.specs import (
    DEV100_EXPECTED_AUTHOR_ITEMS,
    DEV100_EXPECTED_PROBLEMS,
    DEV100_EXPECTED_SELFBUILT_ITEMS,
    DEV100_EXPECTED_TOTAL_PRETEST_KEYS,
    build_interleaved_dialogue_schedule,
    build_student_family_specs,
    build_teacher_arm_specs,
    estimate_t075_resources,
    export_t075_locked_manifest,
    select_deterministic_smoke_problem_ids,
)
from training.t075_student_family.stats import (
    check_tech_failure_guardrail,
    compute_dialogue_line_metrics,
    cross_student_difference_in_differences,
    paired_problem_bootstrap,
    wnorm_weight,
)
from training.t075_student_family.templates import (
    MISTRAL_NEUTRAL_OPENER,
    MISTRAL_V03_CHAT_TEMPLATE,
    OMITTED_TEACHER_TURN,
    QWEN25_CHAT_TEMPLATE,
    STUDENT_OPENING_TEMPLATE,
    TemplateCompatibilityError,
    assert_classroom_rendered_integrity,
    assert_posttest_rendered_integrity,
    build_raw_student_classroom_messages,
    build_raw_student_posttest_messages,
    build_synthetic_sentinel_transcripts,
    get_template_config_hashes,
    normalize_messages_for_student,
    render_student_native_prompt,
    render_with_jinja2_if_available,
)


def _mock_strip_teacher_controls(text: str, *, assume_thinking: bool = True) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = cleaned.replace("[END_OF_CONVERSATION]", "")
    return cleaned.strip()


class TestT075SpecsAndManifest(unittest.TestCase):
    def test_students_order_and_locked_fields(self) -> None:
        students = build_student_family_specs()
        self.assertEqual(list(students.keys()), ["mistral_7b_v03", "qwen25_7b"])
        m = students["mistral_7b_v03"]
        q = students["qwen25_7b"]
        self.assertEqual(m.priority_order, 1)
        self.assertEqual(q.priority_order, 2)
        self.assertFalse(m.gated)
        self.assertFalse(q.gated)
        self.assertEqual(m.dtype, "bfloat16")
        self.assertEqual(q.dtype, "bfloat16")
        self.assertIn("consolidated.safetensors", m.ignore_download_patterns)
        self.assertEqual(m.sampling_config(), q.sampling_config())
        self.assertEqual(m.sampling_config_hash(), q.sampling_config_hash())

    def test_teachers_match_t070_parity(self) -> None:
        teachers = build_teacher_arm_specs()
        self.assertEqual(list(teachers.keys()), ["A1", "A4", "A7"])
        hashes = {tid: sp.config_hash() for tid, sp in teachers.items()}
        self.assertEqual(len(set(hashes.values())), 3)
        for sp in teachers.values():
            self.assertEqual(sp.dtype, "bfloat16")
            self.assertEqual(sp.history_think, "keep")
            self.assertEqual(sp.max_tokens_per_turn, 4192)
            self.assertEqual(sp.max_conversation_tokens, 16384)
            self.assertEqual(sp.min_teacher_turns_before_eoc, 3)
            self.assertEqual(sp.max_user_turns, 10)
            self.assertEqual(sp.temperature, 0.6)
            self.assertEqual(sp.top_p, 0.95)

    def test_manifest_and_schedule(self) -> None:
        manifest = export_t075_locked_manifest(get_template_config_hashes())
        self.assertEqual(manifest["dev100_counts"]["problems"], DEV100_EXPECTED_PROBLEMS)
        self.assertEqual(manifest["dev100_counts"]["selfbuilt_items"], DEV100_EXPECTED_SELFBUILT_ITEMS)
        self.assertEqual(manifest["dev100_counts"]["author_items"], DEV100_EXPECTED_AUTHOR_ITEMS)
        self.assertEqual(manifest["dev100_counts"]["total_pretest_keys"], DEV100_EXPECTED_TOTAL_PRETEST_KEYS)
        self.assertEqual(manifest["judge"]["agnes_concurrency"], 0)
        self.assertEqual(len(manifest["manifest_sha256"]), 64)

        smoke = select_deterministic_smoke_problem_ids([f"p{i:03d}" for i in range(100)])
        self.assertEqual(smoke, ["p000", "p050", "p099"])

        sched = build_interleaved_dialogue_schedule(smoke, ("A1", "A4", "A7"), 2)
        self.assertEqual(len(sched), 18)
        self.assertEqual([x["teacher_id"] for x in sched[:3]], ["A1", "A4", "A7"])
        self.assertEqual(len({x["source_id"] for x in sched[:3]}), 1)

        res = estimate_t075_resources()
        self.assertEqual(res["stage2_both_students_3teachers"]["dialogues_total"], 1200)
        self.assertEqual(res["stage2_optional_grpo_addition"]["if_joined_same_batch_dialogues_total"], 1600)
        self.assertEqual(res["stage2_optional_grpo_addition"]["if_separate_sft_vs_grpo_batch_dialogues_total"], 2000)


class TestT075TemplatesAndAntiLeakage(unittest.TestCase):
    def test_mistral_rejects_raw_unadapted_leading_assistant_and_adjacent_user(self) -> None:
        raw_leading_asst = [
            {"role": "system", "content": "SYS"},
            {"role": "assistant", "content": "Opening"},
            {"role": "user", "content": "Teacher 1"},
        ]
        with self.assertRaises(TemplateCompatibilityError):
            render_student_native_prompt("mistral_7b_v03", raw_leading_asst)

        raw_adjacent_user = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "(hidden)"},
            {"role": "user", "content": "Now solve homework"},
        ]
        with self.assertRaises(TemplateCompatibilityError):
            render_student_native_prompt("mistral_7b_v03", raw_adjacent_user)

    def test_both_students_pretest_classroom_and_posttest_all_sentinels(self) -> None:
        cases = build_synthetic_sentinel_transcripts()
        for slug in ("mistral_7b_v03", "qwen25_7b"):
            # 1. Pretest (no classroom)
            pre_msgs = [{"role": "user", "content": "Solve: HOMEWORK_TRANSFER_SENTINEL_99"}]
            pre_norm = normalize_messages_for_student(slug, pre_msgs)
            pre_rendered = render_student_native_prompt(slug, pre_norm)
            self.assertIn("HOMEWORK_TRANSFER_SENTINEL_99", pre_rendered)
            if slug == "mistral_7b_v03":
                self.assertTrue(pre_rendered.startswith("<s>[INST]"))
                self.assertTrue(pre_rendered.endswith("[/INST]"))
            else:
                self.assertIn("<|im_start|>user\n", pre_rendered)
                self.assertTrue(pre_rendered.endswith("<|im_start|>assistant\n"))

            # 2. Classroom & hidden-teacher posttest across all 4 termination sentinels
            for case_name, case in cases.items():
                orig = case["original_problem"]
                hw = case["homework_problem"]
                opening = STUDENT_OPENING_TEMPLATE.format(problem=orig)
                stu_sys = f"You are a student solving: {orig}"

                # Classroom turn (before ending) — test when last transcript entry is teacher
                if case["ends_on_role"] == "assistant":
                    raw_cls = build_raw_student_classroom_messages(
                        stu_sys,
                        case["transcript"],
                        strip_teacher_controls_fn=_mock_strip_teacher_controls,
                        assume_thinking=True,
                    )
                    norm_cls = normalize_messages_for_student(slug, raw_cls)
                    ren_cls = render_student_native_prompt(slug, norm_cls)
                    assert_classroom_rendered_integrity(
                        ren_cls,
                        original_problem_sentinel=orig,
                        student_opening_sentinel=opening,
                        teacher_visible_sentinels=case["teacher_visible"],
                        teacher_think_sentinels=case["teacher_think"],
                        homework_sentinel=hw,
                    )
                    if slug == "mistral_7b_v03":
                        self.assertIn(MISTRAL_NEUTRAL_OPENER, ren_cls)
                        self.assertIn("</s>", ren_cls)
                    else:
                        self.assertIn("<|im_end|>", ren_cls)

                # Hidden-teacher posttest (omit_teacher_turns=True)
                raw_pt = build_raw_student_posttest_messages(
                    stu_sys,
                    case["transcript"],
                    f"Now solve this transfer problem: {hw}",
                    omit_teacher_turns=True,
                )
                norm_pt = normalize_messages_for_student(slug, raw_pt)
                ren_pt = render_student_native_prompt(slug, norm_pt)
                assert_posttest_rendered_integrity(
                    ren_pt,
                    original_problem_sentinel=orig,
                    student_opening_sentinel=opening,
                    student_utterance_sentinels=case["student_utterances"],
                    homework_sentinel=hw,
                    teacher_visible_sentinels=case["teacher_visible"],
                    teacher_think_sentinels=case["teacher_think"],
                    expect_hidden_placeholder=True,
                )

    def test_posttest_rejects_omit_teacher_false_and_leakage(self) -> None:
        with self.assertRaises(TemplateCompatibilityError):
            build_raw_student_posttest_messages("SYS", [], "HW", omit_teacher_turns=False)

        with self.assertRaises(TemplateCompatibilityError):
            assert_posttest_rendered_integrity(
                "ORIG_PROB opening (hidden) HW TEACHER_VISIBLE_HINT_1",
                original_problem_sentinel="ORIG_PROB",
                student_opening_sentinel="opening",
                student_utterance_sentinels=[],
                homework_sentinel="HW",
                teacher_visible_sentinels=["TEACHER_VISIBLE_HINT_1"],
                teacher_think_sentinels=["SECRET"],
            )

        with self.assertRaises(TemplateCompatibilityError):
            assert_posttest_rendered_integrity(
                "ORIG_PROB opening (hidden) HW <think>SECRET</think>",
                original_problem_sentinel="ORIG_PROB",
                student_opening_sentinel="opening",
                student_utterance_sentinels=[],
                homework_sentinel="HW",
                teacher_visible_sentinels=["HINT"],
                teacher_think_sentinels=["SECRET"],
            )

    def test_jinja2_verbatim_parity_when_installed(self) -> None:
        msgs = [
            {"role": "system", "content": "SYS_CONTENT"},
            {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "U2"},
        ]
        for slug in ("mistral_7b_v03", "qwen25_7b"):
            ref = render_student_native_prompt(slug, msgs, verify_jinja2_parity=True)
            j2 = render_with_jinja2_if_available(slug, msgs)
            if j2 is not None:
                self.assertEqual(ref, j2)


class TestT075CacheIsolationAndDesignCheck(unittest.TestCase):
    def test_design_check_parity_and_contamination_rejection(self) -> None:
        th = get_template_config_hashes()
        pre = PretestCacheKey(
            student_id="mistralai/Mistral-7B-Instruct-v0.3",
            student_revision="c170c708c41dac9275d15a8fff4eca08d52bab71",
            template_config_hash=th["mistral_7b_v03"],
            sampling_config_hash="samp_v1",
            dataset_version="dev100_t051_v1",
            source_id="q1",
            variant_id="h1",
        )
        les = LessonCacheKey(
            student_id=pre.student_id,
            student_revision=pre.student_revision,
            template_config_hash=pre.template_config_hash,
            sampling_config_hash=pre.sampling_config_hash,
            dataset_version=pre.dataset_version,
            teacher_id="A7",
            teacher_config_hash="t_sft_hash",
            source_id="q1",
            slot_idx=0,
        )
        pt = PosttestCacheKey(
            lesson_key=les,
            variant_id="h1",
            transcript_sha256="notes_hash_1",
            posttest_sampling_hash="pt_samp_1",
        )

        # Valid join passes
        validate_record_join(
            expected_pretest_key=pre,
            actual_pretest_key=pre,
            expected_lesson_key=les,
            actual_lesson_key=les,
            actual_posttest_key=pt,
            expected_transcript_sha256="notes_hash_1",
            expected_posttest_sampling_hash="pt_samp_1",
        )

        # 1. Llama pretest mixed in
        llama_pre = replace(pre, student_id="meta-llama/Meta-Llama-3.1-8B-Instruct")
        with self.assertRaises(CacheIsolationError):
            validate_record_join(
                expected_pretest_key=pre,
                actual_pretest_key=llama_pre,
                expected_lesson_key=les,
                actual_lesson_key=les,
                actual_posttest_key=pt,
                expected_transcript_sha256="notes_hash_1",
                expected_posttest_sampling_hash="pt_samp_1",
            )

        # 2. Revision mismatch
        with self.assertRaises(CacheIsolationError):
            validate_record_join(
                expected_pretest_key=pre,
                actual_pretest_key=replace(pre, student_revision="other_rev"),
                expected_lesson_key=les,
                actual_lesson_key=les,
                actual_posttest_key=pt,
                expected_transcript_sha256="notes_hash_1",
                expected_posttest_sampling_hash="pt_samp_1",
            )

        # 3. Another student's lesson / notes
        qwen_les = replace(les, student_id="Qwen/Qwen2.5-7B-Instruct")
        with self.assertRaises(CacheIsolationError):
            validate_record_join(
                expected_pretest_key=pre,
                actual_pretest_key=pre,
                expected_lesson_key=les,
                actual_lesson_key=qwen_les,
                actual_posttest_key=replace(pt, lesson_key=qwen_les),
                expected_transcript_sha256="notes_hash_1",
                expected_posttest_sampling_hash="pt_samp_1",
            )

        # 4. Stale / other notes digest
        with self.assertRaises(CacheIsolationError):
            validate_record_join(
                expected_pretest_key=pre,
                actual_pretest_key=pre,
                expected_lesson_key=les,
                actual_lesson_key=les,
                actual_posttest_key=replace(pt, transcript_sha256="other_notes"),
                expected_transcript_sha256="notes_hash_1",
                expected_posttest_sampling_hash="pt_samp_1",
            )

        # 5. Wrong teacher
        base_les = replace(les, teacher_id="A1", teacher_config_hash="t_base_hash")
        with self.assertRaises(CacheIsolationError):
            validate_record_join(
                expected_pretest_key=pre,
                actual_pretest_key=pre,
                expected_lesson_key=les,
                actual_lesson_key=base_les,
                actual_posttest_key=replace(pt, lesson_key=base_les),
                expected_transcript_sha256="notes_hash_1",
                expected_posttest_sampling_hash="pt_samp_1",
            )

    def test_live_server_route_and_pretest_table_checks(self) -> None:
        validate_live_server_identity(
            role_name="student",
            served_model_ids=["mistralai/Mistral-7B-Instruct-v0.3"],
            expected_model_id="mistralai/Mistral-7B-Instruct-v0.3",
            served_dtype="bfloat16",
            served_max_model_len=16384,
            expected_max_model_len=16384,
            tokenizer_eos="</s>",
            expected_eos="</s>",
            tokenizer_template_sha256="abc",
            expected_template_sha256="abc",
        )
        # Wrong model route rejected
        with self.assertRaises(CacheIsolationError):
            validate_live_server_identity(
                role_name="student",
                served_model_ids=["meta-llama/Meta-Llama-3.1-8B-Instruct"],
                expected_model_id="mistralai/Mistral-7B-Instruct-v0.3",
                served_dtype="bfloat16",
                served_max_model_len=16384,
                expected_max_model_len=16384,
                tokenizer_eos="</s>",
                expected_eos="</s>",
                tokenizer_template_sha256="abc",
                expected_template_sha256="abc",
            )

        base_rec = {
            "student_id": "s1",
            "student_revision": "r1",
            "template_config_hash": "th1",
            "sampling_config_hash": "sh1",
            "dataset_version": "dv1",
        }
        # Missing key rejected
        with self.assertRaises(CacheIsolationError):
            validate_pretest_table_completeness(
                [{**base_rec, "source_id": "q1", "variant_id": "v1"}],
                expected_student_id="s1",
                expected_revision="r1",
                expected_template_hash="th1",
                expected_sampling_hash="sh1",
                expected_dataset_version="dv1",
                expected_keys={("q1", "v1"), ("q1", "author_transfer")},
            )
        # Duplicate key rejected
        with self.assertRaises(CacheIsolationError):
            validate_pretest_table_completeness(
                [
                    {**base_rec, "source_id": "q1", "variant_id": "v1"},
                    {**base_rec, "source_id": "q1", "variant_id": "v1"},
                ],
                expected_student_id="s1",
                expected_revision="r1",
                expected_template_hash="th1",
                expected_sampling_hash="sh1",
                expected_dataset_version="dv1",
                expected_keys={("q1", "v1")},
            )


class TestT075StatsAndBootstrap(unittest.TestCase):
    def test_paired_bootstrap_matches_design_check_and_antisymmetry(self) -> None:
        a = {"q1": [float(F(1)), float(F(1, 2))], "q2": [float(F(0)), float(F(1, 2))]}
        b = {"q2": [float(F(1, 2)), float(F(1, 2))], "q1": [float(F(0)), float(F(1, 2))]}
        r_ab = paired_problem_bootstrap(a, b, expected_slots_per_problem=2, n_resamples=10000, seed=42)
        r_ba = paired_problem_bootstrap(b, a, expected_slots_per_problem=2, n_resamples=10000, seed=42)
        self.assertAlmostEqual(r_ab["diff"], 0.125, places=9)
        self.assertAlmostEqual(r_ab["diff"], -r_ba["diff"], places=9)
        self.assertAlmostEqual(r_ab["ci_low"], -r_ba["ci_high"], places=9)
        self.assertEqual(r_ab["n_resamples"], 10000)
        self.assertEqual(r_ab["seed"], 42)

        # Unpaired or missing slot rejected
        with self.assertRaises(ValueError):
            paired_problem_bootstrap({"q1": [0.5]}, {"q1": [0.5, 0.5]}, expected_slots_per_problem=2)

    def test_own_pretest_weight_recomputation_and_did(self) -> None:
        pre_s1 = {
            ("q1", "v1"): {"n_correct_hybrid": 0, "n_scored": 16},
            ("q1", "v2"): {"n_correct_hybrid": 8, "n_scored": 16},
            ("q1", "author_transfer"): {"n_correct_hybrid": 4, "n_scored": 16},
        }
        m1 = compute_dialogue_line_metrics(
            student_pretest_by_key=pre_s1,
            source_id="q1",
            selfbuilt_post_acc={"v1": 0.5, "v2": 0.75},
            author_post_acc=0.5,
        )
        w1, w2 = wnorm_weight(0, 16), wnorm_weight(8, 16)
        exp_gw = (w1 * (0.5 - 0.0) + w2 * (0.75 - 0.5)) / (w1 + w2)
        self.assertAlmostEqual(m1["selfbuilt_gw"], exp_gw, places=9)
        self.assertAlmostEqual(m1["author_g"], 0.25, places=9)
        self.assertAlmostEqual(m1["author_norm_g"], 0.25 * wnorm_weight(4, 16), places=9)

        # Cross-student DiD on common problems
        did = cross_student_difference_in_differences(
            student1_arm_a={"q1": [0.8, 0.8], "q2": [0.6, 0.6]},
            student1_arm_b={"q1": [0.5, 0.5], "q2": [0.4, 0.4]},
            student2_arm_a={"q1": [0.7, 0.7], "q2": [0.5, 0.5]},
            student2_arm_b={"q1": [0.6, 0.6], "q2": [0.4, 0.4]},
            n_resamples=1000,
            seed=42,
        )
        # s1 gap = (0.3 + 0.2)/2 = 0.25; s2 gap = (0.1 + 0.1)/2 = 0.10; DiD = 0.15
        self.assertAlmostEqual(did["student1_gap"], 0.25, places=9)
        self.assertAlmostEqual(did["student2_gap"], 0.10, places=9)
        self.assertAlmostEqual(did["did_diff"], 0.15, places=9)

    def test_tech_failure_1pct_guardrail(self) -> None:
        self.assertAlmostEqual(check_tech_failure_guardrail(1000, 10), 0.01, places=9)
        with self.assertRaises(RuntimeError):
            check_tech_failure_guardrail(1000, 11)


if __name__ == "__main__":
    unittest.main()
