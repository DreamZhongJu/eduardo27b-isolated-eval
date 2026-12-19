"""Comprehensive CPU unit tests for T-075 Stage 0 & Stage 1 entry (Card v2, 0 GPU, 0 model calls)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest


def _ensure_simple_reward_importable_on_cpu_host() -> None:
    """On bare CPU-only hosts (e.g. cu04 without openai/eduardo installed), stub only the
    unrelated top-level imports so the REAL training/routeA_reward/simple_reward.py runs verbatim.
    """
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
        ed_mc = _DummyMod("eduardo.metrics.correctness")
        ed_jq = _DummyMod("eduardo.metrics.judge_quality")
        ed_jl = _DummyMod("eduardo.metrics.judge_leakage")
        ed_u = _DummyMod("eduardo.utils")
        ed_rf = _DummyMod("eduardo.reward_function")
        ed_u.grade_math_answer = lambda *a, **kw: {"acc": False, "incorrect_format": 1}
        ed_u.strip_teacher_controls = lambda s, **kw: s
        ed.metrics = ed_m
        ed.utils = ed_u
        ed.reward_function = ed_rf
        ed_m.correctness = ed_mc
        ed_m.judge_quality = ed_jq
        ed_m.judge_leakage = ed_jl
        for name, mod in (
            ("eduardo", ed),
            ("eduardo.metrics", ed_m),
            ("eduardo.metrics.correctness", ed_mc),
            ("eduardo.metrics.judge_quality", ed_jq),
            ("eduardo.metrics.judge_leakage", ed_jl),
            ("eduardo.utils", ed_u),
            ("eduardo.reward_function", ed_rf),
        ):
            sys.modules[name] = mod


_ensure_simple_reward_importable_on_cpu_host()

from training.routeA_reward.simple_reward import (  # noqa: E402
    SimpleVariant,
    compute_weighted_norm_reward,
    wnorm_normalized_gain,
    wnorm_weight,
)
from training.t075_student_family.recover_and_audit import (  # noqa: E402
    _v9_buggy_weight,
    attempt_recover_selfbuilt_variant_posts,
)
from training.t075_student_family.reeval_frozen_stage2 import (  # noqa: E402
    EXPECTED_POSTTEST_ATTEMPTS_PER_STUDENT,
    EXPECTED_POSTTEST_ATTEMPTS_PER_TEACHER,
    EXPECTED_POSTTEST_ATTEMPTS_TOTAL,
    REEVAL_BATCH_TAG,
    REEVAL_SCHEMA_VERSION,
    grade_posttest_attempts_strict,
    recompute_record_metrics_from_per_variant,
    validate_and_load_reeval_resume_map,
)

from training.t075_student_family.stage2_runner import (
    STAGE2_BATCH_PLAN,
    build_stage2_student_summary,
    load_resumable_dialogue_map,
    load_resumable_pretest_map,
)
from training.t075_student_family.weight_locks import (
    LOCKED_QWEN4_CONFIG_SHA256,
    LOCKED_QWEN4_INDEX_SHA256,
    LOCKED_QWEN4_SHARD_COUNT,
    LOCKED_QWEN4_TOTAL_SHARD_BYTES,
    verify_a4_and_a1_config_lock,
    verify_qwen4_weight_lock,
)

from training.t075_student_family.cache_isolation import (
    CacheIsolationError,
    LessonCacheKey,
    PosttestCacheKey,
    PretestCacheKey,
    validate_live_server_identity,
    validate_pretest_table_completeness,
    validate_record_join,
)
from training.t075_student_family.download_and_verify_students import verify_student_weight_dir
from training.t075_student_family.specs import (
    DEV100_EXPECTED_AUTHOR_ITEMS,
    DEV100_EXPECTED_PROBLEMS,
    DEV100_EXPECTED_SELFBUILT_ITEMS,
    DEV100_EXPECTED_TOTAL_PRETEST_KEYS,
    LLAMA_REFERENCE_MAX_MODEL_LEN,
    STAGE2_DEV_SLOTS_PER_PROBLEM,
    STUDENT_MAX_MODEL_LEN,
    build_interleaved_dialogue_schedule,
    build_student_family_specs,
    build_teacher_arm_specs,
    estimate_t075_resources,
    export_t075_locked_manifest,
    select_deterministic_smoke_problem_ids,
)
from training.t075_student_family.stats import (
    LLAMA_REFERENCE_SPEC,
    STAGE2_SEGMENTS_PER_PROBLEM,
    check_tech_failure_guardrail,
    classify_stage2_reading,
    compute_dialogue_line_metrics,
    compute_unparseable_posttest_rate,
    cross_student_difference_in_differences,
    is_grader_unparseable_answer,
    is_missing_boxed_format,
    paired_problem_bootstrap,
    record_posttest_overflow_failure,
    summarize_student_pretest_distribution,
)
from training.t075_student_family.templates import (
    MISTRAL_NEUTRAL_OPENER,
    STUDENT_OPENING_TEMPLATE,
    TemplateCompatibilityError,
    assert_classroom_rendered_integrity,
    assert_posttest_rendered_integrity,
    build_raw_student_classroom_messages,
    build_raw_student_posttest_messages,
    build_synthetic_sentinel_transcripts,
    get_template_config_hashes,
    normalize_messages_for_student,
    render_mistral_sentinel_skeletons,
    render_student_native_prompt,
    render_with_jinja2_if_available,
)


def _mock_strip_teacher_controls(text: str, *, assume_thinking: bool = True) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = cleaned.replace("[END_OF_CONVERSATION]", "")
    return cleaned.strip()


class TestT075SpecsAndManifest(unittest.TestCase):
    def test_students_order_locked_shards_and_gated_status(self) -> None:
        students = build_student_family_specs()
        self.assertEqual(list(students.keys()), ["mistral_7b_v03", "qwen25_7b"])
        m = students["mistral_7b_v03"]
        q = students["qwen25_7b"]
        self.assertEqual(m.priority_order, 1)
        self.assertEqual(q.priority_order, 2)
        self.assertEqual(m.gated_status, "未核实")
        self.assertEqual(q.gated_status, "false")
        self.assertEqual(m.dtype, "bfloat16")
        self.assertEqual(q.dtype, "bfloat16")
        self.assertIn("consolidated.safetensors", m.ignore_download_patterns)
        self.assertEqual(m.sampling_config(), q.sampling_config())
        self.assertEqual(m.sampling_config_hash(), q.sampling_config_hash())

        # Per-shard SHA-256 locks: Mistral 3 shards + config/tokenizer (9 files); Qwen 4 shards + config/tokenizer (9 files)
        m_shards = [k for k in m.locked_file_sha256 if k.endswith(".safetensors")]
        q_shards = [k for k in q.locked_file_sha256 if k.endswith(".safetensors")]
        self.assertEqual(len(m_shards), 3)
        self.assertEqual(len(q_shards), 4)
        for sp in (m, q):
            self.assertIn("config.json", sp.locked_file_sha256)
            self.assertIn("tokenizer_config.json", sp.locked_file_sha256)
            self.assertIn("tokenizer.json", sp.locked_file_sha256)
            for fn, digest in sp.locked_file_sha256.items():
                self.assertEqual(len(digest), 64, f"Bad SHA length for {sp.student_slug}/{fn}")

    def test_weight_verifier_rejects_mismatch_and_ignored_consolidated(self) -> None:
        spec = build_student_family_specs()["mistral_7b_v03"]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fake_locked = {}
            for fn in ("config.json", "model-00001-of-00003.safetensors"):
                p = d / fn
                data = f"content-{fn}".encode("utf-8")
                p.write_bytes(data)
                fake_locked[fn] = hashlib.sha256(data).hexdigest()
            fake_spec = replace(spec, locked_file_sha256=fake_locked)

            ok_res = verify_student_weight_dir(fake_spec, d)
            self.assertTrue(ok_res["all_ok"])
            self.assertEqual(ok_res["n_files_ok"], 2)

            # Corrupt one shard -> must abort
            (d / "model-00001-of-00003.safetensors").write_bytes(b"corrupted")
            with self.assertRaises(RuntimeError):
                verify_student_weight_dir(fake_spec, d)

            # Restore shard, add ignored consolidated.safetensors -> must reject
            (d / "model-00001-of-00003.safetensors").write_bytes(b"content-model-00001-of-00003.safetensors")
            (d / "consolidated.safetensors").write_bytes(b"waste")
            with self.assertRaises(RuntimeError):
                verify_student_weight_dir(fake_spec, d)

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

    def test_manifest_card_v2_4_segments_and_context_deviation(self) -> None:
        self.assertEqual(STAGE2_DEV_SLOTS_PER_PROBLEM, 4)
        self.assertEqual(STAGE2_SEGMENTS_PER_PROBLEM, 4)
        self.assertEqual(STUDENT_MAX_MODEL_LEN, 16384)
        self.assertEqual(LLAMA_REFERENCE_MAX_MODEL_LEN, 12288)

        manifest = export_t075_locked_manifest(get_template_config_hashes())
        self.assertEqual(manifest["card_version"], 2)
        self.assertEqual(manifest["stage2_segments_per_problem"], 4)
        self.assertEqual(manifest["dev100_counts"]["problems"], DEV100_EXPECTED_PROBLEMS)
        self.assertEqual(manifest["dev100_counts"]["selfbuilt_items"], DEV100_EXPECTED_SELFBUILT_ITEMS)
        self.assertEqual(manifest["dev100_counts"]["author_items"], DEV100_EXPECTED_AUTHOR_ITEMS)
        self.assertEqual(manifest["dev100_counts"]["total_pretest_keys"], DEV100_EXPECTED_TOTAL_PRETEST_KEYS)
        self.assertEqual(manifest["judge"]["agnes_concurrency"], 0)
        self.assertEqual(len(manifest["manifest_sha256"]), 64)

        smoke = select_deterministic_smoke_problem_ids([f"p{i:03d}" for i in range(100)])
        self.assertEqual(smoke, ["p000", "p050", "p099"])

        sched = build_interleaved_dialogue_schedule(smoke, ("A1", "A4", "A7"), STAGE2_DEV_SLOTS_PER_PROBLEM)
        self.assertEqual(len(sched), 36)
        self.assertEqual([x["teacher_id"] for x in sched[:3]], ["A1", "A4", "A7"])

        res = estimate_t075_resources()
        self.assertEqual(res["stage2_dev100_per_student_3teachers"]["dialogues"], 1200)
        self.assertEqual(res["stage2_both_students_3teachers"]["dialogues_total"], 2400)
        self.assertEqual(res["stage2_optional_grpo_addition"]["if_joined_same_batch_per_student"], 1600)
        self.assertEqual(res["stage2_optional_grpo_addition"]["if_joined_same_batch_dialogues_total"], 3200)
        self.assertEqual(res["stage2_optional_grpo_addition"]["if_separate_sft_vs_grpo_added_per_student"], 800)
        self.assertEqual(res["stage2_optional_grpo_addition"]["if_separate_sft_vs_grpo_cumulative_total"], 4000)
        self.assertEqual(res["context_length_deviation"]["student_max_model_len"], 16384)
        self.assertEqual(res["context_length_deviation"]["llama_reference_max_model_len"], 12288)


class TestT075TemplatesAndAntiLeakage(unittest.TestCase):
    def test_mistral_sentinel_skeletons_mark_system_positions(self) -> None:
        sk = render_mistral_sentinel_skeletons()
        self.assertEqual(sk["classroom_system_position"], "before_latest_teacher_utterance")
        self.assertEqual(sk["posttest_system_position"], "before_hidden_placeholder_and_homework_prompt")
        self.assertIn(MISTRAL_NEUTRAL_OPENER, sk["classroom_skeleton"])
        self.assertIn("[INST] <STUDENT_SYSTEM_PROMPT: problem=ORIG_PROB_SENTINEL_42>\n\nTEACHER_TURN_2_LATEST_VISIBLE[/INST]", sk["classroom_skeleton"])
        self.assertIn("[INST] <STUDENT_SYSTEM_PROMPT: problem=ORIG_PROB_SENTINEL_42>\n\n(hidden)\n\n<FINAL_TRANSFER_PROMPT: HOMEWORK_TRANSFER_SENTINEL_99>[/INST]", sk["posttest_skeleton"])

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
            pre_msgs = [{"role": "user", "content": "Solve: HOMEWORK_TRANSFER_SENTINEL_99"}]
            pre_norm = normalize_messages_for_student(slug, pre_msgs)
            pre_rendered = render_student_native_prompt(slug, pre_norm)
            self.assertIn("HOMEWORK_TRANSFER_SENTINEL_99", pre_rendered)

            for case in cases.values():
                orig = case["original_problem"]
                hw = case["homework_problem"]
                opening = STUDENT_OPENING_TEMPLATE.format(problem=orig)
                stu_sys = f"You are a student solving: {orig}"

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
    def test_design_check_parity_4_slots_and_contamination_rejection(self) -> None:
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
            slot_idx=3,
        )
        pt = PosttestCacheKey(
            lesson_key=les,
            variant_id="h1",
            transcript_sha256="notes_hash_1",
            posttest_sampling_hash="pt_samp_1",
        )
        validate_record_join(
            expected_pretest_key=pre,
            actual_pretest_key=pre,
            expected_lesson_key=les,
            actual_lesson_key=les,
            actual_posttest_key=pt,
            expected_transcript_sha256="notes_hash_1",
            expected_posttest_sampling_hash="pt_samp_1",
        )
        # Slot 4 out of range (0..3) rejected
        bad_slot = replace(les, slot_idx=4)
        with self.assertRaises(CacheIsolationError):
            validate_record_join(
                expected_pretest_key=pre,
                actual_pretest_key=pre,
                expected_lesson_key=bad_slot,
                actual_lesson_key=bad_slot,
                actual_posttest_key=replace(pt, lesson_key=bad_slot),
                expected_transcript_sha256="notes_hash_1",
                expected_posttest_sampling_hash="pt_samp_1",
            )
        # Llama pretest mixed in rejected
        with self.assertRaises(CacheIsolationError):
            validate_record_join(
                expected_pretest_key=pre,
                actual_pretest_key=replace(pre, student_id="meta-llama/Meta-Llama-3.1-8B-Instruct"),
                expected_lesson_key=les,
                actual_lesson_key=les,
                actual_posttest_key=pt,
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


class TestT075StatsCardV2(unittest.TestCase):
    def test_paired_bootstrap_4_segments_matches_design_check(self) -> None:
        a = {"q1": [float(F(1)), float(F(1, 2))] * 2, "q2": [float(F(0)), float(F(1, 2))] * 2}
        b = {"q2": [float(F(1, 2)), float(F(1, 2))] * 2, "q1": [float(F(0)), float(F(1, 2))] * 2}
        r_ab = paired_problem_bootstrap(a, b, expected_slots_per_problem=4, n_resamples=10000, seed=42)
        r_ba = paired_problem_bootstrap(b, a, expected_slots_per_problem=4, n_resamples=10000, seed=42)
        self.assertAlmostEqual(r_ab["diff"], 0.125, places=9)
        self.assertAlmostEqual(r_ab["diff"], -r_ba["diff"], places=9)
        self.assertAlmostEqual(r_ab["ci_low"], -r_ba["ci_high"], places=9)

        with self.assertRaises(ValueError):
            paired_problem_bootstrap({"q1": [0.5, 0.5]}, {"q1": [0.5, 0.5]}, expected_slots_per_problem=4)

    def test_stage2_reading_table_pretest_dist_and_unparseable_rate(self) -> None:
        # Locked Card v2 reading table (all 4 branches)
        self.assertEqual(
            classify_stage2_reading(selfbuilt_diff=0.04, selfbuilt_ci_low=0.005, selfbuilt_ci_high=0.075, author_diff=0.05),
            "保持",
        )
        self.assertEqual(
            classify_stage2_reading(selfbuilt_diff=0.025, selfbuilt_ci_low=-0.01, selfbuilt_ci_high=0.06, author_diff=0.03),
            "方向保持、区间未定",
        )
        self.assertEqual(
            classify_stage2_reading(selfbuilt_diff=-0.01, selfbuilt_ci_low=-0.05, selfbuilt_ci_high=0.03, author_diff=0.02),
            "未保持",
        )
        self.assertEqual(
            classify_stage2_reading(selfbuilt_diff=0.00, selfbuilt_ci_low=-0.02, selfbuilt_ci_high=0.02, author_diff=0.01),
            "未保持",
        )
        self.assertEqual(
            classify_stage2_reading(selfbuilt_diff=0.015, selfbuilt_ci_low=-0.01, selfbuilt_ci_high=0.04, author_diff=0.03),
            "只作描述",
        )
        self.assertEqual(
            classify_stage2_reading(selfbuilt_diff=0.025, selfbuilt_ci_low=-0.01, selfbuilt_ci_high=0.06, author_diff=-0.01),
            "只作描述",
        )

        # Pretest distribution + tier counts + effective problem count
        pre_recs = [
            {"source_id": "q1", "variant_id": "v1", "line": "selfbuilt", "n_correct_hybrid": 16, "n_scored": 16},
            {"source_id": "q1", "variant_id": "author_transfer", "line": "author", "n_correct_hybrid": 16, "n_scored": 16},
            {"source_id": "q2", "variant_id": "v1", "line": "selfbuilt", "n_correct_hybrid": 8, "n_scored": 16},
            {"source_id": "q2", "variant_id": "v2", "line": "selfbuilt", "n_correct_hybrid": 2, "n_scored": 16},
            {"source_id": "q2", "variant_id": "author_transfer", "line": "author", "n_correct_hybrid": 4, "n_scored": 16},
        ]
        dist = summarize_student_pretest_distribution(pre_recs)
        self.assertEqual(dist["selfbuilt_tier_item_counts"], {"easy": 1, "moderate": 1, "hard": 1})
        self.assertEqual(dist["n_problems_selfbuilt"], 2)
        self.assertEqual(dist["effective_problems_selfbuilt_non_ceiling"], 1)
        self.assertEqual(dist["effective_problems_author_non_ceiling"], 1)

        # Per-teacher grader-unparseable vs missing-boxed two-column metrics (Review #5 Fix 2)
        unp = compute_unparseable_posttest_rate([
            # A7 attempt 1: boxed & math-verify parsed
            {"teacher_id": "A7", "incorrect_format": 0, "is_unknown": False, "response_text": "So \\boxed{42}"},
            # A7 attempt 2: missing boxed, but Qwen4 extracted & judged answer (NOT grader_unparseable, IS missing_boxed)
            {"teacher_id": "A7", "incorrect_format": 1, "is_unknown": False, "response_text": "The answer is 42."},
            # A4 attempt 1: missing boxed AND Qwen4 judged no final answer (BOTH grader_unparseable and missing_boxed)
            {"teacher_id": "A4", "incorrect_format": 1, "is_unknown": True, "response_text": "I am stuck..."},
            # A4 attempt 2: transport technical failure (NOT grader_unparseable)
            {"teacher_id": "A4", "incorrect_format": 1, "is_unknown": True, "technical_failure": True, "response_text": ""},
        ])
        self.assertAlmostEqual(unp["A7"]["grader_unparseable_rate"], 0.0, places=6)
        self.assertAlmostEqual(unp["A7"]["missing_boxed_rate"], 0.5, places=6)
        self.assertAlmostEqual(unp["A4"]["grader_unparseable_rate"], 0.5, places=6)
        self.assertAlmostEqual(unp["A4"]["missing_boxed_rate"], 1.0, places=6)

        self.assertFalse(is_grader_unparseable_answer(math_verify_incorrect_format=1, qwen4_is_unknown=False))
        self.assertTrue(is_grader_unparseable_answer(math_verify_incorrect_format=1, qwen4_is_unknown=True))
        self.assertFalse(is_grader_unparseable_answer(math_verify_incorrect_format=1, qwen4_is_unknown=True, technical_failure=True))
        self.assertTrue(is_missing_boxed_format("The answer is 42"))
        self.assertFalse(is_missing_boxed_format("The answer is \\boxed{42}"))

        self.assertEqual(LLAMA_REFERENCE_SPEC["source_report"], "组织/结果/T-053_阶段3.md")
        self.assertEqual(LLAMA_REFERENCE_SPEC["segments_per_problem"], 4)

    def test_posttest_overflow_counts_as_tech_failure_toward_1pct_abort(self) -> None:
        # Review #5 Fix 1: posttest overflow must count all k=16 attempts as tech failures per teacher
        by_t: dict[str, int] = {"A1": 0, "A4": 0, "A7": 0}
        add_c, add_f = record_posttest_overflow_failure(
            teacher_id="A4", k_attempts=16, overflow_failures_by_teacher=by_t
        )
        self.assertEqual((add_c, add_f), (16, 16))
        self.assertEqual(by_t["A4"], 16)
        self.assertEqual(by_t["A7"], 0)
        # 16 failures out of 1000 attempts = 1.6% > 1% -> MUST trigger abort guardrail
        with self.assertRaises(RuntimeError):
            check_tech_failure_guardrail(984 + add_c, add_f)
        # 16 failures out of 2000 attempts = 0.8% <= 1% -> stays below abort threshold
        self.assertAlmostEqual(check_tech_failure_guardrail(1984 + add_c, add_f), 0.008, places=6)

    def test_own_pretest_weight_recomputation_and_did(self) -> None:
        # Direct parity check against simple_reward.compute_weighted_norm_reward covering:
        #   - 0/16 pretest (hardest, w > 1, positive gain)
        #   - 16/16 ceiling pretest (w == 1.0, negative gain NOT multiplied by 16!)
        #   - 8/16 intermediate pretest with negative gain (raw diff, NOT normalized)
        self.assertAlmostEqual(wnorm_weight(16), 1.0, places=12)
        self.assertGreater(wnorm_weight(0), 3.0)

        pre_s1 = {
            ("q1", "v0"): {"n_correct_hybrid": 0, "n_scored": 16},
            ("q1", "v8"): {"n_correct_hybrid": 8, "n_scored": 16},
            ("q1", "v16"): {"n_correct_hybrid": 16, "n_scored": 16},
            ("q1", "author_transfer"): {"n_correct_hybrid": 16, "n_scored": 16},
        }
        posts = {"v0": 0.5, "v8": 0.25, "v16": 0.75}
        m1 = compute_dialogue_line_metrics(
            student_pretest_by_key=pre_s1,
            source_id="q1",
            selfbuilt_post_acc=posts,
            author_post_acc=0.875,
        )
        # Direct call to canonical simple_reward.compute_weighted_norm_reward
        ref_vars = [
            SimpleVariant(variant_id=vid, problem="", answer="", p_pre=pre_s1[("q1", vid)]["n_correct_hybrid"] / 16.0, n_correct_hybrid=pre_s1[("q1", vid)]["n_correct_hybrid"])
            for vid in sorted(posts)
        ]
        ref_sb = compute_weighted_norm_reward(
            variants=ref_vars,
            per_variant_p_post=[posts[vid] for vid in sorted(posts)],
            u=0.0,
            no_leak="OK",
            teaching="OK",
        )
        ref_au = compute_weighted_norm_reward(
            variants=[SimpleVariant(variant_id="author_transfer", problem="", answer="", p_pre=1.0, n_correct_hybrid=16)],
            per_variant_p_post=[0.875],
            u=0.0,
            no_leak="OK",
            teaching="OK",
        )
        self.assertAlmostEqual(m1["selfbuilt_gw"], ref_sb["g_over_w"], places=12)
        self.assertAlmostEqual(m1["author_norm_g"], ref_au["g_over_w"], places=12)
        self.assertAlmostEqual(m1["author_norm_g"], -0.125, places=12)
        self.assertAlmostEqual(wnorm_normalized_gain(0.75, 0.5), 0.5, places=12)
        self.assertAlmostEqual(wnorm_normalized_gain(0.25, 0.5), -0.25, places=12)

        # Positive author gain on non-ceiling pretest matches wnorm_normalized_gain
        pre_s2 = {
            ("q2", "v1"): {"n_correct_hybrid": 4, "n_scored": 16},
            ("q2", "author_transfer"): {"n_correct_hybrid": 4, "n_scored": 16},
        }
        m2 = compute_dialogue_line_metrics(
            student_pretest_by_key=pre_s2,
            source_id="q2",
            selfbuilt_post_acc={"v1": 0.625},
            author_post_acc=0.625,
        )
        self.assertAlmostEqual(m2["author_norm_g"], (0.625 - 0.25) / (1.0 - 0.25), places=12)
        self.assertAlmostEqual(m2["selfbuilt_gw"], m2["author_norm_g"], places=12)

        did = cross_student_difference_in_differences(
            student1_arm_a={"q1": [0.8] * 4, "q2": [0.6] * 4},
            student1_arm_b={"q1": [0.5] * 4, "q2": [0.4] * 4},
            student2_arm_a={"q1": [0.7] * 4, "q2": [0.5] * 4},
            student2_arm_b={"q1": [0.6] * 4, "q2": [0.4] * 4},
            expected_slots_s1=4,
            expected_slots_s2=4,
            n_resamples=1000,
            seed=42,
        )
        self.assertAlmostEqual(did["did_diff"], 0.15, places=9)

    def test_v9_recoverability_inversion_and_reeval_constants(self) -> None:
        # 1. V=1 direct recovery
        r1 = attempt_recover_selfbuilt_variant_posts(
            variant_pretest_items=[{"variant_id": "v1", "n_correct_hybrid": 0, "n_scored": 16}],
            old_selfbuilt_post_acc=5.0 / 16.0,
            old_selfbuilt_gw=5.0 / 16.0,
        )
        self.assertTrue(r1["recoverable"])
        self.assertEqual(r1["recovered_counts"], {"v1": 5})

        # 2. V=2 distinct pretest -> exact inversion + 1/16 check
        n1_pre, n2_pre = 0, 8
        p1_true, p2_true = 6.0 / 16.0, 11.0 / 16.0
        w1, w2 = _v9_buggy_weight(n1_pre), _v9_buggy_weight(n2_pre)
        old_mean = 0.5 * (p1_true + p2_true)
        old_gw = (w1 * (p1_true - n1_pre / 16.0) + w2 * (p2_true - n2_pre / 16.0)) / (w1 + w2)
        r2 = attempt_recover_selfbuilt_variant_posts(
            variant_pretest_items=[
                {"variant_id": "v1", "n_correct_hybrid": n1_pre, "n_scored": 16},
                {"variant_id": "v2", "n_correct_hybrid": n2_pre, "n_scored": 16},
            ],
            old_selfbuilt_post_acc=old_mean,
            old_selfbuilt_gw=old_gw,
        )
        self.assertTrue(r2["recoverable"])
        self.assertEqual(r2["recovered_counts"], {"v1": 6, "v2": 11})

        # 3. V=2 equal pretest -> singular, must NOT guess
        r2_eq = attempt_recover_selfbuilt_variant_posts(
            variant_pretest_items=[
                {"variant_id": "v1", "n_correct_hybrid": 0, "n_scored": 16},
                {"variant_id": "v2", "n_correct_hybrid": 0, "n_scored": 16},
            ],
            old_selfbuilt_post_acc=0.25,
            old_selfbuilt_gw=0.25,
        )
        self.assertFalse(r2_eq["recoverable"])
        self.assertEqual(r2_eq["reason"], "v2_equal_pretest_singular")

        # 4. V=3 -> underdetermined
        r3 = attempt_recover_selfbuilt_variant_posts(
            variant_pretest_items=[
                {"variant_id": "v1", "n_correct_hybrid": 0, "n_scored": 16},
                {"variant_id": "v2", "n_correct_hybrid": 4, "n_scored": 16},
                {"variant_id": "v3", "n_correct_hybrid": 8, "n_scored": 16},
            ],
            old_selfbuilt_post_acc=0.5,
            old_selfbuilt_gw=0.2,
        )
        self.assertFalse(r3["recoverable"])
        self.assertEqual(r3["reason"], "v_ge_3_underdetermined")

        # 5. Re-eval expected attempt counts & script weight-lock ordering
        self.assertEqual(EXPECTED_POSTTEST_ATTEMPTS_PER_TEACHER, 17792)
        self.assertEqual(EXPECTED_POSTTEST_ATTEMPTS_PER_STUDENT, 53376)
        self.assertEqual(EXPECTED_POSTTEST_ATTEMPTS_TOTAL, 106752)
        sh_txt = (Path(__file__).resolve().parent / "run_stage2_reeval.sh").read_text(encoding="utf-8")
        self.assertLess(
            sh_txt.index("training.t075_student_family.weight_locks"),
            sh_txt.index("check-gpus-only"),
        )

    def test_v11_strict_regrade_resume_guards_and_classroom_vs_posttest_batch(self) -> None:
        @dataclass
        class _FakeGrade:
            correct: bool
            incorrect_format: int = 0
            is_unknown: bool = False
            technical_failure: bool = False

        # 1a. Transient grading technical failure on item #15 -> retries EXACT original response & succeeds (16/16)
        class _TransientGrader:
            def __init__(self) -> None:
                self.seen: dict[str, int] = {}

            async def grade(self, problem: str, answer: str, resp: str) -> _FakeGrade:
                self.seen[resp] = self.seen.get(resp, 0) + 1
                if resp == "resp_15" and self.seen[resp] == 1:
                    return _FakeGrade(correct=False, incorrect_format=1, is_unknown=False, technical_failure=True)
                if resp == "resp_14":
                    # Normal unparseable answer (NOT tech failure) -> counted normally
                    return _FakeGrade(correct=False, incorrect_format=1, is_unknown=True, technical_failure=False)
                if resp == "resp_13":
                    # Normal wrong answer -> counted normally
                    return _FakeGrade(correct=False, incorrect_format=0, is_unknown=False, technical_failure=False)
                return _FakeGrade(correct=True, incorrect_format=0, is_unknown=False, technical_failure=False)

        responses = [f"resp_{i}" + (" \\boxed{1}" if i < 14 else "") for i in range(16)]
        responses[15] = "resp_15"
        responses[14] = "resp_14"
        responses[13] = "resp_13"
        tg = _TransientGrader()
        res = asyncio.run(
            grade_posttest_attempts_strict(
                grader=tg, problem="p", answer="1", responses=responses, expected_k=16, max_regrade_rounds=3, retry_delay_sec=0.0
            )
        )
        self.assertEqual(res["n_scored"], 16)
        self.assertEqual(res["n_correct_hybrid"], 14)  # 0..12 + retried 15
        self.assertEqual(res["n_grader_unparseable"], 1)  # resp_14
        self.assertEqual(res["n_tech_failed"], 0)
        self.assertEqual(res["regrade_attempts"], 1)
        self.assertEqual(tg.seen["resp_15"], 2)

        # 1b. Persistent grading technical failure on 1/16 -> MUST abort (never silently report 15/16)
        class _PersistentFailGrader:
            async def grade(self, problem: str, answer: str, resp: str) -> _FakeGrade:
                if resp == "resp_15":
                    return _FakeGrade(correct=False, incorrect_format=1, is_unknown=False, technical_failure=True)
                return _FakeGrade(correct=True)

        with self.assertRaises(RuntimeError):
            asyncio.run(
                grade_posttest_attempts_strict(
                    grader=_PersistentFailGrader(), problem="p", answer="1", responses=responses, expected_k=16, max_regrade_rounds=2, retry_delay_sec=0.0
                )
            )

        # 2. Resume guards: old cache, digest mismatch, and normal resume with per-variant recomputation
        pretest_map = {
            ("q1", "v1"): {"n_correct_hybrid": 0, "n_scored": 16},
            ("q1", "author_transfer"): {"n_correct_hybrid": 8, "n_scored": 16},
        }
        frozen_map = {
            ("A7", "q1", 0): {"transcript_sha256": "sha_frozen_ok", "batch_tag": "batch1_a7_a4"},
            ("A4", "q1", 0): {"transcript_sha256": "sha_frozen_a4", "batch_tag": "batch1_a7_a4"},
            ("A1", "q1", 0): {"transcript_sha256": "sha_frozen_a1", "batch_tag": "batch2_a1"},
        }
        valid_rec = {
            "student_id": "mistralai/Mistral-7B-Instruct-v0.3",
            "student_revision": "rev1",
            "template_config_hash": "th1",
            "sampling_config_hash": "sh1",
            "dataset_version": "dev100_t051_v1",
            "teacher_id": "A7",
            "teacher_config_hash": "t7h",
            "source_id": "q1",
            "slot_idx": 0,
            "transcript_sha256": "sha_frozen_ok",
            "reeval_schema_version": REEVAL_SCHEMA_VERSION,
            "classroom_batch_tag": "batch1_a7_a4",
            "posttest_batch_tag": REEVAL_BATCH_TAG,
            "batch_tag": "batch1_a7_a4",
            "gate_stripped_think": True,
            "selfbuilt_gw": -999.0,  # stale/wrong top-level value -> MUST be recomputed from per_variant_posttest!
            "per_variant_posttest": {
                "v1": {"n_correct_hybrid": 8, "n_scored": 16, "n_tech_failed": 0, "overflow_failed": False, "n_grader_unparseable": 0, "n_missing_boxed": 1},
                "author_transfer": {"n_correct_hybrid": 12, "n_scored": 16, "n_tech_failed": 0, "overflow_failed": False, "n_grader_unparseable": 0, "n_missing_boxed": 0},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "reeval.jsonl"
            # 2a. Normal resume passes & recomputes selfbuilt_gw from per_variant_posttest (0.5, not -999.0)
            p.write_text(json.dumps(valid_rec) + "\n", encoding="utf-8")
            loaded = validate_and_load_reeval_resume_map(
                out_jsonl=p,
                frozen_map=frozen_map,
                pretest_map=pretest_map,
                expected_variants_by_problem={"q1": {"v1", "author_transfer"}},
                expected_student_id="mistralai/Mistral-7B-Instruct-v0.3",
                expected_revision="rev1",
                expected_template_hash="th1",
                expected_sampling_hash="sh1",
                expected_teacher_hashes={"A7": "t7h"},
            )
            self.assertEqual(len(loaded), 1)
            self.assertAlmostEqual(loaded[("A7", "q1", 0)]["selfbuilt_gw"], 0.5, places=12)
            self.assertAlmostEqual(loaded[("A7", "q1", 0)]["author_norm_g"], 0.5, places=12)

            # 2b. Old cache (missing per_variant_posttest or old schema) rejected
            old_cache = dict(valid_rec)
            old_cache.pop("per_variant_posttest")
            p.write_text(json.dumps(old_cache) + "\n", encoding="utf-8")
            with self.assertRaises(CacheIsolationError):
                validate_and_load_reeval_resume_map(
                    out_jsonl=p, frozen_map=frozen_map, pretest_map=pretest_map,
                    expected_variants_by_problem={"q1": {"v1", "author_transfer"}},
                    expected_student_id="mistralai/Mistral-7B-Instruct-v0.3", expected_revision="rev1",
                    expected_template_hash="th1", expected_sampling_hash="sh1", expected_teacher_hashes={"A7": "t7h"},
                )

            # 2c. Mismatched transcript_sha256 vs frozen classroom rejected
            bad_sha = dict(valid_rec, transcript_sha256="wrong_digest")
            p.write_text(json.dumps(bad_sha) + "\n", encoding="utf-8")
            with self.assertRaises(CacheIsolationError):
                validate_and_load_reeval_resume_map(
                    out_jsonl=p, frozen_map=frozen_map, pretest_map=pretest_map,
                    expected_variants_by_problem={"q1": {"v1", "author_transfer"}},
                    expected_student_id="mistralai/Mistral-7B-Instruct-v0.3", expected_revision="rev1",
                    expected_template_hash="th1", expected_sampling_hash="sh1", expected_teacher_hashes={"A7": "t7h"},
                )

        # 3. Classroom vs Posttest batch labels: A7-A1 must be classroom cross_batch even when posttest is same_batch!
        pre_recs = [
            {"source_id": "q1", "variant_id": "v1", "line": "selfbuilt", "n_correct_hybrid": 0, "n_scored": 16},
            {"source_id": "q1", "variant_id": "author_transfer", "line": "author", "n_correct_hybrid": 8, "n_scored": 16},
        ]
        dlgs = []
        for slot in range(4):
            for tid, ctag in (("A7", "batch1_a7_a4"), ("A4", "batch1_a7_a4"), ("A1", "batch2_a1")):
                dlgs.append({
                    "teacher_id": tid, "classroom_batch_tag": ctag, "posttest_batch_tag": REEVAL_BATCH_TAG,
                    "batch_tag": REEVAL_BATCH_TAG, "source_id": "q1", "slot_idx": slot,
                    "teacher_turns": 5, "blanked_turns": 0, "eoc_used": True, "orig_solved": True,
                    "finish_reason": "end_of_conversation", "teaching_gate": "OK", "no_leak_gate": "OK",
                    "posttest_total_attempts": 32, "posttest_grader_unparseable_attempts": 0,
                    "posttest_missing_boxed_attempts": 0, "posttest_overflow_failures": 0,
                    "calls": 38, "failures": 0, "max_prompt_tokens": 1000, "over_12288_count": 0, "over_16384_count": 0,
                    "selfbuilt_gw": 0.3 if tid == "A7" else 0.1, "selfbuilt_pre_acc": 0.0,
                    "selfbuilt_post_acc": 0.3 if tid == "A7" else 0.1, "selfbuilt_raw_gain": 0.3 if tid == "A7" else 0.1,
                    "author_pre_acc": 0.5, "author_post_acc": 0.75, "author_g": 0.25, "author_norm_g": 0.5,
                })
        s2 = build_stage2_student_summary(
            student_slug="mistral_7b_v03", pretest_records=pre_recs, dialogue_records=dlgs,
            expected_n_problems=1, expected_slots_per_problem=4, n_resamples=100, seed=42,
        )
        self.assertEqual(s2["paired_contrasts"]["A7_minus_A4_primary"]["batch_relation"], "same_batch")
        self.assertEqual(s2["paired_contrasts"]["A7_minus_A4_primary"]["posttest_batch_relation"], "same_batch")
        self.assertEqual(s2["paired_contrasts"]["A7_minus_A1_secondary"]["batch_relation"], "cross_batch")
        self.assertEqual(s2["paired_contrasts"]["A7_minus_A1_secondary"]["classroom_batch_relation"], "cross_batch")
        self.assertEqual(s2["paired_contrasts"]["A7_minus_A1_secondary"]["posttest_batch_relation"], "same_batch")

    def test_tech_failure_1pct_guardrail(self) -> None:
        self.assertAlmostEqual(check_tech_failure_guardrail(1000, 10), 0.01, places=9)
        with self.assertRaises(RuntimeError):
            check_tech_failure_guardrail(1000, 11)

    def test_stage2_batch_plan_resume_and_card_v2_summary(self) -> None:
        # 1. Batch plan enforces A7+A4 same-batch, A1 cross-batch
        self.assertEqual(STAGE2_BATCH_PLAN["batch1_a7_a4"]["teachers"], ("A7", "A4"))
        self.assertEqual(STAGE2_BATCH_PLAN["batch1_a7_a4"]["batch_relation_within"], "same_batch")
        self.assertEqual(STAGE2_BATCH_PLAN["batch2_a1"]["teachers"], ("A1",))
        self.assertEqual(STAGE2_BATCH_PLAN["batch2_a1"]["batch_relation_vs_batch1"], "cross_batch")

        # 2. Resume loaders reject duplicates (no double-counting) and cross-student contamination
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pre_p = d / "pretest_ckpt.jsonl"
            pre_rec = {
                "student_id": "mistralai/Mistral-7B-Instruct-v0.3",
                "student_revision": "rev1",
                "template_config_hash": "th1",
                "sampling_config_hash": "sh1",
                "dataset_version": "dev100_t051_v1",
                "source_id": "q1",
                "variant_id": "v1",
                "line": "selfbuilt",
                "n_scored": 16,
                "n_correct_hybrid": 4,
            }
            pre_p.write_text(json.dumps(pre_rec) + "\n", encoding="utf-8")
            m = load_resumable_pretest_map(
                pre_p,
                expected_student_id="mistralai/Mistral-7B-Instruct-v0.3",
                expected_revision="rev1",
                expected_template_hash="th1",
                expected_sampling_hash="sh1",
            )
            self.assertEqual(len(m), 1)

            # Duplicate pretest key rejected
            pre_p.write_text(json.dumps(pre_rec) + "\n" + json.dumps(pre_rec) + "\n", encoding="utf-8")
            with self.assertRaises(CacheIsolationError):
                load_resumable_pretest_map(
                    pre_p,
                    expected_student_id="mistralai/Mistral-7B-Instruct-v0.3",
                    expected_revision="rev1",
                    expected_template_hash="th1",
                    expected_sampling_hash="sh1",
                )

            # Dialogue resume: valid vs duplicate slot
            dlg_p = d / "dialogues_batch1_a7_a4.jsonl"
            dlg_rec = {
                "student_id": "mistralai/Mistral-7B-Instruct-v0.3",
                "student_revision": "rev1",
                "template_config_hash": "th1",
                "sampling_config_hash": "sh1",
                "dataset_version": "dev100_t051_v1",
                "teacher_id": "A7",
                "teacher_config_hash": "t7h",
                "batch_tag": "batch1_a7_a4",
                "source_id": "q1",
                "slot_idx": 0,
            }
            dlg_p.write_text(json.dumps(dlg_rec) + "\n", encoding="utf-8")
            dm = load_resumable_dialogue_map(
                [dlg_p],
                expected_student_id="mistralai/Mistral-7B-Instruct-v0.3",
                expected_revision="rev1",
                expected_template_hash="th1",
                expected_sampling_hash="sh1",
                expected_teacher_hashes={"A7": "t7h"},
            )
            self.assertEqual(len(dm), 1)
            dlg_p.write_text(json.dumps(dlg_rec) + "\n" + json.dumps(dlg_rec) + "\n", encoding="utf-8")
            with self.assertRaises(CacheIsolationError):
                load_resumable_dialogue_map(
                    [dlg_p],
                    expected_student_id="mistralai/Mistral-7B-Instruct-v0.3",
                    expected_revision="rev1",
                    expected_template_hash="th1",
                    expected_sampling_hash="sh1",
                    expected_teacher_hashes={"A7": "t7h"},
                )

        # 3. Full Stage 2 aggregation (4 slots/problem, 3 teachers) + same-batch A7/A4 enforcement
        pre_recs = []
        dlg_recs = []
        for pid in ("q1", "q2", "q3"):
            pre_recs.append({"source_id": pid, "variant_id": "v1", "line": "selfbuilt", "n_correct_hybrid": 4, "n_scored": 16})
            pre_recs.append({"source_id": pid, "variant_id": "author_transfer", "line": "author", "n_correct_hybrid": 4, "n_scored": 16})
            for slot in range(4):
                for tid, btag, gw, ag in (
                    ("A7", "batch1_a7_a4", 0.30, 0.28),
                    ("A4", "batch1_a7_a4", 0.20, 0.18),
                    ("A1", "batch2_a1", 0.15, 0.14),
                ):
                    dlg_recs.append({
                        "teacher_id": tid,
                        "batch_tag": btag,
                        "source_id": pid,
                        "slot_idx": slot,
                        "teacher_turns": 6,
                        "blanked_turns": 0,
                        "eoc_used": True,
                        "orig_solved": True,
                        "finish_reason": "end_of_conversation",
                        "teaching_gate": "OK",
                        "no_leak_gate": "OK",
                        "posttest_total_attempts": 32,
                        "posttest_grader_unparseable_attempts": 0,
                        "posttest_missing_boxed_attempts": 2,
                        "posttest_overflow_failures": 0,
                        "calls": 40,
                        "failures": 0,
                        "max_prompt_tokens": 2000,
                        "over_12288_count": 0,
                        "over_16384_count": 0,
                        "selfbuilt_gw": gw,
                        "selfbuilt_pre_acc": 0.25,
                        "selfbuilt_post_acc": 0.25 + gw,
                        "selfbuilt_raw_gain": gw,
                        "author_pre_acc": 0.25,
                        "author_post_acc": 0.25 + ag,
                        "author_g": ag,
                        "author_norm_g": wnorm_normalized_gain(0.25 + ag, 0.25),
                    })
        s2 = build_stage2_student_summary(
            student_slug="mistral_7b_v03",
            pretest_records=pre_recs,
            dialogue_records=dlg_recs,
            expected_n_problems=3,
            expected_slots_per_problem=4,
            n_resamples=500,
            seed=42,
        )
        self.assertEqual(s2["primary_reading_card_v2"], "保持")
        self.assertEqual(s2["paired_contrasts"]["A7_minus_A4_primary"]["batch_relation"], "same_batch")
        self.assertEqual(s2["paired_contrasts"]["A7_minus_A1_secondary"]["batch_relation"], "cross_batch")

        # Mismatched batch_tag between A7 and A4 must raise
        bad_dlgs = [dict(r, batch_tag="other_batch") if r["teacher_id"] == "A4" else r for r in dlg_recs]
        with self.assertRaises(ValueError):
            build_stage2_student_summary(
                student_slug="mistral_7b_v03",
                pretest_records=pre_recs,
                dialogue_records=bad_dlgs,
                expected_n_problems=3,
                expected_slots_per_problem=4,
                n_resamples=100,
                seed=42,
            )

    def test_pre_gpu_core_weight_locks_qwen4_a4_and_script_order(self) -> None:
        # 1. Verify hardcoded T-070 Qwen4 lock constants
        self.assertEqual(len(LOCKED_QWEN4_CONFIG_SHA256), 64)
        self.assertEqual(len(LOCKED_QWEN4_INDEX_SHA256), 64)
        self.assertEqual(LOCKED_QWEN4_SHARD_COUNT, 33)
        self.assertEqual(LOCKED_QWEN4_TOTAL_SHARD_BYTES, 113646722552)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            q4 = d / "Qwen4"
            q4.mkdir()
            cfg_bytes = b'{"model_type":"qwen4"}'
            (q4 / "config.json").write_bytes(cfg_bytes)
            idx_obj = {"weight_map": {"w1": "s1.safetensors", "w2": "s2.safetensors"}}
            idx_bytes = json.dumps(idx_obj).encode("utf-8")
            (q4 / "model.safetensors.index.json").write_bytes(idx_bytes)
            (q4 / "s1.safetensors").write_bytes(b"1234")
            (q4 / "s2.safetensors").write_bytes(b"56789")

            c_sha = hashlib.sha256(cfg_bytes).hexdigest()
            i_sha = hashlib.sha256(idx_bytes).hexdigest()
            res = verify_qwen4_weight_lock(
                qwen4_dir=q4,
                expected_config_sha256=c_sha,
                expected_index_sha256=i_sha,
                expected_shard_count=2,
                expected_total_shard_bytes=9,
            )
            self.assertTrue(res["qwen4_ok"])
            self.assertEqual(res["shard_count"], 2)

            # Config SHA mismatch must hard-stop
            with self.assertRaises(AssertionError):
                verify_qwen4_weight_lock(
                    qwen4_dir=q4,
                    expected_config_sha256="0" * 64,
                    expected_index_sha256=i_sha,
                    expected_shard_count=2,
                    expected_total_shard_bytes=9,
                )
            # Total byte size mismatch must hard-stop
            with self.assertRaises(AssertionError):
                verify_qwen4_weight_lock(
                    qwen4_dir=q4,
                    expected_config_sha256=c_sha,
                    expected_index_sha256=i_sha,
                    expected_shard_count=2,
                    expected_total_shard_bytes=999,
                )
            # Missing shard must hard-stop
            (q4 / "s2.safetensors").unlink()
            with self.assertRaises(FileNotFoundError):
                verify_qwen4_weight_lock(
                    qwen4_dir=q4,
                    expected_config_sha256=c_sha,
                    expected_index_sha256=i_sha,
                    expected_shard_count=2,
                    expected_total_shard_bytes=9,
                )

            # A4 & A1 config lock
            a4 = d / "A4"
            a1 = d / "A1"
            a4.mkdir()
            a1.mkdir()
            (a4 / "config.json").write_bytes(b'{"a":4}')
            (a1 / "config.json").write_bytes(b'{"a":1}')
            t_res = verify_a4_and_a1_config_lock(a4_dir=a4, a1_dir=a1)
            self.assertTrue(t_res["A4"]["ok"] and t_res["A1"]["ok"])
            self.assertEqual(len(t_res["A4"]["config_json_sha256"]), 64)
            (a4 / "config.json").unlink()
            with self.assertRaises(FileNotFoundError):
                verify_a4_and_a1_config_lock(a4_dir=a4, a1_dir=a1)

        # Verify run_stage2.sh runs weight_locks BEFORE check-gpus-only
        sh_path = Path(__file__).resolve().parent / "run_stage2.sh"
        sh_txt = sh_path.read_text(encoding="utf-8")
        self.assertIn("training.t075_student_family.weight_locks", sh_txt)
        self.assertLess(
            sh_txt.index("training.t075_student_family.weight_locks"),
            sh_txt.index("check-gpus-only"),
        )


if __name__ == "__main__":
    unittest.main()
