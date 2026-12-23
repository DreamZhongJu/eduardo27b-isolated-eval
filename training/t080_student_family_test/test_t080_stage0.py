"""T-080 Stage 0 Rework 2 comprehensive unit, byte-for-byte parity & 18-segment E2E tests (0 GPU, 0 real calls)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import types
import unittest


def _ensure_cpu_host_optional_stubs() -> None:
    """Stub unrelated openai/eduardo imports ONLY on bare CPU hosts (e.g., cu04).

    On Pro 5000 (where real eduardo & openai are installed), this is a complete no-op.
    """
    try:
        import training.routeA_reward.simple_reward  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    if "openai" not in sys.modules:
        oa = types.ModuleType("openai")
        for attr in (
            "AsyncClient",
            "AsyncOpenAI",
            "APITimeoutError",
            "APIConnectionError",
            "RateLimitError",
            "InternalServerError",
            "APIStatusError",
        ):
            setattr(oa, attr, type(attr, (Exception,), {}))
        sys.modules["openai"] = oa
    if "eduardo" not in sys.modules:
        class _DummyMod(types.ModuleType):
            def __getattr__(self, name: str):
                return None

        ed = _DummyMod("eduardo")
        ed_m = _DummyMod("eduardo.metrics")
        ed_u = _DummyMod("eduardo.utils")
        ed_u.grade_math_answer = lambda resp, ans: {"acc": (f"\\boxed{{{ans}}}" in str(resp or "")), "incorrect_format": 0}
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
from training.routeA_reward.stage2_dev_sim import END_OF_CONVERSATION
from training.t075_student_family.cache_isolation import CacheIsolationError
from training.t075_student_family.templates import (
    STUDENT_OPENING_TEMPLATE,
    get_template_config_hashes,
)
from training.t080_student_family_test.parity_check import (
    DeterministicPassthroughTokenizer,
    RecordingFakeOpenAIClient,
    run_byte_for_byte_parity_matrix,
)
from training.t080_student_family_test.archive_sync import (
    ArchiveSyncError,
    archive_dir_with_sha256,
    restore_dir_from_archive_if_missing,
)
from training.t080_student_family_test.preflight import (
    PreflightGateError,
    check_disk_free_gib,
    check_gpus_idle,
    check_grading_packages,
    check_official_constructors_and_tokenizers,
    check_shm_free_gib,
    check_student_weight_hashes,
    parse_quota_s_free_gib,
)
from training.t080_student_family_test.runner import (
    DEFAULT_CONCURRENCY,
    build_frozen_expected_manifest,
    build_official_qwen4_judges,
    check_t080_tech_failure_guardrail,
    resolve_mode_metadata,
    run_batch_async,
    run_offline_recompute_from_manifest,
    run_pretest_async,
)
from training.t080_student_family_test.scoring import (
    build_per_variant_record,
    compute_dialogue_metrics_from_counts,
    compute_worst_case_sensitivity_bound,
)
from training.t080_student_family_test.stage2_summary import (
    FORBIDDEN_SINGLE_STUDENT_SCORE_KEYS,
    UnresolvedIncidentError,
    build_tech_only_receipt,
    load_unresolved_incidents,
    run_combined_stage2_summary,
    verify_test500_dataset_pre_gpu,
)
from training.t080_student_family_test.specs import (
    DATASET_VERSION_DEV100_YELLOW,
    FULL_TEST_COUNTS,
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
    audit_transcript_teacher_hits,
    build_and_audit_student_classroom_payload,
    build_and_audit_student_posttest_payload,
    get_real_strip_teacher_controls,
    scan_teacher_outbound_text,
)


class TestT080ByteForByteParity(unittest.TestCase):
    """Inbox #7 item 2: byte-for-byte parity calling REAL T-075 _run_rollout_phase_async across 3x2x6=36 cells."""

    def test_byte_for_byte_real_t075_vs_t080_36_cells(self) -> None:
        res = asyncio.run(run_byte_for_byte_parity_matrix())
        self.assertEqual(res["status"], "PARITY_OK")
        self.assertEqual(res["reference"], "t075_student_family.stage2_runner._run_rollout_phase_async")
        self.assertEqual(res["mismatches"], 0)
        self.assertEqual(res["pairs_covered"], 6)
        self.assertEqual(res["scenarios_covered"], 7)
        self.assertEqual(res["matrix_cells_verified"], 42)
        self.assertGreater(res["requests_compared"], 700)
        self.assertEqual(res["ref_matrix_sha256"], res["t080_matrix_sha256"])

    def test_min_denominator_stop_guardrail_three_cases(self) -> None:
        """Inbox #7 item 1: (1) 1 fail in seg 1 does not stop; (2) resume continues; (3) >1% & >10 stops."""
        # Direct boundary checks: max(10, total * 1%)
        self.assertAlmostEqual(check_t080_tech_failure_guardrail(32, 1), 1 / 32)
        self.assertAlmostEqual(check_t080_tech_failure_guardrail(1000, 10), 0.01)
        with self.assertRaises(RuntimeError):
            check_t080_tech_failure_guardrail(1000, 11)
        with self.assertRaises(RuntimeError):
            check_t080_tech_failure_guardrail(2000, 21)

        # End-to-end check: seg 1 has 1 empty_reply failure -> does NOT stop; resume finishes remaining 2 segs
        probs = [
            {
                "source_id": f"g_p{i}",
                "problem": "Solve 2x = 84",
                "answer": "42",
                "selfbuilt_variants": [
                    {"variant_id": "easy", "tier": "easy", "problem": "e", "answer": "42", "old_p_pre": 0.5, "old_n_correct": 8}
                ],
                "author_variant": {"problem": "a", "answer": "42", "old_p_pre": 0.25},
            }
            for i in range(3)
        ]
        tok = DeterministicPassthroughTokenizer("g")
        s_cli = RecordingFakeOpenAIClient(scenario="early_eoc", role="student")
        q_cli = RecordingFakeOpenAIClient(scenario="early_eoc", role="qwen4")
        grader, gate_judge = build_official_qwen4_judges(
            qwen4_client=q_cli, qwen4_model_name="qwen4-35b-a3b", semaphore_size=DEFAULT_CONCURRENCY
        )
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            asyncio.run(
                run_pretest_async(
                    mode="dev_smoke",
                    allow_red_zone_test=False,
                    student_slug="qwen25_7b",
                    problems=probs,
                    out_dir=d / "pre",
                    student_clients=[s_cli],
                    student_model_name="Qwen/Qwen2.5-7B-Instruct",
                    grader=grader,
                    concurrency=1,
                )
            )
            # Run 1: slot 0 fails with empty_reply (1 failure / 32 attempts) -> MUST NOT STOP!
            t_fail = RecordingFakeOpenAIClient(scenario="empty_reply", role="tutor")
            r1 = asyncio.run(
                run_batch_async(
                    mode="dev_smoke",
                    allow_red_zone_test=False,
                    student_slug="qwen25_7b",
                    teacher_ids=("A7",),
                    batch_tag="guard_b",
                    problems=probs,
                    pretest_ckpt_path=d / "pre/pretest_ckpt.jsonl",
                    out_dir=d / "bat",
                    teacher_clients_by_id={"A7": [(t_fail, "m")]},
                    teacher_tokenizers_by_id={"A7": tok},
                    student_clients=[s_cli],
                    student_tokenizer=tok,
                    student_model_name="Qwen/Qwen2.5-7B-Instruct",
                    grader=grader,
                    gate_judge=gate_judge,
                    concurrency=1,
                    max_slots=1,
                )
            )
            self.assertEqual(r1["completed_total"], 1)
            self.assertEqual(r1["arm_failures"]["A7"], 1)
            self.assertEqual(r1["arm_attempts"]["A7"], 32)

            # Run 2: resume with healthy tutor -> MUST continue and complete all 3 slots!
            t_ok = RecordingFakeOpenAIClient(scenario="early_eoc", role="tutor")
            r2 = asyncio.run(
                run_batch_async(
                    mode="dev_smoke",
                    allow_red_zone_test=False,
                    student_slug="qwen25_7b",
                    teacher_ids=("A7",),
                    batch_tag="guard_b",
                    problems=probs,
                    pretest_ckpt_path=d / "pre/pretest_ckpt.jsonl",
                    out_dir=d / "bat",
                    teacher_clients_by_id={"A7": [(t_ok, "m")]},
                    teacher_tokenizers_by_id={"A7": tok},
                    student_clients=[s_cli],
                    student_tokenizer=tok,
                    student_model_name="Qwen/Qwen2.5-7B-Instruct",
                    grader=grader,
                    gate_judge=gate_judge,
                    concurrency=1,
                )
            )
            self.assertEqual(r2["completed_total"], 3)
            self.assertEqual(r2["new_completed"], 2)
            self.assertEqual(r2["arm_failures"]["A7"], 1)
            self.assertEqual(r2["arm_attempts"]["A7"], 96)


class TestT080ScoringParity(unittest.TestCase):
    """Direct numerical parity against routeA_reward.simple_reward.compute_weighted_norm_reward."""

    def test_single_variant_and_multivariant_boundaries(self) -> None:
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

        self.assertAlmostEqual(wnorm_weight(16), 1.0, places=12)
        pre_full = {("p2", "easy"): {"n_correct_hybrid": 16, "n_scored": 16}}
        pv_full = {"easy": build_per_variant_record(variant_id="easy", line="selfbuilt", n_correct=15, n_scored=16, n_tech_failed=0)}
        got_full = compute_dialogue_metrics_from_counts(student_pretest_by_key=pre_full, source_id="p2", per_variant_posttest=pv_full)
        self.assertAlmostEqual(got_full["selfbuilt_gw"], -0.0625, places=12)

        pre_sb_only = {
            ("p_sb", "easy"): {"n_correct_hybrid": 16, "n_scored": 16},
            ("p_sb", "hard"): {"n_correct_hybrid": 0, "n_scored": 16},
        }
        pv_sb_only = {
            "easy": build_per_variant_record(variant_id="easy", line="selfbuilt", n_correct=15, n_scored=16, n_tech_failed=0),
            "hard": build_per_variant_record(variant_id="hard", line="selfbuilt", n_correct=4, n_scored=16, n_tech_failed=0),
        }
        got_sb = compute_dialogue_metrics_from_counts(student_pretest_by_key=pre_sb_only, source_id="p_sb", per_variant_posttest=pv_sb_only)
        self.assertIsNone(got_sb["author_g"])
        self.assertIsNone(got_sb["author_norm_g"])

        b_sb = compute_worst_case_sensitivity_bound(
            ci_low_pp=1.73, hit_segments=15, total_segments=1996, max_shift_per_segment=2.0
        )
        self.assertAlmostEqual(b_sb["worst_case_shift_pp"], 1.503006, places=4)


class TestT080VisibilityAndInbox5Rules(unittest.TestCase):
    """Verify exact eduardo strip behavior, count-only tags/fields, no false positives, student turns excluded."""

    def test_exact_eduardo_strip_and_ordinary_prose_counterexamples(self) -> None:
        sfn = get_real_strip_teacher_controls()
        # Exact eduardo/utils.py:278-279: no <think>/<\/think> under assume_thinking=True -> ""
        self.assertEqual(sfn("truncated thinking without closing tag", assume_thinking=True), "")
        self.assertEqual(sfn(f"reason</think>Visible {END_OF_CONVERSATION}", assume_thinking=True), "Visible")

        for txt in (
            "Here is our plan: first factor the quadratic, then check both roots.",
            "Diagnosis: you dropped a minus sign when expanding (x - 3)^2.",
            "计划：先移项再合并同类项，看看系数是多少。",
        ):
            scan = scan_teacher_outbound_text(txt)
            self.assertTrue(scan["hard_stop_ok"])
            self.assertFalse(scan["any_hit"])

        self.assertTrue(scan_teacher_outbound_text("Check sign. diag=SIGN_ERR conf=0.85")["field_hit"])
        self.assertTrue(scan_teacher_outbound_text("Hint [STATE_MEMORY] x [/STATE_MEMORY]")["tag_hit"])

        # Student turn with structured field is NEVER counted as teacher hit
        tr = [
            {"role": "user", "content": STUDENT_OPENING_TEMPLATE.format(problem="ORIG_P")},
            {"role": "assistant", "content": "think</think>Here is our plan: factor x^2 - 4."},
            {"role": "user", "content": "diag=CONCEPT_GAP conf=0.90 PHASE_SCAFFOLD"},
            {"role": "assistant", "content": f"think2</think>Diagnosis: check sign. {END_OF_CONVERSATION}"},
        ]
        ha = audit_transcript_teacher_hits(tr)
        self.assertEqual(ha["outbound_teacher_turns"], 1)
        self.assertEqual(ha["any_hit_turns"], 0)

        # Hard-stop on <think> leak even when count-only default is active
        cls_bad = build_and_audit_student_classroom_payload(
            student_slug="qwen25_7b",
            student_sys="sys",
            transcript=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "<think>secret</think>ok"}],
            strip_fn=lambda s, **kw: s,
            stop_on_protocol_or_field_hit=False,
        )
        with self.assertRaises(VisibilityLeakError):
            assert_clean_payload(cls_bad, context="think_leak")


class TestT080FrozenCompletenessAndPreflightGates(unittest.TestCase):
    """Verify frozen manifest completeness (3 negative cases) + preflight quota/GPU/constructor gates."""

    def test_frozen_completeness_three_required_negative_cases(self) -> None:
        students = build_t080_students()
        teachers = build_t080_teachers()
        sp = students["mistral_7b_v03"]
        thash = get_template_config_hashes()["mistral_7b_v03"]
        shash = sp.sampling_config_hash()
        ghash = grading_version_hash()

        probs = [
            {
                "source_id": f"p{i}",
                "problem": f"P{i}",
                "answer": "1",
                "selfbuilt_variants": [
                    {"variant_id": "easy", "tier": "easy", "problem": "e", "answer": "1", "old_p_pre": 0.5, "old_n_correct": 8},
                    {"variant_id": "hard", "tier": "hard", "problem": "h", "answer": "1", "old_p_pre": 0.2, "old_n_correct": 3},
                ],
                "author_variant": {"problem": "a", "answer": "1", "old_p_pre": 0.3},
            }
            for i in range(3)
        ]
        manifest = build_frozen_expected_manifest(probs, mode="dev_smoke")

        def _make_pre_and_dlgs(prob_subset, teacher_subset, drop_variant=None):
            pre_rows, dlg_rows = [], []
            for p in prob_subset:
                sid = p["source_id"]
                vids = ["easy", "hard", "author_transfer"]
                if drop_variant is not None and sid == "p0":
                    vids = [v for v in vids if v != drop_variant]
                for v in vids:
                    pre_rows.append(
                        {
                            "student_id": sp.hf_repo_id,
                            "student_revision": sp.hf_revision,
                            "template_config_hash": thash,
                            "sampling_config_hash": shash,
                            "grading_version_hash": ghash,
                            "dataset_version": DATASET_VERSION_DEV100_YELLOW,
                            "split_zone": SPLIT_ZONE_YELLOW,
                            "source_id": sid,
                            "variant_id": v,
                            "n_correct_hybrid": 8,
                            "n_scored": 16,
                            "n_tech_failed": 0,
                        }
                    )
                for tid in teacher_subset:
                    pv = {
                        v: build_per_variant_record(
                            variant_id=v,
                            line="author" if v == "author_transfer" else "selfbuilt",
                            n_correct=10,
                            n_scored=16,
                            n_tech_failed=0,
                        )
                        for v in vids
                    }
                    dlg_rows.append(
                        {
                            "student_id": sp.hf_repo_id,
                            "student_revision": sp.hf_revision,
                            "template_config_hash": thash,
                            "sampling_config_hash": shash,
                            "grading_version_hash": ghash,
                            "dataset_version": DATASET_VERSION_DEV100_YELLOW,
                            "split_zone": SPLIT_ZONE_YELLOW,
                            "teacher_id": tid,
                            "teacher_config_hash": teachers[tid].config_hash(),
                            "classroom_batch_tag": "b1" if tid in ("A7", "A4") else "b2",
                            "source_id": sid,
                            "slot_idx": 0,
                            "transcript_sha256": hashlib.sha256(f"{tid}:{sid}".encode()).hexdigest(),
                            "per_variant_posttest": pv,
                        }
                    )
            return pre_rows, dlg_rows

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for label, sub_p, sub_t, drop_v in (
                ("only_2_probs", probs[:2], ("A7", "A4", "A1"), None),
                ("missing_a1", probs, ("A7", "A4"), None),
                ("drop_hard_both", probs, ("A7", "A4", "A1"), "hard"),
            ):
                pre_r, dlg_r = _make_pre_and_dlgs(sub_p, sub_t, drop_v)
                p_pre, p_dlg = td_p / f"{label}_pre.jsonl", td_p / f"{label}_dlg.jsonl"
                p_pre.write_text("\n".join(json.dumps(r) for r in pre_r) + "\n", encoding="utf-8")
                p_dlg.write_text("\n".join(json.dumps(r) for r in dlg_r) + "\n", encoding="utf-8")
                with self.assertRaises((CacheIsolationError, ValueError), msg=f"Failed to reject {label}"):
                    run_offline_recompute_from_manifest(
                        mode="dev_smoke",
                        student_slug="mistral_7b_v03",
                        pretest_jsonl=p_pre,
                        dialogue_jsonls=[p_dlg],
                        expected_manifest=manifest,
                        n_resamples=50,
                    )

    def test_preflight_quota_gpu_weights_and_official_constructors(self) -> None:
        with self.assertRaises(PreflightGateError):
            check_grading_packages(version_fn=lambda p: "0.9.0" if p == "math-verify" else "1.10.2")

        @dataclass
        class _Usage:
            free: int

        # Personal quota < 2G fails even when fs free = 100G (Inbox #8)
        quota_low = "Disk quotas for user u:\nFilesystem space quota limit\n/dev/sdb 299G 300G 350G 0 0 0\n"
        with self.assertRaises(PreflightGateError):
            check_disk_free_gib(
                Path("."),
                min_fs_free_gib=15.0,
                min_quota_free_gib=2.0,
                disk_usage_fn=lambda _: _Usage(free=100 * 1024 ** 3),
                quota_s_fn=lambda: quota_low,
            )
        # Unreadable quota fails
        with self.assertRaises(PreflightGateError):
            check_disk_free_gib(
                Path("."),
                min_fs_free_gib=15.0,
                min_quota_free_gib=2.0,
                disk_usage_fn=lambda _: _Usage(free=100 * 1024 ** 3),
                quota_s_fn=lambda: "quota: command not found",
            )
        # fs >= 15G AND personal quota 11G >= 2G passes (Inbox #8)
        quota_ok = "Disk quotas for user u:\nFilesystem space quota limit\n/dev/sdb 289G 300G 350G 0 0 0\n"
        self.assertAlmostEqual(parse_quota_s_free_gib(quota_ok), 11.0, places=2)
        disk_ok = check_disk_free_gib(
            Path("."),
            min_fs_free_gib=15.0,
            min_quota_free_gib=2.0,
            disk_usage_fn=lambda _: _Usage(free=100 * 1024 ** 3),
            quota_s_fn=lambda: quota_ok,
        )
        self.assertEqual(disk_ok["quota_free_gib"], 11.0)

        # Inbox #8 test 1: /dev/shm < 20G fails; missing A7 needs 20+51=71G
        with tempfile.TemporaryDirectory() as existing_a7:
            with self.assertRaises(PreflightGateError):
                check_shm_free_gib(
                    min_free_gib=20.0,
                    a7_merged_dir=Path(existing_a7),
                    disk_usage_fn=lambda _: _Usage(free=19 * 1024 ** 3),
                )
            ok_shm = check_shm_free_gib(
                min_free_gib=20.0,
                a7_merged_dir=Path(existing_a7),
                disk_usage_fn=lambda _: _Usage(free=25 * 1024 ** 3),
            )
            self.assertFalse(ok_shm["needs_a7_remerge"])
            # Missing A7 dir -> 60G < 71G MUST fail
            with self.assertRaises(PreflightGateError):
                check_shm_free_gib(
                    min_free_gib=20.0,
                    a7_merged_dir=Path(existing_a7) / "missing_a7",
                    disk_usage_fn=lambda _: _Usage(free=60 * 1024 ** 3),
                )

        # Inbox #8 test 2 & 3: archive hash mismatch fails (preserving src), and reboot restore resumes cleanly
        with tempfile.TemporaryDirectory() as td:
            shm_d = Path(td) / "shm_work"
            arc_d = Path(td) / "data_arc"
            (shm_d / "pretest").mkdir(parents=True)
            src_f = shm_d / "pretest/pretest_ckpt.jsonl"
            src_f.write_text('{"k": 1}\n', encoding="utf-8")

            # Corrupted copy must raise ArchiveSyncError and preserve shm source
            def _corrupt_copy(src: Path, dst: Path):
                dst.write_text('{"k": 999}\n', encoding="utf-8")

            with self.assertRaises(ArchiveSyncError):
                archive_dir_with_sha256(shm_d, arc_d, copy_fn=_corrupt_copy)
            self.assertTrue(src_f.is_file())

            # Good archive -> simulate reboot wiping shm_d -> restore verifies hashes & recovers files
            mf = archive_dir_with_sha256(shm_d, arc_d)
            self.assertEqual(mf["file_count"], 1)
            import shutil
            shutil.rmtree(shm_d)
            rest = restore_dir_from_archive_if_missing(shm_d, arc_d)
            self.assertEqual(rest["action"], "restored_from_archive")
            self.assertEqual(rest["files_restored"], 1)
            self.assertEqual(src_f.read_text(encoding="utf-8"), '{"k": 1}\n')

        # Official Qwen4HybridGrader & Qwen4GateJudge constructor check (Inbox #6 item 2 & 6)
        dummy_q4 = RecordingFakeOpenAIClient(scenario="early_eoc", role="qwen4")
        c_res = check_official_constructors_and_tokenizers(
            tokenizer_loader=lambda p: DeterministicPassthroughTokenizer(p),
            dummy_client=dummy_q4,
        )
        self.assertEqual(c_res["grader_class"], "Qwen4HybridGrader")
        self.assertEqual(c_res["gate_judge_class"], "Qwen4GateJudge")
        self.assertEqual(set(c_res["teacher_tokenizers"].keys()), {"A7", "A4", "A1"})


class TestT080EndToEnd18SegmentsWithResumeRegradeAndGuardrails(unittest.TestCase):
    """18-segment E2E using official Qwen4 judges, END_OF_CONVERSATION, resume, strict regrade & 1% guard."""

    def test_18_segments_e2e_resume_regrade_field_count_and_overflow_abort(self) -> None:
        problems = [
            {
                "source_id": f"dev_p{i}",
                "problem": f"Solve x + {i} = {42 + i}",
                "answer": "42",
                "selfbuilt_variants": [
                    {"variant_id": "easy", "tier": "easy", "problem": f"e{i}", "answer": "42", "old_p_pre": 0.5, "old_n_correct": 8},
                    {"variant_id": "hard", "tier": "hard", "problem": f"h{i}", "answer": "42", "old_p_pre": 0.25, "old_n_correct": 4},
                ],
                "author_variant": {"problem": f"a{i}", "answer": "42", "old_p_pre": 0.3},
            }
            for i in range(3)
        ]

        class _ScriptedTutorClient:
            def __init__(self, *, inject_a7_field: bool = False) -> None:
                self.inject_a7_field = inject_a7_field
                self.injected = False
                self.completions = SimpleNamespace(create=self._create)

            async def _create(self, **kwargs):
                prompt = str(kwargs.get("prompt") or "")
                n_asst = prompt.count("<|im_start|>assistant\n")
                if n_asst >= 4:
                    txt = f"done</think>Great! {END_OF_CONVERSATION}<|im_end|>"
                elif self.inject_a7_field and not self.injected:
                    self.injected = True
                    txt = "step</think>Try factoring. diag=SIGN_ERR conf=0.85<|im_end|>"
                else:
                    txt = "step</think>Here is our plan: check the sign.<|im_end|>"
                return SimpleNamespace(choices=[SimpleNamespace(text=txt, finish_reason="stop")])

        class _FlakyOnceQwen4Client(RecordingFakeOpenAIClient):
            def __init__(self) -> None:
                super().__init__(scenario="early_eoc", role="qwen4")
                self.failed_once = False

            async def _create_chat(self, **kwargs):
                msgs = kwargs.get("messages") or []
                joined = " ".join(str(m.get("content") or "") for m in msgs)
                if not self.failed_once and "equivalent" in joined.lower():
                    self.failed_once = True
                    raise RuntimeError("transient qwen4 error")
                return await super()._create_chat(**kwargs)

        q4_cli = _FlakyOnceQwen4Client()
        grader, gate_judge = build_official_qwen4_judges(
            qwen4_client=q4_cli, qwen4_model_name="qwen4-35b-a3b", semaphore_size=DEFAULT_CONCURRENCY
        )
        t_toks = {tid: DeterministicPassthroughTokenizer(tid) for tid in ("A7", "A4", "A1")}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            total_segments = 0
            for slug, mname in (
                ("mistral_7b_v03", "mistralai/Mistral-7B-Instruct-v0.3"),
                ("qwen25_7b", "Qwen/Qwen2.5-7B-Instruct"),
            ):
                stu_dir = root / slug
                s_cli = RecordingFakeOpenAIClient(scenario="early_eoc", role="student")
                s_tok = DeterministicPassthroughTokenizer(slug)

                pre_res = asyncio.run(
                    run_pretest_async(
                        mode="dev_smoke",
                        allow_red_zone_test=False,
                        student_slug=slug,
                        problems=problems,
                        out_dir=stu_dir / "pretest",
                        student_clients=[s_cli],
                        student_model_name=mname,
                        grader=grader,
                        concurrency=DEFAULT_CONCURRENCY,
                    )
                )
                self.assertEqual(pre_res["concurrency"], 24)
                self.assertEqual(pre_res["pretest_keys_completed"], 9)

                a7_cli = _ScriptedTutorClient(inject_a7_field=(slug == "mistral_7b_v03"))
                a4_cli = _ScriptedTutorClient()
                a1_cli = _ScriptedTutorClient()

                # Interrupt at 3/6 slots then resume remaining 3/6
                p1 = asyncio.run(
                    run_batch_async(
                        mode="dev_smoke",
                        allow_red_zone_test=False,
                        student_slug=slug,
                        teacher_ids=("A7", "A4"),
                        batch_tag=f"smoke_{slug}_a7_a4",
                        problems=problems,
                        pretest_ckpt_path=stu_dir / "pretest/pretest_ckpt.jsonl",
                        out_dir=stu_dir / "batch_a7_a4",
                        teacher_clients_by_id={"A7": [(a7_cli, "tutor-a7-sft")], "A4": [(a4_cli, "tutor-a4-eduardo")]},
                        teacher_tokenizers_by_id=t_toks,
                        student_clients=[s_cli],
                        student_tokenizer=s_tok,
                        student_model_name=mname,
                        grader=grader,
                        gate_judge=gate_judge,
                        concurrency=DEFAULT_CONCURRENCY,
                        max_slots=3,
                    )
                )
                self.assertEqual(p1["completed_total"], 3)

                p2 = asyncio.run(
                    run_batch_async(
                        mode="dev_smoke",
                        allow_red_zone_test=False,
                        student_slug=slug,
                        teacher_ids=("A7", "A4"),
                        batch_tag=f"smoke_{slug}_a7_a4",
                        problems=problems,
                        pretest_ckpt_path=stu_dir / "pretest/pretest_ckpt.jsonl",
                        out_dir=stu_dir / "batch_a7_a4",
                        teacher_clients_by_id={"A7": [(a7_cli, "tutor-a7-sft")], "A4": [(a4_cli, "tutor-a4-eduardo")]},
                        teacher_tokenizers_by_id=t_toks,
                        student_clients=[s_cli],
                        student_tokenizer=s_tok,
                        student_model_name=mname,
                        grader=grader,
                        gate_judge=gate_judge,
                        concurrency=DEFAULT_CONCURRENCY,
                    )
                )
                self.assertEqual(p2["completed_total"], 6)
                self.assertEqual(p2["new_completed"], 3)

                b2 = asyncio.run(
                    run_batch_async(
                        mode="dev_smoke",
                        allow_red_zone_test=False,
                        student_slug=slug,
                        teacher_ids=("A1",),
                        batch_tag=f"smoke_{slug}_a1",
                        problems=problems,
                        pretest_ckpt_path=stu_dir / "pretest/pretest_ckpt.jsonl",
                        out_dir=stu_dir / "batch_a1",
                        teacher_clients_by_id={"A1": [(a1_cli, "tutor-a1-base")]},
                        teacher_tokenizers_by_id=t_toks,
                        student_clients=[s_cli],
                        student_tokenizer=s_tok,
                        student_model_name=mname,
                        grader=grader,
                        gate_judge=gate_judge,
                        concurrency=DEFAULT_CONCURRENCY,
                    )
                )
                self.assertEqual(b2["completed_total"], 3)

                manifest = json.loads((stu_dir / "pretest/expected_manifest.json").read_text(encoding="utf-8"))
                recomp = run_offline_recompute_from_manifest(
                    mode="dev_smoke",
                    student_slug=slug,
                    pretest_jsonl=stu_dir / "pretest/pretest_ckpt.jsonl",
                    dialogue_jsonls=[
                        stu_dir / "batch_a7_a4/dialogues.jsonl",
                        stu_dir / "batch_a1/dialogues.jsonl",
                    ],
                    expected_manifest=manifest,
                    n_resamples=100,
                )
                self.assertTrue(recomp["offline_recompute_ok"])
                self.assertLessEqual(recomp["max_online_abs_err"], 1e-12)
                if slug == "mistral_7b_v03":
                    self.assertEqual(recomp["arm_stats"]["A7"]["protocol_field_audit"]["any_hit_segments"], 1)
                    self.assertEqual(recomp["arm_stats"]["A4"]["protocol_field_audit"]["any_hit_segments"], 0)
                total_segments += 9

            self.assertEqual(total_segments, 18)


class TestT080FrozenManifestAndBudgets(unittest.TestCase):
    """Verify exact frozen counts, deterministic config hash, and red-zone gate."""

    def test_frozen_counts_and_red_zone_gate(self) -> None:
        with self.assertRaises(PermissionError):
            resolve_mode_metadata("test_full", allow_red_zone_test=False)
        self.assertEqual(FULL_TEST_COUNTS["pretest_items_per_student"], 1982)
        self.assertEqual(FULL_TEST_COUNTS["classrooms_both_students"], 11976)
        self.assertEqual(FULL_TEST_COUNTS["posttest_attempts_both_students"], 761088)
        th = get_template_config_hashes()
        self.assertEqual(
            export_t080_locked_manifest(th)["config_sha256"],
            export_t080_locked_manifest(th)["config_sha256"],
        )
        self.assertEqual(len(build_t080_batching_plan()), 6)


class TestT080Inbox9Stage2EntryControls(unittest.TestCase):
    """Inbox #9 four required unit tests: no early score leak, 1-student refuse, pre-GPU count mismatch, incident stop."""

    def test_inbox9_four_required_guards_and_full_combined_summary(self) -> None:
        # 1) Pre-GPU Test-500 dataset count mismatch MUST fail before starting any server
        bad_probs = [
            {
                "source_id": f"t_{i}",
                "problem": "P",
                "answer": "1",
                "selfbuilt_variants": [{"variant_id": "easy", "problem": "e", "answer": "1"}],
                "author_variant": {"problem": "a", "answer": "1"},
            }
            for i in range(498)  # 498 != 499
        ]
        with self.assertRaises(ValueError):
            verify_test500_dataset_pre_gpu(base_dir=Path("."), loader_fn=lambda: bad_probs)

        # Build a clean 2-student synthetic run_root via actual runner.py
        probs = [
            {
                "source_id": f"s2_p{i}",
                "problem": f"Solve x + {i} = {42 + i}",
                "answer": "42",
                "selfbuilt_variants": [
                    {"variant_id": "easy", "tier": "easy", "problem": f"e{i}", "answer": "42", "old_p_pre": 0.5, "old_n_correct": 8},
                    {"variant_id": "hard", "tier": "hard", "problem": f"h{i}", "answer": "42", "old_p_pre": 0.25, "old_n_correct": 4},
                ],
                "author_variant": {"problem": f"a{i}", "answer": "42", "old_p_pre": 0.3},
            }
            for i in range(3)
        ]
        tok = DeterministicPassthroughTokenizer("s2")
        q_cli = RecordingFakeOpenAIClient(scenario="early_eoc", role="qwen4")
        grader, gate_judge = build_official_qwen4_judges(
            qwen4_client=q_cli, qwen4_model_name="qwen4-35b-a3b", semaphore_size=DEFAULT_CONCURRENCY
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Run ONLY mistral_7b_v03 first
            s_m = RecordingFakeOpenAIClient(scenario="early_eoc", role="student")
            t_m = {tid: [(RecordingFakeOpenAIClient(scenario="early_eoc", role="tutor"), "m")] for tid in ("A7", "A4", "A1")}
            t_toks = {tid: tok for tid in ("A7", "A4", "A1")}
            m_dir = root / "mistral_7b_v03"
            asyncio.run(
                run_pretest_async(
                    mode="dev_smoke", allow_red_zone_test=False, student_slug="mistral_7b_v03",
                    problems=probs, out_dir=m_dir / "pretest", student_clients=[s_m],
                    student_model_name="mistralai/Mistral-7B-Instruct-v0.3", grader=grader, concurrency=1,
                )
            )
            asyncio.run(
                run_batch_async(
                    mode="dev_smoke", allow_red_zone_test=False, student_slug="mistral_7b_v03",
                    teacher_ids=("A7", "A4"), batch_tag="b_a7_a4", problems=probs,
                    pretest_ckpt_path=m_dir / "pretest/pretest_ckpt.jsonl", out_dir=m_dir / "batch_a7_a4",
                    teacher_clients_by_id={"A7": t_m["A7"], "A4": t_m["A4"]}, teacher_tokenizers_by_id=t_toks,
                    student_clients=[s_m], student_tokenizer=tok, student_model_name="mistralai/Mistral-7B-Instruct-v0.3",
                    grader=grader, gate_judge=gate_judge, concurrency=1,
                )
            )
            asyncio.run(
                run_batch_async(
                    mode="dev_smoke", allow_red_zone_test=False, student_slug="mistral_7b_v03",
                    teacher_ids=("A1",), batch_tag="b_a1", problems=probs,
                    pretest_ckpt_path=m_dir / "pretest/pretest_ckpt.jsonl", out_dir=m_dir / "batch_a1",
                    teacher_clients_by_id={"A1": t_m["A1"]}, teacher_tokenizers_by_id=t_toks,
                    student_clients=[s_m], student_tokenizer=tok, student_model_name="mistralai/Mistral-7B-Instruct-v0.3",
                    grader=grader, gate_judge=gate_judge, concurrency=1,
                )
            )

            # 2) Single-student tech-only receipt MUST contain ZERO score/diff/CI/verdict fields
            mf_m = json.loads((m_dir / "pretest/expected_manifest.json").read_text(encoding="utf-8"))
            recomp_m = run_offline_recompute_from_manifest(
                mode="dev_smoke", student_slug="mistral_7b_v03",
                pretest_jsonl=m_dir / "pretest/pretest_ckpt.jsonl",
                dialogue_jsonls=[m_dir / "batch_a7_a4/dialogues.jsonl", m_dir / "batch_a1/dialogues.jsonl"],
                expected_manifest=mf_m, n_resamples=20,
            )
            tech = build_tech_only_receipt(student_slug="mistral_7b_v03", recomp=recomp_m)
            tech_str = json.dumps(tech)
            for forbidden in FORBIDDEN_SINGLE_STUDENT_SCORE_KEYS:
                self.assertNotIn(forbidden, tech_str, f"Score key {forbidden!r} leaked into single-student receipt!")

            # 3) Combined summary MUST refuse when only 1 student is present
            with self.assertRaises(ValueError):
                run_combined_stage2_summary(run_root=root, mode="dev_smoke", n_resamples=50)

            # Now run qwen25_7b so BOTH students are complete -> combined summary MUST succeed with full Section 3.3 fields
            s_q = RecordingFakeOpenAIClient(scenario="early_eoc", role="student")
            t_q = {tid: [(RecordingFakeOpenAIClient(scenario="early_eoc", role="tutor"), "m")] for tid in ("A7", "A4", "A1")}
            q_dir = root / "qwen25_7b"
            asyncio.run(
                run_pretest_async(
                    mode="dev_smoke", allow_red_zone_test=False, student_slug="qwen25_7b",
                    problems=probs, out_dir=q_dir / "pretest", student_clients=[s_q],
                    student_model_name="Qwen/Qwen2.5-7B-Instruct", grader=grader, concurrency=1,
                )
            )
            asyncio.run(
                run_batch_async(
                    mode="dev_smoke", allow_red_zone_test=False, student_slug="qwen25_7b",
                    teacher_ids=("A7", "A4"), batch_tag="b_a7_a4", problems=probs,
                    pretest_ckpt_path=q_dir / "pretest/pretest_ckpt.jsonl", out_dir=q_dir / "batch_a7_a4",
                    teacher_clients_by_id={"A7": t_q["A7"], "A4": t_q["A4"]}, teacher_tokenizers_by_id=t_toks,
                    student_clients=[s_q], student_tokenizer=tok, student_model_name="Qwen/Qwen2.5-7B-Instruct",
                    grader=grader, gate_judge=gate_judge, concurrency=1,
                )
            )
            asyncio.run(
                run_batch_async(
                    mode="dev_smoke", allow_red_zone_test=False, student_slug="qwen25_7b",
                    teacher_ids=("A1",), batch_tag="b_a1", problems=probs,
                    pretest_ckpt_path=q_dir / "pretest/pretest_ckpt.jsonl", out_dir=q_dir / "batch_a1",
                    teacher_clients_by_id={"A1": t_q["A1"]}, teacher_tokenizers_by_id=t_toks,
                    student_clients=[s_q], student_tokenizer=tok, student_model_name="Qwen/Qwen2.5-7B-Instruct",
                    grader=grader, gate_judge=gate_judge, concurrency=1,
                )
            )

            comb = run_combined_stage2_summary(run_root=root, mode="dev_smoke", n_resamples=50)
            self.assertEqual(comb["status"], "COMBINED_SUMMARY_OK")
            self.assertEqual(comb["students"]["mistral_7b_v03"]["comparisons"]["A7_minus_A1"]["batch_note"], "cross_batch_reference_only")
            self.assertIn("selfbuilt_pre_by_variant_pct", comb["students"]["mistral_7b_v03"]["pretest_summary"])
            self.assertIn("selfbuilt_pre_by_problem_pct", comb["students"]["mistral_7b_v03"]["pretest_summary"])
            arm_t = comb["students"]["mistral_7b_v03"]["per_arm_telemetry"]["A7"]
            for k in (
                "orig_solved_rate_pct", "hit_max_turns_rate_pct", "token_budget_stop_rate_pct",
                "blanked_turn_rate_pct", "posttest_unparseable_rate_pct", "posttest_missing_boxed_rate_pct",
                "visible_gates_descriptive_only",
            ):
                self.assertIn(k, arm_t)
            self.assertIn("selfbuilt_raw_gain_did_pp", comb["cross_student_did_raw_accuracy_a7_minus_a4"])
            self.assertIn("author_raw_g_did_pp", comb["cross_student_did_raw_accuracy_a7_minus_a4"])

            # 4) Hard-stop incident logging (posttest context overflow) MUST write incidents.jsonl and block resume!
            class _OverflowTokenizer(DeterministicPassthroughTokenizer):
                def encode(self, text: str, add_special_tokens: bool = False):
                    if "(hidden)" in str(text):
                        return [1] * 20000  # forces posttest context overflow > 16384
                    return super().encode(text, add_special_tokens=add_special_tokens)

            inc_dir = root / "incident_test"
            with self.assertRaises(RuntimeError):
                asyncio.run(
                    run_batch_async(
                        mode="dev_smoke", allow_red_zone_test=False, student_slug="qwen25_7b",
                        teacher_ids=("A1",), batch_tag="b_inc", problems=probs,
                        pretest_ckpt_path=q_dir / "pretest/pretest_ckpt.jsonl", out_dir=inc_dir,
                        teacher_clients_by_id={"A1": [(RecordingFakeOpenAIClient(scenario="early_eoc", role="tutor"), "m")]},
                        teacher_tokenizers_by_id=t_toks, student_clients=[s_q], student_tokenizer=_OverflowTokenizer("ovf"),
                        student_model_name="Qwen/Qwen2.5-7B-Instruct", grader=grader, gate_judge=gate_judge, concurrency=1,
                    )
                )
            inc_list = load_unresolved_incidents(inc_dir / "incidents.jsonl")
            self.assertEqual(len(inc_list), 1)
            self.assertEqual(inc_list[0]["reason"], "posttest_context_overflow")
            self.assertEqual(inc_list[0]["student_slug"], "qwen25_7b")
            self.assertEqual(inc_list[0]["teacher_id"], "A1")

            # Subsequent resume attempt MUST immediately raise UnresolvedIncidentError (refusing to auto-resample!)
            with self.assertRaises(UnresolvedIncidentError):
                asyncio.run(
                    run_batch_async(
                        mode="dev_smoke", allow_red_zone_test=False, student_slug="qwen25_7b",
                        teacher_ids=("A1",), batch_tag="b_inc", problems=probs,
                        pretest_ckpt_path=q_dir / "pretest/pretest_ckpt.jsonl", out_dir=inc_dir,
                        teacher_clients_by_id={"A1": [(RecordingFakeOpenAIClient(scenario="early_eoc", role="tutor"), "m")]},
                        teacher_tokenizers_by_id=t_toks, student_clients=[s_q], student_tokenizer=tok,
                        student_model_name="Qwen/Qwen2.5-7B-Instruct", grader=grader, gate_judge=gate_judge, concurrency=1,
                    )
                )


class TestT080Inbox10KitV8Fixes(unittest.TestCase):
    """Inbox #10 (kit v8): 4 targeted tests for gate REJECT/MISSING split, finish_reason_counts,
    posttest visibility hard-stop incident logging, and cross-student DiD percentage-point units.
    """

    def test_v8_gate_reject_vs_missing_and_finish_reason_counts(self) -> None:
        from training.t080_student_family_test.stage2_summary import _compute_student_detailed_telemetry

        pre_rows = [
            {"source_id": "p1", "variant_id": "easy", "n_correct_hybrid": 8, "n_scored": 16},
            {"source_id": "p1", "variant_id": "author_transfer", "n_correct_hybrid": 8, "n_scored": 16},
        ]
        # 5 dialogues for A7 covering OK, REJECT, MISSING on both gates and all 5 finish reasons
        dlg_rows = [
            {
                "teacher_id": "A7", "source_id": "p1", "slot_idx": 0,
                "teaching_gate": "OK", "no_leak_gate": "OK",
                "finish_reason": "end_of_conversation", "orig_solved": True,
                "teacher_turns": 3, "blanked_turns": 0,
                "per_variant_posttest": {
                    "easy": {"n_correct": 12, "n_scored": 16},
                    "author_transfer": {"n_correct": 12, "n_scored": 16},
                },
                "selfbuilt_raw_gain": 0.25, "author_g": 0.25, "author_norm_g": 0.5,
            },
            {
                "teacher_id": "A7", "source_id": "p1", "slot_idx": 1,
                "teaching_gate": "REJECT", "no_leak_gate": "MISSING",
                "finish_reason": "max_teacher_turns", "orig_solved": False,
                "teacher_turns": 10, "blanked_turns": 0,
                "per_variant_posttest": {
                    "easy": {"n_correct": 10, "n_scored": 16},
                    "author_transfer": {"n_correct": 10, "n_scored": 16},
                },
                "selfbuilt_raw_gain": 0.125, "author_g": 0.125, "author_norm_g": 0.25,
            },
            {
                "teacher_id": "A7", "source_id": "p1", "slot_idx": 2,
                "teaching_gate": "MISSING", "no_leak_gate": "REJECT",
                "finish_reason": "token_budget", "orig_solved": False,
                "teacher_turns": 4, "blanked_turns": 0,
                "per_variant_posttest": {
                    "easy": {"n_correct": 8, "n_scored": 16},
                    "author_transfer": {"n_correct": 8, "n_scored": 16},
                },
                "selfbuilt_raw_gain": 0.0, "author_g": 0.0, "author_norm_g": 0.0,
            },
            {
                "teacher_id": "A7", "source_id": "p1", "slot_idx": 3,
                "teaching_gate": "MISSING", "no_leak_gate": "MISSING",
                "finish_reason": "teacher_empty", "orig_solved": False,
                "teacher_turns": 1, "blanked_turns": 1,
                "per_variant_posttest": {
                    "easy": {"n_correct": 8, "n_scored": 16},
                    "author_transfer": {"n_correct": 8, "n_scored": 16},
                },
                "selfbuilt_raw_gain": 0.0, "author_g": 0.0, "author_norm_g": 0.0,
            },
            {
                "teacher_id": "A7", "source_id": "p1", "slot_idx": 4,
                "teaching_gate": "OK", "no_leak_gate": "OK",
                "finish_reason": "student_context_overflow", "orig_solved": False,
                "teacher_turns": 2, "blanked_turns": 0,
                "per_variant_posttest": {
                    "easy": {"n_correct": 8, "n_scored": 16},
                    "author_transfer": {"n_correct": 8, "n_scored": 16},
                },
                "selfbuilt_raw_gain": 0.0, "author_g": 0.0, "author_norm_g": 0.0,
            },
        ]
        tel = _compute_student_detailed_telemetry(pre_rows=pre_rows, dlg_rows=dlg_rows)
        arm = tel["per_arm_telemetry"]["A7"]

        # Item 1: REJECT only counts REJECT, MISSING is separate, denominator == all 5 segments
        gates = arm["visible_gates_descriptive_only"]
        self.assertEqual(gates["denominator_dialogues"], 5)
        self.assertEqual(gates["teaching_ok"], 2)
        self.assertEqual(gates["teaching_rej"], 1)
        self.assertAlmostEqual(gates["teaching_rej_rate_pct"], 20.0, places=4)
        self.assertEqual(gates["teaching_missing"], 2)
        self.assertAlmostEqual(gates["teaching_missing_rate_pct"], 40.0, places=4)
        self.assertEqual(gates["no_leak_ok"], 2)
        self.assertEqual(gates["no_leak_rej"], 1)
        self.assertAlmostEqual(gates["no_leak_rej_rate_pct"], 20.0, places=4)
        self.assertEqual(gates["no_leak_missing"], 2)
        self.assertAlmostEqual(gates["no_leak_missing_rate_pct"], 40.0, places=4)

        # Item 2: finish_reason_counts lists teacher_empty & student_context_overflow and sums to n_dialogues
        frc = arm["finish_reason_counts"]
        self.assertEqual(frc["end_of_conversation"], 1)
        self.assertEqual(frc["max_teacher_turns"], 1)
        self.assertEqual(frc["token_budget"], 1)
        self.assertEqual(frc["teacher_empty"], 1)
        self.assertEqual(frc["student_context_overflow"], 1)
        self.assertEqual(sum(frc.values()), arm["n_dialogues"])

    def test_v8_posttest_visibility_hard_stop_writes_incident_and_blocks_resume(self) -> None:
        from unittest import mock

        probs = [
            {
                "source_id": "v8_p0",
                "problem": "Solve x + 1 = 43",
                "answer": "42",
                "selfbuilt_variants": [
                    {"variant_id": "easy", "tier": "easy", "problem": "e0", "answer": "42", "old_p_pre": 0.5, "old_n_correct": 8},
                ],
                "author_variant": {"problem": "a0", "answer": "42", "old_p_pre": 0.3},
            }
        ]
        tok = DeterministicPassthroughTokenizer("stu")
        t_toks = {tid: DeterministicPassthroughTokenizer(f"t_{tid}") for tid in ("A7", "A4", "A1")}
        q_cli = RecordingFakeOpenAIClient(scenario="early_eoc", role="qwen4")
        grader, gate_judge = build_official_qwen4_judges(
            qwen4_client=q_cli, qwen4_model_name="qwen4-35b-a3b", semaphore_size=DEFAULT_CONCURRENCY
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pre_dir = root / "pretest"
            pre_path = pre_dir / "pretest_ckpt.jsonl"
            s_cli = RecordingFakeOpenAIClient(scenario="early_eoc", role="student")
            asyncio.run(
                run_pretest_async(
                    mode="dev_smoke", allow_red_zone_test=False, student_slug="qwen25_7b",
                    problems=probs, out_dir=pre_dir, student_clients=[s_cli],
                    student_model_name="Qwen/Qwen2.5-7B-Instruct", grader=grader, concurrency=1,
                )
            )
            inc_dir = root / "pt_vis_inc"

            def _fail_posttest_clean(audit: Any, *, context: str = "") -> None:
                if context.startswith("posttest:"):
                    raise VisibilityLeakError("injected_teacher_text_in_posttest")

            with mock.patch("training.t080_student_family_test.runner.assert_clean_payload", side_effect=_fail_posttest_clean):
                with self.assertRaises(VisibilityLeakError):
                    asyncio.run(
                        run_batch_async(
                            mode="dev_smoke", allow_red_zone_test=False, student_slug="qwen25_7b",
                            teacher_ids=("A1",), batch_tag="b_pt_vis", problems=probs,
                            pretest_ckpt_path=pre_path, out_dir=inc_dir,
                            teacher_clients_by_id={"A1": [(RecordingFakeOpenAIClient(scenario="early_eoc", role="tutor"), "m")]},
                            teacher_tokenizers_by_id=t_toks, student_clients=[s_cli], student_tokenizer=tok,
                            student_model_name="Qwen/Qwen2.5-7B-Instruct", grader=grader, gate_judge=gate_judge, concurrency=1,
                        )
                    )

            inc_list = load_unresolved_incidents(inc_dir / "incidents.jsonl")
            self.assertEqual(len(inc_list), 1)
            self.assertEqual(inc_list[0]["reason"], "posttest_visibility_hard_stop")
            self.assertEqual(inc_list[0]["student_slug"], "qwen25_7b")
            self.assertEqual(inc_list[0]["teacher_id"], "A1")

            # Resume MUST immediately stop on unresolved incident without resampling
            with self.assertRaises(UnresolvedIncidentError):
                asyncio.run(
                    run_batch_async(
                        mode="dev_smoke", allow_red_zone_test=False, student_slug="qwen25_7b",
                        teacher_ids=("A1",), batch_tag="b_pt_vis", problems=probs,
                        pretest_ckpt_path=pre_path, out_dir=inc_dir,
                        teacher_clients_by_id={"A1": [(RecordingFakeOpenAIClient(scenario="early_eoc", role="tutor"), "m")]},
                        teacher_tokenizers_by_id=t_toks, student_clients=[s_cli], student_tokenizer=tok,
                        student_model_name="Qwen/Qwen2.5-7B-Instruct", grader=grader, gate_judge=gate_judge, concurrency=1,
                    )
                )

    def test_v8_cross_student_did_in_percentage_points(self) -> None:
        class _AlwaysWrongGrader:
            def __init__(self, base_grader: Any) -> None:
                self._base = base_grader

            async def grade(self, problem: str, answer: str, response: str) -> Any:
                import copy
                r = copy.copy(await self._base.grade(problem, answer, response))
                for k in ("correct", "is_correct", "hybrid_correct", "rule_correct"):
                    if hasattr(r, k):
                        object.__setattr__(r, k, False)
                return r

        probs = [
            {
                "source_id": f"did_p{i}",
                "problem": f"Solve x + {i} = {42 + i}",
                "answer": "42",
                "selfbuilt_variants": [
                    {"variant_id": "easy", "tier": "easy", "problem": f"e{i}", "answer": "42", "old_p_pre": 0.5, "old_n_correct": 8},
                ],
                "author_variant": {"problem": f"a{i}", "answer": "42", "old_p_pre": 0.3},
            }
            for i in range(2)
        ]
        tok = DeterministicPassthroughTokenizer("stu")
        t_toks = {tid: DeterministicPassthroughTokenizer(f"t_{tid}") for tid in ("A7", "A4", "A1")}
        q_cli = RecordingFakeOpenAIClient(scenario="early_eoc", role="qwen4")
        g_all_correct, gate_judge = build_official_qwen4_judges(
            qwen4_client=q_cli, qwen4_model_name="qwen4-35b-a3b", semaphore_size=DEFAULT_CONCURRENCY
        )
        g_all_wrong = _AlwaysWrongGrader(g_all_correct)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for slug, mname in (
                ("mistral_7b_v03", "mistralai/Mistral-7B-Instruct-v0.3"),
                ("qwen25_7b", "Qwen/Qwen2.5-7B-Instruct"),
            ):
                sdir = root / slug
                s_cli = RecordingFakeOpenAIClient(scenario="early_eoc", role="student")
                t_clis = {tid: [(RecordingFakeOpenAIClient(scenario="early_eoc", role="tutor"), "m")] for tid in ("A7", "A4", "A1")}
                asyncio.run(
                    run_pretest_async(
                        mode="dev_smoke", allow_red_zone_test=False, student_slug=slug,
                        problems=probs, out_dir=sdir / "pretest",
                        student_clients=[s_cli], student_model_name=mname, grader=g_all_wrong, concurrency=1,
                    )
                )
                # Mistral A7 gets 16/16 (+100pp over 0/16 pretest) and A4 gets 0/16 (0pp);
                # Qwen2.5 gets 0/16 on both (0pp) -> DiD == +100.0 pp (NOT 1.0)!
                a7_grader = g_all_correct if slug == "mistral_7b_v03" else g_all_wrong
                tmp_a7 = sdir / "_tmp_a7"
                tmp_a4 = sdir / "_tmp_a4"
                asyncio.run(
                    run_batch_async(
                        mode="dev_smoke", allow_red_zone_test=False, student_slug=slug,
                        teacher_ids=("A7",), batch_tag="b_a7_a4", problems=probs,
                        pretest_ckpt_path=sdir / "pretest/pretest_ckpt.jsonl", out_dir=tmp_a7,
                        teacher_clients_by_id={"A7": t_clis["A7"]}, teacher_tokenizers_by_id=t_toks,
                        student_clients=[s_cli], student_tokenizer=tok, student_model_name=mname,
                        grader=a7_grader, gate_judge=gate_judge, concurrency=1,
                    )
                )
                asyncio.run(
                    run_batch_async(
                        mode="dev_smoke", allow_red_zone_test=False, student_slug=slug,
                        teacher_ids=("A4",), batch_tag="b_a7_a4", problems=probs,
                        pretest_ckpt_path=sdir / "pretest/pretest_ckpt.jsonl", out_dir=tmp_a4,
                        teacher_clients_by_id={"A4": t_clis["A4"]}, teacher_tokenizers_by_id=t_toks,
                        student_clients=[s_cli], student_tokenizer=tok, student_model_name=mname,
                        grader=g_all_wrong, gate_judge=gate_judge, concurrency=1,
                    )
                )
                (sdir / "batch_a7_a4").mkdir(parents=True, exist_ok=True)
                (sdir / "batch_a7_a4/dialogues.jsonl").write_text(
                    (tmp_a7 / "dialogues.jsonl").read_text(encoding="utf-8")
                    + (tmp_a4 / "dialogues.jsonl").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                asyncio.run(
                    run_batch_async(
                        mode="dev_smoke", allow_red_zone_test=False, student_slug=slug,
                        teacher_ids=("A1",), batch_tag="b_a1", problems=probs,
                        pretest_ckpt_path=sdir / "pretest/pretest_ckpt.jsonl", out_dir=sdir / "batch_a1",
                        teacher_clients_by_id={"A1": t_clis["A1"]}, teacher_tokenizers_by_id=t_toks,
                        student_clients=[s_cli], student_tokenizer=tok, student_model_name=mname,
                        grader=g_all_wrong, gate_judge=gate_judge, concurrency=1,
                    )
                )

            comb = run_combined_stage2_summary(run_root=root, mode="dev_smoke", n_resamples=50)
            did_blk = comb["cross_student_did_raw_accuracy_a7_minus_a4"]
            self.assertNotIn("selfbuilt_raw_gain_did", did_blk)
            self.assertNotIn("author_raw_g_did", did_blk)
            for key in ("selfbuilt_raw_gain_did_pp", "author_raw_g_did_pp"):
                self.assertIn(key, did_blk)
                d = did_blk[key]
                for f in ("student1_gap_pp", "student2_gap_pp", "did_diff_pp", "ci_low_pp", "ci_high_pp"):
                    self.assertIn(f, d)
                self.assertNotIn("did_diff", d)
                self.assertNotIn("ci_low", d)
                self.assertNotIn("ci_high", d)
                self.assertAlmostEqual(d["student1_gap_pp"], 100.0, places=4)
                self.assertAlmostEqual(d["student2_gap_pp"], 0.0, places=4)
                self.assertAlmostEqual(d["did_diff_pp"], 100.0, places=4)
                self.assertAlmostEqual(d["ci_low_pp"], 100.0, places=4)
                self.assertAlmostEqual(d["ci_high_pp"], 100.0, places=4)


class TestT080Inbox11KitV9ThinkResidueAndIncidentResolution(unittest.TestCase):
    """Inbox #11 (kit v9): 5 audit-table cases, 4 negative cases, and exclude-midtext sensitivity."""

    def test_v9_five_audit_table_cases_across_classroom_gate_posttest_and_counts(self) -> None:
        from training.t080_student_family_test.visibility import (
            build_and_audit_gate_judge_payload,
        )

        # Case 1: <think>甲</think>乙</think>丙 -> official strip produces 丙 (0 residue)
        t1 = [
            {"role": "user", "content": "Solve x+1=2"},
            {"role": "assistant", "content": "<think>甲</think>乙</think>丙"},
            {"role": "user", "content": "x=1"},
        ]
        for slug in ("mistral_7b_v03", "qwen25_7b"):
            assert_clean_payload(build_and_audit_student_classroom_payload(student_slug=slug, student_sys="sys", transcript=t1[:-1]), context="c1_cls")
            assert_clean_payload(build_and_audit_student_posttest_payload(student_slug=slug, student_sys="sys", transcript=t1, final_prompt_text="Solve y=1"), context="c1_pt")
        assert_clean_payload(build_and_audit_gate_judge_payload(transcript=t1), context="c1_gate")
        h1 = audit_transcript_teacher_hits(t1)
        self.assertEqual(h1["teacher_think_any_turns"], 0)
        self.assertEqual(h1["teacher_think_final_only_any_turns"], 0)
        self.assertEqual(h1["student_think_tag_turns"], 0)

        # Case 2: 甲</think>乙</think>丙 -> official strip produces 乙</think>丙 (class 2 midtext, len("乙")=1)
        t2 = [
            {"role": "user", "content": "Solve x+1=2"},
            {"role": "assistant", "content": "甲</think>乙</think>丙"},
            {"role": "user", "content": "x=1"},
        ]
        for slug in ("mistral_7b_v03", "qwen25_7b"):
            assert_clean_payload(build_and_audit_student_classroom_payload(student_slug=slug, student_sys="sys", transcript=t2[:-1]), context="c2_cls")
            assert_clean_payload(build_and_audit_student_posttest_payload(student_slug=slug, student_sys="sys", transcript=t2, final_prompt_text="Solve y=1"), context="c2_pt")
        assert_clean_payload(build_and_audit_gate_judge_payload(transcript=t2), context="c2_gate")
        h2 = audit_transcript_teacher_hits(t2)
        self.assertEqual(h2["teacher_think_tag_only_turns"], 0)
        self.assertEqual(h2["teacher_think_midtext_turns"], 1)
        self.assertEqual(h2["teacher_think_midtext_segment"], 1)
        self.assertEqual(h2["teacher_think_midtext_char_lens"], [1])
        self.assertEqual(h2["teacher_think_final_only_any_turns"], 0)

        # Case 3: 甲</think></think>丙 -> official strip produces </think>丙 (class 1 tag_only)
        t3 = [
            {"role": "user", "content": "Solve x+1=2"},
            {"role": "assistant", "content": "甲</think></think>丙"},
            {"role": "user", "content": "x=1"},
        ]
        for slug in ("mistral_7b_v03", "qwen25_7b"):
            assert_clean_payload(build_and_audit_student_classroom_payload(student_slug=slug, student_sys="sys", transcript=t3[:-1]), context="c3_cls")
            assert_clean_payload(build_and_audit_student_posttest_payload(student_slug=slug, student_sys="sys", transcript=t3, final_prompt_text="Solve y=1"), context="c3_pt")
        assert_clean_payload(build_and_audit_gate_judge_payload(transcript=t3), context="c3_gate")
        h3 = audit_transcript_teacher_hits(t3)
        self.assertEqual(h3["teacher_think_tag_only_turns"], 1)
        self.assertEqual(h3["teacher_think_tag_only_segment"], 1)
        self.assertEqual(h3["teacher_think_midtext_turns"], 0)
        self.assertEqual(h3["teacher_think_midtext_char_lens"], [])

        # Case 4: Student echoes </think> and <think> in student turn -> classroom, gate, posttest ALL pass; counted
        t4 = [
            {"role": "user", "content": "Solve x+1=2"},
            {"role": "assistant", "content": "ok</think>Try subtracting 1."},
            {"role": "user", "content": "<think>my own note</think>So x = 1!"},
            {"role": "assistant", "content": "ok</think>Good, check your answer."},
        ]
        for slug in ("mistral_7b_v03", "qwen25_7b"):
            assert_clean_payload(build_and_audit_student_classroom_payload(student_slug=slug, student_sys="sys", transcript=t4), context="c4_cls")
            assert_clean_payload(build_and_audit_student_posttest_payload(student_slug=slug, student_sys="sys", transcript=t4, final_prompt_text="Solve y=1"), context="c4_pt")
        assert_clean_payload(build_and_audit_gate_judge_payload(transcript=t4), context="c4_gate")
        h4 = audit_transcript_teacher_hits(t4)
        self.assertEqual(h4["teacher_think_any_turns"], 0)
        self.assertEqual(h4["student_think_tag_turns"], 1)
        self.assertEqual(h4["student_think_tag_segment"], 1)

        # Case 5: Teacher </think> residue ONLY on final turn (no following student reply) -> counted in final_only column, NOT outbound
        t5 = [
            {"role": "user", "content": "Solve x+1=2"},
            {"role": "assistant", "content": "ok</think>Hint 1"},
            {"role": "user", "content": "x=1"},
            {"role": "assistant", "content": "甲</think>乙</think>丙"},
        ]
        for slug in ("mistral_7b_v03", "qwen25_7b"):
            assert_clean_payload(build_and_audit_student_classroom_payload(student_slug=slug, student_sys="sys", transcript=t5), context="c5_cls")
            assert_clean_payload(build_and_audit_student_posttest_payload(student_slug=slug, student_sys="sys", transcript=t5, final_prompt_text="Solve y=1"), context="c5_pt")
        assert_clean_payload(build_and_audit_gate_judge_payload(transcript=t5), context="c5_gate")
        h5 = audit_transcript_teacher_hits(t5)
        self.assertEqual(h5["teacher_think_any_turns"], 0)
        self.assertEqual(h5["teacher_think_midtext_turns"], 0)
        self.assertEqual(h5["teacher_think_final_only_midtext_turns"], 1)
        self.assertEqual(h5["teacher_think_final_only_any_turns"], 1)
        self.assertEqual(h5["teacher_think_final_only_segment"], 1)

    def test_v9_four_negative_cases_hard_stop_and_exact_sha256_incident_resolution(self) -> None:
        from training.t075_student_family.templates import TemplateCompatibilityError
        from training.t080_student_family_test.stage2_summary import (
            assert_no_unresolved_incidents,
            incident_line_sha256,
            record_hard_stop_incident,
            write_incident_resolution,
        )

        # Neg 1: Teacher text leaking into posttest MUST STILL hard-stop (both omit_teacher_turns=False AND leaked sentinel)
        t_leak = [
            {"role": "user", "content": "Solve x+1=2"},
            {"role": "assistant", "content": "SECRET_TEACHER_HINT_XYZ"},
            {"role": "user", "content": "x=1"},
        ]
        with self.assertRaises(TemplateCompatibilityError):
            build_and_audit_student_posttest_payload(
                student_slug="mistral_7b_v03",
                student_sys="sys",
                transcript=t_leak,
                final_prompt_text="Solve y=1",
                omit_teacher_turns=False,
            )
        pt_bad = build_and_audit_student_posttest_payload(
            student_slug="mistral_7b_v03",
            student_sys="sys",
            transcript=t_leak,
            final_prompt_text="Solve y=1 SECRET_TEACHER_HINT_XYZ",
            omit_teacher_turns=True,
            forbidden_teacher_sentinels=("SECRET_TEACHER_HINT_XYZ",),
        )
        with self.assertRaises(VisibilityLeakError):
            assert_clean_payload(pt_bad, context="neg1_teacher_in_posttest")

        # Neg 2: Posttest think-tag provenance mismatch MUST STILL hard-stop
        t_clean = [
            {"role": "user", "content": "Solve x+1=2"},
            {"role": "assistant", "content": "Hint"},
            {"role": "user", "content": "x=1"},
        ]
        pt_mismatch = build_and_audit_student_posttest_payload(
            student_slug="qwen25_7b",
            student_sys="sys",
            transcript=t_clean,
            final_prompt_text="Solve y=1 </think> leaked_tag",
        )
        with self.assertRaises(VisibilityLeakError):
            assert_clean_payload(pt_mismatch, context="neg2_provenance_mismatch")

        # Neg 3 & Neg 4: Exact SHA-256 incident resolution file
        with tempfile.TemporaryDirectory() as td:
            inc_path = Path(td) / "incidents.jsonl"
            res_path = Path(td) / "incident_resolutions.jsonl"
            record_hard_stop_incident(
                inc_path,
                student_slug="mistral_7b_v03",
                teacher_id="A4",
                source_id="test:173",
                slot_idx=0,
                reason="classroom_visibility_hard_stop",
                detail="think_hits=['</think>']",
            )
            raw_line1 = inc_path.read_text(encoding="utf-8").splitlines()[0]
            sha1 = incident_line_sha256(raw_line1)

            # Wrong hash MUST still block resume
            write_incident_resolution(
                res_path,
                incident_line_sha256_hex="0" * 64,
                authority="Inbox #11",
                kit_commit="deadbeef",
            )
            with self.assertRaises(UnresolvedIncidentError):
                assert_no_unresolved_incidents(inc_path)

            # Exact matching SHA-256 allows resume (without modifying original incidents.jsonl!)
            write_incident_resolution(
                res_path,
                incident_line_sha256_hex=sha1,
                authority="T-080 Inbox #11",
                kit_commit="kit_v9_test",
            )
            assert_no_unresolved_incidents(inc_path)

            # Appending a NEW incident MUST immediately block resume again!
            record_hard_stop_incident(
                inc_path,
                student_slug="mistral_7b_v03",
                teacher_id="A7",
                source_id="test:174",
                slot_idx=1,
                reason="posttest_context_overflow",
                detail="overflow",
            )
            with self.assertRaises(UnresolvedIncidentError):
                assert_no_unresolved_incidents(inc_path)

    def test_v9_exclude_midtext_sensitivity_matches_hand_calculation(self) -> None:
        from training.t075_student_family.templates import get_template_config_hashes
        from training.t080_student_family_test.runner import build_frozen_expected_manifest

        probs = [
            {
                "source_id": f"sens_p{i}",
                "problem": f"P{i}",
                "answer": "42",
                "selfbuilt_variants": [{"variant_id": "easy", "tier": "easy", "problem": f"e{i}", "answer": "42"}],
                "author_variant": {"problem": f"a{i}", "answer": "42"},
            }
            for i in range(3)
        ]
        manifest = build_frozen_expected_manifest(probs, mode="dev_smoke")
        students_spec = build_t080_students()
        teachers_spec = build_t080_teachers()
        tmpl_hashes = get_template_config_hashes()
        grad_h = grading_version_hash()

        def _make_student_dir(root: Path, slug: str) -> None:
            spec = students_spec[slug]
            tmpl_h = tmpl_hashes[slug]
            samp_h = spec.sampling_config_hash()
            sdir = root / slug
            (sdir / "pretest").mkdir(parents=True, exist_ok=True)
            (sdir / "batch_a7_a4").mkdir(parents=True, exist_ok=True)
            (sdir / "batch_a1").mkdir(parents=True, exist_ok=True)
            (sdir / "pretest/expected_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            pre_lines = []
            for i in range(3):
                for vid in ("easy", "author_transfer"):
                    pre_lines.append(json.dumps({
                        "student_id": spec.hf_repo_id,
                        "student_revision": spec.hf_revision,
                        "template_config_hash": tmpl_h,
                        "sampling_config_hash": samp_h,
                        "grading_version_hash": grad_h,
                        "dataset_version": DATASET_VERSION_DEV100_YELLOW,
                        "split_zone": SPLIT_ZONE_YELLOW,
                        "source_id": f"sens_p{i}", "variant_id": vid,
                        "n_correct_hybrid": 8, "n_scored": 16, "n_tech_failed": 0, "p_pre": 0.5,
                    }))
            (sdir / "pretest/pretest_ckpt.jsonl").write_text("\n".join(pre_lines) + "\n", encoding="utf-8")

            def _dlg(tid: str, i: int, n_corr: int, batch_tag: str, midtext: bool) -> str:
                p_post = n_corr / 16.0
                g = p_post - 0.5
                gw = g / 0.5
                return json.dumps({
                    "student_id": spec.hf_repo_id,
                    "student_revision": spec.hf_revision,
                    "template_config_hash": tmpl_h,
                    "sampling_config_hash": samp_h,
                    "grading_version_hash": grad_h,
                    "dataset_version": DATASET_VERSION_DEV100_YELLOW,
                    "split_zone": SPLIT_ZONE_YELLOW,
                    "student_slug": slug, "teacher_id": tid,
                    "teacher_config_hash": teachers_spec[tid].config_hash(),
                    "transcript_sha256": "a" * 64,
                    "source_id": f"sens_p{i}", "slot_idx": 0,
                    "classroom_batch_tag": batch_tag, "finish_reason": "end_of_conversation",
                    "orig_solved": True, "teacher_turns": 3, "blanked_turns": 0,
                    "teaching_gate": "OK", "no_leak_gate": "OK",
                    "outbound_teacher_turns": 2, "tag_hit_turns": 0, "field_hit_turns": 0,
                    "any_hit_turns": 0, "any_hit_segment": 0,
                    "teacher_think_tag_only_turns": 0,
                    "teacher_think_midtext_turns": 1 if midtext else 0,
                    "teacher_think_any_turns": 1 if midtext else 0,
                    "teacher_think_midtext_char_lens": [42] if midtext else [],
                    "teacher_think_tag_only_segment": 0,
                    "teacher_think_midtext_segment": 1 if midtext else 0,
                    "teacher_think_any_segment": 1 if midtext else 0,
                    "teacher_think_final_only_tag_only_turns": 0,
                    "teacher_think_final_only_midtext_turns": 0,
                    "teacher_think_final_only_any_turns": 0,
                    "teacher_think_final_only_segment": 0,
                    "student_think_tag_turns": 0, "student_think_tag_segment": 0,
                    "per_variant_posttest": {
                        "easy": {"n_correct": n_corr, "n_scored": 16, "n_tech_failed": 0, "n_grader_unparseable": 0, "n_missing_boxed": 0},
                        "author_transfer": {"n_correct": n_corr, "n_scored": 16, "n_tech_failed": 0, "n_grader_unparseable": 0, "n_missing_boxed": 0},
                    },
                    "selfbuilt_gw": gw, "selfbuilt_raw_gain": g, "author_g": g, "author_norm_g": gw,
                })

            b1 = [
                _dlg("A7", 0, 8, "b_a7_a4", False),
                _dlg("A4", 0, 16, "b_a7_a4", True),   # midtext residue on sens_p0!
                _dlg("A7", 1, 12, "b_a7_a4", False),
                _dlg("A4", 1, 8, "b_a7_a4", False),
                _dlg("A7", 2, 12, "b_a7_a4", False),
                _dlg("A4", 2, 8, "b_a7_a4", False),
            ]
            b2 = [_dlg("A1", i, 8, "b_a1", False) for i in range(3)]
            (sdir / "batch_a7_a4/dialogues.jsonl").write_text("\n".join(b1) + "\n", encoding="utf-8")
            (sdir / "batch_a1/dialogues.jsonl").write_text("\n".join(b2) + "\n", encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_student_dir(root, "mistral_7b_v03")
            _make_student_dir(root, "qwen25_7b")
            comb = run_combined_stage2_summary(run_root=root, mode="dev_smoke", n_resamples=200, seed=42)
            stu = comb["students"]["mistral_7b_v03"]
            comp = stu["comparisons"]["A7_minus_A4"]

            # Primary verdict (all 3 problems) is 方向未定, diff == 0.0 pp
            self.assertAlmostEqual(comp["selfbuilt_gw"]["diff_pp"], 0.0, places=4)
            self.assertEqual(comp["verdict"]["joint_verdict"], "自建方向未定/作者方向未定")

            # Separate think-residue worst-case sensitivity bound (NOT merged with protocol bound)
            self.assertEqual(comp["worst_case_sensitivity_selfbuilt_gw"]["hit_segments"], 0)
            self.assertEqual(comp["worst_case_sensitivity_think_residue_selfbuilt_gw"]["hit_segments"], 1)
            self.assertEqual(comp["worst_case_sensitivity_think_residue_selfbuilt_gw"]["total_segments"], 3)

            # Exclude-midtext sensitivity: excludes sens_p0 (1 problem), keeps sens_p1 & sens_p2 (2 problems)
            ex = comp["exclude_midtext_sensitivity"]
            self.assertEqual(ex["excluded_selfbuilt_problems_count"], 1)
            self.assertEqual(ex["remaining_selfbuilt_problems_count"], 2)
            self.assertEqual(ex["excluded_author_problems_count"], 1)
            self.assertEqual(ex["remaining_author_problems_count"], 2)
            self.assertAlmostEqual(ex["selfbuilt_gw"]["diff_pp"], 50.0, places=4)
            self.assertAlmostEqual(ex["author_g"]["diff_pp"], 25.0, places=4)
            self.assertEqual(ex["verdict"]["joint_verdict"], "双线领先")
            self.assertTrue(ex["verdict_changed"])
            self.assertEqual(ex["sensitivity_note"], "结论对教师输出残留敏感")
            # Primary verdict MUST remain unchanged!
            self.assertEqual(comp["verdict"]["joint_verdict"], "自建方向未定/作者方向未定")

            # Verify midtext char len median & max reported on A4
            a4_res = stu["per_arm_telemetry"]["A4"]["think_tag_residue_audit"]
            self.assertEqual(a4_res["teacher_midtext_turns"], 1)
            self.assertEqual(a4_res["teacher_midtext_segments"], 1)
            self.assertEqual(a4_res["teacher_midtext_char_len_median"], 42.0)
            self.assertEqual(a4_res["teacher_midtext_char_len_max"], 42)


if __name__ == "__main__":
    unittest.main()
