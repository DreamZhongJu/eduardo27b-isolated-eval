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
from training.t080_student_family_test.preflight import (
    PreflightGateError,
    check_disk_free_gib,
    check_gpus_idle,
    check_grading_packages,
    check_official_constructors_and_tokenizers,
    check_student_weight_hashes,
    parse_quota_s_free_gib,
)
from training.t080_student_family_test.runner import (
    DEFAULT_CONCURRENCY,
    build_frozen_expected_manifest,
    build_official_qwen4_judges,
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
    """Inbox #6 item 3 PASS CONDITION: byte-for-byte T-075 vs T-080 request parity across 3x2x4=24 cells."""

    def test_byte_for_byte_t075_vs_t080_matrix_with_official_judges(self) -> None:
        res = asyncio.run(run_byte_for_byte_parity_matrix())
        self.assertEqual(res["status"], "PARITY_OK")
        self.assertEqual(res["mismatches"], 0)
        self.assertEqual(res["pairs_covered"], 6)
        self.assertEqual(res["scenarios_covered"], 4)
        self.assertEqual(res["matrix_cells_verified"], 24)
        self.assertGreater(res["requests_compared"], 300)
        self.assertEqual(res["ref_matrix_sha256"], res["t080_matrix_sha256"])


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

        # Personal quota < 15G fails even when fs free = 100G
        quota_low = "Disk quotas for user u:\nFilesystem space quota limit\n/dev/sdb 290G 300G 350G 0 0 0\n"
        with self.assertRaises(PreflightGateError):
            check_disk_free_gib(
                Path("."),
                min_free_gib=15.0,
                disk_usage_fn=lambda _: _Usage(free=100 * 1024 ** 3),
                quota_s_fn=lambda: quota_low,
            )
        # Unreadable quota fails
        with self.assertRaises(PreflightGateError):
            check_disk_free_gib(
                Path("."),
                min_free_gib=15.0,
                disk_usage_fn=lambda _: _Usage(free=100 * 1024 ** 3),
                quota_s_fn=lambda: "quota: command not found",
            )
        # Both fs and personal quota >= 15G passes
        quota_ok = "Disk quotas for user u:\nFilesystem space quota limit\n/dev/sdb 268G 300G 350G 0 0 0\n"
        self.assertAlmostEqual(parse_quota_s_free_gib(quota_ok), 32.0, places=2)
        disk_ok = check_disk_free_gib(
            Path("."),
            min_free_gib=15.0,
            disk_usage_fn=lambda _: _Usage(free=100 * 1024 ** 3),
            quota_s_fn=lambda: quota_ok,
        )
        self.assertEqual(disk_ok["quota_free_gib"], 32.0)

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


if __name__ == "__main__":
    unittest.main()
