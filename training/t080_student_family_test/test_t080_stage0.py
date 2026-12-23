"""T-080 Stage 0 Rework 1 comprehensive CPU unit & 18-segment fake-server E2E tests (0 GPU, 0 real model calls)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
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
    load_and_validate_resumable_dialogues,
    plan_resumable_pending_slots,
    validate_t080_pretest_table,
)
from training.t080_student_family_test.preflight import (
    PreflightGateError,
    check_disk_free_gib,
    check_gpus_idle,
    check_grading_packages,
    check_student_weight_hashes,
)
from training.t080_student_family_test.runner import (
    SimpleOpenAIClient,
    build_frozen_expected_manifest,
    resolve_mode_metadata,
    run_batch_async,
    run_offline_recompute_from_manifest,
    run_pretest_async,
)
from training.t080_student_family_test.scoring import (
    build_per_variant_record,
    classify_line_verdict,
    classify_student_joint_verdict,
    compute_dialogue_metrics_from_counts,
    compute_worst_case_sensitivity_bound,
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
    audit_transcript_teacher_hits,
    build_and_audit_gate_judge_payload,
    build_and_audit_student_classroom_payload,
    build_and_audit_student_posttest_payload,
    scan_teacher_outbound_text,
)


class TestT080ScoringParity(unittest.TestCase):
    """Direct numerical parity against routeA_reward.simple_reward.compute_weighted_norm_reward."""

    def test_single_variant_canonical_values_and_boundaries(self) -> None:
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

        pre_zero = {("p3", "hard"): {"n_correct_hybrid": 0, "n_scored": 16}}
        pv_zero = {"hard": build_per_variant_record(variant_id="hard", line="selfbuilt", n_correct=4, n_scored=16, n_tech_failed=0)}
        got_zero = compute_dialogue_metrics_from_counts(student_pretest_by_key=pre_zero, source_id="p3", per_variant_posttest=pv_zero)
        self.assertAlmostEqual(got_zero["selfbuilt_gw"], 0.25, places=12)

        pv_neg = {"easy": build_per_variant_record(variant_id="easy", line="selfbuilt", n_correct=4, n_scored=16, n_tech_failed=0)}
        got_neg = compute_dialogue_metrics_from_counts(student_pretest_by_key=pre, source_id="p1", per_variant_posttest=pv_neg)
        self.assertAlmostEqual(got_neg["selfbuilt_gw"], -0.25, places=12)

    def test_mixed_difficulty_multivariant_and_selfbuilt_only(self) -> None:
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

    def test_worst_case_sensitivity_bound_matches_t078_note2(self) -> None:
        # T-056 A7: 15/1996 segments -> selfbuilt max shift = 100 * 2 * 15 / 1996 = 1.503006 pp
        b_sb = compute_worst_case_sensitivity_bound(
            ci_low_pp=1.73, hit_segments=15, total_segments=1996, max_shift_per_segment=2.0
        )
        self.assertAlmostEqual(b_sb["worst_case_shift_pp"], 1.503006, places=4)
        self.assertAlmostEqual(b_sb["adjusted_ci_low_pp"], 1.73 - 1.503006, places=4)


class TestT080VisibilityAndInbox5Rules(unittest.TestCase):
    """Verify Inbox #4 item 3 & Inbox #5: count-only tags/fields, no false positives, student turns excluded."""

    def test_ordinary_teaching_prose_not_flagged_and_real_fields_counted(self) -> None:
        # Inbox #4 item 3 explicit counterexamples MUST NOT trigger any_hit
        ordinary_prose = [
            "Here is our plan: first factor the quadratic, then check both roots.",
            "Diagnosis: you dropped a minus sign when expanding (x - 3)^2.",
            "计划：先移项再合并同类项，看看系数是多少。",
            "Step 1: Let x = 5. Notice the phase angle is pi/4. In turn, y = 3.",
            "",
        ]
        for txt in ordinary_prose:
            scan = scan_teacher_outbound_text(txt)
            self.assertTrue(scan["hard_stop_ok"])
            self.assertFalse(scan["any_hit"], f"False positive on ordinary teaching prose: {txt!r} -> {scan}")

        # Genuine protocol tags & structured fields MUST be counted
        genuine_hits = [
            ("tag_hit", "Try again. [STATE_MEMORY] prev=1 [/STATE_MEMORY]"),
            ("field_hit", "Check the sign. diag=SIGN_ERR conf=0.85 PHASE_SCAFFOLD"),
            ("field_hit", "Internal: turn=2, step=3 -> verify root."),
            ("field_hit", "BACKBONE: quadratic\nDIAG: sign_error\nPHASE: S2\nPLAN: hint"),
            ("field_hit", "主干：因式分解\n诊断：符号错误"),
        ]
        for key, txt in genuine_hits:
            scan = scan_teacher_outbound_text(txt)
            self.assertTrue(scan[key], f"Missed {key} in: {txt!r}")
            self.assertTrue(scan["any_hit"])

    def test_student_turns_never_counted_as_teacher_hits_and_default_count_only(self) -> None:
        orig_prob = "ORIG_PROB_80"
        hw_prob = "HW_PROB_99"
        student_sys = "You are a student solving math problems."
        # Student turn contains structured field string, teacher turns are clean
        transcript_stu_field = [
            {"role": "user", "content": STUDENT_OPENING_TEMPLATE.format(problem=orig_prob)},
            {"role": "assistant", "content": "<think>SECRET_THINK</think>Here is our plan: factor x^2 - 4."},
            {"role": "user", "content": "I wrote diag=CONCEPT_GAP conf=0.90 PHASE_SCAFFOLD by accident."},
            {"role": "assistant", "content": "<think>SECRET_2</think>Diagnosis: check the sign on x = -2. <END_OF_CONVERSATION>"},
        ]
        hit_audit = audit_transcript_teacher_hits(transcript_stu_field)
        self.assertTrue(hit_audit["hard_stop_ok"])
        self.assertEqual(hit_audit["outbound_teacher_turns"], 1)  # only turn 1 is followed by a student reply
        self.assertEqual(hit_audit["any_hit_turns"], 0)
        self.assertEqual(hit_audit["any_hit_segment"], 0)

        # Teacher turn with genuine structured field: default count-only (ok=True), optional stop (ok=False)
        transcript_teacher_field = [
            {"role": "user", "content": STUDENT_OPENING_TEMPLATE.format(problem=orig_prob)},
            {"role": "assistant", "content": "<think>ok</think>Check signs. diag=SIGN_ERR conf=0.90"},
        ]
        cls_default = build_and_audit_student_classroom_payload(
            student_slug="mistral_7b_v03",
            student_sys=student_sys,
            transcript=transcript_teacher_field,
            stop_on_protocol_or_field_hit=False,
        )
        self.assertTrue(cls_default["ok"])
        self.assertEqual(cls_default["teacher_field_hit_turns"], 1)

        cls_strict = build_and_audit_student_classroom_payload(
            student_slug="mistral_7b_v03",
            student_sys=student_sys,
            transcript=transcript_teacher_field,
            stop_on_protocol_or_field_hit=True,
        )
        self.assertFalse(cls_strict["ok"])
        with self.assertRaises(VisibilityLeakError):
            assert_clean_payload(cls_strict, context="strict_mode")

        # Hard-stop: unstripped <think> in outbound text MUST ALWAYS fail even with count-only default
        cls_think_leak = build_and_audit_student_classroom_payload(
            student_slug="qwen25_7b",
            student_sys=student_sys,
            transcript=transcript_teacher_field,
            strip_fn=lambda s, **kw: s,  # broken stripper simulating think leak
            stop_on_protocol_or_field_hit=False,
        )
        self.assertFalse(cls_think_leak["ok"])
        with self.assertRaises(VisibilityLeakError):
            assert_clean_payload(cls_think_leak, context="think_leak")

        # Posttest hides teacher turns & retains student utterances + homework
        pt_audit = build_and_audit_student_posttest_payload(
            student_slug="mistral_7b_v03",
            student_sys=student_sys,
            transcript=transcript_stu_field,
            final_prompt_text=f"Solve: {hw_prob}",
            required_sentinels=(orig_prob, hw_prob),
            forbidden_teacher_sentinels=("factor x^2 - 4", "SECRET_THINK"),
        )
        assert_clean_payload(pt_audit, context="posttest_clean")
        self.assertTrue(pt_audit["has_hidden_placeholder"])


class TestT080FrozenCompletenessAndPreflightGates(unittest.TestCase):
    """Verify Inbox #4 items 2 & 4: frozen manifest completeness + hard-stop preflight gates."""

    def test_frozen_completeness_three_required_negative_cases(self) -> None:
        students = build_t080_students()
        teachers = build_t080_teachers()
        sp = students["mistral_7b_v03"]
        thash = get_template_config_hashes()["mistral_7b_v03"]
        shash = sp.sampling_config_hash()
        ghash = grading_version_hash()

        # Authoritative 3-problem manifest (each with easy + hard + author_transfer)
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
            pre_rows = []
            dlg_rows = []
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

            # Case 1: Only 2 problems supplied when manifest requires 3 -> MUST fail
            pre2, dlg2 = _make_pre_and_dlgs(probs[:2], ("A7", "A4", "A1"))
            p_pre, p_dlg = td_p / "pre1.jsonl", td_p / "dlg1.jsonl"
            p_pre.write_text("\n".join(json.dumps(r) for r in pre2) + "\n", encoding="utf-8")
            p_dlg.write_text("\n".join(json.dumps(r) for r in dlg2) + "\n", encoding="utf-8")
            with self.assertRaises((CacheIsolationError, ValueError)):
                run_offline_recompute_from_manifest(
                    mode="dev_smoke", student_slug="mistral_7b_v03", pretest_jsonl=p_pre, dialogue_jsonls=[p_dlg], expected_manifest=manifest, n_resamples=50
                )

            # Case 2: Missing 1 teacher (only A7 & A4, missing A1) -> MUST fail
            pre_ok, dlg_no_a1 = _make_pre_and_dlgs(probs, ("A7", "A4"))
            p_pre2, p_dlg2 = td_p / "pre2.jsonl", td_p / "dlg2.jsonl"
            p_pre2.write_text("\n".join(json.dumps(r) for r in pre_ok) + "\n", encoding="utf-8")
            p_dlg2.write_text("\n".join(json.dumps(r) for r in dlg_no_a1) + "\n", encoding="utf-8")
            with self.assertRaises((CacheIsolationError, ValueError)):
                run_offline_recompute_from_manifest(
                    mode="dev_smoke", student_slug="mistral_7b_v03", pretest_jsonl=p_pre2, dialogue_jsonls=[p_dlg2], expected_manifest=manifest, n_resamples=50
                )

            # Case 3: Same variant ('hard') missing from BOTH pretest and posttest -> MUST fail
            pre_drop, dlg_drop = _make_pre_and_dlgs(probs, ("A7", "A4", "A1"), drop_variant="hard")
            p_pre3, p_dlg3 = td_p / "pre3.jsonl", td_p / "dlg3.jsonl"
            p_pre3.write_text("\n".join(json.dumps(r) for r in pre_drop) + "\n", encoding="utf-8")
            p_dlg3.write_text("\n".join(json.dumps(r) for r in dlg_drop) + "\n", encoding="utf-8")
            with self.assertRaises((CacheIsolationError, ValueError)):
                run_offline_recompute_from_manifest(
                    mode="dev_smoke", student_slug="mistral_7b_v03", pretest_jsonl=p_pre3, dialogue_jsonls=[p_dlg3], expected_manifest=manifest, n_resamples=50
                )

            # Case 4: test_full rejects any manifest that does not have 1,982 keys / 499 selfbuilt / 493 author
            with self.assertRaises(ValueError):
                run_offline_recompute_from_manifest(
                    mode="test_full", student_slug="mistral_7b_v03", pretest_jsonl=p_pre2, dialogue_jsonls=[p_dlg2], expected_manifest=manifest, n_resamples=50
                )

    def test_preflight_hard_stop_gates(self) -> None:
        # 1) Wrong package version fails
        with self.assertRaises(PreflightGateError):
            check_grading_packages(version_fn=lambda p: "0.9.0" if p == "math-verify" else "1.10.2")
        ok_pkgs = check_grading_packages(version_fn=lambda p: "0.8.0" if p == "math-verify" else "1.10.2")
        self.assertEqual(ok_pkgs["math-verify"], "0.8.0")

        # 2) Disk free < 15 GiB fails
        @dataclass
        class _Usage:
            free: int

        with self.assertRaises(PreflightGateError):
            check_disk_free_gib(Path("."), min_free_gib=15.0, disk_usage_fn=lambda _: _Usage(free=10 * 1024 ** 3))
        ok_disk = check_disk_free_gib(Path("."), min_free_gib=15.0, disk_usage_fn=lambda _: _Usage(free=20 * 1024 ** 3))
        self.assertGreaterEqual(ok_disk["effective_free_gib"], 15.0)

        # 3) Busy GPU (>= 500 MiB) or active compute proc fails
        busy_mem = "\n".join(f"{i}, {0 if i < 7 else 612}" for i in range(8))
        with self.assertRaises(PreflightGateError):
            check_gpus_idle(smi_query_fn=lambda args: busy_mem if "memory.used" in args[0] else "")

        idle_mem = "\n".join(f"{i}, 0" for i in range(8))
        with self.assertRaises(PreflightGateError):
            check_gpus_idle(smi_query_fn=lambda args: idle_mem if "memory.used" in args[0] else "GPU-0, 12345, 100")

        ok_gpu = check_gpus_idle(smi_query_fn=lambda args: idle_mem if "memory.used" in args[0] else "")
        self.assertEqual(ok_gpu["gpu_count"], 8)

        # 4) Student weight SHA mismatch fails
        with tempfile.TemporaryDirectory() as td:
            f1 = Path(td) / "config.json"
            f1.write_text("{}", encoding="utf-8")

            @dataclass
            class _FakeSpec:
                local_weight_dir: str
                locked_file_sha256: dict

            with self.assertRaises(PreflightGateError):
                check_student_weight_hashes(
                    ("mistral_7b_v03",),
                    specs_override={"mistral_7b_v03": _FakeSpec(td, {"config.json": "0" * 64})},
                )


class TestT080EndToEndFakeServer18Segments(unittest.TestCase):
    """Inbox #4 item 5: full 18-segment local HTTP fake-server E2E test with resume & strict regrade."""

    def test_18_segments_e2e_with_interrupt_resume_regrade_and_a7_field_count(self) -> None:
        # Start a local fake OpenAI-compatible HTTP server on 127.0.0.1:0
        state = {"a7_injected_field": False, "teacher_turn_counter": {}}

        class _FakeOpenAIHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path.endswith("/chat/completions"):
                    n = int(body.get("n", 1))
                    resp = {
                        "choices": [
                            {"message": {"role": "assistant", "content": "Working out: \\boxed{42}"}}
                            for _ in range(n)
                        ]
                    }
                elif self.path.endswith("/completions"):
                    model = str(body.get("model") or "")
                    prompt = str(body.get("prompt") or "")
                    # Count assistant turns already in prompt to end cleanly at turn 4 (>= min 3)
                    n_asst = prompt.count("<|im_start|>assistant\n")
                    if n_asst >= 4:
                        txt = "<think>done</think>Great job! Final answer is \\boxed{42}. <END_OF_CONVERSATION><|im_end|>"
                    elif model == "tutor-a7-sft" and not state["a7_injected_field"]:
                        # Inject 1 genuine structured field on A7 outbound turn to verify count-only behavior
                        state["a7_injected_field"] = True
                        txt = "<think>step</think>Try factoring first. diag=SIGN_ERR conf=0.85<|im_end|>"
                    else:
                        txt = "<think>private reasoning</think>Here is our plan: check the next algebraic step.<|im_end|>"
                    resp = {"choices": [{"text": txt, "finish_reason": "stop"}]}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                out = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAIHandler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()

        @dataclass
        class _FakeGrade:
            correct: bool
            incorrect_format: bool = False
            is_unknown: bool = False
            technical_failure: bool = False

        class _OnceFlakyGrader:
            def __init__(self) -> None:
                self.injected_fail = False

            async def grade(self, prob: str, ans: str, text: str) -> _FakeGrade:
                if not self.injected_fail:
                    self.injected_fail = True
                    return _FakeGrade(correct=False, technical_failure=True)
                return _FakeGrade(correct=("\\boxed{42}" in text), technical_failure=False)

        class _FakeGateJudge:
            async def judge_both(self, *, messages, problem, answer, meta_id):
                return {"teaching": "OK", "no_leak": "OK", "gate_total_votes": 6, "gate_tech_failed_votes": 0}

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

        api_base = f"http://127.0.0.1:{port}/v1"
        cli = SimpleOpenAIClient(api_base)
        grader = _OnceFlakyGrader()
        gate_judge = _FakeGateJudge()

        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                total_segments_done = 0

                for slug, mname in (
                    ("mistral_7b_v03", "mistralai/Mistral-7B-Instruct-v0.3"),
                    ("qwen25_7b", "Qwen/Qwen2.5-7B-Instruct"),
                ):
                    stu_dir = root / slug
                    pre_res = asyncio.run(
                        run_pretest_async(
                            mode="dev_smoke",
                            allow_red_zone_test=False,
                            student_slug=slug,
                            problems=problems,
                            out_dir=stu_dir / "pretest",
                            student_clients=[cli],
                            student_model_name=mname,
                            grader=grader,
                            concurrency=2,
                        )
                    )
                    self.assertEqual(pre_res["status"], "OK")
                    self.assertEqual(pre_res["pretest_keys_completed"], 9)

                    # Interrupt & Resume on Batch 1 (A7+A4: 6 segments -> run 3, then resume remaining 3)
                    t_b1 = {"A7": [(cli, "tutor-a7-sft")], "A4": [(cli, "tutor-a4-eduardo")]}
                    part1 = asyncio.run(
                        run_batch_async(
                            mode="dev_smoke",
                            allow_red_zone_test=False,
                            student_slug=slug,
                            teacher_ids=("A7", "A4"),
                            batch_tag=f"smoke_{slug}_a7_a4",
                            problems=problems,
                            pretest_ckpt_path=stu_dir / "pretest/pretest_ckpt.jsonl",
                            out_dir=stu_dir / "batch_a7_a4",
                            teacher_clients_by_id=t_b1,
                            student_clients=[cli],
                            student_model_name=mname,
                            grader=grader,
                            gate_judge=gate_judge,
                            concurrency=2,
                            max_slots=3,
                        )
                    )
                    self.assertEqual(part1["completed_total"], 3)
                    self.assertEqual(part1["new_completed"], 3)

                    part2 = asyncio.run(
                        run_batch_async(
                            mode="dev_smoke",
                            allow_red_zone_test=False,
                            student_slug=slug,
                            teacher_ids=("A7", "A4"),
                            batch_tag=f"smoke_{slug}_a7_a4",
                            problems=problems,
                            pretest_ckpt_path=stu_dir / "pretest/pretest_ckpt.jsonl",
                            out_dir=stu_dir / "batch_a7_a4",
                            teacher_clients_by_id=t_b1,
                            student_clients=[cli],
                            student_model_name=mname,
                            grader=grader,
                            gate_judge=gate_judge,
                            concurrency=2,
                        )
                    )
                    self.assertEqual(part2["completed_total"], 6)
                    self.assertEqual(part2["new_completed"], 3)

                    # Batch 2 (A1 separate: 3 segments)
                    t_b2 = {"A1": [(cli, "tutor-a1-base")]}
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
                            teacher_clients_by_id=t_b2,
                            student_clients=[cli],
                            student_model_name=mname,
                            grader=grader,
                            gate_judge=gate_judge,
                            concurrency=2,
                        )
                    )
                    self.assertEqual(b2["completed_total"], 3)

                    # Offline independent recomputation against frozen manifest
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
                    self.assertEqual(recomp["total_posttest_tech_failed"], 0)
                    self.assertEqual(sum(v["n_dialogues"] for v in recomp["arm_stats"].values()), 9)
                    if slug == "mistral_7b_v03":
                        # Verify injected A7 structured field was counted without stopping!
                        self.assertEqual(recomp["arm_stats"]["A7"]["protocol_field_audit"]["any_hit_segments"], 1)
                        self.assertEqual(recomp["arm_stats"]["A4"]["protocol_field_audit"]["any_hit_segments"], 0)
                        self.assertEqual(recomp["arm_stats"]["A1"]["protocol_field_audit"]["any_hit_segments"], 0)
                        self.assertIn("worst_case_sensitivity_selfbuilt_gw", recomp["comparisons"]["A7_minus_A4"])
                    total_segments_done += 9

                self.assertEqual(total_segments_done, 18)
                self.assertTrue(grader.injected_fail)
        finally:
            server.shutdown()
            server.server_close()


class TestT080FrozenManifestAndBudgets(unittest.TestCase):
    """Verify exact frozen counts, deterministic config hash, and red-zone gate."""

    def test_frozen_counts_and_red_zone_gate(self) -> None:
        with self.assertRaises(PermissionError):
            resolve_mode_metadata("test_full", allow_red_zone_test=False)

        self.assertEqual(FULL_TEST_COUNTS["pretest_items_per_student"], 1982)
        self.assertEqual(FULL_TEST_COUNTS["pretest_attempts_both_students"], 63424)
        self.assertEqual(FULL_TEST_COUNTS["classrooms_both_students"], 11976)
        self.assertEqual(FULL_TEST_COUNTS["posttest_attempts_both_students"], 761088)

        th = get_template_config_hashes()
        m1 = export_t080_locked_manifest(th)
        m2 = export_t080_locked_manifest(th)
        self.assertEqual(m1["config_sha256"], m2["config_sha256"])
        self.assertEqual(len(build_t080_batching_plan()), 6)


if __name__ == "__main__":
    unittest.main()
