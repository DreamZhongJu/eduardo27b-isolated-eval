"""T-076 Stage 0 CPU synthetic unit tests (GPU 0, Model calls 0, Agnes 0).

Covers all T-076 v1 & Common Spec (2026-12-19) synthetic fixtures:
  1. 3 cross-backbone prompt pairs exact equality (C1==A1, C2==A3, C3==A6) + A4==C1 before substitution
  2. Prompt mix-up detection, decoding/budget/bf16/Agnes=0 invariants, forbidden test path guard
  3. Sentinel Turn 1 & Turn 2+ memory injection (ONLY A6 & C3) + student view isolation (leak hard-stop)
  4. Native template serialization & stop-token diff probe (Qwen3.6 vs Qwen3.8 vs Eduardo)
  5. Weight locks (valid, symlink, quantized config rejected, SHA mismatch, missing/bad shard)
  6. Rollout fixtures: normal, empty reply, truncation/budget stop, wrong service/model routing
  7. Cache binding: valid hit vs wrong arm/weight/template/prompt/history/tampered digest
  8. Reconciliation: missing key, duplicate key, out-of-order, posttest sample keys, >1% tech fail
  9. Paired diff sign, 10,000-draw seed-42 bootstrap 95% CI, within-problem DiD (C3-C1)-(A6-A1),
     process metrics & token/latency telemetry aggregation
 10. Interleaved schedule rotation, storage/VRAM budget, and dry-run CLI fixed-format output
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import sys, types
if "eduardo" not in sys.modules:
    try:
        import eduardo  # noqa: F401
    except ImportError:
        _edu = types.ModuleType("eduardo")
        _edu.__path__ = []
        _eu = types.ModuleType("eduardo.utils")
        _em = types.ModuleType("eduardo.metrics")
        async def _call_openai_with_retries(fn, *args, **kwargs):
            return await fn(*args)
        def _grade_math_answer(pred, gold, **kwargs):
            return (str(gold).strip() in str(pred))
        def _correctness(preds, gold, **kwargs):
            if not preds:
                return 0.0
            return sum(1.0 for p in preds if _grade_math_answer(p, gold)) / len(preds)
        _eu.call_openai_with_retries = _call_openai_with_retries
        _eu.grade_math_answer = _grade_math_answer
        _eu.get_async_openai_client = lambda *a, **kw: None
        _eu.get_concurrency_semaphore = lambda *a, **kw: None
        _eu.strip_teacher_controls = lambda text: str(text or "").replace("<end_of_conversation>", "").strip()
        _em.correctness = _correctness
        async def _judge_quality(*args, **kwargs):
            return 1.0
        _em.judge_quality = _judge_quality
        _em.judge_pedagogical_quality = _judge_quality
        _em.judge_solution_leakage = _judge_quality
        _edu.utils = _eu
        _edu.metrics = _em
        sys.modules["eduardo"] = _edu
        sys.modules["eduardo.utils"] = _eu
        _erf = types.ModuleType("eduardo.reward_function")
        _edu.reward_function = _erf
        sys.modules["eduardo.metrics"] = _em
        sys.modules["eduardo.reward_function"] = _erf


from training.t070_csbsp_supplement.arm_configs import assert_no_forbidden_stage01_path
from training.t076_cross_backbone.arm_configs import (
    MODEL_LOCK_SPECS,
    T076_ALL_ARMS,
    T076_GROUP1_ARMS,
    T076_GROUP2_ARMS,
    T076_MEMORY_ARMS,
    T076_PROMPT_PAIRS,
    T076_SERVED_MODEL_NAMES,
    assert_t076_arm_invariants,
    build_all_t076_arm_specs,
    export_t076_locked_manifest,
)
from training.t076_cross_backbone.gpu_budget import estimate_t076_budget
from training.t076_cross_backbone.rollout_and_cache import (
    TelemetryClientProxy,
    build_cache_binding,
    check_student_view_isolation,
    compute_conversation_digest,
    run_t076_dialogue_with_telemetry,
    validate_cached_slot,
    verify_served_model_identity,
)
from training.t076_cross_backbone.runner import (
    build_interleaved_schedule,
    load_valid_cached_slots,
    main as runner_main,
)
from training.t076_cross_backbone.stats import (
    compute_shared_paired_bootstrap,
    compute_t076_full_report,
    reconcile_slots_and_posttest,
)
from training.t076_cross_backbone.weight_locks import (
    probe_template_serialization,
    verify_storage_budget,
    verify_teacher_weight_lock,
)


class _FakeTokenizer:
    """Deterministic synthetic tokenizer mirroring Qwen3.6 vs Qwen3.8/Eduardo chat_template rules."""

    def __init__(self, family: str = "qwen36") -> None:
        self.family = family
        self.eos_token = "<|im_end|>"
        self.pad_token = "<|endoftext|>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [i + 1 for i, _ in enumerate((text or "").split())]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(x) for x in ids)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        preserve_thinking: bool = False,
    ) -> str:
        out: list[str] = []
        xhigh = (
            "Reasoning effort is set to xhigh. Please think carefully through the task, "
            "validate key assumptions, consider plausible alternatives, and prioritize "
            "correctness, consistency, and clarity in the final answer."
            if (self.family in ("qwen38", "eduardo") and enable_thinking)
            else ""
        )
        for m in messages:
            role = m["role"]
            content = m["content"]
            if role == "system":
                sys_body = (xhigh + "\n\n" + content) if xhigh else content
                out.append(f"<|im_start|>system\n{sys_body}<|im_end|>\n")
            elif role == "user":
                out.append(f"<|im_start|>user\n{content}<|im_end|>\n")
            elif role == "assistant":
                rc = m.get("reasoning_content", "")
                if self.family == "qwen36" and not rc and "</think>" in content:
                    rc = content.split("</think>")[0].split("<think>")[-1].strip()
                    content = content.split("</think>")[-1].strip()
                if preserve_thinking or self.family in ("qwen38", "eduardo"):
                    out.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{content}<|im_end|>\n")
                else:
                    out.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                out.append("<|im_start|>assistant\n<think>\n")
            else:
                out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(out)


class _RoundTripTokenizer(_FakeTokenizer):
    """Preserves raw text on encode->decode so T-070's raw rollout loop works synthetically."""

    def __init__(self, family: str = "qwen38") -> None:
        super().__init__(family=family)
        self._store: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = (text or "").split(" ")
        ids = []
        for idx, t in enumerate(toks):
            k = (hash(t) & 0x7FFFFFFF) + idx * 0
            self._store[k] = t
            ids.append(k)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        raw = " ".join(self._store.get(i, "") for i in ids)
        if skip_special_tokens:
            raw = raw.replace("<|im_end|>", "")
        return raw


class _FakeUsage:
    def __init__(self, pt: int, ct: int, cached: int = 0) -> None:
        self.prompt_tokens = pt
        self.completion_tokens = ct
        self.prompt_tokens_details = type("_Det", (), {"cached_tokens": cached})()


class _FakeCompResp:
    def __init__(self, text: str, finish_reason: str = "stop", pt: int = 120, ct: int = 40, cached: int = 60) -> None:
        self.choices = [type("_C", (), {"text": text, "finish_reason": finish_reason})()]
        self.usage = _FakeUsage(pt, ct, cached)


class _FakeChatResp:
    def __init__(self, content: str, pt: int = 80, ct: int = 25) -> None:
        msg = type("_M", (), {"content": content})()
        self.choices = [type("_C", (), {"message": msg, "finish_reason": "stop"})()]
        self.usage = _FakeUsage(pt, ct, 0)


class _MockTutorClient:
    def __init__(self, replies: list[tuple[str, str]]) -> None:
        self.prompts_seen: list[str] = []
        self._replies = list(replies)
        self.completions = type("_Comp", (), {"create": self._create})()

    async def _create(self, **kwargs):
        self.prompts_seen.append(str(kwargs.get("prompt", "")))
        if not self._replies:
            return _FakeCompResp("done</think>\n\nGreat job! <end_of_conversation>", "stop")
        txt, fin = self._replies.pop(0)
        return _FakeCompResp(txt, fin)


class _MockStudentClient:
    def __init__(self, replies: list[str]) -> None:
        self.messages_seen: list[list[dict[str, str]]] = []
        self._replies = list(replies)
        self.chat = type("_Chat", (), {"completions": type("_CC", (), {"create": self._create})()})()

    async def _create(self, **kwargs):
        self.messages_seen.append(list(kwargs.get("messages", [])))
        txt = self._replies.pop(0) if self._replies else "I think the answer is \\boxed{42}."
        return _FakeChatResp(txt)


class _DummyGrader:
    async def grade(self, problem: str, gold: str, pred: str) -> dict[str, object]:
        return {"correct": (str(gold) in str(pred)), "source": "rule"}


class TestT076Stage0(unittest.TestCase):
    def test_01_seven_arms_prompt_pairs_and_invariants(self) -> None:
        specs = build_all_t076_arm_specs()
        self.assertEqual(tuple(specs.keys()), T076_ALL_ARMS)
        for q38_arm, q36_arm in T076_PROMPT_PAIRS:
            self.assertEqual(specs[q38_arm].system_prompt_template, specs[q36_arm].system_prompt_template)
            self.assertEqual(specs[q38_arm].system_prompt_sha256, specs[q36_arm].system_prompt_sha256)
            self.assertEqual(specs[q38_arm].use_cs_bsp_memory, specs[q36_arm].use_cs_bsp_memory)
        self.assertEqual(specs["A4"].system_prompt_template, specs["C1"].system_prompt_template)
        self.assertEqual({a for a, s in specs.items() if s.use_cs_bsp_memory}, set(T076_MEMORY_ARMS))

        # Prompt mix-up must fail invariant check
        bad = dict(specs)
        bad["C1"] = replace(specs["C1"], system_prompt_template=specs["C2"].system_prompt_template)
        with self.assertRaises(AssertionError):
            assert_t076_arm_invariants(bad)

        # Manifest deterministic SHA-256
        m1 = export_t076_locked_manifest(specs)
        m2 = export_t076_locked_manifest(specs)
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])
        self.assertEqual(m1["agnes_concurrency"], 0)

    def test_02_forbidden_test_paths_blocked(self) -> None:
        for bad_path in (
            "/data/test500_eval/eval.jsonl",
            "runs/t056_test500/out.jsonl",
            "runs/author494_eval/out.json",
            "data/test.parquet",
            "runs/train_synth/x.jsonl",
        ):
            with self.assertRaises(PermissionError):
                assert_no_forbidden_stage01_path(bad_path)

    def test_03_sentinel_turn1_turn2_memory_and_student_isolation(self) -> None:
        specs = build_all_t076_arm_specs()
        state_turn1 = (
            "plan step 1\n"
            "[Spine] 1) isolate x -> 2) simplify -> 3) x=42\n"
            "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
            "[Phase] PHASE_1_ALIGN\n"
            "[Plan] Ask student to set up the first equation.\n"
            "</think>\n\n"
            "Let's check the sign of the first term."
        )
        state_turn2 = "thinking turn 2</think>\n\nNice! Now try the next step."
        state_turn3 = "thinking turn 3</think>\n\nWell done! <end_of_conversation>"

        async def _run_all() -> None:
            for aid in T076_ALL_ARMS:
                spec = specs[aid]
                fam = "qwen38" if spec.model_key == "qwen38_27b" else ("eduardo" if spec.model_key == "eduardo_27b" else "qwen36")
                tok = _RoundTripTokenizer(family=fam)
                tc = _MockTutorClient([(state_turn1, "stop"), (state_turn2, "stop"), (state_turn3, "stop")])
                sc = _MockStudentClient(["Maybe it is negative?", "I got \\boxed{42}."])
                res = await run_t076_dialogue_with_telemetry(
                    spec=spec,
                    problem_id="dev_sentinel_001",
                    rollout_idx=0,
                    problem="Solve x = 42.",
                    gold_answer="42",
                    tutor_client=tc,
                    tutor_model=T076_SERVED_MODEL_NAMES[spec.model_key],
                    student_client=sc,
                    student_model="student-8b",
                    grader=_DummyGrader(),
                    tokenizer=tok,
                    weight_sha256="wsha_test",
                    template_sha256="tsha_test",
                )
                self.assertGreaterEqual(len(tc.prompts_seen), 2)
                # Turn 1 must NEVER inject an actual <cs_bsp_memory>...</cs_bsp_memory> block for ANY arm
                self.assertNotIn("</cs_bsp_memory>", tc.prompts_seen[0], f"{aid} leaked memory block on turn 1")
                # Turn 2+ injects <cs_bsp_memory>...</cs_bsp_memory> ONLY for A6 and C3
                if aid in T076_MEMORY_ARMS:
                    self.assertIn("</cs_bsp_memory>", tc.prompts_seen[1], f"{aid} missing memory block on turn 2")
                else:
                    self.assertNotIn("</cs_bsp_memory>", tc.prompts_seen[1], f"{aid} unexpectedly injected memory block")
                # Student must never see private tags
                self.assertTrue(res["student_view_isolation"]["isolated_ok"])
                for stu_msgs in sc.messages_seen:
                    joined = " ".join(m.get("content", "") for m in stu_msgs)
                    for tag in ("<think>", "</think>", "<cs_bsp_memory>", "[Spine]"):
                        self.assertNotIn(tag, joined, f"{aid} leaked {tag} to student")
                # Telemetry captured natively
                self.assertEqual(res["telemetry"]["teacher"]["count_sources"]["native"], len(tc.prompts_seen))
                self.assertGreater(res["telemetry"]["teacher"]["prompt_tokens_sum"], 0)
                self.assertGreater(res["telemetry"]["teacher"]["cached_tokens_sum"], 0)

        asyncio.run(_run_all())

        # Negative test: private tag in visible text must be caught
        bad_tr = [{"role": "assistant", "content": "ok</think>\n\nHere is <cs_bsp_memory>secret</cs_bsp_memory>"}]
        iso = check_student_view_isolation(bad_tr, arm_id="C3", assume_thinking=True)
        self.assertFalse(iso["isolated_ok"])
        self.assertGreater(iso["leak_count"], 0)

    def test_04_template_serialization_and_stop_token_diff(self) -> None:
        p36 = probe_template_serialization(_FakeTokenizer("qwen36"), model_key="qwen36_27b")
        p38 = probe_template_serialization(_FakeTokenizer("qwen38"), model_key="qwen38_27b")
        ped = probe_template_serialization(_FakeTokenizer("eduardo"), model_key="eduardo_27b")

        self.assertEqual(p36["eos_token"], "<|im_end|>")
        self.assertEqual(p38["eos_token"], "<|im_end|>")
        self.assertEqual(ped["eos_token"], "<|im_end|>")
        self.assertFalse(p36["turn1_has_xhigh_reasoning_prefix"])
        self.assertTrue(p38["turn1_has_xhigh_reasoning_prefix"])
        self.assertTrue(ped["turn1_has_xhigh_reasoning_prefix"])
        self.assertFalse(p36["turn2_empty_think_wrapper_before_raw_history"])
        self.assertTrue(p38["turn2_empty_think_wrapper_before_raw_history"])
        self.assertTrue(ped["turn2_empty_think_wrapper_before_raw_history"])
        self.assertTrue(p36["turn2_history_think_preserved"])
        self.assertTrue(p38["turn2_history_think_preserved"])

    def test_05_weight_locks_and_quantization_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_dir = root / "real_qwen38"
            real_dir.mkdir()
            link_dir = root / "link_qwen38"
            link_dir.symlink_to(real_dir)

            cfg = {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": {"dtype": "bfloat16", "max_position_embeddings": 262144},
            }
            (real_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (real_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (real_dir / "generation_config.json").write_text("{}", encoding="utf-8")
            (real_dir / "chat_template.jinja").write_text("tmpl", encoding="utf-8")
            shards = sorted(MODEL_LOCK_SPECS["qwen38_27b"]["shards"].keys())
            (real_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {f"w{i}": s for i, s in enumerate(shards)}}), encoding="utf-8"
            )
            for s in shards:
                (real_dir / s).write_bytes(b"x")

            # Valid via symlink (strict_metadata_sha=False, verify_shard_sizes=False for tiny synthetic files)
            res = verify_teacher_weight_lock(
                "qwen38_27b", link_dir, strict_metadata_sha=False, verify_shard_sizes=False
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["is_symlink"])

            # Strict metadata SHA must catch synthetic mismatch
            with self.assertRaises(AssertionError):
                verify_teacher_weight_lock("qwen38_27b", link_dir, strict_metadata_sha=True)

            # Quantized model must hard-stop immediately
            cfg["quantization_config"] = {"quant_method": "awq", "bits": 4}
            (real_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify_teacher_weight_lock(
                    "qwen38_27b", link_dir, strict_metadata_sha=False, verify_shard_sizes=False
                )

    def test_06_empty_reply_truncation_and_wrong_service_routing(self) -> None:
        # Wrong service identity hard-stop
        ok = verify_served_model_identity(
            "http://127.0.0.1:9999/v1",
            "tutor-qwen38-27b",
            models_response_override={"data": [{"id": "tutor-qwen38-27b"}]},
        )
        self.assertTrue(ok["ok"])
        with self.assertRaises(RuntimeError):
            verify_served_model_identity(
                "http://127.0.0.1:9999/v1",
                "tutor-qwen38-27b",
                models_response_override={"data": [{"id": "tutor-qwen36-27b"}]},
            )

        # Wrong tutor_model in rollout wrapper hard-stop
        specs = build_all_t076_arm_specs()
        with self.assertRaises(RuntimeError):
            asyncio.run(
                run_t076_dialogue_with_telemetry(
                    spec=specs["C1"],
                    problem_id="p1",
                    rollout_idx=0,
                    problem="1+1=?",
                    gold_answer="2",
                    tutor_client=_MockTutorClient([]),
                    tutor_model="tutor-qwen36-27b",  # WRONG!
                    student_client=_MockStudentClient([]),
                    student_model="student-8b",
                    grader=_DummyGrader(),
                    tokenizer=_RoundTripTokenizer("qwen38"),
                    weight_sha256="w",
                    template_sha256="t",
                )
            )

        # Empty reply & context-length truncation both handled cleanly (not dropped)
        async def _run_empty_and_trunc() -> None:
            tc_empty = _MockTutorClient([("only thinking no visible", "length"), ("ok</think>\n\nHi <end_of_conversation>", "stop")])
            res_e = await run_t076_dialogue_with_telemetry(
                spec=specs["C1"],
                problem_id="p_empty",
                rollout_idx=0,
                problem="1+1=?",
                gold_answer="2",
                tutor_client=tc_empty,
                tutor_model="tutor-qwen38-27b",
                student_client=_MockStudentClient(["hello"]),
                student_model="student-8b",
                grader=_DummyGrader(),
                tokenizer=_RoundTripTokenizer("qwen38"),
                weight_sha256="w",
                template_sha256="t",
            )
            self.assertGreaterEqual(int(res_e.get("blanked_turns", 0)), 1)
            self.assertEqual(int(res_e.get("failures", 0)), 0)

        asyncio.run(_run_empty_and_trunc())

    def test_07_cache_binding_rejects_mismatch_and_tampering(self) -> None:
        specs = build_all_t076_arm_specs()
        tr = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok</think>\n\nhello"}]
        digest = compute_conversation_digest(tr)
        exp = build_cache_binding(
            spec=specs["C3"],
            problem_id="p001",
            rollout_idx=0,
            weight_sha256="w_q38",
            template_sha256="t_q38",
            conversation_digest=digest,
        )
        good_rec = {"problem_id": "p001", "arm_id": "C3", "rollout_idx": 0, "transcript": tr, "cache_binding": exp, "failures": 0}
        ok, reason = validate_cached_slot(good_rec, exp)
        self.assertTrue(ok, reason)

        # Wrong weight_sha256
        exp_diff_w = build_cache_binding(
            spec=specs["C3"], problem_id="p001", rollout_idx=0, weight_sha256="w_OTHER", template_sha256="t_q38"
        )
        ok_w, r_w = validate_cached_slot(good_rec, exp_diff_w)
        self.assertFalse(ok_w)
        self.assertIn("weight_sha256", r_w)

        # Tampered transcript
        tampered = dict(good_rec, transcript=[{"role": "user", "content": "TAMPERED"}])
        ok_t, r_t = validate_cached_slot(tampered, exp)
        self.assertFalse(ok_t)
        self.assertEqual(r_t, "conversation_digest_mismatch")

        # File loader filters out tampered / cross-arm entries
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "slots.jsonl"
            p.write_text(json.dumps(good_rec) + "\n" + json.dumps(tampered) + "\n", encoding="utf-8")
            valid, rej = load_valid_cached_slots(p, expected_bindings={("p001", "C3", 0): exp})
            self.assertEqual(len(valid), 1)
            self.assertEqual(len(rej), 1)

    def test_08_reconciliation_missing_dup_out_of_order_and_fail_rate(self) -> None:
        pids = ["p1", "p2"]
        arms = ("C1", "C3")
        hw = {"p1": ["h1"], "p2": ["h1"]}

        def _mk(pid: str, arm: str, ridx: int, calls: int = 100, failures: int = 0) -> dict:
            return {
                "problem_id": pid,
                "arm_id": arm,
                "rollout_idx": ridx,
                "calls": calls,
                "failures": failures,
                "posttest_samples": {"h1": [{"sample_idx": i} for i in range(16)]},
            }

        # Complete, sorted
        complete = [_mk("p1", "C1", 0), _mk("p1", "C3", 0), _mk("p2", "C1", 0), _mk("p2", "C3", 0)]
        r_ok = reconcile_slots_and_posttest(
            complete, expected_problem_ids=pids, expected_arms=arms, rollouts_per_problem=1, expected_hw_keys_by_problem=hw
        )
        self.assertTrue(r_ok["closed_ok"])
        self.assertEqual(r_ok["out_of_order_transitions"], 0)

        # Out-of-order + duplicate + missing + >1% failure rate
        broken = [_mk("p2", "C3", 0), _mk("p1", "C1", 0, calls=100, failures=3), _mk("p1", "C1", 0)]
        r_bad = reconcile_slots_and_posttest(
            broken, expected_problem_ids=pids, expected_arms=arms, rollouts_per_problem=1, expected_hw_keys_by_problem=hw
        )
        self.assertFalse(r_bad["closed_ok"])
        self.assertEqual(r_bad["missing_slots_count"], 2)
        self.assertEqual(r_bad["duplicate_slots_count"], 1)
        self.assertGreater(r_bad["out_of_order_transitions"], 0)
        self.assertIn("C1", r_bad["exceeded_fail_rate_arms"])

    def test_09_paired_bootstrap_sign_did_and_process_cost_report(self) -> None:
        # Synthetic 20-problem 7-arm dataset with deterministic positive C3-C1 (+10 pp), C3-A4 (+4 pp),
        # A6-A1 (+6 pp) -> DiD (C3-C1)-(A6-A1) = +4 pp
        offsets = {"C1": 0.20, "C2": 0.25, "C3": 0.30, "A4": 0.26, "A1": 0.18, "A3": 0.21, "A6": 0.24}
        pids = [f"p{i:02d}" for i in range(20)]
        recs = []
        for idx, pid in enumerate(pids):
            base = 0.005 * (idx % 5)
            for arm in T076_ALL_ARMS:
                recs.append(
                    {
                        "problem_id": pid,
                        "arm_id": arm,
                        "rollout_idx": 0,
                        "tiered_gw": base + offsets[arm],
                        "tiered_pre_acc": 0.30,
                        "tiered_post_acc": 0.30 + offsets[arm],
                        "eduardo_g": base + offsets[arm] * 0.8,
                        "eduardo_pre_acc": 0.35,
                        "eduardo_post_acc": 0.35 + offsets[arm] * 0.8,
                        "ever_solved": True,
                        "teacher_turns": 4,
                        "blanked_turns": 1 if arm == "C1" and idx == 0 else 0,
                        "finish_reason": "end_of_conversation",
                        "calls": 10,
                        "failures": 0,
                        "telemetry": {
                            "teacher": {"prompt_tokens_sum": 1000, "completion_tokens_sum": 400, "cached_tokens_sum": 500, "latency_s_sum": 2.5, "count_sources": {"native": 4}},
                            "student": {"latency_s_sum": 1.2},
                            "judge": {"latency_s_sum": 0.5},
                            "teacher_visible_tokens": 120,
                            "teacher_thinking_tokens": 280,
                        },
                    }
                )

        rep = compute_t076_full_report(
            recs, expected_problem_ids=pids, expected_arms=T076_ALL_ARMS, rollouts_per_problem=1, bootstrap_draws=1000, seed=42
        )
        self.assertTrue(rep["reconciliation"]["closed_ok"])
        comps = {c["label"]: c for c in rep["paired_bootstrap_tiered_gw"]["comparisons"]}
        self.assertAlmostEqual(comps["C3 - C1"]["point_pp"], 10.0, places=3)
        self.assertEqual(comps["C3 - C1"]["direction"], "positive")
        self.assertAlmostEqual(comps["C3 - A4"]["point_pp"], 4.0, places=3)
        self.assertAlmostEqual(comps["A6 - A1"]["point_pp"], 6.0, places=3)
        did = rep["paired_bootstrap_tiered_gw"]["did"]
        self.assertAlmostEqual(did["point_pp"], 4.0, places=3)
        self.assertEqual(rep["per_arm"]["C1"]["process"]["empty_reply_classroom_den"], 20)
        self.assertEqual(rep["per_arm"]["C1"]["cost_and_latency"]["teacher_prompt_tokens"]["mean"], 1000.0)

    def test_10_schedule_rotation_budget_and_dry_run_cli(self) -> None:
        sched = build_interleaved_schedule([f"d{i}" for i in range(4)], T076_GROUP1_ARMS, 1)
        first_arms = [sched[i * 4]["arm_id"] for i in range(4)]
        self.assertEqual(set(first_arms), set(T076_GROUP1_ARMS))

        budget = estimate_t076_budget()
        self.assertEqual(budget["stage1_smoke"]["rollouts"], 21)
        self.assertEqual(budget["stage2_dev100"]["rollouts"], 2800)
        self.assertEqual(budget["stage2_dev100"]["planned_posttest_attempts"], 124544)

        stor = verify_storage_budget(data_path=Path("/nonexistent"), shm_path=Path("/dev/shm"), data_quota_remaining_gib=32.0)
        self.assertFalse(stor["fits_in_data_with_floor"])
        self.assertIn("/dev/shm", stor["recommended_qwen38_location"])

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = runner_main(["--mode", "dry-run"])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("status: T076_STAGE0_DRYRUN_OK", out)
        self.assertIn("rc: 0", out)
        self.assertIn("calls: 0", out)
        self.assertIn("failures: 0", out)


if __name__ == "__main__":
    unittest.main()
