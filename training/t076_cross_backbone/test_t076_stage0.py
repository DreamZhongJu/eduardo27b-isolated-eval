"""T-076 Stage 0 CPU synthetic unit tests. `TestT076V9` covers rework 6 item by item; the live entry is
tested separately in `test_t076_live_fake.py`.

Covers:
  1. 7-arm prompt pairs & invariants
  2. Forbidden test/train path guard
  3. Sentinel Turn 1 & Turn 2+ memory isolation + non-empty `messages` contract + student isolation
  4. Native template serialization & stop-token diff probe
  5. Weight locks (18-shard LFS SHA-256, quantization rejection) + strict T-051 frozen pretest:
     - valid 278 keys with T-051 writer fields + confirmed SHA-256
     - negative: missing SHA-256 (default Stage 1/2), wrong SHA-256, wrong provenance metadata,
       `grader_tech_failed=1`, `k_samples=15`, `student_calls=15` -> ok=False & CLI rc=2
  6. Empty reply (normal blanking allowed) & wrong service routing hard-stop
  7. Two-group 7x3=21 E2E parity vs T-070, 1,008/1,008 closure, idempotent resume
  8. Inbox #3 #1: <1% terminal grader failure (default retries=2) -> NOT counted as wrong (None score),
     closed_ok=False, comparable_results_valid=False, rc=2; then partial resume fills ONLY failed samples
     while keeping original dialogue & preserving cumulative failure history; next restart = 0 recompute
  9. Inbox #3 #2: transient first-attempt failure -> retry succeeds -> restart = 0 recompute & history kept;
     tampering 1 `correct` flag, 1 `tiered_gw`, or 1 `messages` item -> rejected & recomputed (no fake score)
 10. Inbox #3 #1 (live >1%): default retries=2 & smoke concurrency=4 halts immediately on per-request monitor
 11. Reconciliation negatives: missing whole block, missing 1 attempt, duplicate raw key
 12. Paired bootstrap (seed=42, DiD), interleaved rotation, dry-run CLI
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

if "eduardo" not in sys.modules:
    try:
        import eduardo  # noqa: F401
    except ImportError:
        _edu = types.ModuleType("eduardo")
        _edu.__path__ = []
        _eu = types.ModuleType("eduardo.utils")
        _em = types.ModuleType("eduardo.metrics")
        _erf = types.ModuleType("eduardo.reward_function")

        async def _call_openai_with_retries(fn, *args, **kwargs):
            return await fn(*args)

        def _grade_math_answer(pred, gold, **kwargs):
            return str(gold).strip() in str(pred)

        def _correctness(preds, gold, **kwargs):
            return (sum(1.0 for p in preds if _grade_math_answer(p, gold)) / len(preds)) if preds else 0.0

        async def _judge_quality(*args, **kwargs):
            return 1.0

        _eu.call_openai_with_retries = _call_openai_with_retries
        _eu.grade_math_answer = _grade_math_answer
        _eu.get_async_openai_client = lambda *a, **kw: None
        _eu.get_concurrency_semaphore = lambda *a, **kw: None
        _eu.strip_teacher_controls = lambda text: str(text or "").replace("<end_of_conversation>", "").strip()
        _em.correctness = _correctness
        _em.judge_quality = _judge_quality
        _em.judge_pedagogical_quality = _judge_quality
        _em.judge_solution_leakage = _judge_quality
        _edu.utils = _eu
        _edu.metrics = _em
        _edu.reward_function = _erf
        sys.modules["eduardo"] = _edu
        sys.modules["eduardo.utils"] = _eu
        sys.modules["eduardo.metrics"] = _em
        sys.modules["eduardo.reward_function"] = _erf

from training.t070_csbsp_supplement.arm_configs import assert_no_forbidden_stage01_path
from training.t070_csbsp_supplement.live_rollout import evaluate_dialogue_posttest_mode
from training.t076_cross_backbone.arm_configs import (
    MODEL_LOCK_SPECS,
    T076_ALL_ARMS,
    T076_GROUP1_ARMS,
    T076_MEMORY_ARMS,
    T076_REFERENCE_T070_PROMPT_MAP,
    T076_SERVED_MODEL_NAMES,
    assert_t076_arm_invariants,
    build_all_t076_arm_specs,
    export_t076_locked_manifest,
)
from training.t076_cross_backbone.rollout_and_cache import (
    LiveArmMonitor,
    PrivateTagLeakAbort,
    check_student_view_isolation,
    compute_conversation_digest,
    find_private_tags,
    run_t076_dialogue_with_telemetry,
    run_t076_posttest_standard_with_samples,
    validate_cached_slot,
    verify_served_model_identity,
)
from training.t076_cross_backbone.path_guards import RUN_ROOT
from training.t076_cross_backbone.runner import (
    build_interleaved_schedule,
    execute_group_run,
    main as runner_main,
    select_group_arms,
)
from training.t076_cross_backbone.stats import (
    compute_t076_full_report,
    reconcile_slots_and_posttest,
)
from training.t076_cross_backbone.weight_locks import (
    T076HardStop,
    assert_not_legacy_run_dir,
    dev100_data_paths,
    load_locked_author_lookup,
    main as weight_locks_main,
    probe_template_serialization,
    verify_frozen_pretest_ckpt,
    verify_qwen4_weight_lock_no_hash,
    verify_teacher_weight_lock,
)


class _FakeTokenizer:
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
    def __init__(self, family: str = "qwen38") -> None:
        super().__init__(family=family)
        self._store: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = (text or "").split(" ")
        ids = []
        for t in toks:
            k = hash(t) & 0x7FFFFFFF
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
    def __init__(self, contents: list[str], pt: int = 80, ct: int = 25) -> None:
        self.choices = [
            type("_C", (), {"message": type("_M", (), {"content": c})(), "finish_reason": "stop"})()
            for c in contents
        ]
        self.usage = _FakeUsage(pt, ct, 0)


class _MockTutorClient:
    def __init__(self, replies: list[tuple[str, str]], *, repeat_cycle: bool = False, fail_all: bool = False) -> None:
        self.prompts_seen: list[str] = []
        self._replies = list(replies)
        self._idx = 0
        self._repeat_cycle = repeat_cycle
        self._fail_all = fail_all
        self.completions = type("_Comp", (), {"create": self._create})()

    async def _create(self, **kwargs):
        self.prompts_seen.append(str(kwargs.get("prompt", "")))
        if self._fail_all:
            raise RuntimeError("synthetic tutor server error")
        if not self._replies:
            return _FakeCompResp("done</think>\n\nGreat job! <end_of_conversation>", "stop")
        if self._repeat_cycle:
            txt, fin = self._replies[self._idx % len(self._replies)]
            self._idx += 1
            return _FakeCompResp(txt, fin)
        txt, fin = self._replies.pop(0)
        return _FakeCompResp(txt, fin)


class _MockStudentClient:
    def __init__(self, reply_text: str = "I got \\boxed{42}.") -> None:
        self.messages_seen: list[list[dict[str, str]]] = []
        self.reply_text = reply_text
        self.chat = type("_Chat", (), {"completions": type("_CC", (), {"create": self._create})()})()

    async def _create(self, **kwargs):
        self.messages_seen.append(list(kwargs.get("messages", [])))
        n = int(kwargs.get("n", 1))
        return _FakeChatResp([self.reply_text] * n)


class _MockHybridGrader:
    def __init__(
        self,
        *,
        trigger_llm_on_wrong: bool = True,
        fail_problem_substr: Optional[str] = None,
        fail_first_n_on_substr: int = 0,
        fail_all_llm: bool = False,
    ) -> None:
        self.calls = 0
        self.trigger_llm_on_wrong = trigger_llm_on_wrong
        self.fail_problem_substr = fail_problem_substr
        self.fail_first_n_on_substr = fail_first_n_on_substr
        self.fail_all_llm = fail_all_llm
        self._substr_hits: dict[str, int] = {}

    async def grade(self, problem: str, gold: str, pred: str) -> dict[str, object]:
        self.calls += 1
        if self.fail_all_llm:
            return {"correct": False, "used_llm": True, "tech_failed": True, "source": "qwen4_fail"}
        if self.fail_problem_substr and self.fail_problem_substr in problem:
            self._substr_hits[problem] = self._substr_hits.get(problem, 0) + 1
            hit = self._substr_hits[problem]
            if self.fail_first_n_on_substr == 0 or hit <= self.fail_first_n_on_substr:
                return {"correct": False, "used_llm": True, "tech_failed": True, "source": "qwen4_fail"}
        ok = str(gold).strip() in str(pred)
        used_llm = bool(self.trigger_llm_on_wrong and not ok)
        return {"correct": ok, "used_llm": used_llm, "tech_failed": False, "source": ("qwen4" if used_llm else "rule")}


def _make_synthetic_dev_problems(n: int = 3) -> list[dict[str, object]]:
    probs = []
    for i in range(n):
        sid = f"dev_syn_{i:03d}"
        probs.append(
            {
                "source_id": sid,
                "problem": f"Solve x = {42 + i}.",
                "answer": str(42 + i),
                "selfbuilt_variants": [
                    {
                        "variant_id": f"{sid}_v1",
                        "problem": f"Compute {42 + i}.",
                        "answer": str(42 + i),
                        "p_pre": 0.25,
                        "n_correct_hybrid": 4,
                        "n_scored": 16,
                        "b": 0.8,
                        "pretest_tier": "moderate",
                        "gen_tier_3band": "moderate",
                        "generation_tier": "nearby",
                    },
                    {
                        "variant_id": f"{sid}_v2",
                        "problem": "Compute 999.",
                        "answer": "999",
                        "p_pre": 0.50,
                        "n_correct_hybrid": 8,
                        "n_scored": 16,
                        "b": 0.0,
                        "pretest_tier": "moderate",
                        "gen_tier_3band": "moderate",
                        "generation_tier": "nearby",
                    },
                ],
                "author_variant": {
                    "variant_id": f"{sid}_auth",
                    "problem": f"Author transfer {42 + i}.",
                    "answer": str(42 + i),
                    "p_pre": 0.375,
                    "n_correct_hybrid": 6,
                    "n_scored": 16,
                    "b": 0.4,
                },
            }
        )
    return probs


def _make_synthetic_weight_locks() -> dict[str, dict[str, object]]:
    return {
        mk: {
            "ok": True,
            "model_key": mk,
            "lock_ids": {"weight_lock_id": f"idx_lock_{mk}", "template_lock_id": f"tmpl_lock_{mk}"},
        }
        for mk in ("qwen38_27b", "eduardo_27b")
    }


# Fields every landed v9 slot row carries (closure requires them)
_LANDED = {
    "ever_solved": True, "started_utc": "2026-12-28T00:00:00.000+00:00",
    "ended_utc": "2026-12-28T00:01:00.000+00:00", "elapsed_s": 60.0,
}


def _write_synthetic_pretest_ckpt(
    path: Path,
    *,
    n_sb: int = 178,
    n_auth: int = 100,
    k: int = 16,
    student_model: str = "Meta-Llama-3.1-8B-Instruct",
    dtype: str = "bfloat16",
    grader_tech_failed_first: int = 0,
    k_samples_first: Optional[int] = None,
) -> str:
    lines = []
    for i in range(n_sb):
        lines.append(
            json.dumps(
                {
                    "source_id": f"dev_{i % 100:03d}",
                    "variant_id": f"sb_{i:03d}",
                    "line": "selfbuilt",
                    "tier": "moderate",
                    "k_samples": (k_samples_first if (i == 0 and k_samples_first is not None) else k),
                    "student_calls": k,
                    "n_scored": k,
                    "n_correct": 4,
                    "n_correct_hybrid": 4,
                    "p_pre": 4 / k,
                    "student_failed": 0,
                    "grader_tech_failed": (grader_tech_failed_first if i == 0 else 0),
                    "student_model": student_model,
                    "dtype": dtype,
                    "judge_model": "Qwen4-35B-A3B",
                }
            )
        )
    for i in range(n_auth):
        lines.append(
            json.dumps(
                {
                    "source_id": f"dev_{i:03d}",
                    "variant_id": f"auth_{i:03d}",
                    "line": "author",
                    "tier": "author",
                    "k_samples": k,
                    "student_calls": k,
                    "n_scored": k,
                    "n_correct": 6,
                    "n_correct_hybrid": 6,
                    "p_pre": 6 / k,
                    "student_failed": 0,
                    "grader_tech_failed": 0,
                    "student_model": student_model,
                    "dtype": dtype,
                    "judge_model": "Qwen4-35B-A3B",
                }
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "c" * 64  # Synthetic recorded value, never a digest of the fixture.


_STANDARD_TUTOR_CYCLE = [
    (
        "think1\n[Spine] 1) a -> 2) b -> 3) c\n"
        "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
        "[Phase] PHASE_1_ALIGN\n[Plan] hint\n</think>\n\nTry step 1.",
        "stop",
    ),
    ("think2</think>\n\nNow simplify.", "stop"),
    ("think3</think>\n\nGreat! <end_of_conversation>", "stop"),
]


class TestT076Stage0(unittest.TestCase):
    def _g1_setup(self):
        wlocks = _make_synthetic_weight_locks()
        toks = {
            "qwen38_27b": _RoundTripTokenizer("qwen38"),
            "eduardo_27b": _RoundTripTokenizer("eduardo"),
        }
        probes = {mk: probe_template_serialization(tok, model_key=mk) for mk, tok in toks.items()}
        return wlocks, toks, probes

    def _g1_clients(self, tutor_cycle=None, student_ans="The answer is \\boxed{42}."):
        cyc = tutor_cycle if tutor_cycle is not None else _STANDARD_TUTOR_CYCLE
        tcs = {
            "qwen38_27b": [_MockTutorClient(cyc, repeat_cycle=True)],
            "eduardo_27b": [_MockTutorClient(cyc, repeat_cycle=True)],
        }
        scs = [_MockStudentClient(student_ans)]
        return tcs, scs

    def test_01_four_arms_prompt_ref_and_invariants(self) -> None:
        from training.t070_csbsp_supplement.arm_configs import build_all_t070_arm_specs
        specs = build_all_t076_arm_specs()
        self.assertEqual(tuple(specs.keys()), ("C1", "C2", "C3", "A4"))
        self.assertEqual(tuple(specs.keys()), T076_ALL_ARMS)
        t070 = build_all_t070_arm_specs()
        for q38_arm, ref_arm in T076_REFERENCE_T070_PROMPT_MAP:
            self.assertEqual(specs[q38_arm].system_prompt_template, t070[ref_arm].system_prompt_template)
            self.assertEqual(specs[q38_arm].system_prompt_sha256, t070[ref_arm].system_prompt_sha256)
            self.assertEqual(specs[q38_arm].use_cs_bsp_memory, t070[ref_arm].use_cs_bsp_memory)
        self.assertEqual(specs["A4"].system_prompt_template, specs["C1"].system_prompt_template)
        self.assertEqual({a for a, s in specs.items() if s.use_cs_bsp_memory}, {"C3"})
        self.assertEqual(set(T076_MEMORY_ARMS), {"C3"})

        bad = dict(specs)
        bad["C1"] = replace(specs["C1"], system_prompt_template=specs["C2"].system_prompt_template)
        with self.assertRaises(AssertionError):
            assert_t076_arm_invariants(bad)

        missing = dict(specs)
        missing.pop("A4")
        with self.assertRaises(AssertionError):
            assert_t076_arm_invariants(missing)

        m1 = export_t076_locked_manifest(specs)
        m2 = export_t076_locked_manifest(specs)
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])
        self.assertEqual(m1["arm_count"], 4)
        self.assertEqual(m1["fail_rate_policy"], "t088_hybrid")
        self.assertEqual(m1["planned_smoke_rollouts"], 12)
        self.assertEqual(m1["planned_full_rollouts"], 1600)
        self.assertEqual(m1["planned_full_posttest_attempts"], 71168)
        self.assertEqual(list(m1["groups"].keys()), ["qwen38_eduardo_group"])

    def test_02_forbidden_test_paths_blocked(self) -> None:
        for bad_path in ("/data/test500_eval/eval.jsonl", "runs/t056_test500/out.jsonl", "data/test.parquet"):
            with self.assertRaises(PermissionError):
                assert_no_forbidden_stage01_path(bad_path)

    def test_03_sentinel_turn1_turn2_memory_real_messages_and_isolation(self) -> None:
        specs = build_all_t076_arm_specs()
        async def _run_all() -> None:
            for aid in T076_ALL_ARMS:
                spec = specs[aid]
                fam = "qwen38" if spec.model_key == "qwen38_27b" else "eduardo"
                tok = _RoundTripTokenizer(family=fam)
                tc = _MockTutorClient(list(_STANDARD_TUTOR_CYCLE))
                sc = _MockStudentClient("I think the answer is \\boxed{42}.")
                res = await run_t076_dialogue_with_telemetry(
                    spec=spec, problem_id="dev_sentinel_001", rollout_idx=0,
                    problem="Solve x = 42.", gold_answer="42",
                    tutor_client=tc, tutor_model=T076_SERVED_MODEL_NAMES[spec.model_key],
                    student_client=sc, student_model="student-8b", grader=_MockHybridGrader(),
                    tokenizer=tok, weight_sha256="wlock_test", template_sha256="tlock_test",
                )
                self.assertGreaterEqual(len(res["messages"]), 4)
                self.assertNotIn("</cs_bsp_memory>", tc.prompts_seen[0])
                if aid in T076_MEMORY_ARMS:
                    self.assertIn("</cs_bsp_memory>", tc.prompts_seen[1])
                else:
                    self.assertNotIn("</cs_bsp_memory>", tc.prompts_seen[1])
                self.assertTrue(res["student_view_isolation"]["isolated_ok"])

        asyncio.run(_run_all())
        with self.assertRaises(ValueError):
            check_student_view_isolation([], arm_id="C3")
        with self.assertRaises(ValueError):
            compute_conversation_digest([])

    def test_04_template_serialization_and_stop_token_diff(self) -> None:
        p36 = probe_template_serialization(_FakeTokenizer("qwen36"), model_key="qwen36_27b")
        p38 = probe_template_serialization(_FakeTokenizer("qwen38"), model_key="qwen38_27b")
        ped = probe_template_serialization(_FakeTokenizer("eduardo"), model_key="eduardo_27b")
        self.assertEqual((p36["eos_token"], p38["eos_token"], ped["eos_token"]), ("<|im_end|>", "<|im_end|>", "<|im_end|>"))
        self.assertFalse(p36["turn1_has_xhigh_reasoning_prefix"])
        self.assertTrue(p38["turn1_has_xhigh_reasoning_prefix"])
        self.assertTrue(ped["turn1_has_xhigh_reasoning_prefix"])
        self.assertTrue(p38["turn2_history_think_preserved"])
        self.assertTrue(p38["ok"] and ped["ok"], (p38["mismatches"], ped["mismatches"]))
        # A Qwen3.6-style template under the Qwen3.8 lock is a mismatch
        wrong = probe_template_serialization(_FakeTokenizer("qwen36"), model_key="qwen38_27b")
        self.assertEqual(set(wrong["mismatches"]), {"turn1_rendering", "turn2_history_rendering"})

    def test_05_weight_locks_no_hash_and_strict_pretest_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Valid T-051 pretest (no file hash computed!)
            pt = root / "pretest" / "pretest_ckpt.jsonl"
            pt_sha = _write_synthetic_pretest_ckpt(pt)
            self.assertEqual(pt_sha, "c" * 64)
            # An expected value without any record next to the file is "no record" and must stop
            no_rec = verify_frozen_pretest_ckpt(pt, recorded_expected_sha256=pt_sha)
            self.assertFalse(no_rec["ok"])
            self.assertEqual(no_rec["recorded_status"], "无记录")
            ok_pt = verify_frozen_pretest_ckpt(pt)
            self.assertTrue(ok_pt["ok"], ok_pt)
            self.assertFalse(ok_pt["computed_file_hash"])
            self.assertEqual(ok_pt["line_count"], 278)
            self.assertEqual((ok_pt["recorded_status"], ok_pt["file_hash_status"]), ("无记录", "未实算"))

            # 2) Sidecar mismatch against recorded_expected_sha256 MUST fail (no file hashing!)
            pt.with_name(pt.name + ".sha256").write_text("b" * 64 + "  pretest_ckpt.jsonl\n", encoding="utf-8")
            bad_side = verify_frozen_pretest_ckpt(pt, recorded_expected_sha256="a" * 64)
            self.assertFalse(bad_side["ok"])
            self.assertTrue(any("recorded_pretest_sha256_mismatch" in e for e in bad_side["errors"]))
            self.assertEqual(bad_side["recorded_status"], "不符")
            self.assertEqual(verify_frozen_pretest_ckpt(pt, recorded_expected_sha256="b" * 64)["recorded_status"], "已核")

            # 3) Wrong provenance metadata MUST fail
            pt_bad_meta = root / "pretest" / "bad_meta.jsonl"
            _write_synthetic_pretest_ckpt(pt_bad_meta, student_model="Wrong-Student-7B", dtype="float16")
            bm_res = verify_frozen_pretest_ckpt(pt_bad_meta)
            self.assertFalse(bm_res["ok"])
            self.assertTrue(any("provenance_mismatch" in e for e in bm_res["errors"]))

            # 4) grader_tech_failed=1 MUST fail
            pt_gtf = root / "pretest" / "gtf.jsonl"
            _write_synthetic_pretest_ckpt(pt_gtf, grader_tech_failed_first=1)
            self.assertFalse(verify_frozen_pretest_ckpt(pt_gtf)["ok"])

            # 5) k_samples=15 MUST fail
            pt_k15 = root / "pretest" / "k15.jsonl"
            _write_synthetic_pretest_ckpt(pt_k15, k_samples_first=15)
            self.assertFalse(verify_frozen_pretest_ckpt(pt_k15)["ok"])

            # 6) CLI --verify-lfs-sha256 MUST be rejected with rc=2
            buf = io.StringIO()
            with patch("sys.stdout", buf), patch("sys.stderr", io.StringIO()):
                rc = weight_locks_main(["--verify-lfs-sha256"])
            self.assertEqual(rc, 2)
            self.assertIn("status: T076_PRECHECK_FAILED", buf.getvalue())

    def test_06_empty_reply_and_wrong_service_routing(self) -> None:
        self.assertTrue(
            verify_served_model_identity(
                "http://127.0.0.1:9999/v1",
                "tutor-qwen38-27b",
                models_response_override={"data": [{"id": "tutor-qwen38-27b"}]},
            )["ok"]
        )
        with self.assertRaises(RuntimeError):
            verify_served_model_identity(
                "http://127.0.0.1:9999/v1",
                "tutor-qwen38-27b",
                models_response_override={"data": [{"id": "tutor-eduardo-27b"}]},
            )

    def test_07_single_group_4x3_e2e_parity_closure_and_idempotent_resume(self) -> None:
        probs = _make_synthetic_dev_problems(3)
        wlocks, toks, probes = self._g1_setup()

        async def _run_e2e() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / RUN_ROOT / "stage1_smoke"
                tcs, scs = self._g1_clients()
                gr = _MockHybridGrader(trigger_llm_on_wrong=True)

                r1 = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=4, student_concurrency=4, bootstrap_draws=200,
                )
                self.assertEqual(r1["rc"], 0)
                self.assertTrue(r1["report"]["comparable_results_valid"])
                self.assertEqual(r1["report"]["reconciliation"]["observed_posttest_attempts"], 12 * 3 * 16)
                self.assertEqual(r1["report"]["reconciliation"]["expected_slots"], 12)
                self.assertIsNone(r1["report"]["paired_bootstrap_tiered_gw"]["did"])

                g1_jsonl = run_dir / "transcripts" / "t076_smoke_qwen38_eduardo_group_slots.jsonl"
                rec0 = json.loads(g1_jsonl.read_text(encoding="utf-8").splitlines()[0])
                p0 = [p for p in probs if p["source_id"] == rec0["problem_id"]][0]
                ref = await evaluate_dialogue_posttest_mode(
                    prob=p0, dialogue_messages=rec0["messages"], mode="standard", dialogue_idx=0,
                    student_clients=scs, student_model="student-8b", grader=_MockHybridGrader(trigger_llm_on_wrong=True),
                )
                self.assertAlmostEqual(rec0["tiered_gw"], ref["wnorm_g_over_w"], places=9)
                self.assertAlmostEqual(rec0["eduardo_g"], ref["author_transfer_g"], places=9)

                r1_again = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=4, student_concurrency=4, bootstrap_draws=200,
                )
                self.assertEqual(r1_again["report"]["newly_computed_slots"], 0)
                self.assertEqual(r1_again["report"]["reused_cached_slots"], 12)

        asyncio.run(_run_e2e())

    def test_08_sub_1pct_terminal_grader_failure_blocked_and_partial_resume_keeps_history(self) -> None:
        probs = _make_synthetic_dev_problems(6)
        wlocks, toks, probes = self._g1_setup()

        class _SingleSampleFailGrader:
            def __init__(self, fail_active: bool = True) -> None:
                self.fail_active = fail_active
                self._counts: dict[str, int] = {}

            async def grade(self, problem: str, gold: str, pred: str) -> dict[str, object]:
                if self.fail_active and "Author transfer 47" in problem:
                    c = self._counts.get(problem, 0)
                    self._counts[problem] = c + 1
                    pos_in_arm = c % 18
                    if pos_in_arm in (0, 16, 17):
                        return {"correct": False, "used_llm": True, "tech_failed": True, "source": "qwen4_fail"}
                return {"correct": True, "used_llm": False, "tech_failed": False, "source": "rule"}

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / RUN_ROOT / "sub_1pct_test"
                tcs, scs = self._g1_clients()

                r_fail = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs,
                    student_model_name="student-8b", grader=_SingleSampleFailGrader(fail_active=True),
                    concurrency=1, student_concurrency=1, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r_fail["rc"], 2)
                self.assertFalse(r_fail["report"]["reconciliation"]["closed_ok"])
                self.assertFalse(r_fail["report"]["comparable_results_valid"])
                self.assertGreater(r_fail["report"]["reconciliation"]["terminal_tech_failed_samples_count"], 0)
                self.assertGreater(r_fail["report"]["reconciliation"]["terminal_failed_slots_count"], 0)

                jsonl_p = run_dir / "transcripts" / "t076_smoke_qwen38_eduardo_group_slots.jsonl"
                recs = [json.loads(l) for l in jsonl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
                failed_recs = [r for r in recs if not r["final_valid"]]
                self.assertGreater(len(failed_recs), 0)
                for fr in failed_recs:
                    self.assertIsNone(fr["eduardo_g"])
                    self.assertIsNone(fr["eduardo_post_acc"])

                tutor_calls_before = sum(len(c.prompts_seen) for cs in tcs.values() for c in cs)
                prior_total_failures = sum(v["final_failures"] for v in r_fail["report"]["live_arm_monitor"].values())
                self.assertGreater(prior_total_failures, 0)

                r_recov = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs,
                    student_model_name="student-8b", grader=_SingleSampleFailGrader(fail_active=False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r_recov["rc"], 0)
                self.assertTrue(r_recov["report"]["reconciliation"]["closed_ok"])
                self.assertTrue(r_recov["report"]["comparable_results_valid"])
                self.assertEqual(sum(len(c.prompts_seen) for cs in tcs.values() for c in cs), tutor_calls_before)
                self.assertEqual(r_recov["report"]["partial_resumed_slots"], len(failed_recs))
                self.assertEqual(
                    sum(v["final_failures"] for v in r_recov["report"]["live_arm_monitor"].values()),
                    prior_total_failures,
                )

                r_restart = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs,
                    student_model_name="student-8b", grader=_SingleSampleFailGrader(fail_active=False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r_restart["rc"], 0)
                self.assertEqual(r_restart["report"]["newly_computed_slots"], 0)
                self.assertEqual(r_restart["report"]["reused_cached_slots"], 24)
                self.assertEqual(
                    sum(v["final_failures"] for v in r_restart["report"]["live_arm_monitor"].values()),
                    prior_total_failures,
                )

        asyncio.run(_run())

    def test_09_transient_retry_rescued_zero_recompute_and_tamper_rejected(self) -> None:
        probs = _make_synthetic_dev_problems(3)
        wlocks, toks, probes = self._g1_setup()

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / RUN_ROOT / "tamper_test"
                tcs, scs = self._g1_clients()
                gr = _MockHybridGrader(trigger_llm_on_wrong=False, fail_problem_substr="Author transfer 44", fail_first_n_on_substr=1)

                r1 = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs,
                    student_model_name="student-8b", grader=gr,
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r1["rc"], 0)
                # T-088 rule: rescued retry is NOT counted as final failure, reported separately!
                mon1 = r1["report"]["live_arm_monitor"]
                self.assertEqual(sum(v["final_failures"] for v in mon1.values()), 0)
                self.assertEqual(sum(v["rescued_retries"] for v in mon1.values()), 1)
                self.assertEqual(sum(v["raw_attempt_failures"] for v in mon1.values()), 1)

                r2 = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs,
                    student_model_name="student-8b", grader=_MockHybridGrader(trigger_llm_on_wrong=False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r2["report"]["newly_computed_slots"], 0)
                self.assertEqual(r2["report"]["reused_cached_slots"], 12)
                mon2 = r2["report"]["live_arm_monitor"]
                self.assertEqual(sum(v["final_failures"] for v in mon2.values()), 0)
                self.assertEqual(sum(v["rescued_retries"] for v in mon2.values()), 1)
                self.assertEqual(sum(v["raw_attempt_failures"] for v in mon2.values()), 1)

                jsonl_p = run_dir / "transcripts" / "t076_smoke_qwen38_eduardo_group_slots.jsonl"
                lines = jsonl_p.read_text(encoding="utf-8").splitlines()
                rec0 = json.loads(lines[0])
                orig_gw = rec0["tiered_gw"]
                rec0["tiered_gw"] = 0.123456789
                lines[0] = json.dumps(rec0)
                jsonl_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

                r_gw = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs,
                    student_model_name="student-8b", grader=_MockHybridGrader(trigger_llm_on_wrong=False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r_gw["report"]["rejected_cached_lines"], 1)
                self.assertEqual(r_gw["report"]["newly_computed_slots"], 1)
                new_rec0 = json.loads(jsonl_p.read_text(encoding="utf-8").splitlines()[0])
                self.assertAlmostEqual(new_rec0["tiered_gw"], orig_gw, places=9)

                lines = jsonl_p.read_text(encoding="utf-8").splitlines()
                rec1 = json.loads(lines[1])
                first_hk = sorted(rec1["posttest_samples"].keys())[0]
                rec1["posttest_samples"][first_hk][0]["correct"] = not rec1["posttest_samples"][first_hk][0]["correct"]
                lines[1] = json.dumps(rec1)
                jsonl_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

                r_bit = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs,
                    student_model_name="student-8b", grader=_MockHybridGrader(trigger_llm_on_wrong=False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r_bit["report"]["rejected_cached_lines"], 1)
                self.assertEqual(r_bit["report"]["newly_computed_slots"], 1)

        asyncio.run(_run())

    def test_10_live_exceed_t088_limit_halts_mid_run(self) -> None:
        probs = _make_synthetic_dev_problems(3)
        wlocks, toks, probes = self._g1_setup()

        async def _run_abort() -> None:
            with tempfile.TemporaryDirectory() as td:
                gr = _MockHybridGrader(fail_all_llm=True)
                tcs, scs = self._g1_clients()
                res = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=Path(td) / RUN_ROOT / "abort_live",
                    problems=probs, rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks,
                    template_probes=probes, tutor_clients_by_model=tcs,
                    student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(res["rc"], 2)
                self.assertEqual(res["status"], "T076_HARD_STOP_TECH_FAIL_RATE_EXCEEDED")
                self.assertIsNotNone(res["report"]["abort_reason"])
                self.assertGreater(res["report"]["skipped_due_to_abort"], 0)
                self.assertFalse(res["report"]["comparable_results_valid"])
                self.assertLess(gr.calls, 250)

        asyncio.run(_run_abort())

    def test_11_reconciliation_negative_missing_block_missing_one_dup_key(self) -> None:
        pids = ["p1", "p2"]
        arms = ("C1", "C3")
        hw = {"p1": ["sb::v1", "auth::a1"], "p2": ["sb::v1", "auth::a1"]}

        def _mk(pid: str, arm: str, ridx: int, *, include_pt: bool = True, k: int = 16) -> dict:
            d = {"problem_id": pid, "arm_id": arm, "rollout_idx": ridx, "calls": 100, "failures": 0, "final_valid": True, **_LANDED}
            if include_pt:
                d["posttest_samples"] = {
                    "sb::v1": [{"sample_idx": i, "correct": True, "tech_failed": False} for i in range(k)],
                    "auth::a1": [{"sample_idx": i, "correct": True, "tech_failed": False} for i in range(16)],
                }
            return d

        r_no_pt = reconcile_slots_and_posttest(
            [_mk("p1", "C1", 0, include_pt=False), _mk("p1", "C3", 0), _mk("p2", "C1", 0), _mk("p2", "C3", 0)],
            expected_problem_ids=pids, expected_arms=arms, rollouts_per_problem=1, expected_hw_keys_by_problem=hw,
        )
        self.assertFalse(r_no_pt["closed_ok"])
        self.assertEqual(r_no_pt["missing_posttest_blocks_count"], 1)

        r_m1 = reconcile_slots_and_posttest(
            [_mk("p1", "C1", 0, k=15), _mk("p1", "C3", 0), _mk("p2", "C1", 0), _mk("p2", "C3", 0)],
            expected_problem_ids=pids, expected_arms=arms, rollouts_per_problem=1, expected_hw_keys_by_problem=hw,
        )
        self.assertFalse(r_m1["closed_ok"])
        self.assertEqual(r_m1["missing_hw_samples_count"], 1)

        r_dup = reconcile_slots_and_posttest(
            [_mk("p1", "C1", 0), _mk("p1", "C1", 0), _mk("p1", "C3", 0), _mk("p2", "C1", 0), _mk("p2", "C3", 0)],
            expected_problem_ids=pids, expected_arms=arms, rollouts_per_problem=1, expected_hw_keys_by_problem=hw,
        )
        self.assertFalse(r_dup["closed_ok"])
        self.assertEqual(r_dup["duplicate_slots_count"], 1)

    def test_12_paired_bootstrap_4arm_no_did_schedule_and_dry_run(self) -> None:
        offsets = {"C1": 0.20, "C2": 0.25, "C3": 0.30, "A4": 0.26}
        pids = [f"p{i:02d}" for i in range(20)]
        recs = []
        for idx, pid in enumerate(pids):
            base = 0.005 * (idx % 5)
            for arm in T076_ALL_ARMS:
                recs.append(
                    {
                        "problem_id": pid, "arm_id": arm, "rollout_idx": 0, "final_valid": True,
                        "tiered_gw": base + offsets[arm], "tiered_pre_acc": 0.30, "tiered_post_acc": 0.30 + offsets[arm],
                        "eduardo_g": base + offsets[arm] * 0.8, "eduardo_pre_acc": 0.35, "eduardo_post_acc": 0.35 + offsets[arm] * 0.8,
                        **_LANDED, "tutor_turns": 4, "blanked_turns": 0, "finish_reason": "end_of_conversation",
                        "calls": 100, "failures": 0,
                    }
                )
        rep = compute_t076_full_report(
            recs, expected_problem_ids=pids, expected_arms=T076_ALL_ARMS, rollouts_per_problem=1, bootstrap_draws=1000, seed=42
        )
        self.assertTrue(rep["comparable_results_valid"])
        comps = {c["label"]: c for c in rep["paired_bootstrap_tiered_gw"]["comparisons"]}
        self.assertEqual(set(comps.keys()), {"C3 - A4", "C3 - C1", "C2 - C1", "C3 - C2", "A4 - C1"})
        self.assertAlmostEqual(comps["C3 - C1"]["point_pp"], 10.0, places=3)
        self.assertAlmostEqual(comps["C3 - A4"]["point_pp"], 4.0, places=3)
        self.assertIsNone(rep["paired_bootstrap_tiered_gw"]["did"])

        sched = build_interleaved_schedule([f"d{i}" for i in range(4)], T076_GROUP1_ARMS, 1)
        self.assertEqual(set(sched[i * 4]["arm_id"] for i in range(4)), set(T076_GROUP1_ARMS))

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = runner_main(["--mode", "dry-run"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("status: T076_STAGE0_DRYRUN_OK", out)
        self.assertIn("fail_rate_policy: t088_hybrid", out)
        self.assertIn("planned_stage1_smoke_rollouts: 12", out)
        self.assertIn("planned_stage2_dev100_rollouts: 1600", out)
        self.assertIn("planned_stage2_posttest_attempts: 71168", out)

    def test_13_dialogue_grader_tech_fail_live_abort_restart_parity_and_missing_solve(self) -> None:
        from dataclasses import dataclass

        @dataclass
        class _FakeGradeResult:
            correct: bool
            llm_called: bool
            technical_failure: bool
            method: str = "qwen4"

        class _DialogueOnlyFailGrader:
            async def grade(self, problem: str, gold: str, pred: str) -> _FakeGradeResult:
                if problem.startswith("Solve x ="):
                    return _FakeGradeResult(correct=False, llm_called=True, technical_failure=True, method="qwen4_fail")
                return _FakeGradeResult(correct=True, llm_called=False, technical_failure=False, method="rule")

        probs = _make_synthetic_dev_problems(3)
        wlocks, toks, probes = self._g1_setup()

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / RUN_ROOT / "dlg_grader_abort"
                tcs, scs = self._g1_clients()
                gr = _DialogueOnlyFailGrader()

                r1 = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=12, student_concurrency=12, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r1["rc"], 2)
                self.assertEqual(r1["status"], "T076_HARD_STOP_TECH_FAIL_RATE_EXCEEDED")
                self.assertFalse(r1["report"]["comparable_results_valid"])
                c1 = sum(v["calls"] for v in r1["report"]["live_arm_monitor"].values())
                f1 = sum(v["final_failures"] for v in r1["report"]["live_arm_monitor"].values())
                self.assertGreater(f1, 0)

                r2 = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=12, student_concurrency=12, max_retries_per_slot=2, bootstrap_draws=100,
                )
                c2 = sum(v["calls"] for v in r2["report"]["live_arm_monitor"].values())
                f2 = sum(v["final_failures"] for v in r2["report"]["live_arm_monitor"].values())
                self.assertEqual(r2["rc"], r1["rc"])
                self.assertEqual(r2["status"], r1["status"])
                self.assertEqual((c2, f2), (c1, f1))

            specs = build_all_t076_arm_specs()
            res_single = await run_t076_dialogue_with_telemetry(
                spec=specs["C1"], problem_id="p_miss_solve", rollout_idx=0,
                problem="Solve x = 42.", gold_answer="42",
                tutor_client=_MockTutorClient(list(_STANDARD_TUTOR_CYCLE)),
                tutor_model="tutor-qwen38-27b",
                student_client=_MockStudentClient("maybe 41"), student_model="student-8b",
                grader=_DialogueOnlyFailGrader(), tokenizer=_RoundTripTokenizer("qwen38"),
                weight_sha256="w", template_sha256="t",
            )
            self.assertIsNone(res_single["ever_solved"])
            self.assertIsNone(res_single["solved_turn"])
            self.assertTrue(res_single["dialogue_grader_tech_failed"])

            rep = compute_t076_full_report(
                [res_single, {"problem_id": "p2", "arm_id": "C1", "rollout_idx": 0, "final_valid": True, "ever_solved": True, "calls": 100, "failures": 0}],
                expected_problem_ids=["p_miss_solve", "p2"], expected_arms=("C1",), rollouts_per_problem=1, bootstrap_draws=100,
            )
            proc = rep["per_arm"]["C1"]["process"]
            self.assertEqual(proc["example_solve_den"], 1)
            self.assertEqual(proc["example_solve_missing_count"], 1)
            self.assertEqual(proc["example_solve_rate"], 1.0)

        asyncio.run(_run())

    def test_14_incomplete_cache_flipped_sample_rejected_end_to_end(self) -> None:
        probs = _make_synthetic_dev_problems(6)
        wlocks, toks, probes = self._g1_setup()

        class _Sub1PctFailGrader:
            def __init__(self, active: bool) -> None:
                self.active = active
                self._c = 0

            async def grade(self, problem: str, gold: str, pred: str) -> dict[str, object]:
                if self.active and "Author transfer 47" in problem:
                    pos = self._c % 18
                    self._c += 1
                    if pos in (0, 16, 17):
                        return {"correct": False, "used_llm": True, "tech_failed": True, "source": "qwen4_fail"}
                return {"correct": True, "used_llm": False, "tech_failed": False, "source": "rule"}

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / RUN_ROOT / "incomplete_tamper"
                tcs, scs = self._g1_clients()

                r1 = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs,
                    student_model_name="student-8b", grader=_Sub1PctFailGrader(True),
                    concurrency=1, student_concurrency=1, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r1["rc"], 2)

                jsonl_p = run_dir / "transcripts" / "t076_smoke_qwen38_eduardo_group_slots.jsonl"
                lines = jsonl_p.read_text(encoding="utf-8").splitlines()
                flipped_pid = None
                for idx, ln in enumerate(lines):
                    rec = json.loads(ln)
                    if not rec.get("final_valid"):
                        auth_hk = [k for k in rec["posttest_samples"] if k.startswith("auth::")][0]
                        rec["posttest_samples"][auth_hk][1]["correct"] = False
                        flipped_pid = (rec["problem_id"], rec["arm_id"])
                        lines[idx] = json.dumps(rec)
                        break
                self.assertIsNotNone(flipped_pid)
                jsonl_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

                r2 = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs,
                    student_model_name="student-8b", grader=_Sub1PctFailGrader(False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r2["rc"], 0)
                self.assertEqual(r2["report"]["rejected_cached_lines"], 1)
                self.assertEqual(r2["report"]["partial_resumed_slots"], 3)
                final_recs = [json.loads(l) for l in jsonl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
                target = [r for r in final_recs if (r["problem_id"], r["arm_id"]) == flipped_pid][0]
                self.assertAlmostEqual(target["eduardo_post_acc"], 1.0, places=9)

        asyncio.run(_run())

    def test_15_duplicate_valid_row_appended_blocks_and_preserves_cache_file(self) -> None:
        probs = _make_synthetic_dev_problems(3)
        wlocks, toks, probes = self._g1_setup()

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / RUN_ROOT / "dup_valid_test"
                tcs, scs = self._g1_clients()
                gr = _MockHybridGrader(trigger_llm_on_wrong=False)

                r1 = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs,
                    student_model_name="student-8b", grader=gr,
                    concurrency=4, student_concurrency=4, bootstrap_draws=100,
                )
                self.assertEqual(r1["rc"], 0)

                jsonl_p = run_dir / "transcripts" / "t076_smoke_qwen38_eduardo_group_slots.jsonl"
                orig_lines = jsonl_p.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(orig_lines), 12)
                raw_with_dup = "\n".join(orig_lines + [orig_lines[0]]) + "\n"
                jsonl_p.write_text(raw_with_dup, encoding="utf-8")

                r_dup = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs,
                    student_model_name="student-8b", grader=gr,
                    concurrency=4, student_concurrency=4, bootstrap_draws=100,
                )
                self.assertEqual(r_dup["rc"], 2)
                self.assertEqual(r_dup["status"], "T076_HARD_STOP_DUPLICATE_CACHE_SLOTS")
                self.assertEqual(r_dup["report"]["reconciliation"]["duplicate_slots_count"], 1)
                self.assertFalse(r_dup["report"]["reconciliation"]["closed_ok"])
                self.assertFalse(r_dup["report"]["comparable_results_valid"])
                self.assertEqual(jsonl_p.read_text(encoding="utf-8"), raw_with_dup)

        asyncio.run(_run())

    def test_16_teacher_empty_reply_counted_for_c1_c3_and_restart_parity(self) -> None:
        from training.t070_csbsp_supplement.live_rollout import rollout_t070_dialogue
        from training.t076_cross_backbone.rollout_and_cache import LiveArmMonitor

        specs = build_all_t076_arm_specs()
        probs = _make_synthetic_dev_problems(1)
        wlocks, toks, probes = self._g1_setup()

        async def _run() -> None:
            for aid in ("C1", "C3"):
                spec = specs[aid]
                t070_res = await rollout_t070_dialogue(
                    spec=spec, problem="Solve x = 42.", gold_answer="42",
                    tutor_client=_MockTutorClient([("", "stop")]), tutor_model="tutor-qwen38-27b",
                    student_client=_MockStudentClient(), student_model="student-8b",
                    grader=_MockHybridGrader(), tokenizer=_RoundTripTokenizer("qwen38"),
                )
                mon = LiveArmMonitor([aid])
                t076_res = await run_t076_dialogue_with_telemetry(
                    spec=spec, problem_id="p_empty_1", rollout_idx=0,
                    problem="Solve x = 42.", gold_answer="42",
                    tutor_client=_MockTutorClient([("", "stop")]), tutor_model="tutor-qwen38-27b",
                    student_client=_MockStudentClient(), student_model="student-8b",
                    grader=_MockHybridGrader(), tokenizer=_RoundTripTokenizer("qwen38"),
                    weight_sha256="w", template_sha256="t", monitor=mon,
                )
                self.assertEqual(t070_res["finish_reason"], "teacher_empty")
                self.assertEqual(t076_res["finish_reason"], "teacher_empty")
                self.assertTrue(t076_res["dialogue_tech_failed"])
                self.assertEqual(t076_res["failures"], int(t070_res["failures"]))
                snap = mon.snapshot()[aid]
                self.assertEqual((snap["calls"], snap["final_failures"]), (1, 1))
                # T-088 runtime limit is max(1, 1*0.01)=1 -> not aborted at 1; strict 1% fails at end!
                self.assertFalse(mon.abort_event.is_set())
                self.assertTrue(snap["exceeds_1pct_limit"])

            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / RUN_ROOT / "teacher_empty_e2e"
                tcs, scs = self._g1_clients(tutor_cycle=[("", "stop")])
                gr = _MockHybridGrader()

                r1 = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=1, student_concurrency=1, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r1["rc"], 2)
                self.assertFalse(r1["report"]["comparable_results_valid"])
                c1 = sum(v["calls"] for v in r1["report"]["live_arm_monitor"].values())
                f1 = sum(v["final_failures"] for v in r1["report"]["live_arm_monitor"].values())
                self.assertGreater(f1, 0)

                r2 = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=1, student_concurrency=1, max_retries_per_slot=2, bootstrap_draws=100,
                )
                c2 = sum(v["calls"] for v in r2["report"]["live_arm_monitor"].values())
                f2 = sum(v["final_failures"] for v in r2["report"]["live_arm_monitor"].values())
                self.assertEqual(r2["rc"], r1["rc"])
                self.assertEqual(r2["status"], "T076_HARD_STOP_TECH_FAIL_RATE_EXCEEDED")
                self.assertEqual(r1["status"], "T076_HARD_STOP_TECH_FAIL_RATE_EXCEEDED")
                # Resume accumulates without resetting: f2 exceeds f1 and triggers runtime abort
                self.assertGreaterEqual(f2, f1)
                self.assertGreaterEqual(c2, c1)
                self.assertIsNotNone(r2["report"]["abort_reason"])
                # Third restart after runtime abort matches r2 exactly (0 new calls)
                r3 = await execute_group_run(
                    base=Path(td), mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=1, student_concurrency=1, max_retries_per_slot=2, bootstrap_draws=100,
                )
                c3 = sum(v["calls"] for v in r3["report"]["live_arm_monitor"].values())
                f3 = sum(v["final_failures"] for v in r3["report"]["live_arm_monitor"].values())
                self.assertEqual((r3["rc"], r3["status"], c3, f3), (r2["rc"], r2["status"], c2, f2))

        asyncio.run(_run())

    def test_17_raw_visible_private_tag_stripped_not_hard_stop(self) -> None:
        msgs = [
            {"role": "user", "content": "Help me solve x + 1 = 2."},
            {
                "role": "assistant",
                "content": (
                    "<think>\n[Spine] Solve linear equation\n[State] Start\n[Phase] I\n[Plan] Ask step\n</think>\n"
                    "[Spine] Solve linear equation\nTry subtracting 1 from both sides."
                ),
            },
        ]
        iso = check_student_view_isolation(msgs, arm_id="C3", assume_thinking=True)
        self.assertTrue(iso["isolated_ok"])
        self.assertEqual(iso["leak_count"], 0)
        self.assertEqual(iso["raw_visible_leak_count"], 1)
        self.assertEqual(iso["raw_visible_leaks"][0]["channel"], "visible_raw")

        with patch(
            "training.t076_cross_backbone.rollout_and_cache.split_teacher_thinking_and_visible",
            return_value={"thinking": "", "visible_clean": "[Spine] leaked to student"},
        ):
            iso_bad = check_student_view_isolation(msgs, arm_id="C3", assume_thinking=True)
            self.assertFalse(iso_bad["isolated_ok"])
            self.assertEqual(iso_bad["leak_count"], 1)
            self.assertEqual(iso_bad["leaks"][0]["channel"], "visible_clean")

    def test_18_t088_default_policy_and_exact_boundaries(self) -> None:
        from training.t076_cross_backbone.rollout_and_cache import (
            DEFAULT_FAIL_RATE_POLICY,
            LiveArmMonitor,
            exceeds_strict_rate_limit,
            exceeds_t088_runtime_limit,
        )
        self.assertEqual(DEFAULT_FAIL_RATE_POLICY, "t088_hybrid")
        mon_def = LiveArmMonitor(["C1"])
        self.assertEqual(mon_def.fail_rate_policy, "t088_hybrid")

        # 1/99: runtime allowed (1 <= max(1, 0.99)=1), end strict 1% FAILS (1/99 > 0.01)
        self.assertFalse(exceeds_t088_runtime_limit(1, 99))
        self.assertTrue(exceeds_strict_rate_limit(1, 99))

        # 1/100: runtime allowed, end strict 1% PASSES
        self.assertFalse(exceeds_t088_runtime_limit(1, 100))
        self.assertFalse(exceeds_strict_rate_limit(1, 100))

        # 2/100: runtime ABORTS immediately (2 > max(1, 1.0)=1)
        self.assertTrue(exceeds_t088_runtime_limit(2, 100))
        self.assertTrue(exceeds_strict_rate_limit(2, 100))

        # 2/200: runtime allowed (2 <= max(1, 2.0)=2), end strict 1% PASSES
        self.assertFalse(exceeds_t088_runtime_limit(2, 200))
        self.assertFalse(exceeds_strict_rate_limit(2, 200))

        # 3/200: runtime ABORTS immediately (3 > max(1, 2.0)=2)
        self.assertTrue(exceeds_t088_runtime_limit(3, 200))

        # Rescued retry: raw_attempt_failures=1, rescued_retries=1, final_failures=0 -> NOT aborted, passes strict 1%
        mon_r = LiveArmMonitor(["C3"])
        mon_r.record("C3", calls=2, final_failures=0, raw_failures=1, rescued_retries=1, retries=1)
        self.assertFalse(mon_r.abort_event.is_set())
        snap_r = mon_r.snapshot()["C3"]
        self.assertEqual(snap_r["final_failures"], 0)
        self.assertEqual(snap_r["raw_attempt_failures"], 1)
        self.assertEqual(snap_r["rescued_retries"], 1)
        self.assertFalse(snap_r["exceeds_1pct_limit"])

        # Seed history accumulates across resumes without resetting
        mon_r.seed_history("C3", calls=97, final_failures=1, raw_attempt_failures=1, retries=0)
        self.assertFalse(mon_r.abort_event.is_set())
        self.assertTrue(mon_r.snapshot()["C3"]["exceeds_1pct_limit"])  # 1/99 > 1%
        mon_r.record("C3", calls=1)  # now 1/100
        self.assertFalse(mon_r.snapshot()["C3"]["exceeds_1pct_limit"])  # 1/100 == 1%
        mon_r.record("C3", calls=0, final_failures=1)  # now 2/100 -> ABORT!
        self.assertTrue(mon_r.abort_event.is_set())

        # Reconciliation strict 1% boundary check (1/99 fails, 1/100 passes)
        r_99 = reconcile_slots_and_posttest(
            [{"problem_id": "p1", "arm_id": "C1", "rollout_idx": 0, "calls": 99, "failures": 1, "final_valid": True, **_LANDED}],
            expected_problem_ids=["p1"], expected_arms=("C1",), rollouts_per_problem=1,
        )
        self.assertFalse(r_99["closed_ok"])
        self.assertEqual(r_99["exceeded_fail_rate_arms"], ["C1"])

        r_100 = reconcile_slots_and_posttest(
            [{"problem_id": "p1", "arm_id": "C1", "rollout_idx": 0, "calls": 100, "failures": 1, "final_valid": True, **_LANDED}],
            expected_problem_ids=["p1"], expected_arms=("C1",), rollouts_per_problem=1,
        )
        self.assertTrue(r_100["closed_ok"])
        self.assertEqual(r_100["exceeded_fail_rate_arms"], [])

    def test_19_four_arm_missing_arm_and_qwen36_rejected(self) -> None:
        with self.assertRaises(ValueError):
            select_group_arms("qwen36_group")
        self.assertEqual(select_group_arms("qwen38_eduardo_group"), ("C1", "C2", "C3", "A4"))
        self.assertEqual(select_group_arms("all"), ("C1", "C2", "C3", "A4"))

        # Dropping ANY one of the 4 arms MUST fail reconciliation closure
        for missing_arm in ("C1", "C2", "C3", "A4"):
            recs = [
                {
                    "problem_id": "p1", "arm_id": a, "rollout_idx": 0, "final_valid": True,
                    "tiered_gw": 0.2, "eduardo_g": 0.1, "calls": 100, "failures": 0, **_LANDED,
                }
                for a in T076_ALL_ARMS if a != missing_arm
            ]
            rep = compute_t076_full_report(
                recs, expected_problem_ids=["p1"], expected_arms=T076_ALL_ARMS, rollouts_per_problem=1, bootstrap_draws=50
            )
            self.assertFalse(rep["reconciliation"]["closed_ok"], f"missing {missing_arm} must fail")
            self.assertFalse(rep["comparable_results_valid"])
            self.assertEqual(rep["reconciliation"]["missing_slots_count"], 1)

    def test_20_grading_package_check_positive_and_negatives(self) -> None:
        """Real files and a real interpreter: versions AND import origins, including symlink and missing cases."""
        from training.t076_cross_backbone.synthetic_pro5000 import write_fake_dist

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def run(name: str, *, mv: str = "0.8.0", l2s_home: str = "iso", ext_home: str = "env", link: bool = False,
                    env_name: str = "pro5000-fast", iso_run: str = "t076_cross_backbone_v1"):
                case = root / name
                env = case / "envs" / env_name
                site = env / "lib" / "python3" / "site-packages"
                iso = case / "runs" / iso_run / "deps_l2s154" / "site"
                homes = {"env": site, "iso": iso, "other": case / "other"}
                write_fake_dist(site, "math-verify", "math_verify", mv)
                write_fake_dist(homes[ext_home], "latex2sympy2-extended", "latex2sympy2_extended", "1.10.2")
                iso.mkdir(parents=True, exist_ok=True)
                if l2s_home != "none":
                    write_fake_dist(homes[l2s_home], "latex2sympy2", "latex2sympy2", "1.5.4")
                if link:
                    iso.rename(case / "real_site")
                    iso.symlink_to(case / "real_site")
                repo = Path(__file__).resolve().parents[2]
                p = subprocess.run(
                    [sys.executable, "-B", "-m", "training.t076_cross_backbone.weight_locks", "--check-grading-packages",
                     "--base", str(case), "--base-env-dir", str(env), "--isolated-site-dir", str(iso)],
                    cwd=repo, capture_output=True, text=True,
                    env={**os.environ, "PYTHONPATH": ":".join(map(str, (site, homes["other"], iso, repo)))},
                )
                return p.returncode, p.stdout + p.stderr, iso

            rc, out, iso = run("good")
            self.assertEqual(rc, 0, out)
            self.assertIn("status: T076_GRADING_PACKAGES_OK", out)
            self.assertIn(f"import_path={iso}/latex2sympy2.py", out)
            self.assertIn("pkg_math_verify: version=0.8.0 import_ok=True dist_origin=base_env mod_origin=base_env", out)
            for name, kw, needle in (
                ("bad_version", {"mv": "0.9.0"}, "expected=0.8.0@base_env,got=0.9.0"),
                ("missing", {"l2s_home": "none"}, "latex2sympy2:expected=1.5.4@isolated,got=None"),
                ("l2s_in_env", {"l2s_home": "env"}, "mod_origin=base_env"),
                ("ext_elsewhere", {"ext_home": "other"}, "mod_origin=other"),
                ("symlinked_site", {"link": True}, "isolated_site_dir must be the designated site"),
                ("wrong_env", {"env_name": "another-env"}, "base_env_dir must be the designated pro5000-fast"),
                ("v9_site", {"iso_run": "t076_cross_backbone_v9"}, "isolated_site_dir must be the designated site"),
            ):
                rc, out, _ = run(name, **kw)
                self.assertEqual(rc, 2, f"{name}: {out}")
                self.assertIn("status: T076_GRADING_PACKAGES_FAILED", out)
                self.assertIn(needle, out, name)

    def test_21_qwen4_no_hash_shard_and_byte_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qd = Path(td) / "Qwen4-35B-A3B"
            qd.mkdir()
            (qd / "config.json").write_text("{}", encoding="utf-8")
            shards = [f"model-{i:05d}-of-00033.safetensors" for i in range(1, 34)]
            (qd / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {f"w{i}": s for i, s in enumerate(shards)}}), encoding="utf-8"
            )
            for s in shards:
                (qd / s).write_bytes(b"a" * 10)
            ok_q4 = verify_qwen4_weight_lock_no_hash(
                qwen4_dir=qd, expected_shard_count=33, expected_total_shard_bytes=330
            )
            self.assertTrue(ok_q4["qwen4_ok"])
            self.assertFalse(ok_q4["computed_file_hash"])
            with self.assertRaises(AssertionError):
                verify_qwen4_weight_lock_no_hash(
                    qwen4_dir=qd, expected_shard_count=33, expected_total_shard_bytes=331
                )
            with self.assertRaises(AssertionError):
                verify_qwen4_weight_lock_no_hash(
                    qwen4_dir=qd, expected_shard_count=32, expected_total_shard_bytes=330
                )

    def test_22_teacher_empty_after_rescued_proxy_exception_counted(self) -> None:
        from training.t076_cross_backbone.rollout_and_cache import LiveArmMonitor

        class _FlakyThenEmptyTutor:
            def __init__(self) -> None:
                self.n = 0
                self.completions = self

            async def create(self, **kwargs):
                self.n += 1
                if self.n == 1:
                    raise RuntimeError("transient network blip")
                return type(
                    "_Resp",
                    (),
                    {
                        "choices": [type("_C", (), {"text": "", "finish_reason": "stop"})()],
                        "usage": type("_U", (), {"prompt_tokens": 5, "completion_tokens": 0})(),
                    },
                )()

        async def _call_with_1_retry(fn, *args, **kwargs):
            try:
                return await fn(*args)
            except Exception:
                return await fn(*args)

        async def _run() -> None:
            specs = build_all_t076_arm_specs()
            mon = LiveArmMonitor(["C1"])
            with patch("eduardo.utils.call_openai_with_retries", side_effect=_call_with_1_retry):
                res = await run_t076_dialogue_with_telemetry(
                    spec=specs["C1"], problem_id="p_combo", rollout_idx=0,
                    problem="Solve x = 1.", gold_answer="1",
                    tutor_client=_FlakyThenEmptyTutor(), tutor_model="tutor-qwen38-27b",
                    student_client=_MockStudentClient(), student_model="student-8b",
                    grader=_MockHybridGrader(), tokenizer=_RoundTripTokenizer("qwen38"),
                    weight_sha256="w", template_sha256="t", monitor=mon, is_final_attempt=True,
                )
            self.assertEqual(res["finish_reason"], "teacher_empty")
            snap = mon.snapshot()["C1"]
            self.assertEqual(snap["final_failures"], 1)
            self.assertEqual(snap["raw_attempt_failures"], 2)

        asyncio.run(_run())


    def test_23_posttest_grade_result_source_field(self) -> None:
        from dataclasses import dataclass
        from training.t076_cross_backbone.rollout_and_cache import run_t076_posttest_standard_with_samples

        @dataclass
        class _GRSourceOnly:
            correct: bool
            llm_called: bool
            technical_failure: bool
            source: str

        class _SrcGrader:
            async def grade(self, problem: str, gold: str, pred: str) -> _GRSourceOnly:
                return _GRSourceOnly(correct=True, llm_called=False, technical_failure=False, source="sympy_exact")

        probs = _make_synthetic_dev_problems(1)
        async def _run() -> None:
            res = await run_t076_posttest_standard_with_samples(
                prob=probs[0],
                dialogue_messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "try x"}],
                student_clients=[_MockStudentClient("The answer is \\boxed{42}.")],
                student_model="student-8b",
                grader=_SrcGrader(),
                arm_id="C1",
            )
            first_hk = sorted(res["posttest_samples"].keys())[0]
            self.assertEqual(res["posttest_samples"][first_hk][0]["grade_source"], "sympy_exact")

        asyncio.run(_run())


class TestT076V9(unittest.TestCase):
    """Rework 6 (Inbox #15 items 1-7, slot timing, Inbox #16 evidence rule)."""

    _setup = TestT076Stage0._g1_setup
    _clients = TestT076Stage0._g1_clients

    async def _group(self, run_dir: Path, grader, clients, **kw):
        wlocks, toks, probes = self._setup()
        tcs, scs = clients
        return await execute_group_run(
            base=run_dir.parents[2], mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=_make_synthetic_dev_problems(3),
            rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
            tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
            grader=grader, **{"concurrency": 4, "student_concurrency": 4, "bootstrap_draws": 50, **kw},
        )

    def _slots_and_history(self, run_dir: Path) -> tuple[Path, Path]:
        stem = "t076_smoke_qwen38_eduardo_group"
        return run_dir / "transcripts" / f"{stem}_slots.jsonl", run_dir / f"{stem}_monitor_history.json"

    # --- item 1
    def test_24_private_tag_stops_before_sending_in_all_four_arms(self) -> None:
        leaks = {
            "C1": ["[Spine] 1) read", "ok </think> more"],
            "C2": ["[phase] PHASE_1"],
            "C3": ["[Sp[Sp[Spine]ine]ine] 1) read", "x </CS_BSP_MEMORY>"],
            "A4": ["<cs_bsp_memory>note</cs_bsp_memory>"],
        }
        specs = build_all_t076_arm_specs()

        async def _run() -> None:
            for aid, texts in leaks.items():
                for text in texts:
                    mon = LiveArmMonitor([aid])
                    saved: list[int] = []
                    mon.persist = lambda: saved.append(len(mon.incidents))
                    student = _MockStudentClient()
                    with self.assertRaises(PrivateTagLeakAbort):
                        await run_t076_dialogue_with_telemetry(
                            spec=specs[aid], problem_id="p", rollout_idx=0, problem="Solve x = 42.", gold_answer="42",
                            tutor_client=_MockTutorClient([(f"plan</think>\n\n{text}", "stop")]),
                            tutor_model=T076_SERVED_MODEL_NAMES[specs[aid].model_key],
                            student_client=student, student_model="student-8b", grader=_MockHybridGrader(),
                            tokenizer=_RoundTripTokenizer("qwen38"), weight_sha256="w", template_sha256="t", monitor=mon,
                        )
                    self.assertEqual(student.messages_seen, [], f"{aid}: request was sent")
                    self.assertEqual(mon.abort_kind, "private_tag_leak")
                    self.assertEqual(saved, [1])
                    self.assertEqual((mon.incidents[0]["arm_id"], mon.incidents[0]["stage"]), (aid, "student_interaction"))
                    snap = mon.snapshot()[aid]
                    self.assertEqual((snap["final_failures"], snap["raw_attempt_failures"], snap["retries"]), (0, 0, 0))

            # Posttest: the built messages are checked too, whatever the frozen builder returns
            student, mon = _MockStudentClient(), LiveArmMonitor(["C1"])
            with patch(
                "training.cs_bsp_t052.batch_n_clients.build_posttest_messages_omit_teacher",
                return_value=[{"role": "user", "content": "notes [Plan] x"}],
            ), self.assertRaises(PrivateTagLeakAbort):
                await run_t076_posttest_standard_with_samples(
                    prob=_make_synthetic_dev_problems(1)[0], dialogue_messages=[{"role": "user", "content": "hi"}],
                    student_clients=[student], student_model="student-8b", grader=_MockHybridGrader(), arm_id="C1", monitor=mon,
                )
            self.assertEqual(student.messages_seen, [])
            self.assertEqual(mon.incidents[0]["stage"], "student_posttest_build")

        asyncio.run(_run())
        self.assertFalse(issubclass(PrivateTagLeakAbort, Exception))  # frozen `except Exception` cannot swallow it
        self.assertIsNone(find_private_tags([{"role": "user", "content": "Plan: state the phase [1]"}]))

    # --- item 2 and slot timing
    def test_25_classroom_judge_failure_blocks_and_resume_rejudges_only_that_turn(self) -> None:
        class _Grader(_MockHybridGrader):
            """First classroom grade fails for good; student says 41 in every classroom, so other turns are 'wrong'."""

            def __init__(self) -> None:
                super().__init__(trigger_llm_on_wrong=False)
                self.fail_next = True
                self.classroom: list[str] = []

            async def grade(self, problem, gold, pred):
                if problem.startswith("Solve"):
                    self.classroom.append(pred)
                    if self.fail_next:
                        self.fail_next = False
                        return {"correct": False, "used_llm": True, "tech_failed": True, "source": "rule_then_llm_failed"}
                return await super().grade(problem, gold, pred)

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                rd = Path(td) / RUN_ROOT / "judge"
                clients, gr = self._clients(), _Grader()
                r1 = await self._group(rd, gr, clients)
                rec = r1["report"]["reconciliation"]
                self.assertEqual((r1["rc"], r1["status"]), (2, "T076_HARD_STOP_RECONCILE_FAILED"))
                self.assertEqual((rec["dialogue_judge_failed_slots_count"], rec["missing_solve_slots_count"]), (1, 1))
                self.assertEqual(rec["terminal_tech_failed_samples_count"], 0)  # posttest itself is complete
                self.assertFalse(r1["report"]["comparable_results_valid"])
                slots, _hist = self._slots_and_history(rd)
                rows = [json.loads(x) for x in slots.read_text().splitlines()]
                bad = next(r for r in rows if not r["final_valid"])
                self.assertIsNone(bad["dialogue_grade_turns"][0]["correct"])
                self.assertIsNone(bad["ever_solved"])

                # A judgment edited by hand is rejected, not reused
                bent = json.loads(json.dumps(bad))
                bent["dialogue_grade_turns"][0].update(correct=True, tech_failed=False)
                self.assertEqual(
                    validate_cached_slot(bent, bent["cache_binding"])[:2], (False, "dialogue_grade_digest_mismatch")
                )

                n_grades, n_posttests = len(gr.classroom), gr.calls
                sent = len(clients[1][0].messages_seen)
                r2 = await self._group(rd, gr, clients)
                self.assertEqual(r2["rc"], 0)
                self.assertEqual(len(gr.classroom) - n_grades, 1)
                self.assertEqual(gr.calls - n_posttests, 1)
                self.assertEqual(len(clients[1][0].messages_seen), sent)
                self.assertEqual(sum(v["final_failures"] for v in r2["report"]["live_arm_monitor"].values()), 1)
                done = next(
                    json.loads(x) for x in slots.read_text().splitlines()
                    if (json.loads(x)["problem_id"], json.loads(x)["arm_id"]) == (bad["problem_id"], bad["arm_id"])
                )
                self.assertIsInstance(done["ever_solved"], bool)
                self.assertEqual(done["history_final_failures"], 1)
                self.assertEqual(done["dialogue_regraded_turns"], [2])
                # Timing: first segment kept, total is the sum
                self.assertEqual([x["kind"] for x in done["timing_segments"]], ["full", "resume"])
                self.assertEqual(done["started_utc"], bad["started_utc"])
                self.assertAlmostEqual(done["elapsed_s"], sum(x["elapsed_s"] for x in done["timing_segments"]), places=3)
                self.assertEqual(len(r2["report"]["timing"]["slots"]), 12)

        asyncio.run(_run())

    def test_26_closure_needs_solve_item_and_times(self) -> None:
        base = {"problem_id": "p1", "arm_id": "C1", "rollout_idx": 0, "calls": 100, "failures": 0, "final_valid": True, **_LANDED}
        for change, closed in (
            ({}, True), ({"ever_solved": False}, True), ({"ever_solved": None}, False),
            ({"dialogue_grader_tech_failed": True}, False), ({"ended_utc": None}, False), ({"elapsed_s": None}, False),
        ):
            r = reconcile_slots_and_posttest(
                [{**base, **change}], expected_problem_ids=["p1"], expected_arms=("C1",), rollouts_per_problem=1
            )
            self.assertEqual(r["closed_ok"], closed, change)

    # --- item 3
    def test_27_rescues_counted_by_kind_and_no_silent_sdk_retry(self) -> None:
        from training.t076_cross_backbone import runner as runner_mod

        self.assertEqual((runner_mod.TUTOR_TIMEOUT_S, runner_mod.STUDENT_TIMEOUT_S, runner_mod.JUDGE_TIMEOUT_S), (600.0, 300.0, 300.0))
        source = Path(runner_mod.__file__).read_text(encoding="utf-8")
        self.assertEqual(source.count("AsyncOpenAI(base_url"), 1)
        self.assertIn('AsyncOpenAI(base_url=url, api_key="EMPTY", max_retries=0, timeout=timeout_s)', source)

        class _Student(_MockStudentClient):
            """First merged request raises, second returns one answer too few, then normal."""

            async def _create(self, **kwargs):
                self.messages_seen.append([])
                if len(self.messages_seen) == 1:
                    raise RuntimeError("synthetic 500")
                n = int(kwargs.get("n", 1))
                return _FakeChatResp(["\\boxed{42}"] * (n - 1 if len(self.messages_seen) == 2 else n))

        class _Grader:
            def __init__(self) -> None:
                self.n = 0

            async def grade(self, *_a):
                self.n += 1  # the first verdict needed 3 judge attempts
                return {"correct": True, "used_llm": True, "tech_failed": False, "source": "llm", "attempts": 3 if self.n == 1 else 1}

        async def _run() -> None:
            mon = LiveArmMonitor(["C1"])
            prob = {**_make_synthetic_dev_problems(1)[0], "author_variant": None}
            prob["selfbuilt_variants"] = prob["selfbuilt_variants"][:1]

            async def no_sleep(_s: float) -> None:
                return None

            with patch("training.cs_bsp_t052.batch_n_clients.asyncio.sleep", no_sleep):
                res = await run_t076_posttest_standard_with_samples(
                    prob=prob, dialogue_messages=[{"role": "user", "content": "hi"}], student_clients=[_Student()],
                    student_model="student-8b", grader=_Grader(), arm_id="C1", monitor=mon,
                    student_semaphore=asyncio.Semaphore(1),
                )
            snap = mon.snapshot()["C1"]
            self.assertTrue(res["all_posttest_complete"])
            # Two failed merged requests of 8 answers each were rescued, plus two attempts inside the judge
            self.assertEqual(snap["rescued_by_kind"], {
                "dialogue_request": 0, "dialogue_rerun": 0, "posttest_batch": 16, "posttest_sample_retry": 0, "judge_internal": 2})
            self.assertEqual((snap["rescued_retries"], snap["raw_attempt_failures"], snap["final_failures"]), (18, 18, 0))
            self.assertEqual(snap["calls"], 16 + 16 + 16)
            self.assertEqual({k: res[k] for k in ("calls", "rescued_by_kind")}, {k: snap[k] for k in ("calls", "rescued_by_kind")})

        asyncio.run(_run())

    # --- item 4
    def test_27b_rescue_bounds_in_history_and_previous_summary(self) -> None:
        from inspect import signature
        from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
        from training.t076_cross_backbone import runner

        limit = signature(Qwen4HybridGrader).parameters["max_attempts"].default - 1

        def snapshot(calls, retries, **rescues):
            mon = LiveArmMonitor(T076_GROUP1_ARMS)
            total = sum(rescues.values())
            mon.seed_history("C1", calls=calls, retries=retries, raw_attempt_failures=total,
                             rescued_retries=total, rescued_by_kind=rescues)
            return mon.snapshot()

        # Each bad summary is below the corresponding valid history on every counter.
        cases = (
            (snapshot(1, 0, judge_internal=limit), snapshot(0, 0, judge_internal=limit)),
            (snapshot(2, 0, judge_internal=limit + 1), snapshot(1, 0, judge_internal=limit + 1)),
            (snapshot(2, 0, dialogue_request=1, posttest_batch=1),
             snapshot(1, 0, dialogue_request=1, posttest_batch=1)),
            (snapshot(3, 2, dialogue_rerun=1, posttest_sample_retry=1),
             snapshot(3, 1, dialogue_rerun=1, posttest_sample_retry=1)),
            (snapshot(1, 1, dialogue_rerun=1), snapshot(0, 1, dialogue_rerun=1)),
        )
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / RUN_ROOT / "bounds"
            rd.mkdir(parents=True)
            _, hist = self._slots_and_history(rd)
            summary = rd / "t076_smoke_qwen38_eduardo_group_summary.json"
            common = dict(mode="smoke", group="qwen38_eduardo_group", abort_kind=None, abort_reason=None)
            args = ["--check-history-only", "--mode", "smoke", "--base", td, "--run-dir", str(rd)]
            for valid, invalid in cases:
                hist.write_text(json.dumps(dict(common, schema=runner.MONITOR_HISTORY_SCHEMA,
                                                run_version=runner.T076_RUN_VERSION, incidents=[], arms=valid)))
                for prior, expected in ((valid, 0), (invalid, 2)):
                    summary.write_text(json.dumps(dict(common, private_tag_incidents=[], live_arm_monitor=prior)))
                    with patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()):
                        self.assertEqual(runner_main(args), expected, prior["C1"])

    def test_28_failure_history_survives_exception_and_corruption_stops(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                rd = Path(td) / RUN_ROOT / "hist"
                slots, hist = self._slots_and_history(rd)
                clients = self._clients()

                class _FailsOnce(_MockHybridGrader):
                    async def grade(self, problem, gold, pred):
                        if problem.startswith("Solve") and self.calls == 0:
                            self.calls += 1
                            return {"correct": False, "used_llm": True, "tech_failed": True, "source": "llm"}
                        return await super().grade(problem, gold, pred)

                gr = _FailsOnce(trigger_llm_on_wrong=False)
                real_append, landed = runner_append(), []

                def broken_append(path, rec):
                    # History already holds this slot's counts before the row is written
                    on_disk = json.loads(hist.read_text())["arms"][rec["arm_id"]]
                    self.assertGreaterEqual(on_disk["calls"], rec["history_calls"])
                    if len(landed) == 4:
                        raise OSError("synthetic disk error")
                    landed.append(rec["arm_id"])
                    real_append(path, rec)

                with patch("training.t076_cross_backbone.runner._append_jsonl_0600", broken_append):
                    with self.assertRaises(OSError):
                        await self._group(rd, gr, clients, concurrency=1)
                saved = json.loads(hist.read_text())
                self.assertEqual(saved["abort_kind"], "internal_error")
                self.assertEqual(sum(h["final_failures"] for h in saved["arms"].values()), 1)
                self.assertEqual(len(slots.read_text().splitlines()), 4)

                r = await self._group(rd, gr, clients)
                self.assertEqual(r["rc"], 0)
                snap = r["report"]["live_arm_monitor"]
                self.assertEqual(sum(v["final_failures"] for v in snap.values()), 1)
                for a, v in snap.items():
                    self.assertGreaterEqual(v["calls"], saved["arms"][a]["calls"])

                good = hist.read_text()
                low = json.loads(good)
                low["arms"]["C1"]["final_failures"] = -1
                fewer = json.loads(good)
                for h in fewer["arms"].values():
                    h.update(calls=0)
                n_sent = len(clients[1][0].messages_seen)
                for text in ("", good[:40], "[]", json.dumps(low), json.dumps(fewer), None):
                    hist.unlink() if text is None else hist.write_text(text)
                    with self.assertRaises(T076HardStop) as cm:
                        await self._group(rd, gr, clients)
                    self.assertEqual(cm.exception.status, "T076_HARD_STOP_MONITOR_HISTORY_CORRUPT")
                    self.assertEqual(hist.read_text() if hist.exists() else None, text)
                self.assertEqual(len(clients[1][0].messages_seen), n_sent)

        def runner_append():
            from training.t076_cross_backbone import runner as m
            return m._append_jsonl_0600

        asyncio.run(_run())

    def test_28b_zero_slots_history_must_survive_restart(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / RUN_ROOT / "first"
            clients = self._clients(tutor_cycle=[("plan</think>\n\n[Spine] 1) read", "stop")])
            tutor = clients[0]["qwen38_27b"][0]
            slots, hist = self._slots_and_history(rd)
            summary = rd / "t076_smoke_qwen38_eduardo_group_summary.json"

            def run():
                return asyncio.run(self._group(rd, _MockHybridGrader(), clients, concurrency=1))

            self.assertEqual(run()["status"], "T076_HARD_STOP_PRIVATE_TAG_LEAK")
            self.assertEqual(slots.read_bytes(), b"")
            self.assertEqual(len(tutor.prompts_seen), 1)
            saved = json.loads(hist.read_text())
            for edit in ({"incidents": []}, {"abort_kind": None}, {"abort_kind": "wrong"},
                         {"incidents": [], "abort_kind": None, "abort_reason": None}, None):
                hist.unlink() if edit is None else hist.write_text(json.dumps({**saved, **edit}))
                before = {p: p.stat().st_ctime_ns for p in [rd, *rd.rglob("*")]}
                with self.assertRaises(T076HardStop) as cm:
                    run()
                self.assertEqual(cm.exception.status, "T076_HARD_STOP_MONITOR_HISTORY_CORRUPT")
                self.assertEqual({p: p.stat().st_ctime_ns for p in [rd, *rd.rglob("*")]}, before)
            with patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()):
                self.assertEqual(runner_main(["--check-history-only", "--base", td, "--mode", "smoke", "--run-dir", str(rd)]), 2)
            slots.unlink()
            with self.assertRaises(T076HardStop):
                run()  # summary alone, as in v9
            summary.unlink()
            slots.touch()
            with self.assertRaises(T076HardStop):
                run()  # interrupted before summary
            self.assertEqual(len(tutor.prompts_seen), 1)
            self.assertFalse(clients[1][0].messages_seen)

    def test_29_history_write_is_atomic_and_follows_every_final_failure(self) -> None:
        from training.t076_cross_backbone.runner import write_json_atomic

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "h.json"
            write_json_atomic(p, {"v": 1})
            with patch("os.replace", side_effect=OSError("synthetic")), self.assertRaises(OSError):
                write_json_atomic(p, {"v": 2})
            self.assertEqual(json.loads(p.read_text()), {"v": 1})
            self.assertEqual(p.stat().st_mode & 0o777, 0o600)
            self.assertEqual(list(p.parent.iterdir()), [p])
            for target in (p, p.with_name("absent")):
                link = p.with_name("unsafe")
                link.symlink_to(target)
                with self.assertRaises(ValueError):
                    write_json_atomic(link, {"v": 3})
                link.unlink()
            self.assertEqual(json.loads(p.read_text()), {"v": 1})
            self.assertFalse((p.parent / "absent").exists())
        mon, seen = LiveArmMonitor(["C1"]), []
        mon.persist = lambda: seen.append(mon.final_failures["C1"])
        mon.record("C1", calls=100)
        mon.record("C1", calls=1, raw_failures=1)
        self.assertEqual(seen, [])
        mon.record("C1", final_failures=1)
        self.assertEqual(seen, [1])

    # --- item 6
    def test_30_pretest_evidence_needs_all_three_checks(self) -> None:
        from training.t076_cross_backbone.pretest_evidence import verify_pretest_evidence
        from training.t076_cross_backbone.synthetic_pro5000 import replaced_file, write_dev100

        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base"
            write_dev100(base)
            paths = dev100_data_paths(base)
            ckpt, val = paths["pretest_ckpt"], paths["val_parquet"]

            def check(mode="raw_and_report"):
                return verify_pretest_evidence(mode, pretest_ckpt=ckpt, val_parquet=val, expected_ckpt=ckpt)

            ok = check()
            self.assertTrue(ok["ok"], ok["errors"])
            self.assertEqual(ok["groups"], {"base": "ok", "raw_keys": "ok", "raw_answers": "ok", "report": "ok"})
            self.assertIs(ok["same_source_proven"], False)
            self.assertIn("即使全部对上也证明不了当时用的是哪份学生权重和分词器", ok["same_source_gap"])
            for mode in (None, "", "legacy_report", "all", "RAW_AND_REPORT"):
                self.assertEqual((check(mode)["ok"], check(mode)["status"]), (False, "MODE_NOT_SELECTED"))
                with patch("sys.stdout", io.StringIO()) as buf, patch("sys.stderr", io.StringIO()):
                    rc = weight_locks_main(["--base", str(base), *(["--pretest-evidence-mode", mode] if mode is not None else [])])
                self.assertEqual(rc, 2)
                self.assertIn("status: T076_PRETEST_EVIDENCE_MODE_NOT_SELECTED", buf.getvalue())

            items = sorted((ckpt.parent / "items").iterdir())
            self.assertEqual([p.name for p in items], [f"{i:024x}.json" for i in range(278)])
            doc = json.loads(items[0].read_text())
            flipped = json.loads(json.dumps(doc))
            r0 = flipped["responses"][0]
            r0["correct"] ^= 1
            r0["status"] = "correct" if r0["correct"] else "incorrect"
            short = {**doc, "responses": doc["responses"][:15]}
            renamed = {**doc, "variant_id": "someone_else"}
            raw = ckpt.read_bytes()
            for path, content, bad_group, only_report_ok in (
                (items[0], json.dumps(renamed).encode(), "raw_keys", True),
                (items[0], None, "raw_keys", True),
                (items[0], json.dumps(flipped).encode(), "raw_answers", True),
                (items[0], json.dumps(short).encode(), "raw_answers", True),
                (ckpt, raw.replace(b'"grader_llm_calls":16', b'"grader_llm_calls":15', 1), "report", False),
                (ckpt, raw[:-1], "base", True),
            ):
                with replaced_file(path, content):
                    res = check()
                self.assertFalse(res["ok"])
                self.assertEqual(res["groups"][bad_group], "MISMATCH", res["errors"])
                # The report alone would have passed most of these: that is why it is not enough
                self.assertEqual(res["groups"]["report"] == "ok", only_report_ok)
            (ckpt.parent / "items").rename(ckpt.parent / "gone")
            self.assertEqual((check()["ok"], check()["status"]), (False, "INCOMPLETE"))

    def test_31_author_mapping_is_exactly_the_100_problems(self) -> None:
        ids = [f"s{i}" for i in range(100)]
        good = {i: {"transfer_problem": "q", "transfer_answer": "1", "pre_solve_rate_transfer_problem": 0.5} for i in ids}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "author_transfer_lookup.json"
            p.write_text(json.dumps(good))
            self.assertEqual(len(load_locked_author_lookup(p, ids)), 100)
            p.write_text('{"s0":' + json.dumps(good["s0"]) + "," + json.dumps(good)[1:])
            with self.assertRaises(T076HardStop):
                load_locked_author_lookup(p, ids)
            for bad in (
                {**good, "s7": {**good["s7"], "transfer_answer": None}},
                {**good, "s7": {**good["s7"], "transfer_problem": []}},
                {**good, "s7": {**good["s7"], "pre_solve_rate_transfer_problem": True}},
                {k: v for k, v in good.items() if k != "s7"}, {**good, "extra": good["s0"]},
                {**good, "s7": {**good["s7"], "transfer_problem": " "}}, {**good, "s7": {"transfer_problem": "q"}}, [],
            ):
                p.write_text(json.dumps(bad))
                with self.assertRaises(T076HardStop) as cm:
                    load_locked_author_lookup(p, ids)
                self.assertEqual(cm.exception.status, "T076_HARD_STOP_AUTHOR_LOOKUP")
            p.unlink()
            with self.assertRaises(T076HardStop):
                load_locked_author_lookup(p, ids)

    def test_31b_rejected_evidence_not_reopened_or_echoed(self) -> None:
        from training.t076_cross_backbone.synthetic_pro5000 import write_dev100
        from training.t076_cross_backbone import weight_locks as locks

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            write_dev100(base)
            paths = dev100_data_paths(base)
            ckpt = paths["pretest_ckpt"]
            raw = ckpt.read_bytes().replace(b"syn000", b"SENTINEL_ID", 1)
            for value in (b"15", b'"SENTINEL_VALUE"'):
                bad = raw.replace(b'"k_samples":16', b'"k_samples":' + value, 1)
                self.assertNotEqual(raw, bad)
                ckpt.write_bytes(bad)
                check = verify_frozen_pretest_ckpt(ckpt)
                self.assertFalse(check["ok"])
                self.assertNotIn("SENTINEL", str(check["errors"]))
                buf = io.StringIO()
                with patch.object(locks, "check_grading_packages", return_value={"ok": True}), \
                        patch.object(locks, "verify_frozen_pretest_ckpt") as reread, \
                        patch.object(locks, "verify_all_model_locks") as models, \
                        patch("sys.stdout", buf), patch("sys.stderr", buf):
                    rc = weight_locks_main(["--base", td, "--pretest-evidence-mode", "raw_and_report",
                                            "--out-json", str(base / RUN_ROOT / "receipt.json")])
                self.assertEqual(rc, 2)
                self.assertIn("ckpt_bad_rows", buf.getvalue())
                self.assertNotRegex(buf.getvalue(), "SENTINEL|Traceback")
                reread.assert_not_called()
                models.assert_not_called()

    # --- item 7
    def test_32_model_dirs_exact_names_bytes_fields_and_records(self) -> None:
        from training.t076_cross_backbone.synthetic_pro5000 import (
            replaced_file, write_hf_download_records, write_model_dir,
        )

        with tempfile.TemporaryDirectory() as td:
            dirs = {mk: write_model_dir(mk, Path(td) / mk) for mk in ("qwen38_27b", "eduardo_27b", "student_llama8b")}
            for mk, d in dirs.items():
                res = verify_teacher_weight_lock(mk, d)
                self.assertEqual(res["per_shard_bytes_checked"], len(MODEL_LOCK_SPECS[mk]["shards"]))
                self.assertEqual((res["revision_status"], res["recorded_lfs_status"], res["file_hash_status"]), ("无记录", "无记录", "未实算"))
                self.assertFalse(res["computed_file_hash"])
            q = dirs["qwen38_27b"]
            self.assertEqual(verify_teacher_weight_lock("qwen38_27b", q)["owner_receipt"], "2026-12-25 QWEN38_WEIGHTS_OK 18/18")
            with self.assertRaises(RuntimeError):
                verify_teacher_weight_lock("qwen38_27b", q, verify_lfs_sha256=True)

            def stops(mk: str, needle: str) -> None:
                with self.assertRaises(AssertionError) as cm:
                    verify_teacher_weight_lock(mk, dirs[mk])
                self.assertIn(needle, str(cm.exception))
                self.assertIn("do not re-download weights", str(cm.exception))

            # Two shards swap one byte: count and total are unchanged, per-shard bytes are not
            a, b = (q / n for n in sorted(MODEL_LOCK_SPECS["qwen38_27b"]["shards"])[:2])
            sizes = a.stat().st_size, b.stat().st_size
            os.truncate(a, sizes[0] - 1), os.truncate(b, sizes[1] + 1)
            stops("qwen38_27b", "bytes: got")
            os.truncate(a, sizes[0]), os.truncate(b, sizes[1])
            extra = q / "model-extra.safetensors"
            extra.write_bytes(b"x")
            stops("qwen38_27b", "disk shard names")
            extra.unlink()

            def edited(path: Path, old: str, new: str) -> bytes:
                raw = path.read_bytes()
                out = raw.replace(old.encode(), new.encode(), 1)
                self.assertNotEqual(out, raw)
                return out.rstrip(b" ").ljust(len(raw))

            idx, cfg, tok, gen = (q / n for n in ("model.safetensors.index.json", "config.json", "tokenizer_config.json", "generation_config.json"))
            first = sorted(MODEL_LOCK_SPECS["qwen38_27b"]["shards"])[0]
            for path, content, needle in (
                (idx, edited(idx, f'"w0": "{first}"', '"w0": "model-other.safetensors"'), "index shard names"),
                (cfg, edited(cfg, '"num_hidden_layers": 64', '"num_hidden_layers": 63'), "num_hidden_layers"),
                (tok, edited(tok, "<|im_end|>", "<|im_xnd|>"), "eos_token"),
                (gen, edited(gen, "248046", "248045"), "eos_token_id"),
                (tok, tok.read_bytes() + b" ", "tokenizer_config.json bytes"),
            ):
                with replaced_file(path, content):
                    stops("qwen38_27b", needle)

            write_hf_download_records("qwen38_27b", q)
            res = verify_teacher_weight_lock("qwen38_27b", q)
            self.assertEqual((res["revision_status"], res["recorded_lfs_status"], res["file_hash_status"]), ("已核", "已核", "未实算"))
            write_hf_download_records("qwen38_27b", q, revision="0" * 40)
            stops("qwen38_27b", "recorded revision")
            write_hf_download_records("student_llama8b", dirs["student_llama8b"], revision="1" * 40)
            self.assertEqual(verify_teacher_weight_lock("student_llama8b", dirs["student_llama8b"])["revision_status"], "无记录")

    # --- new run directory
    def test_33_v9_run_dir_and_scripts(self) -> None:
        from training.t076_cross_backbone.arm_configs import T076_L2S_SITE, T076_RUN_ROOT, T076_RUN_VERSION

        self.assertEqual(T076_RUN_VERSION, "t076_cross_backbone_v9")
        self.assertTrue(T076_RUN_ROOT.endswith("/runs/t076_cross_backbone_v9"))
        self.assertTrue(T076_L2S_SITE.endswith("/runs/t076_cross_backbone_v1/deps_l2s154/site"))
        with tempfile.TemporaryDirectory() as td:
            old = Path(td) / "runs" / "t076_cross_backbone_v1"
            old.mkdir(parents=True)
            (Path(td) / "link").symlink_to(old)
            for p in (old, old / "stage1_smoke", Path(td) / "link" / "x"):
                with self.assertRaises(T076HardStop):
                    assert_not_legacy_run_dir(p)
            assert_not_legacy_run_dir(Path(td) / "runs" / "t076_cross_backbone_v9")
        here = Path(__file__).resolve().parent
        for name in ("run_stage0_pro5000_check.sh", "run_stage1_smoke.sh", "run_stage2_dev100.sh"):
            text = (here / name).read_text(encoding="utf-8")
            self.assertIn("runs/t076_cross_backbone_v9/", text)
            self.assertNotIn("|| true\n\necho \"=== WEIGHT", text)
            self.assertEqual([x for x in text.splitlines() if "t076_cross_backbone_v1/" in x and "deps_l2s154/site" not in x], [])
            p = subprocess.run(
                ["bash", str(here / name)], capture_output=True, text=True, cwd="/",
                env={"PATH": os.environ["PATH"], "PRETEST_EVIDENCE_MODE": "legacy_report", "CONFIRM_STAGE1_PASSED": "1"},
            )
            self.assertEqual((p.returncode, p.stdout), (2, ""), name)
            self.assertIn("must be raw_and_report", p.stderr)

    def test_34_launchers_refuse_before_writing_or_importing(self) -> None:
        from training.t076_cross_backbone.path_guards import ENV, SITE
        from training.t076_cross_backbone.synthetic_pro5000 import write_fake_dist

        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base"
            old = base / SITE.parts[0] / SITE.parts[1]
            (base / SITE).mkdir(parents=True)
            old.chmod(0o755)
            (base / ENV / "bin").mkdir(parents=True)
            # No launch beyond the guard can succeed, even if the guard regresses.
            fake = base / ENV / "bin" / "python"
            fake.write_text("#!/bin/sh\nexit 99\n")
            fake.chmod(0o700)
            (base / "alias").symlink_to(old)
            fresh = base / RUN_ROOT / "fresh"
            fresh.mkdir(parents=True)
            (fresh / "logs").symlink_to(old)
            log_file = base / RUN_ROOT / "log_file"
            (log_file / "logs").mkdir(parents=True)
            (log_file / "logs" / "vllm_qwen4.log").symlink_to(old / "target")
            other = Path(td) / "elsewhere" / SITE
            write_fake_dist(other, "latex2sympy2", "latex2sympy2", "1.5.4")
            env = {"BASE": str(base), "PATH": os.environ["PATH"], "CONFIRM_STAGE1_PASSED": "1"}

            def state():
                return {p: (p.lstat().st_mode, p.lstat().st_ctime_ns) for p in [base, *base.rglob("*")]}

            scripts = sorted(here.glob("run_stage*.sh"))
            self.assertEqual(len(scripts), 3)
            for script in scripts:
                for path in (old, old / "new", base / "alias" / "new", fresh, log_file, base / RUN_ROOT / "other_site"):
                    wrong_site = path.name == "other_site"
                    site = other if wrong_site else base / SITE
                    before = state()
                    proc = subprocess.run(
                        ["bash", str(script)], cwd=here.parents[1], capture_output=True, text=True,
                        env={**env, "RUN_DIR": str(path), "T076_L2S_SITE": str(site)},
                    )
                    self.assertEqual(proc.returncode, 2, (script, path, proc.stderr))
                    self.assertIn("GRADING_PACKAGES_FAILED" if wrong_site else "LEGACY_RUN_DIR", proc.stderr)
                    self.assertEqual(state(), before, (script, path))

    def test_35_grading_paths_anchored_at_base_before_import(self) -> None:
        from training.t076_cross_backbone.path_guards import ENV, SITE, grading_path_errors
        from training.t076_cross_backbone import weight_locks as locks

        with tempfile.TemporaryDirectory() as td:
            base, other = Path(td) / "base", Path(td) / "other"
            for root in (base, other):
                (root / SITE).mkdir(parents=True)
                (root / ENV).mkdir(parents=True)
            self.assertFalse(grading_path_errors(base, base / ENV, base / SITE))

            def reject(env, site):
                with patch.object(locks.importlib_metadata, "distribution") as metadata, \
                        patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()), \
                        patch.object(locks.importlib, "import_module") as imports:
                    rc = weight_locks_main(["--base", str(base), "--check-grading-packages",
                                            "--base-env-dir", str(env), "--isolated-site-dir", str(site)])
                self.assertEqual(rc, 2)
                imports.assert_not_called()
                metadata.assert_not_called()

            reject(other / ENV, base / SITE)
            reject(base / ENV, other / SITE)
            for rel in (ENV, SITE):
                p = (base / rel).parent
                saved = p.with_name(p.name + "_saved")
                p.rename(saved)
                p.symlink_to((other / rel).parent)
                reject(base / ENV, base / SITE)
                p.unlink()
                saved.rename(p)

    def test_36_static_package_checks_precede_every_import_in_both_entries(self) -> None:
        from training.t076_cross_backbone.path_guards import ENV, SITE
        from training.t076_cross_backbone.synthetic_pro5000 import write_fake_dist

        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as td:
            for fault in ("wrong_version", "missing_metadata", "outside", "missing_module", "valid"):
                base = Path(td) / fault
                site, iso = base / ENV / "site-packages", base / SITE
                sentinel = base / "imported"
                for home, dist, name, version in (
                    (site, "math-verify", "math_verify", "0.8.0"),
                    (site, "latex2sympy2-extended", "latex2sympy2_extended", "1.10.2"),
                    (iso, "latex2sympy2", "latex2sympy2", "1.5.3" if fault == "wrong_version" else "1.5.4"),
                ):
                    write_fake_dist(home, dist, name, version)
                    module = home / f"{name}.py"
                    module.write_text(f"with open({str(sentinel)!r}, 'a') as f: f.write('x')\n")
                # Fail the LAST package. Even the first two modules must remain unexecuted.
                if fault == "missing_metadata":
                    (iso / "latex2sympy2-1.5.4.dist-info" / "METADATA").unlink()
                elif fault == "outside":
                    module.rename(base / "outside.py")
                    module.symlink_to(base / "outside.py")
                elif fault == "missing_module":
                    module.unlink()
                for entry, args in (
                    ("weight_locks", ["--check-grading-packages"]),
                    ("runner", ["--mode", "smoke", "--run-dir", str(base / RUN_ROOT / "case"),
                                "--pretest-evidence-mode", "raw_and_report"]),
                ):
                    if fault == "valid" and entry == "runner":
                        continue
                    with self.subTest(fault=fault, entry=entry):
                        proc = subprocess.run(
                            [sys.executable, "-B", "-m", f"training.t076_cross_backbone.{entry}",
                             "--base", str(base), *args], cwd=repo, capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (site, iso, repo)))},
                        )
                        if fault == "valid":
                            self.assertEqual(proc.returncode, 0, proc.stderr)
                            self.assertEqual(sentinel.read_text(), "xxx")
                        else:
                            self.assertEqual(proc.returncode, 2, proc.stderr)
                            self.assertIn("T076_GRADING_PACKAGES_FAILED", proc.stdout)
                            self.assertFalse(sentinel.exists(), proc.stdout)

    def test_37_reject_links_and_outside_runs_before_history_and_launch(self) -> None:
        from training.t076_cross_backbone.path_guards import ENV, SITE

        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / SITE).mkdir(parents=True)
            (base / ENV / "bin").mkdir(parents=True)
            fake = base / ENV / "bin/python"
            fake.write_text("#!/bin/sh\nexit 99\n")
            fake.chmod(0o700)
            rd = base / RUN_ROOT / "run"
            (rd / "transcripts").mkdir(parents=True)
            old = (base / SITE).parents[1]
            (old / "kept").write_text("kept")
            other = base / "runs/other_r1"

            def state():
                return {p: (p.lstat().st_mode, p.lstat().st_ctime_ns) for p in [base, *base.rglob("*")]}

            def reject(run, mode):
                before = state()
                with patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()):
                    rc = runner_main(["--mode", mode, "--base", td, "--run-dir", str(run), "--check-history-only"])
                self.assertEqual(rc, 2)
                script = "run_stage1_smoke.sh" if mode == "smoke" else "run_stage2_dev100.sh"
                proc = subprocess.run(
                    ["bash", str(here / script)], cwd=here.parents[1], text=True, capture_output=True,
                    env={"PATH": os.environ["PATH"], "BASE": td, "RUN_DIR": str(run), "CONFIRM_STAGE1_PASSED": "1"},
                )
                self.assertEqual(proc.returncode, 2, (run, proc.stderr))
                self.assertEqual(state(), before)

            for mode in ("smoke", "full"):
                reject(other, mode)
                stem = f"t076_{mode}_qwen38_eduardo_group_"
                for folder, name in ((rd, "summary.json"), (rd, "monitor_history.json"),
                                     (rd / "transcripts", "slots.jsonl")):
                    for suffix in ("", ".tmp"):
                        link = folder / (stem + name + suffix)
                        for target in (old / "kept", old / "new"):
                            link.symlink_to(target)
                            reject(rd, mode)
                            link.unlink()
                for sub in ("logs", "tmp", "transcripts"):
                    run = base / RUN_ROOT / f"link_{mode}_{sub}"
                    run.mkdir()
                    (run / sub).symlink_to(other)
                    reject(run, mode)
            self.assertFalse(other.exists())
            self.assertFalse((old / "new").exists())
            self.assertEqual((old / "kept").read_text(), "kept")

    def test_38_launchers_use_short_tmpdir_and_refuse_long_or_linked(self) -> None:
        from training.t076_cross_backbone.path_guards import ENV, SITE

        here = Path(__file__).resolve().parent
        self.assertEqual(len("/data/users/zhujie/bzhang/a_group_pro5000/tmp"), 45)

        def launch(script, tmp_len, tmp_kind=None):
            """Run the real launcher under a BASE whose BASE/tmp is exactly tmp_len characters long."""
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                td = os.path.realpath(td)
                pad = tmp_len - len(td) - len("//tmp")
                self.assertGreater(pad, 0)
                base = Path(td) / ("b" * pad)
                tmp = base / "tmp"
                self.assertEqual(len(str(tmp)), tmp_len)
                (base / SITE).mkdir(parents=True)
                bindir = base / ENV / "bin"
                bindir.mkdir(parents=True)
                # The launcher puts this bin first on PATH: nothing real (GPU query, service) can run.
                for name, body in (("python", 'echo "$TMPDIR" >> "$BASE/python_calls"; exit 99'),
                                   ("setsid", 'echo x >> "$BASE/service_started"'),
                                   ("nvidia-smi", "exit 0"), ("sleep", "exit 0")):
                    (bindir / name).write_text(f"#!/bin/sh\n{body}\n")
                    (bindir / name).chmod(0o700)
                old = (base / SITE).parents[1]
                if tmp_kind == "link_v1":
                    tmp.symlink_to(old)
                elif tmp_kind == "link_dangling":
                    tmp.symlink_to(old / "new")
                elif tmp_kind == "link_dir":
                    (base / "other").mkdir()
                    tmp.symlink_to(base / "other")
                elif tmp_kind == "file":
                    tmp.write_text("kept")
                elif tmp_kind == "dir":
                    tmp.mkdir()
                run = base / RUN_ROOT / "run"
                if tmp_kind != "dir":
                    run.parent.mkdir(parents=True)
                if tmp_kind == "link_v1" or tmp_len > 70:
                    run.mkdir()  # an existing run must keep its mode and must not reach the history check
                    run.chmod(0o755)

                def state():
                    return {p: (p.lstat().st_mode, p.lstat().st_ctime_ns) for p in [base, *base.rglob("*")]}

                before = state()
                proc = subprocess.run(
                    ["bash", str(here / script)], cwd=here.parents[1], capture_output=True, text=True,
                    env={"PATH": os.environ["PATH"], "BASE": str(base), "RUN_DIR": str(run),
                         "CONFIRM_STAGE1_PASSED": "1", "TMPDIR": str(run / "tmp")},
                )
                self.assertFalse((base / "service_started").exists())
                if proc.returncode == 2:
                    self.assertEqual(state(), before, proc.stderr)
                else:
                    # Past the gate: every process inherits BASE/tmp, not the inherited RUN_DIR/tmp.
                    self.assertEqual((base / "python_calls").read_text(), f"{tmp}\n")
                    self.assertTrue(tmp.is_dir() and (run / "logs").is_dir())
                    self.assertFalse((run / "tmp").exists())
                return proc

        for script in ("run_stage1_smoke.sh", "run_stage2_dev100.sh"):
            text = (here / script).read_text(encoding="utf-8")
            self.assertIn('BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"', text)
            self.assertEqual([x for x in text.splitlines() if "TMPDIR=" in x], ['export TMPDIR="${BASE}/tmp"'])
            for tmp_len, kind in ((45, None), (45, "dir"), (70, None)):
                with self.subTest(script=script, tmp_len=tmp_len, kind=kind):
                    proc = launch(script, tmp_len, kind)
                    self.assertEqual(proc.returncode, 99, proc.stderr)
                    self.assertNotIn("HARD STOP", proc.stderr)
            for tmp_len in (71, 123, 124):
                with self.subTest(script=script, tmp_len=tmp_len):
                    proc = launch(script, tmp_len)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertIn(f"TMPDIR is {tmp_len} characters, limit 70", proc.stderr)
            for kind in ("link_v1", "link_dangling", "link_dir", "file"):
                with self.subTest(script=script, kind=kind):
                    proc = launch(script, 45, kind)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertIn("TMPDIR must be a real directory", proc.stderr)


if __name__ == "__main__":
    unittest.main()
