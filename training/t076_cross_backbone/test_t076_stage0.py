"""T-076 Stage 0 CPU synthetic unit tests (Rework 2: all Inbox #2 & #3 positive/negative cases).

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
import hashlib
import io
import json
from pathlib import Path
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
    T076_PROMPT_PAIRS,
    T076_SERVED_MODEL_NAMES,
    assert_t076_arm_invariants,
    build_all_t076_arm_specs,
    export_t076_locked_manifest,
)
from training.t076_cross_backbone.rollout_and_cache import (
    check_student_view_isolation,
    compute_conversation_digest,
    run_t076_dialogue_with_telemetry,
    verify_served_model_identity,
)
from training.t076_cross_backbone.runner import (
    build_interleaved_schedule,
    execute_group_run,
    main as runner_main,
)
from training.t076_cross_backbone.stats import (
    compute_t076_full_report,
    reconcile_slots_and_posttest,
)
from training.t076_cross_backbone.weight_locks import (
    main as weight_locks_main,
    probe_template_serialization,
    verify_frozen_pretest_ckpt,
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
            "meta_hashes": {
                "model.safetensors.index.json": f"idx_sha_{mk}",
                "chat_template.jinja": f"tmpl_sha_{mk}",
            },
        }
        for mk in ("qwen38_27b", "eduardo_27b", "qwen36_27b")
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    def test_01_seven_arms_prompt_pairs_and_invariants(self) -> None:
        specs = build_all_t076_arm_specs()
        self.assertEqual(tuple(specs.keys()), T076_ALL_ARMS)
        for q38_arm, q36_arm in T076_PROMPT_PAIRS:
            self.assertEqual(specs[q38_arm].system_prompt_template, specs[q36_arm].system_prompt_template)
            self.assertEqual(specs[q38_arm].system_prompt_sha256, specs[q36_arm].system_prompt_sha256)
            self.assertEqual(specs[q38_arm].use_cs_bsp_memory, specs[q36_arm].use_cs_bsp_memory)
        self.assertEqual(specs["A4"].system_prompt_template, specs["C1"].system_prompt_template)
        self.assertEqual({a for a, s in specs.items() if s.use_cs_bsp_memory}, set(T076_MEMORY_ARMS))

        bad = dict(specs)
        bad["C1"] = replace(specs["C1"], system_prompt_template=specs["C2"].system_prompt_template)
        with self.assertRaises(AssertionError):
            assert_t076_arm_invariants(bad)

        m1 = export_t076_locked_manifest(specs)
        m2 = export_t076_locked_manifest(specs)
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])

    def test_02_forbidden_test_paths_blocked(self) -> None:
        for bad_path in ("/data/test500_eval/eval.jsonl", "runs/t056_test500/out.jsonl", "data/test.parquet"):
            with self.assertRaises(PermissionError):
                assert_no_forbidden_stage01_path(bad_path)

    def test_03_sentinel_turn1_turn2_memory_real_messages_and_isolation(self) -> None:
        specs = build_all_t076_arm_specs()
        async def _run_all() -> None:
            for aid in T076_ALL_ARMS:
                spec = specs[aid]
                fam = "qwen38" if spec.model_key == "qwen38_27b" else ("eduardo" if spec.model_key == "eduardo_27b" else "qwen36")
                tok = _RoundTripTokenizer(family=fam)
                tc = _MockTutorClient(list(_STANDARD_TUTOR_CYCLE))
                sc = _MockStudentClient("I think the answer is \\boxed{42}.")
                res = await run_t076_dialogue_with_telemetry(
                    spec=spec, problem_id="dev_sentinel_001", rollout_idx=0,
                    problem="Solve x = 42.", gold_answer="42",
                    tutor_client=tc, tutor_model=T076_SERVED_MODEL_NAMES[spec.model_key],
                    student_client=sc, student_model="student-8b", grader=_MockHybridGrader(),
                    tokenizer=tok, weight_sha256="wsha_test", template_sha256="tsha_test",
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

    def test_05_weight_locks_and_strict_pretest_freeze_all_negatives(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_dir = root / "real_qwen38"
            real_dir.mkdir()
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

            self.assertTrue(verify_teacher_weight_lock("qwen38_27b", real_dir, strict_metadata_sha=False, verify_shard_sizes=False)["ok"])
            with self.assertRaises(AssertionError):
                verify_teacher_weight_lock("qwen38_27b", real_dir, strict_metadata_sha=False, verify_shard_sizes=False, verify_lfs_sha256=True)

            # 1) Valid T-051 pretest + confirmed SHA-256 -> ok=True, hash_locked=True
            pt = root / "pretest" / "pretest_ckpt.jsonl"
            pt_sha = _write_synthetic_pretest_ckpt(pt)
            ok_pt = verify_frozen_pretest_ckpt(pt, expected_sha256=pt_sha, require_expected_sha256=True)
            self.assertTrue(ok_pt["ok"], ok_pt)
            self.assertTrue(ok_pt["hash_locked"])

            # 2) Negative: unpassed SHA-256 (default Stage 1/2) MUST fail!
            no_hash = verify_frozen_pretest_ckpt(pt, expected_sha256=None, require_expected_sha256=True)
            self.assertFalse(no_hash["ok"])
            self.assertFalse(no_hash["hash_locked"])

            # 3) Negative: wrong SHA-256 MUST fail!
            bad_hash = verify_frozen_pretest_ckpt(pt, expected_sha256="a" * 64, require_expected_sha256=True)
            self.assertFalse(bad_hash["ok"])

            # 4) Negative: wrong provenance metadata (wrong student or fp16) MUST fail even without hash check!
            pt_bad_meta = root / "pretest" / "bad_meta.jsonl"
            bm_sha = _write_synthetic_pretest_ckpt(pt_bad_meta, student_model="Wrong-Student-7B", dtype="float16")
            bm_res = verify_frozen_pretest_ckpt(pt_bad_meta, expected_sha256=bm_sha, require_expected_sha256=True)
            self.assertFalse(bm_res["ok"])
            self.assertTrue(any("provenance_mismatch" in e for e in bm_res["errors"]))

            # 5) Negative: grader_tech_failed=1 MUST fail!
            pt_gtf = root / "pretest" / "gtf.jsonl"
            gtf_sha = _write_synthetic_pretest_ckpt(pt_gtf, grader_tech_failed_first=1)
            gtf_res = verify_frozen_pretest_ckpt(pt_gtf, expected_sha256=gtf_sha, require_expected_sha256=True)
            self.assertFalse(gtf_res["ok"])

            # 6) Negative: k_samples=15 MUST fail!
            pt_k15 = root / "pretest" / "k15.jsonl"
            k15_sha = _write_synthetic_pretest_ckpt(pt_k15, k_samples_first=15)
            k15_res = verify_frozen_pretest_ckpt(pt_k15, expected_sha256=k15_sha, require_expected_sha256=True)
            self.assertFalse(k15_res["ok"])

            # 7) CLI without --expected-pretest-sha256 & without --stage0-collect-evidence -> rc=2
            buf = io.StringIO()
            with patch("sys.stdout", buf), patch("sys.stderr", io.StringIO()):
                rc = weight_locks_main(
                    ["--base", str(root), "--pretest-ckpt", str(pt), "--allow-missing-qwen38", "--out-json", str(root / "r.json")]
                )
            self.assertEqual(rc, 2)
            self.assertIn("status: T076_PRECHECK_FAILED", buf.getvalue())

    def test_06_empty_reply_and_wrong_service_routing(self) -> None:
        self.assertTrue(
            verify_served_model_identity("http://127.0.0.1:9999/v1", "tutor-qwen38-27b", models_response_override={"data": [{"id": "tutor-qwen38-27b"}]})["ok"]
        )
        with self.assertRaises(RuntimeError):
            verify_served_model_identity("http://127.0.0.1:9999/v1", "tutor-qwen38-27b", models_response_override={"data": [{"id": "tutor-qwen36-27b"}]})

    def test_07_two_group_7x3_e2e_parity_closure_and_idempotent_resume(self) -> None:
        probs = _make_synthetic_dev_problems(3)
        wlocks = _make_synthetic_weight_locks()
        toks = {
            "qwen38_27b": _RoundTripTokenizer("qwen38"),
            "eduardo_27b": _RoundTripTokenizer("eduardo"),
            "qwen36_27b": _RoundTripTokenizer("qwen36"),
        }
        probes = {mk: probe_template_serialization(t, model_key=mk) for mk, t in toks.items()}

        async def _run_e2e() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / "stage1_smoke"
                tcs = {mk: [_MockTutorClient(_STANDARD_TUTOR_CYCLE, repeat_cycle=True)] for mk in toks}
                scs = [_MockStudentClient("The answer is \\boxed{42}.")]
                gr = _MockHybridGrader(trigger_llm_on_wrong=True)

                r1 = await execute_group_run(
                    mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=4, student_concurrency=4, bootstrap_draws=200,
                )
                r2 = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=4, student_concurrency=4, bootstrap_draws=200,
                )
                self.assertEqual((r1["rc"], r2["rc"]), (0, 0))
                self.assertTrue(r1["report"]["comparable_results_valid"])
                self.assertTrue(r2["report"]["comparable_results_valid"])
                self.assertEqual(r1["report"]["reconciliation"]["observed_posttest_attempts"], 12 * 3 * 16)
                self.assertEqual(r2["report"]["reconciliation"]["observed_posttest_attempts"], 9 * 3 * 16)

                # Parity check vs T-070 evaluate_dialogue_posttest_mode
                g1_jsonl = run_dir / "transcripts" / "t076_smoke_qwen38_eduardo_group_slots.jsonl"
                rec0 = json.loads(g1_jsonl.read_text(encoding="utf-8").splitlines()[0])
                p0 = [p for p in probs if p["source_id"] == rec0["problem_id"]][0]
                ref = await evaluate_dialogue_posttest_mode(
                    prob=p0, dialogue_messages=rec0["messages"], mode="standard", dialogue_idx=0,
                    student_clients=scs, student_model="student-8b", grader=_MockHybridGrader(trigger_llm_on_wrong=True),
                )
                self.assertAlmostEqual(rec0["tiered_gw"], ref["wnorm_g_over_w"], places=9)
                self.assertAlmostEqual(rec0["eduardo_g"], ref["author_transfer_g"], places=9)

                # Idempotent resume
                r1_again = await execute_group_run(
                    mode="smoke", group="qwen38_eduardo_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=4, student_concurrency=4, bootstrap_draws=200,
                )
                self.assertEqual(r1_again["report"]["newly_computed_slots"], 0)
                self.assertEqual(r1_again["report"]["reused_cached_slots"], 12)

        asyncio.run(_run_e2e())

    def test_08_sub_1pct_terminal_grader_failure_blocked_and_partial_resume_keeps_history(self) -> None:
        """Exact reproduction of Review #1: <1% terminal grader failure MUST NOT be scored as wrong or closed_ok."""
        probs = _make_synthetic_dev_problems(6)  # 6 probs x ~55 calls/arm = ~330 calls/arm -> 3 fails = ~0.91% < 1%
        wlocks = _make_synthetic_weight_locks()
        toks = {"qwen36_27b": _RoundTripTokenizer("qwen36")}
        probes = {"qwen36_27b": probe_template_serialization(toks["qwen36_27b"], model_key="qwen36_27b")}

        class _SingleSampleFailGrader:
            """Fails ONLY sample 0 (all 3 attempts) of problem 5's author posttest for each arm (rate < 1%)."""
            def __init__(self, fail_active: bool = True) -> None:
                self.fail_active = fail_active
                self._counts: dict[str, int] = {}

            async def grade(self, problem: str, gold: str, pred: str) -> dict[str, object]:
                if self.fail_active and "Author transfer 47" in problem:
                    c = self._counts.get(problem, 0)
                    self._counts[problem] = c + 1
                    # Each arm runs 16 initial + 2 retries = 18 calls; fail sample 0 on attempt 0, 1, 2
                    pos_in_arm = c % 18
                    if pos_in_arm in (0, 16, 17):
                        return {"correct": False, "used_llm": True, "tech_failed": True, "source": "qwen4_fail"}
                return {"correct": True, "used_llm": False, "tech_failed": False, "source": "rule"}

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / "sub_1pct_test"
                tc = _MockTutorClient(_STANDARD_TUTOR_CYCLE, repeat_cycle=True)
                sc = _MockStudentClient("The answer is \\boxed{42}.")

                # Run 1: default retries=2, concurrency=1; terminal failure occurs (<1% fail rate!)
                r_fail = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [tc]}, student_clients=[sc],
                    student_model_name="student-8b", grader=_SingleSampleFailGrader(fail_active=True),
                    concurrency=1, student_concurrency=1, max_retries_per_slot=2, bootstrap_draws=100,
                )
                # MUST NOT close or produce comparable results!
                self.assertEqual(r_fail["rc"], 2)
                self.assertFalse(r_fail["report"]["reconciliation"]["closed_ok"])
                self.assertFalse(r_fail["report"]["comparable_results_valid"])
                self.assertGreater(r_fail["report"]["reconciliation"]["terminal_tech_failed_samples_count"], 0)
                self.assertGreater(r_fail["report"]["reconciliation"]["terminal_failed_slots_count"], 0)

                # Verify failed slot has eduardo_g=None (NOT 15/16 wrong!)
                jsonl_p = run_dir / "transcripts" / "t076_smoke_qwen36_group_slots.jsonl"
                recs = [json.loads(l) for l in jsonl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
                failed_recs = [r for r in recs if not r["final_valid"]]
                self.assertGreater(len(failed_recs), 0)
                for fr in failed_recs:
                    self.assertIsNone(fr["eduardo_g"])
                    self.assertIsNone(fr["eduardo_post_acc"])

                tutor_calls_before_resume = len(tc.prompts_seen)
                prior_total_failures = sum(v["failures"] for v in r_fail["report"]["live_arm_monitor"].values())
                self.assertGreater(prior_total_failures, 0)

                # Run 2: recover grader -> resume keeps original dialogue (0 new tutor calls!), fills ONLY missing samples
                r_recov = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [tc]}, student_clients=[sc],
                    student_model_name="student-8b", grader=_SingleSampleFailGrader(fail_active=False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r_recov["rc"], 0)
                self.assertTrue(r_recov["report"]["reconciliation"]["closed_ok"])
                self.assertTrue(r_recov["report"]["comparable_results_valid"])
                self.assertEqual(len(tc.prompts_seen), tutor_calls_before_resume, "Resume must NOT re-run valid dialogues!")
                self.assertEqual(r_recov["report"]["partial_resumed_slots"], len(failed_recs))
                # Historical failure count MUST NOT reset to zero!
                recov_total_failures = sum(v["failures"] for v in r_recov["report"]["live_arm_monitor"].values())
                self.assertEqual(recov_total_failures, prior_total_failures)

                # Run 3: restart after recovery -> 0 recompute AND failure history STILL preserved!
                r_restart = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [tc]}, student_clients=[sc],
                    student_model_name="student-8b", grader=_SingleSampleFailGrader(fail_active=False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r_restart["rc"], 0)
                self.assertEqual(r_restart["report"]["newly_computed_slots"], 0)
                self.assertEqual(r_restart["report"]["reused_cached_slots"], 18)
                restart_total_failures = sum(v["failures"] for v in r_restart["report"]["live_arm_monitor"].values())
                self.assertEqual(restart_total_failures, prior_total_failures)

        asyncio.run(_run())

    def test_09_transient_retry_zero_recompute_and_tamper_correct_or_score_rejected(self) -> None:
        """Exact reproduction of Review #2: transient retry succeeds -> 0 recompute; tamper correct or tiered_gw -> rejected."""
        probs = _make_synthetic_dev_problems(3)
        wlocks = _make_synthetic_weight_locks()
        toks = {"qwen36_27b": _RoundTripTokenizer("qwen36")}
        probes = {"qwen36_27b": probe_template_serialization(toks["qwen36_27b"], model_key="qwen36_27b")}

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / "tamper_test"
                tc = _MockTutorClient(_STANDARD_TUTOR_CYCLE, repeat_cycle=True)
                sc = _MockStudentClient("The answer is \\boxed{42}.")
                # Fail ONLY 1st call on problem 2 author posttest -> retry succeeds immediately
                gr = _MockHybridGrader(trigger_llm_on_wrong=False, fail_problem_substr="Author transfer 44", fail_first_n_on_substr=1)

                r1 = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [tc]}, student_clients=[sc],
                    student_model_name="student-8b", grader=gr,
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r1["rc"], 0)
                f1 = sum(v["failures"] for v in r1["report"]["live_arm_monitor"].values())
                self.assertEqual(f1, 1)

                # Restart immediately -> MUST be 0 recompute and keep failure count == 1!
                r2 = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [tc]}, student_clients=[sc],
                    student_model_name="student-8b", grader=_MockHybridGrader(trigger_llm_on_wrong=False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r2["report"]["newly_computed_slots"], 0)
                self.assertEqual(r2["report"]["reused_cached_slots"], 9)
                self.assertEqual(sum(v["failures"] for v in r2["report"]["live_arm_monitor"].values()), 1)

                # Negative A: tamper 1 `tiered_gw` -> 0.123456789 MUST be rejected & recomputed!
                jsonl_p = run_dir / "transcripts" / "t076_smoke_qwen36_group_slots.jsonl"
                lines = jsonl_p.read_text(encoding="utf-8").splitlines()
                rec0 = json.loads(lines[0])
                orig_gw = rec0["tiered_gw"]
                rec0["tiered_gw"] = 0.123456789
                lines[0] = json.dumps(rec0)
                jsonl_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

                r_gw = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [tc]}, student_clients=[sc],
                    student_model_name="student-8b", grader=_MockHybridGrader(trigger_llm_on_wrong=False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r_gw["report"]["rejected_cached_lines"], 1)
                self.assertEqual(r_gw["report"]["newly_computed_slots"], 1)
                new_rec0 = json.loads(jsonl_p.read_text(encoding="utf-8").splitlines()[0])
                self.assertAlmostEqual(new_rec0["tiered_gw"], orig_gw, places=9)

                # Negative B: flip 1 `correct` boolean in `posttest_samples` MUST be rejected & recomputed!
                lines = jsonl_p.read_text(encoding="utf-8").splitlines()
                rec1 = json.loads(lines[1])
                first_hk = sorted(rec1["posttest_samples"].keys())[0]
                rec1["posttest_samples"][first_hk][0]["correct"] = not rec1["posttest_samples"][first_hk][0]["correct"]
                lines[1] = json.dumps(rec1)
                jsonl_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

                r_bit = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [tc]}, student_clients=[sc],
                    student_model_name="student-8b", grader=_MockHybridGrader(trigger_llm_on_wrong=False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r_bit["report"]["rejected_cached_lines"], 1)
                self.assertEqual(r_bit["report"]["newly_computed_slots"], 1)

        asyncio.run(_run())

    def test_10_live_exceed_1pct_halts_mid_run_with_default_retries_and_concurrency(self) -> None:
        probs = _make_synthetic_dev_problems(3)
        wlocks = _make_synthetic_weight_locks()
        toks = {"qwen36_27b": _RoundTripTokenizer("qwen36")}
        probes = {"qwen36_27b": probe_template_serialization(toks["qwen36_27b"], model_key="qwen36_27b")}

        async def _run_abort() -> None:
            with tempfile.TemporaryDirectory() as td:
                gr = _MockHybridGrader(fail_all_llm=True)
                res = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=Path(td) / "abort_live",
                    problems=probs, rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks,
                    template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [_MockTutorClient(_STANDARD_TUTOR_CYCLE, repeat_cycle=True)]},
                    student_clients=[_MockStudentClient()], student_model_name="student-8b",
                    grader=gr, concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(res["rc"], 2)
                self.assertEqual(res["status"], "T076_HARD_STOP_TECH_FAIL_RATE_EXCEEDED")
                self.assertIsNotNone(res["report"]["abort_reason"])
                self.assertGreater(res["report"]["skipped_due_to_abort"], 0)
                self.assertFalse(res["report"]["comparable_results_valid"])
                # Must stop early rather than running all 9 x 48 x 3 = 1,296 grader calls!
                self.assertLess(gr.calls, 100)

        asyncio.run(_run_abort())

    def test_11_reconciliation_negative_missing_block_missing_one_dup_key(self) -> None:
        pids = ["p1", "p2"]
        arms = ("C1", "C3")
        hw = {"p1": ["sb::v1", "auth::a1"], "p2": ["sb::v1", "auth::a1"]}

        def _mk(pid: str, arm: str, ridx: int, *, include_pt: bool = True, k: int = 16) -> dict:
            d = {"problem_id": pid, "arm_id": arm, "rollout_idx": ridx, "calls": 100, "failures": 0, "final_valid": True}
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

    def test_12_paired_bootstrap_did_schedule_and_dry_run(self) -> None:
        offsets = {"C1": 0.20, "C2": 0.25, "C3": 0.30, "A4": 0.26, "A1": 0.18, "A3": 0.21, "A6": 0.24}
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
                        "ever_solved": True, "tutor_turns": 4, "blanked_turns": 0, "finish_reason": "end_of_conversation",
                        "calls": 10, "failures": 0,
                    }
                )
        rep = compute_t076_full_report(
            recs, expected_problem_ids=pids, expected_arms=T076_ALL_ARMS, rollouts_per_problem=1, bootstrap_draws=1000, seed=42
        )
        self.assertTrue(rep["comparable_results_valid"])
        comps = {c["label"]: c for c in rep["paired_bootstrap_tiered_gw"]["comparisons"]}
        self.assertAlmostEqual(comps["C3 - C1"]["point_pp"], 10.0, places=3)
        self.assertAlmostEqual(rep["paired_bootstrap_tiered_gw"]["did"]["point_pp"], 4.0, places=3)

        sched = build_interleaved_schedule([f"d{i}" for i in range(4)], T076_GROUP1_ARMS, 1)
        self.assertEqual(set(sched[i * 4]["arm_id"] for i in range(4)), set(T076_GROUP1_ARMS))

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = runner_main(["--mode", "dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("status: T076_STAGE0_DRYRUN_OK", buf.getvalue())


    def test_13_dialogue_grader_tech_fail_live_abort_restart_parity_and_missing_solve(self) -> None:
        """Inbox #4 #1/#3: dialogue grader GradeResult(llm_called=True, technical_failure=True)
        hits LiveArmMonitor in real time, halts >1% on first run with rc=2, exact restart matches
        calls/failures/rc, and failed dialogue grader turns record ever_solved=None (not False).
        """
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
        wlocks = _make_synthetic_weight_locks()
        toks = {"qwen36_27b": _RoundTripTokenizer("qwen36")}
        probes = {"qwen36_27b": probe_template_serialization(toks["qwen36_27b"], model_key="qwen36_27b")}

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / "dlg_grader_abort"
                tcs = {"qwen36_27b": [_MockTutorClient(_STANDARD_TUTOR_CYCLE, repeat_cycle=True)]}
                scs = [_MockStudentClient("The answer is \\boxed{42}.")]
                gr = _DialogueOnlyFailGrader()

                # Run 1: Group 2, 3 probs, concurrency=12, default retries=2
                r1 = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=12, student_concurrency=12, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r1["rc"], 2)
                self.assertEqual(r1["status"], "T076_HARD_STOP_TECH_FAIL_RATE_EXCEEDED")
                self.assertFalse(r1["report"]["comparable_results_valid"])
                c1 = sum(v["calls"] for v in r1["report"]["live_arm_monitor"].values())
                f1 = sum(v["failures"] for v in r1["report"]["live_arm_monitor"].values())
                self.assertGreater(f1, 0)

                # Run 2: exact restart on same dir -> MUST produce identical calls, failures, status, rc=2
                r2 = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=12, student_concurrency=12, max_retries_per_slot=2, bootstrap_draws=100,
                )
                c2 = sum(v["calls"] for v in r2["report"]["live_arm_monitor"].values())
                f2 = sum(v["failures"] for v in r2["report"]["live_arm_monitor"].values())
                self.assertEqual(r2["rc"], r1["rc"])
                self.assertEqual(r2["status"], r1["status"])
                self.assertEqual((c2, f2), (c1, f1))

            # Single dialogue grader failure (no abort) -> ever_solved=None, solved_turn=None, excluded from solve den
            specs = build_all_t076_arm_specs()
            res_single = await run_t076_dialogue_with_telemetry(
                spec=specs["A1"], problem_id="p_miss_solve", rollout_idx=0,
                problem="Solve x = 42.", gold_answer="42",
                tutor_client=_MockTutorClient(list(_STANDARD_TUTOR_CYCLE)),
                tutor_model="tutor-qwen36-27b",
                student_client=_MockStudentClient("maybe 41"), student_model="student-8b",
                grader=_DialogueOnlyFailGrader(), tokenizer=_RoundTripTokenizer("qwen36"),
                weight_sha256="w", template_sha256="t",
            )
            self.assertIsNone(res_single["ever_solved"])
            self.assertIsNone(res_single["solved_turn"])
            self.assertTrue(res_single["dialogue_grader_tech_failed"])

            rep = compute_t076_full_report(
                [res_single, {"problem_id": "p2", "arm_id": "A1", "rollout_idx": 0, "final_valid": True, "ever_solved": True, "calls": 10, "failures": 0}],
                expected_problem_ids=["p_miss_solve", "p2"], expected_arms=("A1",), rollouts_per_problem=1, bootstrap_draws=100,
            )
            proc = rep["per_arm"]["A1"]["process"]
            self.assertEqual(proc["example_solve_den"], 1)
            self.assertEqual(proc["example_solve_missing_count"], 1)
            self.assertEqual(proc["example_solve_rate"], 1.0)

        asyncio.run(_run())

    def test_14_incomplete_cache_flipped_sample_rejected_end_to_end(self) -> None:
        """Inbox #4 #2/#3: flipping 1 valid sample inside an incomplete (final_valid=False) record
        MUST be rejected by load_cached_slots_state and NOT enter partial_resumable.
        """
        probs = _make_synthetic_dev_problems(6)
        wlocks = _make_synthetic_weight_locks()
        toks = {"qwen36_27b": _RoundTripTokenizer("qwen36")}
        probes = {"qwen36_27b": probe_template_serialization(toks["qwen36_27b"], model_key="qwen36_27b")}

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
                run_dir = Path(td) / "incomplete_tamper"
                tc = _MockTutorClient(_STANDARD_TUTOR_CYCLE, repeat_cycle=True)
                sc = _MockStudentClient("The answer is \\boxed{42}.")

                # Run 1: produces 18 rows with 3 incomplete (final_valid=False) rows on prob 5
                r1 = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [tc]}, student_clients=[sc],
                    student_model_name="student-8b", grader=_Sub1PctFailGrader(True),
                    concurrency=1, student_concurrency=1, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r1["rc"], 2)

                # Flip 1 already-correct author sample (sample_idx=1) in ONE incomplete row
                jsonl_p = run_dir / "transcripts" / "t076_smoke_qwen36_group_slots.jsonl"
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

                # Run 2: tampered incomplete row MUST be rejected (NOT partial_resumed); only the other 2 partial-resume
                r2 = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [tc]}, student_clients=[sc],
                    student_model_name="student-8b", grader=_Sub1PctFailGrader(False),
                    concurrency=4, student_concurrency=4, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r2["rc"], 0)
                self.assertEqual(r2["report"]["rejected_cached_lines"], 1)
                self.assertEqual(r2["report"]["partial_resumed_slots"], 2)
                # Verify recomputed slot restored 100% author accuracy (1.0, NOT 15/16 = 0.9375)
                final_recs = [json.loads(l) for l in jsonl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
                target = [r for r in final_recs if (r["problem_id"], r["arm_id"]) == flipped_pid][0]
                self.assertAlmostEqual(target["eduardo_post_acc"], 1.0, places=9)

        asyncio.run(_run())

    def test_15_duplicate_valid_row_appended_blocks_and_preserves_cache_file(self) -> None:
        """Inbox #4 #2/#3: appending a duplicate valid row to a 9-row cache MUST return rc=2,
        report duplicate_slots_count=1, block comparisons, and NEVER overwrite the raw cache file.
        """
        probs = _make_synthetic_dev_problems(3)
        wlocks = _make_synthetic_weight_locks()
        toks = {"qwen36_27b": _RoundTripTokenizer("qwen36")}
        probes = {"qwen36_27b": probe_template_serialization(toks["qwen36_27b"], model_key="qwen36_27b")}

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / "dup_valid_test"
                tc = _MockTutorClient(_STANDARD_TUTOR_CYCLE, repeat_cycle=True)
                sc = _MockStudentClient("The answer is \\boxed{42}.")
                gr = _MockHybridGrader(trigger_llm_on_wrong=False)

                r1 = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [tc]}, student_clients=[sc],
                    student_model_name="student-8b", grader=gr,
                    concurrency=4, student_concurrency=4, bootstrap_draws=100,
                )
                self.assertEqual(r1["rc"], 0)

                jsonl_p = run_dir / "transcripts" / "t076_smoke_qwen36_group_slots.jsonl"
                orig_lines = jsonl_p.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(orig_lines), 9)
                # Append a duplicate of row 0 -> 10 lines total
                raw_with_dup = "\n".join(orig_lines + [orig_lines[0]]) + "\n"
                jsonl_p.write_text(raw_with_dup, encoding="utf-8")

                r_dup = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [tc]}, student_clients=[sc],
                    student_model_name="student-8b", grader=gr,
                    concurrency=4, student_concurrency=4, bootstrap_draws=100,
                )
                self.assertEqual(r_dup["rc"], 2)
                self.assertEqual(r_dup["status"], "T076_HARD_STOP_DUPLICATE_CACHE_SLOTS")
                self.assertEqual(r_dup["report"]["reconciliation"]["duplicate_slots_count"], 1)
                self.assertFalse(r_dup["report"]["reconciliation"]["closed_ok"])
                self.assertFalse(r_dup["report"]["comparable_results_valid"])
                # Raw 10-line cache file MUST remain completely untouched as forensic evidence!
                self.assertEqual(jsonl_p.read_text(encoding="utf-8"), raw_with_dup)

        asyncio.run(_run())

    def test_16_teacher_empty_reply_counted_for_a1_a6_and_restart_parity(self) -> None:
        """Inbox #5: teacher returning empty string on turn 1 MUST count failures=1 in both
        persisted record and LiveArmMonitor (matching T-070 for both A1 & A6), halt >1% on
        first run, and produce identical calls/failures/rc on exact restart.
        """
        from training.t070_csbsp_supplement.live_rollout import rollout_t070_dialogue
        from training.t076_cross_backbone.rollout_and_cache import LiveArmMonitor

        specs = build_all_t076_arm_specs()
        probs = _make_synthetic_dev_problems(1)
        wlocks = _make_synthetic_weight_locks()
        toks = {"qwen36_27b": _RoundTripTokenizer("qwen36")}
        probes = {"qwen36_27b": probe_template_serialization(toks["qwen36_27b"], model_key="qwen36_27b")}

        async def _run() -> None:
            # 1) Direct parity vs frozen T-070 for BOTH A1 (author loop) and A6 (memory loop)
            for aid in ("A1", "A6"):
                spec = specs[aid]
                t070_res = await rollout_t070_dialogue(
                    spec=spec, problem="Solve x = 42.", gold_answer="42",
                    tutor_client=_MockTutorClient([("", "stop")]), tutor_model="tutor-qwen36-27b",
                    student_client=_MockStudentClient(), student_model="student-8b",
                    grader=_MockHybridGrader(), tokenizer=_RoundTripTokenizer("qwen36"),
                )
                mon = LiveArmMonitor([aid])
                t076_res = await run_t076_dialogue_with_telemetry(
                    spec=spec, problem_id="p_empty_1", rollout_idx=0,
                    problem="Solve x = 42.", gold_answer="42",
                    tutor_client=_MockTutorClient([("", "stop")]), tutor_model="tutor-qwen36-27b",
                    student_client=_MockStudentClient(), student_model="student-8b",
                    grader=_MockHybridGrader(), tokenizer=_RoundTripTokenizer("qwen36"),
                    weight_sha256="w", template_sha256="t", monitor=mon,
                )
                self.assertEqual(t070_res["finish_reason"], "teacher_empty")
                self.assertEqual(t076_res["finish_reason"], "teacher_empty")
                self.assertTrue(t076_res["dialogue_tech_failed"])
                self.assertEqual(t076_res["failures"], int(t070_res["failures"]))
                self.assertEqual(t076_res["failures"], 1)
                self.assertEqual(mon.snapshot()[aid]["failures"], 1)
                self.assertEqual(mon.snapshot()[aid]["calls"], 1)
                self.assertTrue(mon.abort_event.is_set())

            # 2) Full execute_group_run E2E: first run halts >1% (rc=2); exact restart matches counts & rc
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / "teacher_empty_e2e"
                tcs = {"qwen36_27b": [_MockTutorClient([("", "stop")], repeat_cycle=True)]}
                scs = [_MockStudentClient()]
                gr = _MockHybridGrader()

                r1 = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=1, student_concurrency=1, max_retries_per_slot=2, bootstrap_draws=100,
                )
                self.assertEqual(r1["rc"], 2)
                self.assertEqual(r1["status"], "T076_HARD_STOP_TECH_FAIL_RATE_EXCEEDED")
                self.assertFalse(r1["report"]["comparable_results_valid"])
                c1 = sum(v["calls"] for v in r1["report"]["live_arm_monitor"].values())
                f1 = sum(v["failures"] for v in r1["report"]["live_arm_monitor"].values())
                self.assertEqual((c1, f1), (1, 1))

                r2 = await execute_group_run(
                    mode="smoke", group="qwen36_group", run_dir=run_dir, problems=probs,
                    rollouts_per_prob=1, tokenizers=toks, weight_locks=wlocks, template_probes=probes,
                    tutor_clients_by_model=tcs, student_clients=scs, student_model_name="student-8b",
                    grader=gr, concurrency=1, student_concurrency=1, max_retries_per_slot=2, bootstrap_draws=100,
                )
                c2 = sum(v["calls"] for v in r2["report"]["live_arm_monitor"].values())
                f2 = sum(v["failures"] for v in r2["report"]["live_arm_monitor"].values())
                self.assertEqual(r2["rc"], r1["rc"])
                self.assertEqual(r2["status"], r1["status"])
                self.assertEqual((c2, f2), (c1, f1))

        asyncio.run(_run())

    def test_17_raw_visible_private_tag_stripped_not_hard_stop(self) -> None:
        """Stage 1 fix: model emitting [Spine] after </think> in visible_raw is stripped by T-051/T-070
        into clean visible_clean (student view), so isolated_ok remains True and raw_visible_leak_count
        is recorded as telemetry; only surviving visible_clean leaks trigger isolated_ok=False."""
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

        from unittest import mock
        with mock.patch(
            "training.t076_cross_backbone.rollout_and_cache.split_teacher_thinking_and_visible",
            return_value={"thinking": "", "visible_clean": "[Spine] leaked to student"},
        ):
            iso_bad = check_student_view_isolation(msgs, arm_id="C3", assume_thinking=True)
            self.assertFalse(iso_bad["isolated_ok"])
            self.assertEqual(iso_bad["leak_count"], 1)
            self.assertEqual(iso_bad["leaks"][0]["channel"], "visible_clean")


if __name__ == "__main__":
    unittest.main()
