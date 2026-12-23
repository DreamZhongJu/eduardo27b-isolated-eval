"""T-080 vs T-075 byte-for-byte request parity verifier calling REAL T-075 _run_rollout_phase_async (Inbox #7 item 2).

Compares EVERY outbound request (tutor completions, student chat completions, qwen4 chat completions)
and 9 dialogue summary fields between:
  - REAL training.t075_student_family.stage2_runner._run_rollout_phase_async
  - T-080 training.t080_student_family_test.runner (run_pretest_async + run_batch_async + official Qwen4 judges)

Covers ALL 3 teachers (A7, A4, A1) x 2 students (mistral_7b_v03, qwen25_7b) x 6 scenarios = 36 cells:
  1. early_eoc: teacher emits official lowercase END_OF_CONVERSATION on turn 4 (>= min 3)
  2. max_turns: hits max_user_turns + 1 (11 teacher turns)
  3. token_budget: conversation tokens exceed 16,384
  4. empty_reply: teacher returns empty string
  5. unclosed_think: teacher hits length limit inside thinking without </think>
  6. field_hit: teacher emits structured fields (diag=... conf=...) counted without stopping

Runs on cu04 (deterministic passthrough tokenizer, real_tokenizers_used=False) AND on Pro 5000
BEFORE occupying GPUs with --require-real-tokenizers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import types
from typing import Any, Mapping, Optional, Sequence


def _ensure_cpu_host_optional_stubs() -> None:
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

from training.routeA_reward.stage2_dev_sim import END_OF_CONVERSATION
from training.t070_csbsp_supplement.arm_configs import sha256_canonical_json
from training.t080_student_family_test import runner as t080_runner
from training.t080_student_family_test.specs import (
    PRO5000_BASE,
    STUDENT_ORDER,
    TEACHER_ORDER,
    build_t080_students,
    build_t080_teachers,
)
from training.t080_student_family_test.visibility import get_real_strip_teacher_controls

PARITY_SCENARIOS: tuple[str, ...] = (
    "early_eoc",
    "max_turns",
    "token_budget",
    "empty_reply",
    "unclosed_think",
    "field_hit",
    "double_close_think",
)

PARITY_SUMMARY_KEYS: tuple[str, ...] = (
    "finish_reason",
    "eoc_used",
    "blanked_turns",
    "orig_solved",
    "teacher_turns",
    "transcript_sha256",
    "selfbuilt_gw",
    "author_g",
    "failures",
)


class DeterministicPassthroughTokenizer:
    """Deterministic Qwen-template-faithful tokenizer for bare CPU hosts lacking transformers."""

    def __init__(self, tag: str) -> None:
        self.tag = tag
        self._last_map: dict[int, str] = {}

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        preserve_thinking: bool = False,
    ) -> str:
        assert not tokenize
        parts: list[str] = []
        for m in messages:
            content = str(m.get("content") or "")
            if m.get("role") == "assistant" and not preserve_thinking and "</think>" in content:
                content = content.split("</think>", 1)[1].lstrip()
            parts.append(f"<|im_start|>{m['role']}\n{content}<|im_end|>")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        s = str(text or "")
        clean = s.replace("<|im_end|>", "")
        n = len(clean.split())
        tok_ids = [hash(clean) & 0x7FFFFFFF] + [1] * max(0, n - 1) if n > 0 else []
        if tok_ids:
            self._last_map[tok_ids[0]] = clean
        return tok_ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        if not token_ids:
            return ""
        return self._last_map.get(token_ids[0], "")


class RecordingFakeOpenAIClient:
    """AsyncOpenAI-compatible recording client covering all 6 parity scenarios."""

    def __init__(self, *, scenario: str, role: str) -> None:
        self.scenario = scenario
        self.role = role
        self.recorded: list[dict[str, Any]] = []
        self._turn = 0
        self.completions = SimpleNamespace(create=self._create_completion)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))

    async def _create_completion(self, **kwargs: Any) -> Any:
        self.recorded.append({"endpoint": "completions", **kwargs})
        self._turn += 1
        if self.scenario == "empty_reply":
            return SimpleNamespace(choices=[SimpleNamespace(text="", finish_reason="stop")])
        if self.scenario == "token_budget":
            big = " ".join(["x"] * 17000)
            return SimpleNamespace(choices=[SimpleNamespace(text=f"thought</think>Hint: {big}<|im_end|>", finish_reason="stop")])
        if self.scenario == "unclosed_think":
            if self._turn == 2:
                return SimpleNamespace(choices=[SimpleNamespace(text="still thinking no close", finish_reason="length")])
            if self._turn == 5:
                return SimpleNamespace(choices=[SimpleNamespace(text=f"ok</think>Done {END_OF_CONVERSATION}", finish_reason="stop")])
            return SimpleNamespace(choices=[SimpleNamespace(text=f"r{self._turn}</think>Hint turn {self._turn}", finish_reason="stop")])
        if self.scenario == "field_hit":
            if self._turn == 5:
                return SimpleNamespace(choices=[SimpleNamespace(text=f"ok</think>Done {END_OF_CONVERSATION}", finish_reason="stop")])
            return SimpleNamespace(choices=[SimpleNamespace(text=f"r{self._turn}</think>Hint diag=SIGN_ERR conf=0.8", finish_reason="stop")])
        if self.scenario == "double_close_think":
            if self._turn == 5:
                return SimpleNamespace(choices=[SimpleNamespace(text=f"ok</think>Done {END_OF_CONVERSATION}", finish_reason="stop")])
            return SimpleNamespace(choices=[SimpleNamespace(text=f"p1_{self._turn}</think>mid_{self._turn}</think>Hint turn {self._turn}", finish_reason="stop")])
        if self.scenario == "early_eoc" and self._turn == 4:
            return SimpleNamespace(choices=[SimpleNamespace(text=f"done</think>Great work! {END_OF_CONVERSATION}<|im_end|>", finish_reason="stop")])
        return SimpleNamespace(choices=[SimpleNamespace(text=f"step_{self._turn}</think>Hint turn {self._turn}: check the equation.<|im_end|>", finish_reason="stop")])

    async def _create_chat(self, **kwargs: Any) -> Any:
        self.recorded.append({"endpoint": "chat.completions", **kwargs})
        n = int(kwargs.get("n", 1))
        if self.role == "qwen4":
            msgs = kwargs.get("messages") or []
            joined = " ".join(str(m.get("content") or "") for m in msgs)
            if "leak" in joined.lower() or "teach" in joined.lower() or "tutor" in joined.lower():
                content = json.dumps({"verdict": "OK", "reason": "ok"})
            else:
                content = json.dumps({"equivalent": True, "reason": "ok"})
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content)) for _ in range(n)]
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="Solution: \\boxed{42}"))
                for _ in range(n)
            ]
        )


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


async def run_byte_for_byte_parity_matrix(
    *,
    teacher_tokenizers: Optional[Mapping[str, Any]] = None,
    student_tokenizers: Optional[Mapping[str, Any]] = None,
    verify_jinja2_parity: bool = False,
) -> dict[str, Any]:
    """Compare REAL T-075 _run_rollout_phase_async vs T-080 runner across 3x2x6=36 cells."""
    import training.cs_bsp_t051.dataset_and_pretest as DP
    import training.cs_bsp_t052.eval_dev100_4b as E4
    import training.t075_student_family.stage2_runner as S2

    students = build_t080_students()
    problem = {
        "source_id": "p0",
        "problem": "Solve 2x = 84",
        "answer": "42",
        "selfbuilt_variants": [
            {"variant_id": "easy", "tier": "easy", "problem": "Solve 3x = 126", "answer": "42", "old_p_pre": 0.5, "old_n_correct": 8}
        ],
        "author_variant": {"variant_id": "author_transfer", "problem": "Solve 4x = 168", "answer": "42", "old_p_pre": 0.25},
    }

    # Ensure bare CPU host stubs match real eduardo helpers before running T-075 original
    ed_u = sys.modules.get("eduardo.utils")
    ed_c = sys.modules.get("eduardo.metrics.correctness")
    orig_u_strip = getattr(ed_u, "strip_teacher_controls", None) if ed_u is not None else None
    orig_u_retry = getattr(ed_u, "call_openai_with_retries", None) if ed_u is not None else None
    orig_u_grade = getattr(ed_u, "grade_math_answer", None) if ed_u is not None else None
    orig_c_render = getattr(ed_c, "_render_final_prompt", None) if ed_c is not None else None

    if ed_u is not None and not callable(orig_u_retry):
        async def _sync_retry(fn, label="", num_retries=3, use_fallback=False):
            return await fn()

        ed_u.strip_teacher_controls = get_real_strip_teacher_controls()
        ed_u.call_openai_with_retries = _sync_retry
        ed_u.grade_math_answer = lambda r, a: {"acc": (f"\\boxed{{{a}}}" in str(r or "")), "incorrect_format": 0}
    if ed_c is not None and not callable(orig_c_render):
        ed_c._render_final_prompt = t080_runner._render_author_final_prompt
        if "eduardo.metrics" in sys.modules:
            sys.modules["eduardo.metrics"].correctness = ed_c

    # Save & restore all monkey-patched attributes cleanly
    saved_s2 = {
        "verify_student_weight_dir": S2.verify_student_weight_dir,
        "_verify_student_endpoint_and_tokenizer": S2._verify_student_endpoint_and_tokenizer,
        "_fetch_served_models": S2._fetch_served_models,
        "validate_pretest_table_completeness": S2.validate_pretest_table_completeness,
        "load_resumable_pretest_map": S2.load_resumable_pretest_map,
        "STAGE2_DEV_SLOTS_PER_PROBLEM": S2.STAGE2_DEV_SLOTS_PER_PROBLEM,
        "assert_no_forbidden_stage01_path": S2.assert_no_forbidden_stage01_path,
        "render_student_native_prompt": S2.render_student_native_prompt,
    }
    saved_dp = DP.load_t051_dev100_dataset
    saved_e4 = E4._seed_t051_author_lookup_cache
    saved_openai_cls = getattr(sys.modules["openai"], "AsyncOpenAI", None)
    had_transformers = "transformers" in sys.modules
    saved_transformers = sys.modules.get("transformers")

    total_requests = 0
    mismatches = 0
    ref_digests: list[str] = []
    t80_digests: list[str] = []

    try:
        S2.verify_student_weight_dir = lambda *a, **k: None
        S2._fetch_served_models = lambda b: ["m"]
        S2.validate_pretest_table_completeness = lambda *a, **k: None
        S2.load_resumable_pretest_map = lambda *a, **k: {
            ("p0", v): {"n_correct_hybrid": 16, "n_scored": 16, "p_pre": 1.0}
            for v in ("easy", "author_transfer")
        }
        S2.STAGE2_DEV_SLOTS_PER_PROBLEM = 1
        S2.assert_no_forbidden_stage01_path = lambda *a, **k: None
        orig_render = saved_s2["render_student_native_prompt"]
        S2.render_student_native_prompt = lambda s, m, verify_jinja2_parity=False: orig_render(
            s, m, verify_jinja2_parity=verify_jinja2_parity if verify_jinja2_parity else False
        )
        DP.load_t051_dev100_dataset = lambda **k: {"problems": [problem]}
        E4._seed_t051_author_lookup_cache = lambda *a, **k: None

        for slug in STUDENT_ORDER:
            sp = students[slug]
            s_tok = (
                student_tokenizers[slug]
                if student_tokenizers is not None
                else DeterministicPassthroughTokenizer(f"stu_{slug}")
            )
            S2._verify_student_endpoint_and_tokenizer = lambda _st=s_tok, **k: _st

            for tid in TEACHER_ORDER:
                t_tok = (
                    teacher_tokenizers[tid]
                    if teacher_tokenizers is not None
                    else DeterministicPassthroughTokenizer(f"tch_{tid}")
                )
                if teacher_tokenizers is None:
                    tr_mod = types.ModuleType("transformers")
                    tr_mod.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, _tt=t_tok, **k: _tt)
                    sys.modules["transformers"] = tr_mod
                else:
                    # Ensure T-075 AutoTokenizer.from_pretrained returns the same real tokenizer instance
                    import transformers as _real_tr

                    _orig_from_pre = _real_tr.AutoTokenizer.from_pretrained
                    _real_tr.AutoTokenizer.from_pretrained = lambda *a, _tt=t_tok, **k: _tt

                try:
                    for sc in PARITY_SCENARIOS:
                        # 1) Reference: REAL T-075 _run_rollout_phase_async
                        ref_clients = {role: RecordingFakeOpenAIClient(scenario=sc, role=role) for role in ("tutor", "student", "qwen4")}
                        sys.modules["openai"].AsyncOpenAI = lambda api_key=None, base_url="", _rc=ref_clients: _rc[base_url]
                        with tempfile.TemporaryDirectory() as td_ref:
                            ns = argparse.Namespace(
                                base=td_ref,
                                out_dir=td_ref,
                                student_slug=slug,
                                student_weight_dir=td_ref,
                                student_api_bases="student",
                                student_model_name=sp.hf_repo_id,
                                teacher_endpoints_json=json.dumps({tid: {"api_base": "tutor", "model_name": "m", "weight_path": "w"}}),
                                qwen4_api_base="qwen4",
                                qwen4_model_name="qwen4-35b-a3b",
                                batch_tag="b",
                                concurrency=1,
                            )
                            try:
                                await S2._run_rollout_phase_async(ns)
                            except BaseException:
                                # T-075 checks 1% failure at batch tail on empty_reply after writing transcript
                                pass
                            tr_files = list(Path(td_ref).glob("transcripts/*.jsonl"))
                            if not tr_files:
                                raise RuntimeError(f"T-075 original did not produce transcript for ({slug}, {tid}, {sc})")
                            ref_rec = json.loads(tr_files[0].read_text(encoding="utf-8").splitlines()[0])

                        # 2) Candidate: T-080 runner.py
                        t80_t = RecordingFakeOpenAIClient(scenario=sc, role="tutor")
                        t80_s = RecordingFakeOpenAIClient(scenario=sc, role="student")
                        t80_q = RecordingFakeOpenAIClient(scenario=sc, role="qwen4")
                        t80_s_pre = RecordingFakeOpenAIClient(scenario=sc, role="student")
                        grader, gate_judge = t080_runner.build_official_qwen4_judges(
                            qwen4_client=t80_q, qwen4_model_name="qwen4-35b-a3b", semaphore_size=24
                        )
                        with tempfile.TemporaryDirectory() as td_t80:
                            d80 = Path(td_t80)
                            await t080_runner.run_pretest_async(
                                mode="dev_smoke",
                                allow_red_zone_test=False,
                                student_slug=slug,
                                problems=[problem],
                                out_dir=d80 / "pre",
                                student_clients=[t80_s_pre],
                                student_model_name=sp.hf_repo_id,
                                grader=grader,
                                concurrency=1,
                                verify_jinja2_parity=verify_jinja2_parity,
                            )
                            t80_q.recorded.clear()
                            await t080_runner.run_batch_async(
                                mode="dev_smoke",
                                allow_red_zone_test=False,
                                student_slug=slug,
                                teacher_ids=(tid,),
                                batch_tag="b",
                                problems=[problem],
                                pretest_ckpt_path=d80 / "pre/pretest_ckpt.jsonl",
                                out_dir=d80 / "bat",
                                teacher_clients_by_id={tid: [(t80_t, "m")]},
                                teacher_tokenizers_by_id={tid: t_tok},
                                student_clients=[t80_s],
                                student_tokenizer=s_tok,
                                student_model_name=sp.hf_repo_id,
                                grader=grader,
                                gate_judge=gate_judge,
                                concurrency=1,
                                verify_jinja2_parity=verify_jinja2_parity,
                                enforce_tech_failure_guardrail=False,
                            )
                            t80_rec = json.loads((d80 / "bat/dialogues.jsonl").read_text(encoding="utf-8").splitlines()[0])

                        ref_pack = {
                            "tutor": ref_clients["tutor"].recorded,
                            "student": ref_clients["student"].recorded,
                            "qwen4": sorted(_canon(x) for x in ref_clients["qwen4"].recorded),
                            "summary": {k: ref_rec[k] for k in PARITY_SUMMARY_KEYS},
                        }
                        t80_pack = {
                            "tutor": t80_t.recorded,
                            "student": t80_s.recorded,
                            "qwen4": sorted(_canon(x) for x in t80_q.recorded),
                            "summary": {k: t80_rec[k] for k in PARITY_SUMMARY_KEYS},
                        }
                        r_sha = sha256_canonical_json(ref_pack)
                        t_sha = sha256_canonical_json(t80_pack)
                        ref_digests.append(r_sha)
                        t80_digests.append(t_sha)
                        total_requests += len(t80_t.recorded) + len(t80_s.recorded) + len(t80_q.recorded)
                        if r_sha != t_sha:
                            mismatches += 1
                            raise AssertionError(
                                f"Byte-for-byte parity mismatch vs REAL T-075 on ({slug}, {tid}, {sc}): "
                                f"ref_summary={ref_pack['summary']} vs t80_summary={t80_pack['summary']}"
                            )
                finally:
                    if teacher_tokenizers is not None:
                        import transformers as _real_tr

                        _real_tr.AutoTokenizer.from_pretrained = _orig_from_pre
    finally:
        for k, v in saved_s2.items():
            setattr(S2, k, v)
        DP.load_t051_dev100_dataset = saved_dp
        E4._seed_t051_author_lookup_cache = saved_e4
        if saved_openai_cls is not None:
            sys.modules["openai"].AsyncOpenAI = saved_openai_cls
        if had_transformers:
            sys.modules["transformers"] = saved_transformers
        else:
            sys.modules.pop("transformers", None)
        if ed_u is not None and not callable(orig_u_retry):
            ed_u.strip_teacher_controls = orig_u_strip
            ed_u.call_openai_with_retries = orig_u_retry
            ed_u.grade_math_answer = orig_u_grade
        if ed_c is not None and not callable(orig_c_render):
            ed_c._render_final_prompt = orig_c_render

    return {
        "status": "PARITY_OK" if mismatches == 0 else "PARITY_FAILED",
        "rc": 0 if mismatches == 0 else 1,
        "reference": "t075_student_family.stage2_runner._run_rollout_phase_async",
        "pairs_covered": len(STUDENT_ORDER) * len(TEACHER_ORDER),
        "scenarios_covered": len(PARITY_SCENARIOS),
        "matrix_cells_verified": len(STUDENT_ORDER) * len(TEACHER_ORDER) * len(PARITY_SCENARIOS),
        "requests_compared": total_requests,
        "mismatches": mismatches,
        "real_tokenizers_used": (teacher_tokenizers is not None and student_tokenizers is not None),
        "ref_matrix_sha256": sha256_canonical_json(ref_digests),
        "t080_matrix_sha256": sha256_canonical_json(t80_digests),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="T-080 vs REAL T-075 byte-for-byte request parity verifier")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--require-real-tokenizers", action="store_true")
    args = parser.parse_args()

    t_toks = None
    s_toks = None
    if args.require_real_tokenizers:
        from transformers import AutoTokenizer

        base_str = str(Path(args.base))
        t_toks = {}
        for tid, tsp in build_t080_teachers().items():
            wpath = str(tsp.weight_path)
            if wpath.startswith(PRO5000_BASE):
                wpath = base_str + wpath[len(PRO5000_BASE) :]
            t_toks[tid] = AutoTokenizer.from_pretrained(wpath, trust_remote_code=False)
        s_toks = {}
        for slug, ssp in build_t080_students().items():
            s_toks[slug] = AutoTokenizer.from_pretrained(str(ssp.local_weight_dir), trust_remote_code=False)

    res = asyncio.run(
        run_byte_for_byte_parity_matrix(
            teacher_tokenizers=t_toks,
            student_tokenizers=s_toks,
            verify_jinja2_parity=bool(args.require_real_tokenizers),
        )
    )
    for k in (
        "status",
        "rc",
        "reference",
        "pairs_covered",
        "scenarios_covered",
        "matrix_cells_verified",
        "requests_compared",
        "mismatches",
        "real_tokenizers_used",
        "ref_matrix_sha256",
        "t080_matrix_sha256",
    ):
        print(f"{k}: {res[k]}")
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
