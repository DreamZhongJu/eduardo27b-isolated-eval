"""T-080 vs T-075 byte-for-byte request parity verifier (Inbox #6 item 3 pass condition).

Compares EVERY outbound request (teacher completions, student classroom chat, student pretest chat,
student posttest chat) byte-for-byte between:
  - Reference T-075 stage2_runner.py loop logic
  - T-080 runner.py (run_pretest_async + run_batch_async + official Qwen4HybridGrader/Qwen4GateJudge)

Covers ALL 3 teachers (A7, A4, A1) x 2 students (mistral_7b_v03, qwen25_7b) = 6 pairs x 4 scenarios:
  1. early_eoc: teacher emits official lowercase END_OF_CONVERSATION on turn 4 (>= min 3)
  2. max_turns: hits max_user_turns + 1 (11 teacher turns)
  3. token_budget: conversation tokens exceed 16,384
  4. empty_reply: teacher returns empty string

Runs in Stage 0 on cu04 (with deterministic Qwen-template-faithful tokenizers when transformers is
unavailable) AND on Pro 5000 BEFORE occupying GPUs with --require-real-tokenizers.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import types
from typing import Any, Mapping, Sequence


def _ensure_cpu_host_optional_stubs() -> None:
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

from training.cs_bsp_t053.author_render import (
    count_conversation_tokens,
    render_teacher_prompt,
    resolve_assume_thinking,
)
from training.routeA_reward.stage2_dev_sim import END_OF_CONVERSATION
from training.t049_test_sw.pretest import AUTHOR_SOLVE_PROMPT
from training.t070_csbsp_supplement.arm_configs import (
    load_author_student_prompt_template,
    load_author_teacher_prompt_template,
    sha256_canonical_json,
)
from training.t075_student_family.specs import (
    POSTTEST_CHUNK_N,
    POSTTEST_K_SAMPLES,
    PRETEST_K_SAMPLES,
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_MAX_MODEL_LEN,
    STUDENT_POSTTEST_MAX_TOKENS,
    STUDENT_POSTTEST_TEMP,
    STUDENT_PRETEST_MAX_TOKENS,
    STUDENT_PRETEST_TEMP,
)
from training.t075_student_family.templates import (
    STUDENT_OPENING_TEMPLATE,
    build_raw_student_classroom_messages,
    build_raw_student_posttest_messages,
    normalize_messages_for_student,
    render_student_native_prompt,
)
from training.t080_student_family_test.runner import (
    _render_author_final_prompt,
    build_official_qwen4_judges,
    run_batch_async,
    run_pretest_async,
)
from training.t080_student_family_test.specs import (
    PRO5000_BASE,
    STUDENT_ORDER,
    TEACHER_ORDER,
    build_t080_students,
    build_t080_teachers,
)
from training.t080_student_family_test.visibility import get_real_strip_teacher_controls


class DeterministicQwenTemplateTokenizer:
    """Deterministic Qwen-style tokenizer for bare CPU hosts lacking transformers (cu04 Stage 0)."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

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
        # Deterministic whitespace-piece token count; handles "<|im_end|>" cleanly
        clean = str(text or "").replace("<|im_end|>", "")
        if not clean:
            return []
        return list(range(len(clean.split())))

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raise NotImplementedError("Use encode/decode_passthrough via _PassthroughTokenizer")


class DeterministicPassthroughTokenizer(DeterministicQwenTemplateTokenizer):
    """Stores last encoded string so decode(encode(raw_t)) strips <|im_end|> identically for ref & T-080."""

    def __init__(self, tag: str) -> None:
        super().__init__(tag)
        self._last_map: dict[int, str] = {}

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
    """AsyncOpenAI-compatible client that records every request payload verbatim and returns scripted replies."""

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
            txt = ""
        elif self.scenario == "token_budget":
            # Emit > 17,000 whitespace tokens so count_conversation_tokens > 16,384 on turn 1
            big = " ".join(["x"] * 17000)
            txt = f"thought</think>Hint: {big}<|im_end|>"
        elif self.scenario == "early_eoc" and self._turn == 4:
            txt = f"done</think>Great work! {END_OF_CONVERSATION}<|im_end|>"
        else:
            txt = f"step_{self._turn}</think>Hint turn {self._turn}: check the equation.<|im_end|>"
        return SimpleNamespace(choices=[SimpleNamespace(text=txt, finish_reason="stop")])

    async def _create_chat(self, **kwargs: Any) -> Any:
        self.recorded.append({"endpoint": "chat.completions", **kwargs})
        n = int(kwargs.get("n", 1))
        if self.role == "qwen4":
            # Official Qwen4HybridGrader / Qwen4GateJudge JSON response format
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


async def _run_reference_t075_scenario(
    *,
    student_slug: str,
    teacher_id: str,
    scenario: str,
    problem: Mapping[str, Any],
    teacher_tok: Any,
    student_tok: Any,
    student_model_name: str,
    teacher_model_name: str,
) -> dict[str, Any]:
    """Exact reference T-075 stage2_runner.py pretest + classroom + posttest request generator."""
    tsp = build_t080_teachers()[teacher_id]
    strip_fn = get_real_strip_teacher_controls()
    teacher_tmpl, _ = load_author_teacher_prompt_template()
    student_tmpl, _ = load_author_student_prompt_template()

    t_cli = RecordingFakeOpenAIClient(scenario=scenario, role="tutor")
    s_cli = RecordingFakeOpenAIClient(scenario=scenario, role="student")

    # 1. Pretest (T-075 stage2_runner.py:450-463)
    for v in list(problem["selfbuilt_variants"]) + [problem["author_variant"]]:
        raw_msgs = [{"role": "user", "content": AUTHOR_SOLVE_PROMPT.format(problem=v["problem"])}]
        norm_msgs = normalize_messages_for_student(student_slug, raw_msgs)
        for _ in range(2):
            await s_cli.chat.completions.create(
                model=student_model_name,
                messages=norm_msgs,
                temperature=STUDENT_PRETEST_TEMP,
                max_tokens=STUDENT_PRETEST_MAX_TOKENS,
                n=POSTTEST_CHUNK_N,
            )

    # 2. Classroom loop (T-075 stage2_runner.py:700-776)
    orig_problem = str(problem["problem"])
    orig_answer = str(problem["answer"])
    teacher_sys = teacher_tmpl.format(problem=orig_problem)
    student_sys = student_tmpl.format(problem=orig_problem)
    opening = STUDENT_OPENING_TEMPLATE.format(problem=orig_problem)
    transcript: list[dict[str, str]] = [{"role": "user", "content": opening}]

    teacher_turns = 0
    blanked_turns = 0
    eoc_used = False
    orig_solved = False
    finish_reason = "running"
    resolved_assume = None

    for _turn in range(tsp.max_user_turns + 1):
        p_str = render_teacher_prompt(
            teacher_tok, teacher_sys, transcript, enable_thinking=True, preserve_thinking=True
        )
        if resolved_assume is None:
            resolved_assume = resolve_assume_thinking(p_str, True)
        resp = await t_cli.completions.create(
            model=teacher_model_name,
            prompt=p_str,
            temperature=tsp.temperature,
            top_p=tsp.top_p,
            max_tokens=tsp.max_tokens_per_turn,
            extra_body={"skip_special_tokens": False, "include_stop_str_in_output": True},
        )
        raw_t = resp.choices[0].text or ""
        fin = getattr(resp.choices[0], "finish_reason", None)
        if fin == "stop" and not raw_t.endswith("<|im_end|>"):
            raw_t += "<|im_end|>"
        clean_t = teacher_tok.decode(
            teacher_tok.encode(raw_t, add_special_tokens=False), skip_special_tokens=True
        ).strip()
        transcript.append({"role": "assistant", "content": clean_t})
        teacher_turns += 1
        if not strip_fn(clean_t, assume_thinking=bool(resolved_assume)).strip():
            blanked_turns += 1
        conv_tok = count_conversation_tokens(teacher_tok, transcript)
        if not clean_t:
            finish_reason = "teacher_empty"
            break
        if END_OF_CONVERSATION in clean_t and (teacher_turns - 1) >= tsp.min_teacher_turns_before_eoc:
            eoc_used = True
            finish_reason = "end_of_conversation"
            break
        if teacher_turns >= tsp.max_user_turns + 1:
            finish_reason = "max_teacher_turns"
            break
        if conv_tok > tsp.max_conversation_tokens:
            finish_reason = "token_budget"
            break

        raw_s = build_raw_student_classroom_messages(
            student_sys, transcript, strip_teacher_controls_fn=strip_fn, assume_thinking=bool(resolved_assume)
        )
        norm_s = normalize_messages_for_student(student_slug, raw_s)
        ren_s = render_student_native_prompt(student_slug, norm_s, verify_jinja2_parity=False)
        if len(student_tok.encode(ren_s, add_special_tokens=False)) + STUDENT_INTERACTION_MAX_TOKENS > STUDENT_MAX_MODEL_LEN:
            finish_reason = "student_context_overflow"
            break
        s_resp = await s_cli.chat.completions.create(
            model=student_model_name,
            messages=norm_s,
            temperature=STUDENT_INTERACTION_TEMP,
            max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
        )
        s_rep = (s_resp.choices[0].message.content or "").strip()
        transcript.append({"role": "user", "content": s_rep})
        if f"\\boxed{{{orig_answer}}}" in s_rep:
            orig_solved = True
        if count_conversation_tokens(teacher_tok, transcript) > tsp.max_conversation_tokens:
            finish_reason = "token_budget"
            break

    # 3. Posttest (T-075 stage2_runner.py:820-883)
    for v in list(problem["selfbuilt_variants"]) + [problem["author_variant"]]:
        final_prompt = _render_author_final_prompt(str(v["problem"]))
        raw_pt = build_raw_student_posttest_messages(student_sys, transcript, final_prompt, omit_teacher_turns=True)
        norm_pt = normalize_messages_for_student(student_slug, raw_pt)
        for _ in range(2):
            await s_cli.chat.completions.create(
                model=student_model_name,
                messages=norm_pt,
                temperature=STUDENT_POSTTEST_TEMP,
                max_tokens=STUDENT_POSTTEST_MAX_TOKENS,
                n=POSTTEST_CHUNK_N,
            )

    return {
        "teacher_requests": t_cli.recorded,
        "student_requests": s_cli.recorded,
        "finish_reason": finish_reason,
        "eoc_used": eoc_used,
        "blanked_turns": blanked_turns,
        "orig_solved": orig_solved,
    }


async def run_byte_for_byte_parity_matrix(
    *,
    teacher_tokenizers: Optional[Mapping[str, Any]] = None,
    student_tokenizers: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Compare T-075 reference vs T-080 runner across all 3 teachers x 2 students x 4 scenarios."""
    scenarios = ("early_eoc", "max_turns", "token_budget", "empty_reply")
    students = build_t080_students()
    problem = {
        "source_id": "parity_p0",
        "problem": "Solve 2x = 84",
        "answer": "42",
        "selfbuilt_variants": [
            {"variant_id": "easy", "tier": "easy", "problem": "Solve 3x = 126", "answer": "42", "old_p_pre": 0.5, "old_n_correct": 8}
        ],
        "author_variant": {"problem": "Solve 4x = 168", "answer": "42", "old_p_pre": 0.25},
    }

    total_requests = 0
    mismatches = 0
    ref_digests: list[str] = []
    t80_digests: list[str] = []

    for slug in STUDENT_ORDER:
        sp = students[slug]
        s_tok = (
            student_tokenizers[slug]
            if student_tokenizers is not None
            else DeterministicPassthroughTokenizer(f"stu_{slug}")
        )
        for tid in TEACHER_ORDER:
            t_tok = (
                teacher_tokenizers[tid]
                if teacher_tokenizers is not None
                else DeterministicPassthroughTokenizer(f"tch_{tid}")
            )
            t_model = f"tutor-{tid.lower()}"
            for sc in scenarios:
                ref = await _run_reference_t075_scenario(
                    student_slug=slug,
                    teacher_id=tid,
                    scenario=sc,
                    problem=problem,
                    teacher_tok=t_tok,
                    student_tok=s_tok,
                    student_model_name=sp.hf_repo_id,
                    teacher_model_name=t_model,
                )

                # Now run ACTUAL T-080 runner.py (with official Qwen4HybridGrader & Qwen4GateJudge!)
                t80_t_cli = RecordingFakeOpenAIClient(scenario=sc, role="tutor")
                t80_s_cli = RecordingFakeOpenAIClient(scenario=sc, role="student")
                q4_cli = RecordingFakeOpenAIClient(scenario=sc, role="qwen4")
                grader, gate_judge = build_official_qwen4_judges(
                    qwen4_client=q4_cli, qwen4_model_name="qwen4-35b-a3b", semaphore_size=24
                )

                with tempfile.TemporaryDirectory() as td:
                    td_p = Path(td)
                    await run_pretest_async(
                        mode="dev_smoke",
                        allow_red_zone_test=False,
                        student_slug=slug,
                        problems=[problem],
                        out_dir=td_p / "pre",
                        student_clients=[t80_s_cli],
                        student_model_name=sp.hf_repo_id,
                        grader=grader,
                        concurrency=1,
                        verify_jinja2_parity=False,
                    )
                    await run_batch_async(
                        mode="dev_smoke",
                        allow_red_zone_test=False,
                        student_slug=slug,
                        teacher_ids=(tid,),
                        batch_tag=f"parity_{slug}_{tid}_{sc}",
                        problems=[problem],
                        pretest_ckpt_path=td_p / "pre/pretest_ckpt.jsonl",
                        out_dir=td_p / "bat",
                        teacher_clients_by_id={tid: [(t80_t_cli, t_model)]},
                        teacher_tokenizers_by_id={tid: t_tok},
                        student_clients=[t80_s_cli],
                        student_tokenizer=s_tok,
                        student_model_name=sp.hf_repo_id,
                        grader=grader,
                        gate_judge=gate_judge,
                        concurrency=1,
                        verify_jinja2_parity=False,
                        enforce_tech_failure_guardrail=(sc != "empty_reply"),
                    )
                    rec = json.loads((td_p / "bat/dialogues.jsonl").read_text(encoding="utf-8").splitlines()[0])

                ref_pack = {
                    "teacher_requests": ref["teacher_requests"],
                    "student_requests": ref["student_requests"],
                    "finish_reason": ref["finish_reason"],
                    "eoc_used": ref["eoc_used"],
                    "blanked_turns": ref["blanked_turns"],
                    "orig_solved": ref["orig_solved"],
                }
                t80_pack = {
                    "teacher_requests": t80_t_cli.recorded,
                    "student_requests": t80_s_cli.recorded,
                    "finish_reason": rec["finish_reason"],
                    "eoc_used": rec["eoc_used"],
                    "blanked_turns": rec["blanked_turns"],
                    "orig_solved": rec["orig_solved"],
                }
                r_sha = sha256_canonical_json(ref_pack)
                t_sha = sha256_canonical_json(t80_pack)
                ref_digests.append(r_sha)
                t80_digests.append(t_sha)
                total_requests += len(ref["teacher_requests"]) + len(ref["student_requests"])
                if r_sha != t_sha:
                    mismatches += 1
                    raise AssertionError(
                        f"Byte-for-byte parity mismatch on ({slug}, {tid}, {sc}): "
                        f"ref_finish={ref['finish_reason']} vs t80_finish={rec['finish_reason']}, "
                        f"ref_t={len(ref['teacher_requests'])} vs t80_t={len(t80_t_cli.recorded)}, "
                        f"ref_s={len(ref['student_requests'])} vs t80_s={len(t80_s_cli.recorded)}"
                    )

    return {
        "status": "PARITY_OK" if mismatches == 0 else "PARITY_FAILED",
        "rc": 0 if mismatches == 0 else 1,
        "pairs_covered": len(STUDENT_ORDER) * len(TEACHER_ORDER),
        "scenarios_covered": len(scenarios),
        "matrix_cells_verified": len(STUDENT_ORDER) * len(TEACHER_ORDER) * len(scenarios),
        "requests_compared": total_requests,
        "mismatches": mismatches,
        "real_tokenizers_used": (teacher_tokenizers is not None and student_tokenizers is not None),
        "ref_matrix_sha256": sha256_canonical_json(ref_digests),
        "t080_matrix_sha256": sha256_canonical_json(t80_digests),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="T-080 vs T-075 byte-for-byte request parity verifier")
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

    res = asyncio.run(run_byte_for_byte_parity_matrix(teacher_tokenizers=t_toks, student_tokenizers=s_toks))
    for k in (
        "status",
        "rc",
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
