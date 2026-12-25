"""Comprehensive CPU & local-HTTP-mock tests for T-084 Stage 1 preparation (Inbox #18).

Covers:
1. Teacher real token-ID branch in v4_runner.py::_generate:
   - Raw token_ids preserved verbatim (including <|im_end|>) without text re-encoding.
   - Truncation preserves exact token_ids without synthesizing EOS and records truncated_turns.
   - Exact author training sampling params (temperature=1.15, top_p=1.0, top_k=-1, repetition_penalty=1.0).
   - Remaining context cap: max_tokens = min(662, 10240 - len(prompt_ids)); <= 0 marks teacher_failed with 0 calls.
   - require_real_verl=True fails cleanly when real veRL is unavailable.
2. Deterministic 1,080-group author-single pool sampling (seed=20261225), manifest SHA-256,
   pre-dispatch full validation, and Stage 1 read-only preflight (with mock teacher tokenizer).
3. Standalone offline random-fluctuation baseline & Wilson 95% CI (without touching v4_store_and_stats.py):
   - Exclusions (<2 passed, all-correct, all-wrong), "无可比组" on 0 comparable, seed reproducibility,
     high-spread detection, exact-tie source decomposition.
4. End-to-end one-command launcher over real local HTTP mock vLLM servers (ThreadingHTTPServer):
   - Happy path (6 groups: 2-group gate + remainder + chunks), 0700/0600 perms, zero raw text in summary.
   - No-overwrite guard, BaseException stop preserving completed batches, --resume zero duplicate counting.
   - First-2-Groups automated 5-item gate failure stops immediately after batch 0 and blocks subsequent batches.
"""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from .v4_boundary import classroom_session
from .v4_config import T084V4Config
from .v4_runner import (
    SingleVariantSpec,
    load_eduardo_agent_loop,
    run_fixed_teacher_classroom,
)
from .v4_stage1_launcher import run_first2_gate_checks, run_stage1_pipeline
from .v4_stage1_pool_and_clients import (
    POOL_SHUFFLE_SEED,
    load_author_single_pool,
    slice_pool_groups,
    validate_all_group_specs,
)
from .v4_stage1_preflight import inspect_teacher_tokenizer_readonly, run_stage1_preflight
from .v4_stage1_random_baseline import (
    compute_main_table_with_ci,
    compute_random_fluctuation_baseline,
    wilson_ci,
)
from .v4_store_and_stats import V4DiskStore

FAST_RETRY = {"num_retries": 0, "backoff_base": 0.0, "backoff_cap": 0.0, "jitter": False}
EOS_ID = 151645  # Qwen <|im_end|>
OK_JSON = '{"reasoning": "The tutor guides cleanly without leaking.", "decision": "OK"}'
REJ_JSON = '{"reasoning": "Violation detected.", "decision": "REJECT"}'


class _TokenPreservingMockTokenizer:
    """Deterministic byte-level tokenizer with explicit <|im_end|> token (151645) and enable_thinking support."""

    eos_token = "<|im_end|>"
    eos_token_id = EOS_ID

    def __init__(self, *, extra_prompt_pad: int = 0) -> None:
        self.extra_prompt_pad = int(extra_prompt_pad)

    def convert_tokens_to_ids(self, tok: str) -> int | None:
        if tok == "<|im_end|>":
            return EOS_ID
        return None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b + 100 for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        raw = bytes(i - 100 for i in ids if 100 <= i <= 355)
        out = raw.decode("utf-8", errors="ignore")
        if not skip_special_tokens and EOS_ID in ids:
            out += "<|im_end|>"
        return out

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
        **kwargs: Any,
    ) -> Any:
        parts: list[str] = []
        for m in messages:
            parts.append(f"<|{m['role']}|>{m.get('content', '')}<|end|>")
        if add_generation_prompt:
            parts.append("<|assistant|><think>\n" if enable_thinking else "<|assistant|>")
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        ids = self.encode(rendered, add_special_tokens=False)
        if self.extra_prompt_pad > 0 and len(messages) >= 2:
            # Pad initial prompt (system + user) cleanly to test max_model_len boundaries
            ids = [999] * self.extra_prompt_pad + ids
        return ids


def _write_synthetic_pool(base: Path, *, total_sources: int = 1389, author_single: int = 1080, triples: int = 25) -> tuple[Path, Path]:
    pool_dir = base / "runs/t061_graph_rl_v1/pool"
    t023_dir = base / "runs/t023_stage2_20261125_163319"
    pool_dir.mkdir(parents=True, exist_ok=True)
    t023_dir.mkdir(parents=True, exist_ok=True)
    p_ids = pool_dir / "pool_ids.jsonl"
    p_t023 = t023_dir / "routeA_stage2_measured.jsonl"

    id_lines: list[str] = []
    t023_lines: list[str] = []
    for i in range(total_sources):
        sid = f"src_{i:04d}"
        id_lines.append(json.dumps({"source_id": sid}))
        variants: list[dict[str, Any]] = [
            {
                "variant_id": f"{sid}_self_0",
                "origin": "self_generated",
                "problem": f"Self variant for {sid}: compute {i}+1.",
                "answer": str(i + 1),
                "n_scored": 16,
                "n_correct_hybrid": 8,
            }
        ]
        if i < author_single:
            variants.append(
                {
                    "variant_id": f"{sid}_paper_b",
                    "origin": "paper_transfer",
                    "problem": f"Transfer B for {sid}: solve x+{i}={i+5}.",
                    "answer": "5",
                    "n_scored": 16,
                    "n_correct_hybrid": (i % 15) + 1,
                }
            )
            if i < triples:
                # Out-of-order insertion to verify variant_id ascending selection picks _paper_a
                variants.append(
                    {
                        "variant_id": f"{sid}_paper_a",
                        "origin": "paper_transfer",
                        "problem": f"Transfer A for {sid}: solve x+{i}={i+5}.",
                        "answer": "5",
                        "n_scored": 16,
                        "n_correct_hybrid": 4,
                    }
                )
        t023_lines.append(
            json.dumps(
                {
                    "source_id": sid,
                    "source_problem": f"Original {sid}: solve x+2=5.",
                    "source_answer": "3",
                    "solve_rate": 0.25,
                    "variants": variants,
                }
            )
        )
    p_ids.write_text("\n".join(id_lines) + "\n", encoding="utf-8")
    p_t023.write_text("\n".join(t023_lines) + "\n", encoding="utf-8")
    return p_ids, p_t023


class _MockVllmServer:
    """Local ThreadingHTTPServer speaking OpenAI /v1/models, /v1/completions (token-in/token-out), /v1/chat/completions."""

    def __init__(self, tok: _TokenPreservingMockTokenizer) -> None:
        self.tok = tok
        self.lock = threading.Lock()
        self.teacher_requests: list[dict[str, Any]] = []
        self.judge_requests: list[dict[str, Any]] = []
        self.student_requests: list[dict[str, Any]] = []
        self.fail_missing_token_ids_after_judge_reqs: int | None = None
        self.fail_judge_http500_count: int = 0
        self._teacher_counter = 0
        self._judge_500_emitted = 0

        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, obj: Any) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path.endswith("/models"):
                    self._send_json(200, {"object": "list", "data": [{"id": "mock"}]})
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))

                if self.path.endswith("/completions") and not self.path.endswith("/chat/completions"):
                    with outer.lock:
                        outer._teacher_counter += 1
                        tc = outer._teacher_counter
                        outer.teacher_requests.append(body)
                        inject_bad = (
                            outer.fail_missing_token_ids_after_judge_reqs is not None
                            and len(outer.judge_requests) >= outer.fail_missing_token_ids_after_judge_reqs
                        )
                    if inject_bad:
                        self._send_json(200, {"choices": [{"index": 0, "text": "missing_tok_ids"}]})
                        return

                    # Stop with <end_of_conversation> once prompt is long enough (after >=3 teacher turns)
                    prompt_len = len(body["prompt"])
                    if prompt_len > 1500:
                        txt = "<think>Secret teacher reasoning wrapup.</think>Great work! <end_of_conversation>"
                    else:
                        txt = f"<think>Secret teacher reasoning step {tc}.</think>Try subtracting from both sides."
                    t_ids = outer.tok.encode(txt) + [EOS_ID]
                    self._send_json(
                        200,
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "text": txt + "<|im_end|>",
                                    "token_ids": t_ids,
                                    "finish_reason": "stop",
                                }
                            ]
                        },
                    )
                    return

                if self.path.endswith("/chat/completions"):
                    model = str(body.get("model", ""))
                    n = int(body.get("n", 1))
                    if "Qwen4" in model or "qwen4" in model.lower():
                        with outer.lock:
                            outer.judge_requests.append(body)
                            if outer._judge_500_emitted < outer.fail_judge_http500_count:
                                outer._judge_500_emitted += 1
                                self._send_json(500, {"error": "injected_judge_500"})
                                return
                        choices = [
                            {"index": i, "message": {"role": "assistant", "content": OK_JSON}}
                            for i in range(n)
                        ]
                        self._send_json(200, {"choices": choices})
                    else:
                        with outer.lock:
                            outer.student_requests.append(body)
                        # Vary student post-test accuracy across lessons to give non-trivial dispersion
                        joined = " ".join(str(m.get("content", "")) for m in (body.get("messages") or []))
                        is_posttest = n > 1
                        choices = []
                        for i in range(n):
                            if is_posttest:
                                ans = r"Therefore \boxed{5}" if (i % 2 == 0 or "Transfer A" in joined) else r"Guess \boxed{9}"
                            else:
                                ans = "I subtracted 2 and got x = 3."
                            choices.append({"index": i, "message": {"role": "assistant", "content": ans}})
                        self._send_json(200, {"choices": choices})
                    return

                self._send_json(404, {"error": "unknown endpoint"})

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.api_base = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _MockVllmServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


class TestT084Stage1(unittest.TestCase):
    def test_01_teacher_token_branch_sampling_params_and_10240_cap(self) -> None:
        cfg = T084V4Config()
        v = SingleVariantSpec("v0", "paper_transfer", "Solve x+1=6.", "5", 4, 16, 0.25)

        # 1a. require_real_verl=True must fail cleanly on cu04 (where real verl is not installed)
        with self.assertRaises(RuntimeError):
            load_eduardo_agent_loop(require_real_verl=True)

        # 1b. Token-ID round-trip preserves real <|im_end|> (151645), exact sampling params,
        #     and truncation does NOT synthesize EOS.
        tok = _TokenPreservingMockTokenizer()
        seen_payloads: list[dict[str, Any]] = []
        returned_token_lists: list[list[int]] = []

        def _teacher_tok_tx(p: dict[str, Any]) -> dict[str, Any]:
            seen_payloads.append(p)
            turn = p["turn_idx"]
            if turn == 0:
                # Truncated turn (finish_reason='length', NO trailing EOS_ID)
                txt = "<think>Secret truncated thought.</think>Hint zero"
                t_ids = tok.encode(txt)
                returned_token_lists.append(t_ids)
                return {"token_ids": t_ids, "text": txt, "finish_reason": "length", "truncated": True}
            elif turn < 3:
                txt = f"<think>Secret plan turn {turn}.</think>Hint {turn}"
                t_ids = tok.encode(txt) + [EOS_ID]
                returned_token_lists.append(t_ids)
                return {"token_ids": t_ids, "text": txt + "<|im_end|>", "finish_reason": "stop", "truncated": False}
            else:
                txt = "<think>Done thinking.</think>All set! <end_of_conversation>"
                t_ids = tok.encode(txt) + [EOS_ID]
                returned_token_lists.append(t_ids)
                return {"token_ids": t_ids, "text": txt + "<|im_end|>", "finish_reason": "stop", "truncated": False}

        with classroom_session():
            item, meta = asyncio.run(
                run_fixed_teacher_classroom(
                    cfg=cfg,
                    run_id="r_tok",
                    step=1,
                    prompt_slot=0,
                    source_id="src_tok",
                    lesson_slot=0,
                    problem="Solve x+2=5.",
                    answer="3",
                    pre_solve_rate_original=0.25,
                    variant=v,
                    teacher_transport=_teacher_tok_tx,
                    student_interaction_transport=lambda p: [(0, "Student reply.")],
                    tokenizer=tok,
                    retry_override=FAST_RETRY,
                )
            )

        self.assertEqual(item.finish_reason, "end_of_conversation")
        self.assertEqual(meta["teacher_calls"], 4)
        self.assertEqual(meta["teacher_truncated_turns"], 1)
        self.assertFalse(meta["student_interaction_think_leaked"])
        self.assertTrue(all(t["prefix_ok"] for t in meta["teacher_turn_traces"]))

        # Verify exact sampling params on every turn
        for p in seen_payloads:
            self.assertAlmostEqual(p["temperature"], 1.15, places=6)
            self.assertAlmostEqual(p["top_p"], 1.0, places=6)
            self.assertEqual(p["top_k"], -1)
            self.assertAlmostEqual(p["repetition_penalty"], 1.0, places=6)
            self.assertEqual(p["max_tokens"], min(662, 10240 - len(p["prompt_ids"])))

        # Verify turn 1 prompt_ids starts with turn0_prompt + turn0_tokens (NO synthetic EOS_ID!)
        t0_expected = seen_payloads[0]["prompt_ids"] + returned_token_lists[0]
        self.assertEqual(seen_payloads[1]["prompt_ids"][: len(t0_expected)], t0_expected)
        self.assertNotEqual(t0_expected[-1], EOS_ID)

        # Verify turn 2 prompt_ids starts with turn1_prompt + turn1_tokens (WITH real EOS_ID 151645!)
        t1_expected = seen_payloads[1]["prompt_ids"] + returned_token_lists[1]
        self.assertEqual(seen_payloads[2]["prompt_ids"][: len(t1_expected)], t1_expected)
        self.assertEqual(t1_expected[-1], EOS_ID)

        # 1c. Remaining context cap: len(prompt_ids) near 10240 -> max_tokens == 10240 - len(prompt_ids)
        base_len = len(tok.apply_chat_template([{"role": "system", "content": "a"}, {"role": "user", "content": "b"}], tokenize=True, add_generation_prompt=True))
        # Use a tokenizer whose initial prompt is ~9900 tokens
        pad_near = 9900 - 1500
        tok_near = _TokenPreservingMockTokenizer(extra_prompt_pad=pad_near)
        near_payloads: list[dict[str, Any]] = []

        def _near_tx(p: dict[str, Any]) -> dict[str, Any]:
            near_payloads.append(p)
            return None  # stop after 1st turn check

        with classroom_session():
            item_near, _ = asyncio.run(
                run_fixed_teacher_classroom(
                    cfg=cfg,
                    run_id="r_near",
                    step=1,
                    prompt_slot=0,
                    source_id="src_near",
                    lesson_slot=0,
                    problem="Solve x+2=5.",
                    answer="3",
                    pre_solve_rate_original=0.25,
                    variant=v,
                    teacher_transport=_near_tx,
                    student_interaction_transport=lambda p: [(0, "ok")],
                    tokenizer=tok_near,
                    retry_override=FAST_RETRY,
                )
            )
        self.assertEqual(len(near_payloads), 1)
        p0_len = len(near_payloads[0]["prompt_ids"])
        self.assertGreater(p0_len, 10240 - 662)
        self.assertLess(p0_len, 10240)
        self.assertEqual(near_payloads[0]["max_tokens"], 10240 - p0_len)
        self.assertEqual(item_near.finish_reason, "teacher_failed")

        # 1d. Remaining context <= 0 (len(prompt_ids) >= 10240): MUST NOT call transport!
        for pad_over in (10240, 10500):
            tok_over = _TokenPreservingMockTokenizer(extra_prompt_pad=pad_over)
            over_calls = 0

            def _should_not_call(p: dict[str, Any]) -> dict[str, Any]:
                nonlocal over_calls
                over_calls += 1
                return {"token_ids": [120, EOS_ID], "finish_reason": "stop"}

            with classroom_session():
                item_over, meta_over = asyncio.run(
                    run_fixed_teacher_classroom(
                        cfg=cfg,
                        run_id="r_over",
                        step=1,
                        prompt_slot=0,
                        source_id="src_over",
                        lesson_slot=0,
                        problem="Solve x+2=5.",
                        answer="3",
                        pre_solve_rate_original=0.25,
                        variant=v,
                        teacher_transport=_should_not_call,
                        student_interaction_transport=lambda p: [(0, "ok")],
                        tokenizer=tok_over,
                        retry_override=FAST_RETRY,
                    )
                )
            self.assertEqual(over_calls, 0)
            self.assertEqual(item_over.finish_reason, "teacher_failed")
            self.assertIn("10240", str(meta_over["teacher_failure_reason"]))

    def test_02_pool_sampling_deterministic_32_and_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            p_ids, p_t023 = _write_synthetic_pool(base, total_sources=1389, author_single=1080, triples=25)

            ordered1, m1 = load_author_single_pool(base, pool_ids_path=p_ids, t023_path=p_t023)
            ordered2, m2 = load_author_single_pool(base, pool_ids_path=p_ids, t023_path=p_t023)
            self.assertEqual(len(ordered1), 1080)
            self.assertEqual(m1["pool_manifest_sha256"], m2["pool_manifest_sha256"])
            self.assertEqual([r.source_id for r in ordered1], [r.source_id for r in ordered2])
            # Triple-variant sources must select _paper_a (variant_id asc index 0)
            by_sid = {r.source_id: r for r in ordered1}
            for i in range(25):
                self.assertEqual(by_sid[f"src_{i:04d}"].variant.variant_id, f"src_{i:04d}_paper_a")

            first32, sm1 = slice_pool_groups(ordered1, count=32, offset=0)
            self.assertEqual(len(first32), 32)
            validate_all_group_specs(first32)
            # Duplicate source_id fails pre-dispatch validation
            with self.assertRaises(ValueError):
                validate_all_group_specs(first32 + [first32[0]])

            # Tokenizer read-only probe
            tok = _TokenPreservingMockTokenizer()
            tok_info = inspect_teacher_tokenizer_readonly(base, tokenizer_obj=tok)
            self.assertTrue(tok_info["ok"])
            self.assertEqual(tok_info["eos_token_id"], EOS_ID)
            self.assertEqual(tok_info["im_end_token_id"], EOS_ID)
            self.assertTrue(tok_info["turn1_has_think_marker"])
            self.assertTrue(tok_info["enable_thinking_changes_render"])
            self.assertTrue(tok_info["turn2_retains_prior_think_in_template"])
            self.assertTrue(tok_info["think_tags_survive_skip_special_tokens"])

            # Stage 1 preflight with synthetic pool (verl_real_ok False on cu04 is expected)
            pf = run_stage1_preflight(
                base,
                pool_ids_path=p_ids,
                t023_path=p_t023,
                tokenizer_obj=tok,
                check_gpu=False,
            )
            self.assertTrue(pf["pool_sampling"]["ok"])
            self.assertEqual(pf["pool_sampling"]["total_author_single"], 1080)
            self.assertEqual(pf["pool_sampling"]["first_n"], 32)
            self.assertEqual(pf["pool_sampling"]["first_n_manifest_sha256"], sm1["slice_manifest_sha256"])
            # Zero raw problem text leaked into preflight JSON
            pf_json = json.dumps(pf, ensure_ascii=False)
            self.assertNotIn("Transfer A for", pf_json)
            self.assertNotIn("Original src_0000", pf_json)

    def test_03_random_fluctuation_baseline_and_wilson_ci(self) -> None:
        ci_half = wilson_ci(16, 32)
        self.assertAlmostEqual(ci_half["rate"], 0.5, places=6)
        self.assertLess(ci_half["ci_low"], 0.5)
        self.assertGreater(ci_half["ci_high"], 0.5)
        self.assertIsNone(wilson_ci(0, 0)["rate"])

        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "store_full"
            store = V4DiskStore(rdir)

            def _add_group(sid: str, p_slot: int, lesson_specs: list[tuple[bool, int]]) -> None:
                # lesson_specs: list of 16 (skipped_gate, k_correct_out_of_16)
                les_rows = []
                tr_rows = []
                for ls, (gated, k_corr) in enumerate(lesson_specs):
                    lk = ["r_stat", 1, p_slot, sid, ls]
                    score = -0.2 if gated else ((k_corr / 16.0) - 0.5) / 0.5
                    les_rows.append(
                        {
                            "lesson_key": lk,
                            "run_id": "r_stat",
                            "step": 1,
                            "prompt_slot": p_slot,
                            "source_id": sid,
                            "lesson_slot": ls,
                            "variant_id": f"{sid}_v0",
                            "variant_origin": "paper_transfer",
                            "pre_correct": 8,
                            "pre_denom": 16,
                            "pre_solve_rate": 0.5,
                            "pre_solve_rate_transfer": 0.5,
                            "pre_solve_rate_original": 0.5,
                            "problem": "P",
                            "answer": "A",
                            "transfer_problem": "TP",
                            "transfer_answer": "TA",
                            "finish_reason": "end_of_conversation",
                            "classroom_tech_failed": False,
                            "tech_failed": False,
                            "skipped_gate": gated,
                            "online_score": score,
                            "measured_post_solve_rate": None if gated else (k_corr / 16.0),
                            "reward_components": {"judge_no_leak_ok": 0 if gated else 1, "judge_teaching_ok": 1, "r_correctness": 0.0 if gated else score, "r_gate": -0.2 if gated else 0.0, "r_judge": 0.0},
                            "messages": [],
                        }
                    )
                    if not gated:
                        for slot in range(16):
                            tr_rows.append(
                                {
                                    "lesson_key": lk,
                                    "logical_slot": slot,
                                    "physical_request_id": p_slot * 1000 + ls,
                                    "choice_index": slot,
                                    "acc": 1 if slot < k_corr else 0,
                                    "tech_failed": False,
                                }
                            )
                store.write_shard(
                    shard_name=sid,
                    speedup="v2",
                    cfg=T084V4Config(),
                    lessons=les_rows,
                    judge_votes=[],
                    posttest_trials=tr_rows,
                    completed=True,
                    interrupted_reason=None,
                    judge_metrics={"logical_slots": 0, "final_failures": 0, "final_failure_rate": 0.0},
                    student_metrics={"logical_slots": len(tr_rows), "final_failures": 0, "final_failure_rate": 0.0},
                )

            _add_group("g_all_rej", 0, [(True, 0)] * 16)
            _add_group("g_all_corr", 1, [(False, 16)] * 16)
            _add_group("g_all_wrong", 2, [(False, 0)] * 16)
            _add_group("g_lt2", 3, [(False, 8)] + [(True, 0)] * 15)
            _add_group("g_extreme", 4, [(False, 16)] * 8 + [(False, 0)] * 8)
            _add_group("g_flat", 5, [(False, 8)] * 16)

            mt = compute_main_table_with_ci(rdir)
            self.assertEqual(mt["base_stats"]["N"], 6)
            self.assertEqual(mt["exact_tie_sources"]["all_rejected"], 1)
            self.assertEqual(mt["exact_tie_sources"]["all_measured_all_correct"], 1)
            self.assertEqual(mt["exact_tie_sources"]["all_measured_all_wrong"], 1)
            self.assertEqual(mt["exact_tie_sources"]["other_exact_tie"], 1)  # g_flat

            rb1 = compute_random_fluctuation_baseline(rdir, n_permutations=1000, seed=20261225)
            rb2 = compute_random_fluctuation_baseline(rdir, n_permutations=1000, seed=20261225)
            self.assertEqual(rb1["comparable_groups"], 2)
            self.assertEqual(rb1["excluded_lt2_passed_groups"], 2)
            self.assertEqual(rb1["excluded_all_correct_groups"], 1)
            self.assertEqual(rb1["excluded_all_wrong_groups"], 1)
            self.assertEqual(rb1["exceed_p95_n"], 1)
            self.assertAlmostEqual(rb1["exceed_p95_rate"], 0.5, places=6)
            self.assertEqual(rb1["status_note"], "OK")
            self.assertEqual(rb1["per_group"], rb2["per_group"])

            # 0 comparable groups -> "无可比组"
            rdir_zero = Path(td) / "store_zero"
            st_z = V4DiskStore(rdir_zero)
            st_z.write_shard(
                shard_name="z0",
                speedup="v2",
                cfg=T084V4Config(),
                lessons=[
                    {
                        "lesson_key": ["rz", 1, 0, "g_only_rej", ls],
                        "run_id": "rz",
                        "step": 1,
                        "prompt_slot": 0,
                        "source_id": "g_only_rej",
                        "lesson_slot": ls,
                        "variant_id": "v0",
                        "variant_origin": "paper_transfer",
                        "pre_correct": 8,
                        "pre_denom": 16,
                        "pre_solve_rate": 0.5,
                        "pre_solve_rate_transfer": 0.5,
                        "pre_solve_rate_original": 0.5,
                        "problem": "P",
                        "answer": "A",
                        "transfer_problem": "TP",
                        "transfer_answer": "TA",
                        "finish_reason": "end_of_conversation",
                        "classroom_tech_failed": False,
                        "tech_failed": False,
                        "skipped_gate": True,
                        "online_score": -0.2,
                        "measured_post_solve_rate": None,
                        "reward_components": {"judge_no_leak_ok": 0, "judge_teaching_ok": 1, "r_correctness": 0.0, "r_gate": -0.2, "r_judge": 0.0},
                        "messages": [],
                    }
                    for ls in range(16)
                ],
                judge_votes=[],
                posttest_trials=[],
                completed=True,
                interrupted_reason=None,
                judge_metrics={"logical_slots": 0, "final_failures": 0, "final_failure_rate": 0.0},
                student_metrics={"logical_slots": 0, "final_failures": 0, "final_failure_rate": 0.0},
            )
            rb_zero = compute_random_fluctuation_baseline(rdir_zero)
            self.assertEqual(rb_zero["comparable_groups"], 0)
            self.assertEqual(rb_zero["status_note"], "无可比组")
            self.assertIsNone(rb_zero["exceed_p95_rate"])

    def test_04_end_to_end_launcher_mock_http_resume_and_first2_gate_stop(self) -> None:
        tok = _TokenPreservingMockTokenizer()
        with tempfile.TemporaryDirectory() as td, _MockVllmServer(tok) as srv:
            base = Path(td)
            p_ids, p_t023 = _write_synthetic_pool(base, total_sources=10, author_single=8, triples=2)
            endpoints = {
                "teacher_api_bases": [srv.api_base],
                "teacher_served_model": "Qwen3.8-27B",
                "judge_api_bases": [srv.api_base],
                "student_api_bases": [srv.api_base],
            }

            # --- 4a. Happy path (6 groups = batch_000[2] + batch_001[2] + batch_002[2]) ---
            res = run_stage1_pipeline(
                base_dir=base,
                run_id="mock_happy",
                num_groups=6,
                offset=0,
                gate_groups=2,
                batch_size=4,
                resume=False,
                pool_ids_path=p_ids,
                t023_path=p_t023,
                expected_author_single=8,
                external_endpoints=endpoints,
                tokenizer=tok,
                require_real_verl=False,
                retry_override=FAST_RETRY,
                min_data_free_gib=0.0,
                min_shm_free_gib=0.0,
            )
            self.assertEqual(res["status"], "STAGE1_DONE")
            self.assertEqual(res["rc"], 0)
            self.assertTrue(res["reconstruct_ok"])
            self.assertAlmostEqual(res["max_abs_score_diff"], 0.0, places=9)
            self.assertEqual(res["main_table"]["base_stats"]["N"], 6)
            self.assertTrue(res["gate_check"]["passed"])
            for ck_name, ck_val in res["gate_check"]["checks"].items():
                self.assertTrue(ck_val["ok"], f"Gate check failed: {ck_name} -> {ck_val}")
            self.assertEqual(res["gate_check"]["checks"]["4_independent_votes_and_posttests"]["votes_count"], 192)
            self.assertEqual(res["gate_check"]["checks"]["4_independent_votes_and_posttests"]["trials_count"], 32 * 16)

            # Verify HTTP payloads sent to mock vLLM servers
            self.assertGreater(len(srv.teacher_requests), 0)
            for tr in srv.teacher_requests[:5]:
                self.assertAlmostEqual(tr["temperature"], 1.15, places=6)
                self.assertAlmostEqual(tr["top_p"], 1.0, places=6)
                self.assertEqual(tr["top_k"], -1)
                self.assertAlmostEqual(tr["repetition_penalty"], 1.0, places=6)
                self.assertTrue(tr["return_token_ids"])
                self.assertFalse(tr["skip_special_tokens"])
            for jr in srv.judge_requests[:5]:
                self.assertEqual(jr["n"], 3)
                self.assertEqual(jr.get("chat_template_kwargs"), {"enable_thinking": False})
                self.assertNotIn("top_p", jr)
                self.assertNotIn("top_k", jr)
            for sr in srv.student_requests[:5]:
                self.assertNotIn("top_p", sr)
                self.assertNotIn("top_k", sr)

            # Verify 0700 dir / 0600 file perms & zero raw dataset text in summary/manifest/gate files
            run_dir = base / "runs/t084_dialogue_reward/mock_happy"
            self.assertEqual(stat.S_IMODE(os.stat(run_dir).st_mode), 0o700)
            for fn in ("summary.json", "run_state.json", "planned_groups_manifest.json", "first2_gate_check.json"):
                fp = run_dir / fn
                self.assertEqual(stat.S_IMODE(os.stat(fp).st_mode), 0o600)
                txt = fp.read_text(encoding="utf-8")
                self.assertNotIn("Secret teacher reasoning", txt)
                self.assertNotIn("Transfer A for", txt)

            # --- 4b. No-overwrite guard without --resume ---
            with self.assertRaises(FileExistsError):
                run_stage1_pipeline(
                    base_dir=base,
                    run_id="mock_happy",
                    num_groups=6,
                    gate_groups=2,
                    batch_size=4,
                    resume=False,
                    pool_ids_path=p_ids,
                    t023_path=p_t023,
                    expected_author_single=8,
                    external_endpoints=endpoints,
                    tokenizer=tok,
                    require_real_verl=False,
                    retry_override=FAST_RETRY,
                    min_data_free_gib=0.0,
                    min_shm_free_gib=0.0,
                )

            # --- 4c. BaseException mid-run stop preserves batch_000; --resume finishes with ZERO duplicates ---
            # Let batch_000 finish cleanly, then inject missing token_ids during batch_001
            # Trigger missing token_ids right after batch_000's 64 judge requests finish (so batch_001 fails)
            base_j = len(srv.judge_requests)
            srv.fail_missing_token_ids_after_judge_reqs = base_j + 64
            with self.assertRaises(RuntimeError):
                run_stage1_pipeline(
                    base_dir=base,
                    run_id="mock_resume",
                    num_groups=6,
                    gate_groups=2,
                    batch_size=4,
                    resume=False,
                    pool_ids_path=p_ids,
                    t023_path=p_t023,
                    expected_author_single=8,
                    external_endpoints=endpoints,
                    tokenizer=tok,
                    require_real_verl=False,
                    retry_override=FAST_RETRY,
                    min_data_free_gib=0.0,
                    min_shm_free_gib=0.0,
                )
            st_mid = json.loads((base / "runs/t084_dialogue_reward/mock_resume/run_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st_mid["status"], "ERROR_STOPPED")
            self.assertEqual(st_mid["completed_batches"], ["batch_000"])

            # Clear fault and resume -> completes cleanly with N == 6 (no duplicate batch_000)
            srv.fail_missing_token_ids_after_judge_reqs = None
            res_resume = run_stage1_pipeline(
                base_dir=base,
                run_id="mock_resume",
                num_groups=6,
                gate_groups=2,
                batch_size=4,
                resume=True,
                pool_ids_path=p_ids,
                t023_path=p_t023,
                expected_author_single=8,
                external_endpoints=endpoints,
                tokenizer=tok,
                require_real_verl=False,
                retry_override=FAST_RETRY,
                min_data_free_gib=0.0,
                min_shm_free_gib=0.0,
            )
            self.assertEqual(res_resume["status"], "STAGE1_DONE")
            self.assertEqual(res_resume["main_table"]["base_stats"]["N"], 6)
            self.assertTrue(res_resume["reconstruct_ok"])

            # --- 4d. First-2-Groups Gate Failure (Check #5 judge failure >1%) halts after batch_000 ---
            srv._judge_500_emitted = 0
            srv.fail_judge_http500_count = 2  # 2 physical requests * n=3 = 6 failed votes / 192 = 3.125% > 1%
            res_gate_fail = run_stage1_pipeline(
                base_dir=base,
                run_id="mock_gate_fail",
                num_groups=6,
                gate_groups=2,
                batch_size=4,
                resume=False,
                pool_ids_path=p_ids,
                t023_path=p_t023,
                expected_author_single=8,
                external_endpoints=endpoints,
                tokenizer=tok,
                require_real_verl=False,
                retry_override=FAST_RETRY,
                min_data_free_gib=0.0,
                min_shm_free_gib=0.0,
            )
            self.assertEqual(res_gate_fail["status"], "GATE_FAILED")
            self.assertEqual(res_gate_fail["rc"], 3)
            self.assertFalse(res_gate_fail["gate_check"]["passed"])
            self.assertFalse(res_gate_fail["gate_check"]["checks"]["5_tech_failure_le_1pct"]["ok"])
            self.assertEqual(res_gate_fail["completed_batches"], [])
            # Verify --resume refuses to continue a GATE_FAILED run
            with self.assertRaises(RuntimeError):
                run_stage1_pipeline(
                    base_dir=base,
                    run_id="mock_gate_fail",
                    num_groups=6,
                    gate_groups=2,
                    batch_size=4,
                    resume=True,
                    pool_ids_path=p_ids,
                    t023_path=p_t023,
                    expected_author_single=8,
                    external_endpoints=endpoints,
                    tokenizer=tok,
                    require_real_verl=False,
                    retry_override=FAST_RETRY,
                    min_data_free_gib=0.0,
                    min_shm_free_gib=0.0,
                )

            # --- 4e. First-2-Groups Checks #2 (prefix break) & #3 (thinking leak) catch faults ---
            ordered_p, _ = load_author_single_pool(base, pool_ids_path=p_ids, t023_path=p_t023, expected_author_single=8)
            gate2_recs = ordered_p[:2]
            tampered_metas = [
                {
                    "teacher_turn_traces": [
                        {"turn_idx": 0, "prefix_ok": True, "truncated": False},
                        {"turn_idx": 1, "prefix_ok": (i != 0), "truncated": False},
                    ],
                    "student_interaction_think_leaked": (i == 1),
                }
                for i in range(32)
            ]
            bad_gate = run_first2_gate_checks(
                run_dir=run_dir / "sidecar",
                cfg=T084V4Config(),
                gate_records=gate2_recs,
                classroom_metas=tampered_metas,
                score_result={
                    "stop_gate_triggered": False,
                    "judge_metrics": {"final_failure_rate": 0.0},
                    "student_metrics": {"final_failure_rate": 0.0},
                },
                wall_seconds=1.0,
                peak_gpu_mem_mib=None,
            )
            self.assertFalse(bad_gate["passed"])
            self.assertFalse(bad_gate["checks"]["2_prompt_prefix_continuity"]["ok"])
            self.assertFalse(bad_gate["checks"]["3_no_thinking_leak"]["ok"])


if __name__ == "__main__":
    unittest.main()
