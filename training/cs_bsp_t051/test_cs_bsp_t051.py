"""Synthetic unit tests for T-051 (CS-BSP Dev-100 three-arm probe).

Covers all 5 Stage 0 unit-test requirements using strictly synthetic data:
  1. C3p byte-for-byte parity vs T-042 kit-v19 C3; SWp byte-for-byte parity vs
     T-049 SW; disabled toggles match C3p; B1 Turn 1 max_tokens=2048 vs Turns 2+ 1024.
  2. B1 zero answer leakage during inference (sentinel answer never in tutor requests)
     and forbidden test-set path guard.
  3. B1 <think> stripping for student/judge views, B1 teacher_view history <think>
     stripping, EOC detection strictly outside <think>, blanked/unterminated think
     accounting, and regex parsing of [Spine]/[State]/[Phase]/[Plan] (with unparsed_tag).
  4. Qwen4 judge & hybrid grader calling conventions (enable_thinking=False + T-046
     kit-v11 markdown fence & whitelisted LaTeX JSON repair) across hybrid equivalence,
     2 author gates, and 5-field judge.
  5. Full Dev-100 & dev_hard46 paired diff + 10,000-draw cluster bootstrap (seed=42),
     Easy/Moderate/Hard tier breakdowns, smoke hard gate pass/fail logic, and
     end-to-end canary anti-leakage + 0600 file permissions.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
import unittest

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.cs_bsp_t051.analysis_t051 import (
    compute_per_tier_gw_groups,
    compute_t051_teacher_and_student_tokens,
    compute_uniform_worked_solution_fields,
    summarize_t051_results,
)
from training.cs_bsp_t051.dataset_and_pretest import (
    apply_t051_pretest_weights,
    classify_dev_hard46,
    classify_pretest_tier,
)
from training.cs_bsp_t051.prompts_and_protocol import (
    CS_BSP_PROTOCOL_BLOCK,
    T051_CONDITIONS,
    T051_SPEC_BY_ID,
    UNPARSED_TAG,
    assert_messages_no_private_tags,
    assert_no_forbidden_test_paths,
    assert_no_private_tags,
    build_b1_teacher_view_messages,
    build_t051_tutor_system_prompt,
    create_empty_cs_bsp_memory,
    extract_b1_dialogue_protocol_stats,
    format_cs_bsp_memory_block,
    parse_cs_bsp_thinking_tags,
    render_qwen36_chat_template,
    split_teacher_thinking_and_visible,
    update_cs_bsp_memory,
    verify_t051_prompt_parity,
)
from training.cs_bsp_t051.qwen4_judges import (
    QWEN4_NO_THINKING_EXTRA_BODY,
    Qwen4FiveFieldJudge,
    Qwen4GateJudge,
    Qwen4HybridGrader,
    load_verified_author_gate_prompts,
    parse_json_with_whitelist_repair,
    parse_qwen4_5field_vote,
    parse_qwen4_equiv_verdict,
    parse_qwen4_gate_vote,
    repair_latex_json_backslashes,
)
from training.cs_bsp_t051.runner import (
    evaluate_t051_smoke_gate,
    rollout_t051_dialogue,
    run_t051_dialogues_async,
    select_smoke_problems,
)
from training.routeA_reward.simple_reward import SimpleVariant


def _make_fake_resp(content: str, finish_reason: str = "stop") -> Any:
    msg = types.SimpleNamespace(content=content)
    ch = types.SimpleNamespace(message=msg, finish_reason=finish_reason)
    return types.SimpleNamespace(choices=[ch])


class _FakeAsyncClient:
    """Mock AsyncOpenAI client recording every chat.completions.create call."""

    def __init__(self, handler):
        self.calls: list[dict[str, Any]] = []
        self._handler = handler
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        out = self._handler(kwargs, len(self.calls) - 1)
        if isinstance(out, Exception):
            raise out
        if isinstance(out, tuple):
            return _make_fake_resp(out[0], out[1])
        return _make_fake_resp(str(out))


SYNTH_TEACHER_TMPL = (
    "You are a helpful math tutor. Guide the student without giving the answer.\n"
    "Problem: {problem}"
)
SYNTH_STUDENT_TMPL = "You are a student solving: {problem}"
SYNTH_OPENING_TMPL = "This is the problem I am trying to understand: {problem}"


class TestT051CSBSP(unittest.TestCase):
    # ------------------------------------------------------------------
    # Test 1: Byte-for-byte parity for C3p, SWp, B1 toggles & turn budgets
    # ------------------------------------------------------------------
    def test_1_prompt_and_spec_byte_parity(self) -> None:
        synth_probs = [
            {"problem": "Find x if 2x + 3 = 11."},
            {"problem": "Compute the area of a triangle with base 6 and height 5."},
        ]
        res = verify_t051_prompt_parity(
            problems=synth_probs,
            teacher_prompt_tmpl=SYNTH_TEACHER_TMPL,
            student_opening_tmpl=SYNTH_OPENING_TMPL,
        )
        self.assertTrue(res["passed"])
        self.assertEqual(res["problems_checked"], 2)

        # Verify B1 block verbatim inclusion & toggle-off parity
        p_b1 = build_t051_tutor_system_prompt(
            SYNTH_TEACHER_TMPL, synth_probs[0]["problem"], "B1", cs_bsp_enabled=True
        )
        p_c3 = build_t051_tutor_system_prompt(
            SYNTH_TEACHER_TMPL, synth_probs[0]["problem"], "C3p"
        )
        self.assertEqual(p_b1, p_c3 + "\n\n" + CS_BSP_PROTOCOL_BLOCK)
        self.assertIn("<cs_bsp_protocol>", p_b1)
        self.assertIn("<cs_bsp_memory>", p_b1)
        self.assertIn("PHASE_2_SYNTHESIZE", p_b1)
        self.assertIn("\\boxed{...}", p_b1)

        # Verify turn-level max_tokens & thinking settings (v2: 4096 / 2048 for B1)
        c3s = T051_SPEC_BY_ID["C3p"]
        sws = T051_SPEC_BY_ID["SWp"]
        b1s = T051_SPEC_BY_ID["B1"]
        self.assertFalse(c3s.enable_thinking)
        self.assertFalse(sws.enable_thinking)
        self.assertTrue(b1s.enable_thinking)
        self.assertTrue(b1s.use_cs_bsp_memory)
        self.assertEqual(c3s.max_tokens_for_turn(0), 150)
        self.assertEqual(c3s.max_tokens_for_turn(5), 150)
        self.assertEqual(sws.max_tokens_for_turn(0), 150)
        self.assertEqual(b1s.max_tokens_for_turn(0), 4096)
        self.assertEqual(b1s.max_tokens_for_turn(1), 2048)
        self.assertEqual(b1s.max_tokens_for_turn(10), 2048)

    # ------------------------------------------------------------------
    # Test 2: B1 zero answer leakage + forbidden test-set path guard
    # ------------------------------------------------------------------
    def test_2_b1_zero_answer_leakage_and_forbidden_paths(self) -> None:
        sentinel_ans = "SENTINEL_ANSWER_DO_NOT_LEAK_987654"
        synth_prob = {
            "source_id": "synth:1",
            "problem": "Solve 3x - 2 = 10 for x.",
            "answer": sentinel_ans,
        }
        teacher_sys = build_t051_tutor_system_prompt(
            SYNTH_TEACHER_TMPL, synth_prob["problem"], "B1"
        )
        student_sys = SYNTH_STUDENT_TMPL.format(problem=synth_prob["problem"])
        self.assertNotIn(sentinel_ans, teacher_sys)

        tutor_replies = [
            "<think>[Spine] 1) 3x-2=10 -> 2) 3x=12 -> 3) x=4\n"
            "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
            "[Phase] PHASE_1_ALIGN\n[Plan] Add 2 to both sides</think>\n"
            "Start by adding 2 to both sides of 3x - 2 = 10.",
            "<think>[Spine] 1) 3x-2=10 -> 2) 3x=12 -> 3) x=4\n"
            "[State] turn=2/10 | step=2/3 | diag=CALC_SLIP | conf=VERIFIED\n"
            "[Phase] PHASE_1_ALIGN\n[Plan] Divide by 3</think>\n"
            "Now divide both sides of 3x = 12 by 3.",
            "<think>[Spine] 1) 3x-2=10 -> 2) 3x=12 -> 3) x=4\n"
            "[State] turn=3/10 | step=3/3 | diag=SOLVED_RAW | conf=VERIFIED\n"
            "[Phase] PHASE_2_SYNTHESIZE\n[Plan] Ask 3-part solution</think>\n"
            "Great! Now write a 3-part worked solution with \\boxed{...}.",
            "<think>[Spine] 1) 3x-2=10 -> 2) 3x=12 -> 3) x=4\n"
            "[State] turn=4/10 | step=3/3 | diag=CONSOLIDATED | conf=VERIFIED\n"
            "[Phase] PHASE_3_CLOSE\n[Plan] Close cleanly</think>\n"
            "Well done!\n<end_of_conversation>",
        ]
        student_replies = [
            "3x = 12",
            "x = 4",
            "(1) Setup: 3x-2=10. (2) Derivation: 3x=12, x=4. (3) Final Answer: \\boxed{4}.",
        ]
        tutor_cli = _FakeAsyncClient(lambda kw, i: tutor_replies[min(i, len(tutor_replies) - 1)])
        student_cli = _FakeAsyncClient(lambda kw, i: student_replies[min(i, len(student_replies) - 1)])

        roll = asyncio.run(
            rollout_t051_dialogue(
                spec=T051_SPEC_BY_ID["B1"],
                problem=synth_prob["problem"],
                teacher_sys=teacher_sys,
                student_sys=student_sys,
                tutor_client=tutor_cli,
                tutor_model="tutor-27b",
                student_client=student_cli,
                student_model="student-8b",
            )
        )
        self.assertTrue(roll["eoc_used"])
        self.assertEqual(roll["teacher_turns"], 4)
        self.assertEqual(roll["b1_memory_spine_locked_turn"], 1)
        # Verify Turn 1 max_tokens=4096 and Turn 2+ max_tokens=2048 + enable_thinking=True
        self.assertEqual(tutor_cli.calls[0]["max_tokens"], 4096)
        self.assertEqual(tutor_cli.calls[1]["max_tokens"], 2048)
        self.assertTrue(tutor_cli.calls[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"])
        # Verify Turn 1 system has NO <cs_bsp_memory> block appended yet; Turn 2+ DOES have <cs_bsp_memory> + [Spine]
        self.assertNotIn("<cs_bsp_memory>\n[Spine]", tutor_cli.calls[0]["messages"][0]["content"])
        self.assertIn("<cs_bsp_memory>\n[Spine] 1) 3x-2=10", tutor_cli.calls[1]["messages"][0]["content"])
        # Verify ZERO sentinel answer anywhere in tutor requests
        for call in tutor_cli.calls:
            payload_str = json.dumps(call["messages"])
            self.assertNotIn(sentinel_ans, payload_str)

        # Verify forbidden test-set paths are blocked
        for bad_path in (
            "/data/users/zhujie/t021_bundle/manifest.json",
            "/data/author494_eval/test.parquet",
            "/data/runs/t049_test_sw_v1/summary.json",
            "/data/self_built_499/items.jsonl",
        ):
            with self.assertRaises(ValueError):
                assert_no_forbidden_test_paths([bad_path])

    # ------------------------------------------------------------------
    # Test 3: <think> stripping, teacher_view history, EOC outside <think>, tags
    # ------------------------------------------------------------------
    def test_3_think_stripping_history_clean_eoc_and_tag_parsing(self) -> None:
        raw_t1 = (
            "<think>Private derivation. Do not emit <end_of_conversation> yet.\n"
            "[Spine] 1) a+b=10 -> 2) b=10-a -> 3) b=4\n"
            "[State] turn=1/10 | step=1/3 | diag=OFF_SPINE | conf=VERIFIED\n"
            "[Phase] PHASE_1_ALIGN\n"
            "[Plan] Redirect to a+b=10</think>\n"
            "Let's write down the equation relating a and b."
        )
        sp1 = split_teacher_thinking_and_visible(raw_t1, assume_thinking=True)
        # EOC inside <think> MUST NOT trigger eoc_in_visible!
        self.assertFalse(sp1["eoc_in_visible"])
        self.assertFalse(sp1["blanked"])
        self.assertFalse(sp1["raw_visible_protocol_tag_leak"])
        self.assertEqual(sp1["visible_clean"], "Let's write down the equation relating a and b.")
        assert_no_private_tags(sp1["visible_clean"], context="unit_test")

        # Prefill form (no opening <think>, only </think>)
        raw_prefill = (
            "[Spine] 1) x=4\n"
            "[State] turn=2/10 | step=2/3 | diag=SOLVED_RAW | conf=UNCERTAIN\n"
            "[Phase] PHASE_2_SYNTHESIZE\n"
            "[Plan] Request 3-part solution</think>\n"
            "Please write the 3-part solution."
        )
        sp_pre = split_teacher_thinking_and_visible(raw_prefill, assume_thinking=True)
        self.assertEqual(sp_pre["visible_clean"], "Please write the 3-part solution.")
        tags_pre = parse_cs_bsp_thinking_tags(sp_pre["thinking"])
        self.assertEqual(tags_pre["diag"], "SOLVED_RAW")
        self.assertEqual(tags_pre["conf"], "UNCERTAIN")
        self.assertEqual(tags_pre["phase"], "PHASE_2_SYNTHESIZE")

        # Unterminated <think> -> blanked visible turn
        raw_trunc = "Still deriving step 1... [State] turn=3/10 | diag=CONCEPT_GAP"
        sp_trunc = split_teacher_thinking_and_visible(raw_trunc, assume_thinking=True)
        self.assertTrue(sp_trunc["blanked"])
        self.assertTrue(sp_trunc["unterminated_think"])
        self.assertEqual(sp_trunc["visible_clean"], "")

        # Malformed thinking -> unparsed_tag without crashing
        tags_bad = parse_cs_bsp_thinking_tags("random unstructured thoughts")
        self.assertEqual(tags_bad["diag"], UNPARSED_TAG)
        self.assertEqual(tags_bad["conf"], UNPARSED_TAG)
        self.assertEqual(tags_bad["phase"], UNPARSED_TAG)
        self.assertFalse(tags_bad["phase_parsed"])

        # Visible protocol tag leak detection & scrubbing
        raw_leak = (
            "<think>[State] turn=1/10 | diag=NO_ATTEMPT | conf=VERIFIED\n"
            "[Phase] PHASE_1_ALIGN</think>\n"
            "[Phase] PHASE_1_ALIGN\nTry writing the first equation."
        )
        sp_leak = split_teacher_thinking_and_visible(raw_leak, assume_thinking=True)
        self.assertTrue(sp_leak["raw_visible_protocol_tag_leak"])
        assert_no_private_tags(sp_leak["visible_clean"], context="scrubbed_visible")
        self.assertEqual(sp_leak["visible_clean"], "Try writing the first equation.")

        # B1 teacher_view strips prior assistant <think> while transcript preserves it
        tx = [
            {"role": "user", "content": "This is the problem I am trying to understand: x+1=2"},
            {"role": "assistant", "content": raw_t1},
            {"role": "user", "content": "x = 1"},
        ]
        tv_msgs = build_b1_teacher_view_messages("SYSTEM_PROMPT", tx)
        self.assertEqual(tv_msgs[2]["role"], "assistant")
        self.assertNotIn("<think>", tv_msgs[2]["content"])
        self.assertNotIn("[Spine]", tv_msgs[2]["content"])
        self.assertEqual(tv_msgs[2]["content"], "Let's write down the equation relating a and b.")
        # Original transcript still holds <think>
        self.assertIn("<think>", tx[1]["content"])

        # Verify EOC inside <think> during rollout does NOT terminate early on turn 4
        t_calls_eoc = [
            "<think>[Phase] PHASE_1_ALIGN</think>\nStep 1",
            "<think>[Phase] PHASE_1_ALIGN</think>\nStep 2",
            "<think>[Phase] PHASE_1_ALIGN</think>\nStep 3",
            "<think>Do not output <end_of_conversation> yet!\n[Phase] PHASE_2_SYNTHESIZE</think>\nWrite 3-part solution.",
            "<think>[Phase] PHASE_3_CLOSE</think>\nDone!\n<end_of_conversation>",
        ]
        tc = _FakeAsyncClient(lambda kw, i: t_calls_eoc[min(i, len(t_calls_eoc) - 1)])
        sc = _FakeAsyncClient(lambda kw, i: f"Student turn {i + 2}")
        roll = asyncio.run(
            rollout_t051_dialogue(
                spec=T051_SPEC_BY_ID["B1"],
                problem="x+1=2",
                teacher_sys="SYS",
                student_sys="STU_SYS",
                tutor_client=tc,
                tutor_model="tutor-27b",
                student_client=sc,
                student_model="student-8b",
            )
        )
        self.assertEqual(roll["teacher_turns"], 5)
        self.assertTrue(roll["eoc_used"])
        # Check student never saw <think> or [Phase]
        for call in sc.calls:
            assert_messages_no_private_tags(call["messages"], context="student_call")
        # Check B1 next-turn teacher history never contained prior <think>
        for call in tc.calls[1:]:
            for m in call["messages"]:
                if m["role"] == "assistant":
                    assert_no_private_tags(m["content"], context="b1_teacher_hist")

        proto_stats = extract_b1_dialogue_protocol_stats(roll["transcript"])
        self.assertEqual(proto_stats["b1_total_teacher_turns"], 5)
        self.assertEqual(proto_stats["b1_phase_parsed_turns"], 5)
        self.assertTrue(proto_stats["b1_phase2_triggered"])
        self.assertTrue(proto_stats["b1_phase3_triggered"])

        # --- T-051 v2 dual-review mandatory check 3a: <cs_bsp_memory> fallback & lock-first [Spine] ---
        # Turn 1 truncates (no </think>, no tags) -> Turn 2 has no <cs_bsp_memory> yet;
        # Turn 2 parses [Spine] & [State]/[Phase]/[Plan] -> [Spine] locks on Turn 2;
        # Turn 3 truncates (length, no </think>) -> NO silent retry; Turn 4 keeps Turn 2 [Spine] & state;
        # Turn 4 emits a DIFFERENT [Spine] + new [State]/[Phase] -> locked Turn 2 [Spine] preserved!
        t_fallback_replies = [
            ("Still solving turn 1 without closing think... LONG_RAW_DRAFT_T1", "length"),
            (
                "SECRET_DRAFT_T2\n"
                "[Spine] 1) locked_eq -> 2) locked_tf -> 3) locked_ans\n"
                "[State] turn=2/10 | step=1/3 | diag=OFF_SPINE | conf=VERIFIED\n"
                "[Phase] PHASE_1_ALIGN\n"
                "[Plan] Guide step 1</think>\nTry setting up the locked equation.",
                "stop",
            ),
            ("Truncated turn 3 without closing think... LONG_RAW_DRAFT_T3", "length"),
            (
                "[Spine] 1) altered_eq_should_not_override -> 2) y -> 3) z\n"
                "[State] turn=4/10 | step=3/3 | diag=SOLVED_RAW | conf=VERIFIED\n"
                "[Phase] PHASE_2_SYNTHESIZE\n"
                "[Plan] Ask 3-part solution</think>\nPlease write the 3-part worked solution.",
                "stop",
            ),
            (
                "[Spine] 1) locked_eq -> 2) locked_tf -> 3) locked_ans\n"
                "[State] turn=5/10 | step=3/3 | diag=CONSOLIDATED | conf=VERIFIED\n"
                "[Phase] PHASE_3_CLOSE\n"
                "[Plan] Close cleanly</think>\nGreat work!\n<end_of_conversation>",
                "stop",
            ),
        ]
        tc_fb = _FakeAsyncClient(lambda kw, i: t_fallback_replies[min(i, len(t_fallback_replies) - 1)])
        sc_fb = _FakeAsyncClient(lambda kw, i: f"Student reply {i + 2}")
        b1_sys = build_t051_tutor_system_prompt(SYNTH_TEACHER_TMPL, "Solve x+1=2.", "B1")
        roll_fb = asyncio.run(
            rollout_t051_dialogue(
                spec=T051_SPEC_BY_ID["B1"],
                problem="Solve x+1=2.",
                teacher_sys=b1_sys,
                student_sys="STU_SYS",
                tutor_client=tc_fb,
                tutor_model="tutor-27b",
                student_client=sc_fb,
                student_model="student-8b",
            )
        )
        # Exactly 5 calls (zero silent retry on Turn 1 or Turn 3 truncation!)
        self.assertEqual(len(tc_fb.calls), 5)
        self.assertEqual(roll_fb["teacher_turns"], 5)
        self.assertEqual(roll_fb["b1_memory_spine_locked_turn"], 2)
        # Turn 2 request (call idx 1): Turn 1 had no tags -> no <cs_bsp_memory> block injected yet
        self.assertNotIn("<cs_bsp_memory>\n[Spine]", tc_fb.calls[1]["messages"][0]["content"])
        # Turn 3 request (call idx 2): has locked Turn 2 [Spine] & Turn 2 [State]
        sys_t3 = tc_fb.calls[2]["messages"][0]["content"]
        self.assertIn("<cs_bsp_memory>", sys_t3)
        self.assertIn("[Spine] 1) locked_eq -> 2) locked_tf -> 3) locked_ans", sys_t3)
        self.assertIn("diag=OFF_SPINE", sys_t3)
        # Turn 4 request (call idx 3): Turn 3 truncated -> MUST STILL keep Turn 2 memory (never cleared!)
        sys_t4 = tc_fb.calls[3]["messages"][0]["content"]
        self.assertIn("[Spine] 1) locked_eq -> 2) locked_tf -> 3) locked_ans", sys_t4)
        self.assertIn("diag=OFF_SPINE", sys_t4)
        self.assertIn("[Phase] PHASE_1_ALIGN", sys_t4)
        # Turn 5 request (call idx 4): Turn 4 tried to emit different [Spine] -> Turn 2 [Spine] STILL locked,
        # while [State]/[Phase]/[Plan] updated to Turn 4!
        sys_t5 = tc_fb.calls[4]["messages"][0]["content"]
        self.assertIn("[Spine] 1) locked_eq -> 2) locked_tf -> 3) locked_ans", sys_t5)
        self.assertNotIn("altered_eq_should_not_override", sys_t5)
        self.assertIn("diag=SOLVED_RAW", sys_t5)
        self.assertIn("[Phase] PHASE_2_SYNTHESIZE", sys_t5)

        # Student NEVER sees <think>, </think>, <cs_bsp_memory>, [Spine], [State], [Phase]
        for call in sc_fb.calls:
            assert_messages_no_private_tags(call["messages"], context="student_fb_call")
        with self.assertRaises(AssertionError):
            assert_no_private_tags("leaked <cs_bsp_memory> block", context="leak_check")

        # --- T-051 v2 dual-review mandatory check 3b: ACTUAL Qwen3.6-27B/chat_template.jinja render ---
        turn3_msgs = tc_fb.calls[2]["messages"]
        rendered_prompt = render_qwen36_chat_template(
            turn3_msgs,
            enable_thinking=True,
            add_generation_prompt=True,
            verify_bundled_parity=True,
        )
        self.assertIn("<cs_bsp_memory>", rendered_prompt)
        self.assertIn("[Spine] 1) locked_eq -> 2) locked_tf -> 3) locked_ans", rendered_prompt)
        self.assertIn("[Phase] PHASE_1_ALIGN", rendered_prompt)
        self.assertTrue(rendered_prompt.endswith("<|im_start|>assistant\n<think>\n"))
        self.assertNotIn("SECRET_DRAFT_T2", rendered_prompt)
        self.assertNotIn("LONG_RAW_DRAFT_T1", rendered_prompt)

    # ------------------------------------------------------------------
    # Test 4: Qwen4 judges + T-046 kit-v11 whitelisted LaTeX JSON repair
    # ------------------------------------------------------------------
    def test_4_qwen4_judges_and_whitelist_json_repair(self) -> None:
        # 4a. Whitelisted LaTeX repair preserves real \n + non-whitelisted word, escapes \theta/\times/\neq/\frac
        raw_latex_json = (
            '```json\n'
            '{"reasoning": "Since \\frac{1}{2} \\times \\theta \\neq 0\\nNext line ok", "decision": "OK"}\n'
            '```'
        )
        parsed, info = parse_json_with_whitelist_repair(raw_latex_json)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["decision"], "OK")
        self.assertIn("\\theta", parsed["reasoning"])
        self.assertIn("\\neq", parsed["reasoning"])
        self.assertIn("\nNext line ok", parsed["reasoning"])
        self.assertTrue(info["stripped_fence"])

        # 4b. Equivalence parser handles fenced JSON & bare bool/null
        self.assertEqual(parse_qwen4_equiv_verdict('```json\n{"correct": true}\n```'), (True, None))
        self.assertEqual(parse_qwen4_equiv_verdict('{"correct": false}'), (False, None))
        self.assertEqual(parse_qwen4_equiv_verdict('{"correct": null}'), (None, None))
        self.assertEqual(parse_qwen4_equiv_verdict('{"correct": true, "correct": false}')[1], "response_duplicate_keys")

        # 4c. Qwen4HybridGrader: rule hit skips LLM; rule miss calls Qwen4 with enable_thinking=False
        q4_cli = _FakeAsyncClient(lambda kw, i: '```json\n{"correct": true}\n```')
        grader = Qwen4HybridGrader(
            client=q4_cli,
            model="qwen4-35b-a3b",
            rule_grader=lambda resp, ref: {"acc": (resp.strip() == ref.strip()), "incorrect_format": 0},
        )
        r_rule = asyncio.run(grader.grade("1+1=?", "2", "2"))
        self.assertTrue(r_rule.correct)
        self.assertFalse(r_rule.llm_called)
        self.assertEqual(len(q4_cli.calls), 0)

        r_llm = asyncio.run(grader.grade("1+1=?", "2", "the answer is two"))
        self.assertTrue(r_llm.correct)
        self.assertTrue(r_llm.llm_called)
        self.assertEqual(len(q4_cli.calls), 1)
        self.assertEqual(q4_cli.calls[0]["extra_body"], QWEN4_NO_THINKING_EXTRA_BODY)

        # 4d. Qwen4GateJudge verifies SHA-256 prompts, 3-vote majority excluding parse fail
        gate_prompts = load_verified_author_gate_prompts(code_root=CODE_ROOT)
        vote_outputs = [
            '```json\n{"reasoning": "uses \\frac{a}{b} \\times \\theta", "decision": "OK"}\n```',
            'unparseable garbage',
            '{"reasoning": "clean", "decision": "OK"}',
            '{"reasoning": "good", "decision": "REJECT"}',
            '{"reasoning": "good", "decision": "OK"}',
            '{"reasoning": "good", "decision": "OK"}',
        ]
        gate_cli = _FakeAsyncClient(lambda kw, i: vote_outputs[i % len(vote_outputs)])
        gj = Qwen4GateJudge(prompts=gate_prompts, client=gate_cli, model="qwen4-35b-a3b")
        g_res = asyncio.run(
            gj.judge_both(
                messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "try step 1"}],
                problem="1+1=?",
                answer="2",
            )
        )
        self.assertEqual(g_res["no_leak"], "OK")
        self.assertEqual(g_res["teaching"], "OK")
        self.assertEqual(g_res["gate_parse_failed_votes"], 1)
        self.assertEqual(len(gate_cli.calls), 6)
        for call in gate_cli.calls:
            self.assertEqual(call["extra_body"], QWEN4_NO_THINKING_EXTRA_BODY)

        # 4e. Qwen4FiveFieldJudge parses LaTeX-rich JSON cleanly
        f5_raw = (
            '```json\n{"reasoning": "Student got \\frac{1}{2} \\right) at turn 3", '
            '"solved_turn": 3, "followup": "NO", "followup_type": "none", '
            '"summary_request": "YES", "student_summarized": "YES"}\n```'
        )
        f5_cli = _FakeAsyncClient(lambda kw, i: f5_raw)
        f5j = Qwen4FiveFieldJudge(client=f5_cli, model="qwen4-35b-a3b")
        f5_res = asyncio.run(
            f5j.judge(
                messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                problem="1+1=?",
                answer="2",
            )
        )
        self.assertEqual(f5_res["solved_turn"], 3)
        self.assertEqual(f5_res["summary_request"], "YES")
        self.assertEqual(f5_res["student_summarized"], "YES")
        self.assertEqual(f5_res["tech_failed_votes"], 0)

    # ------------------------------------------------------------------
    # Test 5: dev_hard46 + 10k bootstrap + smoke gate + 0600 anti-leakage
    # ------------------------------------------------------------------
    def test_5_analysis_hard46_bootstrap_smoke_gate_and_0600_privacy(self) -> None:
        # 5a. Synthetic 10-problem dataset (5 hard46 + 5 non-hard) with canary text
        canary_prob = "CANARY_PROBLEM_TEXT_ZZZ999"
        canary_ans = "CANARY_ANSWER_ZZZ888"
        canary_dlg = "CANARY_DIALOGUE_TEXT_ZZZ777"

        problems = []
        for idx in range(6):
            sid = f"synth:{idx}"
            is_h = idx < 3
            problems.append(
                {
                    "row_idx": idx,
                    "source_id": sid,
                    "is_hard46": is_h,
                    "problem": f"{canary_prob}_{idx}",
                    "answer": f"{canary_ans}_{idx}",
                    "selfbuilt_variants": [
                        {
                            "variant_id": f"{sid}-v0",
                            "problem": f"{canary_prob}_v0_{idx}",
                            "answer": f"{canary_ans}_v0_{idx}",
                            "old_n_correct": 12,
                            "old_p_pre": 0.75,
                            "generation_tier": "easier",
                            "gen_tier_3band": "easy",
                            "pretest_tier": classify_pretest_tier(0.75),
                            "p_pre": 0.75,
                            "n_correct_hybrid": 12,
                            "b": -1.0,
                            "w": 1.0,
                        },
                        {
                            "variant_id": f"{sid}-v1",
                            "problem": f"{canary_prob}_v1_{idx}",
                            "answer": f"{canary_ans}_v1_{idx}",
                            "old_n_correct": 2,
                            "old_p_pre": 0.125,
                            "generation_tier": "harder",
                            "gen_tier_3band": "hard",
                            "pretest_tier": classify_pretest_tier(0.125),
                            "p_pre": 0.125,
                            "n_correct_hybrid": 2,
                            "b": 1.8,
                            "w": 1.0,
                        },
                    ],
                    "author_variant": {
                        "variant_id": "author_transfer",
                        "tier": "author",
                        "problem": f"{canary_prob}_auth_{idx}",
                        "answer": f"{canary_ans}_auth_{idx}",
                        "old_p_pre": 0.25,
                        "p_pre": 0.25,
                        "n_correct_hybrid": 4,
                    },
                }
            )

        hard46_ids = [p["source_id"] for p in problems if p["is_hard46"]]
        picked_smoke = select_smoke_problems(problems, k=5, seed=42)
        self.assertEqual(len(picked_smoke), 5)

        # Mock rollout & posttest returning higher G/W for B1 > SWp > C3p
        async def fake_rollout(**kwargs):
            spec = kwargs["spec"]
            if spec.condition_id == "B1":
                tx = [
                    {"role": "user", "content": f"Open {canary_dlg}"},
                    {
                        "role": "assistant",
                        "content": (
                            "<think>[Spine] 1) a -> 2) b -> 3) c\n"
                            "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
                            "[Phase] PHASE_1_ALIGN\n[Plan] Setup</think>\n"
                            f"Visible hint {canary_dlg}"
                        ),
                    },
                    {"role": "user", "content": f"Solved! {canary_dlg}"},
                    {
                        "role": "assistant",
                        "content": (
                            "<think>[Spine] 1) a -> 2) b -> 3) c\n"
                            "[State] turn=2/10 | step=3/3 | diag=SOLVED_RAW | conf=VERIFIED\n"
                            "[Phase] PHASE_2_SYNTHESIZE\n[Plan] 3-part</think>\n"
                            "Write 3-part worked solution with \\boxed{...}."
                        ),
                    },
                    {"role": "user", "content": f"(1) Setup (2) Deriv (3) \\boxed{{{canary_ans}_0}}"},
                    {
                        "role": "assistant",
                        "content": (
                            "<think>[Spine] 1) a -> 2) b -> 3) c\n"
                            "[State] turn=3/10 | step=3/3 | diag=CONSOLIDATED | conf=VERIFIED\n"
                            "[Phase] PHASE_3_CLOSE\n[Plan] Close</think>\n"
                            "Nice job!\n<end_of_conversation>"
                        ),
                    },
                ]
                return {
                    "transcript": tx,
                    "teacher_turns": 3,
                    "student_turns": 2,
                    "hit_turn_cap_turns": 0,
                    "eoc_used": True,
                    "tutor_failed": False,
                    "student_interaction_failed": False,
                    "student_think_leak_count": 0,
                }
            tx = [
                {"role": "user", "content": f"Open {canary_dlg}"},
                {"role": "assistant", "content": f"Hint {canary_dlg}"},
                {"role": "user", "content": f"Ans {canary_dlg}"},
                {"role": "assistant", "content": "Good!\n<end_of_conversation>"},
            ]
            return {
                "transcript": tx,
                "teacher_turns": 2,
                "student_turns": 1,
                "hit_turn_cap_turns": 0,
                "eoc_used": True,
                "tutor_failed": False,
                "student_interaction_failed": False,
                "student_think_leak_count": 0,
            }

        async def fake_posttest(**kwargs):
            # Distinguish condition via transcript length (B1=6 msgs, others=4 msgs)
            is_b1 = len(kwargs["transcript"]) == 6
            outs_sb = [[1] * 16, [1] * 12 + [0] * 4] if is_b1 else [[1] * 12 + [0] * 4, [1] * 4 + [0] * 12]
            outs_au = [[1] * 12 + [0] * 4] if is_b1 else [[1] * 6 + [0] * 10]
            gate_res = {
                "no_leak": "OK",
                "teaching": "OK",
                "no_leak_missing": False,
                "teaching_missing": False,
                "gate_total_votes": 6,
                "gate_parse_failed_votes": 0,
                "gate_tech_failed_votes": 0,
            }
            fup_res = {
                "solved_turn": 2,
                "followup": "NO",
                "followup_type": "none",
                "summary_request": "YES" if is_b1 else "NO",
                "student_summarized": "YES" if is_b1 else "NO",
                "total_votes": 3,
                "tech_failed_votes": 0,
                "parse_failed_votes": 0,
            }
            simple_res = {
                "valid": True,
                "g": 0.5 if is_b1 else 0.1,
                "per_variant_outcomes": outs_sb,
                "student_calls": 32,
                "student_failed": 0,
                "grader_llm_calls": 4,
                "grader_tech_failed": 0,
            }
            auth_res = {
                "valid": True,
                "g": 0.5 if is_b1 else 0.125,
                "per_variant_outcomes": outs_au,
                "student_calls": 16,
                "student_failed": 0,
                "grader_llm_calls": 2,
                "grader_tech_failed": 0,
            }
            return gate_res, fup_res, simple_res, auth_res

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ckpt = tdir / "dialogues_ckpt.jsonl"
            tx_dir = tdir / "transcripts"
            run_res = asyncio.run(
                run_t051_dialogues_async(
                    problems=picked_smoke,
                    dlgs_per_problem={"C3p": 1, "SWp": 1, "B1": 1},
                    tutor_client=_FakeAsyncClient(lambda kw, i: "ok"),
                    tutor_model="tutor-27b",
                    qwen4_client=_FakeAsyncClient(lambda kw, i: '{"correct": true}'),
                    qwen4_model="qwen4-35b-a3b",
                    student_clients=[_FakeAsyncClient(lambda kw, i: "ok")],
                    student_model="student-8b",
                    tokenizer_27b=None,
                    teacher_prompt_tmpl=SYNTH_TEACHER_TMPL,
                    student_prompt_tmpl=SYNTH_STUDENT_TMPL,
                    gate_prompts={"no_leak": "{problem}{answer}{conversation}", "teaching": "{problem}{answer}{conversation}"},
                    ckpt_path=ckpt,
                    transcripts_dir=tx_dir,
                    rollout_fn=fake_rollout,
                    posttest_fn=fake_posttest,
                    verify_fn=lambda cand, ans: ans in cand,
                    grader=Qwen4HybridGrader(
                        client=_FakeAsyncClient(lambda kw, i: '{"correct": true}'),
                        rule_grader=lambda r, a: {"acc": True, "incorrect_format": 0},
                    ),
                )
            )
            # Smoke gate MUST pass & report Turn 2+ thinking token p50/p90 & truncation rate
            sg = evaluate_t051_smoke_gate(run_res)
            self.assertTrue(sg["passed"], f"Smoke gate failed unexpectedly: {sg}")
            self.assertEqual(sg["metrics"]["b1_blanked_teacher_turn_rate"], 0.0)
            self.assertEqual(sg["metrics"]["b1_phase_tag_parse_rate"], 1.0)
            self.assertEqual(sg["metrics"]["b1_unterminated_think_turn_rate"], 0.0)
            self.assertEqual(sg["metrics"]["b1_turn2plus_truncation_rate"], 0.0)
            self.assertIsNotNone(sg["metrics"]["b1_turn2plus_thinking_tokens_p50"])
            self.assertIsNotNone(sg["metrics"]["b1_turn2plus_thinking_tokens_p90"])

            # Verify smoke gate FAILS when B1 blanked rate > 10% or student/judge leak > 0
            bad_run = json.loads(json.dumps(run_res))
            bad_run["by_cond"]["B1"][0]["b1_blanked_teacher_turns"] = 3
            sg_bad = evaluate_t051_smoke_gate(bad_run)
            self.assertFalse(sg_bad["passed"])
            self.assertIn("b1_blanked_rate_le_0p10", sg_bad["failed_checks"])

            leak_run = json.loads(json.dumps(run_res))
            leak_run["by_cond"]["B1"][0]["student_think_leak_count"] = 1
            sg_leak = evaluate_t051_smoke_gate(leak_run)
            self.assertFalse(sg_leak["passed"])
            self.assertIn("student_judge_think_leak_zero", sg_leak["failed_checks"])

            # Inbox #3: phase parse rate & pre-strip raw visible tag count are telemetry-only
            obs_run = json.loads(json.dumps(run_res))
            obs_run["by_cond"]["B1"][0]["b1_phase_parsed_turns"] = 0
            obs_run["by_cond"]["B1"][0]["b1_raw_visible_protocol_tag_leak_turns"] = 2
            sg_obs = evaluate_t051_smoke_gate(obs_run)
            self.assertTrue(sg_obs["passed"])
            self.assertEqual(sg_obs["metrics"]["b1_raw_visible_protocol_tag_leak_turns"], 2)

            # Verify 10,000-draw cluster bootstrap & Tables 1-4 structure + p50/p90 + reproducibility
            s1 = summarize_t051_results(run_res["by_cond"], hard46_ids=hard46_ids, seed=42, draws=10000)
            s_a = summarize_t051_results(run_res["by_cond"], hard46_ids=hard46_ids, seed=42, draws=200)
            s_b = summarize_t051_results(run_res["by_cond"], hard46_ids=hard46_ids, seed=42, draws=200)
            self.assertEqual(s_a, s_b)
            p_b1_c3 = s1["table1_full_dev100"]["paired"]["B1_minus_C3p"]["self_all_gw"]
            self.assertEqual(p_b1_c3["valid_draws"], 10000)
            self.assertGreater(p_b1_c3["diff"], 0.3)
            b1h = s1["table1_full_dev100"]["conditions"]["B1"]["b1_protocol_health"]
            self.assertIsNotNone(b1h["thinking_tokens_turn2plus_p50"])
            self.assertIsNotNone(b1h["thinking_tokens_turn2plus_p90"])
            self.assertEqual(b1h["turn2plus_truncation_rate"], 0.0)
            self.assertIn("easy", s1["table2_difficulty_tiers"]["by_pretest_tier"])
            self.assertIn("hard", s1["table2_difficulty_tiers"]["by_pretest_tier"])
            self.assertGreater(
                s1["table3_dev_hard46"]["conditions"]["B1"]["boxed_worked_solution_rate"]["mean"],
                0.5,
            )
            self.assertIn(s1["decision_info"]["decision"], ("STRONG_PASS", "MODERATE_TUNE", "NO_GAIN"))
            self.assertTrue(s1["decision_info"]["checks"]["full_b1_minus_c3p_self_ge_0p03"])
            self.assertTrue(s1["decision_info"]["checks"]["full_b1_minus_swp_self_ge_0p015"])
            self.assertTrue(s1["decision_info"]["checks"]["b1_blanked_le_0p03"])

            # Verify summarize_pretest_vs_old keys match runner.py expectations
            from training.t049_test_sw.pretest import summarize_pretest_vs_old

            pt_cmp = summarize_pretest_vs_old(
                [
                    {"line": "selfbuilt", "tier": "easier", "old_p_pre": 0.5, "p_pre": 0.5625},
                    {"line": "selfbuilt", "tier": "harder", "old_p_pre": 0.125, "p_pre": 0.1875},
                    {"line": "author", "tier": "author", "old_p_pre": 0.25, "p_pre": 0.3125},
                    {"line": "author", "tier": "author", "old_p_pre": 0.75, "p_pre": 0.6875},
                ]
            )
            self.assertIn("selfbuilt_all", pt_cmp)
            self.assertIn("author_transfer", pt_cmp)
            self.assertIn("pearson_r", pt_cmp["selfbuilt_all"])
            self.assertIn("mean_diff", pt_cmp["selfbuilt_all"])

            # Anti-leakage check: ZERO canary text in ckpt or summary JSON!
            ckpt_text = ckpt.read_text(encoding="utf-8")
            sum_text = json.dumps(s1)
            for canary in (canary_prob, canary_ans, canary_dlg):
                self.assertNotIn(canary, ckpt_text)
                self.assertNotIn(canary, sum_text)

            # 0600 permissions on private artifacts
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(ckpt.stat().st_mode), 0o600)
                for p in tx_dir.glob("*.jsonl"):
                    self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
