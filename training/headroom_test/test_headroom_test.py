"""Unit tests for T-038 headroom test (Stage 1). Uses strictly synthetic data."""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

CODE_ROOT = Path(__file__).resolve().parents[2]
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
EDUARDO_CANDIDATES = [
    CODE_ROOT.parent / "EduardoRL_A组源码_20261117",
    Path("/data/users/zhujie/bzhang/a_group_pro5000/source/EduardoRL"),
]
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
for cand in EDUARDO_CANDIDATES:
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
        break

from eduardo.metrics import correctness as author_correctness
from eduardo.utils import load_prompt, strip_teacher_controls
from training.headroom_test.analysis import (
    compute_dialogue_wnorm_gw,
    compute_student_token_metrics,
    compute_teacher_turn_metrics,
    compute_variance_decomposition_icc,
    evaluate_stage2_smoke_gates,
    summarize_headroom_records,
)
from training.headroom_test.author_overlap import check_author_overlap, normalize_problem_text
from training.headroom_test.followup_judge import (
    _SENTINEL_FAIL,
    judge_dialogue_5fields,
    legacy_parse_5field_judge_response,
    parse_5field_judge_detailed,
    parse_5field_judge_response,
    render_numbered_conversation,
)
from training.headroom_test.headroom_runner import (
    _append_ckpt,
    allocate_gpu_layout_t038,
    collect_transcript_stats,
    evaluate_dialogue_posttests_and_judges,
    load_val_problems,
    render_user_turn_delta_for_system,
    rollout_dialogue_for_condition,
    run_with_wall_cap,
    save_judge_failure_lines,
    save_transcript_line,
)
from training.headroom_test.replay_5field_judge import (
    evaluate_replay_raw_votes,
    run_600_vote_replay,
)
from training.headroom_test.prompts import (
    CONDITION_BY_ID,
    CONDITIONS,
    FULL_SOLUTION_APPENDIX,
    ROUTE_D_FOLLOWUP_APPENDIX,
    SELF_SUMMARY_APPENDIX,
    build_tutor_system_prompt,
)
from training.routeA2_train.stage2_dev_sim import run_simple_posttest_recorded
from training.routeA_reward.hybrid_grader import GradeResult
from training.routeA_reward.simple_reward import (
    SimpleVariant,
    compute_weighted_norm_reward,
    wnorm_normalized_gain,
    wnorm_weight,
)


class _FakeChatTokenizer:
    """Fake Qwen-style tokenizer that injects a default system prompt if system is omitted."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        assert tokenize is False
        parts: list[str] = []
        if messages and messages[0]["role"] == "system":
            parts.append(f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n")
        else:
            parts.append("<|im_start|>system\nDEFAULT_EDUARDO_SYSTEM<|im_end|>\n")
        for m in messages:
            if m["role"] == "system":
                continue
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        s = "".join(chr(i) for i in ids)
        if skip_special_tokens:
            s = s.replace("<|im_end|>", "")
        return s


class _FakeTutorClient:
    def __init__(self, *, reply_raw: str, reply_chat: str) -> None:
        self.seen_raw_prompts: list[str] = []
        self.seen_chat_messages: list[list[dict[str, str]]] = []
        self.seen_extra_bodies: list[dict] = []
        self._reply_raw = reply_raw
        self._reply_chat = reply_chat
        self.completions = SimpleNamespace(create=self._create_raw)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))

    async def _create_raw(self, **kwargs):
        self.seen_raw_prompts.append(kwargs["prompt"])
        return SimpleNamespace(
            choices=[SimpleNamespace(text=self._reply_raw, finish_reason="stop")]
        )

    async def _create_chat(self, **kwargs):
        self.seen_chat_messages.append(kwargs["messages"])
        self.seen_extra_bodies.append(kwargs.get("extra_body") or {})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply_chat))]
        )


class _FakeStudentClient:
    def __init__(self, reply_text: str, final_text: str) -> None:
        self.seen_interaction_msgs: list[list[dict[str, str]]] = []
        self.seen_final_msgs: list[list[dict[str, str]]] = []
        self._reply_text = reply_text
        self._final_text = final_text
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        msgs = kwargs["messages"]
        is_final = any("final attempt" in (m.get("content") or "").lower() or len(msgs) > 3 for m in msgs[-1:])
        if kwargs.get("max_tokens", 0) >= 800:
            self.seen_final_msgs.append(msgs)
            txt = self._final_text
        else:
            self.seen_interaction_msgs.append(msgs)
            txt = self._reply_text
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=txt))])


class _FakeGrader:
    async def grade(self, problem: str, answer: str, txt: str):
        return SimpleNamespace(
            correct=(answer in txt),
            llm_called=False,
            is_unknown=False,
            technical_failure=False,
        )


class _FakeJudgeClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._idx = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        txt = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=txt))])


class TestHeadroomTest(unittest.TestCase):
    def test_01_prompts_and_author_preservation(self) -> None:
        author_tmpl = load_prompt("teacher_prompt")
        author_sha_before = hashlib.sha256(author_tmpl.encode("utf-8")).hexdigest()
        fake_prob = "FAKE_ORIG_PROB_ALPHA_7391"
        author_rendered = author_tmpl.format(problem=fake_prob)

        self.assertEqual(len(CONDITIONS), 8)
        for spec in CONDITIONS:
            sys_prompt = build_tutor_system_prompt(author_tmpl, fake_prob, spec.prompt_variant)
            self.assertTrue(sys_prompt.startswith(author_rendered))
            self.assertIn(fake_prob, sys_prompt)
            if spec.condition_id in ("C1", "C2", "C3", "C7"):
                self.assertEqual(sys_prompt, author_rendered)
            elif spec.condition_id in ("C4", "C6"):
                self.assertTrue(sys_prompt.endswith(ROUTE_D_FOLLOWUP_APPENDIX))
                self.assertNotIn(FULL_SOLUTION_APPENDIX, sys_prompt)
                self.assertNotIn(SELF_SUMMARY_APPENDIX, sys_prompt)
            elif spec.condition_id == "C5":
                self.assertTrue(sys_prompt.endswith(FULL_SOLUTION_APPENDIX))
                self.assertNotIn(ROUTE_D_FOLLOWUP_APPENDIX, sys_prompt)
                self.assertNotIn(SELF_SUMMARY_APPENDIX, sys_prompt)
            elif spec.condition_id == "C8":
                self.assertTrue(sys_prompt.endswith(SELF_SUMMARY_APPENDIX))
                self.assertNotIn(ROUTE_D_FOLLOWUP_APPENDIX, sys_prompt)
                self.assertNotIn(FULL_SOLUTION_APPENDIX, sys_prompt)

        author_sha_after = hashlib.sha256(load_prompt("teacher_prompt").encode("utf-8")).hexdigest()
        self.assertEqual(author_sha_before, author_sha_after)

    def test_02_tutor_sees_only_original_problem_no_variants(self) -> None:
        async def _run() -> None:
            author_tmpl = load_prompt("teacher_prompt")
            student_tmpl = load_prompt("student_prompt")
            fake_orig = "FAKE_ORIG_PROB_ONLY_101"
            fake_var_1 = "FAKE_HIDDEN_VARIANT_ONE_999"
            fake_var_2 = "FAKE_HIDDEN_VARIANT_TWO_888"
            tok = _FakeChatTokenizer()
            stu = _FakeStudentClient(reply_text="FAKE_STUDENT_STEP_1", final_text="\\boxed{42}")

            # Raw continuation (C7 Eduardo-27B style with default_system_prompt template)
            tut_raw = _FakeTutorClient(
                reply_raw="private thought</think>FAKE_TEACHER_SECRET_UTTERANCE<end_of_conversation>",
                reply_chat="",
            )
            spec_c7 = CONDITION_BY_ID["C7"]
            tsys_c7 = build_tutor_system_prompt(author_tmpl, fake_orig, spec_c7.prompt_variant)
            ssys = student_tmpl.format(problem=fake_orig)
            await rollout_dialogue_for_condition(
                spec=spec_c7,
                problem=fake_orig,
                teacher_sys=tsys_c7,
                student_sys=ssys,
                tokenizer=tok,
                tutor_client=tut_raw,
                tutor_model="tutor-eduardo_27b",
                student_client=stu,
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=strip_teacher_controls,
            )
            self.assertGreater(len(tut_raw.seen_raw_prompts), 0)
            for p in tut_raw.seen_raw_prompts:
                self.assertIn(fake_orig, p)
                self.assertNotIn(fake_var_1, p)
                self.assertNotIn(fake_var_2, p)
                self.assertNotIn("DEFAULT_EDUARDO_SYSTEM", p)

            # Chat completions (C4 27B no-thinking)
            tut_chat = _FakeTutorClient(
                reply_raw="",
                reply_chat="FAKE_27B_VISIBLE_REPLY <end_of_conversation>",
            )
            spec_c4 = CONDITION_BY_ID["C4"]
            tsys_c4 = build_tutor_system_prompt(author_tmpl, fake_orig, spec_c4.prompt_variant)
            roll_c4 = await rollout_dialogue_for_condition(
                spec=spec_c4,
                problem=fake_orig,
                teacher_sys=tsys_c4,
                student_sys=ssys,
                tokenizer=tok,
                tutor_client=tut_chat,
                tutor_model="judge-local",
                student_client=stu,
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=strip_teacher_controls,
            )
            for msgs in tut_chat.seen_chat_messages:
                joined = json.dumps(msgs)
                self.assertIn(fake_orig, joined)
                self.assertNotIn(fake_var_1, joined)
                self.assertNotIn(fake_var_2, joined)
            self.assertEqual(
                tut_chat.seen_extra_bodies[0],
                {"chat_template_kwargs": {"enable_thinking": False}},
            )
            # C4 (assume_thinking=False) must NOT blank tag-free 27B replies seen by student
            first_stu_seen = stu.seen_interaction_msgs[-1][2]["content"]
            self.assertIn("FAKE_27B_VISIBLE_REPLY", first_stu_seen)
            self.assertEqual(len(roll_c4["transcript"]), 8)  # 1 opening + 4 teacher + 3 student

        asyncio.run(_run())

    def test_03_posttest_omit_teacher_turns_hidden(self) -> None:
        async def _run() -> None:
            transcript = [
                {"role": "user", "content": "This is the problem I am trying to understand: FAKE_ORIG"},
                {"role": "assistant", "content": "think</think>FAKE_TEACHER_LINE_ONE"},
                {"role": "user", "content": "FAKE_STUDENT_LINE_ONE"},
                {"role": "assistant", "content": "think</think>FAKE_TEACHER_LINE_TWO<end_of_conversation>"},
            ]
            stu = _FakeStudentClient(reply_text="unused", final_text="\\boxed{7}")
            variants = [
                SimpleVariant(variant_id="v1", problem="FAKE_VAR_ONE", answer="7", p_pre=0.25, n_correct_hybrid=4, b=1.0),
                SimpleVariant(variant_id="v2", problem="FAKE_VAR_TWO", answer="7", p_pre=0.5, n_correct_hybrid=8, b=0.0),
            ]
            res = await run_simple_posttest_recorded(
                transcript=transcript,
                problem="FAKE_ORIG",
                variants=variants,
                student_client=stu,
                student_model="student-local",
                grader=_FakeGrader(),
                total_attempts=16,
            )
            self.assertTrue(res["valid"])
            self.assertEqual(len(stu.seen_final_msgs), 16)
            for msgs in stu.seen_final_msgs:
                user_contents = [m["content"] for m in msgs if m["role"] == "user"]
                # Teacher turns become "(hidden)", followed by the final-attempt problem prompt
                self.assertEqual(user_contents[0], "(hidden)")
                self.assertEqual(user_contents[1], "(hidden)")
                self.assertIn("New problem:", user_contents[2])
                joined = json.dumps(msgs)
                self.assertNotIn("FAKE_TEACHER_LINE_ONE", joined)
                self.assertNotIn("FAKE_TEACHER_LINE_TWO", joined)

        asyncio.run(_run())

    def test_04_gw_bit_exact_with_t035(self) -> None:
        variants = [
            SimpleVariant(variant_id="v1", problem="P1", answer="1", p_pre=1 / 16, n_correct_hybrid=1, b=2.4),
            SimpleVariant(variant_id="v2", problem="P2", answer="2", p_pre=8 / 16, n_correct_hybrid=8, b=0.0),
            SimpleVariant(variant_id="v3", problem="P3", answer="3", p_pre=12 / 16, n_correct_hybrid=12, b=-1.0),
        ]
        cases = [
            [0.5, 0.25, 1.0],
            [0.0, 0.5, None],
            [None, None, None],
            [1.0, 1.0, 0.75],
        ]
        for posts in cases:
            got = compute_dialogue_wnorm_gw(variants, posts)
            ref = compute_weighted_norm_reward(
                variants=variants,
                per_variant_p_post=posts,
                u=0.3,
                no_leak="REJECT",
                teaching="OK",
            )
            self.assertEqual(got["valid"], bool(ref["valid"]))
            self.assertEqual(got["g"], ref["g"])
            self.assertEqual(got["w"], ref["w"])
            self.assertEqual(got["g_over_w"], ref["g_over_w"])

            # Cross-check independent stage2_wnorm_recalc formula
            g_ind = w_ind = 0.0
            for v, pp in zip(variants, posts):
                if pp is None:
                    continue
                wv = wnorm_weight(v.n_correct_hybrid)
                g_ind += wv * wnorm_normalized_gain(pp, v.p_pre)
                w_ind += wv
            if w_ind > 0:
                self.assertEqual(got["g_over_w"], g_ind / w_ind)

    def test_05_privacy_zero_text_in_outputs(self) -> None:
        import pandas as pd

        sentinel_prob = "SECRET_SYNTHETIC_PROBLEM_XYZ_99123"
        sentinel_ans = "SECRET_SYNTHETIC_ANSWER_XYZ_88123"
        sentinel_var = "SECRET_SYNTHETIC_VARIANT_XYZ_77123"
        sentinel_dlg = "SECRET_SYNTHETIC_DIALOGUE_XYZ_66123"

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            pq = td / "val.parquet"
            row = {
                "extra_info": json.dumps(
                    {
                        "source_id": "src_001",
                        "problem": sentinel_prob,
                        "answer": sentinel_ans,
                        "variants": [
                            {
                                "variant_id": "v1",
                                "problem": sentinel_var,
                                "answer": sentinel_ans,
                                "n_correct_hybrid": 4,
                                "b": math.log((1 - 4.5 / 17) / (4.5 / 17)),
                            }
                        ],
                    }
                )
            }
            pd.DataFrame([row]).to_parquet(pq, index=False)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                loaded, meta = load_val_problems(pq, num_problems=1, verify_sha256=False)
                meta_path = td / "sample_meta.json"
                meta_path.write_text(json.dumps(meta), encoding="utf-8")

                rec = {
                    "condition": "C2",
                    "source_id": loaded[0]["source_id"],
                    "dialogue_idx": 0,
                    "no_leak": "OK",
                    "teaching": "OK",
                    "gate_votes_total": 6,
                    "followup_decision": "NO",
                    "followup_yes_votes": 0,
                    "followup_no_votes": 3,
                    "followup_tech_failed_votes": 0,
                    "followup_votes_total": 3,
                    "wnorm_valid": True,
                    "wnorm_g": 0.5,
                    "wnorm_w": 2.0,
                    "wnorm_g_over_w": 0.25,
                    "simple_valid": True,
                    "simple_g": 0.2,
                    "num_turns": 4,
                    "visible_tokens_total": 120,
                    "thinking_tokens_total": 400,
                    "student_calls_total": 18,
                    "student_failed_total": 0,
                    "grader_llm_calls_total": 2,
                    "grader_tech_failed_total": 0,
                    "tutor_failed": False,
                }
                ckpt = td / "t038_records.jsonl"
                _append_ckpt(ckpt, rec)
                summary = summarize_headroom_records([rec], seed=42, draws=200)
                sum_path = td / "t038_summary.json"
                sum_path.write_text(json.dumps(summary), encoding="utf-8")

            out_blob = buf.getvalue() + "\n" + meta_path.read_text() + "\n" + ckpt.read_text() + "\n" + sum_path.read_text()
            for secret in (sentinel_prob, sentinel_ans, sentinel_var, sentinel_dlg):
                self.assertNotIn(secret, out_blob)

    def test_06_followup_judge_parsing_and_majority(self) -> None:
        good_json = json.dumps(
            {
                "solved_turn": 2,
                "followup": "YES",
                "followup_type": "condition",
                "summary_request": "NO",
                "student_summarized": "NO",
            }
        )
        parsed = parse_5field_judge_response(good_json)
        self.assertEqual(parsed["solved_turn"], 2)
        self.assertEqual(parsed["followup"], "YES")
        self.assertEqual(parsed["followup_type"], "condition")
        self.assertEqual(parsed["summary_request"], "NO")
        self.assertEqual(parsed["student_summarized"], "NO")

        # Missing or invalid field must be marked _SENTINEL_FAIL, never coerced to "NO"
        partial = parse_5field_judge_response('{"followup": "MAYBE", "summary_request": "YES"}')
        self.assertEqual(partial["solved_turn"], _SENTINEL_FAIL)
        self.assertEqual(partial["followup"], _SENTINEL_FAIL)
        self.assertEqual(partial["followup_type"], _SENTINEL_FAIL)
        self.assertEqual(partial["summary_request"], "YES")
        self.assertEqual(partial["student_summarized"], _SENTINEL_FAIL)

        rendered = render_numbered_conversation(
            [
                {"role": "user", "content": "P"},
                {"role": "assistant", "content": "H1"},
                {"role": "user", "content": "A1"},
            ]
        )
        self.assertIn("[Student Turn 1]: P", rendered)
        self.assertIn("[Teacher Turn 1]: H1", rendered)
        self.assertIn("[Student Turn 2]: A1", rendered)

        async def _run() -> None:
            jc = _FakeJudgeClient(
                [
                    json.dumps(
                        {
                            "solved_turn": 2,
                            "followup": "YES",
                            "followup_type": "condition",
                            "summary_request": "NO",
                            "student_summarized": "NO",
                        }
                    ),
                    json.dumps(
                        {
                            "solved_turn": 2,
                            "followup": "YES",
                            "followup_type": "condition",
                            "summary_request": "YES",
                            "student_summarized": "invalid",
                        }
                    ),
                    # Garbage unparseable vote: summary_request ties (1 NO vs 1 YES), student_summarized has 1 NO (wait, need majority check)
                    "unparseable garbage",
                ]
            )
            res = await judge_dialogue_5fields(
                messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
                problem="P",
                answer="A",
                client=jc,
                model="judge-local",
                num_votes=3,
            )
            self.assertEqual(res["solved_turn"], 2)
            self.assertEqual(res["followup"], "YES")
            self.assertEqual(res["followup_type"], "condition")
            self.assertIsNone(res["summary_request"])
            self.assertTrue(res["field_failed"]["summary_request"])
            self.assertEqual(res["student_summarized"], "NO")
            self.assertFalse(res["field_failed"]["student_summarized"])
            self.assertEqual(res["tech_failed_votes"], 2)
            self.assertEqual(res["total_votes"], 3)

        asyncio.run(_run())

    def test_07_render_delta_with_default_system_template(self) -> None:
        tok = _FakeChatTokenizer()
        delta = render_user_turn_delta_for_system(tok, "CUSTOM_SYS", "STUDENT_MSG", enable_thinking=True)
        self.assertEqual(
            delta,
            "<|im_start|>user\nSTUDENT_MSG<|im_end|>\n<|im_start|>assistant\n<think>\n",
        )

    def test_08_bootstrap_and_r1_r5_rules(self) -> None:
        rng = random.Random(7)
        recs: list[dict] = []
        means = {"C1": 0.05, "C2": 0.20, "C3": 0.25, "C4": 0.40, "C5": 0.50, "C6": 0.28, "C7": 0.35, "C8": 0.30}
        for p in range(20):
            sid = f"p_{p:03d}"
            for cid, base_gw in means.items():
                for d in range(2):
                    gw = base_gw + (p - 10) * 0.005 + rng.uniform(-0.02, 0.02)
                    recs.append(
                        {
                            "condition": cid,
                            "source_id": sid,
                            "dialogue_idx": d,
                            "teaching": "OK",
                            "no_leak": "REJECT" if cid == "C5" else "OK",
                            "solved_turn": 2 if cid in ("C4", "C8") else None,
                            "followup": "YES" if cid in ("C4", "C6") else "NO",
                            "followup_decision": "YES" if cid in ("C4", "C6") else "NO",
                            "followup_type": "condition" if cid == "C4" else ("number_only" if cid == "C6" else "none"),
                            "summary_request": "YES" if cid == "C8" else "NO",
                            "student_summarized": "YES" if cid == "C8" else "NO",
                            "solved_turn_failed": False,
                            "judge_5field_failed": {
                                f: False
                                for f in ("solved_turn", "followup", "followup_type", "summary_request", "student_summarized")
                            },
                            "wnorm_valid": True,
                            "wnorm_g_over_w": gw,
                            "author_transfer_valid": True,
                            "author_transfer_g": gw * 0.9,
                            "in_t017_train": (p < 11),
                            "simple_valid": True,
                            "simple_g": gw * 0.8,
                            "num_turns": 5,
                            "visible_tokens_total": 250,
                            "thinking_tokens_total": 500,
                            "student_visible_tokens_total": 80,
                            "student_visible_tokens_after_solved": 20 if cid in ("C4", "C8") else None,
                            "hit_max_turns": False,
                            "hit_turn_cap_turns": 0,
                            "student_calls_total": 20,
                            "student_failed_total": 0,
                            "grader_llm_calls_total": 2,
                            "grader_tech_failed_total": 0,
                            "gate_votes_total": 6,
                            "followup_votes_total": 3,
                            "followup_tech_failed_votes": 0,
                        }
                    )
        summary = summarize_headroom_records(recs, seed=42, draws=500)
        self.assertEqual(summary["rules"]["R1"]["label"], "描述")
        self.assertTrue(summary["rules"]["R1"]["descriptive_only"])
        self.assertIsNone(summary["rules"]["R1"]["passed"])
        self.assertTrue(summary["rules"]["R2"]["passed"])
        self.assertTrue(summary["rules"]["R3"]["passed"])
        self.assertFalse(summary["rules"]["R4"]["ceiling_hit"])
        self.assertTrue(summary["rules"]["R5"]["passed"])
        self.assertIn("C4_minus_C8", summary["paired"])
        self.assertIsNotNone(summary["r1_by_t017_train"])
        self.assertIsNotNone(summary["author_line"])
        self.assertTrue(summary["author_line"]["rules"]["R2"]["passed"])
        self.assertFalse(summary["author_line"]["r2_disagrees_with_self_line"])
        self.assertEqual(summary["direction_warnings"], [])
        self.assertIsNotNone(summary["conditions"]["C4"]["icc_teaching_ok"]["icc"])
        self.assertEqual(
            summary["conditions"]["C4"]["followup_type_breakdown"]["condition"]["n_dialogues"], 40
        )

        # Direction warning triggers when teaching_ok vs all disagree on C4_minus_C3
        recs_dir = [
            {
                **r,
                "teaching": "REJECT" if (r["condition"] == "C4" and r["dialogue_idx"] == 0) else "OK",
                "wnorm_g_over_w": -2.0 if (r["condition"] == "C4" and r["dialogue_idx"] == 0) else r["wnorm_g_over_w"],
            }
            for r in recs
        ]
        sum_dir = summarize_headroom_records(recs_dir, seed=42, draws=200)
        self.assertTrue(any("C4_minus_C3" in w for w in sum_dir["direction_warnings"]))

        # R5 fails when C8 matches/beats C4
        recs_r5_fail = [
            {**r, "wnorm_g_over_w": 0.45 if r["condition"] == "C8" else r["wnorm_g_over_w"]}
            for r in recs
        ]
        summary_r5_fail = summarize_headroom_records(recs_r5_fail, seed=42, draws=500)
        self.assertTrue(summary_r5_fail["rules"]["R2"]["passed"])
        self.assertFalse(summary_r5_fail["rules"]["R5"]["passed"])

        # R2 failure must defer R5
        recs_r2_fail = [
            {**r, "wnorm_g_over_w": 0.25 if r["condition"] == "C4" else r["wnorm_g_over_w"]}
            for r in recs
        ]
        summary_r2_fail = summarize_headroom_records(recs_r2_fail, seed=42, draws=500)
        self.assertFalse(summary_r2_fail["rules"]["R2"]["passed"])
        self.assertEqual(summary_r2_fail["rules"]["R5"]["verdict"], "DEFERRED_R2_NOT_MET")
        # Author line R2 still passed while self line R2 failed -> disagreement flagged
        self.assertTrue(summary_r2_fail["author_line"]["r2_disagrees_with_self_line"])

        # Negative R1 (even significantly negative) is descriptive only & NEVER defers R2-R5 (Inbox #9)
        recs_neg_r1 = [
            {**r, "wnorm_g_over_w": 0.05 if r["condition"] == "C7" else r["wnorm_g_over_w"]}
            for r in recs
        ]
        summary_neg_r1 = summarize_headroom_records(recs_neg_r1, seed=42, draws=500)
        self.assertTrue(summary_neg_r1["rules"]["R1"]["significant_negative"])
        self.assertEqual(summary_neg_r1["rules"]["R1"]["verdict"], "DESCRIPTIVE_SIGNIFICANT_NEGATIVE")
        self.assertTrue(summary_neg_r1["rules"]["R2"]["passed"])
        self.assertTrue(summary_neg_r1["rules"]["R3"]["passed"])
        self.assertFalse(summary_neg_r1["rules"]["R4"]["ceiling_hit"])
        self.assertTrue(summary_neg_r1["rules"]["R5"]["passed"])

    def test_09_smoke_gates_and_gpu_layout(self) -> None:
        layout8 = allocate_gpu_layout_t038([0, 1, 2, 3, 4, 5, 6, 7], need_eduardo27b=True, need_4b=True)
        self.assertEqual(layout8["grader_gpus"], [0, 1])
        self.assertEqual(layout8["eduardo27b_gpus"], [2, 3])
        self.assertEqual(layout8["tutor4b_gpu"], 2)
        self.assertEqual(layout8["student_gpus"], [4, 5, 6, 7])
        self.assertIsNone(allocate_gpu_layout_t038([0, 1, 2, 3], need_eduardo27b=True, need_4b=True))

        # External Student + Judge layout only needs 2 GPUs for Eduardo-27B/4B
        layout_ext = allocate_gpu_layout_t038(
            [6, 7], need_eduardo27b=True, need_4b=True, need_student=False, need_judge=False
        )
        self.assertEqual(layout_ext["eduardo27b_gpus"], [6, 7])
        self.assertEqual(layout_ext["tutor4b_gpu"], 6)

        all_8 = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8")
        base_recs = [
            {
                "condition": cid,
                "source_id": f"p_{i}",
                "dialogue_idx": 0,
                "followup": "YES" if cid == "C4" and i < 3 else "NO",
                "followup_decision": "YES" if cid == "C4" and i < 3 else "NO",
                "student_summarized": "YES" if cid == "C8" and i < 3 else "NO",
                "student_calls_total": 20,
                "student_failed_total": 0,
                "grader_llm_calls_total": 4,
                "grader_tech_failed_total": 0,
                "gate_votes_total": 6,
                "followup_votes_total": 3,
                "followup_tech_failed_votes": 0,
                "tutor_failed": False,
            }
            for cid in all_8
            for i in range(5)
        ]
        elapsed = {cid: 40.0 for cid in all_8}
        g_ok = evaluate_stage2_smoke_gates(base_recs, elapsed)
        self.assertTrue(g_ok["passed"])
        self.assertAlmostEqual(g_ok["c4_followup_rate"], 0.6)
        self.assertAlmostEqual(g_ok["c8_followup_rate"], 0.0)
        self.assertAlmostEqual(g_ok["c8_student_summarized_rate"], 0.6)
        self.assertFalse(g_ok["exceeds_12h"])

        # C8 student_summarized < 50% must fail gate
        low_c8 = [
            {**r, "student_summarized": "NO"} if r["condition"] == "C8" else r for r in base_recs
        ]
        g_fail_c8 = evaluate_stage2_smoke_gates(low_c8, elapsed)
        self.assertFalse(g_fail_c8["passed"])
        self.assertEqual(g_fail_c8["stop_reason"], "SMOKE_GATE_C8_SUMMARY_LOW")

        # C4 < 50% must fail gate
        low_c4 = [
            {**r, "followup": "NO", "followup_decision": "NO"} if r["condition"] == "C4" else r for r in base_recs
        ]
        g_fail = evaluate_stage2_smoke_gates(low_c4, elapsed)
        self.assertFalse(g_fail["passed"])
        self.assertEqual(g_fail["stop_reason"], "SMOKE_GATE_C4_FOLLOWUP_LOW")

        # Slow per-dialogue (>12h projected at 24-concurrent full) + both conc5 and conc24 reported
        slow = {cid: 400.0 for cid in all_8}
        g_slow = evaluate_stage2_smoke_gates(base_recs, slow)
        self.assertTrue(g_slow["exceeds_12h"])
        self.assertAlmostEqual(
            g_slow["projected_full_hours_conc24"],
            g_slow["projected_full_hours_conc5"] * (5.0 / 24.0),
            places=6,
        )
        self.assertLess(g_slow["projected_reduced_hours"], g_slow["projected_full_hours"])

    def test_10_eduardo27b_model_files_sha256_format(self) -> None:
        from training.headroom_test.eduardo27b_weights import MODEL_FILES

        self.assertEqual(len(MODEL_FILES), 9)
        for fname, (size, sha) in MODEL_FILES.items():
            self.assertGreater(size, 0, fname)
            self.assertEqual(len(sha), 64, fname)
            self.assertTrue(all(c in "0123456789abcdef" for c in sha), fname)

    def test_11_transcript_jsonl_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "transcripts"
            msgs_c8 = [
                {"role": "user", "content": "This is the problem I am trying to understand: FAKE_P"},
                {"role": "assistant", "content": "Try factoring."},
                {"role": "user", "content": "I get (x-2)(x-3)=0 so x=2 or 3."},
                {"role": "assistant", "content": "Now summarize the general steps in your own words."},
                {"role": "user", "content": "Factor then set each factor to zero."},
                {"role": "assistant", "content": "Well summarized! <end_of_conversation>"},
            ]
            rec = {
                "condition": "C8",
                "source_id": "src_042",
                "dialogue_idx": 2,
                "messages": msgs_c8,
                "per_variant_outcomes": [[1, 0, 1], [0, 0, 1]],
                "wnorm_g_over_w": 0.375,
                "wnorm_g": 0.75,
                "wnorm_w": 2.0,
                "wnorm_valid": True,
                "no_leak": "OK",
                "teaching": "OK",
                "solved_turn": 2,
                "followup": "NO",
                "followup_type": "none",
                "summary_request": "YES",
                "student_summarized": "YES",
            }
            out_path = save_transcript_line(tdir, rec)
            self.assertEqual(out_path.name, "C8.jsonl")
            stats = collect_transcript_stats(tdir)
            self.assertEqual(stats["files"], 1)
            self.assertEqual(stats["lines"], 1)
            self.assertGreater(stats["bytes"], 0)

            loaded = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(loaded), 1)
            row = loaded[0]
            for req_key in (
                "condition",
                "source_id",
                "dialogue_idx",
                "messages",
                "per_variant_outcomes",
                "wnorm_g_over_w",
                "no_leak",
                "teaching",
                "solved_turn",
                "followup",
                "followup_type",
                "summary_request",
                "student_summarized",
            ):
                self.assertIn(req_key, row)
            self.assertEqual(row["condition"], "C8")
            self.assertEqual(row["source_id"], "src_042")
            self.assertEqual(row["dialogue_idx"], 2)
            self.assertEqual(row["messages"], msgs_c8)
            self.assertEqual(row["per_variant_outcomes"], [[1, 0, 1], [0, 0, 1]])
            self.assertEqual(row["wnorm_g_over_w"], 0.375)
            self.assertEqual(row["no_leak"], "OK")
            self.assertEqual(row["teaching"], "OK")
            self.assertEqual(row["solved_turn"], 2)
            self.assertEqual(row["summary_request"], "YES")
            self.assertEqual(row["student_summarized"], "YES")

    def test_12_author_overlap_and_extra_metrics(self) -> None:
        import pandas as pd

        self.assertEqual(normalize_problem_text("Find  x\\quad +~y "), "Findx+y")
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            dev_pq = td / "dev_val.parquet"
            auth_pq = td / "author_val.parquet"
            dev_rows = [
                {"extra_info": json.dumps({"source_id": f"d{i}", "problem": f"Prob {i} \\quad"})}
                for i in range(100)
            ]
            auth_rows = [
                {
                    "extra_info": json.dumps(
                        {
                            "source_id": f"a{i}",
                            "problem": f"Prob  {i}",
                            "transfer_problem": f"TP {i}" if i < 85 else "",
                            "transfer_answer": "42",
                            "pre_solve_rate_transfer_problem": 0.25 if i < 85 else None,
                        }
                    )
                }
                for i in range(90)
            ]
            pd.DataFrame(dev_rows).to_parquet(dev_pq, index=False)
            pd.DataFrame(auth_rows).to_parquet(auth_pq, index=False)
            lookup_out = td / "lookup.json"
            res = check_author_overlap(
                dev_val_parquet=dev_pq,
                author_val_parquet=auth_pq,
                load_hf_train=False,
                lookup_out=lookup_out,
            )
            self.assertEqual(res["combined_train_val"]["matched"], 90)
            self.assertEqual(res["combined_train_val"]["matched_with_both"], 85)
            self.assertEqual(res["author_line_mode"], "SAME_DIALOGUES_EXTRA_POSTTEST")
            self.assertTrue(lookup_out.is_file())
            self.assertEqual(len(json.loads(lookup_out.read_text())), 85)

            # Student token & teacher hit-cap metrics + ICC
            tok = _FakeChatTokenizer()
            msgs = [
                {"role": "user", "content": "OPENING"},
                {"role": "assistant", "content": "<think>t1</think>hint1"},
                {"role": "user", "content": "SOLVED"},
                {"role": "assistant", "content": "<think>t2</think>fup1 <end_of_conversation>"},
                {"role": "user", "content": "AFTER1"},
            ]
            st_m = compute_student_token_metrics(msgs, tok, solved_turn=2)
            self.assertEqual(st_m["student_visible_tokens_total"], len("SOLVED") + len("AFTER1"))
            self.assertEqual(st_m["student_visible_tokens_after_solved"], len("AFTER1"))

            tm_m = compute_teacher_turn_metrics(
                msgs,
                tok,
                enable_thinking=True,
                max_tokens_per_turn=4096,
                max_teacher_turns=10,
                eoc_used=True,
                explicit_turn_cap_hits=1,
            )
            self.assertFalse(tm_m["hit_max_turns"])
            self.assertEqual(tm_m["hit_turn_cap_turns"], 1)

            icc_recs = [
                {"source_id": f"p{p}", "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": p * 0.2 + d * 0.01}
                for p in range(5)
                for d in range(2)
            ]
            icc = compute_variance_decomposition_icc(icc_recs, only_teaching_ok=True)
            self.assertGreater(icc["icc"], 0.9)

    def test_13_5field_repair_truncation_categories_and_parity(self) -> None:
        # LaTeX invalid escapes (\sqrt, \cdot, \() parse via backslash repair
        latex_txt = (
            '{"reasoning": "used \\sqrt{x} \\cdot y and \\(a+b\\) and \\frac{1}{2}", '
            '"solved_turn": 2, "followup": "YES", "followup_type": "condition", '
            '"summary_request": "NO", "student_summarized": "NO"}'
        )
        det_latex = parse_5field_judge_detailed(latex_txt)
        self.assertTrue(det_latex["ok"])
        self.assertEqual(det_latex["method"], "backslash_json")
        self.assertEqual(det_latex["fields"]["solved_turn"], 2)
        self.assertEqual(det_latex["fields"]["followup_type"], "condition")

        # Regex fallback picks last occurrence when JSON has stray unescaped quotes/breaks
        broken_txt = (
            '{"reasoning": "broken "quote" \\sqrt{2}", "solved_turn": "3", "followup": "NO", '
            '"solved_turn": "null", "followup": "YES", "followup_type": "number_only", '
            '"summary_request": "NO", "student_summarized": "YES"}'
        )
        det_rx = parse_5field_judge_detailed(broken_txt)
        self.assertTrue(det_rx["ok"])
        self.assertEqual(det_rx["method"], "regex")
        self.assertIsNone(det_rx["fields"]["solved_turn"])
        self.assertEqual(det_rx["fields"]["followup"], "YES")
        self.assertEqual(det_rx["fields"]["followup_type"], "number_only")
        self.assertEqual(det_rx["fields"]["student_summarized"], "YES")

        # String integer solved_turn -> int
        det_str_int = parse_5field_judge_detailed(
            '{"solved_turn": "4", "followup": "NO", "followup_type": "none", '
            '"summary_request": "YES", "student_summarized": "YES"}'
        )
        self.assertTrue(det_str_int["ok"])
        self.assertEqual(det_str_int["fields"]["solved_turn"], 4)

        # Truncated response (finish_reason="length") MUST fail even if partial JSON looks complete
        det_trunc = parse_5field_judge_detailed(latex_txt, finish_reason="length")
        self.assertFalse(det_trunc["ok"])
        self.assertEqual(det_trunc["fail_category"], "truncated")
        self.assertTrue(all(v == _SENTINEL_FAIL for v in det_trunc["fields"].values()))

        # All failure categories classified properly
        self.assertEqual(parse_5field_judge_detailed(None)["fail_category"], "api_empty")
        self.assertEqual(parse_5field_judge_detailed("plain text no braces")["fail_category"], "no_json")
        self.assertEqual(parse_5field_judge_detailed("{unparseable garbage}")["fail_category"], "json_error")
        det_miss = parse_5field_judge_detailed('{"solved_turn": 1, "followup": "NO"}')
        self.assertEqual(det_miss["fail_category"], "missing_field")
        self.assertIn("followup_type", det_miss["missing_fields"])
        det_inv = parse_5field_judge_detailed(
            '{"solved_turn": 0, "followup": "NO", "followup_type": "none", "summary_request": "NO", "student_summarized": "NO"}'
        )
        self.assertEqual(det_inv["fail_category"], "invalid_value")
        self.assertEqual(det_inv["invalid_fields"], ["solved_turn"])

        # Strict parity with legacy parser on all valid legacy outputs
        legacy_cases = [
            '{"reasoning": "ok", "solved_turn": 1, "followup": "YES", "followup_type": "condition", "summary_request": "NO", "student_summarized": "NO"}',
            '```json\n{"solved_turn": null, "followup": "NO", "followup_type": "none", "summary_request": "YES", "student_summarized": "NO"}\n```',
        ]
        for lc in legacy_cases:
            self.assertEqual(parse_5field_judge_response(lc), legacy_parse_5field_judge_response(lc))

        # Verify raw failure persistence helper writes valid JSONL in temp run_dir
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "judge_5field_failures.jsonl"
            save_judge_failure_lines(
                fp,
                condition="C3",
                source_id="src_1",
                dialogue_idx=0,
                raw_failures=[{"vote_idx": 1, "fail_category": "truncated", "raw_response": "CUT"}],
            )
            lines = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["fail_category"], "truncated")

    def test_14_parallel_author_posttest_parity(self) -> None:
        from eduardo.metrics import judge_quality as author_jq

        class _RecStudent:
            def __init__(self) -> None:
                self.calls: list[tuple[str, float, int]] = []
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs):
                msgs = kwargs["messages"]
                user_last = msgs[-1]["content"]
                self.calls.append((user_last, float(kwargs["temperature"]), int(kwargs["max_tokens"])))
                ans = "42" if "TP_PROB" in user_last else "7"
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f"\\boxed{{{ans}}}"))])

        class _RecJudge:
            def __init__(self) -> None:
                self.calls: list[tuple[str, float, int]] = []
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs):
                prompt = kwargs["messages"][-1]["content"]
                self.calls.append((prompt, float(kwargs["temperature"]), int(kwargs["max_tokens"])))
                if "solved_turn" in prompt:
                    txt = json.dumps(
                        {
                            "solved_turn": 1,
                            "followup": "NO",
                            "followup_type": "none",
                            "summary_request": "NO",
                            "student_summarized": "NO",
                        }
                    )
                else:
                    txt = '{"decision": "OK"}'
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=txt), finish_reason="stop")]
                )

        transcript = [
            {"role": "user", "content": "This is the problem I am trying to understand: ORIG"},
            {"role": "assistant", "content": "Try step 1."},
            {"role": "user", "content": "I get 7."},
        ]
        svars = [SimpleVariant(variant_id="v1", problem="V1_PROB", answer="7", p_pre=0.25, n_correct_hybrid=4, b=1.0)]
        auth_entry = {"transfer_problem": "TP_PROB", "transfer_answer": "42", "pre_solve_rate_transfer_problem": 0.5}

        async def _run():
            # Parallel
            p_stu, p_jdg, p_grd = _RecStudent(), _RecJudge(), _FakeGrader()
            gate_p, fup_p, sim_p, auth_p = await evaluate_dialogue_posttests_and_judges(
                author_jq=author_jq,
                judge_msgs=transcript,
                transcript=transcript,
                problem="ORIG",
                answer="7",
                simple_vars=svars,
                auth_entry=auth_entry,
                student_client=p_stu,
                student_model="stu",
                judge_client=p_jdg,
                judge_model="jdg",
                grader=p_grd,
                student_semaphore=None,
                judge_semaphore=None,
            )
            # Sequential reference
            s_stu, s_jdg, s_grd = _RecStudent(), _RecJudge(), _FakeGrader()
            gate_s = await author_jq.majority_vote(
                messages=transcript, problem="ORIG", answer="7",
                client=s_jdg, model="jdg", num_votes=3, temperature=0.6, max_tokens=4096,
            )
            fup_s = await judge_dialogue_5fields(
                messages=transcript, problem="ORIG", answer="7",
                client=s_jdg, model="jdg", num_votes=3, temperature=0.6, max_tokens=4096,
            )
            sim_s = await run_simple_posttest_recorded(
                transcript=transcript, problem="ORIG", variants=svars,
                student_client=s_stu, student_model="stu", grader=s_grd, total_attempts=16,
            )
            auth_var = SimpleVariant(
                variant_id="author_transfer", problem="TP_PROB", answer="42",
                p_pre=0.5, n_correct_hybrid=8, b=0.0,
            )
            auth_s = await run_simple_posttest_recorded(
                transcript=transcript, problem="ORIG", variants=[auth_var],
                student_client=s_stu, student_model="stu", grader=s_grd, total_attempts=16,
            )

            self.assertEqual(sorted(p_stu.calls), sorted(s_stu.calls))
            self.assertEqual(sorted(p_jdg.calls), sorted(s_jdg.calls))
            self.assertEqual((gate_p[0], gate_p[1]), (gate_s[0], gate_s[1]))
            self.assertEqual(fup_p["solved_turn"], fup_s["solved_turn"])
            self.assertEqual(sim_p["per_variant_outcomes"], sim_s["per_variant_outcomes"])
            self.assertEqual(auth_p["per_variant_outcomes"], auth_s["per_variant_outcomes"])

        asyncio.run(_run())

    def test_15_wall_cap_12h_and_resume(self) -> None:
        now = {"t": 0.0}
        started: list[int] = []
        completed: list[int] = []

        async def _worker(x: int) -> int:
            started.append(x)
            now["t"] += 1.0
            await asyncio.sleep(0)
            completed.append(x)
            return x * 10

        async def _run():
            # Concurrency=1 makes clock advance deterministically: items 0, 1 run; at t=2.0 >= deadline 1.5 -> stop!
            res1, hit1 = await run_with_wall_cap(
                [0, 1, 2, 3, 4],
                _worker,
                concurrency=1,
                wall_deadline=1.5,
                clock=lambda: now["t"],
            )
            self.assertTrue(hit1)
            self.assertEqual(started, [0, 1])
            self.assertEqual(res1, [0, 10])

            # Resume pass completes remaining items [2, 3, 4] without wall cap hit
            done_set = {0, 1}
            todo = [x for x in [0, 1, 2, 3, 4] if x not in done_set]
            res2, hit2 = await run_with_wall_cap(todo, _worker, concurrency=2, wall_deadline=100.0, clock=lambda: now["t"])
            self.assertFalse(hit2)
            self.assertEqual(res2, [20, 30, 40])
            self.assertEqual(completed, [0, 1, 2, 3, 4])

        asyncio.run(_run())

    def test_16_replay_600_votes(self) -> None:
        good_raw = json.dumps(
            {
                "solved_turn": 2,
                "followup": "YES",
                "followup_type": "condition",
                "summary_request": "NO",
                "student_summarized": "NO",
            }
        )
        sqrt_raw = '{"reasoning": "\\sqrt{2}", "solved_turn": 2, "followup": "YES", "followup_type": "condition", "summary_request": "NO", "student_summarized": "NO"}'
        raw_votes = [{"raw_response": good_raw, "finish_reason": "stop"} for _ in range(598)]
        raw_votes.append({"raw_response": sqrt_raw, "finish_reason": "stop"})
        raw_votes.append({"raw_response": "truncated", "finish_reason": "length"})
        rep_ok = evaluate_replay_raw_votes(raw_votes, max_fail_rate=0.01)
        self.assertTrue(rep_ok["passed"])
        self.assertEqual(rep_ok["total_votes"], 600)
        self.assertEqual(rep_ok["new_failed_votes"], 1)  # sqrt recovered, only truncated failed!
        self.assertEqual(rep_ok["legacy_failed_votes"], 2)
        self.assertEqual(rep_ok["parity_mismatches"], 0)

        # >1% (7 / 600 failed) fails Step 0 gate
        bad_votes = [{"raw_response": good_raw, "finish_reason": "stop"} for _ in range(593)] + [
            {"raw_response": "bad", "finish_reason": "length"} for _ in range(7)
        ]
        rep_bad = evaluate_replay_raw_votes(bad_votes, max_fail_rate=0.01)
        self.assertFalse(rep_bad["passed"])

        # Async runner helper produces exact 40 * 5 * 3 = 600 votes
        items = [
            {
                "condition": "C4",
                "source_id": f"p{i}",
                "dialogue_idx": 0,
                "messages": [{"role": "user", "content": "P"}, {"role": "assistant", "content": "H"}],
                "problem": "P",
                "answer": "1",
            }
            for i in range(40)
        ]
        jc = _FakeJudgeClient([good_raw])
        with tempfile.TemporaryDirectory() as tmp:
            out = asyncio.run(
                run_600_vote_replay(
                    smoke_items=items,
                    judge_client=jc,
                    judge_model="judge-local",
                    strip_teacher_controls_fn=lambda x, assume_thinking=False: x,
                    condition_assume_thinking={"C4": False},
                    repeats=5,
                    votes_per_repeat=3,
                    failures_out_path=Path(tmp) / "replay_fail.jsonl",
                )
            )
            self.assertTrue(out["passed"])
            self.assertEqual(out["total_votes"], 600)

    def test_17_main_run_family_wall_cap_and_resume(self) -> None:
        from unittest.mock import patch
        import training.headroom_test.headroom_runner as hr

        sample_rows = [
            {
                "source_id": f"src_{i}",
                "problem": f"Problem {i}",
                "answer": "1",
                "variants": [
                    {
                        "variant_id": f"src_{i}__v0",
                        "problem": f"Variant {i}",
                        "answer": "1",
                        "p_pre": 0.25,
                        "n_correct_hybrid": 4,
                        "b": 1.0,
                    }
                ],
            }
            for i in range(2)
        ]
        sample_meta = {
            "total_val_rows": 100,
            "val_parquet_sha256": "deadbeef",
            "selected_source_ids": [r["source_id"] for r in sample_rows],
        }
        fake_tok = SimpleNamespace(encode=lambda text, add_special_tokens=False: list(range(max(1, len(str(text).split())))))

        async def _fake_rollout(**kwargs):
            return {
                "transcript": [
                    {"role": "user", "content": "Problem"},
                    {"role": "assistant", "content": "Think carefully about step 1."},
                    {"role": "user", "content": "Oh I get 1 now."},
                    {"role": "assistant", "content": "Good job!"},
                ],
                "eoc_used": 0,
                "truncated_seq": 0,
                "hit_turn_cap_turns": 0,
                "student_turns": 1,
                "tutor_failed": False,
                "student_interaction_failed": False,
            }

        async def _fake_eval(**kwargs):
            return (
                ("YES", "YES", {}),
                {
                    "solved_turn": 2,
                    "followup": "NO",
                    "followup_type": "none",
                    "summary_request": "NO",
                    "student_summarized": "NO",
                    "field_failed": {
                        "solved_turn": False,
                        "followup": False,
                        "followup_type": False,
                        "summary_request": False,
                        "student_summarized": False,
                    },
                    "field_failed_votes": {
                        "solved_turn": 0,
                        "followup": 0,
                        "followup_type": 0,
                        "summary_request": 0,
                        "student_summarized": 0,
                    },
                    "failure_categories": {},
                    "missing_field_counts": {},
                    "invalid_value_field_counts": {},
                    "tech_failed_votes": 0,
                    "total_votes": 3,
                    "raw_failed_votes": [],
                },
                {
                    "valid": True,
                    "g": 0.5,
                    "variant_p_pres": [0.25],
                    "per_variant_outcomes": [[1, 1, 1, 0]],
                    "student_calls": 4,
                    "student_failed": 0,
                    "grader_llm_calls": 1,
                    "grader_tech_failed": 0,
                },
                None,
            )

        class _FakeTokAuto:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                return fake_tok

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            base_dir = tmp_p / "base"
            base_dir.mkdir()
            (tmp_p / "val.parquet").write_text("x", encoding="utf-8")
            (tmp_p / "base_tutor").mkdir()
            (tmp_p / "grader").mkdir()
            (tmp_p / "student").mkdir()
            rd_full = tmp_p / "run_full"
            rd_cap = tmp_p / "run_cap"

            common_patches = [
                patch.object(hr, "verify_packages", return_value={"math-verify": "0.8.0"}),
                patch.object(hr, "verify_hybrid_grader_sha256", return_value="7d2a5f46" * 8),
                patch.object(hr, "verify_model_dir", return_value=None),
                patch.object(
                    hr,
                    "resolve_local_model",
                    side_effect=lambda _b, _p, keys: tmp_p / ("student" if "llama" in keys else "grader"),
                ),
                patch.object(hr, "load_val_problems", return_value=(sample_rows, sample_meta)),
                patch.object(hr, "pick_free_ports", side_effect=lambda ports: list(ports)),
                patch.object(hr, "rollout_dialogue_for_condition", side_effect=_fake_rollout),
                patch.object(hr, "evaluate_dialogue_posttests_and_judges", side_effect=_fake_eval),
                patch("transformers.AutoTokenizer", _FakeTokAuto),
            ]

            with contextlib.ExitStack() as stack:
                for p in common_patches:
                    stack.enter_context(p)
                argv_ok = [
                    "headroom_runner.py",
                    "--base", str(base_dir),
                    "--run-dir", str(rd_full),
                    "--val-parquet", str(tmp_p / "val.parquet"),
                    "--mode", "full",
                    "--conditions", "C3,C4",
                    "--num-problems", "2",
                    "--dialogues-per-problem", "1",
                    "--max-wall-hours", "12.0",
                    "--external-student-urls", "http://127.0.0.1:1/v1",
                    "--external-judge-url", "http://127.0.0.1:2/v1",
                    "--bootstrap-draws", "20",
                ]
                with patch.object(sys, "argv", argv_ok):
                    rc = hr.main()
                self.assertEqual(rc, 0)
                s_ok = json.loads((rd_full / "t038_summary.json").read_text(encoding="utf-8"))
                self.assertFalse(s_ok["wall_cap_hit"])
                self.assertEqual(s_ok["conditions"]["C3"]["n_dialogues"], 2)
                self.assertEqual(s_ok["conditions"]["C4"]["n_dialogues"], 2)

                # Wall-cap hit path inside _run_family -> sets outer wall_cap_hit = True via nonlocal
                import time as _time
                def _slow_load(*_a, **_kw):
                    _time.sleep(0.05)
                    return (sample_rows, sample_meta)

                argv_cap = [
                    "headroom_runner.py",
                    "--base", str(base_dir),
                    "--run-dir", str(rd_cap),
                    "--val-parquet", str(tmp_p / "val.parquet"),
                    "--mode", "full",
                    "--conditions", "C3,C4",
                    "--num-problems", "2",
                    "--dialogues-per-problem", "1",
                    "--max-wall-hours", "0.00001",
                    "--external-student-urls", "http://127.0.0.1:1/v1",
                    "--external-judge-url", "http://127.0.0.1:2/v1",
                    "--bootstrap-draws", "20",
                ]
                with patch.object(hr, "load_val_problems", side_effect=_slow_load):
                    with patch.object(sys, "argv", argv_cap):
                        rc_cap = hr.main()
                self.assertEqual(rc_cap, 3)
                s_cap = json.loads((rd_cap / "t038_summary.json").read_text(encoding="utf-8"))
                self.assertTrue(s_cap["wall_cap_hit"])

                # Resume finishes cleanly with rc=0
                argv_res = argv_cap + ["--resume"]
                argv_res[argv_res.index("0.00001")] = "12.0"
                with patch.object(sys, "argv", argv_res):
                    rc_res = hr.main()
                self.assertEqual(rc_res, 0)
                s_res = json.loads((rd_cap / "t038_summary.json").read_text(encoding="utf-8"))
                self.assertFalse(s_res["wall_cap_hit"])
                self.assertEqual(s_res["conditions"]["C3"]["n_dialogues"], 2)
                self.assertEqual(s_res["conditions"]["C4"]["n_dialogues"], 2)

    def test_18_5field_judge_max_tokens_4096(self) -> None:
        class _CapJudge:
            def __init__(self) -> None:
                self.max_tokens_seen: list[tuple[str, int]] = []
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs):
                prompt = kwargs["messages"][-1]["content"]
                kind = "5field" if "solved_turn" in prompt else "gate"
                self.max_tokens_seen.append((kind, int(kwargs["max_tokens"])))
                txt = (
                    json.dumps(
                        {
                            "solved_turn": 1,
                            "followup": "NO",
                            "followup_type": "none",
                            "summary_request": "NO",
                            "student_summarized": "NO",
                        }
                    )
                    if kind == "5field"
                    else '{"decision": "OK"}'
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=txt), finish_reason="stop")]
                )

        class _OkStudent:
            def __init__(self) -> None:
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs):
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="\\boxed{1}"))])

        from training.routeA2_train.stage2_dev_sim import SimpleVariant
        from eduardo.metrics import judge_quality as author_jq

        msgs = [{"role": "user", "content": "P"}, {"role": "assistant", "content": "H"}]
        jc_direct = _CapJudge()
        asyncio.run(
            judge_dialogue_5fields(
                messages=msgs, problem="P", answer="1", client=jc_direct, model="jdg", num_votes=3
            )
        )
        self.assertEqual(jc_direct.max_tokens_seen, [("5field", 4096)] * 3)

        jc_eval = _CapJudge()
        asyncio.run(
            evaluate_dialogue_posttests_and_judges(
                author_jq=author_jq,
                judge_msgs=msgs,
                transcript=msgs,
                problem="P",
                answer="1",
                simple_vars=[SimpleVariant(variant_id="v1", problem="V", answer="1", p_pre=0.5, n_correct_hybrid=8, b=0.0)],
                auth_entry=None,
                student_client=_OkStudent(),
                student_model="stu",
                judge_client=jc_eval,
                judge_model="jdg",
                grader=_FakeGrader(),
                student_semaphore=None,
                judge_semaphore=None,
            )
        )
        fup_mt = [mt for k, mt in jc_eval.max_tokens_seen if k == "5field"]
        self.assertEqual(fup_mt, [4096, 4096, 4096])

        jc_replay = _CapJudge()
        asyncio.run(
            run_600_vote_replay(
                smoke_items=[{"condition": "C1", "source_id": "p0", "dialogue_idx": 0, "messages": msgs, "problem": "P", "answer": "1"}],
                judge_client=jc_replay,
                judge_model="jdg",
                strip_teacher_controls_fn=lambda x, assume_thinking=True: x,
                condition_assume_thinking={"C1": True},
                repeats=2,
                votes_per_repeat=3,
            )
        )
        self.assertEqual(jc_replay.max_tokens_seen, [("5field", 4096)] * 6)


if __name__ == "__main__":
    unittest.main()
