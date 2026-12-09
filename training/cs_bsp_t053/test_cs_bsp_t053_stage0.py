"""T-053 stage-0 CPU unit tests (no torch / transformers / GPU required)."""
import json
import tempfile
import unittest
from pathlib import Path

from training.cs_bsp_t053.author_render import (
    compare_template_probes,
    count_conversation_tokens,
    probe_three_turn_template,
    prompt_expects_think_open,
    prompt_has_think_prefill,
    render_teacher_prompt,
    resolve_assume_thinking,
    synthetic_probe_transcript,
    teacher_view,
)
from training.cs_bsp_t053.eval_dev100_27b import (
    CARD_BACKEND_MODE,
    CARD_MAX_RESPONSE_LENGTH,
    CARD_MAX_TOKENS_PER_TURN,
    CARD_MAX_USER_TURNS,
    CARD_MIN_TEACHER_TURNS_BEFORE_EOC,
    CARD_TEMPERATURE,
    CARD_TOP_P,
    CONDITION_PROMPT_VARIANT,
    LIFELINE_ACTIONS,
    Fair27BArmSpec,
    assert_fair_27b_specs_parity,
    evaluate_stage1_lifeline,
    load_reused_arm_records_27b,
)
from training.cs_bsp_t053.inventory_cli import dpo_marginal_counts, make_turn_ok_fn, run_inventory
from training.cs_bsp_t053.lossless_state_tail import (
    DEFAULT_MISSING_TAIL_POLICY,
    build_sft_turn,
    derivation_preserved,
    normalize_think_tail,
    verbatim_preserved,
)
from training.cs_bsp_t053.sft_data_27b import build_examples, split_train_val
from training.cs_bsp_t053.sft_smoke_27b import build_input_and_labels
from training.cs_bsp_t053.verify_weights_templates import (
    compare_probes,
    probe_render,
    verify_model_dir,
)

LONG = "Let x=3. " + "Check 2x+1=7 so x=3; verify again. " * 120
COMPLETE_TAIL = (
    "[Spine] 1) a -> 2) b -> 3) c\nmiddle derivation text\n"
    "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
    "more derivation\n[Phase] PHASE_1_ALIGN\n[Plan] ask\nfinal derivation"
)


class FakeTok:
    eos_token = "<|im_end|>"

    def __init__(self, honor_thinking=True):
        self.honor_thinking = honor_thinking

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True, preserve_thinking=False):
        out = ""
        for m in msgs:
            out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
            if self.honor_thinking and enable_thinking:
                out += "<think>\n"
        return out

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 97 for c in (text or "")]


class KeepThinkTok:
    """Qwen-like template: a history assistant turn loses everything up to ``</think>`` unless
    ``preserve_thinking=True`` is forwarded (models the ``</think>``-only form the eval loop stores)."""

    eos_token = "<|im_end|>"

    def apply_chat_template(
        self,
        msgs,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=True,
        preserve_thinking=False,
    ):
        out = ""
        for m in msgs:
            content = m["content"]
            if m["role"] == "assistant" and not preserve_thinking and "</think>" in content:
                content = content.split("</think>", 1)[1].lstrip("\n")
            out += f"<|im_start|>{m['role']}\n{content}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
            if enable_thinking:
                out += "<think>\n"
        return out

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in (text or "")]

    def decode(self, ids, skip_special_tokens=False):
        s = "".join(chr(i) for i in ids)
        if skip_special_tokens:
            for special in ("<|im_start|>", "<|im_end|>"):
                s = s.replace(special, "")
        return s


def seg(sid="s1", idx=0, **kw):
    r = dict(
        source_id=sid,
        dialogue_idx=idx,
        difficulty_bucket="hard_mid",
        no_leak="OK",
        teaching="OK",
        blanked_turns=0,
        tutor_turns=3,
        ever_solved=True,
        worked_boxed_correct=True,
        eoc_used=True,
        mean_delta_transfer=0.3,
        problem="P",
        messages=[
            {"role": "user", "content": "opening"},
            {"role": "assistant", "content": "<think>deriv one</think>\n\nvisible one"},
            {"role": "user", "content": "reply one"},
            {"role": "assistant", "content": "<think>deriv two</think>\n\nvisible two"},
            {"role": "user", "content": "reply two"},
            {"role": "assistant", "content": "<think>deriv three</think>\n\nvisible three"},
        ],
    )
    r.update(kw)
    return r


class TailPolicyTests(unittest.TestCase):
    def test_default_policy_is_skip(self):
        self.assertEqual(DEFAULT_MISSING_TAIL_POLICY, "skip")

    def test_missing_tags_are_verbatim_by_default(self):
        n = normalize_think_tail(LONG, turn_num=2, phase="PHASE_2_SYNTHESIZE")
        self.assertEqual(n["tail_action"], "verbatim")
        self.assertEqual(n["lines_added"], [])
        self.assertTrue(verbatim_preserved(LONG, n["think"]))
        self.assertNotIn("[Spine]", n["think"])
        self.assertNotIn("[State]", n["think"])

    def test_partial_tags_are_verbatim(self):
        body = "deriv text\n[Phase] PHASE_2_SYNTHESIZE\nmore deriv"
        n = normalize_think_tail(body, turn_num=2, phase="PHASE_2_SYNTHESIZE")
        self.assertEqual(n["tail_action"], "verbatim")
        self.assertTrue(verbatim_preserved(body, n["think"]))
        self.assertIn("[Phase] PHASE_2_SYNTHESIZE", n["think"])

    def test_complete_tail_is_moved_under_skip(self):
        n = normalize_think_tail(COMPLETE_TAIL, turn_num=1, phase="PHASE_1_ALIGN")
        self.assertEqual(n["tail_action"], "moved")
        self.assertEqual(n["lines_added"], [])
        lines = n["think"].split("\n")
        self.assertTrue(lines[-4].startswith("[Spine]") and lines[-1].startswith("[Plan]"))
        self.assertIn("middle derivation text", n["think"])
        self.assertTrue(derivation_preserved(COMPLETE_TAIL, n["think"]))

    def test_add_policy_still_appends(self):
        n = normalize_think_tail(LONG, turn_num=2, phase="PHASE_2_SYNTHESIZE", missing_tail_policy="add")
        self.assertEqual(n["tail_action"], "added")
        self.assertEqual(len(n["lines_added"]), 4)
        self.assertTrue(derivation_preserved(LONG, n["think"]))

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            normalize_think_tail(LONG, turn_num=1, phase="PHASE_1_ALIGN", missing_tail_policy="nope")

    def test_build_sft_turn_reports_action(self):
        out = build_sft_turn(think_body=LONG[:500], visible_clean="Try step one.", turn_num=1, phase="PHASE_1_ALIGN")
        self.assertTrue(out["ok"])
        self.assertEqual(out["tail_action"], "verbatim")
        self.assertTrue(out["completion"].endswith("Try step one."))
        self.assertIn("</think>", out["completion"])
        bad = build_sft_turn(think_body="word " * 4000, visible_clean="v", turn_num=1, phase="PHASE_1_ALIGN")
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["reason"], "too_long")


class Fair27BParityTests(unittest.TestCase):
    def _spec(self, arm_id, model_path, **kw):
        base = dict(
            arm_id=arm_id,
            display_name=arm_id,
            model_path=model_path,
            tokenizer_path=model_path,
            api_base=f"http://127.0.0.1:800{len(arm_id) % 10}/v1",
            served_model_name=arm_id.lower(),
            tutor_family="judge_27b",
            system_prompt_template="line {problem}",
            system_prompt_sha256="deadbeef",
            student_prompt_template="stu {problem}",
            student_prompt_sha256="cafe",
            student_opening_template="open {problem}",
        )
        base.update(kw)
        return Fair27BArmSpec(**base)

    def test_parity_ok(self):
        specs = {
            "C3_think": self._spec("C3_think", "/m/qwen"),
            "C7_edu27b": self._spec("C7_edu27b", "/m/eduardo"),
        }
        assert_fair_27b_specs_parity(specs)

    def test_parity_detects_token_budget(self):
        specs = {
            "C3_think": self._spec("C3_think", "/m/qwen"),
            "C7_edu27b": self._spec("C7_edu27b", "/m/eduardo", max_tokens_per_turn=2048),
        }
        with self.assertRaises(AssertionError):
            assert_fair_27b_specs_parity(specs)

    def test_parity_detects_backend(self):
        specs = {
            "C3_think": self._spec("C3_think", "/m/qwen"),
            "C7_edu27b": self._spec("C7_edu27b", "/m/eduardo", backend_mode="chat_completions"),
        }
        with self.assertRaises(AssertionError):
            assert_fair_27b_specs_parity(specs)

    def test_parity_detects_prompt_drift(self):
        specs = {
            "C3_think": self._spec("C3_think", "/m/qwen"),
            "C7_edu27b": self._spec("C7_edu27b", "/m/eduardo", system_prompt_template="other {problem}"),
        }
        with self.assertRaises(AssertionError):
            assert_fair_27b_specs_parity(specs)

    def test_parity_detects_shared_model_path(self):
        specs = {
            "C3_think": self._spec("C3_think", "/m/qwen"),
            "C7_edu27b": self._spec("C7_edu27b", "/m/qwen"),
        }
        with self.assertRaises(AssertionError):
            assert_fair_27b_specs_parity(specs)

    def test_parity_detects_protocol_tag(self):
        specs = {
            "C3_think": self._spec("C3_think", "/m/qwen"),
            "C7_edu27b": self._spec(
                "C7_edu27b", "/m/eduardo", system_prompt_template="x {problem} <cs_bsp_protocol>"
            ),
        }
        with self.assertRaises(AssertionError):
            assert_fair_27b_specs_parity(specs)

    def test_parity_ok_with_keep_history(self):
        specs = {
            "C3_think": self._spec("C3_think", "/m/qwen", history_think="keep"),
            "C7_edu27b": self._spec("C7_edu27b", "/m/eduardo", history_think="keep"),
        }
        assert_fair_27b_specs_parity(specs)

    def test_parity_detects_history_think_drift(self):
        specs = {
            "C3_think": self._spec("C3_think", "/m/qwen", history_think="keep"),
            "C7_edu27b": self._spec("C7_edu27b", "/m/eduardo", history_think="template"),
        }
        with self.assertRaises(AssertionError):
            assert_fair_27b_specs_parity(specs)

    def test_card_constants(self):
        self.assertEqual(CARD_BACKEND_MODE, "raw_completions")
        s = self._spec("C3_think", "/m/qwen")
        self.assertEqual(s.max_tokens_per_turn, 4192)
        self.assertEqual(s.max_response_length, 16384)
        self.assertEqual((s.temperature, s.top_p), (0.6, 0.95))
        self.assertTrue(s.enable_thinking and s.omit_teacher_turns)
        self.assertIsNone(s.assume_thinking)

    def test_card_literal_values(self):
        self.assertEqual(
            (
                CARD_MAX_TOKENS_PER_TURN,
                CARD_MAX_RESPONSE_LENGTH,
                CARD_TEMPERATURE,
                CARD_TOP_P,
                CARD_MAX_USER_TURNS,
                CARD_MIN_TEACHER_TURNS_BEFORE_EOC,
                CARD_BACKEND_MODE,
            ),
            (4192, 16384, 0.6, 0.95, 10, 3, "raw_completions"),
        )

    def test_constants_match_official_c7_condition(self):
        from training.headroom_test.prompts import CONDITIONS

        c7 = [c for c in CONDITIONS if c.condition_id == "C7"][0]
        s = self._spec("C7_edu27b", "/m/eduardo")
        self.assertEqual(CONDITION_PROMPT_VARIANT, c7.prompt_variant)
        for field in (
            "backend_mode",
            "enable_thinking",
            "max_tokens_per_turn",
            "max_response_length",
            "temperature",
            "top_p",
            "max_user_turns",
            "min_teacher_turns_before_eoc",
            "tensor_parallel_size",
            "gpu_memory_utilization",
        ):
            self.assertEqual(getattr(s, field), getattr(c7, field), field)
        # inbox T-053 item 5 B4: keep-history prompts are longer, so serving uses 32,768 (T-038 C7: 20,000).
        self.assertEqual(s.vllm_max_model_len, 32768)
        self.assertEqual(s.history_think, "keep")
        self.assertEqual(s.max_tokens_per_turn, 4192)
        # T-038 C7 pinned assume_thinking=True; the author loop derives it from the rendered
        # <think> prefill instead (收件箱 T-053 第 3 条 C), so this one field deliberately differs.
        self.assertTrue(c7.assume_thinking)
        self.assertIsNone(s.assume_thinking)


def _summary(pair_values):
    paired = {}
    for key, metrics in pair_values.items():
        paired[key] = {
            m: {"diff": v[0], "ci_lo": v[1], "ci_hi": v[2], "n_paired_problems": 100}
            for m, v in metrics.items()
        }
    return {"full_dev100": {"paired": paired}}


class LifelineTests(unittest.TestCase):
    def test_pass(self):
        s = _summary(
            {
                "B1_minus_C7_edu27b": {
                    "self_all_gw": (0.05, 0.01, 0.09),
                    "author_all_g": (0.04, -0.005, 0.08),
                },
                "B1_minus_C3_think": {
                    "self_all_gw": (0.03, 0.0, 0.06),
                    "author_all_g": (0.025, -0.01, 0.05),
                },
            }
        )
        out = evaluate_stage1_lifeline(s)
        self.assertEqual(out["verdict"], "PASS")
        self.assertEqual(out["action"], "REVIEW_THEN_PROCEED")
        self.assertTrue(all(out["checks"].values()))

    def test_fail_when_c7_gap_too_small(self):
        s = _summary(
            {
                "B1_minus_C7_edu27b": {
                    "self_all_gw": (0.02, 0.01, 0.03),
                    "author_all_g": (0.04, 0.0, 0.08),
                },
                "B1_minus_C3_think": {
                    "self_all_gw": (0.03, 0.0, 0.06),
                    "author_all_g": (0.025, -0.01, 0.05),
                },
            }
        )
        out = evaluate_stage1_lifeline(s)
        self.assertEqual(out["verdict"], "FAIL")
        self.assertEqual(out["action"], "HOLD_UNRESOLVED")
        self.assertFalse(out["checks"]["b1_minus_c7_self_ge_0p030"])

    def test_falsified_when_c3_think_closes_gap(self):
        s = _summary(
            {
                "B1_minus_C7_edu27b": {
                    "self_all_gw": (0.05, 0.01, 0.09),
                    "author_all_g": (0.04, 0.0, 0.08),
                },
                "B1_minus_C3_think": {
                    "self_all_gw": (0.010, -0.02, 0.04),
                    "author_all_g": (0.025, -0.01, 0.05),
                },
            }
        )
        out = evaluate_stage1_lifeline(s)
        self.assertEqual(out["verdict"], "FALSIFIED_STOP")
        self.assertEqual(out["action"], "HOLD_UNRESOLVED")
        self.assertTrue(out["falsified_by_c3_think"])

    def test_not_evaluable_without_b1(self):
        s = _summary({})
        out = evaluate_stage1_lifeline(s)
        self.assertEqual(out["verdict"], "NOT_EVALUABLE")
        self.assertEqual(out["action"], "NOT_EVALUABLE")

    def test_action_map_covers_every_verdict(self):
        self.assertEqual(
            LIFELINE_ACTIONS,
            {
                "PASS": "REVIEW_THEN_PROCEED",
                "FAIL": "HOLD_UNRESOLVED",
                "FALSIFIED_STOP": "HOLD_UNRESOLVED",
                "NOT_EVALUABLE": "NOT_EVALUABLE",
            },
        )


class SftDataTests(unittest.TestCase):
    def test_labels_cover_completion_only(self):
        tok = FakeTok()
        ids, labels = build_input_and_labels(tok, "abc", "def")
        self.assertEqual(len(ids), 6)
        self.assertEqual(labels[:3], [-100, -100, -100])
        self.assertEqual(labels[3:], ids[3:])

    def test_prefix_violation_raises(self):
        class BadTok(FakeTok):
            def encode(self, text, add_special_tokens=False):
                return [len(text)] + [ord(c) % 97 for c in (text or "")]

        with self.assertRaises(AssertionError):
            build_input_and_labels(BadTok(), "abc", "def")

    def test_build_examples_template_vs_strip_history(self):
        tok = FakeTok()
        tmpl = "sys {problem}"
        tmpl_ex, stats_tmpl = build_examples(
            [seg()], tokenizer=tok, teacher_prompt_tmpl=tmpl, history_think="template"
        )
        strip, stats_strip = build_examples(
            [seg()], tokenizer=tok, teacher_prompt_tmpl=tmpl, history_think="strip"
        )
        self.assertEqual(len(tmpl_ex), 3)
        self.assertEqual(len(strip), 3)
        self.assertEqual(stats_tmpl["problems_covered"], 1)
        self.assertEqual(stats_tmpl["turns_tail_verbatim"], 3)
        turn3_tmpl = [e for e in tmpl_ex if e["turn_num"] == 3][0]
        turn3_strip = [e for e in strip if e["turn_num"] == 3][0]
        self.assertIn("deriv two", turn3_tmpl["prompt_text"])
        self.assertNotIn("deriv two", turn3_strip["prompt_text"])
        self.assertIn("visible two", turn3_strip["prompt_text"])

    def test_history_think_mode_must_be_known(self):
        with self.assertRaises(ValueError):
            build_examples([seg()], tokenizer=FakeTok(), teacher_prompt_tmpl="s {problem}", history_think="bogus")

    def test_completion_opens_think_when_template_does_not(self):
        ex, stats = build_examples(
            [seg()],
            tokenizer=FakeTok(honor_thinking=False),
            teacher_prompt_tmpl="sys {problem}",
            history_think="template",
        )
        self.assertEqual(len(ex), 3)
        self.assertEqual(stats["examples_think_open_added"], 3)
        self.assertTrue(all(e["completion_text"].startswith("<think>\n") for e in ex))

    def test_train_and_eval_prompts_are_token_identical(self):
        tok = FakeTok()
        tmpl = "sys {problem}"
        rec = seg()
        msgs = rec["messages"]
        asst_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        ex, _ = build_examples(
            [rec], tokenizer=tok, teacher_prompt_tmpl=tmpl, history_think="template"
        )
        teacher_sys = tmpl.format(problem=rec["problem"])
        self.assertEqual(len(ex), len(asst_idx))
        for e in ex:
            mi = asst_idx[int(e["turn_num"]) - 1]
            history = [{"role": m["role"], "content": m["content"]} for m in msgs[:mi]]
            eval_prompt = render_teacher_prompt(tok, teacher_sys, history, enable_thinking=True)
            self.assertEqual(
                tok.encode(e["prompt_text"], add_special_tokens=False),
                tok.encode(eval_prompt, add_special_tokens=False),
            )

    def test_keep_history_is_the_training_target_and_matches_eval_tokens(self):
        tok = KeepThinkTok()
        tmpl = "sys {problem}"
        rec = seg()
        msgs = rec["messages"]
        asst_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        ex, _stats = build_examples(
            [rec], tokenizer=tok, teacher_prompt_tmpl=tmpl, history_think="keep"
        )
        self.assertEqual(len(ex), len(asst_idx))
        teacher_sys = tmpl.format(problem=rec["problem"])
        target_by_idx = {
            asst_idx[int(e["turn_num"]) - 1]: e["completion_text"][: -len(tok.eos_token)]
            for e in ex
        }
        for e in ex:
            mi = asst_idx[int(e["turn_num"]) - 1]
            history = [
                {"role": m["role"], "content": target_by_idx.get(i, m["content"])}
                for i, m in enumerate(msgs[:mi])
            ]
            eval_prompt = render_teacher_prompt(
                tok, teacher_sys, history, enable_thinking=True, preserve_thinking=True
            )
            self.assertEqual(
                tok.encode(e["prompt_text"], add_special_tokens=False),
                tok.encode(eval_prompt, add_special_tokens=False),
            )

    def test_keep_keeps_history_thinking_that_template_drops(self):
        tok = KeepThinkTok()
        tmpl = "sys {problem}"
        keep, _ = build_examples([seg()], tokenizer=tok, teacher_prompt_tmpl=tmpl, history_think="keep")
        tmpl_ex, _ = build_examples(
            [seg()], tokenizer=tok, teacher_prompt_tmpl=tmpl, history_think="template"
        )
        keep_turn2 = [e for e in keep if e["turn_num"] == 2][0]["prompt_text"]
        tmpl_turn2 = [e for e in tmpl_ex if e["turn_num"] == 2][0]["prompt_text"]
        self.assertIn("deriv one\n</think>", keep_turn2)
        self.assertNotIn("<think>deriv one", keep_turn2)
        self.assertNotIn("deriv one", tmpl_turn2)
        self.assertIn("visible one", tmpl_turn2)

    def test_segment_filter_and_too_long(self):
        tok = FakeTok()
        rows = [seg("s1"), seg("s2", blanked_turns=2)]
        ex, stats = build_examples(rows, tokenizer=tok, teacher_prompt_tmpl="sys {problem}")
        self.assertEqual(len(ex), 3)
        self.assertEqual(stats["segments_rejected_segment_filter"], 1)
        ex2, stats2 = build_examples(
            [seg("s3")], tokenizer=tok, teacher_prompt_tmpl="sys {problem}", max_seq_len=5
        )
        self.assertEqual(ex2, [])
        self.assertEqual(stats2["examples_rejected_too_long"], 3)

    def test_split_never_splits_a_problem(self):
        rows = [seg("a"), seg("b"), seg("c")]
        ex, _ = build_examples(rows, tokenizer=FakeTok(), teacher_prompt_tmpl="sys {problem}")
        train, val = split_train_val(ex, val_share=0.34, seed=42)
        self.assertTrue(val)
        self.assertEqual(
            {e["source_id"] for e in train} & {e["source_id"] for e in val}, set()
        )


class VerifyTests(unittest.TestCase):
    def test_probe_flags_and_no_plaintext(self):
        tok = FakeTok()
        probe = probe_render(tok, "sys __T053_SENTINEL_PROBLEM__")
        self.assertTrue(probe["enable_thinking_changes_initial"])
        self.assertTrue(probe["gen_prefix_has_think_open"])
        self.assertTrue(probe["delta_ends_with_think_open"])
        self.assertTrue(probe["initial_contains_system_sentinel"])
        blob = json.dumps(probe)
        self.assertNotIn("<|im_start|>system", blob)
        self.assertNotIn("__T053_SENTINEL_OPENING__", blob)

    def test_compare_detects_template_difference(self):
        a = probe_render(FakeTok(), "sys {p}")
        b = probe_render(FakeTok(honor_thinking=False), "sys {p}")
        cmp = compare_probes(a, b)
        self.assertFalse(cmp["initial_identical"])
        self.assertFalse(cmp["enable_thinking_honored_b"])
        self.assertTrue(cmp["enable_thinking_honored_a"])

    def test_identical_templates(self):
        a = probe_render(FakeTok(), "sys {p}")
        b = probe_render(FakeTok(), "sys {p}")
        cmp = compare_probes(a, b)
        self.assertTrue(cmp["initial_identical"] and cmp["delta_identical"])

    def test_verify_model_dir_pinned(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "model-00001-of-00002.safetensors").write_bytes(b"0123456789")
            first = verify_model_dir(d)
            self.assertEqual(first["status"], "UNPINNED_MANIFEST_WRITTEN")
            self.assertEqual(first["n_files"], 2)
            pinned = {"files": first["files"]}
            again = verify_model_dir(d, pinned=pinned["files"])
            self.assertEqual(again["status"], "PINNED_VERIFIED")
            (d / "config.json").write_text("{\"changed\": 1}", encoding="utf-8")
            bad = verify_model_dir(d, pinned=pinned["files"])
            self.assertEqual(bad["status"], "PINNED_MISMATCH")
            self.assertTrue(any("config.json" in i for i in bad["issues"]))


class InventoryCounterTests(unittest.TestCase):
    def test_missing_tags_reported(self):
        n = normalize_think_tail(LONG, turn_num=1, phase="PHASE_1_ALIGN")
        self.assertEqual(n["missing_tags"], ["spine", "state", "phase", "plan"])
        partial = normalize_think_tail("deriv\n[Phase] PHASE_1_ALIGN\nmore", turn_num=1, phase="PHASE_1_ALIGN")
        self.assertEqual(partial["missing_tags"], ["spine", "state", "plan"])
        full = normalize_think_tail(COMPLETE_TAIL, turn_num=1, phase="PHASE_1_ALIGN")
        self.assertEqual(full["missing_tags"], [])

    def test_turn_ok_fn_buckets_missing_lines(self):
        from collections import Counter

        stats = Counter()
        ok, _ = make_turn_ok_fn(stats)(seg())
        self.assertTrue(ok)
        self.assertEqual(stats["turns_missing_4_lines"], 3)
        self.assertEqual(stats["turns_tail_verbatim"], 3)

    def test_dpo_marginal_counts(self):
        pairs = {
            "pairs": [
                {"neg_types": ["gate_reject", "no_boxed_or_hit10"]},
                {"neg_types": ["delta_gap"]},
                {"neg_types": ["blanked", "gate_reject"]},
            ]
        }
        out = dpo_marginal_counts(pairs)
        self.assertEqual(out["neg_type_marginal_counts"], {"gate_reject": 2, "no_boxed_or_hit10": 1, "delta_gap": 1, "blanked": 1})
        self.assertEqual(out["n_pairs_with_blanked_or_no_boxed"], 2)
        self.assertEqual(out["n_pairs_with_blanked"], 1)


class ReuseLoaderTests(unittest.TestCase):
    def test_condition_key_is_normalized(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "B1.jsonl"
            rows = [
                {"condition": "B1", "source_id": f"s{i}", "dialogue_idx": j, "wnorm_valid": True}
                for i in range(2)
                for j in range(2)
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            recs = load_reused_arm_records_27b([p], "B1", expected_count=4, expected_problems=2)
            self.assertEqual(len(recs), 4)
            self.assertTrue(all(r["arm_id"] == "B1" for r in recs))
            with self.assertRaises(AssertionError):
                load_reused_arm_records_27b([p], "B1", expected_count=400, expected_problems=100)


class AuthorRenderTests(unittest.TestCase):
    def test_teacher_view_maps_roles(self):
        v = teacher_view("sys", [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}])
        self.assertEqual([m["role"] for m in v], ["system", "user", "assistant"])
        self.assertEqual(v[0]["content"], "sys")

    def test_render_opens_generation_prefix_with_think(self):
        p = render_teacher_prompt(FakeTok(), "sys", [{"role": "user", "content": "u"}])
        self.assertTrue(p.endswith("<|im_start|>assistant\n<think>\n"))
        self.assertTrue(prompt_has_think_prefill(p))
        self.assertTrue(prompt_expects_think_open(p))
        self.assertTrue(resolve_assume_thinking(p))

    def test_template_without_prefill(self):
        p = render_teacher_prompt(FakeTok(honor_thinking=False), "sys", [{"role": "user", "content": "u"}])
        self.assertFalse(prompt_has_think_prefill(p))
        self.assertFalse(prompt_expects_think_open(p))
        self.assertFalse(resolve_assume_thinking(p))
        self.assertTrue(resolve_assume_thinking(p, True))
        self.assertFalse(resolve_assume_thinking(p, False))

    def test_count_conversation_tokens_uses_contents_only(self):
        tr = [{"role": "user", "content": "abc"}, {"role": "assistant", "content": "de"}]
        self.assertEqual(count_conversation_tokens(FakeTok(), tr), 5)

    def test_probe_flags_and_no_plaintext(self):
        probe = probe_three_turn_template(FakeTok())
        self.assertEqual(probe["n_history_teacher_turns"], 3)
        self.assertEqual(probe["history_think_kept_per_turn"], [True, True, True])
        self.assertTrue(probe["history_think_kept_all"])
        self.assertTrue(probe["gen_prefix_has_think_open"])
        self.assertTrue(probe["system_header_detected"])
        self.assertEqual(probe["system_blocks_with_our_system"], 1)
        self.assertFalse(probe["default_system_injected_with_our_system"])
        self.assertFalse(probe["default_system_injected_when_absent"])
        self.assertEqual(len(synthetic_probe_transcript(3)), 7)
        blob = json.dumps(probe)
        self.assertNotIn("__T053_SENTINEL_THINK_1__", blob)
        self.assertNotIn("<|im_start|>system", blob)

    def test_probe_detects_default_system_injection(self):
        class InjectingTok(FakeTok):
            def apply_chat_template(
                self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True
            ):
                msgs = list(msgs)
                if not any(m["role"] == "system" for m in msgs):
                    msgs = [{"role": "system", "content": "DEFAULT"}] + msgs
                return super().apply_chat_template(
                    msgs,
                    tokenize=tokenize,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=enable_thinking,
                )

        probe = probe_three_turn_template(InjectingTok())
        self.assertTrue(probe["default_system_injected_when_absent"])
        self.assertFalse(probe["default_system_injected_with_our_system"])

    def test_compare_probes(self):
        a = probe_three_turn_template(FakeTok())
        b = probe_three_turn_template(FakeTok(honor_thinking=False))
        cmp = compare_template_probes(a, b)
        self.assertFalse(cmp["templates_behave_the_same"])
        self.assertIn("gen_prefix_has_think_open", cmp["differing_fields"])
        same = compare_template_probes(a, probe_three_turn_template(FakeTok()))
        self.assertTrue(same["templates_behave_the_same"])


class CharTok:
    """Reversible char-level tokenizer with a Qwen-like chat template (rollout tests only)."""

    eos_token = "<|im_end|>"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True, preserve_thinking=False):
        out = ""
        for m in msgs:
            out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
            if enable_thinking:
                out += "<think>\n"
        return out

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in (text or "")]

    def decode(self, ids, skip_special_tokens=False):
        s = "".join(chr(i) for i in ids)
        if skip_special_tokens:
            for special in ("<|im_start|>", "<|im_end|>"):
                s = s.replace(special, "")
        return s


class _FakeChoice:
    def __init__(self, text=None, content=None, finish_reason="stop"):
        self.text = text
        self.finish_reason = finish_reason
        self.message = type("M", (), {"content": content})()


class _FakeResp:
    def __init__(self, choices):
        self.choices = choices


class _FakeTutorCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        text = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        return _FakeResp([_FakeChoice(text=text)])


class _FakeStudentCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        text = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        return _FakeResp([_FakeChoice(content=text)])


class AuthorRolloutTests(unittest.TestCase):
    def _skip_if_unavailable(self):
        try:
            import eduardo.utils  # noqa: F401
            from training.routeA_reward.stage2_dev_sim import END_OF_CONVERSATION  # noqa: F401
        except Exception:  # noqa: BLE001
            self.skipTest("eduardo / stage2_dev_sim unavailable")

    def _rollout(self, **kw):
        import asyncio

        from training.cs_bsp_t053.author_rollout import rollout_author_rerender_loop

        tutor_replies = kw.pop("tutor_replies", ["<think>t1</think>\n\nv1", "<think>t2</think>\n\nv2"])
        student_replies = kw.pop("student_replies", ["r1", "r2"])
        tutor = type("C", (), {})()
        tutor.completions = _FakeTutorCompletions(tutor_replies)
        student = type("C", (), {})()
        student.chat = type("C", (), {})()
        student.chat.completions = _FakeStudentCompletions(student_replies)
        params = dict(
            tokenizer=CharTok(),
            teacher_sys="sys",
            student_sys="stu",
            student_opening="open",
            tutor_client=tutor,
            tutor_model="m",
            student_client=student,
            student_model="s",
            max_tokens_per_turn=4192,
            max_conversation_tokens=16384,
            temperature=0.6,
            top_p=0.95,
            max_user_turns=1,
            min_teacher_turns_before_eoc=3,
            enable_thinking=True,
            assume_thinking=None,
            strip_teacher_controls_fn=lambda c, assume_thinking=True: c,
        )
        params.update(kw)
        out = asyncio.run(rollout_author_rerender_loop(**params))
        return out, tutor, student

    def test_every_turn_is_rerendered_with_fixed_budget(self):
        self._skip_if_unavailable()
        out, tutor, student = self._rollout()
        self.assertEqual(out["teacher_turns"], 2)
        self.assertEqual(out["student_turns"], 1)
        self.assertEqual(out["finish_reason"], "max_teacher_turns")
        self.assertTrue(out["assume_thinking"])
        self.assertEqual([c["max_tokens"] for c in tutor.completions.calls], [4192, 4192])
        self.assertEqual(tutor.completions.calls[0]["temperature"], 0.6)
        self.assertEqual(tutor.completions.calls[0]["top_p"], 0.95)
        self.assertTrue(tutor.completions.calls[0]["extra_body"]["skip_special_tokens"] is False)
        first_prompt = tutor.completions.calls[0]["prompt"]
        second_prompt = tutor.completions.calls[1]["prompt"]
        self.assertNotEqual(first_prompt, second_prompt)
        self.assertIn("r1", second_prompt)
        self.assertIn("v1", second_prompt)
        self.assertEqual(len(student.chat.completions.calls), 1)

    def test_conversation_budget_stops_after_tutor_turn(self):
        self._skip_if_unavailable()
        out, _tutor, _student = self._rollout(max_conversation_tokens=3)
        self.assertTrue(out["truncated_seq"])
        self.assertEqual(out["finish_reason"], "token_budget")
        self.assertEqual(out["teacher_turns"], 1)
        self.assertEqual(out["student_turns"], 0)

    def test_eoc_needs_min_teacher_turns(self):
        self._skip_if_unavailable()
        from training.routeA_reward.stage2_dev_sim import END_OF_CONVERSATION

        out, _tutor, _student = self._rollout(
            tutor_replies=[f"bye {END_OF_CONVERSATION}"], min_teacher_turns_before_eoc=0
        )
        self.assertTrue(out["eoc_used"])
        self.assertEqual(out["finish_reason"], "end_of_conversation")
        self.assertEqual(out["teacher_turns"], 1)

        out2, _t2, _s2 = self._rollout(
            tutor_replies=[f"bye {END_OF_CONVERSATION}"], min_teacher_turns_before_eoc=3
        )
        self.assertFalse(out2["eoc_used"])

    def test_tutor_text_is_stripped_before_archiving(self):
        self._skip_if_unavailable()
        out, tutor, _student = self._rollout(
            tutor_replies=["\n\n  <think>t1</think>\n\nv1   \n"]
        )
        self.assertEqual(out["transcript"][1]["content"], "<think>t1</think>\n\nv1")
        self.assertNotIn("  <think>", tutor.completions.calls[1]["prompt"])

    def test_preserve_thinking_reaches_template(self):
        self._skip_if_unavailable()
        replies = ["t1 body\n</think>\n\nv1", "t2 body\n</think>\n\nv2"]
        _out, tutor_keep, _s = self._rollout(
            tokenizer=KeepThinkTok(), preserve_thinking=True, tutor_replies=replies
        )
        _out2, tutor_tmpl, _s2 = self._rollout(tokenizer=KeepThinkTok(), tutor_replies=replies)
        self.assertIn("t1 body", tutor_keep.completions.calls[1]["prompt"])
        self.assertNotIn("t1 body", tutor_tmpl.completions.calls[1]["prompt"])


class InventoryRunTests(unittest.TestCase):
    def test_run_inventory_summary(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rows.jsonl"
            rows = [seg("s1", 0), seg("s2", 1)]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            summary = run_inventory(train_jsonl=p, missing_tail_policy="skip", tokenizer=FakeTok())
            self.assertTrue(summary["tokenizer_used"])
            self.assertEqual(summary["n_segments"], 2)
            self.assertEqual(summary["n_problems"], 2)
            self.assertEqual(summary["turn_stats"]["turns_tail_verbatim"], 6)
            self.assertEqual(summary["sft"]["n_problems_covered"], 2)
            self.assertEqual(summary["dpo_marginal"]["n_pairs_with_blanked"], 0)

    def test_run_inventory_without_tokenizer_flags_approximate_lengths(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rows.jsonl"
            p.write_text(json.dumps(seg("s1", 0)) + "\n", encoding="utf-8")
            summary = run_inventory(train_jsonl=p, missing_tail_policy="skip")
            self.assertFalse(summary["tokenizer_used"])
            self.assertEqual(summary["missing_tail_policy"], "skip")


class KitBuilderImportTests(unittest.TestCase):
    def test_import_neither_builds_nor_reads_argv(self):
        import sys

        path = Path(__file__).resolve().parent / "build_inventory_kit.py"
        src = path.read_text(encoding="utf-8")
        before = sorted(p.name for p in path.parent.iterdir())
        argv_backup = list(sys.argv)
        sys.argv = ["prog", "--train-jsonl", "rows.jsonl"]
        try:
            ns = {"__file__": str(path), "__name__": "build_inventory_kit_probe"}
            exec(compile(src, str(path), "exec"), ns)
        finally:
            sys.argv = argv_backup
        after = sorted(p.name for p in path.parent.iterdir())
        self.assertEqual(before, after)
        self.assertTrue(callable(ns.get("main")))


class KeepDefaultAndStage1Tests(unittest.TestCase):
    """Inbox T-053 item 5: keep is the default on both sides; budget / clamp reporting; anchors."""

    def test_defaults_are_keep(self):
        from training.cs_bsp_t053 import eval_dev100_27b as ev
        from training.cs_bsp_t053 import sft_data_27b as sd

        self.assertEqual(sd.DEFAULT_HISTORY_THINK, "keep")
        self.assertEqual(ev.Fair27BArmSpec.__dataclass_fields__["history_think"].default, "keep")
        self.assertEqual(ev.Fair27BArmSpec.__dataclass_fields__["vllm_max_model_len"].default, 32768)
        import inspect

        self.assertEqual(inspect.signature(sd.build_examples).parameters["history_think"].default, "keep")

    def test_close_only_probe_transcript_has_no_open_tag(self):
        from training.cs_bsp_t053.author_render import SENTINEL_THINK, synthetic_probe_transcript

        tr = synthetic_probe_transcript(3, close_only=True)
        asst = [m["content"] for m in tr if m["role"] == "assistant"]
        self.assertEqual(len(asst), 3)
        for i, c in enumerate(asst, start=1):
            self.assertFalse(c.startswith("<think>"))
            self.assertIn(SENTINEL_THINK.format(i=i) + "</think>", c)
        with_open = synthetic_probe_transcript(3)
        self.assertTrue(all(m["content"].startswith("<think>") for m in with_open if m["role"] == "assistant"))

    def test_budget_stop_stats(self):
        from training.cs_bsp_t053.eval_dev100_27b import budget_stop_stats

        recs = (
            [{"arm_id": "A", "finish_reason": "end_of_conversation", "clamped_turns": 0}] * 90
            + [{"arm_id": "A", "finish_reason": "token_budget", "clamped_turns": 0}] * 10
            + [{"arm_id": "B", "finish_reason": "end_of_conversation", "clamped_turns": 0}] * 96
            + [{"arm_id": "B", "finish_reason": "token_budget", "clamped_turns": 0}] * 4
        )
        out = budget_stop_stats(recs, ["A", "B"])
        self.assertEqual(out["arms"]["A"]["token_budget_stops"], 10)
        self.assertAlmostEqual(out["token_budget_gap_pp"], 6.0)
        self.assertTrue(out["gap_qualifier_needed"])
        self.assertTrue(out["all_clamped_zero"])
        recs2 = [dict(r) for r in recs]
        recs2[0]["clamped_turns"] = 1
        self.assertFalse(budget_stop_stats(recs2, ["A", "B"])["all_clamped_zero"])
        small = budget_stop_stats(
            [{"arm_id": "A", "finish_reason": "token_budget"}] * 3
            + [{"arm_id": "A", "finish_reason": "x"}] * 97
            + [{"arm_id": "B", "finish_reason": "x"}] * 100,
            ["A", "B"],
        )
        self.assertFalse(small["gap_qualifier_needed"])

    def test_anchor_helpers(self):
        from training.cs_bsp_t053.sft_data_27b import has_anchor_tail, spine_line

        good = "work\n[Spine] 1) a\n[State] s\n[Phase] PHASE_1_ALIGN\n[Plan] p\n</think>\n\nvis"
        self.assertTrue(has_anchor_tail(good))
        self.assertFalse(has_anchor_tail("work\n</think>\n\nvis [Spine] x"))
        self.assertEqual(spine_line(good), "[Spine] 1) a")

    def test_keep_history_anchors_not_stripped_template_strips(self):
        from training.cs_bsp_t053.sft_data_27b import build_examples

        tail = (
            "[Spine] 1) a -> 2) b -> 3) c\n"
            "[State] turn={n}/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
            "[Phase] PHASE_1_ALIGN\n[Plan] ask"
        )
        msgs = [{"role": "user", "content": "opening"}]
        for n in (1, 2, 3):
            msgs.append(
                {"role": "assistant", "content": f"derivation {n}\n{tail.format(n=n)}\n</think>\n\nvisible {n}"}
            )
            msgs.append({"role": "user", "content": f"reply {n}"})
        rec = seg(messages=msgs, tutor_turns=3)
        tmpl = "sys {problem}"
        _ex, st_keep = build_examples([rec], tokenizer=KeepThinkTok(), teacher_prompt_tmpl=tmpl, history_think="keep")
        self.assertGreater(st_keep["history_anchor_turns"], 0)
        self.assertEqual(st_keep["history_anchor_turns_stripped"], 0)
        _ex, st_tpl = build_examples(
            [rec], tokenizer=KeepThinkTok(), teacher_prompt_tmpl=tmpl, history_think="template"
        )
        self.assertGreater(st_tpl["history_anchor_turns_stripped"], 0)
        self.assertGreater(st_keep["ctx_max_tokens"], 0)
        self.assertEqual(st_keep["ctx_n_over_16384"], 0)

    def test_load_reused_backfills_ever_solved(self):
        import tempfile

        from training.cs_bsp_t053.eval_dev100_27b import load_reused_arm_records_27b

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dialogues_ckpt.jsonl"
            rows = [
                {"condition": "B1", "source_id": "p1", "dialogue_idx": 0, "solved_turn": 3},
                {"condition": "B1", "source_id": "p2", "dialogue_idx": 0, "solved_turn": None},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            got = load_reused_arm_records_27b([p], "B1", expected_count=2, expected_problems=2)
            by_sid = {r["source_id"]: r for r in got}
            self.assertTrue(by_sid["p1"]["ever_solved"])
            self.assertFalse(by_sid["p2"]["ever_solved"])

    def test_build_stage1_kit_import_no_side_effects(self):
        import sys

        path = Path(__file__).resolve().parent / "build_stage1_kit.py"
        src = path.read_text(encoding="utf-8")
        before = sorted(p.name for p in path.parent.iterdir())
        argv_backup = list(sys.argv)
        sys.argv = ["prog", "--train-jsonl", "rows.jsonl"]
        try:
            ns = {"__file__": str(path), "__name__": "build_stage1_kit_probe"}
            exec(compile(src, str(path), "exec"), ns)
        finally:
            sys.argv = argv_backup
        after = sorted(p.name for p in path.parent.iterdir())
        self.assertEqual(before, after)
        self.assertTrue(callable(ns.get("main")))

    def test_lora_targets_and_fsdp_policy_exclude_vision_and_split_dtypes(self):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch missing")
        from training.cs_bsp_t053.sft_smoke_27b import (
            _make_fsdp_lora_wrap_policy,
            select_lm_lora_target_modules,
        )

        class DummyDecoderLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
                self.q_proj.weight.requires_grad = False
                self.lora_a = nn.Linear(8, 2, bias=False, dtype=torch.float32)

        class DummyVLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = nn.Module()
                self.visual.q_proj = nn.Linear(8, 8, bias=False)
                self.language_model = DummyDecoderLayer()

        m = DummyVLM()
        targets = select_lm_lora_target_modules(m)
        self.assertEqual(targets, ["language_model.q_proj"])
        pol = _make_fsdp_lora_wrap_policy({DummyDecoderLayer})
        self.assertTrue(pol(m.language_model, False, 0))
        self.assertTrue(pol(m.language_model.lora_a, False, 0))
        self.assertFalse(pol(m.language_model.q_proj, False, 0))


if __name__ == "__main__":
    unittest.main()
