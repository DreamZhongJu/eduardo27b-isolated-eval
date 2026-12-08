"""T-053 stage-0 CPU unit tests (no torch / transformers / GPU required)."""
import json
import tempfile
import unittest
from pathlib import Path

from training.cs_bsp_t053.eval_dev100_27b import (
    CARD_BACKEND_MODE,
    CARD_MAX_RESPONSE_LENGTH,
    CARD_MAX_TOKENS_PER_TURN,
    CARD_MAX_USER_TURNS,
    CARD_MIN_TEACHER_TURNS_BEFORE_EOC,
    CARD_TEMPERATURE,
    CARD_TOP_P,
    Fair27BArmSpec,
    assert_fair_27b_specs_parity,
    evaluate_stage1_lifeline,
    load_reused_arm_records_27b,
)
from training.cs_bsp_t053.inventory_cli import dpo_marginal_counts, make_turn_ok_fn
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

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True):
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

    def test_card_constants(self):
        self.assertEqual(CARD_BACKEND_MODE, "raw_completions")
        s = self._spec("C3_think", "/m/qwen")
        self.assertEqual(s.max_tokens_per_turn, 4192)
        self.assertEqual(s.max_response_length, 16384)
        self.assertEqual((s.temperature, s.top_p), (0.6, 0.95))
        self.assertTrue(s.enable_thinking and s.assume_thinking and s.omit_teacher_turns)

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
        cond = self._spec("C7_edu27b", "/m/eduardo").to_headroom_condition_spec()
        for field in (
            "prompt_variant",
            "backend_mode",
            "enable_thinking",
            "assume_thinking",
            "max_tokens_per_turn",
            "max_response_length",
            "temperature",
            "top_p",
            "max_user_turns",
            "min_teacher_turns_before_eoc",
            "tensor_parallel_size",
            "vllm_max_model_len",
            "gpu_memory_utilization",
        ):
            self.assertEqual(getattr(cond, field), getattr(c7, field), field)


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
        self.assertTrue(out["falsified_by_c3_think"])

    def test_not_evaluable_without_b1(self):
        s = _summary({})
        out = evaluate_stage1_lifeline(s)
        self.assertEqual(out["verdict"], "NOT_EVALUABLE")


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

    def test_build_examples_keep_vs_strip_history(self):
        tok = FakeTok()
        tmpl = "sys {problem}"
        keep, stats_keep = build_examples([seg()], tokenizer=tok, teacher_prompt_tmpl=tmpl, history_think="keep")
        strip, stats_strip = build_examples([seg()], tokenizer=tok, teacher_prompt_tmpl=tmpl, history_think="strip")
        self.assertEqual(len(keep), 3)
        self.assertEqual(len(strip), 3)
        self.assertEqual(stats_keep["problems_covered"], 1)
        self.assertEqual(stats_keep["turns_tail_verbatim"], 3)
        turn3_keep = [e for e in keep if e["turn_num"] == 3][0]
        turn3_strip = [e for e in strip if e["turn_num"] == 3][0]
        self.assertIn("deriv two", turn3_keep["prompt_text"])
        self.assertNotIn("deriv two", turn3_strip["prompt_text"])
        self.assertIn("visible two", turn3_strip["prompt_text"])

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


if __name__ == "__main__":
    unittest.main()
