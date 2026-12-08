import unittest

from training.cs_bsp_t053.lossless_state_tail import (
    build_sft_turn, derivation_preserved, normalize_think_tail,
)
from training.cs_bsp_t053.pairs_inventory import (
    build_same_problem_pairs, is_positive, sft_eligibility,
)
from training.cs_bsp_t053.fair_specs import (
    ARMS, assert_arm_parity, assert_author_prompt_verbatim, build_arm_specs,
)
from dataclasses import replace

LONG = "Let x=3. " + "Check 2x+1=7 so x=3; verify again. " * 120


def seg(sid, idx, **kw):
    r = dict(source_id=sid, dialogue_idx=idx, difficulty_bucket="hard", no_leak="OK", teaching="OK",
             blanked_turns=0, tutor_turns=5, ever_solved=True, worked_boxed_correct=True,
             eoc_used=True, mean_delta_transfer=0.3)
    r.update(kw)
    return r


class TailTests(unittest.TestCase):
    def test_missing_tags_derivation_untouched(self):
        n = normalize_think_tail(LONG, turn_num=2, phase="PHASE_2_SYNTHESIZE", missing_tail_policy="add")
        self.assertEqual(len(n["lines_added"]), 4)
        self.assertTrue(n["think"].startswith(LONG.rstrip()))
        self.assertTrue(derivation_preserved(LONG, n["think"]))

    def test_missing_tags_default_is_verbatim(self):
        n = normalize_think_tail(LONG, turn_num=2, phase="PHASE_2_SYNTHESIZE")
        self.assertEqual(n["lines_added"], [])
        self.assertEqual(n["tail_action"], "verbatim")
        self.assertEqual(n["think"], LONG.rstrip())

    def test_existing_tags_moved_to_end(self):
        body = ("[Spine] 1) a -> 2) b -> 3) c\nmiddle derivation text\n"
                "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
                "more derivation\n[Phase] PHASE_1_ALIGN\n[Plan] ask\nfinal derivation")
        n = normalize_think_tail(body, turn_num=1, phase="PHASE_1_ALIGN")
        self.assertEqual(n["lines_added"], [])
        lines = n["think"].split("\n")
        self.assertTrue(lines[-4].startswith("[Spine]") and lines[-1].startswith("[Plan]"))
        self.assertIn("middle derivation text", n["think"])
        self.assertTrue(derivation_preserved(body, n["think"]))

    def test_sft_turn_and_too_long(self):
        ok = build_sft_turn(think_body=LONG[:500], visible_clean="Try step one.", turn_num=1, phase="PHASE_1_ALIGN")
        self.assertTrue(ok["ok"])
        self.assertIn("</think>", ok["completion"])
        self.assertTrue(ok["completion"].endswith("Try step one."))
        bad = build_sft_turn(think_body="word " * 4000, visible_clean="v", turn_num=1, phase="PHASE_1_ALIGN")
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["reason"], "too_long")
        self.assertFalse(build_sft_turn(think_body="t", visible_clean=" ", turn_num=1, phase="PHASE_1_ALIGN")["ok"])


class PairTests(unittest.TestCase):
    def test_same_problem_only_and_closed_counts(self):
        rows = [
            seg("a", 0), seg("a", 1, blanked_turns=2),
            seg("b", 0), seg("b", 1, teaching="REJECT"),
            seg("c", 0), seg("c", 1, worked_boxed_correct=False),
            seg("d", 0, mean_delta_transfer=0.4), seg("d", 1, mean_delta_transfer=-0.1),
            seg("e", 0), seg("e", 1),  # no negative
            seg("f", 0, blanked_turns=1), seg("g", 1, blanked_turns=1),  # cross-problem must not pair
        ]
        res = build_same_problem_pairs(rows)
        self.assertEqual(res["n_pairs"], 4)
        self.assertEqual({p["source_id"] for p in res["pairs"]}, {"a", "b", "c", "d"})
        self.assertEqual(sum(res["primary_type_counts"].values()), res["n_pairs"])
        self.assertEqual(res["primary_type_counts"]["blanked"], 1)
        self.assertEqual(res["primary_type_counts"]["delta_gap"], 1)

    def test_positive_requires_positive_delta(self):
        self.assertFalse(is_positive(seg("a", 0, mean_delta_transfer=0.0)))
        self.assertFalse(is_positive(seg("a", 0, mean_delta_transfer=None)))
        self.assertTrue(is_positive(seg("a", 0)))

    def test_eligibility(self):
        rows = [seg("a", 0), seg("a", 1, blanked_turns=1), seg("b", 0, difficulty_bucket="easy")]
        out = sft_eligibility(rows, turn_ok_fn=lambda r: (True, {}))
        self.assertEqual(out["n_segments_eligible"], 2)
        self.assertEqual(out["n_problems_covered"], 2)
        self.assertEqual(out["n_problems_covered_mid_hard"], 1)

    def test_dpo_nll_margin_rises(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch missing")
        from training.cs_bsp_t053.dpo_loss import dpo_nll_loss
        torch.manual_seed(0)
        pc = torch.zeros(4, requires_grad=True)
        pr = torch.zeros(4, requires_grad=True)
        ref_c, ref_r = torch.zeros(4), torch.zeros(4)
        opt = torch.optim.SGD([pc, pr], lr=0.5)
        m0 = None
        for _ in range(2):
            loss, info = dpo_nll_loss(pc, pr, ref_c, ref_r, chosen_nll=-pc, beta=0.1, lam_nll=0.15)
            self.assertFalse(torch.isnan(loss))
            if m0 is None:
                m0 = info["margin"]
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertGreater(float((pc - pr).mean()), 0.0)


class FairTests(unittest.TestCase):
    def paths(self):
        return {a: f"/m/{a}" for a in ARMS}

    def test_parity_ok_and_detects_diff(self):
        specs = build_arm_specs(self.paths())
        assert_arm_parity(specs)
        bad = dict(specs)
        bad["C7_edu27b"] = replace(bad["C7_edu27b"], max_tokens_per_turn=2048)
        with self.assertRaises(AssertionError):
            assert_arm_parity(bad)
        bad2 = dict(specs)
        bad2["CS-BSP-27B-DPO"] = replace(bad2["CS-BSP-27B-DPO"], model_path="/m/C3_think")
        with self.assertRaises(AssertionError):
            assert_arm_parity(bad2)

    def test_prompt_guard(self):
        good = "\n".join(["line {problem}"] + ["x"] * 20)
        assert_author_prompt_verbatim(good)
        with self.assertRaises(AssertionError):
            assert_author_prompt_verbatim(good + "\n<cs_bsp_protocol>")
        with self.assertRaises(AssertionError):
            assert_author_prompt_verbatim("short {problem}")


if __name__ == "__main__":
    unittest.main()
